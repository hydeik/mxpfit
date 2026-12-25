//! What the fast ESPRIT method and the plain ESPRIT method share: the
//! sampling grid, the checks of the input, the Prony roots from a basis of
//! the signal subspace, and the exponential sum from the Prony roots and the
//! weights.
//!
//! Port of the common part of `fast_esprit.hpp` and `esprit.hpp` and of
//! `prony_like_method_common.hpp`.

use faer::diag::DiagMut;
use faer::dyn_stack::{MemStack, StackReq};
use faer::linalg::evd::{self, ComputeEigenvectors, EvdError};
use faer::linalg::matmul::matmul;
use faer::reborrow::ReborrowMut;
use faer::traits::RealField;
use faer::{Accum, MatMut, MatRef, Par};
use num_complex::Complex;
use num_traits::{Float, One, Zero};

use crate::error::{Error, Parameter, Stage};
use crate::exponential_sum::ExponentialSum;
use crate::scalar::{Field, Real, Scalar};
use crate::scratch::{Scratch, refill};
use crate::storage::Storage;
use crate::vector_state::zero_upper;

/// The complex scalar over the real type of `T`, as a scalar of the crate:
/// `Complex<Real<T>>`.
pub(crate) type ComplexOf<T> = <T as Field>::Complex;

/// The uniform sampling grid $x_k = x_0 + k \\, \delta$, $k = 0, 1, \dots$,
/// of the samples of a fit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Grid<R> {
    /// The first point $x_0$ of the grid; finite.
    pub x0: R,
    /// The spacing $\delta$ of the grid; positive and finite.
    pub delta: R,
}

/// The dimensions of a fit: the number of samples and the shape of the
/// Hankel matrix they fill.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Dimensions {
    pub(crate) n_samples: usize,
    /// Rows of the Hankel matrix: the window length.
    pub(crate) rows: usize,
    /// Columns of the Hankel matrix: `n_samples - rows + 1`.
    pub(crate) cols: usize,
    pub(crate) max_terms: usize,
}

impl Dimensions {
    /// The dimensions, unless they violate
    /// `1 <= max_terms <= min(window_len, n_samples - window_len + 1)`.
    pub(crate) fn new(
        n_samples: usize,
        window_len: usize,
        max_terms: usize,
    ) -> Result<Self, Error> {
        let invalid = Error::InvalidDimensions {
            n_samples,
            window_len,
            max_terms,
        };
        // A window of no rows first: `n_samples - window_len + 1` overflows
        // for it when `n_samples` is `usize::MAX`.
        if window_len < 1 || window_len > n_samples {
            return Err(invalid);
        }
        let cols = n_samples - window_len + 1;
        if max_terms < 1 || max_terms > window_len || max_terms > cols {
            return Err(invalid);
        }
        Ok(Self {
            n_samples,
            rows: window_len,
            cols,
            max_terms,
        })
    }

    /// The buffers every solver of these dimensions needs in a fit of
    /// `max_terms` terms, beside those of its own: the complex samples, the
    /// Prony roots and the weights. A solver adds its own buffers and checks
    /// the sum before it allocates anything.
    pub(crate) fn fit_storage<T: Scalar>(&self) -> Storage {
        let (n, m) = (self.n_samples, self.max_terms);
        Storage::new()
            // The samples, the two residuals of that length of the conjugate
            // gradient iteration, and the right-hand side of the dense solve.
            .vectors::<ComplexOf<T>>(4, n)
            // The spectral matrix, and two more for its eigenvalues.
            .matrices::<T>(3, m, m)
            // The factorization of the Gramian; of the dense solve, the
            // Vandermonde matrix, then the triangular factor, its singular
            // vectors on both sides and six matrices for their computation.
            .matrices::<ComplexOf<T>>(1 + 3 + 6, m, m)
            .matrices::<ComplexOf<T>>(1, n, m)
    }
}

/// The checks of a fit that do not look at the samples: their number, `eps`
/// and the grid.
pub(crate) fn check_parameters<R: Float>(
    n_samples: usize,
    found: usize,
    grid: Grid<R>,
    eps: R,
) -> Result<(), Error> {
    if found != n_samples {
        return Err(Error::LengthMismatch {
            expected: n_samples,
            found,
        });
    }
    let positive_finite = |x: R| x > R::zero() && x.is_finite();
    if !positive_finite(eps) {
        return Err(Error::InvalidParameter(Parameter::Eps));
    }
    if !positive_finite(grid.delta) {
        return Err(Error::InvalidParameter(Parameter::Delta));
    }
    if !grid.x0.is_finite() {
        return Err(Error::InvalidParameter(Parameter::X0));
    }
    Ok(())
}

/// Rejects a value that is NaN or infinite, with the index of the first.
pub(crate) fn check_finite<T: Scalar>(values: &[T]) -> Result<(), Error> {
    match values.iter().position(|value| !value.is_finite()) {
        Some(index) => Err(Error::NonFinite { index }),
        None => Ok(()),
    }
}

/// The scalar `value` in the complex type.
pub(crate) fn to_complex<T: Scalar>(value: T) -> ComplexOf<T> {
    <ComplexOf<T> as Field>::from_re_im(value.real(), value.imag())
}

/// The stack [`real_eigenvalues`] needs for a matrix of order `dim`.
pub(crate) fn real_eigenvalues_scratch<R: RealField>(dim: usize) -> StackReq {
    let none = ComputeEigenvectors::No;
    StackReq::new::<R>(dim)
        .and(StackReq::new::<R>(dim))
        .and(evd::evd_scratch::<R>(
            dim,
            none,
            none,
            Par::Seq,
            Default::default(),
        ))
}

/// The eigenvalues of a real square matrix.
pub(crate) fn real_eigenvalues<R: RealField + Copy>(
    matrix: MatRef<'_, R>,
    eigenvalues: &mut [Complex<R>],
    stack: &mut MemStack,
) -> Result<(), EvdError> {
    let n = matrix.nrows();
    let (mut re, stack) = stack.make_with(n, |_| R::zero_impl());
    let (mut im, stack) = stack.make_with(n, |_| R::zero_impl());
    let decomposition = evd::evd_real(
        matrix,
        DiagMut::from_slice_mut(&mut re),
        DiagMut::from_slice_mut(&mut im),
        None,
        None,
        Par::Seq,
        stack,
        Default::default(),
    );
    zero_upper();
    decomposition?;
    for (value, (&re, &im)) in eigenvalues.iter_mut().zip(re.iter().zip(im.iter())) {
        *value = Complex::new(re, im);
    }
    Ok(())
}

/// The stack [`complex_eigenvalues`] needs for a matrix of order `dim`.
pub(crate) fn complex_eigenvalues_scratch<R: RealField>(dim: usize) -> StackReq {
    let none = ComputeEigenvectors::No;
    evd::evd_scratch::<Complex<R>>(dim, none, none, Par::Seq, Default::default())
}

/// The eigenvalues of a complex square matrix.
pub(crate) fn complex_eigenvalues<R: RealField>(
    matrix: MatRef<'_, Complex<R>>,
    eigenvalues: &mut [Complex<R>],
    stack: &mut MemStack,
) -> Result<(), EvdError> {
    let decomposition = evd::evd_cplx(
        matrix,
        DiagMut::from_slice_mut(eigenvalues),
        None,
        None,
        Par::Seq,
        stack,
        Default::default(),
    );
    zero_upper();
    decomposition
}

/// The storage of the computation of the Prony roots, kept by a solver
/// between its fits; the buffers grow to the size the largest fit so far
/// needed.
#[derive(Debug)]
pub(crate) struct PronyRoots<T: Scalar> {
    /// The spectral matrix, column-major.
    spectral: Vec<T>,
    nu: Vec<T>,
    phi: Vec<T>,
    eigenvalues: Vec<Complex<Real<T>>>,
    /// The Prony roots of the last computation.
    roots: Vec<ComplexOf<T>>,
    /// All roots in the unit disk, those of `roots` and the negative real
    /// ones that [`retain_unit_disk`](Self::retain_unit_disk) discarded, in
    /// their order; empty when it discarded none.
    roots_with_negative_real: Vec<ComplexOf<T>>,
}

impl<T: Scalar> PronyRoots<T> {
    /// Empty storage; nothing is allocated.
    pub(crate) fn new() -> Self {
        Self {
            spectral: Vec::new(),
            nu: Vec::new(),
            phi: Vec::new(),
            eigenvalues: Vec::new(),
            roots: Vec::new(),
            roots_with_negative_real: Vec::new(),
        }
    }

    /// The Prony roots of the last computation.
    pub(crate) fn roots(&self) -> &[ComplexOf<T>] {
        &self.roots
    }

    /// The Prony roots together with the negative real ones that
    /// [`retain_unit_disk`](Self::retain_unit_disk) discarded, without those
    /// that [`discard_small_terms`](Self::discard_small_terms) discarded
    /// again. Empty when `retain_unit_disk` discarded no negative real root.
    pub(crate) fn roots_with_negative_real(&self) -> &[ComplexOf<T>] {
        &self.roots_with_negative_real
    }

    /// Computes the Prony roots that belong to the signal subspace spanned
    /// by the orthonormal columns of `basis`: a basis of the dominant right
    /// singular subspace of the Hankel matrix. There are as many roots as
    /// columns.
    ///
    /// With $W_0$ the basis without its last row, $W_1$ the basis without
    /// its first row and $\nu^{\ast}$ its last row, the roots are the
    /// eigenvalues of the spectral matrix
    ///
    /// $$ G = W_0^{+} W_1 = W_0^{\ast} W_1
    ///      + \frac{\nu \\, (G_0^{\ast} \nu)^{\ast}}{1 - \\| \nu \\|^2},
    ///    \qquad G_0 = W_0^{\ast} W_1, $$
    ///
    /// which needs no pseudo-inverse because $W_0^{\ast} W_0 = I - \nu \nu^{\ast}$.
    /// For a complex scalar the eigenvalues are conjugated: the Hankel matrix
    /// factors as $V(z) \\, \mathrm{diag}(w) \\, V(z)^{T}$, with a transpose,
    /// so the columns of the basis span the powers of the conjugated roots.
    ///
    /// # Errors
    ///
    /// - [`Error::NumericalBreakdown`] at the stage [`Stage::PronyRoots`]
    ///   when the spectral matrix is not finite;
    /// - [`Error::NoConvergence`] at that stage when the eigenvalue solve
    ///   fails.
    pub(crate) fn compute(
        &mut self,
        basis: MatRef<'_, T>,
        scratch: &mut Scratch,
    ) -> Result<(), Error> {
        let (nc, nterms) = (basis.nrows(), basis.ncols());
        let zero = T::zero_impl();
        let one = T::one_impl();
        let Self {
            spectral,
            nu,
            phi,
            eigenvalues,
            roots,
            roots_with_negative_real,
        } = self;
        roots.clear();
        roots_with_negative_real.clear();
        if nc == 0 || nterms == 0 {
            return Ok(());
        }

        // G <- W0^H W1
        refill(spectral, nterms * nterms, zero);
        let at = |i: usize, j: usize| i + j * nterms;
        // Column by column: a product of two matrices goes through a kernel of
        // faer that allocates its packing buffers, a product with a vector
        // does not.
        let t9 = std::time::Instant::now();
        let mut g = MatMut::from_column_major_slice_mut(spectral, nterms, nterms);
        for j in 0..nterms {
            matmul(
                g.rb_mut().get_mut(.., j..j + 1),
                Accum::Replace,
                basis.get(..nc - 1, ..).adjoint(),
                basis.get(1.., j..j + 1),
                one,
                Par::Seq,
            );
            zero_upper();
        }
        if T::IS_REAL && std::env::var_os("DIAG_SPECTRAL64").is_some() {
            // [DEBUG-85] the inner products accumulated in double precision
            // and rounded; the eigenvalues stay in the scalar of the fit.
            let f = |x: T| <f64 as num_traits::NumCast>::from(x.real()).unwrap();
            for j in 0..nterms {
                for i in 0..nterms {
                    let sum: f64 = (0..nc - 1).map(|r| f(basis[(r, i)]) * f(basis[(r + 1, j)])).sum();
                    spectral[at(i, j)] =
                        T::from_real(<Real<T> as num_traits::NumCast>::from(sum).unwrap());
                }
            }
        }
        if std::env::var_os("SUM_TIME").is_some() { eprintln!("spectral faer {nterms} {:?}", t9.elapsed()); }
        let m = crate::diag::mode("spectral");
        if !m.is_empty() && T::IS_REAL {
            let t0 = std::time::Instant::now();
            for j in 0..nterms {
                for i in 0..nterms {
                    let a = basis.col(i).try_as_col_major().unwrap().as_slice();
                    let b = basis.col(j).try_as_col_major().unwrap().as_slice();
                    let s = crate::diag::sums::by_mode(m, &crate::diag::reals(a)[..nc - 1], &crate::diag::reals(b)[1..]);
                    spectral[at(i, j)] = crate::diag::n(crate::diag::C64::new(s, 0.0));
                }
            }
            if std::env::var_os("SUM_TIME").is_some() { eprintln!("spectral {m} {nterms} {:?}", t0.elapsed()); }
        }
        if crate::diag::audited::<T>("spectral") {
            // [DEBUG-86] the inner products of the spectral matrix.
            use crate::diag;
            let mut worst = 0.0f64;
            for j in 0..nterms {
                for i in 0..nterms {
                    let exact = diag::dot(
                        basis.col(i).iter().copied().take(nc - 1),
                        basis.col(j).iter().copied().skip(1),
                    );
                    worst = worst.max((diag::w(spectral[at(i, j)]) - exact).norm());
                    if diag::wide("spectral") {
                        spectral[at(i, j)] = diag::n(exact);
                    }
                }
            }
            diag::record("spectral", nc - 1, worst);
        }
        // nu: the adjoint of the last row of the basis.
        nu.clear();
        nu.extend((0..nterms).map(|j| basis[(nc - 1, j)].conj()));
        // phi <- G^H nu
        phi.clear();
        phi.extend((0..nterms).map(|i| {
            let mut s = zero;
            for (j, &nu_j) in nu.iter().enumerate() {
                s += spectral[at(j, i)].conj() * nu_j;
            }
            s
        }));
        let mut nu_norm2 = Real::<T>::zero();
        for &value in nu.iter() {
            nu_norm2 += value.abs2();
        }
        let scale = Real::<T>::one() / (Real::<T>::one() - nu_norm2);
        // G <- G + scale nu phi^H
        for (j, &phi_j) in phi.iter().enumerate() {
            for (i, &nu_i) in nu.iter().enumerate() {
                spectral[at(i, j)] += nu_i.mul_real(scale) * phi_j.conj();
            }
        }
        if !spectral.iter().all(|value| value.is_finite()) {
            return Err(Error::NumericalBreakdown {
                stage: Stage::PronyRoots,
            });
        }

        refill(
            eigenvalues,
            nterms,
            Complex::new(Real::<T>::zero(), Real::<T>::zero()),
        );
        T::eigenvalues(
            MatRef::from_column_major_slice(spectral, nterms, nterms),
            eigenvalues,
            scratch.stack(T::eigenvalues_scratch(nterms)),
        )
        .map_err(|_| Error::NoConvergence {
            stage: Stage::PronyRoots,
        })?;

        let conjugate = !T::IS_REAL;
        roots.extend(eigenvalues.iter().map(|z| {
            let im = if conjugate { -z.im } else { z.im };
            <ComplexOf<T> as Field>::from_re_im(z.re, im)
        }));
        if crate::diag::audited::<T>("basis") {
            // [DEBUG-86] the lengths of the basis vectors.
            use crate::diag;
            let worst = (0..nterms)
                .map(|j| (basis.col(j).iter().map(|&x| diag::w(x).norm_sqr()).sum::<f64>() - 1.0).abs())
                .fold(0.0, f64::max);
            diag::record("basis", nc, worst);
        }
        if crate::diag::wide("round_roots") {
            // [DEBUG-86] the roots of a fit in double precision, rounded.
            for z in roots.iter_mut() {
                let w = crate::diag::w(*z);
                let round = |x: f64| x as f32 as f64;
                *z = crate::diag::n(crate::diag::C64::new(round(w.re), round(w.im)));
            }
        }
        if crate::diag::r(Real::<T>::epsilon()) > 1e-10 && crate::diag::wide("roots") {
            // [DEBUG-86] spectral matrix and eigenvalues in double precision,
            // from the same basis; the roots are rounded.
            use crate::diag;
            let wide: Vec<diag::C64> =
                (0..nterms).flat_map(|j| basis.col(j).iter().map(|&x| diag::w(x))).collect();
            let mut exact = PronyRoots::<diag::C64>::new();
            exact.compute(MatRef::from_column_major_slice(&wide, nc, nterms), scratch)?;
            roots.clear();
            roots.extend(exact.roots().iter().map(|&z| diag::n::<ComplexOf<T>>(z)));
        }
        Ok(())
    }

    /// Keeps the Prony roots in the unit disk, $|z| \le 1 + \mathrm{tolerance}$,
    /// in their order. For a real scalar the negative real roots are
    /// discarded as well: their exponents have the imaginary part
    /// $\pi / \delta$ and no conjugate partner, so their terms are not real.
    /// Most of them do not belong to the samples. They are not lost: the
    /// fast method puts them back when the fit without them misses the
    /// samples (ADR 0007), see [`roots_with_negative_real`](Self::roots_with_negative_real).
    ///
    /// Port of `prony_roots_on_unit_disk`, which drops the negative real
    /// roots.
    pub(crate) fn retain_unit_disk(&mut self, tolerance: Real<T>) {
        let bound = Real::<T>::one() + tolerance;
        self.roots.retain(|z| z.abs() <= bound);
        self.roots_with_negative_real.clear();
        if T::IS_REAL && self.roots.iter().any(|&z| is_negative_real::<T>(z)) {
            self.roots_with_negative_real.extend_from_slice(&self.roots);
            self.roots.retain(|&z| !is_negative_real::<T>(z));
        }
    }

    /// Discards those negative real roots of
    /// [`roots_with_negative_real`](Self::roots_with_negative_real) again whose term is below
    /// `threshold` on a grid of `n_samples` points; `weights` holds the
    /// weights of the roots. The largest value of a term is
    /// $|w| \max(1, |z|^{N-1})$: the last one, for a root outside the unit
    /// circle. Returns the number of negative real roots kept.
    pub(crate) fn discard_small_terms(
        &mut self,
        weights: &[ComplexOf<T>],
        n_samples: usize,
        threshold: Real<T>,
    ) -> usize {
        debug_assert_eq!(weights.len(), self.roots_with_negative_real.len());
        let one = Real::<T>::one();
        let last = real_of::<T>((n_samples - 1) as f64);
        let mut weights = weights.iter();
        let mut kept = 0;
        self.roots_with_negative_real.retain(|&z| {
            let weight = weights.next().expect("a weight for every root").abs();
            if !is_negative_real::<T>(z) {
                return true;
            }
            let term = weight * Float::max(one, Float::powf(z.abs(), last));
            let keep = term >= threshold;
            if keep {
                kept += 1;
            }
            keep
        });
        kept
    }
}

/// Whether the Prony root `z` of real samples is a negative real number.
fn is_negative_real<T: Scalar>(z: ComplexOf<T>) -> bool {
    z.real() < Real::<T>::zero() && Float::abs(z.imag()) < <Real<T> as Float>::epsilon()
}

/// The exponential sum that belongs to the Prony roots `roots` and the
/// `weights` of their powers, on the sampling grid `grid`: the exponents
/// $a_j = -\log z_j / \delta$ and the weights $w_j e^{x_0 a_j}$, since the
/// sample $k$ is $\sum_j (w_j e^{-a_j x_0}) \, z_j^k$. The weights are
/// multiplied by $2^s$ as well, for `weight_power` $s$: for a fit of samples
/// that were scaled by $2^{-s}$. That product is exact unless a weight
/// overflows or becomes subnormal, and it is taken first where it is exact,
/// so that the sum is the one of the samples before they were scaled, bit
/// for bit.
///
/// The oracle scales the weights by $e^{-x_0 a_j}$ instead, which is a
/// defect: its sum misses the samples unless $x_0 = 0$, the only case its
/// examples and the fixtures have.
///
/// With `split_negative_real_roots`, which the plain ESPRIT method sets for
/// real samples and the fast method for a fit with negative real roots put
/// back (ADR 0007), a negative real root becomes the two terms with the
/// exponents $(-\log |z| \mp i \pi) / \delta$ and half the weight each, so
/// that the sum stays real on the grid. Port of
/// `gen_prony_like_method_result::create`.
///
/// # Errors
///
/// [`Error::NumericalBreakdown`] when an exponent (stage
/// [`Stage::PronyRoots`]) or a weight (stage [`Stage::Weights`]) is not
/// finite.
pub(crate) fn exponential_sum<T: Scalar>(
    roots: &[ComplexOf<T>],
    weights: &[ComplexOf<T>],
    weight_power: i32,
    grid: Grid<Real<T>>,
    split_negative_real_roots: bool,
) -> Result<ExponentialSum<Complex<Real<T>>>, Error> {
    let zero = Real::<T>::zero();
    let Grid { x0, delta } = grid;
    let split = split_negative_real_roots && roots.iter().any(|&z| is_negative_real::<T>(z));
    // `w exp(x0 a)`
    let shifted =
        |w: Complex<Real<T>>, a: Complex<Real<T>>| w * Complex::new(x0 * a.re, x0 * a.im).exp();
    // `2^s w`
    let scaled = |w: Complex<Real<T>>| {
        Complex::new(
            Field::scalbn(w.re, weight_power),
            Field::scalbn(w.im, weight_power),
        )
    };
    // `2^s w exp(x0 a)`, with the power of two on the factor it leaves in
    // the normal numbers: where the weight of the samples as they were
    // given is one, this is the product the fit of those samples takes. A
    // weight in the range of the scalar must not be lost to a factor that
    // is not, so a product that left the normal numbers is taken once more
    // with the exponential function in two halves around the power of two.
    let normal = |w: Complex<Real<T>>| Float::max(Float::abs(w.re), Float::abs(w.im)).is_normal();
    let scaled_and_shifted = |w: Complex<Real<T>>, a: Complex<Real<T>>| {
        let first = scaled(w);
        let direct = if normal(first) {
            shifted(first, a)
        } else {
            scaled(shifted(w, a))
        };
        if normal(direct) {
            return direct;
        }
        let half = real_of::<T>(0.5) * x0;
        let half_shift = Complex::new(half * a.re, half * a.im).exp();
        let by_halves = scaled(w * half_shift) * half_shift;
        if normal(by_halves) { by_halves } else { direct }
    };

    let n_terms = roots.len()
        + if split {
            roots.iter().filter(|&&z| is_negative_real::<T>(z)).count()
        } else {
            0
        };
    let mut exponents = Vec::with_capacity(n_terms);
    let mut sum_weights = Vec::with_capacity(n_terms);
    for (&z, &w) in roots.iter().zip(weights) {
        let w = Complex::new(w.real(), w.imag());
        if split && is_negative_real::<T>(z) {
            let pi = <Real<T> as Float>::atan(Real::<T>::one()) * real_of::<T>(4.0);
            let a = Complex::new(-Float::ln(-z.real()) / delta, -pi / delta);
            let half = real_of::<T>(0.5);
            let w = scaled_and_shifted(Complex::new(half * w.re, half * w.im), a);
            exponents.extend([a, a.conj()]);
            sum_weights.extend([w, w.conj()]);
        } else {
            // -log(z) / delta
            let mut a = Complex::new(-Float::ln(z.abs()) / delta, -z.arg() / delta);
            if crate::diag::wide("exponent") {
                // [DEBUG-86] the logarithm of the rounded root in double precision.
                let (z, h) = (crate::diag::w(z), crate::diag::r(delta));
                let to = |x: f64| <Real<T> as num_traits::NumCast>::from(x).unwrap();
                a = Complex::new(to(-z.norm().ln() / h), to(-z.arg() / h));
            }
            exponents.push(a);
            // The oracle leaves the weights as they are for `x0 = 0`, unless
            // it splits a root.
            sum_weights.push(if x0 == zero && !split {
                scaled(w)
            } else {
                scaled_and_shifted(w, a)
            });
        }
    }

    let finite = |z: &Complex<Real<T>>| Float::is_finite(z.re) && Float::is_finite(z.im);
    let breakdown = |stage| Error::NumericalBreakdown { stage };
    if !exponents.iter().all(finite) {
        return Err(breakdown(Stage::PronyRoots));
    }
    if !sum_weights.iter().all(finite) {
        return Err(breakdown(Stage::Weights));
    }
    Ok(ExponentialSum::from_finite_parts(exponents, sum_weights))
}

/// The empty sum.
pub(crate) fn empty_sum<T: Scalar>() -> ExponentialSum<Complex<Real<T>>> {
    ExponentialSum::from_finite_parts(Vec::new(), Vec::new())
}

/// The number `value` in the real type of the scalar `T`.
pub(crate) fn real_of<T: Scalar>(value: f64) -> Real<T> {
    <Real<T> as num_traits::NumCast>::from(value).expect("a finite number converts")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The eigenvalue solve reports a failure instead of returning: this is
    /// what a fit maps to `Error::NoConvergence` at the stage of the Prony
    /// roots. A fit never passes a matrix that is not finite; no finite
    /// matrix is known on which the iteration fails.
    fn the_eigenvalue_solve_fails_on_a_matrix_that_is_not_finite<T: Scalar>() {
        let n = 6;
        let mut matrix = vec![T::from_real(Real::<T>::one()); n * n];
        matrix[7] = T::from_real(Real::<T>::nan());
        let mut eigenvalues = vec![Complex::new(Real::<T>::zero(), Real::<T>::zero()); n];
        let mut scratch = Scratch::new();

        let result = T::eigenvalues(
            MatRef::from_column_major_slice(&matrix, n, n),
            &mut eigenvalues,
            scratch.stack(T::eigenvalues_scratch(n)),
        );

        assert!(result.is_err());
    }

    #[test]
    fn the_eigenvalue_solve_fails_on_a_matrix_that_is_not_finite_in_all_scalars() {
        the_eigenvalue_solve_fails_on_a_matrix_that_is_not_finite::<f32>();
        the_eigenvalue_solve_fails_on_a_matrix_that_is_not_finite::<Complex<f32>>();
        the_eigenvalue_solve_fails_on_a_matrix_that_is_not_finite::<f64>();
        the_eigenvalue_solve_fails_on_a_matrix_that_is_not_finite::<Complex<f64>>();
    }
}
