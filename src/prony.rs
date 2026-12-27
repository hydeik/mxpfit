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
use faer::traits::RealField;
use faer::{MatRef, Par};
use num_complex::Complex;
use num_traits::{Float, One, Zero};

use crate::error::{Error, Parameter, Stage};
use crate::exponential_sum::ExponentialSum;
use crate::pairwise::inner_product;
use crate::scalar::{Field, Real, Scalar};
use crate::scratch::{Scratch, refill};
use crate::storage::Storage;
use crate::vector_state::zero_upper;

/// The complex scalar over the real type of `T`, as a scalar of the crate:
/// `Complex<Real<T>>`.
pub(crate) type ComplexOf<T> = <T as Field>::Complex;

/// When a Prony root is zero, the spectral matrix counts as not existing if
/// $1 - \\| \nu \\|^2$, with $\nu^{\ast}$ the last row of the basis, is at most
/// this many times the machine epsilon. In 5800 fits of short samples with
/// such a root, in all four scalars, that number was at most 52 or more than
/// `1e5` (measured for issue #95).
const NO_SPECTRAL_MATRIX_FACTOR: f64 = 1000.0;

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
}

/// The buffers every solver needs in a fit of `max_terms` terms to
/// `n_samples` samples, beside those of its own: the complex samples, the
/// Prony roots and the weights. A solver adds its own buffers and checks the
/// sum before it allocates anything.
pub(crate) fn fit_storage<T: Scalar>(n_samples: usize, max_terms: usize) -> Storage {
    let (n, m) = (n_samples, max_terms);
    Storage::new()
        // The samples, the two residuals of that length of the conjugate
        // gradient iteration, and the right-hand side of the dense solve.
        .vectors::<ComplexOf<T>>(4, n)
        // The spectral matrix, and two more for its eigenvalues.
        .matrices::<T>(3, m, m)
        // The factorization of the Gramian, in double precision.
        .matrices::<Complex<f64>>(1, m, m)
        // Of the dense solve, the Vandermonde matrix, then the triangular
        // factor, its singular vectors on both sides and six matrices for
        // their computation.
        .matrices::<ComplexOf<T>>(3 + 6, m, m)
        .matrices::<ComplexOf<T>>(1, n, m)
}

/// The power of two $p$ of the largest sample, by the larger of the moduli
/// of its real and imaginary parts, which neither overflows nor underflows:
/// that part is $m \\, 2^p$ with $1 \\le m < 2$. Zero for samples that are
/// all zero, `None` when a sample is NaN or infinite.
pub(crate) fn power_of_two_of_the_largest<T: Scalar>(samples: &[T]) -> Option<i32> {
    let zero = Real::<T>::zero();
    let mut largest = zero;
    for x in samples {
        // A maximum would pass over a NaN.
        if !x.is_finite() {
            return None;
        }
        largest = Float::max(
            largest,
            Float::max(Float::abs(x.real()), Float::abs(x.imag())),
        );
    }
    Some(if largest == zero {
        0
    } else {
        Field::ilogb(largest)
    })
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
    /// The roots before
    /// [`discard_negative_real`](Self::discard_negative_real), those of
    /// `roots` and the negative real ones it discarded, in their order; empty
    /// when it discarded none.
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
    /// [`discard_negative_real`](Self::discard_negative_real) discarded,
    /// without those that [`discard_small_terms`](Self::discard_small_terms)
    /// discarded again. Empty when `discard_negative_real` discarded none.
    pub(crate) fn roots_with_negative_real(&self) -> &[ComplexOf<T>] {
        &self.roots_with_negative_real
    }

    /// Computes the Prony roots that belong to the signal subspace spanned
    /// by the orthonormal columns of `basis`: a basis of the dominant right
    /// singular subspace of the Hankel matrix. There are as many roots as
    /// columns, and none is zero: see
    /// [`replace_zero_roots`](Self::replace_zero_roots).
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
    /// The inner products of $G_0$ are pairwise sums: a root on the unit
    /// circle that is off by $d$ has its phase off by $N d$ at the end of
    /// the $N$ samples.
    ///
    /// # Panics
    ///
    /// If the columns of `basis` are not contiguous.
    ///
    /// # Errors
    ///
    /// - [`Error::NumericalBreakdown`] at the stage [`Stage::PronyRoots`]
    ///   when the spectral matrix is not finite, or when it has a root that
    ///   is zero and $1 - \\| \nu \\|^2$ is a rounding error;
    /// - [`Error::NoConvergence`] at that stage when the eigenvalue solve
    ///   fails.
    pub(crate) fn compute(
        &mut self,
        basis: MatRef<'_, T>,
        scratch: &mut Scratch,
    ) -> Result<(), Error> {
        let (nc, nterms) = (basis.nrows(), basis.ncols());
        let zero = T::zero_impl();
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
        let column = |j: usize| {
            let column = basis.col(j).try_as_col_major();
            column.expect("the columns are contiguous").as_slice()
        };
        for j in 0..nterms {
            for i in 0..nterms {
                spectral[at(i, j)] = inner_product(&column(i)[..nc - 1], &column(j)[1..]);
            }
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
        // With a last row of norm one the spectral matrix does not exist, but
        // rounding can leave it finite, and zero: that is no root of the
        // samples to replace.
        let no_spectral_matrix = Real::<T>::one() - nu_norm2
            <= real_of::<T>(NO_SPECTRAL_MATRIX_FACTOR) * <Real<T> as Float>::epsilon();
        if no_spectral_matrix && self.roots.iter().any(|&z| is_below_normal::<T>(z)) {
            return Err(Error::NumericalBreakdown {
                stage: Stage::PronyRoots,
            });
        }
        self.replace_zero_roots();
        Ok(())
    }

    /// [`replace_zero_roots`] on the roots of the last computation.
    /// [`compute`](Self::compute) has rejected the zero roots of a spectral
    /// matrix that does not exist before.
    fn replace_zero_roots(&mut self) {
        replace_zero_roots::<T>(&mut self.roots);
    }

    /// [`retain_representable_growth`] on the roots of the last computation.
    pub(crate) fn retain_representable_growth(&mut self, n_samples: usize) {
        retain_representable_growth::<T>(&mut self.roots, n_samples);
    }

    /// Discards the negative real roots of real samples: their exponents have
    /// the imaginary part $\pi / \delta$ and no conjugate partner, so their
    /// terms are not real. Does nothing for a complex scalar. Most of these
    /// roots do not belong to the samples. They are not lost: the fast method
    /// puts them back when the fit without them misses the samples
    /// (ADR 0007), see
    /// [`roots_with_negative_real`](Self::roots_with_negative_real).
    ///
    /// Port of the part of `prony_roots_on_unit_disk` that drops these roots.
    pub(crate) fn discard_negative_real(&mut self) {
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

/// Replaces the Prony roots with $|z| < \mathrm{MIN\_POSITIVE}$ of the
/// scalar, zero included, by its machine epsilon. The exponent of a zero
/// root is infinite. Whether such a root comes out as zero or as a
/// rounding error is chance, and the term of the replacement leaves a
/// rounding error of its weight in the second sample.
///
/// The replacement is not `MIN_POSITIVE`: the weights are multiplied by
/// $e^{x_0 a}$ with $a = -\ln |z| / \delta$, and would leave the range of
/// the scalar from $x_0$ of about $\pm \delta$ on.
///
/// A departure from the oracle, whose exponent is infinite.
pub(crate) fn replace_zero_roots<T: Scalar>(roots: &mut [ComplexOf<T>]) {
    let replacement =
        <ComplexOf<T> as Field>::from_re_im(<Real<T> as Float>::epsilon(), Real::<T>::zero());
    for z in roots {
        if is_below_normal::<T>(*z) {
            *z = replacement;
        }
    }
}

/// Drops the Prony roots whose growth $|z|^{N-1}$ over the $N$ samples,
/// `n_samples`, exceeds $1 / \mathrm{MIN\_POSITIVE}$ of the scalar, and
/// keeps the others in their order. The bound is that of the range of the
/// scalar, about a quarter of its largest number, and nothing else
/// decides: not the modulus of a root alone, nor the accuracy of the fit
/// (ADR 0009). The growth is compared by its logarithm $(N-1) \ln |z|$,
/// which cannot overflow. A root that is infinite is dropped too.
///
/// A departure from `prony_roots_on_unit_disk` of the oracle, which keeps
/// the roots with $|z| \le 1 + \sqrt{\varepsilon}$.
pub(crate) fn retain_representable_growth<T: Scalar>(
    roots: &mut Vec<ComplexOf<T>>,
    n_samples: usize,
) {
    let last = real_of::<T>((n_samples - 1) as f64);
    let bound = -Float::ln(Real::<T>::min_positive_value());
    roots.retain(|z| {
        // A product that is NaN keeps the root: that of a root that is
        // NaN, whose exponent is a breakdown and not a term to leave out
        // in silence. No root is zero here, see `replace_zero_roots`.
        let exceeds = last * Float::ln(z.abs()) > bound;
        !exceeds
    });
}

/// Whether the Prony root `z` is zero or below the normal numbers.
fn is_below_normal<T: Scalar>(z: ComplexOf<T>) -> bool {
    z.abs() < Real::<T>::min_positive_value()
}

/// Whether the Prony root `z` of real samples is a negative real number.
pub(crate) fn is_negative_real<T: Scalar>(z: ComplexOf<T>) -> bool {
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
            let a = Complex::new(-Float::ln(z.abs()) / delta, -z.arg() / delta);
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

/// The residual a solver reports for a sum that is not empty:
/// `largest_residual`, the largest modulus of the difference between the
/// samples and the sum, or `None` when a difference is not finite, relative
/// to the largest modulus of `samples`. These are the scaled samples of the
/// fit, not all zero.
pub(crate) fn relative_residual<T: Scalar>(
    largest_residual: Option<Real<T>>,
    samples: &[T],
) -> f64 {
    let largest_sample = samples
        .iter()
        .fold(Real::<T>::zero(), |largest, x| Float::max(largest, x.abs()));
    largest_residual
        .and_then(|residual| <f64 as num_traits::NumCast>::from(residual / largest_sample))
        .filter(|residual| residual.is_finite())
        .unwrap_or(f64::INFINITY)
}

/// The number `value` in the real type of the scalar `T`.
pub(crate) fn real_of<T: Scalar>(value: f64) -> Real<T> {
    <Real<T> as num_traits::NumCast>::from(value).expect("a finite number converts")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{C64, TestScalar};

    /// The bound on the growth of a root is `1 / MIN_POSITIVE` of the scalar,
    /// for every number of samples and every angle of the root; the angles
    /// include that of a negative real root, which is not discarded here.
    fn roots_are_kept_up_to_the_growth_the_scalar_can_hold<T: TestScalar>() {
        let ln_bound = -T::real_to_f64(Real::<T>::min_positive_value()).ln();
        for n_samples in [2, 64, 4096] {
            // The logarithm of the growth, relative to that of the bound.
            let root = |ratio: f64, angle: f64| {
                let modulus = (ratio * ln_bound / (n_samples - 1) as f64).exp();
                let z = C64::from_polar(modulus, angle);
                <ComplexOf<T> as Field>::from_re_im(T::real_from_f64(z.re), T::real_from_f64(z.im))
            };
            for angle in [0.0, 0.7, std::f64::consts::PI] {
                let kept = [root(-3.0, angle), root(0.0, angle), root(0.99, angle)];
                let mut prony_roots = PronyRoots::<T>::new();
                prony_roots.roots = vec![kept[0], root(1.01, angle), kept[1], kept[2]];

                prony_roots.retain_representable_growth(n_samples);

                assert_eq!(
                    prony_roots.roots(),
                    kept,
                    "{}: {n_samples} samples, angle {angle}",
                    T::TAG
                );
            }
        }
    }

    /// Zero and the roots below the normal numbers are replaced, also a
    /// negative one, which is then no negative real root; those from
    /// `MIN_POSITIVE` on are not touched.
    fn a_root_below_the_normal_numbers_is_replaced_by_epsilon<T: TestScalar>() {
        let tiny = T::real_to_f64(Real::<T>::min_positive_value());
        let root = |re: f64, im: f64| {
            <ComplexOf<T> as Field>::from_re_im(T::real_from_f64(re), T::real_from_f64(im))
        };
        let epsilon = root(T::EPSILON, 0.0);
        let mut prony_roots = PronyRoots::<T>::new();
        let unchanged = [
            root(tiny, 0.0),
            root(-tiny, 0.0),
            root(0.0, tiny),
            root(1.0e-17, 0.0),
            root(-0.5, 0.5),
        ];
        prony_roots.roots = vec![
            root(0.0, 0.0),
            root(-0.0, -0.0),
            root(0.5 * tiny, 0.0),
            root(-0.5 * tiny, 0.0),
            root(0.5 * tiny, -0.5 * tiny),
        ];
        prony_roots.roots.extend(unchanged);

        prony_roots.replace_zero_roots();

        assert_eq!(prony_roots.roots()[..5], [epsilon; 5], "{}", T::TAG);
        assert_eq!(prony_roots.roots()[5..], unchanged, "{}", T::TAG);
    }

    #[test]
    fn a_root_below_the_normal_numbers_is_replaced_by_epsilon_in_all_scalars() {
        a_root_below_the_normal_numbers_is_replaced_by_epsilon::<f32>();
        a_root_below_the_normal_numbers_is_replaced_by_epsilon::<Complex<f32>>();
        a_root_below_the_normal_numbers_is_replaced_by_epsilon::<f64>();
        a_root_below_the_normal_numbers_is_replaced_by_epsilon::<Complex<f64>>();
    }

    #[test]
    fn roots_are_kept_up_to_the_growth_the_scalar_can_hold_in_all_scalars() {
        roots_are_kept_up_to_the_growth_the_scalar_can_hold::<f32>();
        roots_are_kept_up_to_the_growth_the_scalar_can_hold::<Complex<f32>>();
        roots_are_kept_up_to_the_growth_the_scalar_can_hold::<f64>();
        roots_are_kept_up_to_the_growth_the_scalar_can_hold::<Complex<f64>>();
    }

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

    /// A sum whose values overflow on the grid has the residual infinity. So
    /// has one whose quotient by the largest sample overflows, which the
    /// scaled samples of a fit do not lead to.
    fn a_residual_that_is_not_finite_is_infinite<T: TestScalar>() {
        let samples = [T::from_parts(0.0, 0.0), T::from_parts(-0.5, 0.0)];
        let largest = Real::<T>::max_value();

        assert_eq!(relative_residual(None, &samples), f64::INFINITY);
        assert_eq!(relative_residual(Some(largest), &samples), f64::INFINITY);
        let residual = T::real_from_f64(0.125);
        assert_eq!(relative_residual(Some(residual), &samples), 0.25);
    }

    #[test]
    fn a_residual_that_is_not_finite_is_infinite_in_all_scalars() {
        a_residual_that_is_not_finite_is_infinite::<f32>();
        a_residual_that_is_not_finite_is_infinite::<Complex<f32>>();
        a_residual_that_is_not_finite_is_infinite::<f64>();
        a_residual_that_is_not_finite_is_infinite::<Complex<f64>>();
    }

    /// An infinite root, which ESPIRA-I can give, has a growth beyond every
    /// bound, whatever its angle.
    fn an_infinite_root_is_dropped<T: TestScalar>() {
        let (infinity, zero) = (Real::<T>::infinity(), Real::<T>::zero());
        let root = |re, im| <ComplexOf<T> as Field>::from_re_im(re, im);
        let one = root(Real::<T>::one(), zero);
        let mut roots = vec![root(infinity, zero), one, root(-infinity, infinity)];

        retain_representable_growth::<T>(&mut roots, 4);

        assert_eq!(roots, [one]);
    }

    #[test]
    fn an_infinite_root_is_dropped_in_all_scalars() {
        an_infinite_root_is_dropped::<f32>();
        an_infinite_root_is_dropped::<Complex<f32>>();
        an_infinite_root_is_dropped::<f64>();
        an_infinite_root_is_dropped::<Complex<f64>>();
    }
}
