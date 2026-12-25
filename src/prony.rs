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

    /// Refuses the dimensions, with [`Error::InvalidDimensions`], unless a
    /// vector of `len` values of the type `V` can be allocated; `None`
    /// stands for a length that overflowed.
    ///
    /// A solver calls this for its large buffers before it allocates
    /// anything, so that dimensions whose storage cannot be addressed are an
    /// error and not a panic (a number of bytes above `isize::MAX`). The
    /// vector is reserved and released again, without being written to.
    ///
    /// The check is no guarantee that the memory exists: an operating system
    /// that hands out address space before memory accepts a reservation far
    /// beyond the memory of the machine, and each buffer is checked on its
    /// own, not their sum. A solver of such dimensions fails, or exhausts
    /// the memory, when it writes to its storage.
    pub(crate) fn check_storage<V>(&self, len: Option<usize>) -> Result<(), Error> {
        let reserved = len.is_some_and(|len| Vec::<V>::new().try_reserve_exact(len).is_ok());
        if reserved {
            Ok(())
        } else {
            Err(Error::InvalidDimensions {
                n_samples: self.n_samples,
                window_len: self.rows,
                max_terms: self.max_terms,
            })
        }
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
    crate::diag::vz!(evd::evd_real(
        matrix,
        DiagMut::from_slice_mut(&mut re),
        DiagMut::from_slice_mut(&mut im),
        None,
        None,
        Par::Seq,
        stack,
        Default::default(),
    ))?;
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
    crate::diag::vz!(evd::evd_cplx(
        matrix,
        DiagMut::from_slice_mut(eigenvalues),
        None,
        None,
        Par::Seq,
        stack,
        Default::default(),
    ))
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
        }
    }

    /// The Prony roots of the last computation.
    pub(crate) fn roots(&self) -> &[ComplexOf<T>] {
        &self.roots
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
        } = self;
        roots.clear();
        if nc == 0 || nterms == 0 {
            return Ok(());
        }

        // G <- W0^H W1
        refill(spectral, nterms * nterms, zero);
        let at = |i: usize, j: usize| i + j * nterms;
        // Column by column: a product of two matrices goes through a kernel of
        // faer that allocates its packing buffers, a product with a vector
        // does not.
        let mut g = MatMut::from_column_major_slice_mut(spectral, nterms, nterms);
        for j in 0..nterms {
            crate::diag::vz!(matmul(
                g.rb_mut().get_mut(.., j..j + 1),
                Accum::Replace,
                basis.get(..nc - 1, ..).adjoint(),
                basis.get(1.., j..j + 1),
                one,
                Par::Seq,
            ));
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
        Ok(())
    }

    /// Keeps the Prony roots in the unit disk, $|z| \le 1 + \mathrm{tolerance}$,
    /// in their order. For a real scalar the negative real roots are dropped
    /// as well: their exponents have the imaginary part $\pi / \delta$ and no
    /// conjugate partner, so their terms are not real.
    ///
    /// Port of `prony_roots_on_unit_disk`.
    pub(crate) fn retain_unit_disk(&mut self, tolerance: Real<T>) {
        let epsilon = <Real<T> as Float>::epsilon();
        let zero = Real::<T>::zero();
        let bound = Real::<T>::one() + tolerance;
        self.roots.retain(|z| {
            if z.abs() <= bound {
                !T::IS_REAL || !(Float::abs(z.imag()) < epsilon && z.real() < zero)
            } else {
                false
            }
        });
    }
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
/// real samples, a negative real root becomes the two terms with the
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
    let epsilon = <Real<T> as Float>::epsilon();
    let Grid { x0, delta } = grid;
    let is_negative_real = |z: ComplexOf<T>| z.real() < zero && Float::abs(z.imag()) < epsilon;
    let split = split_negative_real_roots && roots.iter().any(|&z| is_negative_real(z));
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
            roots.iter().filter(|&&z| is_negative_real(z)).count()
        } else {
            0
        };
    let mut exponents = Vec::with_capacity(n_terms);
    let mut sum_weights = Vec::with_capacity(n_terms);
    for (&z, &w) in roots.iter().zip(weights) {
        let w = Complex::new(w.real(), w.imag());
        if split && is_negative_real(z) {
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

fn real_of<T: Scalar>(value: f64) -> Real<T> {
    <Real<T> as num_traits::NumCast>::from(value).expect("a small constant converts")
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
