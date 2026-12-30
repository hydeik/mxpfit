//! Balanced truncation of an exponential sum.
//!
//! For an exponential sum
//!
//! $$ f(x) = \sum_{j=1}^{n} w_j \\, e^{-a_j x}, \qquad \operatorname{Re} a_j > 0, $$
//!
//! and an accuracy $\varepsilon > 0$, the truncation finds a sum
//! $\hat f$ of $k \le n$ terms that stays close to $f$. The Laplace
//! transform of $f$ is the sum of poles $F(s) = \sum_j w_j / (s + a_j)$, the
//! transfer function of a linear system whose controllability Gramian
//!
//! $$ C_{ij} = \frac{\sqrt{w_i} \\, \overline{\sqrt{w_j}}}{a_i + \overline{a_j}} $$
//!
//! is a self-adjoint quasi-Cauchy matrix. The steps, those of
//! `cpp/include/mxpfit/balanced_truncation.hpp` (of the C++ library, at the
//! tag `cpp-final` of the repository):
//!
//! 1. the rank-revealing decomposition $C \approx X D^2 X^{\ast}$ of the
//!    Gramian, stopped at the pivot below $\varepsilon \\, u^2$, with $u$
//!    the machine epsilon;
//! 2. the con-eigenvalue decomposition $C = \overline{U} \\, \Sigma \\, U^{T}$
//!    from the factors $X$ and $D$. The con-eigenvalues
//!    $\sigma_1 \ge \sigma_2 \ge \dots$ are the Hankel singular values of the
//!    system;
//! 3. the number of terms $k$: the smallest one with
//!    $2 \sum_{i > k} \sigma_i \le \varepsilon \\, \sigma_1$;
//! 4. the projection on the $k$ leading con-eigenvectors $U_k$:
//!    $A_1 = U_k^{\ast} \operatorname{diag}(a) \\, \overline{U_k}$ and
//!    $b_1 = U_k^{\ast} \sqrt{w}$;
//! 5. the eigenvalue decomposition $A_1 = V \Lambda V^{T}$ with
//!    $V^{T} V = I$ of the symmetric matrix $A_1$. The eigenvalues are the
//!    exponents of $\hat f$, the squares of the entries of $V^{T} b_1$ its
//!    weights.
//!
//! The eigenvalue decomposition is that of faer: the self-adjoint one for a
//! real scalar, the general one for a complex scalar, where the oracle calls
//! `Eigen::SelfAdjointEigenSolver` and `Eigen::ComplexEigenSolver`.
//!
//! 1. K. Xu and S. Jiang, "A bootstrap method for sum-of-poles
//!    approximations", J. Sci. Comput. **55** (2013) 16-39.
//! 2. T. S. Haut and G. Beylkin, "Fast and accurate con-eigenvalue algorithm
//!    for optimal rational approximations", SIAM J. Matrix Anal. Appl. **33**
//!    (2012) 1101-1125.

use faer::diag::DiagMut;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::evd::{self, ComputeEigenvectors, EvdError};
use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, MatRef, Par};
use num_complex::Complex;
use num_traits::{Float, One, Zero};

use crate::coneigensolver::self_adjoint_coneigensolver;
use crate::error::{Error, Parameter, Stage};
use crate::exponential_sum::{ExponentialSum, ExponentialSumRef};
use crate::quasi_cauchy_rrd::self_adjoint_quasi_cauchy_rrd;
use crate::scalar::{Field, Real, Scalar};
use crate::storage::Storage;
use crate::vector_state::zero_upper;

/// What the last truncation of a [`BalancedTruncation`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct TruncationInfo {
    /// The rank of the rank-revealing decomposition of the Gramian: the
    /// number of con-eigenvalues that were computed.
    pub rrd_rank: usize,
    /// The number of terms of the truncated sum.
    pub retained_terms: usize,
    /// The number of sweeps of the one-sided Jacobi SVD inside the
    /// con-eigensolver.
    pub jacobi_sweeps: usize,
    /// `true` when the one-sided Jacobi SVD stopped at its limit of
    /// `rrd_rank (rrd_rank - 1) / 2` sweeps instead of meeting its stopping
    /// test. The result is accepted all the same.
    pub sweep_limit_reached: bool,
}

/// Truncation of an exponential sum to a sum with fewer terms, by the
/// balanced truncation method with the accurate con-eigensolver of Haut and
/// Beylkin.
///
/// Given the sum $f(x) = \sum_{j=1}^{n} w_j \\, e^{-a_j x}$ with
/// $\operatorname{Re} a_j > 0$ and an accuracy $\varepsilon$,
/// [`truncate`](Self::truncate) returns a sum $\hat f$ of at most $n$ terms.
/// The number of terms is the smallest $k$ for which the Hankel singular
/// values $\sigma_1 \ge \sigma_2 \ge \dots$ of the sum satisfy
/// $2 \sum_{i > k} \sigma_i \le \varepsilon \\, \sigma_1$; the left-hand side
/// is the error bound of the balanced truncation. The accuracy is thus
/// relative to the largest Hankel singular value, not an absolute bound on
/// $|f - \hat f|$.
///
/// The exponents and weights of the truncated sum are in general all
/// different from those of the original one, and they come in no particular
/// order.
///
/// A value holds the work buffers of the truncation and can be used for any
/// number of sums, of any length. For a single truncation there is the
/// function [`balanced_truncation`].
///
/// # Real scalars
///
/// The method takes the square roots of the weights. A sum with a real
/// scalar must therefore have non-negative weights; a real-valued sum with a
/// negative weight has to be truncated with the complex scalar.
///
/// # Single precision
///
/// In single precision, Hankel singular values below about `1e-19` are
/// computed as zero. They belong to the terms that are discarded.
///
/// The small numbers behind them make subnormal products in every sweep of
/// the one-sided Jacobi SVD, and on Intel processors an operation on
/// subnormal numbers takes tens of times as long as one on normal numbers. A
/// single precision truncation whose SVD runs to its limit of sweeps
/// ([`TruncationInfo::sweep_limit_reached`]) is therefore several times
/// slower there than on AMD or Apple processors. Flushing subnormal numbers
/// to zero (the FTZ and DAZ modes of the processor) removes the cost but
/// changes the results; the crate does not set these modes and is not tested
/// with them.
#[derive(Clone, Debug)]
pub struct BalancedTruncation<T: Scalar> {
    /// The square roots of the weights.
    sqrt_weights: Vec<T>,
    /// The diagnostics of the last call, when it succeeded.
    last: Option<TruncationInfo>,
}

impl<T: Scalar> Default for BalancedTruncation<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Scalar> BalancedTruncation<T> {
    /// Creates a truncation. Nothing is allocated before the first call of
    /// [`truncate`](Self::truncate).
    pub fn new() -> Self {
        Self {
            sqrt_weights: Vec::new(),
            last: None,
        }
    }

    /// Truncates `sum` to the accuracy `eps`.
    ///
    /// A sum without terms, or with weights that are all zero, gives a sum
    /// without terms.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidParameter`] with [`Parameter::Eps`] when `eps` is
    ///   not a positive finite number;
    /// - [`Error::StorageTooLarge`] when an estimate of the storage,
    ///   for a truncation of this number of terms that discards none, exceeds
    ///   `isize::MAX` bytes. The bound is on the address space: without the
    ///   memory for a storage within it, the call aborts the process, see
    ///   [Memory](crate#memory);
    /// - [`Error::ExponentNotInRightHalfPlane`] when the real part of an
    ///   exponent is not positive, and [`Error::NegativeWeight`] when a
    ///   weight of a sum with a real scalar is negative; each with the index
    ///   of the first such term, and the former when both hold for it;
    /// - [`Error::NoConvergence`] when the eigenvalue decomposition of the
    ///   projected matrix does not converge;
    /// - [`Error::NumericalBreakdown`] when the computation leaves the
    ///   finite numbers although the input is finite, as it does when an
    ///   element of the Gramian or the square of a Hankel singular value
    ///   overflows. A sum that is returned has finite
    ///   exponents and weights only.
    ///
    /// The stage of the last two is [`Stage::Truncation`]. After an error
    /// the value can be used again, and
    /// [`last_truncation`](Self::last_truncation) returns `None`.
    pub fn truncate(
        &mut self,
        sum: ExponentialSumRef<'_, T>,
        eps: Real<T>,
    ) -> Result<ExponentialSum<T>, Error> {
        self.last = None;
        check_accuracy_and_storage::<T>(sum.len(), eps)?;
        check_terms(sum)?;
        self.run(sum, eps)
    }

    /// Truncates `sum` to the accuracy `eps` without the scan over its
    /// terms: for a sum that is known to have its exponents in the right
    /// half-plane and, with a real scalar, no negative weight.
    ///
    /// For such a sum the result is that of [`truncate`](Self::truncate).
    /// For any other sum the call still returns without a panic, and a sum
    /// that it returns has finite exponents and weights; but that sum may
    /// have nothing to do with the one given.
    ///
    /// # Errors
    ///
    /// Those of [`truncate`](Self::truncate) except
    /// [`Error::ExponentNotInRightHalfPlane`] and [`Error::NegativeWeight`].
    /// The estimate of the storage is checked as in `truncate`: a bound
    /// on the address space, within which a lack of memory still aborts the
    /// process, see [Memory](crate#memory).
    pub fn truncate_unchecked(
        &mut self,
        sum: ExponentialSumRef<'_, T>,
        eps: Real<T>,
    ) -> Result<ExponentialSum<T>, Error> {
        self.last = None;
        check_accuracy_and_storage::<T>(sum.len(), eps)?;
        self.run(sum, eps)
    }

    /// The diagnostics of the last call of [`truncate`](Self::truncate) or
    /// [`truncate_unchecked`](Self::truncate_unchecked); `None` before the
    /// first call and after a call that failed.
    pub fn last_truncation(&self) -> Option<&TruncationInfo> {
        self.last.as_ref()
    }

    /// The truncation proper, after the checks of the input.
    fn run(
        &mut self,
        sum: ExponentialSumRef<'_, T>,
        eps: Real<T>,
    ) -> Result<ExponentialSum<T>, Error> {
        let (truncated, info) = truncate_sum(sum, eps, &mut self.sqrt_weights)?;
        self.last = Some(info);
        Ok(truncated)
    }
}

/// Truncates `sum` to the accuracy `eps` with a [`BalancedTruncation`]
/// created for this one call.
///
/// # Errors
///
/// Those of [`BalancedTruncation::truncate`].
pub fn balanced_truncation<T: Scalar>(
    sum: ExponentialSumRef<'_, T>,
    eps: Real<T>,
) -> Result<ExponentialSum<T>, Error> {
    BalancedTruncation::new().truncate(sum, eps)
}

/// The checks of a truncation of `n_terms` terms that do not look at the
/// terms: `eps` must be a positive finite number, and the matrices must not
/// have more bytes together than an allocation can have, in a truncation that
/// discards no term.
fn check_accuracy_and_storage<T: Scalar>(n_terms: usize, eps: Real<T>) -> Result<(), Error> {
    if !(eps > Zero::zero() && Float::is_finite(eps)) {
        return Err(Error::InvalidParameter(Parameter::Eps));
    }
    // The matrices held at the same time at the end of a truncation that
    // discards no term: the factor of the Gramian, the con-eigenvectors, the
    // two of the projection and the eigenvectors, and three for the
    // eigenvalue decomposition. For a complex scalar that decomposition has
    // its argument and its result in two matrices more. The con-eigensolver
    // before it holds fewer.
    let count = if T::IS_REAL { 8 } else { 10 };
    Storage::new()
        .matrices::<T>(count, n_terms, n_terms)
        .check()
}

/// The preconditions of the truncation on the terms of the sum: exponents
/// in the right half-plane and, for a real scalar, no negative weight (the
/// method takes the square roots of the weights).
fn check_terms<T: Scalar>(sum: ExponentialSumRef<'_, T>) -> Result<(), Error> {
    let zero: Real<T> = Zero::zero();
    for (index, (exponent, weight)) in sum.terms().enumerate() {
        if exponent.real() <= zero {
            return Err(Error::ExponentNotInRightHalfPlane { index });
        }
        if T::IS_REAL && weight.real() < zero {
            return Err(Error::NegativeWeight { index });
        }
    }
    Ok(())
}

/// The error of a truncation that left the finite numbers.
const BREAKDOWN: Error = Error::NumericalBreakdown {
    stage: Stage::Truncation,
};

/// A port of `BalancedTruncation::compute`. `sqrt_weights` is a work buffer.
fn truncate_sum<T: Scalar>(
    sum: ExponentialSumRef<'_, T>,
    eps: Real<T>,
    sqrt_weights: &mut Vec<T>,
) -> Result<(ExponentialSum<T>, TruncationInfo), Error> {
    let zero = T::from_real(Zero::zero());
    let one = T::from_real(One::one());
    let exponents = sum.exponents();
    let n = exponents.len();

    // The controllability Gramian C(i, j) = b(i) conj(b(j)) / (a(i) + conj(a(j)))
    // with b = sqrt(w) is a self-adjoint quasi-Cauchy matrix. Its partial
    // Cholesky decomposition is C = X D^2 X^H.
    sqrt_weights.clear();
    sqrt_weights.extend(sum.weights().iter().map(|&weight| sqrt(weight)));
    let b = &sqrt_weights[..];

    let machine_eps = <Real<T> as Float>::epsilon();
    let rrd = self_adjoint_quasi_cauchy_rrd(b, exponents, eps * machine_eps * machine_eps);
    let mut info = TruncationInfo {
        rrd_rank: rrd.rank(),
        retained_terms: 0,
        jacobi_sweeps: 0,
        sweep_limit_reached: false,
    };
    let empty = |info| Ok((ExponentialSum::<T>::new(Vec::new(), Vec::new())?, info));
    if rrd.rank() == 0 {
        return empty(info);
    }
    // Factors that are not finite cannot give a finite sum; the
    // con-eigensolver would run its sweeps on them for nothing.
    let x_is_finite = (0..rrd.rank()).all(|j| (0..n).all(|i| rrd.x[(i, j)].is_finite()));
    if !(x_is_finite && rrd.d.iter().all(|&d| Float::is_finite(d))) {
        return Err(BREAKDOWN);
    }

    // The con-eigenvalue decomposition C = conj(U) S U^T of the Gramian. The
    // con-eigenvalues are the Hankel singular values of the system.
    let coneigen = self_adjoint_coneigensolver(rrd.x.as_ref(), &rrd.d);
    info.jacobi_sweeps = coneigen.sweeps.count;
    info.sweep_limit_reached = coneigen.sweeps.limit_reached;

    let k = retained_terms(&coneigen.values, eps)?;
    if k == 0 {
        return empty(info);
    }
    let (_, u) = coneigen.retained(k);

    // The state space transformation by U:
    //   A1 = U^H diag(a) conj(U),  b1 = U^H b.
    let scaled = Mat::<T>::from_fn(n, k, |i, j| exponents[i] * u[(i, j)].conj());
    let mut a1 = Mat::<T>::zeros(k, k);
    matmul(
        a1.as_mut(),
        Accum::Replace,
        u.adjoint(),
        scaled.as_ref(),
        one,
        Par::Seq,
    );
    zero_upper();
    let b1: Vec<T> = (0..k)
        .map(|j| {
            let mut entry = zero;
            for i in 0..n {
                entry += u[(i, j)].conj() * b[i];
            }
            entry
        })
        .collect();
    if !(0..k).all(|j| (0..k).all(|i| a1[(i, j)].is_finite())) {
        return Err(BREAKDOWN);
    }

    // A1 is symmetric: A1 = V diag(lambda) V^T with V^T V = I. The
    // transformation by V gives the truncated sum: the exponents lambda and
    // the weights square(V^T b1).
    let (eigenvalues, v) = symmetric_eigen(a1.as_ref()).map_err(|_| Error::NoConvergence {
        stage: Stage::Truncation,
    })?;
    let weights: Vec<T> = (0..k)
        .map(|j| {
            let mut entry = zero;
            for i in 0..k {
                entry += v[(i, j)] * b1[i];
            }
            entry * entry
        })
        .collect();

    info.retained_terms = k;
    // A sum is finite by its invariant, so this is the check of the output.
    let truncated = ExponentialSum::new(eigenvalues, weights).map_err(|_| BREAKDOWN)?;
    Ok((truncated, info))
}

/// The number of terms to retain: the smallest `k` with
/// `2 (sigma[k] + sigma[k + 1] + ...) <= eps * sigma[0]`, the left-hand side
/// being the bound on the error of the truncation.
///
/// The con-eigenvalues `sigma` must be in descending order and not negative,
/// and `eps` must not be negative. The retained con-eigenvalues are then all
/// positive. No con-eigenvalues give no terms.
///
/// # Errors
///
/// [`BREAKDOWN`] when a con-eigenvalue is not finite.
fn retained_terms<R: Float>(sigma: &[R], eps: R) -> Result<usize, Error> {
    // A con-eigenvalue that is not finite (the con-eigensolver squares them,
    // which can overflow) would make the bound below hold for every k, an
    // infinite or NaN tail not being larger than an infinite or NaN
    // tolerance, and the sum come out empty.
    if !sigma.iter().all(|value| value.is_finite()) {
        return Err(BREAKDOWN);
    }
    let Some(&largest) = sigma.first() else {
        return Ok(0);
    };
    let tolerance = eps * largest;
    // The tail is summed from the smallest con-eigenvalue up.
    let mut tail = R::zero();
    let mut k = sigma.len();
    while k > 0 {
        tail = tail + sigma[k - 1];
        if tail + tail > tolerance {
            break;
        }
        k -= 1;
    }
    Ok(k)
}

/// The eigenvalues and eigenvectors of the symmetric matrix `a`, not
/// conjugated for a complex scalar: `a = V diag(lambda) V^T` with
/// `V^T V = I`.
///
/// For a real scalar it is the self-adjoint eigenvalue decomposition, which
/// reads the lower triangle of `a`. For a complex scalar it is the general
/// one, with each eigenvector `v` scaled so that `v^T v = 1`.
fn symmetric_eigen<T: Scalar>(a: MatRef<'_, T>) -> Result<(Vec<T>, Mat<T>), EvdError> {
    let n = a.nrows();
    let par = Par::Seq;
    let compute = ComputeEigenvectors::Yes;
    let zero = T::from_real(Zero::zero());
    let mut values = vec![zero; n];
    let mut vectors = Mat::<T>::zeros(n, n);

    if T::IS_REAL {
        let mut buffer = MemBuffer::new(evd::self_adjoint_evd_scratch::<T>(
            n,
            compute,
            par,
            Default::default(),
        ));
        let decomposition = evd::self_adjoint_evd(
            a,
            DiagMut::from_slice_mut(&mut values),
            Some(vectors.as_mut()),
            par,
            MemStack::new(&mut buffer),
            Default::default(),
        );
        zero_upper();
        decomposition?;
        return Ok((values, vectors));
    }

    // The general eigenvalue decomposition of faer is written for
    // `Complex<R>`, which is what `T` is here.
    let complex_zero = Complex::new(Zero::zero(), Zero::zero());
    let a = Mat::<Complex<Real<T>>>::from_fn(n, n, |i, j| {
        Complex::new(a[(i, j)].real(), a[(i, j)].imag())
    });
    let mut complex_values = vec![complex_zero; n];
    let mut complex_vectors = Mat::<Complex<Real<T>>>::zeros(n, n);
    let mut buffer = MemBuffer::new(evd::evd_scratch::<Complex<Real<T>>>(
        n,
        ComputeEigenvectors::No,
        compute,
        par,
        Default::default(),
    ));
    let decomposition = evd::evd_cplx(
        a.as_ref(),
        DiagMut::from_slice_mut(&mut complex_values),
        None,
        Some(complex_vectors.as_mut()),
        par,
        MemStack::new(&mut buffer),
        Default::default(),
    );
    zero_upper();
    decomposition?;

    for j in 0..n {
        values[j] = T::from_re_im(complex_values[j].re, complex_values[j].im);
        // Enforce v^T v = 1.
        let mut t = zero;
        for i in 0..n {
            let entry = complex_vectors[(i, j)];
            let entry = T::from_re_im(entry.re, entry.im);
            vectors[(i, j)] = entry;
            t += entry * entry;
        }
        let scale = Field::div(T::from_real(One::one()), sqrt(t));
        for i in 0..n {
            vectors[(i, j)] *= scale;
        }
    }
    Ok((values, vectors))
}

/// The square root of `z` as the oracle takes it of the weights
/// (`Eigen::Array::sqrt`): for a real scalar that of the real number, NaN
/// when it is negative; for a complex scalar the principal value by the
/// formulas of Eigen's `psqrt_complex`, in its order of operations.
///
/// With $l = |z|$ and $\rho = \sqrt{(|x| + l) / 2}$ the root of $z = x + i y$
/// is $\rho + i \, y / (2 \rho)$ for $x \ge 0$ and
/// $|y| / (2 \rho) + i \operatorname{sign}(y) \, \rho$ for $x < 0$.
fn sqrt<T: Scalar>(z: T) -> T {
    let (x, y) = (z.real(), z.imag());
    if T::IS_REAL {
        return T::from_real(Float::sqrt(x));
    }
    let zero: Real<T> = Zero::zero();
    let one: Real<T> = One::one();
    let half = one / (one + one);

    // The modulus, scaled by the larger component.
    let (abs_x, abs_y) = (Float::abs(x), Float::abs(y));
    let (larger, smaller) = (Float::max(abs_x, abs_y), Float::min(abs_x, abs_y));
    let modulus = if smaller == zero {
        larger
    } else {
        let ratio = smaller / larger;
        larger * Float::sqrt(Float::mul_add(ratio, ratio, one))
    };

    let rho = Float::sqrt(half * (abs_x + modulus));
    let eta = if larger == zero {
        zero
    } else {
        half * (y / rho)
    };
    if x < zero {
        T::from_re_im(Float::abs(eta), Float::copysign(rho, y))
    } else {
        T::from_re_im(rho, eta)
    }
}

#[cfg(test)]
mod tests {
    use num_traits::{NumCast, ToPrimitive};
    use serde_json::Value;

    use super::*;
    use crate::test_support::TestScalar;
    use crate::{allocations, fixtures};

    /// The check both entry points begin with, on a number of terms alone:
    /// a sum of so many terms is not created here.
    fn only_a_number_of_terms_whose_matrices_are_too_large_is_refused<T: TestScalar>() {
        let eps = <Real<T> as Float>::epsilon();
        // A matrix of this order has fewer bytes than an allocation can
        // have, and the truncation holds more than one.
        let order = (0.9 * (isize::MAX as f64 / size_of::<T>() as f64).sqrt()) as usize;
        assert!(order * order * size_of::<T>() < isize::MAX as usize);
        // The square of the second is not a `usize`.
        let too_large = [order, 1 << (usize::BITS / 2), usize::MAX];
        // Ten matrices of the last order fill four fifths of the largest
        // allocation.
        let largest_of_ten = (isize::MAX as f64 / (10 * size_of::<T>()) as f64).sqrt();
        let accepted = [0, 1, (0.9 * largest_of_ten) as usize];

        let allocations = allocations::count(|| {
            for n_terms in too_large {
                assert_eq!(
                    check_accuracy_and_storage::<T>(n_terms, eps),
                    Err(Error::StorageTooLarge)
                );
            }
            for n_terms in accepted {
                assert_eq!(check_accuracy_and_storage::<T>(n_terms, eps), Ok(()));
            }
        });

        assert_eq!(allocations, 0);
    }

    #[test]
    fn only_a_number_of_terms_whose_matrices_are_too_large_is_refused_in_all_scalars() {
        only_a_number_of_terms_whose_matrices_are_too_large_is_refused::<f32>();
        only_a_number_of_terms_whose_matrices_are_too_large_is_refused::<Complex<f32>>();
        only_a_number_of_terms_whose_matrices_are_too_large_is_refused::<f64>();
        only_a_number_of_terms_whose_matrices_are_too_large_is_refused::<Complex<f64>>();
    }

    fn real<R: Float>(x: f64) -> R {
        NumCast::from(x).unwrap()
    }

    /// Calls [`retained_terms`], and checks that the con-eigenvalues it
    /// retains are all positive.
    fn retained_of<R: Float>(sigma: &[R], eps: R) -> Result<usize, Error> {
        let retained = retained_terms(sigma, eps);
        if let Ok(k) = retained {
            assert!(sigma[..k].iter().all(|&value| value > R::zero()));
        }
        retained
    }

    /// The numbers are sums of few powers of two, so that the sums and the
    /// tolerances at the bound are exact.
    fn the_discarded_tail_is_the_longest_one_within_the_bound<R: Float>() {
        let u = R::epsilon();
        let below_one = R::one() - u / real(2.0);
        let sigma: [R; 5] = [8.0, 2.0, 0.5, 0.25, 0.25].map(real);

        // Twice the last three is 2, twice the last four 6 and twice all of
        // them 22, where the largest is 8.
        for (eps, at_the_bound) in [(0.25, 2), (0.75, 1), (2.75, 0)] {
            let eps: R = real(eps);
            assert_eq!(retained_of(&sigma, eps), Ok(at_the_bound));
            assert_eq!(retained_of(&sigma, eps * below_one), Ok(at_the_bound + 1));
        }

        // The tail above the bound by the last digit, with the same `eps`.
        let mut above = sigma;
        above[2] = above[2] * (R::one() + u + u);
        assert_eq!(retained_of(&above, real(0.25)), Ok(3));

        // Far from the bound on either side.
        assert_eq!(retained_of(&sigma, u), Ok(5));
        assert_eq!(retained_of(&sigma, real(100.0)), Ok(0));
    }

    fn con_eigenvalues_of_zero_are_not_retained<R: Float>() {
        let zero = R::zero();
        let small: R = real(1.0e-20);
        // The product of this `eps` and `small` underflows to zero.
        let smallest = R::min_positive_value();
        assert!(smallest * small == zero);

        for eps in [real(1.0e-3), smallest] {
            assert_eq!(retained_of(&[small, small, zero, zero], eps), Ok(2));
            assert_eq!(retained_of(&[zero, zero, zero], eps), Ok(0));
        }
    }

    fn no_con_eigenvalues_give_no_terms<R: Float>() {
        assert_eq!(retained_of::<R>(&[], real(1.0e-3)), Ok(0));
    }

    /// Without the check no term would be retained when the largest
    /// con-eigenvalue is not finite. The value is in the other places too: the
    /// check does not rely on the order.
    fn a_con_eigenvalue_that_is_not_finite_is_a_numerical_breakdown<R: Float>() {
        let (one, zero) = (R::one(), R::zero());
        for value in [R::infinity(), R::nan()] {
            for sigma in [
                &[value][..],
                &[value, one, zero],
                &[value, value, one],
                &[one, value, zero],
                &[one, one, value],
            ] {
                for eps in [1.0e-8, 1.0e-3, 10.0] {
                    assert_eq!(retained_of(sigma, real(eps)), Err(BREAKDOWN));
                }
            }
        }
    }

    #[test]
    fn the_discarded_tail_is_the_longest_one_within_the_bound_in_both_precisions() {
        the_discarded_tail_is_the_longest_one_within_the_bound::<f32>();
        the_discarded_tail_is_the_longest_one_within_the_bound::<f64>();
    }

    #[test]
    fn con_eigenvalues_of_zero_are_not_retained_in_both_precisions() {
        con_eigenvalues_of_zero_are_not_retained::<f32>();
        con_eigenvalues_of_zero_are_not_retained::<f64>();
    }

    #[test]
    fn no_con_eigenvalues_give_no_terms_in_both_precisions() {
        no_con_eigenvalues_give_no_terms::<f32>();
        no_con_eigenvalues_give_no_terms::<f64>();
    }

    #[test]
    fn a_con_eigenvalue_that_is_not_finite_is_a_numerical_breakdown_in_both_precisions() {
        a_con_eigenvalue_that_is_not_finite_is_a_numerical_breakdown::<f32>();
        a_con_eigenvalue_that_is_not_finite_is_a_numerical_breakdown::<f64>();
    }

    fn to_f64<R: ToPrimitive>(x: R) -> f64 {
        x.to_f64().unwrap()
    }

    fn to_c64<T: Scalar>(z: T) -> Complex<f64> {
        Complex::new(to_f64(z.real()), to_f64(z.imag()))
    }

    /// The exponential sum stored in a section of a fixture.
    fn parse_sum<T: TestScalar>(section: &Value) -> ExponentialSum<T> {
        let vector = |key: &str| -> Vec<T> {
            section[key]
                .as_array()
                .unwrap()
                .iter()
                .map(T::from_fixture)
                .collect()
        };
        let sum = ExponentialSum::new(vector("exponents"), vector("weights")).unwrap();
        assert_eq!(
            sum.as_ref().len() as u64,
            section["n_terms"].as_u64().unwrap()
        );
        sum
    }

    /// The terms of a sum in double precision.
    fn terms_c64<T: Scalar>(sum: &ExponentialSum<T>) -> Vec<(Complex<f64>, Complex<f64>)> {
        sum.as_ref()
            .terms()
            .map(|(exponent, weight)| (to_c64(exponent), to_c64(weight)))
            .collect()
    }

    /// How far a truncated sum is from that of the oracle, measured on the
    /// grid of the fixture.
    #[derive(Debug)]
    struct Deviation {
        /// The requested accuracy.
        eps: f64,
        /// The largest modulus of the original sum.
        scale: f64,
        /// The largest difference of the values from those of the oracle's
        /// sum.
        values: f64,
        /// The largest difference of the values from those of the original
        /// sum.
        truncation_error: f64,
        /// The same for the oracle's sum.
        oracle_truncation_error: f64,
        /// The largest distance of an exponent from the nearest exponent of
        /// the oracle, relative to the modulus of the latter.
        exponents: f64,
        /// The largest difference of a weight from the weight the oracle has
        /// at the nearest exponent, relative to the largest modulus of a
        /// weight of the oracle.
        weights: f64,
    }

    fn deviation_from_the_oracle<T: TestScalar>() -> Option<Deviation> {
        let name = format!("end_to_end/balanced_truncation_{}.json", T::TAG);
        let fixture = fixtures::load(&name)?;
        let original = parse_sum::<T>(&fixture.input);
        let expected = parse_sum::<T>(&fixture.output);
        let eps = fixtures::real(&fixture.input["threshold"]).unwrap();

        let truncated =
            balanced_truncation(original.as_ref(), NumCast::from(eps).unwrap()).unwrap();

        // The same number of terms.
        assert_eq!(truncated.as_ref().len(), expected.as_ref().len(), "{name}");
        let original = terms_c64(&original);
        let got = terms_c64(&truncated);
        let want = terms_c64(&expected);

        // The values on the grid, all evaluated in double precision.
        let grid = &fixture.diagnostics;
        let (xmin, xmax) = (
            fixtures::real(&grid["grid_xmin"]).unwrap(),
            fixtures::real(&grid["grid_xmax"]).unwrap(),
        );
        let size = grid["grid_size"].as_u64().unwrap();
        let value = |terms: &[(Complex<f64>, Complex<f64>)], x: f64| -> Complex<f64> {
            terms.iter().map(|&(a, w)| w * (-a * x).exp()).sum()
        };
        let (mut scale, mut values) = (0.0f64, 0.0f64);
        let (mut truncation_error, mut oracle_truncation_error) = (0.0f64, 0.0f64);
        for i in 0..size {
            let x = xmin + (xmax - xmin) * (i as f64) / ((size - 1) as f64);
            let (f, f_got, f_want) = (value(&original, x), value(&got, x), value(&want, x));
            scale = scale.max(f.norm());
            values = values.max((f_got - f_want).norm());
            truncation_error = truncation_error.max((f_got - f).norm());
            oracle_truncation_error = oracle_truncation_error.max((f_want - f).norm());
        }

        // Exponents and weights, paired by nearest exponent.
        let largest_weight = want.iter().map(|&(_, w)| w.norm()).fold(0.0, f64::max);
        let (mut exponents, mut weights) = (0.0f64, 0.0f64);
        let mut paired = vec![false; want.len()];
        for &(a, w) in &got {
            let (nearest, &(a_want, w_want)) = want
                .iter()
                .enumerate()
                .min_by(|(_, p), (_, q)| (p.0 - a).norm().total_cmp(&(q.0 - a).norm()))
                .unwrap();
            assert!(
                !paired[nearest],
                "{name}: two exponents are nearest to the same exponent of the oracle"
            );
            paired[nearest] = true;
            exponents = exponents.max((a - a_want).norm() / a_want.norm());
            weights = weights.max((w - w_want).norm() / largest_weight);
        }

        Some(Deviation {
            eps,
            scale,
            values,
            truncation_error,
            oracle_truncation_error,
            exponents,
            weights,
        })
    }

    /// The end-to-end rule as ADR 0001 states it for the truncation
    /// ("Balanced truncation" under the exceptions).
    fn agrees_with_the_oracle<T: TestScalar>() {
        let Some(deviation) = deviation_from_the_oracle::<T>() else {
            return;
        };
        let machine_eps = to_f64(<Real<T> as Float>::epsilon());
        let Deviation { eps, scale, .. } = deviation;
        eprintln!(
            "{}: values {:.3} eps scale = {:.1} machine eps scale, truncation error {:.3} of the \
             oracle's, exponents {:.1} machine eps, weights {:.1} machine eps",
            T::TAG,
            deviation.values / (eps * scale),
            deviation.values / (machine_eps * scale),
            deviation.truncation_error / deviation.oracle_truncation_error,
            deviation.exponents / machine_eps,
            deviation.weights / machine_eps,
        );

        let values_bound = if T::IS_REAL {
            0.1 * eps * scale
        } else {
            2000.0 * machine_eps * scale
        };
        assert!(
            deviation.values <= values_bound,
            "{}: {deviation:?}",
            T::TAG
        );
        assert!(
            deviation.truncation_error <= 2.0 * deviation.oracle_truncation_error,
            "{}: {deviation:?}",
            T::TAG
        );
        let loose = 1.0e4 * machine_eps;
        assert!(deviation.exponents <= loose, "{}: {deviation:?}", T::TAG);
        assert!(deviation.weights <= loose, "{}: {deviation:?}", T::TAG);
    }

    /// The Gramian is built from the square roots of the weights. Those of
    /// the oracle are the input `a` of the kernel-level case of the
    /// quasi-Cauchy RRD taken from the same sum.
    fn the_square_roots_of_the_weights_are_those_of_the_oracle<T: TestScalar>() {
        let end_to_end = format!("end_to_end/balanced_truncation_{}.json", T::TAG);
        let kernel = format!("kernel/quasi_cauchy_rrd_example3_{}.json", T::TAG);
        let (Some(end_to_end), Some(kernel)) =
            (fixtures::load(&end_to_end), fixtures::load(&kernel))
        else {
            return;
        };
        let sum = parse_sum::<T>(&end_to_end.input);
        let expected: Vec<T> = kernel.input["a"]
            .as_array()
            .unwrap()
            .iter()
            .map(T::from_fixture)
            .collect();

        let roots: Vec<T> = sum.as_ref().weights().iter().map(|&w| sqrt(w)).collect();

        assert_eq!(roots, expected);
    }

    fn the_square_root_is_the_principal_value<T: Scalar>() {
        let of = |re: f64, im: f64| -> T {
            T::from_re_im(NumCast::from(re).unwrap(), NumCast::from(im).unwrap())
        };
        assert_eq!(sqrt(of(0.0, 0.0)), of(0.0, 0.0));
        assert_eq!(sqrt(of(4.0, 0.0)), of(2.0, 0.0));
        if !T::IS_REAL {
            // (3 + 4i) = (2 + i)^2, (-3 - 4i) = (1 - 2i)^2, -4 = (2i)^2
            assert_eq!(sqrt(of(3.0, 4.0)), of(2.0, 1.0));
            assert_eq!(sqrt(of(-3.0, -4.0)), of(1.0, -2.0));
            assert_eq!(sqrt(of(-4.0, 0.0)), of(0.0, 2.0));
            assert_eq!(sqrt(of(0.0, 2.0)), of(1.0, 1.0));
        }
    }

    macro_rules! tests_in_all_scalars {
        ($($test:ident),* $(,)?) => {$(
            mod $test {
                use super::*;

                #[test]
                fn f32() {
                    super::$test::<f32>();
                }
                #[test]
                fn c32() {
                    super::$test::<Complex<f32>>();
                }
                #[test]
                fn f64() {
                    super::$test::<f64>();
                }
                #[test]
                fn c64() {
                    super::$test::<Complex<f64>>();
                }
            }
        )*};
    }

    tests_in_all_scalars!(
        agrees_with_the_oracle,
        the_square_roots_of_the_weights_are_those_of_the_oracle,
        the_square_root_is_the_principal_value,
    );
}
