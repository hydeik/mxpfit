//! VARIANT B: free functions, an options struct, and a report as the result.
//!
//! Nothing to construct and nothing to keep. Every call plans its FFTs and
//! allocates its workspace again. Sums are passed as a borrowed view over any
//! two slices, so a caller never has to move data into a library type.

use crate::scalar::{Real, Scalar};
use num_complex::Complex;

pub use crate::variant_a::Error;

/// Owned sum with public fields: no invariant beyond equal lengths.
#[derive(Clone, Debug, PartialEq)]
pub struct ExponentialSum<T> {
    pub exponents: Vec<T>,
    pub weights: Vec<T>,
}

/// Borrowed sum over caller-owned slices (`ExponentialSumWrapper` in C++).
#[derive(Clone, Copy, Debug)]
pub struct ExponentialSumRef<'a, T> {
    pub exponents: &'a [T],
    pub weights: &'a [T],
}

impl<T: Scalar> ExponentialSum<T> {
    pub fn as_ref(&self) -> ExponentialSumRef<'_, T> {
        ExponentialSumRef { exponents: &self.exponents, weights: &self.weights }
    }
}

impl<'a, T: Scalar> ExponentialSumRef<'a, T> {
    pub fn len(&self) -> usize {
        self.exponents.len()
    }
    pub fn eval(&self, _x: Real<T>) -> T {
        todo!()
    }
}

/// Parameters of a fit. Only `delta` and `eps` are required.
#[derive(Clone, Debug)]
pub struct FitOptions<R> {
    pub delta: R,
    pub eps: R,
    /// First grid point; default 0.
    pub x0: R,
    /// Rows of the Hankel matrix; default `n_samples / 2`.
    pub window_len: Option<usize>,
    /// Upper bound of the number of terms; default `window_len`.
    pub max_terms: Option<usize>,
    /// Seed of the Lanczos starting vector; default a fixed constant.
    pub seed: u64,
}

impl<R: num_traits::Float> FitOptions<R> {
    pub fn new(delta: R, eps: R) -> Self {
        Self { delta, eps, x0: R::zero(), window_len: None, max_terms: None, seed: 0x6d78_7066_6974 }
    }
}

/// How the weights were obtained.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum WeightsSolve {
    /// Preconditioned CGLS converged.
    Iterative { iterations: usize },
    /// Fallback: column-pivoted QR and truncated SVD.
    Dense { rank: usize },
}

/// Result of a fit: the sum, and what the algorithm did to get it.
#[derive(Clone, Debug)]
pub struct Fit<R> {
    pub sum: ExponentialSum<Complex<R>>,
    /// Numerical rank found by the Lanczos bidiagonalization.
    pub lanczos_rank: usize,
    /// `true` when `max_terms` cut the number of terms.
    pub capped: bool,
    pub weights_solve: WeightsSolve,
}

pub fn fast_esprit<T: Scalar>(_samples: &[T], _options: &FitOptions<Real<T>>) -> Result<Fit<Real<T>>, Error> {
    todo!()
}

pub fn balanced_truncation<T: Scalar>(_sum: ExponentialSumRef<'_, T>, _eps: Real<T>) -> Result<ExponentialSum<T>, Error> {
    todo!()
}
