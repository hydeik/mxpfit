//! VARIANT A: planned solver structs, slices in, owned sum out, `Result`.
//!
//! Closest to the C++ classes. The struct owns everything that depends only on
//! the problem size (FFT plans, Lanczos basis, work buffers), so `fit` can be
//! repeated on new samples without allocating. No faer type is visible.

use crate::scalar::{Real, Scalar};
use num_complex::Complex;

/// `f(x) = sum_j weights[j] * exp(-exponents[j] * x)`, owning its storage.
/// One scalar type for both arrays (the C++ class had two parameters).
#[derive(Clone, Debug, PartialEq)]
pub struct ExponentialSum<T> {
    exponents: Vec<T>,
    weights: Vec<T>,
}

impl<T: Scalar> ExponentialSum<T> {
    /// Fails with [`Error::LengthMismatch`] when the lengths differ.
    pub fn new(exponents: Vec<T>, weights: Vec<T>) -> Result<Self, Error> {
        if exponents.len() != weights.len() {
            return Err(Error::LengthMismatch { expected: exponents.len(), found: weights.len() });
        }
        Ok(Self { exponents, weights })
    }
    pub fn len(&self) -> usize {
        self.exponents.len()
    }
    pub fn is_empty(&self) -> bool {
        self.exponents.is_empty()
    }
    pub fn exponents(&self) -> &[T] {
        &self.exponents
    }
    pub fn weights(&self) -> &[T] {
        &self.weights
    }
    /// `(exponent, weight)` pairs.
    pub fn terms(&self) -> impl Iterator<Item = (T, T)> + '_ {
        self.exponents.iter().copied().zip(self.weights.iter().copied())
    }
    pub fn into_parts(self) -> (Vec<T>, Vec<T>) {
        (self.exponents, self.weights)
    }
    /// Value at `x`.
    pub fn eval(&self, _x: Real<T>) -> T {
        todo!()
    }
    /// Values on a grid, written into `out`.
    pub fn eval_into(&self, _xs: &[Real<T>], _out: &mut [T]) {
        todo!()
    }
    /// Ports of `sortByDominanceRatio`, `uniqueExponents`, `removeIf`.
    pub fn sort_by_dominance_ratio(&mut self) {
        todo!()
    }
    pub fn merge_equal_exponents(&mut self, _tolerance: Real<T>) {
        todo!()
    }
    pub fn retain(&mut self, _keep: impl FnMut(T, T) -> bool) {
        todo!()
    }
}

/// Uniform sampling grid `x_k = x0 + k * delta`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Grid<R> {
    pub x0: R,
    pub delta: R,
}

#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum Error {
    /// `1 <= max_terms <= min(window_len, n_samples - window_len + 1)` violated.
    InvalidDimensions { n_samples: usize, window_len: usize, max_terms: usize },
    /// A slice does not have the length the solver was planned for.
    LengthMismatch { expected: usize, found: usize },
    /// A sample, exponent or weight is NaN or infinite.
    NonFinite { index: usize },
    /// `eps` or `delta` is not a positive finite number.
    InvalidParameter(&'static str),
    /// An exponent of the sum to truncate has a non-positive real part.
    ExponentNotInRightHalfPlane { index: usize },
    /// An inner iteration hit its limit (eigenvalues, Jacobi sweeps).
    NoConvergence(&'static str),
}

/// Fast ESPRIT for `n_samples` samples; `T` is the sample scalar.
pub struct FastEsprit<T: Scalar> {
    _plans_and_workspace: Vec<T>,
}

impl<T: Scalar> FastEsprit<T> {
    /// Plans the FFTs and allocates the workspace.
    /// The Hankel matrix is `window_len x (n_samples - window_len + 1)`.
    pub fn new(_n_samples: usize, _window_len: usize, _max_terms: usize) -> Result<Self, Error> {
        todo!()
    }
    pub fn n_samples(&self) -> usize {
        todo!()
    }
    /// Replaces the default starting vector of the Lanczos bidiagonalization
    /// (length `n_samples - window_len + 1`). The default is a pseudo-random
    /// vector from a fixed seed, so two runs give identical results.
    pub fn set_start_vector(&mut self, _v: &[T]) -> Result<(), Error> {
        todo!()
    }
    /// Fits `samples[k] = f(x0 + k * delta)` to accuracy `eps`.
    /// A fit with zero terms is `Ok` with an empty sum, as in the oracle.
    pub fn fit(
        &mut self,
        _samples: &[T],
        _grid: Grid<Real<T>>,
        _eps: Real<T>,
    ) -> Result<ExponentialSum<Complex<Real<T>>>, Error> {
        todo!()
    }
}

/// Balanced truncation of an exponential sum. Holds only work buffers.
pub struct BalancedTruncation<T: Scalar> {
    _workspace: Vec<T>,
}

impl<T: Scalar> BalancedTruncation<T> {
    pub fn new() -> Self {
        todo!()
    }
    /// A sum with fewer terms that differs from `sum` by less than `eps`.
    pub fn truncate(&mut self, _sum: &ExponentialSum<T>, _eps: Real<T>) -> Result<ExponentialSum<T>, Error> {
        todo!()
    }
}
