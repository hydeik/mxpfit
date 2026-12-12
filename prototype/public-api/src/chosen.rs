//! CHOSEN (issue #13): the shape the maintainer settled on after reacting to
//! variants A, B and C.
//!
//! - Planned solver structs on slices (variant A) are the API.
//! - One-shot free functions sit on top of them as wrappers of a few lines,
//!   with fixed defaults and no options struct.
//! - Exponential sums: an owned type and a borrowed view.
//! - `Result<ExponentialSum, Error>`; diagnostics through an accessor.
//! - Lanczos starting vector: fixed-seed default, replaceable by the caller.
//! - faer is not visible: `Scalar` is sealed, signatures use `Real<T>`.

use crate::scalar::{Real, Scalar};
use num_complex::Complex;

pub use crate::variant_a::{Error, Grid};
pub use crate::variant_b::WeightsSolve;

/// Owned exponential sum; equal lengths are an invariant.
#[derive(Clone, Debug, PartialEq)]
pub struct ExponentialSum<T> {
    exponents: Vec<T>,
    weights: Vec<T>,
}

/// Borrowed exponential sum over two slices of equal length.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExponentialSumRef<'a, T> {
    exponents: &'a [T],
    weights: &'a [T],
}

impl<T: Scalar> ExponentialSum<T> {
    pub fn new(_exponents: Vec<T>, _weights: Vec<T>) -> Result<Self, Error> {
        todo!()
    }
    pub fn as_ref(&self) -> ExponentialSumRef<'_, T> {
        ExponentialSumRef { exponents: &self.exponents, weights: &self.weights }
    }
    pub fn into_parts(self) -> (Vec<T>, Vec<T>) {
        (self.exponents, self.weights)
    }
    /// Mutating ports of `sortByDominanceRatio`, `uniqueExponents`, `removeIf`.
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

/// Read access lives on the view; the owned type reaches it through `as_ref`.
impl<'a, T: Scalar> ExponentialSumRef<'a, T> {
    pub fn new(_exponents: &'a [T], _weights: &'a [T]) -> Result<Self, Error> {
        todo!()
    }
    pub fn len(&self) -> usize {
        self.exponents.len()
    }
    pub fn is_empty(&self) -> bool {
        self.exponents.is_empty()
    }
    pub fn exponents(&self) -> &'a [T] {
        self.exponents
    }
    pub fn weights(&self) -> &'a [T] {
        self.weights
    }
    pub fn terms(&self) -> impl Iterator<Item = (T, T)> + 'a {
        self.exponents.iter().copied().zip(self.weights.iter().copied())
    }
    pub fn eval(&self, _x: Real<T>) -> T {
        todo!()
    }
    pub fn eval_into(&self, _xs: &[Real<T>], _out: &mut [T]) {
        todo!()
    }
    pub fn to_owned(&self) -> ExponentialSum<T> {
        ExponentialSum { exponents: self.exponents.to_vec(), weights: self.weights.to_vec() }
    }
}

/// What the last fit did.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FitInfo {
    /// Numerical rank found by the Lanczos bidiagonalization.
    pub lanczos_rank: usize,
    /// `true` when `max_terms` cut the number of terms.
    pub capped: bool,
    pub weights_solve: WeightsSolve,
}

pub struct FastEsprit<T: Scalar> {
    _plans_and_workspace: Vec<T>,
}

impl<T: Scalar> FastEsprit<T> {
    pub fn new(_n_samples: usize, _window_len: usize, _max_terms: usize) -> Result<Self, Error> {
        todo!()
    }
    pub fn n_samples(&self) -> usize {
        todo!()
    }
    /// Default: pseudo-random from a fixed seed (generator inside the crate).
    pub fn set_start_vector(&mut self, _v: &[T]) -> Result<(), Error> {
        todo!()
    }
    pub fn fit(&mut self, _samples: &[T], _grid: Grid<Real<T>>, _eps: Real<T>) -> Result<ExponentialSum<Complex<Real<T>>>, Error> {
        todo!()
    }
    /// Diagnostics of the last successful `fit`; `None` before the first.
    pub fn last_fit(&self) -> Option<&FitInfo> {
        todo!()
    }
}

pub struct BalancedTruncation<T: Scalar> {
    _workspace: Vec<T>,
}

impl<T: Scalar> BalancedTruncation<T> {
    pub fn new() -> Self {
        todo!()
    }
    pub fn truncate(&mut self, _sum: ExponentialSumRef<'_, T>, _eps: Real<T>) -> Result<ExponentialSum<T>, Error> {
        todo!()
    }
}

/// One-shot fit: `window_len = n / 2`, `max_terms = window_len`, default
/// starting vector. Anything else goes through [`FastEsprit`].
pub fn fast_esprit<T: Scalar>(samples: &[T], grid: Grid<Real<T>>, eps: Real<T>) -> Result<ExponentialSum<Complex<Real<T>>>, Error> {
    let window_len = samples.len() / 2;
    FastEsprit::new(samples.len(), window_len, window_len)?.fit(samples, grid, eps)
}

/// One-shot truncation.
pub fn balanced_truncation<T: Scalar>(sum: ExponentialSumRef<'_, T>, eps: Real<T>) -> Result<ExponentialSum<T>, Error> {
    BalancedTruncation::new().truncate(sum, eps)
}
