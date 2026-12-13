//! VARIANT C: faer-native. The API speaks faer: `ColRef` in, `Col` out, the
//! scalar bound is faer's `ComplexField`, and the caller supplies parallelism
//! and scratch memory as in faer's own decompositions.
//!
//! Composes directly with faer code and makes zero hidden allocations, but
//! every faer release that breaks its API breaks this one too.

use faer::dyn_stack::{MemStack, StackReq};
use faer::traits::ComplexField;
use faer::{Col, ColRef, Par};
use num_complex::Complex;

#[derive(Clone, Debug)]
pub struct ExponentialSum<T: ComplexField> {
    pub exponents: Col<T>,
    pub weights: Col<T>,
}

impl<T: ComplexField> ExponentialSum<T> {
    pub fn eval(&self, _x: T::Real) -> T {
        todo!()
    }
}

pub struct FastEsprit<T: ComplexField> {
    _plans: Vec<T>,
}

impl<T: ComplexField> FastEsprit<T> {
    /// Panics on inconsistent dimensions.
    pub fn new(_n_samples: usize, _window_len: usize, _max_terms: usize) -> Self {
        todo!()
    }
    /// Scratch memory `fit` needs.
    pub fn fit_scratch(&self, _par: Par) -> StackReq {
        todo!()
    }
    /// Panics on invalid input; non-convergence shows up as a poor fit.
    #[allow(clippy::too_many_arguments)]
    pub fn fit(
        &self,
        _samples: ColRef<'_, T>,
        _start: ColRef<'_, T>,
        _x0: T::Real,
        _delta: T::Real,
        _eps: T::Real,
        _par: Par,
        _stack: &mut MemStack,
    ) -> ExponentialSum<Complex<T::Real>>
    where
        Complex<T::Real>: ComplexField,
    {
        todo!()
    }
}

pub fn balanced_truncation_scratch<T: ComplexField>(_n_terms: usize, _par: Par) -> StackReq {
    todo!()
}

pub fn balanced_truncation<T: ComplexField>(
    _exponents: ColRef<'_, T>,
    _weights: ColRef<'_, T>,
    _eps: T::Real,
    _par: Par,
    _stack: &mut MemStack,
) -> ExponentialSum<T> {
    todo!()
}
