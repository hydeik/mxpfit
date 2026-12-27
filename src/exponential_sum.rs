//! Exponential sums: the owned type and the borrowed view.

use std::cmp::Ordering;

use num_traits::{Float, Zero};

use crate::error::Error;
use crate::scalar::{Real, Scalar};

/// An exponential sum
///
/// $$ f(x) = \sum_{j=1}^{M} w_j \\, e^{-a_j x} $$
///
/// that owns its exponents $a_j$ and weights $w_j$.
///
/// There are as many exponents as weights, and every one of them is finite;
/// nothing else is required of a sum. In particular the exponents need not
/// lie in the right half-plane.
///
/// The sum is read through the view [`ExponentialSumRef`], obtained with
/// [`as_ref`](Self::as_ref); the operations that change the sum are methods
/// of this type.
#[derive(Clone, Debug, PartialEq)]
pub struct ExponentialSum<T> {
    exponents: Vec<T>,
    weights: Vec<T>,
}

/// An exponential sum borrowed from two slices of equal length, the exponents
/// and the weights. See [`ExponentialSum`] for the owned type.
///
/// The view is `Copy`. As for the owned type, the two slices have the same
/// length and hold finite values only.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExponentialSumRef<'a, T> {
    exponents: &'a [T],
    weights: &'a [T],
}

/// Checks what a sum requires of its exponents and weights.
fn check<T: Scalar>(exponents: &[T], weights: &[T]) -> Result<(), Error> {
    if exponents.len() != weights.len() {
        return Err(Error::LengthMismatch {
            expected: exponents.len(),
            found: weights.len(),
        });
    }
    let non_finite = exponents
        .iter()
        .zip(weights)
        .position(|(exponent, weight)| !(exponent.is_finite() && weight.is_finite()));
    match non_finite {
        Some(index) => Err(Error::NonFinite { index }),
        None => Ok(()),
    }
}

impl<T> ExponentialSum<T> {
    /// The sum with the given exponents and weights, which the caller has
    /// checked: there are as many exponents as weights and all are finite.
    ///
    /// The fits build their result with it: the scalar of their sums is
    /// `Complex<Real<T>>`, which generic code cannot name as a `Scalar`.
    pub(crate) fn from_finite_parts(exponents: Vec<T>, weights: Vec<T>) -> Self {
        debug_assert_eq!(exponents.len(), weights.len());
        Self { exponents, weights }
    }

    /// The exponents and the weights, for the generic tests of the fits,
    /// which cannot name the scalar of their sums as a `Scalar` either.
    #[cfg(test)]
    pub(crate) fn parts(&self) -> (&[T], &[T]) {
        (&self.exponents, &self.weights)
    }
}

impl<T: Scalar> ExponentialSum<T> {
    /// Creates the sum with the given exponents and weights.
    ///
    /// # Errors
    ///
    /// - [`Error::LengthMismatch`] when `weights` does not have the length of
    ///   `exponents` (`expected` is the number of exponents);
    /// - [`Error::NonFinite`] when an exponent or a weight is NaN or
    ///   infinite, with the index of the first such term.
    pub fn new(exponents: Vec<T>, weights: Vec<T>) -> Result<Self, Error> {
        check(&exponents, &weights)?;
        Ok(Self { exponents, weights })
    }

    /// The view of this sum, which gives read access to it.
    pub fn as_ref(&self) -> ExponentialSumRef<'_, T> {
        ExponentialSumRef {
            exponents: &self.exponents,
            weights: &self.weights,
        }
    }

    /// Takes the sum apart into its exponents and its weights.
    pub fn into_parts(self) -> (Vec<T>, Vec<T>) {
        (self.exponents, self.weights)
    }

    /// Sorts the terms by decreasing dominance ratio $|w_j| / |\mathrm{Re}\\, a_j|$.
    ///
    /// Terms of equal ratio keep their order. A term with weight zero and an
    /// exponent of real part zero, which has no ratio, goes last.
    pub fn sort_by_dominance_ratio(&mut self) {
        let ratio = |index: usize| -> Real<T> {
            self.weights[index].abs() / Float::abs(self.exponents[index].real())
        };
        let mut order: Vec<usize> = (0..self.exponents.len()).collect();
        order.sort_by(|&i, &j| {
            let (x, y) = (ratio(i), ratio(j));
            // Decreasing, with NaN after every number.
            y.partial_cmp(&x)
                .unwrap_or_else(|| Float::is_nan(x).cmp(&Float::is_nan(y)))
        });
        self.exponents = order.iter().map(|&i| self.exponents[i]).collect();
        self.weights = order.iter().map(|&i| self.weights[i]).collect();
    }

    /// Merges the terms whose exponents are equal up to the relative
    /// `tolerance`, adding their weights.
    ///
    /// The terms are first ordered by decreasing modulus of the exponent, and
    /// by decreasing argument among exponents of equal modulus; the merged
    /// sum keeps that order. A term then joins the one before it when their
    /// exponents $a$ and $b$ satisfy
    /// $|a - b| \le \mathrm{tolerance} \cdot \max(|a|, |b|)$, and the merged
    /// term keeps the exponent that came first.
    ///
    /// Two terms whose weights add up to a non-finite value are left apart.
    /// With a tolerance that is negative or NaN nothing is merged.
    pub fn merge_equal_exponents(&mut self, tolerance: Real<T>) {
        let key = |index: usize| -> (Real<T>, Real<T>) {
            (self.exponents[index].abs(), self.exponents[index].arg())
        };
        let mut order: Vec<usize> = (0..self.exponents.len()).collect();
        // Moduli and arguments of finite exponents are never NaN.
        order.sort_by(|&i, &j| key(j).partial_cmp(&key(i)).unwrap_or(Ordering::Equal));

        let mut exponents: Vec<T> = Vec::with_capacity(order.len());
        let mut weights: Vec<T> = Vec::with_capacity(order.len());
        for index in order {
            let (exponent, weight) = (self.exponents[index], self.weights[index]);
            if let (Some(&last), Some(last_weight)) = (exponents.last(), weights.last_mut()) {
                let distance = (exponent - last).abs();
                // The sign of the tolerance apart: two exponents that are zero
                // pass the test of the distance with any tolerance.
                if tolerance >= Real::<T>::zero()
                    && (distance <= tolerance * exponent.abs()
                        || distance <= tolerance * last.abs())
                {
                    let merged = *last_weight + weight;
                    if merged.is_finite() {
                        *last_weight = merged;
                        continue;
                    }
                }
            }
            exponents.push(exponent);
            weights.push(weight);
        }
        self.exponents = exponents;
        self.weights = weights;
    }

    /// Keeps the terms for which `keep(exponent, weight)` returns `true` and
    /// removes the others. The terms kept stay in their order.
    pub fn retain(&mut self, mut keep: impl FnMut(T, T) -> bool) {
        let mut kept = 0;
        for index in 0..self.exponents.len() {
            let (exponent, weight) = (self.exponents[index], self.weights[index]);
            if keep(exponent, weight) {
                self.exponents[kept] = exponent;
                self.weights[kept] = weight;
                kept += 1;
            }
        }
        self.exponents.truncate(kept);
        self.weights.truncate(kept);
    }
}

impl<'a, T: Scalar> ExponentialSumRef<'a, T> {
    /// Creates the view of the sum with the given exponents and weights.
    ///
    /// # Errors
    ///
    /// - [`Error::LengthMismatch`] when `weights` does not have the length of
    ///   `exponents` (`expected` is the number of exponents);
    /// - [`Error::NonFinite`] when an exponent or a weight is NaN or
    ///   infinite, with the index of the first such term.
    pub fn new(exponents: &'a [T], weights: &'a [T]) -> Result<Self, Error> {
        check(exponents, weights)?;
        Ok(Self { exponents, weights })
    }

    /// The number of terms.
    pub fn len(&self) -> usize {
        self.exponents.len()
    }

    /// `true` when the sum has no term; it is then zero everywhere.
    pub fn is_empty(&self) -> bool {
        self.exponents.is_empty()
    }

    /// The exponents $a_j$.
    pub fn exponents(&self) -> &'a [T] {
        self.exponents
    }

    /// The weights $w_j$.
    pub fn weights(&self) -> &'a [T] {
        self.weights
    }

    /// The terms of the sum as pairs `(exponent, weight)`.
    pub fn terms(&self) -> impl Iterator<Item = (T, T)> + 'a {
        self.exponents
            .iter()
            .copied()
            .zip(self.weights.iter().copied())
    }

    /// The value $f(x) = \sum_j w_j \\, e^{-a_j x}$ of the sum at `x`.
    ///
    /// The value is not finite when `x` is not, or when a term overflows.
    pub fn eval(&self, x: Real<T>) -> T {
        let mut value = T::from_real(Real::<T>::zero());
        for (exponent, weight) in self.terms() {
            value += exponent.mul_real(-x).exp() * weight;
        }
        value
    }

    /// Evaluates the sum at every point of `xs` and writes the values to
    /// `out`.
    ///
    /// # Errors
    ///
    /// [`Error::LengthMismatch`] when `out` does not have the length of `xs`;
    /// `out` is then left as it was.
    pub fn eval_into(&self, xs: &[Real<T>], out: &mut [T]) -> Result<(), Error> {
        if out.len() != xs.len() {
            return Err(Error::LengthMismatch {
                expected: xs.len(),
                found: out.len(),
            });
        }
        for (value, &x) in out.iter_mut().zip(xs) {
            *value = self.eval(x);
        }
        Ok(())
    }

    /// Copies the sum into an owned one.
    pub fn to_owned(&self) -> ExponentialSum<T> {
        ExponentialSum {
            exponents: self.exponents.to_vec(),
            weights: self.weights.to_vec(),
        }
    }
}
