//! Approximation of functions by sums of exponentials.
//!
//! An exponential sum is a function of the form
//!
//! $$ f(x) = \sum_{j=1}^{M} w_j \\, e^{-a_j x}, $$
//!
//! with exponents $a_j$ and weights $w_j$, real or complex.
//!
//! This crate is the Rust rewrite of the C++ library of the same name. The
//! rewrite is in progress: so far the crate has the exponential sum itself
//! ([`ExponentialSum`], [`ExponentialSumRef`]), the scalar types it is generic
//! over ([`Scalar`]) and the error type ([`Error`]). The fits and the truncation
//! are still to come.

#![warn(missing_docs)]

#[cfg(test)]
mod allocations;
mod balanced_truncation;
mod coneigensolver;
mod error;
mod exponential_sum;
#[cfg(test)]
mod fixtures;
mod hankel;
mod jacobi_svd;
mod lanczos;
mod quasi_cauchy_rrd;
mod scalar;
mod weights_solve;

pub use balanced_truncation::{BalancedTruncation, TruncationInfo, balanced_truncation};
pub use error::{Error, Parameter, Stage};
pub use exponential_sum::{ExponentialSum, ExponentialSumRef};
pub use num_complex::Complex;
pub use scalar::{Real, Scalar};
