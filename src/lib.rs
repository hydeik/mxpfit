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
//! over ([`Scalar`]), the error type ([`Error`]), the fits of samples on a
//! uniform grid ([`FastEsprit`], [`fast_esprit`] and the plain [`Esprit`]) and
//! the truncation of a sum ([`BalancedTruncation`], [`balanced_truncation`]).

#![warn(missing_docs)]

#[cfg(test)]
mod allocations;
mod balanced_truncation;
mod coneigensolver;
mod error;
mod esprit;
mod exponential_sum;
mod fast_esprit;
#[cfg(test)]
mod fixtures;
mod hankel;
mod jacobi_svd;
mod lanczos;
#[cfg(test)]
mod oracle_fits;
mod prony;
mod quasi_cauchy_rrd;
mod scalar;
mod scratch;
mod weights_solve;

pub use balanced_truncation::{BalancedTruncation, TruncationInfo, balanced_truncation};
pub use error::{Error, Parameter, Stage};
pub use esprit::Esprit;
pub use exponential_sum::{ExponentialSum, ExponentialSumRef};
pub use fast_esprit::{FastEsprit, FitInfo, WeightsSolve, fast_esprit};
pub use num_complex::Complex;
pub use prony::Grid;
pub use scalar::{Real, Scalar};
