//! Approximation of functions by sums of exponentials.
//!
//! An exponential sum is a function of the form
//!
//! $$ f(x) = \sum_{j=1}^{M} w_j \\, e^{-a_j x}, $$
//!
//! with exponents $a_j$ and weights $w_j$, real or complex.
//!
//! This crate is the Rust rewrite of the C++ library of the same name. The
//! rewrite is in progress and the crate has no public items yet.

#![warn(missing_docs)]

#[cfg(test)]
mod fixtures;
