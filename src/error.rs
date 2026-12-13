//! The error type of the crate.

use std::fmt;

use crate::prony::Dimensions;

/// Why a constructor, a fit or a truncation failed.
///
/// Invalid input is reported through this type and never by a panic.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum Error {
    /// The dimensions of a fit violate
    /// `1 <= max_terms <= min(window_len, n_samples - window_len + 1)`, or
    /// they satisfy it and the storage of a solver of these dimensions cannot
    /// be allocated.
    InvalidDimensions {
        /// Number of samples.
        n_samples: usize,
        /// Number of rows of the Hankel matrix.
        window_len: usize,
        /// Maximum number of terms.
        max_terms: usize,
    },
    /// A slice does not have the expected length.
    LengthMismatch {
        /// The length the slice must have.
        expected: usize,
        /// The length it has.
        found: usize,
    },
    /// An input sample, exponent, weight or starting-vector entry is NaN or
    /// infinite.
    NonFinite {
        /// Index of the first such value.
        index: usize,
    },
    /// `eps` or `delta` is not a positive finite number, `x0` is not finite,
    /// or the starting vector has norm zero.
    InvalidParameter(Parameter),
    /// An exponent of the sum to truncate has a non-positive real part.
    ExponentNotInRightHalfPlane {
        /// Index of the first such exponent.
        index: usize,
    },
    /// A weight of a real-valued sum to truncate is negative.
    NegativeWeight {
        /// Index of the first such weight.
        index: usize,
    },
    /// An iterative solve of a dense eigenvalue or singular value problem did
    /// not converge.
    NoConvergence {
        /// The stage that failed.
        stage: Stage,
    },
    /// Finite, accepted input produced a non-finite exponent or weight.
    NumericalBreakdown {
        /// The stage that failed.
        stage: Stage,
    },
}

/// A parameter named by [`Error::InvalidParameter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Parameter {
    /// The accuracy `eps` of a fit or of a truncation.
    Eps,
    /// The spacing `delta` of the sampling grid.
    Delta,
    /// The first point `x0` of the sampling grid.
    X0,
    /// The starting vector of the Lanczos bidiagonalization.
    StartVector,
}

/// A stage of the computation named by [`Error::NoConvergence`] and
/// [`Error::NumericalBreakdown`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Stage {
    /// The computation of the Prony roots of a fit.
    PronyRoots,
    /// The solve for the weights of a fit.
    Weights,
    /// The truncation of an exponential sum.
    Truncation,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Error::InvalidDimensions {
                n_samples,
                window_len,
                max_terms,
            } => {
                write!(
                    f,
                    "invalid dimensions (n_samples = {n_samples}, window_len = {window_len}, \
                     max_terms = {max_terms}): "
                )?;
                // Dimensions in range are refused only for their storage.
                f.write_str(
                    if Dimensions::new(n_samples, window_len, max_terms).is_ok() {
                        "the storage of a solver of these dimensions cannot be allocated"
                    } else {
                        "1 <= max_terms <= min(window_len, n_samples - window_len + 1) \
                         is required"
                    },
                )
            }
            Error::LengthMismatch { expected, found } => {
                write!(f, "a slice has length {found} where {expected} is expected")
            }
            Error::NonFinite { index } => {
                write!(f, "the input value at index {index} is NaN or infinite")
            }
            Error::InvalidParameter(parameter) => parameter.fmt(f),
            Error::ExponentNotInRightHalfPlane { index } => write!(
                f,
                "the exponent at index {index} has a non-positive real part"
            ),
            Error::NegativeWeight { index } => write!(
                f,
                "the weight at index {index} of a real-valued sum is negative"
            ),
            Error::NoConvergence { stage } => write!(f, "{stage} did not converge"),
            Error::NumericalBreakdown { stage } => {
                write!(f, "{stage} produced a non-finite exponent or weight")
            }
        }
    }
}

impl std::error::Error for Error {}

impl fmt::Display for Parameter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Parameter::Eps => "eps is not a positive finite number",
            Parameter::Delta => "delta is not a positive finite number",
            Parameter::X0 => "x0 is not finite",
            Parameter::StartVector => "the starting vector has norm zero",
        })
    }
}

impl fmt::Display for Stage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Stage::PronyRoots => "the computation of the Prony roots",
            Stage::Weights => "the solve for the weights",
            Stage::Truncation => "the truncation",
        })
    }
}
