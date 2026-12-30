//! The input of a fit: the sampling grid, the dimensions, and the checks of the
//! parameters and the samples, which the solvers share.

use num_traits::Float;

use crate::error::{Error, Parameter};
use crate::scalar::Scalar;

/// The uniform sampling grid $x_k = x_0 + k \\, \delta$, $k = 0, 1, \dots$,
/// of the samples of a fit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Grid<R> {
    /// The first point $x_0$ of the grid; finite.
    pub x0: R,
    /// The spacing $\delta$ of the grid; positive and finite.
    pub delta: R,
}

/// The dimensions of a fit: the number of samples and the shape of the
/// Hankel matrix they fill.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Dimensions {
    pub(crate) n_samples: usize,
    /// Rows of the Hankel matrix: the window length.
    pub(crate) rows: usize,
    /// Columns of the Hankel matrix: `n_samples - rows + 1`.
    pub(crate) cols: usize,
    pub(crate) max_terms: usize,
}

impl Dimensions {
    /// The dimensions, unless they violate
    /// `1 <= max_terms <= min(window_len, n_samples - window_len + 1)`.
    pub(crate) fn new(
        n_samples: usize,
        window_len: usize,
        max_terms: usize,
    ) -> Result<Self, Error> {
        let invalid = Error::InvalidDimensions {
            n_samples,
            window_len,
            max_terms,
        };
        // A window of no rows first: `n_samples - window_len + 1` overflows
        // for it when `n_samples` is `usize::MAX`.
        if window_len < 1 || window_len > n_samples {
            return Err(invalid);
        }
        let cols = n_samples - window_len + 1;
        if max_terms < 1 || max_terms > window_len || max_terms > cols {
            return Err(invalid);
        }
        Ok(Self {
            n_samples,
            rows: window_len,
            cols,
            max_terms,
        })
    }
}

/// The checks of a fit that do not look at the samples: their number, `eps`
/// and the grid.
pub(crate) fn check_parameters<R: Float>(
    n_samples: usize,
    found: usize,
    grid: Grid<R>,
    eps: R,
) -> Result<(), Error> {
    if found != n_samples {
        return Err(Error::LengthMismatch {
            expected: n_samples,
            found,
        });
    }
    let positive_finite = |x: R| x > R::zero() && x.is_finite();
    if !positive_finite(eps) {
        return Err(Error::InvalidParameter(Parameter::Eps));
    }
    if !positive_finite(grid.delta) {
        return Err(Error::InvalidParameter(Parameter::Delta));
    }
    if !grid.x0.is_finite() {
        return Err(Error::InvalidParameter(Parameter::X0));
    }
    Ok(())
}

/// Rejects a value that is NaN or infinite, with the index of the first.
pub(crate) fn check_finite<T: Scalar>(values: &[T]) -> Result<(), Error> {
    match values.iter().position(|value| !value.is_finite()) {
        Some(index) => Err(Error::NonFinite { index }),
        None => Ok(()),
    }
}
