//! The plain ESPRIT method: a fit of samples on a uniform grid by an
//! exponential sum, through the singular value decomposition of their
//! Hankel matrix.
//!
//! Port of `esprit.hpp`.

use std::fmt;

use faer::diag::DiagMut;
use faer::linalg::svd::{self, ComputeSvdVectors, SvdParams};
use faer::{MatMut, MatRef, Par, Spec};
use num_complex::Complex;

use crate::error::{Error, Stage};
use crate::exponential_sum::ExponentialSum;
use crate::prony::{
    self, ComplexOf, Dimensions, Grid, PronyRoots, check_finite, check_parameters,
    power_of_two_of_the_largest, to_complex,
};
use crate::scalar::{Field, Real, Scalar};
use crate::scratch::Scratch;
use crate::storage::Storage;
use crate::vector_state::zero_upper;
use crate::weights_solve::WeightsWorkspace;

/// The ESPRIT method for a fixed number of samples.
///
/// The solver fits samples $f_k = f(x_0 + k \\, \delta)$, $k = 0, \dots, N - 1$,
/// by an exponential sum with at most `max_terms` Prony roots, as [`FastEsprit`]
/// does, but from the full singular value decomposition of the
/// $L \times (N - L + 1)$ Hankel matrix of the samples, where $L$ is
/// `window_len`. The number of roots is the number of singular values that
/// are at least `eps`, up to `max_terms`, and the weights come from a dense
/// least-squares solve.
///
/// The samples may have any size: the solver scales them by a power of two
/// that brings the largest to the size one, and the singular values and the
/// weights by the inverse power. The products are exact unless a number is
/// subnormal or overflows.
///
/// Every Prony root $z$ is kept unless its growth over the samples,
/// $|z|^{N-1}$, exceeds `1 / MIN_POSITIVE` of the scalar, `8.5e37` in single
/// and `4.5e307` in double precision. Such a root is dropped without an
/// error; samples that grow by more than that themselves are an `Ok` that
/// misses them. The accuracy of a fit holds on the grid: terms that grow over
/// the samples make extrapolation beyond the grid worse.
///
/// Every root kept gives one term, except that each negative real root of real
/// samples is split into two terms with conjugate exponents and half the
/// weight, so that the sum is real on the grid. A split root adds one term:
/// a sum has at most `2 max_terms`. The two terms oscillate between the
/// points of the grid. With `eps` below the noise or the rounding errors of
/// the samples, pairs of such terms can appear that do not belong to the
/// samples. [`FastEsprit`] follows another rule: it splits a negative real
/// root only when the fit without it misses the samples, and can discard a
/// small one that belongs to them.
///
/// The method costs $O(N^3)$ operations and $O(N^2)$ memory for
/// $L \approx N / 2$. It is the reference the fast method is compared with;
/// use [`FastEsprit`] for anything else.
///
/// The solver does not report how well a sum fits the samples, and a sum
/// that misses them is an `Ok`. For the residual, evaluate the sum on the
/// grid with [`ExponentialSumRef::eval_into`] and compare the values with the
/// samples; [`FastEsprit`] reports it in [`FitInfo::residual`].
///
/// [`new`](Self::new) allocates the Hankel matrix and its singular vectors.
/// The remaining work buffers grow to the size the fits need and are kept.
/// The singular value decomposition of the linear algebra library allocates
/// temporary buffers of its own in every fit.
///
/// # Differences from the paper
///
/// The eigenvalues of the spectral matrix of Potts and Tasche (2013) are the
/// complex conjugates of the Prony roots; for complex samples the solver
/// conjugates them.
///
/// # Reference
///
/// D. Potts and M. Tasche, "Parameter estimation for nonincreasing
/// exponential sums by Prony-like methods", Linear Algebra Appl. **439**
/// (2013) 1024-1039.
///
/// [`FastEsprit`]: crate::FastEsprit
/// [`FitInfo::residual`]: crate::FitInfo::residual
/// [`ExponentialSumRef::eval_into`]: crate::ExponentialSumRef::eval_into
pub struct Esprit<T: Scalar> {
    dimensions: Dimensions,
    /// The Hankel matrix of the scaled samples, column-major.
    hankel: Vec<T>,
    singular_values: Vec<T>,
    /// The right singular vectors, `cols x min(rows, cols)`, column-major.
    v: Vec<T>,
    prony_roots: PronyRoots<T>,
    /// The scaled samples in the complex type.
    complex_samples: Vec<ComplexOf<T>>,
    weights: WeightsWorkspace<ComplexOf<T>>,
    scratch: Scratch,
}

impl<T: Scalar> fmt::Debug for Esprit<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Esprit")
            .field("n_samples", &self.dimensions.n_samples)
            .field("window_len", &self.dimensions.rows)
            .field("max_terms", &self.dimensions.max_terms)
            .finish_non_exhaustive()
    }
}

impl<T: Scalar> Esprit<T> {
    /// Creates the solver for `n_samples` samples, with a Hankel matrix of
    /// `window_len` rows and at most `max_terms` Prony roots in a fit, each
    /// of which gives one term, or two when it is split.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidDimensions`] unless
    ///   `1 <= max_terms <= min(window_len, n_samples - window_len + 1)`;
    /// - [`Error::StorageTooLarge`] when an upper estimate of the storage of
    ///   the solver, for the largest fit of `max_terms` terms, exceeds
    ///   `isize::MAX` bytes. The bound is on the address space: without the
    ///   memory for a storage within it, this function or a fit aborts the
    ///   process, see [Memory](crate#memory).
    pub fn new(n_samples: usize, window_len: usize, max_terms: usize) -> Result<Self, Error> {
        let dimensions = Dimensions::new(n_samples, window_len, max_terms)?;
        let Dimensions { rows, cols, .. } = dimensions;
        let size = rows.min(cols);
        let zero = T::zero_impl();
        Self::storage(&dimensions).check()?;
        Ok(Self {
            dimensions,
            hankel: vec![zero; rows * cols],
            singular_values: vec![zero; size],
            v: vec![zero; cols * size],
            prony_roots: PronyRoots::new(),
            complex_samples: Vec::new(),
            weights: WeightsWorkspace::new(),
            scratch: Scratch::new(),
        })
    }

    /// The large buffers of a solver of these dimensions, in a fit of
    /// `max_terms` terms.
    fn storage(dimensions: &Dimensions) -> Storage {
        let Dimensions { rows, cols, .. } = *dimensions;
        let size = rows.min(cols);
        dimensions
            .fit_storage::<T>()
            // The Hankel matrix and its right singular vectors.
            .matrices::<T>(1, rows, cols)
            .matrices::<T>(1, cols, size)
            // The singular value decomposition of faer: the matrix reduced
            // to bidiagonal form, the singular vectors of the bidiagonal
            // matrix, and real matrices for their computation by divide and
            // conquer. A wide matrix is transposed, and the singular vectors
            // wanted are then on the side that takes a matrix more.
            .matrices::<T>(1, rows, cols)
            .matrices::<T>(1, size, size)
            .matrices::<Real<T>>(if cols > rows { 3 } else { 2 }, size, size)
            // For a complex scalar, the singular vectors of the bidiagonal
            // matrix as real numbers.
            .matrices::<Real<T>>(if T::IS_REAL { 0 } else { 1 }, size, size)
    }

    /// The number of samples the solver fits.
    pub fn n_samples(&self) -> usize {
        self.dimensions.n_samples
    }

    /// Fits `samples`, taken on `grid`, by an exponential sum.
    ///
    /// `eps` is absolute: the fit has one Prony root for every singular value
    /// of the Hankel matrix that is at least `eps`, up to the maximum number
    /// of terms, without the roots whose growth exceeds the range of the
    /// scalar (see [`Esprit`]). It is the empty sum when there is none.
    ///
    /// Choose `eps` in proportion to the size of the samples. The solver
    /// scales the samples, but `eps` refers to them as they are given, unlike
    /// that of [`FastEsprit`](crate::FastEsprit), which is relative to their
    /// size. With `eps` below the rounding errors of the singular values,
    /// about the machine epsilon times the largest of them, a fit can take
    /// spurious roots, up to the maximum number of terms.
    ///
    /// The exponents and weights of the sum are complex also for real
    /// samples; the terms then come in conjugate pairs or are real. A
    /// negative real Prony root of real samples gives two terms, so the sum
    /// can have more terms than the maximum, up to twice as many.
    ///
    /// # Errors
    ///
    /// - [`Error::LengthMismatch`] when `samples` does not have the length
    ///   the solver was created for;
    /// - [`Error::InvalidParameter`] when `eps` or `grid.delta` is not
    ///   positive and finite, or `grid.x0` is not finite;
    /// - [`Error::NonFinite`] when a sample is NaN or infinite, with the
    ///   index of the first;
    /// - [`Error::NoConvergence`] when the singular value decomposition of
    ///   the Hankel matrix, the eigenvalue solve for the Prony roots, or the
    ///   singular value decomposition of the weights solve does not
    ///   converge. At the stage [`Stage::Weights`] this is not expected for
    ///   finite samples, and not guaranteed against, the decomposition being
    ///   iterative;
    /// - [`Error::NumericalBreakdown`] when an exponent or a weight is not
    ///   finite, so that there is no sum to return.
    ///
    /// A fit of finite samples is never an error because it is poor: a sum
    /// that misses the samples is an `Ok`. So it is with an impulse between
    /// the first and the last sample, as `[0, 1, 0, 0, 0]`. The solver does
    /// not report the residual; evaluate the sum on the grid to see a miss.
    ///
    /// The known causes, and what to do:
    ///
    /// - [`Error::NumericalBreakdown`] at the stage [`Stage::PronyRoots`]:
    ///   the Hankel matrix has too few columns, as with
    ///   `window_len = n_samples`, or the samples are concentrated in the
    ///   last one, as `[0, 0, 1]`. Use a shorter window, which gives more
    ///   columns, and look at the end of the samples.
    /// - [`Error::NumericalBreakdown`] at the stage [`Stage::Weights`]: a
    ///   weight leaves the range of the scalar, for samples close to its
    ///   largest number, or as the weight is shifted by a large `grid.x0`.
    ///   Use smaller samples, an origin of $x$ close to the grid, so that
    ///   `grid.x0` is small, or `f64`.
    ///
    /// The solver stays usable after an error.
    pub fn fit(
        &mut self,
        samples: &[T],
        grid: Grid<Real<T>>,
        eps: Real<T>,
    ) -> Result<ExponentialSum<Complex<Real<T>>>, Error> {
        check_parameters(self.dimensions.n_samples, samples.len(), grid, eps)?;
        check_finite(samples)?;
        self.fit_with_checked_parameters(samples, grid, eps)
    }

    /// [`fit`](Self::fit) without the scan of the samples for values that
    /// are NaN or infinite.
    ///
    /// The length of `samples`, `eps` and `grid` are checked as in `fit`.
    /// With a sample that is not finite the call neither panics nor fails to
    /// return; it ends with [`Error::NumericalBreakdown`]. A sum that is
    /// returned has finite exponents and weights.
    ///
    /// # Errors
    ///
    /// Those of [`fit`](Self::fit), except [`Error::NonFinite`].
    pub fn fit_unchecked(
        &mut self,
        samples: &[T],
        grid: Grid<Real<T>>,
        eps: Real<T>,
    ) -> Result<ExponentialSum<Complex<Real<T>>>, Error> {
        check_parameters(self.dimensions.n_samples, samples.len(), grid, eps)?;
        self.fit_with_checked_parameters(samples, grid, eps)
    }

    /// The fit proper. The length of the samples, `eps` and the grid have
    /// been checked; the samples have been scanned for values that are not
    /// finite by `fit` only, not by `fit_unchecked`.
    fn fit_with_checked_parameters(
        &mut self,
        samples: &[T],
        grid: Grid<Real<T>>,
        eps: Real<T>,
    ) -> Result<ExponentialSum<Complex<Real<T>>>, Error> {
        let Dimensions {
            rows,
            cols,
            max_terms,
            ..
        } = self.dimensions;
        let size = rows.min(cols);
        let par = Par::Seq;

        //
        // The samples are scaled by a power of two, so that the largest has
        // the size one: the decomposition fails for samples close to the
        // largest number of the scalar (issue #96).
        //
        let Some(power) = power_of_two_of_the_largest(samples) else {
            // Samples that are not finite, in `fit_unchecked`.
            return Err(Error::NumericalBreakdown {
                stage: Stage::PronyRoots,
            });
        };

        //
        // The Hankel matrix of the scaled samples and its singular value
        // decomposition H = U S W^H.
        //
        for (j, column) in self.hankel.chunks_exact_mut(rows).enumerate() {
            for (h, x) in column.iter_mut().zip(&samples[j..j + rows]) {
                *h = x.scalbn(-power);
            }
        }
        let (no, thin) = (ComputeSvdVectors::No, ComputeSvdVectors::Thin);
        let decomposition = svd::svd(
            MatRef::from_column_major_slice(&self.hankel, rows, cols),
            DiagMut::from_slice_mut(&mut self.singular_values),
            None,
            Some(MatMut::from_column_major_slice_mut(&mut self.v, cols, size)),
            par,
            self.scratch.stack(svd::svd_scratch::<T>(
                rows,
                cols,
                no,
                thin,
                par,
                svd_params::<T>(),
            )),
            svd_params::<T>(),
        );
        zero_upper();
        if decomposition.is_err() {
            return Err(Error::NoConvergence {
                stage: Stage::PronyRoots,
            });
        }
        if !self.singular_values.iter().all(|s| s.is_finite()) {
            return Err(Error::NumericalBreakdown {
                stage: Stage::PronyRoots,
            });
        }

        // The number of terms: the singular values of the samples as they
        // were given that are at least `eps`. The singular values are scaled
        // back, not `eps` along: one that overflows is still above `eps` and
        // one that underflows below it, while a scaled `eps` that underflows
        // would let singular values of zero pass.
        let n_terms = self.singular_values[..max_terms]
            .iter()
            .take_while(|s| Field::scalbn(s.real(), power) >= eps)
            .count();
        if n_terms == 0 {
            return Ok(prony::empty_sum::<T>());
        }

        //
        // The Prony roots, from the dominant right singular vectors.
        //
        self.prony_roots.compute(
            MatRef::from_column_major_slice(&self.v[..cols * n_terms], cols, n_terms),
            &mut self.scratch,
        )?;
        self.prony_roots.retain_representable_growth(samples.len());
        let roots = self.prony_roots.roots();

        //
        // The weights: the least-squares solution of the Vandermonde system,
        // by the dense solve.
        //
        self.complex_samples.clear();
        self.complex_samples
            .extend(samples.iter().map(|x| to_complex(x.scalbn(-power))));
        self.weights.dense_solve(roots, &self.complex_samples)?;

        // The weights are scaled back to the samples as they were given.
        prony::exponential_sum::<T>(roots, self.weights.weights(), power, grid, T::IS_REAL)
    }
}

/// The parameters of the singular value decomposition of the Hankel matrix:
/// the defaults of faer, without the QR factorization it puts before the
/// decomposition of an elongated matrix.
///
/// That factorization (faer 0.24.4) skips a column whose remaining norm is
/// below a threshold proportional to the machine epsilon and to the number of
/// rows left. For a short window and a long signal in single precision the
/// threshold is a few per cent of the norm of the column and more, and the
/// directions dropped belong to the samples (issue #91).
fn svd_params<T: Scalar>() -> Spec<SvdParams, T> {
    let mut params = Spec::<SvdParams, T>::default();
    params.config.qr_ratio_threshold = f64::INFINITY;
    params
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::allocations;

    /// Shapes of a Hankel matrix: square, tall and wide, up to elongated.
    const SHAPES: [(usize, usize); 9] = [
        (2000, 2000),
        (2400, 2000),
        (2000, 2400),
        (3700, 2000),
        (2000, 3700),
        (8000, 2000),
        (2000, 8000),
        (200_000, 100),
        (100, 200_000),
    ];

    /// The buffers counted for the plain method against the Hankel matrix,
    /// its right singular vectors and the scratch space faer asks for: not
    /// below them but for buffers of a lower order, and not far above.
    fn the_storage_is_close_to_what_the_decomposition_needs<T: Scalar>() {
        for (rows, cols) in SHAPES {
            let dimensions = Dimensions::new(rows + cols - 1, rows, 1).unwrap();
            let (no, thin) = (ComputeSvdVectors::No, ComputeSvdVectors::Thin);
            let scratch = svd::svd_scratch::<T>(rows, cols, no, thin, Par::Seq, svd_params::<T>());
            let needed =
                (rows * cols + cols * rows.min(cols)) * size_of::<T>() + scratch.size_bytes();

            let counted = Esprit::<T>::storage(&dimensions).bytes().unwrap();

            let ratio = counted as f64 / needed as f64;
            assert!((0.95..1.1).contains(&ratio), "{rows} x {cols}: {ratio}");
        }
    }

    #[test]
    fn the_storage_is_close_to_what_the_decomposition_needs_in_all_scalars() {
        the_storage_is_close_to_what_the_decomposition_needs::<f32>();
        the_storage_is_close_to_what_the_decomposition_needs::<Complex<f32>>();
        the_storage_is_close_to_what_the_decomposition_needs::<f64>();
        the_storage_is_close_to_what_the_decomposition_needs::<Complex<f64>>();
    }

    /// A square Hankel matrix, its singular vectors and the four matrices of
    /// their computation fill four fifths of the largest allocation.
    fn dimensions_below_the_bound_are_accepted<T: Scalar>() {
        let largest_order = (isize::MAX as f64 / (6 * size_of::<T>()) as f64).sqrt();
        let order = (0.9 * largest_order) as usize;
        let dimensions = Dimensions::new(2 * order - 1, order, 1).unwrap();

        let allocations = allocations::count(|| {
            assert_eq!(Esprit::<T>::storage(&dimensions).check(), Ok(()));
        });

        assert_eq!(allocations, 0);
    }

    #[test]
    fn dimensions_below_the_bound_are_accepted_in_all_scalars() {
        dimensions_below_the_bound_are_accepted::<f32>();
        dimensions_below_the_bound_are_accepted::<Complex<f32>>();
        dimensions_below_the_bound_are_accepted::<f64>();
        dimensions_below_the_bound_are_accepted::<Complex<f64>>();
    }
}
