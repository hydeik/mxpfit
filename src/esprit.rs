//! The plain ESPRIT method: a fit of samples on a uniform grid by an
//! exponential sum, through the singular value decomposition of their
//! Hankel matrix.
//!
//! Port of `esprit.hpp`.

use std::fmt;

use faer::MatRef;
use num_complex::Complex;

use crate::dense_decomposition::{SingularVectors, SvdWorkspace};
use crate::error::{Error, Stage};
use crate::exponential_sum::ExponentialSum;
use crate::prony::{Dimensions, Grid, PronyRoots, check_finite, check_parameters};
use crate::root_fit::{RootFit, RootPolicy};
use crate::scalar::{Real, Scalar};
use crate::storage::Storage;

/// What the last fit of an [`Esprit`] did; see [`Esprit::last_fit`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct EspritFitInfo {
    /// The number of singular values of the Hankel matrix that are at least
    /// `eps`, before the maximum number of terms cuts it. Zero when the fit
    /// is the empty sum for want of such a value.
    ///
    /// The singular values are those of the samples as they are given, and
    /// `eps` is absolute.
    pub rank: usize,
    /// `true` when the maximum number of terms cut the fit: the
    /// [`rank`](Self::rank) exceeds it, and the fit has the Prony roots of
    /// the dominant singular values only.
    pub capped: bool,
    /// The number of negative real Prony roots of real samples in the sum
    /// returned, each split into two terms with conjugate exponents. Zero for
    /// a complex scalar.
    ///
    /// The maximum number of terms bounds the Prony roots, and a split root
    /// counts once: the sum has at most `max_terms + split_roots` terms. The
    /// two terms of a split root oscillate between the points of the grid.
    pub split_roots: usize,
    /// The residual of the sum returned: the largest modulus of the
    /// difference between the samples and the sum on the grid, relative to
    /// the largest modulus of a sample.
    ///
    /// - It is 0 for samples that are all zero.
    /// - It is 1 for the empty sum of samples that are not, as with an `eps`
    ///   above every singular value, or when every Prony root was dropped.
    /// - It is `f64::INFINITY` when it is not finite: the exponents and
    ///   weights of the sum are finite, and its values overflow on the grid.
    ///
    /// It is relative also though `eps` is absolute, and `eps` does not bound
    /// it. The solver does not act on it: a fit that misses the samples is an
    /// `Ok`. It is computed in the scalar of the fit, as
    /// [`FastEspritFitInfo::residual`](crate::FastEspritFitInfo::residual),
    /// and carries rounding errors itself.
    pub residual: f64,
}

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
/// A sum that misses the samples is an `Ok`. [`last_fit`](Self::last_fit)
/// reports how well the sum returned fits them
/// ([`EspritFitInfo::residual`]), and whether the maximum number of terms cut
/// the fit ([`EspritFitInfo::capped`]).
///
/// [`new`](Self::new) allocates the Hankel matrix. The remaining work buffers,
/// among them its singular vectors, grow to the size the fits need and are kept.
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
pub struct Esprit<T: Scalar> {
    dimensions: Dimensions,
    /// The Hankel matrix of the scaled samples, column-major.
    hankel: Vec<T>,
    /// Its singular value decomposition.
    svd: SvdWorkspace<T>,
    prony_roots: PronyRoots<T>,
    root_fit: RootFit<T>,
    last_fit: Option<EspritFitInfo>,
}

impl<T: Scalar> fmt::Debug for Esprit<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Esprit")
            .field("n_samples", &self.dimensions.n_samples)
            .field("window_len", &self.dimensions.rows)
            .field("max_terms", &self.dimensions.max_terms)
            .field("last_fit", &self.last_fit)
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
    /// - [`Error::StorageTooLarge`] when an estimate of the storage of
    ///   the solver, for the largest fit of `max_terms` terms, exceeds
    ///   `isize::MAX` bytes. The bound is on the address space: without the
    ///   memory for a storage within it, this function or a fit aborts the
    ///   process, see [Memory](crate#memory).
    pub fn new(n_samples: usize, window_len: usize, max_terms: usize) -> Result<Self, Error> {
        let dimensions = Dimensions::new(n_samples, window_len, max_terms)?;
        let Dimensions { rows, cols, .. } = dimensions;
        Self::storage(&dimensions).check()?;
        Ok(Self {
            dimensions,
            hankel: vec![T::zero_impl(); rows * cols],
            svd: SvdWorkspace::new(),
            prony_roots: PronyRoots::new(),
            root_fit: RootFit::new(),
            last_fit: None,
        })
    }

    /// The large buffers of a solver of these dimensions, in a fit of
    /// `max_terms` terms.
    fn storage(dimensions: &Dimensions) -> Storage {
        let Dimensions {
            n_samples,
            rows,
            cols,
            max_terms,
        } = *dimensions;
        RootFit::<T>::storage(n_samples, max_terms)
            .and(PronyRoots::<T>::storage(max_terms))
            // The Hankel matrix.
            .matrices::<T>(1, rows, cols)
            .and(SvdWorkspace::<T>::storage(
                rows,
                cols,
                SingularVectors::Right,
            ))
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
    ///   finite, or a matrix they are computed from or the result of its
    ///   decomposition, so that there is no sum to return.
    ///
    /// A fit of finite samples is never an error because it is poor: a sum
    /// that misses the samples is an `Ok`. So it is with an impulse between
    /// the first and the last sample, as `[0, 1, 0, 0, 0]`.
    /// [`EspritFitInfo::residual`] tells a miss from a fit.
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
        self.last_fit = None;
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
        self.last_fit = None;
        check_parameters(self.dimensions.n_samples, samples.len(), grid, eps)?;
        self.fit_with_checked_parameters(samples, grid, eps)
    }

    /// What the last call of [`fit`](Self::fit) or
    /// [`fit_unchecked`](Self::fit_unchecked) did; `None` before the first
    /// call and after a call that failed.
    pub fn last_fit(&self) -> Option<&EspritFitInfo> {
        self.last_fit.as_ref()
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

        let scaled_samples = self.root_fit.scale(samples)?;

        //
        // The Hankel matrix of the scaled samples and its singular value
        // decomposition H = U S W^H.
        //
        for (j, column) in self.hankel.chunks_exact_mut(rows).enumerate() {
            column.copy_from_slice(&scaled_samples[j..j + rows]);
        }
        let svd = self.svd.compute(
            MatRef::from_column_major_slice(&self.hankel, rows, cols),
            SingularVectors::Right,
            Stage::PronyRoots,
        )?;

        // The rank: the number of singular values of the samples as they
        // were given that are at least `eps`. The singular values are scaled
        // back, not `eps` along: one that overflows is still above `eps` and
        // one that underflows below it, while a scaled `eps` that underflows
        // would let singular values of zero pass.
        let rank = svd
            .values
            .iter()
            .take_while(|&&s| self.root_fit.to_given_scale(s) >= eps)
            .count();

        //
        // The Prony roots, from the dominant right singular vectors.
        //
        let n_terms = rank.min(max_terms);
        let roots = self.prony_roots.compute(svd.v.get(.., ..n_terms))?;

        let fitted = self.root_fit.fit(roots, grid, RootPolicy::SplitAll)?;
        self.last_fit = Some(EspritFitInfo {
            rank,
            capped: rank > max_terms,
            split_roots: fitted.split_roots,
            residual: fitted.residual,
        });
        Ok(fitted.sum)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::allocations;
    use crate::test_support::{Random, TestScalar, in_all_scalars, noise};

    /// The estimate against the bytes held after a fit of noise, which takes
    /// the maximum number of terms, for square, tall and wide Hankel matrices:
    /// not below them but for buffers of a lower order, and not far above.
    fn the_storage_is_close_to_what_is_held<T: TestScalar>() {
        for (rows, cols, max_terms) in [
            (600, 600, 60),
            (300, 300, 300),
            (700, 300, 100),
            (300, 700, 100),
            (5000, 50, 40),
            (50, 5000, 40),
        ] {
            let n_samples = rows + cols - 1;
            let samples: Vec<T> = noise(&mut Random(1623), n_samples);
            let grid = Grid {
                x0: T::real_from_f64(0.0),
                delta: T::real_from_f64(1.0),
            };
            let run = || {
                let mut solver = Esprit::<T>::new(n_samples, rows, max_terms).unwrap();
                solver.fit(&samples, grid, T::real_from_f64(1e-4)).unwrap();
                solver
            };
            // The library of the matrix products keeps a buffer of the size of
            // the cache for each thread, from the first large product on.
            drop(run());
            let held = allocations::held_bytes(run);

            let dimensions = Dimensions::new(n_samples, rows, max_terms).unwrap();
            let counted = Esprit::<T>::storage(&dimensions).bytes().unwrap();
            let ratio = counted as f64 / held as f64;
            eprintln!("{}, {rows} x {cols}, {max_terms}: {ratio:.3}", T::TAG);
            assert!(
                (0.95..1.6).contains(&ratio),
                "{}, {rows} x {cols}, {max_terms}: {ratio}",
                T::TAG
            );
        }
    }

    #[test]
    fn the_storage_is_close_to_what_is_held_in_all_scalars() {
        in_all_scalars!(the_storage_is_close_to_what_is_held);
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
