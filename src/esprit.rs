//! The plain ESPRIT method: a fit of samples on a uniform grid by an
//! exponential sum, through the singular value decomposition of their
//! Hankel matrix.
//!
//! Port of `esprit.hpp`.

use std::fmt;

use faer::diag::DiagMut;
use faer::linalg::svd::{self, ComputeSvdVectors};
use faer::{MatMut, MatRef, Par};
use num_complex::Complex;

use crate::error::{Error, Stage};
use crate::exponential_sum::ExponentialSum;
use crate::prony::{
    self, ComplexOf, Dimensions, Grid, PronyRoots, check_finite, check_parameters, to_complex,
};
use crate::scalar::{Real, Scalar};
use crate::scratch::Scratch;
use crate::weights_solve::WeightsWorkspace;

/// The ESPRIT method for a fixed number of samples.
///
/// The solver fits samples $f_k = f(x_0 + k \\, \delta)$, $k = 0, \dots, N - 1$,
/// by an exponential sum with at most `max_terms` terms, as [`FastEsprit`]
/// does, but from the full singular value decomposition of the
/// $L \times (N - L + 1)$ Hankel matrix of the samples, where $L$ is
/// `window_len`. The number of terms is the number of singular values that
/// are at least `eps`, up to `max_terms`; every Prony root is kept, and the
/// weights come from a dense least-squares solve.
///
/// The method costs $O(N^3)$ operations and $O(N^2)$ memory for
/// $L \approx N / 2$. It is the reference the fast method is compared with;
/// use [`FastEsprit`] for anything else.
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
pub struct Esprit<T: Scalar> {
    dimensions: Dimensions,
    /// The Hankel matrix, column-major.
    hankel: Vec<T>,
    singular_values: Vec<T>,
    /// The right singular vectors, `cols x min(rows, cols)`, column-major.
    v: Vec<T>,
    prony_roots: PronyRoots<T>,
    /// The samples in the complex type.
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
    /// `window_len` rows and at most `max_terms` terms in a fit.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidDimensions`] unless
    ///   `1 <= max_terms <= min(window_len, n_samples - window_len + 1)`;
    /// - [`Error::StorageTooLarge`] when the large buffers of a solver of
    ///   these dimensions, those of a fit of `max_terms` terms included, have
    ///   more than `isize::MAX` bytes together.
    ///
    /// The second is a bound on the address space and does not promise that
    /// the memory exists: a solver within the bound and beyond the memory
    /// ends in an abort of the process, here or in a fit, as any failed
    /// allocation in Rust does.
    pub fn new(n_samples: usize, window_len: usize, max_terms: usize) -> Result<Self, Error> {
        let dimensions = Dimensions::new(n_samples, window_len, max_terms)?;
        let Dimensions { rows, cols, .. } = dimensions;
        let size = rows.min(cols);
        let zero = T::zero_impl();
        dimensions
            .fit_storage::<T>()
            // The Hankel matrix and its right singular vectors, and the
            // matrices for their computation: four of the shape of the
            // Hankel matrix and seven of its smaller dimension.
            .matrices::<T>(1 + 4, rows, cols)
            .matrices::<T>(1, cols, size)
            .matrices::<T>(7, size, size)
            .check()?;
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

    /// The number of samples the solver fits.
    pub fn n_samples(&self) -> usize {
        self.dimensions.n_samples
    }

    /// Fits `samples`, taken on `grid`, by an exponential sum.
    ///
    /// `eps` is absolute: the fit has one term for every singular value of
    /// the Hankel matrix that is at least `eps`, up to the maximum number of
    /// terms, and is the empty sum when there is none.
    ///
    /// The exponents and weights of the sum are complex also for real
    /// samples; the terms then come in conjugate pairs or are real. A
    /// negative real Prony root of real samples gives two terms, so the sum
    /// can have more terms than the maximum.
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
    ///   converge;
    /// - [`Error::NumericalBreakdown`] when an exponent or a weight of the
    ///   result is not finite.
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
        // The Hankel matrix and its singular value decomposition H = U S W^H.
        //
        for (j, column) in self.hankel.chunks_exact_mut(rows).enumerate() {
            column.copy_from_slice(&samples[j..j + rows]);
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
                Default::default(),
            )),
            Default::default(),
        );
        if decomposition.is_err() {
            // The decomposition fails on a matrix that is not finite, which
            // `fit_unchecked` lets through.
            let stage = Stage::PronyRoots;
            return Err(if samples.iter().all(|x| x.is_finite()) {
                Error::NoConvergence { stage }
            } else {
                Error::NumericalBreakdown { stage }
            });
        }
        if !self.singular_values.iter().all(|s| s.is_finite()) {
            return Err(Error::NumericalBreakdown {
                stage: Stage::PronyRoots,
            });
        }

        // The number of terms: the singular values that are at least `eps`.
        let n_terms = self.singular_values[..max_terms]
            .iter()
            .take_while(|s| s.real() >= eps)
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
        let roots = self.prony_roots.roots();

        //
        // The weights: the least-squares solution of the Vandermonde system,
        // by the dense solve.
        //
        self.complex_samples.clear();
        self.complex_samples
            .extend(samples.iter().map(|&x| to_complex(x)));
        self.weights.dense_solve(roots, &self.complex_samples)?;

        // The plain method does not scale its samples.
        prony::exponential_sum::<T>(roots, self.weights.weights(), 0, grid, T::IS_REAL)
    }
}
