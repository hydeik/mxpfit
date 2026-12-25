//! The fast ESPRIT method: a fit of samples on a uniform grid by an
//! exponential sum, through the partial Lanczos bidiagonalization of their
//! Hankel matrix.
//!
//! Port of `fast_esprit.hpp`.

use std::fmt;

use faer::diag::DiagMut;
use faer::dyn_stack::MemStack;
use faer::linalg::matmul::matmul;
use faer::linalg::svd::{self, ComputeSvdVectors};
use faer::matrix_free::{BiLinOp, LinOp};
use faer::reborrow::ReborrowMut;
use faer::{Accum, ColMut, ColRef, MatMut, MatRef, Par};
use num_complex::Complex;
use num_traits::{Float, NumCast, One, Zero};

use crate::error::{Error, Parameter, Stage};
use crate::exponential_sum::ExponentialSum;
use crate::hankel::HankelOperator;
use crate::lanczos::PartialLanczosBidiagonalization;
use crate::prony::{
    self, ComplexOf, Dimensions, Grid, PronyRoots, check_finite, check_parameters, real_of,
    to_complex,
};
use crate::scalar::{Field, Real, Scalar};
use crate::scratch::{Scratch, refill};
use crate::storage::Storage;
use crate::vector_state::zero_upper;
use crate::weights_solve::{WeightsPath, WeightsWorkspace};

/// The Lanczos bidiagonalization runs for at most this many steps more than
/// the maximum number of terms (ADR 0003).
const EXTRA_LANCZOS_STEPS: usize = 5;

/// A fit without its negative real Prony roots is a miss when its residual
/// exceeds this multiple of [`restart_accuracy`], and such a root is put back
/// when its term reaches it (ADR 0007).
const MISS_FACTOR: f64 = 100.0;

/// The fit with negative real Prony roots put back is taken when its
/// residual is at most this part of that of the fit without them (ADR 0007).
const ACCEPTED_RESIDUAL_RATIO: f64 = 0.1;

/// The seed of the default starting vector of the Lanczos bidiagonalization.
const START_VECTOR_SEED: u64 = 0x6d78_7066_6974_5f31;

/// How the weights of a fit were obtained.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum WeightsSolve {
    /// The preconditioned conjugate gradient iteration converged.
    Iterative {
        /// The number of completed iterations; zero when the first step, a
        /// solve with the preconditioner, was accepted.
        iterations: usize,
    },
    /// The iteration did not converge and the weights come from the dense
    /// solve: a column-pivoted QR factorization and a truncated singular
    /// value decomposition.
    Dense {
        /// The number of singular values retained.
        rank: usize,
    },
}

/// What the last fit of a [`FastEsprit`] did; see [`FastEsprit::last_fit`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct FitInfo {
    /// The Lanczos rank: the number of steps the partial Lanczos
    /// bidiagonalization of the Hankel matrix took until it reached the
    /// accuracy `eps` or stopped on a breakdown (see the limits of
    /// [`FastEsprit`]), or the number of steps it is allowed. For a
    /// bidiagonalization that was restarted from the row space of the
    /// matrix, that of the restart. Zero when the fit returned the empty
    /// sum without running it.
    pub lanczos_rank: usize,
    /// `true` when the maximum number of terms cut the fit: the Lanczos rank
    /// exceeds it, and the Lanczos subspace was truncated to its dominant
    /// directions. The fit then does not reach the accuracy `eps` in
    /// general.
    pub capped: bool,
    /// How the weights of the sum returned were obtained. A fit that puts
    /// negative real Prony roots back (see the limits of [`FastEsprit`])
    /// solves for the weights more than once; this is the solve that gave
    /// the weights of the sum.
    pub weights_solve: WeightsSolve,
    /// The number of negative real Prony roots of real samples that were
    /// split into two terms with conjugate exponents in the sum returned.
    /// Zero for a fit without such a root, for a complex scalar, and when
    /// the roots were tried and the fit without them was returned.
    ///
    /// The maximum number of terms bounds the Prony roots, and a split root
    /// counts once: the sum has at most `max_terms + split_roots` terms. The
    /// two terms of a split root oscillate between the points of the grid,
    /// with the imaginary parts $\pm \pi / \delta$ of their exponents; the
    /// accuracy of the fit holds on the grid only.
    pub split_roots: usize,
}

/// The fast ESPRIT method for a fixed number of samples.
///
/// The solver fits samples $f_k = f(x_0 + k \\, \delta)$, $k = 0, \dots, N - 1$,
/// by an exponential sum
///
/// $$ f(x) \approx \sum_{j=1}^{M} w_j \\, e^{-a_j x} $$
///
/// with at most `max_terms` Prony roots. The roots $z_j = e^{-a_j \delta}$
/// are the eigenvalues of a matrix built from the right Lanczos vectors of
/// the $L \times (N - L + 1)$ Hankel matrix of the samples, where $L$ is
/// `window_len`; roots outside the unit disk are discarded. The weights are
/// the least-squares solution of the Vandermonde system in the roots.
///
/// Every root gives one term, with one exception. A negative real root of
/// real samples has no conjugate partner, and most such roots do not belong
/// to the samples. The solver discards them, and puts them back when the
/// fit without them misses the samples (see the limits below); each is then
/// split into two terms with conjugate exponents and half the weight, so
/// that the sum is real on the grid. A split root adds one term: a sum has
/// at most `max_terms` terms plus [`FitInfo::split_roots`], and never more
/// than `2 max_terms`.
///
/// A fit does not depend on the size of the samples. They are multiplied by
/// a power of two that brings the largest to the size one, and the weights
/// of the fit by the inverse power; both products are exact unless a number
/// is subnormal. Samples times a constant therefore have the same
/// exponents, and weights times that constant, also where the squares of
/// the samples underflow or overflow. Subnormal samples carry fewer digits,
/// and their fit may miss the accuracy for it.
///
/// [`new`](Self::new) plans the FFTs of the products with the Hankel matrix
/// and allocates the storage of the Lanczos bidiagonalization. The remaining
/// work buffers grow to the size the fits need and are kept, so that a fit
/// repeated on samples of the same kind allocates nothing in the solver but
/// the sum it returns. In a fit that is not small the decompositions of the
/// linear algebra library (the eigenvalue solve for the Prony roots, the
/// singular value decomposition of a truncated Lanczos subspace) still
/// allocate temporary buffers of their own, from a size that depends on the
/// platform (a Lanczos rank of about 30 as measured on arm64), and so does
/// the dense solve for the weights when a fit falls back to it.
///
/// # Differences from the paper
///
/// The eigenvalues of the spectral matrix of equations (6) and (13) of Potts
/// and Tasche (2015) are the complex conjugates of the Prony roots; for
/// complex samples the solver conjugates them. When the Lanczos rank exceeds
/// `max_terms`, the Lanczos subspace is truncated to its `max_terms` dominant
/// directions before the roots are computed.
///
/// # Limits
///
/// A negative real Prony root of real samples, as the root $-1$ of
/// $f_k = c \\, (-1)^k$, is put back only when the fit without it misses the
/// scaled samples by more than $100 \max(\varepsilon, u^{3/4})$, for the
/// accuracy $\varepsilon$ of the fit and the machine epsilon $u$, and when
/// its term reaches that size on the grid. Below, the root stays discarded:
/// the fit is an `Ok`, and its error can reach that threshold relative to
/// the largest sample, not `eps`. [`Esprit`](crate::Esprit) picks up such a
/// root, and so does the fast method with the same samples in a complex
/// scalar. A miss can remain as well, where the roots put back do not
/// improve the fit enough; the fit without them is returned then. A fit
/// reports neither the roots that stay discarded nor a miss that remains: a
/// caller who needs to know evaluates the sum on the grid. The C++ version
/// never puts a root back.
///
/// The two terms of a split root oscillate between the points of the grid.
/// They fit the samples on the grid and say nothing about the function
/// between its points; [`FitInfo::split_roots`] tells whether a sum has
/// such terms.
///
/// A new Lanczos vector is made orthogonal to those before it by one pass
/// of the classical Gram-Schmidt process, as in the C++ version. Where that
/// pass leaves the vector below $1 / \sqrt{2}$ of its norm, the solver
/// makes a second pass, and where the second pass shrinks the vector by as
/// much again, it takes the vector to be zero and ends the
/// bidiagonalization: a breakdown. The C++ version normalizes such a vector
/// of rounding errors, so that its Lanczos vectors are no longer orthogonal
/// and the fit misses the samples. That happens with samples that are
/// constant, or one undamped mode at a frequency the FFT represents exactly
/// ($f_k = c$, $c \\, (-1)^k$, $c \\, i^k$), when their number $N$ is the
/// FFT length of the solver, so that the FFTs are not zero-padded: an even
/// $N$ of the form $2^a$ or $3 \cdot 2^a$. Every product of the Hankel
/// matrix with a vector is then proportional to one and the same vector
/// exactly, without a rounding error. The solver fits such samples. A fit
/// in which no pass leaves a vector below $1 / \sqrt{2}$ of its norm is
/// that of the C++ version.
///
/// After a breakdown [`FitInfo::lanczos_rank`] counts the steps taken, the
/// last of which may have a left Lanczos vector that is zero: a fit of one
/// term has the Lanczos rank 2, as it has without a breakdown, or 1 after
/// a restart (see below).
///
/// The Hankel matrix has to hold the terms of the samples: for $M$ terms
/// it needs `window_len >= M` rows and `n_samples - window_len + 1 >= M + 1`
/// columns, as for [`Esprit`](crate::Esprit), and [`new`](Self::new), which
/// cannot know $M$, does not require it. With fewer rows or columns the fit
/// is returned as an `Ok` and misses the samples, or it is
/// [`Error::NumericalBreakdown`]; so it is with `Esprit`.
///
/// From the starting vector of the solver the right Lanczos vectors span
/// the row space of the matrix one step after the number of terms, and the
/// bidiagonalization cannot take more steps than the smaller dimension.
/// When that dimension stops it before the vectors span the row space, the
/// solver restarts it from a vector in the row space, from which they span
/// that space at the number of terms. The C++ version does not: it needs
/// one row and one column more than stated above, and returns a sum that
/// misses the samples without them.
///
/// The restart runs to the accuracy `eps`, or to the rounding errors of the
/// scalar if `eps` is below them. Samples with noise above `eps` in a
/// window that stops the bidiagonalization are fitted from the row space of
/// the matrix as well: within the noise, as in the C++ version, and not
/// with the same sum.
///
/// # Reference
///
/// D. Potts and M. Tasche, "Fast ESPRIT algorithms based on partial singular
/// value decompositions", Appl. Numer. Math. **88** (2015) 31-45.
///
/// # Example
///
/// ```
/// use mxpfit::{FastEsprit, Grid};
///
/// // 64 samples of 2 exp(-x) + exp(-3 x) on the grid x_k = 0.1 k.
/// let samples: Vec<f64> = (0..64)
///     .map(|k| {
///         let x = 0.1 * k as f64;
///         2.0 * (-x).exp() + (-3.0 * x).exp()
///     })
///     .collect();
///
/// let mut solver = FastEsprit::new(64, 32, 8)?;
/// let grid = Grid { x0: 0.0, delta: 0.1 };
/// let sum = solver.fit(&samples, grid, 1e-10)?;
///
/// let value = sum.as_ref().eval(0.55);
/// let exact = 2.0 * (-0.55f64).exp() + (-1.65f64).exp();
/// assert!((value.re - exact).abs() < 1e-8 && value.im.abs() < 1e-8);
/// # Ok::<(), mxpfit::Error>(())
/// ```
pub struct FastEsprit<T: Scalar> {
    dimensions: Dimensions,
    hankel: HankelOperator<T>,
    lanczos: PartialLanczosBidiagonalization<T>,
    /// The starting vector of the solver, of norm one.
    start_vector: Vec<T>,
    /// The starting vector of a restarted bidiagonalization, in the row
    /// space of the Hankel matrix of the fit and of norm one; before the
    /// restart, the work space of the test whether to restart.
    row_space_start: Vec<T>,
    /// The sum of the left Lanczos vectors, of norm one: the product of the
    /// adjoint of the Hankel matrix with it is `row_space_start`.
    left_start: Vec<T>,
    truncation: SubspaceTruncation<T>,
    prony_roots: PronyRoots<T>,
    /// The samples of the fit times a power of two, the largest of size one.
    scaled_samples: Vec<T>,
    /// The scaled samples in the complex type.
    complex_samples: Vec<ComplexOf<T>>,
    weights: WeightsWorkspace<ComplexOf<T>>,
    scratch: Scratch,
    last_fit: Option<FitInfo>,
}

/// The storage of the truncation of the Lanczos subspace.
#[derive(Debug)]
struct SubspaceTruncation<T: Scalar> {
    /// The bidiagonal matrix, dense and column-major.
    bidiagonal: Vec<Real<T>>,
    singular_values: Vec<Real<T>>,
    /// Its right singular vectors.
    v: Vec<Real<T>>,
    /// The dominant ones in the type of the samples.
    v_dominant: Vec<T>,
    /// The basis of the truncated subspace.
    basis: Vec<T>,
}

impl<T: Scalar> fmt::Debug for FastEsprit<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FastEsprit")
            .field("n_samples", &self.dimensions.n_samples)
            .field("window_len", &self.dimensions.rows)
            .field("max_terms", &self.dimensions.max_terms)
            .field("last_fit", &self.last_fit)
            .finish_non_exhaustive()
    }
}

impl<T: Scalar> FastEsprit<T> {
    /// Creates the solver for `n_samples` samples, with a Hankel matrix of
    /// `window_len` rows and at most `max_terms` Prony roots in a fit.
    ///
    /// The sum of a fit has one term for each root, and one more for each
    /// negative real root of real samples that is split
    /// ([`FitInfo::split_roots`]): at most `2 max_terms`.
    ///
    /// `window_len = n_samples / 2` is the usual choice. The cost of a fit
    /// grows with `max_terms`: the Lanczos bidiagonalization takes up to
    /// `max_terms + 5` steps.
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
        let zero = T::from_real(Real::<T>::zero());
        let nsteps = Self::max_steps(&dimensions);
        Self::storage(&dimensions).check()?;
        let mut start_vector = default_start_vector::<T>(cols);
        let normalized = normalize(&mut start_vector);
        debug_assert!(normalized, "the default starting vector is not zero");
        Ok(Self {
            dimensions,
            hankel: HankelOperator::new(rows, cols, &vec![zero; n_samples]),
            lanczos: PartialLanczosBidiagonalization::new(rows, cols, nsteps),
            start_vector,
            row_space_start: vec![zero; cols],
            left_start: vec![zero; rows],
            truncation: SubspaceTruncation {
                bidiagonal: Vec::new(),
                singular_values: Vec::new(),
                v: Vec::new(),
                v_dominant: Vec::new(),
                basis: Vec::new(),
            },
            prony_roots: PronyRoots::new(),
            scaled_samples: Vec::with_capacity(n_samples),
            complex_samples: Vec::new(),
            weights: WeightsWorkspace::new(),
            scratch: Scratch::new(),
            last_fit: None,
        })
    }

    /// The number of steps the Lanczos bidiagonalization is allowed.
    fn max_steps(dimensions: &Dimensions) -> usize {
        let Dimensions {
            rows,
            cols,
            max_terms,
            ..
        } = *dimensions;
        rows.min(cols)
            .min(max_terms.saturating_add(EXTRA_LANCZOS_STEPS))
    }

    /// The large buffers of a solver of these dimensions, in a fit of
    /// `max_terms` terms whose Lanczos subspace is truncated and whose
    /// weights come from the dense solve.
    fn storage(dimensions: &Dimensions) -> Storage {
        let Dimensions {
            n_samples,
            rows,
            cols,
            max_terms,
        } = *dimensions;
        let nsteps = Self::max_steps(dimensions);
        dimensions
            .fit_storage::<T>()
            // The samples, scaled and, in this function, zero; two vectors
            // as long as a row of the Hankel matrix and one as long as a
            // column.
            .vectors::<T>(2, n_samples)
            .vectors::<T>(2, cols)
            .vectors::<T>(1, rows)
            // The FFTs, whose length is less than twice the number of
            // samples but for the smallest: the signal, two spectra, the
            // scratch buffer and the twiddle factors of two plans.
            .vectors::<T>(2, n_samples)
            .vectors::<Complex<Real<T>>>(2 * 5, n_samples)
            // The Lanczos vectors.
            .matrices::<T>(1, rows, nsteps)
            .matrices::<T>(1, cols, nsteps)
            // The truncation of the Lanczos subspace: the bidiagonal matrix,
            // its singular vectors and four matrices for their computation;
            // the dominant ones and the basis.
            .matrices::<Real<T>>(2 + 4, nsteps, nsteps)
            .matrices::<T>(1, nsteps, max_terms)
            .matrices::<T>(1, cols, max_terms)
    }

    /// The number of samples the solver fits.
    pub fn n_samples(&self) -> usize {
        self.dimensions.n_samples
    }

    /// Replaces the starting vector of the Lanczos bidiagonalization by
    /// `start_vector`, scaled to norm one. Its length is the number of
    /// columns of the Hankel matrix, `n_samples - window_len + 1`.
    ///
    /// By default the solver uses a pseudo-random vector drawn inside the
    /// crate from a fixed seed, so that two solvers give the same fit of the
    /// same samples. That vector is the same within one version of the
    /// crate; it is not guaranteed to stay the same across versions.
    ///
    /// A bidiagonalization that a dimension of the Hankel matrix stops
    /// before its right vectors span the row space of the matrix is
    /// restarted from a vector in the row space, which follows from the
    /// starting vector (see the limits of the solver).
    ///
    /// The Lanczos bidiagonalization sees the samples only through the
    /// products of their Hankel matrix with the starting vector and the
    /// vectors that follow from it. A starting vector that the Hankel matrix
    /// maps to zero is not rejected: the fit with it is the empty sum,
    /// whatever the samples, and a vector close to such a one gives a poor
    /// fit. With the default vector this happens only for samples that are
    /// all zero. A vector with few nonzero entries, or one built from the
    /// samples, is a poor choice; a vector without structure is a safe one.
    ///
    /// # Errors
    ///
    /// - [`Error::LengthMismatch`] when the vector has another length;
    /// - [`Error::NonFinite`] when an entry is NaN or infinite, with the
    ///   index of the first;
    /// - [`Error::InvalidParameter`] with [`Parameter::StartVector`] when
    ///   every entry is zero.
    ///
    /// The starting vector of the solver is unchanged after an error.
    pub fn set_start_vector(&mut self, start_vector: &[T]) -> Result<(), Error> {
        let expected = self.dimensions.cols;
        if start_vector.len() != expected {
            return Err(Error::LengthMismatch {
                expected,
                found: start_vector.len(),
            });
        }
        check_finite(start_vector)?;
        if start_vector.iter().all(|&x| x == T::zero_impl()) {
            return Err(Error::InvalidParameter(Parameter::StartVector));
        }
        self.start_vector.copy_from_slice(start_vector);
        let normalized = normalize(&mut self.start_vector);
        debug_assert!(normalized, "a finite nonzero vector can be normalized");
        Ok(())
    }

    /// Fits `samples`, taken on `grid`, by an exponential sum to the
    /// accuracy `eps`.
    ///
    /// `eps` is relative to the size of the samples: the Lanczos
    /// bidiagonalization stops when it has captured the Hankel matrix up to
    /// `eps` times its Frobenius norm. With `eps >= 1` the fit is the empty
    /// sum, as it is for samples that are all zero. The number of terms can
    /// differ from the Lanczos rank: a Prony root that is discarded takes a
    /// term away, and a negative real root that is put back and split
    /// ([`FitInfo::split_roots`]) adds one.
    ///
    /// The samples may have any size: they are scaled by a power of two
    /// before the fit, and the weights are scaled back (see
    /// [`FastEsprit`]). What [`last_fit`](Self::last_fit) reports is the
    /// fit of the scaled samples.
    ///
    /// The exponents and weights of the sum are complex also for real
    /// samples; the terms then come in conjugate pairs or are real. A
    /// negative real Prony root of real samples that the fit keeps gives two
    /// terms, so the sum can have more terms than the maximum.
    ///
    /// # Errors
    ///
    /// - [`Error::LengthMismatch`] when `samples` does not have the length
    ///   the solver was created for;
    /// - [`Error::InvalidParameter`] when `eps` or `grid.delta` is not
    ///   positive and finite, or `grid.x0` is not finite;
    /// - [`Error::NonFinite`] when a sample is NaN or infinite, with the
    ///   index of the first;
    /// - [`Error::NoConvergence`] when the eigenvalue solve for the Prony
    ///   roots, or a singular value decomposition, does not converge;
    /// - [`Error::NumericalBreakdown`] when an exponent or a weight of the
    ///   result is not finite; a weight also when it leaves the range of
    ///   the scalar as it is scaled back to the size of the samples or
    ///   shifted by `grid.x0`. So it is for a fit with negative real roots
    ///   put back: the fit without them, which misses the samples, is not
    ///   returned in its place.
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

    /// [`fit`](Self::fit) without the check of the samples for values that
    /// are NaN or infinite.
    ///
    /// The length of `samples`, `eps` and `grid` are checked as in `fit`.
    /// With a sample that is not finite the call neither panics nor fails to
    /// return; it ends with [`Error::NumericalBreakdown`], and does not say
    /// which sample it was. A sum that is returned has finite exponents and
    /// weights. The samples are read once all the same: for their size,
    /// by which the fit scales them, or with `eps >= 1`, where the fit is
    /// the empty sum and nothing is computed, for such a value.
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
    pub fn last_fit(&self) -> Option<&FitInfo> {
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
            cols, max_terms, ..
        } = self.dimensions;
        let prony_breakdown = Error::NumericalBreakdown {
            stage: Stage::PronyRoots,
        };
        let empty = |lanczos_rank: usize| FitInfo {
            lanczos_rank,
            capped: false,
            weights_solve: WeightsSolve::Iterative { iterations: 0 },
            split_roots: 0,
        };
        if eps >= Real::<T>::one() {
            // The zero function is within `eps` of the samples, relative to
            // their size. Nothing is computed that samples which are not
            // finite would break, so they are looked for here: an `Ok` of
            // `fit_unchecked` is a fit of finite samples.
            if !samples.iter().all(|x| x.is_finite()) {
                return Err(prony_breakdown);
            }
            self.last_fit = Some(empty(0));
            return Ok(prony::empty_sum::<T>());
        }

        //
        // The samples are scaled by a power of two, so that the largest has
        // the size one, and the weights are scaled back at the end: the
        // norms of the fit are computed from squares, which underflow or
        // overflow for samples that are far from one. The scaling is exact
        // (a subnormal sample apart, which gains no digits by it), so that
        // the exponents of the fit do not depend on it. The oracle does not
        // scale.
        //
        let Some(power) = power_of_two_of_the_largest(samples) else {
            // Samples that are not finite, in `fit_unchecked`.
            return Err(prony_breakdown);
        };
        self.scaled_samples.clear();
        self.scaled_samples
            .extend(samples.iter().map(|x| x.scalbn(-power)));
        let samples = &self.scaled_samples[..];

        //
        // Partial Lanczos bidiagonalization of the Hankel matrix, H = P B Q^H.
        //
        let stack = self.scratch.stack(self.hankel.set_coeffs_scratch());
        self.hankel.set_coeffs(samples, stack);
        let stack = self
            .scratch
            .stack(PartialLanczosBidiagonalization::<T>::compute_scratch(
                &self.hankel,
            ));
        self.lanczos
            .compute(&self.hankel, eps, &self.start_vector, stack);
        let (alpha, beta) = (self.lanczos.alpha(), self.lanczos.beta());
        if !alpha.iter().chain(beta).all(|x| Float::is_finite(*x)) {
            // Samples that are not finite, in `fit_unchecked`.
            return Err(prony_breakdown);
        }
        if alpha[0] == Real::<T>::zero() {
            // The Hankel matrix maps the starting vector to zero: for the
            // default vector, the samples are all zero. A vector of the
            // caller can lie in the null space of the matrix of samples that
            // are not zero; the fit is the empty sum then as well, as in the
            // oracle (see `set_start_vector`).
            self.last_fit = Some(empty(self.lanczos.rank()));
            return Ok(prony::empty_sum::<T>());
        }

        //
        // A bidiagonalization that took as many steps as the Hankel matrix
        // has rows or columns was stopped by the matrix (it stops one step
        // short of its limit when it reaches the accuracy). From the vector
        // `v` of the solver, which has a part outside the row space of the
        // matrix, the right Lanczos vectors span that space one step after
        // the number of terms of the samples, a step such a matrix may have
        // no room for. The bidiagonalization is then restarted from a vector
        // in the row space, from which the right vectors stay in it and
        // span it at the number of terms (ADR 0005).
        //
        // A bidiagonalization that stopped on a breakdown is not restarted
        // for it: its right vectors span the row space, and it has taken
        // fewer steps than the matrix has rows and columns (ADR 0006). The
        // one stop that has not is that of a left vector in the last step
        // the matrix allows, which the number of steps does not tell from
        // a bidiagonalization that ran out of them; the test of ADR 0005
        // decides as for any other. With more columns than rows the
        // coefficient of the step that would follow is exactly zero, the
        // left vector being zero, and there is no restart. With as many
        // steps as columns the right vectors span every vector, breakdown
        // or not, and the restart is needed.
        //
        if lanczos_spans_too_little(
            &mut self.lanczos,
            &self.hankel,
            eps,
            &mut self.row_space_start,
            stack,
        ) {
            // `H^H u`, where `u` is the sum of the left Lanczos vectors: a
            // vector with a part along every direction they found.
            let p = self.lanczos.p();
            for (i, u) in self.left_start.iter_mut().enumerate() {
                *u = (0..p.ncols()).fold(T::zero_impl(), |sum, j| sum + p[(i, j)]);
            }
            if crate::diag::audited::<T>("left_sum") {
                // [DEBUG-86]
                use crate::diag;
                let (mut error, mut size) = (0.0f64, 0.0f64);
                for (i, u) in self.left_start.iter().enumerate() {
                    let exact: diag::C64 = (0..p.ncols()).map(|j| diag::w(p[(i, j)])).sum();
                    error = error.max((diag::w(*u) - exact).norm());
                    size = size.max(exact.norm());
                }
                diag::record("left_sum", p.ncols(), error / size);
            }
            let restarted = self.left_start.iter().all(|x| x.is_finite())
                && normalize(&mut self.left_start)
                && {
                    self.hankel.adjoint_apply(
                        ColMut::from_slice_mut(&mut self.row_space_start).as_mat_mut(),
                        ColRef::from_slice(&self.left_start).as_mat(),
                        Par::Seq,
                        stack,
                    );
                    self.row_space_start.iter().all(|x| x.is_finite())
                        && normalize(&mut self.row_space_start)
                };
            // A vector that overflowed, or underflowed to zero, leaves the
            // first bidiagonalization in place.
            if restarted {
                self.lanczos.compute(
                    &self.hankel,
                    restart_accuracy::<T>(eps),
                    &self.row_space_start,
                    stack,
                );
            }
        }
        let lanczos_rank = self.lanczos.rank();
        let (alpha, beta) = (self.lanczos.alpha(), self.lanczos.beta());
        if !alpha.iter().chain(beta).all(|x| Float::is_finite(*x)) {
            return Err(prony_breakdown);
        }

        //
        // The Prony roots, from the basis Q of the Lanczos subspace. If the
        // Lanczos rank exceeds the maximum number of terms the subspace is
        // truncated to its dominant directions first: with the SVD of the
        // bidiagonal matrix, B = U S V^T, the Hankel matrix is
        // H = (P U) S (Q V)^H, and the first `max_terms` columns of Q V are
        // its approximate dominant right singular vectors (ADR 0003).
        //
        let capped = lanczos_rank > max_terms;
        let basis = if capped {
            self.truncation
                .compute(self.lanczos.q(), alpha, beta, max_terms, &mut self.scratch)?
        } else {
            self.lanczos.q()
        };
        {
            // [DEBUG-79]
            let f = |x: Real<T>| <f64 as NumCast>::from(x).unwrap();
            eprintln!("[DEBUG-79] lanczos_rank {lanczos_rank} capped {capped}");
            eprintln!(
                "[DEBUG-79] alpha {:?}",
                alpha.iter().map(|&x| f(x)).collect::<Vec<_>>()
            );
            eprintln!(
                "[DEBUG-79] beta {:?}",
                beta.iter().map(|&x| f(x)).collect::<Vec<_>>()
            );
            let q = self.lanczos.q();
            let mut worst = 0.0f64;
            for i in 0..q.ncols() {
                for j in 0..=i {
                    let mut d = 0.0f64;
                    for r in 0..q.nrows() {
                        d += f(q[(r, i)].real()) * f(q[(r, j)].real());
                    }
                    worst = worst.max((d - if i == j { 1.0 } else { 0.0 }).abs());
                }
            }
            eprintln!("[DEBUG-79] max |Q^T Q - I| {worst:.3e}");
            let mut worst_diag = 0.0f64;
            let mut worst_off = 0.0f64;
            let mut where_off = (0, 0);
            for i in 0..q.ncols() {
                for j in 0..=i {
                    let mut d = 0.0f64;
                    for r in 0..q.nrows() {
                        d += f(q[(r, i)].real()) * f(q[(r, j)].real());
                    }
                    if i == j {
                        if (d - 1.0).abs() > worst_diag {
                            worst_diag = (d - 1.0).abs();
                            eprintln!("[DEBUG-79] column {i} of Q: norm^2 - 1 = {:+.3e}", d - 1.0);
                        }
                    } else if d.abs() > worst_off {
                        worst_off = d.abs();
                        where_off = (i, j);
                    }
                }
            }
            println!(
                "[SUMMARY-79] Q: max |q_i.q_i - 1| {worst_diag:.2e} max |q_i.q_j| {worst_off:.2e} at {where_off:?};"
            );
            let last_row: f64 = (0..basis.ncols())
                .map(|j| f(basis[(basis.nrows() - 1, j)].abs2()))
                .sum();
            eprintln!("[DEBUG-79] |nu|^2 {last_row:.6e}");
        }
        self.prony_roots.compute(basis, &mut self.scratch)?;
        if T::IS_REAL {
            // [DEBUG-79] the roots of the same basis, with the spectral
            // matrix and its eigenvalues in double precision.
            let f = |x: Real<T>| <f64 as NumCast>::from(x).unwrap();
            let (nr, nc) = (basis.nrows(), basis.ncols());
            let mut wide = vec![0.0f64; nr * nc];
            for j in 0..nc {
                for i in 0..nr {
                    wide[i + j * nr] = f(basis[(i, j)].real());
                }
            }
            if std::env::var_os("DIAG_ORTHONORMALIZE").is_some() {
                // Modified Gram-Schmidt, twice, in double precision.
                for j in 0..nc {
                    for _ in 0..2 {
                        for k in 0..j {
                            let (head, tail) = wide.split_at_mut(j * nr);
                            let (qk, qj) = (&head[k * nr..(k + 1) * nr], &mut tail[..nr]);
                            let d: f64 = qk.iter().zip(qj.iter()).map(|(a, b)| a * b).sum();
                            for (b, a) in qj.iter_mut().zip(qk) {
                                *b -= d * a;
                            }
                        }
                    }
                    let qj = &mut wide[j * nr..(j + 1) * nr];
                    let norm = qj.iter().map(|x| x * x).sum::<f64>().sqrt();
                    qj.iter_mut().for_each(|x| *x /= norm);
                }
            }
            let mut roots = PronyRoots::<f64>::new();
            roots
                .compute(
                    MatRef::from_column_major_slice(&wide, nr, nc),
                    &mut Scratch::new(),
                )
                .unwrap();
            let moduli: Vec<f64> = roots.roots().iter().map(|z| z.norm()).collect();
            // The largest distance of an exact root of Example 2, whose
            // angles are 0, pi/4 and pi/2, from the closest root found.
            let far = |found: &[(f64, f64)]| {
                [0.0f64, 0.25, 0.5]
                    .iter()
                    .map(|t| (t * std::f64::consts::PI).sin_cos())
                    .map(|(y, x)| {
                        found.iter().fold(f64::INFINITY, |a, z| a.min((z.0 - x).hypot(z.1 - y)))
                    })
                    .fold(0.0, f64::max)
            };
            let narrow: Vec<_> = (self.prony_roots.roots().iter())
                .map(|z| (f(z.real()), f(z.imag())))
                .collect();
            let exact: Vec<_> = roots.roots().iter().map(|z| (z.re, z.im)).collect();
            println!(
                "[SUMMARY-85] mode distance {:.3e} with f64 spectral matrix {:.3e}",
                far(&narrow),
                far(&exact)
            );
            let largest = moduli.iter().fold(0.0f64, |a, &b| a.max(b));
            println!(
                "[SUMMARY-79] f64 roots of this basis: outside {} max|z|-1 {:+.3e};",
                moduli.iter().filter(|&&m| m > 1.0).count(),
                largest - 1.0,
            );
        }
        {
            // [DEBUG-79]
            let f = |x: Real<T>| <f64 as NumCast>::from(x).unwrap();
            let n = samples.len() as f64;
            for z in self.prony_roots.roots() {
                let (re, im) = (f(z.real()), f(z.imag()));
                let modulus = re.hypot(im);
                eprintln!(
                    "[DEBUG-79] root {re:+.9e} {im:+.9e} |z|-1 {:+.3e} |z|^(N-1) {:.3e}",
                    modulus - 1.0,
                    modulus.powf(n - 1.0)
                );
            }
        }
        {
            // [DEBUG-79]
            let f = |x: Real<T>| <f64 as NumCast>::from(x).unwrap();
            let moduli: Vec<f64> = self
                .prony_roots
                .roots()
                .iter()
                .map(|z| f(z.real()).hypot(f(z.imag())))
                .collect();
            let largest = moduli.iter().fold(0.0f64, |a, &b| a.max(b));
            println!(
                "[SUMMARY-79] rank {lanczos_rank} outside {} max|z|-1 {:+.3e} growth {:.3e}",
                moduli.iter().filter(|&&m| m > 1.0).count(),
                largest - 1.0,
                largest.powf(samples.len() as f64 - 1.0)
            );
        }
        let tolerance = match std::env::var("DIAG_RETAIN_TOL") {
            Ok(value) => <Real<T> as NumCast>::from(value.parse::<f64>().unwrap()).unwrap(),
            Err(_) => Float::sqrt(eps),
        };
        self.prony_roots.retain_unit_disk(tolerance);
        eprintln!("[DEBUG-79] kept {} roots", self.prony_roots.roots().len());
        {
            let f = |x: Real<T>| <f64 as NumCast>::from(x).unwrap();
            let kept: Vec<f64> = (self.prony_roots.roots().iter())
                .map(|z| f(z.real()).hypot(f(z.imag())))
                .collect();
            println!(
                "[SUMMARY-85] kept {} kept_outside {} kept_max-1 {:+.3e}",
                kept.len(),
                kept.iter().filter(|&&m| m > 1.0).count(),
                kept.iter().fold(0.0f64, |a, &b| a.max(b)) - 1.0
            );
        }
        let roots = self.prony_roots.roots();
        debug_assert!(roots.len() <= max_terms && cols >= roots.len());

        //
        // The weights: the least-squares solution of the Vandermonde system.
        //
        self.complex_samples.clear();
        self.complex_samples
            .extend(samples.iter().map(|&x| to_complex(x)));
        let path = self.weights.solve(
            roots,
            &self.complex_samples,
            eps,
            max_iterations(roots.len()),
        )?;

        //
        // For real samples the negative real roots were discarded. When the
        // samples have such a root, the fit misses them, and the fit with
        // the roots put back and split takes its place (ADR 0007).
        //
        let refit = self.refit_after_a_miss(eps);
        let (roots, path, split_roots) = match refit {
            Some(Refit { path, split_roots }) => (
                self.prony_roots.roots_with_negative_real(),
                path,
                split_roots,
            ),
            None => (self.prony_roots.roots(), path, 0),
        };

        // The weights are scaled back to the samples as they were given.
        let sum = prony::exponential_sum::<T>(
            roots,
            self.weights.weights(),
            power,
            grid,
            split_roots > 0,
        )?;
        self.last_fit = Some(FitInfo {
            lanczos_rank,
            capped,
            weights_solve: match path {
                WeightsPath::ConjugateGradient { iterations } => {
                    WeightsSolve::Iterative { iterations }
                }
                WeightsPath::Dense { rank } => WeightsSolve::Dense { rank },
            },
            split_roots,
        });
        Ok(sum)
    }

    /// Puts the negative real Prony roots that were discarded back when the
    /// fit without them, whose weights were solved for last, is a miss
    /// (ADR 0007). The residuals and the terms are those of the scaled
    /// samples.
    ///
    /// `Some` when the fit with roots put back is taken: its roots are
    /// [`PronyRoots::roots_with_negative_real`] and its weights are left in the
    /// workspace. Otherwise the fit without them stands, and its weights are
    /// in the workspace as before; so it is when a further solve fails.
    fn refit_after_a_miss(&mut self, eps: Real<T>) -> Option<Refit> {
        if self.prony_roots.roots_with_negative_real().is_empty() {
            return None;
        }
        let threshold = real_of::<T>(MISS_FACTOR) * restart_accuracy::<T>(eps);
        let residual = self
            .weights
            .largest_residual(self.prony_roots.roots(), &self.complex_samples)?;
        if residual <= threshold {
            return None;
        }
        self.weights.set_aside();
        let refit = self.refit(
            eps,
            threshold,
            real_of::<T>(ACCEPTED_RESIDUAL_RATIO) * residual,
        );
        if refit.is_none() {
            self.weights.bring_back();
        }
        refit
    }

    /// The fit with those negative real roots put back whose term reaches
    /// `threshold`; `None` when there is none, when the residual exceeds
    /// `accepted_residual`, and when a solve fails.
    fn refit(
        &mut self,
        eps: Real<T>,
        threshold: Real<T>,
        accepted_residual: Real<T>,
    ) -> Option<Refit> {
        let samples = &self.complex_samples[..];
        let roots = self.prony_roots.roots_with_negative_real();
        let n_roots = roots.len();
        let mut path = self
            .weights
            .solve(roots, samples, eps, max_iterations(n_roots))
            .ok()?;
        let split_roots =
            self.prony_roots
                .discard_small_terms(self.weights.weights(), samples.len(), threshold);
        if split_roots == 0 {
            return None;
        }
        let roots = self.prony_roots.roots_with_negative_real();
        if roots.len() < n_roots {
            path = self
                .weights
                .solve(roots, samples, eps, max_iterations(roots.len()))
                .ok()?;
        }
        let residual = self.weights.largest_residual(roots, samples)?;
        (residual <= accepted_residual).then_some(Refit { path, split_roots })
    }
}

/// A fit with negative real Prony roots put back that is taken.
struct Refit {
    /// How its weights were obtained.
    path: WeightsPath,
    /// The number of negative real roots, each to be split into two terms.
    split_roots: usize,
}

/// The limit of the iteration for the weights of `n_roots` Prony roots.
fn max_iterations(n_roots: usize) -> usize {
    (5 * n_roots).max(100)
}

impl<T: Scalar> SubspaceTruncation<T> {
    /// The basis `Q V_M` of the truncated Lanczos subspace: `q` holds the
    /// right Lanczos vectors, `alpha` and `beta` the bidiagonal matrix, and
    /// `V_M` its `max_terms` dominant right singular vectors.
    fn compute(
        &mut self,
        q: MatRef<'_, T>,
        alpha: &[Real<T>],
        beta: &[Real<T>],
        max_terms: usize,
        scratch: &mut Scratch,
    ) -> Result<MatRef<'_, T>, Error> {
        let k = alpha.len();
        let zero = Real::<T>::zero();
        let par = Par::Seq;

        refill(&mut self.bidiagonal, k * k, zero);
        for (i, &a) in alpha.iter().enumerate() {
            self.bidiagonal[i + i * k] = a;
        }
        for (i, &b) in beta.iter().enumerate() {
            self.bidiagonal[i + (i + 1) * k] = b;
        }
        refill(&mut self.singular_values, k, zero);
        refill(&mut self.v, k * k, zero);
        let (no, full) = (ComputeSvdVectors::No, ComputeSvdVectors::Full);
        let decomposition = svd::svd(
            MatRef::from_column_major_slice(&self.bidiagonal, k, k),
            DiagMut::from_slice_mut(&mut self.singular_values),
            None,
            Some(MatMut::from_column_major_slice_mut(&mut self.v, k, k)),
            par,
            scratch.stack(svd::svd_scratch::<Real<T>>(
                k,
                k,
                no,
                full,
                par,
                Default::default(),
            )),
            Default::default(),
        );
        zero_upper();
        decomposition.map_err(|_| Error::NoConvergence {
            stage: Stage::PronyRoots,
        })?;

        self.v_dominant.clear();
        self.v_dominant
            .extend(self.v[..k * max_terms].iter().map(|&x| T::from_real(x)));
        refill(&mut self.basis, q.nrows() * max_terms, T::zero_impl());
        // Column by column: see `PronyRoots::compute`.
        let v_dominant = MatRef::from_column_major_slice(&self.v_dominant, k, max_terms);
        let mut basis = MatMut::from_column_major_slice_mut(&mut self.basis, q.nrows(), max_terms);
        for j in 0..max_terms {
            matmul(
                basis.rb_mut().get_mut(.., j..j + 1),
                Accum::Replace,
                q,
                v_dominant.get(.., j..j + 1),
                T::one_impl(),
                par,
            );
            zero_upper();
        }
        Ok(MatRef::from_column_major_slice(
            &self.basis,
            q.nrows(),
            max_terms,
        ))
    }
}

/// Fits `samples`, taken on `grid`, by an exponential sum to the accuracy
/// `eps` with the fast ESPRIT method.
///
/// This is [`FastEsprit::fit`] on a solver created for the call, with
/// `window_len = samples.len() / 2`, `max_terms = window_len` and the default
/// starting vector. Use [`FastEsprit`] to choose them, or to fit several
/// sets of samples of one length.
///
/// # Errors
///
/// [`Error::InvalidDimensions`] for fewer than two samples,
/// [`Error::StorageTooLarge`] for so many that the storage of the solver
/// exceeds the bound of [`FastEsprit::new`], and the errors of
/// [`FastEsprit::fit`].
pub fn fast_esprit<T: Scalar>(
    samples: &[T],
    grid: Grid<Real<T>>,
    eps: Real<T>,
) -> Result<ExponentialSum<Complex<Real<T>>>, Error> {
    let window_len = samples.len() / 2;
    FastEsprit::new(samples.len(), window_len, window_len)?.fit(samples, grid, eps)
}

/// The generator SplitMix64 (Steele, Lea and Flood 2014).
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// A number uniform in `[-1, 1)`, from the 24 high bits of one draw, so
    /// that it is exact in single precision as well.
    fn uniform<R: Float>(&mut self) -> R {
        let k = (self.next() >> 40) as f64;
        <R as NumCast>::from(k / 8_388_608.0 - 1.0).expect("a number in [-1, 1) converts")
    }
}

/// The default starting vector, before it is normalized: every component,
/// the real and the imaginary part of a complex one apart, uniform in
/// `[-1, 1)`.
fn default_start_vector<T: Scalar>(len: usize) -> Vec<T> {
    let mut generator = SplitMix64(START_VECTOR_SEED);
    (0..len)
        .map(|_| {
            let re = generator.uniform();
            let im = if T::IS_REAL {
                Real::<T>::zero()
            } else {
                generator.uniform()
            };
            T::from_re_im(re, im)
        })
        .collect()
}

/// The power of two $p$ of the largest sample, by the larger of the moduli
/// of its real and imaginary parts, which neither overflows nor underflows:
/// that part is $m \\, 2^p$ with $1 \\le m < 2$. Zero for samples that are
/// all zero, `None` when a sample is NaN or infinite.
fn power_of_two_of_the_largest<T: Scalar>(samples: &[T]) -> Option<i32> {
    let zero = Real::<T>::zero();
    let mut largest = zero;
    for x in samples {
        // A maximum would pass over a NaN.
        if !x.is_finite() {
            return None;
        }
        largest = Float::max(
            largest,
            Float::max(Float::abs(x.real()), Float::abs(x.imag())),
        );
    }
    Some(if largest == zero {
        0
    } else {
        Field::ilogb(largest)
    })
}

/// Whether the right vectors of a finished bidiagonalization of `hankel`
/// may not span the row space of the matrix, although the bidiagonalization
/// took all the steps the matrix allows: as many as it has rows or columns.
///
/// With as many steps as columns the right vectors span every vector, the
/// row space and a part outside it, and are of no use to the Prony roots.
/// With as many steps as rows, and more columns, they span the row space
/// when the step that would follow has a coefficient $\\beta$ within the
/// accuracy of a restart ([`restart_accuracy`]), by the stopping test of
/// the bidiagonalization. `work` holds one entry per column.
///
/// A stop on a breakdown is not asked for: the number of steps decides, and
/// a bidiagonalization that stopped has taken fewer than the matrix has rows
/// and columns unless the breakdown is that of its last left vector.
fn lanczos_spans_too_little<T: Scalar>(
    lanczos: &mut PartialLanczosBidiagonalization<T>,
    hankel: &HankelOperator<T>,
    eps: Real<T>,
    work: &mut [T],
    stack: &mut MemStack,
) -> bool {
    let (rows, cols) = (hankel.nrows(), hankel.ncols());
    if lanczos.rank() < rows.min(cols) {
        return false;
    }
    if rows >= cols {
        return true;
    }
    let next_beta = lanczos.next_beta(hankel, work, stack);
    let tolerance = restart_accuracy::<T>(eps);
    let tol2 = tolerance * tolerance;
    let norm2 = lanczos
        .alpha()
        .iter()
        .chain(lanczos.beta())
        .fold(next_beta * next_beta, |sum, &x| sum + x * x);
    // A coefficient that is not finite does not span the row space either.
    let spans_row_space = next_beta * next_beta <= tol2 * norm2;
    !spans_row_space
}

/// The accuracy of a restarted bidiagonalization and of the test whether
/// to restart: `eps`, and at least the rounding errors of the products with the
/// Hankel matrix, taken as $u^{3/4}$ for the machine epsilon $u$ (errors of
/// up to $2000 u$ were measured).
///
/// It defines the threshold of a miss as well, [`MISS_FACTOR`] times this
/// accuracy (ADR 0007): a change here moves that threshold.
fn restart_accuracy<T: Scalar>(eps: Real<T>) -> Real<T> {
    let epsilon = Real::<T>::epsilon();
    Float::max(eps, Float::sqrt(epsilon * Float::sqrt(epsilon)))
}

/// Scales the finite vector `v` to norm one; `false`, with `v` unchanged,
/// when it is zero.
fn normalize<T: Scalar>(v: &mut [T]) -> bool {
    let zero = Real::<T>::zero();
    // Scaled by the largest component first: the sum of squares of a finite
    // vector can overflow or underflow.
    let largest = v.iter().fold(zero, |largest, x| {
        Float::max(
            largest,
            Float::max(Float::abs(x.real()), Float::abs(x.imag())),
        )
    });
    if largest == zero {
        return false;
    }
    let mut norm2 = zero;
    for x in v.iter_mut() {
        *x = x.div_real(largest);
        norm2 += x.abs2();
    }
    let norm2 = crate::diag::squares("start", v, norm2);
    let scale = Real::<T>::one() / Float::sqrt(norm2);
    for x in v.iter_mut() {
        *x = x.mul_real(scale);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::allocations;

    /// A fit of one term by six Lanczos steps holds less than 50 numbers for
    /// each sample; with that many, the storage would fill the largest
    /// allocation.
    fn dimensions_below_the_bound_are_accepted<T: Scalar>() {
        let n_samples = isize::MAX as usize / (50 * size_of::<T>());
        let dimensions = Dimensions::new(n_samples, n_samples / 2, 1).unwrap();

        let allocations = allocations::count(|| {
            assert_eq!(FastEsprit::<T>::storage(&dimensions).check(), Ok(()));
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

    fn the_default_starting_vector_is_uniform_and_fixed<T: Scalar>() {
        let n = 4096;
        let vector = default_start_vector::<T>(n);

        assert_eq!(vector, default_start_vector::<T>(n));
        // A shorter vector is the head of a longer one.
        assert_eq!(default_start_vector::<T>(10), vector[..10]);
        let one = Real::<T>::one();
        let components: Vec<Real<T>> = if T::IS_REAL {
            vector.iter().map(|x| x.real()).collect()
        } else {
            vector.iter().flat_map(|x| [x.real(), x.imag()]).collect()
        };
        assert!(components.iter().all(|&x| -one <= x && x < one));
        // Mean about 0, mean square about 1/3: within five standard errors.
        let count = components.len() as f64;
        let widen = |x: Real<T>| <f64 as NumCast>::from(x).unwrap();
        let mean = components.iter().map(|&x| widen(x)).sum::<f64>() / count;
        let mean_square = components.iter().map(|&x| widen(x).powi(2)).sum::<f64>() / count;
        assert!(mean.abs() < 5.0 * (1.0 / 3.0 / count).sqrt(), "{mean}");
        assert!(
            (mean_square - 1.0 / 3.0).abs() < 5.0 * (4.0 / 45.0 / count).sqrt(),
            "{mean_square}"
        );
        if !T::IS_REAL {
            // The real and the imaginary parts are drawn apart.
            assert!(vector.iter().all(|x| x.real() != x.imag()));
        }
    }

    #[test]
    fn the_default_starting_vector_is_uniform_and_fixed_in_all_scalars() {
        the_default_starting_vector_is_uniform_and_fixed::<f32>();
        the_default_starting_vector_is_uniform_and_fixed::<Complex<f32>>();
        the_default_starting_vector_is_uniform_and_fixed::<f64>();
        the_default_starting_vector_is_uniform_and_fixed::<Complex<f64>>();
    }

    /// The generator is SplitMix64: the first outputs for the seed 0 are
    /// those of `splitmix64.c` by Vigna, the published source of the
    /// generator.
    #[test]
    fn the_generator_is_splitmix64() {
        let mut generator = SplitMix64(0);

        assert_eq!(generator.next(), 0xe220_a839_7b1d_cdaf);
        assert_eq!(generator.next(), 0x6e78_9e6a_a1b9_65f4);
        assert_eq!(generator.next(), 0x06c4_5d18_8009_454f);
    }
}
