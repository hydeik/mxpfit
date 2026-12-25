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
    self, ComplexOf, Dimensions, Grid, PronyRoots, check_finite, check_parameters, to_complex,
};
use crate::scalar::{Field, Real, Scalar};
use crate::scratch::{Scratch, refill};
use crate::weights_solve::{WeightsPath, WeightsWorkspace};

/// The Lanczos bidiagonalization runs for at most this many steps more than
/// the maximum number of terms (ADR 0003).
const EXTRA_LANCZOS_STEPS: usize = 5;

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
    /// How the weights were obtained.
    pub weights_solve: WeightsSolve,
}

/// The fast ESPRIT method for a fixed number of samples.
///
/// The solver fits samples $f_k = f(x_0 + k \\, \delta)$, $k = 0, \dots, N - 1$,
/// by an exponential sum
///
/// $$ f(x) \approx \sum_{j=1}^{M} w_j \\, e^{-a_j x} $$
///
/// with at most `max_terms` terms. The Prony roots $z_j = e^{-a_j \delta}$
/// are the eigenvalues of a matrix built from the right Lanczos vectors of
/// the $L \times (N - L + 1)$ Hankel matrix of the samples, where $L$ is
/// `window_len`; roots outside the unit disk, and negative real roots for
/// real samples, are discarded. The weights are the least-squares solution
/// of the Vandermonde system in the roots.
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
/// Real samples whose sum has a negative real Prony root are not fitted,
/// as $f_k = c \\, (-1)^k$ with the root $-1$: a negative real root of real
/// samples is discarded, and the fit is returned as an `Ok` that misses the
/// samples. [`Esprit`](crate::Esprit) fits them, by two terms with
/// conjugate exponents, and so does the fast method with the same samples
/// in a complex scalar. The C++ version behaves alike.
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
    /// `window_len` rows and at most `max_terms` terms in a fit.
    ///
    /// `window_len = n_samples / 2` is the usual choice. The cost of a fit
    /// grows with `max_terms`: the Lanczos bidiagonalization takes up to
    /// `max_terms + 5` steps.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidDimensions`] unless
    /// `1 <= max_terms <= min(window_len, n_samples - window_len + 1)`, and
    /// when the storage of a solver of these dimensions cannot be reserved.
    /// A reservation that succeeds does not promise that the memory exists
    /// (the operating system may hand out address space before memory).
    pub fn new(n_samples: usize, window_len: usize, max_terms: usize) -> Result<Self, Error> {
        let dimensions = Dimensions::new(n_samples, window_len, max_terms)?;
        let Dimensions { rows, cols, .. } = dimensions;
        let zero = T::from_real(Real::<T>::zero());
        let nsteps = rows
            .min(cols)
            .min(max_terms.saturating_add(EXTRA_LANCZOS_STEPS));
        // The buffers of the FFTs, of a length below `2 (n_samples + 1)`,
        // and the Lanczos vectors.
        let fft_bound = n_samples.checked_add(1).and_then(|n| n.checked_mul(2));
        dimensions.check_storage::<Complex<Real<T>>>(fft_bound)?;
        dimensions.check_storage::<T>(rows.checked_mul(nsteps))?;
        dimensions.check_storage::<T>(cols.checked_mul(nsteps))?;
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
    /// sum, as it is for samples that are all zero. The sum has fewer terms
    /// than the Lanczos rank when Prony roots are discarded.
    ///
    /// The samples may have any size: they are scaled by a power of two
    /// before the fit, and the weights are scaled back (see
    /// [`FastEsprit`]). What [`last_fit`](Self::last_fit) reports is the
    /// fit of the scaled samples.
    ///
    /// The exponents and weights of the sum are complex also for real
    /// samples; the terms then come in conjugate pairs or are real.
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
    ///   the scalar as it is scaled back to the size of the samples.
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
        self.prony_roots.compute(basis, &mut self.scratch)?;
        // PROTOTYPE (issue #63): the candidates for the negative real roots.
        let proto_rule = crate::proto_negative_roots::rule();
        let proto = T::IS_REAL
            && (proto_rule != crate::proto_negative_roots::Rule::Baseline
                || crate::proto_negative_roots::logging())
            && {
                let bound = Real::<T>::one() + Float::sqrt(eps);
                self.prony_roots
                    .roots()
                    .iter()
                    .any(|&z| z.abs() <= bound && is_negative_real::<T>(z))
            };
        if proto {
            self.complex_samples.clear();
            self.complex_samples
                .extend(samples.iter().map(|&x| to_complex(x)));
            let (roots, weights, path, split) = proto_fit::<T>(
                proto_rule,
                self.prony_roots.roots(),
                &self.complex_samples,
                eps,
                &mut self.weights,
                self.dimensions,
                lanczos_rank,
            )?;
            let sum = prony::exponential_sum::<T>(&roots, &weights, power, grid, split)?;
            self.last_fit = Some(FitInfo {
                lanczos_rank,
                capped,
                weights_solve: match path {
                    WeightsPath::ConjugateGradient { iterations } => {
                        WeightsSolve::Iterative { iterations }
                    }
                    WeightsPath::Dense { rank } => WeightsSolve::Dense { rank },
                },
            });
            return Ok(sum);
        }
        self.prony_roots.retain_unit_disk(Float::sqrt(eps));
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
            (5 * roots.len()).max(100),
        )?;

        // The weights are scaled back to the samples as they were given.
        let sum = prony::exponential_sum::<T>(roots, self.weights.weights(), power, grid, false)?;
        self.last_fit = Some(FitInfo {
            lanczos_rank,
            capped,
            weights_solve: match path {
                WeightsPath::ConjugateGradient { iterations } => {
                    WeightsSolve::Iterative { iterations }
                }
                WeightsPath::Dense { rank } => WeightsSolve::Dense { rank },
            },
        });
        Ok(sum)
    }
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
        svd::svd(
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
        )
        .map_err(|_| Error::NoConvergence {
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
/// [`Error::InvalidDimensions`] for fewer than two samples, and the errors
/// of [`FastEsprit::fit`].
pub fn fast_esprit<T: Scalar>(
    samples: &[T],
    grid: Grid<Real<T>>,
    eps: Real<T>,
) -> Result<ExponentialSum<Complex<Real<T>>>, Error> {
    let window_len = samples.len() / 2;
    FastEsprit::new(samples.len(), window_len, window_len)?.fit(samples, grid, eps)
}

fn is_negative_real<T: Scalar>(z: ComplexOf<T>) -> bool {
    Float::abs(z.imag()) < <Real<T> as Float>::epsilon() && z.real() < Real::<T>::zero()
}

fn proto_f64<R: Float>(x: R) -> f64 {
    <f64 as NumCast>::from(x).unwrap()
}

/// `max_k |f_k - sum_j w_j z_j^k|`.
fn proto_residual<T: Scalar>(
    roots: &[ComplexOf<T>],
    weights: &[ComplexOf<T>],
    samples: &[ComplexOf<T>],
) -> f64 {
    let mut powers: Vec<ComplexOf<T>> = weights.to_vec();
    let mut worst = Real::<T>::zero();
    for &f in samples {
        let mut value = <ComplexOf<T> as Field>::from_real(Real::<T>::zero());
        for (p, &z) in powers.iter_mut().zip(roots) {
            value += *p;
            *p = *p * z;
        }
        worst = Float::max(worst, (f - value).abs());
    }
    proto_f64(worst)
}

/// PROTOTYPE (issue #63). The roots, weights, path of the weights solve of
/// the rule, and whether negative real roots are to be split; logs what
/// every rule does.
#[allow(clippy::type_complexity)]
fn proto_fit<T: Scalar>(
    rule: crate::proto_negative_roots::Rule,
    all_roots: &[ComplexOf<T>],
    samples: &[ComplexOf<T>],
    eps: Real<T>,
    workspace: &mut WeightsWorkspace<ComplexOf<T>>,
    dimensions: Dimensions,
    lanczos_rank: usize,
) -> Result<(Vec<ComplexOf<T>>, Vec<ComplexOf<T>>, WeightsPath, bool), Error> {
    use crate::proto_negative_roots::{self as proto, Rule};
    let bound = Real::<T>::one() + Float::sqrt(eps);
    let disk: Vec<ComplexOf<T>> = all_roots
        .iter()
        .copied()
        .filter(|z| z.abs() <= bound)
        .collect();
    let negative: Vec<bool> = disk.iter().map(|&z| is_negative_real::<T>(z)).collect();
    let mut solve = |roots: &[ComplexOf<T>]| -> Result<(Vec<ComplexOf<T>>, WeightsPath), Error> {
        let path = workspace.solve(roots, samples, eps, (5 * roots.len()).max(100))?;
        Ok((workspace.weights().to_vec(), path))
    };
    let select = |keep: &dyn Fn(usize) -> bool, values: &[ComplexOf<T>]| -> Vec<ComplexOf<T>> {
        values
            .iter()
            .enumerate()
            .filter(|&(i, _)| keep(i))
            .map(|(_, &v)| v)
            .collect()
    };
    let eps64 = proto_f64(eps);

    // Without the log only what the rule needs is computed, so that the
    // benchmarks show its cost.
    if !proto::logging() {
        let tol64 = proto_f64(restart_accuracy::<T>(eps));
        let negative_kept = |weights: &[ComplexOf<T>], threshold: f64| -> Vec<bool> {
            (0..disk.len())
                .map(|i| !negative[i] || proto_f64(weights[i].abs()) >= threshold)
                .collect()
        };
        match rule {
            Rule::Baseline => unreachable!(),
            Rule::Weight | Rule::WeightResolve => {
                let (full_weights, full_path) = solve(&disk)?;
                let threshold =
                    proto::weight_factor() * if proto::weight_floor() { tol64 } else { eps64 };
                let kept = negative_kept(&full_weights, threshold);
                let split = (0..disk.len()).any(|i| negative[i] && kept[i]);
                let roots = select(&|i| kept[i], &disk);
                if rule == Rule::Weight || kept.iter().all(|&k| k) {
                    return Ok((roots, select(&|i| kept[i], &full_weights), full_path, split));
                }
                let (weights, path) = solve(&roots)?;
                return Ok((roots, weights, path, split));
            }
            Rule::Miss => {
                let base_roots = select(&|i| !negative[i], &disk);
                let (base_weights, base_path) = solve(&base_roots)?;
                let base_residual = proto_residual::<T>(&base_roots, &base_weights, samples);
                let tolerance = proto::miss_factor() * tol64;
                if base_residual <= tolerance {
                    return Ok((base_roots, base_weights, base_path, false));
                }
                let (full_weights, full_path) = solve(&disk)?;
                let kept = negative_kept(&full_weights, tolerance);
                if !(0..disk.len()).any(|i| negative[i] && kept[i]) {
                    return Ok((base_roots, base_weights, base_path, false));
                }
                let roots = select(&|i| kept[i], &disk);
                let (weights, path) = if kept.iter().all(|&k| k) {
                    (full_weights, full_path)
                } else {
                    solve(&roots)?
                };
                if proto_residual::<T>(&roots, &weights, samples) < base_residual {
                    return Ok((roots, weights, path, true));
                }
                return Ok((base_roots, base_weights, base_path, false));
            }
        }
    }

    // Baseline.
    let base_roots = select(&|i| !negative[i], &disk);
    let (base_weights, base_path) = solve(&base_roots)?;
    let base_residual = proto_residual::<T>(&base_roots, &base_weights, samples);

    // Weight: solve with every root of the disk.
    let (full_weights, full_path) = solve(&disk)?;
    let tol64 = proto_f64(restart_accuracy::<T>(eps));
    let threshold = proto::weight_factor() * if proto::weight_floor() { tol64 } else { eps64 };
    let kept: Vec<bool> = (0..disk.len())
        .map(|i| !negative[i] || proto_f64(full_weights[i].abs()) >= threshold)
        .collect();
    let n_kept_negative = (0..disk.len()).filter(|&i| negative[i] && kept[i]).count();
    let weight_roots = select(&|i| kept[i], &disk);
    let weight_weights = select(&|i| kept[i], &full_weights);
    let weight_residual = proto_residual::<T>(&weight_roots, &weight_weights, samples);

    // Weight, solved again.
    let all_kept = kept.iter().all(|&k| k);
    let (resolve_weights, resolve_path) = if all_kept {
        (weight_weights.clone(), full_path)
    } else if n_kept_negative == 0 {
        (base_weights.clone(), base_path)
    } else {
        solve(&weight_roots)?
    };
    let resolve_residual = proto_residual::<T>(&weight_roots, &resolve_weights, samples);

    // Miss: the fit as today is off by more than the tolerance; the
    // negative real roots whose weight exceeds the same tolerance are put
    // back and the weights solved again.
    let miss_tolerance = proto::miss_factor() * tol64;
    let missed = base_residual > miss_tolerance;
    let miss_kept: Vec<bool> = (0..disk.len())
        .map(|i| !negative[i] || proto_f64(full_weights[i].abs()) >= miss_tolerance)
        .collect();
    let n_miss_negative = (0..disk.len())
        .filter(|&i| negative[i] && miss_kept[i])
        .count();
    let miss_roots = select(&|i| miss_kept[i], &disk);
    let (miss_weights, miss_path) = if !missed || n_miss_negative == 0 {
        (base_weights.clone(), base_path)
    } else if miss_kept.iter().all(|&k| k) {
        (full_weights.clone(), full_path)
    } else {
        solve(&miss_roots)?
    };
    let miss_residual = if missed && n_miss_negative > 0 {
        proto_residual::<T>(&miss_roots, &miss_weights, samples)
    } else {
        base_residual
    };
    let miss_takes_resolve = missed && n_miss_negative > 0 && miss_residual < base_residual;
    let miss_terms = if miss_takes_resolve {
        miss_roots.len() + n_miss_negative
    } else {
        base_roots.len()
    };

    if proto::logging() {
        let path = |p: WeightsPath| match p {
            WeightsPath::ConjugateGradient { iterations } => format!("\"cg{iterations}\""),
            WeightsPath::Dense { rank } => format!("\"dense{rank}\""),
        };
        let list = |values: Vec<f64>| {
            let items: Vec<String> = values.iter().map(|v| format!("{v:e}")).collect();
            format!("[{}]", items.join(","))
        };
        // How far the fitted values of the roots that are not negative
        // real move when the negative ones take part in the solve.
        let weight_only_positive = select(&|i| !negative[i], &full_weights);
        let mut moved = 0.0f64;
        {
            let mut p0 = base_weights.clone();
            let mut p1 = weight_only_positive.clone();
            for _ in 0..samples.len() {
                let mut d = <ComplexOf<T> as Field>::from_real(Real::<T>::zero());
                for j in 0..base_roots.len() {
                    d += p1[j] - p0[j];
                    p0[j] = p0[j] * base_roots[j];
                    p1[j] = p1[j] * base_roots[j];
                }
                moved = moved.max(proto_f64(d.abs()));
            }
        }
        let weight_change = base_weights
            .iter()
            .zip(&weight_only_positive)
            .map(|(&a, &b)| proto_f64((b - a).abs()) / proto_f64(a.abs()).max(f64::MIN_POSITIVE))
            .fold(0.0, f64::max);
        proto::log(&format!(
            "\"scalar\":\"{}\",\"n\":{},\"rows\":{},\"max_terms\":{},\"eps\":{:e},\"rank\":{},\
             \"neg_roots\":{},\"neg_weights\":{},\"neg_kept\":{},\
             \"base\":{{\"terms\":{},\"res\":{:e},\"path\":{}}},\
             \"weight\":{{\"terms\":{},\"res\":{:e},\"path\":{}}},\
             \"resolve\":{{\"terms\":{},\"res\":{:e},\"path\":{}}},\
             \"missed\":{},\"miss_takes_resolve\":{},\"miss\":{{\"terms\":{},\"res\":{:e},\"path\":{}}},\
             \"values_moved\":{:e},\"weights_moved_rel\":{:e}",
            std::any::type_name::<T>(),
            dimensions.n_samples,
            dimensions.rows,
            dimensions.max_terms,
            eps64,
            lanczos_rank,
            list((0..disk.len()).filter(|&i| negative[i]).map(|i| proto_f64(disk[i].real())).collect()),
            list((0..disk.len()).filter(|&i| negative[i]).map(|i| proto_f64(full_weights[i].abs())).collect()),
            n_kept_negative,
            base_roots.len(),
            base_residual,
            path(base_path),
            weight_roots.len() + n_kept_negative,
            weight_residual,
            path(full_path),
            weight_roots.len() + n_kept_negative,
            resolve_residual,
            path(resolve_path),
            missed,
            miss_takes_resolve,
            miss_terms,
            miss_residual,
            path(if miss_takes_resolve { miss_path } else { base_path }),
            moved,
            weight_change,
        ));
    }

    let split = n_kept_negative > 0;
    Ok(match rule {
        Rule::Baseline => (base_roots, base_weights, base_path, false),
        Rule::Weight => (weight_roots, weight_weights, full_path, split),
        Rule::WeightResolve => (weight_roots, resolve_weights, resolve_path, split),
        Rule::Miss => {
            if miss_takes_resolve {
                (miss_roots, miss_weights, miss_path, true)
            } else {
                (base_roots, base_weights, base_path, false)
            }
        }
    })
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
    let scale = Real::<T>::one() / Float::sqrt(norm2);
    for x in v.iter_mut() {
        *x = x.mul_real(scale);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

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
