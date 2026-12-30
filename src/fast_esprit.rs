//! The fast ESPRIT method: a fit of samples on a uniform grid by an
//! exponential sum, through the partial Lanczos bidiagonalization of their
//! Hankel matrix.
//!
//! Port of `fast_esprit.hpp`, together with the
//! [signal subspace](crate::signal_subspace) and the
//! [root fit](crate::root_fit), which hold the steps before and after the
//! Prony roots.

use std::fmt;

use num_complex::Complex;
use num_traits::One;

use crate::error::Error;
use crate::exponential_sum::ExponentialSum;
use crate::prony::{Dimensions, Grid, PronyRoots, check_finite, check_parameters};
use crate::root_fit::{RootFit, RootPolicy};
use crate::scalar::{Real, Scalar};
use crate::signal_subspace::SignalSubspace;
use crate::storage::Storage;
use crate::weights_solve::WeightsPath;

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
    /// The iteration did not converge within 5 iterations, or its norms
    /// overflowed for a term that grows over the samples, and the weights
    /// come from the dense solve: a column-pivoted QR factorization and a
    /// truncated singular value decomposition.
    Dense {
        /// The number of singular values retained.
        rank: usize,
    },
}

/// What the last fit of a [`FastEsprit`] did; see [`FastEsprit::last_fit`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct FastEspritFitInfo {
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
    /// The residual of the sum returned: the largest modulus of the
    /// difference between the samples and the sum on the grid, relative to
    /// the largest modulus of a sample,
    ///
    /// $$ \max_k \Bigl| f_k - \sum_j w_j \\, e^{-a_j (x_0 + k \delta)} \Bigr|
    ///    \Big/ \max_k |f_k| . $$
    ///
    /// - It is 0 for samples that are all zero.
    /// - It is 1 for the empty sum of samples that are not, as with
    ///   `eps >= 1`.
    /// - It is `f64::INFINITY` when it is not finite: the exponents and
    ///   weights of the sum are finite, and its values overflow on the grid.
    ///
    /// The solver does not act on it: a fit that misses the samples is an
    /// `Ok`, and what residual is acceptable depends on the noise in the
    /// samples, which only the caller knows.
    ///
    /// The residual is computed in the scalar of the fit, from the Prony
    /// roots, and carries rounding errors itself. In single precision it
    /// mostly agrees with the true one within a few percent, but was seen up
    /// to 2.8 times too small for long signals. It tells a miss from a fit;
    /// it is not a bound on the error.
    pub residual: f64,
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
/// `window_len`. The weights are the least-squares solution of the Vandermonde
/// system in the roots.
///
/// A root outside the unit circle belongs to a term that grows over the
/// samples, by the factor $|z|^{N-1}$. It is kept like any other, unless that
/// growth exceeds `1 / MIN_POSITIVE` of the scalar, `8.5e37` in single and
/// `4.5e307` in double precision; such a root is dropped without an error.
///
/// Every root gives one term, with one exception. A negative real root of
/// real samples has no conjugate partner, and most such roots do not belong
/// to the samples. The solver discards them, and puts them back when the
/// fit without them misses the samples (see the limits below); each is then
/// split into two terms with conjugate exponents and half the weight, so
/// that the sum is real on the grid. A split root adds one term: a sum has
/// at most `max_terms` terms plus [`FastEspritFitInfo::split_roots`], and
/// never more than `2 max_terms`.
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
/// does not report the roots that stay discarded, but
/// [`FastEspritFitInfo::residual`] shows what the sum misses. The C++ version
/// never puts a root back.
///
/// The two terms of a split root oscillate between the points of the grid.
/// They fit the samples on the grid and say nothing about the function
/// between its points; [`FastEspritFitInfo::split_roots`] tells whether a sum
/// has such terms.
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
/// that of the C++ version up to rounding.
///
/// After a breakdown [`FastEspritFitInfo::lanczos_rank`] counts the steps
/// taken, the last of which may have a left Lanczos vector that is zero: a
/// fit of one term has the Lanczos rank 2, as it has without a breakdown, or
/// 1 after a restart (see below).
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
/// The accuracy of a fit holds on the grid. A term that grows over the
/// samples goes on growing beyond them, whether it belongs to the samples or
/// to their noise, so that extrapolation with such a term is worse than
/// without.
///
/// Samples whose own growth exceeds the bound on that of a root (see above)
/// lose the term that grows: the fit is an `Ok` that misses them, with a
/// [`FastEspritFitInfo::residual`] that shows it.
///
/// # Accuracy in single precision
///
/// The error of a fit in `f32` or `Complex<f32>` grows with the number of
/// samples $N$, by the rounding errors of the Lanczos vectors and of the
/// Prony roots, and can exceed `eps` by far. There is no size up to which
/// such a fit is guaranteed to be accurate: look at
/// [`FastEspritFitInfo::residual`]. Fit in double precision for $N$ above
/// about $2^{14}$ or `eps` below `1e-4`.
///
/// Errors measured on arm64, relative to the largest sample, with
/// `window_len = N / 2`; for the modes with noise the median of several
/// draws of the noise:
///
/// | samples | scalar | $N = 2^{14}$ | $N = 2^{16}$ | $N = 2^{18}$ |
/// |---|---|---|---|---|
/// | $x^2 e^{-x^2/2}$ on $[0, 20)$, `eps = 1e-5` | `f32` | `1.4e-4` | `1.7e-4` | `1.1e-3` |
/// | | `f64` | `2.7e-5` | `3.0e-5` | `3.6e-5` |
/// | undamped modes with noise of `4.7e-3`, `eps = 1e-5` | `f32` | `5.5e-3` | `1.3e-2` | `2.6e-2` |
/// | | `f64` | `4.8e-3` | `4.8e-3` | `4.7e-3` |
/// | $\sin(x) / x$ with spacing $1/16$, `eps = 1e-4` | `f32` | `8.6e-5` | `2.0e-5` | `2.5e-5` |
/// | | `f64` | `8.5e-5` | `1.8e-5` | `2.5e-5` |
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
    signal_subspace: SignalSubspace<T>,
    prony_roots: PronyRoots<T>,
    root_fit: RootFit<T>,
    last_fit: Option<FastEspritFitInfo>,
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
    /// ([`FastEspritFitInfo::split_roots`]): at most `2 max_terms`.
    ///
    /// `window_len = n_samples / 2` is the usual choice. The cost of a fit
    /// grows with `max_terms`: the Lanczos bidiagonalization takes up to
    /// `max_terms + 5` steps.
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
        Self::storage(&dimensions).check()?;
        Ok(Self {
            dimensions,
            signal_subspace: SignalSubspace::new(&dimensions),
            prony_roots: PronyRoots::new(),
            root_fit: RootFit::new(),
            last_fit: None,
        })
    }

    /// The large buffers of a solver of these dimensions, in a fit of
    /// `max_terms` terms whose Lanczos subspace is truncated and whose
    /// weights come from the dense solve.
    fn storage(dimensions: &Dimensions) -> Storage {
        let Dimensions {
            n_samples,
            max_terms,
            ..
        } = *dimensions;
        RootFit::<T>::storage(n_samples, max_terms)
            .and(PronyRoots::<T>::storage(max_terms))
            .and(SignalSubspace::<T>::storage(dimensions))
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
    /// - [`Error::InvalidParameter`] with
    ///   [`Parameter::StartVector`](crate::Parameter::StartVector) when
    ///   every entry is zero.
    ///
    /// The starting vector of the solver is unchanged after an error.
    pub fn set_start_vector(&mut self, start_vector: &[T]) -> Result<(), Error> {
        self.signal_subspace.set_start_vector(start_vector)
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
    /// ([`FastEspritFitInfo::split_roots`]) adds one.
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
    ///   roots, or a singular value decomposition, does not converge. At the
    ///   stage [`Stage::Weights`](crate::Stage::Weights) this is not
    ///   expected for finite samples, and not guaranteed against, the
    ///   decomposition being iterative;
    /// - [`Error::NumericalBreakdown`] when an exponent or a weight is not
    ///   finite, or a matrix they are computed from or the result of its
    ///   decomposition, so that there is no sum to return.
    ///
    /// A fit of finite samples is never an error because it is poor: a sum
    /// that misses the samples is an `Ok`, and
    /// [`FastEspritFitInfo::residual`] tells.
    ///
    /// The known causes of [`Error::NumericalBreakdown`], and what to do:
    ///
    /// - At the stage [`Stage::PronyRoots`](crate::Stage::PronyRoots), the
    ///   Hankel matrix has too few columns, as with `window_len = n_samples`,
    ///   or the samples are concentrated in the last one, as `[0, 0, 1]`. Use
    ///   a shorter window, which gives more columns, and look at the end of
    ///   the samples.
    /// - At the stage [`Stage::Weights`](crate::Stage::Weights), a weight
    ///   leaves the range of the scalar as it is scaled back to the size of
    ///   the samples or shifted by `grid.x0`: the samples are close to the
    ///   largest number of the scalar, or `grid.x0` is large. Use smaller
    ///   samples, an origin of $x$ close to the grid, so that `grid.x0` is
    ///   small, or `f64`. So it is for a fit with negative real roots put
    ///   back: the fit without them, which misses the samples, is not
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
    /// weights. The samples are read once all the same, for their size, by
    /// which the fit scales them; also with `eps >= 1`, where the fit is the
    /// empty sum and no Prony roots are computed.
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
    pub fn last_fit(&self) -> Option<&FastEspritFitInfo> {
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
        let scaled_samples = self.root_fit.scale(samples)?;

        let (lanczos_rank, capped, roots) = if eps >= Real::<T>::one() {
            // The zero function is within `eps` of the samples, relative to
            // their size.
            (0, false, &[][..])
        } else {
            let subspace = self.signal_subspace.compute(scaled_samples, eps)?;
            // The basis is empty, and there are no roots, when the samples are
            // all zero, or when a starting vector of the caller hides them
            // (see `set_start_vector`).
            let roots = self.prony_roots.compute(subspace.basis)?;
            (subspace.lanczos_rank, subspace.capped, roots)
        };
        debug_assert!(roots.len() <= self.dimensions.max_terms);

        let fitted = self
            .root_fit
            .fit(roots, grid, RootPolicy::RefitAfterMiss { eps })?;
        self.last_fit = Some(FastEspritFitInfo {
            lanczos_rank,
            capped,
            weights_solve: match fitted.weights_path {
                WeightsPath::ConjugateGradient { iterations } => {
                    WeightsSolve::Iterative { iterations }
                }
                WeightsPath::Dense { rank } => WeightsSolve::Dense { rank },
            },
            split_roots: fitted.split_roots,
            residual: fitted.residual,
        });
        Ok(fitted.sum)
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
/// The function does not report how well the sum fits the samples, and a sum
/// that misses them is an `Ok`. For the residual use [`FastEsprit`], whose
/// [`last_fit`](FastEsprit::last_fit) has it
/// ([`FastEspritFitInfo::residual`]).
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::allocations;
    use crate::test_support::{Random, TestScalar, in_all_scalars, noise};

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

    /// The estimate against the bytes held after a fit of noise, whose Lanczos
    /// subspace is truncated and whose weights come from the dense solve: not
    /// below them but for buffers of a lower order, and not far above.
    fn the_storage_is_close_to_what_is_held<T: TestScalar>() {
        for (n_samples, max_terms) in [(1000, 100), (1000, 300), (1000, 500), (4096, 100)] {
            let window_len = n_samples / 2;
            let samples: Vec<T> = noise(&mut Random(1624), n_samples);
            let grid = Grid {
                x0: T::real_from_f64(0.0),
                delta: T::real_from_f64(1.0),
            };
            let run = || {
                let mut solver = FastEsprit::<T>::new(n_samples, window_len, max_terms).unwrap();
                let eps = T::real_from_f64(1e-6);
                solver.fit(&samples, grid, eps).unwrap();
                let last_fit = solver.last_fit().unwrap();
                assert!(matches!(last_fit.weights_solve, WeightsSolve::Dense { .. }));
                solver
            };
            // The library of the matrix products keeps a buffer of the size of
            // the cache for each thread, from the first large product on.
            drop(run());
            let held = allocations::held_bytes(run);

            let dimensions = Dimensions::new(n_samples, window_len, max_terms).unwrap();
            let counted = FastEsprit::<T>::storage(&dimensions).bytes().unwrap();
            let ratio = counted as f64 / held as f64;
            eprintln!("{}, {n_samples}, {max_terms}: {ratio:.3}", T::TAG);
            assert!(
                (0.95..1.6).contains(&ratio),
                "{}, {n_samples}, {max_terms}: {ratio}",
                T::TAG
            );
        }
    }

    #[test]
    fn the_storage_is_close_to_what_is_held_in_all_scalars() {
        in_all_scalars!(the_storage_is_close_to_what_is_held);
    }
}
