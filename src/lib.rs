//! Approximation of functions by sums of exponentials.
//!
//! An exponential sum is a function of the form
//!
//! $$ f(x) = \sum_{j=1}^{M} w_j \\, e^{-a_j x}, \qquad x \ge 0, $$
//!
//! with exponents $a_j$ and weights $w_j$, real or complex. The crate does
//! two things with them:
//!
//! - it **fits** samples of a function on a uniform grid by an exponential
//!   sum, with the fast ESPRIT method ([`FastEsprit`], [`fast_esprit`]);
//! - it **truncates** an exponential sum to one with fewer terms, with the
//!   balanced truncation method ([`BalancedTruncation`],
//!   [`balanced_truncation`]).
//!
//! The sum itself is [`ExponentialSum`], with the borrowed view
//! [`ExponentialSumRef`] through which it is evaluated and passed to a
//! truncation. The algorithms are those of the C++ library `mxpfit`
//! (H. Ikeno, Comput. Phys. Commun. **230** (2018) 135-144), of which this
//! crate is the rewrite in Rust.
//!
//! # Fitting samples
//!
//! Given the samples $f_k = f(x_0 + k \\, \delta)$, $k = 0, \dots, N - 1$, a
//! fit looks for exponents and weights with
//!
//! $$ \Bigl| f_k - \sum_{j=1}^{M} w_j \\, e^{-a_j (x_0 + k \delta)} \Bigr|
//!    \lesssim \varepsilon \qquad (k = 0, \dots, N - 1) $$
//!
//! and as few terms $M$ as the accuracy $\varepsilon$ allows. The samples
//! fill the $L \times (N - L + 1)$ Hankel matrix $H_{ik} = f_{i + k}$. If
//! they are an exponential sum of $M$ terms exactly, $H$ has rank $M$ and
//! its row space is spanned by the powers of the *Prony roots*
//! $z_j = e^{-a_j \delta}$; the method reads the roots off a basis of that
//! space and then obtains the weights from the least-squares problem
//!
//! $$ \min_w \sum_{k=0}^{N-1} \Bigl| f_k - \sum_{j=1}^{M} w_j \\, z_j^k \Bigr|^2 . $$
//!
//! The fast ESPRIT method of Potts and Tasche takes the basis from a partial
//! Lanczos bidiagonalization of $H$, whose products with a vector cost one
//! FFT each: a fit costs $O(M N \log N)$ operations instead of the $O(N^3)$
//! of the singular value decomposition of $H$. The plain method with that
//! decomposition is [`Esprit`]; it is the reference the fast one is tested
//! against.
//!
//! [`Espira`] is a solver of another kind, with the methods ESPIRA-I and
//! ESPIRA-II ([`EspiraVariant`]): it approximates the DFT of the samples by a
//! rational function and takes the Prony roots from it. [`FastEsprit`] stays
//! the recommended solver. Where ESPIRA is wanted, use the variants
//! [`FastI`](EspiraVariant::FastI) and [`FastII`](EspiraVariant::FastII);
//! [`I`](EspiraVariant::I) and [`II`](EspiraVariant::II) are the plain methods,
//! which are slower and there as a reference.
//! The $\varepsilon$ of [`Espira`] bounds the error of the rational
//! approximation and not that of the fit. Its documentation compares it with
//! [`FastEsprit`] by measurements.
//!
//! ```
//! use mxpfit::{FastEsprit, Grid};
//!
//! // 256 samples of the Bessel-like function sin(x) / x on [0, 16).
//! let grid = Grid { x0: 0.0, delta: 1.0 / 16.0 };
//! let f = |x: f64| if x == 0.0 { 1.0 } else { x.sin() / x };
//! let samples: Vec<f64> = (0..256).map(|k| f(grid.delta * k as f64)).collect();
//!
//! // A solver for 256 samples, a Hankel matrix of 128 rows, at most 30 terms.
//! let mut solver = FastEsprit::new(256, 128, 30)?;
//! let sum = solver.fit(&samples, grid, 1e-10)?;
//!
//! // The exponents and weights are complex also for real samples.
//! assert!(sum.as_ref().len() < 30);
//! for k in 0..256 {
//!     let x = grid.delta * k as f64;
//!     assert!((sum.as_ref().eval(x).re - samples[k]).abs() < 1e-8);
//! }
//! # Ok::<(), mxpfit::Error>(())
//! ```
//!
//! # Truncating a sum
//!
//! A sum with exponents in the right half-plane, such as a fit with more
//! terms than its accuracy needs or a quadrature of an integral
//! representation, is reduced by [`BalancedTruncation`]. The Laplace
//! transform of the sum is the sum of poles $\sum_j w_j / (s + a_j)$; the
//! method computes the con-eigenvalues $\sigma_1 \ge \sigma_2 \ge \dots$ of
//! its Gramian
//!
//! $$ C_{ij} = \frac{\sqrt{w_i} \\, \overline{\sqrt{w_j}}}{a_i + \overline{a_j}} $$
//!
//! to high relative accuracy, with the algorithm of Haut and Beylkin, and
//! keeps the smallest number of terms $k$ with
//! $2 \sum_{i > k} \sigma_i \le \varepsilon \\, \sigma_1$.
//!
//! ```
//! use mxpfit::{ExponentialSum, balanced_truncation};
//!
//! // 1 / (1 + x) = \int_0^\infty e^{-t} e^{-x t} dt by the trapezoidal rule in
//! // log(t): 400 terms, whose exponents are the points t of the rule.
//! let h = 0.05;
//! let exponents: Vec<f64> = (0..400).map(|i| (h * (i as f64 - 320.0)).exp()).collect();
//! let weights: Vec<f64> = exponents.iter().map(|t| h * t * (-t).exp()).collect();
//! let sum = ExponentialSum::new(exponents, weights)?;
//!
//! let truncated = balanced_truncation(sum.as_ref(), 1e-8)?;
//!
//! assert!(truncated.as_ref().len() <= 50);
//! for x in [0.0, 0.5, 3.0, 100.0] {
//!     let difference = truncated.as_ref().eval(x) - sum.as_ref().eval(x);
//!     assert!(difference.abs() < 1e-7);
//! }
//! # Ok::<(), mxpfit::Error>(())
//! ```
//!
//! # Scalars
//!
//! Everything is generic over the four scalars `f32`, `f64`,
//! [`Complex<f32>`](Complex) and [`Complex<f64>`](Complex), named by the
//! sealed trait [`Scalar`]; [`Real<T>`](Real) is the real type of the scalar
//! `T`. A fit takes samples of any of them and returns a sum with complex
//! exponents and weights. A truncation returns a sum of the scalar it was
//! given.
//!
//! # Errors
//!
//! Invalid input (dimensions, lengths, values that are NaN or infinite, an
//! accuracy that is not positive) is reported as an [`Error`], never by a
//! panic, and so is a computation that does not converge or leaves the
//! finite numbers. A sum that is returned has finite exponents and weights.
//! It can miss the samples all the same: a poor fit is not an error, and
//! [`FastEspritFitInfo::residual`] tells how good a fit by [`FastEsprit`] is,
//! [`EspritFitInfo::residual`] one by [`Esprit`], and
//! [`EspiraFitInfo::residual`] one by [`Espira`].
//! The methods `fit_unchecked` and `truncate_unchecked` skip the scans of
//! the input, for a caller who knows it to be valid; they keep these
//! guarantees.
//!
//! A solver or a truncation whose storage would have more bytes than an
//! allocation can have is [`Error::StorageTooLarge`]. A lack of memory is not
//! an error of the crate, see [Memory](#memory).
//!
//! # Threads
//!
//! The crate is single-threaded: no part of a fit or of a truncation runs in
//! parallel, and the crate starts no thread. [`FastEsprit`], [`Esprit`],
//! [`Espira`], [`BalancedTruncation`] and [`ExponentialSum`] are `Send`. A
//! solver holds the work space of its fits, so `fit` and `truncate` take
//! `&mut self`: to fit on several threads, hold one solver per thread.
//!
//! # Memory
//!
//! [`FastEsprit::new`] plans the FFTs and allocates the storage of the
//! Lanczos bidiagonalization; the other buffers of a solver grow to the size
//! its fits need and are kept. A repeated fit by [`FastEsprit`] then
//! allocates nothing but the sum it returns, as long as the fit is small.
//! In a larger fit the decompositions of the linear algebra library (faer)
//! that a fit calls for the Prony roots allocate temporary buffers of their
//! own, for their products of matrices.
//! The size from which they do is that of the library and depends on the
//! platform: a Lanczos rank of about 30 as measured on arm64 with faer
//! 0.24. The dense solve for the weights, when a fit falls back to it, and
//! the singular value decomposition in a fit by [`Esprit`] allocate as
//! well. An [`Espira`] plans its FFT when it is created and keeps its larger
//! buffers, but every fit allocates: the approximant of each step of the
//! selection, and small work arrays for the Prony roots.
//! A [`BalancedTruncation`] keeps only a small buffer between calls.
//!
//! The constructors of the solvers and the truncation add up the bytes of
//! their large buffers before they allocate any, and return
//! [`Error::StorageTooLarge`] when the sum exceeds `isize::MAX`, the largest
//! size of an allocation in Rust. The sum is an estimate and not the exact
//! need: it is that of the largest fit the solver can be asked for, or of a
//! truncation that discards no term, it counts buffers that are not all held
//! at the same time, and it leaves out small ones and the temporary buffers of
//! the library. A computation that would need less than the bound can
//! therefore be refused. The sum is the same on every machine with the same
//! width of `usize`. This is a bound on the address space and not on the
//! memory: a computation within the bound whose memory does not exist ends in
//! an abort of the process, as any failed allocation in Rust does.
//!
//! # Differences from the C++ version
//!
//! The crate is a port of the C++ library that keeps its algorithms and, in
//! the kernels that need high relative accuracy, its order of operations.
//! This section is the complete list of where the two differ. A
//! *correction* repairs a defect of the C++ version; a *departure* is a place
//! where the crate deliberately takes another path. Where a decision is
//! recorded in `docs/adr/` of the repository, its number is cited (ADR).
//!
//! ## Corrections
//!
//! The first three were also made in the C++ sources the crate is tested
//! against (the tree under `cpp/` at the tag `cpp-final` of the repository,
//! the last commit that holds it); the C++ library as published in 2018 has
//! the defects.
//!
//! 1. **Exponents of complex samples.** The eigenvalues of the spectral
//!    matrix of the ESPRIT methods are the complex conjugates of the Prony
//!    roots. The C++ version took them for the roots, so that a fit of
//!    complex samples returned the conjugates of the exponents and missed
//!    the samples. The crate conjugates them. Fits of real samples are not
//!    affected: their roots are real or come in conjugate pairs.
//! 2. **Truncation of the Lanczos subspace.** When the Lanczos rank exceeds
//!    the maximum number of terms $M$, the C++ version computed all the
//!    Prony roots and kept the first $M$ in the order its eigenvalue solver
//!    returned them, an accident of that solver. The crate truncates the
//!    Lanczos subspace to its $M$ dominant directions, by the singular value
//!    decomposition of the bidiagonal matrix, and computes exactly $M$ roots
//!    (ADR 0003).
//! 3. **Diagonal of the Gramian factorization.** The preconditioner of the
//!    conjugate gradient iteration for the weights is the factorization
//!    $L D L^{\ast}$ of the Gramian of the Vandermonde matrix. For a Prony
//!    root on or next to the unit circle the C++ version computed the
//!    diagonal $D$ from a quotient that is rounding noise there, and with a
//!    term that was not yet set; the iteration then failed. The crate uses
//!    the difference formula of the algorithm for
//!    $\bigl| 1 - |z|^2 \bigr| < u^{1/3}$, with $u$ the machine epsilon of
//!    the precision the factorization runs in (ADR 0004).
//! 4. **Single precision.** The Gramian of the Vandermonde matrix called
//!    `std::pow` with an integer exponent, which did not compile for
//!    `float`; the fits of the C++ version existed in double precision
//!    only. The crate evaluates the power with a real exponent, and its
//!    fits exist in single precision as well.
//! 5. **Weights for a grid that does not start at zero.** The weights of
//!    the least-squares problem belong to the powers $z_j^k$; those of the
//!    sum are $w_j \\, e^{+a_j x_0}$. The C++ version multiplied by
//!    $e^{-a_j x_0}$, which is right for $x_0 = 0$ only. This defect is
//!    still in the C++ sources of the repository; every case the crate is
//!    compared with them on has $x_0 = 0$.
//! 6. **Merging equal exponents.** `uniqueExponents` of the C++ version
//!    added the weight of the term it kept to the term it dropped, so that
//!    the weights of merged terms were lost.
//!    [`ExponentialSum::merge_equal_exponents`] does what was evidently
//!    meant: the merged term has the sum of the weights. This defect, too,
//!    is still in the C++ sources of the repository.
//!    With a negative tolerance, for which the C++ version still merged
//!    exponents that are exactly zero, nothing is merged.
//!
//! ## Departures
//!
//! Where an entry says that a fit "is that of the C++ version", or that it is
//! unchanged, this holds as far as that entry is concerned: the pairwise sums
//! of departure 12 change every fit within rounding.
//!
//! 1. **Dense solve for the weights.** Where the C++ version solved the
//!    least-squares problem for the weights with the Jacobi SVD of Eigen,
//!    the crate takes a column-pivoted QR factorization followed by a
//!    singular value decomposition of the triangular factor, truncated by
//!    the rule the C++ version used with its SVD (ADR 0004). In the fast
//!    method that is the fallback when the conjugate gradient iteration does
//!    not converge, and [`FastEspritFitInfo::weights_solve`] tells which path
//!    a fit took. In the plain method ([`Esprit`]) it is the only path, of
//!    every fit, as the Jacobi SVD was in the C++ version.
//! 2. **Starting vector of the Lanczos bidiagonalization.** The C++ version
//!    drew it from the unseeded generator of the C library, with the first
//!    component set to $1 / \sqrt{u}$, so that two runs gave different
//!    fits. The crate draws it from a generator of its own with a fixed
//!    seed, and [`FastEsprit::set_start_vector`] replaces it.
//! 3. **The empty sum of the fast method.** A fit by [`FastEsprit`] of
//!    samples that are all zero, and a fit with an accuracy
//!    $\varepsilon \ge 1$, is the empty sum. The C++ version returned the
//!    empty sum for a Lanczos rank of zero only, which its bidiagonalization
//!    never reported: its result for samples that are all zero was not
//!    defined, and it required $\varepsilon < 1$ without checking it.
//! 4. **A Hankel matrix as small as the terms allow.** With `window_len`
//!    equal to the number of terms $M$ of the samples, or $M + 1$ columns,
//!    the Lanczos bidiagonalization of the C++ version ran out of steps
//!    before its right vectors spanned the row space of the matrix, and
//!    the fit missed the samples without a sign of it. [`FastEsprit`]
//!    restarts such a bidiagonalization from a starting vector in the row
//!    space and fits the samples, as [`Esprit`] does (ADR 0005). A fit
//!    that takes fewer steps than its Hankel matrix has rows and columns
//!    is that of the C++ version.
//! 5. **A breakdown of the Lanczos bidiagonalization.** The C++ version
//!    orthogonalizes a new Lanczos vector once against those before it. A
//!    vector that is zero in exact arithmetic is then the rounding error
//!    of that one pass; it was normalized all the same, the Lanczos
//!    vectors lost their orthogonality, and the fit missed the samples
//!    without a sign of it. So it was with samples that are constant, or
//!    one undamped mode at a frequency the FFT represents exactly, in a
//!    number that is the FFT length. [`FastEsprit`] makes a second pass
//!    when the first left the vector below $1 / \sqrt{2}$ of its norm,
//!    and when the second pass shrinks the vector by as much again it
//!    takes the vector to be zero and ends the bidiagonalization, with
//!    the Lanczos vectors it has (ADR 0006). A fit in which no first pass
//!    cancels is that of the C++ version.
//! 6. **Negative real Prony roots of real samples.** The fast method of the
//!    C++ version discarded every such root, since its term is not real, and
//!    returned a sum that misses samples which have one, as
//!    $c \\, (-1)^k$, without a sign of it. [`FastEsprit`] fits without
//!    these roots first. When that fit misses the samples, it puts the
//!    roots with a term of the size of a miss back and splits each into two
//!    terms with conjugate exponents, as the plain method does, provided
//!    that the residual falls far enough (ADR 0007).
//!    [`FastEspritFitInfo::split_roots`] counts them, and a sum can have that
//!    many terms more than the maximum. A fit that discards no negative real
//!    root, or does not miss the samples, is that of the C++ version.
//! 7. **Samples of any size.** The norms of the fast method are computed
//!    from squares, which underflow or overflow for samples far from one:
//!    for samples of about $10^{-155}$ and below in double precision the
//!    C++ version returned a sum that misses them, or the empty sum, and
//!    for samples of about $10^{154}$ and above no sum. [`FastEsprit`]
//!    multiplies the samples by a power of two that brings the largest to
//!    the size one, fits them, and multiplies the weights by the inverse
//!    power. Both products are exact unless a number is subnormal, so that
//!    the exponents of a fit do not depend on the size of the samples; a
//!    fit the C++ version gets right is unchanged.
//! 8. **Validation and errors.** The C++ version checked its input with
//!    assertions or not at all and reported no failure. The crate validates
//!    the input and returns an [`Error`], see [Errors](#errors) above; a
//!    truncation rejects exponents outside the right half-plane and, for a
//!    real scalar, negative weights, of which the C++ version took the
//!    square root.
//! 9. **Libraries.** The linear algebra is faer in place of Eigen and the
//!    FFT is rustfft and realfft in place of FFTW, with an FFT length that
//!    is the smallest even number of the form $2^a$ or $3 \cdot 2^a$ that
//!    suffices. The eigenvalue decompositions, the singular value
//!    decompositions of the fits, the column-pivoted QR factorization of
//!    the dense solve for the weights and the matrix products are those of
//!    faer. The Householder QR factorization of the con-eigensolver is
//!    written in the crate, in the unblocked form of Eigen's, where the C++
//!    version ran the blocked form; the QR factorization of faer would
//!    return zeros for the small con-eigenvalues. Results
//!    therefore differ from those of the C++ version at the level of
//!    rounding, amplified by the conditioning of the problem: a fit or a
//!    truncation agrees with the C++ one in its number of terms and, as a
//!    function, to about the accuracy that was asked for, not digit by
//!    digit in its exponents and weights (ADR 0001).
//! 10. **Guards of the truncation.** The decomposition of the Gramian stops
//!     at a pivot that is exactly zero, also when its threshold
//!     $\varepsilon \\, u^2$ has underflowed to zero; the C++ version then
//!     divided by the pivot, and a sum with a weight that is zero came out
//!     as NaN.
//!     A truncation whose Hankel singular values overflow is an
//!     [`Error::NumericalBreakdown`]; the C++ version returned the empty sum
//!     for it, its test of the discarded tail comparing infinity with
//!     infinity.
//! 11. **Iteration for the weights.** The Gramian of single precision fits
//!     is factorized in double precision, and the factors are rounded to
//!     single precision: for Prony roots within about $1 / N$ of the unit
//!     circle a factorization in single precision is rounding noise. The
//!     conjugate gradient iteration is given up after 5 iterations, for all
//!     four scalars, and the dense solve follows; the C++ version allowed
//!     $\max(100, 5 n)$ iterations for $n$ roots. An iteration that
//!     converges late converges to a poor fit (ADR 0008).
//! 12. **Pairwise sums.** The norms of the Lanczos vectors and of the
//!     starting vector, and the inner products of the spectral matrix, which
//!     both methods take the Prony roots from, are computed by pairwise
//!     summation in the scalar of the fit, for all four scalars. The C++
//!     version takes them by the vectorized sums of Eigen, in a few lanes,
//!     whose rounding error can grow in proportion to the number of samples.
//!     Its fast method, run in single precision on samples of the function
//!     sinc, has Prony roots outside the unit disk from about $2^{19}$
//!     samples on, and with $2^{21}$ the fit misses the samples without a
//!     sign of it.
//! 13. **Prony roots outside the unit circle.** The fast method of the C++
//!     version discards the roots with $|z| > 1 + \sqrt{\varepsilon}$, among
//!     them modes of a short signal that grow over the samples, and its plain
//!     method keeps every root. Both methods of the crate select the roots by
//!     their growth over the $N$ samples: a root is kept when $|z|^{N-1}$ is
//!     at most `1 / MIN_POSITIVE` of the scalar, `8.5e37` in single and
//!     `4.5e307` in double precision, and dropped without an error otherwise.
//!     The dense solve for the weights divides each column of the Vandermonde
//!     matrix by its largest modulus, $\max(1, |z|^{N-1})$, and the weights
//!     by the same number, so that a term that grows does not hide the others
//!     from the truncation of the singular values. An iteration for the
//!     weights whose norms overflow for such a term counts as not converged
//!     (ADR 0009).
//! 14. **Prony roots that are zero.** Samples that are zero but for the
//!     first, as `[1, 0, 0]`, have a Prony root that is zero, whose exponent
//!     is infinite, and the C++ version returned it so. Both methods of the
//!     crate replace a root with $|z|$ below `MIN_POSITIVE` of the scalar by
//!     `EPSILON` of the scalar before they solve for the weights. The term
//!     leaves `EPSILON` times its weight in the second sample, the size of a
//!     rounding error. Samples with a repeated zero root, as `[0, 1, 0, 0, 0]`,
//!     are no sum of exponentials, and the fit is an `Ok` that misses them.
//!     Where the spectral matrix does not exist, as for `[0, 0, 1]`, a zero
//!     root is a rounding error of it and not replaced: the fit is an
//!     [`Error::NumericalBreakdown`]. A fit without such a root is unchanged.
//!
//! Where the C++ version owes its accuracy to the order of its operations,
//! the crate reproduces the arithmetic of the C++ build its fixtures come
//! from (Apple clang on arm64, Eigen 3.4 with NEON), on every platform:
//! the complex division is a port of the one of compiler-rt, which scales
//! the divisor; the rank-revealing decomposition of the Gramian is
//! bit-identical; and the one-sided Jacobi SVD inside the con-eigensolver
//! adds the terms of its norms and inner products in the order of Eigen's
//! vectorized reductions, with the fused multiply-adds the compiler
//! contracts, and takes the modulus of a complex number as that platform's
//! `hypot` does.
//!
//! ## Changes of the interface
//!
//! - `FastESPRIT::compute(h, x0, delta, eps)` is [`FastEsprit::fit`] with
//!   the grid as a [`Grid`]; `ESPRIT` is [`Esprit`];
//!   `BalancedTruncation::compute` is [`BalancedTruncation::truncate`]. They
//!   return a `Result`. The functions [`fast_esprit`] and
//!   [`balanced_truncation`] are new, as are the methods `fit_unchecked` and
//!   `truncate_unchecked`.
//! - The solver [`Espira`] is new; the C++ version has no ESPIRA.
//! - What a call did is reported by [`FastEsprit::last_fit`]
//!   ([`FastEspritFitInfo`]), [`Esprit::last_fit`] ([`EspritFitInfo`]),
//!   [`Espira::last_fit`] ([`EspiraFitInfo`]) and
//!   [`BalancedTruncation::last_truncation`] ([`TruncationInfo`]). The field
//!   `residual` of the first three is the residual of the sum returned,
//!   relative to the largest sample, for every fit; the C++ version did not
//!   compute it (ADR 0010).
//! - `ExponentialSum` and its view `ExponentialSumWrapper` are
//!   [`ExponentialSum`] and [`ExponentialSumRef`]. A sum holds finite
//!   exponents and weights of one scalar type and equal number; the
//!   constructors check this. `operator()` is
//!   [`eval`](ExponentialSumRef::eval), and
//!   [`eval_into`](ExponentialSumRef::eval_into), which evaluates at many
//!   points, returns a `Result` because it checks the length of its output.
//!   `sortByDominanceRatio` and `uniqueExponents` are
//!   [`sort_by_dominance_ratio`](ExponentialSum::sort_by_dominance_ratio)
//!   and [`merge_equal_exponents`](ExponentialSum::merge_equal_exponents);
//!   [`retain`](ExponentialSum::retain) is new; `setRandom`, `resize` and
//!   `swap` have no counterpart.
//! - The scalar is one of four types instead of a template parameter, and
//!   vectors cross the interface as slices and `Vec`s: no type of the linear
//!   algebra library is part of it (ADR 0002).
//! - Only the fits and the truncation are ported. The numerical kernels
//!   (Hankel and Vandermonde operators, Lanczos bidiagonalization,
//!   quasi-Cauchy decomposition, con-eigensolver, Jacobi SVD) are private,
//!   and the application modules of the C++ tree (`approx_power`,
//!   `approx_sph_bessel`, `modified_prony_reduction`, the quadrature and
//!   special function helpers) are not part of the crate.
//!
//! # Limits
//!
//! - **Single precision range of the con-eigensolver.** The one-sided
//!   Jacobi SVD squares the con-eigenvalues. In single precision a
//!   con-eigenvalue (Hankel singular value) below about `1e-19` is therefore
//!   computed as zero. Such values belong to the terms a truncation
//!   discards, and the SVD may then run to its limit of sweeps
//!   ([`TruncationInfo::sweep_limit_reached`]); the result is accepted all
//!   the same. The C++ version behaves alike.
//! - **Running time of a single precision truncation on Intel processors.**
//!   The small entries behind those con-eigenvalues make subnormal products
//!   in every sweep of the one-sided Jacobi SVD. On Intel processors an
//!   operation on subnormal numbers takes tens of times as long as one on
//!   normal numbers, so that a single precision truncation whose SVD runs
//!   to its limit of sweeps is several times slower there than on AMD or
//!   Apple processors, where the cost is small. Double precision is not
//!   affected. Flushing subnormal numbers to zero (the FTZ and DAZ modes of
//!   the processor) removes the cost but changes the results; the crate
//!   does not set these modes and is not tested with them.
//! - **Reproducibility of a fit.** The default starting vector of
//!   [`FastEsprit`] is the same within one version of the crate, on every
//!   platform; it may change between versions. Set the vector with
//!   [`FastEsprit::set_start_vector`] where a fit must be reproducible
//!   across versions. Even with one starting vector, a fit close to the
//!   limit of the working precision is sensitive to rounding: whether the
//!   iteration for the weights is accepted after one step or two can change
//!   the error of the fit within the accuracy asked for.
//! - **Real samples with a negative real Prony root in the fast method.**
//!   [`FastEsprit`] keeps a negative real Prony root of real samples only
//!   when the fit without it misses the scaled samples by more than
//!   $100 \max(\varepsilon, u^{3/4})$ and its term reaches that size. A
//!   smaller one is discarded: the fit is an `Ok` whose error can reach that
//!   threshold relative to the largest sample. The root is not reported;
//!   [`FastEspritFitInfo::residual`] shows what the sum misses.
//!   [`Esprit`] picks up such a root, and so does the fast method with a
//!   complex scalar; see the limits of [`FastEsprit`].
//! - **Single precision fits of long signals.** The error of a fit in single
//!   precision grows with the number of samples $N$ and can exceed
//!   $\varepsilon$ by far; no size is guaranteed. Look at
//!   [`FastEspritFitInfo::residual`], and fit in double precision for $N$
//!   above about $2^{14}$ or $\varepsilon$ below `1e-4`. Measured examples
//!   are in the documentation of [`FastEsprit`] (ADR 0010).
//! - **A Hankel matrix that does not hold the terms.** The dimensions
//!   [`FastEsprit::new`] and [`Esprit::new`] accept include Hankel matrices
//!   with fewer than $M$ rows (`window_len`) or fewer than $M + 1$ columns
//!   (`n_samples - window_len + 1`) for samples of $M$ terms. A fit with
//!   them is an `Ok` that misses the samples, or
//!   [`Error::NumericalBreakdown`]; see the limits of [`FastEsprit`].
//! - **`Espira`.** Its $\varepsilon$ does not bound the residual, which
//!   exceeded it by more than three orders of magnitude for one of the functions
//!   measured. In single precision no accuracy is promised, and with
//!   $\varepsilon$ below the noise of the samples a fit has surplus roots,
//!   which can grow strongly. See the documentation of [`Espira`]
//!   (ADRs 0011, 0012 and 0013).
//! - **Samples that grow beyond the range of the scalar.** A Prony root whose
//!   growth $|z|^{N-1}$ over the $N$ samples exceeds `1 / MIN_POSITIVE` of the
//!   scalar is dropped. Samples with such a term of their own are an `Ok`
//!   that misses them, by [`FastEsprit`], [`Esprit`] and [`Espira`] alike.
//! - **Extrapolation of a fit.** The accuracy of a fit holds on the grid. A
//!   fit can have terms that grow over the samples, from the samples or from
//!   their noise; they make its values beyond the grid worse.
//! - **Real scalars in a truncation.** The method takes the square roots of
//!   the weights: a sum with a real scalar must have non-negative weights. A
//!   real-valued sum with a negative weight, and any fit, is truncated with
//!   the complex scalar.
//!
//! # References
//!
//! 1. H. Ikeno, "mxpfit: A library for finding optimal multi-exponential
//!    approximations", Comput. Phys. Commun. **230** (2018) 135-144.
//! 2. D. Potts and M. Tasche, "Fast ESPRIT algorithms based on partial
//!    singular value decompositions", Appl. Numer. Math. **88** (2015)
//!    31-45.
//! 3. D. Potts and M. Tasche, "Parameter estimation for nonincreasing
//!    exponential sums by Prony-like methods", Linear Algebra Appl. **439**
//!    (2013) 1024-1039.
//! 4. T. S. Haut and G. Beylkin, "Fast and accurate con-eigenvalue algorithm
//!    for optimal rational approximations", SIAM J. Matrix Anal. Appl.
//!    **33** (2012) 1101-1125.
//! 5. K. Xu and S. Jiang, "A bootstrap method for sum-of-poles
//!    approximations", J. Sci. Comput. **55** (2013) 16-39.
//! 6. C. J. Demeure, "Fast QR factorization of Vandermonde matrices",
//!    Linear Algebra Appl. **122-124** (1989) 165-194.
//! 7. N. Derevianko, G. Plonka and M. Petz, "From ESPRIT to ESPIRA:
//!    estimation of signal parameters by iterative rational approximation",
//!    IMA J. Numer. Anal. **43** (2023) 789-827.
//! 8. Y. Nakatsukasa, O. Sète and L. N. Trefethen, "The AAA algorithm for
//!    rational approximation", SIAM J. Sci. Comput. **40** (2018)
//!    A1494-A1522.

#![warn(missing_docs)]

// The code examples of the README are compiled and run as doctests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

#[cfg(test)]
mod allocations;
mod approximant_weights;
mod balanced_truncation;
mod coneigensolver;
mod dense_decomposition;
mod error;
mod espira;
mod espira_roots;
mod esprit;
mod exponential_sum;
mod fast_esprit;
mod fft;
mod fit_input;
#[cfg(test)]
mod fixtures;
mod hankel;
mod jacobi_svd;
mod lanczos;
mod loewner;
mod matrix_product;
#[cfg(test)]
mod oracle_fits;
mod pairwise;
mod prony;
mod quasi_cauchy_rrd;
mod real_basis;
mod reflector;
mod root_fit;
mod scalar;
mod scratch;
mod signal_subspace;
mod storage;
mod support_points;
#[cfg(test)]
mod test_support;
mod updated_qr;
mod vector_state;
mod weights_solve;

pub use balanced_truncation::{BalancedTruncation, TruncationInfo, balanced_truncation};
pub use error::{Error, Parameter, Stage};
pub use espira::{Espira, EspiraFitInfo, EspiraVariant};
pub use esprit::{Esprit, EspritFitInfo};
pub use exponential_sum::{ExponentialSum, ExponentialSumRef};
pub use fast_esprit::{FastEsprit, FastEspritFitInfo, WeightsSolve, fast_esprit};
pub use fit_input::Grid;
pub use num_complex::Complex;
pub use scalar::{Real, Scalar};
