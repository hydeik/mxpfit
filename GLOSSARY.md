# mxpfit

Approximation of functions and sampled data by sums of exponentials, following Ikeno (2018). This glossary covers the language used while the library is rewritten from C++ to Rust.

## Language

### Verification of the Rust port

**Oracle**:
The C++ implementation of mxpfit as it stands on the branch that holds the fixtures, including the corrections of defects made there, taken as the source of correct results for the Rust port.
_Avoid_: Reference implementation, baseline, golden implementation

**Fixture**:
A committed file holding the inputs of one case together with the outputs the oracle produced for them.
_Avoid_: Golden file, snapshot, reference data file

**Kernel-level case**:
A case that exercises a single numerical kernel in isolation, on inputs stored in its fixture.
_Avoid_: Unit case, intermediate case

**End-to-end case**:
A case that runs a complete fit or truncation from sampled input to the resulting exponential sum.
_Avoid_: Integration case, example case

**Correction**:
A defect of the original C++ implementation that is repaired in the oracle and in the Rust port alike, so that fixtures check it.
_Avoid_: Fix, patch, bug fix

**Departure**:
A place where the Rust port deliberately takes another path than the oracle, so that the oracle cannot check it there.
_Avoid_: Deviation, difference, divergence

### Fitting sampled data

**Prony root**:
The number `z = exp(-a h)` that belongs to an exponent `a` of the exponential sum on a grid of spacing `h`.
_Avoid_: Node, pole, eigenvalue

**Growth**:
The factor `|z|^(N-1)` by which the term of a Prony root `z` grows from the first to the last of `N` samples. It exceeds one exactly for a root outside the unit circle.
_Avoid_: Amplification, gain, growth rate

**Surplus root**:
A Prony root of a fit that belongs to no term of the samples.
_Avoid_: Spurious pole, Froissart doublet, ghost root

**Maximum number of terms**:
The upper bound `M`, given by the caller, on the number of Prony roots of a fit. A fitted exponential sum has at most `M` terms, except that a negative real Prony root of real samples that is split into two terms counts once.
_Avoid_: Order, rank, model order

**Root fit**:
The part of a fit that takes the Prony roots as given and finds the weights, and with them the exponential sum, that fit the samples.
_Avoid_: Weights solve, linear fit, amplitude fit

**Solver contract**:
The rules that every solver of sampled data keeps, whichever method it uses to find the Prony roots.
_Avoid_: Common tests, shared behavior, solver interface

**Empty sum**:
The exponential sum without terms, which is the zero function. It is a valid result of a fit, not a failure.
_Avoid_: Null fit, zero fit, trivial sum

**Residual**:
The largest modulus of the difference between the samples and the fitted exponential sum on the grid, relative to the largest modulus of a sample. It is 0 when no sample is missed, also when all samples are zero.
_Avoid_: Error, accuracy, misfit

**Support point**:
A DFT frequency the greedy selection has chosen, at which the approximant takes the DFT value of the samples unless its weight there vanishes.
_Avoid_: Node, interpolation point, index

**Partner**:
The DFT frequency `N - k` of a DFT frequency `k` for real samples. 0 and `N/2` are their own partners.
_Avoid_: Conjugate frequency, mirror frequency

**Real basis**:
The orthonormal basis in which the Loewner matrices of real samples and the coordinates of their weights are real: two vectors for a pair of partners, one for a DFT frequency that is its own partner.
_Avoid_: Real form, pair basis

**Approximant**:
The rational function that takes the DFT values of the samples at the support points and approximates them at the other DFT frequencies.
_Avoid_: Interpolant, rational fit

**Approximant weight**:
The coefficient that belongs to a support point in the approximant. The approximant weights are determined up to a common factor, and are not the weights of the exponential sum.
_Avoid_: Weight (alone, where the weights of the exponential sum can be meant), barycentric weight

**Approximant error**:
The largest modulus of the difference between the DFT values and the approximant, relative to the largest modulus of a DFT value.
_Avoid_: Residual

**Fast variant**:
A variant of ESPIRA that solves the same problems as the plain variant by faster computations: that for the weights of the approximant, and for ESPIRA-II that for the Prony roots. Its support points can differ from those of the plain variant because of rounding errors.
_Avoid_: FastEspira, approximate variant

**Pencil**:
The two Loewner matrices `[L(0), L(1)]` of the DFT values for the support points, side by side, from which ESPIRA-II computes the Prony roots. It is called the full pencil where it is told apart from the reduced one.
_Avoid_: Joint matrix, matrix pair

**Reduced pencil**:
The matrix of one row more than support points that has the singular values and the right singular vectors of the pencil, and takes its place in the fast variant of ESPIRA-II.
_Avoid_: Compressed pencil, small pencil

**Miss**:
A fit whose residual against the samples exceeds the threshold of the solver although the fit is returned as an `Ok`.
_Avoid_: Failure, wrong fit, inaccurate fit

**Signal subspace**:
The space spanned by the right singular vectors of the Hankel matrix that belong to the terms of a fit. The Prony roots are computed from a basis of it.
_Avoid_: Lanczos subspace (for this space), row space

**Lanczos rank**:
The number of steps the partial Lanczos bidiagonalization of the Hankel matrix took until it reached the requested accuracy or stopped on a breakdown.
_Avoid_: Numerical rank, number of terms

**Breakdown**:
A step of the partial Lanczos bidiagonalization whose new Lanczos vector is zero up to rounding errors once it is orthogonal to the vectors before it. It ends the bidiagonalization and is not a failure of the fit; the error `NumericalBreakdown` names something else, a computation that left the finite numbers.
_Avoid_: Loss of orthogonality, collapse, numerical breakdown
