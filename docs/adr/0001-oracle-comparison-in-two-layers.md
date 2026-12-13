# Oracle comparison in two layers, with an injected Lanczos starting vector

The Rust port is accepted when it agrees with the C++ oracle "to rounding level", but bit-for-bit agreement is unreachable: the FFT (rustfft instead of FFTW), the BLAS-like primitives (faer instead of Eigen) and floating-point contraction all differ, and in a complete fit those rounding differences are amplified by the conditioning of the exponents and weights. A single tolerance for everything would either reject a correct port or be too loose to mean anything, so agreement is defined separately for two layers.

- **Kernel-level cases** (quasi-Cauchy RRD, con-eigensolver, one-sided Jacobi SVD, partial Lanczos bidiagonalization, Hankel product, Vandermonde least squares) are ported preserving the order of operations, so their outputs must agree with the oracle to a small multiple of machine epsilon on identical stored inputs: componentwise relative error for scalar quantities, and error relative to the column norm, after aligning the phase of each column, for vector quantities.
- **End-to-end cases** (`FastESPRIT`, `BalancedTruncation`) must produce the same number of terms as the oracle and an exponential sum whose values on the sampling grid differ from the oracle's by a small fraction of the requested accuracy. Individual exponents and weights, paired by nearest exponent, are held only to a loose tolerance.

The oracle draws the starting vector of the partial Lanczos bidiagonalization from an unseeded random generator, so its results cannot be reproduced from the sampled input alone. The Rust Lanczos kernel therefore accepts the starting vector as an input, and every fixture that involves Lanczos stores the vector the oracle actually used.

## Considered options

- **One tolerance on the final exponents and weights only.** Rejected: it cannot localize a discrepancy, and it leaves the two kernels that carry the high-relative-accuracy claim unverified, since the C++ tests for them assert nothing.
- **Reproducing the oracle's random sequence in Rust.** Rejected: the sequence depends on the platform `rand()` of the machine the fixtures were generated on.

## Consequences

- All inputs, including samples of analytic functions, are stored in fixtures and never regenerated in Rust.
- The starting vector is an explicit seam in the Lanczos kernel; how the public API chooses its default is a separate decision.

## Exceptions to the kernel-level tolerance

- **Partial Lanczos bidiagonalization.** The trailing coefficients and Lanczos vectors are determined only to about `ε · alpha(0) / alpha(k)`: in the `sinc_n256` cases `alpha(k) / alpha(0)` falls to `4e-14`, and the last columns of the port and of the oracle differ by far more than `100·ε` relative to their norm. The comparison therefore measures every deviation on the scale of the largest coefficient: `|x - x'| / alpha(0)` for a coefficient `alpha(k)` or `beta(k)`; `‖v - v'‖ / ‖v'‖ · alpha(k) / alpha(0)` for column `k` of `P` or `Q`, without aligning phases (the starting vector fixes them); and `|sqrt(e) - sqrt(e')|` for the error estimate. The Lanczos rank must be equal. Measured over the eight fixtures `lanczos_*` (arm64 macOS, faer 0.24.4) the largest weighted deviation is `34.5·ε` (`random`: 34.5 / 23.6 / 33.4 / 27.1 and `sinc_n256`: 16.3 / 23.9 / 15.9 / 27.8 for `f32` / `c32` / `f64` / `c64`); the bound is `150·ε`. With the Hankel operator in place of the stored dense matrix of the `sinc_n256` cases the deviation is at most `12.9·ε`, held to the same bound.
