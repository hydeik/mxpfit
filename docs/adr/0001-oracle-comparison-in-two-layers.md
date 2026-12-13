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

### Weights solve

The kernel-level cases `vandermonde_least_squares_*` are not compared on the weights. The conjugate gradient iteration stops at its tolerance, so its weights are defined only to about the tolerance times the condition number, and the dense solve is a departure (ADR 0004). Measured over the 44 fixtures (arm64 macOS, faer 0.24.4), with `dFit = |V (w - w_oracle)| / |rhs|` the deviation of the fitted values and `eps` the machine epsilon; each bound is about four times the largest measured value:

| Quantity | Compared on | Largest measured (single, double) | Bound (single, double) |
| --- | --- | --- | --- |
| Path taken: the iteration converged or not | all fixtures but the three below | equal | equal |
| `dFit` of the iteration, same number of iterations as the oracle | fixtures where both converged | `1.9e3 eps`, `7.9e3 eps` | `8e3 eps`, `3e4 eps` |
| `dFit` of the iteration, another number of iterations | fixtures where both converged | `9.7e5 eps`, `9.6e8 eps` | `4e6 eps`, `4e9 eps` |
| Rank of the dense solve | the 36 fixtures that record it | equal | equal |
| `dFit` of the dense solve | condition number below `1e13` | `7.7 eps`, `17 eps` | `80 eps` |
| Relative residual of the dense solve, absolute difference | condition number of `1e13` and above | `0.13 eps`, `1.3e5 eps` | `4 eps`, `5e5 eps` |

- The number of iterations is not compared. It differs from the oracle in three fixtures where both converge (`disk_c32`: 8 against 51, `close_pair_c64`: 3 against 4, `clustered_c64`: 15 against 16); the fitted values then agree only to the looser bound, which in single precision (`0.5 |rhs|`) checks little.
- The result of an iteration that did not converge is discarded by the solve and not compared; a fixture with `null` weights of the iteration is compared on the path and the dense solve only.
- **The path is not compared on `disk_c32`, `disk_tight_c32` and `clustered_noisy_c64`.** There the verdict of the iteration is not determined to rounding level: the Gramian is singular to working precision, and the verdict of the port changes when entries of the right-hand side are moved by one unit in the last place (in 1, 6 and 1 of 40 trials). On `disk_tight_c32` the port converges after 26 iterations where the oracle gives up after 100; on the other two it agrees with the oracle on the machine the bounds were measured on. On all other fixtures the verdict was the same in every trial.
- The dense solve is compared by its residual from a condition number of `1e13`, not `9e13`: `close_pair_c64` has `1.1e13`, full rank, and `dFit = 2.3e8 eps`.
- The bound on the residual in single precision is not taken below `4 eps`: a single rounding moves the quantity by that order.

### Con-eigensolver

The kernel-level cases `coneigensolver_*` are compared on the con-eigenvalues and the con-eigenvectors only, and not to `100·ε`. The port factors `G = D (X^T X) D` by the unblocked Householder QR and forms its matrix products with faer, where the oracle runs Eigen's blocked QR and products; the intermediate `R^H` handed to the one-sided Jacobi SVD therefore differs from the oracle's in the last digits and is not compared. Those differences reach the results multiplied by the condition number of `X` and, for the con-eigenvectors, by the inverse of the relative gaps between the con-eigenvalues. Measured over the eight fixtures (arm64 macOS, faer 0.24.4), in units of the machine epsilon `ε` of the scalar; each bound is about four times the largest measured value:

| Quantity | `random` (`f32` / `c32` / `f64` / `c64`) | `example3` (`f32` / `c32` / `f64` / `c64`) | Bound |
| --- | --- | --- | --- |
| Con-eigenvalue, relative to itself | 6.1 / 64.1 / 17.5 / 200.1 | 105.0 / 130.3 / 191.0 / 246.1 | `1000·ε` |
| Con-eigenvector, relative to its norm | 24.3 / 114.4 / 22.0 / 483.2 | 158.7 / 1102.4 / 206.4 / 1736.9 | `7000·ε` |

- Only the sign of a con-eigenvector is aligned before the comparison, not its phase: the normalization `u^T u = 1` leaves nothing else open. With the phase aligned the largest deviation is `1341.8·ε`.
- The deviations are spread over the whole spectrum, from the largest con-eigenvalue down to `1e-43`; they do not grow as the con-eigenvalues fall.
- The accuracy of the kernel itself does not rest on this comparison: a test without the oracle checks the con-eigen relation `A u = σ conj(u)`, projected on the con-eigenvectors (`U^H A U = Σ` with `U^T U = I`), relative to each con-eigenvalue down to `σ / σ_max ≈ ε`; the largest residual measured is `6.5·ε`, the bound `32·ε`.
