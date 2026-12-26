# Oracle comparison in two layers, with an injected Lanczos starting vector

The Rust port is accepted when it agrees with the C++ oracle "to rounding level", but bit-for-bit agreement is unreachable: the FFT (rustfft instead of FFTW), the BLAS-like primitives (faer instead of Eigen) and floating-point contraction all differ, and in a complete fit those rounding differences are amplified by the conditioning of the exponents and weights. A single tolerance for everything would either reject a correct port or be too loose to mean anything, so agreement is defined separately for two layers.

- **Kernel-level cases** (quasi-Cauchy RRD, con-eigensolver, one-sided Jacobi SVD, partial Lanczos bidiagonalization, Hankel product, Vandermonde least squares) are ported preserving the order of operations, so their outputs must agree with the oracle to a small multiple of machine epsilon on identical stored inputs: componentwise relative error for scalar quantities, and error relative to the column norm, after aligning the phase of each column, for vector quantities.
- **End-to-end cases** are held to a rule in two tiers, because the oracle itself is not reproducible everywhere: two runs of it differ by up to `29·eps` on Example 1 (`f64`), `101·eps` on the Gaussian (`f64`) and `0.3` in absolute value in fast ESPRIT on Example 2 (`f32`), with `eps` the requested accuracy.
  1. *Every end-to-end case:* the same number of terms as the oracle, and a fit error against the stored samples (the largest absolute residual) of at most a constant times the fit error of the oracle's sum, computed from the same fixture. Where the fit error of the oracle is itself an accident of rounding, it counts as at least a fixed multiple of `eps`.
  2. *Cases in which the oracle is reproducible:* in addition, values on the sampling grid within `0.1·eps` of the oracle's sum.

  Individual exponents and weights are not compared. The constant and the cases of each tier are listed for the fits under "End-to-end rule" below; the measure of the second tier for `BalancedTruncation`, whose accuracy is relative, under "Balanced truncation".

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

The kernel-level cases `vandermonde_least_squares_*` are not compared on the weights. The conjugate gradient iteration stops at its tolerance, so its weights are defined only to about the tolerance times the condition number, and the dense solve is a departure (ADR 0004). Measured over the 44 fixtures (arm64 macOS, faer 0.24.4), with `dFit = |V (w - w_oracle)| / |rhs|` the deviation of the fitted values and `eps` the machine epsilon. The quantities of the iteration were measured in two sweeps of 1000 trials a fixture: with every entry of the right-hand side moved by at most one unit in the last place, and with the roots moved as well. Each bound is about four times the largest measured value:

| Quantity | Compared on | Largest measured (single, double) | Bound (single, double) |
| --- | --- | --- | --- |
| Path taken: the iteration converged or not | all fixtures but the five below | equal | equal |
| `dFit` of the iteration, settled course: the oracle takes at most one iteration | fixtures where both converged | as stored `1.9e3 eps`, `7.9e3 eps`; right-hand side moved `4.3e3 eps`, `1.2e4 eps`; roots moved as well `6.3e3 eps`, `4.0e4 eps` | `2.5e4 eps`, `1.6e5 eps` |
| `dFit` of the iteration, unsettled course: the oracle takes two iterations or more | fixtures where both converged | as stored `9.7e5 eps`, `9.6e8 eps`; right-hand side moved `2.7e6 eps`, `1.3e9 eps`; roots moved as well `2.1e6 eps`, `3.1e9 eps` | `1e7 eps`, `1.2e10 eps` |
| Rank of the dense solve | the 36 fixtures that record it | equal | equal |
| `dFit` of the dense solve | condition number below `1e13` | `7.7 eps`, `17 eps` | `80 eps` |
| Relative residual of the dense solve, absolute difference | condition number of `1e13` and above | `0.13 eps`, `1.3e5 eps` | `4 eps`, `5e5 eps` |

- **Which bound applies to the fitted values of the iteration is decided by the number of iterations of the oracle**, which the fixture stores, and not by that of the port. The number of iterations of the port is not compared and decides nothing: an earlier form of the rule took the tighter bound whenever the port happened to take as many iterations as the oracle, and on `clustered_c64` a right-hand side moved by one unit in the last place gave that count in 235 of 1000 trials with `dFit` up to `2.7e8 eps`.
  - *Settled course.* In the 30 fixtures where the oracle converges after no iteration or after one (the first step, a solve with the preconditioner, is accepted or all but accepted), the port stopped after no iteration or after one in every trial of both sweeps.
  - *Unsettled course.* In the three fixtures where the oracle converges after more (`close_pair_c64`: 4, `clustered_c64`: 16, `disk_c32`: 51) the preconditioner is inaccurate and the count of the port is an accident of rounding: 3 on `close_pair_c64` with the stored roots (2 to 4 with the roots moved), 4 to 36 on `clustered_c64`, from 5 up to the limit of 100 on `disk_c32`. The fitted values are as far from the oracle's when the counts agree as when they do not. In single precision the bound is `1.2 |rhs|` and checks only that the weights are finite and of the size of the samples.
- The result of an iteration that did not converge is discarded by the solve and not compared; a fixture with `null` weights of the iteration is compared on the path and the dense solve only.
- **The path is not compared on four fixtures for rounding: `disk_c32`, `disk_tight_c32`, `clustered_noisy_c64` and `disk_tight_maxit1_c64`.** There the verdict of the iteration is not determined to rounding level. In the first three the Gramian is singular to working precision, and the verdict of the port changed with the right-hand side moved by one unit in the last place, in 18, 892 and 70 of 1000 trials. On `disk_tight_c32` the port converged after 26 iterations (17 since ADR 0008) where the oracle gives up after 100; on the other two it agrees with the oracle on the stored input. In `disk_tight_maxit1_c64` the tolerance is four units in the last place and a single iteration is allowed: the first step met the tolerance, where the oracle misses it, in 66 of 1000 trials with the roots moved, and in none with the right-hand side moved alone. On all other fixtures the verdict was the same in every trial of both sweeps.
- **The path is not compared on `close_pair_c32` for a departure, not for rounding.** The oracle factorizes the Gramian of single precision fits in single precision, and its iteration gives up on this fixture after 100. The port factorizes it in double precision (ADR 0008), and with the 100 iterations the fixture allows its iteration converges after 98, to a poor fit; a fit of the port gives up after 5 and takes the dense solve. The dense solve is compared on this fixture as on the others.
- The measurements of this section in single precision were made with the factorization in single precision, before ADR 0008. The bounds are unchanged and hold with the factorization in double precision, in which the port converges on `disk_c32` after 9 iterations and on `disk_tight_c32` after 17 on the stored input.
- A test repeats the comparison of the iteration on 40 right-hand sides a fixture moved by one unit in the last place, so that a rule that depends on the rounding fails on the machine it was written on.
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

### Balanced truncation

The end-to-end cases `balanced_truncation_*` cannot be held to "values within `0.1·eps`" as an absolute difference, and the complex ones not to `0.1·eps` at all. The accuracy `eps` of the truncation is relative (the Hankel singular values are cut at `eps · σ_1`), and the sums of the fixtures reach `|f| ≈ 250`: for `eps = 1e-12` an absolute `0.1·eps` is `0.0004` units in the last place of the values. The comparison therefore measures the largest difference `D` between the values of the port's sum and of the oracle's sum on the grid of the fixture (100001 points of `[0, 100]`, both sums evaluated in double precision) against `S`, the largest modulus of the original sum on that grid. Measured over the four fixtures (arm64 macOS, faer 0.24.4), with `ε` the machine epsilon of the scalar:

| Quantity | `f32` / `c32` / `f64` / `c64` | Bound |
| --- | --- | --- |
| Number of terms | equal (9 / 48 / 20 / 84) | equal |
| `D / (eps · S)` | 0.0088 / 0.458 / 0.0025 / 0.120 | real scalars: `0.1` |
| `D / (ε · S)` | 7.4 / 384 / 11.4 / 542 | complex scalars: `2000` |
| Truncation error of the port over that of the oracle (largest difference from the original sum on the grid) | 0.960 / 1.034 / 0.989 / 1.006 | `2` |
| Exponent, paired by nearest exponent, relative to itself | 38.5 / 397 / 238 / 319 `ε` | `1e4·ε` |
| Weight at the paired exponent, relative to the largest weight | 35.8 / 2247 / 124 / 1265 `ε` | `1e4·ε` |

- For the real scalars the rule holds as stated once `eps` is read relative to `S`.
- For the complex scalars the bound is a multiple of `ε`, not of `eps`: `2000·ε` is `2.4·eps` in `c32` (`eps = 1e-4`) and `0.44·eps` in `c64` (`eps = 1e-12`). The deviation is that of the problem, not of the port: when every weight of the input is moved by one unit in the last place, the values of the port's own result move by `2.4·D` (`f32`), `0.99·D` (`c32`), `0.43·D` (`f64`) and `2.2·D` (`c64`), measured once on every tenth point of the grid. The reduced matrix `A1` is real symmetric for a real scalar, with orthogonal eigenvectors, but complex symmetric and not normal for a complex one, and the weights are read off eigenvectors normalized by `v^T v = 1`; the eigenvalue decomposition (faer in the port, Eigen in the oracle) is where the rounding differences are amplified.
- The inputs of the con-eigensolver are those of the oracle to the last bit: the square roots of the weights reproduce Eigen's vectorized `sqrt` (for a complex scalar the formulas of `psqrt_complex` with the fused `1 + r²` of its modulus), which a test checks against the kernel-level fixtures `quasi_cauchy_rrd_example3_*`, and the quasi-Cauchy RRD is bit-identical. The differences enter with the con-eigensolver (see above), the projection and the eigenvalue decomposition.

## End-to-end rule

### Fits (`FastEsprit`, `Esprit`)

Measured on arm64 macOS with faer 0.24.4, over the 60 fits of the 40 fixtures `fast_esprit_*` and `esprit_*` (the `esprit_noisy_*` fixtures hold a result of either method). Fast ESPRIT fixtures inject the starting vector of the oracle through `set_start_vector`.

**Number of terms.** It equals that of the oracle in all 60 fits, and the first tier holds every fit to it, in single precision and in the analytic fits as well. It does not depend on the rounding there: with the samples moved by one unit in the last place it stayed that of the oracle in every trial (20 trials a fit, 300 a fit for the 16 fixtures `fast_esprit_*`).

**First tier.** The constant is **10**, and in fast ESPRIT on the samples of an analytic function (`fast_esprit_sinc_*`, `fast_esprit_gaussian`) the fit error of the oracle counts as at least **`100·eps`**. The expectation had been a plain constant of 2; the measurement does not support it:

- As stored, the fit error of the port is at most `1.69` times that of the oracle outside the analytic fits (`fast_esprit_complex_n256_c64`, where both errors are `1e-3·eps`, the rounding level; `1.33` for fast ESPRIT on `esprit_noisy_n4096_trial2_f32`), and `3.57` times in `fast_esprit_gaussian_f32`.
- The ratio is not stable under rounding. With the samples perturbed by one unit in the last place (80 trials a fixture) it ranges up to `2.7` outside the analytic fits, and in the analytic fits up to `5.7` (`fast_esprit_gaussian_f32`), `6.2` (`fast_esprit_sinc_n1024_f64`) and `126` (`fast_esprit_sinc_n2048_f64`). A reordering of floating-point operations inside the port moved the stored-sample ratio of `fast_esprit_gaussian_f32` from `1.79` to `3.57`.
- The cause is in the oracle's algorithm, which the port follows: in the analytic fits the conjugate gradient iteration for the weights meets its tolerance `eps` after one step or after two, by a margin within rounding. After two steps the fit error is about `0.6·eps`, after one it is `5·eps` to `240·eps`. The oracle's own fixtures show both outcomes (`0.59·eps` for `fast_esprit_sinc_n2048_f64`, `9.9·eps` for `fast_esprit_sinc_n1024_f64`, `75·eps` for `fast_esprit_gaussian_f64`), so its fit error is no reference below about `100·eps` there. The largest fit error of the port in the perturbed analytic fits is `236·eps`, against a bound of `1000·eps`.

**Second tier.** It holds every fit in double precision except the analytic fits:

| Tier | Fits | Difference of the values on the grid |
| --- | --- | --- |
| 2 | plain ESPRIT in double precision: `esprit_noisy_n<N>_trial<k>_f64` (10), `esprit_complex_n256_c64`, `esprit_complex_noisy_n1024_c64` | at most `3.7e-3·eps` |
| 2 | fast ESPRIT in double precision on noisy or exactly representable sums: the `fast_esprit` results of `esprit_noisy_n<N>_trial<k>_f64` (10), `fast_esprit_complex_n256_c64`, `fast_esprit_complex_noisy_n1024_c64` | at most `1.3e-3·eps` (`3.4e-3·eps` with perturbed samples) |
| 1 only | fast ESPRIT on analytic functions in double precision: `fast_esprit_sinc_n<N>_f64` (5), `fast_esprit_gaussian_f64` | up to `230·eps` with perturbed samples |
| 1 only | every fit in single precision: both results of `esprit_noisy_n<N>_trial<k>_f32` (20), `esprit_complex_n256_c32`, `esprit_complex_noisy_n1024_c32`, `fast_esprit_complex_n256_c32`, `fast_esprit_complex_noisy_n1024_c32`, `fast_esprit_sinc_n<N>_f32` (5), `fast_esprit_gaussian_f32` | `0.1·eps` to `2.5e5·eps` |

- **Plain ESPRIT is reproducible only in double precision.** In single precision the accuracies of the fixtures are at the rounding level of the samples or below it (`eps = 1e-5` for samples of size 900 in `esprit_noisy_*_f32`, where one unit in the last place is `6e-5`), so that `0.1·eps` cannot be met: the port and the oracle differ by thousands of `eps` there, and by `1·eps` to `2·eps` on the two `esprit_complex_*_c32` fixtures.
- The fixtures of Example 2 with a truncated Lanczos subspace (ADR 0003) are in the second tier in double precision: the SVD of the bidiagonal matrix by faer instead of Eigen's Jacobi SVD needs no exception.

## Solvers the oracle does not have

The oracle has no ESPIRA, so there is no fixture for `Espira` (ADR 0011). Such a solver is verified by sums whose Prony roots and weights are known, and by properties that must hold exactly, such as the conjugate symmetry of the roots of real samples, the maximum number of terms, and equal exponents for samples multiplied by a power of two. A few analytic functions are added with a bound on the residual.

- **No fixtures of another implementation.** For real samples `Espira` selects its support points in pairs and tries two degrees in every step (ADR 0012), and for all samples its `eps` has its own meaning (ADR 0011), so its support points would not agree with those of another AAA code. The tables of the paper are not compared either; the signals of its examples are used.
- **`Esprit` and `FastEsprit` are no reference in the tests.** Which solver is better depends on the samples. The comparison belongs to the benchmarks and the documentation.
- **Tolerances.** The exact properties have none. Elsewhere a tolerance is about four times the largest value measured in the implementation, trials with samples moved by one unit in the last place included, as for the fixtures.
- The tests are not called kernel-level or end-to-end cases, as those terms are defined by fixtures.
