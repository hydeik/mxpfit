# PROTOTYPE: least-squares solves for the weights on faer

Throwaway prototype for issue #14. Never merged.

Question: how are the two least-squares solves for the weights reproduced
without Eigen's `LeastSquaresConjugateGradient` and `jacobiSvd().solve()`?

## Run

```sh
# oracle data for cases the kernel fixtures do not cover:
c++ -std=c++14 -O3 -DNDEBUG -I ../../cpp/include \
    -I "$(brew --prefix eigen@3)/include/eigen3" -I "$(brew --prefix)/include" \
    probe.cpp -o target/probe_cxx
target/probe_cxx > target/probe.json
cargo run --release            # all candidates against the oracle
cargo run --release -- gramian # the diagonal of the Gramian factorization near the unit circle
cargo run --release -- bench   # run time of the dense candidates (`bench large`: 4096 x 300)
```

## Shape

- `probe.cpp`: runs the oracle on 12 Vandermonde systems per precision that
  leave the easy regime (tight tolerance, an iteration limit of 1, duplicate
  and nearly duplicate roots, roots on and outside the unit circle, roots
  clustered next to 1) and records the conjugate gradient solve, the dense SVD
  solve and the library function separately.
- `src/vandermonde.rs`: the Vandermonde matrix behind faer's `LinOp` /
  `BiLinOp` (work buffer on the `MemStack`), and a port of the structured
  `L D L^H` factorization of its Gramian (`VandermondePreconditioner`).
- `src/solvers.rs`: the candidates.
  - I1: port of Eigen's `least_square_conjugate_gradient`, generic over
    `BiLinOp`, with the Gramian factorization as preconditioner.
  - I0: the same without a preconditioner.
  - I2: `faer::matrix_free::lsmr` without a preconditioner.
  - I3: LSMR with the right preconditioner `L^{-H} D^{-1/2}`.
  - D1: faer's thin SVD, truncated by the rule of Eigen's `SVDBase::rank()`
    (singular values below `n * eps * s_max` are dropped).
  - D2: faer's column-pivoted QR least squares (no truncation).
  - D3: mxpfit's own one-sided Jacobi SVD (`jacobi_svd.hpp`), same truncation.
  - D4: faer's column-pivoted QR, then D3 on the triangular factor (the
    structure of Eigen's `JacobiSVD`). D4c: the same with at most 30 sweeps.
  - D6: faer's column-pivoted QR, then faer's SVD of the triangular factor.
- `src/bin_extra.rs`: the two follow-up experiments (`gramian`, `bench`).
- `src/main.rs`: the harness. `scalar.rs` and `harness.rs` are taken from the
  earlier prototypes by `#[path]`.

The solve always runs in the complex type, also for real samples: the roots
are complex. The four scalars therefore reduce to two code paths.

## Findings (arm64 macOS, Apple clang 21, rustc 1.100.1, Eigen 3.4.1)

`dW`: normwise deviation of the weights from the oracle; `dFit`: deviation of
the fitted values `V w` relative to `|rhs|`; both in units of the machine
epsilon. 8 kernel fixtures and 24 probe cases.

### What the oracle does

- With the Gramian preconditioner the first pass of the conjugate gradient
  iteration already is a solve of the normal equations; every kernel fixture
  stops there (`iterations = 0`).
- In single precision the iteration fails on ordinary inputs (20 random roots
  in the unit disk), and in both precisions for roots on the unit circle
  (a well conditioned system; the factorization of the Gramian divides by
  `conj(1/z) - z`, which is rounding noise there). 9 of the 12 single
  precision probe cases and 6 of the 12 double precision ones end in the
  dense SVD solve. The fallback is a main path, not a corner.
- The branch of `cholesky_vandermonde_gramian` for `conj(z_k) z_k = 1` has two
  defects; see "The diagonal on the unit circle" below.

### Iterative solve

- I1 reproduces the oracle: the same verdict (converged or not) in 31 of 32
  cases and the same iteration count in 30. The exception to the verdict is
  `clustered_noisy` in double precision (condition number `4e16`): the oracle
  gives up after 100 iterations at an error of `3.6e-11`, the port converges
  after 76. Both end at the same residual `1.14e-4`.
- The weights do not agree to `100 eps` and cannot: the iteration stops at the
  tolerance, so the weights are defined only to about `tol * cond`. On the
  fixtures `dW` is up to `7e5` and `dFit` up to `6e3` in double precision
  (`eps = 1e-12`), `1e5` and `2e3` in single precision. Where the system is
  well conditioned (`outside`) the port agrees to 0.7 eps, and where the
  iteration runs to machine accuracy (`disk_tight`, double precision) to
  `dFit = 17`. For the fixture taken from the pipeline (`sinc_n256`, double
  precision) `dFit = 300`, i.e. `0.07 * eps_fit` normwise, which is close to
  the bound `0.1 * eps` of the end-to-end layer.
- I2 (LSMR, no preconditioner) is a different algorithm with a different
  outcome: up to 88 iterations where the oracle needs 0 to 2; it does not
  converge within the limit on `disk` in double precision, where the oracle
  does, and it converges on `unit_circle` and on the single precision `disk`,
  where the oracle falls back. The path taken would differ from the oracle.
- I3 (LSMR with the right preconditioner) needs 1 to 3 iterations where I1
  converges, and also converges on some cases where I1 does not (single
  precision `disk`, 18 to 23 iterations). It is not available when the
  factorization has no positive `D` (11 of 24 probe cases) and brings no gain
  in accuracy over I1.

### Dense solve

- D3 (own Jacobi SVD with Eigen's cut) finds the rank of the oracle in all 24
  cases. `dFit` is at most 16 in single precision and at most 96 in double
  precision, except for `close_pair` and `clustered_noisy` in double precision
  (condition number `9e13` and above), where no candidate does better.
- D1 (faer's SVD with the same cut) finds the rank of the oracle in all 12
  double precision cases but drops one or two more singular values in 6 of the
  12 single precision cases. Measured against the singular values of the same
  matrix computed in double precision, faer's smallest single precision
  singular value is wrong by 100 % (`disk`: condition number `8.5e4`, error
  about `100 eps * s_max`), while Eigen's Jacobi SVD and the own Jacobi SVD
  have it to within about `1300 eps` of itself. The weights then differ by
  `dW = 8e6` (order one) and the fit by `dFit` up to 900.
- D2 (column-pivoted QR, no truncation) is unusable on a rank deficient
  matrix (`duplicate`: `dW = 7e28`), which is where the fallback is needed.

- D4 and D6 find the rank of the oracle in all 24 cases as well. For D6 `dFit`
  is at most 14 in single precision and at most 115 in double precision, with
  the same two exceptions. The column-pivoted QR in front is what restores the
  small singular values: faer's SVD of the triangular factor has them as
  accurately as the Jacobi SVD.

### Run time of the dense solve

Milliseconds for one solve, random roots at radius 0.2 to 0.95 (numerically
rank deficient from `n = 30` on in single precision):

| scalar | `m` | `n` | D1 | D3 | D4 | D6 |
| --- | --- | --- | --- | --- | --- | --- |
| c32 | 256 | 11 | 0.22 | 0.88 | 0.23 | 0.16 |
| c32 | 4096 | 30 | 2.0 | 57 | 2.8 | 2.2 |
| c32 | 4096 | 100 | 13 | 1086 | 53 | 18 |
| c32 | 4096 | 300 | 102 | - | - | 157 |
| c64 | 256 | 11 | 0.06 | 0.32 | 0.08 | 0.05 |
| c64 | 4096 | 30 | 3.7 | 78 | 4.6 | 3.8 |
| c64 | 4096 | 100 | 29 | 2098 | 105 | 34 |
| c64 | 4096 | 300 | 227 | - | - | 290 |

- D3 is 5 to 80 times slower than D1. D4 is within a factor 4 of D1 up to
  `n = 100`. D6 costs 1.0 to 1.5 times D1.
- At `n = 300` D3 and D4 did not finish within minutes. The own Jacobi SVD
  cannot meet its stopping test on a matrix that is rank deficient to working
  precision and runs to its limit of `n (n - 1) / 2` sweeps. With the sweeps
  limited to 30 (D4c) it finishes (0.9 s and 1.4 s) but is not converged and
  finds another rank in double precision (69 against 67, 140 against 117).
- In these runs D1 again finds a smaller rank in single precision (24, 20, 29,
  51) than D3, D4 and D6 (26, 23, 37, 58).

### The diagonal on the unit circle

`cholesky_vandermonde_gramian` implements Algorithm C of Demeure (1989). For
`conj(z_k) z_k = 1` the paper replaces the quotient for `sigma_k^2` by
formula (4.14), `sigma_k^2 = h_kk - sum_{j<k} |b_j(k)|^2 sigma_j^2` with
`h_kk = m`. The oracle differs from the paper in two ways:

1. The sum uses `real(ldlt(k, k))`, which is not yet set, in place of
   `real(ldlt(j, j))` = `sigma_j^2`.
2. The branch is taken only when `|conj(1/z_k) - z_k| < sqrt(min)`
   (`1.5e-154`), i.e. when the difference is exactly zero. For a root next to
   the unit circle the quotient is taken and is rounding noise.

`cargo run --release -- gramian` (8 roots at radius `1 - delta`, 200 rows):

- Oracle formula: the iteration does not converge for `delta <= 1e-7` in
  double precision and `delta <= 1e-5` in single precision (error 0.01 to 1
  after 100 iterations).
- Formula (4.14) with `sigma_j^2`, taken when `|1 - |z_k|^2| < threshold`,
  with `h_kk` the diagonal entry of the Gramian (`m` on the unit circle):
  - threshold `sqrt(eps)`: converges at once on the unit circle, but leaves
    `delta = 1e-7` in double precision unconverged;
  - threshold `cbrt(eps)`: converges at once or after one iteration for every
    `delta` in both precisions;
  - always: the same, and no worse than the quotient away from the unit
    circle in this experiment.
- With the threshold `cbrt(eps)` the weights of all 8 kernel fixtures are
  bit-identical to those with the oracle formula (no root within the
  threshold), and `unit_circle` converges at once in both precisions instead
  of falling back to the SVD solve.

### Not measured

- Run time of the iterative solve.
- The tolerance of the own Jacobi SVD inside the solve was taken as
  `eps * sqrt(n)`.
