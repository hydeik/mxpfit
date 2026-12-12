# PROTOTYPE: least-squares solves for the weights on faer

Throwaway prototype for issue #14. Never merged.

Question: how are the two least-squares solves for the weights reproduced
without Eigen's `LeastSquaresConjugateGradient` and `jacobiSvd().solve()`?

## Run

```sh
# oracle data for cases the kernel fixtures do not cover:
c++ -std=c++14 -O3 -DNDEBUG -I ../../include \
    -I "$(brew --prefix eigen@3)/include/eigen3" -I "$(brew --prefix)/include" \
    probe.cpp -o target/probe_cxx
target/probe_cxx > target/probe.json
cargo run --release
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
- `cholesky_vandermonde_gramian` reads `ldlt(k, k)` before it is set, in its
  branch for `|conj(1/z) - z| < sqrt(min)`. The branch needs a denominator
  below `1.5e-154` (`1.1e-19` in single precision) and was not reached by any
  case; the prototype reads zero there.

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

### Not measured

- Run time. The systems are small (`n` terms, at most a few hundred).
- The tolerance of the own Jacobi SVD inside the solve was taken as
  `eps * sqrt(n)`.
