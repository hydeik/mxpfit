# Factorize the Gramian of single precision fits in double precision, and give the iteration up after 5 iterations

The conjugate gradient iteration for the weights is preconditioned with the `L D L^H` factorization of the Gramian (ADR 0004). The factorization takes its entries from `z^N` and `1 - |z|^2`. For Prony roots within about `1/N` of the unit circle both lose their digits in single precision, and the factorization is rounding noise, with negative and absurd entries in `D`, although the Vandermonde matrix is well conditioned (a condition number of `4e3` in the case diagnosed). At `N = 2^18` the fits of the sinc function then took up to 49 iterations, or ran to the limit of `max(100, 5n)` iterations for `n` terms before the dense solve took over (issue #79).

mxpfit factorizes the Gramian of `f32` and `Complex<f32>` fits in `f64`, at every size. The Prony roots are widened to `f64`, the factorization runs in `f64`, and `L` and `D` are rounded to the scalar of the fit. The triangular solves and the iteration stay in that scalar. `f64` and `Complex<f64>` fits keep their factorization: the defect is there in principle, but of the size `N u` (`5e-10` at `N = 2^22`, for the machine epsilon `u`), and would bite at about `N = 1e14`.

The iteration gives up after 5 iterations, whatever the number of terms and for all four scalars, and the dense solve follows.

- The threshold `cbrt(eps)` of ADR 0004 keeps its form. Its `eps` is that of the precision the factorization runs in, so it is `6e-6` for single precision fits too.
- A diagonal entry that is not positive is not detected. A value that is not finite already counts as an iteration that did not converge.

The long sums of a fit (the norms of the Lanczos vectors and the inner products of the spectral matrix) stay in the scalar of the fit, in contrast: they lose their digits by the order of summation, which pairwise summation repairs, whereas no summation recovers the digits lost in `z^N` and `1 - |z|^2`. (`Espira`, ADR 0011, computes in single precision throughout for single precision samples. Only constants of the grid, which do not depend on the samples, are computed in `f64` and rounded.)

This is a departure: the C++ tree is retired and the oracle, which keeps the defect, is not changed. No fixture is large enough to check the repair.

## Why 5 iterations

An iteration that converges late converges to a poor fit, because its error estimate is that of the normal equations. Measured on about 1490 random systems per scalar, many of them ill conditioned, as the residual of the converged iteration over that of the dense solve:

| iterations | `Complex<f32>`, factorized in `f64`: median, above 10 | `Complex<f64>`: median, above 10 |
|---|---|---|
| 0 | 1.0, 71 of 1338 | 1.0, 47 of 1346 |
| 1 to 3 | 2 to 4.5, 11 of 68 | 1.0, 2 of 75 |
| 4 to 5 | 12, 8 of 14 | 1.2, 0 of 4 |
| 6 and more | 8 to 16, 10 of 20 | 6 to 50, 15 of 28 |

Without the limit the better factorization would do harm: on the fixture `close_pair_c32` the iteration then converges after 98 iterations with the residual `1.5e-1`, where the dense solve gives `5.6e-4`.

The dense solve is not what made the fits slow. At `N = 2^18` with 22 terms it takes 56 ms, about 8 iterations; the 110 iterations that failed before it took 737 ms.

## Considered options

Measured on a prototype (issue #88; arm64, Apple M4), with the long sums taken pairwise. The sinc function in `f32`, `N = 2^18`, `eps = 1e-4`, 8 starting vectors; the variants ran side by side, so the times are rough:

| | iterations | dense solve | time | largest error |
|---|---|---|---|---|
| factorization in `f32` | 3 to 49 | 4 of 8 | 80 to 880 ms | `7.1e-5` |
| `f32`, diagonal preconditioner if an entry is bad | 3 to 68 | none | 84 to 507 ms | `6.0e-4` |
| `f32`, bad entries replaced by a small positive one | 3 to 9 | 5 of 8 | 80 to 890 ms | `7.1e-5` |
| **factorization in `f64`** | 1 | none | 69 to 91 ms | `7.1e-5` |

- **Repair the diagonal, or fall back to a diagonal preconditioner.** Rejected by the table: the iteration stays slow or less accurate.
- **Detect a bad diagonal and go to the dense solve at once.** Rejected: it predicts failure badly (with the `f32` factorization 184 of 243 random systems with a bad entry converged), and a hopeless iteration now costs 5 iterations at most.
- **`f64` only from some size on.** Rejected: the factorization takes 10 to 30 µs, negligible at every size, and the boundary would be one more branch.
- **Solve with the factors in `f64` as well.** Rejected: iteration counts and errors did not change.
- **The threshold of single precision, `4.9e-3`, in the `f64` factorization.** Not needed: the same iteration counts and errors.
- **A limit that grows with the number of terms**, `n/3` for the cost of the dense solve. Rejected: it is faster for many terms, but lets the poor late convergence through.

## Consequences

- 326 single precision fits (sinc, a Gaussian and Example 2, `N` from 64 to `2^20`) take at most 2 iterations, without a dense solve. 312 double precision fits take none.
- With the default starting vector the sinc fit at `N = 2^18` goes from 393 to 71 ms in `f32` and from 337 to 144 ms in `Complex<f32>`; Example 2 stays at 27 ms.
- A system of many terms that needs 6 iterations or more becomes slower. The dense solve costs 21 to 33 iterations for 100 terms and 36 to 52 for 200.
- The limit does not cure an iteration that converges at once to a poor fit, about 5 % of the random systems. None of the fits of sinc, the Gaussian and Example 2 was seen to suffer from it; the residual of the fit shows it (ADR 0010).
- The path of the weights solve on `close_pair_c32` no longer follows the oracle and is not compared; the dense solve still is.
- The weights solve does not branch on the precision of the scalar: every factorization runs and is stored in double precision, and the triangular solves round the factors to the scalar of the fit, which changes nothing in a double precision fit.
