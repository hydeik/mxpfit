# Select the Prony roots by their growth, and scale the columns of the dense solve

The fast ESPRIT method kept the Prony roots with `|z| <= 1 + sqrt(eps)`, as the C++ implementation does. What a root outside the unit circle does to a fit depends not on its modulus alone but on its growth `g = |z|^(N-1)`, the factor by which its term grows over the `N` samples. The old bound was wrong on both sides:

- In a short signal it drops modes of the signal. A mode that grows tenfold over 64 samples has `|z| = 1.037` and was discarded for `eps = 1e-4`, and the fit was an `Ok` with the error 0.61.
- In a long signal it keeps roots whose Vandermonde column overflows or dwarfs the others. At `N = 2^18` the square of the column overflows in `f32` from `|z| - 1 = 1.7e-4`, and the fit failed; below that the dense solve dropped the columns that carry the samples and returned rank 6 for 22 terms, with the error 1 (issue #79).

mxpfit keeps or drops a root by its growth alone, and the only bound is the range of the scalar: a root is kept when `g <= 1 / MIN_POSITIVE`, which is `8.5e37` in single and `4.5e307` in double precision, about a quarter of the largest number. The growth is evaluated as `(N-1) ln|z|`, which cannot overflow. One formula serves all four scalars, and `eps` does not enter. A root above the bound is dropped without an error.

The dense solve divides each column of the Vandermonde matrix by its largest modulus `max(1, g)` before the factorization, and the weights by the same factor at the end, so that a growing column no longer hides the others from the truncation of the singular values. Columns that do not grow are unchanged.

`Esprit`, which dropped no root before, uses the same bound and the same dense solve. It keeps splitting every negative real root. The criteria of ADR 0007 stay, `max(1, |z|^(N-1))` included; growing negative real roots that the old bound removed now reach its test. (`Espira`, ADRs 0011 and 0012, uses the same rule for the growth and the same dense solve.)

This is a departure, for all four scalars: the C++ tree is retired and the oracle is not changed.

## Measurements

On a prototype (issue #89; arm64, Apple M4), with the long sums taken pairwise and the preconditioner of ADR 0008.

A growing, a constant and a decaying mode with `eps = 1e-4`, error of the `f32` fit relative to the largest sample; the old bound misses in `f64` as well:

| `N` | growth | `1 + sqrt(eps)` | growth |
|---|---|---|---|
| 64 | 10 | `6.1e-1` | `7.3e-6` |
| 256 | `1e3` | `6.0e-1` | `1.0e-5` |
| 1024 | `1e6` | `6.0e-1` | `8.4e-5` |
| 64, growing negative real root | `1e6` | `8.1e-1` | `5.3e-6` |

The dense solve, forced, `N = 4096`, `f32`:

| growth | columns as they are | scaled |
|---|---|---|
| `1e8` | `1.0` (rank 2 of 6) | `3.4e-4` |
| `1e25` | `Err` | `3.5e-4` |
| `1e35` | `Err` | `2.7e-4` |

In `f64` the solve without the scaling misses as well from a growth of `1e16`.

`Esprit` on undamped modes in noise of `1e-3`, with half the samples as window and `N / 2` as the maximum number of terms:

| | as it was | scaled | scaled, roots above the bound dropped |
|---|---|---|---|
| `N = 200`, `f64` | `1.0` | `1.1e-13` | `1.1e-13` |
| `N = 200`, `f32` | `1.0` | `8.9e-5` | `8.9e-5` |
| `N = 400`, `f32` | `Err` | `Err` | `4.0e-4` |

The probes near the bound used the largest number of single precision, for both scalars, in place of `1 / MIN_POSITIVE`.

## Considered options

- **Keep `1 + sqrt(eps)` and add a bound on the growth.** Rejected: the misses of short signals stay.
- **Keep no root outside the unit circle.** Rejected: it drops undamped modes, which rounding and noise move to either side of the circle. In `f64` 390 of 450 good fits of Example 2 keep a root with `|z| > 1`, with a growth of at most 1.6.
- **A lower bound for the sake of accuracy**, `4e31` in single precision. Rejected: no fit was better for it, and samples with a growth of `1e34` become a miss (0.66 instead of `3.3e-4`).
- **An error for a root above the bound.** Rejected: short noisy fits have spurious roots with a growth of up to `3e56`, and dropping them gives a fit within the noise. Fits that succeed would fail.

## Consequences

- Samples whose own growth exceeds the bound are an `Ok` that misses them, with an error of about 0.5 to 0.9, depending on the other terms. The residual shows it (ADR 0010).
- The bound relies on accurate long sums. With the sums of a long `f32` fit taken naively, rounding errors push roots of the signal outside the unit circle, and the wider bound keeps them; with pairwise sums no harmful spurious root was seen in long signals (none outside for sinc and the Gaussian, a growth of at most about 1.1 for undamped modes in noise from `N = 1024`).
- Noisy fits with a maximum number of terms close to the window get more terms, with a smaller error on the grid: for `N = 200`, a maximum of 100, noise of 0.1 and `eps = 1e-6` in `f32`, 96 terms with the error `4.6e-2` in place of 53 with `9.1e-2`.
- Terms that grow make extrapolation beyond the grid worse. The accuracy of a fit holds on the grid.
- In single precision the iteration overflows from a growth of about `1e20`, which counts as not converged, and the dense solve gives the weights.
