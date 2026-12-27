# Report the residual of every fit, and return an error only when there is no finite sum

An `f32` fit of a long signal is less accurate than the `f64` fit, also with every known defect of the arithmetic repaired (pairwise sums, ADRs 0008 and 0009), and most bad fits are an `Ok` that nothing marks. No bound on the size of the samples separates the good fits from the bad, and no threshold on the error does either: what is acceptable depends on the noise in the samples, which only the caller knows. An `f32` fit of a long signal therefore promises no accuracy, and the fit says how good it is instead.

**Every fit of `FastEsprit` reports its residual**, as `residual: f64` in `FastEspritFitInfo`, for all four scalars:

- It is `max_k |f_k - fit_k| / max_k |f_k|` on the grid, of the sum returned, computed in the scalar of the fit.
- It is 0 for samples that are all zero, 1 for the empty sum of samples that are not (`eps >= 1`, for one), and `f64::INFINITY` when it is not finite.
- A miss stays an `Ok`. There is no flag, and the solver does not act on the residual. The test of ADR 0007 stays as it is.
- The function `fast_esprit` reports nothing. Its documentation names `FastEsprit` for a caller who needs the residual.
- `Esprit` reports the residual too, as `residual` in `EspritFitInfo`, and so does `Espira` (ADR 0011), as `residual` in `EspiraFitInfo`. (At first `Esprit` reported nothing; added in issue #141, which also renamed the type of `FastEsprit`, once named as if it were for all solvers, to `FastEspritFitInfo`.)

**A fit of finite samples returns an `Err` only when no finite sum could be formed**, never because the fit is poor. This holds for `FastEsprit` and `Esprit`.

- `NoConvergence { stage: Weights }` is left for a singular value decomposition in the dense solve that does not converge. This is not expected for finite samples, and not guaranteed against, the decomposition being iterative. No starting vector is promised an `Ok`.
- `NumericalBreakdown` means that an exponent or a weight is not finite, so that there is no sum to return. An `Ok` with an infinite residual means that the sum is finite and its values overflow on the grid.
- The second fit of ADR 0007 whose weights overflow stays an `Err`. The first fit is not returned in its place, also now that its residual could be reported: it is known to miss the samples, and the caller can avoid the overflow.
- `Error` names causes only. What to do is said under `# Errors` of each `fit`. It does not advise another starting vector: nothing measured shows that this helps.

This is a change of the interface. The oracle is no model for it: it returns zero weights without an error.

## The errors that are left

| cause | example | error | advice |
|---|---|---|---|
| the spectral matrix does not exist, the last row of the basis having norm one | too few columns (`window_len = N`); samples concentrated in the last one | `NumericalBreakdown { PronyRoots }` | a shorter window, which gives more columns; look at the end of the samples |
| a Prony root is exactly zero | `[1, 0, 0]` | none any more; it was `NumericalBreakdown { PronyRoots }` | repaired (issue #95): a root with `\|z\| < MIN_POSITIVE` of the scalar is replaced by its `EPSILON` before the weights are solved for, unless the spectral matrix does not exist (the row above) |
| a weight leaves the range of the scalar as it is scaled back or shifted by `x0` | samples close to the largest number, a large `x0` | `NumericalBreakdown { Weights }` | smaller samples, `x0` close to the grid, or `f64` |
| samples close to the largest number, in `Esprit` | `1e38 * 0.9^k` in `f32` | none any more; it was `NoConvergence { PronyRoots }` | repaired (issue #96): `Esprit` scales its samples by a power of two as `FastEsprit` does; its `eps` stays absolute, for the samples as they are given |

## Measurements

On prototypes (issues #90 and #92; arm64, Apple M4), with pairwise sums and ADRs 0008 and 0009 in place.

Error relative to the largest sample at `N = 2^14` / `2^16` / `2^18`; for Example 2 the median of 6 draws of the noise (`f64`: 3):

| | `f32` | `f32`, roots in `f64` | `f64` |
|---|---|---|---|
| Gaussian, `eps = 1e-5` | `1.4e-4` / `1.7e-4` / `1.1e-3` | `7.2e-5` / `1.4e-4` / `5.5e-4` | `2.7e-5` / `3.0e-5` / `3.6e-5` |
| Example 2, `eps = 1e-5` | `5.5e-3` / `1.3e-2` / `2.6e-2` | `5.6e-3` / `1.2e-2` / `3.5e-2` | `4.8e-3` / `4.8e-3` / `4.7e-3` |
| sinc, `eps = 1e-4` | `8.6e-5` / `2.0e-5` / `2.5e-5` | `8.4e-5` / `1.8e-5` / `2.5e-5` | `8.5e-5` / `1.8e-5` / `2.5e-5` |

- 216000 fits of short samples (14 families, `N` from 2 to 512, all four scalars, both methods) had no `NoConvergence { Weights }`, and no `Ok` with an infinite residual among those of `FastEsprit`.
- 150 `f32` fits of long samples (`N = 2^18` and `2^20`, random starting vectors) had no `Err` and no dense solve.

## Considered options

- **Compute the spectral matrix and its eigenvalues in `f64` for `f32` fits.** Rejected: a gain for the real Gaussian only, still about 15 times above the `f64` fit at `2^18`, for one more branch on the scalar and more workspace.
- **A flag or an `Err` for a miss.** Rejected: the residual of a good fit of noisy samples (`5e-3` for Example 2) exceeds the threshold of ADR 0007 (`1e-3` at `eps = 1e-5`).
- **The residual on demand.** Rejected: a bad fit would stay unmarked for a caller who does not ask.
- **`FastEspritFitInfo<R>`, with the residual in the real scalar.** Rejected: it changes the type of every use of `last_fit`.
- **A dense solve when the residual is large.** Rejected: no fit of the examples needs it, and noisy samples would trigger it every time.

## Consequences

- `FastEspritFitInfo` loses `Eq` and keeps `PartialEq`, formally a breaking change.
- The cost is one residual per fit: 3 to 18 % from `N = 2^15` on, mostly below 10 % (sinc in `f32` at `2^18`: 69.7 to 73.9 ms). The residual that ADR 0007 takes of the first fit serves when that fit is returned.
- The residual carries rounding errors itself in `f32`. It mostly agrees with the true one within a few percent, but was seen up to 2.8 times too small, and up to 5.4 times too small for sums whose roots were computed in `f64`, the option rejected above. It tells a miss from a fit; it is not a bound on the error.
- The residual is relative to the largest sample, where the test of ADR 0007 is absolute on samples scaled by a power of two, the largest of which lies between 1 and 2. Its threshold `100 tol` is a reported residual between `50 tol` and `100 tol`.
- The documentation names no size up to which an `f32` fit can be relied on. It gives measured examples, and recommends `f64` for `N` above about `2^14` or `eps` below `1e-4`.
- `Esprit` could report its residual later without a break, and does since issue #141.
