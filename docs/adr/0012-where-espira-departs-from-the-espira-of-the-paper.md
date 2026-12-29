# Where `Espira` departs from the ESPIRA of the paper

The paper on ESPIRA (Derevianko, Plonka, Petz, arXiv:2106.15140) selects the support points one at a time, solves for the weights with a Cauchy system in the DFT of the samples, and in ESPIRA-I finds the Prony roots with `z^N = 1` by index sets with thresholds it does not fix. `Espira` (ADR 0011) differs in each of these points, in all variants unless noted, and its documentation says so. "ESPIRA-I" and "ESPIRA-II" stand for the fast variants (ADR 0013) as well. None of this is a departure in the sense of the glossary, as the oracle has no ESPIRA.

**Support points in conjugate pairs, and real arithmetic.** For `f32` and `f64` samples the support points are chosen in pairs `{k, N - k}`, where 0 and `N/2` are their own partners, and both variants compute with a real form of the Loewner matrices. The Prony roots are therefore real or in exact conjugate pairs, without a tolerance or a matching of roots. The scalar type decides: samples of a complex type whose imaginary parts are all zero are treated as complex.

**Two degrees in every step, for real samples.** With `|S|` support points, up to `M + 1` of them (next paragraph), the approximant is computed twice: with the weight vector `w` of the smallest singular value, which gives `|S| - 1` poles, and, from two points on, with the best `w` under `sum_k w_k = 0`, which gives `|S| - 2`. The one with the smaller largest error off the support points is taken, and its error steers the next choice. The last step has a rule of its own: the approximant with `sum_k w_k = 0` is taken whenever it meets `eps`, even if the other has the smaller error. As the selection ends in a step where either meets `eps`, the rule changes the last step only, and it changes the roots of ESPIRA-I only.

**Up to `max_terms + 2` support points, for real samples.** `max_terms = M` bounds the Prony roots strictly. The selection ends at the latest at `M + 1` support points, or at `M + 2` when the last step adds a pair to `M`; for `M + 2` only the approximant with `sum_k w_k = 0` is computed, in the selection of both variants. So ESPIRA-I has at most `M` poles, and no root has to be dropped to meet the maximum. ESPIRA-II cuts the rank of its pencil at `M`. Every negative real root of real samples is split into two terms, as in `Esprit`, and counts once (ADR 0007), so a sum has at most `2 M` terms.

**Weights from the scaled Vandermonde system.** Both variants always take the weights from the dense solve of the crate (ADRs 0004 and 0009), a least-squares solution in the time domain, and not from the Cauchy system.

**No special treatment of roots with `z^N = 1`.** A support point whose weight in the approximant vanishes is itself a pole, so the root is there already, and the dense solve gives its weight. Roots on, near and off the DFT frequencies take the same path.

**No removal of surplus roots**, neither by their residue nor by the size of their terms. The paper leaves the question open. A root is dropped by its growth only (ADR 0009). The infinite eigenvalue that `sum_k w_k = 0` gives the pencil of ESPIRA-I is no root, and is removed by construction.

## Why two degrees

A set of pairs alone has an even size, so that the approximant has an odd number of poles, and for real samples at least one of them is real. If the samples have no such root, it is a surplus root. The difference between the DFT values and the approximant is then large near `z = 1` or `z = -1`, and the selection can take the DFT frequency 0 or `N/2`, away from the signal. With the second degree the number of poles can be even.

## Measurements

On prototypes (issues #115, #118, #119, #120 and #121), before the solver was implemented. Those of the Cauchy system, the residual of 0.8 and the distance from symmetry of `8e-1` come from Rust, on arm64 only and with one degree; all others were made with numpy scripts, in double precision only. The two degrees had not been run in Rust, nor in single precision, when these decisions were made.

Median error of the Prony roots, noise of `1e-3`, `N = 1024`, 20 draws:

| samples | variant | pairs, one degree | pairs, two degrees | one at a time |
|---|---|---|---|---|
| four conjugate pairs | I | `9e-5` | `1e-6` | `1e-6` |
| | II | `6e-5` | `7e-7` | `7e-7` |
| one real root and two pairs | I | `1e-3` | `1e-3` | `9e-5` |
| | II | `5e-4` | `5e-4` | `8e-5` |

`(-0.98)^k + 2 0.9^k` with `N = 64` and `max_terms = 2`, which ESPIRA-I missed with a residual of 0.8 with one degree, is fitted to `2e-15`.

The rule for the last step, ESPIRA-I, `eps = 1e-10` unless given, as Prony roots / residual:

| samples | true number | smaller error | with the rule |
|---|---|---|---|
| constant | 1 | 2 / `4e-16` | 1 / `2e-15` |
| `(-1)^k` | 1 | 2 / `1e-14` | 1 / `2e-14` |
| `1 + 1e-3 cos + 0.9^k` | 4 | 5 / `6e-15` | 4 / `2e-15` |
| sinc, `eps = 1e-6` | - | 12 / `3e-8` | 11 / `2e-6` |
| `x^2 exp(-x^2/2)`, `eps = 1e-6` | - | 9 / `3e-7` | 8 / `9e-6` |

- **Weights.** With the same roots in both, the residual of the dense solve was at most that of the Cauchy system in all 26 cases in double precision, and up to three orders smaller (sinc, ESPIRA-I, 24 terms: `7.2e-14` against `5.7e-11`). The better condition the paper finds for the Cauchy matrix is one over the unscaled Vandermonde matrix: for the Dirichlet kernel (ESPIRA-I, 44 terms) it is infinite unscaled, `2.9e5` scaled, and `4.3e5` for the Cauchy matrix.
- **Roots with `z^N = 1` and near it.** In 13 cases with `N = 64` or 65, real and complex, with modes on a DFT frequency and `1e-3` and `1e-9` off it, the residual of ESPIRA-I is at most `5e-14`.

## Considered options

- **One support point at a time, with the pairs restored in the roots.** Rejected: it needs a rule and a tolerance for the matching, and surplus roots in noise are up to `8e-1` away from symmetry.
- **Leave the symmetry to rounding.** Rejected: the sum keeps an imaginary part of the size of the residual.
- **Always an even number of poles.** Rejected: harmful with an odd number of real roots (ESPIRA-I, one real root and two pairs: `1e-3` becomes `2e-1`).
- **Stop at `M - 1` roots when a pair does not fit, or force 0 or `N/2` as the last support point.** Rejected: the first leaves the miss of `(-0.98)^k + 2 0.9^k`, the second fails when both are taken.
- **The Cauchy system**, in both variants or in one. Rejected on the measurements: it mostly fails for roots with `z^N = 1`, loses `u / |1 - z^N|` near them, for the machine epsilon `u`, and would need a separate treatment of them.
- **The conjugate gradient iteration first, and the dense solve as the fallback.** Rejected: a second path with a tolerance of its own, without a gain in the order of the cost. The dense solve costs `O(N M^2)` once, the selection `O(N M^3)` with a new SVD in every step (`I` and `II`; `O(N M^2 + M^4)` for `FastI` and `FastII`, ADR 0013).
- **The index sets of the paper for the roots with `z^N = 1`.** Rejected: thresholds and a special path for something the poles contain already.
- **Drop small terms and solve again.** Rejected: it helps mainly when `eps` is about the noise, where a larger `eps` does the same, and not at all below it. It would add a second solve and a rule to a reference.
- **The rule of Chebfun and SciPy for spurious poles**, the residue over the distance to the nearest sample point. Rejected: the distance is zero for roots with `z^N = 1`.

## Consequences

- An accepted limit: with an odd number of real roots in noise, pairs can cost about one order in the error of the roots (last rows of the first table). It is documented and not repaired, as accuracy is no acceptance criterion for this solver. (Measured with the finished solver, issue #132: one order is not a general bound. For one real root and two pairs, noise of `1e-3` and `eps = 1e-2`, the median error with pairs was about 10 times that with points chosen one at a time for `N = 1024`, in both variants, and about 7 (I) and 50 (II) times for `N = 4096`. With `eps = 1e-3` and `N = 4096` it was as small as with points chosen one at a time, `3e-4` to `5e-4`, at the price of two or three surplus terms. The decision for pairs is unchanged.)
- In strong noise (0.1) one draw of 20 still lost a root in one of the settings.
- The rule for the last step has a price: the residual comes closer to `eps`, or exceeds it by the factors of ADR 0011 (last rows of the second table).
- Real samples need `2 max_terms + 2 <= n_samples`: with one sample less only 35 to 78 % of random exact sums were fitted, with it all of them. The condition is the same for all four scalars, although complex samples would do with one sample less.
- Step 4 of Algorithm 6 of the paper is misprinted. ESPIRA-II uses the corrected formula, which is no choice of this record but is named in the documentation with the points above.
