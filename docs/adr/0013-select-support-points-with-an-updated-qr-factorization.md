# `FastI` and `FastII` select the support points with an updated QR factorization

`EspiraVariant::I` and `II` compute a new singular value decomposition of the whole Loewner matrix `L` in every step of the greedy selection, and two for real samples. That is `O(N M^3)` for `M` terms and takes 55 to 80 % of the time of a fit for `N >= 1000`. From one step to the next `L` only gains one or two columns and loses the rows of the new support points.

`FastI` and `FastII` solve the same minimization problems with a QR factorization `L = Q G` that is updated from step to step. The cost of the selection is `O(N M^2 + M^4)`. The DFT, the choice of the next support point, `eps`, the roots, the weights and the residual are those of `I` and `II` (ADRs 0011 and 0012).

- **Rows.** The rows of a new support point are set to zero in `Q`, and their part is subtracted from `K = Q^H Q`. With the Cholesky factorization `K = S^H S`, the small matrix `R = S G` has the singular values and the right singular vectors of `L`. Both approximants of ADR 0012 come from the singular value decomposition of `R`, the one with `sum_k w_k = 0` after a reflector.
- **Columns** are added by Gram-Schmidt with reorthogonalization. The computed `Q^H v` of a new column is stored in `K`, not zeros.
- **Rebuild.** `Q` is formed again from the columns of `L` when `1 / (trace(K^-1) - (m - 1))`, for `m` columns, falls below `1e-2`. This is a lower bound of the smallest eigenvalue of `K`, at a cost of `O(m^3)`.
- **Few samples.** From the step on in which `N` is less than three times the number of support points, the singular value decomposition of `L` is used, as in `I` and `II`.
- **Precision.** The precision of the samples throughout, with one method for the four scalars.

All four variants keep the columns `1 / (x_l - x_k)` for the evaluation of the approximant. For `I` and `II` this makes a fit 2 to 10 % faster for `N >= 1000`.

## The accuracy asked for

Against a new singular value decomposition in every step:

1. In each step, for the same support points, `||L w||` exceeds the smallest singular value by at most `10 u ||L||`, for the machine epsilon `u`, in all four scalars. The loss of orthogonality is watched by a measure of its own, `||S^-H (Q^H Q) S^-1 - I||`, as `||L w||` does not show it.
2. For whole fits with the samples moved by one unit in the last place, the median and the 90th percentile of the residual / `eps` are each at most 5 times those of the reference, or at most 2. This is a condition for double precision only, and not where `eps` is raised to `100 u`.

## Measurements

On prototypes (issues #169, #170, #172, #173, #174 and #175), before the implementation, on arm64 and x86-64 (in brackets):

- The largest excess in (1) is 3.8 (3.5) `u ||L||`, and the largest loss of orthogonality 556 (750) `u`. With a rebuild by the smallest pivot of `K` in place of the bound, the loss reached `1.6e17 u`.
- (2) is met in all 2682 cells judged in double precision. In `f32` 2 of 1338 cells are beyond the limits. A new QR factorization in every step has 2 (1), and even the singular value decomposition in `f64` has 4 (5).
- Time of a whole fit, arm64, median for double precision and `N >= 1000`: 2.8 times faster than `I` and `II` with the columns `1 / (x_l - x_k)` kept, and 1.61 times faster than with a new QR factorization in every step (`f64`: 1.44 for ESPIRA-I and 1.29 for ESPIRA-II; `Complex<f64>`: 2.21 and 1.67).

## Considered options

- **A new QR factorization in every step.** Simpler, as it removes no rows. Rejected: it gives up a factor of 1.5 to 4.7 for the larger problems with ESPIRA-I. It is the fallback should the update prove unreliable. The QR factorization without pivoting of faer 0.24 cannot serve for it as it is: it skips columns with a small rest, with an excess of 500 to 7500 `u ||L||`.
- **The smallest pivot of `K` as the criterion for the rebuild.** Rejected: `K` becomes nearly singular while its pivots stay above `1e-2`.
- **The threshold `1e-1`.** Rejected: it lowers the errors, but rebuilds in 8 to 17 % of the steps and not in 1 to 4 %.
- **A Cholesky QR of `Q` as the repair.** Rejected: no clear gain, and it still needs the rebuild.
- **A QR factorization that uses the displacement structure of `L`**, or `R` from `L^H L`. Rejected: none was found that takes fewer operations than the update or is proven accurate for the smallest singular value (issues #176 and #177).
- **Sketching.** Rejected: at most 1.26 times faster for real samples with `N <= 4096`.
- **`f64` inside for single precision samples.** Rejected: 1.2 to 1.6 times slower, more memory, and no clear gain in accuracy. A caller gets nearly the same by converting the samples.
- **A type `FastEspira`, or the faster selection in place of that of `I` and `II`.** See ADR 0011.

## Consequences

- The support points can differ from those of `I` and `II` because of rounding errors.
- For `f32` samples a fit can in rare cases have a much larger residual: for sinc with ESPIRA-I and `eps = 1e-4`, 1000 trials on arm64, the residual / `eps` goes from 0.35 to 0.48 in the median and from 2.6 to 52 at the largest. The documentation advises to convert the samples to `f64` where the accuracy counts.
- `Q` and the columns `1 / (x_l - x_k)` take storage of `N` times the number of support points each.
- The numbers above are those of the prototypes. The documentation of the solver takes its numbers from the finished implementation.
