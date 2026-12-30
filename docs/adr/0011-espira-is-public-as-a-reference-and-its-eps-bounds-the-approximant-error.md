# `Espira` is public as a reference, and its `eps` bounds the approximant error

ESPIRA (Derevianko, Plonka, Petz, "From ESPRIT to ESPIRA", arXiv:2106.15140) takes the DFT of the samples, selects support points greedily with the AAA algorithm, and gets the Prony roots from the poles of the approximant (ESPIRA-I) or from a pencil of Loewner matrices (ESPIRA-II). It was measured next to `Esprit` and `FastEsprit` in the hope of a better accuracy, fewer terms, or better parameters from noisy samples. The measurements do not support it as a better solver than `FastEsprit`.

mxpfit makes both variants public all the same, as the plain method that the faster variants `FastI` and `FastII` (ADR 0013) are compared with, as `Esprit` is for `FastEsprit`. `FastEsprit` stays the recommended solver, and the documentation says so. Accuracy and speed are measured and documented, but are no acceptance criterion.

**One type, `Espira`, with the variant named by the caller**, `Espira::new(n_samples, max_terms, variant)` with `EspiraVariant::I`, `II`, `FastI` or `FastII`:

- The variants share the DFT, the choice of the next support point and the stopping rule of the greedy selection, the Loewner matrix and the signature of a fit. They differ in how the selection computes the weights of the approximant and in how they obtain the Prony roots. The variant is an argument of the constructor and not of `fit`, since the buffers can depend on it.
- There is no default, and `EspiraVariant` has no `Default`. The measurements favor neither `I` nor `II` throughout, and a default would read as a recommendation.
- The four variants combine two choices: how the support points are selected, by a singular value decomposition in every step (`I`, `II`) or by an updated QR factorization (`FastI`, `FastII`, ADR 0013), and how the Prony roots follow from them. In addition, `FastII` computes the roots of ESPIRA-II from a reduced pencil (ADR 0013). `I` and `II` are the plain reference, `FastI` and `FastII` those to use when ESPIRA is wanted. (First decided otherwise: the fast version was to be a type `FastEspira`. Revised in issue #171, as the DFT, the meaning of `eps`, the roots, the weights and `EspiraFitInfo` are shared, and a type of its own would repeat the interface, its documentation and its tests.)
- `EspiraVariant` is `#[non_exhaustive]`.

**`eps` means the same in all variants: a bound on the approximant error.** The greedy selection stops when the approximant error is at most `eps`. One type for all variants rests on this: otherwise the value of an argument would change the meaning of `eps`.

- `eps` is relative to the size of the samples, as in `FastEsprit`, and `eps >= 1` gives the empty sum.
- It does not bound the residual of the fit, and the documentation says so.
- An `eps` below `100 u`, for the machine epsilon `u` of the scalar, is raised to `100 u` without an error: `2.2e-14` in double, `1.2e-5` in single precision.
- ESPIRA-II does not use `eps` a second time. The rank of its Loewner matrix `[L(0), L(1)]` is cut at the rounding errors only, `2m u` times the largest singular value for `m` support points. The rank is at most `m - 1`, and at most `max_terms`.
- A selection that ends without reaching `eps` gives the fit it has, as an `Ok`. `EspiraFitInfo` reports it as `capped`, next to the approximant error and the residual.
- There is no guard against noise. With `eps` below the noise the selection runs to the maximum number of terms or close to it. The documentation advises an `eps` clearly above the noise, ten times for example, or a smaller `max_terms`.

## Measurements

On prototypes (issues #115, #117 and #121), before the solver was implemented. Those of the first two were made in Rust, on arm64 only and without the two degrees of ADR 0012; the comparison of the rank bounds was made with a numpy script in double precision. The two degrees had not been run in Rust when these decisions were made.

`Espira` next to the other solvers:

- **Terms.** In double precision both variants need as many terms as `FastEsprit` or one to three more, for six of seven functions. The exception is the Dirichlet kernel with support points selected one at a time, where ESPIRA-II needs about four fewer. (Measured with the finished solver, issue #132: with complex samples this depends on how near-ties between the frequencies `k` and `N - k` are broken. Over 15 rules for that choice the median advantage of ESPIRA-II was 4, 3, 2 and 0 terms for residuals of `1e-3`, `1e-5`, `1e-7` and `1e-9`. The recommendation of `FastEsprit` is unchanged.)
- **Surplus roots.** The residual of ESPIRA-I mostly stays small with them (sinc: `3e-15`, `FastEsprit` `2e-13`); that of ESPIRA-II grows.
- **Noise.** ESPIRA-II, `Esprit` and `FastEsprit` are on a par, and ESPIRA-I is a little worse.
- **Time.** `FastEsprit` is 3 to 18 times faster than the prototype of ESPIRA-I, and ESPIRA-II takes 1.15 to 1.35 times the time of ESPIRA-I.

Largest ratio of the residual of the fit to `eps`, over six functions:

| | `FastEsprit` | I | II, rank cut at `eps` | II, rank cut at rounding errors |
|---|---|---|---|---|
| `f64`, `eps` from `1e-4` to `1e-10` | 4.7 | 22 | 69 | 17 |
| `f32`, `eps` from `1e-2` to `1e-4` | 3.7 | 22 | 35 | 16 |

Terms / residual in `f64` at `eps = 1e-16`, by the lower bound of `eps`, with the rank of ESPIRA-II cut at rounding errors:

| | none | `10 u` | `100 u` | `u^(3/4)` |
|---|---|---|---|---|
| I, sinc | 47 / `2.7e-15` | 29 / `4.1e-15` | 25 / `5.5e-15` | 21 / `5.7e-13` |
| I, `H0(1+x)` | 24 / `1.2e-14` | 20 / `2.4e-14` | 18 / `1.6e-13` | 15 / `4.8e-11` |
| II, sinc | 16 / `4.3e-6` | 18 / `1.3e-7` | 21 / `1.5e-10` | 21 / `6.3e-13` |
| II, complex Gaussian | 19 / `1.9e-4` | 21 / `1.9e-7` | 21 / `2.3e-10` | 19 / `2.0e-11` |

A numpy script gave `2e-3` with 22 terms for the last row at `eps = 1e-14`, which the lower bound raises to `100 u` (issue #120). The cause is not established.

Terms / residual of ESPIRA-II by the bound on its rank, three of the cases that differ by more than rounding:

| samples | `eps` | `m - 1` | number of poles of the approximant |
|---|---|---|---|
| sinc | `1e-6` | 12 / `1e-8` | 11 / `6e-7` |
| `x^2 exp(-x^2/2)` | `1e-12` | 15 / `3e-13` | 14 / `7e-12` |
| `1/(1+t)` | `1e-4` | 3 / `5e-6` | 2 / `6e-4` |

## Considered options

- **Two types, one for each variant.** Rejected: they would repeat `fit`, `fit_unchecked` and their documentation, and with the variant as a value the same code compares both, which suits a reference.
- **Descriptive names for the variants**, such as `MatrixPencil`. Rejected: the poles of ESPIRA-I come from a pencil as well, and the numbers of the paper lead directly to the literature.
- **The stopping rules of the paper**, an absolute bound on the error of the approximant for ESPIRA-I and one relative to the largest singular value for ESPIRA-II. Rejected: two meanings in one type, and an absolute bound depends on the scale of the samples.
- **A stopping rule on the singular values for both variants.** Rejected: the selection stops far too early in single precision.
- **Cut the rank of ESPIRA-II at `eps` as well.** Rejected by the first table: it was the reason for the larger residuals of ESPIRA-II.
- **`u^(3/4)` as the lower bound of `eps`**, as in the restart of `FastEsprit`. Rejected: it costs ESPIRA-I two orders in the residual or more in double precision (second table).
- **An error for an `eps` below the rounding errors.** Rejected: neither `FastEsprit` nor `Esprit` returns one.
- **Bound the rank of ESPIRA-II by the number of poles of the approximant.** For real samples that number can be `m - 2` (ADR 0012). Rejected: it saves at most one term and costs one to two orders in the residual.
- **A test for stagnation in noise.** Rejected: it is an open question in the literature, and would complicate the reference for the fast variants.
- **The faster selection in place of that of `I` and `II`.** Rejected: it removes the plain reference from the public interface.
- **The method of the selection as an argument of its own.** Rejected: it puts a numerical detail into the interface.

## Consequences

- The residual can exceed `eps` by the factors of the table, and that of ESPIRA-II by more when `eps` is close to the rounding errors. A caller who needs a bound looks at `residual`.
- For real samples the two variants can differ by one term, because of the bound `m - 1`.
- With `eps` below the noise the error stays at the level of the noise (about `8e-4` for noise of `1e-3`), but surplus roots of ESPIRA-I can have a growth of up to `3e61`. The sum serves on the grid only.
- The numbers above are those of the prototypes. The documentation of the solver takes its numbers from the finished implementation, measured afresh.
