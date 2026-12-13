# Restart the Lanczos bidiagonalization in the row space when the Hankel matrix stops it

The fast ESPRIT method takes the Prony roots from the right Lanczos vectors of the Hankel matrix `H`. Started from a vector `v` with a part outside the row space of `H`, as in the C++ implementation, these vectors span the row space of samples of `M` terms after `M + 1` steps, and the bidiagonalization cannot take more steps than the smaller dimension of `H`. With `window_len = M`, or `M + 1` columns, it ran out of steps, and the fit was returned as an `Ok` that missed the samples (`window_len = 1`: the exponents did not depend on the samples at all), where the plain ESPRIT method fits them (issue #41).

mxpfit runs the bidiagonalization from `v` as before. When it stops at the smaller dimension of `H` without having reached its accuracy, mxpfit repeats it from `H^H (H v)`, scaled to norm one. From a start in the row space the right Lanczos vectors stay there and span it after `M` steps, so `FastEsprit` fits `M` terms with the dimensions `Esprit` needs: `window_len >= M` and `n_samples - window_len + 1 >= M + 1`. This is a departure: the oracle cannot check these fits. Every fit whose bidiagonalization reaches its accuracy, or is stopped by `max_terms + 5`, takes the path of the oracle unchanged.

## Considered options

- **Keep it as a documented limit**, the state before. Rejected: a wrong sum returned as an `Ok` weighs more than agreement with the C++ implementation.
- **Refuse the dimensions in `FastEsprit::new`.** Rejected: the number of terms of the samples is not known there, so no bound on `window_len` and `max_terms` separates the fits that fail from those that succeed.
- **Return an error when the bidiagonalization stops at the smaller dimension.** Rejected: it refuses correct fits of one term fewer, and fits that the restart gets right.
- **Always start from `H^H (H v)`.** This was the first decision of issue #41. Rejected after measuring it on 256 samples of `1/(1+x)` and of a Gaussian in double precision, with the maximum error of the fit on the samples:

  | samples, `eps` | start `v` (oracle) | start `H^H (H v)` | the same, keeping the step that reached the accuracy |
  |---|---|---|---|
  | `1/(1+x)`, `1e-6` | 1.5e-6 | 2.6e-6 | 4.2e-7 |
  | `1/(1+x)`, `1e-10` | 2.2e-10 | 2.2e-10 | 1.4e-11 |
  | Gaussian, `1e-8` | 3.5e-9 | 4.6e-8 | 2.8e-8 |
  | Gaussian, `1e-10` | 5.6e-11 | 5.0e-10 | 1.5e-9 |
  | Gaussian, `1e-12` | 1.5e-10 | 1.7e-8 | 1.7e-8 |

  The projection weights the singular vectors of `H` by the squares of its singular values: directions with a singular value below the square root of the working precision, relative to the largest, are lost in the starting vector, and the fits that need them lose up to two digits. The bidiagonalization also meets its accuracy one step earlier, with one term fewer. Keeping the vectors of the step that reached the accuracy repairs the second effect and not the first, and it needs a threshold that tells these vectors from rounding errors, which single precision does not offer (rounding errors of up to `2000 u` were measured against accuracies of `1e-4`).
- **Start from `H^H u` with a random `u` of length `window_len`.** Loses less (one power of the singular values: Gaussian, `eps = 1e-12`, 1.5e-10 to 6.7e-10 for three vectors `u`), but still one term at the same `eps`, and `set_start_vector` would take a vector of another length.

## Consequences

- No fixture changes: the fits the oracle is compared on reach their accuracy or are stopped by `max_terms + 5`.
- A restarted fit costs a second bidiagonalization of at most `min(window_len, n_samples - window_len + 1) <= max_terms + 5` steps and two more products with the Hankel matrix. It allocates nothing: the two vectors of the projection are part of the storage of the solver.
- A restarted fit is less accurate than `Esprit` when the singular values of `H` are far apart, by the weighting described above: four real terms with `window_len = 4` are fitted in double precision (error `2e-12`) and not in single precision (`5e-3`, against `1e-3` or better for `Esprit`).
- A fit of one term fewer than the smaller dimension, which the bidiagonalization from `v` got right at its last step, is repeated as well; its Lanczos rank is then the number of terms, one less than before.
- The limit on constant samples at an FFT length stays, for Hankel matrices of more than `max_terms + 5` rows and columns: there the bidiagonalization is stopped by `max_terms + 5`, not by the matrix.
- Samples with more terms than the Hankel matrix holds remain an `Ok` that misses them, as with `Esprit`.
- `FastEsprit::new` and the error table are unchanged.
