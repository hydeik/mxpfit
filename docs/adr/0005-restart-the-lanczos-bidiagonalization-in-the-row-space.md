# Restart the Lanczos bidiagonalization in the row space when the Hankel matrix stops it

The fast ESPRIT method takes the Prony roots from the right Lanczos vectors of the Hankel matrix `H`. Started from a vector `v` with a part outside the row space of `H`, as in the C++ implementation, these vectors span the row space of samples of `M` terms after `M + 1` steps, and the bidiagonalization cannot take more steps than the smaller dimension of `H`. With `window_len = M`, or `M + 1` columns, it ran out of steps, and the fit was returned as an `Ok` that missed the samples (`window_len = 1`: the exponents did not depend on the samples at all), where the plain ESPRIT method fits them (issue #41).

mxpfit runs the bidiagonalization from `v` as before. When it has taken as many steps `k` as `H` has rows or columns, mxpfit restarts it from `H^H u`, scaled to norm one, where `u` is the sum of the `k` left Lanczos vectors, unless the right vectors already span the row space. That is tested when `H` has more columns than rows: they do when the coefficient `beta_k` of the step that would follow meets the stopping test of the bidiagonalization. With as many steps as columns the right vectors span every vector and the fit is always restarted. From a start in the row space the right Lanczos vectors stay there and span it after `M` steps, so `FastEsprit` fits `M` terms with the dimensions `Esprit` needs: `window_len >= M` and `n_samples - window_len + 1 >= M + 1`.

A restart is kept only if it gained what it was made for: if it took all the steps of the matrix again and its right vectors fail the same test, the samples have more terms than the matrix holds to the accuracy `eps`, and the fit is that of the bidiagonalization from `v`, which is computed again.

This is a departure: the oracle cannot check the restarted fits. Every fit whose bidiagonalization takes fewer steps than `H` has rows and columns, and every fit whose restart is not kept, takes the path of the oracle unchanged.

## Considered options

- **Keep it as a documented limit**, the state before. Rejected: a wrong sum returned as an `Ok` weighs more than agreement with the C++ implementation.
- **Refuse the dimensions in `FastEsprit::new`.** Rejected: the number of terms of the samples is not known there, so no bound on `window_len` and `max_terms` separates the fits that fail from those that succeed.
- **Return an error when the bidiagonalization stops at the smaller dimension.** Rejected: it refuses fits that the restart gets right.
- **Always start from `H^H (H v)`.** This was the first decision of issue #41. Rejected after measuring it on 256 samples of `1/(1+x)` and of a Gaussian in double precision, with the maximum error of the fit on the samples:

  | samples, `eps` | start `v` (oracle) | start `H^H (H v)` | the same, keeping the step that reached the accuracy |
  |---|---|---|---|
  | `1/(1+x)`, `1e-6` | 1.5e-6 | 2.6e-6 | 4.2e-7 |
  | `1/(1+x)`, `1e-10` | 2.2e-10 | 2.2e-10 | 1.4e-11 |
  | Gaussian, `1e-8` | 3.5e-9 | 4.6e-8 | 2.8e-8 |
  | Gaussian, `1e-10` | 5.6e-11 | 5.0e-10 | 1.5e-9 |
  | Gaussian, `1e-12` | 1.5e-10 | 1.7e-8 | 1.7e-8 |

  The vector `H^H (H v)` holds the singular vectors of `H` weighted by the squares of its singular values: directions with a singular value below the square root of the working precision, relative to the largest, are lost in the starting vector, and the fits that need them lose up to two digits. The bidiagonalization also meets its accuracy one step earlier, with one term fewer. Keeping the vectors of the step that reached the accuracy repairs the second effect and not the first, and it needs a threshold that tells these vectors from rounding errors, which single precision does not offer (rounding errors of up to `2000 u` were measured against accuracies of `1e-4`).
- **Restart from `H^H (H v)`.** Rejected for the same weighting: four real terms with `window_len = 4` were fitted to `1e-11` in double precision and `5e-3` in single precision, against `1e-14` and `1e-6` with the sum of the left Lanczos vectors, which has a part of the same order along every direction they found.
- **Restart every bidiagonalization that the matrix stopped.** Rejected: with one row more than terms the bidiagonalization from `v` is right at its last step, and the restart made such fits less accurate (four terms, `window_len = 5`: `2e-12` against `3e-15`). Hence the test of `beta_k`.

- **Keep every restart.** Rejected: for samples with noise above `eps` the restart also takes all its steps, and its fit was worse than that from `v` (four terms and noise of `1e-3`, 16 samples, `window_len = 8`, `eps = 1e-8`: `5.5e-3` against `6.1e-4`); with 5 columns for four terms and an `eps` below the rounding errors an `Error::NumericalBreakdown` became an `Ok` with the error `0.29`.

## Consequences

- No fixture changes: the fits the oracle is compared on take fewer steps than their Hankel matrices have rows and columns.
- The test costs one product with the Hankel matrix, a restart a second bidiagonalization of at most `min(window_len, n_samples - window_len + 1) <= max_terms + 5` steps and one more product, and a restart that is not kept a second test and a third bidiagonalization. Neither allocates: the vectors are part of the storage of the solver.
- With the cases of issue #41 the fits are at rounding level in the four scalars (four real terms, `window_len = 4`: `1e-14` in double and `1e-6` in single precision), and the fits tried with `window_len` one above the number of terms, or with samples of full numerical rank and more columns than rows, agree with those before to the digits printed.
- A fit whose restart is kept has another Lanczos rank than before, and may end otherwise: four terms in 5 columns (`window_len = 28` of 32 samples, `eps = 1e-10`) were an `Error::NumericalBreakdown` in the real and an `Ok` with the error `1.8` in the complex scalar, and are fitted to `1e-13`.
- The limit on constant samples at an FFT length stays. Where the Hankel matrix limits the steps a restart may fit them (16 samples with `window_len = 8` and `max_terms = 6`), and may not (16 samples with `window_len = 4` in single precision).
- The test of `beta_k` is made with `max(eps, u^(3/4))`, for the machine epsilon `u`: an `eps` below the rounding errors of the products with `H` could not be met, and the fits of issue #41 with `window_len = M` would be those of the C++ version (four terms, `window_len = 4`, `eps = 1e-16`: `5.9e-3` without the bound, `8e-15` with it).
- With such an `eps` and `M + 1` columns the fit is that of the C++ version, wrong or an `Error::NumericalBreakdown`: the restart takes as many steps as columns and is not kept.
- Samples with more terms than the Hankel matrix holds remain an `Ok` that misses them, as with `Esprit`.
- `FastEsprit::new` and the error table are unchanged.
