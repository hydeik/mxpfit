# PROTOTYPE (#115): ESPIRA-I and ESPIRA-II next to Esprit and FastEsprit

Throwaway. Produced by `cargo run --release --example proto_espira <section>` (arm64 macOS, Apple M4 Pro, one thread per fit), faer 0.24.4. The prototype is `src/proto_espira.rs`.

Labels: `I` poles of the rational function, `II` Loewner pencil with the corrected step 4; `V` weights from the scaled dense solve of the crate, `C` from the Cauchy system; `pairs` support points in conjugate pairs with real arithmetic, `single` one at a time in complex arithmetic (for complex samples the two are the same); `+M` that many support points beyond `M + 1`. `Esprit` and `FastEsprit` have the window `N / 2`. The residual is that of the glossary, evaluated in double precision. For a given number of terms, `Esprit` and `FastEsprit` get an `eps` below the rounding errors.

## Findings

1. **No fewer terms.** For six of the seven functions ESPIRA needs as many terms as `FastEsprit` or more, mostly one or two and at most three, at every residual down to `1e-11`, in double precision with `V` and `M + 1` support points. The exception is the Dirichlet kernel with `single` (`M` in steps of 4): ESPIRA-II needs 36, 36 and 40 terms for the residuals `1e-3`, `1e-5` and `1e-7`, `FastEsprit` 40, 40 and 44; ESPIRA-I needs 32, 36 and 48. With `pairs` that advantage is gone. The paper compares with the windows 10 (`1/(1+t)`) and 250 (Bessel) and with weights from an unscaled Vandermonde matrix; neither applies to the crate.
2. **A lower floor for `I, V`.** Past the point of convergence ESPIRA-I mostly keeps improving: sinc `3e-15` to `8e-15` for 30 to 48 terms, where `FastEsprit` stays at `2e-13`; the complex Gaussian `3e-14` against `2e-11`. For `x^2 exp(-x^2/2)` there is no such gain. ESPIRA-II gets worse with surplus terms, up to `1e-5` and `6e-3`.
3. **Noise: on a par, not better.** For the signal of examples 5.4 and 5.5, ESPIRA-II, `Esprit` and `FastEsprit` agree within a factor of about 1.5 in the median errors, and ESPIRA-I is a little worse. The errors of ESPIRA-II are those the paper prints; it is the matrix pencil method, their opponent, that fails there, and the paper has no ESPRIT in this comparison. In two of the tables ESPIRA with `M + 1` support points lost a root in at least one draw of ten; `Esprit` and `FastEsprit` never did.
4. **Pairs cost accuracy when there are only `M + 1` support points.** Four real pairs in noise of `1e-3`, `N = 1024`: error of the roots `1e-4` with `pairs`, `1e-6` with `single` and `8e-7` with `Esprit`; in noise of 0.5 most draws lose a root. With `2M + 1` support points ESPIRA-II is back at `1e-6`, though one draw still fails in strong noise, and with `5M + 1` none does. ESPIRA-I has no such remedy, as its number of support points is that of its terms. For `N = 200` pairs were better than single. Why is not established.
5. **Surplus support points hurt approximation.** With `+M`, ESPIRA-II stalls at `6e-7` for sinc and at `1e-3` for the complex Gaussian. What helps in noise is harmful there.
6. **Weights: the scaled dense solve is never worse by more than a rounding error, and often much better.** The Cauchy system fails for roots with `z^N = 1` and loses `eps / |1 - z^N|` near them, as expected, and stalls at `1e-12` to `1e-6` for rank deficient sets of roots. For the Dirichlet kernel the advantage of the Cauchy matrix in the paper is one over the *unscaled* Vandermonde matrix: condition `4e5` against infinity for `M = 44`. With the columns scaled (ADR 0009) it is `3e5`, and both routes give the same residual.
7. **Roots with `z^N = 1`** come out of both variants with the dense solve, on the grid and `1e-1` to `1e-9` off it, in all four scalars, without index sets or thresholds. For real samples ESPIRA-I then can carry a surplus term (3 terms for `1 + 0.9^k`).
8. **Conjugate symmetry.** With `single`, the roots of the approximations of real functions miss it by `2e-3` to `6e-2`, surplus roots in noise by up to `8e-1`, and the sum has an imaginary part as large as the residual. With `pairs` and real arithmetic it is exact. For even `M` ESPIRA-I needs the index 0 or `N / 2`: where it found none free it gave one term too few, and missed (`(-0.98)^k + 2 0.9^k`, `N = 64`, residual 0.8, both indices taken). ESPIRA-II is not affected.
9. **Tolerance.** Neither rule bounds the residual. In double precision, for `tol` from `1e-4` to `1e-10`, the residual of the fit is up to 22 times `tol` for ESPIRA-I and 70 times for ESPIRA-II with the rule on the residual of the approximant, and up to 150 times with the rule on the singular values; for `FastEsprit` it is at most 5 times. In single precision the rule on the singular values stops far too early (Bessel: 2 to 4 terms from `1e-2` to `1e-6`).
10. **A tolerance below the noise** (noise `1e-3`, `tol` from `1e-4` down): the selection runs to the maximum number of terms or close to it, as with `Esprit`, except that the rule on the singular values stops at 17 of 40 for `tol = 1e-4`. The error stays at the level of the noise with the scaled dense solve, but ESPIRA-I has roots with a growth of up to `3e61`. For `tol` at or above the noise both variants find the five roots, except that `tol = 1e-1` is too coarse for three of the four ESPIRA rows.
11. **Single precision.** ESPIRA-I reaches `1e-6` to `1e-5` with more terms than `FastEsprit`. ESPIRA-II stalls between `1e-5` and `1e-4`.
12. **Time.** `FastEsprit` is 3 to 18 times faster than the prototype of ESPIRA-I, more so for more terms; `Esprit` is slower than it from `N = 1024` on. ESPIRA-II takes about 1.15 to 1.35 times the time of ESPIRA-I. Real arithmetic saves a factor of 2 to 4 over complex. The prototype allocates afresh; the SVDs dominate.

## What the implementation runs into

- **faer 0.24.4 cannot give the poles of ESPIRA-I for real samples.** `gevd_real` returns wrong eigenvalues whenever there is a complex pair: in 200 random pencils for each order from 2 to 8, all with a pair were wrong (by up to 80 %) and all without were right, against `eig(B^-1 A)` and against `gevd_cplx`. The high-level `generalized_eigen` also panics, since `gevd_scratch` does not count the storage of the eigenvectors. The prototype deflates the pencil to order `|S| - 1` and takes `eig(B^-1 A)`; `B` is singular in a degenerate case (constant samples), where it falls back to `gevd_cplx`.
- `gevd_cplx` in place of `eig(B^-1 A)` gives the same number of terms, except for the Dirichlet kernel, where it fails (`PROTO_POLES=qz`).
- ESPIRA-II needs only the SVD and the eigenvalue solvers the crate uses already.

## Not established

- Whether another selection in pairs avoids finding 4, and its cause.
- The behavior on x86-64; other noise levels, windows of `Esprit` other than `N / 2`; samples whose roots are clustered *and* noisy beyond those here.
- The noise tables have 10 or 20 draws.

## On the way: a miss of `Esprit` in single precision

`Esprit::<f32>` returns one term with the residual 0.61, as an `Ok`, for `x^2 exp(-x^2/2)` on `[0, 20)` with `N = 256` or 512 and the window `N / 2`. `f64`, `FastEsprit::<f32>`, windows of `N / 4`, and `N <= 200` are right, and so is the same fit with the samples below `1e-19` (`N = 256`) or `1e-9` (`N = 512`) set to zero. It is in the released code, not in the prototype (`cargo run --release --example proto_espira_esprit_f32`). The rows of `Esprit` for this function in single precision below show it.

## Exact samples of the paper (N here is the number of samples, 2N there)

### Example 5.1, c64

| N | solver | residual | e(z) | e(w) | with tol 1e-13: terms | residual | e(z) |
|---|---|---|---|---|---|---|---|
| 60 | Esprit | 1.9e-14 | 3.0e-15 | 6.5e-14 | 6 | 1.9e-14 | 3.0e-15 |
| 60 | FastEsprit | 1.1e-14 | 1.6e-15 | 1.5e-14 | 7 | 1.6e-14 | 7.0e-16 |
| 60 | I, V | 1.8e-14 | 1.4e-15 | 3.1e-14 | 6 | 1.8e-14 | 1.4e-15 |
| 60 | I, C | 1.8e-14 | 1.4e-15 | 2.7e-14 | 6 | 1.8e-14 | 1.4e-15 |
| 60 | II, V | 1.3e-14 | 1.1e-15 | 1.6e-14 | 6 | 1.3e-14 | 1.1e-15 |
| 60 | II, C | 1.3e-14 | 1.1e-15 | 1.6e-14 | 6 | 1.3e-14 | 1.1e-15 |
| 100 | Esprit | 3.6e-14 | 2.4e-15 | 7.5e-14 | 6 | 3.6e-14 | 2.4e-15 |
| 100 | FastEsprit | 5.0e-14 | 2.4e-15 | 7.6e-14 | 7 | 1.7e-14 | 1.1e-15 |
| 100 | I, V | 1.6e-14 | 1.0e-15 | 2.7e-14 | 6 | 1.6e-14 | 1.0e-15 |
| 100 | I, C | 1.5e-14 | 1.0e-15 | 2.9e-14 | 6 | 1.5e-14 | 1.0e-15 |
| 100 | II, V | 2.5e-14 | 1.7e-15 | 4.9e-14 | 6 | 2.5e-14 | 1.7e-15 |
| 100 | II, C | 2.4e-14 | 1.7e-15 | 5.1e-14 | 6 | 2.4e-14 | 1.7e-15 |

### Example 5.2, c64

| N | solver | residual | e(z) | e(w) | with tol 1e-13: terms | residual | e(z) |
|---|---|---|---|---|---|---|---|
| 20 | Esprit | 2.6e-14 | 4.7e-6 | 4.8e-3 | 6 | 2.6e-14 | 4.7e-6 |
| 20 | FastEsprit | 9.5e-15 | 1.3e-5 | 1.3e-2 | 7 | 9.8e-15 | 5.3e-6 |
| 20 | I, V | 3.9e-15 | 2.9e-5 | 3.0e-2 | 6 | 3.9e-15 | 2.9e-5 |
| 20 | I, C | 2.8e-12 | 2.9e-5 | 3.0e-2 | 6 | 2.8e-12 | 2.9e-5 |
| 20 | II, V | 4.5e-14 | 5.0e-6 | 5.1e-3 | 6 | 4.5e-14 | 5.0e-6 |
| 20 | II, C | 1.4e-12 | 5.0e-6 | 5.1e-3 | 6 | 1.4e-12 | 5.0e-6 |
| 40 | Esprit | 6.3e-15 | 5.1e-9 | 5.2e-6 | 6 | 6.3e-15 | 5.1e-9 |
| 40 | FastEsprit | 8.5e-15 | 2.3e-9 | 2.3e-6 | 7 | 5.2e-15 | 3.5e-9 |
| 40 | I, V | 9.4e-15 | 5.3e-9 | 5.4e-6 | 6 | 9.4e-15 | 5.3e-9 |
| 40 | I, C | 1.5e-13 | 5.3e-9 | 5.4e-6 | 6 | 1.5e-13 | 5.3e-9 |
| 40 | II, V | 3.1e-14 | 3.0e-9 | 3.0e-6 | 6 | 3.1e-14 | 3.0e-9 |
| 40 | II, C | 5.0e-14 | 3.0e-9 | 3.0e-6 | 6 | 5.0e-14 | 3.0e-9 |
| 60 | Esprit | 2.2e-14 | 1.2e-10 | 1.3e-7 | 6 | 2.2e-14 | 1.2e-10 |
| 60 | FastEsprit | 1.0e-14 | 9.3e-11 | 9.5e-8 | 7 | 8.9e-14 | 9.6e-11 |
| 60 | I, V | 1.0e-14 | 4.8e-11 | 4.8e-8 | 6 | 1.0e-14 | 4.8e-11 |
| 60 | I, C | 2.0e-14 | 4.8e-11 | 4.8e-8 | 6 | 2.0e-14 | 4.8e-11 |
| 60 | II, V | 1.6e-14 | 7.3e-11 | 7.5e-8 | 6 | 1.6e-14 | 7.3e-11 |
| 60 | II, C | 4.2e-14 | 7.3e-11 | 7.5e-8 | 6 | 4.2e-14 | 7.3e-11 |

### Example 5.3, c64

| N | solver | residual | e(z) | e(w) | with tol 1e-13: terms | residual | e(z) |
|---|---|---|---|---|---|---|---|
| 800 | Esprit | 1.0e-12 | 3.9e-5 | 1.6e-2 | 20 | 7.2e-13 | 9.6e-6 |
| 800 | FastEsprit | 1.8e-13 | 6.8e-6 | 2.6e-3 | 7 | 1.4e-12 | 6.8e-6 |
| 800 | I, V | 4.2e-14 | 2.2e-6 | 8.7e-4 | 6 | 4.2e-14 | 2.2e-6 |
| 800 | I, C | 1.2e-10 | 2.2e-6 | 8.8e-4 | 6 | 1.2e-10 | 2.2e-6 |
| 800 | II, V | 1.5e-13 | 6.4e-6 | 2.6e-3 | 5 | 2.4e-12 | 6.1e-4 |
| 800 | II, C | 4.4e-12 | 6.4e-6 | 2.6e-3 | 5 | 2.6e-12 | 6.1e-4 |
| 1000 | Esprit | 6.1e-13 | 2.8e-6 | 1.2e-3 | 20 | 7.2e-13 | 9.9e-7 |
| 1000 | FastEsprit | 1.2e-13 | 4.4e-7 | 1.9e-4 | 7 | 1.6e-12 | 4.4e-7 |
| 1000 | I, V | 1.0e-13 | 1.7e-7 | 7.0e-5 | 6 | 1.0e-13 | 1.7e-7 |
| 1000 | I, C | 8.2e-12 | 1.7e-7 | 7.0e-5 | 6 | 8.2e-12 | 1.7e-7 |
| 1000 | II, V | 8.9e-13 | 1.2e-6 | 5.1e-4 | 6 | 8.9e-13 | 1.2e-6 |
| 1000 | II, C | 1.1e-11 | 1.2e-6 | 5.1e-4 | 6 | 1.1e-11 | 1.2e-6 |
| 1200 | Esprit | 9.9e-13 | 4.3e-7 | 2.1e-4 | 20 | 4.2e-13 | 1.0e-7 |
| 1200 | FastEsprit | 6.3e-14 | 8.1e-8 | 3.6e-5 | 7 | 7.0e-13 | 8.2e-8 |
| 1200 | I, V | 8.6e-14 | 1.5e-7 | 6.7e-5 | 6 | 8.6e-14 | 1.5e-7 |
| 1200 | I, C | 3.6e-13 | 1.5e-7 | 6.7e-5 | 6 | 3.6e-13 | 1.5e-7 |
| 1200 | II, V | 6.5e-13 | 3.9e-8 | 1.6e-5 | 6 | 6.5e-13 | 3.9e-8 |
| 1200 | II, C | 1.1e-11 | 3.9e-8 | 1.6e-5 | 6 | 1.1e-11 | 3.9e-8 |

### Example 5.1, c32

| N | solver | residual | e(z) | e(w) | with tol 1e-5: terms | residual | e(z) |
|---|---|---|---|---|---|---|---|
| 60 | Esprit | 1.0e-5 | 9.6e-7 | 2.4e-5 | 6 | 1.0e-5 | 9.6e-7 |
| 60 | FastEsprit | 7.1e-6 | 1.1e-6 | 1.6e-5 | 7 | 4.2e-6 | 5.5e-7 |
| 60 | I, V | 3.7e-6 | 6.6e-7 | 6.6e-6 | 6 | 3.7e-6 | 6.6e-7 |
| 60 | I, C | 5.2e-6 | 6.6e-7 | 7.4e-6 | 6 | 5.2e-6 | 6.6e-7 |
| 60 | II, V | 7.7e-6 | 1.1e-6 | 1.9e-5 | 6 | 7.7e-6 | 1.1e-6 |
| 60 | II, C | 8.6e-6 | 1.1e-6 | 2.0e-5 | 6 | 8.6e-6 | 1.1e-6 |
| 100 | Esprit | 1.2e-5 | 8.1e-7 | 2.4e-5 | 6 | 1.2e-5 | 8.1e-7 |
| 100 | FastEsprit | 5.8e-6 | 4.3e-7 | 1.3e-5 | 7 | 7.8e-6 | 5.4e-7 |
| 100 | I, V | 7.5e-6 | 4.3e-7 | 1.5e-5 | 6 | 7.5e-6 | 4.3e-7 |
| 100 | I, C | 7.7e-6 | 4.3e-7 | 1.5e-5 | 6 | 7.7e-6 | 4.3e-7 |
| 100 | II, V | 5.9e-6 | 5.3e-7 | 1.1e-5 | 6 | 5.9e-6 | 5.3e-7 |
| 100 | II, C | 6.1e-6 | 5.3e-7 | 1.1e-5 | 6 | 6.1e-6 | 5.3e-7 |

### Example 5.2, c32

| N | solver | residual | e(z) | e(w) | with tol 1e-5: terms | residual | e(z) |
|---|---|---|---|---|---|---|---|
| 20 | Esprit | 7.2e-7 | 1.1e-2 | 7.9e-1 | 4 | 6.7e-7 | 1.1e-2 |
| 20 | FastEsprit | 1.1e-6 | 1.1e-2 | 7.9e-1 | 5 | 1.4e-6 | 1.1e-2 |
| 20 | I, V | 5.1e-7 | 1.2e-2 | 7.1e-1 | 4 | 4.7e-7 | 1.1e-2 |
| 20 | I, C | 7.0e-5 | 1.2e-2 | 7.2e-1 | 4 | 1.4e-6 | 1.1e-2 |
| 20 | II, V | 1.5e-5 | 1.1e-2 | 7.8e-1 | 4 | 2.0e-6 | 1.1e-2 |
| 20 | II, C | 1.7e-5 | 1.1e-2 | 7.8e-1 | 4 | 2.2e-6 | 1.1e-2 |
| 60 | Esprit | 4.6e-6 | 6.6e-3 | 6.7e-1 | 5 | 1.0e-5 | 6.4e-3 |
| 60 | FastEsprit | 4.4e-6 | 4.1e-3 | 6.7e-1 | 6 | 5.9e-6 | 6.7e-3 |
| 60 | I, V | 2.7e-6 | 7.5e-3 | 7.1e-1 | 5 | 1.9e-6 | 5.5e-3 |
| 60 | I, C | 9.7e-6 | 7.5e-3 | 7.1e-1 | 5 | 9.5e-6 | 5.5e-3 |
| 60 | II, V | 8.2e-5 | 5.2e-3 | 6.7e-1 | 5 | 6.9e-6 | 4.9e-3 |
| 60 | II, C | 8.5e-5 | 5.2e-3 | 6.7e-1 | 5 | 9.8e-6 | 4.9e-3 |

### Real: one real root and two pairs, f64

| N | solver | residual | e(z) | e(w) | with tol 1e-13: terms | residual | e(z) |
|---|---|---|---|---|---|---|---|
| 64 | Esprit | 5.8e-15 | 6.0e-16 | 8.0e-15 | 5 | 5.8e-15 | 6.0e-16 |
| 64 | FastEsprit | 7.6e-15 | 6.8e-16 | 8.3e-15 | 5 | 6.4e-15 | 4.7e-16 |
| 64 | I, V | 6.3e-15 | 5.6e-16 | 4.9e-15 | 5 | 6.3e-15 | 5.6e-16 |
| 64 | I, C | 7.2e-15 | 5.6e-16 | 4.8e-15 | 5 | 7.2e-15 | 5.6e-16 |
| 64 | II, V | 1.9e-14 | 1.4e-15 | 1.2e-14 | 5 | 1.9e-14 | 1.4e-15 |
| 64 | II, C | 1.8e-14 | 1.4e-15 | 1.3e-14 | 5 | 1.8e-14 | 1.4e-15 |
| 129 | Esprit | 1.3e-14 | 7.1e-16 | 1.4e-14 | 5 | 1.3e-14 | 7.1e-16 |
| 129 | FastEsprit | 1.3e-14 | 6.8e-16 | 1.4e-14 | 5 | 1.2e-14 | 6.9e-16 |
| 129 | I, V | 2.8e-14 | 1.1e-15 | 2.1e-14 | 5 | 2.8e-14 | 1.1e-15 |
| 129 | I, C | 2.6e-14 | 1.1e-15 | 2.0e-14 | 5 | 2.6e-14 | 1.1e-15 |
| 129 | II, V | 1.6e-14 | 8.1e-16 | 1.5e-14 | 5 | 1.6e-14 | 8.1e-16 |
| 129 | II, C | 1.7e-14 | 8.1e-16 | 1.5e-14 | 5 | 1.7e-14 | 8.1e-16 |

### Real: one real root and two pairs, f32

| N | solver | residual | e(z) | e(w) | with tol 1e-5: terms | residual | e(z) |
|---|---|---|---|---|---|---|---|
| 64 | Esprit | 2.8e-6 | 4.1e-7 | 3.5e-6 | 5 | 2.8e-6 | 4.1e-7 |
| 64 | FastEsprit | 4.8e-6 | 4.1e-7 | 3.9e-6 | 5 | 4.0e-6 | 4.3e-7 |
| 64 | I, V | 4.2e-6 | 8.8e-7 | 7.7e-6 | 5 | 4.2e-6 | 8.8e-7 |
| 64 | I, C | 4.2e-6 | 8.8e-7 | 8.2e-6 | 5 | 4.2e-6 | 8.8e-7 |
| 64 | II, V | 7.4e-6 | 6.7e-7 | 9.5e-6 | 5 | 7.4e-6 | 6.7e-7 |
| 64 | II, C | 7.7e-6 | 6.7e-7 | 1.1e-5 | 5 | 7.7e-6 | 6.7e-7 |
| 129 | Esprit | 4.6e-6 | 3.0e-7 | 5.9e-6 | 5 | 4.6e-6 | 3.0e-7 |
| 129 | FastEsprit | 4.6e-6 | 2.1e-7 | 4.1e-6 | 5 | 5.7e-6 | 3.1e-7 |
| 129 | I, V | 7.7e-6 | 3.6e-7 | 7.3e-6 | 5 | 7.7e-6 | 3.6e-7 |
| 129 | I, C | 7.3e-6 | 3.6e-7 | 6.1e-6 | 5 | 7.3e-6 | 3.6e-7 |
| 129 | II, V | 9.4e-6 | 3.6e-7 | 7.5e-6 | 5 | 9.4e-6 | 3.6e-7 |
| 129 | II, C | 8.6e-6 | 3.6e-7 | 6.7e-6 | 5 | 8.6e-6 | 3.6e-7 |

## Approximation, double precision

### 1/(1+t), N = 120

Residual (largest error at 4 points per spacing), by terms M

| M | Esprit | FastEsprit | I, V, pairs | I, C, pairs | II, V, pairs | II, V, pairs, +M | I, V, single | II, V, single |
|---|---|---|---|---|---|---|---|---|
| 2 | 2.6e-4 (2.6e-4) | 2.6e-4 (2.6e-4) | 3.3e-2 (3.3e-2) | 3.3e-2 (3.3e-2) | 3.3e-4 (3.3e-4) | 6.2e-4 (6.2e-4) | 4.2e-4 (4.2e-4) | 4.5e-4 (4.5e-4) |
| 4 | 3.0e-8 (3.0e-8) | 3.0e-8 (3.0e-8) | 4.0e-6 (4.0e-6) | 4.0e-6 (4.0e-6) | 2.0e-8 (2.0e-8) | 5.3e-8 (5.3e-8) | 5.2e-8 (5.2e-8) | 5.0e-8 (5.0e-8) |
| 6 | 1.4e-12 (1.4e-12) | 1.4e-12 (1.4e-12) | 5.6e-10 (5.6e-10) | 5.6e-10 (5.6e-10) | 1.6e-12 (1.6e-12) | 2.6e-10 (2.6e-10) | 5.6e-12 (5.6e-12) | 3.8e-12 (3.8e-12) |
| 8 | 9.2e-14 (9.2e-14) | 1.8e-14 (1.8e-14) | 5.9e-14 (5.9e-14) | 2.6e-12 (2.6e-12) | 6.5e-13 (6.5e-13) | 7.1e-12 (7.1e-12) | 2.4e-14 (2.4e-14) | 1.6e-12 (1.6e-12) |
| 10 | 1.8e-15 (2.1e-15) | 1.7e-14 (1.7e-14) | 3.6e-15 (3.6e-15) | 7.5e-12 (8.5e-12) | 2.1e-13 (2.1e-13) | 3.1e-11 (3.2e-11) | 1.3e-14 (1.3e-14) | 1.8e-11 (1.8e-11) |
| 12 | 1.3e-14 (1.4e-13) | 2.8e-15 (9.5e-14) | 4.9e-15 (5.2e-15) | 1.7e-10 (1.7e-10) | 4.5e-7 (8.3e-7) | 3.0e-12 (3.0e-12) | 3.9e-15 (3.9e-15) | 1.4e-6 (3.4e-6) |

Fewest terms with the residual at most

| | Esprit | FastEsprit | I, V, pairs | I, C, pairs | II, V, pairs | II, V, pairs, +M | I, V, single | II, V, single |
|---|---|---|---|---|---|---|---|---|
| 1e-3 | 2 | 2 | 3 | 3 | 2 | 2 | 2 | 2 |
| 1e-5 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| 1e-7 | 4 | 4 | 5 | 5 | 4 | 4 | 4 | 4 |
| 1e-9 | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 |
| 1e-11 | 6 | 6 | 7 | 7 | 6 | 8 | 6 | 6 |
| 1e-12 | 7 | 7 | 7 | - | 7 | - | 7 | 7 |
| 1e-13 | 7 | 7 | 7 | - | 9 | - | 7 | - |

### J0(100 pi t), N = 1030

Residual (largest error at 4 points per spacing), by terms M

| M | Esprit | FastEsprit | I, V, pairs | I, C, pairs | II, V, pairs | II, V, pairs, +M | I, V, single | II, V, single |
|---|---|---|---|---|---|---|---|---|
| 6 | 2.1e-2 (2.1e-2) | 2.1e-2 (2.1e-2) | 1.0e-1 (1.0e-1) | 1.0e-1 (1.0e-1) | 1.1e-1 (1.1e-1) | 5.6e-2 (5.6e-2) | 1.0e-1 (1.0e-1) | 1.1e-1 (1.1e-1) |
| 12 | 7.1e-5 (7.1e-5) | 7.1e-5 (7.1e-5) | 5.5e-4 (5.5e-4) | 5.5e-4 (5.5e-4) | 8.5e-4 (8.5e-4) | 1.7e-4 (1.8e-4) | 5.3e-4 (5.3e-4) | 7.9e-4 (7.9e-4) |
| 18 | 1.7e-7 (2.4e-7) | 1.7e-7 (2.4e-7) | 1.6e-6 (2.0e-6) | 1.6e-6 (2.0e-6) | 3.3e-7 (3.4e-7) | 1.8e-6 (1.8e-6) | 7.0e-7 (1.2e-6) | 1.4e-6 (2.1e-6) |
| 24 | 2.5e-10 (7.6e-10) | 2.5e-10 (7.6e-10) | 6.6e-9 (1.7e-8) | 6.6e-9 (1.7e-8) | 4.7e-10 (7.2e-10) | 2.7e-8 (2.8e-8) | 5.0e-9 (1.3e-8) | 3.2e-9 (7.9e-9) |
| 30 | 2.6e-13 (2.1e-12) | 2.7e-13 (2.1e-12) | 9.0e-13 (4.8e-12) | 4.6e-11 (8.1e-11) | 1.5e-12 (1.5e-12) | 1.1e-10 (1.1e-10) | 2.6e-12 (1.5e-11) | 1.5e-12 (7.9e-12) |
| 36 | 3.3e-13 (3.3e-13) | 1.2e-14 (2.6e-14) | 6.4e-15 (5.4e-14) | 3.0e-10 (5.9e-10) | 4.0e-12 (4.0e-12) | 2.0e-11 (2.0e-11) | 4.3e-14 (2.2e-13) | 7.5e-12 (7.5e-12) |
| 42 | 3.2e-13 (3.3e-13) | 1.5e-14 (5.2e-14) | 2.3e-14 (3.8e-12) | 6.5e-10 (9.3e-9) | 1.8e-11 (1.8e-11) | 2.9e-11 (3.0e-11) | 1.0e-14 (4.3e-13) | 5.5e-10 (8.2e-10) |
| 48 | 3.2e-13 (3.3e-13) | 2.1e-14 (4.9e-12) | 1.9e-14 (8.1e-12) | 4.6e-10 (1.0e-8) | 1.4e-9 (2.0e-9) | 5.4e-11 (5.4e-11) | 4.6e-15 (7.3e-14) | 2.3e-10 (1.6e-9) |

Fewest terms with the residual at most

| | Esprit | FastEsprit | I, V, pairs | I, C, pairs | II, V, pairs | II, V, pairs, +M | I, V, single | II, V, single |
|---|---|---|---|---|---|---|---|---|
| 1e-3 | 10 | 10 | 11 | 11 | 12 | 11 | 12 | 12 |
| 1e-5 | 14 | 14 | 15 | 15 | 16 | 16 | 16 | 17 |
| 1e-7 | 19 | 19 | 21 | 21 | 20 | 22 | 21 | 21 |
| 1e-9 | 23 | 23 | 25 | 25 | 24 | 29 | 25 | 25 |
| 1e-11 | 27 | 27 | 29 | - | 29 | 32 | 30 | 29 |
| 1e-12 | 29 | 29 | 29 | - | 31 | - | 32 | 31 |
| 1e-13 | - | 31 | 33 | - | - | - | 33 | - |

### sinc, N = 1024

Residual (largest error at 4 points per spacing), by terms M

| M | Esprit | FastEsprit | I, V, pairs | I, C, pairs | II, V, pairs | II, V, pairs, +M | I, V, single | II, V, single |
|---|---|---|---|---|---|---|---|---|
| 6 | 2.9e-3 (2.9e-3) | 2.9e-3 (2.9e-3) | 3.1e-2 (3.1e-2) | 3.1e-2 (3.1e-2) | 2.9e-3 (2.9e-3) | 5.1e-3 (5.1e-3) | 1.1e-2 (1.1e-2) | 1.2e-2 (1.2e-2) |
| 12 | 9.1e-7 (9.1e-7) | 9.1e-7 (9.1e-7) | 3.7e-5 (3.7e-5) | 3.7e-5 (3.7e-5) | 1.4e-6 (1.4e-6) | 3.2e-6 (3.2e-6) | 1.3e-5 (1.3e-5) | 1.7e-5 (1.7e-5) |
| 18 | 6.6e-11 (6.6e-11) | 6.6e-11 (6.6e-11) | 6.9e-10 (6.9e-10) | 6.9e-10 (6.9e-10) | 1.1e-10 (1.1e-10) | 5.7e-7 (5.7e-7) | 9.9e-10 (9.9e-10) | 1.2e-9 (1.2e-9) |
| 24 | 1.3e-13 (2.4e-13) | 2.2e-13 (2.2e-13) | 7.2e-14 (7.2e-14) | 5.7e-11 (5.7e-11) | 6.8e-11 (6.8e-11) | 5.9e-6 (5.9e-6) | 1.2e-14 (1.2e-14) | 1.2e-9 (1.2e-9) |
| 30 | 2.5e-11 (1.1e-10) | 2.4e-13 (2.4e-13) | 4.1e-15 (4.1e-15) | 4.5e-12 (4.5e-12) | 1.3e-7 (1.3e-7) | 6.9e-6 (1.7e-5) | 3.2e-15 (3.5e-15) | 1.3e-7 (1.3e-7) |
| 36 | 4.0e-9 (4.4e-5) | 2.0e-13 (1.3e-12) | 4.1e-15 (4.1e-15) | 8.1e-13 (8.1e-13) | 3.2e-5 (4.1e-4) | 5.2e-6 (1.2e-4) | 3.5e-15 (3.5e-15) | 1.2e-5 (8.0e-5) |
| 42 | 1.7e-8 (3.0e-3) | 1.8e-13 (4.3e-9) | 8.3e-15 (8.3e-15) | 3.2e-12 (3.2e-12) | 2.2e-5 (3.6e-3) | 1.6e-6 (3.6e-4) | 3.5e-15 (3.5e-15) | 3.5e-6 (4.0e-5) |
| 48 | 2.4e-4 (8.5e-2) | 1.7e-13 (1.3e-5) | 2.7e-15 (2.7e-15) | 4.8e-13 (4.8e-13) | 3.2e-5 (1.1e-2) | 4.0e-5 (8.7e-1) | 2.2e-15 (2.2e-15) | 1.3e-5 (4.3e-3) |

Fewest terms with the residual at most

| | Esprit | FastEsprit | I, V, pairs | I, C, pairs | II, V, pairs | II, V, pairs, +M | I, V, single | II, V, single |
|---|---|---|---|---|---|---|---|---|
| 1e-3 | 7 | 7 | 9 | 9 | 8 | 8 | 9 | 9 |
| 1e-5 | 11 | 11 | 13 | 13 | 12 | 12 | 13 | 13 |
| 1e-7 | 14 | 14 | 15 | 15 | 15 | - | 16 | 16 |
| 1e-9 | 17 | 17 | 17 | 17 | 17 | - | 18 | 19 |
| 1e-11 | 20 | 20 | 21 | 29 | 20 | - | 20 | 21 |
| 1e-12 | 21 | 21 | 21 | 35 | 21 | - | 22 | - |
| 1e-13 | 22 | 22 | 23 | - | - | - | 23 | - |

### x^2 exp(-x^2/2), N = 256

Residual (largest error at 4 points per spacing), by terms M

| M | Esprit | FastEsprit | I, V, pairs | I, C, pairs | II, V, pairs | II, V, pairs, +M | I, V, single | II, V, single |
|---|---|---|---|---|---|---|---|---|
| 4 | 5.0e-3 (5.1e-3) | 5.0e-3 (5.1e-3) | 1.6e-2 (1.6e-2) | 1.6e-2 (1.6e-2) | 4.6e-3 (4.9e-3) | 8.4e-3 (8.4e-3) | 2.0e-2 (2.0e-2) | 6.1e-3 (6.1e-3) |
| 8 | 1.5e-6 (2.7e-6) | 1.5e-6 (2.7e-6) | 4.8e-5 (5.8e-5) | 4.8e-5 (5.8e-5) | 3.2e-6 (3.2e-6) | 2.5e-6 (4.9e-6) | 3.9e-6 (7.2e-6) | 5.7e-6 (8.6e-6) |
| 12 | 2.8e-10 (2.4e-9) | 2.8e-10 (2.4e-9) | 1.5e-8 (6.3e-8) | 1.5e-8 (6.3e-8) | 1.0e-9 (4.3e-9) | 5.0e-10 (3.8e-9) | 6.0e-10 (4.4e-9) | 5.8e-10 (3.7e-9) |
| 16 | 5.8e-13 (3.9e-12) | 8.5e-13 (5.1e-12) | 1.6e-12 (6.0e-11) | 8.6e-11 (2.3e-10) | 1.1e-12 (7.8e-12) | 1.1e-12 (4.7e-12) | 1.6e-12 (1.2e-11) | 8.4e-13 (7.7e-12) |
| 20 | 4.9e-12 (4.9e-12) | 1.9e-11 (4.6e-11) | 2.5e-12 (2.5e-12) | 6.7e-9 (4.1e-8) | 1.3e-12 (1.4e-12) | 2.3e-12 (2.2e-11) | 3.7e-12 (3.7e-12) | 3.0e-12 (1.7e-11) |
| 24 | 1.6e-10 (1.6e-10) | 4.5e-12 (1.4e-11) | 1.3e-12 (2.4e-12) | 9.1e-9 (5.4e-8) | 4.6e-12 (3.6e-10) | 7.0e-12 (2.1e-11) | 4.1e-12 (4.2e-12) | 3.2e-11 (3.2e-11) |
| 28 | 1.3e-9 (1.3e-9) | 6.2e-12 (4.8e-9) | 1.6e-12 (1.6e-12) | 5.8e-8 (4.4e-7) | 2.8e-12 (4.5e-10) | 8.7e-11 (8.7e-11) | 1.5e-12 (1.9e-12) | 8.9e-13 (8.6e-10) |
| 32 | 1.5e-9 (1.5e-9) | 3.6e-12 (3.8e-10) | 3.6e-11 (3.6e-11) | 4.0e-6 (4.0e-6) | 8.0e-10 (8.0e-10) | 3.5e-10 (7.0e-10) | 9.6e-13 (2.4e-12) | 1.4e-8 (1.4e-8) |

Fewest terms with the residual at most

| | Esprit | FastEsprit | I, V, pairs | I, C, pairs | II, V, pairs | II, V, pairs, +M | I, V, single | II, V, single |
|---|---|---|---|---|---|---|---|---|
| 1e-3 | 5 | 5 | 7 | 7 | 6 | 6 | 6 | 6 |
| 1e-5 | 8 | 8 | 9 | 9 | 8 | 8 | 8 | 8 |
| 1e-7 | 10 | 10 | 11 | 11 | 10 | 10 | 11 | 10 |
| 1e-9 | 12 | 12 | 13 | 13 | 13 | 12 | 12 | 12 |
| 1e-11 | 14 | 14 | 15 | - | 14 | 15 | 14 | 14 |
| 1e-12 | 15 | 15 | 29 | - | 15 | 21 | 32 | 15 |
| 1e-13 | - | - | - | - | - | - | - | - |

### H0(1+x), complex, N = 1024

Residual (largest error at 4 points per spacing), by terms M

| M | Esprit | FastEsprit | I, V, pairs | I, C, pairs | II, V, pairs | II, V, pairs, +M |
|---|---|---|---|---|---|---|
| 3 | 2.3e-2 (2.3e-2) | 2.3e-2 (2.3e-2) | 4.2e-2 (4.2e-2) | 4.2e-2 (4.2e-2) | 4.0e-2 (4.0e-2) | 3.2e-2 (3.2e-2) |
| 6 | 9.2e-5 (9.2e-5) | 9.2e-5 (9.2e-5) | 2.0e-4 (2.0e-4) | 2.0e-4 (2.0e-4) | 7.9e-5 (7.9e-5) | 2.2e-4 (2.2e-4) |
| 9 | 4.2e-7 (4.2e-7) | 4.2e-7 (4.2e-7) | 1.0e-6 (1.1e-6) | 1.0e-6 (1.1e-6) | 1.2e-6 (1.2e-6) | 1.1e-6 (1.1e-6) |
| 12 | 1.5e-9 (2.9e-9) | 1.5e-9 (2.9e-9) | 2.8e-9 (4.7e-9) | 2.8e-9 (4.7e-9) | 4.3e-9 (5.7e-9) | 1.1e-7 (1.1e-7) |
| 15 | 7.1e-12 (2.7e-11) | 7.1e-12 (2.7e-11) | 4.8e-11 (1.2e-10) | 4.8e-11 (1.2e-10) | 3.7e-11 (9.4e-11) | 3.9e-9 (3.9e-9) |
| 18 | 6.9e-13 (6.9e-13) | 1.2e-13 (4.1e-13) | 1.6e-13 (1.1e-12) | 2.7e-11 (5.0e-11) | 1.2e-11 (1.2e-11) | 3.0e-9 (3.0e-9) |
| 21 | 6.8e-13 (1.7e-10) | 5.0e-13 (7.3e-13) | 2.0e-14 (2.3e-13) | 1.2e-8 (1.2e-8) | 2.5e-7 (2.5e-7) | 3.2e-8 (3.2e-8) |
| 24 | 7.6e-13 (6.3e-9) | 5.2e-13 (2.0e-12) | 1.2e-14 (1.1e-13) | 2.0e-8 (2.0e-8) | 1.5e-9 (1.5e-9) | 3.4e-8 (3.5e-8) |

Fewest terms with the residual at most

| | Esprit | FastEsprit | I, V, pairs | I, C, pairs | II, V, pairs | II, V, pairs, +M |
|---|---|---|---|---|---|---|
| 1e-3 | 5 | 5 | 6 | 6 | 6 | 6 |
| 1e-5 | 8 | 8 | 9 | 9 | 8 | 8 |
| 1e-7 | 10 | 10 | 11 | 11 | 11 | 13 |
| 1e-9 | 13 | 13 | 13 | 13 | 14 | - |
| 1e-11 | 15 | 15 | 16 | - | 16 | - |
| 1e-12 | 17 | 17 | 18 | - | - | - |
| 1e-13 | - | - | 19 | - | - | - |

### exp(-x^2/2+1.3ix), complex, N = 256

Residual (largest error at 4 points per spacing), by terms M

| M | Esprit | FastEsprit | I, V, pairs | I, C, pairs | II, V, pairs | II, V, pairs, +M |
|---|---|---|---|---|---|---|
| 4 | 1.1e-1 (1.1e-1) | 1.1e-1 (1.1e-1) | 4.1e-1 (4.1e-1) | 4.1e-1 (4.1e-1) | 1.4e-1 (1.4e-1) | 1.2e-1 (1.2e-1) |
| 8 | 1.0e-3 (1.0e-3) | 1.0e-3 (1.0e-3) | 6.3e-3 (6.3e-3) | 6.3e-3 (6.3e-3) | 2.9e-3 (2.9e-3) | 2.1e-3 (2.1e-3) |
| 12 | 1.6e-6 (1.6e-6) | 1.6e-6 (1.6e-6) | 5.3e-6 (5.4e-6) | 5.3e-6 (5.4e-6) | 5.8e-6 (6.1e-6) | 1.9e-2 (1.9e-2) |
| 16 | 1.0e-9 (1.2e-9) | 1.0e-9 (1.2e-9) | 8.2e-9 (8.2e-9) | 8.2e-9 (8.2e-9) | 5.1e-9 (5.6e-9) | 9.6e-3 (9.6e-3) |
| 20 | 3.8e-12 (3.8e-12) | 9.8e-13 (9.8e-13) | 2.1e-12 (2.1e-12) | 2.1e-12 (2.1e-12) | 3.4e-12 (3.4e-12) | 5.8e-4 (5.8e-4) |
| 24 | 2.6e-11 (4.1e-11) | 1.6e-11 (1.6e-11) | 7.1e-14 (7.5e-14) | 1.0e-7 (1.0e-7) | 2.5e-6 (2.5e-6) | 1.7e-3 (1.7e-3) |
| 28 | 5.4e-11 (3.5e-8) | 1.5e-11 (1.1e-10) | 3.7e-14 (3.9e-14) | 1.1e-6 (1.1e-6) | 3.5e-4 (6.9e-3) | 9.7e-3 (3.0e-1) |
| 32 | 3.3e-11 (9.7e-7) | 2.2e-11 (4.3e-9) | 3.1e-14 (3.2e-14) | 3.6e-6 (3.6e-6) | 5.8e-3 (9.3e-2) | 1.7e-2 (5.0e0) |

Fewest terms with the residual at most

| | Esprit | FastEsprit | I, V, pairs | I, C, pairs | II, V, pairs | II, V, pairs, +M |
|---|---|---|---|---|---|---|
| 1e-3 | 9 | 9 | 10 | 10 | 9 | 9 |
| 1e-5 | 11 | 11 | 12 | 12 | 12 | - |
| 1e-7 | 14 | 14 | 15 | 15 | 15 | - |
| 1e-9 | 17 | 17 | 18 | 18 | 17 | - |
| 1e-11 | 19 | 19 | 20 | 20 | 20 | - |
| 1e-12 | - | 20 | 21 | - | - | - |
| 1e-13 | - | - | 24 | - | - | - |

### Dirichlet D50, N = 2000

Residual (largest error at 4 points per spacing), by terms M

| M | Esprit | FastEsprit | I, V, pairs | I, C, pairs | II, V, pairs | II, V, pairs, +M | I, V, single | II, V, single |
|---|---|---|---|---|---|---|---|---|
| 12 | 9.3e-1 (9.3e-1) | 9.3e-1 (9.3e-1) | 1.0e0 (1.1e0) | 1.0e0 (1.1e0) | 9.3e-1 (9.3e-1) | 9.3e-1 (9.3e-1) | 9.3e-1 (9.3e-1) | 6.2e-1 (6.2e-1) |
| 20 | 9.0e-1 (9.0e-1) | 9.0e-1 (9.0e-1) | 8.2e-1 (8.2e-1) | 8.2e-1 (8.2e-1) | 8.9e-1 (8.9e-1) | 9.0e-1 (9.0e-1) | 5.0e-1 (5.0e-1) | 8.2e-1 (8.2e-1) |
| 28 | 7.7e-1 (7.7e-1) | 7.7e-1 (7.7e-1) | 5.1e-1 (5.1e-1) | 5.1e-1 (5.1e-1) | 7.5e-1 (7.5e-1) | 4.6e-1 (4.6e-1) | 2.7e-1 (2.7e-1) | 3.9e-1 (3.9e-1) |
| 36 | 9.8e-4 (9.8e-4) | 1.3e-3 (1.3e-3) | 1.9e-2 (1.9e-2) | 1.9e-2 (1.9e-2) | 1.4e-2 (1.4e-2) | 1.2e-2 (1.2e-2) | 1.4e-7 (1.4e-7) | 3.0e-7 (3.0e-7) |
| 44 | 8.6e-9 (8.6e-9) | 6.7e-9 (6.7e-9) | 1.9e-7 (2.3e-7) | 1.9e-7 (2.3e-7) | 1.1e-7 (1.1e-7) | 5.1e-5 (5.1e-5) | 2.0e-7 (2.0e-7) | 1.3e-9 (1.3e-9) |
| 52 | 5.5e-12 (5.5e-12) | 6.1e-12 (6.2e-12) | 4.3e-13 (7.6e-13) | 4.0e-10 (4.0e-10) | 3.0e-11 (3.0e-11) | 3.0e-9 (3.0e-9) | 2.7e-13 (3.0e-13) | 1.8e-10 (1.8e-10) |
| 60 | 9.6e-12 (2.3e-11) | 1.1e-11 (1.1e-11) | 5.9e-11 (7.3e-11) | 8.6e-10 (9.5e-10) | 1.8e-8 (1.8e-8) | 1.6e-8 (2.3e-8) | 7.1e-13 (9.2e-13) | 2.7e-9 (3.4e-9) |

Fewest terms with the residual at most

| | Esprit | FastEsprit | I, V, pairs | I, C, pairs | II, V, pairs | II, V, pairs, +M | I, V, single | II, V, single |
|---|---|---|---|---|---|---|---|---|
| 1e-3 | 36 | 40 | 44 | 44 | 40 | 40 | 32 | 36 |
| 1e-5 | 44 | 40 | 44 | 44 | 44 | 48 | 36 | 36 |
| 1e-7 | 44 | 44 | 48 | 48 | 48 | 52 | 48 | 40 |
| 1e-9 | 48 | 48 | 52 | 52 | 48 | - | 52 | 48 |
| 1e-11 | 52 | 52 | 52 | - | - | - | 52 | - |
| 1e-12 | - | - | 52 | - | - | - | 52 | - |
| 1e-13 | - | - | - | - | - | - | - | - |

## Noisy samples, number of terms given

### Example 5.4, uniform noise in [-10, 10], c64, N = 1200

| solver | e(z) median | max | e(w) median | max | error against the noiseless samples, median | max | failed |
|---|---|---|---|---|---|---|---|
| Esprit | 6.1e-4 | 1.3e-3 | 1.5e-1 | 2.2e-1 | 9.2e-2 | 1.2e-1 | 0 |
| FastEsprit | 6.1e-4 | 1.3e-3 | 1.5e-1 | 2.2e-1 | 9.2e-2 | 1.2e-1 | 0 |
| I, V | 6.8e-4 | 1.4e-3 | 1.5e-1 | 2.1e-1 | 1.0e-1 | 1.4e-1 | 0 |
| I, C | 6.8e-4 | 1.4e-3 | 1.5e-1 | 2.1e-1 | 1.0e-1 | 1.4e-1 | 0 |
| II, V | 4.3e-4 | 9.0e-4 | 1.3e-1 | 1.6e-1 | 8.8e-2 | 9.8e-2 | 0 |
| II, C | 4.3e-4 | 9.0e-4 | 1.3e-1 | 1.6e-1 | 8.8e-2 | 9.8e-2 | 0 |
| II, V, +M | 4.4e-4 | 8.6e-4 | 1.4e-1 | 1.6e-1 | 9.3e-2 | 1.0e-1 | 0 |
| II, V, +4M | 4.2e-4 | 8.0e-4 | 1.3e-1 | 1.6e-1 | 9.2e-2 | 1.1e-1 | 0 |

### Example 5.4, uniform noise in [-10, 10], c64, N = 1600

| solver | e(z) median | max | e(w) median | max | error against the noiseless samples, median | max | failed |
|---|---|---|---|---|---|---|---|
| Esprit | 3.9e-4 | 7.3e-4 | 1.3e-1 | 1.7e-1 | 8.0e-2 | 9.3e-2 | 0 |
| FastEsprit | 3.9e-4 | 7.3e-4 | 1.3e-1 | 1.7e-1 | 8.0e-2 | 9.3e-2 | 0 |
| I, V | 4.5e-4 | 6.6e-4 | 1.3e-1 | 1.4e-1 | 9.2e-2 | 1.2e-1 | 0 |
| I, C | 4.5e-4 | 6.6e-4 | 1.3e-1 | 1.4e-1 | 9.2e-2 | 1.2e-1 | 0 |
| II, V | 4.2e-4 | 7.0e-4 | 1.1e-1 | 1.4e-1 | 7.5e-2 | 1.1e-1 | 0 |
| II, C | 4.2e-4 | 7.0e-4 | 1.1e-1 | 1.4e-1 | 7.5e-2 | 1.1e-1 | 0 |
| II, V, +M | 2.9e-4 | 7.0e-4 | 1.1e-1 | 1.4e-1 | 7.3e-2 | 1.1e-1 | 0 |
| II, V, +4M | 3.4e-4 | 6.9e-4 | 1.4e-1 | 1.5e-1 | 7.7e-2 | 1.1e-1 | 0 |

### Example 5.5, normal noise of 0.5 std, c64, N = 1200

| solver | e(z) median | max | e(w) median | max | error against the noiseless samples, median | max | failed |
|---|---|---|---|---|---|---|---|
| Esprit | 4.6e-4 | 6.9e-4 | 8.0e-2 | 1.3e-1 | 6.6e-2 | 7.9e-2 | 0 |
| FastEsprit | 4.6e-4 | 6.9e-4 | 8.0e-2 | 1.3e-1 | 6.6e-2 | 7.9e-2 | 0 |
| I, V | 6.8e-4 | 4.6e-1 | 1.0e-1 | 1.6e-1 | 7.2e-2 | 1.1e-1 | 0 |
| I, C | 6.8e-4 | 4.6e-1 | 1.0e-1 | 1.6e-1 | 7.2e-2 | 1.1e-1 | 0 |
| II, V | 4.7e-4 | 4.6e-1 | 9.7e-2 | 1.7e-1 | 6.4e-2 | 9.4e-2 | 0 |
| II, C | 4.7e-4 | 4.6e-1 | 9.7e-2 | 1.7e-1 | 6.4e-2 | 9.4e-2 | 0 |
| II, V, +M | 4.6e-4 | 8.7e-4 | 9.7e-2 | 1.6e-1 | 6.8e-2 | 8.1e-2 | 0 |
| II, V, +4M | 4.7e-4 | 9.0e-4 | 1.2e-1 | 1.6e-1 | 7.1e-2 | 8.4e-2 | 0 |

### Example 5.5, normal noise of 0.5 std, c64, N = 1600

| solver | e(z) median | max | e(w) median | max | error against the noiseless samples, median | max | failed |
|---|---|---|---|---|---|---|---|
| Esprit | 2.7e-4 | 4.2e-4 | 8.3e-2 | 1.3e-1 | 5.3e-2 | 6.9e-2 | 0 |
| FastEsprit | 2.7e-4 | 4.2e-4 | 8.3e-2 | 1.3e-1 | 5.3e-2 | 6.9e-2 | 0 |
| I, V | 3.9e-4 | 7.9e-4 | 8.8e-2 | 1.2e-1 | 6.3e-2 | 9.6e-2 | 0 |
| I, C | 3.9e-4 | 7.9e-4 | 8.8e-2 | 1.2e-1 | 6.3e-2 | 9.6e-2 | 0 |
| II, V | 2.4e-4 | 4.5e-4 | 7.9e-2 | 1.3e-1 | 5.6e-2 | 6.2e-2 | 0 |
| II, C | 2.4e-4 | 4.5e-4 | 7.9e-2 | 1.3e-1 | 5.6e-2 | 6.2e-2 | 0 |
| II, V, +M | 2.8e-4 | 4.6e-4 | 7.9e-2 | 1.3e-1 | 5.7e-2 | 6.2e-2 | 0 |
| II, V, +4M | 2.7e-4 | 4.5e-4 | 8.1e-2 | 1.3e-1 | 5.7e-2 | 6.3e-2 | 0 |

### Signal of 5.4, normal noise of 1e-3 std, c64, N = 1200

| solver | e(z) median | max | e(w) median | max | error against the noiseless samples, median | max | failed |
|---|---|---|---|---|---|---|---|
| Esprit | 8.6e-7 | 1.3e-6 | 1.8e-4 | 2.5e-4 | 1.4e-4 | 1.6e-4 | 0 |
| FastEsprit | 8.6e-7 | 1.3e-6 | 1.8e-4 | 2.5e-4 | 1.4e-4 | 1.6e-4 | 0 |
| I, V | 1.2e-6 | 1.6e-6 | 2.1e-4 | 3.3e-4 | 1.5e-4 | 1.8e-4 | 0 |
| I, C | 1.2e-6 | 1.6e-6 | 2.1e-4 | 3.3e-4 | 1.5e-4 | 1.8e-4 | 0 |
| II, V | 9.0e-7 | 1.4e-6 | 1.9e-4 | 2.7e-4 | 1.3e-4 | 1.6e-4 | 0 |
| II, C | 9.0e-7 | 1.4e-6 | 1.9e-4 | 2.7e-4 | 1.3e-4 | 1.6e-4 | 0 |
| II, V, +M | 8.7e-7 | 1.5e-6 | 1.9e-4 | 2.7e-4 | 1.3e-4 | 1.6e-4 | 0 |
| II, V, +4M | 8.8e-7 | 1.5e-6 | 2.1e-4 | 3.2e-4 | 1.4e-4 | 1.8e-4 | 0 |

### Signal of 5.4, normal noise of 1e-3 std, c32, N = 1200

| solver | e(z) median | max | e(w) median | max | error against the noiseless samples, median | max | failed |
|---|---|---|---|---|---|---|---|
| Esprit | 1.4e-6 | 1.8e-6 | 5.1e-4 | 8.4e-4 | 3.1e-4 | 5.2e-4 | 0 |
| FastEsprit | 1.3e-6 | 2.2e-6 | 4.5e-4 | 6.2e-4 | 2.4e-4 | 3.8e-4 | 0 |
| I, V | 1.1e-6 | 1.8e-6 | 3.0e-4 | 4.6e-4 | 2.0e-4 | 2.5e-4 | 0 |
| I, C | 1.1e-6 | 1.8e-6 | 5.5e-2 | 1.2e-1 | 1.2e-2 | 2.6e-2 | 0 |
| II, V | 1.2e-6 | 2.1e-6 | 5.2e-4 | 6.3e-4 | 2.8e-4 | 4.5e-4 | 0 |
| II, C | 1.2e-6 | 2.1e-6 | 6.8e-2 | 1.1e-1 | 1.4e-2 | 2.4e-2 | 0 |
| II, V, +M | 1.2e-6 | 1.6e-6 | 4.9e-4 | 6.9e-4 | 2.7e-4 | 3.3e-4 | 0 |
| II, V, +4M | 1.5e-6 | 2.1e-6 | 3.2e-4 | 6.8e-4 | 2.4e-4 | 4.1e-4 | 0 |

### Four real pairs, normal noise of 0.5 std, f64, N = 1024

| solver | e(z) median | max | e(w) median | max | error against the noiseless samples, median | max | failed |
|---|---|---|---|---|---|---|---|
| Esprit | 4.5e-4 | 1.3e-3 | 7.0e-2 | 1.3e-1 | 5.0e-2 | 7.6e-2 | 0 |
| FastEsprit | 4.6e-4 | 1.7e-3 | 7.5e-2 | 2.2e-1 | 5.4e-2 | 1.1e-1 | 0 |
| I, V | 8.2e-1 | 8.6e-1 | 5.3e-1 | 1.0e0 | 4.3e-1 | 7.4e-1 | 0 |
| I, C | 8.2e-1 | 8.6e-1 | 5.3e-1 | 1.0e0 | 4.3e-1 | 7.4e-1 | 0 |
| II, V | 8.2e-1 | 8.6e-1 | 5.1e-1 | 1.0e0 | 4.2e-1 | 7.1e-1 | 0 |
| II, C | 8.2e-1 | 8.6e-1 | 5.1e-1 | 1.0e0 | 4.2e-1 | 7.1e-1 | 0 |
| II, V, +M | 4.6e-4 | 8.2e-1 | 7.3e-2 | 5.3e-1 | 5.4e-2 | 4.6e-1 | 0 |
| II, V, +4M | 4.8e-4 | 1.4e-3 | 7.4e-2 | 1.3e-1 | 5.5e-2 | 8.5e-2 | 0 |
| I, V, single | 8.7e-4 | 1.3e-3 | 9.9e-2 | 1.7e-1 | 6.2e-2 | 1.3e-1 | 0 |
| II, V, single | 4.9e-4 | 1.4e-3 | 7.5e-2 | 1.3e-1 | 5.2e-2 | 7.1e-2 | 0 |
| II, V, single, +M | 4.7e-4 | 1.4e-3 | 7.3e-2 | 1.3e-1 | 4.9e-2 | 7.4e-2 | 0 |

### Four real pairs, normal noise of 1e-3 std, f64, N = 1024

| solver | e(z) median | max | e(w) median | max | error against the noiseless samples, median | max | failed |
|---|---|---|---|---|---|---|---|
| Esprit | 8.1e-7 | 2.1e-6 | 1.5e-4 | 2.2e-4 | 1.0e-4 | 1.4e-4 | 0 |
| FastEsprit | 8.1e-7 | 2.1e-6 | 1.5e-4 | 2.2e-4 | 1.0e-4 | 1.4e-4 | 0 |
| I, V | 1.6e-4 | 3.5e-4 | 1.5e-2 | 3.5e-2 | 6.0e-3 | 1.4e-2 | 0 |
| I, C | 1.6e-4 | 3.5e-4 | 1.5e-2 | 3.5e-2 | 6.0e-3 | 1.4e-2 | 0 |
| II, V | 1.2e-4 | 3.9e-4 | 1.2e-2 | 3.9e-2 | 5.2e-3 | 1.6e-2 | 0 |
| II, C | 1.2e-4 | 3.9e-4 | 1.2e-2 | 3.9e-2 | 5.2e-3 | 1.6e-2 | 0 |
| II, V, +M | 1.0e-6 | 2.4e-6 | 1.7e-4 | 2.5e-4 | 1.1e-4 | 2.2e-4 | 0 |
| II, V, +4M | 8.7e-7 | 2.3e-6 | 1.5e-4 | 2.6e-4 | 1.1e-4 | 2.0e-4 | 0 |
| I, V, single | 1.5e-6 | 2.6e-6 | 1.9e-4 | 2.5e-4 | 1.1e-4 | 1.9e-4 | 0 |
| II, V, single | 9.5e-7 | 2.4e-6 | 1.5e-4 | 2.5e-4 | 9.8e-5 | 1.6e-4 | 0 |
| II, V, single, +M | 9.5e-7 | 2.4e-6 | 1.5e-4 | 2.6e-4 | 1.0e-4 | 1.5e-4 | 0 |

### Four real pairs, normal noise of 1e-3 std, f64, N = 200

| solver | e(z) median | max | e(w) median | max | error against the noiseless samples, median | max | failed |
|---|---|---|---|---|---|---|---|
| Esprit | 8.7e-6 | 1.9e-5 | 4.6e-4 | 9.4e-4 | 3.2e-4 | 4.1e-4 | 0 |
| FastEsprit | 8.7e-6 | 1.9e-5 | 4.6e-4 | 9.4e-4 | 3.2e-4 | 4.1e-4 | 0 |
| I, V | 4.7e-5 | 9.1e-5 | 2.4e-3 | 4.7e-3 | 1.3e-3 | 2.8e-3 | 0 |
| I, C | 4.7e-5 | 9.1e-5 | 2.4e-3 | 4.7e-3 | 1.3e-3 | 2.8e-3 | 0 |
| II, V | 3.9e-5 | 8.0e-5 | 2.1e-3 | 4.5e-3 | 1.0e-3 | 2.4e-3 | 0 |
| II, C | 3.9e-5 | 8.0e-5 | 2.1e-3 | 4.5e-3 | 1.0e-3 | 2.4e-3 | 0 |
| II, V, +M | 1.1e-5 | 1.7e-5 | 6.3e-4 | 1.1e-3 | 3.9e-4 | 6.1e-4 | 0 |
| II, V, +4M | 9.7e-6 | 1.5e-5 | 5.5e-4 | 1.1e-3 | 3.8e-4 | 6.0e-4 | 0 |
| I, V, single | 3.3e-4 | 9.5e-4 | 1.1e-2 | 3.1e-2 | 3.7e-3 | 9.0e-3 | 0 |
| II, V, single | 1.5e-4 | 3.2e-4 | 5.0e-3 | 1.0e-2 | 1.6e-3 | 4.0e-3 | 0 |
| II, V, single, +M | 1.0e-5 | 2.1e-5 | 5.0e-4 | 1.1e-3 | 3.0e-4 | 5.1e-4 | 0 |

## Real samples: selection in pairs with real arithmetic, against one at a time in complex arithmetic

| samples | N | M | variant | support points | roots | residual | error at 8 points per spacing | distance from conjugate symmetry | imaginary part of the sum | negative real roots |
|---|---|---|---|---|---|---|---|---|---|---|
| f64 sinc | 1024 | 8 | I, pairs | 8 | 7 | 4.2e-3 | 4.2e-3 | 0.0e0 | 5.7e-16 | 0 |
| f64 sinc | 1024 | 8 | I, single | 9 | 8 | 1.6e-3 | 1.6e-3 | 1.5e-2 | 1.1e-3 | 0 |
| f64 sinc | 1024 | 8 | II, pairs | 8 | 8 | 2.1e-4 | 2.1e-4 | 0.0e0 | 1.8e-16 | 0 |
| f64 sinc | 1024 | 8 | II, single | 9 | 8 | 1.9e-3 | 1.9e-3 | 1.4e-2 | 1.3e-3 | 0 |
| f64 sinc | 1024 | 9 | I, pairs | 10 | 9 | 6.3e-4 | 6.3e-4 | 0.0e0 | 6.4e-16 | 0 |
| f64 sinc | 1024 | 9 | I, single | 10 | 9 | 3.8e-4 | 3.8e-4 | 6.7e-3 | 3.4e-4 | 0 |
| f64 sinc | 1024 | 9 | II, pairs | 10 | 9 | 8.1e-4 | 8.1e-4 | 0.0e0 | 1.1e-15 | 0 |
| f64 sinc | 1024 | 9 | II, single | 10 | 9 | 4.4e-4 | 4.4e-4 | 6.8e-3 | 3.9e-4 | 0 |
| f64 sinc | 1024 | 16 | I, pairs | 16 | 15 | 3.2e-8 | 3.2e-8 | 0.0e0 | 5.4e-16 | 0 |
| f64 sinc | 1024 | 16 | I, single | 17 | 16 | 1.1e-8 | 1.1e-8 | 6.2e-3 | 1.0e-8 | 0 |
| f64 sinc | 1024 | 16 | II, pairs | 16 | 16 | 1.8e-9 | 1.8e-9 | 0.0e0 | 8.9e-16 | 0 |
| f64 sinc | 1024 | 16 | II, single | 17 | 16 | 1.3e-8 | 1.3e-8 | 5.7e-3 | 1.3e-8 | 0 |
| f64 sinc | 1024 | 17 | I, pairs | 18 | 17 | 6.9e-10 | 6.9e-10 | 0.0e0 | 6.7e-16 | 0 |
| f64 sinc | 1024 | 17 | I, single | 18 | 17 | 2.7e-9 | 2.7e-9 | 1.8e-3 | 2.6e-9 | 0 |
| f64 sinc | 1024 | 17 | II, pairs | 18 | 17 | 9.2e-10 | 9.2e-10 | 0.0e0 | 4.7e-16 | 0 |
| f64 sinc | 1024 | 17 | II, single | 18 | 17 | 3.7e-9 | 3.7e-9 | 1.8e-3 | 3.6e-9 | 0 |
| f64 x^2 exp(-x^2/2) | 256 | 6 | I, pairs | 7 | 6 | 1.2e-3 | 1.2e-3 | 0.0e0 | 2.2e-14 | 0 |
| f64 x^2 exp(-x^2/2) | 256 | 6 | I, single | 7 | 6 | 3.4e-4 | 3.4e-4 | 1.1e-2 | 4.8e-5 | 0 |
| f64 x^2 exp(-x^2/2) | 256 | 6 | II, pairs | 7 | 6 | 3.4e-4 | 3.4e-4 | 0.0e0 | 1.4e-14 | 0 |
| f64 x^2 exp(-x^2/2) | 256 | 6 | II, single | 7 | 6 | 4.2e-4 | 4.2e-4 | 1.0e-2 | 1.6e-4 | 0 |
| f64 x^2 exp(-x^2/2) | 256 | 7 | I, pairs | 8 | 7 | 4.8e-5 | 5.9e-5 | 0.0e0 | 7.8e-15 | 0 |
| f64 x^2 exp(-x^2/2) | 256 | 7 | I, single | 8 | 7 | 6.5e-5 | 7.8e-5 | 1.1e-2 | 4.8e-5 | 0 |
| f64 x^2 exp(-x^2/2) | 256 | 7 | II, pairs | 8 | 7 | 7.4e-5 | 8.4e-5 | 0.0e0 | 4.8e-15 | 0 |
| f64 x^2 exp(-x^2/2) | 256 | 7 | II, single | 8 | 7 | 5.9e-5 | 7.0e-5 | 5.8e-3 | 2.0e-5 | 0 |
| f64 x^2 exp(-x^2/2) | 256 | 10 | I, pairs | 10 | 9 | 3.8e-7 | 8.7e-7 | 0.0e0 | 1.4e-14 | 0 |
| f64 x^2 exp(-x^2/2) | 256 | 10 | I, single | 11 | 10 | 1.2e-7 | 3.2e-7 | 4.4e-3 | 3.9e-8 | 0 |
| f64 x^2 exp(-x^2/2) | 256 | 10 | II, pairs | 10 | 10 | 3.1e-8 | 3.8e-8 | 0.0e0 | 6.4e-14 | 0 |
| f64 x^2 exp(-x^2/2) | 256 | 10 | II, single | 11 | 10 | 9.9e-8 | 2.6e-7 | 1.7e-3 | 3.0e-8 | 0 |
| f64 x^2 exp(-x^2/2) | 256 | 11 | I, pairs | 12 | 11 | 1.5e-8 | 6.5e-8 | 0.0e0 | 1.6e-14 | 0 |
| f64 x^2 exp(-x^2/2) | 256 | 11 | I, single | 12 | 11 | 5.0e-9 | 1.5e-8 | 9.0e-3 | 4.1e-9 | 0 |
| f64 x^2 exp(-x^2/2) | 256 | 11 | II, pairs | 12 | 11 | 5.4e-9 | 1.4e-8 | 0.0e0 | 3.7e-14 | 0 |
| f64 x^2 exp(-x^2/2) | 256 | 11 | II, single | 12 | 11 | 6.3e-9 | 1.5e-8 | 6.5e-3 | 3.6e-9 | 0 |
| f64 J0 | 1030 | 20 | I, pairs | 20 | 19 | 3.1e-7 | 5.8e-7 | 0.0e0 | 6.6e-16 | 0 |
| f64 J0 | 1030 | 20 | I, single | 21 | 20 | 1.9e-7 | 3.9e-7 | 2.1e-2 | 1.0e-7 | 0 |
| f64 J0 | 1030 | 20 | II, pairs | 20 | 20 | 4.7e-8 | 4.7e-8 | 0.0e0 | 7.4e-16 | 0 |
| f64 J0 | 1030 | 20 | II, single | 21 | 20 | 2.7e-7 | 5.3e-7 | 1.2e-2 | 1.4e-7 | 0 |
| f64 J0 | 1030 | 21 | I, pairs | 22 | 21 | 2.5e-8 | 5.3e-8 | 0.0e0 | 1.4e-15 | 0 |
| f64 J0 | 1030 | 21 | I, single | 22 | 21 | 5.7e-8 | 1.1e-7 | 5.2e-2 | 3.5e-8 | 0 |
| f64 J0 | 1030 | 21 | II, pairs | 22 | 21 | 4.2e-8 | 7.9e-8 | 0.0e0 | 1.1e-15 | 0 |
| f64 J0 | 1030 | 21 | II, single | 22 | 21 | 6.2e-8 | 1.3e-7 | 5.7e-2 | 5.1e-8 | 0 |
| f64 5 roots, noise 1e-2 | 64 | 5 | I, pairs | 6 | 5 | 1.2e-2 | 1.2e-2 | 0.0e0 | 4.8e-16 | 0 |
| f64 5 roots, noise 1e-2 | 64 | 5 | I, single | 6 | 5 | 1.1e-2 | 1.1e-2 | 3.7e-4 | 2.7e-3 | 0 |
| f64 5 roots, noise 1e-2 | 64 | 5 | II, pairs | 6 | 5 | 1.0e-2 | 1.0e-2 | 0.0e0 | 2.7e-16 | 0 |
| f64 5 roots, noise 1e-2 | 64 | 5 | II, single | 6 | 5 | 1.1e-2 | 1.1e-2 | 4.4e-5 | 1.6e-4 | 0 |
| f64 5 roots, noise 1e-2 | 64 | 6 | I, pairs | 7 | 6 | 1.2e-2 | 1.2e-2 | 0.0e0 | 5.3e-16 | 1 |
| f64 5 roots, noise 1e-2 | 64 | 6 | I, single | 7 | 6 | 1.1e-2 | 1.1e-2 | 6.7e-1 | 3.0e-3 | 0 |
| f64 5 roots, noise 1e-2 | 64 | 6 | II, pairs | 7 | 6 | 1.0e-2 | 1.0e-2 | 0.0e0 | 3.6e-16 | 1 |
| f64 5 roots, noise 1e-2 | 64 | 6 | II, single | 7 | 6 | 1.1e-2 | 1.1e-2 | 6.9e-1 | 2.0e-3 | 0 |
| f64 5 roots, noise 1e-2 | 64 | 8 | I, pairs | 9 | 8 | 9.6e-3 | 9.6e-3 | 0.0e0 | 2.3e-16 | 1 |
| f64 5 roots, noise 1e-2 | 64 | 8 | I, single | 9 | 8 | 3.6e-2 | 3.6e-2 | 4.4e-1 | 3.2e-2 | 0 |
| f64 5 roots, noise 1e-2 | 64 | 8 | II, pairs | 9 | 8 | 1.1e-2 | 1.1e-2 | 0.0e0 | 3.7e-16 | 1 |
| f64 5 roots, noise 1e-2 | 64 | 8 | II, single | 9 | 8 | 1.3e-2 | 1.3e-2 | 7.5e-1 | 3.9e-3 | 0 |
| f64 5 roots, noise 1e-2 | 65 | 5 | I, pairs | 6 | 5 | 1.1e-2 | 1.1e-2 | 0.0e0 | 3.1e-16 | 0 |
| f64 5 roots, noise 1e-2 | 65 | 5 | I, single | 6 | 5 | 1.1e-2 | 1.1e-2 | 2.4e-4 | 1.5e-3 | 0 |
| f64 5 roots, noise 1e-2 | 65 | 5 | II, pairs | 6 | 5 | 1.1e-2 | 1.1e-2 | 0.0e0 | 2.7e-16 | 0 |
| f64 5 roots, noise 1e-2 | 65 | 5 | II, single | 6 | 5 | 1.1e-2 | 1.1e-2 | 2.0e-4 | 6.3e-4 | 0 |
| f64 5 roots, noise 1e-2 | 65 | 6 | I, pairs | 7 | 6 | 1.2e-2 | 1.2e-2 | 0.0e0 | 5.1e-16 | 0 |
| f64 5 roots, noise 1e-2 | 65 | 6 | I, single | 7 | 6 | 9.6e-3 | 9.6e-3 | 3.7e-1 | 2.9e-3 | 0 |
| f64 5 roots, noise 1e-2 | 65 | 6 | II, pairs | 7 | 6 | 1.1e-2 | 1.1e-2 | 0.0e0 | 1.1e-15 | 0 |
| f64 5 roots, noise 1e-2 | 65 | 6 | II, single | 7 | 6 | 1.0e-2 | 1.0e-2 | 3.3e-1 | 2.6e-3 | 0 |
| f64 5 roots, noise 1e-2 | 65 | 8 | I, pairs | 9 | 8 | 9.7e-3 | 9.7e-3 | 0.0e0 | 4.9e-16 | 0 |
| f64 5 roots, noise 1e-2 | 65 | 8 | I, single | 9 | 8 | 9.1e-3 | 9.1e-3 | 8.1e-1 | 2.7e-3 | 0 |
| f64 5 roots, noise 1e-2 | 65 | 8 | II, pairs | 9 | 8 | 1.0e-2 | 1.0e-2 | 0.0e0 | 5.1e-16 | 0 |
| f64 5 roots, noise 1e-2 | 65 | 8 | II, single | 9 | 8 | 1.0e-2 | 1.0e-2 | 8.2e-1 | 2.7e-3 | 0 |
| f64 (-0.98)^k + 2 0.9^k | 64 | 2 | I, pairs | 2 | 1 | 8.2e-1 | 8.2e-1 | 0.0e0 | 0.0e0 | 1 |
| f64 (-0.98)^k + 2 0.9^k | 64 | 2 | I, single | 3 | 2 | 1.0e-15 | 1.7e-15 | 3.9e-16 | 5.4e-16 | 1 |
| f64 (-0.98)^k + 2 0.9^k | 64 | 2 | II, pairs | 2 | 2 | 1.5e-15 | 1.5e-15 | 0.0e0 | 0.0e0 | 1 |
| f64 (-0.98)^k + 2 0.9^k | 64 | 2 | II, single | 3 | 2 | 3.0e-15 | 3.0e-15 | 3.9e-18 | 2.8e-17 | 1 |
| f64 (-0.98)^k + 2 0.9^k | 64 | 3 | I, pairs | 4 | 3 | 3.1e-15 | 3.3e-15 | 0.0e0 | 0.0e0 | 2 |
| f64 (-0.98)^k + 2 0.9^k | 64 | 3 | I, single | 4 | 3 | 4.4e-15 | 4.4e-15 | 1.1e-1 | 1.9e-15 | 1 |
| f64 (-0.98)^k + 2 0.9^k | 64 | 3 | II, pairs | 4 | 3 | 1.6e-15 | 1.8e-15 | 0.0e0 | 0.0e0 | 1 |
| f64 (-0.98)^k + 2 0.9^k | 64 | 3 | II, single | 4 | 3 | 4.9e-16 | 5.9e-16 | 4.9e-2 | 7.3e-17 | 1 |
| f64 (-0.98)^k + 2 0.9^k | 65 | 2 | I, pairs | 3 | 2 | 9.3e-16 | 9.3e-16 | 0.0e0 | 0.0e0 | 1 |
| f64 (-0.98)^k + 2 0.9^k | 65 | 2 | I, single | 3 | 2 | 2.1e-15 | 2.1e-15 | 1.8e-16 | 2.7e-16 | 1 |
| f64 (-0.98)^k + 2 0.9^k | 65 | 2 | II, pairs | 3 | 2 | 2.5e-15 | 2.5e-15 | 0.0e0 | 0.0e0 | 1 |
| f64 (-0.98)^k + 2 0.9^k | 65 | 2 | II, single | 3 | 2 | 3.0e-15 | 3.1e-15 | 3.2e-17 | 4.8e-17 | 1 |
| f64 (-0.98)^k + 2 0.9^k | 65 | 3 | I, pairs | 3 | 2 | 9.3e-16 | 9.3e-16 | 0.0e0 | 0.0e0 | 1 |
| f64 (-0.98)^k + 2 0.9^k | 65 | 3 | I, single | 4 | 3 | 3.4e-15 | 3.4e-15 | 4.0e-2 | 3.0e-16 | 1 |
| f64 (-0.98)^k + 2 0.9^k | 65 | 3 | II, pairs | 3 | 3 | 2.1e-15 | 2.1e-15 | 0.0e0 | 0.0e0 | 2 |
| f64 (-0.98)^k + 2 0.9^k | 65 | 3 | II, single | 4 | 3 | 1.4e-15 | 2.6e-15 | 1.5e-2 | 2.2e-16 | 1 |
| f32 sinc | 1024 | 8 | I, pairs | 9 | 8 | 2.2e-3 | 2.2e-3 | 0.0e0 | 3.3e-7 | 0 |
| f32 sinc | 1024 | 8 | I, single | 9 | 8 | 1.6e-3 | 1.6e-3 | 1.5e-2 | 1.1e-3 | 0 |
| f32 sinc | 1024 | 8 | II, pairs | 9 | 8 | 2.5e-4 | 2.5e-4 | 0.0e0 | 2.3e-7 | 0 |
| f32 sinc | 1024 | 8 | II, single | 9 | 8 | 1.9e-3 | 1.9e-3 | 1.4e-2 | 1.3e-3 | 0 |
| f32 sinc | 1024 | 9 | I, pairs | 10 | 9 | 1.1e-3 | 1.1e-3 | 0.0e0 | 2.1e-7 | 1 |
| f32 sinc | 1024 | 9 | I, single | 10 | 9 | 3.8e-4 | 3.8e-4 | 6.7e-3 | 3.4e-4 | 0 |
| f32 sinc | 1024 | 9 | II, pairs | 10 | 9 | 7.1e-3 | 7.1e-3 | 0.0e0 | 4.6e-7 | 0 |
| f32 sinc | 1024 | 9 | II, single | 10 | 9 | 4.4e-4 | 4.4e-4 | 6.8e-3 | 3.9e-4 | 0 |
| f32 5 roots, noise 1e-2 | 64 | 5 | I, pairs | 6 | 5 | 1.2e-2 | 1.2e-2 | 0.0e0 | 2.4e-7 | 0 |
| f32 5 roots, noise 1e-2 | 64 | 5 | I, single | 6 | 5 | 1.1e-2 | 1.1e-2 | 3.7e-4 | 2.7e-3 | 0 |
| f32 5 roots, noise 1e-2 | 64 | 5 | II, pairs | 6 | 5 | 1.0e-2 | 1.0e-2 | 0.0e0 | 1.1e-7 | 0 |
| f32 5 roots, noise 1e-2 | 64 | 5 | II, single | 6 | 5 | 1.1e-2 | 1.1e-2 | 4.4e-5 | 1.6e-4 | 0 |
| f32 5 roots, noise 1e-2 | 64 | 6 | I, pairs | 7 | 6 | 1.2e-2 | 1.2e-2 | 0.0e0 | 1.5e-7 | 1 |
| f32 5 roots, noise 1e-2 | 64 | 6 | I, single | 7 | 6 | 1.1e-2 | 1.1e-2 | 6.7e-1 | 3.0e-3 | 0 |
| f32 5 roots, noise 1e-2 | 64 | 6 | II, pairs | 7 | 6 | 1.0e-2 | 1.0e-2 | 0.0e0 | 8.8e-8 | 1 |
| f32 5 roots, noise 1e-2 | 64 | 6 | II, single | 7 | 6 | 1.1e-2 | 1.1e-2 | 6.9e-1 | 2.0e-3 | 0 |

## Prony roots with z^N = 1 and close to it: terms / residual, residual rule, at most 12 terms

| samples | N | Esprit | FastEsprit | I, V | I, C | II, V | II, C |
|---|---|---|---|---|---|---|---|
| f64 constant | 64 | 1 / 1.8e-14 | 1 / 7.1e-15 | 1 / 2.2e-16 | Cauchy column not finite | 1 / 7.5e-15 | 1 / 1.4e-14 |
| f64 constant | 65 | 1 / 0.0e0 | 1 / 0.0e0 | 2 / 1.0e-15 | Cauchy column not finite | 1 / 7.3e-15 | 1 / 1.4e-14 |
| f64 (-1)^k | 64 | 2 / 1.8e-14 | 2 / 7.1e-15 | 1 / 2.2e-16 | 1 / 2.0e0 | 1 / 7.3e-15 | 1 / 1.1e-14 |
| f64 (-1)^k | 65 | 2 / 0.0e0 | 2 / 0.0e0 | 1 / 0.0e0 | 1 / 4.4e-15 | 1 / 1.5e-14 | 1 / 1.9e-14 |
| f64 one mode on the grid | 64 | 2 / 1.0e-14 | 2 / 4.4e-16 | 2 / 3.4e-16 | Cauchy column not finite | 2 / 1.6e-14 | 2 / 1.2e-1 |
| f64 constant + 0.9^k | 64 | 2 / 2.6e-15 | 2 / 1.6e-14 | 3 / 1.3e-15 | Cauchy column not finite | 2 / 7.4e-15 | 2 / 1.8e-14 |
| f64 constant + 1e-3 cos on the grid + 0.9^k | 64 | 4 / 6.7e-16 | 4 / 8.4e-15 | 5 / 3.0e-15 | 5 / 1.0e-5 | 4 / 1.5e-14 | 4 / 2.1e-5 |
| f64 0.95^k + mode 1e-1 off the grid | 64 | 3 / 1.1e-14 | 3 / 6.4e-15 | 3 / 7.9e-15 | 3 / 1.2e-14 | 3 / 9.3e-15 | 3 / 1.5e-14 |
| f64 0.95^k + mode 1e-3 off the grid | 64 | 3 / 5.6e-15 | 3 / 2.6e-14 | 3 / 4.6e-15 | 3 / 4.2e-13 | 3 / 6.1e-15 | 3 / 3.7e-13 |
| f64 0.95^k + mode 1e-6 off the grid | 64 | 3 / 5.5e-15 | 3 / 1.2e-14 | 3 / 4.2e-15 | 3 / 4.6e-10 | 3 / 6.2e-15 | 3 / 3.3e-10 |
| f64 0.95^k + mode 1e-9 off the grid | 64 | 3 / 1.4e-14 | 3 / 1.9e-14 | 3 / 5.4e-15 | 3 / 3.6e-7 | 3 / 1.2e-14 | 3 / 2.0e-7 |
| c64 constant | 64 | 1 / 1.8e-14 | 2 / 1.4e-14 | 1 / 2.2e-16 | Cauchy column not finite | 1 / 7.6e-15 | 1 / 1.4e-14 |
| c64 constant | 65 | 1 / 0.0e0 | 2 / 2.7e-14 | 1 / 0.0e0 | Cauchy column not finite | 1 / 3.0e-15 | 1 / 6.1e-15 |
| c64 (-1)^k | 64 | 1 / 2.7e-14 | 2 / 2.4e-14 | 1 / 2.2e-14 | Cauchy column not finite | 1 / 2.3e-14 | 1 / 4.7e-1 |
| c64 (-1)^k | 65 | 1 / 2.2e-14 | 2 / 2.2e-14 | 1 / 2.2e-14 | 1 / 2.2e-14 | 1 / 2.2e-14 | 1 / 2.2e-14 |
| c64 one mode on the grid | 64 | 1 / 1.0e-14 | 2 / 1.5e-14 | 1 / 3.6e-16 | Cauchy column not finite | 1 / 1.1e-14 | 1 / 4.8e-1 |
| c64 constant + 0.9^k | 64 | 2 / 1.3e-14 | 3 / 6.4e-14 | 2 / 2.7e-15 | 2 / 6.0e-15 | 2 / 3.9e-15 | 2 / 9.5e-15 |
| c64 constant + 1e-3 cos on the grid + 0.9^k | 64 | 4 / 5.4e-15 | 5 / 7.4e-14 | 4 / 1.2e-14 | 4 / 9.4e-6 | 4 / 3.6e-15 | 4 / 1.5e-4 |
| c64 0.95^k + mode 1e-1 off the grid | 64 | 2 / 1.0e-14 | 3 / 1.3e-14 | 2 / 8.2e-15 | 2 / 1.2e-14 | 2 / 3.8e-15 | 2 / 4.4e-15 |
| c64 0.95^k + mode 1e-3 off the grid | 64 | 2 / 1.1e-15 | 3 / 2.6e-14 | 2 / 6.7e-15 | 2 / 1.2e-13 | 2 / 8.9e-15 | 2 / 4.3e-13 |
| c64 0.95^k + mode 1e-6 off the grid | 64 | 2 / 4.9e-15 | 3 / 2.7e-14 | 2 / 4.1e-15 | 2 / 4.6e-10 | 2 / 6.8e-15 | 2 / 9.3e-11 |
| c64 0.95^k + mode 1e-9 off the grid | 64 | 2 / 2.1e-14 | 3 / 7.8e-15 | 2 / 6.1e-15 | 2 / 3.1e-7 | 2 / 4.3e-15 | 2 / 2.9e-7 |
| f32 constant | 64 | 1 / 0.0e0 | 1 / 7.7e-6 | 1 / 0.0e0 | Cauchy column not finite | 1 / 0.0e0 | Cauchy column not finite |
| f32 constant | 65 | 1 / 1.9e-6 | 1 / 1.2e-5 | 2 / 9.5e-6 | 2 / 1.5e-5 | 1 / 3.8e-6 | 1 / 7.6e-6 |
| f32 (-1)^k | 64 | 2 / 1.5e-11 | 2 / 3.8e-6 | 1 / 1.5e-11 | 1 / 1.0e0 | 1 / 1.9e-6 | 1 / 8.7e-1 |
| f32 (-1)^k | 65 | 2 / 1.9e-6 | 2 / 2.5e-6 | 1 / 1.2e-7 | 1 / 1.2e-7 | 1 / 1.2e-7 | 1 / 1.2e-7 |
| f32 one mode on the grid | 64 | 2 / 4.0e-6 | 2 / 8.9e-6 | 2 / 1.5e-6 | Cauchy column not finite | 2 / 4.8e-6 | 2 / 4.1e-1 |
| f32 constant + 0.9^k | 64 | 2 / 7.7e-7 | 2 / 1.3e-6 | 2 / 1.7e-6 | Cauchy column not finite | 2 / 8.6e-6 | 2 / 2.1e-5 |
| f32 constant + 1e-3 cos on the grid + 0.9^k | 64 | 4 / 1.3e-6 | 4 / 2.5e-6 | 5 / 3.6e-7 | Cauchy column not finite | 4 / 3.8e-6 | 4 / 1.5e-5 |
| f32 0.95^k + mode 1e-1 off the grid | 64 | 3 / 8.6e-6 | 3 / 9.6e-6 | 3 / 1.2e-6 | 3 / 2.8e-6 | 3 / 5.3e-6 | 3 / 5.8e-6 |
| f32 0.95^k + mode 1e-3 off the grid | 64 | 3 / 2.1e-6 | 3 / 2.5e-6 | 3 / 1.5e-6 | 3 / 1.6e-4 | 3 / 3.7e-6 | 3 / 2.6e-4 |
| f32 0.95^k + mode 1e-6 off the grid | 64 | 3 / 6.0e-6 | 3 / 3.0e-6 | 3 / 2.9e-6 | 3 / 1.5e-1 | 3 / 5.7e-6 | 3 / 3.2e-2 |
| f32 0.95^k + mode 1e-9 off the grid | 64 | 3 / 1.0e-5 | 3 / 5.2e-6 | 3 / 3.0e-6 | 3 / 8.2e-2 | 3 / 8.1e-6 | 3 / 2.1e-2 |
| c32 constant | 64 | 1 / 0.0e0 | 2 / 3.8e-6 | 1 / 0.0e0 | Cauchy column not finite | 1 / 7.5e-6 | 1 / 1.5e-5 |
| c32 constant | 65 | 1 / 1.9e-6 | 2 / 1.2e-5 | 1 / 1.2e-7 | Cauchy column not finite | 1 / 1.9e-5 | 1 / 3.8e-5 |
| c32 (-1)^k | 64 | 1 / 9.5e-6 | 2 / 1.2e-5 | 1 / 9.5e-6 | Cauchy column not finite | 1 / 9.5e-6 | 1 / 1.0e0 |
| c32 (-1)^k | 65 | 1 / 9.9e-6 | 2 / 1.0e-5 | 1 / 9.8e-6 | 1 / 8.2e-6 | 1 / 9.7e-6 | 1 / 8.0e-6 |
| c32 one mode on the grid | 64 | 1 / 7.8e-6 | 2 / 2.5e-6 | 1 / 1.2e-6 | 1 / 2.8e0 | 1 / 1.2e-5 | 1 / 7.3e-2 |
| c32 constant + 0.9^k | 64 | 2 / 1.1e-6 | 3 / 1.2e-6 | 2 / 1.1e-6 | 2 / 2.6e-6 | 2 / 2.8e-6 | 2 / 5.1e-6 |
| c32 constant + 1e-3 cos on the grid + 0.9^k | 64 | 4 / 3.6e-6 | 5 / 2.0e-6 | 4 / 1.8e-6 | 4 / 2.1e-5 | 4 / 1.8e-6 | Cauchy column not finite |
| c32 0.95^k + mode 1e-1 off the grid | 64 | 2 / 2.3e-6 | 3 / 4.9e-6 | 2 / 3.2e-6 | 2 / 3.9e-6 | 2 / 2.9e-6 | 2 / 3.1e-6 |
| c32 0.95^k + mode 1e-3 off the grid | 64 | 2 / 1.7e-6 | 3 / 4.9e-6 | 2 / 1.1e-6 | 2 / 1.5e-4 | 2 / 6.6e-6 | 2 / 1.7e-4 |
| c32 0.95^k + mode 1e-6 off the grid | 64 | 2 / 2.2e-6 | 3 / 6.6e-6 | 2 / 1.1e-6 | 2 / 4.6e-1 | 2 / 4.1e-6 | 2 / 2.0e-1 |
| c32 0.95^k + mode 1e-9 off the grid | 64 | 2 / 3.2e-6 | 3 / 3.1e-6 | 2 / 3.2e-6 | 2 / 1.9e-1 | 2 / 3.1e-6 | 2 / 1.9e-1 |

## Weights: Cauchy system against the scaled dense solve

Same roots in both columns. Condition numbers in the 2-norm (computed in f64, so capped near 1e16).

| case | M | variant | max growth | min abs(1 - z^N) | cond V scaled | cond V | cond C | residual V | residual C | f32: residual V | residual C |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1/(1+t) | 5 | I | 8.3e-1 | 1.7e-1 | 6.9e2 | 6.9e2 | 2.7e3 | 5.6e-10 | 5.6e-10 | 6.2e-5 | 6.5e-5 |
| 1/(1+t) | 5 | II | 8.4e-1 | 1.7e-1 | 7.0e2 | 7.0e2 | 2.8e3 | 4.7e-10 | 4.7e-10 | 1.7e-5 | 5.6e-5 |
| J0(100 pi t) | 16 | I | 7.3e-1 | 2.7e-1 | 1.0e3 | 1.0e3 | 3.5e3 | 7.0e-6 | 7.0e-6 | 3.2e-5 | 3.9e-5 |
| J0(100 pi t) | 16 | II | 7.4e-1 | 2.6e-1 | 1.8e3 | 1.8e3 | 6.3e3 | 1.6e-6 | 1.6e-6 | 1.7e-5 | 1.6e-5 |
| J0(100 pi t) | 28 | I | 8.6e-1 | 1.4e-1 | 3.6e5 | 3.6e5 | 2.1e6 | 2.3e-10 | 2.3e-10 | 1.2e-6 | 1.6e-4 |
| J0(100 pi t) | 28 | II | 8.6e-1 | 1.4e-1 | 6.9e5 | 6.9e5 | 4.1e6 | 1.4e-11 | 1.5e-11 | 5.0e-3 | 4.5e-2 |
| sinc | 12 | I | 4.9e-1 | 9.0e-1 | 4.5e2 | 4.5e2 | 4.9e2 | 3.7e-5 | 3.7e-5 | 8.1e-4 | 8.2e-4 |
| sinc | 12 | II | 5.2e-1 | 9.0e-1 | 8.7e2 | 8.7e2 | 9.5e2 | 1.4e-6 | 1.4e-6 | 6.1e-6 | 2.7e-5 |
| sinc | 24 | I | 7.7e-1 | 8.5e-1 | 2.3e6 | 2.3e6 | 2.5e6 | 7.2e-14 | 5.7e-11 | 4.2e-6 | 1.7e-3 |
| sinc | 24 | II | 1.3e20 | 8.4e-1 | 9.3e5 | 1.3e20 | 1.0e6 | 6.8e-11 | 6.8e-11 | 9.3e-3 | 8.7e0 |
| x^2 exp(-x^2/2) | 8 | I | 2.2e-18 | 1.0e0 | 8.4e2 | 8.4e2 | 8.4e2 | 4.8e-5 | 4.8e-5 | 1.4e-5 | 1.6e-5 |
| x^2 exp(-x^2/2) | 8 | II | 2.6e-19 | 1.0e0 | 2.6e3 | 2.6e3 | 2.6e3 | 3.2e-6 | 3.2e-6 | 1.4e-5 | 2.6e-5 |
| x^2 exp(-x^2/2) | 14 | I | 6.9e-25 | 1.0e0 | 2.2e6 | 2.2e6 | 2.2e6 | 5.5e-11 | 6.4e-11 | 1.0e-5 | 2.1e-3 |
| x^2 exp(-x^2/2) | 14 | II | 1.6e-25 | 1.0e0 | 7.1e6 | 7.1e6 | 7.1e6 | 9.0e-12 | 2.9e-10 | 2.3e-4 | 7.7e-2 |
| H0(1+x), complex | 8 | I | 7.9e-1 | 9.7e-1 | 7.0e2 | 7.0e2 | 7.1e2 | 2.0e-5 | 2.0e-5 | 1.9e-5 | 4.5e-5 |
| H0(1+x), complex | 8 | II | 7.9e-1 | 9.7e-1 | 6.6e2 | 6.6e2 | 6.7e2 | 5.3e-6 | 5.3e-6 | 5.3e-5 | 5.2e-5 |
| H0(1+x), complex | 14 | I | 8.7e-1 | 9.3e-1 | 9.0e4 | 9.0e4 | 9.0e4 | 2.3e-10 | 2.3e-10 | 6.0e-6 | 8.3e-5 |
| H0(1+x), complex | 14 | II | 8.7e-1 | 9.3e-1 | 8.9e4 | 8.9e4 | 8.9e4 | 1.9e-10 | 1.9e-10 | 5.4e-3 | 5.4e-3 |
| Dirichlet D50 | 24 | I | 2.4e38 | 4.5e-4 | 9.5e1 | 7.7e38 | 2.0e5 | 9.0e-1 | 9.0e-1 | 3.0e-1 | 3.0e-1 |
| Dirichlet D50 | 24 | II | 1.2e0 | 5.6e-8 | 5.3e0 | 5.3e0 | 8.9e7 | 8.5e-1 | 8.5e-1 | 3.0e-1 | 3.0e-1 |
| Dirichlet D50 | 36 | I | 2.4e36 | 2.7e-6 | 1.0e3 | 3.8e37 | 3.5e8 | 1.9e-2 | 1.9e-2 | 3.6e-1 | 3.6e-1 |
| Dirichlet D50 | 36 | II | 2.7e41 | 2.3e-5 | 1.8e3 | 2.4e42 | 7.7e7 | 1.4e-2 | 1.4e-2 | 2.3e-1 | 2.3e-1 |
| Dirichlet D50 | 44 | I | 4.2e216 | 6.7e-1 | 2.9e5 | inf | 4.3e5 | 1.9e-7 | 1.9e-7 | 1.3e-1 | 1.3e-1 |
| Dirichlet D50 | 44 | II | 2.5e75 | 5.5e-4 | 1.1e5 | 1.0e77 | 1.9e8 | 1.1e-7 | 1.1e-7 | 3.7e-1 | 3.7e-1 |
| Dirichlet D50 | 52 | I | 2.4e136 | 1.0e0 | 6.6e6 | 3.6e138 | 6.9e6 | 4.3e-13 | 4.0e-10 | 2.0e-1 | 2.0e-1 |
| Dirichlet D50 | 52 | II | 9.4e109 | 1.1e-1 | 4.9e6 | 1.7e110 | 4.5e7 | 3.0e-11 | 7.3e-11 | 1.7e-1 | 4.4e0 |

## The number of terms found from a tolerance

### 1/(1+t), N = 120, at most 12 terms

Terms / residual

| tol | Esprit (eps = tol max f) | FastEsprit (eps = tol) | I, V, residual rule | I, V, sigma rule | II, V, residual rule | II, V, sigma rule |
|---|---|---|---|---|---|---|
| 1e-4 | 3 / 3.2e-6 | 2 / 2.8e-4 | 3 / 4.0e-6 | 3 / 4.0e-6 | 2 / 6.2e-4 | 2 / 6.2e-4 |
| 1e-6 | 4 / 3.0e-8 | 3 / 3.2e-6 | 3 / 4.0e-6 | 3 / 4.0e-6 | 3 / 4.6e-6 | 3 / 4.6e-6 |
| 1e-8 | 5 / 1.8e-10 | 4 / 3.1e-8 | 5 / 5.6e-10 | 5 / 5.6e-10 | 4 / 4.0e-8 | 4 / 4.0e-8 |
| 1e-10 | 6 / 1.4e-12 | 5 / 1.8e-10 | 5 / 5.6e-10 | 5 / 5.6e-10 | 5 / 4.7e-10 | 5 / 4.7e-10 |
| 1e-12 | 7 / 1.8e-14 | 6 / 2.3e-12 | 7 / 5.9e-14 | 7 / 5.9e-14 | 6 / 3.9e-12 | 6 / 3.9e-12 |
| 1e-14 | 8 / 9.2e-14 | 7 / 3.0e-11 | 7 / 5.9e-14 | 7 / 5.9e-14 | 7 / 2.5e-13 | 7 / 2.5e-13 |
| 1e-16 | 12 / 1.3e-14 | 8 / 9.1e-14 | 11 / 4.9e-15 | 9 / 3.6e-15 | 10 / 7.4e-12 | 10 / 2.1e-13 |

### J0(100 pi t), N = 1030, at most 48 terms

Terms / residual

| tol | Esprit (eps = tol max f) | FastEsprit (eps = tol) | I, V, residual rule | I, V, sigma rule | II, V, residual rule | II, V, sigma rule |
|---|---|---|---|---|---|---|
| 1e-4 | 15 / 4.4e-6 | 12 / 1.7e-4 | 12 / 5.5e-4 | 10 / 1.6e-3 | 11 / 7.3e-4 | 10 / 2.2e-3 |
| 1e-6 | 19 / 7.0e-8 | 18 / 6.4e-7 | 17 / 1.6e-6 | 15 / 7.0e-6 | 16 / 2.6e-6 | 15 / 1.1e-5 |
| 1e-8 | 24 / 2.5e-10 | 22 / 2.4e-8 | 23 / 6.6e-9 | 19 / 3.1e-7 | 20 / 7.6e-8 | 20 / 4.7e-8 |
| 1e-10 | 28 / 2.7e-12 | 25 / 7.9e-11 | 27 / 2.3e-10 | 25 / 8.3e-10 | 25 / 6.7e-10 | 24 / 1.6e-9 |
| 1e-12 | 32 / 2.1e-13 | 29 / 1.4e-12 | 31 / 1.3e-13 | 29 / 9.0e-13 | 29 / 2.8e-12 | 28 / 8.6e-12 |
| 1e-14 | 48 / 3.2e-13 | 32 / 1.3e-13 | 37 / 2.3e-14 | 31 / 1.3e-13 | 32 / 4.0e-11 | 32 / 5.2e-13 |
| 1e-16 | 48 / 3.2e-13 | 42 / 2.1e-14 | 47 / 1.9e-14 | 47 / 1.9e-14 | 48 / 1.4e-9 | 48 / 1.4e-9 |

### sinc, N = 1024, at most 48 terms

Terms / residual

| tol | Esprit (eps = tol max f) | FastEsprit (eps = tol) | I, V, residual rule | I, V, sigma rule | II, V, residual rule | II, V, sigma rule |
|---|---|---|---|---|---|---|
| 1e-4 | 12 / 9.1e-7 | 10 / 8.1e-5 | 11 / 3.7e-5 | 7 / 4.2e-3 | 9 / 8.6e-5 | 8 / 2.1e-4 |
| 1e-6 | 15 / 9.1e-9 | 14 / 2.1e-7 | 15 / 3.2e-8 | 11 / 3.7e-5 | 12 / 1.6e-6 | 12 / 1.4e-6 |
| 1e-8 | 17 / 3.4e-10 | 16 / 9.0e-9 | 17 / 6.9e-10 | 15 / 3.2e-8 | 15 / 2.8e-8 | 15 / 4.0e-8 |
| 1e-10 | 20 / 1.5e-12 | 19 / 1.1e-10 | 19 / 4.1e-11 | 17 / 6.9e-10 | 18 / 1.6e-10 | 17 / 9.2e-10 |
| 1e-12 | 22 / 4.9e-14 | 22 / 2.8e-13 | 21 / 5.7e-13 | 19 / 4.1e-11 | 20 / 1.1e-11 | 20 / 2.0e-12 |
| 1e-14 | 29 / 6.7e-13 | 24 / 6.3e-14 | 27 / 6.9e-15 | 23 / 7.2e-14 | 20 / 3.9e-9 | 21 / 2.1e-12 |
| 1e-16 | 50 / 2.4e-4 | 25 / 4.1e-13 | 47 / 2.7e-15 | 23 / 7.2e-14 | 21 / 4.0e-6 | 23 / 1.3e-10 |

### x^2 exp(-x^2/2), N = 256, at most 32 terms

Terms / residual

| tol | Esprit (eps = tol max f) | FastEsprit (eps = tol) | I, V, residual rule | I, V, sigma rule | II, V, residual rule | II, V, sigma rule |
|---|---|---|---|---|---|---|
| 1e-4 | 7 / 1.2e-5 | 7 / 9.4e-5 | 7 / 4.8e-5 | 6 / 1.2e-3 | 6 / 3.2e-4 | 6 / 3.4e-4 |
| 1e-6 | 10 / 2.1e-8 | 9 / 1.3e-6 | 9 / 3.8e-7 | 9 / 3.8e-7 | 8 / 2.7e-6 | 8 / 2.7e-6 |
| 1e-8 | 12 / 2.8e-10 | 11 / 1.8e-8 | 11 / 1.5e-8 | 11 / 1.5e-8 | 10 / 1.2e-7 | 10 / 1.2e-7 |
| 1e-10 | 14 / 3.8e-12 | 13 / 4.7e-10 | 13 / 5.5e-11 | 11 / 1.5e-8 | 12 / 4.2e-10 | 12 / 1.0e-9 |
| 1e-12 | 16 / 5.8e-13 | 15 / 1.3e-9 | 15 / 1.6e-12 | 15 / 1.6e-12 | 14 / 1.2e-11 | 14 / 1.2e-11 |
| 1e-14 | 19 / 4.6e-12 | 17 / 6.0e-13 | 17 / 1.4e-12 | 17 / 1.4e-12 | 16 / 1.3e-12 | 16 / 1.3e-12 |
| 1e-16 | 35 / 1.5e-9 | 18 / 2.3e-12 | 31 / 3.6e-11 | 19 / 2.5e-12 | 20 / 1.7e-11 | 19 / 1.9e-12 |

### H0(1+x), complex, N = 1024, at most 24 terms

Terms / residual

| tol | Esprit (eps = tol max f) | FastEsprit (eps = tol) | I, V, residual rule | I, V, sigma rule | II, V, residual rule | II, V, sigma rule |
|---|---|---|---|---|---|---|
| 1e-4 | 8 / 2.2e-6 | 6 / 3.7e-4 | 5 / 2.2e-3 | 4 / 6.8e-3 | 5 / 1.7e-3 | 4 / 6.0e-3 |
| 1e-6 | 10 / 7.2e-8 | 9 / 1.4e-6 | 8 / 2.0e-5 | 7 / 7.0e-5 | 7 / 4.0e-5 | 7 / 2.7e-5 |
| 1e-8 | 13 / 2.8e-10 | 11 / 3.9e-8 | 11 / 8.6e-8 | 9 / 1.0e-6 | 10 / 3.1e-7 | 9 / 1.2e-6 |
| 1e-10 | 15 / 7.1e-12 | 14 / 2.2e-10 | 13 / 8.7e-10 | 12 / 2.8e-9 | 12 / 4.1e-9 | 12 / 4.3e-9 |
| 1e-12 | 18 / 6.9e-13 | 16 / 5.4e-12 | 16 / 5.4e-12 | 14 / 2.3e-10 | 15 / 2.7e-11 | 14 / 1.9e-10 |
| 1e-14 | 24 / 7.6e-13 | 19 / 1.3e-12 | 19 / 5.3e-14 | 17 / 1.6e-12 | 17 / 2.2e-11 | 17 / 1.2e-11 |
| 1e-16 | 24 / 7.6e-13 | 21 / 2.7e-12 | 24 / 1.2e-14 | 21 / 2.0e-14 | 21 / 1.2e-8 | 20 / 3.7e-10 |

### exp(-x^2/2+1.3ix), complex, N = 256, at most 32 terms

Terms / residual

| tol | Esprit (eps = tol max f) | FastEsprit (eps = tol) | I, V, residual rule | I, V, sigma rule | II, V, residual rule | II, V, sigma rule |
|---|---|---|---|---|---|---|
| 1e-4 | 12 / 1.6e-6 | 10 / 1.7e-4 | 10 / 5.6e-4 | 9 / 1.8e-3 | 9 / 3.6e-4 | 9 / 3.1e-4 |
| 1e-6 | 14 / 4.4e-8 | 13 / 1.6e-6 | 13 / 1.4e-6 | 11 / 2.0e-5 | 12 / 4.5e-6 | 11 / 2.7e-5 |
| 1e-8 | 16 / 1.0e-9 | 15 / 3.5e-8 | 15 / 3.1e-8 | 14 / 2.6e-7 | 14 / 1.9e-7 | 14 / 2.6e-7 |
| 1e-10 | 19 / 2.6e-12 | 18 / 1.4e-10 | 18 / 1.9e-10 | 16 / 8.2e-9 | 16 / 6.9e-9 | 17 / 2.6e-10 |
| 1e-12 | 21 / 8.4e-12 | 20 / 1.7e-12 | 20 / 2.1e-12 | 19 / 3.5e-11 | 19 / 2.1e-11 | 19 / 2.0e-11 |
| 1e-14 | 25 / 5.2e-11 | 22 / 5.4e-12 | 23 / 3.8e-13 | 20 / 2.1e-12 | 21 / 1.2e-8 | 20 / 3.4e-12 |
| 1e-16 | 32 / 3.3e-11 | 24 / 8.6e-11 | 32 / 3.1e-14 | 23 / 3.8e-13 | 24 / 2.3e-3 | 23 / 2.8e-8 |

Single precision

### 1/(1+t), N = 120, at most 12 terms

Terms / residual

| tol | Esprit (eps = tol max f) | FastEsprit (eps = tol) | I, V, residual rule | I, V, sigma rule | II, V, residual rule | II, V, sigma rule |
|---|---|---|---|---|---|---|
| 1e-2 | 2 / 2.6e-4 | 2 / 2.8e-4 | 2 / 6.5e-3 | 2 / 6.5e-3 | 1 / 3.4e-2 | 1 / 3.4e-2 |
| 1e-3 | 3 / 6.2e-6 | 2 / 2.8e-4 | 2 / 6.5e-3 | 2 / 6.5e-3 | 1 / 3.4e-2 | 1 / 3.4e-2 |
| 1e-4 | 3 / 6.2e-6 | 2 / 2.8e-4 | 4 / 4.1e-6 | 2 / 6.5e-3 | 2 / 6.1e-4 | 2 / 3.8e-4 |
| 1e-5 | 4 / 5.8e-6 | 3 / 9.7e-6 | 4 / 4.1e-6 | 2 / 6.5e-3 | 3 / 2.0e-5 | 2 / 3.8e-4 |
| 1e-6 | 7 / 4.7e-6 | 3 / 9.7e-6 | 4 / 4.1e-6 | 2 / 6.5e-3 | 3 / 2.0e-5 | 2 / 3.8e-4 |
| 1e-7 | 14 / 7.0e-4 | 4 / 6.3e-6 | 6 / 2.9e-6 | 2 / 6.5e-3 | 5 / 4.3e-5 | 3 / 9.1e-4 |

### J0(100 pi t), N = 1030, at most 48 terms

Terms / residual

| tol | Esprit (eps = tol max f) | FastEsprit (eps = tol) | I, V, residual rule | I, V, sigma rule | II, V, residual rule | II, V, sigma rule |
|---|---|---|---|---|---|---|
| 1e-2 | 10 / 5.4e-4 | 7 / 2.3e-2 | 8 / 6.7e-3 | 3 / 3.3e-1 | 6 / 7.3e-2 | 2 / 8.0e-1 |
| 1e-3 | 12 / 7.3e-5 | 10 / 1.3e-3 | 12 / 2.7e-4 | 3 / 3.3e-1 | 8 / 7.7e-3 | 3 / 3.3e-1 |
| 1e-4 | 15 / 4.4e-6 | 12 / 1.7e-4 | 16 / 3.2e-5 | 3 / 3.3e-1 | 11 / 6.2e-4 | 4 / 1.3e-1 |
| 1e-5 | 22 / 3.5e-4 | 15 / 7.4e-6 | 20 / 2.2e-6 | 3 / 3.3e-1 | 13 / 6.2e-5 | 4 / 1.3e-1 |
| 1e-6 | 26 / 1.3e-3 | 18 / 3.3e-6 | 20 / 2.2e-6 | 3 / 3.3e-1 | 16 / 3.5e-5 | 4 / 1.3e-1 |
| 1e-7 | 51 / 9.7e-4 | 20 / 8.3e-6 | 32 / 9.8e-7 | 8 / 6.7e-3 | 18 / 1.0e-4 | 9 / 2.3e-3 |

### sinc, N = 1024, at most 48 terms

Terms / residual

| tol | Esprit (eps = tol max f) | FastEsprit (eps = tol) | I, V, residual rule | I, V, sigma rule | II, V, residual rule | II, V, sigma rule |
|---|---|---|---|---|---|---|
| 1e-2 | 8 / 2.1e-4 | 7 / 2.3e-3 | 6 / 3.0e-3 | 6 / 3.0e-3 | 5 / 3.3e-2 | 5 / 3.3e-2 |
| 1e-3 | 10 / 2.0e-5 | 9 / 3.3e-4 | 16 / 1.7e-5 | 6 / 3.0e-3 | 7 / 2.0e-3 | 5 / 3.3e-2 |
| 1e-4 | 12 / 7.8e-6 | 10 / 8.0e-5 | 18 / 2.5e-6 | 6 / 3.0e-3 | 9 / 1.4e-4 | 6 / 2.8e-3 |
| 1e-5 | 19 / 1.4e-3 | 12 / 1.7e-5 | 18 / 2.5e-6 | 6 / 3.0e-3 | 10 / 7.2e-5 | 6 / 2.8e-3 |
| 1e-6 | 26 / 1.0e-5 | 14 / 1.5e-5 | 22 / 5.0e-7 | 6 / 3.0e-3 | 12 / 2.8e-5 | 7 / 1.9e-2 |
| 1e-7 | 37 / 3.9e-5 | 16 / 7.7e-6 | 44 / 9.5e-7 | 6 / 3.0e-3 | 14 / 1.4e-3 | 7 / 1.9e-2 |

### x^2 exp(-x^2/2), N = 256, at most 32 terms

Terms / residual

| tol | Esprit (eps = tol max f) | FastEsprit (eps = tol) | I, V, residual rule | I, V, sigma rule | II, V, residual rule | II, V, sigma rule |
|---|---|---|---|---|---|---|
| 1e-2 | 1 / 6.1e-1 | 5 / 3.6e-3 | 4 / 1.6e-2 | 4 / 1.6e-2 | 3 / 6.0e-2 | 3 / 6.0e-2 |
| 1e-3 | 1 / 6.1e-1 | 6 / 5.8e-4 | 6 / 1.2e-3 | 6 / 1.2e-3 | 5 / 1.6e-3 | 5 / 1.6e-3 |
| 1e-4 | 1 / 6.1e-1 | 7 / 9.4e-5 | 8 / 1.4e-5 | 6 / 1.2e-3 | 6 / 3.0e-4 | 6 / 3.4e-4 |
| 1e-5 | 1 / 6.1e-1 | 8 / 1.1e-5 | 8 / 1.4e-5 | 8 / 1.4e-5 | 7 / 5.7e-5 | 7 / 5.7e-5 |
| 1e-6 | 1 / 6.1e-1 | 9 / 3.0e-6 | 11 / 1.1e-5 | 8 / 1.4e-5 | 8 / 6.5e-6 | 8 / 1.4e-5 |
| 1e-7 | 1 / 6.1e-1 | 11 / 3.0e-6 | 32 / 2.7e-4 | 8 / 1.4e-5 | 10 / 1.2e-5 | 8 / 1.4e-5 |

### H0(1+x), complex, N = 1024, at most 24 terms

Terms / residual

| tol | Esprit (eps = tol max f) | FastEsprit (eps = tol) | I, V, residual rule | I, V, sigma rule | II, V, residual rule | II, V, sigma rule |
|---|---|---|---|---|---|---|
| 1e-2 | 5 / 6.1e-4 | 4 / 1.8e-2 | 3 / 4.2e-2 | 2 / 2.3e-1 | 2 / 1.1e-1 | 2 / 1.1e-1 |
| 1e-3 | 6 / 7.2e-5 | 5 / 3.7e-3 | 4 / 6.8e-3 | 3 / 4.2e-2 | 3 / 3.5e-2 | 3 / 4.0e-2 |
| 1e-4 | 11 / 4.8e-5 | 6 / 3.6e-4 | 5 / 2.2e-3 | 4 / 6.8e-3 | 5 / 1.6e-3 | 4 / 6.0e-3 |
| 1e-5 | 13 / 3.0e-5 | 7 / 5.6e-5 | 7 / 7.5e-5 | 6 / 2.1e-4 | 6 / 1.8e-4 | 6 / 8.0e-5 |
| 1e-6 | 17 / 3.8e-5 | 9 / 1.5e-5 | 8 / 1.9e-5 | 7 / 7.5e-5 | 7 / 5.0e-5 | 7 / 5.4e-5 |
| 1e-7 | 24 / 6.6e-5 | 10 / 9.1e-5 | 13 / 6.0e-6 | 8 / 1.9e-5 | 9 / 1.8e-4 | 8 / 5.3e-5 |

### exp(-x^2/2+1.3ix), complex, N = 256, at most 32 terms

Terms / residual

| tol | Esprit (eps = tol max f) | FastEsprit (eps = tol) | I, V, residual rule | I, V, sigma rule | II, V, residual rule | II, V, sigma rule |
|---|---|---|---|---|---|---|
| 1e-2 | 9 / 1.9e-4 | 7 / 1.5e-2 | 7 / 3.6e-2 | 5 / 2.3e-1 | 6 / 1.8e-2 | 5 / 6.7e-2 |
| 1e-3 | 10 / 4.5e-5 | 9 / 9.3e-4 | 8 / 6.3e-3 | 7 / 3.6e-2 | 7 / 5.9e-3 | 7 / 6.1e-3 |
| 1e-4 | 12 / 1.4e-5 | 10 / 1.8e-4 | 10 / 5.8e-4 | 9 / 1.8e-3 | 9 / 3.7e-4 | 9 / 3.1e-4 |
| 1e-5 | 15 / 2.9e-5 | 12 / 1.5e-5 | 11 / 3.1e-5 | 10 / 5.8e-4 | 10 / 1.4e-4 | 10 / 1.4e-4 |
| 1e-6 | 21 / 3.3e-5 | 13 / 9.9e-6 | 13 / 2.2e-5 | 11 / 3.1e-5 | 12 / 1.5e-5 | 11 / 3.6e-5 |
| 1e-7 | 32 / 7.6e-5 | 14 / 3.0e-5 | 16 / 6.5e-6 | 12 / 1.7e-5 | 12 / 1.3e-2 | 13 / 4.5e-5 |

## A tolerance below the noise: five real roots, N = 512, at most 40 terms, 10 draws

Medians. The error is against the noiseless samples; spurious terms are those beyond five.

| scalar | noise | tol | solver | terms | error | largest error | e(z) | max growth | failed |
|---|---|---|---|---|---|---|---|---|---|
| f64 | 1e-3 | 1e-1 | Esprit | 5 | 3.0e-4 | 5.4e-4 | 3.2e-5 | 1.0e0 | 0 |
| f64 | 1e-3 | 1e-1 | FastEsprit | 6 | 4.0e-4 | 7.2e-4 | 3.0e-5 | 1.0e0 | 0 |
| f64 | 1e-3 | 1e-1 | I, V, residual | 5 | 4.3e-4 | 1.3e-3 | 1.4e-4 | 1.0e0 | 0 |
| f64 | 1e-3 | 1e-1 | I, V, sigma | 3 | 4.3e-1 | 4.4e-1 | 3.9e-1 | 9.8e-1 | 0 |
| f64 | 1e-3 | 1e-1 | II, V, residual | 4 | 3.5e-1 | 3.5e-1 | 3.9e-1 | 9.8e-1 | 0 |
| f64 | 1e-3 | 1e-1 | II, V, sigma | 2 | 7.6e-1 | 7.6e-1 | 1.2e0 | 9.5e-1 | 0 |
| f64 | 1e-3 | 1e-2 | Esprit | 23 | 5.7e-4 | 9.1e-4 | 3.7e-5 | 1.0e0 | 0 |
| f64 | 1e-3 | 1e-2 | FastEsprit | 6 | 4.0e-4 | 7.2e-4 | 3.0e-5 | 1.0e0 | 0 |
| f64 | 1e-3 | 1e-2 | I, V, residual | 5 | 4.3e-4 | 1.3e-3 | 1.4e-4 | 1.0e0 | 0 |
| f64 | 1e-3 | 1e-2 | I, V, sigma | 5 | 4.3e-4 | 1.3e-3 | 1.4e-4 | 1.0e0 | 0 |
| f64 | 1e-3 | 1e-2 | II, V, residual | 5 | 5.0e-4 | 1.3e-3 | 1.5e-4 | 1.0e0 | 0 |
| f64 | 1e-3 | 1e-2 | II, V, sigma | 5 | 5.0e-4 | 1.3e-3 | 1.5e-4 | 1.0e0 | 0 |
| f64 | 1e-3 | 1e-3 | Esprit | 41 | 7.4e-4 | 9.7e-4 | 2.8e-5 | 1.4e0 | 0 |
| f64 | 1e-3 | 1e-3 | FastEsprit | 6 | 4.0e-4 | 7.2e-4 | 3.0e-5 | 1.0e0 | 0 |
| f64 | 1e-3 | 1e-3 | I, V, residual | 5 | 4.3e-4 | 1.3e-3 | 1.4e-4 | 1.0e0 | 0 |
| f64 | 1e-3 | 1e-3 | I, V, sigma | 5 | 4.3e-4 | 1.3e-3 | 1.4e-4 | 1.0e0 | 0 |
| f64 | 1e-3 | 1e-3 | II, V, residual | 5 | 5.0e-4 | 1.3e-3 | 1.5e-4 | 1.0e0 | 0 |
| f64 | 1e-3 | 1e-3 | II, V, sigma | 5 | 5.0e-4 | 1.3e-3 | 1.5e-4 | 1.0e0 | 0 |
| f64 | 1e-3 | 1e-4 | Esprit | 41 | 7.4e-4 | 9.7e-4 | 2.8e-5 | 1.4e0 | 0 |
| f64 | 1e-3 | 1e-4 | FastEsprit | 31 | 8.2e-4 | 2.0e-3 | 3.4e-5 | 1.0e0 | 0 |
| f64 | 1e-3 | 1e-4 | I, V, residual | 40 | 8.3e-4 | 1.2e-3 | 2.0e-4 | 2.9e61 | 0 |
| f64 | 1e-3 | 1e-4 | I, V, sigma | 17 | 6.3e-4 | 2.6e-3 | 1.6e-4 | 7.3e2 | 0 |
| f64 | 1e-3 | 1e-4 | II, V, residual | 37 | 7.0e-4 | 1.1e-3 | 8.7e-5 | 2.8e1 | 0 |
| f64 | 1e-3 | 1e-4 | II, V, sigma | 17 | 5.2e-4 | 7.0e-4 | 5.3e-5 | 5.8e0 | 0 |
| f64 | 1e-3 | 1e-8 | Esprit | 41 | 7.4e-4 | 9.7e-4 | 2.8e-5 | 1.4e0 | 0 |
| f64 | 1e-3 | 1e-8 | FastEsprit | 31 | 7.2e-4 | 1.1e-3 | 3.4e-5 | 1.0e0 | 0 |
| f64 | 1e-3 | 1e-8 | I, V, residual | 40 | 8.3e-4 | 1.2e-3 | 2.0e-4 | 2.9e61 | 0 |
| f64 | 1e-3 | 1e-8 | I, V, sigma | 40 | 8.3e-4 | 1.2e-3 | 2.0e-4 | 2.9e61 | 0 |
| f64 | 1e-3 | 1e-8 | II, V, residual | 40 | 7.6e-4 | 1.1e-3 | 1.8e-4 | 1.6e3 | 0 |
| f64 | 1e-3 | 1e-8 | II, V, sigma | 40 | 7.6e-4 | 1.1e-3 | 1.8e-4 | 1.6e3 | 0 |
| f32 | 1e-3 | 1e-2 | Esprit | 23 | 5.9e-4 | 8.8e-4 | 3.8e-5 | 1.0e0 | 0 |
| f32 | 1e-3 | 1e-2 | FastEsprit | 6 | 4.1e-4 | 7.3e-4 | 3.0e-5 | 1.0e0 | 0 |
| f32 | 1e-3 | 1e-2 | I, V, residual | 5 | 4.3e-4 | 1.3e-3 | 1.4e-4 | 1.0e0 | 0 |
| f32 | 1e-3 | 1e-2 | I, V, sigma | 5 | 4.3e-4 | 1.3e-3 | 1.4e-4 | 1.0e0 | 0 |
| f32 | 1e-3 | 1e-2 | II, V, residual | 5 | 5.1e-4 | 1.3e-3 | 1.5e-4 | 1.0e0 | 0 |
| f32 | 1e-3 | 1e-2 | II, V, sigma | 5 | 5.1e-4 | 1.3e-3 | 1.5e-4 | 1.0e0 | 0 |
| f32 | 1e-3 | 1e-5 | Esprit | 41 | 7.3e-4 | 9.7e-4 | 2.8e-5 | 1.4e0 | 0 |
| f32 | 1e-3 | 1e-5 | FastEsprit | 32 | 7.2e-4 | 1.1e-3 | 3.5e-5 | 1.0e0 | 0 |
| f32 | 1e-3 | 1e-5 | I, V, residual | 39 | 7.2e-4 | 1.1e-3 | 2.0e-4 | 1.1e11 | 0 |
| f32 | 1e-3 | 1e-5 | I, V, sigma | 39 | 7.2e-4 | 1.1e-3 | 2.0e-4 | 1.1e11 | 0 |
| f32 | 1e-3 | 1e-5 | II, V, residual | 40 | 8.0e-4 | 1.1e-3 | 1.8e-4 | 1.6e3 | 0 |
| f32 | 1e-3 | 1e-5 | II, V, sigma | 40 | 8.0e-4 | 1.1e-3 | 1.8e-4 | 1.6e3 | 0 |
| f32 | 0e0 | 1e-7 | Esprit | 44 | 4.8e-3 | 4.8e-3 | 6.3e-7 | 1.0e0 | 0 |
| f32 | 0e0 | 1e-7 | FastEsprit | 6 | 1.7e-5 | 1.7e-5 | 2.2e-7 | 1.0e0 | 0 |
| f32 | 0e0 | 1e-7 | I, V, residual | 27 | 3.0e-5 | 3.0e-5 | 8.0e-7 | 4.8e15 | 0 |
| f32 | 0e0 | 1e-7 | I, V, sigma | 5 | 2.6e-5 | 2.6e-5 | 4.2e-7 | 1.0e0 | 0 |
| f32 | 0e0 | 1e-7 | II, V, residual | 7 | 3.5e-5 | 3.5e-5 | 6.1e-7 | 1.0e0 | 0 |
| f32 | 0e0 | 1e-7 | II, V, sigma | 6 | 3.4e-5 | 3.4e-5 | 7.7e-7 | 1.0e0 | 0 |

## Approximation, single precision

### 1/(1+t), N = 120

Residual (largest error at 4 points per spacing), by terms M

| M | Esprit | FastEsprit | I, V, pairs | I, C, pairs | II, V, pairs | II, V, pairs, +M | I, V, single | II, V, single |
|---|---|---|---|---|---|---|---|---|
| 2 | 2.6e-4 (2.6e-4) | 2.6e-4 (2.6e-4) | 6.5e-3 (6.5e-3) | 6.5e-3 (6.5e-3) | 3.8e-4 (3.8e-4) | 6.1e-4 (6.1e-4) | 4.2e-4 (4.2e-4) | 4.5e-4 (4.5e-4) |
| 4 | 5.8e-6 (5.8e-6) | 1.9e-6 (1.9e-6) | 4.1e-6 (4.1e-6) | 3.1e-6 (3.1e-6) | 3.6e-5 (3.6e-5) | 1.2e-4 (1.2e-4) | 4.0e-6 (4.0e-6) | 2.7e-5 (2.7e-5) |
| 6 | 5.8e-6 (5.8e-6) | 2.3e-6 (2.3e-6) | 2.9e-6 (2.9e-6) | 8.9e-6 (9.3e-6) | 3.8e-4 (4.1e-4) | 1.7e-3 (1.7e-3) | 1.2e-6 (1.2e-6) | 3.2e-5 (3.4e-5) |
| 8 | 3.9e-6 (4.9e-5) | 2.1e-6 (2.1e-6) | 2.5e-6 (2.7e-6) | 7.1e-6 (7.5e-6) | 4.4e-5 (4.4e-5) | 1.3e-3 (9.6e-2) | 3.0e-6 (2.9e-6) | 5.0e-3 (9.9e-2) |
| 10 | 1.2e-5 (6.2e-4) | 9.9e-7 (1.0e-6) | 1.4e-5 (1.4e-5) | 2.5e-5 (2.7e-5) | 6.6e-3 (1.6e-2) | 1.8e-3 (5.8e-2) | 2.2e-6 (2.2e-6) | 2.0e-3 (1.5e-1) |
| 12 | 7.0e-4 (3.5e-3) | 7.8e-7 (9.3e-6) | 4.6e-7 (4.6e-7) | 3.3e-5 (3.3e-5) | 5.9e-3 (1.6e-1) | 3.4e-3 (5.2e-1) | 3.4e-6 (3.4e-6) | 3.0e-3 (1.3e-1) |

Fewest terms with the residual at most

| | Esprit | FastEsprit | I, V, pairs | I, C, pairs | II, V, pairs | II, V, pairs, +M | I, V, single | II, V, single |
|---|---|---|---|---|---|---|---|---|
| 1e-2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| 1e-3 | 2 | 2 | 4 | 4 | 2 | 2 | 2 | 2 |
| 1e-4 | 3 | 3 | 4 | 4 | 4 | 3 | 3 | 3 |
| 1e-5 | 3 | 3 | 4 | 4 | - | - | 3 | - |
| 3e-6 | - | 4 | 6 | - | - | - | 5 | - |
| 1e-6 | - | 10 | 11 | - | - | - | - | - |

### J0(100 pi t), N = 1030

Residual (largest error at 4 points per spacing), by terms M

| M | Esprit | FastEsprit | I, V, pairs | I, C, pairs | II, V, pairs | II, V, pairs, +M | I, V, single | II, V, single |
|---|---|---|---|---|---|---|---|---|
| 6 | 2.1e-2 (2.1e-2) | 2.1e-2 (2.1e-2) | 2.0e-2 (2.0e-2) | 2.0e-2 (2.0e-2) | 2.0e-2 (2.0e-2) | 5.1e-2 (5.1e-2) | 1.0e-1 (1.0e-1) | 1.1e-1 (1.1e-1) |
| 12 | 7.3e-5 (7.3e-5) | 7.1e-5 (7.1e-5) | 2.7e-4 (2.7e-4) | 2.7e-4 (2.7e-4) | 1.7e-4 (1.7e-4) | 1.1e-4 (1.1e-4) | 5.3e-4 (5.3e-4) | 7.9e-4 (7.9e-4) |
| 18 | 3.2e-6 (5.0e-6) | 9.3e-7 (9.3e-7) | 9.3e-6 (1.3e-5) | 2.2e-5 (2.2e-5) | 3.1e-5 (3.1e-5) | 5.7e-5 (5.7e-5) | 4.4e-6 (4.4e-6) | 4.1e-5 (4.1e-5) |
| 24 | 1.3e-3 (1.3e-3) | 1.8e-6 (3.1e-5) | 1.1e-6 (1.1e-6) | 7.9e-5 (7.9e-5) | 1.6e-3 (2.3e-1) | 3.9e-3 (2.8e0) | 1.6e-6 (1.6e-6) | 2.7e-3 (5.1e-1) |
| 30 | 5.4e-4 (6.6e-3) | 1.6e-6 (3.8e-5) | 1.6e-6 (1.6e-6) | 2.5e-4 (2.5e-4) | 3.9e-3 (1.6e0) | 1.4e-4 (1.5e-2) | 1.3e-6 (1.6e-6) | 3.0e-3 (1.0e0) |
| 36 | 7.4e-5 (5.6e-4) | 3.0e-6 (4.0e-3) | 1.9e-6 (1.9e-6) | 7.5e-5 (7.7e-5) | 3.9e-3 (3.7e0) | 2.2e-3 (3.1e0) | 1.5e-6 (1.5e-6) | 2.7e-3 (3.7e-1) |
| 42 | 3.8e-4 (7.1e-4) | 1.5e-6 (2.3e-3) | 1.3e-6 (1.3e-6) | 1.6e-4 (3.2e-4) | 1.1e-2 (1.6e1) | 2.5e-4 (3.5e-2) | 2.9e-6 (2.9e-6) | 3.0e-3 (4.1e-1) |
| 48 | 9.7e-4 (6.2e-3) | 1.8e-6 (1.4e-3) | 1.1e-6 (1.1e-6) | 2.4e-4 (3.1e-4) | 3.5e-3 (1.3e0) | 4.2e-3 (5.5e0) | 1.4e-6 (1.4e-6) | 5.1e-3 (1.0e0) |

Fewest terms with the residual at most

| | Esprit | FastEsprit | I, V, pairs | I, C, pairs | II, V, pairs | II, V, pairs, +M | I, V, single | II, V, single |
|---|---|---|---|---|---|---|---|---|
| 1e-2 | 7 | 7 | 8 | 8 | 8 | 8 | 9 | 9 |
| 1e-3 | 10 | 10 | 10 | 10 | 10 | 10 | 12 | 12 |
| 1e-4 | 12 | 12 | 14 | 14 | 14 | 13 | 14 | 14 |
| 1e-5 | 14 | 15 | 18 | - | - | - | 16 | - |
| 3e-6 | 16 | 17 | 20 | - | - | - | 21 | - |
| 1e-6 | - | 18 | 25 | - | - | - | 26 | - |

### sinc, N = 1024

Residual (largest error at 4 points per spacing), by terms M

| M | Esprit | FastEsprit | I, V, pairs | I, C, pairs | II, V, pairs | II, V, pairs, +M | I, V, single | II, V, single |
|---|---|---|---|---|---|---|---|---|
| 6 | 2.9e-3 (2.9e-3) | 2.9e-3 (2.9e-3) | 3.0e-3 (3.0e-3) | 3.0e-3 (3.0e-3) | 2.8e-3 (2.8e-3) | 6.3e-3 (6.3e-3) | 1.1e-2 (1.1e-2) | 1.2e-2 (1.2e-2) |
| 12 | 7.8e-6 (7.8e-6) | 2.1e-6 (2.1e-6) | 8.1e-4 (8.1e-4) | 8.2e-4 (8.2e-4) | 6.1e-6 (6.1e-6) | 1.1e-4 (1.1e-4) | 1.5e-5 (1.5e-5) | 2.9e-5 (2.9e-5) |
| 18 | 5.5e-3 (5.5e-3) | 1.1e-6 (1.1e-6) | 2.5e-6 (2.5e-6) | 3.4e-5 (3.4e-5) | 8.4e-5 (1.1e-4) | 6.4e-5 (6.4e-5) | 1.9e-6 (1.9e-6) | 8.8e-4 (8.3e-3) |
| 24 | 2.5e-6 (9.2e-4) | 1.4e-6 (1.0e-3) | 4.2e-6 (4.2e-6) | 1.7e-3 (1.7e-3) | 9.3e-3 (1.2e0) | 1.6e-3 (5.3e-1) | 2.5e-6 (2.5e-6) | 1.0e-3 (1.3e-1) |
| 30 | 1.5e-4 (2.6e-3) | 1.4e-6 (6.0e-5) | 1.2e-6 (1.2e-6) | 7.5e-4 (7.5e-4) | 8.4e-4 (1.9e-1) | 3.3e-3 (6.0e0) | 3.1e-6 (3.1e-6) | 1.5e-3 (5.7e-1) |
| 36 | 3.9e-5 (1.4e-3) | 1.8e-6 (4.7e-4) | 1.6e-6 (1.6e-6) | 1.1e-4 (1.1e-4) | 7.6e-4 (2.8e-1) | 2.4e-3 (1.6e0) | 2.3e-6 (4.1e-6) | 1.8e-3 (1.0e-1) |
| 42 | 1.3e-3 (3.1e-3) | 1.8e-6 (1.4e-3) | 2.2e-6 (2.2e-6) | 9.2e-5 (9.2e-5) | 5.8e-4 (1.5e-1) | 4.9e-3 (1.6e0) | 1.6e-6 (1.7e-6) | 2.3e-3 (1.5e0) |
| 48 | 1.6e-3 (1.6e-3) | 2.1e-6 (2.1e-3) | 9.5e-7 (9.5e-7) | 1.3e-4 (1.3e-4) | 1.7e-3 (1.3e0) | 6.8e-3 (1.4e0) | 9.8e-7 (9.8e-7) | 3.0e-3 (2.0e0) |

Fewest terms with the residual at most

| | Esprit | FastEsprit | I, V, pairs | I, C, pairs | II, V, pairs | II, V, pairs, +M | I, V, single | II, V, single |
|---|---|---|---|---|---|---|---|---|
| 1e-2 | 5 | 5 | 6 | 6 | 6 | 5 | 7 | 7 |
| 1e-3 | 7 | 7 | 10 | 10 | 8 | 8 | 9 | 9 |
| 1e-4 | 9 | 9 | 15 | 15 | 10 | 11 | 10 | 11 |
| 1e-5 | 11 | 11 | 17 | - | 12 | - | 13 | 13 |
| 3e-6 | 24 | 12 | 17 | - | - | - | 13 | - |
| 1e-6 | - | 16 | 20 | - | - | - | 27 | - |

### x^2 exp(-x^2/2), N = 256

Residual (largest error at 4 points per spacing), by terms M

| M | Esprit | FastEsprit | I, V, pairs | I, C, pairs | II, V, pairs | II, V, pairs, +M | I, V, single | II, V, single |
|---|---|---|---|---|---|---|---|---|
| 4 | 6.1e-1 (6.1e-1) | 5.0e-3 (5.1e-3) | 1.6e-2 (1.6e-2) | 1.6e-2 (1.6e-2) | 4.6e-3 (4.9e-3) | 8.3e-3 (8.3e-3) | 2.0e-2 (2.0e-2) | 6.1e-3 (6.1e-3) |
| 8 | 6.1e-1 (6.1e-1) | 3.9e-6 (4.0e-6) | 1.4e-5 (1.4e-5) | 1.6e-5 (1.6e-5) | 1.4e-5 (1.4e-5) | 6.2e-6 (6.4e-6) | 8.8e-6 (8.9e-6) | 1.3e-5 (1.3e-5) |
| 12 | 6.1e-1 (6.1e-1) | 8.1e-6 (8.1e-6) | 1.1e-5 (1.1e-5) | 5.0e-4 (5.3e-4) | 2.8e-5 (1.8e-4) | 7.3e-6 (1.8e-4) | 2.7e-5 (2.7e-5) | 1.2e-5 (3.2e-5) |
| 16 | 6.1e-1 (6.1e-1) | 1.5e-5 (5.7e-4) | 2.1e-5 (2.1e-5) | 4.2e-4 (4.9e-4) | 4.5e-4 (1.1e-2) | 9.4e-4 (1.4e-3) | 9.9e-6 (1.0e-5) | 1.1e-5 (2.8e-3) |
| 20 | 6.1e-1 (6.1e-1) | 2.1e-5 (8.2e-3) | 1.8e-5 (2.0e-5) | 1.6e-4 (2.4e-4) | 7.4e-4 (7.7e-2) | 2.1e-5 (4.2e-3) | 1.8e-5 (1.8e-5) | 7.6e-6 (4.4e-2) |
| 24 | 6.1e-1 (6.1e-1) | 3.1e-5 (2.3e-2) | 8.1e-4 (1.2e-3) | NaN (NaN) | 3.5e-3 (9.1e-2) | 5.6e-3 (6.1e-2) | 1.1e-5 (1.3e-5) | 1.1e-5 (2.2e-2) |
| 28 | 6.1e-1 (6.1e-1) | 1.3e-4 (4.8e0) | 2.0e-5 (2.0e-5) | 5.9e-4 (6.5e-4) | 4.3e-4 (2.0e-2) | 6.1e-3 (8.9e-1) | 1.1e-5 (1.1e-5) | 7.8e-3 (3.1e-2) |
| 32 | 6.1e-1 (6.1e-1) | 4.8e-5 (3.6e-1) | 2.7e-4 (1.5e-3) | 1.3e-3 (7.5e-3) | 7.8e-3 (6.2e-2) | 3.4e-3 (1.2e0) | 2.0e-5 (2.2e-5) | 2.2e-5 (1.5e-1) |

Fewest terms with the residual at most

| | Esprit | FastEsprit | I, V, pairs | I, C, pairs | II, V, pairs | II, V, pairs, +M | I, V, single | II, V, single |
|---|---|---|---|---|---|---|---|---|
| 1e-2 | - | 4 | 5 | 5 | 4 | 4 | 5 | 4 |
| 1e-3 | - | 5 | 7 | 7 | 6 | 6 | 6 | 6 |
| 1e-4 | - | 7 | 7 | 7 | 7 | 7 | 7 | 7 |
| 1e-5 | - | 8 | 11 | - | - | 8 | 8 | 9 |
| 3e-6 | - | - | - | - | - | - | - | - |
| 1e-6 | - | - | - | - | - | - | - | - |

### H0(1+x), complex, N = 1024

Residual (largest error at 4 points per spacing), by terms M

| M | Esprit | FastEsprit | I, V, pairs | I, C, pairs | II, V, pairs | II, V, pairs, +M |
|---|---|---|---|---|---|---|
| 3 | 2.3e-2 (2.3e-2) | 2.3e-2 (2.3e-2) | 4.2e-2 (4.2e-2) | 4.2e-2 (4.2e-2) | 4.0e-2 (4.0e-2) | 3.2e-2 (3.2e-2) |
| 6 | 7.2e-5 (7.2e-5) | 9.0e-5 (9.0e-5) | 2.1e-4 (2.1e-4) | 2.1e-4 (2.1e-4) | 8.0e-5 (8.0e-5) | 1.4e-4 (1.4e-4) |
| 9 | 4.6e-5 (6.2e-5) | 1.7e-5 (1.7e-5) | 1.7e-5 (1.7e-5) | 9.2e-5 (9.2e-5) | 1.7e-4 (1.7e-4) | 4.1e-4 (4.1e-4) |
| 12 | 2.9e-5 (2.1e-2) | 9.9e-6 (9.9e-6) | 4.9e-6 (4.9e-6) | 9.2e-5 (9.2e-5) | 4.7e-3 (1.3e-2) | 2.9e-3 (4.7e-3) |
| 15 | 2.7e-5 (7.0e-2) | 9.9e-6 (4.5e-5) | 1.3e-5 (1.3e-5) | 4.0e-5 (4.2e-5) | 4.5e-3 (1.6e-2) | 6.5e-3 (3.1e-1) |
| 18 | 6.7e-5 (3.5e-2) | 8.7e-6 (1.7e-4) | 4.8e-6 (4.8e-6) | 1.2e-4 (1.2e-4) | 5.5e-3 (3.5e-2) | 9.3e-3 (5.2e-1) |
| 21 | 6.6e-5 (8.6e-2) | 9.6e-6 (1.0e-3) | 2.5e-6 (2.5e-6) | 1.3e-4 (1.3e-4) | 4.2e-3 (8.8e-2) | 1.2e-2 (3.3e0) |
| 24 | 6.6e-5 (8.5e-2) | 7.5e-6 (1.2e-2) | 3.2e-6 (3.2e-6) | 3.7e-5 (3.7e-5) | 5.0e-3 (1.4e0) | 4.9e-3 (2.4e0) |

Fewest terms with the residual at most

| | Esprit | FastEsprit | I, V, pairs | I, C, pairs | II, V, pairs | II, V, pairs, +M |
|---|---|---|---|---|---|---|
| 1e-2 | 4 | 4 | 4 | 4 | 4 | 4 |
| 1e-3 | 5 | 5 | 6 | 6 | 6 | 6 |
| 1e-4 | 6 | 6 | 7 | 7 | 6 | - |
| 1e-5 | - | 8 | 10 | - | - | - |
| 3e-6 | - | - | 16 | - | - | - |
| 1e-6 | - | - | - | - | - | - |

### exp(-x^2/2+1.3ix), complex, N = 256

Residual (largest error at 4 points per spacing), by terms M

| M | Esprit | FastEsprit | I, V, pairs | I, C, pairs | II, V, pairs | II, V, pairs, +M |
|---|---|---|---|---|---|---|
| 4 | 1.1e-1 (1.1e-1) | 1.1e-1 (1.1e-1) | 4.1e-1 (4.1e-1) | 4.1e-1 (4.1e-1) | 1.4e-1 (1.4e-1) | 1.2e-1 (1.2e-1) |
| 8 | 1.0e-3 (1.0e-3) | 1.0e-3 (1.0e-3) | 6.3e-3 (6.3e-3) | 6.3e-3 (6.3e-3) | 2.9e-3 (2.9e-3) | 3.3e-1 (3.3e-1) |
| 12 | 1.4e-5 (1.4e-5) | 5.8e-6 (5.8e-6) | 1.7e-5 (1.7e-5) | 1.9e-5 (1.9e-5) | 2.7e-5 (2.7e-5) | 4.8e-1 (4.8e-1) |
| 16 | 3.4e-5 (6.0e-4) | 1.6e-5 (1.6e-5) | 6.5e-6 (6.6e-6) | 1.4e-4 (1.4e-4) | 4.8e-2 (3.2e-1) | 2.3e-1 (4.0e0) |
| 20 | 3.5e-5 (2.5e-2) | 7.0e-6 (1.9e-4) | 8.5e-6 (8.5e-6) | 7.9e-4 (7.9e-4) | 4.4e-1 (5.1e0) | 4.2e-1 (6.6e-1) |
| 24 | 6.3e-5 (2.6e-1) | 9.9e-6 (7.0e-3) | 6.9e-6 (6.9e-6) | 1.1e-1 (1.1e-1) | 4.1e-1 (1.6e1) | 3.9e-1 (3.9e-1) |
| 28 | 5.4e-5 (1.1e-1) | 2.0e-5 (1.4e-1) | 3.4e-6 (3.4e-6) | 1.1e-3 (1.1e-3) | 4.1e-1 (5.6e0) | 7.5e-1 (5.7e0) |
| 32 | 7.6e-5 (9.8e-2) | 5.0e-5 (8.5e-3) | 7.0e-6 (7.1e-6) | 6.5e-4 (6.5e-4) | 5.9e-1 (2.0e1) | 5.6e-1 (1.5e2) |

Fewest terms with the residual at most

| | Esprit | FastEsprit | I, V, pairs | I, C, pairs | II, V, pairs | II, V, pairs, +M |
|---|---|---|---|---|---|---|
| 1e-2 | 7 | 7 | 8 | 8 | 7 | - |
| 1e-3 | 9 | 9 | 10 | 10 | 9 | - |
| 1e-4 | 10 | 10 | 11 | 11 | 11 | - |
| 1e-5 | - | 12 | 15 | - | - | - |
| 3e-6 | - | - | 31 | - | - | - |
| 1e-6 | - | - | - | - | - | - |

### Dirichlet D50, N = 2000

Residual (largest error at 4 points per spacing), by terms M

| M | Esprit | FastEsprit | I, V, pairs | I, C, pairs | II, V, pairs | II, V, pairs, +M | I, V, single | II, V, single |
|---|---|---|---|---|---|---|---|---|
| 12 | 9.3e-1 (9.3e-1) | 9.3e-1 (9.3e-1) | 9.0e-1 (9.0e-1) | 9.0e-1 (9.0e-1) | 8.4e-1 (8.4e-1) | 5.5e-1 (5.5e-1) | 5.7e-1 (5.7e-1) | 7.1e-1 (7.1e-1) |
| 20 | 5.7e-2 (5.7e-2) | 6.7e-2 (6.7e-2) | 3.8e-1 (3.8e-1) | 3.8e-1 (3.8e-1) | 2.5e-1 (2.5e-1) | 7.5e-2 (7.5e-2) | 1.5e-1 (1.5e-1) | 2.8e-1 (2.8e-1) |
| 28 | 2.0e-1 (2.0e-1) | 2.1e-1 (2.1e-1) | 2.9e-1 (2.9e-1) | 2.9e-1 (2.9e-1) | 2.8e-1 (2.8e-1) | 1.9e-1 (1.9e-1) | 3.4e-1 (3.4e-1) | 3.6e-1 (3.6e-1) |
| 36 | 2.3e-1 (1.5e0) | 2.5e-1 (2.5e-1) | 3.6e-1 (3.6e-1) | 3.6e-1 (3.6e-1) | 2.3e-1 (2.3e-1) | 1.8e-1 (1.8e-1) | 2.2e-1 (2.2e-1) | 3.1e-1 (3.1e-1) |
| 44 | 1.8e-1 (1.1e0) | 2.2e-1 (4.0e-1) | 1.3e-1 (1.3e-1) | 1.3e-1 (1.3e-1) | 3.7e-1 (1.6e1) | 2.5e-1 (6.5e-1) | 1.2e-1 (1.2e-1) | 2.4e-1 (1.5e0) |
| 52 | 2.6e-1 (2.7e-1) | 2.5e-1 (9.7e-1) | 2.0e-1 (2.0e-1) | 2.0e-1 (2.0e-1) | 1.7e-1 (7.5e-1) | 1.3e-1 (3.3e0) | 2.3e-1 (2.3e-1) | 2.1e-1 (3.3e0) |
| 60 | 2.9e-1 (2.9e0) | 2.0e-1 (1.4e0) | 1.5e-1 (1.5e-1) | 1.5e-1 (1.5e-1) | 2.6e-1 (7.4e-1) | 3.0e-1 (3.0e-1) | 1.1e-1 (1.1e-1) | 8.9e-1 (3.0e0) |

Fewest terms with the residual at most

| | Esprit | FastEsprit | I, V, pairs | I, C, pairs | II, V, pairs | II, V, pairs, +M | I, V, single | II, V, single |
|---|---|---|---|---|---|---|---|---|
| 1e-2 | - | - | - | - | - | - | - | - |
| 1e-3 | - | - | - | - | - | - | - | - |
| 1e-4 | - | - | - | - | - | - | - | - |
| 1e-5 | - | - | - | - | - | - | - | - |
| 3e-6 | - | - | - | - | - | - | - | - |
| 1e-6 | - | - | - | - | - | - | - | - |

## Time of one fit in ms (median of 3 or more, one thread, setup included)

Samples: M / 2 damped real pairs with noise of 1e-9, M terms given. FastEsprit with eps = 1e-7, Esprit with the window N / 2.

| N | M | FastEsprit | Esprit | I | II | I, complex arithmetic |
|---|---|---|---|---|---|---|
| 256 | 8 | 0.042 (7.1e-10) | 1.313 (7.1e-10) | 0.172 (2.7e-9) | 0.212 (1.7e-9) | 0.358 (6.9e-10) |
| 256 | 16 | 0.109 (3.5e-10) | 1.338 (3.5e-10) | 0.525 (1.5e-9) | 0.643 (5.6e-10) | 1.253 (3.9e-10) |
| 256 | 32 | 0.330 (1.7e-10) | 1.512 (1.7e-10) | 1.898 (6.2e-10) | 2.272 (2.1e-10) | 5.442 (1.7e-10) |
| 256 | 64 | 0.458 (4.4e-8) | 2.542 (8.6e-11) | 8.251 (1.8e-10) | 9.793 (1.4e-10) | 26.629 (7.6e-11) |
| 1024 | 8 | 0.129 (1.0e-9) | 39.944 (1.0e-9) | 0.573 (1.0e-9) | 0.757 (1.0e-9) | 1.291 (1.0e-9) |
| 1024 | 16 | 0.282 (4.9e-10) | 40.563 (4.9e-10) | 1.708 (5.0e-10) | 2.200 (5.0e-10) | 4.751 (4.9e-10) |
| 1024 | 32 | 0.775 (2.4e-10) | 41.657 (2.4e-10) | 6.575 (2.5e-9) | 7.876 (2.1e-9) | 21.152 (2.6e-10) |
| 1024 | 64 | 2.552 (1.3e-10) | 43.778 (1.3e-10) | 28.759 (1.4e-7) | 33.537 (7.7e-10) | 107.025 (4.1e-10) |
| 4096 | 8 | 0.542 (1.0e-9) | - | 2.242 (1.0e-9) | 2.930 (1.0e-9) | 5.212 (1.0e-9) |
| 4096 | 16 | 1.136 (5.0e-10) | - | 7.053 (4.7e-10) | 8.796 (5.0e-10) | 18.836 (5.1e-10) |
| 4096 | 32 | 2.871 (2.3e-10) | - | 25.224 (4.0e-10) | 31.027 (2.3e-10) | 83.163 (2.4e-10) |
| 4096 | 64 | 8.176 (1.1e-10) | - | 111.962 (1.2e-9) | 129.478 (7.5e-10) | 420.229 (3.8e-10) |
| 16384 | 8 | 2.350 (1.0e-9) | - | 8.996 (1.0e-9) | 12.088 (1.0e-9) | 19.923 (1.0e-9) |
| 16384 | 16 | 4.635 (5.2e-10) | - | 28.539 (2.4e-7) | 36.074 (2.9e-8) | 74.644 (5.2e-10) |
| 16384 | 32 | 11.926 (2.6e-10) | - | 104.476 (2.6e-10) | 131.100 (2.6e-10) | 336.493 (2.6e-10) |
| 65536 | 8 | 10.476 (1.1e-9) | - | 36.021 (1.1e-9) | 48.693 (1.1e-9) | 80.686 (1.1e-9) |
| 65536 | 16 | 21.469 (5.3e-10) | - | 110.281 (9.1e-7) | 143.205 (1.3e-6) | 295.662 (5.3e-10) |
| 65536 | 32 | 53.130 (2.6e-10) | - | 416.786 (2.7e-10) | 518.932 (2.7e-10) | 1347.997 (2.7e-10) |

