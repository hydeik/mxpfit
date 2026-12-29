# Accuracy of the chosen updated QR (issue #175)

Measurement on top of the harness of #169 (b5fd05a) and the repair of #170 (a9d2661), not to be merged. The results are for arm64 (Apple M4 Pro). **Those for x86-64 are still missing**; the workflow `check-updated-qr.yml` computes them.

```text
cargo run --release --example measure_accuracy -- steps f64 10 > out/steps-f64.tsv    # and f32, c32, c64
cargo run --release --example measure_accuracy -- fits f64 100 > out/fits-f64.tsv
python3 examples/check_updated_qr.py out
```

- `chosen`: the form taken in #172, with the Cauchy columns kept; `no cache`: without them. `updated`: the prototype of #164 without the repair, as a control in the steps only.
- `svd`, `svd-again`, `fresh`, `/roots64`: as in `measure_accuracy.results.md`.
- 100 trials for each cell and 50 for a random sum; the steps are those of 10 trials, and of one for a random sum.

## Findings on arm64

1. **Criterion (1) is met** for all four scalars: the largest excess of `chosen` is 3.8 `u ||L||`, against the limit of 10.
2. **No breakdown of the orthogonality is left.** The largest loss is 556 `u`. The control still breaks down in the same run, with up to `1.6e17 u`.
3. **Criterion (2) is met in double precision**: no judged cell of `f64` or `Complex<f64>` is beyond the limits, also with 1000 trials for the critical ones. The nearest is the Dirichlet kernel in `f64`, ESPIRA-I, `eps = 1e-12`, at 65 % of the limit with 100 trials.
4. **Where `eps` is raised to `100 u`** (not judged), 4 cells of `f64` are beyond the limits. `fresh` shares 3 of them; the fourth is `H0(1+x)` with ESPIRA-I, with a median of 7.8 against 1.3 with 1000 trials.
5. **The Cauchy columns are not at fault in double precision**: the counts are the same without them. In `f32` they may cost some accuracy: with 1000 trials 3 judged cells are beyond the limits against 1 without them and 1 for `fresh`.
6. **Single precision (for #173)**: `f32` does not meet criterion (2) in the precision of the samples, nor does `fresh`. With the selection and the roots in `f64`, 4 judged `f32` cells are beyond the limits, the same for all factorizations including `svd`; there fewer support points are taken in 3 of them. `Complex<f32>` has none in either form.
7. **Failed fits**: ESPIRA-II in `Complex<f32>` fails in single trials of seeds 119 and 131. The baseline fails there too, so the QR is not the cause. The error was not examined.

## All cases on arm64

### Criterion (1) and the orthogonality, over all steps

Largest excess in `u ||L||`, where the smallest singular value is at most `0.01 ||L||` (small) and above it (large; the reference is uncertain by about 3 there), largest error of a singular value in `u ||L||`, largest loss of orthogonality in `u`, and the cases with a loss above `10000 u`.

| type | method | steps | rebuilds | failed | small | large | meets (1) | values | loss | broken down |
|---|---|---|---|---|---|---|---|---|---|---|
| f32 | svd | 4103 | 0 | 0 | 3.75 | 0.238 | yes | 22.8 | - | none |
| f32 | fresh | 4071 | 0 | 0 | 3.33 | 0.233 | yes | 9.31 | - | none |
| f32 | updated | 4083 | 107 | 0 | 2.92 | 0.233 | yes | 54.1 | 7.26e+06 | complex Gaussian; Dirichlet kernel |
| f32 | chosen | 4079 | 200 | 0 | 3.77 | 0.293 | yes | 12.5 | 224 | none |
| f32 | chosen, no cache | 4074 | 201 | 0 | 3.77 | 0.293 | yes | 12.5 | 224 | none |
| f64 | svd | 4961 | 0 | 0 | 2.34 | 2.93 | yes | 0 | - | none |
| f64 | fresh | 4965 | 0 | 0 | 1.82 | 2.93 | yes | 13.3 | - | none |
| f64 | updated | 4944 | 167 | 0 | 1.72 | 2.86 | yes | 260 | 4.5e+15 | J0(100 pi x); sinc; Dirichlet kernel; seed 48; 2 more |
| f64 | chosen | 4955 | 300 | 0 | 2.55 | 2.93 | yes | 15.2 | 220 | none |
| f64 | chosen, no cache | 4964 | 300 | 0 | 2.55 | 2.93 | yes | 15.2 | 220 | none |
| c32 | svd | 5175 | 0 | 0 | 3.21 | 1.56e-05 | yes | 10.7 | - | none |
| c32 | fresh | 5173 | 0 | 0 | 2.11 | 1.83e-05 | yes | 4.46 | - | none |
| c32 | updated | 5179 | 21 | 0 | 1.68 | 2.02e-05 | yes | 221 | 8.39e+06 | Dirichlet kernel; seed 98; seed 104; seed 199 |
| c32 | chosen | 5184 | 75 | 0 | 2.04 | 4.73e-05 | yes | 93.1 | 491 | none |
| c32 | chosen, no cache | 5178 | 74 | 0 | 2.04 | 4.73e-05 | yes | 93.1 | 491 | none |
| c64 | svd | 7196 | 0 | 0 | 2.83 | 1.58 | yes | 0 | - | none |
| c64 | fresh | 7188 | 0 | 0 | 1.92 | 2.37 | yes | 13.7 | - | none |
| c64 | updated | 7173 | 67 | 0 | 95.9 | 1.58 | **no** | 1.87e+09 | 1.64e+17 | J0(100 pi x); sinc; sinc, zero imaginary part; complex Gaussian; 2 more |
| c64 | chosen | 7169 | 187 | 0 | 1 | 1.33 | yes | 16.4 | 556 | none |
| c64 | chosen, no cache | 7171 | 183 | 0 | 1 | 1.33 | yes | 16.4 | 556 | none |

### Criterion (2), whole fits

Cells (a case, a variant and an `eps`) whose median or 90th percentile of the residual / `eps` is above 5 times that of `svd` and above 2. `svd-again` is the baseline with other moves of the samples, so its count is that of chance.

| type | method | beyond, judged | beyond, `eps` raised to `100 u` | failed fits |
|---|---|---|---|---|
| f32 | svd-again | 0 of 1338 | 1 of 446 | 0 |
| f32 | fresh | 2 of 1338 | 4 of 446 | 0 |
| f32 | chosen | 2 of 1338 | 3 of 446 | 0 |
| f32 | chosen, no cache | 1 of 1338 | 4 of 446 | 0 |
| f32 | svd/roots64 | 4 of 1338 | 2 of 446 | 0 |
| f32 | fresh/roots64 | 4 of 1338 | 2 of 446 | 0 |
| f32 | chosen/roots64 | 4 of 1338 | 2 of 446 | 0 |
| f32 | chosen/roots64, no cache | 4 of 1338 | 2 of 446 | 0 |
| f64 | svd-again | 0 of 1338 | 2 of 446 | 0 |
| f64 | fresh | 0 of 1338 | 3 of 446 | 0 |
| f64 | chosen | 0 of 1338 | 4 of 446 | 0 |
| f64 | chosen, no cache | 0 of 1338 | 4 of 446 | 0 |
| c32 | svd-again | 1 of 1344 | 0 of 448 | 1 |
| c32 | fresh | 0 of 1344 | 0 of 448 | 2 |
| c32 | chosen | 0 of 1344 | 0 of 448 | 2 |
| c32 | chosen, no cache | 0 of 1344 | 0 of 448 | 2 |
| c32 | svd/roots64 | 0 of 1344 | 0 of 448 | 0 |
| c32 | fresh/roots64 | 0 of 1344 | 0 of 448 | 0 |
| c32 | chosen/roots64 | 0 of 1344 | 0 of 448 | 0 |
| c32 | chosen/roots64, no cache | 0 of 1344 | 0 of 448 | 0 |
| c64 | svd-again | 0 of 1344 | 0 of 448 | 0 |
| c64 | fresh | 0 of 1344 | 1 of 448 | 0 |
| c64 | chosen | 0 of 1344 | 0 of 448 | 0 |
| c64 | chosen, no cache | 0 of 1344 | 0 of 448 | 0 |

Judged cells beyond the limits, as median / 90th percentile / largest:

| type | variant | case | eps | method | svd | method | points | terms |
|---|---|---|---|---|---|---|---|---|
| f32 | I | 1/(1+x) | 1e-4 | chosen/roots64 | 0.759 / 1.24 / 1.78 | 7.21 / 7.21 / 7.22 | 5 -> 4 | 3 -> 2 |
| f32 | I | 1/(1+x) | 1e-4 | chosen/roots64, no cache | 0.759 / 1.24 / 1.78 | 7.21 / 7.21 / 7.22 | 5 -> 4 | 3 -> 2 |
| f32 | I | 1/(1+x) | 1e-4 | fresh/roots64 | 0.759 / 1.24 / 1.78 | 7.21 / 7.21 / 7.22 | 5 -> 4 | 3 -> 2 |
| f32 | I | 1/(1+x) | 1e-4 | svd/roots64 | 0.759 / 1.24 / 1.78 | 7.21 / 7.21 / 7.22 | 5 -> 4 | 3 -> 2 |
| f32 | I | J0(100 pi x) | 1e-4 | chosen/roots64 | 0.621 / 1.85 / 2.54 | 5.52 / 5.52 / 5.52 | 17 -> 13 | 15 -> 12 |
| f32 | I | J0(100 pi x) | 1e-4 | chosen/roots64, no cache | 0.621 / 1.85 / 2.54 | 5.52 / 5.52 / 5.52 | 17 -> 13 | 15 -> 12 |
| f32 | I | J0(100 pi x) | 1e-4 | fresh/roots64 | 0.621 / 1.85 / 2.54 | 5.52 / 5.52 / 5.52 | 17 -> 13 | 15 -> 12 |
| f32 | I | J0(100 pi x) | 1e-4 | svd/roots64 | 0.621 / 1.85 / 2.54 | 5.52 / 5.52 / 5.52 | 17 -> 13 | 15 -> 12 |
| f32 | I | complex Gaussian | 1e-2 | chosen/roots64 | 0.464 / 3.8 / 3.81 | 3.8 / 3.8 / 3.8 | 10 -> 11 | 9 -> 9 |
| f32 | I | complex Gaussian | 1e-2 | chosen/roots64, no cache | 0.464 / 3.8 / 3.81 | 3.8 / 3.8 / 3.8 | 10 -> 11 | 9 -> 9 |
| f32 | I | complex Gaussian | 1e-2 | fresh | 0.464 / 3.8 / 3.81 | 3.8 / 3.81 / 3.81 | 10 -> 11 | 9 -> 9 |
| f32 | I | complex Gaussian | 1e-2 | fresh/roots64 | 0.464 / 3.8 / 3.81 | 3.8 / 3.8 / 3.8 | 10 -> 11 | 9 -> 9 |
| f32 | I | complex Gaussian | 1e-2 | svd/roots64 | 0.464 / 3.8 / 3.81 | 3.8 / 3.8 / 3.8 | 10 -> 11 | 9 -> 9 |
| f32 | I | sinc | 1e-4 | chosen | 0.348 / 0.511 / 2.57 | 0.535 / 4.26 / 17.5 | 13 -> 12 | 11 -> 11 |
| f32 | I | sinc | 1e-4 | chosen, no cache | 0.348 / 0.511 / 2.57 | 0.391 / 5.3 / 10.8 | 13 -> 12 | 11 -> 11 |
| f32 | I | sinc | 1e-4 | fresh | 0.348 / 0.511 / 2.57 | 0.397 / 5.31 / 16.5 | 13 -> 11 | 11 -> 10 |
| f32 | II | J0(100 pi x) | 1e-4 | chosen | 0.399 / 0.7 / 2.05 | 0.452 / 8.51 / 8.53 | 17 -> 15 | 14 -> 14 |
| f32 | II | J0(100 pi x) | 1e-4 | chosen/roots64 | 0.399 / 0.7 / 2.05 | 8.51 / 8.52 / 8.52 | 17 -> 13 | 14 -> 12 |
| f32 | II | J0(100 pi x) | 1e-4 | chosen/roots64, no cache | 0.399 / 0.7 / 2.05 | 8.51 / 8.52 / 8.52 | 17 -> 13 | 14 -> 12 |
| f32 | II | J0(100 pi x) | 1e-4 | fresh/roots64 | 0.399 / 0.7 / 2.05 | 8.51 / 8.52 / 8.52 | 17 -> 13 | 14 -> 12 |
| f32 | II | J0(100 pi x) | 1e-4 | svd/roots64 | 0.399 / 0.7 / 2.05 | 8.51 / 8.52 / 8.52 | 17 -> 13 | 14 -> 12 |
| c32 | II | seed 119 | 1e-2 | svd-again | 0.553 / 0.553 / 0.554 | 0.553 / 0.554 / 0.554 | 10 -> 10 | 9 -> 9 |

The same with `eps` raised to `100 u`, as median / 90th percentile / largest:

| type | variant | case | eps | method | svd | method | points | terms |
|---|---|---|---|---|---|---|---|---|
| f32 | I | 1/(1+x) | 1e-9 | chosen | 0.385 / 7.25 / 81.9 | 3.1 / 48.1 / 95.4 | 7 -> 5 | 6 -> 3 |
| f32 | I | 1/(1+x) | 1e-9 | chosen, no cache | 0.385 / 7.25 / 81.9 | 3.1 / 48.1 / 95.4 | 7 -> 5 | 6 -> 3 |
| f32 | I | 1/(1+x) | 1e-9 | fresh | 0.385 / 7.25 / 81.9 | 2.9 / 68.5 / 120 | 7 -> 5 | 6 -> 3 |
| f32 | I | 1/(1+x) | 1e-9 | svd-again | 0.385 / 7.25 / 81.9 | 2.53 / 12.3 / 105 | 7 -> 5 | 6 -> 4 |
| f32 | I | sinc | 1e-9 | chosen, no cache | 0.457 / 3.16 / 3.38 | 2.34 / 3.19 / 13.5 | 17 -> 13 | 15 -> 11 |
| f32 | I | sinc | 1e-9 | chosen/roots64 | 0.457 / 3.16 / 3.38 | 3.06 / 3.12 / 3.73 | 17 -> 12 | 15 -> 11 |
| f32 | I | sinc | 1e-9 | chosen/roots64, no cache | 0.457 / 3.16 / 3.38 | 3.06 / 3.12 / 3.73 | 17 -> 12 | 15 -> 11 |
| f32 | I | sinc | 1e-9 | fresh | 0.457 / 3.16 / 3.38 | 2.77 / 3.77 / 27.5 | 17 -> 13 | 15 -> 11 |
| f32 | I | sinc | 1e-9 | fresh/roots64 | 0.457 / 3.16 / 3.38 | 3.06 / 3.12 / 3.73 | 17 -> 12 | 15 -> 11 |
| f32 | I | sinc | 1e-9 | svd/roots64 | 0.457 / 3.16 / 3.38 | 3.06 / 3.12 / 3.73 | 17 -> 12 | 15 -> 11 |
| f32 | I | seed 170 | 1e-9 | chosen | 1.42 / 13 / 19.5 | 13.8 / 21.8 / 29.3 | 10 -> 8 | 9 -> 6 |
| f32 | I | seed 170 | 1e-9 | chosen, no cache | 1.42 / 13 / 19.5 | 13.8 / 21.8 / 29.3 | 10 -> 8 | 9 -> 6 |
| f32 | I | seed 170 | 1e-9 | fresh | 1.42 / 13 / 19.5 | 14.3 / 20.5 / 23.3 | 10 -> 8 | 9 -> 6 |
| f32 | I | seed 69 | 1e-9 | chosen | 4.39 / 20.9 / 79.7 | 27.5 / 62.7 / 99.5 | 26 -> 24 | 24 -> 22 |
| f32 | I | seed 69 | 1e-9 | chosen, no cache | 4.39 / 20.9 / 79.7 | 28.9 / 65.8 / 99.5 | 26 -> 24 | 24 -> 22 |
| f32 | I | seed 69 | 1e-9 | fresh | 4.39 / 20.9 / 79.7 | 25 / 68.6 / 106 | 26 -> 24 | 24 -> 22 |
| f32 | II | x^2 exp(-x^2/2) | 1e-9 | chosen/roots64 | 0.775 / 6.33 / 6.8 | 6.01 / 6.5 / 6.83 | 9 -> 8 | 8 -> 7 |
| f32 | II | x^2 exp(-x^2/2) | 1e-9 | chosen/roots64, no cache | 0.775 / 6.33 / 6.8 | 6.01 / 6.5 / 6.83 | 9 -> 8 | 8 -> 7 |
| f32 | II | x^2 exp(-x^2/2) | 1e-9 | fresh/roots64 | 0.775 / 6.33 / 6.8 | 6.01 / 6.5 / 6.83 | 9 -> 8 | 8 -> 7 |
| f32 | II | x^2 exp(-x^2/2) | 1e-9 | svd/roots64 | 0.775 / 6.33 / 6.8 | 6.01 / 6.5 / 6.83 | 9 -> 8 | 8 -> 7 |
| f64 | I | H0(1+x) | 1e-17 | chosen | 1.05 / 9.99 / 15.7 | 7.17 / 21.8 / 47.1 | 27 -> 25 | 25 -> 24 |
| f64 | I | H0(1+x) | 1e-17 | chosen, no cache | 1.05 / 9.99 / 15.7 | 9.07 / 23.9 / 47.1 | 27 -> 25 | 25 -> 24 |
| f64 | I | seed 69 | 1e-17 | chosen | 6.56 / 21.4 / 109 | 53.2 / 131 / 198 | 28 -> 26 | 26 -> 25 |
| f64 | I | seed 69 | 1e-17 | chosen, no cache | 6.56 / 21.4 / 109 | 53.2 / 131 / 198 | 28 -> 26 | 26 -> 25 |
| f64 | I | seed 69 | 1e-17 | fresh | 6.56 / 21.4 / 109 | 37.8 / 138 / 241 | 28 -> 26 | 26 -> 25 |
| f64 | II | H0(1+x) | 1e-17 | svd-again | 4.53e+03 / 1.14e+04 / 9.2e+04 | 5.49e+03 / 7.43e+04 / 8.88e+04 | 27 -> 27 | 21 -> 21 |
| f64 | II | complex Gaussian | 1e-17 | chosen | 4.85e+05 / 5.43e+06 / 1.46e+09 | 4.81e+05 / 1.21e+08 / 1.46e+09 | 26 -> 26 | 24 -> 24 |
| f64 | II | complex Gaussian | 1e-17 | chosen, no cache | 4.85e+05 / 5.43e+06 / 1.46e+09 | 4.77e+05 / 1.2e+08 / 1.45e+09 | 26 -> 26 | 24 -> 24 |
| f64 | II | complex Gaussian | 1e-17 | fresh | 4.85e+05 / 5.43e+06 / 1.46e+09 | 4.78e+05 / 1.21e+08 / 1.45e+09 | 26 -> 26 | 24 -> 24 |
| f64 | II | sinc | 1e-17 | chosen | 4.47e+03 / 1.06e+04 / 1.53e+05 | 4.6e+03 / 1.23e+05 / 2.64e+05 | 26 -> 26 | 21 -> 21 |
| f64 | II | sinc | 1e-17 | chosen, no cache | 4.47e+03 / 1.06e+04 / 1.53e+05 | 4.89e+03 / 1.12e+05 / 1.7e+05 | 26 -> 26 | 21 -> 21 |
| f64 | II | sinc | 1e-17 | fresh | 4.47e+03 / 1.06e+04 / 1.53e+05 | 4.89e+03 / 1.33e+05 / 1.99e+05 | 26 -> 26 | 21 -> 21 |
| f64 | II | sinc | 1e-17 | svd-again | 4.47e+03 / 1.06e+04 / 1.53e+05 | 4.58e+03 / 9.8e+04 / 1.74e+05 | 26 -> 26 | 21 -> 21 |
| c64 | II | complex Gaussian | 1e-17 | fresh | 1.3e+04 / 1.96e+04 / 8.13e+05 | 7.35e+05 / 9.26e+05 / 1.12e+06 | 23 -> 24 | 21 -> 21 |

## Selected cases with 1000 trials on arm64

### Criterion (2), whole fits

Cells (a case, a variant and an `eps`) whose median or 90th percentile of the residual / `eps` is above 5 times that of `svd` and above 2. `svd-again` is the baseline with other moves of the samples, so its count is that of chance.

| type | method | beyond, judged | beyond, `eps` raised to `100 u` | failed fits |
|---|---|---|---|---|
| f32 | svd-again | 0 of 24 | 0 of 8 | 0 |
| f32 | fresh | 1 of 24 | 2 of 8 | 0 |
| f32 | chosen | 3 of 24 | 1 of 8 | 0 |
| f32 | chosen, no cache | 1 of 24 | 2 of 8 | 0 |
| f32 | svd/roots64 | 4 of 24 | 1 of 8 | 0 |
| f32 | fresh/roots64 | 4 of 24 | 1 of 8 | 0 |
| f32 | chosen/roots64 | 4 of 24 | 1 of 8 | 0 |
| f32 | chosen/roots64, no cache | 4 of 24 | 1 of 8 | 0 |
| f64 | svd-again | 0 of 30 | 2 of 10 | 0 |
| f64 | fresh | 0 of 30 | 3 of 10 | 0 |
| f64 | chosen | 0 of 30 | 4 of 10 | 0 |
| f64 | chosen, no cache | 0 of 30 | 4 of 10 | 0 |
| c64 | svd-again | 0 of 6 | 0 of 2 | 0 |
| c64 | fresh | 0 of 6 | 0 of 2 | 0 |
| c64 | chosen | 0 of 6 | 0 of 2 | 0 |
| c64 | chosen, no cache | 0 of 6 | 0 of 2 | 0 |

Judged cells beyond the limits, as median / 90th percentile / largest:

| type | variant | case | eps | method | svd | method | points | terms |
|---|---|---|---|---|---|---|---|---|
| f32 | I | 1/(1+x) | 1e-4 | chosen/roots64 | 0.73 / 1.35 / 7.22 | 7.21 / 7.21 / 7.22 | 5 -> 4 | 3 -> 2 |
| f32 | I | 1/(1+x) | 1e-4 | chosen/roots64, no cache | 0.73 / 1.35 / 7.22 | 7.21 / 7.21 / 7.22 | 5 -> 4 | 3 -> 2 |
| f32 | I | 1/(1+x) | 1e-4 | fresh/roots64 | 0.73 / 1.35 / 7.22 | 7.21 / 7.21 / 7.22 | 5 -> 4 | 3 -> 2 |
| f32 | I | 1/(1+x) | 1e-4 | svd/roots64 | 0.73 / 1.35 / 7.22 | 7.21 / 7.21 / 7.22 | 5 -> 4 | 3 -> 2 |
| f32 | I | J0(100 pi x) | 1e-4 | chosen/roots64 | 0.76 / 1.93 / 3.42 | 5.52 / 5.52 / 5.53 | 17 -> 13 | 14 -> 12 |
| f32 | I | J0(100 pi x) | 1e-4 | chosen/roots64, no cache | 0.76 / 1.93 / 3.42 | 5.52 / 5.52 / 5.53 | 17 -> 13 | 14 -> 12 |
| f32 | I | J0(100 pi x) | 1e-4 | fresh/roots64 | 0.76 / 1.93 / 3.42 | 5.52 / 5.52 / 5.53 | 17 -> 13 | 14 -> 12 |
| f32 | I | J0(100 pi x) | 1e-4 | svd/roots64 | 0.76 / 1.93 / 3.42 | 5.52 / 5.52 / 5.53 | 17 -> 13 | 14 -> 12 |
| f32 | I | complex Gaussian | 1e-2 | chosen/roots64 | 0.464 / 3.8 / 3.81 | 3.8 / 3.8 / 3.8 | 10 -> 11 | 9 -> 9 |
| f32 | I | complex Gaussian | 1e-2 | chosen/roots64, no cache | 0.464 / 3.8 / 3.81 | 3.8 / 3.8 / 3.8 | 10 -> 11 | 9 -> 9 |
| f32 | I | complex Gaussian | 1e-2 | fresh/roots64 | 0.464 / 3.8 / 3.81 | 3.8 / 3.8 / 3.8 | 10 -> 11 | 9 -> 9 |
| f32 | I | complex Gaussian | 1e-2 | svd/roots64 | 0.464 / 3.8 / 3.81 | 3.8 / 3.8 / 3.8 | 10 -> 11 | 9 -> 9 |
| f32 | I | sinc | 1e-3 | chosen | 0.483 / 0.636 / 1.96 | 0.636 / 3.24 / 7.44 | 11 -> 9 | 9 -> 8 |
| f32 | I | sinc | 1e-4 | chosen | 0.353 / 0.552 / 2.57 | 0.48 / 4.89 / 52 | 13 -> 13 | 11 -> 11 |
| f32 | I | sinc | 1e-4 | chosen, no cache | 0.353 / 0.552 / 2.57 | 0.392 / 4.43 / 26.3 | 13 -> 12 | 11 -> 11 |
| f32 | I | sinc | 1e-4 | fresh | 0.353 / 0.552 / 2.57 | 0.382 / 4.62 / 17.9 | 13 -> 12 | 11 -> 11 |
| f32 | II | J0(100 pi x) | 1e-4 | chosen | 0.376 / 0.858 / 2.06 | 0.441 / 8.51 / 8.57 | 17 -> 15 | 14 -> 14 |
| f32 | II | J0(100 pi x) | 1e-4 | chosen/roots64 | 0.376 / 0.858 / 2.06 | 8.51 / 8.52 / 8.52 | 17 -> 13 | 14 -> 12 |
| f32 | II | J0(100 pi x) | 1e-4 | chosen/roots64, no cache | 0.376 / 0.858 / 2.06 | 8.51 / 8.52 / 8.52 | 17 -> 13 | 14 -> 12 |
| f32 | II | J0(100 pi x) | 1e-4 | fresh/roots64 | 0.376 / 0.858 / 2.06 | 8.51 / 8.52 / 8.52 | 17 -> 13 | 14 -> 12 |
| f32 | II | J0(100 pi x) | 1e-4 | svd/roots64 | 0.376 / 0.858 / 2.06 | 8.51 / 8.52 / 8.52 | 17 -> 13 | 14 -> 12 |

The same with `eps` raised to `100 u`, as median / 90th percentile / largest:

| type | variant | case | eps | method | svd | method | points | terms |
|---|---|---|---|---|---|---|---|---|
| f32 | I | 1/(1+x) | 1e-9 | chosen | 0.57 / 12.8 / 130 | 2.89 / 58.8 / 139 | 7 -> 5 | 5 -> 3 |
| f32 | I | 1/(1+x) | 1e-9 | chosen, no cache | 0.57 / 12.8 / 130 | 2.89 / 58.8 / 139 | 7 -> 5 | 5 -> 3 |
| f32 | I | 1/(1+x) | 1e-9 | fresh | 0.57 / 12.8 / 130 | 3.25 / 60.8 / 184 | 7 -> 5 | 5 -> 3 |
| f32 | I | sinc | 1e-9 | chosen, no cache | 0.496 / 3.2 / 6.21 | 2.83 / 3.52 / 47.6 | 17 -> 13 | 15 -> 11 |
| f32 | I | sinc | 1e-9 | chosen/roots64 | 0.496 / 3.2 / 6.21 | 3.06 / 3.12 / 3.75 | 17 -> 12 | 15 -> 11 |
| f32 | I | sinc | 1e-9 | chosen/roots64, no cache | 0.496 / 3.2 / 6.21 | 3.06 / 3.12 / 3.75 | 17 -> 12 | 15 -> 11 |
| f32 | I | sinc | 1e-9 | fresh | 0.496 / 3.2 / 6.21 | 2.95 / 3.73 / 49.4 | 17 -> 13 | 15 -> 11 |
| f32 | I | sinc | 1e-9 | fresh/roots64 | 0.496 / 3.2 / 6.21 | 3.06 / 3.12 / 3.75 | 17 -> 12 | 15 -> 11 |
| f32 | I | sinc | 1e-9 | svd/roots64 | 0.496 / 3.2 / 6.21 | 3.06 / 3.12 / 3.75 | 17 -> 12 | 15 -> 11 |
| f64 | I | H0(1+x) | 1e-17 | chosen | 1.27 / 10.5 / 44.7 | 7.75 / 21.5 / 49.8 | 27 -> 25 | 25 -> 24 |
| f64 | I | H0(1+x) | 1e-17 | chosen, no cache | 1.27 / 10.5 / 44.7 | 8.13 / 21.5 / 49.8 | 27 -> 25 | 25 -> 24 |
| f64 | I | seed 69 | 1e-17 | chosen | 6.45 / 28.7 / 206 | 43.5 / 123 / 258 | 28 -> 26 | 26 -> 25 |
| f64 | I | seed 69 | 1e-17 | chosen, no cache | 6.45 / 28.7 / 206 | 43.5 / 123 / 258 | 28 -> 26 | 26 -> 25 |
| f64 | I | seed 69 | 1e-17 | fresh | 6.45 / 28.7 / 206 | 44.6 / 116 / 241 | 28 -> 26 | 26 -> 25 |
| f64 | II | H0(1+x) | 1e-17 | svd-again | 4.47e+03 / 1.05e+04 / 9.2e+04 | 5.32e+03 / 5.49e+04 / 9.31e+04 | 27 -> 27 | 21 -> 21 |
| f64 | II | complex Gaussian | 1e-17 | chosen | 4.83e+05 / 5.49e+06 / 1.46e+09 | 4.73e+05 / 1.2e+08 / 1.46e+09 | 26 -> 26 | 24 -> 24 |
| f64 | II | complex Gaussian | 1e-17 | chosen, no cache | 4.83e+05 / 5.49e+06 / 1.46e+09 | 4.72e+05 / 1.2e+08 / 1.46e+09 | 26 -> 26 | 24 -> 24 |
| f64 | II | complex Gaussian | 1e-17 | fresh | 4.83e+05 / 5.49e+06 / 1.46e+09 | 4.73e+05 / 1.2e+08 / 1.46e+09 | 26 -> 26 | 24 -> 24 |
| f64 | II | sinc | 1e-17 | chosen | 4.37e+03 / 1.05e+04 / 2.1e+05 | 4.46e+03 / 1.09e+05 / 2.64e+05 | 26 -> 26 | 21 -> 21 |
| f64 | II | sinc | 1e-17 | chosen, no cache | 4.37e+03 / 1.05e+04 / 2.1e+05 | 4.52e+03 / 1.18e+05 / 2.2e+05 | 26 -> 26 | 21 -> 21 |
| f64 | II | sinc | 1e-17 | fresh | 4.37e+03 / 1.05e+04 / 2.1e+05 | 4.49e+03 / 1.15e+05 / 2.05e+05 | 26 -> 26 | 21 -> 21 |
| f64 | II | sinc | 1e-17 | svd-again | 4.37e+03 / 1.05e+04 / 2.1e+05 | 4.21e+03 / 5.74e+04 / 1.84e+05 | 26 -> 26 | 21 -> 21 |
