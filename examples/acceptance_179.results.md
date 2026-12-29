# Acceptance of `FastI` and `FastII` (issue #179)

The conditions are those under "Acceptance" of issue #164. Measurement only, not to be merged.

- **Code**: `feat/179-fast-variants` at 3cace6b. This branch adds only the harness, its judge, the workflow and this file. After the measurement on arm64 the branch was merged with 6d65c5e, whose fits are identical to those of 3cace6b in every bit compared by `tools/compare` and equally fast (median ratio of the times 0.997); the measurement on x86-64 is of 6d65c5e.
- **Machine**: Apple M4 Pro (14 cores), macOS 27.3.1, on AC power. rustc 1.101.0 (4fe83d837 2026-12-22), profile `release`.

```text
E=target/release/examples/acceptance_179
cargo build --release --locked --example acceptance_179

$E fits f64 100 > out/fits-f64.tsv      # and c64, f32, c32
$E fits f64 1000 "Dirichlet kernel" "seed 69" "H0(1+x)" "sinc" "complex Gaussian" > out/tail-f64.tsv
$E fits c64 1000 "Dirichlet kernel" > out/tail-c64.tsv
$E fits f32 1000 "sinc" "J0(100 pi x)" "1/(1+x)" "complex Gaussian" > out/tail-f32.tsv
python3 examples/acceptance_179.py fits out/fits-f64.tsv out/fits-c64.tsv --cells 2682

for i in 1 2 3 4 5 6 7 8 9 10; do $E time > time/run-$i.tsv; done
python3 examples/acceptance_179.py time time/run-*.tsv
```

## Verdict

| condition | result | |
|---|---|---|
| Accuracy, criterion (2), arm64 | 0 of 2682 judged cells beyond the limits; with 1000 trials 0 of 36 | met |
| Accuracy, criterion (2), x86-64 | 0 of 2682 judged cells beyond the limits; with 1000 trials 0 of 36 | met |
| Speed, `N >= 1000`, at least 2.5 in the median | 2.76 on the samples of #174, the source of the 2.8 (2.38 on the older samples of the prototype) | met on the former, see below |
| Speed, `N = 120`, not slower | gains of 1.19 to 1.33, median 1.27 | met |

**The result for the speed depends on the set of samples.** The factor 2.8 of #164 and the limit of 2.5 come from #174 and its `examples/time_cache.rs`: 6 samples with `N >= 1000`, in `f64` and `Complex<f64>`, for ESPIRA-I and II. That set was chosen for the verdict before anything was timed. The part `timing` of `examples/proto_fast_espira.rs` has other samples, more of them with `N` near 1000 and few support points, and was run for ESPIRA-I only. It was timed as well, with both variants:

| set, `N >= 1000` | I and II | I | II |
|---|---|---|---|
| `174` (24 cases) | **2.76** | 3.08 | 2.24 |
| `proto` (14 cases) | **2.38** | 2.97 | 2.14 |

- On the set `proto` the median of both variants is below 2.5. ESPIRA-II alone is below 2.5 on both sets, and so is `f64` alone (2.36 and 2.47). The condition is stated for all of them together.
- For ESPIRA-I on the set `proto` the prototype had a median of 3.47 (`svd+cache` over `upd+svd+cache`, before the repair of #170 was added), the finished code has 2.97. The largest difference is `J0` with `N = 4096` in `Complex<f64>`, 7.3 ms then and 11.2 ms now. The cause was not examined.
- The gain is not due to slower plain variants: `I` and `II` take 0.995 to 1.004 times as long as on `master` (330216f, 5 runs in turn with this branch) in the cases of `174` with `N >= 1000`.

## Differences from the earlier measurements

- **Accuracy.** The functions, sizes, `eps`, trials (100, and 50 for a random sum), moves of the samples, and the rule are those of #175. Of the methods only the plain variants (`plain`, there `svd`), the same with other moves (`plain-again`) and the fast ones (`fast`, there `chosen`) are left. The plain variants now keep the Cauchy columns, which `svd` did not. A cell also counts as beyond the limits if more fits fail than for the plain variant, as before. The cells with 1000 trials are those of the job `tail` of #175; they are judged by the same rule.
- **Speed.** The samples and the way of timing are those of `time_cache.rs`: the two variants in turn for at least 0.3 s and 5 fits each, one thread, the solver made outside the measurement, the median taken. The whole was run 10 times. The gain of a case is the median over the runs. No build and no other measurement ran at the same time, but the desktop was in use (load average about 2 at the end).

## Accuracy on arm64

### Double precision, all cells

Cells beyond the limits; `plain-again` is the baseline with other moves of the samples:

| type | method | beyond | beyond, `eps` raised to `100 u` | failed fits, plain | failed fits, method |
|---|---|---|---|---|---|
| f64 | plain-again | 0 of 1338 | 2 of 446 | 0 | 0 |
| f64 | fast | 0 of 1338 | 2 of 446 | 0 | 0 |
| c64 | plain-again | 0 of 1344 | 0 of 448 | 0 | 0 |
| c64 | fast | 0 of 1344 | 0 of 448 | 0 | 0 |

Cells beyond the limits, residual / `eps` as median / 90th percentile / largest:

None.

The same with `eps` raised to `100 u`, residual / `eps` as median / 90th percentile / largest:

| type | variant | case | eps | method | plain | method | share of the limit | points | terms |
|---|---|---|---|---|---|---|---|---|---|
| f64 | II | sinc | 1e-17 | plain-again | 4.47e+03 / 1.06e+04 / 1.53e+05 | 4.58e+03 / 9.8e+04 / 1.74e+05 | 184 % | 26 -> 26 | 21 -> 21 |
| f64 | II | H0(1+x) | 1e-17 | plain-again | 4.53e+03 / 1.14e+04 / 9.2e+04 | 5.49e+03 / 7.43e+04 / 8.88e+04 | 130 % | 27 -> 27 | 21 -> 21 |
| f64 | I | H0(1+x) | 1e-17 | fast | 1.05 / 9.99 / 15.7 | 9.2 / 19.2 / 37.7 | 175 % | 27 -> 25 | 25 -> 24 |
| f64 | I | seed 69 | 1e-17 | fast | 6.56 / 21.4 / 109 | 48 / 114 / 168 | 146 % | 28 -> 26 | 26 -> 25 |

The ten cells of the fast variants nearest to the limits, double precision:

| type | variant | case | eps | method | plain | method | share of the limit | points | terms |
|---|---|---|---|---|---|---|---|---|---|
| f64 | I | Dirichlet kernel | 1e-12 | fast | 8.23 / 123 / 672 | 28.7 / 203 / 543 | 70 % | 56 -> 56 | 53 -> 53 |
| f64 | II | Dirichlet kernel | 1e-8 | fast | 0.26 / 1.68 / 7.57 | 1.09 / 3.33 / 9.39 | 55 % | 48 -> 48 | 47 -> 47 |
| f64 | II | Dirichlet kernel | 1e-12 | fast | 398 / 1.38e+03 / 1.16e+04 | 518 / 768 / 1.23e+03 | 26 % | 56 -> 56 | 50 -> 50 |
| c64 | I | Dirichlet kernel | 1e-12 | fast | 0.771 / 3.46 / 13.9 | 0.979 / 2.35 / 7.95 | 25 % | 54 -> 54 | 53 -> 53 |
| f64 | I | seed 154 | 1e-12 | fast | 0.256 / 0.393 / 0.477 | 0.295 / 0.501 / 0.555 | 25 % | 32 -> 32 | 30 -> 30 |
| f64 | I | seed 38 | 1e-12 | fast | 0.323 / 0.451 / 0.6 | 0.337 / 0.508 / 0.706 | 22 % | 20 -> 20 | 18 -> 18 |
| c64 | I | seed 184 | 1e-12 | fast | 0.215 / 0.324 / 0.456 | 0.227 / 0.449 / 0.56 | 22 % | 11 -> 11 | 10 -> 10 |
| f64 | I | seed 170 | 1e-12 | fast | 0.221 / 0.452 / 0.674 | 0.305 / 0.503 / 0.703 | 22 % | 8 -> 8 | 6 -> 6 |
| c64 | I | seed 16 | 1e-12 | fast | 0.257 / 0.362 / 0.691 | 0.292 / 0.438 / 0.633 | 22 % | 9 -> 9 | 8 -> 8 |
| c64 | I | seed 39 | 1e-12 | fast | 0.242 / 0.411 / 0.514 | 0.277 / 0.448 / 0.712 | 22 % | 8 -> 8 | 7 -> 7 |

Criterion (2): 0 of 2682 judged cells beyond the limits. MET

### Double precision, critical cells with 1000 trials

Cells beyond the limits; `plain-again` is the baseline with other moves of the samples:

| type | method | beyond | beyond, `eps` raised to `100 u` | failed fits, plain | failed fits, method |
|---|---|---|---|---|---|
| f64 | plain-again | 0 of 30 | 2 of 10 | 0 | 0 |
| f64 | fast | 0 of 30 | 4 of 10 | 0 | 0 |
| c64 | plain-again | 0 of 6 | 0 of 2 | 0 | 0 |
| c64 | fast | 0 of 6 | 0 of 2 | 0 | 0 |

Cells beyond the limits, residual / `eps` as median / 90th percentile / largest:

None.

The same with `eps` raised to `100 u`, residual / `eps` as median / 90th percentile / largest:

| type | variant | case | eps | method | plain | method | share of the limit | points | terms |
|---|---|---|---|---|---|---|---|---|---|
| f64 | II | sinc | 1e-17 | plain-again | 4.37e+03 / 1.05e+04 / 2.1e+05 | 4.21e+03 / 5.74e+04 / 1.84e+05 | 109 % | 26 -> 26 | 21 -> 21 |
| f64 | II | H0(1+x) | 1e-17 | plain-again | 4.47e+03 / 1.05e+04 / 9.2e+04 | 5.32e+03 / 5.49e+04 / 9.31e+04 | 104 % | 27 -> 27 | 21 -> 21 |
| f64 | II | sinc | 1e-17 | fast | 4.37e+03 / 1.05e+04 / 2.1e+05 | 4.46e+03 / 1.1e+05 / 2.28e+05 | 208 % | 26 -> 26 | 21 -> 21 |
| f64 | I | H0(1+x) | 1e-17 | fast | 1.27 / 10.5 / 44.7 | 7.78 / 22.4 / 45.5 | 122 % | 27 -> 25 | 25 -> 24 |
| f64 | II | complex Gaussian | 1e-17 | fast | 4.83e+05 / 5.49e+06 / 1.46e+09 | 4.7e+05 / 1.2e+08 / 1.46e+09 | 439 % | 26 -> 26 | 24 -> 24 |
| f64 | I | seed 69 | 1e-17 | fast | 6.45 / 28.7 / 206 | 44.5 / 119 / 264 | 138 % | 28 -> 26 | 26 -> 25 |

The ten cells of the fast variants nearest to the limits, double precision:

| type | variant | case | eps | method | plain | method | share of the limit | points | terms |
|---|---|---|---|---|---|---|---|---|---|
| f64 | I | Dirichlet kernel | 1e-12 | fast | 9.07 / 76.3 / 1.56e+03 | 26.4 / 213 / 1.51e+03 | 58 % | 56 -> 56 | 53 -> 53 |
| f64 | II | Dirichlet kernel | 1e-8 | fast | 0.194 / 1.54 / 11.6 | 1.13 / 4.21 / 30 | 56 % | 48 -> 48 | 47 -> 47 |
| c64 | I | Dirichlet kernel | 1e-12 | fast | 0.537 / 3.43 / 15.3 | 0.815 / 3.6 / 8.46 | 30 % | 54 -> 54 | 53 -> 53 |
| f64 | II | Dirichlet kernel | 1e-12 | fast | 382 / 1.31e+03 / 1.61e+05 | 441 / 946 / 1.02e+04 | 23 % | 56 -> 56 | 50 -> 50 |
| c64 | II | Dirichlet kernel | 1e-8 | fast | 0.371 / 0.828 / 3.15 | 0.412 / 0.782 / 3.31 | 21 % | 47 -> 47 | 46 -> 46 |
| c64 | II | Dirichlet kernel | 1e-12 | fast | 1.51e+03 / 2.41e+03 / 2.18e+04 | 1.55e+03 / 2.29e+03 / 9.28e+03 | 21 % | 54 -> 54 | 50 -> 50 |
| f64 | II | sinc | 1e-4 | fast | 0.45 / 0.45 / 0.45 | 0.45 / 0.45 / 0.45 | 20 % | 12 -> 12 | 11 -> 11 |
| f64 | II | sinc | 1e-12 | fast | 2.03 / 3.05 / 4.86 | 2.03 / 3.05 / 4.86 | 20 % | 22 -> 22 | 21 -> 21 |
| f64 | I | H0(1+x) | 1e-4 | fast | 3.5 / 3.5 / 3.5 | 3.5 / 3.5 / 3.5 | 20 % | 12 -> 12 | 10 -> 10 |
| f64 | I | H0(1+x) | 1e-8 | fast | 2.79 / 2.79 / 2.79 | 2.79 / 2.79 / 2.79 | 20 % | 17 -> 17 | 16 -> 16 |

Criterion (2): 0 of 36 judged cells beyond the limits. MET

### Single precision, for information

All cells:

Cells beyond the limits; `plain-again` is the baseline with other moves of the samples:

| type | method | beyond | beyond, `eps` raised to `100 u` | failed fits, plain | failed fits, method |
|---|---|---|---|---|---|
| f32 | plain-again | 0 of 1338 | 1 of 446 | 0 | 0 |
| f32 | fast | 3 of 1338 | 5 of 446 | 0 | 0 |
| c32 | plain-again | 1 of 1344 | 0 of 448 | 2 | 1 |
| c32 | fast | 0 of 1344 | 0 of 448 | 2 | 2 |

Cells beyond the limits, residual / `eps` as median / 90th percentile / largest:

| type | variant | case | eps | method | plain | method | share of the limit | points | terms |
|---|---|---|---|---|---|---|---|---|---|
| f32 | II | J0(100 pi x) | 1e-4 | fast | 0.399 / 0.7 / 2.05 | 0.883 / 8.51 / 8.56 | 243 % | 17 -> 15 | 14 -> 13 |
| f32 | I | sinc | 1e-4 | fast | 0.348 / 0.511 / 2.57 | 0.597 / 5.41 / 10.9 | 212 % | 13 -> 12 | 11 -> 11 |
| f32 | I | complex Gaussian | 1e-2 | fast | 0.464 / 3.8 / 3.81 | 3.8 / 3.8 / 3.81 | 164 % | 10 -> 11 | 9 -> 9 |
| c32 | II | seed 119 | 1e-2 | plain-again | 0.553 / 0.553 / 0.554 | 0.553 / 0.554 / 0.554 | 20 % | 10 -> 10 | 9 -> 9 |

The same with `eps` raised to `100 u`, residual / `eps` as median / 90th percentile / largest:

| type | variant | case | eps | method | plain | method | share of the limit | points | terms |
|---|---|---|---|---|---|---|---|---|---|
| f32 | I | 1/(1+x) | 1e-9 | plain-again | 0.385 / 7.25 / 81.9 | 2.53 / 12.3 / 105 | 126 % | 7 -> 5 | 6 -> 4 |
| f32 | I | 1/(1+x) | 1e-9 | fast | 0.385 / 7.25 / 81.9 | 3.42 / 60.6 / 102 | 171 % | 7 -> 5 | 6 -> 3 |
| f32 | I | sinc | 1e-9 | fast | 0.457 / 3.16 / 3.38 | 2.87 / 3.39 / 32.4 | 125 % | 17 -> 13 | 15 -> 11 |
| f32 | I | seed 69 | 1e-9 | fast | 4.39 / 20.9 / 79.7 | 31.1 / 69.6 / 117 | 141 % | 26 -> 24 | 24 -> 22 |
| f32 | I | seed 149 | 1e-9 | fast | 6 / 14.3 / 198 | 5.34 / 135 / 222 | 189 % | 18 -> 18 | 16 -> 16 |
| f32 | I | seed 170 | 1e-9 | fast | 1.42 / 13 / 19.5 | 10.1 / 20.3 / 23.7 | 143 % | 10 -> 8 | 9 -> 6 |

Single precision only: for information, nothing is judged.

With 1000 trials:

Cells beyond the limits; `plain-again` is the baseline with other moves of the samples:

| type | method | beyond | beyond, `eps` raised to `100 u` | failed fits, plain | failed fits, method |
|---|---|---|---|---|---|
| f32 | plain-again | 0 of 24 | 0 of 8 | 0 | 0 |
| f32 | fast | 2 of 24 | 2 of 8 | 0 | 0 |

Cells beyond the limits, residual / `eps` as median / 90th percentile / largest:

| type | variant | case | eps | method | plain | method | share of the limit | points | terms |
|---|---|---|---|---|---|---|---|---|---|
| f32 | II | J0(100 pi x) | 1e-4 | fast | 0.376 / 0.858 / 2.06 | 0.463 / 8.51 / 8.56 | 198 % | 17 -> 15 | 14 -> 14 |
| f32 | I | sinc | 1e-4 | fast | 0.353 / 0.552 / 2.57 | 0.398 / 5.04 / 26.7 | 182 % | 13 -> 12 | 11 -> 11 |

The same with `eps` raised to `100 u`, residual / `eps` as median / 90th percentile / largest:

| type | variant | case | eps | method | plain | method | share of the limit | points | terms |
|---|---|---|---|---|---|---|---|---|---|
| f32 | I | 1/(1+x) | 1e-9 | fast | 0.57 / 12.8 / 130 | 3.48 / 64.2 / 149 | 122 % | 7 -> 5 | 5 -> 3 |
| f32 | I | sinc | 1e-9 | fast | 0.496 / 3.2 / 6.21 | 2.83 / 3.53 / 36.1 | 114 % | 17 -> 13 | 15 -> 11 |

Single precision only: for information, nothing is judged.

## Speed on arm64

The gain is the time of the plain variant over that of the fast one.

### Set `174`

Times in ms with the support points in brackets, median of 10 runs:

| type | samples | N | variant | plain | fast | gain | over the runs |
|---|---|---|---|---|---|---|---|
| f64 | 1/(1+x) N=120 | 120 | I | 0.03548 (6) | 0.02738 (6) | 1.314 | 1.292 to 1.340 |
| f64 | 1/(1+x) N=120 | 120 | II | 0.04721 (6) | 0.03908 (6) | 1.221 | 1.205 to 1.235 |
| f64 | sinc N=1024 | 1024 | I | 2.035 (20) | 1.007 (20) | 2.021 | 2.015 to 2.041 |
| f64 | sinc N=1024 | 1024 | II | 2.538 (20) | 1.513 (20) | 1.678 | 1.673 to 1.689 |
| f64 | bessel N=4096 | 4096 | I | 17.27 (28) | 5.19 (28) | 3.326 | 3.315 to 3.355 |
| f64 | bessel N=4096 | 4096 | II | 20.75 (28) | 8.675 (28) | 2.391 | 2.378 to 2.395 |
| f64 | noise N=1024 M=20 | 1024 | I | 2.247 (21) | 0.988 (21) | 2.275 | 2.269 to 2.298 |
| f64 | noise N=1024 M=20 | 1024 | II | 2.804 (21) | 1.548 (21) | 1.813 | 1.811 to 1.823 |
| f64 | noise N=1024 M=60 | 1024 | I | 29.78 (61) | 10.48 (61) | 2.843 | 2.814 to 2.888 |
| f64 | noise N=1024 M=60 | 1024 | II | 33.72 (61) | 14.44 (61) | 2.336 | 2.326 to 2.364 |
| f64 | noise N=4096 M=20 | 4096 | I | 8.921 (22) | 3.224 (22) | 2.765 | 2.762 to 2.795 |
| f64 | noise N=4096 M=20 | 4096 | II | 11.2 (22) | 5.508 (22) | 2.033 | 2.026 to 2.042 |
| f64 | noise N=4096 M=60 | 4096 | I | 110.5 (62) | 23.01 (62) | 4.803 | 4.783 to 4.899 |
| f64 | noise N=4096 M=60 | 4096 | II | 125.7 (62) | 38.08 (62) | 3.299 | 3.287 to 3.332 |
| c64 | 1/(1+x) N=120 | 120 | I | 0.04821 (6) | 0.03623 (6) | 1.328 | 1.322 to 1.339 |
| c64 | 1/(1+x) N=120 | 120 | II | 0.07242 (6) | 0.06067 (6) | 1.193 | 1.188 to 1.200 |
| c64 | sinc N=1024 | 1024 | I | 4.009 (20) | 1.454 (20) | 2.757 | 2.749 to 2.786 |
| c64 | sinc N=1024 | 1024 | II | 5.334 (20) | 2.784 (20) | 1.916 | 1.914 to 1.926 |
| c64 | bessel N=4096 | 4096 | I | 36.45 (28) | 9.052 (28) | 4.027 | 4.012 to 4.055 |
| c64 | bessel N=4096 | 4096 | II | 45.78 (28) | 18.34 (28) | 2.493 | 2.477 to 2.510 |
| c64 | noise N=1024 M=20 | 1024 | I | 4.534 (21) | 1.608 (21) | 2.819 | 2.810 to 2.838 |
| c64 | noise N=1024 M=20 | 1024 | II | 5.975 (21) | 3.051 (21) | 1.960 | 1.957 to 1.965 |
| c64 | noise N=1024 M=60 | 1024 | I | 68.04 (61) | 17.12 (61) | 3.977 | 3.960 to 4.038 |
| c64 | noise N=1024 M=60 | 1024 | II | 78.13 (61) | 27.19 (61) | 2.877 | 2.861 to 2.896 |
| c64 | noise N=4096 M=20 | 4096 | I | 18.05 (21) | 5.463 (21) | 3.307 | 3.282 to 3.333 |
| c64 | noise N=4096 M=20 | 4096 | II | 23.68 (21) | 11.07 (21) | 2.139 | 2.127 to 2.146 |
| c64 | noise N=4096 M=60 | 4096 | I | 264.6 (61) | 41.39 (61) | 6.391 | 6.379 to 6.454 |
| c64 | noise N=4096 M=60 | 4096 | II | 303.9 (61) | 80.66 (61) | 3.767 | 3.751 to 3.785 |

`N >= 1000`: median of 24 cases **2.761** (single runs 2.756 to 2.790), cases from 1.68 to 6.39.

- f64: 2.364 (12 cases)
- c64: 2.848 (12 cases)
- I: 3.075 (12 cases)
- II: 2.238 (12 cases)

`N = 120`: median 1.268; slower: none.

### Set `proto`

Times in ms with the support points in brackets, median of 10 runs:

| type | samples | N | variant | plain | fast | gain | over the runs |
|---|---|---|---|---|---|---|---|
| f64 | 1/(1+x) | 120 | I | 0.03565 (6) | 0.02717 (6) | 1.313 | 1.290 to 1.340 |
| f64 | 1/(1+x) | 120 | II | 0.04821 (6) | 0.03957 (6) | 1.219 | 1.203 to 1.232 |
| f64 | J0(100 pi x) | 1030 | I | 4.441 (28) | 1.734 (28) | 2.557 | 2.546 to 2.572 |
| f64 | J0(100 pi x) | 1030 | II | 5.353 (28) | 2.66 (28) | 2.013 | 2.008 to 2.023 |
| f64 | sinc | 1024 | I | 2.038 (20) | 1.009 (20) | 2.020 | 2.012 to 2.029 |
| f64 | sinc | 1024 | II | 2.535 (20) | 1.513 (20) | 1.675 | 1.674 to 1.680 |
| f64 | x^2 exp(-x^2/2) | 256 | I | 0.3043 (14) | 0.1879 (14) | 1.617 | 1.600 to 1.646 |
| f64 | x^2 exp(-x^2/2) | 256 | II | 0.3832 (14) | 0.2657 (14) | 1.442 | 1.436 to 1.453 |
| c64 | H0(1+x) | 1024 | I | 1.711 (14) | 0.7487 (14) | 2.285 | 2.275 to 2.292 |
| c64 | H0(1+x) | 1024 | II | 2.454 (14) | 1.493 (14) | 1.644 | 1.642 to 1.649 |
| c64 | complex Gaussian | 256 | I | 0.9702 (19) | 0.5014 (19) | 1.933 | 1.927 to 1.944 |
| c64 | complex Gaussian | 256 | II | 1.279 (19) | 0.8104 (19) | 1.578 | 1.575 to 1.583 |
| f64 | Dirichlet kernel | 2000 | I | 35.83 (52) | 12.06 (52) | 2.970 | 2.958 to 2.986 |
| f64 | Dirichlet kernel | 2000 | II | 41.11 (52) | 17.35 (52) | 2.366 | 2.350 to 2.382 |
| f64 | J0(100 pi x) | 4096 | I | 17.28 (28) | 5.204 (28) | 3.321 | 3.309 to 3.339 |
| f64 | J0(100 pi x) | 4096 | II | 20.75 (28) | 8.683 (28) | 2.390 | 2.379 to 2.394 |
| c64 | J0(100 pi x) | 4096 | I | 33.31 (27) | 11.18 (27) | 2.982 | 2.949 to 3.019 |
| c64 | J0(100 pi x) | 4096 | II | 42.56 (27) | 19.95 (27) | 2.136 | 2.109 to 2.143 |
| f64 | four pairs, noise | 4096 | I | 109.8 (62) | 22.36 (62) | 4.909 | 4.888 to 4.945 |
| f64 | four pairs, noise | 4096 | II | 124.9 (62) | 37.45 (62) | 3.337 | 3.320 to 3.347 |

`N >= 1000`: median of 14 cases **2.378** (single runs 2.369 to 2.387), cases from 1.64 to 4.91.

- f64: 2.474 (10 cases)
- c64: 2.210 (4 cases)
- I: 2.970 (7 cases)
- II: 2.136 (7 cases)

`N = 120`: median 1.266; slower: none.

Speed, judged by the set `174`: MET

## Results on x86-64

Run 52622428651 of the workflow, at 0132efc (library of 6d65c5e), Intel Xeon Platinum 8573C.

### `fits-f64`

Cells beyond the limits; `plain-again` is the baseline with other moves of the samples:

| type | method | beyond | beyond, `eps` raised to `100 u` | failed fits, plain | failed fits, method |
|---|---|---|---|---|---|
| f64 | plain-again | 0 of 1338 | 0 of 446 | 0 | 0 |
| f64 | fast | 0 of 1338 | 4 of 446 | 0 | 0 |

Cells beyond the limits, residual / `eps` as median / 90th percentile / largest:

None.

The same with `eps` raised to `100 u`, residual / `eps` as median / 90th percentile / largest:

| type | variant | case | eps | method | plain | method | share of the limit | points | terms |
|---|---|---|---|---|---|---|---|---|---|
| f64 | II | sinc | 1e-17 | fast | 4.67e+03 / 8e+03 / 1.19e+05 | 5.28e+03 / 9.1e+04 / 1.39e+05 | 227 % | 26 -> 26 | 21 -> 21 |
| f64 | I | H0(1+x) | 1e-17 | fast | 1.48 / 12.4 / 41.7 | 7.44 / 18.7 / 30.5 | 101 % | 27 -> 25 | 25 -> 24 |
| f64 | II | complex Gaussian | 1e-17 | fast | 4.86e+05 / 5.44e+06 / 1.46e+09 | 4.71e+05 / 1.2e+08 / 1.46e+09 | 442 % | 26 -> 26 | 24 -> 24 |
| f64 | I | seed 69 | 1e-17 | fast | 6 / 15.6 / 48.5 | 57.5 / 108 / 185 | 192 % | 28 -> 26 | 26 -> 25 |

The ten cells of the fast variants nearest to the limits, double precision:

| type | variant | case | eps | method | plain | method | share of the limit | points | terms |
|---|---|---|---|---|---|---|---|---|---|
| f64 | II | Dirichlet kernel | 1e-8 | fast | 0.663 / 3.14 / 9.31 | 1.73 / 3.43 / 13.4 | 52 % | 48 -> 48 | 47 -> 47 |
| f64 | I | Dirichlet kernel | 1e-12 | fast | 8.91 / 19.2 / 456 | 9.48 / 28.8 / 199 | 30 % | 56 -> 56 | 53 -> 53 |
| f64 | I | seed 54 | 1e-12 | fast | 0.281 / 0.393 / 0.537 | 0.317 / 0.479 / 0.632 | 24 % | 26 -> 26 | 24 -> 24 |
| f64 | I | seed 109 | 1e-12 | fast | 0.267 / 0.412 / 0.607 | 0.302 / 0.459 / 0.617 | 22 % | 24 -> 24 | 22 -> 22 |
| f64 | I | seed 152 | 1e-12 | fast | 0.674 / 1 / 1.31 | 0.744 / 1.02 / 1.22 | 22 % | 23 -> 23 | 22 -> 22 |
| f64 | I | seed 170 | 1e-12 | fast | 0.254 / 0.472 / 0.704 | 0.283 / 0.506 / 0.626 | 21 % | 8 -> 8 | 6 -> 6 |
| f64 | I | seed 174 | 1e-12 | fast | 0.309 / 0.454 / 0.773 | 0.305 / 0.473 / 0.563 | 21 % | 23 -> 23 | 22 -> 22 |
| f64 | I | 5 terms, each 1e-3 of the last | 1e-12 | fast | 0.951 / 1.1 / 1.35 | 0.988 / 1.13 / 1.2 | 21 % | 10 -> 10 | 8 -> 8 |
| f64 | I | complex Gaussian | 1e-12 | fast | 1.84 / 1.98 / 2.13 | 1.88 / 2.03 / 2.21 | 21 % | 24 -> 24 | 23 -> 23 |
| f64 | I | seed 38 | 1e-12 | fast | 0.354 / 0.489 / 0.645 | 0.355 / 0.501 / 0.614 | 20 % | 20 -> 20 | 18 -> 18 |

Criterion (2): 0 of 1338 judged cells beyond the limits. MET

### `fits-c64`

Cells beyond the limits; `plain-again` is the baseline with other moves of the samples:

| type | method | beyond | beyond, `eps` raised to `100 u` | failed fits, plain | failed fits, method |
|---|---|---|---|---|---|
| c64 | plain-again | 0 of 1344 | 0 of 448 | 0 | 0 |
| c64 | fast | 0 of 1344 | 0 of 448 | 0 | 0 |

Cells beyond the limits, residual / `eps` as median / 90th percentile / largest:

None.

The same with `eps` raised to `100 u`, residual / `eps` as median / 90th percentile / largest:

None.

The ten cells of the fast variants nearest to the limits, double precision:

| type | variant | case | eps | method | plain | method | share of the limit | points | terms |
|---|---|---|---|---|---|---|---|---|---|
| c64 | I | seed 39 | 1e-12 | fast | 0.249 / 0.393 / 0.609 | 0.307 / 0.523 / 0.793 | 26 % | 8 -> 8 | 7 -> 7 |
| c64 | I | Dirichlet kernel | 1e-12 | fast | 0.732 / 4.19 / 8.03 | 0.956 / 4.95 / 8.17 | 26 % | 54 -> 54 | 53 -> 53 |
| c64 | I | seed 38 | 1e-12 | fast | 0.374 / 0.664 / 0.845 | 0.441 / 0.664 / 0.995 | 22 % | 10 -> 10 | 9 -> 9 |
| c64 | I | on frequencies, over a decay | 1e-12 | fast | 0.262 / 0.388 / 0.627 | 0.255 / 0.416 / 0.656 | 21 % | 6 -> 6 | 5 -> 5 |
| c64 | I | seed 16 | 1e-12 | fast | 0.247 / 0.416 / 0.572 | 0.281 / 0.426 / 0.781 | 20 % | 9 -> 9 | 8 -> 8 |
| c64 | I | complex Gaussian | 1e-12 | fast | 1.83 / 2.24 / 2.65 | 1.85 / 2.28 / 2.75 | 20 % | 21 -> 21 | 20 -> 20 |
| c64 | I | off a frequency by 1e-6 | 1e-12 | fast | 0.204 / 0.413 / 0.534 | 0.199 / 0.417 / 0.671 | 20 % | 6 -> 6 | 5 -> 5 |
| c64 | I | seed 5 | 1e-12 | fast | 0.253 / 0.407 / 0.664 | 0.285 / 0.409 / 0.56 | 20 % | 6 -> 6 | 5 -> 5 |
| c64 | I | 14 terms, each 1e-1 of the last | 1e-12 | fast | 4.51 / 4.75 / 5.27 | 4.54 / 4.74 / 5.18 | 20 % | 12 -> 12 | 11 -> 11 |
| c64 | I | sinc | 1e-12 | fast | 0.894 / 0.903 / 0.909 | 0.896 / 0.905 / 0.912 | 20 % | 22 -> 22 | 21 -> 21 |

Criterion (2): 0 of 1344 judged cells beyond the limits. MET

### `tail-f64`

Cells beyond the limits; `plain-again` is the baseline with other moves of the samples:

| type | method | beyond | beyond, `eps` raised to `100 u` | failed fits, plain | failed fits, method |
|---|---|---|---|---|---|
| f64 | plain-again | 0 of 30 | 0 of 10 | 0 | 0 |
| f64 | fast | 0 of 30 | 3 of 10 | 0 | 0 |

Cells beyond the limits, residual / `eps` as median / 90th percentile / largest:

None.

The same with `eps` raised to `100 u`, residual / `eps` as median / 90th percentile / largest:

| type | variant | case | eps | method | plain | method | share of the limit | points | terms |
|---|---|---|---|---|---|---|---|---|---|
| f64 | II | sinc | 1e-17 | fast | 4.84e+03 / 1.05e+04 / 1.93e+05 | 4.99e+03 / 9.12e+04 / 1.99e+05 | 173 % | 26 -> 26 | 21 -> 21 |
| f64 | II | complex Gaussian | 1e-17 | fast | 4.8e+05 / 5.48e+06 / 1.46e+09 | 4.7e+05 / 1.2e+08 / 1.46e+09 | 440 % | 26 -> 28 | 24 -> 24 |
| f64 | I | seed 69 | 1e-17 | fast | 6.46 / 26.9 / 207 | 43.7 / 120 / 277 | 135 % | 28 -> 26 | 26 -> 25 |

The ten cells of the fast variants nearest to the limits, double precision:

| type | variant | case | eps | method | plain | method | share of the limit | points | terms |
|---|---|---|---|---|---|---|---|---|---|
| f64 | II | Dirichlet kernel | 1e-8 | fast | 0.635 / 2.93 / 33.1 | 1.54 / 3.9 / 14.4 | 49 % | 48 -> 48 | 47 -> 47 |
| f64 | I | Dirichlet kernel | 1e-12 | fast | 8.68 / 19.9 / 456 | 10 / 43.7 / 466 | 44 % | 56 -> 56 | 53 -> 53 |
| f64 | I | seed 69 | 1e-12 | fast | 0.523 / 0.914 / 1.48 | 0.476 / 0.921 / 1.73 | 20 % | 24 -> 24 | 22 -> 22 |
| f64 | I | H0(1+x) | 1e-12 | fast | 2.05 / 2.07 / 2.11 | 2.05 / 2.07 / 2.11 | 20 % | 23 -> 23 | 21 -> 21 |
| f64 | II | sinc | 1e-4 | fast | 0.45 / 0.45 / 0.45 | 0.45 / 0.45 / 0.45 | 20 % | 12 -> 12 | 11 -> 11 |
| f64 | II | sinc | 1e-12 | fast | 2.1 / 3.49 / 5.54 | 2.1 / 3.49 / 5.54 | 20 % | 22 -> 22 | 21 -> 21 |
| f64 | I | H0(1+x) | 1e-4 | fast | 3.5 / 3.5 / 3.5 | 3.5 / 3.5 / 3.5 | 20 % | 12 -> 12 | 10 -> 10 |
| f64 | I | H0(1+x) | 1e-8 | fast | 2.79 / 2.79 / 2.79 | 2.79 / 2.79 / 2.79 | 20 % | 17 -> 17 | 16 -> 16 |
| f64 | II | H0(1+x) | 1e-12 | fast | 4.62 / 12.7 / 24.2 | 4.62 / 12.7 / 24.2 | 20 % | 23 -> 23 | 22 -> 22 |
| f64 | II | complex Gaussian | 1e-4 | fast | 0.726 / 0.726 / 0.726 | 0.726 / 0.726 / 0.726 | 20 % | 14 -> 14 | 13 -> 13 |

Criterion (2): 0 of 30 judged cells beyond the limits. MET

### `tail-c64`

Cells beyond the limits; `plain-again` is the baseline with other moves of the samples:

| type | method | beyond | beyond, `eps` raised to `100 u` | failed fits, plain | failed fits, method |
|---|---|---|---|---|---|
| c64 | plain-again | 0 of 6 | 0 of 2 | 0 | 0 |
| c64 | fast | 0 of 6 | 0 of 2 | 0 | 0 |

Cells beyond the limits, residual / `eps` as median / 90th percentile / largest:

None.

The same with `eps` raised to `100 u`, residual / `eps` as median / 90th percentile / largest:

None.

The ten cells of the fast variants nearest to the limits, double precision:

| type | variant | case | eps | method | plain | method | share of the limit | points | terms |
|---|---|---|---|---|---|---|---|---|---|
| c64 | I | Dirichlet kernel | 1e-12 | fast | 0.744 / 4.28 / 11 | 0.901 / 5.48 / 10.9 | 26 % | 54 -> 54 | 53 -> 53 |
| c64 | II | Dirichlet kernel | 1e-8 | fast | 0.0397 / 0.566 / 4.18 | 0.0473 / 0.602 / 8.26 | 21 % | 48 -> 48 | 47 -> 47 |
| c64 | II | Dirichlet kernel | 1e-12 | fast | 1.73e+03 / 2.58e+03 / 1.74e+04 | 1.78e+03 / 2.64e+03 / 1.36e+04 | 21 % | 54 -> 54 | 50 -> 50 |
| c64 | I | Dirichlet kernel | 1e-4 | fast | 0.0481 / 12.6 / 53.1 | 0.0488 / 12.4 / 50.6 | 20 % | 42 -> 42 | 41 -> 40 |
| c64 | I | Dirichlet kernel | 1e-8 | fast | 0.0579 / 0.161 / 2.15 | 0.0596 / 0.156 / 2.82 | 8 % | 48 -> 48 | 47 -> 47 |
| c64 | II | Dirichlet kernel | 1e-4 | fast | 0.0649 / 0.12 / 1.4 | 0.0911 / 0.12 / 0.833 | 6 % | 42 -> 42 | 41 -> 41 |

Criterion (2): 0 of 6 judged cells beyond the limits. MET

### `fits-f32`

Cells beyond the limits; `plain-again` is the baseline with other moves of the samples:

| type | method | beyond | beyond, `eps` raised to `100 u` | failed fits, plain | failed fits, method |
|---|---|---|---|---|---|
| f32 | plain-again | 1 of 1338 | 1 of 446 | 0 | 0 |
| f32 | fast | 1 of 1338 | 4 of 446 | 0 | 0 |

Cells beyond the limits, residual / `eps` as median / 90th percentile / largest:

| type | variant | case | eps | method | plain | method | share of the limit | points | terms |
|---|---|---|---|---|---|---|---|---|---|
| f32 | II | J0(100 pi x) | 1e-2 | plain-again | 0.586 / 0.587 / 3.09 | 0.586 / 3.08 / 3.09 | 105 % | 9 -> 9 | 8 -> 8 |
| f32 | I | sinc | 1e-4 | fast | 0.294 / 0.449 / 1.72 | 0.45 / 4.51 / 13.1 | 201 % | 13 -> 12 | 11 -> 11 |

The same with `eps` raised to `100 u`, residual / `eps` as median / 90th percentile / largest:

| type | variant | case | eps | method | plain | method | share of the limit | points | terms |
|---|---|---|---|---|---|---|---|---|---|
| f32 | II | seed 40 | 1e-9 | plain-again | 3.24 / 218 / 223 | 212 / 222 / 226 | 1306 % | 29 -> 31 | 27 -> 26 |
| f32 | I | 1/(1+x) | 1e-9 | fast | 2.96 / 7.97 / 58.8 | 3.58 / 66.3 / 114 | 166 % | 5 -> 5 | 4 -> 4 |
| f32 | I | sinc | 1e-9 | fast | 0.356 / 3.08 / 4.01 | 2.93 / 4.66 / 27.7 | 146 % | 17 -> 13 | 15 -> 11 |
| f32 | I | seed 69 | 1e-9 | fast | 4.55 / 29.4 / 67.9 | 35.8 / 70.5 / 98.4 | 157 % | 26 -> 24 | 24 -> 22 |
| f32 | I | seed 170 | 1e-9 | fast | 1.21 / 4.16 / 19 | 17 / 23.1 / 26.1 | 281 % | 10 -> 8 | 9 -> 6 |

Single precision only: for information, nothing is judged.

### `fits-c32`

Cells beyond the limits; `plain-again` is the baseline with other moves of the samples:

| type | method | beyond | beyond, `eps` raised to `100 u` | failed fits, plain | failed fits, method |
|---|---|---|---|---|---|
| c32 | plain-again | 0 of 1344 | 0 of 448 | 0 | 0 |
| c32 | fast | 0 of 1344 | 0 of 448 | 0 | 0 |

Cells beyond the limits, residual / `eps` as median / 90th percentile / largest:

None.

The same with `eps` raised to `100 u`, residual / `eps` as median / 90th percentile / largest:

None.

Single precision only: for information, nothing is judged.

### `tail-f32`

Cells beyond the limits; `plain-again` is the baseline with other moves of the samples:

| type | method | beyond | beyond, `eps` raised to `100 u` | failed fits, plain | failed fits, method |
|---|---|---|---|---|---|
| f32 | plain-again | 0 of 24 | 0 of 8 | 0 | 0 |
| f32 | fast | 1 of 24 | 1 of 8 | 0 | 0 |

Cells beyond the limits, residual / `eps` as median / 90th percentile / largest:

| type | variant | case | eps | method | plain | method | share of the limit | points | terms |
|---|---|---|---|---|---|---|---|---|---|
| f32 | I | sinc | 1e-4 | fast | 0.338 / 0.542 / 2.23 | 0.392 / 4.98 / 18.9 | 184 % | 13 -> 12 | 11 -> 11 |

The same with `eps` raised to `100 u`, residual / `eps` as median / 90th percentile / largest:

| type | variant | case | eps | method | plain | method | share of the limit | points | terms |
|---|---|---|---|---|---|---|---|---|---|
| f32 | I | sinc | 1e-9 | fast | 0.405 / 3.15 / 4.62 | 2.62 / 3.75 / 38.6 | 129 % | 15 -> 13 | 15 -> 11 |

Single precision only: for information, nothing is judged.
