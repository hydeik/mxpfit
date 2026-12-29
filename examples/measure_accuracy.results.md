# Accuracy of the QR-based selections (issue #169)

Measurement on top of the prototype 6b386b8, not to be merged. The results are for arm64 (Apple M4 Pro) and for x86-64, from [run 52545359477](https://github.com/hydeik/mxpfit/actions/runs/52545359477) of the workflow `measure-x86-64.yml` on GitHub runners.

```text
cargo run --release --example measure_accuracy -- steps f32 5 > out/steps-f32.tsv      # and f64, c32, c64
cargo run --release --example measure_accuracy -- fits f32 100 > out/fits-f32.tsv
python3 examples/measure_accuracy.py out
cargo run --release --example measure_accuracy -- fits f32 1000 sinc "seed 21" "seed 184" > tail/f32.tsv
python3 examples/measure_accuracy_tail.py tail
```

## Methods

- `svd`: a new singular value decomposition in every step, the baseline. `svd-again`: the same with other moves of the samples.
- `fresh`: a new QR in every step. `updated`: the updated QR of the prototype, rebuilt below a pivot of `1e-2`. `+cache`: with the Cauchy columns kept.
- `/select64`: the selection in double precision, for single precision samples. `/roots64`: the roots as well.
- As in the prototype, the QR-based methods fall back to the full decomposition when the rows are fewer than three times the support points.

`u` is the machine epsilon (`2^-52`, `2^-23`). An `eps` of `1e-17` or `1e-9` is raised to `100 u`, and the ratios are to the raised value. The trials move the samples by one unit in the last place or draw new noise; there are 100, and 20 for each of the 200 random sums. The steps are those of 5 trials, and of one for a random sum.

The smallest singular value is taken from a reference more accurate than a decomposition in double precision (`src/measure.rs`). For the largest excess found, arithmetic with 70 digits gives the same value, 92.88.

## Findings

Numbers for arm64, with those for x86-64 in brackets. Both platforms lead to the same conclusions.

1. **The excess of `||L w||`** is at most 3.8 (3.3) `u ||L||` for `svd` and 3.4 (3.7) for `fresh`. For `updated` it is at most 3.0 (4.3) but for one case, the modulated Dirichlet kernel in `c64`, where it reaches 96 (34). **Proposed constant: `c = 10`**, more than twice the largest value without a failure and less than a third of the smallest with one.
2. **The updated QR of the prototype does fail, and the check of the pivots does not see it.** In that case the loss of orthogonality reaches the order of one after about 50 support points, at the smallest `eps`, and singular values of `R` are off by up to `1.9e9` (`2.9e5`) `u ||L||`. On arm64 this happened in 4 of 5 trials, and the excess was above 20 in 2. The repair found in issue #170 is not part of this measurement.
3. **Orthogonality is lost long before that**, without harm to the excess: above `1e3 u` for the Dirichlet kernel, Bessel, sinc and the complex Gaussian in some of the types, and for 7 to 14 of 200 random sums.
4. **In `f32`, both QR-based selections make ESPIRA-I worse for some samples, although their excess is no larger.** For sinc at `eps = 1e-4` with 1000 trials, the 90th percentile of the residual / `eps` is 4.6 (4.6) for `fresh` and 4.3 (5.1) for `updated` against 0.55 (0.54) for `svd`, and the largest 18 (25) and 19 (19) against 2.6 (2.2). So criterion (1) does not imply criterion (2), and the fallback, a new QR in every step, does not meet (2) either. The cause was not examined.
5. **In double precision the same happens at the smallest `eps` only**, in a few cases, for both QR-based selections or for `fresh` alone:
   - seed 69 in `f64`, ESPIRA-I: the median goes from 6.5 (6.7) to 45 (46) for `fresh` and 46 (44) for `updated`. The largest values are alike, so the factor 5 does not show it.
   - the complex Gaussian in `c64`, ESPIRA-II: the median of `fresh` is 56 (56) times that of `svd`, that of `updated` about the same as `svd`. The residual of `svd` itself is already about `1e4 eps` there.
   - seed 23 in `f64`, ESPIRA-I: the medians agree, but there are rare large values, 2660 (723) for `fresh` and 336 (752) for `updated` against 15 (15).
6. **With the selection and the roots in `f64`**, no cell of the single precision types is beyond the factor 5, and the three factorizations agree. It is not better everywhere: in 8 (7) of the 1784 `f32` cells the median is above 1 and more than 3 times that of `svd`, up to 8.5 `eps`. In most of them the selection meets `eps` with fewer support points. This does not depend on the factorization. The selection alone in `f64` is not enough: 8 (7) cells are beyond the factor 5, also with the full decomposition.
7. **The factor 5 on the largest value is no reliable test.** `svd-again`, the baseline with other moves, exceeds it itself: up to 8.4 (23) times with 1000 trials, and up to 55 times with the 20 trials of a random sum. It also misses the shift of the median for seed 69. The median and the 90th percentile next to the largest value would be more robust.

No fit failed on either platform.

## The cells beyond the factor 5, with 1000 trials, arm64

Residual / `eps` as median / 90th percentile / largest; in brackets the largest relative to that of `svd`.

| type | variant | case | eps | svd | svd-again | fresh | updated | updated+cache | svd/roots64 |
|---|---|---|---|---|---|---|---|---|---|
| c64 | I | Dirichlet kernel | 1e-4 | 0.0181 / 12.8 / 47.5 | 0.0179 / 12.9 / 13.9 (x0.29) | 0.0152 / 12.7 / 47.8 (x1) | 0.0139 / 12.7 / 13.7 (x0.29) | 0.0139 / 12.7 / 13.7 (x0.29) | - |
| c64 | II | Dirichlet kernel | 1e-4 | 0.118 / 0.138 / 1.06 | 0.118 / 0.138 / 0.427 (x0.4) | 0.117 / 0.137 / 0.42 (x0.4) | 0.117 / 0.137 / 0.176 (x0.17) | 0.117 / 0.137 / 0.176 (x0.17) | - |
| c64 | I | Dirichlet kernel | 1e-8 | 0.159 / 0.179 / 5.11 | 0.159 / 0.179 / 4.61 (x0.9) | 0.162 / 0.176 / 3.54 (x0.69) | 0.163 / 0.177 / 3.09 (x0.61) | 0.163 / 0.177 / 3.09 (x0.61) | - |
| c64 | II | Dirichlet kernel | 1e-8 | 0.371 / 0.828 / 3.15 | 0.367 / 0.848 / 3.78 (x1.2) | 0.402 / 0.811 / 3.39 (x1.1) | 0.412 / 0.81 / 3.7 (x1.2) | 0.411 / 0.832 / 3.7 (x1.2) | - |
| c64 | I | Dirichlet kernel | 1e-12 | 0.537 / 3.43 / 15.3 | 0.747 / 3.65 / 16.9 (x1.1) | 1.06 / 4.23 / 15.8 (x1) | 0.383 / 2.46 / 18.9 (x1.2) | 0.436 / 2.5 / 14.3 (x0.93) | - |
| c64 | II | Dirichlet kernel | 1e-12 | 1.51e+03 / 2.41e+03 / 2.18e+04 | 1.5e+03 / 2.25e+03 / 1.52e+04 (x0.7) | 1.72e+03 / 2.48e+03 / 1.78e+04 (x0.82) | 1.13e+03 / 2.12e+03 / 5.52e+04 (x2.5) | 1.17e+03 / 2.16e+03 / 3.97e+04 (x1.8) | - |
| c64 | I | Dirichlet kernel | 1e-17 | 6.49 / 15.7 / 206 | 6.21 / 16.1 / 1.72e+03 (x8.3) | 6.74 / 16 / 3.64e+03 (x18) | 10.5 / 70.2 / 2.22e+03 (x11) | 10.1 / 74.3 / 2.89e+03 (x14) | - |
| c64 | II | Dirichlet kernel | 1e-17 | 3.85e+05 / 1.14e+06 / 1.48e+07 | 3.83e+05 / 1.11e+06 / 5.44e+07 (x3.7) | 4.71e+05 / 1.31e+06 / 3.61e+07 (x2.4) | 2.26e+05 / 3.37e+06 / 8.55e+07 (x5.8) | 3.34e+05 / 3.83e+06 / 3.71e+07 (x2.5) | - |
| f32 | I | sinc | 1e-2 | 0.378 / 0.448 / 0.852 | 0.361 / 0.452 / 0.853 (x1) | 0.415 / 0.416 / 0.862 (x1) | 0.393 / 0.46 / 0.798 (x0.94) | 0.377 / 0.75 / 0.913 (x1.1) | 0.416 / 0.416 / 0.416 (x0.49) |
| f32 | II | sinc | 1e-2 | 0.287 / 0.456 / 0.457 | 0.287 / 0.456 / 0.456 (x1) | 0.287 / 0.456 / 0.457 (x1) | 0.287 / 0.456 / 0.457 (x1) | 0.286 / 0.455 / 0.457 (x1) | 0.456 / 0.456 / 0.456 (x1) |
| f32 | I | sinc | 1e-3 | 0.483 / 0.636 / 1.96 | 0.533 / 0.636 / 1.84 (x0.94) | 0.633 / 1.19 / 6.92 (x3.5) | 0.632 / 1.26 / 7.08 (x3.6) | 0.637 / 3.26 / 7.08 (x3.6) | 0.633 / 0.634 / 0.635 (x0.32) |
| f32 | II | sinc | 1e-3 | 0.0387 / 0.817 / 0.829 | 0.0341 / 0.815 / 0.824 (x0.99) | 0.25 / 0.817 / 0.829 (x1) | 0.248 / 0.817 / 0.829 (x1) | 0.246 / 0.807 / 0.829 (x1) | 0.811 / 0.811 / 0.812 (x0.98) |
| f32 | I | sinc | 1e-4 | 0.353 / 0.552 / 2.57 | 0.352 / 0.506 / 1.88 (x0.73) | 0.382 / 4.62 / 17.9 (x7) | 0.391 / 4.34 / 19.4 (x7.5) | 0.457 / 4.29 / 52.4 (x20) | 0.365 / 0.373 / 0.949 (x0.37) |
| f32 | II | sinc | 1e-4 | 0.432 / 0.551 / 1.23 | 0.431 / 0.547 / 1.01 (x0.83) | 0.409 / 0.544 / 0.733 (x0.6) | 0.392 / 0.563 / 0.761 (x0.62) | 0.436 / 0.626 / 0.837 (x0.68) | 0.446 / 0.454 / 0.462 (x0.38) |
| f32 | I | sinc | 1e-9 | 0.496 / 3.2 / 6.21 | 0.467 / 3.17 / 4.19 (x0.67) | 2.95 / 3.73 / 49.4 (x7.9) | 2.87 / 3.77 / 37.5 (x6) | 2.33 / 6.32 / 58.1 (x9.4) | 3.06 / 3.12 / 3.75 (x0.6) |
| f32 | II | sinc | 1e-9 | 3.35 / 4.61 / 12.2 | 3.27 / 4.6 / 13.9 (x1.1) | 3.51 / 4.55 / 7.02 (x0.57) | 3.36 / 4.48 / 11.2 (x0.91) | 2.87 / 4.72 / 11.2 (x0.91) | 3.75 / 3.81 / 3.88 (x0.32) |
| f32 | I | seed 21 | 1e-2 | 0.96 / 0.962 / 0.966 | 0.96 / 0.963 / 0.966 (x1) | 0.96 / 0.963 / 0.967 (x1) | 0.96 / 0.963 / 0.967 (x1) | 0.96 / 0.963 / 0.967 (x1) | 0.959 / 0.959 / 0.959 (x0.99) |
| f32 | II | seed 21 | 1e-2 | 0.531 / 0.534 / 0.537 | 0.531 / 0.534 / 0.538 (x1) | 0.531 / 0.534 / 0.537 (x1) | 0.531 / 0.534 / 0.537 (x1) | 0.531 / 0.534 / 0.537 (x1) | 0.531 / 0.531 / 0.531 (x0.99) |
| f32 | I | seed 21 | 1e-3 | 0.461 / 0.483 / 0.531 | 0.462 / 0.485 / 0.526 (x0.99) | 0.461 / 0.484 / 0.526 (x0.99) | 0.462 / 0.484 / 0.528 (x0.99) | 0.462 / 0.484 / 0.528 (x0.99) | 0.47 / 0.471 / 0.472 (x0.89) |
| f32 | II | seed 21 | 1e-3 | 0.22 / 0.263 / 0.34 | 0.223 / 0.265 / 0.332 (x0.98) | 0.22 / 0.263 / 0.34 (x1) | 0.22 / 0.263 / 0.34 (x1) | 0.22 / 0.263 / 0.34 (x1) | 0.208 / 0.208 / 0.209 (x0.61) |
| f32 | I | seed 21 | 1e-4 | 0.441 / 0.742 / 3.18 | 0.46 / 0.817 / 3.13 (x0.99) | 0.532 / 1.3 / 28.6 (x9) | 0.64 / 1.61 / 5.14 (x1.6) | 0.632 / 1.59 / 6.15 (x1.9) | 0.148 / 0.321 / 0.589 (x0.19) |
| f32 | II | seed 21 | 1e-4 | 0.848 / 1.24 / 3.23 | 0.856 / 1.21 / 2.94 (x0.91) | 0.841 / 1.24 / 1.73 (x0.53) | 0.817 / 1.2 / 1.85 (x0.57) | 0.817 / 1.21 / 1.85 (x0.57) | 0.0449 / 0.0967 / 0.203 (x0.063) |
| f32 | I | seed 21 | 1e-9 | 3.62 / 5.78 / 13 | 3.74 / 5.98 / 11.6 (x0.89) | 4.12 / 7.91 / 240 (x18) | 4.31 / 7.92 / 53.8 (x4.1) | 4.31 / 7.98 / 53.8 (x4.1) | 0.209 / 0.51 / 0.96 (x0.074) |
| f32 | II | seed 21 | 1e-9 | 7.1 / 10.3 / 27.1 | 7.17 / 10.2 / 24.6 (x0.91) | 7.03 / 10.3 / 14.5 (x0.53) | 6.81 / 10.1 / 15.5 (x0.57) | 6.8 / 10.1 / 15.5 (x0.57) | 0.212 / 0.355 / 1.12 (x0.041) |
| f32 | I | seed 184 | 1e-2 | 3.88 / 3.89 / 3.9 | 3.88 / 3.89 / 3.9 (x1) | 3.88 / 3.89 / 3.9 (x1) | 3.88 / 3.89 / 3.9 (x1) | 3.88 / 3.89 / 3.9 (x1) | 3.88 / 3.88 / 3.88 (x0.99) |
| f32 | II | seed 184 | 1e-2 | 3.46 / 3.47 / 3.49 | 3.46 / 3.47 / 3.48 (x1) | 3.46 / 3.47 / 3.49 (x1) | 3.46 / 3.47 / 3.49 (x1) | 3.46 / 3.47 / 3.49 (x1) | 3.46 / 3.46 / 3.46 (x0.99) |
| f32 | I | seed 184 | 1e-3 | 3.41 / 3.95 / 4.83 | 3.39 / 3.91 / 4.85 (x1) | 3.39 / 3.94 / 4.8 (x0.99) | 3.39 / 3.96 / 4.57 (x0.95) | 3.39 / 3.96 / 4.57 (x0.95) | 3.48 / 3.51 / 3.55 (x0.74) |
| f32 | II | seed 184 | 1e-3 | 11.3 / 11.5 / 11.9 | 11.3 / 11.5 / 11.8 (x0.99) | 11.3 / 11.5 / 11.9 (x1) | 11.3 / 11.5 / 11.9 (x1) | 11.3 / 11.5 / 11.9 (x1) | 11.3 / 11.3 / 11.3 (x0.95) |
| f32 | I | seed 184 | 1e-4 | 5.25 / 11.7 / 22.2 | 5.36 / 12.2 / 24.8 (x1.1) | 4.25 / 8.99 / 27.1 (x1.2) | 4.44 / 10.5 / 27.1 (x1.2) | 4.4 / 10.4 / 27.1 (x1.2) | 1.51 / 1.67 / 1.73 (x0.078) |
| f32 | II | seed 184 | 1e-4 | 2.35 / 3.07 / 4.67 | 2.34 / 3.12 / 4.41 (x0.94) | 2.34 / 3.07 / 4.85 (x1) | 2.29 / 3.11 / 4.43 (x0.95) | 2.29 / 3.1 / 4.43 (x0.95) | 1.75 / 1.8 / 1.8 (x0.39) |
| f32 | I | seed 184 | 1e-9 | 8.51 / 17 / 73.5 | 8.78 / 17.1 / 85.7 (x1.2) | 15.2 / 46.9 / 126 (x1.7) | 14.4 / 42.5 / 121 (x1.6) | 15.3 / 46.5 / 98.5 (x1.3) | 1.13 / 2.21 / 4.02 (x0.055) |
| f32 | II | seed 184 | 1e-9 | 11.1 / 20.9 / 127 | 11.7 / 22.6 / 134 (x1.1) | 13.4 / 26.3 / 65.3 (x0.51) | 13.1 / 25.9 / 138 (x1.1) | 13.2 / 24.7 / 138 (x1.1) | 0.58 / 0.614 / 0.729 (x0.0057) |
| f64 | I | seed 23 | 1e-4 | 6.14e-09 / 9.05e-09 / 1.38e-08 | 6.15e-09 / 9e-09 / 1.42e-08 (x1) | 7.49e-09 / 1.06e-08 / 1.64e-08 (x1.2) | 7.72e-09 / 1.11e-08 / 1.59e-08 (x1.1) | 7.72e-09 / 1.11e-08 / 1.59e-08 (x1.1) | - |
| f64 | II | seed 23 | 1e-4 | 5.35e-10 / 1.02e-09 / 1.82e-09 | 5.25e-10 / 1.03e-09 / 1.78e-09 (x0.98) | 5.35e-10 / 1.02e-09 / 1.82e-09 (x1) | 5.35e-10 / 1.02e-09 / 1.82e-09 (x1) | 5.35e-10 / 1.02e-09 / 1.82e-09 (x1) | - |
| f64 | I | seed 23 | 1e-8 | 6.14e-05 / 9.05e-05 / 0.000139 | 6.15e-05 / 9e-05 / 0.000142 (x1) | 7.49e-05 / 0.000106 / 0.000164 (x1.2) | 7.72e-05 / 0.000111 / 0.000159 (x1.1) | 7.72e-05 / 0.000111 / 0.000159 (x1.1) | - |
| f64 | II | seed 23 | 1e-8 | 5.35e-06 / 1.02e-05 / 1.82e-05 | 5.25e-06 / 1.03e-05 / 1.78e-05 (x0.98) | 5.35e-06 / 1.02e-05 / 1.82e-05 (x1) | 5.35e-06 / 1.02e-05 / 1.82e-05 (x1) | 5.35e-06 / 1.02e-05 / 1.82e-05 (x1) | - |
| f64 | I | seed 23 | 1e-12 | 0.368 / 0.63 / 2.04 | 0.363 / 0.658 / 3.54 (x1.7) | 0.116 / 0.575 / 5.05 (x2.5) | 0.14 / 0.538 / 1.42 (x0.7) | 0.14 / 0.538 / 1.42 (x0.7) | - |
| f64 | II | seed 23 | 1e-12 | 0.0552 / 0.111 / 0.188 | 0.0531 / 0.113 / 0.178 (x0.95) | 0.0551 / 0.113 / 0.177 (x0.94) | 0.0551 / 0.116 / 0.188 (x1) | 0.0551 / 0.116 / 0.188 (x1) | - |
| f64 | I | seed 23 | 1e-17 | 2.37 / 5 / 15.3 | 2.4 / 4.74 / 41.7 (x2.7) | 2.21 / 5.66 / 2.66e+03 (x1.7e+02) | 2.25 / 5.33 / 336 (x22) | 2.25 / 5.32 / 336 (x22) | - |
| f64 | II | seed 23 | 1e-17 | 2.38 / 5.11 / 8.57 | 2.43 / 5.32 / 9.71 (x1.1) | 2.37 / 5.37 / 8.48 (x0.99) | 2.49 / 5.07 / 7.83 (x0.91) | 2.49 / 5.02 / 7.83 (x0.91) | - |
| f64 | I | seed 69 | 1e-4 | 2.88 / 2.88 / 2.88 | 2.88 / 2.88 / 2.88 (x1) | 2.88 / 2.88 / 2.88 (x1) | 2.88 / 2.88 / 2.88 (x1) | 2.88 / 2.88 / 2.88 (x1) | - |
| f64 | II | seed 69 | 1e-4 | 2.93 / 2.93 / 2.93 | 2.93 / 2.93 / 2.93 (x1) | 2.93 / 2.93 / 2.93 (x1) | 2.93 / 2.93 / 2.93 (x1) | 2.93 / 2.93 / 2.93 (x1) | - |
| f64 | I | seed 69 | 1e-8 | 5.18e-05 / 8.6e-05 / 0.000154 | 5.29e-05 / 8.62e-05 / 0.000156 (x1) | 4.71e-05 / 8.49e-05 / 0.000148 (x0.96) | 4.88e-05 / 8.42e-05 / 0.000152 (x0.99) | 4.88e-05 / 8.42e-05 / 0.000152 (x0.99) | - |
| f64 | II | seed 69 | 1e-8 | 1.67e-05 / 3.3e-05 / 6.76e-05 | 1.75e-05 / 3.36e-05 / 5.8e-05 (x0.86) | 1.67e-05 / 3.3e-05 / 6.76e-05 (x1) | 1.67e-05 / 3.3e-05 / 6.76e-05 (x1) | 1.67e-05 / 3.3e-05 / 6.76e-05 (x1) | - |
| f64 | I | seed 69 | 1e-12 | 0.519 / 0.854 / 2.96 | 0.528 / 0.868 / 1.92 (x0.65) | 0.47 / 0.852 / 2.66 (x0.9) | 0.485 / 0.85 / 1.52 (x0.51) | 0.485 / 0.85 / 1.52 (x0.51) | - |
| f64 | II | seed 69 | 1e-12 | 0.167 / 0.33 / 0.676 | 0.175 / 0.336 / 0.58 (x0.86) | 0.167 / 0.33 / 0.676 (x1) | 0.167 / 0.33 / 0.676 (x1) | 0.167 / 0.33 / 0.676 (x1) | - |
| f64 | I | seed 69 | 1e-17 | 6.45 / 28.7 / 206 | 6.25 / 23.9 / 228 (x1.1) | 44.6 / 116 / 241 (x1.2) | 45.5 / 122 / 266 (x1.3) | 45.5 / 122 / 266 (x1.3) | - |
| f64 | II | seed 69 | 1e-17 | 8 / 14.3 / 30.5 | 7.89 / 14.8 / 25.7 (x0.84) | 7.91 / 14.8 / 26.2 (x0.86) | 7.93 / 14.8 / 26.2 (x0.86) | 7.94 / 14.8 / 26.2 (x0.86) | - |
| f64 | I | Dirichlet kernel | 1e-4 | 0.012 / 0.0182 / 1.64 | 0.012 / 0.0182 / 13.8 (x8.4) | 0.012 / 0.0123 / 12.9 (x7.8) | 0.012 / 0.0123 / 1.09 (x0.66) | 0.012 / 0.0123 / 1.09 (x0.66) | - |
| f64 | II | Dirichlet kernel | 1e-4 | 0.0593 / 0.321 / 776 | 0.0594 / 0.325 / 652 (x0.84) | 0.0576 / 0.0664 / 594 (x0.77) | 0.0576 / 0.0667 / 58.5 (x0.075) | 0.0576 / 0.0667 / 58.5 (x0.075) | - |
| f64 | I | Dirichlet kernel | 1e-8 | 0.0391 / 0.296 / 2.21 | 0.0381 / 0.292 / 1.97 (x0.89) | 0.0442 / 0.236 / 1.59 (x0.72) | 0.0436 / 0.234 / 1.61 (x0.73) | 0.0435 / 0.234 / 1.57 (x0.71) | - |
| f64 | II | Dirichlet kernel | 1e-8 | 0.194 / 1.54 / 11.6 | 0.195 / 1.5 / 52 (x4.5) | 0.882 / 3.45 / 30 (x2.6) | 1.09 / 3.35 / 30 (x2.6) | 1.09 / 3.42 / 30 (x2.6) | - |
| f64 | I | Dirichlet kernel | 1e-12 | 9.07 / 76.3 / 1.56e+03 | 8.75 / 75.3 / 1.2e+03 (x0.77) | 21.1 / 131 / 2.56e+03 (x1.6) | 26.2 / 216 / 1.05e+03 (x0.67) | 24.6 / 197 / 1.05e+03 (x0.67) | - |
| f64 | II | Dirichlet kernel | 1e-12 | 382 / 1.31e+03 / 1.61e+05 | 384 / 1.29e+03 / 1.33e+04 (x0.083) | 437 / 917 / 5.53e+03 (x0.034) | 444 / 993 / 2.73e+05 (x1.7) | 452 / 965 / 2.41e+05 (x1.5) | - |
| f64 | I | Dirichlet kernel | 1e-17 | 20.9 / 43.2 / 6.79e+03 | 20.9 / 53.9 / 7.83e+03 (x1.2) | 21.9 / 29.5 / 4.6e+03 (x0.68) | 21.5 / 30.7 / 4.3e+03 (x0.63) | 22.5 / 31.4 / 1.03e+04 (x1.5) | - |
| f64 | II | Dirichlet kernel | 1e-17 | 2.67e+06 / 9.69e+06 / 2.41e+07 | 2.67e+06 / 1e+07 / 2.91e+07 (x1.2) | 2.91e+06 / 8.35e+06 / 2.14e+07 (x0.89) | 3.2e+06 / 1.08e+07 / 1.65e+08 (x6.9) | 3.15e+06 / 1.13e+07 / 5.87e+07 (x2.4) | - |

## All cases on arm64: Every step

Largest excess of `||L w||` over the smallest singular value, in `u ||L||`, where that value is at most `0.01 ||L||`:

| type | method | functions | noise | close roots | peaks | amplitudes | random sums |
|---|---|---|---|---|---|---|---|
| f32 | svd | 1.01 | 0.19 | 1.49 | 1.60 | 1.82 | 3.75 |
| f32 | fresh | 1.90 | 0.11 | 1.31 | 1.12 | 1.65 | 3.33 |
| f32 | updated | 1.75 | 0.20 | 0.98 | 1.15 | 1.32 | 2.92 |
| f64 | svd | 1.49 | 0.04 | 0.42 | 0.53 | 2.34 | 2.34 |
| f64 | fresh | 1.43 | 0.06 | 0.23 | 0.11 | 1.75 | 1.82 |
| f64 | updated | 1.31 | 0.05 | 0.32 | 0.07 | 1.19 | 1.44 |
| c32 | svd | 0.54 | 0.03 | 2.68 | 1.47 | 1.74 | 3.21 |
| c32 | fresh | 0.18 | 0.02 | 0.58 | 1.29 | 1.45 | 2.11 |
| c32 | updated | 1.01 | 0.02 | 0.97 | 1.11 | 0.89 | 1.68 |
| c64 | svd | 0.97 | 0.03 | 2.59 | 0.15 | 2.38 | 2.83 |
| c64 | fresh | 0.57 | 0.03 | 1.47 | 0.10 | 1.27 | 1.73 |
| c64 | updated | 95.88 | 0.03 | 0.76 | 0.04 | 0.54 | 1.50 |

The same where that singular value is above `0.01 ||L||`; the reference itself is uncertain by about 3 there:

| type | method | functions | noise | close roots | peaks | amplitudes | random sums |
|---|---|---|---|---|---|---|---|
| f32 | svd | 0.07 | 0.24 | 0.07 | 0.07 | 2.5e-07 | 0.23 |
| f32 | fresh | 0.07 | 0.20 | 0.09 | 0.16 | 1.3e-06 | 0.23 |
| f32 | updated | 0.07 | 0.15 | 0.15 | 0.06 | 2.3e-07 | 0.23 |
| f64 | svd | 2.20 | 2.92 | 1.81 | 2.86 | 2.20 | 2.22 |
| f64 | fresh | 2.20 | 2.92 | 1.81 | 2.86 | 2.93 | 2.35 |
| f64 | updated | 1.76 | 2.19 | 0.99 | 2.86 | 2.20 | 2.35 |
| c32 | svd | 1.4e-05 | 3.8e-07 | 9.4e-08 | 3.7e-06 | 1.4e-09 | 1.6e-05 |
| c32 | fresh | 8.0e-06 | 5.9e-07 | 3.9e-07 | 5.0e-06 | 1.4e-09 | 1.8e-05 |
| c32 | updated | 6.6e-06 | 8.7e-08 | 4.9e-08 | 3.4e-06 | 1.4e-09 | 2.0e-05 |
| c64 | svd | 1.58 | 0.73 | 0.69 | 0.19 | 0.0e+00 | 1.57 |
| c64 | fresh | 2.37 | 0.73 | 0.69 | 0.19 | 0.0e+00 | 1.33 |
| c64 | updated | 1.58 | 0.73 | 0.69 | 0.16 | 0.0e+00 | 1.18 |

Largest error of a singular value, in `u ||L||` (0 for the SVD in double precision by construction: it is the reference):

| type | method | functions | noise | close roots | peaks | amplitudes | random sums |
|---|---|---|---|---|---|---|---|
| f32 | svd | 10.57 | 17.25 | 5.77 | 7.37 | 4.11 | 22.75 |
| f32 | fresh | 3.88 | 2.15 | 1.57 | 1.61 | 1.35 | 9.31 |
| f32 | updated | 13.94 | 6.25 | 2.23 | 2.85 | 1.48 | 54.09 |
| f64 | svd | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 |
| f64 | fresh | 7.20 | 10.54 | 6.52 | 7.82 | 3.77 | 13.30 |
| f64 | updated | 7.98 | 9.40 | 7.25 | 6.95 | 5.65 | 65.70 |
| c32 | svd | 7.42 | 8.08 | 3.01 | 4.02 | 1.66 | 10.65 |
| c32 | fresh | 1.98 | 4.46 | 1.17 | 2.02 | 1.48 | 3.61 |
| c32 | updated | 221.00 | 6.64 | 2.63 | 1.07 | 1.60 | 107.80 |
| c64 | svd | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 |
| c64 | fresh | 8.06 | 13.70 | 3.30 | 5.45 | 3.78 | 10.56 |
| c64 | updated | 1.9e+09 | 19.18 | 5.09 | 6.36 | 2.83 | 40.02 |

Largest loss of orthogonality `||P^H P - I|| / u`, `P = Q S^-1`:

| type | method | functions | noise | close roots | peaks | amplitudes | random sums |
|---|---|---|---|---|---|---|---|
| f32 | updated | 5.5e+06 | 140.60 | 44.85 | 157.60 | 5.97 | 6.7e+03 |
| f64 | updated | 3.8e+14 | 175.70 | 244.50 | 49.00 | 10.62 | 3.0e+04 |
| c32 | updated | 8.4e+06 | 18.81 | 26.62 | 3.67 | 3.62 | 1.8e+04 |
| c64 | updated | 1.6e+17 | 33.16 | 95.28 | 15.00 | 17.04 | 1.2e+04 |

Largest entry of `Q^H Q - K`, in `u`:

| type | method | functions | noise | close roots | peaks | amplitudes | random sums |
|---|---|---|---|---|---|---|---|
| f32 | updated | 2.0e+05 | 6.30 | 3.07 | 8.94 | 2.63 | 73.68 |
| f64 | updated | 2.0e+13 | 10.50 | 6.50 | 11.00 | 9.00 | 560.20 |
| c32 | updated | 4.0e+06 | 4.08 | 6.38 | 2.72 | 2.05 | 445.70 |
| c64 | updated | 4.5e+15 | 14.50 | 9.00 | 15.00 | 8.25 | 13.00 |

Steps, rebuilds and failed fits:

| type | method | steps | rebuilds | failed |
|---|---|---|---|---|
| f32 | svd | 3011 | 0 | 0 |
| f32 | fresh | 2988 | 0 | 0 |
| f32 | updated | 3009 | 61 | 0 |
| f64 | svd | 3465 | 0 | 0 |
| f64 | fresh | 3465 | 0 | 0 |
| f64 | updated | 3457 | 93 | 0 |
| c32 | svd | 3539 | 0 | 0 |
| c32 | fresh | 3539 | 0 | 0 |
| c32 | updated | 3544 | 15 | 0 |
| c64 | svd | 4566 | 0 | 0 |
| c64 | fresh | 4556 | 0 | 0 |
| c64 | updated | 4555 | 39 | 0 |

Cases with a loss of orthogonality above `1e3 u`:

| type | case | steps | rebuilds | median / u | largest / u |
|---|---|---|---|---|---|
| f32 | sinc | 38 | 0 | 3.778e0 | 1.473e3 |
| f32 | Dirichlet kernel | 76 | 1 | 3.962e2 | 5.529e6 |
| f64 | J0(100 pi x) | 96 | 0 | 1.228e1 | 3.529e10 |
| f64 | sinc | 70 | 8 | 1.435e1 | 4.158e11 |
| f64 | Dirichlet kernel | 155 | 10 | 1.851e1 | 3.754e14 |
| c32 | Dirichlet kernel | 158 | 2 | 5.319e0 | 8.389e6 |
| c64 | J0(100 pi x) | 178 | 0 | 1.650e1 | 5.765e9 |
| c64 | sinc | 128 | 6 | 1.348e1 | 1.003e15 |
| c64 | sinc, zero imaginary part | 127 | 3 | 2.832e1 | 1.345e12 |
| c64 | complex Gaussian | 116 | 1 | 1.084e1 | 2.210e13 |
| c64 | Dirichlet kernel | 300 | 15 | 1.620e1 | 1.644e17 |
| f32 | 9 of 200 random sums |  |  |  | 6.662e+03 |
| f64 | 11 of 200 random sums |  |  |  | 3.040e+04 |
| c32 | 8 of 200 random sums |  |  |  | 1.822e+04 |
| c64 | 14 of 200 random sums |  |  |  | 1.186e+04 |

## All cases on arm64: Whole fits

Failed fits: 0

Cells (a case, a variant and an `eps`) whose largest residual / `eps` is more than 5 times that of `svd`; in brackets those where it is above 1 as well. `svd-again` is the baseline with other moves, so its count is that of chance.

| type | method | named cases | random sums |
|---|---|---|---|
| f32 | svd-again | 0 (0) of 184 | 1 (1) of 1600 |
| f32 | fresh | 2 (2) of 184 | 0 (0) of 1600 |
| f32 | updated | 0 (0) of 184 | 0 (0) of 1600 |
| f32 | updated+cache | 1 (1) of 184 | 0 (0) of 1600 |
| f32 | svd/select64 | 2 (2) of 184 | 6 (6) of 1600 |
| f32 | fresh/select64 | 2 (2) of 184 | 6 (6) of 1600 |
| f32 | updated/select64 | 2 (2) of 184 | 6 (6) of 1600 |
| f32 | svd/roots64 | 0 (0) of 184 | 0 (0) of 1600 |
| f32 | fresh/roots64 | 0 (0) of 184 | 0 (0) of 1600 |
| f32 | updated/roots64 | 0 (0) of 184 | 0 (0) of 1600 |
| f64 | svd-again | 0 (0) of 184 | 0 (0) of 1600 |
| f64 | fresh | 0 (0) of 184 | 1 (1) of 1600 |
| f64 | updated | 1 (1) of 184 | 1 (1) of 1600 |
| f64 | updated+cache | 2 (2) of 184 | 1 (1) of 1600 |
| c32 | svd-again | 0 (0) of 192 | 0 (0) of 1600 |
| c32 | fresh | 0 (0) of 192 | 0 (0) of 1600 |
| c32 | updated | 0 (0) of 192 | 0 (0) of 1600 |
| c32 | updated+cache | 0 (0) of 192 | 0 (0) of 1600 |
| c32 | svd/select64 | 0 (0) of 192 | 0 (0) of 1600 |
| c32 | fresh/select64 | 0 (0) of 192 | 0 (0) of 1600 |
| c32 | updated/select64 | 0 (0) of 192 | 0 (0) of 1600 |
| c32 | svd/roots64 | 0 (0) of 192 | 0 (0) of 1600 |
| c32 | fresh/roots64 | 0 (0) of 192 | 0 (0) of 1600 |
| c32 | updated/roots64 | 0 (0) of 192 | 0 (0) of 1600 |
| c64 | svd-again | 0 (0) of 192 | 0 (0) of 1600 |
| c64 | fresh | 1 (1) of 192 | 0 (0) of 1600 |
| c64 | updated | 2 (2) of 192 | 0 (0) of 1600 |
| c64 | updated+cache | 2 (2) of 192 | 0 (0) of 1600 |

Largest residual / `eps` over all cells but the random sums, by `eps`; the median of the medians in brackets:

`f32`, variant I, without noise:

| method | 1e-2 | 1e-3 | 1e-4 | 1e-9 |
|---|---|---|---|---|
| svd | 70.96 (0.23) | 553.70 (0.38) | 5.1e+03 (0.83) | 3.5e+04 (4.52) |
| svd-again | 60.11 (0.23) | 517.90 (0.38) | 5.1e+03 (0.87) | 3.6e+04 (4.55) |
| fresh | 66.75 (0.22) | 565.30 (0.37) | 5.3e+03 (0.85) | 3.8e+04 (4.49) |
| updated | 66.46 (0.23) | 555.60 (0.37) | 5.5e+03 (0.92) | 3.8e+04 (4.46) |
| updated+cache | 66.46 (0.23) | 564.60 (0.37) | 5.4e+03 (0.97) | 3.8e+04 (4.67) |
| svd/select64 | 60.27 (0.10) | 589.50 (0.34) | 5.6e+03 (0.92) | 3.8e+04 (4.66) |
| fresh/select64 | 60.27 (0.10) | 589.50 (0.34) | 5.6e+03 (0.92) | 3.8e+04 (4.66) |
| updated/select64 | 60.27 (0.10) | 589.50 (0.34) | 5.6e+03 (0.92) | 3.8e+04 (4.66) |
| svd/roots64 | 60.27 (0.10) | 577.70 (0.33) | 5.6e+03 (0.37) | 3.8e+04 (0.58) |
| fresh/roots64 | 60.27 (0.10) | 577.70 (0.33) | 5.6e+03 (0.37) | 3.8e+04 (0.58) |
| updated/roots64 | 60.27 (0.10) | 577.70 (0.33) | 5.6e+03 (0.37) | 3.8e+04 (0.58) |

`f32`, variant II, without noise:

| method | 1e-2 | 1e-3 | 1e-4 | 1e-9 |
|---|---|---|---|---|
| svd | 59.90 (0.11) | 393.10 (0.13) | 3.8e+03 (0.70) | 3.4e+04 (6.07) |
| svd-again | 47.65 (0.10) | 499.50 (0.14) | 4.3e+03 (0.75) | 3.5e+04 (6.49) |
| fresh | 41.21 (0.11) | 348.30 (0.25) | 4.3e+03 (0.70) | 3.2e+04 (6.07) |
| updated | 66.42 (0.11) | 369.60 (0.25) | 3.6e+03 (0.70) | 3.2e+04 (6.07) |
| updated+cache | 61.21 (0.11) | 612.10 (0.25) | 4.0e+03 (0.70) | 3.4e+04 (6.07) |
| svd/select64 | 52.26 (0.11) | 478.10 (0.13) | 4.1e+03 (0.73) | 3.6e+04 (6.07) |
| fresh/select64 | 52.26 (0.11) | 478.10 (0.13) | 4.1e+03 (0.73) | 3.6e+04 (6.07) |
| updated/select64 | 52.26 (0.11) | 478.10 (0.13) | 4.1e+03 (0.73) | 3.6e+04 (6.07) |
| svd/roots64 | 46.91 (0.11) | 469.10 (0.08) | 4.7e+03 (0.08) | 3.0e+04 (0.58) |
| fresh/roots64 | 46.91 (0.11) | 469.10 (0.08) | 4.7e+03 (0.08) | 3.0e+04 (0.58) |
| updated/roots64 | 46.91 (0.11) | 469.10 (0.08) | 4.7e+03 (0.08) | 3.0e+04 (0.58) |

`f64`, variant I, without noise:

| method | 1e-4 | 1e-8 | 1e-12 | 1e-17 |
|---|---|---|---|---|
| svd | 7.21 (0.10) | 11.58 (0.09) | 672.50 (0.58) | 1.4e+03 (7.98) |
| svd-again | 7.21 (0.10) | 11.58 (0.09) | 489.00 (0.58) | 1.6e+03 (7.76) |
| fresh | 7.21 (0.10) | 11.58 (0.09) | 538.00 (0.58) | 298.70 (7.95) |
| updated | 7.21 (0.10) | 11.58 (0.09) | 749.80 (0.58) | 209.40 (8.47) |
| updated+cache | 7.21 (0.10) | 11.58 (0.09) | 749.80 (0.58) | 1.0e+04 (8.30) |

`f64`, variant II, without noise:

| method | 1e-4 | 1e-8 | 1e-12 | 1e-17 |
|---|---|---|---|---|
| svd | 14.71 (0.05) | 7.57 (0.06) | 1.2e+04 (0.34) | 1.5e+09 (13.45) |
| svd-again | 8.52 (0.05) | 5.76 (0.06) | 9.9e+03 (0.36) | 1.4e+09 (12.70) |
| fresh | 9.30 (0.05) | 14.73 (0.06) | 3.8e+03 (0.34) | 1.4e+09 (13.45) |
| updated | 9.30 (0.05) | 9.39 (0.06) | 2.3e+05 (0.34) | 1.5e+09 (13.45) |
| updated+cache | 9.30 (0.05) | 11.42 (0.06) | 2.3e+05 (0.34) | 1.5e+09 (13.45) |

`c32`, variant I, without noise:

| method | 1e-2 | 1e-3 | 1e-4 | 1e-9 |
|---|---|---|---|---|
| svd | 56.26 (0.56) | 516.20 (0.74) | 4.8e+03 (0.98) | 3.5e+04 (5.74) |
| svd-again | 57.34 (0.56) | 511.00 (0.74) | 4.4e+03 (0.98) | 3.7e+04 (5.75) |
| fresh | 53.51 (0.56) | 543.60 (0.74) | 4.0e+03 (0.99) | 3.6e+04 (5.75) |
| updated | 48.36 (0.56) | 542.50 (0.74) | 4.9e+03 (0.95) | 3.4e+04 (5.71) |
| updated+cache | 47.83 (0.56) | 543.00 (0.74) | 4.0e+03 (0.95) | 3.5e+04 (5.71) |
| svd/select64 | 56.22 (0.56) | 498.30 (0.74) | 4.4e+03 (1.01) | 2.9e+04 (5.07) |
| fresh/select64 | 56.23 (0.56) | 498.30 (0.74) | 4.4e+03 (0.98) | 2.9e+04 (5.07) |
| updated/select64 | 56.23 (0.56) | 498.30 (0.74) | 4.4e+03 (1.01) | 2.9e+04 (5.07) |
| svd/roots64 | 56.22 (0.56) | 498.30 (0.74) | 4.4e+03 (0.11) | 2.9e+04 (0.70) |
| fresh/roots64 | 56.22 (0.56) | 498.30 (0.74) | 4.4e+03 (0.11) | 2.9e+04 (0.70) |
| updated/roots64 | 56.22 (0.56) | 498.30 (0.74) | 4.4e+03 (0.11) | 2.9e+04 (0.70) |

`c32`, variant II, without noise:

| method | 1e-2 | 1e-3 | 1e-4 | 1e-9 |
|---|---|---|---|---|
| svd | 34.03 (0.46) | 324.30 (0.46) | 3.3e+03 (1.30) | 2.8e+04 (4.00) |
| svd-again | 46.31 (0.46) | 311.60 (0.46) | 3.1e+03 (1.34) | 2.7e+04 (4.01) |
| fresh | 33.08 (0.46) | 323.60 (0.46) | 3.2e+03 (1.30) | 3.2e+04 (4.09) |
| updated | 32.30 (0.46) | 323.00 (0.46) | 3.4e+03 (1.30) | 2.9e+04 (4.09) |
| updated+cache | 33.98 (0.46) | 325.00 (0.46) | 3.5e+03 (1.30) | 3.0e+04 (4.09) |
| svd/select64 | 31.81 (0.46) | 328.00 (0.46) | 3.2e+03 (1.30) | 2.7e+04 (4.09) |
| fresh/select64 | 31.81 (0.46) | 328.00 (0.46) | 3.2e+03 (1.30) | 2.7e+04 (4.09) |
| updated/select64 | 31.81 (0.46) | 328.00 (0.46) | 3.2e+03 (1.30) | 2.7e+04 (4.09) |
| svd/roots64 | 35.34 (0.46) | 338.10 (0.46) | 3.7e+03 (0.11) | 3.1e+04 (0.69) |
| fresh/roots64 | 35.34 (0.46) | 338.10 (0.46) | 3.7e+03 (0.11) | 3.1e+04 (0.69) |
| updated/roots64 | 35.34 (0.46) | 338.10 (0.46) | 3.7e+03 (0.11) | 3.1e+04 (0.69) |

`c64`, variant I, without noise:

| method | 1e-4 | 1e-8 | 1e-12 | 1e-17 |
|---|---|---|---|---|
| svd | 22.29 (0.06) | 8.61 (0.10) | 13.86 (0.90) | 164.20 (7.35) |
| svd-again | 22.29 (0.06) | 8.61 (0.10) | 5.81 (0.89) | 201.70 (7.56) |
| fresh | 22.29 (0.06) | 8.61 (0.10) | 7.70 (1.05) | 185.20 (7.95) |
| updated | 22.29 (0.06) | 8.61 (0.10) | 14.28 (0.89) | 1.2e+03 (8.15) |
| updated+cache | 22.29 (0.06) | 8.61 (0.10) | 14.28 (0.89) | 2.9e+03 (8.15) |

`c64`, variant II, without noise:

| method | 1e-4 | 1e-8 | 1e-12 | 1e-17 |
|---|---|---|---|---|
| svd | 16.58 (0.10) | 8.18 (0.10) | 1.1e+04 (1.03) | 2.3e+06 (17.88) |
| svd-again | 16.58 (0.10) | 8.18 (0.10) | 1.1e+04 (1.04) | 4.1e+06 (17.08) |
| fresh | 16.58 (0.10) | 8.18 (0.10) | 1.3e+04 (1.03) | 1.7e+07 (17.88) |
| updated | 16.58 (0.10) | 8.18 (0.10) | 7.8e+03 (1.03) | 1.9e+07 (17.88) |
| updated+cache | 16.58 (0.10) | 8.18 (0.10) | 7.8e+03 (1.03) | 1.5e+07 (17.88) |

Difference of the median number of terms from `svd`, over all cells: smallest, mean, largest

| type | method | smallest | mean | largest |
|---|---|---|---|---|
| f32 | svd-again | -2 | +0.000 | 2 |
| f32 | fresh | -4 | -0.012 | 2 |
| f32 | updated | -4 | -0.007 | 2 |
| f32 | updated+cache | -3 | -0.008 | 2 |
| f32 | svd/select64 | -5 | -0.041 | 3 |
| f32 | fresh/select64 | -5 | -0.041 | 3 |
| f32 | updated/select64 | -5 | -0.041 | 3 |
| f32 | svd/roots64 | -5 | +0.285 | 18 |
| f32 | fresh/roots64 | -5 | +0.285 | 18 |
| f32 | updated/roots64 | -5 | +0.285 | 18 |
| f64 | svd-again | -3 | +0.005 | 2 |
| f64 | fresh | -2 | +0.004 | 5 |
| f64 | updated | -2 | +0.002 | 4 |
| f64 | updated+cache | -2 | +0.001 | 4 |
| c32 | svd-again | 0 | +0.003 | 1 |
| c32 | fresh | -1 | +0.002 | 1 |
| c32 | updated | -1 | +0.001 | 1 |
| c32 | updated+cache | -1 | +0.002 | 1 |
| c32 | svd/select64 | -1 | +0.006 | 2 |
| c32 | fresh/select64 | -1 | +0.006 | 2 |
| c32 | updated/select64 | -1 | +0.006 | 2 |
| c32 | svd/roots64 | -1 | +0.015 | 5 |
| c32 | fresh/roots64 | -1 | +0.015 | 5 |
| c32 | updated/roots64 | -1 | +0.015 | 5 |
| c64 | svd-again | -1 | +0.000 | 1 |
| c64 | fresh | -1 | +0.002 | 1 |
| c64 | updated | -1 | +0.000 | 2 |
| c64 | updated+cache | -1 | +0.000 | 1 |

Every named cell beyond the factor 5, and the ten worst random sums of a type and method:

| type | method | variant | case | eps | svd | method | factor | medians |
|---|---|---|---|---|---|---|---|---|
| f32 | svd-again | II | seed 184 | 1e-9 | 18.26 | 133.60 | 7.32 | 10.32 / 10.33 |
| f32 | fresh | I | sinc | 1e-9 | 3.38 | 27.48 | 8.14 | 0.46 / 2.77 |
| f32 | fresh | I | sinc | 1e-4 | 2.57 | 16.51 | 6.42 | 0.35 / 0.40 |
| f32 | updated+cache | I | sinc | 1e-9 | 3.38 | 58.15 | 17.23 | 0.46 / 2.58 |
| f32 | svd/select64 | I | sinc | 1e-9 | 3.38 | 300.70 | 89.10 | 0.46 / 3.22 |
| f32 | svd/select64 | I | sinc | 1e-4 | 2.57 | 38.91 | 15.13 | 0.35 / 0.39 |
| f32 | svd/select64 | I | seed 21 | 1e-9 | 12.59 | 99.13 | 7.87 | 3.23 / 7.58 |
| f32 | svd/select64 | I | seed 91 | 1e-9 | 1.10 | 6.91 | 6.29 | 0.51 / 2.80 |
| f32 | svd/select64 | I | seed 21 | 1e-4 | 2.05 | 12.24 | 5.96 | 0.39 / 6.97 |
| f32 | svd/select64 | I | seed 3 | 1e-9 | 5.22 | 30.84 | 5.91 | 3.32 / 5.50 |
| f32 | svd/select64 | I | seed 152 | 1e-9 | 6.32 | 35.82 | 5.67 | 4.76 / 13.97 |
| f32 | svd/select64 | II | seed 184 | 1e-9 | 18.26 | 102.70 | 5.62 | 10.32 / 15.89 |
| f32 | fresh/select64 | I | sinc | 1e-9 | 3.38 | 300.70 | 89.10 | 0.46 / 3.22 |
| f32 | fresh/select64 | I | sinc | 1e-4 | 2.57 | 38.91 | 15.13 | 0.35 / 0.39 |
| f32 | fresh/select64 | I | seed 21 | 1e-9 | 12.59 | 99.13 | 7.87 | 3.23 / 8.12 |
| f32 | fresh/select64 | I | seed 91 | 1e-9 | 1.10 | 6.91 | 6.29 | 0.51 / 2.80 |
| f32 | fresh/select64 | I | seed 21 | 1e-4 | 2.05 | 12.24 | 5.96 | 0.39 / 6.97 |
| f32 | fresh/select64 | I | seed 3 | 1e-9 | 5.22 | 30.84 | 5.91 | 3.32 / 5.59 |
| f32 | fresh/select64 | I | seed 152 | 1e-9 | 6.32 | 35.82 | 5.67 | 4.76 / 14.73 |
| f32 | fresh/select64 | II | seed 184 | 1e-9 | 18.26 | 102.70 | 5.62 | 10.32 / 15.89 |
| f32 | updated/select64 | I | sinc | 1e-9 | 3.38 | 300.70 | 89.10 | 0.46 / 3.22 |
| f32 | updated/select64 | I | sinc | 1e-4 | 2.57 | 38.91 | 15.13 | 0.35 / 0.39 |
| f32 | updated/select64 | I | seed 21 | 1e-9 | 12.59 | 99.13 | 7.87 | 3.23 / 8.12 |
| f32 | updated/select64 | I | seed 91 | 1e-9 | 1.10 | 6.91 | 6.29 | 0.51 / 2.80 |
| f32 | updated/select64 | I | seed 21 | 1e-4 | 2.05 | 12.24 | 5.96 | 0.39 / 6.97 |
| f32 | updated/select64 | I | seed 3 | 1e-9 | 5.22 | 30.84 | 5.91 | 3.32 / 5.59 |
| f32 | updated/select64 | I | seed 152 | 1e-9 | 6.32 | 35.82 | 5.67 | 4.76 / 14.73 |
| f32 | updated/select64 | II | seed 184 | 1e-9 | 18.26 | 102.70 | 5.62 | 10.32 / 15.89 |
| f64 | fresh | I | seed 69 | 1e-17 | 33.31 | 199.10 | 5.98 | 9.08 / 44.68 |
| f64 | updated | II | Dirichlet kernel | 1e-12 | 1.2e+04 | 2.3e+05 | 19.81 | 397.70 / 492.00 |
| f64 | updated | I | seed 23 | 1e-17 | 6.81 | 56.77 | 8.34 | 2.94 / 2.19 |
| f64 | updated+cache | II | Dirichlet kernel | 1e-12 | 1.2e+04 | 2.3e+05 | 19.81 | 397.70 / 491.80 |
| f64 | updated+cache | I | seed 23 | 1e-17 | 6.81 | 56.77 | 8.34 | 2.94 / 2.19 |
| f64 | updated+cache | I | Dirichlet kernel | 1e-17 | 1.4e+03 | 1.0e+04 | 7.57 | 23.12 / 23.10 |
| c64 | fresh | II | Dirichlet kernel | 1e-17 | 2.3e+06 | 1.7e+07 | 7.27 | 3.9e+05 / 5.4e+05 |
| c64 | updated | I | Dirichlet kernel | 1e-17 | 49.31 | 1.2e+03 | 24.36 | 7.27 / 11.32 |
| c64 | updated | II | Dirichlet kernel | 1e-17 | 2.3e+06 | 1.9e+07 | 8.52 | 3.9e+05 / 3.2e+05 |
| c64 | updated+cache | I | Dirichlet kernel | 1e-17 | 49.31 | 2.9e+03 | 58.57 | 7.27 / 10.88 |
| c64 | updated+cache | II | Dirichlet kernel | 1e-17 | 2.3e+06 | 1.5e+07 | 6.72 | 3.9e+05 / 1.5e+05 |

## The same cells with 1000 trials, x86-64

| type | variant | case | eps | svd | svd-again | fresh | updated | updated+cache | svd/roots64 |
|---|---|---|---|---|---|---|---|---|---|
| c64 | I | Dirichlet kernel | 1e-4 | 0.0481 / 12.6 / 53.1 | 0.0478 / 12.5 / 52.1 (x0.98) | 0.049 / 12.5 / 46.6 (x0.88) | 0.049 / 12.5 / 50.5 (x0.95) | 0.0489 / 12.5 / 50.5 (x0.95) | - |
| c64 | II | Dirichlet kernel | 1e-4 | 0.0649 / 0.12 / 1.4 | 0.064 / 0.118 / 0.927 (x0.66) | 0.0898 / 0.12 / 0.225 (x0.16) | 0.0902 / 0.12 / 0.833 (x0.6) | 0.0902 / 0.12 / 0.833 (x0.6) | - |
| c64 | I | Dirichlet kernel | 1e-8 | 0.0579 / 0.161 / 2.15 | 0.0575 / 0.16 / 50.4 (x23) | 0.0587 / 0.148 / 1.22 (x0.57) | 0.059 / 0.153 / 1.62 (x0.76) | 0.059 / 0.152 / 1.62 (x0.76) | - |
| c64 | II | Dirichlet kernel | 1e-8 | 0.0397 / 0.566 / 4.18 | 0.0395 / 0.13 / 4.13 (x0.99) | 0.0418 / 0.525 / 1.86 (x0.45) | 0.0433 / 0.615 / 3.87 (x0.93) | 0.0433 / 0.601 / 3.87 (x0.93) | - |
| c64 | I | Dirichlet kernel | 1e-12 | 0.743 / 4.29 / 11 | 0.741 / 4.33 / 11.6 (x1.1) | 0.816 / 4.86 / 9.12 (x0.83) | 0.825 / 4.64 / 20.1 (x1.8) | 0.803 / 4.62 / 20.1 (x1.8) | - |
| c64 | II | Dirichlet kernel | 1e-12 | 1.73e+03 / 2.58e+03 / 1.74e+04 | 1.74e+03 / 2.54e+03 / 1.56e+04 (x0.9) | 1.62e+03 / 2.5e+03 / 2.37e+04 (x1.4) | 1.05e+03 / 2.52e+03 / 4.35e+04 (x2.5) | 1.06e+03 / 2.47e+03 / 4.67e+04 (x2.7) | - |
| c64 | I | Dirichlet kernel | 1e-17 | 7.2 / 19.7 / 441 | 7.35 / 21.3 / 1.27e+03 (x2.9) | 6.86 / 18.3 / 6.34e+03 (x14) | 9.11 / 110 / 4.91e+03 (x11) | 8.27 / 117 / 4.53e+03 (x10) | - |
| c64 | II | Dirichlet kernel | 1e-17 | 4.12e+05 / 1.24e+06 / 1.91e+07 | 4.21e+05 / 1.14e+06 / 1.15e+07 (x0.6) | 4.76e+05 / 1.48e+06 / 1.31e+07 (x0.69) | 4.11e+05 / 5.92e+06 / 5.06e+07 (x2.6) | 4.18e+05 / 4.63e+06 / 4.87e+07 (x2.5) | - |
| f32 | I | sinc | 1e-2 | 0.331 / 0.623 / 0.844 | 0.324 / 0.625 / 0.905 (x1.1) | 0.359 / 0.495 / 0.847 (x1) | 0.344 / 0.445 / 0.852 (x1) | 0.363 / 0.735 / 0.881 (x1) | 0.415 / 0.416 / 0.416 (x0.49) |
| f32 | II | sinc | 1e-2 | 0.287 / 0.456 / 0.457 | 0.286 / 0.456 / 0.457 (x1) | 0.286 / 0.456 / 0.457 (x1) | 0.287 / 0.456 / 0.457 (x1) | 0.286 / 0.288 / 0.457 (x1) | 0.456 / 0.456 / 0.456 (x1) |
| f32 | I | sinc | 1e-3 | 0.444 / 0.636 / 2.03 | 0.452 / 0.636 / 1.99 (x0.98) | 0.632 / 1.67 / 6.01 (x3) | 0.631 / 1.35 / 6.93 (x3.4) | 0.637 / 3.51 / 7.26 (x3.6) | 0.633 / 0.634 / 0.635 (x0.31) |
| f32 | II | sinc | 1e-3 | 0.0344 / 0.815 / 0.831 | 0.0376 / 0.816 / 0.827 (x1) | 0.248 / 0.815 / 0.831 (x1) | 0.248 / 0.816 / 0.831 (x1) | 0.246 / 0.253 / 0.828 (x1) | 0.811 / 0.811 / 0.812 (x0.98) |
| f32 | I | sinc | 1e-4 | 0.338 / 0.542 / 2.23 | 0.34 / 0.531 / 3.74 (x1.7) | 0.39 / 4.57 / 25.2 (x11) | 0.392 / 5.09 / 19.4 (x8.7) | 0.438 / 5.51 / 38.5 (x17) | 0.365 / 0.374 / 0.947 (x0.42) |
| f32 | II | sinc | 1e-4 | 0.44 / 0.571 / 0.747 | 0.438 / 0.557 / 1.03 (x1.4) | 0.385 / 0.569 / 0.752 (x1) | 0.383 / 0.558 / 0.739 (x0.99) | 0.46 / 0.627 / 0.752 (x1) | 0.446 / 0.454 / 0.463 (x0.62) |
| f32 | I | sinc | 1e-9 | 0.405 / 3.15 / 4.62 | 0.426 / 3.13 / 4.88 (x1.1) | 2.62 / 3.75 / 32.9 (x7.1) | 2.62 / 3.4 / 32.7 (x7.1) | 2.2 / 5.98 / 50.7 (x11) | 3.05 / 3.12 / 3.79 (x0.82) |
| f32 | II | sinc | 1e-9 | 2.86 / 4.46 / 13.1 | 2.82 / 4.31 / 15.3 (x1.2) | 3.21 / 4.43 / 11.7 (x0.89) | 3.29 / 4.57 / 7.99 (x0.61) | 2.67 / 4.96 / 10.2 (x0.78) | 3.74 / 3.81 / 3.88 (x0.3) |
| f32 | I | seed 21 | 1e-2 | 0.96 / 0.963 / 0.969 | 0.96 / 0.962 / 0.966 (x1) | 0.96 / 0.963 / 0.967 (x1) | 0.96 / 0.962 / 0.967 (x1) | 0.96 / 0.962 / 0.967 (x1) | 0.959 / 0.959 / 0.959 (x0.99) |
| f32 | II | seed 21 | 1e-2 | 0.531 / 0.534 / 0.538 | 0.531 / 0.534 / 0.537 (x1) | 0.531 / 0.534 / 0.538 (x1) | 0.531 / 0.534 / 0.538 (x1) | 0.531 / 0.534 / 0.538 (x1) | 0.531 / 0.531 / 0.531 (x0.99) |
| f32 | I | seed 21 | 1e-3 | 0.462 / 0.483 / 0.544 | 0.462 / 0.483 / 0.514 (x0.94) | 0.462 / 0.483 / 0.511 (x0.94) | 0.462 / 0.482 / 0.516 (x0.95) | 0.462 / 0.482 / 0.516 (x0.95) | 0.47 / 0.471 / 0.472 (x0.87) |
| f32 | II | seed 21 | 1e-3 | 0.239 / 0.279 / 0.356 | 0.24 / 0.281 / 0.366 (x1) | 0.239 / 0.279 / 0.356 (x1) | 0.239 / 0.279 / 0.356 (x1) | 0.239 / 0.279 / 0.356 (x1) | 0.208 / 0.208 / 0.209 (x0.59) |
| f32 | I | seed 21 | 1e-4 | 0.451 / 0.78 / 2.81 | 0.444 / 0.728 / 3.16 (x1.1) | 0.508 / 1.1 / 20.8 (x7.4) | 0.597 / 1.49 / 7.05 (x2.5) | 0.599 / 1.51 / 7.78 (x2.8) | 0.148 / 0.322 / 0.591 (x0.21) |
| f32 | II | seed 21 | 1e-4 | 0.829 / 1.22 / 2.94 | 0.839 / 1.23 / 1.94 (x0.66) | 0.867 / 1.24 / 1.81 (x0.62) | 0.82 / 1.19 / 1.88 (x0.64) | 0.827 / 1.2 / 1.8 (x0.61) | 0.0446 / 0.0954 / 0.204 (x0.069) |
| f32 | I | seed 21 | 1e-9 | 3.69 / 5.84 / 23.5 | 3.65 / 5.73 / 10.2 (x0.43) | 3.99 / 6.78 / 174 (x7.4) | 4.21 / 7.41 / 59.2 (x2.5) | 4.21 / 7.41 / 65.2 (x2.8) | 0.211 / 0.52 / 0.936 (x0.04) |
| f32 | II | seed 21 | 1e-9 | 6.95 / 10.2 / 24.6 | 7.05 / 10.4 / 16.3 (x0.66) | 7.28 / 10.4 / 15.2 (x0.62) | 6.9 / 10.1 / 15.1 (x0.61) | 6.95 / 10.1 / 15.1 (x0.61) | 0.212 / 0.352 / 1.14 (x0.046) |
| f32 | I | seed 184 | 1e-2 | 3.88 / 3.89 / 3.9 | 3.88 / 3.89 / 3.9 (x1) | 3.88 / 3.89 / 3.9 (x1) | 3.88 / 3.89 / 3.9 (x1) | 3.88 / 3.89 / 3.9 (x1) | 3.88 / 3.88 / 3.88 (x0.99) |
| f32 | II | seed 184 | 1e-2 | 3.46 / 3.47 / 3.48 | 3.46 / 3.47 / 3.48 (x1) | 3.46 / 3.47 / 3.48 (x1) | 3.46 / 3.47 / 3.48 (x1) | 3.46 / 3.47 / 3.48 (x1) | 3.46 / 3.46 / 3.46 (x0.99) |
| f32 | I | seed 184 | 1e-3 | 3.41 / 3.93 / 4.86 | 3.42 / 3.95 / 4.81 (x0.99) | 3.42 / 3.98 / 4.85 (x1) | 3.42 / 3.99 / 4.92 (x1) | 3.42 / 3.99 / 4.92 (x1) | 3.48 / 3.51 / 3.55 (x0.73) |
| f32 | II | seed 184 | 1e-3 | 11.3 / 11.5 / 11.9 | 11.3 / 11.5 / 11.8 (x1) | 11.3 / 11.5 / 11.9 (x1) | 11.3 / 11.5 / 11.9 (x1) | 11.3 / 11.5 / 11.9 (x1) | 11.3 / 11.3 / 11.3 (x0.95) |
| f32 | I | seed 184 | 1e-4 | 4.83 / 10.8 / 21.9 | 4.87 / 10.8 / 20.9 (x0.95) | 4.21 / 7.28 / 23.4 (x1.1) | 4.29 / 8.4 / 19.6 (x0.89) | 4.33 / 8.32 / 19.6 (x0.89) | 1.51 / 1.67 / 1.73 (x0.079) |
| f32 | II | seed 184 | 1e-4 | 2.33 / 3.21 / 4.46 | 2.4 / 3.19 / 4.54 (x1) | 2.34 / 3.29 / 4.51 (x1) | 2.34 / 3.28 / 4.51 (x1) | 2.34 / 3.28 / 4.51 (x1) | 1.75 / 1.79 / 1.8 (x0.4) |
| f32 | I | seed 184 | 1e-9 | 8.8 / 20.2 / 78.4 | 8.83 / 20.1 / 88.6 (x1.1) | 13.2 / 40.8 / 232 (x3) | 13.3 / 42.6 / 136 (x1.7) | 13 / 42.9 / 136 (x1.7) | 1.14 / 2.19 / 3.96 (x0.051) |
| f32 | II | seed 184 | 1e-9 | 12.1 / 23.2 / 138 | 12.3 / 23.7 / 108 (x0.79) | 12.8 / 24.6 / 62.8 (x0.46) | 12.8 / 25.5 / 42.8 (x0.31) | 13.1 / 25.8 / 115 (x0.83) | 0.58 / 0.616 / 0.723 (x0.0053) |
| f64 | I | seed 23 | 1e-4 | 6.18e-09 / 8.71e-09 / 1.39e-08 | 6.19e-09 / 8.82e-09 / 1.73e-08 (x1.2) | 7.39e-09 / 1.07e-08 / 1.7e-08 (x1.2) | 7.77e-09 / 1.1e-08 / 1.76e-08 (x1.3) | 7.77e-09 / 1.1e-08 / 1.76e-08 (x1.3) | - |
| f64 | II | seed 23 | 1e-4 | 4.88e-10 / 9.66e-10 / 1.68e-09 | 4.86e-10 / 9.4e-10 / 1.71e-09 (x1) | 4.88e-10 / 9.66e-10 / 1.68e-09 (x1) | 4.88e-10 / 9.66e-10 / 1.68e-09 (x1) | 4.88e-10 / 9.66e-10 / 1.68e-09 (x1) | - |
| f64 | I | seed 23 | 1e-8 | 6.18e-05 / 8.71e-05 / 0.000139 | 6.19e-05 / 8.82e-05 / 0.000173 (x1.2) | 7.39e-05 / 0.000107 / 0.00017 (x1.2) | 7.77e-05 / 0.00011 / 0.000176 (x1.3) | 7.77e-05 / 0.00011 / 0.000176 (x1.3) | - |
| f64 | II | seed 23 | 1e-8 | 4.88e-06 / 9.66e-06 / 1.68e-05 | 4.86e-06 / 9.4e-06 / 1.71e-05 (x1) | 4.88e-06 / 9.66e-06 / 1.68e-05 (x1) | 4.88e-06 / 9.66e-06 / 1.68e-05 (x1) | 4.88e-06 / 9.66e-06 / 1.68e-05 (x1) | - |
| f64 | I | seed 23 | 1e-12 | 0.407 / 0.683 / 2.73 | 0.397 / 0.69 / 7.27 (x2.7) | 0.259 / 0.531 / 1.08 (x0.4) | 0.252 / 0.535 / 1.05 (x0.39) | 0.252 / 0.533 / 1.05 (x0.39) | - |
| f64 | II | seed 23 | 1e-12 | 0.05 / 0.101 / 0.165 | 0.0503 / 0.102 / 0.171 (x1) | 0.0494 / 0.104 / 0.165 (x1) | 0.0492 / 0.103 / 0.182 (x1.1) | 0.0491 / 0.103 / 0.182 (x1.1) | - |
| f64 | I | seed 23 | 1e-17 | 2.38 / 4.8 / 14.8 | 2.3 / 4.75 / 14.8 (x1) | 2.29 / 5.08 / 723 (x49) | 2.18 / 5.06 / 752 (x51) | 2.18 / 5.05 / 752 (x51) | - |
| f64 | II | seed 23 | 1e-17 | 2.26 / 5.24 / 8.45 | 2.5 / 5.19 / 8.68 (x1) | 2.25 / 4.8 / 8.15 (x0.96) | 2.3 / 4.99 / 8.21 (x0.97) | 2.31 / 4.99 / 8.21 (x0.97) | - |
| f64 | I | seed 69 | 1e-4 | 2.88 / 2.88 / 2.88 | 2.88 / 2.88 / 2.88 (x1) | 2.88 / 2.88 / 2.88 (x1) | 2.88 / 2.88 / 2.88 (x1) | 2.88 / 2.88 / 2.88 (x1) | - |
| f64 | II | seed 69 | 1e-4 | 2.93 / 2.93 / 2.93 | 2.93 / 2.93 / 2.93 (x1) | 2.93 / 2.93 / 2.93 (x1) | 2.93 / 2.93 / 2.93 (x1) | 2.93 / 2.93 / 2.93 (x1) | - |
| f64 | I | seed 69 | 1e-8 | 5.25e-05 / 9.05e-05 / 0.000148 | 5.11e-05 / 8.77e-05 / 0.000158 (x1.1) | 4.8e-05 / 8.95e-05 / 0.000156 (x1.1) | 4.8e-05 / 8.85e-05 / 0.000156 (x1.1) | 4.8e-05 / 8.85e-05 / 0.000156 (x1.1) | - |
| f64 | II | seed 69 | 1e-8 | 1.8e-05 / 3.48e-05 / 6.61e-05 | 1.77e-05 / 3.39e-05 / 6.09e-05 (x0.92) | 1.8e-05 / 3.48e-05 / 6.61e-05 (x1) | 1.8e-05 / 3.48e-05 / 6.61e-05 (x1) | 1.8e-05 / 3.48e-05 / 6.61e-05 (x1) | - |
| f64 | I | seed 69 | 1e-12 | 0.523 / 0.92 / 1.48 | 0.511 / 0.88 / 1.93 (x1.3) | 0.476 / 0.894 / 1.62 (x1.1) | 0.477 / 0.896 / 2.06 (x1.4) | 0.477 / 0.896 / 2.06 (x1.4) | - |
| f64 | II | seed 69 | 1e-12 | 0.18 / 0.348 / 0.661 | 0.177 / 0.339 / 0.609 (x0.92) | 0.18 / 0.348 / 0.661 (x1) | 0.18 / 0.348 / 0.661 (x1) | 0.18 / 0.348 / 0.661 (x1) | - |
| f64 | I | seed 69 | 1e-17 | 6.72 / 26.9 / 206 | 6.53 / 30.6 / 235 (x1.1) | 46.3 / 128 / 245 (x1.2) | 44.4 / 123 / 280 (x1.4) | 44.4 / 123 / 280 (x1.4) | - |
| f64 | II | seed 69 | 1e-17 | 7.72 / 14.3 / 31.6 | 7.77 / 14.3 / 29.5 (x0.93) | 7.82 / 14.5 / 28.4 (x0.9) | 7.84 / 14.4 / 28.4 (x0.9) | 7.85 / 14.4 / 28.4 (x0.9) | - |
| f64 | I | Dirichlet kernel | 1e-4 | 0.012 / 0.0123 / 0.449 | 0.0119 / 0.0123 / 0.445 (x0.99) | 0.012 / 0.0123 / 8.14 (x18) | 0.012 / 0.0123 / 0.684 (x1.5) | 0.012 / 0.0123 / 0.684 (x1.5) | - |
| f64 | II | Dirichlet kernel | 1e-4 | 0.0636 / 0.0828 / 14.6 | 0.0634 / 0.0793 / 14.6 (x1) | 0.0633 / 0.0786 / 14.3 (x0.98) | 0.0634 / 0.0791 / 73.2 (x5) | 0.0635 / 0.0791 / 73.2 (x5) | - |
| f64 | I | Dirichlet kernel | 1e-8 | 0.0403 / 0.0542 / 1.5 | 0.0414 / 0.0543 / 8.59 (x5.7) | 0.0506 / 0.234 / 1.75 (x1.2) | 0.0438 / 0.233 / 1.75 (x1.2) | 0.0438 / 0.232 / 1.75 (x1.2) | - |
| f64 | II | Dirichlet kernel | 1e-8 | 0.635 / 2.93 / 33.1 | 0.677 / 3.17 / 18.7 (x0.56) | 1.43 / 3.71 / 14.6 (x0.44) | 1.57 / 3.78 / 14.8 (x0.45) | 1.58 / 3.76 / 14.8 (x0.45) | - |
| f64 | I | Dirichlet kernel | 1e-12 | 8.68 / 19.9 / 456 | 8.27 / 18.5 / 388 (x0.85) | 9.9 / 32.1 / 506 (x1.1) | 10 / 39.2 / 932 (x2) | 9.69 / 35.7 / 932 (x2) | - |
| f64 | II | Dirichlet kernel | 1e-12 | 377 / 990 / 5.78e+03 | 377 / 1.02e+03 / 6.26e+03 (x1.1) | 341 / 763 / 3.42e+05 (x59) | 368 / 926 / 2.28e+05 (x39) | 368 / 847 / 2.33e+05 (x40) | - |
| f64 | I | Dirichlet kernel | 1e-17 | 8.42 / 17.3 / 2.26e+03 | 7.96 / 17.8 / 3.45e+03 (x1.5) | 8.36 / 17.6 / 2.22e+03 (x0.98) | 7.2 / 17.8 / 8.85e+03 (x3.9) | 8.2 / 18.7 / 1.79e+04 (x7.9) | - |
| f64 | II | Dirichlet kernel | 1e-17 | 5.64e+06 / 1.29e+07 / 6.06e+07 | 5.68e+06 / 1.33e+07 / 5.44e+07 (x0.9) | 5.93e+06 / 1.3e+07 / 4.28e+07 (x0.71) | 6.18e+06 / 1.44e+07 / 5.94e+07 (x0.98) | 6.52e+06 / 1.5e+07 / 4.76e+07 (x0.79) | - |

## All cases on x86-64: Every step

Largest excess of `||L w||` over the smallest singular value, in `u ||L||`, where that value is at most `0.01 ||L||`:

| type | method | functions | noise | close roots | peaks | amplitudes | random sums |
|---|---|---|---|---|---|---|---|
| f32 | svd | 1.33 | 0.21 | 0.96 | 1.20 | 1.31 | 3.23 |
| f32 | fresh | 1.02 | 0.34 | 1.23 | 1.15 | 1.60 | 3.61 |
| f32 | updated | 1.04 | 0.24 | 1.60 | 0.69 | 1.48 | 4.26 |
| f64 | svd | 1.47 | 0.04 | 0.81 | 0.98 | 2.39 | 1.67 |
| f64 | fresh | 1.93 | 0.05 | 0.26 | 0.09 | 1.84 | 2.28 |
| f64 | updated | 1.21 | 0.04 | 0.37 | 0.06 | 2.71 | 2.25 |
| c32 | svd | 0.51 | 0.03 | 2.17 | 0.86 | 0.77 | 2.50 |
| c32 | fresh | 0.31 | 0.03 | 0.89 | 1.09 | 1.16 | 2.33 |
| c32 | updated | 0.23 | 0.01 | 0.69 | 1.46 | 0.40 | 2.24 |
| c64 | svd | 0.76 | 0.03 | 0.64 | 0.04 | 2.08 | 1.77 |
| c64 | fresh | 0.62 | 0.03 | 1.03 | 0.04 | 0.71 | 1.42 |
| c64 | updated | 34.11 | 0.03 | 0.64 | 0.04 | 0.63 | 2.26 |

The same where that singular value is above `0.01 ||L||`; the reference itself is uncertain by about 3 there:

| type | method | functions | noise | close roots | peaks | amplitudes | random sums |
|---|---|---|---|---|---|---|---|
| f32 | svd | 0.05 | 0.32 | 0.07 | 0.06 | 1.1e-07 | 0.23 |
| f32 | fresh | 0.05 | 0.17 | 0.01 | 0.16 | 2.2e-06 | 0.23 |
| f32 | updated | 0.05 | 0.22 | 0.07 | 0.02 | 1.8e-06 | 0.23 |
| f64 | svd | 1.40 | 2.19 | 0.99 | 1.71 | 2.93 | 2.95 |
| f64 | fresh | 1.76 | 2.92 | 1.81 | 1.71 | 2.93 | 2.43 |
| f64 | updated | 1.44 | 2.92 | 1.81 | 1.71 | 2.93 | 2.37 |
| c32 | svd | 1.1e-05 | 4.0e-07 | 4.6e-08 | 2.7e-04 | 1.4e-09 | 4.8e-05 |
| c32 | fresh | 1.4e-05 | 4.6e-07 | 5.5e-07 | 2.5e-05 | 1.4e-09 | 2.5e-05 |
| c32 | updated | 1.1e-05 | 1.1e-07 | 5.2e-08 | 1.7e-04 | 1.4e-09 | 2.0e-05 |
| c64 | svd | 0.80 | 0.67 | 0.92 | 0.58 | 0.0e+00 | 1.30 |
| c64 | fresh | 0.93 | 0.67 | 0.92 | 0.58 | 0.0e+00 | 1.30 |
| c64 | updated | 0.84 | 0.67 | 0.92 | 0.58 | 0.0e+00 | 1.59 |

Largest error of a singular value, in `u ||L||` (0 for the SVD in double precision by construction: it is the reference):

| type | method | functions | noise | close roots | peaks | amplitudes | random sums |
|---|---|---|---|---|---|---|---|
| f32 | svd | 10.19 | 17.09 | 5.79 | 7.92 | 4.67 | 23.10 |
| f32 | fresh | 4.98 | 2.11 | 1.66 | 1.62 | 1.41 | 10.93 |
| f32 | updated | 249.60 | 7.09 | 2.25 | 2.69 | 1.66 | 271.00 |
| f64 | svd | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 |
| f64 | fresh | 7.80 | 9.91 | 4.35 | 7.82 | 3.77 | 13.39 |
| f64 | updated | 234.80 | 10.44 | 7.25 | 8.69 | 4.71 | 56.22 |
| c32 | svd | 8.62 | 8.78 | 2.86 | 3.54 | 1.74 | 11.48 |
| c32 | fresh | 1.89 | 3.35 | 1.19 | 1.66 | 1.50 | 2.20 |
| c32 | updated | 463.70 | 5.84 | 2.08 | 0.98 | 1.19 | 90.32 |
| c64 | svd | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 |
| c64 | fresh | 7.15 | 11.96 | 3.63 | 4.54 | 2.83 | 10.16 |
| c64 | updated | 2.9e+05 | 10.97 | 4.91 | 4.54 | 2.83 | 28.96 |

Largest loss of orthogonality `||P^H P - I|| / u`, `P = Q S^-1`:

| type | method | functions | noise | close roots | peaks | amplitudes | random sums |
|---|---|---|---|---|---|---|---|
| f32 | updated | 2.5e+07 | 127.00 | 87.96 | 139.00 | 4.87 | 1.3e+04 |
| f64 | updated | 5.9e+15 | 100.10 | 177.00 | 49.86 | 12.04 | 1.3e+04 |
| c32 | updated | 3.1e+07 | 15.69 | 29.42 | 3.31 | 3.59 | 4.1e+04 |
| c64 | updated | 4.9e+15 | 34.70 | 93.55 | 24.01 | 17.02 | 6.1e+03 |

Largest entry of `Q^H Q - K`, in `u`:

| type | method | functions | noise | close roots | peaks | amplitudes | random sums |
|---|---|---|---|---|---|---|---|
| f32 | updated | 8.3e+06 | 5.63 | 2.59 | 8.06 | 3.10 | 45.46 |
| f64 | updated | 3.8e+15 | 10.00 | 7.50 | 9.00 | 10.00 | 20.67 |
| c32 | updated | 7.7e+06 | 4.25 | 6.21 | 2.06 | 2.48 | 69.08 |
| c64 | updated | 2.7e+15 | 19.00 | 8.00 | 16.00 | 11.50 | 32.18 |

Steps, rebuilds and failed fits:

| type | method | steps | rebuilds | failed |
|---|---|---|---|---|
| f32 | svd | 3028 | 0 | 0 |
| f32 | fresh | 3000 | 0 | 0 |
| f32 | updated | 3020 | 66 | 0 |
| f64 | svd | 3457 | 0 | 0 |
| f64 | fresh | 3465 | 0 | 0 |
| f64 | updated | 3456 | 96 | 0 |
| c32 | svd | 3540 | 0 | 0 |
| c32 | fresh | 3543 | 0 | 0 |
| c32 | updated | 3542 | 14 | 0 |
| c64 | svd | 4550 | 0 | 0 |
| c64 | fresh | 4548 | 0 | 0 |
| c64 | updated | 4544 | 41 | 0 |

Cases with a loss of orthogonality above `1e3 u`:

| type | case | steps | rebuilds | median / u | largest / u |
|---|---|---|---|---|---|
| f32 | J0(100 pi x) | 53 | 0 | 5.830e0 | 1.670e3 |
| f32 | Dirichlet kernel | 88 | 6 | 1.524e1 | 2.456e7 |
| f64 | J0(100 pi x) | 96 | 0 | 1.146e1 | 2.418e10 |
| f64 | sinc | 70 | 9 | 1.238e1 | 5.283e11 |
| f64 | Dirichlet kernel | 153 | 10 | 1.202e1 | 5.854e15 |
| c32 | Dirichlet kernel | 156 | 1 | 5.427e0 | 3.110e7 |
| c64 | J0(100 pi x) | 179 | 0 | 1.729e1 | 2.033e10 |
| c64 | sinc | 126 | 6 | 1.228e1 | 3.571e14 |
| c64 | sinc, zero imaginary part | 130 | 5 | 2.610e1 | 7.656e11 |
| c64 | complex Gaussian | 116 | 1 | 1.053e1 | 2.526e13 |
| c64 | Dirichlet kernel | 286 | 14 | 1.383e1 | 4.866e15 |
| f32 | 11 of 200 random sums |  |  |  | 1.347e+04 |
| f64 | 11 of 200 random sums |  |  |  | 1.332e+04 |
| c32 | 7 of 200 random sums |  |  |  | 4.112e+04 |
| c64 | 14 of 200 random sums |  |  |  | 6.114e+03 |

## All cases on x86-64: Whole fits

Failed fits: 0

Cells (a case, a variant and an `eps`) whose largest residual / `eps` is more than 5 times that of `svd`; in brackets those where it is above 1 as well. `svd-again` is the baseline with other moves, so its count is that of chance.

| type | method | named cases | random sums |
|---|---|---|---|
| f32 | svd-again | 1 (1) of 184 | 2 (2) of 1600 |
| f32 | fresh | 3 (3) of 184 | 0 (0) of 1600 |
| f32 | updated | 2 (2) of 184 | 0 (0) of 1600 |
| f32 | updated+cache | 3 (3) of 184 | 0 (0) of 1600 |
| f32 | svd/select64 | 2 (2) of 184 | 5 (5) of 1600 |
| f32 | fresh/select64 | 2 (2) of 184 | 5 (5) of 1600 |
| f32 | updated/select64 | 2 (2) of 184 | 5 (5) of 1600 |
| f32 | svd/roots64 | 0 (0) of 184 | 0 (0) of 1600 |
| f32 | fresh/roots64 | 0 (0) of 184 | 0 (0) of 1600 |
| f32 | updated/roots64 | 0 (0) of 184 | 0 (0) of 1600 |
| f64 | svd-again | 0 (0) of 184 | 1 (1) of 1600 |
| f64 | fresh | 1 (1) of 184 | 0 (0) of 1600 |
| f64 | updated | 2 (2) of 184 | 1 (1) of 1600 |
| f64 | updated+cache | 0 (0) of 184 | 2 (2) of 1600 |
| c32 | svd-again | 0 (0) of 192 | 0 (0) of 1600 |
| c32 | fresh | 0 (0) of 192 | 0 (0) of 1600 |
| c32 | updated | 0 (0) of 192 | 0 (0) of 1600 |
| c32 | updated+cache | 0 (0) of 192 | 0 (0) of 1600 |
| c32 | svd/select64 | 0 (0) of 192 | 0 (0) of 1600 |
| c32 | fresh/select64 | 0 (0) of 192 | 0 (0) of 1600 |
| c32 | updated/select64 | 0 (0) of 192 | 0 (0) of 1600 |
| c32 | svd/roots64 | 0 (0) of 192 | 0 (0) of 1600 |
| c32 | fresh/roots64 | 0 (0) of 192 | 0 (0) of 1600 |
| c32 | updated/roots64 | 0 (0) of 192 | 0 (0) of 1600 |
| c64 | svd-again | 1 (1) of 192 | 0 (0) of 1600 |
| c64 | fresh | 1 (1) of 192 | 0 (0) of 1600 |
| c64 | updated | 1 (1) of 192 | 0 (0) of 1600 |
| c64 | updated+cache | 1 (1) of 192 | 0 (0) of 1600 |

Largest residual / `eps` over all cells but the random sums, by `eps`; the median of the medians in brackets:

`f32`, variant I, without noise:

| method | 1e-2 | 1e-3 | 1e-4 | 1e-9 |
|---|---|---|---|---|
| svd | 68.07 (0.21) | 589.20 (0.37) | 5.6e+03 (0.90) | 3.5e+04 (5.03) |
| svd-again | 68.51 (0.21) | 585.40 (0.37) | 4.7e+03 (0.96) | 3.5e+04 (4.62) |
| fresh | 73.43 (0.21) | 556.90 (0.37) | 4.9e+03 (0.90) | 3.8e+04 (4.30) |
| updated | 69.57 (0.22) | 553.10 (0.38) | 4.7e+03 (0.92) | 3.7e+04 (4.46) |
| updated+cache | 68.98 (0.22) | 537.00 (0.38) | 4.7e+03 (0.92) | 4.0e+04 (4.59) |
| svd/select64 | 60.28 (0.10) | 589.30 (0.34) | 5.6e+03 (0.83) | 3.8e+04 (4.66) |
| fresh/select64 | 60.28 (0.10) | 589.30 (0.34) | 5.6e+03 (0.83) | 3.8e+04 (4.66) |
| updated/select64 | 60.28 (0.10) | 589.30 (0.34) | 5.6e+03 (0.83) | 3.8e+04 (4.66) |
| svd/roots64 | 60.27 (0.10) | 577.70 (0.33) | 5.6e+03 (0.37) | 3.8e+04 (0.58) |
| fresh/roots64 | 60.27 (0.10) | 577.70 (0.33) | 5.6e+03 (0.37) | 3.8e+04 (0.58) |
| updated/roots64 | 60.27 (0.10) | 577.70 (0.33) | 5.6e+03 (0.37) | 3.8e+04 (0.58) |

`f32`, variant II, without noise:

| method | 1e-2 | 1e-3 | 1e-4 | 1e-9 |
|---|---|---|---|---|
| svd | 69.08 (0.11) | 486.20 (0.15) | 4.2e+03 (0.65) | 3.5e+04 (6.26) |
| svd-again | 70.10 (0.11) | 538.00 (0.15) | 4.1e+03 (0.75) | 3.5e+04 (6.40) |
| fresh | 49.72 (0.11) | 554.10 (0.25) | 4.2e+03 (0.75) | 3.6e+04 (6.26) |
| updated | 54.11 (0.11) | 569.40 (0.25) | 4.1e+03 (0.75) | 3.6e+04 (6.26) |
| updated+cache | 51.58 (0.11) | 492.40 (0.25) | 4.0e+03 (0.65) | 3.5e+04 (5.44) |
| svd/select64 | 49.44 (0.11) | 531.20 (0.15) | 4.1e+03 (0.75) | 3.5e+04 (6.26) |
| fresh/select64 | 49.44 (0.11) | 531.20 (0.15) | 4.1e+03 (0.75) | 3.5e+04 (6.26) |
| updated/select64 | 49.44 (0.11) | 531.20 (0.15) | 4.1e+03 (0.75) | 3.5e+04 (6.26) |
| svd/roots64 | 46.91 (0.11) | 469.10 (0.08) | 4.7e+03 (0.08) | 3.0e+04 (0.57) |
| fresh/roots64 | 46.91 (0.11) | 469.10 (0.08) | 4.7e+03 (0.08) | 3.0e+04 (0.57) |
| updated/roots64 | 46.91 (0.11) | 469.10 (0.08) | 4.7e+03 (0.08) | 3.0e+04 (0.57) |

`f64`, variant I, without noise:

| method | 1e-4 | 1e-8 | 1e-12 | 1e-17 |
|---|---|---|---|---|
| svd | 7.21 (0.10) | 11.58 (0.09) | 455.70 (0.58) | 203.30 (7.83) |
| svd-again | 7.21 (0.10) | 11.58 (0.09) | 387.60 (0.58) | 236.20 (7.49) |
| fresh | 7.21 (0.10) | 11.58 (0.09) | 506.40 (0.58) | 1.6e+03 (7.89) |
| updated | 7.21 (0.10) | 11.58 (0.09) | 70.61 (0.58) | 2.1e+03 (7.98) |
| updated+cache | 7.21 (0.10) | 11.58 (0.09) | 120.10 (0.58) | 232.60 (7.98) |

`f64`, variant II, without noise:

| method | 1e-4 | 1e-8 | 1e-12 | 1e-17 |
|---|---|---|---|---|
| svd | 9.71 (0.05) | 9.31 (0.06) | 2.1e+03 (0.32) | 1.5e+09 (13.08) |
| svd-again | 8.52 (0.05) | 7.68 (0.06) | 2.7e+03 (0.29) | 1.4e+09 (12.98) |
| fresh | 8.52 (0.05) | 13.40 (0.06) | 1.3e+03 (0.32) | 1.5e+09 (13.08) |
| updated | 8.52 (0.05) | 13.40 (0.06) | 2.2e+05 (0.32) | 1.4e+09 (13.08) |
| updated+cache | 8.52 (0.05) | 13.40 (0.06) | 3.0e+03 (0.32) | 1.4e+09 (13.08) |

`c32`, variant I, without noise:

| method | 1e-2 | 1e-3 | 1e-4 | 1e-9 |
|---|---|---|---|---|
| svd | 55.71 (0.56) | 535.50 (0.74) | 4.1e+03 (1.00) | 3.5e+04 (5.59) |
| svd-again | 58.24 (0.56) | 539.00 (0.74) | 4.9e+03 (0.98) | 3.4e+04 (5.03) |
| fresh | 57.13 (0.56) | 538.40 (0.74) | 4.6e+03 (0.94) | 3.4e+04 (5.79) |
| updated | 56.69 (0.56) | 528.40 (0.74) | 4.6e+03 (1.01) | 3.4e+04 (4.98) |
| updated+cache | 56.65 (0.56) | 529.30 (0.74) | 4.5e+03 (1.01) | 3.4e+04 (4.98) |
| svd/select64 | 56.23 (0.56) | 498.30 (0.74) | 4.4e+03 (1.02) | 2.9e+04 (5.08) |
| fresh/select64 | 56.23 (0.56) | 498.30 (0.74) | 4.4e+03 (1.02) | 2.9e+04 (5.08) |
| updated/select64 | 56.23 (0.56) | 498.30 (0.74) | 4.4e+03 (1.02) | 2.9e+04 (5.08) |
| svd/roots64 | 56.22 (0.56) | 498.30 (0.74) | 4.4e+03 (0.11) | 2.9e+04 (0.70) |
| fresh/roots64 | 56.22 (0.56) | 498.30 (0.74) | 4.4e+03 (0.11) | 2.9e+04 (0.70) |
| updated/roots64 | 56.22 (0.56) | 498.30 (0.74) | 4.4e+03 (0.11) | 2.9e+04 (0.70) |

`c32`, variant II, without noise:

| method | 1e-2 | 1e-3 | 1e-4 | 1e-9 |
|---|---|---|---|---|
| svd | 45.92 (0.46) | 313.20 (0.46) | 3.3e+03 (1.18) | 3.1e+04 (3.53) |
| svd-again | 46.19 (0.46) | 338.40 (0.46) | 3.2e+03 (1.27) | 2.6e+04 (3.56) |
| fresh | 46.25 (0.46) | 321.90 (0.46) | 3.2e+03 (1.18) | 2.7e+04 (3.54) |
| updated | 45.99 (0.46) | 316.80 (0.46) | 3.1e+03 (1.17) | 3.0e+04 (3.64) |
| updated+cache | 45.99 (0.46) | 301.70 (0.46) | 3.2e+03 (1.17) | 3.2e+04 (3.54) |
| svd/select64 | 33.68 (0.46) | 306.20 (0.46) | 3.1e+03 (1.19) | 2.6e+04 (3.56) |
| fresh/select64 | 33.68 (0.46) | 306.20 (0.46) | 3.1e+03 (1.19) | 2.6e+04 (3.58) |
| updated/select64 | 33.68 (0.46) | 306.20 (0.46) | 3.1e+03 (1.19) | 2.6e+04 (3.59) |
| svd/roots64 | 35.34 (0.46) | 338.10 (0.46) | 3.7e+03 (0.11) | 3.1e+04 (0.70) |
| fresh/roots64 | 35.34 (0.46) | 338.10 (0.46) | 3.7e+03 (0.11) | 3.1e+04 (0.70) |
| updated/roots64 | 35.34 (0.46) | 338.10 (0.46) | 3.7e+03 (0.11) | 3.1e+04 (0.70) |

`c64`, variant I, without noise:

| method | 1e-4 | 1e-8 | 1e-12 | 1e-17 |
|---|---|---|---|---|
| svd | 44.07 (0.06) | 8.61 (0.10) | 8.03 (0.89) | 383.30 (7.11) |
| svd-again | 43.62 (0.06) | 8.61 (0.10) | 9.16 (0.90) | 718.90 (7.66) |
| fresh | 43.20 (0.06) | 8.61 (0.10) | 8.52 (0.89) | 179.80 (6.80) |
| updated | 42.98 (0.06) | 8.61 (0.10) | 5.60 (0.90) | 294.20 (8.21) |
| updated+cache | 42.98 (0.06) | 8.61 (0.10) | 6.70 (0.90) | 301.80 (8.21) |

`c64`, variant II, without noise:

| method | 1e-4 | 1e-8 | 1e-12 | 1e-17 |
|---|---|---|---|---|
| svd | 16.58 (0.06) | 8.18 (0.10) | 1.7e+04 (1.02) | 4.3e+06 (15.36) |
| svd-again | 16.58 (0.06) | 8.18 (0.10) | 8.7e+03 (1.03) | 3.5e+06 (16.04) |
| fresh | 16.58 (0.07) | 8.18 (0.10) | 4.4e+03 (1.02) | 3.6e+06 (17.68) |
| updated | 16.58 (0.06) | 8.18 (0.10) | 7.1e+03 (1.02) | 1.6e+07 (15.59) |
| updated+cache | 16.58 (0.06) | 8.18 (0.10) | 8.1e+03 (1.02) | 1.8e+07 (15.59) |

Difference of the median number of terms from `svd`, over all cells: smallest, mean, largest

| type | method | smallest | mean | largest |
|---|---|---|---|---|
| f32 | svd-again | -1 | +0.003 | 1 |
| f32 | fresh | -3 | -0.007 | 2 |
| f32 | updated | -4 | -0.009 | 2 |
| f32 | updated+cache | -3 | -0.007 | 2 |
| f32 | svd/select64 | -4 | -0.038 | 3 |
| f32 | fresh/select64 | -4 | -0.038 | 3 |
| f32 | updated/select64 | -4 | -0.038 | 3 |
| f32 | svd/roots64 | -4 | +0.289 | 18 |
| f32 | fresh/roots64 | -4 | +0.289 | 18 |
| f32 | updated/roots64 | -4 | +0.289 | 18 |
| f64 | svd-again | -1 | +0.004 | 3 |
| f64 | fresh | -2 | +0.006 | 8 |
| f64 | updated | -2 | +0.005 | 8 |
| f64 | updated+cache | -2 | +0.004 | 8 |
| c32 | svd-again | -1 | -0.002 | 0 |
| c32 | fresh | -1 | -0.001 | 1 |
| c32 | updated | -1 | +0.000 | 1 |
| c32 | updated+cache | -1 | -0.002 | 1 |
| c32 | svd/select64 | -1 | +0.003 | 2 |
| c32 | fresh/select64 | -1 | +0.003 | 2 |
| c32 | updated/select64 | -1 | +0.003 | 2 |
| c32 | svd/roots64 | -1 | +0.011 | 5 |
| c32 | fresh/roots64 | -1 | +0.011 | 5 |
| c32 | updated/roots64 | -1 | +0.011 | 5 |
| c64 | svd-again | 0 | +0.001 | 1 |
| c64 | fresh | -1 | +0.001 | 1 |
| c64 | updated | -1 | +0.000 | 2 |
| c64 | updated+cache | -1 | +0.000 | 2 |

Every named cell beyond the factor 5, and the ten worst random sums of a type and method:

| type | method | variant | case | eps | svd | method | factor | medians |
|---|---|---|---|---|---|---|---|---|
| f32 | svd-again | II | seed 104 | 1e-9 | 1.28 | 70.48 | 55.15 | 0.68 / 0.65 |
| f32 | svd-again | I | seed 91 | 1e-9 | 0.97 | 5.08 | 5.25 | 0.46 / 0.59 |
| f32 | svd-again | II | complex Gaussian | 1e-9 | 370.00 | 1.9e+03 | 5.07 | 18.26 / 18.47 |
| f32 | fresh | I | sinc | 1e-4 | 1.72 | 11.47 | 6.67 | 0.29 / 0.44 |
| f32 | fresh | I | sinc | 1e-3 | 1.02 | 5.50 | 5.38 | 0.44 / 0.63 |
| f32 | fresh | I | sinc | 1e-9 | 4.01 | 21.21 | 5.28 | 0.36 / 2.31 |
| f32 | updated | I | sinc | 1e-4 | 1.72 | 11.74 | 6.83 | 0.29 / 0.37 |
| f32 | updated | I | sinc | 1e-9 | 4.01 | 23.32 | 5.81 | 0.36 / 2.81 |
| f32 | updated+cache | I | sinc | 1e-4 | 1.72 | 38.48 | 22.37 | 0.29 / 0.40 |
| f32 | updated+cache | I | sinc | 1e-9 | 4.01 | 50.71 | 12.63 | 0.36 / 1.79 |
| f32 | updated+cache | I | sinc | 1e-3 | 1.02 | 5.63 | 5.51 | 0.44 / 0.57 |
| f32 | svd/select64 | I | sinc | 1e-9 | 4.01 | 300.10 | 74.74 | 0.36 / 3.20 |
| f32 | svd/select64 | I | sinc | 1e-4 | 1.72 | 38.92 | 22.63 | 0.29 / 0.39 |
| f32 | svd/select64 | I | seed 21 | 1e-4 | 0.83 | 14.18 | 17.00 | 0.38 / 6.68 |
| f32 | svd/select64 | I | seed 21 | 1e-9 | 7.00 | 118.90 | 17.00 | 3.19 / 10.01 |
| f32 | svd/select64 | I | seed 91 | 1e-9 | 0.97 | 7.36 | 7.60 | 0.46 / 3.08 |
| f32 | svd/select64 | I | seed 3 | 1e-9 | 5.04 | 27.80 | 5.52 | 3.28 / 6.63 |
| f32 | svd/select64 | I | seed 152 | 1e-9 | 6.67 | 34.71 | 5.21 | 3.78 / 18.28 |
| f32 | fresh/select64 | I | sinc | 1e-9 | 4.01 | 300.10 | 74.74 | 0.36 / 3.20 |
| f32 | fresh/select64 | I | sinc | 1e-4 | 1.72 | 38.92 | 22.63 | 0.29 / 0.39 |
| f32 | fresh/select64 | I | seed 21 | 1e-4 | 0.83 | 14.18 | 17.00 | 0.38 / 6.68 |
| f32 | fresh/select64 | I | seed 21 | 1e-9 | 7.00 | 118.90 | 17.00 | 3.19 / 8.86 |
| f32 | fresh/select64 | I | seed 91 | 1e-9 | 0.97 | 7.36 | 7.60 | 0.46 / 3.08 |
| f32 | fresh/select64 | I | seed 3 | 1e-9 | 5.04 | 27.80 | 5.52 | 3.28 / 6.47 |
| f32 | fresh/select64 | I | seed 152 | 1e-9 | 6.67 | 34.71 | 5.21 | 3.78 / 18.28 |
| f32 | updated/select64 | I | sinc | 1e-9 | 4.01 | 300.10 | 74.74 | 0.36 / 3.20 |
| f32 | updated/select64 | I | sinc | 1e-4 | 1.72 | 38.92 | 22.63 | 0.29 / 0.39 |
| f32 | updated/select64 | I | seed 21 | 1e-4 | 0.83 | 14.18 | 17.00 | 0.38 / 6.68 |
| f32 | updated/select64 | I | seed 21 | 1e-9 | 7.00 | 118.90 | 17.00 | 3.19 / 9.03 |
| f32 | updated/select64 | I | seed 91 | 1e-9 | 0.97 | 7.36 | 7.60 | 0.46 / 3.08 |
| f32 | updated/select64 | I | seed 3 | 1e-9 | 5.04 | 27.80 | 5.52 | 3.28 / 6.47 |
| f32 | updated/select64 | I | seed 152 | 1e-9 | 6.67 | 34.71 | 5.21 | 3.78 / 18.28 |
| f64 | svd-again | II | seed 104 | 1e-17 | 1.21 | 18.15 | 15.02 | 0.92 / 0.95 |
| f64 | fresh | I | Dirichlet kernel | 1e-17 | 40.67 | 1.6e+03 | 38.33 | 7.79 / 7.47 |
| f64 | updated | II | Dirichlet kernel | 1e-12 | 2.1e+03 | 2.2e+05 | 107.72 | 391.30 / 414.50 |
| f64 | updated | I | Dirichlet kernel | 1e-17 | 40.67 | 2.1e+03 | 50.63 | 7.79 / 5.01 |
| f64 | updated | I | seed 69 | 1e-17 | 48.51 | 249.40 | 5.14 | 6.73 / 35.83 |
| f64 | updated+cache | II | seed 104 | 1e-17 | 1.21 | 66.39 | 54.96 | 0.92 / 0.97 |
| f64 | updated+cache | I | seed 69 | 1e-17 | 48.51 | 249.40 | 5.14 | 6.73 / 35.83 |
| c64 | svd-again | II | complex Gaussian | 1e-17 | 2.7e+04 | 2.8e+05 | 10.46 | 1.3e+04 / 1.2e+04 |
| c64 | fresh | II | complex Gaussian | 1e-17 | 2.7e+04 | 1.1e+06 | 40.61 | 1.3e+04 / 7.2e+05 |
| c64 | updated | II | complex Gaussian | 1e-17 | 2.7e+04 | 1.0e+06 | 38.46 | 1.3e+04 / 1.5e+04 |
| c64 | updated+cache | II | complex Gaussian | 1e-17 | 2.7e+04 | 3.9e+05 | 14.27 | 1.3e+04 / 1.5e+04 |
