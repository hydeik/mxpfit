# Accuracy of the QR-based selections (issue #169)

Measurement on top of the prototype 6b386b8, not to be merged. This file has the results on arm64 (Apple M4 Pro). Those on x86-64 come from the workflow `measure-x86-64.yml`, which runs on a push of this branch.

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

1. **The excess of `||L w||`** is at most 3.8 `u ||L||` for `svd` and 3.4 for `fresh`. For `updated` it is at most 3.0 but for one case, the modulated Dirichlet kernel in `c64`, where it reaches 96. **Proposed constant: `c = 10`**, which leaves a factor of 2.6 above the baseline and tells the failure apart.
2. **The updated QR does fail, and the check of the pivots does not see it.** In that case the loss of orthogonality reaches the order of one after about 50 support points, at the smallest `eps`. From then on singular values of `R` are off by up to `1.9e9 u ||L||`, in 4 of 5 trials; the excess is above 20 in 2 of them. No rebuild follows.
3. **Orthogonality is lost long before that**, without harm to the excess: above `1e3 u` for sinc, Bessel, the complex Gaussian and the Dirichlet kernel, and for 8 to 14 of 200 random sums, depending on the type.
4. **In `f32`, both QR-based selections make ESPIRA-I worse for some samples, although their excess is no larger.** With 1000 trials for sinc at `eps = 1e-4`, the 90th percentile of the residual / `eps` is 4.6 for `fresh` and 4.3 for `updated` against 0.55, and the largest 18 and 19 against 2.6. So criterion (1) does not imply criterion (2), and the fallback of the map does not meet (2) in `f32` either. The cause was not examined.
5. **With the selection and the roots in `f64`**, no cell of the single precision types is beyond the factor 5, and the results of the three factorizations agree. With the selection alone in `f64` some are, also with the full decomposition.
6. **In double precision, cells beyond the factor 5 occur at `eps` of `1e-12` and below with 100 trials.** With 1000 trials one stands out for ESPIRA-I at the smallest `eps`: a random sum (seed 23) with a largest ratio of 2660 for `fresh` and 336 for `updated` against 15 (42 for `svd-again`), while the medians and the 90th percentiles agree.
7. **The factor 5 on the largest value does not separate the methods where the values scatter widely.** For the Dirichlet kernel with 1000 trials, `svd-again` is itself 8.3 and 8.4 times beyond `svd` in two cells. A comparison of a high percentile next to the median would be more robust.

No fit failed. The mean number of terms differs from that of `svd` by at most 0.02 but for the selections in `f64` (`f32`: -0.04, with the roots +0.29).

## The cells beyond the factor 5, with 1000 trials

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

## All cases: Every step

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

## All cases: Whole fits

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

