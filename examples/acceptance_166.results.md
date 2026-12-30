# Acceptance of the reduced pencil of `FastII` (issue #166)

The conditions are those under "Acceptance" of issue #166. Measurement only, not to be merged.

- **Code**: the numbers below were measured with `feat/166-reduced-pencil` at 83746d2, against `master` at bf3d238. The final code is that of 2fda9ea, see [below](#the-final-code). This branch adds only the harness and its judge (`tools/acceptance_166`), the workflow and this file. `run.sh` builds both versions of the library into one program, with the same dependencies.
- **Machine**: Apple M4 Pro, macOS 27.3.1, on AC power. rustc 1.101.0 (4fe83d837 2026-12-22), profile `release`.

```text
A=tools/acceptance_166
$A/run.sh build
$A/run.sh fits f64 100 > out/fits-f64.tsv      # and c64, f32, c32
python3 $A/judge.py fits out/fits-f64.tsv out/fits-c64.tsv --cells 2061
for i in 1 2 3 4 5 6 7 8 9 10; do $A/run.sh time > time/run-$i.tsv; done
python3 $A/judge.py time time/run-*.tsv
$A/run.sh moves                                # the 40 moves, see below
```

The cells with 1000 trials are named in `.github/workflows/acceptance-166.yml`.

## Verdict

| condition | result | |
|---|---|---|
| Accuracy, arm64, double precision | 0 of 2061 judged cells beyond the limits; with 1000 trials 0 of 42 | met |
| Accuracy, x86-64, double precision | 0 of 2061 judged cells beyond the limits; with 1000 trials 0 of 42 | met |
| Speed, arm64, `N >= 1000`, at least 1.25 in the median on the set `174` | 1.351, from 1.347 to 1.358 in single runs | met |
| Speed, arm64, `N = 120`, not slower | gains of 1.178 (`f64`) and 1.259 (`c64`) | met |

- **The median hides smaller gains.** Two of the 12 cases of `174` are below 1.25, both with `N = 1024` and 61 support points: 1.153 in `f64` and 1.217 in `c64`. On the set `proto`, which is not judged, the median is 1.333.
- **`3 m <= N < 4 m`** for `m` support points, not covered by the prototype: 587 judged cells (321 in `f64`, 266 in `c64`) where at least half of the fits are of this kind. None is beyond the limits.

## The final code

After the code review the library was changed once more, up to 2fda9ea. The workflow checks that the library is that of this commit.

- **The fits are the same.** `tools/compare/compare.sh 82e8694` on the code of 2fda9ea: 0 differences in 2361076 calls, bit for bit. 82e8694 has the code of 83746d2, but for comments.
- **Accuracy on arm64, repeated** with the harness built from 2fda9ea: all four types with 100 trials and the critical cells with 1000 trials. The output is byte for byte that of the measurement below, so 0 of 2061 and 0 of 42 judged cells are beyond the limits.
- **Speed.** Not measured again, as the change does not touch the computation.

## Method

- **Accuracy.** The 223 (`f64`) and 224 (`c64`) cases of the prototype, their moves of the samples by one unit in the last place, and the number of trials (100, for random sums 50) are unchanged. New is the group `few samples` of 120 cases with about 3 to 4 samples for each support point: functions, noise and random sums. It was fixed before any result was seen. Cases with noise get new noise in each trial, as in the prototype, in place of the moves. Both versions fit the same samples, each fit with a new solver.
- **The rule.** A cell is a case with one `eps`. It is judged unless `eps` is raised to `100 u`, which is so for `1e-17`. It is beyond the limits if its median or its 90th percentile of the residual / `eps` is more than 5 times that of master and more than 2. A failed fit counts as an infinite residual; in double precision none failed.
- **Speed.** One program, one thread. In each round three solvers fit the samples in turn, in an order that changes from round to round: two of master and one of the new version. At least 0.5 s and 12 rounds for each case; the time of a run is the median of the rounds, the gain of a case the median of 10 runs. The two solvers of master agree within 0.4 % in the median of the runs.
- **Load.** No build and no other measurement ran, but the desktop was in use. The load average over one minute was 2.0 to 3.0, with the measurement itself included; those over 5 and 15 minutes were still raised by the measurement of the accuracy before it.

## Speed on arm64

Medians of 10 runs, smallest and largest run in brackets. `master / master` is the same for two solvers of master.

| set | type | case | N | points | master, ms | new, ms | gain | master / master |
|---|---|---|---|---|---|---|---|---|
| 174 | f64 | 1/(1+x) N=120 | 120 | 6 -> 6 | 0.0389 | 0.0330 | 1.178 (1.105 to 1.182) | 1.000 (0.999 to 1.001) |
| 174 | f64 | sinc N=1024 | 1024 | 20 -> 20 | 1.5449 | 1.2346 | 1.253 (1.248 to 1.263) | 1.001 (0.996 to 1.007) |
| 174 | f64 | bessel N=4096 | 4096 | 28 -> 28 | 8.9058 | 6.6212 | 1.344 (1.338 to 1.355) | 1.001 (0.997 to 1.009) |
| 174 | f64 | noise N=1024 M=20 | 1024 | 21 -> 21 | 1.5779 | 1.2499 | 1.264 (1.262 to 1.269) | 1.001 (0.991 to 1.003) |
| 174 | f64 | noise N=1024 M=60 | 1024 | 61 -> 61 | 14.7402 | 12.8163 | 1.153 (1.127 to 1.163) | 1.000 (0.988 to 1.009) |
| 174 | f64 | noise N=4096 M=20 | 4096 | 22 -> 22 | 5.6407 | 4.1615 | 1.359 (1.353 to 1.369) | 0.998 (0.993 to 1.002) |
| 174 | f64 | noise N=4096 M=60 | 4096 | 62 -> 62 | 39.0382 | 29.3613 | 1.328 (1.322 to 1.341) | 1.001 (0.996 to 1.007) |
| 174 | c64 | 1/(1+x) N=120 | 120 | 6 -> 6 | 0.0605 | 0.0480 | 1.259 (1.235 to 1.264) | 1.001 (1.001 to 1.003) |
| 174 | c64 | sinc N=1024 | 1024 | 20 -> 20 | 2.8551 | 2.0710 | 1.379 (1.373 to 1.392) | 1.001 (0.999 to 1.005) |
| 174 | c64 | bessel N=4096 | 4096 | 28 -> 28 | 18.7963 | 13.1658 | 1.423 (1.405 to 1.435) | 1.000 (0.991 to 1.008) |
| 174 | c64 | noise N=1024 M=20 | 1024 | 21 -> 21 | 3.1373 | 2.2831 | 1.374 (1.367 to 1.381) | 1.001 (0.995 to 1.009) |
| 174 | c64 | noise N=1024 M=60 | 1024 | 61 -> 61 | 27.7820 | 22.8402 | 1.217 (1.204 to 1.238) | 1.000 (0.989 to 1.009) |
| 174 | c64 | noise N=4096 M=20 | 4096 | 21 -> 21 | 11.3933 | 7.8871 | 1.446 (1.437 to 1.461) | 1.000 (0.991 to 1.006) |
| 174 | c64 | noise N=4096 M=60 | 4096 | 61 -> 61 | 82.9512 | 60.3234 | 1.373 (1.360 to 1.390) | 0.999 (0.993 to 1.004) |
| proto | f64 | 1/(1+x) | 120 | 6 -> 6 | 0.0391 | 0.0329 | 1.192 (1.187 to 1.205) | 1.002 (1.000 to 1.014) |
| proto | f64 | J0(100 pi x) | 1030 | 28 -> 28 | 2.7241 | 2.1724 | 1.252 (1.247 to 1.257) | 0.998 (0.996 to 1.001) |
| proto | f64 | sinc | 1024 | 20 -> 20 | 1.5499 | 1.2369 | 1.253 (1.246 to 1.254) | 0.999 (0.997 to 1.001) |
| proto | f64 | x^2 exp(-x^2/2) | 256 | 14 -> 14 | 0.2701 | 0.2343 | 1.151 (1.140 to 1.156) | 1.000 (0.996 to 1.003) |
| proto | c64 | H0(1+x) | 1024 | 14 -> 14 | 1.5340 | 1.0681 | 1.435 (1.427 to 1.441) | 0.999 (0.825 to 1.005) |
| proto | c64 | complex Gaussian | 256 | 19 -> 19 | 0.8307 | 0.6829 | 1.216 (1.199 to 1.221) | 1.000 (0.996 to 1.004) |
| proto | f64 | Dirichlet kernel | 2000 | 52 -> 52 | 17.7419 | 14.4877 | 1.222 (1.205 to 1.234) | 1.002 (0.993 to 1.012) |
| proto | f64 | J0(100 pi x) | 4096 | 28 -> 28 | 8.8882 | 6.6136 | 1.346 (1.338 to 1.360) | 1.003 (0.995 to 1.009) |
| proto | c64 | J0(100 pi x) | 4096 | 27 -> 27 | 20.4681 | 15.1058 | 1.352 (1.334 to 1.378) | 0.996 (0.992 to 1.007) |
| proto | f64 | four pairs, noise | 4096 | 62 -> 62 | 38.2699 | 28.6446 | 1.333 (1.324 to 1.342) | 0.997 (0.988 to 1.010) |

Gain for `N >= 1000`:

| set | type | cases | median | median of the cases in a single run | smallest case |
|---|---|---|---|---|---|
| 174 | f64 | 6 | 1.296 | 1.295 to 1.300 | 1.153 |
| 174 | c64 | 6 | 1.376 | 1.371 to 1.386 | 1.217 |
| 174 | both | 12 | 1.351 | 1.347 to 1.358 | 1.153 |
| proto | f64 | 5 | 1.253 | 1.248 to 1.257 | 1.222 |
| proto | c64 | 2 | 1.394 | 1.383 to 1.407 | 1.352 |
| proto | both | 7 | 1.333 | 1.324 to 1.340 | 1.222 |

Speed, N >= 1000: 1.351, at least 1.25 needed. MET

Speed, N = 120: 1.178, 1.259, at least 1 needed. MET

## The 40 moves of the samples behind the documentation

Not a condition of the acceptance. ADR 0013 and the documentation of `Espira` quote these numbers. Every sample is moved up or down by one unit in the last place, 20 times from each of two seeds, on arm64 in double precision, with the functions and `max_terms` of the documentation. `FastII, full` is `FastII` of bf3d238, with the full pencil; the others are the variants of 2fda9ea. `tools/acceptance_166/run.sh moves` prints all rows.

Moves, of 40, for which some `max_terms` gives a residual of at most `1e-12`, with `eps = 1e-17`; in brackets the smallest such `max_terms`:

| f(x) | `I` | `FastI` | `II` | `FastII` | `FastII, full` |
|---|---|---|---|---|---|
| 1/(1+x) | 40 (7 to 7) | 40 (7 to 7) | 40 (7 to 7) | 40 (7 to 7) | 40 (7 to 7) |
| J0(100 pi x) | 40 (29 to 29) | 40 (29 to 29) | 40 (30 to 30) | 40 (30 to 30) | 40 (30 to 30) |
| sinc | 40 (21 to 21) | 40 (21 to 21) | 2 (21 to 21) | 40 (21 to 21) | 2 (21 to 21) |
| x^2 exp(-x^2/2) | 11 (16 to 17) | 3 (16 to 16) | 40 (15 to 16) | 40 (15 to 16) | 40 (15 to 16) |
| H0(1+x) | 40 (18 to 18) | 40 (18 to 18) | 0 | 40 (18 to 18) | 0 |
| complex Gaussian | 40 (21 to 22) | 39 (21 to 22) | 0 | 35 (20 to 21) | 0 |
| Dirichlet kernel | 40 (51 to 56) | 40 (51 to 55) | 0 | 0 | 0 |

The reduction, and not another difference between the variants, makes `FastII` reach `1e-12` for sinc, H0(1+x) and the complex Gaussian. For `1e-4` and `1e-8` all 40 moves reach the residual, with the same `max_terms` in all of them but for the Dirichlet kernel at `1e-8`.

The Dirichlet kernel, which depends the most on rounding errors. The ratio is the largest of the residual to `eps` over 121 values of `eps` from `1e-4` to `1e-10`; terms and residual are those for `eps = 1e-10`:

| variant | terms | residual, median (range) | `max_terms` for `1e-8` | ratio, median (range) | ratio, median of seed 1 / seed 2 |
|---|---|---|---|---|---|
| `I` | 50 to 53 | 8.9e-11 (1.2e-13 to 1.2e-10) | 40 (45 to 47) | 3.42 (1.73 to 7.29) | 1.99 / 3.49 |
| `FastI` | 50 to 53 | 2.6e-12 (1.5e-13 to 1.2e-10) | 40 (45 to 46) | 5.89 (1.76 to 7.10) | 5.42 / 5.95 |
| `II` | 48 to 50 | 1.2e-10 (3.3e-11 to 4.7e-9) | 40 (45 to 48) | 3.89 (0.76 to 47.28) | 3.18 / 6.03 |
| `FastII` | 48 to 50 | 4.6e-12 (2.7e-12 to 2.9e-10) | 40 (46 to 48) | 10.69 (1.08 to 219.99) | 10.91 / 10.69 |
| `FastII, full` | 48 to 50 | 1.7e-10 (1.1e-11 to 7.1e-10) | 40 (46 to 48) | 9.74 (1.11 to 321.50) | 10.98 / 9.74 |

The medians are those of all 40 moves, the mean of the two values in the middle. They confirm the 3.4, 5.9, 3.9 and 11 of the documentation. For the other eight functions of the table of the ratios the ratio changes by less than 0.02.

## Accuracy on arm64, double precision

Cells beyond the limits. `master-again` is master with other moves of the samples.

| type | cells | number | beyond, new | beyond, master-again | failed fits, master | failed fits, new | fits with another number of points | fits with `3 m <= N < 4 m` |
|---|---|---|---|---|---|---|---|---|
| f64 | cases of the prototype | 669 | 0 | 0 | 0 | 0 | 0 of 36900 | 1050 |
| f64 | group `few samples` | 360 | 0 | 0 | 0 | 0 | 0 of 21000 | 16342 |
| f64 | both, `3 m <= N < 4 m` in at least half of the fits | 321 | 0 | 0 | 0 | 0 | 0 of 17750 | 17392 |
| f64 | both, `3 m <= N < 4 m` in some fit | 321 | 0 | 0 | 0 | 0 | 0 of 17750 | 17392 |
| f64 | both, not reduced in any fit | 40 | 0 | 0 | 0 | 0 | 0 of 2050 | 0 |
| f64 | `eps` raised to `100 u`, not judged | 343 | 0 | 2 | 0 | 0 | 0 of 19300 | 6085 |
| c64 | cases of the prototype | 672 | 0 | 0 | 0 | 0 | 0 of 37200 | 0 |
| c64 | group `few samples` | 360 | 0 | 0 | 0 | 0 | 0 of 21000 | 14827 |
| c64 | both, `3 m <= N < 4 m` in at least half of the fits | 266 | 0 | 0 | 0 | 0 | 0 of 14850 | 14817 |
| c64 | both, `3 m <= N < 4 m` in some fit | 267 | 0 | 0 | 0 | 0 | 0 of 14900 | 14827 |
| c64 | both, not reduced in any fit | 1 | 0 | 0 | 0 | 0 | 0 of 100 | 0 |
| c64 | `eps` raised to `100 u`, not judged | 344 | 0 | 0 | 0 | 0 | 0 of 19400 | 5695 |

Cells beyond the limits, residual / `eps` as median / 90th percentile / largest:

None.

The same with `eps` raised to `100 u`, not judged, residual / `eps` as median / 90th percentile / largest:

None.

The ten cells nearest to the limits, residual / `eps` as median / 90th percentile / largest:

| type | case | N | eps | master | new | master-again | share of the limit | ratio | points | terms |
|---|---|---|---|---|---|---|---|---|---|---|
| c64 | Dirichlet kernel | 2000 | 1e-8 | 0.421 / 0.771 / 3.31 | 0.395 / 0.978 / 1.84 | 0.403 / 0.852 / 2.32 | 25 % | 1.27 | 47 -> 47 | 46 -> 46 |
| c64 | x^2 exp(-x^2/2) N=50 | 50 | 1e-12 | 5.06 / 10.9 / 16.8 | 6.07 / 12.2 / 20.6 | 5.32 / 11.4 / 16 | 24 % | 1.20 | 12 -> 12 | 11 -> 11 |
| c64 | seed 171 | 657 | 1e-12 | 0.238 / 0.375 / 0.502 | 0.238 / 0.465 / 0.545 | 0.282 / 0.395 / 0.556 | 23 % | 1.24 | 11 -> 11 | 10 -> 10 |
| c64 | x^2 exp(-x^2/2) N=60 | 60 | 1e-12 | 1.79 / 2.91 / 5.27 | 1.96 / 3.32 / 4.89 | 2.03 / 3.88 / 5.31 | 23 % | 1.14 | 13 -> 13 | 12 -> 12 |
| f64 | seed 154 | 785 | 1e-12 | 0.398 / 0.615 / 0.738 | 0.453 / 0.63 / 0.851 | 0.41 / 0.582 / 0.794 | 23 % | 1.14 | 32 -> 32 | 30 -> 30 |
| f64 | seed 8 | 849 | 1e-12 | 0.234 / 0.329 / 0.432 | 0.284 / 0.452 / 0.555 | 0.235 / 0.374 / 0.495 | 23 % | 1.38 | 6 -> 6 | 4 -> 4 |
| f64 | x^2 exp(-x^2/2) N=50 | 50 | 1e-12 | 5.27 / 11.1 / 22.9 | 5.23 / 12.5 / 18.7 | 7 / 13.5 / 26 | 23 % | 1.13 | 12 -> 12 | 11 -> 11 |
| c64 | off a frequency by 1e-3 | 1000 | 1e-12 | 0.236 / 0.408 / 0.754 | 0.216 / 0.457 / 0.712 | 0.247 / 0.464 / 0.72 | 22 % | 1.12 | 6 -> 6 | 5 -> 5 |
| f64 | seed 184 | 787 | 1e-12 | 0.422 / 0.625 / 1 | 0.471 / 0.642 / 0.72 | 0.471 / 0.592 / 0.774 | 22 % | 1.12 | 22 -> 22 | 20 -> 20 |
| c64 | Dirichlet kernel | 2000 | 1e-12 | 1.62e+03 / 2.22e+03 / 9.28e+03 | 1.41e+03 / 2.43e+03 / 5.57e+03 | 1.73e+03 / 2.23e+03 / 5.71e+03 | 22 % | 1.09 | 54 -> 54 | 50 -> 50 |

The five nearest to the limits with `3 m <= N < 4 m`, residual / `eps` as median / 90th percentile / largest:

| type | case | N | eps | master | new | master-again | share of the limit | ratio | points | terms |
|---|---|---|---|---|---|---|---|---|---|---|
| c64 | Dirichlet kernel N=150 | 150 | 1e-12 | 648 / 819 / 2.55e+03 | 702 / 857 / 2.51e+03 | 670 / 818 / 3.05e+03 | 22 % | 1.08 | 43 -> 43 | 39 -> 39 |
| c64 | Dirichlet kernel N=168 | 168 | 1e-12 | 46 / 62.9 / 1.36e+03 | 47.5 / 52.8 / 1.35e+03 | 47 / 163 / 1.46e+03 | 21 % | 1.03 | 45 -> 45 | 43 -> 43 |
| f64 | Dirichlet kernel N=150 | 150 | 1e-12 | 1.6e+03 / 6.44e+03 / 7.08e+03 | 1.48e+03 / 6.49e+03 / 7.27e+03 | 1.58e+03 / 6.42e+03 / 6.98e+03 | 20 % | 1.01 | 44 -> 44 | 41 -> 41 |
| c64 | few, seed 23 | 45 | 1e-8 | 8.42 / 8.42 / 8.42 | 8.42 / 8.42 / 8.42 | 8.42 / 8.42 / 8.42 | 20 % | 1.00 | 13 -> 13 | 12 -> 12 |
| c64 | few, seed 60 | 40 | 1e-8 | 1.74 / 1.74 / 1.74 | 1.74 / 1.74 / 1.74 | 1.74 / 1.74 / 1.74 | 20 % | 1.00 | 11 -> 11 | 10 -> 10 |

The five with the largest ratio of a quantile to that of master, residual / `eps` as median / 90th percentile / largest:

| type | case | N | eps | master | new | master-again | share of the limit | ratio | points | terms |
|---|---|---|---|---|---|---|---|---|---|---|
| c64 | seed 4 | 563 | 1e-12 | 0.058 / 0.149 / 0.251 | 0.108 / 0.211 / 0.284 | 0.0584 / 0.113 / 0.162 | 11 % | 1.86 | 6 -> 6 | 5 -> 5 |
| c64 | seed 4 | 563 | 1e-8 | 5.8e-06 / 1.49e-05 / 2.51e-05 | 1.08e-05 / 2.11e-05 / 2.84e-05 | 5.84e-06 / 1.13e-05 / 1.62e-05 | 0 % | 1.86 | 6 -> 6 | 5 -> 5 |
| c64 | seed 4 | 563 | 1e-4 | 5.8e-10 / 1.49e-09 / 2.51e-09 | 1.08e-09 / 2.11e-09 / 2.84e-09 | 5.84e-10 / 1.13e-09 / 1.62e-09 | 0 % | 1.86 | 6 -> 6 | 5 -> 5 |
| f64 | seed 110 | 215 | 1e-8 | 3.48e-06 / 6.63e-06 / 1.05e-05 | 4.25e-06 / 1.06e-05 / 1.27e-05 | 3.75e-06 / 6.47e-06 / 9.77e-06 | 0 % | 1.59 | 16 -> 16 | 14 -> 14 |
| f64 | seed 110 | 215 | 1e-4 | 3.48e-10 / 6.63e-10 / 1.05e-09 | 4.25e-10 / 1.06e-09 / 1.27e-09 | 3.75e-10 / 6.47e-10 / 9.77e-10 | 0 % | 1.59 | 16 -> 16 | 14 -> 14 |

Median of the ratios of all quantiles: 0.966.

Accuracy: 0 of 2061 judged cells beyond the limits. MET

## Accuracy on arm64, critical cells with 1000 trials

Cells beyond the limits. `master-again` is master with other moves of the samples.

| type | cells | number | beyond, new | beyond, master-again | failed fits, master | failed fits, new | fits with another number of points | fits with `3 m <= N < 4 m` |
|---|---|---|---|---|---|---|---|---|
| f64 | cases of the prototype | 18 | 0 | 0 | 0 | 0 | 0 of 18000 | 0 |
| f64 | group `few samples` | 6 | 0 | 0 | 0 | 0 | 0 of 6000 | 3000 |
| f64 | both, `3 m <= N < 4 m` in at least half of the fits | 3 | 0 | 0 | 0 | 0 | 0 of 3000 | 3000 |
| f64 | both, `3 m <= N < 4 m` in some fit | 3 | 0 | 0 | 0 | 0 | 0 of 3000 | 3000 |
| f64 | both, not reduced in any fit | 0 | 0 | 0 | 0 | 0 | 0 of 0 | 0 |
| f64 | `eps` raised to `100 u`, not judged | 8 | 0 | 0 | 0 | 1 | 1 of 8000 | 1924 |
| c64 | cases of the prototype | 9 | 0 | 0 | 0 | 0 | 0 of 9000 | 0 |
| c64 | group `few samples` | 9 | 0 | 0 | 0 | 1 | 1 of 9000 | 3000 |
| c64 | both, `3 m <= N < 4 m` in at least half of the fits | 3 | 0 | 0 | 0 | 0 | 0 of 3000 | 3000 |
| c64 | both, `3 m <= N < 4 m` in some fit | 3 | 0 | 0 | 0 | 0 | 0 of 3000 | 3000 |
| c64 | both, not reduced in any fit | 0 | 0 | 0 | 0 | 0 | 0 of 0 | 0 |
| c64 | `eps` raised to `100 u`, not judged | 6 | 0 | 0 | 0 | 0 | 0 of 6000 | 3000 |

Cells beyond the limits, residual / `eps` as median / 90th percentile / largest:

None.

The same with `eps` raised to `100 u`, not judged, residual / `eps` as median / 90th percentile / largest:

None.

The ten cells nearest to the limits, residual / `eps` as median / 90th percentile / largest:

| type | case | N | eps | master | new | master-again | share of the limit | ratio | points | terms |
|---|---|---|---|---|---|---|---|---|---|---|
| c64 | Dirichlet kernel | 2000 | 1e-8 | 0.412 / 0.782 / 3.31 | 0.393 / 0.889 / 3.39 | 0.392 / 0.836 / 3.07 | 23 % | 1.14 | 47 -> 47 | 46 -> 46 |
| c64 | seed 171 | 657 | 1e-12 | 0.253 / 0.397 / 0.694 | 0.255 / 0.443 / 0.7 | 0.251 / 0.389 / 0.734 | 22 % | 1.12 | 11 -> 11 | 10 -> 10 |
| c64 | Dirichlet kernel | 2000 | 1e-12 | 1.55e+03 / 2.29e+03 / 9.28e+03 | 1.35e+03 / 2.47e+03 / 1.12e+04 | 1.64e+03 / 2.29e+03 / 9.17e+03 | 22 % | 1.08 | 54 -> 54 | 50 -> 50 |
| c64 | Dirichlet kernel N=150 | 150 | 1e-12 | 657 / 828 / 2.55e+03 | 704 / 861 / 2.51e+03 | 661 / 823 / 4.55e+04 | 21 % | 1.07 | 43 -> 43 | 39 -> 39 |
| c64 | Dirichlet kernel N=168 | 168 | 1e-12 | 46.3 / 62.3 / 1.42e+03 | 47.8 / 52.8 / 1.35e+03 | 46.9 / 63.7 / 1.47e+03 | 21 % | 1.03 | 45 -> 45 | 43 -> 43 |
| c64 | x^2 exp(-x^2/2) N=50 | 50 | 1e-12 | 5.35 / 12.6 / 28.2 | 5.48 / 12.1 / 24.3 | 5.52 / 11.3 / 27.5 | 20 % | 1.02 | 12 -> 12 | 11 -> 11 |
| f64 | Dirichlet kernel N=150 | 150 | 1e-12 | 1.6e+03 / 6.39e+03 / 7.59e+03 | 1.49e+03 / 6.43e+03 / 7.68e+03 | 1.58e+03 / 6.39e+03 / 7.45e+03 | 20 % | 1.01 | 44 -> 44 | 41 -> 41 |
| f64 | Dirichlet kernel N=168 | 168 | 1e-8 | 2.42e+03 / 2.55e+03 / 2.75e+03 | 2.42e+03 / 2.54e+03 / 2.76e+03 | 2.42e+03 / 2.54e+03 / 2.74e+03 | 20 % | 1.00 | 34 -> 34 | 33 -> 33 |
| f64 | sinc | 1024 | 1e-4 | 0.45 / 0.45 / 0.45 | 0.45 / 0.45 / 0.45 | 0.45 / 0.45 / 0.45 | 20 % | 1.00 | 12 -> 12 | 11 -> 11 |
| f64 | seed 69 | 329 | 1e-4 | 2.93 / 2.93 / 2.93 | 2.93 / 2.93 / 2.93 | 2.93 / 2.93 / 2.93 | 20 % | 1.00 | 20 -> 20 | 19 -> 19 |

The five nearest to the limits with `3 m <= N < 4 m`, residual / `eps` as median / 90th percentile / largest:

| type | case | N | eps | master | new | master-again | share of the limit | ratio | points | terms |
|---|---|---|---|---|---|---|---|---|---|---|
| c64 | Dirichlet kernel N=150 | 150 | 1e-12 | 657 / 828 / 2.55e+03 | 704 / 861 / 2.51e+03 | 661 / 823 / 4.55e+04 | 21 % | 1.07 | 43 -> 43 | 39 -> 39 |
| c64 | Dirichlet kernel N=168 | 168 | 1e-12 | 46.3 / 62.3 / 1.42e+03 | 47.8 / 52.8 / 1.35e+03 | 46.9 / 63.7 / 1.47e+03 | 21 % | 1.03 | 45 -> 45 | 43 -> 43 |
| f64 | Dirichlet kernel N=150 | 150 | 1e-12 | 1.6e+03 / 6.39e+03 / 7.59e+03 | 1.49e+03 / 6.43e+03 / 7.68e+03 | 1.58e+03 / 6.39e+03 / 7.45e+03 | 20 % | 1.01 | 44 -> 44 | 41 -> 41 |
| f64 | Dirichlet kernel N=168 | 168 | 1e-12 | 1.36e+03 / 1.66e+03 / 2.59e+03 | 1.24e+03 / 1.5e+03 / 3.93e+03 | 1.35e+03 / 1.69e+03 / 2.34e+03 | 18 % | 0.91 | 48 -> 48 | 44 -> 44 |
| c64 | Dirichlet kernel N=150 | 150 | 1e-8 | 0.227 / 0.261 / 0.326 | 0.235 / 0.271 / 0.337 | 0.227 / 0.261 / 0.328 | 14 % | 1.04 | 38 -> 38 | 37 -> 37 |

The five with the largest ratio of a quantile to that of master, residual / `eps` as median / 90th percentile / largest:

| type | case | N | eps | master | new | master-again | share of the limit | ratio | points | terms |
|---|---|---|---|---|---|---|---|---|---|---|
| c64 | seed 4 | 563 | 1e-12 | 0.0654 / 0.146 / 0.284 | 0.0935 / 0.192 / 0.357 | 0.0633 / 0.14 / 0.252 | 10 % | 1.43 | 6 -> 6 | 5 -> 5 |
| c64 | seed 4 | 563 | 1e-8 | 6.54e-06 / 1.46e-05 / 2.84e-05 | 9.35e-06 / 1.92e-05 / 3.57e-05 | 6.33e-06 / 1.4e-05 / 2.52e-05 | 0 % | 1.43 | 6 -> 6 | 5 -> 5 |
| c64 | seed 4 | 563 | 1e-4 | 6.54e-10 / 1.46e-09 / 2.84e-09 | 9.35e-10 / 1.92e-09 / 3.57e-09 | 6.33e-10 / 1.4e-09 / 2.52e-09 | 0 % | 1.43 | 6 -> 6 | 5 -> 5 |
| f64 | seed 69 | 329 | 1e-8 | 1.67e-05 / 3.3e-05 / 6.76e-05 | 2.14e-05 / 3.8e-05 / 6.14e-05 | 1.75e-05 / 3.36e-05 / 5.8e-05 | 0 % | 1.29 | 24 -> 24 | 22 -> 22 |
| f64 | seed 69 | 329 | 1e-12 | 0.167 / 0.33 / 0.676 | 0.215 / 0.38 / 0.614 | 0.175 / 0.336 / 0.58 | 19 % | 1.28 | 24 -> 24 | 22 -> 22 |

Median of the ratios of all quantiles: 1.000.

Accuracy: 0 of 42 judged cells beyond the limits. MET

## Accuracy on arm64, single precision

Cells beyond the limits. `master-again` is master with other moves of the samples.

| type | cells | number | beyond, new | beyond, master-again | failed fits, master | failed fits, new | fits with another number of points | fits with `3 m <= N < 4 m` |
|---|---|---|---|---|---|---|---|---|
| f32 | cases of the prototype | 669 | 0 | 0 | 0 | 0 | 0 of 36900 | 598 |
| f32 | group `few samples` | 360 | 0 | 0 | 0 | 0 | 0 of 21000 | 13324 |
| f32 | both, `3 m <= N < 4 m` in at least half of the fits | 258 | 0 | 0 | 0 | 0 | 0 of 14250 | 13922 |
| f32 | both, `3 m <= N < 4 m` in some fit | 258 | 0 | 0 | 0 | 0 | 0 of 14250 | 13922 |
| f32 | both, not reduced in any fit | 21 | 0 | 0 | 0 | 0 | 0 of 1050 | 0 |
| f32 | `eps` raised to `100 u`, not judged | 343 | 0 | 0 | 1 | 0 | 1 of 19300 | 5408 |
| c32 | cases of the prototype | 672 | 0 | 0 | 1 | 0 | 1 of 37200 | 0 |
| c32 | group `few samples` | 360 | 0 | 0 | 0 | 0 | 0 of 21000 | 9283 |
| c32 | both, `3 m <= N < 4 m` in at least half of the fits | 162 | 0 | 0 | 0 | 0 | 0 of 9300 | 9283 |
| c32 | both, `3 m <= N < 4 m` in some fit | 162 | 0 | 0 | 0 | 0 | 0 of 9300 | 9283 |
| c32 | both, not reduced in any fit | 0 | 0 | 0 | 0 | 0 | 0 of 0 | 0 |
| c32 | `eps` raised to `100 u`, not judged | 344 | 0 | 0 | 1 | 0 | 1 of 19400 | 4535 |

Cells beyond the limits, residual / `eps` as median / 90th percentile / largest:

None.

The same with `eps` raised to `100 u`, not judged, residual / `eps` as median / 90th percentile / largest:

None.

The ten cells nearest to the limits, residual / `eps` as median / 90th percentile / largest:

| type | case | N | eps | master | new | master-again | share of the limit | ratio | points | terms |
|---|---|---|---|---|---|---|---|---|---|---|
| c32 | seed 83 | 769 | 1e-4 | 0.324 / 0.672 / 0.943 | 0.669 / 0.973 / 1.28 | 0.392 / 0.676 / 0.947 | 33 % | 2.06 | 3 -> 3 | 2 -> 2 |
| c32 | seed 8 | 849 | 1e-4 | 0.927 / 1.5 / 1.72 | 1.47 / 1.83 / 2 | 0.903 / 1.5 / 2.11 | 32 % | 1.58 | 3 -> 3 | 2 -> 2 |
| f32 | seed 188 | 416 | 1e-4 | 0.525 / 0.695 / 0.944 | 0.61 / 1.01 / 1.27 | 0.486 / 0.827 / 0.912 | 29 % | 1.45 | 21 -> 21 | 20 -> 20 |
| c32 | seed 4 | 563 | 1e-4 | 0.458 / 0.686 / 1.05 | 0.572 / 0.96 / 1.27 | 0.469 / 0.927 / 1.44 | 28 % | 1.40 | 6 -> 6 | 5 -> 5 |
| c32 | seed 167 | 493 | 1e-4 | 0.437 / 0.758 / 0.845 | 0.61 / 0.874 / 1.11 | 0.469 / 0.773 / 0.933 | 28 % | 1.40 | 4 -> 4 | 3 -> 3 |
| c32 | seed 23 | 567 | 1e-4 | 0.247 / 0.399 / 0.566 | 0.378 / 0.557 / 0.739 | 0.218 / 0.419 / 0.574 | 28 % | 1.53 | 14 -> 14 | 13 -> 13 |
| c32 | seed 55 | 423 | 1e-4 | 0.796 / 1.52 / 1.77 | 1.04 / 1.82 / 2.13 | 0.805 / 1.26 / 1.59 | 26 % | 1.30 | 12 -> 12 | 11 -> 11 |
| c32 | seed 38 | 921 | 1e-4 | 1.37 / 2.68 / 4.42 | 1.75 / 3.1 / 4.64 | 1.72 / 3.36 / 5.65 | 26 % | 1.28 | 10 -> 10 | 9 -> 9 |
| f32 | Dirichlet kernel N=168 | 168 | 1e-3 | 23.3 / 48.9 / 365 | 23.3 / 62.1 / 359 | 23.2 / 38.4 / 277 | 25 % | 1.27 | 21 -> 21 | 19 -> 19 |
| c32 | seed 164 | 789 | 1e-4 | 0.706 / 1.89 / 2.57 | 0.893 / 1.47 / 2.23 | 0.786 / 1.38 / 2.32 | 25 % | 1.26 | 8 -> 8 | 7 -> 7 |

The five nearest to the limits with `3 m <= N < 4 m`, residual / `eps` as median / 90th percentile / largest:

| type | case | N | eps | master | new | master-again | share of the limit | ratio | points | terms |
|---|---|---|---|---|---|---|---|---|---|---|
| f32 | seed 111 | 76 | 1e-4 | 0.955 / 0.994 / 1.05 | 0.967 / 1.03 / 1.07 | 0.95 / 0.993 / 1.08 | 21 % | 1.03 | 21 -> 21 | 20 -> 20 |
| f32 | seed 60 | 81 | 1e-4 | 0.769 / 0.821 / 0.844 | 0.794 / 0.844 / 0.908 | 0.766 / 0.855 / 0.898 | 21 % | 1.03 | 22 -> 22 | 21 -> 21 |
| f32 | few, seed 28 | 94 | 1e-3 | 0.487 / 0.507 / 0.526 | 0.501 / 0.516 / 0.529 | 0.488 / 0.51 / 0.52 | 21 % | 1.03 | 24 -> 24 | 23 -> 23 |
| f32 | few, seed 1 | 46 | 1e-3 | 0.435 / 0.444 / 0.447 | 0.443 / 0.447 / 0.449 | 0.436 / 0.445 / 0.448 | 20 % | 1.02 | 12 -> 12 | 12 -> 12 |
| f32 | few, seed 1 | 46 | 1e-4 | 4.35 / 4.44 / 4.47 | 4.43 / 4.47 / 4.49 | 4.36 / 4.45 / 4.48 | 20 % | 1.02 | 12 -> 12 | 12 -> 12 |

The five with the largest ratio of a quantile to that of master, residual / `eps` as median / 90th percentile / largest:

| type | case | N | eps | master | new | master-again | share of the limit | ratio | points | terms |
|---|---|---|---|---|---|---|---|---|---|---|
| c32 | seed 172 | 97 | 1e-4 | 0.0612 / 0.106 / 0.166 | 0.13 / 0.192 / 0.257 | 0.0684 / 0.133 / 0.161 | 10 % | 2.12 | 4 -> 4 | 3 -> 3 |
| c32 | seed 83 | 769 | 1e-2 | 0.00324 / 0.00672 / 0.00943 | 0.00669 / 0.00973 / 0.0128 | 0.00392 / 0.00676 / 0.00947 | 0 % | 2.06 | 3 -> 3 | 2 -> 2 |
| c32 | seed 83 | 769 | 1e-4 | 0.324 / 0.672 / 0.943 | 0.669 / 0.973 / 1.28 | 0.392 / 0.676 / 0.947 | 33 % | 2.06 | 3 -> 3 | 2 -> 2 |
| c32 | seed 83 | 769 | 1e-3 | 0.0324 / 0.0672 / 0.0943 | 0.0669 / 0.0973 / 0.128 | 0.0392 / 0.0676 / 0.0947 | 5 % | 2.06 | 3 -> 3 | 2 -> 2 |
| c32 | seed 153 | 297 | 1e-4 | 0.0224 / 0.0353 / 0.047 | 0.0384 / 0.0523 / 0.06 | 0.0239 / 0.0391 / 0.0458 | 3 % | 1.71 | 3 -> 3 | 2 -> 2 |

Median of the ratios of all quantiles: 1.000.

Single precision: for information, nothing is judged.

## Accuracy on x86-64

Measured by the [workflow](https://github.com/hydeik/mxpfit/actions/runs/52690177566) at bc47369, with the library of 2fda9ea. The jobs ran on different processors, which the artifacts of the run name.

### `fits-f64`

Cells beyond the limits. `master-again` is master with other moves of the samples.

| type | cells | number | beyond, new | beyond, master-again | failed fits, master | failed fits, new | fits with another number of points | fits with `3 m <= N < 4 m` |
|---|---|---|---|---|---|---|---|---|
| f64 | cases of the prototype | 669 | 0 | 0 | 0 | 0 | 0 of 36900 | 1050 |
| f64 | group `few samples` | 360 | 0 | 0 | 0 | 0 | 0 of 21000 | 16349 |
| f64 | both, `3 m <= N < 4 m` in at least half of the fits | 321 | 0 | 0 | 0 | 0 | 0 of 17750 | 17399 |
| f64 | both, `3 m <= N < 4 m` in some fit | 321 | 0 | 0 | 0 | 0 | 0 of 17750 | 17399 |
| f64 | both, not reduced in any fit | 40 | 0 | 0 | 0 | 0 | 0 of 2050 | 0 |
| f64 | `eps` raised to `100 u`, not judged | 343 | 0 | 3 | 0 | 0 | 0 of 19300 | 6099 |

Cells beyond the limits, residual / `eps` as median / 90th percentile / largest:

None.

The same with `eps` raised to `100 u`, not judged, residual / `eps` as median / 90th percentile / largest:

None.

The ten cells nearest to the limits, residual / `eps` as median / 90th percentile / largest:

| type | case | N | eps | master | new | master-again | share of the limit | ratio | points | terms |
|---|---|---|---|---|---|---|---|---|---|---|
| f64 | Dirichlet kernel N=150 | 150 | 1e-12 | 3.55 / 5.7 / 54.4 | 5.15 / 5.35 / 35.7 | 3.74 / 5.25 / 35.3 | 29 % | 1.45 | 42 -> 42 | 41 -> 41 |
| f64 | seed 38 | 921 | 1e-12 | 0.416 / 0.572 / 0.956 | 0.449 / 0.679 / 1.04 | 0.397 / 0.591 / 0.844 | 24 % | 1.19 | 20 -> 20 | 18 -> 18 |
| f64 | x^2 exp(-x^2/2) N=60 | 60 | 1e-12 | 4.82 / 8.97 / 13.2 | 5.62 / 9.78 / 19.6 | 5.57 / 10.8 / 15 | 23 % | 1.17 | 14 -> 14 | 13 -> 13 |
| f64 | seed 112 | 637 | 1e-12 | 0.414 / 0.541 / 0.756 | 0.379 / 0.601 / 0.744 | 0.418 / 0.624 / 0.854 | 22 % | 1.11 | 30 -> 30 | 28 -> 28 |
| f64 | seed 39 | 720 | 1e-12 | 0.334 / 0.561 / 0.77 | 0.374 / 0.617 / 0.78 | 0.336 / 0.515 / 0.744 | 22 % | 1.12 | 15 -> 15 | 14 -> 14 |
| f64 | off a frequency by 0e0 | 1000 | 1e-12 | 0.236 / 0.49 / 0.888 | 0.229 / 0.532 / 0.884 | 0.247 / 0.409 / 0.806 | 22 % | 1.09 | 11 -> 11 | 10 -> 10 |
| f64 | off a frequency by 1e-10 | 1000 | 1e-12 | 0.258 / 0.461 / 0.707 | 0.25 / 0.5 / 0.77 | 0.246 / 0.524 / 0.79 | 22 % | 1.08 | 11 -> 11 | 10 -> 10 |
| f64 | seed 61 | 920 | 1e-12 | 0.327 / 0.44 / 0.604 | 0.355 / 0.472 / 0.793 | 0.308 / 0.456 / 0.616 | 21 % | 1.08 | 26 -> 26 | 24 -> 24 |
| f64 | seed 109 | 959 | 1e-12 | 0.382 / 0.609 / 0.896 | 0.395 / 0.647 / 0.911 | 0.355 / 0.597 / 0.752 | 21 % | 1.06 | 24 -> 24 | 22 -> 22 |
| f64 | x^2 exp(-x^2/2) | 256 | 1e-12 | 0.741 / 0.93 / 1.19 | 0.758 / 0.985 / 1.24 | 0.704 / 0.937 / 1.26 | 21 % | 1.06 | 16 -> 16 | 15 -> 15 |

The five nearest to the limits with `3 m <= N < 4 m`, residual / `eps` as median / 90th percentile / largest:

| type | case | N | eps | master | new | master-again | share of the limit | ratio | points | terms |
|---|---|---|---|---|---|---|---|---|---|---|
| f64 | Dirichlet kernel N=150 | 150 | 1e-12 | 3.55 / 5.7 / 54.4 | 5.15 / 5.35 / 35.7 | 3.74 / 5.25 / 35.3 | 29 % | 1.45 | 42 -> 42 | 41 -> 41 |
| f64 | seed 158 | 106 | 1e-4 | 1.37 / 1.37 / 1.37 | 1.37 / 1.37 / 1.37 | 1.37 / 1.37 / 1.37 | 20 % | 1.00 | 27 -> 27 | 27 -> 27 |
| f64 | sinc N=60 | 60 | 1e-8 | 1.03 / 1.03 / 1.03 | 1.03 / 1.03 / 1.03 | 1.03 / 1.03 / 1.03 | 20 % | 1.00 | 16 -> 16 | 15 -> 15 |
| f64 | noise M=8 N/m=3.1 | 31 | 1e-8 | 1.35e+07 / 2.02e+07 / 2.93e+07 | 1.35e+07 / 2.02e+07 / 2.93e+07 | 1.46e+07 / 2.05e+07 / 3.02e+07 | 20 % | 1.00 | 9 -> 9 | 8 -> 8 |
| f64 | noise M=8 N/m=3.1 | 31 | 1e-12 | 1.35e+11 / 2.02e+11 / 2.93e+11 | 1.35e+11 / 2.02e+11 / 2.93e+11 | 1.46e+11 / 2.05e+11 / 3.02e+11 | 20 % | 1.00 | 9 -> 9 | 8 -> 8 |

The five with the largest ratio of a quantile to that of master, residual / `eps` as median / 90th percentile / largest:

| type | case | N | eps | master | new | master-again | share of the limit | ratio | points | terms |
|---|---|---|---|---|---|---|---|---|---|---|
| f64 | seed 9 | 312 | 1e-12 | 0.00714 / 0.0172 / 0.0265 | 0.0132 / 0.0242 / 0.0316 | 0.00737 / 0.0185 / 0.0284 | 1 % | 1.85 | 5 -> 5 | 4 -> 4 |
| f64 | seed 9 | 312 | 1e-8 | 7.14e-07 / 1.72e-06 / 2.65e-06 | 1.32e-06 / 2.42e-06 / 3.16e-06 | 7.37e-07 / 1.85e-06 / 2.84e-06 | 0 % | 1.85 | 5 -> 5 | 4 -> 4 |
| f64 | seed 9 | 312 | 1e-4 | 7.14e-11 / 1.72e-10 / 2.65e-10 | 1.32e-10 / 2.42e-10 / 3.16e-10 | 7.37e-11 / 1.85e-10 / 2.84e-10 | 0 % | 1.85 | 5 -> 5 | 4 -> 4 |
| f64 | seed 183 | 212 | 1e-12 | 0.0242 / 0.0473 / 0.102 | 0.0378 / 0.0632 / 0.0823 | 0.0279 / 0.0437 / 0.0614 | 3 % | 1.56 | 8 -> 8 | 6 -> 6 |
| f64 | seed 183 | 212 | 1e-4 | 2.42e-10 / 4.73e-10 / 1.02e-09 | 3.78e-10 / 6.32e-10 / 8.23e-10 | 2.79e-10 / 4.37e-10 / 6.14e-10 | 0 % | 1.56 | 8 -> 8 | 6 -> 6 |

Median of the ratios of all quantiles: 0.989.

Accuracy: 0 of 1029 judged cells beyond the limits. MET

### `fits-c64`

Cells beyond the limits. `master-again` is master with other moves of the samples.

| type | cells | number | beyond, new | beyond, master-again | failed fits, master | failed fits, new | fits with another number of points | fits with `3 m <= N < 4 m` |
|---|---|---|---|---|---|---|---|---|
| c64 | cases of the prototype | 672 | 0 | 0 | 0 | 0 | 0 of 37200 | 0 |
| c64 | group `few samples` | 360 | 0 | 0 | 0 | 0 | 0 of 21000 | 14841 |
| c64 | both, `3 m <= N < 4 m` in at least half of the fits | 266 | 0 | 0 | 0 | 0 | 0 of 14850 | 14827 |
| c64 | both, `3 m <= N < 4 m` in some fit | 267 | 0 | 0 | 0 | 0 | 0 of 14900 | 14841 |
| c64 | both, not reduced in any fit | 1 | 0 | 0 | 0 | 0 | 0 of 100 | 0 |
| c64 | `eps` raised to `100 u`, not judged | 344 | 0 | 2 | 0 | 0 | 0 of 19400 | 5692 |

Cells beyond the limits, residual / `eps` as median / 90th percentile / largest:

None.

The same with `eps` raised to `100 u`, not judged, residual / `eps` as median / 90th percentile / largest:

None.

The ten cells nearest to the limits, residual / `eps` as median / 90th percentile / largest:

| type | case | N | eps | master | new | master-again | share of the limit | ratio | points | terms |
|---|---|---|---|---|---|---|---|---|---|---|
| c64 | off a frequency by 1e-3 | 1000 | 1e-12 | 0.218 / 0.447 / 0.77 | 0.246 / 0.577 / 0.745 | 0.23 / 0.359 / 0.703 | 26 % | 1.29 | 6 -> 6 | 5 -> 5 |
| c64 | seed 68 | 710 | 1e-12 | 0.222 / 0.372 / 0.46 | 0.279 / 0.493 / 0.624 | 0.243 / 0.453 / 0.662 | 25 % | 1.33 | 6 -> 6 | 5 -> 5 |
| c64 | seed 157 | 531 | 1e-12 | 0.228 / 0.406 / 0.548 | 0.221 / 0.452 / 0.645 | 0.275 / 0.453 / 0.526 | 22 % | 1.11 | 11 -> 11 | 10 -> 10 |
| c64 | seed 109 | 959 | 1e-12 | 0.34 / 0.503 / 0.639 | 0.364 / 0.532 / 0.691 | 0.355 / 0.552 / 0.665 | 21 % | 1.07 | 12 -> 12 | 11 -> 11 |
| c64 | seed 112 | 637 | 1e-12 | 0.372 / 0.529 / 0.669 | 0.363 / 0.556 / 0.638 | 0.426 / 0.569 / 0.761 | 21 % | 1.05 | 15 -> 15 | 14 -> 14 |
| c64 | seed 38 | 921 | 1e-12 | 0.338 / 0.762 / 0.996 | 0.419 / 0.684 / 1.15 | 0.376 / 0.686 / 0.873 | 21 % | 1.24 | 10 -> 10 | 9 -> 9 |
| c64 | Dirichlet kernel N=150 | 150 | 1e-12 | 626 / 803 / 1.39e+03 | 645 / 838 / 1.39e+03 | 627 / 823 / 970 | 21 % | 1.04 | 43 -> 43 | 39 -> 39 |
| c64 | seed 5 | 846 | 1e-12 | 0.253 / 0.378 / 0.519 | 0.281 / 0.415 / 0.723 | 0.237 / 0.479 / 0.719 | 21 % | 1.11 | 6 -> 6 | 5 -> 5 |
| c64 | seed 89 | 704 | 1e-12 | 0.319 / 0.448 / 0.566 | 0.289 / 0.463 / 0.56 | 0.312 / 0.429 / 0.583 | 21 % | 1.03 | 14 -> 14 | 13 -> 13 |
| c64 | seed 171 | 657 | 1e-12 | 0.242 / 0.365 / 0.486 | 0.244 / 0.412 / 0.564 | 0.262 / 0.358 / 0.561 | 21 % | 1.13 | 11 -> 11 | 10 -> 10 |

The five nearest to the limits with `3 m <= N < 4 m`, residual / `eps` as median / 90th percentile / largest:

| type | case | N | eps | master | new | master-again | share of the limit | ratio | points | terms |
|---|---|---|---|---|---|---|---|---|---|---|
| c64 | Dirichlet kernel N=150 | 150 | 1e-12 | 626 / 803 / 1.39e+03 | 645 / 838 / 1.39e+03 | 627 / 823 / 970 | 21 % | 1.04 | 43 -> 43 | 39 -> 39 |
| c64 | Dirichlet kernel N=168 | 168 | 1e-12 | 46.6 / 62.6 / 1.43e+03 | 48 / 53.6 / 1.38e+03 | 42.9 / 57.9 / 1.43e+03 | 21 % | 1.03 | 45 -> 45 | 43 -> 43 |
| c64 | few, seed 23 | 45 | 1e-8 | 8.42 / 8.42 / 8.42 | 8.42 / 8.42 / 8.42 | 8.42 / 8.42 / 8.42 | 20 % | 1.00 | 13 -> 13 | 12 -> 12 |
| c64 | few, seed 60 | 40 | 1e-8 | 1.74 / 1.74 / 1.74 | 1.74 / 1.74 / 1.74 | 1.74 / 1.74 / 1.74 | 20 % | 1.00 | 11 -> 11 | 10 -> 10 |
| c64 | noise M=8 N/m=3.1 | 28 | 1e-4 | 1.46e+03 / 1.99e+03 / 2.84e+03 | 1.46e+03 / 1.99e+03 / 2.84e+03 | 1.51e+03 / 1.91e+03 / 2.26e+03 | 20 % | 1.00 | 9 -> 9 | 8 -> 8 |

The five with the largest ratio of a quantile to that of master, residual / `eps` as median / 90th percentile / largest:

| type | case | N | eps | master | new | master-again | share of the limit | ratio | points | terms |
|---|---|---|---|---|---|---|---|---|---|---|
| c64 | seed 196 | 389 | 1e-12 | 0.0225 / 0.046 / 0.104 | 0.0356 / 0.0882 / 0.116 | 0.0238 / 0.0566 / 0.0893 | 4 % | 1.92 | 6 -> 6 | 5 -> 5 |
| c64 | seed 196 | 389 | 1e-8 | 2.25e-06 / 4.6e-06 / 1.04e-05 | 3.56e-06 / 8.82e-06 / 1.16e-05 | 2.38e-06 / 5.66e-06 / 8.93e-06 | 0 % | 1.92 | 6 -> 6 | 5 -> 5 |
| c64 | seed 196 | 389 | 1e-4 | 2.25e-10 / 4.6e-10 / 1.04e-09 | 3.56e-10 / 8.82e-10 / 1.16e-09 | 2.38e-10 / 5.66e-10 / 8.93e-10 | 0 % | 1.92 | 6 -> 6 | 5 -> 5 |
| c64 | seed 70 | 76 | 1e-12 | 0.0251 / 0.0344 / 0.0742 | 0.0269 / 0.0521 / 0.0686 | 0.0252 / 0.0574 / 0.0739 | 3 % | 1.51 | 9 -> 9 | 8 -> 8 |
| c64 | seed 70 | 76 | 1e-8 | 2.51e-06 / 3.44e-06 / 7.42e-06 | 2.69e-06 / 5.21e-06 / 6.86e-06 | 2.52e-06 / 5.74e-06 / 7.39e-06 | 0 % | 1.51 | 9 -> 9 | 8 -> 8 |

Median of the ratios of all quantiles: 0.947.

Accuracy: 0 of 1032 judged cells beyond the limits. MET

### `tail-f64`

Cells beyond the limits. `master-again` is master with other moves of the samples.

| type | cells | number | beyond, new | beyond, master-again | failed fits, master | failed fits, new | fits with another number of points | fits with `3 m <= N < 4 m` |
|---|---|---|---|---|---|---|---|---|
| f64 | cases of the prototype | 18 | 0 | 0 | 0 | 0 | 0 of 18000 | 0 |
| f64 | group `few samples` | 6 | 0 | 0 | 0 | 0 | 0 of 6000 | 3000 |
| f64 | both, `3 m <= N < 4 m` in at least half of the fits | 3 | 0 | 0 | 0 | 0 | 0 of 3000 | 3000 |
| f64 | both, `3 m <= N < 4 m` in some fit | 3 | 0 | 0 | 0 | 0 | 0 of 3000 | 3000 |
| f64 | both, not reduced in any fit | 0 | 0 | 0 | 0 | 0 | 0 of 0 | 0 |
| f64 | `eps` raised to `100 u`, not judged | 8 | 0 | 0 | 0 | 0 | 0 of 8000 | 1973 |

Cells beyond the limits, residual / `eps` as median / 90th percentile / largest:

None.

The same with `eps` raised to `100 u`, not judged, residual / `eps` as median / 90th percentile / largest:

None.

The ten cells nearest to the limits, residual / `eps` as median / 90th percentile / largest:

| type | case | N | eps | master | new | master-again | share of the limit | ratio | points | terms |
|---|---|---|---|---|---|---|---|---|---|---|
| f64 | Dirichlet kernel N=150 | 150 | 1e-12 | 3.7 / 5.62 / 4.75e+03 | 5.18 / 5.33 / 4.85e+03 | 3.56 / 5.42 / 4.49e+03 | 28 % | 1.40 | 42 -> 42 | 41 -> 41 |
| f64 | Dirichlet kernel | 2000 | 1e-8 | 1.54 / 3.9 / 14.4 | 1.69 / 3.42 / 13.9 | 1.63 / 4.1 / 14.7 | 22 % | 1.10 | 48 -> 48 | 47 -> 47 |
| f64 | Dirichlet kernel N=168 | 168 | 1e-8 | 2.49e+03 / 2.59e+03 / 2.78e+03 | 2.49e+03 / 2.6e+03 / 2.77e+03 | 2.49e+03 / 2.61e+03 / 2.86e+03 | 20 % | 1.00 | 34 -> 34 | 33 -> 33 |
| f64 | sinc | 1024 | 1e-4 | 0.45 / 0.45 / 0.45 | 0.45 / 0.45 / 0.45 | 0.45 / 0.45 / 0.45 | 20 % | 1.00 | 12 -> 12 | 11 -> 11 |
| f64 | seed 69 | 329 | 1e-4 | 2.93 / 2.93 / 2.93 | 2.93 / 2.93 / 2.93 | 2.93 / 2.93 / 2.93 | 20 % | 1.00 | 20 -> 20 | 19 -> 19 |
| f64 | complex Gaussian | 256 | 1e-4 | 0.726 / 0.726 / 0.726 | 0.726 / 0.726 / 0.726 | 0.726 / 0.726 / 0.726 | 20 % | 1.00 | 14 -> 14 | 13 -> 13 |
| f64 | Dirichlet kernel N=150 | 150 | 1e-4 | 2.89e+03 / 2.89e+03 / 2.89e+03 | 2.89e+03 / 2.89e+03 / 2.89e+03 | 2.89e+03 / 2.89e+03 / 2.89e+03 | 20 % | 1.00 | 24 -> 24 | 26 -> 26 |
| f64 | seed 69 | 329 | 1e-12 | 0.18 / 0.349 / 0.661 | 0.196 / 0.371 / 0.789 | 0.177 / 0.339 / 0.608 | 19 % | 1.09 | 24 -> 24 | 22 -> 22 |
| f64 | Dirichlet kernel N=168 | 168 | 1e-12 | 1.18e+03 / 1.41e+03 / 2.01e+03 | 1.08e+03 / 1.27e+03 / 1.72e+03 | 1.18e+03 / 1.41e+03 / 1.83e+03 | 18 % | 0.91 | 48 -> 48 | 44 -> 44 |
| f64 | complex Gaussian | 256 | 1e-12 | 4.42 / 6.84 / 10.4 | 3.04 / 3.18 / 3.34 | 4.52 / 7.02 / 11.2 | 14 % | 0.69 | 24 -> 24 | 23 -> 23 |

The five nearest to the limits with `3 m <= N < 4 m`, residual / `eps` as median / 90th percentile / largest:

| type | case | N | eps | master | new | master-again | share of the limit | ratio | points | terms |
|---|---|---|---|---|---|---|---|---|---|---|
| f64 | Dirichlet kernel N=150 | 150 | 1e-12 | 3.7 / 5.62 / 4.75e+03 | 5.18 / 5.33 / 4.85e+03 | 3.56 / 5.42 / 4.49e+03 | 28 % | 1.40 | 42 -> 42 | 41 -> 41 |
| f64 | Dirichlet kernel N=168 | 168 | 1e-12 | 1.18e+03 / 1.41e+03 / 2.01e+03 | 1.08e+03 / 1.27e+03 / 1.72e+03 | 1.18e+03 / 1.41e+03 / 1.83e+03 | 18 % | 0.91 | 48 -> 48 | 44 -> 44 |
| f64 | Dirichlet kernel N=150 | 150 | 1e-8 | 0.0362 / 0.0382 / 0.0435 | 0.0363 / 0.0381 / 0.0426 | 0.0363 / 0.0382 / 0.042 | 2 % | 1.00 | 38 -> 38 | 40 -> 40 |

The five with the largest ratio of a quantile to that of master, residual / `eps` as median / 90th percentile / largest:

| type | case | N | eps | master | new | master-again | share of the limit | ratio | points | terms |
|---|---|---|---|---|---|---|---|---|---|---|
| f64 | Dirichlet kernel N=150 | 150 | 1e-12 | 3.7 / 5.62 / 4.75e+03 | 5.18 / 5.33 / 4.85e+03 | 3.56 / 5.42 / 4.49e+03 | 28 % | 1.40 | 42 -> 42 | 41 -> 41 |
| f64 | Dirichlet kernel | 2000 | 1e-8 | 1.54 / 3.9 / 14.4 | 1.69 / 3.42 / 13.9 | 1.63 / 4.1 / 14.7 | 22 % | 1.10 | 48 -> 48 | 47 -> 47 |
| f64 | seed 69 | 329 | 1e-8 | 1.8e-05 / 3.48e-05 / 6.61e-05 | 1.97e-05 / 3.74e-05 / 7.89e-05 | 1.77e-05 / 3.39e-05 / 6.08e-05 | 0 % | 1.09 | 24 -> 24 | 22 -> 22 |
| f64 | seed 69 | 329 | 1e-12 | 0.18 / 0.349 / 0.661 | 0.196 / 0.371 / 0.789 | 0.177 / 0.339 / 0.608 | 19 % | 1.09 | 24 -> 24 | 22 -> 22 |
| f64 | seed 110 | 215 | 1e-12 | 0.0407 / 0.0726 / 0.137 | 0.0418 / 0.075 / 0.137 | 0.0408 / 0.078 / 0.147 | 4 % | 1.03 | 16 -> 16 | 14 -> 14 |

Median of the ratios of all quantiles: 1.000.

Accuracy: 0 of 24 judged cells beyond the limits. MET

### `tail-c64`

Cells beyond the limits. `master-again` is master with other moves of the samples.

| type | cells | number | beyond, new | beyond, master-again | failed fits, master | failed fits, new | fits with another number of points | fits with `3 m <= N < 4 m` |
|---|---|---|---|---|---|---|---|---|
| c64 | cases of the prototype | 9 | 0 | 0 | 0 | 0 | 0 of 9000 | 0 |
| c64 | group `few samples` | 9 | 0 | 0 | 0 | 0 | 0 of 9000 | 3000 |
| c64 | both, `3 m <= N < 4 m` in at least half of the fits | 3 | 0 | 0 | 0 | 0 | 0 of 3000 | 3000 |
| c64 | both, `3 m <= N < 4 m` in some fit | 3 | 0 | 0 | 0 | 0 | 0 of 3000 | 3000 |
| c64 | both, not reduced in any fit | 0 | 0 | 0 | 0 | 0 | 0 of 0 | 0 |
| c64 | `eps` raised to `100 u`, not judged | 6 | 0 | 0 | 0 | 0 | 0 of 6000 | 3000 |

Cells beyond the limits, residual / `eps` as median / 90th percentile / largest:

None.

The same with `eps` raised to `100 u`, not judged, residual / `eps` as median / 90th percentile / largest:

None.

The ten cells nearest to the limits, residual / `eps` as median / 90th percentile / largest:

| type | case | N | eps | master | new | master-again | share of the limit | ratio | points | terms |
|---|---|---|---|---|---|---|---|---|---|---|
| c64 | Dirichlet kernel | 2000 | 1e-12 | 1.78e+03 / 2.64e+03 / 1.36e+04 | 1.79e+03 / 3.66e+03 / 1.88e+04 | 1.83e+03 / 2.62e+03 / 2.22e+04 | 28 % | 1.38 | 54 -> 54 | 50 -> 50 |
| c64 | Dirichlet kernel N=168 | 168 | 1e-12 | 44.3 / 59 / 1.47e+03 | 47.8 / 52.6 / 1.38e+03 | 42.8 / 56.8 / 1.48e+03 | 22 % | 1.08 | 45 -> 45 | 43 -> 43 |
| c64 | Dirichlet kernel N=150 | 150 | 1e-12 | 624 / 817 / 2.97e+03 | 660 / 847 / 2.99e+03 | 627 / 829 / 1.56e+03 | 21 % | 1.06 | 43 -> 43 | 39 -> 39 |
| c64 | seed 171 | 657 | 1e-12 | 0.236 / 0.373 / 0.69 | 0.244 / 0.412 / 0.658 | 0.236 / 0.373 / 0.683 | 21 % | 1.10 | 11 -> 11 | 10 -> 10 |
| c64 | x^2 exp(-x^2/2) N=50 | 50 | 1e-12 | 5.5 / 12 / 22.7 | 5.51 / 11.9 / 20 | 5.74 / 12.4 / 26.8 | 20 % | 1.00 | 12 -> 12 | 11 -> 11 |
| c64 | seed 171 | 657 | 1e-4 | 4.19 / 4.19 / 4.19 | 4.19 / 4.19 / 4.19 | 4.19 / 4.19 / 4.19 | 20 % | 1.00 | 9 -> 9 | 8 -> 8 |
| c64 | Dirichlet kernel N=150 | 150 | 1e-4 | 0.601 / 0.601 / 0.601 | 0.601 / 0.601 / 0.601 | 0.601 / 0.601 / 0.601 | 20 % | 1.00 | 21 -> 21 | 20 -> 20 |
| c64 | Dirichlet kernel | 2000 | 1e-8 | 0.0473 / 0.602 / 8.26 | 0.0461 / 0.555 / 4.25 | 0.0423 / 0.532 / 7.98 | 18 % | 0.97 | 48 -> 48 | 47 -> 47 |
| c64 | Dirichlet kernel N=150 | 150 | 1e-8 | 0.216 / 0.246 / 0.468 | 0.223 / 0.256 / 0.475 | 0.216 / 0.243 / 0.292 | 13 % | 1.04 | 38 -> 38 | 37 -> 37 |
| c64 | seed 4 | 563 | 1e-12 | 0.0647 / 0.151 / 0.331 | 0.0833 / 0.175 / 0.331 | 0.0667 / 0.14 / 0.335 | 9 % | 1.29 | 6 -> 6 | 5 -> 5 |

The five nearest to the limits with `3 m <= N < 4 m`, residual / `eps` as median / 90th percentile / largest:

| type | case | N | eps | master | new | master-again | share of the limit | ratio | points | terms |
|---|---|---|---|---|---|---|---|---|---|---|
| c64 | Dirichlet kernel N=168 | 168 | 1e-12 | 44.3 / 59 / 1.47e+03 | 47.8 / 52.6 / 1.38e+03 | 42.8 / 56.8 / 1.48e+03 | 22 % | 1.08 | 45 -> 45 | 43 -> 43 |
| c64 | Dirichlet kernel N=150 | 150 | 1e-12 | 624 / 817 / 2.97e+03 | 660 / 847 / 2.99e+03 | 627 / 829 / 1.56e+03 | 21 % | 1.06 | 43 -> 43 | 39 -> 39 |
| c64 | Dirichlet kernel N=150 | 150 | 1e-8 | 0.216 / 0.246 / 0.468 | 0.223 / 0.256 / 0.475 | 0.216 / 0.243 / 0.292 | 13 % | 1.04 | 38 -> 38 | 37 -> 37 |

The five with the largest ratio of a quantile to that of master, residual / `eps` as median / 90th percentile / largest:

| type | case | N | eps | master | new | master-again | share of the limit | ratio | points | terms |
|---|---|---|---|---|---|---|---|---|---|---|
| c64 | Dirichlet kernel | 2000 | 1e-12 | 1.78e+03 / 2.64e+03 / 1.36e+04 | 1.79e+03 / 3.66e+03 / 1.88e+04 | 1.83e+03 / 2.62e+03 / 2.22e+04 | 28 % | 1.38 | 54 -> 54 | 50 -> 50 |
| c64 | seed 4 | 563 | 1e-12 | 0.0647 / 0.151 / 0.331 | 0.0833 / 0.175 / 0.331 | 0.0667 / 0.14 / 0.335 | 9 % | 1.29 | 6 -> 6 | 5 -> 5 |
| c64 | seed 4 | 563 | 1e-8 | 6.47e-06 / 1.51e-05 / 3.31e-05 | 8.33e-06 / 1.75e-05 / 3.31e-05 | 6.67e-06 / 1.4e-05 / 3.35e-05 | 0 % | 1.29 | 6 -> 6 | 5 -> 5 |
| c64 | seed 4 | 563 | 1e-4 | 6.47e-10 / 1.51e-09 / 3.31e-09 | 8.33e-10 / 1.75e-09 / 3.31e-09 | 6.67e-10 / 1.4e-09 / 3.35e-09 | 0 % | 1.29 | 6 -> 6 | 5 -> 5 |
| c64 | seed 171 | 657 | 1e-12 | 0.236 / 0.373 / 0.69 | 0.244 / 0.412 / 0.658 | 0.236 / 0.373 / 0.683 | 21 % | 1.10 | 11 -> 11 | 10 -> 10 |

Median of the ratios of all quantiles: 1.001.

Accuracy: 0 of 18 judged cells beyond the limits. MET

### `fits-f32`

Cells beyond the limits. `master-again` is master with other moves of the samples.

| type | cells | number | beyond, new | beyond, master-again | failed fits, master | failed fits, new | fits with another number of points | fits with `3 m <= N < 4 m` |
|---|---|---|---|---|---|---|---|---|
| f32 | cases of the prototype | 669 | 0 | 0 | 0 | 0 | 0 of 36900 | 600 |
| f32 | group `few samples` | 360 | 0 | 0 | 0 | 0 | 0 of 21000 | 13324 |
| f32 | both, `3 m <= N < 4 m` in at least half of the fits | 258 | 0 | 0 | 0 | 0 | 0 of 14250 | 13924 |
| f32 | both, `3 m <= N < 4 m` in some fit | 258 | 0 | 0 | 0 | 0 | 0 of 14250 | 13924 |
| f32 | both, not reduced in any fit | 21 | 0 | 0 | 0 | 0 | 0 of 1050 | 0 |
| f32 | `eps` raised to `100 u`, not judged | 343 | 0 | 0 | 0 | 0 | 0 of 19300 | 5408 |

Cells beyond the limits, residual / `eps` as median / 90th percentile / largest:

None.

The same with `eps` raised to `100 u`, not judged, residual / `eps` as median / 90th percentile / largest:

None.

The ten cells nearest to the limits, residual / `eps` as median / 90th percentile / largest:

| type | case | N | eps | master | new | master-again | share of the limit | ratio | points | terms |
|---|---|---|---|---|---|---|---|---|---|---|
| f32 | seed 188 | 416 | 1e-4 | 0.521 / 0.831 / 0.942 | 0.772 / 1.21 / 1.65 | 0.524 / 0.717 / 0.861 | 30 % | 1.48 | 21 -> 21 | 20 -> 20 |
| f32 | Dirichlet kernel N=150 | 150 | 1e-3 | 9.74 / 17.3 / 194 | 9.75 / 25.3 / 338 | 9.77 / 63.6 / 243 | 29 % | 1.46 | 20 -> 20 | 19 -> 19 |
| f32 | seed 100 | 684 | 1e-4 | 0.828 / 1.66 / 2.87 | 1.13 / 1.83 / 2.71 | 1.06 / 1.87 / 2.69 | 27 % | 1.37 | 18 -> 18 | 16 -> 16 |
| f32 | seed 149 | 333 | 1e-4 | 0.255 / 0.413 / 0.746 | 0.3 / 0.561 / 0.928 | 0.231 / 0.563 / 0.953 | 27 % | 1.36 | 18 -> 18 | 16 -> 16 |
| f32 | seed 71 | 318 | 1e-4 | 0.406 / 0.671 / 1.32 | 0.462 / 0.902 / 1.5 | 0.351 / 0.716 / 0.896 | 27 % | 1.34 | 18 -> 18 | 16 -> 16 |
| f32 | seed 159 | 556 | 1e-4 | 0.711 / 1.88 / 3.23 | 0.943 / 2.02 / 3.25 | 0.757 / 1.93 / 2.59 | 27 % | 1.33 | 5 -> 5 | 4 -> 4 |
| f32 | off a frequency by 1e-6 | 1000 | 1e-4 | 1.21 / 1.98 / 3.62 | 1.22 / 2.58 / 3.74 | 1.18 / 2.67 / 4.47 | 26 % | 1.30 | 11 -> 11 | 10 -> 10 |
| f32 | seed 16 | 763 | 1e-4 | 2.28 / 2.69 / 3.29 | 2.73 / 3.41 / 4.08 | 2.45 / 3.01 / 3.87 | 25 % | 1.27 | 16 -> 16 | 14 -> 14 |
| f32 | 14 terms, each 1e-1 of the last | 1024 | 1e-4 | 1.19 / 1.87 / 2.61 | 1.49 / 2.22 / 3.14 | 1.26 / 1.88 / 3.41 | 25 % | 1.25 | 10 -> 10 | 8 -> 8 |
| f32 | seed 109 | 959 | 1e-4 | 1.92 / 3.35 / 4.39 | 1.86 / 4.15 / 5.34 | 1.81 / 4.15 / 5.13 | 25 % | 1.24 | 24 -> 24 | 22 -> 22 |

The five nearest to the limits with `3 m <= N < 4 m`, residual / `eps` as median / 90th percentile / largest:

| type | case | N | eps | master | new | master-again | share of the limit | ratio | points | terms |
|---|---|---|---|---|---|---|---|---|---|---|
| f32 | seed 111 | 76 | 1e-4 | 0.946 / 0.998 / 1.07 | 0.973 / 1 / 1.03 | 0.95 / 0.986 / 1.02 | 21 % | 1.03 | 21 -> 21 | 20 -> 20 |
| f32 | few, seed 28 | 94 | 1e-3 | 0.492 / 0.511 / 0.531 | 0.506 / 0.516 / 0.523 | 0.491 / 0.507 / 0.514 | 21 % | 1.03 | 24 -> 24 | 23 -> 23 |
| f32 | seed 60 | 81 | 1e-4 | 0.77 / 0.82 / 0.849 | 0.778 / 0.836 / 0.914 | 0.745 / 0.821 / 0.902 | 20 % | 1.02 | 22 -> 22 | 21 -> 21 |
| f32 | seed 158 | 106 | 1e-4 | 1.4 / 1.6 / 1.8 | 1.43 / 1.55 / 1.64 | 1.44 / 1.62 / 1.71 | 20 % | 1.02 | 27 -> 27 | 27 -> 27 |
| f32 | seed 140 | 92 | 1e-4 | 2.85 / 2.97 / 3.22 | 2.85 / 3.01 / 3.05 | 2.81 / 3 / 3.13 | 20 % | 1.01 | 25 -> 25 | 25 -> 25 |

The five with the largest ratio of a quantile to that of master, residual / `eps` as median / 90th percentile / largest:

| type | case | N | eps | master | new | master-again | share of the limit | ratio | points | terms |
|---|---|---|---|---|---|---|---|---|---|---|
| f32 | seed 123 | 203 | 1e-4 | 0.116 / 0.257 / 0.334 | 0.188 / 0.348 / 0.495 | 0.12 / 0.225 / 0.345 | 17 % | 1.62 | 12 -> 12 | 10 -> 10 |
| f32 | seed 123 | 203 | 1e-3 | 0.0116 / 0.0257 / 0.0334 | 0.0188 / 0.0348 / 0.0495 | 0.012 / 0.0225 / 0.0345 | 2 % | 1.62 | 12 -> 12 | 10 -> 10 |
| f32 | seed 156 | 70 | 1e-4 | 0.0324 / 0.0697 / 0.0936 | 0.0502 / 0.0887 / 0.178 | 0.0393 / 0.0802 / 0.13 | 4 % | 1.55 | 11 -> 11 | 10 -> 10 |
| f32 | seed 196 | 389 | 1e-4 | 0.16 / 0.317 / 0.456 | 0.239 / 0.407 / 0.636 | 0.181 / 0.3 / 0.453 | 20 % | 1.49 | 12 -> 12 | 10 -> 10 |
| f32 | seed 196 | 389 | 1e-3 | 0.016 / 0.0317 / 0.0456 | 0.0239 / 0.0407 / 0.0636 | 0.0181 / 0.03 / 0.0453 | 2 % | 1.49 | 12 -> 12 | 10 -> 10 |

Median of the ratios of all quantiles: 1.000.

Single precision: for information, nothing is judged.

### `fits-c32`

Cells beyond the limits. `master-again` is master with other moves of the samples.

| type | cells | number | beyond, new | beyond, master-again | failed fits, master | failed fits, new | fits with another number of points | fits with `3 m <= N < 4 m` |
|---|---|---|---|---|---|---|---|---|
| c32 | cases of the prototype | 672 | 0 | 0 | 0 | 0 | 0 of 37200 | 0 |
| c32 | group `few samples` | 360 | 0 | 0 | 0 | 0 | 0 of 21000 | 9284 |
| c32 | both, `3 m <= N < 4 m` in at least half of the fits | 162 | 0 | 0 | 0 | 0 | 0 of 9300 | 9284 |
| c32 | both, `3 m <= N < 4 m` in some fit | 162 | 0 | 0 | 0 | 0 | 0 of 9300 | 9284 |
| c32 | both, not reduced in any fit | 0 | 0 | 0 | 0 | 0 | 0 of 0 | 0 |
| c32 | `eps` raised to `100 u`, not judged | 344 | 0 | 0 | 0 | 0 | 0 of 19400 | 4544 |

Cells beyond the limits, residual / `eps` as median / 90th percentile / largest:

None.

The same with `eps` raised to `100 u`, not judged, residual / `eps` as median / 90th percentile / largest:

None.

The ten cells nearest to the limits, residual / `eps` as median / 90th percentile / largest:

| type | case | N | eps | master | new | master-again | share of the limit | ratio | points | terms |
|---|---|---|---|---|---|---|---|---|---|---|
| c32 | seed 8 | 849 | 1e-4 | 0.578 / 1.18 / 1.75 | 1.47 / 1.83 / 2 | 0.578 / 0.936 / 1.4 | 51 % | 2.55 | 3 -> 3 | 2 -> 2 |
| c32 | seed 5 | 846 | 1e-4 | 0.794 / 1.85 / 2.54 | 1.17 / 1.97 / 2.9 | 0.835 / 2.07 / 3.37 | 29 % | 1.47 | 6 -> 6 | 5 -> 5 |
| c32 | seed 147 | 258 | 1e-4 | 0.445 / 0.658 / 0.916 | 0.525 / 0.962 / 1.09 | 0.368 / 0.822 / 1.07 | 29 % | 1.46 | 10 -> 10 | 9 -> 9 |
| c32 | seed 83 | 769 | 1e-4 | 0.393 / 0.95 / 1.52 | 0.529 / 0.945 / 1.01 | 0.429 / 1.13 / 1.59 | 26 % | 1.35 | 3 -> 3 | 2 -> 2 |
| c32 | seed 23 | 567 | 1e-4 | 0.297 / 0.427 / 0.496 | 0.363 / 0.561 / 0.635 | 0.273 / 0.469 / 0.653 | 26 % | 1.31 | 14 -> 14 | 13 -> 13 |
| c32 | seed 68 | 710 | 1e-4 | 0.703 / 1.3 / 2.32 | 0.892 / 1.7 / 2.47 | 1.05 / 1.86 / 2.31 | 26 % | 1.31 | 6 -> 6 | 5 -> 5 |
| c32 | off a frequency by 1e-3 | 1000 | 1e-4 | 1.35 / 2.44 / 3.47 | 1.66 / 3.18 / 5.1 | 1.21 / 2.81 / 3.86 | 26 % | 1.30 | 6 -> 6 | 5 -> 5 |
| c32 | seed 112 | 637 | 1e-4 | 1.03 / 1.41 / 2 | 0.98 / 1.81 / 2.39 | 1.09 / 1.46 / 2.09 | 26 % | 1.29 | 15 -> 15 | 14 -> 14 |
| c32 | 5 terms, each 1e-3 of the last | 1024 | 1e-4 | 0.372 / 0.931 / 1.55 | 0.503 / 0.915 / 1.33 | 0.37 / 0.747 / 1.76 | 25 % | 1.35 | 3 -> 3 | 2 -> 2 |
| c32 | seed 160 | 201 | 1e-4 | 0.398 / 0.558 / 1.06 | 0.397 / 0.697 / 1.25 | 0.387 / 0.687 / 1.12 | 25 % | 1.25 | 10 -> 10 | 9 -> 9 |

The five nearest to the limits with `3 m <= N < 4 m`, residual / `eps` as median / 90th percentile / largest:

| type | case | N | eps | master | new | master-again | share of the limit | ratio | points | terms |
|---|---|---|---|---|---|---|---|---|---|---|
| c32 | few, seed 90 | 35 | 1e-3 | 0.884 / 0.889 / 0.894 | 0.888 / 0.89 / 0.894 | 0.884 / 0.888 / 0.891 | 20 % | 1.00 | 9 -> 9 | 8 -> 8 |
| c32 | few, seed 34 | 39 | 1e-4 | 0.77 / 0.79 / 0.807 | 0.772 / 0.785 / 0.8 | 0.768 / 0.794 / 0.815 | 20 % | 1.00 | 10 -> 10 | 9 -> 9 |
| c32 | few, seed 92 | 35 | 1e-4 | 0.873 / 0.886 / 0.897 | 0.874 / 0.884 / 0.896 | 0.878 / 0.893 / 0.896 | 20 % | 1.00 | 9 -> 9 | 8 -> 8 |
| c32 | few, seed 98 | 30 | 1e-3 | 0.684 / 0.687 / 0.689 | 0.685 / 0.687 / 0.688 | 0.685 / 0.687 / 0.689 | 20 % | 1.00 | 8 -> 8 | 7 -> 7 |
| c32 | few, seed 52 | 36 | 1e-4 | 2.18 / 2.2 / 2.21 | 2.18 / 2.19 / 2.21 | 2.18 / 2.2 / 2.21 | 20 % | 1.00 | 10 -> 10 | 9 -> 9 |

The five with the largest ratio of a quantile to that of master, residual / `eps` as median / 90th percentile / largest:

| type | case | N | eps | master | new | master-again | share of the limit | ratio | points | terms |
|---|---|---|---|---|---|---|---|---|---|---|
| c32 | seed 172 | 97 | 1e-4 | 0.051 / 0.11 / 0.16 | 0.133 / 0.177 / 0.223 | 0.0652 / 0.128 / 0.169 | 9 % | 2.60 | 4 -> 4 | 3 -> 3 |
| c32 | seed 8 | 849 | 1e-4 | 0.578 / 1.18 / 1.75 | 1.47 / 1.83 / 2 | 0.578 / 0.936 / 1.4 | 51 % | 2.55 | 3 -> 3 | 2 -> 2 |
| c32 | seed 98 | 245 | 1e-4 | 0.265 / 0.621 / 0.833 | 0.403 / 0.544 / 0.928 | 0.334 / 0.623 / 1.04 | 20 % | 1.52 | 6 -> 6 | 5 -> 5 |
| c32 | seed 5 | 846 | 1e-4 | 0.794 / 1.85 / 2.54 | 1.17 / 1.97 / 2.9 | 0.835 / 2.07 / 3.37 | 29 % | 1.47 | 6 -> 6 | 5 -> 5 |
| c32 | seed 153 | 297 | 1e-4 | 0.024 / 0.034 / 0.044 | 0.035 / 0.0473 / 0.0568 | 0.0216 / 0.0339 / 0.0473 | 2 % | 1.46 | 3 -> 3 | 2 -> 2 |

Median of the ratios of all quantiles: 0.999.

Single precision: for information, nothing is judged.
