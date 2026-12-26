# PROTOTYPE (#125): the precision ESPIRA computes in for single precision samples

Throwaway. Produced by `cargo run --release --example proto_espira_precision` (arm64 macOS, faer 0.24.4). Entries are terms / residual, the residual evaluated in double precision against the samples rounded to single precision. No noise. `1e-5` stands for `100 u = 1.2e-5`.

- **all f32**: everything in the scalar of the samples. The nodes and the inverses of their differences are computed in `f64` and rounded.
- **weights f64**: the roots of "all f32", the dense solve in `f64`.
- **roots+weights f64**: the support points of "all f32", everything after the selection in `f64`.
- **all f64**: the samples widened, and only the exponents and weights rounded to `f32`; "not rounded" leaves that out.
- The rank of ESPIRA-II is cut at `2 m u` with the `u` of `f32`, except in "rank cut f64 u".
- **f64 below floor**: "all f64" with `eps = 100 u` for the `u` of `f64`.

The rules are those of #117 and #119. The two degrees of #118 and #120 are not in the prototype.

## Terms / residual

### 1/(1+t), N = 120, max 12

| variant | eps | FastEsprit f32 | all f32 | weights f64 | roots+weights f64 | all f64 | all f64, not rounded | all f64, rank cut f64 u | f64 below floor |
|---|---|---|---|---|---|---|---|---|---|
| I | 1e-3 | 2 / 2.8e-4 | 2 / 6.5e-3 | 2 / 6.5e-3 | 2 / 3.3e-4 | 3 / 4.0e-6 | 3 / 4.0e-6 | 3 / 4.0e-6 |  |
| I | 1e-4 | 2 / 2.8e-4 | 5 / 4.1e-6 | 4 / 4.0e-6 | 4 / 4.6e-6 | 3 / 4.0e-6 | 3 / 4.0e-6 | 3 / 4.0e-6 |  |
| I | 1e-5 | 3 / 9.7e-6 | 5 / 4.1e-6 | 4 / 4.0e-6 | 4 / 4.6e-6 | 3 / 4.0e-6 | 3 / 4.0e-6 | 3 / 4.0e-6 | 11 / 6.7e-8 |
| II | 1e-3 | 2 / 2.8e-4 | 2 / 3.8e-4 | 2 / 3.8e-4 | 2 / 3.3e-4 | 3 / 4.6e-6 | 3 / 4.6e-6 | 3 / 4.6e-6 |  |
| II | 1e-4 | 2 / 2.8e-4 | 3 / 2.0e-5 | 3 / 2.0e-5 | 3 / 4.6e-6 | 3 / 4.6e-6 | 3 / 4.6e-6 | 3 / 4.6e-6 |  |
| II | 1e-5 | 3 / 9.7e-6 | 3 / 2.0e-5 | 3 / 2.0e-5 | 3 / 4.6e-6 | 3 / 4.6e-6 | 3 / 4.6e-6 | 3 / 4.6e-6 | 11 / 5.2e-8 |

### J0(100 pi t), N = 1030, max 48

| variant | eps | FastEsprit f32 | all f32 | weights f64 | roots+weights f64 | all f64 | all f64, not rounded | all f64, rank cut f64 u | f64 below floor |
|---|---|---|---|---|---|---|---|---|---|
| I | 1e-3 | 10 / 1.3e-3 | 12 / 2.7e-4 | 12 / 2.7e-4 | 12 / 1.7e-4 | 10 / 1.6e-3 | 10 / 1.6e-3 | 10 / 1.6e-3 |  |
| I | 1e-4 | 12 / 1.7e-4 | 16 / 3.2e-5 | 16 / 3.2e-5 | 16 / 5.2e-6 | 12 / 5.5e-4 | 12 / 5.5e-4 | 12 / 5.5e-4 |  |
| I | 1e-5 | 15 / 7.4e-6 | 21 / 2.2e-6 | 20 / 1.8e-6 | 21 / 5.8e-7 | 15 / 6.8e-6 | 15 / 6.8e-6 | 15 / 6.8e-6 | 48 / 1.1e-7 |
| II | 1e-3 | 10 / 1.3e-3 | 12 / 1.7e-4 | 12 / 1.7e-4 | 12 / 1.7e-4 | 10 / 2.2e-3 | 10 / 2.2e-3 | 10 / 2.2e-3 |  |
| II | 1e-4 | 12 / 1.7e-4 | 14 / 2.8e-5 | 14 / 2.9e-5 | 14 / 4.3e-5 | 12 / 8.5e-4 | 12 / 8.5e-4 | 12 / 8.5e-4 |  |
| II | 1e-5 | 15 / 7.4e-6 | 14 / 4.8e-5 | 14 / 4.7e-5 | 14 / 4.1e-5 | 14 / 1.5e-5 | 14 / 1.5e-5 | 15 / 1.1e-5 | 48 / 2.8e-8 |

### sinc, N = 1024, max 48

| variant | eps | FastEsprit f32 | all f32 | weights f64 | roots+weights f64 | all f64 | all f64, not rounded | all f64, rank cut f64 u | f64 below floor |
|---|---|---|---|---|---|---|---|---|---|
| I | 1e-3 | 9 / 3.3e-4 | 16 / 1.7e-5 | 16 / 1.7e-5 | 17 / 2.2e-7 | 9 / 6.3e-4 | 9 / 6.3e-4 | 9 / 6.3e-4 |  |
| I | 1e-4 | 10 / 8.0e-5 | 19 / 2.5e-6 | 18 / 2.2e-6 | 19 / 6.2e-8 | 11 / 3.7e-5 | 11 / 3.7e-5 | 11 / 3.7e-5 |  |
| I | 1e-5 | 12 / 1.7e-5 | 19 / 2.5e-6 | 18 / 2.2e-6 | 19 / 6.2e-8 | 11 / 3.7e-5 | 11 / 3.7e-5 | 11 / 3.7e-5 | 47 / 1.6e-8 |
| II | 1e-3 | 9 / 3.3e-4 | 11 / 3.0e-5 | 11 / 3.0e-5 | 11 / 2.8e-5 | 9 / 8.1e-4 | 9 / 8.1e-4 | 9 / 8.1e-4 |  |
| II | 1e-4 | 10 / 8.0e-5 | 11 / 2.7e-5 | 11 / 2.8e-5 | 11 / 3.4e-5 | 11 / 4.5e-5 | 11 / 4.5e-5 | 11 / 4.5e-5 |  |
| II | 1e-5 | 12 / 1.7e-5 | 11 / 2.7e-5 | 11 / 2.8e-5 | 11 / 3.4e-5 | 11 / 4.5e-5 | 11 / 4.5e-5 | 11 / 4.5e-5 | 47 / 2.2e-8 |

### x^2 exp(-x^2/2), N = 256, max 32

| variant | eps | FastEsprit f32 | all f32 | weights f64 | roots+weights f64 | all f64 | all f64, not rounded | all f64, rank cut f64 u | f64 below floor |
|---|---|---|---|---|---|---|---|---|---|
| I | 1e-3 | 6 / 5.8e-4 | 6 / 1.2e-3 | 6 / 1.2e-3 | 6 / 1.2e-3 | 6 / 1.2e-3 | 6 / 1.2e-3 | 6 / 1.2e-3 |  |
| I | 1e-4 | 7 / 9.4e-5 | 8 / 1.4e-5 | 8 / 1.4e-5 | 8 / 3.2e-6 | 7 / 4.6e-5 | 7 / 4.8e-5 | 7 / 4.6e-5 |  |
| I | 1e-5 | 8 / 1.1e-5 | 8 / 1.4e-5 | 8 / 1.4e-5 | 8 / 3.2e-6 | 7 / 4.6e-5 | 7 / 4.8e-5 | 7 / 4.6e-5 | 32 / 2.9e-5 |
| II | 1e-3 | 6 / 5.8e-4 | 6 / 3.4e-4 | 6 / 3.4e-4 | 6 / 3.4e-4 | 6 / 3.4e-4 | 6 / 3.4e-4 | 6 / 3.4e-4 |  |
| II | 1e-4 | 7 / 9.4e-5 | 8 / 1.4e-5 | 8 / 4.7e-6 | 8 / 3.6e-6 | 7 / 7.3e-5 | 7 / 7.4e-5 | 7 / 7.3e-5 |  |
| II | 1e-5 | 8 / 1.1e-5 | 8 / 1.4e-5 | 8 / 4.7e-6 | 8 / 3.6e-6 | 7 / 7.3e-5 | 7 / 7.4e-5 | 7 / 7.3e-5 | 32 / 7.3e-6 |

### H0(1+x), complex, N = 1024, max 24

| variant | eps | FastEsprit f32 | all f32 | weights f64 | roots+weights f64 | all f64 | all f64, not rounded | all f64, rank cut f64 u | f64 below floor |
|---|---|---|---|---|---|---|---|---|---|
| I | 1e-3 | 5 / 3.7e-3 | 4 / 6.8e-3 | 4 / 6.8e-3 | 4 / 6.8e-3 | 4 / 6.8e-3 | 4 / 6.8e-3 | 4 / 6.8e-3 |  |
| I | 1e-4 | 6 / 3.6e-4 | 5 / 2.2e-3 | 5 / 2.2e-3 | 5 / 2.2e-3 | 5 / 2.2e-3 | 5 / 2.2e-3 | 5 / 2.2e-3 |  |
| I | 1e-5 | 7 / 5.6e-5 | 7 / 7.5e-5 | 7 / 7.3e-5 | 7 / 7.0e-5 | 7 / 7.0e-5 | 7 / 7.0e-5 | 7 / 7.0e-5 | 24 / 7.0e-8 |
| II | 1e-3 | 5 / 3.7e-3 | 4 / 6.0e-3 | 4 / 6.0e-3 | 4 / 6.0e-3 | 4 / 6.0e-3 | 4 / 6.0e-3 | 4 / 6.0e-3 |  |
| II | 1e-4 | 6 / 3.6e-4 | 5 / 1.6e-3 | 5 / 1.6e-3 | 5 / 1.7e-3 | 5 / 1.7e-3 | 5 / 1.7e-3 | 5 / 1.7e-3 |  |
| II | 1e-5 | 7 / 5.6e-5 | 7 / 5.4e-5 | 7 / 5.3e-5 | 7 / 2.7e-5 | 7 / 2.7e-5 | 7 / 2.7e-5 | 7 / 2.7e-5 | 24 / 2.2e-7 |

### exp(-x^2/2+1.3ix), complex, N = 256, max 32

| variant | eps | FastEsprit f32 | all f32 | weights f64 | roots+weights f64 | all f64 | all f64, not rounded | all f64, rank cut f64 u | f64 below floor |
|---|---|---|---|---|---|---|---|---|---|
| I | 1e-3 | 9 / 9.3e-4 | 8 / 6.3e-3 | 8 / 6.3e-3 | 8 / 6.3e-3 | 8 / 6.3e-3 | 8 / 6.3e-3 | 8 / 6.3e-3 |  |
| I | 1e-4 | 10 / 1.8e-4 | 10 / 5.8e-4 | 10 / 5.7e-4 | 10 / 5.6e-4 | 10 / 5.6e-4 | 10 / 5.6e-4 | 10 / 5.6e-4 |  |
| I | 1e-5 | 11 / 5.4e-5 | 11 / 3.1e-5 | 11 / 2.4e-5 | 11 / 2.0e-5 | 11 / 2.0e-5 | 11 / 2.0e-5 | 11 / 2.0e-5 | 32 / 9.9e-6 |
| II | 1e-3 | 9 / 9.3e-4 | 8 / 2.9e-3 | 8 / 2.9e-3 | 8 / 2.9e-3 | 8 / 2.9e-3 | 8 / 2.9e-3 | 8 / 2.9e-3 |  |
| II | 1e-4 | 10 / 1.8e-4 | 10 / 1.4e-4 | 10 / 1.4e-4 | 10 / 1.3e-4 | 10 / 1.3e-4 | 10 / 1.3e-4 | 10 / 1.3e-4 |  |
| II | 1e-5 | 11 / 5.4e-5 | 11 / 3.6e-5 | 11 / 3.2e-5 | 11 / 2.7e-5 | 11 / 2.6e-5 | 11 / 2.7e-5 | 11 / 2.6e-5 | 32 / 4.8e-6 |

### Dirichlet D50, N = 2000, max 44

| variant | eps | FastEsprit f32 | all f32 | weights f64 | roots+weights f64 | all f64 | all f64, not rounded | all f64, rank cut f64 u | f64 below floor |
|---|---|---|---|---|---|---|---|---|---|
| I | 1e-3 | 13 / 6.6e-1 | 24 / 2.2e-1 | 23 / 2.2e-1 | 26 / 1.4e0 | 29 / 8.7e-1 | 29 / 3.8e-6 | 29 / 8.7e-1 |  |
| I | 1e-4 | 16 / 4.5e-1 | 24 / 3.5e-1 | 23 / 3.5e-1 | 29 / 8.9e-1 | 29 / 8.7e-1 | 29 / 3.8e-6 | 29 / 8.7e-1 |  |
| I | 1e-5 | 18 / 3.2e-1 | 30 / 3.0e-1 | 29 / 3.0e-1 | 38 / 9.4e-1 | 29 / 8.7e-1 | 29 / 3.8e-6 | 29 / 8.7e-1 | 44 / 8.5e-1 |
| II | 1e-3 | 13 / 6.6e-1 | 21 / 1.3e-1 | 21 / 1.3e-1 | 23 / 6.1e-1 | 22 / 3.5e-1 | 22 / 3.5e-1 | 29 / 6.4e-1 |  |
| II | 1e-4 | 16 / 4.5e-1 | 23 / 1.4e-2 | 23 / 1.4e-2 | 23 / 5.4e-1 | 22 / 3.5e-1 | 22 / 3.5e-1 | 29 / 6.4e-1 |  |
| II | 1e-5 | 18 / 3.2e-1 | 20 / 1.9e-1 | 20 / 1.9e-1 | 23 / 1.0e-1 | 22 / 3.5e-1 | 22 / 3.5e-1 | 29 / 6.4e-1 | 45 / 8.7e-1 |

### sinc, long, N = 4096, max 32

| variant | eps | FastEsprit f32 | all f32 | weights f64 | roots+weights f64 | all f64 | all f64, not rounded | all f64, rank cut f64 u | f64 below floor |
|---|---|---|---|---|---|---|---|---|---|
| I | 1e-3 | 9 / 2.7e-4 | 8 / 5.5e-4 | 8 / 5.5e-4 | 8 / 5.6e-4 | 8 / 5.6e-4 | 8 / 5.6e-4 | 8 / 5.6e-4 |  |
| I | 1e-4 | 10 / 8.5e-5 | 10 / 1.5e-4 | 10 / 1.5e-4 | 10 / 1.5e-4 | 10 / 1.5e-4 | 10 / 1.5e-4 | 10 / 1.5e-4 |  |
| I | 1e-5 | 12 / 1.1e-5 | 12 / 8.4e-6 | 12 / 8.3e-6 | 12 / 1.3e-5 | 12 / 1.3e-5 | 12 / 1.3e-5 | 12 / 1.3e-5 | 34 / 6.8e-8 |
| II | 1e-3 | 9 / 2.7e-4 | 8 / 2.1e-4 | 8 / 2.1e-4 | 8 / 2.0e-4 | 8 / 2.0e-4 | 8 / 2.0e-4 | 8 / 2.0e-4 |  |
| II | 1e-4 | 10 / 8.5e-5 | 10 / 5.0e-5 | 10 / 5.0e-5 | 10 / 1.9e-5 | 10 / 1.9e-5 | 10 / 1.9e-5 | 10 / 1.9e-5 |  |
| II | 1e-5 | 12 / 1.1e-5 | 12 / 5.3e-5 | 12 / 5.3e-5 | 12 / 1.6e-6 | 12 / 1.6e-6 | 12 / 1.6e-6 | 12 / 1.6e-6 | 32 / 5.2e-8 |

### two fast modes, N = 4096, max 12

| variant | eps | FastEsprit f32 | all f32 | weights f64 | roots+weights f64 | all f64 | all f64, not rounded | all f64, rank cut f64 u | f64 below floor |
|---|---|---|---|---|---|---|---|---|---|
| I | 1e-3 | 5 / 3.3e-4 | 6 / 4.9e-4 | 5 / 4.9e-4 | 5 / 1.6e-4 | 5 / 1.6e-4 | 5 / 4.2e-8 | 5 / 1.6e-4 |  |
| I | 1e-4 | 5 / 3.3e-4 | 6 / 4.9e-4 | 5 / 4.9e-4 | 5 / 1.6e-4 | 5 / 1.6e-4 | 5 / 4.2e-8 | 5 / 1.6e-4 |  |
| I | 1e-5 | 5 / 3.3e-4 | 6 / 3.3e-4 | 6 / 3.2e-4 | 8 / 1.6e-4 | 5 / 1.6e-4 | 5 / 4.2e-8 | 5 / 1.6e-4 | 12 / 1.6e-4 |
| II | 1e-3 | 5 / 3.3e-4 | 4 / 3.8e-4 | 4 / 3.7e-4 | 4 / 1.6e-4 | 4 / 1.6e-4 | 4 / 4.1e-8 | 6 / 1.6e-4 |  |
| II | 1e-4 | 5 / 3.3e-4 | 4 / 3.8e-4 | 4 / 3.7e-4 | 4 / 1.6e-4 | 4 / 1.6e-4 | 4 / 4.1e-8 | 6 / 1.6e-4 |  |
| II | 1e-5 | 5 / 3.3e-4 | 4 / 4.5e-4 | 4 / 4.5e-4 | 4 / 1.6e-4 | 4 / 1.6e-4 | 4 / 4.1e-8 | 6 / 1.6e-4 | 13 / 1.6e-4 |

## Dirichlet kernel, ESPIRA-I, all f64, eps = 1e-4

| log10 growth | weight f64 | weight f32 |
|---|---|---|
| 159.1 | 2.4e-160 | 0.0e0 |
| 130.1 | 1.8e-131 | 0.0e0 |
| 130.1 | 1.8e-131 | 0.0e0 |
| 80.0 | 1.9e-81 | 0.0e0 |
| 80.0 | 1.9e-81 | 0.0e0 |
| 42.8 | 1.7e-44 | 1.6e-44 |
| 42.8 | 1.7e-44 | 1.6e-44 |
| 21.3 | 2.5e-23 | 2.5e-23 |
| 21.3 | 2.5e-23 | 2.5e-23 |
| 9.9 | 3.9e-12 | 3.9e-12 |
| 9.9 | 3.9e-12 | 3.9e-12 |
| 3.7 | 3.3e-6 | 3.3e-6 |
| 3.7 | 3.3e-6 | 3.3e-6 |
| 0.5 | 2.1e-3 | 2.1e-3 |
| 0.5 | 2.1e-3 | 2.1e-3 |
| -1.9 | 1.2e-2 | 1.2e-2 |
| -1.9 | 1.2e-2 | 1.2e-2 |
| -6.5 | 2.3e-2 | 2.3e-2 |
| -6.5 | 2.3e-2 | 2.3e-2 |
| -15.0 | 4.2e-2 | 4.2e-2 |
| -15.0 | 4.2e-2 | 4.2e-2 |
| -31.0 | 7.9e-2 | 7.9e-2 |
| -31.0 | 7.9e-2 | 7.9e-2 |
| -59.9 | 1.4e-1 | 1.4e-1 |
| -59.9 | 1.4e-1 | 1.4e-1 |
| -103.8 | 2.3e-1 | 2.3e-1 |
| -103.8 | 2.3e-1 | 2.3e-1 |
| -145.4 | 3.0e-1 | 3.0e-1 |
| -145.4 | 3.0e-1 | 3.0e-1 |

Residual: rounded exponents only 5.2e-6, both 8.7e-1

With the f32 growth bound: 22 of 29 roots kept, residual 4.1e-1

## Time, sinc, 20 terms, best of 5, ms (f32, f64)

N 1024 real true I: 2.1 2.3
N 1024 real true II: 2.5 2.9
N 1024 real false I: 5.5 7.2
N 1024 real false II: 7.1 8.7
N 4096 real true I: 8.1 9.5
N 4096 real true II: 9.6 11.9
N 4096 real false I: 22.2 28.1
N 4096 real false II: 28.0 35.0
