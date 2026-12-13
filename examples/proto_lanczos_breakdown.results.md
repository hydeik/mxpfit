# PROTOTYPE (#52): measurements of the candidates

Throwaway. Produced by `cargo run --release --example proto_lanczos_breakdown`,
`MXPFIT_LANCZOS_CANDIDATE=<0|a|b|c|d|e> cargo test --release` and
`MXPFIT_LANCZOS_CANDIDATE=<..> cargo bench --bench fit -- example1` (arm64 macOS).

Candidates: `a` unconditional second pass; `b` second pass when the pass shrank the
vector below `1/sqrt(2)` (DGKS); `c` stop when the coefficient is `<= t * epsilon * ||A||_F`
(estimated from the coefficients so far); `d` = `b` + `c`; `e` = `b`, and a stop when the
second pass shrinks the vector below `1/sqrt(2)` again (no absolute threshold).
A stop on `beta_k` drops the right vector (rank `k`); a stop on `alpha_k`, only when the step
does not meet the accuracy, keeps the right vector and zeroes the left one (rank `k + 1`).

Real scalars and `(-1)^k`: the root `-1` is discarded by design (negative real roots of real
samples), so no candidate can be "right" there; read the rank and the defects.

## Test suite (368 tests, fixtures present)

| candidate | failed | which |
|---|---|---|
| master | 0 | |
| a, b, c t=1, d t=1, e | 4 each | `constant_samples_whose_number_is_the_fft_length_are_a_documented_limit` in the four scalars ("the documented limit does not show") |
| c t=100, d t=100 | 7 each | the same 4; `lanczos::tests::agrees_with_the_oracle_sinc_n256_{f64,c64}` (4489.5 eps against a bound of 150); `oracle_fits::the_fits_agree_with_every_end_to_end_fixture_of_the_oracle` (`fast_esprit_gaussian_f64`: 16 terms against 17) |

## Benchmark, Example 1 (criterion, median; ratio to the mean of two runs of master, first and last)

Example 3 is the balanced truncation, which does not call the bidiagonalization; not rerun.

| N | master 1st (ms) | master last (ms) | a | b | c | d | e |
|---|---|---|---|---|---|---|---|
| 256 | 0.0461 | 0.0455 | 1.11 | 1.06 | 1.02 | 1.04 | 1.05 |
| 512 | 0.1206 | 0.1197 | 1.13 | 1.06 | 1.02 | 1.06 | 1.05 |
| 1024 | 0.3704 | 0.3624 | 1.15 | 1.06 | 1.01 | 1.06 | 1.05 |
| 2048 | 0.9015 | 0.8841 | 1.21 | 1.07 | 1.01 | 1.07 | 1.05 |
| 4096 | 2.5511 | 2.0785 | 1.12 | 0.97 | 0.92 | 0.97 | 0.95 |
| 8192 | 5.1081 | 5.0030 | 1.25 | 1.07 | 1.01 | 1.07 | 1.05 |
| 16384 | 12.1910 | 11.9510 | 1.29 | 1.07 | 1.01 | 1.06 | 1.05 |
| 32768 | 31.4460 | 30.8130 | 1.30 | 1.05 | 1.01 | 1.05 | 1.03 |
| 65536 | 72.8000 | 71.4940 | 1.33 | 1.05 | 1.01 | 1.05 | 1.04 |
| 131072 | 182.0600 | 178.4700 | 1.31 | 1.05 | 1.01 | 1.05 | 1.03 |
| 262144 | 400.8900 | 390.6300 | 1.34 | 1.05 | 1.02 | 1.05 | 1.03 |
| worst | | | 1.34 | 1.07 | 1.02 | 1.07 | 1.05 |


## 1. One undamped mode at an FFT length

### f32 , constant: N in 16..256 (2^a and 3*2^a), window N/2, max_terms 6, eps 1e-4, default start + 20 seeds

| candidate | right | wrong Ok | Err | worst error of the right | Lanczos rank:count | max defect Q | max defect P | 2nd passes | stops alpha/beta |
|---|---|---|---|---|---|---|---|---|---|
| master | 42/189 | 95 | 52 | 2.3e-5 | 1:15 2:27 11:147 | 1.0e0 | 1.0e0 | 0 | 0/0 |
| a | 189/189 | 0 | 0 | 9.9e-5 | 2:189 | 4.2e-7 | 1.0e0 | 0 | 0/0 |
| b | 189/189 | 0 | 0 | 9.9e-5 | 2:189 | 4.2e-7 | 1.0e0 | 330 | 0/0 |
| c t=1 | 189/189 | 0 | 0 | 9.9e-5 | 2:189 | 4.2e-7 | 1.6e-6 | 0 | 189/0 |
| c t=100 | 189/189 | 0 | 0 | 9.9e-5 | 2:189 | 4.2e-7 | 1.6e-6 | 0 | 189/0 |
| c t=1e4 | 189/189 | 0 | 0 | 9.9e-5 | 2:189 | 4.2e-7 | 1.6e-6 | 0 | 189/0 |
| d t=1 | 189/189 | 0 | 0 | 9.9e-5 | 2:189 | 4.2e-7 | 1.6e-6 | 168 | 189/0 |
| d t=100 | 189/189 | 0 | 0 | 9.9e-5 | 2:189 | 4.2e-7 | 1.6e-6 | 168 | 189/0 |
| e | 189/189 | 0 | 0 | 9.9e-5 | 2:189 | 4.2e-7 | 1.6e-6 | 168 | 162/0 |

### f32 , (-1)^k: N in 16..256 (2^a and 3*2^a), window N/2, max_terms 6, eps 1e-4, default start + 20 seeds

| candidate | right | wrong Ok | Err | worst error of the right | Lanczos rank:count | max defect Q | max defect P | 2nd passes | stops alpha/beta |
|---|---|---|---|---|---|---|---|---|---|
| master | 0/189 | 127 | 62 | 0.0e0 | 1:19 2:30 11:140 | 1.0e0 | 1.0e0 | 0 | 0/0 |
| a | 0/189 | 189 | 0 | 0.0e0 | 2:189 | 3.9e-7 | 1.0e0 | 0 | 0/0 |
<!-- a fails at {"N=128": 21, "N=16": 21, "N=192": 21, "N=24": 21, "N=256": 21, "N=32": 21, "N=48": 21, "N=64": 21, "N=96": 21} -->
| b | 0/189 | 189 | 0 | 0.0e0 | 2:189 | 3.9e-7 | 1.0e0 | 326 | 0/0 |
<!-- b fails at {"N=128": 21, "N=16": 21, "N=192": 21, "N=24": 21, "N=256": 21, "N=32": 21, "N=48": 21, "N=64": 21, "N=96": 21} -->
| c t=1 | 0/189 | 189 | 0 | 0.0e0 | 2:189 | 3.9e-7 | 1.8e-6 | 0 | 189/0 |
<!-- c t=1 fails at {"N=128": 21, "N=16": 21, "N=192": 21, "N=24": 21, "N=256": 21, "N=32": 21, "N=48": 21, "N=64": 21, "N=96": 21} -->
| c t=100 | 0/189 | 189 | 0 | 0.0e0 | 2:189 | 3.9e-7 | 1.8e-6 | 0 | 189/0 |
<!-- c t=100 fails at {"N=128": 21, "N=16": 21, "N=192": 21, "N=24": 21, "N=256": 21, "N=32": 21, "N=48": 21, "N=64": 21, "N=96": 21} -->
| c t=1e4 | 0/189 | 189 | 0 | 0.0e0 | 2:189 | 3.9e-7 | 1.8e-6 | 0 | 189/0 |
<!-- c t=1e4 fails at {"N=128": 21, "N=16": 21, "N=192": 21, "N=24": 21, "N=256": 21, "N=32": 21, "N=48": 21, "N=64": 21, "N=96": 21} -->
| d t=1 | 0/189 | 189 | 0 | 0.0e0 | 2:189 | 3.9e-7 | 1.8e-6 | 167 | 189/0 |
<!-- d t=1 fails at {"N=128": 21, "N=16": 21, "N=192": 21, "N=24": 21, "N=256": 21, "N=32": 21, "N=48": 21, "N=64": 21, "N=96": 21} -->
| d t=100 | 0/189 | 189 | 0 | 0.0e0 | 2:189 | 3.9e-7 | 1.8e-6 | 167 | 189/0 |
<!-- d t=100 fails at {"N=128": 21, "N=16": 21, "N=192": 21, "N=24": 21, "N=256": 21, "N=32": 21, "N=48": 21, "N=64": 21, "N=96": 21} -->
| e | 0/189 | 189 | 0 | 0.0e0 | 2:189 | 3.9e-7 | 1.8e-6 | 167 | 159/0 |
<!-- e fails at {"N=128": 21, "N=16": 21, "N=192": 21, "N=24": 21, "N=256": 21, "N=32": 21, "N=48": 21, "N=64": 21, "N=96": 21} -->

### c32 , constant: N in 16..256 (2^a and 3*2^a), window N/2, max_terms 6, eps 1e-4, default start + 20 seeds

| candidate | right | wrong Ok | Err | worst error of the right | Lanczos rank:count | max defect Q | max defect P | 2nd passes | stops alpha/beta |
|---|---|---|---|---|---|---|---|---|---|
| master | 30/189 | 159 | 0 | 4.8e-5 | 1:20 2:10 11:159 | 1.0e0 | 1.0e0 | 0 | 0/0 |
| a | 189/189 | 0 | 0 | 1.2e-4 | 2:189 | 5.2e-7 | 1.0e0 | 0 | 0/0 |
| b | 189/189 | 0 | 0 | 1.2e-4 | 2:189 | 5.2e-7 | 1.0e0 | 358 | 0/0 |
| c t=1 | 189/189 | 0 | 0 | 1.2e-4 | 2:189 | 5.2e-7 | 1.9e-6 | 0 | 189/0 |
| c t=100 | 189/189 | 0 | 0 | 1.2e-4 | 2:189 | 5.2e-7 | 1.9e-6 | 0 | 189/0 |
| c t=1e4 | 189/189 | 0 | 0 | 1.2e-4 | 2:189 | 5.2e-7 | 1.9e-6 | 0 | 189/0 |
| d t=1 | 189/189 | 0 | 0 | 1.2e-4 | 2:189 | 5.2e-7 | 1.9e-6 | 179 | 189/0 |
| d t=100 | 189/189 | 0 | 0 | 1.2e-4 | 2:189 | 5.2e-7 | 1.9e-6 | 179 | 189/0 |
| e | 189/189 | 0 | 0 | 1.2e-4 | 2:189 | 5.2e-7 | 1.9e-6 | 179 | 179/0 |

### c32 , (-1)^k: N in 16..256 (2^a and 3*2^a), window N/2, max_terms 6, eps 1e-4, default start + 20 seeds

| candidate | right | wrong Ok | Err | worst error of the right | Lanczos rank:count | max defect Q | max defect P | 2nd passes | stops alpha/beta |
|---|---|---|---|---|---|---|---|---|---|
| master | 31/189 | 158 | 0 | 3.1e-5 | 1:18 2:13 11:158 | 1.0e0 | 1.0e0 | 0 | 0/0 |
| a | 189/189 | 0 | 0 | 9.1e-5 | 2:189 | 5.2e-7 | 1.4e0 | 0 | 0/0 |
| b | 189/189 | 0 | 0 | 9.1e-5 | 2:189 | 5.2e-7 | 1.2e0 | 352 | 0/0 |
| c t=1 | 189/189 | 0 | 0 | 9.1e-5 | 2:189 | 5.2e-7 | 1.6e-6 | 0 | 189/0 |
| c t=100 | 189/189 | 0 | 0 | 9.1e-5 | 2:189 | 5.2e-7 | 1.6e-6 | 0 | 189/0 |
| c t=1e4 | 189/189 | 0 | 0 | 9.1e-5 | 2:189 | 5.2e-7 | 1.6e-6 | 0 | 189/0 |
| d t=1 | 189/189 | 0 | 0 | 9.1e-5 | 2:189 | 5.2e-7 | 1.6e-6 | 176 | 189/0 |
| d t=100 | 189/189 | 0 | 0 | 9.1e-5 | 2:189 | 5.2e-7 | 1.6e-6 | 176 | 189/0 |
| e | 189/189 | 0 | 0 | 9.1e-5 | 2:189 | 5.2e-7 | 1.6e-6 | 176 | 176/0 |

### c32 , i^k: N in 16..256 (2^a and 3*2^a), window N/2, max_terms 6, eps 1e-4, default start + 20 seeds

| candidate | right | wrong Ok | Err | worst error of the right | Lanczos rank:count | max defect Q | max defect P | 2nd passes | stops alpha/beta |
|---|---|---|---|---|---|---|---|---|---|
| master | 50/189 | 139 | 0 | 1.0e-5 | 1:19 2:31 11:139 | 1.0e0 | 1.0e0 | 0 | 0/0 |
| a | 189/189 | 0 | 0 | 1.2e-4 | 2:189 | 5.2e-7 | 4.1e-4 | 0 | 0/0 |
| b | 189/189 | 0 | 0 | 1.2e-4 | 2:189 | 5.2e-7 | 4.1e-4 | 531 | 0/0 |
| c t=1 | 189/189 | 0 | 0 | 1.2e-4 | 2:189 | 5.2e-7 | 1.5e-6 | 0 | 187/2 |
| c t=100 | 189/189 | 0 | 0 | 1.2e-4 | 2:189 | 5.2e-7 | 1.5e-6 | 0 | 189/0 |
| c t=1e4 | 189/189 | 0 | 0 | 1.2e-4 | 2:189 | 5.2e-7 | 1.5e-6 | 0 | 189/0 |
| d t=1 | 189/189 | 0 | 0 | 1.2e-4 | 2:189 | 5.2e-7 | 1.5e-6 | 176 | 187/2 |
| d t=100 | 189/189 | 0 | 0 | 1.2e-4 | 2:189 | 5.2e-7 | 1.5e-6 | 174 | 189/0 |
| e | 189/189 | 0 | 0 | 1.2e-4 | 2:189 | 5.2e-7 | 1.5e-6 | 216 | 157/1 |

### f64 , constant: N in 16..256 (2^a and 3*2^a), window N/2, max_terms 6, eps 1e-10, default start + 20 seeds

| candidate | right | wrong Ok | Err | worst error of the right | Lanczos rank:count | max defect Q | max defect P | 2nd passes | stops alpha/beta |
|---|---|---|---|---|---|---|---|---|---|
| master | 118/189 | 71 | 0 | 8.8e-14 | 1:18 2:100 11:71 | 1.0e0 | 1.0e0 | 0 | 0/0 |
| a | 189/189 | 0 | 0 | 2.0e-13 | 2:189 | 8.9e-16 | 1.0e0 | 0 | 0/0 |
| b | 189/189 | 0 | 0 | 2.0e-13 | 2:189 | 8.9e-16 | 1.0e0 | 286 | 0/0 |
| c t=1 | 189/189 | 0 | 0 | 2.0e-13 | 2:189 | 8.9e-16 | 7.3e-15 | 0 | 144/45 |
| c t=100 | 189/189 | 0 | 0 | 2.0e-13 | 2:189 | 8.9e-16 | 4.4e-15 | 0 | 189/0 |
| c t=1e4 | 189/189 | 0 | 0 | 2.0e-13 | 2:189 | 8.9e-16 | 4.4e-15 | 0 | 189/0 |
| d t=1 | 189/189 | 0 | 0 | 2.0e-13 | 2:189 | 8.9e-16 | 4.4e-15 | 142 | 144/45 |
| d t=100 | 189/189 | 0 | 0 | 2.0e-13 | 2:189 | 8.9e-16 | 4.4e-15 | 133 | 189/0 |
| e | 189/189 | 0 | 0 | 2.0e-13 | 2:189 | 8.9e-16 | 4.4e-15 | 197 | 89/0 |

### f64 , (-1)^k: N in 16..256 (2^a and 3*2^a), window N/2, max_terms 6, eps 1e-10, default start + 20 seeds

| candidate | right | wrong Ok | Err | worst error of the right | Lanczos rank:count | max defect Q | max defect P | 2nd passes | stops alpha/beta |
|---|---|---|---|---|---|---|---|---|---|
| master | 0/189 | 189 | 0 | 0.0e0 | 1:17 2:102 11:70 | 1.0e0 | 1.0e0 | 0 | 0/0 |
| a | 0/189 | 189 | 0 | 0.0e0 | 2:189 | 8.9e-16 | 1.0e0 | 0 | 0/0 |
<!-- a fails at {"N=128": 21, "N=16": 21, "N=192": 21, "N=24": 21, "N=256": 21, "N=32": 21, "N=48": 21, "N=64": 21, "N=96": 21} -->
| b | 0/189 | 189 | 0 | 0.0e0 | 2:189 | 8.9e-16 | 1.0e0 | 289 | 0/0 |
<!-- b fails at {"N=128": 21, "N=16": 21, "N=192": 21, "N=24": 21, "N=256": 21, "N=32": 21, "N=48": 21, "N=64": 21, "N=96": 21} -->
| c t=1 | 0/189 | 189 | 0 | 0.0e0 | 2:189 | 8.9e-16 | 2.1e-14 | 0 | 161/28 |
<!-- c t=1 fails at {"N=128": 21, "N=16": 21, "N=192": 21, "N=24": 21, "N=256": 21, "N=32": 21, "N=48": 21, "N=64": 21, "N=96": 21} -->
| c t=100 | 0/189 | 189 | 0 | 0.0e0 | 2:189 | 8.9e-16 | 3.2e-15 | 0 | 189/0 |
<!-- c t=100 fails at {"N=128": 21, "N=16": 21, "N=192": 21, "N=24": 21, "N=256": 21, "N=32": 21, "N=48": 21, "N=64": 21, "N=96": 21} -->
| c t=1e4 | 0/189 | 189 | 0 | 0.0e0 | 2:189 | 8.9e-16 | 3.2e-15 | 0 | 189/0 |
<!-- c t=1e4 fails at {"N=128": 21, "N=16": 21, "N=192": 21, "N=24": 21, "N=256": 21, "N=32": 21, "N=48": 21, "N=64": 21, "N=96": 21} -->
| d t=1 | 0/189 | 189 | 0 | 0.0e0 | 2:189 | 8.9e-16 | 3.2e-15 | 150 | 161/28 |
<!-- d t=1 fails at {"N=128": 21, "N=16": 21, "N=192": 21, "N=24": 21, "N=256": 21, "N=32": 21, "N=48": 21, "N=64": 21, "N=96": 21} -->
| d t=100 | 0/189 | 189 | 0 | 0.0e0 | 2:189 | 8.9e-16 | 3.2e-15 | 142 | 189/0 |
<!-- d t=100 fails at {"N=128": 21, "N=16": 21, "N=192": 21, "N=24": 21, "N=256": 21, "N=32": 21, "N=48": 21, "N=64": 21, "N=96": 21} -->
| e | 0/189 | 189 | 0 | 0.0e0 | 2:189 | 8.9e-16 | 3.2e-15 | 202 | 87/0 |
<!-- e fails at {"N=128": 21, "N=16": 21, "N=192": 21, "N=24": 21, "N=256": 21, "N=32": 21, "N=48": 21, "N=64": 21, "N=96": 21} -->

### c64 , constant: N in 16..256 (2^a and 3*2^a), window N/2, max_terms 6, eps 1e-10, default start + 20 seeds

| candidate | right | wrong Ok | Err | worst error of the right | Lanczos rank:count | max defect Q | max defect P | 2nd passes | stops alpha/beta |
|---|---|---|---|---|---|---|---|---|---|
| master | 108/189 | 81 | 0 | 2.2e-13 | 1:18 2:90 11:81 | 1.0e0 | 1.0e0 | 0 | 0/0 |
| a | 189/189 | 0 | 0 | 3.1e-13 | 2:189 | 1.1e-15 | 1.0e0 | 0 | 0/0 |
| b | 189/189 | 0 | 0 | 3.1e-13 | 2:189 | 1.1e-15 | 1.0e0 | 333 | 0/0 |
| c t=1 | 189/189 | 0 | 0 | 3.1e-13 | 2:189 | 1.1e-15 | 4.4e-15 | 0 | 163/26 |
| c t=100 | 189/189 | 0 | 0 | 3.1e-13 | 2:189 | 1.1e-15 | 4.4e-15 | 0 | 189/0 |
| c t=1e4 | 189/189 | 0 | 0 | 3.1e-13 | 2:189 | 1.1e-15 | 4.4e-15 | 0 | 189/0 |
| d t=1 | 189/189 | 0 | 0 | 3.1e-13 | 2:189 | 1.1e-15 | 4.4e-15 | 167 | 163/26 |
| d t=100 | 189/189 | 0 | 0 | 3.1e-13 | 2:189 | 1.1e-15 | 4.4e-15 | 160 | 189/0 |
| e | 189/189 | 0 | 0 | 3.1e-13 | 2:189 | 1.1e-15 | 4.4e-15 | 234 | 99/0 |

### c64 , (-1)^k: N in 16..256 (2^a and 3*2^a), window N/2, max_terms 6, eps 1e-10, default start + 20 seeds

| candidate | right | wrong Ok | Err | worst error of the right | Lanczos rank:count | max defect Q | max defect P | 2nd passes | stops alpha/beta |
|---|---|---|---|---|---|---|---|---|---|
| master | 109/189 | 80 | 0 | 2.0e-13 | 1:20 2:89 11:80 | 1.0e0 | 1.0e0 | 0 | 0/0 |
| a | 189/189 | 0 | 0 | 2.7e-13 | 2:189 | 1.3e-15 | 1.0e0 | 0 | 0/0 |
| b | 189/189 | 0 | 0 | 2.7e-13 | 2:189 | 1.3e-15 | 1.0e0 | 324 | 0/0 |
| c t=1 | 189/189 | 0 | 0 | 2.7e-13 | 2:189 | 1.3e-15 | 1.7e-14 | 0 | 142/47 |
| c t=100 | 189/189 | 0 | 0 | 2.7e-13 | 2:189 | 1.3e-15 | 3.1e-15 | 0 | 189/0 |
| c t=1e4 | 189/189 | 0 | 0 | 2.7e-13 | 2:189 | 1.3e-15 | 3.1e-15 | 0 | 189/0 |
| d t=1 | 189/189 | 0 | 0 | 2.7e-13 | 2:189 | 1.3e-15 | 3.1e-15 | 162 | 142/47 |
| d t=100 | 189/189 | 0 | 0 | 2.7e-13 | 2:189 | 1.3e-15 | 3.1e-15 | 149 | 189/0 |
| e | 189/189 | 0 | 0 | 2.7e-13 | 2:189 | 1.3e-15 | 3.1e-15 | 224 | 100/0 |

### c64 , i^k: N in 16..256 (2^a and 3*2^a), window N/2, max_terms 6, eps 1e-10, default start + 20 seeds

| candidate | right | wrong Ok | Err | worst error of the right | Lanczos rank:count | max defect Q | max defect P | 2nd passes | stops alpha/beta |
|---|---|---|---|---|---|---|---|---|---|
| master | 105/189 | 84 | 0 | 1.3e-13 | 1:19 2:86 11:84 | 1.0e0 | 1.0e0 | 0 | 0/0 |
| a | 189/189 | 0 | 0 | 2.2e-13 | 2:189 | 8.9e-16 | 9.0e-13 | 0 | 0/0 |
| b | 189/189 | 0 | 0 | 2.2e-13 | 2:189 | 8.9e-16 | 9.0e-13 | 478 | 0/0 |
| c t=1 | 189/189 | 0 | 0 | 2.2e-13 | 2:189 | 8.9e-16 | 7.0e-15 | 0 | 156/33 |
| c t=100 | 189/189 | 0 | 0 | 2.2e-13 | 2:189 | 8.9e-16 | 2.9e-15 | 0 | 189/0 |
| c t=1e4 | 189/189 | 0 | 0 | 2.2e-13 | 2:189 | 8.9e-16 | 2.9e-15 | 0 | 189/0 |
| d t=1 | 189/189 | 0 | 0 | 2.2e-13 | 2:189 | 8.9e-16 | 2.9e-15 | 181 | 156/33 |
| d t=100 | 189/189 | 0 | 0 | 2.2e-13 | 2:189 | 8.9e-16 | 2.9e-15 | 158 | 189/0 |
| e | 189/189 | 0 | 0 | 2.2e-13 | 2:189 | 8.9e-16 | 2.9e-15 | 273 | 102/1 |

## 2. 16 samples, window_len = 4 (left open by ADR 0005)

### f32: 16 samples of one mode (constant, (-1)^k), window_len 4, max_terms 1..4, default start + 20 seeds

| candidate | right | wrong Ok | Err | worst error of the right | Lanczos rank:count | max defect Q | max defect P | 2nd passes | stops alpha/beta |
|---|---|---|---|---|---|---|---|---|---|
| master | 80/168 | 88 | 0 | 4.2e-6 | 1:16 2:140 4:12 | 9.8e-1 | 1.0e0 | 0 | 0/0 |
<!-- master fails at {"angle=0.00 max_terms=1": 1, "angle=0.00 max_terms=2": 1, "angle=0.00 max_terms=3": 1, "angle=0.00 max_terms=4": 1, "angle=3.14 max_terms=1": 21, "angle=3.14 max_terms=2": 21, "angle=3.14 max_terms=3": 21, "angle=3.14 max_terms=4": 21} -->
| a | 84/168 | 84 | 0 | 4.2e-6 | 2:168 | 1.9e-7 | 1.0e0 | 0 | 0/0 |
<!-- a fails at {"angle=3.14 max_terms=1": 21, "angle=3.14 max_terms=2": 21, "angle=3.14 max_terms=3": 21, "angle=3.14 max_terms=4": 21} -->
| b | 84/168 | 84 | 0 | 4.2e-6 | 2:168 | 1.9e-7 | 1.0e0 | 144 | 0/0 |
<!-- b fails at {"angle=3.14 max_terms=1": 21, "angle=3.14 max_terms=2": 21, "angle=3.14 max_terms=3": 21, "angle=3.14 max_terms=4": 21} -->
| c t=1 | 84/168 | 84 | 0 | 4.2e-6 | 2:168 | 1.9e-7 | 1.2e-7 | 0 | 168/0 |
<!-- c t=1 fails at {"angle=3.14 max_terms=1": 21, "angle=3.14 max_terms=2": 21, "angle=3.14 max_terms=3": 21, "angle=3.14 max_terms=4": 21} -->
| c t=100 | 84/168 | 84 | 0 | 4.2e-6 | 2:168 | 1.9e-7 | 1.2e-7 | 0 | 168/0 |
<!-- c t=100 fails at {"angle=3.14 max_terms=1": 21, "angle=3.14 max_terms=2": 21, "angle=3.14 max_terms=3": 21, "angle=3.14 max_terms=4": 21} -->
| c t=1e4 | 84/168 | 84 | 0 | 4.2e-6 | 2:168 | 1.9e-7 | 1.2e-7 | 0 | 168/0 |
<!-- c t=1e4 fails at {"angle=3.14 max_terms=1": 21, "angle=3.14 max_terms=2": 21, "angle=3.14 max_terms=3": 21, "angle=3.14 max_terms=4": 21} -->
| d t=1 | 84/168 | 84 | 0 | 4.2e-6 | 2:168 | 1.9e-7 | 1.2e-7 | 116 | 168/0 |
<!-- d t=1 fails at {"angle=3.14 max_terms=1": 21, "angle=3.14 max_terms=2": 21, "angle=3.14 max_terms=3": 21, "angle=3.14 max_terms=4": 21} -->
| d t=100 | 84/168 | 84 | 0 | 4.2e-6 | 2:168 | 1.9e-7 | 1.2e-7 | 116 | 168/0 |
<!-- d t=100 fails at {"angle=3.14 max_terms=1": 21, "angle=3.14 max_terms=2": 21, "angle=3.14 max_terms=3": 21, "angle=3.14 max_terms=4": 21} -->
| e | 84/168 | 84 | 0 | 4.2e-6 | 2:168 | 1.9e-7 | 1.2e-7 | 116 | 28/0 |
<!-- e fails at {"angle=3.14 max_terms=1": 21, "angle=3.14 max_terms=2": 21, "angle=3.14 max_terms=3": 21, "angle=3.14 max_terms=4": 21} -->

### c32: 16 samples of one mode (constant, (-1)^k, i^k), window_len 4, max_terms 1..4, default start + 20 seeds

| candidate | right | wrong Ok | Err | worst error of the right | Lanczos rank:count | max defect Q | max defect P | 2nd passes | stops alpha/beta |
|---|---|---|---|---|---|---|---|---|---|
| master | 252/252 | 0 | 0 | 3.9e-6 | 1:212 2:40 | 3.9e-7 | 2.0e-7 | 0 | 0/0 |
| a | 252/252 | 0 | 0 | 7.8e-6 | 2:252 | 2.6e-7 | 1.2e0 | 0 | 0/0 |
| b | 252/252 | 0 | 0 | 7.8e-6 | 2:252 | 2.6e-7 | 1.2e0 | 492 | 0/0 |
| c t=1 | 252/252 | 0 | 0 | 7.8e-6 | 2:252 | 2.6e-7 | 2.3e-7 | 0 | 252/0 |
| c t=100 | 252/252 | 0 | 0 | 7.8e-6 | 2:252 | 2.6e-7 | 2.3e-7 | 0 | 252/0 |
| c t=1e4 | 252/252 | 0 | 0 | 7.8e-6 | 2:252 | 2.6e-7 | 2.3e-7 | 0 | 252/0 |
| d t=1 | 252/252 | 0 | 0 | 7.8e-6 | 2:252 | 2.6e-7 | 2.3e-7 | 212 | 252/0 |
| d t=100 | 252/252 | 0 | 0 | 7.8e-6 | 2:252 | 2.6e-7 | 2.3e-7 | 212 | 252/0 |
| e | 252/252 | 0 | 0 | 7.8e-6 | 2:252 | 2.6e-7 | 2.3e-7 | 216 | 208/4 |

### f64: 16 samples of one mode (constant, (-1)^k), window_len 4, max_terms 1..4, default start + 20 seeds

| candidate | right | wrong Ok | Err | worst error of the right | Lanczos rank:count | max defect Q | max defect P | 2nd passes | stops alpha/beta |
|---|---|---|---|---|---|---|---|---|---|
| master | 80/168 | 88 | 0 | 8.2e-15 | 1:16 2:144 4:8 | 9.7e-1 | 1.0e0 | 0 | 0/0 |
<!-- master fails at {"angle=0.00 max_terms=1": 1, "angle=0.00 max_terms=2": 1, "angle=0.00 max_terms=3": 1, "angle=0.00 max_terms=4": 1, "angle=3.14 max_terms=1": 21, "angle=3.14 max_terms=2": 21, "angle=3.14 max_terms=3": 21, "angle=3.14 max_terms=4": 21} -->
| a | 84/168 | 84 | 0 | 8.2e-15 | 2:168 | 5.6e-16 | 1.0e0 | 0 | 0/0 |
<!-- a fails at {"angle=3.14 max_terms=1": 21, "angle=3.14 max_terms=2": 21, "angle=3.14 max_terms=3": 21, "angle=3.14 max_terms=4": 21} -->
| b | 84/168 | 84 | 0 | 8.2e-15 | 2:168 | 5.6e-16 | 1.0e0 | 148 | 0/0 |
<!-- b fails at {"angle=3.14 max_terms=1": 21, "angle=3.14 max_terms=2": 21, "angle=3.14 max_terms=3": 21, "angle=3.14 max_terms=4": 21} -->
| c t=1 | 84/168 | 84 | 0 | 8.2e-15 | 2:168 | 5.6e-16 | 2.2e-16 | 0 | 168/0 |
<!-- c t=1 fails at {"angle=3.14 max_terms=1": 21, "angle=3.14 max_terms=2": 21, "angle=3.14 max_terms=3": 21, "angle=3.14 max_terms=4": 21} -->
| c t=100 | 84/168 | 84 | 0 | 8.2e-15 | 2:168 | 5.6e-16 | 2.2e-16 | 0 | 168/0 |
<!-- c t=100 fails at {"angle=3.14 max_terms=1": 21, "angle=3.14 max_terms=2": 21, "angle=3.14 max_terms=3": 21, "angle=3.14 max_terms=4": 21} -->
| c t=1e4 | 84/168 | 84 | 0 | 8.2e-15 | 2:168 | 5.6e-16 | 2.2e-16 | 0 | 168/0 |
<!-- c t=1e4 fails at {"angle=3.14 max_terms=1": 21, "angle=3.14 max_terms=2": 21, "angle=3.14 max_terms=3": 21, "angle=3.14 max_terms=4": 21} -->
| d t=1 | 84/168 | 84 | 0 | 8.2e-15 | 2:168 | 5.6e-16 | 2.2e-16 | 124 | 168/0 |
<!-- d t=1 fails at {"angle=3.14 max_terms=1": 21, "angle=3.14 max_terms=2": 21, "angle=3.14 max_terms=3": 21, "angle=3.14 max_terms=4": 21} -->
| d t=100 | 84/168 | 84 | 0 | 8.2e-15 | 2:168 | 5.6e-16 | 2.2e-16 | 124 | 168/0 |
<!-- d t=100 fails at {"angle=3.14 max_terms=1": 21, "angle=3.14 max_terms=2": 21, "angle=3.14 max_terms=3": 21, "angle=3.14 max_terms=4": 21} -->
| e | 84/168 | 84 | 0 | 8.2e-15 | 2:168 | 5.6e-16 | 2.2e-16 | 124 | 24/0 |
<!-- e fails at {"angle=3.14 max_terms=1": 21, "angle=3.14 max_terms=2": 21, "angle=3.14 max_terms=3": 21, "angle=3.14 max_terms=4": 21} -->

### c64: 16 samples of one mode (constant, (-1)^k, i^k), window_len 4, max_terms 1..4, default start + 20 seeds

| candidate | right | wrong Ok | Err | worst error of the right | Lanczos rank:count | max defect Q | max defect P | 2nd passes | stops alpha/beta |
|---|---|---|---|---|---|---|---|---|---|
| master | 252/252 | 0 | 0 | 8.7e-15 | 1:204 2:48 | 6.7e-16 | 3.3e-16 | 0 | 0/0 |
| a | 252/252 | 0 | 0 | 1.3e-14 | 2:252 | 5.6e-16 | 1.0e0 | 0 | 0/0 |
| b | 252/252 | 0 | 0 | 9.6e-15 | 2:252 | 5.6e-16 | 1.0e0 | 476 | 0/0 |
| c t=1 | 252/252 | 0 | 0 | 9.6e-15 | 2:252 | 5.6e-16 | 4.4e-16 | 0 | 252/0 |
| c t=100 | 252/252 | 0 | 0 | 9.6e-15 | 2:252 | 5.6e-16 | 4.4e-16 | 0 | 252/0 |
| c t=1e4 | 252/252 | 0 | 0 | 9.6e-15 | 2:252 | 5.6e-16 | 4.4e-16 | 0 | 252/0 |
| d t=1 | 252/252 | 0 | 0 | 9.6e-15 | 2:252 | 5.6e-16 | 4.4e-16 | 204 | 252/0 |
| d t=100 | 252/252 | 0 | 0 | 9.6e-15 | 2:252 | 5.6e-16 | 4.4e-16 | 204 | 252/0 |
| e | 252/252 | 0 | 0 | 9.6e-15 | 2:252 | 5.6e-16 | 4.4e-16 | 204 | 204/0 |

## 3. Fits without a breakdown

### f32: 92 fits without a breakdown (two starting vectors each) against master

| candidate | bit-identical | differing | worst error / error of master | 2nd passes | stops alpha/beta | fits that differ (error master -> candidate, rank) |
|---|---|---|---|---|---|---|
| a | 11 | 81 | inf | 0 | 0/0 | sinc N=256: 6.3e-6 -> 4.4e-6, rank 8 -> 8; sinc N=256 (seed): 4.5e-6 -> 6.5e-6, rank 8 -> 8; sinc N=256 capped: 6.3e-6 -> 4.4e-6, rank 8 -> 8; sinc N=256 capped (seed): 4.5e-6 -> 6.5e-6, rank 8 -> 8; sinc N=512: 4.0e-6 -> 1.0e-5, rank 12 -> 12; sinc N=512 (seed): 1.4e-6 -> 1.3e-6, rank 12 -> 12; sinc N=512 capped: 1.7e-5 -> 1.3e-6, rank 12 -> 12; sinc N=512 capped (seed): 1.2e-5 -> 1.7e-6, rank 12 -> 12; sinc N=1024: 6.3e-6 -> 2.7e-6, rank 14 -> 14; sinc N=1024 (seed): 9.1e-6 -> 3.3e-6, rank 14 -> 14; sinc N=1024 capped: 1.8e-5 -> 1.8e-5, rank 14 -> 14; sinc N=1024 capped (seed): 1.9e-5 -> 2.0e-5, rank 14 -> 14; sinc N=2048: 1.2e-6 -> 5.5e-6, rank 16 -> 16; sinc N=2048 (seed): 6.0e-6 -> 4.5e-6, rank 16 -> 16; sinc N=2048 capped: 9.0e-5 -> 9.1e-5, rank 15 -> 15; sinc N=2048 capped (seed): 9.4e-5 -> 9.7e-5, rank 15 -> 15; sinc N=4096: 6.1e-6 -> 1.3e-6, rank 18 -> 18; sinc N=4096 (seed): 2.1e-6 -> 8.6e-7, rank 18 -> 18; sinc N=4096 capped: 2.6e-4 -> 2.6e-4, rank 15 -> 15; sinc N=4096 capped (seed): 2.5e-4 -> 2.6e-4, rank 15 -> 15; gaussian 1e-6/1e-3: 1.8e-4 -> 1.8e-4, rank 5 -> 5; gaussian 1e-6/1e-3 (seed): 1.8e-4 -> 1.7e-4, rank 5 -> 5; 1/(1+x) 1e-6/1e-3: 7.1e-4 -> 7.0e-4, rank 5 -> 5; 1/(1+x) 1e-6/1e-3 (seed): 7.2e-4 -> 7.2e-4, rank 5 -> 5; gaussian tight: 1.7e-6 -> 5.4e-4, rank 8 -> 8; gaussian tight (seed): 2.9e-6 -> 3.8e-4, rank 8 -> 8; 1/(1+x) tight: 1.0e-6 -> 2.2e-6, rank 9 -> 9; 1/(1+x) tight (seed): 1.6e-6 -> 2.5e-6, rank 9 -> 9; 4 modes N=200 L=100 M=10: 1.7e-5 -> 1.3e-5, rank 5 -> 5; 4 modes N=200 L=100 M=10 (seed): 7.8e-6 -> 2.6e-5, rank 5 -> 5; 4 modes N=200 L=100 M=10 eps=1e-17: 2.9e-3 -> 4.2e-7, rank 15 -> 15; 4 modes N=200 L=100 M=10 eps=1e-17 (seed): 5.8e-6 -> 9.2e-7, rank 15 -> 15; 4 modes + noise 1e-3 N=200 L=100 M=10: 3.0e-4 -> 3.0e-4, rank 15 -> 15; 4 modes + noise 1e-3 N=200 L=100 M=10 (seed): 3.2e-4 -> 3.2e-4, rank 15 -> 15; 4 modes N=64 L=32 M=8: 1.3e-6 -> 2.8e-6, rank 5 -> 5; 4 modes N=64 L=32 M=8 (seed): 2.3e-6 -> 2.1e-6, rank 5 -> 5; 4 modes N=64 L=32 M=8 eps=1e-17: 1.4e-4 -> 6.3e-7, rank 13 -> 13; 4 modes N=64 L=32 M=8 eps=1e-17 (seed): 3.5e-4 -> 6.7e-7, rank 13 -> 13; 4 modes + noise 1e-3 N=64 L=32 M=8: 3.4e-4 -> 3.4e-4, rank 13 -> 13; 4 modes + noise 1e-3 N=64 L=32 M=8 (seed): 3.7e-4 -> 3.7e-4, rank 13 -> 13; 4 modes N=32 L=16 M=6: 7.4e-5 -> 7.4e-5, rank 4 -> 4; 4 modes N=32 L=16 M=6 (seed): 5.6e-5 -> 5.7e-5, rank 4 -> 4; 4 modes N=32 L=16 M=6 eps=1e-17: 4.4e-4 -> 3.6e-7, rank 11 -> 11; 4 modes N=32 L=16 M=6 eps=1e-17 (seed): 1.4e-3 -> 2.1e-7, rank 11 -> 11; 4 modes + noise 1e-3 N=32 L=16 M=6: 2.6e-4 -> 2.6e-4, rank 11 -> 11; 4 modes + noise 1e-3 N=32 L=16 M=6 (seed): 2.6e-4 -> 2.6e-4, rank 11 -> 11; 4 modes N=32 L=4 M=4: 1.4e-4 -> 1.4e-4, rank 4 -> 4; 4 modes N=32 L=4 M=4 (seed): 1.3e-4 -> 1.3e-4, rank 4 -> 4; 4 modes N=32 L=4 M=4 eps=1e-17: 1.4e-4 -> 1.4e-4, rank 4 -> 4; 4 modes N=32 L=4 M=4 eps=1e-17 (seed): 1.3e-4 -> 1.3e-4, rank 4 -> 4; 4 modes + noise 1e-3 N=32 L=4 M=4: 3.1e-3 -> 3.1e-3, rank 4 -> 4; 4 modes + noise 1e-3 N=32 L=4 M=4 (seed): 3.1e-3 -> 3.1e-3, rank 4 -> 4; 4 modes N=32 L=5 M=4: 1.3e-4 -> 1.3e-4, rank 4 -> 4; 4 modes N=32 L=5 M=4 (seed): 1.2e-4 -> 1.2e-4, rank 4 -> 4; 4 modes N=32 L=5 M=4 eps=1e-17: 4.0e-7 -> 2.2e-7, rank 5 -> 5; 4 modes N=32 L=5 M=4 eps=1e-17 (seed): 1.3e-7 -> 3.9e-7, rank 5 -> 5; 4 modes + noise 1e-3 N=32 L=5 M=4: 8.3e-4 -> 8.3e-4, rank 5 -> 5; 4 modes + noise 1e-3 N=32 L=5 M=4 (seed): 8.3e-4 -> 8.3e-4, rank 5 -> 5; 4 modes N=32 L=28 M=5: 1.5e-4 -> 1.4e-4, rank 4 -> 4; 4 modes N=32 L=28 M=5 (seed): 1.4e-4 -> 1.5e-4, rank 4 -> 4; 4 modes N=32 L=28 M=5 eps=1e-17: 5.4e-5 -> 1.5e-4, rank 4 -> 4; 4 modes N=32 L=28 M=5 eps=1e-17 (seed): 7.7e-5 -> 4.0e-5, rank 4 -> 4; 4 modes + noise 1e-3 N=32 L=28 M=5 (seed): 6.0e-1 -> NaN, rank 5 -> 5; 4 modes N=16 L=8 M=6: 1.5e-5 -> 8.7e-5, rank 4 -> 4; 4 modes N=16 L=8 M=6 (seed): 4.3e-6 -> 4.6e-6, rank 4 -> 4; 4 modes N=16 L=8 M=6 eps=1e-17: 7.8e-4 -> 2.8e-7, rank 8 -> 8; 4 modes N=16 L=8 M=6 eps=1e-17 (seed): 1.2e-5 -> 2.6e-7, rank 8 -> 8; 4 modes + noise 1e-3 N=16 L=8 M=6: 5.2e-3 -> 5.2e-3, rank 6 -> 6; 4 modes + noise 1e-3 N=16 L=8 M=6 (seed): 2.4e-4 -> 2.4e-4, rank 5 -> 5; 4 modes N=63 L=31 M=6: 5.8e-7 -> 1.7e-6, rank 5 -> 5; 4 modes N=63 L=31 M=6 (seed): 3.4e-7 -> 7.8e-7, rank 5 -> 5; 4 modes N=63 L=31 M=6 eps=1e-17: 3.9e-7 -> 1.7e-7, rank 11 -> 11; 4 modes N=63 L=31 M=6 eps=1e-17 (seed): 9.3e-7 -> 5.4e-7, rank 11 -> 11; 4 modes + noise 1e-3 N=63 L=31 M=6: 3.5e-4 -> 3.5e-4, rank 11 -> 11; 4 modes + noise 1e-3 N=63 L=31 M=6 (seed): 3.2e-4 -> 3.2e-4, rank 11 -> 11; 4 modes N=100 L=50 M=6: 1.5e-6 -> 1.8e-6, rank 5 -> 5; 4 modes N=100 L=50 M=6 (seed): 2.8e-5 -> 4.1e-6, rank 5 -> 5; 4 modes N=100 L=50 M=6 eps=1e-17: 2.9e-4 -> 5.0e-7, rank 11 -> 11; 4 modes N=100 L=50 M=6 eps=1e-17 (seed): 3.3e-7 -> 5.1e-7, rank 11 -> 11; 4 modes + noise 1e-3 N=100 L=50 M=6: 2.9e-4 -> 2.9e-4, rank 11 -> 11; 4 modes + noise 1e-3 N=100 L=50 M=6 (seed): 3.1e-4 -> 3.0e-4, rank 11 -> 11 |
| b | 80 | 12 | 2.23 | 143 | 0/0 | 4 modes N=200 L=100 M=10 eps=1e-17: 2.9e-3 -> 8.8e-7, rank 15 -> 15; 4 modes N=200 L=100 M=10 eps=1e-17 (seed): 5.8e-6 -> 6.7e-7, rank 15 -> 15; 4 modes N=64 L=32 M=8 eps=1e-17: 1.4e-4 -> 4.2e-7, rank 13 -> 13; 4 modes N=64 L=32 M=8 eps=1e-17 (seed): 3.5e-4 -> 6.0e-7, rank 13 -> 13; 4 modes N=32 L=16 M=6 eps=1e-17: 4.4e-4 -> 4.5e-7, rank 11 -> 11; 4 modes N=32 L=16 M=6 eps=1e-17 (seed): 1.4e-3 -> 2.9e-7, rank 11 -> 11; 4 modes N=16 L=8 M=6 eps=1e-17: 7.8e-4 -> 1.9e-7, rank 8 -> 8; 4 modes N=16 L=8 M=6 eps=1e-17 (seed): 1.2e-5 -> 2.8e-7, rank 8 -> 8; 4 modes N=63 L=31 M=6 eps=1e-17: 3.9e-7 -> 8.7e-7, rank 11 -> 11; 4 modes N=63 L=31 M=6 eps=1e-17 (seed): 9.3e-7 -> 2.8e-7, rank 11 -> 11; 4 modes N=100 L=50 M=6 eps=1e-17: 2.9e-4 -> 3.6e-7, rank 11 -> 11; 4 modes N=100 L=50 M=6 eps=1e-17 (seed): 3.3e-7 -> 5.3e-7, rank 11 -> 11 |
| c t=1 | 78 | 14 | 2.03 | 0 | 8/35 | 4 modes N=200 L=100 M=10 eps=1e-17: 2.9e-3 -> 4.0e-7, rank 15 -> 5; 4 modes N=200 L=100 M=10 eps=1e-17 (seed): 5.8e-6 -> 2.0e-7, rank 15 -> 5; 4 modes N=64 L=32 M=8 eps=1e-17: 1.4e-4 -> 2.9e-7, rank 13 -> 5; 4 modes N=64 L=32 M=8 eps=1e-17 (seed): 3.5e-4 -> 4.0e-7, rank 13 -> 5; 4 modes N=32 L=16 M=6 eps=1e-17: 4.4e-4 -> 4.8e-7, rank 11 -> 5; 4 modes N=32 L=16 M=6 eps=1e-17 (seed): 1.4e-3 -> 7.5e-7, rank 11 -> 5; 4 modes N=32 L=28 M=5 eps=1e-17: 5.4e-5 -> 2.9e-5, rank 4 -> 4; 4 modes N=32 L=28 M=5 eps=1e-17 (seed): 7.7e-5 -> 1.6e-4, rank 4 -> 4; 4 modes N=16 L=8 M=6 eps=1e-17: 7.8e-4 -> 5.5e-7, rank 8 -> 5; 4 modes N=16 L=8 M=6 eps=1e-17 (seed): 1.2e-5 -> 4.8e-7, rank 8 -> 5; 4 modes N=63 L=31 M=6 eps=1e-17: 3.9e-7 -> 4.9e-7, rank 11 -> 5; 4 modes N=63 L=31 M=6 eps=1e-17 (seed): 9.3e-7 -> 1.6e-7, rank 11 -> 5; 4 modes N=100 L=50 M=6 eps=1e-17: 2.9e-4 -> 4.6e-7, rank 11 -> 5; 4 modes N=100 L=50 M=6 eps=1e-17 (seed): 3.3e-7 -> 1.5e-7, rank 11 -> 5 |
| c t=100 | 54 | 38 | 929.04 | 0 | 56/12 | sinc N=512: 4.0e-6 -> 1.5e-5, rank 12 -> 10; sinc N=512 (seed): 1.4e-6 -> 4.6e-5, rank 12 -> 9; sinc N=512 capped: 1.7e-5 -> 1.5e-5, rank 12 -> 10; sinc N=512 capped (seed): 1.2e-5 -> 4.6e-5, rank 12 -> 9; sinc N=1024: 6.3e-6 -> 6.8e-6, rank 14 -> 12; sinc N=1024 (seed): 9.1e-6 -> 5.0e-6, rank 14 -> 12; sinc N=1024 capped: 1.8e-5 -> 1.8e-5, rank 14 -> 12; sinc N=1024 capped (seed): 1.9e-5 -> 2.1e-5, rank 14 -> 12; sinc N=2048: 1.2e-6 -> 8.6e-6, rank 16 -> 13; sinc N=2048 (seed): 6.0e-6 -> 9.9e-6, rank 16 -> 13; sinc N=2048 capped: 9.0e-5 -> 9.2e-5, rank 15 -> 13; sinc N=2048 capped (seed): 9.4e-5 -> 9.2e-5, rank 15 -> 13; sinc N=4096: 6.1e-6 -> 4.0e-6, rank 18 -> 15; sinc N=4096 (seed): 2.1e-6 -> 8.1e-6, rank 18 -> 15; sinc N=4096 capped (seed): 2.5e-4 -> 2.6e-4, rank 15 -> 15; gaussian tight: 1.7e-6 -> 1.9e-5, rank 8 -> 6; gaussian tight (seed): 2.9e-6 -> 2.6e-5, rank 8 -> 6; 1/(1+x) tight: 1.0e-6 -> 2.0e-5, rank 9 -> 7; 1/(1+x) tight (seed): 1.6e-6 -> 3.1e-6, rank 9 -> 8; 4 modes N=200 L=100 M=10 eps=1e-17: 2.9e-3 -> 4.0e-7, rank 15 -> 5; 4 modes N=200 L=100 M=10 eps=1e-17 (seed): 5.8e-6 -> 2.0e-7, rank 15 -> 5; 4 modes N=64 L=32 M=8 (seed): 2.3e-6 -> 3.0e-4, rank 5 -> 4; 4 modes N=64 L=32 M=8 eps=1e-17: 1.4e-4 -> 2.9e-7, rank 13 -> 5; 4 modes N=64 L=32 M=8 eps=1e-17 (seed): 3.5e-4 -> 3.0e-4, rank 13 -> 4; 4 modes N=32 L=16 M=6 eps=1e-17: 4.4e-4 -> 4.8e-7, rank 11 -> 5; 4 modes N=32 L=16 M=6 eps=1e-17 (seed): 1.4e-3 -> 7.5e-7, rank 11 -> 5; 4 modes N=32 L=5 M=4 eps=1e-17: 4.0e-7 -> 1.3e-4, rank 5 -> 4; 4 modes N=32 L=5 M=4 eps=1e-17 (seed): 1.3e-7 -> 1.2e-4, rank 5 -> 4; 4 modes N=32 L=28 M=5 eps=1e-17: 5.4e-5 -> 1.5e-4, rank 4 -> 4; 4 modes N=32 L=28 M=5 eps=1e-17 (seed): 7.7e-5 -> 1.4e-4, rank 4 -> 4; 4 modes + noise 1e-3 N=32 L=28 M=5 (seed): 6.0e-1 -> 7.1e-4, rank 5 -> 4; 4 modes N=16 L=8 M=6 eps=1e-17: 7.8e-4 -> 2.6e-6, rank 8 -> 4; 4 modes N=16 L=8 M=6 eps=1e-17 (seed): 1.2e-5 -> 4.0e-6, rank 8 -> 4; 4 modes N=63 L=31 M=6 (seed): 3.4e-7 -> 3.0e-4, rank 5 -> 4; 4 modes N=63 L=31 M=6 eps=1e-17: 3.9e-7 -> 4.9e-7, rank 11 -> 5; 4 modes N=63 L=31 M=6 eps=1e-17 (seed): 9.3e-7 -> 3.0e-4, rank 11 -> 4; 4 modes N=100 L=50 M=6 eps=1e-17: 2.9e-4 -> 4.6e-7, rank 11 -> 5; 4 modes N=100 L=50 M=6 eps=1e-17 (seed): 3.3e-7 -> 1.5e-7, rank 11 -> 5 |
| c t=1e4 | 15 | 77 | inf | 0 | 66/26 | sinc N=256: 6.3e-6 -> 1.5e-3, rank 8 -> 6; sinc N=256 (seed): 4.5e-6 -> 1.6e-3, rank 8 -> 6; sinc N=256 capped: 6.3e-6 -> 1.5e-3, rank 8 -> 6; sinc N=256 capped (seed): 4.5e-6 -> 1.6e-3, rank 8 -> 6; sinc N=512: 4.0e-6 -> 1.3e-3, rank 12 -> 7; sinc N=512 (seed): 1.4e-6 -> 1.1e-3, rank 12 -> 7; sinc N=512 capped: 1.7e-5 -> 1.3e-3, rank 12 -> 7; sinc N=512 capped (seed): 1.2e-5 -> 1.1e-3, rank 12 -> 7; sinc N=1024: 6.3e-6 -> 8.1e-4, rank 14 -> 8; sinc N=1024 (seed): 9.1e-6 -> 1.7e-4, rank 14 -> 9; sinc N=1024 capped: 1.8e-5 -> 8.1e-4, rank 14 -> 8; sinc N=1024 capped (seed): 1.9e-5 -> 1.7e-4, rank 14 -> 9; sinc N=2048: 1.2e-6 -> 6.7e-4, rank 16 -> 9; sinc N=2048 (seed): 6.0e-6 -> 5.9e-4, rank 16 -> 9; sinc N=2048 capped: 9.0e-5 -> 6.7e-4, rank 15 -> 9; sinc N=2048 capped (seed): 9.4e-5 -> 5.9e-4, rank 15 -> 9; sinc N=4096: 6.1e-6 -> 2.8e-4, rank 18 -> 11; sinc N=4096 (seed): 2.1e-6 -> 1.4e-3, rank 18 -> 9; sinc N=4096 capped: 2.6e-4 -> 2.8e-4, rank 15 -> 11; sinc N=4096 capped (seed): 2.5e-4 -> 1.4e-3, rank 15 -> 9; gaussian 1e-6/1e-3 (seed): 1.8e-4 -> 1.5e-3, rank 5 -> 4; gaussian tight: 1.7e-6 -> 1.8e-4, rank 8 -> 5; gaussian tight (seed): 2.9e-6 -> 1.5e-3, rank 8 -> 4; 1/(1+x) tight: 1.0e-6 -> 7.0e-4, rank 9 -> 5; 1/(1+x) tight (seed): 1.6e-6 -> 7.2e-4, rank 9 -> 5; 4 modes N=200 L=100 M=10: 1.7e-5 -> 3.2e-4, rank 5 -> 4; 4 modes N=200 L=100 M=10 (seed): 7.8e-6 -> 3.1e-4, rank 5 -> 4; 4 modes N=200 L=100 M=10 eps=1e-17: 2.9e-3 -> 3.2e-4, rank 15 -> 4; 4 modes N=200 L=100 M=10 eps=1e-17 (seed): 5.8e-6 -> 3.1e-4, rank 15 -> 4; 4 modes + noise 1e-3 N=200 L=100 M=10: 3.0e-4 -> 4.7e-4, rank 15 -> 4; 4 modes + noise 1e-3 N=200 L=100 M=10 (seed): 3.2e-4 -> 4.7e-4, rank 15 -> 4; 4 modes N=64 L=32 M=8: 1.3e-6 -> 3.2e-4, rank 5 -> 4; 4 modes N=64 L=32 M=8 (seed): 2.3e-6 -> 3.0e-4, rank 5 -> 4; 4 modes N=64 L=32 M=8 eps=1e-17: 1.4e-4 -> 3.2e-4, rank 13 -> 4; 4 modes N=64 L=32 M=8 eps=1e-17 (seed): 3.5e-4 -> 3.0e-4, rank 13 -> 4; 4 modes + noise 1e-3 N=64 L=32 M=8: 3.4e-4 -> 4.2e-4, rank 13 -> 4; 4 modes + noise 1e-3 N=64 L=32 M=8 (seed): 3.7e-4 -> 4.2e-4, rank 13 -> 4; 4 modes N=32 L=16 M=6 eps=1e-17: 4.4e-4 -> 7.4e-5, rank 11 -> 4; 4 modes N=32 L=16 M=6 eps=1e-17 (seed): 1.4e-3 -> 5.7e-5, rank 11 -> 4; 4 modes + noise 1e-3 N=32 L=16 M=6: 2.6e-4 -> 3.1e-4, rank 11 -> 4; 4 modes + noise 1e-3 N=32 L=16 M=6 (seed): 2.6e-4 -> 2.9e-4, rank 11 -> 4; 4 modes N=32 L=4 M=4: 1.4e-4 -> 7.7e-3, rank 4 -> 3; 4 modes N=32 L=4 M=4 (seed): 1.3e-4 -> 7.6e-3, rank 4 -> 3; 4 modes N=32 L=4 M=4 eps=1e-17: 1.4e-4 -> 7.7e-3, rank 4 -> 3; 4 modes N=32 L=4 M=4 eps=1e-17 (seed): 1.3e-4 -> 7.6e-3, rank 4 -> 3; 4 modes + noise 1e-3 N=32 L=4 M=4: 3.1e-3 -> 7.7e-3, rank 4 -> 3; 4 modes + noise 1e-3 N=32 L=4 M=4 (seed): 3.1e-3 -> 7.7e-3, rank 4 -> 3; 4 modes N=32 L=5 M=4: 1.3e-4 -> 7.0e-3, rank 4 -> 3; 4 modes N=32 L=5 M=4 (seed): 1.2e-4 -> 6.9e-3, rank 4 -> 3; 4 modes N=32 L=5 M=4 eps=1e-17: 4.0e-7 -> 7.0e-3, rank 5 -> 3; 4 modes N=32 L=5 M=4 eps=1e-17 (seed): 1.3e-7 -> 6.9e-3, rank 5 -> 3; 4 modes + noise 1e-3 N=32 L=5 M=4: 8.3e-4 -> 7.1e-3, rank 5 -> 3; 4 modes + noise 1e-3 N=32 L=5 M=4 (seed): 8.3e-4 -> 7.0e-3, rank 5 -> 3; 4 modes N=32 L=28 M=5: 1.5e-4 -> 6.9e-3, rank 4 -> 3; 4 modes N=32 L=28 M=5 (seed): 1.4e-4 -> 7.6e-3, rank 4 -> 3; 4 modes N=32 L=28 M=5 eps=1e-17: 5.4e-5 -> 6.9e-3, rank 4 -> 3; 4 modes N=32 L=28 M=5 eps=1e-17 (seed): 7.7e-5 -> 7.6e-3, rank 4 -> 3; 4 modes + noise 1e-3 N=32 L=28 M=5: NaN -> 7.0e-3, rank 5 -> 3; 4 modes + noise 1e-3 N=32 L=28 M=5 (seed): 6.0e-1 -> 7.6e-3, rank 5 -> 3; 4 modes N=16 L=8 M=6: 1.5e-5 -> 1.3e-3, rank 4 -> 3; 4 modes N=16 L=8 M=6 (seed): 4.3e-6 -> 1.3e-3, rank 4 -> 3; 4 modes N=16 L=8 M=6 eps=1e-17: 7.8e-4 -> 1.3e-3, rank 8 -> 3; 4 modes N=16 L=8 M=6 eps=1e-17 (seed): 1.2e-5 -> 1.3e-3, rank 8 -> 3; 4 modes + noise 1e-3 N=16 L=8 M=6: 5.2e-3 -> 1.5e-3, rank 6 -> 3; 4 modes + noise 1e-3 N=16 L=8 M=6 (seed): 2.4e-4 -> 1.2e-3, rank 5 -> 3; 4 modes N=63 L=31 M=6: 5.8e-7 -> 3.1e-4, rank 5 -> 4; 4 modes N=63 L=31 M=6 (seed): 3.4e-7 -> 3.0e-4, rank 5 -> 4; 4 modes N=63 L=31 M=6 eps=1e-17: 3.9e-7 -> 3.1e-4, rank 11 -> 4; 4 modes N=63 L=31 M=6 eps=1e-17 (seed): 9.3e-7 -> 3.0e-4, rank 11 -> 4; 4 modes + noise 1e-3 N=63 L=31 M=6: 3.5e-4 -> 4.2e-4, rank 11 -> 4; 4 modes + noise 1e-3 N=63 L=31 M=6 (seed): 3.2e-4 -> 4.2e-4, rank 11 -> 4; 4 modes N=100 L=50 M=6: 1.5e-6 -> 3.0e-4, rank 5 -> 4; 4 modes N=100 L=50 M=6 (seed): 2.8e-5 -> 2.9e-4, rank 5 -> 4; 4 modes N=100 L=50 M=6 eps=1e-17: 2.9e-4 -> 3.0e-4, rank 11 -> 4; 4 modes N=100 L=50 M=6 eps=1e-17 (seed): 3.3e-7 -> 2.9e-4, rank 11 -> 4; 4 modes + noise 1e-3 N=100 L=50 M=6: 2.9e-4 -> 4.4e-4, rank 11 -> 4; 4 modes + noise 1e-3 N=100 L=50 M=6 (seed): 3.1e-4 -> 4.4e-4, rank 11 -> 4 |
| d t=1 | 78 | 14 | 2.03 | 23 | 8/35 | 4 modes N=200 L=100 M=10 eps=1e-17: 2.9e-3 -> 4.0e-7, rank 15 -> 5; 4 modes N=200 L=100 M=10 eps=1e-17 (seed): 5.8e-6 -> 2.0e-7, rank 15 -> 5; 4 modes N=64 L=32 M=8 eps=1e-17: 1.4e-4 -> 2.9e-7, rank 13 -> 5; 4 modes N=64 L=32 M=8 eps=1e-17 (seed): 3.5e-4 -> 4.0e-7, rank 13 -> 5; 4 modes N=32 L=16 M=6 eps=1e-17: 4.4e-4 -> 4.8e-7, rank 11 -> 5; 4 modes N=32 L=16 M=6 eps=1e-17 (seed): 1.4e-3 -> 7.5e-7, rank 11 -> 5; 4 modes N=32 L=28 M=5 eps=1e-17: 5.4e-5 -> 2.9e-5, rank 4 -> 4; 4 modes N=32 L=28 M=5 eps=1e-17 (seed): 7.7e-5 -> 1.6e-4, rank 4 -> 4; 4 modes N=16 L=8 M=6 eps=1e-17: 7.8e-4 -> 5.5e-7, rank 8 -> 5; 4 modes N=16 L=8 M=6 eps=1e-17 (seed): 1.2e-5 -> 4.8e-7, rank 8 -> 5; 4 modes N=63 L=31 M=6 eps=1e-17: 3.9e-7 -> 4.9e-7, rank 11 -> 5; 4 modes N=63 L=31 M=6 eps=1e-17 (seed): 9.3e-7 -> 1.6e-7, rank 11 -> 5; 4 modes N=100 L=50 M=6 eps=1e-17: 2.9e-4 -> 4.6e-7, rank 11 -> 5; 4 modes N=100 L=50 M=6 eps=1e-17 (seed): 3.3e-7 -> 1.5e-7, rank 11 -> 5 |
| d t=100 | 54 | 38 | 929.04 | 6 | 56/12 | sinc N=512: 4.0e-6 -> 1.5e-5, rank 12 -> 10; sinc N=512 (seed): 1.4e-6 -> 4.6e-5, rank 12 -> 9; sinc N=512 capped: 1.7e-5 -> 1.5e-5, rank 12 -> 10; sinc N=512 capped (seed): 1.2e-5 -> 4.6e-5, rank 12 -> 9; sinc N=1024: 6.3e-6 -> 6.8e-6, rank 14 -> 12; sinc N=1024 (seed): 9.1e-6 -> 5.0e-6, rank 14 -> 12; sinc N=1024 capped: 1.8e-5 -> 1.8e-5, rank 14 -> 12; sinc N=1024 capped (seed): 1.9e-5 -> 2.1e-5, rank 14 -> 12; sinc N=2048: 1.2e-6 -> 8.6e-6, rank 16 -> 13; sinc N=2048 (seed): 6.0e-6 -> 9.9e-6, rank 16 -> 13; sinc N=2048 capped: 9.0e-5 -> 9.2e-5, rank 15 -> 13; sinc N=2048 capped (seed): 9.4e-5 -> 9.2e-5, rank 15 -> 13; sinc N=4096: 6.1e-6 -> 4.0e-6, rank 18 -> 15; sinc N=4096 (seed): 2.1e-6 -> 8.1e-6, rank 18 -> 15; sinc N=4096 capped (seed): 2.5e-4 -> 2.6e-4, rank 15 -> 15; gaussian tight: 1.7e-6 -> 1.9e-5, rank 8 -> 6; gaussian tight (seed): 2.9e-6 -> 2.6e-5, rank 8 -> 6; 1/(1+x) tight: 1.0e-6 -> 2.0e-5, rank 9 -> 7; 1/(1+x) tight (seed): 1.6e-6 -> 3.1e-6, rank 9 -> 8; 4 modes N=200 L=100 M=10 eps=1e-17: 2.9e-3 -> 4.0e-7, rank 15 -> 5; 4 modes N=200 L=100 M=10 eps=1e-17 (seed): 5.8e-6 -> 2.0e-7, rank 15 -> 5; 4 modes N=64 L=32 M=8 (seed): 2.3e-6 -> 3.0e-4, rank 5 -> 4; 4 modes N=64 L=32 M=8 eps=1e-17: 1.4e-4 -> 2.9e-7, rank 13 -> 5; 4 modes N=64 L=32 M=8 eps=1e-17 (seed): 3.5e-4 -> 3.0e-4, rank 13 -> 4; 4 modes N=32 L=16 M=6 eps=1e-17: 4.4e-4 -> 4.8e-7, rank 11 -> 5; 4 modes N=32 L=16 M=6 eps=1e-17 (seed): 1.4e-3 -> 7.5e-7, rank 11 -> 5; 4 modes N=32 L=5 M=4 eps=1e-17: 4.0e-7 -> 1.3e-4, rank 5 -> 4; 4 modes N=32 L=5 M=4 eps=1e-17 (seed): 1.3e-7 -> 1.2e-4, rank 5 -> 4; 4 modes N=32 L=28 M=5 eps=1e-17: 5.4e-5 -> 1.5e-4, rank 4 -> 4; 4 modes N=32 L=28 M=5 eps=1e-17 (seed): 7.7e-5 -> 1.4e-4, rank 4 -> 4; 4 modes + noise 1e-3 N=32 L=28 M=5 (seed): 6.0e-1 -> 7.1e-4, rank 5 -> 4; 4 modes N=16 L=8 M=6 eps=1e-17: 7.8e-4 -> 2.6e-6, rank 8 -> 4; 4 modes N=16 L=8 M=6 eps=1e-17 (seed): 1.2e-5 -> 4.0e-6, rank 8 -> 4; 4 modes N=63 L=31 M=6 (seed): 3.4e-7 -> 3.0e-4, rank 5 -> 4; 4 modes N=63 L=31 M=6 eps=1e-17: 3.9e-7 -> 4.9e-7, rank 11 -> 5; 4 modes N=63 L=31 M=6 eps=1e-17 (seed): 9.3e-7 -> 3.0e-4, rank 11 -> 4; 4 modes N=100 L=50 M=6 eps=1e-17: 2.9e-4 -> 4.6e-7, rank 11 -> 5; 4 modes N=100 L=50 M=6 eps=1e-17 (seed): 3.3e-7 -> 1.5e-7, rank 11 -> 5 |
| e | 80 | 12 | 2.23 | 143 | 0/0 | 4 modes N=200 L=100 M=10 eps=1e-17: 2.9e-3 -> 8.8e-7, rank 15 -> 15; 4 modes N=200 L=100 M=10 eps=1e-17 (seed): 5.8e-6 -> 6.7e-7, rank 15 -> 15; 4 modes N=64 L=32 M=8 eps=1e-17: 1.4e-4 -> 4.2e-7, rank 13 -> 13; 4 modes N=64 L=32 M=8 eps=1e-17 (seed): 3.5e-4 -> 6.0e-7, rank 13 -> 13; 4 modes N=32 L=16 M=6 eps=1e-17: 4.4e-4 -> 4.5e-7, rank 11 -> 11; 4 modes N=32 L=16 M=6 eps=1e-17 (seed): 1.4e-3 -> 2.9e-7, rank 11 -> 11; 4 modes N=16 L=8 M=6 eps=1e-17: 7.8e-4 -> 1.9e-7, rank 8 -> 8; 4 modes N=16 L=8 M=6 eps=1e-17 (seed): 1.2e-5 -> 2.8e-7, rank 8 -> 8; 4 modes N=63 L=31 M=6 eps=1e-17: 3.9e-7 -> 8.7e-7, rank 11 -> 11; 4 modes N=63 L=31 M=6 eps=1e-17 (seed): 9.3e-7 -> 2.8e-7, rank 11 -> 11; 4 modes N=100 L=50 M=6 eps=1e-17: 2.9e-4 -> 3.6e-7, rank 11 -> 11; 4 modes N=100 L=50 M=6 eps=1e-17 (seed): 3.3e-7 -> 5.3e-7, rank 11 -> 11 |

Master on these fits (default start): 
<!-- sinc N=256: error 6.3e-6, rank 8, defect Q 2.6e-7 -->
<!-- sinc N=256 capped: error 6.3e-6, rank 8, defect Q 2.6e-7 -->
<!-- sinc N=512: error 4.0e-6, rank 12, defect Q 7.6e-7 -->
<!-- sinc N=512 capped: error 1.7e-5, rank 12, defect Q 7.6e-7 -->
<!-- sinc N=1024: error 6.3e-6, rank 14, defect Q 1.0e-6 -->
<!-- sinc N=1024 capped: error 1.8e-5, rank 14, defect Q 1.0e-6 -->
<!-- sinc N=2048: error 1.2e-6, rank 16, defect Q 1.2e-6 -->
<!-- sinc N=2048 capped: error 9.0e-5, rank 15, defect Q 1.2e-6 -->
<!-- sinc N=4096: error 6.1e-6, rank 18, defect Q 1.8e-6 -->
<!-- sinc N=4096 capped: error 2.6e-4, rank 15, defect Q 1.8e-6 -->
<!-- gaussian 1e-6/1e-3: error 1.8e-4, rank 5, defect Q 2.9e-7 -->
<!-- 1/(1+x) 1e-6/1e-3: error 7.1e-4, rank 5, defect Q 4.5e-7 -->
<!-- gaussian tight: error 1.7e-6, rank 8, defect Q 2.9e-7 -->
<!-- 1/(1+x) tight: error 1.0e-6, rank 9, defect Q 4.5e-7 -->
<!-- 4 modes N=200 L=100 M=10: error 1.7e-5, rank 5, defect Q 6.7e-7 -->
<!-- 4 modes N=200 L=100 M=10 eps=1e-17: error 2.9e-3, rank 15, defect Q 1.0e0 -->
<!-- 4 modes + noise 1e-3 N=200 L=100 M=10: error 3.0e-4, rank 15, defect Q 7.5e-7 -->
<!-- 4 modes N=64 L=32 M=8: error 1.3e-6, rank 5, defect Q 3.2e-7 -->
<!-- 4 modes N=64 L=32 M=8 eps=1e-17: error 1.4e-4, rank 13, defect Q 1.0e0 -->
<!-- 4 modes + noise 1e-3 N=64 L=32 M=8: error 3.4e-4, rank 13, defect Q 2.5e-7 -->
<!-- 4 modes N=32 L=16 M=6: error 7.4e-5, rank 4, defect Q 2.1e-7 -->
<!-- 4 modes N=32 L=16 M=6 eps=1e-17: error 4.4e-4, rank 11, defect Q 9.8e-1 -->
<!-- 4 modes + noise 1e-3 N=32 L=16 M=6: error 2.6e-4, rank 11, defect Q 1.3e-7 -->
<!-- 4 modes N=32 L=4 M=4: error 1.4e-4, rank 4, defect Q 9.0e-8 -->
<!-- 4 modes N=32 L=4 M=4 eps=1e-17: error 1.4e-4, rank 4, defect Q 9.0e-8 -->
<!-- 4 modes + noise 1e-3 N=32 L=4 M=4: error 3.1e-3, rank 4, defect Q 1.3e-7 -->
<!-- 4 modes N=32 L=5 M=4: error 1.3e-4, rank 4, defect Q 2.6e-7 -->
<!-- 4 modes N=32 L=5 M=4 eps=1e-17: error 4.0e-7, rank 5, defect Q 2.6e-7 -->
<!-- 4 modes + noise 1e-3 N=32 L=5 M=4: error 8.3e-4, rank 5, defect Q 1.7e-7 -->
<!-- 4 modes N=32 L=28 M=5: error 1.5e-4, rank 4, defect Q 1.4e-7 -->
<!-- 4 modes N=32 L=28 M=5 eps=1e-17: error 5.4e-5, rank 4, defect Q 1.3e-7 -->
<!-- 4 modes + noise 1e-3 N=32 L=28 M=5: error NaN, rank 5, defect Q 2.4e-7 -->
<!-- 4 modes N=16 L=8 M=6: error 1.5e-5, rank 4, defect Q 1.5e-7 -->
<!-- 4 modes N=16 L=8 M=6 eps=1e-17: error 7.8e-4, rank 8, defect Q 2.1e-2 -->
<!-- 4 modes + noise 1e-3 N=16 L=8 M=6: error 5.2e-3, rank 6, defect Q 3.3e-7 -->
<!-- 4 modes N=63 L=31 M=6: error 5.8e-7, rank 5, defect Q 2.5e-7 -->
<!-- 4 modes N=63 L=31 M=6 eps=1e-17: error 3.9e-7, rank 11, defect Q 3.4e-6 -->
<!-- 4 modes + noise 1e-3 N=63 L=31 M=6: error 3.5e-4, rank 11, defect Q 2.5e-7 -->
<!-- 4 modes N=100 L=50 M=6: error 1.5e-6, rank 5, defect Q 4.3e-7 -->
<!-- 4 modes N=100 L=50 M=6 eps=1e-17: error 2.9e-4, rank 11, defect Q 1.0e0 -->
<!-- 4 modes + noise 1e-3 N=100 L=50 M=6: error 2.9e-4, rank 11, defect Q 1.5e-7 -->
<!-- constant N=63: error 0.0e0, rank 2, defect Q 2.5e-7 -->
<!-- constant N=65: error 7.7e-6, rank 2, defect Q 2.0e-7 -->
<!-- constant N=100: error 5.8e-6, rank 2, defect Q 1.5e-7 -->
<!-- constant N=200: error 2.5e-5, rank 2, defect Q 1.3e-7 -->
<!-- constant + 1e-6 0.9^k N=64: error 5.8e-6, rank 2, defect Q 2.5e-7 -->

### c32: 92 fits without a breakdown (two starting vectors each) against master

| candidate | bit-identical | differing | worst error / error of master | 2nd passes | stops alpha/beta | fits that differ (error master -> candidate, rank) |
|---|---|---|---|---|---|---|
| a | 7 | 85 | 4.42 | 0 | 0/0 | sinc N=256: 5.9e-6 -> 6.4e-6, rank 8 -> 8; sinc N=256 (seed): 6.8e-6 -> 9.1e-6, rank 8 -> 8; sinc N=256 capped: 5.9e-6 -> 6.4e-6, rank 8 -> 8; sinc N=256 capped (seed): 6.8e-6 -> 9.1e-6, rank 8 -> 8; sinc N=512: 5.4e-6 -> 8.5e-6, rank 12 -> 12; sinc N=512 (seed): 4.0e-6 -> 1.1e-5, rank 12 -> 12; sinc N=512 capped: 1.8e-6 -> 3.1e-6, rank 12 -> 12; sinc N=512 capped (seed): 1.4e-6 -> 2.6e-6, rank 12 -> 12; sinc N=1024: 1.3e-5 -> 8.2e-6, rank 14 -> 14; sinc N=1024 (seed): 5.4e-6 -> 1.3e-5, rank 14 -> 14; sinc N=1024 capped: 2.0e-5 -> 2.0e-5, rank 14 -> 14; sinc N=1024 capped (seed): 2.1e-5 -> 1.9e-5, rank 14 -> 14; sinc N=2048: 1.1e-5 -> 7.2e-6, rank 16 -> 16; sinc N=2048 (seed): 4.1e-6 -> 4.4e-6, rank 16 -> 16; sinc N=2048 capped: 9.2e-5 -> 9.1e-5, rank 15 -> 15; sinc N=2048 capped (seed): 9.1e-5 -> 9.2e-5, rank 15 -> 15; sinc N=4096: 7.5e-6 -> 7.2e-6, rank 18 -> 18; sinc N=4096 (seed): 7.6e-6 -> 6.5e-6, rank 18 -> 18; sinc N=4096 capped: 2.7e-4 -> 2.7e-4, rank 15 -> 15; sinc N=4096 capped (seed): 2.6e-4 -> 2.6e-4, rank 15 -> 15; gaussian 1e-6/1e-3: 1.8e-4 -> 1.8e-4, rank 5 -> 5; gaussian 1e-6/1e-3 (seed): 1.7e-4 -> 1.7e-4, rank 5 -> 5; 1/(1+x) 1e-6/1e-3: 7.2e-4 -> 7.3e-4, rank 5 -> 5; 1/(1+x) 1e-6/1e-3 (seed): 7.0e-4 -> 7.0e-4, rank 5 -> 5; gaussian tight: 1.1e-5 -> 2.0e-6, rank 8 -> 8; gaussian tight (seed): 8.9e-7 -> 1.2e-6, rank 8 -> 8; 1/(1+x) tight: 1.9e-6 -> 3.5e-6, rank 9 -> 9; 1/(1+x) tight (seed): 1.1e-6 -> 1.0e-6, rank 9 -> 9; 4 modes N=200 L=100 M=10: 5.2e-7 -> 1.5e-6, rank 5 -> 5; 4 modes N=200 L=100 M=10 (seed): 1.2e-6 -> 6.6e-7, rank 5 -> 5; 4 modes N=200 L=100 M=10 eps=1e-17: 2.2e-4 -> 7.9e-7, rank 15 -> 15; 4 modes N=200 L=100 M=10 eps=1e-17 (seed): 7.7e-4 -> 7.1e-7, rank 15 -> 15; 4 modes + noise 1e-3 N=200 L=100 M=10: 3.7e-4 -> 3.7e-4, rank 15 -> 15; 4 modes + noise 1e-3 N=200 L=100 M=10 (seed): 3.7e-4 -> 3.7e-4, rank 15 -> 15; 4 modes N=64 L=32 M=8: 1.2e-6 -> 8.1e-7, rank 5 -> 5; 4 modes N=64 L=32 M=8 (seed): 3.5e-7 -> 3.5e-7, rank 5 -> 5; 4 modes N=64 L=32 M=8 eps=1e-17: 1.1e-4 -> 4.8e-7, rank 13 -> 13; 4 modes N=64 L=32 M=8 eps=1e-17 (seed): 2.0e-4 -> 4.7e-7, rank 13 -> 13; 4 modes + noise 1e-3 N=64 L=32 M=8: 3.3e-4 -> 3.3e-4, rank 13 -> 13; 4 modes + noise 1e-3 N=64 L=32 M=8 (seed): 3.2e-4 -> 3.2e-4, rank 13 -> 13; 4 modes N=32 L=16 M=6: 4.7e-7 -> 1.5e-6, rank 5 -> 5; 4 modes N=32 L=16 M=6 (seed): 4.5e-7 -> 5.4e-7, rank 5 -> 5; 4 modes N=32 L=16 M=6 eps=1e-17: 2.5e-5 -> 2.1e-7, rank 11 -> 11; 4 modes N=32 L=16 M=6 eps=1e-17 (seed): 6.6e-5 -> 5.1e-7, rank 11 -> 11; 4 modes + noise 1e-3 N=32 L=16 M=6: 3.4e-4 -> 3.4e-4, rank 11 -> 11; 4 modes + noise 1e-3 N=32 L=16 M=6 (seed): 3.4e-4 -> 3.4e-4, rank 11 -> 11; 4 modes N=32 L=4 M=4: 9.1e-7 -> 6.4e-7, rank 4 -> 4; 4 modes N=32 L=4 M=4 (seed): 3.3e-7 -> 8.7e-7, rank 4 -> 4; 4 modes N=32 L=4 M=4 eps=1e-17: 9.4e-7 -> 5.1e-7, rank 4 -> 4; 4 modes N=32 L=4 M=4 eps=1e-17 (seed): 3.5e-7 -> 8.1e-7, rank 4 -> 4; 4 modes + noise 1e-3 N=32 L=4 M=4: 3.7e-4 -> 3.7e-4, rank 4 -> 4; 4 modes + noise 1e-3 N=32 L=4 M=4 (seed): 3.7e-4 -> 3.7e-4, rank 4 -> 4; 4 modes N=32 L=5 M=4: 6.0e-7 -> 1.3e-6, rank 5 -> 5; 4 modes N=32 L=5 M=4 (seed): 1.3e-6 -> 8.5e-7, rank 5 -> 5; 4 modes N=32 L=5 M=4 eps=1e-17: 6.8e-7 -> 1.2e-6, rank 5 -> 5; 4 modes N=32 L=5 M=4 eps=1e-17 (seed): 1.6e-6 -> 7.4e-7, rank 5 -> 5; 4 modes + noise 1e-3 N=32 L=5 M=4: 3.0e-4 -> 3.0e-4, rank 5 -> 5; 4 modes + noise 1e-3 N=32 L=5 M=4 (seed): 3.0e-4 -> 3.0e-4, rank 5 -> 5; 4 modes N=32 L=28 M=5: 5.9e-7 -> 1.4e-6, rank 4 -> 4; 4 modes N=32 L=28 M=5 (seed): 7.7e-7 -> 6.1e-7, rank 4 -> 4; 4 modes N=32 L=28 M=5 eps=1e-17: 4.8e-7 -> 1.4e-6, rank 4 -> 4; 4 modes N=32 L=28 M=5 eps=1e-17 (seed): 7.3e-7 -> 5.1e-7, rank 4 -> 4; 4 modes N=16 L=8 M=6: 5.9e-7 -> 5.3e-7, rank 5 -> 5; 4 modes N=16 L=8 M=6 (seed): 2.4e-7 -> 3.0e-7, rank 5 -> 5; 4 modes N=16 L=8 M=6 eps=1e-17: 4.9e-7 -> 2.5e-7, rank 8 -> 8; 4 modes N=16 L=8 M=6 eps=1e-17 (seed): 4.2e-7 -> 3.8e-7, rank 8 -> 8; 4 modes + noise 1e-3 N=16 L=8 M=6: 2.8e-4 -> 2.8e-4, rank 8 -> 8; 4 modes + noise 1e-3 N=16 L=8 M=6 (seed): 2.8e-4 -> 2.8e-4, rank 8 -> 8; 4 modes N=63 L=31 M=6: 5.4e-7 -> 3.6e-7, rank 5 -> 5; 4 modes N=63 L=31 M=6 (seed): 8.1e-7 -> 8.3e-7, rank 5 -> 5; 4 modes N=63 L=31 M=6 eps=1e-17: 1.2e-6 -> 5.1e-7, rank 11 -> 11; 4 modes N=63 L=31 M=6 eps=1e-17 (seed): 7.8e-7 -> 1.2e-6, rank 11 -> 11; 4 modes + noise 1e-3 N=63 L=31 M=6: 3.2e-4 -> 3.2e-4, rank 11 -> 11; 4 modes + noise 1e-3 N=63 L=31 M=6 (seed): 3.2e-4 -> 3.2e-4, rank 11 -> 11; 4 modes N=100 L=50 M=6: 1.0e-6 -> 2.8e-7, rank 5 -> 5; 4 modes N=100 L=50 M=6 (seed): 1.0e-6 -> 5.4e-7, rank 5 -> 5; 4 modes N=100 L=50 M=6 eps=1e-17: 4.7e-6 -> 8.6e-7, rank 11 -> 11; 4 modes N=100 L=50 M=6 eps=1e-17 (seed): 4.7e-5 -> 4.3e-7, rank 11 -> 11; 4 modes + noise 1e-3 N=100 L=50 M=6: 3.5e-4 -> 3.5e-4, rank 11 -> 11; 4 modes + noise 1e-3 N=100 L=50 M=6 (seed): 3.4e-4 -> 3.4e-4, rank 11 -> 11; constant N=63: 7.3e-6 -> 7.2e-6, rank 2 -> 2; constant N=65: 2.2e-5 -> 1.9e-5, rank 2 -> 2; constant N=100: 1.8e-7 -> 1.8e-7, rank 2 -> 2; constant N=100 (seed): 1.1e-5 -> 1.1e-5, rank 2 -> 2; constant N=200 (seed): 3.0e-8 -> 1.3e-7, rank 2 -> 2 |
| b | 78 | 14 | 1.32 | 176 | 0/0 | 4 modes N=200 L=100 M=10 eps=1e-17: 2.2e-4 -> 3.5e-7, rank 15 -> 15; 4 modes N=200 L=100 M=10 eps=1e-17 (seed): 7.7e-4 -> 4.0e-7, rank 15 -> 15; 4 modes N=64 L=32 M=8 eps=1e-17: 1.1e-4 -> 2.0e-7, rank 13 -> 13; 4 modes N=64 L=32 M=8 eps=1e-17 (seed): 2.0e-4 -> 9.2e-7, rank 13 -> 13; 4 modes N=32 L=16 M=6 eps=1e-17: 2.5e-5 -> 5.8e-7, rank 11 -> 11; 4 modes N=32 L=16 M=6 eps=1e-17 (seed): 6.6e-5 -> 7.4e-7, rank 11 -> 11; 4 modes N=32 L=28 M=5 (seed): 7.7e-7 -> 1.0e-6, rank 4 -> 4; 4 modes N=32 L=28 M=5 eps=1e-17 (seed): 7.3e-7 -> 9.7e-7, rank 4 -> 4; 4 modes N=16 L=8 M=6 eps=1e-17: 4.9e-7 -> 5.7e-7, rank 8 -> 8; 4 modes N=16 L=8 M=6 eps=1e-17 (seed): 4.2e-7 -> 4.9e-7, rank 8 -> 8; 4 modes N=63 L=31 M=6 eps=1e-17: 1.2e-6 -> 3.0e-7, rank 11 -> 11; 4 modes N=63 L=31 M=6 eps=1e-17 (seed): 7.8e-7 -> 9.1e-7, rank 11 -> 11; 4 modes N=100 L=50 M=6 eps=1e-17: 4.7e-6 -> 6.6e-7, rank 11 -> 11; 4 modes N=100 L=50 M=6 eps=1e-17 (seed): 4.7e-5 -> 5.6e-7, rank 11 -> 11 |
| c t=1 | 76 | 16 | 2.12 | 0 | 22/31 | 4 modes N=200 L=100 M=10 eps=1e-17: 2.2e-4 -> 6.6e-7, rank 15 -> 5; 4 modes N=200 L=100 M=10 eps=1e-17 (seed): 7.7e-4 -> 8.8e-7, rank 15 -> 5; 4 modes N=64 L=32 M=8 eps=1e-17: 1.1e-4 -> 8.4e-7, rank 13 -> 5; 4 modes N=64 L=32 M=8 eps=1e-17 (seed): 2.0e-4 -> 3.2e-7, rank 13 -> 5; 4 modes N=32 L=16 M=6 eps=1e-17: 2.5e-5 -> 2.9e-7, rank 11 -> 5; 4 modes N=32 L=16 M=6 eps=1e-17 (seed): 6.6e-5 -> 5.1e-7, rank 11 -> 5; 4 modes N=32 L=28 M=5: 5.9e-7 -> 5.5e-7, rank 4 -> 4; 4 modes N=32 L=28 M=5 (seed): 7.7e-7 -> 1.4e-6, rank 4 -> 4; 4 modes N=32 L=28 M=5 eps=1e-17: 4.8e-7 -> 5.0e-7, rank 4 -> 4; 4 modes N=32 L=28 M=5 eps=1e-17 (seed): 7.3e-7 -> 1.6e-6, rank 4 -> 4; 4 modes N=16 L=8 M=6 eps=1e-17: 4.9e-7 -> 6.4e-7, rank 8 -> 5; 4 modes N=16 L=8 M=6 eps=1e-17 (seed): 4.2e-7 -> 2.3e-7, rank 8 -> 5; 4 modes N=63 L=31 M=6 eps=1e-17: 1.2e-6 -> 4.1e-7, rank 11 -> 5; 4 modes N=63 L=31 M=6 eps=1e-17 (seed): 7.8e-7 -> 7.8e-7, rank 11 -> 5; 4 modes N=100 L=50 M=6 eps=1e-17: 4.7e-6 -> 1.2e-6, rank 11 -> 5; 4 modes N=100 L=50 M=6 eps=1e-17 (seed): 4.7e-5 -> 1.1e-6, rank 11 -> 5 |
| c t=100 | 55 | 37 | 23.41 | 0 | 65/4 | sinc N=256: 5.9e-6 -> 5.2e-5, rank 8 -> 7; sinc N=256 capped: 5.9e-6 -> 5.2e-5, rank 8 -> 7; sinc N=512: 5.4e-6 -> 4.3e-5, rank 12 -> 9; sinc N=512 (seed): 4.0e-6 -> 9.4e-6, rank 12 -> 10; sinc N=512 capped: 1.8e-6 -> 4.3e-5, rank 12 -> 9; sinc N=512 capped (seed): 1.4e-6 -> 9.4e-6, rank 12 -> 10; sinc N=1024: 1.3e-5 -> 7.9e-6, rank 14 -> 12; sinc N=1024 (seed): 5.4e-6 -> 4.3e-6, rank 14 -> 12; sinc N=1024 capped: 2.0e-5 -> 1.9e-5, rank 14 -> 12; sinc N=1024 capped (seed): 2.1e-5 -> 2.1e-5, rank 14 -> 12; sinc N=2048: 1.1e-5 -> 6.0e-6, rank 16 -> 14; sinc N=2048 (seed): 4.1e-6 -> 6.2e-6, rank 16 -> 14; sinc N=2048 capped: 9.2e-5 -> 9.1e-5, rank 15 -> 14; sinc N=2048 capped (seed): 9.1e-5 -> 9.1e-5, rank 15 -> 14; sinc N=4096: 7.5e-6 -> 6.5e-6, rank 18 -> 15; sinc N=4096 (seed): 7.6e-6 -> 6.8e-6, rank 18 -> 16; sinc N=4096 capped: 2.7e-4 -> 2.7e-4, rank 15 -> 15; gaussian tight: 1.1e-5 -> 2.7e-6, rank 8 -> 7; gaussian tight (seed): 8.9e-7 -> 1.8e-5, rank 8 -> 7; 1/(1+x) tight: 1.9e-6 -> 1.8e-5, rank 9 -> 7; 1/(1+x) tight (seed): 1.1e-6 -> 1.8e-5, rank 9 -> 7; 4 modes N=200 L=100 M=10 eps=1e-17: 2.2e-4 -> 6.6e-7, rank 15 -> 5; 4 modes N=200 L=100 M=10 eps=1e-17 (seed): 7.7e-4 -> 8.8e-7, rank 15 -> 5; 4 modes N=64 L=32 M=8 eps=1e-17: 1.1e-4 -> 8.4e-7, rank 13 -> 5; 4 modes N=64 L=32 M=8 eps=1e-17 (seed): 2.0e-4 -> 3.2e-7, rank 13 -> 5; 4 modes N=32 L=16 M=6 eps=1e-17: 2.5e-5 -> 2.9e-7, rank 11 -> 5; 4 modes N=32 L=16 M=6 eps=1e-17 (seed): 6.6e-5 -> 5.1e-7, rank 11 -> 5; 4 modes N=32 L=28 M=5: 5.9e-7 -> 5.5e-7, rank 4 -> 4; 4 modes N=32 L=28 M=5 (seed): 7.7e-7 -> 1.4e-6, rank 4 -> 4; 4 modes N=32 L=28 M=5 eps=1e-17: 4.8e-7 -> 5.0e-7, rank 4 -> 4; 4 modes N=32 L=28 M=5 eps=1e-17 (seed): 7.3e-7 -> 1.6e-6, rank 4 -> 4; 4 modes N=16 L=8 M=6 eps=1e-17: 4.9e-7 -> 6.4e-7, rank 8 -> 5; 4 modes N=16 L=8 M=6 eps=1e-17 (seed): 4.2e-7 -> 2.3e-7, rank 8 -> 5; 4 modes N=63 L=31 M=6 eps=1e-17: 1.2e-6 -> 4.1e-7, rank 11 -> 5; 4 modes N=63 L=31 M=6 eps=1e-17 (seed): 7.8e-7 -> 7.8e-7, rank 11 -> 5; 4 modes N=100 L=50 M=6 eps=1e-17: 4.7e-6 -> 1.2e-6, rank 11 -> 5; 4 modes N=100 L=50 M=6 eps=1e-17 (seed): 4.7e-5 -> 1.1e-6, rank 11 -> 5 |
| c t=1e4 | 36 | 56 | inf | 0 | 70/22 | sinc N=256: 5.9e-6 -> 1.8e-3, rank 8 -> 6; sinc N=256 (seed): 6.8e-6 -> 1.5e-3, rank 8 -> 6; sinc N=256 capped: 5.9e-6 -> 1.8e-3, rank 8 -> 6; sinc N=256 capped (seed): 6.8e-6 -> 1.5e-3, rank 8 -> 6; sinc N=512: 5.4e-6 -> 9.6e-4, rank 12 -> 7; sinc N=512 (seed): 4.0e-6 -> 1.1e-3, rank 12 -> 7; sinc N=512 capped: 1.8e-6 -> 9.6e-4, rank 12 -> 7; sinc N=512 capped (seed): 1.4e-6 -> 1.1e-3, rank 12 -> 7; sinc N=1024: 1.3e-5 -> 1.6e-4, rank 14 -> 9; sinc N=1024 (seed): 5.4e-6 -> 8.7e-4, rank 14 -> 8; sinc N=1024 capped: 2.0e-5 -> 1.6e-4, rank 14 -> 9; sinc N=1024 capped (seed): 2.1e-5 -> 8.7e-4, rank 14 -> 8; sinc N=2048: 1.1e-5 -> 6.2e-4, rank 16 -> 9; sinc N=2048 (seed): 4.1e-6 -> 2.0e-4, rank 16 -> 10; sinc N=2048 capped: 9.2e-5 -> 6.2e-4, rank 15 -> 9; sinc N=2048 capped (seed): 9.1e-5 -> 2.0e-4, rank 15 -> 10; sinc N=4096: 7.5e-6 -> 8.4e-4, rank 18 -> 10; sinc N=4096 (seed): 7.6e-6 -> 6.1e-4, rank 18 -> 10; sinc N=4096 capped: 2.7e-4 -> 8.4e-4, rank 15 -> 10; sinc N=4096 capped (seed): 2.6e-4 -> 6.1e-4, rank 15 -> 10; gaussian tight: 1.1e-5 -> 1.8e-4, rank 8 -> 5; gaussian tight (seed): 8.9e-7 -> 1.7e-4, rank 8 -> 5; 1/(1+x) tight: 1.9e-6 -> 7.3e-4, rank 9 -> 5; 1/(1+x) tight (seed): 1.1e-6 -> 7.0e-4, rank 9 -> 5; 4 modes N=200 L=100 M=10 eps=1e-17: 2.2e-4 -> 6.6e-7, rank 15 -> 5; 4 modes N=200 L=100 M=10 eps=1e-17 (seed): 7.7e-4 -> 8.8e-7, rank 15 -> 5; 4 modes + noise 1e-3 N=200 L=100 M=10: 3.7e-4 -> 3.4e-4, rank 15 -> 5; 4 modes + noise 1e-3 N=200 L=100 M=10 (seed): 3.7e-4 -> 3.4e-4, rank 15 -> 5; 4 modes N=64 L=32 M=8 eps=1e-17: 1.1e-4 -> 8.4e-7, rank 13 -> 5; 4 modes N=64 L=32 M=8 eps=1e-17 (seed): 2.0e-4 -> 3.2e-7, rank 13 -> 5; 4 modes + noise 1e-3 N=64 L=32 M=8: 3.3e-4 -> 3.1e-4, rank 13 -> 5; 4 modes + noise 1e-3 N=64 L=32 M=8 (seed): 3.2e-4 -> 3.2e-4, rank 13 -> 5; 4 modes N=32 L=16 M=6 eps=1e-17: 2.5e-5 -> 2.9e-7, rank 11 -> 5; 4 modes N=32 L=16 M=6 eps=1e-17 (seed): 6.6e-5 -> 5.1e-7, rank 11 -> 5; 4 modes + noise 1e-3 N=32 L=16 M=6: 3.4e-4 -> 3.8e-4, rank 11 -> 5; 4 modes + noise 1e-3 N=32 L=16 M=6 (seed): 3.4e-4 -> 3.7e-4, rank 11 -> 5; 4 modes + noise 1e-3 N=32 L=5 M=4: 3.0e-4 -> 3.0e-4, rank 5 -> 5; 4 modes + noise 1e-3 N=32 L=5 M=4 (seed): 3.0e-4 -> 3.0e-4, rank 5 -> 5; 4 modes N=32 L=28 M=5: 5.9e-7 -> 5.5e-7, rank 4 -> 4; 4 modes N=32 L=28 M=5 (seed): 7.7e-7 -> 1.4e-6, rank 4 -> 4; 4 modes N=32 L=28 M=5 eps=1e-17: 4.8e-7 -> 5.0e-7, rank 4 -> 4; 4 modes N=32 L=28 M=5 eps=1e-17 (seed): 7.3e-7 -> 1.6e-6, rank 4 -> 4; 4 modes + noise 1e-3 N=32 L=28 M=5: NaN -> 3.8e-4, rank 5 -> 4; 4 modes + noise 1e-3 N=32 L=28 M=5 (seed): NaN -> 3.7e-4, rank 5 -> 4; 4 modes N=16 L=8 M=6 eps=1e-17: 4.9e-7 -> 6.4e-7, rank 8 -> 5; 4 modes N=16 L=8 M=6 eps=1e-17 (seed): 4.2e-7 -> 2.3e-7, rank 8 -> 5; 4 modes + noise 1e-3 N=16 L=8 M=6: 2.8e-4 -> 2.8e-4, rank 8 -> 5; 4 modes + noise 1e-3 N=16 L=8 M=6 (seed): 2.8e-4 -> 2.6e-4, rank 8 -> 5; 4 modes N=63 L=31 M=6 eps=1e-17: 1.2e-6 -> 4.1e-7, rank 11 -> 5; 4 modes N=63 L=31 M=6 eps=1e-17 (seed): 7.8e-7 -> 7.8e-7, rank 11 -> 5; 4 modes + noise 1e-3 N=63 L=31 M=6: 3.2e-4 -> 3.0e-4, rank 11 -> 5; 4 modes + noise 1e-3 N=63 L=31 M=6 (seed): 3.2e-4 -> 3.1e-4, rank 11 -> 5; 4 modes N=100 L=50 M=6 eps=1e-17: 4.7e-6 -> 1.2e-6, rank 11 -> 5; 4 modes N=100 L=50 M=6 eps=1e-17 (seed): 4.7e-5 -> 1.1e-6, rank 11 -> 5; 4 modes + noise 1e-3 N=100 L=50 M=6: 3.5e-4 -> 3.3e-4, rank 11 -> 5; 4 modes + noise 1e-3 N=100 L=50 M=6 (seed): 3.4e-4 -> 3.3e-4, rank 11 -> 5 |
| d t=1 | 76 | 16 | 2.12 | 36 | 22/31 | 4 modes N=200 L=100 M=10 eps=1e-17: 2.2e-4 -> 6.6e-7, rank 15 -> 5; 4 modes N=200 L=100 M=10 eps=1e-17 (seed): 7.7e-4 -> 8.8e-7, rank 15 -> 5; 4 modes N=64 L=32 M=8 eps=1e-17: 1.1e-4 -> 8.4e-7, rank 13 -> 5; 4 modes N=64 L=32 M=8 eps=1e-17 (seed): 2.0e-4 -> 3.2e-7, rank 13 -> 5; 4 modes N=32 L=16 M=6 eps=1e-17: 2.5e-5 -> 2.9e-7, rank 11 -> 5; 4 modes N=32 L=16 M=6 eps=1e-17 (seed): 6.6e-5 -> 5.1e-7, rank 11 -> 5; 4 modes N=32 L=28 M=5: 5.9e-7 -> 5.5e-7, rank 4 -> 4; 4 modes N=32 L=28 M=5 (seed): 7.7e-7 -> 1.4e-6, rank 4 -> 4; 4 modes N=32 L=28 M=5 eps=1e-17: 4.8e-7 -> 5.0e-7, rank 4 -> 4; 4 modes N=32 L=28 M=5 eps=1e-17 (seed): 7.3e-7 -> 1.6e-6, rank 4 -> 4; 4 modes N=16 L=8 M=6 eps=1e-17: 4.9e-7 -> 6.4e-7, rank 8 -> 5; 4 modes N=16 L=8 M=6 eps=1e-17 (seed): 4.2e-7 -> 2.3e-7, rank 8 -> 5; 4 modes N=63 L=31 M=6 eps=1e-17: 1.2e-6 -> 4.1e-7, rank 11 -> 5; 4 modes N=63 L=31 M=6 eps=1e-17 (seed): 7.8e-7 -> 7.8e-7, rank 11 -> 5; 4 modes N=100 L=50 M=6 eps=1e-17: 4.7e-6 -> 1.2e-6, rank 11 -> 5; 4 modes N=100 L=50 M=6 eps=1e-17 (seed): 4.7e-5 -> 1.1e-6, rank 11 -> 5 |
| d t=100 | 55 | 37 | 23.41 | 18 | 65/4 | sinc N=256: 5.9e-6 -> 5.2e-5, rank 8 -> 7; sinc N=256 capped: 5.9e-6 -> 5.2e-5, rank 8 -> 7; sinc N=512: 5.4e-6 -> 4.3e-5, rank 12 -> 9; sinc N=512 (seed): 4.0e-6 -> 9.4e-6, rank 12 -> 10; sinc N=512 capped: 1.8e-6 -> 4.3e-5, rank 12 -> 9; sinc N=512 capped (seed): 1.4e-6 -> 9.4e-6, rank 12 -> 10; sinc N=1024: 1.3e-5 -> 7.9e-6, rank 14 -> 12; sinc N=1024 (seed): 5.4e-6 -> 4.3e-6, rank 14 -> 12; sinc N=1024 capped: 2.0e-5 -> 1.9e-5, rank 14 -> 12; sinc N=1024 capped (seed): 2.1e-5 -> 2.1e-5, rank 14 -> 12; sinc N=2048: 1.1e-5 -> 6.0e-6, rank 16 -> 14; sinc N=2048 (seed): 4.1e-6 -> 6.2e-6, rank 16 -> 14; sinc N=2048 capped: 9.2e-5 -> 9.1e-5, rank 15 -> 14; sinc N=2048 capped (seed): 9.1e-5 -> 9.1e-5, rank 15 -> 14; sinc N=4096: 7.5e-6 -> 6.5e-6, rank 18 -> 15; sinc N=4096 (seed): 7.6e-6 -> 6.8e-6, rank 18 -> 16; sinc N=4096 capped: 2.7e-4 -> 2.7e-4, rank 15 -> 15; gaussian tight: 1.1e-5 -> 2.7e-6, rank 8 -> 7; gaussian tight (seed): 8.9e-7 -> 1.8e-5, rank 8 -> 7; 1/(1+x) tight: 1.9e-6 -> 1.8e-5, rank 9 -> 7; 1/(1+x) tight (seed): 1.1e-6 -> 1.8e-5, rank 9 -> 7; 4 modes N=200 L=100 M=10 eps=1e-17: 2.2e-4 -> 6.6e-7, rank 15 -> 5; 4 modes N=200 L=100 M=10 eps=1e-17 (seed): 7.7e-4 -> 8.8e-7, rank 15 -> 5; 4 modes N=64 L=32 M=8 eps=1e-17: 1.1e-4 -> 8.4e-7, rank 13 -> 5; 4 modes N=64 L=32 M=8 eps=1e-17 (seed): 2.0e-4 -> 3.2e-7, rank 13 -> 5; 4 modes N=32 L=16 M=6 eps=1e-17: 2.5e-5 -> 2.9e-7, rank 11 -> 5; 4 modes N=32 L=16 M=6 eps=1e-17 (seed): 6.6e-5 -> 5.1e-7, rank 11 -> 5; 4 modes N=32 L=28 M=5: 5.9e-7 -> 5.5e-7, rank 4 -> 4; 4 modes N=32 L=28 M=5 (seed): 7.7e-7 -> 1.4e-6, rank 4 -> 4; 4 modes N=32 L=28 M=5 eps=1e-17: 4.8e-7 -> 5.0e-7, rank 4 -> 4; 4 modes N=32 L=28 M=5 eps=1e-17 (seed): 7.3e-7 -> 1.6e-6, rank 4 -> 4; 4 modes N=16 L=8 M=6 eps=1e-17: 4.9e-7 -> 6.4e-7, rank 8 -> 5; 4 modes N=16 L=8 M=6 eps=1e-17 (seed): 4.2e-7 -> 2.3e-7, rank 8 -> 5; 4 modes N=63 L=31 M=6 eps=1e-17: 1.2e-6 -> 4.1e-7, rank 11 -> 5; 4 modes N=63 L=31 M=6 eps=1e-17 (seed): 7.8e-7 -> 7.8e-7, rank 11 -> 5; 4 modes N=100 L=50 M=6 eps=1e-17: 4.7e-6 -> 1.2e-6, rank 11 -> 5; 4 modes N=100 L=50 M=6 eps=1e-17 (seed): 4.7e-5 -> 1.1e-6, rank 11 -> 5 |
| e | 78 | 14 | 1.32 | 176 | 0/0 | 4 modes N=200 L=100 M=10 eps=1e-17: 2.2e-4 -> 3.5e-7, rank 15 -> 15; 4 modes N=200 L=100 M=10 eps=1e-17 (seed): 7.7e-4 -> 4.0e-7, rank 15 -> 15; 4 modes N=64 L=32 M=8 eps=1e-17: 1.1e-4 -> 2.0e-7, rank 13 -> 13; 4 modes N=64 L=32 M=8 eps=1e-17 (seed): 2.0e-4 -> 9.2e-7, rank 13 -> 13; 4 modes N=32 L=16 M=6 eps=1e-17: 2.5e-5 -> 5.8e-7, rank 11 -> 11; 4 modes N=32 L=16 M=6 eps=1e-17 (seed): 6.6e-5 -> 7.4e-7, rank 11 -> 11; 4 modes N=32 L=28 M=5 (seed): 7.7e-7 -> 1.0e-6, rank 4 -> 4; 4 modes N=32 L=28 M=5 eps=1e-17 (seed): 7.3e-7 -> 9.7e-7, rank 4 -> 4; 4 modes N=16 L=8 M=6 eps=1e-17: 4.9e-7 -> 5.7e-7, rank 8 -> 8; 4 modes N=16 L=8 M=6 eps=1e-17 (seed): 4.2e-7 -> 4.9e-7, rank 8 -> 8; 4 modes N=63 L=31 M=6 eps=1e-17: 1.2e-6 -> 3.0e-7, rank 11 -> 11; 4 modes N=63 L=31 M=6 eps=1e-17 (seed): 7.8e-7 -> 9.1e-7, rank 11 -> 11; 4 modes N=100 L=50 M=6 eps=1e-17: 4.7e-6 -> 6.6e-7, rank 11 -> 11; 4 modes N=100 L=50 M=6 eps=1e-17 (seed): 4.7e-5 -> 5.6e-7, rank 11 -> 11 |

Master on these fits (default start): 
<!-- sinc N=256: error 5.9e-6, rank 8, defect Q 5.0e-7 -->
<!-- sinc N=256 capped: error 5.9e-6, rank 8, defect Q 5.0e-7 -->
<!-- sinc N=512: error 5.4e-6, rank 12, defect Q 3.6e-7 -->
<!-- sinc N=512 capped: error 1.8e-6, rank 12, defect Q 3.6e-7 -->
<!-- sinc N=1024: error 1.3e-5, rank 14, defect Q 1.3e-6 -->
<!-- sinc N=1024 capped: error 2.0e-5, rank 14, defect Q 1.3e-6 -->
<!-- sinc N=2048: error 1.1e-5, rank 16, defect Q 1.5e-6 -->
<!-- sinc N=2048 capped: error 9.2e-5, rank 15, defect Q 1.5e-6 -->
<!-- sinc N=4096: error 7.5e-6, rank 18, defect Q 1.5e-6 -->
<!-- sinc N=4096 capped: error 2.7e-4, rank 15, defect Q 1.5e-6 -->
<!-- gaussian 1e-6/1e-3: error 1.8e-4, rank 5, defect Q 3.3e-7 -->
<!-- 1/(1+x) 1e-6/1e-3: error 7.2e-4, rank 5, defect Q 2.3e-7 -->
<!-- gaussian tight: error 1.1e-5, rank 8, defect Q 3.3e-7 -->
<!-- 1/(1+x) tight: error 1.9e-6, rank 9, defect Q 2.3e-7 -->
<!-- 4 modes N=200 L=100 M=10: error 5.2e-7, rank 5, defect Q 2.3e-7 -->
<!-- 4 modes N=200 L=100 M=10 eps=1e-17: error 2.2e-4, rank 15, defect Q 1.0e0 -->
<!-- 4 modes + noise 1e-3 N=200 L=100 M=10: error 3.7e-4, rank 15, defect Q 3.7e-7 -->
<!-- 4 modes N=64 L=32 M=8: error 1.2e-6, rank 5, defect Q 1.5e-7 -->
<!-- 4 modes N=64 L=32 M=8 eps=1e-17: error 1.1e-4, rank 13, defect Q 1.0e0 -->
<!-- 4 modes + noise 1e-3 N=64 L=32 M=8: error 3.3e-4, rank 13, defect Q 2.7e-7 -->
<!-- 4 modes N=32 L=16 M=6: error 4.7e-7, rank 5, defect Q 4.7e-8 -->
<!-- 4 modes N=32 L=16 M=6 eps=1e-17: error 2.5e-5, rank 11, defect Q 1.1e-1 -->
<!-- 4 modes + noise 1e-3 N=32 L=16 M=6: error 3.4e-4, rank 11, defect Q 1.8e-7 -->
<!-- 4 modes N=32 L=4 M=4: error 9.1e-7, rank 4, defect Q 1.6e-7 -->
<!-- 4 modes N=32 L=4 M=4 eps=1e-17: error 9.4e-7, rank 4, defect Q 1.6e-7 -->
<!-- 4 modes + noise 1e-3 N=32 L=4 M=4: error 3.7e-4, rank 4, defect Q 1.1e-7 -->
<!-- 4 modes N=32 L=5 M=4: error 6.0e-7, rank 5, defect Q 2.5e-7 -->
<!-- 4 modes N=32 L=5 M=4 eps=1e-17: error 6.8e-7, rank 5, defect Q 2.5e-7 -->
<!-- 4 modes + noise 1e-3 N=32 L=5 M=4: error 3.0e-4, rank 5, defect Q 1.7e-7 -->
<!-- 4 modes N=32 L=28 M=5: error 5.9e-7, rank 4, defect Q 8.6e-8 -->
<!-- 4 modes N=32 L=28 M=5 eps=1e-17: error 4.8e-7, rank 4, defect Q 8.6e-8 -->
<!-- 4 modes + noise 1e-3 N=32 L=28 M=5: error NaN, rank 5, defect Q 1.3e-7 -->
<!-- 4 modes N=16 L=8 M=6: error 5.9e-7, rank 5, defect Q 1.7e-7 -->
<!-- 4 modes N=16 L=8 M=6 eps=1e-17: error 4.9e-7, rank 8, defect Q 1.1e-5 -->
<!-- 4 modes + noise 1e-3 N=16 L=8 M=6: error 2.8e-4, rank 8, defect Q 9.5e-8 -->
<!-- 4 modes N=63 L=31 M=6: error 5.4e-7, rank 5, defect Q 1.9e-7 -->
<!-- 4 modes N=63 L=31 M=6 eps=1e-17: error 1.2e-6, rank 11, defect Q 7.3e-3 -->
<!-- 4 modes + noise 1e-3 N=63 L=31 M=6: error 3.2e-4, rank 11, defect Q 2.3e-7 -->
<!-- 4 modes N=100 L=50 M=6: error 1.0e-6, rank 5, defect Q 1.7e-7 -->
<!-- 4 modes N=100 L=50 M=6 eps=1e-17: error 4.7e-6, rank 11, defect Q 3.0e-1 -->
<!-- 4 modes + noise 1e-3 N=100 L=50 M=6: error 3.5e-4, rank 11, defect Q 4.1e-7 -->
<!-- constant N=63: error 7.3e-6, rank 2, defect Q 6.6e-8 -->
<!-- constant N=65: error 2.2e-5, rank 2, defect Q 7.0e-8 -->
<!-- constant N=100: error 1.8e-7, rank 2, defect Q 4.5e-8 -->
<!-- constant N=200: error 2.4e-5, rank 2, defect Q 1.0e-7 -->
<!-- constant + 1e-6 0.9^k N=64: error 7.3e-6, rank 2, defect Q 1.4e-8 -->

### f64: 92 fits without a breakdown (two starting vectors each) against master

| candidate | bit-identical | differing | worst error / error of master | 2nd passes | stops alpha/beta | fits that differ (error master -> candidate, rank) |
|---|---|---|---|---|---|---|
| a | 11 | 81 | 5.06 | 0 | 0/0 | sinc N=256: 8.6e-13 -> 5.1e-13, rank 12 -> 12; sinc N=256 (seed): 2.6e-11 -> 9.8e-12, rank 12 -> 12; sinc N=256 capped: 2.3e-12 -> 2.3e-12, rank 12 -> 12; sinc N=256 capped (seed): 2.3e-12 -> 2.3e-12, rank 12 -> 12; sinc N=512: 7.8e-13 -> 5.1e-13, rank 16 -> 16; sinc N=512 (seed): 2.0e-12 -> 4.7e-12, rank 15 -> 15; sinc N=512 capped: 1.5e-6 -> 1.5e-6, rank 15 -> 15; sinc N=512 capped (seed): 1.5e-6 -> 1.5e-6, rank 15 -> 15; sinc N=1024: 2.3e-13 -> 2.3e-13, rank 22 -> 22; sinc N=1024 (seed): 2.2e-13 -> 2.1e-13, rank 22 -> 22; sinc N=1024 capped: 1.9e-5 -> 1.9e-5, rank 15 -> 15; sinc N=1024 capped (seed): 1.9e-5 -> 1.9e-5, rank 15 -> 15; sinc N=2048: 3.0e-13 -> 2.5e-13, rank 26 -> 26; sinc N=2048 (seed): 3.3e-13 -> 2.8e-13, rank 26 -> 26; sinc N=2048 capped: 9.2e-5 -> 9.2e-5, rank 15 -> 15; sinc N=2048 capped (seed): 9.2e-5 -> 9.2e-5, rank 15 -> 15; sinc N=4096: 2.4e-13 -> 2.4e-13, rank 30 -> 30; sinc N=4096 (seed): 1.7e-12 -> 1.8e-13, rank 30 -> 30; sinc N=4096 capped: 2.6e-4 -> 2.6e-4, rank 15 -> 15; sinc N=4096 capped (seed): 2.6e-4 -> 2.6e-4, rank 15 -> 15; gaussian 1e-6/1e-3: 2.8e-7 -> 2.8e-7, rank 8 -> 8; gaussian 1e-6/1e-3 (seed): 5.7e-7 -> 5.7e-7, rank 8 -> 8; 1/(1+x) 1e-6/1e-3: 4.1e-7 -> 4.1e-7, rank 9 -> 9; 1/(1+x) 1e-6/1e-3 (seed): 6.3e-7 -> 6.3e-7, rank 9 -> 9; gaussian tight: 4.2e-10 -> 1.1e-10, rank 14 -> 14; gaussian tight (seed): 1.4e-10 -> 2.6e-11, rank 14 -> 14; 1/(1+x) tight: 2.6e-12 -> 3.1e-12, rank 15 -> 15; 1/(1+x) tight (seed): 1.2e-10 -> 1.0e-11, rank 15 -> 15; 4 modes N=200 L=100 M=10: 5.7e-14 -> 2.5e-14, rank 5 -> 5; 4 modes N=200 L=100 M=10 (seed): 2.2e-14 -> 2.2e-14, rank 5 -> 5; 4 modes N=200 L=100 M=10 eps=1e-17: 2.2e-16 -> 2.2e-16, rank 15 -> 15; 4 modes N=200 L=100 M=10 eps=1e-17 (seed): 4.4e-10 -> 3.3e-16, rank 15 -> 15; 4 modes + noise 1e-3 N=200 L=100 M=10: 3.0e-4 -> 3.0e-4, rank 15 -> 15; 4 modes + noise 1e-3 N=200 L=100 M=10 (seed): 3.2e-4 -> 3.2e-4, rank 15 -> 15; 4 modes N=64 L=32 M=8: 3.1e-15 -> 1.3e-15, rank 5 -> 5; 4 modes N=64 L=32 M=8 (seed): 1.2e-15 -> 1.1e-15, rank 5 -> 5; 4 modes N=64 L=32 M=8 eps=1e-17: 6.3e-8 -> 2.8e-16, rank 13 -> 13; 4 modes N=64 L=32 M=8 eps=1e-17 (seed): 5.4e-16 -> 4.5e-16, rank 13 -> 13; 4 modes + noise 1e-3 N=64 L=32 M=8: 3.4e-4 -> 3.4e-4, rank 13 -> 13; 4 modes + noise 1e-3 N=64 L=32 M=8 (seed): 3.7e-4 -> 3.7e-4, rank 13 -> 13; 4 modes N=32 L=16 M=6: 2.5e-15 -> 4.8e-15, rank 5 -> 5; 4 modes N=32 L=16 M=6 (seed): 7.7e-15 -> 1.8e-15, rank 5 -> 5; 4 modes N=32 L=16 M=6 eps=1e-17: 9.4e-16 -> 4.2e-16, rank 11 -> 11; 4 modes N=32 L=16 M=6 eps=1e-17 (seed): 1.9e-15 -> 9.9e-16, rank 11 -> 11; 4 modes + noise 1e-3 N=32 L=16 M=6: 2.8e-4 -> 2.8e-4, rank 11 -> 11; 4 modes + noise 1e-3 N=32 L=16 M=6 (seed): 2.6e-4 -> 2.6e-4, rank 11 -> 11; 4 modes N=32 L=4 M=4: 9.5e-15 -> 8.3e-15, rank 4 -> 4; 4 modes N=32 L=4 M=4 (seed): 7.9e-15 -> 1.6e-14, rank 4 -> 4; 4 modes N=32 L=4 M=4 eps=1e-17: 8.5e-15 -> 1.0e-14, rank 4 -> 4; 4 modes N=32 L=4 M=4 eps=1e-17 (seed): 4.9e-15 -> 1.4e-14, rank 4 -> 4; 4 modes + noise 1e-3 N=32 L=4 M=4: 3.1e-3 -> 3.1e-3, rank 4 -> 4; 4 modes + noise 1e-3 N=32 L=4 M=4 (seed): 3.1e-3 -> 3.1e-3, rank 4 -> 4; 4 modes N=32 L=5 M=4: 5.8e-15 -> 1.9e-15, rank 5 -> 5; 4 modes N=32 L=5 M=4 (seed): 3.1e-15 -> 3.0e-15, rank 5 -> 5; 4 modes N=32 L=5 M=4 eps=1e-17: 9.7e-16 -> 1.1e-15, rank 5 -> 5; 4 modes N=32 L=5 M=4 eps=1e-17 (seed): 5.3e-16 -> 6.5e-16, rank 5 -> 5; 4 modes + noise 1e-3 N=32 L=5 M=4: 8.3e-4 -> 8.3e-4, rank 5 -> 5; 4 modes + noise 1e-3 N=32 L=5 M=4 (seed): 8.3e-4 -> 8.3e-4, rank 5 -> 5; 4 modes N=32 L=28 M=5: 3.1e-13 -> 1.1e-13, rank 4 -> 4; 4 modes N=32 L=28 M=5 (seed): 5.5e-14 -> 2.7e-13, rank 4 -> 4; 4 modes N=32 L=28 M=5 eps=1e-17: 3.0e-13 -> 1.1e-13, rank 4 -> 4; 4 modes N=32 L=28 M=5 eps=1e-17 (seed): 5.4e-14 -> 2.7e-13, rank 4 -> 4; 4 modes N=16 L=8 M=6: 3.2e-15 -> 1.2e-14, rank 5 -> 5; 4 modes N=16 L=8 M=6 (seed): 4.3e-15 -> 1.8e-14, rank 5 -> 5; 4 modes N=16 L=8 M=6 eps=1e-17: 4.6e-11 -> 1.2e-15, rank 8 -> 8; 4 modes N=16 L=8 M=6 eps=1e-17 (seed): 5.6e-16 -> 4.7e-16, rank 8 -> 6; 4 modes + noise 1e-3 N=16 L=8 M=6: 1.3e-4 -> 1.3e-4, rank 8 -> 8; 4 modes + noise 1e-3 N=16 L=8 M=6 (seed): 1.3e-4 -> 1.3e-4, rank 8 -> 8; 4 modes N=63 L=31 M=6: 2.7e-15 -> 1.4e-15, rank 5 -> 5; 4 modes N=63 L=31 M=6 (seed): 4.3e-15 -> 2.9e-15, rank 5 -> 5; 4 modes N=63 L=31 M=6 eps=1e-17: 3.0e-15 -> 2.2e-16, rank 11 -> 11; 4 modes N=63 L=31 M=6 eps=1e-17 (seed): 2.7e-14 -> 1.1e-16, rank 11 -> 11; 4 modes + noise 1e-3 N=63 L=31 M=6: 3.5e-4 -> 3.5e-4, rank 11 -> 11; 4 modes + noise 1e-3 N=63 L=31 M=6 (seed): 3.2e-4 -> 3.2e-4, rank 11 -> 11; 4 modes N=100 L=50 M=6: 7.8e-16 -> 3.7e-15, rank 5 -> 5; 4 modes N=100 L=50 M=6 (seed): 3.9e-14 -> 1.1e-14, rank 5 -> 5; 4 modes N=100 L=50 M=6 eps=1e-17: 2.4e-15 -> 2.2e-16, rank 11 -> 11; 4 modes N=100 L=50 M=6 eps=1e-17 (seed): 1.3e-12 -> 1.4e-16, rank 11 -> 11; 4 modes + noise 1e-3 N=100 L=50 M=6: 2.9e-4 -> 2.9e-4, rank 11 -> 11; 4 modes + noise 1e-3 N=100 L=50 M=6 (seed): 3.0e-4 -> 3.0e-4, rank 11 -> 11; constant + 1e-6 0.9^k N=64: 5.6e-14 -> 4.2e-14, rank 3 -> 3 |
| b | 80 | 12 | 1.50 | 137 | 0/0 | 4 modes N=200 L=100 M=10 eps=1e-17: 2.2e-16 -> 3.3e-16, rank 15 -> 15; 4 modes N=200 L=100 M=10 eps=1e-17 (seed): 4.4e-10 -> 4.4e-16, rank 15 -> 15; 4 modes N=64 L=32 M=8 eps=1e-17: 6.3e-8 -> 4.4e-16, rank 13 -> 13; 4 modes N=64 L=32 M=8 eps=1e-17 (seed): 5.4e-16 -> 2.2e-16, rank 13 -> 13; 4 modes N=32 L=16 M=6 eps=1e-17: 9.4e-16 -> 8.3e-16, rank 11 -> 11; 4 modes N=32 L=16 M=6 eps=1e-17 (seed): 1.9e-15 -> 8.0e-16, rank 11 -> 11; 4 modes N=16 L=8 M=6 eps=1e-17: 4.6e-11 -> 1.3e-15, rank 8 -> 8; 4 modes N=16 L=8 M=6 eps=1e-17 (seed): 5.6e-16 -> 5.6e-16, rank 8 -> 8; 4 modes N=63 L=31 M=6 eps=1e-17: 3.0e-15 -> 3.3e-16, rank 11 -> 11; 4 modes N=63 L=31 M=6 eps=1e-17 (seed): 2.7e-14 -> 2.2e-16, rank 11 -> 11; 4 modes N=100 L=50 M=6 eps=1e-17: 2.4e-15 -> 2.2e-16, rank 11 -> 11; 4 modes N=100 L=50 M=6 eps=1e-17 (seed): 1.3e-12 -> 2.2e-16, rank 11 -> 11 |
| c t=1 | 76 | 16 | 2.00 | 0 | 10/32 | 4 modes N=200 L=100 M=10 eps=1e-17: 2.2e-16 -> 4.4e-16, rank 15 -> 5; 4 modes N=200 L=100 M=10 eps=1e-17 (seed): 4.4e-10 -> 3.3e-16, rank 15 -> 5; 4 modes N=64 L=32 M=8 eps=1e-17: 6.3e-8 -> 3.3e-16, rank 13 -> 5; 4 modes N=64 L=32 M=8 eps=1e-17 (seed): 5.4e-16 -> 3.7e-16, rank 13 -> 5; 4 modes N=32 L=16 M=6 eps=1e-17: 9.4e-16 -> 1.3e-15, rank 11 -> 5; 4 modes N=32 L=16 M=6 eps=1e-17 (seed): 1.9e-15 -> 6.2e-16, rank 11 -> 5; 4 modes N=32 L=28 M=5: 3.1e-13 -> 5.5e-14, rank 4 -> 4; 4 modes N=32 L=28 M=5 (seed): 5.5e-14 -> 5.9e-14, rank 4 -> 4; 4 modes N=32 L=28 M=5 eps=1e-17: 3.0e-13 -> 6.0e-14, rank 4 -> 4; 4 modes N=32 L=28 M=5 eps=1e-17 (seed): 5.4e-14 -> 6.3e-14, rank 4 -> 4; 4 modes N=16 L=8 M=6 eps=1e-17: 4.6e-11 -> 3.6e-16, rank 8 -> 5; 4 modes N=16 L=8 M=6 eps=1e-17 (seed): 5.6e-16 -> 1.0e-15, rank 8 -> 5; 4 modes N=63 L=31 M=6 eps=1e-17: 3.0e-15 -> 1.2e-16, rank 11 -> 5; 4 modes N=63 L=31 M=6 eps=1e-17 (seed): 2.7e-14 -> 2.2e-16, rank 11 -> 5; 4 modes N=100 L=50 M=6 eps=1e-17: 2.4e-15 -> 2.2e-16, rank 11 -> 5; 4 modes N=100 L=50 M=6 eps=1e-17 (seed): 1.3e-12 -> 4.4e-16, rank 11 -> 5 |
| c t=100 | 74 | 18 | 2.00 | 0 | 43/8 | sinc N=256 capped: 2.3e-12 -> 2.3e-12, rank 12 -> 12; sinc N=256 capped (seed): 2.3e-12 -> 2.3e-12, rank 12 -> 12; 4 modes N=200 L=100 M=10 eps=1e-17: 2.2e-16 -> 4.4e-16, rank 15 -> 5; 4 modes N=200 L=100 M=10 eps=1e-17 (seed): 4.4e-10 -> 3.3e-16, rank 15 -> 5; 4 modes N=64 L=32 M=8 eps=1e-17: 6.3e-8 -> 3.3e-16, rank 13 -> 5; 4 modes N=64 L=32 M=8 eps=1e-17 (seed): 5.4e-16 -> 3.7e-16, rank 13 -> 5; 4 modes N=32 L=16 M=6 eps=1e-17: 9.4e-16 -> 1.3e-15, rank 11 -> 5; 4 modes N=32 L=16 M=6 eps=1e-17 (seed): 1.9e-15 -> 6.2e-16, rank 11 -> 5; 4 modes N=32 L=28 M=5: 3.1e-13 -> 5.5e-14, rank 4 -> 4; 4 modes N=32 L=28 M=5 (seed): 5.5e-14 -> 5.9e-14, rank 4 -> 4; 4 modes N=32 L=28 M=5 eps=1e-17: 3.0e-13 -> 6.0e-14, rank 4 -> 4; 4 modes N=32 L=28 M=5 eps=1e-17 (seed): 5.4e-14 -> 6.3e-14, rank 4 -> 4; 4 modes N=16 L=8 M=6 eps=1e-17: 4.6e-11 -> 3.6e-16, rank 8 -> 5; 4 modes N=16 L=8 M=6 eps=1e-17 (seed): 5.6e-16 -> 1.0e-15, rank 8 -> 5; 4 modes N=63 L=31 M=6 eps=1e-17: 3.0e-15 -> 1.2e-16, rank 11 -> 5; 4 modes N=63 L=31 M=6 eps=1e-17 (seed): 2.7e-14 -> 2.2e-16, rank 11 -> 5; 4 modes N=100 L=50 M=6 eps=1e-17: 2.4e-15 -> 2.2e-16, rank 11 -> 5; 4 modes N=100 L=50 M=6 eps=1e-17 (seed): 1.3e-12 -> 4.4e-16, rank 11 -> 5 |
| c t=1e4 | 65 | 27 | 116.22 | 0 | 57/6 | sinc N=256: 8.6e-13 -> 2.3e-12, rank 12 -> 11; sinc N=256 (seed): 2.6e-11 -> 2.6e-12, rank 12 -> 11; sinc N=256 capped: 2.3e-12 -> 2.3e-12, rank 12 -> 11; sinc N=256 capped (seed): 2.3e-12 -> 2.4e-12, rank 12 -> 11; sinc N=512: 7.8e-13 -> 2.3e-12, rank 16 -> 15; sinc N=1024: 2.3e-13 -> 1.5e-12, rank 22 -> 21; sinc N=1024 (seed): 2.2e-13 -> 2.5e-11, rank 22 -> 21; sinc N=2048: 3.0e-13 -> 1.1e-12, rank 26 -> 25; sinc N=2048 (seed): 3.3e-13 -> 1.1e-12, rank 26 -> 25; sinc N=4096: 2.4e-13 -> 6.7e-13, rank 30 -> 29; sinc N=4096 (seed): 1.7e-12 -> 6.1e-13, rank 30 -> 29; 4 modes N=200 L=100 M=10 eps=1e-17: 2.2e-16 -> 4.4e-16, rank 15 -> 5; 4 modes N=200 L=100 M=10 eps=1e-17 (seed): 4.4e-10 -> 3.3e-16, rank 15 -> 5; 4 modes N=64 L=32 M=8 eps=1e-17: 6.3e-8 -> 3.3e-16, rank 13 -> 5; 4 modes N=64 L=32 M=8 eps=1e-17 (seed): 5.4e-16 -> 3.7e-16, rank 13 -> 5; 4 modes N=32 L=16 M=6 eps=1e-17: 9.4e-16 -> 1.3e-15, rank 11 -> 5; 4 modes N=32 L=16 M=6 eps=1e-17 (seed): 1.9e-15 -> 6.2e-16, rank 11 -> 5; 4 modes N=32 L=28 M=5: 3.1e-13 -> 5.5e-14, rank 4 -> 4; 4 modes N=32 L=28 M=5 (seed): 5.5e-14 -> 5.9e-14, rank 4 -> 4; 4 modes N=32 L=28 M=5 eps=1e-17: 3.0e-13 -> 6.0e-14, rank 4 -> 4; 4 modes N=32 L=28 M=5 eps=1e-17 (seed): 5.4e-14 -> 6.3e-14, rank 4 -> 4; 4 modes N=16 L=8 M=6 eps=1e-17: 4.6e-11 -> 3.6e-16, rank 8 -> 5; 4 modes N=16 L=8 M=6 eps=1e-17 (seed): 5.6e-16 -> 1.0e-15, rank 8 -> 5; 4 modes N=63 L=31 M=6 eps=1e-17: 3.0e-15 -> 1.2e-16, rank 11 -> 5; 4 modes N=63 L=31 M=6 eps=1e-17 (seed): 2.7e-14 -> 2.2e-16, rank 11 -> 5; 4 modes N=100 L=50 M=6 eps=1e-17: 2.4e-15 -> 2.2e-16, rank 11 -> 5; 4 modes N=100 L=50 M=6 eps=1e-17 (seed): 1.3e-12 -> 4.4e-16, rank 11 -> 5 |
| d t=1 | 76 | 16 | 2.00 | 19 | 10/32 | 4 modes N=200 L=100 M=10 eps=1e-17: 2.2e-16 -> 4.4e-16, rank 15 -> 5; 4 modes N=200 L=100 M=10 eps=1e-17 (seed): 4.4e-10 -> 3.3e-16, rank 15 -> 5; 4 modes N=64 L=32 M=8 eps=1e-17: 6.3e-8 -> 3.3e-16, rank 13 -> 5; 4 modes N=64 L=32 M=8 eps=1e-17 (seed): 5.4e-16 -> 3.7e-16, rank 13 -> 5; 4 modes N=32 L=16 M=6 eps=1e-17: 9.4e-16 -> 1.3e-15, rank 11 -> 5; 4 modes N=32 L=16 M=6 eps=1e-17 (seed): 1.9e-15 -> 6.2e-16, rank 11 -> 5; 4 modes N=32 L=28 M=5: 3.1e-13 -> 5.5e-14, rank 4 -> 4; 4 modes N=32 L=28 M=5 (seed): 5.5e-14 -> 5.9e-14, rank 4 -> 4; 4 modes N=32 L=28 M=5 eps=1e-17: 3.0e-13 -> 6.0e-14, rank 4 -> 4; 4 modes N=32 L=28 M=5 eps=1e-17 (seed): 5.4e-14 -> 6.3e-14, rank 4 -> 4; 4 modes N=16 L=8 M=6 eps=1e-17: 4.6e-11 -> 3.6e-16, rank 8 -> 5; 4 modes N=16 L=8 M=6 eps=1e-17 (seed): 5.6e-16 -> 1.0e-15, rank 8 -> 5; 4 modes N=63 L=31 M=6 eps=1e-17: 3.0e-15 -> 1.2e-16, rank 11 -> 5; 4 modes N=63 L=31 M=6 eps=1e-17 (seed): 2.7e-14 -> 2.2e-16, rank 11 -> 5; 4 modes N=100 L=50 M=6 eps=1e-17: 2.4e-15 -> 2.2e-16, rank 11 -> 5; 4 modes N=100 L=50 M=6 eps=1e-17 (seed): 1.3e-12 -> 4.4e-16, rank 11 -> 5 |
| d t=100 | 74 | 18 | 2.00 | 5 | 43/8 | sinc N=256 capped: 2.3e-12 -> 2.3e-12, rank 12 -> 12; sinc N=256 capped (seed): 2.3e-12 -> 2.3e-12, rank 12 -> 12; 4 modes N=200 L=100 M=10 eps=1e-17: 2.2e-16 -> 4.4e-16, rank 15 -> 5; 4 modes N=200 L=100 M=10 eps=1e-17 (seed): 4.4e-10 -> 3.3e-16, rank 15 -> 5; 4 modes N=64 L=32 M=8 eps=1e-17: 6.3e-8 -> 3.3e-16, rank 13 -> 5; 4 modes N=64 L=32 M=8 eps=1e-17 (seed): 5.4e-16 -> 3.7e-16, rank 13 -> 5; 4 modes N=32 L=16 M=6 eps=1e-17: 9.4e-16 -> 1.3e-15, rank 11 -> 5; 4 modes N=32 L=16 M=6 eps=1e-17 (seed): 1.9e-15 -> 6.2e-16, rank 11 -> 5; 4 modes N=32 L=28 M=5: 3.1e-13 -> 5.5e-14, rank 4 -> 4; 4 modes N=32 L=28 M=5 (seed): 5.5e-14 -> 5.9e-14, rank 4 -> 4; 4 modes N=32 L=28 M=5 eps=1e-17: 3.0e-13 -> 6.0e-14, rank 4 -> 4; 4 modes N=32 L=28 M=5 eps=1e-17 (seed): 5.4e-14 -> 6.3e-14, rank 4 -> 4; 4 modes N=16 L=8 M=6 eps=1e-17: 4.6e-11 -> 3.6e-16, rank 8 -> 5; 4 modes N=16 L=8 M=6 eps=1e-17 (seed): 5.6e-16 -> 1.0e-15, rank 8 -> 5; 4 modes N=63 L=31 M=6 eps=1e-17: 3.0e-15 -> 1.2e-16, rank 11 -> 5; 4 modes N=63 L=31 M=6 eps=1e-17 (seed): 2.7e-14 -> 2.2e-16, rank 11 -> 5; 4 modes N=100 L=50 M=6 eps=1e-17: 2.4e-15 -> 2.2e-16, rank 11 -> 5; 4 modes N=100 L=50 M=6 eps=1e-17 (seed): 1.3e-12 -> 4.4e-16, rank 11 -> 5 |
| e | 80 | 12 | 1.50 | 137 | 0/0 | 4 modes N=200 L=100 M=10 eps=1e-17: 2.2e-16 -> 3.3e-16, rank 15 -> 15; 4 modes N=200 L=100 M=10 eps=1e-17 (seed): 4.4e-10 -> 4.4e-16, rank 15 -> 15; 4 modes N=64 L=32 M=8 eps=1e-17: 6.3e-8 -> 4.4e-16, rank 13 -> 13; 4 modes N=64 L=32 M=8 eps=1e-17 (seed): 5.4e-16 -> 2.2e-16, rank 13 -> 13; 4 modes N=32 L=16 M=6 eps=1e-17: 9.4e-16 -> 8.3e-16, rank 11 -> 11; 4 modes N=32 L=16 M=6 eps=1e-17 (seed): 1.9e-15 -> 8.0e-16, rank 11 -> 11; 4 modes N=16 L=8 M=6 eps=1e-17: 4.6e-11 -> 1.3e-15, rank 8 -> 8; 4 modes N=16 L=8 M=6 eps=1e-17 (seed): 5.6e-16 -> 5.6e-16, rank 8 -> 8; 4 modes N=63 L=31 M=6 eps=1e-17: 3.0e-15 -> 3.3e-16, rank 11 -> 11; 4 modes N=63 L=31 M=6 eps=1e-17 (seed): 2.7e-14 -> 2.2e-16, rank 11 -> 11; 4 modes N=100 L=50 M=6 eps=1e-17: 2.4e-15 -> 2.2e-16, rank 11 -> 11; 4 modes N=100 L=50 M=6 eps=1e-17 (seed): 1.3e-12 -> 2.2e-16, rank 11 -> 11 |

Master on these fits (default start): 
<!-- sinc N=256: error 8.6e-13, rank 12, defect Q 8.9e-16 -->
<!-- sinc N=256 capped: error 2.3e-12, rank 12, defect Q 8.9e-16 -->
<!-- sinc N=512: error 7.8e-13, rank 16, defect Q 1.7e-15 -->
<!-- sinc N=512 capped: error 1.5e-6, rank 15, defect Q 1.7e-15 -->
<!-- sinc N=1024: error 2.3e-13, rank 22, defect Q 1.8e-15 -->
<!-- sinc N=1024 capped: error 1.9e-5, rank 15, defect Q 1.8e-15 -->
<!-- sinc N=2048: error 3.0e-13, rank 26, defect Q 2.7e-15 -->
<!-- sinc N=2048 capped: error 9.2e-5, rank 15, defect Q 2.7e-15 -->
<!-- sinc N=4096: error 2.4e-13, rank 30, defect Q 4.3e-15 -->
<!-- sinc N=4096 capped: error 2.6e-4, rank 15, defect Q 3.7e-15 -->
<!-- gaussian 1e-6/1e-3: error 2.8e-7, rank 8, defect Q 1.3e-15 -->
<!-- 1/(1+x) 1e-6/1e-3: error 4.1e-7, rank 9, defect Q 7.8e-16 -->
<!-- gaussian tight: error 4.2e-10, rank 14, defect Q 1.3e-15 -->
<!-- 1/(1+x) tight: error 2.6e-12, rank 15, defect Q 8.9e-16 -->
<!-- 4 modes N=200 L=100 M=10: error 5.7e-14, rank 5, defect Q 8.9e-16 -->
<!-- 4 modes N=200 L=100 M=10 eps=1e-17: error 2.2e-16, rank 15, defect Q 3.9e-9 -->
<!-- 4 modes + noise 1e-3 N=200 L=100 M=10: error 3.0e-4, rank 15, defect Q 1.1e-15 -->
<!-- 4 modes N=64 L=32 M=8: error 3.1e-15, rank 5, defect Q 6.7e-16 -->
<!-- 4 modes N=64 L=32 M=8 eps=1e-17: error 6.3e-8, rank 13, defect Q 9.9e-1 -->
<!-- 4 modes + noise 1e-3 N=64 L=32 M=8: error 3.4e-4, rank 13, defect Q 5.6e-16 -->
<!-- 4 modes N=32 L=16 M=6: error 2.5e-15, rank 5, defect Q 2.2e-16 -->
<!-- 4 modes N=32 L=16 M=6 eps=1e-17: error 9.4e-16, rank 11, defect Q 1.5e-8 -->
<!-- 4 modes + noise 1e-3 N=32 L=16 M=6: error 2.8e-4, rank 11, defect Q 4.4e-16 -->
<!-- 4 modes N=32 L=4 M=4: error 9.5e-15, rank 4, defect Q 6.7e-16 -->
<!-- 4 modes N=32 L=4 M=4 eps=1e-17: error 8.5e-15, rank 4, defect Q 6.7e-16 -->
<!-- 4 modes + noise 1e-3 N=32 L=4 M=4: error 3.1e-3, rank 4, defect Q 3.3e-16 -->
<!-- 4 modes N=32 L=5 M=4: error 5.8e-15, rank 5, defect Q 4.4e-16 -->
<!-- 4 modes N=32 L=5 M=4 eps=1e-17: error 9.7e-16, rank 5, defect Q 4.4e-16 -->
<!-- 4 modes + noise 1e-3 N=32 L=5 M=4: error 8.3e-4, rank 5, defect Q 2.2e-16 -->
<!-- 4 modes N=32 L=28 M=5: error 3.1e-13, rank 4, defect Q 2.2e-16 -->
<!-- 4 modes N=32 L=28 M=5 eps=1e-17: error 3.0e-13, rank 4, defect Q 2.2e-16 -->
<!-- 4 modes + noise 1e-3 N=32 L=28 M=5: error NaN, rank 5, defect Q 3.3e-16 -->
<!-- 4 modes N=16 L=8 M=6: error 3.2e-15, rank 5, defect Q 3.3e-16 -->
<!-- 4 modes N=16 L=8 M=6 eps=1e-17: error 4.6e-11, rank 8, defect Q 1.9e-7 -->
<!-- 4 modes + noise 1e-3 N=16 L=8 M=6: error 1.3e-4, rank 8, defect Q 3.3e-16 -->
<!-- 4 modes N=63 L=31 M=6: error 2.7e-15, rank 5, defect Q 4.4e-16 -->
<!-- 4 modes N=63 L=31 M=6 eps=1e-17: error 3.0e-15, rank 11, defect Q 7.3e-12 -->
<!-- 4 modes + noise 1e-3 N=63 L=31 M=6: error 3.5e-4, rank 11, defect Q 5.6e-16 -->
<!-- 4 modes N=100 L=50 M=6: error 7.8e-16, rank 5, defect Q 6.7e-16 -->
<!-- 4 modes N=100 L=50 M=6 eps=1e-17: error 2.4e-15, rank 11, defect Q 4.0e-12 -->
<!-- 4 modes + noise 1e-3 N=100 L=50 M=6: error 2.9e-4, rank 11, defect Q 6.7e-16 -->
<!-- constant N=63: error 7.1e-15, rank 2, defect Q 4.4e-16 -->
<!-- constant N=65: error 1.8e-14, rank 2, defect Q 5.6e-16 -->
<!-- constant N=100: error 6.7e-14, rank 2, defect Q 6.7e-16 -->
<!-- constant N=200: error 1.4e-13, rank 2, defect Q 1.1e-15 -->
<!-- constant + 1e-6 0.9^k N=64: error 5.6e-14, rank 3, defect Q 4.4e-16 -->

### c64: 92 fits without a breakdown (two starting vectors each) against master

| candidate | bit-identical | differing | worst error / error of master | 2nd passes | stops alpha/beta | fits that differ (error master -> candidate, rank) |
|---|---|---|---|---|---|---|
| a | 7 | 85 | inf | 0 | 0/0 | sinc N=256: 1.4e-11 -> 1.1e-13, rank 12 -> 12; sinc N=256 (seed): 1.2e-11 -> 3.7e-12, rank 12 -> 12; sinc N=256 capped: 2.5e-12 -> 2.4e-12, rank 12 -> 12; sinc N=256 capped (seed): 2.3e-12 -> 2.3e-12, rank 12 -> 12; sinc N=512: 3.1e-12 -> 2.3e-12, rank 15 -> 15; sinc N=512 (seed): 2.7e-12 -> 1.8e-12, rank 15 -> 15; sinc N=512 capped: 1.5e-6 -> 1.5e-6, rank 15 -> 15; sinc N=512 capped (seed): 1.5e-6 -> 1.5e-6, rank 15 -> 15; sinc N=1024: 2.2e-13 -> 2.1e-13, rank 22 -> 22; sinc N=1024 (seed): 2.1e-13 -> 2.2e-13, rank 22 -> 22; sinc N=1024 capped: 1.9e-5 -> 1.9e-5, rank 15 -> 15; sinc N=1024 capped (seed): 1.9e-5 -> 1.9e-5, rank 15 -> 15; sinc N=2048: 2.5e-13 -> 4.0e-13, rank 26 -> 26; sinc N=2048 (seed): 2.3e-13 -> 2.5e-13, rank 26 -> 26; sinc N=2048 capped: 9.2e-5 -> 9.2e-5, rank 15 -> 15; sinc N=2048 capped (seed): 9.2e-5 -> 9.2e-5, rank 15 -> 15; sinc N=4096: 2.1e-13 -> 2.1e-13, rank 30 -> 30; sinc N=4096 (seed): 1.7e-13 -> 2.0e-13, rank 30 -> 30; sinc N=4096 capped: 2.6e-4 -> 2.6e-4, rank 15 -> 15; sinc N=4096 capped (seed): 2.6e-4 -> 2.6e-4, rank 15 -> 15; gaussian 1e-6/1e-3: 2.6e-7 -> 2.6e-7, rank 8 -> 8; gaussian 1e-6/1e-3 (seed): 2.6e-7 -> 2.6e-7, rank 8 -> 8; 1/(1+x) 1e-6/1e-3: 4.1e-7 -> 4.1e-7, rank 9 -> 9; 1/(1+x) 1e-6/1e-3 (seed): 3.3e-7 -> 3.3e-7, rank 9 -> 9; gaussian tight: 1.2e-9 -> 1.9e-9, rank 14 -> 14; gaussian tight (seed): 6.4e-10 -> 1.1e-9, rank 14 -> 14; 1/(1+x) tight: 2.3e-12 -> 1.1e-12, rank 15 -> 15; 1/(1+x) tight (seed): 1.4e-12 -> 1.3e-12, rank 15 -> 15; 4 modes N=200 L=100 M=10: 1.8e-15 -> 7.2e-15, rank 5 -> 5; 4 modes N=200 L=100 M=10 (seed): 5.6e-16 -> 9.2e-16, rank 5 -> 5; 4 modes N=200 L=100 M=10 eps=1e-17: 2.5e-12 -> 6.5e-16, rank 15 -> 15; 4 modes N=200 L=100 M=10 eps=1e-17 (seed): 1.3e-13 -> 2.0e-15, rank 15 -> 15; 4 modes + noise 1e-3 N=200 L=100 M=10: 3.4e-4 -> 3.4e-4, rank 15 -> 15; 4 modes + noise 1e-3 N=200 L=100 M=10 (seed): 3.7e-4 -> 3.7e-4, rank 15 -> 15; 4 modes N=64 L=32 M=8: 2.4e-15 -> 1.9e-15, rank 5 -> 5; 4 modes N=64 L=32 M=8 (seed): 1.2e-15 -> 2.3e-15, rank 5 -> 5; 4 modes N=64 L=32 M=8 eps=1e-17: 1.3e-15 -> 4.4e-16, rank 13 -> 13; 4 modes N=64 L=32 M=8 eps=1e-17 (seed): 1.5e-14 -> 7.3e-16, rank 13 -> 13; 4 modes + noise 1e-3 N=64 L=32 M=8: 3.3e-4 -> 3.3e-4, rank 13 -> 13; 4 modes + noise 1e-3 N=64 L=32 M=8 (seed): 3.2e-4 -> 3.2e-4, rank 13 -> 13; 4 modes N=32 L=16 M=6: 1.3e-15 -> 1.3e-15, rank 5 -> 5; 4 modes N=32 L=16 M=6 (seed): 8.9e-16 -> 1.1e-15, rank 5 -> 5; 4 modes N=32 L=16 M=6 eps=1e-17: 1.4e-15 -> 8.5e-16, rank 11 -> 11; 4 modes N=32 L=16 M=6 eps=1e-17 (seed): 7.4e-15 -> 8.6e-16, rank 11 -> 11; 4 modes + noise 1e-3 N=32 L=16 M=6: 3.4e-4 -> 3.4e-4, rank 11 -> 11; 4 modes + noise 1e-3 N=32 L=16 M=6 (seed): 3.4e-4 -> 3.4e-4, rank 11 -> 11; 4 modes N=32 L=4 M=4: 2.9e-15 -> 2.1e-15, rank 4 -> 4; 4 modes N=32 L=4 M=4 (seed): 1.4e-15 -> 9.1e-16, rank 4 -> 4; 4 modes N=32 L=4 M=4 eps=1e-17: 3.1e-15 -> 2.4e-15, rank 4 -> 4; 4 modes N=32 L=4 M=4 eps=1e-17 (seed): 1.4e-15 -> 8.0e-16, rank 4 -> 4; 4 modes + noise 1e-3 N=32 L=4 M=4: 3.7e-4 -> 3.7e-4, rank 4 -> 4; 4 modes + noise 1e-3 N=32 L=4 M=4 (seed): 3.7e-4 -> 3.7e-4, rank 4 -> 4; 4 modes N=32 L=5 M=4: 2.3e-15 -> 1.7e-15, rank 5 -> 5; 4 modes N=32 L=5 M=4 (seed): 2.5e-15 -> 3.1e-15, rank 5 -> 5; 4 modes N=32 L=5 M=4 eps=1e-17: 2.2e-15 -> 1.5e-15, rank 5 -> 5; 4 modes N=32 L=5 M=4 eps=1e-17 (seed): 2.3e-15 -> 2.9e-15, rank 5 -> 5; 4 modes + noise 1e-3 N=32 L=5 M=4: 3.0e-4 -> 3.0e-4, rank 5 -> 5; 4 modes + noise 1e-3 N=32 L=5 M=4 (seed): 3.0e-4 -> 3.0e-4, rank 5 -> 5; 4 modes N=32 L=28 M=5: 1.5e-15 -> 1.7e-15, rank 4 -> 4; 4 modes N=32 L=28 M=5 (seed): 2.3e-15 -> 4.4e-15, rank 4 -> 4; 4 modes N=32 L=28 M=5 eps=1e-17: 1.6e-15 -> 1.7e-15, rank 4 -> 4; 4 modes N=32 L=28 M=5 eps=1e-17 (seed): 2.3e-15 -> 4.3e-15, rank 4 -> 4; 4 modes + noise 1e-3 N=32 L=28 M=5 (seed): 3.8e-1 -> NaN, rank 5 -> 5; 4 modes N=16 L=8 M=6: 6.2e-16 -> 9.2e-16, rank 5 -> 5; 4 modes N=16 L=8 M=6 (seed): 1.1e-15 -> 1.0e-15, rank 5 -> 5; 4 modes N=16 L=8 M=6 eps=1e-17: 6.6e-16 -> 3.3e-16, rank 8 -> 8; 4 modes N=16 L=8 M=6 eps=1e-17 (seed): 3.0e-14 -> 5.7e-16, rank 8 -> 8; 4 modes + noise 1e-3 N=16 L=8 M=6: 2.8e-4 -> 2.8e-4, rank 8 -> 8; 4 modes + noise 1e-3 N=16 L=8 M=6 (seed): 2.8e-4 -> 2.8e-4, rank 8 -> 8; 4 modes N=63 L=31 M=6: 1.5e-15 -> 1.6e-15, rank 5 -> 5; 4 modes N=63 L=31 M=6 (seed): 1.7e-15 -> 1.7e-15, rank 5 -> 5; 4 modes N=63 L=31 M=6 eps=1e-17: 2.3e-13 -> 2.9e-15, rank 11 -> 11; 4 modes N=63 L=31 M=6 eps=1e-17 (seed): 1.5e-13 -> 1.9e-15, rank 11 -> 11; 4 modes + noise 1e-3 N=63 L=31 M=6: 3.2e-4 -> 3.2e-4, rank 11 -> 11; 4 modes + noise 1e-3 N=63 L=31 M=6 (seed): 3.2e-4 -> 3.2e-4, rank 11 -> 11; 4 modes N=100 L=50 M=6: 1.5e-15 -> 1.2e-15, rank 5 -> 5; 4 modes N=100 L=50 M=6 (seed): 3.3e-15 -> 2.9e-15, rank 5 -> 5; 4 modes N=100 L=50 M=6 eps=1e-17: 7.7e-14 -> 6.3e-16, rank 11 -> 11; 4 modes N=100 L=50 M=6 eps=1e-17 (seed): 5.5e-15 -> 1.1e-15, rank 11 -> 11; 4 modes + noise 1e-3 N=100 L=50 M=6: 3.5e-4 -> 3.5e-4, rank 11 -> 11; 4 modes + noise 1e-3 N=100 L=50 M=6 (seed): 3.4e-4 -> 3.4e-4, rank 11 -> 11; constant N=100 (seed): 1.5e-16 -> 1.2e-16, rank 2 -> 2; constant N=200 (seed): 3.3e-16 -> 4.0e-16, rank 2 -> 2; constant + 1e-6 0.9^k N=64: 2.7e-15 -> 1.6e-14, rank 3 -> 3; constant + 1e-6 0.9^k N=64 (seed): 1.3e-13 -> 1.1e-13, rank 3 -> 3 |
| b | 80 | 12 | 0.78 | 164 | 0/0 | 4 modes N=200 L=100 M=10 eps=1e-17: 2.5e-12 -> 4.4e-16, rank 15 -> 15; 4 modes N=200 L=100 M=10 eps=1e-17 (seed): 1.3e-13 -> 2.0e-15, rank 15 -> 15; 4 modes N=64 L=32 M=8 eps=1e-17: 1.3e-15 -> 8.9e-16, rank 13 -> 13; 4 modes N=64 L=32 M=8 eps=1e-17 (seed): 1.5e-14 -> 1.5e-15, rank 13 -> 13; 4 modes N=32 L=16 M=6 eps=1e-17: 1.4e-15 -> 7.0e-16, rank 11 -> 11; 4 modes N=32 L=16 M=6 eps=1e-17 (seed): 7.4e-15 -> 1.3e-15, rank 11 -> 11; 4 modes N=16 L=8 M=6 eps=1e-17: 6.6e-16 -> 5.1e-16, rank 8 -> 8; 4 modes N=16 L=8 M=6 eps=1e-17 (seed): 3.0e-14 -> 1.1e-15, rank 8 -> 8; 4 modes N=63 L=31 M=6 eps=1e-17: 2.3e-13 -> 1.6e-15, rank 11 -> 11; 4 modes N=63 L=31 M=6 eps=1e-17 (seed): 1.5e-13 -> 5.7e-16, rank 11 -> 11; 4 modes N=100 L=50 M=6 eps=1e-17: 7.7e-14 -> 1.1e-15, rank 11 -> 11; 4 modes N=100 L=50 M=6 eps=1e-17 (seed): 5.5e-15 -> 4.2e-16, rank 11 -> 11 |
| c t=1 | 72 | 20 | 1.68 | 0 | 17/29 | 4 modes N=200 L=100 M=10 eps=1e-17: 2.5e-12 -> 1.1e-15, rank 15 -> 5; 4 modes N=200 L=100 M=10 eps=1e-17 (seed): 1.3e-13 -> 5.1e-16, rank 15 -> 5; 4 modes N=64 L=32 M=8 eps=1e-17: 1.3e-15 -> 2.1e-15, rank 13 -> 5; 4 modes N=64 L=32 M=8 eps=1e-17 (seed): 1.5e-14 -> 1.1e-15, rank 13 -> 5; 4 modes N=32 L=16 M=6 eps=1e-17: 1.4e-15 -> 1.4e-15, rank 11 -> 5; 4 modes N=32 L=16 M=6 eps=1e-17 (seed): 7.4e-15 -> 6.9e-16, rank 11 -> 5; 4 modes N=32 L=5 M=4: 2.3e-15 -> 8.3e-16, rank 5 -> 5; 4 modes N=32 L=5 M=4 (seed): 2.5e-15 -> 2.2e-15, rank 5 -> 5; 4 modes N=32 L=5 M=4 eps=1e-17: 2.2e-15 -> 9.5e-16, rank 5 -> 5; 4 modes N=32 L=5 M=4 eps=1e-17 (seed): 2.3e-15 -> 2.0e-15, rank 5 -> 5; 4 modes N=32 L=28 M=5: 1.5e-15 -> 1.2e-15, rank 4 -> 4; 4 modes N=32 L=28 M=5 (seed): 2.3e-15 -> 1.0e-15, rank 4 -> 4; 4 modes N=32 L=28 M=5 eps=1e-17: 1.6e-15 -> 1.2e-15, rank 4 -> 4; 4 modes N=32 L=28 M=5 eps=1e-17 (seed): 2.3e-15 -> 1.0e-15, rank 4 -> 4; 4 modes N=16 L=8 M=6 eps=1e-17: 6.6e-16 -> 3.0e-16, rank 8 -> 5; 4 modes N=16 L=8 M=6 eps=1e-17 (seed): 3.0e-14 -> 1.3e-15, rank 8 -> 5; 4 modes N=63 L=31 M=6 eps=1e-17: 2.3e-13 -> 1.1e-15, rank 11 -> 5; 4 modes N=63 L=31 M=6 eps=1e-17 (seed): 1.5e-13 -> 1.3e-15, rank 11 -> 5; 4 modes N=100 L=50 M=6 eps=1e-17: 7.7e-14 -> 1.0e-15, rank 11 -> 5; 4 modes N=100 L=50 M=6 eps=1e-17 (seed): 5.5e-15 -> 3.5e-15, rank 11 -> 5 |
| c t=100 | 70 | 22 | 1.68 | 0 | 46/4 | sinc N=256 capped: 2.5e-12 -> 2.5e-12, rank 12 -> 12; sinc N=256 capped (seed): 2.3e-12 -> 2.3e-12, rank 12 -> 12; 4 modes N=200 L=100 M=10 eps=1e-17: 2.5e-12 -> 1.1e-15, rank 15 -> 5; 4 modes N=200 L=100 M=10 eps=1e-17 (seed): 1.3e-13 -> 5.1e-16, rank 15 -> 5; 4 modes N=64 L=32 M=8 eps=1e-17: 1.3e-15 -> 2.1e-15, rank 13 -> 5; 4 modes N=64 L=32 M=8 eps=1e-17 (seed): 1.5e-14 -> 1.1e-15, rank 13 -> 5; 4 modes N=32 L=16 M=6 eps=1e-17: 1.4e-15 -> 1.4e-15, rank 11 -> 5; 4 modes N=32 L=16 M=6 eps=1e-17 (seed): 7.4e-15 -> 6.9e-16, rank 11 -> 5; 4 modes N=32 L=5 M=4: 2.3e-15 -> 8.3e-16, rank 5 -> 5; 4 modes N=32 L=5 M=4 (seed): 2.5e-15 -> 2.2e-15, rank 5 -> 5; 4 modes N=32 L=5 M=4 eps=1e-17: 2.2e-15 -> 9.5e-16, rank 5 -> 5; 4 modes N=32 L=5 M=4 eps=1e-17 (seed): 2.3e-15 -> 2.0e-15, rank 5 -> 5; 4 modes N=32 L=28 M=5: 1.5e-15 -> 1.2e-15, rank 4 -> 4; 4 modes N=32 L=28 M=5 (seed): 2.3e-15 -> 1.0e-15, rank 4 -> 4; 4 modes N=32 L=28 M=5 eps=1e-17: 1.6e-15 -> 1.2e-15, rank 4 -> 4; 4 modes N=32 L=28 M=5 eps=1e-17 (seed): 2.3e-15 -> 1.0e-15, rank 4 -> 4; 4 modes N=16 L=8 M=6 eps=1e-17: 6.6e-16 -> 3.0e-16, rank 8 -> 5; 4 modes N=16 L=8 M=6 eps=1e-17 (seed): 3.0e-14 -> 1.3e-15, rank 8 -> 5; 4 modes N=63 L=31 M=6 eps=1e-17: 2.3e-13 -> 1.1e-15, rank 11 -> 5; 4 modes N=63 L=31 M=6 eps=1e-17 (seed): 1.5e-13 -> 1.3e-15, rank 11 -> 5; 4 modes N=100 L=50 M=6 eps=1e-17: 7.7e-14 -> 1.0e-15, rank 11 -> 5; 4 modes N=100 L=50 M=6 eps=1e-17 (seed): 5.5e-15 -> 3.5e-15, rank 11 -> 5 |
| c t=1e4 | 62 | 30 | 9.61 | 0 | 54/10 | sinc N=256: 1.4e-11 -> 4.6e-12, rank 12 -> 11; sinc N=256 (seed): 1.2e-11 -> 2.4e-12, rank 12 -> 11; sinc N=256 capped: 2.5e-12 -> 2.4e-12, rank 12 -> 11; sinc N=256 capped (seed): 2.3e-12 -> 2.4e-12, rank 12 -> 11; sinc N=1024: 2.2e-13 -> 1.4e-12, rank 22 -> 21; sinc N=1024 (seed): 2.1e-13 -> 1.4e-12, rank 22 -> 21; sinc N=2048: 2.5e-13 -> 1.0e-12, rank 26 -> 25; sinc N=2048 (seed): 2.3e-13 -> 9.8e-13, rank 26 -> 25; sinc N=4096: 2.1e-13 -> 7.0e-13, rank 30 -> 29; sinc N=4096 (seed): 1.7e-13 -> 1.7e-12, rank 30 -> 29; 4 modes N=200 L=100 M=10 eps=1e-17: 2.5e-12 -> 1.1e-15, rank 15 -> 5; 4 modes N=200 L=100 M=10 eps=1e-17 (seed): 1.3e-13 -> 5.1e-16, rank 15 -> 5; 4 modes N=64 L=32 M=8 eps=1e-17: 1.3e-15 -> 2.1e-15, rank 13 -> 5; 4 modes N=64 L=32 M=8 eps=1e-17 (seed): 1.5e-14 -> 1.1e-15, rank 13 -> 5; 4 modes N=32 L=16 M=6 eps=1e-17: 1.4e-15 -> 1.4e-15, rank 11 -> 5; 4 modes N=32 L=16 M=6 eps=1e-17 (seed): 7.4e-15 -> 6.9e-16, rank 11 -> 5; 4 modes N=32 L=5 M=4: 2.3e-15 -> 8.3e-16, rank 5 -> 5; 4 modes N=32 L=5 M=4 (seed): 2.5e-15 -> 2.2e-15, rank 5 -> 5; 4 modes N=32 L=5 M=4 eps=1e-17: 2.2e-15 -> 9.5e-16, rank 5 -> 5; 4 modes N=32 L=5 M=4 eps=1e-17 (seed): 2.3e-15 -> 2.0e-15, rank 5 -> 5; 4 modes N=32 L=28 M=5: 1.5e-15 -> 1.2e-15, rank 4 -> 4; 4 modes N=32 L=28 M=5 (seed): 2.3e-15 -> 1.0e-15, rank 4 -> 4; 4 modes N=32 L=28 M=5 eps=1e-17: 1.6e-15 -> 1.2e-15, rank 4 -> 4; 4 modes N=32 L=28 M=5 eps=1e-17 (seed): 2.3e-15 -> 1.0e-15, rank 4 -> 4; 4 modes N=16 L=8 M=6 eps=1e-17: 6.6e-16 -> 3.0e-16, rank 8 -> 5; 4 modes N=16 L=8 M=6 eps=1e-17 (seed): 3.0e-14 -> 1.3e-15, rank 8 -> 5; 4 modes N=63 L=31 M=6 eps=1e-17: 2.3e-13 -> 1.1e-15, rank 11 -> 5; 4 modes N=63 L=31 M=6 eps=1e-17 (seed): 1.5e-13 -> 1.3e-15, rank 11 -> 5; 4 modes N=100 L=50 M=6 eps=1e-17: 7.7e-14 -> 1.0e-15, rank 11 -> 5; 4 modes N=100 L=50 M=6 eps=1e-17 (seed): 5.5e-15 -> 3.5e-15, rank 11 -> 5 |
| d t=1 | 72 | 20 | 1.68 | 28 | 17/29 | 4 modes N=200 L=100 M=10 eps=1e-17: 2.5e-12 -> 1.1e-15, rank 15 -> 5; 4 modes N=200 L=100 M=10 eps=1e-17 (seed): 1.3e-13 -> 5.1e-16, rank 15 -> 5; 4 modes N=64 L=32 M=8 eps=1e-17: 1.3e-15 -> 2.1e-15, rank 13 -> 5; 4 modes N=64 L=32 M=8 eps=1e-17 (seed): 1.5e-14 -> 1.1e-15, rank 13 -> 5; 4 modes N=32 L=16 M=6 eps=1e-17: 1.4e-15 -> 1.4e-15, rank 11 -> 5; 4 modes N=32 L=16 M=6 eps=1e-17 (seed): 7.4e-15 -> 6.9e-16, rank 11 -> 5; 4 modes N=32 L=5 M=4: 2.3e-15 -> 8.3e-16, rank 5 -> 5; 4 modes N=32 L=5 M=4 (seed): 2.5e-15 -> 2.2e-15, rank 5 -> 5; 4 modes N=32 L=5 M=4 eps=1e-17: 2.2e-15 -> 9.5e-16, rank 5 -> 5; 4 modes N=32 L=5 M=4 eps=1e-17 (seed): 2.3e-15 -> 2.0e-15, rank 5 -> 5; 4 modes N=32 L=28 M=5: 1.5e-15 -> 1.2e-15, rank 4 -> 4; 4 modes N=32 L=28 M=5 (seed): 2.3e-15 -> 1.0e-15, rank 4 -> 4; 4 modes N=32 L=28 M=5 eps=1e-17: 1.6e-15 -> 1.2e-15, rank 4 -> 4; 4 modes N=32 L=28 M=5 eps=1e-17 (seed): 2.3e-15 -> 1.0e-15, rank 4 -> 4; 4 modes N=16 L=8 M=6 eps=1e-17: 6.6e-16 -> 3.0e-16, rank 8 -> 5; 4 modes N=16 L=8 M=6 eps=1e-17 (seed): 3.0e-14 -> 1.3e-15, rank 8 -> 5; 4 modes N=63 L=31 M=6 eps=1e-17: 2.3e-13 -> 1.1e-15, rank 11 -> 5; 4 modes N=63 L=31 M=6 eps=1e-17 (seed): 1.5e-13 -> 1.3e-15, rank 11 -> 5; 4 modes N=100 L=50 M=6 eps=1e-17: 7.7e-14 -> 1.0e-15, rank 11 -> 5; 4 modes N=100 L=50 M=6 eps=1e-17 (seed): 5.5e-15 -> 3.5e-15, rank 11 -> 5 |
| d t=100 | 70 | 22 | 1.68 | 10 | 46/4 | sinc N=256 capped: 2.5e-12 -> 2.5e-12, rank 12 -> 12; sinc N=256 capped (seed): 2.3e-12 -> 2.3e-12, rank 12 -> 12; 4 modes N=200 L=100 M=10 eps=1e-17: 2.5e-12 -> 1.1e-15, rank 15 -> 5; 4 modes N=200 L=100 M=10 eps=1e-17 (seed): 1.3e-13 -> 5.1e-16, rank 15 -> 5; 4 modes N=64 L=32 M=8 eps=1e-17: 1.3e-15 -> 2.1e-15, rank 13 -> 5; 4 modes N=64 L=32 M=8 eps=1e-17 (seed): 1.5e-14 -> 1.1e-15, rank 13 -> 5; 4 modes N=32 L=16 M=6 eps=1e-17: 1.4e-15 -> 1.4e-15, rank 11 -> 5; 4 modes N=32 L=16 M=6 eps=1e-17 (seed): 7.4e-15 -> 6.9e-16, rank 11 -> 5; 4 modes N=32 L=5 M=4: 2.3e-15 -> 8.3e-16, rank 5 -> 5; 4 modes N=32 L=5 M=4 (seed): 2.5e-15 -> 2.2e-15, rank 5 -> 5; 4 modes N=32 L=5 M=4 eps=1e-17: 2.2e-15 -> 9.5e-16, rank 5 -> 5; 4 modes N=32 L=5 M=4 eps=1e-17 (seed): 2.3e-15 -> 2.0e-15, rank 5 -> 5; 4 modes N=32 L=28 M=5: 1.5e-15 -> 1.2e-15, rank 4 -> 4; 4 modes N=32 L=28 M=5 (seed): 2.3e-15 -> 1.0e-15, rank 4 -> 4; 4 modes N=32 L=28 M=5 eps=1e-17: 1.6e-15 -> 1.2e-15, rank 4 -> 4; 4 modes N=32 L=28 M=5 eps=1e-17 (seed): 2.3e-15 -> 1.0e-15, rank 4 -> 4; 4 modes N=16 L=8 M=6 eps=1e-17: 6.6e-16 -> 3.0e-16, rank 8 -> 5; 4 modes N=16 L=8 M=6 eps=1e-17 (seed): 3.0e-14 -> 1.3e-15, rank 8 -> 5; 4 modes N=63 L=31 M=6 eps=1e-17: 2.3e-13 -> 1.1e-15, rank 11 -> 5; 4 modes N=63 L=31 M=6 eps=1e-17 (seed): 1.5e-13 -> 1.3e-15, rank 11 -> 5; 4 modes N=100 L=50 M=6 eps=1e-17: 7.7e-14 -> 1.0e-15, rank 11 -> 5; 4 modes N=100 L=50 M=6 eps=1e-17 (seed): 5.5e-15 -> 3.5e-15, rank 11 -> 5 |
| e | 80 | 12 | 0.78 | 164 | 0/0 | 4 modes N=200 L=100 M=10 eps=1e-17: 2.5e-12 -> 4.4e-16, rank 15 -> 15; 4 modes N=200 L=100 M=10 eps=1e-17 (seed): 1.3e-13 -> 2.0e-15, rank 15 -> 15; 4 modes N=64 L=32 M=8 eps=1e-17: 1.3e-15 -> 8.9e-16, rank 13 -> 13; 4 modes N=64 L=32 M=8 eps=1e-17 (seed): 1.5e-14 -> 1.5e-15, rank 13 -> 13; 4 modes N=32 L=16 M=6 eps=1e-17: 1.4e-15 -> 7.0e-16, rank 11 -> 11; 4 modes N=32 L=16 M=6 eps=1e-17 (seed): 7.4e-15 -> 1.3e-15, rank 11 -> 11; 4 modes N=16 L=8 M=6 eps=1e-17: 6.6e-16 -> 5.1e-16, rank 8 -> 8; 4 modes N=16 L=8 M=6 eps=1e-17 (seed): 3.0e-14 -> 1.1e-15, rank 8 -> 8; 4 modes N=63 L=31 M=6 eps=1e-17: 2.3e-13 -> 1.6e-15, rank 11 -> 11; 4 modes N=63 L=31 M=6 eps=1e-17 (seed): 1.5e-13 -> 5.7e-16, rank 11 -> 11; 4 modes N=100 L=50 M=6 eps=1e-17: 7.7e-14 -> 1.1e-15, rank 11 -> 11; 4 modes N=100 L=50 M=6 eps=1e-17 (seed): 5.5e-15 -> 4.2e-16, rank 11 -> 11 |

Master on these fits (default start): 
<!-- sinc N=256: error 1.4e-11, rank 12, defect Q 6.7e-16 -->
<!-- sinc N=256 capped: error 2.5e-12, rank 12, defect Q 6.7e-16 -->
<!-- sinc N=512: error 3.1e-12, rank 15, defect Q 1.4e-15 -->
<!-- sinc N=512 capped: error 1.5e-6, rank 15, defect Q 1.4e-15 -->
<!-- sinc N=1024: error 2.2e-13, rank 22, defect Q 2.6e-15 -->
<!-- sinc N=1024 capped: error 1.9e-5, rank 15, defect Q 2.6e-15 -->
<!-- sinc N=2048: error 2.5e-13, rank 26, defect Q 3.2e-15 -->
<!-- sinc N=2048 capped: error 9.2e-5, rank 15, defect Q 2.9e-15 -->
<!-- sinc N=4096: error 2.1e-13, rank 30, defect Q 3.9e-15 -->
<!-- sinc N=4096 capped: error 2.6e-4, rank 15, defect Q 3.9e-15 -->
<!-- gaussian 1e-6/1e-3: error 2.6e-7, rank 8, defect Q 8.9e-16 -->
<!-- 1/(1+x) 1e-6/1e-3: error 4.1e-7, rank 9, defect Q 1.0e-15 -->
<!-- gaussian tight: error 1.2e-9, rank 14, defect Q 8.9e-16 -->
<!-- 1/(1+x) tight: error 2.3e-12, rank 15, defect Q 1.1e-15 -->
<!-- 4 modes N=200 L=100 M=10: error 1.8e-15, rank 5, defect Q 6.7e-16 -->
<!-- 4 modes N=200 L=100 M=10 eps=1e-17: error 2.5e-12, rank 15, defect Q 1.1e-6 -->
<!-- 4 modes + noise 1e-3 N=200 L=100 M=10: error 3.4e-4, rank 15, defect Q 6.7e-16 -->
<!-- 4 modes N=64 L=32 M=8: error 2.4e-15, rank 5, defect Q 4.4e-16 -->
<!-- 4 modes N=64 L=32 M=8 eps=1e-17: error 1.3e-15, rank 13, defect Q 8.5e-7 -->
<!-- 4 modes + noise 1e-3 N=64 L=32 M=8: error 3.3e-4, rank 13, defect Q 1.1e-15 -->
<!-- 4 modes N=32 L=16 M=6: error 1.3e-15, rank 5, defect Q 3.3e-16 -->
<!-- 4 modes N=32 L=16 M=6 eps=1e-17: error 1.4e-15, rank 11, defect Q 2.2e-13 -->
<!-- 4 modes + noise 1e-3 N=32 L=16 M=6: error 3.4e-4, rank 11, defect Q 4.4e-16 -->
<!-- 4 modes N=32 L=4 M=4: error 2.9e-15, rank 4, defect Q 4.4e-16 -->
<!-- 4 modes N=32 L=4 M=4 eps=1e-17: error 3.1e-15, rank 4, defect Q 4.4e-16 -->
<!-- 4 modes + noise 1e-3 N=32 L=4 M=4: error 3.7e-4, rank 4, defect Q 5.6e-16 -->
<!-- 4 modes N=32 L=5 M=4: error 2.3e-15, rank 5, defect Q 4.4e-16 -->
<!-- 4 modes N=32 L=5 M=4 eps=1e-17: error 2.2e-15, rank 5, defect Q 4.4e-16 -->
<!-- 4 modes + noise 1e-3 N=32 L=5 M=4: error 3.0e-4, rank 5, defect Q 3.3e-16 -->
<!-- 4 modes N=32 L=28 M=5: error 1.5e-15, rank 4, defect Q 3.3e-16 -->
<!-- 4 modes N=32 L=28 M=5 eps=1e-17: error 1.6e-15, rank 4, defect Q 3.3e-16 -->
<!-- 4 modes + noise 1e-3 N=32 L=28 M=5: error NaN, rank 5, defect Q 3.3e-16 -->
<!-- 4 modes N=16 L=8 M=6: error 6.2e-16, rank 5, defect Q 4.4e-16 -->
<!-- 4 modes N=16 L=8 M=6 eps=1e-17: error 6.6e-16, rank 8, defect Q 1.3e-11 -->
<!-- 4 modes + noise 1e-3 N=16 L=8 M=6: error 2.8e-4, rank 8, defect Q 2.2e-16 -->
<!-- 4 modes N=63 L=31 M=6: error 1.5e-15, rank 5, defect Q 4.4e-16 -->
<!-- 4 modes N=63 L=31 M=6 eps=1e-17: error 2.3e-13, rank 11, defect Q 2.7e-7 -->
<!-- 4 modes + noise 1e-3 N=63 L=31 M=6: error 3.2e-4, rank 11, defect Q 4.4e-16 -->
<!-- 4 modes N=100 L=50 M=6: error 1.5e-15, rank 5, defect Q 4.4e-16 -->
<!-- 4 modes N=100 L=50 M=6 eps=1e-17: error 7.7e-14, rank 11, defect Q 6.5e-10 -->
<!-- 4 modes + noise 1e-3 N=100 L=50 M=6: error 3.5e-4, rank 11, defect Q 4.4e-16 -->
<!-- constant N=63: error 1.2e-16, rank 2, defect Q 1.1e-16 -->
<!-- constant N=65: error 1.3e-14, rank 2, defect Q 4.4e-16 -->
<!-- constant N=100: error 2.2e-14, rank 2, defect Q 1.1e-16 -->
<!-- constant N=200: error 9.1e-14, rank 2, defect Q 4.4e-16 -->
<!-- constant + 1e-6 0.9^k N=64: error 2.7e-15, rank 3, defect Q 2.2e-16 -->
