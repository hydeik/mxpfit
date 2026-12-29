# Faster and more accurate variants of the AAA algorithm: a literature survey

Survey of 2026-12-29. "AAA" is the adaptive Antoulas-Anderson algorithm for rational approximation in barycentric form. The note collects what the literature reports; it decides nothing.

The primary sources were read by an automated multi-agent search: 24 sources, 120 extracted claims. Every statement carries, or stands in a table or list that carries, one of these marks:

- **[verified]**: one of the 25 claims that were checked against the source by three independent votes. None was rejected.
- **[source]**: extracted from the linked primary source, but not cross-checked.
- **[repo]**: from the ADRs or issues of this repository.
- **[inferred]**: a conclusion of ours that no source states.

Notation: `m` is the number of sample points, `n` the number of support points, `s` the number of functions in a set-valued problem.

## Answers in short

- **Speed.** Standard AAA computes a new SVD of the Loewner matrix in every step, `O(m n^3)` in total **[verified]**. Reported speedups are about 10 to 60 times for the scalar variants and 30 to 630 times for the set-valued ones, mostly against that plain implementation and measured by the authors of each method.
- **At moderate sizes the gain is uncertain.** The survey by two of the authors of AAA says that a typical problem (`n < 150`, `m < 3000`) usually takes less than a second, and that it is not clear that any good method speeds up the linear algebra significantly there **[source: [arXiv:2510.16237](https://arxiv.org/abs/2510.16237)]**.
- **Accuracy.** AAA-Lawson usually gains about one digit in the maximum norm and tends to fail near machine precision **[verified]**.
- **Exponential sums.** AAA is not uniformly better than ESPRIT; it depends on the function **[source: [arXiv:2504.08068](https://arxiv.org/abs/2504.08068)]**.

## 1. Speed

### Scalar AAA

| Method | Cost | Reported effect | Limits | Mark |
|---|---|---|---|---|
| Cholesky update of the Gram matrix (Hochman), as described in [arXiv:2206.00975](https://arxiv.org/abs/2206.00975) | `O(m n^2)` | no timing seen | can be unstable, as the Loewner matrix can be extremely ill-conditioned | [verified] |
| One sketch, updated and downdated ([Park, Nakatsukasa](https://arxiv.org/abs/2206.00975)) | `O(m n log m + n^4)` | `m = 10^6`: 10.5 times (`n = 32`), 32.7 times (`n = 190`) | needs `m >> n`; the authors say that `10^3` to `10^4` points often suffice | [verified] |
| Continuum AAA ([Driscoll, Nakatsukasa, Trefethen](https://arxiv.org/abs/2305.03677)) | Loewner matrix of about `3n x n` | `abs(x)` to `1.3e-12` at degree 110 in about 0.5 s | the function must be available at any point | [verified] |
| CUR-AAA ([Gilles, Wilber](https://arxiv.org/abs/2601.22344)) | `O(m n^2 + m n log m)` | 200,000 points: about 50 s instead of 50 min | spurious poles in one variant; the authors find AAA more robust | [verified] |
| AAAbudget ([Mitchell](https://arxiv.org/abs/2508.11169)) | SVD of `O(n^3)` per step | 2000 points: 31 ms instead of 1.26 s | needs first derivatives; stagnates at `1e-8` to `1e-12` in some cases | [verified] |
| Greedy Thiele continued fraction ([Driscoll](https://arxiv.org/abs/2512.06140)) | `O(n)` to add a node | extended precision: 1.69 s instead of 30.5 s | less smooth convergence; stability not fully understood | [source] |

- The cost given for the sketch probably leaves out the evaluation of the approximant at all points, `O(m n^2)` in total **[inferred]**.
- The comparison of continuum AAA with a Remez code (4 min at degree 82) is between a near-best and a true minimax approximation, at different degrees **[verified]**.

### Set-valued and matrix-valued AAA

| Method | Idea | Reported effect | Limits | Mark |
|---|---|---|---|---|
| Updated factorization ([Lietaert et al.](https://arxiv.org/abs/1801.08622)) | `O(s m n^3)` becomes `O(s m n^2 + n^4)` | - | see below | [verified] |
| QR-AAA, PQR-AAA ([Dirckx, Meerbergen, Huybrechs](https://arxiv.org/abs/2312.10260)) | compress the functions by a rank-revealing QR first | about 31 to 630 times (our ratios from the tables of the paper) | weighted AAA is faster when a split form is known | [verified] |
| sketchAAA ([Güttel, Kressner, Vandereycken](https://arxiv.org/abs/2211.12175)) | random probing vectors | about 220 times (`1e-8`), 350 times (`1e-12`) | about 5.6 and 7.6 times with the evaluation of the function included | [verified] |

The authors of block-AAA tried an updated SVD and dropped it because of instabilities at large degrees **[source: [arXiv:2003.06410](https://arxiv.org/abs/2003.06410)]**.

## 2. Accuracy and robustness

### Minimax refinement

- **AAA-Lawson** ([Nakatsukasa, Trefethen](https://arxiv.org/abs/1908.06001)) keeps the support points and adjusts the coefficients by iteratively reweighted least squares. It takes about 2 to 5 times the time of AAA and is recommended for errors down to about `1e-12` or `1e-13`. It fails more often on real domains, on coarse grids, with symmetry, for functions that are not analytic and near machine precision **[verified]**.
- **d-Lawson** ([arXiv:2308.06991](https://arxiv.org/abs/2308.06991)) solves a dual problem, whose gap can certify optimality. For `abs(x)` its error is `1.0e-4` against `2.1e-3` of AAA-Lawson at type (12,12), but AAA-Lawson is slightly better at type (24,24). Its convergence is proven under conditions only ([arXiv:2401.00778](https://arxiv.org/abs/2401.00778)) **[source]**.

### Spurious poles and stagnation

- **Cleanup of the original paper.** Poles with a residue below `1e-13` are flagged, the nearest support points are removed and the least-squares problem is solved once more. In one example 58 Froissart doublets became one. A tolerance that is too tight causes stagnation and many doublets **[source: [arXiv:1612.00337](https://arxiv.org/abs/1612.00337)]**.
- **Poles checked in every step** (continuum AAA). This adds about 25 % to the time. If poles stay in the domain, the last approximant without them is returned, often at a loss of a few digits **[verified]**.
- **AAAsmooth** ([Mitchell](https://arxiv.org/abs/2508.11169)) combines the last two right singular vectors with a complex factor, which makes poles on the real line unlikely. This is empirical and not guaranteed **[verified]**.

### Limits of the accuracy

- The authors of continuum AAA attribute most failures to rounding errors. In quadruple precision `tanh(100x)` converges to `1e-29`. Low accuracy near singularities was unsolved in 2023 **[verified]**.
- A small error at the sample points does not bound the error between them. For `sqrt(x + 1e-6 i)` on 1001 points the error was `4.5e-14` at the points and above `1e-3` between them **[source: [arXiv:2512.06140](https://arxiv.org/abs/2512.06140)]**.
- With noise of `1e-2` the error of the interpolating AAA was one to two orders above the noise, while RKFIT and vector fitting stayed near it **[source: [arXiv:2003.06410](https://arxiv.org/abs/2003.06410)]**.

## 3. Constraints, several variables, exponential sums

All statements of this section are **[source]**.

- **Real symmetry.** Support points are added in conjugate pairs, with a slight apparent gain in accuracy ([arXiv:2510.16237](https://arxiv.org/abs/2510.16237)).
- **Stable poles.** stabAAA guarantees them by a semidefinite program. The loss of accuracy was negligible in one example (PCB link) and about three orders in another (acoustic absorber) ([arXiv:2312.16978](https://arxiv.org/abs/2312.16978)).
- **Several variables.** Low-rank p-AAA uses a CP decomposition of the coefficients. It handled a problem in five variables where the Loewner matrix of the standard method would take about 495 GB, but it still needs the full grid of data ([arXiv:2502.03204](https://arxiv.org/abs/2502.03204)).
- **ESPIRA** applies AAA to the DFT of the samples, in `O(N (M^3 + log N))` for `2N` samples and `M` terms. Its error for `1/(1+t)` with five terms is `1.96e-10`, against `1.26e-10` of the Remez algorithm ([arXiv:2106.15140](https://arxiv.org/abs/2106.15140)).
- **AAA next to ESPRIT.** For an Ohmic bath correlation function ESPRIT had the smallest error at every number of terms tested. For a sub-Ohmic one, which diverges at low frequency, AAA described the divergence and ESPRIT did not. ESPRIT was more accurate inside the time window of its fit, AAA far outside it ([arXiv:2504.08068](https://arxiv.org/abs/2504.08068)).

## 4. Software

| Implementation | Improvements it has | Mark |
|---|---|---|
| Chebfun `aaa` | AAA-Lawson, by default only when a degree is given | [verified] |
| [SciPy `interpolate.AAA`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.AAA.html) (1.18.0) | cleanup of doublets; no parameter for Lawson; `rtol = eps^0.75` and at most 100 terms by default | [source] |
| [RationalFunctionApproximation.jl](https://arxiv.org/abs/2512.06140) | continuum AAA, greedy Thiele, minimax, arbitrary precision | [source] |
| [baryrat](https://pypi.org/project/baryrat/) (Python) | standard AAA; the baseline of the CUR-AAA paper | [verified] |

## 5. What this means for `Espira`

The benchmarks of `Espira` have `2^8` to `2^12` samples and at most 30 terms.

- **Updated QR.** It avoids the squared condition number of the Gram matrix. #164 has a prototype: a fit is 2.5 to 5.5 times faster for `N >= 1000` in double precision, with the same accuracy, but single precision is an open decision **[repo]**. The instability reported for block-AAA supports the rebuild of the factorization in that prototype **[inferred]**.
- **Sketching.** The speedups of the paper are for `m = 10^6` and are not to be expected at these sizes **[inferred]**. It has not been tried here **[repo: #164]**.
- **Continuum AAA and AAAbudget** do not apply directly: the DFT values exist on a fixed grid only, and the derivative of the rational function is not available **[inferred]**.
- **AAA-Lawson** has a low priority: it reduces the maximum error of the approximant on the DFT side, not the residual of the sum in the time domain **[inferred]**.
- **`FastEsprit` stays faster** than the prototype of #164 in all cases measured there **[repo]**.

## Limits of this survey

- No study was found that compares the accelerated methods under the same conditions. The speedups in the tables cannot be compared with each other.
- The methods of Hochman and of Lietaert et al. were assessed mainly through other papers.
- AAAbudget, AAAsmooth and CUR-AAA were read as preprints.
- The theory of the stability of the barycentric form, and p-AAA for scattered data ([arXiv:2510.22861](https://arxiv.org/abs/2510.22861)), were not covered in depth.
