# A QR factorization of the Loewner matrix that uses its displacement structure

Research of 2026-12-30 for [#176](https://github.com/hydeik/mxpfit/issues/176). It supplies findings and a recommendation for [#177](https://github.com/hydeik/mxpfit/issues/177) and decides nothing. The updated QR it is compared with is that of [#172](https://github.com/hydeik/mxpfit/issues/172); for its row removal see `docs/research/qr-row-downdating.md` on the branch `research/qr-row-downdating`.

Every statement carries, or stands in a table, list or section that carries, one of these marks:

- **[read]**: read in the linked paper.
- **[second-hand]**: from an abstract, a search result or another paper. The original was not read.
- **[inferred]**: our own derivation or estimate, not tested numerically.
- **[measured]**: from the small experiments of section 6.
- **[repo]**: from the issues or the code.

Notation: `L` is `N x m`, `x_l` are the nodes of the rows and `x_k` of the columns, all `N`-th roots of unity and all different. `X_r`, `X_c` are the diagonal matrices of them. `u` is the unit roundoff (`2^-53` for `f64`). "Excess" is `(||L w|| - sigma_min) / (u ||L||)`; criterion (1) allows 10. Flops are real flops, leading terms.

## Answers in short

- **A structured QR from scratch does not beat the update, even in flops** [inferred]. The update already costs `O(N m)` per step. A structured elimination costs `O(N m)` per step too, with a constant that is larger for complex samples and about equal at best for real ones.
- **Fast QR algorithms for such matrices exist**, in `O(N m)` instead of `O(N m^2)`, also for nodes on the unit circle [second-hand]. No proof was found that one of them gives the smallest singular value to `O(u) ||L||`.
- **`R` from `L^H L` in working precision fails criterion (1)**: excess `1e7` [measured]. This holds for the generalized Schur algorithm too.
- **The structure is useful in another way** [inferred, measured]. It gives a new column of `L^H L` from three sums over the rows, so in `O(N)` instead of `O(N m)`. In doubled precision the excess was at most 4.3, with no `Q`, no `K` and no rebuild.
- **Gain of that**, estimated for a whole ESPIRA-I fit: 1.0 to 1.2 for `f64`, 1.1 to 1.5 for `Complex<f64>`.
- **Recommendation: no prototype of a structured QR. One small prototype of the Gram matrix in doubled precision**, for complex samples first, and without holding up the specification of the updated QR. See section 7.

## 1. The structure of `L` and of `L^H L`

All of this section is **[inferred]**; the formulas were checked by the experiments of section 6.

**`L` itself.** With `L_lk = (g_l - g_k) / (x_l - x_k)`, `e` the vector of ones and `g_r`, `g_c` the values at the rows and columns,

```text
X_r L - L X_c = g_r e^T - e g_c^T .
```

The rank is 2 and no `x_l - x_k` vanishes, so every entry follows from the generators. The smallest difference is about `2 pi / N`.

**`L^H L`.** As `X_r` is unitary, `A = L^H L` satisfies

```text
A - X_c^H A X_c = (a matrix of rank at most 4) .
```

- **The operator is singular on the diagonal.** It multiplies `A_jk` by `1 - conj(x_j) x_k`, which is zero for `j = k`. The diagonal does not follow from the generators.
- **This is harmless.** The off-diagonal entries are determined, as the `x_k` differ. The diagonal, the squared column norms, is kept separately. The literature calls such matrices partially reconstructible, and storing the entries that do not follow is the known remedy ([Aricò, Rodriguez](https://arxiv.org/abs/1004.1988)) **[read]**.
- For real nodes the same happens with `x_j - x_k`. It is not special to the unit circle.

**An embedding that holds `L`.** The matrix `[A, L^H; L, 0]` with the nodes `(X_c, X_r)` has rank 4, and again only the diagonal of `A` does not follow. Its elimination gives `R^H` and `Q` together.

**The entries of `A` in closed form.** Let `v_k` be the column of `L` times `x_k`. This factor of modulus one changes neither the singular values nor the moduli of the weights. Three sums per column are enough: `s_k = sum conj(v_k)`, `p_k = sum conj(v_k) g`, `d_k = ||v_k||^2`, and for all columns together `c = sum g`, `gamma = sum |g|^2` and the number of rows `n`. Then for `j != k`

```text
v_j^H v_k = [ p_j - s_j g_k + conj(p_k) - conj(g_j s_k)
         + gamma - g_k conj(c) - conj(g_j) c + n conj(g_j) g_k ] / (x_j conj(x_k) - 1) ,    v_k^H v_k = d_k .
```

A new column costs one pass over the rows, whatever `m` is. A deleted row costs `O(m)` for the sums.

## 2. The algorithms

### What exists

| Method | Cost, square case unless noted | Forms `L^H L`? | Stability | Mark |
|---|---|---|---|---|
| Gaussian elimination on generators, GKO | `(16 r + 10) N m` complex, `(4 r + 1) N m` real, for rank `r`, `N >> m` | no, but gives `LU`, not `QR` | generators can grow; bounds with pivoting that orthogonalizes them (Gu) | cost from the formula of [Aricò, Rodriguez](https://arxiv.org/abs/1004.1988), stability in [Brent](https://arxiv.org/abs/1005.0671) [read] |
| Generalized Schur on `T^T T` | `O(m^2)` after the generators | yes | stable as a Cholesky factorization of `T^T T`; squares the condition number | [Brent](https://arxiv.org/abs/1005.0671) [read] |
| Embedding, Chandrasekaran and Sayed | `59 n^2` against `8 n^2` for the seminormal equations | in the embedding | backward stable for linear systems only. The matrix must be square, and the `Q` is not that of the QR | [Brent](https://arxiv.org/abs/1005.0671) [read]; original [second-hand] |
| Older fast QR of Toeplitz matrices (Sweet; Bojanczyk, Brent, de Hoog; Chun et al.) | `O(m n)` | through downdating | none shown to be stable, some shown to be unstable; `Q` not orthogonal | [Brent](https://arxiv.org/abs/1005.0671) [read] |
| QR of Cauchy-like matrices by an inverse eigenvalue problem ([Delvaux, Gemignani, Van Barel](https://doi.org/10.1016/j.laa.2007.08.038)) | `O(n^2)`, nodes real or on the unit circle | not stated in the abstract | not known to us | [second-hand] |
| Lanczos-type QR of Cauchy matrices ([Fasino, Gemignani](https://doi.org/10.1002/nla.275)) | fast, real nodes | no | not known to us | [second-hand] |
| Cauchy-like least squares ([Gu](https://doi.org/10.1137/S089547989529646X)) | fast | not known to us | error analysis with conditions | [second-hand] |
| Orthogonal rational functions, updating by rotations ([Van Buggenhout et al.](https://arxiv.org/abs/2103.04788)) | not stated for `N >> m` | no | stable, unitary operations only | [read] |
| Hierarchical (HSS) least squares ([Wilber, Epperly, Barnett](https://arxiv.org/abs/2404.13223)) | nearly linear, up to `4e6 x 2e6` | no | conjectured to be backward stable by the authors | [read] |

Two leads can be dropped **[inferred]**:

- **Conversion by the DFT.** It turns Toeplitz-like matrices into Cauchy-like ones, because the latter allow pivoting. `L` is Cauchy-like already. The way back needs all `N` rows and columns, and we have a subset of both.
- **Hierarchical and semiseparable solvers.** They pay off for many columns. With `m <= 60` the blocks are not large enough to compress.

### AAA in this framework

[Vermeiren](https://arxiv.org/abs/2601.11317) treats exactly our problem **[read]**:

- `[1, -f, -L] = Q R`, where `R` is the change of basis to orthogonal rational vector functions. The AAA weights come from an SVD of a small block of a Hessenberg pencil, and `L` is not formed.
- It still costs `O(N m^2)` per step, as the factorization is computed again in every step by a rational Arnoldi process with full reorthogonalization. For anything cheaper the paper refers to a standard update of the QR.
- A method for removing nodes is named as future work.
- The updating algorithm by rotations was not used for AAA there, as its poles lose accuracy when nodes are close together and their weights nearly dependent. With two nodes at the distance `theta` the loss of orthogonality of the functions behaves like `1e-13 / theta`.

### Count per step

Leading flops for one step, `N >> m`. **[inferred]**, with the elimination counted by the formula of Aricò and Rodriguez.

| | complex samples (1 new column) | real samples (1 new pair) |
|---|---|---|
| Updated QR, two passes | `32 N m` | `16 N m` |
| The same with `Q^H v` recorded (#172) | `40 N m` | `20 N m` |
| Elimination on `L`, rank 2: `LU` only | `42 N m` | at least `9 N m` in the real basis |
| Elimination on the embedding, rank 4: `Q` and `R` | `74 N m` | at least `17 N m` in the real basis |
| Three sums of section 1 | `O(N)` | `O(N)` |

- For real samples the count is a lower bound, as pairs of rows and columns need `2 x 2` blocks in place of scalar divisions.
- The elimination has divisions or a table of inverses, and all generators are rewritten in every inner step. It vectorizes over the rows, but it has no advantage over the matrix products of the update.
- The rotation-based methods need at least several rotations for each node and pole, one after the other. They would be slower again on arm64.

## 3. Accuracy

**What criterion (1) asks of `L^H L`** **[inferred]**. Let the computed factor satisfy `R^H R = L^H L + E`, and `w` be the last right singular vector of `R`. Then `||L w||^2 <= sigma_min^2 + 2 ||E||`, so

```text
||L w|| - sigma_min  <=  min( sqrt(2 ||E||), ||E|| / sigma_min ) .
```

With `||E|| = c u_g ||L||^2`, where `u_g` is the precision of the Gram matrix:

| samples / Gram matrix in | worst excess, units of `u` times the norm of `L` | criterion (1) |
|---|---|---|
| `f64` / `f64` | `sqrt(2 c / u)`, of the order `1e8` | fails, unless `sigma_min` is at least `c / 10` times the norm of `L` |
| `f64` / double-double | `sqrt(2 c)` | guaranteed for `c <= 50` |
| `f32` / `f64` | `sqrt(2 c) / 5.7` | guaranteed for `c <= 1600` |

- The selection ends where `sigma_min / ||L||` is small. In the runs of section 6 it reached `5e-15` to `5e-17` without noise, so the first row matters in practice **[measured]**.
- In the experiments `c` was between 6 and 35 **[measured]**, so the margin of the second row is thin as a guarantee. The excess measured there is smaller than the bound.
- That the condition number is squared is also what the literature says: [Brent](https://arxiv.org/abs/1005.0671) expects no significant digits for condition numbers above `u^(-1/2)`, and names doubled precision as a remedy **[read]**. [Yamazaki et al.](https://hpcg.icl.utk.edu/files/publications/2014/icl-utk-712-2014.pdf) form the Gram matrix and its Cholesky factor in double-double for a Cholesky QR. They bound the loss of orthogonality by `O(u cond)` for a condition number up to `1/u` **[read]**.

**Small node differences.** The division by `x_j conj(x_k) - 1` can enlarge errors by up to `N / (2 pi)` for neighbours. In the experiments the Gram matrix from the displacement equation was as accurate as one from inner products **[measured]**. We have no proof of this.

**Methods that keep `Q` by short recurrences.** An elimination of the embedding in `f64`, without pivoting, lost the orthogonality of `Q` completely for five of the seven samples, and `R` was useless there **[measured]**. This is our plain version and no verdict on the published algorithms, but it agrees with what Brent reports for the older ones.

## 4. Continuing from the step before

- **Structured QR.** Deleting a row changes the inner product, so all recurrence coefficients change. [Van Barel, Van Buggenhout, Vandebril](https://arxiv.org/abs/2302.00355) delete nodes from scalar orthogonal rational functions by perfectly shifted QR steps. The variant with an implicit step showed only a small growth of errors over 100 steps of a sliding window; the variant with eigenvectors was less robust **[read]**. For the vector functions of AAA no such method was found.
- **The three sums.** They continue directly: a deleted row is subtracted from `s`, `p`, `d`, `c`, `gamma`; a new column adds an entry to each **[inferred]**. The factor `R` can be downdated by one row and extended by one column in `O(m^2)`. In 106 bits this showed no failure in the 7 samples and 120 random sums of section 6 **[measured]**. In working precision this would be the unstable removal of rows again **[inferred]**.

## 5. Real samples, and rank-revealing factorizations

**Real basis** **[inferred]**.

- A unitary change of basis for the pairs keeps the rank 2, now with real generators. `X_r` and `X_c` become block diagonal with rotations of order 2. Each quotient becomes a small linear system, and algorithms for diagonal nodes do not apply as they stand.
- With complex arithmetic instead, one multiplication and addition costs 8 flops in place of 2. The number of rows and columns is the same, so a QR would cost four times as much. This removes any gain.
- For the Gram matrix the problem disappears. The sums are computed once per pair, as those of the partner are the conjugates. The small matrix is then transformed to the real basis, in `O(m)` per new column.

**Rank-revealing factorizations.** They do not help here.

- The high relative accuracy of the methods of Demmel, and so of `src/quasi_cauchy_rrd.rs`, rests on the product formula for the minors of a Cauchy matrix ([Demmel et al.](https://library.eecs.utk.edu/files/ut-cs-97-348.pdf)) and is stated for displacement rank 1 ([Haut, Beylkin](https://arxiv.org/abs/1012.3196)) **[read]**. With rank 2 the generators are updated by sums, which can cancel **[inferred]**. The code also needs a self-adjoint positive definite matrix **[repo]**.
- An elimination with pivoting does apply to a rectangular `L` of rank 2. It gives `L = P1 L1 U P2`. The singular vector then still needs a QR of the `N x m` factor `L1`, `O(N m^2)` in every step **[inferred]**. Pivots alone give no singular vector to `10 u ||L||`.
- High relative accuracy is not needed. Criterion (1) is absolute, relative to `||L||`.

## 6. Experiments and the realistic gain

**Setup** **[measured]**.

- NumPy script, reference by a new SVD in every step, support points chosen by the reference. `L` in `f64` with the inverse differences from a table of cotangents. One complex column per step, or a pair for real samples, in complex arithmetic.
- The sums were formed in double-double, the small factor in 106 bits (mpmath). It was downdated and extended, never formed again, then rounded to `f64` for its SVD.
- Seven samples: sinc, a Dirichlet kernel with `N = 2000`, `H0(1+x)`, Bessel with `N = 4096`, `1/(1+x)` with `N = 120`, four damped modes with noise `1e-3`, real and complex, `N = 4096`. The parameters are not exactly those of the benchmarks in #164. Up to 61 support points.

Largest excess over all steps:

| | without noise (5 samples) | with noise (2 samples) |
|---|---|---|
| New SVD | 0.9 | 1.1 |
| **Displacement equation, double-double** | **2.4** | **4.3** |
| Displacement equation, `f64` | `9e6` to `4e7` | 0.03 and 4.3 |
| Inner products `L^H L`, `f64` | `8e6` to `4e7` | 1.1 and 2.2 |
| Elimination of the embedding, `f64`, no pivoting | no digits left | `7e7` and 4.3 |

- 120 random sums of 1 to 8 exponentials, `N` from 120 to 1024, noise from 0 to `1e-8`: largest excess of the double-double version 4.0, of the new SVD 4.3. No failure of a pivot.
- Sums formed by a plain loop with four accumulators instead of pairwise summation gave nearly the same values in the seven samples (largest still 4.3), and at most 4.0 in 40 random sums.
- The `f64` version in the units of `f32`: excess at most 0.08. So **for `f32` samples the Gram matrix in plain `f64` meets criterion (1)** with a large margin.

**Time of the kernels** **[measured]**. C with NEON intrinsics, one thread, Apple M4 Pro, random data. The Gram-Schmidt kernel is ours, not that of faer.

| `N` | three sums, double-double | the same in `f64` | two passes of Gram-Schmidt, one real column, `m = 20 / 40 / 60` |
|---|---|---|---|
| 1024 | 11.9 us | 0.5 us | 7.0 / 15.8 / 23.2 us |
| 4096 | 47.9 us | 2.2 us | 31 / 62 / 93 us |
| 16384 | 229 us | 9.0 us | 131 / 270 / 409 us |

A new pair takes one evaluation of the sums, against two real columns. The small complex factor takes 8, 13 and 29 us per deleted row and new column for `m = 20, 40, 60`.

**Estimate for a whole fit by ESPIRA-I** **[inferred]**: the QR share of the profile in #164, replaced by the times above.

| type | `N` | `M` | upper bound of #164 | estimate |
|---|---|---|---|---|
| `f64` | 1024 | 20 | 1.17 | 1.0 |
| `f64` | 1024 | 60 | 1.15 | 1.08 |
| `f64` | 4096 | 20 | 1.23 | 1.02 |
| `f64` | 4096 | 60 | 1.26 | 1.15 |
| `f64` | 16384 | 60 | 1.42 | 1.23 |
| `Complex<f64>` | 4096 | 20 | 1.46 | 1.11 |
| `Complex<f64>` | 4096 | 60 | 1.58 | 1.37 |
| `Complex<f64>` | 16384 | 60 | 1.79 | 1.47 |

- The profile is that of the prototype before the repair of #170, which makes the updated QR a few percent slower.
- For `f32` samples the sums in `f64` cost almost nothing, so the gain should come close to the bound. #164 has no profile for `f32`.
- ESPIRA-II gains less, as its roots take 32 to 59 % of the time **[repo]**.

## 7. Recommendation

**No prototype of a structured QR.** It has no advantage in flops over the update, no proven accuracy for the smallest singular value, no known way to remove rows in the case of AAA, and it needs `2 x 2` blocks for real samples.

**One small prototype is worthwhile: `R` from the three sums, in doubled precision** (`f64` for `f32` samples, double-double for `f64`).

- **For it.** It is simpler in its logic: no `Q`, no `K`, no reorthogonalization, no threshold, no rebuild, and `O(N + m^2)` memory for the factorization (the Cauchy columns for the evaluation stay). The known fault of the updated QR cannot occur, as there is no `Q`. For `f32` it is cheap and accurate, which bears on #173.
- **Against it.** For `f64` samples, the main case, the gain is small. It needs double-double arithmetic with explicit vectorization, a table of cotangents in double-double, and the guarantee depends on a constant that we measured and did not prove. Without a `Q` nothing but `R` can be reused later.
- **What it has to show**: criterion (1) with the whole computation in double-double, including the small factor; the same for the approximant with `sum_k w_k = 0`; the Dirichlet kernel at `eps = 1e-10` and `1e-17`; the result on x86-64; and a gain over the updated QR that #177 has to set.

The updated QR and its confirmation in #175 need not wait for it. If #175 fails, this method is a candidate next to a new QR in every step.

## Limits of this survey

- **Not opened**, as the sites refused or need a login: Gu (1998); Chandrasekaran and Sayed (1998); Delvaux, Gemignani and Van Barel (2008); Fasino and Gemignani (2002); Van Barel, Fasino, Gemignani and Mastronardi (2005); Reichel (1991); Demmel (1999). The two papers on the QR of Cauchy-like matrices are the closest to the question. Their accuracy and constants are not known to us. The operation count of section 2 makes it unlikely that they change the answer, but does not exclude it.
- No source was found that computes the Gram matrix of AAA from its displacement equation, in any precision. That is no proof that there is none.
- The experiments are a check of claims, not a prototype: few samples, arm64 only, no real basis, no approximant with `sum_k w_k = 0`, criterion (2) not tested. The small factor ran in mpmath, not in double-double, whose additions are slightly less accurate.
- The gains are put together from two separate measurements, not measured in a fit.
