# ESPIRA and AAA in practice: what the literature and the code say

Research for issue #114, a child of the map #113. It collects facts for the prototype and for the design decisions; it decides nothing.

Every statement carries one of these marks:

- **[source]**: read in the source that is linked.
- **[check]**: seen in a small numerical check made for this note (double precision, NumPy 2.5; see [Checks](#checks)). It shows that something happens, not how often.
- **[derived]**: follows from a calculation given here.
- **[inferred]**: a conclusion of ours that no source states.

Notation: `L` is the number of samples (the paper writes `2N`), `x_k = exp(2 pi i k / L)`, `F` the DFT of the samples, `g_k = F_k / x_k`, `S` the indices of the support points, `Γ` the others, `M` the number of terms, `z_j` the Prony roots, `γ_j` the weights. `^H` is the conjugate transpose, `^T` the plain transpose, `^+` the pseudoinverse.

## Answers in short

| Question | Answer |
|---|---|
| Step 4 of Algorithm 6 | With `[L0, L1] = U D W`: `z = eig( (W(1:M, 1:M̃)^T)^+ W(1:M, M̃+1:2M̃)^T )`. The split is at `M̃`, not at `M`, and rows of `W` are taken, not columns. The authors' code does exactly this. |
| Stopping rule | Practice is a residual relative to the largest datum: `1e-13` in Chebfun and in the authors' code, `eps^0.75` in SciPy, `1000 eps` in RationalFunctionApproximation.jl. The rule on the singular values in Algorithm 6 is not in the authors' code. For noise and approximation the authors fix `M`. |
| Froissart doublets | Chebfun and SciPy drop poles by residue over distance to the nearest sample point, remove the nearest support points and solve once more. The authors only drop small partial fraction coefficients, by an absolute `1e-7`. |
| Roots with `z^L = 1` | The authors use absolute thresholds (`1e-13`, `1e-6`). In the checks the poles contain these roots already; what fails is the weight formula with `1 - z^L`, and a Vandermonde solve does not need it. |
| Real samples | Add support points in conjugate pairs, and solve in real arithmetic after a unitary change of basis, or the pairs are only approximate. |
| Even number of samples | Not needed. `L = 2M + 1` samples suffice for ESPIRA-I. |
| Later papers | No correction was found. Step 4 is misprinted again in the cosine paper. AAA is documented to fail when it fits below the noise. |

## 1. Step 4 of Algorithm 6

### The formula

The paper computes the SVD `[L(0), L(1)] = U D W` with `W` unitary (so `W = V^H` in the usual notation) and takes the eigenvalues of `W(1:2M̃, 1:M)^+ W(1:2M̃, M+1:2M)` **[source: [arXiv:2106.15140v2](https://arxiv.org/abs/2106.15140), Algorithm 6, p. 23]**. Columns of a unitary matrix are orthonormal, so this product is zero **[derived]**.

Derivation **[derived]**, from the factorization (3.19) of the paper and the same calculation for `L(1)`. With `a_j = γ_j (1 - z_j^L)`,

```text
g_k = sum_j a_j / (x_k - z_j)
F_k = x_k g_k = sum_j a_j + sum_j a_j z_j / (x_k - z_j)

L(0) = B C,    L(1) = B diag(z) C
B = ( -a_j / (x_l - z_j) ),  l in Γ, j = 1..M
C = ( 1 / (x_k - z_j) ),     j = 1..M, k in S
```

`B` has full column rank and `C` full row rank when `|Γ| >= M` and `|S| = M̃ >= M`. Keep the first `M` rows of `W` and split them after `M̃` columns:

```text
W0 = W(1:M, 1:M̃)        W1 = W(1:M, M̃+1:2M̃)
U_M D_M W0 = B C         U_M D_M W1 = B diag(z) C
```

So `W0 = X C` and `W1 = X diag(z) C` with an invertible `M x M` matrix `X`, and `W1 W0^+ = X diag(z) X^-1`. Hence

```text
z = eig( W1 W0^+ )  =  eig( (W0^T)^+ W1^T )
```

Both are `M x M`, also for `M < M̃`. (For `z_j^L = 1`, `a_j` vanishes and (3.19) does not apply directly; the paper covers this case through the Hankel factorization of its section 4, and the check in section 4 below includes such roots.)

In terms of `V = W^H`, with `V0 = V(1:M̃, 1:M)` and `V1 = V(M̃+1:2M̃, 1:M)`:

- `eig(V0^+ V1)` gives `conj(z)`, because `V0^+ V1 = (W1 W0^+)^H`. This is the trap: for real samples the roots come in conjugate pairs and the error does not show.
- `conj(eig(V0^+ V1))`, or `eig(conj(V0)^+ conj(V1))`, gives `z`.

A LAPACK style SVD returns `V^H`, which is the `W` of the paper; MATLAB returns `V`.

What the paper prints becomes right when `W` is replaced by `W^T` and the second block is the rows `M̃+1:2M̃`. Its Algorithm 2 (ESPRIT) has the transposes in place **[source]**, so this looks like a slip in the notation **[inferred]**.

### The authors' code

It is available: [software page](http://na.math.uni-goettingen.de/en/Software/index.html), [ESPIRA-Matlab.zip](http://na.math.uni-goettingen.de/software/ESPIRA-Matlab.zip) (files of July 2021, SHA-256 `042799c0...c2ad1bd1`). It was read, not run. `Exact data/espira2.m` has **[source]**

```matlab
V=V(:,1:M1)';              % conjugate transpose: rows of W
V1=V(1:M1,1:N2);           % N2 is the number of support points
V2=V(1:M1,N2+1:2*N2);
pol=eig(pinv(V1.')*V2.');  % plain transposes
```

which is the formula above, with the split at `M̃ = N2`.

Three differences between the code and Algorithm 6 **[source]**:

- The last support point is not taken back out of `S`, so `M̃ = M + 1` and the case `M < M̃` is the normal one.
- The loop stops on the residual, as in ESPIRA-I, and not on `σ_j < tol σ_1`.
- The rank is `rank(G, 1e-8)`, a fixed absolute threshold on the singular values, where the paper has `tol σ_1`.

### Check

Five complex roots without conjugate symmetry, one of them outside the unit circle, and complex weights. Largest distance between computed and true roots **[check]**:

| | `L=64, M̃=5` | `L=64, M̃=6` | `L=64, M̃=9` | `L=65, M̃=6` | `L=41, M̃=9` |
|---|---|---|---|---|---|
| `(W0^T)^+ W1^T` | `3e-15` | `2e-15` | `1e-15` | `1e-15` | `1e-15` |
| `W1 W0^+` | `3e-15` | `2e-15` | `1e-15` | `1e-15` | `1e-15` |
| as printed | `1.0` | `1.0` | `1.0` | `1.0` | `1.0` |
| `V0^+ V1`, no conjugation | `1.8` | `1.8` | `1.8` | `1.8` | `1.8` |
| rows of `W`, but split at `M` | `3e-15` | `1.4` | `1.7` | `1.3` | `1.0` |

The eigenvalues of the printed formula are all below `1e-15`.

## 2. Stopping rule and tolerance

| Source | Rule | Default |
|---|---|---|
| Paper, Algorithm 4 (ESPIRA-I) **[source]** | `max \|r - g\| < tol`, absolute | none; `1e-13` in the examples |
| Paper, Algorithm 6 (ESPIRA-II) **[source]** | `σ_min < tol σ_max` of the Loewner matrix; the same `tol` for the rank of `[L0, L1]` | none; `1e-13` in the examples |
| Authors' `espira1.m` and `espira2.m` **[source]** | `max \|r - g\| <= tol max \|g\|` for both | `1e-13` (`espira2` takes it as an argument) |
| Authors' `espira1appr.m`, `espira2appr.m` (noise and approximation) **[source]** | none: exactly `M + 1` support points, `M` given | - |
| [AAA paper](https://arxiv.org/abs/1612.00337), section 3, and [Chebfun `aaa.m`](https://github.com/chebfun/chebfun/blob/7574c77680d7e82b79626300bf255498271a72df/aaa.m) **[source]** | `max \|f - r\| <= tol max \|f\|` | `1e-13`, at most 100 support points |
| [SciPy `AAA`](https://github.com/scipy/scipy/blob/0c90c7b0a1f9e46c569bbce9257b8cf50a92646e/scipy/interpolate/_bary_rational.py) **[source]** | same | `eps**0.75` of the dtype (`1.8e-12` for doubles), 100 terms; a warning when not reached; `return_best` optionally takes the best iterate |
| [baryrat](https://github.com/c-f-h/baryrat/blob/a0059dddefac8cc50b3f89413d83f1ba0cfe0c04/baryrat.py) **[source]** | same | `1e-13`, 100 |
| [RationalFunctionApproximation.jl](https://github.com/complexvariables/RationalFunctionApproximation.jl/blob/cbb45be37f9b31d2625751813551089383d88069/src/aaa.jl), `aaa` **[source]** | same, or stagnation: no better error for 10 steps once it is below `1e-2 max \|f\|`; the best iterate is returned | `1000 eps` |
| [pyMOR `PAAAReductor`](https://github.com/pymor/pymor/blob/e043fc7de0a2e5114b4e222fb581363bd1376c57/src/pymor/reductors/aaa.py) **[source]** | relative residual, or a null space of the Loewner matrix | `1e-7`; `σ/σ_max < 1e-16` |
| [ESPIRA for cosine sums](https://arxiv.org/abs/2204.03312), Algorithms 3 and 5 **[source]** | as in the first paper; `j_max = M + 1` for noisy samples | - |

What follows:

- No implementation read here stops on an absolute residual **[source]**. The absolute rule of Algorithm 4 depends on the size of the samples **[derived]**.
- `max |g|` is up to `L max |f|`. If the DFT data carry an error of at most `δ`, the samples carry at most `δ`, since the inverse DFT averages. A relative `tol` on `g` therefore bounds the error of the samples by `tol L max |f|` in the worst case, which is reached for a sharp peak in the spectrum **[derived]**. The tolerance of the loop is not the accuracy on the grid.
- The two rules differ when roots with `z^L = 1` are present: the singular value drops after `M + 1` steps, while the residual can still be large at a node of such a root (section 4) **[check]**.
- With noise, `σ_min` and the residual level off near the noise. The Acta Numerica survey advises a tolerance above the noise level, and warns that fitting below it costs accuracy and brings spurious poles; how AAA should stop by itself in noise is listed there as an open question ([arXiv:2510.16237](https://arxiv.org/abs/2510.16237), sections 2 and 8, and question 4 at the end) **[source]**.

## 3. Froissart doublets

How they are detected and removed **[source]**:

| Source | A pole is spurious when | Then |
|---|---|---|
| AAA paper, section 5 | `\|res\| < 1e-13`, absolute | remove the support point nearest to each such pole, solve the least-squares problem once more |
| Chebfun `cleanup`, SciPy `clean_up` | `\|res\| / dist(pole, samples) < tol_c * geomean \|f\|`; `tol_c` is `tol` in Chebfun, `1e-13` in SciPy | same |
| Chebfun `cleanup2` (undocumented option) | pole-zero distance, together with the residue; or the pole lies on the unit circle up to `eps` when the samples do | same, repeated until none is left |
| baryrat `aaa`, `aaa` in RationalFunctionApproximation.jl | no removal in the loop; the latter returns the best iterate. Its `approximate` has a predicate `allowed` for poles | - |
| Authors' `espira1.m` | `\|w_k\| <= 1e-13` removes a support point; `\|a_j\| <= 1e-7` removes a pole, absolute | no second solve for the poles |

- The AAA paper found doublets in only one of its nine applications, and says that they appear in numbers when the tolerance is too tight **[source]**. The survey does not discuss the cleanup options, "as they are not fully understood" **[source]**.
- The `1e-7` of the authors is not usable as it is: with samples scaled by `1e-8` it removed all three true roots **[check]**.
- `cleanup2` removes poles on the unit circle by design. For ESPIRA such poles are undamped terms of the signal, so that rule must not be copied **[inferred]**. For the same reason the division by the distance to the nearest sample point needs care: an undamped root has a small distance, and a root with `z^L = 1` has the distance zero **[inferred]**.

What was seen with three true roots and eleven poles (`|S| = 12`, `L = 200`) **[check]**:

- Exact samples: the coefficients `|a_j|` of the eight spurious poles are at most `4e-14`, the smallest true one is `0.43`. The Chebfun rule with `1e-13` keeps one spurious pole.
- Noise of `1e-6`: the spurious `|a_j|` lie between `7e-8` and `7e-7`, the size of the noise. The rules with `1e-13` remove none; the `1e-7` of the authors removes three of eight. A threshold has to follow the noise or the tolerance.
- The size of a spurious term on the grid, `|γ_j| max(1, |z_j|^(L-1))`, was in the same range as `|a_j|`.

For ESPIRA-I **[inferred]**: since the weights are solved for again on the final roots, a doublet shows as a term that is small on the grid, the quantity that ADR 0007 tests already. ESPIRA-II needs no such step for exact samples, because the rank of `[L0, L1]` cuts the surplus support points: `M̃ = 9` for `M = 5` gave exactly the five roots **[check]**.

A further effect: a spurious root well outside the unit circle ruins an unscaled Vandermonde solve. In two of the checks the largest growth was about `1e16` and `1e37`, and the relative residual was 1.0; with the columns scaled as in ADR 0009 it fell to `8e-15` and to `5e-7`, the size of the noise **[check]**.

## 4. Prony roots with `z^L = 1`

The paper **[source: section 3.4]**: after `M + 1` steps, `Σ(1)` holds the support points with `|w_k| <= ε`, `Σ(2)` the other indices where `|r - g| > tol`, and the roots are `x_k` for `k` in the union. No values are given for `ε`. The authors' `espira1.m` uses `|w_k| <= 1e-13` (with `||w|| = 1`) and `|g - r| > 1e-6`, both absolute, and gets `γ` from the residual, `x_k (g_k - r_k) / L` **[source]**. The approximation version `espira1appr.m` has no such step. Two more remarks of the authors:

- For noisy samples and for approximation the case "does not usually occur", and a component of `w` close to zero is the sign of it ([cosine paper](https://arxiv.org/abs/2204.03312), Remark 3.1) **[source]**.
- They recommend ESPIRA-II for roots on the unit circle, and ESPIRA-I when it is known that there are none (conclusions of the first paper) **[source]**.

Their code finds the remaining indices with `setdiff` on the *values* of `g`, which drops repeated values and then no longer matches the nodes; do not copy it **[source for the code, inferred for the defect]**.

**The poles contain these roots already.** Three roots off the grid and two on it, `L = 64`, `M + 1 = 6` support points, weights of the two from 1 down to `1e-6`. The eigenvalue problem (3.13), with no support point removed, returned all five **[check]**:

| weight of the periodic terms | largest error of a root | residual with weights from the Vandermonde system |
|---|---|---|
| `1` | `7e-16` | `1e-14` |
| `1e-1` | `2e-15` | `5e-15` |
| `1e-3` | `8e-14` | `5e-15` |
| `1e-6` | `8e-11` | `3e-15` |

Reason **[derived]**:

- For `k` in `Σ(1)`, `w_k = 0` makes `x_k` an eigenvalue of (3.13).
- For `k` in `Σ(2)`, the row of the Loewner matrix at `x_k` forces numerator and denominator to vanish there together: a doublet that sits on the node and carries the term.

A doublet filter based on the rational function alone would throw such a root away. The step that breaks down is the division by `1 - z_j^L`, not the search for the roots.

**Close to the grid** the Cauchy route loses accuracy as `eps / |1 - z^L|`. One root at `exp(2 pi i (7 + d) / 64)` **[check]**:

| `d` | min `\|w_k\|` | ESPIRA-I, Cauchy system | ESPIRA-I, Vandermonde system | ESPIRA-II |
|---|---|---|---|---|
| `1e-1` | `3e-2` | `3e-15` | `3e-15` | `1e-14` |
| `1e-3` | `1e-3` | `8e-14` | `6e-15` | `1e-14` |
| `1e-6` | `1e-6` | `5e-11` | `2e-15` | `1e-14` |
| `1e-9` | `1e-9` | `8e-8` | `4e-15` | `1e-14` |
| `1e-12` | `1e-12` | `6e-5` | `3e-15` | `2e-14` |
| `0` | `3e-16` | `0.7` | `2e-15` | `6e-15` |

There is no gap in `|w_k|` at which a threshold could be placed: it falls in proportion to the distance from the grid. With the index sets the user has to choose `ε`; with all poles and the Vandermonde system `V γ = f`, which the paper itself offers (Remark 3.2, item 3), there is no case to tell apart **[check, inferred]**. With noise of `1e-4` the weights at the two periodic nodes were `1e-6` and `8e-6`, against at least `4e-2` elsewhere, and the roots were right to `2e-5` with either variant **[check]**.

The price: the paper reports that the Cauchy matrix is usually better conditioned than the Vandermonde matrix for `|z_j| != 1` (Remark 4.4, Example 6.3) **[source]**. For the Dirichlet kernel the authors' script uses the Cauchy system in ESPIRA-II as well (`espira2apprmod.m`) **[source]**.

The two routes also differ in the code from the paper: Algorithm 5 solves the Cauchy system on all `L` nodes, the code only on the support points **[source]**.

## 5. Real samples

For real samples `g_{L-k} = conj(g_k)` and `x_{L-k} = conj(x_k)` **[derived]**.

What the sources say:

- The core AAA algorithm breaks the symmetry, even without rounding errors. The remedy is to choose the support points in pairs ([AAA paper](https://arxiv.org/abs/1612.00337), section 8; [survey](https://arxiv.org/abs/2510.16237), section 2, which names Hochman's code and the MathWorks RF Toolbox) **[source]**.
- Pairs of support points are not enough in floating point: the SVD does not give exactly conjugate weights, so the problem has to be written in real quantities ([Bradde et al.](https://arxiv.org/abs/2312.16978), below eq. (18)) **[source]**.
- pyMOR (`force_real=True`) adds the conjugate support point in the same step **[source]**. Chebfun, SciPy, baryrat and the authors of ESPIRA do nothing of the kind **[source]**.
- For ESPIRA the only answer in the literature is another signal model: the cosine paper works with the DCT and real nodes, because the general methods "tend to yield complex parameters" for noisy samples **[source: abstract]**.

A real form **[derived, check]**. Let `S` and `Γ` be closed under `k -> L - k`. Define the unitary `T` that keeps a self-conjugate index and maps each pair to `(e_k + e_{L-k}) / sqrt(2)` and `i (e_k - e_{L-k}) / sqrt(2)`. Then `T_Γ^H L(0) T_S` and `T_Γ^H L(1) T_S` are real; the imaginary parts were below `5e-15` of the real ones for `L = 64` and `65`. So the SVDs and the pencil of ESPIRA-II can be done in real arithmetic, and a real matrix has eigenvalues that are real or in exact pairs. The size of the matrices does not change, unlike in Bradde et al., whose real matrix has twice the rows. For ESPIRA-I, `w = T_S y` with a real `y` has conjugate weights, and the same basis makes (3.13) real.

What was seen in complex arithmetic with five roots (two pairs and one real) **[check]**. The numbers are the largest distance of a root to the nearest conjugate of a root:

| `L`, noise, `\|S\|` | selection | ESPIRA-I | ESPIRA-II |
|---|---|---|---|
| 64, `1e-2`, 6 | one at a time | `6e-3` | `2e-4` |
| 64, `1e-2`, 6 | pairs | `5e-16` | `3e-15` |
| 65, `1e-2`, 7 | one at a time | `3e-1` | `4e-3` |
| 65, `1e-2`, 7 | pairs | `3e-14` | `8e-16` |
| 64, none, 7 (one too many) | pairs | `2e-1` | `1e-15` |

The last row: with more support points than `M + 1` and exact samples the null space has more than one dimension, the SVD returns any vector in it, and the pairs are lost for ESPIRA-I. The real form avoids this.

**Parity of the number of support points** **[derived]**. The self-conjugate indices are `k = 0` and, for even `L` only, `k = L/2`. A set of pairs has an even size unless `k = 0` or `k = L/2` is in it. ESPIRA-I needs `|S| = M + 1`, so for even `M` one of these indices must be chosen, or there is one pole too many, and a surplus single pole of a real function is real. ESPIRA-II is not affected, since `M̃ > M` is allowed. A maximum number of terms has to say what happens when a pair would exceed it.

A real negative root still needs the split of ADR 0007; pairing does not change that **[inferred]**. The AAA paper notes the related problem that steps of odd degree must have a real pole, and offers no solution **[source: section 8]**.

## 6. Is an even number of samples needed?

No. `g_k = sum_j γ_j (1 - z_j^L) / (x_k - z_j)` is a geometric sum and holds for every `L`, and nothing else in the derivation uses `L = 2N` **[derived]**. The authors' code takes the length of the DFT and never tests its parity (`mmax = floor(L/2) - 1`) **[source]**, and the cosine paper uses `N` samples with `N > 2M` **[source]**.

Smallest number of samples for `M = 5` **[check]**:

| `L` | ESPIRA-I, `\|S\| = M+1` | ESPIRA-II, `\|S\| = M` | ESPIRA-II, `\|S\| = M+1` |
|---|---|---|---|
| 9 | fails | fails | fails |
| 10 | fails | `6e-15` | fails |
| 11 | `2e-15` | `2e-15` | `1e-15` |
| 12 to 14 | `<= 3e-15` | `<= 6e-15` | `<= 2e-15` |

This matches the ranks: `|Γ| >= M` and `|S| >= M` for the pencil, and `|S| = M + 1` for the null vector, so `L >= 2M + 1` **[derived]**. Finding `M` with the singular value rule needs `|S| = M + 1` too. The paper asks for `M < N`, thus `L >= 2M + 2`.

What parity does change **[derived]**: `z = -1` is a node for even `L` only, and `k = L/2` is self-conjugate for even `L` only (section 5). `(-1)^k + 2 * 0.9^k` was recovered to `1e-15` by both variants for `L = 32` and `33` **[check]**.

## 7. Later papers, and failures of AAA

### Papers on ESPIRA

An arXiv search for ESPIRA returns two papers, and the works listed by OpenAlex as citing them were screened by title only.

- **First paper**: [arXiv:2106.15140](https://arxiv.org/abs/2106.15140), v2 of January 2022, published in [IMA J. Numer. Anal. 43 (2023) 789](https://doi.org/10.1093/imanum/drab108). No erratum was found. The journal version was not accessible, so whether step 4 is right there is open.
- **Cosine sums** ([arXiv:2204.03312](https://arxiv.org/abs/2204.03312), Numer. Algorithms 2022): DCT in place of DFT, `M` given for noisy samples. Its Algorithm 5 prints step 4 with columns of `W` again, for a matrix it calls the third factor of `U D W` **[source]**; the correction of section 1 applies there too **[inferred]**. For `M̃ = M` there, the split at `M` is right.
- **Multivariate sums** ([arXiv:2504.19157](https://arxiv.org/abs/2504.19157), [BIT 2026](https://doi.org/10.1007/s10543-026-01159-z)): uses AAA or the Loewner pencil in one variable at a time, starts from Fourier coefficients, removes `z^L = 1` afterwards as before, and leaves noise "for further research" **[source]**.
- **Poles of rational functions** ([arXiv:2406.13192](https://arxiv.org/abs/2406.13192), Derevianko): sensitivities for the Hankel pencil, not for ESPIRA. With noisy function values AAA was as good for one example and less accurate for two others, most clearly for a pole far from the circle (`z = 50`: average error `1.1` against `1.7e-2` at noise `1e-7`) **[source]**.
- **Gaussian by cosine sums** ([arXiv:2307.13587](https://arxiv.org/abs/2307.13587), a paper of Plonka and coauthors): one of the few comparisons where ESPIRA loses. 16 exponentials, 100 samples: `7.8e-7` for ESPIRA against `2.2e-8` for ESPRIT. When the two are applied directly, ESPIRA is better for more than 350 samples and ESPRIT below **[source: section 4.2]**.
- **Statistical consistency** of ESPIRA in noise is a conjecture of the first paper, not a result **[source: conclusions]**. No proof was found.
- Remark 3.2 of the first paper: forcing the type `(M-1, M)` in every step brought no improvement **[source]**.

The noise experiments of the first paper compare with the matrix pencil method, with `M = 8` known, and the signal has only undamped terms **[source: section 5.2 and `mainnoisydata.m`]**. Nothing in it shows how `M` is to be found from noisy samples. In the approximation examples of the code `M` is given as well, and ESPRIT gets the window `L = 250` for 1030 samples of the Bessel function **[source: section 6, `mainbessel.m`]**; a comparison with the solvers of the crate should choose the window itself **[inferred]**.

### Known failures of AAA in floating point

- **Noise.** "In the presence of noise, it typically fails" when it is run below the noise level (survey, section 8) **[source]**. [Wilber, Damle and Townsend](https://arxiv.org/abs/2105.07324) report 62 spurious poles for 645 noisy samples of an ECG with their AAA variant, and use a Prony method on Fourier coefficients for noisy signals instead (sections 2.3.2 and 4.2) **[source]**. In both cases the noise is in the values that AAA interpolates in time; ESPIRA interpolates in frequency, so this does not carry over one to one **[inferred]**.
- **Tolerance too tight**: stagnation and many doublets (AAA paper, section 3) **[source]**. Guards in use: return the best iterate, or stop on stagnation (section 2 above).
- **Ill-conditioned Loewner matrix.** Chebfun and SciPy scale the columns to norm one once `σ_1 / σ_min > 1 / (3 eps)`, and undo the scaling in the weights **[source: code]**. ESPIRA with exact samples always gets there, because the matrix becomes singular when the method has converged **[inferred]**.
- **Several smallest singular values**: Chebfun and SciPy sum their singular vectors, to avoid weights that are zero **[source: code]**. A zero weight switches the interpolation at its support point off.
- **Inaccurate residues**: Chebfun replaced the formula with the derivative of the denominator by a least-squares fit in 2025, as the former "is not always accurate" **[source: comments in `aaa.m`]**. ESPIRA solves for the weights anyway.
- **More support points than other samples** (`|S| > |Γ|`): the reduced SVD no longer contains a null vector. The implementations switch to the full SVD or stop at about half the samples **[source: code]**.
- **Convergence on the samples only.** AAA always reaches the tolerance on a finite set, in the worst case by interpolating everything, without being a good approximation in between (survey, Theorem 2.1 and the text after it) **[source]**.
- **No single precision study was found.** SciPy and RationalFunctionApproximation.jl derive the default tolerance from the scalar type; a fixed `1e-13` cannot be reached in single precision **[source for the defaults, inferred for the consequence]**.

## What stayed open

- The journal version of the first paper, and with it whether step 4 was corrected in print.
- The thesis of M. Petz, "Reconstruction of Exponential Sums from Fourier Data via Rational Approximation" ([doi:10.53846/goediss-9339](https://doi.org/10.53846/goediss-9339), 2022). The server refused access. By its title it may treat the case `z^L = 1` and the thresholds in more detail.
- Hochman's code and the RF Toolbox are cited from the survey, not read.
- The authors' MATLAB code was not run, and no result table of the paper was reproduced.
- The checks here use few, well separated roots and one noise draw per case. They do not say how the thresholds behave for approximation of functions, nor in single precision.

## Checks

All used `L` samples `f_k = sum_j γ_j z_j^k` from known roots. Core of the check of section 1, for `f` and a support set `S` from the greedy selection:

```python
L = len(f)
F = np.fft.fft(f)
x = np.exp(2j * np.pi * np.arange(L) / L)
G = np.setdiff1d(np.arange(L), S)

def loewner(v):
    return (v[G][:, None] - v[S][None, :]) / (x[G][:, None] - x[S][None, :])

m = len(S)
W = np.linalg.svd(np.hstack([loewner(F / x), loewner(F)]))[2]  # A = U D W
z = np.linalg.eigvals(np.linalg.pinv(W[:M, :m].T) @ W[:M, m:].T)
```

`.T` is the plain transpose. The roots of section 1 were `0.97 e^{0.3i}`, `0.9 e^{1.1i}`, `0.99 e^{2i}`, `0.8 e^{-0.7i}`, `1.01 e^{2.9i}`, with the weights `1+0.5i`, `-2i`, `0.7`, `1.5-i`, `0.3+0.2i`.
