# Removing rows from an updated QR factorization: methods, repairs and orthogonality checks

Research of 2026-12-29 for [#168](https://github.com/hydeik/mxpfit/issues/168). It lists candidates for the prototype and decides nothing. For AAA in general see `docs/research/aaa-acceleration.md` on the branch `research/aaa-acceleration`.

Every statement carries, or stands in a table or list that carries, one of these marks:

- **[read]**: read in the linked paper or source code.
- **[second-hand]**: reported by another source, which is named. The original was not read.
- **[inferred]**: our own derivation or estimate. None of it was tested numerically.
- **[repo]**: from the issues or the prototype (`src/qr_update.rs` on `prototype/fast-espira`).

Notation: `L` is `N x m`; one step deletes `p` rows and appends `c` columns (`p, c` = 1 or 2). `L = Q G`, `K` is the stored matrix that stands for `Q^H Q`, `K = S^H S`, `R = S G`, and `E = K - Q^H Q` is the error of `K`. `u` is the unit roundoff. Costs are real flops for real scalars, leading terms only.

## Answers in short

- **The weak place is the append, not the deletion** [inferred]. The public AAA codes and the prototype all assume that a new column is exactly orthogonal, and none of them measures it.
- **Storing the computed `Q^H v` in `K`.** No source was found that proposes, analyses or tests this for a factorization with deleted rows. Literature on related methods is compatible with it. By our derivation it would keep `E` at rounding level. See section 2.
- **A threshold on the pivots of `K` is not a bound on its condition** [read], see section 4.
- **Proven methods exist, but cost more.** Gram-Schmidt downdating with an explicit `Q` has bounds on the loss of orthogonality. It takes about `12 N m` flops per deleted row.
- **A cheap check exists.** One random vector tests `K` against `Q^H Q` in `4 N m` flops, with a known probability of failure.

## 1. Candidates, ranked

The rank is our estimate of the value for the prototype: expected effect on the observed fault, per cost **[inferred]**. "Extra" is relative to the prototype, whose append takes `8 N m` flops per column with two passes. The costs of ranks 1 to 4 and 6 are our counts **[inferred]**.

| Rank | Candidate | Cost per step | Proven | Only reported or inferred | Known failure |
|---|---|---|---|---|---|
| 1 | **Record the computed `Q^H v`** in `K` after normalizing, and update `S` with it | extra `2 N m` per column + `O(m^2)` | nothing for this setting | keeps `E` at `O(u)` [inferred] | `K` can become ill-conditioned; this must then trigger rank 3 |
| 2 | **Stricter test for the end of the reorthogonalization**, which uses the smallest eigenvalue of `K` | extra 0 to `4 N m` per column | the bound for general splittings [read: Barlow et al.] | its use with `M = K` [inferred] | does not end if `v` is in the span to rounding; needs a cap and a rebuild |
| 3 | **Rebuild on a condition estimate of `S`** instead of a pivot, by a Cholesky QR of the present `Q` | check `O(m^2)`; repair about `2 N m^2`, or `4 N m^2` with two passes | Cholesky QR twice is stable if `cond(Q)` is below about `u^(-1/2)` [second-hand: [Fukaya et al.](https://arxiv.org/abs/1809.11085)] | `G` is kept, so no columns of `L` are needed [inferred] | limit near `4e3` in `f32`, `9e7` in `f64` |
| 4 | **Refresh `K` only**: form `Q^H Q` again and leave `Q` alone | `N m^2`, when triggered | - | removes `E` at half the cost of rank 3 [inferred] | does not improve the condition of `K` |
| 5 | **Gram-Schmidt downdating** with orthonormal `Q` (Daniel et al., improved by Barlow et al.; block form) | about `12 N m p` | loss of orthogonality after one deletion bounded by a modest multiple of that before it [read] | often repairs itself over many steps [read] | deleted row nearly a unit vector in the span; needs the fallback of section 3 |
| 6 | **New Householder QR in every step** (the fallback of #167) | about `2 N m^2` | backward stable, no deletion | 1.7 to 2.6 times faster than now for `N >= 1000` [repo] | none of this kind |
| 7 | **`R` only**: LINPACK `xCHDD`, Chambers, hyperbolic | `O(m^2 p)` + the append | relational stability of the first two [second-hand] | - | works with `L^H L`, squares the condition number |

Ranks 1 to 4 can be combined. A natural first trial is 1 + 3 with the probe of section 4 as an independent witness **[inferred]**.

Two remarks on speed **[inferred]**:

- For `p = c = 2`, rank 5 takes about `40 N m` flops per step and rank 6 about `2 N m^2`. They break even near `m = 20`, and at `m = 60` the ratio of flops is 3. The rotations of rank 5 are also slower per flop than matrix products.
- Rank 1 raises the append from `8 N m` to `10 N m` per column. By the profile in #164, where the QR takes 13 to 44 % of a fit, that is a few percent up to about a tenth of the fit.

For `f32`, forming `K` in `f64` is a further option for ranks 1, 3 and 4. A Cholesky QR with the Gram matrix in higher precision is known; Fukaya et al. compare with it **[read]**, the analysis itself is **[second-hand]** from there. They report it as much slower, but with emulated higher precision, which does not apply to `f64` for `f32` data **[inferred]**.

## 2. Should `K` store the computed `Q^H v`?

**What was found.** Nothing direct: no paper and no code that keeps `Q^H Q` through deletions and writes measured inner products of a new column into it. Three neighbours are compatible with the idea:

- **Compact WY form of Gram-Schmidt.** The projector is `I - Q T Q^T`, and the recursion of Malard and Paige puts `-T Q^T q_new` into the new column of `T`. So measured inner products of the *normalized* new vector are stored and used in later projections. This is for a fixed set of rows ([Swirydowicz et al.](https://arxiv.org/abs/1809.05805)) **[read]**.
- **Gram-Schmidt as an iteration on the normal equations.** Ruhe showed that repeated classical Gram-Schmidt is the Gauss-Jacobi iteration for `Q^T Q r = Q^T a` **[second-hand: the same paper]**. The prototype iterates with `K` in place of the identity, so a more accurate `K` gives faster convergence **[inferred]**.
- **Pythagorean norms.** The same paper calls a computed norm unstable because it ignores the loss of orthogonality of the basis **[read]**. That is the same kind of omission as a zero in `K`, not the same algorithm **[inferred]**.

**Our derivation [inferred].** Let `v` be the vector before the last pass, `f = K^(-1) Q^H v`, `r = v - Q f`. Then, in exact arithmetic,

```text
Q^H r = (K - Q^H Q) f = E f .
```

This is the splitting `U^T U = M - N` of [Barlow, Smoktunowicz and Erbay](https://doi.org/10.1007/s10543-005-0015-2) (read as the [technical report](http://www.cse.psu.edu/~barlow/GS_downdate.ps)) with `M = K`, `N = E`. Their Theorem 2.3 **[read]** then gives, with `rho = ||r|| / ||v||` in the last pass and `Gamma = M + N^H`, which is close to `K`:

```text
||Q^H r|| / ||r||  <=  ||E|| * ||Gamma^(-1)||^(1/2) * sqrt(1 - rho^2) / rho .
```

What follows, all **[inferred]**:

- If the new entries of `K` are set to zero, the vector on the left becomes a new column of `E`. With the test `rho > 0.5` of the prototype the factor can be as large as `1.7 / sqrt(lambda_min(K))`. So `E` can grow by a factor in every step, which fits the observed growth in #164.
- If the computed `Q^H v` is stored, the new column of `E` holds only the error of the inner products, of order `u`. Deletion adds errors of order `u` times the size of the deleted entries. So `E` stays small whatever the reorthogonalization left behind.
- `L^H L = G^H (Q^H Q) G` holds without any orthogonality. If `||S^(-H) E S^(-1)|| = eta < 1`, each singular value of `R` equals that of `L` up to a relative error of about `eta / 2`, apart from the rounding in `S G`. A small `eta` is therefore the property to check, not `Q^H Q = I`.

**What speaks against a quick conclusion.**

- #164 reports that reorthogonalizing until a pass removed only rounding errors did *not* repair the fault **[repo]**. By the identity above, such a pass should leave an almost correct zero. Either the iteration does not converge there (`E K^(-1)` not small, or `v` in the span to rounding), or there is another cause. The hypothesis does not explain this by itself **[inferred]**.
- Storing the values makes an ill-conditioned `K` visible; it does not prevent it **[inferred]**.
- The value must be measured after the last subtraction. The vector `b` of the last pass is from before it and cannot be reused **[inferred]**.

**Test for the end of the passes.** The bound asks for `sqrt(1 - rho^2) / rho <= sqrt(lambda_min(K))`, so for `rho^2 >= 1 / (1 + lambda_min(K))`, if a new column shall not be worse than `E` already is **[inferred]**. For `K = I` this gives `rho >= 0.71`. Barlow et al. use `sqrt(4/5) = 0.89` for classical Gram-Schmidt, as their bound on `N` is twice as large **[read]**. With `lambda_min(K) = 0.01` it is `0.995`.

**Gram-Schmidt in an inner product `A` that is not the identity.** For two passes of classical Gram-Schmidt, [Kopal, Rozloznik, Tuma and Smoktunowicz](https://www.karlin.mff.cuni.cz/~mirektuma/ps/krts10.pdf) prove `||I - Z^T A Z|| <= O(u) cond(A)`, if `O(u) cond(A) cond(A^(1/2) Z0) < 1` **[read]**. [Lowery and Langou](https://arxiv.org/abs/1401.5171) confirm the bounds in experiments **[read]**. This does not cover our case: there `A` is known exactly, here `K` is itself in error. The condition also excludes a new column that is in the span to rounding **[inferred]**.

## 3. Methods for the deletion of rows

### `Q` kept and orthonormal

- **Daniel, Gragg, Kaufman, Stewart (1976).** Orthogonalize the unit vector of the deleted row against `Q`, then use rotations to split off the row. The original could not be opened; what follows is from later authors.
  - It accepts a new vector if the loss of orthogonality does not grow (constant 1) **[second-hand: Barlow 2015]**.
  - If the unit vector lies in the span of `Q`, the row of `Q` with the smallest norm is used instead **[read in [SciPy](https://github.com/scipy/scipy/blob/main/scipy/linalg/_decomp_update.pyx.in), which cites p. 785 of the paper]**.
- **Barlow, Smoktunowicz, Erbay (2005)** **[read as technical report]**.
  - Theorem 3.1 bounds the loss of orthogonality after a deletion by that before, plus terms from the new vector; it can also decrease. Theorem 4.1 bounds the errors of the new vector and of the rotation in floating point.
  - Failure of the older choice of the rotation: for a `6 x 5` Läuchli matrix `Q` stays orthonormal to `1.9e-15`, but the relative error of `Q R` is `4.47`. The improved choice gives `4.9e-16`.
- **Barlow (2015), block form for `p` rows** ([ETNA 43](https://etna.ricam.oeaw.ac.at/vol.43.2014-2015/pp163-187.dir/pp163-187.pdf)) **[read]**.
  - Cost `6 N m p` for the orthogonalization and `6 N m p` for the rotations.
  - Theorem 3.3 bounds the new loss of orthogonality by `sqrt(5/2)` times the old one, to first order in the Frobenius norm. There is no full backward error analysis of the downdate.
  - In the sliding-window tests a poor start (`Q` from modified Gram-Schmidt) corrected itself after 10 to 20 steps. If the start was not nearly orthogonal at all, it did not or took much longer.
- **SciPy `qr_delete`** does this for thin factorizations, one row at a time, with one reorthogonalization and the constant `1/sqrt(2)`. If the second choice of the vector fails too, it raises an error instead of returning a result **[read]**.

### `Q` kept, not orthonormal: the approach of the prototype

[Lietaert et al.](https://arxiv.org/abs/1801.08622) take the Cholesky factor of `I - Q_r^* Q_r` for the deleted rows `Q_r` and keep the inverse factors in a small matrix. The paper has no error analysis and no rebuild **[read]**. What public codes do with it **[read]**:

| Code | On a failed Cholesky factorization | Test of orthogonality |
|---|---|---|
| Lietaert et al., appendix; [copy in `block_aaa`](https://github.com/nla-group/block_aaa/blob/master/paper_examples/aaa_sv.m) | the program stops | none; at most 3 more passes, constant `1/sqrt(2)` |
| [`nep2rat`](https://github.com/Gmnp/nep2rat/blob/master/aaa_svSearch.m) | full SVD of `L`, from then on in every step | none |
| [QR-AAA](https://github.com/SimonDirckx/QR-AAA-Applications/blob/main/sv-aaa/aaa_sv.m) | goes on with a factor made from the one of the step before | none; at most 10 more passes |
| [`block_aaa`](https://github.com/nla-group/block_aaa/blob/master/block_aaa.m) (option, off by default) | new QR of `Q`; `5 eps` is always added to the diagonal before | only in a line that is commented out |
| [AAA-EVP](https://github.com/nShao678/AAA-EVP-code/blob/master/sv_aaa_mod.m) | update removed, full SVD in every step | the header says that the update is suspected of losing accuracy |
| [Chebfun `aaa`](https://github.com/chebfun/chebfun/blob/master/aaa.m) | no update, full SVD | - |

- [arXiv:2601.23237](https://arxiv.org/abs/2601.23237) says that the update can lose stability, and that this did not occur there or was resolved by "a simple regularized version of the update scheme". It gives no details **[read]**. The third row of the table may be that version **[inferred]**.
- [arXiv:2003.06410](https://arxiv.org/abs/2003.06410) reports instabilities at large degrees for an updated SVD and does not use it **[read]**.
- So the codes that react do so only when the Cholesky factorization fails. The threshold of `1e-2` in the prototype is already stricter **[inferred]**.

### `R` only

- **Hyperbolic rotations** are not backward stable. Chambers' method and Saunders' method, which LINPACK uses, are relationally stable, but the latter can fail for certain data **[second-hand: [Hammarling, Lucas](https://eprints.maths.manchester.ac.uk/1192/)]**. For sequences of updates and downdates, Stewart extends the relational stability **[second-hand: abstract in a search result]**.
- **Details decide.** Hyperbolic rotations are stable for downdating in factored form and unstable if applied directly **[read: [Stewart, Van Dooren](https://perso.uclouvain.be/paul.vandooren/publications/StewartV97.pdf), citing Bojanczyk et al.]**.
- **LINPACK `DCHDD`** itself warns of inaccurate results, for example if the deleted row nearly reduces the rank **[read: [source](https://www.netlib.org/linpack/dchdd.f)]**.
- **Hochman's AAA** downdates the Cholesky factor of `L^H L` with LINPACK. The patent advises an SVD of `L` when `R` is too ill-conditioned, and expects this only near interpolation of all data **[read: [US 11,288,339](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11288339), by OCR]**. A selection with `eps` near rounding level is close to that case **[inferred]**.
- **Corrected seminormal equations** (Björck, Park, Eldén; in blocks Eldén, Park) need the original matrix to correct the solution. The papers could not be opened, so no cost or bound is given here.

## 4. Cheap checks

Costs of this table are our counts **[inferred]**.

| Check | Cost | What it shows | What it misses |
|---|---|---|---|
| `rho` of the last pass with `lambda_min(K)` (section 2) | none in `N` | risk of a poor new column | an `E` that is already large |
| `||Q^H v||` of the new column | `2 N m` | its loss of orthogonality, exactly; the same product as rank 1 | errors in the older columns |
| Condition of `S` | `O(m^2)` estimated, `O(m^3)` by an SVD | loss of digits in `S^(-1)`, need for a rebuild | `E`, if `K` itself is wrong |
| Leverage of the deleted rows, `||S^(-H) q^H||^2` | `O(m^2)` per row | for one row, `1 -` leverage is the smallest eigenvalue of the relative downdate | the history |
| **Random probe** `||Q^H (Q x) - K x||` | `4 N m` per vector | `||E||` in the 2-norm, with a known probability | errors far below its own rounding |
| One column of `Q^H Q` per step, in turn | `2 N m` | `E` exactly in that column, and repairs it | up to `m` steps old |
| `xi_est` of Barlow 2015 | free with rank 5 | lower bound of the loss of orthogonality; close to it in his test [read] | silent unless a deletion is near rank deficiency |
| Full `Q^H Q - K` | `N m^2` | everything | - |

- **Random probe.** For `r` independent Gaussian vectors, `||B|| <= alpha sqrt(2/pi) max ||B x_i||` fails with probability at most `alpha^(-r)`, for real `B` ([Halko, Martinsson, Tropp](https://arxiv.org/abs/0909.4061), Lemma 4.1) **[read]**. One vector with `alpha = 10` fails in at most 10 %, two in at most 1 %. The probe should be scaled: with `x = S^(-1) y` and the result multiplied by `S^(-H)` it estimates `eta` of section 2 **[inferred]**. Its cost is that of one pass of the reorthogonalization, so every step or every few steps is affordable **[inferred]**.
- **Pivots do not bound the condition.** The smallest diagonal entry of a triangular matrix gives only a lower bound of the norm of its inverse. It can be too small by an arbitrary factor without pivoting, and by about `2^(m-1)` with it, though more than a factor of 10 is very rare then ([Higham 1987](https://eprints.maths.manchester.ac.uk/695/)) **[read]**. The prototype does not pivot. This supports the suspicion in #164 that `K` is worse than its pivots show, but does not prove it **[inferred]**.
- **Estimators.** LAPACK `xTRCON` estimates the condition of a triangular matrix **[read: [source](https://github.com/Reference-LAPACK/lapack/blob/master/SRC/dtrcon.f)]**. In Higham's tests the `O(m^2)` estimators were reliable to an order of magnitude **[read]**. As the selection computes an SVD of an `m x m` matrix anyway, an SVD of `S` is affordable for a prototype **[inferred]**.
- **Why `||L w||` shows nothing** **[inferred].** `||L w||^2` and `||R w||^2` differ by `y^H E y` with `y = G w`. For the smallest singular value `y` is itself tiny, so a large `E` has little effect. The other singular vectors of `R` do not have this protection, which fits the fault seen in the pencil of ESPIRA-II.
- **Sketches.** Randomized Gram-Schmidt can certify the quality of its sketch afterwards from small matrices ([Balabanov, Grigori](https://arxiv.org/abs/2011.05090)). The example there needs more than 530 rows for the certificate **[read]**, so it does not suit small `N` **[inferred]**.

## 5. Failure cases to put into the prototype's tests

All **[inferred]** from the sources above:

- the Dirichlet kernel with `N = 2000`, `eps = 1e-10` and `1e-17` (the fault of #164): record `||E||`, `eta`, `lambda_min(K)`, `rho` and the number of passes in every step;
- a new column in the span of the others to rounding: `L` of exact rational data, after the right number of terms;
- a deleted row with leverage near 1;
- the Läuchli matrix of Barlow et al., for the error of `L = Q G`;
- small `N` (100 to 200) with `m` near 60, where the deleted rows are a large part of `Q`;
- `f32`, where `cond(Q)` near `4e3` already breaks a Cholesky QR.

To separate the causes, compare with the zeros stored, the measured values stored, and `K` formed afresh in every step.

## 6. Open, and sources not opened

- Whether storing `Q^H v` cures the fault, and why more passes did not.
- No analysis was found of a long sequence of deletions with a non-orthonormal `Q`, nor any criterion for a rebuild before the Cholesky factorization fails.
- No test in single precision was found for any of the methods for deletion.
- Could not be opened, as the sites refused or require a login:
  - Daniel, Gragg, Kaufman, Stewart, [Math. Comp. 30 (1976)](https://doi.org/10.1090/S0025-5718-1976-0431641-8)
  - Björck, Park, Eldén, [SIMAX 15 (1994) 549](https://doi.org/10.1137/S089547989222895X)
  - Eldén, Park, [SIMAX 15 (1994) 1018](https://doi.org/10.1137/S089547989223691X)
  - Bojanczyk, Brent, Van Dooren, de Hoog, [SISSC 8 (1987) 210](https://doi.org/10.1137/0908031), abstract only
  - Yoo, Park, [BIT 36 (1996)](https://doi.org/10.1007/BF01740553)
  - Liu, [J. Comput. Appl. Math. 235 (2011)](https://doi.org/10.1016/j.cam.2010.09.003)
  - Stewart, on the stability of sequential updates and downdates (1995)
- Not looked for: Ruhe (1983), Malard and Paige, and the paper on Cholesky QR done twice; they are quoted through others.
