# Reorthogonalization and breakdown in the Golub-Kahan-Lanczos bidiagonalization: what the sources prescribe

Research note for issue #51 (map: #50, bug report: #43). It answers three
questions about the kernel in `src/lanczos.rs` (one pass of classical
Gram-Schmidt per Lanczos vector, no test of `alpha_k` / `beta_k` alone):

1. the "twice is enough" results and the criterion of Daniel, Gragg, Kaufman
   and Stewart (DGKS) for a conditional second pass;
2. how implementations treat a zero or rounding-level `alpha_k` / `beta_k`;
3. relative to what "rounding level" is measured, and with which constants.

## How to read this note

Every statement carries one of three marks.

- **[V]** verified: read in the source named, on 2026-12-14. Code is cited at
  a commit; quotations are verbatim.
- **[R]** reported: the primary source was not read; the statement is what a
  second source, itself read, says about it. The second source is named.
- **[I]** inference: reasoning of this note from verified statements. Not
  measured; the prototype has to confirm it.

Two primary sources could **not** be read, and nothing below is marked [V] on
their authority:

- Daniel, Gragg, Kaufman, Stewart, *Reorthogonalization and stable algorithms
  for updating the Gram-Schmidt QR factorization*, Math. Comp. 30 (1976),
  772-795. The publisher's site refused the download (HTTP 403).
- Parlett, *The Symmetric Eigenvalue Problem*, Prentice-Hall 1980, section 6.9
  / pp. 105-109 (the Kahan-Parlett "twice is enough" algorithm). Not available
  online.

## Sources read

| Key | Source |
|---|---|
| GLRE | Giraud, Langou, Rozloznik, van den Eshof, *Rounding error analysis of the classical Gram-Schmidt orthogonalization process*, CERFACS TR-PA-04-77, the preprint of Numer. Math. 101 (2005) 87-100. <https://hpcg.icl.utk.edu/files/publications/2005/icl-utk-250-2005.pdf>. The preprint was read, not the journal version. |
| STR-1 | Hernandez, Roman, Tomas, Vidal, *Orthogonalization Routines in SLEPc*, SLEPc Technical Report STR-1. <https://slepc.upv.es/release/_static/reports/str1.pdf> |
| STEWART | Stewart, *The Gram-Schmidt Algorithm and Its Variations*, UMIACS TR-2004-84 / CS TR-4642 (2004). <https://drum.lib.umd.edu/bitstreams/ae1926bb-b5f2-405d-b59d-3e328f686dd4/download> |
| TOMS686 | Reichel and Gragg, Algorithm 686, *FORTRAN subroutines for updating the QR decomposition*, ACM TOMS 16 (1990); the code, whose header says its routines "are implementations of slight modifications of algorithms described by J.W. Daniel et al., Math. Comput. 30 (1976)". <https://netlib.org/toms/686> |
| PROPACK | Larsen, PROPACK 2.1, as kept in `scipy/PROPACK` at commit `36f9526`: `double/dlanbpro.F`, `double/dreorth.F`, `double/dgetu0.F`. <https://github.com/scipy/PROPACK/tree/36f95269ecee6ae42af0c00707b3c3cf3f869a35/double> |
| LARSEN | Larsen, *Lanczos bidiagonalization with partial reorthogonalization*, DAIMI PB-357 (1998), with the MATLAB sources of PROPACK in its appendix. <http://sun.stanford.edu/~rmunk/PROPACK/paper.ps.gz>. Read as text extracted from the PostScript; the extraction dropped some letters, restored in the quotations. |
| LSQR-P | Paige and Saunders, *LSQR: An algorithm for sparse linear equations and sparse least squares*, ACM TOMS 8 (1982) 43-71. <https://web.stanford.edu/group/SOL/software/lsqr/lsqr-toms82a.pdf> |
| LSQR-C | `lsqr.f90` of the Stanford SOL distribution (2007). <https://web.stanford.edu/group/SOL/software/lsqr/f90/lsqrf90.zip>; and SciPy's port, `scipy/sparse/linalg/_isolve/lsqr.py` at commit `9ab7e87`. |
| ARPACK | `arpack-ng` at commit `315a4ac`: `SRC/dsaitr.f`, `SRC/dgetv0.f`. <https://github.com/opencollab/arpack-ng/tree/315a4ac48aa8cc775548358776bd3fd87f73fb75/SRC> |
| SLEPC | SLEPc at commit `1cbd152`: `src/sys/classes/bv/interface/bvorthog.c`, `bvfunc.c`, `src/svd/impls/lanczos/gklanczos.c`, `src/svd/impls/trlanczos/trlanczos.c`. <https://gitlab.com/slepc/slepc/-/tree/1cbd1521d12f4ab8f9f733aec3f1f208e615b677> |
| IRLBA | `irlba` (Baglama, Reichel, Lewis) at commit `5aecd9c`: `R/irlba.R`, `R/utility.R`. <https://github.com/bwlewis/irlba/tree/5aecd9ca35ea3da5ba199f218e6827bbf80575d4> |

## 1. The second reorthogonalization

### 1.1 "Twice is enough" holds for vectors of numerical full rank only

**[V] GLRE, Theorem 2.** For CGS2 (every vector orthogonalized exactly twice
by classical Gram-Schmidt):

> Theorem 2. Assuming `c4 u kappa(A) < 1`, the loss of orthogonality of the
> vectors Q computed by the CGS2 algorithm can be bounded as
> `||I - Q^T Q|| <= c5 u`, where `c4 = O(m^2 n^3)` and `c5 = O(m n^(3/2))`.

Here `A` is the `m x n` matrix of the vectors that are orthogonalized, `u` the
unit roundoff. The summary states the hypothesis in words: "provided the
initial set of vectors has numerical full rank, two iterations of the
classical Gram-Schmidt algorithm are enough". For a single pass (CGS),
Theorem 1 gives `||I - Q^T Q|| <= c3 u kappa^2(A) / (1 - c2 u kappa^2(A))`
under `c2 u kappa^2(A) < 1`.

**[V] GLRE, eq. (3.30) and (3.33).** Under the hypothesis the vector after the
first pass is bounded below, `||v_j|| >= sigma_min(A) (1 - c7 u kappa(A))`,
and the second pass does not shrink it:
`||v_j|| / ||w_j|| <= [1 - c9 u kappa(A)]^(-1)`. So, where the theorem
applies, the second pass leaves the norm essentially unchanged. A second pass
that shrinks the vector again is therefore the sign that the hypothesis is
violated.

**[V] GLRE on DGKS** (p. 2-3): "Under certain assumptions they proved that
either the algorithm converges (theoretically in an infinite number of steps
but in practice rapidly) to a sufficient level of orthogonality or the
termination criterion they use may continually fail to be satisfied."

**[V] STEWART, section 7** (by one of the DGKS authors): with one
reorthogonalization, "if `kappa(X) eps_M` is sufficiently less than one then
the computed Q is orthogonal to working accuracy [...] only one
reorthogonalization is required [...] However, if the hypothesis on the
condition number of X is violated, then `u1` or `u2` in the algorithm may be
zero or `u2` may also suffer loss of orthogonality. A complete implementation
would take these problems into account."

**[V] STR-1, p. 6:** "it is generally accepted that a single
reorthogonalization step is sufficient in practice. This was already suggested
by the 'twice is enough' algorithm described in [Parlett, 1980, section 6.9]
[...] However, this statement can only be applied in the case of not 'too
ill-conditioned' matrices." It adds that in Krylov methods the basis becomes
numerically rank deficient when a Ritz pair converges, so "Gram-Schmidt
implementations should be prepared for more than two orthogonalizations".

**[R] Kahan-Parlett.** That the "twice is enough" algorithm is in Parlett's
book, section 6.9 / pp. 105-109, is reported by STR-1, by the comments of
ARPACK (`dsaitr.f`: "discussed in Parlett's book SEP, page 107"), of TOMS686
and of PROPACK (`dreorth.F`). LARSEN's MATLAB `reorth` takes the constant
`0.5` with the comment "This choice guaranties that
`|| Q^T*r_new - e_{k+1} ||_2 <= 2*eps*||r_new||_2`. cf. Kahans 'twice is
enough' statement proved in Parletts book." The statement of the theorem in
the book, and its constant, were not verified.

### 1.2 The DGKS criterion, and the constants in use

The test compares the norm of the vector after a Gram-Schmidt pass with its
norm before that pass, and repeats the pass while the vector has shrunk by
more than a fixed factor.

**[R] DGKS, as reported by STR-1, eq. (6)-(8):** the criterion of the paper is
`||q~|| + omega ||Q^T q~|| <= theta ||q||`, with `q~` the vector before the latest
pass, a user parameter `theta > 1` and a parameter `omega` that depends on
the arithmetic; "Experiments carried out by the authors show satisfactory
results with `omega = 0`", which leaves the simpler criterion `eta ||q~|| <= ||q||` with
`eta = 1/theta`, and "A value of `eta = 1/sqrt(2)` is generally used, as
proposed in [Daniel et al., 1976] or [Reichel and Gragg, 1990]". Neither the
exact form of the test nor the value `1/sqrt(2)` was verified in the paper.

**[V] The constants in the codes read:**

| Code | Test for accepting the vector | Passes at most | Reference norm |
|---|---|---|---|
| TOMS686 `DORTHO` | `SIGMAV .GT. 0.717D0*SIGOLD` | 2 | norm before the pass (the input is scaled to norm one first) |
| ARPACK `dsaitr.f` l. 656, 753, 771 | `rnorm .gt. 0.717*wnorm`, then `rnorm1 .gt. 0.717*rnorm` | 3 (`iter .le. 1`) | first `wnorm = ||OP v_j||`, the product before anything is subtracted; then the norm before the pass |
| ARPACK `dgetv0.f` l. 375-378 (restart vector) | `rnorm .gt. 0.717*rnorm0` | 6 (`iter .le. 5`) | norm before the pass |
| PROPACK `dreorth.F` l. 64, 94, called with `kappa = 0.717d0` | `normvnew.gt.alpha*normvnew_0` | 5 (`NTRY=5`; the comment says "after 4 tries") | norm before the pass; on entry, the norm after the three-term recurrence |
| LARSEN, MATLAB `reorth` | `normr < alpha*normr_old` repeats, default `alpha = 0.5` | 2 | norm before the pass |
| SLEPc `bvorthog.c` l. 176-187, `bvfunc.c` l. 185 | repeat while `nrm < eta*onrm`, `orthog_eta = 0.7071`, refinement "if needed" by default | 3 (`l<3`) | norm before the pass |
| STEWART, section 7 | skip the second pass if `norm(u1)/norm(X(:,k)) > 0.5` | 2 | norm before the pass |

So the constant in use is `1/sqrt(2)` (written `0.717` or `0.7071`) or `0.5`.
STR-1 reports Hoffmann (1989) for `0.5` giving orthogonality "of the order of
the machine precision, for both CGS and MGS" [R].

**[V] STR-1, p. 6:** Giraud and Langou "claim that criterion (8) may not be
robust enough if only one reorthogonalization is allowed, and propose a
different one: `sum_k |r_kj| <= L ||q_j||`" with `L < 1`. Not followed up
here.

### 1.3 When the vector is still negligible after the second pass

Every code read treats a vector that fails the test again as lying in the
span of the basis: it is **not normalized**. The vector is set to zero, or a
flag is raised.

- **[V] TOMS686 `DORTHO`:** after one reorthogonalization that fails the test,
  "W LIES IN SPAN(Q) NUMERICALLY": `INFO=1`, `S(N+1)=0D0`, `CALL DZERO(V,M)`.
- **[V] ARPACK `dsaitr.f` l. 771-781:** "Otherwise RESID is numerically in the
  span of V": the residual is set to zero and `rnorm = zero`. The next step
  then finds `rnorm` exactly zero and restarts (section 2).
- **[V] PROPACK `dreorth.F` l. 96-98:** `normvnew = zero`, "vnew is
  numerically in span(V) => return vnew = (0,0,...,0)^T". LARSEN's MATLAB
  `reorth`: "r is in span(Q) to full accuracy => accept r = 0 as the new
  vector."
- **[V] SLEPc `bvorthog.c` l. 185-186:** "linear dependence check: criterion
  not satisfied in the last iteration": `lindep` is set, and the norm stored
  next to the coefficients is set to `0.0`. STR-1 gives the rationale: "we
  consider that vector x_j is linearly dependent if the selective refinement
  criterion is still satisfied after the extra refinement step."
- **[R] DGKS, as reported by STR-1, p. 7:** "Daniel et al. [1976] suggest to
  check if `||q_j|| <= sigma ||x_j||`, where `sigma > 0` is a parameter
  somewhat smaller than the basic machine unit, and in that case, `q_j` is
  indistinguishable from rounding error and should be replaced by
  `||q_j|| e_l`, where the l-th row of `Q_{j-1}` is that of minimal length."
  (A replacement by a coordinate vector serves the updating of a QR
  factorization, which needs some orthonormal vector; a Krylov method wants
  to know that the space is exhausted.)

### 1.4 Does it apply when the products are exact?

**[I]** The theorem does not: constant samples at an FFT length make the
vectors handed to Gram-Schmidt exactly dependent, so `c4 u kappa(A) < 1`
fails, and by STEWART the result of the second pass "may be zero" or may
"suffer loss of orthogonality". A second pass alone, followed by the
normalization, therefore does not repair #43: it would normalize a vector
that is smaller still, or divide nothing if it is exactly zero.

**[I]** The DGKS test with the rule of section 1.3 does apply, and this is
the case it is made for. With exact products the new vector is exactly in the
span of the basis; a pass removes it up to the rounding of the pass itself,
so each pass shrinks it by a factor of the order of `u`, far below `0.717`
(the measurement of #43, `alpha_1 ~ 1e-29` after one pass from a product of
order one, shows two such reductions: the three-term recurrence and the
pass). The test fails at the second pass again and the vector is declared
zero. This is the branch "the termination criterion may continually fail" of
DGKS as GLRE reports it.

**[I]** The complementary case matters for the choice. When the products
carry rounding errors, the vector that is left is noise of the order
`u ||A||` that is *not* in the span of the basis. A pass does not shrink
noise, so the relative test accepts it: with the reference norm of PROPACK
(after the three-term recurrence) the first pass already passes; with the
reference norm of ARPACK (`||OP v_j||`) the first test fails and the second
passes. A relative test therefore detects an exact breakdown and not a
breakdown blurred by rounding errors; that one needs the threshold of
section 3, relative to `||A||`. PROPACK has both, in this order (section 2).

**[I]** A conditional second pass leaves the fits without breakdown
bit-identical only as far as the test never triggers on them; a vector that
loses more than a factor `0.717` (or `0.5`) in the pass gets a second pass
and changes in its last digits. How often that happens on the fixtures is a
question for the prototype.

## 2. Breakdown: what the implementations do

**[V] PROPACK** (`dlanbpro.F`, l. 372-409 for `alpha_j`, l. 503-539 for
`beta_{j+1}`; lower bidiagonal form). After the reorthogonalization:

```fortran
         if (alpha .lt. anorm*epsn .and. j.lt.k) then
            rnorm = alpha
            alpha = zero
c     | Try to build an orthogonal subspace, starting  |
c     | with a random vector.                          |
            call dgetu0('t', m, n, j-1, 3, V(1,j), alpha, V, ldv, ...
            if (alpha .eq. zero) then
c     | We failed to generate a new random vector      |
c     | in span(A^T) orthogonal to span(V(:,1:j-1)).   |
c     | Most likely span(V(:,1:j-1)) is an invariant   |
c     | subspace.                                      |
               k = j-1
               ierr = -j
               goto 9999
            else
c     | We have managed to generate a random vector     |
c     | in span(A^T) orthogonal to V(:,1:j-1), so we    |
c     | can continue the LBD and "deflate" the subspace |
c     | by setting alpha_{j} = 0.                       |
              call dsafescal(n,alpha,V(1,j))
               alpha = zero
```

That is: the small coefficient is **set to zero** (deflation), the vector is
**replaced** by `A^T r` or `A r` for a random `r` (`dgetu0.F`, up to 3
tries), orthogonalized against the basis with `kappa = 0.717`, and the
recurrence continues; if no such vector is found the routine **stops** with
`IERR < 0`, "An invariant subspace of dimension -J was found". The vector is
never normalized by the small coefficient. LARSEN's MATLAB `lanbpro` has the
same rule: "If alpha is 'small' we deflate by setting it to 0 and attempt to
restart with a basis for a new invariant subspace by replacing r with a
random starting vector", with the test
`alpha(j) < max(n,m)*anorm*eps & j<k`.

PROPACK continues because it computes singular triplets of a matrix whose
Krylov space from one vector may not hold them all. The random vector is
taken in the range of `A` or `A^T`, so for a matrix of low rank the restart
fails once the range is exhausted, and the routine stops.

**[V] LSQR** (LSQR-C, `lsqr.f90` l. 519-527; the same in SciPy's `lsqr.py`
l. 446-452):

```fortran
      if (beta > zero) then
         call dscal (m, (one/beta), u, 1)
         call dscal (n, (- beta), v, 1)
         call Aprod (2,m,n,v,u,leniw,lenrw,iw,rw)
         alpha  = dnrm2 (n, v, 1)
         if (alpha > zero) then
            call dscal (n, (one/alpha), v, 1)
         end if
      end if
```

LSQR guards only against a division by an **exact** zero. It has no threshold
on `alpha` / `beta`, no reorthogonalization, no restart and no deflation. It
stops through its tests on the residuals (`test1 <= rtol`, `test2 <= atol`,
`test3 <= ctol`). LSQR-P gives the reason for the underlying Lanczos process
(p. 45): "If there were no rounding error we would have `V_k^T V_k = I`, and
the process would therefore terminate with `beta_{k+1} = 0` for some
`k <= n`. Some other stopping criterion is needed in practice, since
`beta_{k+1}` is unlikely to be negligible for any k."
**[I]** LSQR is no model for the kernel: it needs no orthogonal basis, only
the recurrences, which hold "to within machine precision" (LSQR-P, section
3) whatever the orthogonality. An exactly zero `beta` makes the rotation
`sn = beta/rho` zero and with it `phibar`, so the residual tests end the
iteration.

**[V] ARPACK** (`dsaitr.f`, symmetric Lanczos; the SVD is computed through it
by SciPy's `svds` and others). The test of the coefficient is for an
**exact** zero, l. 378: "Check for exact zero. Equivalent to determining
whether a j-step Arnoldi factorization is present. `if (rnorm .gt. zero) go
to 40`". The exact zero is produced by the rule of section 1.3. Then:
"Invariant subspace found, generate a new starting vector which is orthogonal
to the current Arnoldi basis and continue the iteration" (`dgetv0`, up to 3
tries, l. 414); after that, "Give up after several restart attempts. Set INFO
to the size of the invariant subspace which spans OP and exit": `info = j - 1`.
A nonzero `rnorm` below `safmin` is only scaled with care (`dlascl`), not
treated as a breakdown.

**[V] SLEPc** (`gklanczos.c`, `SVDTwoSideLanczos`, l. 58-109): each vector is
orthonormalized by `BVOrthonormalizeColumn(..., PETSC_FALSE, ..., &lindep)`;
when `lindep` is set the recurrence **stops** at that step (`*n = i; break;`)
and reports `breakdown`. `replace` is `PETSC_FALSE`, so no random vector is
substituted inside the recurrence. In the thick-restart solver
(`trlanczos.c`, l. 513-521) a breakdown is logged ("Breakdown in
bidiagonalization"), a new random vector is orthonormalized against the
basis, and if that fails too the solver ends with `SVD_DIVERGED_BREAKDOWN`.
The one-sided variant, which does not orthogonalize the left vectors, has
`PetscCheck(PetscAbsReal(b)>10*PETSC_MACHINE_EPSILON, ..., "Recurrence
generated a zero vector; use a two-sided variant")` (l. 140).

**[V] IRLBA** (`irlba.R`, l. 223, 425-432, 465-470, 510-516): after one
classical Gram-Schmidt pass (`orthog` in `utility.R` is `Y - X (X^H Y)`), a
norm below `eps2` is treated as a breakdown: the vector is **replaced by a
random one**, orthogonalized and normalized, and the coefficient is **set to
zero** (`S <- 0`, `R <- 0`). In the first step it is an error ("starting
vector near the null space"). After more than three such events the working
dimension is increased.

**Summary [V].** No implementation that keeps an orthogonal basis normalizes
a vector found negligible. They agree on setting the coefficient to zero;
they differ in what follows, by purpose:

| Code | On breakdown |
|---|---|
| PROPACK | coefficient := 0, restart with `A r` / `A^T r` for random `r`; stop with `IERR < 0` if that is in the span too |
| ARPACK | restart with a random vector orthogonal to the basis (3 tries); else exit with the dimension of the invariant subspace |
| SLEPc `gklanczos` | stop the recurrence at the step, report breakdown |
| SLEPc `trlanczos` | new random vector; `SVD_DIVERGED_BREAKDOWN` if that fails |
| IRLBA | coefficient := 0, random vector, continue |
| LSQR | nothing beyond avoiding a division by exact zero |

**[I] For the kernel.** The kernel wants the row space of a matrix of low
rank, and a breakdown says that the Krylov space of the starting vector is
exhausted. With the upper bidiagonal form of `src/lanczos.rs`
(`A Q_k = P_k B_k`), `alpha_k = 0` means `A q_{k+1}` lies in the span of
`P_k`: the left space is complete after `k` vectors while the right space has
`k + 1`. A stop (SLEPc `gklanczos`, or PROPACK when its restart fails) fits
this purpose; a restart with a random vector serves solvers that must find
further singular triplets. Whether a random restart in the range of `A` would
find anything is exactly PROPACK's test, and for constant samples (rank one)
it cannot. How the step that collapsed counts toward the Lanczos rank is the
open point of the map, not answered by the sources.

## 3. The threshold

**[V] What is compared with what:**

| Code | Test | Relative to | Constant |
|---|---|---|---|
| PROPACK `dlanbpro.F` l. 146-149, 372, 503 | `alpha .lt. anorm*epsn`, `beta .lt. anorm*epsn` | `anorm`, an estimate of `\|\|A\|\|_2` | `epsn = max(m,n)*eps`, `eps = dlamch('e')` |
| LARSEN MATLAB `lanbpro` | `alpha(j) < max(n,m)*anorm*eps` | the same | the same |
| ARPACK | `rnorm .gt. zero` after the DGKS rule | the norm before the pass (through section 1.3) | `0.717`, at most 3 passes |
| SLEPc | `lindep` from the DGKS rule | the norm before the pass | `0.7071`, at most 3 passes |
| SLEPc one-sided | `\|b\| > 10*PETSC_MACHINE_EPSILON` | nothing (absolute) | `10` |
| IRLBA | `S < eps2` | nothing (absolute) | `eps2 = eps^(4/5)` (argument `invariant_subspace_tolerance`) |
| LSQR | `beta > zero`, `alpha > zero` | nothing | exact zero |

**[V] PROPACK's `anorm`** (`dlanbpro.F`): the argument `doption(3)` if
positive, "Estimate of `|| A ||`"; otherwise built up from the coefficients
computed so far and never decreased: `anorm = max(anorm, FUDGE*alpha)` at the
first step and then `anorm = max(anorm, a1)` with, for example (l. 454-458),
`a1 = amax*sqrt((alpha/amax)**2 + (beta/amax)**2 + (alpha/amax)*beta_prev/amax)`,
with `FUDGE = 1.01d0` in the companion formulas, and `anormest = ||A r|| /
||r||` from the random vectors of `dgetu0`. It is an estimate of the spectral
norm, updated at every step, not `||A||_F`.

**[V] The order of the tests in PROPACK:** the reorthogonalization with its
DGKS rule comes first (it may already return an exact zero), the test against
`anorm*epsn` second. The reorthogonalization is skipped when the coefficient
is exactly zero (`.and. alpha.ne.zero`).

**[R]** DGKS's own threshold for "indistinguishable from rounding error" is
`||q_j|| <= sigma ||x_j||` with `sigma` "somewhat smaller than the basic
machine unit", relative to the norm of the vector before the
orthogonalization (STR-1, p. 7). Not verified in the paper.

**[I] For the kernel.**

- The two families of thresholds differ in what they see (section 1.4). The
  relative one (norm before the pass, constant `0.717` or `0.5`, section 1.3)
  needs no estimate of `||A||` and detects the exact breakdown of #43. The
  absolute one (`max(m,n) * eps * ||A||_2`, PROPACK) also detects a breakdown
  blurred by the rounding errors of the products, provided those errors are
  below the threshold.
- PROPACK's factor `max(m,n)` is its allowance for the rounding errors of the
  products and of the reorthogonalization. ADR 0005 measured errors of the
  Hankel products of up to `2000 u` and chose `max(eps, u^(3/4))` for its
  test for that reason; whether `max(m,n) * u` covers the products with the
  Hankel matrix is not something the sources can say. IRLBA's `eps^(4/5)` is
  the one constant found that is of the same kind as ADR 0005's `u^(3/4)`,
  but it is absolute and presumes a scaling of the matrix.
- The kernel already accumulates `||A||_F^2 = sum (alpha_k^2 + beta_k^2)`.
  It bounds `||A||_2` from above, by a factor of at most the square root of
  the rank, so it can stand in for PROPACK's `anorm` with a slightly larger
  threshold. The partial sum underestimates the norm in the first steps, as
  PROPACK's running maximum does.
- The measured collapse (`alpha_1 ~ 1e-29` against `||A||` of order one to
  ten) is more than ten orders below any of these thresholds; the choice of the
  constant matters only for the breakdowns blurred by rounding errors, such
  as the case ADR 0005 left open.

## Answers in brief

1. **Second pass.** "Twice is enough" is a theorem for vectors of numerical
   full rank (`c u kappa < 1`, GLRE Theorem 2 [V]); it says nothing for an
   exactly dependent vector, which is the case of #43. The conditional form:
   repeat the pass while the norm after it is below `eta` times the norm
   before it, `eta = 1/sqrt(2)` (`0.717` in ARPACK, PROPACK and TOMS686,
   `0.7071` in SLEPc [V]) or `0.5` (Larsen's MATLAB code, Stewart 2004 [V]);
   the attribution of the test and of `1/sqrt(2)` to DGKS is reported, not
   verified. If the test still fails after the allowed passes (2 to 5), the
   vector is declared to be in the span and set to zero; it is never
   normalized [V].
2. **Breakdown.** PROPACK sets the coefficient to zero and restarts with a
   random vector in the range of `A`, stopping with an error code when that
   fails; ARPACK restarts likewise and gives up after three tries; SLEPc's
   Golub-Kahan-Lanczos stops and reports a breakdown; IRLBA substitutes a
   random vector; LSQR only avoids dividing by an exact zero and relies on
   its residual tests [all V]. For a kernel that wants the row space of a
   matrix of low rank, the stop is the matching rule [I].
3. **Threshold.** Either relative to the norm of the vector before the
   Gram-Schmidt pass with `eta` as above (ARPACK, SLEPc, TOMS686), or
   `alpha, beta < max(m,n) * eps * anorm` with `anorm` a running estimate of
   `||A||_2` from the coefficients (PROPACK) [V]. The first detects an exact
   breakdown only, the second also one blurred by rounding errors [I].

With exact products both rules fire [I]; none of this was measured on the
kernel.
