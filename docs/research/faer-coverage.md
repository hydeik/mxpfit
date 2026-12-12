# faer coverage of the Eigen features mxpfit uses

Research note for issue #5. Investigated 2026-12-13.

- **faer version examined:** `faer 0.24.4` (published 2026-06-24, MSRV 1.84.0),
  which depends on `faer-traits 0.24.0`. This is the newest release on
  crates.io at the time of writing
  ([crates.io/crates/faer](https://crates.io/crates/faer)).
- **Method:** every faer claim below was checked against the published
  `faer-0.24.4` / `faer-traits-0.24.0` crate sources (the same text docs.rs
  renders), and the central ones were additionally compiled and run in a
  throwaway probe crate pinned to `faer = "=0.24.4"` (rustc 1.100.1) for all
  four scalars. Claims that could not be verified are listed in
  [Not verified](#not-verified).

## Answer in brief

faer 0.24.4 covers the storage, views, BLAS-like products and every standard
decomposition mxpfit takes from Eigen, for `f32`, `Complex<f32>`, `f64` and
`Complex<f64>`, through one generic code path (`T: ComplexField`).

There is **one correctness gap and three smaller ones**:

1. **Unpivoted QR is not a drop-in for `Eigen::HouseholderQR` on graded
   matrices.** Since 0.22 faer's unpivoted QR is "rank revealing": it skips a
   column whose remaining norm is below `16 * (m - row) * eps` times the full
   column norm. The con-eigensolver feeds QR exactly such a matrix
   (`G = D (X^T X) D`), and faer then returns zeros where the tiny diagonal
   entries of `R` should be. Reproduced; see
   [HouseholderQR](#householderqr-the-one-real-gap). The QR step of the
   con-eigensolver must be hand-written (faer's Householder primitives can be
   reused).
2. **No Jacobi SVD, and `Svd::solve_lstsq` does not truncate small singular
   values.** Eigen's `jacobiSvd().solve()` (used for the Vandermonde
   least-squares fallback) applies a rank threshold; faer's divides by every
   singular value.
3. **No elementary functions on the scalar traits.** `ComplexField` /
   `RealField` have `sqrt`, `abs`, `conj`, `recip`, `hypot`, `eps`, but no
   `exp`, `ln`, `atan`, `powf`. mxpfit needs its own small `Scalar` trait on
   top.
4. **Accuracy is undocumented.** faer states no error bounds for any
   decomposition. None of mxpfit's uses of the *standard* decompositions needs
   more than ordinary backward stability, so this is a documentation gap, not a
   known defect.

## What the C++ code takes from Eigen

Found by grepping `include/mxpfit/`.

| Eigen feature | Where | Use |
|---|---|---|
| `Matrix`, `Array`, `Map`, `Ref`, `block/col/head/tail/segment`, `asDiagonal`, `triangularView` | everywhere | storage and views; `Map` re-uses a workspace buffer as an `n x n` matrix (`self_adjoint_coneigensolver.hpp:184`, `fast_esprit.hpp:115`) |
| products, `adjoint/transpose/conjugate`, `dot`, `norm`, `squaredNorm`, `noalias` | everywhere | e.g. `matX.transpose() * matX` and `U.adjoint() * diag * U.conjugate()` (plain transpose and conjugate of complex matrices are both needed, not only adjoint) |
| `BDCSVD<Matrix>(H, ComputeThinV)` | `esprit.hpp:197` | rectangular Hankel matrix, real or complex; singular values plus thin `V` only; values compared against an absolute threshold to pick the rank |
| `HouseholderQR<Ref<Matrix>>` (in place) | `self_adjoint_coneigensolver.hpp:201` | square `n x n` strongly graded `G`, real or complex; only `R` is used (`Q` never formed) |
| `SelfAdjointEigenSolver` (with vectors) | `balanced_truncation.hpp:131-133, 257` | real scalar case: small real symmetric `A1` |
| `ComplexEigenSolver` (with vectors) | `balanced_truncation.hpp:131-133, 257` | complex scalar case: small complex *symmetric* (non-Hermitian) `A1`; right eigenvectors needed, then rescaled so `x^T x = 1` |
| `MatrixBase::eigenvalues()` (i.e. `EigenSolver` for real, `ComplexEigenSolver` for complex, values only) | `esprit.hpp:240`, `fast_esprit.hpp:264`, `modified_prony_reduction.hpp:203` | small square non-symmetric `G`; complex eigenvalues, no vectors |
| `EigenSolver<Matrix>(companion, false)` | `mod_prony_reduction.hpp:170` | real companion matrix, values only |
| `NumTraits<T>::Real`, `::IsComplex`, `::epsilon()`, `numext::{abs,abs2,conj,real,imag,sqrt,exp,log,atan}` | everywhere | generic real/complex code |

Not named in the ticket but also used:

| Eigen feature | Where | Use |
|---|---|---|
| `jacobiSvd(ComputeThinU \| ComputeThinV).solve()` | `esprit.hpp:261`, `prony_like_method_common.hpp:188` | dense least squares for the overdetermined complex Vandermonde system |
| `colPivHouseholderQr().solve()` | `mod_prony_reduction.hpp`, `modified_prony_reduction.hpp` | small least-squares solves |
| `LeastSquaresConjugateGradient` with a custom matrix-free operator and preconditioner | `vandermonde_least_squares.hpp:261` | CGLS on the Vandermonde system |
| `triangularView<UnitLower>().solve()` / `solveInPlace` | `vandermonde_least_squares.hpp:224-227` | preconditioner application |

## Mapping

All paths are relative to `faer::` at 0.24.4. "Probe" means the item was
compiled and run generically for all four scalars.

| Eigen | faer 0.24.4 | Algorithm in faer | Status |
|---|---|---|---|
| `Matrix`, `Vector` | `Mat<T>`, `Col<T>`, `Row<T>`, `diag::Diag<T>` | column-major owned storage | covered (probe) |
| `Ref`, `block`, `col`, `head`... | `MatRef`/`MatMut`, `ColRef`/`ColMut`; `submatrix`, `subrows`, `subcols`, `col`, `row`, `get(range, range)`, `split_at` | lightweight views | covered (probe) |
| `Map` | `MatRef::from_column_major_slice`, `MatMut::from_column_major_slice_mut` | view over a slice | covered (source) |
| `adjoint/transpose/conjugate` | `.adjoint()`, `.transpose()`, `.conjugate()` (lazy, tracked in the type via `Conjugate`) | - | covered (probe) |
| products | operators `*`, `+`, `-`, `Scale`; `linalg::matmul::matmul(dst, Accum::{Replace,Add}, lhs, rhs, alpha, par)` | BLIS-style gemm with SIMD kernels | covered (probe) |
| `dot`, `norm`, `squaredNorm` | `a.adjoint() * b`, `norm_l2()`, `squared_norm_l2()`, `norm_max()` | - | covered (probe) |
| `asDiagonal` | `ColRef::as_diagonal()`, `Diag` | - | covered (source) |
| `triangularView().solve` | `linalg::triangular_solve::solve_{,unit_}{lower,upper}_triangular_in_place` | - | covered (probe) |
| `BDCSVD` | `Mat::thin_svd()`, `Mat::svd()`, `Mat::singular_values()`; low level `linalg::svd::svd(A, s, u: Option, v: Option, ...)` | Householder bidiagonalization (QR first when `m/n > 11/6`), then implicit QR iteration on the bidiagonal for `n < 128`, divide and conquer above | covered (probe). `ComputeThinV` only = low-level call with `u = None` |
| `HouseholderQR` | `Mat::qr()`; low level `linalg::qr::no_pivoting::factor::qr_in_place` | blocked Householder, **with rank-revealing column skipping** | **gap for graded matrices**, see below |
| `ColPivHouseholderQR` | `Mat::col_piv_qr()` + `SolveLstsq::solve_lstsq` | Householder with column pivoting | covered (probe) |
| `SelfAdjointEigenSolver` | `Mat::self_adjoint_eigen(Side)`, `self_adjoint_eigenvalues(Side)` | tridiagonalization, then QR algorithm for `n < 128`, divide and conquer above; eigenvalues nondecreasing (same order as Eigen) | covered (probe) |
| `EigenSolver` (real) | `Mat::eigenvalues()`, `Mat::eigen()`; low level `linalg::evd::evd_real` | Hessenberg reduction, multishift QR with aggressive early deflation (LAPACK-derived: internal names `lahqr_*`, license file `COPYING.LAPACK.BSD`), eigenvectors by back-substitution from the Schur form | covered (probe) |
| `ComplexEigenSolver` | same `Mat::eigenvalues()` / `Mat::eigen()`; low level `linalg::evd::evd_cplx` | same, complex Schur | covered (probe) |
| `JacobiSVD::solve` | `Svd::solve_lstsq` (no truncation) or `linalg::svd::pseudoinverse_from_svd_with_tolerance` | not Jacobi | **partial**, see below |
| `LeastSquaresConjugateGradient` | `matrix_free::lsmr::lsmr` with `BiLinOp` / `BiPrecond` | LSMR, not CGLS | different algorithm; see below |
| `NumTraits<T>::Real` | `<T as ComplexField>::Real`, alias `traits::Real<T>` | - | covered |
| `NumTraits<T>::IsComplex` | `T::IS_REAL` (associated const) | - | covered |
| `NumTraits<Real>::epsilon()` | `traits::math_utils::eps::<T::Real>()` | - | covered (probe) |
| `numext::{abs,abs2,conj,real,imag,sqrt}` | `math_utils::{abs,abs2,conj,real,imag,sqrt,recip,hypot,from_f64,from_real,mul_real}` or the `ComplexFieldExt` / `RealFieldExt` methods | - | covered |
| `numext::{exp,log,atan}` | none | - | **gap**, see below |

Notes on the generic eigen API: `Mat::<T>::eigen()` and `eigenvalues()` are a
single generic entry point for real and complex `T`; they dispatch on
`T::IS_REAL` internally and always return complex values
(`Vec<Complex<T::Real>>`, `Eigen<T::Real>` with `U()` and `S()` complex). That
replaces the C++ `conditional<IsComplex, ComplexEigenSolver, ...>` type switch.
`Eigen::U()` holds right eigenvectors; the low-level `evd_real` / `evd_cplx`
can also return left eigenvectors.

The crate docs say of the general eigendecomposition: "the order of the
eigenvalues is currently unspecified and may be changed in a future release".
mxpfit must not depend on that order (the C++ code does not: it filters and
sorts the Prony roots itself).

## Gaps in detail

### HouseholderQR: the one real gap

`faer/src/linalg/qr/no_pivoting/factor.rs` (0.24.4), in
`qr_in_place_unblocked`:

```rust
let norm = &info.norm.hypot(norm);              // norm of the whole column
let eps = &eps::<T::Real>();
let leeway = &from_f64::<T::Real>((m - row) as f64 * 16.0);
let threshold = eps * leeway * norm;
...
} else if info.norm > threshold {               // info.norm: norm of the part below the diagonal position
    /* apply the reflector */  row += 1;
}
col += 1;                                        // otherwise the column is skipped
```

A column whose trailing part is smaller than `16 (m - row) eps` times its full
norm is treated as linearly dependent: no reflector is applied and the row
index does not advance. The changelog entry for 0.22 says "make dense unpivoted
qr rank revealing". `QrParams` has no switch for it (only `blocking_threshold`
and `par_threshold`).

`Eigen::HouseholderQR` does no such thing; it applies all `min(m, n)`
reflectors.

This matters because the con-eigensolver computes the QR of
`G = D (X^T X) D`, where `D` is the diagonal of the rank-revealing
decomposition and spans many orders of magnitude. The high relative accuracy of
the algorithm depends on the small diagonal entries of `R` being computed, not
discarded. Probe result (`f64`, `n = 8`, `G = D B D` with `B` well conditioned,
`D_kk = 10^{-s k}`), comparing `|R_kk|` from `g.qr().R()` with a textbook
Householder QR:

| grading `s` | `QrInfo.rank` | result |
|---|---|---|
| 1, 2 | 8 of 8 | all `|R_kk|` agree to ~1e-16 relative |
| 3 | 6 of 8 | `R_77` returned as exactly `0` (reference `1.8e-42`) |
| 4 | 4 of 8 | `R_55, R_66, R_77` returned as exactly `0` (references `1.8e-40 ... 1.8e-56`) |

So faer's QR silently truncates as soon as the grading across the matrix
exceeds roughly `1 / (16 n eps)`. Con-eigenvalues that small are precisely the
ones balanced truncation needs resolved.

Consequence: port a plain (non-thresholding) Householder QR by hand for the
con-eigensolver. It is small, and faer's public
`linalg::householder::make_householder_in_place` plus the
`apply_block_householder_*` helpers can be reused. `Mat::qr()` remains fine for
ordinary least-squares use.

### Jacobi SVD and truncated least squares

faer has no Jacobi SVD (`linalg::jacobi` is only the `JacobiRotation` helper).
This does not affect the con-eigensolver, whose one-sided Jacobi SVD is ported
by hand anyway.

For the Vandermonde least-squares fallback, note that
`impl SolveLstsqCore for Svd` multiplies by `recip(S[i])` for every `i` with no
rank threshold, whereas Eigen's `SVDBase::solve` drops singular values below its
threshold. With nearly coincident Prony roots the Vandermonde matrix is
numerically rank deficient and the two behave differently. Options: truncate by
hand using `Svd::U/S/V`, use `pseudoinverse_from_svd_with_tolerance`, or use
`col_piv_qr().solve_lstsq()`.

### Matrix-free least squares

`faer::matrix_free` has `LinOp`, `BiLinOp`, `Precond`, `BiPrecond` and the
solvers `conjugate_gradient`, `bicgstab`, `lsmr` (stabilized in 0.22 per the
changelog). There is no CGLS. `lsmr` takes a *right* preconditioner; the C++
code passes a Cholesky-of-the-Gramian preconditioner to Eigen's
`LeastSquaresConjugateGradient`, which preconditions the normal equations. The
two are not interchangeable without re-deriving the preconditioner; either port
CGLS by hand (short) or re-express it for LSMR.

### Elementary functions

`faer_traits::ComplexField` provides `zero, one, nan, infinity, from_real,
from_f64, real, imag, conj, recip, sqrt, abs, abs1, abs2, mul_real, mul_pow2,
is_finite, is_nan`; `RealField` adds `epsilon, nbits, min_positive,
max_positive` and requires `PartialOrd + num_traits::Num + NumAssign`. Neither
has `exp`, `ln`, trigonometric functions or `powf`, and `RealField` does not
require `num_traits::Float`. mxpfit uses `exp`, `log` and `atan` on generic
scalars (`prony_like_method_common.hpp`, `quasi_cauchy_rrd.hpp`).

## Recommended generic-scalar pattern

faer's `c32` / `c64` are aliases for `num_complex::Complex<f32>` /
`Complex<f64>`, and `f32` / `f64` implement `num_traits::Float`, so the missing
functions come from `num-traits` / `num-complex` with no conversion.

```rust
use faer::traits::{ComplexField, RealField};
use num_complex::Complex;
use num_traits::Float;

/// Scalars mxpfit is generic over: f32, f64, Complex<f32>, Complex<f64>.
pub trait Scalar: ComplexField<Real: RealField + Float> {
    fn exp(self) -> Self;
    fn ln(self) -> Complex<Self::Real>;
    // ...only what the algorithms actually need
}
impl Scalar for f64 { /* f64::exp, Complex::new(x, 0.0).ln() */ }
impl Scalar for Complex<f64> { /* Complex::exp, Complex::ln */ }
// likewise f32, Complex<f32>
```

- `T::Real` replaces `NumTraits<T>::Real`; `T::IS_REAL` replaces `IsComplex`.
- Field arithmetic and `sqrt/abs/abs2/conj/real/imag/eps` come from faer
  (`faer::traits::math_utils::*` as free functions, or the extension-trait
  methods).
- Keep the trait crate-local and implement it for exactly the four scalars.
  That gives one place to absorb faer trait changes, and avoids bounding on both
  `ComplexField` and `num_complex::ComplexFloat` at use sites, which makes
  `abs`, `conj`, `sqrt`, `recip` ambiguous method calls.
- This pattern was compiled and run for all four scalars in the probe: thin
  SVD, V-only low-level SVD, QR, three least-squares solvers, general and
  self-adjoint eigendecompositions, `matmul` with `transpose`/`adjoint`/
  `conjugate` operands, and a triangular solve. Residuals were a few `eps` in
  each precision.

Import path: the public re-export is `faer::traits` (the `faer-traits` crate);
docs.rs renders the trait pages under `faer_traits`
([ComplexField](https://docs.rs/faer-traits/0.24.0/faer_traits/trait.ComplexField.html)),
not under `faer/traits/`.

### Stability of the trait API

- faer is pre-1.0 and publishes no stability or deprecation policy that I could
  find; every `0.x` bump is semver-breaking, and `faer` pins `faer-traits` to
  the matching minor.
- The current design dates from the 0.20-0.21 rewrite (changelog: "0.20 - 0.21:
  Project refactor"). `faer-traits` was first published as 0.21.0 on
  2025-01-13. Earlier releases (<= 0.19) used a different, incompatible
  `Entity`-based `ComplexField` (changelog entries for 0.8, 0.12, 0.13).
- Since then it has been steady. Comparing the `ComplexField` trait body across
  `faer-traits` 0.21.5, 0.22.1, 0.23.2 and 0.24.0: the same 77 associated
  items, the only difference being the bound on `type Index` (`Index` to
  `IndexCore`, in 0.22). The supertrait lists changed once, in 0.24 (the
  explicit `AddByRef/SubByRef/...` bounds were folded into `RefOps`;
  `RealField` now requires `num_traits::NumAssign`). Code that only *uses* the
  traits as bounds for the built-in scalars is unaffected by that kind of
  change; code that *implements* them for new types is not. mxpfit only needs
  the former.
- Most of the trait's surface is `*_impl` and `simd_*` plumbing; the intended
  user-facing API is the `math_utils` functions and `ext` traits.

## Accuracy properties

- **faer documents none.** No decomposition's docs state a backward-error
  bound, a relative-accuracy claim or a convergence guarantee. The strongest
  statements are qualitative: the crate docs call LLT/LBLT "good stability
  properties" and column-pivoted QR "more numerically stable for
  rank-deficient matrices"; the paper draft in the repository says the
  decompositions are "based on state of the art algorithms in order to
  guarantee numerical robustness". Failure to converge is reported as
  `SvdError::NoConvergence` / `EvdError::NoConvergence` (also returned for
  non-finite input to the bidiagonal SVD).
- The algorithms are the standard backward-stable ones (Householder
  reductions, bidiagonal QR / divide and conquer, multishift QR), so the
  expected behaviour is the usual one: singular values and eigenvalues accurate
  to about `eps * ||A||` in absolute terms, with no high relative accuracy for
  small singular values. Eigen's `BDCSVD` is in the same class (bidiagonalize,
  then divide and conquer, Jacobi for small blocks). mxpfit's use of the SVD in
  ESPRIT compares singular values against an absolute tolerance, which needs
  only absolute accuracy.
- The places where mxpfit needs high *relative* accuracy (quasi-Cauchy RRD,
  con-eigensolver, one-sided Jacobi) are hand-ported and do not rely on faer's
  decompositions, with the single exception of the QR step discussed above.
- Behaviour that differs from Eigen and can change results: QR column skipping
  (above), untruncated `Svd::solve_lstsq` (above), unspecified general
  eigenvalue order, and global parallelism (the high-level API uses rayon by
  default; pass `Par::Seq` to the low-level functions or call
  `faer::set_global_parallelism` for reproducible single-threaded runs).

## Not verified

- **Algorithm provenance and accuracy of faer's bidiagonal QR iteration.** The
  source carries no references; I did not establish whether it is a
  Demmel-Kahan style zero-shift iteration. Treated as "absolute accuracy only".
- **Head-to-head accuracy against Eigen.** No comparison of faer and Eigen
  results on mxpfit's actual matrices (Hankel matrices, spectral matrix `G`)
  was run; only self-consistency residuals on small test matrices.
- **`f32` behaviour on hard cases.** The probe exercised `f32` and
  `Complex<f32>` only on small, well-conditioned inputs.
- **Whether upstream regards the QR column skipping as intended for graded
  matrices**, or would accept a parameter to disable it. No issue was searched
  for or filed.
- **Patch-level changes in 0.24.1 - 0.24.4.** The changelog has a single "0.24"
  entry and does not itemize them.
- **LSMR as a replacement for CGLS** was read, not run.
- The Eigen-side statements (HouseholderQR applies every reflector;
  `SVDBase::solve` truncates at the rank threshold; `BDCSVD` structure) are from
  Eigen's documentation and source as I know them, not re-checked for this
  note.

## Sources

Primary, all for the versions named above:

- crates.io release list: <https://crates.io/crates/faer/versions>,
  <https://crates.io/crates/faer-traits/versions>
- Crate docs: <https://docs.rs/faer/0.24.4/faer/index.html> (decomposition
  overview, eigenvalue-order note, crate features)
- High-level solvers (`Qr`, `ColPivQr`, `Svd`, `SelfAdjointEigen`, `Eigen`,
  `SolveLstsq`): <https://docs.rs/faer/0.24.4/faer/linalg/solvers/index.html>,
  source `src/linalg/solvers.rs`
- SVD: <https://docs.rs/faer/0.24.4/faer/linalg/svd/fn.svd.html>, source
  `src/linalg/svd/mod.rs`, `src/linalg/svd/bidiag_svd.rs`
- EVD: <https://docs.rs/faer/0.24.4/faer/linalg/evd/index.html>, source
  `src/linalg/evd/mod.rs`, `src/linalg/evd/schur/{real,complex}_schur.rs`
- Unpivoted QR:
  <https://docs.rs/faer/0.24.4/src/faer/linalg/qr/no_pivoting/factor.rs.html>
- Householder helpers:
  <https://docs.rs/faer/0.24.4/faer/linalg/householder/index.html>
- matmul: <https://docs.rs/faer/0.24.4/faer/linalg/matmul/fn.matmul.html>;
  triangular solve:
  <https://docs.rs/faer/0.24.4/faer/linalg/triangular_solve/index.html>
- Matrix-free: <https://docs.rs/faer/0.24.4/faer/matrix_free/index.html>
- Scalar traits:
  <https://docs.rs/faer-traits/0.24.0/faer_traits/trait.ComplexField.html>,
  <https://docs.rs/faer-traits/0.24.0/faer_traits/trait.RealField.html>, source
  `faer-traits-{0.21.5,0.22.1,0.23.2,0.24.0}/src/lib.rs`
- Changelog:
  <https://codeberg.org/sarah-quinones/faer/src/branch/main/CHANGELOG.md>
- Repository (moved from GitHub to Codeberg) and paper draft:
  <https://codeberg.org/sarah-quinones/faer>, `paper.md`
- Site and book: <https://faer.veganb.tw/>, <https://faer.veganb.tw/docs/> (user
  guide; contains no algorithm, accuracy or stability-policy statements)
- mxpfit C++ sources: `include/mxpfit/*.hpp` at commit `58f2864`
