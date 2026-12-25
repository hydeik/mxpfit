# Oracle fixtures

Each file holds the inputs of one case together with the outputs the oracle (the C++ implementation of mxpfit) produced for them. The Rust port is compared against these files; see `docs/adr/0001-oracle-comparison-in-two-layers.md` for what agreement means and `GLOSSARY.md` for the terms.

The files are **frozen**. They are produced by `oracle/generate_fixtures.cpp` and must not be edited by hand. Regenerating them is a deliberate act (see below).

## Layout

```
tests/fixtures/
├── MANIFEST       the names of all fixtures, one per line
├── kernel/        kernel-level cases: one numerical kernel on stored inputs
├── end_to_end/    end-to-end cases: a complete fit or truncation
└── division/      reference quotients of the complex division (see below)
```

`MANIFEST` is written by the generator, sorted, with the names relative to this directory. A test of the crate checks that every file it lists exists and parses, and that the directory holds no other fixture.

A file is named `<case>_<scalar>.json`, where `<scalar>` is one of `f32`, `c32`, `f64`, `c64` (`c` = complex).

## How the tests find the fixtures

The loader is `src/fixtures.rs`; it locates this directory from `CARGO_MANIFEST_DIR`.

- This directory is not part of the package published on crates.io. When it is absent altogether, the oracle tests print a notice and skip.
- With `MXPFIT_REQUIRE_FIXTURES=1` in the environment its absence is an error instead. CI sets the variable, so nothing is skipped silently in the repository.
- When the directory exists, a fixture that is missing fails the test that asks for it, whatever the environment.

## Format

```json
{
  "schema_version": 1,
  "layer": "kernel",
  "case": "quasi_cauchy_rrd_random",
  "scalar": "f64",
  "metadata": { "generator": "...", "commit": "...", "compiler": "...", "system": "...", "build": "...", "eigen": "...", "fftw": "..." },
  "input": { },
  "output": { },
  "diagnostics": { }
}
```

- `input` holds **every** input of the case, including samples of analytic functions and random data. Nothing is to be regenerated on the Rust side.
- `output` holds what the Rust port is compared against.
- `diagnostics` holds residuals and similar figures the generator computed about the oracle's own result. They document the quality of the oracle and are not comparison targets.
- A real number is written in round-trip decimal: 17 significant digits in double precision, 9 in single precision.
- A complex number is the array `[re, im]`.
- A vector is an array of numbers.
- A matrix is an object `{"rows": m, "cols": n, "data": [...]}` with the entries in **column-major** order.
- Outputs keep the order the oracle emitted; nothing is sorted or normalized.

## Kernel-level cases

All of them exist for the four scalar types, except the variants of the weights solve listed under "Weights solve" below, which exist for the complex types only.

| Case | Input | Output |
| --- | --- | --- |
| `quasi_cauchy_rrd_<variant>` | `a`, `x`, `threshold`: the matrix `C(i,j) = a(i) conj(a(j)) / (x(i) + conj(x(j)))` | `rank`, `X` (the factor `P L`), `D`, with `C = X D² Xᴴ` |
| `coneigensolver_<variant>` | `X`, `D` (the output of the RRD case of the same variant) | `coneigenvalues`, `coneigenvectors` |
| `jacobi_svd_<variant>` | `A`, `tolerance` | `singular_values`, `U`, `V`, with `A = U S Vᴴ` |
| `lanczos_<variant>` | dense `A`, `nsteps`, `tolerance`, `start_vector` | `rank`, `error`, `alpha`, `beta`, `P`, `Q` (the first `rank` columns) |
| `hankel_matvec_<variant>` | `rows`, `cols`, `coeffs`, `x` (length `cols`), `y` (length `rows`) | `apply` = `H x`, `apply_transpose` = `Hᵀ y`, `apply_conjugate` = `conj(H) x`, `apply_adjoint` = `Hᴴ y` |
| `vandermonde_least_squares_<variant>` | `roots`, `rhs`, `eps`, `max_iterations` | `weights` |

Variants:

- `random`: random inputs with the distribution of the C++ tests (`n = 100`), drawn from a seeded `std::mt19937`.
- `example3`: taken from the pipeline of Example 3 of the paper: the quasi-Cauchy parameters of the random exponential sum of 500 terms that the end-to-end case `balanced_truncation` truncates. For `jacobi_svd` the input is the matrix `Rᴴ` the con-eigensolver hands to the Jacobi SVD.
- `sinc_n256`: taken from the pipeline of Example 1 of the paper at `N = 256`. For a complex scalar type the samples are those of `sinc(x) exp(ix)`.
- `random_60x41`, `random_60x40` (Hankel only): random coefficients, with and without one element of zero padding in the FFT.

Notes:

- **Lanczos starting vector.** The oracle draws it at random. `start_vector` is the vector it actually used, already normalized; the kernel under test must take it as an input. The same holds for `lanczos_start_vector` in the end-to-end cases.
- **Lanczos output.** The oracle computes one more column than it reports when it stops on the tolerance. Only the first `rank` columns and coefficients are stored.
- **Single precision threshold of the RRD.** `quasi_cauchy_rrd_random` uses `threshold = ε · δ²` with `δ = 1e-10` in double precision, as the C++ tests do, and `δ = 1e-4` in single precision. With `δ = 1e-10` the con-eigenvalues reach `1e-27`, their squares underflow inside the one-sided Jacobi SVD, and the oracle returns con-eigenvalues equal to zero.
- **Vandermonde least squares.** In the variants `random` and `sinc_n256` the conjugate gradient iteration converges at once (see `diagnostics.cgls_iterations`), so neither the iteration proper nor the fallback to the dense SVD solve is exercised. The variants of the next section do that.

### Weights solve

`vandermonde_least_squares_<variant>` for the variants below, in `c32` and `c64` only: the solve always runs in the complex type. Every system has 200 rows. The right-hand side holds the samples of an exponential sum with these roots and random weights, with noise of magnitude `1e-3` unless stated otherwise. `eps` is `1e-12` in double precision and `1e-4` in single precision, `max_iterations` is 100, unless stated otherwise.

| Variant | Roots |
| --- | --- |
| `decaying` | 10 real roots `exp(-0.1 · 2^j / 16)`, no noise |
| `decaying_tight` | the same system with `eps = 4 ε` |
| `disk` | 20 random roots with radius in `[0.2, 0.95)` |
| `disk_tight` | the same system with `eps = 4 ε` |
| `disk_tight_maxit1` | the same system with `eps = 4 ε` and `max_iterations = 1` |
| `duplicate` | the roots of `disk` with the second equal to the first |
| `near_duplicate` | the same with the second equal to the first times `1 + 100 ε` |
| `close_pair` | the same with the second equal to the first times `1 + sqrt(ε)` |
| `clustered` | 12 real roots `exp(-j · 1e-3)`, `j = 1 … 12`, no noise |
| `clustered_noisy` | the same roots, with noise |
| `outside` | 6 random roots of modulus `1.01` |
| `unit_circle` | 8 random roots of modulus 1 |
| `unit_circle_exact` | `1`, `-1`, `i`, `-i`, `0.6 + 0.8i`, `-0.8 + 0.6i` |
| `near_unit_circle_<delta>`, `delta = 1e-9, 1e-7, 1e-5, 1e-3, 1e-2` | 8 random roots of modulus `1 - delta` |

These files record the conjugate gradient iteration and the dense SVD solve apart, both run on every system:

- `output.weights`: the result of the library function, that of the path taken;
- `output.cgls_converged`, `output.cgls_iterations`: the path taken. When `cgls_converged` is false the library function falls back to the dense solve, and `weights` equals `dense_weights`; otherwise it equals `cgls_weights`;
- `output.cgls_weights`: the result of the iteration, `null` when it is not finite;
- `output.dense_rank`, `output.dense_weights`: the rank at which Eigen's Jacobi SVD truncates, and its solution;
- `diagnostics`: `cgls_error` (the error estimate of the iteration, `null` when not finite), the relative residuals of the three solutions, `dense_singular_values` (in the working precision), `condition_number` (computed in double precision for both precisions, `null` when infinite) and `roots_near_unit_circle` (the number of roots with `|1 - |z|²| < cbrt(ε)`, see "Diagonal of the Gramian factorization" below).

A `null` stands for a value the oracle left non-finite; it appears in these files only.

The Rust port takes a different dense solve than the oracle (ADR 0004), so `dense_weights` is compared by `dense_rank` and the fitted values, not entry by entry.

## End-to-end cases

The paths under `cpp/` are those of the tag `cpp-final`, the last commit that holds the C++ library.

| Case | Scalars | Source |
| --- | --- | --- |
| `fast_esprit_sinc_n<N>`, `N = 256 … 4096` | `f32`, `f64` | Example 1 of the paper, `cpp/examples/fast_esprit.cpp` |
| `esprit_noisy_n<N>_trial<k>`, `N = 256 … 4096`, `k = 1, 2` | `f32`, `f64` | Example 2 of the paper, `cpp/examples/esprit_compare.cpp`; `output` holds both `esprit` and `fast_esprit` |
| `balanced_truncation` | all four | Example 3 of the paper, `cpp/examples/balanced_truncation.cpp` |
| `fast_esprit_gaussian` | `f32`, `f64` | `cpp/examples/esprit_gaussian.cpp` |
| `esprit_complex_n256`, `fast_esprit_complex_n256` | `c32`, `c64` | complex-valued samples, noise-free (see below) |
| `esprit_complex_noisy_n1024`, `fast_esprit_complex_noisy_n1024` | `c32`, `c64` | the same samples with complex noise (see below) |

The fits take `N`, `L`, `M`, `x0`, `delta`, `eps`, `samples` and `lanczos_start_vector` as input and give `n_terms`, `exponents`, `weights`. The truncation takes `threshold` and the original sum (`n_terms`, `exponents`, `weights`) and gives the truncated sum.

Accuracy parameters:

| Case | Double precision | Single precision |
| --- | --- | --- |
| `fast_esprit_sinc` (`eps`) | `1e-12` | `1e-4` |
| `esprit_noisy` (`eps`) | `1e-5` | `1e-5` |
| `balanced_truncation` (`threshold`) | `1e-12` | `1e-4` |
| `fast_esprit_gaussian` (`eps`) | `1e-14` | `1e-5` |
| `esprit_complex`, `fast_esprit_complex`, `esprit_complex_noisy`, `fast_esprit_complex_noisy` (`eps`) | `1e-10` | `1e-4` |

The double precision values are those of the example programs. The single precision values were chosen for these fixtures.

### Complex-valued samples

The samples are those of the sum of three exponentials `sum_j w_j exp(-a_j x)` at `x = 0, 1, …, N - 1`, with

| `a_j` | `w_j` |
| --- | --- |
| `0.01 + 0.3i` | `1 + 0.5i` |
| `0.05 - 1.1i` | `-0.7 + 0.2i` |
| `0.002 + 2i` | `0.3 - 0.4i` |

The exponents are free of conjugate pairs, so a fit that returned their complex conjugates would miss the samples by the size of the samples. `M = 8` in every case. The exact sum is stored under `diagnostics.exact`.

- `esprit_complex_n256`, `fast_esprit_complex_n256`: noise-free, `N = 256`. ESPRIT finds the three terms. Fast ESPRIT returns four: the Lanczos bidiagonalization stops at rank 4, and the fourth term is rounding noise (a weight of `1e-14` in double precision, `1e-4` in single precision).
- `esprit_complex_noisy_n1024`, `fast_esprit_complex_noisy_n1024`: `N = 1024`, with noise drawn uniformly from `[-1e-3, 1e-3] + i[-1e-3, 1e-3]` added to every sample; both files hold the same samples. Each method returns `M = 8` terms, the three of the signal and five that fit the noise. The five differ between the two methods. In fast ESPRIT the Lanczos rank is `M + 5 = 13`, so the Lanczos subspace is truncated (see below).

These fixtures come from the oracle **after** the correction of the conjugated exponents: `ESPRIT` and `FastESPRIT` conjugate the eigenvalues of the spectral matrix for complex scalars, because the columns of the right-hand basis span `conj(z)^k`. Before the correction the oracle returned the complex conjugates of the exponents for complex samples. Real samples are not affected. `metadata.commit` tells which state of the oracle a file comes from.

### Truncation of the Lanczos subspace

Fast ESPRIT runs the Lanczos bidiagonalization for up to `M + 5` steps. When the Lanczos rank `k` exceeds `M`, the oracle computes the SVD of the `k × k` bidiagonal matrix, keeps its `M` dominant right singular vectors `V_M`, and forms the spectral matrix from `Q V_M`, so that exactly `M` Prony roots are computed. When `k <= M` nothing changes. Before this correction the oracle computed all `k` eigenvalues and kept the first `M` in the order the eigenvalue solver returned them.

The fixtures with `k > M` are the `fast_esprit` results of the 20 files `esprit_noisy_*` (`k = 10`, `M = 5`) and the two files `fast_esprit_complex_noisy_n1024_*` (`k = 13`, `M = 8`). They come from the oracle **after** the correction; the `esprit_noisy_*` files were regenerated for it, with inputs, starting vectors and `esprit` results unchanged. All other fixtures have `k <= M` and were left as they were.

### Diagonal of the Gramian factorization

The conjugate gradient iteration for the weights is preconditioned with the `L D Lᴴ` factorization of the Gramian of the Vandermonde matrix. For a root with `|1 - |z_k|²| < cbrt(ε)` (`6.1e-6` in double precision, `4.9e-3` in single precision) the oracle computes the diagonal entry as `σ_k² = h_kk - Σ_{j<k} |L(k,j)|² σ_j²`, with `h_kk` the diagonal entry of the Gramian, and by the quotient formula otherwise. Before this correction the sum used an entry that was not yet set, and it was taken only when the denominator of the quotient was exactly zero; see ADR 0004.

The correction changes a fit only when one of its Prony roots, the first excepted, lies within the threshold. The fixtures concerned were regenerated, with inputs, starting vectors and `esprit` results unchanged:

- the `fast_esprit` results of `esprit_noisy_*`, all ten files in `f32` and nine in `f64` (all but `esprit_noisy_n256_trial2_f64`);
- `fast_esprit_sinc_n<N>_f32` for `N = 512, 1024, 2048, 4096`;
- `fast_esprit_complex_n256_c32` and `fast_esprit_complex_noisy_n1024_c32`.

The weights solve variants above come from the oracle after the correction. The kernel fixtures `vandermonde_least_squares_random_*` and `vandermonde_least_squares_sinc_n256_*` have no root within the threshold; their weights are unchanged to the last bit and the files were left as they were, as were all other fixtures.

## Complex division

`division/quotients_f32.txt` and `division/quotients_f64.txt` hold quotients of complex numbers computed by compiler-rt (`__divsc3` and `__divdc3`), the functions the oracle divides `std::complex` numbers with. The crate divides complex numbers by a port of them, which a unit test compares with these files bit for bit. They are not fixtures in the format above and are not listed in `MANIFEST`.

A line reads `<class> <a> <b> <c> <d> <re> <im>` for the quotient `(a + ib) / (c + id) = re + i im`, every number as the hexadecimal bit pattern of its IEEE 754 representation. The classes:

| Class | Operands | Lines |
| --- | --- | --- |
| `ordinary` | components of magnitude `1e-3` to `1e4` | 2000 |
| `underflow` | the squared modulus of the divisor underflows | 2000 |
| `overflow` | the squared modulus of the divisor overflows | 2000 |
| `bits` | components with uniformly distributed bit patterns, so subnormal numbers, infinities and NaNs occur | 2000 |
| `special` | every combination of `0`, `-0`, `1`, `-2.5`, `inf`, `-inf`, `NaN`, the smallest subnormal number and the largest finite number in the four components | 6561 |

The files are written by `oracle/division_quotients.c`, a program of its own that needs neither Eigen nor FFTW; its header gives the commands. They were generated with Apple clang 21 on arm64, where compiler-rt contracts the sums of products of the division into fused multiply-adds. The operands come from a fixed generator, so a second run on that platform writes identical files.

## Regenerating

The C++ library was deleted from the tree once the port had replaced it, so the generator builds from the tag `cpp-final`, the last commit that holds it under `cpp/`. The sources of the generator are kept under `oracle/`; they are the same at the tag unless they were changed since, in which case copy `oracle/` into the checkout of the tag first.

```sh
brew install eigen@3 fftw
git worktree add ../mxpfit-cpp-final cpp-final
cd ../mxpfit-cpp-final
cmake -S cpp -B build -DBUILD_ORACLE=ON -DCMAKE_BUILD_TYPE=Release \
      -DEigen3_DIR="$(brew --prefix eigen@3)/share/eigen3/cmake"
cmake --build build --target oracle_fixtures
```

The target writes **every** fixture and `MANIFEST` anew and records the current commit in `metadata.commit`, so commit the generator first. To add cases without touching the frozen files, run the generator on another directory (`oracle_generate_fixtures <directory> <commit>`) and copy the new files and `MANIFEST` only. Two runs do not give identical files: the FFTW plans are created with `FFTW_MEASURE`, so everything that goes through the Hankel matrix-vector product is reproduced to rounding level only.

The C++ sources at `cpp-final` keep two defects that the crate does not copy (items 5 and 6 of the list under "Differences from the C++ version" in `src/lib.rs`):

- `ESPRIT` and `FastESPRIT` scale the weights by `exp(-x0 * a)` instead of `exp(+x0 * a)`, which is right for `x0 = 0` only;
- `ExponentialSum::uniqueExponents` adds the weight of the term it keeps to the term it drops, so the weights of merged terms are lost.

No fixture exercises either: every fit has `x0 = 0`, and the generator never calls `uniqueExponents`. A new case with `x0 != 0`, or one that calls `uniqueExponents`, would take wrong reference values from the C++ code.
