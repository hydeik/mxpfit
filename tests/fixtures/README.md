# Oracle fixtures

Each file holds the inputs of one case together with the outputs the oracle (the C++ implementation of mxpfit) produced for them. The Rust port is compared against these files; see `docs/adr/0001-oracle-comparison-in-two-layers.md` for what agreement means and `GLOSSARY.md` for the terms.

The files are **frozen**. They are produced by `oracle/generate_fixtures.cpp` and must not be edited by hand. Regenerating them is a deliberate act (see below).

## Layout

```
tests/fixtures/
├── kernel/        kernel-level cases: one numerical kernel on stored inputs
└── end_to_end/    end-to-end cases: a complete fit or truncation
```

A file is named `<case>_<scalar>.json`, where `<scalar>` is one of `f32`, `c32`, `f64`, `c64` (`c` = complex).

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

All of them exist for the four scalar types.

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
- **Vandermonde least squares.** The conjugate gradient iteration converges at once in every case (see `cgls_iterations`), so the fallback to the dense SVD solve is not exercised.

## End-to-end cases

| Case | Scalars | Source |
| --- | --- | --- |
| `fast_esprit_sinc_n<N>`, `N = 256 … 4096` | `f32`, `f64` | Example 1 of the paper, `examples/fast_esprit.cpp` |
| `esprit_noisy_n<N>_trial<k>`, `N = 256 … 4096`, `k = 1, 2` | `f32`, `f64` | Example 2 of the paper, `examples/esprit_compare.cpp`; `output` holds both `esprit` and `fast_esprit` |
| `balanced_truncation` | all four | Example 3 of the paper, `examples/balanced_truncation.cpp` |
| `fast_esprit_gaussian` | `f32`, `f64` | `examples/esprit_gaussian.cpp` |

The fits take `N`, `L`, `M`, `x0`, `delta`, `eps`, `samples` and `lanczos_start_vector` as input and give `n_terms`, `exponents`, `weights`. The truncation takes `threshold` and the original sum (`n_terms`, `exponents`, `weights`) and gives the truncated sum.

Accuracy parameters:

| Case | Double precision | Single precision |
| --- | --- | --- |
| `fast_esprit_sinc` (`eps`) | `1e-12` | `1e-4` |
| `esprit_noisy` (`eps`) | `1e-5` | `1e-5` |
| `balanced_truncation` (`threshold`) | `1e-12` | `1e-4` |
| `fast_esprit_gaussian` (`eps`) | `1e-14` | `1e-5` |

The double precision values are those of the example programs. The single precision values were chosen for these fixtures.

There is no end-to-end fit of complex samples: for complex input the oracle returns the complex conjugates of the exponents, so it cannot serve as a reference there.

## Regenerating

```sh
brew install eigen@3 fftw
cmake -S . -B build -DBUILD_ORACLE=ON -DCMAKE_BUILD_TYPE=Release \
      -DEigen3_DIR="$(brew --prefix eigen@3)/share/eigen3/cmake"
cmake --build build --target oracle_fixtures
```

The target records the current commit in `metadata.commit`, so commit the generator first. Two runs do not give identical files: the FFTW plans are created with `FFTW_MEASURE`, so everything that goes through the Hankel matrix-vector product is reproduced to rounding level only.
