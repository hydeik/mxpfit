# PROTOTYPE: fast Hankel matrix-vector product on rustfft and realfft

Throwaway prototype for issue #12. Never merged.

Question: how is the matrix-free Hankel operator expressed in Rust, with real
scalars dispatched to R2C / C2R and complex scalars to C2C from one generic
type, and how does it plug into the Lanczos bidiagonalization without Eigen's
`operator*` overloading?

## Run

```sh
cargo run --release                 # accuracy against the oracle fixtures
# timing against the C++ version (oracle flags):
c++ -std=c++14 -O3 -DNDEBUG -I ../../cpp/include \
    -I "$(brew --prefix eigen@3)/include/eigen3" -I "$(brew --prefix)/include" \
    bench.cpp -L "$(brew --prefix)/lib" -lfftw3 -lfftw3f -o target/bench_cxx
target/bench_cxx > target/bench_cxx.txt
cargo run --release --bin bench       # all length rules, next to the C++ times
cargo run --release --bin bench scan  # time by FFT length alone
cargo run --release --bin bench seam  # crate-local trait against faer's BiLinOp
```

## Shape

- `src/fft.rs`: `FftScalar` (associated type `Fft`) implemented for the four
  scalars; `RealFftPair` wraps realfft, `ComplexFftPair` wraps rustfft.
- `src/hankel.rs`: `HankelMatrix<T>`, the arithmetic of `hankel_matrix.hpp`
  step for step, and `LengthRule` (candidate rules for the FFT length).
- `src/linop.rs`: first take on the seam, `LinearOperator<T>` (`apply`,
  `apply_adjoint`, `&mut self`, slices), implemented for `HankelMatrix<T>` and
  for a dense `faer::Mat<T>`.
- `src/faer_op.rs`: second take, `HankelOperator<T>` implementing faer's
  `LinOp` / `BiLinOp`, and an adapter that runs the Lanczos port on any
  `BiLinOp`.
- `src/lanczos.rs`: port of `partial_lanczos_bidiagonalization.hpp` over
  `LinearOperator`; the starting vector is an input. Reorthogonalization by
  plain loops or by faer's `matmul` (switch).
- `src/scalar.rs` is taken from `../scalar-abstraction` by `#[path]`.

## Findings (arm64 macOS, Apple clang 21, rustc 1.100.1, FFTW 3.3.11)

Deviations in units of the machine epsilon of the real type.

- Hankel products, kernel fixtures, all four scalars and all four products:
  at most 6.3 from the oracle; the oracle and the port are both within 5.3 of
  an accurate reference (dot products in doubled precision).
- Over FFT lengths up to 32768, random coefficients: normwise error at most
  9.6 with the oracle's length (worst on `2 * prime`), at most 2.8 on a power
  of two. With decaying coefficients at most 24 and 17. The error of one
  entry relative to `(|H||x|)_i` reaches `1e6` for decaying coefficients under
  every rule: the FFT product has an absolute error of the size
  `eps * |h| * |x|`, in the oracle as well.
- Lanczos, kernel fixtures: the rank agrees in every case, dense and FFT
  operator. Coefficients and columns agree to at most 51 when the deviation of
  step `k` is weighted by `alpha(k) / alpha(0)`. Unweighted, the trailing
  steps of the `sinc_n256` cases deviate by up to `1e14`: there
  `alpha(k) / alpha(0)` is down to `4e-14` and the trailing vectors are
  determined to no better than that.
- Lanczos rank of the end-to-end fits (`fast_esprit_sinc_n256 ... n4096`,
  `fast_esprit_gaussian`, `f32` and `f64`): equal to the oracle's under every
  length rule.
- `FftError::InputValues` (C2R): never returned for finite input; returned
  when a coefficient is `inf` or `NaN`, and then every entry of the product is
  non-finite anyway.
- Time of `H x` followed by `H^H y`, ratio to the C++ time:

  | FFT length | f32 | c32 | f64 | c64 |
  | --- | --- | --- | --- | --- |
  | power of two, 256 ... 65536, same length as C++ | 0.60-0.86 | 0.57-0.63 | 0.95-1.10 | 0.92-1.08 |
  | 5-smooth, same length as C++ (1000, 3000, 10000) | 1.76-2.04 | 1.16-1.71 | 2.12-2.39 | 1.66-2.11 |
  | large prime factor, same length as C++ (4098 ... 65538) | 0.62-0.96 | 0.66-1.09 | 0.94-1.15 | 0.98-1.24 |
  | rule `2^a` or `3 * 2^a`, against C++ at its own length | 0.16-0.86 | 0.15-0.67 | 0.28-1.11 | 0.26-1.18 |

  rustfft is at its best on `2^a` and `3 * 2^a` (time per pair, `f64`:
  3000 -> 36.9 us, 3072 -> 17.0 us, 4096 -> 23.7 us; 10000 -> 164 us,
  10240 -> 95 us, 12288 -> 83 us, 16384 -> 123 us).
- 50 Lanczos steps on the Hankel operator, `N = 4096`, ratio to C++: with the
  reorthogonalization in plain loops 1.97 / 1.07 / 1.61 / 1.16
  (`f32 / c32 / f64 / c64`), with faer's `matmul` 0.85 / 0.65 / 0.94 / 0.92.
- Second take, chosen by the maintainer: the operator behind faer's own
  `LinOp` / `BiLinOp` (`faer::matrix_free`), in `src/faer_op.rs`. These take
  `&self`, a block right-hand side, `Par` and a `MemStack` for scratch, and
  require `Sync + Debug`. `HankelOperator<T>` holds only the FFT pair and the
  spectrum of the coefficients; the three work buffers of a product come from
  the `MemStack` (`apply_scratch`). Its four products are bit-identical to
  those of the first take. Cost against the first take: 1-10 % per pair of
  products (`f64`, power of two: 0.96-1.20 of the C++ time instead of
  0.95-1.10), 1-5 % over 50 Lanczos steps (0.87 / 0.66 / 0.97 / 0.93 of the
  C++ time at `N = 4096`). A dense `faer::Mat<T>` is a `BiLinOp` already, so
  the Lanczos kernel needs no dense implementation of its own. The operator
  is `Sync`: products can run concurrently, each with its own stack.
  `cargo run --release --bin bench seam` prints the comparison.
- `Complex<f32>` / `Complex<f64>` of faer are `num_complex::Complex`; buffers
  go to rustfft without conversion.
