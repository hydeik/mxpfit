# mxpfit

Approximation of functions by sums of exponentials, in Rust.

An exponential sum is a function

$$f(x) = \sum_{j=1}^{M} w_j \, e^{-a_j x}, \qquad x \ge 0,$$

with exponents $a_j$ and weights $w_j$, real or complex. The crate provides

- **fitting**: the exponents and weights of a sum that reproduces samples of a function on a uniform grid to a given accuracy, by the fast ESPRIT method of Potts and Tasche (`FastEsprit`, `fast_esprit`; the plain ESPRIT method is `Esprit`);
- **truncation**: a sum with fewer terms that stays close to a given one, by balanced truncation with the con-eigenvalue algorithm of Haut and Beylkin (`BalancedTruncation`, `balanced_truncation`).

The algorithms are those of H. Ikeno, "mxpfit: A library for finding optimal multi-exponential approximations", [Comput. Phys. Commun. **230** (2018) 135-144](https://doi.org/10.1016/j.cpc.2018.04.015). The crate is the rewrite of the C++ library of that paper.

## Usage

```toml
[dependencies]
mxpfit = "0.1"
```

The minimum supported Rust version is 1.85. Everything is generic over the four scalars `f32`, `f64`, `Complex<f32>` and `Complex<f64>` (`Complex` is that of `num-complex`, re-exported by the crate).

### Fitting samples

Given samples $f_k = f(x_0 + k \, \delta)$, $k = 0, \dots, N - 1$, a fit returns a sum with complex exponents and weights that reproduces them to the accuracy `eps`, relative to the size of the samples.

```rust
use mxpfit::{FastEsprit, Grid};

fn main() -> Result<(), mxpfit::Error> {
    // 1024 samples of sin(x) / x on [0, 64).
    let grid = Grid { x0: 0.0, delta: 1.0 / 16.0 };
    let f = |x: f64| if x == 0.0 { 1.0 } else { x.sin() / x };
    let samples: Vec<f64> = (0..1024).map(|k| f(grid.delta * k as f64)).collect();

    // A solver for 1024 samples, with a Hankel matrix of 512 rows (the window
    // length) and at most 100 terms. It can fit any number of sample sets.
    let mut solver = FastEsprit::new(1024, 512, 100)?;
    let sum = solver.fit(&samples, grid, 1e-12)?;

    println!("{} terms, {:?}", sum.as_ref().len(), solver.last_fit());
    for (exponent, weight) in sum.as_ref().terms() {
        println!("{exponent:.6e}  {weight:.6e}");
    }

    // The sum of a fit of real samples is real up to rounding.
    let error = (sum.as_ref().eval(10.03125).re - f(10.03125)).abs();
    assert!(error < 1e-10);
    Ok(())
}
```

For a single fit with the default window length there is the function `fast_esprit(&samples, grid, eps)`.

`Espira` fits samples with the methods ESPIRA-I and ESPIRA-II ([arXiv:2106.15140](https://arxiv.org/abs/2106.15140)); `FastEsprit` stays the recommended solver. `EspiraVariant::FastI` and `FastII` are the variants to use when ESPIRA is wanted; `I` and `II`, which solve the same problems with a new singular value decomposition in every step, are there as a reference. The `eps` of `Espira` does not bound the residual, and its documentation has measurements of the four variants next to `FastEsprit`.

### Truncating a sum

A sum whose exponents have positive real parts, for example one obtained from a quadrature of an integral representation, is reduced to the number of terms its accuracy needs. The accuracy `eps` is relative to the largest Hankel singular value of the sum.

```rust
use mxpfit::{balanced_truncation, ExponentialSum};

fn main() -> Result<(), mxpfit::Error> {
    // 1 / (1 + x) as the integral of exp(-t) exp(-x t) over t > 0, by the
    // trapezoidal rule in the variable log(t): a sum of 400 terms, whose
    // exponents are the points t of the rule.
    let h = 0.05;
    let exponents: Vec<f64> = (0..400).map(|i| (h * (i as f64 - 320.0)).exp()).collect();
    let weights: Vec<f64> = exponents.iter().map(|t| h * t * (-t).exp()).collect();
    let sum = ExponentialSum::new(exponents, weights)?;

    let truncated = balanced_truncation(sum.as_ref(), 1e-8)?;

    assert!(truncated.as_ref().len() <= 50);
    for x in [0.0, 0.5, 3.0, 100.0] {
        let difference = truncated.as_ref().eval(x) - sum.as_ref().eval(x);
        assert!(difference.abs() < 1e-7);
    }
    Ok(())
}
```

`BalancedTruncation` is the reusable form. With a real scalar the weights must not be negative; a real sum with a negative weight, and the result of a fit, is truncated with the complex scalar.

### Errors and threads

Invalid input is reported as an `mxpfit::Error`, never by a panic, and a sum that is returned has finite exponents and weights.

The crate is single-threaded. `FastEsprit`, `Esprit`, `Espira`, `BalancedTruncation` and `ExponentialSum` are `Send`; a solver holds the work space of its fits, so hold one solver per thread.

## Examples

The first three are the examples of the C++ library, ported:

```text
cargo run --release --example fast_esprit          # sinc(x), N = 2^8 ... 2^14 samples
cargo run --release --example esprit_gaussian      # x^2 exp(-x^2 / 2)
cargo run --release --example balanced_truncation  # random sums of 500 terms
cargo run --release --example espira               # Espira next to FastEsprit, with and without noise
```

## Documentation

The API documentation has the mathematics of the fits and of the truncation, the measurements of `Espira`, the list of differences from the C++ version and the documented limits. It is rendered with KaTeX:

```text
cargo doc --no-deps --open
```

## Differences from the C++ version

The crate keeps the algorithms of the C++ library and, where the accuracy depends on it, its order of operations. The complete list of differences is the section "Differences from the C++ version" of the crate documentation ([`src/lib.rs`](src/lib.rs)); the decisions are recorded in [`docs/adr/`](docs/adr/). In short:

- **Corrections** of defects of the C++ version:
  - a fit of complex samples returned the complex conjugates of the exponents;
  - when the Lanczos rank exceeded the maximum number of terms, the Prony roots that were kept depended on the order of the eigenvalue solver; the Lanczos subspace is now truncated to its dominant directions ([ADR 0003](docs/adr/0003-truncate-the-lanczos-subspace-to-the-maximum-number-of-terms.md));
  - the preconditioner of the weights solve was wrong for Prony roots on or next to the unit circle ([ADR 0004](docs/adr/0004-weights-solve-corrected-gramian-diagonal-and-dense-solve-by-pivoted-qr.md));
  - the fits did not compile in single precision;
  - the weights were scaled with the wrong sign of the exponent for a grid that does not start at $x_0 = 0$;
  - merging terms of equal exponents (`uniqueExponents`) lost the weights of the merged terms.
- **Departures**, where the crate deliberately takes another path:
  - the dense solve for the weights, which is the fallback of the fast method and the only path of `Esprit`, is a column-pivoted QR factorization followed by a truncated singular value decomposition ([ADR 0004](docs/adr/0004-weights-solve-corrected-gramian-diagonal-and-dense-solve-by-pivoted-qr.md));
  - the Gramian of single precision fits, whose factorization preconditions the iteration for the weights, is factorized in double precision, and the iteration is given up after 5 iterations, for all four scalars ([ADR 0008](docs/adr/0008-factorize-the-gramian-of-single-precision-fits-in-double-precision.md));
  - the long sums of a fit, which are the norms of the Lanczos vectors and the inner products of the spectral matrix, are taken pairwise, so that their rounding errors do not grow in proportion to the number of samples;
  - `FastEsprit` and `Esprit` select the Prony roots by their growth over the samples, not by their modulus, and drop one only when its growth exceeds the range of the scalar; the dense solve for the weights scales the columns of its matrix, so that a term that grows does not hide the others ([ADR 0009](docs/adr/0009-select-prony-roots-by-their-growth-and-scale-the-dense-solve.md));
  - `FastEsprit` and `Esprit` replace a Prony root that is zero, whose exponent would be infinite, by the machine epsilon of the scalar, so that they fit samples such as `[1, 0, 0]`;
  - the starting vector of the Lanczos bidiagonalization is drawn from a fixed seed, so that a fit is reproducible, and can be replaced;
  - a fit by `FastEsprit` of samples that are all zero, or with an accuracy `eps >= 1`, is the empty sum;
  - a Lanczos bidiagonalization that a dimension of the Hankel matrix stops before it reached the accuracy is restarted from a starting vector in the row space of the matrix, so that `FastEsprit` fits `M` terms with `window_len = M`, as `Esprit` does ([ADR 0005](docs/adr/0005-restart-the-lanczos-bidiagonalization-in-the-row-space.md));
  - a new Lanczos vector that its orthogonalization left below $1/\sqrt{2}$ of its norm is orthogonalized a second time, and the bidiagonalization ends where the second pass leaves nothing but rounding errors, so that `FastEsprit` fits constant samples whose number is the FFT length ([ADR 0006](docs/adr/0006-reorthogonalize-a-second-time-and-stop-on-a-breakdown.md));
  - `FastEsprit` puts the negative real Prony roots of real samples back and splits each into two terms, as `Esprit` does, when the fit without them misses the samples, so that it fits samples `(-1)^k` ([ADR 0007](docs/adr/0007-put-negative-real-roots-back-after-a-miss.md));
  - `FastEsprit` scales the samples by a power of two before the fit and the weights back after it, so that a fit does not depend on the size of the samples, whose squares may underflow or overflow;
  - the input is validated and failures are returned as `Error`;
  - the libraries are [faer](https://crates.io/crates/faer) and [rustfft](https://crates.io/crates/rustfft) / [realfft](https://crates.io/crates/realfft) in place of Eigen and FFTW, so results agree with those of the C++ version to about the accuracy asked for, not digit by digit ([ADR 0001](docs/adr/0001-oracle-comparison-in-two-layers.md)).
- **Interface**: solvers return `Result`, vectors cross the interface as slices and `Vec`s and no type of faer is public ([ADR 0002](docs/adr/0002-faer-is-not-part-of-the-public-api.md)); the numerical kernels are private; the application modules of the C++ tree are not ported.

## Development

```text
cargo test                  # unit tests, oracle comparisons, doctests (this file included)
cargo bench --bench fit     # Examples 1 and 3 of the paper, and Espira next to FastEsprit
tools/compare/compare.sh    # the fits and truncations of the working tree and of `master`, bit for bit
```

`scripts/check.sh` runs the checks of CI, except for that of the package: the format, clippy, the tests, the documentation, the benchmarks (compiled only) and the minimum supported Rust version, which is skipped if its toolchain is not installed. To run it before every push, enable the hook once per clone:

```text
git config core.hooksPath .githooks
```

The hook checks the working tree, not the commits that are pushed. `git push --no-verify` skips it.

The head of [`benches/fit.rs`](benches/fit.rs) tells how to run a part of the benchmarks, and the one case that does not run by default. The group `espira` has the four variants of `Espira`, next to `FastEsprit`.

A refactoring must not change a result: `tools/compare/compare.sh [commit]` runs the three solvers and `BalancedTruncation` of the working tree and of a commit (`master` by default) on the same inputs, and fails if a sum, a `last_fit`, a `last_truncation` or an error differs in a single bit. The variants `FastI` and `FastII` of `Espira` are left out, with a message, for a commit that does not have them. The head of [`tools/compare/main.rs`](tools/compare/main.rs) tells what the inputs are.

The crate is tested against the results of the C++ implementation, stored as fixtures under `tests/fixtures/` (see [`tests/fixtures/README.md`](tests/fixtures/README.md)). The fixtures are not part of the package on crates.io; the tests that need them are skipped there.

## The C++ library

The C++ library of the paper, which the crate replaces, is no longer part of the tree. Its last state is the tag [`cpp-final`](https://github.com/hydeik/mxpfit/tree/cpp-final), with the sources under `cpp/`: a header-only library that needs a C++14 compiler, [Eigen](https://eigen.tuxfamily.org/) 3.3 or 3.4, [FFTW3](https://www.fftw.org/), Boost and [CMake](https://cmake.org/). In a checkout of the tag its examples are built with

```text
cmake -S cpp -B build -DBUILD_EXAMPLES=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

The programs under [`oracle/`](oracle/), which wrote the fixtures and time the C++ library, are kept; they build from the tag as well (see [`tests/fixtures/README.md`](tests/fixtures/README.md)).

## License

Copyright (c) 2017-2026 Hidekazu Ikeno

Licensed under either of

- the [Apache License, Version 2.0](LICENSE-APACHE)
- the [MIT license](LICENSE-MIT)

at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
