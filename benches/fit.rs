//! Benchmarks of the fast ESPRIT fit and of the balanced truncation on the
//! two cases the port is measured on against the C++ version:
//!
//! - **Example 1** of the paper (Ikeno 2018): the fit of
//!   $\operatorname{sinc}(x)$ sampled with the spacing $1/16$, for
//!   $N = 2^8, \dots, 2^{18}$ samples, with the window length $N / 2$, at
//!   most $\min(N / 2, 500)$ terms, in `f32` and `f64`. The time is that of
//!   [`FastEsprit::fit`] alone; the solver is created outside the
//!   measurement.
//! - **Example 3**: the balanced truncation of a random exponential sum of
//!   500 terms, in the four scalars.
//!
//! The accuracy is $10^{-12}$ in double and $10^{-4}$ in single precision,
//! that of the oracle fixtures of the same cases.
//!
//! Everything runs on one thread. Run a part of them with a filter:
//!
//! ```text
//! cargo bench --bench fit -- example1
//! cargo bench --bench fit -- example3
//! cargo bench --bench fit -- '/[fc]32'
//! ```
//!
//! The sums of Example 3 are those of the oracle fixtures
//! (`tests/fixtures/end_to_end/balanced_truncation_<scalar>.json`), so that
//! the C++ version (`oracle/benchmark.cpp`) truncates the same sums. Where
//! the fixtures are absent, as in the package published on crates.io, sums
//! of the same distribution are drawn instead.

use std::f64::consts::PI;
use std::fs;
use std::hint::black_box;
use std::path::Path;
use std::time::Duration;

use criterion::{BenchmarkId, Criterion, SamplingMode, criterion_group, criterion_main};
use mxpfit::{BalancedTruncation, Complex, ExponentialSum, FastEsprit, Grid};

/// The accuracy of the single precision cases.
const ACCURACY_F32: f32 = 1e-4;
/// The accuracy of the double precision cases.
const ACCURACY_F64: f64 = 1e-12;

/// $\sin(x) / x$.
fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-4 {
        1.0 - x * x / 6.0
    } else {
        x.sin() / x
    }
}

/// Example 1 in one real scalar. The samples are evaluated in double
/// precision and rounded, as in the C++ version.
macro_rules! example1 {
    ($c:expr, $real:ident, $accuracy:expr) => {{
        let mut group = $c.benchmark_group("example1_fast_esprit_sinc");
        let grid = Grid {
            x0: 0.0,
            delta: 1.0 / 16.0,
        };
        for log2_n in 8..=18 {
            let n = 1usize << log2_n;
            let window_len = n / 2;
            let max_terms = window_len.min(500);
            let samples: Vec<$real> = (0..n).map(|k| sinc(k as f64 / 16.0) as $real).collect();
            let mut solver = FastEsprit::<$real>::new(n, window_len, max_terms).unwrap();
            if log2_n >= 14 {
                group
                    .sample_size(10)
                    .measurement_time(Duration::from_secs(10));
            }
            let mut terms = None;
            group.bench_function(BenchmarkId::new(stringify!($real), n), |b| {
                b.iter(|| {
                    let sum = solver.fit(black_box(&samples), grid, $accuracy).unwrap();
                    terms = Some(sum.as_ref().exponents().len());
                    sum
                });
            });
            print_terms(terms);
        }
        group.finish();
    }};
}

/// Prints the number of terms of a case, unless a filter has skipped it.
fn print_terms(terms: Option<usize>) {
    if let Some(terms) = terms {
        println!("    terms: {terms}");
    }
}

fn example1(c: &mut Criterion) {
    example1!(c, f32, ACCURACY_F32);
    example1!(c, f64, ACCURACY_F64);
}

/// The uniform generator SplitMix64, for the sums drawn when the fixtures
/// are absent.
struct SplitMix64(u64);

impl SplitMix64 {
    /// The next number in `[0, 1)`.
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// The exponents and weights of the input of the oracle fixture
/// `end_to_end/balanced_truncation_<scalar>.json`, each as `(re, im)`;
/// `None` when the fixtures are absent.
fn fixture_terms(scalar: &str) -> Option<[Vec<(f64, f64)>; 2]> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/end_to_end")
        .join(format!("balanced_truncation_{scalar}.json"));
    let fixture: serde_json::Value = serde_json::from_str(&fs::read_to_string(path).ok()?).ok()?;
    let numbers = |key: &str| -> Option<Vec<(f64, f64)>> {
        fixture["input"][key]
            .as_array()?
            .iter()
            .map(|value| match value.as_array() {
                Some(parts) => Some((parts.first()?.as_f64()?, parts.get(1)?.as_f64()?)),
                None => Some((value.as_f64()?, 0.0)),
            })
            .collect()
    };
    Some([numbers("exponents")?, numbers("weights")?])
}

/// The exponents and weights of a real sum of Example 3: uniform in `(0, 1)`.
fn example3_real_terms(scalar: &str) -> [Vec<(f64, f64)>; 2] {
    fixture_terms(scalar).unwrap_or_else(|| {
        let mut rng = SplitMix64(3003);
        let mut draw = || (0..500).map(|_| (rng.uniform(), 0.0)).collect();
        [draw(), draw()]
    })
}

/// The exponents and weights of a complex sum of Example 3: exponents
/// `-log(z)` with `z` uniform in the right half of the unit disk in polar
/// coordinates, weights uniform in the square `[-1, 1) x [-1, 1)`.
fn example3_complex_terms(scalar: &str) -> [Vec<(f64, f64)>; 2] {
    fixture_terms(scalar).unwrap_or_else(|| {
        let mut rng = SplitMix64(3003);
        let mut exponents = Vec::new();
        let mut weights = Vec::new();
        for _ in 0..500 {
            let radius = rng.uniform();
            let angle = PI * (rng.uniform() - 0.5);
            exponents.push((-radius.ln(), -angle));
            weights.push((2.0 * rng.uniform() - 1.0, 2.0 * rng.uniform() - 1.0));
        }
        [exponents, weights]
    })
}

/// Example 3 in one scalar; `$convert` makes the scalar of a pair `(re, im)`.
macro_rules! example3 {
    ($group:expr, $name:literal, $terms:expr, $accuracy:expr, $convert:expr) => {{
        let [exponents, weights] = $terms;
        let sum = ExponentialSum::new(
            exponents.into_iter().map($convert).collect(),
            weights.into_iter().map($convert).collect(),
        )
        .unwrap();
        let mut truncation = BalancedTruncation::new();
        let mut terms = None;
        $group.bench_function($name, |b| {
            b.iter(|| {
                let truncated = truncation
                    .truncate(black_box(sum.as_ref()), $accuracy)
                    .unwrap();
                terms = Some(truncated.as_ref().exponents().len());
                truncated
            });
        });
        print_terms(terms);
    }};
}

fn example3(c: &mut Criterion) {
    let mut group = c.benchmark_group("example3_balanced_truncation");
    example3!(
        group,
        "f32",
        example3_real_terms("f32"),
        ACCURACY_F32,
        |(re, _)| re as f32
    );
    // A truncation in `c32` runs the Jacobi SVD to its sweep limit and takes
    // many seconds: ten samples of one run each.
    group.sample_size(10).sampling_mode(SamplingMode::Flat);
    example3!(
        group,
        "c32",
        example3_complex_terms("c32"),
        ACCURACY_F32,
        |(re, im)| Complex::new(re as f32, im as f32)
    );
    group.sample_size(100).sampling_mode(SamplingMode::Auto);
    example3!(
        group,
        "f64",
        example3_real_terms("f64"),
        ACCURACY_F64,
        |(re, _)| re
    );
    example3!(
        group,
        "c64",
        example3_complex_terms("c64"),
        ACCURACY_F64,
        |(re, im)| Complex::new(re, im)
    );
    group.finish();
}

criterion_group!(benches, example1, example3);
criterion_main!(benches);
