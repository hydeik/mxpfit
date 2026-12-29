//! Benchmarks of the fits and of the balanced truncation. Two cases are those
//! the port is measured on against the C++ version:
//!
//! - **Example 1** of the paper (Ikeno 2018): the fit of
//!   $\operatorname{sinc}(x)$ sampled with the spacing $1/16$, for
//!   $N = 2^8, \dots, 2^{18}$ samples, with the window length $N / 2$ and at
//!   most $\min(N / 2, 500)$ terms, in `f64` and in `f32`. The samples are
//!   evaluated in double precision and rounded to the scalar. The time is
//!   that of [`FastEsprit::fit`] alone; the solver is created outside the
//!   measurement.
//! - **Example 3**: the balanced truncation of a random exponential sum of
//!   500 terms, with a real and with a complex scalar, in double and in
//!   single precision.
//!
//! The third, **`espira`**, has no counterpart in C++: the fit of the samples
//! of Example 1 by the plain variants `I` and `II` of [`Espira`], and by
//! [`FastEsprit`] with the window length $N / 2$, for
//! $N = 2^8, 2^{10}, 2^{12}$, with at most 30 terms, in `f64` and in
//! `Complex<f64>`. The variants `FastI` and `FastII`, for which the plain ones
//! are the reference, are not measured. The solvers are created outside the
//! measurement.
//!
//! The accuracy is $10^{-12}$ in double and $10^{-4}$ in single precision,
//! for Examples 1 and 3 that of the oracle fixtures of the same cases.
//!
//! Everything runs on one thread. Run a part of them with a filter:
//!
//! ```text
//! cargo bench --bench fit -- example1
//! cargo bench --bench fit -- example3
//! cargo bench --bench fit -- espira
//! cargo bench --bench fit -- /f32
//! ```
//!
//! Example 3 in `c32` does not run unless it is asked for with
//! `MXPFIT_BENCH_C32=1` in the environment, alone or with the others:
//!
//! ```text
//! MXPFIT_BENCH_C32=1 cargo bench --bench fit -- /c32
//! MXPFIT_BENCH_C32=1 cargo bench --bench fit
//! ```
//!
//! One truncation of it takes 23 s on an Apple M4 and about 3 minutes on an
//! Intel Xeon 6975P-C, and ten samples of one truncation each are taken
//! after the warm-up: some minutes on the former, more than half an hour on
//! the latter.
//!
//! The sums of Example 3 are those of the oracle fixtures
//! (`tests/fixtures/end_to_end/balanced_truncation_<scalar>.json`), so that
//! the C++ version truncates the same sums (`oracle/benchmark.cpp`, which
//! runs the cases in double precision). Where the fixtures are absent, as in
//! the package published on crates.io, sums of the same distribution are
//! drawn instead.

use std::f64::consts::PI;
use std::fs;
use std::hint::black_box;
use std::path::Path;
use std::time::Duration;

use criterion::measurement::WallTime;
use criterion::{
    BenchmarkGroup, BenchmarkId, Criterion, SamplingMode, criterion_group, criterion_main,
};
use mxpfit::{
    BalancedTruncation, Complex, Espira, EspiraVariant, ExponentialSum, FastEsprit, Grid, Real,
    Scalar,
};

/// Environment variable that asks for Example 3 in `c32`.
const BENCH_C32: &str = "MXPFIT_BENCH_C32";

/// The accuracy of the double precision cases.
const ACCURACY_F64: f64 = 1e-12;
/// The accuracy of the single precision cases.
const ACCURACY_F32: f32 = 1e-4;

/// $\sin(x) / x$.
fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-4 {
        1.0 - x * x / 6.0
    } else {
        x.sin() / x
    }
}

/// The spacing of the samples of Example 1.
const SPACING: f64 = 1.0 / 16.0;

/// The case of Example 1 with `n` samples in the real scalar `T`, which
/// `to_scalar` makes of a number in double precision.
fn example1_case<T: Scalar<Real = T>>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    id: BenchmarkId,
    n: usize,
    accuracy: T,
    to_scalar: fn(f64) -> T,
) {
    let grid = Grid {
        x0: to_scalar(0.0),
        delta: to_scalar(SPACING),
    };
    let window_len = n / 2;
    let max_terms = window_len.min(500);
    let samples: Vec<T> = (0..n)
        .map(|k| to_scalar(sinc(k as f64 * SPACING)))
        .collect();
    let mut solver = FastEsprit::<T>::new(n, window_len, max_terms).unwrap();
    group.bench_function(id, |b| {
        b.iter(|| solver.fit(black_box(&samples), grid, accuracy).unwrap())
    });
}

fn example1(c: &mut Criterion) {
    let mut group = c.benchmark_group("example1_fast_esprit_sinc");
    for log2_n in 8..=18 {
        let n = 1usize << log2_n;
        if log2_n >= 14 {
            group
                .sample_size(10)
                .measurement_time(Duration::from_secs(10));
        }
        // The cases in `f64` are named by the number of samples alone, as
        // they were before there were others.
        let id = BenchmarkId::from_parameter(n);
        example1_case::<f64>(&mut group, id, n, ACCURACY_F64, |x| x);
        let id = BenchmarkId::new("f32", n);
        example1_case::<f32>(&mut group, id, n, ACCURACY_F32, |x| x as f32);
    }
    group.finish();
}

/// The cases of the group `espira` with `n` samples in the scalar `T` of the
/// name `scalar`, which `to_scalar` makes of a number in double precision.
fn espira_cases<T: Scalar<Real = f64>>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    scalar: &str,
    n: usize,
    to_scalar: fn(f64) -> T,
) {
    let grid = Grid {
        x0: 0.0,
        delta: SPACING,
    };
    let max_terms = 30;
    let samples: Vec<T> = (0..n)
        .map(|k| to_scalar(sinc(k as f64 * SPACING)))
        .collect();
    let mut bench = |method: &str, fit: &mut dyn FnMut(&[T]) -> ExponentialSum<Complex<f64>>| {
        let id = BenchmarkId::new(format!("{method}/{scalar}"), n);
        group.bench_function(id, |b| b.iter(|| fit(black_box(&samples))));
    };
    for (method, variant) in [("I", EspiraVariant::I), ("II", EspiraVariant::II)] {
        let mut solver = Espira::<T>::new(n, max_terms, variant).unwrap();
        bench(method, &mut |samples| {
            solver.fit(samples, grid, ACCURACY_F64).unwrap()
        });
    }
    let mut solver = FastEsprit::<T>::new(n, n / 2, max_terms).unwrap();
    bench("fast_esprit", &mut |samples| {
        solver.fit(samples, grid, ACCURACY_F64).unwrap()
    });
}

fn espira(c: &mut Criterion) {
    let mut group = c.benchmark_group("espira");
    for log2_n in [8, 10, 12] {
        let n = 1usize << log2_n;
        espira_cases::<f64>(&mut group, "f64", n, |x| x);
        espira_cases::<Complex<f64>>(&mut group, "c64", n, |x| Complex::new(x, 0.0));
    }
    group.finish();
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

/// The exponents and the weights of a sum, each as `(re, im)`.
type Terms = [Vec<(f64, f64)>; 2];

/// The exponents and weights of the input of the oracle fixture
/// `end_to_end/balanced_truncation_<scalar>.json`, each as `(re, im)`;
/// `None` when the fixtures are absent.
fn fixture_terms(scalar: &str) -> Option<Terms> {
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

/// The exponents and weights of the real sum of Example 3 in the scalar
/// `scalar`: uniform in `(0, 1)`.
fn example3_real_terms(scalar: &str) -> Terms {
    fixture_terms(scalar).unwrap_or_else(|| {
        let mut rng = SplitMix64(3003);
        let mut draw = || (0..500).map(|_| (rng.uniform(), 0.0)).collect();
        [draw(), draw()]
    })
}

/// The exponents and weights of the complex sum of Example 3 in the scalar
/// `scalar`: exponents `-log(z)` with `z` uniform in the right half of the
/// unit disk in polar coordinates, weights uniform in the square
/// `[-1, 1) x [-1, 1)`.
fn example3_complex_terms(scalar: &str) -> Terms {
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

/// Example 3 in the scalar `T` of the name `scalar`, by which `terms` finds the
/// exponents and weights. `to_scalar` makes a `T` of a pair `(re, im)` in double
/// precision.
fn example3_case<T: Scalar>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    scalar: &str,
    terms: fn(&str) -> Terms,
    accuracy: Real<T>,
    to_scalar: fn((f64, f64)) -> T,
) {
    let [exponents, weights] = terms(scalar);
    let scalars = |terms: Vec<(f64, f64)>| terms.into_iter().map(to_scalar).collect();
    let sum = ExponentialSum::new(scalars(exponents), scalars(weights)).unwrap();
    let mut truncation = BalancedTruncation::new();
    group.bench_function(scalar, |b| {
        b.iter(|| {
            truncation
                .truncate(black_box(sum.as_ref()), accuracy)
                .unwrap()
        })
    });
}

fn example3(c: &mut Criterion) {
    let mut group = c.benchmark_group("example3_balanced_truncation");
    example3_case::<f64>(
        &mut group,
        "f64",
        example3_real_terms,
        ACCURACY_F64,
        |(re, _)| re,
    );
    example3_case::<Complex<f64>>(
        &mut group,
        "c64",
        example3_complex_terms,
        ACCURACY_F64,
        |(re, im)| Complex::new(re, im),
    );
    example3_case::<f32>(
        &mut group,
        "f32",
        example3_real_terms,
        ACCURACY_F32,
        |(re, _)| re as f32,
    );
    if std::env::var_os(BENCH_C32).is_some_and(|value| value == "1") {
        // A truncation in `c32` runs the Jacobi SVD to its sweep limit and
        // takes from seconds to minutes: ten samples of one truncation each.
        group.sample_size(10).sampling_mode(SamplingMode::Flat);
        example3_case::<Complex<f32>>(
            &mut group,
            "c32",
            example3_complex_terms,
            ACCURACY_F32,
            |(re, im)| Complex::new(re as f32, im as f32),
        );
    } else {
        eprintln!(
            "notice: example3_balanced_truncation/c32 is skipped, \
             it runs with {BENCH_C32}=1 in the environment"
        );
    }
    group.finish();
}

criterion_group!(benches, example1, example3, espira);
criterion_main!(benches);
