//! Compares the fits of two versions of the crate bit for bit: `baseline`,
//! the commit given to `compare.sh`, and `candidate`, the working tree.
//! `compare.sh` writes the manifest and runs the program.
//!
//! Both versions fit the same samples with `FastEsprit`, `Esprit` and the
//! variants of `Espira`, by `fit` and by `fit_unchecked`. `FastI` and `FastII`
//! are left out when one of the versions does not have them, and the output
//! says so. Compared are the exponents and weights of the sum or the error,
//! and what `last_fit` reports after the call. Numbers are equal when their
//! bits are: `-0.0` is not `0.0`, and a NaN equals a NaN with the same bits.
//!
//! The inputs are all combinations of the lists below: the scalars
//! ([`main`]), the shapes ([`SHAPES`]), the signals ([`Signal`]), their
//! magnitudes ([`Element::MAGNITUDES`]), the grids and accuracies
//! ([`parameters`]) and, for `FastEsprit`, the starting vectors ([`Start`]).
//! They are the same in every run.
//!
//! A solver is used for all calls of one shape, as its storage is meant to be
//! reused. A difference can therefore depend on the calls before it.

use std::fmt;
use std::num::NonZero;
use std::process::ExitCode;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use candidate::Complex;

type C64 = Complex<f64>;

/// The number of differences that are shown.
const SHOWN: usize = 10;

/// The dimensions of a solver.
#[derive(Clone, Copy, Debug)]
struct Shape {
    n_samples: usize,
    /// `Espira` has none and ignores it.
    window_len: usize,
    max_terms: usize,
}

const fn shape(n_samples: usize, window_len: usize, max_terms: usize) -> Shape {
    Shape {
        n_samples,
        window_len,
        max_terms,
    }
}

/// The last shape is invalid for every solver, and a few others are for
/// `Espira`, which needs `2 max_terms + 2` samples.
const SHAPES: [Shape; 17] = [
    shape(4, 2, 1),
    shape(5, 3, 2),
    shape(8, 4, 3),
    shape(8, 2, 2),
    shape(16, 8, 7),
    shape(16, 5, 1),
    shape(31, 15, 14),
    shape(32, 28, 5),
    shape(33, 16, 3),
    shape(64, 32, 30),
    shape(64, 32, 2),
    shape(64, 6, 6),
    shape(100, 50, 10),
    shape(127, 40, 20),
    shape(128, 64, 5),
    shape(200, 100, 12),
    shape(8, 4, 5),
];

/// The four scalars.
///
/// A name of a method must not be one the crate uses on its scalars.
trait Element: Copy + 'static {
    const NAME: &'static str;
    const IS_REAL: bool;
    /// The size of the samples: subnormal, small, two for which the accuracy
    /// of `Esprit`, which is absolute, separates the singular values, and
    /// close to the largest number of the scalar.
    const MAGNITUDES: [f64; 5];
    /// `z` rounded to the scalar; a real scalar drops the imaginary part.
    fn of(z: C64) -> Self;
    /// The solver of the baseline, or the outcome of the failure to make it.
    fn baseline(method: Method, shape: Shape) -> Result<Box<dyn Solver<Self>>, Outcome>;
    /// The same for the candidate.
    fn candidate(method: Method, shape: Shape) -> Result<Box<dyn Solver<Self>>, Outcome>;
}

/// A solver of one of the two versions.
trait Solver<T> {
    fn call(&mut self, samples: &[T], parameters: Parameters, checked: bool) -> Outcome;
}

/// `f32` and `f64`.
trait RealScalar: Copy {
    fn round(x: f64) -> Self;
    fn number(self) -> Number;
}

/// A real number that is compared by its bits.
#[derive(Clone, Copy)]
struct Number {
    bits: u64,
    value: f64,
}

impl PartialEq for Number {
    fn eq(&self, other: &Self) -> bool {
        self.bits == other.bits
    }
}

impl fmt::Debug for Number {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:e} ({:#x})", self.value, self.bits)
    }
}

macro_rules! impl_real_scalar {
    ($($real:ident),*) => {$(
        impl RealScalar for $real {
            fn round(x: f64) -> Self {
                x as $real
            }
            fn number(self) -> Number {
                Number {
                    bits: self.to_bits().into(),
                    value: self.into(),
                }
            }
        }
    )*};
}
impl_real_scalar!(f32, f64);

macro_rules! impl_element {
    ($scalar:ty, $is_real:literal, $magnitudes:expr, $z:ident => $rounded:expr) => {
        impl Element for $scalar {
            const NAME: &'static str = stringify!($scalar);
            const IS_REAL: bool = $is_real;
            const MAGNITUDES: [f64; 5] = $magnitudes;
            fn of($z: C64) -> Self {
                $rounded
            }
            fn baseline(method: Method, shape: Shape) -> Result<Box<dyn Solver<Self>>, Outcome> {
                versions::baseline::solver(method, shape)
            }
            fn candidate(method: Method, shape: Shape) -> Result<Box<dyn Solver<Self>>, Outcome> {
                versions::candidate::solver(method, shape)
            }
        }
    };
}
const SINGLE: [f64; 5] = [1.0e-42, 1.0e-20, 1.0e-5, 1.0, 3.0e38];
const DOUBLE: [f64; 5] = [1.0e-320, 1.0e-170, 1.0e-5, 1.0, 1.0e308];
impl_element!(f32, true, SINGLE, z => z.re as f32);
impl_element!(Complex<f32>, false, SINGLE, z => Complex::new(z.re as f32, z.im as f32));
impl_element!(f64, true, DOUBLE, z => z.re);
impl_element!(Complex<f64>, false, DOUBLE, z => z);

/// Numbers in `[-1, 1)` from a linear congruential generator.
struct Random(u64);

impl Random {
    fn real(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }

    fn complex(&mut self) -> C64 {
        let re = self.real();
        C64::new(re, self.real())
    }
}

#[derive(Clone, Copy, Debug)]
enum Signal {
    /// Three decaying terms for a complex scalar, one of them real. Their real
    /// part, for a real scalar, has five: a real one and two conjugate pairs.
    Decaying,
    /// `Decaying` with noise of the relative size `1e-3`.
    DecayingWithNoise,
    /// Twenty real decaying terms, with exponents over three decades.
    ManyTerms,
    /// A term that grows over the samples and one that decays.
    Growing,
    /// `0.9^k + (-0.7)^k`
    NegativeRoot,
    /// `(-1)^k`
    Alternating,
    /// `i^k`, whose real part is `1, 0, -1, 0`.
    QuarterTurns,
    Constant,
    ImpulseFirst,
    ImpulseInside,
    ImpulseLast,
    Zeros,
    Noise,
    /// `Decaying` with a NaN inside.
    NanInside,
    /// `Decaying` with a NaN at the end, for a complex scalar in the imaginary
    /// part alone.
    NanLast,
    /// `Decaying` with infinity in place of the first sample.
    InfinityFirst,
    /// `Decaying` with negative infinity and, after it, a NaN.
    InfinityAndNan,
}

impl Signal {
    const ALL: [Self; 17] = [
        Self::Decaying,
        Self::DecayingWithNoise,
        Self::ManyTerms,
        Self::Growing,
        Self::NegativeRoot,
        Self::Alternating,
        Self::QuarterTurns,
        Self::Constant,
        Self::ImpulseFirst,
        Self::ImpulseInside,
        Self::ImpulseLast,
        Self::Zeros,
        Self::Noise,
        Self::NanInside,
        Self::NanLast,
        Self::InfinityFirst,
        Self::InfinityAndNan,
    ];

    /// `n` samples, scaled so that the largest modulus is `magnitude` unless
    /// all are zero. The values that are not finite are put in after that.
    fn samples<T: Element>(self, n: usize, magnitude: f64) -> Vec<T> {
        let mut random = Random(n as u64);
        let mut values: Vec<C64> = (0..n)
            .map(|k| {
                let value = self.value(k, n, &mut random);
                C64::new(value.re, if T::IS_REAL { 0.0 } else { value.im })
            })
            .collect();
        let largest = values.iter().map(|z| z.norm()).fold(0.0, f64::max);
        if largest > 0.0 {
            for value in &mut values {
                *value = *value / largest * magnitude;
            }
        }
        match self {
            Self::NanInside => values[n / 2].re = f64::NAN,
            Self::NanLast if T::IS_REAL => values[n - 1].re = f64::NAN,
            Self::NanLast => values[n - 1].im = f64::NAN,
            Self::InfinityFirst => values[0].re = f64::INFINITY,
            Self::InfinityAndNan => {
                values[1].re = f64::NEG_INFINITY;
                values[n - 1].re = f64::NAN;
            }
            _ => {}
        }
        values.into_iter().map(T::of).collect()
    }

    fn value(self, k: usize, n: usize, random: &mut Random) -> C64 {
        let x = k as f64;
        let real = |re| C64::new(re, 0.0);
        let impulse = |at| real(if k == at { 1.0 } else { 0.0 });
        let decaying = || {
            [
                (C64::new(0.1, 0.0), C64::new(2.0, 0.0)),
                (C64::new(0.03, 0.9), C64::new(1.0, -0.5)),
                (C64::new(0.004, 2.1), C64::new(0.3, 0.4)),
            ]
            .iter()
            .map(|(a, w)| w * (-a * x).exp())
            .sum::<C64>()
        };
        match self {
            Self::DecayingWithNoise => decaying() + random.complex() * 1.0e-3,
            Self::ManyTerms => real(
                (0..20)
                    .map(|j| (-x * 10.0f64.powf(-3.0 + 0.15 * f64::from(j))).exp())
                    .sum(),
            ),
            Self::Growing => real((0.05 * x).exp() + (-0.2 * x).exp()),
            Self::NegativeRoot => real(0.9f64.powf(x) + 0.7f64.powf(x) * (1.0 - 2.0 * (x % 2.0))),
            Self::Alternating => real(1.0 - 2.0 * (x % 2.0)),
            Self::QuarterTurns => C64::i().powu(k as u32 % 4),
            Self::Constant => real(1.0),
            Self::ImpulseFirst => impulse(0),
            Self::ImpulseInside => impulse(n / 3),
            Self::ImpulseLast => impulse(n - 1),
            Self::Zeros => real(0.0),
            Self::Noise => random.complex(),
            Self::Decaying
            | Self::NanInside
            | Self::NanLast
            | Self::InfinityFirst
            | Self::InfinityAndNan => decaying(),
        }
    }
}

/// The starting vector of the Lanczos bidiagonalization.
#[derive(Clone, Copy, Debug)]
enum Start {
    /// That of the solver.
    Default,
    Random,
    /// `1, -1, 0, 0, ...`, which the Hankel matrix of a constant maps to
    /// zero.
    SumsToZero,
    /// All zero, which is an error.
    Zero,
}

impl Start {
    fn vector<T: Element>(self, len: usize) -> Option<Vec<T>> {
        let mut random = Random(1);
        let entry = |k| match self {
            Self::Default | Self::Zero => C64::new(0.0, 0.0),
            Self::Random => random.complex(),
            Self::SumsToZero => C64::new([1.0, -1.0].get(k).copied().unwrap_or(0.0), 0.0),
        };
        match self {
            Self::Default => None,
            _ => Some((0..len).map(entry).map(T::of).collect()),
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Method {
    FastEsprit(Start),
    Esprit,
    EspiraI,
    EspiraII,
    EspiraFastI,
    EspiraFastII,
}

impl Method {
    const ALL: [Self; 9] = [
        Self::FastEsprit(Start::Default),
        Self::FastEsprit(Start::Random),
        Self::FastEsprit(Start::SumsToZero),
        Self::FastEsprit(Start::Zero),
        Self::Esprit,
        Self::EspiraI,
        Self::EspiraII,
        Self::EspiraFastI,
        Self::EspiraFastII,
    ];
}

/// Stands in for a variant of `Espira` that a version does not have.
struct Absent;

/// The grid and the accuracy of a call.
#[derive(Clone, Copy, Debug)]
struct Parameters {
    x0: f64,
    delta: f64,
    eps: f64,
}

/// Every grid with every accuracy, and parameters that are errors.
fn parameters() -> Vec<Parameters> {
    let mut all = Vec::new();
    // The weights overflow for the last grid, unless the exponents are small.
    for (x0, delta) in [(0.0, 1.0), (0.5, 0.5), (-3.0, 0.25), (1.0e30, 0.5)] {
        for eps in [1.0e-30, 1.0e-12, 1.0e-4, 0.1, 1.0, 1.0e30] {
            all.push(Parameters { x0, delta, eps });
        }
    }
    for (x0, delta, eps) in [
        (0.0, 1.0, 0.0),
        (0.0, 1.0, f64::NAN),
        (0.0, -1.0, 0.1),
        (f64::INFINITY, 1.0, 0.1),
    ] {
        all.push(Parameters { x0, delta, eps });
    }
    all
}

/// What a call left behind.
#[derive(Clone, Debug, PartialEq)]
struct Outcome {
    /// The real and imaginary parts of the exponent and of the weight of
    /// every term, or the error as `Debug` writes it.
    sum: Result<Vec<[Number; 4]>, String>,
    /// `last_fit` as `Debug` writes it, which includes fields that are added
    /// later.
    last_fit: String,
    /// The floating-point numbers of `last_fit`, for the bits of a NaN.
    last_fit_numbers: Vec<Number>,
}

/// Implements [`Solver`] for a solver of the crate `$version`, for the four
/// scalars. `$numbers` are the floating-point numbers of its `last_fit`.
macro_rules! impl_solver {
    ($version:ident::$solver:ident, $info:ident => $numbers:expr) => {
        impl_solver!($version::$solver, $info => $numbers;
            f32, Complex<f32>, f64, Complex<f64>);
    };
    ($version:ident::$solver:ident, $info:ident => $numbers:expr; $($scalar:ty),*) => {$(
        impl Solver<$scalar> for $version::$solver<$scalar> {
            fn call(
                &mut self,
                samples: &[$scalar],
                parameters: Parameters,
                checked: bool,
            ) -> Outcome {
                let grid = $version::Grid {
                    x0: RealScalar::round(parameters.x0),
                    delta: RealScalar::round(parameters.delta),
                };
                let eps = RealScalar::round(parameters.eps);
                let sum = if checked {
                    self.fit(samples, grid, eps)
                } else {
                    self.fit_unchecked(samples, grid, eps)
                };
                let last_fit = self.last_fit();
                Outcome {
                    sum: match sum {
                        Ok(sum) => {
                            let (exponents, weights) = sum.into_parts();
                            let terms = exponents.iter().zip(&weights);
                            Ok(terms
                                .map(|(a, w)| [a.re, a.im, w.re, w.im].map(RealScalar::number))
                                .collect())
                        }
                        Err(error) => Err(format!("{error:?}")),
                    },
                    last_fit: format!("{last_fit:?}"),
                    last_fit_numbers: last_fit
                        .map_or(Vec::new(), |$info| $numbers.map(RealScalar::number).into()),
                }
            }
        }
    )*};
}

/// The solvers of one of the two versions. The types of the versions are
/// different ones to the compiler, so the code is instantiated for each.
macro_rules! version {
    ($version:ident) => {
        pub mod $version {
            use super::super::{Absent, Complex, Element, Method, Outcome, Parameters, RealScalar, Shape, Solver};
            use $version::{Error, Espira, EspiraVariant, Esprit, FastEsprit, Scalar};

            // What the names mean in `variant` unless the version has variants
            // of these names, whose import there shadows the constants.
            #[allow(dead_code, non_upper_case_globals)]
            const FastI: Absent = Absent;
            #[allow(dead_code, non_upper_case_globals)]
            const FastII: Absent = Absent;

            /// The variant of a name, or `None` for [`Absent`].
            struct Variant(Option<EspiraVariant>);

            impl From<Absent> for Variant {
                fn from(_: Absent) -> Self {
                    Self(None)
                }
            }

            impl From<EspiraVariant> for Variant {
                fn from(variant: EspiraVariant) -> Self {
                    Self(Some(variant))
                }
            }

            /// The variant of `Espira` of a method, if the version has it.
            fn variant(method: Method) -> Option<EspiraVariant> {
                use EspiraVariant::*;
                let variant: Variant = match method {
                    Method::EspiraI => I.into(),
                    Method::EspiraII => II.into(),
                    Method::EspiraFastI => FastI.into(),
                    Method::EspiraFastII => FastII.into(),
                    Method::FastEsprit(_) | Method::Esprit => Variant(None),
                };
                variant.0
            }

            /// Whether the version has the method.
            pub fn has(method: Method) -> bool {
                matches!(method, Method::FastEsprit(_) | Method::Esprit) || variant(method).is_some()
            }

            /// The method has to be one the version [`has`].
            pub fn solver<T: Element + Scalar>(
                method: Method,
                Shape { n_samples, window_len, max_terms }: Shape,
            ) -> Result<Box<dyn Solver<T>>, Outcome>
            where
                FastEsprit<T>: Solver<T>,
                Esprit<T>: Solver<T>,
                Espira<T>: Solver<T>,
            {
                let make = || -> Result<Box<dyn Solver<T>>, Error> {
                    Ok(match method {
                        Method::FastEsprit(start) => {
                            let mut solver = FastEsprit::new(n_samples, window_len, max_terms)?;
                            if let Some(vector) = start.vector(n_samples - window_len + 1) {
                                solver.set_start_vector(&vector)?;
                            }
                            Box::new(solver)
                        }
                        Method::Esprit => Box::new(Esprit::new(n_samples, window_len, max_terms)?),
                        Method::EspiraI
                        | Method::EspiraII
                        | Method::EspiraFastI
                        | Method::EspiraFastII => {
                            let variant = variant(method).expect("the version has the method");
                            Box::new(Espira::new(n_samples, max_terms, variant)?)
                        }
                    })
                };
                make().map_err(|error| Outcome {
                    sum: Err(format!("{error:?}")),
                    last_fit: "no solver".into(),
                    last_fit_numbers: Vec::new(),
                })
            }

            impl_solver!($version::FastEsprit, info => [info.residual]);
            impl_solver!($version::Esprit, info => [info.residual]);
            impl_solver!($version::Espira, info => [info.approximant_error, info.residual]);
        }
    };
}

/// One module for each version, apart from the crates of the same names.
mod versions {
    version!(baseline);
    version!(candidate);
}

/// The calls of a job by outcome of the baseline, and its differences.
#[derive(Default)]
struct Tally {
    sums: usize,
    empty_sums: usize,
    errors: usize,
    differences: usize,
    /// The first [`SHOWN`] differences.
    shown: Vec<String>,
}

impl Tally {
    fn add(&mut self, baseline: &Outcome, candidate: &Outcome, input: impl Fn() -> String) {
        match &baseline.sum {
            Ok(terms) if terms.is_empty() => self.empty_sums += 1,
            Ok(_) => self.sums += 1,
            Err(_) => self.errors += 1,
        }
        if baseline != candidate {
            self.differences += 1;
            if self.shown.len() < SHOWN {
                let what = describe(baseline, candidate);
                self.shown.push(format!("{}\n{what}", input()));
            }
        }
    }

    fn append(&mut self, other: Self) {
        self.sums += other.sums;
        self.empty_sums += other.empty_sums;
        self.errors += other.errors;
        self.differences += other.differences;
        self.shown.extend(other.shown);
        self.shown.truncate(SHOWN);
    }
}

/// The first thing two different outcomes differ in.
fn describe(baseline: &Outcome, candidate: &Outcome) -> String {
    let (what, baseline, candidate) = match (&baseline.sum, &candidate.sum) {
        (Ok(a), Ok(b)) if a.len() == b.len() && a != b => {
            let term = (0..a.len()).find(|&j| a[j] != b[j]).unwrap();
            let part = (0..4).find(|&i| a[term][i] != b[term][i]).unwrap();
            let name = [
                "real part of the exponent",
                "imaginary part of the exponent",
                "real part of the weight",
                "imaginary part of the weight",
            ][part];
            (
                format!("{name} of term {term} of {}", a.len()),
                format!("{:?}", a[term][part]),
                format!("{:?}", b[term][part]),
            )
        }
        (a, b) if a != b => {
            let show = |sum: &Result<Vec<_>, String>| match sum {
                Ok(terms) => format!("a sum of {} terms", terms.len()),
                Err(error) => error.clone(),
            };
            ("result".into(), show(a), show(b))
        }
        _ => {
            let show = |x: &Outcome| format!("{} {:?}", x.last_fit, x.last_fit_numbers);
            ("last_fit".into(), show(baseline), show(candidate))
        }
    };
    format!("    {what}\n      baseline:  {baseline}\n      candidate: {candidate}")
}

/// Names the input when one of the versions panics.
struct NameOnPanic<F: Fn() -> String>(F);

impl<F: Fn() -> String> Drop for NameOnPanic<F> {
    fn drop(&mut self) {
        if thread::panicking() {
            eprintln!("panicked for {}", (self.0)());
        }
    }
}

/// All calls of one method for one shape.
fn compare<T: Element>(method: Method, shape: Shape) -> Tally {
    let solver = || format!("{method:?} in {}, {shape:?}", T::NAME);
    let mut tally = Tally::default();
    let _guard = NameOnPanic(solver);
    let (mut baseline, mut candidate) =
        match (T::baseline(method, shape), T::candidate(method, shape)) {
            (Ok(baseline), Ok(candidate)) => (baseline, candidate),
            (baseline, candidate) => {
                let outcome = |failed: Option<Outcome>| {
                    failed.unwrap_or(Outcome {
                        sum: Ok(Vec::new()),
                        last_fit: "a solver".into(),
                        last_fit_numbers: Vec::new(),
                    })
                };
                tally.add(&outcome(baseline.err()), &outcome(candidate.err()), solver);
                return tally;
            }
        };
    let parameters = parameters();
    for signal in Signal::ALL {
        for magnitude in T::MAGNITUDES {
            let samples = signal.samples::<T>(shape.n_samples, magnitude);
            for &parameters in &parameters {
                for checked in [true, false] {
                    let input = || {
                        format!(
                            "{}\n    {} of {signal:?}, magnitude = {magnitude:e}, {parameters:?}",
                            solver(),
                            if checked { "fit" } else { "fit_unchecked" },
                        )
                    };
                    let _guard = NameOnPanic(input);
                    tally.add(
                        &baseline.call(&samples, parameters, checked),
                        &candidate.call(&samples, parameters, checked),
                        input,
                    );
                }
            }
        }
    }
    tally
}

fn main() -> ExitCode {
    let mut jobs: Vec<Box<dyn Fn() -> Tally + Sync>> = Vec::new();
    for method in Method::ALL {
        let absent_in = [
            ("baseline", versions::baseline::has(method)),
            ("candidate", versions::candidate::has(method)),
        ]
        .into_iter()
        .filter_map(|(version, has)| (!has).then_some(version));
        let absent_in: Vec<_> = absent_in.collect();
        if !absent_in.is_empty() {
            println!(
                "NOT COMPARED: {method:?}, absent in the {}",
                absent_in.join(" and the ")
            );
            continue;
        }
        for shape in SHAPES {
            jobs.push(Box::new(move || compare::<f32>(method, shape)));
            jobs.push(Box::new(move || compare::<Complex<f32>>(method, shape)));
            jobs.push(Box::new(move || compare::<f64>(method, shape)));
            jobs.push(Box::new(move || compare::<Complex<f64>>(method, shape)));
        }
    }

    // The tallies are put together in the order of the jobs, so that the
    // output does not depend on the threads.
    let tallies: Vec<Mutex<Tally>> = jobs.iter().map(|_| Mutex::default()).collect();
    let next = AtomicUsize::new(0);
    thread::scope(|scope| {
        for _ in 0..thread::available_parallelism().map_or(1, NonZero::get) {
            scope.spawn(|| {
                loop {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    let Some(job) = jobs.get(index) else { break };
                    *tallies[index].lock().unwrap() = job();
                }
            });
        }
    });
    let mut total = Tally::default();
    for tally in tallies {
        total.append(tally.into_inner().unwrap());
    }

    let calls = total.sums + total.empty_sums + total.errors;
    println!("{calls:>9} calls, by the outcome of the baseline:");
    println!("{:>9} sums", total.sums);
    println!("{:>9} empty sums", total.empty_sums);
    println!("{:>9} errors", total.errors);
    println!("{:>9} differences", total.differences);
    if total.differences == 0 {
        return ExitCode::SUCCESS;
    }
    println!("\nThe first differences:");
    for difference in &total.shown {
        println!("\n  {difference}");
    }
    ExitCode::FAILURE
}
