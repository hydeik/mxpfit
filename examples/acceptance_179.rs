//! The acceptance measurement of issue #179: `FastI` against `I` and `FastII`
//! against `II`, by "Acceptance" of issue #164. Not to be merged.
//!
//! ```text
//! cargo run --release --example acceptance_179 -- fits <f32|f64|c32|c64> [trials [cases]] > out.tsv
//! cargo run --release --example acceptance_179 -- time > out.tsv
//! ```
//!
//! `fits` is that part of `measure_accuracy.rs` on `measure/updated-qr-accuracy`
//! (23f32d6), with the generators, cases, sizes, `eps`, trials and moves of the
//! samples unchanged, reduced to the public interface. The trials move the
//! samples by one unit in the last place, but for the first, or draw new noise.
//! All methods but `plain-again` see the same samples.
//!
//! `time` takes the median time of whole fits on two sets of samples, one
//! thread, the two variants in turn. Run it alone. `examples/acceptance_179.py`
//! judges the output of both.

// `next_up` and `next_down` are newer than the minimum version of the crate.
#![allow(clippy::incompatible_msrv)]

use mxpfit::{Complex, Espira, EspiraVariant, Grid, Scalar};
use std::f64::consts::PI;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;
type C64 = Complex<f64>;
type C32 = Complex<f32>;

/// The name, whether the fast variants are used, and the seed of the moves.
struct Method {
    name: &'static str,
    fast: bool,
    seed: u64,
}

const fn method(name: &'static str, fast: bool, seed: u64) -> Method {
    Method { name, fast, seed }
}

const METHODS: [Method; 3] = [
    method("plain", false, 1),
    // The baseline once more with other moves: how much the quantiles of a set
    // of trials vary by themselves.
    method("plain-again", false, 2),
    method("fast", true, 1),
];

/// The names of the plain variants, each with the plain and the fast one.
const VARIANTS: [(&str, [EspiraVariant; 2]); 2] = [
    ("I", [EspiraVariant::I, EspiraVariant::FastI]),
    ("II", [EspiraVariant::II, EspiraVariant::FastII]),
];

/// The uniform generator SplitMix64.
struct SplitMix64(u64);

impl SplitMix64 {
    fn bits(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    /// The next number in `[0, 1)`.
    fn uniform(&mut self) -> f64 {
        (self.bits() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn within(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.uniform()
    }
    /// The next number of a standard normal distribution.
    fn normal(&mut self) -> f64 {
        let radius = (-2.0 * (1.0 - self.uniform()).ln()).sqrt();
        radius * (2.0 * PI * self.uniform()).cos()
    }
}

/// Samples in double precision; for a real scalar the real parts are taken.
struct Case {
    group: &'static str,
    name: String,
    delta: f64,
    samples: Vec<C64>,
    max_terms: usize,
    /// The standard deviation of the noise of a trial, relative to the largest
    /// sample; without noise the samples are moved by a unit in the last place.
    noise: f64,
}

/// The factor `e^{2 pi i 0.37 k / N}`, by which a real function becomes complex
/// without the symmetry of its DFT.
fn modulation(k: usize, n: usize) -> C64 {
    C64::from_polar(1.0, 2.0 * PI * 0.37 * k as f64 / n as f64)
}

/// `n` samples of `sum a rho^k e^{i phi k}`; the real case takes the real part.
fn modes(n: usize, modes: &[(f64, f64, f64)]) -> Vec<C64> {
    let term = |k: f64, &(rho, phi, a): &(f64, f64, f64)| {
        C64::from_polar(a * f64::powf(rho, k), (phi * k) % (2.0 * PI))
    };
    (0..n)
        .map(|k| modes.iter().map(|mode| term(k as f64, mode)).sum())
        .collect()
}

fn cases(complex: bool) -> Vec<Case> {
    let mut out = Vec::new();
    let mut function = |name: &str, n: usize, delta: f64, m, f: &dyn Fn(f64) -> C64, turn: bool| {
        let samples = (0..n).map(|k| {
            let y = f(k as f64 * delta);
            if complex && turn {
                y * modulation(k, n)
            } else {
                y
            }
        });
        out.push(Case {
            group: "functions",
            name: name.into(),
            delta,
            samples: samples.collect(),
            max_terms: m,
            noise: 0.0,
        });
    };
    let real = |x: f64| C64::new(x, 0.0);
    let sinc = |x: f64| real(if x == 0.0 { 1.0 } else { x.sin() / x });
    function(
        "1/(1+x)",
        120,
        1.0 / 120.0,
        12,
        &|x| real(1.0 / (1.0 + x)),
        true,
    );
    let bessel = |x: f64| real(libm::j0(100.0 * PI * x));
    function("J0(100 pi x)", 1030, 1.0 / 1030.0, 48, &bessel, true);
    function("sinc", 1024, 1.0 / 16.0, 48, &sinc, true);
    if complex {
        function(
            "sinc, zero imaginary part",
            1024,
            1.0 / 16.0,
            48,
            &sinc,
            false,
        );
    }
    let gaussian = |x: f64| real(x * x * (-x * x / 2.0).exp());
    function("x^2 exp(-x^2/2)", 256, 20.0 / 256.0, 32, &gaussian, true);
    let hankel = |x: f64| C64::new(libm::j0(1.0 + x), libm::y0(1.0 + x));
    function("H0(1+x)", 1024, 1.0 / 16.0, 32, &hankel, false);
    let chirp = |x: f64| C64::from_polar((-(x - 4.0) * (x - 4.0) / 2.0).exp(), 1.3 * x);
    function("complex Gaussian", 256, 12.0 / 256.0, 32, &chirp, false);
    let dirichlet = |x: f64| {
        real(if x == 0.0 {
            1.0
        } else {
            (101.0 * PI * x).sin() / (101.0 * (PI * x).sin())
        })
    };
    function("Dirichlet kernel", 2000, 1.0 / 2000.0, 60, &dirichlet, true);

    let mut sum = |group, name: &str, n: usize, m, noise, list: &[(f64, f64, f64)]| {
        out.push(Case {
            group,
            name: name.into(),
            delta: 1.0,
            samples: modes(n, list),
            max_terms: m,
            noise,
        });
    };
    let four = [
        (0.998, 0.21, 1.0),
        (0.999, 0.25, 0.7),
        (0.995, 1.1, 1.5),
        (1.0, 2.4, 0.4),
    ];
    let three = [(0.95, 0.0, 1.0), (0.99, 0.4, 1.0), (1.0, 1.3, 0.6)];
    for noise in [1e-2, 1e-3, 1e-5] {
        sum(
            "noise",
            &format!("four pairs, noise {noise:.0e}"),
            1024,
            40,
            noise,
            &four,
        );
        sum(
            "noise",
            &format!("three modes, noise {noise:.0e}"),
            1024,
            40,
            noise,
            &three,
        );
    }
    let bin = |n: usize, k: f64| 2.0 * PI * k / n as f64;
    for gap in [1e-2, 1e-4, 1e-6] {
        let list = [
            (0.999, 0.5, 1.0),
            (0.999, 0.5 + gap, -0.9),
            (0.99 - gap, 1.5, 1.0),
            (0.99, 1.5, 0.8),
        ];
        sum(
            "close roots",
            &format!("gap {gap:.0e}"),
            1000,
            30,
            0.0,
            &list,
        );
    }
    for off in [0.0, 1e-10, 1e-6, 1e-3] {
        let list = [17.0, 18.0, 90.0, 201.0, 333.0].map(|k| (1.0, bin(1000, k + off), 1.0 / k));
        sum(
            "peaks",
            &format!("off a frequency by {off:.0e}"),
            1000,
            30,
            0.0,
            &list,
        );
    }
    let mut list = [17.0, 60.0, 201.0]
        .map(|k| (1.0, bin(1000, k), 1.0))
        .to_vec();
    list.extend([(0.99, 0.7, 1e-3), (0.97, 1.9, 1e-5)]);
    sum(
        "peaks",
        "on frequencies, over a decay",
        1000,
        30,
        0.0,
        &list,
    );
    for (name, step, count) in [("1e-1", 0.1, 14), ("1e-3", 1e-3, 5)] {
        let list: Vec<_> = (0..count)
            .map(|j| {
                let j = j as f64;
                let rho = 0.999 - 0.004 * j;
                (rho, 0.1 + (1.37 * j) % 2.9, f64::powf(step, j))
            })
            .collect();
        sum(
            "amplitudes",
            &format!("{count} terms, each {name} of the last"),
            1024,
            40,
            0.0,
            &list,
        );
    }
    for seed in 0..200 {
        let mut rng = SplitMix64(1000 + seed);
        let n = f64::powf(2.0, rng.within(6.0, 10.0)) as usize;
        let count = 2 + (rng.uniform() * 14.0) as usize;
        let list: Vec<_> = (0..count)
            .map(|_| {
                // The decay over the grid, from almost none to complete.
                let decay = f64::powf(10.0, rng.within(-3.0, 1.5)) / n as f64;
                let sign = if rng.uniform() < 0.5 { -1.0 } else { 1.0 };
                let size = f64::powf(10.0, rng.within(-4.0, 0.0));
                ((-decay).exp(), rng.within(0.0, PI), sign * size)
            })
            .collect();
        let m = 30.min((n - 2) / 2);
        sum("random sums", &format!("seed {seed}"), n, m, 0.0, &list);
    }
    out
}

struct Out {
    residual: f64,
    points: usize,
    terms: usize,
}

trait Run: Copy + Send + Sync + 'static {
    const EPS: &'static [f64];
    const U: f64;
    const COMPLEX: bool;
    fn round(x: C64) -> Self;
    fn moved(self, rng: &mut SplitMix64) -> Self;
    fn fit(x: &[Self], delta: f64, eps: f64, m: usize, v: EspiraVariant) -> Option<Out>;
}
macro_rules! moved {
    ($x:expr, $rng:expr) => {
        if $rng.uniform() < 0.5 {
            $x.next_up()
        } else {
            $x.next_down()
        }
    };
}
macro_rules! run {
    ($t:ty, $r:ty, $complex:expr, $eps:expr, |$z:ident| $round:expr, |$x:ident, $rng:ident| $moved:expr) => {
        impl Run for $t {
            const EPS: &'static [f64] = &$eps;
            const U: f64 = <$r>::EPSILON as f64;
            const COMPLEX: bool = $complex;
            fn round($z: C64) -> Self {
                $round
            }
            fn moved(self, $rng: &mut SplitMix64) -> Self {
                let $x = self;
                $moved
            }
            fn fit(x: &[Self], delta: f64, eps: f64, m: usize, v: EspiraVariant) -> Option<Out> {
                let mut solver = Espira::<$t>::new(x.len(), m, v).unwrap();
                let grid = Grid {
                    x0: 0.0,
                    delta: delta as $r,
                };
                let terms = solver.fit(x, grid, eps as $r).ok()?.as_ref().len();
                let info = solver.last_fit().unwrap();
                Some(Out {
                    residual: info.residual,
                    points: info.support_points,
                    terms,
                })
            }
        }
    };
}
const EPS64: [f64; 4] = [1e-4, 1e-8, 1e-12, 1e-17];
const EPS32: [f64; 4] = [1e-2, 1e-3, 1e-4, 1e-9];
run!(f64, f64, false, EPS64, |z| z.re, |x, r| moved!(x, r));
run!(f32, f32, false, EPS32, |z| z.re as f32, |x, r| moved!(x, r));
run!(C64, f64, true, EPS64, |z| z, |x, r| C64::new(
    moved!(x.re, r),
    moved!(x.im, r)
));
run!(
    C32,
    f32,
    true,
    EPS32,
    |z| C32::new(z.re as f32, z.im as f32),
    |x, r| C32::new(moved!(x.re, r), moved!(x.im, r))
);

/// The samples of a trial.
fn samples<T: Run>(case: &Case, trial: usize, seed: u64) -> Vec<T> {
    let mut rng = SplitMix64(seed * 1_000_003 + trial as u64);
    if case.noise > 0.0 {
        // The first set of the second seed is not that of the first.
        let part = |z: &C64| if T::COMPLEX { z.norm() } else { z.re.abs() };
        let size = case.noise * case.samples.iter().map(part).fold(0.0, f64::max);
        let noisy = |z: &C64| z + C64::new(size * rng.normal(), size * rng.normal());
        return case.samples.iter().map(noisy).map(T::round).collect();
    }
    let rounded = case.samples.iter().map(|&z| T::round(z));
    if trial == 0 {
        return rounded.collect();
    }
    rounded.map(|x| x.moved(&mut rng)).collect()
}

/// `f` for `0..count`, on all processors, in order.
fn parallel<O: Send>(count: usize, f: impl Fn(usize) -> O + Sync) -> Vec<O> {
    let next = AtomicUsize::new(0);
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut out: Vec<(usize, O)> = std::thread::scope(|scope| {
        let work = || {
            let mut part = Vec::new();
            loop {
                let i = next.fetch_add(1, Relaxed);
                if i >= count {
                    return part;
                }
                part.push((i, f(i)));
            }
        };
        let handles: Vec<_> = (0..threads).map(|_| scope.spawn(work)).collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect()
    });
    out.sort_by_key(|x| x.0);
    out.into_iter().map(|x| x.1).collect()
}

fn quantile(x: &[f64], p: f64) -> f64 {
    let at = (p * (x.len() as f64 - 1.0)).round() as usize;
    x.get(at).copied().unwrap_or(f64::NAN)
}

/// The trials of a random sum. The 90th percentile of 20 trials is too coarse
/// to be judged, so there are half as many as for the other cases.
fn random_trials(trials: usize) -> usize {
    trials.div_ceil(2)
}

fn fits<T: Run>(ty: &str, trials: usize, only: &[String]) {
    let mut cases = cases(T::COMPLEX);
    cases.retain(|c| only.is_empty() || only.contains(&c.name));
    println!(
        "type\tvariant\tgroup\tcase\teps\tmethod\ttrials\tfailed\tpoints\tterms\tmedian\tp90\tmax"
    );
    for method in &METHODS {
        let cells = cases.len() * T::EPS.len() * 2;
        // The trials of one cell are spread over the threads.
        let outs = parallel(cells * trials, |i| {
            let (cell, trial) = (i / trials, i % trials);
            let case = &cases[cell / (2 * T::EPS.len())];
            if only.is_empty() && case.group == "random sums" && trial >= random_trials(trials) {
                return None;
            }
            let eps = T::EPS[cell / 2 % T::EPS.len()];
            let x = samples::<T>(case, trial, method.seed);
            let variant = VARIANTS[cell % 2].1[usize::from(method.fast)];
            let out = T::fit(&x, case.delta, eps, case.max_terms, variant);
            Some(out.map(|o| {
                (
                    o.residual / eps.max(100.0 * T::U),
                    o.points as f64,
                    o.terms as f64,
                )
            }))
        });
        for (cell, outs) in outs.chunks(trials).enumerate() {
            let case = &cases[cell / (2 * T::EPS.len())];
            let run: Vec<_> = outs.iter().flatten().collect();
            let done: Vec<_> = run.iter().filter_map(|o| o.as_ref()).collect();
            let sorted = |f: fn(&(f64, f64, f64)) -> f64| {
                let mut x: Vec<f64> = done.iter().map(|o| f(o)).collect();
                x.sort_by(f64::total_cmp);
                x
            };
            let (ratio, points, terms) = (sorted(|o| o.0), sorted(|o| o.1), sorted(|o| o.2));
            println!(
                "{ty}\t{}\t{}\t{}\t{:.0e}\t{}\t{}\t{}\t{}\t{}\t{:.3e}\t{:.3e}\t{:.3e}",
                VARIANTS[cell % 2].0,
                case.group,
                case.name,
                T::EPS[cell / 2 % T::EPS.len()],
                method.name,
                run.len(),
                run.len() - done.len(),
                quantile(&points, 0.5),
                quantile(&terms, 0.5),
                quantile(&ratio, 0.5),
                quantile(&ratio, 0.9),
                quantile(&ratio, 1.0)
            );
        }
    }
}

/// Times the fits of `x` by the plain and by the fast variants, in turn.
fn time_one<T: Scalar<Real = f64>>(
    set: &str,
    ty: &str,
    name: &str,
    x: &[T],
    delta: f64,
    m: usize,
    eps: f64,
) {
    let grid = Grid { x0: 0.0, delta };
    for (variant, pair) in VARIANTS {
        let mut solvers = pair.map(|v| Espira::<T>::new(x.len(), m, v).unwrap());
        let mut times = [vec![], vec![]];
        let begin = Instant::now();
        while times[0].len() < 5 || begin.elapsed().as_millis() < 300 {
            for (solver, times) in solvers.iter_mut().zip(&mut times) {
                let start = Instant::now();
                let sum = solver.fit(x, grid, eps);
                times.push(start.elapsed().as_secs_f64() * 1e3);
                sum.unwrap();
            }
        }
        let [plain, fast] = times.map(|mut t| {
            t.sort_by(f64::total_cmp);
            t[t.len() / 2]
        });
        let [a, b] = solvers.map(|s| s.last_fit().unwrap().support_points);
        println!(
            "{set}\t{ty}\t{name}\t{}\t{variant}\t{plain:.5}\t{fast:.5}\t{a}\t{b}",
            x.len()
        );
    }
}

/// The samples of `examples/time_cache.rs` in issue #174, the source of the
/// factor 2.8 in issue #164.
fn time_174() {
    let real =
        |n: usize, f: &dyn Fn(f64) -> f64| -> Vec<f64> { (0..n).map(|k| f(k as f64)).collect() };
    let sinc = |x: f64| if x == 0.0 { 1.0 } else { x.sin() / x };
    let noise = |n: usize| {
        let mut s = 1u64;
        let mut uniform = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        let clean =
            |k: f64| (-1e-3 * k).exp() * (0.3 * k).cos() + (-2e-3 * k).exp() * (1.1 * k).cos();
        (0..n)
            .map(|k| clean(k as f64) + 6e-3 * uniform())
            .collect::<Vec<f64>>()
    };
    let list = [
        (
            "1/(1+x) N=120",
            real(120, &|k| 1.0 / (1.0 + k / 120.0)),
            12,
            1e-10,
        ),
        ("sinc N=1024", real(1024, &|k| sinc(k / 16.0)), 40, 1e-10),
        (
            "bessel N=4096",
            real(4096, &|k| libm::j0(100.0 * PI * k / 4096.0)),
            40,
            1e-10,
        ),
        ("noise N=1024 M=20", noise(1024), 20, 1e-5),
        ("noise N=1024 M=60", noise(1024), 60, 1e-5),
        ("noise N=4096 M=20", noise(4096), 20, 1e-5),
        ("noise N=4096 M=60", noise(4096), 60, 1e-5),
    ];
    for (name, x, m, eps) in &list {
        time_one("174", "f64", name, x, 1.0, *m, *eps);
    }
    for (name, x, m, eps) in &list {
        let turned = x.iter().enumerate();
        let x: Vec<C64> = turned
            .map(|(k, &x)| C64::from(x) * C64::from_polar(1.0, 0.013 * k as f64))
            .collect();
        time_one("174", "c64", name, &x, 1.0, *m, *eps);
    }
}

/// The samples of the part `timing` of `examples/proto_fast_espira.rs`, there
/// for ESPIRA-I only.
fn time_proto() {
    for case in cases(false).iter().filter(|c| c.group == "functions") {
        let (name, m) = (&case.name, case.max_terms);
        if ["H0(1+x)", "complex Gaussian"].contains(&name.as_str()) {
            time_one("proto", "c64", name, &case.samples, case.delta, m, 1e-10);
        } else {
            let x: Vec<f64> = case.samples.iter().map(|z| z.re).collect();
            time_one("proto", "f64", name, &x, case.delta, m, 1e-10);
        }
    }
    let delta = 1.0 / 4096.0;
    let x: Vec<f64> = (0..4096)
        .map(|k| libm::j0(100.0 * PI * k as f64 / 4096.0))
        .collect();
    time_one("proto", "f64", "J0(100 pi x)", &x, delta, 60, 1e-10);
    let x: Vec<C64> = x.iter().map(|&x| C64::from(x)).collect();
    time_one("proto", "c64", "J0(100 pi x)", &x, delta, 60, 1e-10);
    let four = [
        (0.998, 0.21, 1.0),
        (0.999, 0.25, 0.7),
        (0.995, 1.1, 1.5),
        (1.0, 2.4, 0.4),
    ];
    let mut rng = SplitMix64(1);
    let noisy = modes(4096, &four).into_iter();
    let x: Vec<f64> = noisy.map(|z| z.re + 3e-3 * rng.normal()).collect();
    time_one("proto", "f64", "four pairs, noise", &x, 1.0, 60, 1e-5);
}

fn time() {
    println!("set\ttype\tcase\tn\tvariant\tplain\tfast\tplain points\tfast points");
    time_174();
    time_proto();
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let (ty, rest) = match args.as_slice() {
        ["time"] => return time(),
        ["fits", ty, rest @ ..] => (*ty, rest),
        _ => panic!("time, or fits with a type"),
    };
    let trials = rest.first().map_or(100, |s| s.parse().unwrap());
    let only: Vec<String> = rest.iter().skip(1).map(|s| s.to_string()).collect();
    match ty {
        "f32" => fits::<f32>(ty, trials, &only),
        "f64" => fits::<f64>(ty, trials, &only),
        "c32" => fits::<C32>(ty, trials, &only),
        "c64" => fits::<C64>(ty, trials, &only),
        _ => panic!("f32, f64, c32 or c64"),
    }
}
