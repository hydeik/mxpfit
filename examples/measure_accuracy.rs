//! Measurement for issues #169 and #175: the accuracy of the selections of
//! ESPIRA by a QR factorization, next to a new singular value decomposition in
//! every step. `chosen` is the form of the updated QR taken in #172, `updated`
//! that of #164 without the repair.
//! Not to be merged.
//!
//! ```text
//! cargo run --release --example measure_accuracy -- <steps|fits> <f32|f64|c32|c64> [trials [cases]] > out.tsv
//! ```
//!
//! `trace <type> <case>` prints the steps of the chosen updated QR for one case.
//! `steps` checks every step against an accurate reference (`src/measure.rs`),
//! `fits` compares whole fits. The trials move the samples by one unit in the
//! last place, but for the first, or draw new noise. All methods see the same
//! samples. A further method is a row of `METHODS`, and a branch in
//! `SupportPoints::prepare` if it is a new factorization.
//! `examples/check_updated_qr.py` judges the output by the criterion of #172.

use mxpfit::qr_update as q;
use mxpfit::{Complex, Espira, EspiraVariant, Grid};
use std::f64::consts::PI;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
type C64 = Complex<f64>;
type C32 = Complex<f32>;

/// The name, the factorization (`qr_update::MODE`), whether the updated QR has
/// the storage and the repair chosen in #172, whether the Cauchy columns
/// are kept, the precision (0: that of the samples, 1: the selection in double
/// precision, 2: the roots as well), and the seed of the moves.
struct Method {
    name: &'static str,
    mode: u32,
    repair: u32,
    cache: u32,
    wide: u32,
    seed: u64,
}

const fn method(
    name: &'static str,
    factor: (u32, u32),
    cache: u32,
    wide: u32,
    seed: u64,
) -> Method {
    Method {
        name,
        mode: factor.0,
        repair: factor.1,
        cache,
        wide,
        seed,
    }
}

const SVD: (u32, u32) = (0, 0);
const FRESH: (u32, u32) = (1, 0);
const UPDATED: (u32, u32) = (2, 0);
const CHOSEN: (u32, u32) = (2, 1);

const METHODS: [Method; 10] = [
    method("svd", SVD, 0, 0, 1),
    // The baseline once more with other moves: how much the quantiles of a set
    // of trials vary by themselves.
    method("svd-again", SVD, 0, 0, 2),
    method("fresh", FRESH, 0, 0, 1),
    // For `steps` only: the breakdown must show for this one, or the check
    // would miss it.
    method("updated", UPDATED, 0, 0, 1),
    method("chosen", CHOSEN, 1, 0, 1),
    method("chosen, no cache", CHOSEN, 0, 0, 1),
    method("svd/roots64", SVD, 0, 2, 1),
    method("fresh/roots64", FRESH, 0, 2, 1),
    method("chosen/roots64", CHOSEN, 1, 2, 1),
    method("chosen/roots64, no cache", CHOSEN, 0, 2, 1),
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
    stats: q::Stats,
}

trait Run: Copy + Send + Sync + 'static {
    const EPS: &'static [f64];
    const U: f64;
    const COMPLEX: bool;
    const SINGLE: bool;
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
            const SINGLE: bool = size_of::<$r>() == 4;
            fn round($z: C64) -> Self {
                $round
            }
            fn moved(self, $rng: &mut SplitMix64) -> Self {
                let $x = self;
                $moved
            }
            fn fit(x: &[Self], delta: f64, eps: f64, m: usize, v: EspiraVariant) -> Option<Out> {
                let mut solver = Espira::<$t>::new(x.len(), m, v).unwrap();
                q::take();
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
                    stats: q::take(),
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

fn set(method: &Method, trace: u32) {
    q::MODE.store(method.mode, Relaxed);
    // The computed Q^H v in K, and a rebuild when the lower bound of the
    // smallest eigenvalue falls below 1e-2.
    q::STORE.store(method.repair, Relaxed);
    q::TRIGGER.store(method.repair, Relaxed);
    q::REPAIR.store(0, Relaxed);
    q::THRESHOLD.store(2, Relaxed);
    q::CACHE.store(method.cache, Relaxed);
    q::WIDE.store(method.wide, Relaxed);
    q::TRACE.store(trace, Relaxed);
}

/// Every step of the selections to the smallest `eps`, which pass through the
/// steps of the larger ones.
fn steps<T: Run>(ty: &str, trials: usize) {
    let cases = cases(T::COMPLEX);
    println!("type\tgroup\tcase\tmethod\tsteps\trebuilds\tfailed\tquantity\tmedian\tp99\tmax\tmin");
    for method in METHODS.iter().filter(|m| m.wide == 0 && m.seed == 1) {
        set(method, 2);
        let outs = parallel(cases.len() * trials, |i| {
            let case = &cases[i / trials];
            // A random sum stands for a trial itself.
            if case.group == "random sums" && i % trials > 0 {
                return None;
            }
            let x = samples::<T>(case, i % trials, 1);
            Some(T::fit(
                &x,
                case.delta,
                1e-17,
                case.max_terms,
                EspiraVariant::I,
            ))
        });
        for (case, outs) in cases.iter().zip(outs.chunks(trials)) {
            let run: Vec<_> = outs.iter().flatten().collect();
            let done: Vec<&q::Stats> = run
                .iter()
                .filter_map(|o| Some(&o.as_ref()?.stats))
                .collect();
            let count: usize = done.iter().map(|s| s.steps).sum();
            let rebuilds: usize = done.iter().map(|s| s.rebuilds).sum();
            let failed = run.len() - done.len();
            type Part = fn(&q::Stats) -> Vec<f64>;
            fn excess(s: &q::Stats, large: bool) -> Vec<f64> {
                let both = s.excesses.iter().zip(&s.large);
                both.filter(|x| *x.1 == large).map(|x| *x.0).collect()
            }
            let parts: [(&str, Part); 5] = [
                ("excess", |s| excess(s, false)),
                ("excess, large", |s| excess(s, true)),
                ("values", |s| s.values.clone()),
                ("loss", |s| s.losses.clone()),
                ("gram", |s| s.gram.clone()),
            ];
            for (name, part) in parts {
                let mut x: Vec<f64> = done.iter().flat_map(|s| part(s)).collect();
                if x.is_empty() {
                    continue;
                }
                x.sort_by(f64::total_cmp);
                println!(
                    "{ty}\t{}\t{}\t{}\t{count}\t{rebuilds}\t{failed}\t{name}\t{:.3e}\t{:.3e}\t{:.3e}\t{:.3e}",
                    case.group,
                    case.name,
                    method.name,
                    quantile(&x, 0.5),
                    quantile(&x, 0.99),
                    quantile(&x, 1.0),
                    quantile(&x, 0.0)
                );
            }
        }
    }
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
    let variants = [("I", EspiraVariant::I), ("II", EspiraVariant::II)];
    for method in METHODS
        .iter()
        .filter(|m| (T::SINGLE || m.wide == 0) && m.name != "updated")
    {
        set(method, 0);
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
            let out = T::fit(&x, case.delta, eps, case.max_terms, variants[cell % 2].1);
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
                variants[cell % 2].0,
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

/// Every step of the updated QR for the cases with `name`, trial by trial.
fn trace<T: Run>(ty: &str, name: &str, trials: usize) {
    set(METHODS.iter().find(|m| m.name == "chosen").unwrap(), 2);
    println!("type\tcase\ttrial\tpoints\trebuilds\tstep\texcess\tvalues\tloss");
    for case in cases(T::COMPLEX).iter().filter(|c| c.name == name) {
        for trial in 0..trials {
            let x = samples::<T>(case, trial, 1);
            let Some(out) = T::fit(&x, case.delta, 1e-17, case.max_terms, EspiraVariant::I) else {
                continue;
            };
            // For real samples a step can have two excesses, so the largest
            // of the trial is given instead.
            let s = &out.stats;
            let largest = s.excesses.iter().copied().fold(0.0, f64::max);
            for (i, value) in s.values.iter().enumerate() {
                let excess = if T::COMPLEX { s.excesses[i] } else { largest };
                let loss = s.losses.get(i).copied().unwrap_or(f64::NAN);
                println!(
                    "{ty}\t{name}\t{trial}\t{}\t{}\t{}\t{excess:.2e}\t{value:.2e}\t{loss:.2e}",
                    out.points,
                    s.rebuilds,
                    i + 1
                );
            }
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let what = args.first().map_or("", |s| s.as_str());
    let ty = args.get(1).map_or("", |s| s.as_str());
    let trials = |default| args.get(2).map_or(default, |s| s.parse().unwrap());
    macro_rules! go {
        ($t:ty) => {
            match what {
                "steps" => steps::<$t>(ty, trials(5)),
                "fits" => fits::<$t>(ty, trials(100), args.get(3..).unwrap_or(&[])),
                "trace" => trace::<$t>(ty, &args[2], 5),
                _ => panic!("steps, fits or trace"),
            }
        };
    }
    match ty {
        "f32" => go!(f32),
        "f64" => go!(f64),
        "c32" => go!(C32),
        "c64" => go!(C64),
        _ => panic!("f32, f64, c32 or c64"),
    }
}
