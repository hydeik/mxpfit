//! The measurement of "Acceptance" of issue #166: `FastII` of `baseline`, the
//! commit before the reduced pencil, against `FastII` of `candidate`, the
//! working tree. `run.sh` builds both into this program. Not to be merged.
//!
//! The cases, the moves of the samples and the set `174` are those of
//! `examples/pencil_166.rs` on `measure/166-reduced-pencil`. New is the group
//! "few samples", for fits with `3 m <= N < 4 m` for `m` support points.
//!
//! run.sh fits <f64|c64|f32|c32> [trials [cases]]
//! run.sh time

// `next_up` and `next_down` are newer than the minimum version of the crate.
#![allow(clippy::incompatible_msrv)]

use candidate::Complex;
use std::f64::consts::PI;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;
type C64 = Complex<f64>;
type C32 = Complex<f32>;

/// The versions of the library.
#[derive(Clone, Copy)]
enum Version {
    Baseline,
    Candidate,
}

/// The name, the version and the seed of the moves. `master-again` shows how
/// much the quantiles vary without a change of the code.
const METHODS: [(&str, Version, u64); 3] = [
    ("master", Version::Baseline, 1),
    ("master-again", Version::Baseline, 2),
    ("new", Version::Candidate, 1),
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
    few_samples(complex, &mut out);
    out
}

/// Cases with 3 to 4 samples for each support point. How many support points
/// a fit takes depends on `eps`, so not every fit is of this kind.
fn few_samples(complex: bool, out: &mut Vec<Case>) {
    let mut add = |name: String, samples: Vec<C64>, max_terms, noise| {
        out.push(Case {
            group: "few samples",
            name,
            delta: 1.0,
            samples,
            max_terms,
            noise,
        });
    };
    // The functions on their interval, with fewer samples.
    let dirichlet = |x: f64| {
        if x == 0.0 {
            1.0
        } else {
            (101.0 * PI * x).sin() / (101.0 * (PI * x).sin())
        }
    };
    let functions: [(&str, f64, &[usize], &dyn Fn(f64) -> f64); 4] = [
        ("Dirichlet kernel", 1.0, &[150, 168, 186], &dirichlet),
        ("J0(100 pi x)", 1.0, &[110, 125], &|x| {
            libm::j0(100.0 * PI * x)
        }),
        ("sinc", 64.0, &[60, 72, 84], &|x| {
            if x == 0.0 { 1.0 } else { x.sin() / x }
        }),
        ("x^2 exp(-x^2/2)", 20.0, &[40, 50, 60], &|x| {
            x * x * (-x * x / 2.0).exp()
        }),
    ];
    for (name, length, sizes, f) in functions {
        for &n in sizes {
            let value = |k: usize| f(length * k as f64 / n as f64);
            let turn = |k| {
                if complex {
                    modulation(k, n)
                } else {
                    C64::from(1.0)
                }
            };
            let samples = (0..n).map(|k| turn(k) * value(k)).collect();
            add(format!("{name} N={n}"), samples, 60.min((n - 2) / 2), 0.0);
        }
    }
    // Noise, for which the selection takes the most support points it may.
    for m in [8, 20, 40] {
        for ratio in [3.1, 3.5, 3.9] {
            let points = if complex { m + 1 } else { m + 2 };
            let n = (ratio * points as f64).ceil() as usize;
            let samples = modes(n, &[(0.99, 0.4, 1.0)]);
            add(format!("noise M={m} N/m={ratio}"), samples, m, 1e-1);
        }
    }
    for seed in 0..100 {
        let mut rng = SplitMix64(5000 + seed);
        let count = 2 + (rng.uniform() * 14.0) as usize;
        let points = if complex { count + 1 } else { 2 * count + 1 };
        let n = (rng.within(3.0, 4.0) * points as f64).ceil() as usize;
        let list: Vec<_> = (0..count)
            .map(|_| {
                let decay = f64::powf(10.0, rng.within(-3.0, 0.5)) / n as f64;
                let sign = if rng.uniform() < 0.5 { -1.0 } else { 1.0 };
                let size = f64::powf(10.0, rng.within(-2.0, 0.0));
                ((-decay).exp(), rng.within(0.0, PI), sign * size)
            })
            .collect();
        let m = 30.min((n - 2) / 2);
        add(format!("few, seed {seed}"), modes(n, &list), m, 0.0);
    }
}

#[derive(Clone)]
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
    fn fit(x: &[Self], delta: f64, eps: f64, m: usize, version: Version) -> Option<Out>;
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
macro_rules! fit {
    ($lib:ident, $t:ty, $r:ty, $x:expr, $delta:expr, $eps:expr, $m:expr) => {{
        let variant = $lib::EspiraVariant::FastII;
        let mut solver = $lib::Espira::<$t>::new($x.len(), $m, variant).unwrap();
        let grid = $lib::Grid {
            x0: 0.0,
            delta: $delta as $r,
        };
        let terms = solver.fit($x, grid, $eps as $r).ok()?.as_ref().len();
        let info = solver.last_fit().unwrap();
        Some(Out {
            residual: info.residual,
            points: info.support_points,
            terms,
        })
    }};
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
            fn fit(x: &[Self], delta: f64, eps: f64, m: usize, version: Version) -> Option<Out> {
                match version {
                    Version::Baseline => fit!(baseline, $t, $r, x, delta, eps, m),
                    Version::Candidate => fit!(candidate, $t, $r, x, delta, eps, m),
                }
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

/// Prints a line for each cell and method. A fit that fails counts as one
/// with an infinite residual. `between` is the number of fits with
/// `3 m <= N < 4 m`, `full` that with `N < 3 m`, where the pencil is not
/// reduced, and `other_points` that with another number of support points than
/// the first method has for the same samples.
fn fits<T: Run>(ty: &str, trials: usize, only: &[String]) {
    let mut cases = cases(T::COMPLEX);
    cases.retain(|c| only.is_empty() || only.contains(&c.name));
    println!(
        "type\tgroup\tcase\tn\teps\tmethod\ttrials\tfailed\tbetween\tfull\tother_points\tpoints\tterms\tmedian\tp90\tmax"
    );
    let mut first: Vec<Option<Option<Out>>> = Vec::new();
    for (name, version, seed) in METHODS {
        let cells = cases.len() * T::EPS.len();
        // The trials of one cell are spread over the threads.
        let outs = parallel(cells * trials, |i| {
            let (cell, trial) = (i / trials, i % trials);
            let case = &cases[cell / T::EPS.len()];
            let random = case.group == "random sums" || case.name.starts_with("few, seed");
            if only.is_empty() && random && trial >= random_trials(trials) {
                return None;
            }
            let eps = T::EPS[cell % T::EPS.len()];
            let x = samples::<T>(case, trial, seed);
            Some(T::fit(&x, case.delta, eps, case.max_terms, version))
        });
        if first.is_empty() {
            first = outs.clone();
        }
        for (cell, (outs, first)) in outs.chunks(trials).zip(first.chunks(trials)).enumerate() {
            let case = &cases[cell / T::EPS.len()];
            let eps = T::EPS[cell % T::EPS.len()];
            let n = case.samples.len();
            let run: Vec<_> = outs.iter().flatten().collect();
            let done: Vec<_> = run.iter().filter_map(|o| o.as_ref()).collect();
            let count = |f: &dyn Fn(usize) -> bool| done.iter().filter(|o| f(o.points)).count();
            let other = outs.iter().flatten().zip(first.iter().flatten());
            let points_of = |o: &Option<Out>| o.as_ref().map(|o| o.points);
            let other = other.filter(|(a, b)| points_of(a) != points_of(b)).count();
            let sorted = |mut x: Vec<f64>| {
                x.sort_by(f64::total_cmp);
                x
            };
            let ratio = |o: &&Option<Out>| {
                let residual = o.as_ref().map_or(f64::INFINITY, |o| o.residual);
                residual / eps.max(100.0 * T::U)
            };
            let ratio = sorted(run.iter().map(ratio).collect());
            let points = sorted(done.iter().map(|o| o.points as f64).collect());
            let terms = sorted(done.iter().map(|o| o.terms as f64).collect());
            println!(
                "{ty}\t{}\t{}\t{n}\t{eps:.0e}\t{name}\t{}\t{}\t{}\t{}\t{other}\t{}\t{}\t{:.6e}\t{:.6e}\t{:.6e}",
                case.group,
                case.name,
                run.len(),
                run.len() - done.len(),
                count(&|m| 3 * m <= n && n < 4 * m),
                count(&|m| n < 3 * m),
                quantile(&points, 0.5),
                quantile(&terms, 0.5),
                quantile(&ratio, 0.5),
                quantile(&ratio, 0.9),
                quantile(&ratio, 1.0)
            );
        }
    }
}

/// Times the fits of `x` by the two versions in turn, and by a second solver of
/// the baseline, whose times show the uncertainty. The order within a round
/// changes from round to round.
macro_rules! time_one {
    ($set:expr, $ty:expr, $name:expr, $x:expr, $delta:expr, $m:expr, $eps:expr) => {{
        let (x, delta, m, eps) = ($x, $delta, $m, $eps);
        let mut old = solver!(baseline, x, delta, m, eps);
        let mut again = solver!(baseline, x, delta, m, eps);
        let mut new = solver!(candidate, x, delta, m, eps);
        let solvers: [&mut dyn FnMut() -> usize; 3] = [&mut old, &mut again, &mut new];
        time_rounds($set, $ty, $name, x.len(), solvers);
    }};
}
macro_rules! solver {
    ($lib:ident, $x:ident, $delta:ident, $m:ident, $eps:ident) => {{
        let variant = $lib::EspiraVariant::FastII;
        let mut solver = $lib::Espira::new($x.len(), $m, variant).unwrap();
        let grid = $lib::Grid {
            x0: 0.0,
            delta: $delta,
        };
        move || {
            std::hint::black_box(solver.fit($x, grid, $eps).unwrap());
            solver.last_fit().unwrap().support_points
        }
    }};
}

fn time_rounds(
    set: &str,
    ty: &str,
    name: &str,
    n: usize,
    mut solvers: [&mut dyn FnMut() -> usize; 3],
) {
    let points = [0, 1, 2].map(|i| solvers[i]());
    let mut times = [vec![], vec![], vec![]];
    let begin = Instant::now();
    let mut round = 0;
    while round < 12 || begin.elapsed().as_millis() < 500 {
        for place in 0..3 {
            // All six orders in turn.
            let i = if round % 2 == 0 { place } else { 2 - place };
            let i = (i + round / 2) % 3;
            let start = Instant::now();
            solvers[i]();
            times[i].push(start.elapsed().as_secs_f64() * 1e3);
        }
        round += 1;
    }
    let [old, again, new] = times.map(|mut t| {
        t.sort_by(f64::total_cmp);
        t[t.len() / 2]
    });
    println!(
        "{set}\t{ty}\t{name}\t{n}\t{}\t{}\t{round}\t{old:.6}\t{again:.6}\t{new:.6}",
        points[0], points[2]
    );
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
        time_one!("174", "f64", name, x, 1.0, *m, *eps);
    }
    for (name, x, m, eps) in &list {
        let turned = x.iter().enumerate();
        let x: Vec<C64> = turned
            .map(|(k, &x)| C64::from(x) * C64::from_polar(1.0, 0.013 * k as f64))
            .collect();
        time_one!("174", "c64", name, &x, 1.0, *m, *eps);
    }
}

/// The samples of the part `timing` of `examples/proto_fast_espira.rs`, there
/// for ESPIRA-I only.
fn time_proto() {
    for case in cases(false).iter().filter(|c| c.group == "functions") {
        let (name, m) = (&case.name, case.max_terms);
        if ["H0(1+x)", "complex Gaussian"].contains(&name.as_str()) {
            time_one!("proto", "c64", name, &case.samples, case.delta, m, 1e-10);
        } else {
            let x: Vec<f64> = case.samples.iter().map(|z| z.re).collect();
            time_one!("proto", "f64", name, &x, case.delta, m, 1e-10);
        }
    }
    let delta = 1.0 / 4096.0;
    let x: Vec<f64> = (0..4096)
        .map(|k| libm::j0(100.0 * PI * k as f64 / 4096.0))
        .collect();
    time_one!("proto", "f64", "J0(100 pi x)", &x, delta, 60, 1e-10);
    let x: Vec<C64> = x.iter().map(|&x| C64::from(x)).collect();
    time_one!("proto", "c64", "J0(100 pi x)", &x, delta, 60, 1e-10);
    let four = [
        (0.998, 0.21, 1.0),
        (0.999, 0.25, 0.7),
        (0.995, 1.1, 1.5),
        (1.0, 2.4, 0.4),
    ];
    let mut rng = SplitMix64(1);
    let noisy = modes(4096, &four).into_iter();
    let x: Vec<f64> = noisy.map(|z| z.re + 3e-3 * rng.normal()).collect();
    time_one!("proto", "f64", "four pairs, noise", &x, 1.0, 60, 1e-5);
}

fn time() {
    println!("set\ttype\tcase\tn\tpoints\tpoints_new\trounds\tmaster\tagain\tnew");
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
