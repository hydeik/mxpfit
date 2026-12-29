//! Prototype for issue #170: can the loss of orthogonality of the updated QR
//! factorization be detected and repaired cheaply? Not to be merged.
//!
//! ```text
//! cargo run --release --example proto_qr_orthogonality -- <steps|compare TYPE [TRIALS [CONFIGS]]|timing TYPE [CONFIGS]>
//! ```
//!
//! `steps` prints every step for the Dirichlet kernel, `compare` the largest
//! errors of every configuration over all samples, `timing` the time of a fit.
//! The switches are in `src/qr_update.rs`. Run the timings alone.

use mxpfit::qr_update as q;
use mxpfit::{Complex, Espira, EspiraVariant, Grid, Scalar};
use std::f64::consts::PI;
use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;
type C64 = Complex<f64>;
type C32 = Complex<f32>;

struct Config {
    name: &'static str,
    mode: u32,
    store: u32,
    stop: u32,
    trigger: u32,
    tau: f64,
    repair: u32,
}
const fn config(name: &'static str, v: [u32; 5], tau: f64) -> Config {
    let [mode, store, stop, trigger, repair] = v;
    Config {
        name,
        mode,
        store,
        stop,
        trigger,
        tau,
        repair,
    }
}
/// mode, store, stop, trigger, repair; tau.
const CONFIGS: [Config; 13] = [
    config("fresh", [1, 0, 0, 0, 0], 1e-2),
    config("fresh blocked", [4, 0, 0, 0, 0], 1e-2),
    config("zeros, pivot 1e-2 (#164)", [2, 0, 0, 0, 0], 1e-2),
    config("zeros, strict stop", [2, 0, 1, 0, 0], 1e-2),
    config("zeros, lambda 1e-2", [2, 0, 0, 1, 0], 1e-2),
    config("stored, pivot 1e-2", [2, 1, 0, 0, 0], 1e-2),
    config("stored, lambda 1e-4", [2, 1, 0, 1, 0], 1e-4),
    config("stored, lambda 1e-2", [2, 1, 0, 1, 0], 1e-2),
    config("stored, lambda 1e-1", [2, 1, 0, 1, 0], 1e-1),
    config("stored, lambda 1e-2, CholQR", [2, 1, 0, 1, 1], 1e-2),
    config("stored, lambda 1e-1, CholQR", [2, 1, 0, 1, 1], 1e-1),
    config("stored, strict, lambda 1e-1", [2, 1, 1, 1, 0], 1e-1),
    config("K formed anew, pivot 1e-2", [2, 2, 0, 0, 0], 1e-2),
];
fn set(c: &Config) {
    q::MODE.store(c.mode, Relaxed);
    q::STORE.store(c.store, Relaxed);
    q::STOP.store(c.stop, Relaxed);
    q::TRIGGER.store(c.trigger, Relaxed);
    q::REPAIR.store(c.repair, Relaxed);
    q::TAU.store(c.tau.to_bits(), Relaxed);
}

/// The uniform generator SplitMix64.
struct SplitMix64(u64);
impl SplitMix64 {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        let radius = (-2.0 * (1.0 - self.uniform()).ln()).sqrt();
        radius * (2.0 * PI * self.uniform()).cos()
    }
}

/// Samples of a real function; the complex types take them with a phase.
struct Case {
    name: String,
    x: Vec<f64>,
    m: usize,
}
fn modes(n: usize, modes: &[(f64, f64, f64)]) -> Vec<f64> {
    (0..n)
        .map(|k| {
            let k = k as f64;
            modes
                .iter()
                .map(|&(rho, phi, a)| a * rho.powf(k) * (phi * k).cos())
                .sum()
        })
        .collect()
}
fn dirichlet(n: usize) -> Vec<f64> {
    (0..n)
        .map(|k| {
            let x = k as f64 / n as f64;
            if k == 0 {
                1.0
            } else {
                (101.0 * PI * x).sin() / (101.0 * (PI * x).sin())
            }
        })
        .collect()
}
fn noisy(mut x: Vec<f64>, level: f64, seed: u64) -> Vec<f64> {
    let mut rng = SplitMix64(seed);
    for x in &mut x {
        *x += level * rng.normal();
    }
    x
}
const FOUR_PAIRS: [(f64, f64, f64); 4] = [
    (0.998, 0.21, 1.0),
    (0.999, 0.25, 0.7),
    (0.995, 1.1, 1.5),
    (1.0, 2.4, 0.4),
];
fn cases() -> Vec<Case> {
    let f = |n: usize, h: f64, f: &dyn Fn(f64) -> f64| -> Vec<f64> {
        (0..n).map(|k| f(k as f64 * h)).collect()
    };
    let bin = |k: f64, n: f64| 2.0 * PI * k / n;
    let mut out = vec![
        ("dirichlet", dirichlet(2000), 60),
        ("1/(1+x)", f(120, 1.0 / 120.0, &|x| 1.0 / (1.0 + x)), 12),
        (
            "bessel",
            f(1030, 1.0 / 1030.0, &|x| libm::j0(100.0 * PI * x)),
            48,
        ),
        (
            "sinc",
            f(1024, 1.0 / 16.0, &|x| {
                if x == 0.0 { 1.0 } else { x.sin() / x }
            }),
            48,
        ),
        (
            "gauss",
            f(256, 20.0 / 256.0, &|x| x * x * (-x * x / 2.0).exp()),
            32,
        ),
        ("noise", noisy(modes(1024, &FOUR_PAIRS), 3e-3, 1), 60),
        (
            "noise, small N",
            noisy(modes(200, &FOUR_PAIRS), 3e-3, 2),
            60,
        ),
        ("white noise", noisy(vec![0.0; 512], 1.0, 3), 60),
        ("exact, 4 pairs", modes(1000, &FOUR_PAIRS), 40),
        (
            "peaks on bins",
            modes(
                1000,
                &[
                    (1.0, bin(50.0, 1000.0), 1.0),
                    (0.999999, bin(120.0, 1000.0), 1.0),
                    (0.9999, bin(300.0, 1000.0) + 1e-6, 1.0),
                    (0.99, 1.0, 1e-3),
                    (0.9, 2.0, 1e-5),
                ],
            ),
            40,
        ),
        (
            "amplitudes",
            modes(
                1000,
                &[
                    (0.99, 0.1, 1.0),
                    (0.999, 0.7, 1e-3),
                    (0.98, 1.3, 1e-6),
                    (0.9999, 1.9, 1e-9),
                    (0.97, 2.6, 1e-12),
                ],
            ),
            40,
        ),
        (
            "close roots",
            modes(
                1000,
                &[(0.99, 0.5, 1.0), (0.99, 0.5001, -1.0), (0.9901, 0.5, 0.5)],
            ),
            40,
        ),
    ]
    .into_iter()
    .map(|(name, x, m)| Case {
        name: name.into(),
        x,
        m,
    })
    .collect::<Vec<_>>();
    let mut rng = SplitMix64(170);
    for i in 0..30 {
        let count = 3 + (rng.uniform() * 12.0) as usize;
        let terms: Vec<_> = (0..count)
            .map(|_| {
                let rho = 1.0 - 10f64.powf(-1.0 - 5.0 * rng.uniform());
                (rho, PI * rng.uniform(), 10f64.powf(-6.0 * rng.uniform()))
            })
            .collect();
        let n = [150, 500, 1000][i % 3];
        out.push(Case {
            name: format!("random {i}"),
            x: modes(n, &terms),
            m: 40,
        });
    }
    out
}

trait Run: Scalar {
    const NAME: &'static str;
    fn sample(x: f64, k: usize) -> Self;
    fn number(x: f64) -> <Self as Scalar>::Real;
}
macro_rules! run { ($($t:ty, $r:ty, $name:literal, |$x:ident, $k:ident| $e:expr);*) => { $(impl Run for $t {
    const NAME: &'static str = $name;
    #[allow(unused_variables)]
    fn sample($x: f64, $k: usize) -> Self { $e }
    fn number(x: f64) -> $r { x as $r }
})* } }
run!(f64, f64, "f64", |x, k| x;
    f32, f32, "f32", |x, k| x as f32;
    C64, f64, "c64", |x, k| C64::from_polar(x, 0.013 * k as f64);
    C32, f32, "c32", |x, k| { let z = C64::from_polar(x, 0.013 * k as f64); C32::new(z.re as f32, z.im as f32) });

/// Fits `x`; the statistics of the selection.
fn fit<T: Run>(x: &[T], eps: f64, m: usize) -> Option<q::Stats> {
    let mut s = Espira::<T>::new(x.len(), m, EspiraVariant::I).unwrap();
    q::take();
    let grid = Grid {
        x0: T::number(0.0),
        delta: T::number(1.0),
    };
    let ok = s.fit(x, grid, T::number(eps)).is_ok();
    let st = q::take();
    ok.then_some(st)
}
fn steps<T: Run>(eps: f64) {
    let x: Vec<T> = dirichlet(2000)
        .iter()
        .enumerate()
        .map(|(k, &x)| T::sample(x, k))
        .collect();
    q::DIAG.store(2, Relaxed);
    for c in [&CONFIGS[2], &CONFIGS[3], &CONFIGS[5], &CONFIGS[8]] {
        println!("== {} {} eps {eps:.0e}", c.name, T::NAME);
        set(c);
        fit(&x, eps, 60);
    }
}
fn compare<T: Run>(trials: usize) {
    q::DIAG.store(1, Relaxed);
    q::TRACE.store(1, Relaxed);
    let cases = cases();
    // Optional: the indices of the configurations, separated by commas.
    let only: Option<Vec<usize>> = std::env::args()
        .nth(4)
        .map(|x| x.split(',').map(|x| x.parse().unwrap()).collect());
    if let Ok(b) = std::env::var("BLOCK") {
        q::BLOCK.store(b.parse().unwrap(), Relaxed);
    }
    for (i, c) in CONFIGS.iter().enumerate() {
        if only.as_ref().is_some_and(|o| !o.contains(&i)) {
            continue;
        }
        set(c);
        let mut worst = q::Stats::default();
        let mut name = String::new();
        let (mut steps, mut rebuilds, mut repairs, mut passes, mut appended) = (0, 0, 0, 0, 0);
        let (mut failed, mut bad) = (0, 0);
        for case in &cases {
            let mut rng = SplitMix64(7);
            for eps in [1e-6, 1e-10, 1e-17] {
                for trial in 0..trials {
                    let single = size_of::<<T as Scalar>::Real>() == 4;
                    let ulp = 2.0
                        * if single {
                            f64::from(f32::EPSILON)
                        } else {
                            f64::EPSILON
                        };
                    let x: Vec<T> = case
                        .x
                        .iter()
                        .enumerate()
                        .map(|(k, &x)| {
                            let d = if trial == 0 {
                                0.0
                            } else {
                                ulp * (rng.uniform() - 0.5)
                            };
                            T::sample(x * (1.0 + d), k)
                        })
                        .collect();
                    let Some(s) = fit(&x, eps, case.m) else {
                        failed += 1;
                        continue;
                    };
                    steps += s.steps;
                    rebuilds += s.rebuilds;
                    repairs += s.repairs;
                    passes += s.passes;
                    appended += s.appended;
                    if s.eta > 1e4 {
                        bad += 1;
                    }
                    if s.eta > worst.eta || c.mode != 2 && s.sigma > worst.sigma {
                        name = case.name.clone();
                    }
                    worst.gap = worst.gap.max(s.gap);
                    worst.eta = worst.eta.max(s.eta);
                    worst.backward = worst.backward.max(s.backward);
                    worst.sigma = worst.sigma.max(s.sigma);
                    worst.excess = worst.excess.max(s.excess);
                    worst.lambda = worst.lambda.min(s.lambda);
                    worst.probe = worst.probe.min(s.probe);
                }
            }
        }
        println!(
            "{}|{}|gap {:.0e}|eta/u {:.1e} ({name})|fits with eta > 1e4 u {bad}|L-QG {:.0}|sigma err {:.1}|excess {:.1}|lambda {:.0e}|probe/eta >= {:.2}|rebuilds {rebuilds} repairs {repairs} of {steps}|passes {:.2}|failed {failed}",
            T::NAME,
            c.name,
            worst.gap,
            worst.eta,
            worst.backward,
            worst.sigma,
            worst.excess,
            1.0 + worst.lambda,
            1.0 + worst.probe,
            passes as f64 / appended.max(1) as f64
        );
    }
}
fn timing<T: Run>() {
    q::CACHE.store(1, Relaxed);
    let bessel = |n: usize| {
        (0..n)
            .map(|k| libm::j0(100.0 * PI * k as f64 / n as f64))
            .collect()
    };
    let sinc = (0..1024)
        .map(|k| k as f64 / 16.0)
        .map(|x| if x == 0.0 { 1.0 } else { x.sin() / x });
    let one = (0..120).map(|k| 1.0 / (1.0 + k as f64 / 120.0));
    let noise = |n| noisy(modes(n, &FOUR_PAIRS), 3e-3, 1);
    let list: Vec<(&str, Vec<f64>, usize, f64)> = vec![
        ("1/(1+x)", one.collect(), 12, 1e-10),
        ("noise N=200 M=20", noise(200), 20, 1e-5),
        ("sinc", sinc.collect(), 48, 1e-10),
        ("dirichlet", dirichlet(2000), 60, 1e-10),
        ("bessel N=4096", bessel(4096), 60, 1e-10),
        ("noise N=1024 M=20", noise(1024), 20, 1e-5),
        ("noise N=1024 M=60", noise(1024), 60, 1e-5),
        ("noise N=4096 M=20", noise(4096), 20, 1e-5),
        ("noise N=4096 M=60", noise(4096), 60, 1e-5),
        ("noise N=16384 M=60", noise(16384), 60, 1e-5),
    ];
    let svd = config("svd", [0, 0, 0, 0, 0], 1e-2);
    for (name, x, m, eps) in &list {
        let x: Vec<T> = x
            .iter()
            .enumerate()
            .map(|(k, &x)| T::sample(x, k))
            .collect();
        for (vn, v) in [("I", EspiraVariant::I), ("II", EspiraVariant::II)] {
            let mut line = format!("{}|{name}|{vn}", T::NAME);
            // Optional: the indices of the configurations, separated by commas.
            let chosen: Vec<&Config> = match std::env::args().nth(3) {
                Some(x) => x
                    .split(',')
                    .map(|x| &CONFIGS[x.parse::<usize>().unwrap()])
                    .collect(),
                None => vec![
                    &svd,
                    &CONFIGS[0],
                    &CONFIGS[1],
                    &CONFIGS[2],
                    &CONFIGS[7],
                    &CONFIGS[8],
                    &CONFIGS[10],
                ],
            };
            let mut solver = Espira::<T>::new(x.len(), *m, v).unwrap();
            let grid = Grid {
                x0: T::number(0.0),
                delta: T::number(1.0),
            };
            // The configurations take turns, so that a drift hits all alike.
            let mut times = vec![vec![]; chosen.len()];
            let mut points = vec![0; chosen.len()];
            let begin = Instant::now();
            while times[0].len() < 7 || begin.elapsed().as_millis() < 400 {
                for (i, c) in chosen.iter().enumerate() {
                    set(c);
                    let t = Instant::now();
                    solver.fit(&x, grid, T::number(*eps)).unwrap();
                    times[i].push(t.elapsed().as_secs_f64() * 1e3);
                    points[i] = solver.last_fit().unwrap().support_points;
                }
            }
            for ((c, t), p) in chosen.iter().zip(&mut times).zip(&points) {
                t.sort_by(f64::total_cmp);
                line += &format!("|{} {:.3} ({p})", c.name, t[t.len() / 2]);
            }
            println!("{line}");
        }
    }
}
fn main() {
    match std::env::args().nth(1).as_deref() {
        Some("steps") => {
            steps::<f64>(1e-10);
            steps::<f64>(1e-17);
            steps::<f32>(1e-17);
        }
        Some("timing") => match std::env::args().nth(2).as_deref() {
            Some("c64") => timing::<C64>(),
            _ => timing::<f64>(),
        },
        _ => {
            // One type for each process, so that they can run side by side.
            let trials = std::env::args().nth(3).map_or(1, |x| x.parse().unwrap());
            match std::env::args().nth(2).as_deref() {
                Some("f64") => compare::<f64>(trials),
                Some("c64") => compare::<C64>(trials),
                Some("f32") => compare::<f32>(trials),
                Some("c32") => compare::<C32>(trials),
                _ => panic!("compare <f64|c64|f32|c32> [trials]"),
            }
        }
    }
}
