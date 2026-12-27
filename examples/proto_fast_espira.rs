//! Prototype for issue #164: the selection of ESPIRA with an updated QR
//! factorization of the Loewner matrix. Not to be merged.
//!
//! ```text
//! cargo run --release --example proto_fast_espira -- <accuracy|noise|sweep|perturb|timing|t32|p32 K>
//! ```
//!
//! `K` is the number of a function, 0 to 6. Run the timings alone. The results
//! are in `proto_fast_espira.results.md`, the switches in `src/qr_update.rs`.
//! `PROTO="mode cache wide"` sets the switches for a run of the tests, for
//! example `PROTO="2 1 2" cargo test --lib --test espira --test solver_contract`.

use mxpfit::qr_update as q;
use mxpfit::{Complex, Espira, EspiraVariant, ExponentialSum, FastEsprit, Grid, Scalar};
use std::f64::consts::PI;
use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;
type C64 = Complex<f64>;
type C32 = Complex<f32>;
enum Samples {
    Real(Vec<f64>),
    Complex(Vec<C64>),
}

impl From<Vec<f64>> for Samples {
    fn from(samples: Vec<f64>) -> Self {
        Samples::Real(samples)
    }
}

impl From<Vec<C64>> for Samples {
    fn from(samples: Vec<C64>) -> Self {
        Samples::Complex(samples)
    }
}

/// A function on a grid that starts at zero.
struct Case {
    name: &'static str,
    grid: Grid<f64>,
    samples: Samples,
    max_terms: usize,
}

impl Case {
    /// `n` samples of `f` with the spacing `delta`.
    fn new<T>(
        name: &'static str,
        n: usize,
        delta: f64,
        max_terms: usize,
        f: impl Fn(f64) -> T,
    ) -> Self
    where
        Vec<T>: Into<Samples>,
    {
        let samples: Vec<T> = (0..n).map(|k| f(k as f64 * delta)).collect();
        Self {
            name,
            grid: Grid { x0: 0.0, delta },
            samples: samples.into(),
            max_terms,
        }
    }
}
fn cases() -> Vec<Case> {
    vec![
        Case::new("$1 / (1 + x)$", 120, 1.0 / 120.0, 12, |x| 1.0 / (1.0 + x)),
        Case::new("$J_0(100 \\pi x)$", 1030, 1.0 / 1030.0, 48, |x| {
            libm::j0(100.0 * PI * x)
        }),
        Case::new("$\\sin(x) / x$", 1024, 1.0 / 16.0, 48, |x| {
            if x == 0.0 { 1.0 } else { x.sin() / x }
        }),
        Case::new("$x^2 e^{-x^2/2}$", 256, 20.0 / 256.0, 32, |x| {
            x * x * (-x * x / 2.0).exp()
        }),
        Case::new("$H_0^{(1)}(1 + x)$", 1024, 1.0 / 16.0, 32, |x| {
            C64::new(libm::j0(1.0 + x), libm::y0(1.0 + x))
        }),
        Case::new("$e^{-(x - 4)^2/2 + 1.3 i x}$", 256, 12.0 / 256.0, 32, |x| {
            C64::from_polar((-(x - 4.0) * (x - 4.0) / 2.0).exp(), 1.3 * x)
        }),
        Case::new(
            "$\\sin(101 \\pi x) / (101 \\sin(\\pi x))$",
            2000,
            1.0 / 2000.0,
            60,
            |x| {
                if x == 0.0 {
                    1.0
                } else {
                    (101.0 * PI * x).sin() / (101.0 * (PI * x).sin())
                }
            },
        ),
    ]
}

/// The uniform generator SplitMix64.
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

    /// The next number of a standard normal distribution, by the transform of
    /// Box and Muller.
    fn normal(&mut self) -> f64 {
        let radius = (-2.0 * (1.0 - self.uniform()).ln()).sqrt();
        radius * (2.0 * PI * self.uniform()).cos()
    }
}

/// The largest distance of a root in `roots` to the nearest Prony root of
/// `sum`, on a grid of spacing one.
fn root_error(sum: &ExponentialSum<C64>, roots: &[C64]) -> f64 {
    let distance = |root: &C64| {
        let terms = sum.as_ref().terms();
        terms
            .map(|(a, _)| ((-a).exp() - root).norm())
            .fold(f64::INFINITY, f64::min)
    };
    roots.iter().map(distance).fold(0.0, f64::max)
}

/// A sum of real modes `a rho^k cos(phi k)`, each given as `(rho, phi, a)`. A
/// mode has the Prony roots `rho exp(+-i phi)`, which are one for `phi = 0`.
struct Signal {
    name: &'static str,
    modes: &'static [(f64, f64, f64)],
}

const SIGNALS: [Signal; 2] = [
    Signal {
        name: "four pairs",
        modes: &[
            (0.998, 0.21, 1.0),
            (0.999, 0.25, 0.7),
            (0.995, 1.1, 1.5),
            (1.0, 2.4, 0.4),
        ],
    },
    Signal {
        name: "one real, two pairs",
        modes: &[(0.95, 0.0, 1.0), (0.99, 0.4, 1.0), (1.0, 1.3, 0.6)],
    },
];

impl Signal {
    /// `n` samples on a grid of spacing one.
    fn samples(&self, n: usize) -> Vec<f64> {
        let term = |k: f64, (rho, phi, a): (f64, f64, f64)| a * rho.powf(k) * (phi * k).cos();
        (0..n)
            .map(|k| self.modes.iter().map(|&mode| term(k as f64, mode)).sum())
            .collect()
    }

    fn roots(&self) -> Vec<C64> {
        self.modes
            .iter()
            .flat_map(|&(rho, phi, _)| [C64::from_polar(rho, phi), C64::from_polar(rho, -phi)])
            .collect()
    }
}

const MODES: [(&str, u32); 4] = [("svd", 0), ("fresh", 1), ("upd+svd", 2), ("upd+inv", 3)];
struct Out {
    terms: usize,
    residual: f64,
    approx: f64,
    points: usize,
    st: q::Stats,
    sum: Vec<(C64, C64)>,
}
fn to64<R: Copy + Into<f64>>(z: Complex<R>) -> C64 {
    C64::new(z.re.into(), z.im.into())
}
trait Run: Sized {
    type R;
    fn go(x: &[Self], grid: Grid<Self::R>, eps: Self::R, m: usize, v: EspiraVariant) -> Out;
}
macro_rules! run { ($($t:ty, $r:ty);*) => { $(impl Run for $t { type R = $r; fn go(x: &[Self], grid: Grid<$r>, eps: $r, m: usize, v: EspiraVariant) -> Out {
    let mut s = Espira::<$t>::new(x.len(), m, v).unwrap();
    q::take();
    let sum = s.fit(x, grid, eps).unwrap();
    let i = s.last_fit().unwrap();
    Out { terms: sum.as_ref().len(), residual: i.residual, approx: i.approximant_error, points: i.support_points, st: q::take(),
        sum: sum.as_ref().terms().map(|(a, w)| (to64(a), to64(w))).collect() }
} })* } }
run!(f64, f64; f32, f32; C64, f64; C32, f32);
fn run<T: Run>(x: &[T], grid: Grid<T::R>, eps: T::R, m: usize, v: EspiraVariant) -> Out {
    T::go(x, grid, eps, m, v)
}
fn line(name: &str, n: usize, ty: &str, eps: f64, mode: &str, o: &Out) {
    println!(
        "{name:.28}|{n}|{ty}|{eps:.0e}|{mode}|pts {} terms {}|res {:.1e}|appr {:.1e}|excess {:.1}|ratio-1 {:.0e}|sine {:.0e}|rebuild {}/{}|pivot {:.1e}|it {:.1} fb {}/{}",
        o.points,
        o.terms,
        o.residual,
        o.approx,
        o.st.excess,
        o.st.ratio - 1.0,
        o.st.sine,
        o.st.rebuilds,
        o.st.steps,
        1.0 + o.st.min_pivot,
        o.st.iterations as f64 / o.st.solves.max(1) as f64,
        o.st.fallbacks,
        o.st.solves
    );
}
fn accuracy() {
    q::TRACE.store(1, Relaxed);
    let v = EspiraVariant::I;
    for c in cases() {
        for eps in [1e-6, 1e-10, 1e-17] {
            for (name, mode) in MODES {
                q::MODE.store(mode, Relaxed);
                let (o, n, ty) = match &c.samples {
                    Samples::Real(x) => (run(x, c.grid, eps, c.max_terms, v), x.len(), "f64"),
                    Samples::Complex(x) => (run(x, c.grid, eps, c.max_terms, v), x.len(), "c64"),
                };
                line(c.name, n, ty, eps, name, &o);
            }
        }
        for eps in [1e-3f32, 1e-9] {
            for (name, mode) in MODES {
                q::MODE.store(mode, Relaxed);
                let g = Grid {
                    x0: 0.0f32,
                    delta: c.grid.delta as f32,
                };
                let (o, n, ty) = match &c.samples {
                    Samples::Real(x) => {
                        let y: Vec<f32> = x.iter().map(|&x| x as f32).collect();
                        (run(&y, g, eps, c.max_terms, v), x.len(), "f32")
                    }
                    Samples::Complex(x) => {
                        let y: Vec<C32> = x
                            .iter()
                            .map(|x| C32::new(x.re as f32, x.im as f32))
                            .collect();
                        (run(&y, g, eps, c.max_terms, v), x.len(), "c32")
                    }
                };
                line(c.name, n, ty, eps as f64, name, &o);
            }
        }
    }
}
fn noise() {
    q::TRACE.store(1, Relaxed);
    let grid = Grid {
        x0: 0.0,
        delta: 1.0,
    };
    for s in &SIGNALS {
        for eps in [1e-2, 1e-5] {
            for (vn, v) in [("I", EspiraVariant::I), ("II", EspiraVariant::II)] {
                for (name, mode) in MODES {
                    q::MODE.store(mode, Relaxed);
                    let clean = s.samples(1024);
                    let big = clean.iter().map(|x| x.abs()).fold(0.0, f64::max);
                    let mut rng = SplitMix64(2021);
                    let (mut res, mut root, mut terms, mut ex, mut reb, mut steps) =
                        (vec![], vec![], vec![], 0.0f64, 0, 0);
                    for _ in 0..20 {
                        let x: Vec<f64> = clean
                            .iter()
                            .map(|x| x + 1e-3 * big * rng.normal())
                            .collect();
                        let o = run(&x, grid, eps, 40, v);
                        res.push(o.residual);
                        terms.push(o.terms as f64);
                        root.push(
                            s.roots()
                                .iter()
                                .map(|r| {
                                    o.sum
                                        .iter()
                                        .map(|(a, _)| ((-*a).exp() - r).norm())
                                        .fold(f64::INFINITY, f64::min)
                                })
                                .fold(0.0, f64::max),
                        );
                        ex = ex.max(o.st.excess);
                        reb += o.st.rebuilds;
                        steps += o.st.steps;
                    }
                    for x in [&mut res, &mut root, &mut terms] {
                        x.sort_by(f64::total_cmp);
                    }
                    println!(
                        "{}|{eps:.0e}|{vn}|{name}|terms {}|res {:.2e}|root err {:.1e}|excess {ex:.1}|rebuild {reb}/{steps}",
                        s.name, terms[10], res[10], root[10]
                    );
                }
            }
        }
    }
}
fn time_one<T: Scalar<Real = f64>>(label: &str, x: &[T], grid: Grid<f64>, eps: f64, m: usize) {
    let med = |f: &mut dyn FnMut()| {
        let b = Instant::now();
        let mut t = vec![];
        while t.len() < 5 || b.elapsed().as_millis() < 80 {
            let s = Instant::now();
            f();
            t.push(s.elapsed().as_secs_f64() * 1e3);
        }
        t.sort_by(f64::total_cmp);
        t[t.len() / 2]
    };
    let mut s = FastEsprit::<T>::new(x.len(), x.len() / 2, m).unwrap();
    let base = med(&mut || {
        s.fit(x, grid, eps).unwrap();
    });
    println!(
        "{label}|FastEsprit|{base:.3} ms|terms {}",
        s.fit(x, grid, eps).unwrap().as_ref().len()
    );
    for (name, mode, cache) in [
        ("svd", 0, 0),
        ("svd+cache", 0, 1),
        ("fresh", 1, 0),
        ("fresh+cache", 1, 1),
        ("upd+svd", 2, 0),
        ("upd+svd+cache", 2, 1),
        ("upd+inv+cache", 3, 1),
    ] {
        q::MODE.store(mode, Relaxed);
        q::CACHE.store(cache, Relaxed);
        let mut s = Espira::<T>::new(x.len(), m, EspiraVariant::I).unwrap();
        q::take();
        let mut n = 0;
        let t = med(&mut || {
            s.fit(x, grid, eps).unwrap();
            n += 1;
        });
        let st = q::take();
        let p = st.t.map(|x| x * 1e3 / n as f64);
        let i = s.last_fit().unwrap();
        println!(
            "{label}|{name}|{t:.3} ms|build {:.3} factor {:.3} svd {:.3} eval {:.3} other {:.3}|pts {} res {:.1e} rebuild {}",
            p[0],
            p[1],
            p[2],
            p[3],
            t - p.iter().sum::<f64>(),
            i.support_points,
            i.residual,
            st.rebuilds / n
        );
    }
}
fn timing() {
    let cs = cases();
    for c in &cs {
        match &c.samples {
            Samples::Real(x) => time_one(c.name, x, c.grid, 1e-10, c.max_terms),
            Samples::Complex(x) => time_one(c.name, x, c.grid, 1e-10, c.max_terms),
        }
    }
    let x: Vec<f64> = (0..4096)
        .map(|k| libm::j0(100.0 * PI * k as f64 / 4096.0))
        .collect();
    time_one(
        "J0 N=4096",
        &x,
        Grid {
            x0: 0.0,
            delta: 1.0 / 4096.0,
        },
        1e-10,
        60,
    );
    let y: Vec<C64> = x.iter().map(|&x| C64::new(x, 0.0)).collect();
    time_one(
        "J0 N=4096 c64",
        &y,
        Grid {
            x0: 0.0,
            delta: 1.0 / 4096.0,
        },
        1e-10,
        60,
    );
    let mut rng = SplitMix64(1);
    let x: Vec<f64> = SIGNALS[0]
        .samples(4096)
        .iter()
        .map(|x| x + 3e-3 * rng.normal())
        .collect();
    time_one(
        "noisy N=4096 M=60",
        &x,
        Grid {
            x0: 0.0,
            delta: 1.0,
        },
        1e-5,
        60,
    );
}
fn sweep() {
    q::TRACE.store(1, Relaxed);
    q::MODE.store(2, Relaxed);
    for t in [1, 2, 4, 6, 8, 12] {
        q::THRESHOLD.store(t, Relaxed);
        for c in cases() {
            for eps in [1e-10, 1e-17] {
                let (o, n, ty) = match &c.samples {
                    Samples::Real(x) => (
                        run(x, c.grid, eps, c.max_terms, EspiraVariant::I),
                        x.len(),
                        "f64",
                    ),
                    Samples::Complex(x) => (
                        run(x, c.grid, eps, c.max_terms, EspiraVariant::I),
                        x.len(),
                        "c64",
                    ),
                };
                line(c.name, n, ty, eps, &format!("tau=1e-{t}"), &o);
            }
        }
    }
}
fn perturb() {
    for c in cases() {
        for eps in [1e-10, 1e-17] {
            for (name, mode) in MODES {
                q::MODE.store(mode, Relaxed);
                q::CACHE.store((mode > 1) as u32, Relaxed);
                let mut rng = SplitMix64(7);
                let (mut t, mut r) = (vec![], vec![]);
                for _ in 0..20 {
                    let mut f = |x: f64| {
                        if rng.uniform() < 0.5 {
                            x.next_up()
                        } else {
                            x.next_down()
                        }
                    };
                    let o = match &c.samples {
                        Samples::Real(x) => run(
                            &x.iter().map(|&x| f(x)).collect::<Vec<_>>(),
                            c.grid,
                            eps,
                            c.max_terms,
                            EspiraVariant::I,
                        ),
                        Samples::Complex(x) => run(
                            &x.iter()
                                .map(|x| C64::new(f(x.re), f(x.im)))
                                .collect::<Vec<_>>(),
                            c.grid,
                            eps,
                            c.max_terms,
                            EspiraVariant::I,
                        ),
                    };
                    t.push(o.terms);
                    r.push(o.residual);
                }
                t.sort();
                r.sort_by(f64::total_cmp);
                println!(
                    "{:.24}|{eps:.0e}|{name}|terms {}..{} med {}|res {:.1e}..{:.1e} med {:.1e}",
                    c.name, t[0], t[19], t[10], r[0], r[19], r[10]
                );
            }
        }
    }
}
const CONFIGS: [(&str, u32, u32, u32); 5] = [
    ("svd", 0, 0, 0),
    ("upd", 2, 1, 0),
    ("svd+wide1", 0, 0, 1),
    ("upd+wide1", 2, 1, 1),
    ("upd+wide2", 2, 1, 2),
];
fn set(m: u32, c: u32, w: u32) {
    q::MODE.store(m, Relaxed);
    q::CACHE.store(c, Relaxed);
    q::WIDE.store(w, Relaxed);
}
fn moved<R>(rng: &mut SplitMix64, i: usize, x: R, up: fn(R) -> R, down: fn(R) -> R) -> R {
    if i == 0 {
        x
    } else if rng.uniform() < 0.5 {
        up(x)
    } else {
        down(x)
    }
}
fn perturb32(only: usize) {
    let c = &cases()[only];
    for (vn, v) in [("I", EspiraVariant::I), ("II", EspiraVariant::II)] {
        for eps in [1e-2f32, 1e-3, 1e-4, 1.2e-5] {
            for (name, m, k, w) in CONFIGS {
                set(m, k, w);
                let mut rng = SplitMix64(7);
                let (mut t, mut r, mut p) = (vec![], vec![], vec![]);
                for i in 0..200 {
                    let grid = Grid {
                        x0: 0.0f32,
                        delta: c.grid.delta as f32,
                    };
                    let mut f = |x: f64| moved(&mut rng, i, x as f32, f32::next_up, f32::next_down);
                    let o = match &c.samples {
                        Samples::Real(x) => run(
                            &x.iter().map(|&x| f(x)).collect::<Vec<_>>(),
                            grid,
                            eps,
                            c.max_terms,
                            v,
                        ),
                        Samples::Complex(x) => run(
                            &x.iter()
                                .map(|x| C32::new(f(x.re), f(x.im)))
                                .collect::<Vec<_>>(),
                            grid,
                            eps,
                            c.max_terms,
                            v,
                        ),
                    };
                    t.push(o.terms);
                    r.push(o.residual / eps as f64);
                    p.push(o.points);
                }
                t.sort();
                p.sort();
                r.sort_by(f64::total_cmp);
                println!(
                    "{:.20}|{vn}|{eps:.0e}|{name}|pts {}..{} med {}|terms med {}|res/eps med {:.2} p90 {:.2} max {:.2}",
                    c.name, p[0], p[199], p[100], t[100], r[100], r[180], r[199]
                );
            }
        }
    }
}
fn timing32() {
    let med = |f: &mut dyn FnMut()| {
        let b = Instant::now();
        let mut t = vec![];
        while t.len() < 5 || b.elapsed().as_millis() < 80 {
            let s = Instant::now();
            f();
            t.push(s.elapsed().as_secs_f64() * 1e3);
        }
        t.sort_by(f64::total_cmp);
        t[t.len() / 2]
    };
    macro_rules! one {
        ($t:ty, $label:expr, $x:expr, $eps:expr, $m:expr) => {{
            let (x, g): (&[$t], _) = (
                &$x,
                Grid {
                    x0: 0.0f32,
                    delta: 1.0,
                },
            );
            let mut s = FastEsprit::<$t>::new(x.len(), x.len() / 2, $m).unwrap();
            let mut line = format!(
                "{}|N {}|FastEsprit {:.3}",
                $label,
                x.len(),
                med(&mut || {
                    s.fit(x, g, $eps).unwrap();
                })
            );
            for (name, m, k, w) in CONFIGS {
                set(m, k, w);
                let mut s = Espira::<$t>::new(x.len(), $m, EspiraVariant::I).unwrap();
                let t = med(&mut || {
                    s.fit(x, g, $eps).unwrap();
                });
                line += &format!(
                    "|{name} {t:.3} ({} pts)",
                    s.last_fit().unwrap().support_points
                );
            }
            println!("{line}");
        }};
    }
    for c in &cases() {
        match &c.samples {
            Samples::Real(x) => one!(
                f32,
                c.name,
                x.iter().map(|&x| x as f32).collect::<Vec<_>>(),
                1e-4,
                c.max_terms
            ),
            Samples::Complex(x) => one!(
                C32,
                c.name,
                x.iter()
                    .map(|x| C32::new(x.re as f32, x.im as f32))
                    .collect::<Vec<_>>(),
                1e-4,
                c.max_terms
            ),
        }
    }
    let mut rng = SplitMix64(1);
    let x: Vec<f32> = SIGNALS[0]
        .samples(4096)
        .iter()
        .map(|x| (x + 3e-3 * rng.normal()) as f32)
        .collect();
    one!(f32, "noisy M=60", x, 1e-5, 60);
}
fn main() {
    match std::env::args().nth(1).as_deref() {
        Some("accuracy") => accuracy(),
        Some("noise") => noise(),
        Some("timing") => timing(),
        Some("p32") => perturb32(std::env::args().nth(2).unwrap().parse().unwrap()),
        Some("t32") => timing32(),
        Some("perturb") => perturb(),
        _ => sweep(),
    }
}
