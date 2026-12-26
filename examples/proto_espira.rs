//! PROTOTYPE (#115), throwaway: ESPIRA-I and ESPIRA-II next to `Esprit` and
//! `FastEsprit`.
//!
//! ```text
//! cargo run --release --example proto_espira [SECTION]...
//! ```
//!
//! Sections: exact noise terms terms32 tol weights circle real below time.
//! Run `time` alone; the others use one thread per case.

use std::f64::consts::PI;
use std::time::Instant;

use mxpfit::proto_espira::{Elem, Options, Stop, Variant, Weights, conditions, fit};
use mxpfit::{Complex, Esprit, ExponentialSum, FastEsprit, Grid, Real, Scalar};

type C64 = Complex<f64>;

trait S: Scalar {
    const REAL: bool;
    fn of(z: C64) -> Self;
    fn wide(self) -> C64;
    fn rl(x: f64) -> Real<Self>;
    fn terms(sum: ExponentialSum<Complex<Real<Self>>>) -> Vec<(C64, C64)>;
    fn espira(samples: &[Self], o: Options) -> Result<Out, String>;
}
macro_rules! scalars {
    ($($t:ty, $r:ty, $real:literal, $of:expr, $wide:expr;)*) => {$(
        impl S for $t {
            const REAL: bool = $real;
            fn of(z: C64) -> Self { ($of)(z) }
            fn wide(self) -> C64 { ($wide)(self) }
            fn rl(x: f64) -> $r { x as $r }
            fn terms(sum: ExponentialSum<Complex<$r>>) -> Vec<(C64, C64)> {
                let (a, w) = sum.into_parts();
                let c = |z: &Complex<$r>| C64::new(z.re as f64, z.im as f64);
                a.iter().zip(&w).map(|(a, w)| (c(a), c(w))).collect()
            }
            fn espira(samples: &[Self], o: Options) -> Result<Out, String> {
                fn check<E: Elem>() {}
                check::<$r>();
                let f = fit::<$t>(samples, o)?;
                Ok(Out {
                    n_roots: f.roots.len(),
                    support: f.support,
                    dropped: f.dropped,
                    loop_residual: f.steps.last().map_or(0.0, |s| s.residual),
                    terms: Self::terms(f.sum),
                    roots: f.roots,
                })
            }
        }
    )*};
}
scalars! {
    f64, f64, true, |z: C64| z.re, |x: f64| C64::new(x, 0.0);
    f32, f32, true, |z: C64| z.re as f32, |x: f32| C64::new(x as f64, 0.0);
    Complex<f64>, f64, false, |z: C64| z, |x: C64| x;
    Complex<f32>, f32, false, |z: C64| Complex::new(z.re as f32, z.im as f32),
        |x: Complex<f32>| C64::new(x.re as f64, x.im as f64);
}

#[derive(Default, Clone)]
struct Out {
    terms: Vec<(C64, C64)>,
    roots: Vec<C64>,
    n_roots: usize,
    support: usize,
    dropped: usize,
    loop_residual: f64,
}

#[derive(Clone, Copy)]
enum Solver {
    Esprit,
    Fast,
    Espira(Variant, Weights, bool, usize),
}
use Solver::Espira;
use Variant::{I, II};
use Weights::{Cauchy, Vandermonde};

#[derive(Clone, Copy)]
enum Mode {
    Terms(usize),
    Tol(f64, usize),
    Sigma(f64, usize),
}

fn run<T: S>(solver: Solver, samples: &[T], mode: Mode) -> Result<Out, String> {
    let n = samples.len();
    let grid = Grid {
        x0: T::rl(0.0),
        delta: T::rl(1.0),
    };
    let single = size_of::<Real<T>>() == 4;
    let largest = samples.iter().map(|x| x.wide().norm()).fold(0.0, f64::max);
    let (max_terms, tol) = match mode {
        Mode::Terms(m) => (m, if single { 1e-9 } else { 1e-17 }),
        Mode::Tol(t, m) | Mode::Sigma(t, m) => (m, t),
    };
    let window = n / 2;
    let wrap = |sum| {
        let terms = T::terms(sum);
        Out {
            n_roots: terms.len(),
            terms,
            ..Default::default()
        }
    };
    match solver {
        Solver::Esprit => Esprit::<T>::new(n, window, max_terms)
            .and_then(|mut s| s.fit(samples, grid, T::rl(tol * largest)))
            .map(wrap)
            .map_err(|e| e.to_string()),
        Solver::Fast => FastEsprit::<T>::new(n, window, max_terms)
            .and_then(|mut s| s.fit(samples, grid, T::rl(tol)))
            .map(wrap)
            .map_err(|e| e.to_string()),
        Espira(variant, weights, symmetric, extra) => {
            let stop = match mode {
                Mode::Terms(m) => Stop::Fixed(m),
                Mode::Tol(tol, max_terms) => Stop::Residual { tol, max_terms },
                Mode::Sigma(tol, max_terms) => Stop::Singular { tol, max_terms },
            };
            T::espira(
                samples,
                Options {
                    variant,
                    stop,
                    weights,
                    symmetric,
                    extra,
                },
            )
        }
    }
}

fn eval(terms: &[(C64, C64)], t: f64) -> C64 {
    terms
        .iter()
        .map(|&(a, w)| (w.ln() - a * t).exp())
        .filter(|v| !v.is_nan())
        .sum()
}

/// Relative largest error at `per` points for each spacing, over the samples.
fn error(terms: &[(C64, C64)], n: usize, per: usize, f: &(dyn Fn(f64) -> C64 + Sync)) -> f64 {
    let (mut e, mut size) = (0.0f64, 0.0f64);
    for i in 0..=(n - 1) * per {
        let t = i as f64 / per as f64;
        let v = f(t);
        let d = (eval(terms, t) - v).norm();
        e = if d.is_finite() {
            e.max(d)
        } else {
            f64::INFINITY
        };
        size = size.max(v.norm());
    }
    e / size
}

fn residual<T: S>(terms: &[(C64, C64)], samples: &[T]) -> f64 {
    error(terms, samples.len(), 1, &|t| samples[t as usize].wide())
}

fn e1(x: f64) -> String {
    format!("{x:.1e}")
}

// The approximation cases, as functions of the index of the sample.

fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-4 {
        1.0 - x * x / 6.0
    } else {
        x.sin() / x
    }
}
fn inverse(k: f64) -> C64 {
    C64::new(1.0 / (1.0 + k / 120.0), 0.0)
}
fn bessel(k: f64) -> C64 {
    C64::new(libm::j0(100.0 * PI * k / 1030.0), 0.0)
}
fn dirichlet(k: f64) -> C64 {
    let t = k / 2000.0;
    let s = (PI * t).sin();
    let v = if s.abs() < 1e-9 {
        1.0
    } else {
        (101.0 * PI * t).sin() / (101.0 * s)
    };
    C64::new(v, 0.0)
}
fn sinc16(k: f64) -> C64 {
    C64::new(sinc(k / 16.0), 0.0)
}
fn gauss(k: f64) -> C64 {
    let x = k * 20.0 / 256.0;
    C64::new(x * x * (-x * x / 2.0).exp(), 0.0)
}
/// The Hankel function `H_0^(1)(1 + x)`.
fn hankel(k: f64) -> C64 {
    let x = 1.0 + k / 16.0;
    C64::new(libm::j0(x), libm::y0(x))
}
/// A complex Gaussian with a phase: no symmetry at all.
fn chirp(k: f64) -> C64 {
    let x = k * 12.0 / 256.0 - 4.0;
    C64::from_polar((-x * x / 2.0).exp(), 1.3 * x)
}

type Case = (&'static str, fn(f64) -> C64, usize, bool, usize);
const CASES: [Case; 7] = [
    ("1/(1+t)", inverse, 120, true, 12),
    ("J0(100 pi t)", bessel, 1030, true, 48),
    ("sinc", sinc16, 1024, true, 48),
    ("x^2 exp(-x^2/2)", gauss, 256, true, 32),
    ("H0(1+x), complex", hankel, 1024, false, 24),
    ("exp(-x^2/2+1.3ix), complex", chirp, 256, false, 32),
    ("Dirichlet D50", dirichlet, 2000, true, 60),
];

const SOLVERS: [(&str, Solver); 8] = [
    ("Esprit", Solver::Esprit),
    ("FastEsprit", Solver::Fast),
    ("I, V, pairs", Espira(I, Vandermonde, true, 0)),
    ("I, C, pairs", Espira(I, Cauchy, true, 0)),
    ("II, V, pairs", Espira(II, Vandermonde, true, 0)),
    (
        "II, V, pairs, +M",
        Espira(II, Vandermonde, true, usize::MAX),
    ),
    ("I, V, single", Espira(I, Vandermonde, false, 0)),
    ("II, V, single", Espira(II, Vandermonde, false, 0)),
];

/// `usize::MAX` stands for as many extra support points as terms.
fn with_extra(s: Solver, m: usize) -> Solver {
    match s {
        Espira(v, w, p, usize::MAX) => Espira(v, w, p, m),
        s => s,
    }
}

fn terms_case<T: S>(case: Case, targets: &[f64]) -> String {
    let (name, f, n, real, max) = case;
    let samples: Vec<T> = (0..n).map(|k| T::of(f(k as f64))).collect();
    let list: Vec<usize> = if n > 1500 {
        (8..=max).step_by(4).collect()
    } else {
        (1..=max).collect()
    };
    let scan = |s: Solver| -> Vec<(f64, f64)> {
        list.iter()
            .map(|&m| match run(with_extra(s, m), &samples, Mode::Terms(m)) {
                Ok(o) => (residual(&o.terms, &samples), error(&o.terms, n, 4, &f)),
                Err(_) => (f64::NAN, f64::NAN),
            })
            .collect()
    };
    let solvers: Vec<_> = SOLVERS
        .iter()
        .filter(|(l, _)| real || !l.contains("single"))
        .collect();
    let scans: Vec<_> = std::thread::scope(|sc| {
        let hs: Vec<_> = solvers.iter().map(|(_, s)| sc.spawn(|| scan(*s))).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut out = format!(
        "### {name}, N = {n}\n\nResidual (largest error at 4 points per spacing), by terms M\n\n| M |"
    );
    for (l, _) in &solvers {
        out += &format!(" {l} |");
    }
    out += &format!("\n|---|{}\n", "---|".repeat(solvers.len()));
    let shown = list.len().div_ceil(9).max(1);
    for (i, m) in list
        .iter()
        .enumerate()
        .filter(|(i, _)| (i + 1) % shown == 0)
    {
        out += &format!("| {m} |");
        for s in &scans {
            out += &format!(" {} ({}) |", e1(s[i].0), e1(s[i].1));
        }
        out += "\n";
    }
    out += "\nFewest terms with the residual at most\n\n| |";
    for (l, _) in &solvers {
        out += &format!(" {l} |");
    }
    out += &format!("\n|---|{}\n", "---|".repeat(solvers.len()));
    for &t in targets {
        out += &format!("| {t:.0e} |");
        for s in &scans {
            let m = s
                .iter()
                .position(|r| r.0 <= t)
                .map_or("-".into(), |i| list[i].to_string());
            out += &format!(" {m} |");
        }
        out += "\n";
    }
    out + "\n"
}

fn terms(single: bool) {
    let targets: &[f64] = if single {
        &[1e-2, 1e-3, 1e-4, 1e-5, 3e-6, 1e-6]
    } else {
        &[1e-3, 1e-5, 1e-7, 1e-9, 1e-11, 1e-12, 1e-13]
    };
    let out: Vec<String> = std::thread::scope(|sc| {
        let hs: Vec<_> = CASES
            .iter()
            .map(|&c| {
                sc.spawn(move || match (single, c.3) {
                    (false, true) => terms_case::<f64>(c, targets),
                    (false, false) => terms_case::<C64>(c, targets),
                    (true, true) => terms_case::<f32>(c, targets),
                    (true, false) => terms_case::<Complex<f32>>(c, targets),
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    println!(
        "## Approximation, {} precision\n\n{}",
        if single { "single" } else { "double" },
        out.concat()
    );
}

/// Largest relative errors of roots and weights, each true root matched with
/// the nearest computed one.
fn parameters(out: &Out, z: &[C64], w: &[C64]) -> (f64, f64) {
    let (mut ez, mut ew) = (0.0f64, 0.0f64);
    for (z, w) in z.iter().zip(w) {
        let near = out
            .terms
            .iter()
            .map(|&(a, v)| (((-a).exp() - z).norm(), (v - w).norm()))
            .min_by(|a, b| a.0.total_cmp(&b.0));
        let (dz, dw) = near.unwrap_or((f64::NAN, f64::NAN));
        ez = ez.max(dz);
        ew = ew.max(dw);
    }
    let big = |v: &[C64]| v.iter().map(|x| x.norm()).fold(0.0, f64::max);
    (ez / big(z), ew / big(w))
}

fn signal(z: &[C64], w: &[C64], k: f64) -> C64 {
    z.iter().zip(w).map(|(z, w)| w * (z.ln() * k).exp()).sum()
}

const ALL: [(&str, Solver); 6] = [
    ("Esprit", Solver::Esprit),
    ("FastEsprit", Solver::Fast),
    ("I, V", Espira(I, Vandermonde, true, 0)),
    ("I, C", Espira(I, Cauchy, true, 0)),
    ("II, V", Espira(II, Vandermonde, true, 0)),
    ("II, C", Espira(II, Cauchy, true, 0)),
];

fn exact_table<T: S>(name: &str, z: &[C64], w: &[C64], sizes: &[usize], tol: f64) {
    println!(
        "### {name}\n\n| N | solver | residual | e(z) | e(w) | with tol {tol:.0e}: terms | residual | e(z) |\n|---|---|---|---|---|---|---|---|"
    );
    for &n in sizes {
        let samples: Vec<T> = (0..n).map(|k| T::of(signal(z, w, k as f64))).collect();
        for (l, s) in ALL {
            let show = |o: Result<Out, String>| match o {
                Ok(o) => {
                    let (a, b) = parameters(&o, z, w);
                    (
                        o.n_roots.to_string(),
                        e1(residual(&o.terms, &samples)),
                        e1(a),
                        e1(b),
                    )
                }
                Err(e) => (e, "-".into(), "-".into(), "-".into()),
            };
            let a = show(run(s, &samples, Mode::Terms(z.len())));
            let b = show(run(s, &samples, Mode::Tol(tol, (n / 2 - 2).min(20))));
            println!(
                "| {n} | {l} | {} | {} | {} | {} | {} | {} |",
                a.1, a.2, a.3, b.0, b.1, b.2
            );
        }
    }
    println!();
}

fn c(re: f64, im: f64) -> C64 {
    C64::new(re, im)
}
fn real_weights(w: &[f64]) -> Vec<C64> {
    w.iter().map(|&w| c(w, 0.0)).collect()
}

fn exact() {
    println!("## Exact samples of the paper (N here is the number of samples, 2N there)\n");
    let z1 = [
        c(0.9856, -0.1628),
        c(0.9856, 0.1628),
        c(0.8976, -0.4305),
        c(0.8976, 0.4305),
        c(0.8127, -0.5690),
        c(0.8127, 0.5690),
    ];
    let w1 = real_weights(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let w6 = real_weights(&[6.0, 5.0, 4.0, 3.0, 2.0, 1.0]);
    let at = |v: [f64; 6]| v.map(|p| C64::from_polar(1.0, p / 1000.0)).to_vec();
    let z2 = at([7.0, 21.0, 200.0, 201.0, 53.0, 1000.0]);
    let z3 = at([200.0, 201.0, 202.0, 203.0, 204.0, 205.0]);
    exact_table::<C64>("Example 5.1, c64", &z1, &w1, &[60, 100], 1e-13);
    exact_table::<C64>("Example 5.2, c64", &z2, &w6, &[20, 40, 60], 1e-13);
    exact_table::<C64>("Example 5.3, c64", &z3, &w6, &[800, 1000, 1200], 1e-13);
    exact_table::<Complex<f32>>("Example 5.1, c32", &z1, &w1, &[60, 100], 1e-5);
    exact_table::<Complex<f32>>("Example 5.2, c32", &z2, &w6, &[20, 60], 1e-5);
    let zr = [
        c(0.95, 0.0),
        C64::from_polar(0.99, 0.4),
        C64::from_polar(0.99, -0.4),
        C64::from_polar(1.0, 1.3),
        C64::from_polar(1.0, -1.3),
    ];
    let wr = [
        c(1.0, 0.0),
        c(0.5, 0.2),
        c(0.5, -0.2),
        c(0.3, 0.0),
        c(0.3, 0.0),
    ];
    exact_table::<f64>(
        "Real: one real root and two pairs, f64",
        &zr,
        &wr,
        &[64, 129],
        1e-13,
    );
    exact_table::<f32>(
        "Real: one real root and two pairs, f32",
        &zr,
        &wr,
        &[64, 129],
        1e-5,
    );
}

struct Rng(u64);
impl Rng {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        (-2.0 * (1.0 - self.uniform()).ln()).sqrt() * (2.0 * PI * self.uniform()).cos()
    }
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Median and maximum over the draws, and the number of failures.
fn noisy_table<T: S>(
    name: &str,
    z: &[C64],
    w: &[C64],
    n: usize,
    draws: u64,
    noise: &(dyn Fn(&mut Rng, &[C64]) -> Vec<C64> + Sync),
) -> String {
    let mut out = format!(
        "### {name}, N = {n}\n\n| solver | e(z) median | max | e(w) median | max | error against the noiseless samples, median | max | failed |\n|---|---|---|---|---|---|---|---|\n"
    );
    let clean: Vec<C64> = (0..n).map(|k| signal(z, w, k as f64)).collect();
    let mut solvers = ALL.to_vec();
    solvers.push(("II, V, +M", Espira(II, Vandermonde, true, usize::MAX)));
    solvers.push(("II, V, +4M", Espira(II, Vandermonde, true, 4 * z.len())));
    if T::REAL {
        solvers.push(("I, V, single", Espira(I, Vandermonde, false, 0)));
        solvers.push(("II, V, single", Espira(II, Vandermonde, false, 0)));
        solvers.push((
            "II, V, single, +M",
            Espira(II, Vandermonde, false, usize::MAX),
        ));
    }
    for (l, s) in solvers {
        let (mut ez, mut ew, mut ef, mut failed) = (vec![], vec![], vec![], 0);
        for seed in 0..draws {
            let e = noise(&mut Rng(1000 + seed), &clean);
            let samples: Vec<T> = clean.iter().zip(&e).map(|(a, b)| T::of(a + b)).collect();
            match run(with_extra(s, z.len()), &samples, Mode::Terms(z.len())) {
                Ok(o) => {
                    let (a, b) = parameters(&o, z, w);
                    ez.push(a);
                    ew.push(b);
                    ef.push(error(&o.terms, n, 1, &|t| clean[t as usize]));
                }
                Err(_) => failed += 1,
            }
        }
        if ez.is_empty() {
            out += &format!("| {l} | - | - | - | - | - | - | {failed} |\n");
            continue;
        }
        let q = |v: &mut Vec<f64>| {
            let m = median(v);
            format!("{} | {}", e1(m), e1(v[v.len() - 1]))
        };
        out += &format!(
            "| {l} | {} | {} | {} | {failed} |\n",
            q(&mut ez),
            q(&mut ew),
            q(&mut ef)
        );
    }
    out + "\n"
}

fn noise() {
    println!("## Noisy samples, number of terms given\n");
    let z: Vec<C64> = [11.0, 21.0, 23.0, 203.0, 205.0, 279.0, 553.0, 1000.0]
        .map(|p| C64::from_polar(1.0, 2.0 * PI * p / 1000.0))
        .to_vec();
    let w = real_weights(&[4.0, 5.0, 4.0, 3.0, 2.0, 1.0, 2.0, 3.0]);
    let uniform = |r: &mut Rng, s: &[C64]| -> Vec<C64> {
        s.iter()
            .map(|_| c(20.0 * (r.uniform() - 0.5), 0.0))
            .collect()
    };
    let normal = |level: f64| {
        move |r: &mut Rng, s: &[C64]| -> Vec<C64> {
            let mean = s.iter().sum::<C64>() / s.len() as f64;
            let var = s.iter().map(|v| (v - mean).norm_sqr()).sum::<f64>() / s.len() as f64;
            s.iter()
                .map(|_| c(level * var.sqrt() * r.normal(), 0.0))
                .collect()
        }
    };
    let (half, small) = (normal(0.5), normal(1e-3));
    let mut zr = vec![];
    let mut wr = vec![];
    for (rho, p, a) in [
        (0.998, 0.21, 1.0),
        (0.999, 0.25, 0.7),
        (0.995, 1.1, 1.5),
        (1.0, 2.4, 0.4),
    ] {
        zr.extend([C64::from_polar(rho, p), C64::from_polar(rho, -p)]);
        wr.extend([c(a, 0.3), c(a, -0.3)]);
    }
    let (z, w, zr, wr) = (&z, &w, &zr, &wr);
    std::thread::scope(|sc| {
        let hs = [
            sc.spawn(|| {
                noisy_table::<C64>(
                    "Example 5.4, uniform noise in [-10, 10], c64",
                    z,
                    w,
                    1200,
                    10,
                    &uniform,
                )
            }),
            sc.spawn(|| {
                noisy_table::<C64>(
                    "Example 5.4, uniform noise in [-10, 10], c64",
                    z,
                    w,
                    1600,
                    10,
                    &uniform,
                )
            }),
            sc.spawn(|| {
                noisy_table::<C64>(
                    "Example 5.5, normal noise of 0.5 std, c64",
                    z,
                    w,
                    1200,
                    10,
                    &half,
                )
            }),
            sc.spawn(|| {
                noisy_table::<C64>(
                    "Example 5.5, normal noise of 0.5 std, c64",
                    z,
                    w,
                    1600,
                    10,
                    &half,
                )
            }),
            sc.spawn(|| {
                noisy_table::<C64>(
                    "Signal of 5.4, normal noise of 1e-3 std, c64",
                    z,
                    w,
                    1200,
                    10,
                    &small,
                )
            }),
            sc.spawn(|| {
                noisy_table::<Complex<f32>>(
                    "Signal of 5.4, normal noise of 1e-3 std, c32",
                    z,
                    w,
                    1200,
                    10,
                    &small,
                )
            }),
            sc.spawn(|| {
                noisy_table::<f64>(
                    "Four real pairs, normal noise of 0.5 std, f64",
                    zr,
                    wr,
                    1024,
                    20,
                    &half,
                )
            }),
            sc.spawn(|| {
                noisy_table::<f64>(
                    "Four real pairs, normal noise of 1e-3 std, f64",
                    zr,
                    wr,
                    1024,
                    20,
                    &small,
                )
            }),
            sc.spawn(|| {
                noisy_table::<f64>(
                    "Four real pairs, normal noise of 1e-3 std, f64",
                    zr,
                    wr,
                    200,
                    20,
                    &small,
                )
            }),
        ];
        for h in hs {
            print!("{}", h.join().unwrap());
        }
    });
}

fn tol_case<T: S>((name, f, n, _, max): Case, tols: &[f64]) -> String {
    let samples: Vec<T> = (0..n).map(|k| T::of(f(k as f64))).collect();
    let mut out = format!(
        "### {name}, N = {n}, at most {max} terms\n\nTerms / residual\n\n| tol | Esprit (eps = tol max f) | FastEsprit (eps = tol) | I, V, residual rule | I, V, sigma rule | II, V, residual rule | II, V, sigma rule |\n|---|---|---|---|---|---|---|\n"
    );
    for &t in tols {
        out += &format!("| {t:.0e} |");
        for (s, m) in [
            (Solver::Esprit, Mode::Tol(t, max)),
            (Solver::Fast, Mode::Tol(t, max)),
            (Espira(I, Vandermonde, true, 0), Mode::Tol(t, max)),
            (Espira(I, Vandermonde, true, 0), Mode::Sigma(t, max)),
            (Espira(II, Vandermonde, true, 0), Mode::Tol(t, max)),
            (Espira(II, Vandermonde, true, 0), Mode::Sigma(t, max)),
        ] {
            out += &match run(s, &samples, m) {
                Ok(o) => format!(" {} / {} |", o.n_roots, e1(residual(&o.terms, &samples))),
                Err(e) => format!(" {e} |"),
            };
        }
        out += "\n";
    }
    out + "\n"
}

fn tol() {
    println!("## The number of terms found from a tolerance\n");
    let double = [1e-4, 1e-6, 1e-8, 1e-10, 1e-12, 1e-14, 1e-16];
    let single = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7];
    std::thread::scope(|sc| {
        let hs: Vec<_> = CASES[..6]
            .iter()
            .map(|&k| {
                sc.spawn(move || {
                    (
                        if k.3 {
                            tol_case::<f64>(k, &double)
                        } else {
                            tol_case::<C64>(k, &double)
                        },
                        if k.3 {
                            tol_case::<f32>(k, &single)
                        } else {
                            tol_case::<Complex<f32>>(k, &single)
                        },
                    )
                })
            })
            .collect();
        let r: Vec<_> = hs.into_iter().map(|h| h.join().unwrap()).collect();
        for (d, _) in &r {
            print!("{d}");
        }
        println!("Single precision\n");
        for (_, s) in &r {
            print!("{s}");
        }
    });
}

fn weights() {
    println!("## Weights: Cauchy system against the scaled dense solve\n");
    println!(
        "Same roots in both columns. Condition numbers in the 2-norm (computed in f64, so capped near 1e16).\n"
    );
    println!(
        "| case | M | variant | max growth | min abs(1 - z^N) | cond V scaled | cond V | cond C | residual V | residual C | f32: residual V | residual C |\n|---|---|---|---|---|---|---|---|---|---|---|---|"
    );
    let list: [(Case, &[usize]); 6] = [
        (CASES[0], &[5]),
        (CASES[1], &[16, 28]),
        (CASES[2], &[12, 24]),
        (CASES[3], &[8, 14]),
        (CASES[4], &[8, 14]),
        (CASES[6], &[24, 36, 44, 52]),
    ];
    fn pair<T: S>(f: fn(f64) -> C64, n: usize, m: usize, v: Variant) -> (Vec<C64>, String, String) {
        let samples: Vec<T> = (0..n).map(|k| T::of(f(k as f64))).collect();
        let mut roots = vec![];
        let mut r = |w| match run(Espira(v, w, true, 0), &samples, Mode::Terms(m)) {
            Ok(o) => {
                roots = o.roots.clone();
                e1(residual(&o.terms, &samples))
            }
            Err(e) => e,
        };
        let (c, a) = (r(Cauchy), r(Vandermonde));
        (roots, a, c)
    }
    std::thread::scope(|sc| {
        let mut hs = vec![];
        for (case, ms) in list {
            for &m in ms {
                for v in [I, II] {
                    hs.push(sc.spawn(move || {
                        let (name, f, n, real, _) = case;
                        let (d, s) = if real {
                            (pair::<f64>(f, n, m, v), pair::<f32>(f, n, m, v))
                        } else {
                            (pair::<C64>(f, n, m, v), pair::<Complex<f32>>(f, n, m, v))
                        };
                        let growth =
                            d.0.iter()
                                .map(|z| z.norm().powi(n as i32 - 1))
                                .fold(0.0, f64::max);
                        let gap =
                            d.0.iter()
                                .map(|z| (1.0 - (z.ln() * n as f64).exp()).norm())
                                .fold(f64::MAX, f64::min);
                        let k = conditions(n, &d.0);
                        format!(
                            "| {name} | {m} | {v:?} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
                            e1(growth),
                            e1(gap),
                            e1(k[0]),
                            e1(k[1]),
                            e1(k[2]),
                            d.1,
                            d.2,
                            s.1,
                            s.2
                        )
                    }));
                }
            }
        }
        for h in hs {
            println!("{}", h.join().unwrap());
        }
    });
    println!();
}

fn circle_row<T: S>(name: &str, n: usize, tol: f64, f: &(dyn Fn(f64) -> C64 + Sync)) {
    let samples: Vec<T> = (0..n).map(|k| T::of(f(k as f64))).collect();
    print!("| {name} | {n} |");
    for (_, s) in ALL {
        match run(s, &samples, Mode::Tol(tol, 12)) {
            Ok(o) => print!(" {} / {} |", o.n_roots, e1(residual(&o.terms, &samples))),
            Err(e) => print!(" {e} |"),
        }
    }
    println!();
}

fn circle() {
    println!(
        "## Prony roots with z^N = 1 and close to it: terms / residual, residual rule, at most 12 terms\n"
    );
    println!(
        "| samples | N | Esprit | FastEsprit | I, V | I, C | II, V | II, C |\n|---|---|---|---|---|---|---|---|"
    );
    fn block<T: S>(tag: &str, tol: f64) {
        let r = |name: &str, n, f: &(dyn Fn(f64) -> C64 + Sync)| {
            circle_row::<T>(&format!("{tag} {name}"), n, tol, f)
        };
        r("constant", 64, &|_| c(1.0, 0.0));
        r("constant", 65, &|_| c(1.0, 0.0));
        r("(-1)^k", 64, &|k| c((PI * k).cos(), 0.0));
        r("(-1)^k", 65, &|k| c((PI * k).cos(), 0.0));
        let on = |k: f64| C64::from_polar(1.0, 2.0 * PI * 7.0 * k / 64.0);
        r("one mode on the grid", 64, &|k| {
            on(k) + if T::REAL { on(-k) } else { c(0.0, 0.0) }
        });
        r("constant + 0.9^k", 64, &|k| c(1.0 + 0.9f64.powf(k), 0.0));
        r("constant + 1e-3 cos on the grid + 0.9^k", 64, &|k| {
            on(k) * 1e-3 + on(-k) * 1e-3 + 1.0 + 0.9f64.powf(k)
        });
        for d in [1e-1, 1e-3, 1e-6, 1e-9] {
            r(&format!("0.95^k + mode {d:.0e} off the grid"), 64, &|k| {
                let p = 2.0 * PI * (7.0 + d) * k / 64.0;
                c(0.95f64.powf(k), 0.0)
                    + if T::REAL {
                        c(p.cos(), 0.0)
                    } else {
                        C64::from_polar(1.0, p)
                    }
            });
        }
    }
    block::<f64>("f64", 1e-12);
    block::<C64>("c64", 1e-12);
    block::<f32>("f32", 1e-5);
    block::<Complex<f32>>("c32", 1e-5);
    println!();
}

/// The largest distance of a root to the nearest conjugate of a root, and
/// the largest imaginary part of the sum on the grid.
fn symmetry(o: &Out, n: usize) -> (f64, f64) {
    let z: Vec<C64> = o.terms.iter().map(|&(a, _)| (-a).exp()).collect();
    let pairs = z
        .iter()
        .map(|a| {
            z.iter()
                .map(|b| (a.conj() - b).norm())
                .fold(f64::MAX, f64::min)
        })
        .fold(0.0, f64::max);
    let im = (0..n)
        .map(|k| eval(&o.terms, k as f64).im.abs())
        .fold(0.0, f64::max);
    (pairs, im)
}

fn real_case<T: S>(tag: &str, name: &str, n: usize, ms: &[usize], f: &(dyn Fn(f64) -> C64 + Sync)) {
    let samples: Vec<T> = (0..n).map(|k| T::of(f(k as f64))).collect();
    let largest = samples.iter().map(|x| x.wide().norm()).fold(0.0, f64::max);
    for &m in ms {
        for (l, s) in [
            ("I, pairs", Espira(I, Vandermonde, true, 0)),
            ("I, single", Espira(I, Vandermonde, false, 0)),
            ("II, pairs", Espira(II, Vandermonde, true, 0)),
            ("II, single", Espira(II, Vandermonde, false, 0)),
        ] {
            match run(s, &samples, Mode::Terms(m)) {
                Ok(o) => {
                    let (p, im) = symmetry(&o, n);
                    let tiny = 1e-6;
                    let neg = o
                        .roots
                        .iter()
                        .filter(|z| z.re < 0.0 && z.im.abs() < tiny * z.norm())
                        .count();
                    let between = error(&o.terms, n, 8, f);
                    println!(
                        "| {tag} {name} | {n} | {m} | {l} | {} | {} | {} | {} | {} | {} | {neg} |",
                        o.support,
                        o.n_roots,
                        e1(residual(&o.terms, &samples)),
                        e1(between),
                        e1(p),
                        e1(im / largest)
                    );
                }
                Err(e) => println!("| {tag} {name} | {n} | {m} | {l} | {e} |"),
            }
        }
    }
}

fn real() {
    println!(
        "## Real samples: selection in pairs with real arithmetic, against one at a time in complex arithmetic\n"
    );
    println!(
        "| samples | N | M | variant | support points | roots | residual | error at 8 points per spacing | distance from conjugate symmetry | imaginary part of the sum | negative real roots |\n|---|---|---|---|---|---|---|---|---|---|---|"
    );
    let noise: Vec<f64> = {
        let mut r = Rng(7);
        (0..2000).map(|_| r.normal()).collect()
    };
    let noisy = |level: f64| {
        let noise = noise.clone();
        move |k: f64| {
            let v = 0.95f64.powf(k) + (0.4 * k).cos() * 0.99f64.powf(k) + 0.6 * (1.3 * k).cos();
            // Noise belongs to the samples; between them it is interpolated.
            let i = k.floor() as usize;
            let t = k - k.floor();
            c(v + level * (noise[i] * (1.0 - t) + noise[i + 1] * t), 0.0)
        }
    };
    let alt = |k: f64| c((PI * k).cos() * 0.98f64.powf(k) + 2.0 * 0.9f64.powf(k), 0.0);
    real_case::<f64>("f64", "sinc", 1024, &[8, 9, 16, 17], &sinc16);
    real_case::<f64>("f64", "x^2 exp(-x^2/2)", 256, &[6, 7, 10, 11], &gauss);
    real_case::<f64>("f64", "J0", 1030, &[20, 21], &bessel);
    real_case::<f64>("f64", "5 roots, noise 1e-2", 64, &[5, 6, 8], &noisy(1e-2));
    real_case::<f64>("f64", "5 roots, noise 1e-2", 65, &[5, 6, 8], &noisy(1e-2));
    real_case::<f64>("f64", "(-0.98)^k + 2 0.9^k", 64, &[2, 3], &alt);
    real_case::<f64>("f64", "(-0.98)^k + 2 0.9^k", 65, &[2, 3], &alt);
    real_case::<f32>("f32", "sinc", 1024, &[8, 9], &sinc16);
    real_case::<f32>("f32", "5 roots, noise 1e-2", 64, &[5, 6], &noisy(1e-2));
    println!();
}

fn below() {
    println!(
        "## A tolerance below the noise: five real roots, N = 512, at most 40 terms, 10 draws\n"
    );
    println!(
        "Medians. The error is against the noiseless samples; spurious terms are those beyond five.\n"
    );
    println!(
        "| scalar | noise | tol | solver | terms | error | largest error | e(z) | max growth | failed |\n|---|---|---|---|---|---|---|---|---|---|"
    );
    let z = [
        c(0.95, 0.0),
        C64::from_polar(0.99, 0.4),
        C64::from_polar(0.99, -0.4),
        C64::from_polar(1.0, 1.3),
        C64::from_polar(1.0, -1.3),
    ];
    let w = real_weights(&[1.0, 0.5, 0.5, 0.3, 0.3]);
    fn rows<T: S>(tag: &str, z: &[C64], w: &[C64], grid: &[(f64, f64)]) -> String {
        let n = 512;
        let clean: Vec<C64> = (0..n).map(|k| signal(z, w, k as f64)).collect();
        let mut out = String::new();
        for &(noise, tol) in grid {
            for (l, s, m) in [
                ("Esprit", Solver::Esprit, Mode::Tol(tol, 40)),
                ("FastEsprit", Solver::Fast, Mode::Tol(tol, 40)),
                (
                    "I, V, residual",
                    Espira(I, Vandermonde, true, 0),
                    Mode::Tol(tol, 40),
                ),
                (
                    "I, V, sigma",
                    Espira(I, Vandermonde, true, 0),
                    Mode::Sigma(tol, 40),
                ),
                (
                    "II, V, residual",
                    Espira(II, Vandermonde, true, 0),
                    Mode::Tol(tol, 40),
                ),
                (
                    "II, V, sigma",
                    Espira(II, Vandermonde, true, 0),
                    Mode::Sigma(tol, 40),
                ),
            ] {
                let (mut t, mut e, mut p, mut g, mut failed) = (vec![], vec![], vec![], vec![], 0);
                for seed in 0..10 {
                    let mut r = Rng(seed);
                    let samples: Vec<T> = clean
                        .iter()
                        .map(|v| T::of(v + noise * r.normal()))
                        .collect();
                    match run(s, &samples, m) {
                        Ok(o) => {
                            t.push(o.n_roots as f64);
                            e.push(error(&o.terms, n, 1, &|t| clean[t as usize]));
                            p.push(parameters(&o, z, w).0);
                            g.push(
                                o.terms
                                    .iter()
                                    .map(|(a, _)| (-a.re * (n - 1) as f64).exp())
                                    .fold(0.0, f64::max),
                            );
                        }
                        Err(_) => failed += 1,
                    }
                }
                if t.is_empty() {
                    t.push(f64::NAN);
                    e.push(f64::NAN);
                    p.push(f64::NAN);
                    g.push(f64::NAN);
                }
                let me = median(&mut e);
                out += &format!(
                    "| {tag} | {noise:.0e} | {tol:.0e} | {l} | {} | {} | {} | {} | {} | {failed} |\n",
                    median(&mut t),
                    e1(me),
                    e1(e[e.len() - 1]),
                    e1(median(&mut p)),
                    e1(median(&mut g))
                );
            }
        }
        out
    }
    let (z, w) = (&z[..], &w[..]);
    std::thread::scope(|sc| {
        let a: Vec<_> = [
            (1e-3, 1e-1),
            (1e-3, 1e-2),
            (1e-3, 1e-3),
            (1e-3, 1e-4),
            (1e-3, 1e-8),
        ]
        .map(|p| sc.spawn(move || rows::<f64>("f64", z, w, &[p])))
        .into_iter()
        .collect();
        let b = sc.spawn(|| rows::<f32>("f32", z, w, &[(1e-3, 1e-2), (1e-3, 1e-5), (0.0, 1e-7)]));
        for h in a {
            print!("{}", h.join().unwrap());
        }
        print!("{}", b.join().unwrap());
    });
    println!();
}

fn time() {
    println!("## Time of one fit in ms (median of 3 or more, one thread, setup included)\n");
    println!(
        "Samples: M / 2 damped real pairs with noise of 1e-9, M terms given. FastEsprit with eps = 1e-7, Esprit with the window N / 2.\n"
    );
    println!(
        "| N | M | FastEsprit | Esprit | I | II | I, complex arithmetic |\n|---|---|---|---|---|---|---|"
    );
    let ms = |solver: Solver, samples: &[f64], mode: Mode| -> String {
        let start = Instant::now();
        let mut v = vec![];
        let mut last = Ok(Out::default());
        while v.len() < 3 || (v.len() < 25 && start.elapsed().as_secs_f64() < 0.1) {
            let t = Instant::now();
            last = run(solver, samples, mode);
            v.push(t.elapsed().as_secs_f64() * 1e3);
        }
        let note = match last {
            Ok(o) => e1(residual(&o.terms, samples)),
            Err(e) => e,
        };
        format!("{:.3} ({note})", median(&mut v))
    };
    let build = |n: usize, m: usize| -> Vec<f64> {
        let mut r = Rng(3);
        (0..n)
            .map(|k| {
                let k = k as f64;
                (0..m / 2)
                    .map(|j| {
                        let j = j as f64 + 1.0;
                        (-(j * 3.0 / n as f64) * k).exp() * (2.8 * j / (m as f64 / 2.0) * k).cos()
                    })
                    .sum::<f64>()
                    + 1e-9 * r.normal()
            })
            .collect()
    };
    for log in [8, 10, 12, 14, 16] {
        let n = 1usize << log;
        for m in [8, 16, 32, 64] {
            if n * m * m * m > (1usize << 31) || 4 * m > n {
                continue;
            }
            let s = build(n, m);
            let esprit = if n <= 2048 {
                ms(Solver::Esprit, &s, Mode::Terms(m))
            } else {
                "-".into()
            };
            println!(
                "| {n} | {m} | {} | {esprit} | {} | {} | {} |",
                ms(Solver::Fast, &s, Mode::Tol(1e-7, m)),
                ms(Espira(I, Vandermonde, true, 0), &s, Mode::Terms(m)),
                ms(Espira(II, Vandermonde, true, 0), &s, Mode::Terms(m)),
                ms(Espira(I, Vandermonde, false, 0), &s, Mode::Terms(m))
            );
        }
    }
    println!();
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    for a in &args {
        match a.as_str() {
            "exact" => exact(),
            "noise" => noise(),
            "terms" => terms(false),
            "terms32" => terms(true),
            "tol" => tol(),
            "weights" => weights(),
            "circle" => circle(),
            "real" => real(),
            "below" => below(),
            "time" => time(),
            other => panic!("unknown section {other}"),
        }
    }
}
