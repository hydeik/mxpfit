//! PROTOTYPE (#125), throwaway: the precision ESPIRA computes in for samples in
//! single precision. `cargo run --release --example proto_espira_precision`
#![allow(clippy::type_complexity)]

use mxpfit::proto_espira::*;
use mxpfit::{Complex, FastEsprit, Grid};
use std::f64::consts::PI;
use std::time::Instant;
type C64 = Complex<f64>;
type C32 = Complex<f32>;
fn eval(terms: &[(C64, C64)], t: f64) -> C64 {
    terms
        .iter()
        .map(|&(a, w)| (w.ln() - a * t).exp())
        .filter(|v| !v.is_nan())
        .sum()
}
fn residual(terms: &[(C64, C64)], s: &[C64]) -> f64 {
    let m = s.iter().map(|x| x.norm()).fold(0.0, f64::max);
    s.iter()
        .enumerate()
        .map(|(k, v)| (eval(terms, k as f64) - v).norm())
        .fold(0.0, f64::max)
        / m
}
fn round(t: &[(C64, C64)]) -> Vec<(C64, C64)> {
    let r = |z: C64| C64::new(z.re as f32 as f64, z.im as f32 as f64);
    t.iter().map(|&(a, w)| (r(a), r(w))).collect()
}
struct F {
    terms: Vec<(C64, C64)>,
    roots: Vec<C64>,
    set: Vec<usize>,
}
fn go32(s: &[C64], real: bool, o: Options) -> Result<F, String> {
    macro_rules! f {
        ($v:expr) => {{
            let f = fit(&$v, o)?;
            let (a, w) = f.sum.into_parts();
            let c = |z: &C32| C64::new(z.re as f64, z.im as f64);
            Ok(F {
                terms: a.iter().zip(&w).map(|(a, w)| (c(a), c(w))).collect(),
                roots: f.roots,
                set: f.set,
            })
        }};
    }
    if real {
        f!(s.iter().map(|z| z.re as f32).collect::<Vec<_>>())
    } else {
        f!(s.iter()
            .map(|z| C32::new(z.re as f32, z.im as f32))
            .collect::<Vec<_>>())
    }
}
fn go64(s: &[C64], real: bool, o: Options) -> Result<F, String> {
    macro_rules! f {
        ($v:expr) => {{
            let f = fit(&$v, o)?;
            let (a, w) = f.sum.into_parts();
            Ok(F {
                terms: a.into_iter().zip(w).collect(),
                roots: f.roots,
                set: f.set,
            })
        }};
    }
    if real {
        f!(s.iter().map(|z| z.re).collect::<Vec<_>>())
    } else {
        f!(s.to_vec())
    }
}
fn show(r: Result<(usize, f64), String>) -> String {
    match r {
        Ok((n, e)) => format!("{n} / {e:.1e}"),
        Err(e) => e,
    }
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

fn growth() {
    println!("\n## Dirichlet kernel, ESPIRA-I, all f64, eps = 1e-4\n");
    let (_, f, n, _, _) = CASES[6];
    let s: Vec<C64> = round(
        &(0..n)
            .map(|k| (f(k as f64), C64::default()))
            .collect::<Vec<_>>(),
    )
    .iter()
    .map(|x| x.0)
    .collect();
    let o = Options {
        variant: Variant::I,
        stop: Stop::Residual {
            tol: 1e-4,
            max_terms: 44,
        },
        weights: Weights::Vandermonde,
        symmetric: true,
        extra: 0,
    };
    let t = go64(&s, true, o).unwrap().terms;
    let r = round(&t);
    let mut v: Vec<_> = t
        .iter()
        .zip(&r)
        .map(|(a, b)| {
            (
                (-(a.0.re) * (n - 1) as f64) / 10f64.ln(),
                a.1.norm(),
                b.1.norm(),
            )
        })
        .collect();
    v.sort_by(|a, b| b.0.total_cmp(&a.0));
    println!("| log10 growth | weight f64 | weight f32 |\n|---|---|---|");
    for x in v {
        println!("| {:.1} | {:.1e} | {:.1e} |", x.0, x.1, x.2);
    }
    let ex: Vec<_> = t.iter().zip(&r).map(|(a, b)| (b.0, a.1)).collect();
    println!(
        "\nResidual: rounded exponents only {:.1e}, both {:.1e}",
        residual(&ex, &s),
        residual(&r, &s)
    );
    let bound = -(f32::MIN_POSITIVE as f64).ln();
    let kept: Vec<C64> = t
        .iter()
        .filter(|a| -a.0.re * (n - 1) as f64 <= bound)
        .map(|a| (-a.0).exp())
        .collect();
    println!(
        "\nWith the f32 growth bound: {} of {} roots kept, residual {:.1e}",
        kept.len(),
        t.len(),
        residual(&round(&weights64(&kept, &s).unwrap()), &s)
    );
}
fn case((name, f, n, real, max): Case) -> String {
    let u = f32::EPSILON as f64;
    let mut out = String::new();
    // Samples as an f32 user has them.
    let s: Vec<C64> = round(
        &(0..n)
            .map(|k| (f(k as f64), C64::default()))
            .collect::<Vec<_>>(),
    )
    .iter()
    .map(|x| x.0)
    .collect();
    out += &format!(
        "\n### {name}, N = {n}, max {max}\n\n| variant | eps | FastEsprit f32 | all f32 | weights f64 | roots+weights f64 | all f64 | all f64, not rounded | all f64, rank cut f64 u | f64 below floor |\n|---|---|---|---|---|---|---|---|---|---|\n"
    );
    for v in [Variant::I, Variant::II] {
        for eps in [1e-3, 1e-4, 100.0 * u] {
            let o = Options {
                variant: v,
                stop: Stop::Residual {
                    tol: eps,
                    max_terms: max,
                },
                weights: Weights::Vandermonde,
                symmetric: true,
                extra: 0,
            };
            let fast = {
                let g = Grid {
                    x0: 0.0f32,
                    delta: 1.0,
                };
                let c = |z: &C32| C64::new(z.re as f64, z.im as f64);
                macro_rules! q {
                    ($t:ty, $v:expr) => {{
                        let mut q = FastEsprit::<$t>::new(n, n / 2, max).unwrap();
                        q.fit(&$v, g, eps as f32)
                            .map(|s| {
                                let (a, w) = s.into_parts();
                                a.iter()
                                    .zip(&w)
                                    .map(|(a, w)| (c(a), c(w)))
                                    .collect::<Vec<_>>()
                            })
                            .map_err(|e| e.to_string())
                    }};
                }
                if real {
                    q!(f32, s.iter().map(|z| z.re as f32).collect::<Vec<_>>())
                } else {
                    q!(
                        C32,
                        s.iter()
                            .map(|z| C32::new(z.re as f32, z.im as f32))
                            .collect::<Vec<_>>()
                    )
                }
            };
            let r = |t: &[(C64, C64)]| (t.len(), residual(t, &s));
            RANK_U.set(u);
            let a = go32(&s, real, o);
            let b = a
                .as_ref()
                .map_err(|e| e.clone())
                .and_then(|a| weights64(&a.roots, &s))
                .map(|t| r(&round(&t)));
            RANK_U.set(u);
            let c = a
                .as_ref()
                .map_err(|e| e.clone())
                .and_then(|a| {
                    FORCED.set(Some(a.set.clone()));
                    let x = go64(&s, real, o);
                    FORCED.set(None);
                    x
                })
                .map(|t| r(&round(&t.terms)));
            let d = go64(&s, real, o);
            RANK_U.set(f64::EPSILON);
            let e = go64(&s, real, o).map(|t| r(&round(&t.terms)));
            let low = Options {
                stop: Stop::Residual {
                    tol: 100.0 * f64::EPSILON,
                    max_terms: max,
                },
                ..o
            };
            let l = if eps < 5e-5 {
                show(go64(&s, real, low).map(|t| r(&round(&t.terms))))
            } else {
                String::new()
            };
            out += &format!(
                "| {v:?} | {eps:.0e} | {} | {} | {} | {} | {} | {} | {} | {l} |\n",
                show(fast.map(|t| r(&t))),
                show(a.map(|t| r(&t.terms))),
                show(b),
                show(c),
                show(
                    d.as_ref()
                        .map(|t| r(&round(&t.terms)))
                        .map_err(|e| e.clone())
                ),
                show(d.map(|t| r(&t.terms))),
                show(e)
            );
        }
    }
    out
}
fn main() {
    let mut cases: Vec<Case> = CASES.to_vec();
    cases[6].4 = 44;
    fn sinc_long(k: f64) -> C64 {
        C64::new(sinc(k / 64.0), 0.0)
    }
    fn mode(k: f64) -> C64 {
        C64::new(
            (2.9 * k).cos() * (-k / 4096.0).exp() + 0.5 * (1.3 * k).cos(),
            0.0,
        )
    }
    cases.push(("sinc, long", sinc_long, 4096, true, 32));
    cases.push(("two fast modes", mode, 4096, true, 12));
    println!("## Terms / residual");
    std::thread::scope(|sc| {
        let hs: Vec<_> = cases.iter().map(|&c| sc.spawn(move || case(c))).collect();
        for h in hs {
            print!("{}", h.join().unwrap());
        }
    });
    growth();
    println!("\n## Time, sinc, 20 terms, best of 5, ms (f32, f64)\n");
    for n in [1024, 4096] {
        for real in [true, false] {
            for v in [Variant::I, Variant::II] {
                let s: Vec<C64> = (0..n)
                    .map(|k| C64::new(sinc(k as f64 / 16.0) as f32 as f64, 0.0))
                    .collect();
                let o = Options {
                    variant: v,
                    stop: Stop::Fixed(20),
                    weights: Weights::Vandermonde,
                    symmetric: true,
                    extra: 0,
                };
                let t = |f: &dyn Fn()| {
                    (0..5)
                        .map(|_| {
                            let t = Instant::now();
                            f();
                            t.elapsed().as_secs_f64() * 1e3
                        })
                        .fold(f64::MAX, f64::min)
                };
                println!(
                    "N {n} real {real} {v:?}: {:.1} {:.1}",
                    t(&|| {
                        go32(&s, real, o).ok();
                    }),
                    t(&|| {
                        go64(&s, real, o).ok();
                    })
                );
            }
        }
    }
}
