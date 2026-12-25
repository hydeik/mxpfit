//! Throwaway audit of the sums over long vectors for #86 (diagnostic branch
//! only).
//!
//! Usage: audit_86 fast|plain f32|c32|f64 sinc|gauss|noisy eps trials window n...
//!
//! `window` 0 is `n / 2`. The complex samples are those of the case times
//! `exp(0.3 i k)`. `DIAG_MEASURE` prints one `[SUM-86]` line per sum and fit,
//! `DIAG_WIDE=norm,gs,...` takes sums in double precision (see `src/diag.rs`).
use mxpfit::{Esprit, FastEsprit, Grid};
use num_complex::Complex;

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
}

/// The cases of `scan_85`.
fn case(name: &str, n: usize, trial: u64) -> (Vec<f64>, f64, usize) {
    use std::f64::consts::PI;
    match name {
        "sinc" => {
            let f = |x: f64| if x == 0.0 { 1.0 } else { x.sin() / x };
            ((0..n).map(|k| f(k as f64 / 16.0)).collect(), 1.0 / 16.0, 500)
        }
        "gauss" => {
            let h = 20.0 / n as f64;
            let f = |x: f64| x * x * (-x * x / 2.0).exp();
            ((0..n).map(|k| f(k as f64 * h)).collect(), h, 500)
        }
        "noisy" => {
            let mut rng = SplitMix64(1_000_000 * trial + n as u64);
            let f = |k: usize| {
                34.0 + 600.0 * (PI * (k % 8) as f64 / 4.0).cos()
                    + 2.0 * (PI * (k % 4) as f64 / 2.0).cos()
                    + 6.0 * rng.uniform()
                    - 3.0
            };
            ((0..n).map(f).collect(), 1.0, 5)
        }
        other => panic!("unknown case {other}"),
    }
}

macro_rules! run {
    ($t:ty, $r:ty, $of:expr, $args:expr) => {{
        let args: &[String] = $args;
        let (name, eps) = (args[2].as_str(), args[3].parse::<f64>().unwrap());
        let (trials, window) = (args[4].parse::<u64>().unwrap(), args[5].parse::<usize>().unwrap());
        for n in args[6..].iter().map(|n| n.parse::<usize>().unwrap()) {
            for trial in 0..trials {
                let (exact, h, many) = case(name, n, trial);
                let window = if window == 0 { n / 2 } else { window };
                let many = many.min(window);
                let samples: Vec<$t> = exact.iter().enumerate().map(|(k, &x)| $of(k, x)).collect();
                let size = exact.iter().fold(0.0f64, |a, x| a.max(x.abs()));
                let grid = Grid::<$r> { x0: 0.0, delta: h as $r };
                let (fit, path) = if args[0] == "fast" {
                    let mut solver = FastEsprit::<$t>::new(n, window, many).unwrap();
                    let mut best = f64::MAX;
                    if std::env::var_os("SUM_TIME").is_some() {
                        for _ in 0..7 { let t = std::time::Instant::now(); let _ = solver.fit(&samples, grid, eps as $r); best = best.min(t.elapsed().as_secs_f64()); }
                        eprintln!("FIT {name} {n} {:.1} ms", best * 1e3);
                    }
                    let fit = solver.fit(&samples, grid, eps as $r);
                    let info = solver.last_fit().map(|i| (i.lanczos_rank, i.weights_solve));
                    (fit, format!("{info:?}"))
                } else {
                    let mut solver = Esprit::<$t>::new(n, window, many).unwrap();
                    (solver.fit(&samples, grid, eps as $r), "plain".to_owned())
                };
                mxpfit::diag_report();
                let head = format!("RESULT {} {} {name} {eps:e} {n} {trial}", args[0], args[1]);
                match fit {
                    Ok(sum) => {
                        let terms: Vec<_> = (sum.as_ref().terms())
                            .map(|(a, w)| [a.re as f64, a.im as f64, w.re as f64, w.im as f64])
                            .collect();
                        let error = (0..n)
                            .step_by(1 + n / 40_000)
                            .map(|k| {
                                let x = k as f64 * h;
                                let value: Complex<f64> = terms
                                    .iter()
                                    .map(|[ar, ai, wr, wi]| {
                                        Complex::new(*wr, *wi) * Complex::new(-ar * x, -ai * x).exp()
                                    })
                                    .sum();
                                let s = Complex::<f64>::from(Wide(samples[k]));
                                // The sum of a real fit is its real part.
                                if s.im == 0.0 && args[1] != "c32" {
                                    (value.re - s.re).abs()
                                } else {
                                    (value - s).norm()
                                }
                            })
                            .fold(0.0, f64::max);
                        println!("{head} ok {} {:.3e} {path}", terms.len(), error / size);
                    }
                    Err(e) => println!("{head} err 0 nan {e:?}"),
                }
            }
        }
    }};
}

struct Wide<T>(T);
impl From<Wide<f32>> for Complex<f64> {
    fn from(x: Wide<f32>) -> Self {
        Complex::new(x.0 as f64, 0.0)
    }
}
impl From<Wide<f64>> for Complex<f64> {
    fn from(x: Wide<f64>) -> Self {
        Complex::new(x.0, 0.0)
    }
}
impl From<Wide<Complex<f32>>> for Complex<f64> {
    fn from(x: Wide<Complex<f32>>) -> Self {
        Complex::new(x.0.re as f64, x.0.im as f64)
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args[1].as_str() {
        "f32" => run!(f32, f32, |_, x| x as f32, &args),
        "f64" => run!(f64, f64, |_, x| x as f32 as f64, &args),
        "c32" => run!(
            Complex<f32>,
            f32,
            |k: usize, x: f64| {
                let z = Complex::from_polar(x, 0.3 * k as f64);
                Complex::new(z.re as f32, z.im as f32)
            },
            &args
        ),
        other => panic!("unknown scalar {other}"),
    }
}
