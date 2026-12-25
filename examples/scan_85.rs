//! Throwaway scan of the fits from the default starting vector for the
//! signature found in #83 (diagnostic branch only).
//!
//! Usage: scan_85 f32|f64 sinc|gauss|noisy eps trials n...
//!
//! The samples are evaluated in double precision and rounded to `f32` for
//! both scalars, so that the `f64` fit is that of the same samples. Every
//! trial but the first of `noisy` draws other noise; the other two cases
//! have one trial. Stdout holds the summary lines of the library followed by
//! one `RESULT` line per fit. The switches of `diag_79` apply.
use mxpfit::{FastEsprit, Grid};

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

/// The samples, their spacing and the maximum number of terms.
fn case(name: &str, n: usize, trial: u64) -> (Vec<f64>, f64, usize) {
    use std::f64::consts::PI;
    let many = (n / 2).min(500);
    match name {
        "sinc" => {
            let f = |x: f64| if x == 0.0 { 1.0 } else { x.sin() / x };
            ((0..n).map(|k| f(k as f64 / 16.0)).collect(), 1.0 / 16.0, many)
        }
        "gauss" => {
            let h = 20.0 / n as f64;
            let f = |x: f64| x * x * (-x * x / 2.0).exp();
            ((0..n).map(|k| f(k as f64 * h)).collect(), h, many)
        }
        "noisy" => {
            let mut rng = SplitMix64(1_000_000 * trial + n as u64);
            let f = |k: usize| {
                let signal = 34.0
                    + 600.0 * (PI * (k % 8) as f64 / 4.0).cos()
                    + 2.0 * (PI * (k % 4) as f64 / 2.0).cos();
                signal + 6.0 * rng.uniform() - 3.0
            };
            ((0..n).map(f).collect(), 1.0, 5)
        }
        other => panic!("unknown case {other}"),
    }
}

macro_rules! run {
    ($t:ty, $name:expr, $eps:expr, $trials:expr, $sizes:expr) => {
        for &n in $sizes {
            for trial in 0..$trials {
                let (exact, h, max_terms) = case($name, n, trial);
                let samples: Vec<$t> = exact.iter().map(|&x| x as f32 as $t).collect();
                let size = exact.iter().fold(0.0f64, |a, x| a.max(x.abs()));
                let grid = Grid::<$t> { x0: 0.0, delta: h as $t };
                let mut solver = FastEsprit::<$t>::new(n, n / 2, max_terms).unwrap();
                let start = std::time::Instant::now();
                let fit = solver.fit(&samples, grid, $eps as $t);
                let ms = start.elapsed().as_secs_f64() * 1e3;
                let head = format!("RESULT {} {} {n} {trial}", stringify!($t), $name);
                match fit {
                    Ok(sum) => {
                        // Evaluated in double precision, relative to the
                        // largest sample.
                        let terms: Vec<_> = sum
                            .as_ref()
                            .terms()
                            .map(|(a, w)| {
                                [a.re as f64, a.im as f64, w.re as f64, w.im as f64]
                            })
                            .collect();
                        let error_of = |terms: &[[f64; 4]]| (0..n)
                            .step_by(1 + n / 40_000)
                            .map(|k| {
                                let x = k as f64 * h;
                                let value: f64 = terms
                                    .iter()
                                    .map(|[ar, ai, wr, wi]| {
                                        let (s, c) = (-ai * x).sin_cos();
                                        (-ar * x).exp() * (wr * c - wi * s)
                                    })
                                    .sum();
                                (value - samples[k] as f64).abs()
                            })
                            .fold(0.0, f64::max);
                        // The second error is that of the same terms rounded
                        // to single precision.
                        let rounded: Vec<_> =
                            terms.iter().map(|t| t.map(|x| x as f32 as f64)).collect();
                        println!(
                            "{head} ok {} {:.3e} {:.3e} {ms:.1} {:?}",
                            terms.len(),
                            error_of(&terms) / size,
                            error_of(&rounded) / size,
                            solver.last_fit().unwrap().weights_solve
                        );
                    }
                    Err(e) => println!("{head} err 0 nan nan {ms:.1} {e:?}"),
                }
            }
        }
    };
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let eps: f64 = args[2].parse().unwrap();
    let trials: u64 = args[3].parse().unwrap();
    let sizes: Vec<usize> = args[4..].iter().map(|n| n.parse().unwrap()).collect();
    match args[0].as_str() {
        "f32" => run!(f32, args[1].as_str(), eps, trials, &sizes),
        "f64" => run!(f64, args[1].as_str(), eps, trials, &sizes),
        other => panic!("unknown scalar {other}"),
    }
}
