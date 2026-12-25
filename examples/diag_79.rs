//! Throwaway reproduction of issue #79 (diagnostic branch only).
//!
//! Usage: diag_79 f32|f64 log2_n eps [seed|default]...
//!
//! Environment: DIAG_REORTH (always reorthogonalize twice),
//! DIAG_RETAIN_TOL (tolerance of the unit disk in place of sqrt(eps)).
use std::time::Instant;

use mxpfit::{FastEsprit, Grid};

macro_rules! run {
    ($t:ty, $n:expr, $eps:expr, $seeds:expr, $round:expr) => {{
        let n: usize = $n;
        let l = n / 2;
        let grid = Grid::<$t> {
            x0: 0.0,
            delta: 1.0 / 16.0,
        };
        let samples: Vec<$t> = (0..n)
            .map(|k| {
                let x = k as f64 / 16.0;
                let f = if x < 1e-4 {
                    1.0 - x * x / 6.0
                } else {
                    x.sin() / x
                };
                (if $round { f as f32 as f64 } else { f }) as $t
            })
            .collect();
        let mut solver = FastEsprit::<$t>::new(n, l, 500).unwrap();
        for arg in $seeds {
            if let Ok(seed) = arg.parse::<u64>() {
                // SplitMix64, uniform in [-1, 1).
                let mut state = seed.wrapping_mul(0x1234_5678_9abc_def1);
                let start: Vec<$t> = (0..n - l + 1)
                    .map(|_| {
                        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                        let mut z = state;
                        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                        z ^= z >> 31;
                        ((z >> 40) as f64 / 8_388_608.0 - 1.0) as $t
                    })
                    .collect();
                solver.set_start_vector(&start).unwrap();
            }
            eprintln!("[DEBUG-79] ==== seed {arg}");
            let t = Instant::now();
            let fit = solver.fit(&samples, grid, $eps as $t);
            let ms = t.elapsed().as_millis();
            mxpfit::diag_report();
            match fit {
                Ok(sum) => {
                    let sum = sum.as_ref();
                    let err = (0..n)
                        .step_by(7)
                        .map(|k| (sum.eval(k as $t / 16.0).re - samples[k]).abs())
                        .fold(0.0, <$t>::max);
                    let info = solver.last_fit().unwrap();
                    println!(
                        "seed {arg}: Ok terms {} {:?} max_err {err:.3e} {ms} ms",
                        sum.len(),
                        info.weights_solve
                    );
                }
                Err(e) => println!("seed {arg}: Err({e:?}) {ms} ms"),
            }
        }
    }};
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let n = 1usize << args[1].parse::<u32>().unwrap();
    let eps: f64 = args[2].parse().unwrap();
    let seeds = &args[3..];
    match args[0].as_str() {
        "f32" => run!(f32, n, eps, seeds, false),
        "f64" => run!(f64, n, eps, seeds, false),
        // Double precision arithmetic on samples rounded to single precision.
        "f64r" => run!(f64, n, eps, seeds, true),
        other => panic!("unknown scalar {other}"),
    }
}
