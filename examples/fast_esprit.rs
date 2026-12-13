//! Fit of $\operatorname{sinc}(x) = \sin(x) / x$ on $[0, N / 16)$ by an
//! exponential sum with the fast ESPRIT method, for a growing number of
//! samples $N$ (Example 1 of Ikeno 2018).
//!
//! ```text
//! cargo run --release --example fast_esprit [LOG2_N_MAX]
//! ```
//!
//! `LOG2_N_MAX` (default 14, at most 18) is the exponent of the largest
//! number of samples, $N = 2^8, \dots, 2^{\mathrm{LOG2\_N\_MAX}}$.

use std::error::Error;
use std::time::Instant;

use mxpfit::{FastEsprit, Grid};

/// $\sin(x) / x$.
fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-4 {
        1.0 - x * x / 6.0
    } else {
        x.sin() / x
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let log2_n_max: u32 = match std::env::args().nth(1) {
        Some(arg) => arg.parse()?,
        None => 14,
    };
    if !(8..=18).contains(&log2_n_max) {
        return Err("LOG2_N_MAX must be between 8 and 18".into());
    }
    let grid = Grid {
        x0: 0.0,
        delta: 1.0 / 16.0,
    };
    let eps = 1e-12;

    println!("# Fit of sinc(x) on [0, N / 16), eps = {eps:e}");
    println!("#      N  terms  Lanczos rank  setup [ms]   fit [ms]  max abs. error  weights solve");
    let mut last = None;
    for log2_n in 8..=log2_n_max {
        let n = 1usize << log2_n;
        let samples: Vec<f64> = (0..n).map(|k| sinc(k as f64 * grid.delta)).collect();
        // The window length N / 2 and at most 500 terms.
        let window_len = n / 2;
        let max_terms = window_len.min(500);

        let start = Instant::now();
        let mut solver = FastEsprit::new(n, window_len, max_terms)?;
        let setup = start.elapsed();
        let start = Instant::now();
        let sum = solver.fit(&samples, grid, eps)?;
        let fit = start.elapsed();

        // The error at the sample points. The sum of a fit of real samples
        // is real up to rounding: its terms are real or conjugate pairs.
        let xs: Vec<f64> = (0..n).map(|k| k as f64 * grid.delta).collect();
        let mut values = vec![Default::default(); n];
        sum.as_ref().eval_into(&xs, &mut values)?;
        let max_error = samples
            .iter()
            .zip(&values)
            .map(|(exact, value)| (value - exact).norm())
            .fold(0.0, f64::max);

        let info = solver.last_fit().expect("the fit succeeded");
        println!(
            "{n:8}  {:5}  {:12}  {:10.3}  {:9.3}  {max_error:14.3e}  {:?}",
            sum.as_ref().len(),
            info.lanczos_rank,
            setup.as_secs_f64() * 1e3,
            fit.as_secs_f64() * 1e3,
            info.weights_solve,
        );
        last = Some((n, sum));
    }

    if let Some((n, sum)) = last {
        println!("\n# Terms of the fit for N = {n}: Re(a), Im(a), Re(w), Im(w)");
        for (a, w) in sum.as_ref().terms() {
            println!(
                "{:24.15e}  {:24.15e}  {:24.15e}  {:24.15e}",
                a.re, a.im, w.re, w.im
            );
        }
    }
    Ok(())
}
