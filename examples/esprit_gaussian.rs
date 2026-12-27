//! Fit of $f(x) = x^2 e^{-x^2 / 2}$ on $[0, 20)$ by an exponential sum, with
//! the fast ESPRIT method and, on a coarser grid, with the plain ESPRIT
//! method.
//!
//! ```text
//! cargo run --release --example esprit_gaussian
//! ```

use std::error::Error;

use mxpfit::{Complex, Esprit, ExponentialSumRef, FastEsprit, Grid};

fn f(x: f64) -> f64 {
    x * x * (-x * x / 2.0).exp()
}

/// The samples of `f` on the grid of `n` points with the spacing `20 / n`.
fn sample(n: usize) -> (Vec<f64>, Grid<f64>) {
    let grid = Grid {
        x0: 0.0,
        delta: 20.0 / n as f64,
    };
    let samples = (0..n).map(|k| f(k as f64 * grid.delta)).collect();
    (samples, grid)
}

/// Prints the terms of `sum` and its largest error against `f` on the grid
/// of `n` points with the spacing `20 / n`.
fn report(sum: ExponentialSumRef<'_, Complex<f64>>, n: usize) {
    println!(
        "# Terms: Re(a), Im(a), |a|, Re(w), Im(w) [{} terms]",
        sum.len()
    );
    for (a, w) in sum.terms() {
        println!(
            "{:24.15e}  {:24.15e}  {:24.15e}  {:24.15e}  {:24.15e}",
            a.re,
            a.im,
            a.norm(),
            w.re,
            w.im
        );
    }
    let max_error = (0..n)
        .map(|k| {
            let x = 20.0 * k as f64 / n as f64;
            (sum.eval(x) - f(x)).norm()
        })
        .fold(0.0, f64::max);
    println!("# max abs. error on the grid of {n} points: {max_error:.3e}\n");
}

fn main() -> Result<(), Box<dyn Error>> {
    // Fast ESPRIT on 2048 samples. Its accuracy is relative to the size of
    // the samples.
    let n = 2048;
    let (samples, grid) = sample(n);
    let mut solver = FastEsprit::new(n, n / 2, 500)?;
    let sum = solver.fit(&samples, grid, 1e-14)?;
    println!("# Fast ESPRIT, N = {n}, eps = 1e-14");
    println!("# {:?}", solver.last_fit().expect("the fit succeeded"));
    report(sum.as_ref(), n);

    // Plain ESPRIT on 256 samples: the full singular value decomposition of
    // the Hankel matrix costs O(N^3). Its accuracy is an absolute bound on
    // the singular values that are kept.
    let n_coarse = 256;
    let (samples, grid) = sample(n_coarse);
    let mut solver = Esprit::new(n_coarse, n_coarse / 2, 100)?;
    let sum = solver.fit(&samples, grid, 1e-12)?;
    println!("# ESPRIT, N = {n_coarse}, eps = 1e-12");
    println!("# {:?}", solver.last_fit().expect("the fit succeeded"));
    // The error is taken on the finer grid, between the samples as well.
    report(sum.as_ref(), n);
    Ok(())
}
