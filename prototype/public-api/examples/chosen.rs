//! The chosen API: fit sinc on [0, N/16), then truncate the result.
use public_api_prototype::chosen::*;

fn main() -> Result<(), Error> {
    let (delta, eps) = (1.0 / 16.0, 1e-12);
    let grid = Grid { x0: 0.0, delta };
    let n = 1 << 12;
    let samples: Vec<f64> = (0..n).map(|k| sinc(k as f64 * delta)).collect();

    // One-shot.
    let sum = fast_esprit(&samples, grid, eps)?;
    let small = balanced_truncation(sum.as_ref(), eps)?;
    println!("{} -> {} terms", sum.as_ref().len(), small.as_ref().len());

    // Planned: reuse across data sets, bound the terms, read the diagnostics.
    let mut esprit = FastEsprit::<f64>::new(n, n / 2, 500)?;
    let mut truncation = BalancedTruncation::new();
    for shift in [0.25, 0.5] {
        let samples: Vec<f64> = (0..n).map(|k| sinc(k as f64 * delta + shift)).collect();
        let sum = esprit.fit(&samples, grid, eps)?;
        let info = esprit.last_fit().unwrap();
        if info.capped || matches!(info.weights_solve, WeightsSolve::Dense { .. }) {
            eprintln!("rank {}, {:?}", info.lanczos_rank, info.weights_solve);
        }
        let small = truncation.truncate(sum.as_ref(), eps)?;
        for (a, w) in small.as_ref().terms() {
            println!("{a:e}\t{w:e}");
        }
    }

    // A sum that lives in the caller's arrays, without copying.
    let (a, w) = (vec![1.0f32, 2.0, 3.0], vec![0.5f32, 0.25, 0.125]);
    let view = ExponentialSumRef::new(&a, &w)?;
    println!("f(1) = {}", balanced_truncation(view, 1e-4)?.as_ref().eval(1.0));
    Ok(())
}

fn sinc(x: f64) -> f64 {
    if x == 0.0 { 1.0 } else { x.sin() / x }
}
