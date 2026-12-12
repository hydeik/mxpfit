//! Variant B: fit sinc on [0, N/16), then truncate the result.
use public_api_prototype::variant_b::{balanced_truncation, fast_esprit, Error, ExponentialSumRef, FitOptions, WeightsSolve};

fn main() -> Result<(), Error> {
    let (delta, eps) = (1.0 / 16.0, 1e-12);
    let n = 1 << 12;
    let samples: Vec<f64> = (0..n).map(|k| sinc(k as f64 * delta)).collect();

    // One call; window length and term bound default from the sample count.
    let fit = fast_esprit(&samples, &FitOptions::new(delta, eps))?;

    // Or spelled out.
    let options = FitOptions { window_len: Some(n / 2), max_terms: Some(500), seed: 42, ..FitOptions::new(delta, eps) };
    let fit2 = fast_esprit(&samples, &options)?;

    // The report says what happened.
    if fit.capped {
        eprintln!("max_terms reached: rank {} cut to {}", fit.lanczos_rank, fit.sum.exponents.len());
    }
    if let WeightsSolve::Dense { rank } = fit2.weights_solve {
        eprintln!("weights from the dense fallback, rank {rank}");
    }

    let small = balanced_truncation(fit.sum.as_ref(), eps)?;
    println!("{} -> {} terms", fit.sum.exponents.len(), small.exponents.len());

    // Truncating parameters that live in the caller's own arrays.
    let (a, w) = (vec![1.0f32, 2.0, 3.0], vec![0.5f32, 0.25, 0.125]);
    let small = balanced_truncation(ExponentialSumRef { exponents: &a, weights: &w }, 1e-4)?;
    println!("f(1) = {}", small.as_ref().eval(1.0));
    Ok(())
}

fn sinc(x: f64) -> f64 {
    if x == 0.0 { 1.0 } else { x.sin() / x }
}
