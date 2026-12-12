//! Variant A: fit sinc on [0, N/16), then truncate the result.
use public_api_prototype::variant_a::{BalancedTruncation, Error, FastEsprit, Grid};

fn main() -> Result<(), Error> {
    let (delta, eps) = (1.0 / 16.0, 1e-12);

    // The solver is planned once per size and reused for every data set.
    let n = 1 << 12;
    let mut esprit = FastEsprit::<f64>::new(n, n / 2, 500)?;
    let mut truncation = BalancedTruncation::new();

    for shift in [0.0, 0.25, 0.5] {
        let samples: Vec<f64> = (0..n).map(|k| sinc(k as f64 * delta + shift)).collect();

        let sum = esprit.fit(&samples, Grid { x0: 0.0, delta }, eps)?;
        let small = truncation.truncate(&sum, eps)?;

        let max_err = (0..n)
            .map(|k| (samples[k] - small.eval(k as f64 * delta).re).abs())
            .fold(0.0, f64::max);
        println!("{} -> {} terms, max error {max_err:e}", sum.len(), small.len());
        for (a, w) in small.terms() {
            println!("{a:e}\t{w:e}");
        }
    }

    // Failures are values.
    match FastEsprit::<f32>::new(16, 8, 100) {
        Err(Error::InvalidDimensions { .. }) => println!("rejected at construction"),
        _ => unreachable!(),
    }
    Ok(())
}

fn sinc(x: f64) -> f64 {
    if x == 0.0 { 1.0 } else { x.sin() / x }
}
