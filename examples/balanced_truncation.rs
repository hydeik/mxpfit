//! Balanced truncation of a random exponential sum of 500 terms, with a
//! real and with a complex scalar (Example 3 of Ikeno 2018).
//!
//! ```text
//! cargo run --release --example balanced_truncation
//! ```

use std::error::Error;
use std::f64::consts::PI;
use std::time::Instant;

use mxpfit::{BalancedTruncation, Complex, ExponentialSum, Scalar};

/// The uniform generator SplitMix64.
struct SplitMix64(u64);

impl SplitMix64 {
    /// The next number in `[0, 1)`.
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Truncates `sum` to the accuracy `eps`, then prints the truncated sum and
/// its largest distance from `sum` on `[0, 100]`. `parts` gives the real and
/// imaginary parts of a scalar.
fn truncate_and_report<T: Scalar<Real = f64>>(
    sum: &ExponentialSum<T>,
    eps: f64,
    parts: impl Fn(T) -> (f64, f64),
) -> Result<(), Box<dyn Error>> {
    let mut truncation = BalancedTruncation::new();
    let start = Instant::now();
    let truncated = truncation.truncate(sum.as_ref(), eps)?;
    let elapsed = start.elapsed();

    println!(
        "# {} terms truncated to {} in {:.3} ms",
        sum.as_ref().len(),
        truncated.as_ref().len(),
        elapsed.as_secs_f64() * 1e3
    );
    println!(
        "# {:?}",
        truncation.last_truncation().expect("it succeeded")
    );
    println!("# Terms of the truncated sum: Re(a), Im(a), Re(w), Im(w)");
    for (a, w) in truncated.as_ref().terms() {
        let ((a_re, a_im), (w_re, w_im)) = (parts(a), parts(w));
        println!("{a_re:24.15e}  {a_im:24.15e}  {w_re:24.15e}  {w_im:24.15e}");
    }

    let n_grid = 10_001;
    let xs: Vec<f64> = (0..n_grid)
        .map(|i| 100.0 * i as f64 / (n_grid - 1) as f64)
        .collect();
    let mut max_error = 0.0f64;
    let mut max_value = 0.0f64;
    for &x in &xs {
        let (re, im) = parts(sum.as_ref().eval(x));
        let (re_t, im_t) = parts(truncated.as_ref().eval(x));
        max_error = max_error.max((re - re_t).hypot(im - im_t));
        max_value = max_value.max(re.hypot(im));
    }
    println!("# max abs. error on [0, 100]: {max_error:.3e} (max |f| = {max_value:.3e})\n");
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let n = 500;
    let eps = 1e-12;
    let mut rng = SplitMix64(2018);

    // A real sum: exponents and weights uniform in (0, 1). The weights of a
    // sum with a real scalar must not be negative.
    println!("# Real exponential sum, eps = {eps:e}");
    let exponents: Vec<f64> = (0..n).map(|_| rng.uniform().max(1e-6)).collect();
    let weights: Vec<f64> = (0..n).map(|_| rng.uniform()).collect();
    let sum = ExponentialSum::new(exponents, weights)?;
    truncate_and_report(&sum, eps, |x| (x, 0.0))?;

    // A complex sum: exponents -log(z) with z in the right half of the unit
    // disk, so that their real parts are positive; any complex weights.
    println!("# Complex exponential sum, eps = {eps:e}");
    let mut exponents = Vec::with_capacity(n);
    let mut weights = Vec::with_capacity(n);
    for _ in 0..n {
        let radius = rng.uniform().clamp(1e-6, 1.0 - 1e-6);
        let angle = PI * (rng.uniform() - 0.5);
        exponents.push(Complex::new(-radius.ln(), -angle));
        weights.push(Complex::new(
            2.0 * rng.uniform() - 1.0,
            2.0 * rng.uniform() - 1.0,
        ));
    }
    let sum = ExponentialSum::new(exponents, weights)?;
    truncate_and_report(&sum, eps, |z| (z.re, z.im))?;
    Ok(())
}
