//! Variant C: fit sinc on [0, N/16), then truncate the result.
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::{Col, Par};
use public_api_prototype::variant_c::{balanced_truncation, balanced_truncation_scratch, FastEsprit};
use public_api_prototype::Complex;

fn main() {
    let (delta, eps) = (1.0 / 16.0, 1e-12);
    let n = 1 << 12;
    let samples = Col::<f64>::from_fn(n, |k| sinc(k as f64 * delta));
    let start = Col::<f64>::from_fn(n - n / 2 + 1, |_| 1.0); // caller's business

    let esprit = FastEsprit::<f64>::new(n, n / 2, 500);
    let par = Par::Seq;
    let mut buf = MemBuffer::new(esprit.fit_scratch(par).or(balanced_truncation_scratch::<Complex<f64>>(500, par)));
    let stack = MemStack::new(&mut buf);

    let sum = esprit.fit(samples.as_ref(), start.as_ref(), 0.0, delta, eps, par, stack);
    let small = balanced_truncation(sum.exponents.as_ref(), sum.weights.as_ref(), eps, par, stack);
    println!("{} -> {} terms", sum.exponents.nrows(), small.exponents.nrows());
}

fn sinc(x: f64) -> f64 {
    if x == 0.0 { 1.0 } else { x.sin() / x }
}
