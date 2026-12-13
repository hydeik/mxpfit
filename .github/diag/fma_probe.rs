//! DIAGNOSTIC ONLY (branch diag/ubuntu-slow-tests, not to be merged).
//!
//! Times the fused multiply-add and the plain product of `f32` on normal and
//! on subnormal operands, to tell a slow library `fmaf` from slow subnormal
//! arithmetic.

use std::hint::black_box;
use std::time::Instant;

const N: u32 = 50_000_000;

fn time(name: &str, f: impl Fn(f32) -> f32, x: f32) {
    let start = Instant::now();
    let mut sum = 0.0f32;
    for _ in 0..N {
        sum += f(black_box(x));
    }
    let ns = start.elapsed().as_secs_f64() * 1e9 / f64::from(N);
    println!("{name:<40} {ns:8.2} ns per call   (sum {sum:e})");
}

fn main() {
    let normal = 1.5f32;
    // The product of two such numbers is subnormal; the number itself is not.
    let small = 3.0e-20f32;
    // A subnormal operand.
    let subnormal = 1.0e-40f32;

    time("mul_add, normal operands", |x| x.mul_add(x, x * x), normal);
    time("mul_add, subnormal result", |x| x.mul_add(x, x * x), small);
    time("mul_add, subnormal operands", |x| x.mul_add(x, x * x), subnormal);
    time("mul + add, normal operands", |x| x * x + x * x, normal);
    time("mul + add, subnormal result", |x| x * x + x * x, small);
    time("mul + add, subnormal operands", |x| x * 0.5 + x * 0.25, subnormal);
}
