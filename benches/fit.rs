//! Benchmarks of the fits and of the truncation.
//!
//! Nothing is measured yet: the benchmark below is a placeholder that keeps
//! the `criterion` harness compiling in CI until the solvers exist.

use criterion::{Criterion, criterion_group, criterion_main};

fn placeholder(c: &mut Criterion) {
    c.bench_function("placeholder", |b| b.iter(|| ()));
}

criterion_group!(benches, placeholder);
criterion_main!(benches);
