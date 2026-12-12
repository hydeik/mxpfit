//! PROTOTYPE (issue #14): two follow-up experiments.
//!
//! `gramian`: the diagonal of the Gramian factorization on and next to the
//! unit circle, oracle formula against formula (4.14) of Demeure (1989).
//! `bench`: run time of the dense candidates.

use std::time::Instant;

use num_complex::Complex;

use crate::harness::Rng;
use crate::solvers::*;
use crate::vandermonde::*;
use crate::{f, real};

fn system<C: Cplx>(rng: &mut Rng, m: usize, n: usize, radius: impl Fn(&mut Rng) -> f64) -> (Vandermonde<C>, Vec<C>) {
    let z: Vec<C> = (0..n)
        .map(|_| {
            let r = radius(rng);
            let th = std::f64::consts::PI * rng.uniform();
            C::from_c64(Complex::from_polar(r, th))
        })
        .collect();
    let v = Vandermonde { rows: m, z };
    let w: Vec<Complex<f64>> = (0..n).map(|_| Complex::new(1.0 + rng.uniform(), rng.uniform())).collect();
    let mut pw = vec![Complex::new(1.0, 0.0); n];
    let mut rhs = Vec::with_capacity(m);
    for _ in 0..m {
        let mut s = Complex::new(0.0, 0.0);
        for j in 0..n {
            s += pw[j] * w[j];
            pw[j] *= v.z[j].to_c64();
        }
        rhs.push(C::from_c64(s + 1.0e-3 * Complex::new(rng.uniform(), rng.uniform())));
    }
    (v, rhs)
}

fn gramian_one<C: Cplx>(tag: &str, tol: f64) {
    println!("\n{tag}: n = 8 roots at radius 1 - delta, m = 200, tolerance {tol:.0e}; CGLS with the Gramian factorization");
    println!("{:<12} {:<34} {:<34} {:<34} {}", "delta", "oracle formula", "(4.14) when |1-|z|^2| < sqrt(eps)", "(4.14) when ... < cbrt(eps)", "(4.14) always");
    let sqrt_eps = C::EPS.sqrt();
    for delta in [0.0, 1e-15, 1e-12, 1e-9, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 0.5] {
        let mut rng = Rng(0x9E3779B97F4A7C15);
        let (v, rhs) = system::<C>(&mut rng, 200, 8, |_| 1.0 - delta);
        print!("{delta:<12.0e}");
        for mode in [Diagonal::Oracle, Diagonal::Corrected(sqrt_eps), Diagonal::Corrected(C::EPS.cbrt()), Diagonal::Corrected(f64::INFINITY)] {
            let fact = GramianLdlt::with(&v, mode);
            let r = cgls(&v, |x| fact.solve(x), &rhs, real::<C>(tol), 100);
            print!(" {:<34}", format!("conv={:<5} it={:<3} err={:.1e}", r.converged, r.iterations, f(r.error)));
        }
        println!();
    }
    // Roots that are exactly on the unit circle in floating point.
    let exact: Vec<C> = [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0), (0.6, 0.8), (-0.8, 0.6)].iter().map(|&(a, b)| C::from_c64(Complex::new(a, b))).collect();
    let mut rng = Rng(77);
    let (_, rhs) = system::<C>(&mut rng, 200, exact.len(), |_| 1.0);
    let v = Vandermonde { rows: 200, z: exact };
    print!("{:<12}", "exact");
    for mode in [Diagonal::Oracle, Diagonal::Corrected(sqrt_eps), Diagonal::Corrected(C::EPS.cbrt()), Diagonal::Corrected(f64::INFINITY)] {
        let fact = GramianLdlt::with(&v, mode);
        let r = cgls(&v, |x| fact.solve(x), &rhs, real::<C>(tol), 100);
        print!(" {:<34}", format!("conv={:<5} it={:<3} err={:.1e}", r.converged, r.iterations, f(r.error)));
    }
    println!("   (1, -1, i, -i, 0.6+0.8i, -0.8+0.6i)");
}

pub fn gramian() {
    gramian_one::<Complex<f32>>("c32", 1.0e-4);
    gramian_one::<Complex<f64>>("c64", 1.0e-12);
}

fn bench_one<C: Cplx>(tag: &str) {
    println!("\n{tag}: time of one dense solve in ms (best of 3), roots at radius 0.2 .. 0.95");
    println!("{:>6} {:>5} {:>12} {:>12} {:>12} {:>12} {:>12}   ranks D1 D3 D4 D4c D6, sweeps D4 D4c", "m", "n", "D1 faer SVD", "D3 Jacobi", "D4 QR+Jac", "D4c <=30 sw.", "D6 QR+SVD");
    // `bench large` adds a size at which D3 takes minutes and is skipped.
    let large = std::env::args().nth(2).as_deref() == Some("large");
    let sizes: &[(usize, usize)] = if large { &[(4096, 300)] } else { &[(256, 11), (1024, 30), (4096, 30), (4096, 100)] };
    for &(m, n) in sizes {
        let mut rng = Rng(0xD1B54A32D192ED03 ^ (m * n) as u64);
        let (v, rhs) = system::<C>(&mut rng, m, n, |r| 0.2 + 0.75 * r.uniform().abs());
        let a = v.dense();
        let time = |g: &dyn Fn() -> usize| {
            let mut best = f64::INFINITY;
            let mut rank = 0;
            for _ in 0..3 {
                let t = Instant::now();
                rank = g();
                best = best.min(t.elapsed().as_secs_f64() * 1e3);
            }
            (best, rank)
        };
        let (t1, r1) = time(&|| svd_truncated(&a, &rhs, 1.0).rank);
        let (t3, r3) = if large { (f64::NAN, 0) } else { time(&|| jacobi_truncated(&a, &rhs).rank) };
        let sw = || SWEEPS.load(std::sync::atomic::Ordering::Relaxed);
        let (t4, r4, s4) = if large { (f64::NAN, 0, 0) } else { let (t, r) = time(&|| qr_jacobi_truncated(&a, &rhs).rank); (t, r, sw()) };
        SWEEP_CAP.store(30, std::sync::atomic::Ordering::Relaxed);
        let (t4c, r4c) = time(&|| qr_jacobi_truncated(&a, &rhs).rank);
        let s4c = sw();
        SWEEP_CAP.store(0, std::sync::atomic::Ordering::Relaxed);
        let (t6, r6) = time(&|| qr_svd_truncated(&a, &rhs).rank);
        println!("{m:>6} {n:>5} {t1:>12.3} {t3:>12.3} {t4:>12.3} {t4c:>12.3} {t6:>12.3}   {r1} {r3} {r4} {r4c} {r6}, {s4} {s4c}");
    }
}

pub fn bench() {
    bench_one::<Complex<f32>>("c32");
    bench_one::<Complex<f64>>("c64");
}

/// The fixtures and probe cases again, with the corrected diagonal.
fn gramian_cases<C: Cplx>(fixture_tags: &[&str], probe_tag: &str) {
    let thr = C::EPS.cbrt();
    let mut cases: Vec<(String, crate::Case<C>)> = Vec::new();
    for tag in fixture_tags {
        for (case, _, _) in crate::fixture_cases::<C>(tag) {
            cases.push((tag.to_string(), case));
        }
    }
    for (case, _) in crate::probe_cases::<C>(probe_tag) {
        cases.push((probe_tag.to_string(), case));
    }
    for (tag, case) in cases {
        let near = case.v.z.iter().filter(|z| (1.0 - z.to_c64().norm_sqr()).abs() < thr).count();
        print!("{:<18} {tag} roots within threshold: {near:<2}", case.name);
        let mut xs = Vec::new();
        for mode in [Diagonal::Oracle, Diagonal::Corrected(thr)] {
            let fact = GramianLdlt::with(&case.v, mode);
            let r = cgls(&case.v, |x| fact.solve(x), &case.rhs, real::<C>(case.eps), case.max_iters);
            print!("  {:<34}", format!("conv={:<5} it={:<3} err={:.1e}", r.converged, r.iterations, f(r.error)));
            xs.push(r.x);
        }
        println!("{}", if xs[0].iter().zip(&xs[1]).all(|(a, b)| a == b) { "  identical weights" } else { "" });
    }
}

pub fn gramian_all() {
    println!("\ncases of the main harness: oracle formula | (4.14) when |1-|z|^2| < cbrt(eps)");
    gramian_cases::<Complex<f32>>(&["f32", "c32"], "c32");
    gramian_cases::<Complex<f64>>(&["f64", "c64"], "c64");
}
