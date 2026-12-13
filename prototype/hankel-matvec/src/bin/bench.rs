//! PROTOTYPE (issue #12) - throwaway. Timing of the Hankel products
//! (`H x` followed by `H^H y`) and of 50 Lanczos steps on the Hankel
//! operator, per length rule, next to the C++ figures if
//! `target/bench_cxx.txt` exists (see README.md).

#[path = "../faer_op.rs"]
mod faer_op;
#[path = "../fft.rs"]
mod fft;
#[path = "../hankel.rs"]
mod hankel;
#[path = "../harness.rs"]
#[allow(dead_code)]
mod harness;
#[path = "../lanczos.rs"]
#[allow(dead_code)]
mod lanczos;
#[path = "../linop.rs"]
mod linop;
#[path = "../../../scalar-abstraction/src/scalar.rs"]
#[allow(dead_code)]
mod scalar;

use std::collections::HashMap;
use std::hint::black_box;
use std::sync::atomic::AtomicUsize;
use std::time::Instant;

use num_complex::Complex;

use fft::FftScalar;
use hankel::{HankelMatrix, LengthRule};
use harness::{Harness, Rng};
use linop::LinearOperator;

pub static INPUT_VALUES_SEEN: AtomicUsize = AtomicUsize::new(0);

fn time_ns(mut f: impl FnMut()) -> f64 {
    let mut best = f64::MAX;
    for _ in 0..7 {
        let mut reps = 0u64;
        let t0 = Instant::now();
        let mut elapsed;
        loop {
            f();
            reps += 1;
            elapsed = t0.elapsed().as_nanos() as f64;
            if elapsed >= 3.0e7 {
                break;
            }
        }
        best = best.min(elapsed / reps as f64);
    }
    best
}

const RULES: [LengthRule; 5] = [LengthRule::Oracle, LengthRule::PowerOfTwo, LengthRule::PowerOfTwoTimes3, LengthRule::Smooth5, LengthRule::Smooth11];

fn fmt_ns(t: f64) -> String {
    if t >= 1.0e6 { format!("{:.2} ms", t / 1.0e6) } else { format!("{:.2} us", t / 1.0e3) }
}

/// The first take (`&mut self`, own buffers) against the operator behind
/// faer's `LinOp` / `BiLinOp` (`&self`, buffers from a `MemStack`).
fn seam<T: FftScalar + Harness>(cxx: &HashMap<(String, String, usize), f64>)
where
    T::Fft: Sync,
{
    use faer::dyn_stack::{MemBuffer, MemStack};
    use faer::matrix_free::{BiLinOp, LinOp};
    use faer::{ColMut, ColRef, Par};
    fn assert_sync<S: Sync>(_: &S) {}
    println!("\n{}: crate-local trait against faer's BiLinOp, rule 2^a / 3 * 2^a", T::TAG);
    for n in [256usize, 1024, 4096, 16384, 65536, 3000, 4106] {
        let rows = n / 2;
        let cols = n - rows + 1;
        let mut rng = Rng(n as u64 + 1);
        let h: Vec<T> = rng.vector(n);
        let x: Vec<T> = rng.vector(cols);
        let y: Vec<T> = rng.vector(rows);
        let mut hx = vec![T::zero(); rows];
        let mut hy = vec![T::zero(); cols];
        let mut mat = HankelMatrix::<T>::new(rows, cols, LengthRule::PowerOfTwoTimes3);
        mat.set_coeffs(&h);
        let t_own = time_ns(|| {
            mat.apply(black_box(&x), &mut hx);
            mat.apply_adjoint(black_box(&y), &mut hy);
            black_box((&hx, &hy));
        });
        let op = faer_op::HankelOperator::<T>::new(rows, cols, &h, LengthRule::PowerOfTwoTimes3);
        assert_sync(&op);
        let mut buf = MemBuffer::new(op.apply_scratch(1, Par::Seq).or(op.transpose_apply_scratch(1, Par::Seq)));
        let t_faer = time_ns(|| {
            op.apply(ColMut::from_slice_mut(&mut hx).as_mat_mut(), ColRef::from_slice(black_box(&x)).as_mat(), Par::Seq, MemStack::new(&mut buf));
            op.adjoint_apply(ColMut::from_slice_mut(&mut hy).as_mat_mut(), ColRef::from_slice(black_box(&y)).as_mat(), Par::Seq, MemStack::new(&mut buf));
            black_box((&hx, &hy));
        });
        let reference = cxx.get(&("matvec".to_string(), T::TAG.to_string(), n)).copied().unwrap_or(f64::NAN);
        let mut line = format!(
            "  N={n:<6} n={:<6} pair: own buffers {:>9} ({:.2}) | BiLinOp {:>9} ({:.2})",
            op.fft_len(), fmt_ns(t_own), t_own / reference, fmt_ns(t_faer), t_faer / reference
        );
        if n == 4096 || n == 4106 {
            let mut q0: Vec<T> = rng.vector(cols);
            let nrm = q0.iter().map(|v| v.to_c64().norm_sqr()).sum::<f64>().sqrt();
            q0.iter_mut().for_each(|v| *v = T::from_c64(v.to_c64() / nrm));
            let zero = <T::Real as num_traits::Zero>::zero();
            lanczos::REORTH_WITH_FAER.store(true, std::sync::atomic::Ordering::Relaxed);
            let t1 = time_ns(|| {
                black_box(lanczos::partial_lanczos_bidiagonalization(&mut mat, 50, zero, &q0));
            });
            let mut on_stack = faer_op::OnStack::new::<T>(&op, Par::Seq);
            let t2 = time_ns(|| {
                black_box(lanczos::partial_lanczos_bidiagonalization(&mut on_stack, 50, zero, &q0));
            });
            let r = cxx.get(&("lanczos".to_string(), T::TAG.to_string(), n)).copied().unwrap_or(f64::NAN);
            line += &format!(" || 50 Lanczos steps: own {} ({:.2}) | BiLinOp {} ({:.2})", fmt_ns(t1), t1 / r, fmt_ns(t2), t2 / r);
        }
        println!("{line}");
    }
}

fn run<T: FftScalar + Harness>(cxx: &HashMap<(String, String, usize), f64>) {
    println!("\n{}: H x + H^H y, time per pair; in parentheses the ratio to the C++ time", T::TAG);
    println!("  {:>6} {:>10} | {:>24} | {:>24} | {:>24} | {:>24} | {:>24}", "N", "C++", "Oracle rule", "PowerOfTwo", "PowerOfTwoTimes3", "Smooth5", "Smooth11");
    let mut lanczos_lines = Vec::new();
    for n in [256usize, 1024, 4096, 16384, 65536, 1000, 3000, 4098, 4106, 10000, 20014, 65538] {
        let rows = n / 2;
        let cols = n - rows + 1;
        let mut rng = Rng(n as u64 + 1);
        let h: Vec<T> = rng.vector(n);
        let x: Vec<T> = rng.vector(cols);
        let y: Vec<T> = rng.vector(rows);
        let mut hx = vec![T::zero(); rows];
        let mut hy = vec![T::zero(); cols];
        let reference = cxx.get(&("matvec".to_string(), T::TAG.to_string(), n)).copied();
        let mut line = format!("  {n:>6} {:>10}", reference.map(fmt_ns).unwrap_or("-".into()));
        for rule in RULES {
            let mut mat = HankelMatrix::<T>::new(rows, cols, rule);
            mat.set_coeffs(&h);
            let t = time_ns(|| {
                mat.apply(black_box(&x), &mut hx);
                mat.apply_adjoint(black_box(&y), &mut hy);
                black_box((&hx, &hy));
            });
            let ratio = reference.map(|r| format!("({:.2})", t / r)).unwrap_or_default();
            line += &format!(" | {:>6} {:>9} {:>6}", mat.fft_len(), fmt_ns(t), ratio);

            if (n == 4096 || n == 4106) && (rule == LengthRule::Oracle || rule == LengthRule::PowerOfTwoTimes3) {
                let mut q0: Vec<T> = rng.vector(cols);
                let nrm = q0.iter().map(|v| v.to_c64().norm_sqr()).sum::<f64>().sqrt();
                q0.iter_mut().for_each(|v| *v = T::from_c64(v.to_c64() / nrm));
                let zero = <T::Real as num_traits::Zero>::zero();
                let reference = cxx.get(&("lanczos".to_string(), T::TAG.to_string(), n)).copied();
                let mut line = format!("  N={n} {:?} (n={}): C++ {}", rule, mat.fft_len(), reference.map(fmt_ns).unwrap_or("-".into()));
                for faer in [false, true] {
                    lanczos::REORTH_WITH_FAER.store(faer, std::sync::atomic::Ordering::Relaxed);
                    let t = time_ns(|| {
                        black_box(lanczos::partial_lanczos_bidiagonalization(&mut mat, 50, zero, &q0));
                    });
                    line += &format!(
                        " | {} {} ({})",
                        if faer { "faer matmul" } else { "plain loops" },
                        fmt_ns(t),
                        reference.map(|r| format!("{:.2}", t / r)).unwrap_or("-".into())
                    );
                }
                lanczos_lines.push(line);
            }
        }
        println!("{line}");
    }
    println!("{}: 50 Lanczos steps with full reorthogonalization on the Hankel operator", T::TAG);
    for l in lanczos_lines {
        println!("{l}");
    }
}

/// Time per pair of products as a function of the FFT length alone, for a
/// matrix that fits all of them.
fn scan<T: FftScalar + Harness>() {
    println!("\n{}: time per pair of products by FFT length", T::TAG);
    for (n, lens) in [
        (3000usize, vec![3000usize, 3072, 3200, 3240, 3456, 3840, 4096]),
        (10000, vec![10000, 10240, 10368, 10752, 11520, 12288, 12800, 15360, 16384]),
    ] {
        let rows = n / 2;
        let cols = n - rows + 1;
        let mut rng = Rng(n as u64 + 1);
        let h: Vec<T> = rng.vector(n);
        let x: Vec<T> = rng.vector(cols);
        let y: Vec<T> = rng.vector(rows);
        let mut hx = vec![T::zero(); rows];
        let mut hy = vec![T::zero(); cols];
        for len in lens {
            let mut mat = HankelMatrix::<T>::with_fft_len(rows, cols, len);
            mat.set_coeffs(&h);
            let t = time_ns(|| {
                mat.apply(black_box(&x), &mut hx);
                mat.apply_adjoint(black_box(&y), &mut hy);
                black_box((&hx, &hy));
            });
            let mut m = len;
            let mut fac = String::new();
            for p in [2usize, 3, 5, 7] {
                let mut e = 0;
                while m % p == 0 {
                    m /= p;
                    e += 1;
                }
                if e > 0 {
                    fac += &format!("{p}^{e} ");
                }
            }
            println!("  N={n:<6} n={len:<6} {fac:<14} {}", fmt_ns(t));
        }
    }
}

fn main() {
    let mut cxx = HashMap::new();
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/target/bench_cxx.txt");
    if let Ok(text) = std::fs::read_to_string(path) {
        for l in text.lines() {
            let f: Vec<&str> = l.split_whitespace().collect();
            cxx.insert((f[0].to_string(), f[1].to_string(), f[2].parse::<usize>().unwrap()), f[3].parse::<f64>().unwrap());
        }
    } else {
        println!("(no {path}: C++ figures missing)");
    }
    if std::env::args().any(|a| a == "scan") {
        scan::<f64>();
        scan::<Complex<f64>>();
        return;
    }
    if std::env::args().any(|a| a == "seam") {
        seam::<f32>(&cxx);
        seam::<Complex<f32>>(&cxx);
        seam::<f64>(&cxx);
        seam::<Complex<f64>>(&cxx);
        return;
    }
    run::<f32>(&cxx);
    run::<Complex<f32>>(&cxx);
    run::<f64>(&cxx);
    run::<Complex<f64>>(&cxx);
}
