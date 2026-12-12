//! PROTOTYPE (issue #12) - throwaway. Run with `cargo run --release`.
//!
//! Question: how is the matrix-free Hankel operator expressed in Rust, with
//! real scalars dispatched to R2C / C2R and complex scalars to C2C from one
//! generic type, and how does it plug into the Lanczos bidiagonalization
//! without Eigen's `operator*` overloading?
//!
//! Assumption: neither branch of the prototype skill (state-machine demo, UI
//! variants) fits a numerical kernel, so this is a terminal harness that
//! prints every figure, as the prototype of issue #11 did.
//!
//! Timings against the C++ version: `cargo run --release --bin bench`.

mod faer_op;
mod fft;
mod hankel;
mod harness;
mod lanczos;
mod linop;
#[path = "../../scalar-abstraction/src/scalar.rs"]
#[allow(dead_code)]
mod scalar;

use std::sync::atomic::{AtomicUsize, Ordering};

use faer::Mat;
use num_complex::Complex;
use num_traits::ToPrimitive;

use fft::FftScalar;
use hankel::{HankelMatrix, LengthRule};
use harness::*;
use lanczos::partial_lanczos_bidiagonalization;
use linop::LinearOperator;

/// PROTOTYPE counter: `FftError::InputValues` returned by the C2R transform.
pub static INPUT_VALUES_SEEN: AtomicUsize = AtomicUsize::new(0);

const RULES: [LengthRule; 5] = [LengthRule::Oracle, LengthRule::PowerOfTwo, LengthRule::PowerOfTwoTimes3, LengthRule::Smooth5, LengthRule::Smooth11];

fn product<T: FftScalar>(mat: &mut HankelMatrix<T>, x: &[T], op: Op) -> Vec<T> {
    match op {
        Op::Apply => {
            let mut y = vec![T::zero(); mat.nrows()];
            mat.apply(x, &mut y);
            y
        }
        Op::Conjugate => {
            let mut y = vec![T::zero(); mat.nrows()];
            mat.apply_conjugate(x, &mut y);
            y
        }
        Op::Transpose => {
            let mut y = vec![T::zero(); mat.ncols()];
            mat.apply_transpose(x, &mut y);
            y
        }
        Op::Adjoint => {
            let mut y = vec![T::zero(); mat.ncols()];
            mat.apply_adjoint(x, &mut y);
            y
        }
    }
}

/// 1. The four products against the oracle (FFTW) and against the accurate
///    reference, for every length rule.
fn hankel_fixtures<T: FftScalar + Harness>(variant: &str) {
    let fx = load("kernel", &format!("hankel_matvec_{variant}"), T::TAG);
    let rows = fx["input"]["rows"].as_u64().unwrap() as usize;
    let cols = fx["input"]["cols"].as_u64().unwrap() as usize;
    let h: Vec<T> = vector(&fx["input"]["coeffs"]);
    let x: Vec<T> = vector(&fx["input"]["x"]);
    let y: Vec<T> = vector(&fx["input"]["y"]);
    let ops = [
        (Op::Apply, "apply", &x),
        (Op::Transpose, "apply_transpose", &y),
        (Op::Conjugate, "apply_conjugate", &x),
        (Op::Adjoint, "apply_adjoint", &y),
    ];
    // worst over the four products
    let mut oracle_vs_ref = (0.0f64, 0.0f64);
    let mut line = String::new();
    for rule in RULES {
        let mut mat = HankelMatrix::<T>::new(rows, cols, rule);
        mat.set_coeffs(&h);
        let (mut vs_oracle, mut vs_ref) = (0.0f64, (0.0f64, 0.0f64));
        for (op, key, rhs) in ops {
            let want: Vec<T> = vector(&fx["output"][key]);
            let got = product(&mut mat, rhs, op);
            let (reference, scale) = reference_product(&h, rows, cols, rhs, op);
            vs_oracle = vs_oracle.max(rel_diff(&got, &want));
            let e = product_error(&got, &reference, &scale);
            vs_ref = (vs_ref.0.max(e.0), vs_ref.1.max(e.1));
            let o = product_error(&want, &reference, &scale);
            oracle_vs_ref = (oracle_vs_ref.0.max(o.0), oracle_vs_ref.1.max(o.1));
        }
        if rule == LengthRule::Oracle || rule == LengthRule::PowerOfTwoTimes3 {
            line += &format!(" | n={:<3} vs oracle {:>5.2}  vs exact {:>5.2}", mat.fft_len(), vs_oracle, vs_ref.0);
        }
    }
    println!("  {variant:<13} {:<3} oracle vs exact {:>5.2}{line}", T::TAG, oracle_vs_ref.0);
}

fn report_lanczos<T: Harness>(label: &str, res: &lanczos::Lanczos<T>, fx: &serde_json::Value) {
    let out = &fx["output"];
    let rank = out["rank"].as_u64().unwrap() as usize;
    let alpha = real_vector(&out["alpha"]);
    let beta = real_vector(&out["beta"]);
    let p: Mat<T> = matrix(&out["P"]);
    let q: Mat<T> = matrix(&out["Q"]);
    if res.rank != rank {
        println!("  {label:<28} {:<3} RANK {} (oracle {rank})", T::TAG, res.rank);
        return;
    }
    let rel = |got: &[T::Real], want: &[f64]| {
        got.iter().zip(want).map(|(g, w)| ((g.to_f64().unwrap() - w) / w).abs() / T::EPS).fold((0.0f64, 0usize, 0usize), |(m, at, i), d| {
            if d > m { (d, i, i + 1) } else { (m, at, i + 1) }
        })
    };
    let (da, _, _) = rel(&res.alpha[..rank], &alpha);
    let (db, _, _) = rel(&res.beta[..rank - 1], &beta);
    // The same deviations weighted by alpha(k) / alpha(0): an absolute
    // deviation on the scale of the largest coefficient.
    let a0 = alpha[0];
    let mut wa = 0.0f64;
    for k in 0..rank {
        wa = wa.max((res.alpha[k].to_f64().unwrap() - alpha[k]).abs() / a0 / T::EPS);
    }
    for k in 0..rank - 1 {
        wa = wa.max((res.beta[k].to_f64().unwrap() - beta[k]).abs() / a0 / T::EPS);
    }
    let (mut dp, mut dq, mut wp, mut wq) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for j in 0..rank {
        let w = alpha[j] / a0;
        let ep = rel_diff(&res.p[j * res.nrows..(j + 1) * res.nrows], p.col_as_slice(j));
        let eq = rel_diff(&res.q[j * res.ncols..(j + 1) * res.ncols], q.col_as_slice(j));
        dp = dp.max(ep);
        dq = dq.max(eq);
        wp = wp.max(ep * w);
        wq = wq.max(eq * w);
    }
    println!(
        "  {label:<22} {:<3} rank {rank:>2} = oracle | alpha(last)/alpha(0) {:.0e} | plain: alpha {da:>8.1e} beta {db:>8.1e} P {dp:>8.1e} Q {dq:>8.1e} | weighted: alpha,beta {wa:>5.1} P {wp:>6.1} Q {wq:>6.1}",
        T::TAG,
        alpha[rank - 1] / a0
    );
}

/// 2. The Lanczos port through the operator trait: dense operator on the
///    stored matrix, and (sinc) the FFT operator on the same Hankel matrix.
fn lanczos_fixtures<T: FftScalar + Harness>(variant: &str) {
    let fx = load("kernel", &format!("lanczos_{variant}"), T::TAG);
    let mut a: Mat<T> = matrix(&fx["input"]["A"]);
    let nsteps = fx["input"]["nsteps"].as_u64().unwrap() as usize;
    let tol = <T::Real as num_traits::NumCast>::from(fx["input"]["tolerance"].as_f64().unwrap()).unwrap();
    let q0: Vec<T> = vector(&fx["input"]["start_vector"]);

    let res = partial_lanczos_bidiagonalization(&mut a, nsteps, tol, &q0);
    report_lanczos(&format!("{variant} / dense"), &res, &fx);

    if variant == "sinc_n256" {
        let (rows, cols) = (a.nrows(), a.ncols());
        let h: Vec<T> = (0..rows + cols - 1).map(|k| if k < rows { a[(k, 0)] } else { a[(rows - 1, k - rows + 1)] }).collect();
        for rule in [LengthRule::Oracle] {
            let mut op = HankelMatrix::<T>::new(rows, cols, rule);
            op.set_coeffs(&h);
            let res = partial_lanczos_bidiagonalization(&mut op, nsteps, tol, &q0);
            report_lanczos(&format!("{variant} / fft n={}", op.fft_len()), &res, &fx);
        }
    }
}

/// 2b. The same kernel on faer's `BiLinOp`: the dense matrix through faer's
///     own implementation for `Mat<T>`, the Hankel matrix through
///     `HankelOperator<T>`.
fn lanczos_bilinop<T: FftScalar + Harness>(variant: &str)
where
    T::Fft: Sync,
{
    use faer::Par;
    let fx = load("kernel", &format!("lanczos_{variant}"), T::TAG);
    let a: Mat<T> = matrix(&fx["input"]["A"]);
    let nsteps = fx["input"]["nsteps"].as_u64().unwrap() as usize;
    let tol = <T::Real as num_traits::NumCast>::from(fx["input"]["tolerance"].as_f64().unwrap()).unwrap();
    let q0: Vec<T> = vector(&fx["input"]["start_vector"]);

    let mut op = faer_op::OnStack::new::<T>(&a, Par::Seq);
    let res = partial_lanczos_bidiagonalization(&mut op, nsteps, tol, &q0);
    report_lanczos(&format!("{variant} / Mat"), &res, &fx);

    if variant == "sinc_n256" {
        let (rows, cols) = (a.nrows(), a.ncols());
        let h: Vec<T> = (0..rows + cols - 1).map(|k| if k < rows { a[(k, 0)] } else { a[(rows - 1, k - rows + 1)] }).collect();
        let hankel = faer_op::HankelOperator::<T>::new(rows, cols, &h, LengthRule::PowerOfTwoTimes3);
        let mut op = faer_op::OnStack::new::<T>(&hankel, Par::Seq);
        let res = partial_lanczos_bidiagonalization(&mut op, nsteps, tol, &q0);
        report_lanczos(&format!("{variant} / fft n={}", hankel.fft_len()), &res, &fx);

        // The four products of the operator against the first take.
        let mut first = HankelMatrix::<T>::new(rows, cols, LengthRule::PowerOfTwoTimes3);
        first.set_coeffs(&h);
        let mut rng = Rng(11);
        let x: Vec<T> = rng.vector(cols);
        let y: Vec<T> = rng.vector(rows);
        let mut buf = faer::dyn_stack::MemBuffer::new(faer::matrix_free::LinOp::apply_scratch(&hankel, 1, Par::Seq));
        let mut identical = true;
        for (op, rhs) in [(Op::Apply, &x), (Op::Conjugate, &x), (Op::Transpose, &y), (Op::Adjoint, &y)] {
            use faer::matrix_free::{BiLinOp, LinOp};
            use faer::{ColMut, ColRef};
            let want = product(&mut first, rhs, op);
            let mut got = vec![T::zero(); want.len()];
            let out = ColMut::from_slice_mut(&mut got).as_mat_mut();
            let r = ColRef::from_slice(rhs).as_mat();
            let stack = faer::dyn_stack::MemStack::new(&mut buf);
            match op {
                Op::Apply => hankel.apply(out, r, Par::Seq, stack),
                Op::Conjugate => hankel.conj_apply(out, r, Par::Seq, stack),
                Op::Transpose => hankel.transpose_apply(out, r, Par::Seq, stack),
                Op::Adjoint => hankel.adjoint_apply(out, r, Par::Seq, stack),
            }
            identical &= got.iter().zip(&want).all(|(g, w)| g.to_c64() == w.to_c64());
        }
        println!("  {:<22} {:<3} four products of HankelOperator bit-identical to the first take: {identical}", "", T::TAG);
    }
}

/// 3. The Lanczos rank of the end-to-end fits, FFT operator, per length rule.
fn end_to_end_rank<T: FftScalar + Harness>(case: &str) {
    let fx = load("end_to_end", case, T::TAG);
    let inp = &fx["input"];
    let n = inp["N"].as_u64().unwrap() as usize;
    let l = inp["L"].as_u64().unwrap() as usize;
    let m = inp["M"].as_u64().unwrap() as usize;
    let eps = <T::Real as num_traits::NumCast>::from(inp["eps"].as_f64().unwrap()).unwrap();
    let h: Vec<T> = vector(&inp["samples"]);
    let q0: Vec<T> = vector(&inp["lanczos_start_vector"]);
    let want = fx["diagnostics"]["lanczos_rank"].as_u64().or(fx["output"]["lanczos_rank"].as_u64());
    let (rows, cols) = (l, n - l + 1);
    let nsteps = rows.min(cols).min(m + 5);
    let mut line = String::new();
    for rule in RULES {
        let mut op = HankelMatrix::<T>::new(rows, cols, rule);
        op.set_coeffs(&h);
        let res = partial_lanczos_bidiagonalization(&mut op, nsteps, eps, &q0);
        line += &format!(" {:?} {}", rule, res.rank);
    }
    println!("  {case:<26} {:<3} oracle rank {want:?} | rust:{line}", T::TAG);
}

/// 4. Rounding error of the product against the accurate reference over
///    lengths with awkward factorizations, per length rule.
fn accuracy_sweep<T: FftScalar + Harness>() {
    // number of samples N; the matrix is L x (N - L + 1) with L = N / 2
    let sizes = [100usize, 257, 1000, 1024, 2053, 4096, 4106, 4099, 9973, 2 * 10007];
    for decay in [false, true] {
        println!("  {} coefficients{}", T::TAG, if decay { ", decaying as exp(-30 k / N)" } else { ", uniform in [-1, 1]" });
        for n in sizes {
            let rows = n / 2;
            let cols = n - rows + 1;
            let mut rng = Rng(0x9E3779B97F4A7C15 ^ n as u64);
            let mut h: Vec<T> = rng.vector(n);
            if decay {
                for (k, v) in h.iter_mut().enumerate() {
                    *v = T::from_c64(v.to_c64() * (-30.0 * k as f64 / n as f64).exp());
                }
            }
            let x: Vec<T> = rng.vector(cols);
            let y: Vec<T> = rng.vector(rows);
            let mut line = format!("    N={n:<5}");
            for rule in RULES {
                let mut mat = HankelMatrix::<T>::new(rows, cols, rule);
                mat.set_coeffs(&h);
                let mut worst = (0.0f64, 0.0f64);
                for (op, rhs) in [(Op::Apply, &x), (Op::Adjoint, &y)] {
                    let got = product(&mut mat, rhs, op);
                    let (reference, scale) = reference_product(&h, rows, cols, rhs, op);
                    let e = product_error(&got, &reference, &scale);
                    worst = (worst.0.max(e.0), worst.1.max(e.1));
                }
                line += &format!(" | {:<5} {:>5.1} ({:>7.1e})", mat.fft_len(), worst.0, worst.1);
            }
            println!("{line}");
        }
    }
}

/// 5. What the C2R transform does with non-finite input.
fn input_values_probe() {
    INPUT_VALUES_SEEN.store(0, Ordering::Relaxed);
    let (rows, cols) = (60, 41);
    let mut rng = Rng(7);
    let mut h: Vec<f64> = rng.vector(rows + cols - 1);
    let x: Vec<f64> = rng.vector(cols);
    let mut mat = HankelMatrix::<f64>::new(rows, cols, LengthRule::Oracle);
    mat.set_coeffs(&h);
    let y = product(&mut mat, &x, Op::Apply);
    let finite_seen = INPUT_VALUES_SEEN.load(Ordering::Relaxed);
    println!("  finite input:  InputValues returned {finite_seen} times, output finite: {}", y.iter().all(|v| v.is_finite()));
    for bad in [f64::INFINITY, f64::NAN] {
        INPUT_VALUES_SEEN.store(0, Ordering::Relaxed);
        h[10] = bad;
        mat.set_coeffs(&h);
        let y = product(&mut mat, &x, Op::Apply);
        println!(
            "  coeffs[10] = {bad}: InputValues returned {} times, non-finite entries of H x: {} of {}",
            INPUT_VALUES_SEEN.load(Ordering::Relaxed),
            y.iter().filter(|v| !v.is_finite()).count(),
            y.len()
        );
    }
}

fn for_all(f: impl Fn(&str), tags: &[&str]) {
    for t in tags {
        f(t)
    }
}

fn main() {
    let all = ["f32", "c32", "f64", "c64"];
    macro_rules! dispatch {
        ($tag:expr, $f:ident $(, $arg:expr)*) => {
            match $tag {
                "f32" => $f::<f32>($($arg),*),
                "c32" => $f::<Complex<f32>>($($arg),*),
                "f64" => $f::<f64>($($arg),*),
                _ => $f::<Complex<f64>>($($arg),*),
            }
        };
    }

    println!("All deviations are in units of the machine epsilon of the real type.");
    println!("'vs oracle' / 'vs exact': normwise relative, worst of the four products.");
    println!("'entry': largest error of one entry relative to (|H||x|)_i.\n");

    println!("1. Hankel products, kernel fixtures");
    for v in ["random_60x41", "random_60x40", "sinc_n256"] {
        for_all(|t| dispatch!(t, hankel_fixtures, v), &all);
    }

    println!("\n2. Lanczos bidiagonalization through the operator trait, kernel fixtures");
    println!("   plain: largest relative deviation of a coefficient / of a column (relative to its norm);
   weighted: the same multiplied by alpha(k) / alpha(0)");
    for faer in [false, true] {
        lanczos::REORTH_WITH_FAER.store(faer, Ordering::Relaxed);
        println!("   -- reorthogonalization by {}", if faer { "faer matmul" } else { "plain loops in index order" });
        for v in ["random", "sinc_n256"] {
            for_all(|t| dispatch!(t, lanczos_fixtures, v), &all);
        }
    }

    println!("\n2b. The same through faer's BiLinOp (reorthogonalization by faer matmul)");
    for v in ["random", "sinc_n256"] {
        for_all(|t| dispatch!(t, lanczos_bilinop, v), &all);
    }

    println!("\n3. Lanczos rank of the end-to-end fits with the FFT operator");
    for n in [256, 512, 1024, 2048, 4096] {
        for_all(|t| dispatch!(t, end_to_end_rank, &format!("fast_esprit_sinc_n{n}")), &["f32", "f64"]);
    }
    for_all(|t| dispatch!(t, end_to_end_rank, "fast_esprit_gaussian"), &["f32", "f64"]);

    println!("\n4. Rounding error of H x and H^H y against the accurate reference");
    println!("   per length rule {RULES:?}: FFT length, normwise error, (entry error)");
    for_all(|t| dispatch!(t, accuracy_sweep), &all);

    println!("\n5. FftError::InputValues from C2R");
    input_values_probe();
}
