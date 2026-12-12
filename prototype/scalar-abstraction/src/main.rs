//! PROTOTYPE (issue #11) - throwaway. Run with `cargo run --release`.
//!
//! Question: can one implementation be written generically over `f32`,
//! `Complex<f32>`, `f64` and `Complex<f64>` on faer, stay readable, keep the
//! order of operations of the C++ kernel, and match the oracle?
//!
//! This harness runs the generic kernels against the kernel-level fixtures and
//! prints the deviation from the oracle in units of machine epsilon.

mod coneig_qr;
mod quasi_cauchy_rrd;
mod scalar;

use std::path::PathBuf;

use faer::Mat;
use num_complex::Complex;
use num_traits::{Float, ToPrimitive, Zero};
use serde_json::Value;

use scalar::Scalar;

/// Harness-only: reading a scalar from a fixture.
trait FromJson: Sized {
    fn from_json(v: &Value) -> Self;
}
impl FromJson for f32 {
    fn from_json(v: &Value) -> Self {
        v.as_f64().unwrap() as f32
    }
}
impl FromJson for f64 {
    fn from_json(v: &Value) -> Self {
        v.as_f64().unwrap()
    }
}
impl<R: FromJson> FromJson for Complex<R> {
    fn from_json(v: &Value) -> Self {
        Complex::new(R::from_json(&v[0]), R::from_json(&v[1]))
    }
}

fn load(case: &str, tag: &str) -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/kernel")
        .join(format!("{case}_{tag}.json"));
    serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap()
}

fn vector<T: FromJson>(v: &Value) -> Vec<T> {
    v.as_array().unwrap().iter().map(T::from_json).collect()
}

fn matrix<T: Scalar + FromJson>(v: &Value) -> Mat<T> {
    let rows = v["rows"].as_u64().unwrap() as usize;
    let cols = v["cols"].as_u64().unwrap() as usize;
    let data: Vec<T> = vector(&v["data"]);
    Mat::from_fn(rows, cols, |i, j| data[i + j * rows])
}

fn in_eps<R: Float>(x: R) -> f64 {
    (x / R::epsilon()).to_f64().unwrap()
}

/// Largest componentwise relative error.
fn max_rel<R: Float>(got: impl Iterator<Item = R>, want: impl Iterator<Item = R>) -> R {
    got.zip(want).fold(R::zero(), |acc, (g, w)| acc.max(((g - w) / w).abs()))
}

/// Largest error of a column relative to the norm of that column.
fn max_col_err<T: Scalar>(got: &Mat<T>, want: &Mat<T>) -> T::Real {
    let mut worst = T::Real::zero();
    for j in 0..want.ncols() {
        let (mut err, mut norm) = (T::Real::zero(), T::Real::zero());
        for i in 0..want.nrows() {
            err = err + (got[(i, j)] - want[(i, j)]).abs2();
            norm = norm + want[(i, j)].abs2();
        }
        worst = worst.max((err / norm).sqrt());
    }
    worst
}

/// Largest componentwise relative error over the nonzero entries.
fn max_entry_err<T: Scalar>(got: &Mat<T>, want: &Mat<T>) -> T::Real {
    let mut worst = T::Real::zero();
    for j in 0..want.ncols() {
        for i in 0..want.nrows() {
            let w = want[(i, j)].abs();
            if w > T::Real::zero() {
                worst = worst.max((got[(i, j)] - want[(i, j)]).abs() / w);
            }
        }
    }
    worst
}

fn run_rrd<T: Scalar + FromJson>(variant: &str)
where
    T::Real: FromJson,
{
    let fx = load(&format!("quasi_cauchy_rrd_{variant}"), T::TAG);
    let a: Vec<T> = vector(&fx["input"]["a"]);
    let x: Vec<T> = vector(&fx["input"]["x"]);
    let threshold = T::Real::from_json(&fx["input"]["threshold"]);

    scalar::RISKY_DIVS.store(0, std::sync::atomic::Ordering::Relaxed);
    let rrd = quasi_cauchy_rrd::self_adjoint_quasi_cauchy_rrd(&a, &x, threshold);
    let risky = scalar::RISKY_DIVS.load(std::sync::atomic::Ordering::Relaxed);

    let rank = fx["output"]["rank"].as_u64().unwrap() as usize;
    let d: Vec<T::Real> = vector(&fx["output"]["D"]);
    let x_ref: Mat<T> = matrix(&fx["output"]["X"]);

    if rrd.rank() != rank {
        println!(
            "| rrd {variant:9} | {} | n={:4} | rank {} != oracle {} |",
            T::TAG,
            a.len(),
            rrd.rank(),
            rank
        );
        return;
    }
    println!(
        "| rrd {variant:9} | {} | n={:4} rank={:3} | D rel {:6.1} eps | X col {:6.1} eps | X entry {:6.1} eps | risky divisors {risky} |",
        T::TAG,
        a.len(),
        rank,
        in_eps(max_rel(rrd.d.iter().copied(), d.iter().copied())),
        in_eps(max_col_err(&rrd.x, &x_ref)),
        in_eps(max_entry_err(&rrd.x, &x_ref)),
    );
}

fn run_qr<T: Scalar + FromJson>(variant: &str)
where
    T::Real: FromJson,
{
    let fx = load(&format!("coneigensolver_{variant}"), T::TAG);
    let x: Mat<T> = matrix(&fx["input"]["X"]);
    let d: Vec<T::Real> = vector(&fx["input"]["D"]);
    let rt_ref: Mat<T> = matrix(&load(&format!("jacobi_svd_{variant}"), T::TAG)["input"]["A"]);
    let n = d.len();

    let mut g = coneig_qr::form_g(&x, &d);

    // What faer's own unpivoted QR makes of the same matrix.
    let faer_r = g.qr().R().to_owned();
    let faer_lost = (0..n).filter(|&k| faer_r[(k, k)].abs() == T::Real::zero()).count();

    scalar::RISKY_DIVS.store(0, std::sync::atomic::Ordering::Relaxed);
    coneig_qr::householder_qr_in_place(g.as_mut());
    let risky = scalar::RISKY_DIVS.load(std::sync::atomic::Ordering::Relaxed);
    let rt = coneig_qr::r_adjoint(&g);

    // Sensitivity probe: the same QR on a G whose inner products are summed
    // in plain index order instead of by faer's matmul.
    let mut g2 = Mat::<T>::from_fn(n, n, |i, j| {
        let mut acc = T::zero();
        for k in 0..x.nrows() {
            acc += x[(k, i)] * x[(k, j)];
        }
        acc.mul_real(d[i] * d[j])
    });
    coneig_qr::householder_qr_in_place(g2.as_mut());
    let rt2 = coneig_qr::r_adjoint(&g2);

    let diag_err = max_rel(
        (0..n).map(|k| rt[(k, k)].abs()),
        (0..n).map(|k| rt_ref[(k, k)].abs()),
    );
    println!(
        "| qr  {variant:9} | {} | n={:4} grading {:8.1e} | R^H col {:6.1} eps | |R_kk| rel {:8.1} eps | naive-sum G vs matmul G {:6.1} eps, vs oracle {:6.1} eps | faer qr: {} of {} R_kk = 0 | risky divisors {risky} |",
        T::TAG,
        n,
        (d[n - 1] / d[0]).to_f64().unwrap(),
        in_eps(max_col_err(&rt, &rt_ref)),
        in_eps(diag_err),
        in_eps(max_col_err(&rt2, &rt)),
        in_eps(max_col_err(&rt2, &rt_ref)),
        faer_lost,
        n,
    );
}

fn main() {
    println!("Deviation from the oracle, in units of machine epsilon of the real type.");
    let modes = ["num_complex `/`", "num_complex `fdiv`", "port of the oracle's division"];
    for (mode, name) in modes.iter().enumerate() {
        scalar::DIV_MODE.store(mode as u8, std::sync::atomic::Ordering::Relaxed);
        println!("\n== complex division: {name} ==");
        for variant in ["random", "example3"] {
            run_rrd::<f32>(variant);
            run_rrd::<Complex<f32>>(variant);
            run_rrd::<f64>(variant);
            run_rrd::<Complex<f64>>(variant);
        }
        println!();
        run_qr::<f32>("example3");
        run_qr::<Complex<f32>>("example3");
        run_qr::<f64>("example3");
        run_qr::<Complex<f64>>("example3");
    }
}
