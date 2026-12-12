//! PROTOTYPE (issue #14): least-squares solves for the weights on faer.
//! Throwaway; never merged. See README.md.
#![allow(dead_code)]

#[path = "../../scalar-abstraction/src/scalar.rs"]
mod scalar;
#[path = "../../hankel-matvec/src/harness.rs"]
mod harness;
mod bin_extra;
mod solvers;
mod vandermonde;

use num_complex::Complex;
use serde_json::Value;

use solvers::*;
use vandermonde::*;

type C64 = Complex<f64>;

fn cval<C: Cplx>(v: &Value) -> C {
    let f = |x: &Value| x.as_f64().unwrap_or(f64::NAN);
    C::from_c64(if v.is_array() { C64::new(f(&v[0]), f(&v[1])) } else { C64::new(f(v), 0.0) })
}
fn cvec<C: Cplx>(v: &Value) -> Vec<C> {
    v.as_array().unwrap().iter().map(cval).collect()
}

struct Case<C> {
    name: String,
    v: Vandermonde<C>,
    rhs: Vec<C>,
    eps: f64,
    max_iters: usize,
}

/// Deviation from a reference in units of the machine epsilon:
/// (weights, normwise; fitted values `V w`, relative to `|rhs|`), and the
/// relative residual of `w` itself.
fn compare<C: Cplx>(case: &Case<C>, w: &[C], w_ref: &[C]) -> (f64, f64, f64) {
    let (mut e2, mut n2) = (0.0, 0.0);
    for (a, b) in w.iter().zip(w_ref) {
        e2 += (a.to_c64() - b.to_c64()).norm_sqr();
        n2 += b.to_c64().norm_sqr();
    }
    let (mut f2, mut r2, mut b2) = (0.0, 0.0, 0.0);
    let z: Vec<C64> = case.v.z.iter().map(|x| x.to_c64()).collect();
    let mut pw = vec![C64::new(1.0, 0.0); z.len()];
    for i in 0..case.v.rows {
        let (mut d, mut s) = (C64::new(0.0, 0.0), C64::new(0.0, 0.0));
        for j in 0..z.len() {
            d += pw[j] * (w[j].to_c64() - w_ref[j].to_c64());
            s += pw[j] * w[j].to_c64();
            pw[j] *= z[j];
        }
        let b = case.rhs[i].to_c64();
        f2 += d.norm_sqr();
        r2 += (s - b).norm_sqr();
        b2 += b.norm_sqr();
    }
    ((e2 / n2).sqrt() / C::EPS, (f2 / b2).sqrt() / C::EPS, (r2 / b2).sqrt())
}

fn real<C: Cplx>(x: f64) -> C::Real {
    <C::Real as num_traits::NumCast>::from(x).unwrap()
}
fn f<R: num_traits::ToPrimitive>(x: R) -> f64 {
    x.to_f64().unwrap()
}

fn iterative<C: Cplx>(case: &Case<C>, tag: &str, oracle: (&[C], bool, usize, f64)) {
    let (w_ref, o_conv, o_it, o_err) = oracle;
    let tol = real::<C>(case.eps);
    let fact = GramianLdlt::new(&case.v);
    let i1 = cgls(&case.v, |r| fact.solve(r), &case.rhs, tol, case.max_iters);
    let i0 = cgls(&case.v, |r| r.to_vec(), &case.rhs, tol, case.max_iters);
    let i2 = faer_lsmr(&case.v, None, &case.rhs, tol, case.max_iters);
    let mr = right_preconditioner(&fact);
    let i3 = mr.as_ref().map(|m| faer_lsmr(&case.v, Some(m), &case.rhs, tol, case.max_iters));
    println!("{:<18} {tag} n={:<2} oracle: conv={:<5} it={:<3} err={:<8.1e}", case.name, case.v.z.len(), o_conv, o_it, o_err);
    let line = |label: &str, r: &Iterative<C>| {
        let (dw, df, res) = compare(case, &r.x, w_ref);
        println!("    {label:<28} conv={:<5} it={:<3} err={:<8.1e} dW={:<9.2e} dFit={:<9.2e} resid={:.2e}", r.converged, r.iterations, f(r.error), dw, df, res);
    };
    line("I1 CGLS port, Gramian LDLT", &i1);
    line("I0 CGLS port, no precond", &i0);
    line("I2 faer LSMR, no precond", &i2);
    match &i3 {
        Some(r) => line("I3 faer LSMR, right precond", r),
        None => println!("    I3 faer LSMR, right precond  (D of the factorization is not positive)"),
    }
}

fn dense<C: Cplx>(case: &Case<C>, tag: &str, oracle: (&[C], usize, &[f64])) {
    let (w_ref, o_rank, o_sv) = oracle;
    let a = case.v.dense();
    let d1 = svd_truncated(&a, &case.rhs, 1.0);
    let d2 = col_piv_qr(&a, &case.rhs);
    let d3 = jacobi_truncated(&a, &case.rhs);
    // Singular values of the very same (working precision) matrix, computed in
    // double precision by a one-sided Jacobi SVD: the truth for single
    // precision, a second opinion for double precision.
    let a64 = faer::Mat::<C64>::from_fn(a.nrows(), a.ncols(), |i, j| a[(i, j)].to_c64());
    let truth = jacobi_truncated(&a64, &vec![C64::new(0.0, 0.0); a.nrows()]).singular_values;
    // Largest error of a singular value: relative to itself, in eps.
    // Meaningful in single precision only; not reported in double precision.
    let single = C::EPS > 1.0e-10;
    let rel = |s: &[f64]| if single { s.iter().zip(&truth).map(|(&x, &t)| (x - t).abs() / t).fold(0.0, f64::max) / C::EPS } else { f64::NAN };
    let sv = |d: &Dense<C>| d.singular_values.iter().map(|&x| f(x)).collect::<Vec<f64>>();
    println!("{:<18} {tag} n={:<2} oracle: rank={:<2} cond={:.1e} n*eps={:.1e} relS={:.2e}", case.name, case.v.z.len(), o_rank, truth[0] / truth[truth.len() - 1], case.v.z.len() as f64 * C::EPS, rel(o_sv));
    let line = |label: &str, d: &Dense<C>| {
        let (dw, df, res) = compare(case, &d.x, w_ref);
        println!("    {label:<28} rank={:<2} relS={:<8.2e} dW={:<9.2e} dFit={:<9.2e} resid={:.2e}", d.rank, rel(&sv(d)), dw, df, res);
    };
    line("D1 faer SVD, Eigen's cut", &d1);
    let sweeps = || SWEEPS.load(std::sync::atomic::Ordering::Relaxed);
    line("D3 own Jacobi SVD, same cut", &d3);
    let d4 = qr_jacobi_truncated(&a, &case.rhs);
    let s4 = sweeps();
    line(&format!("D4 QR + own Jacobi ({s4} sw.)"), &d4);
    SWEEP_CAP.store(30, std::sync::atomic::Ordering::Relaxed);
    let d4c = qr_jacobi_truncated(&a, &case.rhs);
    let s4c = sweeps();
    SWEEP_CAP.store(0, std::sync::atomic::Ordering::Relaxed);
    line(&format!("D4c same, <= 30 sw. ({s4c})"), &d4c);
    line("D6 QR + faer SVD", &qr_svd_truncated(&a, &case.rhs));
    let (dw, df, res) = compare(case, &d2, w_ref);
    println!("    {:<28} {:<24} dW={:<9.2e} dFit={:<9.2e} resid={:.2e}", "D2 faer col-piv QR", "", dw, df, res);
}

/// The whole of `solve_overdetermined_vandermonde`: I1, then D1 on failure.
fn composite<C: Cplx>(case: &Case<C>, tag: &str, w_ref: &[C], o_conv: bool) {
    let fact = GramianLdlt::new(&case.v);
    let i1 = cgls(&case.v, |r| fact.solve(r), &case.rhs, real::<C>(case.eps), case.max_iters);
    let path = |c: bool| if c { "CGLS" } else { "SVD" };
    print!("{:<18} {tag} oracle path={:<4} port path={:<4}", case.name, path(o_conv), path(i1.converged));
    let ws = if i1.converged {
        vec![("", i1.x)]
    } else {
        let a = case.v.dense();
        vec![("faer SVD:", svd_truncated(&a, &case.rhs, 1.0).x), ("own Jacobi:", jacobi_truncated(&a, &case.rhs).x)]
    };
    for (label, w) in ws {
        let (dw, df, res) = compare(case, &w, w_ref);
        print!("  {label} dW={:<8.2e} dFit={:<8.2e} resid={:.2e}", dw, df, res);
    }
    println!();
}

fn fixture_cases<C: Cplx>(tag: &str) -> Vec<(Case<C>, Vec<C>, Value)> {
    ["random", "sinc_n256"]
        .iter()
        .map(|variant| {
            let name = format!("vandermonde_least_squares_{variant}");
            let fx = harness::load("kernel", &name, tag);
            let inp = &fx["input"];
            let rhs: Vec<C> = cvec(&inp["rhs"]);
            let case = Case {
                name: format!("fixture {variant}"),
                v: Vandermonde { rows: rhs.len(), z: cvec(&inp["roots"]) },
                rhs,
                eps: inp["eps"].as_f64().unwrap(),
                max_iters: inp["max_iterations"].as_u64().unwrap() as usize,
            };
            (case, cvec(&fx["output"]["weights"]), fx["diagnostics"].clone())
        })
        .collect()
}

fn probe_cases<C: Cplx>(tag: &str) -> Vec<(Case<C>, Value)> {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/target/probe.json");
    let all: Value = serde_json::from_str(&std::fs::read_to_string(path).expect("run the C++ probe first, see README.md")).unwrap();
    all["cases"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|c| c["scalar"] == tag)
        .map(|c| {
            let rhs: Vec<C> = cvec(&c["rhs"]);
            let case = Case {
                name: c["name"].as_str().unwrap().to_string(),
                v: Vandermonde { rows: rhs.len(), z: cvec(&c["roots"]) },
                rhs,
                eps: c["eps"].as_f64().unwrap(),
                max_iters: c["max_iterations"].as_u64().unwrap() as usize,
            };
            (case, c.clone())
        })
        .collect()
}

fn run<C: Cplx>(section: usize, fixture_tags: &[&str], probe_tag: &str) {
    if section == 0 {
        for tag in fixture_tags {
            for (case, w, diag) in fixture_cases::<C>(tag) {
                iterative(&case, tag, (&w, diag["cgls_converged"].as_bool().unwrap(), diag["cgls_iterations"].as_u64().unwrap() as usize, diag["cgls_error"].as_f64().unwrap()));
            }
        }
    }
    for (case, c) in probe_cases::<C>(probe_tag) {
        let g = &c["cgls"];
        let conv = g["converged"].as_bool().unwrap();
        match section {
            0 => iterative(&case, probe_tag, (&cvec::<C>(&g["weights"]), conv, g["iterations"].as_u64().unwrap() as usize, g["error"].as_f64().unwrap_or(f64::NAN))),
            1 => dense(&case, probe_tag, (&cvec::<C>(&c["svd"]["weights"]), c["svd"]["rank"].as_u64().unwrap() as usize, &harness::real_vector(&c["svd"]["singular_values"]))),
            _ => composite(&case, probe_tag, &cvec::<C>(&c["library"]["weights"]), conv),
        }
    }
}

fn main() {
    scalar::DIV_MODE.store(2, std::sync::atomic::Ordering::Relaxed);
    match std::env::args().nth(1).as_deref() {
        Some("gramian") => {
            bin_extra::gramian();
            return bin_extra::gramian_all();
        },
        Some("bench") => return bin_extra::bench(),
        _ => {},
    }
    scalar::DIV_MODE.store(2, std::sync::atomic::Ordering::Relaxed);
    let titles = [
        "ITERATIVE SOLVE (reference: the oracle's CGLS weights; dW, dFit in eps)",
        "DENSE SOLVE (reference: the oracle's jacobiSvd().solve() weights)",
        "WHOLE SOLVE: CGLS port, then a truncated SVD solve on failure (reference: solve_overdetermined_vandermonde)",
    ];
    for (section, title) in titles.iter().enumerate() {
        println!("\n==== {title} ====");
        run::<Complex<f32>>(section, &["f32", "c32"], "c32");
        run::<Complex<f64>>(section, &["f64", "c64"], "c64");
    }
}
