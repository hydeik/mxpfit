//! PROTOTYPE (issue #14): the candidate solvers.

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::matrix_free::lsmr::{lsmr, lsmr_scratch, LsmrParams};
use faer::matrix_free::{BiLinOp, IdentityPrecond, InitialGuessStatus};
use faer::linalg::solvers::SolveLstsq;
use faer::{ColMut, ColRef, Mat, Par};
use num_traits::Float;

use crate::scalar::Scalar;
use crate::vandermonde::{Cplx, GramianLdlt, Vandermonde};

pub struct Iterative<C: Scalar> {
    pub x: Vec<C>,
    pub iterations: usize,
    pub error: C::Real,
    pub converged: bool,
}

fn norm2<C: Scalar>(v: &[C]) -> C::Real {
    v.iter().fold(<C::Real as num_traits::Zero>::zero(), |s, x| s + x.abs2())
}
/// `Re(a^H b)`.
fn rdot<C: Scalar>(a: &[C], b: &[C]) -> C::Real {
    a.iter().zip(b).fold(<C::Real as num_traits::Zero>::zero(), |s, (&x, &y)| s + (x.conj() * y).real())
}

/// Candidate I1. Port of Eigen's `least_square_conjugate_gradient` with a zero
/// initial guess, generic over the operator and the preconditioner, and of
/// the convergence verdict of `LeastSquaresConjugateGradient`.
pub fn cgls<C: Scalar, A: BiLinOp<C>>(a: &A, precond: impl Fn(&[C]) -> Vec<C>, rhs: &[C], tol: C::Real, max_iters: usize) -> Iterative<C> {
    let (m, n) = (a.nrows(), a.ncols());
    let par = Par::Seq;
    let mut buf = MemBuffer::new(a.apply_scratch(1, par).or(a.transpose_apply_scratch(1, par)));
    let mut mul = |x: &[C], y: &mut [C]| a.apply(ColMut::from_slice_mut(y).as_mat_mut(), ColRef::from_slice(x).as_mat(), par, MemStack::new(&mut buf));
    let mut buf2 = MemBuffer::new(a.transpose_apply_scratch(1, par));
    let mut mul_adj = |x: &[C], y: &mut [C]| a.adjoint_apply(ColMut::from_slice_mut(y).as_mat_mut(), ColRef::from_slice(x).as_mat(), par, MemStack::new(&mut buf2));

    let mut x = vec![C::zero(); n];
    let mut residual = rhs.to_vec();
    let mut normal_residual = vec![C::zero(); n];
    mul_adj(&residual, &mut normal_residual);

    let rhs_norm2 = norm2(&normal_residual);
    let zero = <C::Real as num_traits::Zero>::zero();
    if rhs_norm2 == zero {
        return Iterative { x, iterations: 0, error: zero, converged: true };
    }
    let threshold = tol * tol * rhs_norm2;
    let mut residual_norm2 = norm2(&normal_residual);
    let mut i = 0;
    if residual_norm2 >= threshold {
        let mut p = precond(&normal_residual);
        let mut tmp = vec![C::zero(); m];
        let mut abs_new = rdot(&normal_residual, &p);
        while i < max_iters {
            mul(&p, &mut tmp);
            let alpha = abs_new / norm2(&tmp);
            for j in 0..n {
                x[j] = x[j] + p[j].mul_real(alpha);
            }
            for j in 0..m {
                residual[j] = residual[j] - tmp[j].mul_real(alpha);
            }
            mul_adj(&residual, &mut normal_residual);
            residual_norm2 = norm2(&normal_residual);
            if residual_norm2 < threshold {
                break;
            }
            let z = precond(&normal_residual);
            let abs_old = abs_new;
            abs_new = rdot(&normal_residual, &z);
            let beta = abs_new / abs_old;
            for j in 0..n {
                p[j] = z[j] + p[j].mul_real(beta);
            }
            i += 1;
        }
    }
    let error = (residual_norm2 / rhs_norm2).sqrt();
    Iterative { x, iterations: i, error, converged: error <= tol }
}

/// Candidates I2 / I3. faer's LSMR, without a preconditioner or with the
/// right preconditioner `M = L^{-H} D^{-1/2}` built from the same
/// factorization (`None` when `D` is not positive).
pub fn faer_lsmr<C: Cplx>(v: &Vandermonde<C>, right: Option<&Mat<C>>, rhs: &[C], tol: C::Real, max_iters: usize) -> Iterative<C> {
    let n = v.z.len();
    let par = Par::Seq;
    let params = LsmrParams { initial_guess: InitialGuessStatus::Zero, rel_tolerance: tol, max_iters, ..Default::default() };
    let mut out = Mat::<C>::zeros(n, 1);
    let b = ColRef::from_slice(rhs).as_mat();
    let res = match right {
        Some(mr) => {
            let mut buf = MemBuffer::new(lsmr_scratch(mr.as_ref(), v, 1, par));
            lsmr(out.as_mut(), mr.as_ref(), v, b, params, |_| {}, par, MemStack::new(&mut buf))
        },
        None => {
            let id = IdentityPrecond { dim: n };
            let mut buf = MemBuffer::new(lsmr_scratch(id, v, 1, par));
            lsmr(out.as_mut(), id, v, b, params, |_| {}, par, MemStack::new(&mut buf))
        },
    };
    let x = (0..n).map(|j| out[(j, 0)]).collect();
    match res {
        Ok(info) => Iterative { x, iterations: info.iter_count, error: info.rel_residual, converged: true },
        Err(faer::matrix_free::lsmr::LsmrError::NoConvergence { rel_residual, .. }) => Iterative { x, iterations: max_iters, error: rel_residual, converged: false },
    }
}

/// `L^{-H} D^{-1/2}` as a dense matrix, if `D > 0`.
pub fn right_preconditioner<C: Cplx>(f: &GramianLdlt<C>) -> Option<Mat<C>> {
    let n = f.invdiag.len();
    let zero = <C::Real as num_traits::Zero>::zero();
    let mut m = Mat::<C>::zeros(n, n);
    for c in 0..n {
        let d = f.ldlt[c + c * n].real();
        if !(d > zero) || !d.is_finite() {
            return None;
        }
        // Column c of L^{-H} D^{-1/2}: back substitution on e_c / sqrt(d_c).
        let mut x = vec![C::zero(); n];
        x[c] = C::from_real(<C::Real as num_traits::One>::one() / d.sqrt());
        for j in (0..n).rev() {
            for i in j + 1..n {
                x[j] = x[j] - f.ldlt[i + j * n].conj() * x[i];
            }
        }
        for i in 0..n {
            m[(i, c)] = x[i];
        }
    }
    Some(m)
}

/// PROTOTYPE switch: limit on the sweeps of the own Jacobi SVD (0 = the
/// oracle's limit `n (n - 1) / 2`), and the sweeps the last call made.
pub static SWEEP_CAP: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
pub static SWEEPS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

pub struct Dense<C: Scalar> {
    pub x: Vec<C>,
    pub rank: usize,
    pub singular_values: Vec<C::Real>,
}

/// Candidate D1. faer's thin SVD with the truncation rule of Eigen's
/// `SVDBase::rank()`: singular values below `max(n * eps * s_0, min)` are
/// dropped. `scale` multiplies the threshold (1 = Eigen's rule).
pub fn svd_truncated<C: Cplx>(a: &Mat<C>, rhs: &[C], scale: f64) -> Dense<C> {
    let (m, n) = (a.nrows(), a.ncols());
    let svd = a.thin_svd().unwrap();
    let (u, v, s) = (svd.U(), svd.V(), svd.S().column_vector());
    let diag = m.min(n);
    let s: Vec<C::Real> = (0..diag).map(|i| s[i].real()).collect();
    let eps = <C::Real as Float>::epsilon();
    let threshold = <C::Real as num_traits::NumCast>::from(diag.max(1) as f64 * scale).unwrap() * eps;
    let pre = (s[0] * threshold).max(<C::Real as Float>::min_positive_value());
    let mut rank = diag;
    while rank > 0 && s[rank - 1] < pre {
        rank -= 1;
    }
    let mut x = vec![C::zero(); n];
    for k in 0..rank {
        let mut t = C::zero();
        for i in 0..m {
            t = t + u[(i, k)].conj() * rhs[i];
        }
        let t = t.mul_real(<C::Real as num_traits::One>::one() / s[k]);
        for j in 0..n {
            x[j] = x[j] + v[(j, k)] * t;
        }
    }
    Dense { x, rank, singular_values: s }
}

/// Candidate D2. faer's column-pivoted QR least squares; no truncation.
pub fn col_piv_qr<C: Cplx>(a: &Mat<C>, rhs: &[C]) -> Vec<C> {
    let b = Mat::<C>::from_fn(rhs.len(), 1, |i, _| rhs[i]);
    let x = a.col_piv_qr().solve_lstsq(&b);
    (0..a.ncols()).map(|j| x[(j, 0)]).collect()
}

/// Candidate D3. The port's own one-sided Jacobi SVD (`jacobi_svd.hpp`, a
/// kernel that is ported anyway) on the dense Vandermonde matrix, then the
/// same truncation rule as D1.
pub fn jacobi_truncated<C: Cplx>(a: &Mat<C>, rhs: &[C]) -> Dense<C> {
    let (m, n) = (a.nrows(), a.ncols());
    let one = <C::Real as num_traits::One>::one();
    let zero = <C::Real as num_traits::Zero>::zero();
    let two = one + one;
    let eps = <C::Real as Float>::epsilon();
    let tol = eps * <C::Real as num_traits::NumCast>::from(n as f64).unwrap().sqrt();
    let mut u: Vec<Vec<C>> = (0..n).map(|j| (0..m).map(|i| a[(i, j)]).collect()).collect();
    let mut v: Vec<Vec<C>> = (0..n).map(|j| (0..n).map(|i| if i == j { C::one() } else { C::zero() }).collect()).collect();
    let sq = |x: &[C]| x.iter().fold(zero, |s, y| s + y.abs2());
    let rotate = |w: &mut [Vec<C>], i: usize, j: usize, cs: C::Real, sn: C| {
        let (lo, hi) = w.split_at_mut(j);
        for (t1, t2) in lo[i].iter_mut().zip(hi[0].iter_mut()) {
            let (a1, a2) = (*t1, *t2);
            *t1 = a1.mul_real(cs) - sn * a2;
            *t2 = sn.conj() * a1 + a2.mul_real(cs);
        }
    };
    let mut max_resid = tol + one;
    let cap = SWEEP_CAP.load(std::sync::atomic::Ordering::Relaxed);
    let max_sweep = if cap > 0 { (n * (n - 1) / 2).min(cap) } else { n * (n - 1) / 2 };
    let mut nsweep = max_sweep + 1;
    loop {
        nsweep -= 1;
        if nsweep == 0 || !(max_resid > tol) {
            SWEEPS.store(max_sweep - nsweep, std::sync::atomic::Ordering::Relaxed);
            break;
        }
        max_resid = zero;
        for j in 1..n {
            let b = sq(&u[j]);
            for i in 0..j {
                let a = sq(&u[i]);
                let c = u[i].iter().zip(&u[j]).fold(C::zero(), |s, (&x, &y)| s + x.conj() * y);
                max_resid = max_resid.max(c.abs() / (a * b).sqrt());
                if c == C::zero() {
                    continue;
                }
                let zeta = (a - b) / (two * c.abs());
                let w = (zeta * zeta + one).sqrt();
                let t = if zeta > zero { one / (zeta + w) } else { one / (zeta - w) };
                let cs = one / (t * t + one).sqrt();
                let sn = c.conj().cdiv(C::from_real(c.abs())).mul_real(-t * cs);
                rotate(&mut u, i, j, cs, sn);
                rotate(&mut v, i, j, cs, sn);
            }
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    let sigma: Vec<C::Real> = u.iter().map(|c| sq(c).sqrt()).collect();
    order.sort_by(|&p, &q| sigma[q].partial_cmp(&sigma[p]).unwrap());
    let s: Vec<C::Real> = order.iter().map(|&k| sigma[k]).collect();
    let threshold = <C::Real as num_traits::NumCast>::from(n.max(1) as f64).unwrap() * eps;
    let pre = (s[0] * threshold).max(<C::Real as Float>::min_positive_value());
    let mut rank = n;
    while rank > 0 && s[rank - 1] < pre {
        rank -= 1;
    }
    let mut x = vec![C::zero(); n];
    for &k in &order[..rank] {
        // t = u_k^H rhs / sigma_k with u_k = (column k) / sigma_k.
        let t = u[k].iter().zip(rhs).fold(C::zero(), |s, (&p, &q)| s + p.conj() * q);
        let t = t.mul_real(one / (sigma[k] * sigma[k]));
        for j in 0..n {
            x[j] = x[j] + v[k][j] * t;
        }
    }
    Dense { x, rank, singular_values: s }
}

/// Candidate D4. The structure of Eigen's `JacobiSVD`: a column-pivoted QR
/// factorization first (faer's), then the own one-sided Jacobi SVD on the
/// `n x n` triangular factor, same truncation.
pub fn qr_jacobi_truncated<C: Cplx>(a: &Mat<C>, rhs: &[C]) -> Dense<C> {
    qr_then(a, rhs, true)
}

/// Candidate D6. Column-pivoted QR, then faer's SVD of the triangular factor.
pub fn qr_svd_truncated<C: Cplx>(a: &Mat<C>, rhs: &[C]) -> Dense<C> {
    qr_then(a, rhs, false)
}

fn qr_then<C: Cplx>(a: &Mat<C>, rhs: &[C], jacobi: bool) -> Dense<C> {
    let (m, n) = (a.nrows(), a.ncols());
    let qr = a.col_piv_qr();
    let q = qr.compute_thin_Q();
    let r = qr.thin_R().to_owned();
    // A P^T = Q R: column j of Q R is column fwd[j] of A.
    let (fwd, _) = qr.P().arrays();
    let mut c = vec![C::zero(); n];
    for k in 0..n {
        for i in 0..m {
            c[k] = c[k] + q[(i, k)].conj() * rhs[i];
        }
    }
    let d = if jacobi { jacobi_truncated(&r, &c) } else { svd_truncated(&r, &c, 1.0) };
    let mut x = vec![C::zero(); n];
    for j in 0..n {
        x[fwd[j]] = d.x[j];
    }
    Dense { x, rank: d.rank, singular_values: d.singular_values }
}
