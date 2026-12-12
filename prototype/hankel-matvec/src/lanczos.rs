//! PROTOTYPE (issue #12): port of `partial_lanczos_bidiagonalization.hpp`,
//! generic over the operator through `LinearOperator` instead of Eigen's
//! `operator*`. The starting vector is an input (already normalized).

use num_traits::{Float, Zero};

use crate::linop::LinearOperator;
use crate::scalar::Scalar;

pub struct Lanczos<T: Scalar> {
    pub nrows: usize,
    pub ncols: usize,
    /// Column-major, `nrows x nsteps`.
    pub p: Vec<T>,
    /// Column-major, `ncols x nsteps`.
    pub q: Vec<T>,
    pub alpha: Vec<T::Real>,
    pub beta: Vec<T::Real>,
    pub rank: usize,
    pub error: T::Real,
}

fn norm<T: Scalar>(v: &[T]) -> T::Real {
    v.iter().fold(T::Real::zero(), |s, &x| s + x.abs2()).sqrt()
}

/// PROTOTYPE switch: reorthogonalize with faer's `matmul` (true) or with
/// plain loops in index order (false).
pub static REORTH_WITH_FAER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// `v <- v - B (B^H v)` for the first `k` columns of `basis` (classical
/// Gram-Schmidt, as the C++ `tmp = B.adjoint() * v; v -= B * tmp`).
fn reorthogonalize<T: Scalar>(basis: &[T], len: usize, k: usize, v: &mut [T], tmp: &mut [T]) {
    if REORTH_WITH_FAER.load(std::sync::atomic::Ordering::Relaxed) {
        use faer::linalg::matmul::matmul;
        use faer::{Accum, ColMut, ColRef, MatRef, Par};
        let b = MatRef::from_column_major_slice(&basis[..len * k], len, k);
        let one = <T as Scalar>::one();
        matmul(ColMut::from_slice_mut(&mut tmp[..k]).as_mat_mut(), Accum::Replace, b.adjoint(), ColRef::from_slice(v).as_mat(), one, Par::Seq);
        matmul(ColMut::from_slice_mut(v).as_mat_mut(), Accum::Add, b, ColRef::from_slice(&tmp[..k]).as_mat(), <T as Scalar>::zero() - one, Par::Seq);
        return;
    }
    for j in 0..k {
        let col = &basis[j * len..(j + 1) * len];
        let mut s = T::zero();
        for (&b, &vi) in col.iter().zip(v.iter()) {
            s = s + b.conj() * vi;
        }
        tmp[j] = s;
    }
    for j in 0..k {
        let col = &basis[j * len..(j + 1) * len];
        let t = tmp[j];
        for (vi, &b) in v.iter_mut().zip(col) {
            *vi = *vi - b * t;
        }
    }
}

pub fn partial_lanczos_bidiagonalization<T: Scalar, A: LinearOperator<T>>(
    mat: &mut A,
    nsteps: usize,
    tolerance: T::Real,
    start_vector: &[T],
) -> Lanczos<T> {
    let (m, n) = (mat.nrows(), mat.ncols());
    assert!(nsteps <= m && nsteps <= n);
    let mut p = vec![T::zero(); m * nsteps];
    let mut q = vec![T::zero(); n * nsteps];
    let mut alpha = vec![T::Real::zero(); nsteps];
    let mut beta = vec![T::Real::zero(); nsteps - 1];
    let mut tmp = vec![T::zero(); nsteps];
    let one = <T::Real as num_traits::One>::one();

    q[..n].copy_from_slice(start_vector);
    mat.apply(&q[..n], &mut p[..m]);
    let a1 = norm(&p[..m]);
    if a1 > T::Real::zero() {
        let s = one / a1;
        p[..m].iter_mut().for_each(|x| *x = x.mul_real(s));
    }
    alpha[0] = a1;

    let tol2 = tolerance * tolerance;
    let mut fnorm_a = a1 * a1;
    let mut error = T::Real::zero();
    let mut irank = 0;

    loop {
        irank += 1;
        if irank >= nsteps {
            break;
        }
        let (p_done, p_rest) = p.split_at_mut(irank * m);
        let (q_done, q_rest) = q.split_at_mut(irank * n);
        let p1 = &p_done[(irank - 1) * m..];
        let q1 = &q_done[(irank - 1) * n..];
        let p2 = &mut p_rest[..m];
        let q2 = &mut q_rest[..n];

        // q2 <- A^H p1 - alpha(i-1) q1
        mat.apply_adjoint(p1, q2);
        let a = alpha[irank - 1];
        for (x, &y) in q2.iter_mut().zip(q1) {
            *x = *x - y.mul_real(a);
        }
        reorthogonalize(q_done, n, irank, q2, &mut tmp);
        let b1 = norm(q2);
        if b1 > T::Real::zero() {
            let s = one / b1;
            q2.iter_mut().for_each(|x| *x = x.mul_real(s));
        }
        beta[irank - 1] = b1;

        // p2 <- A q2 - beta(i-1) p1
        mat.apply(q2, p2);
        for (x, &y) in p2.iter_mut().zip(p1) {
            *x = *x - y.mul_real(b1);
        }
        reorthogonalize(p_done, m, irank, p2, &mut tmp);
        let a2 = norm(p2);
        if a2 > T::Real::zero() {
            let s = one / a2;
            p2.iter_mut().for_each(|x| *x = x.mul_real(s));
        }
        alpha[irank] = a2;

        let t = a2 * a2 + b1 * b1;
        fnorm_a = fnorm_a + t;
        error = t / fnorm_a;
        if error <= tol2 {
            break;
        }
    }

    Lanczos { nrows: m, ncols: n, p, q, alpha, beta, rank: irank, error }
}
