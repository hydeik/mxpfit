//! PROTOTYPE (issue #11): the first two steps of `SelfAdjointConeigenSolver`
//! (`include/mxpfit/self_adjoint_coneigensolver.hpp`): form
//! `G = D (X^T X) D`, then factor `G = Q R`.
//!
//! The QR is hand-written: faer's unpivoted QR skips the small columns of a
//! graded matrix. It follows `Eigen::HouseholderQR` (same reflector
//! convention, every reflector applied), in its unblocked form.

use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, MatMut, Par};
use num_traits::{Float, Zero};

use crate::scalar::Scalar;

/// `G = D (X^T X) D`. Plain transpose, not adjoint.
pub fn form_g<T: Scalar>(x: &Mat<T>, d: &[T::Real]) -> Mat<T> {
    let n = x.ncols();
    let mut g = Mat::<T>::zeros(n, n);
    matmul(
        g.as_mut(),
        Accum::Replace,
        x.transpose(),
        x.as_ref(),
        T::one(),
        Par::Seq,
    );
    for j in 0..n {
        for i in 0..n {
            g[(i, j)] = g[(i, j)].mul_real(d[i] * d[j]);
        }
    }
    g
}

/// Householder QR in place: on exit the upper triangle holds `R`, the part
/// below the diagonal the essential parts of the reflectors.
pub fn householder_qr_in_place<T: Scalar>(mut a: MatMut<'_, T>) -> Vec<T> {
    let m = a.nrows();
    let n = a.ncols();
    let size = m.min(n);
    let mut h_coeffs = Vec::with_capacity(size);
    let tol = T::Real::min_positive_value();

    for k in 0..size {
        // Reflector H = I - tau v v^H with H a(k.., k) = beta e_1, v(0) = 1.
        let c0 = a[(k, k)];
        let mut tail_sq_norm = T::Real::zero();
        for i in (k + 1)..m {
            tail_sq_norm = tail_sq_norm + a[(i, k)].abs2();
        }

        let (tau, beta) = if tail_sq_norm <= tol && c0.imag() * c0.imag() <= tol {
            for i in (k + 1)..m {
                a[(i, k)] = T::zero();
            }
            (T::zero(), c0.real())
        } else {
            let mut beta = (c0.abs2() + tail_sq_norm).sqrt();
            if c0.real() >= T::Real::zero() {
                beta = -beta;
            }
            let denom = c0 - T::from_real(beta);
            for i in (k + 1)..m {
                a[(i, k)] = a[(i, k)].cdiv(denom);
            }
            let tau = (T::from_real(beta) - c0).cdiv(T::from_real(beta)).conj();
            (tau, beta)
        };
        a[(k, k)] = T::from_real(beta);
        h_coeffs.push(tau);

        // Apply H from the left to the remaining columns.
        for j in (k + 1)..n {
            let mut tmp = T::zero();
            for i in (k + 1)..m {
                tmp += a[(i, k)].conj() * a[(i, j)];
            }
            tmp += a[(k, j)];
            a[(k, j)] -= tau * tmp;
            for i in (k + 1)..m {
                let v = a[(i, k)];
                a[(i, j)] -= tau * v * tmp;
            }
        }
    }
    h_coeffs
}

/// `R^H` as a dense lower triangular matrix: what the con-eigensolver hands to
/// the one-sided Jacobi SVD.
pub fn r_adjoint<T: Scalar>(qr: &Mat<T>) -> Mat<T> {
    let n = qr.ncols();
    Mat::from_fn(n, n, |i, j| {
        if i >= j {
            qr[(j, i)].conj()
        } else {
            T::zero()
        }
    })
}
