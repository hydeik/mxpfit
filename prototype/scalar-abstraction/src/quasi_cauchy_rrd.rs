//! PROTOTYPE (issue #11): port of `SelfAdjointQuasiCauchyRRD`
//! (`include/mxpfit/quasi_cauchy_rrd.hpp`), preserving the order of operations.
//!
//! Rank-revealing decomposition `C = X D^2 X^H`, `X = P L`, of
//! `C(i, j) = a(i) conj(a(j)) / (x(i) + conj(x(j)))`.

use faer::{Col, Mat};
use num_traits::{Float, One, Zero};

use crate::scalar::Scalar;

pub struct QuasiCauchyRrd<T: Scalar> {
    /// `X = P L`, `n x rank`.
    pub x: Mat<T>,
    /// Diagonal of `D`, length `rank`.
    pub d: Col<T::Real>,
}

impl<T: Scalar> QuasiCauchyRrd<T> {
    pub fn rank(&self) -> usize {
        self.d.nrows()
    }
}

pub fn self_adjoint_quasi_cauchy_rrd<T: Scalar>(
    a: &[T],
    x: &[T],
    threshold: T::Real,
) -> QuasiCauchyRrd<T> {
    assert_eq!(a.len(), x.len());
    let n = a.len();

    let mut a = a.to_vec();
    let mut x = x.to_vec();
    let mut work = vec![T::zero(); n];
    let mut ipiv: Vec<usize> = (0..n).collect();

    let rank = pivot_order(&mut a, &mut x, &mut work, &mut ipiv, threshold);

    let mut mat_pl = Mat::<T>::zeros(n, rank);
    let mut vec_d = Col::<T::Real>::zeros(rank);
    factorize(&mut a, &x, &mut mat_pl, &mut vec_d);

    // Apply the row permutation.
    for j in 0..rank {
        for i in 0..n {
            work[ipiv[i]] = mat_pl[(i, j)];
        }
        for i in 0..n {
            mat_pl[(i, j)] = work[i];
        }
    }

    QuasiCauchyRrd { x: mat_pl, d: vec_d }
}

/// Gaussian elimination with complete pivoting on the diagonal of the Schur
/// complement. Reorders `a`, `x` and `ipiv`; returns the revealed rank.
fn pivot_order<T: Scalar>(
    a: &mut [T],
    x: &mut [T],
    g: &mut [T],
    ipiv: &mut [usize],
    threshold: T::Real,
) -> usize {
    let n = a.len();

    // g(i) = a(i) conj(a(i)) / (x(i) + conj(x(i)))
    for i in 0..n {
        g[i] = (a[i] * a[i].conj()).cdiv(x[i] + x[i].conj());
    }

    let mut m = 0;
    while m < n {
        // Find m <= l < n such that |g(l)| = max_{m <= k < n} |g(k)|.
        let mut l = m;
        let mut max_diag = T::Real::zero();
        for k in m..n {
            let abs_gk = g[k].abs();
            if abs_gk > max_diag {
                max_diag = abs_gk;
                l = k;
            }
        }

        if max_diag < threshold {
            break;
        }

        if l != m {
            ipiv.swap(l, m);
            g.swap(l, m);
            a.swap(l, m);
            x.swap(l, m);
        }

        // Update the diagonal of the Schur complement.
        let xm = x[m];
        let ym = x[m].conj();
        for k in (m + 1)..n {
            let s1 = (x[k] - xm).cdiv(x[k] + ym);
            g[k] *= s1 * s1.conj();
        }
        m += 1;
    }
    m
}

fn factorize<T: Scalar>(a: &mut [T], x: &[T], mat_pl: &mut Mat<T>, vec_d: &mut Col<T::Real>) {
    let n = mat_pl.nrows();
    let m = mat_pl.ncols();
    if m == 0 {
        return;
    }

    let b0 = a[0].conj();
    let y0 = x[0].conj();
    for l in 0..n {
        mat_pl[(l, 0)] = (a[l] * b0).cdiv(x[l] + y0);
    }

    for k in 1..m {
        // Upgrade the generators.
        let xkm1 = x[k - 1];
        let ykm1 = xkm1.conj();
        for l in k..n {
            a[l] *= (x[l] - xkm1).cdiv(x[l] + ykm1);
        }
        // Extract the k-th column of the Cholesky factor.
        let bk = a[k].conj();
        let yk = x[k].conj();
        for l in k..n {
            mat_pl[(l, k)] = (a[l] * bk).cdiv(x[l] + yk);
        }
    }

    // Scale the strictly lower triangular part: the diagonal holds D^2 and
    // L = tril(G) D^{-2} + I.
    for j in 0..m {
        let djj = mat_pl[(j, j)].real();
        let scale = T::Real::one() / djj;

        mat_pl[(j, j)] = T::one();
        vec_d[j] = djj.sqrt();
        for i in (j + 1)..n {
            mat_pl[(i, j)] = mat_pl[(i, j)].mul_real(scale);
        }
    }
}
