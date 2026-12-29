//! Measurement for issue #169, not to be merged: a reference for the smallest
//! singular value that is more accurate than a singular value decomposition in
//! double precision.
//!
//! With `L = U S V^H` as computed, the columns of `B = L V` are formed with
//! compensated sums, as in twice the working precision. They are nearly
//! orthogonal but for the small ones. The error of a QR factorization of `B`
//! is small relative to each column, and so is that of the one-sided Jacobi
//! rotations of its factor. The smallest singular value therefore has a small
//! error relative to `u ||L||` also where it is of that size itself.
use crate::qr_update::{fresh_r, norm};
use crate::scalar::Scalar;

/// `x + y` and its error.
#[inline(always)]
fn two_sum(x: f64, y: f64) -> (f64, f64) {
    let s = x + y;
    let b = s - x;
    (s, (x - (s - b)) + (y - b))
}

#[inline(always)]
fn split(x: f64) -> (f64, f64) {
    let c = 134_217_729.0 * x;
    let high = c - (c - x);
    (high, x - high)
}

/// Adds the products `sign a[i].part x` to the compensated sums.
fn axpy(sum: &mut [f64], err: &mut [f64], a: impl Iterator<Item = f64>, x: f64) {
    if x == 0.0 {
        return;
    }
    let (xh, xl) = split(x);
    for ((s, e), a) in sum.iter_mut().zip(err).zip(a) {
        let p = a * x;
        let (ah, al) = split(a);
        let ep = ((ah * xh - p) + ah * xl + al * xh) + al * xl;
        let (t, es) = two_sum(*s, p);
        *s = t;
        *e += ep + es;
    }
}

/// `a w` for the column-major `a` with `rows` rows, by compensated sums.
pub(crate) fn product<W: Scalar<Real = f64>>(a: &[W], rows: usize, w: &[W]) -> Vec<W> {
    let zero = vec![0.0; rows];
    let (mut re, mut re_err) = (zero.clone(), zero.clone());
    let (mut im, mut im_err) = (zero.clone(), zero);
    for (column, &w) in a.chunks_exact(rows).zip(w) {
        let (x, y) = (w.real(), w.imag());
        axpy(&mut re, &mut re_err, column.iter().map(|a| a.real()), x);
        axpy(&mut re, &mut re_err, column.iter().map(|a| a.imag()), -y);
        axpy(&mut im, &mut im_err, column.iter().map(|a| a.real()), y);
        axpy(&mut im, &mut im_err, column.iter().map(|a| a.imag()), x);
    }
    (0..rows)
        .map(|i| W::from_re_im(re[i] + re_err[i], im[i] + im_err[i]))
        .collect()
}

/// `||a w|| / ||w||`.
pub(crate) fn quotient<W: Scalar<Real = f64>>(a: &[W], rows: usize, w: &[W]) -> f64 {
    norm(&product(a, rows, w)) / norm(w)
}

/// The smallest singular value of `a z`, for the column-major `z` with nearly
/// orthonormal columns.
pub(crate) fn smallest<W: Scalar<Real = f64>>(a: &[W], rows: usize, z: &[W], cols: usize) -> f64 {
    if rows < cols {
        return 0.0;
    }
    let mut b = Vec::with_capacity(rows * cols);
    for z in z.chunks_exact(z.len() / cols) {
        b.extend(product(a, rows, z));
    }
    let r = fresh_r(&mut b, rows, cols);
    if (0..cols).any(|i| r[i * cols + i].abs() == 0.0) {
        return 0.0;
    }
    jacobi(r, cols)
}

/// The smallest singular value of the `m x m` matrix `r`, by rotations of its
/// columns until all are orthogonal to rounding: a method whose error is small
/// relative to each singular value for nearly orthogonal, graded columns, and
/// which close singular values do not slow down.
fn jacobi<W: Scalar<Real = f64>>(mut r: Vec<W>, m: usize) -> f64 {
    for _ in 0..60 {
        let mut done = true;
        for j in 1..m {
            for i in 0..j {
                let (head, tail) = r.split_at_mut(j * m);
                let (x, y) = (&mut head[i * m..(i + 1) * m], &mut tail[..m]);
                let (a, b) = (norm(x).powi(2), norm(y).powi(2));
                let mut c = W::zero_impl();
                for (x, y) in x.iter().zip(y.iter()) {
                    c += x.conj() * *y;
                }
                let size = c.abs();
                if size <= 1e-15 * (a * b).sqrt() {
                    continue;
                }
                done = false;
                let phase = c.div_real(size);
                let zeta = (b - a) / (2.0 * size);
                let t = zeta.signum() / (zeta.abs() + zeta.hypot(1.0));
                let cosine = 1.0 / t.hypot(1.0);
                let sine = t * cosine;
                for (x, y) in x.iter_mut().zip(y.iter_mut()) {
                    let (p, q) = (*x, *y * phase.conj());
                    *x = p.mul_real(cosine) - q.mul_real(sine);
                    *y = p.mul_real(sine) + q.mul_real(cosine);
                }
            }
        }
        if done {
            break;
        }
    }
    r.chunks_exact(m).map(norm).fold(f64::INFINITY, f64::min)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The columns `(1, d, 0)` and `(1, 0, d)`: the smallest singular value is
    /// `d` exactly, and lost to rounding in the products of the columns.
    #[test]
    fn a_smallest_value_below_the_rounding_errors() {
        for d in [1e-3, 1e-12, 1e-17, 1e-25] {
            let a = [1.0, d, 0.0, 1.0, 0.0, d];
            let h = 0.5f64.sqrt();
            let value = smallest(&a, 3, &[h, h, h, -h], 2);
            assert!((value / d - 1.0).abs() < 1e-12, "{d:e} {value:e}");
        }
    }

    /// Close and equal smallest values, behind rotations of both sides.
    #[test]
    fn close_smallest_values() {
        for low in [[1e-9, 1e-9 * (1.0 + 1e-7)], [3e-17, 3e-17]] {
            // diag(1, low) times the rotation of all three coordinates.
            let (c, s) = (0.6, 0.8);
            let v = [c, s * c, s * s, -s, c * c, c * s, 0.0, -s, c];
            let d = [1.0, low[0], low[1]];
            let a: Vec<f64> = (0..9).map(|i| d[i % 3] * v[3 * (i % 3) + i / 3]).collect();
            // The right singular vectors are the rows of `v`.
            let value = smallest(&a, 3, &v, 3);
            assert!((value / low[0] - 1.0).abs() < 1e-3, "{low:?} {value:e}");
        }
    }
}
