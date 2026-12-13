//! PROTOTYPE (issue #14): the column Vandermonde matrix `V(i, j) = z_j^i`
//! behind faer's `LinOp` / `BiLinOp`, the arithmetic of
//! `vandermonde_matrix.hpp` step for step, and the structured `L D L^H`
//! factorization of its Gramian from `vandermonde_least_squares.hpp`.

use faer::dyn_stack::{MemStack, StackReq};
use faer::matrix_free::{BiLinOp, LinOp};
use faer::{MatMut, MatRef, Par};
use num_complex::Complex;
use num_traits::Float;

use crate::harness::Harness;
use crate::scalar::Scalar;

/// What the prototype needs from a complex scalar beyond `Scalar`.
pub trait Cplx: Harness {
    /// `std::pow(z, complex(m))` of libc++: `exp(m * log(z))`.
    fn cpow(self, m: usize) -> Self;
}
macro_rules! impl_cplx {
    ($t:ty) => {
        impl Cplx for Complex<$t> {
            fn cpow(self, m: usize) -> Self {
                let m = m as $t;
                let (lr, li) = (self.re.hypot(self.im).ln(), self.im.atan2(self.re));
                let (yr, yi) = (m * lr, m * li);
                if yi == 0.0 {
                    Complex::new(yr.exp(), yi)
                } else {
                    let e = yr.exp();
                    Complex::new(e * yi.cos(), e * yi.sin())
                }
            }
        }
    };
}
impl_cplx!(f32);
impl_cplx!(f64);

#[derive(Debug)]
pub struct Vandermonde<C> {
    pub rows: usize,
    pub z: Vec<C>,
}

impl<C: Cplx> Vandermonde<C> {
    pub fn dense(&self) -> faer::Mat<C> {
        let mut a = faer::Mat::<C>::zeros(self.rows, self.z.len());
        for (j, &x) in self.z.iter().enumerate() {
            let mut v = C::one();
            a[(0, j)] = v;
            for i in 1..self.rows {
                v = v * x;
                a[(i, j)] = v;
            }
        }
        a
    }

    /// `out <- V x`, or `conj(V) x`: running powers, one sum per row.
    fn forward(&self, mut out: MatMut<'_, C>, rhs: MatRef<'_, C>, conj: bool, stack: &mut MemStack) {
        let n = self.z.len();
        let (mut work, _) = stack.make_with(n, |_| C::zero());
        for c in 0..rhs.ncols() {
            for j in 0..n {
                work[j] = rhs[(j, c)];
            }
            out[(0, c)] = sum(&work);
            for i in 1..self.rows {
                for (w, &x) in work.iter_mut().zip(&self.z) {
                    *w = *w * if conj { x.conj() } else { x };
                }
                out[(i, c)] = sum(&work);
            }
        }
    }

    /// `out <- V^T y`, or `V^H y`: Horner's rule, one polynomial per column.
    fn backward(&self, mut out: MatMut<'_, C>, rhs: MatRef<'_, C>, conj: bool) {
        for c in 0..rhs.ncols() {
            for (j, &x) in self.z.iter().enumerate() {
                let x = if conj { x.conj() } else { x };
                let mut s = C::zero();
                for i in (0..self.rows).rev() {
                    s = s * x + rhs[(i, c)];
                }
                out[(j, c)] = s;
            }
        }
    }
}

fn sum<C: Scalar>(v: &[C]) -> C {
    let mut s = C::zero();
    for &x in v {
        s = s + x;
    }
    s
}

impl<C: Cplx> LinOp<C> for Vandermonde<C> {
    fn apply_scratch(&self, _rhs_ncols: usize, _par: Par) -> StackReq {
        StackReq::new::<C>(self.z.len())
    }
    fn nrows(&self) -> usize {
        self.rows
    }
    fn ncols(&self) -> usize {
        self.z.len()
    }
    fn apply(&self, out: MatMut<'_, C>, rhs: MatRef<'_, C>, _par: Par, stack: &mut MemStack) {
        self.forward(out, rhs, false, stack);
    }
    fn conj_apply(&self, out: MatMut<'_, C>, rhs: MatRef<'_, C>, _par: Par, stack: &mut MemStack) {
        self.forward(out, rhs, true, stack);
    }
}

impl<C: Cplx> BiLinOp<C> for Vandermonde<C> {
    fn transpose_apply_scratch(&self, _rhs_ncols: usize, _par: Par) -> StackReq {
        StackReq::empty()
    }
    fn transpose_apply(&self, out: MatMut<'_, C>, rhs: MatRef<'_, C>, _par: Par, _stack: &mut MemStack) {
        self.backward(out, rhs, false);
    }
    fn adjoint_apply(&self, out: MatMut<'_, C>, rhs: MatRef<'_, C>, _par: Par, _stack: &mut MemStack) {
        self.backward(out, rhs, true);
    }
}

/// Port of `VandermondePreconditioner`: `G = V^H V = L D L^H` from the
/// displacement structure of the Gramian, in `O(n^2)` without forming `V`.
pub struct GramianLdlt<C> {
    n: usize,
    /// Column-major; diagonal = `D`, strict lower triangle = `L`.
    pub ldlt: Vec<C>,
    pub invdiag: Vec<C>,
}

/// How the diagonal entry `sigma_k^2` is computed when `conj(z_k) z_k` is 1
/// or close to it.
#[derive(Clone, Copy)]
pub enum Diagonal {
    /// As the oracle: the inner-product formula only when
    /// `|conj(1/z_k) - z_k| < sqrt(min)`, and with `D(k)` (not yet set, read
    /// as zero) in place of `D(j)`.
    Oracle,
    /// Formula (4.14) of Demeure (1989),
    /// `sigma_k^2 = h_kk - sum_{j<k} |L(k,j)|^2 D(j)`, when
    /// `|1 - |z_k|^2| < threshold`, with `h_kk` the diagonal entry of the
    /// Gramian (`m` on the unit circle, as in the paper).
    Corrected(f64),
}

impl<C: Cplx> GramianLdlt<C> {
    pub fn new(v: &Vandermonde<C>) -> Self {
        Self::with(v, Diagonal::Oracle)
    }

    pub fn with(v: &Vandermonde<C>, diagonal: Diagonal) -> Self {
        let z = &v.z;
        let (m, n) = (v.rows, z.len());
        let one = C::one();
        let tiny = <C::Real as Float>::min_positive_value().sqrt();
        let m_real = C::from_real(<C::Real as num_traits::NumCast>::from(m).unwrap());
        let gramian = |i: usize, j: usize| {
            let arg = z[i].conj() * z[j];
            if arg == one {
                m_real
            } else {
                (one - arg.cpow(m)).cdiv(one - arg)
            }
        };
        let mut ldlt = vec![C::zero(); n * n];
        let at = |i: usize, j: usize| i + j * n;

        let mut sigma2 = gramian(0, 0);
        ldlt[0] = one;
        for j in 1..n {
            ldlt[j] = gramian(j, 0).cdiv(sigma2);
        }
        let mut y1: Vec<C> = (0..n).map(|j| one - ldlt[j]).collect();
        let mut y2: Vec<C> = z.iter().map(|x| x.conj().cpow(m)).collect();
        let mut x1: Vec<C> = z.iter().map(|x| one.cdiv(x.conj())).collect();
        let mut x2: Vec<C> = z.iter().map(|x| -x.conj().cpow(m - 1)).collect();
        for v in [&mut y2, &mut x1, &mut x2] {
            let head = v[0];
            for j in 0..n {
                v[j] = v[j] - head * ldlt[j];
            }
        }
        ldlt[0] = sigma2;

        for k in 1..n {
            let (mu1, mu2) = (x1[k], x2[k]);
            let (nu1, nu2) = (y1[k].conj(), y2[k].conj());
            let zk_inv = one.cdiv(z[k]);
            let denom = zk_inv.conj() - z[k];
            let inner = match diagonal {
                Diagonal::Oracle => denom.abs() < tiny,
                Diagonal::Corrected(t) => {
                    let d = (<C::Real as num_traits::One>::one() - z[k].abs2()).abs();
                    d < <C::Real as num_traits::NumCast>::from(t).unwrap()
                },
            };
            if inner {
                match diagonal {
                    Diagonal::Oracle => {
                        // The oracle reads `ldlt(k, k)` here before it is set
                        // (uninitialized there, zero here).
                        sigma2 = m_real;
                        let bkk = ldlt[at(k, k)].real();
                        for j in 0..k {
                            sigma2 = sigma2 - C::from_real(ldlt[at(k, j)].abs2() * bkk);
                        }
                    },
                    Diagonal::Corrected(_) => {
                        sigma2 = gramian(k, k);
                        for j in 0..k {
                            sigma2 = sigma2 - C::from_real(ldlt[at(k, j)].abs2() * ldlt[at(j, j)].real());
                        }
                    },
                }
            } else {
                sigma2 = (mu1 * nu1 + mu2 * nu2).cdiv(denom);
            }
            ldlt[at(k, k)] = sigma2;
            let (c1, c2) = (mu1.conj().cdiv(sigma2), mu2.conj().cdiv(sigma2));
            for i in k + 1..n {
                let b = (c1 * y1[i] + c2 * y2[i]).cdiv(zk_inv - z[i].conj());
                ldlt[at(i, k)] = b;
                x1[i] = x1[i] - mu1 * b;
                x2[i] = x2[i] - mu2 * b;
                y1[i] = y1[i] - nu1.conj() * b;
                y2[i] = y2[i] - nu2.conj() * b;
            }
        }
        let invdiag = (0..n)
            .map(|i| if ldlt[at(i, i)] == C::zero() { one } else { one.cdiv(ldlt[at(i, i)]) })
            .collect();
        Self { n, ldlt, invdiag }
    }

    /// `x <- (L D L^H)^{-1} b`.
    pub fn solve(&self, b: &[C]) -> Vec<C> {
        let n = self.n;
        let l = |i: usize, j: usize| self.ldlt[i + j * n];
        let mut x = b.to_vec();
        for j in 0..n {
            for i in j + 1..n {
                x[i] = x[i] - l(i, j) * x[j];
            }
        }
        for i in 0..n {
            x[i] = x[i] * self.invdiag[i];
        }
        for j in (0..n).rev() {
            for i in j + 1..n {
                x[j] = x[j] - l(i, j).conj() * x[i];
            }
        }
        x
    }
}
