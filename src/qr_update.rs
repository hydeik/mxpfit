//! Prototype: L = Q G, Q orthonormal when built; rows are deleted by zeroing.
//! K = Q^H Q of the remaining rows, K = S^H S, so R = S G has the right
//! singular vectors of L.
//!
//! Prototype for issue #170: how `K` is kept (`STORE`), when the passes of the
//! reorthogonalization end (`STOP`), what triggers a repair (`TRIGGER`, `TAU`)
//! and what the repair does (`REPAIR`). `DIAG` measures the true errors.
use crate::prony::real_of;
use crate::scalar::{Field as _, Real, Scalar};
use faer::linalg::matmul::matmul;
use faer::{Accum, MatMut, MatRef, Par};
use num_traits::{Float, One, Zero};
use std::cell::RefCell;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

/// 0 full SVD, 1 fresh shared QR, 2 updated QR + SVD of R, 3 updated QR + inverse iteration.
pub static MODE: AtomicU32 = AtomicU32::new(0);
/// 1: evaluate the approximant with cached Cauchy columns.
pub static CACHE: AtomicU32 = AtomicU32::new(0);
/// Rebuild threshold as -log10 of the smallest pivot of K.
pub static THRESHOLD: AtomicU32 = AtomicU32::new(2);
/// Single precision only. 1: select in double precision; 2: the roots as well.
pub static WIDE: AtomicU32 = AtomicU32::new(0);
/// The entries of K for a new column: 0 zeros, 1 the computed Q^H v, 2 as 1
/// with all of K formed again in every step.
pub static STORE: AtomicU32 = AtomicU32::new(0);
/// The end of the passes: 0 rho > 0.5, 1 rho^2 >= 1 / (1 + lambda_min(K)).
pub static STOP: AtomicU32 = AtomicU32::new(0);
/// 0 the smallest pivot of K below TAU, 1 a lower bound of lambda_min(K) below TAU.
pub static TRIGGER: AtomicU32 = AtomicU32::new(0);
/// 0 Gram-Schmidt on all columns of L, 1 Cholesky QR of Q.
pub static REPAIR: AtomicU32 = AtomicU32::new(0);
/// The threshold as the bits of an f64; 0 stands for THRESHOLD.
pub static TAU: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// 1: measure the true errors in every step, 2: print them as well.
pub static BLOCK: AtomicU32 = AtomicU32::new(0);
pub static DIAG: AtomicU32 = AtomicU32::new(0);
pub fn tau() -> f64 {
    match TAU.load(Relaxed) {
        0 => 10f64.powi(-(THRESHOLD.load(Relaxed) as i32)),
        bits => f64::from_bits(bits),
    }
}
/// Sets the switches from PROTO="mode cache wide", once.
pub fn from_env() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if let Ok(text) = std::env::var("PROTO") {
            let v: Vec<u32> = text
                .split_whitespace()
                .map(|x| x.parse().unwrap())
                .collect();
            MODE.store(v[0], Relaxed);
            CACHE.store(v[1], Relaxed);
            WIDE.store(v[2], Relaxed);
            // PROTO="mode cache wide store trigger repair threshold"
            if v.len() == 7 {
                STORE.store(v[3], Relaxed);
                TRIGGER.store(v[4], Relaxed);
                REPAIR.store(v[5], Relaxed);
                THRESHOLD.store(v[6], Relaxed);
            }
        }
    });
}
pub(crate) fn convert<A: Scalar, B: Scalar>(x: A) -> B {
    let f = |x: Real<A>| <Real<B> as num_traits::NumCast>::from(x).unwrap();
    B::from_re_im(f(x.real()), f(x.imag()))
}
pub(crate) fn is_wide<T: Scalar>() -> bool {
    WIDE.load(Relaxed) > 0 && size_of::<Real<T>>() == 4
}
pub static TRACE: AtomicU32 = AtomicU32::new(0);
#[derive(Default, Clone, Debug)]
pub struct Stats {
    /// Seconds: matrix build, factorization/update, small or full SVD, evaluation.
    pub t: [f64; 4],
    pub steps: usize,
    pub rebuilds: usize,
    pub min_pivot: f64,
    pub iterations: usize,
    pub solves: usize,
    pub fallbacks: usize,
    /// max (|Lw| - sigma_min) / (eps sigma_max), and max |Lw|/sigma_min.
    pub excess: f64,
    pub ratio: f64,
    /// max sine of the angle to the singular vector where the gap is clear.
    pub sine: f64,
    /// Issue #169, with TRACE = 2. For every approximant: (||L w|| - the
    /// smallest singular value) / (u ||L||).
    pub excesses: Vec<f64>,
    /// Whether that singular value is above 0.01 ||L||. The reference is off
    /// by a few units in its own last place, which shows in `excesses` there.
    pub large: Vec<bool>,
    /// For every step: the largest error of a singular value / (u ||L||).
    pub values: Vec<f64>,
    /// For every step with the updated QR: ||P^H P - I|| / u for
    /// P = Q S^-1, and the largest entry of Q^H Q - K / u.
    pub losses: Vec<f64>,
    pub gram: Vec<f64>,
    /// Gram-Schmidt passes and columns appended.
    pub passes: usize,
    pub appended: usize,
    pub repairs: usize,
    /// Largest over the steps: |K - Q^H Q|_max, |S^-H (K - Q^H Q) S^-1|_F / u,
    /// |L - Q G|_F / (u |L|_F), error of the singular values / (u sigma_1).
    pub gap: f64,
    pub eta: f64,
    pub backward: f64,
    pub sigma: f64,
    /// Smallest over the steps, minus one: eigenvalue of K, its bound.
    pub lambda: f64,
    pub bound: f64,
    /// Smallest ratio of the probe to the true eta, minus one, for eta > 100 u.
    pub probe: f64,
}
thread_local!(pub static STATS: RefCell<Stats> = RefCell::new(Stats::default()));
pub fn stat(f: impl FnOnce(&mut Stats)) {
    STATS.with(|s| f(&mut s.borrow_mut()))
}
pub fn take() -> Stats {
    STATS.with(|s| std::mem::take(&mut *s.borrow_mut()))
}
pub fn mode() -> u32 {
    MODE.load(Relaxed)
}

pub(crate) fn norm<T: Scalar>(v: &[T]) -> Real<T> {
    let mut acc = [Real::<T>::zero(); 8];
    let mut it = v.chunks_exact(8);
    for c in &mut it {
        for i in 0..8 {
            acc[i] += c[i].abs2();
        }
    }
    let mut s = Real::<T>::zero();
    for a in acc {
        s += a;
    }
    for x in it.remainder() {
        s += x.abs2();
    }
    Float::sqrt(s)
}
fn mul<T: Scalar>(out: &mut [T], a: MatRef<'_, T>, b: &[T], add: bool, alpha: f64) {
    let (n, k) = (out.len(), b.len());
    matmul(
        MatMut::from_column_major_slice_mut(out, n, 1),
        if add { Accum::Add } else { Accum::Replace },
        a,
        MatRef::from_column_major_slice(b, k, 1),
        T::from_real(real_of::<T>(alpha)),
        Par::Seq,
    );
}
fn mul_adj<T: Scalar>(out: &mut [T], a: MatRef<'_, T>, b: &[T]) {
    let (n, k) = (out.len(), b.len());
    matmul(
        MatMut::from_column_major_slice_mut(out, n, 1),
        Accum::Replace,
        a.adjoint(),
        MatRef::from_column_major_slice(b, k, 1),
        T::from_real(Real::<T>::one()),
        Par::Seq,
    );
}

pub(crate) struct UpdatedQr<T: Scalar> {
    pub n: usize,
    cap: usize,
    pub m: usize,
    q: Vec<T>,
    k: Vec<T>,
    s: Vec<T>,
    g: Vec<T>,
    pub min_pivot: f64,
    /// Lower bound of the smallest eigenvalue of K, from the trace of K^-1.
    pub bound: f64,
    pub last_passes: usize,
    pub last_rho: f64,
}
fn f64_of<T: Scalar>(x: Real<T>) -> f64 {
    <f64 as num_traits::NumCast>::from(x).unwrap()
}
/// Cholesky K = S^H S, S upper; the smallest pivot, which is not positive on a
/// failure.
fn cholesky<T: Scalar>(k: &[T], s: &mut [T], c: usize, m: usize) -> f64 {
    let mut lowest = 1.0f64;
    for j in 0..m {
        for i in 0..=j {
            let mut x = k[j * c + i];
            for l in 0..i {
                x -= s[i * c + l].conj() * s[j * c + l];
            }
            if i < j {
                s[j * c + i] = x.div_real(s[i * c + i].real());
            } else {
                let p = f64_of::<T>(x.real());
                if !(p > 0.0) {
                    return p.min(0.0);
                }
                lowest = lowest.min(p);
                s[j * c + j] = T::from_real(Float::sqrt(x.real()));
            }
        }
    }
    lowest
}
/// The inverse of the upper triangular S, m x m.
fn inverse<T: Scalar>(s: &[T], c: usize, m: usize) -> Vec<T> {
    let mut x = vec![T::zero_impl(); m * m];
    for j in 0..m {
        x[j * m + j] = T::from_real(Real::<T>::one());
        back_substitute(s, c, &mut x[j * m..j * m + j + 1]);
    }
    x
}
fn gram<T: Scalar>(q: &[T], n: usize, m: usize) -> Vec<T> {
    let mut k = vec![T::zero_impl(); m * m];
    let q = MatRef::from_column_major_slice(q, n, m);
    matmul(
        MatMut::from_column_major_slice_mut(&mut k, m, m),
        Accum::Replace,
        q.adjoint(),
        q,
        T::from_real(Real::<T>::one()),
        Par::Seq,
    );
    k
}
/// The true errors of the factorization in one step, in units of the type.
#[derive(Clone, Copy, Debug, Default)]
pub struct Truth {
    pub gap: f64,
    pub eta: f64,
    pub backward: f64,
    pub lambda_trace: f64,
    pub probe: f64,
}
impl<T: Scalar> UpdatedQr<T> {
    fn widen(a: &[T]) -> Vec<T::Wide> {
        a.iter().map(|&x| convert(x)).collect()
    }
    /// `l` is the present L, scattered to all rows. Computed in f64.
    pub fn truth(&self, l: &[T], seed: u64) -> Truth {
        let (n, m, c) = (self.n, self.m, self.cap);
        let u = f64_of::<T>(<Real<T> as Float>::epsilon());
        let (q, k) = (Self::widen(&self.q), Self::widen(&self.k));
        let exact = gram(&q, n, m);
        let mut e = vec![<T::Wide as faer::traits::ComplexField>::zero_impl(); m * m];
        let mut gap = 0.0f64;
        // A zero column stands for one that vanished; its entry of K is one.
        let gone = |j: usize| exact[j * m + j].real() == 0.0;
        for j in 0..m {
            for i in 0..m {
                if !gone(i) && !gone(j) {
                    e[j * m + i] = k[j * c + i] - exact[j * m + i];
                    gap = gap.max(e[j * m + i].abs());
                }
            }
        }
        let mut s = vec![<T::Wide as faer::traits::ComplexField>::zero_impl(); c * c];
        let ok = cholesky(&k, &mut s, c, m) > 0.0;
        let x = if ok { inverse(&s, c, m) } else { vec![] };
        let product = |a: MatRef<'_, T::Wide>, b: MatRef<'_, T::Wide>| {
            let (r, k) = (a.nrows(), b.ncols());
            let mut out = vec![<T::Wide as faer::traits::ComplexField>::zero_impl(); r * k];
            matmul(
                MatMut::from_column_major_slice_mut(&mut out, r, k),
                Accum::Replace,
                a,
                b,
                <T::Wide as crate::scalar::Field>::from_real(1.0),
                Par::Seq,
            );
            out
        };
        let (mut eta, mut lambda) = (f64::INFINITY, 0.0);
        if ok {
            let x = MatRef::from_column_major_slice(&x, m, m);
            let e = MatRef::from_column_major_slice(&e, m, m);
            let ex = product(e, x);
            let xh: Vec<T::Wide> = (0..m * m).map(|i| x[(i / m, i % m)].conj()).collect();
            let b = product(
                MatRef::from_column_major_slice(&xh, m, m),
                MatRef::from_column_major_slice(&ex, m, m),
            );
            eta = norm(&b) / u;
            let t: f64 = (0..m)
                .flat_map(|j| (0..=j).map(move |i| (i, j)))
                .map(|ij| x[ij].abs2())
                .sum();
            lambda = 1.0 / (t - (m as f64 - 1.0)).max(1.0);
        }
        let mut g = vec![<T::Wide as faer::traits::ComplexField>::zero_impl(); m * m];
        for j in 0..m {
            for i in 0..=j {
                g[j * m + i] = convert(self.g[j * c + i]);
            }
        }
        let mut d = product(
            MatRef::from_column_major_slice(&q, n, m),
            MatRef::from_column_major_slice(&g, m, m),
        );
        let l = Self::widen(l);
        for (d, l) in d.iter_mut().zip(&l) {
            *d -= *l;
        }
        Truth {
            gap,
            eta,
            backward: norm(&d) / (u * norm(&l)),
            lambda_trace: lambda,
            probe: if ok {
                self.probe(seed) / u
            } else {
                f64::INFINITY
            },
        }
    }
    /// |S^-H (Q^H Q - K) S^-1 y| for a random y with entries of variance one,
    /// computed in the working precision: 4 N m flops.
    pub fn probe(&self, seed: u64) -> f64 {
        let (n, m, c) = (self.n, self.m, self.cap);
        let mut state = seed;
        let mut sign = || {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z ^= z >> 27;
            let z = z.wrapping_mul(0x94d0_49bb_1331_11eb) >> 11;
            real_of::<T>((z as f64 / (1u64 << 53) as f64 - 0.5) * 12f64.sqrt())
        };
        let mut x: Vec<T> = (0..m).map(|_| T::from_real(sign())).collect();
        back_substitute(&self.s, c, &mut x);
        let q = MatRef::from_column_major_slice(&self.q, n, m);
        let mut z = vec![T::zero_impl(); n];
        mul(&mut z, q, &x, false, 1.0);
        let mut b = vec![T::zero_impl(); m];
        mul_adj(&mut b, q, &z);
        for j in 0..m {
            for i in 0..m {
                b[i] -= self.k[j * c + i] * x[j];
            }
        }
        self.solve_adjoint(&mut b);
        f64_of::<T>(norm(&b))
    }
    fn solve_adjoint(&self, b: &mut [T]) {
        let c = self.cap;
        for i in 0..b.len() {
            let mut x = b[i];
            for l in 0..i {
                x -= self.s[i * c + l].conj() * b[l];
            }
            b[i] = x.div_real(self.s[i * c + i].real());
        }
    }
    fn refresh(&mut self) {
        let (m, c) = (self.m, self.cap);
        let k = gram(&self.q, self.n, m);
        for j in 0..m {
            self.k[j * c..j * c + m].copy_from_slice(&k[j * m..j * m + m]);
        }
        self.factorize();
    }
    fn factorize(&mut self) {
        let (m, c) = (self.m, self.cap);
        self.min_pivot = cholesky(&self.k, &mut self.s, c, m);
        self.bound = 0.0;
        if self.min_pivot > 0.0 {
            let t: f64 = inverse(&self.s, c, m)
                .iter()
                .map(|x| f64_of::<T>(x.abs2()))
                .sum();
            self.bound = 1.0 / (t - (m as f64 - 1.0)).max(1.0);
        }
    }
    fn healthy(&self, tau: f64) -> bool {
        self.min_pivot > 0.0
            && if TRIGGER.load(Relaxed) == 0 {
                self.min_pivot > tau
            } else {
                self.bound > tau
            }
    }
    /// Cholesky QR of Q: Q S^-1 replaces Q and S G replaces G. False when the
    /// result is not healthy.
    pub fn orthonormalize(&mut self, tau: f64) -> bool {
        let (n, m, c) = (self.n, self.m, self.cap);
        for _ in 0..2 {
            // K itself can be in error.
            self.refresh();
            // Beyond this the result is not orthonormal enough to go on.
            let u = f64_of::<T>(<Real<T> as Float>::epsilon());
            if !(self.bound > 100.0 * u) {
                return false;
            }
            if self.bound > 0.9 {
                return true;
            }
            let r = self.r();
            for j in 0..m {
                self.g[j * c..j * c + m].copy_from_slice(&r[j * m..j * m + m]);
            }
            let x = inverse(&self.s, c, m);
            let mut q = vec![T::zero_impl(); n * m];
            matmul(
                MatMut::from_column_major_slice_mut(&mut q, n, m),
                Accum::Replace,
                MatRef::from_column_major_slice(&self.q, n, m),
                MatRef::from_column_major_slice(&x, m, m),
                T::from_real(Real::<T>::one()),
                Par::Seq,
            );
            self.q = q;
        }
        self.refresh();
        self.healthy(tau)
    }
    pub fn new() -> Self {
        Self {
            n: 0,
            cap: 0,
            m: 0,
            q: vec![],
            k: vec![],
            s: vec![],
            g: vec![],
            min_pivot: 1.0,
            bound: 1.0,
            last_passes: 0,
            last_rho: 1.0,
        }
    }
    pub fn start(&mut self, n: usize, cap: usize) {
        let z = T::zero_impl();
        self.n = n;
        self.cap = cap;
        self.m = 0;
        self.min_pivot = 1.0;
        self.bound = 1.0;
        self.q.clear();
        for a in [&mut self.k, &mut self.s, &mut self.g] {
            a.clear();
            a.resize(cap * cap, z);
        }
    }
    /// Deletes rows; returns false when the smallest pivot is too small.
    pub fn delete(&mut self, rows: std::ops::Range<usize>, tau: f64) -> bool {
        let (m, c) = (self.m, self.cap);
        for r in rows {
            let row: Vec<T> = (0..m)
                .map(|j| std::mem::replace(&mut self.q[j * self.n + r], T::zero_impl()))
                .collect();
            for j in 0..m {
                for i in 0..m {
                    self.k[j * c + i] -= row[i].conj() * row[j];
                }
            }
        }
        if STORE.load(Relaxed) == 2 && m > 0 {
            self.refresh();
        } else {
            self.factorize();
        }
        self.healthy(tau)
    }
    pub fn append(&mut self, v: &mut Vec<T>) {
        let (m, c, n) = (self.m, self.cap, self.n);
        let z = T::zero_impl();
        let mut coeff = vec![z; m];
        let mut b = vec![z; m];
        let mut size = norm(v);
        if m > 0 {
            let enough = match STOP.load(Relaxed) {
                0 => 0.5,
                _ => (1.0 / (1.0 + self.bound)).sqrt(),
            };
            for pass in 0..5 {
                self.last_passes = pass + 1;
                let q = MatRef::from_column_major_slice(&self.q, n, m);
                mul_adj(&mut b, q, v);
                for i in 0..m {
                    let mut x = b[i];
                    for l in 0..i {
                        x -= self.s[i * c + l].conj() * b[l];
                    }
                    b[i] = x.div_real(self.s[i * c + i].real());
                }
                back_substitute(&self.s, c, &mut b);
                mul(v, q, &b, true, -1.0);
                for i in 0..m {
                    coeff[i] += b[i];
                }
                let new = norm(v);
                let done = pass > 0 && new > real_of::<T>(enough) * size;
                self.last_rho = f64_of::<T>(new / size);
                size = new;
                if done {
                    break;
                }
            }
        }
        self.g[m * c..m * c + m].copy_from_slice(&coeff);
        self.g[m * c + m] = T::from_real(size);
        if size > Real::<T>::min_positive_value() {
            let r = Real::<T>::one() / size;
            for x in v.iter_mut() {
                *x = x.mul_real(r);
            }
        } else {
            v.fill(z);
        }
        self.q.extend_from_slice(v);
        for i in 0..m {
            self.k[m * c + i] = z;
            self.k[i * c + m] = z;
            self.s[m * c + i] = z;
        }
        self.k[m * c + m] = T::from_real(Real::<T>::one());
        self.s[m * c + m] = T::from_real(Real::<T>::one());
        self.m += 1;
        stat(|s| {
            s.appended += 1;
            s.passes += if m > 0 { self.last_passes } else { 0 };
        });
        if STORE.load(Relaxed) > 0 && m > 0 && size > Real::<T>::min_positive_value() {
            // Measured after the normalization, with the norm of v as well.
            let mut b = vec![z; m];
            mul_adj(
                &mut b,
                MatRef::from_column_major_slice(&self.q[..n * m], n, m),
                v,
            );
            for i in 0..m {
                self.k[m * c + i] = b[i];
                self.k[i * c + m] = b[i].conj();
            }
            let size = norm(v);
            self.k[m * c + m] = T::from_real(size * size);
            self.solve_adjoint(&mut b);
            let mut rest = size * size;
            for i in 0..m {
                self.s[m * c + i] = b[i];
                rest -= b[i].abs2();
            }
            self.s[m * c + m] = T::from_real(Float::sqrt(Float::max(rest, Real::<T>::zero())));
        }
    }
    /// ||P^H P - I|| for P = Q S^-1 and the largest entry of Q^H Q - K, in
    /// double precision.
    pub fn loss(&self) -> (f64, f64) {
        use crate::scalar::Field;
        use faer::traits::ComplexField;
        let (m, c, n) = (self.m, self.cap, self.n);
        let q: Vec<T::Wide> = self.q.iter().map(|&x| convert(x)).collect();
        let q = MatRef::from_column_major_slice(&q, n, m);
        let mut a = q.adjoint() * q;
        let mut worst = 0.0f64;
        for j in 0..m {
            for i in 0..m {
                let k: T::Wide = convert(self.k[j * c + i]);
                worst = worst.max(Field::abs(a[(i, j)] - k));
            }
        }
        let s = faer::Mat::<T::Wide>::from_fn(m, m, |i, j| {
            if i <= j {
                convert(self.s[j * c + i])
            } else {
                T::Wide::zero_impl()
            }
        });
        let lower = s.adjoint().to_owned();
        // S^-H (Q^H Q) S^-1, by two solves from the left.
        for _ in 0..2 {
            faer::linalg::triangular_solve::solve_lower_triangular_in_place(
                lower.as_ref(),
                a.as_mut(),
                Par::Seq,
            );
            a = a.adjoint().to_owned();
        }
        for i in 0..m {
            a[(i, i)] -= T::Wide::from_real(1.0);
        }
        let mut svd = crate::dense_decomposition::SvdWorkspace::<T::Wide>::new();
        let loss = svd
            .compute(
                a.as_ref(),
                crate::dense_decomposition::SingularVectors::Right,
                crate::error::Stage::PronyRoots,
            )
            .map_or(f64::INFINITY, |svd| svd.values[0]);
        (loss, worst)
    }
    /// R = S G, column-major m x m.
    pub fn r(&self) -> Vec<T> {
        let (m, c) = (self.m, self.cap);
        let mut r = vec![T::zero_impl(); m * m];
        for j in 0..m {
            for l in 0..=j {
                let g = self.g[j * c + l];
                for i in 0..=l {
                    r[j * m + i] += self.s[l * c + i] * g;
                }
            }
        }
        r
    }
}
fn back_substitute<T: Scalar>(s: &[T], ld: usize, b: &mut [T]) {
    for i in (0..b.len()).rev() {
        let x = <T as crate::scalar::Field>::div(b[i], s[i * ld + i]);
        b[i] = x;
        for l in 0..i {
            b[l] -= s[i * ld + l] * x;
        }
    }
}
/// R of a Householder QR of the column-major `a`, m x m.
pub(crate) fn fresh_r<T: Scalar>(a: &mut [T], n: usize, m: usize) -> Vec<T> {
    for j in 0..m.min(n) {
        let (head, tail) = a.split_at_mut((j + 1) * n);
        let x = &mut head[j * n + j..];
        let size = norm(x);
        if !(size > Real::<T>::zero()) {
            continue;
        }
        let modulus = x[0].abs();
        let phase = if modulus > Real::<T>::zero() {
            x[0].div_real(modulus)
        } else {
            T::from_real(Real::<T>::one())
        };
        let beta = phase.mul_real(size);
        x[0] += beta;
        let factor = Real::<T>::one() / (size * (size + modulus));
        let cols = m - j - 1;
        if cols > 0 {
            let len = n - j;
            let mut w = vec![T::zero_impl(); cols];
            // w = v^H A as a column: (A^H v)
            let block = MatRef::from_column_major_slice(&*tail, n, cols).subrows(j, len);
            mul_adj(&mut w, block, x);
            for y in &mut w {
                *y = y.conj().mul_real(factor);
            }
            let block = MatMut::from_column_major_slice_mut(tail, n, cols).subrows_mut(j, len);
            matmul(
                block,
                Accum::Add,
                MatRef::from_column_major_slice(&*x, len, 1),
                MatRef::from_column_major_slice(&w, cols, 1).transpose(),
                T::from_real(-Real::<T>::one()),
                Par::Seq,
            );
        }
        x[0] = -beta;
    }
    let mut r = vec![T::zero_impl(); m * m];
    for j in 0..m {
        for i in 0..=j.min(n - 1) {
            r[j * m + i] = a[j * n + i];
        }
    }
    r
}
/// The smallest right singular vector of the upper triangular `r` by inverse iteration.
pub(crate) fn inverse_iteration<T: Scalar>(r: &mut [T], m: usize) -> Option<Vec<T>> {
    let floor = norm(r) * <Real<T> as Float>::epsilon() * real_of::<T>(0.1);
    for i in 0..m {
        if r[i * m + i].abs() <= floor {
            r[i * m + i] = T::from_real(Float::max(floor, Real::<T>::min_positive_value()));
        }
    }
    let mut x: Vec<T> = (0..m)
        .map(|i| T::from_real(real_of::<T>(1.0 + 0.3 * ((i * 7 % 5) as f64))))
        .collect();
    let mut last = Real::<T>::infinity();
    let mut count = 0;
    let mut converged = false;
    for _ in 0..8 {
        count += 1;
        let s = Real::<T>::one() / norm(&x);
        for y in &mut x {
            *y = y.mul_real(s);
        }
        for i in 0..m {
            let mut y = x[i];
            for l in 0..i {
                y -= r[i * m + l].conj() * x[l];
            }
            x[i] = <T as crate::scalar::Field>::div(y, r[i * m + i].conj());
        }
        // |R x_new| / |x_new| with R x_new = this intermediate vector.
        let s = norm(&x);
        let inv = Real::<T>::one() / s;
        for y in &mut x {
            *y = y.mul_real(inv);
        }
        back_substitute(r, m, &mut x);
        let residual = Real::<T>::one() / norm(&x);
        let tol = real_of::<T>(1.0)
            - Float::max(
                real_of::<T>(1e-8),
                real_of::<T>(8.0) * <Real<T> as Float>::epsilon(),
            );
        // At rounding level any vector with a residual that small will do.
        if count > 1 && (residual >= last * tol || residual <= floor) {
            converged = true;
            break;
        }
        last = residual;
    }
    stat(|s| {
        s.iterations += count;
        s.solves += 1;
        if !converged {
            s.fallbacks += 1;
        }
    });
    if !converged {
        return None;
    }
    let s = Real::<T>::one() / norm(&x);
    for y in &mut x {
        *y = y.mul_real(s);
    }
    Some(x)
}

/// R of the blocked Householder QR of faer, m x m, for n >= m.
pub(crate) fn blocked_r<T: Scalar>(
    a: &mut [T],
    n: usize,
    m: usize,
    scratch: &mut crate::scratch::Scratch,
) -> Vec<T> {
    use faer::linalg::qr::no_pivoting::factor as h;
    let block = match BLOCK.load(Relaxed) {
        0 => h::recommended_block_size::<T>(n, m),
        b => (b as usize).min(m),
    };
    let mut coeff = vec![T::zero_impl(); block * m];
    h::qr_in_place(
        MatMut::from_column_major_slice_mut(a, n, m),
        MatMut::from_column_major_slice_mut(&mut coeff, block, m),
        Par::Seq,
        scratch.stack(h::qr_in_place_scratch::<T>(
            n,
            m,
            block,
            Par::Seq,
            Default::default(),
        )),
        Default::default(),
    );
    crate::vector_state::zero_upper();
    let mut r = vec![T::zero_impl(); m * m];
    for j in 0..m {
        r[j * m..=j * m + j].copy_from_slice(&a[j * n..=j * n + j]);
    }
    r
}
