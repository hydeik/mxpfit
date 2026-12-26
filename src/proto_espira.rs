//! PROTOTYPE (#115), throwaway: ESPIRA-I and ESPIRA-II with switches for the
//! choices that the map #113 leaves open. Not production code: everything is
//! allocated afresh, every step computes a new SVD, errors are strings.

use faer::Mat;
use faer::diag::DiagMut;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::evd::ComputeEigenvectors;
use faer::linalg::gevd;
use faer::linalg::svd::{self, ComputeSvdVectors, SvdParams};
use faer::traits::ComplexField;
use faer::{Par, Spec};
use num_complex::Complex;
use num_traits::{Float, NumCast, One, ToPrimitive, Zero};

use crate::exponential_sum::ExponentialSum;
use crate::hankel::FftPair;
use crate::prony::{self, ComplexOf, Grid, power_of_two_of_the_largest, real_of, to_complex};
use crate::scalar::{Field, Real, Scalar};
use crate::weights_solve::WeightsWorkspace;

type C64 = Complex<f64>;

thread_local! {
    /// Support points to take in this order instead of the greedy choice.
    pub static FORCED: std::cell::RefCell<Option<Vec<usize>>> = const { std::cell::RefCell::new(None) };
    /// `u` of the rank cut `2 m u` of ESPIRA-II (#117); the cut is at `tol` if zero.
    pub static RANK_U: std::cell::Cell<f64> = const { std::cell::Cell::new(0.0) };
}

/// Weights in f64 for given roots; terms (exponent, weight).
pub fn weights64(roots: &[C64], samples: &[C64]) -> Result<Vec<(C64, C64)>, String> {
    let mut solve = WeightsWorkspace::<C64>::new();
    solve
        .dense_solve(roots, samples)
        .map_err(|e| e.to_string())?;
    Ok(roots
        .iter()
        .zip(solve.weights())
        .map(|(z, w)| (-z.ln(), *w))
        .collect())
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Variant {
    /// Poles of the barycentric rational function.
    I,
    /// Loewner matrix pencil.
    II,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Stop {
    /// Exactly this many terms (as far as the selection allows).
    Fixed(usize),
    /// `max |r - g| <= tol max |g|`, at most `max_terms`.
    Residual { tol: f64, max_terms: usize },
    /// `sigma_min < tol sigma_max` of the Loewner matrix.
    Singular { tol: f64, max_terms: usize },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Weights {
    Vandermonde,
    Cauchy,
}

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub variant: Variant,
    pub stop: Stop,
    pub weights: Weights,
    /// Select conjugate pairs and compute in real arithmetic (real samples).
    pub symmetric: bool,
    /// Support points of ESPIRA-II beyond `terms + 1` (`Fixed` only).
    pub extra: usize,
}

#[derive(Clone, Debug)]
pub struct Step {
    pub support: usize,
    /// `max |r - g| / max |g|`
    pub residual: f64,
    /// `sigma_min / sigma_max`
    pub sigma: f64,
}

#[derive(Debug)]
pub struct Fit<R> {
    pub sum: ExponentialSum<Complex<R>>,
    pub roots: Vec<C64>,
    /// Roots dropped for their growth or because they were not finite.
    pub dropped: usize,
    pub support: usize,
    pub steps: Vec<Step>,
    pub set: Vec<usize>,
}

/// The generalized eigenvalue problem of faer, which has no common entry point
/// for real and complex matrices.
pub trait Elem: Scalar {
    fn pencil(a: &Mat<Self>, b: &Mat<Self>) -> Result<Vec<C64>, String>;
}
/// `eig(B^-1 A)`, and the complex QZ iteration of faer when that is not finite
/// (or always, with `PROTO_POLES=qz` in the environment). faer 0.24.4 cannot
/// serve otherwise: `gevd_real` returns wrong values for complex pairs, and
/// `generalized_eigen` panics as `gevd_scratch` does not count the storage of
/// the eigenvectors.
macro_rules! elem {
    ($($t:ty, $r:ty;)*) => {$(
        impl Elem for $t {
            fn pencil(a: &Mat<Self>, b: &Mat<Self>) -> Result<Vec<C64>, String> {
                let n = a.nrows();
                if std::env::var("PROTO_POLES").as_deref() != Ok("qz") {
                    use faer::linalg::solvers::Solve;
                    if let Ok(z) = eigenvalues(&b.partial_piv_lu().solve(a)) {
                        return Ok(z);
                    }
                }
                type Z = Complex<$r>;
                let to = |m: &Mat<Self>| {
                    Mat::<Z>::from_fn(n, n, |i, j| Z::new(m[(i, j)].real(), m[(i, j)].imag()))
                };
                let (mut a, mut b) = (to(a), to(b));
                let (mut p, mut q) = (vec![Z::default(); n], vec![Z::default(); n]);
                let no = ComputeEigenvectors::No;
                let req = gevd::gevd_scratch::<Z>(n, no, no, Par::Seq, Default::default());
                gevd::gevd_cplx::<Z>(
                    a.as_mut(),
                    b.as_mut(),
                    DiagMut::from_slice_mut(&mut p),
                    DiagMut::from_slice_mut(&mut q),
                    None,
                    None,
                    Par::Seq,
                    MemStack::new(&mut MemBuffer::new(req)),
                    Default::default(),
                )
                .map_err(|e| format!("gevd {e:?}"))?;
                let to = |z: Z| C64::new(z.re as f64, z.im as f64);
                Ok((0..n).map(|i| to(p[i]) / to(q[i])).collect())
            }
        }
    )*};
}
elem! {
    f32, f32;
    f64, f64;
    Complex<f32>, f32;
    Complex<f64>, f64;
}

fn wide<R: ToPrimitive>(x: R) -> f64 {
    x.to_f64().unwrap()
}

/// Singular values and right singular vectors (columns), decreasing.
fn svd_right<E: Scalar>(a: &Mat<E>) -> Result<(Vec<f64>, Mat<E>), String> {
    let (m, n) = (a.nrows(), a.ncols());
    let k = m.min(n);
    // As in `esprit.rs`: no QR in front of the decomposition (issue #91).
    let mut params = Spec::<SvdParams, E>::default();
    params.config.qr_ratio_threshold = f64::INFINITY;
    let mut s = vec![E::zero_impl(); k];
    let mut v = Mat::<E>::zeros(n, k);
    let (no, thin) = (ComputeSvdVectors::No, ComputeSvdVectors::Thin);
    let mut mem = MemBuffer::new(svd::svd_scratch::<E>(m, n, no, thin, Par::Seq, params));
    svd::svd(
        a.as_ref(),
        DiagMut::from_slice_mut(&mut s),
        None,
        Some(v.as_mut()),
        Par::Seq,
        MemStack::new(&mut mem),
        params,
    )
    .map_err(|_| "svd".to_string())?;
    Ok((s.iter().map(|x| wide(x.real())).collect(), v))
}

/// The eigenvalues of a square matrix.
fn eigenvalues<E: Scalar>(a: &Mat<E>) -> Result<Vec<C64>, String> {
    let n = a.nrows();
    if (0..n).any(|j| (0..n).any(|i| !Field::is_finite(a[(i, j)]))) {
        return Err("spectral matrix not finite".into());
    }
    let zero = <Real<E> as Zero>::zero();
    let mut values = vec![Complex::new(zero, zero); n];
    let mut mem = MemBuffer::new(E::eigenvalues_scratch(n));
    E::eigenvalues(a.as_ref(), &mut values, MemStack::new(&mut mem)).map_err(|_| "evd")?;
    Ok(values
        .iter()
        .map(|z| C64::new(wide(z.re), wide(z.im)))
        .collect())
}

/// The support set and the others: single indices, or for the symmetric form
/// representatives of `{k, N - k}`.
struct Nodes<C: Scalar> {
    n: usize,
    x: Vec<C>,
    g: Vec<C>,
    f_hat: Vec<C>,
}

impl<C: Scalar> Nodes<C> {
    /// `1 / (x_l - x_k)`, without cancellation.
    fn inverse_difference(&self, l: usize, k: usize) -> C {
        let half = std::f64::consts::PI / self.n as f64;
        let d = 2.0 * (half * (l as f64 - k as f64)).sin();
        let (s, c) = (half * (l + k) as f64).sin_cos();
        // x_l - x_k = i d e^{i half (l + k)}
        <C as Field>::from_re_im(real_of::<C>(-s / d), real_of::<C>(-c / d))
    }
    fn conj_index(&self, k: usize) -> usize {
        (self.n - k) % self.n
    }
    fn entry(&self, v: &[C], l: usize, k: usize) -> C {
        (v[l] - v[k]) * self.inverse_difference(l, k)
    }
    fn loewner(&self, v: &[C], gamma: &[usize], s: &[usize]) -> Mat<C> {
        Mat::from_fn(gamma.len(), s.len(), |i, j| self.entry(v, gamma[i], s[j]))
    }
    /// `T^H L T` for the unitary `T` of the pairs: real, of the same size.
    fn loewner_real(&self, v: &[C], gamma: &[usize], s: &[usize]) -> Mat<Real<C>> {
        let size = |set: &[usize]| {
            set.iter()
                .map(|&k| 1 + (self.conj_index(k) != k) as usize)
                .sum::<usize>()
        };
        let mut out = Mat::<Real<C>>::zeros(size(gamma), size(s));
        let root2 = real_of::<C>(std::f64::consts::SQRT_2);
        let mut col = 0;
        for &k in s {
            let kc = self.conj_index(k);
            let mut row = 0;
            for &l in gamma {
                let lc = self.conj_index(l);
                let a = self.entry(v, l, k);
                match (lc != l, kc != k) {
                    (true, true) => {
                        let b = self.entry(v, l, kc);
                        out[(row, col)] = a.real() + b.real();
                        out[(row, col + 1)] = b.imag() - a.imag();
                        out[(row + 1, col)] = a.imag() + b.imag();
                        out[(row + 1, col + 1)] = a.real() - b.real();
                    }
                    (true, false) => {
                        out[(row, col)] = root2 * a.real();
                        out[(row + 1, col)] = root2 * a.imag();
                    }
                    (false, true) => {
                        out[(row, col)] = root2 * a.real();
                        out[(row, col + 1)] = -root2 * a.imag();
                    }
                    (false, false) => out[(row, col)] = a.real(),
                }
                row += 1 + (lc != l) as usize;
            }
            col += 1 + (kc != k) as usize;
        }
        out
    }
}

/// Roots of `sum_k w_k / (z - x_k)`: the finite eigenvalues of
/// `[0 w^T; e D] - z diag(0, I)`, deflated to order `n - 1` by orthonormal
/// bases of the complements of `conj(w)` and `e`.
fn poles<E: Elem>(d: &Mat<E>, e: &[E], w: &[E]) -> Result<Vec<C64>, String> {
    let n = e.len();
    if n < 2 {
        return Ok(vec![]);
    }
    // Orthonormal basis of the complement of `u`, from a Householder matrix.
    let complement = |u: Vec<E>| -> Mat<E> {
        let mut norm = <Real<E> as Zero>::zero();
        for &x in &u {
            norm += x.abs2();
        }
        let norm = Float::sqrt(norm);
        let mut h = u;
        let phase = if h[0].abs() > <Real<E> as Zero>::zero() {
            h[0].div_real(h[0].abs())
        } else {
            E::one_impl()
        };
        h[0] += phase.mul_real(norm);
        let mut h2 = <Real<E> as Zero>::zero();
        for &x in &h {
            h2 += x.abs2();
        }
        Mat::from_fn(n, n - 1, |i, j| {
            let j = j + 1;
            let delta = if i == j {
                E::one_impl()
            } else {
                E::zero_impl()
            };
            delta - (h[i] * h[j].conj()).mul_real(real_of::<E>(2.0) / h2)
        })
    };
    let p = complement(w.iter().map(|x| x.conj()).collect());
    let r = complement(e.to_vec());
    let a = r.adjoint() * d * &p;
    let b = r.adjoint() * &p;
    E::pencil(&a.to_owned(), &b.to_owned())
}

/// Eigenvalues of `W1 W0^+` for the leading `rank` rows of `W = V^H`.
fn pencil_roots<E: Scalar>(v: &Mat<E>, m: usize, rank: usize) -> Result<Vec<C64>, String> {
    // (W1 W0^+)^H = (W0^H)^+ W1^H, with the pseudoinverse from the full SVD of
    // W0^H = V(1:m, 1:rank): forming W0 W0^H would square its condition.
    let w0h = Mat::<E>::from_fn(m, rank, |i, j| v[(i, j)]);
    let w1h = Mat::<E>::from_fn(m, rank, |i, j| v[(m + i, j)]);
    let mut s = vec![E::zero_impl(); rank];
    let (mut u, mut q) = (Mat::<E>::zeros(m, rank), Mat::<E>::zeros(rank, rank));
    let thin = ComputeSvdVectors::Thin;
    let mut mem = MemBuffer::new(svd::svd_scratch::<E>(
        m,
        rank,
        thin,
        thin,
        Par::Seq,
        Default::default(),
    ));
    svd::svd(
        w0h.as_ref(),
        DiagMut::from_slice_mut(&mut s),
        Some(u.as_mut()),
        Some(q.as_mut()),
        Par::Seq,
        MemStack::new(&mut mem),
        Default::default(),
    )
    .map_err(|_| "svd".to_string())?;
    let s: Vec<f64> = s.iter().map(|x| wide(x.real())).collect();
    let cut = s[0] * m as f64 * wide(<Real<E> as Float>::epsilon());
    let mut t = u.adjoint() * &w1h;
    for i in 0..rank {
        let f = if s[i] > cut { 1.0 / s[i] } else { 0.0 };
        for j in 0..rank {
            t[(i, j)] = t[(i, j)].mul_real(real_of::<E>(f));
        }
    }
    let x = &q * &t;
    Ok(eigenvalues(&x.to_owned())?
        .iter()
        .map(|z| z.conj())
        .collect())
}

/// Weights from the Cauchy system on all nodes, columns scaled to norm one.
fn cauchy_weights<C: Scalar>(nodes: &Nodes<C>, roots: &[C]) -> Result<Vec<C>, String> {
    let (n, m) = (nodes.n, roots.len());
    let mut a = Mat::<C>::from_fn(n, m, |k, j| {
        Field::div(C::one_impl(), nodes.x[k] - roots[j])
    });
    let mut scales = vec![];
    for j in 0..m {
        let mut s = <Real<C> as Zero>::zero();
        for k in 0..n {
            s = Float::max(s, a[(k, j)].abs());
        }
        let mut t = <Real<C> as Zero>::zero();
        for k in 0..n {
            t += a[(k, j)].div_real(s).abs2();
        }
        let s = s * Float::sqrt(t);
        if !Float::is_finite(s) {
            return Err("Cauchy column not finite".into());
        }
        for k in 0..n {
            a[(k, j)] = a[(k, j)].div_real(s);
        }
        scales.push(s);
    }
    let (s, v) = svd_right(&a)?;
    let cut = s[0] * m as f64 * wide(<Real<C> as Float>::epsilon());
    // a = V S^-1 U^H g with U = A V S^-1
    let u = &a * &v;
    let mut y = vec![C::zero_impl(); m];
    for i in (0..m).filter(|&i| s[i] >= cut) {
        let mut t = C::zero_impl();
        for k in 0..n {
            t += u[(k, i)].conj() * nodes.g[k];
        }
        let t = t.mul_real(real_of::<C>(1.0 / (s[i] * s[i])));
        for j in 0..m {
            y[j] += v[(j, i)] * t;
        }
    }
    let count = real_of::<C>(n as f64);
    let mut out = vec![];
    for j in 0..m {
        // 1 - z^N by the logarithm.
        let z = roots[j];
        let l = <C as Field>::from_re_im(count * Float::ln(z.abs()), count * z.arg());
        let w = Field::div(y[j].div_real(scales[j]), C::one_impl() - Field::exp(l));
        if !Field::is_finite(w) {
            return Err("Cauchy weight not finite".into());
        }
        out.push(w);
    }
    Ok(out)
}

pub fn fit<T: Scalar>(samples: &[T], options: Options) -> Result<Fit<Real<T>>, String>
where
    Real<T>: Elem,
    ComplexOf<T>: Elem + Scalar<Real = Real<T>>,
{
    let n = samples.len();
    let symmetric = options.symmetric && T::IS_REAL;
    let power = power_of_two_of_the_largest(samples).ok_or("not finite")?;
    let scaled: Vec<ComplexOf<T>> = samples
        .iter()
        .map(|x| to_complex(x.scalbn(-power)))
        .collect();

    // The DFT, in complex arithmetic for all scalars.
    let fft = <<ComplexOf<T> as Field>::Fft as FftPair<ComplexOf<T>>>::new(n);
    let zero = <Real<T> as Zero>::zero();
    let mut signal = scaled.clone();
    let mut spectrum = vec![Complex::new(zero, zero); n];
    let mut scratch = vec![Complex::new(zero, zero); fft.scratch_len()];
    fft.forward(&mut signal, &mut spectrum, &mut scratch);
    let mut f_hat: Vec<ComplexOf<T>> = spectrum
        .iter()
        .map(|z| <ComplexOf<T> as Field>::from_re_im(z.re, z.im))
        .collect();
    if symmetric {
        for k in 0..=n / 2 {
            let c = (n - k) % n;
            f_hat[c] = f_hat[k].conj();
            if c == k {
                f_hat[k] = <ComplexOf<T> as Field>::from_real(f_hat[k].real());
            }
        }
    }
    let x: Vec<ComplexOf<T>> = (0..n)
        .map(|k| {
            let k = if 2 * k > n {
                k as f64 - n as f64
            } else {
                k as f64
            };
            let (s, c) = (2.0 * std::f64::consts::PI * k / n as f64).sin_cos();
            <ComplexOf<T> as Field>::from_re_im(real_of::<T>(c), real_of::<T>(s))
        })
        .collect();
    let g: Vec<_> = f_hat.iter().zip(&x).map(|(&f, &x)| f * x.conj()).collect();
    let largest = g.iter().map(|v| wide(v.abs())).fold(0.0, f64::max);
    let nodes = Nodes { n, x, g, f_hat };
    if largest == 0.0 {
        return Ok(Fit {
            sum: prony::empty_sum::<T>(),
            roots: vec![],
            dropped: 0,
            support: 0,
            steps: vec![],
            set: vec![],
        });
    }

    // The greedy selection.
    let second = options.variant == Variant::II;
    let max_terms = match options.stop {
        Stop::Fixed(m) => m,
        Stop::Residual { max_terms, .. } | Stop::Singular { max_terms, .. } => max_terms,
    };
    let target = (max_terms + 1 + if second { options.extra } else { 0 }).min(n / 2);
    let mut chosen = vec![false; n];
    let mut set: Vec<usize> = vec![];
    let mut count = 0;
    let mut error: Vec<f64> = nodes.g.iter().map(|v| wide(v.abs())).collect();
    let mut steps = vec![];
    let mut w_complex: Vec<ComplexOf<T>> = vec![];
    let mut w_real: Vec<Real<T>> = vec![];
    while count < target {
        let best = |allowed: &dyn Fn(usize) -> bool| {
            (0..n)
                .filter(|&k| !chosen[k] && allowed(k))
                .max_by(|&a, &b| error[a].total_cmp(&error[b]))
        };
        let mut pick = best(&|_| true);
        if symmetric && count + 1 == target {
            // One place left: no room for a pair.
            pick = best(&|k| nodes.conj_index(k) == k);
        }
        let forced = FORCED.with_borrow(|f| f.as_ref().map(|f| f.get(set.len()).copied()));
        if let Some(f) = forced {
            pick = f;
        }
        let Some(k) = pick else { break };
        if symmetric {
            let c = nodes.conj_index(k);
            chosen[k] = true;
            chosen[c] = true;
            set.push(k.min(c));
            count += 1 + (c != k) as usize;
        } else {
            chosen[k] = true;
            set.push(k);
            count += 1;
        }
        // The null vector, in the complex or in the real form.
        let sigma;
        let mut full: Vec<(usize, ComplexOf<T>)> = vec![];
        if symmetric {
            let gamma: Vec<usize> = (0..=n / 2).filter(|&l| !chosen[l]).collect();
            let (s, v) = svd_right(&nodes.loewner_real(&nodes.g, &gamma, &set))?;
            sigma = s[count - 1] / s[0];
            w_real = (0..count).map(|i| v[(i, count - 1)]).collect();
            let half = real_of::<T>(std::f64::consts::FRAC_1_SQRT_2);
            let mut at = 0;
            for &k in &set {
                let c = nodes.conj_index(k);
                if c == k {
                    full.push((k, <ComplexOf<T> as Field>::from_real(w_real[at])));
                    at += 1;
                } else {
                    let (a, b) = (half * w_real[at], half * w_real[at + 1]);
                    let w = <ComplexOf<T> as Field>::from_re_im(a, b);
                    full.push((k, w));
                    full.push((c, w.conj()));
                    at += 2;
                }
            }
        } else {
            let gamma: Vec<usize> = (0..n).filter(|&l| !chosen[l]).collect();
            let (s, v) = svd_right(&nodes.loewner(&nodes.g, &gamma, &set))?;
            sigma = s[count - 1] / s[0];
            w_complex = (0..count).map(|i| v[(i, count - 1)]).collect();
            full.extend(set.iter().copied().zip(w_complex.iter().copied()));
        }
        let mut worst = 0.0;
        for l in 0..n {
            if chosen[l] {
                error[l] = 0.0;
                continue;
            }
            let mut p = ComplexOf::<T>::zero_impl();
            let mut q = p;
            for &(k, w) in &full {
                let t = w * nodes.inverse_difference(l, k);
                p += t * nodes.g[k];
                q += t;
            }
            let e = wide((Field::div(p, q) - nodes.g[l]).abs());
            // A zero of the denominator on a node: take it next.
            error[l] = if e.is_nan() { f64::MAX } else { e };
            worst = f64::max(worst, error[l]);
        }
        let sigma = if sigma.is_nan() { 0.0 } else { sigma };
        steps.push(Step {
            support: count,
            residual: worst / largest,
            sigma,
        });
        match options.stop {
            Stop::Fixed(_) => {}
            Stop::Residual { .. } if forced.is_some() => {}
            Stop::Residual { tol, .. } if worst <= tol * largest => break,
            Stop::Singular { tol, .. } if sigma < tol => break,
            _ => {}
        }
    }

    // The Prony roots.
    let raw = if second {
        let (s, v_roots): (Vec<f64>, Box<dyn Fn(usize) -> Result<Vec<C64>, String>>) = if symmetric
        {
            let gamma: Vec<usize> = (0..=n / 2).filter(|&l| !chosen[l]).collect();
            let l0 = nodes.loewner_real(&nodes.g, &gamma, &set);
            let l1 = nodes.loewner_real(&nodes.f_hat, &gamma, &set);
            let joint = Mat::<Real<T>>::from_fn(l0.nrows(), 2 * count, |i, j| {
                if j < count {
                    l0[(i, j)]
                } else {
                    l1[(i, j - count)]
                }
            });
            let (s, v) = svd_right(&joint)?;
            (s, Box::new(move |rank| pencil_roots(&v, count, rank)))
        } else {
            let gamma: Vec<usize> = (0..n).filter(|&l| !chosen[l]).collect();
            let l0 = nodes.loewner(&nodes.g, &gamma, &set);
            let l1 = nodes.loewner(&nodes.f_hat, &gamma, &set);
            let joint = Mat::<ComplexOf<T>>::from_fn(l0.nrows(), 2 * count, |i, j| {
                if j < count {
                    l0[(i, j)]
                } else {
                    l1[(i, j - count)]
                }
            });
            let (s, v) = svd_right(&joint)?;
            (s, Box::new(move |rank| pencil_roots(&v, count, rank)))
        };
        let rank = match options.stop {
            Stop::Fixed(m) => m,
            Stop::Residual { tol, max_terms } | Stop::Singular { tol, max_terms } => {
                // The rule of #117 when `RANK_U` is set.
                let (cut, most) = match RANK_U.get() {
                    0.0 => (tol, max_terms),
                    u => (2.0 * count as f64 * u, max_terms.min(count - 1)),
                };
                s.iter().take_while(|&&x| x >= cut * s[0]).count().min(most)
            }
        };
        v_roots(rank.min(count).min(s.len()))?
    } else if symmetric {
        // The real form of diag(x), e and w^T under T.
        let mut d = Mat::<Real<T>>::zeros(count, count);
        let mut e = vec![zero; count];
        let mut wt = vec![zero; count];
        let mut at = 0;
        for &k in &set {
            let x = nodes.x[k];
            d[(at, at)] = x.real();
            wt[at] = w_real[at];
            if nodes.conj_index(k) == k {
                e[at] = <Real<T> as One>::one();
                at += 1;
            } else {
                d[(at + 1, at + 1)] = x.real();
                d[(at, at + 1)] = -x.imag();
                d[(at + 1, at)] = x.imag();
                e[at] = real_of::<T>(std::f64::consts::SQRT_2);
                wt[at + 1] = -w_real[at + 1];
                at += 2;
            }
        }
        poles(&d, &e, &wt)?
    } else {
        let d = Mat::<ComplexOf<T>>::from_fn(count, count, |i, j| {
            if i == j {
                nodes.x[set[i]]
            } else {
                ComplexOf::<T>::zero_impl()
            }
        });
        poles(&d, &vec![ComplexOf::<T>::one_impl(); count], &w_complex)?
    };

    // ADR 0009, and the replacement of zero roots.
    let bound = -wide(<Real<T> as Float>::min_positive_value()).ln();
    let kept: Vec<C64> = raw
        .iter()
        .copied()
        .filter(|z| z.re.is_finite() && z.im.is_finite())
        .filter(|z| (n - 1) as f64 * z.norm().ln() <= bound)
        .map(|z| {
            if z.norm() < wide(<Real<T> as Float>::min_positive_value()) {
                C64::new(wide(<Real<T> as Float>::epsilon()), 0.0)
            } else {
                z
            }
        })
        .collect();
    let roots: Vec<ComplexOf<T>> = kept
        .iter()
        .map(|z| <ComplexOf<T> as Field>::from_re_im(real_of::<T>(z.re), real_of::<T>(z.im)))
        .collect();

    let weights = match options.weights {
        Weights::Vandermonde => {
            let mut solve = WeightsWorkspace::<ComplexOf<T>>::new();
            solve
                .dense_solve(&roots, &scaled)
                .map_err(|e| e.to_string())?;
            solve.weights().to_vec()
        }
        Weights::Cauchy => cauchy_weights(&nodes, &roots)?,
    };
    let one: Real<T> = NumCast::from(1.0).unwrap();
    let grid = Grid {
        x0: zero,
        delta: one,
    };
    let sum = prony::exponential_sum::<T>(&roots, &weights, power, grid, T::IS_REAL)
        .map_err(|e| e.to_string())?;
    Ok(Fit {
        sum,
        dropped: raw.len() - kept.len(),
        roots: kept,
        support: count,
        steps,
        set,
    })
}

/// Condition numbers in the 2-norm of the Vandermonde matrix with its columns
/// scaled as in ADR 0009, of the plain one, and of the Cauchy matrix.
pub fn conditions(n: usize, roots: &[C64]) -> [f64; 3] {
    let cond = |a: Mat<C64>| svd_right(&a).map_or(f64::INFINITY, |(s, _)| s[0] / s[s.len() - 1]);
    let power = |z: C64, k: f64| (z.ln() * k).exp();
    let last = (n - 1) as f64;
    [
        cond(Mat::from_fn(n, roots.len(), |k, j| {
            let z = roots[j];
            let shift = if z.norm() > 1.0 {
                z.norm().ln() * last
            } else {
                0.0
            };
            (z.ln() * k as f64 - shift).exp()
        })),
        cond(Mat::from_fn(n, roots.len(), |k, j| {
            power(roots[j], k as f64)
        })),
        cond(Mat::from_fn(n, roots.len(), |k, j| {
            let x = C64::from_polar(1.0, 2.0 * std::f64::consts::PI * k as f64 / n as f64);
            (x - roots[j]).inv()
        })),
    ]
}
