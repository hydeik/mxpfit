//! PROTOTYPE harness helpers: fixture loading and an accurate reference
//! product (dot products in doubled working precision, Ogita-Rump-Oishi Dot2).

use std::path::PathBuf;

use faer::Mat;
use num_complex::Complex;
use serde_json::Value;

use crate::scalar::Scalar;

pub trait Harness: Scalar {
    fn from_json(v: &Value) -> Self;
    fn to_c64(self) -> Complex<f64>;
    fn from_c64(z: Complex<f64>) -> Self;
    const EPS: f64;
}
impl Harness for f32 {
    fn from_json(v: &Value) -> Self {
        v.as_f64().unwrap() as f32
    }
    fn to_c64(self) -> Complex<f64> {
        Complex::new(self as f64, 0.0)
    }
    fn from_c64(z: Complex<f64>) -> Self {
        z.re as f32
    }
    const EPS: f64 = f32::EPSILON as f64;
}
impl Harness for f64 {
    fn from_json(v: &Value) -> Self {
        v.as_f64().unwrap()
    }
    fn to_c64(self) -> Complex<f64> {
        Complex::new(self, 0.0)
    }
    fn from_c64(z: Complex<f64>) -> Self {
        z.re
    }
    const EPS: f64 = f64::EPSILON;
}
impl Harness for Complex<f32> {
    fn from_json(v: &Value) -> Self {
        Complex::new(v[0].as_f64().unwrap() as f32, v[1].as_f64().unwrap() as f32)
    }
    fn to_c64(self) -> Complex<f64> {
        Complex::new(self.re as f64, self.im as f64)
    }
    fn from_c64(z: Complex<f64>) -> Self {
        Complex::new(z.re as f32, z.im as f32)
    }
    const EPS: f64 = f32::EPSILON as f64;
}
impl Harness for Complex<f64> {
    fn from_json(v: &Value) -> Self {
        Complex::new(v[0].as_f64().unwrap(), v[1].as_f64().unwrap())
    }
    fn to_c64(self) -> Complex<f64> {
        self
    }
    fn from_c64(z: Complex<f64>) -> Self {
        z
    }
    const EPS: f64 = f64::EPSILON;
}

pub fn load(layer: &str, case: &str, tag: &str) -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures")
        .join(layer)
        .join(format!("{case}_{tag}.json"));
    serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap()
}

pub fn vector<T: Harness>(v: &Value) -> Vec<T> {
    v.as_array().unwrap().iter().map(T::from_json).collect()
}

pub fn real_vector(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
}

pub fn matrix<T: Harness>(v: &Value) -> Mat<T> {
    let rows = v["rows"].as_u64().unwrap() as usize;
    let cols = v["cols"].as_u64().unwrap() as usize;
    let data: Vec<T> = vector(&v["data"]);
    Mat::from_fn(rows, cols, |i, j| data[i + j * rows])
}

/// Accumulator of a sum of products in doubled precision.
#[derive(Default, Clone, Copy)]
struct Dot2 {
    s: f64,
    c: f64,
}
impl Dot2 {
    fn add(&mut self, a: f64, b: f64) {
        let p = a * b;
        let pe = a.mul_add(b, -p);
        let t = self.s + p;
        let z = t - self.s;
        let se = (self.s - (t - z)) + (p - z);
        self.s = t;
        self.c += pe + se;
    }
    fn value(self) -> f64 {
        self.s + self.c
    }
}

/// Which of the four products of the C++ class.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Op {
    Apply,
    Transpose,
    Conjugate,
    Adjoint,
}

/// Reference Hankel product, accurate to about `eps^2 * cond`, returned
/// together with `(|H| |x|)_i`, the scale of each entry.
pub fn reference_product<T: Harness>(h: &[T], rows: usize, cols: usize, x: &[T], op: Op) -> (Vec<Complex<f64>>, Vec<f64>) {
    let conj_h = matches!(op, Op::Conjugate | Op::Adjoint);
    let (nout, nin) = match op {
        Op::Apply | Op::Conjugate => (rows, cols),
        Op::Transpose | Op::Adjoint => (cols, rows),
    };
    assert_eq!(x.len(), nin);
    let mut out = Vec::with_capacity(nout);
    let mut scale = Vec::with_capacity(nout);
    for i in 0..nout {
        let (mut re, mut im) = (Dot2::default(), Dot2::default());
        let mut sc = 0.0;
        for (j, xj) in x.iter().enumerate() {
            let mut a = h[i + j].to_c64();
            if conj_h {
                a = a.conj();
            }
            let b = xj.to_c64();
            re.add(a.re, b.re);
            re.add(-a.im, b.im);
            im.add(a.re, b.im);
            im.add(a.im, b.re);
            sc += a.norm() * b.norm();
        }
        out.push(Complex::new(re.value(), im.value()));
        scale.push(sc);
    }
    (out, scale)
}

/// (normwise relative error, largest error of an entry relative to
/// `(|H||x|)_i`), both in units of the machine epsilon of `T`.
pub fn product_error<T: Harness>(got: &[T], want: &[Complex<f64>], scale: &[f64]) -> (f64, f64) {
    let (mut e2, mut n2, mut worst) = (0.0f64, 0.0f64, 0.0f64);
    for ((g, w), s) in got.iter().zip(want).zip(scale) {
        let d = (g.to_c64() - w).norm();
        e2 += d * d;
        n2 += w.norm_sqr();
        worst = worst.max(d / s);
    }
    ((e2 / n2).sqrt() / T::EPS, worst / T::EPS)
}

/// Normwise relative difference of two vectors in units of eps.
pub fn rel_diff<T: Harness>(got: &[T], want: &[T]) -> f64 {
    let (mut e2, mut n2) = (0.0f64, 0.0f64);
    for (g, w) in got.iter().zip(want) {
        e2 += (g.to_c64() - w.to_c64()).norm_sqr();
        n2 += w.to_c64().norm_sqr();
    }
    (e2 / n2).sqrt() / T::EPS
}

/// Small deterministic generator for harness data (xorshift64*).
pub struct Rng(pub u64);
impl Rng {
    pub fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let r = self.0.wrapping_mul(0x2545F4914F6CDD1D);
        (r >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    }
    pub fn scalar<T: Harness>(&mut self) -> T {
        let re = self.uniform();
        let im = self.uniform();
        T::from_c64(Complex::new(re, im))
    }
    pub fn vector<T: Harness>(&mut self, n: usize) -> Vec<T> {
        (0..n).map(|_| self.scalar()).collect()
    }
}
