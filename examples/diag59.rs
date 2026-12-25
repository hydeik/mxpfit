//! DIAGNOSTIC ONLY (issue #59, not to be merged).
//!
//! `diag59 calls` times whole calls of the public API, `diag59 kernels` the
//! kernels that divide. The variant is chosen by the features of the build.

use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::atomic::Ordering;
use std::time::Instant;

use mxpfit::{
    BalancedTruncation, Complex, Esprit, ExponentialSum, FastEsprit, Grid, Real, Scalar, diag,
};

trait Number: Scalar {
    const NAME: &'static str;
    const EPS: Real<Self>;
    fn number(re: f64, im: f64) -> Self;
    fn bits(self) -> [u64; 2];
}
macro_rules! number {
    ($t:ty, $n:literal, $eps:literal, |$re:ident, $im:ident| $e:expr, |$x:ident| $b:expr) => {
        impl Number for $t {
            const NAME: &'static str = $n;
            const EPS: Real<Self> = $eps;
            fn number($re: f64, $im: f64) -> Self {
                let _ = $im;
                $e
            }
            fn bits(self) -> [u64; 2] {
                let $x = self;
                $b
            }
        }
    };
}
number!(f32, "f32", 1e-5, |re, im| re as f32, |x| [
    x.to_bits() as u64,
    0
]);
number!(f64, "f64", 1e-12, |re, im| re, |x| [x.to_bits(), 0]);
number!(
    Complex<f32>,
    "c32",
    1e-5,
    |re, im| Complex::new(re as f32, im as f32),
    |x| [x.re.to_bits() as u64, x.im.to_bits() as u64]
);
number!(
    Complex<f64>,
    "c64",
    1e-12,
    |re, im| Complex::new(re, im),
    |x| [x.re.to_bits(), x.im.to_bits()]
);

fn hash<T: Number>(sum: &ExponentialSum<T>) -> u64 {
    let mut hasher = DefaultHasher::new();
    for (a, w) in sum.as_ref().terms() {
        (a.bits(), w.bits()).hash(&mut hasher);
    }
    hasher.finish()
}

/// Times `call`: the median of at least 3 repetitions and 0.4 s, after one
/// call that is not counted; a call of more than a second runs once.
fn case<T: Number, U: Number>(name: &str, mut call: impl FnMut() -> ExponentialSum<U>) {
    let divisions = || diag::DIVISIONS.load(Ordering::Relaxed);
    let before = divisions();
    let first = Instant::now();
    let sum = call();
    let first = first.elapsed().as_secs_f64();
    let divisions = divisions() - before;
    let (mut times, total) = (Vec::new(), Instant::now());
    if first > 1.0 {
        times.push(first);
    }
    while first <= 1.0 && times.len() < 3 || first <= 1.0 && total.elapsed().as_secs_f64() < 0.4 {
        let start = Instant::now();
        std::hint::black_box(call());
        times.push(start.elapsed().as_secs_f64());
    }
    times.sort_by(f64::total_cmp);
    println!(
        "CALL,{},{name},{:.6e},{},{:016x},{divisions}",
        T::NAME,
        times[times.len() / 2],
        sum.as_ref().len(),
        hash(&sum)
    );
}

fn samples<T: Number>(n: usize) -> (Vec<T>, Grid<Real<T>>)
where
    Real<T>: Number,
{
    let complex = T::NAME.starts_with('c');
    let delta = if complex { 1.0 } else { 1.0 / 16.0 };
    let grid = Grid {
        x0: <Real<T> as Number>::number(0.0, 0.0),
        delta: <Real<T> as Number>::number(delta, 0.0),
    };
    let samples = (0..n)
        .map(|k| {
            if !complex {
                let x = k as f64 * delta;
                return T::number(if k == 0 { 1.0 } else { x.sin() / x }, 0.0);
            }
            // 20 terms, decaying over the window, frequencies spread.
            let (mut re, mut im) = (0.0, 0.0);
            for j in 0..20 {
                let decay = (0.5 + j as f64 * 0.4) / n as f64 * k as f64;
                let phase = (-2.8 + 0.29 * j as f64) * k as f64 + j as f64;
                let weight = 1.0 / (1.0 + j as f64) * (-decay).exp();
                re += weight * phase.cos();
                im += weight * phase.sin();
            }
            T::number(re, im)
        })
        .collect();
    (samples, grid)
}

fn example3<T: Number>() -> (Vec<T>, Vec<T>) {
    let path = format!(
        "{}/tests/fixtures/end_to_end/balanced_truncation_{}.json",
        env!("CARGO_MANIFEST_DIR"),
        T::NAME
    );
    let fixture: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let numbers = |key: &str| {
        let list = fixture["input"][key].as_array().unwrap();
        list.iter()
            .map(|v| match v.as_array() {
                Some(p) => T::number(p[0].as_f64().unwrap(), p[1].as_f64().unwrap()),
                None => T::number(v.as_f64().unwrap(), 0.0),
            })
            .collect::<Vec<T>>()
    };
    (numbers("exponents"), numbers("weights"))
}

fn threshold<T: Number>() -> Real<T>
where
    Real<T>: Number,
{
    let double = T::NAME.ends_with("64");
    <Real<T> as Number>::number(if double { 1e-12 } else { 1e-4 }, 0.0)
}

fn calls<T: Number>()
where
    Real<T>: Number,
    Complex<Real<T>>: Number,
{
    for n in [256usize, 1024, 4096] {
        let (y, grid) = samples::<T>(n);
        let mut solver = FastEsprit::<T>::new(n, n / 2, (n / 2).min(500)).unwrap();
        case::<T, _>(&format!("fast_esprit {n}"), || {
            solver.fit(&y, grid, T::EPS).unwrap()
        });
    }
    let (y, grid) = samples::<T>(256);
    let mut solver = Esprit::<T>::new(256, 128, 128).unwrap();
    case::<T, _>("esprit 256", || solver.fit(&y, grid, T::EPS).unwrap());
    if T::NAME != "c32" {
        truncation::<T>();
    }
}

fn truncation<T: Number>()
where
    Real<T>: Number,
{
    let (a, w) = example3::<T>();
    let sum = ExponentialSum::new(a, w).unwrap();
    let mut truncation = BalancedTruncation::<T>::new();
    case::<T, _>("balanced_truncation ex3", || {
        truncation.truncate(sum.as_ref(), threshold::<T>()).unwrap()
    });
}

fn kernels<T: Number>()
where
    Real<T>: Number,
{
    let (a, w) = example3::<T>();
    diag::kernels(T::NAME, &a, &w, threshold::<T>());
}

fn main() {
    match std::env::args().nth(1).as_deref() {
        Some("calls") => {
            calls::<Complex<f64>>();
            calls::<Complex<f32>>();
            calls::<f64>();
            calls::<f32>();
        }
        Some("heavy") => truncation::<Complex<f32>>(),
        Some("kernels") => {
            kernels::<Complex<f64>>();
            kernels::<Complex<f32>>();
        }
        _ => panic!("usage: diag59 calls|kernels"),
    }
}
