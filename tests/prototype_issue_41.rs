//! PROTOTYPE, throwaway (issue #41). Not production code, never merged.
//!
//! Question: does a starting vector in the row space of the Hankel matrix,
//! `v = H^H u` with a random `u`, remove the limit "a Hankel matrix without
//! room for the terms" of `FastEsprit`, without degrading other fits?
//!
//! Run: cargo test --test prototype_issue_41 -- --nocapture

use mxpfit::{Complex, Esprit, FastEsprit, Grid, Scalar};

type C64 = Complex<f64>;

trait S: Scalar<Real = f64> {
    fn of(z: C64) -> Self;
    fn wide(self) -> C64;
    fn conj_(self) -> Self;
    const NAME: &'static str;
}
impl S for f64 {
    fn of(z: C64) -> Self {
        z.re
    }
    fn wide(self) -> C64 {
        C64::new(self, 0.0)
    }
    fn conj_(self) -> Self {
        self
    }
    const NAME: &'static str = "f64";
}
impl S for C64 {
    fn of(z: C64) -> Self {
        z
    }
    fn wide(self) -> C64 {
        self
    }
    fn conj_(self) -> Self {
        self.conj()
    }
    const NAME: &'static str = "c64";
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    }
}

/// `v_j = sum_i conj(h_{i+j}) u_i`: the product `H^H u`.
fn row_space_start<T: S>(samples: &[T], window_len: usize, seed: u64) -> Vec<T> {
    let cols = samples.len() - window_len + 1;
    let mut rng = Rng(seed);
    let u: Vec<T> = (0..window_len)
        .map(|_| T::of(C64::new(rng.next(), rng.next())))
        .collect();
    (0..cols)
        .map(|j| {
            let mut s = C64::new(0.0, 0.0);
            for i in 0..window_len {
                s += samples[i + j].conj_().wide() * u[i].wide();
            }
            T::of(s)
        })
        .collect()
}

struct Outcome {
    text: String,
}

fn max_error<T: S>(
    sum: &mxpfit::ExponentialSum<C64>,
    samples: &[T],
) -> f64 {
    let scale = samples.iter().map(|s| s.wide().norm()).fold(0.0, f64::max);
    samples
        .iter()
        .enumerate()
        .map(|(k, s)| (sum.as_ref().eval(k as f64) - s.wide()).norm())
        .fold(0.0, f64::max)
        / scale.max(f64::MIN_POSITIVE)
}

fn run_fast<T: S>(
    samples: &[T],
    dims: (usize, usize, usize),
    eps: f64,
    row_space: Option<u64>,
) -> Outcome {
    let (n, l, m) = dims;
    let grid = Grid { x0: 0.0, delta: 1.0 };
    let mut solver = FastEsprit::<T>::new(n, l, m).unwrap();
    if let Some(seed) = row_space {
        let v = row_space_start(samples, l, seed);
        if let Err(e) = solver.set_start_vector(&v) {
            return Outcome { text: format!("start: {e:?}") };
        }
    }
    let text = match solver.fit(samples, grid, eps) {
        Ok(sum) => {
            let info = solver.last_fit().unwrap();
            format!(
                "err {:8.1e} terms {:2} rank {:2}{}",
                max_error(&sum, samples),
                sum.as_ref().len(),
                info.lanczos_rank,
                if info.capped { " capped" } else { "" }
            )
        }
        Err(e) => format!("Err {e:?}"),
    };
    Outcome { text }
}

fn run_plain<T: S>(samples: &[T], dims: (usize, usize, usize), eps: f64) -> String {
    let (n, l, m) = dims;
    let grid = Grid { x0: 0.0, delta: 1.0 };
    match Esprit::<T>::new(n, l, m) {
        Ok(mut solver) => match solver.fit(samples, grid, eps) {
            Ok(sum) => format!(
                "err {:8.1e} terms {:2}",
                max_error(&sum, samples),
                sum.as_ref().len()
            ),
            Err(e) => format!("Err {e:?}"),
        },
        Err(e) => format!("new: {e:?}"),
    }
}

fn case<T: S>(name: &str, samples: &[T], dims: (usize, usize, usize), eps: f64) {
    println!("--- {name} [{}] dims {dims:?} eps {eps:e}", T::NAME);
    println!("  Esprit            : {}", run_plain(samples, dims, eps));
    println!("  Fast, default     : {}", run_fast(samples, dims, eps, None).text);
    for seed in [1, 2, 3] {
        println!(
            "  Fast, row space {seed} : {}",
            run_fast(samples, dims, eps, Some(seed)).text
        );
    }
}

fn modes<T: S>(roots: &[C64], weights: &[f64], n: usize) -> Vec<T> {
    (0..n)
        .map(|k| {
            T::of(
                roots
                    .iter()
                    .zip(weights)
                    .map(|(z, w)| z.powi(k as i32) * w)
                    .sum(),
            )
        })
        .collect()
}

fn all<T: S>() {
    let complex = T::NAME == "c64";
    let root = |modulus: f64, j: usize| {
        C64::from_polar(modulus, if complex { 0.3 + j as f64 } else { 0.0 })
    };
    let eps = 1e-12;

    println!("\n===== The limit of issue #41 =====");
    for modulus in [0.5, 0.9] {
        let s = modes::<T>(&[root(modulus, 0)], &[1.0], 8);
        case(&format!("one term {modulus}, one row"), &s, (8, 1, 1), eps);
    }
    let two = modes::<T>(&[root(0.5, 0), root(0.9, 1)], &[1.0, 1.0], 16);
    case("two terms, two rows", &two, (16, 2, 2), eps);
    case("two terms, three rows", &two, (16, 3, 3), eps);
    case("two terms, two columns", &two, (16, 15, 2), eps);
    let one = modes::<T>(&[root(0.5, 0)], &[1.0], 16);
    case("one term, two columns", &one, (16, 15, 2), eps);
    case("one term, one column", &one, (16, 16, 1), eps);
    let four = modes::<T>(
        &[root(0.3, 0), root(0.6, 1), root(0.8, 2), root(0.95, 3)],
        &[1.0, 2.0, 0.5, 1.5],
        32,
    );
    case("four terms, four rows", &four, (32, 4, 4), eps);
    case("four terms, four columns", &four, (32, 29, 4), eps);
    case("four terms, max_terms 4, square", &four, (32, 16, 4), eps);
    case("four terms, three rows (too few for any method)", &four, (32, 3, 3), eps);

    println!("\n===== Ordinary fits: no degradation? =====");
    case("four terms, roomy", &four, (32, 16, 8), eps);
    let n = 256;
    let decay: Vec<T> = (0..n)
        .map(|k| {
            let x = 0.05 * k as f64;
            T::of(C64::new(1.0 / (1.0 + x), if complex { 0.3 / (1.0 + x * x) } else { 0.0 }))
        })
        .collect();
    for eps in [1e-6, 1e-10] {
        case("1/(1+x), full rank", &decay, (n, n / 2, n / 2), eps);
    }
    case("1/(1+x), capped at 6", &decay, (n, n / 2, 6), 1e-10);
    let gauss: Vec<T> = (0..n)
        .map(|k| {
            let x = 0.03 * k as f64;
            T::of(C64::new((-x * x).exp(), 0.0))
        })
        .collect();
    case("gaussian", &gauss, (n, n / 2, n / 2), 1e-10);
    case("gaussian, capped at 8", &gauss, (n, n / 2, 8), 1e-10);
    let mut rng = Rng(77);
    let noisy: Vec<T> = modes::<T>(&[root(0.9, 0), root(0.97, 1)], &[1.0, 1.0], n)
        .into_iter()
        .map(|s| T::of(s.wide() + C64::new(1e-6 * rng.next(), 0.0)))
        .collect();
    case("two terms + noise 1e-6", &noisy, (n, n / 2, 2), 1e-4);
    case("two terms + noise 1e-6, max 10", &noisy, (n, n / 2, 10), 1e-4);

    println!("\n===== The other limit: constant samples at an FFT length =====");
    let constant = modes::<T>(&[C64::new(1.0, 0.0)], &[1.0], 64);
    case("constant, 64 samples", &constant, (64, 32, 8), eps);
    let alternating = modes::<T>(&[C64::new(-1.0, 0.0)], &[1.0], 64);
    case("alternating, 64 samples", &alternating, (64, 32, 8), eps);
}

#[test]
fn prototype_real() {
    all::<f64>();
}

#[test]
fn prototype_complex() {
    all::<C64>();
}
