//! PROTOTYPE (#52), throwaway: measures the candidates for a Lanczos
//! bidiagonalization that survives a breakdown.
//!
//! ```text
//! cargo run --release --example proto_lanczos_breakdown
//! ```

use std::collections::BTreeMap;
use std::f64::consts::PI;

use mxpfit::{Complex, ExponentialSum, FastEsprit, Grid, Real, Scalar, proto};

type C64 = Complex<f64>;

trait S: Scalar {
    const TAG: &'static str;
    const SINGLE: bool;
    const COMPLEX: bool;
    fn of(re: f64, im: f64) -> Self;
    fn rl(x: f64) -> Real<Self>;
    fn wide(z: Complex<Real<Self>>) -> C64;
    fn to_wide(self) -> C64;
    fn terms(sum: ExponentialSum<Complex<Real<Self>>>) -> Vec<(C64, C64)>;
}

macro_rules! scalars {
    ($($real:ty, $tag_r:literal, $tag_c:literal, $single:literal;)*) => {$(
        impl S for $real {
            const TAG: &'static str = $tag_r;
            const SINGLE: bool = $single;
            const COMPLEX: bool = false;
            fn of(re: f64, _im: f64) -> Self { re as $real }
            fn rl(x: f64) -> $real { x as $real }
            fn wide(z: Complex<$real>) -> C64 { C64::new(z.re as f64, z.im as f64) }
            fn to_wide(self) -> C64 { C64::new(self as f64, 0.0) }
            fn terms(sum: ExponentialSum<Complex<$real>>) -> Vec<(C64, C64)> {
                let (a, w) = sum.into_parts();
                a.iter().zip(&w).map(|(&a, &w)| (Self::wide(a), Self::wide(w))).collect()
            }
        }
        impl S for Complex<$real> {
            const TAG: &'static str = $tag_c;
            const SINGLE: bool = $single;
            const COMPLEX: bool = true;
            fn of(re: f64, im: f64) -> Self { Complex::new(re as $real, im as $real) }
            fn rl(x: f64) -> $real { x as $real }
            fn wide(z: Complex<$real>) -> C64 { C64::new(z.re as f64, z.im as f64) }
            fn to_wide(self) -> C64 { C64::new(self.re as f64, self.im as f64) }
            fn terms(sum: ExponentialSum<Complex<$real>>) -> Vec<(C64, C64)> {
                let (a, w) = sum.into_parts();
                a.iter().zip(&w).map(|(&a, &w)| (Self::wide(a), Self::wide(w))).collect()
            }
        }
    )*};
}
scalars! { f32, "f32", "c32", true; f64, "f64", "c64", false; }

struct SplitMix64(u64);
impl SplitMix64 {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        (z >> 40) as f64 / 8_388_608.0 - 1.0
    }
}

/// (label, candidate, threshold of the stop in units of epsilon ||A||).
const CANDIDATES: [(&str, u8, f64); 9] = [
    ("master", 0, 1.0),
    ("a", 1, 1.0),
    ("b", 2, 1.0),
    ("c t=1", 3, 1.0),
    ("c t=100", 3, 100.0),
    ("c t=1e4", 3, 1.0e4),
    ("d t=1", 4, 1.0),
    ("d t=100", 4, 100.0),
    ("e", 5, 1.0),
];

fn select(index: usize) {
    let (_, candidate, threshold) = CANDIDATES[index];
    proto::set_candidate(candidate);
    proto::set_threshold(threshold);
    proto::take_counters();
}

/// What one fit gave.
#[derive(Clone, Debug, PartialEq)]
struct Outcome {
    /// Exponents and weights, bit for bit; `None` for an error.
    sum: Option<Vec<[u64; 4]>>,
    error: f64,
    rank: usize,
    defect_q: f64,
    defect_p: f64,
    counters: [u64; 3],
}

fn fit<T: S>(
    samples: &[T],
    window_len: usize,
    max_terms: usize,
    eps: f64,
    seed: Option<u64>,
) -> Outcome {
    let n = samples.len();
    let mut solver = FastEsprit::<T>::new(n, window_len, max_terms).unwrap();
    if let Some(seed) = seed {
        let mut random = SplitMix64(seed);
        let start: Vec<T> = (0..n - window_len + 1)
            .map(|_| {
                let re = random.uniform();
                let im = if T::COMPLEX { random.uniform() } else { 0.0 };
                T::of(re, im)
            })
            .collect();
        solver.set_start_vector(&start).unwrap();
    }
    let grid = Grid {
        x0: T::rl(0.0),
        delta: T::rl(1.0),
    };
    let result = solver.fit(samples, grid, T::rl(eps));
    let counters = proto::take_counters();
    let lanczos = solver.proto_lanczos();
    match result {
        Ok(sum) => {
            let terms = T::terms(sum);
            let mut error = 0.0f64;
            let mut size = 0.0f64;
            for (k, &f) in samples.iter().enumerate() {
                let f = f.to_wide();
                let value: C64 = terms.iter().map(|(a, w)| w * (-a * k as f64).exp()).sum();
                error = error.max((value - f).norm());
                size = size.max(f.norm());
            }
            Outcome {
                sum: Some(
                    terms
                        .iter()
                        .map(|(a, w)| [a.re.to_bits(), a.im.to_bits(), w.re.to_bits(), w.im.to_bits()])
                        .collect(),
                ),
                error: error / size,
                rank: solver.last_fit().unwrap().lanczos_rank,
                defect_q: lanczos.defect_q,
                defect_p: lanczos.defect_p,
                counters,
            }
        }
        Err(_) => Outcome {
            sum: None,
            error: f64::NAN,
            rank: lanczos.alpha.len(),
            defect_q: lanczos.defect_q,
            defect_p: lanczos.defect_p,
            counters,
        },
    }
}

/// The undamped mode `z^k` with `z = exp(i angle)`.
fn mode<T: S>(angle: f64, n: usize) -> Vec<T> {
    (0..n)
        .map(|k| {
            // Exact for the angles 0, pi and pi / 2.
            let (re, im) = match (angle / (PI / 2.0)).round() as i64 {
                0 => (1.0, 0.0),
                2 => (if k % 2 == 0 { 1.0 } else { -1.0 }, 0.0),
                1 => [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)][k % 4],
                _ => unreachable!(),
            };
            T::of(re, im)
        })
        .collect()
}

#[derive(Default)]
struct Tally {
    fits: usize,
    right: usize,
    wrong_ok: usize,
    err: usize,
    ranks: BTreeMap<usize, usize>,
    worst_error_of_right: f64,
    worst_defect_q: f64,
    worst_defect_p: f64,
    second_passes: u64,
    stops_alpha: u64,
    stops_beta: u64,
    failures: BTreeMap<String, usize>,
}

impl Tally {
    fn add(&mut self, outcome: &Outcome, tolerance: f64, what: String) {
        self.fits += 1;
        *self.ranks.entry(outcome.rank).or_default() += 1;
        self.worst_defect_q = self.worst_defect_q.max(outcome.defect_q);
        self.worst_defect_p = self.worst_defect_p.max(outcome.defect_p);
        self.second_passes += outcome.counters[0];
        self.stops_alpha += outcome.counters[1];
        self.stops_beta += outcome.counters[2];
        if outcome.sum.is_none() {
            self.err += 1;
            *self.failures.entry(what).or_default() += 1;
        } else if outcome.error <= tolerance {
            self.right += 1;
            self.worst_error_of_right = self.worst_error_of_right.max(outcome.error);
        } else {
            self.wrong_ok += 1;
            *self.failures.entry(what).or_default() += 1;
        }
    }

    fn row(&self, label: &str) -> String {
        let ranks: Vec<String> = self.ranks.iter().map(|(r, c)| format!("{r}:{c}")).collect();
        format!(
            "| {label} | {}/{} | {} | {} | {:.1e} | {} | {:.1e} | {:.1e} | {} | {}/{} |",
            self.right,
            self.fits,
            self.wrong_ok,
            self.err,
            self.worst_error_of_right,
            ranks.join(" "),
            self.worst_defect_q,
            self.worst_defect_p,
            self.second_passes,
            self.stops_alpha,
            self.stops_beta,
        )
    }
}

const HEADER: &str = "| candidate | right | wrong Ok | Err | worst error of the right | Lanczos rank:count | max defect Q | max defect P | 2nd passes | stops alpha/beta |\n|---|---|---|---|---|---|---|---|---|---|";

const SEEDS: usize = 20;

fn seeds() -> impl Iterator<Item = Option<u64>> {
    std::iter::once(None).chain((1..=SEEDS as u64).map(|s| Some(0xb5ea_d000 + s)))
}

/// Section 1: one undamped mode, a number of samples that is the FFT length.
fn breakdown_class<T: S>() {
    let eps = if T::SINGLE { 1.0e-4 } else { 1.0e-10 };
    let tolerance = if T::SINGLE { 1.0e-3 } else { 1.0e-9 };
    let signals: &[(&str, f64)] = if T::COMPLEX {
        &[("constant", 0.0), ("(-1)^k", PI), ("i^k", PI / 2.0)]
    } else {
        &[("constant", 0.0), ("(-1)^k", PI)]
    };
    for &(signal, angle) in signals {
        println!(
            "\n### {} , {signal}: N in 16..256 (2^a and 3*2^a), window N/2, max_terms 6, eps {eps:e}, default start + {SEEDS} seeds\n\n{HEADER}",
            T::TAG
        );
        for (index, (label, ..)) in CANDIDATES.iter().enumerate() {
            select(index);
            let mut tally = Tally::default();
            for n in [16, 24, 32, 48, 64, 96, 128, 192, 256] {
                let samples = mode::<T>(angle, n);
                for seed in seeds() {
                    let outcome = fit(&samples, n / 2, 6, eps, seed);
                    tally.add(&outcome, tolerance, format!("N={n}"));
                }
            }
            println!("{}", tally.row(label));
            if !tally.failures.is_empty() && *label != "master" {
                println!("<!-- {label} fails at {:?} -->", tally.failures);
            }
        }
    }
}

/// Section 2: the case ADR 0005 left open: 16 samples, `window_len = 4`.
fn small_window<T: S>() {
    let eps = if T::SINGLE { 1.0e-4 } else { 1.0e-10 };
    let tolerance = if T::SINGLE { 1.0e-3 } else { 1.0e-9 };
    println!(
        "\n### {}: 16 samples of one mode (constant, (-1)^k{}), window_len 4, max_terms 1..4, default start + {SEEDS} seeds\n\n{HEADER}",
        T::TAG,
        if T::COMPLEX { ", i^k" } else { "" }
    );
    let angles: &[f64] = if T::COMPLEX { &[0.0, PI, PI / 2.0] } else { &[0.0, PI] };
    for (index, (label, ..)) in CANDIDATES.iter().enumerate() {
        select(index);
        let mut tally = Tally::default();
        for &angle in angles {
            let samples = mode::<T>(angle, 16);
            for max_terms in 1..=4 {
                for seed in seeds() {
                    let outcome = fit(&samples, 4, max_terms, eps, seed);
                    tally.add(
                        &outcome,
                        tolerance,
                        format!("angle={angle:.2} max_terms={max_terms}"),
                    );
                }
            }
        }
        println!("{}", tally.row(label));
        if !tally.failures.is_empty() {
            println!("<!-- {label} fails at {:?} -->", tally.failures);
        }
    }
}

fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-4 { 1.0 - x * x / 6.0 } else { x.sin() / x }
}

/// Fits without a breakdown: (label, samples, window_len, max_terms, eps).
fn healthy<T: S>() -> Vec<(String, Vec<T>, usize, usize, f64)> {
    let eps = if T::SINGLE { 1.0e-4 } else { 1.0e-10 };
    let tight = if T::SINGLE { 1.0e-6 } else { 1.0e-12 };
    let mut cases = Vec::new();
    for n in [256usize, 512, 1024, 2048, 4096] {
        let samples: Vec<T> = (0..n).map(|k| T::of(sinc(k as f64 / 16.0), 0.0)).collect();
        cases.push((format!("sinc N={n}"), samples.clone(), n / 2, (n / 2).min(500), tight));
        cases.push((format!("sinc N={n} capped"), samples, n / 2, 10, tight));
    }
    for (name, eps) in [("1e-6/1e-3", if T::SINGLE { 1e-3 } else { 1e-6 }), ("tight", tight)] {
        let gaussian: Vec<T> = (0..256)
            .map(|k| T::of((-(k as f64 / 32.0).powi(2)).exp(), 0.0))
            .collect();
        cases.push((format!("gaussian {name}"), gaussian, 128, 64, eps));
        let reciprocal: Vec<T> = (0..256).map(|k| T::of(1.0 / (1.0 + k as f64 / 8.0), 0.0)).collect();
        cases.push((format!("1/(1+x) {name}"), reciprocal, 128, 64, eps));
    }
    // Damped modes, with and without noise, and windows that stop the
    // bidiagonalization (ADR 0005).
    let damped = |n: usize, noise: f64| -> Vec<T> {
        let mut random = SplitMix64(0x5eed);
        (0..n)
            .map(|k| {
                let mut value = C64::new(0.0, 0.0);
                for (j, modulus) in [0.95, 0.9, 0.8, 0.6].into_iter().enumerate() {
                    let argument = if T::COMPLEX { 0.3 + j as f64 } else { 0.0 };
                    value += C64::from_polar(modulus, argument).powi(k as i32);
                }
                T::of(
                    value.re + noise * random.uniform(),
                    if T::COMPLEX { value.im + noise * random.uniform() } else { 0.0 },
                )
            })
            .collect()
    };
    for (n, window_len, max_terms) in [
        (200, 100, 10),
        (64, 32, 8),
        (32, 16, 6),
        (32, 4, 4),
        (32, 5, 4),
        (32, 28, 5),
        (16, 8, 6),
        (63, 31, 6),
        (100, 50, 6),
    ] {
        cases.push((
            format!("4 modes N={n} L={window_len} M={max_terms}"),
            damped(n, 0.0),
            window_len,
            max_terms,
            eps,
        ));
        cases.push((
            format!("4 modes N={n} L={window_len} M={max_terms} eps=1e-17"),
            damped(n, 0.0),
            window_len,
            max_terms,
            1.0e-17,
        ));
        cases.push((
            format!("4 modes + noise 1e-3 N={n} L={window_len} M={max_terms}"),
            damped(n, 1.0e-3),
            window_len,
            max_terms,
            eps,
        ));
    }
    // One mode whose number of samples is zero padded.
    for n in [63, 65, 100, 200] {
        cases.push((format!("constant N={n}"), mode::<T>(0.0, n), n / 2, 6, eps));
    }
    // A constant and a second term of relative size 1e-12 at an FFT length.
    let mut nearly = mode::<T>(0.0, 64);
    for (k, x) in nearly.iter_mut().enumerate() {
        *x = T::of(1.0 + 1.0e-6 * 0.9f64.powi(k as i32), 0.0);
    }
    cases.push(("constant + 1e-6 0.9^k N=64".into(), nearly, 32, 6, eps));
    cases
}

/// Section 3: fits without a breakdown against those of master.
fn identity<T: S>() {
    let cases = healthy::<T>();
    select(0);
    let reference: Vec<Vec<Outcome>> = cases
        .iter()
        .map(|(_, samples, window_len, max_terms, eps)| {
            [None, Some(7u64)]
                .into_iter()
                .map(|seed| fit(samples, *window_len, *max_terms, *eps, seed))
                .collect()
        })
        .collect();
    println!(
        "\n### {}: {} fits without a breakdown (two starting vectors each) against master\n",
        T::TAG,
        2 * cases.len()
    );
    println!("| candidate | bit-identical | differing | worst error / error of master | 2nd passes | stops alpha/beta | fits that differ (error master -> candidate, rank) |\n|---|---|---|---|---|---|---|");
    for (index, (label, ..)) in CANDIDATES.iter().enumerate().skip(1) {
        select(index);
        let (mut same, mut differ, mut worst) = (0, 0, 0.0f64);
        let mut counters = [0u64; 3];
        let mut notes = Vec::new();
        for (case, master) in cases.iter().zip(&reference) {
            let (name, samples, window_len, max_terms, eps) = case;
            for (seed, master) in [None, Some(7u64)].into_iter().zip(master) {
                let outcome = fit(samples, *window_len, *max_terms, *eps, seed);
                for (sum, c) in counters.iter_mut().zip(outcome.counters) {
                    *sum += c;
                }
                if outcome.sum == master.sum && outcome.rank == master.rank {
                    same += 1;
                } else {
                    differ += 1;
                    let ratio = outcome.error / master.error;
                    worst = worst.max(if ratio.is_nan() { f64::INFINITY } else { ratio });
                    notes.push(format!(
                        "{name}{}: {:.1e} -> {:.1e}, rank {} -> {}",
                        if seed.is_some() { " (seed)" } else { "" },
                        master.error,
                        outcome.error,
                        master.rank,
                        outcome.rank
                    ));
                }
            }
        }
        println!(
            "| {label} | {same} | {differ} | {worst:.2} | {} | {}/{} | {} |",
            counters[0],
            counters[1],
            counters[2],
            notes.join("; ")
        );
    }
    println!("\nMaster on these fits (default start): ");
    for ((name, ..), outcomes) in cases.iter().zip(&reference) {
        let o = &outcomes[0];
        println!(
            "<!-- {name}: error {:.1e}, rank {}, defect Q {:.1e} -->",
            o.error, o.rank, o.defect_q
        );
    }
}

fn main() {
    let section = std::env::args().nth(1).unwrap_or_else(|| "all".into());
    if section == "all" || section == "1" {
        println!("\n## 1. One undamped mode at an FFT length");
        breakdown_class::<f32>();
        breakdown_class::<Complex<f32>>();
        breakdown_class::<f64>();
        breakdown_class::<Complex<f64>>();
    }
    if section == "all" || section == "2" {
        println!("\n## 2. 16 samples, window_len = 4 (left open by ADR 0005)");
        small_window::<f32>();
        small_window::<Complex<f32>>();
        small_window::<f64>();
        small_window::<Complex<f64>>();
    }
    if section == "all" || section == "3" {
        println!("\n## 3. Fits without a breakdown");
        identity::<f32>();
        identity::<Complex<f32>>();
        identity::<f64>();
        identity::<Complex<f64>>();
    }
}
