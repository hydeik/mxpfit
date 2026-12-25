//! PROTOTYPE, not for merging (issue #63): what the candidate rules for the
//! negative real Prony roots of real samples do to fits of samples that
//! have such roots, alone and next to other terms, with and without noise,
//! and to fits that are cut by the maximum number of terms.
//!
//! ```text
//! cargo run --release --example proto_negative_real_roots
//! ```

use mxpfit::proto_negative_roots::set_rule;
use mxpfit::{Complex, FastEsprit, Grid, WeightsSolve};

const RULES: [&str; 4] = ["baseline", "weight", "weight-resolve", "miss"];

struct SplitMix64(u64);

impl SplitMix64 {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }
}

/// A case: real samples `sum_j c_j Re(z_j^k)`, noise, and the solver.
struct Case {
    name: String,
    /// `(c, |z|, arg z)`.
    terms: Vec<(f64, f64, f64)>,
    n: usize,
    max_terms: usize,
    /// Uniform noise of this size, relative to the largest sample.
    noise: f64,
    seed: u64,
}

impl Case {
    fn exact(&self) -> Vec<f64> {
        (0..self.n)
            .map(|k| {
                self.terms
                    .iter()
                    .map(|&(c, r, phi)| c * r.powi(k as i32) * (phi * k as f64).cos())
                    .sum()
            })
            .collect()
    }

    fn samples(&self) -> Vec<f64> {
        let exact = self.exact();
        let largest = exact.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        let mut generator = SplitMix64(self.seed);
        exact
            .iter()
            .map(|x| x + self.noise * largest * generator.uniform())
            .collect()
    }
}

/// `(terms, error against the samples, error against the exact values,
/// Lanczos rank, capped, weights solve)` per rule; errors relative to the
/// largest sample.
type Outcome = (usize, f64, f64, usize, bool, String);

macro_rules! run {
    ($name:ident, $real:ty) => {
        fn $name(case: &Case, eps: f64) -> Vec<Outcome> {
            let exact = case.exact();
            let wide = case.samples();
            let largest = exact.iter().fold(0.0f64, |m, x| m.max(x.abs()));
            let samples: Vec<$real> = wide.iter().map(|&x| x as $real).collect();
            let grid = Grid {
                x0: 0.0,
                delta: 1.0,
            };
            RULES
                .iter()
                .map(|rule| {
                    set_rule(rule);
                    let mut solver =
                        FastEsprit::<$real>::new(case.n, case.n / 2, case.max_terms).unwrap();
                    let sum = solver.fit(&samples, grid, eps as $real).unwrap();
                    let info = *solver.last_fit().unwrap();
                    let (exponents, weights) = sum.into_parts();
                    let at = |k: usize| -> Complex<f64> {
                        exponents
                            .iter()
                            .zip(&weights)
                            .map(|(a, w)| {
                                let a = Complex::new(a.re as f64, a.im as f64);
                                let w = Complex::new(w.re as f64, w.im as f64);
                                w * (-a * k as f64).exp()
                            })
                            .sum()
                    };
                    let error = |reference: &[f64]| {
                        (0..case.n)
                            .map(|k| (at(k) - reference[k]).norm())
                            .fold(0.0, f64::max)
                            / largest
                    };
                    let given: Vec<f64> = samples.iter().map(|&x| x as f64).collect();
                    let solve = match info.weights_solve {
                        WeightsSolve::Iterative { iterations } => format!("cg{iterations}"),
                        WeightsSolve::Dense { rank } => format!("dense{rank}"),
                        _ => "?".into(),
                    };
                    (
                        exponents.len(),
                        error(&given),
                        error(&exact),
                        info.lanczos_rank,
                        info.capped,
                        solve,
                    )
                })
                .collect()
        }
    };
}

run!(run_f32, f32);
run!(run_f64, f64);

fn report(case: &Case, scalar: &str, eps: f64, outcomes: &[Outcome]) {
    let (_, _, _, rank, capped, _) = outcomes[0];
    print!(
        "{:<44} {scalar} eps={eps:.0e} noise={:.0e} rank={rank}{}",
        case.name,
        case.noise,
        if capped { " capped" } else { "" }
    );
    for (terms, given, exact, _, _, solve) in outcomes {
        print!(" | {terms:>2} {given:.1e} {exact:.1e} {solve:<6}");
    }
    println!();
}

fn main() {
    use std::f64::consts::PI;
    let minus_one = (1.0, 1.0, PI);
    let others = [(1.0, 0.95, 0.0), (0.5, 0.97, 0.3), (0.7, 0.6, 0.0)];
    let with = |negative: &[(f64, f64, f64)]| {
        let mut terms = others.to_vec();
        terms.extend_from_slice(negative);
        terms
    };
    println!(
        "# columns per rule ({}): terms, max error against the samples, against the exact values, weights solve",
        RULES.join(", ")
    );
    for (scalar, eps) in [("f32", 1.0e-4), ("f64", 1.0e-10)] {
        let floor: f64 = if scalar == "f32" { 1.0e-6 } else { 1.0e-14 };
        let mut cases = Vec::new();
        let mut push = |name: &str,
                        terms: Vec<(f64, f64, f64)>,
                        n: usize,
                        max_terms: usize,
                        noise: f64,
                        seed: u64| {
            cases.push(Case {
                name: name.into(),
                terms,
                n,
                max_terms,
                noise,
                seed,
            })
        };
        for noise in [0.0, eps, 10.0 * eps] {
            for n in [50, 64] {
                push(&format!("(-1)^k, N={n}"), vec![minus_one], n, 6, noise, 1);
            }
            push(
                "2 (-0.9)^k + 0.5^k",
                vec![(2.0, 0.9, PI), (1.0, 0.5, 0.0)],
                64,
                4,
                noise,
                2,
            );
            push("3 others + 0.3 (-1)^k", with(&[(0.3, 1.0, PI)]), 128, 10, noise, 3);
            push("3 others + 0.3 (-0.9)^k", with(&[(0.3, 0.9, PI)]), 128, 10, noise, 4);
            push(
                "3 others + (-1)^k + (-0.8)^k",
                with(&[(0.3, 1.0, PI), (0.4, 0.8, PI)]),
                128,
                10,
                noise,
                5,
            );
            // Small amplitudes of the negative root, down to the accuracy.
            for amplitude in [1.0e-2, 1.0e3 * eps, 1.0e2 * eps, 10.0 * eps, eps, floor] {
                push(
                    &format!("3 others + {amplitude:.0e} (-0.98)^k"),
                    with(&[(amplitude, 0.98, PI)]),
                    128,
                    10,
                    noise,
                    6,
                );
            }
            // No negative root: what noise does to a fit that is right today.
            for seed in 10..16 {
                push(&format!("3 others, seed {seed}"), others.to_vec(), 128, 10, noise, seed);
            }
            // Cut by the maximum number of terms.
            push("3 others + 0.3 (-1)^k, max 3", with(&[(0.3, 1.0, PI)]), 128, 3, noise, 7);
            push("3 others + 0.3 (-1)^k, max 4", with(&[(0.3, 1.0, PI)]), 128, 4, noise, 7);
            push("3 others + 1e-3 (-0.9)^k, max 3", with(&[(1.0e-3, 0.9, PI)]), 128, 3, noise, 8);
            push("3 others, max 2", others.to_vec(), 128, 2, noise, 9);
            let many: Vec<(f64, f64, f64)> = (0..12)
                .map(|j| (1.0 / (1.0 + j as f64), 0.99 - 0.07 * j as f64, 0.2 * j as f64))
                .collect();
            for max_terms in [4, 6, 8, 10] {
                push(&format!("12 terms, max {max_terms}"), many.clone(), 256, max_terms, noise, 11);
            }
        }
        for case in &cases {
            let outcomes = if scalar == "f32" {
                run_f32(case, eps)
            } else {
                run_f64(case, eps)
            };
            report(case, scalar, eps, &outcomes);
        }
    }
}
