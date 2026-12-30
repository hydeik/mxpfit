//! The 40 moves of the samples behind the documentation of `Espira` and
//! ADR 0013 (issue #166): every sample moved up or down by one unit in the last
//! place, 20 times from each of two seeds. `run.sh` builds this program next to
//! main.rs. Not to be merged.
//!
//! run.sh moves
//!
//! The output is Markdown. `FastII, full` is `FastII` of `baseline`, which has
//! the full pencil; all others are the variants of `candidate`.

// `next_up` and `next_down` are newer than the minimum version of the crate.
#![allow(clippy::incompatible_msrv)]

use candidate::Complex;
use std::f64::consts::PI;
type C64 = Complex<f64>;

const VARIANTS: [&str; 5] = ["I", "FastI", "II", "FastII", "FastII, full"];
const SEEDS: [u64; 2] = [1, 2];
const MOVES: usize = 20;
const TARGETS: [f64; 3] = [1e-4, 1e-8, 1e-12];

/// The uniform generator SplitMix64.
struct SplitMix64(u64);

impl SplitMix64 {
    fn bits(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    /// `x` moved by one unit in the last place. A zero stays.
    fn moved(&mut self, x: f64) -> f64 {
        let up = self.bits() >> 63 == 1;
        if x == 0.0 {
            x
        } else if up {
            x.next_up()
        } else {
            x.next_down()
        }
    }
}

enum Samples {
    Real(Vec<f64>),
    Complex(Vec<C64>),
}

impl Samples {
    fn moved(&self, random: &mut SplitMix64) -> Self {
        match self {
            Self::Real(v) => Self::Real(v.iter().map(|&x| random.moved(x)).collect()),
            Self::Complex(v) => Self::Complex(
                v.iter()
                    .map(|z| {
                        let re = random.moved(z.re);
                        C64::new(re, random.moved(z.im))
                    })
                    .collect(),
            ),
        }
    }
}

struct Case {
    name: &'static str,
    x0: f64,
    delta: f64,
    max_terms: usize,
    samples: Samples,
}

impl Case {
    /// The 40 sets of moved samples.
    fn all_moves(&self) -> Vec<Samples> {
        let of_seed = |seed| {
            let mut random = SplitMix64(seed);
            (0..MOVES)
                .map(|_| self.samples.moved(&mut random))
                .collect::<Vec<_>>()
        };
        SEEDS.into_iter().flat_map(of_seed).collect()
    }
}

/// The number of terms and the residual of a fit; 0 and infinite for an error.
fn fit(case: &Case, samples: &Samples, eps: f64, max_terms: usize, variant: &str) -> (usize, f64) {
    macro_rules! fit {
        ($version:ident, $scalar:ty, $samples:expr, $variant:ident) => {{
            let grid = $version::Grid {
                x0: case.x0,
                delta: case.delta,
            };
            let variant = $version::EspiraVariant::$variant;
            let mut solver =
                $version::Espira::<$scalar>::new($samples.len(), max_terms, variant).unwrap();
            match solver.fit($samples, grid, eps) {
                Ok(sum) => (sum.as_ref().len(), solver.last_fit().unwrap().residual),
                Err(_) => (0, f64::INFINITY),
            }
        }};
    }
    macro_rules! dispatch {
        ($scalar:ty, $samples:expr) => {
            match variant {
                "I" => fit!(candidate, $scalar, $samples, I),
                "FastI" => fit!(candidate, $scalar, $samples, FastI),
                "II" => fit!(candidate, $scalar, $samples, II),
                "FastII" => fit!(candidate, $scalar, $samples, FastII),
                _ => fit!(baseline, $scalar, $samples, FastII),
            }
        };
    }
    match samples {
        Samples::Real(v) => dispatch!(f64, v),
        Samples::Complex(v) => dispatch!(C64, v),
    }
}

fn real(
    name: &'static str,
    x0: f64,
    delta: f64,
    n: usize,
    max_terms: usize,
    f: impl Fn(f64) -> f64,
) -> Case {
    let samples = Samples::Real((0..n).map(|k| f(x0 + k as f64 * delta)).collect());
    Case {
        name,
        x0,
        delta,
        max_terms,
        samples,
    }
}

fn complex(
    name: &'static str,
    x0: f64,
    delta: f64,
    n: usize,
    max_terms: usize,
    f: impl Fn(f64) -> C64,
) -> Case {
    let samples = Samples::Complex((0..n).map(|k| f(x0 + k as f64 * delta)).collect());
    Case {
        name,
        x0,
        delta,
        max_terms,
        samples,
    }
}

fn dirichlet(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        (101.0 * PI * x).sin() / (101.0 * (PI * x).sin())
    }
}

fn sinc(x: f64) -> f64 {
    if x == 0.0 { 1.0 } else { x.sin() / x }
}

fn hankel(x: f64) -> C64 {
    C64::new(libm::j0(1.0 + x), libm::y0(1.0 + x))
}

/// The functions of the first two tables of `Espira`.
#[rustfmt::skip]
fn cases_of_the_tables() -> Vec<Case> {
    vec![
        real("1/(1+x)", 0.0, 1.0 / 120.0, 120, 12, |x| 1.0 / (1.0 + x)),
        real("J0(100 pi x)", 0.0, 1.0 / 1030.0, 1030, 48, |x| libm::j0(100.0 * PI * x)),
        real("sinc", 0.0, 1.0 / 16.0, 1024, 48, sinc),
        real("x^2 exp(-x^2/2)", 0.0, 20.0 / 256.0, 256, 32, |x| x * x * (-x * x / 2.0).exp()),
        complex("H0(1+x)", 0.0, 1.0 / 16.0, 1024, 32, hankel),
        complex("complex Gaussian", 0.0, 12.0 / 256.0, 256, 32, |x| {
            C64::from_polar((-(x - 4.0) * (x - 4.0) / 2.0).exp(), 1.3 * x)
        }),
        real("Dirichlet kernel", 0.0, 1.0 / 2000.0, 2000, 60, dirichlet),
    ]
}

/// The functions of the table of the ratios of the residual to `eps`.
#[rustfmt::skip]
fn cases_of_the_ratios() -> Vec<Case> {
    vec![
        real("sinc", 0.0, 1.0 / 16.0, 1024, 48, sinc),
        real("1/(1+x)", 0.0, 1.0 / 120.0, 120, 48, |x| 1.0 / (1.0 + x)),
        real("J0(100 pi x)", 0.0, 1.0 / 1030.0, 1030, 48, |x| libm::j0(100.0 * PI * x)),
        real("x^2 exp(-x^2/2)", 0.0, 20.0 / 256.0, 256, 48, |x| x * x * (-x * x / 2.0).exp()),
        real("exp(-x^2/2)", -4.0, 12.0 / 256.0, 256, 48, |x| (-x * x / 2.0).exp()),
        real("exp(-x^2/2) cos(1.3 x)", -4.0, 12.0 / 256.0, 256, 48, |x| {
            (-x * x / 2.0).exp() * (1.3 * x).cos()
        }),
        complex("exp(-x^2/2 + 1.3 i x)", -4.0, 12.0 / 256.0, 256, 48, |x| {
            C64::from_polar((-x * x / 2.0).exp(), 1.3 * x)
        }),
        complex("H0(1+x)", 0.0, 1.0 / 16.0, 1024, 48, hankel),
        real("Dirichlet kernel", 0.0, 1.0 / 2000.0, 2000, 60, dirichlet),
    ]
}

/// The smallest and the largest value and the median, for an even number of
/// values the mean of the two in the middle.
fn quantiles(mut values: Vec<f64>) -> [f64; 3] {
    values.sort_by(f64::total_cmp);
    let half = values.len() / 2;
    let median = 0.5 * (values[(values.len() - 1) / 2] + values[half]);
    [values[0], median, values[values.len() - 1]]
}

fn row_of_the_tables(case: &Case, variant: &str) -> String {
    let moves = case.all_moves();
    let fits: Vec<_> = moves
        .iter()
        .map(|samples| fit(case, samples, 1e-10, case.max_terms, variant))
        .collect();
    let [fewest, _, most] = quantiles(fits.iter().map(|fit| fit.0 as f64).collect());
    let [low, median, high] = quantiles(fits.iter().map(|fit| fit.1).collect());
    let mut row = format!(
        "| {} | `{variant}` | {fewest} to {most} | {median:.1e} ({low:.1e} to {high:.1e}) |",
        case.name
    );
    let residuals: Vec<Vec<f64>> = moves
        .iter()
        .map(|samples| {
            (1..=case.max_terms)
                .map(|max_terms| fit(case, samples, 1e-17, max_terms, variant).1)
                .collect()
        })
        .collect();
    for target in TARGETS {
        let needed: Vec<f64> = residuals
            .iter()
            .filter_map(|r| r.iter().position(|&r| r <= target))
            .map(|at| at as f64 + 1.0)
            .collect();
        row += &if needed.is_empty() {
            " 0 |".to_string()
        } else {
            let [low, _, high] = quantiles(needed.clone());
            format!(" {} ({low} to {high}) |", needed.len())
        };
    }
    row
}

fn row_of_the_ratios(case: &Case, variant: &str) -> String {
    // 20 values in every decade from 1e-4 to 1e-10.
    let eps: Vec<f64> = (80..=200).map(|i| 10f64.powf(-i as f64 / 20.0)).collect();
    let largest = |samples: &Samples| {
        eps.iter()
            .map(|&eps| fit(case, samples, eps, case.max_terms, variant).1 / eps)
            .fold(0.0, f64::max)
    };
    let ratios = case.all_moves().iter().map(largest).collect::<Vec<_>>();
    let [first, second] = [0, 1].map(|i| quantiles(ratios[i * MOVES..][..MOVES].to_vec())[1]);
    let [low, median, high] = quantiles(ratios);
    format!(
        "| {} | `{variant}` | {low:.2} | {median:.2} | {high:.2} | {first:.2} | {second:.2} |",
        case.name
    )
}

/// The rows for all cases and variants, each computed in a thread.
fn print_rows(cases: &[Case], row: fn(&Case, &str) -> String) {
    std::thread::scope(|scope| {
        let mut rows = Vec::new();
        for case in cases {
            for variant in VARIANTS {
                rows.push(scope.spawn(move || row(case, variant)));
            }
        }
        for row in rows {
            println!("{}", row.join().unwrap());
        }
    });
}

fn main() {
    println!("| f(x) | variant | terms | residual | 1e-4 | 1e-8 | 1e-12 |");
    println!("|---|---|---|---|---|---|---|");
    print_rows(&cases_of_the_tables(), row_of_the_tables);
    println!("\n| f(x) | variant | smallest | median | largest | median, seed 1 | median, seed 2 |");
    println!("|---|---|---|---|---|---|---|");
    print_rows(&cases_of_the_ratios(), row_of_the_ratios);
}
