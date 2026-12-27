//! The ESPIRA methods next to the fast ESPRIT method, on samples without and
//! with noise.
//!
//! ```text
//! cargo run --release --example espira
//! ```
//!
//! It prints the tables of the documentation of [`Espira`], in Markdown. All
//! fits are in double precision, and [`FastEsprit`] has the window length
//! $N / 2$. The noise has a fixed seed. The times are those of a fit alone,
//! without the creation of the solver; they depend on the machine, and the
//! last digits of the errors depend on the platform.

use std::error::Error;
use std::f64::consts::PI;
use std::fmt::Display;
use std::time::{Duration, Instant};

use mxpfit::{Complex, Espira, EspiraVariant, ExponentialSum, FastEsprit, Grid, Scalar};

type C64 = Complex<f64>;

/// The solvers that are compared.
#[derive(Clone, Copy)]
enum Method {
    FastEsprit,
    Espira(EspiraVariant),
}

const METHODS: [(&str, Method); 3] = [
    ("`FastEsprit`", Method::FastEsprit),
    ("ESPIRA-I", Method::Espira(EspiraVariant::I)),
    ("ESPIRA-II", Method::Espira(EspiraVariant::II)),
];

/// One fit, and what its solver reports.
struct Fit {
    sum: ExponentialSum<C64>,
    residual: f64,
    /// `None` for `FastEsprit`, which has no approximant.
    approximant_error: Option<f64>,
    milliseconds: f64,
}

/// Fits `samples` with at most `max_terms` Prony roots. The time is the median
/// of at least `repetitions` fits by one solver, and of more when a fit is
/// short.
fn fit<T: Scalar<Real = f64>>(
    method: Method,
    samples: &[T],
    grid: Grid<f64>,
    eps: f64,
    max_terms: usize,
    repetitions: usize,
) -> Result<Fit, mxpfit::Error> {
    let n = samples.len();
    match method {
        Method::FastEsprit => {
            let mut solver = FastEsprit::<T>::new(n, n / 2, max_terms)?;
            let (sum, milliseconds) = timed(repetitions, || solver.fit(samples, grid, eps))?;
            let info = solver.last_fit().expect("the fit succeeded");
            Ok(Fit {
                sum,
                residual: info.residual,
                approximant_error: None,
                milliseconds,
            })
        }
        Method::Espira(variant) => {
            let mut solver = Espira::<T>::new(n, max_terms, variant)?;
            let (sum, milliseconds) = timed(repetitions, || solver.fit(samples, grid, eps))?;
            let info = solver.last_fit().expect("the fit succeeded");
            Ok(Fit {
                sum,
                residual: info.residual,
                approximant_error: Some(info.approximant_error),
                milliseconds,
            })
        }
    }
}

/// The last result of `run` and the median of its times in milliseconds. With
/// more than one repetition it goes on for a tenth of a second.
fn timed<R, E>(repetitions: usize, mut run: impl FnMut() -> Result<R, E>) -> Result<(R, f64), E> {
    let begin = Instant::now();
    let mut times = Vec::new();
    loop {
        let start = Instant::now();
        let result = run()?;
        times.push(start.elapsed().as_secs_f64() * 1e3);
        let enough = repetitions == 1 || begin.elapsed() > Duration::from_millis(100);
        if times.len() >= repetitions && enough {
            return Ok((result, median(&mut times)));
        }
    }
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let half = values.len() / 2;
    if values.len() % 2 == 1 {
        values[half]
    } else {
        0.5 * (values[half - 1] + values[half])
    }
}

/// An approximant error for a table.
fn optional(value: Option<f64>) -> String {
    value.map_or("-".to_string(), |value| format!("{value:.1e}"))
}

/// Prints a row of a Markdown table.
fn row(cells: &[&dyn Display]) {
    let cells: Vec<String> = cells.iter().map(|cell| cell.to_string()).collect();
    println!("| {} |", cells.join(" | "));
}

/// Prints the head of a Markdown table.
fn head(cells: &[&str]) {
    println!("\n| {} |", cells.join(" | "));
    println!("|{}", "---|".repeat(cells.len()));
}

/// The samples of a function.
enum Samples {
    Real(Vec<f64>),
    Complex(Vec<C64>),
}

/// A function on a grid that starts at zero.
struct Case {
    name: &'static str,
    grid: Grid<f64>,
    samples: Samples,
    max_terms: usize,
}

impl Case {
    fn real(
        name: &'static str,
        n: usize,
        delta: f64,
        max_terms: usize,
        f: impl Fn(f64) -> f64,
    ) -> Self {
        Self {
            name,
            grid: Grid { x0: 0.0, delta },
            samples: Samples::Real((0..n).map(|k| f(k as f64 * delta)).collect()),
            max_terms,
        }
    }

    fn complex(
        name: &'static str,
        n: usize,
        delta: f64,
        max_terms: usize,
        f: impl Fn(f64) -> C64,
    ) -> Self {
        Self {
            name,
            grid: Grid { x0: 0.0, delta },
            samples: Samples::Complex((0..n).map(|k| f(k as f64 * delta)).collect()),
            max_terms,
        }
    }

    fn fit(
        &self,
        method: Method,
        eps: f64,
        max_terms: usize,
        repetitions: usize,
    ) -> Result<Fit, mxpfit::Error> {
        match &self.samples {
            Samples::Real(samples) => fit(method, samples, self.grid, eps, max_terms, repetitions),
            Samples::Complex(samples) => {
                fit(method, samples, self.grid, eps, max_terms, repetitions)
            }
        }
    }
}

/// The functions that are sampled without noise.
fn cases() -> Vec<Case> {
    vec![
        Case::real("$1 / (1 + x)$", 120, 1.0 / 120.0, 12, |x| 1.0 / (1.0 + x)),
        Case::real("$J_0(100 \\pi x)$", 1030, 1.0 / 1030.0, 48, |x| {
            libm::j0(100.0 * PI * x)
        }),
        Case::real("$\\sin(x) / x$", 1024, 1.0 / 16.0, 48, |x| {
            if x == 0.0 { 1.0 } else { x.sin() / x }
        }),
        Case::real("$x^2 e^{-x^2/2}$", 256, 20.0 / 256.0, 32, |x| {
            x * x * (-x * x / 2.0).exp()
        }),
        Case::complex("$H_0^{(1)}(1 + x)$", 1024, 1.0 / 16.0, 32, |x| {
            C64::new(libm::j0(1.0 + x), libm::y0(1.0 + x))
        }),
        Case::complex("$e^{-(x - 4)^2/2 + 1.3 i x}$", 256, 12.0 / 256.0, 32, |x| {
            C64::from_polar((-(x - 4.0) * (x - 4.0) / 2.0).exp(), 1.3 * x)
        }),
        Case::real(
            "$\\sin(101 \\pi x) / (101 \\sin(\\pi x))$",
            2000,
            1.0 / 2000.0,
            60,
            |x| {
                if x == 0.0 {
                    1.0
                } else {
                    (101.0 * PI * x).sin() / (101.0 * (PI * x).sin())
                }
            },
        ),
    ]
}

/// The fits of the functions with one `eps`.
fn without_noise(cases: &[Case]) -> Result<(), Box<dyn Error>> {
    let eps = 1e-10;
    println!("Samples without noise, `eps = {eps:e}`:");
    head(&[
        "$f(x)$",
        "$N$",
        "solver",
        "terms",
        "residual",
        "approximant error",
        "time (ms)",
    ]);
    for case in cases {
        let n = match &case.samples {
            Samples::Real(samples) => samples.len(),
            Samples::Complex(samples) => samples.len(),
        };
        for (name, method) in METHODS {
            let fit = case.fit(method, eps, case.max_terms, 5)?;
            row(&[
                &case.name,
                &n,
                &name,
                &fit.sum.as_ref().len(),
                &format!("{:.1e}", fit.residual),
                &optional(fit.approximant_error),
                &format!("{:.3}", fit.milliseconds),
            ]);
        }
    }
    Ok(())
}

/// The smallest maximum number of terms with which a fit reaches a residual.
/// `eps` is below the rounding errors, so that `FastEsprit` is limited by the
/// maximum alone; `Espira` raises it to 100 times the machine epsilon.
fn fewest_terms(cases: &[Case]) -> Result<(), Box<dyn Error>> {
    let (eps, targets) = (1e-17, [1e-4, 1e-8, 1e-12]);
    println!("\nThe smallest `max_terms` with a residual of at most `r`, `eps = {eps:e}`:");
    head(&["$f(x)$", "`r`", "`FastEsprit`", "ESPIRA-I", "ESPIRA-II"]);
    for case in cases {
        let mut columns = Vec::new();
        for (_, method) in METHODS {
            let mut residuals = Vec::new();
            for max_terms in 1..=case.max_terms {
                residuals.push(case.fit(method, eps, max_terms, 1)?.residual);
            }
            columns.push(targets.map(|target| {
                let found = residuals.iter().position(|&residual| residual <= target);
                found.map_or("-".to_string(), |i| (i + 1).to_string())
            }));
        }
        for (i, target) in targets.iter().enumerate() {
            row(&[
                &case.name,
                &format!("{target:.0e}"),
                &columns[0][i],
                &columns[1][i],
                &columns[2][i],
            ]);
        }
    }
    Ok(())
}

/// The uniform generator SplitMix64.
struct SplitMix64(u64);

impl SplitMix64 {
    /// The next number in `[0, 1)`.
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    }

    /// The next number of a standard normal distribution, by the transform of
    /// Box and Muller.
    fn normal(&mut self) -> f64 {
        let radius = (-2.0 * (1.0 - self.uniform()).ln()).sqrt();
        radius * (2.0 * PI * self.uniform()).cos()
    }
}

/// The largest distance of a root in `roots` to the nearest Prony root of
/// `sum`, on a grid of spacing one.
fn root_error(sum: &ExponentialSum<C64>, roots: &[C64]) -> f64 {
    let distance = |root: &C64| {
        let terms = sum.as_ref().terms();
        terms
            .map(|(a, _)| ((-a).exp() - root).norm())
            .fold(f64::INFINITY, f64::min)
    };
    roots.iter().map(distance).fold(0.0, f64::max)
}

/// A sum of real modes `a rho^k cos(phi k)`, each given as `(rho, phi, a)`. A
/// mode has the Prony roots `rho exp(+-i phi)`, which are one for `phi = 0`.
struct Signal {
    name: &'static str,
    modes: &'static [(f64, f64, f64)],
}

const SIGNALS: [Signal; 2] = [
    Signal {
        name: "four pairs",
        modes: &[
            (0.998, 0.21, 1.0),
            (0.999, 0.25, 0.7),
            (0.995, 1.1, 1.5),
            (1.0, 2.4, 0.4),
        ],
    },
    Signal {
        name: "one real, two pairs",
        modes: &[(0.95, 0.0, 1.0), (0.99, 0.4, 1.0), (1.0, 1.3, 0.6)],
    },
];

/// Fits of sums with known Prony roots in normal noise, with `eps` above and
/// below the noise.
fn with_noise() -> Result<(), Box<dyn Error>> {
    let (n, noise, draws, max_terms) = (1024, 1e-3, 20, 40);
    println!(
        "\nReal samples with normal noise of the standard deviation {noise:e}, relative to the \
         largest sample, $N = {n}$, `max_terms = {max_terms}`, medians of {draws} draws:"
    );
    head(&[
        "Prony roots",
        "`eps`",
        "solver",
        "terms",
        "residual",
        "approximant error",
        "error without noise",
        "error of the roots",
        "time (ms)",
    ]);
    let grid = Grid {
        x0: 0.0,
        delta: 1.0,
    };
    for Signal { name, modes } in SIGNALS {
        let roots: Vec<C64> = modes
            .iter()
            .flat_map(|&(rho, phi, _)| [C64::from_polar(rho, phi), C64::from_polar(rho, -phi)])
            .collect();
        let clean: Vec<f64> = (0..n)
            .map(|k| {
                let k = k as f64;
                let term = |&(rho, phi, a): &(f64, f64, f64)| a * rho.powf(k) * (phi * k).cos();
                modes.iter().map(term).sum()
            })
            .collect();
        let largest = clean.iter().map(|x| x.abs()).fold(0.0, f64::max);
        for eps in [1e-2, 1e-5] {
            for (solver, method) in METHODS {
                // Every solver gets the same draws.
                let mut random = SplitMix64(2021);
                let mut columns: [Vec<f64>; 6] = Default::default();
                for _ in 0..draws {
                    let samples: Vec<f64> = clean
                        .iter()
                        .map(|x| x + noise * largest * random.normal())
                        .collect();
                    let fit = fit(method, &samples, grid, eps, max_terms, 1)?;
                    let sum = fit.sum.as_ref();
                    let error = clean
                        .iter()
                        .enumerate()
                        .map(|(k, x)| (sum.eval(k as f64) - x).norm())
                        .fold(0.0, f64::max);
                    let values = [
                        sum.len() as f64,
                        fit.residual,
                        fit.approximant_error.unwrap_or(f64::NAN),
                        error / largest,
                        root_error(&fit.sum, &roots),
                        fit.milliseconds,
                    ];
                    for (column, value) in columns.iter_mut().zip(values) {
                        column.push(value);
                    }
                }
                let [terms, residual, approximant_error, error, roots, time] =
                    columns.map(|mut column| median(&mut column));
                row(&[
                    &name,
                    &format!("{eps:.0e}"),
                    &solver,
                    &terms,
                    &format!("{residual:.1e}"),
                    &optional(Some(approximant_error).filter(|error| !error.is_nan())),
                    &format!("{error:.1e}"),
                    &format!("{roots:.1e}"),
                    &format!("{time:.3}"),
                ]);
            }
        }
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let cases = cases();
    without_noise(&cases)?;
    fewest_terms(&cases)?;
    with_noise()
}
