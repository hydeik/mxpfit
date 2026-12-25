//! The fits against the end-to-end fixtures of the oracle, and the tests of
//! the fits that need the allocation counter of the test binary.
//!
//! The comparison follows the end-to-end rule of ADR 0001, in two tiers:
//!
//! 1. every fixture: the port has the number of terms of the oracle, and
//!    its fit error against the stored samples (the largest modulus of a
//!    residual) is at most [`FIT_ERROR_FACTOR`] times the fit error of the
//!    sum of the oracle, computed here from the same fixture; in the fits of
//!    [`is_analytic`] the fit error of the oracle counts as at least
//!    [`FIT_ERROR_FLOOR`] times `eps`;
//! 2. the fixtures in which the oracle is reproducible: in addition the
//!    values of the two sums on the sampling grid differ by at most
//!    `0.1 eps`.
//!
//! Which fixture is held to the second tier is decided by [`tier`].

use num_complex::Complex;
use serde_json::Value;

use crate::allocations;
use crate::fixtures::{self, Fixture};
use crate::scalar::Real;
use crate::test_support::{C64, Random, TestScalar};
use crate::{Esprit, ExponentialSum, FastEsprit, Grid, WeightsSolve};

/// Tier 1: the bound on the fit error of the port, in units of the fit
/// error of the oracle.
const FIT_ERROR_FACTOR: f64 = 10.0;

/// Tier 1, fits of [`is_analytic`]: the least the fit error of the oracle
/// counts as, in units of the accuracy `eps` of the fit.
const FIT_ERROR_FLOOR: f64 = 100.0;

/// Tier 2: the bound on the difference of the two sums on the grid, in
/// units of the accuracy `eps` of the fit.
const VALUE_FACTOR: f64 = 0.1;

/// The tier a fit is held to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tier {
    /// The number of terms and the fit error.
    FitError,
    /// The number of terms, the fit error and the values on the grid.
    Values,
}

/// The method of a fit of a fixture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Method {
    Esprit,
    FastEsprit,
}

/// What the comparison of the fits needs of a scalar beyond [`TestScalar`]:
/// generic code cannot name the sum of a fit as a sum of scalars.
trait FitScalar: TestScalar {
    /// The sum of a fit, widened.
    fn widen(sum: &ExponentialSum<Complex<Real<Self>>>) -> Wide;
}

macro_rules! impl_fit_scalar {
    ($real:ty) => {
        impl FitScalar for $real {
            fn widen(sum: &ExponentialSum<Complex<$real>>) -> Wide {
                Wide::of(sum)
            }
        }

        impl FitScalar for Complex<$real> {
            fn widen(sum: &ExponentialSum<Complex<$real>>) -> Wide {
                Wide::of(sum)
            }
        }
    };
}

impl_fit_scalar!(f32);
impl_fit_scalar!(f64);

/// The accuracy the tests of the allocations ask of a fit.
fn accuracy<T: TestScalar>() -> f64 {
    if T::EPSILON > 1.0e-10 {
        1.0e-4
    } else {
        1.0e-10
    }
}

/// A complex number of a fixture, rounded to the precision of the scalar
/// `T`.
fn round<T: TestScalar>(z: C64) -> C64 {
    if T::EPSILON > 1.0e-10 {
        Complex::new(z.re as f32 as f64, z.im as f32 as f64)
    } else {
        z
    }
}

/// An exponential sum in double precision, evaluated by the definition.
#[derive(Clone, Debug)]
struct Wide {
    exponents: Vec<C64>,
    weights: Vec<C64>,
}

impl Wide {
    fn of<T: TestScalar>(sum: &ExponentialSum<T>) -> Self {
        let view = sum.as_ref();
        Self {
            exponents: view.exponents().iter().map(|a| a.to_c64()).collect(),
            weights: view.weights().iter().map(|w| w.to_c64()).collect(),
        }
    }

    /// The sum the oracle stored under `output`, in the precision of `T`.
    fn of_fixture<T: FitScalar>(output: &Value) -> Self {
        let read = |key: &str| -> Vec<C64> {
            output[key]
                .as_array()
                .unwrap()
                .iter()
                .map(|z| round::<T>(fixtures::complex(z).unwrap()))
                .collect()
        };
        let sum = Self {
            exponents: read("exponents"),
            weights: read("weights"),
        };
        assert_eq!(output["n_terms"].as_u64(), Some(sum.len() as u64));
        sum
    }

    fn len(&self) -> usize {
        self.exponents.len()
    }

    /// The values on the grid `x0 + k delta`, `k = 0, ..., n - 1`.
    fn on_grid(&self, n: usize, x0: f64, delta: f64) -> Vec<C64> {
        (0..n)
            .map(|k| {
                let x = x0 + k as f64 * delta;
                let mut value = C64::new(0.0, 0.0);
                for (a, w) in self.exponents.iter().zip(&self.weights) {
                    value += w * (-a * x).exp();
                }
                value
            })
            .collect()
    }
}

/// The largest modulus of a difference of two sequences.
fn max_difference(a: &[C64], b: &[C64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).norm())
        .fold(0.0, f64::max)
}

/// What the comparison of one fit with the oracle measured.
#[derive(Clone, Debug)]
struct Comparison {
    name: String,
    method: Method,
    tier: Tier,
    eps: f64,
    /// Fit error of the port and of the oracle against the stored samples.
    fit_error: f64,
    oracle_fit_error: f64,
    /// What the fit error of the port is held against in the first tier.
    reference_fit_error: f64,
    n_terms: usize,
    oracle_n_terms: usize,
    /// The largest difference of the two sums on the grid.
    value_difference: f64,
}

/// The inputs of the fit of a fixture.
struct Input<T: FitScalar> {
    n: usize,
    window_len: usize,
    max_terms: usize,
    x0: f64,
    delta: f64,
    eps: f64,
    samples: Vec<T>,
    start_vector: Option<Vec<T>>,
}

impl<T: FitScalar> Input<T> {
    fn of(fixture: &Fixture) -> Self {
        let input = &fixture.input;
        let vector = |key: &str| -> Option<Vec<T>> {
            input[key]
                .as_array()
                .map(|values| values.iter().map(T::from_fixture).collect())
        };
        let integer = |key: &str| input[key].as_u64().unwrap() as usize;
        let real = |key: &str| fixtures::real(&input[key]).unwrap();
        Self {
            n: integer("N"),
            window_len: integer("L"),
            max_terms: integer("M"),
            x0: real("x0"),
            delta: real("delta"),
            eps: real("eps"),
            samples: vector("samples").unwrap(),
            start_vector: vector("lanczos_start_vector"),
        }
    }

    fn grid(&self) -> Grid<Real<T>> {
        Grid {
            x0: T::real_from_f64(self.x0),
            delta: T::real_from_f64(self.delta),
        }
    }

    /// The fit of the port by `method`, with the starting vector of the
    /// oracle injected through the public method.
    fn fit(&self, method: Method) -> Wide {
        let eps = T::real_from_f64(self.eps);
        let sum = match method {
            Method::Esprit => Esprit::<T>::new(self.n, self.window_len, self.max_terms)
                .unwrap()
                .fit(&self.samples, self.grid(), eps),
            Method::FastEsprit => {
                let mut solver =
                    FastEsprit::<T>::new(self.n, self.window_len, self.max_terms).unwrap();
                solver
                    .set_start_vector(self.start_vector.as_ref().unwrap())
                    .unwrap();
                solver.fit(&self.samples, self.grid(), eps)
            }
        };
        T::widen(&sum.unwrap())
    }

    fn compare(&self, fixture: &Fixture, method: Method, oracle: &Wide) -> Comparison {
        let name = format!("{}_{}", fixture.case, fixture.scalar);
        let tier = tier(&fixture.case, &fixture.scalar, method);
        let samples: Vec<C64> = self.samples.iter().map(|x| x.to_c64()).collect();
        let port = self.fit(method);
        let port_values = port.on_grid(self.n, self.x0, self.delta);
        let oracle_values = oracle.on_grid(self.n, self.x0, self.delta);
        let oracle_fit_error = max_difference(&oracle_values, &samples);
        let reference_fit_error = if is_analytic(&fixture.case, method) {
            oracle_fit_error.max(FIT_ERROR_FLOOR * self.eps)
        } else {
            oracle_fit_error
        };
        Comparison {
            name,
            method,
            tier,
            eps: self.eps,
            fit_error: max_difference(&port_values, &samples),
            oracle_fit_error,
            reference_fit_error,
            n_terms: port.len(),
            oracle_n_terms: oracle.len(),
            value_difference: max_difference(&port_values, &oracle_values),
        }
    }
}

/// Runs the fits of the fixture `name` and compares them with the oracle.
fn compare_fixture<T: FitScalar>(fixture: &Fixture) -> Vec<Comparison> {
    let input = Input::<T>::of(fixture);
    let output = &fixture.output;
    if fixture.case.starts_with("esprit_noisy_") {
        // Example 2: both methods on the same samples.
        vec![
            input.compare(
                fixture,
                Method::Esprit,
                &Wide::of_fixture::<T>(&output["esprit"]),
            ),
            input.compare(
                fixture,
                Method::FastEsprit,
                &Wide::of_fixture::<T>(&output["fast_esprit"]),
            ),
        ]
    } else {
        let method = if fixture.case.starts_with("esprit_") {
            Method::Esprit
        } else {
            Method::FastEsprit
        };
        vec![input.compare(fixture, method, &Wide::of_fixture::<T>(output))]
    }
}

/// The comparisons of every end-to-end fixture of a fit, or `None` when the
/// fixtures are absent.
fn compare_all() -> Option<Vec<Comparison>> {
    let names = fixtures::manifest()?;
    let mut comparisons = Vec::new();
    for name in names {
        let is_fit =
            name.starts_with("end_to_end/fast_esprit_") || name.starts_with("end_to_end/esprit_");
        if !is_fit {
            continue;
        }
        let fixture = fixtures::load(&name).unwrap();
        comparisons.extend(match fixture.scalar.as_str() {
            "f32" => compare_fixture::<f32>(&fixture),
            "c32" => compare_fixture::<Complex<f32>>(&fixture),
            "f64" => compare_fixture::<f64>(&fixture),
            "c64" => compare_fixture::<Complex<f64>>(&fixture),
            other => panic!("unknown scalar {other}"),
        });
    }
    Some(comparisons)
}

/// Whether the fit is one of the fast method on the samples of an analytic
/// function (`fast_esprit_sinc_*`, `fast_esprit_gaussian`).
///
/// In these the Lanczos bidiagonalization stops on its tolerance and the
/// last terms of the fit are at the level of the accuracy. The conjugate
/// gradient iteration for the weights then stops, on its tolerance `eps`,
/// after one step or after two, by a margin that is within rounding: after
/// two the fit error is below `eps`, after one it is up to some `100 eps`.
/// The oracle is in the same position (its fit error is `0.59 eps` for
/// `fast_esprit_sinc_n2048_f64`, `9.9 eps` for `fast_esprit_sinc_n1024_f64`
/// and `75 eps` for `fast_esprit_gaussian_f64`), so its fit error is no
/// reference below that level.
fn is_analytic(case: &str, method: Method) -> bool {
    method == Method::FastEsprit
        && (case.starts_with("fast_esprit_sinc_") || case == "fast_esprit_gaussian")
}

/// The tier the fit of the fixture `case` in the scalar `scalar` is held to.
///
/// The second tier holds every fit in double precision except those of
/// [`is_analytic`], in which two runs of the oracle itself differ by more
/// than `0.1 eps`. In single precision the accuracies of the fixtures are at
/// the rounding level of the samples or below it, and no fit is reproducible
/// to `0.1 eps`.
fn tier(case: &str, scalar: &str, method: Method) -> Tier {
    let double = scalar == "f64" || scalar == "c64";
    let analytic = is_analytic(case, method);
    if double && !analytic {
        Tier::Values
    } else {
        Tier::FitError
    }
}

#[test]
fn the_fits_agree_with_every_end_to_end_fixture_of_the_oracle() {
    let Some(comparisons) = compare_all() else {
        return;
    };

    let mut worst_ratio = 0.0f64;
    let mut worst_difference = 0.0f64;
    let (mut esprit, mut fast_esprit, mut second_tier) = (0, 0, 0);
    for c in &comparisons {
        let what = format!("{} ({:?})", c.name, c.method);
        match c.method {
            Method::Esprit => esprit += 1,
            Method::FastEsprit => fast_esprit += 1,
        }

        // Tier 1
        assert_eq!(c.n_terms, c.oracle_n_terms, "{what}: number of terms");
        let ratio = c.fit_error / c.reference_fit_error;
        worst_ratio = worst_ratio.max(ratio);
        assert!(
            c.fit_error <= FIT_ERROR_FACTOR * c.reference_fit_error,
            "{what}: fit error {:e}, that of the oracle {:e}, {ratio} times the reference",
            c.fit_error,
            c.oracle_fit_error
        );

        // Tier 2
        if c.tier == Tier::Values {
            second_tier += 1;
            let difference = c.value_difference / c.eps;
            worst_difference = worst_difference.max(difference);
            assert!(
                c.value_difference <= VALUE_FACTOR * c.eps,
                "{what}: the sums differ by {difference} eps on the grid"
            );
        }
    }
    eprintln!(
        "largest fit error: {worst_ratio:.3} times its reference; \
         largest difference of the values in the second tier: {worst_difference:.2e} eps"
    );
    // Every fixture of a fit was compared: 24 fits by ESPRIT and 36 by fast
    // ESPRIT, 12 of either in the second tier.
    assert_eq!((esprit, fast_esprit, second_tier), (24, 36, 24));
}

/// Samples of a sum of three exponentials (see `tests/fit.rs`), with noise
/// of the given size from a linear congruential generator.
fn noisy_samples<T: FitScalar>(n: usize, noise: f64) -> Vec<T> {
    let terms = [
        (C64::new(0.02, 0.4), C64::new(1.0, 0.5)),
        (C64::new(0.07, -1.3), C64::new(-0.7, 0.2)),
        (C64::new(0.004, 2.1), C64::new(0.3, -0.4)),
    ];
    let mut generator = Random(42);
    let mut random = move || generator.real();
    (0..n)
        .map(|k| {
            let mut value = C64::new(noise * random(), noise * random());
            for (a, w) in terms {
                value += w * (-a * k as f64).exp();
                // The conjugate term as well: a real function when the
                // imaginary part is dropped.
                value += w.conj() * (-a.conj() * k as f64).exp();
            }
            T::from_c64(value)
        })
        .collect()
}

/// What a repeated fit allocates: the two vectors of the sum it returns.
///
/// This is asserted of the storage of the solver, which is reused whatever
/// the size of a fit, and of small fits only. In a larger fit the products
/// of matrices inside the decompositions of faer (the eigenvalue solve, the
/// singular value decompositions) allocate packing buffers of their own,
/// from a size that depends on the platform: measured on arm64 with faer
/// 0.24.4, from a Lanczos rank of about 30.
///
/// The fits of the test stay below that size on every platform. Their
/// Lanczos rank and their number of Prony roots are at most
/// [`SMALL_FIT`], so the matrices of the decompositions have at most that
/// order, and faer multiplies matrices with `m n k <= 16^3` by a kernel
/// that allocates nothing, on x86_64 as on arm64. A product with a single
/// vector, whatever its length, does not allocate either. Their weights
/// come from the iteration, accepted at its first step: the dense solve
/// factors a matrix with a row for every sample and does allocate. With the
/// samples moved by one unit in the last place the fits stayed the same in
/// these respects in 500 trials each.
const ALLOCATIONS_OF_A_SUM: usize = 2;

/// The largest Lanczos rank and maximum number of terms of the fits whose
/// allocations are counted; see [`ALLOCATIONS_OF_A_SUM`].
const SMALL_FIT: usize = 12;

fn repeated_fits_allocate_nothing_beyond_the_returned_sum<T: FitScalar>() {
    let n = 256;
    let grid = Grid {
        x0: T::real_from_f64(0.25),
        delta: T::real_from_f64(0.5),
    };
    let eps = T::real_from_f64(accuracy::<T>());
    let clean = noisy_samples::<T>(n, 0.0);
    let noisy = noisy_samples::<T>(n, 1.0e-3);

    // (samples, max_terms): a fit that reaches its accuracy, and one that
    // is capped, so that the Lanczos subspace is truncated.
    for (samples, max_terms, capped) in [(&clean, 12, false), (&noisy, 6, true)] {
        let mut solver = FastEsprit::<T>::new(n, n / 2, max_terms).unwrap();
        let first = solver.fit(samples, grid, eps).unwrap();
        assert!(T::widen(&first).len() > 0);
        assert_eq!(solver.last_fit().unwrap().capped, capped);
        // The premises of the count: a small fit, without the dense solve.
        let info = *solver.last_fit().unwrap();
        assert!(max_terms <= SMALL_FIT && info.lanczos_rank <= SMALL_FIT);
        assert_eq!(
            info.weights_solve,
            WeightsSolve::Iterative { iterations: 0 },
            "{}, max_terms = {max_terms}",
            T::TAG
        );

        for _ in 0..2 {
            let mut sum = None;
            let allocations = allocations::count(|| sum = Some(solver.fit(samples, grid, eps)));
            assert_eq!(sum.unwrap().unwrap(), first);
            assert_eq!(
                allocations,
                ALLOCATIONS_OF_A_SUM,
                "{}, max_terms = {max_terms}",
                T::TAG
            );
        }
        let allocations = allocations::count(|| {
            let _ = std::hint::black_box(solver.fit_unchecked(samples, grid, eps));
        });
        assert_eq!(allocations, ALLOCATIONS_OF_A_SUM);
        // A failed fit allocates nothing at all.
        let allocations = allocations::count(|| {
            let _ = std::hint::black_box(solver.fit(&samples[1..], grid, eps));
        });
        assert_eq!(allocations, 0);
    }
}

/// The same for a fit whose bidiagonalization is restarted from the row
/// space of the Hankel matrix (ADR 0005): two modes in a window of two
/// rows, which only a restarted fit gets right.
fn a_fit_restarted_in_the_row_space_allocates_nothing_beyond_the_returned_sum<T: FitScalar>() {
    let (n, window_len) = (64, 2);
    let grid = Grid {
        x0: T::real_from_f64(0.0),
        delta: T::real_from_f64(1.0),
    };
    let eps = T::real_from_f64(accuracy::<T>());
    let wide: Vec<C64> = (0..n)
        .map(|k| C64::new(0.5f64.powi(k) + 0.9f64.powi(k), 0.0))
        .collect();
    let samples: Vec<T> = wide.iter().map(|&x| T::from_c64(x)).collect();
    let mut solver = FastEsprit::<T>::new(n as usize, window_len, window_len).unwrap();
    let first = solver.fit(&samples, grid, eps).unwrap();
    // The premises of the count: the fit was restarted, and its weights
    // come from the iteration.
    let error = max_difference(&T::widen(&first).on_grid(n as usize, 0.0, 1.0), &wide);
    assert!(error <= 100.0 * accuracy::<T>(), "{}: {error:e}", T::TAG);
    let info = *solver.last_fit().unwrap();
    assert!(
        matches!(info.weights_solve, WeightsSolve::Iterative { .. }),
        "{}: {info:?}",
        T::TAG
    );

    for _ in 0..2 {
        let mut sum = None;
        let allocations = allocations::count(|| sum = Some(solver.fit(&samples, grid, eps)));
        assert_eq!(sum.unwrap().unwrap(), first);
        assert_eq!(allocations, ALLOCATIONS_OF_A_SUM, "{}", T::TAG);
    }
}

/// The same for the fits of real samples that solve for the weights again
/// after a miss (ADR 0007): the fit with the negative real root put back is
/// taken in one case and refused in the other.
fn a_fit_after_a_miss_allocates_nothing_beyond_the_returned_sum<T: FitScalar>() {
    let n = 128;
    let grid = Grid {
        x0: T::real_from_f64(0.0),
        delta: T::real_from_f64(1.0),
    };
    let eps = T::real_from_f64(accuracy::<T>());
    let samples: Vec<T> = (0..n)
        .map(|k| {
            let k = f64::from(k);
            let value = 0.95f64.powf(k)
                + 0.5 * 0.97f64.powf(k) * (0.3 * k).cos()
                + 0.7 * 0.6f64.powf(k)
                + 0.3 * (std::f64::consts::PI * k).cos();
            T::from_c64(C64::new(value, 0.0))
        })
        .collect();
    for (max_terms, split_roots) in [(10, 1), (3, 0)] {
        let mut solver = FastEsprit::<T>::new(n as usize, 64, max_terms).unwrap();
        let first = solver.fit(&samples, grid, eps).unwrap();
        // The premises of the count.
        let info = *solver.last_fit().unwrap();
        assert_eq!(info.split_roots, split_roots, "{}", T::TAG);
        assert!(
            info.lanczos_rank <= SMALL_FIT
                && matches!(info.weights_solve, WeightsSolve::Iterative { .. }),
            "{}: {info:?}",
            T::TAG
        );

        for _ in 0..3 {
            let mut sum = None;
            let allocations = allocations::count(|| sum = Some(solver.fit(&samples, grid, eps)));
            assert_eq!(sum.unwrap().unwrap(), first);
            assert_eq!(
                allocations,
                ALLOCATIONS_OF_A_SUM,
                "{}, max_terms = {max_terms}",
                T::TAG
            );
        }
    }
}

#[test]
fn a_fit_after_a_miss_allocates_nothing_beyond_the_returned_sum_f32() {
    a_fit_after_a_miss_allocates_nothing_beyond_the_returned_sum::<f32>();
}

#[test]
fn a_fit_after_a_miss_allocates_nothing_beyond_the_returned_sum_f64() {
    a_fit_after_a_miss_allocates_nothing_beyond_the_returned_sum::<f64>();
}

#[test]
fn a_fit_restarted_in_the_row_space_allocates_nothing_beyond_the_returned_sum_f32() {
    a_fit_restarted_in_the_row_space_allocates_nothing_beyond_the_returned_sum::<f32>();
}

#[test]
fn a_fit_restarted_in_the_row_space_allocates_nothing_beyond_the_returned_sum_c32() {
    a_fit_restarted_in_the_row_space_allocates_nothing_beyond_the_returned_sum::<Complex<f32>>();
}

#[test]
fn a_fit_restarted_in_the_row_space_allocates_nothing_beyond_the_returned_sum_f64() {
    a_fit_restarted_in_the_row_space_allocates_nothing_beyond_the_returned_sum::<f64>();
}

#[test]
fn a_fit_restarted_in_the_row_space_allocates_nothing_beyond_the_returned_sum_c64() {
    a_fit_restarted_in_the_row_space_allocates_nothing_beyond_the_returned_sum::<Complex<f64>>();
}

#[test]
fn repeated_fits_allocate_nothing_beyond_the_returned_sum_f32() {
    repeated_fits_allocate_nothing_beyond_the_returned_sum::<f32>();
}

#[test]
fn repeated_fits_allocate_nothing_beyond_the_returned_sum_c32() {
    repeated_fits_allocate_nothing_beyond_the_returned_sum::<Complex<f32>>();
}

#[test]
fn repeated_fits_allocate_nothing_beyond_the_returned_sum_f64() {
    repeated_fits_allocate_nothing_beyond_the_returned_sum::<f64>();
}

#[test]
fn repeated_fits_allocate_nothing_beyond_the_returned_sum_c64() {
    repeated_fits_allocate_nothing_beyond_the_returned_sum::<Complex<f64>>();
}
