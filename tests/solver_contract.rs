//! The solver contract: the rules that every solver of sampled data keeps,
//! whichever method it uses to find the Prony roots.
//!
//! Each rule is stated once, against the trait [`Contract`], and runs for
//! every solver and every scalar. It names no solver and needs no tolerance
//! of one. What holds for one solver only, and the accuracy of the fits, is
//! tested in `fit.rs` and `espira.rs`.
//!
//! A new solver implements [`Contract`] and gets a line in
//! `for_all_solvers!`.

use std::fmt::Debug;

use mxpfit::{
    Complex, Error, Espira, EspiraFitInfo, EspiraVariant, Esprit, EspritFitInfo, ExponentialSum,
    FastEsprit, FastEspritFitInfo, Grid, Parameter, Real, Stage,
};

#[macro_use]
mod common;
use common::{
    DELTA, N, Random, Sample, X0, assert_residual_is, assert_weights_are_scaled_by_a_power_of_two,
    eps, far_right, grid, known_samples, non_finite_samples, real_modes, relative_error_on_grid,
    scaled,
};

/// The sum of a fit of samples of the type `T`.
type Sum<T> = ExponentialSum<Complex<Real<T>>>;

/// The two entry points of a solver.
#[derive(Clone, Copy, Debug)]
enum Entry {
    Fit,
    FitUnchecked,
}

const ENTRIES: [Entry; 2] = [Entry::Fit, Entry::FitUnchecked];

/// What the report of a fit says whichever solver made it.
#[derive(Debug, PartialEq)]
struct Report {
    capped: bool,
    split_roots: usize,
    residual: f64,
}

/// A solver as the rules see it.
trait Contract<T: Sample>: Sized {
    /// The report of a fit. The rules compare whole reports, and read what is
    /// in [`Report`].
    type Info: Copy + Debug + PartialEq;

    /// The solver for `n_samples` samples and at most `max_terms` Prony roots.
    /// A Hankel matrix has `n_samples / 2` rows.
    fn create(n_samples: usize, max_terms: usize) -> Self;

    /// Dimensions that are valid, of a solver whose storage has more bytes than
    /// an allocation can have, each with the error of the constructor.
    fn errors_of_too_large_dimensions() -> Vec<(String, Option<Error>)>;

    /// The `eps` of the solver that asks for `accuracy` relative to the size
    /// of samples that were multiplied by `scale`.
    fn eps_of(accuracy: f64, scale: f64) -> Real<T>;

    fn call(
        &mut self,
        entry: Entry,
        samples: &[T],
        grid: Grid<Real<T>>,
        eps: Real<T>,
    ) -> Result<Sum<T>, Error>;

    fn info(&self) -> Option<Self::Info>;

    fn report(info: &Self::Info) -> Report;
}

/// The members of [`Contract`] that forward to the methods and the report of
/// `$solver`, which is the implementing type itself or its field `$field`.
macro_rules! forward {
    ($solver:ident, $info:ident $(, $field:tt)?) => {
        type Info = $info;

        fn call(
            &mut self,
            entry: Entry,
            samples: &[T],
            grid: Grid<Real<T>>,
            eps: Real<T>,
        ) -> Result<Sum<T>, Error> {
            let fit = match entry {
                Entry::Fit => $solver::fit,
                Entry::FitUnchecked => $solver::fit_unchecked,
            };
            fit(&mut (*self)$(.$field)?, samples, grid, eps)
        }

        fn info(&self) -> Option<$info> {
            self$(.$field)?.last_fit().copied()
        }

        fn report(info: &$info) -> Report {
            Report {
                capped: info.capped,
                split_roots: info.split_roots,
                residual: info.residual,
            }
        }
    };
}

/// Dimensions `(n_samples, window_len, max_terms)` that satisfy the
/// inequality of the solvers with a Hankel matrix, and need too large a
/// storage.
const TOO_LARGE_WITH_A_WINDOW: [(usize, usize, usize); 4] = [
    (usize::MAX, 1, 1),
    (usize::MAX, usize::MAX / 2 + 1, 1),
    (usize::MAX, usize::MAX / 2 + 1, usize::MAX / 2 + 1),
    (usize::MAX / 2, usize::MAX / 4, 3),
];

impl<T: Sample> Contract<T> for FastEsprit<T> {
    forward!(FastEsprit, FastEspritFitInfo);

    fn create(n_samples: usize, max_terms: usize) -> Self {
        Self::new(n_samples, n_samples / 2, max_terms).unwrap()
    }

    fn errors_of_too_large_dimensions() -> Vec<(String, Option<Error>)> {
        TOO_LARGE_WITH_A_WINDOW
            .map(|(n, rows, max_terms)| {
                let error = Self::new(n, rows, max_terms).err();
                (format!("{n}, {rows}, {max_terms}"), error)
            })
            .to_vec()
    }

    fn eps_of(accuracy: f64, _scale: f64) -> Real<T> {
        T::real_of(accuracy)
    }
}

impl<T: Sample> Contract<T> for Esprit<T> {
    forward!(Esprit, EspritFitInfo);

    fn create(n_samples: usize, max_terms: usize) -> Self {
        Self::new(n_samples, n_samples / 2, max_terms).unwrap()
    }

    fn errors_of_too_large_dimensions() -> Vec<(String, Option<Error>)> {
        TOO_LARGE_WITH_A_WINDOW
            .map(|(n, rows, max_terms)| {
                let error = Self::new(n, rows, max_terms).err();
                (format!("{n}, {rows}, {max_terms}"), error)
            })
            .to_vec()
    }

    /// The accuracy of the plain method is absolute.
    fn eps_of(accuracy: f64, scale: f64) -> Real<T> {
        T::real_of(accuracy * scale)
    }
}

/// `Espira` with the variant ESPIRA-I.
struct EspiraI<T: Sample>(Espira<T>);

/// `Espira` with the variant ESPIRA-II.
struct EspiraII<T: Sample>(Espira<T>);

/// `Espira` with the variant ESPIRA-I and the faster selection.
struct EspiraFastI<T: Sample>(Espira<T>);

/// `Espira` with the variant ESPIRA-II and the faster selection.
struct EspiraFastII<T: Sample>(Espira<T>);

macro_rules! impl_contract_for_espira {
    ($($solver:ident: $variant:expr),*) => {$(
        impl<T: Sample> Contract<T> for $solver<T> {
            forward!(Espira, EspiraFitInfo, 0);

            fn create(n_samples: usize, max_terms: usize) -> Self {
                Self(Espira::new(n_samples, max_terms, $variant).unwrap())
            }

            fn errors_of_too_large_dimensions() -> Vec<(String, Option<Error>)> {
                // A square matrix of the order `max_terms` has fewer bytes
                // than an allocation can have; the bound is on the sum of the
                // buffers.
                let one_matrix =
                    (0.9 * (isize::MAX as f64 / size_of::<T>() as f64).sqrt()) as usize;
                [
                    (usize::MAX, 1),
                    (usize::MAX, usize::MAX / 2 - 1),
                    (usize::MAX / 2, usize::MAX / 4 - 1),
                    (2 * one_matrix + 2, one_matrix),
                ]
                .map(|(n, max_terms)| {
 let error = Espira::<T>::new(n, max_terms, $variant).err();
 (format!("{n}, {max_terms}"), error)
 })
                .to_vec()
            }

            fn eps_of(accuracy: f64, _scale: f64) -> Real<T> {
                T::real_of(accuracy)
            }
        }
    )*};
}
impl_contract_for_espira!(
    EspiraI: EspiraVariant::I,
    EspiraII: EspiraVariant::II,
    EspiraFastI: EspiraVariant::FastI,
    EspiraFastII: EspiraVariant::FastII
);

/// Instantiates a rule for one solver and the four scalars.
macro_rules! rule_for_solver {
    ($rule:ident, $module:ident, $solver:ident) => {
        mod $module {
            use super::super::{Complex, $rule, $solver};

            #[test]
            fn f32() {
                $rule::<f32, $solver<f32>>();
            }
            #[test]
            fn c32() {
                $rule::<Complex<f32>, $solver<Complex<f32>>>();
            }
            #[test]
            fn f64() {
                $rule::<f64, $solver<f64>>();
            }
            #[test]
            fn c64() {
                $rule::<Complex<f64>, $solver<Complex<f64>>>();
            }
        }
    };
}

/// Instantiates the rules for every solver.
macro_rules! for_all_solvers {
    ($($rule:ident),* $(,)?) => {$(
        mod $rule {
            rule_for_solver!($rule, fast_esprit, FastEsprit);
            rule_for_solver!($rule, esprit, Esprit);
            rule_for_solver!($rule, espira_i, EspiraI);
            rule_for_solver!($rule, espira_ii, EspiraII);
            rule_for_solver!($rule, espira_fast_i, EspiraFastI);
            rule_for_solver!($rule, espira_fast_ii, EspiraFastII);
        }
    )*};
}

for_all_solvers!(
    dimensions_whose_storage_is_too_large_are_rejected,
    samples_of_another_length_are_rejected,
    an_invalid_accuracy_or_grid_is_rejected,
    a_non_finite_sample_is_rejected_with_its_index,
    fit_unchecked_skips_only_the_scan_of_the_samples,
    fit_unchecked_ends_in_a_breakdown_on_non_finite_samples,
    weights_that_are_not_finite_are_a_breakdown,
    the_solver_stays_usable_after_an_error,
    last_fit_reports_the_last_successful_fit,
    the_residual_reported_is_that_of_the_sum_returned,
    the_empty_sum_is_reported,
    a_power_of_two_in_the_samples_changes_only_the_weights_and_those_exactly,
);

/// The constructor returns an error of its own and does not panic.
fn dimensions_whose_storage_is_too_large_are_rejected<T: Sample, S: Contract<T>>() {
    let errors = S::errors_of_too_large_dimensions();
    assert!(!errors.is_empty());
    for (dimensions, error) in errors {
        assert_eq!(error, Some(Error::StorageTooLarge), "{dimensions}");
    }
}

fn samples_of_another_length_are_rejected<T: Sample, S: Contract<T>>() {
    let mut samples = known_samples::<T>();
    samples.push(T::of(1.0, 0.0));
    let accuracy = S::eps_of(eps::<T>(), 1.0);
    let mut solver = S::create(N, 6);
    for entry in ENTRIES {
        for found in [0, N - 1, N + 1] {
            assert_eq!(
                solver
                    .call(entry, &samples[..found], grid::<T>(), accuracy)
                    .unwrap_err(),
                Error::LengthMismatch { expected: N, found },
                "{entry:?}"
            );
        }
    }
}

fn an_invalid_accuracy_or_grid_is_rejected<T: Sample, S: Contract<T>>() {
    let samples = known_samples::<T>();
    let accuracy = S::eps_of(eps::<T>(), 1.0);
    let grid_of = |x0: f64, delta: f64| Grid {
        x0: T::real_of(x0),
        delta: T::real_of(delta),
    };
    let mut solver = S::create(N, 6);
    for entry in ENTRIES {
        for bad in [0.0, -0.0, -1.0e-3, f64::NAN, f64::INFINITY, -f64::INFINITY] {
            assert_eq!(
                solver
                    .call(entry, &samples, grid::<T>(), T::real_of(bad))
                    .unwrap_err(),
                Error::InvalidParameter(Parameter::Eps),
                "{entry:?}: eps = {bad}"
            );
            assert_eq!(
                solver
                    .call(entry, &samples, grid_of(X0, bad), accuracy)
                    .unwrap_err(),
                Error::InvalidParameter(Parameter::Delta),
                "{entry:?}: delta = {bad}"
            );
        }
        for bad in [f64::NAN, f64::INFINITY, -f64::INFINITY] {
            assert_eq!(
                solver
                    .call(entry, &samples, grid_of(bad, DELTA), accuracy)
                    .unwrap_err(),
                Error::InvalidParameter(Parameter::X0),
                "{entry:?}: x0 = {bad}"
            );
        }
        // A negative first point is a point like any other.
        solver
            .call(entry, &samples, grid_of(-1.0, DELTA), accuracy)
            .unwrap();
    }
}

/// Also with an accuracy for which a solver may return the empty sum without
/// a look at the samples.
fn a_non_finite_sample_is_rejected_with_its_index<T: Sample, S: Contract<T>>() {
    let mut solver = S::create(N, 6);
    for (samples, index) in non_finite_samples::<T>() {
        for accuracy in [eps::<T>(), 1.5, 1.0e30] {
            assert_eq!(
                solver
                    .call(Entry::Fit, &samples, grid::<T>(), S::eps_of(accuracy, 1.0))
                    .unwrap_err(),
                Error::NonFinite { index },
                "eps = {accuracy}"
            );
        }
    }
}

/// On valid input the two entry points give the same sum, to the bit. That
/// the checks of the length and of the parameters are those of `fit` is
/// tested by the rules for them.
fn fit_unchecked_skips_only_the_scan_of_the_samples<T: Sample, S: Contract<T>>() {
    let samples = known_samples::<T>();
    let accuracy = S::eps_of(eps::<T>(), 1.0);
    let mut solver = S::create(N, 6);
    let mut fit = |entry| {
        let sum = solver.call(entry, &samples, grid::<T>(), accuracy).unwrap();
        (sum, solver.info().unwrap())
    };
    assert_eq!(fit(Entry::FitUnchecked), fit(Entry::Fit));
}

/// No panic, the call returns, and what it returns is not a sum: also with an
/// accuracy for which the fit of finite samples is the empty sum.
fn fit_unchecked_ends_in_a_breakdown_on_non_finite_samples<T: Sample, S: Contract<T>>() {
    let known = known_samples::<T>();
    let mut all_bad: Vec<Vec<T>> = non_finite_samples::<T>()
        .into_iter()
        .map(|(samples, _)| samples)
        .collect();
    all_bad.push(vec![T::of(f64::NAN, f64::NAN); N]);
    let breakdown = Error::NumericalBreakdown {
        stage: Stage::PronyRoots,
    };
    // A solver without a fit that succeeded.
    let mut fresh = S::create(N, 6);
    let mut solver = S::create(N, 6);
    for (which, samples) in all_bad.iter().enumerate() {
        let accuracy = S::eps_of(eps::<T>(), 1.0);
        assert_eq!(
            fresh
                .call(Entry::FitUnchecked, samples, grid::<T>(), accuracy)
                .unwrap_err(),
            breakdown,
            "samples {which}, fresh solver"
        );
        assert_eq!(fresh.info(), None, "samples {which}, fresh solver");
        for accuracy in [eps::<T>(), 1.0, 1.5, 1.0e30] {
            let what = format!("samples {which}, eps = {accuracy}");
            let accuracy = S::eps_of(accuracy, 1.0);
            // A fit that succeeded, so that `last_fit` is seen to be reset.
            solver
                .call(Entry::Fit, &known, grid::<T>(), accuracy)
                .unwrap();
            assert_eq!(
                solver
                    .call(Entry::FitUnchecked, samples, grid::<T>(), accuracy)
                    .unwrap_err(),
                breakdown,
                "{what}"
            );
            assert_eq!(solver.info(), None, "{what}");
        }
    }
}

fn weights_that_are_not_finite_are_a_breakdown<T: Sample, S: Contract<T>>() {
    let samples = known_samples::<T>();
    let mut solver = S::create(N, 6);
    for entry in ENTRIES {
        assert_eq!(
            solver
                .call(
                    entry,
                    &samples,
                    far_right::<T>(),
                    S::eps_of(eps::<T>(), 1.0)
                )
                .unwrap_err(),
            Error::NumericalBreakdown {
                stage: Stage::Weights
            },
            "{entry:?}"
        );
    }
}

/// One failure after the other, then the same fit again.
fn the_solver_stays_usable_after_an_error<T: Sample, S: Contract<T>>() {
    let samples = known_samples::<T>();
    let accuracy = S::eps_of(eps::<T>(), 1.0);
    let mut bad = samples.clone();
    bad[N / 2] = T::of(f64::NAN, 0.0);
    let mut solver = S::create(N, 6);
    let fit = |solver: &mut S| {
        let sum = solver
            .call(Entry::Fit, &samples, grid::<T>(), accuracy)
            .unwrap();
        (sum, solver.info())
    };
    let reference = fit(&mut solver);

    for entry in ENTRIES {
        for (samples, grid) in [
            (&bad[..], grid::<T>()),
            (&samples[..3], grid::<T>()),
            (&samples[..], far_right::<T>()),
        ] {
            solver.call(entry, samples, grid, accuracy).unwrap_err();
        }
        assert_eq!(fit(&mut solver), reference, "{entry:?}");
    }

    // A fit of other samples in between changes nothing either.
    let other: Vec<T> = Random(5).vector(N);
    solver
        .call(Entry::Fit, &other, grid::<T>(), accuracy)
        .unwrap();
    assert_eq!(fit(&mut solver), reference);
}

/// `None` before the first fit and after a failed call, whatever the failure.
fn last_fit_reports_the_last_successful_fit<T: Sample, S: Contract<T>>() {
    let samples = known_samples::<T>();
    let mut bad = samples.clone();
    bad[0] = T::of(f64::INFINITY, 0.0);
    let accuracy = S::eps_of(eps::<T>(), 1.0);
    let zero = T::real_of(0.0);
    let mut solver = S::create(N, 6);
    assert_eq!(solver.info(), None);

    solver
        .call(Entry::Fit, &samples, grid::<T>(), accuracy)
        .unwrap();
    let info = solver.info().unwrap();
    let report = S::report(&info);
    assert_eq!((report.capped, report.split_roots), (false, 0), "{info:?}");

    let failures = [
        (&samples[1..], grid::<T>(), accuracy),
        (&bad[..], grid::<T>(), accuracy),
        (&samples[..], far_right::<T>(), accuracy),
        (&samples[..], grid::<T>(), zero),
        (
            &samples[..],
            Grid {
                delta: zero,
                ..grid::<T>()
            },
            accuracy,
        ),
        (
            &samples[..],
            Grid {
                x0: T::real_of(f64::NAN),
                ..grid::<T>()
            },
            accuracy,
        ),
    ];
    for entry in ENTRIES {
        for (which, &(failing, failing_grid, failing_eps)) in failures.iter().enumerate() {
            let what = format!("{entry:?}, failure {which}");
            for entry_after in ENTRIES {
                solver
                    .call(entry, failing, failing_grid, failing_eps)
                    .expect_err(&what);
                assert_eq!(solver.info(), None, "{what}");
                solver
                    .call(entry_after, &samples, grid::<T>(), accuracy)
                    .unwrap();
                assert_eq!(solver.info(), Some(info), "{what}, then {entry_after:?}");
            }
        }
    }
}

/// The residual is relative to the largest sample, as evaluated in double
/// precision: for a fit, for a miss, which has fewer terms than the samples,
/// and whatever the size of the samples.
fn the_residual_reported_is_that_of_the_sum_returned<T: Sample, S: Contract<T>>() {
    for (max_terms, scale) in [(6, 1.0), (6, 3.0e10), (1, 1.0), (1, 3.0e10)] {
        let samples = scaled(&known_samples::<T>(), scale);
        let mut solver = S::create(N, max_terms);

        let sum = solver
            .call(
                Entry::Fit,
                &samples,
                grid::<T>(),
                S::eps_of(eps::<T>(), scale),
            )
            .unwrap();

        let info = solver.info().unwrap();
        let residual = S::report(&info).residual;
        let error = relative_error_on_grid(&T::widen(sum), &samples, X0, DELTA);
        assert_residual_is::<T>(residual, error, &format!("{scale:e}: {info:?}"));
        assert_eq!(residual > 0.01, max_terms == 1, "{scale:e}: {info:?}");
    }
}

/// The empty sum fits samples that are all zero, and misses others by all of
/// them. The accuracy from which on it is returned depends on the solver;
/// 1e30 is above that of each.
fn the_empty_sum_is_reported<T: Sample, S: Contract<T>>() {
    let zeros = vec![T::of(0.0, 0.0); N];
    let known = known_samples::<T>();
    let mut solver = S::create(N, 6);
    for entry in ENTRIES {
        for (samples, accuracy, residual) in [
            (&zeros, eps::<T>(), 0.0),
            (&zeros, 1.0, 0.0),
            (&zeros, 1.0e30, 0.0),
            (&known, 1.0e30, 1.0),
        ] {
            let sum = solver
                .call(entry, samples, grid::<T>(), S::eps_of(accuracy, 1.0))
                .unwrap();

            assert_eq!(T::widen(sum).len(), 0, "{entry:?}, eps = {accuracy}");
            assert_eq!(
                S::report(&solver.info().unwrap()),
                Report {
                    capped: false,
                    split_roots: 0,
                    residual
                },
                "{entry:?}, eps = {accuracy}"
            );
        }
    }
}

/// The samples are scaled by a power of two before the fit and the weights
/// are scaled back, both exactly: samples times `2^p` have the exponents of
/// the samples themselves, bit for bit, `2^p` times their weights, and the
/// same report. The largest powers take the squares of the samples out of
/// the range of the scalar.
///
/// The product with `2^p` is exact unless it is subnormal. A component of a
/// weight that is subnormal is the exact product rounded, up to one smallest
/// subnormal number.
fn a_power_of_two_in_the_samples_changes_only_the_weights_and_those_exactly<
    T: Sample,
    S: Contract<T>,
>() {
    let powers: &[i32] = if T::SINGLE {
        &[1, -1, 30, -30, 100, -100]
    } else {
        &[1, -1, 100, -100, 400, -400, 600, -600]
    };
    let negative_root = real_modes::<T>(&[(2.0, 0.9, std::f64::consts::PI), (1.0, 0.5, 0.0)], 64);
    for (samples, fewest_terms) in [(known_samples::<T>(), 3), (negative_root, 2)] {
        let mut solver = S::create(samples.len(), 6);
        let mut fit = |scale: f64| {
            let sum = solver
                .call(
                    Entry::Fit,
                    &scaled(&samples, scale),
                    grid::<T>(),
                    S::eps_of(eps::<T>(), scale),
                )
                .unwrap();
            (T::widen(sum), solver.info().unwrap())
        };
        let (base, base_info) = fit(1.0);
        assert!(base.len() >= fewest_terms, "{base:?}");
        for &p in powers {
            let (fitted, info) = fit(2.0f64.powi(p));

            assert_eq!(fitted.exponents, base.exponents, "2^{p}");
            assert_weights_are_scaled_by_a_power_of_two::<T>(&fitted, &base, p);
            assert_eq!(info, base_info, "2^{p}");
        }
    }
}
