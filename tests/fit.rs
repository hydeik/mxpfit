//! The fits `FastEsprit`, `fast_esprit` and `Esprit`, used as a downstream
//! crate uses them. Nothing here depends on the oracle: the inputs are
//! generated in the tests and the results are checked against what is known
//! about them.

use mxpfit::{
    Complex, Error, Esprit, ExponentialSum, FastEsprit, FitInfo, Grid, Parameter, Real, Stage,
    WeightsSolve, fast_esprit,
};

type C64 = Complex<f64>;

/// The solvers are `Send` for the four scalars; checked when the test is
/// compiled.
const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<FastEsprit<f32>>();
    assert_send::<FastEsprit<Complex<f32>>>();
    assert_send::<FastEsprit<f64>>();
    assert_send::<FastEsprit<Complex<f64>>>();
    assert_send::<Esprit<f32>>();
    assert_send::<Esprit<Complex<f32>>>();
    assert_send::<Esprit<f64>>();
    assert_send::<Esprit<Complex<f64>>>();
    assert_send::<FitInfo>();
};

/// An exponential sum in double precision, evaluated by the definition.
#[derive(Clone, Debug)]
struct Wide {
    exponents: Vec<C64>,
    weights: Vec<C64>,
}

impl Wide {
    fn of_terms(terms: &[(C64, C64)]) -> Self {
        Self {
            exponents: terms.iter().map(|term| term.0).collect(),
            weights: terms.iter().map(|term| term.1).collect(),
        }
    }

    fn len(&self) -> usize {
        self.exponents.len()
    }

    fn at(&self, x: f64) -> C64 {
        let mut value = C64::new(0.0, 0.0);
        for (a, w) in self.exponents.iter().zip(&self.weights) {
            value += w * (-a * x).exp();
        }
        value
    }

    /// The largest modulus of `samples[k] - f(x0 + k delta)`.
    fn max_error(&self, samples: &[C64], x0: f64, delta: f64) -> f64 {
        samples
            .iter()
            .enumerate()
            .map(|(k, sample)| (self.at(x0 + k as f64 * delta) - sample).norm())
            .fold(0.0, f64::max)
    }
}

#[macro_use]
mod common;
use common::{Literal, Random};

/// What the tests of the fits need of a scalar beyond [`Literal`]: generic
/// code cannot name the sum of a fit as a sum of scalars.
trait Sample: Literal {
    const COMPLEX: bool = !Self::IS_REAL_SCALAR;
    const SINGLE: bool = Self::EPSILON > 1.0e-10;
    fn widen(sum: ExponentialSum<Complex<Real<Self>>>) -> Wide;
}

macro_rules! impl_sample {
    ($($real:ty),*) => {$(
        impl Sample for $real {
            fn widen(sum: ExponentialSum<Complex<$real>>) -> Wide {
                widen(sum)
            }
        }

        impl Sample for Complex<$real> {
            fn widen(sum: ExponentialSum<Complex<$real>>) -> Wide {
                widen(sum)
            }
        }
    )*};
}
impl_sample!(f32, f64);

fn widen<T: Sample>(sum: ExponentialSum<T>) -> Wide {
    let (exponents, weights) = sum.into_parts();
    Wide {
        exponents: exponents.into_iter().map(T::to_c64).collect(),
        weights: weights.into_iter().map(T::to_c64).collect(),
    }
}

for_all_scalars!(
    fast_esprit_recovers_known_exponents_and_weights,
    esprit_recovers_known_exponents_and_weights,
    the_one_shot_function_is_a_fit_with_half_the_samples_as_window,
    dimensions_out_of_range_are_rejected,
    dimensions_whose_storage_is_too_large_are_rejected,
    the_storage_is_bounded_as_a_sum,
    samples_of_another_length_are_rejected,
    an_invalid_accuracy_or_grid_is_rejected,
    a_non_finite_sample_is_rejected_with_its_index,
    fit_unchecked_skips_only_the_scan_of_the_samples,
    fit_unchecked_ends_in_a_breakdown_on_non_finite_samples,
    fit_unchecked_ends_in_a_breakdown_on_non_finite_samples_for_an_accuracy_of_one_or_more,
    a_result_that_is_not_finite_is_a_breakdown,
    an_invalid_starting_vector_is_rejected,
    a_starting_vector_of_the_caller_is_used,
    a_starting_vector_in_the_null_space_of_the_hankel_matrix_gives_the_empty_sum,
    the_solver_stays_usable_after_an_error,
    last_fit_reports_the_last_successful_fit,
    the_residual_reported_is_that_of_the_sum_returned,
    the_residual_of_the_empty_sum_is_one_unless_the_samples_are_all_zero,
    an_accuracy_of_one_or_more_gives_the_empty_sum,
    zero_samples_give_the_empty_sum,
    the_default_starting_vector_is_reproducible,
    a_fit_capped_by_the_maximum_number_of_terms_keeps_the_roots_of_the_signal,
    a_negative_real_root_of_real_samples_is_split_by_both_methods,
    constant_samples_are_fitted_when_the_fft_is_zero_padded,
    one_undamped_mode_whose_number_is_the_fft_length_is_fitted,
    constant_samples_in_a_window_of_four_rows_are_fitted,
    a_breakdown_in_the_last_step_the_hankel_matrix_allows_is_fitted,
    fast_esprit_fits_the_terms_with_the_hankel_matrices_esprit_needs,
    a_window_run_through_for_an_accuracy_below_the_rounding_errors_is_fitted,
    the_smallest_hankel_matrix_is_fitted_with_an_accuracy_below_the_rounding_errors,
    samples_with_noise_above_the_accuracy_are_fitted_within_the_noise_by_a_restart,
    fast_esprit_fits_samples_of_every_size,
    a_power_of_two_in_the_samples_changes_only_the_weights_and_those_exactly,
    subnormal_samples_are_fitted,
    esprit_fits_samples_of_every_size,
    a_power_of_two_in_the_samples_and_the_accuracy_changes_only_the_weights_of_esprit,
    the_accuracy_of_esprit_refers_to_the_samples_as_they_are_given,
    a_spurious_negative_real_root_stays_discarded,
    a_negative_real_root_whose_term_grows_is_put_back_by_its_largest_value,
    a_growing_mode_of_a_short_signal_is_kept_by_both_methods,
    a_growing_negative_real_root_of_a_short_signal_is_kept_by_both_methods,
    a_mode_whose_growth_exceeds_the_range_of_the_scalar_is_dropped_without_an_error,
    an_impulse_in_the_first_sample_is_fitted_wherever_the_grid_starts,
    samples_without_a_spectral_matrix_are_an_error,
    weights_that_overflow_when_scaled_back_are_a_breakdown,
    weights_in_the_range_of_the_scalar_are_returned_whatever_the_grid,
    esprit_fits_noisy_undamped_modes_with_a_short_window,
    esprit_fits_the_sinc_function_with_a_short_window,
);

/// The terms `(exponent, weight)` of the sum the recovery tests sample: free
/// of conjugate pairs for a complex scalar; a real term and a conjugate
/// pair, which make a real function, for a real one.
fn known_terms<T: Sample>() -> Vec<(C64, C64)> {
    if T::COMPLEX {
        vec![
            (C64::new(0.02, 0.4), C64::new(1.0, 0.5)),
            (C64::new(0.07, -1.3), C64::new(-0.7, 0.2)),
            (C64::new(0.004, 2.1), C64::new(0.3, -0.4)),
        ]
    } else {
        vec![
            (C64::new(0.1, 0.0), C64::new(2.0, 0.0)),
            (C64::new(0.03, 0.9), C64::new(0.5, -0.25)),
            (C64::new(0.03, -0.9), C64::new(0.5, 0.25)),
        ]
    }
}

const N: usize = 200;
const X0: f64 = 0.5;
const DELTA: f64 = 0.5;

fn grid<T: Sample>() -> Grid<Real<T>> {
    Grid {
        x0: T::real_of(X0),
        delta: T::real_of(DELTA),
    }
}

/// The accuracy the tests ask of a fit.
fn eps<T: Sample>() -> f64 {
    if T::SINGLE { 1.0e-4 } else { 1.0e-10 }
}

/// `N` samples of the sum of [`known_terms`] on the grid of [`grid`].
fn known_samples<T: Sample>() -> Vec<T> {
    let sum = Wide::of_terms(&known_terms::<T>());
    (0..N)
        .map(|k| {
            let value = sum.at(X0 + k as f64 * DELTA);
            T::of(value.re, value.im)
        })
        .collect()
}

fn widened<T: Sample>(samples: &[T]) -> Vec<C64> {
    samples.iter().map(|x| x.to_c64()).collect()
}

/// Every known term has a fitted term next to it, and the fitted terms
/// beyond those have negligible weights.
fn assert_recovered<T: Sample>(fitted: &Wide, what: &str) {
    let known = known_terms::<T>();
    let tolerance = if T::SINGLE { 2.0e-3 } else { 1.0e-8 };
    assert!(fitted.len() >= known.len(), "{what}: {fitted:?}");
    let mut matched = vec![false; fitted.len()];
    for (a, w) in &known {
        let nearest = (0..fitted.len())
            .min_by(|&i, &j| {
                let (di, dj) = (
                    (fitted.exponents[i] - a).norm(),
                    (fitted.exponents[j] - a).norm(),
                );
                di.partial_cmp(&dj).unwrap()
            })
            .unwrap();
        assert!(!matched[nearest], "{what}: {fitted:?}");
        matched[nearest] = true;
        let da = (fitted.exponents[nearest] - a).norm();
        let dw = (fitted.weights[nearest] - w).norm();
        assert!(
            da <= tolerance && dw <= tolerance,
            "{what}: term {a} {w}: off by {da:e} in the exponent and {dw:e} in the weight"
        );
    }
    for (i, matched) in matched.iter().enumerate() {
        assert!(
            *matched || fitted.weights[i].norm() <= tolerance,
            "{what}: spurious term {} {}",
            fitted.exponents[i],
            fitted.weights[i]
        );
    }
}

fn fast_esprit_recovers_known_exponents_and_weights<T: Sample>() {
    let samples = known_samples::<T>();
    let mut solver = FastEsprit::<T>::new(N, N / 2, 6).unwrap();
    assert_eq!(solver.n_samples(), N);

    let sum = solver
        .fit(&samples, grid::<T>(), T::real_of(eps::<T>()))
        .unwrap();

    let fitted = T::widen(sum);
    assert_recovered::<T>(&fitted, "fast ESPRIT");
    let error = fitted.max_error(&widened(&samples), X0, DELTA);
    assert!(error <= 20.0 * eps::<T>(), "error {error:e}");
    let info = solver.last_fit().unwrap();
    assert!(!info.capped);
    assert!((3..=6).contains(&info.lanczos_rank), "{info:?}");
}

fn esprit_recovers_known_exponents_and_weights<T: Sample>() {
    let samples = known_samples::<T>();
    let mut solver = Esprit::<T>::new(N, N / 2, 6).unwrap();
    assert_eq!(solver.n_samples(), N);

    let sum = solver
        .fit(&samples, grid::<T>(), T::real_of(eps::<T>()))
        .unwrap();

    let fitted = T::widen(sum);
    assert_recovered::<T>(&fitted, "ESPRIT");
    // The singular values of the signal are far above the accuracy and
    // those of the rounding errors below it.
    assert_eq!(fitted.len(), 3);
}

fn the_one_shot_function_is_a_fit_with_half_the_samples_as_window<T: Sample>() {
    let samples = known_samples::<T>();
    let accuracy = T::real_of(eps::<T>());

    let sum = fast_esprit(&samples, grid::<T>(), accuracy).unwrap();

    let by_solver = FastEsprit::<T>::new(N, N / 2, N / 2)
        .unwrap()
        .fit(&samples, grid::<T>(), accuracy)
        .unwrap();
    assert_eq!(sum, by_solver);
    assert_recovered::<T>(&T::widen(sum), "fast_esprit");
    // The function is checked like the solver.
    for len in [0, 1] {
        assert_eq!(
            fast_esprit(&samples[..len], grid::<T>(), accuracy).unwrap_err(),
            Error::InvalidDimensions {
                n_samples: len,
                window_len: 0,
                max_terms: 0
            }
        );
    }
    let mut bad = samples.clone();
    bad[7] = T::of(f64::NAN, 0.0);
    assert_eq!(
        fast_esprit(&bad, grid::<T>(), accuracy).unwrap_err(),
        Error::NonFinite { index: 7 }
    );
}

fn dimensions_out_of_range_are_rejected<T: Sample>() {
    // (n_samples, window_len, max_terms)
    let invalid = [
        (10, 5, 0),
        (10, 5, 6),
        (10, 8, 4),
        (10, 3, 4),
        (10, 11, 1),
        (10, 0, 1),
        (0, 0, 0),
        (0, 0, 1),
        // `n_samples - window_len + 1` is not a `usize`.
        (usize::MAX, 0, 1),
        (usize::MAX, 0, 0),
    ];
    for (n_samples, window_len, max_terms) in invalid {
        let expected = Error::InvalidDimensions {
            n_samples,
            window_len,
            max_terms,
        };
        assert_eq!(
            FastEsprit::<T>::new(n_samples, window_len, max_terms).unwrap_err(),
            expected
        );
        assert_eq!(
            Esprit::<T>::new(n_samples, window_len, max_terms).unwrap_err(),
            expected
        );
    }
    for (n_samples, window_len, max_terms) in [(10, 5, 5), (10, 8, 3), (10, 3, 3), (1, 1, 1)] {
        assert!(FastEsprit::<T>::new(n_samples, window_len, max_terms).is_ok());
        assert!(Esprit::<T>::new(n_samples, window_len, max_terms).is_ok());
    }
}

/// Dimensions that satisfy the inequality, of a solver whose storage has more
/// bytes than an allocation can have: an error of its own, not a panic.
fn dimensions_whose_storage_is_too_large_are_rejected<T: Sample>() {
    // (n_samples, window_len, max_terms)
    let too_large = [
        (usize::MAX, 1, 1),
        (usize::MAX, usize::MAX / 2 + 1, 1),
        (usize::MAX, usize::MAX / 2 + 1, usize::MAX / 2 + 1),
        (usize::MAX / 2, usize::MAX / 4, 3),
    ];
    for (n_samples, window_len, max_terms) in too_large {
        assert_eq!(
            FastEsprit::<T>::new(n_samples, window_len, max_terms).unwrap_err(),
            Error::StorageTooLarge
        );
        assert_eq!(
            Esprit::<T>::new(n_samples, window_len, max_terms).unwrap_err(),
            Error::StorageTooLarge
        );
    }
    // The samples would fit in memory; the Hankel matrix of the plain
    // method, with the square of their number of entries, cannot exist.
    // (On a 32-bit target these dimensions are small and valid.)
    #[cfg(target_pointer_width = "64")]
    let (n_samples, window_len) = (usize::MAX >> 23, usize::MAX >> 24);
    #[cfg(not(target_pointer_width = "64"))]
    let (n_samples, window_len) = (usize::MAX >> 1, usize::MAX >> 2);
    assert_eq!(
        Esprit::<T>::new(n_samples, window_len, 1).unwrap_err(),
        Error::StorageTooLarge
    );
}

/// The bound is on the sum of the buffers: a square matrix of the order used
/// here has fewer bytes than an allocation can have, and each solver holds
/// more than one of them.
fn the_storage_is_bounded_as_a_sum<T: Sample>() {
    let order = (0.9 * (isize::MAX as f64 / size_of::<T>() as f64).sqrt()) as usize;
    let one_matrix = order * order * size_of::<T>();
    assert!(one_matrix < isize::MAX as usize && one_matrix > isize::MAX as usize / 2);

    let n_samples = 2 * order - 1;
    // The left and the right Lanczos vectors.
    assert_eq!(
        FastEsprit::<T>::new(n_samples, order, order).unwrap_err(),
        Error::StorageTooLarge
    );
    // The Hankel matrix and its right singular vectors.
    assert_eq!(
        Esprit::<T>::new(n_samples, order, 1).unwrap_err(),
        Error::StorageTooLarge
    );
}

/// Runs `check` on the four entry points of the solvers created for the
/// samples of [`known_samples`].
fn on_every_entry_point<T: Sample>(
    mut check: impl FnMut(&str, &mut dyn FnMut(&[T], Grid<Real<T>>, Real<T>) -> Result<Wide, Error>),
) {
    let mut fast = FastEsprit::<T>::new(N, N / 2, 6).unwrap();
    let mut plain = Esprit::<T>::new(N, N / 2, 6).unwrap();
    check("FastEsprit::fit", &mut |samples, grid, eps| {
        fast.fit(samples, grid, eps).map(T::widen)
    });
    check("FastEsprit::fit_unchecked", &mut |samples, grid, eps| {
        fast.fit_unchecked(samples, grid, eps).map(T::widen)
    });
    check("Esprit::fit", &mut |samples, grid, eps| {
        plain.fit(samples, grid, eps).map(T::widen)
    });
    check("Esprit::fit_unchecked", &mut |samples, grid, eps| {
        plain.fit_unchecked(samples, grid, eps).map(T::widen)
    });
}

fn samples_of_another_length_are_rejected<T: Sample>() {
    let samples = known_samples::<T>();
    let accuracy = T::real_of(eps::<T>());
    on_every_entry_point::<T>(|entry, fit| {
        for found in [0, N - 1] {
            assert_eq!(
                fit(&samples[..found], grid::<T>(), accuracy).unwrap_err(),
                Error::LengthMismatch { expected: N, found },
                "{entry}"
            );
        }
        let mut longer = samples.clone();
        longer.push(T::of(1.0, 0.0));
        assert_eq!(
            fit(&longer, grid::<T>(), accuracy).unwrap_err(),
            Error::LengthMismatch {
                expected: N,
                found: N + 1
            },
            "{entry}"
        );
    });
}

fn an_invalid_accuracy_or_grid_is_rejected<T: Sample>() {
    let samples = known_samples::<T>();
    let accuracy = T::real_of(eps::<T>());
    let not_positive_finite = [0.0, -0.0, -1.0e-3, f64::NAN, f64::INFINITY, -f64::INFINITY];
    on_every_entry_point::<T>(|entry, fit| {
        for bad in not_positive_finite {
            assert_eq!(
                fit(&samples, grid::<T>(), T::real_of(bad)).unwrap_err(),
                Error::InvalidParameter(Parameter::Eps),
                "{entry}: eps = {bad}"
            );
            let bad_delta = Grid {
                x0: T::real_of(X0),
                delta: T::real_of(bad),
            };
            assert_eq!(
                fit(&samples, bad_delta, accuracy).unwrap_err(),
                Error::InvalidParameter(Parameter::Delta),
                "{entry}: delta = {bad}"
            );
        }
        for bad in [f64::NAN, f64::INFINITY, -f64::INFINITY] {
            let bad_x0 = Grid {
                x0: T::real_of(bad),
                delta: T::real_of(DELTA),
            };
            assert_eq!(
                fit(&samples, bad_x0, accuracy).unwrap_err(),
                Error::InvalidParameter(Parameter::X0),
                "{entry}: x0 = {bad}"
            );
        }
        // A negative first point is a point like any other.
        let negative_x0 = Grid {
            x0: T::real_of(-1.0),
            delta: T::real_of(DELTA),
        };
        assert!(fit(&samples, negative_x0, accuracy).is_ok(), "{entry}");
    });
}

/// Samples of [`known_samples`] with values that are not finite, and the
/// index of the first of them.
fn non_finite_samples<T: Sample>() -> Vec<(Vec<T>, usize)> {
    let samples = known_samples::<T>();
    let mut cases = Vec::new();
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for index in [0, 57, N - 1] {
            let mut real_part = samples.clone();
            real_part[index] = T::of(bad, 0.0);
            cases.push((real_part, index));
            if T::COMPLEX {
                let mut imaginary_part = samples.clone();
                imaginary_part[index] = T::of(1.0, bad);
                cases.push((imaginary_part, index));
            }
        }
        let mut two = samples.clone();
        two[150] = T::of(bad, 0.0);
        two[31] = T::of(bad, 0.0);
        cases.push((two, 31));
    }
    cases
}

fn a_non_finite_sample_is_rejected_with_its_index<T: Sample>() {
    let accuracy = T::real_of(eps::<T>());
    let mut fast = FastEsprit::<T>::new(N, N / 2, 6).unwrap();
    let mut plain = Esprit::<T>::new(N, N / 2, 6).unwrap();
    for (samples, index) in non_finite_samples::<T>() {
        let expected = Error::NonFinite { index };

        assert_eq!(
            fast.fit(&samples, grid::<T>(), accuracy).unwrap_err(),
            expected
        );
        assert_eq!(
            plain.fit(&samples, grid::<T>(), accuracy).unwrap_err(),
            expected
        );
    }
}

fn fit_unchecked_skips_only_the_scan_of_the_samples<T: Sample>() {
    let samples = known_samples::<T>();
    let accuracy = T::real_of(eps::<T>());
    let mut fast = FastEsprit::<T>::new(N, N / 2, 6).unwrap();
    let mut plain = Esprit::<T>::new(N, N / 2, 6).unwrap();

    // On valid input the two entry points give the same sum, to the bit.
    assert_eq!(
        fast.fit_unchecked(&samples, grid::<T>(), accuracy).unwrap(),
        fast.fit(&samples, grid::<T>(), accuracy).unwrap()
    );
    assert_eq!(
        plain
            .fit_unchecked(&samples, grid::<T>(), accuracy)
            .unwrap(),
        plain.fit(&samples, grid::<T>(), accuracy).unwrap()
    );
    // The checks of the length and of the parameters are those of `fit`:
    // `samples_of_another_length_are_rejected` and
    // `an_invalid_accuracy_or_grid_is_rejected` run on all entry points.
}

fn fit_unchecked_ends_in_a_breakdown_on_non_finite_samples<T: Sample>() {
    let accuracy = T::real_of(eps::<T>());
    let mut fast = FastEsprit::<T>::new(N, N / 2, 6).unwrap();
    let mut plain = Esprit::<T>::new(N, N / 2, 6).unwrap();
    for (samples, index) in non_finite_samples::<T>() {
        // No panic, the call returns, and what it returns is not a sum.
        let error = fast
            .fit_unchecked(&samples, grid::<T>(), accuracy)
            .unwrap_err();
        assert!(
            matches!(error, Error::NumericalBreakdown { .. }),
            "FastEsprit, index {index}: {error:?}"
        );
        assert_eq!(fast.last_fit(), None);
        let error = plain
            .fit_unchecked(&samples, grid::<T>(), accuracy)
            .unwrap_err();
        assert!(
            matches!(error, Error::NumericalBreakdown { .. }),
            "Esprit, index {index}: {error:?}"
        );
    }
    // Samples that are all NaN.
    let all_nan = vec![T::of(f64::NAN, f64::NAN); N];
    assert!(matches!(
        fast.fit_unchecked(&all_nan, grid::<T>(), accuracy),
        Err(Error::NumericalBreakdown { .. })
    ));
    assert!(matches!(
        plain.fit_unchecked(&all_nan, grid::<T>(), accuracy),
        Err(Error::NumericalBreakdown { .. })
    ));
}

/// With `eps >= 1` the fast method returns the empty sum without computing
/// anything; samples that are not finite are a breakdown there as well.
fn fit_unchecked_ends_in_a_breakdown_on_non_finite_samples_for_an_accuracy_of_one_or_more<
    T: Sample,
>() {
    let mut fast = FastEsprit::<T>::new(N, N / 2, 6).unwrap();
    let mut plain = Esprit::<T>::new(N, N / 2, 6).unwrap();
    let mut all_bad: Vec<Vec<T>> = non_finite_samples::<T>()
        .into_iter()
        .map(|(samples, _)| samples)
        .collect();
    all_bad.push(vec![T::of(f64::NAN, f64::NAN); N]);
    for samples in &all_bad {
        for accuracy in [1.0, 1.5, 1.0e30] {
            let accuracy = T::real_of(accuracy);
            // A fit that succeeded, so that `last_fit` is seen to be reset.
            fast.fit(&known_samples::<T>(), grid::<T>(), accuracy)
                .unwrap();
            assert!(matches!(
                fast.fit_unchecked(samples, grid::<T>(), accuracy),
                Err(Error::NumericalBreakdown { .. })
            ));
            assert_eq!(fast.last_fit(), None);
            assert!(matches!(
                plain.fit_unchecked(samples, grid::<T>(), accuracy),
                Err(Error::NumericalBreakdown { .. })
            ));
        }
    }
}

fn a_result_that_is_not_finite_is_a_breakdown<T: Sample>() {
    let samples = known_samples::<T>();
    let accuracy = T::real_of(eps::<T>());
    // The weights are scaled by exp(x0 a): with a first point far to the
    // right they overflow.
    let far_right = Grid {
        x0: T::real_of(1.0e30),
        delta: T::real_of(DELTA),
    };
    on_every_entry_point::<T>(|entry, fit| {
        assert_eq!(
            fit(&samples, far_right, accuracy).unwrap_err(),
            Error::NumericalBreakdown {
                stage: Stage::Weights
            },
            "{entry}"
        );
    });

    // A Hankel matrix of one column has the right singular vector (1), for
    // which the spectral matrix is 0 / 0.
    let few = &samples[..4];
    let expected = Error::NumericalBreakdown {
        stage: Stage::PronyRoots,
    };
    let mut fast = FastEsprit::<T>::new(4, 4, 1).unwrap();
    assert_eq!(fast.fit(few, grid::<T>(), accuracy).unwrap_err(), expected);
    assert_eq!(fast.last_fit(), None);
    let mut plain = Esprit::<T>::new(4, 4, 1).unwrap();
    assert_eq!(plain.fit(few, grid::<T>(), accuracy).unwrap_err(), expected);
}

fn an_invalid_starting_vector_is_rejected<T: Sample>() {
    let samples = known_samples::<T>();
    let accuracy = T::real_of(eps::<T>());
    let cols = N - N / 2 + 1;
    let mut solver = FastEsprit::<T>::new(N, N / 2, 6).unwrap();
    let reference = solver.fit(&samples, grid::<T>(), accuracy).unwrap();
    let valid: Vec<T> = Random(3).vector(cols);

    for found in [0, cols - 1, cols + 1, N] {
        let vector = vec![T::of(1.0, 0.0); found];
        assert_eq!(
            solver.set_start_vector(&vector).unwrap_err(),
            Error::LengthMismatch {
                expected: cols,
                found
            }
        );
    }
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut vector = valid.clone();
        vector[40] = T::of(bad, 0.0);
        vector[90] = T::of(bad, 0.0);
        assert_eq!(
            solver.set_start_vector(&vector).unwrap_err(),
            Error::NonFinite { index: 40 }
        );
        if T::COMPLEX {
            let mut vector = valid.clone();
            vector[5] = T::of(0.5, bad);
            assert_eq!(
                solver.set_start_vector(&vector).unwrap_err(),
                Error::NonFinite { index: 5 }
            );
        }
    }
    let zero = vec![T::of(0.0, 0.0); cols];
    assert_eq!(
        solver.set_start_vector(&zero).unwrap_err(),
        Error::InvalidParameter(Parameter::StartVector)
    );
    let negative_zero = vec![T::of(-0.0, -0.0); cols];
    assert_eq!(
        solver.set_start_vector(&negative_zero).unwrap_err(),
        Error::InvalidParameter(Parameter::StartVector)
    );

    // A rejected vector leaves the starting vector as it was.
    assert_eq!(
        solver.fit(&samples, grid::<T>(), accuracy).unwrap(),
        reference
    );
}

fn a_starting_vector_of_the_caller_is_used<T: Sample>() {
    let samples = known_samples::<T>();
    let accuracy = T::real_of(eps::<T>());
    let cols = N - N / 2 + 1;
    let vector: Vec<T> = Random(11).vector(cols);
    let mut solver = FastEsprit::<T>::new(N, N / 2, 6).unwrap();
    let by_default = solver.fit(&samples, grid::<T>(), accuracy).unwrap();

    solver.set_start_vector(&vector).unwrap();
    let sum = solver.fit(&samples, grid::<T>(), accuracy).unwrap();

    // Another starting vector, another rounding of the same fit.
    assert_ne!(sum, by_default);
    assert_recovered::<T>(&T::widen(sum.clone()), "starting vector of the caller");
    // Only the direction of the vector counts, whatever its size.
    for scale in [1.0e-30, 3.0, 1.0e30] {
        let scaled: Vec<T> = vector
            .iter()
            .map(|x| {
                let z = x.to_c64() * scale;
                T::of(z.re, z.im)
            })
            .collect();
        let mut other = FastEsprit::<T>::new(N, N / 2, 6).unwrap();
        other.set_start_vector(&scaled).unwrap();
        let scaled_sum = T::widen(other.fit(&samples, grid::<T>(), accuracy).unwrap());
        assert_recovered::<T>(&scaled_sum, "scaled starting vector");
    }
}

/// The Lanczos bidiagonalization sees the samples only through the product
/// of their Hankel matrix with the starting vector. A starting vector of the
/// caller that the matrix maps to zero therefore gives the empty sum for
/// samples that are not zero, as in the oracle. The specification is silent
/// on the case; the test pins what the documentation of `set_start_vector`
/// says.
fn a_starting_vector_in_the_null_space_of_the_hankel_matrix_gives_the_empty_sum<T: Sample>() {
    // The constant function 1: every entry of the Hankel matrix is one, and
    // the matrix maps a vector whose entries sum to zero to zero. With 64
    // samples the FFTs of the product have the length 64, a power of two:
    // the spectrum of the samples is one coefficient, which the vector does
    // not have, and the product is zero to the last bit.
    let n = 64;
    let samples = vec![T::of(1.0, 0.0); n];
    let mut sums_to_zero = vec![T::of(0.0, 0.0); n - n / 2 + 1];
    sums_to_zero[0] = T::of(1.0, 0.0);
    sums_to_zero[1] = T::of(-1.0, 0.0);
    let mut solver = FastEsprit::<T>::new(n, n / 2, 6).unwrap();
    solver.set_start_vector(&sums_to_zero).unwrap();

    let sum = solver
        .fit(&samples, grid::<T>(), T::real_of(eps::<T>()))
        .unwrap();

    assert_eq!(T::widen(sum).len(), 0);
    assert_eq!(solver.last_fit().unwrap().residual, 1.0);
}

fn the_solver_stays_usable_after_an_error<T: Sample>() {
    let samples = known_samples::<T>();
    let accuracy = T::real_of(eps::<T>());
    let mut bad = samples.clone();
    bad[N / 2] = T::of(f64::NAN, 0.0);
    let far_right = Grid {
        x0: T::real_of(1.0e30),
        delta: T::real_of(DELTA),
    };
    let mut fast = FastEsprit::<T>::new(N, N / 2, 6).unwrap();
    let mut plain = Esprit::<T>::new(N, N / 2, 6).unwrap();
    let fast_reference = fast.fit(&samples, grid::<T>(), accuracy).unwrap();
    let plain_reference = plain.fit(&samples, grid::<T>(), accuracy).unwrap();

    // Every kind of failure, then the same fit again.
    assert!(fast.fit(&bad, grid::<T>(), accuracy).is_err());
    assert!(fast.fit_unchecked(&bad, grid::<T>(), accuracy).is_err());
    assert!(fast.fit(&samples[..3], grid::<T>(), accuracy).is_err());
    assert!(fast.fit(&samples, far_right, accuracy).is_err());
    assert!(fast.set_start_vector(&[]).is_err());
    assert_eq!(
        fast.fit(&samples, grid::<T>(), accuracy).unwrap(),
        fast_reference
    );

    assert!(plain.fit(&bad, grid::<T>(), accuracy).is_err());
    assert!(plain.fit_unchecked(&bad, grid::<T>(), accuracy).is_err());
    assert!(plain.fit(&samples[..3], grid::<T>(), accuracy).is_err());
    assert!(plain.fit(&samples, far_right, accuracy).is_err());
    assert_eq!(
        plain.fit(&samples, grid::<T>(), accuracy).unwrap(),
        plain_reference
    );
}

fn last_fit_reports_the_last_successful_fit<T: Sample>() {
    let samples = known_samples::<T>();
    let accuracy = T::real_of(eps::<T>());
    let mut solver = FastEsprit::<T>::new(N, N / 2, 6).unwrap();
    assert_eq!(solver.last_fit(), None);

    let sum = solver.fit(&samples, grid::<T>(), accuracy).unwrap();
    let info = *solver.last_fit().unwrap();
    assert!(info.lanczos_rank >= T::widen(sum).len());
    assert!(!info.capped);
    match info.weights_solve {
        WeightsSolve::Iterative { iterations } => assert!(iterations <= 5),
        WeightsSolve::Dense { rank } => assert!((1..=6).contains(&rank)),
        other => panic!("unknown weights solve {other:?}"),
    }

    // `None` after a failed call, whatever the failure.
    assert!(
        solver
            .fit(&samples[..N - 1], grid::<T>(), accuracy)
            .is_err()
    );
    assert_eq!(solver.last_fit(), None);
    solver.fit(&samples, grid::<T>(), accuracy).unwrap();
    assert_eq!(solver.last_fit(), Some(&info));
    let mut bad = samples.clone();
    bad[0] = T::of(f64::INFINITY, 0.0);
    assert!(solver.fit(&bad, grid::<T>(), accuracy).is_err());
    assert_eq!(solver.last_fit(), None);
    solver
        .fit_unchecked(&samples, grid::<T>(), accuracy)
        .unwrap();
    assert_eq!(solver.last_fit(), Some(&info));
    assert!(
        solver
            .fit_unchecked(&samples, grid::<T>(), T::real_of(0.0))
            .is_err()
    );
    assert_eq!(solver.last_fit(), None);
}

/// The residual a fit reports is that of the sum it returns, relative to the
/// largest sample, as evaluated in double precision: for a fit, for a miss,
/// which has fewer terms than the samples, and whatever the size of the
/// samples.
fn the_residual_reported_is_that_of_the_sum_returned<T: Sample>() {
    let accuracy = T::real_of(eps::<T>());
    for (max_terms, size) in [(6, 1.0), (6, 3.0e10), (1, 1.0), (1, 3.0e10)] {
        let samples: Vec<T> = widened(&known_samples::<T>())
            .iter()
            .map(|z| T::of(size * z.re, size * z.im))
            .collect();
        let mut solver = FastEsprit::<T>::new(N, N / 2, max_terms).unwrap();

        let sum = solver.fit(&samples, grid::<T>(), accuracy).unwrap();

        let info = *solver.last_fit().unwrap();
        let wide = widened(&samples);
        let largest = wide.iter().map(|z| z.norm()).fold(0.0, f64::max);
        let error = T::widen(sum).max_error(&wide, X0, DELTA) / largest;
        assert_residual_reported::<T>(&info, error);
        assert_eq!(info.residual > 0.01, max_terms == 1, "{size:e}: {info:?}");
    }
}

/// The empty sum misses samples that are not zero by all of them, and fits
/// samples that are all zero.
fn the_residual_of_the_empty_sum_is_one_unless_the_samples_are_all_zero<T: Sample>() {
    let zeros = vec![T::of(0.0, 0.0); N];
    let known = known_samples::<T>();
    let small = T::real_of(eps::<T>());
    let mut solver = FastEsprit::<T>::new(N, N / 2, 6).unwrap();
    for fit in [FastEsprit::fit, FastEsprit::fit_unchecked] {
        for (samples, accuracy, expected) in [
            (&zeros, small, 0.0),
            (&zeros, T::real_of(1.0), 0.0),
            (&known, T::real_of(1.0), 1.0),
            (&known, T::real_of(1.5), 1.0),
        ] {
            let sum = fit(&mut solver, samples, grid::<T>(), accuracy).unwrap();

            assert_eq!(T::widen(sum).len(), 0);
            assert_eq!(solver.last_fit().unwrap().residual, expected);
        }
    }
}

fn an_accuracy_of_one_or_more_gives_the_empty_sum<T: Sample>() {
    let samples = known_samples::<T>();
    let mut solver = FastEsprit::<T>::new(N, N / 2, 6).unwrap();
    for accuracy in [1.0, 1.5, 1.0e30] {
        let sum = solver
            .fit(&samples, grid::<T>(), T::real_of(accuracy))
            .unwrap();

        assert_eq!(T::widen(sum).len(), 0, "eps = {accuracy}");
        let info = solver.last_fit().unwrap();
        assert_eq!((info.lanczos_rank, info.capped), (0, false));
    }
    // Below one the bidiagonalization runs.
    solver.fit(&samples, grid::<T>(), T::real_of(0.9)).unwrap();
    assert!(solver.last_fit().unwrap().lanczos_rank >= 1);
}

fn zero_samples_give_the_empty_sum<T: Sample>() {
    let samples = vec![T::of(0.0, 0.0); N];
    let accuracy = T::real_of(eps::<T>());

    let fast = FastEsprit::<T>::new(N, N / 2, 6)
        .unwrap()
        .fit(&samples, grid::<T>(), accuracy)
        .unwrap();
    let plain = Esprit::<T>::new(N, N / 2, 6)
        .unwrap()
        .fit(&samples, grid::<T>(), accuracy)
        .unwrap();

    assert_eq!(T::widen(fast).len(), 0);
    assert_eq!(T::widen(plain).len(), 0);
}

fn the_default_starting_vector_is_reproducible<T: Sample>() {
    let samples = known_samples::<T>();
    let accuracy = T::real_of(eps::<T>());
    let mut first = FastEsprit::<T>::new(N, N / 2, 6).unwrap();
    let mut second = FastEsprit::<T>::new(N, N / 2, 6).unwrap();

    let sum = first.fit(&samples, grid::<T>(), accuracy).unwrap();

    // `PartialEq` of a sum compares its exponents and weights exactly.
    assert_eq!(second.fit(&samples, grid::<T>(), accuracy).unwrap(), sum);
    assert_eq!(first.fit(&samples, grid::<T>(), accuracy).unwrap(), sum);
    assert_eq!(first.last_fit(), second.last_fit());
    // A fit of other samples in between changes nothing.
    let other: Vec<T> = Random(5).vector(N);
    first.fit(&other, grid::<T>(), accuracy).unwrap();
    assert_eq!(first.fit(&samples, grid::<T>(), accuracy).unwrap(), sum);
}

/// The solvers of a capped fit: one with the default starting vector and
/// three with starting vectors of the test.
fn solvers_with_several_starting_vectors<T: Sample>(
    n_samples: usize,
    max_terms: usize,
) -> Vec<FastEsprit<T>> {
    let window_len = n_samples / 2;
    let mut solvers = vec![FastEsprit::<T>::new(n_samples, window_len, max_terms).unwrap()];
    for seed in [1, 7, 20_181_001] {
        let mut solver = FastEsprit::<T>::new(n_samples, window_len, max_terms).unwrap();
        solver
            .set_start_vector(&Random(seed).vector::<T>(n_samples - window_len + 1))
            .unwrap();
        solvers.push(solver);
    }
    solvers
}

/// The known sum plus noise, fitted with as many terms as the sum has: the
/// Lanczos bidiagonalization does not reach the accuracy within its steps,
/// the subspace is truncated, and the terms of the signal are the ones
/// kept, for every starting vector.
fn a_fit_capped_by_the_maximum_number_of_terms_keeps_the_roots_of_the_signal<T: Sample>() {
    let noise_size = if T::SINGLE { 1.0e-3 } else { 1.0e-6 };
    let mut noise = Random(42);
    let samples: Vec<T> = known_samples::<T>()
        .into_iter()
        .map(|x| {
            let z = x.to_c64() + C64::new(noise.real(), noise.real()) * noise_size;
            T::of(z.re, z.im)
        })
        .collect();
    let known = known_terms::<T>();
    let accuracy = T::real_of(noise_size * 1.0e-3);

    for (which, mut solver) in solvers_with_several_starting_vectors::<T>(N, known.len())
        .into_iter()
        .enumerate()
    {
        let fitted = T::widen(solver.fit(&samples, grid::<T>(), accuracy).unwrap());

        let info = solver.last_fit().unwrap();
        assert!(
            info.capped && info.lanczos_rank > known.len(),
            "{which}: {info:?}"
        );
        assert_eq!(fitted.len(), known.len(), "{which}");
        for (a, w) in &known {
            let close = fitted.exponents.iter().zip(&fitted.weights).any(|(b, v)| {
                (a - b).norm() <= 50.0 * noise_size && (w - v).norm() <= 50.0 * noise_size
            });
            assert!(close, "{which}: the term {a} {w} is not in {fitted:?}");
        }
        let error = fitted.max_error(&widened(&samples), X0, DELTA);
        assert!(error <= 5.0 * noise_size, "{which}: error {error:e}");
    }
}

/// The largest modulus of the imaginary part of the sum on the grid
/// `k delta`.
fn max_imaginary_part(sum: &Wide, n: usize, delta: f64) -> f64 {
    (0..n)
        .map(|k| sum.at(k as f64 * delta).im.abs())
        .fold(0.0, f64::max)
}

/// Fits real samples in double precision with `max_terms` terms and every
/// starting vector of [`solvers_with_several_starting_vectors`]; returns the
/// largest error on the grid, after checking that every fit was capped and
/// is real.
fn capped_fits(samples: &[f64], delta: f64, max_terms: usize, eps: f64) -> (f64, Vec<Wide>) {
    let wide: Vec<C64> = widened(samples);
    let mut largest = 0.0f64;
    let mut fits = Vec::new();
    for (which, mut solver) in
        solvers_with_several_starting_vectors::<f64>(samples.len(), max_terms)
            .into_iter()
            .enumerate()
    {
        let grid = Grid { x0: 0.0, delta };
        let fitted = widen(solver.fit(samples, grid, eps).unwrap());

        let info = solver.last_fit().unwrap();
        assert!(
            info.capped && info.lanczos_rank > max_terms,
            "{which}: {info:?}"
        );
        // A root that is split counts once.
        assert!(fitted.len() <= max_terms + info.split_roots);
        // Conjugate pairs are kept whole: the fit of real samples is real.
        let imaginary = max_imaginary_part(&fitted, samples.len(), delta);
        let scale = wide.iter().map(|x| x.norm()).fold(0.0, f64::max);
        assert!(
            imaginary <= 1.0e-9 * scale,
            "{which}: imaginary part {imaginary:e}"
        );
        largest = largest.max(fitted.max_error(&wide, 0.0, delta));
        fits.push(fitted);
    }
    (largest, fits)
}

/// Example 2 of the paper: three undamped modes in noise of size 3, fitted
/// with `M = 5`. The Lanczos rank is `M + 5`. The five roots kept are those
/// of the signal, on the unit circle at the angles `0`, `±π/4`, `±π/2`.
#[test]
fn capped_fits_of_noisy_undamped_modes_keep_the_modes() {
    use std::f64::consts::PI;
    for n in [256usize, 1024] {
        let mut noise = Random(2000 + n as u64);
        let samples: Vec<f64> = (0..n)
            .map(|i| {
                let i = i as f64;
                34.0 + 600.0 * (PI * i / 4.0).cos()
                    + 2.0 * (PI * i / 2.0).cos()
                    + 3.0 * noise.real()
            })
            .collect();

        let (error, fits) = capped_fits(&samples, 1.0, 5, 1.0e-5);

        // The error of the fit is the noise.
        assert!(error <= 5.0, "n = {n}: error {error}");
        for fitted in fits {
            assert_eq!(fitted.len(), 5);
            for angle in [0.0, PI / 4.0, -PI / 4.0, PI / 2.0, -PI / 2.0] {
                let found = fitted
                    .exponents
                    .iter()
                    .any(|a| (a - C64::new(0.0, angle)).norm() <= 2.0e-2);
                assert!(found, "n = {n}: no mode at {angle} in {fitted:?}");
            }
        }
    }
}

/// Example 1 of the paper with fewer terms than its accuracy needs: the
/// truncated subspace gives the error of the best fit with that many terms,
/// whatever the starting vector. (Keeping the first `M` eigenvalues instead
/// gives errors up to `2e-1`, and an imaginary part of `7e-2`.)
#[test]
fn capped_fits_of_the_sinc_function_are_as_good_as_their_number_of_terms_allows() {
    let sinc = |n: usize| -> Vec<f64> {
        (0..n)
            .map(|i| {
                let t = i as f64 / 16.0;
                if i == 0 { 1.0 } else { t.sin() / t }
            })
            .collect()
    };
    // (n, max_terms, bound on the error)
    for (n, max_terms, bound) in [(256, 6, 3.0e-4), (256, 10, 2.0e-11), (1024, 10, 1.0e-4)] {
        let (error, _) = capped_fits(&sinc(n), 1.0, max_terms, 1.0e-12);

        assert!(
            error <= bound,
            "n = {n}, max_terms = {max_terms}: error {error:e}"
        );
    }
}

/// A Gaussian with fewer terms than its accuracy needs.
#[test]
fn capped_fits_of_a_gaussian_are_as_good_as_their_number_of_terms_allows() {
    let n = 512;
    let samples: Vec<f64> = (0..n)
        .map(|i| {
            let t = i as f64 * 8.0 / n as f64;
            (-t * t).exp()
        })
        .collect();
    for (max_terms, bound) in [(4, 2.0e-3), (8, 2.0e-7)] {
        let (error, _) = capped_fits(&samples, 1.0, max_terms, 1.0e-14);

        assert!(error <= bound, "max_terms = {max_terms}: error {error:e}");
    }
}

/// Three damped modes, four terms of them, in noise of size `1e-3`: the
/// fit keeps the four terms and its error is the noise. (Keeping the first
/// `M` eigenvalues instead gives an error of `2e-1` with some starting
/// vectors.)
#[test]
fn capped_fits_of_a_noisy_damped_sum_keep_the_terms_of_the_sum() {
    let n = 512;
    let mut noise = Random(42);
    let samples: Vec<f64> = (0..n)
        .map(|i| {
            let i = i as f64;
            5.0 * (-0.05 * i).exp()
                + 2.0 * (-0.01 * i).exp() * (0.7 * i).cos()
                + 0.5 * (-0.2 * i).exp()
                + 1.0e-3 * noise.real()
        })
        .collect();

    let (error, fits) = capped_fits(&samples, 1.0, 4, 1.0e-8);

    assert!(error <= 3.0e-3, "error {error:e}");
    for fitted in fits {
        for exponent in [
            C64::new(0.05, 0.0),
            C64::new(0.01, 0.7),
            C64::new(0.01, -0.7),
            C64::new(0.2, 0.0),
        ] {
            let found = fitted
                .exponents
                .iter()
                .any(|a| (a - exponent).norm() <= 2.0e-2);
            assert!(found, "no term at {exponent} in {fitted:?}");
        }
    }
}

/// Samples `2 (-0.9)^k + 0.5^k`: the Prony roots are `-0.9` and `0.5`. The
/// exponent of the negative root is `-log(0.9) ∓ iπ`, which has no conjugate
/// partner among the roots.
fn a_negative_real_root_of_real_samples_is_split_by_both_methods<T: Sample>() {
    use std::f64::consts::{LN_2, PI};
    let n = 64;
    let samples: Vec<T> = (0..n)
        .map(|k| T::of(2.0 * (-0.9f64).powi(k) + 0.5f64.powi(k), 0.0))
        .collect();
    let wide = widened(&samples);
    let unit_grid = Grid {
        x0: T::real_of(0.0),
        delta: T::real_of(1.0),
    };
    let accuracy = T::real_of(eps::<T>());
    let tolerance = if T::SINGLE { 1.0e-3 } else { 1.0e-9 };
    let decay = -(0.9f64.ln());
    let has = |sum: &Wide, exponent: C64| {
        sum.exponents
            .iter()
            .any(|a| (a - exponent).norm() <= tolerance)
    };

    let plain = T::widen(
        Esprit::<T>::new(n as usize, 32, 4)
            .unwrap()
            .fit(&samples, unit_grid, accuracy)
            .unwrap(),
    );
    let mut solver = FastEsprit::<T>::new(n as usize, 32, 4).unwrap();
    let fast = T::widen(solver.fit(&samples, unit_grid, accuracy).unwrap());
    let split_roots = solver.last_fit().unwrap().split_roots;

    assert!(has(&plain, C64::new(LN_2, 0.0)), "{plain:?}");
    assert!(has(&fast, C64::new(LN_2, 0.0)), "{fast:?}");
    if T::COMPLEX {
        // Complex samples: the root is a root like any other, in both
        // methods. Its exponent has the imaginary part pi or -pi, which
        // are the same function on the grid.
        for sum in [&plain, &fast] {
            assert!(
                has(sum, C64::new(decay, -PI)) || has(sum, C64::new(decay, PI)),
                "{sum:?}"
            );
            assert!(sum.max_error(&wide, 0.0, 1.0) <= tolerance, "{sum:?}");
        }
        assert_eq!(plain.len(), 2);
        assert_eq!(split_roots, 0);
    } else {
        // Two terms with conjugate exponents and half the weight each, so
        // that the sum is real on the grid.
        for sum in [&plain, &fast] {
            assert_eq!(sum.len(), 3, "{sum:?}");
            assert!(has(sum, C64::new(decay, -PI)), "{sum:?}");
            assert!(has(sum, C64::new(decay, PI)), "{sum:?}");
            assert!(sum.max_error(&wide, 0.0, 1.0) <= tolerance, "{sum:?}");
            for (a, w) in sum.exponents.iter().zip(&sum.weights) {
                if a.im.abs() > 1.0 {
                    assert!((w - C64::new(1.0, 0.0)).norm() <= tolerance, "{sum:?}");
                }
            }
            let imaginary = max_imaginary_part(sum, n as usize, 1.0);
            assert!(imaginary <= 100.0 * T::EPSILON, "{imaginary:e}: {sum:?}");
        }
        assert_eq!(split_roots, 1);
    }
}

/// The largest error of `sum`, a fit of `n_samples` samples that are all one
/// on the grid of [`unit_grid`], on those samples.
fn constant_fit_error<T: Sample>(sum: ExponentialSum<Complex<Real<T>>>, n_samples: usize) -> f64 {
    let ones = vec![C64::new(1.0, 0.0); n_samples];
    T::widen(sum).max_error(&ones, 0.0, 1.0)
}

fn unit_grid<T: Sample>() -> Grid<Real<T>> {
    Grid {
        x0: T::real_of(0.0),
        delta: T::real_of(1.0),
    }
}

/// Samples that are all one are the sum of one term, with the Prony root 1.
/// Their Hankel matrix has rank one, and the Lanczos rank is two: the
/// starting vector is not in its row space. These numbers of samples are
/// not FFT lengths of the solver, so that its FFTs are zero-padded.
fn constant_samples_are_fitted_when_the_fft_is_zero_padded<T: Sample>() {
    let accuracy = T::real_of(eps::<T>());
    let tolerance = if T::SINGLE { 1.0e-3 } else { 1.0e-9 };
    for n in [63, 65, 100, 200] {
        let samples = vec![T::of(1.0, 0.0); n];
        let mut solver = FastEsprit::<T>::new(n, n / 2, 6).unwrap();

        let sum = solver.fit(&samples, unit_grid::<T>(), accuracy).unwrap();

        let info = *solver.last_fit().unwrap();
        assert_eq!((info.lanczos_rank, info.capped), (2, false), "N = {n}");
        let fitted = T::widen(sum.clone());
        assert!(
            fitted
                .exponents
                .iter()
                .zip(&fitted.weights)
                .any(|(a, w)| a.norm() <= tolerance && (w - 1.0).norm() <= tolerance),
            "N = {n}: {fitted:?}"
        );
        let error = constant_fit_error::<T>(sum, n);
        assert!(error <= tolerance, "N = {n}: error {error:e}");
    }
}

/// `n` samples of the undamped mode `i^(q k)`, without a rounding error: the
/// constant for `q = 0`, `i^k` for `q = 1` and `(-1)^k` for `q = 2`.
fn undamped_mode<T: Sample>(quarter_turns: usize, n: usize) -> Vec<T> {
    let powers = [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)];
    (0..n)
        .map(|k| {
            let (re, im) = powers[quarter_turns * k % 4];
            T::of(re, im)
        })
        .collect()
}

/// The numbers of samples of the tests of a breakdown: FFT lengths of the
/// solver, `2^a` and `3 * 2^a`, so that its FFTs are not zero-padded.
const FFT_LENGTHS: [usize; 9] = [16, 24, 32, 48, 64, 96, 128, 192, 256];

/// The bound of the tests of a breakdown on the error of a fit of
/// `n_samples` samples of one undamped mode of modulus one: rounding level.
/// A rounding error of the exponent grows with the index of the sample;
/// errors of up to `5 n_samples` machine epsilons were measured.
fn rounding_level<T: Sample>(n_samples: usize) -> f64 {
    20.0 * n_samples as f64 * T::EPSILON
}

/// With a number of samples that is the FFT length, every product of the
/// Hankel matrix of one undamped mode at a frequency the FFT represents
/// exactly is proportional to one and the same vector without a rounding
/// error, and the second left Lanczos vector is zero up to the rounding
/// errors of its orthogonalization: a breakdown. The bidiagonalization
/// stops there, with the Lanczos rank two that one mode has with any other
/// number of samples, and the fit is right (ADR 0006). The oracle
/// normalizes the vector of rounding errors and misses the samples.
///
/// Real samples `(-1)^k` are fitted as well, by two terms:
/// [`real_samples_with_the_prony_root_minus_one_are_fitted_by_two_terms`].
fn one_undamped_mode_whose_number_is_the_fft_length_is_fitted<T: Sample>() {
    let accuracy = T::real_of(eps::<T>());
    let signals: &[usize] = if T::COMPLEX { &[0, 1, 2] } else { &[0] };
    for &quarter_turns in signals {
        for n in FFT_LENGTHS {
            let samples = undamped_mode::<T>(quarter_turns, n);
            let wide = widened(&samples);
            // With the default starting vector, and with vectors of the
            // caller.
            for seed in [None, Some(5), Some(6)] {
                let case = format!("i^({quarter_turns} k), N = {n}, {seed:?}");
                let mut solver = FastEsprit::<T>::new(n, n / 2, 6).unwrap();
                if let Some(seed) = seed {
                    solver
                        .set_start_vector(&Random(seed).vector::<T>(n - n / 2 + 1))
                        .unwrap();
                }

                let sum = solver.fit(&samples, unit_grid::<T>(), accuracy).unwrap();

                let info = *solver.last_fit().unwrap();
                assert_eq!((info.lanczos_rank, info.capped), (2, false), "{case}");
                let error = T::widen(sum).max_error(&wide, 0.0, 1.0);
                assert!(error <= rounding_level::<T>(n), "{case}: error {error:e}");
            }
        }
    }
}

/// The case ADR 0005 left open: a window of four rows stops the
/// bidiagonalization of the oracle at four steps, a restart from the row
/// space met the same breakdown, and the fit depended on rounding. The
/// bidiagonalization stops on the breakdown at the Lanczos rank two; with
/// one term allowed the Lanczos subspace is truncated to the row space.
fn constant_samples_in_a_window_of_four_rows_are_fitted<T: Sample>() {
    let accuracy = T::real_of(eps::<T>());
    let samples = undamped_mode::<T>(0, 16);
    for max_terms in 1..=4 {
        for seed in [None, Some(5), Some(6)] {
            let case = format!("max_terms = {max_terms}, {seed:?}");
            let mut solver = FastEsprit::<T>::new(16, 4, max_terms).unwrap();
            if let Some(seed) = seed {
                solver
                    .set_start_vector(&Random(seed).vector::<T>(13))
                    .unwrap();
            }

            let sum = solver.fit(&samples, unit_grid::<T>(), accuracy).unwrap();

            let info = *solver.last_fit().unwrap();
            assert_eq!(
                (info.lanczos_rank, info.capped),
                (2, max_terms < 2),
                "{case}"
            );
            let error = constant_fit_error::<T>(sum, 16);
            assert!(error <= rounding_level::<T>(16), "{case}: error {error:e}");
        }
    }
}

/// A breakdown of a left Lanczos vector in the last step the Hankel matrix
/// allows leaves a bidiagonalization of as many steps as the matrix has
/// rows or columns, and whether it is restarted is the test of ADR 0005.
/// With two columns the two right vectors span every vector: the restart
/// from the row space is needed, and it stops on a breakdown itself, at the
/// Lanczos rank one. With two rows, and more columns, the right vectors
/// span the row space and there is no restart.
fn a_breakdown_in_the_last_step_the_hankel_matrix_allows_is_fitted<T: Sample>() {
    let accuracy = T::real_of(eps::<T>());
    let signals: &[usize] = if T::COMPLEX { &[0, 1, 2] } else { &[0] };
    for &quarter_turns in signals {
        let samples = undamped_mode::<T>(quarter_turns, 16);
        let wide = widened(&samples);
        for (window_len, lanczos_rank) in [(15, 1), (2, 2)] {
            for max_terms in 1..=2 {
                for seed in [None, Some(5), Some(6)] {
                    let case = format!(
                        "i^({quarter_turns} k), window {window_len}, max_terms = {max_terms}, {seed:?}"
                    );
                    let mut solver = FastEsprit::<T>::new(16, window_len, max_terms).unwrap();
                    if let Some(seed) = seed {
                        solver
                            .set_start_vector(&Random(seed).vector::<T>(17 - window_len))
                            .unwrap();
                    }

                    let sum = solver.fit(&samples, unit_grid::<T>(), accuracy).unwrap();

                    let info = *solver.last_fit().unwrap();
                    assert_eq!(
                        (info.lanczos_rank, info.capped),
                        (lanczos_rank, max_terms < lanczos_rank),
                        "{case}"
                    );
                    let error = T::widen(sum).max_error(&wide, 0.0, 1.0);
                    assert!(error <= rounding_level::<T>(16), "{case}: error {error:e}");
                }
            }
        }
    }
}

/// The Prony root of real samples `(-1)^k` is `-1`, a negative real root.
/// The fit without it is the empty sum, a miss: the root is put back and
/// split into two terms with conjugate exponents, as the plain method splits
/// it (ADR 0007); that method is checked on the same samples. The
/// bidiagonalization is sound, also where the number of samples is the FFT
/// length and it stops on a breakdown: the Lanczos rank is two.
fn real_samples_with_the_prony_root_minus_one_are_fitted_by_two_terms<T: Sample>() {
    let accuracy = T::real_of(eps::<T>());
    let tolerance = if T::SINGLE { 1.0e-3 } else { 1.0e-9 };
    for n in FFT_LENGTHS {
        let samples = undamped_mode::<T>(2, n);
        let wide = widened(&samples);

        let plain = Esprit::<T>::new(n, n / 2, 6)
            .unwrap()
            .fit(&samples, unit_grid::<T>(), accuracy)
            .unwrap();
        let error = T::widen(plain).max_error(&wide, 0.0, 1.0);
        assert!(error <= tolerance, "ESPRIT, N = {n}: error {error:e}");

        let mut solver = FastEsprit::<T>::new(n, n / 2, 6).unwrap();
        let sum = solver.fit(&samples, unit_grid::<T>(), accuracy).unwrap();

        let info = *solver.last_fit().unwrap();
        assert_eq!((info.lanczos_rank, info.capped), (2, false), "N = {n}");
        assert_eq!(info.split_roots, 1, "N = {n}");
        let fitted = T::widen(sum);
        // The two terms; for some numbers of samples a third one of the
        // spurious positive root the Lanczos rank leaves room for.
        let (terms, spurious): (Vec<_>, Vec<_>) = fitted
            .exponents
            .iter()
            .zip(&fitted.weights)
            .partition(|(_, w)| w.norm() > rounding_level::<T>(n));
        assert_eq!(terms.len(), 2, "N = {n}: {fitted:?}");
        assert!(spurious.len() <= 1, "N = {n}: {fitted:?}");
        let error = fitted.max_error(&wide, 0.0, 1.0);
        assert!(error <= rounding_level::<T>(n), "N = {n}: error {error:e}");
    }
}

/// The threshold of a miss relative to the size of the scaled samples, for
/// the accuracy of the tests: `100 max(eps, u^(3/4))` (ADR 0007).
fn miss_threshold<T: Sample>() -> f64 {
    100.0 * eps::<T>().max(T::EPSILON.powf(0.75))
}

/// `n` real samples `sum_j c_j r_j^k cos(phi_j k)` for the terms
/// `(c, r, phi)`.
fn real_modes<T: Sample>(terms: &[(f64, f64, f64)], n: usize) -> Vec<T> {
    (0..n)
        .map(|k| {
            let k = k as f64;
            let value = terms
                .iter()
                .map(|&(c, r, phi)| c * r.powf(k) * (phi * k).cos())
                .sum();
            T::of(value, 0.0)
        })
        .collect()
}

/// The largest error of `sum` on the grid of [`unit_grid`], relative to the
/// largest sample.
fn relative_error<T: Sample>(sum: &Wide, samples: &[T]) -> f64 {
    let wide = widened(samples);
    let largest = wide.iter().map(|z| z.norm()).fold(0.0, f64::max);
    sum.max_error(&wide, 0.0, 1.0) / largest
}

/// The residual a fit reports is `error`, that of the sum it returned as
/// evaluated in double precision, up to the rounding errors of the residual.
fn assert_residual_reported<T: Sample>(info: &FitInfo, error: f64) {
    assert!(
        (info.residual - error).abs() <= 1000.0 * T::EPSILON,
        "{info:?}, error {error:e}"
    );
}

/// Runs the tests of the negative real roots of real samples, which a
/// complex scalar has no part in.
macro_rules! for_real_scalars {
    ($($test:ident),* $(,)?) => {
        mod real_scalars {
            $(mod $test {
                #[test]
                fn f32() {
                    super::super::$test::<f32>();
                }

                #[test]
                fn f64() {
                    super::super::$test::<f64>();
                }
            })*
        }
    };
}

for_real_scalars!(
    real_samples_with_the_prony_root_minus_one_are_fitted_by_two_terms,
    a_refit_that_gains_too_little_is_not_taken,
    the_residual_of_a_fit_with_a_root_put_back_is_that_of_the_second_fit,
    a_negative_real_root_with_a_small_term_stays_discarded,
    a_small_negative_real_root_stays_discarded_next_to_one_put_back,
    a_fit_with_a_split_root_depends_neither_on_the_size_of_the_samples_nor_on_the_grid,
    a_capped_fit_has_a_term_more_than_the_maximum_for_each_split_root,
    a_refit_whose_weights_overflow_is_a_breakdown_and_not_the_fit_that_misses,
);

/// The two modes `0.5^k + 0.9^k` in a fit of Lanczos rank three, from a
/// real starting vector: the third Prony root is negative and does not
/// belong to the samples. A complex scalar keeps it, with a negligible
/// weight; a real one discards it, and as the fit is no miss it is not put
/// back.
fn a_spurious_negative_real_root_stays_discarded<T: Sample>() {
    let samples = two_modes::<T>(1.0);
    let mut solver = FastEsprit::<T>::new(32, 16, 6).unwrap();
    let mut generator = Random(1);
    let start_vector: Vec<T> = (0..17).map(|_| T::of(generator.real(), 0.0)).collect();
    solver.set_start_vector(&start_vector).unwrap();

    let sum = solver
        .fit(&samples, unit_grid::<T>(), T::real_of(eps::<T>()))
        .unwrap();

    let info = *solver.last_fit().unwrap();
    let fitted = T::widen(sum);
    assert_eq!((info.lanczos_rank, info.split_roots), (3, 0));
    let negative_real = fitted
        .exponents
        .iter()
        .filter(|a| (a.im.abs() - std::f64::consts::PI).abs() <= 1.0e-6)
        .count();
    assert_eq!(negative_real, usize::from(T::COMPLEX), "{fitted:?}");
    assert_eq!(fitted.len(), 2 + negative_real, "{fitted:?}");
}

/// Three modes, four terms of them, and `0.3 (-1)^k`, cut to three terms.
/// With the negative real root put back the residual falls from 0.27 to 0.15
/// of the largest sample: no tenfold gain, so that the fit without the root
/// is returned, with its weights.
fn a_refit_that_gains_too_little_is_not_taken<T: Sample>() {
    use std::f64::consts::PI;
    let samples = real_modes::<T>(
        &[
            (1.0, 0.95, 0.0),
            (0.5, 0.97, 0.3),
            (0.7, 0.6, 0.0),
            (0.3, 1.0, PI),
        ],
        128,
    );
    let mut solver = FastEsprit::<T>::new(128, 64, 3).unwrap();

    let sum = solver
        .fit(&samples, unit_grid::<T>(), T::real_of(eps::<T>()))
        .unwrap();

    let info = *solver.last_fit().unwrap();
    assert!(info.capped, "{info:?}");
    assert_eq!(info.split_roots, 0);
    let fitted = T::widen(sum);
    assert_eq!(fitted.len(), 2, "{fitted:?}");
    let error = relative_error(&fitted, &samples);
    assert!((0.25..0.30).contains(&error), "error {error:e}");
    // The residual reported is not that of the fit refused.
    assert_residual_reported::<T>(&info, error);
}

/// The fit without the negative real root misses the samples by about the
/// size of its term, `0.5`; the residual reported is that of the fit with the
/// root put back, which is returned: the size of the noise.
fn the_residual_of_a_fit_with_a_root_put_back_is_that_of_the_second_fit<T: Sample>() {
    use std::f64::consts::PI;
    let mut noise = Random(8);
    let samples: Vec<T> = real_modes::<T>(&[(1.0, 0.95, 0.0), (0.5, 1.0, PI)], 128)
        .iter()
        .map(|x| T::of(x.to_c64().re + 0.01 * noise.real(), 0.0))
        .collect();
    let mut solver = FastEsprit::<T>::new(128, 64, 2).unwrap();

    let sum = solver
        .fit(&samples, unit_grid::<T>(), T::real_of(eps::<T>()))
        .unwrap();

    let info = *solver.last_fit().unwrap();
    assert_eq!(info.split_roots, 1);
    assert!((1.0e-3..3.0e-2).contains(&info.residual), "{info:?}");
    let error = relative_error(&T::widen(sum), &samples);
    assert_residual_reported::<T>(&info, error);
}

/// The limit that remains: the term of the negative real root is above the
/// accuracy of the fit and below the threshold of a miss. The fit without it
/// is an `Ok` whose error is within the threshold.
fn a_negative_real_root_with_a_small_term_stays_discarded<T: Sample>() {
    use std::f64::consts::PI;
    let threshold = miss_threshold::<T>();
    let samples = real_modes::<T>(&[(1.0, 0.95, 0.0), (0.3 * threshold, 0.98, PI)], 128);
    let mut solver = FastEsprit::<T>::new(128, 64, 6).unwrap();

    let sum = solver
        .fit(&samples, unit_grid::<T>(), T::real_of(eps::<T>()))
        .unwrap();

    assert_eq!(solver.last_fit().unwrap().split_roots, 0);
    let fitted = T::widen(sum);
    assert!(
        fitted.exponents.iter().all(|a| a.im.abs() < 3.0),
        "{fitted:?}"
    );
    let error = relative_error(&fitted, &samples);
    assert!(
        (0.1 * threshold..=threshold).contains(&error),
        "error {error:e}"
    );
}

/// Two negative real roots, one with a term far above the threshold and one
/// with a term below it: the fit is a miss, and only the former is put back.
fn a_small_negative_real_root_stays_discarded_next_to_one_put_back<T: Sample>() {
    use std::f64::consts::PI;
    let threshold = miss_threshold::<T>();
    let samples = real_modes::<T>(
        &[(1.0, 0.95, 0.0), (0.5, 1.0, PI), (0.3 * threshold, 0.7, PI)],
        128,
    );
    let mut solver = FastEsprit::<T>::new(128, 64, 6).unwrap();

    let sum = solver
        .fit(&samples, unit_grid::<T>(), T::real_of(eps::<T>()))
        .unwrap();

    assert_eq!(solver.last_fit().unwrap().split_roots, 1);
    let fitted = T::widen(sum);
    let negative_real = fitted.exponents.iter().filter(|a| a.im.abs() > 3.0);
    for a in negative_real {
        assert!(a.re.abs() <= 1.0e-2, "{fitted:?}");
    }
    let error = relative_error(&fitted, &samples);
    assert!(error <= threshold, "error {error:e}");
}

/// A Prony root just outside the unit circle, whose term grows over the
/// samples: the weight of the term `(-1.007)^k` is below the threshold of a
/// miss, its last value is the largest sample.
fn a_negative_real_root_whose_term_grows_is_put_back_by_its_largest_value<T: Sample>() {
    let n = 1024;
    let accuracy = 1.0e-4;
    let modulus = 1.007f64;
    let size = modulus.powi(1 - n);
    let samples: Vec<T> = (0..n)
        .map(|k| T::of(size * (-modulus).powi(k) + 0.5 * 0.9f64.powi(k), 0.0))
        .collect();
    // Also where the samples are scaled by two.
    assert!(2.0 * size < 100.0 * accuracy);
    let mut solver = FastEsprit::<T>::new(n as usize, 512, 6).unwrap();

    let sum = solver
        .fit(&samples, unit_grid::<T>(), T::real_of(accuracy))
        .unwrap();

    let split_roots = solver.last_fit().unwrap().split_roots;
    assert_eq!(split_roots, usize::from(!T::COMPLEX));
    let error = relative_error(&T::widen(sum), &samples);
    assert!(error <= 100.0 * accuracy, "error {error:e}");
}

/// `n` samples of the mode `c z^k` with `|z|^(n-1) = growth` and the largest
/// modulus one, at the angle `angle`, beside those of `others`, each
/// `(c, r, phi)`. Real for a real scalar.
fn growing_samples<T: Sample>(
    n: usize,
    growth: f64,
    angle: f64,
    others: &[(f64, f64, f64)],
) -> Vec<T> {
    let last = (n - 1) as f64;
    (0..n)
        .map(|k| {
            let k = k as f64;
            let mut value = C64::from_polar(growth.powf(k / last - 1.0), angle * k);
            for &(c, r, phi) in others {
                value += C64::from_polar(c * r.powf(k), phi * k);
            }
            T::of(value.re, value.im)
        })
        .collect()
}

/// The fits of `samples` on [`unit_grid`] by both methods, with half the
/// samples as window.
fn fits_by_both_methods<T: Sample>(
    samples: &[T],
    max_terms: usize,
    accuracy: f64,
) -> [(&'static str, Wide); 2] {
    let n = samples.len();
    let (grid, accuracy) = (unit_grid::<T>(), T::real_of(accuracy));
    let fast = FastEsprit::<T>::new(n, n / 2, max_terms)
        .unwrap()
        .fit(samples, grid, accuracy);
    let plain = Esprit::<T>::new(n, n / 2, max_terms)
        .unwrap()
        .fit(samples, grid, accuracy);
    [
        ("FastEsprit", T::widen(fast.unwrap())),
        ("Esprit", T::widen(plain.unwrap())),
    ]
}

/// The number of terms of `sum` whose growth over `n` samples is `growth`,
/// up to a tenth of its logarithm.
fn terms_of_growth(sum: &Wide, n: usize, growth: f64) -> usize {
    let expected = growth.ln();
    sum.exponents
        .iter()
        .filter(|a| (-a.re * (n - 1) as f64 - expected).abs() < 0.1 * expected)
        .count()
}

/// A mode of the signal is kept however far its Prony root is outside the
/// unit circle: what counts is its growth over the samples (ADR 0009). The
/// bound `1 + sqrt(eps)` on the modulus discarded the growing mode in each
/// of these fits by the fast method.
fn a_growing_mode_of_a_short_signal_is_kept_by_both_methods<T: Sample>() {
    for (n, growth) in [(64, 1.0e1), (64, 1.0e6), (256, 1.0e3), (1024, 1.0e6)] {
        let decaying = (-5.0 / (n - 1) as f64).exp();
        let others = [(0.5, 1.0, 0.7), (1.0, decaying, 0.0)];
        let samples = growing_samples::<T>(n, growth, 0.3, &others);

        for (method, sum) in fits_by_both_methods(&samples, 10, 1.0e-4) {
            let what = format!("{method}, {n} samples, growth {growth:e}");
            let growing = terms_of_growth(&sum, n, growth);
            assert_eq!(growing, if T::COMPLEX { 1 } else { 2 }, "{what}: {sum:?}");
            let error = relative_error(&sum, &samples);
            // Largest errors measured: 1.1e-4 and 3.2e-13, with 1024 samples.
            let bound = if T::SINGLE { 4.4e-4 } else { 1.3e-12 };
            assert!(error <= bound, "{what}: error {error:e}");
        }
    }
}

/// The same with a negative real root, which real samples need split into
/// two terms: the fast method puts it back after the fit without it, by the
/// criteria of ADR 0007.
fn a_growing_negative_real_root_of_a_short_signal_is_kept_by_both_methods<T: Sample>() {
    use std::f64::consts::PI;
    let n = 64;
    for growth in [1.0e1, 1.0e6] {
        let samples = growing_samples::<T>(n, growth, PI, &[(0.5, 1.0, 0.7)]);

        for (method, sum) in fits_by_both_methods(&samples, 10, 1.0e-4) {
            let what = format!("{method}, growth {growth:e}");
            let growing = terms_of_growth(&sum, n, growth);
            assert_eq!(growing, if T::COMPLEX { 1 } else { 2 }, "{what}: {sum:?}");
            let error = relative_error(&sum, &samples);
            // Largest errors measured: 1.1e-5 and 6.0e-14.
            let bound = if T::SINGLE { 4.4e-5 } else { 2.4e-13 };
            assert!(error <= bound, "{what}: error {error:e}");
        }
    }
}

/// Samples whose own growth is far above the bound `1 / MIN_POSITIVE`: the
/// root of the growing mode is dropped, and the fit is an `Ok`
/// with the other mode that misses the samples.
fn a_mode_whose_growth_exceeds_the_range_of_the_scalar_is_dropped_without_an_error<T: Sample>() {
    let n = 256;
    // Its logarithm to the base ten; the growth exceeds double precision.
    let exponent = if T::SINGLE { 42.0 } else { 340.0 };
    let last = (n - 1) as f64;
    let samples: Vec<T> = (0..n)
        .map(|k| {
            let k = k as f64;
            let growing = C64::from_polar(10f64.powf(exponent * (k / last - 1.0)), 0.3 * k);
            let value = growing + C64::from_polar(0.5, 0.7 * k);
            T::of(value.re, value.im)
        })
        .collect();

    for (method, sum) in fits_by_both_methods(&samples, 10, eps::<T>()) {
        assert!(sum.len() > 0, "{method}");
        let largest_growth = (sum.exponents.iter())
            .map(|a| -a.re * last / 10f64.ln())
            .fold(f64::MIN, f64::max);
        assert!(largest_growth < 0.9 * exponent, "{method}: {sum:?}");
        // Measured: 0.62 to 0.90.
        let error = relative_error(&sum, &samples);
        assert!((0.1..1.5).contains(&error), "{method}: error {error:e}");
    }
}

/// The one Prony root of the samples `[1, 0, 0]` is zero, and its exponent
/// would be infinite. The fit takes a root of the size of a rounding error in
/// its place, large enough that the weight stays in the range of the scalar
/// when the grid does not start at zero.
fn an_impulse_in_the_first_sample_is_fitted_wherever_the_grid_starts<T: Sample>() {
    let samples = [T::of(1.0, 0.0), T::of(0.0, 0.0), T::of(0.0, 0.0)];
    let delta = 0.5;
    for x0 in [0.0, 2.0 * delta, -2.0 * delta] {
        let grid = Grid {
            x0: T::real_of(x0),
            delta: T::real_of(delta),
        };
        let accuracy = T::real_of(eps::<T>());
        let fast = FastEsprit::<T>::new(3, 1, 1)
            .unwrap()
            .fit(&samples, grid, accuracy);
        let plain = Esprit::<T>::new(3, 1, 1)
            .unwrap()
            .fit(&samples, grid, accuracy);
        for (method, sum) in [("FastEsprit", fast), ("Esprit", plain)] {
            let what = format!("{method}, x0 {x0}");
            let sum = T::widen(sum.unwrap_or_else(|error| panic!("{what}: {error:?}")));
            assert_eq!(sum.len(), 1, "{what}");
            let error = sum.max_error(&widened(&samples), x0, delta);
            // The exponential of `x0 a`, with `|x0 a|` up to 72, amplifies
            // the rounding error of its argument by that number.
            assert!(error <= 100.0 * T::EPSILON, "{what}: error {error:e}");
        }
    }
}

/// The spectral matrix does not exist for the samples `[0, 0, c]`, nor for a
/// Hankel matrix of one column: the last row of the basis has norm one.
/// Rounding can make it zero instead of `0 / 0`, for a complex `c` most of
/// all, and its root is then no root to replace.
fn samples_without_a_spectral_matrix_are_an_error<T: Sample>() {
    let zero = T::of(0.0, 0.0);
    let accuracy = T::real_of(eps::<T>());
    let expected = Error::NumericalBreakdown {
        stage: Stage::PronyRoots,
    };
    for size in [1.0, 0.3, -0.7] {
        let value = T::of(size, 0.4 * size);
        for (samples, window_len) in [([zero, zero, value], 1), ([value; 3], 3)] {
            let what = format!("size {size}, window {window_len}");
            let fast = FastEsprit::<T>::new(3, window_len, 1).unwrap().fit(
                &samples,
                unit_grid::<T>(),
                accuracy,
            );
            assert_eq!(fast.unwrap_err(), expected, "FastEsprit, {what}");
            let plain = Esprit::<T>::new(3, window_len, 1).unwrap().fit(
                &samples,
                unit_grid::<T>(),
                accuracy,
            );
            assert_eq!(plain.unwrap_err(), expected, "Esprit, {what}");
        }
    }
}

/// A fit with a root put back and split, of samples times a power of two and
/// on a grid that does not start at zero: the exponents are the same to the
/// last bit, the weights those times the power of two, and the sum fits the
/// samples on that grid.
fn a_fit_with_a_split_root_depends_neither_on_the_size_of_the_samples_nor_on_the_grid<T: Sample>() {
    use std::f64::consts::PI;
    let samples = real_modes::<T>(&[(2.0, 0.9, PI), (1.0, 0.5, 0.0)], 64);
    let accuracy = T::real_of(eps::<T>());
    let mut solver = FastEsprit::<T>::new(64, 32, 4).unwrap();
    let base = T::widen(solver.fit(&samples, grid::<T>(), accuracy).unwrap());
    let base_info = *solver.last_fit().unwrap();
    assert_eq!(base_info.split_roots, 1);
    let error = base.max_error(&widened(&samples), X0, DELTA);
    assert!(error <= 10.0 * eps::<T>(), "error {error:e}");
    // The imaginary parts of the weights are rounding errors; the smallest
    // power leaves them in the normal numbers.
    let powers: &[i32] = if T::SINGLE {
        &[1, 100, -60]
    } else {
        &[1, 600, -600]
    };
    for &p in powers {
        let factor = 2.0f64.powi(p);
        let scaled: Vec<T> = samples
            .iter()
            .map(|s| T::of(s.to_c64().re * factor, 0.0))
            .collect();

        let fitted = T::widen(solver.fit(&scaled, grid::<T>(), accuracy).unwrap());

        assert_eq!(fitted.exponents, base.exponents, "2^{p}");
        let expected: Vec<C64> = base.weights.iter().map(|w| w * factor).collect();
        assert_eq!(fitted.weights, expected, "2^{p}");
        assert_eq!(*solver.last_fit().unwrap(), base_info, "2^{p}");
    }
}

/// The maximum number of terms bounds the Prony roots, and a root that is
/// split counts once: a fit that is cut can have more terms than the
/// maximum, up to twice as many.
fn a_capped_fit_has_a_term_more_than_the_maximum_for_each_split_root<T: Sample>() {
    let noise = 10.0 * eps::<T>();
    for max_terms in [1, 6] {
        let mut generator = Random(3);
        let samples: Vec<T> = undamped_mode::<T>(2, 50)
            .iter()
            .map(|x| T::of(x.to_c64().re + noise * generator.real(), 0.0))
            .collect();
        let mut solver = FastEsprit::<T>::new(50, 25, max_terms).unwrap();

        let sum = solver
            .fit(&samples, unit_grid::<T>(), T::real_of(eps::<T>()))
            .unwrap();

        let info = *solver.last_fit().unwrap();
        assert!(info.capped && info.split_roots >= 1, "{info:?}");
        let fitted = T::widen(sum);
        assert!(fitted.len() <= max_terms + info.split_roots, "{fitted:?}");
        assert!(fitted.len() <= 2 * max_terms, "{fitted:?}");
        if max_terms == 1 {
            assert_eq!(fitted.len(), 2);
        }
        let error = relative_error(&fitted, &samples);
        assert!(error <= 3.0 * noise, "{max_terms}: error {error:e}");
    }
}

/// `n` samples of the sum of the modes `z^k`, one for every modulus in
/// `moduli`: real for a real scalar, with distinct arguments for a complex
/// one.
fn modes<T: Sample>(moduli: &[f64], n: usize) -> Vec<T> {
    (0..n)
        .map(|k| {
            let mut value = C64::new(0.0, 0.0);
            for (j, &modulus) in moduli.iter().enumerate() {
                let argument = if T::COMPLEX { 0.3 + j as f64 } else { 0.0 };
                value += C64::from_polar(modulus, argument).powi(k as i32);
            }
            T::of(value.re, value.im)
        })
        .collect()
}

/// The fast method fits `M` terms with the Hankel matrices the plain method
/// needs: `window_len >= M` rows and `M + 1` columns or more. The Lanczos
/// bidiagonalization, stopped by a dimension of the matrix before it
/// reached its accuracy, is restarted from a starting vector in the row
/// space, so that its right vectors span that space after `M` steps
/// (ADR 0005). The oracle, which starts from a vector outside the row space
/// only, needs one step, and so one row and one column, more. A fit it gets
/// right, of one term fewer than the window has rows, is not restarted.
fn fast_esprit_fits_the_terms_with_the_hankel_matrices_esprit_needs<T: Sample>() {
    // Below the smallest singular value of the Hankel matrices, also in
    // single precision.
    let accuracy = T::real_of(if T::SINGLE { 1.0e-6 } else { 1.0e-10 });
    let tolerance = if T::SINGLE { 1.0e-3 } else { 1.0e-9 };
    let cases: [(&[f64], usize, usize, usize); 8] = [
        (&[0.5], 8, 1, 1),
        (&[0.9], 8, 1, 1),
        (&[0.5, 0.9], 16, 2, 2),
        (&[0.2, 0.6, 0.95], 24, 3, 3),
        (&[0.3, 0.6, 0.8, 0.95], 32, 4, 4),
        (&[0.5], 16, 15, 2),
        (&[0.3, 0.6, 0.8, 0.95], 32, 5, 5),
        (&[0.3, 0.6, 0.8, 0.95], 32, 28, 5),
    ];
    for (moduli, n, window_len, max_terms) in cases {
        let case = format!("{moduli:?}, ({n}, {window_len}, {max_terms})");
        let samples = modes::<T>(moduli, n);
        let wide = widened(&samples);
        let plain = Esprit::<T>::new(n, window_len, max_terms)
            .unwrap()
            .fit(&samples, unit_grid::<T>(), accuracy)
            .unwrap();
        let error = T::widen(plain).max_error(&wide, 0.0, 1.0);
        assert!(error <= tolerance, "ESPRIT, {case}: error {error:e}");

        // With the default starting vector, and with vectors of the caller.
        for seed in [None, Some(5), Some(6)] {
            let mut fast = FastEsprit::<T>::new(n, window_len, max_terms).unwrap();
            if let Some(seed) = seed {
                fast.set_start_vector(&Random(seed).vector::<T>(n - window_len + 1))
                    .unwrap();
            }
            let sum = fast.fit(&samples, unit_grid::<T>(), accuracy).unwrap();
            let info = *fast.last_fit().unwrap();
            // The number of terms, or all the steps the window allows.
            assert!(
                (moduli.len()..=window_len).contains(&info.lanczos_rank) && !info.capped,
                "{case}, {seed:?}: {info:?}"
            );
            let error = T::widen(sum).max_error(&wide, 0.0, 1.0);
            assert!(error <= tolerance, "{case}, {seed:?}: error {error:e}");
        }
    }
}

/// An accuracy that no bidiagonalization can reach does not undo the
/// restart: it is run, and its right vectors are tested, to the rounding
/// errors of the scalar at least. With four rows the test decides, with
/// five columns the accuracy of the restart.
fn the_smallest_hankel_matrix_is_fitted_with_an_accuracy_below_the_rounding_errors<T: Sample>() {
    let tolerance = if T::SINGLE { 1.0e-3 } else { 1.0e-9 };
    let samples = modes::<T>(&[0.3, 0.6, 0.8, 0.95], 32);
    for (window_len, max_terms) in [(4, 4), (28, 5)] {
        let mut fast = FastEsprit::<T>::new(32, window_len, max_terms).unwrap();
        for accuracy in [1.0e-10, 1.0e-16] {
            let sum = fast
                .fit(&samples, unit_grid::<T>(), T::real_of(accuracy))
                .unwrap();
            assert_eq!(fast.last_fit().unwrap().lanczos_rank, 4);
            let error = T::widen(sum).max_error(&widened(&samples), 0.0, 1.0);
            assert!(
                error <= tolerance,
                "window {window_len}, {accuracy:e}: error {error:e}"
            );
        }
    }
}

/// The same with a window that has room for the terms, and that an
/// accuracy below the rounding errors lets the bidiagonalization run
/// through: restarted or not, the fit is right, to the digits that the
/// vectors of rounding errors in its basis leave (the oracle: `5e-7`).
fn a_window_run_through_for_an_accuracy_below_the_rounding_errors_is_fitted<T: Sample>() {
    let tolerance = if T::SINGLE { 1.0e-2 } else { 1.0e-6 };
    for n in [16, 32] {
        let samples = modes::<T>(&[0.3, 0.6, 0.8, 0.95], n);
        let mut fast = FastEsprit::<T>::new(n, n / 2, n / 2).unwrap();

        let sum = fast
            .fit(&samples, unit_grid::<T>(), T::real_of(1.0e-17))
            .unwrap();

        let error = T::widen(sum).max_error(&widened(&samples), 0.0, 1.0);
        assert!(error <= tolerance, "N = {n}: error {error:e}");
    }
}

/// Samples with noise above the accuracy have as many terms as the Hankel
/// matrix has rows, like the samples of as many terms as rows that the
/// restart is made for: the bidiagonalization is restarted and its right
/// vectors span the row space of the matrix, as the singular vectors of the
/// plain method do. The fit is within the noise, as that of the oracle is,
/// and is not the same fit (ADR 0005).
fn samples_with_noise_above_the_accuracy_are_fitted_within_the_noise_by_a_restart<T: Sample>() {
    let (n, window_len, noise) = (16, 8, 1.0e-3);
    let clean = modes::<T>(&[0.3, 0.6, 0.8, 0.95], n);
    let samples: Vec<T> = clean
        .iter()
        .zip(Random(3).vector::<T>(n))
        .map(|(s, r)| {
            let z = s.to_c64() + r.to_c64() * noise;
            T::of(z.re, z.im)
        })
        .collect();
    let mut fast = FastEsprit::<T>::new(n, window_len, window_len).unwrap();
    for accuracy in [1.0e-4, 1.0e-8] {
        let sum = fast
            .fit(&samples, unit_grid::<T>(), T::real_of(accuracy))
            .unwrap();
        assert_eq!(fast.last_fit().unwrap().lanczos_rank, window_len);
        let error = T::widen(sum).max_error(&widened(&samples), 0.0, 1.0);
        assert!(error <= 2.0 * noise, "{accuracy:e}: error {error:e}");
    }
}

/// The samples of [`two_modes`] fitted by the fast method: the number of
/// terms of the fit and its largest error, relative to the largest sample.
fn fit_at_scale<T: Sample>(scale: f64) -> (usize, f64) {
    let samples = two_modes::<T>(scale);
    let mut solver = FastEsprit::<T>::new(32, 16, 6).unwrap();

    let sum = solver
        .fit(&samples, unit_grid::<T>(), T::real_of(eps::<T>()))
        .unwrap_or_else(|error| panic!("scale {scale:e}: {error:?}"));

    let fitted = T::widen(sum);
    let wide = widened(&samples);
    let largest = wide.iter().map(|z| z.norm()).fold(0.0, f64::max);
    (fitted.len(), fitted.max_error(&wide, 0.0, 1.0) / largest)
}

/// The 32 samples `scale * (0.5^k + 0.9^k)`, real for every scalar.
fn two_modes<T: Sample>(scale: f64) -> Vec<T> {
    (0..32)
        .map(|k| T::of(scale * (0.5f64.powi(k) + 0.9f64.powi(k)), 0.0))
        .collect()
}

/// A fit by the fast method does not depend on the size of the samples:
/// samples whose squares underflow or overflow are fitted as well as the
/// same samples of size one. The oracle, which does not scale the samples,
/// returns the empty sum or a sum that misses them for the small ones, and
/// fails for the large ones.
fn fast_esprit_fits_samples_of_every_size<T: Sample>() {
    let (terms, error_at_scale_one) = fit_at_scale::<T>(1.0);
    // The two terms; for a complex scalar a third one of negligible weight,
    // which a real scalar discards with its root.
    assert_eq!(terms, if T::COMPLEX { 3 } else { 2 });
    assert!(
        error_at_scale_one <= 100.0 * T::EPSILON,
        "error {error_at_scale_one:e}"
    );
    let scales: &[f64] = if T::SINGLE {
        &[1.0e-30, 1.0e-22, 1.0e-21, 1.0e30]
    } else {
        &[1.0e-300, 1.0e-165, 1.0e-160, 1.0e-158, 1.0e-156, 1.0e200]
    };
    for &scale in scales {
        let (scaled_terms, error) = fit_at_scale::<T>(scale);

        assert_eq!(scaled_terms, terms, "scale {scale:e}");
        assert!(
            error <= 16.0 * error_at_scale_one.max(T::EPSILON),
            "scale {scale:e}: error {error:e}, {error_at_scale_one:e} at scale 1"
        );
    }
}

/// The samples are scaled by a power of two before the fit and the weights
/// are scaled back, both exactly: samples times `2^p` have the exponents of
/// the samples themselves, bit for bit, and `2^p` times their weights. The
/// largest powers take the squares of the samples out of the range of the
/// scalar.
///
/// The product with `2^p` is exact unless it is subnormal. A component of a
/// weight that is subnormal is the exact product rounded, up to one smallest
/// subnormal number.
fn a_power_of_two_in_the_samples_changes_only_the_weights_and_those_exactly<T: Sample>() {
    let samples = known_samples::<T>();
    let accuracy = T::real_of(eps::<T>());
    let mut solver = FastEsprit::<T>::new(N, N / 2, 6).unwrap();
    let base = T::widen(solver.fit(&samples, grid::<T>(), accuracy).unwrap());
    let base_info = *solver.last_fit().unwrap();
    assert!(base.len() >= 3);
    let powers: &[i32] = if T::SINGLE {
        &[1, -1, 30, -30, 100, -100]
    } else {
        &[1, -1, 100, -100, 400, -400, 600, -600]
    };
    for &p in powers {
        let factor = 2.0f64.powi(p);
        let scaled: Vec<T> = samples
            .iter()
            .map(|s| {
                let z = s.to_c64() * factor;
                T::of(z.re, z.im)
            })
            .collect();

        let fitted = T::widen(solver.fit(&scaled, grid::<T>(), accuracy).unwrap());

        assert_eq!(fitted.exponents, base.exponents, "2^{p}");
        assert_eq!(fitted.len(), base.len(), "2^{p}");
        assert_weights_are_scaled_by_a_power_of_two::<T>(&fitted, &base, p);
        assert_eq!(*solver.last_fit().unwrap(), base_info, "2^{p}");
    }
}

/// The weights of `fitted` are `2^p` times those of `base`, exactly, up to
/// one smallest subnormal number for a component that is subnormal.
fn assert_weights_are_scaled_by_a_power_of_two<T: Sample>(fitted: &Wide, base: &Wide, p: i32) {
    let factor = 2.0f64.powi(p);
    let smallest_normal = if T::SINGLE {
        f64::from(f32::MIN_POSITIVE)
    } else {
        f64::MIN_POSITIVE
    };
    for (w, base_w) in fitted.weights.iter().zip(&base.weights) {
        for (found, base) in [(w.re, base_w.re), (w.im, base_w.im)] {
            // Rounded to the real type of the scalar.
            let expected = T::of(base * factor, 0.0).to_c64().re;
            let tolerance = if expected.abs() < smallest_normal {
                smallest_normal * T::EPSILON
            } else {
                0.0
            };
            assert!(
                (found - expected).abs() <= tolerance,
                "2^{p}: {found:e} in place of {expected:e}"
            );
        }
    }
}

/// The plain method scales its samples as well: with an accuracy in
/// proportion to them, samples close to the smallest and to the largest
/// number of the scalar are fitted as well as those of size one (issue #96).
fn esprit_fits_samples_of_every_size<T: Sample>() {
    let mut solver = Esprit::<T>::new(32, 16, 6).unwrap();
    let scales: &[f64] = if T::SINGLE {
        &[1.0, 1.0e-30, 1.0e-21, 1.0e30, 1.0e38]
    } else {
        &[1.0, 1.0e-290, 1.0e-160, 1.0e200, 8.0e307]
    };
    for &scale in scales {
        let samples = two_modes::<T>(scale);

        let sum = solver
            .fit(&samples, unit_grid::<T>(), T::real_of(scale * eps::<T>()))
            .unwrap_or_else(|error| panic!("scale {scale:e}: {error:?}"));

        let fitted = T::widen(sum);
        assert_eq!(fitted.len(), 2, "scale {scale:e}");
        let error = fitted.max_error(&widened(&samples), 0.0, 1.0) / scale;
        assert!(
            error <= 200.0 * T::EPSILON,
            "scale {scale:e}: error {error:e}"
        );
    }

    // The samples of the issue, with an accuracy far below their rounding
    // errors.
    let largest = if T::SINGLE { 1.0e38 } else { 1.0e308 };
    let samples: Vec<T> = (0..16)
        .map(|k| T::of(largest * 0.9f64.powi(k), 0.0))
        .collect();
    let sum = Esprit::<T>::new(16, 8, 1)
        .unwrap()
        .fit(&samples, unit_grid::<T>(), T::real_of(1.0e-4))
        .unwrap();
    let fitted = T::widen(sum);
    assert_eq!(fitted.len(), 1);
    let error = fitted.max_error(&widened(&samples), 0.0, 1.0) / largest;
    assert!(error <= 200.0 * T::EPSILON, "error {error:e}");
}

/// Samples and an accuracy that are both `2^p` times larger have the same
/// exponents, bit for bit, and weights that are `2^p` times larger.
fn a_power_of_two_in_the_samples_and_the_accuracy_changes_only_the_weights_of_esprit<T: Sample>() {
    let samples = known_samples::<T>();
    let mut solver = Esprit::<T>::new(N, N / 2, 6).unwrap();
    let base = T::widen(
        solver
            .fit(&samples, grid::<T>(), T::real_of(eps::<T>()))
            .unwrap(),
    );
    assert!(base.len() >= 3);
    let powers: &[i32] = if T::SINGLE {
        &[1, -1, 30, -30, 100, -100]
    } else {
        &[1, -1, 100, -100, 600, -600]
    };
    for &p in powers {
        let factor = 2.0f64.powi(p);
        let scaled: Vec<T> = samples
            .iter()
            .map(|s| {
                let z = s.to_c64() * factor;
                T::of(z.re, z.im)
            })
            .collect();

        let accuracy = T::real_of(factor * eps::<T>());
        let fitted = T::widen(solver.fit(&scaled, grid::<T>(), accuracy).unwrap());

        assert_eq!(fitted.exponents, base.exponents, "2^{p}");
        assert_weights_are_scaled_by_a_power_of_two::<T>(&fitted, &base, p);
    }
}

/// The accuracy of the plain method is absolute: it is compared with the
/// singular values of the samples as they are given, not of the scaled ones.
fn the_accuracy_of_esprit_refers_to_the_samples_as_they_are_given<T: Sample>() {
    let mut solver = Esprit::<T>::new(32, 16, 2).unwrap();
    let mut terms = |samples: &[T], accuracy: f64| {
        let sum = solver.fit(samples, unit_grid::<T>(), T::real_of(accuracy));
        T::widen(sum.unwrap()).len()
    };
    // The singular values are about 5.6 and 0.4 times the scale.
    for scale in [1.0e-20, 1.0, 1.0e20] {
        let samples = two_modes::<T>(scale);
        assert_eq!(terms(&samples, 0.01 * scale), 2, "scale {scale:e}");
        assert_eq!(terms(&samples, 2.0 * scale), 1, "scale {scale:e}");
        assert_eq!(terms(&samples, 100.0 * scale), 0, "scale {scale:e}");
    }

    // An accuracy that would underflow if it was scaled with the samples
    // does not let the singular values pass that are zero.
    let (large, smallest) = if T::SINGLE {
        (1.0e30, f64::from(f32::MIN_POSITIVE))
    } else {
        (1.0e300, f64::MIN_POSITIVE)
    };
    let mut impulse = vec![T::of(0.0, 0.0); 32];
    assert_eq!(terms(&impulse, smallest), 0);
    impulse[0] = T::of(large, 0.0);
    assert_eq!(terms(&impulse, smallest), 1);
}

/// Subnormal samples are scaled like the others. They carry few digits, so
/// the fit need not reach its accuracy; it is a sum of the size of the
/// samples, not the empty sum and not an error.
fn subnormal_samples_are_fitted<T: Sample>() {
    // The largest sample is 2^11 times the smallest positive number.
    let scale = 2.0f64.powi(if T::SINGLE { -139 } else { -1064 });

    let (terms, error) = fit_at_scale::<T>(scale);

    assert!(terms >= 1);
    assert!(error <= 0.1, "error {error:e}");
}

/// A weight that leaves the range of the scalar when it is scaled back to
/// the size of the samples is a breakdown, like every weight that is not
/// finite.
fn weights_that_overflow_when_scaled_back_are_a_breakdown<T: Sample>() {
    let samples = two_modes::<T>(if T::SINGLE { 1.0e30 } else { 1.0e300 });
    let accuracy = T::real_of(eps::<T>());
    let mut solver = FastEsprit::<T>::new(32, 16, 6).unwrap();
    solver.fit(&samples, unit_grid::<T>(), accuracy).unwrap();
    // The weight of the mode 0.5^k is 2^30 times larger for a grid that
    // starts at 30.
    let shifted = Grid {
        x0: T::real_of(30.0),
        delta: T::real_of(1.0),
    };

    for fit in [FastEsprit::fit, FastEsprit::fit_unchecked] {
        assert_eq!(
            fit(&mut solver, &samples, shifted, accuracy).unwrap_err(),
            Error::NumericalBreakdown {
                stage: Stage::Weights
            }
        );
        assert_eq!(solver.last_fit(), None);
    }
}

/// The samples hold the negative real root `-0.5`, so that the fit without it
/// is a miss and the one with it is taken. On a grid that starts at 40 its
/// weight is 2^40 times larger and overflows, while that of the mode `0.9^k`
/// does not. The fit is a breakdown: the first fit, whose weights are finite,
/// is known to miss the samples and is not returned (ADR 0007).
fn a_refit_whose_weights_overflow_is_a_breakdown_and_not_the_fit_that_misses<T: Sample>() {
    use std::f64::consts::PI;
    let size = if T::SINGLE { 1.0e30 } else { 1.0e300 };
    let samples = |size: f64| real_modes::<T>(&[(size, 0.9, 0.0), (size, 0.5, PI)], 32);
    let accuracy = T::real_of(eps::<T>());
    let shifted = Grid {
        x0: T::real_of(40.0),
        delta: T::real_of(1.0),
    };
    // Two roots at most: no spurious one, whose weight could overflow.
    let mut solver = FastEsprit::<T>::new(32, 16, 2).unwrap();
    // The second fit is taken, and neither the size nor the grid alone
    // makes a weight overflow.
    for (size, grid) in [(size, unit_grid::<T>()), (1.0, shifted)] {
        let sum = solver.fit(&samples(size), grid, accuracy).unwrap();
        assert_eq!(solver.last_fit().unwrap().split_roots, 1);
        assert_eq!(T::widen(sum).len(), 3);
    }
    // The weight of the positive root is finite with both.
    let positive = real_modes::<T>(&[(size, 0.9, 0.0)], 32);
    FastEsprit::<T>::new(32, 16, 1)
        .unwrap()
        .fit(&positive, shifted, accuracy)
        .unwrap();

    for fit in [FastEsprit::fit, FastEsprit::fit_unchecked] {
        assert_eq!(
            fit(&mut solver, &samples(size), shifted, accuracy).unwrap_err(),
            Error::NumericalBreakdown {
                stage: Stage::Weights
            }
        );
        assert_eq!(solver.last_fit(), None);
    }
}

/// The weights of the sum are those of the scaled samples times a power of
/// two and times `exp(x0 a)`. Small samples on a grid that starts far to
/// the right have weights in the range of the scalar although the weights
/// times `exp(x0 a)` alone are not: the fit returns them.
fn weights_in_the_range_of_the_scalar_are_returned_whatever_the_grid<T: Sample>() {
    // The weight of the mode 0.5^k is 2^(x0 - p) for the samples times
    // 2^(-p), and 2^x0 overflows.
    let (p, x0) = if T::SINGLE {
        (40, 130.0)
    } else {
        (300, 1030.0)
    };
    let samples = two_modes::<T>(2.0f64.powi(-p));
    let far_right = Grid {
        x0: T::real_of(x0),
        delta: T::real_of(1.0),
    };
    // Two terms at most: a third one, of negligible weight and a larger
    // exponent, that a fit of a complex scalar finds would overflow.
    let mut solver = FastEsprit::<T>::new(32, 16, 2).unwrap();

    let sum = solver
        .fit(&samples, far_right, T::real_of(eps::<T>()))
        .unwrap();

    let fitted = T::widen(sum);
    let largest_weight = fitted.weights.iter().map(|w| w.norm()).fold(0.0, f64::max);
    let expected = 2.0f64.powf(x0 - f64::from(p));
    assert!(
        (largest_weight / expected - 1.0).abs() <= 10.0 * eps::<T>(),
        "{fitted:?}"
    );
    let wide = widened(&samples);
    let largest = wide.iter().map(|z| z.norm()).fold(0.0, f64::max);
    let error = fitted.max_error(&wide, x0, 1.0) / largest;
    assert!(error <= 10.0 * eps::<T>(), "error {error:e}");
}

/// The number of samples of the long fits: large enough that a sum over a
/// Lanczos vector in the order of its entries loses the digits a single
/// precision fit needs.
const LONG: usize = 1 << 18;

/// Example 1 of the paper, the samples `sin(x) / x` with the spacing 1/16,
/// fitted to the accuracy `1e-4` from the starting vector `start`, or from
/// the default one. The error is evaluated in double precision, relative to
/// the largest sample.
///
/// The path of the weights solve is fixed, the number of iterations is not:
/// it depends on the platform.
fn assert_long_sinc_samples_are_fitted<T: Sample>(start: Option<&[T]>, what: &str) {
    let delta = 1.0 / 16.0;
    let samples: Vec<T> = (0..LONG)
        .map(|k| {
            let x = k as f64 * delta;
            T::of(if k == 0 { 1.0 } else { x.sin() / x }, 0.0)
        })
        .collect();
    let grid = Grid {
        x0: T::real_of(0.0),
        delta: T::real_of(delta),
    };
    let mut solver = FastEsprit::<T>::new(LONG, LONG / 2, 500).unwrap();
    if let Some(start) = start {
        solver.set_start_vector(start).unwrap();
    }

    let sum = solver
        .fit(&samples, grid, T::real_of(1.0e-4))
        .unwrap_or_else(|error| panic!("{what}: {error:?}"));

    let info = solver.last_fit().unwrap();
    assert!(
        matches!(info.weights_solve, WeightsSolve::Iterative { .. }),
        "{what}: {info:?}"
    );
    // The largest sample is one.
    let error = T::widen(sum).max_error(&widened(&samples), 0.0, delta);
    assert!(error <= 5.0e-4, "{what}: error {error:e}");
}

/// The starting vector of the given seed in the report of issue #79, uniform
/// in `[-1, 1)` from the generator SplitMix64.
fn reported_start_vector(seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x1234_5678_9abc_def1);
    (0..LONG / 2 + 1)
        .map(|_| {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            ((z >> 40) as f64 / 8_388_608.0 - 1.0) as f32
        })
        .collect()
}

/// The fit from this starting vector was an error.
#[test]
fn long_sinc_samples_are_fitted_from_the_starting_vector_of_seed_7() {
    assert_long_sinc_samples_are_fitted::<f32>(Some(&reported_start_vector(7)), "seed 7");
}

/// The fit from this starting vector missed the samples.
#[test]
fn long_sinc_samples_are_fitted_from_the_starting_vector_of_seed_16() {
    assert_long_sinc_samples_are_fitted::<f32>(Some(&reported_start_vector(16)), "seed 16");
}

#[test]
fn long_sinc_samples_are_fitted_from_the_default_starting_vector_f32() {
    assert_long_sinc_samples_are_fitted::<f32>(None, "f32");
}

#[test]
fn long_sinc_samples_are_fitted_from_the_default_starting_vector_c32() {
    assert_long_sinc_samples_are_fitted::<Complex<f32>>(None, "c32");
}

/// Example 2 of the paper, undamped modes in noise. A root that is off by
/// `d` has its phase off by `N d` at the end of the grid, so the fit shows
/// the digits lost in the inner products of the spectral matrix as well: with
/// accurate norms alone these samples are missed, with an error of one.
#[test]
fn long_samples_of_noisy_undamped_modes_are_fitted() {
    use std::f64::consts::PI;
    let mut noise = Random(2001);
    let samples: Vec<f32> = (0..LONG)
        .map(|k| {
            let k = k as f64;
            let modes = 34.0 + 600.0 * (PI * k / 4.0).cos() + 2.0 * (PI * k / 2.0).cos();
            (modes + 3.0 * noise.real()) as f32
        })
        .collect();

    let sum = FastEsprit::<f32>::new(LONG, LONG / 2, 5)
        .unwrap()
        .fit(&samples, unit_grid::<f32>(), 1.0e-5)
        .unwrap();

    let error = relative_error(&f32::widen(sum), &samples);
    assert!(error <= 0.3, "error {error:e}");
}

/// The error of `Esprit` with a window of 64 rows on 16384 samples `f(k)`,
/// relative to the largest sample. The Hankel matrix has 255 times as many
/// columns as rows.
fn error_with_a_short_window<T: Sample>(
    f: impl FnMut(usize) -> f64,
    max_terms: usize,
    eps: f64,
) -> f64 {
    let n = 1 << 14;
    let samples: Vec<T> = (0..n).map(f).map(|value| T::of(value, 0.0)).collect();

    let sum = Esprit::<T>::new(n, 64, max_terms)
        .unwrap()
        .fit(&samples, unit_grid::<T>(), T::real_of(eps))
        .unwrap();

    relative_error(&T::widen(sum), &samples)
}

/// Example 2 of the paper, undamped modes in noise. The noise alone is an
/// error of `5e-3`.
fn esprit_fits_noisy_undamped_modes_with_a_short_window<T: Sample>() {
    use std::f64::consts::PI;
    let mut noise = Random(2001);
    let samples = |k: usize| {
        let k = k as f64;
        let modes = 34.0 + 600.0 * (PI * k / 4.0).cos() + 2.0 * (PI * k / 2.0).cos();
        modes + 3.0 * noise.real()
    };

    let error = error_with_a_short_window::<T>(samples, 5, 1.0e-5);

    assert!(error <= 3.0e-2, "error {error:e}");
}

/// Example 1 of the paper, the samples `sin(x) / x` with the spacing 1/16.
fn esprit_fits_the_sinc_function_with_a_short_window<T: Sample>() {
    let samples = |k: usize| {
        let x = k as f64 / 16.0;
        if k == 0 { 1.0 } else { x.sin() / x }
    };

    let error = error_with_a_short_window::<T>(samples, 64, 1.0e-4);

    assert!(error <= 8.0e-3, "error {error:e}");
}

/// The tail of the samples underflows in single precision. The singular
/// values of their Hankel matrix then come out of faer in the wrong order,
/// from the order 128 on, and the fit had a single term (issue #124).
fn esprit_fits_samples_with_a_tail_of_very_small_values<T: Sample>() {
    for (n, window_len) in [(256, 128), (256, 64), (512, 256), (512, 128)] {
        let samples: Vec<T> = (0..n)
            .map(|k| {
                let x = 20.0 * k as f64 / n as f64;
                T::of(x * x * (-x * x / 2.0).exp(), 0.0)
            })
            .collect();
        let mut solver = Esprit::<T>::new(n, window_len, 16).unwrap();

        let sum = solver
            .fit(&samples, unit_grid::<T>(), T::real_of(1e-4))
            .unwrap();

        let error = relative_error(&T::widen(sum), &samples);
        assert!(error < 1e-4, "N = {n}, window {window_len}: {error:e}");
    }
}

for_all_scalars!(esprit_fits_samples_with_a_tail_of_very_small_values);
