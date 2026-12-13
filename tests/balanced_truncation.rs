//! The balanced truncation, used as a downstream crate uses it.

use mxpfit::{
    BalancedTruncation, Complex, Error, ExponentialSum, ExponentialSumRef, Parameter, Stage,
    TruncationInfo, balanced_truncation,
};

/// `BalancedTruncation<T>` is `Send` (and `Sync`) for the four scalars;
/// checked when the test is compiled.
const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<BalancedTruncation<f32>>();
    assert_send_sync::<BalancedTruncation<Complex<f32>>>();
    assert_send_sync::<BalancedTruncation<f64>>();
    assert_send_sync::<BalancedTruncation<Complex<f64>>>();
    assert_send_sync::<TruncationInfo>();
};

#[macro_use]
mod common;
use common::Literal;

for_all_scalars!(
    a_sum_with_redundant_terms_is_truncated_to_a_shorter_sum_within_eps,
    the_diagnostics_describe_the_last_truncation,
    a_sum_without_terms_or_without_weight_is_truncated_to_no_terms,
    weightless_terms_are_dropped_when_the_threshold_of_the_pivots_underflows,
    an_eps_that_is_not_positive_and_finite_is_rejected,
    an_exponent_outside_the_right_half_plane_is_rejected,
    a_negative_weight_is_rejected_for_a_real_scalar_only,
    a_gramian_that_overflows_is_a_numerical_breakdown,
    hankel_singular_values_that_overflow_are_a_numerical_breakdown,
    the_solver_stays_usable_after_an_error,
    the_unchecked_truncation_agrees_with_the_checked_one_on_valid_input,
    the_unchecked_truncation_still_checks_eps,
    the_unchecked_truncation_never_panics_and_returns_finite_sums_only,
);

/// The value at `x` of the sum with the given exponents and weights,
/// evaluated in double precision whatever the scalar.
fn value_at<T: Literal>(sum: ExponentialSumRef<'_, T>, x: f64) -> Complex<f64> {
    sum.terms()
        .map(|(exponent, weight)| weight.to_c64() * (-exponent.to_c64() * x).exp())
        .sum()
}

/// The largest difference of the two sums on 2001 points of `[0, 20]`.
fn largest_difference<T: Literal>(
    one: ExponentialSumRef<'_, T>,
    other: ExponentialSumRef<'_, T>,
) -> f64 {
    (0..=2000)
        .map(|k| {
            let x = 0.01 * f64::from(k);
            (value_at(one, x) - value_at(other, x)).norm()
        })
        .fold(0.0, f64::max)
}

/// A sum of twelve terms that is a sum of three: every one of three
/// exponents occurs four times, with the weight split into unequal parts.
/// The exponents are free of conjugate pairs.
fn redundant_sum<T: Literal>() -> ExponentialSum<T> {
    let distinct = [
        (T::of(0.5, 1.0), T::of(1.0, 0.5)),
        (T::of(1.25, -0.5), T::of(0.75, -0.25)),
        (T::of(3.0, 2.0), T::of(2.0, 1.0)),
    ];
    let shares = [0.5, 0.25, 0.125, 0.125];
    let mut exponents = Vec::new();
    let mut weights = Vec::new();
    for share in shares {
        for (exponent, weight) in distinct {
            exponents.push(exponent);
            let weight = weight.to_c64() * share;
            weights.push(T::of(weight.re, weight.im));
        }
    }
    ExponentialSum::new(exponents, weights).unwrap()
}

fn a_sum_with_redundant_terms_is_truncated_to_a_shorter_sum_within_eps<T: Literal>() {
    let sum = redundant_sum::<T>();
    let eps = 1.0e3 * T::EPSILON;

    let truncated = balanced_truncation(sum.as_ref(), T::real_of(eps)).unwrap();

    assert_eq!(truncated.as_ref().len(), 3);
    let difference = largest_difference(sum.as_ref(), truncated.as_ref());
    assert!(difference <= eps, "the sums differ by {difference:e}");

    // The solver struct gives the same sum, call after call.
    let mut solver = BalancedTruncation::<T>::new();
    assert_eq!(
        solver.truncate(sum.as_ref(), T::real_of(eps)).unwrap(),
        truncated
    );
    assert_eq!(
        solver.truncate(sum.as_ref(), T::real_of(eps)).unwrap(),
        truncated
    );
}

/// A term of a test sum: `(re, im)` of the exponent, then of the weight.
type Term = ((f64, f64), (f64, f64));

/// The sum with the given terms.
fn sum_of<T: Literal>(terms: &[Term]) -> ExponentialSum<T> {
    let exponents = terms.iter().map(|&((re, im), _)| T::of(re, im)).collect();
    let weights = terms.iter().map(|&(_, (re, im))| T::of(re, im)).collect();
    ExponentialSum::new(exponents, weights).unwrap()
}

fn the_diagnostics_describe_the_last_truncation<T: Literal>() {
    let sum = redundant_sum::<T>();
    let mut solver = BalancedTruncation::<T>::new();
    assert_eq!(solver.last_truncation(), None);

    let truncated = solver
        .truncate(sum.as_ref(), T::real_of(1.0e3 * T::EPSILON))
        .unwrap();

    let info = *solver.last_truncation().unwrap();
    assert_eq!(info.retained_terms, truncated.as_ref().len());
    assert!(info.retained_terms <= info.rrd_rank && info.rrd_rank <= sum.as_ref().len());
    // Three columns: the limit of the one-sided Jacobi SVD is three sweeps.
    assert!((1..=3).contains(&info.jacobi_sweeps), "{info:?}");
    assert!(
        !info.sweep_limit_reached || info.jacobi_sweeps == 3,
        "{info:?}"
    );
}

fn a_sum_without_terms_or_without_weight_is_truncated_to_no_terms<T: Literal>() {
    let empty = sum_of::<T>(&[]);
    let weightless = sum_of::<T>(&[((1.0, 0.5), (0.0, 0.0)), ((2.0, -1.0), (0.0, 0.0))]);
    let mut solver = BalancedTruncation::<T>::new();

    for sum in [&empty, &weightless] {
        let truncated = solver.truncate(sum.as_ref(), T::real_of(1.0e-3)).unwrap();

        assert!(truncated.as_ref().is_empty());
        let info = solver.last_truncation().unwrap();
        assert_eq!(
            (
                info.rrd_rank,
                info.retained_terms,
                info.jacobi_sweeps,
                info.sweep_limit_reached
            ),
            (0, 0, 0, false)
        );
    }
}

/// The decomposition of the Gramian stops at the pivot below `eps u^2`, with
/// `u` the machine epsilon. For an `eps` this small the product underflows
/// to zero; a pivot that is exactly zero, that of a term without weight, ends
/// the decomposition all the same.
fn weightless_terms_are_dropped_when_the_threshold_of_the_pivots_underflows<T: Literal>() {
    let eps = T::real_of(if T::EPSILON > 1.0e-10 {
        1.0e-32
    } else {
        1.0e-300
    });
    let mut solver = BalancedTruncation::<T>::new();

    let weightless = sum_of::<T>(&[((1.0, 0.5), (0.0, 0.0)), ((2.0, -1.0), (0.0, 0.0))]);
    for truncated in [
        solver.truncate(weightless.as_ref(), eps),
        solver.truncate_unchecked(weightless.as_ref(), eps),
        balanced_truncation(weightless.as_ref(), eps),
    ] {
        assert!(truncated.unwrap().as_ref().is_empty());
    }
    let info = solver.last_truncation().unwrap();
    assert_eq!((info.rrd_rank, info.retained_terms), (0, 0));

    // Two terms with a weight and two without: the sum of the two.
    let terms = [((1.0, 0.5), (1.0, 0.25)), ((3.0, -1.0), (0.5, 0.0))];
    let padded = sum_of::<T>(&[
        terms[0],
        ((2.0, -1.0), (0.0, 0.0)),
        terms[1],
        ((4.0, 0.0), (0.0, 0.0)),
    ]);
    let truncated = solver.truncate(padded.as_ref(), eps).unwrap();
    let info = solver.last_truncation().unwrap();
    assert_eq!((info.rrd_rank, info.retained_terms), (2, 2));
    let difference = largest_difference(sum_of::<T>(&terms).as_ref(), truncated.as_ref());
    assert!(
        difference <= 1.0e3 * T::EPSILON,
        "the sums differ by {difference:e}"
    );
}

fn an_eps_that_is_not_positive_and_finite_is_rejected<T: Literal>() {
    let sum = redundant_sum::<T>();
    let expected = Err(Error::InvalidParameter(Parameter::Eps));
    let mut solver = BalancedTruncation::<T>::new();

    for eps in [
        0.0,
        -0.0,
        -1.0e-3,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ] {
        let eps = T::real_of(eps);
        assert_eq!(solver.truncate(sum.as_ref(), eps), expected);
        assert_eq!(solver.last_truncation(), None);
        assert_eq!(balanced_truncation(sum.as_ref(), eps), expected);
    }
}

fn an_exponent_outside_the_right_half_plane_is_rejected<T: Literal>() {
    let mut solver = BalancedTruncation::<T>::new();
    let eps = T::real_of(1.0e-3);

    // On the imaginary axis, and the first of two in the left half-plane.
    let on_the_axis = sum_of::<T>(&[((1.0, 0.0), (1.0, 0.0)), ((0.0, 2.0), (1.0, 0.0))]);
    let to_the_left = sum_of::<T>(&[
        ((1.0, 0.0), (1.0, 0.0)),
        ((2.0, 1.0), (1.0, 0.0)),
        ((-0.5, 1.0), (1.0, 0.0)),
        ((-3.0, 0.0), (1.0, 0.0)),
    ]);

    assert_eq!(
        solver.truncate(on_the_axis.as_ref(), eps),
        Err(Error::ExponentNotInRightHalfPlane { index: 1 })
    );
    assert_eq!(
        solver.truncate(to_the_left.as_ref(), eps),
        Err(Error::ExponentNotInRightHalfPlane { index: 2 })
    );
    assert_eq!(
        balanced_truncation(to_the_left.as_ref(), eps),
        Err(Error::ExponentNotInRightHalfPlane { index: 2 })
    );
    assert_eq!(solver.last_truncation(), None);
}

fn a_negative_weight_is_rejected_for_a_real_scalar_only<T: Literal>() {
    // 2 e^{-x} - 0.5 e^{-3 x}, with a term of weight zero in front.
    let sum = sum_of::<T>(&[
        ((2.0, 0.0), (0.0, 0.0)),
        ((1.0, 0.0), (2.0, 0.0)),
        ((3.0, 0.0), (-0.5, 0.0)),
    ]);
    let eps = 1.0e3 * T::EPSILON;

    let truncated = balanced_truncation(sum.as_ref(), T::real_of(eps));

    if T::IS_REAL_SCALAR {
        assert_eq!(truncated, Err(Error::NegativeWeight { index: 2 }));
    } else {
        // The complex scalar truncates the same sum.
        let truncated = truncated.unwrap();
        assert_eq!(truncated.as_ref().len(), 2);
        let difference = largest_difference(sum.as_ref(), truncated.as_ref());
        assert!(difference <= eps, "the sums differ by {difference:e}");
    }
}

/// Two terms with finite exponents and weights whose Gramian overflows.
/// A number whose square overflows in the real type of `T`.
fn huge<T: Literal>() -> f64 {
    let largest = if T::EPSILON > 1.0e-10 {
        f64::from(f32::MAX)
    } else {
        f64::MAX
    };
    largest / 1.0e8
}

fn overflowing_sum<T: Literal>() -> ExponentialSum<T> {
    sum_of::<T>(&[
        ((1.0 / huge::<T>(), 0.0), (huge::<T>(), 0.0)),
        ((2.0 / huge::<T>(), 0.0), (huge::<T>(), 0.0)),
    ])
}

fn a_gramian_that_overflows_is_a_numerical_breakdown<T: Literal>() {
    let sum = overflowing_sum::<T>();
    let expected = Err(Error::NumericalBreakdown {
        stage: Stage::Truncation,
    });
    let mut solver = BalancedTruncation::<T>::new();
    let eps = T::real_of(1.0e-3);

    assert_eq!(solver.truncate(sum.as_ref(), eps), expected);
    assert_eq!(solver.last_truncation(), None);
    assert_eq!(solver.truncate_unchecked(sum.as_ref(), eps), expected);
    assert_eq!(balanced_truncation(sum.as_ref(), eps), expected);
}

/// Sums whose Gramian is finite and whose Hankel singular values are not:
/// the con-eigensolver squares them. Such a sum is not the empty sum.
fn hankel_singular_values_that_overflow_are_a_numerical_breakdown<T: Literal>() {
    let large = if T::EPSILON > 1.0e-10 {
        1.0e30
    } else {
        1.0e200
    };
    let expected = Err(Error::NumericalBreakdown {
        stage: Stage::Truncation,
    });
    let mut solver = BalancedTruncation::<T>::new();
    let sums = [
        sum_of::<T>(&[((1.0, 0.0), (large, 0.0))]),
        sum_of::<T>(&[((1.0, 0.5), (large, 0.0)), ((2.0, -1.0), (1.0, 0.0))]),
        sum_of::<T>(&[
            ((1.0, 0.5), (large, 0.0)),
            ((2.0, -1.0), (0.5 * large, 0.0)),
            ((3.0, 0.0), (1.0, 0.0)),
        ]),
    ];
    for sum in &sums {
        for eps in [1.0e-8, 1.0e-3, 0.5, 10.0] {
            let eps = T::real_of(eps);
            assert_eq!(solver.truncate(sum.as_ref(), eps), expected, "{sum:?}");
            assert_eq!(solver.last_truncation(), None);
            assert_eq!(solver.truncate_unchecked(sum.as_ref(), eps), expected);
            assert_eq!(balanced_truncation(sum.as_ref(), eps), expected);
        }
    }
}

fn the_solver_stays_usable_after_an_error<T: Literal>() {
    let sum = redundant_sum::<T>();
    let eps = T::real_of(1.0e3 * T::EPSILON);
    let mut solver = BalancedTruncation::<T>::new();
    let truncated = solver.truncate(sum.as_ref(), eps).unwrap();
    let info = *solver.last_truncation().unwrap();

    let failures = [
        solver.truncate(sum.as_ref(), T::real_of(0.0)),
        solver.truncate(overflowing_sum::<T>().as_ref(), eps),
        solver.truncate(sum_of::<T>(&[((-1.0, 0.0), (1.0, 0.0))]).as_ref(), eps),
    ];
    assert!(failures.iter().all(Result::is_err), "{failures:?}");
    assert_eq!(solver.last_truncation(), None);

    assert_eq!(solver.truncate(sum.as_ref(), eps).unwrap(), truncated);
    assert_eq!(solver.last_truncation(), Some(&info));
}

fn the_unchecked_truncation_agrees_with_the_checked_one_on_valid_input<T: Literal>() {
    let sum = redundant_sum::<T>();
    let eps = T::real_of(1.0e3 * T::EPSILON);
    let mut solver = BalancedTruncation::<T>::new();
    let truncated = solver.truncate(sum.as_ref(), eps).unwrap();
    let info = *solver.last_truncation().unwrap();

    assert_eq!(
        solver.truncate_unchecked(sum.as_ref(), eps).unwrap(),
        truncated
    );
    assert_eq!(solver.last_truncation(), Some(&info));
}

fn the_unchecked_truncation_still_checks_eps<T: Literal>() {
    let sum = redundant_sum::<T>();
    let mut solver = BalancedTruncation::<T>::new();

    for eps in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            solver.truncate_unchecked(sum.as_ref(), T::real_of(eps)),
            Err(Error::InvalidParameter(Parameter::Eps))
        );
        assert_eq!(solver.last_truncation(), None);
    }
}

/// Sums that violate the preconditions of the truncation: exponents on the
/// imaginary axis and in the left half-plane, negative weights, and both.
fn sums_outside_the_preconditions<T: Literal>() -> Vec<ExponentialSum<T>> {
    let mut sums = vec![
        sum_of::<T>(&[((0.0, 0.0), (1.0, 0.0))]),
        sum_of::<T>(&[((-1.0, 0.0), (1.0, 0.0))]),
        sum_of::<T>(&[((1.0, 0.0), (-1.0, 0.0))]),
        sum_of::<T>(&[((0.0, 1.0), (1.0, 0.0)), ((0.0, -1.0), (1.0, 0.0))]),
        sum_of::<T>(&[((1.0, 0.0), (1.0, 0.0)), ((-1.0, 0.0), (1.0, 0.0))]),
        sum_of::<T>(&[((1.0, 2.0), (1.0, 0.5)), ((-1.0, 2.0), (0.5, 1.0))]),
        sum_of::<T>(&[((1.0, 0.0), (-1.0, 0.0)), ((2.0, 0.0), (-2.0, 0.0))]),
        sum_of::<T>(&[
            ((1.0, 0.0), (1.0, 0.0)),
            ((-1.0, 0.0), (-1.0, 0.0)),
            ((0.0, 0.0), (0.0, 0.0)),
            ((2.0, 1.0), (3.0, -1.0)),
        ]),
        sum_of::<T>(&[
            ((-1.0 / huge::<T>(), 0.0), (huge::<T>(), 0.0)),
            ((1.0 / huge::<T>(), 0.0), (huge::<T>(), 0.0)),
        ]),
    ];
    // Forty terms scattered over both half-planes, with weights of both signs.
    let scattered: Vec<Term> = (0..40)
        .map(|k| {
            let t = f64::from(k);
            (
                ((0.37 * t).sin() * 3.0, (0.91 * t).cos() * 2.0),
                ((1.3 * t).cos(), (0.7 * t).sin()),
            )
        })
        .collect();
    sums.push(sum_of::<T>(&scattered));
    sums
}

fn the_unchecked_truncation_never_panics_and_returns_finite_sums_only<T: Literal>() {
    let mut solver = BalancedTruncation::<T>::new();

    for sum in sums_outside_the_preconditions::<T>() {
        for eps in [1.0e-3, 0.5, 10.0, 1.0e3 * T::EPSILON] {
            // It returns; whatever it returns as a sum is finite.
            match solver.truncate_unchecked(sum.as_ref(), T::real_of(eps)) {
                Ok(truncated) => {
                    let finite = |z: T| z.to_c64().is_finite();
                    assert!(
                        truncated
                            .as_ref()
                            .terms()
                            .all(|(a, w)| finite(a) && finite(w)),
                        "{truncated:?}"
                    );
                    let (kept, given): (usize, usize) =
                        (truncated.as_ref().len(), sum.as_ref().len());
                    assert!(kept <= given);
                    assert!(solver.last_truncation().is_some());
                }
                Err(error) => {
                    assert!(
                        matches!(
                            error,
                            Error::NumericalBreakdown {
                                stage: Stage::Truncation
                            } | Error::NoConvergence {
                                stage: Stage::Truncation
                            }
                        ),
                        "{error:?}"
                    );
                    assert_eq!(solver.last_truncation(), None);
                }
            }
        }
    }
}
