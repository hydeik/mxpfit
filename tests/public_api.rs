//! The foundation of the public API, used as a downstream crate uses it.
//!
//! Nothing here names an item of faer: scalars are named through `Scalar`
//! and `Real`, complex numbers through the re-exported `Complex`
//! (ADR 0002).

use mxpfit::{Complex, Error, ExponentialSum, ExponentialSumRef, Parameter, Real, Scalar, Stage};

/// `ExponentialSum<T>` is `Send` (and `Sync`) for the four scalars; checked
/// when the test is compiled.
const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<ExponentialSum<f32>>();
    assert_send_sync::<ExponentialSum<Complex<f32>>>();
    assert_send_sync::<ExponentialSum<f64>>();
    assert_send_sync::<ExponentialSum<Complex<f64>>>();
    assert_send_sync::<ExponentialSumRef<'static, f32>>();
    assert_send_sync::<ExponentialSumRef<'static, Complex<f32>>>();
    assert_send_sync::<ExponentialSumRef<'static, f64>>();
    assert_send_sync::<ExponentialSumRef<'static, Complex<f64>>>();
    assert_send_sync::<Error>();
};

/// Conversion of test literals to the four scalars, written against the
/// public API only.
trait Literal: Scalar {
    fn real_of(x: f64) -> Real<Self>;
    /// `re + i im`; the imaginary part is dropped for a real scalar.
    fn of(re: f64, im: f64) -> Self;
    fn to_c64(self) -> Complex<f64>;
}

macro_rules! impl_literal {
    ($($real:ty),*) => {$(
        impl Literal for $real {
            fn real_of(x: f64) -> $real {
                x as $real
            }
            fn of(re: f64, _im: f64) -> Self {
                re as $real
            }
            fn to_c64(self) -> Complex<f64> {
                Complex::new(f64::from(self), 0.0)
            }
        }
        impl Literal for Complex<$real> {
            fn real_of(x: f64) -> $real {
                x as $real
            }
            fn of(re: f64, im: f64) -> Self {
                Complex::new(re as $real, im as $real)
            }
            fn to_c64(self) -> Complex<f64> {
                Complex::new(f64::from(self.re), f64::from(self.im))
            }
        }
    )*};
}
impl_literal!(f32, f64);

/// Instantiates a generic test for the four scalars.
macro_rules! for_all_scalars {
    ($($test:ident),* $(,)?) => {$(
        mod $test {
            #[test]
            fn f32() {
                super::$test::<f32>();
            }
            #[test]
            fn c32() {
                super::$test::<super::Complex<f32>>();
            }
            #[test]
            fn f64() {
                super::$test::<f64>();
            }
            #[test]
            fn c64() {
                super::$test::<super::Complex<f64>>();
            }
        }
    )*};
}

for_all_scalars!(
    a_sum_gives_back_its_exponents_and_weights,
    exponents_and_weights_of_different_lengths_are_rejected,
    a_non_finite_exponent_or_weight_is_rejected,
    eval_agrees_with_a_direct_evaluation,
    eval_into_evaluates_at_every_point,
    eval_into_rejects_an_output_slice_of_another_length,
    an_empty_sum_is_zero_everywhere,
    sort_by_dominance_ratio_puts_the_dominant_terms_first,
    merge_equal_exponents_adds_the_weights_of_equal_exponents,
    retain_keeps_the_terms_the_predicate_accepts,
);

/// The sum `2 e^{-(1 + 2i) x} + (0.5 - i) e^{-(3 - i) x} - 1.5 e^{-0.25 x}`
/// (without the imaginary parts for a real scalar).
fn three_terms<T: Literal>() -> (Vec<T>, Vec<T>) {
    (
        vec![T::of(1.0, 2.0), T::of(3.0, -1.0), T::of(0.25, 0.0)],
        vec![T::of(2.0, 0.0), T::of(0.5, -1.0), T::of(-1.5, 0.0)],
    )
}

fn a_sum_gives_back_its_exponents_and_weights<T: Literal>() {
    let (exponents, weights) = three_terms::<T>();

    let sum = ExponentialSum::new(exponents.clone(), weights.clone()).unwrap();
    let view = sum.as_ref();

    assert_eq!(view.len(), 3);
    assert!(!view.is_empty());
    assert_eq!(view.exponents(), &exponents[..]);
    assert_eq!(view.weights(), &weights[..]);
    let terms: Vec<(T, T)> = view.terms().collect();
    assert_eq!(terms[1], (exponents[1], weights[1]));
    assert_eq!(terms.len(), 3);
    // A view over the caller's slices is the same sum.
    let borrowed = ExponentialSumRef::new(&exponents, &weights).unwrap();
    assert_eq!(borrowed, view);
    assert_eq!(borrowed.to_owned(), sum);
    assert_eq!(sum.into_parts(), (exponents, weights));
}

fn exponents_and_weights_of_different_lengths_are_rejected<T: Literal>() {
    let (exponents, weights) = three_terms::<T>();
    let expected = Error::LengthMismatch {
        expected: 3,
        found: 2,
    };

    assert_eq!(
        ExponentialSumRef::new(&exponents, &weights[..2]).unwrap_err(),
        expected
    );
    assert_eq!(
        ExponentialSum::new(exponents, weights[..2].to_vec()).unwrap_err(),
        expected
    );
}

fn a_non_finite_exponent_or_weight_is_rejected<T: Literal>() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        // (bad value, in the weights?, index)
        let mut cases = vec![(T::of(bad, 0.0), false, 1), (T::of(bad, 0.0), true, 2)];
        if T::of(0.0, 1.0) != T::of(0.0, 0.0) {
            // Complex scalar: a non-finite imaginary part alone.
            cases.push((T::of(1.0, bad), false, 0));
            cases.push((T::of(1.0, bad), true, 1));
        }
        for (value, in_weights, index) in cases {
            let (mut exponents, mut weights) = three_terms::<T>();
            if in_weights {
                weights[index] = value;
            } else {
                exponents[index] = value;
            }
            let expected = Error::NonFinite { index };

            assert_eq!(
                ExponentialSumRef::new(&exponents, &weights).unwrap_err(),
                expected
            );
            assert_eq!(
                ExponentialSum::new(exponents, weights).unwrap_err(),
                expected
            );
        }
    }
}

/// The first non-finite term is reported, whichever of its two values it is.
#[test]
fn the_index_of_the_first_non_finite_term_is_reported() {
    let exponents = [1.0, 2.0, f64::NAN];
    let weights = [1.0, f64::INFINITY, 1.0];

    let error = ExponentialSumRef::new(&exponents, &weights).unwrap_err();

    assert_eq!(error, Error::NonFinite { index: 1 });
}

/// `sum_j w_j exp(-a_j x)`, evaluated in double precision complex arithmetic
/// written out here.
fn direct<T: Literal>(exponents: &[T], weights: &[T], x: f64) -> Complex<f64> {
    let mut value = Complex::new(0.0, 0.0);
    for (a, w) in exponents.iter().zip(weights) {
        let (a, w) = (a.to_c64(), w.to_c64());
        let modulus = (-a.re * x).exp();
        let phase = -a.im * x;
        let e = Complex::new(modulus * phase.cos(), modulus * phase.sin());
        value += Complex::new(w.re * e.re - w.im * e.im, w.re * e.im + w.im * e.re);
    }
    value
}

/// Bound on the rounding error of an evaluation of [`three_terms`] in the
/// precision of `T`.
fn eval_tolerance<T: Literal>() -> f64 {
    // The scalar is single precision when 1 + 1e-10 rounds to 1.
    let single = T::real_of(1.0 + 1.0e-10) == T::real_of(1.0);
    if single { 1.0e-5 } else { 1.0e-14 }
}

fn eval_agrees_with_a_direct_evaluation<T: Literal>() {
    let (exponents, weights) = three_terms::<T>();
    let sum = ExponentialSum::new(exponents.clone(), weights.clone()).unwrap();

    for x in [0.0, 0.125, 1.0, 2.5, -0.5] {
        let value = sum.as_ref().eval(T::real_of(x)).to_c64();

        let expected = direct(&exponents, &weights, x);
        assert!(
            (value - expected).norm() <= eval_tolerance::<T>(),
            "x = {x}: {value} against {expected}"
        );
    }
}

fn eval_into_evaluates_at_every_point<T: Literal>() {
    let (exponents, weights) = three_terms::<T>();
    let sum = ExponentialSumRef::new(&exponents, &weights).unwrap();
    let xs = [T::real_of(0.0), T::real_of(0.5), T::real_of(4.0)];
    let mut values = [T::of(7.0, 7.0); 3];

    sum.eval_into(&xs, &mut values).unwrap();

    assert_eq!(values, [sum.eval(xs[0]), sum.eval(xs[1]), sum.eval(xs[2])]);
}

fn eval_into_rejects_an_output_slice_of_another_length<T: Literal>() {
    let (exponents, weights) = three_terms::<T>();
    let sum = ExponentialSumRef::new(&exponents, &weights).unwrap();
    let xs = [T::real_of(0.0), T::real_of(0.5), T::real_of(4.0)];
    let mut values = [T::of(7.0, 7.0); 2];

    let error = sum.eval_into(&xs, &mut values).unwrap_err();

    assert_eq!(
        error,
        Error::LengthMismatch {
            expected: 3,
            found: 2
        }
    );
    assert_eq!(values, [T::of(7.0, 7.0); 2]);
}

fn an_empty_sum_is_zero_everywhere<T: Literal>() {
    let sum = ExponentialSum::<T>::new(Vec::new(), Vec::new()).unwrap();

    assert!(sum.as_ref().is_empty());
    assert_eq!(sum.as_ref().len(), 0);
    assert_eq!(sum.as_ref().eval(T::real_of(1.5)), T::of(0.0, 0.0));
}

fn sort_by_dominance_ratio_puts_the_dominant_terms_first<T: Literal>() {
    // Ratios |w| / |Re a|: 2, 0.5, 6, 2 (the last ties with the first).
    let mut sum = ExponentialSum::new(
        vec![
            T::of(1.0, 2.0),
            T::of(-3.0, 1.0),
            T::of(0.25, 0.0),
            T::of(0.5, 9.0),
        ],
        vec![
            T::of(2.0, 0.0),
            T::of(-1.5, 0.0),
            T::of(1.5, 0.0),
            T::of(-1.0, 0.0),
        ],
    )
    .unwrap();

    sum.sort_by_dominance_ratio();

    // Equal ratios keep their order.
    let (exponents, weights) = sum.into_parts();
    assert_eq!(
        exponents,
        [
            T::of(0.25, 0.0),
            T::of(1.0, 2.0),
            T::of(0.5, 9.0),
            T::of(-3.0, 1.0)
        ]
    );
    assert_eq!(
        weights,
        [
            T::of(1.5, 0.0),
            T::of(2.0, 0.0),
            T::of(-1.0, 0.0),
            T::of(-1.5, 0.0)
        ]
    );
}

fn merge_equal_exponents_adds_the_weights_of_equal_exponents<T: Literal>() {
    // The exponents at 0, 2 and 4 agree to a relative 1e-4; the one at 3 is
    // 1 % away from the one at 1.
    let exponents = vec![
        T::of(2.0, 1.0),
        T::of(0.5, 0.0),
        T::of(2.0001, 1.0),
        T::of(0.505, 0.0),
        T::of(2.0, 1.0001),
    ];
    let weights = vec![
        T::of(1.0, 1.0),
        T::of(8.0, 0.0),
        T::of(2.0, -1.0),
        T::of(16.0, 0.0),
        T::of(4.0, 0.5),
    ];
    let mut sum = ExponentialSum::new(exponents.clone(), weights.clone()).unwrap();

    sum.merge_equal_exponents(T::real_of(1.0e-3));

    let view = sum.as_ref();
    assert_eq!(view.len(), 3);
    // Terms come out by decreasing modulus of the exponent.
    assert_eq!(view.weights()[0], T::of(7.0, 0.5));
    assert_eq!(view.weights()[1], T::of(16.0, 0.0));
    assert_eq!(view.weights()[2], T::of(8.0, 0.0));
    assert_eq!(view.exponents()[1], T::of(0.505, 0.0));
    assert_eq!(view.exponents()[2], T::of(0.5, 0.0));
    // The exponent of a merged term is one of those it replaces.
    assert!(
        [exponents[0], exponents[2], exponents[4]].contains(&view.exponents()[0]),
        "{:?}",
        view.exponents()[0]
    );
    // The function is the same up to the tolerance of the merge.
    let x = 0.75;
    let merged = view.eval(T::real_of(x)).to_c64();
    let original = direct(&exponents, &weights, x);
    assert!((merged - original).norm() <= 1.0e-3 * original.norm());

    // A tolerance of zero merges only exponents that are equal.
    let mut sum = ExponentialSum::new(exponents.clone(), weights).unwrap();
    sum.merge_equal_exponents(T::real_of(0.0));
    assert_eq!(
        sum.as_ref().len(),
        if exponents[0] == exponents[4] { 4 } else { 5 }
    );
}

/// A merge that would leave a non-finite weight is not carried out, so the
/// values of a sum stay finite.
#[test]
fn merge_equal_exponents_keeps_terms_apart_when_their_weights_overflow() {
    let mut sum = ExponentialSum::new(vec![1.0, 1.0, 2.0], vec![f64::MAX, f64::MAX, 1.0]).unwrap();

    sum.merge_equal_exponents(1.0e-12);

    assert_eq!(sum.as_ref().len(), 3);
    assert!(sum.as_ref().weights().iter().all(|w| w.is_finite()));
}

fn retain_keeps_the_terms_the_predicate_accepts<T: Literal>() {
    let (exponents, weights) = three_terms::<T>();
    let mut sum = ExponentialSum::new(exponents.clone(), weights.clone()).unwrap();

    // Drops the middle term, the only one with a weight of real part 0.5.
    sum.retain(|_exponent, weight| weight.to_c64().re != 0.5);

    assert_eq!(
        sum.into_parts(),
        (
            vec![exponents[0], exponents[2]],
            vec![weights[0], weights[2]]
        )
    );
}

#[test]
fn errors_describe_themselves() {
    let cases: [(Error, &str); 10] = [
        (
            Error::InvalidDimensions {
                n_samples: usize::MAX,
                window_len: 1,
                max_terms: 1,
            },
            &format!(
                "invalid dimensions (n_samples = {}, window_len = 1, max_terms = 1): \
                 the storage of a solver of these dimensions cannot be allocated",
                usize::MAX
            ),
        ),
        (
            Error::InvalidDimensions {
                n_samples: 10,
                window_len: 5,
                max_terms: 7,
            },
            "invalid dimensions (n_samples = 10, window_len = 5, max_terms = 7): \
             1 <= max_terms <= min(window_len, n_samples - window_len + 1) is required",
        ),
        (
            Error::LengthMismatch {
                expected: 3,
                found: 2,
            },
            "a slice has length 2 where 3 is expected",
        ),
        (
            Error::NonFinite { index: 4 },
            "the input value at index 4 is NaN or infinite",
        ),
        (
            Error::InvalidParameter(Parameter::Eps),
            "eps is not a positive finite number",
        ),
        (
            Error::InvalidParameter(Parameter::StartVector),
            "the starting vector has norm zero",
        ),
        (
            Error::ExponentNotInRightHalfPlane { index: 1 },
            "the exponent at index 1 has a non-positive real part",
        ),
        (
            Error::NegativeWeight { index: 0 },
            "the weight at index 0 of a real-valued sum is negative",
        ),
        (
            Error::NoConvergence {
                stage: Stage::PronyRoots,
            },
            "the computation of the Prony roots did not converge",
        ),
        (
            Error::NumericalBreakdown {
                stage: Stage::Truncation,
            },
            "the truncation produced a non-finite exponent or weight",
        ),
    ];

    for (error, message) in cases {
        assert_eq!(error.to_string(), message);
        // It is a `std::error::Error`, without a source.
        let boxed: Box<dyn std::error::Error + Send + Sync> = Box::new(error);
        assert!(boxed.source().is_none());
    }
    assert_eq!(
        Error::InvalidParameter(Parameter::Delta).to_string(),
        "delta is not a positive finite number"
    );
    assert_eq!(
        Error::InvalidParameter(Parameter::X0).to_string(),
        "x0 is not finite"
    );
    assert_eq!(
        Error::NoConvergence {
            stage: Stage::Weights
        }
        .to_string(),
        "the solve for the weights did not converge"
    );
}

/// Generic code of a downstream crate needs nothing but `Scalar` and `Real`.
#[test]
fn generic_code_is_written_against_scalar_and_real() {
    fn value_at_zero<T: Scalar>(sum: ExponentialSumRef<'_, T>, zero: Real<T>) -> T {
        sum.eval(zero)
    }
    let exponents = [Complex::new(1.0f32, 1.0), Complex::new(2.0, -1.0)];
    let weights = [Complex::new(0.5f32, 0.25), Complex::new(1.0, -2.0)];
    let sum = ExponentialSumRef::new(&exponents, &weights).unwrap();

    assert_eq!(value_at_zero(sum, 0.0), Complex::new(1.5, -1.75));
}
