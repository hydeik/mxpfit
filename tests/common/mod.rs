//! What the integration tests share: the four scalars as the tests see
//! them, written against the public API only, the instantiation of a
//! generic test for each of them, pseudo-random numbers, and what the tests
//! of a solver need whichever solver it is: samples, the evaluation of the
//! sum a fit returns, and checks of that sum.
//!
//! Every test binary includes the module and uses a part of it.
#![allow(dead_code, unused_macros)]

use mxpfit::{Complex, EspiraVariant, ExponentialSum, Grid, Real, Scalar};

pub type C64 = Complex<f64>;

/// All variants of `Espira`. The enum is `#[non_exhaustive]`, so that nothing
/// here fails to compile when one is missing; `variants` in the unit tests of
/// `src/espira.rs` does, and points here.
pub const ESPIRA_VARIANTS: [EspiraVariant; 4] = [
    EspiraVariant::I,
    EspiraVariant::II,
    EspiraVariant::FastI,
    EspiraVariant::FastII,
];

/// Conversion of test literals to the four scalars.
///
/// A name of a method must not be one the crate uses on its scalars
/// (`real`, `abs`, ...): on a generic `T` the call would be ambiguous.
pub trait Literal: Scalar {
    /// `true` for `f32` and `f64`.
    const IS_REAL_SCALAR: bool;
    /// Machine epsilon of the real type.
    const EPSILON: f64;
    fn real_of(x: f64) -> Real<Self>;
    /// `re + i im`; the imaginary part is dropped for a real scalar.
    fn of(re: f64, im: f64) -> Self;
    fn to_c64(self) -> Complex<f64>;
}

macro_rules! impl_literal {
    ($($real:ty),*) => {$(
        impl Literal for $real {
            const IS_REAL_SCALAR: bool = true;
            const EPSILON: f64 = <$real>::EPSILON as f64;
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
            const IS_REAL_SCALAR: bool = false;
            const EPSILON: f64 = <$real>::EPSILON as f64;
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

/// Instantiates a generic test for the four scalars. The file that calls it
/// has `Complex` in scope.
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

/// Numbers in `[-1, 1)` from a linear congruential generator, the same on
/// every platform.
pub struct Random(pub u64);

impl Random {
    pub fn real(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }

    /// A vector of scalars with such numbers as real and imaginary parts.
    /// Two numbers are drawn for a real scalar as well.
    pub fn vector<T: Literal>(&mut self, len: usize) -> Vec<T> {
        (0..len)
            .map(|_| {
                let re = self.real();
                let im = self.real();
                T::of(re, im)
            })
            .collect()
    }
}

/// An exponential sum in double precision, evaluated by the definition.
#[derive(Clone, Debug)]
pub struct Wide {
    pub exponents: Vec<C64>,
    pub weights: Vec<C64>,
}

impl Wide {
    pub fn of_terms(terms: &[(C64, C64)]) -> Self {
        Self {
            exponents: terms.iter().map(|term| term.0).collect(),
            weights: terms.iter().map(|term| term.1).collect(),
        }
    }

    pub fn len(&self) -> usize {
        self.exponents.len()
    }

    pub fn at(&self, x: f64) -> C64 {
        let mut value = C64::new(0.0, 0.0);
        for (a, w) in self.exponents.iter().zip(&self.weights) {
            value += w * (-a * x).exp();
        }
        value
    }

    /// The largest modulus of `samples[k] - f(x0 + k delta)`.
    pub fn max_error(&self, samples: &[C64], x0: f64, delta: f64) -> f64 {
        samples
            .iter()
            .enumerate()
            .map(|(k, sample)| (self.at(x0 + k as f64 * delta) - sample).norm())
            .fold(0.0, f64::max)
    }
}

/// What the tests of the fits need of a scalar beyond [`Literal`]: generic
/// code cannot name the sum of a fit as a sum of scalars.
pub trait Sample: Literal {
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

pub fn widen<T: Sample>(sum: ExponentialSum<T>) -> Wide {
    let (exponents, weights) = sum.into_parts();
    Wide {
        exponents: exponents.into_iter().map(T::to_c64).collect(),
        weights: weights.into_iter().map(T::to_c64).collect(),
    }
}

/// The terms `(exponent, weight)` of the sum the recovery tests sample: free
/// of conjugate pairs for a complex scalar; a real term and a conjugate
/// pair, which make a real function, for a real one.
pub fn known_terms<T: Sample>() -> Vec<(C64, C64)> {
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

/// The number of samples of [`known_samples`].
pub const N: usize = 200;
/// The first point and the spacing of the grid of [`grid`].
pub const X0: f64 = 0.5;
pub const DELTA: f64 = 0.5;

pub fn grid<T: Sample>() -> Grid<Real<T>> {
    Grid {
        x0: T::real_of(X0),
        delta: T::real_of(DELTA),
    }
}

/// A grid with the first point far to the right. The weights are scaled by
/// `exp(x0 a)`, which overflows there.
pub fn far_right<T: Literal>() -> Grid<Real<T>> {
    Grid {
        x0: T::real_of(1.0e30),
        delta: T::real_of(DELTA),
    }
}

/// The accuracy the tests ask of a fit.
pub fn eps<T: Sample>() -> f64 {
    if T::SINGLE { 1.0e-4 } else { 1.0e-10 }
}

/// `N` samples of the sum of [`known_terms`] on the grid of [`grid`].
pub fn known_samples<T: Sample>() -> Vec<T> {
    let sum = Wide::of_terms(&known_terms::<T>());
    (0..N)
        .map(|k| {
            let value = sum.at(X0 + k as f64 * DELTA);
            T::of(value.re, value.im)
        })
        .collect()
}

pub fn widened<T: Sample>(samples: &[T]) -> Vec<C64> {
    samples.iter().map(|x| x.to_c64()).collect()
}

/// `samples` times `scale`.
pub fn scaled<T: Sample>(samples: &[T], scale: f64) -> Vec<T> {
    widened(samples)
        .iter()
        .map(|z| T::of(z.re * scale, z.im * scale))
        .collect()
}

/// Every known term has a fitted term next to it, and the fitted terms
/// beyond those have negligible weights.
pub fn assert_recovered<T: Sample>(fitted: &Wide, what: &str) {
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

/// The largest error of `sum` on the grid of [`unit_grid`], relative to the
/// largest sample.
pub fn relative_error<T: Sample>(sum: &Wide, samples: &[T]) -> f64 {
    relative_error_on_grid(sum, samples, 0.0, 1.0)
}

/// The largest error of `sum` on the grid `x0 + k delta`, relative to the
/// largest sample.
pub fn relative_error_on_grid<T: Sample>(sum: &Wide, samples: &[T], x0: f64, delta: f64) -> f64 {
    let wide = widened(samples);
    let largest = wide.iter().map(|z| z.norm()).fold(0.0, f64::max);
    sum.max_error(&wide, x0, delta) / largest
}

/// The residual a fit reports is `error`, that of the sum it returned as
/// evaluated in double precision, up to the rounding errors of the residual.
pub fn assert_residual_is<T: Sample>(residual: f64, error: f64, what: &str) {
    assert!(
        (residual - error).abs() <= 1000.0 * T::EPSILON,
        "{what}, error {error:e}"
    );
}

pub fn unit_grid<T: Sample>() -> Grid<Real<T>> {
    Grid {
        x0: T::real_of(0.0),
        delta: T::real_of(1.0),
    }
}

/// Samples of [`known_samples`] with values that are not finite, and the
/// index of the first of them.
pub fn non_finite_samples<T: Sample>() -> Vec<(Vec<T>, usize)> {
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

/// `n` samples of the undamped mode `i^(q k)`, without a rounding error: the
/// constant for `q = 0`, `i^k` for `q = 1` and `(-1)^k` for `q = 2`.
pub fn undamped_mode<T: Sample>(quarter_turns: usize, n: usize) -> Vec<T> {
    let powers = [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)];
    (0..n)
        .map(|k| {
            let (re, im) = powers[quarter_turns * k % 4];
            T::of(re, im)
        })
        .collect()
}

/// `n` real samples `sum_j c_j r_j^k cos(phi_j k)` for the terms
/// `(c, r, phi)`.
pub fn real_modes<T: Sample>(terms: &[(f64, f64, f64)], n: usize) -> Vec<T> {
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

/// `n` samples of the sum of the modes `z^k`, one for every modulus in
/// `moduli`: real for a real scalar, with distinct arguments for a complex
/// one.
pub fn modes<T: Sample>(moduli: &[f64], n: usize) -> Vec<T> {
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

/// The 32 samples `scale * (0.5^k + 0.9^k)`, real for every scalar.
pub fn two_modes<T: Sample>(scale: f64) -> Vec<T> {
    (0..32)
        .map(|k| T::of(scale * (0.5f64.powi(k) + 0.9f64.powi(k)), 0.0))
        .collect()
}

/// The weights of `fitted` are `2^p` times those of `base`, exactly, up to
/// one smallest subnormal number for a component that is subnormal.
pub fn assert_weights_are_scaled_by_a_power_of_two<T: Sample>(fitted: &Wide, base: &Wide, p: i32) {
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
