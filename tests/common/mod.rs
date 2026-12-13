//! What the integration tests share: the four scalars as the tests see
//! them, written against the public API only, the instantiation of a
//! generic test for each of them, and pseudo-random numbers.
//!
//! Every test binary includes the module and uses a part of it.
#![allow(dead_code)]

use mxpfit::{Complex, Real, Scalar};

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
