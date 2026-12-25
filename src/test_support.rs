//! What the test modules of the crate share: the four scalars as the tests
//! see them, and the pseudo-random numbers of the tests that generate their
//! input.
//!
//! The integration tests under `tests/`, which see the public API only,
//! have a module of their own with the same purpose, `tests/common/`.

use faer::Mat;
use num_complex::Complex;
use serde_json::Value;

use crate::fixtures;
use crate::scalar::{Real, Scalar};

pub(crate) type C64 = Complex<f64>;

/// A scalar of the tests: read from a fixture, made from numbers in double
/// precision and widened to double precision for a comparison.
///
/// A name of a method must not be one of the sealed trait of the scalars
/// (`real`, `abs`, `from_re_im`, ...): on a generic `T` the call would be
/// ambiguous.
pub(crate) trait TestScalar: Scalar {
    /// Suffix of the fixture files of the scalar: `"f32"`, `"c32"`, `"f64"`
    /// or `"c64"`.
    const TAG: &'static str;
    /// The machine epsilon of the real type.
    const EPSILON: f64;
    /// The scalar nearest to `z`; the imaginary part is dropped for a real
    /// scalar.
    fn from_c64(z: C64) -> Self;
    fn to_c64(self) -> C64;
    /// The scalar a fixture stores as `value`, rounded to this type.
    fn from_fixture(value: &Value) -> Self;
    fn real_from_f64(x: f64) -> Real<Self>;
    fn real_to_f64(x: Real<Self>) -> f64;

    /// The scalar nearest to `re + i im`; the imaginary part is dropped for
    /// a real scalar.
    fn from_parts(re: f64, im: f64) -> Self {
        Self::from_c64(C64::new(re, im))
    }
}

macro_rules! impl_test_scalar {
    ($real:ty, $real_tag:literal, $complex_tag:literal) => {
        impl TestScalar for $real {
            const TAG: &'static str = $real_tag;
            const EPSILON: f64 = <$real>::EPSILON as f64;
            fn from_c64(z: C64) -> Self {
                z.re as $real
            }
            fn to_c64(self) -> C64 {
                Complex::new(self as f64, 0.0)
            }
            fn from_fixture(value: &Value) -> Self {
                fixtures::real(value).unwrap() as $real
            }
            fn real_from_f64(x: f64) -> $real {
                x as $real
            }
            fn real_to_f64(x: $real) -> f64 {
                x as f64
            }
        }

        impl TestScalar for Complex<$real> {
            const TAG: &'static str = $complex_tag;
            const EPSILON: f64 = <$real>::EPSILON as f64;
            fn from_c64(z: C64) -> Self {
                Complex::new(z.re as $real, z.im as $real)
            }
            fn to_c64(self) -> C64 {
                Complex::new(self.re as f64, self.im as f64)
            }
            fn from_fixture(value: &Value) -> Self {
                Self::from_c64(fixtures::complex(value).unwrap())
            }
            fn real_from_f64(x: f64) -> $real {
                x as $real
            }
            fn real_to_f64(x: $real) -> f64 {
                x as f64
            }
        }
    };
}

impl_test_scalar!(f32, "f32", "c32");
impl_test_scalar!(f64, "f64", "c64");

/// The deviation of the squared norm of `x` from one, in units of the machine
/// epsilon of the scalar. The sum is compensated (Neumaier), so that its own
/// rounding errors do not count for a long vector in double precision.
pub(crate) fn unit_norm_defect<T: TestScalar>(x: &[T]) -> f64 {
    let mut sum = -1.0f64;
    let mut compensation = 0.0;
    for term in x.iter().map(|x| x.to_c64().norm_sqr()) {
        let next = sum + term;
        compensation += if sum.abs() >= term.abs() {
            (sum - next) + term
        } else {
            (term - next) + sum
        };
        sum = next;
    }
    (sum + compensation).abs() / T::EPSILON
}

/// Numbers from a linear congruential generator (the multiplier and the
/// increment of Knuth's MMIX), the same on every platform.
pub(crate) struct Random(pub(crate) u64);

impl Random {
    /// The next state; its high bits are the random ones.
    pub(crate) fn next_state(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }

    /// A number in `[-1, 1)`.
    pub(crate) fn real(&mut self) -> f64 {
        (self.next_state() >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }

    /// One of -1, 0 and 1.
    pub(crate) fn sign(&mut self) -> i64 {
        ((self.next_state() >> 33) % 3) as i64 - 1
    }

    /// A scalar with the real and, for a complex one, the imaginary part in
    /// `[-1, 1)`. Two numbers are drawn for a real scalar as well.
    pub(crate) fn scalar<T: TestScalar>(&mut self) -> T {
        let re = self.real();
        let im = self.real();
        T::from_parts(re, im)
    }

    /// A matrix of such scalars, drawn column by column.
    pub(crate) fn matrix<T: TestScalar>(&mut self, nrows: usize, ncols: usize) -> Mat<T> {
        let mut matrix = Mat::from_fn(nrows, ncols, |_, _| T::from_parts(0.0, 0.0));
        for j in 0..ncols {
            for i in 0..nrows {
                matrix[(i, j)] = self.scalar();
            }
        }
        matrix
    }
}
