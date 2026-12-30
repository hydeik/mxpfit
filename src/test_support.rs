//! What the test modules of the crate share: the four scalars as the tests
//! see them, the pseudo-random numbers of the tests that generate their input,
//! and the samples and Loewner matrices that the tests of the ESPIRA methods
//! compare with.
//!
//! The integration tests under `tests/`, which see the public API only,
//! have a module of their own with the same purpose, `tests/common/`.

use std::ops::Range;

use faer::Mat;
use num_complex::Complex;
use serde_json::Value;

use crate::allocations;
use crate::fixtures;
use crate::loewner::{LoewnerMatrices, LoewnerValues};
use crate::scalar::{ComplexOf, Real, Scalar};
use crate::storage::Storage;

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

/// Calls the generic function `$test` in each of the four scalars, with the
/// arguments that follow it.
macro_rules! in_all_scalars {
    ($test:ident $(, $argument:expr)*) => {
        $test::<f32>($($argument),*);
        $test::<num_complex::Complex<f32>>($($argument),*);
        $test::<f64>($($argument),*);
        $test::<num_complex::Complex<f64>>($($argument),*);
    };
}
pub(crate) use in_all_scalars;

/// Makes a module of four named tests of each generic function `$test`, one
/// for each scalar, so that the name of a test tells which scalar failed.
macro_rules! tests_in_all_scalars {
    ($($test:ident),* $(,)?) => {$(
        mod $test {
            #[test]
            fn f32() {
                super::$test::<f32>();
            }
            #[test]
            fn c32() {
                super::$test::<num_complex::Complex<f32>>();
            }
            #[test]
            fn f64() {
                super::$test::<f64>();
            }
            #[test]
            fn c64() {
                super::$test::<num_complex::Complex<f64>>();
            }
        }
    )*};
}
pub(crate) use tests_in_all_scalars;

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

/// Checks a measured `value`, in units of the machine epsilon of `T`, and
/// prints it.
pub(crate) fn assert_within<T: TestScalar>(what: &str, value: f64, tolerance: f64) {
    eprintln!("{what}, {}: {value:.2} of {tolerance}", T::TAG);
    assert!(value <= tolerance, "{what}, {}: {value}", T::TAG);
}

/// `samples`, with every part of every sample moved by one unit in the
/// last place, up or down.
fn perturbed<T: TestScalar>(samples: &[T], random: &mut Random) -> Vec<T> {
    let mut step = || if random.real() < 0.0 { -1.0 } else { 1.0 };
    samples
        .iter()
        .map(|x| {
            let x = x.to_c64();
            T::from_parts(
                x.re * (1.0 + step() * T::EPSILON),
                x.im * (1.0 + step() * T::EPSILON),
            )
        })
        .collect()
}

/// The samples of a trial: the `exact` ones in the first, and
/// [`perturbed`] ones after it.
pub(crate) fn samples_of_trial<T: TestScalar>(
    trial: usize,
    exact: &[T],
    random: &mut Random,
) -> Vec<T> {
    match trial {
        0 => exact.to_vec(),
        _ => perturbed(exact, random),
    }
}

/// The root of unity $e^{2 \pi i k / n}$, in double precision.
pub(crate) fn unit_root(n: usize, k: usize) -> C64 {
    let k = if 2 * k > n {
        k as f64 - n as f64
    } else {
        k as f64
    };
    C64::from_polar(1.0, 2.0 * std::f64::consts::PI * k / n as f64)
}

/// `x_l - x_k = x_k (x_(l - k) - 1)`; the plain difference has a
/// relative error of the order of `n` times the machine epsilon.
pub(crate) fn unit_root_difference(n: usize, l: usize, k: usize) -> C64 {
    let mut d = l as f64 - k as f64;
    if 2.0 * d.abs() > n as f64 {
        d -= n as f64 * d.signum();
    }
    let angle = 2.0 * std::f64::consts::PI * d / n as f64;
    unit_root(n, k) * C64::new(-2.0 * (angle / 2.0).sin().powi(2), angle.sin())
}

/// The `values` of all DFT frequencies as `matrices` has them.
pub(crate) fn all_values<T: TestScalar>(
    matrices: &LoewnerMatrices<T>,
    values: LoewnerValues,
) -> Vec<C64>
where
    ComplexOf<T>: TestScalar,
{
    let values = matrices.all_values(values);
    values.iter().map(|v| v.to_c64()).collect()
}

/// The Loewner matrix by its definition, in double precision: a row for
/// every DFT frequency that is no support point.
pub(crate) fn loewner_by_definition(values: &[C64], points: &[usize]) -> Mat<C64> {
    let n = values.len();
    let rows: Vec<usize> = (0..n).filter(|l| !points.contains(l)).collect();
    Mat::from_fn(rows.len(), points.len(), |i, j| {
        let (l, k) = (rows[i], points[j]);
        (values[l] - values[k]) / unit_root_difference(n, l, k)
    })
}

/// `sin(x) / x` at the spacing 1/16.
pub(crate) fn sinc<T: TestScalar>(n: usize) -> Vec<T> {
    (0..n)
        .map(|k| {
            let x = k as f64 / 16.0;
            T::from_parts(if k == 0 { 1.0 } else { x.sin() / x }, 0.0)
        })
        .collect()
}

/// `n` samples of noise, for which a selection needs every support point
/// there is room for.
pub(crate) fn noise<T: TestScalar>(random: &mut Random, n: usize) -> Vec<T> {
    (0..n).map(|_| random.scalar()).collect()
}

/// Functions whose Loewner matrices are hard to factorize: the name, a
/// maximum number of terms and the samples. Those of a complex scalar are
/// modulated, so that their DFT has no symmetry.
pub(crate) fn samples_of_functions<T: TestScalar>() -> Vec<(&'static str, usize, Vec<T>)> {
    use std::f64::consts::{PI, TAU};
    let sample = |n: usize, f: &dyn Fn(f64) -> f64| -> Vec<T> {
        (0..n)
            .map(|k| {
                let x = k as f64 / n as f64;
                let turn = if T::IS_REAL { 0.0 } else { 0.37 * TAU * x };
                T::from_c64(C64::from_polar(1.0, turn) * f(x))
            })
            .collect()
    };
    let dirichlet = |x: f64| match x {
        0.0 => 1.0,
        _ => (101.0 * PI * x).sin() / (101.0 * (PI * x).sin()),
    };
    vec![
        ("Dirichlet kernel", 60, sample(2000, &dirichlet)),
        (
            "Bessel function",
            48,
            sample(1030, &|x| libm::j0(100.0 * PI * x)),
        ),
        ("sinc", 48, sinc(1024)),
        // The support points become too many for the factorization of the
        // selection.
        ("noise", 45, noise(&mut Random(1796), 100)),
    ]
}

/// Compares the estimate `counted` with the bytes held for the value of `run`,
/// a kernel or a solver after a computation: their ratio lies in `bounds`.
pub(crate) fn assert_storage_is_close<R>(
    label: &str,
    counted: Storage,
    bounds: Range<f64>,
    run: impl Fn() -> R,
) {
    // The library of the matrix products keeps a buffer of the size of the
    // cache for each thread, from the first large product on.
    drop(run());
    let held = allocations::held_bytes(run);
    assert_ratio_is_within(label, counted, bounds, held);
}

/// Compares the estimate `counted` with the most bytes held at a time during
/// `run`, a whole computation: their ratio lies in `bounds`.
pub(crate) fn assert_storage_is_close_to_peak(
    label: &str,
    counted: Storage,
    bounds: Range<f64>,
    run: impl Fn(),
) {
    // The first run is not measured, as in `assert_storage_is_close`.
    run();
    let peak = allocations::peak_bytes(run);
    assert_ratio_is_within(label, counted, bounds, peak);
}

/// Checks the ratio of the estimate `counted` to the `measured` bytes, and
/// prints it.
fn assert_ratio_is_within(label: &str, counted: Storage, bounds: Range<f64>, measured: usize) {
    let ratio = counted.bytes().unwrap() as f64 / measured as f64;
    eprintln!("{label}: {ratio:.3}");
    assert!(bounds.contains(&ratio), "{label}: {ratio}");
}
