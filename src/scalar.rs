//! The scalar types of the crate, the arithmetic the kernels share, and the
//! conversions between the scalars.

use std::fmt::Debug;

use num_complex::Complex;
use num_traits::{Float, NumCast, One, Zero};

/// A scalar type of the crate: `f32`, `f64`, [`Complex<f32>`] or
/// [`Complex<f64>`].
///
/// The trait is sealed: it is implemented for exactly these four types and
/// cannot be implemented outside the crate.
pub trait Scalar:
    sealed::Field<Real = <Self as Scalar>::Real> + Copy + Debug + PartialEq + Send + Sync + 'static
{
    /// The real type the scalar is built on: the type itself for `f32` and
    /// `f64`, the type of the real and imaginary parts for a complex scalar.
    type Real: Scalar<Real = <Self as Scalar>::Real> + PartialOrd;
}

/// The real type of the scalar `T`: `f32` for `f32` and `Complex<f32>`, `f64`
/// for `f64` and `Complex<f64>`.
pub type Real<T> = <T as Scalar>::Real;

pub(crate) use sealed::Field;

/// The complex scalar over the real type of `T`, as a scalar of the crate:
/// `Complex<Real<T>>`.
pub(crate) type ComplexOf<T> = <T as Field>::Complex;

/// The number `value` in the real type of the scalar `T`.
pub(crate) fn real_of<T: Scalar>(value: f64) -> Real<T> {
    <Real<T> as NumCast>::from(value).expect("a finite number converts")
}

/// The scalar `value` in the complex type.
pub(crate) fn to_complex<T: Scalar>(value: T) -> ComplexOf<T> {
    <ComplexOf<T> as Field>::from_re_im(value.real(), value.imag())
}

/// The scalar `value` in double precision; exact.
pub(crate) fn widen<T: Scalar>(value: T) -> Complex<f64> {
    let part = |x: Real<T>| <f64 as NumCast>::from(x).expect("a real scalar converts to `f64`");
    Complex::new(part(value.real()), part(value.imag()))
}

/// The scalar nearest to `value`, componentwise; a real scalar drops the
/// imaginary part.
pub(crate) fn narrow<T: Scalar>(value: Complex<f64>) -> T {
    let part = |x: f64| <Real<T> as NumCast>::from(x).expect("`f64` converts to a real scalar");
    T::from_re_im(part(value.re), part(value.im))
}

/// The square root of `z` as the oracle takes it of the weights
/// (`Eigen::Array::sqrt`): for a real scalar that of the real number, NaN
/// when it is negative; for a complex scalar the principal value by the
/// formulas of Eigen's `psqrt_complex`, in its order of operations.
///
/// With $l = |z|$ and $\rho = \sqrt{(|x| + l) / 2}$ the root of $z = x + i y$
/// is $\rho + i \, y / (2 \rho)$ for $x \ge 0$ and
/// $|y| / (2 \rho) + i \operatorname{sign}(y) \, \rho$ for $x < 0$.
pub(crate) fn sqrt<T: Scalar>(z: T) -> T {
    let (x, y) = (z.real(), z.imag());
    if T::IS_REAL {
        return T::from_real(Float::sqrt(x));
    }
    let zero: Real<T> = Zero::zero();
    let one: Real<T> = One::one();
    let half = one / (one + one);

    // The modulus, scaled by the larger component.
    let (abs_x, abs_y) = (Float::abs(x), Float::abs(y));
    let (larger, smaller) = (Float::max(abs_x, abs_y), Float::min(abs_x, abs_y));
    let modulus = if smaller == zero {
        larger
    } else {
        let ratio = smaller / larger;
        larger * Float::sqrt(Float::mul_add(ratio, ratio, one))
    };

    let rho = Float::sqrt(half * (abs_x + modulus));
    let eta = if larger == zero {
        zero
    } else {
        half * (y / rho)
    };
    if x < zero {
        T::from_re_im(Float::abs(eta), Float::copysign(rho, y))
    } else {
        T::from_re_im(rho, eta)
    }
}

mod sealed {
    use faer::traits::{ComplexField, RealField};
    use num_traits::Float;

    /// What the kernels see of a scalar: a field of faer, whose real type has
    /// the elementary functions of `num_traits::Float`, with the operations
    /// below taken by value.
    ///
    /// The trait cannot be named outside the crate, which seals
    /// [`Scalar`](super::Scalar) and keeps faer out of the public API
    /// (ADR 0002).
    pub trait Field:
        ComplexField<Real: RealField + Float> + crate::dense_decomposition::EigenvalueSolver + Copy
    {
        /// The complex scalar over the same real type: the type of the Prony
        /// roots and of the weights of a fit of samples of this scalar.
        type Complex: super::Scalar<Real = <Self as ComplexField>::Real>;
        /// The FFT pair for signals of this scalar.
        type Fft: crate::fft::FftPair<Self>;
        /// The scalar with real part `re` and imaginary part zero.
        fn from_real(re: Self::Real) -> Self;
        /// The scalar with real part `re` and imaginary part `im`; a real
        /// scalar drops `im`.
        fn from_re_im(re: Self::Real, im: Self::Real) -> Self;
        /// Real part.
        fn real(self) -> Self::Real;
        /// Imaginary part; zero for a real scalar.
        fn imag(self) -> Self::Real;
        /// Complex conjugate.
        fn conj(self) -> Self;
        /// Modulus; `hypot(re, im)` for a complex scalar, as `std::abs` in
        /// the oracle.
        fn abs(self) -> Self::Real;
        /// Squared modulus `re^2 + im^2`.
        fn abs2(self) -> Self::Real;
        /// Argument; `atan2(im, re)`, as `std::arg` in the oracle.
        fn arg(self) -> Self::Real;
        /// Exponential function.
        fn exp(self) -> Self;
        /// `true` unless a component is NaN or infinite.
        fn is_finite(self) -> bool;
        /// Componentwise product with a real number.
        fn mul_real(self, rhs: Self::Real) -> Self;
        /// Componentwise quotient by a real number, as the oracle divides a
        /// `std::complex` number by a real one.
        fn div_real(self, rhs: Self::Real) -> Self;
        /// The power of two of the larger of the moduli of the real and the
        /// imaginary part, as `ilogb` of C gives it: that part is
        /// $m \\, 2^p$ with $1 \\le m < 2$, also when it is subnormal. For
        /// a finite scalar that is not zero.
        fn ilogb(self) -> i32;
        /// Componentwise product with $2^n$, as `scalbn` of C: exact unless
        /// the result overflows or is subnormal, and also for a power of
        /// two that is not a number of the real type itself.
        fn scalbn(self, n: i32) -> Self;
        /// Quotient `self / rhs`.
        ///
        /// Every quotient of two scalars in the crate goes through this
        /// method. For a complex scalar it is a port of the division of the
        /// oracle (`__divsc3` and `__divdc3` of compiler-rt, with the sums of
        /// products fused), not the `/` or `fdiv` of `num_complex`, which
        /// round differently and lose the quotient when the squared modulus
        /// of the divisor overflows or underflows.
        fn div(self, rhs: Self) -> Self;
        /// Power with a real exponent, as `std::pow` in the oracle.
        ///
        /// For a complex scalar it is `exp(exponent * log(self))` as libc++
        /// evaluates it; the port holds for a finite, nonzero base.
        fn powf(self, exponent: Self::Real) -> Self;
    }
}

macro_rules! impl_real_scalar {
    ($real:ty, $ilogb:path, $scalbn:path) => {
        impl Scalar for $real {
            type Real = $real;
        }

        impl Field for $real {
            type Complex = Complex<$real>;
            type Fft = crate::fft::RealFftPair<$real>;

            #[inline(always)]
            fn from_real(re: $real) -> Self {
                re
            }
            #[inline(always)]
            fn from_re_im(re: $real, _im: $real) -> Self {
                re
            }
            #[inline(always)]
            fn real(self) -> $real {
                self
            }
            #[inline(always)]
            fn imag(self) -> $real {
                0.0
            }
            #[inline(always)]
            fn conj(self) -> Self {
                self
            }
            #[inline(always)]
            fn abs(self) -> $real {
                <$real>::abs(self)
            }
            #[inline(always)]
            fn abs2(self) -> $real {
                self * self
            }
            #[inline(always)]
            fn arg(self) -> $real {
                <$real>::atan2(0.0, self)
            }
            #[inline(always)]
            fn exp(self) -> Self {
                <$real>::exp(self)
            }
            #[inline(always)]
            fn is_finite(self) -> bool {
                <$real>::is_finite(self)
            }
            #[inline(always)]
            fn mul_real(self, rhs: $real) -> Self {
                self * rhs
            }
            #[inline(always)]
            fn div_real(self, rhs: $real) -> Self {
                self / rhs
            }
            #[inline(always)]
            fn ilogb(self) -> i32 {
                $ilogb(self)
            }
            #[inline(always)]
            fn scalbn(self, n: i32) -> Self {
                $scalbn(self, n)
            }
            #[inline(always)]
            fn div(self, rhs: Self) -> Self {
                self / rhs
            }
            #[inline(always)]
            fn powf(self, exponent: $real) -> Self {
                <$real>::powf(self, exponent)
            }
        }
    };
}

macro_rules! impl_complex_scalar {
    ($real:ty, $divide:ident, $ilogb:path, $scalbn:path) => {
        impl Scalar for Complex<$real> {
            type Real = $real;
        }

        impl Field for Complex<$real> {
            type Complex = Complex<$real>;
            type Fft = crate::fft::ComplexFftPair<$real>;

            #[inline(always)]
            fn from_real(re: $real) -> Self {
                Complex::new(re, 0.0)
            }
            #[inline(always)]
            fn from_re_im(re: $real, im: $real) -> Self {
                Complex::new(re, im)
            }
            #[inline(always)]
            fn real(self) -> $real {
                self.re
            }
            #[inline(always)]
            fn imag(self) -> $real {
                self.im
            }
            #[inline(always)]
            fn conj(self) -> Self {
                Complex::new(self.re, -self.im)
            }
            #[inline(always)]
            fn abs(self) -> $real {
                self.re.hypot(self.im)
            }
            #[inline(always)]
            fn abs2(self) -> $real {
                self.re * self.re + self.im * self.im
            }
            #[inline(always)]
            fn arg(self) -> $real {
                self.im.atan2(self.re)
            }
            #[inline(always)]
            fn exp(self) -> Self {
                Complex::exp(self)
            }
            #[inline(always)]
            fn is_finite(self) -> bool {
                self.re.is_finite() && self.im.is_finite()
            }
            #[inline(always)]
            fn mul_real(self, rhs: $real) -> Self {
                Complex::new(self.re * rhs, self.im * rhs)
            }
            #[inline(always)]
            fn div_real(self, rhs: $real) -> Self {
                Complex::new(self.re / rhs, self.im / rhs)
            }
            #[inline(always)]
            fn ilogb(self) -> i32 {
                $ilogb(self.re.abs().max(self.im.abs()))
            }
            #[inline(always)]
            fn scalbn(self, n: i32) -> Self {
                Complex::new($scalbn(self.re, n), $scalbn(self.im, n))
            }
            #[inline]
            fn div(self, rhs: Self) -> Self {
                $divide(self, rhs)
            }
            #[inline]
            fn powf(self, exponent: $real) -> Self {
                // `log(self)`, times the exponent, then the exponential
                // function of libc++.
                let re = exponent * self.re.hypot(self.im).ln();
                let im = exponent * self.im.atan2(self.re);
                if im == 0.0 {
                    return Complex::new(re.exp(), im);
                }
                let modulus = re.exp();
                Complex::new(modulus * im.cos(), modulus * im.sin())
            }
        }
    };
}

/// Complex division of the oracle: a port of `__divsc3` (single precision)
/// and `__divdc3` (double precision) of compiler-rt, which clang calls for
/// the quotient of two `std::complex` numbers.
///
/// The divisor is scaled by a power of two so that its squared modulus
/// neither overflows nor underflows, then the textbook formula is applied.
/// The sums of products are fused (`mul_add`), as the compiler contracts them
/// in the build of the oracle that produced the fixtures (Apple clang on
/// arm64); with them the quotient agrees with the oracle to the last bit.
macro_rules! complex_division {
    ($divide:ident, $non_finite:ident, $real:ty, $ilogb:path, $scalbn:path) => {
        #[inline]
        fn $divide(z: Complex<$real>, w: Complex<$real>) -> Complex<$real> {
            let (a, b, mut c, mut d) = (z.re, z.im, w.re, w.im);
            let mut ilogbw = 0;
            // `logb` of the larger component: finite unless that component
            // is zero, infinite or NaN.
            let m = c.abs().max(d.abs());
            if m.is_finite() && m != 0.0 {
                ilogbw = $ilogb(m);
                c = $scalbn(c, -ilogbw);
                d = $scalbn(d, -ilogbw);
            }
            let denom = c.mul_add(c, d * d);
            let re = $scalbn(a.mul_add(c, b * d) / denom, -ilogbw);
            let im = $scalbn(b.mul_add(c, -(a * d)) / denom, -ilogbw);
            if re.is_nan() && im.is_nan() {
                return $non_finite(a, b, c, d, denom, m);
            }
            Complex::new(re, im)
        }

        /// The quotient when the formula gives NaN in both components: the
        /// results of C99 Annex G for a zero divisor and for infinite
        /// operands. `c` and `d` are the scaled divisor, `m` the larger of
        /// their moduli before scaling.
        #[cold]
        fn $non_finite(
            a: $real,
            b: $real,
            c: $real,
            d: $real,
            denom: $real,
            m: $real,
        ) -> Complex<$real> {
            // 1 with the sign of `v` when `v` is infinite, else 0 with it.
            let boxed = |v: $real| (if v.is_infinite() { 1.0 } else { 0.0 } as $real).copysign(v);
            if denom == 0.0 && (!a.is_nan() || !b.is_nan()) {
                let infinity = <$real>::INFINITY.copysign(c);
                Complex::new(infinity * a, infinity * b)
            } else if (a.is_infinite() || b.is_infinite()) && c.is_finite() && d.is_finite() {
                let (a, b) = (boxed(a), boxed(b));
                Complex::new(
                    <$real>::INFINITY * a.mul_add(c, b * d),
                    <$real>::INFINITY * b.mul_add(c, -(a * d)),
                )
            } else if m == <$real>::INFINITY && a.is_finite() && b.is_finite() {
                let (c, d) = (boxed(c), boxed(d));
                Complex::new(0.0 * a.mul_add(c, b * d), 0.0 * b.mul_add(c, -(a * d)))
            } else {
                Complex::new(<$real>::NAN, <$real>::NAN)
            }
        }
    };
}

complex_division!(
    divide_c32,
    divide_non_finite_c32,
    f32,
    libm::ilogbf,
    libm::scalbnf
);
complex_division!(
    divide_c64,
    divide_non_finite_c64,
    f64,
    libm::ilogb,
    libm::scalbn
);

impl_real_scalar!(f32, libm::ilogbf, libm::scalbnf);
impl_real_scalar!(f64, libm::ilogb, libm::scalbn);
impl_complex_scalar!(f32, divide_c32, libm::ilogbf, libm::scalbnf);
impl_complex_scalar!(f64, divide_c64, libm::ilogb, libm::scalbn);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures;
    use crate::test_support::in_all_scalars;

    /// Compares `Field::div` with every quotient of a file written by
    /// `oracle/division_quotients.c`, bit for bit; NaN equals NaN, whatever
    /// its sign and payload.
    macro_rules! division_test {
        ($name:ident, $real:ty, $bits:ty, $file:literal) => {
            #[test]
            fn $name() {
                let Some(text) = fixtures::read_text($file) else {
                    return;
                };
                let same = |got: $real, expected: $real| {
                    got.to_bits() == expected.to_bits() || (got.is_nan() && expected.is_nan())
                };
                let mut classes = std::collections::BTreeMap::new();
                for line in text.lines() {
                    let mut fields = line.split(' ');
                    let class = fields.next().unwrap();
                    let v: Vec<$real> = fields
                        .map(|field| {
                            <$real>::from_bits(<$bits>::from_str_radix(field, 16).unwrap())
                        })
                        .collect();
                    assert_eq!(v.len(), 6, "{line}");
                    let (z, w) = (Complex::new(v[0], v[1]), Complex::new(v[2], v[3]));

                    let q = z.div(w);

                    assert!(
                        same(q.re, v[4]) && same(q.im, v[5]),
                        "{class}: {z:?} / {w:?} = {q:?}, compiler-rt gives ({:?}, {:?})",
                        v[4],
                        v[5]
                    );
                    *classes.entry(class).or_insert(0usize) += 1;
                }
                // Every class of operands was compared, in full.
                let classes: Vec<_> = classes.into_iter().collect();
                assert_eq!(
                    classes,
                    [
                        ("bits", 2000),
                        ("ordinary", 2000),
                        ("overflow", 2000),
                        ("special", 6561),
                        ("underflow", 2000)
                    ]
                );
            }
        };
    }

    division_test!(
        complex_division_in_single_precision_reproduces_compiler_rt,
        f32,
        u32,
        "division/quotients_f32.txt"
    );
    division_test!(
        complex_division_in_double_precision_reproduces_compiler_rt,
        f64,
        u64,
        "division/quotients_f64.txt"
    );

    #[test]
    fn power_with_a_real_exponent() {
        // (0.6 + 0.8i)^4 = -0.8432 - 0.5376i
        let p = Complex::new(0.6f64, 0.8).powf(4.0);
        assert!((p - Complex::new(-0.8432, -0.5376)).norm() < 1e-15, "{p:?}");
        let p = Complex::new(0.6f32, 0.8).powf(4.0);
        assert!((p - Complex::new(-0.8432, -0.5376)).norm() < 1e-6, "{p:?}");
        assert_eq!(Field::powf(2.0f64, 10.0), 1024.0);
        assert_eq!(Field::powf(2.0f32, 10.0), 1024.0);
    }

    fn the_square_root_is_the_principal_value<T: Scalar>() {
        let of = |re: f64, im: f64| -> T {
            T::from_re_im(NumCast::from(re).unwrap(), NumCast::from(im).unwrap())
        };
        assert_eq!(sqrt(of(0.0, 0.0)), of(0.0, 0.0));
        assert_eq!(sqrt(of(4.0, 0.0)), of(2.0, 0.0));
        if !T::IS_REAL {
            // (3 + 4i) = (2 + i)^2, (-3 - 4i) = (1 - 2i)^2, -4 = (2i)^2
            assert_eq!(sqrt(of(3.0, 4.0)), of(2.0, 1.0));
            assert_eq!(sqrt(of(-3.0, -4.0)), of(1.0, -2.0));
            assert_eq!(sqrt(of(-4.0, 0.0)), of(0.0, 2.0));
            assert_eq!(sqrt(of(0.0, 2.0)), of(1.0, 1.0));
        }
    }

    #[test]
    fn the_square_root_is_the_principal_value_in_all_scalars() {
        in_all_scalars!(the_square_root_is_the_principal_value);
    }

    #[test]
    fn real_division_is_the_plain_quotient() {
        assert_eq!(Field::div(1.0f32, 3.0), 1.0 / 3.0);
        assert_eq!(Field::div(1.0f64, 3.0), 1.0 / 3.0);
    }
}
