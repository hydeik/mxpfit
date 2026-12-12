//! PROTOTYPE (issue #11): the crate-local scalar abstraction.
//!
//! One trait, implemented for exactly `f32`, `f64`, `Complex<f32>` and
//! `Complex<f64>`. faer's `ComplexField` supplies the field arithmetic and the
//! real/complex relation (`T::Real` replaces `Eigen::NumTraits<T>::Real`,
//! `T::IS_REAL` replaces `IsComplex`). This trait adds:
//!
//! - `Copy`, so that kernels read `a * b / (x + y)` instead of clone/ref noise;
//! - by-value methods, so that kernels do not go through faer's by-reference
//!   `math_utils` helpers;
//! - `Real: Float`, so that elementary functions exist on the real type.

use faer::traits::{ComplexField, RealField};
use num_complex::Complex;
use num_traits::Float;

pub trait Scalar: ComplexField<Real: RealField + Float> + Copy {
    /// Short tag used in fixture names: `f32`, `c32`, `f64`, `c64`.
    const TAG: &'static str;

    fn zero() -> Self;
    fn one() -> Self;
    fn from_real(re: Self::Real) -> Self;
    fn real(self) -> Self::Real;
    fn imag(self) -> Self::Real;
    fn conj(self) -> Self;
    /// `|z|`; `hypot(re, im)` for a complex scalar, as `std::abs` in the oracle.
    fn abs(self) -> Self::Real;
    /// `|z|^2 = re^2 + im^2`.
    fn abs2(self) -> Self::Real;
    /// Componentwise product with a real number.
    fn mul_real(self, rhs: Self::Real) -> Self;
    /// Quotient `self / rhs`. For a complex scalar the variant is chosen by
    /// `DIV_MODE` (prototype only; see `main.rs`).
    fn cdiv(self, rhs: Self) -> Self;
}

/// PROTOTYPE switch for the complex division used by `Scalar::cdiv`:
/// 0 = num_complex `/`, 1 = num_complex `fdiv`, 2 = port of the oracle's.
/// PROTOTYPE counter: complex divisions whose divisor has `|w|^2` outside the
/// normal range, where the textbook formula of `/` loses accuracy or fails.
pub static RISKY_DIVS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
pub static DIV_MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

macro_rules! impl_scalar_real {
    ($t:ty, $tag:literal) => {
        impl Scalar for $t {
            const TAG: &'static str = $tag;

            #[inline(always)]
            fn zero() -> Self {
                0.0
            }
            #[inline(always)]
            fn one() -> Self {
                1.0
            }
            #[inline(always)]
            fn from_real(re: $t) -> Self {
                re
            }
            #[inline(always)]
            fn real(self) -> $t {
                self
            }
            #[inline(always)]
            fn imag(self) -> $t {
                0.0
            }
            #[inline(always)]
            fn conj(self) -> Self {
                self
            }
            #[inline(always)]
            fn abs(self) -> $t {
                <$t>::abs(self)
            }
            #[inline(always)]
            fn abs2(self) -> $t {
                self * self
            }
            #[inline(always)]
            fn mul_real(self, rhs: $t) -> Self {
                self * rhs
            }
            #[inline(always)]
            fn cdiv(self, rhs: Self) -> Self {
                self / rhs
            }
        }
    };
}

macro_rules! impl_scalar_complex {
    ($t:ty, $tag:literal, $ilogb:path, $scalbn:path) => {
        impl Scalar for Complex<$t> {
            const TAG: &'static str = $tag;

            #[inline(always)]
            fn zero() -> Self {
                Complex::new(0.0, 0.0)
            }
            #[inline(always)]
            fn one() -> Self {
                Complex::new(1.0, 0.0)
            }
            #[inline(always)]
            fn from_real(re: $t) -> Self {
                Complex::new(re, 0.0)
            }
            #[inline(always)]
            fn real(self) -> $t {
                self.re
            }
            #[inline(always)]
            fn imag(self) -> $t {
                self.im
            }
            #[inline(always)]
            fn conj(self) -> Self {
                Complex::new(self.re, -self.im)
            }
            #[inline(always)]
            fn abs(self) -> $t {
                self.re.hypot(self.im)
            }
            #[inline(always)]
            fn abs2(self) -> $t {
                self.re * self.re + self.im * self.im
            }
            #[inline(always)]
            fn mul_real(self, rhs: $t) -> Self {
                Complex::new(self.re * rhs, self.im * rhs)
            }
            #[inline]
            fn cdiv(self, rhs: Self) -> Self {
                let n2 = rhs.re * rhs.re + rhs.im * rhs.im;
                if !(n2 >= <$t>::MIN_POSITIVE && n2.is_finite()) {
                    RISKY_DIVS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                match DIV_MODE.load(std::sync::atomic::Ordering::Relaxed) {
                    0 => self / rhs,
                    1 => self.fdiv(rhs),
                    _ => {
                        // Port of compiler-rt `__divsc3` / `__divdc3`, which
                        // clang calls for `std::complex` division. The sums
                        // of products are fused, as in the Apple arm64 build.
                        let (a, b, mut c, mut d) = (self.re, self.im, rhs.re, rhs.im);
                        let mut ilogbw = 0;
                        let m = c.abs().max(d.abs());
                        if m.is_finite() && m != 0.0 {
                            ilogbw = $ilogb(m);
                            c = $scalbn(c, -ilogbw);
                            d = $scalbn(d, -ilogbw);
                        }
                        let denom = c.mul_add(c, d * d);
                        let re = a.mul_add(c, b * d);
                        let im = b.mul_add(c, -(a * d));
                        let x = $scalbn(re / denom, -ilogbw);
                        let y = $scalbn(im / denom, -ilogbw);
                        if x.is_nan() && y.is_nan() {
                            return <$t as DivNonFinite>::div_non_finite(a, b, c, d, denom, m);
                        }
                        Complex::new(x, y)
                    }
                }
            }
        }

        const _: () = {
            /// Cold path of the division: the C99 Annex G results for a zero
            /// divisor and for infinite operands, as in `__divsc3` / `__divdc3`.
            /// `c`, `d` are the scaled divisor, `m = max(|c|, |d|)` before scaling.
            #[cold]
            fn div_non_finite(a: $t, b: $t, c: $t, d: $t, denom: $t, m: $t) -> Complex<$t> {
                let one_if_inf = |v: $t| (if v.is_infinite() { 1.0 } else { 0.0 } as $t).copysign(v);
                if denom == 0.0 && (!a.is_nan() || !b.is_nan()) {
                    let inf = <$t>::INFINITY.copysign(c);
                    Complex::new(inf * a, inf * b)
                } else if (a.is_infinite() || b.is_infinite()) && c.is_finite() && d.is_finite() {
                    let (a, b) = (one_if_inf(a), one_if_inf(b));
                    Complex::new(
                        <$t>::INFINITY * a.mul_add(c, b * d),
                        <$t>::INFINITY * b.mul_add(c, -(a * d)),
                    )
                } else if m == <$t>::INFINITY && a.is_finite() && b.is_finite() {
                    let (c, d) = (one_if_inf(c), one_if_inf(d));
                    Complex::new(0.0 * a.mul_add(c, b * d), 0.0 * b.mul_add(c, -(a * d)))
                } else {
                    Complex::new(<$t>::NAN, <$t>::NAN)
                }
            }
            impl DivNonFinite for $t {
                fn div_non_finite(a: $t, b: $t, c: $t, d: $t, denom: $t, m: $t) -> Complex<$t> {
                    div_non_finite(a, b, c, d, denom, m)
                }
            }
        };
    };
}

trait DivNonFinite: Sized {
    fn div_non_finite(a: Self, b: Self, c: Self, d: Self, denom: Self, m: Self) -> Complex<Self>;
}

impl_scalar_real!(f32, "f32");
impl_scalar_real!(f64, "f64");
impl_scalar_complex!(f32, "c32", libm::ilogbf, libm::scalbnf);
impl_scalar_complex!(f64, "c64", libm::ilogb, libm::scalbn);
