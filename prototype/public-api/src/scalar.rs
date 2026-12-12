//! PROTOTYPE: can the public scalar trait keep faer out of the public API?
//!
//! Issue #11 settled `Scalar: ComplexField<Real: RealField + Float> + Copy`.
//! If that trait is public as it stands, faer's `ComplexField` is a visible
//! supertrait and `T::Real` in every signature resolves through faer.
//!
//! Here the public trait carries its own `Real`, and faer's trait hangs off a
//! sealed supertrait that downstream crates cannot name.

use num_complex::Complex;
use num_traits::Float;

/// The associated real type, declared without faer.
pub trait RealOf {
    type Real: Float + Scalar + RealOf<Real = Self::Real>;
}

/// Sample scalar: implemented for exactly `f32`, `f64`, `Complex<f32>` and
/// `Complex<f64>`. Sealed.
pub trait Scalar: RealOf + sealed::Field + Copy + 'static {}

/// `Real<T>` in public signatures (plain `T::Real` is ambiguous inside the
/// crate, where faer's `ComplexField::Real` is also in scope).
pub type Real<T> = <T as RealOf>::Real;

mod sealed {
    use faer::traits::ComplexField;
    /// Internal view: the same type as a faer field, with the same `Real`.
    pub trait Field: super::RealOf + ComplexField<Real = <Self as super::RealOf>::Real> {}
}

macro_rules! impl_scalar {
    ($($t:ty),*) => {$(
        impl RealOf for $t { type Real = $t; }
        impl sealed::Field for $t {}
        impl Scalar for $t {}
        impl RealOf for Complex<$t> { type Real = $t; }
        impl sealed::Field for Complex<$t> {}
        impl Scalar for Complex<$t> {}
    )*};
}
impl_scalar!(f32, f64);

/// Internal kernels see faer's arithmetic through the sealed supertrait.
#[allow(dead_code)]
pub(crate) fn internal_kernel_sees_faer<T: Scalar>(a: T, b: T) -> Real<T> {
    use faer::traits::ComplexField;
    let p = faer::traits::MulByRef::mul_by_ref(&a, &b); // faer arithmetic through the sealed supertrait
    <T as ComplexField>::abs_impl(&p)
}
