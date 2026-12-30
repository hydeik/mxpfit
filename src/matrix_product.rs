//! The matrix products of the crate, by faer.
//!
//! No other code should call the product of faer directly. What the callers do
//! not have to know about it stays here: it is run on the thread of the caller,
//! and it leaves the upper parts of the vector registers in use.
//!
//! The factors can be transposed or conjugated views. A product of two
//! matrices goes through a kernel of faer that allocates its packing buffers
//! when they are not small; a product with a single column does not.

use faer::linalg::matmul::matmul;
use faer::traits::Conjugate;
use faer::{Accum, MatMut, MatRef, Par};
use num_traits::One;

use crate::scalar::{Real, Scalar};
use crate::vector_state::zero_upper;

/// `out <- A B`. What `out` held does not matter.
///
/// # Panics
///
/// Panics if the shapes do not match.
pub(crate) fn assign_product<T: Scalar>(
    out: MatMut<'_, T>,
    a: MatRef<'_, impl Conjugate<Canonical = T>>,
    b: MatRef<'_, impl Conjugate<Canonical = T>>,
) {
    matmul(out, Accum::Replace, a, b, T::one_impl(), Par::Seq);
    zero_upper();
}

/// `out <- out - A B`.
///
/// # Panics
///
/// Panics if the shapes do not match.
pub(crate) fn subtract_product<T: Scalar>(
    out: MatMut<'_, T>,
    a: MatRef<'_, impl Conjugate<Canonical = T>>,
    b: MatRef<'_, impl Conjugate<Canonical = T>>,
) {
    let minus_one = T::from_real(-Real::<T>::one());
    matmul(out, Accum::Add, a, b, minus_one, Par::Seq);
    zero_upper();
}

#[cfg(test)]
mod tests {
    use faer::{Mat, mat};

    use super::*;
    use crate::test_support::{C64, TestScalar, in_all_scalars};

    fn scalars<T: TestScalar>(a: Mat<C64>) -> Mat<T> {
        Mat::from_fn(a.nrows(), a.ncols(), |i, j| T::from_c64(a[(i, j)]))
    }

    fn real(x: f64) -> C64 {
        C64::new(x, 0.0)
    }

    /// The numbers are small integers, so that the products are exact.
    fn a_product_replaces_or_is_subtracted<T: TestScalar>() {
        let a = scalars::<T>(mat![
            [real(1.0), real(2.0)],
            [real(0.0), real(-1.0)],
            [real(3.0), real(1.0)],
        ]);
        let b = scalars::<T>(mat![[real(2.0), real(1.0)], [real(-1.0), real(4.0)]]);
        let product = scalars::<T>(mat![
            [real(0.0), real(9.0)],
            [real(1.0), real(-4.0)],
            [real(5.0), real(7.0)],
        ]);
        let mut out = Mat::from_fn(3, 2, |_, _| T::from_parts(f64::NAN, 0.0));

        assign_product(out.as_mut(), a.as_ref(), b.as_ref());
        assert_eq!(out, product);

        let mut out = Mat::from_fn(3, 2, |_, _| T::from_parts(10.0, 0.0));
        subtract_product(out.as_mut(), a.as_ref(), b.as_ref());
        let difference = scalars::<T>(mat![
            [real(10.0), real(1.0)],
            [real(9.0), real(14.0)],
            [real(5.0), real(3.0)],
        ]);
        assert_eq!(out, difference);
    }

    #[test]
    fn a_product_replaces_or_is_subtracted_in_all_scalars() {
        in_all_scalars!(a_product_replaces_or_is_subtracted);
    }

    #[test]
    fn the_factors_can_be_adjoint_and_conjugated() {
        // (1 + i, 2)^H (i, 1 - i) = (1 - i) i + 2 (1 - i) = 3 - i
        let a = mat![[C64::new(1.0, 1.0)], [C64::new(2.0, 0.0)]];
        let b = mat![[C64::new(0.0, 1.0)], [C64::new(1.0, -1.0)]];
        let mut out = Mat::<C64>::zeros(1, 1);

        assign_product(out.as_mut(), a.adjoint(), b.as_ref());
        assert_eq!(out[(0, 0)], C64::new(3.0, -1.0));

        // (1 + i, 2)^T conj(i, 1 - i) = (1 + i) (-i) + 2 (1 + i) = 3 + i
        subtract_product(out.as_mut(), a.transpose(), b.conjugate());
        assert_eq!(out[(0, 0)], C64::new(0.0, -2.0));
    }
}
