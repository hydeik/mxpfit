//! The singular value decomposition of faer, with the singular values in
//! descending order.

use faer::diag::DiagMut;
use faer::dyn_stack::MemStack;
use faer::linalg::svd::{self, SvdError, SvdParams};
use faer::perm::swap_cols_idx;
use faer::reborrow::ReborrowMut;
use faer::{MatMut, MatRef, Par, Spec};

use crate::scalar::Scalar;
use crate::vector_state::zero_upper;

/// The singular value decomposition `A = U S V^H` by [`svd::svd`], with the
/// singular values in descending order and the singular vectors asked for in
/// the same order. `stack` has to satisfy [`svd::svd_scratch`].
///
/// faer 0.24.4 can return the singular values out of order when it computes
/// them by divide and conquer, which it does from the order 128 on: values
/// close to the smallest normal number of the scalar then come before larger
/// ones. The decomposition itself is right (issue #124). Every caller in the
/// crate takes the dominant singular values from the front, so none should
/// call the function of faer directly.
///
/// Singular values that are not finite are left for the caller to detect;
/// their order is then unspecified.
pub(crate) fn sorted_svd<T: Scalar>(
    a: MatRef<'_, T>,
    singular_values: &mut [T],
    mut u: Option<MatMut<'_, T>>,
    mut v: Option<MatMut<'_, T>>,
    stack: &mut MemStack,
    params: Spec<SvdParams, T>,
) -> Result<(), SvdError> {
    let decomposition = svd::svd(
        a,
        DiagMut::from_slice_mut(singular_values),
        u.rb_mut(),
        v.rb_mut(),
        Par::Seq,
        stack,
        params,
    );
    zero_upper();
    decomposition?;
    sort_descending(singular_values, u, v);
    Ok(())
}

/// The parameters of the decomposition of a Hankel matrix or a Loewner matrix:
/// the defaults of faer, without the QR factorization it puts before the
/// decomposition of an elongated matrix.
///
/// That factorization (faer 0.24.4) skips a column whose remaining norm is
/// below a threshold proportional to the machine epsilon and to the number of
/// rows left. For a short window and a long signal in single precision the
/// threshold is a few per cent of the norm of the column and more, and the
/// directions dropped belong to the samples (issue #91).
pub(crate) fn svd_params_without_qr<T: Scalar>() -> Spec<SvdParams, T> {
    let mut params = Spec::<SvdParams, T>::default();
    params.config.qr_ratio_threshold = f64::INFINITY;
    params
}

/// Sorts `singular_values` in descending order, and the leading columns of
/// `u` and `v` with them. Values in order are only read once.
fn sort_descending<'a, T: Scalar>(
    singular_values: &mut [T],
    mut u: Option<MatMut<'a, T>>,
    mut v: Option<MatMut<'a, T>>,
) {
    if singular_values
        .windows(2)
        .all(|pair| pair[0].real() >= pair[1].real())
    {
        return;
    }
    // By selection, which moves the fewest columns.
    for i in 0..singular_values.len() {
        let mut largest = i;
        for k in i + 1..singular_values.len() {
            if singular_values[k].real() > singular_values[largest].real() {
                largest = k;
            }
        }
        if largest != i {
            singular_values.swap(i, largest);
            for vectors in [&mut u, &mut v].into_iter().flatten() {
                swap_cols_idx(vectors.rb_mut(), i, largest);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use faer::Mat;
    use faer::dyn_stack::MemBuffer;
    use faer::linalg::svd::ComputeSvdVectors;

    use super::*;
    use crate::test_support::{C64, TestScalar};

    #[test]
    fn values_out_of_order_are_sorted_with_their_vectors() {
        let mut values = [3.0, 0.0, 5.0, 1.0];
        // Column j holds the value it belongs to; the last column of `v`
        // belongs to none.
        let mut u = Mat::from_fn(2, 4, |i, j| values[j] + 10.0 * i as f64);
        let mut v = Mat::from_fn(5, 5, |i, j| {
            values.get(j).copied().unwrap_or(-1.0) + 10.0 * i as f64
        });

        sort_descending(&mut values, Some(u.as_mut()), Some(v.as_mut()));

        assert_eq!(values, [5.0, 3.0, 1.0, 0.0]);
        for (j, value) in [5.0, 3.0, 1.0, 0.0, -1.0].into_iter().enumerate() {
            assert_eq!(v[(4, j)], value + 40.0);
            if j < 4 {
                assert_eq!(u[(1, j)], value + 10.0);
            }
        }
    }

    /// The Hankel matrix of `x^2 exp(-x^2/2)` on `[0, 20)`, whose singular
    /// values faer returns out of order in single precision.
    fn a_hankel_matrix_with_a_tail_of_small_values_is_decomposed<T: TestScalar>() {
        for order in [128, 256] {
            let a = Mat::<T>::from_fn(order, order, |i, j| {
                let x = 10.0 * (i + j) as f64 / order as f64;
                T::from_parts(x * x * (-x * x / 2.0).exp(), 0.0)
            });
            let thin = ComputeSvdVectors::Thin;
            let params = Spec::<SvdParams, T>::default();
            let mut buffer = MemBuffer::new(svd::svd_scratch::<T>(
                order,
                order,
                thin,
                thin,
                Par::Seq,
                params,
            ));
            let mut s = vec![T::zero_impl(); order];
            let mut u = Mat::<T>::zeros(order, order);
            let mut v = Mat::<T>::zeros(order, order);

            sorted_svd(
                a.as_ref(),
                &mut s,
                Some(u.as_mut()),
                Some(v.as_mut()),
                MemStack::new(&mut buffer),
                params,
            )
            .unwrap();

            let s: Vec<f64> = s.iter().map(|x| x.to_c64().re).collect();
            assert!(s.windows(2).all(|pair| pair[0] >= pair[1]), "{s:?}");
            for i in 0..order {
                for j in 0..order {
                    let product: C64 = (0..order)
                        .map(|k| u[(i, k)].to_c64() * s[k] * v[(j, k)].to_c64().conj())
                        .sum();
                    let error = (product - a[(i, j)].to_c64()).norm();
                    assert!(error <= 50.0 * T::EPSILON * s[0], "({i}, {j}): {error:e}");
                }
            }
        }
    }

    #[test]
    fn a_hankel_matrix_with_a_tail_of_small_values_is_decomposed_in_all_scalars() {
        a_hankel_matrix_with_a_tail_of_small_values_is_decomposed::<f32>();
        a_hankel_matrix_with_a_tail_of_small_values_is_decomposed::<num_complex::Complex<f32>>();
        a_hankel_matrix_with_a_tail_of_small_values_is_decomposed::<f64>();
        a_hankel_matrix_with_a_tail_of_small_values_is_decomposed::<C64>();
    }
}
