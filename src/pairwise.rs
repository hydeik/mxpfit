//! The long sums of a fit: inner products and squared norms by pairwise
//! summation.
//!
//! A sum over the $n$ entries of a vector in their order has a rounding
//! error that can grow in proportion to $n$: in single precision the squared
//! norm of a vector of $2^{19}$ entries was off by up to $8 \cdot 10^{-3}$,
//! and the Prony roots of a fit left the unit disk (issue #79). The error of
//! a pairwise sum grows with $\log n$.
//!
//! The norms of the Lanczos vectors, that of the starting vector, the inner
//! products of the spectral matrix and the norms of the columns of the
//! [updated QR factorization](crate::updated_qr) are taken here. No other sum
//! of a fit was found to matter.

use std::ops::AddAssign;

use num_traits::Float;

use crate::scalar::{Field, Real, Scalar};

/// Sums of at most this many terms are not divided.
const BASE_LEN: usize = 256;

/// The number of partial sums a base case is added up in, which the compiler
/// turns into vector instructions.
const LANES: usize = 16;

/// The inner product $x^{\ast} y$ by pairwise summation.
///
/// # Panics
///
/// If the lengths differ.
pub(crate) fn inner_product<T: Scalar>(x: &[T], y: &[T]) -> T {
    assert_eq!(x.len(), y.len());
    pairwise_sum(x, y, |x, y| x.conj() * y)
}

/// The squared Euclidean norm of `x` by pairwise summation.
pub(crate) fn squared_norm<T: Scalar>(x: &[T]) -> Real<T> {
    pairwise_sum(x, x, |x, _| x.abs2())
}

/// The Euclidean norm of `x` by pairwise summation.
pub(crate) fn norm<T: Scalar>(x: &[T]) -> Real<T> {
    Float::sqrt(squared_norm(x))
}

/// The sum of `term(x[i], y[i])` over the entries of two vectors of equal
/// length, in the precision of the vectors: the halves are summed apart and
/// added, down to [`BASE_LEN`] terms, which are summed in [`LANES`] partial
/// sums.
///
/// Rejected were (issue #87):
///
/// - accumulation in `f64`: the fits are no more accurate, a norm takes
///   twice the time, and it does nothing for a fit in `f64`;
/// - the lanes alone, without the halves: not accurate enough;
/// - compensated summation: ten times slower, and no more accurate, since
///   the products are rounded all the same;
/// - the norm of faer: as good, but there is no inner product to go with it.
fn pairwise_sum<T: Scalar, S: Field + AddAssign>(
    x: &[T],
    y: &[T],
    term: impl Fn(T, T) -> S + Copy,
) -> S {
    if x.len() > BASE_LEN {
        // The first half fills its lanes.
        let middle = (x.len() / 2).next_multiple_of(LANES);
        let (x_head, x_tail) = x.split_at(middle);
        let (y_head, y_tail) = y.split_at(middle);
        let mut sum = pairwise_sum(x_head, y_head, term);
        sum += pairwise_sum(x_tail, y_tail, term);
        return sum;
    }
    let mut lanes = [S::zero_impl(); LANES];
    let (x_chunks, y_chunks) = (x.chunks_exact(LANES), y.chunks_exact(LANES));
    let (x_rest, y_rest) = (x_chunks.remainder(), y_chunks.remainder());
    for (x, y) in x_chunks.zip(y_chunks) {
        for i in 0..LANES {
            lanes[i] += term(x[i], y[i]);
        }
    }
    let mut sum = S::zero_impl();
    for lane in lanes {
        sum += lane;
    }
    for (&x, &y) in x_rest.iter().zip(y_rest) {
        sum += term(x, y);
    }
    sum
}

#[cfg(test)]
mod tests {
    use num_complex::Complex;

    use super::*;
    use crate::test_support::{C64, Random, TestScalar};

    /// Vectors of small integers, whose sums are exact in every order: no
    /// term is left out or taken twice at the lengths where the sum is
    /// divided and where the lanes do not come out even.
    fn sums_of_integers_are_exact_at_every_length<T: TestScalar>() {
        let mut random = Random(0x5a1);
        for len in (0..=40).chain(250..=290).chain(505..=550).chain([4097]) {
            let mut draw = || -> Vec<T> {
                (0..len)
                    .map(|_| T::from_parts(random.sign() as f64, 2.0 * random.sign() as f64))
                    .collect()
            };
            let (x, y) = (draw(), draw());
            let mut product = C64::new(0.0, 0.0);
            let mut norm2 = 0.0;
            for (x, y) in x.iter().zip(&y) {
                product += x.to_c64().conj() * y.to_c64();
                norm2 += x.to_c64().norm_sqr();
            }

            assert_eq!(inner_product(&x, &y).to_c64(), product, "length {len}");
            assert_eq!(T::real_to_f64(squared_norm(&x)), norm2, "length {len}");
        }
    }

    #[test]
    fn sums_of_integers_are_exact_at_every_length_in_all_scalars() {
        sums_of_integers_are_exact_at_every_length::<f32>();
        sums_of_integers_are_exact_at_every_length::<Complex<f32>>();
        sums_of_integers_are_exact_at_every_length::<f64>();
        sums_of_integers_are_exact_at_every_length::<Complex<f64>>();
    }
}
