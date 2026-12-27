//! Householder reflectors.

use num_traits::{Float, Zero};

use crate::prony::real_of;
use crate::scalar::{Real, Scalar};

/// A Householder reflector $I - \phi \\, v v^{\ast}$.
pub(crate) struct Reflector<T: Scalar> {
    /// The vector $v$ of the reflector.
    pub(crate) vector: Vec<T>,
    /// The factor $\phi$: two over the squared norm of `vector`.
    pub(crate) factor: Real<T>,
}

impl<T: Scalar> Reflector<T> {
    /// The reflector that maps the entries of `x` from `first` on to a
    /// multiple of the first of them, and leaves the others alone.
    pub(crate) fn new(x: &[T], first: usize) -> Self {
        let squared_norm = |x: &[T]| {
            let mut sum = Real::<T>::zero();
            for value in x {
                sum += value.abs2();
            }
            sum
        };
        let mut vector = x.to_vec();
        vector[..first].fill(T::zero_impl());
        let norm = Float::sqrt(squared_norm(&vector));
        let modulus = vector[first].abs();
        vector[first] = if modulus > Real::<T>::zero() {
            vector[first] + vector[first].div_real(modulus).mul_real(norm)
        } else {
            T::from_real(norm)
        };
        let size = squared_norm(&vector);
        let factor = if size > Real::<T>::zero() {
            real_of::<T>(2.0) / size
        } else {
            Real::<T>::zero()
        };
        Self { vector, factor }
    }

    /// Multiplies `matrix`, column-major, by the reflector on the left.
    pub(crate) fn apply_on_the_left(&self, matrix: &mut [T]) {
        for column in matrix.chunks_exact_mut(self.vector.len()) {
            let mut product = T::zero_impl();
            for (&value, v) in column.iter().zip(&self.vector) {
                product += v.conj() * value;
            }
            let product = product.mul_real(self.factor);
            for (value, &v) in column.iter_mut().zip(&self.vector) {
                *value -= product * v;
            }
        }
    }

    /// Multiplies `matrix`, column-major with `rows` rows, by the reflector
    /// on the right.
    pub(crate) fn apply_on_the_right(&self, matrix: &mut [T], rows: usize) {
        for i in 0..rows {
            let row = || (i..).step_by(rows).zip(&self.vector);
            let mut product = T::zero_impl();
            for (at, &v) in row() {
                product += matrix[at] * v;
            }
            let product = product.mul_real(self.factor);
            for (at, &v) in row() {
                matrix[at] -= product * v.conj();
            }
        }
    }
}
