//! PROTOTYPE (issue #12): what replaces `MatrixFreeGEMV` and Eigen's
//! `operator*` overloading. The Lanczos kernel needs `A x` and `A^H x` and
//! nothing else, so the seam is a trait with those two products.
//!
//! The methods take `&mut self`: a matrix-free operator owns work buffers
//! (the C++ `HankelMatrix` marks them `mutable`).

use faer::Mat;

use crate::scalar::Scalar;

pub trait LinearOperator<T: Scalar> {
    fn nrows(&self) -> usize;
    fn ncols(&self) -> usize;
    /// `y <- A x`
    fn apply(&mut self, x: &[T], y: &mut [T]);
    /// `y <- A^H x`
    fn apply_adjoint(&mut self, x: &[T], y: &mut [T]);
}

/// Dense matrix as an operator (plain ESPRIT, tests).
impl<T: Scalar> LinearOperator<T> for Mat<T> {
    fn nrows(&self) -> usize {
        Mat::nrows(self)
    }
    fn ncols(&self) -> usize {
        Mat::ncols(self)
    }
    fn apply(&mut self, x: &[T], y: &mut [T]) {
        y.fill(T::zero());
        for (j, &xj) in x.iter().enumerate() {
            for (yi, &a) in y.iter_mut().zip(self.col_as_slice(j)) {
                *yi = *yi + a * xj;
            }
        }
    }
    fn apply_adjoint(&mut self, x: &[T], y: &mut [T]) {
        for (j, yj) in y.iter_mut().enumerate() {
            let mut s = T::zero();
            for (&a, &xi) in self.col_as_slice(j).iter().zip(x) {
                s = s + a.conj() * xi;
            }
            *yj = s;
        }
    }
}
