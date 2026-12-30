//! The singular value decompositions and the eigenvalue solves of a fit, and
//! the eigenvalue decomposition of a truncation, by faer.
//!
//! [`SvdWorkspace`] and [`EigenvalueWorkspace`] take a matrix and the stage of
//! the fit it belongs to, and lend the result. They own the buffers of the
//! result and the scratch memory of faer, which grow to the largest size
//! needed and are kept. [`symmetric_eigen`] takes the same and returns a result
//! of its own; it keeps no buffers. What the callers do not have to know about
//! faer stays here:
//!
//! - its singular values can come out of order;
//! - its QR factorization in front of the decomposition of an elongated matrix
//!   loses directions, and is skipped;
//! - it reports a matrix that is not finite as a lack of convergence;
//! - it leaves the upper parts of the vector registers in use.
//!
//! No code of a fit should call the singular value decomposition of faer
//! directly: every caller takes the dominant singular values from the front,
//! and the order in which faer returns them cannot be relied on.

use faer::diag::DiagMut;
use faer::dyn_stack::{MemBuffer, MemStack, StackReq};
use faer::linalg::evd::{self, ComputeEigenvectors};
use faer::linalg::svd::{self, ComputeSvdVectors, SvdParams};
use faer::traits::ComplexField;
use faer::{Mat, MatMut, MatRef, Par, Spec};
use num_complex::Complex;
use num_traits::{Float, One, Zero};

use crate::error::{Error, Stage};
use crate::scalar::{Field, Real, Scalar, sqrt};
use crate::scratch::{Scratch, refill};
use crate::storage::Storage;
use crate::vector_state::zero_upper;

/// The singular vectors to compute, for a matrix of the shape `rows x cols`
/// with `size = min(rows, cols)` singular values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SingularVectors {
    /// The `size` right singular vectors that belong to a singular value.
    Right,
    /// All `cols` right singular vectors. With fewer rows than columns those
    /// after the first `size` span the null space of a matrix of full rank.
    FullRight,
    /// The `size` left and the `size` right singular vectors.
    ThinBoth,
}

impl SingularVectors {
    /// The left and the right vectors, as faer is asked for them.
    fn request(self) -> (ComputeSvdVectors, ComputeSvdVectors) {
        match self {
            Self::Right => (ComputeSvdVectors::No, ComputeSvdVectors::Thin),
            Self::FullRight => (ComputeSvdVectors::No, ComputeSvdVectors::Full),
            Self::ThinBoth => (ComputeSvdVectors::Thin, ComputeSvdVectors::Thin),
        }
    }

    /// The number of left and of right vectors of a `rows x cols` matrix.
    fn counts(self, rows: usize, cols: usize) -> (usize, usize) {
        let size = rows.min(cols);
        match self {
            Self::Right => (0, size),
            Self::FullRight => (0, cols),
            Self::ThinBoth => (size, size),
        }
    }
}

/// A singular value decomposition $A = U S V^{\ast}$.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Svd<'a, T: Scalar> {
    /// The singular values, in descending order.
    pub(crate) values: &'a [Real<T>],
    /// The left singular vectors, in the order of the values; without columns
    /// unless they were asked for.
    pub(crate) u: MatRef<'a, T>,
    /// The right singular vectors, in the order of the values.
    pub(crate) v: MatRef<'a, T>,
}

/// The singular value decomposition of matrices of any shape, with its
/// storage.
#[derive(Debug)]
pub(crate) struct SvdWorkspace<T: Scalar> {
    /// The singular values as faer returns them.
    diagonal: Vec<T>,
    values: Vec<Real<T>>,
    /// The singular vectors, column-major.
    u: Vec<T>,
    v: Vec<T>,
    scratch: Scratch,
}

impl<T: Scalar> SvdWorkspace<T> {
    /// Empty storage; nothing is allocated.
    pub(crate) fn new() -> Self {
        Self {
            diagonal: Vec::new(),
            values: Vec::new(),
            u: Vec::new(),
            v: Vec::new(),
            scratch: Scratch::new(),
        }
    }

    /// The large buffers for a matrix of the shape `rows x cols`: those of the
    /// singular vectors and the scratch memory. The matrix itself is the
    /// caller's.
    pub(crate) fn storage(rows: usize, cols: usize, vectors: SingularVectors) -> Storage {
        let size = rows.min(cols);
        let (u_cols, v_cols) = vectors.counts(rows, cols);
        // faer reduces the matrix to bidiagonal form, computes the singular
        // vectors of the bidiagonal matrix, on one side or on both, and needs
        // real matrices for their computation by divide and conquer. A wide
        // matrix is transposed, and the right vectors are then on the side
        // that takes a matrix more.
        let (sides, real_matrices) = match vectors {
            SingularVectors::ThinBoth => (2, 4),
            _ if cols > rows => (1, 3),
            _ => (1, 2),
        };
        // For a complex scalar, the singular vectors of the bidiagonal matrix
        // as real numbers.
        let real_matrices = real_matrices + if T::IS_REAL { 0 } else { sides };
        Storage::new()
            .matrices::<T>(1, rows, u_cols)
            .matrices::<T>(1, cols, v_cols)
            .matrices::<T>(1, rows, cols)
            .matrices::<T>(sides, size, size)
            .matrices::<Real<T>>(real_matrices, size, size)
    }

    /// The scratch memory faer asks for.
    fn scratch_req(rows: usize, cols: usize, vectors: SingularVectors) -> StackReq {
        let (left, right) = vectors.request();
        let params = params_without_qr::<T>();
        svd::svd_scratch::<T>(rows, cols, left, right, Par::Seq, params)
    }

    /// The number of bytes of the scratch memory, for the tests of the storage
    /// estimates.
    #[cfg(test)]
    fn scratch_bytes(rows: usize, cols: usize, vectors: SingularVectors) -> usize {
        Self::scratch_req(rows, cols, vectors).size_bytes()
    }

    /// The singular value decomposition of `matrix`, with the singular
    /// `vectors` asked for.
    ///
    /// # Errors
    ///
    /// At the stage `stage`, [`Error::NumericalBreakdown`] when `matrix` or
    /// the result is not finite, and [`Error::NoConvergence`] when the
    /// decomposition fails.
    pub(crate) fn compute(
        &mut self,
        matrix: MatRef<'_, T>,
        vectors: SingularVectors,
        stage: Stage,
    ) -> Result<Svd<'_, T>, Error> {
        let (rows, cols) = matrix.shape();
        let size = rows.min(cols);
        check_finite_matrix(matrix, stage)?;
        let (u_cols, v_cols) = vectors.counts(rows, cols);
        let zero = T::zero_impl();
        refill(&mut self.diagonal, size, zero);
        refill(&mut self.u, rows * u_cols, zero);
        refill(&mut self.v, cols * v_cols, zero);
        let u = MatMut::from_column_major_slice_mut(&mut self.u, rows, u_cols);
        let v = MatMut::from_column_major_slice_mut(&mut self.v, cols, v_cols);
        let decomposition = svd::svd(
            matrix,
            DiagMut::from_slice_mut(&mut self.diagonal),
            (u_cols > 0).then_some(u),
            Some(v),
            Par::Seq,
            self.scratch.stack(Self::scratch_req(rows, cols, vectors)),
            params_without_qr::<T>(),
        );
        zero_upper();
        decomposition.map_err(|_| Error::NoConvergence { stage })?;
        // Before the sort, which needs values that can be compared.
        if ![&self.diagonal, &self.u, &self.v]
            .into_iter()
            .all(|entries| entries.iter().all(|x| x.is_finite()))
        {
            return Err(Error::NumericalBreakdown { stage });
        }
        sort_descending(
            &mut self.diagonal,
            &mut [(&mut self.u, rows), (&mut self.v, cols)],
        );
        self.values.clear();
        self.values.extend(self.diagonal.iter().map(|x| x.real()));
        Ok(Svd {
            values: &self.values,
            u: MatRef::from_column_major_slice(&self.u, rows, u_cols),
            v: MatRef::from_column_major_slice(&self.v, cols, v_cols),
        })
    }
}

/// The eigenvalues of square matrices, with their storage.
#[derive(Debug)]
pub(crate) struct EigenvalueWorkspace<T: Scalar> {
    eigenvalues: Vec<Complex<Real<T>>>,
    scratch: Scratch,
}

impl<T: Scalar> EigenvalueWorkspace<T> {
    /// Empty storage; nothing is allocated.
    pub(crate) fn new() -> Self {
        Self {
            eigenvalues: Vec::new(),
            scratch: Scratch::new(),
        }
    }

    /// The large buffers for a matrix of the order `order`: the two matrices
    /// of that order in the scratch memory. The matrix itself is the caller's.
    pub(crate) fn storage(order: usize) -> Storage {
        Storage::new().matrices::<T>(2, order, order)
    }

    /// The eigenvalues of the square `matrix`, in the order in which they are
    /// computed. For a real scalar they are real or in exact conjugate pairs.
    ///
    /// # Errors
    ///
    /// At the stage `stage`, [`Error::NumericalBreakdown`] when `matrix` or an
    /// eigenvalue is not finite, and [`Error::NoConvergence`] when the solve
    /// fails. No finite matrix is known on which it does.
    pub(crate) fn compute(
        &mut self,
        matrix: MatRef<'_, T>,
        stage: Stage,
    ) -> Result<&[Complex<Real<T>>], Error> {
        check_finite_matrix(matrix, stage)?;
        let zero = Real::<T>::zero();
        refill(
            &mut self.eigenvalues,
            matrix.ncols(),
            Complex::new(zero, zero),
        );
        T::eigenvalues(matrix, &mut self.eigenvalues, &mut self.scratch, stage)?;
        let finite = |z: &Complex<Real<T>>| Float::is_finite(z.re) && Float::is_finite(z.im);
        if !self.eigenvalues.iter().all(finite) {
            return Err(Error::NumericalBreakdown { stage });
        }
        Ok(&self.eigenvalues)
    }
}

/// The eigenvalue solver of faer for the matrices of a scalar, a part of the
/// sealed side of [`Scalar`]. The caller is [`EigenvalueWorkspace`].
pub trait EigenvalueSolver: ComplexField {
    /// Writes the eigenvalues of the square `matrix` to `eigenvalues`, or
    /// fails with [`Error::NoConvergence`] at the stage `stage`.
    fn eigenvalues(
        matrix: MatRef<'_, Self>,
        eigenvalues: &mut [Complex<Self::Real>],
        scratch: &mut Scratch,
        stage: Stage,
    ) -> Result<(), Error>;
}

macro_rules! impl_eigenvalue_solver {
    ($real:ty) => {
        impl EigenvalueSolver for $real {
            fn eigenvalues(
                matrix: MatRef<'_, Self>,
                eigenvalues: &mut [Complex<$real>],
                scratch: &mut Scratch,
                stage: Stage,
            ) -> Result<(), Error> {
                let (n, no, par) = (matrix.nrows(), ComputeEigenvectors::No, Par::Seq);
                let part = StackReq::new::<$real>(n);
                let stack = scratch.stack(StackReq::all_of(&[
                    part,
                    part,
                    evd::evd_scratch::<$real>(n, no, no, par, Default::default()),
                ]));
                let (mut re, stack) = stack.make_with(n, |_| 0.0);
                let (mut im, stack) = stack.make_with(n, |_| 0.0);
                let decomposition = evd::evd_real(
                    matrix,
                    DiagMut::from_slice_mut(&mut re),
                    DiagMut::from_slice_mut(&mut im),
                    None,
                    None,
                    par,
                    stack,
                    Default::default(),
                );
                zero_upper();
                decomposition.map_err(|_| Error::NoConvergence { stage })?;
                for (value, (&re, &im)) in eigenvalues.iter_mut().zip(re.iter().zip(im.iter())) {
                    *value = Complex::new(re, im);
                }
                Ok(())
            }
        }

        impl EigenvalueSolver for Complex<$real> {
            fn eigenvalues(
                matrix: MatRef<'_, Self>,
                eigenvalues: &mut [Complex<$real>],
                scratch: &mut Scratch,
                stage: Stage,
            ) -> Result<(), Error> {
                let (n, no, par) = (matrix.nrows(), ComputeEigenvectors::No, Par::Seq);
                let req = evd::evd_scratch::<Self>(n, no, no, par, Default::default());
                let decomposition = evd::evd_cplx(
                    matrix,
                    DiagMut::from_slice_mut(eigenvalues),
                    None,
                    None,
                    par,
                    scratch.stack(req),
                    Default::default(),
                );
                zero_upper();
                decomposition.map_err(|_| Error::NoConvergence { stage })
            }
        }
    };
}

impl_eigenvalue_solver!(f32);
impl_eigenvalue_solver!(f64);

/// The eigenvalues and eigenvectors of the symmetric `matrix` $A$, which is not
/// self-adjoint for a complex scalar: $A = V \\Lambda V^{T}$ with
/// $V^{T} V = I$.
///
/// For a real scalar it is the self-adjoint eigenvalue decomposition, which
/// reads the lower triangle of the matrix. For a complex scalar it is the
/// general one, with each eigenvector $v$ scaled so that $v^{T} v = 1$.
///
/// # Errors
///
/// At the stage `stage`, [`Error::NumericalBreakdown`] when `matrix` or the
/// result is not finite, and [`Error::NoConvergence`] when the decomposition
/// fails. The result is not finite when an eigenvector of a complex matrix has
/// $v^{T} v = 0$, as that of a defective matrix can.
pub(crate) fn symmetric_eigen<T: Scalar>(
    matrix: MatRef<'_, T>,
    stage: Stage,
) -> Result<(Vec<T>, Mat<T>), Error> {
    check_finite_matrix(matrix, stage)?;
    let n = matrix.nrows();
    let par = Par::Seq;
    let compute = ComputeEigenvectors::Yes;
    let zero = T::zero_impl();
    let mut values = vec![zero; n];
    let mut vectors = Mat::<T>::zeros(n, n);

    if T::IS_REAL {
        let mut buffer = MemBuffer::new(evd::self_adjoint_evd_scratch::<T>(
            n,
            compute,
            par,
            Default::default(),
        ));
        let decomposition = evd::self_adjoint_evd(
            matrix,
            DiagMut::from_slice_mut(&mut values),
            Some(vectors.as_mut()),
            par,
            MemStack::new(&mut buffer),
            Default::default(),
        );
        zero_upper();
        decomposition.map_err(|_| Error::NoConvergence { stage })?;
    } else {
        // The general eigenvalue decomposition of faer is written for
        // `Complex<R>`, which is what `T` is here.
        let complex_zero = Complex::new(Zero::zero(), Zero::zero());
        let a = Mat::<Complex<Real<T>>>::from_fn(n, n, |i, j| {
            Complex::new(matrix[(i, j)].real(), matrix[(i, j)].imag())
        });
        let mut complex_values = vec![complex_zero; n];
        let mut complex_vectors = Mat::<Complex<Real<T>>>::zeros(n, n);
        let mut buffer = MemBuffer::new(evd::evd_scratch::<Complex<Real<T>>>(
            n,
            ComputeEigenvectors::No,
            compute,
            par,
            Default::default(),
        ));
        let decomposition = evd::evd_cplx(
            a.as_ref(),
            DiagMut::from_slice_mut(&mut complex_values),
            None,
            Some(complex_vectors.as_mut()),
            par,
            MemStack::new(&mut buffer),
            Default::default(),
        );
        zero_upper();
        decomposition.map_err(|_| Error::NoConvergence { stage })?;

        for j in 0..n {
            values[j] = T::from_re_im(complex_values[j].re, complex_values[j].im);
            // Enforce v^T v = 1.
            let mut t = zero;
            for i in 0..n {
                let entry = complex_vectors[(i, j)];
                let entry = T::from_re_im(entry.re, entry.im);
                vectors[(i, j)] = entry;
                t += entry * entry;
            }
            let scale = Field::div(T::from_real(One::one()), sqrt(t));
            for i in 0..n {
                vectors[(i, j)] *= scale;
            }
        }
    }
    if !values.iter().all(|x| x.is_finite()) {
        return Err(Error::NumericalBreakdown { stage });
    }
    check_finite_matrix(vectors.as_ref(), stage)?;
    Ok((values, vectors))
}

/// Refuses a `matrix` that is not finite, with
/// [`Error::NumericalBreakdown`] at the stage `stage`: faer reports it as a
/// lack of convergence, or not at all.
fn check_finite_matrix<T: Scalar>(matrix: MatRef<'_, T>, stage: Stage) -> Result<(), Error> {
    let mut columns = (0..matrix.ncols()).map(|j| matrix.col(j));
    if columns.all(|column| column.iter().all(|x| x.is_finite())) {
        Ok(())
    } else {
        Err(Error::NumericalBreakdown { stage })
    }
}

/// The parameters of the singular value decomposition: the defaults of faer,
/// without the QR factorization it puts before the decomposition of an
/// elongated matrix.
///
/// That factorization (faer 0.24.4) skips a column whose remaining norm is
/// below a threshold proportional to the machine epsilon and to the number of
/// rows left. For the Hankel matrix of a short window and a long signal in
/// single precision the threshold is a few per cent of the norm of the column
/// and more, and the directions dropped belong to the samples (issue #91).
fn params_without_qr<T: Scalar>() -> Spec<SvdParams, T> {
    let mut params = Spec::<SvdParams, T>::default();
    params.config.qr_ratio_threshold = f64::INFINITY;
    params
}

/// Sorts `values`, singular values, in descending order, and the leading
/// columns of each of the matrices `vectors` with them; these are
/// column-major with the number of rows given, or without columns. Values in
/// order are only read once.
///
/// faer 0.24.4 can return the singular values out of order when it computes
/// them by divide and conquer, which it does from the order 128 on: values
/// close to the smallest normal number of the scalar then come before larger
/// ones. The decomposition itself is right (issue #124).
fn sort_descending<T: Scalar>(values: &mut [T], vectors: &mut [(&mut Vec<T>, usize)]) {
    if values
        .windows(2)
        .all(|pair| pair[0].real() >= pair[1].real())
    {
        return;
    }
    // By selection, which moves the fewest columns.
    for i in 0..values.len() {
        let mut largest = i;
        for k in i + 1..values.len() {
            if values[k].real() > values[largest].real() {
                largest = k;
            }
        }
        if largest != i {
            values.swap(i, largest);
            for (matrix, rows) in vectors.iter_mut().filter(|(matrix, _)| !matrix.is_empty()) {
                let (head, tail) = matrix.split_at_mut(largest * *rows);
                head[i * *rows..][..*rows].swap_with_slice(&mut tail[..*rows]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::allocations;
    use crate::test_support::{C64, Random, TestScalar, in_all_scalars};

    const STAGE: Stage = Stage::Weights;

    /// Checks that `svd` is a decomposition of `a`: the values in descending
    /// order, orthonormal vectors, and `A V = U S`; without the left vectors
    /// that the columns of `A V` are orthogonal and have the values as norms.
    /// The errors are at most `tolerance` machine epsilons, relative to the
    /// largest value.
    fn assert_decomposes<T: TestScalar>(svd: &Svd<'_, T>, a: MatRef<'_, T>, tolerance: f64) {
        let (rows, cols) = a.shape();
        let s: Vec<f64> = svd.values.iter().map(|&x| T::real_to_f64(x)).collect();
        assert_eq!(s.len(), rows.min(cols));
        assert!(s.windows(2).all(|pair| pair[0] >= pair[1]), "{s:?}");
        let value = |j: usize| s.get(j).copied().unwrap_or(0.0);
        let wide = |x: MatRef<'_, T>| Mat::from_fn(x.nrows(), x.ncols(), |i, j| x[(i, j)].to_c64());
        let tolerance = tolerance * T::EPSILON;
        let assert_gram = |x: &Mat<C64>, diagonal: &dyn Fn(usize) -> f64, bound: f64| {
            for j in 0..x.ncols() {
                for k in 0..=j {
                    let product: C64 = (0..x.nrows()).map(|i| x[(i, k)].conj() * x[(i, j)]).sum();
                    let expected = if j == k { diagonal(j) } else { 0.0 };
                    let error = (product - expected).norm();
                    assert!(error <= bound, "{rows} x {cols}, ({k}, {j}): {error:e}");
                }
            }
        };
        let (a, u, v) = (wide(a), wide(svd.u), wide(svd.v));
        assert_gram(&u, &|_| 1.0, tolerance);
        assert_gram(&v, &|_| 1.0, tolerance);
        let av = Mat::from_fn(rows, v.ncols(), |i, j| -> C64 {
            (0..cols).map(|k| a[(i, k)] * v[(k, j)]).sum()
        });
        assert_gram(&av, &|j| value(j).powi(2), tolerance * s[0] * s[0]);
        for j in 0..u.ncols() {
            for i in 0..rows {
                let error = (av[(i, j)] - u[(i, j)] * value(j)).norm();
                assert!(error <= tolerance * s[0], "({i}, {j}): {error:e}");
            }
        }
    }

    /// The Hankel matrix of `x^2 exp(-x^2/2)`, whose singular values faer
    /// returns out of order (issue #124): in single precision for `x` in
    /// `[0, 20)`, in double precision in `[0, 60)` for real and in `[0, 80)`
    /// for complex matrices. With twelve columns more the right singular
    /// vectors without a value have to stay the last.
    fn a_hankel_matrix_with_a_tail_of_small_values_is_decomposed<T: TestScalar>() {
        let mut workspace = SvdWorkspace::<T>::new();
        for (end, order) in [(20.0, 128), (20.0, 256), (60.0, 256), (80.0, 128)] {
            for (cols, vectors) in [
                (order, SingularVectors::ThinBoth),
                (order, SingularVectors::Right),
                (order + 12, SingularVectors::FullRight),
            ] {
                let a = Mat::<T>::from_fn(order, cols, |i, j| {
                    let x = end * (i + j) as f64 / (2 * order) as f64;
                    T::from_parts(x * x * (-x * x / 2.0).exp(), 0.0)
                });

                let svd = workspace.compute(a.as_ref(), vectors, STAGE).unwrap();

                assert_decomposes(&svd, a.as_ref(), 50.0);
            }
        }
    }

    #[test]
    fn a_hankel_matrix_with_a_tail_of_small_values_is_decomposed_in_all_scalars() {
        in_all_scalars!(a_hankel_matrix_with_a_tail_of_small_values_is_decomposed);
    }

    /// The shapes a fit has, and beyond: square, tall and wide, up to one
    /// column and one row, and elongated ones.
    fn matrices_of_every_shape_are_decomposed<T: TestScalar>() {
        let mut random = Random(148);
        let mut workspace = SvdWorkspace::<T>::new();
        for (rows, cols) in [
            (1, 1),
            (12, 12),
            (15, 12),
            (12, 15),
            (400, 10),
            (10, 400),
            (7, 1),
            (1, 7),
            (150, 130),
            (130, 150),
        ] {
            // The norms of the columns fall over the range of the scalar.
            let mut a = random.matrix::<T>(rows, cols);
            for j in 0..cols {
                let scale = T::EPSILON.powf(j as f64 / cols as f64);
                for i in 0..rows {
                    a[(i, j)] = T::from_c64(a[(i, j)].to_c64() * scale);
                }
            }
            let size = rows.min(cols);
            for (vectors, u_cols, v_cols) in [
                (SingularVectors::Right, 0, size),
                (SingularVectors::FullRight, 0, cols),
                (SingularVectors::ThinBoth, size, size),
            ] {
                let svd = workspace.compute(a.as_ref(), vectors, STAGE).unwrap();

                assert_eq!(svd.u.shape(), (rows, u_cols));
                assert_eq!(svd.v.shape(), (cols, v_cols));
                // The columns of `V` after the first `size` are in the null
                // space: their value counts as zero.
                assert_decomposes(&svd, a.as_ref(), 50.0);
            }
        }
    }

    #[test]
    fn matrices_of_every_shape_are_decomposed_in_all_scalars() {
        in_all_scalars!(matrices_of_every_shape_are_decomposed);
    }

    /// A long matrix whose columns differ by a hundredth: the QR factorization
    /// faer puts in front of the decomposition by default loses the
    /// difference in single precision (issue #91).
    fn directions_close_to_each_other_are_kept<T: TestScalar>() {
        let mut random = Random(91);
        let (rows, cols) = (100_000, 3);
        let mut tall = random.matrix::<T>(rows, cols);
        for i in 0..rows {
            for j in 1..cols {
                tall[(i, j)] = T::from_c64(tall[(i, 0)].to_c64() + tall[(i, j)].to_c64() * 0.01);
            }
        }
        let wide = Mat::from_fn(cols, rows, |i, j| tall[(j, i)]);
        let mut workspace = SvdWorkspace::<T>::new();
        for a in [&tall, &wide] {
            for vectors in [SingularVectors::Right, SingularVectors::ThinBoth] {
                let svd = workspace.compute(a.as_ref(), vectors, STAGE).unwrap();

                assert_decomposes(&svd, a.as_ref(), 500.0);
            }
        }
    }

    #[test]
    fn directions_close_to_each_other_are_kept_in_all_scalars() {
        in_all_scalars!(directions_close_to_each_other_are_kept);
    }

    /// faer calls such a matrix a lack of convergence.
    fn the_decomposition_of_a_matrix_that_is_not_finite_is_an_error<T: TestScalar>() {
        let mut workspace = SvdWorkspace::<T>::new();
        for (rows, cols) in [(6, 6), (9, 4), (4, 9)] {
            let finite = Random(7).matrix::<T>(rows, cols);
            for value in [f64::NAN, f64::INFINITY] {
                let mut a = finite.clone();
                a[(rows - 1, cols - 1)] = T::from_parts(value, 0.0);
                for stage in [Stage::PronyRoots, Stage::Weights] {
                    let result = workspace.compute(a.as_ref(), SingularVectors::Right, stage);

                    assert_eq!(result.unwrap_err(), Error::NumericalBreakdown { stage });
                }
            }
            // The storage is usable after it.
            let result = workspace.compute(finite.as_ref(), SingularVectors::Right, STAGE);
            assert_decomposes(&result.unwrap(), finite.as_ref(), 50.0);
        }
    }

    #[test]
    fn the_decomposition_of_a_matrix_that_is_not_finite_is_an_error_in_all_scalars() {
        in_all_scalars!(the_decomposition_of_a_matrix_that_is_not_finite_is_an_error);
    }

    /// The buffers counted against the singular vectors and the scratch memory
    /// faer asks for: not below them but for buffers of a lower order, and not
    /// far above.
    fn the_storage_is_close_to_what_the_decomposition_needs<T: Scalar>() {
        for (rows, cols) in [
            (2000, 2000),
            (2400, 2000),
            (2000, 2400),
            (3700, 2000),
            (2000, 3700),
            (8000, 2000),
            (2000, 8000),
            (200_000, 100),
            (100, 200_000),
        ] {
            let size = rows.min(cols);
            for (vectors, entries) in [
                (SingularVectors::Right, cols * size),
                (SingularVectors::FullRight, cols * cols),
                (SingularVectors::ThinBoth, (rows + cols) * size),
            ] {
                let needed = entries * size_of::<T>()
                    + SvdWorkspace::<T>::scratch_bytes(rows, cols, vectors);

                let counted = SvdWorkspace::<T>::storage(rows, cols, vectors).bytes();

                let ratio = counted.unwrap() as f64 / needed as f64;
                assert!(
                    (0.95..1.1).contains(&ratio),
                    "{rows} x {cols}, {vectors:?}: {ratio}"
                );
            }
        }
    }

    #[test]
    fn the_storage_is_close_to_what_the_decomposition_needs_in_all_scalars() {
        in_all_scalars!(the_storage_is_close_to_what_the_decomposition_needs);
    }

    /// The matrices are small: in larger ones the matrix products inside faer
    /// allocate packing buffers of their own.
    fn a_repeated_decomposition_allocates_nothing<T: TestScalar>() {
        let mut random = Random(3);
        let shapes = [(12, 12), (12, 5), (5, 12), (8, 8), (30, 4)];
        let matrices = shapes.map(|(rows, cols)| random.matrix::<T>(rows, cols));
        let mut workspace = SvdWorkspace::<T>::new();
        let mut run = || {
            for a in &matrices {
                for vectors in [
                    SingularVectors::ThinBoth,
                    SingularVectors::Right,
                    SingularVectors::FullRight,
                ] {
                    std::hint::black_box(workspace.compute(a.as_ref(), vectors, STAGE).unwrap());
                }
            }
        };
        run();

        assert_eq!(allocations::count(run), 0);
    }

    #[test]
    fn a_repeated_decomposition_allocates_nothing_in_all_scalars() {
        in_all_scalars!(a_repeated_decomposition_allocates_nothing);
    }

    /// The eigenvalues of `matrix` in double precision.
    fn eigenvalues<T: TestScalar>(
        workspace: &mut EigenvalueWorkspace<T>,
        matrix: MatRef<'_, T>,
    ) -> Result<Vec<C64>, Error> {
        let real = T::real_to_f64;
        let values = workspace.compute(matrix, STAGE)?;
        Ok(values
            .iter()
            .map(|z| C64::new(real(z.re), real(z.im)))
            .collect())
    }

    /// The companion matrix of `(z - 3) (z^2 - 2 z + 5) (z + 2)`, and for a
    /// complex scalar the same times `i`.
    fn the_eigenvalues_of_a_companion_matrix_are_the_roots<T: TestScalar>() {
        let factor = if T::IS_REAL { C64::ONE } else { C64::I };
        // z^4 - 3 z^3 + z^2 + 7 z - 30
        let coefficients = [-30.0, 7.0, 1.0, -3.0];
        let matrix = Mat::<T>::from_fn(4, 4, |i, j| {
            let subdiagonal = if i == j + 1 { 1.0 } else { 0.0 };
            let last = if j == 3 { -coefficients[i] } else { 0.0 };
            T::from_c64(factor * (subdiagonal + last))
        });
        let mut workspace = EigenvalueWorkspace::<T>::new();

        let found = eigenvalues(&mut workspace, matrix.as_ref()).unwrap();

        assert_eq!(found.len(), 4);
        for root in [
            C64::new(3.0, 0.0),
            C64::new(1.0, 2.0),
            C64::new(1.0, -2.0),
            C64::new(-2.0, 0.0),
        ] {
            let nearest = found
                .iter()
                .map(|z| (z - factor * root).norm())
                .fold(f64::INFINITY, f64::min);
            assert!(nearest <= 100.0 * T::EPSILON, "{root}: {found:?}");
        }
    }

    #[test]
    fn the_eigenvalues_of_a_companion_matrix_are_the_roots_in_all_scalars() {
        in_all_scalars!(the_eigenvalues_of_a_companion_matrix_are_the_roots);
    }

    /// faer calls such a matrix a lack of convergence.
    fn the_eigenvalue_solve_of_a_matrix_that_is_not_finite_is_an_error<T: TestScalar>() {
        let mut workspace = EigenvalueWorkspace::<T>::new();
        for n in [1, 2, 6] {
            let finite = Random(5).matrix::<T>(n, n);
            for value in [f64::NAN, f64::INFINITY] {
                let mut matrix = finite.clone();
                matrix[(n - 1, 0)] = T::from_parts(value, 0.0);
                for stage in [Stage::PronyRoots, Stage::Weights] {
                    let result = workspace.compute(matrix.as_ref(), stage);

                    assert_eq!(result.unwrap_err(), Error::NumericalBreakdown { stage });
                }
            }
            // The storage is usable after it.
            assert!(workspace.compute(finite.as_ref(), STAGE).is_ok());
        }
    }

    #[test]
    fn the_eigenvalue_solve_of_a_matrix_that_is_not_finite_is_an_error_in_all_scalars() {
        in_all_scalars!(the_eigenvalue_solve_of_a_matrix_that_is_not_finite_is_an_error);
    }

    fn a_repeated_eigenvalue_solve_allocates_nothing<T: TestScalar>() {
        let mut random = Random(9);
        let matrices = [12, 5, 1].map(|n| random.matrix::<T>(n, n));
        let mut workspace = EigenvalueWorkspace::<T>::new();
        let mut run = || {
            for matrix in &matrices {
                std::hint::black_box(workspace.compute(matrix.as_ref(), STAGE).unwrap());
            }
        };
        run();

        assert_eq!(allocations::count(run), 0);
    }

    #[test]
    fn a_repeated_eigenvalue_solve_allocates_nothing_in_all_scalars() {
        in_all_scalars!(a_repeated_eigenvalue_solve_allocates_nothing);
    }

    /// The buffers counted against the scratch memory faer asks for.
    fn the_storage_is_close_to_what_the_eigenvalue_solve_needs<T: TestScalar>() {
        let no = ComputeEigenvectors::No;
        for order in [2000, 8000] {
            let scratch = evd::evd_scratch::<T>(order, no, no, Par::Seq, Default::default());

            let counted = EigenvalueWorkspace::<T>::storage(order).bytes().unwrap();

            let ratio = counted as f64 / scratch.size_bytes() as f64;
            assert!((0.95..1.1).contains(&ratio), "{}, {order}: {ratio}", T::TAG);
        }
    }

    #[test]
    fn the_storage_is_close_to_what_the_eigenvalue_solve_needs_in_all_scalars() {
        in_all_scalars!(the_storage_is_close_to_what_the_eigenvalue_solve_needs);
    }

    /// Checks that `a` is `V diag(lambda) V^T` with `V^T V = I`, without
    /// conjugation, to `tolerance` machine epsilons.
    fn assert_symmetric_eigen<T: TestScalar>(a: &Mat<T>, tolerance: f64) {
        let n = a.nrows();
        let (values, vectors) = symmetric_eigen(a.as_ref(), STAGE).unwrap();
        assert_eq!((values.len(), vectors.shape()), (n, (n, n)));
        let lambda: Vec<C64> = values.iter().map(|x| x.to_c64()).collect();
        let v = |i: usize, j: usize| vectors[(i, j)].to_c64();
        let largest = lambda.iter().map(|x| x.norm()).fold(0.0, f64::max);
        let tolerance = tolerance * T::EPSILON;
        for i in 0..n {
            for j in 0..n {
                let product: C64 = (0..n).map(|k| v(i, k) * lambda[k] * v(j, k)).sum();
                let error = (product - a[(i, j)].to_c64()).norm();
                assert!(
                    error <= tolerance * largest,
                    "A, {n}, ({i}, {j}): {error:e}"
                );
                let product: C64 = (0..n).map(|k| v(k, i) * v(k, j)).sum();
                let error = (product - if i == j { 1.0 } else { 0.0 }).norm();
                assert!(error <= tolerance, "I, {n}, ({i}, {j}): {error:e}");
            }
        }
    }

    fn a_symmetric_matrix_is_decomposed<T: TestScalar>() {
        let mut random = Random(193);
        for n in [1, 2, 5, 12, 40] {
            let half = random.matrix::<T>(n, n);
            let a = Mat::from_fn(n, n, |i, j| half[(i.max(j), i.min(j))]);

            assert_symmetric_eigen(&a, 1000.0);
        }
    }

    #[test]
    fn a_symmetric_matrix_is_decomposed_in_all_scalars() {
        in_all_scalars!(a_symmetric_matrix_is_decomposed);
    }

    /// faer returns NaN for such a matrix of order one, and reads one triangle
    /// only for a real scalar.
    fn the_symmetric_decomposition_of_a_matrix_that_is_not_finite_is_an_error<T: TestScalar>() {
        for n in [1, 2, 6] {
            for value in [f64::NAN, f64::INFINITY] {
                for (i, j) in [(n - 1, 0), (0, n - 1), (n - 1, n - 1)] {
                    let mut a = Mat::from_fn(n, n, |i, j| T::from_parts((i + j) as f64, 1.0));
                    a[(i, j)] = T::from_parts(value, 0.0);
                    for stage in [Stage::Truncation, Stage::Weights] {
                        let result = symmetric_eigen(a.as_ref(), stage);

                        assert_eq!(result.unwrap_err(), Error::NumericalBreakdown { stage });
                    }
                }
            }
        }
    }

    #[test]
    fn the_symmetric_decomposition_of_a_matrix_that_is_not_finite_is_an_error_in_all_scalars() {
        in_all_scalars!(the_symmetric_decomposition_of_a_matrix_that_is_not_finite_is_an_error);
    }

    /// `[[1, i], [i, -1]]` has the eigenvalue zero twice and one eigenvector,
    /// `v = (1, i)` with `v^T v = 0`.
    fn a_defective_symmetric_matrix_does_not_give_a_result_that_is_not_finite<T: TestScalar>() {
        let entries = [[C64::ONE, C64::I], [C64::I, -C64::ONE]];
        let a = Mat::from_fn(2, 2, |i, j| T::from_c64(entries[i][j]));

        match symmetric_eigen(a.as_ref(), STAGE) {
            Ok((values, vectors)) => {
                assert!(values.iter().all(|x| x.is_finite()));
                assert!((0..2).all(|j| vectors.col(j).iter().all(|x| x.is_finite())));
            }
            Err(error) => assert_eq!(error, Error::NumericalBreakdown { stage: STAGE }),
        }
    }

    #[test]
    fn a_defective_symmetric_matrix_does_not_give_a_result_that_is_not_finite_in_all_scalars() {
        in_all_scalars!(a_defective_symmetric_matrix_does_not_give_a_result_that_is_not_finite);
    }
}
