//! A QR factorization that is updated as its matrix loses rows and gains
//! columns (ADR 0013).
//!
//! For a matrix $A$ with $m$ columns the factorization is
//!
//! $$ A = Q \\, G , \qquad K = Q^{\ast} Q = S^{\ast} S , \qquad R = S \\, G , $$
//!
//! with the upper triangular matrices $G$, $S$ and $R$. Then
//! $A^{\ast} A = R^{\ast} R$: the small matrix $R$ has the singular values and
//! the right singular vectors of $A$.
//!
//! The columns of $Q$ are orthonormal up to rounding errors as they are
//! appended, by Gram-Schmidt with reorthogonalization. Rows are removed by
//! setting them to zero in $Q$ and subtracting their part from $K$, after
//! which the columns are orthonormal no more: $K$ keeps the account. A new
//! column is made orthogonal to them by the projector
//! $Q K^{-1} Q^{\ast}$.
//!
//! As $K$ comes closer to a singular matrix the rounding errors grow with
//! $K^{-1}$, and $Q$ has to be [built again](UpdatedQr::needs_rebuild) from
//! the columns of $A$, which only the caller has. The smallest pivot of $K$
//! does not tell when: $K$ can be nearly singular with pivots that are all
//! large.

use std::ops::Range;

use faer::linalg::matmul::matmul;
use faer::{Accum, ColMut, ColRef, MatRef, Par};
use num_traits::{Float, One, Zero};

use crate::pairwise::{self, squared_norm};
use crate::prony::real_of;
use crate::scalar::{Real, Scalar};
use crate::scratch::refill;
use crate::storage::Storage;
use crate::vector_state::zero_upper;

/// The factorization has to be built again when the lower bound of the
/// smallest eigenvalue of $K$ is below this number.
const REBUILD_THRESHOLD: f64 = 1e-2;

/// The passes of Gram-Schmidt end when one leaves more than this fraction of
/// the norm.
const FRACTION_LEFT: f64 = 0.5;

/// The least number of passes of Gram-Schmidt for a column.
const LEAST_PASSES: usize = 2;
/// The largest number of passes.
const MOST_PASSES: usize = 5;

/// The upper triangle of a square matrix that grows column by column.
struct Triangle<T> {
    /// The entries on and above the diagonal, column after column.
    entries: Vec<T>,
}

impl<T: Scalar> Triangle<T> {
    fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    /// The entries of the column `j` down to the diagonal.
    fn column(&self, j: usize) -> &[T] {
        &self.entries[j * (j + 1) / 2..][..j + 1]
    }

    fn column_mut(&mut self, j: usize) -> &mut [T] {
        &mut self.entries[j * (j + 1) / 2..][..j + 1]
    }

    /// Appends the column with the entries `above` the diagonal.
    fn push(&mut self, above: &[T], diagonal: Real<T>) {
        self.entries.extend_from_slice(above);
        self.entries.push(T::from_real(diagonal));
    }

    /// Replaces `b` by the solution $x$ of $S x = b$, for the leading block
    /// $S$ of the order of `b`.
    fn solve(&self, b: &mut [T]) {
        for i in (0..b.len()).rev() {
            let column = self.column(i);
            let x = b[i].div_real(column[i].real());
            b[i] = x;
            for (b, &s) in b[..i].iter_mut().zip(column) {
                *b -= s * x;
            }
        }
    }

    /// Replaces `b` by the solution $x$ of $S^{\ast} x = b$, for the leading
    /// block $S$ of the order of `b`.
    fn solve_adjoint(&self, b: &mut [T]) {
        for i in 0..b.len() {
            let column = self.column(i);
            let mut x = b[i];
            for (&b, &s) in b[..i].iter().zip(column) {
                x -= s.conj() * b;
            }
            b[i] = x.div_real(column[i].real());
        }
    }
}

/// The factorization of a matrix whose number of rows is fixed at its start;
/// a row removed stays as a row of zeros. The buffers are kept from one
/// factorization to the next.
pub(crate) struct UpdatedQr<T: Scalar> {
    rows: usize,
    cols: usize,
    /// $Q$, column-major.
    q: Vec<T>,
    /// The upper triangle of the Hermitian matrix $K$.
    gram: Triangle<T>,
    /// $S$.
    gram_factor: Triangle<T>,
    /// $G$.
    coefficients: Triangle<T>,
    needs_rebuild: bool,
    /// A number for each column.
    work: Vec<T>,
}

impl<T: Scalar> UpdatedQr<T> {
    /// The large buffers for a matrix with `rows` rows and `cols` columns.
    /// Nothing is allocated.
    pub(crate) fn storage(rows: usize, cols: usize) -> Storage {
        Storage::new()
            .growing_matrix::<T>(rows, cols)
            // The triangles, each half of a square matrix and its diagonal.
            .growing_matrix::<T>(cols.saturating_add(1), cols)
            .growing_matrix::<T>(cols.saturating_add(1), cols.div_ceil(2))
    }

    /// The factorization of a matrix without rows and columns; nothing is
    /// allocated.
    pub(crate) fn new() -> Self {
        Self {
            rows: 0,
            cols: 0,
            q: Vec::new(),
            gram: Triangle::new(),
            gram_factor: Triangle::new(),
            coefficients: Triangle::new(),
            needs_rebuild: false,
            work: Vec::new(),
        }
    }

    /// Starts again with a matrix of `rows` rows and no columns.
    pub(crate) fn start(&mut self, rows: usize) {
        self.rows = rows;
        self.cols = 0;
        self.q.clear();
        self.gram.entries.clear();
        self.gram_factor.entries.clear();
        self.coefficients.entries.clear();
        self.needs_rebuild = false;
    }

    /// The number of columns.
    pub(crate) fn cols(&self) -> usize {
        self.cols
    }

    /// Sets `rows` of the matrix to zero. The factorization may have to be
    /// [built again](Self::needs_rebuild) after it.
    pub(crate) fn remove_rows(&mut self, rows: Range<usize>) {
        for row in rows {
            self.work.clear();
            for column in self.q.chunks_exact_mut(self.rows) {
                self.work
                    .push(std::mem::replace(&mut column[row], T::zero_impl()));
            }
            for (j, &right) in self.work.iter().enumerate() {
                for (k, &left) in self.gram.column_mut(j).iter_mut().zip(&self.work) {
                    *k -= left.conj() * right;
                }
            }
        }
        self.needs_rebuild = !(self.factorize_gram() && self.gram_is_well_conditioned());
    }

    /// Whether [`remove_rows`](Self::remove_rows) has left a $K$ that is too
    /// close to a singular matrix. The factorization can then not be used any
    /// more: it is to be [started](Self::start) again and to get all columns
    /// anew.
    pub(crate) fn needs_rebuild(&self) -> bool {
        self.needs_rebuild
    }

    /// The Cholesky factorization $K = S^{\ast} S$; `false` when a pivot is
    /// not positive or not finite.
    fn factorize_gram(&mut self) -> bool {
        for j in 0..self.cols {
            // The entries above the diagonal solve a system with the columns
            // before.
            let factor = &mut self.gram_factor;
            self.work.clear();
            self.work.extend_from_slice(&self.gram.column(j)[..j]);
            factor.solve_adjoint(&mut self.work);
            let mut pivot = self.gram.column(j)[j].real();
            for x in &self.work {
                pivot -= x.abs2();
            }
            if !(Float::is_finite(pivot) && pivot > Real::<T>::zero()) {
                return false;
            }
            let column = factor.column_mut(j);
            column[..j].copy_from_slice(&self.work);
            column[j] = T::from_real(Float::sqrt(pivot));
        }
        true
    }

    /// Whether the lower bound $1 / (\operatorname{tr} K^{-1} - (m - 1))$ of
    /// the smallest eigenvalue of $K$ is large enough. No eigenvalue exceeds
    /// one, so each of the others takes at least one from the trace, which is
    /// $\\| S^{-1} \\|_F^2$. It is not when the trace is not finite.
    fn gram_is_well_conditioned(&mut self) -> bool {
        let one = Real::<T>::one();
        let mut excess = one;
        // For the longest vector, not to grow by one entry at a time.
        refill(&mut self.work, self.cols, T::zero_impl());
        for j in 0..self.cols {
            refill(&mut self.work, j + 1, T::zero_impl());
            self.work[j] = T::from_real(one);
            self.gram_factor.solve(&mut self.work);
            for x in &self.work {
                excess += x.abs2();
            }
            excess -= one;
        }
        // The maximum of NaN and one is one, which would pass.
        Float::is_finite(excess) && one / Float::max(excess, one) >= real_of::<T>(REBUILD_THRESHOLD)
    }

    /// Appends a column, given by the rows and the values of its `entries`;
    /// the others are zero.
    ///
    /// A column in the span of those before it is represented by the rounding
    /// errors of the passes. When they leave nothing its column of $Q$ is zero,
    /// with a one on the diagonal of $K$ in place of the squared norm.
    pub(crate) fn append(&mut self, entries: impl IntoIterator<Item = (usize, T)>) {
        debug_assert!(!self.needs_rebuild);
        let zero = T::zero_impl();
        let (rows, cols) = (self.rows, self.cols);
        self.q.resize(rows * (cols + 1), zero);
        let (q, v) = self.q.split_at_mut(rows * cols);
        for (row, value) in entries {
            v[row] = value;
        }
        let q = MatRef::from_column_major_slice(q, rows, cols);

        // The passes of Gram-Schmidt: v <- v - Q K^-1 Q^H v.
        let mut norm = pairwise::norm(v);
        self.coefficients
            .entries
            .resize(self.coefficients.entries.len() + cols, zero);
        let first = self.coefficients.entries.len() - cols;
        refill(&mut self.work, cols, zero);
        for pass in 1..=if cols > 0 { MOST_PASSES } else { 0 } {
            project(&mut self.work, q, v);
            self.gram_factor.solve_adjoint(&mut self.work);
            self.gram_factor.solve(&mut self.work);
            subtract_product(v, q, &self.work);
            for (sum, &x) in self.coefficients.entries[first..]
                .iter_mut()
                .zip(&self.work)
            {
                *sum += x;
            }
            let before = norm;
            norm = pairwise::norm(v);
            if pass >= LEAST_PASSES && norm > real_of::<T>(FRACTION_LEFT) * before {
                break;
            }
        }
        self.coefficients.entries.push(T::from_real(norm));

        // What the normalized column has of the others left is stored, and not
        // zeros: it would grow with the columns after it.
        self.cols += 1;
        self.work.fill(zero);
        if norm > Real::<T>::min_positive_value() {
            let scale = Real::<T>::one() / norm;
            for x in v.iter_mut() {
                *x = x.mul_real(scale);
            }
            if cols > 0 {
                project(&mut self.work, q, v);
            }
            let squared_norm = squared_norm(v);
            self.gram.push(&self.work, squared_norm);
            self.gram_factor.solve_adjoint(&mut self.work);
            let mut pivot = squared_norm;
            for x in &self.work {
                pivot -= x.abs2();
            }
            let diagonal = Float::sqrt(Float::max(pivot, Real::<T>::zero()));
            self.gram_factor.push(&self.work, diagonal);
        } else {
            // The norm is not finite when the column is not; it is in G.
            v.fill(zero);
            self.gram.push(&self.work, Real::<T>::one());
            self.gram_factor.push(&self.work, Real::<T>::one());
        }
    }

    /// Writes $R$ to `out`, a square matrix with zeros below the diagonal,
    /// column-major. It is not finite when the matrix was not.
    pub(crate) fn write_r(&self, out: &mut Vec<T>) {
        debug_assert!(!self.needs_rebuild);
        refill(out, self.cols * self.cols, T::zero_impl());
        for (j, column) in out.chunks_exact_mut(self.cols.max(1)).enumerate() {
            for (l, &g) in self.coefficients.column(j).iter().enumerate() {
                for (r, &s) in column.iter_mut().zip(self.gram_factor.column(l)) {
                    *r += s * g;
                }
            }
        }
    }
}

/// Replaces `out` by $Q^{\ast} v$.
fn project<T: Scalar>(out: &mut [T], q: MatRef<'_, T>, v: &[T]) {
    matmul(
        ColMut::from_slice_mut(out).as_mat_mut(),
        Accum::Replace,
        q.adjoint(),
        ColRef::from_slice(v).as_mat(),
        T::one_impl(),
        Par::Seq,
    );
    zero_upper();
}

/// `v <- v - Q x`.
fn subtract_product<T: Scalar>(v: &mut [T], q: MatRef<'_, T>, x: &[T]) {
    matmul(
        ColMut::from_slice_mut(v).as_mat_mut(),
        Accum::Add,
        q,
        ColRef::from_slice(x).as_mat(),
        T::from_real(-Real::<T>::one()),
        Par::Seq,
    );
    zero_upper();
}

#[cfg(test)]
impl<T: crate::test_support::TestScalar> UpdatedQr<T> {
    /// The loss of orthogonality $\\| S^{-\ast} (Q^{\ast} Q) S^{-1} - I \\|$,
    /// computed in double precision, in units of the machine epsilon. A column
    /// of zeros counts as orthonormal to the others.
    pub(crate) fn loss_of_orthogonality(&self) -> f64 {
        use crate::test_support::C64;
        // The columns of Q S^-1.
        let mut basis = faer::Mat::<C64>::zeros(self.rows, self.cols);
        let mut defect = faer::Mat::<C64>::zeros(self.cols, self.cols);
        for (j, q) in self.q.chunks_exact(self.rows).enumerate() {
            let factor = self.gram_factor.column(j);
            for i in 0..self.rows {
                let mut x = q[i].to_c64();
                for (l, s) in factor[..j].iter().enumerate() {
                    x -= basis[(i, l)] * s.to_c64();
                }
                basis[(i, j)] = x / factor[j].to_c64();
            }
            if q.iter().any(|x| x.to_c64() != C64::ZERO) {
                defect[(j, j)] = -C64::ONE;
            }
        }
        defect += basis.adjoint() * &basis;
        defect.singular_values().unwrap()[0] / T::EPSILON
    }
}

#[cfg(test)]
mod tests {
    use faer::Mat;

    use super::*;
    use crate::allocations;
    use crate::test_support::{C64, Random, TestScalar, assert_within, in_all_scalars};

    // The tolerances, in units of the machine epsilon, are about four times the
    // largest value measured on arm64 over the four scalars. `cargo test
    // updated_qr -- --nocapture` prints the values.

    /// The largest entry of `R^H R - A^H A` relative to the squared
    /// Frobenius norm of `A`; measured 1.8.
    const PRODUCT_TOLERANCE: f64 = 7.0;
    /// The loss of orthogonality of a few columns that are far from linearly
    /// dependent; measured 8.6.
    const ORTHOGONALITY_TOLERANCE: f64 = 35.0;

    /// Appends the columns of `a` from the column that comes next on.
    fn append_columns<T: TestScalar>(qr: &mut UpdatedQr<T>, a: &Mat<T>) {
        for j in qr.cols()..a.ncols() {
            qr.append((0..a.nrows()).map(|i| (i, a[(i, j)])));
        }
    }

    /// The matrix `R`; checks that it is upper triangular.
    fn r_of<T: TestScalar>(qr: &UpdatedQr<T>) -> Mat<C64> {
        let mut r = vec![T::from_parts(7.0, 0.0); 3];
        qr.write_r(&mut r);
        let m = qr.cols();
        assert_eq!(r.len(), m * m);
        let r = Mat::from_fn(m, m, |i, j| r[i + j * m].to_c64());
        for j in 0..m {
            assert!((j + 1..m).all(|i| r[(i, j)] == C64::ZERO));
        }
        r
    }

    /// How far `R^H R` is from `A^H A`, in the units of
    /// [`PRODUCT_TOLERANCE`].
    fn product_error<T: TestScalar>(qr: &UpdatedQr<T>, a: &Mat<T>) -> f64 {
        let a = Mat::from_fn(a.nrows(), a.ncols(), |i, j| a[(i, j)].to_c64());
        let r = r_of(qr);
        let error = r.adjoint() * &r - a.adjoint() * &a;
        error.norm_max() / a.norm_l2().powi(2) / T::EPSILON
    }

    /// Columns are appended and rows removed in turn. In every state the
    /// factor belongs to the matrix as it is then.
    fn the_factor_is_that_of_the_matrix_after_every_update<T: TestScalar>() {
        let mut random = Random(179);
        let (mut worst, mut worst_loss) = (0.0f64, 0.0f64);
        let mut qr = UpdatedQr::<T>::new();
        for rows in [40, 300] {
            for _ in 0..5 {
                let all: Mat<T> = random.matrix(rows, 12);
                let mut present = all.clone();
                qr.start(rows);
                for step in 0..6 {
                    // Two rows and then one, as for a pair and a single one.
                    let removed = 3 * step..3 * step + 2 - step % 2;
                    qr.remove_rows(removed.clone());
                    assert!(!qr.needs_rebuild());
                    for i in removed {
                        for j in 0..all.ncols() {
                            present[(i, j)] = T::from_parts(0.0, 0.0);
                        }
                    }
                    let a = Mat::from_fn(rows, 2 * step + 2, |i, j| present[(i, j)]);

                    append_columns(&mut qr, &a);

                    worst = worst.max(product_error(&qr, &a));
                    worst_loss = worst_loss.max(qr.loss_of_orthogonality());
                }
            }
        }
        assert_within::<T>("R^H R", worst, PRODUCT_TOLERANCE);
        assert_within::<T>("orthogonality", worst_loss, ORTHOGONALITY_TOLERANCE);
    }

    #[test]
    fn the_factor_is_that_of_the_matrix_after_every_update_in_all_scalars() {
        in_all_scalars!(the_factor_is_that_of_the_matrix_after_every_update);
    }

    /// Columns of zeros, and columns in the span of those before them, among
    /// others.
    fn dependent_columns_keep_the_factorization<T: TestScalar>() {
        let mut random = Random(1791);
        let (mut worst, mut worst_loss) = (0.0f64, 0.0f64);
        for _ in 0..20 {
            let mut a: Mat<T> = random.matrix(50, 7);
            for i in 0..50 {
                a[(i, 1)] = T::from_parts(0.0, 0.0);
                a[(i, 3)] = a[(i, 0)];
                a[(i, 5)] = a[(i, 2)] + a[(i, 4)];
            }
            let mut qr = UpdatedQr::new();
            qr.start(50);
            append_columns(&mut qr, &a);
            worst = worst.max(product_error(&qr, &a));
            worst_loss = worst_loss.max(qr.loss_of_orthogonality());

            qr.remove_rows(4..6);

            assert!(!qr.needs_rebuild());
            for j in 0..a.ncols() {
                a[(4, j)] = T::from_parts(0.0, 0.0);
                a[(5, j)] = T::from_parts(0.0, 0.0);
            }
            worst = worst.max(product_error(&qr, &a));
        }
        assert_within::<T>("R^H R, dependent", worst, PRODUCT_TOLERANCE);
        assert_within::<T>(
            "orthogonality, dependent",
            worst_loss,
            ORTHOGONALITY_TOLERANCE,
        );
    }

    #[test]
    fn dependent_columns_keep_the_factorization_in_all_scalars() {
        in_all_scalars!(dependent_columns_keep_the_factorization);
    }

    /// A row that holds a whole column: without it the columns are linearly
    /// dependent. After a new start the factorization serves again.
    fn a_rebuild_is_needed_when_a_removed_row_carries_a_column<T: TestScalar>() {
        let mut random = Random(1792);
        let mut a: Mat<T> = random.matrix(30, 3);
        for i in 0..30 {
            a[(i, 1)] = T::from_parts(if i == 9 { 2.0 } else { 0.0 }, 0.0);
        }
        let mut qr = UpdatedQr::new();
        qr.start(30);
        append_columns(&mut qr, &a);
        qr.remove_rows(3..4);
        assert!(!qr.needs_rebuild());

        qr.remove_rows(9..10);

        assert!(qr.needs_rebuild());
        for j in 0..3 {
            a[(3, j)] = T::from_parts(0.0, 0.0);
            a[(9, j)] = T::from_parts(0.0, 0.0);
        }
        qr.start(30);
        assert!(!qr.needs_rebuild());
        append_columns(&mut qr, &a);
        assert_within::<T>("rebuilt", product_error(&qr, &a), PRODUCT_TOLERANCE);
    }

    #[test]
    fn a_rebuild_is_needed_when_a_removed_row_carries_a_column_in_all_scalars() {
        in_all_scalars!(a_rebuild_is_needed_when_a_removed_row_carries_a_column);
    }

    /// The upper triangular `S` with `S^H S = k`.
    fn cholesky(k: &Mat<f64>) -> Mat<f64> {
        k.llt(faer::Side::Lower).unwrap().L().transpose().to_owned()
    }

    /// The rows left are a multiple of the matrix of Kahan, whose smallest
    /// singular value is far below its smallest diagonal entry: `K` is nearly
    /// singular with pivots that are all above the threshold (ADR 0013).
    #[test]
    fn a_nearly_singular_gram_matrix_with_large_pivots_needs_a_rebuild() {
        let m = 10;
        let (cosine, sine) = (0.4, 0.84f64.sqrt());
        let kahan = Mat::from_fn(m, m, |i, j| match i.cmp(&j) {
            std::cmp::Ordering::Less => -cosine * sine.powi(i as i32),
            std::cmp::Ordering::Equal => sine.powi(i as i32),
            std::cmp::Ordering::Greater => 0.0,
        });
        let scale = 0.99 / kahan.singular_values().unwrap()[0];
        let left = Mat::from_fn(m, m, |i, j| scale * kahan[(i, j)]);
        let gram = left.transpose() * &left;
        assert!((0..m).all(|i| left[(i, i)].powi(2) > REBUILD_THRESHOLD));
        // Rows that complete the columns to orthonormal ones.
        let rest = cholesky(&(Mat::<f64>::identity(m, m) - &gram));
        let a = Mat::from_fn(2 * m, m, |i, j| match i.checked_sub(m) {
            Some(i) => rest[(i, j)],
            None => left[(i, j)],
        });
        let mut qr = UpdatedQr::new();
        qr.start(2 * m);
        append_columns(&mut qr, &a);

        qr.remove_rows(m..2 * m);

        assert!(qr.needs_rebuild());
    }

    /// $S$ has the diagonal $d / 2$ and $1 / 2$ above it, so its inverse has
    /// entries up to $2 / d^{m}$, which overflow; the products with the zeros of
    /// $S$ are then NaN. All numbers are powers of two, and $K$ and its pivots
    /// are exact. Rounding errors keep [`UpdatedQr::append`] from such a $K$, so
    /// it is written down here.
    #[test]
    fn a_gram_matrix_whose_inverse_overflows_needs_a_rebuild() {
        let (m, d) = (24, 2f32.powi(-7));
        let mut qr = UpdatedQr::<f32>::new();
        qr.start(1);
        qr.cols = m;
        qr.q = vec![0.0; m];
        for j in 0..m {
            let mut above = vec![0.0; j];
            let mut diagonal = d * d / 4.0;
            if let Some(last) = above.last_mut() {
                *last = d / 4.0;
                diagonal += 0.25;
            }
            qr.gram.push(&above, diagonal);
            qr.gram_factor.push(&above, 1.0);
        }

        qr.remove_rows(0..1);

        assert!((0..m).all(|j| qr.gram_factor.column(j)[j] == d / 2.0));
        assert!(qr.needs_rebuild());
    }

    /// Entries that are not finite are in `R`, where the caller finds them,
    /// and nothing panics.
    fn entries_that_are_not_finite_reach_the_factor<T: TestScalar>() {
        for bad in [f64::NAN, f64::INFINITY] {
            let mut a: Mat<T> = Random(1793).matrix(20, 3);
            a[(7, 1)] = T::from_parts(bad, 0.0);
            let mut qr = UpdatedQr::new();
            qr.start(20);
            append_columns(&mut qr, &a);
            assert!(
                r_of(&qr)
                    .col_iter()
                    .any(|c| c.iter().any(|x| !x.is_finite()))
            );
        }
    }

    #[test]
    fn entries_that_are_not_finite_reach_the_factor_in_all_scalars() {
        in_all_scalars!(entries_that_are_not_finite_reach_the_factor);
    }

    /// The factorization of a matrix with linearly independent columns, from
    /// which a row is removed before each of the first columns.
    fn factorize<T: TestScalar>(qr: &mut UpdatedQr<T>, a: &Mat<T>) {
        qr.start(a.nrows());
        for j in 0..a.ncols() {
            if j < 5 {
                qr.remove_rows(j..j + 1);
                assert!(!qr.needs_rebuild());
            }
            qr.append((j + 1..a.nrows()).map(|i| (i, a[(i, j)])));
        }
    }

    /// The estimate against the bytes held: not below them, and not far
    /// above.
    fn the_storage_is_close_to_what_is_allocated<T: TestScalar>() {
        let mut random = Random(1794);
        for (rows, cols) in [
            (1000, 1),
            (1000, 10),
            (1000, 100),
            (1000, 333),
            (10_007, 20),
        ] {
            let a: Mat<T> = random.matrix(rows, cols);
            let run = || factorize(&mut UpdatedQr::new(), &a);
            // The library of the matrix products keeps a buffer for each
            // thread.
            run();
            let peak = allocations::peak_bytes(run);

            let counted = UpdatedQr::<T>::storage(rows, cols).bytes().unwrap();

            let ratio = counted as f64 / peak as f64;
            eprintln!("{}, {rows}, {cols}: {ratio:.2}", T::TAG);
            assert!(
                (1.0..4.0).contains(&ratio),
                "{}, {rows}, {cols}: {ratio}",
                T::TAG
            );
        }
    }

    #[test]
    fn the_storage_is_close_to_what_is_allocated_in_all_scalars() {
        in_all_scalars!(the_storage_is_close_to_what_is_allocated);
    }

    fn a_repeated_factorization_allocates_nothing<T: TestScalar>() {
        let a: Mat<T> = Random(1795).matrix(500, 20);
        let mut qr = UpdatedQr::new();
        factorize(&mut qr, &a);

        let allocations = allocations::count(|| factorize(&mut qr, &a));

        assert_eq!(allocations, 0);
    }

    #[test]
    fn a_repeated_factorization_allocates_nothing_in_all_scalars() {
        in_all_scalars!(a_repeated_factorization_allocates_nothing);
    }
}
