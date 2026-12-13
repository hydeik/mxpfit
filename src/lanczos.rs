//! The partial Lanczos bidiagonalization with full reorthogonalization.
//!
//! Port of `partial_lanczos_bidiagonalization.hpp`. For an $m \times n$
//! matrix $A$, given as an operator, and a tolerance $\epsilon$ the kernel
//! computes $k$ steps of the recurrence
//!
//! $$ A Q_k = P_k B_k, \qquad
//!    A^{\ast} P_k = Q_k B_k^{T} + \beta_k \\, q_{k+1} e_k^{T}, $$
//!
//! where $P_k$ ($m \times k$) and $Q_k$ ($n \times k$) have orthonormal
//! columns and $B_k$ is real upper bidiagonal, with diagonal
//! $\alpha_1, \dots, \alpha_k$ and superdiagonal
//! $\beta_1, \dots, \beta_{k-1}$. It stops at the first $k$ with
//!
//! $$ \frac{\alpha_{k+1}^2 + \beta_k^2}
//!         {\sum_{j \le k+1} \alpha_j^2 + \sum_{j \le k} \beta_j^2}
//!    \le \epsilon^2, $$
//!
//! so that $\\| A - P_k B_k Q_k^{\ast} \\|_F \lesssim \epsilon \\, \\| A \\|_F$,
//! or after the given number of steps. For the Hankel matrix of a fit, $k$
//! is the Lanczos rank.
//!
//! Reference: D. Potts and M. Tasche, "Fast ESPRIT algorithms based on
//! partial singular value decompositions", Appl. Numer. Math. **88** (2015)
//! 31-45.
//!
//! The first column of $Q$, the starting vector, is an input (ADR 0001): the
//! oracle draws it at random.

use faer::dyn_stack::{MemStack, StackReq};
use faer::linalg::matmul::matmul;
use faer::matrix_free::BiLinOp;
use faer::{Accum, ColMut, ColRef, MatRef, Par};
use num_traits::{Float, NumCast, One, Zero};

use crate::scalar::{Real, Scalar};

/// The partial Lanczos bidiagonalization of an operator, and the storage it
/// is computed in.
///
/// [`new`](Self::new) allocates the storage for a given shape and number of
/// steps; [`compute`](Self::compute) fills it and allocates nothing, so one
/// value serves any number of operators of that shape.
#[derive(Debug)]
pub(crate) struct PartialLanczosBidiagonalization<T: Scalar> {
    nrows: usize,
    ncols: usize,
    nsteps: usize,
    /// Left Lanczos vectors, column-major, `nrows x nsteps`.
    p: Vec<T>,
    /// Right Lanczos vectors, column-major, `ncols x nsteps`.
    q: Vec<T>,
    /// Diagonal of the bidiagonal matrix, `nsteps` entries.
    alpha: Vec<Real<T>>,
    /// Superdiagonal of the bidiagonal matrix, `nsteps - 1` entries.
    beta: Vec<Real<T>>,
    /// Coefficients of a new vector in the basis it is orthogonalized
    /// against, `nsteps` entries.
    workspace: Vec<T>,
    rank: usize,
    error: Real<T>,
}

impl<T: Scalar> PartialLanczosBidiagonalization<T> {
    /// Storage for at most `nsteps` steps on an `nrows x ncols` operator.
    ///
    /// # Panics
    ///
    /// Unless `1 <= nsteps <= min(nrows, ncols)`.
    pub(crate) fn new(nrows: usize, ncols: usize, nsteps: usize) -> Self {
        assert!(
            1 <= nsteps && nsteps <= nrows && nsteps <= ncols,
            "the number of Lanczos steps must lie between 1 and the smaller dimension"
        );
        let zero = T::from_real(Real::<T>::zero());
        Self {
            nrows,
            ncols,
            nsteps,
            p: vec![zero; nrows * nsteps],
            q: vec![zero; ncols * nsteps],
            alpha: vec![Real::<T>::zero(); nsteps],
            beta: vec![Real::<T>::zero(); nsteps - 1],
            workspace: vec![zero; nsteps],
            rank: 0,
            error: Real::<T>::zero(),
        }
    }

    /// The stack [`compute`](Self::compute) needs for the products with
    /// `matrix`.
    pub(crate) fn compute_scratch(matrix: &(impl BiLinOp<T> + ?Sized)) -> StackReq {
        matrix
            .apply_scratch(1, Par::Seq)
            .or(matrix.transpose_apply_scratch(1, Par::Seq))
    }

    /// Bidiagonalizes `matrix`, starting from the right Lanczos vector
    /// `start_vector`, until the estimated relative error in the Frobenius
    /// norm is at most `tolerance` or the storage is full.
    ///
    /// `start_vector` must have norm one; it is used as it is. `stack` must
    /// satisfy [`compute_scratch`](Self::compute_scratch).
    ///
    /// # Panics
    ///
    /// If the shape of `matrix` or the length of `start_vector` does not
    /// match the storage.
    pub(crate) fn compute(
        &mut self,
        matrix: &(impl BiLinOp<T> + ?Sized),
        tolerance: Real<T>,
        start_vector: &[T],
        stack: &mut MemStack,
    ) {
        let (m, n, nsteps) = (self.nrows, self.ncols, self.nsteps);
        assert_eq!((matrix.nrows(), matrix.ncols()), (m, n));
        assert_eq!(start_vector.len(), n);
        let par = Par::Seq;

        self.q[..n].copy_from_slice(start_vector);
        // p0 <- A q0
        matrix.apply(
            ColMut::from_slice_mut(&mut self.p[..m]).as_mat_mut(),
            ColRef::from_slice(&self.q[..n]).as_mat(),
            par,
            stack,
        );
        let a1 = normalize(&mut self.p[..m]);
        self.alpha[0] = a1;

        let tol2 = tolerance * tolerance;
        // Estimate of the squared Frobenius norm of A.
        let mut fnorm_a = a1 * a1;
        self.error = Real::<T>::zero();
        let mut irank = 1;
        let candidate = proto::candidate();

        while irank < nsteps {
            let (p_done, p_rest) = self.p.split_at_mut(irank * m);
            let (q_done, q_rest) = self.q.split_at_mut(irank * n);
            let p1 = &p_done[(irank - 1) * m..];
            let q1 = &q_done[(irank - 1) * n..];
            let p2 = &mut p_rest[..m];
            let q2 = &mut q_rest[..n];
            let tmp = &mut self.workspace[..irank];
            //
            // --- Recursion for the right Lanczos vector
            //
            // q2 <- A^H p1 - alpha(i-1) q1
            matrix.adjoint_apply(
                ColMut::from_slice_mut(q2).as_mat_mut(),
                ColRef::from_slice(p1).as_mat(),
                par,
                stack,
            );
            subtract_scaled(q2, self.alpha[irank - 1], q1);
            // PROTOTYPE (#52): candidates of the orthogonalization.
            let (b1, q_collapsed) = proto::orthogonalize(
                q2,
                MatRef::from_column_major_slice(q_done, n, irank),
                tmp,
                candidate,
                Float::sqrt(fnorm_a),
            );
            self.beta[irank - 1] = b1;
            if q_collapsed {
                // The right vector is a rounding error: it is not kept.
                proto::STOPS_BETA.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                self.error = b1 * b1 / fnorm_a;
                break;
            }
            //
            // --- Recursion for the left Lanczos vector
            //
            // p2 <- A q2 - beta(i-1) p1
            matrix.apply(
                ColMut::from_slice_mut(p2).as_mat_mut(),
                ColRef::from_slice(q2).as_mat(),
                par,
                stack,
            );
            subtract_scaled(p2, b1, p1);
            let (a2, p_collapsed) = proto::orthogonalize(
                p2,
                MatRef::from_column_major_slice(p_done, m, irank),
                tmp,
                candidate,
                Float::sqrt(fnorm_a + b1 * b1),
            );
            self.alpha[irank] = a2;
            // A step that meets the accuracy ends as on master, collapsed or
            // not: the stop is for a left vector that collapsed after a right
            // vector that did not.
            let converged = (a2 * a2 + b1 * b1) / (fnorm_a + a2 * a2 + b1 * b1) <= tol2;
            if p_collapsed && !converged {
                // The left vector is a rounding error: it is set to zero. The
                // right vector of the step is sound and is kept.
                proto::STOPS_ALPHA.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                for x in p2.iter_mut() {
                    *x = T::from_real(Real::<T>::zero());
                }
                self.alpha[irank] = Real::<T>::zero();
                fnorm_a += b1 * b1;
                self.error = b1 * b1 / fnorm_a;
                irank += 1;
                break;
            }
            //
            // Update the estimate of the Frobenius norm of A,
            //
            //   ||A||_F^2 = sum_k (alpha_k^2 + beta_k^2).
            //
            let t = a2 * a2 + b1 * b1;
            fnorm_a += t;
            self.error = t / fnorm_a;
            if self.error <= tol2 {
                break; // converged
            }
            irank += 1;
        }

        self.rank = irank;
    }

    /// Number of steps `k` of the last [`compute`](Self::compute): the first
    /// at which the tolerance was met, or the number of steps of the storage.
    /// Zero before the first computation.
    pub(crate) fn rank(&self) -> usize {
        self.rank
    }

    /// The coefficient $\\beta_k$ of the step after the last of
    /// [`compute`](Self::compute): the norm of
    /// $A^{\\ast} p_k - \\alpha_k q_k$, orthogonalized against $Q_k$. It is
    /// zero, up to rounding, when the right Lanczos vectors span the row
    /// space of the operator. `work` holds one entry per column of the
    /// operator and `stack` must satisfy
    /// [`compute_scratch`](Self::compute_scratch).
    ///
    /// This is no part of the oracle (ADR 0005).
    ///
    /// # Panics
    ///
    /// Before the first computation.
    pub(crate) fn next_beta(
        &mut self,
        matrix: &(impl BiLinOp<T> + ?Sized),
        work: &mut [T],
        stack: &mut MemStack,
    ) -> Real<T> {
        let (m, n, k) = (self.nrows, self.ncols, self.rank);
        assert!(k >= 1 && work.len() == n);
        matrix.adjoint_apply(
            ColMut::from_slice_mut(work).as_mat_mut(),
            ColRef::from_slice(&self.p[(k - 1) * m..k * m]).as_mat(),
            Par::Seq,
            stack,
        );
        subtract_scaled(work, self.alpha[k - 1], &self.q[(k - 1) * n..k * n]);
        reorthogonalize(
            work,
            MatRef::from_column_major_slice(&self.q[..k * n], n, k),
            &mut self.workspace[..k],
        );
        Float::sqrt(
            work.iter()
                .fold(Real::<T>::zero(), |sum, &x| sum + x.abs2()),
        )
    }

    /// The estimate of `||A - P B Q^H||_F^2 / ||A||_F^2` of the last step
    /// taken; zero if none was taken beyond the first.
    #[cfg(test)]
    pub(crate) fn error(&self) -> Real<T> {
        self.error
    }

    /// The left Lanczos vectors: the `nrows x rank` matrix `P`.
    pub(crate) fn p(&self) -> MatRef<'_, T> {
        MatRef::from_column_major_slice(&self.p[..self.nrows * self.rank], self.nrows, self.rank)
    }

    /// The right Lanczos vectors: the `ncols x rank` matrix `Q`.
    pub(crate) fn q(&self) -> MatRef<'_, T> {
        MatRef::from_column_major_slice(&self.q[..self.ncols * self.rank], self.ncols, self.rank)
    }

    /// The diagonal of the bidiagonal matrix `B`: `rank` entries.
    pub(crate) fn alpha(&self) -> &[Real<T>] {
        &self.alpha[..self.rank]
    }

    /// The superdiagonal of the bidiagonal matrix `B`: `rank - 1` entries.
    pub(crate) fn beta(&self) -> &[Real<T>] {
        &self.beta[..self.rank.saturating_sub(1)]
    }
}

/// `v <- v - a w`.
fn subtract_scaled<T: Scalar>(v: &mut [T], a: Real<T>, w: &[T]) {
    for (x, &y) in v.iter_mut().zip(w) {
        *x -= y.mul_real(a);
    }
}

/// Scales `v` to norm one, unless it is zero, and returns the norm it had.
fn normalize<T: Scalar>(v: &mut [T]) -> Real<T> {
    let norm = Float::sqrt(v.iter().fold(Real::<T>::zero(), |sum, &x| sum + x.abs2()));
    if norm > Real::<T>::zero() {
        let scale = Real::<T>::one() / norm;
        for x in v.iter_mut() {
            *x = x.mul_real(scale);
        }
    }
    norm
}

/// `v <- v - B (B^H v)`: one pass of the classical Gram-Schmidt process
/// against the columns of `basis`. `tmp` holds one entry per column.
fn reorthogonalize<T: Scalar>(v: &mut [T], basis: MatRef<'_, T>, tmp: &mut [T]) {
    let one = T::from_real(Real::<T>::one());
    matmul(
        ColMut::from_slice_mut(tmp).as_mat_mut(),
        Accum::Replace,
        basis.adjoint(),
        ColRef::from_slice(v).as_mat(),
        one,
        Par::Seq,
    );
    matmul(
        ColMut::from_slice_mut(v).as_mat_mut(),
        Accum::Add,
        basis,
        ColRef::from_slice(tmp).as_mat(),
        T::from_real(-Real::<T>::one()),
        Par::Seq,
    );
}

/// PROTOTYPE (#52), throwaway: the candidates for a bidiagonalization that
/// survives a breakdown, switched by `MXPFIT_LANCZOS_CANDIDATE`
/// (`0`, `a`, `b`, `c`, `d`, `e`) or by [`proto::set_candidate`].
pub(crate) mod proto {
    use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

    use super::*;

    pub(crate) const MASTER: u8 = 0;
    /// An unconditional second pass.
    pub(crate) const A: u8 = 1;
    /// A second pass under the criterion of Daniel, Gragg, Kaufman, Stewart.
    pub(crate) const B: u8 = 2;
    /// A stop when the coefficient is at rounding level.
    pub(crate) const C: u8 = 3;
    /// B and C.
    pub(crate) const D: u8 = 4;
    /// B, and a stop when the second pass fails the criterion again (the
    /// vector is declared zero); no absolute threshold.
    pub(crate) const E: u8 = 5;

    static CANDIDATE: AtomicU8 = AtomicU8::new(u8::MAX);
    /// The threshold of the stop of C and D, in units of
    /// `epsilon * ||A||_F (estimated)`, as the bits of an `f64`.
    static THRESHOLD: AtomicU64 = AtomicU64::new(0);
    pub(crate) static SECOND_PASSES: AtomicU64 = AtomicU64::new(0);
    pub(crate) static STOPS_ALPHA: AtomicU64 = AtomicU64::new(0);
    pub(crate) static STOPS_BETA: AtomicU64 = AtomicU64::new(0);

    pub(crate) fn candidate() -> u8 {
        let c = CANDIDATE.load(Ordering::Relaxed);
        if c != u8::MAX {
            return c;
        }
        let c = match std::env::var("MXPFIT_LANCZOS_CANDIDATE").as_deref() {
            Ok("a") => A,
            Ok("b") => B,
            Ok("c") => C,
            Ok("d") => D,
            Ok("e") => E,
            _ => MASTER,
        };
        if let Ok(t) = std::env::var("MXPFIT_LANCZOS_THRESHOLD") {
            set_threshold(t.parse().expect("a number"));
        }
        CANDIDATE.store(c, Ordering::Relaxed);
        c
    }

    pub(crate) fn set_candidate(c: u8) {
        CANDIDATE.store(c, Ordering::Relaxed);
    }

    pub(crate) fn set_threshold(t: f64) {
        THRESHOLD.store(t.to_bits(), Ordering::Relaxed);
    }

    fn threshold() -> f64 {
        let t = f64::from_bits(THRESHOLD.load(Ordering::Relaxed));
        if t == 0.0 { 1.0 } else { t }
    }

    fn norm<T: Scalar>(v: &[T]) -> Real<T> {
        Float::sqrt(v.iter().fold(Real::<T>::zero(), |sum, &x| sum + x.abs2()))
    }

    /// Orthogonalizes `v` against `basis` as the candidate says and scales
    /// it to norm one. Returns the norm it had and whether the candidate
    /// takes it for a rounding error. `scale` estimates the norm of the
    /// operator.
    pub(crate) fn orthogonalize<T: Scalar>(
        v: &mut [T],
        basis: MatRef<'_, T>,
        tmp: &mut [T],
        candidate: u8,
        scale: Real<T>,
    ) -> (Real<T>, bool) {
        let mut collapsed = false;
        match candidate {
            A => {
                reorthogonalize(v, basis, tmp);
                reorthogonalize(v, basis, tmp);
            }
            B | D | E => {
                let before = norm(v);
                reorthogonalize(v, basis, tmp);
                let after = norm(v);
                let eta = Float::sqrt(<Real<T> as NumCast>::from(0.5).unwrap());
                if after < eta * before {
                    SECOND_PASSES.fetch_add(1, Ordering::Relaxed);
                    reorthogonalize(v, basis, tmp);
                    if candidate == E && norm(v) < eta * after {
                        collapsed = true;
                    }
                }
            }
            _ => reorthogonalize(v, basis, tmp),
        }
        let size = normalize(v);
        if candidate == C || candidate == D {
            let floor = <Real<T> as NumCast>::from(threshold()).unwrap()
                * Real::<T>::epsilon()
                * scale;
            collapsed = floor > Real::<T>::zero() && size <= floor;
        }
        (size, collapsed)
    }
}

#[cfg(test)]
mod tests {
    use faer::Mat;
    use faer::dyn_stack::MemBuffer;
    use num_complex::Complex;
    use serde_json::Value;

    use super::*;
    use crate::fixtures;
    use crate::hankel::HankelOperator;
    use crate::test_support::{C64, Random, TestScalar};

    /// A matrix in double precision, column-major: what the checks of the
    /// tests are computed on, by plain loops.
    #[derive(Clone, Debug)]
    struct Wide {
        nrows: usize,
        ncols: usize,
        data: Vec<C64>,
    }

    impl Wide {
        fn of<T: TestScalar>(matrix: MatRef<'_, T>) -> Self {
            let (nrows, ncols) = (matrix.nrows(), matrix.ncols());
            let mut data = Vec::with_capacity(nrows * ncols);
            for j in 0..ncols {
                for i in 0..nrows {
                    data.push(matrix[(i, j)].to_c64());
                }
            }
            Self { nrows, ncols, data }
        }

        fn col(&self, j: usize) -> &[C64] {
            &self.data[j * self.nrows..(j + 1) * self.nrows]
        }

        /// `A x`.
        fn times(&self, x: &[C64]) -> Vec<C64> {
            let mut y = vec![C64::new(0.0, 0.0); self.nrows];
            for (j, &xj) in x.iter().enumerate() {
                for (yi, &a) in y.iter_mut().zip(self.col(j)) {
                    *yi += a * xj;
                }
            }
            y
        }

        /// `A^H x`.
        fn adjoint_times(&self, x: &[C64]) -> Vec<C64> {
            (0..self.ncols).map(|j| inner(self.col(j), x)).collect()
        }

        fn frobenius_norm(&self) -> f64 {
            norm(&self.data)
        }

        /// The largest modulus of an entry of `A^H A - I`.
        fn orthogonality_defect(&self) -> f64 {
            let mut defect = 0.0f64;
            for j in 0..self.ncols {
                for k in 0..self.ncols {
                    let identity = if j == k { 1.0 } else { 0.0 };
                    defect = defect.max((inner(self.col(j), self.col(k)) - identity).norm());
                }
            }
            defect
        }
    }

    /// `x^H y`.
    fn inner(x: &[C64], y: &[C64]) -> C64 {
        x.iter().zip(y).map(|(a, b)| a.conj() * b).sum()
    }

    fn norm(x: &[C64]) -> f64 {
        x.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt()
    }

    /// `x - a y - b z`.
    fn residual(x: &[C64], a: f64, y: &[C64], b: f64, z: &[C64]) -> Vec<C64> {
        (0..x.len()).map(|i| x[i] - y[i] * a - z[i] * b).collect()
    }

    fn widen<T: TestScalar>(values: &[Real<T>]) -> Vec<f64> {
        values.iter().map(|&x| T::real_to_f64(x)).collect()
    }

    /// A random vector of norm one.
    fn unit_vector<T: TestScalar>(random: &mut Random, len: usize) -> Vec<T> {
        let mut vector: Vec<T> = (0..len).map(|_| random.scalar()).collect();
        normalize(&mut vector);
        vector
    }

    /// The bidiagonalization of `matrix` in new storage, on a stack of
    /// exactly the size the kernel asks for.
    fn bidiagonalize<T: TestScalar>(
        matrix: &impl BiLinOp<T>,
        nsteps: usize,
        tolerance: f64,
        start_vector: &[T],
    ) -> PartialLanczosBidiagonalization<T> {
        let mut lanczos =
            PartialLanczosBidiagonalization::new(matrix.nrows(), matrix.ncols(), nsteps);
        let mut buffer = MemBuffer::new(PartialLanczosBidiagonalization::compute_scratch(matrix));
        lanczos.compute(
            matrix,
            T::real_from_f64(tolerance),
            start_vector,
            MemStack::new(&mut buffer),
        );
        lanczos
    }

    /// Bounds of the tests that do not read the oracle, in units of the
    /// machine epsilon: on an entry of `P^H P - I` and `Q^H Q - I`, and on
    /// the norm of the residual of a recurrence relation relative to the
    /// Frobenius norm of the matrix.
    const ORTHOGONALITY_BOUND: f64 = 20.0;
    const RELATION_BOUND: f64 = 20.0;

    fn the_relations_hold_on_a_dense_matrix<T: TestScalar>() {
        let mut random = Random(0x1a2c);
        // Tall, wide and square; as many steps as the matrix allows, and fewer.
        for (nrows, ncols, nsteps) in [(40, 30, 30), (30, 40, 12), (25, 25, 25), (9, 7, 1)] {
            let context = format!("{} {nrows} x {ncols}, {nsteps} steps", T::TAG);
            let a = random.matrix::<T>(nrows, ncols);
            let start_vector = unit_vector::<T>(&mut random, ncols);

            // A tolerance of zero: the bidiagonalization takes every step.
            let lanczos = bidiagonalize(&a, nsteps, 0.0, &start_vector);

            assert_eq!(lanczos.rank(), nsteps, "{context}");
            let (p, q) = (Wide::of(lanczos.p()), Wide::of(lanczos.q()));
            let (alpha, beta) = (widen::<T>(lanczos.alpha()), widen::<T>(lanczos.beta()));
            assert_eq!((p.nrows, p.ncols), (nrows, nsteps), "{context}");
            assert_eq!((q.nrows, q.ncols), (ncols, nsteps), "{context}");
            assert_eq!((alpha.len(), beta.len()), (nsteps, nsteps - 1), "{context}");
            assert!(alpha.iter().chain(&beta).all(|&x| x > 0.0), "{context}");
            // The starting vector is the first right Lanczos vector, untouched.
            assert_eq!(
                lanczos.q().col(0).iter().copied().collect::<Vec<T>>(),
                start_vector
            );

            // Both bases are orthonormal.
            assert!(
                p.orthogonality_defect() <= ORTHOGONALITY_BOUND * T::EPSILON,
                "{context}: P^H P - I = {:.1} eps",
                p.orthogonality_defect() / T::EPSILON
            );
            assert!(
                q.orthogonality_defect() <= ORTHOGONALITY_BOUND * T::EPSILON,
                "{context}: Q^H Q - I = {:.1} eps",
                q.orthogonality_defect() / T::EPSILON
            );

            let a = Wide::of(a.as_ref());
            let bound = RELATION_BOUND * T::EPSILON * a.frobenius_norm();
            let zeros = vec![C64::new(0.0, 0.0); nrows.max(ncols)];
            for j in 0..nsteps {
                // A q_j = beta_{j-1} p_{j-1} + alpha_j p_j   (A Q = P B)
                let (beta_before, p_before) = if j == 0 {
                    (0.0, &zeros[..nrows])
                } else {
                    (beta[j - 1], p.col(j - 1))
                };
                let r = residual(
                    &a.times(q.col(j)),
                    alpha[j],
                    p.col(j),
                    beta_before,
                    p_before,
                );
                assert!(
                    norm(&r) <= bound,
                    "{context}: A q_{j} deviates by {:.1} eps",
                    norm(&r) / a.frobenius_norm() / T::EPSILON
                );
                // A^H p_j = alpha_j q_j + beta_j q_{j+1}   (A^H P = Q B^T + ...)
                if j + 1 < nsteps {
                    let r = residual(
                        &a.adjoint_times(p.col(j)),
                        alpha[j],
                        q.col(j),
                        beta[j],
                        q.col(j + 1),
                    );
                    assert!(
                        norm(&r) <= bound,
                        "{context}: A^H p_{j} deviates by {:.1} eps",
                        norm(&r) / a.frobenius_norm() / T::EPSILON
                    );
                }
            }
        }
    }

    #[test]
    fn the_relations_hold_and_both_bases_are_orthonormal_on_a_dense_matrix() {
        the_relations_hold_on_a_dense_matrix::<f32>();
        the_relations_hold_on_a_dense_matrix::<Complex<f32>>();
        the_relations_hold_on_a_dense_matrix::<f64>();
        the_relations_hold_on_a_dense_matrix::<Complex<f64>>();
    }

    /// `P B Q^H` of the bidiagonalization.
    fn reconstruction<T: TestScalar>(lanczos: &PartialLanczosBidiagonalization<T>) -> Wide {
        let (p, q) = (Wide::of(lanczos.p()), Wide::of(lanczos.q()));
        let (alpha, beta) = (widen::<T>(lanczos.alpha()), widen::<T>(lanczos.beta()));
        let mut data = vec![C64::new(0.0, 0.0); p.nrows * q.nrows];
        for k in 0..lanczos.rank() {
            // Column k of P B.
            let mut pb: Vec<C64> = p.col(k).iter().map(|&x| x * alpha[k]).collect();
            if k > 0 {
                for (x, &y) in pb.iter_mut().zip(p.col(k - 1)) {
                    *x += y * beta[k - 1];
                }
            }
            for (j, qjk) in q.col(k).iter().enumerate() {
                for (i, &x) in pb.iter().enumerate() {
                    data[j * p.nrows + i] += x * qjk.conj();
                }
            }
        }
        Wide {
            nrows: p.nrows,
            ncols: q.nrows,
            data,
        }
    }

    fn the_bidiagonalization_stops_at_the_rank_of_a_matrix_of_low_rank<T: TestScalar>() {
        let mut random = Random(0x10e);
        let (nrows, ncols, rank, nsteps) = (40, 30, 5, 20);
        // A sum of `rank` outer products.
        let (x, y) = (
            random.matrix::<T>(nrows, rank),
            random.matrix::<T>(ncols, rank),
        );
        let a = Mat::from_fn(nrows, ncols, |i, j| {
            let mut sum = T::from_c64(C64::new(0.0, 0.0));
            for k in 0..rank {
                sum += x[(i, k)] * y[(j, k)];
            }
            sum
        });
        // A starting vector in the row space of the matrix, the span of the
        // conjugated columns of `y`: the right Lanczos vectors then span
        // that space after `rank` steps. (From any other starting vector
        // they need one step more, for its component in the null space.)
        let mut start_vector: Vec<T> = (0..ncols)
            .map(|j| T::from_c64((y[(j, 0)].to_c64() + y[(j, 1)].to_c64()).conj()))
            .collect();
        normalize(&mut start_vector);
        let tolerance = 1.0e3 * T::EPSILON;

        let lanczos = bidiagonalize(&a, nsteps, tolerance, &start_vector);

        assert_eq!(lanczos.rank(), rank, "{}", T::TAG);
        assert_eq!(lanczos.alpha().len(), rank);
        assert_eq!(lanczos.beta().len(), rank - 1);
        assert_eq!((lanczos.p().nrows(), lanczos.p().ncols()), (nrows, rank));
        assert_eq!((lanczos.q().nrows(), lanczos.q().ncols()), (ncols, rank));
        // The estimate the bidiagonalization stopped on, and the error it
        // estimates.
        let error = T::real_to_f64(lanczos.error());
        assert!(error <= tolerance * tolerance, "{}: {error:e}", T::TAG);
        let a = Wide::of(a.as_ref());
        let difference: Vec<C64> = reconstruction(&lanczos)
            .data
            .iter()
            .zip(&a.data)
            .map(|(x, y)| x - y)
            .collect();
        assert!(
            norm(&difference) <= tolerance * a.frobenius_norm(),
            "{}: ||A - P B Q^H|| = {:.1} eps ||A||",
            T::TAG,
            norm(&difference) / a.frobenius_norm() / T::EPSILON
        );
    }

    #[test]
    fn the_bidiagonalization_stops_at_the_rank_of_a_matrix_of_low_rank_in_all_scalars() {
        the_bidiagonalization_stops_at_the_rank_of_a_matrix_of_low_rank::<f32>();
        the_bidiagonalization_stops_at_the_rank_of_a_matrix_of_low_rank::<Complex<f32>>();
        the_bidiagonalization_stops_at_the_rank_of_a_matrix_of_low_rank::<f64>();
        the_bidiagonalization_stops_at_the_rank_of_a_matrix_of_low_rank::<Complex<f64>>();
    }

    /// A matrix of a fixture (`rows`, `cols`, column-major `data`).
    fn matrix<T: TestScalar>(value: &Value) -> Mat<T> {
        let nrows = value["rows"].as_u64().unwrap() as usize;
        let ncols = value["cols"].as_u64().unwrap() as usize;
        let data = value["data"].as_array().unwrap();
        assert_eq!(data.len(), nrows * ncols);
        Mat::from_fn(nrows, ncols, |i, j| T::from_fixture(&data[j * nrows + i]))
    }

    fn vector<T: TestScalar>(value: &Value) -> Vec<T> {
        value
            .as_array()
            .unwrap()
            .iter()
            .map(T::from_fixture)
            .collect()
    }

    /// The reals of a fixture, rounded to the real type of `T` as the
    /// oracle had them.
    fn reals<T: TestScalar>(value: &Value) -> Vec<f64> {
        value
            .as_array()
            .unwrap()
            .iter()
            .map(|x| T::real_to_f64(T::real_from_f64(fixtures::real(x).unwrap())))
            .collect()
    }

    /// Bound on the weighted deviation from the oracle, in units of the
    /// machine epsilon (the exception of ADR 0001 for this kernel).
    const ORACLE_BOUND: f64 = 150.0;

    /// The largest weighted deviation of the bidiagonalization from the
    /// output of the oracle, in units of the machine epsilon.
    ///
    /// A trailing Lanczos vector is determined only to about
    /// `eps * alpha(0) / alpha(k)`, so every deviation is measured on the
    /// scale of the largest coefficient: `|x - x'| / alpha(0)` for a
    /// coefficient `alpha(k)` or `beta(k)`,
    /// `||v - v'|| / ||v'|| * alpha(k) / alpha(0)` for column `k` of `P` or
    /// `Q`, and the difference of the square roots of the error estimates.
    fn weighted_deviation<T: TestScalar>(
        lanczos: &PartialLanczosBidiagonalization<T>,
        expected: &Value,
    ) -> f64 {
        let alpha = reals::<T>(&expected["alpha"]);
        let beta = reals::<T>(&expected["beta"]);
        let error = reals::<T>(&Value::Array(vec![expected["error"].clone()]))[0];
        let p = Wide::of(matrix::<T>(&expected["P"]).as_ref());
        let q = Wide::of(matrix::<T>(&expected["Q"]).as_ref());
        let got_p = Wide::of(lanczos.p());
        let got_q = Wide::of(lanczos.q());
        assert_eq!((got_p.nrows, got_p.ncols), (p.nrows, p.ncols));
        assert_eq!((got_q.nrows, got_q.ncols), (q.nrows, q.ncols));

        let scale = alpha[0];
        let mut deviation = (T::real_to_f64(lanczos.error()).sqrt() - error.sqrt()).abs();
        let coefficients = widen::<T>(lanczos.alpha())
            .into_iter()
            .zip(&alpha)
            .chain(widen::<T>(lanczos.beta()).into_iter().zip(&beta));
        for (got, expected) in coefficients {
            deviation = deviation.max((got - expected).abs() / scale);
        }
        for (got, expected) in [(&got_p, &p), (&got_q, &q)] {
            for (k, &weight) in alpha.iter().enumerate() {
                let difference: Vec<C64> = got
                    .col(k)
                    .iter()
                    .zip(expected.col(k))
                    .map(|(x, y)| x - y)
                    .collect();
                let relative = norm(&difference) / norm(expected.col(k));
                deviation = deviation.max(relative * weight / scale);
            }
        }
        // A NaN must not pass as "not greater than".
        if deviation.is_nan() {
            f64::INFINITY
        } else {
            deviation / T::EPSILON
        }
    }

    fn the_bidiagonalization_agrees_with_the_oracle<T: TestScalar>(variant: &str) {
        let name = format!("kernel/lanczos_{variant}_{}.json", T::TAG);
        let Some(fixture) = fixtures::load(&name) else {
            return;
        };
        let a = matrix::<T>(&fixture.input["A"]);
        let nsteps = fixture.input["nsteps"].as_u64().unwrap() as usize;
        let tolerance = fixtures::real(&fixture.input["tolerance"]).unwrap();
        let start_vector = vector::<T>(&fixture.input["start_vector"]);
        let rank = fixture.output["rank"].as_u64().unwrap() as usize;

        let lanczos = bidiagonalize(&a, nsteps, tolerance, &start_vector);

        assert_eq!(lanczos.rank(), rank, "{name}");
        let deviation = weighted_deviation(&lanczos, &fixture.output);
        assert!(deviation <= ORACLE_BOUND, "{name}: {deviation:.1} eps");

        // The matrices of the variant `sinc_n256` are Hankel matrices: the
        // same through the products by FFT.
        if variant == "sinc_n256" {
            let (nrows, ncols) = (a.nrows(), a.ncols());
            let coeffs: Vec<T> = (0..nrows + ncols - 1)
                .map(|k| {
                    if k < nrows {
                        a[(k, 0)]
                    } else {
                        a[(nrows - 1, k - nrows + 1)]
                    }
                })
                .collect();
            let operator = HankelOperator::new(nrows, ncols, &coeffs);

            let lanczos = bidiagonalize(&operator, nsteps, tolerance, &start_vector);

            assert_eq!(lanczos.rank(), rank, "{name}, Hankel operator");
            let deviation = weighted_deviation(&lanczos, &fixture.output);
            assert!(
                deviation <= ORACLE_BOUND,
                "{name}, Hankel operator: {deviation:.1} eps"
            );
        }
    }

    macro_rules! oracle_tests {
        ($($name:ident: $scalar:ty, $variant:literal;)*) => {$(
            #[test]
            fn $name() {
                the_bidiagonalization_agrees_with_the_oracle::<$scalar>($variant);
            }
        )*};
    }

    oracle_tests! {
        agrees_with_the_oracle_random_f32: f32, "random";
        agrees_with_the_oracle_random_c32: Complex<f32>, "random";
        agrees_with_the_oracle_random_f64: f64, "random";
        agrees_with_the_oracle_random_c64: Complex<f64>, "random";
        agrees_with_the_oracle_sinc_n256_f32: f32, "sinc_n256";
        agrees_with_the_oracle_sinc_n256_c32: Complex<f32>, "sinc_n256";
        agrees_with_the_oracle_sinc_n256_f64: f64, "sinc_n256";
        agrees_with_the_oracle_sinc_n256_c64: Complex<f64>, "sinc_n256";
    }

    fn a_repeated_computation_allocates_nothing_and_gives_the_same<T: TestScalar>() {
        let mut random = Random(0xa110c);
        let (nrows, ncols, nsteps) = (60, 41, 20);
        let coeffs: Vec<T> = (0..nrows + ncols - 1).map(|_| random.scalar()).collect();
        let operator = HankelOperator::new(nrows, ncols, &coeffs);
        let dense = random.matrix::<T>(nrows, ncols);
        let start_vector = unit_vector::<T>(&mut random, ncols);
        let first = bidiagonalize(&operator, nsteps, 0.0, &start_vector);
        let mut lanczos = PartialLanczosBidiagonalization::<T>::new(nrows, ncols, nsteps);
        let mut buffer = MemBuffer::new(
            PartialLanczosBidiagonalization::compute_scratch(&operator)
                .or(PartialLanczosBidiagonalization::compute_scratch(&dense)),
        );
        let tolerance = T::real_from_f64(0.0);

        let allocations = crate::allocations::count(|| {
            let stack = MemStack::new(&mut buffer);
            // Another matrix in between leaves nothing behind in the storage.
            lanczos.compute(&dense, tolerance, &start_vector, stack);
            lanczos.compute(&operator, tolerance, &start_vector, stack);
        });

        assert_eq!(allocations, 0, "{}", T::TAG);
        assert_eq!(lanczos.rank(), first.rank());
        assert_eq!(lanczos.alpha(), first.alpha());
        assert_eq!(lanczos.beta(), first.beta());
        assert_eq!(lanczos.p(), first.p());
        assert_eq!(lanczos.q(), first.q());
    }

    #[test]
    fn a_repeated_computation_allocates_nothing_and_gives_the_same_in_all_scalars() {
        a_repeated_computation_allocates_nothing_and_gives_the_same::<f32>();
        a_repeated_computation_allocates_nothing_and_gives_the_same::<Complex<f32>>();
        a_repeated_computation_allocates_nothing_and_gives_the_same::<f64>();
        a_repeated_computation_allocates_nothing_and_gives_the_same::<Complex<f64>>();
    }
}
