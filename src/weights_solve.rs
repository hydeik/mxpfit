//! The least-squares solve for the weights of a fitted exponential sum.
//!
//! The weights $w$ minimize $\lVert V w - b \rVert_2$, where
//! $V_{ij} = z_j^i$ is the column Vandermonde matrix in the Prony roots $z_j$
//! and $b$ holds the samples. The solve has two paths (ADR 0004):
//!
//! - a conjugate gradient iteration on the normal equations (CGLS),
//!   preconditioned with the $L D L^H$ factorization of the Gramian
//!   $V^H V$, which is computed in $O(n^2)$ operations from the roots alone
//!   (Algorithm C of Demeure 1989);
//! - the dense solve, taken when the iteration does not converge: a
//!   column-pivoted QR factorization of $V$ with its columns scaled to the
//!   largest modulus one (ADR 0009), then the singular value decomposition of
//!   the triangular factor, truncated by the rule of Eigen's
//!   `SVDBase::rank()`.
//!
//! The Vandermonde matrix, the factorization of the Gramian and the
//! iteration are ports of `vandermonde_matrix.hpp`,
//! `vandermonde_least_squares.hpp` and Eigen's
//! `LeastSquaresConjugateGradient`. There are three departures from the
//! oracle: the dense solve, for which the oracle uses Eigen's Jacobi SVD of
//! the matrix as it is; the precision of the factorization, which is double
//! precision for the single precision scalars as well (ADR 0008); and an
//! iteration whose norms overflow, which counts as not converged (ADR 0009).
//!
//! The kernel is generic over the four scalars. The Prony roots are complex
//! also for real samples, so a fit calls it in the complex type, with the
//! samples cast. The caller is the [root fit](crate::root_fit), which decides
//! whether to try the iteration first and what becomes of the weights.

use faer::dyn_stack::{MemStack, StackReq};
use faer::linalg::householder::{
    apply_block_householder_sequence_transpose_on_the_left_in_place_scratch,
    apply_block_householder_sequence_transpose_on_the_left_in_place_with_conj,
};
use faer::linalg::qr::col_pivoting::factor as col_piv_qr;
use faer::linalg::qr::no_pivoting::factor as householder;
use faer::matrix_free::{BiLinOp, LinOp};
use faer::{ColMut, ColRef, Conj, MatMut, MatRef, Par};
use num_complex::Complex;
use num_traits::{Float, NumCast};

use crate::dense_decomposition::{SingularVectors, SvdWorkspace};
use crate::error::{Error, Stage};
use crate::scalar::{Field, Real, Scalar};
use crate::scratch::{Scratch, refill};
use crate::storage::Storage;
use crate::vector_state::zero_upper;

/// The real number `value` in the real type of the scalar `T`.
fn real_of<T: Scalar>(value: usize) -> Real<T> {
    <Real<T> as NumCast>::from(value).expect("an integer converts to a floating-point number")
}

/// The quotient `a / b` of two scalars, by the division of the oracle.
///
/// On a generic scalar `a.div(b)` is ambiguous with `std::ops::Div::div`.
fn div<T: Scalar>(a: T, b: T) -> T {
    Field::div(a, b)
}

/// The scalar `value` in double precision; exact.
fn widen<T: Scalar>(value: T) -> Complex<f64> {
    let part = |x: Real<T>| <f64 as NumCast>::from(x).expect("a real scalar converts to `f64`");
    Complex::new(part(value.real()), part(value.imag()))
}

/// The scalar nearest to `value`, componentwise; a real scalar drops the
/// imaginary part.
fn narrow<T: Scalar>(value: Complex<f64>) -> T {
    let part = |x: f64| <Real<T> as NumCast>::from(x).expect("`f64` converts to a real scalar");
    T::from_re_im(part(value.re), part(value.im))
}

/// The column Vandermonde matrix $V_{ij} = z_j^i$, $i = 0, \dots, m - 1$, in
/// the roots $z_j$, as a linear operator.
#[derive(Debug)]
pub(crate) struct Vandermonde<'a, T> {
    rows: usize,
    roots: &'a [T],
}

impl<'a, T: Scalar> Vandermonde<'a, T> {
    /// The matrix with `rows` rows in the given roots.
    pub(crate) fn new(rows: usize, roots: &'a [T]) -> Self {
        Self { rows, roots }
    }

    /// `out <- V x`, or `conj(V) x`: the running powers of the roots times
    /// the entries of `x`, summed row by row.
    fn forward(
        &self,
        mut out: MatMut<'_, T>,
        rhs: MatRef<'_, T>,
        conjugate: bool,
        stack: &mut MemStack,
    ) {
        let n = self.roots.len();
        let (mut work, _) = stack.make_with(n, |_| T::zero_impl());
        for c in 0..rhs.ncols() {
            for (j, w) in work.iter_mut().enumerate() {
                *w = rhs[(j, c)];
            }
            if self.rows > 0 {
                out[(0, c)] = sum(&work);
            }
            for i in 1..self.rows {
                for (w, &z) in work.iter_mut().zip(self.roots) {
                    *w *= if conjugate { z.conj() } else { z };
                }
                out[(i, c)] = sum(&work);
            }
        }
    }

    /// `out <- V^T y`, or `V^H y`: Horner's rule, one polynomial per root.
    ///
    /// Each step of Horner's rule waits for the one before it, so the
    /// polynomials of [`HORNER_BLOCK`] roots are advanced together: the
    /// arithmetic of each is that of the oracle, one root after the other,
    /// and the processor works on the independent recurrences at once.
    fn backward(&self, mut out: MatMut<'_, T>, rhs: MatRef<'_, T>, conjugate: bool) {
        let zero = T::zero_impl();
        for c in 0..rhs.ncols() {
            let column = rhs.col(c).try_as_col_major();
            for (block, roots) in self.roots.chunks(HORNER_BLOCK).enumerate() {
                let mut z = [zero; HORNER_BLOCK];
                for (z, &root) in z.iter_mut().zip(roots) {
                    *z = if conjugate { root.conj() } else { root };
                }
                let mut s = [zero; HORNER_BLOCK];
                let mut step = |coefficient: T| {
                    for (s, &z) in s.iter_mut().zip(&z) {
                        *s = *s * z + coefficient;
                    }
                };
                match column {
                    Some(column) => column.as_slice().iter().rev().for_each(|&x| step(x)),
                    None => (0..self.rows).rev().for_each(|i| step(rhs[(i, c)])),
                }
                for (k, &s) in s.iter().take(roots.len()).enumerate() {
                    out[(block * HORNER_BLOCK + k, c)] = s;
                }
            }
        }
    }
}

/// The number of roots whose polynomials [`Vandermonde::backward`] evaluates
/// together.
const HORNER_BLOCK: usize = 8;

fn sum<T: Scalar>(values: &[T]) -> T {
    let mut s = T::zero_impl();
    for &value in values {
        s += value;
    }
    s
}

impl<T: Scalar> LinOp<T> for Vandermonde<'_, T> {
    fn apply_scratch(&self, _rhs_ncols: usize, _par: Par) -> StackReq {
        StackReq::new::<T>(self.roots.len())
    }

    fn nrows(&self) -> usize {
        self.rows
    }

    fn ncols(&self) -> usize {
        self.roots.len()
    }

    fn apply(&self, out: MatMut<'_, T>, rhs: MatRef<'_, T>, _par: Par, stack: &mut MemStack) {
        self.forward(out, rhs, false, stack);
    }

    fn conj_apply(&self, out: MatMut<'_, T>, rhs: MatRef<'_, T>, _par: Par, stack: &mut MemStack) {
        self.forward(out, rhs, true, stack);
    }
}

impl<T: Scalar> BiLinOp<T> for Vandermonde<'_, T> {
    fn transpose_apply_scratch(&self, _rhs_ncols: usize, _par: Par) -> StackReq {
        StackReq::EMPTY
    }

    fn transpose_apply(
        &self,
        out: MatMut<'_, T>,
        rhs: MatRef<'_, T>,
        _par: Par,
        _stack: &mut MemStack,
    ) {
        self.backward(out, rhs, false);
    }

    fn adjoint_apply(
        &self,
        out: MatMut<'_, T>,
        rhs: MatRef<'_, T>,
        _par: Par,
        _stack: &mut MemStack,
    ) {
        self.backward(out, rhs, true);
    }
}

/// The factorization $V^H V = L D L^H$ of the Gramian of a Vandermonde
/// matrix, with $L$ unit lower triangular and $D$ diagonal: the
/// preconditioner of the conjugate gradient iteration.
///
/// The factorization runs in double precision for every scalar, and its
/// factors are stored in it; [`solve_in_place`](Self::solve_in_place) rounds
/// them to the scalar of its argument and runs in that scalar. In single
/// precision the entries of the Gramian would lose their digits for roots
/// within about `1 / rows` of the unit circle (ADR 0008).
///
/// The value owns its storage and the work vectors of the factorization;
/// [`factorize`](Self::factorize) reuses them.
#[derive(Debug)]
pub(crate) struct GramianLdlt {
    n: usize,
    /// Column-major; the diagonal holds `D`, the strict lower triangle `L`.
    ldlt: Vec<Complex<f64>>,
    /// The inverses of the diagonal entries; one for an entry that is zero.
    inverse_diagonal: Vec<Complex<f64>>,
    /// The generators of the displacement of the Gramian.
    generators: [Vec<Complex<f64>>; 4],
}

impl GramianLdlt {
    /// The factorization of the empty matrix; nothing is allocated.
    pub(crate) fn empty() -> Self {
        Self {
            n: 0,
            ldlt: Vec::new(),
            inverse_diagonal: Vec::new(),
            generators: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
        }
    }

    /// Factorizes the Gramian of the matrix with `rows` rows in `roots`,
    /// in the storage of this value.
    ///
    /// Port of `cholesky_vandermonde_gramian` and of
    /// `VandermondePreconditioner::factorize`: Algorithm C of Demeure (1989),
    /// which works on the displacement structure of the Gramian and never
    /// forms the matrix.
    ///
    /// For a root with $|1 - |z_k|^2| < \varepsilon^{1/3}$, with
    /// $\varepsilon$ the machine epsilon of double precision, the diagonal
    /// entry is computed as
    /// $\sigma_k^2 = h_{kk} - \sum_{j<k} |L_{kj}|^2 \sigma_j^2$, with
    /// $h_{kk}$ the diagonal entry of the Gramian: the quotient the algorithm
    /// takes otherwise is rounding noise on and next to the unit circle.
    pub(crate) fn factorize<T: Scalar>(&mut self, rows: usize, roots: &[T]) {
        let (m, n) = (rows, roots.len());
        let one = Complex::new(1.0, 0.0);
        let zero = Complex::new(0.0, 0.0);
        let near_unit_circle = f64::EPSILON.cbrt();
        let z = |i: usize| widen(roots[i]);
        let m_real = m as f64;
        // The power of the oracle: `x.powf(..)` would be that of
        // `num_complex`, which rounds differently.
        let pow = |x: Complex<f64>, exponent: f64| Field::powf(x, exponent);

        let gramian = |i: usize, j: usize| {
            let arg = z(i).conj() * z(j);
            if arg == one {
                Complex::new(m_real, 0.0)
            } else {
                div(one - pow(arg, m_real), one - arg)
            }
        };

        self.n = n;
        let Self {
            ldlt,
            inverse_diagonal,
            generators: [y1, y2, x1, x2],
            ..
        } = self;
        refill(ldlt, n * n, zero);
        refill(inverse_diagonal, n, one);
        if n == 0 {
            return;
        }
        let at = |i: usize, j: usize| i + j * n;

        // ----- Initialization
        let mut sigma2 = gramian(0, 0);
        ldlt[0] = one;
        for (j, b) in ldlt[..n].iter_mut().enumerate().skip(1) {
            *b = div(gramian(j, 0), sigma2);
        }
        y1.clear();
        y1.extend(ldlt[..n].iter().map(|&b| one - b));
        y2.clear();
        y2.extend((0..n).map(z).map(|x| pow(x.conj(), m_real)));
        x1.clear();
        x1.extend((0..n).map(z).map(|x| div(one, x.conj())));
        x2.clear();
        x2.extend((0..n).map(z).map(|x| -pow(x.conj(), m_real - 1.0)));
        for v in [&mut *y2, &mut *x1, &mut *x2] {
            let head = v[0];
            for (value, &b) in v.iter_mut().zip(&ldlt[..n]) {
                *value -= head * b;
            }
        }
        ldlt[0] = sigma2;

        for k in 1..n {
            let (mu1, mu2) = (x1[k], x2[k]);
            let (nu1, nu2) = (y1[k].conj(), y2[k].conj());
            let zk_inv = div(one, z(k));
            let denom = zk_inv.conj() - z(k);

            if (1.0 - z(k).abs2()).abs() < near_unit_circle {
                sigma2 = gramian(k, k);
                for j in 0..k {
                    sigma2 -= Complex::new(ldlt[at(k, j)].abs2() * ldlt[at(j, j)].real(), 0.0);
                }
            } else {
                sigma2 = div(mu1 * nu1 + mu2 * nu2, denom);
            }
            ldlt[at(k, k)] = sigma2;

            let (c1, c2) = (div(mu1.conj(), sigma2), div(mu2.conj(), sigma2));
            for i in k + 1..n {
                let b = div(c1 * y1[i] + c2 * y2[i], zk_inv - z(i).conj());
                ldlt[at(i, k)] = b;
                x1[i] -= mu1 * b;
                x2[i] -= mu2 * b;
                y1[i] -= nu1.conj() * b;
                y2[i] -= nu2.conj() * b;
            }
        }

        for (i, inverse) in inverse_diagonal.iter_mut().enumerate() {
            let d = ldlt[at(i, i)];
            if d != zero {
                *inverse = div(one, d);
            }
        }
    }

    /// The entry `(i, j)`, `i > j`, of `L`, rounded to `T`.
    fn l<T: Scalar>(&self, i: usize, j: usize) -> T {
        narrow(self.ldlt[i + j * self.n])
    }

    /// `x <- (L D L^H)^{-1} x`.
    ///
    /// Port of `VandermondePreconditioner::_solve_impl`: forward substitution
    /// with `L`, column by column, the scaling with the inverse diagonal, and
    /// back substitution with `L^H`, row by row.
    fn solve_in_place<T: Scalar>(&self, x: &mut [T]) {
        let n = self.n;
        for j in 0..n {
            let xj = x[j];
            for (i, xi) in x.iter_mut().enumerate().skip(j + 1) {
                *xi -= self.l::<T>(i, j) * xj;
            }
        }
        for (value, &inverse) in x.iter_mut().zip(&self.inverse_diagonal) {
            *value *= narrow::<T>(inverse);
        }
        for j in (0..n).rev() {
            let mut s = T::zero_impl();
            for (i, &xi) in x.iter().enumerate().skip(j + 1) {
                s += self.l::<T>(i, j).conj() * xi;
            }
            x[j] -= s;
        }
    }
}

/// The path that produced the weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WeightsPath {
    /// The conjugate gradient iteration converged.
    ConjugateGradient {
        /// The number of completed iterations.
        iterations: usize,
    },
    /// The dense solve was taken: the iteration did not converge, or the root
    /// fit did not ask for one.
    Dense {
        /// The number of singular values retained.
        rank: usize,
    },
}

/// The weights of a solve, with what their residual is computed from.
///
/// It borrows the roots and the right-hand side of the solve, and the
/// workspace, whose next solve overwrites the weights.
#[derive(Debug)]
pub(crate) struct SolvedWeights<'w, 'a, T> {
    path: WeightsPath,
    roots: &'a [T],
    rhs: &'a [T],
    weights: &'w [T],
    /// Storage for the values of the sum.
    fitted: &'w mut Vec<T>,
    scratch: &'w mut Scratch,
}

impl<'w, T: Scalar> SolvedWeights<'w, '_, T> {
    /// The path that produced the weights.
    pub(crate) fn path(&self) -> WeightsPath {
        self.path
    }

    /// The weights, in the order of the roots.
    pub(crate) fn weights(&self) -> &[T] {
        self.weights
    }

    /// The weights alone. They still borrow the workspace, but no longer the
    /// roots, which the caller can then change.
    pub(crate) fn into_weights(self) -> &'w [T] {
        self.weights
    }

    /// The largest modulus of an entry of `rhs - V w`; `None` when an entry is
    /// not finite.
    pub(crate) fn largest_residual(&mut self) -> Option<Real<T>> {
        let vandermonde = Vandermonde::new(self.rhs.len(), self.roots);
        let par = Par::Seq;
        refill(self.fitted, self.rhs.len(), T::zero_impl());
        vandermonde.apply(
            ColMut::from_slice_mut(self.fitted).as_mat_mut(),
            ColRef::from_slice(self.weights).as_mat(),
            par,
            self.scratch.stack(vandermonde.apply_scratch(1, par)),
        );
        let mut largest = <Real<T> as num_traits::Zero>::zero();
        for (&b, &value) in self.rhs.iter().zip(self.fitted.iter()) {
            let residual = (b - value).abs();
            // A maximum would pass over a NaN.
            if !Float::is_finite(residual) {
                return None;
            }
            largest = Float::max(largest, residual);
        }
        Some(largest)
    }
}

/// The storage of a weights solve, kept by a solver between its fits.
///
/// Every buffer grows to the size the largest solve so far needed and is
/// kept, so that a solve of a size seen before allocates nothing. The dense
/// solve has buffers of its own, which stay empty until it is first taken.
#[derive(Debug)]
pub(crate) struct WeightsWorkspace<T: Scalar> {
    /// The weights of the last solve.
    weights: Vec<T>,
    gramian: GramianLdlt,
    iteration: IterationWork<T>,
    dense: DenseWork<T>,
    scratch: Scratch,
}

/// The vectors of the conjugate gradient iteration.
#[derive(Debug)]
struct IterationWork<T> {
    residual: Vec<T>,
    normal_residual: Vec<T>,
    p: Vec<T>,
    z: Vec<T>,
    /// The product of the Vandermonde matrix and `p`; after a solve, that
    /// with the weights, for the largest residual.
    tmp: Vec<T>,
}

/// The matrices and vectors of the dense solve.
#[derive(Debug)]
struct DenseWork<T: Scalar> {
    /// The Vandermonde matrix with its columns scaled, `V C^{-1}`, then its
    /// factorization `V C^{-1} P = Q R`: `R` in the upper triangle, the
    /// Householder vectors of `Q` below it.
    /// `m x n`, column-major, as every matrix here.
    qr: Vec<T>,
    /// The diagonal of `C`: the largest modulus of each column of `V`.
    column_scales: Vec<Real<T>>,
    /// The block reflector coefficients of `Q`.
    q_coeff: Vec<T>,
    /// The column permutation `P`: column `j` of `V C^{-1} P` is column
    /// `perm[j]` of `V C^{-1}`.
    perm: Vec<usize>,
    /// Its inverse.
    perm_inv: Vec<usize>,
    /// `Q^H rhs`, `m` entries: the first `min(m, n)` are the right-hand
    /// side of the triangular system.
    c: Vec<T>,
    /// The triangular factor `R`, `min(m, n) x n`, copied out of `qr`.
    r: Vec<T>,
    /// The singular value decomposition `R = U S W^H`.
    svd: SvdWorkspace<T>,
    /// The solution `W_r S_r^{-1} U_r^H c` in the pivoted order of the
    /// columns, `n` entries.
    y: Vec<T>,
}

impl<T: Scalar> WeightsWorkspace<T> {
    /// The large buffers of a solve for `n_terms` weights from `rows` samples
    /// that ends in the dense solve. Nothing is allocated.
    pub(crate) fn storage(rows: usize, n_terms: usize) -> Storage {
        // Of the dense solve, the singular value decomposition of the
        // triangular factor.
        SvdWorkspace::<T>::storage(n_terms, n_terms, SingularVectors::ThinBoth)
            // The Vandermonde matrix and the triangular factor.
            .matrices::<T>(1, rows, n_terms)
            .matrices::<T>(1, n_terms, n_terms)
            // Its right-hand side, and the two vectors of that length of the
            // conjugate gradient iteration.
            .vectors::<T>(3, rows)
            // The factorization of the Gramian, in double precision.
            .matrices::<Complex<f64>>(1, n_terms, n_terms)
    }

    /// An empty workspace; nothing is allocated.
    pub(crate) fn new() -> Self {
        Self {
            weights: Vec::new(),
            gramian: GramianLdlt::empty(),
            iteration: IterationWork {
                residual: Vec::new(),
                normal_residual: Vec::new(),
                p: Vec::new(),
                z: Vec::new(),
                tmp: Vec::new(),
            },
            dense: DenseWork {
                qr: Vec::new(),
                column_scales: Vec::new(),
                q_coeff: Vec::new(),
                perm: Vec::new(),
                perm_inv: Vec::new(),
                c: Vec::new(),
                r: Vec::new(),
                svd: SvdWorkspace::new(),
                y: Vec::new(),
            },
            scratch: Scratch::new(),
        }
    }

    /// Solves the Vandermonde system in `roots` for the weights in the
    /// least-squares sense: the conjugate gradient iteration with tolerance
    /// `eps` and at most `max_iterations` iterations, and the dense solve
    /// when it does not converge.
    ///
    /// Port of `solve_overdetermined_vandermonde`. Fails with
    /// [`Error::NoConvergence`] at the stage [`Stage::Weights`] when the
    /// singular value decomposition of the dense solve does not converge, and
    /// with [`Error::NumericalBreakdown`] at that stage when its matrix or its
    /// result is not finite.
    pub(crate) fn solve<'a>(
        &mut self,
        roots: &'a [T],
        rhs: &'a [T],
        eps: Real<T>,
        max_iterations: usize,
    ) -> Result<SolvedWeights<'_, 'a, T>, Error> {
        let iteration = self.conjugate_gradient(roots, rhs, eps, max_iterations);
        if iteration.converged {
            let path = WeightsPath::ConjugateGradient {
                iterations: iteration.iterations,
            };
            return Ok(self.solved(path, roots, rhs));
        }
        self.dense_solve(roots, rhs)
    }

    /// The dense solve for the weights. It fails as [`solve`](Self::solve)
    /// does; see [`dense_solve_in`].
    pub(crate) fn dense_solve<'a>(
        &mut self,
        roots: &'a [T],
        rhs: &'a [T],
    ) -> Result<SolvedWeights<'_, 'a, T>, Error> {
        let rank = dense_solve_in(
            roots,
            rhs,
            &mut self.weights,
            &mut self.dense,
            &mut self.scratch,
        )?;
        Ok(self.solved(WeightsPath::Dense { rank }, roots, rhs))
    }

    /// The weights in the workspace, as those of a solve for `roots` and
    /// `rhs` by `path`.
    fn solved<'a>(
        &mut self,
        path: WeightsPath,
        roots: &'a [T],
        rhs: &'a [T],
    ) -> SolvedWeights<'_, 'a, T> {
        SolvedWeights {
            path,
            roots,
            rhs,
            weights: &self.weights,
            fitted: &mut self.iteration.tmp,
            scratch: &mut self.scratch,
        }
    }

    /// The conjugate gradient iteration for the weights, preconditioned with
    /// the factorization of the Gramian. The last iterate is left in
    /// `weights`.
    fn conjugate_gradient(
        &mut self,
        roots: &[T],
        rhs: &[T],
        eps: Real<T>,
        max_iterations: usize,
    ) -> IterationOutcome {
        let vandermonde = Vandermonde::new(rhs.len(), roots);
        self.gramian.factorize(rhs.len(), roots);
        let preconditioner = &self.gramian;
        cgls(
            &vandermonde,
            |x| preconditioner.solve_in_place(x),
            rhs,
            eps,
            max_iterations,
            &mut self.weights,
            &mut self.iteration,
            &mut self.scratch,
        )
    }
}

/// How the conjugate gradient iteration ended.
#[derive(Clone, Copy, Debug)]
struct IterationOutcome {
    /// The number of completed iterations.
    iterations: usize,
    /// Whether the error estimate reached the tolerance.
    converged: bool,
}

/// The sum of the squared moduli of the entries.
fn squared_norm<T: Scalar>(values: &[T]) -> Real<T> {
    let mut s = <Real<T> as num_traits::Zero>::zero();
    for &value in values {
        s += value.abs2();
    }
    s
}

/// The real part of the inner product `a^H b`.
fn real_dot<T: Scalar>(a: &[T], b: &[T]) -> Real<T> {
    let mut s = T::zero_impl();
    for (&x, &y) in a.iter().zip(b) {
        s += x.conj() * y;
    }
    s.real()
}

/// The conjugate gradient iteration on the normal equations
/// `A^H A x = A^H rhs` from a zero initial guess, with the preconditioner
/// `precondition` (`x <- M^{-1} x` for `M` close to `A^H A`). The iterate is
/// `x`.
///
/// Port of Eigen's `least_square_conjugate_gradient` and of the verdict of
/// `LeastSquaresConjugateGradient`: converged when the error estimate is at
/// most `tolerance`, so that an estimate that is NaN counts as a failure. So
/// does a squared norm of `A^H rhs` that overflows, for which Eigen takes the
/// first finite residual for convergence (ADR 0009).
#[allow(clippy::too_many_arguments)]
fn cgls<T: Scalar, A: BiLinOp<T>>(
    a: &A,
    precondition: impl Fn(&mut [T]),
    rhs: &[T],
    tolerance: Real<T>,
    max_iterations: usize,
    x: &mut Vec<T>,
    work: &mut IterationWork<T>,
    scratch: &mut Scratch,
) -> IterationOutcome {
    let (m, n) = (a.nrows(), a.ncols());
    let par = Par::Seq;
    let stack = scratch.stack(
        a.apply_scratch(1, par)
            .or(a.transpose_apply_scratch(1, par)),
    );
    let apply = |x: &[T], out: &mut [T], stack: &mut MemStack| {
        a.apply(
            ColMut::from_slice_mut(out).as_mat_mut(),
            ColRef::from_slice(x).as_mat(),
            par,
            stack,
        );
    };
    let apply_adjoint = |x: &[T], out: &mut [T], stack: &mut MemStack| {
        a.adjoint_apply(
            ColMut::from_slice_mut(out).as_mat_mut(),
            ColRef::from_slice(x).as_mat(),
            par,
            stack,
        );
    };
    let zero = <Real<T> as num_traits::Zero>::zero();
    let IterationWork {
        residual,
        normal_residual,
        p,
        z,
        tmp,
    } = work;

    // With the zero initial guess the residual is the right-hand side.
    refill(x, n, T::zero_impl());
    residual.clear();
    residual.extend_from_slice(rhs);
    refill(normal_residual, n, T::zero_impl());
    apply_adjoint(residual, normal_residual, stack);

    let rhs_norm2 = squared_norm(normal_residual);
    if rhs_norm2 == zero {
        return IterationOutcome {
            iterations: 0,
            converged: true,
        };
    }
    // Overflow, as with a root of a large growth: every finite residual
    // would pass the test against a threshold that is infinite.
    if !Float::is_finite(rhs_norm2) {
        return IterationOutcome {
            iterations: 0,
            converged: false,
        };
    }
    let threshold = tolerance * tolerance * rhs_norm2;
    let mut residual_norm2 = rhs_norm2;
    let mut iterations = 0;
    if residual_norm2 >= threshold {
        p.clear();
        p.extend_from_slice(normal_residual);
        precondition(p);
        refill(z, n, T::zero_impl());
        refill(tmp, m, T::zero_impl());
        let mut abs_new = real_dot(normal_residual, p);
        while iterations < max_iterations {
            apply(p, tmp, stack);
            // A scalar of type `T` in the oracle, so the products below are
            // products of two scalars.
            let alpha = T::from_real(abs_new / squared_norm(tmp));
            for (xj, &pj) in x.iter_mut().zip(p.iter()) {
                *xj += alpha * pj;
            }
            for (rj, &tj) in residual.iter_mut().zip(tmp.iter()) {
                *rj -= alpha * tj;
            }
            apply_adjoint(residual, normal_residual, stack);

            residual_norm2 = squared_norm(normal_residual);
            if residual_norm2 < threshold {
                break;
            }

            z.copy_from_slice(normal_residual);
            precondition(z);
            let abs_old = abs_new;
            abs_new = real_dot(normal_residual, z);
            let beta = abs_new / abs_old;
            for (pj, &zj) in p.iter_mut().zip(z.iter()) {
                *pj = zj + pj.mul_real(beta);
            }
            iterations += 1;
        }
    }
    let error = Float::sqrt(residual_norm2 / rhs_norm2);
    IterationOutcome {
        iterations,
        converged: error <= tolerance,
    }
}

/// The dense solve for the weights in the storage `work`: the
/// column-pivoted QR factorization `V C^{-1} P = Q R` of the Vandermonde
/// matrix with its columns scaled, then the singular value decomposition of
/// the triangular factor `R`, of which the singular values below
/// `max(n eps s_max, min)` are dropped (the rule of Eigen's
/// `SVDBase::rank()`; `min` is the smallest positive normal number). The
/// solution is written to `weights` and the number of singular values
/// retained is returned.
///
/// The diagonal matrix `C` holds the largest modulus of each column of `V`,
/// `max(1, |z|^(m-1))`, and the weights are divided by it at the end. The
/// column of a root outside the unit circle would otherwise hide the others
/// from the truncation of the singular values, or its square would overflow
/// (ADR 0009). The columns that do not grow are those of `V`.
/// The caller has dropped the roots whose column overflows itself.
///
/// The pivoted QR factorization in front is what gives the small singular
/// values to high relative accuracy; see ADR 0004. Fails with
/// [`Error::NoConvergence`] at the stage [`Stage::Weights`] when the singular
/// value decomposition does not converge, and with
/// [`Error::NumericalBreakdown`] at that stage when `R` or the decomposition
/// is not finite.
fn dense_solve_in<T: Scalar>(
    roots: &[T],
    rhs: &[T],
    weights: &mut Vec<T>,
    work: &mut DenseWork<T>,
    scratch: &mut Scratch,
) -> Result<usize, Error> {
    let (m, n) = (rhs.len(), roots.len());
    let size = m.min(n);
    let par = Par::Seq;
    let zero = T::zero_impl();
    refill(weights, n, zero);
    if size == 0 {
        return Ok(0);
    }
    let DenseWork {
        qr,
        column_scales,
        q_coeff,
        perm,
        perm_inv,
        c,
        r,
        svd,
        y,
    } = work;

    // The matrix, by running powers as `VandermondeMatrix::toDenseMatrix`.
    // The moduli of a column are monotonic: the largest is the first, which
    // is one, or the last.
    refill(qr, m * n, zero);
    column_scales.clear();
    for (column, &z) in qr.chunks_exact_mut(m).zip(roots) {
        let mut power = T::one_impl();
        column[0] = power;
        for entry in &mut column[1..] {
            power *= z;
            *entry = power;
        }
        let one = <Real<T> as num_traits::One>::one();
        let largest = Float::max(one, power.abs());
        if largest > one {
            for entry in column.iter_mut() {
                *entry = entry.div_real(largest);
            }
        }
        column_scales.push(largest);
    }

    // V C^-1 P = Q R
    let block_size = householder::recommended_block_size::<T>(m, n);
    refill(q_coeff, block_size * size, zero);
    refill(perm, n, 0);
    refill(perm_inv, n, 0);
    let stack = scratch.stack(StackReq::any_of(&[
        col_piv_qr::qr_in_place_scratch::<usize, T>(m, n, block_size, par, Default::default()),
        apply_block_householder_sequence_transpose_on_the_left_in_place_scratch::<T>(
            m, block_size, 1,
        ),
    ]));
    col_piv_qr::qr_in_place(
        MatMut::from_column_major_slice_mut(qr, m, n),
        MatMut::from_column_major_slice_mut(q_coeff, block_size, size),
        perm,
        perm_inv,
        par,
        stack,
        Default::default(),
    );
    zero_upper();

    // c <- Q^H rhs; its first `size` entries are the right-hand side of the
    // triangular system.
    c.clear();
    c.extend_from_slice(rhs);
    apply_block_householder_sequence_transpose_on_the_left_in_place_with_conj(
        MatRef::from_column_major_slice(&qr[..m * size], m, size),
        MatRef::from_column_major_slice(q_coeff, block_size, size),
        Conj::Yes,
        ColMut::from_slice_mut(c).as_mat_mut(),
        par,
        stack,
    );
    zero_upper();

    // R = U S W^H
    refill(r, size * n, zero);
    for j in 0..n {
        for i in 0..size.min(j + 1) {
            r[i + j * size] = qr[i + j * m];
        }
    }
    let svd = svd.compute(
        MatRef::from_column_major_slice(r, size, n),
        SingularVectors::ThinBoth,
        Stage::Weights,
    )?;

    // The rank by the rule of Eigen's `SVDBase::rank()`.
    let singular_value = |k: usize| svd.values[k];
    let threshold = real_of::<T>(size) * <Real<T> as Float>::epsilon();
    let cut = Float::max(
        singular_value(0) * threshold,
        <Real<T> as Float>::min_positive_value(),
    );
    let mut rank = size;
    while rank > 0 && singular_value(rank - 1) < cut {
        rank -= 1;
    }

    // y = W_r S_r^{-1} U_r^H c, then the columns back in their order,
    // column j of `V C^-1 P` being column `perm[j]` of `V C^-1`, and the
    // weights of the columns of `V`.
    refill(y, n, zero);
    for k in 0..rank {
        let mut t = zero;
        for i in 0..size {
            t += svd.u[(i, k)].conj() * c[i];
        }
        let t = t.mul_real(<Real<T> as num_traits::One>::one() / singular_value(k));
        for (j, yj) in y.iter_mut().enumerate() {
            *yj += svd.v[(j, k)] * t;
        }
    }
    for (j, &yj) in y.iter().enumerate() {
        weights[perm[j]] = yj.div_real(column_scales[perm[j]]);
    }
    Ok(rank)
}

#[cfg(test)]
mod tests {
    use faer::dyn_stack::MemBuffer;

    use super::*;
    use crate::allocations;
    use crate::fixtures;
    use crate::test_support::{C64, Random, TestScalar, in_all_scalars, noise};

    impl GramianLdlt {
        /// Factorizes the Gramian of the matrix with `rows` rows in `roots`.
        fn new<T: Scalar>(rows: usize, roots: &[T]) -> Self {
            let mut factorization = Self::empty();
            factorization.factorize(rows, roots);
            factorization
        }

        /// The entry `j` of `D`.
        fn d<T: Scalar>(&self, j: usize) -> T {
            narrow(self.ldlt[j + j * self.n])
        }
    }

    /// The outcome of the conjugate gradient iteration.
    #[derive(Debug)]
    struct Iteration<T: Scalar> {
        /// The last iterate.
        weights: Vec<T>,
        /// Whether the error estimate reached the tolerance.
        converged: bool,
    }

    /// The outcome of the dense solve.
    #[derive(Debug)]
    struct DenseSolution<T> {
        /// The minimum-norm least-squares solution in the retained singular
        /// subspace.
        weights: Vec<T>,
        /// The number of singular values retained.
        rank: usize,
    }

    /// The weights of a fit and the path that produced them.
    #[derive(Debug)]
    struct WeightsSolution<T> {
        /// The weights, in the order of the roots.
        weights: Vec<T>,
        /// The path that produced them.
        path: WeightsPath,
    }

    /// [`WeightsWorkspace::solve`] in a workspace of its own.
    fn solve_weights<T: Scalar>(
        roots: &[T],
        rhs: &[T],
        eps: Real<T>,
        max_iterations: usize,
    ) -> Result<WeightsSolution<T>, Error> {
        let mut workspace = WeightsWorkspace::new();
        let solved = workspace.solve(roots, rhs, eps, max_iterations)?;
        Ok(WeightsSolution {
            path: solved.path(),
            weights: solved.weights().to_vec(),
        })
    }

    /// [`WeightsWorkspace::conjugate_gradient`] in a workspace of its own.
    fn conjugate_gradient<T: Scalar>(
        roots: &[T],
        rhs: &[T],
        eps: Real<T>,
        max_iterations: usize,
    ) -> Iteration<T> {
        let mut workspace = WeightsWorkspace::new();
        let outcome = workspace.conjugate_gradient(roots, rhs, eps, max_iterations);
        Iteration {
            weights: workspace.weights,
            converged: outcome.converged,
        }
    }

    /// [`WeightsWorkspace::dense_solve`] in a workspace of its own.
    fn dense_solve<T: Scalar>(roots: &[T], rhs: &[T]) -> Result<DenseSolution<T>, Error> {
        let mut workspace = WeightsWorkspace::new();
        let solved = workspace.dense_solve(roots, rhs)?;
        let WeightsPath::Dense { rank } = solved.path() else {
            panic!("the dense solve reports {:?}", solved.path());
        };
        Ok(DenseSolution {
            weights: solved.weights().to_vec(),
            rank,
        })
    }

    /// Roots of modulus `radius`: eight on a circle for a complex scalar,
    /// two for a real one, filled up with roots well inside the unit disk.
    fn roots_of_modulus<T: TestScalar>(radius: f64) -> Vec<T> {
        if T::IS_REAL {
            [radius, -radius, 0.6, -0.35]
                .iter()
                .map(|&root| T::from_parts(root, 0.0))
                .collect()
        } else {
            [0.0, 0.7, 1.9, 2.6, 3.3, 4.1, 4.9, 5.8]
                .iter()
                .map(|&angle: &f64| T::from_parts(radius * angle.cos(), radius * angle.sin()))
                .collect()
        }
    }

    /// Runs a test in the four scalar types.
    /// The moduli the tests of the corrected diagonal run at: on the unit
    /// circle, on both sides of the threshold `cbrt(eps)`, outside the unit
    /// circle, and well inside the unit disk.
    const MODULI: [f64; 9] = [
        1.0,
        1.0 - 1e-9,
        1.0 - 1e-7,
        1.0 - 1e-5,
        1.0 - 1e-3,
        1.0 - 1e-2,
        1.0 + 1e-7,
        1.0 + 1e-2,
        0.5,
    ];

    const ROWS: usize = 200;

    /// `2-norm of (a - b)` relative to the 2-norm of `b`.
    fn relative_deviation(a: &[C64], b: &[C64]) -> f64 {
        let deviation: f64 = a.iter().zip(b).map(|(x, y)| (x - y).norm_sqr()).sum();
        let norm: f64 = b.iter().map(|y| y.norm_sqr()).sum();
        (deviation / norm).sqrt()
    }

    /// `V w` from the definition of the Vandermonde matrix, in double
    /// precision.
    fn fitted_values(rows: usize, roots: &[C64], weights: &[C64]) -> Vec<C64> {
        (0..rows)
            .map(|i| {
                roots
                    .iter()
                    .zip(weights)
                    .map(|(z, w)| z.powu(i as u32) * w)
                    .sum()
            })
            .collect()
    }

    fn to_c64<T: TestScalar>(values: &[T]) -> Vec<C64> {
        values.iter().map(|value| value.to_c64()).collect()
    }

    /// Weights of order one without a pattern.
    fn known_weights<T: TestScalar>(n: usize) -> Vec<T> {
        (0..n)
            .map(|j| {
                let t = j as f64;
                T::from_parts(1.0 + 0.5 * (1.7 * t).sin(), 0.8 * (2.3 * t + 0.4).cos())
            })
            .collect()
    }

    fn the_operator_applies_the_vandermonde_matrix_and_its_adjoint<T: TestScalar>() {
        let roots = roots_of_modulus::<T>(0.9);
        let n = roots.len();
        let rows = 40;
        let x = known_weights::<T>(n);
        let y = known_weights::<T>(rows);
        let v = Vandermonde::new(rows, &roots);
        let mut buffer = MemBuffer::new(v.apply_scratch(1, Par::Seq));
        let mut vx = vec![T::from_parts(0.0, 0.0); rows];
        let mut vhy = vec![T::from_parts(0.0, 0.0); n];

        v.apply(
            ColMut::from_slice_mut(&mut vx).as_mat_mut(),
            ColRef::from_slice(&x).as_mat(),
            Par::Seq,
            MemStack::new(&mut buffer),
        );
        v.adjoint_apply(
            ColMut::from_slice_mut(&mut vhy).as_mat_mut(),
            ColRef::from_slice(&y).as_mat(),
            Par::Seq,
            MemStack::new(&mut buffer),
        );

        let roots = to_c64(&roots);
        let expected_vx = fitted_values(rows, &roots, &to_c64(&x));
        let y = to_c64(&y);
        let expected_vhy: Vec<C64> = roots
            .iter()
            .map(|z| (0..rows).map(|i| z.powu(i as u32).conj() * y[i]).sum())
            .collect();
        let bound = 50.0 * T::EPSILON;
        let deviation = relative_deviation(&to_c64(&vx), &expected_vx);
        assert!(
            deviation < bound,
            "{}: V x deviates by {deviation:e}",
            T::TAG
        );
        let deviation = relative_deviation(&to_c64(&vhy), &expected_vhy);
        assert!(
            deviation < bound,
            "{}: V^H y deviates by {deviation:e}",
            T::TAG
        );
    }

    #[test]
    fn the_operator_applies_the_vandermonde_matrix_and_its_adjoint_in_all_scalars() {
        in_all_scalars!(the_operator_applies_the_vandermonde_matrix_and_its_adjoint);
    }

    /// The products with the transpose and with the adjoint advance several
    /// polynomials together. Each must still be Horner's rule of the oracle,
    /// one root after the other, to the last bit: for a number of roots that
    /// is not a multiple of the block, and for a right-hand side that is a
    /// row of a matrix and hence not contiguous.
    fn the_transposed_products_are_horner_s_rule_root_by_root<T: TestScalar>() {
        let rows = 37;
        let roots: Vec<T> = (0..2 * HORNER_BLOCK + 3)
            .map(|j| {
                let t = j as f64;
                T::from_parts(0.9 * (0.7 * t).cos(), 0.9 * (0.7 * t).sin())
            })
            .collect();
        let y = known_weights::<T>(rows);
        let v = Vandermonde::new(rows, &roots);
        let mut buffer = MemBuffer::new(v.transpose_apply_scratch(1, Par::Seq));
        let zero = T::from_parts(0.0, 0.0);
        let horner = |conjugate: bool| -> Vec<T> {
            roots
                .iter()
                .map(|&z| {
                    let z = if conjugate { z.conj() } else { z };
                    y.iter().rev().fold(zero, |s, &yi| s * z + yi)
                })
                .collect()
        };
        // The same right-hand side as a row of a matrix.
        let scattered = faer::Mat::from_fn(1, rows, |_, i| y[i]);

        for conjugate in [false, true] {
            let expected = horner(conjugate);
            for rhs in [ColRef::from_slice(&y).as_mat(), scattered.transpose()] {
                let mut out = vec![zero; roots.len()];
                let out_mat = ColMut::from_slice_mut(&mut out).as_mat_mut();
                let stack = MemStack::new(&mut buffer);
                if conjugate {
                    v.adjoint_apply(out_mat, rhs, Par::Seq, stack);
                } else {
                    v.transpose_apply(out_mat, rhs, Par::Seq, stack);
                }
                assert_eq!(out, expected, "{}: conjugate = {conjugate}", T::TAG);
            }
        }
    }

    #[test]
    fn the_transposed_products_are_horner_s_rule_root_by_root_in_all_scalars() {
        in_all_scalars!(the_transposed_products_are_horner_s_rule_root_by_root);
    }

    /// The Gramian `G(i, j) = sum_k conj(z_i)^k z_j^k`, `k = 0, ..., rows - 1`,
    /// summed term by term in double precision, column-major.
    fn gramian(rows: usize, roots: &[C64]) -> Vec<C64> {
        let mut g = Vec::new();
        for zj in roots {
            for zi in roots {
                let q = zi.conj() * zj;
                // Horner's rule for the geometric sum.
                let mut s = C64::new(0.0, 0.0);
                for _ in 0..rows {
                    s = s * q + 1.0;
                }
                g.push(s);
            }
        }
        g
    }

    /// `L D L^H` of a factorization, in double precision, column-major.
    fn reconstruct<T: TestScalar>(f: &GramianLdlt) -> Vec<C64> {
        let n = f.n;
        let l = |i: usize, j: usize| match i.cmp(&j) {
            std::cmp::Ordering::Greater => f.l::<T>(i, j).to_c64(),
            std::cmp::Ordering::Equal => C64::new(1.0, 0.0),
            std::cmp::Ordering::Less => C64::new(0.0, 0.0),
        };
        let mut g = Vec::new();
        for j in 0..n {
            for i in 0..n {
                g.push(
                    (0..n)
                        .map(|k| l(i, k) * f.d::<T>(k).to_c64() * l(j, k).conj())
                        .sum(),
                );
            }
        }
        g
    }

    fn the_factorization_reproduces_the_gramian_on_and_next_to_the_unit_circle<T: TestScalar>() {
        for modulus in MODULI {
            let roots = roots_of_modulus::<T>(modulus);

            let factorization = GramianLdlt::new(ROWS, &roots);

            let expected = gramian(ROWS, &to_c64(&roots));
            let deviation = relative_deviation(&reconstruct::<T>(&factorization), &expected);
            // The closed form of the Gramian and, outside the threshold, the
            // quotient cancel next to the unit circle. Largest deviations
            // measured: 0.3 eps in single precision, whose factorization
            // runs in double precision, and 3.2e6 eps in double precision
            // (modulus `1 - 1e-5`, just outside the threshold). Without the
            // correction the factorization is NaN on the unit circle and off
            // by up to 1e18 eps next to it in double precision, for complex
            // roots.
            let bound = if T::EPSILON > 1e-10 { 1e3 } else { 2e7 };
            assert!(
                deviation < bound * T::EPSILON,
                "{}, roots of modulus {modulus}: L D L^H deviates from the Gramian by {deviation:e}",
                T::TAG
            );
        }
    }

    #[test]
    fn the_factorization_reproduces_the_gramian_on_and_next_to_the_unit_circle_in_all_scalars() {
        in_all_scalars!(the_factorization_reproduces_the_gramian_on_and_next_to_the_unit_circle);
    }

    fn on_the_unit_circle_the_first_diagonal_entry_is_the_number_of_rows<T: TestScalar>() {
        // The closed form of the diagonal of the Gramian for a root of
        // modulus one.
        let roots = roots_of_modulus::<T>(1.0);

        let factorization = GramianLdlt::new(ROWS, &roots);

        assert_eq!(
            factorization.d::<T>(0).to_c64(),
            C64::new(ROWS as f64, 0.0),
            "{}",
            T::TAG
        );
    }

    #[test]
    fn on_the_unit_circle_the_first_diagonal_entry_is_the_number_of_rows_in_all_scalars() {
        in_all_scalars!(on_the_unit_circle_the_first_diagonal_entry_is_the_number_of_rows);
    }

    /// The tolerance of the iteration in the fixtures of either precision.
    fn tolerance<T: TestScalar>() -> Real<T> {
        let eps = if T::EPSILON > 1e-10 { 1e-4 } else { 1e-12 };
        <Real<T> as NumCast>::from(eps).unwrap()
    }

    /// The samples `V w` of the sum with the given roots and weights,
    /// evaluated in double precision and rounded to `T`.
    fn samples<T: TestScalar>(rows: usize, roots: &[T], weights: &[T]) -> Vec<T> {
        fitted_values(rows, &to_c64(roots), &to_c64(weights))
            .iter()
            .map(|value| T::from_parts(value.re, value.im))
            .collect()
    }

    fn the_iteration_recovers_known_weights_on_and_next_to_the_unit_circle<T: TestScalar>() {
        for modulus in MODULI {
            let roots = roots_of_modulus::<T>(modulus);
            let expected = known_weights::<T>(roots.len());
            let rhs = samples(ROWS, &roots, &expected);

            let solution = solve_weights(&roots, &rhs, tolerance::<T>(), 100).unwrap();

            assert!(
                matches!(solution.path, WeightsPath::ConjugateGradient { .. }),
                "{}, roots of modulus {modulus}: the path is {:?}",
                T::TAG,
                solution.path
            );
            let deviation = relative_deviation(&to_c64(&solution.weights), &to_c64(&expected));
            // Largest deviations measured: 2.1e3 eps in single precision,
            // 5.2e4 eps in double precision.
            let bound = if T::EPSILON > 1e-10 { 1e4 } else { 2e5 };
            assert!(
                deviation < bound * T::EPSILON,
                "{}, roots of modulus {modulus}: the weights deviate by {deviation:e}",
                T::TAG
            );
        }
    }

    #[test]
    fn the_iteration_recovers_known_weights_on_and_next_to_the_unit_circle_in_all_scalars() {
        in_all_scalars!(the_iteration_recovers_known_weights_on_and_next_to_the_unit_circle);
    }

    /// Roots within `1 / N` of the unit circle, a few times `1 / N` apart: the
    /// system is well enough conditioned for single precision, and the
    /// factorization of its Gramian is not. With the factorization in single
    /// precision the iteration takes 26 iterations here, in double precision
    /// 2 (ADR 0008).
    #[test]
    fn single_precision_weights_next_to_the_unit_circle_are_recovered_within_5_iterations() {
        let rows = 1 << 16;
        let n = 10;
        let roots: Vec<Complex<f32>> = (0..n)
            .map(|j| {
                let radius = 1.0 - (j + 1) as f64 / (n * rows) as f64;
                let angle = 3.5 * (j as f64 - 4.5) / rows as f64;
                Complex::from_parts(radius * angle.cos(), radius * angle.sin())
            })
            .collect();
        let expected = known_weights::<Complex<f32>>(n);
        let rhs = samples(rows, &roots, &expected);

        let solution = solve_weights(&roots, &rhs, 1e-6, 5).unwrap();

        assert!(
            matches!(solution.path, WeightsPath::ConjugateGradient { .. }),
            "the path is {:?}",
            solution.path
        );
        // Measured: 9.5e-4.
        let deviation = relative_deviation(&to_c64(&solution.weights), &to_c64(&expected));
        assert!(deviation < 1e-2, "the weights deviate by {deviation:e}");
    }

    fn the_dense_solve_recovers_known_weights<T: TestScalar>() {
        let roots = roots_of_modulus::<T>(0.9);
        let expected = known_weights::<T>(roots.len());
        let rhs = samples(ROWS, &roots, &expected);

        // Without a single iteration the conjugate gradient solve cannot
        // converge, so the dense solve is taken.
        let solution = solve_weights(&roots, &rhs, tolerance::<T>(), 0).unwrap();

        assert_eq!(
            solution.path,
            WeightsPath::Dense { rank: roots.len() },
            "{}",
            T::TAG
        );
        let deviation = relative_deviation(&to_c64(&solution.weights), &to_c64(&expected));
        assert!(
            deviation < 50.0 * T::EPSILON,
            "{}: the weights deviate by {deviation:e}",
            T::TAG
        );
    }

    #[test]
    fn the_dense_solve_recovers_known_weights_in_all_scalars() {
        in_all_scalars!(the_dense_solve_recovers_known_weights);
    }

    /// The samples of the sum with [`known_weights`], the first of which is
    /// divided by `growth`, the growth of the first root over the samples.
    fn samples_of_a_growing_term<T: TestScalar>(rows: usize, roots: &[T], growth: f64) -> Vec<T> {
        let mut weights = to_c64(&known_weights::<T>(roots.len()));
        weights[0] /= growth;
        let values = fitted_values(rows, &to_c64(roots), &weights);
        values.iter().map(|&z| T::from_c64(z)).collect()
    }

    /// A growing term does not hide the others from the dense solve, up to
    /// the bound on the growth of a Prony root (ADR 0009). With the columns
    /// of the Vandermonde matrix as they are, the truncation of the singular
    /// values drops the terms that do not grow, or the squares of the column
    /// overflow.
    fn the_dense_solve_fits_samples_with_a_growing_term<T: TestScalar>() {
        let rows = 4096;
        for growth in [1e8, 1e16, 1e25, 1e35] {
            let radius = f64::powf(growth, 1.0 / (rows - 1) as f64);
            let polar = |r: f64, phi: f64| T::from_parts(r * phi.cos(), r * phi.sin());
            // Real roots for a real scalar.
            let roots: Vec<T> = if T::IS_REAL {
                [radius, 0.9999, -0.9995, 0.99, -0.9]
                    .iter()
                    .map(|&z| T::from_parts(z, 0.0))
                    .collect()
            } else {
                vec![
                    polar(radius, 0.3),
                    polar(1.0, 0.7),
                    polar(1.0, -0.7),
                    polar(0.9995, 1.9),
                    polar(0.99, 0.0),
                ]
            };
            let rhs = samples_of_a_growing_term(rows, &roots, growth);

            let solution = dense_solve(&roots, &rhs).unwrap();

            let what = format!("{}, growth {growth:e}", T::TAG);
            assert_eq!(solution.rank, roots.len(), "{what}");
            let fitted = fitted_values(rows, &to_c64(&roots), &to_c64(&solution.weights));
            let largest = rhs.iter().map(|b| b.to_c64().norm()).fold(0.0, f64::max);
            let error = fitted
                .iter()
                .zip(&rhs)
                .map(|(a, b)| (a - b.to_c64()).norm())
                .fold(0.0, f64::max)
                / largest;
            // Largest errors measured: 3.3e-6 and 6.9e-14.
            let bound = if T::EPSILON > 1e-10 { 1.3e-5 } else { 2.8e-13 };
            assert!(error < bound, "{what}: error {error:e}");
        }
    }

    #[test]
    fn the_dense_solve_fits_samples_with_a_growing_term_in_all_scalars() {
        in_all_scalars!(the_dense_solve_fits_samples_with_a_growing_term);
    }

    /// Where the squared norm of `V^H b` overflows, but not that of the
    /// residual after the first step, the error estimate is zero whatever the
    /// step did. That is no convergence (ADR 0009): the dense solve follows.
    fn an_iteration_whose_norms_overflow_has_not_converged<T: TestScalar>() {
        let rows = 64;
        // Above the square root of the largest number, by a little.
        let growth = if T::EPSILON > 1e-10 { 1e20 } else { 1e155 };
        let radius = f64::powf(growth, 1.0 / (rows - 1) as f64);
        let roots: Vec<T> = [radius, 0.9, -0.5]
            .iter()
            .map(|&z| T::from_parts(z, 0.0))
            .collect();
        let rhs = samples_of_a_growing_term(rows, &roots, growth);

        let solution = solve_weights(&roots, &rhs, tolerance::<T>(), 5).unwrap();

        assert_eq!(solution.path, WeightsPath::Dense { rank: 3 }, "{}", T::TAG);
    }

    #[test]
    fn an_iteration_whose_norms_overflow_has_not_converged_in_all_scalars() {
        in_all_scalars!(an_iteration_whose_norms_overflow_has_not_converged);
    }

    /// Finite weights whose sum leaves the finite numbers on the grid: a value
    /// is infinite for one term that grows, and NaN for two that cancel.
    fn values_that_are_not_finite_have_no_largest_residual<T: TestScalar>() {
        let half = T::real_to_f64(Real::<T>::max_value()) / 2.0;
        let rhs = vec![T::from_parts(1.0, 0.0); 4];
        let mut workspace = WeightsWorkspace::<T>::new();
        for (weights, finite) in [
            (vec![1.0, -1.0], true),
            (vec![half, 1.0], false),
            (vec![half, -half], false),
        ] {
            let roots = [T::from_parts(8.0, 0.0), T::from_parts(9.0, 0.0)];
            workspace.weights = weights.iter().map(|&w| T::from_parts(w, 0.0)).collect();

            let path = WeightsPath::Dense { rank: 2 };
            let residual = workspace.solved(path, &roots, &rhs).largest_residual();

            assert_eq!(residual.is_some(), finite, "{}: {weights:?}", T::TAG);
        }
    }

    #[test]
    fn values_that_are_not_finite_have_no_largest_residual_in_all_scalars() {
        in_all_scalars!(values_that_are_not_finite_have_no_largest_residual);
    }

    fn a_repeated_solve_in_one_workspace_allocates_nothing<T: TestScalar>() {
        let roots = roots_of_modulus::<T>(0.9);
        let expected = known_weights::<T>(roots.len());
        let rhs = samples(ROWS, &roots, &expected);
        let mut workspace = WeightsWorkspace::<T>::new();
        let solved = workspace
            .solve(&roots, &rhs, tolerance::<T>(), 100)
            .unwrap();
        let (first, weights) = (solved.path(), solved.weights().to_vec());
        assert!(matches!(first, WeightsPath::ConjugateGradient { .. }));

        let mut again = None;
        let allocations = crate::allocations::count(|| {
            again = Some(workspace.solve(&roots, &rhs, tolerance::<T>(), 100));
        });

        assert_eq!(allocations, 0, "{}", T::TAG);
        let mut again = again.unwrap().unwrap();
        assert_eq!(again.path(), first);
        assert_eq!(again.weights(), &weights[..]);
        // Neither does the residual, in the storage of the iteration.
        let allocations = crate::allocations::count(|| {
            again.largest_residual();
        });
        assert_eq!(allocations, 0, "{}", T::TAG);
        // A smaller system fits in the storage of the larger one.
        let allocations = crate::allocations::count(|| {
            let _ = workspace.solve(&roots[..2], &rhs[..50], tolerance::<T>(), 100);
        });
        assert_eq!(allocations, 0, "{}", T::TAG);

        // The dense solve reuses the storage of the workspace as well, and
        // gives the same weights again. It is not free of allocations: the
        // matrix products inside the QR factorization and the singular value
        // decomposition of faer allocate packing buffers of their own.
        let solved = workspace.solve(&roots, &rhs, tolerance::<T>(), 0).unwrap();
        let (dense, weights) = (solved.path(), solved.weights().to_vec());
        assert_eq!(dense, WeightsPath::Dense { rank: roots.len() });
        let again = workspace.solve(&roots, &rhs, tolerance::<T>(), 0).unwrap();
        assert_eq!(again.path(), dense);
        assert_eq!(again.weights(), &weights[..]);
    }

    #[test]
    fn a_repeated_solve_in_one_workspace_allocates_nothing_in_all_scalars() {
        in_all_scalars!(a_repeated_solve_in_one_workspace_allocates_nothing);
    }

    fn duplicate_roots_are_solved_densely_at_reduced_rank<T: TestScalar>() {
        let mut roots = roots_of_modulus::<T>(0.9);
        roots[1] = roots[0];
        let n = roots.len();
        let rhs = samples(ROWS, &roots, &known_weights::<T>(n));

        let solution = solve_weights(&roots, &rhs, tolerance::<T>(), 100).unwrap();

        // The factorization of the singular Gramian breaks down.
        assert_eq!(
            solution.path,
            WeightsPath::Dense { rank: n - 1 },
            "{}",
            T::TAG
        );
        // The weights of the two equal roots are not unique; the sum is.
        let fitted = fitted_values(ROWS, &to_c64(&roots), &to_c64(&solution.weights));
        let deviation = relative_deviation(&fitted, &to_c64(&rhs));
        assert!(
            deviation < 20.0 * T::EPSILON,
            "{}: the fitted values deviate by {deviation:e}",
            T::TAG
        );
        // The minimum-norm solution shares the weight between the two.
        let shared = (solution.weights[0].to_c64() - solution.weights[1].to_c64()).norm();
        assert!(shared < 50.0 * T::EPSILON, "{}: {shared:e}", T::TAG);
    }

    #[test]
    fn duplicate_roots_are_solved_densely_at_reduced_rank_in_all_scalars() {
        in_all_scalars!(duplicate_roots_are_solved_densely_at_reduced_rank);
    }

    fn zero_samples_give_zero_weights_without_an_iteration<T: TestScalar>() {
        let roots = roots_of_modulus::<T>(0.9);
        let rhs = vec![T::from_parts(0.0, 0.0); ROWS];

        let solution = solve_weights(&roots, &rhs, tolerance::<T>(), 100).unwrap();

        assert_eq!(
            solution.path,
            WeightsPath::ConjugateGradient { iterations: 0 }
        );
        assert_eq!(solution.weights, vec![T::from_parts(0.0, 0.0); roots.len()]);
    }

    #[test]
    fn zero_samples_give_zero_weights_without_an_iteration_in_all_scalars() {
        in_all_scalars!(zero_samples_give_zero_weights_without_an_iteration);
    }

    fn roots_that_are_not_finite_are_an_error_of_the_dense_solve<T: TestScalar>() {
        // A root that is NaN: the iteration does not converge, and the
        // triangular factor of the dense solve is not finite.
        let mut roots = roots_of_modulus::<T>(0.9);
        roots[1] = T::from_parts(f64::NAN, 0.0);
        let rhs = vec![T::from_parts(1.0, 0.0); ROWS];

        let error = solve_weights(&roots, &rhs, tolerance::<T>(), 100).unwrap_err();

        assert_eq!(
            error,
            Error::NumericalBreakdown {
                stage: Stage::Weights
            },
            "{}",
            T::TAG
        );
    }

    #[test]
    fn roots_that_are_not_finite_are_an_error_of_the_dense_solve_in_all_scalars() {
        in_all_scalars!(roots_that_are_not_finite_are_an_error_of_the_dense_solve);
    }

    // ----- Comparison with the oracle

    /// A vector of a fixture in double precision: its entries are real
    /// numbers or pairs `[re, im]`. `None` for `null`.
    fn fixture_vector(value: &serde_json::Value) -> Option<Vec<C64>> {
        let entries = value.as_array()?;
        Some(
            entries
                .iter()
                .map(|entry| {
                    if entry.is_array() {
                        fixtures::complex(entry).unwrap()
                    } else {
                        C64::new(fixtures::real(entry).unwrap(), 0.0)
                    }
                })
                .collect(),
        )
    }

    /// `|V w - rhs| / |rhs|` in double precision.
    fn relative_residual(roots: &[C64], weights: &[C64], rhs: &[C64]) -> f64 {
        relative_deviation(
            &fitted_values_by_running_powers(roots, weights, rhs.len()),
            rhs,
        )
    }

    /// `V w` by the running powers of the roots, in double precision.
    fn fitted_values_by_running_powers(roots: &[C64], weights: &[C64], rows: usize) -> Vec<C64> {
        let mut terms = weights.to_vec();
        (0..rows)
            .map(|_| {
                let value = terms.iter().sum();
                for (term, z) in terms.iter_mut().zip(roots) {
                    *term *= z;
                }
                value
            })
            .collect()
    }

    /// `|V (w - w_oracle)| / |rhs|` in double precision: the deviation of
    /// the fitted values.
    fn fit_deviation(roots: &[C64], weights: &[C64], oracle: &[C64], rhs: &[C64]) -> f64 {
        let difference: Vec<C64> = weights.iter().zip(oracle).map(|(w, o)| w - o).collect();
        let fitted = fitted_values_by_running_powers(roots, &difference, rhs.len());
        let norm: f64 = rhs.iter().map(|b| b.norm_sqr()).sum();
        (fitted.iter().map(|v| v.norm_sqr()).sum::<f64>() / norm).sqrt()
    }

    /// Fixtures whose verdict of the iteration (converged or not) is not
    /// determined to rounding level: it changes when entries of the
    /// right-hand side or the roots are moved by one unit in the last place.
    /// In the first three the Gramian is singular to working precision; in the
    /// last the first step
    /// meets a tolerance of four units in the last place or misses it, and
    /// there is no second step. The path is not compared on them (ADR 0001).
    const UNSTABLE_VERDICT: [&str; 4] = [
        "vandermonde_least_squares_disk_c32",
        "vandermonde_least_squares_disk_tight_c32",
        "vandermonde_least_squares_clustered_noisy_c64",
        "vandermonde_least_squares_disk_tight_maxit1_c64",
    ];

    /// The fixture whose path is not that of the oracle by a departure, and not
    /// by rounding: the oracle factorizes the Gramian of single precision
    /// fits in single precision, and its iteration does not converge; with
    /// the factorization in double precision that of the port does, far past
    /// the 5 iterations a fit allows (ADR 0008). The path is not compared on
    /// it, the dense solve is (ADR 0001).
    const DEPARTED_VERDICT: &str = "vandermonde_least_squares_close_pair_c32";

    /// The number of iterations of the oracle from which the course of the
    /// iteration is not determined to rounding level.
    ///
    /// Which bound applies to the fitted values is decided by this number,
    /// which is stored in the fixture, and not by the number of iterations
    /// of the port, which rounding changes. The oracle accepts the first
    /// step, or the one after it, wherever the preconditioner is accurate:
    /// the port then stops after no iteration or after one, whatever the
    /// last bits of its input (ADR 0001). Where the oracle needs more
    /// (`close_pair_c64`: 4, `clustered_c64`: 16, `disk_c32`: 51), the port
    /// stops after anything from 2 iterations to the limit, and it meets the
    /// count of the oracle by accident, with fitted values as far off as when it
    /// misses it.
    const UNSETTLED_COURSE: usize = 2;

    /// The condition number from which the dense solve is compared by its
    /// residual instead of the fitted values.
    const ILL_CONDITIONED: f64 = 1e13;

    /// The bounds of the comparison with the oracle, in units of the machine
    /// epsilon; about four times the largest deviation measured over all
    /// fixtures, with their roots and right-hand sides as stored and moved
    /// by one unit in the last place (ADR 0001).
    struct Bounds {
        /// Fitted values of the iteration where the oracle takes fewer than
        /// [`UNSETTLED_COURSE`] iterations.
        iteration_settled_course: f64,
        /// The same where the oracle takes that many or more.
        iteration_unsettled_course: f64,
        /// Fitted values of the dense solve.
        dense_fit: f64,
        /// Relative residual of the dense solve of an ill-conditioned system.
        dense_residual: f64,
    }

    fn bounds<T: TestScalar>() -> Bounds {
        if T::EPSILON > 1e-10 {
            Bounds {
                iteration_settled_course: 2.5e4,
                iteration_unsettled_course: 1e7,
                dense_fit: 80.0,
                dense_residual: 4.0,
            }
        } else {
            Bounds {
                iteration_settled_course: 1.6e5,
                iteration_unsettled_course: 1.2e10,
                dense_fit: 80.0,
                dense_residual: 5e5,
            }
        }
    }

    /// What a fixture records of the iteration of the oracle.
    struct OracleIteration {
        converged: bool,
        iterations: usize,
        /// `None` when the fixture does not hold the weights.
        weights: Option<Vec<C64>>,
    }

    /// `value` with its real and its imaginary part moved by the given
    /// numbers of units in the last place of the real type of `T`.
    fn one_ulp_away<T: TestScalar>(value: T, re: i64, im: i64) -> T {
        let single = T::EPSILON > 1e-10;
        let moved = |x: f64, by: i64| {
            if x == 0.0 {
                x
            } else if single {
                f32::from_bits(((x as f32).to_bits() as i64 + by) as u32) as f64
            } else {
                f64::from_bits((x.to_bits() as i64 + by) as u64)
            }
        };
        let value = value.to_c64();
        T::from_parts(moved(value.re, re), moved(value.im, im))
    }

    /// Runs the iteration on the given right-hand side and compares it with
    /// the oracle (ADR 0001): the verdict, if `compares_verdict` is set, and
    /// the fitted values where both converged (the result of an iteration that
    /// did not converge is discarded).
    fn iteration_agrees_with_the_oracle<T: TestScalar>(
        name: &str,
        roots: &[T],
        rhs: &[T],
        eps: Real<T>,
        max_iterations: usize,
        oracle: &OracleIteration,
        compares_verdict: bool,
    ) {
        let iteration = conjugate_gradient(roots, rhs, eps, max_iterations);
        if compares_verdict {
            assert_eq!(iteration.converged, oracle.converged, "{name}");
        }
        if let (true, true, Some(oracle_weights)) =
            (iteration.converged, oracle.converged, &oracle.weights)
        {
            let deviation = fit_deviation(
                &to_c64(roots),
                &to_c64(&iteration.weights),
                oracle_weights,
                &to_c64(rhs),
            );
            let bounds = bounds::<T>();
            let bound = if oracle.iterations < UNSETTLED_COURSE {
                bounds.iteration_settled_course
            } else {
                bounds.iteration_unsettled_course
            };
            assert!(
                deviation < bound * T::EPSILON,
                "{name}: the fitted values of the iteration deviate by {:e} eps",
                deviation / T::EPSILON
            );
        }
    }

    /// Runs the weights solve of one fixture in the complex type `T` and
    /// compares it with the oracle (ADR 0001): the iteration on the path
    /// taken and the fitted values, the dense solve on the rank and the
    /// fitted values or, for an ill-conditioned system, the residual.
    ///
    /// With `perturbed_trials` above zero the iteration alone is compared,
    /// on the stored right-hand side and on that many copies of it with
    /// every entry moved by at most one unit in the last place.
    fn agrees_with_the_oracle<T: TestScalar>(fixture: &fixtures::Fixture, perturbed_trials: usize) {
        let name = format!("{}_{}", fixture.case, fixture.scalar);
        let (input, output, diagnostics) = (&fixture.input, &fixture.output, &fixture.diagnostics);
        let cast = |values: &[C64]| -> Vec<T> {
            values.iter().map(|v| T::from_parts(v.re, v.im)).collect()
        };
        let roots: Vec<T> = cast(&fixture_vector(&input["roots"]).unwrap());
        let rhs: Vec<T> = cast(&fixture_vector(&input["rhs"]).unwrap());
        let eps = <Real<T> as NumCast>::from(fixtures::real(&input["eps"]).unwrap()).unwrap();
        let max_iterations = input["max_iterations"].as_u64().unwrap() as usize;
        // The roots and the right-hand side as the kernel sees them.
        let (roots64, rhs64) = (to_c64(&roots), to_c64(&rhs));
        let bounds = bounds::<T>();
        // The fixtures of the variants `random` and `sinc_n256` hold the
        // state of the iteration under `diagnostics`, its weights as
        // `weights`, and no dense solve.
        let records_both_paths = output.get("cgls_converged").is_some();
        let state = if records_both_paths {
            output
        } else {
            diagnostics
        };
        let oracle_converged = state["cgls_converged"].as_bool().unwrap();
        let oracle_iterations = state["cgls_iterations"].as_u64().unwrap() as usize;
        let oracle_cgls_weights = if records_both_paths {
            fixture_vector(&output["cgls_weights"])
        } else {
            fixture_vector(&output["weights"])
        };
        let compares_verdict =
            !UNSTABLE_VERDICT.contains(&name.as_str()) && name != DEPARTED_VERDICT;
        let oracle = OracleIteration {
            converged: oracle_converged,
            iterations: oracle_iterations,
            weights: oracle_cgls_weights,
        };

        iteration_agrees_with_the_oracle(
            &name,
            &roots,
            &rhs,
            eps,
            max_iterations,
            &oracle,
            compares_verdict,
        );

        if perturbed_trials > 0 {
            // The comparison of the iteration must not depend on the last
            // bit of the right-hand side.
            let mut random = Random(0x9e37_79b9_7f4a_7c15);
            let mut step = || random.sign();
            for trial in 0..perturbed_trials {
                let perturbed: Vec<T> = rhs
                    .iter()
                    .map(|&value| one_ulp_away(value, step(), step()))
                    .collect();
                iteration_agrees_with_the_oracle(
                    &format!("{name}, perturbed right-hand side {trial}"),
                    &roots,
                    &perturbed,
                    eps,
                    max_iterations,
                    &oracle,
                    compares_verdict,
                );
            }
            return;
        }

        // The dense solve.
        let mut oracle_rank = None;
        if records_both_paths {
            let dense = dense_solve(&roots, &rhs).unwrap();
            let oracle_weights = fixture_vector(&output["dense_weights"]).unwrap();
            let rank = output["dense_rank"].as_u64().unwrap() as usize;
            assert_eq!(dense.rank, rank, "{name}");
            oracle_rank = Some(rank);

            let weights = to_c64(&dense.weights);
            // `null` stands for an infinite condition number.
            let condition =
                fixtures::real(&diagnostics["condition_number"]).unwrap_or(f64::INFINITY);
            if condition < ILL_CONDITIONED {
                let deviation = fit_deviation(&roots64, &weights, &oracle_weights, &rhs64);
                assert!(
                    deviation < bounds.dense_fit * T::EPSILON,
                    "{name}: the fitted values of the dense solve deviate by {:e} eps",
                    deviation / T::EPSILON
                );
            } else {
                let residual = relative_residual(&roots64, &weights, &rhs64);
                let oracle_residual = relative_residual(&roots64, &oracle_weights, &rhs64);
                let deviation = (residual - oracle_residual).abs();
                assert!(
                    deviation < bounds.dense_residual * T::EPSILON,
                    "{name}: the residual of the dense solve deviates by {:e} eps",
                    deviation / T::EPSILON
                );
            }
        }

        // The whole solve reports the path of the oracle.
        if compares_verdict {
            let solution = solve_weights(&roots, &rhs, eps, max_iterations).unwrap();
            match solution.path {
                WeightsPath::ConjugateGradient { .. } => assert!(oracle_converged, "{name}"),
                WeightsPath::Dense { rank } => {
                    assert!(!oracle_converged, "{name}");
                    assert_eq!(Some(rank), oracle_rank, "{name}");
                }
            }
        }
    }

    /// Compares the port with every fixture of the weights solve.
    fn compare_with_every_fixture(perturbed_trials: usize) {
        let Some(manifest) = fixtures::manifest() else {
            return;
        };
        let mut compared = 0;
        for name in manifest {
            if !name.starts_with("kernel/vandermonde_least_squares_") {
                continue;
            }
            let fixture = fixtures::load(&name).unwrap();
            // The solve runs in the complex type, also for real samples.
            match fixture.scalar.as_str() {
                "f32" | "c32" => {
                    agrees_with_the_oracle::<Complex<f32>>(&fixture, perturbed_trials);
                }
                "f64" | "c64" => {
                    agrees_with_the_oracle::<Complex<f64>>(&fixture, perturbed_trials);
                }
                other => panic!("unknown scalar {other}"),
            }
            compared += 1;
        }
        assert_eq!(compared, 44);
    }

    #[test]
    fn the_weights_solve_agrees_with_every_fixture_of_the_oracle() {
        compare_with_every_fixture(0);
    }

    /// The comparison must hold on every platform, so it must not depend on
    /// how the last bit of an operation is rounded. The proxy for another
    /// rounding is another last bit of the right-hand side.
    #[test]
    fn the_comparison_of_the_iteration_does_not_depend_on_the_last_bit_of_the_right_hand_side() {
        compare_with_every_fixture(40);
    }

    /// The estimate against the bytes held after a solve whose iteration does
    /// not converge: with many terms, so that the vectors of their number are
    /// small, and with one, for which the vectors of the number of samples count.
    fn the_storage_is_close_to_what_is_held<T: TestScalar>() {
        for (rows, n_terms) in [(1000, 100), (1000, 300), (100_000, 1)] {
            let roots: Vec<T> = (0..n_terms)
                .map(|k| {
                    let turn = (k as f64 + 0.3) / n_terms as f64;
                    T::from_c64(C64::from_polar(0.999, std::f64::consts::TAU * turn))
                })
                .collect();
            let rhs: Vec<T> = noise(&mut Random(1620), rows);

            let run = || {
                let mut workspace = WeightsWorkspace::<T>::new();
                let eps = T::real_from_f64(1e-30);
                let mut solved = workspace.solve(&roots, &rhs, eps, 2).unwrap();
                assert!(matches!(solved.path(), WeightsPath::Dense { .. }));
                solved.largest_residual();
                workspace
            };
            // The library of the matrix products keeps a buffer of the size of
            // the cache for each thread, from the first large product on.
            drop(run());
            let held = allocations::held_bytes(run);

            let counted = WeightsWorkspace::<T>::storage(rows, n_terms);
            let ratio = counted.bytes().unwrap() as f64 / held as f64;
            eprintln!("{}, {rows}, {n_terms}: {ratio:.3}", T::TAG);
            assert!(
                (0.9..1.1).contains(&ratio),
                "{}, {rows}, {n_terms}: {ratio}",
                T::TAG
            );
        }
    }

    #[test]
    fn the_storage_is_close_to_what_is_held_for_complex_scalars() {
        the_storage_is_close_to_what_is_held::<Complex<f32>>();
        the_storage_is_close_to_what_is_held::<C64>();
    }
}
