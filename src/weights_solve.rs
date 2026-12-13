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
//!   column-pivoted QR factorization of $V$, then the singular value
//!   decomposition of the triangular factor, truncated by the rule of
//!   Eigen's `SVDBase::rank()`.
//!
//! The Vandermonde matrix, the factorization of the Gramian and the
//! iteration are ports of `vandermonde_matrix.hpp`,
//! `vandermonde_least_squares.hpp` and Eigen's
//! `LeastSquaresConjugateGradient`. The dense solve is a departure from the
//! oracle, which uses Eigen's Jacobi SVD.
//!
//! The kernel is generic over the four scalars. The Prony roots are complex
//! also for real samples, so a fit calls it in the complex type, with the
//! samples cast.

// The fits that call the kernel are not ported yet.
#![allow(dead_code)]

use faer::diag::DiagMut;
use faer::dyn_stack::{MemBuffer, MemStack, StackReq};
use faer::linalg::householder::{
    apply_block_householder_sequence_transpose_on_the_left_in_place_scratch,
    apply_block_householder_sequence_transpose_on_the_left_in_place_with_conj,
};
use faer::linalg::qr::col_pivoting::factor as col_piv_qr;
use faer::linalg::qr::no_pivoting::factor as householder;
use faer::linalg::svd::{self, ComputeSvdVectors};
use faer::matrix_free::{BiLinOp, LinOp};
use faer::{ColMut, ColRef, Conj, Mat, MatMut, MatRef, Par};
use num_traits::{Float, NumCast};

use crate::error::{Error, Stage};
use crate::scalar::{Field, Real, Scalar};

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
    fn backward(&self, mut out: MatMut<'_, T>, rhs: MatRef<'_, T>, conjugate: bool) {
        for c in 0..rhs.ncols() {
            for (j, &z) in self.roots.iter().enumerate() {
                let z = if conjugate { z.conj() } else { z };
                let mut s = T::zero_impl();
                for i in (0..self.rows).rev() {
                    s = s * z + rhs[(i, c)];
                }
                out[(j, c)] = s;
            }
        }
    }
}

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
pub(crate) struct GramianLdlt<T> {
    n: usize,
    /// Column-major; the diagonal holds `D`, the strict lower triangle `L`.
    ldlt: Vec<T>,
    /// The inverses of the diagonal entries; one for an entry that is zero.
    inverse_diagonal: Vec<T>,
}

impl<T: Scalar> GramianLdlt<T> {
    /// Factorizes the Gramian of the matrix with `rows` rows in `roots`.
    ///
    /// Port of `cholesky_vandermonde_gramian` and of
    /// `VandermondePreconditioner::factorize`: Algorithm C of Demeure (1989),
    /// which works on the displacement structure of the Gramian and never
    /// forms the matrix.
    ///
    /// For a root with $|1 - |z_k|^2| < \varepsilon^{1/3}$ the diagonal
    /// entry is computed as
    /// $\sigma_k^2 = h_{kk} - \sum_{j<k} |L_{kj}|^2 \sigma_j^2$, with
    /// $h_{kk}$ the diagonal entry of the Gramian: the quotient the algorithm
    /// takes otherwise is rounding noise on and next to the unit circle.
    pub(crate) fn new(rows: usize, roots: &[T]) -> Self {
        let z = roots;
        let (m, n) = (rows, z.len());
        let one = T::one_impl();
        let real_one = <Real<T> as num_traits::One>::one();
        let near_unit_circle = <Real<T> as Float>::epsilon().cbrt();
        let m_real = real_of::<T>(m);

        let gramian = |i: usize, j: usize| {
            let arg = z[i].conj() * z[j];
            if arg == one {
                T::from_real(m_real)
            } else {
                div(one - arg.powf(m_real), one - arg)
            }
        };

        let mut ldlt = vec![T::zero_impl(); n * n];
        let mut inverse_diagonal = vec![one; n];
        if n == 0 {
            return Self {
                n,
                ldlt,
                inverse_diagonal,
            };
        }
        let at = |i: usize, j: usize| i + j * n;

        // ----- Initialization
        let mut sigma2 = gramian(0, 0);
        ldlt[0] = one;
        for (j, b) in ldlt[..n].iter_mut().enumerate().skip(1) {
            *b = div(gramian(j, 0), sigma2);
        }
        let mut y1: Vec<T> = ldlt[..n].iter().map(|&b| one - b).collect();
        let mut y2: Vec<T> = z.iter().map(|x| x.conj().powf(m_real)).collect();
        let mut x1: Vec<T> = z.iter().map(|x| div(one, x.conj())).collect();
        let mut x2: Vec<T> = z
            .iter()
            .map(|x| -x.conj().powf(m_real - real_one))
            .collect();
        for v in [&mut y2, &mut x1, &mut x2] {
            let head = v[0];
            for (value, &b) in v.iter_mut().zip(&ldlt[..n]) {
                *value -= head * b;
            }
        }
        ldlt[0] = sigma2;

        for k in 1..n {
            let (mu1, mu2) = (x1[k], x2[k]);
            let (nu1, nu2) = (y1[k].conj(), y2[k].conj());
            let zk_inv = div(one, z[k]);
            let denom = zk_inv.conj() - z[k];

            if Float::abs(real_one - z[k].abs2()) < near_unit_circle {
                sigma2 = gramian(k, k);
                for j in 0..k {
                    sigma2 -= T::from_real(ldlt[at(k, j)].abs2() * ldlt[at(j, j)].real());
                }
            } else {
                sigma2 = div(mu1 * nu1 + mu2 * nu2, denom);
            }
            ldlt[at(k, k)] = sigma2;

            let (c1, c2) = (div(mu1.conj(), sigma2), div(mu2.conj(), sigma2));
            for i in k + 1..n {
                let b = div(c1 * y1[i] + c2 * y2[i], zk_inv - z[i].conj());
                ldlt[at(i, k)] = b;
                x1[i] -= mu1 * b;
                x2[i] -= mu2 * b;
                y1[i] -= nu1.conj() * b;
                y2[i] -= nu2.conj() * b;
            }
        }

        for (i, inverse) in inverse_diagonal.iter_mut().enumerate() {
            let d = ldlt[at(i, i)];
            if d != T::zero_impl() {
                *inverse = div(one, d);
            }
        }
        Self {
            n,
            ldlt,
            inverse_diagonal,
        }
    }

    /// The entry `(i, j)`, `i > j`, of `L`.
    fn l(&self, i: usize, j: usize) -> T {
        self.ldlt[i + j * self.n]
    }

    /// The entry `j` of `D`.
    fn d(&self, j: usize) -> T {
        self.ldlt[j + j * self.n]
    }

    /// `x <- (L D L^H)^{-1} x`.
    ///
    /// Port of `VandermondePreconditioner::_solve_impl`: forward substitution
    /// with `L`, column by column, the scaling with the inverse diagonal, and
    /// back substitution with `L^H`, row by row.
    fn solve_in_place(&self, x: &mut [T]) {
        let n = self.n;
        for j in 0..n {
            let xj = x[j];
            for (i, xi) in x.iter_mut().enumerate().skip(j + 1) {
                *xi -= self.l(i, j) * xj;
            }
        }
        for (value, &inverse) in x.iter_mut().zip(&self.inverse_diagonal) {
            *value *= inverse;
        }
        for j in (0..n).rev() {
            let mut s = T::zero_impl();
            for (i, &xi) in x.iter().enumerate().skip(j + 1) {
                s += self.l(i, j).conj() * xi;
            }
            x[j] -= s;
        }
    }
}

/// The outcome of the conjugate gradient iteration.
#[derive(Clone, Debug)]
pub(crate) struct Iteration<T: Scalar> {
    /// The last iterate.
    pub(crate) weights: Vec<T>,
    /// The number of completed iterations; zero when the first step, a solve
    /// of the normal equations with the preconditioner, was accepted.
    pub(crate) iterations: usize,
    /// The error estimate: the norm of the residual of the normal equations
    /// relative to that of their right-hand side. NaN when the iteration
    /// broke down.
    pub(crate) error: Real<T>,
    /// Whether the error estimate reached the tolerance.
    pub(crate) converged: bool,
}

/// The outcome of the dense solve.
#[derive(Clone, Debug)]
pub(crate) struct DenseSolution<T> {
    /// The minimum-norm least-squares solution in the retained singular
    /// subspace.
    pub(crate) weights: Vec<T>,
    /// The number of singular values retained.
    pub(crate) rank: usize,
}

/// The path that produced the weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WeightsPath {
    /// The conjugate gradient iteration converged.
    ConjugateGradient {
        /// The number of completed iterations.
        iterations: usize,
    },
    /// The iteration did not converge and the dense solve was taken.
    Dense {
        /// The number of singular values retained.
        rank: usize,
    },
}

/// The weights of a fit and the path that produced them.
#[derive(Clone, Debug)]
pub(crate) struct WeightsSolution<T> {
    /// The weights, in the order of the roots.
    pub(crate) weights: Vec<T>,
    /// The path that produced them.
    pub(crate) path: WeightsPath,
}

/// Solves the Vandermonde system in `roots` for the weights in the
/// least-squares sense: the conjugate gradient iteration with tolerance `eps`
/// and at most `max_iterations` iterations, and the dense solve when it does
/// not converge.
///
/// Port of `solve_overdetermined_vandermonde`. Fails with
/// [`Error::NoConvergence`] at the stage [`Stage::Weights`] when the singular
/// value decomposition of the dense solve does not converge.
pub(crate) fn solve_weights<T: Scalar>(
    roots: &[T],
    rhs: &[T],
    eps: Real<T>,
    max_iterations: usize,
) -> Result<WeightsSolution<T>, Error> {
    let iteration = conjugate_gradient(roots, rhs, eps, max_iterations);
    if iteration.converged {
        return Ok(WeightsSolution {
            weights: iteration.weights,
            path: WeightsPath::ConjugateGradient {
                iterations: iteration.iterations,
            },
        });
    }
    let dense = dense_solve(roots, rhs)?;
    Ok(WeightsSolution {
        weights: dense.weights,
        path: WeightsPath::Dense { rank: dense.rank },
    })
}

/// The conjugate gradient iteration for the weights, preconditioned with the
/// factorization of the Gramian.
pub(crate) fn conjugate_gradient<T: Scalar>(
    roots: &[T],
    rhs: &[T],
    eps: Real<T>,
    max_iterations: usize,
) -> Iteration<T> {
    let vandermonde = Vandermonde::new(rhs.len(), roots);
    let preconditioner = GramianLdlt::new(rhs.len(), roots);
    cgls(
        &vandermonde,
        |x| preconditioner.solve_in_place(x),
        rhs,
        eps,
        max_iterations,
    )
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
/// `precondition` (`x <- M^{-1} x` for `M` close to `A^H A`).
///
/// Port of Eigen's `least_square_conjugate_gradient` and of the verdict of
/// `LeastSquaresConjugateGradient`: converged when the error estimate is at
/// most `tolerance`, so that an estimate that is NaN counts as a failure.
fn cgls<T: Scalar, A: BiLinOp<T>>(
    a: &A,
    precondition: impl Fn(&mut [T]),
    rhs: &[T],
    tolerance: Real<T>,
    max_iterations: usize,
) -> Iteration<T> {
    let (m, n) = (a.nrows(), a.ncols());
    let par = Par::Seq;
    let mut buffer = MemBuffer::new(
        a.apply_scratch(1, par)
            .or(a.transpose_apply_scratch(1, par)),
    );
    let mut apply = |x: &[T], out: &mut [T]| {
        a.apply(
            ColMut::from_slice_mut(out).as_mat_mut(),
            ColRef::from_slice(x).as_mat(),
            par,
            MemStack::new(&mut buffer),
        );
    };
    let mut adjoint_buffer = MemBuffer::new(a.transpose_apply_scratch(1, par));
    let mut apply_adjoint = |x: &[T], out: &mut [T]| {
        a.adjoint_apply(
            ColMut::from_slice_mut(out).as_mat_mut(),
            ColRef::from_slice(x).as_mat(),
            par,
            MemStack::new(&mut adjoint_buffer),
        );
    };
    let zero = <Real<T> as num_traits::Zero>::zero();

    // With the zero initial guess the residual is the right-hand side.
    let mut x = vec![T::zero_impl(); n];
    let mut residual = rhs.to_vec();
    let mut normal_residual = vec![T::zero_impl(); n];
    apply_adjoint(&residual, &mut normal_residual);

    let rhs_norm2 = squared_norm(&normal_residual);
    if rhs_norm2 == zero {
        return Iteration {
            weights: x,
            iterations: 0,
            error: zero,
            converged: true,
        };
    }
    let threshold = tolerance * tolerance * rhs_norm2;
    let mut residual_norm2 = rhs_norm2;
    let mut iterations = 0;
    if residual_norm2 >= threshold {
        let mut p = normal_residual.clone();
        precondition(&mut p);
        let mut z = vec![T::zero_impl(); n];
        let mut tmp = vec![T::zero_impl(); m];
        let mut abs_new = real_dot(&normal_residual, &p);
        while iterations < max_iterations {
            apply(&p, &mut tmp);
            // A scalar of type `T` in the oracle, so the products below are
            // products of two scalars.
            let alpha = T::from_real(abs_new / squared_norm(&tmp));
            for (xj, &pj) in x.iter_mut().zip(&p) {
                *xj += alpha * pj;
            }
            for (rj, &tj) in residual.iter_mut().zip(&tmp) {
                *rj -= alpha * tj;
            }
            apply_adjoint(&residual, &mut normal_residual);

            residual_norm2 = squared_norm(&normal_residual);
            if residual_norm2 < threshold {
                break;
            }

            z.copy_from_slice(&normal_residual);
            precondition(&mut z);
            let abs_old = abs_new;
            abs_new = real_dot(&normal_residual, &z);
            let beta = abs_new / abs_old;
            for (pj, &zj) in p.iter_mut().zip(&z) {
                *pj = zj + pj.mul_real(beta);
            }
            iterations += 1;
        }
    }
    let error = Float::sqrt(residual_norm2 / rhs_norm2);
    Iteration {
        weights: x,
        iterations,
        error,
        converged: error <= tolerance,
    }
}

/// The dense solve for the weights: the column-pivoted QR factorization
/// `V P = Q R` of the Vandermonde matrix, then the singular value
/// decomposition of the triangular factor `R`, of which the singular values
/// below `max(n eps s_max, min)` are dropped (the rule of Eigen's
/// `SVDBase::rank()`; `min` is the smallest positive normal number).
///
/// The pivoted QR factorization in front is what gives the small singular
/// values to high relative accuracy; see ADR 0004. Fails with
/// [`Error::NoConvergence`] at the stage [`Stage::Weights`] when the singular
/// value decomposition does not converge.
pub(crate) fn dense_solve<T: Scalar>(roots: &[T], rhs: &[T]) -> Result<DenseSolution<T>, Error> {
    let (m, n) = (rhs.len(), roots.len());
    let size = m.min(n);
    let par = Par::Seq;
    if size == 0 {
        return Ok(DenseSolution {
            weights: vec![T::zero_impl(); n],
            rank: 0,
        });
    }

    // The matrix, by running powers as `VandermondeMatrix::toDenseMatrix`.
    let mut qr = Mat::<T>::zeros(m, n);
    for (j, &z) in roots.iter().enumerate() {
        let mut power = T::one_impl();
        qr[(0, j)] = power;
        for i in 1..m {
            power *= z;
            qr[(i, j)] = power;
        }
    }

    // V P = Q R
    let block_size = householder::recommended_block_size::<T>(m, n);
    let mut q_coeff = Mat::<T>::zeros(block_size, size);
    let mut perm = vec![0usize; n];
    let mut perm_inv = vec![0usize; n];
    let svd_vectors = ComputeSvdVectors::Thin;
    let mut buffer = MemBuffer::new(StackReq::any_of(&[
        col_piv_qr::qr_in_place_scratch::<usize, T>(m, n, block_size, par, Default::default()),
        apply_block_householder_sequence_transpose_on_the_left_in_place_scratch::<T>(
            m, block_size, 1,
        ),
        svd::svd_scratch::<T>(size, n, svd_vectors, svd_vectors, par, Default::default()),
    ]));
    col_piv_qr::qr_in_place(
        qr.as_mut(),
        q_coeff.as_mut(),
        &mut perm,
        &mut perm_inv,
        par,
        MemStack::new(&mut buffer),
        Default::default(),
    );

    // c <- Q^H rhs; its first `size` entries are the right-hand side of the
    // triangular system.
    let mut c = rhs.to_vec();
    apply_block_householder_sequence_transpose_on_the_left_in_place_with_conj(
        qr.as_ref().get(.., ..size),
        q_coeff.as_ref(),
        Conj::Yes,
        ColMut::from_slice_mut(&mut c).as_mat_mut(),
        par,
        MemStack::new(&mut buffer),
    );

    // R = U S W^H
    let r = Mat::<T>::from_fn(
        size,
        n,
        |i, j| {
            if i <= j { qr[(i, j)] } else { T::zero_impl() }
        },
    );
    let mut s = vec![T::zero_impl(); size];
    let mut u = Mat::<T>::zeros(size, size);
    let mut w = Mat::<T>::zeros(n, size);
    svd::svd(
        r.as_ref(),
        DiagMut::from_slice_mut(&mut s),
        Some(u.as_mut()),
        Some(w.as_mut()),
        par,
        MemStack::new(&mut buffer),
        Default::default(),
    )
    .map_err(|_| Error::NoConvergence {
        stage: Stage::Weights,
    })?;

    // The rank by the rule of Eigen's `SVDBase::rank()`.
    let singular_value = |k: usize| s[k].real();
    let threshold = real_of::<T>(size) * <Real<T> as Float>::epsilon();
    let cut = Float::max(
        singular_value(0) * threshold,
        <Real<T> as Float>::min_positive_value(),
    );
    let mut rank = size;
    while rank > 0 && singular_value(rank - 1) < cut {
        rank -= 1;
    }

    // y = W_r S_r^{-1} U_r^H c, then the columns back in their order:
    // column j of `V P` is column `perm[j]` of `V`.
    let mut y = vec![T::zero_impl(); n];
    for k in 0..rank {
        let mut t = T::zero_impl();
        for i in 0..size {
            t += u[(i, k)].conj() * c[i];
        }
        let t = t.mul_real(<Real<T> as num_traits::One>::one() / singular_value(k));
        for (j, yj) in y.iter_mut().enumerate() {
            *yj += w[(j, k)] * t;
        }
    }
    let mut weights = vec![T::zero_impl(); n];
    for (j, &yj) in y.iter().enumerate() {
        weights[perm[j]] = yj;
    }
    Ok(DenseSolution { weights, rank })
}

#[cfg(test)]
mod tests {
    use num_complex::Complex;

    use super::*;
    use crate::fixtures;

    type C64 = Complex<f64>;

    /// What the tests need to run in the four scalar types.
    trait TestScalar: Scalar {
        const NAME: &'static str;
        /// The machine epsilon of the real type.
        const EPSILON: f64;
        /// The scalar nearest to `re + i im`; the imaginary part is dropped
        /// in a real type.
        fn from_parts(re: f64, im: f64) -> Self;
        fn to_c64(self) -> C64;
        /// Roots of modulus `radius` (two of them in a real type, filled up
        /// with roots well inside the unit disk).
        fn roots_of_modulus(radius: f64) -> Vec<Self>;
    }

    macro_rules! impl_test_scalar {
        ($real:ty, $name:literal, $complex_name:literal) => {
            impl TestScalar for $real {
                const NAME: &'static str = $name;
                const EPSILON: f64 = <$real>::EPSILON as f64;
                fn from_parts(re: f64, _im: f64) -> Self {
                    re as $real
                }
                fn to_c64(self) -> C64 {
                    C64::new(self as f64, 0.0)
                }
                fn roots_of_modulus(radius: f64) -> Vec<Self> {
                    vec![radius as $real, -radius as $real, 0.6, -0.35]
                }
            }

            impl TestScalar for Complex<$real> {
                const NAME: &'static str = $complex_name;
                const EPSILON: f64 = <$real>::EPSILON as f64;
                fn from_parts(re: f64, im: f64) -> Self {
                    Complex::new(re as $real, im as $real)
                }
                fn to_c64(self) -> C64 {
                    C64::new(self.re as f64, self.im as f64)
                }
                fn roots_of_modulus(radius: f64) -> Vec<Self> {
                    [0.0, 0.7, 1.9, 2.6, 3.3, 4.1, 4.9, 5.8]
                        .iter()
                        .map(|&angle: &f64| {
                            Self::from_parts(radius * angle.cos(), radius * angle.sin())
                        })
                        .collect()
                }
            }
        };
    }
    impl_test_scalar!(f32, "f32", "c32");
    impl_test_scalar!(f64, "f64", "c64");

    /// Runs a test in the four scalar types.
    macro_rules! in_all_scalars {
        ($test:ident) => {
            $test::<f32>();
            $test::<Complex<f32>>();
            $test::<f64>();
            $test::<Complex<f64>>();
        };
    }

    /// The moduli the tests of the corrected diagonal run at: on the unit
    /// circle, on both sides of the threshold `cbrt(eps)` of either
    /// precision, outside the unit circle, and well inside the unit disk.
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
        let roots = T::roots_of_modulus(0.9);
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
            T::NAME
        );
        let deviation = relative_deviation(&to_c64(&vhy), &expected_vhy);
        assert!(
            deviation < bound,
            "{}: V^H y deviates by {deviation:e}",
            T::NAME
        );
    }

    #[test]
    fn the_operator_applies_the_vandermonde_matrix_and_its_adjoint_in_all_scalars() {
        in_all_scalars!(the_operator_applies_the_vandermonde_matrix_and_its_adjoint);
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
    fn reconstruct<T: TestScalar>(f: &GramianLdlt<T>) -> Vec<C64> {
        let n = f.n;
        let l = |i: usize, j: usize| match i.cmp(&j) {
            std::cmp::Ordering::Greater => f.l(i, j).to_c64(),
            std::cmp::Ordering::Equal => C64::new(1.0, 0.0),
            std::cmp::Ordering::Less => C64::new(0.0, 0.0),
        };
        let mut g = Vec::new();
        for j in 0..n {
            for i in 0..n {
                g.push(
                    (0..n)
                        .map(|k| l(i, k) * f.d(k).to_c64() * l(j, k).conj())
                        .sum(),
                );
            }
        }
        g
    }

    fn the_factorization_reproduces_the_gramian_on_and_next_to_the_unit_circle<T: TestScalar>() {
        for modulus in MODULI {
            let roots = T::roots_of_modulus(modulus);

            let factorization = GramianLdlt::new(ROWS, &roots);

            let expected = gramian(ROWS, &to_c64(&roots));
            let deviation = relative_deviation(&reconstruct(&factorization), &expected);
            // The closed form of the Gramian and, outside the threshold, the
            // quotient cancel next to the unit circle. Largest deviations
            // measured: 199 eps in single precision, 3.2e6 eps in double
            // precision (modulus `1 - 1e-5`, just outside the threshold).
            // Without the correction the factorization is NaN on the unit
            // circle and off by 2e7 eps (single precision) to 1e18 eps
            // (double precision) next to it, for complex roots.
            let bound = if T::EPSILON > 1e-10 { 1e3 } else { 2e7 };
            assert!(
                deviation < bound * T::EPSILON,
                "{}, roots of modulus {modulus}: L D L^H deviates from the Gramian by {deviation:e}",
                T::NAME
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
        let roots = T::roots_of_modulus(1.0);

        let factorization = GramianLdlt::new(ROWS, &roots);

        assert_eq!(
            factorization.d(0).to_c64(),
            C64::new(ROWS as f64, 0.0),
            "{}",
            T::NAME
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
            let roots = T::roots_of_modulus(modulus);
            let expected = known_weights::<T>(roots.len());
            let rhs = samples(ROWS, &roots, &expected);

            let solution = solve_weights(&roots, &rhs, tolerance::<T>(), 100).unwrap();

            assert!(
                matches!(solution.path, WeightsPath::ConjugateGradient { .. }),
                "{}, roots of modulus {modulus}: the path is {:?}",
                T::NAME,
                solution.path
            );
            let deviation = relative_deviation(&to_c64(&solution.weights), &to_c64(&expected));
            // Largest deviations measured: 1.8e3 eps in single precision,
            // 5.2e4 eps in double precision.
            let bound = if T::EPSILON > 1e-10 { 1e4 } else { 2e5 };
            assert!(
                deviation < bound * T::EPSILON,
                "{}, roots of modulus {modulus}: the weights deviate by {deviation:e}",
                T::NAME
            );
        }
    }

    #[test]
    fn the_iteration_recovers_known_weights_on_and_next_to_the_unit_circle_in_all_scalars() {
        in_all_scalars!(the_iteration_recovers_known_weights_on_and_next_to_the_unit_circle);
    }

    fn the_dense_solve_recovers_known_weights<T: TestScalar>() {
        let roots = T::roots_of_modulus(0.9);
        let expected = known_weights::<T>(roots.len());
        let rhs = samples(ROWS, &roots, &expected);

        // Without a single iteration the conjugate gradient solve cannot
        // converge, so the dense solve is taken.
        let solution = solve_weights(&roots, &rhs, tolerance::<T>(), 0).unwrap();

        assert_eq!(
            solution.path,
            WeightsPath::Dense { rank: roots.len() },
            "{}",
            T::NAME
        );
        let deviation = relative_deviation(&to_c64(&solution.weights), &to_c64(&expected));
        assert!(
            deviation < 50.0 * T::EPSILON,
            "{}: the weights deviate by {deviation:e}",
            T::NAME
        );
    }

    #[test]
    fn the_dense_solve_recovers_known_weights_in_all_scalars() {
        in_all_scalars!(the_dense_solve_recovers_known_weights);
    }

    fn duplicate_roots_are_solved_densely_at_reduced_rank<T: TestScalar>() {
        let mut roots = T::roots_of_modulus(0.9);
        roots[1] = roots[0];
        let n = roots.len();
        let rhs = samples(ROWS, &roots, &known_weights::<T>(n));

        let solution = solve_weights(&roots, &rhs, tolerance::<T>(), 100).unwrap();

        // The factorization of the singular Gramian breaks down.
        assert_eq!(
            solution.path,
            WeightsPath::Dense { rank: n - 1 },
            "{}",
            T::NAME
        );
        // The weights of the two equal roots are not unique; the sum is.
        let fitted = fitted_values(ROWS, &to_c64(&roots), &to_c64(&solution.weights));
        let deviation = relative_deviation(&fitted, &to_c64(&rhs));
        assert!(
            deviation < 20.0 * T::EPSILON,
            "{}: the fitted values deviate by {deviation:e}",
            T::NAME
        );
        // The minimum-norm solution shares the weight between the two.
        let shared = (solution.weights[0].to_c64() - solution.weights[1].to_c64()).norm();
        assert!(shared < 50.0 * T::EPSILON, "{}: {shared:e}", T::NAME);
    }

    #[test]
    fn duplicate_roots_are_solved_densely_at_reduced_rank_in_all_scalars() {
        in_all_scalars!(duplicate_roots_are_solved_densely_at_reduced_rank);
    }

    fn zero_samples_give_zero_weights_without_an_iteration<T: TestScalar>() {
        let roots = T::roots_of_modulus(0.9);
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

    fn a_failure_of_the_singular_value_decomposition_is_reported<T: TestScalar>() {
        // A root that is NaN: the iteration breaks down and the singular
        // value decomposition of the dense solve does not converge.
        let mut roots = T::roots_of_modulus(0.9);
        roots[1] = T::from_parts(f64::NAN, 0.0);
        let rhs = vec![T::from_parts(1.0, 0.0); ROWS];

        let error = solve_weights(&roots, &rhs, tolerance::<T>(), 100).unwrap_err();

        assert_eq!(
            error,
            Error::NoConvergence {
                stage: Stage::Weights
            },
            "{}",
            T::NAME
        );
    }

    #[test]
    fn a_failure_of_the_singular_value_decomposition_is_reported_in_all_scalars() {
        in_all_scalars!(a_failure_of_the_singular_value_decomposition_is_reported);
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
    /// right-hand side are moved by one unit in the last place. The Gramian
    /// is singular to working precision there and the preconditioner is
    /// rounding noise. The path is not compared on them (ADR 0001).
    const UNSTABLE_VERDICT: [&str; 3] = [
        "vandermonde_least_squares_disk_c32",
        "vandermonde_least_squares_disk_tight_c32",
        "vandermonde_least_squares_clustered_noisy_c64",
    ];

    /// The condition number from which the dense solve is compared by its
    /// residual instead of the fitted values.
    const ILL_CONDITIONED: f64 = 1e13;

    /// The bounds of the comparison with the oracle, in units of the machine
    /// epsilon; about four times the largest deviation measured over all
    /// fixtures (ADR 0001).
    struct Bounds {
        /// Fitted values of the iteration when it takes as many iterations
        /// as in the oracle.
        iteration_same_course: f64,
        /// The same when the numbers of iterations differ.
        iteration_other_course: f64,
        /// Fitted values of the dense solve.
        dense_fit: f64,
        /// Relative residual of the dense solve of an ill-conditioned system.
        dense_residual: f64,
    }

    fn bounds<T: TestScalar>() -> Bounds {
        if T::EPSILON > 1e-10 {
            Bounds {
                iteration_same_course: 8e3,
                iteration_other_course: 4e6,
                dense_fit: 80.0,
                dense_residual: 4.0,
            }
        } else {
            Bounds {
                iteration_same_course: 3e4,
                iteration_other_course: 4e9,
                dense_fit: 80.0,
                dense_residual: 5e5,
            }
        }
    }

    /// Runs the weights solve of one fixture in the complex type `T` and
    /// compares it with the oracle (ADR 0001): the iteration on the path
    /// taken and the fitted values, the dense solve on the rank and the
    /// fitted values or, for an ill-conditioned system, the residual.
    fn agrees_with_the_oracle<T: TestScalar>(fixture: &fixtures::Fixture) {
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
        let stable_verdict = !UNSTABLE_VERDICT.contains(&name.as_str());

        // The iteration: the path, and the fitted values where both
        // converged (otherwise its result is discarded).
        let iteration = conjugate_gradient(&roots, &rhs, eps, max_iterations);
        if stable_verdict {
            assert_eq!(iteration.converged, oracle_converged, "{name}");
        }
        if let (true, true, Some(oracle_weights)) =
            (iteration.converged, oracle_converged, &oracle_cgls_weights)
        {
            let deviation = fit_deviation(
                &roots64,
                &to_c64(&iteration.weights),
                oracle_weights,
                &rhs64,
            );
            let bound = if iteration.iterations == oracle_iterations {
                bounds.iteration_same_course
            } else {
                bounds.iteration_other_course
            };
            assert!(
                deviation < bound * T::EPSILON,
                "{name}: the fitted values of the iteration deviate by {:e} eps",
                deviation / T::EPSILON
            );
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
        if stable_verdict {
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

    #[test]
    fn the_weights_solve_agrees_with_every_fixture_of_the_oracle() {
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
                "f32" | "c32" => agrees_with_the_oracle::<Complex<f32>>(&fixture),
                "f64" | "c64" => agrees_with_the_oracle::<Complex<f64>>(&fixture),
                other => panic!("unknown scalar {other}"),
            }
            compared += 1;
        }
        assert_eq!(compared, 44);
    }
}
