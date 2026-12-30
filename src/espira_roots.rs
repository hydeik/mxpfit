//! The second half of the ESPIRA methods: the Prony roots from the support
//! points of the [greedy selection](crate::support_points), for ESPIRA-I and
//! for ESPIRA-II (ADRs 0011, 0012 and 0013).
//!
//! # ESPIRA-I
//!
//! The roots are the poles of the approximant, the zeros of
//!
//! $$ q(z) = \sum_{k \in S} \frac{w_k}{z - x_k} = e^T (z I - D)^{-1} w ,
//!    \qquad D = \mathrm{diag}(x_k) , \quad e = (1, \dots, 1)^T . $$
//!
//! With $y = (z I - D)^{-1} w$ they are the numbers $z$ for which a vector
//! $y \ne 0$ orthogonal to $e$ has $(z I - D) \\, y$ in the span of $w$. For
//! orthonormal bases $P$ and $Q$ of the complements of $e$ and $w$ this is
//! the generalized eigenvalue problem
//!
//! $$ Q^{\ast} D P \\, c = z \\, Q^{\ast} P \\, c $$
//!
//! of the order $|S| - 1$. The bases can be chosen such that all but the
//! first of their columns are the same. $Q^{\ast} P$ is then the identity but
//! for its first diagonal entry, the sum of the weights up to a factor, and
//! what is left is the ordinary eigenvalue problem of a matrix whose first row
//! is divided by that sum. No linear system is solved, and the solvers of faer
//! 0.24.4 for the generalized problem are not needed: `gevd_real` gives wrong
//! eigenvalues whenever there is a complex pair, and `gevd_cplx` does not keep
//! the conjugate symmetry of real samples.
//!
//! With $\sum_k w_k = 0$ one eigenvalue is infinite. As
//! $e^T (z I - D) \\, y = z \\, e^T y - e^T w$, the vector $y$ is then
//! orthogonal to $D^{\ast} e$ as well, and $(z I - D) \\, y$ to $e$. With these
//! conditions the order is $|S| - 2$, the infinite eigenvalue is gone, and
//! $e^T D w$ takes the place of the sum. If that is zero too, the next step
//! is the same with $D^2$, and so on.
//!
//! For real samples all of this is done in the
//! [real basis](crate::real_basis), with real matrices, so
//! the roots are real or in exact conjugate pairs.
//!
//! # ESPIRA-II
//!
//! With $[L(0), L(1)] = U \Sigma W$, $m$ support points and the rank $M$, the
//! roots are the eigenvalues of
//!
//! $$ \left( W_{1:M,\\,1:m}^T \right)^{+} W_{1:M,\\,m+1:2m}^T , $$
//!
//! with plain transposes. Step 4 of Algorithm 6 of the paper is misprinted;
//! this is the corrected formula. In the right singular vectors
//! $V = W^{\ast}$, which faer returns, the matrix is the conjugate of
//! $V_{1:m,\\,1:M}^{+} V_{m+1:2m,\\,1:M}$.
//!
//! # The reduced pencil
//!
//! Only the singular values and the right singular vectors of the pencil
//! $[L(0), L(1)]$ are needed. It has up to $N$ rows for $N$ samples, and can be
//! replaced by a matrix of $m + 1$ rows. With $F_k = x_k \\, g_k$ the entries of
//! the Loewner matrices satisfy
//!
//! $$ \frac{x_l \\, g_l - x_k \\, g_k}{x_l - x_k}
//!    = x_k \\, \frac{g_l - g_k}{x_l - x_k} + g_l ,
//!    \qquad L(1) = L(0) \\, D + g \\, e^T , $$
//!
//! for the vector $g$ of the $g_l$ in the rows. With the QR factorization
//! $[L(0), g] = Q \\, [R, r]$ this gives
//!
//! $$ [L(0), L(1)] = Q \\, [R, \\, R D + r \\, e^T] , $$
//!
//! and the matrix in brackets, of the shape $(m + 1) \times 2m$, has the same
//! singular values and right singular vectors. For real samples $D$, $e$ and
//! $g$ are those in the real basis.
//!
//! [`PencilMethod::Reduced`], the method of the variant `FastII`, decomposes
//! this matrix. The factorization is an [`UpdatedQr`] whose columns are appended
//! and which loses no rows. It is not that of the selection, whose factor $R$
//! gave wrong singular values in a prototype. For $N < 3 m$, where the selection
//! of the fast variants does without a factorization as well, the full pencil is
//! decomposed. ADR 0013 has the measurements and the rejected options.
//! [`PencilMethod::Full`], the method of `II`, always decomposes the full pencil.

use faer::MatRef;
use num_traits::{Float, Zero};

use crate::dense_decomposition::{EigenvalueWorkspace, SingularVectors, SvdWorkspace};
use crate::error::{Error, Stage};
use crate::loewner::{BREAKDOWN, LoewnerMatrices, LoewnerValues};
use crate::real_basis::RealBasis;
use crate::reflector::Reflector;
use crate::scalar::{ComplexOf, Field, Real, Scalar, real_of};
use crate::storage::Storage;
use crate::support_points::{Selection, SupportPoints};
use crate::updated_qr::UpdatedQr;

/// How the Prony roots are obtained from the support points.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RootMethod {
    /// As the [poles of the approximant](EspiraRoots::poles_of_the_approximant):
    /// ESPIRA-I.
    Poles,
    /// As the eigenvalues of the
    /// [pencil of the Loewner matrices](EspiraRoots::roots_of_the_loewner_pencil):
    /// ESPIRA-II.
    LoewnerPencil(PencilMethod),
}

/// How the singular value decomposition of the pencil $[L(0), L(1)]$ of
/// ESPIRA-II is computed. The singular values and the right singular vectors
/// are the same up to rounding errors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PencilMethod {
    /// From the whole matrix.
    Full,
    /// From the matrix [reduced](self#the-reduced-pencil) to one row more than
    /// support points, unless there are too few samples for it.
    Reduced,
}

impl PencilMethod {
    /// The largest number of support points whose pencil is reduced; none for
    /// [`Full`](Self::Full).
    fn most_reduced_points<T: Scalar>(self, n_samples: usize) -> usize {
        match self {
            Self::Full => 0,
            Self::Reduced => LoewnerMatrices::<T>::most_points_of_a_factorization(n_samples),
        }
    }
}

/// The computation of the Prony roots by one method, for a maximum number of
/// terms. The buffers of this type, those of the
/// decompositions included, grow to the size needed and are kept; only the
/// smaller work arrays of ESPIRA-I are allocated in every computation.
///
/// For real samples the roots are real or in exact conjugate pairs. They are
/// returned as they are computed: a root can be zero or infinite, and surplus
/// roots are not removed.
pub(crate) struct EspiraRoots<T: Scalar> {
    max_terms: usize,
    method: RootMethod,
    /// $[L(0), L(1)]$ or what it is reduced to, column-major. Before the
    /// reduction it is $[L(0), g]$.
    pencil: Vec<T>,
    /// The factorization of $[L(0), g]$ and its factor $[R, r]$, column-major.
    qr: UpdatedQr<T>,
    factor: Vec<T>,
    /// The singular value decomposition of $[L(0), L(1)]$.
    joint_svd: SvdWorkspace<T>,
    /// That of the upper half of its dominant right singular vectors, which
    /// are used together with it.
    upper_svd: SvdWorkspace<T>,
    /// The matrix whose eigenvalues are the roots, column-major.
    matrix: Vec<T>,
    eigenvalues: EigenvalueWorkspace<T>,
    roots: Vec<ComplexOf<T>>,
}

impl<T: Scalar> EspiraRoots<T> {
    /// The kernel for the selections for at most `max_terms` Prony roots, which
    /// computes the roots by `method`. Nothing is allocated.
    pub(crate) fn new(max_terms: usize, method: RootMethod) -> Self {
        Self {
            max_terms,
            method,
            pencil: Vec::new(),
            qr: UpdatedQr::new(),
            factor: Vec::new(),
            joint_svd: SvdWorkspace::new(),
            upper_svd: SvdWorkspace::new(),
            matrix: Vec::new(),
            eigenvalues: EigenvalueWorkspace::new(),
            roots: Vec::new(),
        }
    }

    /// The large buffers for `n_samples` samples and the most support points of
    /// a selection for at most `max_terms` Prony roots, numbers that are
    /// [accepted](SupportPoints::accepts). Nothing is allocated.
    pub(crate) fn storage(n_samples: usize, max_terms: usize, method: RootMethod) -> Storage {
        let points = SupportPoints::<T>::most_points(max_terms);
        // The matrix whose eigenvalues are the roots, the eigenvalues and the
        // roots, which grow. The vectors count next to small matrices.
        let eigenvalues = EigenvalueWorkspace::<T>::storage(points)
            .growing_matrix::<T>(points, points)
            .vectors::<ComplexOf<T>>(4, points);
        match method {
            // The unit roots and their matrix.
            RootMethod::Poles => eigenvalues
                .vectors::<ComplexOf<T>>(1, points)
                .matrices::<T>(1, points, points),
            RootMethod::LoewnerPencil(method) => {
                eigenvalues.and(Self::pencil_storage(n_samples, points, method))
            }
        }
    }

    /// The part of [`storage`](Self::storage) for the pencil, its reduction and
    /// the singular value decompositions, for at most `points` support points.
    fn pencil_storage(n_samples: usize, points: usize, method: PencilMethod) -> Storage {
        let cols = points.saturating_mul(2);
        let upper_svd = SvdWorkspace::<T>::storage(points, points, SingularVectors::ThinBoth);
        let reduced = points.min(method.most_reduced_points::<T>(n_samples));
        let size = reduced + 1;
        let storage = if reduced == 0 {
            upper_svd
        } else {
            upper_svd
                .and(UpdatedQr::<T>::storage(n_samples, size))
                .growing_matrix::<T>(size, size)
        };
        // The pencil and its decomposition; the largest is a full one if there
        // is any.
        if reduced < points {
            storage
                .growing_matrix::<T>(n_samples, cols)
                .and(SvdWorkspace::<T>::storage(
                    n_samples,
                    cols,
                    SingularVectors::Right,
                ))
        } else {
            // With the vector g; the reduced pencil is not larger.
            storage
                .growing_matrix::<T>(n_samples, size)
                .and(SvdWorkspace::<T>::storage(
                    size,
                    cols,
                    SingularVectors::Right,
                ))
        }
    }

    /// The Prony roots from the support points of `selection`, at most as many
    /// as the maximum number of terms, which has to be that of the selection.
    ///
    /// # Errors
    ///
    /// At the stage [`Stage::PronyRoots`], [`Error::NoConvergence`] when the
    /// eigenvalue solve or a singular value decomposition fails and
    /// [`Error::NumericalBreakdown`] when the matrix of one of them, as the
    /// Loewner matrices, or its result is not finite.
    pub(crate) fn compute(
        &mut self,
        selection: &Selection<'_, T>,
    ) -> Result<&[ComplexOf<T>], Error> {
        match self.method {
            RootMethod::Poles => self.poles_of_the_approximant(selection),
            RootMethod::LoewnerPencil(method) => {
                self.roots_of_the_loewner_pencil(selection.loewner, method)
            }
        }
    }

    /// The Prony roots of ESPIRA-I: the poles of the approximant of
    /// `selection`, one less than support points.
    ///
    /// When the selection took the weights of sum zero there are two less.
    /// An infinite root can come from two sources, which are treated
    /// differently:
    ///
    /// - The selection imposed $\sum_k w_k = 0$. The approximant is one of the
    ///   smaller degree then, and the infinite eigenvalue belongs to the
    ///   pencil and not to it. It is no root and is left out by construction,
    ///   whatever rounding makes of the sum.
    /// - The sum, or for weights of sum zero the next moment
    ///   $\sum_k x_k w_k$, happens to vanish without having been imposed. The
    ///   approximant has an infinite pole then, which is returned as a root;
    ///   the rule for the growth drops it later.
    ///
    /// # Errors
    ///
    /// At the stage [`Stage::PronyRoots`], [`Error::NoConvergence`] when the
    /// eigenvalue solve fails and [`Error::NumericalBreakdown`] when its matrix
    /// or an eigenvalue is not finite. The infinite root of the second source
    /// is not an error: it is no result of the eigenvalue solve.
    fn poles_of_the_approximant(
        &mut self,
        selection: &Selection<'_, T>,
    ) -> Result<&[ComplexOf<T>], Error> {
        let loewner = selection.loewner;
        let points = loewner.points();
        let unit_roots: Vec<_> = points.iter().map(|&k| loewner.unit_root(k)).collect();
        self.poles(
            loewner.basis(),
            points,
            &unit_roots,
            &selection.coordinates,
            selection.zero_sum,
        )
    }

    /// The zeros of $\sum_k w_k / (z - x_k)$ for the support points `points`,
    /// their `unit_roots` $x_k$ and the `coordinates` of the weights in
    /// `basis`.
    fn poles(
        &mut self,
        basis: RealBasis<T>,
        points: &[usize],
        unit_roots: &[ComplexOf<T>],
        coordinates: &[T],
        zero_sum: bool,
    ) -> Result<&[ComplexOf<T>], Error> {
        self.roots.clear();
        if !coordinates.iter().all(|w| w.is_finite()) {
            return Err(BREAKDOWN);
        }
        let size = points.len();
        let mut w = coordinates.to_vec();
        // The matrix D and the vector e in the basis.
        let mut d = basis.diagonal(points, unit_roots);
        let mut e: Vec<T> = basis
            .sum_of_the_weights(points)
            .into_iter()
            .map(|x| T::from_real(real_of::<T>(x)))
            .collect();

        // Step j turns the basis such that its vector j is the direction of
        // (D^*)^j e orthogonal to the vectors before it. The first j
        // components of w are zero, or taken as zero, and have given an
        // infinite eigenvalue each; what is left is a problem of the order
        // `size - 1 - j`.
        for j in 0..size.saturating_sub(1) {
            let at = |i: usize, k: usize| i + k * size;
            change_basis(&Reflector::new(&e, j), &mut d, &mut w);
            if j > 0 || !zero_sum {
                change_basis(&Reflector::new(&w, j + 1), &mut d, &mut w);
                // A component below the normal numbers counts as zero. The
                // quotient by any other is at most 1 / MIN_POSITIVE, a quarter
                // of the largest number, so nothing overflows.
                if w[j].abs() >= Real::<T>::min_positive_value() {
                    // The first row belongs to the vector that is orthogonal
                    // to w in the span of the basis vectors j and j + 1,
                    // divided by the component of w along vector j.
                    let order = size - 1 - j;
                    let ratio = Field::div(w[j + 1], w[j]);
                    self.matrix.clear();
                    for k in j + 1..size {
                        self.matrix
                            .extend_from_slice(&d[at(j + 1, k)..at(0, k + 1)]);
                        let first = self.matrix.len() - order;
                        self.matrix[first] -= ratio * d[at(j, k)];
                    }
                    balance_first_row(&mut self.matrix, order);
                    self.append_eigenvalues(order)?;
                    break;
                }
                self.roots.push(<ComplexOf<T> as Field>::from_re_im(
                    Real::<T>::infinity(),
                    Real::<T>::zero(),
                ));
            }
            for (k, e) in e.iter_mut().enumerate() {
                *e = d[at(j, k)].conj();
            }
        }
        Ok(&self.roots)
    }

    /// The Prony roots of ESPIRA-II: the eigenvalues of the matrix pencil of
    /// the Loewner matrices `loewner`. The singular value decomposition of the
    /// pencil is computed by `method`.
    ///
    /// There are as many as singular values of $[L(0), L(1)]$ of at least
    /// $2 m u$ times the largest, for $m$ support points and the machine
    /// epsilon $u$, but at most $m - 1$ and at most the
    /// maximum number of terms.
    ///
    /// # Errors
    ///
    /// As [`poles_of_the_approximant`](Self::poles_of_the_approximant), and
    /// the same two for the singular value decompositions: when one fails, and
    /// when its matrix, as the Loewner matrices, or its result is not finite.
    fn roots_of_the_loewner_pencil(
        &mut self,
        loewner: &LoewnerMatrices<T>,
        method: PencilMethod,
    ) -> Result<&[ComplexOf<T>], Error> {
        let most = loewner.points().len().saturating_sub(1);
        self.pencil_roots(loewner, method, most.min(self.max_terms))
    }

    /// [`roots_of_the_loewner_pencil`](Self::roots_of_the_loewner_pencil)
    /// with at most `most` roots.
    fn pencil_roots(
        &mut self,
        loewner: &LoewnerMatrices<T>,
        method: PencilMethod,
        most: usize,
    ) -> Result<&[ComplexOf<T>], Error> {
        self.roots.clear();
        if most == 0 {
            return Ok(&self.roots);
        }
        let points = loewner.points().len();
        self.form_pencil(loewner, method);
        let cols = 2 * points;
        let rows = self.pencil.len() / cols;
        let joint = MatRef::from_column_major_slice(&self.pencil, rows, cols);
        let joint_svd = self
            .joint_svd
            .compute(joint, SingularVectors::Right, Stage::PronyRoots)?;
        let rank = numerical_rank::<T>(joint_svd.values, cols).min(most);
        if rank == 0 {
            return Ok(&self.roots);
        }

        // The pseudoinverse of the upper half of the singular vectors comes
        // from another singular value decomposition: the normal equations
        // would square its condition. Singular values that are zero up to
        // rounding errors are left out, as usual.
        let (upper, lower) = joint_svd.v.get(.., ..rank).split_at_row(points);
        let upper_svd =
            self.upper_svd
                .compute(upper, SingularVectors::ThinBoth, Stage::PronyRoots)?;
        let kept = numerical_rank::<T>(upper_svd.values, points);
        let zero = T::zero_impl();
        self.matrix.clear();
        for k in 0..rank {
            // Column k of the product of the pseudoinverse and the lower half.
            let start = self.matrix.len();
            self.matrix.resize(start + rank, zero);
            for (i, &value) in upper_svd.values[..kept].iter().enumerate() {
                let mut product = zero;
                for l in 0..points {
                    product += upper_svd.u[(l, i)].conj() * lower[(l, k)];
                }
                let product = product.div_real(value);
                for (entry, &q) in self.matrix[start..]
                    .iter_mut()
                    .zip(upper_svd.v.col(i).iter())
                {
                    *entry += q * product;
                }
            }
        }
        // The eigenvalues of the conjugate are the roots.
        for entry in &mut self.matrix {
            *entry = entry.conj();
        }
        self.append_eigenvalues(rank)?;
        Ok(&self.roots)
    }

    /// Makes `pencil` the pencil $[L(0), L(1)]$ for the support points of
    /// `loewner`, of which there is at least one, or the
    /// [reduced](self#the-reduced-pencil) one.
    fn form_pencil(&mut self, loewner: &LoewnerMatrices<T>, method: PencilMethod) {
        let points = loewner.points().len();
        self.pencil.clear();
        loewner.append(LoewnerValues::G, &mut self.pencil);
        if points > method.most_reduced_points::<T>(loewner.n_samples()) {
            loewner.append(LoewnerValues::Dft, &mut self.pencil);
            return;
        }

        loewner.append_g(&mut self.pencil);
        let size = points + 1;
        let rows = self.pencil.len() / size;
        self.qr.start(rows);
        for column in self.pencil.chunks_exact(rows) {
            self.qr.append(column.iter().copied().enumerate());
        }
        self.qr.write_r(&mut self.factor);
        let (r, last) = self.factor.split_at(points * size);
        self.pencil.clear();
        self.pencil.extend_from_slice(r);
        loewner.basis().append_shifted(
            loewner.points(),
            |k| loewner.unit_root(k),
            r,
            last,
            &mut self.pencil,
        );
    }

    /// Appends the eigenvalues of `matrix`, which has the order `order`, to
    /// the roots.
    fn append_eigenvalues(&mut self, order: usize) -> Result<(), Error> {
        let matrix = MatRef::from_column_major_slice(&self.matrix, order, order);
        let eigenvalues = self.eigenvalues.compute(matrix, Stage::PronyRoots)?;
        self.roots.extend(
            eigenvalues
                .iter()
                .map(|z| <ComplexOf<T> as Field>::from_re_im(z.re, z.im)),
        );
        Ok(())
    }
}

/// The number of `values`, singular values in descending order, that are
/// positive and at least `size` times the machine epsilon times the largest.
fn numerical_rank<T: Scalar>(values: &[Real<T>], size: usize) -> usize {
    let zero = Real::<T>::zero();
    let largest = values.first().copied().unwrap_or(zero);
    let bound = real_of::<T>(size as f64) * <Real<T> as Float>::epsilon() * largest;
    values
        .iter()
        .take_while(|&&value| value > zero && value >= bound)
        .count()
}

/// Changes the basis of `matrix`, column-major, and of `x` by `reflector`.
fn change_basis<T: Scalar>(reflector: &Reflector<T>, matrix: &mut [T], x: &mut [T]) {
    reflector.apply_on_the_left(x);
    reflector.apply_on_the_left(matrix);
    reflector.apply_on_the_right(matrix, x.len());
}

/// Scales the first row of `matrix`, column-major of the order `order`, and
/// its first column by the inverse, such that both have the same norm without
/// the diagonal entry. The eigenvalues stay the same.
///
/// The first row is large when the sum it is divided by is small. The
/// eigenvalue solver, which does not balance a matrix, would have rounding
/// errors in proportion to it in all eigenvalues.
fn balance_first_row<T: Scalar>(matrix: &mut [T], order: usize) {
    let (mut row, mut column) = (Real::<T>::zero(), Real::<T>::zero());
    for k in 1..order {
        row = Float::hypot(row, matrix[k * order].abs());
        column = Float::hypot(column, matrix[k].abs());
    }
    // The quotient of the norms can underflow.
    let scale = Float::sqrt(column) / Float::sqrt(row);
    if !Float::is_normal(scale) {
        return;
    }
    for k in 1..order {
        matrix[k * order] = matrix[k * order].mul_real(scale);
        matrix[k] = matrix[k].div_real(scale);
    }
}

#[cfg(test)]
mod tests {
    use faer::Mat;
    use num_complex::Complex;

    use super::*;
    use crate::allocations;
    use crate::approximant_weights::SelectionMethod;
    use crate::test_support::{
        C64, Random, TestScalar, assert_within, in_all_scalars, noise, samples_of_functions,
        samples_of_trial, unit_root, unit_root_difference,
    };

    const PENCIL_METHODS: [PencilMethod; 2] = [PencilMethod::Full, PencilMethod::Reduced];
    const ROOT_METHODS: [RootMethod; 3] = [
        RootMethod::Poles,
        RootMethod::LoewnerPencil(PencilMethod::Full),
        RootMethod::LoewnerPencil(PencilMethod::Reduced),
    ];

    // The tolerances, in units of the machine epsilon, are about four times the
    // largest value measured on arm64 over the four scalars, with input moved
    // by one unit in the last place among it. `cargo test espira_roots --
    // --nocapture` prints the values.

    /// The poles, relative to their condition; measured 13.4. `gevd_cplx` of
    /// faer has the same error in that case, and all values are below 6.7 but
    /// for it.
    const POLES_TOLERANCE: f64 = 54.0;
    /// The roots of the pencil, relative to their condition; measured 2.8.
    const PENCIL_TOLERANCE: f64 = 11.0;
    /// The roots of exact sums of few samples, relative to the condition of the
    /// pencil for ESPIRA-I as well as for the full and the reduced pencil;
    /// measured 3.5, by ESPIRA-I. Both pencils stay below 2.5.
    const FEW_SAMPLES_TOLERANCE: f64 = 14.0;
    /// The root of constant samples; measured 6.1.
    const CONSTANT_TOLERANCE: f64 = 24.0;
    /// The poles for a tiny sum of the weights; measured 8.0.
    const TINY_SUM_TOLERANCE: f64 = 32.0;

    /// Takes the element of `found` nearest to `expected` out of it.
    fn take_nearest(found: &mut Vec<C64>, expected: C64) -> C64 {
        let distance = |z: &C64| {
            let distance = (z - expected).norm();
            if distance.is_nan() {
                f64::INFINITY
            } else {
                distance
            }
        };
        let nearest = (0..found.len())
            .min_by(|&i, &j| distance(&found[i]).total_cmp(&distance(&found[j])))
            .expect("a root is left");
        found.swap_remove(nearest)
    }

    /// Checks that the roots are real or in exact conjugate pairs.
    fn assert_symmetric(roots: &[C64], what: &str) {
        let mut upper: Vec<_> = roots.iter().filter(|z| z.im > 0.0).collect();
        let mut lower: Vec<_> = roots.iter().filter(|z| z.im < 0.0).collect();
        for part in [&mut upper, &mut lower] {
            part.sort_by(|a, b| (a.re, a.im.abs()).partial_cmp(&(b.re, b.im.abs())).unwrap());
        }
        let partners =
            upper.len() == lower.len() && upper.iter().zip(&lower).all(|(a, b)| a.conj() == **b);
        assert!(partners, "{what}: {roots:?}");
    }

    /// `count` roots with moduli from 0.8 to 1 and well separated arguments:
    /// for a real scalar conjugate pairs and, for an odd `count`, one real
    /// root, for a complex one without any symmetry.
    fn separated_roots<T: TestScalar>(count: usize, random: &mut Random) -> Vec<C64> {
        let real = T::IS_REAL && count % 2 == 1;
        let (places, sector) = if T::IS_REAL {
            (count / 2, std::f64::consts::PI)
        } else {
            (count, std::f64::consts::TAU)
        };
        let mut roots = vec![];
        if real {
            roots.push(C64::from(
                (0.9 + 0.1 * random.real()).copysign(random.real()),
            ));
        }
        for place in 0..places {
            let argument = sector * (place as f64 + 0.5 + 0.3 * random.real()) / places as f64;
            let z = C64::from_polar(0.9 + 0.1 * random.real(), argument);
            roots.push(z);
            if T::IS_REAL {
                roots.push(z.conj());
            }
        }
        roots
    }

    /// The roots of unity and the weights, of the norm one, of the rational function
    /// with the zeros `poles` and the support points `points`: the partial
    /// fractions of $\prod_j (z - p_j) / \prod_k (z - x_k)$. The sum of the
    /// weights is zero when there are at least two poles less than points.
    fn weights_with_poles(n: usize, points: &[usize], poles: &[C64]) -> (Vec<C64>, Vec<C64>) {
        let unit_roots: Vec<_> = points.iter().map(|&k| unit_root(n, k)).collect();
        let mut weights: Vec<C64> = points
            .iter()
            .zip(&unit_roots)
            .map(|(&l, x)| {
                let numerator: C64 = poles.iter().map(|p| x - p).product();
                let others = points.iter().filter(|&&k| k != l);
                let denominator: C64 = others.map(|&k| unit_root_difference(n, l, k)).product();
                numerator / denominator
            })
            .collect();
        let norm = weights.iter().map(|w| w.norm_sqr()).sum::<f64>().sqrt();
        for w in &mut weights {
            *w /= norm;
        }
        (unit_roots, weights)
    }

    /// The condition of the pole `p` for changes of the matrices of the
    /// generalized eigenvalue problem, taken next to `p`, which can be a
    /// support point.
    fn condition(unit_roots: &[C64], weights: &[C64], p: C64) -> f64 {
        let p = p + C64::new(3e-7, 1e-7);
        let (mut y, mut x, mut slope) = (0.0, 0.0, C64::ZERO);
        for (x_k, w) in unit_roots.iter().zip(weights) {
            let d = p - x_k;
            y += (w / d).norm_sqr();
            x += d.norm_sqr().recip();
            slope += w / d / d;
        }
        (x * y).sqrt() / slope.norm() * (1.0 + p.norm())
    }

    /// The roots of unity and the weights as the kernel takes them: with the weights
    /// in the real basis for a real scalar, where one that is not real is
    /// followed by its conjugate.
    fn input_of_the_kernel<T: TestScalar>(
        unit_roots: &[C64],
        weights: &[C64],
    ) -> (Vec<ComplexOf<T>>, Vec<T>)
    where
        ComplexOf<T>: TestScalar,
    {
        let mut coordinates = vec![];
        let mut at = 0;
        while at < unit_roots.len() {
            let w = weights[at];
            if T::IS_REAL && unit_roots[at].im.abs() > 1e-10 {
                assert!((unit_roots[at].conj() - unit_roots[at + 1]).norm() < 1e-10);
                let root = std::f64::consts::SQRT_2;
                coordinates.push(T::from_parts(root * w.re, 0.0));
                coordinates.push(T::from_parts(root * w.im, 0.0));
                at += 2;
            } else {
                coordinates.push(T::from_c64(w));
                at += 1;
            }
        }
        let unit_roots = unit_roots.iter().map(|x| {
            // The unit roots 1 and -1 of a selection are exact.
            let im = if x.im.abs() < 1e-10 { 0.0 } else { x.im };
            <ComplexOf<T> as TestScalar>::from_parts(x.re, im)
        });
        (unit_roots.collect(), coordinates)
    }

    /// `count` support points closed under `k -> n - k`, a partner right after
    /// the point it belongs to.
    fn random_points(n: usize, count: usize, random: &mut Random) -> Vec<usize> {
        let coin = random.real() < 0.0;
        let mut points = match (n % 2, count % 2) {
            (_, 0) if n % 2 == 1 || coin => vec![],
            (_, 0) => vec![0, n / 2],
            (0, _) if coin => vec![n / 2],
            _ => vec![0],
        };
        while points.len() < count {
            let k = 1 + (random.next_state() >> 33) as usize % ((n - 1) / 2);
            if !points.contains(&k) {
                points.extend([k, n - k]);
            }
        }
        points
    }

    fn the_poles_of_a_rational_function_are_found<T: TestScalar>()
    where
        ComplexOf<T>: TestScalar,
    {
        let mut random = Random(130);
        let mut kernel = EspiraRoots::<T>::new(8, RootMethod::Poles);
        let mut worst = 0.0f64;
        for trial in 0..2000 {
            let n = [16, 17, 64, 1024][trial % 4];
            let count = 2 + trial / 4 % 7;
            // A function with as many poles as weights allow has one less than
            // support points. Each one less is an infinite eigenvalue, of
            // which `zero_sum` leaves out one. The last case has a pole far
            // away, which must not spoil the others.
            let cases = [
                (0, false, false),
                (1, true, false),
                (1, false, false),
                (2, true, false),
                (0, false, true),
            ];
            for (poles_less, zero_sum, far) in cases {
                if count < 1 + poles_less {
                    continue;
                }
                let points = random_points(n, count, &mut random);
                let degree = count - 1 - poles_less;
                let mut poles = separated_roots::<T>(degree - far as usize, &mut random);
                if far {
                    let modulus = 10f64.powi(1 + (trial / 28 % 15) as i32);
                    poles.push(C64::from(modulus.copysign(random.real())));
                }
                let (unit_roots, weights) = weights_with_poles(n, &points, &poles);
                let (x, w) = input_of_the_kernel::<T>(&unit_roots, &weights);
                for step in 0..3 {
                    let w = samples_of_trial(step, &w, &mut random);

                    let found = kernel
                        .poles(RealBasis::new(n), &points, &x, &w, zero_sum)
                        .unwrap();

                    let mut found: Vec<_> = found.iter().map(|z| z.to_c64()).collect();
                    assert_eq!(found.len(), count - 1 - zero_sum as usize);
                    if T::IS_REAL {
                        assert_symmetric(&found, "poles");
                    }
                    for &p in poles.iter().filter(|p| p.norm() < 2.0) {
                        let error = (take_nearest(&mut found, p) - p).norm();
                        let condition = condition(&unit_roots, &weights, p);
                        worst = worst.max(error / condition / T::EPSILON);
                    }
                }
            }
        }
        assert_within::<T>("poles", worst, POLES_TOLERANCE);
    }

    #[test]
    fn the_poles_of_a_rational_function_are_found_in_all_scalars() {
        the_poles_of_a_rational_function_are_found::<f32>();
        the_poles_of_a_rational_function_are_found::<Complex<f32>>();
        the_poles_of_a_rational_function_are_found::<f64>();
        the_poles_of_a_rational_function_are_found::<C64>();
    }

    /// The condition of the root `z` number `j` of the pencil for changes of
    /// $[L(0), L(1)]$ relative to its norm. $L(0)$ is $-A C B$, with the
    /// diagonal matrix $C$ of `residues` and the Cauchy matrices $A$ and $B$ of
    /// the roots and the DFT frequencies in the rows and in the columns, and
    /// $L(1)$ the same with $z_j$ times the residues.
    fn condition_of_the_pencil(
        n: usize,
        points: &[usize],
        roots: &[C64],
        residues: &[C64],
        j: usize,
    ) -> f64 {
        let cauchy = |frequencies: &[usize]| {
            Mat::from_fn(frequencies.len(), roots.len(), |i, j| {
                (unit_root(n, frequencies[i]) - roots[j]).inv()
            })
        };
        let rows: Vec<_> = (0..n).filter(|l| !points.contains(l)).collect();
        let (a, b) = (cauchy(&rows), cauchy(points));
        let norm = |scale: &dyn Fn(usize) -> C64| {
            let scaled = Mat::from_fn(rows.len(), roots.len(), |i, j| a[(i, j)] * scale(j));
            (scaled * b.transpose()).norm_l2()
        };
        let size = norm(&|j| residues[j]).hypot(norm(&|j| residues[j] * roots[j]));
        let row = |m: &Mat<C64>| m.thin_svd().unwrap().pseudoinverse().row(j).norm_l2();
        row(&a) * row(&b) * size / residues[j].norm() * (1.0 + roots[j].norm())
    }

    fn the_pencil_gives_the_roots_of_an_exact_sum<T: TestScalar>()
    where
        ComplexOf<T>: TestScalar,
    {
        let mut random = Random(114);
        let mut kernels = PENCIL_METHODS.map(|method| {
            (
                method,
                EspiraRoots::<T>::new(5, RootMethod::LoewnerPencil(method)),
            )
        });
        let mut worst = [[0.0f64; 2]; 2];
        for trial in 0..800 {
            let n = [16, 17, 64, 101][trial % 4];
            let terms = 1 + trial / 4 % 5;
            for more_points in 0..=2 {
                let roots = separated_roots::<T>(terms, &mut random);
                // Real weights are those of real samples as well.
                let weights: Vec<_> = roots.iter().map(|z| 1.0 + 0.5 * z.re).collect();
                let samples: Vec<T> = (0..n)
                    .map(|k| {
                        let terms = roots.iter().zip(&weights);
                        T::from_c64(terms.map(|(z, w)| z.powu(k as u32) * w).sum())
                    })
                    .collect();
                let points = random_points(n, terms + more_points, &mut random);
                let chosen: Vec<_> = points
                    .iter()
                    .copied()
                    .filter(|&k| !T::IS_REAL || 2 * k <= n)
                    .collect();
                let residues: Vec<_> = roots
                    .iter()
                    .zip(&weights)
                    .map(|(z, w)| w * (1.0 - z.powu(n as u32)))
                    .collect();
                for step in 0..3 {
                    let samples = samples_of_trial(step, &samples, &mut random);
                    let loewner = loewner_with_points(&samples, &chosen);
                    assert_eq!(loewner.points(), points);

                    // The solver never asks for as many roots as points.
                    let found = kernels.each_mut().map(|(method, kernel)| {
                        let found = kernel.pencil_roots(&loewner, *method, terms).unwrap();
                        found.iter().map(|z| z.to_c64()).collect::<Vec<_>>()
                    });

                    for (mut found, worst) in found.into_iter().zip(&mut worst) {
                        assert_eq!(found.len(), terms);
                        if T::IS_REAL {
                            assert_symmetric(&found, "pencil");
                        }
                        for (j, &z) in roots.iter().enumerate() {
                            let error = (take_nearest(&mut found, z) - z).norm();
                            let condition =
                                condition_of_the_pencil(n, &points, &roots, &residues, j);
                            let worst = &mut worst[(more_points > 0) as usize];
                            *worst = worst.max(error / condition / T::EPSILON);
                        }
                    }
                }
            }
        }
        for (method, worst) in PENCIL_METHODS.into_iter().zip(worst) {
            let what = |points| format!("{method:?} pencil, {points}");
            assert_within::<T>(&what("m = M"), worst[0], PENCIL_TOLERANCE);
            assert_within::<T>(&what("m > M"), worst[1], PENCIL_TOLERANCE);
        }
    }

    #[test]
    fn the_pencil_gives_the_roots_of_an_exact_sum_in_all_scalars() {
        the_pencil_gives_the_roots_of_an_exact_sum::<f32>();
        the_pencil_gives_the_roots_of_an_exact_sum::<Complex<f32>>();
        the_pencil_gives_the_roots_of_an_exact_sum::<f64>();
        the_pencil_gives_the_roots_of_an_exact_sum::<C64>();
    }

    /// The roots of unity 1, i and -i with the weights 0, i and -i, up to a factor,
    /// have the function 1 / (z^2 + 1): one pole at the root of unity with the weight
    /// zero, and an infinite one. The matrix `Q^* P` of the generalized
    /// eigenvalue problem is exactly singular.
    fn a_sum_of_the_weights_of_exactly_zero_gives_an_infinite_root<T: TestScalar>()
    where
        ComplexOf<T>: TestScalar,
    {
        let unit_roots = [C64::ONE, C64::I, -C64::I].map(<ComplexOf<T> as TestScalar>::from_c64);
        let coordinates = if T::IS_REAL {
            [C64::ZERO, C64::ZERO, C64::ONE]
        } else {
            [C64::ZERO, C64::I, -C64::I]
        };
        let coordinates = coordinates.map(T::from_c64);
        let mut kernel = EspiraRoots::<T>::new(2, RootMethod::Poles);
        for zero_sum in [false, true] {
            let roots = kernel
                .poles(
                    RealBasis::new(4),
                    &[0, 1, 3],
                    &unit_roots,
                    &coordinates,
                    zero_sum,
                )
                .unwrap();

            let roots: Vec<_> = roots.iter().map(|z| z.to_c64()).collect();
            let (infinite, finite) = roots.split_at(!zero_sum as usize);
            assert!(infinite.iter().all(|z| *z == C64::from(f64::INFINITY)));
            assert_eq!(finite.len(), 1);
            let error = (finite[0] - 1.0).norm();
            assert!(error <= CONSTANT_TOLERANCE * T::EPSILON, "{roots:?}");
        }
    }

    #[test]
    fn a_sum_of_the_weights_of_exactly_zero_gives_an_infinite_root_in_all_scalars() {
        a_sum_of_the_weights_of_exactly_zero_gives_an_infinite_root::<f32>();
        a_sum_of_the_weights_of_exactly_zero_gives_an_infinite_root::<Complex<f32>>();
        a_sum_of_the_weights_of_exactly_zero_gives_an_infinite_root::<f64>();
        a_sum_of_the_weights_of_exactly_zero_gives_an_infinite_root::<C64>();
    }

    #[test]
    fn weights_that_are_not_finite_are_an_error() {
        let unit_roots = [C64::ONE, C64::I, -C64::I];
        for zero_sum in [false, true] {
            let mut kernel = EspiraRoots::<f64>::new(2, RootMethod::Poles);
            let result = kernel.poles(
                RealBasis::new(4),
                &[0, 1, 3],
                &unit_roots,
                &[0.5, f64::NAN, 1.0],
                zero_sum,
            );
            assert_eq!(result, Err(BREAKDOWN));
        }
    }

    /// The values of the DFT are finite here, and the Loewner matrices
    /// overflow.
    #[test]
    fn a_loewner_matrix_that_is_not_finite_is_an_error() {
        let samples: Vec<f32> = (0..64).map(|k| 3e36 * (k as f32).cos()).collect();
        let loewner = loewner_with_points(&samples, &[9, 11, 13]);
        for method in PENCIL_METHODS {
            let mut kernel = EspiraRoots::new(10, RootMethod::LoewnerPencil(method));
            let result = kernel.roots_of_the_loewner_pencil(&loewner, method);
            assert_eq!(result, Err(BREAKDOWN), "{method:?}");
        }
    }

    #[test]
    fn a_selection_without_support_points_has_no_roots() {
        let mut support = SupportPoints::<f64>::new(8, 2, SelectionMethod::Plain);
        let selection = support.select(&[0.0; 8], 1e-10).unwrap();
        for method in ROOT_METHODS {
            let mut kernel = EspiraRoots::new(2, method);
            // The roots of a computation before are dropped.
            kernel
                .poles(
                    RealBasis::new(2),
                    &[0, 1],
                    &[C64::ONE, -C64::ONE],
                    &[0.6, 0.8],
                    false,
                )
                .unwrap();

            assert!(kernel.compute(&selection).unwrap().is_empty(), "{method:?}");
        }
    }

    /// The Loewner matrices of `samples` with the support points `chosen` and
    /// their partners.
    fn loewner_with_points<T: Scalar>(samples: &[T], chosen: &[usize]) -> LoewnerMatrices<T> {
        let mut loewner = LoewnerMatrices::new(samples.len());
        loewner.start(samples).unwrap();
        for &k in chosen {
            loewner.add(k);
        }
        loewner
    }

    /// The roots of ESPIRA-I and of ESPIRA-II, with the full pencil and the
    /// reduced one, after a selection, by a kernel for each of
    /// [`ROOT_METHODS`].
    fn roots_of_all_methods<T: TestScalar>(
        kernels: &mut [EspiraRoots<T>; 3],
        selection: &Selection<'_, T>,
    ) -> [Vec<C64>; 3]
    where
        ComplexOf<T>: TestScalar,
    {
        kernels.each_mut().map(|kernel| {
            let roots = kernel.compute(selection).unwrap();
            roots.iter().map(|z| z.to_c64()).collect()
        })
    }

    /// The buffers of both decompositions and of the reduction are kept.
    fn a_repeated_computation_of_the_pencil_allocates_nothing<T: TestScalar>() {
        let mut random = Random(1480);
        let samples: Vec<T> = (0..24).map(|_| random.scalar()).collect();
        let mut support = SupportPoints::<T>::new(24, 6, SelectionMethod::Plain);
        let selection = support.select(&samples, T::real_from_f64(1e-4)).unwrap();
        for method in PENCIL_METHODS {
            let mut kernel = EspiraRoots::<T>::new(6, RootMethod::LoewnerPencil(method));
            let mut run = || {
                assert_eq!(kernel.compute(&selection).unwrap().len(), 6);
            };
            run();

            assert_eq!(allocations::count(run), 0, "{method:?}");
        }
    }

    #[test]
    fn a_repeated_computation_of_the_pencil_allocates_nothing_in_all_scalars() {
        a_repeated_computation_of_the_pencil_allocates_nothing::<f32>();
        a_repeated_computation_of_the_pencil_allocates_nothing::<Complex<f32>>();
        a_repeated_computation_of_the_pencil_allocates_nothing::<f64>();
        a_repeated_computation_of_the_pencil_allocates_nothing::<C64>();
    }

    /// The estimate against the bytes held in the first computation, for noise,
    /// which takes every support point there is room for: not below them, and not
    /// far above.
    fn the_storage_is_close_to_what_a_computation_allocates<T: TestScalar>(method: RootMethod) {
        let mut random = Random(1661);
        for (n, max_terms) in [
            (1000, 10),
            (1000, 47),
            (1000, 100),
            // Almost as many support points as the reduction serves for, and
            // more than that.
            (300, 98),
            (300, 120),
            (300, 149),
            (4096, 1),
            (4096, 30),
        ] {
            // The poles of so few support points take a few hundred bytes. The
            // estimate leaves out the small work arrays of `poles` and most of
            // the scratch memory of the eigenvalue solve, which has a least size
            // of its own; both are small next to the matrices of more points.
            if method == RootMethod::Poles && max_terms == 1 {
                continue;
            }
            let samples: Vec<T> = noise(&mut random, n);
            let mut support = SupportPoints::<T>::new(n, max_terms, SelectionMethod::Fast);
            let selection = support.select(&samples, T::real_from_f64(1e-4)).unwrap();
            let run = || {
                let mut kernel = EspiraRoots::<T>::new(max_terms, method);
                kernel.compute(&selection).unwrap();
            };
            // The library of the matrix products keeps a buffer of the size of
            // the cache for each thread, from the first large product on.
            run();
            let peak = allocations::peak_bytes(run);

            let counted = EspiraRoots::<T>::storage(n, max_terms, method);

            let ratio = counted.bytes().unwrap() as f64 / peak as f64;
            eprintln!("{}, {method:?}, {n}, {max_terms}: {ratio:.2}", T::TAG);
            // The buffers that grow count for up to three times what they need.
            // With a single term there is room for more support points than the
            // samples may take, which counts for much.
            let bound = if max_terms == 1 { 6.0 } else { 4.0 };
            assert!(
                (1.0..bound).contains(&ratio),
                "{}, {method:?}, {n}, {max_terms}: {ratio}",
                T::TAG
            );
        }
    }

    #[test]
    fn the_storage_is_close_to_what_a_computation_allocates_in_all_scalars() {
        for method in ROOT_METHODS {
            in_all_scalars!(the_storage_is_close_to_what_a_computation_allocates, method);
        }
    }

    /// The selection of noise takes as many support points as it may, for real
    /// samples also `max_terms + 2`.
    fn there_are_at_most_max_terms_roots<T: TestScalar>()
    where
        ComplexOf<T>: TestScalar,
    {
        let mut random = Random(1300);
        let mut two_more = 0;
        for n in [4, 5, 6, 7, 8, 9, 20, 21, 64] {
            for max_terms in [1, 2, 3, 4, 7, 9, 12] {
                if 2 * max_terms + 2 > n {
                    continue;
                }
                let mut support = SupportPoints::<T>::new(n, max_terms, SelectionMethod::Plain);
                let mut kernels =
                    ROOT_METHODS.map(|method| EspiraRoots::<T>::new(max_terms, method));
                for _ in 0..30 {
                    let samples: Vec<T> = (0..n).map(|_| random.scalar()).collect();
                    let selection = support.select(&samples, T::real_from_f64(1e-4)).unwrap();
                    let points = selection.loewner.points().len();
                    two_more += (points == max_terms + 2) as usize;

                    let [first, full, reduced] = roots_of_all_methods(&mut kernels, &selection);

                    assert_eq!(first.len(), points - 1 - selection.zero_sum as usize);
                    assert!(first.len() <= max_terms);
                    // Noise has the full rank.
                    assert_eq!(full.len(), max_terms.min(points - 1));
                    assert_eq!(reduced.len(), full.len());
                    if T::IS_REAL {
                        assert_symmetric(&first, "ESPIRA-I");
                        assert_symmetric(&full, "ESPIRA-II, full");
                        assert_symmetric(&reduced, "ESPIRA-II, reduced");
                    }
                }
            }
        }
        assert_eq!(two_more > 0, T::IS_REAL);
    }

    #[test]
    fn there_are_at_most_max_terms_roots_in_all_scalars() {
        there_are_at_most_max_terms_roots::<f32>();
        there_are_at_most_max_terms_roots::<Complex<f32>>();
        there_are_at_most_max_terms_roots::<f64>();
        there_are_at_most_max_terms_roots::<C64>();
    }

    /// Exact sums of as many terms as allowed, from 4 to 8 samples: every root
    /// is one of the sum, and none is the infinite eigenvalue that comes with
    /// weights of sum zero.
    fn few_samples_of_an_exact_sum_give_its_roots<T: TestScalar>()
    where
        ComplexOf<T>: TestScalar,
    {
        let mut random = Random(1301);
        let mut worst = [0.0f64; 3];
        let mut zero_sums = 0;
        for n in 4..=8 {
            for terms in 1..=(n - 2) / 2 {
                let mut support = SupportPoints::<T>::new(n, terms, SelectionMethod::Plain);
                let mut kernels = ROOT_METHODS.map(|method| EspiraRoots::<T>::new(terms, method));
                for _ in 0..200 {
                    let roots = separated_roots::<T>(terms, &mut random);
                    let exact: Vec<T> = (0..n)
                        .map(|k| T::from_c64(roots.iter().map(|z| z.powu(k as u32)).sum()))
                        .collect();
                    let residues: Vec<_> = roots.iter().map(|z| 1.0 - z.powu(n as u32)).collect();
                    for step in 0..3 {
                        let samples = samples_of_trial(step, &exact, &mut random);
                        let selection = support.select(&samples, T::real_from_f64(0.0)).unwrap();
                        zero_sums += selection.zero_sum as usize;

                        let found = roots_of_all_methods(&mut kernels, &selection);

                        for (mut found, worst) in found.into_iter().zip(&mut worst) {
                            let reached = (selection.approximant_error, selection.capped);
                            assert_eq!(found.len(), terms, "{n}: {reached:?}, {roots:?}");
                            for (j, &z) in roots.iter().enumerate() {
                                let error = (take_nearest(&mut found, z) - z).norm();
                                let points = selection.loewner.points();
                                let condition =
                                    condition_of_the_pencil(n, points, &roots, &residues, j);
                                *worst = worst.max(error / condition / T::EPSILON);
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(zero_sums > 0, T::IS_REAL);
        assert_within::<T>("few samples, ESPIRA-I", worst[0], FEW_SAMPLES_TOLERANCE);
        assert_within::<T>("few samples, full", worst[1], FEW_SAMPLES_TOLERANCE);
        assert_within::<T>("few samples, reduced", worst[2], FEW_SAMPLES_TOLERANCE);
    }

    #[test]
    fn few_samples_of_an_exact_sum_give_its_roots_in_all_scalars() {
        few_samples_of_an_exact_sum_give_its_roots::<f32>();
        few_samples_of_an_exact_sum_give_its_roots::<Complex<f32>>();
        few_samples_of_an_exact_sum_give_its_roots::<f64>();
        few_samples_of_an_exact_sum_give_its_roots::<C64>();
    }

    /// The root 1 of constant samples is the support point 0, whose weight
    /// vanishes. The other weights are arbitrary, and can add up to zero.
    fn constant_samples_have_the_root_one<T: TestScalar>()
    where
        ComplexOf<T>: TestScalar,
    {
        let mut random = Random(1302);
        let mut worst = [0.0f64; 3];
        for (n, max_terms) in [(4, 1), (5, 1), (8, 3), (64, 1), (64, 10), (65, 10)] {
            let exact = vec![T::one_impl(); n];
            let mut support = SupportPoints::<T>::new(n, max_terms, SelectionMethod::Plain);
            let mut kernels = ROOT_METHODS.map(|method| EspiraRoots::<T>::new(max_terms, method));
            for trial in 0..20 {
                let samples = samples_of_trial(trial, &exact, &mut random);
                let selection = support.select(&samples, T::real_from_f64(1e-4)).unwrap();

                let found = roots_of_all_methods(&mut kernels, &selection);

                assert_eq!(found[0].len(), 1);
                for (mut found, worst) in found.into_iter().zip(&mut worst) {
                    let error = (take_nearest(&mut found, C64::ONE) - 1.0).norm();
                    *worst = worst.max(error / T::EPSILON);
                }
            }
        }
        assert_within::<T>("constant samples, ESPIRA-I", worst[0], CONSTANT_TOLERANCE);
        assert_within::<T>("constant samples, full", worst[1], CONSTANT_TOLERANCE);
        assert_within::<T>("constant samples, reduced", worst[2], CONSTANT_TOLERANCE);
    }

    #[test]
    fn constant_samples_have_the_root_one_in_all_scalars() {
        constant_samples_have_the_root_one::<f32>();
        constant_samples_have_the_root_one::<Complex<f32>>();
        constant_samples_have_the_root_one::<f64>();
        constant_samples_have_the_root_one::<C64>();
    }

    /// Samples that no sum of so few terms gives exactly: the pencil has the
    /// full rank, and the number of support points bounds that of the roots.
    fn the_pencil_has_less_roots_than_support_points<T: TestScalar>()
    where
        ComplexOf<T>: TestScalar,
    {
        let samples: Vec<T> = (0..1024)
            .map(|k| T::from_parts(1.0 / (1.0 + k as f64 / 16.0), 0.0))
            .collect();
        let mut support = SupportPoints::<T>::new(1024, 30, SelectionMethod::Plain);
        let selection = support.select(&samples, T::real_from_f64(1e-2)).unwrap();
        let points = selection.loewner.points().len();
        assert!(!selection.capped && (2..=30).contains(&points));
        for method in PENCIL_METHODS {
            let mut kernel = EspiraRoots::<T>::new(30, RootMethod::LoewnerPencil(method));
            let roots = kernel
                .pencil_roots(selection.loewner, method, points)
                .unwrap();
            assert_eq!(roots.len(), points);

            let roots = kernel.compute(&selection).unwrap();

            assert_eq!(roots.len(), points - 1);
        }
    }

    #[test]
    fn the_pencil_has_less_roots_than_support_points_in_all_scalars() {
        the_pencil_has_less_roots_than_support_points::<f32>();
        the_pencil_has_less_roots_than_support_points::<Complex<f32>>();
        the_pencil_has_less_roots_than_support_points::<f64>();
        the_pencil_has_less_roots_than_support_points::<C64>();
    }

    /// The full and the reduced pencil for the same support points have the same
    /// number of roots and the same singular values. The limit, 64 machine
    /// epsilons of the largest singular value, is in issue #166 and not taken
    /// from a measurement.
    fn the_reduced_pencil_has_the_singular_values_of_the_full_one<T: TestScalar>()
    where
        ComplexOf<T>: TestScalar,
    {
        let mut random = Random(166);
        let mut svd = SvdWorkspace::<T>::new();
        let mut worst = 0.0f64;
        for (name, max_terms, exact) in samples_of_functions::<T>() {
            let n = exact.len();
            // No more support points than the reduction serves for.
            let most_reduced = PencilMethod::Reduced.most_reduced_points::<T>(n);
            let max_terms = max_terms.min(most_reduced - 2);
            let mut support = SupportPoints::<T>::new(n, max_terms, SelectionMethod::Fast);
            let mut kernels = PENCIL_METHODS
                .map(|method| EspiraRoots::<T>::new(max_terms, RootMethod::LoewnerPencil(method)));
            let mut worst_of_function = 0.0f64;
            for eps in [1e-2, 1e-4, 1e-8, 1e-12, 0.0] {
                for trial in 0..4 {
                    let samples = samples_of_trial(trial, &exact, &mut random);
                    let selection = support.select(&samples, T::real_from_f64(eps)).unwrap();
                    let points = selection.loewner.points().len();
                    assert!((2..=most_reduced).contains(&points));

                    let [full, reduced] = kernels.each_mut().map(|kernel| {
                        let roots = kernel.compute(&selection).unwrap().len();
                        let pencil = MatRef::from_column_major_slice(
                            &kernel.pencil,
                            kernel.pencil.len() / (2 * points),
                            2 * points,
                        );
                        // Not by `singular_values` of faer, which loses
                        // directions of an elongated matrix.
                        let svd = svd.compute(pencil, SingularVectors::Right, Stage::PronyRoots);
                        let values = svd.unwrap().values.iter().map(|&x| T::real_to_f64(x));
                        (roots, values.collect::<Vec<_>>())
                    });

                    // As many as rows, which shows the reduction.
                    assert_eq!(full.1.len(), 2 * points);
                    assert_eq!(reduced.1.len(), points + 1);
                    assert_eq!(full.0, reduced.0, "{name}, {eps}");
                    // The other singular values of the full pencil are zero.
                    let others = reduced.1.into_iter().chain(std::iter::repeat(0.0));
                    for (value, other) in full.1.iter().zip(others) {
                        let difference = (value - other).abs() / full.1[0] / T::EPSILON;
                        worst_of_function = worst_of_function.max(difference);
                    }
                }
            }
            eprintln!("{name}, {}: {worst_of_function:.2}", T::TAG);
            worst = worst.max(worst_of_function);
        }
        assert_within::<T>("singular values of the pencil", worst, 64.0);
    }

    #[test]
    fn the_reduced_pencil_has_the_singular_values_of_the_full_one_in_all_scalars() {
        in_all_scalars!(the_reduced_pencil_has_the_singular_values_of_the_full_one);
    }

    /// With less than three samples for a support point the pencil is not
    /// reduced.
    fn the_pencil_of_few_samples_is_not_reduced<T: TestScalar>() {
        let mut random = Random(1660);
        for (n, rows) in [(15, 6), (14, 9)] {
            let samples: Vec<T> = (0..n).map(|_| random.scalar()).collect();
            // Five support points: 0 and two pairs for real samples.
            let chosen: &[usize] = if T::IS_REAL {
                &[0, 1, 2]
            } else {
                &[0, 1, 2, 3, 4]
            };
            let loewner = loewner_with_points(&samples, chosen);
            assert_eq!(loewner.points().len(), 5);
            let method = PencilMethod::Reduced;
            let mut kernel = EspiraRoots::<T>::new(5, RootMethod::LoewnerPencil(method));

            kernel.form_pencil(&loewner, method);

            assert_eq!(kernel.pencil.len(), rows * 10, "{n}");
        }
    }

    #[test]
    fn the_pencil_of_few_samples_is_not_reduced_in_all_scalars() {
        in_all_scalars!(the_pencil_of_few_samples_is_not_reduced);
    }

    /// Weights whose sum is of the size of the smallest normal number, or
    /// zero, do not spoil the finite poles.
    ///
    /// The weight of $x_0 = 1$ is the sum. The other support points are two
    /// pairs $e^{\pm i \theta_j}$ with the weights $\mp i$, which cancel
    /// exactly:
    /// $\sum_j 2 \sin \theta_j / (z^2 - 2 z \cos \theta_j + 1)$ has the
    /// zeros $e^{\pm i \varphi}$ with
    /// $\cos \varphi = (s_1 c_2 + s_2 c_1) / (s_1 + s_2)$.
    fn a_tiny_sum_of_the_weights_does_not_spoil_the_poles<T: TestScalar>()
    where
        ComplexOf<T>: TestScalar,
    {
        let (first, second) = (unit_root(16, 3), unit_root(16, 6));
        let cosine = (first.im * second.re + second.im * first.re) / (first.im + second.im);
        let pole = C64::new(cosine, (1.0 - cosine * cosine).sqrt());
        let unit_roots = [C64::ONE, first, first.conj(), second, second.conj()]
            .map(<ComplexOf<T> as TestScalar>::from_c64);
        let smallest = T::real_to_f64(Real::<T>::min_positive_value());
        let mut kernel = EspiraRoots::<T>::new(4, RootMethod::Poles);
        let (mut worst, mut infinite) = (0.0f64, 0);
        for step in -40..=80 {
            let sum = C64::from(smallest * 2f64.powf(step as f64 / 8.0));
            let coordinates = if T::IS_REAL {
                [sum, C64::ZERO, C64::ONE, C64::ZERO, C64::ONE]
            } else {
                [sum, C64::I, -C64::I, C64::I, -C64::I]
            };
            let coordinates = coordinates.map(T::from_c64);

            let found = kernel
                .poles(
                    RealBasis::new(16),
                    &[0, 3, 13, 6, 10],
                    &unit_roots,
                    &coordinates,
                    false,
                )
                .unwrap();

            let mut found: Vec<_> = found.iter().map(|z| z.to_c64()).collect();
            for p in [C64::ONE, pole, pole.conj()] {
                worst = worst.max((take_nearest(&mut found, p) - p).norm() / T::EPSILON);
            }
            assert!(found.len() == 1 && found[0].norm() > 1.0 / T::EPSILON);
            infinite += found[0].norm().is_infinite() as usize;
        }
        // Both paths were taken.
        assert!(0 < infinite && infinite < 121, "{infinite}");
        assert_within::<T>("tiny sum of the weights", worst, TINY_SUM_TOLERANCE);
    }

    #[test]
    fn a_tiny_sum_of_the_weights_does_not_spoil_the_poles_in_all_scalars() {
        a_tiny_sum_of_the_weights_does_not_spoil_the_poles::<f32>();
        a_tiny_sum_of_the_weights_does_not_spoil_the_poles::<Complex<f32>>();
        a_tiny_sum_of_the_weights_does_not_spoil_the_poles::<f64>();
        a_tiny_sum_of_the_weights_does_not_spoil_the_poles::<C64>();
    }
}
