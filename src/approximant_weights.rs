//! The approximant weights of the ESPIRA methods: the weights $w$ of the norm
//! one that minimize $\\| L(0) w \\|$ for the [Loewner
//! matrix](crate::loewner) of the support points chosen so far, with or
//! without the constraint $\sum_k w_k = 0$ (ADR 0012).
//!
//! They belong to the smallest singular value of $L(0)$. In every step of the
//! selection it is computed anew from the whole matrix, or from the small
//! factor $R$ of a QR factorization that is updated from step to step
//! ([`SelectionMethod`], ADR 0013). The caller names the method; that the
//! factorization is built again, or given up when there are too few samples for
//! it, does not show outside this module.

use faer::MatRef;

use crate::dense_decomposition::{SingularVectors, SvdWorkspace};
use crate::error::{Error, Stage};
use crate::loewner::{LoewnerMatrices, LoewnerValues};
use crate::prony::real_of;
use crate::real_basis::RealBasis;
use crate::reflector::Reflector;
use crate::scalar::Scalar;
use crate::storage::Storage;
use crate::updated_qr::UpdatedQr;

/// The updated QR factorization serves as long as there are at least this many
/// samples for each support point (ADR 0013).
const SAMPLES_PER_POINT: usize = 3;

/// How a greedy selection finds the approximant weights, which are the same up
/// to rounding errors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SelectionMethod {
    /// By a singular value decomposition of the Loewner matrix in every step.
    Plain,
    /// By a QR factorization of the Loewner matrix that is updated from step
    /// to step, and a singular value decomposition of its small factor (ADR
    /// 0013).
    Fast,
}

/// The constraint on the approximant weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Constraint {
    /// None but the norm one: one pole less than support points.
    Norm,
    /// $\sum_k w_k = 0$ as well: two poles less than support points.
    ZeroSum,
}

/// The computation of the approximant weights in the steps of a selection:
/// [`start`](Self::start) for new samples, then [`take_up`](Self::take_up) for
/// each support point and its partner as they are added to the Loewner
/// matrices. In between, [`coordinates`](Self::coordinates) gives the weights
/// for the support points taken up, as often as it is called.
pub(crate) struct ApproximantWeights<T: Scalar> {
    n_samples: usize,
    method: SelectionMethod,
    /// The matrix at work, column-major: the one the weights are computed from,
    /// which is the Loewner matrix $L(0)$ or a copy of $R$, or the columns of
    /// $L(0)$ that are appended to the factorization.
    work_matrix: Vec<T>,
    /// The factorization of $L(0)$ with a row for every sample, those of the
    /// support points being zero. It is empty for [`SelectionMethod::Plain`],
    /// and out of date once there are too few samples for it.
    qr: UpdatedQr<T>,
    /// The factor $R$ of the factorization, column-major.
    r: Vec<T>,
    /// How often the factorization was built again since the start.
    #[cfg(test)]
    rebuilds: usize,
    svd: SvdWorkspace<T>,
}

impl<T: Scalar> ApproximantWeights<T> {
    /// The large buffers for `n_samples` samples and at most `points` support
    /// points. Nothing is allocated.
    pub(crate) fn storage(n_samples: usize, points: usize, method: SelectionMethod) -> Storage {
        // A Loewner matrix has at most as many rows as there are samples.
        let plain = SvdWorkspace::<T>::storage(n_samples, points, SingularVectors::FullRight)
            // The Loewner matrix, which grows with the support points.
            .growing_matrix::<T>(n_samples, points);
        if method == SelectionMethod::Plain {
            plain
        } else {
            let factorized = points.min(most_factorized_points(method, n_samples));
            let fast = UpdatedQr::<T>::storage(n_samples, factorized)
                // R and its copy.
                .growing_matrix::<T>(factorized, factorized)
                .growing_matrix::<T>(factorized, factorized);
            if factorized == points {
                // The columns of the Loewner matrix for a pair, and the
                // decomposition of R.
                fast.growing_matrix::<T>(n_samples, 2)
                    .and(SvdWorkspace::<T>::storage(
                        points,
                        points,
                        SingularVectors::FullRight,
                    ))
            } else {
                fast.and(plain)
            }
        }
    }

    /// Empty storage for `n_samples` samples; nothing is allocated.
    pub(crate) fn new(n_samples: usize, method: SelectionMethod) -> Self {
        Self {
            n_samples,
            method,
            work_matrix: Vec::new(),
            qr: UpdatedQr::new(),
            r: Vec::new(),
            #[cfg(test)]
            rebuilds: 0,
            svd: SvdWorkspace::new(),
        }
    }

    /// Drops the support points, for new samples.
    pub(crate) fn start(&mut self) {
        self.qr.start(self.n_samples);
        #[cfg(test)]
        {
            self.rebuilds = 0;
        }
    }

    /// Takes up the support point added last to `loewner`, with its partner.
    ///
    /// It has to be called for every support point, before the next is added.
    pub(crate) fn take_up(&mut self, loewner: &LoewnerMatrices<T>) {
        debug_assert_eq!(loewner.n_samples(), self.n_samples);
        if !self.has_factorization(loewner) {
            return;
        }
        // The rows of the support point are removed and its columns, with those
        // of its partner, appended.
        let k = loewner.points()[self.qr.cols()];
        debug_assert_eq!(
            self.qr.cols() + 1 + usize::from(loewner.basis().partner(k).is_some()),
            loewner.points().len(),
        );
        self.qr.remove_rows(loewner.full_rows(k));
        if self.qr.needs_rebuild() {
            self.qr.start(self.n_samples);
            #[cfg(test)]
            {
                self.rebuilds += 1;
            }
        }
        // The columns of one support point and its partner at a time: those just
        // added, or all of them.
        while self.qr.cols() < loewner.points().len() {
            for column in loewner.full_columns(self.qr.cols(), &mut self.work_matrix) {
                self.qr.append(column);
            }
        }
        self.qr.write_r(&mut self.r);
    }

    /// Whether the weights for the support points of `loewner` come from the
    /// factorization. Once they do not, they do not for more points either.
    fn has_factorization(&self, loewner: &LoewnerMatrices<T>) -> bool {
        loewner.points().len() <= most_factorized_points(self.method, self.n_samples)
    }

    /// The coordinates of the weights that minimize $\\| L(0) w \\|$ under
    /// `constraint`, a vector of the norm one: the $w_k$ themselves for complex
    /// samples, and those in the [real basis](crate::real_basis) for real
    /// samples. `loewner` has the support points taken up, one or more, and at
    /// least two for [`Constraint::ZeroSum`].
    ///
    /// # Errors
    ///
    /// At the stage [`Stage::PronyRoots`], [`Error::NoConvergence`] when the
    /// singular value decomposition fails and [`Error::NumericalBreakdown`]
    /// when the Loewner matrix or the result is not finite.
    pub(crate) fn coordinates(
        &mut self,
        loewner: &LoewnerMatrices<T>,
        constraint: Constraint,
    ) -> Result<Vec<T>, Error> {
        let cols = loewner.points().len();
        // The factor R has the singular values and the right singular vectors of
        // the Loewner matrix.
        if self.has_factorization(loewner) {
            debug_assert_eq!(self.qr.cols(), cols, "a support point was not taken up");
            self.work_matrix.clone_from(&self.r);
        } else {
            self.work_matrix.clear();
            loewner.append(LoewnerValues::G, &mut self.work_matrix);
        }
        let matrix = &mut self.work_matrix;
        match constraint {
            Constraint::Norm => {
                Ok(smallest_right_singular_vector(&mut self.svd, matrix, cols)?.to_vec())
            }
            Constraint::ZeroSum => {
                // The reflector that maps the constraint to the first
                // coordinate: the other columns of the product with it belong
                // to a basis of the weights allowed.
                let rows = matrix.len() / cols;
                let reflector = sum_reflector(loewner.basis(), loewner.points());
                reflector.apply_on_the_right(matrix, rows);
                let others = &matrix[rows..];
                let vector = smallest_right_singular_vector(&mut self.svd, others, cols - 1)?;
                let mut coordinates = vec![T::zero_impl()];
                coordinates.extend_from_slice(vector);
                reflector.apply_on_the_right(&mut coordinates, 1);
                Ok(coordinates)
            }
        }
    }
}

/// The largest number of support points for which the weights come from the
/// updated factorization; none for [`SelectionMethod::Plain`].
fn most_factorized_points(method: SelectionMethod, n_samples: usize) -> usize {
    match method {
        SelectionMethod::Plain => 0,
        SelectionMethod::Fast => n_samples / SAMPLES_PER_POINT,
    }
}

/// The right singular vector for the smallest singular value of `matrix`,
/// column-major with `cols` columns.
///
/// With few samples the matrix can have fewer rows than columns. Its null
/// vector is then none of the singular vectors that belong to a singular
/// value, so the full set of them is computed.
fn smallest_right_singular_vector<'a, T: Scalar>(
    svd: &'a mut SvdWorkspace<T>,
    matrix: &[T],
    cols: usize,
) -> Result<&'a [T], Error> {
    let svd = svd.compute(
        MatRef::from_column_major_slice(matrix, matrix.len() / cols, cols),
        SingularVectors::FullRight,
        Stage::PronyRoots,
    )?;
    let vector = svd.v.col(cols - 1).try_as_col_major();
    Ok(vector.expect("the columns are contiguous").as_slice())
}

/// The Householder reflector that maps the sum of the weights $w_k$, as a
/// function of their coordinates, to a multiple of the first coordinate. It is
/// computed in double precision and rounded.
fn sum_reflector<T: Scalar>(basis: RealBasis<T>, points: &[usize]) -> Reflector<T> {
    let mut vector = basis.sum_of_the_weights(points);
    let norm = (points.len() as f64).sqrt();
    vector[0] += norm;
    Reflector {
        factor: real_of::<T>(1.0 / (norm * vector[0])),
        vector: vector
            .iter()
            .map(|&x| T::from_real(real_of::<T>(x)))
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use faer::Mat;
    use num_complex::Complex;
    use num_traits::Zero;

    use super::*;
    use crate::jacobi_svd::one_sided_jacobi_svd;
    use crate::loewner::BREAKDOWN;
    use crate::prony::ComplexOf;
    use crate::scalar::Real;
    use crate::support_points::SupportPoints;
    use crate::test_support::{
        C64, Random, TestScalar, all_values, assert_within, in_all_scalars, loewner_by_definition,
        noise, samples_of_trial, sinc,
    };

    /// The sum of the weights and the excess over the minimum, in units of the
    /// machine epsilon: about four times the largest value measured on arm64 over
    /// the four scalars, 2.1 and 2.7. `cargo test approximant_weights --
    /// --nocapture` prints the values.
    const WEIGHTS_TOLERANCE: f64 = 11.0;

    const METHODS: [SelectionMethod; 2] = [SelectionMethod::Plain, SelectionMethod::Fast];

    /// The Loewner matrices of `samples` without support points, and the
    /// computation of their weights.
    fn started<T: TestScalar>(
        samples: &[T],
        method: SelectionMethod,
    ) -> (LoewnerMatrices<T>, ApproximantWeights<T>) {
        let mut loewner = LoewnerMatrices::new(samples.len());
        loewner.start(samples).unwrap();
        let mut weights = ApproximantWeights::new(samples.len(), method);
        weights.start();
        (loewner, weights)
    }

    /// An orthonormal basis of the complex vectors whose entries add up to
    /// zero.
    fn zero_sum_basis(m: usize) -> Mat<C64> {
        Mat::from_fn(m, m - 1, |i, j| {
            let count = (j + 1) as f64;
            let scale = 1.0 / (count * (count + 1.0)).sqrt();
            C64::from(match i.cmp(&(j + 1)) {
                std::cmp::Ordering::Less => scale,
                std::cmp::Ordering::Equal => -count * scale,
                std::cmp::Ordering::Greater => 0.0,
            })
        })
    }

    /// The weights against the smallest singular value of the complex
    /// Loewner matrix of the definition, projected on the vectors of sum zero
    /// for [`Constraint::ZeroSum`].
    fn the_weights_attain_the_minimum<T: TestScalar>(
        method: SelectionMethod,
        constraint: Constraint,
    ) where
        ComplexOf<T>: TestScalar,
    {
        let zero_sum = constraint == Constraint::ZeroSum;
        let mut random = Random(118);
        let (mut worst_sum, mut worst_excess) = (0.0f64, 0.0f64);
        // The support points chosen; the last case has a wide matrix.
        let cases: [(usize, &[usize]); 6] = [
            (16, &[0, 3]),
            (16, &[3]),
            (17, &[2, 8, 0]),
            (64, &[1, 5, 32, 0]),
            (101, &[50, 7, 20]),
            (6, &[1, 2]),
        ];
        for (n, chosen) in cases {
            // The wide matrix belongs to `max_terms + 2` points, for which only
            // the weights of sum zero are computed.
            if n == 6 && !zero_sum {
                continue;
            }
            for _ in 0..20 {
                let samples: Vec<T> = (0..n).map(|_| random.scalar()).collect();
                let (mut loewner, mut weights) = started(&samples, method);
                for &k in chosen {
                    loewner.add(k);
                    weights.take_up(&loewner);
                }

                let coordinates = weights.coordinates(&loewner, constraint).unwrap();

                let points = loewner.points();
                let m = points.len();
                let w: Vec<C64> = loewner
                    .basis()
                    .weights(points, &coordinates)
                    .iter()
                    .map(|w| w.to_c64())
                    .collect();
                let loewner =
                    loewner_by_definition(&all_values(&loewner, LoewnerValues::G), points);
                let largest = loewner.singular_values().unwrap()[0];
                let smallest = if zero_sum {
                    let projected = &loewner * zero_sum_basis(m);
                    let values = projected.singular_values().unwrap();
                    // A wide matrix has a null vector.
                    if projected.nrows() < m - 1 {
                        0.0
                    } else {
                        values[m - 2]
                    }
                } else {
                    loewner.singular_values().unwrap()[m - 1]
                };
                let norm = w.iter().map(|w| w.norm_sqr()).sum::<f64>().sqrt();
                assert!((norm - 1.0).abs() < 100.0 * T::EPSILON, "{norm}");
                let image = (0..loewner.nrows())
                    .map(|i| {
                        (0..m)
                            .map(|j| loewner[(i, j)] * w[j])
                            .sum::<C64>()
                            .norm_sqr()
                    })
                    .sum::<f64>()
                    .sqrt();
                worst_excess = worst_excess.max((image / norm - smallest) / largest / T::EPSILON);
                if zero_sum {
                    worst_sum = worst_sum.max(w.iter().sum::<C64>().norm() / T::EPSILON);
                }
            }
        }
        assert_within::<T>(
            &format!("sum of the weights, {method:?}"),
            worst_sum,
            WEIGHTS_TOLERANCE,
        );
        assert_within::<T>(
            &format!("excess over the minimum, {method:?}"),
            worst_excess,
            WEIGHTS_TOLERANCE,
        );
    }

    #[test]
    fn the_weights_attain_the_minimum_in_all_scalars() {
        for method in METHODS {
            in_all_scalars!(the_weights_attain_the_minimum, method, Constraint::Norm);
        }
    }

    #[test]
    fn the_weights_of_sum_zero_attain_the_minimum_under_the_constraint() {
        for method in METHODS {
            the_weights_attain_the_minimum::<f32>(method, Constraint::ZeroSum);
            the_weights_attain_the_minimum::<f64>(method, Constraint::ZeroSum);
        }
    }

    /// The product of `a`, column-major with `rows` rows, and `x` by
    /// compensated sums (Ogita, Rump and Oishi, 2005): as if computed in twice
    /// the working precision and rounded.
    fn accurate_product(a: &[C64], rows: usize, x: &[C64]) -> Vec<C64> {
        // The product and the sum of two numbers with their rounding errors.
        let split = |x: f64| {
            let c = 134_217_729.0 * x;
            let high = c - (c - x);
            (high, x - high)
        };
        let add = |(sum, rest): &mut (f64, f64), a: f64, x: f64| {
            let product = a * x;
            let ((a_high, a_low), (x_high, x_low)) = (split(a), split(x));
            let product_error =
                ((a_high * x_high - product) + a_high * x_low + a_low * x_high) + a_low * x_low;
            let next = *sum + product;
            let part = next - *sum;
            *rest += product_error + ((*sum - (next - part)) + (product - part));
            *sum = next;
        };
        let mut sums = vec![((0.0, 0.0), (0.0, 0.0)); rows];
        for (column, x) in a.chunks_exact(rows).zip(x) {
            for ((re, im), a) in sums.iter_mut().zip(column) {
                add(re, a.re, x.re);
                if a.im != 0.0 || x.im != 0.0 {
                    add(re, -a.im, x.im);
                    add(im, a.re, x.im);
                    add(im, a.im, x.re);
                }
            }
        }
        sums.iter()
            .map(|(re, im)| C64::new(re.0 + re.1, im.0 + im.1))
            .collect()
    }

    fn norm(x: &[C64]) -> f64 {
        x.iter().map(|x| x.norm_sqr()).sum::<f64>().sqrt()
    }

    /// The smallest singular value of `a z`, for the column-major `a` with
    /// `rows` rows and the orthonormal columns of `z`, to an error far below
    /// the machine epsilon times the norm of `a`. That of a singular value
    /// decomposition in double precision is of the size of the excess to be
    /// measured.
    ///
    /// The product $B$ of `a z` with the right singular vectors as computed has
    /// nearly orthogonal columns, and is accurate where it is formed as if in
    /// twice the working precision. The errors of the QR factorization of $B$
    /// and of the one-sided Jacobi method are small relative to each column.
    fn smallest_singular_value(a: &[C64], rows: usize, z: &Mat<C64>) -> f64 {
        let (m, cols) = z.shape();
        if rows < cols {
            return 0.0;
        }
        let product = MatRef::from_column_major_slice(a, rows, m) * z;
        let vectors = z * product.svd().unwrap().V();
        let mut b = Mat::<C64>::zeros(rows, cols);
        let mut norms = vec![0.0; cols];
        for j in 0..cols {
            let vector: Vec<C64> = vectors.col(j).iter().copied().collect();
            let column = accurate_product(a, rows, &vector);
            norms[j] = norm(&column);
            if norms[j] == 0.0 {
                return 0.0;
            }
            // The factorization of faer skips columns that are small.
            for i in 0..rows {
                b[(i, j)] = column[i] / norms[j];
            }
        }
        let r = b.qr().thin_R().to_owned();
        let mut r = Mat::from_fn(cols, cols, |i, j| r[(i, j)] * norms[j]);
        let mut values = vec![0.0; cols];
        one_sided_jacobi_svd(r.as_mut(), &mut values, None, 1e-15);
        values[cols - 1]
    }

    /// The smallest singular value is `d` exactly, and lost to the rounding
    /// errors of a singular value decomposition.
    #[test]
    fn a_smallest_singular_value_below_the_rounding_errors_is_found() {
        for d in [1e-3, 1e-12, 1e-17, 1e-25] {
            let a = [1.0, d, 0.0, 1.0, 0.0, d].map(C64::from);
            let value = smallest_singular_value(&a, 3, &Mat::identity(2, 2));
            assert!((value / d - 1.0).abs() < 1e-12, "{d:e}: {value:e}");
        }
    }

    /// An orthonormal basis of the coordinates allowed by `constraint`.
    fn allowed_coordinates<T: TestScalar>(
        loewner: &LoewnerMatrices<T>,
        constraint: Constraint,
    ) -> Mat<C64> {
        let m = loewner.points().len();
        if constraint == Constraint::Norm {
            return Mat::identity(m, m);
        }
        let sum = loewner.basis().sum_of_the_weights(loewner.points());
        let normal = Mat::from_fn(m, 1, |i, _| C64::from(sum[i]));
        let q = normal.qr().compute_Q();
        Mat::from_fn(m, m - 1, |i, j| q[(i, j + 1)])
    }

    /// The functions of [`the_selection_of_the_fast_variants_is_as_accurate`]: the number of
    /// samples, the maximum number of terms and the samples. Those of a complex
    /// scalar are modulated, so that their DFT has no symmetry.
    fn samples_of_functions<T: TestScalar>() -> Vec<(&'static str, usize, Vec<T>)> {
        use std::f64::consts::{PI, TAU};
        let sample = |n: usize, f: &dyn Fn(f64) -> f64| -> Vec<T> {
            (0..n)
                .map(|k| {
                    let x = k as f64 / n as f64;
                    let turn = if T::IS_REAL { 0.0 } else { 0.37 * TAU * x };
                    T::from_c64(C64::from_polar(1.0, turn) * f(x))
                })
                .collect()
        };
        let dirichlet = |x: f64| match x {
            0.0 => 1.0,
            _ => (101.0 * PI * x).sin() / (101.0 * (PI * x).sin()),
        };
        vec![
            ("Dirichlet kernel", 60, sample(2000, &dirichlet)),
            (
                "Bessel function",
                48,
                sample(1030, &|x| libm::j0(100.0 * PI * x)),
            ),
            ("sinc", 48, sinc(1024)),
            // The support points become too many for the factorization.
            ("noise", 45, noise(&mut Random(1796), 100)),
        ]
    }

    /// In each step of the selection of the fast variants the weights attain
    /// the smallest singular value of the same Loewner matrix, as rounded, and
    /// the columns of the factorization stay orthonormal. The limits are not
    /// taken from a measurement: that of the excess, 10 machine epsilons, is in
    /// issue #164 and ADR 0013, and that of the orthogonality, `1e4`, in issue
    /// #164 only. With the prototype 3.8 and 556 were measured.
    /// For the Dirichlet kernel and the Bessel function the orthogonality is
    /// lost without the rebuilds.
    fn the_selection_of_the_fast_variants_is_as_accurate<T: TestScalar>()
    where
        ComplexOf<T>: TestScalar,
    {
        let (mut worst_excess, mut worst_loss) = (0.0f64, 0.0f64);
        let (mut steps, mut plain_steps, mut rebuilds) = (0, 0, 0);
        let mut random = Random(1797);
        for (name, max_terms, exact) in samples_of_functions::<T>() {
            let n = exact.len();
            let mut kernel = SupportPoints::<T>::new(n, max_terms, SelectionMethod::Fast);
            // Both trials use the same buffers.
            let mut matrices = LoewnerMatrices::new(n);
            let mut weights = ApproximantWeights::new(n, SelectionMethod::Fast);
            for trial in 0..2 {
                let samples = samples_of_trial(trial, &exact, &mut random);
                kernel.select(&samples, Real::<T>::zero()).unwrap();
                let points = kernel.points().to_vec();

                // The steps of the selection, to look at each.
                matrices.start(&samples).unwrap();
                weights.start();
                while let Some(&k) = points.get(matrices.points().len()) {
                    matrices.add(k);
                    weights.take_up(&matrices);
                    steps += 1;
                    if weights.has_factorization(&matrices) {
                        worst_loss = worst_loss.max(weights.qr.loss_of_orthogonality());
                    } else {
                        plain_steps += 1;
                    }
                    let m = matrices.points().len();
                    let mut loewner = Vec::new();
                    matrices.append(LoewnerValues::G, &mut loewner);
                    let loewner: Vec<C64> = loewner.iter().map(|x| x.to_c64()).collect();
                    let rows = loewner.len() / m;
                    let size = MatRef::from_column_major_slice(&loewner, rows, m)
                        .singular_values()
                        .unwrap()[0];
                    for constraint in [Constraint::Norm, Constraint::ZeroSum] {
                        if constraint == Constraint::ZeroSum && (!T::IS_REAL || m < 2) {
                            continue;
                        }
                        let coordinates = weights.coordinates(&matrices, constraint).unwrap();
                        let w: Vec<C64> = (coordinates.iter().map(|w| w.to_c64())).collect();
                        let attained = norm(&accurate_product(&loewner, rows, &w)) / norm(&w);
                        let allowed = allowed_coordinates(&matrices, constraint);
                        let smallest = smallest_singular_value(&loewner, rows, &allowed);
                        let excess = (attained - smallest) / size / T::EPSILON;
                        worst_excess = worst_excess.max(excess);
                    }
                }
                assert_eq!(matrices.points(), points, "{name}");
                rebuilds += weights.rebuilds;
                assert!(name != "Dirichlet kernel" || weights.rebuilds > 0);
            }
        }
        eprintln!(
            "{}: {rebuilds} rebuilds, {plain_steps} of {steps} steps plain",
            T::TAG
        );
        assert_within::<T>("excess in a step", worst_excess, 10.0);
        assert_within::<T>("orthogonality in a step", worst_loss, 1e4);
        assert!(plain_steps > 0);
    }

    // One test for each scalar, as they take the longest of the module.
    #[test]
    fn the_selection_of_the_fast_variants_is_as_accurate_in_f32() {
        the_selection_of_the_fast_variants_is_as_accurate::<f32>();
    }

    #[test]
    fn the_selection_of_the_fast_variants_is_as_accurate_in_c32() {
        the_selection_of_the_fast_variants_is_as_accurate::<Complex<f32>>();
    }

    #[test]
    fn the_selection_of_the_fast_variants_is_as_accurate_in_f64() {
        the_selection_of_the_fast_variants_is_as_accurate::<f64>();
    }

    #[test]
    fn the_selection_of_the_fast_variants_is_as_accurate_in_c64() {
        the_selection_of_the_fast_variants_is_as_accurate::<C64>();
    }

    /// The DFT is finite here, and the Loewner matrix overflows: the error is
    /// that of the plain method. The support points added after that end the
    /// same way, although the factorization is built again from columns that are
    /// not finite.
    fn a_loewner_matrix_that_is_not_finite_is_an_error<T: TestScalar>(method: SelectionMethod) {
        let samples: Vec<T> = (0..64)
            .map(|k| T::from_parts(3e36 * f64::cos(k as f64), 0.0))
            .collect();
        let (mut loewner, mut weights) = started(&samples, method);
        for k in [9, 11, 13, 20] {
            loewner.add(k);
            weights.take_up(&loewner);
            assert_eq!(
                weights.has_factorization(&loewner),
                method == SelectionMethod::Fast
            );
            let result = weights.coordinates(&loewner, Constraint::Norm);
            assert_eq!(result.unwrap_err(), BREAKDOWN);
        }
        assert_eq!(weights.rebuilds > 0, method == SelectionMethod::Fast);
        // The buffers serve again.
        let samples: Vec<T> = noise(&mut Random(185), 64);
        loewner.start(&samples).unwrap();
        weights.start();
        loewner.add(9);
        weights.take_up(&loewner);
        assert!(weights.coordinates(&loewner, Constraint::Norm).is_ok());
    }

    #[test]
    fn a_loewner_matrix_that_is_not_finite_is_an_error_in_single_precision() {
        for method in METHODS {
            a_loewner_matrix_that_is_not_finite_is_an_error::<f32>(method);
            a_loewner_matrix_that_is_not_finite_is_an_error::<Complex<f32>>(method);
        }
    }

    /// The error of a call out of order, in place of weights for other support
    /// points.
    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "a support point was not taken up")]
    fn a_support_point_that_was_not_taken_up_is_noticed() {
        let samples: Vec<f64> = noise(&mut Random(186), 64);
        let (mut loewner, mut weights) = started(&samples, SelectionMethod::Fast);
        loewner.add(9);
        let _ = weights.coordinates(&loewner, Constraint::Norm);
    }
}
