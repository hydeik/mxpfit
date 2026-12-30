//! The first half of the ESPIRA methods: the greedy selection of the support
//! points (ADRs 0011 and 0012). It evaluates the approximant and chooses the
//! next support point, with the DFT of the samples and their [Loewner
//! matrices](LoewnerMatrices) and the [weights](ApproximantWeights) from
//! modules of their own.
//!
//! With the DFT $F_k$ of the $N$ samples, the roots of unity
//! $x_k = e^{2 \pi i k / N}$ and $g_k = F_k / x_k$, the approximant with the
//! support points $S$ and the weights $w_k$ is
//!
//! $$ r(x) = \sum_{k \in S} \frac{w_k \\, g_k}{x - x_k}
//!      \Big/ \sum_{k \in S} \frac{w_k}{x - x_k} . $$
//!
//! It approximates $g_k$, and $x \\, r(x)$ the DFT values $F_k$. The approximant
//! error is the same for both, as $|x_k| = 1$ gives
//! $|x_k \\, r(x_k) - F_k| = |r(x_k) - g_k|$ and $|F_k| = |g_k|$.
//!
//! For real samples $w_{N-k} = \bar w_k$, and the methods compute in real
//! arithmetic, in the [real basis](crate::real_basis): the coordinates of the
//! weights are real there, and so are the Loewner matrices.
//! For complex samples the coordinates are the weights $w_k$ themselves.

use faer::traits::ComplexField;
use num_traits::{Float, One, Zero};

use crate::approximant_weights::{ApproximantWeights, Constraint, SelectionMethod};
use crate::error::Error;
use crate::loewner::{LoewnerMatrices, LoewnerValues};
use crate::prony::{ComplexOf, real_of};
use crate::real_basis::RealBasis;
use crate::scalar::{Field, Real, Scalar};
use crate::scratch::refill;
use crate::storage::Storage;

/// The smallest `eps` of a selection, in units of the machine epsilon
/// (ADR 0011).
const LOWEST_EPS_FACTOR: f64 = 100.0;

/// An approximant with the support points chosen so far.
#[derive(Debug)]
struct Approximant<T: Scalar> {
    constraint: Constraint,
    /// The coordinates of the weights, a vector of the norm one.
    coordinates: Vec<T>,
    /// The largest of `differences` relative to the largest modulus of $g$.
    error: Real<T>,
    /// The modulus of the difference between $g$ and the approximant at the
    /// other DFT frequencies, in their order; infinite at a pole.
    differences: Vec<Real<T>>,
}

/// How a greedy selection ended.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Selection<R> {
    /// The approximant error: the largest modulus of the difference between
    /// $g$ and the approximant, relative to the largest modulus of $g$. It is
    /// infinite when the approximant has a pole at a DFT frequency that is no
    /// support point.
    pub(crate) approximant_error: R,
    /// Whether the selection ended without reaching `eps`.
    pub(crate) capped: bool,
}

/// The greedy selection of the support points for a fixed number of samples
/// and a maximum number of terms.
pub(crate) struct SupportPoints<T: Scalar> {
    max_terms: usize,
    loewner: LoewnerMatrices<T>,
    weights: ApproximantWeights<T>,
    /// The constraint and the coordinates of the weights of the approximant
    /// taken.
    constraint: Constraint,
    coordinates: Vec<T>,
    /// The Cauchy columns $1 / (x_l - x_k)$ of the support points $k$,
    /// column-major, with a row for every DFT frequency $l$ stored; the entry
    /// for $l = k$ is zero. They do not depend on the weights, and are kept
    /// from step to step.
    cauchy: Vec<ComplexOf<T>>,
    /// The denominators of an approximant, one for every DFT frequency stored.
    denominators: Vec<ComplexOf<T>>,
    /// The numerators of an approximant, one for every DFT frequency stored.
    numerators: Vec<ComplexOf<T>>,
}

impl<T: Scalar> SupportPoints<T> {
    /// Whether a selection is possible for `n_samples` samples and at most
    /// `max_terms` Prony roots: `1 <= max_terms` and
    /// `2 max_terms + 2 <= n_samples`, which overflows as it stands.
    pub(crate) fn accepts(n_samples: usize, max_terms: usize) -> bool {
        max_terms >= 1 && n_samples >= 4 && max_terms <= (n_samples - 2) / 2
    }

    /// The largest number of support points of a selection for at most
    /// `max_terms` Prony roots. It does not overflow for a `max_terms` that
    /// is [accepted](Self::accepts).
    pub(crate) fn most_points(max_terms: usize) -> usize {
        max_terms + if T::IS_REAL { 2 } else { 1 }
    }

    /// The large buffers of a selection with the most support points, those of
    /// the FFT included, for numbers that are [accepted](Self::accepts).
    /// Nothing is allocated.
    pub(crate) fn storage(n_samples: usize, max_terms: usize, method: SelectionMethod) -> Storage {
        let points = Self::most_points(max_terms);
        let frequencies = LoewnerMatrices::<T>::frequencies(n_samples);
        LoewnerMatrices::<T>::storage(n_samples)
            .and(ApproximantWeights::<T>::storage(n_samples, points, method))
            // The differences between the DFT and three approximants.
            .vectors::<Real<T>>(3, n_samples)
            // The Cauchy columns, and the denominators and numerators of an
            // approximant.
            .growing_matrix::<ComplexOf<T>>(frequencies, points)
            .vectors::<ComplexOf<T>>(2, frequencies)
    }

    /// The kernel for `n_samples` samples and at most `max_terms` Prony
    /// roots, which selects by `method`.
    ///
    /// # Panics
    ///
    /// Unless the numbers are [accepted](Self::accepts).
    pub(crate) fn new(n_samples: usize, max_terms: usize, method: SelectionMethod) -> Self {
        assert!(Self::accepts(n_samples, max_terms));
        Self {
            max_terms,
            loewner: LoewnerMatrices::new(n_samples),
            weights: ApproximantWeights::new(n_samples, method),
            constraint: Constraint::Norm,
            coordinates: Vec::new(),
            cauchy: Vec::new(),
            denominators: Vec::new(),
            numerators: Vec::new(),
        }
    }

    /// The DFT of `samples` with the support points `chosen` and their
    /// partners, in place of a selection; without weights.
    #[cfg(test)]
    pub(crate) fn with_points(samples: &[T], max_terms: usize, chosen: &[usize]) -> Self {
        let mut support = Self::new(samples.len(), max_terms, SelectionMethod::Plain);
        support.start(samples).expect("finite samples");
        for &k in chosen {
            support.add(k);
        }
        support
    }

    /// The maximum number of terms.
    pub(crate) fn max_terms(&self) -> usize {
        self.max_terms
    }

    /// Selects support points for `samples` until the approximant error is at
    /// most `eps`, or until the maximum number of terms leaves no room for
    /// another point.
    ///
    /// The samples are taken as they are; the caller scales them to the size
    /// one. An `eps` below 100 times the machine epsilon is raised to that.
    /// No point is selected when `eps` is at least one or the samples are all
    /// zero: the approximant without a support point is zero.
    ///
    /// The next support point is where the approximant is off the most.
    ///
    /// - For complex samples there are at most `max_terms + 1`, and the
    ///   approximant is that of the smallest singular value of $L(0)$.
    /// - For real samples a point comes with its partner. The selection ends
    ///   at the latest at `max_terms + 1` support points, or at
    ///   `max_terms + 2` when a pair is added to `max_terms`. From two points
    ///   on, the approximant with $\sum_k w_k = 0$ is computed as well, and at
    ///   `max_terms + 2` it is the only one. It is taken when it meets `eps`
    ///   or has the smaller error (ADR 0012).
    ///
    /// # Errors
    ///
    /// At the stage [`Stage::PronyRoots`](crate::Stage::PronyRoots),
    /// [`Error::NoConvergence`] when a singular value decomposition fails and
    /// [`Error::NumericalBreakdown`] when a value of the DFT or of a
    /// decomposition is not finite.
    pub(crate) fn select(
        &mut self,
        samples: &[T],
        eps: Real<T>,
    ) -> Result<Selection<Real<T>>, Error> {
        self.start(samples)?;
        let eps = Float::max(
            eps,
            real_of::<T>(LOWEST_EPS_FACTOR) * <Real<T> as Float>::epsilon(),
        );
        let mut differences: Vec<_> = self.loewner.g().iter().map(|g| g.abs()).collect();
        let mut selection = Selection {
            approximant_error: if self.loewner.size() > Real::<T>::zero() {
                Real::<T>::one()
            } else {
                Real::<T>::zero()
            },
            capped: false,
        };
        while selection.approximant_error > eps {
            if self.points().len() > self.max_terms {
                selection.capped = true;
                break;
            }
            self.add(self.loewner.others()[position_of_the_largest(&differences)]);

            let count = self.points().len();
            let mut candidate = None;
            if count <= self.max_terms + 1 {
                candidate = Some(self.approximant(Constraint::Norm)?);
            }
            if T::IS_REAL && count >= 2 {
                let approximant = self.approximant(Constraint::ZeroSum)?;
                if approximant.error <= eps
                    || candidate
                        .as_ref()
                        .is_none_or(|other| approximant.error < other.error)
                {
                    candidate = Some(approximant);
                }
            }
            let taken = candidate.expect("an approximant is computed for every number of points");
            selection.approximant_error = taken.error;
            self.constraint = taken.constraint;
            self.coordinates = taken.coordinates;
            differences = taken.differences;
        }
        Ok(selection)
    }

    /// The number of samples.
    pub(crate) fn n_samples(&self) -> usize {
        self.loewner.n_samples()
    }

    /// The support points of the last selection, in the order of their
    /// selection. For real samples they are closed under $k \to N - k$, and
    /// $0 < k < N / 2$ is followed by $N - k$.
    pub(crate) fn points(&self) -> &[usize] {
        self.loewner.points()
    }

    /// The coordinates of the weights of the last selection, one number for
    /// each support point: the $w_k$ themselves for complex samples, and those
    /// in the [real basis](crate::real_basis) for real samples.
    pub(crate) fn coordinates(&self) -> &[T] {
        &self.coordinates
    }

    /// Whether the approximant of the last selection is the one with
    /// $\sum_k w_k = 0$, which has one pole less.
    pub(crate) fn zero_sum(&self) -> bool {
        self.constraint == Constraint::ZeroSum
    }

    /// The [real basis](crate::real_basis) for the number of samples.
    pub(crate) fn basis(&self) -> RealBasis<T> {
        self.loewner.basis()
    }

    /// The root of unity $x_k = e^{2 \pi i k / N}$ of the DFT frequency `k`.
    pub(crate) fn unit_root(&self, k: usize) -> ComplexOf<T> {
        self.loewner.unit_root(k)
    }

    /// Appends the Loewner matrix of `values` for the support points of the
    /// last selection to `out`, column-major: a column for each support point
    /// and a row for each other DFT frequency. For real samples it is a real
    /// matrix, in the [real basis](crate::real_basis).
    pub(crate) fn append_loewner(&self, values: LoewnerValues, out: &mut Vec<T>) {
        self.loewner.append(values, out);
    }

    /// Appends the vector $g$ to `out`, in the rows of
    /// [`append_loewner`](Self::append_loewner).
    pub(crate) fn append_g(&self, out: &mut Vec<T>) {
        self.loewner.append_g(out);
    }

    /// Replaces the samples and drops the support points.
    fn start(&mut self, samples: &[T]) -> Result<(), Error> {
        self.constraint = Constraint::Norm;
        self.coordinates.clear();
        self.loewner.start(samples)?;
        self.cauchy.clear();
        self.weights.start();
        Ok(())
    }

    /// Makes the DFT frequency `k`, one of those that are no support points, a
    /// support point, with its partner: their Cauchy columns are appended and
    /// their weights taken up.
    fn add(&mut self, k: usize) {
        let before = self.points().len();
        self.loewner.add(k);
        for &k in &self.loewner.points()[before..] {
            append_cauchy_column(&self.loewner, k, &mut self.cauchy);
        }
        self.weights.take_up(&self.loewner);
    }

    /// The approximant with the best weights for the support points: those
    /// that minimize $\\| L(0) w \\|$ under `constraint`.
    ///
    /// # Errors
    ///
    /// At the stage [`Stage::PronyRoots`](crate::Stage::PronyRoots),
    /// [`Error::NoConvergence`] when the singular value decomposition fails and
    /// [`Error::NumericalBreakdown`] when the Loewner matrix or the result is
    /// not finite.
    fn approximant(&mut self, constraint: Constraint) -> Result<Approximant<T>, Error> {
        let coordinates = self.weights.coordinates(&self.loewner, constraint)?;
        let differences = self.differences(&coordinates);
        Ok(Approximant {
            constraint,
            coordinates,
            error: largest(&differences) / self.loewner.size(),
            differences,
        })
    }

    /// The modulus of the difference between $g$ and the approximant whose
    /// weights have the `coordinates`, at the DFT frequencies that are no
    /// support points.
    ///
    /// A term $w_k / (x_l - x_k)$ is rounded once, for the numerator and the
    /// denominator, so that its rounding error is one of the weight. Two
    /// products with the matrix of the Cauchy columns round them apart, and the
    /// selection then takes more support points for some samples in single
    /// precision.
    fn differences(&mut self, coordinates: &[T]) -> Vec<Real<T>> {
        let loewner = &self.loewner;
        let weights = loewner.basis().weights(loewner.points(), coordinates);
        let rows = loewner.len();
        let zero = <ComplexOf<T> as ComplexField>::zero_impl();
        refill(&mut self.denominators, rows, zero);
        refill(&mut self.numerators, rows, zero);
        let columns = self.cauchy.chunks_exact(rows);
        for ((&k, &w), column) in loewner.points().iter().zip(&weights).zip(columns) {
            let g_k = loewner.g_at(k);
            let fractions = self.denominators.iter_mut().zip(&mut self.numerators);
            for ((denominator, numerator), &x) in fractions.zip(column) {
                let term = w * x;
                *numerator += term * g_k;
                *denominator += term;
            }
        }
        loewner
            .others()
            .iter()
            .map(|&l| {
                let value = Field::div(self.numerators[l], self.denominators[l]);
                let difference = (value - loewner.g()[l]).abs();
                if Float::is_finite(difference) {
                    difference
                } else {
                    Real::<T>::infinity()
                }
            })
            .collect()
    }
}

/// Appends the Cauchy column $1 / (x_l - x_k)$ to `out`, for all DFT
/// frequencies $l$ stored, with a zero for $l = k$.
fn append_cauchy_column<T: Scalar>(
    loewner: &LoewnerMatrices<T>,
    k: usize,
    out: &mut Vec<ComplexOf<T>>,
) {
    out.extend((0..loewner.len()).map(|l| match l == k {
        true => <ComplexOf<T> as ComplexField>::zero_impl(),
        false => loewner.inverse_difference(l, k),
    }));
}

/// The largest of `values`, which are not negative and not NaN; zero when there
/// is none.
fn largest<R: Float>(values: &[R]) -> R {
    values.iter().copied().fold(R::zero(), R::max)
}

/// The position of the first of the largest of `values`.
fn position_of_the_largest<R: Float>(values: &[R]) -> usize {
    let mut position = 0;
    for (i, &value) in values.iter().enumerate() {
        if value > values[position] {
            position = i;
        }
    }
    position
}

#[cfg(test)]
mod tests {
    use num_complex::Complex;

    use super::*;
    use crate::allocations;
    use crate::error::Stage;
    use crate::loewner::BREAKDOWN;
    use crate::test_support::{
        C64, Random, TestScalar, all_values, assert_within, in_all_scalars, noise,
        samples_of_trial, sinc, unit_root_difference,
    };

    // The tolerances, in units of the machine epsilon, are about four times the
    // largest value measured on arm64 over the four scalars, with samples moved
    // by one unit in the last place among them. `cargo test support_points --
    // --nocapture` prints the values.

    /// The error reported, in units of the machine epsilon times the factor by
    /// which the denominator of the approximant cancels; measured 5.1.
    const ERROR_TOLERANCE: f64 = 20.0;
    /// The approximant error of an exact sum; measured 199.
    const EXACT_SUM_TOLERANCE: f64 = 800.0;

    const METHODS: [SelectionMethod; 2] = [SelectionMethod::Plain, SelectionMethod::Fast];

    /// Checks the support points and the reported error of a selection against
    /// the definition of the approximant, in double precision, and gives the
    /// deviation of the error in the units of [`ERROR_TOLERANCE`].
    fn check_selection<T: TestScalar>(
        kernel: &SupportPoints<T>,
        selection: Selection<Real<T>>,
        eps: f64,
    ) -> f64
    where
        ComplexOf<T>: TestScalar,
    {
        let n = kernel.loewner.n_samples();
        let points = kernel.points();
        let mut sorted = points.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), points.len(), "{points:?}");
        if T::IS_REAL {
            assert!(points.iter().all(|&k| points.contains(&((n - k) % n))));
            assert!(points.len() <= kernel.max_terms + 2);
        } else {
            assert!(points.len() <= kernel.max_terms + 1);
            assert!(!kernel.zero_sum());
        }
        if points.len() == kernel.max_terms + 2 {
            assert!(kernel.zero_sum());
        }
        if selection.capped {
            assert!(points.len() > kernel.max_terms);
        }
        let error = T::real_to_f64(selection.approximant_error);
        assert_eq!(selection.capped, error > eps.max(100.0 * T::EPSILON));

        let weights = kernel.basis().weights(points, kernel.coordinates());
        let g = all_values(&kernel.loewner, LoewnerValues::G);
        let mut cancellation = 1.0f64;
        let differences: Vec<f64> = (0..n)
            .filter(|l| !points.contains(l))
            .map(|l| {
                let (mut p, mut q, mut moduli) = (C64::ZERO, C64::ZERO, 0.0);
                for (&k, w) in points.iter().zip(&weights) {
                    let term = w.to_c64() / unit_root_difference(n, l, k);
                    p += term * g[k];
                    q += term;
                    moduli += term.norm();
                }
                cancellation = cancellation.max(moduli / q.norm());
                (p / q - g[l]).norm()
            })
            .collect();
        let size = largest(&g.iter().map(|g| g.norm()).collect::<Vec<_>>());
        (largest(&differences) / size - error).abs() / cancellation / T::EPSILON
    }

    fn the_selection_stops_at_eps<T: TestScalar>(method: SelectionMethod)
    where
        ComplexOf<T>: TestScalar,
    {
        let mut random = Random(117);
        let mut worst = 0.0f64;
        let exact = sinc::<T>(1024);
        let mut kernel = SupportPoints::<T>::new(1024, 30, method);
        for trial in 0..5 {
            let samples = samples_of_trial(trial, &exact, &mut random);
            let mut last = 0;
            for eps in [1e-1, 1e-2, 1e-3, 1e-4] {
                let selection = kernel.select(&samples, T::real_from_f64(eps)).unwrap();
                worst = worst.max(check_selection(&kernel, selection, eps));
                assert!(!selection.capped);
                let count = kernel.points().len();
                // For the fast variants in `f32` two values of `eps` can end at the
                // same number.
                let least = match method {
                    SelectionMethod::Fast if T::TAG == "f32" => last,
                    _ => last + 1,
                };
                assert!(count >= least, "{count} points for {eps}");
                last = count;
                // With as many points as terms the same selection is not
                // capped, and with fewer it is.
                let mut capped = SupportPoints::<T>::new(1024, count - 3, method);
                let selection = capped.select(&samples, T::real_from_f64(eps)).unwrap();
                worst = worst.max(check_selection(&capped, selection, eps));
                assert!(selection.capped, "{} terms for {eps}", count - 3);
            }
        }
        assert_within::<T>(
            &format!("error for sinc, {method:?}"),
            worst,
            ERROR_TOLERANCE,
        );
    }

    #[test]
    fn the_selection_stops_at_eps_in_all_scalars() {
        for method in METHODS {
            in_all_scalars!(the_selection_stops_at_eps, method);
        }
    }

    /// Noise needs every support point there is room for. (Real samples with
    /// `n = 2 max_terms + 2` are left out: an approximant with
    /// `max_terms + 2` support points takes any values at that many DFT
    /// frequencies.)
    fn the_support_points_of_noise_are_as_many_as_allowed<T: TestScalar>(method: SelectionMethod)
    where
        ComplexOf<T>: TestScalar,
    {
        let mut random = Random(1180);
        let mut worst = 0.0f64;
        let mut one_more = 0;
        for n in [5, 6, 8, 9, 20, 21, 64] {
            for max_terms in [1, 2, 3, 7, 9, 12] {
                if 2 * max_terms + 2 >= n {
                    continue;
                }
                let mut kernel = SupportPoints::<T>::new(n, max_terms, method);
                for _ in 0..10 {
                    let samples: Vec<T> = (0..n).map(|_| random.scalar()).collect();

                    let selection = kernel.select(&samples, T::real_from_f64(1e-4)).unwrap();

                    worst = worst.max(check_selection(&kernel, selection, 1e-4));
                    assert!(selection.capped);
                    one_more += (kernel.points().len() == max_terms + 2) as usize;

                    // The approximant with the smaller error was taken.
                    let mut approximants = vec![];
                    if kernel.points().len() <= max_terms + 1 {
                        approximants.push(kernel.approximant(Constraint::Norm).unwrap());
                    }
                    if T::IS_REAL {
                        approximants.push(kernel.approximant(Constraint::ZeroSum).unwrap());
                    }
                    let error = |a: &Approximant<T>| T::real_to_f64(a.error);
                    let best = approximants
                        .iter()
                        .min_by(|a, b| error(a).total_cmp(&error(b)))
                        .unwrap();
                    assert_eq!(kernel.zero_sum(), best.constraint == Constraint::ZeroSum);
                }
            }
        }
        assert_eq!(one_more > 0, T::IS_REAL);
        assert_within::<T>(
            &format!("error for noise, {method:?}"),
            worst,
            ERROR_TOLERANCE,
        );
    }

    #[test]
    fn the_support_points_of_noise_are_as_many_as_allowed_in_all_scalars() {
        for method in METHODS {
            in_all_scalars!(the_support_points_of_noise_are_as_many_as_allowed, method);
        }
    }

    /// Constant real samples and `(-1)^k` have one term, and the approximant
    /// that meets `eps` has one pole.
    fn samples_with_one_term_take_one_pole<T: TestScalar>(method: SelectionMethod)
    where
        ComplexOf<T>: TestScalar,
    {
        let mut random = Random(120);
        // The root 1 or -1, `n` and `max_terms`.
        let cases = [
            (1.0, 4, 1),
            (1.0, 5, 1),
            (1.0, 64, 1),
            (1.0, 64, 10),
            (1.0, 65, 10),
            (-1.0, 4, 1),
            (-1.0, 64, 1),
            (-1.0, 64, 10),
        ];
        for (root, n, max_terms) in cases {
            let exact: Vec<T> = (0..n)
                .map(|k| T::from_parts(f64::powi(root, k as i32), 0.0))
                .collect();
            let mut kernel = SupportPoints::<T>::new(n, max_terms, method);
            for trial in 0..5 {
                let samples = samples_of_trial(trial, &exact, &mut random);

                let selection = kernel.select(&samples, T::real_from_f64(1e-4)).unwrap();

                let points = kernel.points();
                let what = format!("{root}, {n}, {max_terms}, {trial}: {points:?} {selection:?}");
                assert!(!selection.capped, "{what}");
                assert_eq!(points.len() - 1 - kernel.zero_sum() as usize, 1, "{what}");
                // Otherwise rounding errors can choose the second point.
                if trial == 0 && root == 1.0 {
                    assert!(kernel.zero_sum(), "{what}");
                }
            }
        }
    }

    #[test]
    fn samples_with_one_term_take_one_pole_in_both_precisions() {
        for method in METHODS {
            samples_with_one_term_take_one_pole::<f32>(method);
            samples_with_one_term_take_one_pole::<f64>(method);
        }
    }

    /// With two approximants that meet `eps`, the one with the smaller degree
    /// is taken although its error is larger.
    #[test]
    fn the_smaller_degree_is_taken_when_it_meets_eps() {
        for method in METHODS {
            let mut kernel = SupportPoints::<f64>::new(1024, 40, method);
            let samples = sinc::<f64>(1024);
            let mut larger = 0;
            for exponent in 1..=12 {
                let eps = 10f64.powi(-exponent);
                let selection = kernel.select(&samples, eps).unwrap();
                assert!(!selection.capped);
                let errors = [Constraint::Norm, Constraint::ZeroSum]
                    .map(|constraint| kernel.approximant(constraint).unwrap().error);
                assert_eq!(kernel.zero_sum(), errors[1] <= eps, "{eps:e}: {errors:?}");
                larger += (errors[1] <= eps && errors[0] < errors[1]) as usize;
            }
            assert!(larger > 0);
        }
    }

    /// An `eps` that no selection could reach is raised, for the four scalars.
    fn an_eps_below_the_rounding_errors_is_raised<T: TestScalar>(method: SelectionMethod)
    where
        ComplexOf<T>: TestScalar,
    {
        let mut kernel = SupportPoints::<T>::new(1024, 48, method);
        let selection = kernel.select(&sinc(1024), T::real_from_f64(1e-30)).unwrap();
        check_selection(&kernel, selection, 1e-30);
        assert!(!selection.capped, "{selection:?}");
    }

    #[test]
    fn an_eps_below_the_rounding_errors_is_raised_in_all_scalars() {
        for method in METHODS {
            in_all_scalars!(an_eps_below_the_rounding_errors_is_raised, method);
        }
    }

    #[test]
    fn no_point_is_selected_for_a_large_eps_or_for_samples_of_zero() {
        for method in METHODS {
            let mut kernel = SupportPoints::<f64>::new(8, 2, method);
            for (samples, eps, approximant_error) in [([1.0; 8], 1.0, 1.0), ([0.0; 8], 1e-10, 0.0)]
            {
                // The points of a selection before are dropped.
                kernel
                    .select(&[1.0, 2.0, -1.0, 0.5, 3.0, 0.1, 0.2, 0.7], 1e-10)
                    .unwrap();

                let selection = kernel.select(&samples, eps).unwrap();

                let expected = Selection {
                    approximant_error,
                    capped: false,
                };
                assert_eq!(selection, expected);
                assert!(kernel.points().is_empty() && kernel.coordinates().is_empty());
            }
        }
    }

    #[test]
    fn samples_that_are_not_finite_are_an_error() {
        for method in METHODS {
            let mut kernel = SupportPoints::<f32>::new(8, 2, method);
            for value in [f32::NAN, f32::INFINITY, f32::MAX] {
                let result = kernel.select(&[value; 8], 1e-3);

                let stage = Stage::PronyRoots;
                assert_eq!(result, Err(Error::NumericalBreakdown { stage }), "{value}");
            }
            assert!(kernel.select(&[1.0; 8], 1e-3).is_ok());
        }
    }

    /// The DFT is finite here, and the Loewner matrix overflows.
    fn a_selection_whose_loewner_matrix_is_not_finite_is_an_error<T: TestScalar>(
        method: SelectionMethod,
    ) {
        let samples: Vec<T> = (0..64)
            .map(|k| T::from_parts(3e36 * f64::cos(k as f64), 0.0))
            .collect();
        let mut kernel = SupportPoints::<T>::new(64, 10, method);
        assert!(kernel.start(&samples).is_ok());

        let result = kernel.select(&samples, T::real_from_f64(1e-3));

        assert_eq!(result.unwrap_err(), BREAKDOWN);
        // The buffers serve again.
        let samples = vec![T::one_impl(); 64];
        assert!(kernel.select(&samples, T::real_from_f64(1e-3)).is_ok());
    }

    #[test]
    fn a_selection_whose_loewner_matrix_is_not_finite_is_an_error_in_single_precision() {
        for method in METHODS {
            a_selection_whose_loewner_matrix_is_not_finite_is_an_error::<f32>(method);
            a_selection_whose_loewner_matrix_is_not_finite_is_an_error::<Complex<f32>>(method);
        }
    }

    /// Exact sums of `M` terms with the fewest samples allowed, `2 M + 2`.
    ///
    /// For real samples whose selection ends at `M + 2` support points, as it
    /// can for an even `M`, reaching `eps` says nothing about the sum: the
    /// approximant with the weights of sum zero then takes any values at the
    /// `2 M + 2` DFT frequencies. What the test covers there is that the weights
    /// come from the null vector of the wide Loewner matrix.
    fn an_exact_sum_with_the_fewest_samples_reaches_eps<T: TestScalar>(method: SelectionMethod)
    where
        ComplexOf<T>: TestScalar,
    {
        let mut random = Random(121);
        let mut worst = 0.0f64;
        for max_terms in [1, 2, 3, 5, 8] {
            let n = 2 * max_terms + 2;
            let mut kernel = SupportPoints::<T>::new(n, max_terms, method);
            for _ in 0..40 {
                let mut roots = vec![];
                // Real roots, one for an odd number of terms, and pairs for
                // real samples; roots without symmetry for complex ones.
                if !T::IS_REAL {
                    for j in 0..max_terms {
                        let angle = std::f64::consts::TAU * (j as f64 + 0.3 * random.real())
                            / max_terms as f64;
                        roots.push((
                            C64::from_polar(1.0 - 0.1 * random.real().abs(), angle),
                            C64::new(1.0, random.real()),
                        ));
                    }
                } else {
                    if max_terms % 2 == 1 {
                        roots.push((C64::new(0.95 + 0.05 * random.real(), 0.0), C64::ONE));
                    }
                    let pairs = max_terms / 2;
                    for j in 0..pairs {
                        let angle = std::f64::consts::PI * (j as f64 + 1.0 + 0.3 * random.real())
                            / (pairs as f64 + 1.0);
                        let z = C64::from_polar(1.0 - 0.1 * random.real().abs(), angle);
                        let w = C64::new(1.0, random.real());
                        roots.push((z, w));
                        roots.push((z.conj(), w.conj()));
                    }
                }
                let exact: Vec<T> = (0..n)
                    .map(|k| T::from_c64(roots.iter().map(|(z, w)| w * z.powu(k as u32)).sum()))
                    .collect();
                for trial in 0..3 {
                    let samples = samples_of_trial(trial, &exact, &mut random);
                    let eps = EXACT_SUM_TOLERANCE * T::EPSILON;
                    let selection = kernel.select(&samples, T::real_from_f64(eps)).unwrap();
                    assert!(!selection.capped, "{max_terms}: {selection:?}");

                    // As far as the selection gets.
                    let selection = kernel.select(&samples, T::real_from_f64(0.0)).unwrap();
                    worst = worst.max(T::real_to_f64(selection.approximant_error) / T::EPSILON);
                }
            }
        }
        assert_within::<T>(
            &format!("error of exact sums, {method:?}"),
            worst,
            EXACT_SUM_TOLERANCE,
        );
    }

    #[test]
    fn an_exact_sum_with_the_fewest_samples_reaches_eps_in_all_scalars() {
        for method in METHODS {
            in_all_scalars!(an_exact_sum_with_the_fewest_samples_reaches_eps, method);
        }
    }

    /// Selects the support points of samples of `noise`.
    fn select_for_noise<T: TestScalar>(kernel: &mut SupportPoints<T>, samples: &[T]) {
        let selection = kernel.select(samples, T::real_from_f64(1e-4)).unwrap();
        assert!(selection.capped);
    }

    /// The estimate against the bytes held in the first selection, for noise:
    /// not below them, and not far above.
    fn the_storage_is_close_to_what_a_selection_allocates<T: TestScalar>(method: SelectionMethod) {
        let mut random = Random(178);
        for (n, max_terms) in [
            (1000, 1),
            (1000, 10),
            (1000, 47),
            (1000, 100),
            // Almost as many support points as the factorization serves for, and
            // more than that.
            (300, 98),
            (300, 120),
            (1009, 20),
            (4096, 1),
            (4096, 15),
            (4096, 30),
            (10_007, 5),
        ] {
            let samples: Vec<T> = noise(&mut random, n);
            let run = || select_for_noise(&mut SupportPoints::new(n, max_terms, method), &samples);
            // The library of the matrix products keeps a buffer of the size of
            // the cache for each thread, from the first large product on.
            run();
            let peak = allocations::peak_bytes(run);

            let counted = SupportPoints::<T>::storage(n, max_terms, method)
                .bytes()
                .unwrap();

            let ratio = counted as f64 / peak as f64;
            eprintln!("{}, {method:?}, {n}, {max_terms}: {ratio:.2}", T::TAG);
            // The buffers that grow count for up to three times what they need.
            // The share of the FFT is that of a length with large prime factors,
            // and counts for much with a single term.
            let bound = if max_terms == 1 { 6.0 } else { 4.0 };
            assert!(
                (1.0..bound).contains(&ratio),
                "{}, {method:?}, {n}, {max_terms}: {ratio}",
                T::TAG
            );
        }
    }

    /// Of a selection repeated by the same kernel only the approximants are
    /// allocated: their differences, a real number for each DFT frequency
    /// stored, for the last one, the one taken and the one compared with it.
    /// The decompositions of faer allocate buffers of their own, which do not
    /// grow with the samples. There are so many samples that those buffers are
    /// small against a Cauchy column.
    fn a_repeated_selection_keeps_its_buffers<T: TestScalar>(method: SelectionMethod) {
        let n = 100_000;
        let samples: Vec<T> = noise(&mut Random(1781), n);
        let mut kernel = SupportPoints::new(n, 3, method);
        select_for_noise(&mut kernel, &samples);

        let peak = allocations::peak_bytes(|| select_for_noise(&mut kernel, &samples));

        let frequencies = kernel.loewner.len();
        let differences = 3 * frequencies * size_of::<Real<T>>();
        let column = frequencies * size_of::<ComplexOf<T>>();
        eprintln!("{}, {method:?}: {peak} of {differences} + {column}", T::TAG);
        assert!(
            peak <= differences + column / 2,
            "{}, {method:?}: {peak}",
            T::TAG
        );
    }

    #[test]
    fn a_repeated_selection_keeps_its_buffers_in_all_scalars() {
        for method in METHODS {
            in_all_scalars!(a_repeated_selection_keeps_its_buffers, method);
        }
    }

    #[test]
    fn the_storage_is_close_to_what_a_selection_allocates_in_all_scalars() {
        for method in METHODS {
            in_all_scalars!(the_storage_is_close_to_what_a_selection_allocates, method);
        }
    }
}
