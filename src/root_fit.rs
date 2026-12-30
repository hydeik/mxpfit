//! The root fit: the part of a fit that takes the Prony roots as given and
//! finds the weights, and with them the exponential sum, that fit the
//! samples.
//!
//! The solvers [`Esprit`], [`FastEsprit`] and [`Espira`] differ in how they
//! find the Prony roots. What surrounds that step is the same, and here:
//!
//! - the scaling of the samples by a power of two, and that of the weights
//!   back;
//! - the rules for roots that are zero or grow beyond the range of the scalar
//!   (ADR 0009);
//! - the weights, by the solves of [`weights_solve`](crate::weights_solve);
//! - the negative real roots of real samples, which are split into two terms
//!   or discarded, and the refit after a miss (ADR 0007);
//! - the residual (ADR 0010) and the exponential sum.
//!
//! The scaling, the splitting and the sum are ports of the common part of
//! `fast_esprit.hpp` and `esprit.hpp` and of `prony_like_method_common.hpp`,
//! with the departures noted at each.
//!
//! [`Esprit`]: crate::Esprit
//! [`FastEsprit`]: crate::FastEsprit
//! [`Espira`]: crate::Espira

use num_complex::Complex;
use num_traits::{Float, One, Zero};

use crate::error::{Error, Stage};
use crate::exponential_sum::ExponentialSum;
use crate::prony::{ComplexOf, Grid, is_below_normal, real_of, to_complex};
use crate::scalar::{Field, Real, Scalar};
use crate::signal_subspace::restart_accuracy;
use crate::storage::Storage;
use crate::weights_solve::{WeightsPath, WeightsWorkspace};

/// A fit without its negative real Prony roots is a miss when its residual
/// exceeds this multiple of [`restart_accuracy`], and such a root is put back
/// when its term reaches it (ADR 0007).
const MISS_FACTOR: f64 = 100.0;

/// The fit with negative real Prony roots put back is taken when its
/// residual is at most this part of that of the fit without them (ADR 0007).
const ACCEPTED_RESIDUAL_RATIO: f64 = 0.1;

/// The iteration for the weights is given up after this many iterations,
/// whatever the number of Prony roots, and the dense solve follows: an
/// iteration that converges late converges to a poor fit (ADR 0008).
const MAX_WEIGHTS_ITERATIONS: usize = 5;

/// How a root fit obtains the weights, and what it does with the negative
/// real roots of real samples: their exponents have the imaginary part
/// $\pi / \delta$ and no conjugate partner, so their terms are not real. The
/// roots of complex samples are all alike.
#[derive(Clone, Copy, Debug)]
pub(crate) enum RootPolicy<R> {
    /// The weights come from the dense solve, and every negative real root is
    /// split into two terms. The policy of the reference solvers.
    SplitAll,
    /// The weights come from the iteration with the tolerance `eps`, or from
    /// the dense solve when it does not converge. The negative real roots are
    /// discarded, as most of them do not belong to the samples, and put back
    /// and split when the fit without them is a miss (ADR 0007). The policy
    /// of the fast solver.
    RefitAfterMiss {
        /// The accuracy of the fit.
        eps: R,
    },
}

/// What a root fit found.
#[derive(Debug)]
pub(crate) struct RootFitOutcome<T: Scalar> {
    /// The exponential sum, on the scale of the given samples.
    pub(crate) sum: ExponentialSum<Complex<Real<T>>>,
    /// How the weights of the sum were obtained.
    pub(crate) weights_path: WeightsPath,
    /// The number of negative real roots split into two terms in the sum.
    pub(crate) split_roots: usize,
    /// The largest modulus of the difference between the samples and the sum
    /// on the grid, relative to the largest modulus of a sample; infinite
    /// when it is not finite.
    pub(crate) residual: f64,
}

/// The root fit of a solver, with its storage, which grows to the size the
/// largest fit so far needed and is kept.
///
/// A fit takes two steps: [`scale`](Self::scale) takes the samples and lends
/// the scaled ones, from which the solver computes the Prony roots, and
/// [`fit`](Self::fit) takes these.
#[derive(Debug)]
pub(crate) struct RootFit<T: Scalar> {
    /// The power of two of the largest sample: the scaled samples are the
    /// given ones times its inverse.
    power: i32,
    scaled_samples: Vec<T>,
    /// The scaled samples in the complex type.
    complex_samples: Vec<ComplexOf<T>>,
    /// The roots of the fit.
    roots: Vec<ComplexOf<T>>,
    /// Their weights, for the scaled samples.
    weights: Vec<ComplexOf<T>>,
    /// The roots of the refit after a miss: those of `roots` and the negative
    /// real ones, in their order, without those the refit has dropped. Empty
    /// when none was discarded.
    refit_roots: Vec<ComplexOf<T>>,
    solve: WeightsWorkspace<ComplexOf<T>>,
}

/// A solve for the weights that is a candidate for the fit.
struct Candidate<R> {
    path: WeightsPath,
    split_roots: usize,
    /// The largest residual against the scaled samples; `None` when it is not
    /// finite.
    largest_residual: Option<R>,
}

impl<T: Scalar> RootFit<T> {
    /// Empty storage; nothing is allocated.
    pub(crate) fn new() -> Self {
        Self {
            power: 0,
            scaled_samples: Vec::new(),
            complex_samples: Vec::new(),
            roots: Vec::new(),
            weights: Vec::new(),
            refit_roots: Vec::new(),
            solve: WeightsWorkspace::new(),
        }
    }

    /// The large buffers of a fit of `max_terms` terms to `n_samples` samples.
    /// Nothing is allocated.
    pub(crate) fn storage(n_samples: usize, max_terms: usize) -> Storage {
        WeightsWorkspace::<ComplexOf<T>>::storage(n_samples, max_terms)
            // The scaled samples, and those in the complex type.
            .vectors::<T>(1, n_samples)
            .vectors::<ComplexOf<T>>(1, n_samples)
    }

    /// Takes the samples of a fit and returns them times the power of two
    /// that brings the largest to the size one.
    ///
    /// The fits compute norms from squares, which underflow or overflow for
    /// samples that are far from one, and a singular value decomposition fails
    /// for samples close to the largest number of the scalar (issue #96). The
    /// scaling is exact (a subnormal sample apart, which gains no digits by
    /// it), so that the exponents of a fit do not depend on it. The oracle
    /// does not scale.
    ///
    /// # Errors
    ///
    /// [`Error::NumericalBreakdown`] at the stage [`Stage::PronyRoots`] when
    /// a sample is NaN or infinite.
    pub(crate) fn scale(&mut self, samples: &[T]) -> Result<&[T], Error> {
        self.power = power_of_two_of_the_largest(samples).ok_or(Error::NumericalBreakdown {
            stage: Stage::PronyRoots,
        })?;
        self.scaled_samples.clear();
        self.scaled_samples
            .extend(samples.iter().map(|x| x.scalbn(-self.power)));
        Ok(&self.scaled_samples)
    }

    /// Takes `value`, a quantity linear in the scaled samples, back to the
    /// scale of the given ones. It can overflow or underflow.
    pub(crate) fn to_given_scale(&self, value: Real<T>) -> Real<T> {
        Field::scalbn(value, self.power)
    }

    /// Fits the samples of the last call of [`scale`](Self::scale) by the
    /// exponential sum that belongs to `roots`, the Prony roots as they were
    /// computed: one can be zero or infinite, and there can be none.
    ///
    /// A root that is zero is replaced ([`replace_zero_roots`]), and one that
    /// grows beyond the range of the scalar is dropped
    /// ([`retain_representable_growth`]). `policy` says what becomes of the
    /// negative real ones. Without a root left the sum is empty.
    ///
    /// # Errors
    ///
    /// - [`Error::NoConvergence`] at the stage [`Stage::Weights`] when the
    ///   singular value decomposition of the dense solve does not converge;
    /// - [`Error::NumericalBreakdown`] when an exponent (stage
    ///   [`Stage::PronyRoots`]) or a weight (stage [`Stage::Weights`]) of the
    ///   sum is not finite, or the singular value decomposition of the dense
    ///   solve or its matrix (stage [`Stage::Weights`]). A refit that is taken
    ///   and breaks down is an error: the fit before it is known to miss the
    ///   samples.
    pub(crate) fn fit(
        &mut self,
        roots: &[ComplexOf<T>],
        grid: Grid<Real<T>>,
        policy: RootPolicy<Real<T>>,
    ) -> Result<RootFitOutcome<T>, Error> {
        self.complex_samples.clear();
        self.complex_samples
            .extend(self.scaled_samples.iter().map(|&x| to_complex(x)));
        self.roots.clear();
        self.roots.extend_from_slice(roots);
        replace_zero_roots::<T>(&mut self.roots);
        retain_representable_growth::<T>(&mut self.roots, self.scaled_samples.len());

        let Candidate {
            path,
            split_roots,
            largest_residual,
        } = match policy {
            RootPolicy::SplitAll => self.split_all()?,
            RootPolicy::RefitAfterMiss { eps } => self.fit_with_refit(eps)?,
        };
        let sum = exponential_sum::<T>(&self.roots, &self.weights, self.power, grid, split_roots)?;
        Ok(RootFitOutcome {
            sum,
            weights_path: path,
            split_roots,
            residual: relative_residual(largest_residual, &self.scaled_samples),
        })
    }

    /// The fit of [`RootPolicy::SplitAll`]; leaves its weights in `weights`.
    fn split_all(&mut self) -> Result<Candidate<Real<T>>, Error> {
        let mut solved = self.solve.dense_solve(&self.roots, &self.complex_samples)?;
        copy_into(&mut self.weights, solved.weights());
        Ok(Candidate {
            path: solved.path(),
            split_roots: count_negative_real::<T>(&self.roots),
            largest_residual: solved.largest_residual(),
        })
    }

    /// The fit of [`RootPolicy::RefitAfterMiss`]; leaves its roots in `roots`
    /// and its weights in `weights`.
    fn fit_with_refit(&mut self, eps: Real<T>) -> Result<Candidate<Real<T>>, Error> {
        // Port of the part of `prony_roots_on_unit_disk` that drops the
        // negative real roots. The oracle never puts one back.
        self.refit_roots.clear();
        if count_negative_real::<T>(&self.roots) > 0 {
            self.refit_roots.extend_from_slice(&self.roots);
            self.roots.retain(|&z| !is_negative_real::<T>(z));
        }

        let mut solved = self.solve.solve(
            &self.roots,
            &self.complex_samples,
            eps,
            MAX_WEIGHTS_ITERATIONS,
        )?;
        copy_into(&mut self.weights, solved.weights());
        let without = Candidate {
            path: solved.path(),
            split_roots: 0,
            largest_residual: solved.largest_residual(),
        };
        let refit = without
            .largest_residual
            .and_then(|residual| self.refit(eps, residual));
        Ok(refit.unwrap_or(without))
    }

    /// The fit with negative real roots put back, when the fit without them,
    /// whose largest residual is `residual`, is a miss (ADR 0007). The
    /// residuals and the terms are those of the scaled samples.
    ///
    /// `Some` when it is taken: its roots are then in `roots` and its weights
    /// in `weights`. `None`, with `roots` and `weights` as they were, when no
    /// root was discarded, when the fit is no miss, when no term of a root put
    /// back is large enough, when the residual does not fall enough, and when a
    /// solve fails.
    fn refit(&mut self, eps: Real<T>, residual: Real<T>) -> Option<Candidate<Real<T>>> {
        let threshold = real_of::<T>(MISS_FACTOR) * restart_accuracy::<T>(eps);
        if self.refit_roots.is_empty() || residual <= threshold {
            return None;
        }
        let samples = &self.complex_samples[..];
        let is_kept = |z: ComplexOf<T>, weight: ComplexOf<T>| {
            !is_negative_real::<T>(z)
                || largest_modulus_of_term::<T>(z, weight, samples.len()) >= threshold
        };
        let mut solved = self
            .solve
            .solve(&self.refit_roots, samples, eps, MAX_WEIGHTS_ITERATIONS)
            .ok()?;
        debug_assert_eq!(solved.weights().len(), self.refit_roots.len());
        // This solve is the last one unless a root is dropped.
        let mut terms = self.refit_roots.iter().zip(solved.weights());
        if !terms.all(|(&z, &weight)| is_kept(z, weight)) {
            let mut weights = solved.into_weights().iter();
            self.refit_roots
                .retain(|&z| is_kept(z, *weights.next().expect("a weight for every root")));
            if count_negative_real::<T>(&self.refit_roots) == 0 {
                return None;
            }
            solved = self
                .solve
                .solve(&self.refit_roots, samples, eps, MAX_WEIGHTS_ITERATIONS)
                .ok()?;
        }
        let refit_residual = solved.largest_residual()?;
        if refit_residual <= real_of::<T>(ACCEPTED_RESIDUAL_RATIO) * residual {
            copy_into(&mut self.roots, &self.refit_roots);
            copy_into(&mut self.weights, solved.weights());
            Some(Candidate {
                path: solved.path(),
                split_roots: count_negative_real::<T>(&self.roots),
                largest_residual: Some(refit_residual),
            })
        } else {
            None
        }
    }
}

/// Replaces the contents of `to` by `from`, in the storage of `to`.
///
/// The root fit copies and does not swap: with a swap the two buffers would
/// change places, and a repeated fit would grow each to the larger of the
/// sizes.
fn copy_into<V: Copy>(to: &mut Vec<V>, from: &[V]) {
    to.clear();
    to.extend_from_slice(from);
}

/// The number of negative real roots of real samples; zero for a complex
/// scalar.
fn count_negative_real<T: Scalar>(roots: &[ComplexOf<T>]) -> usize {
    if !T::IS_REAL {
        return 0;
    }
    roots.iter().filter(|&&z| is_negative_real::<T>(z)).count()
}

/// The largest modulus of the term of the root `z` with `weight` on a grid of
/// `n_samples` points, $|w| \max(1, |z|^{N-1})$: that of the last value, for a
/// root outside the unit circle.
fn largest_modulus_of_term<T: Scalar>(
    z: ComplexOf<T>,
    weight: ComplexOf<T>,
    n_samples: usize,
) -> Real<T> {
    let last = real_of::<T>((n_samples - 1) as f64);
    weight.abs() * Float::max(Real::<T>::one(), Float::powf(z.abs(), last))
}

/// The power of two $p$ of the largest sample, by the larger of the moduli
/// of its real and imaginary parts, which neither overflows nor underflows:
/// that part is $m \\, 2^p$ with $1 \\le m < 2$. Zero for samples that are
/// all zero, `None` when a sample is NaN or infinite.
fn power_of_two_of_the_largest<T: Scalar>(samples: &[T]) -> Option<i32> {
    let zero = Real::<T>::zero();
    let mut largest = zero;
    for x in samples {
        // A maximum would pass over a NaN.
        if !x.is_finite() {
            return None;
        }
        largest = Float::max(
            largest,
            Float::max(Float::abs(x.real()), Float::abs(x.imag())),
        );
    }
    Some(if largest == zero {
        0
    } else {
        Field::ilogb(largest)
    })
}

/// Replaces the Prony roots with $|z| < \mathrm{MIN\_POSITIVE}$ of the
/// scalar, zero included, by its machine epsilon. The exponent of a zero
/// root is infinite. Whether such a root comes out as zero or as a
/// rounding error is chance, and the term of the replacement leaves a
/// rounding error of its weight in the second sample.
///
/// The replacement is not `MIN_POSITIVE`: the weights are multiplied by
/// $e^{x_0 a}$ with $a = -\ln |z| / \delta$, and would leave the range of
/// the scalar from $x_0$ of about $\pm \delta$ on.
///
/// A departure from the oracle, whose exponent is infinite.
fn replace_zero_roots<T: Scalar>(roots: &mut [ComplexOf<T>]) {
    let replacement =
        <ComplexOf<T> as Field>::from_re_im(<Real<T> as Float>::epsilon(), Real::<T>::zero());
    for z in roots {
        if is_below_normal::<T>(*z) {
            *z = replacement;
        }
    }
}

/// Drops the Prony roots whose growth $|z|^{N-1}$ over the $N$ samples,
/// `n_samples`, exceeds $1 / \mathrm{MIN\_POSITIVE}$ of the scalar, and
/// keeps the others in their order. The bound is that of the range of the
/// scalar, about a quarter of its largest number, and nothing else
/// decides: not the modulus of a root alone, nor the accuracy of the fit
/// (ADR 0009). The growth is compared by its logarithm $(N-1) \ln |z|$,
/// which cannot overflow. A root that is infinite is dropped too.
///
/// A departure from `prony_roots_on_unit_disk` of the oracle, which keeps
/// the roots with $|z| \le 1 + \sqrt{\varepsilon}$.
fn retain_representable_growth<T: Scalar>(roots: &mut Vec<ComplexOf<T>>, n_samples: usize) {
    let last = real_of::<T>((n_samples - 1) as f64);
    let bound = -Float::ln(Real::<T>::min_positive_value());
    roots.retain(|z| {
        // A product that is NaN keeps the root: that of a root that is
        // NaN, whose exponent is a breakdown and not a term to leave out
        // in silence. No root is zero here, see `replace_zero_roots`.
        let exceeds = last * Float::ln(z.abs()) > bound;
        !exceeds
    });
}

/// Whether the Prony root `z` of real samples is a negative real number.
fn is_negative_real<T: Scalar>(z: ComplexOf<T>) -> bool {
    z.real() < Real::<T>::zero() && Float::abs(z.imag()) < <Real<T> as Float>::epsilon()
}

/// The exponential sum that belongs to the Prony roots `roots` and the
/// `weights` of their powers, on the sampling grid `grid`: the exponents
/// $a_j = -\log z_j / \delta$ and the weights $w_j e^{x_0 a_j}$, since the
/// sample $k$ is $\sum_j (w_j e^{-a_j x_0}) \, z_j^k$. The weights are
/// multiplied by $2^s$ as well, for `weight_power` $s$: for a fit of samples
/// that were scaled by $2^{-s}$. That product is exact unless a weight
/// overflows or becomes subnormal, and it is taken first where it is exact,
/// so that the sum is the one of the samples before they were scaled, bit
/// for bit.
///
/// The oracle scales the weights by $e^{-x_0 a_j}$ instead, which is a
/// defect: its sum misses the samples unless $x_0 = 0$, the only case its
/// examples and the fixtures have.
///
/// `split_roots` is the number of negative real roots to split: all of them,
/// or zero to split none. A root that is split becomes the two terms with the
/// exponents $(-\log |z| \mp i \pi) / \delta$ and half the weight each, so
/// that the sum stays real on the grid. Port of
/// `gen_prony_like_method_result::create`.
///
/// # Errors
///
/// [`Error::NumericalBreakdown`] when an exponent (stage
/// [`Stage::PronyRoots`]) or a weight (stage [`Stage::Weights`]) is not
/// finite.
fn exponential_sum<T: Scalar>(
    roots: &[ComplexOf<T>],
    weights: &[ComplexOf<T>],
    weight_power: i32,
    grid: Grid<Real<T>>,
    split_roots: usize,
) -> Result<ExponentialSum<Complex<Real<T>>>, Error> {
    debug_assert_eq!(roots.len(), weights.len());
    let zero = Real::<T>::zero();
    let Grid { x0, delta } = grid;
    let split = split_roots > 0;
    // `w exp(x0 a)`
    let shifted =
        |w: Complex<Real<T>>, a: Complex<Real<T>>| w * Complex::new(x0 * a.re, x0 * a.im).exp();
    // `2^s w`
    let scaled = |w: Complex<Real<T>>| {
        Complex::new(
            Field::scalbn(w.re, weight_power),
            Field::scalbn(w.im, weight_power),
        )
    };
    // `2^s w exp(x0 a)`, with the power of two on the factor it leaves in
    // the normal numbers: where the weight of the samples as they were
    // given is one, this is the product the fit of those samples takes. A
    // weight in the range of the scalar must not be lost to a factor that
    // is not, so a product that left the normal numbers is taken once more
    // with the exponential function in two halves around the power of two.
    let normal = |w: Complex<Real<T>>| Float::max(Float::abs(w.re), Float::abs(w.im)).is_normal();
    let scaled_and_shifted = |w: Complex<Real<T>>, a: Complex<Real<T>>| {
        let first = scaled(w);
        let direct = if normal(first) {
            shifted(first, a)
        } else {
            scaled(shifted(w, a))
        };
        if normal(direct) {
            return direct;
        }
        let half = real_of::<T>(0.5) * x0;
        let half_shift = Complex::new(half * a.re, half * a.im).exp();
        let by_halves = scaled(w * half_shift) * half_shift;
        if normal(by_halves) { by_halves } else { direct }
    };

    let n_terms = roots.len() + split_roots;
    let mut exponents = Vec::with_capacity(n_terms);
    let mut sum_weights = Vec::with_capacity(n_terms);
    for (&z, &w) in roots.iter().zip(weights) {
        let w = Complex::new(w.real(), w.imag());
        if split && is_negative_real::<T>(z) {
            let pi = <Real<T> as Float>::atan(Real::<T>::one()) * real_of::<T>(4.0);
            let a = Complex::new(-Float::ln(-z.real()) / delta, -pi / delta);
            let half = real_of::<T>(0.5);
            let w = scaled_and_shifted(Complex::new(half * w.re, half * w.im), a);
            exponents.extend([a, a.conj()]);
            sum_weights.extend([w, w.conj()]);
        } else {
            // -log(z) / delta
            let a = Complex::new(-Float::ln(z.abs()) / delta, -z.arg() / delta);
            exponents.push(a);
            // The oracle leaves the weights as they are for `x0 = 0`, unless
            // it splits a root.
            sum_weights.push(if x0 == zero && !split {
                scaled(w)
            } else {
                scaled_and_shifted(w, a)
            });
        }
    }

    let finite = |z: &Complex<Real<T>>| Float::is_finite(z.re) && Float::is_finite(z.im);
    let breakdown = |stage| Error::NumericalBreakdown { stage };
    if !exponents.iter().all(finite) {
        return Err(breakdown(Stage::PronyRoots));
    }
    if !sum_weights.iter().all(finite) {
        return Err(breakdown(Stage::Weights));
    }
    Ok(ExponentialSum::from_finite_parts(exponents, sum_weights))
}

/// The residual of a root fit: `largest_residual`, the largest modulus of the
/// difference between the samples and the sum, or `None` when a difference is
/// not finite, relative to the largest modulus of `samples`, the scaled samples
/// of the fit.
///
/// It is 0 for a sum without a difference, also when the samples are all zero
/// and there is no size to relate it to, and 1 for the empty sum of other
/// samples, which misses each by the sample itself.
fn relative_residual<T: Scalar>(largest_residual: Option<Real<T>>, samples: &[T]) -> f64 {
    if largest_residual == Some(Real::<T>::zero()) {
        return 0.0;
    }
    let largest_sample = samples
        .iter()
        .fold(Real::<T>::zero(), |largest, x| Float::max(largest, x.abs()));
    largest_residual
        .and_then(|residual| <f64 as num_traits::NumCast>::from(residual / largest_sample))
        .filter(|residual| residual.is_finite())
        .unwrap_or(f64::INFINITY)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::allocations;
    use crate::test_support::{C64, Random, TestScalar, in_all_scalars, noise};

    macro_rules! in_real_scalars {
        ($test:ident) => {
            $test::<f32>();
            $test::<f64>();
        };
    }

    /// The accuracy of the tests of ADR 0007: above $u^{3/4}$ in every scalar,
    /// so that the threshold of a miss is `THRESHOLD`.
    const EPS: f64 = 1.0e-4;
    const THRESHOLD: f64 = 1.0e-2;
    const N_SAMPLES: usize = 32;

    fn root<T: TestScalar>(re: f64, im: f64) -> ComplexOf<T> {
        <ComplexOf<T> as Field>::from_re_im(T::real_from_f64(re), T::real_from_f64(im))
    }

    fn real_roots<T: TestScalar>(roots: &[f64]) -> Vec<ComplexOf<T>> {
        roots.iter().map(|&z| root::<T>(z, 0.0)).collect()
    }

    fn grid<T: TestScalar>(x0: f64, delta: f64) -> Grid<Real<T>> {
        Grid {
            x0: T::real_from_f64(x0),
            delta: T::real_from_f64(delta),
        }
    }

    /// The samples `sum_j w_j z_j^k` for the pairs `(z_j, w_j)` of `terms`.
    fn samples<T: TestScalar>(terms: &[(f64, f64)]) -> Vec<T> {
        (0..N_SAMPLES as i32)
            .map(|k| T::from_parts(terms.iter().map(|&(z, w)| w * z.powi(k)).sum(), 0.0))
            .collect()
    }

    fn refit_policy<T: TestScalar>() -> RootPolicy<Real<T>> {
        RootPolicy::RefitAfterMiss {
            eps: T::real_from_f64(EPS),
        }
    }

    fn policies<T: TestScalar>() -> [RootPolicy<Real<T>>; 2] {
        [RootPolicy::SplitAll, refit_policy::<T>()]
    }

    /// The fit of `samples` with `roots` on the grid $x_k = k$.
    fn fit<T: TestScalar>(
        samples: &[T],
        roots: &[f64],
        policy: RootPolicy<Real<T>>,
    ) -> RootFitOutcome<T> {
        let mut root_fit = RootFit::new();
        root_fit.scale(samples).unwrap();
        root_fit
            .fit(&real_roots::<T>(roots), grid::<T>(0.0, 1.0), policy)
            .unwrap()
    }

    fn widen<T: TestScalar>(values: &[Complex<Real<T>>]) -> Vec<C64> {
        let part = |x| T::real_to_f64(x);
        values
            .iter()
            .map(|z| C64::new(part(z.re), part(z.im)))
            .collect()
    }

    fn exponents<T: TestScalar>(fitted: &RootFitOutcome<T>) -> Vec<C64> {
        widen::<T>(fitted.sum.parts().0)
    }

    fn weights<T: TestScalar>(fitted: &RootFitOutcome<T>) -> Vec<C64> {
        widen::<T>(fitted.sum.parts().1)
    }

    fn assert_close<T: TestScalar>(found: &[C64], expected: &[C64]) {
        assert_eq!(found.len(), expected.len(), "{}", T::TAG);
        for (a, b) in found.iter().zip(expected) {
            let tolerance = 1.0e3 * T::EPSILON * b.norm().max(1.0);
            assert!((a - b).norm() <= tolerance, "{}: {a} for {b}", T::TAG);
        }
    }

    /// A power of two in the samples goes into the weights, exactly, and
    /// nowhere else.
    fn a_power_of_two_in_the_samples_goes_into_the_weights<T: TestScalar>() {
        let given = samples::<T>(&[(0.9, 1.5), (0.5, -0.25)]);
        let roots = real_roots::<T>(&[0.9, 0.5]);
        // Far beyond the range where the squares of the samples are finite.
        let power = if T::EPSILON > 1.0e-10 { 100 } else { 1000 };
        for policy in policies::<T>() {
            let base = fit(&given, &[0.9, 0.5], policy);
            assert_close::<T>(&weights(&base), &[1.5.into(), (-0.25).into()]);
            for p in [-power, power] {
                let factor = 2.0f64.powi(p);
                let scaled: Vec<T> = given.iter().map(|x| x.scalbn(p)).collect();
                let mut root_fit = RootFit::new();

                // The largest of the samples is 1.25.
                assert_eq!(root_fit.scale(&scaled).unwrap(), given, "{}", T::TAG);
                let one = root_fit.to_given_scale(Real::<T>::one());
                assert_eq!(T::real_to_f64(one), factor, "{}", T::TAG);
                let fitted = root_fit.fit(&roots, grid::<T>(0.0, 1.0), policy).unwrap();

                assert_eq!(exponents(&fitted), exponents(&base), "{}", T::TAG);
                let expected: Vec<C64> = weights(&base).iter().map(|w| w * factor).collect();
                assert_eq!(weights(&fitted), expected, "{}", T::TAG);
                assert_eq!(fitted.residual, base.residual, "{}", T::TAG);
            }
        }
    }

    #[test]
    fn a_power_of_two_in_the_samples_goes_into_the_weights_in_all_scalars() {
        in_all_scalars!(a_power_of_two_in_the_samples_goes_into_the_weights);
    }

    fn samples_that_are_not_finite_are_a_breakdown<T: TestScalar>() {
        for value in [f64::NAN, f64::INFINITY] {
            let mut given = samples::<T>(&[(0.9, 1.0)]);
            given[3] = T::from_parts(value, 0.0);

            let result = RootFit::new().scale(&given).map(|_| ());

            let stage = Stage::PronyRoots;
            assert_eq!(result, Err(Error::NumericalBreakdown { stage }));
        }
    }

    #[test]
    fn samples_that_are_not_finite_are_a_breakdown_in_all_scalars() {
        in_all_scalars!(samples_that_are_not_finite_are_a_breakdown);
    }

    /// The weights are those of the function of $x$, not of the index: the
    /// samples of $3 e^{-x/2}$ from any `x0` on have the weight 3.
    fn the_weights_are_shifted_by_the_origin_of_the_grid<T: TestScalar>() {
        let delta = 0.25;
        for x0 in [-2.0, 0.0, 4.0] {
            let given: Vec<T> = (0..N_SAMPLES)
                .map(|k| T::from_parts(3.0 * (-0.5 * (x0 + delta * k as f64)).exp(), 0.0))
                .collect();
            for policy in policies::<T>() {
                let mut root_fit = RootFit::new();
                root_fit.scale(&given).unwrap();
                let roots = real_roots::<T>(&[(-0.5 * delta).exp()]);

                let fitted = root_fit.fit(&roots, grid::<T>(x0, delta), policy).unwrap();

                assert_close::<T>(&exponents(&fitted), &[0.5.into()]);
                assert_close::<T>(&weights(&fitted), &[3.0.into()]);
            }
        }
    }

    #[test]
    fn the_weights_are_shifted_by_the_origin_of_the_grid_in_all_scalars() {
        in_all_scalars!(the_weights_are_shifted_by_the_origin_of_the_grid);
    }

    /// The root $-1/2$ of the weight 1 is split into the exponents
    /// $\ln 2 \mp i \pi$ with half the weight each for real samples, and is a
    /// root like any other for complex ones. Both policies agree, as the fit
    /// without the root is a miss.
    fn a_negative_real_root_of_real_samples_is_split<T: TestScalar>() {
        use std::f64::consts::{LN_2, PI};
        let given = samples::<T>(&[(1.0, 0.75), (-0.5, 1.0)]);
        for policy in policies::<T>() {
            let fitted = fit(&given, &[1.0, -0.5], policy);

            assert!(fitted.residual < 1.0e3 * T::EPSILON, "{}", T::TAG);
            if T::IS_REAL {
                assert_eq!(fitted.split_roots, 1);
                let pair = [C64::new(LN_2, -PI), C64::new(LN_2, PI)];
                assert_close::<T>(&exponents(&fitted), &[0.0.into(), pair[0], pair[1]]);
                assert_close::<T>(&weights(&fitted), &[0.75.into(), 0.5.into(), 0.5.into()]);
            } else {
                assert_eq!(fitted.split_roots, 0);
                // `-i arg(z)`, for the root whose imaginary part is `+0`.
                assert_close::<T>(&exponents(&fitted), &[0.0.into(), C64::new(LN_2, -PI)]);
                assert_close::<T>(&weights(&fitted), &[0.75.into(), 1.0.into()]);
            }
        }
    }

    #[test]
    fn a_negative_real_root_of_real_samples_is_split_in_all_scalars() {
        in_all_scalars!(a_negative_real_root_of_real_samples_is_split);
    }

    /// Weights 4 and -3 that cancel to samples of at most 1.4: scaled back to
    /// samples of half the largest number, a weight overflows.
    fn a_weight_that_overflows_on_scaling_back_is_a_breakdown<T: TestScalar>() {
        let unit = samples::<T>(&[(0.9, 4.0), (0.8, -3.0)]);
        let largest = T::real_to_f64(Real::<T>::max_value());
        for policy in policies::<T>() {
            let mut root_fit = RootFit::new();
            let mut fit_of_size = |size: f64| {
                let given: Vec<T> = unit
                    .iter()
                    .map(|x| T::from_c64(x.to_c64() * size))
                    .collect();
                root_fit.scale(&given).unwrap();
                root_fit.fit(&real_roots::<T>(&[0.9, 0.8]), grid::<T>(0.0, 1.0), policy)
            };

            let stage = Stage::Weights;
            assert_eq!(
                fit_of_size(largest / 2.0).unwrap_err(),
                Error::NumericalBreakdown { stage },
                "{}",
                T::TAG
            );
            // The weights are in range for smaller samples, and the storage
            // is usable after the error.
            let fitted = fit_of_size(largest / 8.0).unwrap();
            assert!(fitted.residual < 1.0e3 * T::EPSILON, "{}", T::TAG);
        }
    }

    #[test]
    fn a_weight_that_overflows_on_scaling_back_is_a_breakdown_in_all_scalars() {
        in_all_scalars!(a_weight_that_overflows_on_scaling_back_is_a_breakdown);
    }

    /// A constant fits the samples 6 and 2 by their mean 4 and misses both by
    /// 2, a third of the larger. The empty sum misses them by all.
    fn the_residual_is_relative_to_the_largest_sample<T: TestScalar>() {
        let given = [T::from_parts(6.0, 0.0), T::from_parts(2.0, 0.0)];
        for policy in policies::<T>() {
            let constant = fit(&given, &[1.0], policy);
            let empty = fit(&given, &[], policy);

            assert_close::<T>(&weights(&constant), &[4.0.into()]);
            assert_close::<T>(&[constant.residual.into()], &[(1.0 / 3.0).into()]);
            assert_eq!(exponents(&empty).len(), 0);
            assert_eq!(empty.residual, 1.0);
        }
    }

    #[test]
    fn the_residual_is_relative_to_the_largest_sample_in_all_scalars() {
        in_all_scalars!(the_residual_is_relative_to_the_largest_sample);
    }

    /// Samples that are all zero are fitted by any roots, with weights of
    /// zero, and by none: the residual is zero, not a quotient of zeros.
    fn samples_that_are_all_zero_are_fitted_exactly<T: TestScalar>() {
        let given = samples::<T>(&[]);
        for policy in policies::<T>() {
            for roots in [&[][..], &[0.9, 0.5]] {
                let fitted = fit(&given, roots, policy);

                assert_eq!(exponents(&fitted).len(), roots.len(), "{}", T::TAG);
                assert_eq!(weights(&fitted), vec![C64::new(0.0, 0.0); roots.len()]);
                assert_eq!(fitted.residual, 0.0, "{}", T::TAG);
                assert_eq!(fitted.split_roots, 0, "{}", T::TAG);
            }
        }
    }

    #[test]
    fn samples_that_are_all_zero_are_fitted_exactly_in_all_scalars() {
        in_all_scalars!(samples_that_are_all_zero_are_fitted_exactly);
    }

    /// The roots are taken as they were computed: a zero root becomes the
    /// machine epsilon, and one that grows beyond the range of the scalar, or
    /// is infinite, is dropped.
    fn zero_and_growing_roots_are_replaced_and_dropped<T: TestScalar>() {
        // The samples of a zero root: an impulse, on top of a constant.
        let mut given = vec![T::from_parts(1.0, 0.0); N_SAMPLES];
        given[0] = T::from_parts(1.5, 0.0);
        for policy in policies::<T>() {
            let fitted = fit(&given, &[1.0e30, 0.0, 1.0, f64::INFINITY], policy);

            let zero_root = C64::from(-T::EPSILON.ln());
            assert_close::<T>(&exponents(&fitted), &[zero_root, 0.0.into()]);
            assert_close::<T>(&weights(&fitted), &[0.5.into(), 1.0.into()]);
        }
    }

    #[test]
    fn zero_and_growing_roots_are_replaced_and_dropped_in_all_scalars() {
        in_all_scalars!(zero_and_growing_roots_are_replaced_and_dropped);
    }

    /// The first criterion of ADR 0007: the residual of the fit without the
    /// negative real root, which is about the amplitude of its term, exceeds
    /// the threshold.
    fn a_root_is_put_back_only_after_a_miss<T: TestScalar>() {
        for (amplitude, miss) in [(0.5 * THRESHOLD, false), (2.0 * THRESHOLD, true)] {
            let given = samples::<T>(&[(0.9, 1.0), (-1.0, amplitude)]);

            let fitted = fit(&given, &[0.9, -1.0], refit_policy::<T>());

            assert_eq!(fitted.split_roots, usize::from(miss), "{}", T::TAG);
            assert_eq!(exponents(&fitted).len(), if miss { 3 } else { 1 });
            if miss {
                assert!(fitted.residual < 1.0e3 * T::EPSILON, "{}", T::TAG);
            } else {
                let ratio = fitted.residual / amplitude;
                assert!((0.5..1.5).contains(&ratio), "{}: {ratio}", T::TAG);
            }
        }
    }

    #[test]
    fn a_root_is_put_back_only_after_a_miss_in_the_real_scalars() {
        in_real_scalars!(a_root_is_put_back_only_after_a_miss);
    }

    /// The first criterion looks at the residual and not at the term: here the
    /// term reaches the threshold in the first sample, where the replacement of
    /// a zero root takes it up, and leaves half of it in the second.
    fn a_fit_that_is_no_miss_stands_whatever_the_term<T: TestScalar>() {
        for (amplitude, miss) in [(1.5 * THRESHOLD, false), (3.0 * THRESHOLD, true)] {
            let given = samples::<T>(&[(0.9, 1.0), (-0.5, amplitude)]);

            let fitted = fit(&given, &[0.9, 0.0, -0.5], refit_policy::<T>());

            assert_eq!(fitted.split_roots, usize::from(miss), "{}", T::TAG);
        }
    }

    #[test]
    fn a_fit_that_is_no_miss_stands_whatever_the_term_in_the_real_scalars() {
        in_real_scalars!(a_fit_that_is_no_miss_stands_whatever_the_term);
    }

    /// The second criterion: of the roots put back after a miss, here one
    /// caused by the root -1, those are kept whose term reaches the threshold
    /// anywhere on the grid.
    fn a_root_is_kept_when_its_term_reaches_the_threshold<T: TestScalar>() {
        // The root and the largest value of its term.
        for (z, term, kept) in [
            (-0.5, 0.5 * THRESHOLD, false),
            (-0.5, 2.0 * THRESHOLD, true),
            // A weight far below the threshold, of a term that grows.
            (-1.2, 0.5 * THRESHOLD, false),
            (-1.2, 2.0 * THRESHOLD, true),
        ] {
            let growth = f64::abs(z).powi(N_SAMPLES as i32 - 1).max(1.0);
            let given = samples::<T>(&[(0.9, 1.0), (-1.0, 0.3), (z, term / growth)]);

            let fitted = fit(&given, &[z, 0.9, -1.0], refit_policy::<T>());

            let what = format!("{}: {z}, {term}", T::TAG);
            assert_eq!(fitted.split_roots, 1 + usize::from(kept), "{what}");
            assert_eq!(exponents(&fitted).len(), if kept { 5 } else { 3 }, "{what}");
            // The weights belong to the roots that are left.
            let bound = if kept { 1.0e3 * T::EPSILON } else { term };
            assert!(fitted.residual < bound, "{what}: {}", fitted.residual);
        }
    }

    #[test]
    fn a_root_is_kept_when_its_term_reaches_the_threshold_in_the_real_scalars() {
        in_real_scalars!(a_root_is_kept_when_its_term_reaches_the_threshold);
    }

    /// The third criterion: the refit is taken when its residual is at most
    /// one tenth of that before. The samples have a term $\cos(\pi k / 2)$
    /// whose roots are not given and which stays in the residual of both.
    /// Otherwise the fit without the root stands as it is.
    fn a_refit_is_taken_when_the_residual_falls_to_a_tenth<T: TestScalar>() {
        let amplitude = 0.3;
        // The residuals are about `rest` and `amplitude + rest`.
        for (rest, taken) in [(0.02, true), (0.05, false)] {
            let mut given = samples::<T>(&[(0.9, 1.0), (-1.0, amplitude)]);
            for (k, x) in given.iter_mut().enumerate().step_by(2) {
                *x += T::from_parts(if k % 4 == 0 { rest } else { -rest }, 0.0);
            }
            let without = fit(&given, &[0.9], refit_policy::<T>());

            let fitted = fit(&given, &[0.9, -1.0], refit_policy::<T>());

            assert_eq!(fitted.split_roots, usize::from(taken), "{}", T::TAG);
            if taken {
                assert!(fitted.residual <= 0.1 * without.residual, "{}", T::TAG);
            } else {
                assert_eq!(exponents(&fitted), exponents(&without), "{}", T::TAG);
                assert_eq!(weights(&fitted), weights(&without), "{}", T::TAG);
                assert_eq!(fitted.weights_path, without.weights_path, "{}", T::TAG);
                assert_eq!(fitted.residual, without.residual, "{}", T::TAG);
            }
        }
    }

    #[test]
    fn a_refit_is_taken_when_the_residual_falls_to_a_tenth_in_the_real_scalars() {
        in_real_scalars!(a_refit_is_taken_when_the_residual_falls_to_a_tenth);
    }

    /// A repeated fit allocates the exponents and the weights of its sum and
    /// nothing else, also with a refit that solves twice more, and whether it
    /// is taken or not.
    fn a_repeated_fit_allocates_only_the_sum<T: TestScalar>() {
        let policy = refit_policy::<T>();
        let roots = real_roots::<T>(&[0.9, -1.0, -0.5]);
        let mut rest = samples::<T>(&[(0.9, 1.0), (-1.0, 0.3)]);
        rest[5] += T::from_parts(0.2, 0.0);
        for (given, split_roots) in [
            (samples::<T>(&[(0.9, 1.0), (-1.0, 0.3)]), 1),
            (samples::<T>(&[(0.9, 1.0)]), 0),
            (rest, 0),
        ] {
            let mut root_fit = RootFit::new();
            let mut run = || {
                root_fit.scale(&given).unwrap();
                let fitted = root_fit.fit(&roots, grid::<T>(0.0, 1.0), policy).unwrap();
                assert!(matches!(
                    fitted.weights_path,
                    WeightsPath::ConjugateGradient { .. }
                ));
                assert_eq!(fitted.split_roots, if T::IS_REAL { split_roots } else { 0 });
            };
            run();

            assert_eq!(allocations::count(run), 2, "{}", T::TAG);
        }
    }

    #[test]
    fn a_repeated_fit_allocates_only_the_sum_in_all_scalars() {
        in_all_scalars!(a_repeated_fit_allocates_only_the_sum);
    }

    /// The bound on the growth of a root is `1 / MIN_POSITIVE` of the scalar,
    /// for every number of samples and every angle of the root; the angles
    /// include that of a negative real root, which is not discarded here.
    fn roots_are_kept_up_to_the_growth_the_scalar_can_hold<T: TestScalar>() {
        let ln_bound = -T::real_to_f64(Real::<T>::min_positive_value()).ln();
        for n_samples in [2, 64, 4096] {
            // The logarithm of the growth, relative to that of the bound.
            let root = |ratio: f64, angle: f64| {
                let modulus = (ratio * ln_bound / (n_samples - 1) as f64).exp();
                let z = C64::from_polar(modulus, angle);
                <ComplexOf<T> as Field>::from_re_im(T::real_from_f64(z.re), T::real_from_f64(z.im))
            };
            for angle in [0.0, 0.7, std::f64::consts::PI] {
                let kept = [root(-3.0, angle), root(0.0, angle), root(0.99, angle)];
                let mut roots = vec![kept[0], root(1.01, angle), kept[1], kept[2]];

                retain_representable_growth::<T>(&mut roots, n_samples);

                assert_eq!(
                    roots,
                    kept,
                    "{}: {n_samples} samples, angle {angle}",
                    T::TAG
                );
            }
        }
    }

    /// Zero and the roots below the normal numbers are replaced, also a
    /// negative one, which is then no negative real root; those from
    /// `MIN_POSITIVE` on are not touched.
    fn a_root_below_the_normal_numbers_is_replaced_by_epsilon<T: TestScalar>() {
        let tiny = T::real_to_f64(Real::<T>::min_positive_value());
        let root = |re: f64, im: f64| {
            <ComplexOf<T> as Field>::from_re_im(T::real_from_f64(re), T::real_from_f64(im))
        };
        let epsilon = root(T::EPSILON, 0.0);
        let unchanged = [
            root(tiny, 0.0),
            root(-tiny, 0.0),
            root(0.0, tiny),
            root(1.0e-17, 0.0),
            root(-0.5, 0.5),
        ];
        let mut roots = vec![
            root(0.0, 0.0),
            root(-0.0, -0.0),
            root(0.5 * tiny, 0.0),
            root(-0.5 * tiny, 0.0),
            root(0.5 * tiny, -0.5 * tiny),
        ];
        roots.extend(unchanged);

        replace_zero_roots::<T>(&mut roots);

        assert_eq!(roots[..5], [epsilon; 5], "{}", T::TAG);
        assert_eq!(roots[5..], unchanged, "{}", T::TAG);
    }

    #[test]
    fn a_root_below_the_normal_numbers_is_replaced_by_epsilon_in_all_scalars() {
        in_all_scalars!(a_root_below_the_normal_numbers_is_replaced_by_epsilon);
    }

    #[test]
    fn roots_are_kept_up_to_the_growth_the_scalar_can_hold_in_all_scalars() {
        in_all_scalars!(roots_are_kept_up_to_the_growth_the_scalar_can_hold);
    }

    /// A sum whose values overflow on the grid has the residual infinity. So
    /// has one whose quotient by the largest sample overflows, which the
    /// scaled samples of a fit do not lead to.
    fn a_residual_that_is_not_finite_is_infinite<T: TestScalar>() {
        let samples = [T::from_parts(0.0, 0.0), T::from_parts(-0.5, 0.0)];
        let largest = Real::<T>::max_value();

        assert_eq!(relative_residual(None, &samples), f64::INFINITY);
        assert_eq!(relative_residual(Some(largest), &samples), f64::INFINITY);
        let residual = T::real_from_f64(0.125);
        assert_eq!(relative_residual(Some(residual), &samples), 0.25);
    }

    #[test]
    fn a_residual_that_is_not_finite_is_infinite_in_all_scalars() {
        in_all_scalars!(a_residual_that_is_not_finite_is_infinite);
    }

    /// An infinite root, which ESPIRA-I can give, has a growth beyond every
    /// bound, whatever its angle.
    fn an_infinite_root_is_dropped<T: TestScalar>() {
        let (infinity, zero) = (Real::<T>::infinity(), Real::<T>::zero());
        let root = |re, im| <ComplexOf<T> as Field>::from_re_im(re, im);
        let one = root(Real::<T>::one(), zero);
        let mut roots = vec![root(infinity, zero), one, root(-infinity, infinity)];

        retain_representable_growth::<T>(&mut roots, 4);

        assert_eq!(roots, [one]);
    }

    #[test]
    fn an_infinite_root_is_dropped_in_all_scalars() {
        in_all_scalars!(an_infinite_root_is_dropped);
    }

    /// The estimate against the bytes held after a fit whose weights come from
    /// the dense solve: with many terms and with one, for which the samples
    /// count.
    fn the_storage_is_close_to_what_is_held<T: TestScalar>() {
        for (n_samples, terms) in [(1000, 100), (1000, 300), (100_000, 1)] {
            let roots: Vec<_> = (0..terms)
                .map(|k| {
                    let turn = (k as f64 + 0.3) / terms as f64;
                    let z = C64::from_polar(0.999, std::f64::consts::TAU * turn);
                    root::<T>(z.re, z.im)
                })
                .collect();
            let samples: Vec<T> = noise(&mut Random(1621), n_samples);
            let grid = Grid {
                x0: Real::<T>::zero(),
                delta: Real::<T>::one(),
            };
            let policy = RootPolicy::RefitAfterMiss {
                eps: Real::<T>::epsilon(),
            };

            let run = || {
                let mut root_fit = RootFit::<T>::new();
                root_fit.scale(&samples).unwrap();
                let fitted = root_fit.fit(&roots, grid, policy).unwrap();
                assert!(matches!(fitted.weights_path, WeightsPath::Dense { .. }));
                root_fit
            };
            // The library of the matrix products keeps a buffer of the size of
            // the cache for each thread, from the first large product on.
            drop(run());
            let held = allocations::held_bytes(run);

            let counted = RootFit::<T>::storage(n_samples, terms).bytes().unwrap();
            let ratio = counted as f64 / held as f64;
            eprintln!("{}, {n_samples}, {terms}: {ratio:.3}", T::TAG);
            assert!(
                (0.9..1.1).contains(&ratio),
                "{}, {n_samples}, {terms}: {ratio}",
                T::TAG
            );
        }
    }

    #[test]
    fn the_storage_is_close_to_what_is_held_in_all_scalars() {
        in_all_scalars!(the_storage_is_close_to_what_is_held);
    }
}
