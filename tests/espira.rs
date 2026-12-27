//! The fits by `Espira`, used as a downstream crate uses it.
//!
//! The oracle has no ESPIRA. What counts as right are sums whose Prony roots
//! and weights are known, a few functions with a bound on the residual, and
//! properties that hold exactly. `Esprit` and `FastEsprit` are no reference
//! here: which solver is the better one depends on the samples.

use mxpfit::{Complex, Error, Espira, EspiraFitInfo, EspiraVariant, Grid, Parameter, Real, Stage};

/// The solver is `Send` for the four scalars; checked when the test is
/// compiled.
const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<Espira<f32>>();
    assert_send::<Espira<Complex<f32>>>();
    assert_send::<Espira<f64>>();
    assert_send::<Espira<Complex<f64>>>();
    assert_send::<EspiraFitInfo>();
};

#[macro_use]
mod common;
use common::{
    C64, DELTA, N, Random, Sample, Wide, X0, assert_residual_is,
    assert_weights_are_scaled_by_a_power_of_two, eps, far_right, grid, known_samples, known_terms,
    non_finite_samples, real_modes, relative_error, relative_error_on_grid, two_modes, unit_grid,
    widened,
};

for_all_scalars!(
    known_sums_are_recovered,
    a_constant_and_a_decaying_mode_are_recovered,
    roots_on_and_near_the_dft_frequencies_are_recovered,
    constant_samples_have_one_term,
    exact_sums_with_the_fewest_samples_are_fitted,
    there_are_at_most_as_many_roots_as_the_maximum_number_of_terms,
    an_accuracy_below_the_lowest_one_is_raised,
    a_fit_is_capped_when_the_accuracy_needs_more_terms,
    analytic_functions_are_fitted,
    a_mode_whose_growth_exceeds_the_range_of_the_scalar_is_dropped_without_an_error,
    an_impulse_in_the_first_sample_is_fitted_wherever_the_grid_starts,
    samples_of_another_length_are_rejected,
    an_invalid_accuracy_or_grid_is_rejected,
    a_non_finite_sample_is_rejected_with_its_index,
    fit_unchecked_skips_only_the_scan_of_the_samples,
    fit_unchecked_ends_in_a_breakdown_on_non_finite_samples,
    weights_that_are_not_finite_are_a_breakdown,
    the_solver_stays_usable_after_an_error,
    last_fit_reports_the_last_successful_fit,
    the_residual_reported_is_that_of_the_sum_returned,
    the_empty_sum_is_fitted_without_a_support_point,
    samples_of_every_size_are_fitted,
    a_power_of_two_in_the_samples_changes_only_the_weights_and_those_exactly,
    a_maximum_number_of_terms_out_of_range_is_rejected,
    dimensions_whose_storage_is_too_large_are_rejected,
);

for_real_scalars!(
    the_exponents_of_real_samples_are_real_or_in_conjugate_pairs,
    a_negative_real_root_is_split_and_counts_once,
);

const VARIANTS: [EspiraVariant; 2] = [EspiraVariant::I, EspiraVariant::II];

/// `1 <= max_terms` and `2 max_terms + 2 <= n_samples`, for all scalars.
fn a_maximum_number_of_terms_out_of_range_is_rejected<T: Sample>() {
    // (n_samples, max_terms)
    let invalid = [
        (0, 0),
        (0, 1),
        (1, 1),
        (3, 1),
        (100, 0),
        (5, 2),
        (65, 32),
        // `2 max_terms + 2` is not a `usize`; it would wrap to 0, 2 and 4.
        (100, usize::MAX),
        (100, usize::MAX / 2),
        (100, usize::MAX / 2 + 1),
        (100, usize::MAX / 2 + 2),
        (usize::MAX, usize::MAX / 2),
        (usize::MAX, usize::MAX),
    ];
    for variant in VARIANTS {
        for (n_samples, max_terms) in invalid {
            assert_eq!(
                Espira::<T>::new(n_samples, max_terms, variant).unwrap_err(),
                Error::InvalidMaxTerms {
                    n_samples,
                    max_terms
                }
            );
        }
        for (n_samples, max_terms) in [(4, 1), (5, 1), (6, 2), (64, 31), (65, 31), (1000, 1)] {
            let solver = Espira::<T>::new(n_samples, max_terms, variant).unwrap();
            assert_eq!(solver.n_samples(), n_samples);
            assert_eq!(solver.last_fit(), None);
            // There is no getter for the variant.
            let shown = format!("{solver:?}");
            assert!(shown.contains(&format!("variant: {variant:?}")), "{shown}");
        }
    }
}

/// Dimensions that satisfy the condition, of a solver whose storage has more
/// bytes than an allocation can have: an error of its own, not a panic.
fn dimensions_whose_storage_is_too_large_are_rejected<T: Sample>() {
    let one_matrix = (0.9 * (isize::MAX as f64 / size_of::<T>() as f64).sqrt()) as usize;
    let too_large = [
        (usize::MAX, 1),
        (usize::MAX, usize::MAX / 2 - 1),
        (usize::MAX / 2, usize::MAX / 4 - 1),
        // A square matrix of the order `max_terms` has fewer bytes than an
        // allocation can have; the bound is on the sum of the buffers.
        (2 * one_matrix + 2, one_matrix),
    ];
    for variant in VARIANTS {
        for (n_samples, max_terms) in too_large {
            assert_eq!(
                Espira::<T>::new(n_samples, max_terms, variant).unwrap_err(),
                Error::StorageTooLarge,
                "{n_samples}, {max_terms}"
            );
        }
    }
}

/// A sum with known terms: the exponents $a_j$ and the weights, on the grid
/// $x_0 + k \delta$. The Prony roots are $e^{-a_j \delta}$.
struct KnownSum {
    name: String,
    n_samples: usize,
    x0: f64,
    delta: f64,
    sum: Wide,
}

impl KnownSum {
    /// The sum of the terms `w z^k` for the pairs `(z, w)` in `terms`.
    fn of_roots(name: &str, n_samples: usize, terms: &[(C64, C64)]) -> Self {
        let terms: Vec<_> = terms.iter().map(|&(z, w)| (-z.ln(), w)).collect();
        Self {
            name: name.to_string(),
            n_samples,
            x0: 0.0,
            delta: 1.0,
            sum: Wide::of_terms(&terms),
        }
    }

    fn grid<T: Sample>(&self) -> Grid<Real<T>> {
        Grid {
            x0: T::real_of(self.x0),
            delta: T::real_of(self.delta),
        }
    }

    fn samples<T: Sample>(&self) -> Vec<T> {
        (0..self.n_samples)
            .map(|k| {
                let value = self.sum.at(self.x0 + k as f64 * self.delta);
                T::of(value.re, value.im)
            })
            .collect()
    }

    /// The largest error of `fitted` on the grid, relative to the largest of
    /// `samples`.
    fn relative_error<T: Sample>(&self, fitted: &Wide, samples: &[T]) -> f64 {
        relative_error_on_grid(fitted, samples, self.x0, self.delta)
    }
}

/// The number of trials with samples moved by rounding errors, beside the
/// one with the samples as they are.
const PERTURBED_TRIALS: usize = 20;

/// `samples` for the first trial, and with every part of every sample moved
/// by one unit in the last place for the later ones.
fn samples_of_trial<T: Sample>(trial: usize, samples: &[T], random: &mut Random) -> Vec<T> {
    let mut step = |x: f64| match trial {
        0 => x,
        _ => x * (1.0 + T::EPSILON.copysign(random.real())),
    };
    samples
        .iter()
        .map(|x| {
            let x = x.to_c64();
            T::of(step(x.re), step(x.im))
        })
        .collect()
}

/// Prints a measured `value` and checks it.
fn assert_within<T: Sample>(what: &str, value: f64, tolerance: f64) {
    let scalar = std::any::type_name::<T>();
    eprintln!("{what}, {scalar}: {value:.2e} of {tolerance:.2e}");
    assert!(value <= tolerance, "{what}, {scalar}: {value:e}");
}

/// The Prony roots of `sum` on a grid of spacing `delta`, with the weights of
/// their terms: the two terms of a split root, which have conjugate exponents
/// with the imaginary parts $\pm \pi / \delta$, belong to one root.
fn roots_and_weights(sum: &Wide, delta: f64) -> Vec<(C64, C64)> {
    let mut found: Vec<(C64, C64)> = Vec::new();
    let mut terms = sum.exponents.iter().zip(&sum.weights).peekable();
    while let Some((a, &w)) = terms.next() {
        let at_the_edge = (a.im.abs() * delta - std::f64::consts::PI).abs() < 1e-6;
        let other = terms.next_if(|(b, _)| at_the_edge && **b == a.conj());
        found.push((
            (-a * delta).exp(),
            w + other.map_or(C64::ZERO, |(_, &other)| other),
        ));
    }
    found
}

/// Fits `known` with `solver` from the samples as they are and moved by
/// rounding errors, and calls `check` with a description of the fit, the
/// samples, the sum and what the fit reports.
fn for_every_trial<T: Sample>(
    solver: &mut Espira<T>,
    known: &KnownSum,
    accuracy: f64,
    mut check: impl FnMut(&str, &[T], &Wide, &EspiraFitInfo),
) {
    let exact = known.samples::<T>();
    let mut random = Random(1220);
    for trial in 0..=PERTURBED_TRIALS {
        let what = format!("{}, {}, {trial}: {solver:?}", known.name, known.n_samples);
        let samples = samples_of_trial(trial, &exact, &mut random);

        let sum = solver
            .fit(&samples, known.grid::<T>(), T::real_of(accuracy))
            .unwrap_or_else(|error| panic!("{what}: {error:?}"));

        check(&what, &samples, &T::widen(sum), solver.last_fit().unwrap());
    }
}

/// The largest errors of a number of fits of known sums, or the tolerances
/// for them.
#[derive(Default)]
struct Errors {
    /// Of a Prony root that belongs to a term of the samples.
    root: f64,
    /// Of its weight, and the weight of a surplus root.
    weight: f64,
    /// The residual, relative to the largest sample.
    residual: f64,
}

impl Errors {
    /// Takes in the fits of `known` by `solver`, and checks that every term
    /// has a root of its own.
    fn add<T: Sample>(&mut self, solver: &mut Espira<T>, known: &KnownSum, accuracy: f64) {
        for_every_trial(solver, known, accuracy, |what, samples, fitted, info| {
            let mut found = roots_and_weights(fitted, known.delta);
            assert_eq!(found.len(), fitted.len() - info.split_roots, "{what}");
            for (z, w) in roots_and_weights(&known.sum, known.delta) {
                let (nearest, _) = found
                    .iter()
                    .enumerate()
                    .min_by(|(_, a), (_, b)| (a.0 - z).norm().total_cmp(&(b.0 - z).norm()))
                    .unwrap_or_else(|| panic!("{what}: too few roots"));
                let (root, weight) = found.swap_remove(nearest);
                self.root = self.root.max((root - z).norm());
                self.weight = self.weight.max((weight - w).norm());
            }
            for (_, w) in found {
                self.weight = self.weight.max(w.norm());
            }
            self.residual = self.residual.max(known.relative_error(fitted, samples));
        });
    }

    /// Checks the errors against the tolerances for the precision of the
    /// scalar.
    fn check<T: Sample>(&self, what: &str, variant: EspiraVariant, single: Self, double: Self) {
        let tolerances = if T::SINGLE { single } else { double };
        for (error, value, tolerance) in [
            ("root", self.root, tolerances.root),
            ("weight", self.weight, tolerances.weight),
            ("residual", self.residual, tolerances.residual),
        ] {
            assert_within::<T>(&format!("{what}, {error}, {variant:?}"), value, tolerance);
        }
    }
}

/// The roots and the weights of example 5.1 of the paper.
fn example_5_1(n_samples: usize) -> KnownSum {
    let mut terms = Vec::new();
    for (re, im) in [(0.9856, 0.1628), (0.8976, 0.4305), (0.8127, 0.5690)] {
        for im in [-im, im] {
            let weight = C64::new(terms.len() as f64 + 1.0, 0.0);
            terms.push((C64::new(re, im), weight));
        }
    }
    KnownSum::of_roots("example 5.1", n_samples, &terms)
}

/// One real root and two conjugate pairs.
fn one_real_root_and_two_pairs(n_samples: usize) -> KnownSum {
    let pair = |z: C64, w: C64| [(z, w), (z.conj(), w.conj())];
    let mut terms = vec![(C64::new(0.95, 0.0), C64::ONE)];
    terms.extend(pair(C64::from_polar(0.99, 0.4), C64::new(0.5, 0.2)));
    terms.extend(pair(C64::from_polar(1.0, 1.3), C64::new(0.3, 0.0)));
    KnownSum::of_roots("one real root and two pairs", n_samples, &terms)
}

/// The well-conditioned known sums.
fn known_sums<T: Sample>() -> Vec<KnownSum> {
    let mut sums = if T::COMPLEX {
        vec![example_5_1(60), example_5_1(100)]
    } else {
        vec![
            one_real_root_and_two_pairs(64),
            one_real_root_and_two_pairs(129),
        ]
    };
    sums.push(KnownSum {
        name: "the known terms".to_string(),
        n_samples: N,
        x0: X0,
        delta: DELTA,
        sum: Wide::of_terms(&known_terms::<T>()),
    });
    sums
}

fn known_sums_are_recovered<T: Sample>() {
    for variant in VARIANTS {
        let mut worst = Errors::default();
        for known in known_sums::<T>() {
            let mut solver = Espira::<T>::new(known.n_samples, 20, variant).unwrap();
            worst.add(&mut solver, &known, eps::<T>());
        }
        worst.check::<T>(
            "known sums",
            variant,
            Errors {
                root: 4.8e-6,
                weight: 8.4e-4,
                residual: 1.0e-4,
            },
            Errors {
                root: 1.5e-14,
                weight: 2.1e-12,
                residual: 1.8e-13,
            },
        );
    }
}

/// The sums of examples 5.2 and 5.3 of the paper have roots that differ by
/// `1e-3` in their argument: the samples do not determine them, and only the
/// residual is checked.
#[test]
fn ill_conditioned_sums_are_fitted() {
    let on_the_unit_circle = |arguments: [f64; 6]| -> Vec<(C64, C64)> {
        let weights = [6.0, 5.0, 4.0, 3.0, 2.0, 1.0];
        (arguments.iter().zip(weights))
            .map(|(p, w)| (C64::from_polar(1.0, p / 1000.0), C64::new(w, 0.0)))
            .collect()
    };
    let example_5_2 = on_the_unit_circle([7.0, 21.0, 200.0, 201.0, 53.0, 1000.0]);
    let example_5_3 = on_the_unit_circle([200.0, 201.0, 202.0, 203.0, 204.0, 205.0]);
    let mut cases = Vec::new();
    for n in [20, 40, 60] {
        cases.push(KnownSum::of_roots("example 5.2", n, &example_5_2));
    }
    for n in [800, 1000, 1200] {
        cases.push(KnownSum::of_roots("example 5.3", n, &example_5_3));
    }
    for variant in VARIANTS {
        let mut worst = 0.0f64;
        for known in &cases {
            let max_terms = (known.n_samples / 2 - 2).min(20);
            let mut solver = Espira::<C64>::new(known.n_samples, max_terms, variant).unwrap();
            for_every_trial(&mut solver, known, 1.0e-10, |_, samples, fitted, _| {
                worst = worst.max(known.relative_error(fitted, samples));
            });
        }
        let what = format!("ill-conditioned sums, residual, {variant:?}");
        assert_within::<C64>(&what, worst, 1.4e-9);
    }
}

/// `size` times the undamped mode $e^{2 \pi i f k / 64}$ for the `frequency`
/// $f$; the cosine in its place for a real scalar.
fn undamped<T: Sample>(frequency: f64, size: f64) -> Vec<(C64, C64)> {
    let z = C64::from_polar(1.0, std::f64::consts::TAU * frequency / 64.0);
    if T::COMPLEX {
        vec![(z, C64::new(size, 0.0))]
    } else {
        let half = C64::new(0.5 * size, 0.0);
        vec![(z, half), (z.conj(), half)]
    }
}

/// The term `z^k` for a real `z`.
fn power(z: f64) -> Vec<(C64, C64)> {
    vec![(C64::new(z, 0.0), C64::ONE)]
}

/// Fits the sums of the `signals` with 64 and 65 samples, with room for
/// surplus roots and with as many terms as the sum has: then the fit has
/// exactly its roots.
fn worst_of_signals<T: Sample>(
    signals: &[(&str, Vec<(C64, C64)>)],
    variant: EspiraVariant,
) -> Errors {
    let mut worst = Errors::default();
    for (name, terms) in signals {
        for n in [64, 65] {
            let known = KnownSum::of_roots(name, n, terms);
            for max_terms in [12, terms.len()] {
                let mut solver = Espira::<T>::new(n, max_terms, variant).unwrap();
                worst.add(&mut solver, &known, eps::<T>());
            }
        }
    }
    worst
}

/// Undamped modes on a DFT frequency for 64 samples, where the root has
/// $z^N = 1$, and next to one.
fn roots_on_and_near_the_dft_frequencies_are_recovered<T: Sample>() {
    let mode = undamped::<T>;
    let mut signals = vec![
        ("constant", power(1.0)),
        ("(-1)^k", power(-1.0)),
        ("one mode", mode(7.0, 1.0)),
        (
            "three modes",
            [mode(7.0, 1.0), mode(12.0, 0.5), mode(25.0, 2.0)].concat(),
        ),
        (
            "0.95^k + mode 1e-3 off",
            [power(0.95), mode(7.0 + 1.0e-3, 1.0)].concat(),
        ),
    ];
    if !T::SINGLE {
        signals.push((
            "0.95^k + mode 1e-9 off",
            [power(0.95), mode(7.0 + 1.0e-9, 1.0)].concat(),
        ));
    }
    for variant in VARIANTS {
        let worst = worst_of_signals::<T>(&signals, variant);
        worst.check::<T>(
            "undamped modes",
            variant,
            Errors {
                root: 4.4e-6,
                weight: 1.7e-4,
                residual: 9.2e-5,
            },
            Errors {
                root: 8.0e-15,
                weight: 2.9e-13,
                residual: 1.5e-13,
            },
        );
    }
}

/// The roots 1 and 0.9 are less accurate than others for a real scalar, and
/// in single precision the weights of ESPIRA-I most of all. With 65 samples
/// of the constant and `0.9^k` the selection reaches `eps` at the DFT
/// frequencies 0, 32 and 33, of which the last two are far from both roots.
/// The error comes from the computation of the poles in single precision:
/// with the same support points and the same approximant, rounded to single
/// precision, the poles computed in double precision give the weights to
/// `2e-4`, and those computed in single precision to `1e-2`. The DFT, the
/// weights of the approximant and the solve for the weights of the sum have
/// little part in it.
fn a_constant_and_a_decaying_mode_are_recovered<T: Sample>() {
    let signals = [
        ("constant + 0.9^k", [power(1.0), power(0.9)].concat()),
        (
            "constant + 1e-3 mode + 0.9^k",
            [power(1.0), undamped::<T>(7.0, 1.0e-3), power(0.9)].concat(),
        ),
    ];
    for variant in VARIANTS {
        let worst = worst_of_signals::<T>(&signals, variant);
        let (single, double) = if T::COMPLEX {
            (
                Errors {
                    root: 2.9e-5,
                    weight: 1.7e-4,
                    residual: 3.1e-5,
                },
                Errors {
                    root: 5.0e-14,
                    weight: 3.5e-13,
                    residual: 6.6e-14,
                },
            )
        } else {
            (
                Errors {
                    root: 1.3e-3,
                    weight: 3.3e-2,
                    residual: 6.2e-3,
                },
                Errors {
                    root: 3.3e-12,
                    weight: 5.1e-11,
                    residual: 9.6e-12,
                },
            )
        };
        worst.check::<T>("constant and decaying", variant, single, double);
    }
}

fn constant_samples_have_one_term<T: Sample>() {
    if T::SINGLE {
        return;
    }
    let mut random = Random(1221);
    for variant in VARIANTS {
        for n in [4, 5, 64, 65, 200] {
            let exact = vec![T::of(0.7, 0.0); n];
            let mut solver = Espira::<T>::new(n, (n / 2 - 1).min(12), variant).unwrap();
            for trial in 0..=PERTURBED_TRIALS {
                let samples = samples_of_trial(trial, &exact, &mut random);

                let sum = solver
                    .fit(&samples, unit_grid::<T>(), T::real_of(eps::<T>()))
                    .unwrap();

                assert_eq!(T::widen(sum).len(), 1, "{n}, {trial}: {solver:?}");
            }
        }
    }
}

/// The roots of a random sum of `count` terms of comparable size: no two are
/// close, and for a real scalar they are real or in conjugate pairs.
fn random_sum<T: Sample>(n_samples: usize, count: usize, random: &mut Random) -> KnownSum {
    use std::f64::consts::{PI, TAU};
    let mut terms = Vec::new();
    if T::COMPLEX {
        for j in 0..count {
            let angle = TAU * (j as f64 + 0.3 * random.real()) / count as f64;
            let z = C64::from_polar(1.0 - 0.1 * random.real().abs(), angle);
            terms.push((z, C64::new(1.0, random.real())));
        }
    } else {
        if count % 2 == 1 {
            terms.push((C64::new(0.95 + 0.05 * random.real(), 0.0), C64::ONE));
        }
        let pairs = count / 2;
        for j in 0..pairs {
            let angle = PI * (j as f64 + 1.0 + 0.3 * random.real()) / (pairs as f64 + 1.0);
            let z = C64::from_polar(1.0 - 0.1 * random.real().abs(), angle);
            let w = C64::new(1.0, random.real());
            terms.extend([(z, w), (z.conj(), w.conj())]);
        }
    }
    KnownSum::of_roots("random sum", n_samples, &terms)
}

/// `n_samples = 2 max_terms + 2`: the Loewner matrix has fewer rows than
/// columns.
fn exact_sums_with_the_fewest_samples_are_fitted<T: Sample>() {
    for variant in VARIANTS {
        let mut random = Random(1222);
        let mut worst = Errors::default();
        for terms in [1, 2, 3, 5, 8] {
            let n = 2 * terms + 2;
            let mut solver = Espira::<T>::new(n, terms, variant).unwrap();
            for _ in 0..50 {
                let known = random_sum::<T>(n, terms, &mut random);
                worst.add(&mut solver, &known, eps::<T>());
            }
        }
        worst.check::<T>(
            "fewest samples",
            variant,
            Errors {
                root: 1.2e-4,
                weight: 1.0e-3,
                residual: 1.4e-4,
            },
            Errors {
                root: 1.9e-13,
                weight: 1.5e-12,
                residual: 1.7e-13,
            },
        );
    }
}

/// Checks the bounds on the number of terms of a fit with at most `max_terms`
/// roots, whatever the samples.
fn assert_number_of_terms(sum: &Wide, info: &EspiraFitInfo, max_terms: usize, what: &str) {
    let roots = sum.len() - info.split_roots;
    assert!(roots <= max_terms, "{what}: {roots} roots, {info:?}");
    assert!(sum.len() <= 2 * max_terms, "{what}: {info:?}");
}

/// Samples without structure need every root there is room for. For real
/// samples a pair of support points can take their number to
/// `max_terms + 2`; the number of roots stays within the maximum.
fn there_are_at_most_as_many_roots_as_the_maximum_number_of_terms<T: Sample>() {
    let mut random = Random(1223);
    let mut one_more = 0;
    let mut split = 0;
    for variant in VARIANTS {
        for n in [4, 5, 6, 9, 20, 21, 64] {
            for max_terms in [1, 2, 3, 4, 7, 9, 12] {
                if 2 * max_terms + 2 > n {
                    continue;
                }
                let mut solver = Espira::<T>::new(n, max_terms, variant).unwrap();
                for _ in 0..20 {
                    let samples: Vec<T> = random.vector(n);

                    let sum = solver
                        .fit(&samples, unit_grid::<T>(), T::real_of(eps::<T>()))
                        .unwrap();

                    let info = *solver.last_fit().unwrap();
                    let what = format!("{variant:?}, {n} samples, at most {max_terms} terms");
                    let sum = T::widen(sum);
                    assert_number_of_terms(&sum, &info, max_terms, &what);
                    let most = max_terms + if T::COMPLEX { 1 } else { 2 };
                    assert!(info.support_points <= most, "{what}: {info:?}");
                    one_more += usize::from(info.support_points == max_terms + 2);
                    split += info.split_roots;
                }
            }
        }
    }
    assert_eq!(one_more > 0, !T::COMPLEX);
    assert_eq!(split > 0, !T::COMPLEX);
}

/// The exponents, exactly and without an order; the weights up to rounding
/// errors, as they come from a complex least-squares problem.
fn the_exponents_of_real_samples_are_real_or_in_conjugate_pairs<T: Sample>() {
    let mut random = Random(1224);
    let mut worst = 0.0f64;
    for variant in VARIANTS {
        for n in [64, 65, 200, 201] {
            for noise in [0.0, 1.0e-3, 0.1] {
                for max_terms in [5, 8, 20] {
                    let mut samples = one_real_root_and_two_pairs(n).samples::<T>();
                    for x in &mut samples {
                        *x = T::of(x.to_c64().re + noise * random.real(), 0.0);
                    }
                    let mut solver = Espira::<T>::new(n, max_terms, variant).unwrap();

                    let sum = solver
                        .fit(&samples, unit_grid::<T>(), T::real_of(eps::<T>()))
                        .unwrap();

                    let sum = T::widen(sum);
                    let what = format!("{n}, noise {noise:e}: {solver:?}");
                    assert_number_of_terms(&sum, solver.last_fit().unwrap(), max_terms, &what);
                    let mut left: Vec<_> = sum.exponents.iter().zip(&sum.weights).collect();
                    while let Some((a, w)) = left.pop() {
                        let partner = if a.im == 0.0 {
                            w
                        } else {
                            let partner = left.iter().position(|(b, _)| **b == a.conj());
                            let partner =
                                partner.unwrap_or_else(|| panic!("{what}: {a} without a partner"));
                            left.swap_remove(partner).1
                        };
                        // Relative to the largest value of the term.
                        let growth = (-a.re * (n - 1) as f64).exp().max(1.0);
                        worst = worst.max((w - partner.conj()).norm() * growth);
                    }
                }
            }
        }
    }
    assert_within::<T>(
        "symmetry of the weights",
        worst,
        if T::SINGLE { 7.0e-6 } else { 3.1e-14 },
    );
}

/// Samples `(-0.98)^k + 2 0.9^k`, with no more terms than that. The negative
/// root is split into two terms with half the weight each.
fn a_negative_real_root_is_split_and_counts_once<T: Sample>() {
    use std::f64::consts::PI;
    let (negative, positive) = (C64::new(-0.98, 0.0), C64::new(0.9, 0.0));
    for variant in VARIANTS {
        let mut worst = Errors::default();
        for n in [64, 65] {
            let terms = [(negative, C64::ONE), (positive, C64::new(2.0, 0.0))];
            let known = KnownSum::of_roots("a negative root", n, &terms);
            let mut solver = Espira::<T>::new(n, 2, variant).unwrap();
            worst.add(&mut solver, &known, eps::<T>());

            let sum = solver
                .fit(
                    &known.samples::<T>(),
                    unit_grid::<T>(),
                    T::real_of(eps::<T>()),
                )
                .unwrap();

            let sum = T::widen(sum);
            assert_eq!(solver.last_fit().unwrap().split_roots, 1);
            assert_eq!(sum.len(), 3, "{sum:?}");
            let at_the_edge = |sign: f64| {
                (sum.exponents.iter())
                    .position(|a| (a.im - sign * PI).abs() <= 4.0 * T::EPSILON)
                    .unwrap_or_else(|| panic!("{sum:?}"))
            };
            let (first, second) = (at_the_edge(1.0), at_the_edge(-1.0));
            assert_eq!(sum.exponents[first], sum.exponents[second].conj());
            assert_eq!(sum.weights[first], sum.weights[second].conj());
        }
        worst.check::<T>(
            "a negative root",
            variant,
            Errors {
                root: 7.0e-6,
                weight: 6.7e-5,
                residual: 2.0e-5,
            },
            Errors {
                root: 1.3e-14,
                weight: 1.3e-13,
                residual: 4.6e-14,
            },
        );
    }
}

/// `eps` is raised to 100 times the machine epsilon: below, the fit is the
/// same to the last bit.
fn an_accuracy_below_the_lowest_one_is_raised<T: Sample>() {
    let samples = sinc::<T>(256);
    let lowest = 100.0 * T::EPSILON;
    for variant in VARIANTS {
        let mut solver = Espira::<T>::new(256, 40, variant).unwrap();
        let expected = solver
            .fit(&samples, unit_grid::<T>(), T::real_of(lowest))
            .unwrap();
        let info = *solver.last_fit().unwrap();
        assert!(!info.capped && info.approximant_error <= lowest, "{info:?}");
        for accuracy in [0.5 * lowest, 0.01 * lowest, 1.0e-30] {
            let sum = solver
                .fit(&samples, unit_grid::<T>(), T::real_of(accuracy))
                .unwrap();

            assert_eq!(sum, expected, "{accuracy:e}");
            assert_eq!(*solver.last_fit().unwrap(), info, "{accuracy:e}");
        }
        // Above, it is not the same.
        solver
            .fit(&samples, unit_grid::<T>(), T::real_of(100.0 * lowest))
            .unwrap();
        assert!(solver.last_fit().unwrap().support_points < info.support_points);
    }
}

fn a_fit_is_capped_when_the_accuracy_needs_more_terms<T: Sample>() {
    let samples = sinc::<T>(256);
    for variant in VARIANTS {
        for (max_terms, capped) in [(3, true), (40, false)] {
            let mut solver = Espira::<T>::new(256, max_terms, variant).unwrap();

            solver
                .fit(&samples, unit_grid::<T>(), T::real_of(eps::<T>()))
                .unwrap();

            let info = *solver.last_fit().unwrap();
            assert_eq!(info.capped, capped, "{info:?}");
            assert_eq!(info.approximant_error > eps::<T>(), capped, "{info:?}");
            assert!(info.support_points > 3, "{info:?}");
        }
    }
}

/// `n` samples of the function $\sin(x) / x$ with the spacing 1/16.
fn sinc<T: Sample>(n: usize) -> Vec<T> {
    (0..n)
        .map(|k| {
            let x = k as f64 / 16.0;
            T::of(if k == 0 { 1.0 } else { x.sin() / x }, 0.0)
        })
        .collect()
}

/// The accuracies of the fits of the analytic functions.
const SINGLE_ACCURACIES: [f64; 3] = [1.0e-2, 1.0e-3, 1.0e-4];
const DOUBLE_ACCURACIES: [f64; 4] = [1.0e-4, 1.0e-6, 1.0e-8, 1.0e-10];

/// Bounds of the residual relative to `eps`, one for each of the accuracies
/// above.
struct ResidualBounds {
    variant: EspiraVariant,
    single: [f64; 3],
    double: [f64; 4],
}

/// `eps` bounds the approximant error, and the residual follows it by a
/// factor that depends on the samples, on `eps` and on the variant.
fn assert_residuals_follow_the_accuracy<T: Sample>(
    name: &str,
    samples: &[T],
    bounds: [ResidualBounds; 2],
) {
    let mut random = Random(1225);
    for ResidualBounds {
        variant,
        single,
        double,
    } in bounds
    {
        let (accuracies, bounds): (&[f64], &[f64]) = if T::SINGLE {
            (&SINGLE_ACCURACIES, &single)
        } else {
            (&DOUBLE_ACCURACIES, &double)
        };
        let mut solver = Espira::<T>::new(samples.len(), 40, variant).unwrap();
        for (&accuracy, &bound) in accuracies.iter().zip(bounds) {
            let mut largest_ratio = 0.0f64;
            for trial in 0..=PERTURBED_TRIALS {
                let samples = samples_of_trial(trial, samples, &mut random);

                let sum = solver
                    .fit(&samples, unit_grid::<T>(), T::real_of(accuracy))
                    .unwrap();

                let info = *solver.last_fit().unwrap();
                assert!(!info.capped, "{name}: {info:?}");
                // `eps` in the precision of the scalar.
                let highest = accuracy * (1.0 + T::EPSILON);
                assert!(info.approximant_error <= highest, "{name}: {info:?}");
                let error = relative_error(&T::widen(sum), &samples);
                largest_ratio = largest_ratio.max(error / accuracy);
            }
            let what = format!("{name}, residual / eps at {accuracy:e}, {variant:?}");
            assert_within::<T>(&what, largest_ratio, bound);
        }
    }
}

/// The bounds are about four times the values measured, in the same order.
fn analytic_functions_are_fitted<T: Sample>() {
    let bounds = |single_1, double_1, single_2, double_2| {
        [
            ResidualBounds {
                variant: EspiraVariant::I,
                single: single_1,
                double: double_1,
            },
            ResidualBounds {
                variant: EspiraVariant::II,
                single: single_2,
                double: double_2,
            },
        ]
    };
    assert_residuals_follow_the_accuracy(
        "sinc",
        &sinc::<T>(1024),
        bounds(
            [3.1, 6.5, 6.1],
            [1.5, 9.2, 11.0, 2.0],
            [1.9, 7.7, 4.6],
            [1.8, 11.0, 5.4, 2.9],
        ),
    );
    let inverse: Vec<T> = (0..120)
        .map(|k| T::of(1.0 / (1.0 + k as f64 / 120.0), 0.0))
        .collect();
    assert_residuals_follow_the_accuracy(
        "1/(1+t)",
        &inverse,
        bounds(
            [1.6, 19.0, 5.9],
            [29.0, 16.0, 47.0, 23.0],
            [0.19, 1.9, 1.7],
            [0.19, 19.0, 0.19, 19.0],
        ),
    );

    // The complex Gaussian exp(-x^2/2 + 1.3 i x) on [-4, 8). A real scalar
    // cannot hold it; its real part exp(-x^2/2) cos(1.3 x) takes its place.
    let gaussian: Vec<T> = (0..256)
        .map(|k| {
            let x = k as f64 * 12.0 / 256.0 - 4.0;
            let value = C64::from_polar((-x * x / 2.0).exp(), 1.3 * x);
            T::of(value.re, value.im)
        })
        .collect();
    if T::COMPLEX {
        assert_residuals_follow_the_accuracy(
            "complex Gaussian",
            &gaussian,
            bounds(
                [15.0, 26.0, 24.0],
                [23.0, 5.5, 13.0, 7.5],
                [2.5, 12.0, 6.0],
                [5.2, 5.0, 9.2, 3.2],
            ),
        );
    } else {
        // In double precision ESPIRA-II exceeds `eps` by far for the real
        // part, and by a factor that grows as `eps` falls. Rounding errors
        // have no part in it: samples moved by them give the same factors,
        // and so does an independent implementation of the method.
        assert_residuals_follow_the_accuracy(
            "Gaussian cosine",
            &gaussian,
            bounds(
                [3.2, 3.0, 41.0],
                [15.0, 15.0, 20.0, 120.0],
                [4.1, 4.3, 6.6],
                [6.5, 260.0, 600.0, 3400.0],
            ),
        );
    }
}

/// Samples whose own growth is far above the bound `1 / MIN_POSITIVE`: the
/// root of the growing mode is dropped, and the fit is an `Ok` that misses
/// the samples.
fn a_mode_whose_growth_exceeds_the_range_of_the_scalar_is_dropped_without_an_error<T: Sample>() {
    let n = 256;
    // Its logarithm to the base ten; the growth exceeds double precision.
    let exponent = if T::SINGLE { 42.0 } else { 340.0 };
    let last = (n - 1) as f64;
    let samples: Vec<T> = (0..n)
        .map(|k| {
            let k = k as f64;
            let growing = C64::from_polar(10f64.powf(exponent * (k / last - 1.0)), 0.3 * k);
            let value = growing + C64::from_polar(0.5, 0.7 * k);
            T::of(value.re, value.im)
        })
        .collect();
    for variant in VARIANTS {
        let mut solver = Espira::<T>::new(n, 10, variant).unwrap();

        let sum = solver
            .fit(&samples, unit_grid::<T>(), T::real_of(eps::<T>()))
            .unwrap();

        let sum = T::widen(sum);
        let info = *solver.last_fit().unwrap();
        for a in &sum.exponents {
            let growth = -a.re * last / 10f64.ln();
            assert!(growth < 0.95 * exponent, "{variant:?}: {sum:?}");
        }
        let error = relative_error(&sum, &samples);
        assert!((0.1..1.5).contains(&error), "{variant:?}: error {error:e}");
        assert_residual_is::<T>(info.residual, error, "a mode that is dropped");
    }
}

/// The root of samples that are zero but for the first is zero, and its
/// exponent would be infinite. The fit takes a root of the size of a rounding
/// error in its place.
fn an_impulse_in_the_first_sample_is_fitted_wherever_the_grid_starts<T: Sample>() {
    let delta = 0.5;
    let mut worst = 0.0f64;
    for variant in VARIANTS {
        for (n, max_terms) in [(4, 1), (5, 1), (64, 1), (64, 8), (65, 8)] {
            let mut samples = vec![T::of(0.0, 0.0); n];
            samples[0] = T::of(1.0, 0.0);
            let mut solver = Espira::<T>::new(n, max_terms, variant).unwrap();
            for x0 in [0.0, 2.0 * delta, -2.0 * delta] {
                let grid = Grid {
                    x0: T::real_of(x0),
                    delta: T::real_of(delta),
                };

                let sum = solver.fit(&samples, grid, T::real_of(eps::<T>()));

                let what = format!("{x0}: {solver:?}");
                let sum = T::widen(sum.unwrap_or_else(|error| panic!("{what}: {error:?}")));
                assert!(sum.len() >= 1, "{what}");
                worst = worst.max(sum.max_error(&widened(&samples), x0, delta));
            }
        }
    }
    // The exponential of `x0 a`, with `|x0 a|` up to 72, amplifies the
    // rounding error of its argument by that number.
    assert_within::<T>("impulse, in machine epsilons", worst / T::EPSILON, 12.0);
}

/// Numbers of the normal distribution with the variance one, by the method of
/// Box and Muller.
fn normal(random: &mut Random) -> f64 {
    let (u, v) = (0.5 * (1.0 - random.real()), 0.5 * (1.0 + random.real()));
    (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
}

/// Four conjugate pairs.
fn four_pairs(n_samples: usize) -> KnownSum {
    let mut terms = Vec::new();
    for (modulus, argument, weight) in [
        (0.998, 0.21, 1.0),
        (0.999, 0.25, 0.7),
        (0.995, 1.1, 1.5),
        (1.0, 2.4, 0.4),
    ] {
        let (z, w) = (C64::from_polar(modulus, argument), C64::new(weight, 0.3));
        terms.extend([(z, w), (z.conj(), w.conj())]);
    }
    KnownSum::of_roots("four pairs", n_samples, &terms)
}

const NOISE: f64 = 1.0e-3;

/// Fits `known` in five draws of the noise with as many terms as it has, and
/// an accuracy far below the noise. Returns the median error of the Prony
/// roots, that of a draw being the largest, and the largest residual.
fn fits_in_noise(known: &KnownSum, variant: EspiraVariant) -> (f64, f64) {
    let clean = known.samples::<f64>();
    let max_terms = known.sum.len();
    let mut solver = Espira::<f64>::new(known.n_samples, max_terms, variant).unwrap();
    let mut errors = Vec::new();
    let mut largest_residual = 0.0f64;
    for seed in 0..5 {
        let mut random = Random(1000 + seed);
        let samples: Vec<f64> = clean
            .iter()
            .map(|x| x + NOISE * normal(&mut random))
            .collect();

        let sum = solver.fit(&samples, unit_grid::<f64>(), 1.0e-10).unwrap();

        let info = *solver.last_fit().unwrap();
        assert!(info.capped, "{info:?}");
        let sum = f64::widen(sum);
        let found = roots_and_weights(&sum, 1.0);
        let error = roots_and_weights(&known.sum, 1.0)
            .iter()
            .map(|(z, _)| (found.iter().map(|(y, _)| (y - z).norm())).fold(f64::INFINITY, f64::min))
            .fold(0.0, f64::max);
        errors.push(error);
        largest_residual = largest_residual.max(info.residual);
    }
    errors.sort_by(f64::total_cmp);
    (errors[2], largest_residual)
}

/// The selection needs both degrees of the approximant in every step for
/// this accuracy (ADR 0012).
#[test]
fn four_pairs_in_noise_are_recovered() {
    for variant in VARIANTS {
        let (error, residual) = fits_in_noise(&four_pairs(1024), variant);

        assert_within::<f64>(
            &format!("four pairs in noise, root, {variant:?}"),
            error,
            1.0e-5,
        );
        assert_within::<f64>(
            &format!("four pairs in noise, residual, {variant:?}"),
            residual,
            1.9e-3,
        );
    }
}

/// With an odd number of real roots the support points in pairs cost accuracy
/// in noise, a limit that ADR 0012 accepts. The error of the roots is not
/// pinned here. The residual is, although it is not at the level of the noise
/// either: relative to the largest sample it reaches 7e-3, about seven times
/// the noise of 1e-3. The pairs are the cause: for the same samples in a
/// complex scalar, whose support points are chosen one at a time, it stays
/// below 2e-3.
#[test]
fn one_real_root_and_two_pairs_in_noise_are_fitted() {
    for variant in VARIANTS {
        let (_, residual) = fits_in_noise(&one_real_root_and_two_pairs(1024), variant);

        assert_within::<f64>(
            &format!("a real root in noise, residual, {variant:?}"),
            residual,
            2.8e-2,
        );
    }
}

/// With room for more terms than the samples have, an accuracy below the
/// noise takes them all; the fit is an `Ok`.
#[test]
fn an_accuracy_below_the_noise_is_not_reached() {
    let clean = four_pairs(1024).samples::<f64>();
    let mut random = Random(1226);
    let samples: Vec<f64> = clean
        .iter()
        .map(|x| x + NOISE * normal(&mut random))
        .collect();
    for variant in VARIANTS {
        let mut solver = Espira::<f64>::new(1024, 20, variant).unwrap();

        let sum = solver.fit(&samples, unit_grid::<f64>(), 1.0e-6).unwrap();

        let info = *solver.last_fit().unwrap();
        assert!(info.capped && info.approximant_error > 1.0e-6, "{info:?}");
        assert_number_of_terms(&f64::widen(sum), &info, 20, "noise");
        assert_within::<f64>(
            &format!("eps below the noise, residual, {variant:?}"),
            info.residual,
            1.9e-3,
        );
    }
}

type Fit<'a, T> = dyn FnMut(&[T], Grid<Real<T>>, Real<T>) -> Result<Wide, Error> + 'a;

/// Runs `check` on the two entry points of both variants, for the samples of
/// [`known_samples`].
fn on_every_entry_point<T: Sample>(mut check: impl FnMut(&str, &mut Fit<'_, T>)) {
    for variant in VARIANTS {
        let mut solver = Espira::<T>::new(N, 6, variant).unwrap();
        check(&format!("fit, {variant:?}"), &mut |samples, grid, eps| {
            solver.fit(samples, grid, eps).map(T::widen)
        });
        check(
            &format!("fit_unchecked, {variant:?}"),
            &mut |samples, grid, eps| solver.fit_unchecked(samples, grid, eps).map(T::widen),
        );
    }
}

fn samples_of_another_length_are_rejected<T: Sample>() {
    let mut samples = known_samples::<T>();
    samples.push(T::of(1.0, 0.0));
    on_every_entry_point::<T>(|entry, fit| {
        for found in [0, N - 1, N + 1] {
            assert_eq!(
                fit(&samples[..found], grid::<T>(), T::real_of(eps::<T>())).unwrap_err(),
                Error::LengthMismatch { expected: N, found },
                "{entry}"
            );
        }
    });
}

fn an_invalid_accuracy_or_grid_is_rejected<T: Sample>() {
    let samples = known_samples::<T>();
    let accuracy = T::real_of(eps::<T>());
    let grid_of = |x0: f64, delta: f64| Grid {
        x0: T::real_of(x0),
        delta: T::real_of(delta),
    };
    on_every_entry_point::<T>(|entry, fit| {
        for bad in [0.0, -0.0, -1.0e-3, f64::NAN, f64::INFINITY, -f64::INFINITY] {
            assert_eq!(
                fit(&samples, grid::<T>(), T::real_of(bad)).unwrap_err(),
                Error::InvalidParameter(Parameter::Eps),
                "{entry}: eps = {bad}"
            );
            assert_eq!(
                fit(&samples, grid_of(X0, bad), accuracy).unwrap_err(),
                Error::InvalidParameter(Parameter::Delta),
                "{entry}: delta = {bad}"
            );
        }
        for bad in [f64::NAN, f64::INFINITY, -f64::INFINITY] {
            assert_eq!(
                fit(&samples, grid_of(bad, DELTA), accuracy).unwrap_err(),
                Error::InvalidParameter(Parameter::X0),
                "{entry}: x0 = {bad}"
            );
        }
        // A negative first point is a point like any other.
        assert!(fit(&samples, grid_of(-1.0, DELTA), accuracy).is_ok());
    });
}

fn a_non_finite_sample_is_rejected_with_its_index<T: Sample>() {
    for variant in VARIANTS {
        let mut solver = Espira::<T>::new(N, 6, variant).unwrap();
        for (samples, index) in non_finite_samples::<T>() {
            for accuracy in [eps::<T>(), 1.5] {
                assert_eq!(
                    solver
                        .fit(&samples, grid::<T>(), T::real_of(accuracy))
                        .unwrap_err(),
                    Error::NonFinite { index }
                );
            }
        }
    }
}

fn fit_unchecked_skips_only_the_scan_of_the_samples<T: Sample>() {
    let samples = known_samples::<T>();
    let accuracy = T::real_of(eps::<T>());
    for variant in VARIANTS {
        let mut solver = Espira::<T>::new(N, 6, variant).unwrap();

        // On valid input the two entry points give the same sum, to the bit.
        assert_eq!(
            solver
                .fit_unchecked(&samples, grid::<T>(), accuracy)
                .unwrap(),
            solver.fit(&samples, grid::<T>(), accuracy).unwrap()
        );
    }
}

/// Also with `eps >= 1`, where the fit of finite samples is the empty sum
/// without a support point.
fn fit_unchecked_ends_in_a_breakdown_on_non_finite_samples<T: Sample>() {
    let mut all_bad: Vec<Vec<T>> = non_finite_samples::<T>()
        .into_iter()
        .map(|(samples, _)| samples)
        .collect();
    all_bad.push(vec![T::of(f64::NAN, f64::NAN); N]);
    for variant in VARIANTS {
        let mut solver = Espira::<T>::new(N, 6, variant).unwrap();
        for samples in &all_bad {
            for accuracy in [eps::<T>(), 1.0, 1.0e30] {
                let accuracy = T::real_of(accuracy);
                // A fit that succeeded, so that `last_fit` is seen to be
                // reset.
                solver
                    .fit(&known_samples::<T>(), grid::<T>(), accuracy)
                    .unwrap();
                assert_eq!(
                    solver
                        .fit_unchecked(samples, grid::<T>(), accuracy)
                        .unwrap_err(),
                    Error::NumericalBreakdown {
                        stage: Stage::PronyRoots
                    }
                );
                assert_eq!(solver.last_fit(), None);
            }
        }
    }
}

fn weights_that_are_not_finite_are_a_breakdown<T: Sample>() {
    let samples = known_samples::<T>();
    on_every_entry_point::<T>(|entry, fit| {
        assert_eq!(
            fit(&samples, far_right::<T>(), T::real_of(eps::<T>())).unwrap_err(),
            Error::NumericalBreakdown {
                stage: Stage::Weights
            },
            "{entry}"
        );
    });
}

fn the_solver_stays_usable_after_an_error<T: Sample>() {
    let samples = known_samples::<T>();
    let accuracy = T::real_of(eps::<T>());
    let mut bad = samples.clone();
    bad[N / 2] = T::of(f64::NAN, 0.0);
    for variant in VARIANTS {
        let mut solver = Espira::<T>::new(N, 6, variant).unwrap();
        let reference = solver.fit(&samples, grid::<T>(), accuracy).unwrap();

        // Every kind of failure, then the same fit again.
        assert!(solver.fit(&bad, grid::<T>(), accuracy).is_err());
        assert!(solver.fit_unchecked(&bad, grid::<T>(), accuracy).is_err());
        assert!(solver.fit(&samples[..3], grid::<T>(), accuracy).is_err());
        assert!(solver.fit(&samples, far_right::<T>(), accuracy).is_err());
        // A fit of other samples in between changes nothing either.
        let other: Vec<T> = Random(5).vector(N);
        solver.fit(&other, grid::<T>(), accuracy).unwrap();
        assert_eq!(
            solver.fit(&samples, grid::<T>(), accuracy).unwrap(),
            reference
        );
    }
}

fn last_fit_reports_the_last_successful_fit<T: Sample>() {
    let samples = known_samples::<T>();
    let mut bad = samples.clone();
    bad[0] = T::of(f64::INFINITY, 0.0);
    let accuracy = T::real_of(eps::<T>());
    let zero = T::real_of(0.0);
    let grid = grid::<T>();
    for variant in VARIANTS {
        let mut solver = Espira::<T>::new(N, 6, variant).unwrap();
        assert_eq!(solver.last_fit(), None);

        let sum = solver.fit(&samples, grid, accuracy).unwrap();

        let info = *solver.last_fit().unwrap();
        let roots = T::widen(sum).len();
        assert!(roots >= 3 && info.support_points > roots, "{info:?}");
        assert!(info.support_points <= if T::COMPLEX { 7 } else { 8 });
        assert!(0.0 < info.approximant_error && info.approximant_error <= eps::<T>());
        assert!(!info.capped && info.split_roots == 0, "{info:?}");

        // `None` after a failed call, whatever the failure.
        type Failure<'a, T> = &'a dyn Fn(&mut Espira<T>) -> bool;
        let failures: [Failure<'_, T>; 5] = [
            &|solver| solver.fit(&samples[1..], grid, accuracy).is_err(),
            &|solver| solver.fit(&bad, grid, accuracy).is_err(),
            &|solver| solver.fit_unchecked(&bad, grid, accuracy).is_err(),
            &|solver| solver.fit_unchecked(&samples, grid, zero).is_err(),
            &|solver| solver.fit(&samples, far_right::<T>(), accuracy).is_err(),
        ];
        for (which, fails) in failures.iter().enumerate() {
            assert!(fails(&mut solver), "{which}");
            assert_eq!(solver.last_fit(), None, "{which}");
            solver.fit_unchecked(&samples, grid, accuracy).unwrap();
            assert_eq!(solver.last_fit(), Some(&info), "{which}");
        }
    }
}

/// For a fit and for a miss, which has fewer terms than the samples, and
/// whatever the size of the samples.
fn the_residual_reported_is_that_of_the_sum_returned<T: Sample>() {
    let accuracy = T::real_of(eps::<T>());
    for variant in VARIANTS {
        for (max_terms, size) in [(6, 1.0), (6, 3.0e10), (1, 1.0), (1, 3.0e10)] {
            let samples: Vec<T> = widened(&known_samples::<T>())
                .iter()
                .map(|z| T::of(size * z.re, size * z.im))
                .collect();
            let mut solver = Espira::<T>::new(N, max_terms, variant).unwrap();

            let sum = solver.fit(&samples, grid::<T>(), accuracy).unwrap();

            let info = *solver.last_fit().unwrap();
            let error = relative_error_on_grid(&T::widen(sum), &samples, X0, DELTA);
            assert_residual_is::<T>(info.residual, error, &format!("{info:?}"));
            assert_eq!(info.residual > 0.01, max_terms == 1, "{size:e}: {info:?}");
        }
    }
}

fn the_empty_sum_is_fitted_without_a_support_point<T: Sample>() {
    let zeros = vec![T::of(0.0, 0.0); N];
    let known = known_samples::<T>();
    for variant in VARIANTS {
        let mut solver = Espira::<T>::new(N, 6, variant).unwrap();
        for fit in [Espira::fit, Espira::fit_unchecked] {
            for (samples, accuracy, error) in [
                (&zeros, eps::<T>(), 0.0),
                (&zeros, 1.0, 0.0),
                (&known, 1.0, 1.0),
                (&known, 1.0e30, 1.0),
            ] {
                let sum = fit(&mut solver, samples, grid::<T>(), T::real_of(accuracy)).unwrap();

                assert_eq!(T::widen(sum).len(), 0);
                let info = *solver.last_fit().unwrap();
                assert_eq!((info.support_points, info.split_roots), (0, 0));
                assert!(!info.capped);
                assert_eq!((info.approximant_error, info.residual), (error, error));
            }
            // Below one a support point is selected.
            fit(&mut solver, &known, grid::<T>(), T::real_of(0.9)).unwrap();
            assert!(solver.last_fit().unwrap().support_points >= 1);
        }
    }
}

/// Samples close to the smallest and to the largest number of the scalar are
/// fitted as well as those of size one; subnormal ones, which carry few
/// digits, are at least not missed.
fn samples_of_every_size_are_fitted<T: Sample>() {
    let scales: &[f64] = if T::SINGLE {
        &[1.0, 1.0e-30, 1.0e-21, 1.0e30, 1.0e38]
    } else {
        &[1.0, 1.0e-290, 1.0e-160, 1.0e200, 8.0e307]
    };
    let subnormal = 2.0f64.powi(if T::SINGLE { -139 } else { -1064 });
    let mut worst = 0.0f64;
    for variant in VARIANTS {
        let mut solver = Espira::<T>::new(32, 6, variant).unwrap();
        let mut error = |scale: f64| {
            let samples = two_modes::<T>(scale);
            let sum = solver
                .fit(&samples, unit_grid::<T>(), T::real_of(eps::<T>()))
                .unwrap_or_else(|error| panic!("scale {scale:e}: {error:?}"));
            T::widen(sum).max_error(&widened(&samples), 0.0, 1.0) / scale
        };
        for &scale in scales {
            worst = worst.max(error(scale));
        }
        let error = error(subnormal);
        assert!(error <= 0.1, "{variant:?}: error {error:e}");
    }
    assert_within::<T>(
        "samples of every size, in machine epsilons",
        worst / T::EPSILON,
        48.0,
    );
}

fn a_power_of_two_in_the_samples_changes_only_the_weights_and_those_exactly<T: Sample>() {
    let powers: &[i32] = if T::SINGLE {
        &[1, -1, 30, -30, 100, -100]
    } else {
        &[1, -1, 100, -100, 600, -600]
    };
    let negative_root = real_modes::<T>(&[(2.0, 0.9, std::f64::consts::PI), (1.0, 0.5, 0.0)], 64);
    for variant in VARIANTS {
        for samples in [known_samples::<T>(), negative_root.clone()] {
            let accuracy = T::real_of(eps::<T>());
            let mut solver = Espira::<T>::new(samples.len(), 6, variant).unwrap();
            let base = T::widen(solver.fit(&samples, grid::<T>(), accuracy).unwrap());
            let base_info = *solver.last_fit().unwrap();
            for &p in powers {
                let factor = 2.0f64.powi(p);
                let scaled: Vec<T> = widened(&samples)
                    .iter()
                    .map(|z| T::of(z.re * factor, z.im * factor))
                    .collect();

                let fitted = T::widen(solver.fit(&scaled, grid::<T>(), accuracy).unwrap());

                assert_eq!(fitted.exponents, base.exponents, "2^{p}");
                assert_weights_are_scaled_by_a_power_of_two::<T>(&fitted, &base, p);
                assert_eq!(*solver.last_fit().unwrap(), base_info, "2^{p}");
            }
        }
    }
}
