//! The first half of the ESPIRA methods: the DFT of the samples, their
//! Loewner matrices and the greedy selection of the support points
//! (ADRs 0011 and 0012).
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
//! For real samples $w_{N-k} = \bar w_k$, and the kernel computes in real
//! arithmetic, in the [real basis](crate::real_basis): the coordinates of the
//! weights are real there, and so are the Loewner matrices.
//! For complex samples the coordinates are the weights $w_k$ themselves.

use faer::MatRef;
use faer::traits::ComplexField;
use num_complex::Complex;
use num_traits::{Float, One, Zero};

use crate::dense_decomposition::{SingularVectors, SvdWorkspace};
use crate::error::{Error, Stage};
use crate::hankel::FftPair;
use crate::prony::{ComplexOf, real_of};
use crate::qr_update::{self as proto, UpdatedQr};
use crate::real_basis::RealBasis;
use crate::reflector::Reflector;
use crate::scalar::{Field, Real, Scalar};
use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;

/// The smallest `eps` of a selection, in units of the machine epsilon
/// (ADR 0011).
const LOWEST_EPS_FACTOR: f64 = 100.0;

/// The error of a value that is NaN or infinite.
pub(crate) const BREAKDOWN: Error = Error::NumericalBreakdown {
    stage: Stage::PronyRoots,
};

/// The values a Loewner matrix is formed from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LoewnerValues {
    /// $g_k = F_k / x_k$, which gives $L(0)$.
    G,
    /// $F_k$, the DFT of the samples, which gives $L(1)$.
    Dft,
}

/// The DFT of the samples and the roots of unity it belongs to.
///
/// The DFT of real samples satisfies $F_{N-k} = \bar F_k$. Only the DFT
/// frequencies $k \le N / 2$ are stored for them, and each stands for its
/// partner as well.
struct Spectrum<T: Scalar> {
    n_samples: usize,
    basis: RealBasis<T>,
    fft: T::Fft,
    /// The input and the output of the FFT, and its scratch buffer.
    signal: Vec<T>,
    bins: Vec<Complex<Real<T>>>,
    fft_scratch: Vec<Complex<Real<T>>>,
    /// $e^{\pi i j / N}$ for $j = 0, \dots, N$. The $x_k$ and the inverses of
    /// their differences are computed from them in double precision and
    /// rounded; they do not depend on the samples.
    half_turns: Vec<Complex<f64>>,
    /// $F_k$ for the DFT frequencies stored.
    dft: Vec<ComplexOf<T>>,
    /// $g_k = F_k / x_k$ for the DFT frequencies stored.
    g: Vec<ComplexOf<T>>,
    /// The largest modulus of $g$, which is that of the DFT.
    size: Real<T>,
}

/// The constraint on the weights of an approximant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Constraint {
    /// None but the norm one: one pole less than support points.
    Norm,
    /// $\sum_k w_k = 0$ as well: two poles less than support points.
    ZeroSum,
}

impl<T: Scalar> Spectrum<T> {
    fn new(n_samples: usize) -> Self {
        let fft = <T::Fft as FftPair<T>>::new(n_samples);
        let len = <T::Fft as FftPair<T>>::spectrum_len(n_samples);
        let zero = Complex::new(Real::<T>::zero(), Real::<T>::zero());
        // sin(pi j / (2 N)) for |j| <= N, with a small relative error also
        // close to its zero.
        let sine = |j: f64| (std::f64::consts::FRAC_PI_2 * j / n_samples as f64).sin();
        let half_turns = (0..=n_samples)
            .map(|j| {
                Complex::new(
                    sine(n_samples as f64 - 2.0 * j as f64),
                    sine(2.0 * j.min(n_samples - j) as f64),
                )
            })
            .collect();
        Self {
            n_samples,
            basis: RealBasis::new(n_samples),
            signal: vec![T::zero_impl(); n_samples],
            bins: vec![zero; len],
            fft_scratch: vec![zero; fft.scratch_len()],
            fft,
            half_turns,
            dft: Vec::with_capacity(len),
            g: Vec::with_capacity(len),
            size: Real::<T>::zero(),
        }
    }

    /// The number of DFT frequencies stored.
    fn len(&self) -> usize {
        self.bins.len()
    }

    /// Replaces the samples.
    ///
    /// # Errors
    ///
    /// [`Error::NumericalBreakdown`] when a value of the DFT is not finite.
    fn transform(&mut self, samples: &[T]) -> Result<(), Error> {
        self.signal.copy_from_slice(samples);
        self.fft
            .forward(&mut self.signal, &mut self.bins, &mut self.fft_scratch);
        self.dft.clear();
        self.g.clear();
        self.size = Real::<T>::zero();
        for (k, bin) in self.bins.iter().enumerate() {
            let value = <ComplexOf<T> as Field>::from_re_im(bin.re, bin.im);
            let g = value * self.unit_root(k).conj();
            // The modulus as well: it can overflow where the parts do not.
            let modulus = g.abs();
            if !Float::is_finite(modulus) {
                return Err(BREAKDOWN);
            }
            self.size = Float::max(self.size, modulus);
            self.dft.push(value);
            self.g.push(g);
        }
        Ok(())
    }

    /// $e^{\pi i j / N}$ for $j < 2 N$.
    fn half_turn(&self, j: usize) -> Complex<f64> {
        match j.checked_sub(self.n_samples) {
            Some(j) => -self.half_turns[j],
            None => self.half_turns[j],
        }
    }

    /// The root of unity $x_k = e^{2 \pi i k / N}$.
    fn unit_root(&self, k: usize) -> ComplexOf<T> {
        let root = self.half_turn(2 * k);
        <ComplexOf<T> as Field>::from_re_im(real_of::<T>(root.re), real_of::<T>(root.im))
    }

    /// $1 / (x_l - x_k)$ for $l \ne k$, from
    /// $x_l - x_k = 2 i \sin(\pi (l - k) / N) \\, e^{\pi i (l + k) / N}$: the
    /// plain difference would cancel.
    fn inverse_difference(&self, l: usize, k: usize) -> ComplexOf<T> {
        let sine = 2.0 * self.half_turns[l.abs_diff(k)].im;
        let sine = if l > k { sine } else { -sine };
        let middle = self.half_turn(l + k);
        <ComplexOf<T> as Field>::from_re_im(
            real_of::<T>(-middle.im / sine),
            real_of::<T>(-middle.re / sine),
        )
    }

    /// The value for the DFT frequency `k` of `values`, [`dft`](Self::dft) or
    /// [`g`](Self::g), also when it is not stored.
    fn value(&self, values: &[ComplexOf<T>], k: usize) -> ComplexOf<T> {
        match values.get(k) {
            Some(&value) => value,
            None => values[self.n_samples - k].conj(),
        }
    }

    /// Appends the Loewner matrix with the entries
    /// $(v_l - v_k) / (x_l - x_k)$, for $l$ in `rows` and $k$ in `points`, to
    /// `out`, column-major. `rows` has stored DFT frequencies only, which stand
    /// for their partners as well.
    ///
    /// For real samples it is the real matrix in the
    /// [real basis](crate::real_basis).
    fn append_loewner(
        &self,
        values: LoewnerValues,
        rows: &[usize],
        points: &[usize],
        out: &mut Vec<T>,
    ) {
        let v = match values {
            LoewnerValues::G => &self.g,
            LoewnerValues::Dft => &self.dft,
        };
        let column = |k: usize| {
            let v_k = self.value(v, k);
            move |l: usize| (v[l] - v_k) * self.inverse_difference(l, k)
        };
        self.basis.append_matrix(rows, points, column, out);
    }
}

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
    spectrum: Spectrum<T>,
    /// The support points in the order of their selection, a partner right
    /// after the point it belongs to.
    points: Vec<usize>,
    /// The other DFT frequencies stored, ascending.
    others: Vec<usize>,
    /// The constraint and the coordinates of the weights of the approximant
    /// taken.
    constraint: Constraint,
    coordinates: Vec<T>,
    /// The Loewner matrix, column-major.
    loewner: Vec<T>,
    svd: SvdWorkspace<T>,
    qr: UpdatedQr<T>,
    r: Vec<T>,
    offsets: Vec<usize>,
    cauchy: Vec<ComplexOf<T>>,
    scratch: crate::scratch::Scratch,
    wide: Option<Box<dyn std::any::Any + Send + Sync>>,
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

    /// The storage for `n_samples` samples and at most `max_terms` Prony
    /// roots.
    ///
    /// # Panics
    ///
    /// Unless the numbers are [accepted](Self::accepts).
    pub(crate) fn new(n_samples: usize, max_terms: usize) -> Self {
        assert!(Self::accepts(n_samples, max_terms));
        Self {
            max_terms,
            spectrum: Spectrum::new(n_samples),
            points: Vec::new(),
            others: Vec::new(),
            constraint: Constraint::Norm,
            coordinates: Vec::new(),
            loewner: Vec::new(),
            svd: SvdWorkspace::new(),
            qr: UpdatedQr::new(),
            r: Vec::new(),
            offsets: Vec::new(),
            cauchy: Vec::new(),
            scratch: crate::scratch::Scratch::new(),
            wide: None,
        }
    }

    /// The DFT of `samples` with the support points `chosen` and their
    /// partners, in place of a selection; without weights.
    #[cfg(test)]
    pub(crate) fn with_points(samples: &[T], max_terms: usize, chosen: &[usize]) -> Self {
        let mut support = Self::new(samples.len(), max_terms);
        support.start(samples).expect("finite samples");
        for &k in chosen {
            support.add(k);
        }
        support
    }

    pub(crate) fn wide(&self) -> &SupportPoints<T::Wide> {
        self.wide
            .as_ref()
            .expect("the selection was wide")
            .downcast_ref()
            .unwrap()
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
    /// At the stage [`Stage::PronyRoots`], [`Error::NoConvergence`] when a
    /// singular value decomposition fails and [`Error::NumericalBreakdown`]
    /// when a value of the DFT or of a decomposition is not finite.
    pub(crate) fn select(
        &mut self,
        samples: &[T],
        eps: Real<T>,
    ) -> Result<Selection<Real<T>>, Error> {
        proto::from_env();
        self.start(samples)?;
        let eps = Float::max(
            eps,
            real_of::<T>(LOWEST_EPS_FACTOR) * <Real<T> as Float>::epsilon(),
        );
        if proto::is_wide::<T>() {
            let (n, m) = (samples.len(), self.max_terms);
            let samples: Vec<T::Wide> = samples.iter().map(|&x| proto::convert(x)).collect();
            let wide = self
                .wide
                .get_or_insert_with(|| Box::new(SupportPoints::<T::Wide>::new(n, m)))
                .downcast_mut::<SupportPoints<T::Wide>>()
                .unwrap();
            let selection =
                wide.select(&samples, <f64 as num_traits::NumCast>::from(eps).unwrap())?;
            self.points.clone_from(&wide.points);
            self.others.clone_from(&wide.others);
            self.constraint = wide.constraint;
            self.coordinates
                .extend(wide.coordinates.iter().map(|&x| proto::convert::<_, T>(x)));
            return Ok(Selection {
                approximant_error: <Real<T> as num_traits::NumCast>::from(
                    selection.approximant_error,
                )
                .unwrap(),
                capped: selection.capped,
            });
        }
        let mut differences: Vec<_> = self.spectrum.g.iter().map(|g| g.abs()).collect();
        let mut selection = Selection {
            approximant_error: if self.spectrum.size > Real::<T>::zero() {
                Real::<T>::one()
            } else {
                Real::<T>::zero()
            },
            capped: false,
        };
        while selection.approximant_error > eps {
            if self.points.len() > self.max_terms {
                selection.capped = true;
                break;
            }
            self.add(self.others[position_of_the_largest(&differences)]);

            self.prepare();
            let count = self.points.len();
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

    /// The support points of the last selection, in the order of their
    /// selection. For real samples they are closed under $k \to N - k$, and
    /// $0 < k < N / 2$ is followed by $N - k$.
    pub(crate) fn points(&self) -> &[usize] {
        &self.points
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
        self.spectrum.basis
    }

    /// The root of unity $x_k = e^{2 \pi i k / N}$ of the DFT frequency `k`.
    pub(crate) fn unit_root(&self, k: usize) -> ComplexOf<T> {
        self.spectrum.unit_root(k)
    }

    /// Appends the Loewner matrix of `values` for the support points of the
    /// last selection to `out`, column-major: a column for each support point
    /// and a row for each other DFT frequency. For real samples it is a real
    /// matrix, in the [real basis](crate::real_basis).
    pub(crate) fn append_loewner(&self, values: LoewnerValues, out: &mut Vec<T>) {
        self.spectrum
            .append_loewner(values, &self.others, &self.points, out);
    }

    /// Replaces the samples and drops the support points.
    fn start(&mut self, samples: &[T]) -> Result<(), Error> {
        self.points.clear();
        self.constraint = Constraint::Norm;
        self.coordinates.clear();
        self.spectrum.transform(samples)?;
        self.others.clear();
        self.others.extend(0..self.spectrum.len());
        self.offsets.clear();
        let mut at = 0;
        for l in 0..self.spectrum.len() {
            self.offsets.push(at);
            at += if self.spectrum.basis.partner(l).is_some() {
                2
            } else {
                1
            };
        }
        self.offsets.push(at);
        self.qr.start(at, Self::most_points(self.max_terms));
        self.cauchy.clear();
        self.r.clear();
        Ok(())
    }

    /// The columns of L for `points`, scattered to all rows, appended to the QR.
    fn append_columns(&mut self, points: &[usize]) {
        let t = Instant::now();
        let mut columns = Vec::new();
        self.spectrum
            .append_loewner(LoewnerValues::G, &self.others, points, &mut columns);
        let rows = columns.len() / points.len();
        proto::stat(|s| s.t[0] += t.elapsed().as_secs_f64());
        let mut v = Vec::new();
        for column in columns.chunks_exact(rows) {
            v.clear();
            v.resize(self.qr.n, T::zero_impl());
            let mut at = 0;
            for &l in &self.others {
                for i in self.offsets[l]..self.offsets[l + 1] {
                    v[i] = column[at];
                    at += 1;
                }
            }
            self.qr.append(&mut v);
        }
    }

    /// Brings the factor R up to date after `add`.
    fn prepare(&mut self) {
        proto::stat(|s| s.steps += 1);
        let mode = proto::mode();
        if proto::CACHE.load(Relaxed) == 1 {
            let t = Instant::now();
            let n = self.spectrum.len();
            for &k in &self.points[self.cauchy.len() / n..] {
                for l in 0..n {
                    self.cauchy.push(if l == k {
                        <ComplexOf<T> as ComplexField>::zero_impl()
                    } else {
                        self.spectrum.inverse_difference(l, k)
                    });
                }
            }
            proto::stat(|s| s.t[0] += t.elapsed().as_secs_f64());
        }
        if mode == 0 {
            return;
        }
        let t = Instant::now();
        let before = proto::STATS.with(|s| s.borrow().t[0]);
        if mode == 1 || mode == 4 {
            self.loewner.clear();
            self.spectrum.append_loewner(
                LoewnerValues::G,
                &self.others,
                &self.points,
                &mut self.loewner,
            );
            let build = t.elapsed().as_secs_f64();
            proto::stat(|s| s.t[0] += build);
            let m = self.points.len();
            let rows = self.loewner.len() / m;
            self.r = if mode == 4 && rows >= m {
                proto::blocked_r(&mut self.loewner, rows, m, &mut self.scratch)
            } else {
                proto::fresh_r(&mut self.loewner, rows, m)
            };
        } else {
            let tau = proto::tau();
            let old = self.qr.m;
            let new = self.points[old..].to_vec();
            let k = new
                .iter()
                .copied()
                .find(|&k| k < self.spectrum.len())
                .unwrap();
            let ok = self.qr.delete(self.offsets[k]..self.offsets[k + 1], tau);
            let pivot = self.qr.min_pivot;
            let bound = self.qr.bound;
            proto::stat(|s| {
                s.min_pivot = s.min_pivot.min(pivot - 1.0);
                s.bound = s.bound.min(bound - 1.0);
            });
            let ok = ok
                || proto::REPAIR.load(Relaxed) == 1 && old > 0 && {
                    proto::stat(|s| s.repairs += 1);
                    self.qr.orthonormalize(tau)
                };
            if ok {
                self.append_columns(&new);
            } else {
                proto::stat(|s| s.rebuilds += 1);
                self.qr.start(self.qr.n, Self::most_points(self.max_terms));
                let all = self.points.clone();
                self.append_columns(&all);
            }
            self.r = self.qr.r();
        }
        let total = t.elapsed().as_secs_f64();
        proto::stat(|s| s.t[1] += total - (s.t[0] - before));
        if proto::DIAG.load(Relaxed) > 0 {
            self.diagnose();
        }
    }

    /// The true errors of R, and of the updated factorization behind it.
    fn diagnose(&mut self) {
        let m = self.points.len();
        if self.qr.n < 3 * m {
            return;
        }
        let mut l = Vec::new();
        self.spectrum
            .append_loewner(LoewnerValues::G, &self.others, &self.points, &mut l);
        let rows = l.len() / m;
        let values = |a: &[T], rows: usize| -> Vec<f64> {
            let a: Vec<T::Wide> = a.iter().map(|&x| proto::convert(x)).collect();
            let a = MatRef::from_column_major_slice(&a, rows, m);
            let mut svd = SvdWorkspace::<T::Wide>::new();
            match svd.compute(a, SingularVectors::Right, Stage::PronyRoots) {
                Ok(svd) => svd.values.to_vec(),
                Err(_) => vec![f64::INFINITY; m],
            }
        };
        let u = <f64 as num_traits::NumCast>::from(<Real<T> as Float>::epsilon()).unwrap();
        let (exact, found) = (values(&l, rows), values(&self.r, m));
        let sigma = exact
            .iter()
            .zip(&found)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max)
            / (u * exact[0]);
        proto::stat(|s| s.sigma = s.sigma.max(sigma));
        if proto::mode() != 2 {
            return;
        }
        let mut scattered = vec![T::zero_impl(); self.qr.n * m];
        for (j, column) in l.chunks_exact(rows).enumerate() {
            let mut at = 0;
            for &k in &self.others {
                for i in self.offsets[k]..self.offsets[k + 1] {
                    scattered[j * self.qr.n + i] = column[at];
                    at += 1;
                }
            }
        }
        let t = self.qr.truth(&scattered, m as u64);
        proto::stat(|s| {
            s.gap = s.gap.max(t.gap);
            s.eta = s.eta.max(t.eta);
            s.backward = s.backward.max(t.backward);
            s.lambda = s.lambda.min(t.lambda_trace - 1.0);
            if t.eta > 100.0 && t.eta.is_finite() {
                s.probe = s.probe.min(t.probe / t.eta - 1.0);
            }
        });
        if proto::DIAG.load(Relaxed) == 2 {
            println!(
                "m {m:2}|sigma_m/sigma_1 {:.0e}|pivot {:.1e}|lambda(before) {:.1e}|lambda(now) {:.1e}|passes {}|rho {:.3}|gap {:.0e}|eta/u {:.1e}|probe/u {:.1e}|L-QG {:.1}|sigma err {:.1e}",
                exact[m - 1] / exact[0],
                self.qr.min_pivot,
                self.qr.bound,
                t.lambda_trace,
                self.qr.last_passes,
                self.qr.last_rho,
                t.gap,
                t.eta,
                t.probe,
                t.backward,
                sigma
            );
        }
    }

    fn small_vector(&mut self, constraint: Constraint) -> Result<Vec<T>, Error> {
        let m = self.points.len();
        let mut r = self.r.clone();
        let reflector = (constraint == Constraint::ZeroSum)
            .then(|| sum_reflector(self.spectrum.basis, &self.points));
        let cols = if let Some(h) = &reflector {
            h.apply_on_the_right(&mut r, m);
            m - 1
        } else {
            m
        };
        let part = r[(m - cols) * m..].to_vec();
        let iterated = if proto::mode() == 3 {
            let mut part = part.clone();
            let mut tri = if reflector.is_some() {
                proto::fresh_r(&mut part, m, cols)
            } else {
                part
            };
            proto::inverse_iteration(&mut tri, cols).filter(|x| x.iter().all(|x| x.is_finite()))
        } else {
            None
        };
        let y = if let Some(y) = iterated {
            y
        } else {
            let svd = self.svd.compute(
                MatRef::from_column_major_slice(&part, m, cols),
                SingularVectors::FullRight,
                Stage::PronyRoots,
            )?;
            svd.v.col(cols - 1).iter().copied().collect()
        };
        Ok(match reflector {
            None => y,
            Some(h) => {
                let mut x = vec![T::zero_impl()];
                x.extend(y);
                h.apply_on_the_right(&mut x, 1);
                x
            }
        })
    }

    /// Records how far `w` and the factorization are from the exact ones for
    /// the Loewner matrix as it was rounded (issue #169).
    fn measure(&mut self, constraint: Constraint, w: &[T], small: bool) -> Result<(), Error> {
        type Workspace<T> = SvdWorkspace<<T as Field>::Wide>;
        let mut rounded = Vec::new();
        self.spectrum
            .append_loewner(LoewnerValues::G, &self.others, &self.points, &mut rounded);
        let u = <f64 as num_traits::NumCast>::from(<Real<T> as Float>::epsilon()).unwrap();
        let m = self.points.len();
        let rows = rounded.len() / m;
        let l: Vec<T::Wide> = rounded.iter().map(|&x| proto::convert(x)).collect();
        let mut workspace = Workspace::<T>::new();
        let full = workspace.compute(
            MatRef::from_column_major_slice(&l, rows, m),
            SingularVectors::FullRight,
            Stage::PronyRoots,
        )?;
        let values = full.values.to_vec();
        let unit = u * values[0];
        // The basis of the weights allowed, close to the singular vectors.
        let (z, cols): (Vec<T::Wide>, usize) = match constraint {
            Constraint::Norm => (
                (0..m).flat_map(|j| full.v.col(j).iter().copied()).collect(),
                m,
            ),
            Constraint::ZeroSum => {
                let h = sum_reflector(
                    RealBasis::<T::Wide>::new(self.spectrum.n_samples),
                    &self.points,
                );
                let mut a = l.clone();
                h.apply_on_the_right(&mut a, rows);
                let svd = workspace.compute(
                    MatRef::from_column_major_slice(&a[rows..], rows, m - 1),
                    SingularVectors::FullRight,
                    Stage::PronyRoots,
                )?;
                let mut z = Vec::new();
                for j in 0..m - 1 {
                    let mut x = vec![T::Wide::zero_impl()];
                    x.extend(svd.v.col(j).iter().copied());
                    h.apply_on_the_right(&mut x, 1);
                    z.extend(x);
                }
                (z, m - 1)
            }
        };
        let smallest = crate::measure::smallest(&l, rows, &z, cols);
        let w: Vec<T::Wide> = w.iter().map(|&x| proto::convert(x)).collect();
        let excess = (crate::measure::quotient(&l, rows, &w) - smallest) / unit;
        if excess > 20.0 {
            if let Ok(path) = std::env::var("MEASURE_DUMP") {
                let mut text =
                    format!("{rows} {m} {constraint:?} {excess:e} {smallest:e} {unit:e}\n");
                for x in l.iter().chain(&w) {
                    text += &format!("{:x} {:x}\n", x.real().to_bits(), x.imag().to_bits());
                }
                std::fs::write(path, text).unwrap();
            }
        }
        let large = smallest > 0.01 * values[0];
        proto::stat(|s| {
            s.excesses.push(excess);
            s.large.push(large);
        });
        if constraint == Constraint::ZeroSum {
            return Ok(());
        }
        let computed: Vec<f64> = if small {
            let r: Vec<T::Wide> = self.r.iter().map(|&x| proto::convert(x)).collect();
            let svd = workspace.compute(
                MatRef::from_column_major_slice(&r, m, m),
                SingularVectors::Right,
                Stage::PronyRoots,
            )?;
            svd.values.to_vec()
        } else {
            let svd = self.svd.compute(
                MatRef::from_column_major_slice(&rounded, rows, m),
                SingularVectors::Right,
                Stage::PronyRoots,
            )?;
            let wide = |&x| <f64 as num_traits::NumCast>::from(x).unwrap();
            svd.values.iter().map(wide).collect()
        };
        let error = values.iter().zip(&computed);
        let error = error.map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        proto::stat(|s| s.values.push(error / unit));
        if small && proto::mode() >= 2 {
            let (loss, gram) = self.qr.loss();
            proto::stat(|s| {
                s.losses.push(loss / u);
                s.gram.push(gram / u);
            });
        }
        Ok(())
    }

    /// Compares `w` with the full SVD of the same matrix.
    fn trace(&mut self, constraint: Constraint, w: &[T]) -> Result<(), Error> {
        let f = |x: Real<T>| <f64 as num_traits::NumCast>::from(x).unwrap();
        self.loewner.clear();
        self.spectrum.append_loewner(
            LoewnerValues::G,
            &self.others,
            &self.points,
            &mut self.loewner,
        );
        let m = self.points.len();
        let rows = self.loewner.len() / m;
        let mut lw = vec![T::zero_impl(); rows];
        for (c, &x) in self.loewner.chunks_exact(rows).zip(w) {
            for (y, &a) in lw.iter_mut().zip(c) {
                *y += a * x;
            }
        }
        let mut w = w.to_vec();
        let mut cols = m;
        if constraint == Constraint::ZeroSum {
            let h = sum_reflector(self.spectrum.basis, &self.points);
            h.apply_on_the_right(&mut self.loewner, rows);
            h.apply_on_the_right(&mut w, 1);
            w.remove(0);
            cols -= 1;
        }
        let a = &self.loewner[(m - cols) * rows..];
        let svd = self.svd.compute(
            MatRef::from_column_major_slice(a, rows, cols),
            SingularVectors::FullRight,
            Stage::PronyRoots,
        )?;
        let mut dot = T::zero_impl();
        for i in 0..cols {
            dot += svd.v[(i, cols - 1)].conj() * w[i];
        }
        let sine = (1.0 - f(dot.abs2())).max(0.0).sqrt();
        let (top, low) = (f(svd.values[0]), f(svd.values[cols - 1]));
        let eps = f(<Real<T> as Float>::epsilon());
        let residual = f(proto::norm(&lw));
        let next = if cols > 1 {
            f(svd.values[cols - 2])
        } else {
            f64::INFINITY
        };
        proto::stat(|s| {
            s.excess = s.excess.max((residual - low) / (eps * top));
            if low > 1e3 * eps * top {
                s.ratio = s.ratio.max(residual / low);
                if next > 2.0 * low {
                    s.sine = s.sine.max(sine);
                }
            }
        });
        Ok(())
    }

    /// Makes the DFT frequency `k`, one of `others`, a support point, with its
    /// partner.
    fn add(&mut self, k: usize) {
        self.others.retain(|&l| l != k);
        self.points.push(k);
        self.points.extend(self.spectrum.basis.partner(k));
    }

    /// The approximant with the best weights for the support points: those
    /// that minimize $\\| L(0) w \\|$ under `constraint`.
    ///
    /// # Errors
    ///
    /// At the stage [`Stage::PronyRoots`], [`Error::NoConvergence`] when the
    /// singular value decomposition fails and [`Error::NumericalBreakdown`]
    /// when the Loewner matrix or the result is not finite.
    fn approximant(&mut self, constraint: Constraint) -> Result<Approximant<T>, Error> {
        let small = proto::mode() > 0
            && self.r.len() == self.points.len() * self.points.len()
            && self.qr.n >= 3 * self.points.len();
        let t = Instant::now();
        if !small {
            self.loewner.clear();
            self.spectrum.append_loewner(
                LoewnerValues::G,
                &self.others,
                &self.points,
                &mut self.loewner,
            );
            proto::stat(|s| s.t[0] += t.elapsed().as_secs_f64());
        }
        let t = Instant::now();
        let cols = self.points.len();
        let rows = self.loewner.len() / cols;
        let coordinates = match constraint {
            _ if small => self.small_vector(constraint)?,
            Constraint::Norm => self.smallest_right_singular_vector(rows, cols)?.to_vec(),
            Constraint::ZeroSum => {
                // The reflector that maps the constraint to the first
                // coordinate: the other columns of the product with it belong
                // to a basis of the weights allowed.
                let reflector = sum_reflector(self.spectrum.basis, &self.points);
                reflector.apply_on_the_right(&mut self.loewner, rows);
                let mut coordinates = vec![T::zero_impl()];
                coordinates.extend_from_slice(self.smallest_right_singular_vector(rows, cols - 1)?);
                reflector.apply_on_the_right(&mut coordinates, 1);
                coordinates
            }
        };
        proto::stat(|s| s.t[2] += t.elapsed().as_secs_f64());
        match proto::TRACE.load(Relaxed) {
            1 => self.trace(constraint, &coordinates)?,
            2 => self.measure(constraint, &coordinates, small)?,
            _ => {}
        }
        let t = Instant::now();
        let differences = if proto::CACHE.load(Relaxed) == 1
            && self.cauchy.len() == self.spectrum.len() * self.points.len()
        {
            self.cached_differences(&coordinates)
        } else {
            self.differences(&coordinates)
        };
        proto::stat(|s| s.t[3] += t.elapsed().as_secs_f64());
        Ok(Approximant {
            constraint,
            coordinates,
            error: largest(&differences) / self.spectrum.size,
            differences,
        })
    }

    /// The right singular vector for the smallest singular value of the last
    /// `cols` columns of the Loewner matrix.
    ///
    /// With few samples the matrix can have fewer rows than columns. Its null
    /// vector is then none of the singular vectors that belong to a singular
    /// value, so the full set of them is computed.
    fn smallest_right_singular_vector(&mut self, rows: usize, cols: usize) -> Result<&[T], Error> {
        let matrix = &self.loewner[self.loewner.len() - rows * cols..];
        let svd = self.svd.compute(
            MatRef::from_column_major_slice(matrix, rows, cols),
            SingularVectors::FullRight,
            Stage::PronyRoots,
        )?;
        let vector = svd.v.col(cols - 1).try_as_col_major();
        Ok(vector.expect("the columns are contiguous").as_slice())
    }

    fn cached_differences(&self, coordinates: &[T]) -> Vec<Real<T>> {
        let sp = &self.spectrum;
        let (n, m) = (sp.len(), self.points.len());
        let mut w = sp.basis.weights(&self.points, coordinates);
        for i in 0..m {
            let x = w[i] * sp.value(&sp.g, self.points[i]);
            w.push(x);
        }
        let mut out = vec![<ComplexOf<T> as ComplexField>::zero_impl(); 2 * n];
        faer::linalg::matmul::matmul(
            faer::MatMut::from_column_major_slice_mut(&mut out, n, 2),
            faer::Accum::Replace,
            MatRef::from_column_major_slice(&self.cauchy, n, m),
            MatRef::from_column_major_slice(&w, m, 2),
            <ComplexOf<T> as ComplexField>::one_impl(),
            faer::Par::Seq,
        );
        self.others
            .iter()
            .map(|&l| {
                let d = (Field::div(out[n + l], out[l]) - sp.g[l]).abs();
                if Float::is_finite(d) {
                    d
                } else {
                    Real::<T>::infinity()
                }
            })
            .collect()
    }

    /// The modulus of the difference between $g$ and the approximant whose
    /// weights have the `coordinates`, at the DFT frequencies that are no
    /// support points.
    fn differences(&self, coordinates: &[T]) -> Vec<Real<T>> {
        let spectrum = &self.spectrum;
        let weights = spectrum.basis.weights(&self.points, coordinates);
        let zero = <ComplexOf<T> as ComplexField>::zero_impl();
        self.others
            .iter()
            .map(|&l| {
                let (mut numerator, mut denominator) = (zero, zero);
                for (&k, &w) in self.points.iter().zip(&weights) {
                    let term = w * spectrum.inverse_difference(l, k);
                    numerator += term * spectrum.value(&spectrum.g, k);
                    denominator += term;
                }
                let difference = (Field::div(numerator, denominator) - spectrum.g[l]).abs();
                if Float::is_finite(difference) {
                    difference
                } else {
                    Real::<T>::infinity()
                }
            })
            .collect()
    }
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

    use super::*;
    use crate::test_support::{
        C64, Random, TestScalar, assert_within, samples_of_trial, unit_root, unit_root_difference,
    };

    // The tolerances, in units of the machine epsilon, are about four times the
    // largest value measured on arm64 over the four scalars, with samples moved
    // by one unit in the last place among them. `cargo test support_points --
    // --nocapture` prints the values.

    /// The roots of unity and the DFT; measured 1.8 and 1.3, both in double
    /// precision, which the reference is computed in as well.
    const SPECTRUM_TOLERANCE: f64 = 7.0;
    /// The inverse differences of the roots of unity, relative; measured 2.5.
    const INVERSE_DIFFERENCE_TOLERANCE: f64 = 10.0;
    /// The singular values; measured 9.0 in double precision, where those of
    /// the reference have rounding errors of that size, and 1.0 in single.
    const SINGULAR_VALUES_TOLERANCE: f64 = 36.0;
    /// The sum of the weights and the excess over the minimum; measured 2.1
    /// and 2.7.
    const WEIGHTS_TOLERANCE: f64 = 11.0;
    /// The error reported, in units of the machine epsilon times the factor by
    /// which the denominator of the approximant cancels; measured 5.1.
    const ERROR_TOLERANCE: f64 = 20.0;
    /// The approximant error of an exact sum; measured 199.
    const EXACT_SUM_TOLERANCE: f64 = 800.0;

    /// The values `F` or `g` of all DFT frequencies as the kernel has them.
    fn all_values<T: TestScalar>(spectrum: &Spectrum<T>, values: LoewnerValues) -> Vec<C64>
    where
        ComplexOf<T>: TestScalar,
    {
        let n = spectrum.n_samples;
        let stored = match values {
            LoewnerValues::G => &spectrum.g,
            LoewnerValues::Dft => &spectrum.dft,
        };
        (0..n)
            .map(|k| match stored.get(k) {
                Some(v) => v.to_c64(),
                None => stored[n - k].to_c64().conj(),
            })
            .collect()
    }

    /// The Loewner matrix by its definition, in double precision: a row for
    /// every DFT frequency that is no support point.
    fn loewner_by_definition(values: &[C64], points: &[usize]) -> Mat<C64> {
        let n = values.len();
        let rows: Vec<usize> = (0..n).filter(|l| !points.contains(l)).collect();
        Mat::from_fn(rows.len(), points.len(), |i, j| {
            let (l, k) = (rows[i], points[j]);
            (values[l] - values[k]) / unit_root_difference(n, l, k)
        })
    }

    /// The DFT and `g` against their definition, from the exact samples.
    fn the_spectrum_is_that_of_the_definition<T: TestScalar>()
    where
        ComplexOf<T>: TestScalar,
    {
        let mut random = Random(1290);
        let (mut worst, mut worst_root) = (0.0f64, 0.0f64);
        for n in [4, 5, 12, 16, 17, 101] {
            let mut kernel = SupportPoints::<T>::new(n, 1);
            for _ in 0..20 {
                let samples: Vec<T> = (0..n).map(|_| random.scalar()).collect();
                kernel.start(&samples).unwrap();
                let dft = all_values(&kernel.spectrum, LoewnerValues::Dft);
                let g = all_values(&kernel.spectrum, LoewnerValues::G);
                let size: f64 = samples.iter().map(|x| x.to_c64().norm()).sum();
                for k in 0..n {
                    let root_error = (kernel.unit_root(k).to_c64() - unit_root(n, k)).norm();
                    worst_root = worst_root.max(root_error / T::EPSILON);
                    let expected: C64 = (0..n)
                        .map(|j| samples[j].to_c64() * unit_root(n, j * k % n).conj())
                        .sum();
                    let error = (dft[k] - expected)
                        .norm()
                        .max((g[k] - expected / unit_root(n, k)).norm());
                    worst = worst.max(error / size / T::EPSILON);
                }
            }
        }
        assert_within::<T>("roots of unity", worst_root, SPECTRUM_TOLERANCE);
        assert_within::<T>("DFT", worst, SPECTRUM_TOLERANCE);
    }

    #[test]
    fn the_spectrum_is_that_of_the_definition_in_all_scalars() {
        the_spectrum_is_that_of_the_definition::<f32>();
        the_spectrum_is_that_of_the_definition::<Complex<f32>>();
        the_spectrum_is_that_of_the_definition::<f64>();
        the_spectrum_is_that_of_the_definition::<C64>();
    }

    /// `1 / (x_l - x_k)` for neighbours among many DFT frequencies, where a
    /// subtraction of the roots of unity cancels.
    fn the_inverse_differences_of_neighbours_do_not_cancel<T: TestScalar>()
    where
        ComplexOf<T>: TestScalar,
    {
        let n = 1 << 16;
        let spectrum = Spectrum::<T>::new(n);
        let mut worst = 0.0f64;
        for k in 0..n {
            // The last one has the neighbour 0.
            let l = (k + 1) % n;
            for (l, k) in [(l, k), (k, l)] {
                let found = spectrum.inverse_difference(l, k).to_c64();
                let error = (found * unit_root_difference(n, l, k) - 1.0).norm();
                worst = worst.max(error / T::EPSILON);
            }
        }
        assert_within::<T>("inverse differences", worst, INVERSE_DIFFERENCE_TOLERANCE);
    }

    #[test]
    fn the_inverse_differences_of_neighbours_do_not_cancel_in_all_scalars() {
        the_inverse_differences_of_neighbours_do_not_cancel::<f32>();
        the_inverse_differences_of_neighbours_do_not_cancel::<Complex<f32>>();
        the_inverse_differences_of_neighbours_do_not_cancel::<f64>();
        the_inverse_differences_of_neighbours_do_not_cancel::<C64>();
    }

    fn largest_difference(a: &[f64], b: &[f64]) -> f64 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max)
    }

    /// The matrix of the kernel, which is in the real basis for real samples,
    /// has the singular values of the complex matrix of the definition.
    fn the_loewner_matrix_has_the_singular_values_of_the_definition<T: TestScalar>()
    where
        ComplexOf<T>: TestScalar,
    {
        // The support points chosen, without the partners.
        let cases: [(usize, &[usize]); 6] = [
            (16, &[3]),
            (16, &[0, 3, 5]),
            (16, &[2, 8, 0]),
            (17, &[0, 4, 8]),
            (17, &[5, 1]),
            (101, &[50, 0, 7, 20]),
        ];
        let mut random = Random(129);
        let mut worst = 0.0f64;
        for (n, chosen) in cases {
            for _ in 0..20 {
                let samples: Vec<T> = (0..n).map(|_| random.scalar()).collect();
                let mut kernel = SupportPoints::<T>::new(n, n / 2 - 1);
                kernel.start(&samples).unwrap();
                for &k in chosen {
                    kernel.add(k);
                }
                let points = kernel.points();
                for values in [LoewnerValues::G, LoewnerValues::Dft] {
                    let mut matrix = Vec::new();
                    kernel.append_loewner(values, &mut matrix);
                    assert_eq!(matrix.len(), (n - points.len()) * points.len());
                    let matrix = Mat::from_fn(n - points.len(), points.len(), |i, j| {
                        matrix[i + j * (n - points.len())].to_c64()
                    });

                    let expected =
                        loewner_by_definition(&all_values(&kernel.spectrum, values), points)
                            .singular_values()
                            .unwrap();

                    let found = matrix.singular_values().unwrap();
                    let deviation = largest_difference(&found, &expected) / expected[0];
                    worst = worst.max(deviation / T::EPSILON);
                }
            }
        }
        assert_within::<T>("singular values", worst, SINGULAR_VALUES_TOLERANCE);
    }

    #[test]
    fn the_loewner_matrix_has_the_singular_values_of_the_definition_in_all_scalars() {
        the_loewner_matrix_has_the_singular_values_of_the_definition::<f32>();
        the_loewner_matrix_has_the_singular_values_of_the_definition::<Complex<f32>>();
        the_loewner_matrix_has_the_singular_values_of_the_definition::<f64>();
        the_loewner_matrix_has_the_singular_values_of_the_definition::<C64>();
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
    fn the_weights_attain_the_minimum<T: TestScalar>(constraint: Constraint)
    where
        ComplexOf<T>: TestScalar,
    {
        let zero_sum = constraint == Constraint::ZeroSum;
        let mut random = Random(118);
        let (mut worst_sum, mut worst_excess) = (0.0f64, 0.0f64);
        // The support points chosen; the last case has a wide matrix.
        let cases: [(usize, usize, &[usize]); 6] = [
            (16, 4, &[0, 3]),
            (16, 4, &[3]),
            (17, 6, &[2, 8, 0]),
            (64, 8, &[1, 5, 32, 0]),
            (101, 8, &[50, 7, 20]),
            (6, 2, &[1, 2]),
        ];
        for (n, max_terms, chosen) in cases {
            // The wide matrix belongs to `max_terms + 2` points, for which only
            // the weights of sum zero are computed.
            if n == 6 && !zero_sum {
                continue;
            }
            for _ in 0..20 {
                let samples: Vec<T> = (0..n).map(|_| random.scalar()).collect();
                let mut kernel = SupportPoints::<T>::new(n, max_terms);
                kernel.start(&samples).unwrap();
                for &k in chosen {
                    kernel.add(k);
                }

                let approximant = kernel.approximant(constraint).unwrap();

                let m = kernel.points.len();
                let w: Vec<C64> = kernel
                    .spectrum
                    .basis
                    .weights(&kernel.points, &approximant.coordinates)
                    .iter()
                    .map(|w| w.to_c64())
                    .collect();
                let loewner = loewner_by_definition(
                    &all_values(&kernel.spectrum, LoewnerValues::G),
                    &kernel.points,
                );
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
        assert_within::<T>("sum of the weights", worst_sum, WEIGHTS_TOLERANCE);
        assert_within::<T>("excess over the minimum", worst_excess, WEIGHTS_TOLERANCE);
    }

    #[test]
    fn the_weights_attain_the_minimum_in_all_scalars() {
        the_weights_attain_the_minimum::<f32>(Constraint::Norm);
        the_weights_attain_the_minimum::<Complex<f32>>(Constraint::Norm);
        the_weights_attain_the_minimum::<f64>(Constraint::Norm);
        the_weights_attain_the_minimum::<C64>(Constraint::Norm);
    }

    #[test]
    fn the_weights_of_sum_zero_attain_the_minimum_under_the_constraint() {
        the_weights_attain_the_minimum::<f32>(Constraint::ZeroSum);
        the_weights_attain_the_minimum::<f64>(Constraint::ZeroSum);
    }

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
        let n = kernel.spectrum.n_samples;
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

        let weights = kernel.spectrum.basis.weights(points, kernel.coordinates());
        let g = all_values(&kernel.spectrum, LoewnerValues::G);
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

    /// `sin(x) / x` at the spacing 1/16.
    fn sinc<T: TestScalar>(n: usize) -> Vec<T> {
        (0..n)
            .map(|k| {
                let x = k as f64 / 16.0;
                T::from_parts(if k == 0 { 1.0 } else { x.sin() / x }, 0.0)
            })
            .collect()
    }

    fn the_selection_stops_at_eps<T: TestScalar>()
    where
        ComplexOf<T>: TestScalar,
    {
        let mut random = Random(117);
        let mut worst = 0.0f64;
        let exact = sinc::<T>(1024);
        let mut kernel = SupportPoints::<T>::new(1024, 30);
        for trial in 0..5 {
            let samples = samples_of_trial(trial, &exact, &mut random);
            let mut last = 0;
            for eps in [1e-1, 1e-2, 1e-3, 1e-4] {
                let selection = kernel.select(&samples, T::real_from_f64(eps)).unwrap();
                worst = worst.max(check_selection(&kernel, selection, eps));
                assert!(!selection.capped);
                let count = kernel.points().len();
                assert!(count > last, "{count} points for {eps}");
                last = count;
                // With as many points as terms the same selection is not
                // capped, and with fewer it is.
                let mut capped = SupportPoints::<T>::new(1024, count - 3);
                let selection = capped.select(&samples, T::real_from_f64(eps)).unwrap();
                worst = worst.max(check_selection(&capped, selection, eps));
                assert!(selection.capped, "{} terms for {eps}", count - 3);
            }
        }
        assert_within::<T>("error for sinc", worst, ERROR_TOLERANCE);
    }

    #[test]
    fn the_selection_stops_at_eps_in_all_scalars() {
        the_selection_stops_at_eps::<f32>();
        the_selection_stops_at_eps::<Complex<f32>>();
        the_selection_stops_at_eps::<f64>();
        the_selection_stops_at_eps::<C64>();
    }

    /// Noise needs every support point there is room for. (Real samples with
    /// `n = 2 max_terms + 2` are left out: an approximant with
    /// `max_terms + 2` support points takes any values at that many DFT
    /// frequencies.)
    fn the_support_points_of_noise_are_as_many_as_allowed<T: TestScalar>()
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
                let mut kernel = SupportPoints::<T>::new(n, max_terms);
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
        assert_within::<T>("error for noise", worst, ERROR_TOLERANCE);
    }

    #[test]
    fn the_support_points_of_noise_are_as_many_as_allowed_in_all_scalars() {
        the_support_points_of_noise_are_as_many_as_allowed::<f32>();
        the_support_points_of_noise_are_as_many_as_allowed::<Complex<f32>>();
        the_support_points_of_noise_are_as_many_as_allowed::<f64>();
        the_support_points_of_noise_are_as_many_as_allowed::<C64>();
    }

    /// Constant real samples and `(-1)^k` have one term, and the approximant
    /// that meets `eps` has one pole.
    fn samples_with_one_term_take_one_pole<T: TestScalar>()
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
            let mut kernel = SupportPoints::<T>::new(n, max_terms);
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
        samples_with_one_term_take_one_pole::<f32>();
        samples_with_one_term_take_one_pole::<f64>();
    }

    /// With two approximants that meet `eps`, the one with the smaller degree
    /// is taken although its error is larger.
    #[test]
    fn the_smaller_degree_is_taken_when_it_meets_eps() {
        let mut kernel = SupportPoints::<f64>::new(1024, 40);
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

    /// An `eps` that no selection could reach is raised, for the four scalars.
    fn an_eps_below_the_rounding_errors_is_raised<T: TestScalar>()
    where
        ComplexOf<T>: TestScalar,
    {
        let mut kernel = SupportPoints::<T>::new(1024, 48);
        let selection = kernel.select(&sinc(1024), T::real_from_f64(1e-30)).unwrap();
        check_selection(&kernel, selection, 1e-30);
        assert!(!selection.capped, "{selection:?}");
    }

    #[test]
    fn an_eps_below_the_rounding_errors_is_raised_in_all_scalars() {
        an_eps_below_the_rounding_errors_is_raised::<f32>();
        an_eps_below_the_rounding_errors_is_raised::<Complex<f32>>();
        an_eps_below_the_rounding_errors_is_raised::<f64>();
        an_eps_below_the_rounding_errors_is_raised::<C64>();
    }

    #[test]
    fn no_point_is_selected_for_a_large_eps_or_for_samples_of_zero() {
        let mut kernel = SupportPoints::<f64>::new(8, 2);
        for (samples, eps, approximant_error) in [([1.0; 8], 1.0, 1.0), ([0.0; 8], 1e-10, 0.0)] {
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

    #[test]
    fn samples_that_are_not_finite_are_an_error() {
        let mut kernel = SupportPoints::<f32>::new(8, 2);
        for value in [f32::NAN, f32::INFINITY, f32::MAX] {
            let result = kernel.select(&[value; 8], 1e-3);

            let stage = Stage::PronyRoots;
            assert_eq!(result, Err(Error::NumericalBreakdown { stage }), "{value}");
        }
        assert!(kernel.select(&[1.0; 8], 1e-3).is_ok());
    }

    /// Exact sums of `M` terms with the fewest samples allowed, `2 M + 2`.
    ///
    /// For real samples whose selection ends at `M + 2` support points, as it
    /// can for an even `M`, reaching `eps` says nothing about the sum: the
    /// approximant with the weights of sum zero then takes any values at the
    /// `2 M + 2` DFT frequencies. What the test covers there is that the weights
    /// come from the null vector of the wide Loewner matrix.
    fn an_exact_sum_with_the_fewest_samples_reaches_eps<T: TestScalar>()
    where
        ComplexOf<T>: TestScalar,
    {
        let mut random = Random(121);
        let mut worst = 0.0f64;
        for max_terms in [1, 2, 3, 5, 8] {
            let n = 2 * max_terms + 2;
            let mut kernel = SupportPoints::<T>::new(n, max_terms);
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
        assert_within::<T>("error of exact sums", worst, EXACT_SUM_TOLERANCE);
    }

    #[test]
    fn an_exact_sum_with_the_fewest_samples_reaches_eps_in_all_scalars() {
        an_exact_sum_with_the_fewest_samples_reaches_eps::<f32>();
        an_exact_sum_with_the_fewest_samples_reaches_eps::<Complex<f32>>();
        an_exact_sum_with_the_fewest_samples_reaches_eps::<f64>();
        an_exact_sum_with_the_fewest_samples_reaches_eps::<C64>();
    }
}
