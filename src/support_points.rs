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
//!
//! The weights belong to the smallest singular value of the Loewner matrix
//! $L(0)$. In every step of the selection it is computed anew from the whole
//! matrix, or from the small factor $R$ of a QR factorization that is updated
//! from step to step ([`SelectionMethod`], ADR 0013).

use faer::MatRef;
use faer::traits::ComplexField;
use num_complex::Complex;
use num_traits::{Float, One, Zero};

use crate::dense_decomposition::{SingularVectors, SvdWorkspace};
use crate::error::{Error, Stage};
use crate::hankel::FftPair;
use crate::prony::{ComplexOf, real_of};
use crate::real_basis::RealBasis;
use crate::reflector::Reflector;
use crate::scalar::{Field, Real, Scalar};
use crate::scratch::refill;
use crate::storage::Storage;
use crate::updated_qr::UpdatedQr;

/// The smallest `eps` of a selection, in units of the machine epsilon
/// (ADR 0011).
const LOWEST_EPS_FACTOR: f64 = 100.0;

/// The updated QR factorization serves as long as there are at least this many
/// samples for each support point (ADR 0013).
const SAMPLES_PER_POINT: usize = 3;

/// The error of a value that is NaN or infinite.
pub(crate) const BREAKDOWN: Error = Error::NumericalBreakdown {
    stage: Stage::PronyRoots,
};

/// How a greedy selection finds the weights of an approximant, which are the
/// same up to rounding errors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SelectionMethod {
    /// By a singular value decomposition of the Loewner matrix in every step.
    Plain,
    /// By a QR factorization of the Loewner matrix that is updated from step
    /// to step, and a singular value decomposition of its small factor (ADR
    /// 0013).
    Fast,
}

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

    /// Appends the Cauchy column $1 / (x_l - x_k)$ to `out`, for all DFT
    /// frequencies $l$ stored, with a zero for $l = k$.
    fn append_cauchy_column(&self, k: usize, out: &mut Vec<ComplexOf<T>>) {
        out.extend((0..self.len()).map(|l| match l == k {
            true => <ComplexOf<T> as ComplexField>::zero_impl(),
            false => self.inverse_difference(l, k),
        }));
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
    method: SelectionMethod,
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
    /// The matrix at work, column-major: the one an approximant is computed
    /// from, which is the Loewner matrix $L(0)$ or a copy of $R$, or the
    /// columns of $L(0)$ that are appended to the factorization.
    work_matrix: Vec<T>,
    /// The factorization of $L(0)$ with a row for every sample, those of the
    /// support points being zero. It is empty for [`SelectionMethod::Plain`],
    /// and out of date once there are too few samples for it.
    qr: UpdatedQr<T>,
    /// The factor $R$ of the factorization, column-major.
    r: Vec<T>,
    /// How often the factorization was built again in the last selection.
    #[cfg(test)]
    rebuilds: usize,
    svd: SvdWorkspace<T>,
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

    /// The largest number of support points for which the weights come from the
    /// updated factorization; none for [`SelectionMethod::Plain`].
    fn most_factorized_points(method: SelectionMethod, n_samples: usize) -> usize {
        match method {
            SelectionMethod::Plain => 0,
            SelectionMethod::Fast => n_samples / SAMPLES_PER_POINT,
        }
    }

    /// The large buffers of a selection with the most support points, those of
    /// the FFT included, for numbers that are [accepted](Self::accepts).
    /// Nothing is allocated.
    pub(crate) fn storage(n_samples: usize, max_terms: usize, method: SelectionMethod) -> Storage {
        let points = Self::most_points(max_terms);
        let frequencies = <T::Fft as FftPair<T>>::spectrum_len(n_samples);
        // A Loewner matrix has at most as many rows as there are samples.
        let plain = SvdWorkspace::<T>::storage(n_samples, points, SingularVectors::FullRight)
            // The Loewner matrix, which grows with the support points.
            .growing_matrix::<T>(n_samples, points);
        let weights = if method == SelectionMethod::Plain {
            plain
        } else {
            let factorized = points.min(Self::most_factorized_points(method, n_samples));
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
        };
        weights
            // The input of the FFT.
            .vectors::<T>(1, n_samples)
            // The DFT, as it comes from the FFT and in the type of the crate,
            // and the values the approximant takes.
            .vectors::<ComplexOf<T>>(3, n_samples)
            // The FFT of any length: the scratch buffer, and the twiddle
            // factors of two plans.
            .vectors::<ComplexOf<T>>(8 + 2 * 10, n_samples)
            // The roots of unity.
            .vectors::<Complex<f64>>(1, n_samples)
            // The DFT frequencies that are no support points, and the
            // differences between the DFT and three approximants.
            .vectors::<usize>(1, n_samples)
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
            method,
            spectrum: Spectrum::new(n_samples),
            points: Vec::new(),
            others: Vec::new(),
            constraint: Constraint::Norm,
            coordinates: Vec::new(),
            work_matrix: Vec::new(),
            qr: UpdatedQr::new(),
            r: Vec::new(),
            #[cfg(test)]
            rebuilds: 0,
            svd: SvdWorkspace::new(),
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
    /// At the stage [`Stage::PronyRoots`], [`Error::NoConvergence`] when a
    /// singular value decomposition fails and [`Error::NumericalBreakdown`]
    /// when a value of the DFT or of a decomposition is not finite.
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

    /// PROTOTYPE: appends $g$ for the rows of the Loewner matrix.
    pub(crate) fn append_g(&self, out: &mut Vec<T>) {
        let g = &self.spectrum.g;
        self.spectrum
            .basis
            .append_vector(&self.others, |l| g[l], out);
    }

    /// Replaces the samples and drops the support points.
    fn start(&mut self, samples: &[T]) -> Result<(), Error> {
        self.points.clear();
        self.constraint = Constraint::Norm;
        self.coordinates.clear();
        self.spectrum.transform(samples)?;
        self.others.clear();
        self.others.extend(0..self.spectrum.len());
        self.cauchy.clear();
        self.qr.start(self.spectrum.n_samples);
        #[cfg(test)]
        {
            self.rebuilds = 0;
        }
        Ok(())
    }

    /// Makes the DFT frequency `k`, one of `others`, a support point, with its
    /// partner, appends their Cauchy columns and updates the factorization of
    /// the Loewner matrix.
    fn add(&mut self, k: usize) {
        self.others.retain(|&l| l != k);
        for k in std::iter::once(k).chain(self.spectrum.basis.partner(k)) {
            self.points.push(k);
            self.spectrum.append_cauchy_column(k, &mut self.cauchy);
        }
        if self.has_factorization() {
            self.update_factorization(k);
        }
    }

    /// Whether the weights for the support points chosen come from the
    /// factorization. Once they do not, they do not for more points either.
    fn has_factorization(&self) -> bool {
        self.points.len() <= Self::most_factorized_points(self.method, self.spectrum.n_samples)
    }

    /// Brings the factorization of the Loewner matrix up to date with the
    /// support point `k` just added: its rows are removed and its columns, with
    /// those of its partner, appended.
    fn update_factorization(&mut self, k: usize) {
        self.qr.remove_rows(self.spectrum.basis.rows(k));
        if self.qr.needs_rebuild() {
            self.qr.start(self.spectrum.n_samples);
            #[cfg(test)]
            {
                self.rebuilds += 1;
            }
        }
        // The columns of one support point and its partner at a time: those just
        // added, or all of them.
        while let Some(&k) = self.points.get(self.qr.cols()) {
            let first = self.qr.cols();
            let count = 1 + usize::from(self.spectrum.basis.partner(k).is_some());
            self.work_matrix.clear();
            self.spectrum.append_loewner(
                LoewnerValues::G,
                &self.others,
                &self.points[first..first + count],
                &mut self.work_matrix,
            );
            for column in self
                .work_matrix
                .chunks_exact(self.work_matrix.len() / count)
            {
                let rows = self
                    .others
                    .iter()
                    .flat_map(|&l| self.spectrum.basis.rows(l));
                self.qr.append(rows.zip(column.iter().copied()));
            }
        }
        self.qr.write_r(&mut self.r);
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
        let cols = self.points.len();
        // The factor R has the singular values and the right singular vectors of
        // the Loewner matrix.
        if self.has_factorization() {
            self.work_matrix.clone_from(&self.r);
        } else {
            self.work_matrix.clear();
            self.spectrum.append_loewner(
                LoewnerValues::G,
                &self.others,
                &self.points,
                &mut self.work_matrix,
            );
        }
        let matrix = &mut self.work_matrix;
        let coordinates = match constraint {
            Constraint::Norm => {
                smallest_right_singular_vector(&mut self.svd, matrix, cols)?.to_vec()
            }
            Constraint::ZeroSum => {
                // The reflector that maps the constraint to the first
                // coordinate: the other columns of the product with it belong
                // to a basis of the weights allowed.
                let rows = matrix.len() / cols;
                let reflector = sum_reflector(self.spectrum.basis, &self.points);
                reflector.apply_on_the_right(matrix, rows);
                let others = &matrix[rows..];
                let vector = smallest_right_singular_vector(&mut self.svd, others, cols - 1)?;
                let mut coordinates = vec![T::zero_impl()];
                coordinates.extend_from_slice(vector);
                reflector.apply_on_the_right(&mut coordinates, 1);
                coordinates
            }
        };
        let differences = self.differences(&coordinates);
        Ok(Approximant {
            constraint,
            coordinates,
            error: largest(&differences) / self.spectrum.size,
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
        let spectrum = &self.spectrum;
        let weights = spectrum.basis.weights(&self.points, coordinates);
        let rows = spectrum.len();
        let zero = <ComplexOf<T> as ComplexField>::zero_impl();
        refill(&mut self.denominators, rows, zero);
        refill(&mut self.numerators, rows, zero);
        let columns = self.cauchy.chunks_exact(rows);
        for ((&k, &w), column) in self.points.iter().zip(&weights).zip(columns) {
            let g_k = spectrum.value(&spectrum.g, k);
            let fractions = self.denominators.iter_mut().zip(&mut self.numerators);
            for ((denominator, numerator), &x) in fractions.zip(column) {
                let term = w * x;
                *numerator += term * g_k;
                *denominator += term;
            }
        }
        self.others
            .iter()
            .map(|&l| {
                let value = Field::div(self.numerators[l], self.denominators[l]);
                let difference = (value - spectrum.g[l]).abs();
                if Float::is_finite(difference) {
                    difference
                } else {
                    Real::<T>::infinity()
                }
            })
            .collect()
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
pub(crate) mod tests {
    use faer::Mat;

    use super::*;
    use crate::allocations;
    use crate::jacobi_svd::one_sided_jacobi_svd;
    use crate::test_support::{
        C64, Random, TestScalar, assert_within, in_all_scalars, samples_of_trial, unit_root,
        unit_root_difference,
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

    const METHODS: [SelectionMethod; 2] = [SelectionMethod::Plain, SelectionMethod::Fast];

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
            let mut kernel = SupportPoints::<T>::new(n, 1, SelectionMethod::Plain);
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
                let mut kernel = SupportPoints::<T>::new(n, n / 2 - 1, SelectionMethod::Plain);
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
                let mut kernel = SupportPoints::<T>::new(n, max_terms, method);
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
        kernel: &SupportPoints<T>,
        constraint: Constraint,
    ) -> Mat<C64> {
        let m = kernel.points.len();
        if constraint == Constraint::Norm {
            return Mat::identity(m, m);
        }
        let sum = kernel.basis().sum_of_the_weights(&kernel.points);
        let normal = Mat::from_fn(m, 1, |i, _| C64::from(sum[i]));
        let q = normal.qr().compute_Q();
        Mat::from_fn(m, m - 1, |i, j| q[(i, j + 1)])
    }

    /// The functions of [`the_selection_of_the_fast_variants_is_as_accurate`]: the number of
    /// samples, the maximum number of terms and the samples. Those of a complex
    /// scalar are modulated, so that their DFT has no symmetry.
    pub(crate) fn samples_of_functions<T: TestScalar>() -> Vec<(&'static str, usize, Vec<T>)> {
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
            for trial in 0..2 {
                let samples = samples_of_trial(trial, &exact, &mut random);
                kernel.select(&samples, Real::<T>::zero()).unwrap();
                rebuilds += kernel.rebuilds;
                assert!(name != "Dirichlet kernel" || kernel.rebuilds > 0);
                let points = kernel.points.clone();

                // The same steps once more, to look at each.
                kernel.start(&samples).unwrap();
                while let Some(&k) = points.get(kernel.points.len()) {
                    kernel.add(k);
                    steps += 1;
                    if kernel.has_factorization() {
                        worst_loss = worst_loss.max(kernel.qr.loss_of_orthogonality());
                    } else {
                        plain_steps += 1;
                    }
                    let m = kernel.points.len();
                    let mut loewner = Vec::new();
                    kernel.append_loewner(LoewnerValues::G, &mut loewner);
                    let loewner: Vec<C64> = loewner.iter().map(|x| x.to_c64()).collect();
                    let rows = loewner.len() / m;
                    let size = MatRef::from_column_major_slice(&loewner, rows, m)
                        .singular_values()
                        .unwrap()[0];
                    for constraint in [Constraint::Norm, Constraint::ZeroSum] {
                        if constraint == Constraint::ZeroSum && (!T::IS_REAL || m < 2) {
                            continue;
                        }
                        let approximant = kernel.approximant(constraint).unwrap();
                        let w: Vec<C64> =
                            (approximant.coordinates.iter().map(|w| w.to_c64())).collect();
                        let attained = norm(&accurate_product(&loewner, rows, &w)) / norm(&w);
                        let allowed = allowed_coordinates(&kernel, constraint);
                        let smallest = smallest_singular_value(&loewner, rows, &allowed);
                        let excess = (attained - smallest) / size / T::EPSILON;
                        worst_excess = worst_excess.max(excess);
                    }
                }
                assert_eq!(kernel.points, points, "{name}");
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

    /// The DFT is finite here, and the Loewner matrix overflows: the error is
    /// that of the plain selection. The support points added after that end the
    /// same way, although the factorization is built again from columns that are
    /// not finite.
    fn a_loewner_matrix_that_is_not_finite_is_an_error<T: TestScalar>(method: SelectionMethod) {
        let samples: Vec<T> = (0..64)
            .map(|k| T::from_parts(3e36 * f64::cos(k as f64), 0.0))
            .collect();
        let mut kernel = SupportPoints::<T>::new(64, 10, method);
        assert!(kernel.start(&samples).is_ok());

        let result = kernel.select(&samples, T::real_from_f64(1e-3));

        assert_eq!(result.unwrap_err(), BREAKDOWN);
        kernel.start(&samples).unwrap();
        for k in [9, 11, 13, 20] {
            kernel.add(k);
            assert_eq!(kernel.has_factorization(), method == SelectionMethod::Fast);
            let result = kernel.approximant(Constraint::Norm);
            assert_eq!(result.unwrap_err(), BREAKDOWN);
        }
        assert_eq!(kernel.rebuilds > 0, method == SelectionMethod::Fast);
        // The buffers serve again.
        let samples = vec![T::one_impl(); 64];
        assert!(kernel.select(&samples, T::real_from_f64(1e-3)).is_ok());
    }

    #[test]
    fn a_loewner_matrix_that_is_not_finite_is_an_error_in_single_precision() {
        for method in METHODS {
            a_loewner_matrix_that_is_not_finite_is_an_error::<f32>(method);
            a_loewner_matrix_that_is_not_finite_is_an_error::<Complex<f32>>(method);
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

    /// `n` samples of noise, for which a selection needs every support point
    /// there is room for.
    fn noise<T: TestScalar>(random: &mut Random, n: usize) -> Vec<T> {
        (0..n).map(|_| random.scalar()).collect()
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

        let frequencies = kernel.spectrum.len();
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
