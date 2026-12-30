//! The Loewner matrices of the ESPIRA methods: the DFT of the samples, and
//! the division of the DFT frequencies into support points and others.
//!
//! With the DFT $F_k$ of the $N$ samples, the roots of unity
//! $x_k = e^{2 \pi i k / N}$ and $g_k = F_k / x_k$, the matrices have a
//! column for each support point $k$, a row for each other DFT frequency $l$
//! and the entries
//!
//! $$ L(0)_{lk} = \frac{g_l - g_k}{x_l - x_k} , \qquad
//!    L(1)_{lk} = \frac{F_l - F_k}{x_l - x_k} . $$
//!
//! For real samples they are formed in the [real basis](crate::real_basis),
//! where they are real.
//!
//! The rows have two orders. A matrix has the rows of the DFT frequencies that
//! are no support points, one after the other. A factorization that is updated
//! from step to step has a row for every DFT frequency, so that a row keeps its
//! number. How the two belong together is known to this module only.

use std::ops::Range;

use num_complex::Complex;
use num_traits::{Float, Zero};

use crate::error::{Error, Stage};
use crate::hankel::FftPair;
use crate::prony::{ComplexOf, real_of};
use crate::real_basis::RealBasis;
use crate::scalar::{Field, Real, Scalar};
use crate::storage::Storage;

/// A QR factorization of a Loewner matrix is used as long as there are at least
/// this many samples for each support point (ADR 0013): the updated one of the
/// [approximant weights](crate::approximant_weights), and that of the
/// [Prony roots](crate::espira_roots).
const SAMPLES_PER_POINT: usize = 3;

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

/// The DFT of the samples with the roots of unity it belongs to, and the
/// support points chosen so far.
///
/// The DFT of real samples satisfies $F_{N-k} = \bar F_k$. Only the DFT
/// frequencies $k \le N / 2$ are stored for them, and each stands for its
/// partner as well.
pub(crate) struct LoewnerMatrices<T: Scalar> {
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
    /// The support points in the order of their selection, a partner right
    /// after the point it belongs to.
    points: Vec<usize>,
    /// The other DFT frequencies stored, ascending.
    others: Vec<usize>,
}

impl<T: Scalar> LoewnerMatrices<T> {
    /// The number of DFT frequencies stored for `n_samples` samples.
    pub(crate) fn frequencies(n_samples: usize) -> usize {
        <T::Fft as FftPair<T>>::spectrum_len(n_samples)
    }

    /// The largest number of support points for which a QR factorization of a
    /// Loewner matrix pays, whatever the method of the selection.
    pub(crate) fn most_points_of_a_factorization(n_samples: usize) -> usize {
        n_samples / SAMPLES_PER_POINT
    }

    /// The large buffers for `n_samples` samples, those of the FFT included.
    /// Nothing is allocated.
    pub(crate) fn storage(n_samples: usize) -> Storage {
        Storage::new()
            // The input of the FFT.
            .vectors::<T>(1, n_samples)
            // The DFT, as it comes from the FFT and in the type of the crate,
            // and g.
            .vectors::<ComplexOf<T>>(3, n_samples)
            // The FFT of any length: the scratch buffer, and the twiddle
            // factors of two plans.
            .vectors::<ComplexOf<T>>(8 + 2 * 10, n_samples)
            // The roots of unity.
            .vectors::<Complex<f64>>(1, n_samples)
            // The DFT frequencies that are no support points.
            .vectors::<usize>(1, n_samples)
    }

    /// The matrices for `n_samples` samples, which [`start`](Self::start)
    /// takes.
    pub(crate) fn new(n_samples: usize) -> Self {
        let fft = <T::Fft as FftPair<T>>::new(n_samples);
        let len = Self::frequencies(n_samples);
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
            points: Vec::new(),
            others: Vec::new(),
        }
    }

    /// Replaces the samples and drops the support points.
    ///
    /// # Errors
    ///
    /// [`Error::NumericalBreakdown`] when a value of the DFT is not finite.
    pub(crate) fn start(&mut self, samples: &[T]) -> Result<(), Error> {
        self.points.clear();
        self.others.clear();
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
        self.others.extend(0..self.len());
        Ok(())
    }

    /// Makes the DFT frequency `k`, one of [`others`](Self::others), a support
    /// point, with its partner.
    pub(crate) fn add(&mut self, k: usize) {
        self.others.retain(|&l| l != k);
        self.points.push(k);
        self.points.extend(self.basis.partner(k));
    }

    /// The number of samples.
    pub(crate) fn n_samples(&self) -> usize {
        self.n_samples
    }

    /// The number of DFT frequencies stored.
    pub(crate) fn len(&self) -> usize {
        self.bins.len()
    }

    /// $g_k$ for the DFT frequencies stored.
    pub(crate) fn g(&self) -> &[ComplexOf<T>] {
        &self.g
    }

    /// $g_k$ for any DFT frequency `k`.
    pub(crate) fn g_at(&self, k: usize) -> ComplexOf<T> {
        self.value(&self.g, k)
    }

    /// The largest modulus of $g$, which is that of the DFT.
    pub(crate) fn size(&self) -> Real<T> {
        self.size
    }

    /// The support points in the order in which they were added. For real
    /// samples they are closed under $k \to N - k$, and $0 < k < N / 2$ is
    /// followed by $N - k$.
    pub(crate) fn points(&self) -> &[usize] {
        &self.points
    }

    /// The DFT frequencies stored that are no support points, ascending.
    pub(crate) fn others(&self) -> &[usize] {
        &self.others
    }

    /// The [real basis](crate::real_basis) for the number of samples.
    pub(crate) fn basis(&self) -> RealBasis<T> {
        self.basis
    }

    /// $e^{\pi i j / N}$ for $j < 2 N$.
    fn half_turn(&self, j: usize) -> Complex<f64> {
        match j.checked_sub(self.n_samples) {
            Some(j) => -self.half_turns[j],
            None => self.half_turns[j],
        }
    }

    /// The root of unity $x_k = e^{2 \pi i k / N}$ of the DFT frequency `k`.
    pub(crate) fn unit_root(&self, k: usize) -> ComplexOf<T> {
        let root = self.half_turn(2 * k);
        <ComplexOf<T> as Field>::from_re_im(real_of::<T>(root.re), real_of::<T>(root.im))
    }

    /// $1 / (x_l - x_k)$ for $l \ne k$, from
    /// $x_l - x_k = 2 i \sin(\pi (l - k) / N) \\, e^{\pi i (l + k) / N}$: the
    /// plain difference would cancel.
    pub(crate) fn inverse_difference(&self, l: usize, k: usize) -> ComplexOf<T> {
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

    /// The `values` for the DFT frequencies stored.
    fn stored(&self, values: LoewnerValues) -> &[ComplexOf<T>] {
        match values {
            LoewnerValues::G => &self.g,
            LoewnerValues::Dft => &self.dft,
        }
    }

    /// Appends the Loewner matrix of `values` to `out`, column-major: a column
    /// for each support point and a row for each other DFT frequency. For real
    /// samples it is a real matrix, in the [real basis](crate::real_basis).
    pub(crate) fn append(&self, values: LoewnerValues, out: &mut Vec<T>) {
        self.append_columns(values, &self.points, out);
    }

    /// Appends the columns of `points` of the Loewner matrix of `values` to
    /// `out`. A partner follows the point it belongs to.
    fn append_columns(&self, values: LoewnerValues, points: &[usize], out: &mut Vec<T>) {
        let v = self.stored(values);
        let column = |k: usize| {
            let v_k = self.value(v, k);
            move |l: usize| (v[l] - v_k) * self.inverse_difference(l, k)
        };
        // The rows of the DFT frequencies stored stand for their partners as
        // well.
        self.basis.append_matrix(&self.others, points, column, out);
    }

    /// Appends the vector $g$ to `out`, in the rows of
    /// [`append`](Self::append).
    pub(crate) fn append_g(&self, out: &mut Vec<T>) {
        self.basis.append_vector(&self.others, |l| self.g[l], out);
    }

    /// The rows of the DFT frequency `k`, one of those stored, and of its
    /// partner in a matrix with a row for every DFT frequency.
    pub(crate) fn full_rows(&self, k: usize) -> Range<usize> {
        self.basis.rows(k)
    }

    /// The columns of $L(0)$ for the support point at `position` in
    /// [`points`](Self::points) and for its partner, which follows it. A column
    /// is given by its entries, each with its row in a matrix with a row for
    /// every DFT frequency ([`full_rows`](Self::full_rows)); the rows of the
    /// support points are left out. `buffer` is overwritten.
    pub(crate) fn full_columns<'a>(
        &'a self,
        position: usize,
        buffer: &'a mut Vec<T>,
    ) -> impl ExactSizeIterator<Item = impl Iterator<Item = (usize, T)>> {
        let count = 1 + usize::from(self.basis.partner(self.points[position]).is_some());
        buffer.clear();
        self.append_columns(
            LoewnerValues::G,
            &self.points[position..position + count],
            buffer,
        );
        buffer.chunks_exact(buffer.len() / count).map(|column| {
            let rows = self.others.iter().flat_map(|&l| self.full_rows(l));
            rows.zip(column.iter().copied())
        })
    }

    /// The `values` of all DFT frequencies, those not stored included.
    #[cfg(test)]
    pub(crate) fn all_values(&self, values: LoewnerValues) -> Vec<ComplexOf<T>> {
        let v = self.stored(values);
        (0..self.n_samples).map(|k| self.value(v, k)).collect()
    }
}

#[cfg(test)]
mod tests {
    use faer::Mat;

    use super::*;
    use crate::test_support::{
        C64, Random, TestScalar, all_values, assert_within, in_all_scalars, loewner_by_definition,
        unit_root, unit_root_difference,
    };

    // The tolerances, in units of the machine epsilon, are about four times the
    // largest value measured on arm64 over the four scalars. `cargo test loewner
    // -- --nocapture` prints the values.

    /// The roots of unity and the DFT; measured 1.8 and 1.3, both in double
    /// precision, which the reference is computed in as well.
    const SPECTRUM_TOLERANCE: f64 = 7.0;
    /// The inverse differences of the roots of unity, relative; measured 2.5.
    const INVERSE_DIFFERENCE_TOLERANCE: f64 = 10.0;
    /// The singular values; measured 9.0 in double precision, where those of
    /// the reference have rounding errors of that size, and 1.0 in single.
    const SINGULAR_VALUES_TOLERANCE: f64 = 36.0;

    /// The DFT and `g` against their definition, from the exact samples.
    fn the_spectrum_is_that_of_the_definition<T: TestScalar>()
    where
        ComplexOf<T>: TestScalar,
    {
        let mut random = Random(1290);
        let (mut worst, mut worst_root) = (0.0f64, 0.0f64);
        for n in [4, 5, 12, 16, 17, 101] {
            let mut matrices = LoewnerMatrices::<T>::new(n);
            for _ in 0..20 {
                let samples: Vec<T> = (0..n).map(|_| random.scalar()).collect();
                matrices.start(&samples).unwrap();
                let dft = all_values(&matrices, LoewnerValues::Dft);
                let g = all_values(&matrices, LoewnerValues::G);
                let size: f64 = samples.iter().map(|x| x.to_c64().norm()).sum();
                for k in 0..n {
                    let root_error = (matrices.unit_root(k).to_c64() - unit_root(n, k)).norm();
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
        let matrices = LoewnerMatrices::<T>::new(n);
        let mut worst = 0.0f64;
        for k in 0..n {
            // The last one has the neighbour 0.
            let l = (k + 1) % n;
            for (l, k) in [(l, k), (k, l)] {
                let found = matrices.inverse_difference(l, k).to_c64();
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

    /// The matrix as computed, which is in the real basis for real samples,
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
                let mut matrices = LoewnerMatrices::<T>::new(n);
                matrices.start(&samples).unwrap();
                for &k in chosen {
                    matrices.add(k);
                }
                let points = matrices.points();
                for values in [LoewnerValues::G, LoewnerValues::Dft] {
                    let mut matrix = Vec::new();
                    matrices.append(values, &mut matrix);
                    assert_eq!(matrix.len(), (n - points.len()) * points.len());
                    let matrix = Mat::from_fn(n - points.len(), points.len(), |i, j| {
                        matrix[i + j * (n - points.len())].to_c64()
                    });

                    let expected = loewner_by_definition(&all_values(&matrices, values), points)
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

    /// The columns with a row for every DFT frequency have the entries of the
    /// matrix in the rows of the frequencies that are no support points.
    fn the_full_columns_are_those_of_the_matrix<T: TestScalar>() {
        let mut random = Random(185);
        for n in [16, 17] {
            let samples: Vec<T> = (0..n).map(|_| random.scalar()).collect();
            let mut matrices = LoewnerMatrices::<T>::new(n);
            matrices.start(&samples).unwrap();
            for k in [3, 0, n / 2] {
                matrices.add(k);
            }
            let mut matrix = Vec::new();
            matrices.append(LoewnerValues::G, &mut matrix);

            let m = matrices.points().len();
            let mut full = vec![T::zero_impl(); n * m];
            let mut buffer = Vec::new();
            let mut position = 0;
            while position < m {
                for column in matrices.full_columns(position, &mut buffer) {
                    for (row, entry) in column {
                        full[row + position * n] = entry;
                    }
                    position += 1;
                }
            }

            let removed: Vec<usize> = [3, 0, n / 2]
                .into_iter()
                .flat_map(|k| matrices.full_rows(k))
                .collect();
            assert_eq!(removed.len(), m);
            let kept: Vec<T> = (0..n * m)
                .filter(|i| !removed.contains(&(i % n)))
                .map(|i| full[i])
                .collect();
            assert!(kept == matrix, "{}, {n}", T::TAG);
        }
    }

    #[test]
    fn the_full_columns_are_those_of_the_matrix_in_all_scalars() {
        in_all_scalars!(the_full_columns_are_those_of_the_matrix);
    }
}
