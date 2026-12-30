//! The real basis of the ESPIRA methods: the vectors over the DFT frequencies
//! in which the weights and the matrices that belong to real samples are real
//! (ADR 0012).
//!
//! The DFT of $N$ real samples satisfies $F_{N-k} = \bar F_k$, and so do the
//! roots of unity $x_k = e^{2 \pi i k / N}$ and the weights $w_k$ of an
//! approximant. The DFT frequency $N - k$ is the partner of $k$; 0 and
//! $N / 2$ are their own partners. The basis has for a pair $k$, $N - k$ the
//! columns of
//!
//! $$ \frac{1}{\sqrt 2} \begin{pmatrix} 1 & i \\\\ 1 & -i \end{pmatrix} , $$
//!
//! and the unit vector for a DFT frequency that is its own partner. It is
//! orthonormal. Every factor $\sqrt 2$ in the kernels of the ESPIRA methods
//! comes from it, and is in this module.
//!
//! For complex samples every DFT frequency counts as its own partner, and the
//! basis is that of the unit vectors.
//!
//! In a list `points` of support points a partner comes right after the DFT
//! frequency it belongs to.

use std::marker::PhantomData;
use std::ops::Range;

use crate::prony::{ComplexOf, real_of, to_complex};
use crate::scalar::{Field, Real, Scalar};

/// The real basis for a number of samples of the type `T`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RealBasis<T> {
    n_samples: usize,
    scalar: PhantomData<T>,
}

impl<T: Scalar> RealBasis<T> {
    pub(crate) fn new(n_samples: usize) -> Self {
        Self {
            n_samples,
            scalar: PhantomData,
        }
    }

    /// The partner $N - k$ of the DFT frequency `k` for real samples; `None`
    /// when it is its own partner, and for complex samples.
    pub(crate) fn partner(self, k: usize) -> Option<usize> {
        (T::IS_REAL && k != 0 && 2 * k != self.n_samples).then(|| self.n_samples - k)
    }

    /// The rows of the DFT frequency `k` in a matrix of
    /// [`append_matrix`](Self::append_matrix) with a row for every DFT
    /// frequency, where `k` stands for its partner as well.
    pub(crate) fn rows(self, k: usize) -> Range<usize> {
        if T::IS_REAL {
            // One for 0 and two for each of the others before `k`.
            let first = (2 * k).saturating_sub(1);
            first..first + 1 + usize::from(self.partner(k).is_some())
        } else {
            k..k + 1
        }
    }

    /// The DFT frequencies of `points` without the partners that follow
    /// them, each with its position in `points` and its partner.
    fn pairs(self, points: &[usize]) -> impl Iterator<Item = (usize, usize, Option<usize>)> {
        let mut at = 0;
        std::iter::from_fn(move || {
            let &k = points.get(at)?;
            let position = at;
            let partner = self.partner(k);
            at += 1;
            if partner.is_some() {
                debug_assert_eq!(points.get(at).copied(), partner);
                at += 1;
            }
            Some((position, k, partner))
        })
    }

    /// The weights $w_k$ of `points` from their coordinates: a pair with the
    /// coordinates $a$, $b$ has $w_k = \bar w_{N-k} = (a + i b) / \sqrt 2$.
    pub(crate) fn weights(self, points: &[usize], coordinates: &[T]) -> Vec<ComplexOf<T>> {
        let half = real_of::<T>(std::f64::consts::FRAC_1_SQRT_2);
        let mut weights = Vec::with_capacity(points.len());
        for (at, _, partner) in self.pairs(points) {
            if partner.is_some() {
                let (a, b) = (coordinates[at].real(), coordinates[at + 1].real());
                let weight = <ComplexOf<T> as Field>::from_re_im(half * a, half * b);
                weights.extend([weight, weight.conj()]);
            } else {
                weights.push(to_complex(coordinates[at]));
            }
        }
        weights
    }

    /// The coefficients of $\sum_k w_k$ over `points` as a function of the
    /// coordinates of the weights, which are real: the share
    /// $w_k + w_{N-k}$ of a pair is $\sqrt 2 \\, a$. The sum of their squares
    /// is `points.len()`.
    pub(crate) fn sum_of_the_weights(self, points: &[usize]) -> Vec<f64> {
        let mut coefficients = Vec::with_capacity(points.len());
        for (_, _, partner) in self.pairs(points) {
            if partner.is_some() {
                coefficients.extend([std::f64::consts::SQRT_2, 0.0]);
            } else {
                coefficients.push(1.0);
            }
        }
        coefficients
    }

    /// The diagonal matrix of `values`, one for each of `points`, in the
    /// basis, column-major. The value of a partner has to be the conjugate of
    /// the one before it, and is not read. A pair gives a block of the order
    /// two.
    pub(crate) fn diagonal(self, points: &[usize], values: &[ComplexOf<T>]) -> Vec<T> {
        debug_assert_eq!(values.len(), points.len());
        let size = points.len();
        let mut matrix = vec![T::zero_impl(); size * size];
        for (at, _, partner) in self.pairs(points) {
            let (re, im) = (values[at].real(), values[at].imag());
            let diagonal = at * (size + 1);
            matrix[diagonal] = T::from_re_im(re, im);
            if partner.is_some() {
                matrix[diagonal + 1] = T::from_real(im);
                matrix[diagonal + size] = T::from_real(-im);
                matrix[diagonal + size + 1] = T::from_real(re);
            }
        }
        matrix
    }

    /// Appends the matrix $A D + v e^T$ to `out`, column-major, for the
    /// [diagonal matrix](Self::diagonal) $D$ of `values` and the coefficients
    /// $e$ of the [sum of the weights](Self::sum_of_the_weights) over `points`.
    /// Nothing else is allocated.
    ///
    /// `matrix` is $A$, column-major with a column for each of `points`, and
    /// `vector` is $v$. `values` gives the value of a DFT frequency; that of a
    /// partner is not read.
    pub(crate) fn append_shifted(
        self,
        points: &[usize],
        values: impl Fn(usize) -> ComplexOf<T>,
        matrix: &[T],
        vector: &[T],
        out: &mut Vec<T>,
    ) {
        let root = real_of::<T>(std::f64::consts::SQRT_2);
        let rows = vector.len();
        let column = |at: usize| &matrix[at * rows..][..rows];
        for (at, k, partner) in self.pairs(points) {
            let value = values(k);
            let (re, im) = (value.real(), value.imag());
            if partner.is_some() {
                let pair = || column(at).iter().zip(column(at + 1));
                out.extend(
                    pair()
                        .zip(vector)
                        .map(|((&a, &b), &v)| a.mul_real(re) + b.mul_real(im) + v.mul_real(root)),
                );
                out.extend(pair().map(|(&a, &b)| b.mul_real(re) - a.mul_real(im)));
            } else {
                let value = T::from_re_im(re, im);
                out.extend(column(at).iter().zip(vector).map(|(&a, &v)| a * value + v));
            }
        }
    }

    /// Appends the vector $U_r^{\ast} v$ to `out`, for the matrix $U_r$ of
    /// [`append_matrix`](Self::append_matrix) and its `rows`. `entry` gives the
    /// entry of $v$ for a DFT frequency; for real samples that for a partner has
    /// to be the conjugate.
    pub(crate) fn append_vector(
        self,
        rows: &[usize],
        entry: impl Fn(usize) -> ComplexOf<T>,
        out: &mut Vec<T>,
    ) {
        let root = real_of::<T>(std::f64::consts::SQRT_2);
        for &l in rows {
            let a = entry(l);
            if self.partner(l).is_some() {
                out.extend([a.real(), a.imag()].map(|x| T::from_real(root * x)));
            } else {
                out.push(T::from_re_im(a.real(), a.imag()));
            }
        }
    }

    /// Appends the matrix $U_r^{\ast} A U_c$ to `out`, column-major, for the
    /// matrices $U_r$ and $U_c$ of the basis vectors of its rows and columns.
    ///
    /// `column(k)` gives the column of $A$ for the DFT frequency $k$, as a
    /// function of the DFT frequency of the row. For real samples the entry
    /// for the partners of a row and a column has to be the conjugate of
    /// theirs. The columns are those of `points`. `rows` has no partners: a
    /// row stands for its partner as well, and gives two rows then.
    pub(crate) fn append_matrix<C>(
        self,
        rows: &[usize],
        points: &[usize],
        column: impl Fn(usize) -> C,
        out: &mut Vec<T>,
    ) where
        C: Fn(usize) -> ComplexOf<T>,
    {
        let root = real_of::<T>(std::f64::consts::SQRT_2);
        let real = |x: Real<T>| T::from_real(x);
        for (_, k, partner) in self.pairs(points) {
            let entry = column(k);
            match partner {
                None => self.append_vector(rows, entry, out),
                Some(partner) => {
                    let entry_of_partner = column(partner);
                    for &l in rows {
                        let a = entry(l);
                        if self.partner(l).is_some() {
                            let b = entry_of_partner(l);
                            out.extend([real(a.real() + b.real()), real(a.imag() + b.imag())]);
                        } else {
                            out.push(real(root * a.real()));
                        }
                    }
                    for &l in rows {
                        let a = entry(l);
                        if self.partner(l).is_some() {
                            let b = entry_of_partner(l);
                            out.extend([real(b.imag() - a.imag()), real(a.real() - b.real())]);
                        } else {
                            out.push(real(-root * a.imag()));
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use faer::Mat;
    use num_traits::One;

    use super::*;
    use crate::test_support::{C64, Random, TestScalar, in_all_scalars};

    /// The numbers of samples and lists of DFT frequencies for real samples:
    /// pairs, in either order, and those that are their own partners.
    const CASES: [(usize, &[usize]); 6] = [
        (8, &[]),
        (8, &[0]),
        (8, &[4, 3, 5, 0]),
        (8, &[7, 1, 4, 2, 6]),
        (9, &[4, 5, 0, 1, 8]),
        (9, &[2, 7]),
    ];

    /// The rows of the DFT frequencies stored follow each other, and are as many
    /// as there are samples.
    fn every_row_belongs_to_a_frequency<T: TestScalar>() {
        for n in [4, 5, 8, 9] {
            let basis = RealBasis::<T>::new(n);
            let stored = if T::IS_REAL { n / 2 + 1 } else { n };
            let mut next = 0;
            for k in 0..stored {
                let rows = basis.rows(k);
                assert_eq!(rows.start, next);
                let mut matrix = Vec::new();
                let entry =
                    |_| |_| <ComplexOf<T> as Field>::from_re_im(Real::<T>::one(), Real::<T>::one());
                basis.append_matrix(&[k], &[0], entry, &mut matrix);
                assert_eq!(rows.len(), matrix.len(), "{n}, {k}");
                next = rows.end;
            }
            assert_eq!(next, n);
        }
    }

    #[test]
    fn every_row_belongs_to_a_frequency_in_all_scalars() {
        in_all_scalars!(every_row_belongs_to_a_frequency);
    }

    /// The basis vectors of the DFT frequencies `points`, written out.
    fn basis_vectors<T: TestScalar>(n: usize, points: &[usize]) -> Mat<C64> {
        let mut u = Mat::zeros(points.len(), points.len());
        let half = 0.5f64.sqrt();
        let mut at = 0;
        while at < points.len() {
            if !T::IS_REAL || (n - points[at]) % n == points[at] {
                u[(at, at)] = C64::ONE;
                at += 1;
            } else {
                assert_eq!(points[at] + points[at + 1], n);
                u[(at, at)] = C64::from(half);
                u[(at + 1, at)] = C64::from(half);
                u[(at, at + 1)] = C64::new(0.0, half);
                u[(at + 1, at + 1)] = C64::new(0.0, -half);
                at += 2;
            }
        }
        u
    }

    fn assert_close<T: TestScalar>(found: C64, expected: C64) {
        let error = (found - expected).norm();
        assert!(error <= 8.0 * T::EPSILON, "{found} in place of {expected}");
    }

    /// A number for each DFT frequency, with conjugate numbers for partners
    /// if the scalar is real.
    fn values<T: TestScalar>(n: usize, random: &mut Random) -> Vec<C64> {
        let z: Vec<C64> = (0..n).map(|_| random.scalar()).collect();
        (0..n)
            .map(|k| match T::IS_REAL {
                true => (z[k] + z[(n - k) % n].conj()) / 2.0,
                false => z[k],
            })
            .collect()
    }

    fn rounded<T: TestScalar>(z: C64) -> ComplexOf<T> {
        <ComplexOf<T> as Field>::from_re_im(T::real_from_f64(z.re), T::real_from_f64(z.im))
    }

    fn widened<T: TestScalar>(z: ComplexOf<T>) -> C64 {
        C64::new(T::real_to_f64(z.real()), T::real_to_f64(z.imag()))
    }

    fn the_weights_and_their_sum_are_those_of_the_basis_vectors<T: TestScalar>() {
        let mut random = Random(158);
        for (n, points) in CASES {
            let basis = RealBasis::<T>::new(n);
            let u = basis_vectors::<T>(n, points);
            let coordinates: Vec<T> = points.iter().map(|_| random.scalar()).collect();

            let weights = basis.weights(points, &coordinates);
            let coefficients = basis.sum_of_the_weights(points);

            assert_eq!(
                (weights.len(), coefficients.len()),
                (points.len(), points.len())
            );
            for (i, &weight) in weights.iter().enumerate() {
                let expected = (0..points.len())
                    .map(|j| u[(i, j)] * coordinates[j].to_c64())
                    .sum();
                assert_close::<T>(widened::<T>(weight), expected);
            }
            for (j, &coefficient) in coefficients.iter().enumerate() {
                let expected = (0..points.len()).map(|i| u[(i, j)]).sum();
                assert_close::<T>(C64::from(coefficient), expected);
            }
        }
    }

    #[test]
    fn the_weights_and_their_sum_are_those_of_the_basis_vectors_in_all_scalars() {
        in_all_scalars!(the_weights_and_their_sum_are_those_of_the_basis_vectors);
    }

    fn a_diagonal_matrix_is_that_of_the_basis_vectors<T: TestScalar>() {
        let mut random = Random(159);
        for (n, points) in CASES {
            let u = basis_vectors::<T>(n, points);
            let values = values::<T>(n, &mut random);
            let size = points.len();
            let rounded: Vec<_> = points.iter().map(|&k| rounded::<T>(values[k])).collect();

            let found = RealBasis::<T>::new(n).diagonal(points, &rounded);

            assert_eq!(found.len(), size * size);
            let d = Mat::from_fn(size, size, |i, j| {
                if i == j { values[points[i]] } else { C64::ZERO }
            });
            let expected = u.adjoint() * d * &u;
            for (at, &entry) in found.iter().enumerate() {
                assert_close::<T>(entry.to_c64(), expected[(at % size, at / size)]);
            }
        }
    }

    #[test]
    fn a_diagonal_matrix_is_that_of_the_basis_vectors_in_all_scalars() {
        in_all_scalars!(a_diagonal_matrix_is_that_of_the_basis_vectors);
    }

    fn a_shifted_matrix_is_that_of_the_basis_vectors<T: TestScalar>() {
        let mut random = Random(161);
        for (n, points) in CASES {
            let u = basis_vectors::<T>(n, points);
            let values = values::<T>(n, &mut random);
            let (rows, cols) = (3, points.len());
            let a: Mat<T> = random.matrix(rows, cols);
            let v: Vec<T> = (0..rows).map(|_| random.scalar()).collect();
            let entries: Vec<T> = (0..cols)
                .flat_map(|j| (0..rows).map(move |i| (i, j)))
                .map(|(i, j)| a[(i, j)])
                .collect();

            // What is there stays.
            let mut found = vec![T::from_parts(7.0, 0.0)];
            RealBasis::<T>::new(n).append_shifted(
                points,
                |k| rounded::<T>(values[k]),
                &entries,
                &v,
                &mut found,
            );

            assert_eq!(found[0].to_c64(), C64::from(7.0));
            assert_eq!(found.len(), 1 + rows * cols);
            // (A U^H D + v (1, ..., 1)) U, with D and the ones as they are for
            // the DFT frequencies.
            let a = Mat::from_fn(rows, cols, |i, j| a[(i, j)].to_c64()) * u.adjoint();
            let expected = Mat::from_fn(rows, cols, |i, j| {
                a[(i, j)] * values[points[j]] + v[i].to_c64()
            }) * &u;
            for (at, &entry) in found[1..].iter().enumerate() {
                assert_close::<T>(entry.to_c64(), expected[(at % rows, at / rows)]);
            }
        }
    }

    #[test]
    fn a_shifted_matrix_is_that_of_the_basis_vectors_in_all_scalars() {
        in_all_scalars!(a_shifted_matrix_is_that_of_the_basis_vectors);
    }

    fn a_vector_is_that_of_the_basis_vectors<T: TestScalar>() {
        let mut random = Random(162);
        for (n, points) in CASES {
            let v = values::<T>(n, &mut random);
            // A row stands for its partner as well.
            let rows: Vec<usize> = (points.iter().copied())
                .filter(|&l| !T::IS_REAL || 2 * l <= n)
                .collect();
            let all_rows: Vec<usize> = rows
                .iter()
                .flat_map(|&l| match (n - l) % n {
                    partner if T::IS_REAL && partner != l => vec![l, partner],
                    _ => vec![l],
                })
                .collect();

            // What is there stays.
            let mut found = vec![T::from_parts(7.0, 0.0)];
            RealBasis::<T>::new(n).append_vector(&rows, |l| rounded::<T>(v[l]), &mut found);

            assert_eq!(found[0].to_c64(), C64::from(7.0));
            assert_eq!(found.len(), 1 + all_rows.len());
            let u = basis_vectors::<T>(n, &all_rows);
            for (j, &entry) in found[1..].iter().enumerate() {
                let expected = (0..all_rows.len())
                    .map(|i| u[(i, j)].conj() * v[all_rows[i]])
                    .sum();
                assert_close::<T>(entry.to_c64(), expected);
            }
        }
    }

    #[test]
    fn a_vector_is_that_of_the_basis_vectors_in_all_scalars() {
        in_all_scalars!(a_vector_is_that_of_the_basis_vectors);
    }

    /// The matrix with the entries `p_l q_k`, for two numbers `p` and `q` for
    /// each DFT frequency. It is not symmetric.
    fn a_matrix_is_that_of_the_basis_vectors<T: TestScalar>() {
        let mut random = Random(160);
        for (n, points) in CASES {
            let basis = RealBasis::<T>::new(n);
            let p = values::<T>(n, &mut random);
            let q = values::<T>(n, &mut random);
            let entry = |l: usize, k: usize| p[l] * q[k];
            let rows: Vec<usize> = (0..n)
                .filter(|l| !points.contains(l) && (!T::IS_REAL || 2 * l <= n))
                .collect();
            let all_rows: Vec<usize> = rows
                .iter()
                .flat_map(|&l| match (n - l) % n {
                    partner if T::IS_REAL && partner != l => vec![l, partner],
                    _ => vec![l],
                })
                .collect();

            // What is there stays.
            let mut found = vec![T::from_parts(7.0, 0.0)];
            basis.append_matrix(
                &rows,
                points,
                |k| move |l| rounded::<T>(entry(l, k)),
                &mut found,
            );

            assert_eq!(found[0].to_c64(), C64::from(7.0));
            assert_eq!(found.len(), 1 + (n - points.len()) * points.len());
            let a = Mat::from_fn(all_rows.len(), points.len(), |i, j| {
                entry(all_rows[i], points[j])
            });
            let expected =
                basis_vectors::<T>(n, &all_rows).adjoint() * a * basis_vectors::<T>(n, points);
            for (at, &entry) in found[1..].iter().enumerate() {
                let expected = expected[(at % all_rows.len(), at / all_rows.len())];
                assert_close::<T>(entry.to_c64(), expected);
            }
        }
    }

    #[test]
    fn a_matrix_is_that_of_the_basis_vectors_in_all_scalars() {
        in_all_scalars!(a_matrix_is_that_of_the_basis_vectors);
    }
}
