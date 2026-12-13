//! Rank-revealing decomposition of a self-adjoint quasi-Cauchy matrix.
//!
//! For vectors $a$ and $x$ of length $n$, with $\operatorname{Re} x_i > 0$,
//! the self-adjoint quasi-Cauchy matrix is
//!
//! $$ C_{ij} = \frac{a_i \\, \overline{a_j}}{x_i + \overline{x_j}}
//!    \quad (i, j = 1, \dots, n). $$
//!
//! It is positive definite and, in the applications of the crate, of low
//! numerical rank $m$. [`self_adjoint_quasi_cauchy_rrd`] computes the partial
//! Cholesky decomposition
//!
//! $$ C \approx (PL) \\, D^2 \\, (PL)^{\ast}, $$
//!
//! with $L$ an $n \times m$ unit lower trapezoidal matrix, $D$ an
//! $m \times m$ positive diagonal matrix and $P$ a permutation, each entry of
//! the factors being computed to high relative accuracy.
//!
//! The decomposition is the Gaussian elimination with complete pivoting of
//! Demmel, carried out on the parameters $a$ and $x$ instead of the entries
//! of $C$ (Algorithms 2 and 3 of Haut and Beylkin). The pivots are the
//! diagonal elements of the successive Schur complements, in non-increasing
//! order; the elimination stops at the first pivot below the threshold. The
//! cost is $O(n m^2)$.
//!
//! This is a port of `SelfAdjointQuasiCauchyRRD` of
//! `cpp/include/mxpfit/quasi_cauchy_rrd.hpp` that keeps its order of
//! operations.
//!
//! 1. J. Demmel, "Accurate singular value decompositions of structured
//!    matrices", SIAM J. Matrix Anal. Appl. **21** (1999) 562-580.
//! 2. T. S. Haut and G. Beylkin, "Fast and accurate con-eigenvalue algorithm
//!    for optimal rational approximations", SIAM J. Matrix Anal. Appl. **33**
//!    (2012) 1101-1125.

// BalancedTruncation, which hands the factors to the con-eigensolver, is not
// ported yet.
#![allow(dead_code)]

use faer::Mat;
use num_traits::{Float, One, Zero};

use crate::scalar::{Field, Real, Scalar};

/// The factors of the rank-revealing decomposition
/// $C \approx X D^2 X^{\ast}$ of a self-adjoint quasi-Cauchy matrix.
#[derive(Debug)]
pub(crate) struct QuasiCauchyRrd<T: Scalar> {
    /// The factor $X = PL$, with $n$ rows and as many columns as the rank
    /// revealed.
    pub(crate) x: Mat<T>,
    /// The diagonal of $D$, positive and non-increasing; its length is the
    /// rank revealed.
    pub(crate) d: Vec<Real<T>>,
}

impl<T: Scalar> QuasiCauchyRrd<T> {
    /// The rank revealed: the number of pivots not below the threshold.
    pub(crate) fn rank(&self) -> usize {
        self.d.len()
    }
}

/// Computes the rank-revealing decomposition of the self-adjoint
/// quasi-Cauchy matrix $C_{ij} = a_i \overline{a_j} / (x_i + \overline{x_j})$.
///
/// The elimination stops as soon as the largest diagonal element of the
/// Schur complement, which is an element of $D^2$, is below `threshold`.
///
/// # Panics
///
/// Panics when `a` and `x` differ in length.
pub(crate) fn self_adjoint_quasi_cauchy_rrd<T: Scalar>(
    a: &[T],
    x: &[T],
    threshold: Real<T>,
) -> QuasiCauchyRrd<T> {
    assert_eq!(a.len(), x.len(), "a and x differ in length");
    let n = a.len();

    let mut a = a.to_vec();
    let mut x = x.to_vec();
    let mut work = vec![T::from_real(Zero::zero()); n];
    let mut ipiv: Vec<usize> = (0..n).collect();

    let rank = pivot_order(&mut a, &mut x, &mut work, &mut ipiv, threshold);

    let mut mat_pl = Mat::<T>::zeros(n, rank);
    let mut vec_d = vec![Zero::zero(); rank];
    factorize(&mut a, &x, &mut mat_pl, &mut vec_d);

    // Apply the row permutation: row `i` of `L` is row `ipiv[i]` of `P L`.
    for j in 0..rank {
        for i in 0..n {
            work[ipiv[i]] = mat_pl[(i, j)];
        }
        for i in 0..n {
            mat_pl[(i, j)] = work[i];
        }
    }

    QuasiCauchyRrd {
        x: mat_pl,
        d: vec_d,
    }
}

/// Finds the order of the pivots by Gaussian elimination with complete
/// pivoting on the diagonal `g` of the Schur complement.
///
/// On return `a`, `x` are in pivot order, `ipiv[i]` is the original index of
/// the element at position `i`, and the value is the rank revealed.
fn pivot_order<T: Scalar>(
    a: &mut [T],
    x: &mut [T],
    g: &mut [T],
    ipiv: &mut [usize],
    threshold: Real<T>,
) -> usize {
    let n = a.len();

    // g(i) = a(i) conj(a(i)) / (x(i) + conj(x(i))), the diagonal of C.
    for i in 0..n {
        g[i] = Field::div(a[i] * a[i].conj(), x[i] + x[i].conj());
    }

    let mut m = 0;
    while m < n {
        // Find m <= l < n such that |g(l)| = max_{m <= k < n} |g(k)|.
        let mut l = m;
        let mut max_diag: Real<T> = Zero::zero();
        for (k, gk) in g.iter().enumerate().skip(m) {
            let abs_gk = gk.abs();
            if abs_gk > max_diag {
                max_diag = abs_gk;
                l = k;
            }
        }

        if max_diag < threshold {
            break;
        }

        if l != m {
            ipiv.swap(l, m);
            g.swap(l, m);
            a.swap(l, m);
            x.swap(l, m);
        }

        // Update the diagonal of the Schur complement.
        let xm = x[m];
        let ym = x[m].conj();
        for k in (m + 1)..n {
            let s1 = Field::div(x[k] - xm, x[k] + ym);
            g[k] *= s1 * s1.conj();
        }
        m += 1;
    }
    m
}

/// Computes the columns of `L` and the diagonal of `D` from the parameters
/// in pivot order; the number of columns of `mat_pl` is the rank. The
/// generators `a` are overwritten.
fn factorize<T: Scalar>(a: &mut [T], x: &[T], mat_pl: &mut Mat<T>, vec_d: &mut [Real<T>]) {
    let n = mat_pl.nrows();
    let m = mat_pl.ncols();
    if m == 0 {
        return;
    }

    let b0 = a[0].conj();
    let y0 = x[0].conj();
    for l in 0..n {
        mat_pl[(l, 0)] = Field::div(a[l] * b0, x[l] + y0);
    }

    for k in 1..m {
        // Update the generators.
        let xkm1 = x[k - 1];
        let ykm1 = xkm1.conj();
        for l in k..n {
            a[l] *= Field::div(x[l] - xkm1, x[l] + ykm1);
        }
        // Extract the k-th column of the Cholesky factor.
        let bk = a[k].conj();
        let yk = x[k].conj();
        for l in k..n {
            mat_pl[(l, k)] = Field::div(a[l] * bk, x[l] + yk);
        }
    }

    // Scale the strictly lower triangular part: the diagonal holds D^2 and
    // L = tril(G) D^{-2} + I.
    for j in 0..m {
        let djj = mat_pl[(j, j)].real();
        let scale = <Real<T> as One>::one() / djj;

        mat_pl[(j, j)] = T::from_real(One::one());
        vec_d[j] = Float::sqrt(djj);
        for i in (j + 1)..n {
            mat_pl[(i, j)] = mat_pl[(i, j)].mul_real(scale);
        }
    }
}

#[cfg(test)]
mod tests {
    use num_complex::Complex;
    use serde_json::Value;

    use super::*;
    use crate::fixtures;

    /// Reading of a scalar of a fixture, and what the comparisons need of it.
    trait TestScalar: Scalar {
        /// Scalar tag of the fixture files.
        const TAG: &'static str;
        fn from_value(value: &Value) -> Self;
        fn real_from_f64(value: f64) -> Real<Self>;
        fn epsilon() -> f64;
        fn to_c64(self) -> Complex<f64>;
        /// The scalar `re + i im`; the imaginary part is dropped for a real
        /// scalar.
        fn from_parts(re: f64, im: f64) -> Self;
    }

    macro_rules! impl_test_scalar {
        ($real:ty, $real_tag:literal, $complex_tag:literal) => {
            impl TestScalar for $real {
                const TAG: &'static str = $real_tag;
                fn from_value(value: &Value) -> Self {
                    fixtures::real(value).unwrap() as $real
                }
                fn real_from_f64(value: f64) -> $real {
                    value as $real
                }
                fn epsilon() -> f64 {
                    <$real>::EPSILON as f64
                }
                fn to_c64(self) -> Complex<f64> {
                    Complex::new(self as f64, 0.0)
                }
                fn from_parts(re: f64, _im: f64) -> Self {
                    re as $real
                }
            }

            impl TestScalar for Complex<$real> {
                const TAG: &'static str = $complex_tag;
                fn from_value(value: &Value) -> Self {
                    let z = fixtures::complex(value).unwrap();
                    Complex::new(z.re as $real, z.im as $real)
                }
                fn real_from_f64(value: f64) -> $real {
                    value as $real
                }
                fn epsilon() -> f64 {
                    <$real>::EPSILON as f64
                }
                fn to_c64(self) -> Complex<f64> {
                    Complex::new(self.re as f64, self.im as f64)
                }
                fn from_parts(re: f64, im: f64) -> Self {
                    Complex::new(re as $real, im as $real)
                }
            }
        };
    }

    impl_test_scalar!(f32, "f32", "c32");
    impl_test_scalar!(f64, "f64", "c64");

    fn vector<T: TestScalar>(value: &Value) -> Vec<T> {
        value
            .as_array()
            .unwrap()
            .iter()
            .map(T::from_value)
            .collect()
    }

    /// Euclidean norm of the entries, taken in double precision.
    fn norm(entries: impl Iterator<Item = Complex<f64>>) -> f64 {
        entries.map(|z| z.norm_sqr()).sum::<f64>().sqrt()
    }

    /// Compares the decomposition of the inputs of the fixture
    /// `quasi_cauchy_rrd_<variant>` with the factors of the oracle, in the
    /// sense of ADR 0001: the rank is the same, the elements of `D` agree to
    /// `100 eps` relative to themselves and the columns of `X` to `100 eps`
    /// relative to their norms. No phase is aligned: the diagonal of `L` is
    /// one, which fixes the phase of each column.
    ///
    /// On the platform of the oracle (arm64 macOS) the factors are equal to
    /// those of the oracle to the last bit in the four scalars; the tolerance
    /// leaves room for the `hypot` of another platform, which enters through
    /// the choice of the pivots only.
    fn agrees_with_the_oracle<T: TestScalar>(variant: &str) {
        let name = format!("kernel/quasi_cauchy_rrd_{variant}_{}.json", T::TAG);
        let Some(fixture) = fixtures::load(&name) else {
            return;
        };
        let a: Vec<T> = vector(&fixture.input["a"]);
        let x: Vec<T> = vector(&fixture.input["x"]);
        let threshold = T::real_from_f64(fixtures::real(&fixture.input["threshold"]).unwrap());

        let rrd = self_adjoint_quasi_cauchy_rrd(&a, &x, threshold);

        let tolerance = 100.0 * T::epsilon();
        let n = a.len();
        let rank = fixture.output["rank"].as_u64().unwrap() as usize;
        assert_eq!(rrd.rank(), rank, "{name}: rank");

        let expected_d = fixture.output["D"].as_array().unwrap();
        assert_eq!(expected_d.len(), rank);
        for (j, (&got, expected)) in rrd.d.iter().zip(expected_d).enumerate() {
            let got = num_traits::ToPrimitive::to_f64(&got).unwrap();
            // Rounded to the scalar type first: the fixture holds a decimal.
            let expected = T::real_from_f64(fixtures::real(expected).unwrap());
            let expected = num_traits::ToPrimitive::to_f64(&expected).unwrap();
            assert!(
                (got - expected).abs() <= tolerance * expected.abs(),
                "{name}: D[{j}] = {got:e}, the oracle gives {expected:e}"
            );
        }

        let expected_x = &fixture.output["X"];
        assert_eq!(expected_x["rows"], n);
        assert_eq!(expected_x["cols"], rank);
        let expected_x: Vec<T> = vector(&expected_x["data"]);
        assert_eq!((rrd.x.nrows(), rrd.x.ncols()), (n, rank));
        for j in 0..rank {
            let expected = &expected_x[j * n..(j + 1) * n];
            let error = norm((0..n).map(|i| rrd.x[(i, j)].to_c64() - expected[i].to_c64()));
            let scale = norm(expected.iter().map(|z| z.to_c64()));
            assert!(
                error <= tolerance * scale,
                "{name}: column {j} of X deviates by {:e} of its norm",
                error / scale
            );
        }
    }

    macro_rules! oracle_tests {
        ($($name:ident: $scalar:ty, $variant:literal;)*) => {
            $(
                #[test]
                fn $name() {
                    agrees_with_the_oracle::<$scalar>($variant);
                }
            )*
        };
    }

    oracle_tests! {
        agrees_with_the_oracle_on_random_parameters_f32: f32, "random";
        agrees_with_the_oracle_on_random_parameters_c32: Complex<f32>, "random";
        agrees_with_the_oracle_on_random_parameters_f64: f64, "random";
        agrees_with_the_oracle_on_random_parameters_c64: Complex<f64>, "random";
        agrees_with_the_oracle_on_the_parameters_of_example_3_f32: f32, "example3";
        agrees_with_the_oracle_on_the_parameters_of_example_3_c32: Complex<f32>, "example3";
        agrees_with_the_oracle_on_the_parameters_of_example_3_f64: f64, "example3";
        agrees_with_the_oracle_on_the_parameters_of_example_3_c64: Complex<f64>, "example3";
    }

    /// The factors reproduce every entry of a graded quasi-Cauchy matrix.
    ///
    /// The moduli of `a` span 21 orders of magnitude and those of `x` nearly
    /// three, so the entries of `C` span more than 40 orders of magnitude.
    /// A decomposition that is accurate only relative to the norm of `C`
    /// loses the small entries altogether; here every entry of `X D^2 X^*`,
    /// formed in double precision, is within a small multiple of `eps` of
    /// the entry of `C`, relative to that entry. This is stronger than the
    /// agreement of the columns relative to their norms, which the largest
    /// entry of each column dominates: that entry involves the first column
    /// of the factors only, whatever the accuracy of the others.
    fn reproduces_every_entry_of_a_graded_matrix<T: TestScalar>() {
        let n = 8;
        // Not monotone, so that the pivoting permutes the rows.
        let exponents = [3, -9, 12, 0, -6, 9, -3, 6];
        let a: Vec<T> = (0..n)
            .map(|k| {
                let modulus = 10f64.powi(exponents[k]);
                let phase = 0.7 * k as f64;
                // For a real scalar the phase is a sign.
                let sign = if k % 3 == 1 { -1.0 } else { 1.0 };
                T::from_parts(
                    sign * modulus * phase.cos().abs().max(0.5),
                    modulus * phase.sin(),
                )
            })
            .collect();
        let x: Vec<T> = (0..n)
            .map(|k| {
                let re = 1.5 * 2.5f64.powi(k as i32);
                T::from_parts(re, re * (0.3 * k as f64 - 1.0))
            })
            .collect();

        let rrd = self_adjoint_quasi_cauchy_rrd(&a, &x, Zero::zero());

        assert_eq!(rrd.rank(), n);
        let (a, x): (Vec<_>, Vec<_>) = (
            a.iter().map(|z| z.to_c64()).collect(),
            x.iter().map(|z| z.to_c64()).collect(),
        );
        let d2: Vec<f64> = rrd
            .d
            .iter()
            .map(|d| num_traits::ToPrimitive::to_f64(d).unwrap().powi(2))
            .collect();
        for j in 0..n {
            let column = |i: usize| a[i] * a[j].conj() / (x[i] + x[j].conj());
            let reproduced = |i: usize| {
                (0..n)
                    .map(|k| rrd.x[(i, k)].to_c64() * d2[k] * rrd.x[(j, k)].to_c64().conj())
                    .sum::<Complex<f64>>()
            };
            for i in 0..n {
                let error = (reproduced(i) - column(i)).norm() / column(i).norm();
                assert!(
                    error <= 16.0 * T::epsilon(),
                    "the entry ({i}, {j}) is reproduced to {error:e} of its modulus, that is {:.1} eps",
                    error / T::epsilon()
                );
            }
        }
    }

    macro_rules! graded_tests {
        ($($name:ident: $scalar:ty;)*) => {
            $(
                #[test]
                fn $name() {
                    reproduces_every_entry_of_a_graded_matrix::<$scalar>();
                }
            )*
        };
    }

    graded_tests! {
        reproduces_every_entry_of_a_graded_matrix_f32: f32;
        reproduces_every_entry_of_a_graded_matrix_c32: Complex<f32>;
        reproduces_every_entry_of_a_graded_matrix_f64: f64;
        reproduces_every_entry_of_a_graded_matrix_c64: Complex<f64>;
    }
}
