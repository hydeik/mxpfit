//! Con-eigenvalue decomposition of a self-adjoint matrix given by a
//! rank-revealing decomposition.
//!
//! Let $A = X D^2 X^{\ast}$ be an $m \times m$ self-adjoint matrix, with $X$
//! an $m \times n$ matrix ($m \ge n$) and $D$ an $n \times n$ positive
//! diagonal matrix, as the quasi-Cauchy RRD gives them.
//! [`self_adjoint_coneigensolver`] computes the con-eigenvalues
//! $\sigma_1 \ge \dots \ge \sigma_n > 0$ of $A$ and the con-eigenvectors
//! $u_1, \dots, u_n$, the columns of an $m \times n$ matrix $U$:
//!
//! $$ A u_k = \sigma_k \overline{u_k}, \qquad U^{T} U = I. $$
//!
//! Equivalently $A = \overline{U} \\, \Sigma \\, U^{T}$. (The C++ source documents
//! the decomposition as $\overline{U} \\, \Sigma \\, U^{\ast}$, which is the same
//! for a real scalar only; what it computes is the above.) The
//! con-eigenvalues are the singular values of the complex symmetric matrix
//! $G = D (X^{T} X) D$.
//! Each con-eigenvalue is computed to high relative accuracy, however small
//! it is against the largest one, as long as $X$ is well conditioned; $D$ may
//! be graded arbitrarily.
//!
//! The algorithm is that of Haut and Beylkin, a modification of Demmel's
//! algorithm for the accurate SVD of a matrix with a rank-revealing
//! decomposition:
//!
//! 1. form $G = D (X^{T} X) D$ and factor $G = Q R$ by Householder
//!    reflections, without pivoting;
//! 2. compute the singular values $\Sigma$ and the left singular vectors $V$
//!    of $R$ by the one-sided Jacobi SVD, applied to $R^{\ast}$; the singular
//!    values are the con-eigenvalues;
//! 3. with $R_1 = D^{-1} R D^{-1}$, solve
//!    $R_1 Y = D^{-1} V \Sigma^{1/2}$ and set
//!    $U = \overline{X} \\, \overline{Y}$, which avoids the ill-conditioned
//!    $D$ of the formula $\overline{U} = X D R^{-1} V \Sigma^{1/2}$;
//! 4. for a complex scalar, rotate the phase of each column so that
//!    $u_k^{T} u_k$ is real and positive.
//!
//! This is a port of `cpp/include/mxpfit/self_adjoint_coneigensolver.hpp`
//! (of the C++ library, at the tag `cpp-final` of the repository) that keeps
//! its order of operations. The QR factorization is written out
//! here in the unblocked form of `Eigen::HouseholderQR`: the unpivoted QR of
//! faer skips the small columns of a graded matrix and would return zeros
//! for the small con-eigenvalues. The oracle runs the blocked form, and its
//! matrix products add their terms in another order; the intermediate
//! $R^{\ast}$ is therefore not compared with the oracle, and the results are
//! held to the bound stated in ADR 0001.
//!
//! 1. T. S. Haut and G. Beylkin, "Fast and accurate con-eigenvalue algorithm
//!    for optimal rational approximations", SIAM J. Matrix Anal. Appl. **33**
//!    (2012) 1101-1125.
//! 2. J. Demmel, "Accurate singular value decompositions of structured
//!    matrices", SIAM J. Matrix Anal. Appl. **21** (1999) 562-580.

use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, MatMut, MatRef, Par};
use num_traits::{Float, NumCast, One, Zero};

use crate::jacobi_svd::{JacobiSweeps, one_sided_jacobi_svd};
use crate::scalar::{Field, Real, Scalar};

/// The con-eigenvalue decomposition of $A = X D^2 X^{\ast}$.
#[derive(Debug)]
pub(crate) struct ConEigenDecomposition<T: Scalar> {
    /// The con-eigenvalues, in descending order; as many as $X$ has columns.
    ///
    /// In single precision a con-eigenvalue below about `1e-19` is returned
    /// as zero: the one-sided Jacobi SVD squares it, and the square
    /// underflows. The con-eigenvector of a con-eigenvalue equal to zero is
    /// not finite. This is a documented limit and not an error; such
    /// con-eigenvalues belong to the tail that a truncation discards, see
    /// [`ConEigenDecomposition::retained`].
    pub(crate) values: Vec<Real<T>>,
    /// The con-eigenvectors, one column for each con-eigenvalue, normalized
    /// so that $U^{T} U = I$.
    pub(crate) vectors: Mat<T>,
    /// How the sweeps of the one-sided Jacobi SVD ended.
    pub(crate) sweeps: JacobiSweeps,
}

impl<T: Scalar> ConEigenDecomposition<T> {
    /// The `count` largest con-eigenvalues and their con-eigenvectors: the
    /// part of the decomposition that a truncation retains.
    ///
    /// Every retained con-eigenvalue is strictly positive, which is checked
    /// in a build with debug assertions.
    ///
    /// # Panics
    ///
    /// Panics if `count` exceeds the number of con-eigenvalues.
    pub(crate) fn retained(&self, count: usize) -> (&[Real<T>], MatRef<'_, T>) {
        let values = &self.values[..count];
        debug_assert!(
            values.iter().all(|&value| value > Zero::zero()),
            "a retained con-eigenvalue is not strictly positive"
        );
        (
            values,
            self.vectors
                .as_ref()
                .submatrix(0, 0, self.vectors.nrows(), count),
        )
    }
}

/// Computes the con-eigenvalue decomposition of the self-adjoint matrix
/// $A = X D^2 X^{\ast}$ from the factors `x` and `d`, the diagonal of $D$.
///
/// # Panics
///
/// Panics if `x` has fewer rows than columns or if the length of `d` is not
/// the number of columns of `x`.
pub(crate) fn self_adjoint_coneigensolver<T: Scalar>(
    x: MatRef<'_, T>,
    d: &[Real<T>],
) -> ConEigenDecomposition<T> {
    let (m, n) = (x.nrows(), x.ncols());
    assert!(m >= n, "X has fewer rows than columns");
    assert_eq!(d.len(), n, "D and X differ in size");
    let zero = T::from_real(Zero::zero());
    let one = T::from_real(One::one());

    // Form G = D (X^T X) D.
    let mut g = Mat::<T>::zeros(n, n);
    crate::diag::vz!(matmul(
        g.as_mut(),
        Accum::Replace,
        x.transpose(),
        x,
        one,
        Par::Seq
    ));
    for j in 0..n {
        for i in 0..n {
            g[(i, j)] = g[(i, j)].mul_real(d[i] * d[j]);
        }
    }

    // G = Q R; R overwrites the upper triangle of G.
    householder_qr_in_place(g.as_mut());

    // The singular values of R are the con-eigenvalues. The one-sided Jacobi
    // SVD is applied to R^H, because R R^H is closer to a diagonal matrix
    // than R^H R; the left singular vectors of R are then the right singular
    // vectors of R^H.
    let mut r_adjoint = Mat::from_fn(n, n, |i, j| if i >= j { g[(j, i)].conj() } else { zero });
    let mut values = vec![<Real<T> as Zero>::zero(); n];
    let mut y = Mat::<T>::zeros(n, n);
    let n_real: Real<T> = NumCast::from(n).expect("a matrix order is representable");
    let tolerance = <Real<T> as Float>::epsilon() * Float::sqrt(n_real);
    let sweeps = one_sided_jacobi_svd(r_adjoint.as_mut(), &mut values, Some(y.as_mut()), tolerance);

    // The con-eigenvectors are conj(U) = X D R^{-1} V S^{1/2}, V being the
    // left singular vectors of R. D is ill conditioned, so the product is
    // evaluated as
    //
    //   conj(U) = X (D^{-1} R D^{-1})^{-1} (D^{-1} V S^{1/2}) = X R1^{-1} X1.
    //
    // R1 = D^{-1} R D^{-1} overwrites the upper triangle of G.
    for j in 0..n {
        let dj = d[j];
        for i in 0..=j {
            g[(i, j)] = g[(i, j)].div_real(d[i] * dj);
        }
    }
    // X1 = D^{-1} V S^{1/2} overwrites V, and Y = R1^{-1} X1 overwrites X1.
    for j in 0..n {
        let sj = Float::sqrt(values[j]);
        for i in 0..n {
            y[(i, j)] = y[(i, j)].mul_real(sj / d[i]);
        }
    }
    solve_upper_triangular_in_place(g.as_ref(), y.as_mut());

    // U = conj(X) conj(Y).
    let mut vectors = Mat::<T>::zeros(m, n);
    crate::diag::vz!(matmul(
        vectors.as_mut(),
        Accum::Replace,
        x.conjugate(),
        y.as_ref().conjugate(),
        one,
        Par::Seq,
    ));

    if !T::IS_REAL {
        // Rotate the phase of each con-eigenvector so that U^T U = I.
        let real_one = <Real<T> as One>::one();
        let two = real_one + real_one;
        for j in 0..n {
            let mut t = zero;
            for i in 0..m {
                t += vectors[(i, j)] * vectors[(i, j)];
            }
            let phase = t.div_real(t.abs());
            // sqrt(conj(phase)), as `std::sqrt` of the oracle forms it: from
            // the modulus and the argument.
            let modulus = Float::sqrt(phase.abs());
            let angle = phase.conj().arg() / two;
            let scale = T::from_re_im(modulus * Float::cos(angle), modulus * Float::sin(angle));
            for i in 0..m {
                vectors[(i, j)] *= scale;
            }
        }
    }

    ConEigenDecomposition {
        values,
        vectors,
        sweeps,
    }
}

/// Householder QR factorization without pivoting, in place: on exit the
/// upper triangle of `a` holds `R` and the part below the diagonal the
/// essential parts of the reflectors, which the con-eigensolver does not
/// use.
///
/// The unblocked algorithm of `Eigen::HouseholderQR`, with its convention
/// for the reflectors. Every reflector is applied, whatever the size of the
/// column: the columns of the matrix are graded, and the small ones carry
/// the small con-eigenvalues.
fn householder_qr_in_place<T: Scalar>(a: MatMut<'_, T>) {
    #[cfg(all(target_arch = "x86_64", feature = "diag-kernel"))]
    if std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: the processor has the `fma` feature.
        return unsafe { householder_qr_in_place_fma(a) };
    }
    householder_qr_in_place_body(a)
}

#[cfg(all(target_arch = "x86_64", feature = "diag-kernel"))]
#[target_feature(enable = "fma")]
fn householder_qr_in_place_fma<T: Scalar>(a: MatMut<'_, T>) {
    householder_qr_in_place_body(a)
}

#[inline(always)]
fn householder_qr_in_place_body<T: Scalar>(mut a: MatMut<'_, T>) {
    let (m, n) = (a.nrows(), a.ncols());
    let zero = T::from_real(Zero::zero());
    let tiny = <Real<T> as Float>::min_positive_value();

    for k in 0..m.min(n) {
        // The reflector H = I - tau v v^H with H a(k.., k) = beta e_1 and
        // v(0) = 1; the rest of v overwrites a(k+1.., k).
        let c0 = a[(k, k)];
        let mut tail_squared_norm = <Real<T> as Zero>::zero();
        for i in k + 1..m {
            tail_squared_norm += a[(i, k)].abs2();
        }
        let (tau, beta) = if tail_squared_norm <= tiny && c0.imag() * c0.imag() <= tiny {
            for i in k + 1..m {
                a[(i, k)] = zero;
            }
            (zero, c0.real())
        } else {
            let mut beta = Float::sqrt(c0.abs2() + tail_squared_norm);
            if c0.real() >= Zero::zero() {
                beta = -beta;
            }
            let denominator = c0 - T::from_real(beta);
            for i in k + 1..m {
                a[(i, k)] = Field::div(a[(i, k)], denominator);
            }
            let tau = (T::from_real(beta) - c0).div_real(beta).conj();
            (tau, beta)
        };
        a[(k, k)] = T::from_real(beta);

        // Apply H on the left of the remaining columns.
        for j in k + 1..n {
            let mut tmp = zero;
            for i in k + 1..m {
                tmp += a[(i, k)].conj() * a[(i, j)];
            }
            tmp += a[(k, j)];
            let scaled = tau * tmp;
            a[(k, j)] -= scaled;
            for i in k + 1..m {
                let essential = a[(i, k)];
                a[(i, j)] -= scaled * essential;
            }
        }
    }
}

/// Solves `R Y = B` for the upper triangle `R` of `r`, column by column of
/// `b`, which `Y` overwrites. The part of `r` below the diagonal is not
/// read.
pub(crate) fn solve_upper_triangular_in_place<T: Scalar>(r: MatRef<'_, T>, b: MatMut<'_, T>) {
    #[cfg(all(target_arch = "x86_64", feature = "diag-kernel"))]
    if std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: the processor has the `fma` feature.
        return unsafe { solve_upper_triangular_in_place_fma(r, b) };
    }
    solve_upper_triangular_in_place_body(r, b)
}

#[cfg(all(target_arch = "x86_64", feature = "diag-kernel"))]
#[target_feature(enable = "fma")]
fn solve_upper_triangular_in_place_fma<T: Scalar>(r: MatRef<'_, T>, b: MatMut<'_, T>) {
    solve_upper_triangular_in_place_body(r, b)
}

#[inline(always)]
fn solve_upper_triangular_in_place_body<T: Scalar>(r: MatRef<'_, T>, mut b: MatMut<'_, T>) {
    let n = r.ncols();
    for j in 0..b.ncols() {
        for k in (0..n).rev() {
            let yk = Field::div(b[(k, j)], r[(k, k)]);
            b[(k, j)] = yk;
            for i in 0..k {
                b[(i, j)] -= yk * r[(i, k)];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use num_complex::Complex;
    use num_traits::ToPrimitive;
    use serde_json::Value;

    use super::*;
    use crate::fixtures;
    use crate::test_support::TestScalar;

    /// Machine epsilon of the real type of `T`.
    fn epsilon<T: Scalar>() -> f64 {
        <Real<T> as Float>::epsilon().to_f64().unwrap()
    }

    fn to_f64<R: ToPrimitive>(x: R) -> f64 {
        x.to_f64().unwrap()
    }

    fn to_c64<T: Scalar>(z: T) -> Complex<f64> {
        Complex::new(to_f64(z.real()), to_f64(z.imag()))
    }

    /// A matrix of a fixture.
    fn parse_matrix<T: TestScalar>(value: &Value) -> Mat<T> {
        let rows = value["rows"].as_u64().unwrap() as usize;
        let cols = value["cols"].as_u64().unwrap() as usize;
        let data = value["data"].as_array().unwrap();
        assert_eq!(data.len(), rows * cols);
        Mat::from_fn(rows, cols, |i, j| T::from_fixture(&data[i + j * rows]))
    }

    /// A vector of real numbers of a fixture, rounded to the real type of
    /// `T`.
    fn parse_reals<T: Scalar>(value: &Value) -> Vec<Real<T>> {
        value
            .as_array()
            .unwrap()
            .iter()
            .map(|entry| NumCast::from(fixtures::real(entry).unwrap()).unwrap())
            .collect()
    }

    /// The deviation of a decomposition from that of the oracle, in units of
    /// the machine epsilon.
    struct Deviation {
        /// Largest relative deviation of a con-eigenvalue.
        values: f64,
        /// Largest deviation of a con-eigenvector relative to its norm,
        /// after the sign of the vector is aligned.
        vectors: f64,
    }

    /// Measures the deviation from the fixture `coneigensolver_<variant>` in
    /// the sense of ADR 0001: every con-eigenvalue relative to itself, every
    /// con-eigenvector relative to its norm. The normalization `u^T u = 1`
    /// leaves the sign of a con-eigenvector open and nothing else, so the
    /// sign is aligned, not the phase.
    fn deviation_from_the_oracle<T: TestScalar>(variant: &str) -> Option<Deviation> {
        let name = format!("kernel/coneigensolver_{variant}_{}.json", T::TAG);
        let fixture = fixtures::load(&name)?;
        let x: Mat<T> = parse_matrix(&fixture.input["X"]);
        let d = parse_reals::<T>(&fixture.input["D"]);
        let expected_values = parse_reals::<T>(&fixture.output["coneigenvalues"]);
        let expected_vectors: Mat<T> = parse_matrix(&fixture.output["coneigenvectors"]);

        let got = self_adjoint_coneigensolver(x.as_ref(), &d);

        let (m, n) = (x.nrows(), x.ncols());
        assert_eq!(got.values.len(), n, "{name}: number of con-eigenvalues");
        assert_eq!(expected_values.len(), n);
        assert_eq!((got.vectors.nrows(), got.vectors.ncols()), (m, n));
        assert_eq!((expected_vectors.nrows(), expected_vectors.ncols()), (m, n));

        let mut deviation = Deviation {
            values: 0.0,
            vectors: 0.0,
        };
        for j in 0..n {
            let (value, expected) = (to_f64(got.values[j]), to_f64(expected_values[j]));
            assert!(expected > 0.0, "{name}: the oracle has a zero");
            deviation.values = deviation
                .values
                .max((value - expected).abs() / expected / epsilon::<T>());

            let column: Vec<_> = (0..m).map(|i| to_c64(got.vectors[(i, j)])).collect();
            let expected: Vec<_> = (0..m).map(|i| to_c64(expected_vectors[(i, j)])).collect();
            let overlap: Complex<f64> = expected
                .iter()
                .zip(&column)
                .map(|(e, g)| e.conj() * g)
                .sum();
            let sign = if overlap.re < 0.0 { -1.0 } else { 1.0 };
            let error = expected
                .iter()
                .zip(&column)
                .map(|(e, g)| (g * sign - e).norm_sqr())
                .sum::<f64>()
                .sqrt();
            let norm = expected.iter().map(|e| e.norm_sqr()).sum::<f64>().sqrt();
            deviation.vectors = deviation.vectors.max(error / norm / epsilon::<T>());
        }
        println!(
            "{name}: con-eigenvalues {:.3} eps, con-eigenvectors {:.3} eps",
            deviation.values, deviation.vectors
        );
        Some(deviation)
    }

    /// Bound on the deviation from the oracle, in units of the machine
    /// epsilon (ADR 0001, "Con-eigensolver").
    const VALUES_BOUND: f64 = 1.0e3;
    const VECTORS_BOUND: f64 = 7.0e3;

    fn agrees_with_the_oracle<T: TestScalar>(variant: &str) {
        let Some(deviation) = deviation_from_the_oracle::<T>(variant) else {
            return;
        };
        assert!(
            deviation.values <= VALUES_BOUND,
            "the con-eigenvalues deviate by {:.3} eps",
            deviation.values
        );
        assert!(
            deviation.vectors <= VECTORS_BOUND,
            "the con-eigenvectors deviate by {:.3} eps",
            deviation.vectors
        );
    }

    /// The error-free transformation of a sum: `a + b = s + e` exactly.
    fn two_sum(a: f64, b: f64) -> (f64, f64) {
        let s = a + b;
        let bb = s - a;
        (s, (a - (s - bb)) + (b - bb))
    }

    /// The sum of the products `a b` of `terms`, evaluated as if in twice
    /// the working precision and then rounded (the compensated dot product
    /// of Ogita, Rump and Oishi).
    fn accurate_dot(terms: impl Iterator<Item = (f64, f64)>) -> f64 {
        let (mut sum, mut correction) = (0.0, 0.0);
        for (a, b) in terms {
            let product = a * b;
            let product_error = a.mul_add(b, -product);
            let (s, sum_error) = two_sum(sum, product);
            sum = s;
            correction += sum_error + product_error;
        }
        sum + correction
    }

    /// The sum of the products `a b` of complex numbers, each component
    /// through [`accurate_dot`].
    fn accurate_complex_dot(terms: &[(Complex<f64>, Complex<f64>)]) -> Complex<f64> {
        let re = accurate_dot(
            terms
                .iter()
                .flat_map(|(a, b)| [(a.re, b.re), (-a.im, b.im)]),
        );
        let im = accurate_dot(terms.iter().flat_map(|(a, b)| [(a.re, b.im), (a.im, b.re)]));
        Complex::new(re, im)
    }

    /// The con-eigen relation `A u_j = sigma_j conj(u_j)` holds to a few
    /// `eps` relative to `sigma_j`, down to con-eigenvalues of the order of
    /// `eps` times the largest one.
    ///
    /// `D` is graded from 1 down to `sqrt(eps)`, so the con-eigenvalues,
    /// which scale like `D^2`, span the whole working precision. A
    /// decomposition that is accurate relative to the norm of `A` only gets
    /// no digit of the smallest con-eigenvalues right.
    ///
    /// The relation is checked in its projection on the con-eigenvectors.
    /// With `U^T U = I` it reads `U^H A U = Sigma`, that is
    ///
    /// ```text
    /// (D X^H u_i)^H (D X^H u_j) = sigma_j  if i = j,  0  otherwise.
    /// ```
    ///
    /// On the diagonal the two sides are compared relative to `sigma_j`.
    /// The residual `A u_j - sigma_j conj(u_j)` itself cannot be that small:
    /// rounding the entries of `u_j` to the working precision already
    /// changes `A u_j` by `eps` times the largest con-eigenvalue. The
    /// projection does not have this defect, a change of `u_j` by `eps`
    /// moving `|D X^H u_j|^2` by `eps sigma_j`. Off the diagonal the same
    /// rounding moves the left-hand side by `eps` times the larger of the
    /// two con-eigenvalues, and that is the scale it is compared on.
    ///
    /// Nothing comes from the oracle, and `A` is never formed: its small
    /// con-eigenvalues are lost in its entries. The inner products `X^H u`
    /// are summed in twice the precision of `f64`.
    fn the_coneigen_relation_holds_to_high_relative_accuracy<T: Scalar>() {
        let (m, n) = (9, 6);
        // Unit lower trapezoidal and well conditioned, like the factor of an
        // RRD.
        let x = Mat::<T>::from_fn(m, n, |i, j| {
            let (i_real, j_real) = (i as f64, j as f64);
            let (re, im) = match i.cmp(&j) {
                std::cmp::Ordering::Less => (0.0, 0.0),
                std::cmp::Ordering::Equal => (1.0, 0.0),
                std::cmp::Ordering::Greater => (
                    0.5 * (1.3 * i_real + 2.1 * j_real).cos(),
                    0.5 * (0.7 * i_real - 1.9 * j_real).sin(),
                ),
            };
            T::from_re_im(NumCast::from(re).unwrap(), NumCast::from(im).unwrap())
        });
        let d: Vec<Real<T>> = (0..n)
            .map(|k| {
                let exponent = k as f64 / (2 * (n - 1)) as f64;
                Float::powf(
                    <Real<T> as Float>::epsilon(),
                    NumCast::from(exponent).unwrap(),
                )
            })
            .collect();

        let got = self_adjoint_coneigensolver(x.as_ref(), &d);

        // The sweeps of the Jacobi SVD are reported; six columns allow 15.
        assert!((1..=15).contains(&got.sweeps.count));
        let eps = epsilon::<T>();
        let (values, vectors) = got.retained(n);
        let sigma: Vec<f64> = values.iter().map(|&value| to_f64(value)).collect();
        assert!(
            sigma[n - 1] < 100.0 * eps * sigma[0],
            "the con-eigenvalues {sigma:?} are not graded"
        );
        // Column j holds D X^H u_j.
        let projected: Vec<Vec<Complex<f64>>> = (0..n)
            .map(|j| {
                (0..n)
                    .map(|k| {
                        let terms: Vec<_> = (0..m)
                            .map(|i| (to_c64(x[(i, k)]).conj(), to_c64(vectors[(i, j)])))
                            .collect();
                        accurate_complex_dot(&terms) * to_f64(d[k])
                    })
                    .collect()
            })
            .collect();
        for j in 0..n {
            // u_j^T u_j = 1
            let terms: Vec<_> = (0..m)
                .map(|i| (to_c64(vectors[(i, j)]), to_c64(vectors[(i, j)])))
                .collect();
            let defect = (accurate_complex_dot(&terms) - 1.0).norm() / eps;
            assert!(
                defect <= 32.0,
                "u^T u deviates from one by {defect:.3} eps for the con-eigenvalue {:e}",
                sigma[j]
            );
            for i in 0..n {
                let form: Complex<f64> = (0..n)
                    .map(|k| projected[i][k].conj() * projected[j][k])
                    .sum();
                let (expected, scale) = if i == j {
                    (sigma[j], sigma[j])
                } else {
                    (0.0, sigma[i].max(sigma[j]))
                };
                let residual = (form - expected).norm() / scale / eps;
                assert!(
                    residual <= 32.0,
                    "u_{i}^H A u_{j} leaves a residual of {residual:.3} eps relative to the con-eigenvalue {scale:e}"
                );
            }
        }
    }

    /// A truncation must never retain a con-eigenvalue that underflowed to
    /// zero.
    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "not strictly positive")]
    fn retaining_a_coneigenvalue_equal_to_zero_is_caught() {
        let decomposition = ConEigenDecomposition::<f32> {
            values: vec![1.0, 0.0],
            vectors: Mat::zeros(3, 2),
            sweeps: JacobiSweeps {
                count: 1,
                limit_reached: false,
            },
        };
        assert_eq!(decomposition.retained(1).0, [1.0]);

        decomposition.retained(2);
    }

    macro_rules! tests_in_all_scalars {
        ($($module:ident: $scalar:ty,)*) => {$(
            mod $module {
                use super::*;

                #[test]
                fn agrees_with_the_oracle_on_random_factors() {
                    agrees_with_the_oracle::<$scalar>("random");
                }

                #[test]
                fn agrees_with_the_oracle_on_the_factors_of_example_3() {
                    agrees_with_the_oracle::<$scalar>("example3");
                }

                #[test]
                fn the_coneigen_relation_holds_to_high_relative_accuracy() {
                    super::the_coneigen_relation_holds_to_high_relative_accuracy::<$scalar>();
                }
            }
        )*};
    }

    tests_in_all_scalars! {
        f32: f32,
        c32: Complex<f32>,
        f64: f64,
        c64: Complex<f64>,
    }
}
