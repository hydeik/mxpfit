//! One-sided Jacobi SVD.
//!
//! A port of `cpp/include/mxpfit/jacobi_svd.hpp` (of the C++ library, at
//! the tag `cpp-final` of the repository): the modified one-sided
//! Jacobi algorithm of J. Demmel and K. Veselić, "Jacobi's method is more
//! accurate than QR", LAPACK working note 15 (1989), Algorithm 4.1. Applied
//! to a matrix whose columns are graded, it computes the small singular
//! values to high relative accuracy, which is what the con-eigensolver relies
//! on.
//!
//! The port keeps the order of operations of the oracle inside the sweeps,
//! down to what Eigen and the compiler make of the C++ source there: the
//! order in which Eigen's vectorized reductions add the terms of a squared
//! column norm and of an inner product (128-bit packets, the oracle being
//! built for NEON), and the fused multiply-adds into which the compiler
//! contracts a product and a sum. Both are needed for the agreement of
//! ADR 0001: a rounding difference in a sweep is amplified in the singular
//! vectors by the inverse of the gaps between the singular values, which
//! takes a random matrix of order 100 several thousand ε away from the
//! oracle. With them the port reproduces the fixtures to the last digit
//! stored. The functions [`squared_norm`], [`dot`], [`rotate`] and
//! [`modulus`] say what is reproduced.
//!
//! The normalization of the left singular vectors after the sweeps divides
//! by the singular value componentwise, where Eigen divides by a complex
//! number; the difference is of the order of ε and is not amplified.

use std::ops::Add;

use faer::{ColMut, MatMut};
use num_traits::{Float, NumCast, One, ToPrimitive, Zero};

use crate::scalar::{Real, Scalar};

/// How the sweeps of [`one_sided_jacobi_svd`] ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct JacobiSweeps {
    /// Number of sweeps over all pairs of columns that were made.
    pub(crate) count: usize,
    /// `true` when the sweeps stopped at the limit of `n (n - 1) / 2` sweeps,
    /// `n` being the number of columns, while the last sweep still met a pair
    /// of columns above the tolerance.
    ///
    /// The decomposition is then the state after the last sweep. This is an
    /// accepted result and not an error: the limit is low for a small `n`
    /// (one sweep for two columns), where a few sweeps already give the
    /// decomposition to rounding level. The limit is also reached when the
    /// product of two squared column norms underflows, which leaves the
    /// measure of orthogonality of the pair infinite or undefined in every
    /// sweep: the fixtures `jacobi_svd_example3` in single precision run all
    /// their sweeps, as the oracle does.
    pub(crate) limit_reached: bool,
}

/// Computes the singular value decomposition $A = U \Sigma V^H$ of the
/// $m \times n$ matrix `a` by the one-sided Jacobi algorithm.
///
/// On exit the columns of `a` hold the left singular vectors,
/// `singular_values` the singular values in descending order and `v`, when it
/// is given, the right singular vectors. `v` is overwritten; its content on
/// entry is not used.
///
/// A sweep rotates every pair of columns `i < j` of `a` so that they become
/// orthogonal. The sweeps stop after the first one in which every pair had
/// $|a_i^H a_j| / (\lVert a_i \rVert \lVert a_j \rVert) \le$ `tolerance`, or
/// at the limit of $n (n - 1) / 2$ sweeps; the returned value tells which.
///
/// As in the oracle, the squared norms of the columns are formed without
/// scaling: a singular value whose square underflows (below about `1e-19` in
/// single precision) is returned as zero, and its left singular vector is not
/// finite.
///
/// # Panics
///
/// Panics if `singular_values` does not have length `n`, if `v` is not
/// $n \times n$, or if `a` or `v` is not stored column by column with unit
/// row stride.
pub(crate) fn one_sided_jacobi_svd<T: Scalar>(
    a: MatMut<'_, T>,
    singular_values: &mut [Real<T>],
    v: Option<MatMut<'_, T>>,
    tolerance: Real<T>,
) -> JacobiSweeps {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: the processor has the `fma` feature.
        return unsafe { sweeps_with_fma_instructions(a, singular_values, v, tolerance) };
    }
    run_sweeps(a, singular_values, v, tolerance)
}

/// [`run_sweeps`] compiled with the `fma` target feature of x86_64.
///
/// The sweeps consist of fused multiply-adds ([`squared_norm`], [`dot`],
/// [`rotate`]). The baseline of x86_64 has no instruction for them, so each
/// one is a call of the C library there, which costs most of the running time
/// of the kernel and, on some processors, far more when the operands are
/// close to the underflow threshold. With the feature each one is a single
/// instruction. A fused multiply-add is correctly rounded either way, so the
/// results are the same to the last bit.
///
/// # Safety
///
/// The processor must have the `fma` feature.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "fma")]
unsafe fn sweeps_with_fma_instructions<T: Scalar>(
    a: MatMut<'_, T>,
    singular_values: &mut [Real<T>],
    v: Option<MatMut<'_, T>>,
    tolerance: Real<T>,
) -> JacobiSweeps {
    run_sweeps(a, singular_values, v, tolerance)
}

/// The body of [`one_sided_jacobi_svd`].
///
/// It is inlined, together with the functions it calls, into its two callers,
/// so that [`sweeps_with_fma_instructions`] compiles all of it with the `fma`
/// target feature.
#[inline(always)]
fn run_sweeps<T: Scalar>(
    mut a: MatMut<'_, T>,
    singular_values: &mut [Real<T>],
    mut v: Option<MatMut<'_, T>>,
    tolerance: Real<T>,
) -> JacobiSweeps {
    let n = a.ncols();
    assert_eq!(singular_values.len(), n);
    if let Some(v) = &v {
        assert_eq!((v.nrows(), v.ncols()), (n, n));
    }
    let zero = <Real<T> as Zero>::zero();
    let one = <Real<T> as One>::one();
    let max_sweeps = n * n.saturating_sub(1) / 2;
    // DIAGNOSTIC ONLY (issue #58, not to be merged).
    #[cfg(test)]
    let max_sweeps = max_sweeps.min(DIAG_SWEEP_LIMIT.load(std::sync::atomic::Ordering::Relaxed));

    // Initialize the right singular vectors.
    if let Some(v) = &mut v {
        for j in 0..n {
            for (k, entry) in column(v.as_mut(), j).iter_mut().enumerate() {
                *entry = T::from_real(if k == j { one } else { zero });
            }
        }
    }

    let mut max_resid = tolerance + one;
    let mut count = 0;
    while count < max_sweeps && max_resid > tolerance {
        count += 1;
        max_resid = zero;
        for j in 1..n {
            // As in the oracle, the squared norm of column j is not updated
            // while the rotations of this pass over i change the column.
            let b = squared_norm(column(a.as_mut(), j));
            for i in 0..j {
                // The 2x2 submatrix of A^H A built from the columns i and j,
                //
                //   M = [     a   c]
                //       [conj(c)  b]
                let (col_i, col_j) = two_columns(a.as_mut(), i, j);
                let a_ii = squared_norm(col_i);
                let c = dot(col_i, col_j);
                let resid = modulus(c) / Float::sqrt(a_ii * b);
                // `std::max(max_resid, resid)`: a NaN residual is dropped.
                if max_resid < resid {
                    max_resid = resid;
                }
                // The Jacobi rotation that diagonalizes M; none is made when
                // the columns are already orthogonal.
                if let Some((cs, sn)) = jacobi_rotation(a_ii, b, c) {
                    rotate(col_i, col_j, cs, sn);
                    if let Some(v) = &mut v {
                        let (v_i, v_j) = two_columns(v.as_mut(), i, j);
                        rotate(v_i, v_j, cs, sn);
                    }
                }
            }
        }
    }
    // Without a pair of columns there is nothing to converge.
    let limit_reached = max_sweeps > 0 && max_resid > tolerance;

    // The singular values are the norms of the columns of the final A, the
    // left singular vectors its normalized columns.
    for (j, sigma) in singular_values.iter_mut().enumerate() {
        let col = column(a.as_mut(), j);
        *sigma = Float::sqrt(squared_norm(col));
        for entry in col.iter_mut() {
            *entry = entry.div_real(*sigma);
        }
    }

    // Sort the singular values in descending order by selection, and
    // rearrange the singular vectors with them.
    for i in 0..n.saturating_sub(1) {
        let mut imax = i;
        for k in i + 1..n {
            if singular_values[k] > singular_values[imax] {
                imax = k;
            }
        }
        if imax != i {
            singular_values.swap(i, imax);
            let (col_i, col_imax) = two_columns(a.as_mut(), i, imax);
            col_i.swap_with_slice(col_imax);
            if let Some(v) = &mut v {
                let (v_i, v_imax) = two_columns(v.as_mut(), i, imax);
                v_i.swap_with_slice(v_imax);
            }
        }
    }

    JacobiSweeps {
        count,
        limit_reached,
    }
}

/// The Jacobi rotation
///
/// ```text
/// J = [ cs  conj(sn)]
///     [-sn       cs ]
/// ```
///
/// such that `J^H B J` is diagonal for the Hermitian matrix
///
/// ```text
/// B = [     a   c]
///     [conj(c)  b]
/// ```
///
/// as the pair `(cs, sn)`, or `None` when `c` is zero and no rotation is
/// needed.
#[inline(always)]
fn jacobi_rotation<T: Scalar>(a: Real<T>, b: Real<T>, c: T) -> Option<(Real<T>, T)> {
    let zero = <Real<T> as Zero>::zero();
    let one = <Real<T> as One>::one();
    if c == T::from_real(zero) {
        return None;
    }
    let abs_c = modulus(c);
    let zeta = (a - b) / ((one + one) * abs_c);
    let w = Float::sqrt(zeta * zeta + one);
    let t = if zeta > zero {
        one / (zeta + w)
    } else {
        one / (zeta - w)
    };
    let cs = one / Float::sqrt(t * t + one);
    let sn = c.conj().div_real(abs_c).mul_real(-t * cs);
    Some((cs, sn))
}

/// Modulus of `z`, as `std::abs` gives it in the oracle on every platform.
///
/// The modulus of a complex number is `hypot(re, im)` of the C library, whose
/// rounding differs between platforms: in double precision that of the oracle
/// (macOS on arm64) is not correctly rounded, and a sweep amplifies the
/// difference like any other.
/// The oracle's is reproduced here, as found by comparing with it:
/// `sqrt(fma(min, min, max * max))` in double precision, `min` and `max`
/// being the components of smaller and larger modulus, and the square root
/// of the sum of the squares formed in double precision for a single
/// precision number. Outside the range where that formula is known to hold
/// (a larger component beyond `2^±500`, or a component that is not finite)
/// the C library is called.
#[inline(always)]
fn modulus<T: Scalar>(z: T) -> Real<T> {
    if T::IS_REAL {
        return z.abs();
    }
    let (re, im) = (z.real(), z.imag());
    let (max, min) = if Float::abs(re) >= Float::abs(im) {
        (re, im)
    } else {
        (im, re)
    };
    if size_of::<Real<T>>() == size_of::<f32>() {
        if let (true, Some(max), Some(min)) = (z.is_finite(), max.to_f64(), min.to_f64()) {
            if let Some(modulus) = NumCast::from((max * max + min * min).sqrt()) {
                return modulus;
            }
        }
    } else {
        let bound = Float::powi(<Real<T> as One>::one() + <Real<T> as One>::one(), 500);
        if (bound.recip()..=bound).contains(&Float::abs(max)) {
            return Float::sqrt(min.mul_add(min, max * max));
        }
    }
    z.abs()
}

/// Applies the rotation `(cs, sn)` of [`jacobi_rotation`] on the right of the
/// two columns `x` and `y`.
///
/// For a real scalar the compiler of the oracle contracts the first product
/// of each line and the sum into a fused multiply-add; for a complex scalar
/// it does not.
#[inline(always)]
fn rotate<T: Scalar>(x: &mut [T], y: &mut [T], cs: Real<T>, sn: T) {
    if T::IS_REAL {
        let sn = sn.real();
        for (x, y) in x.iter_mut().zip(y.iter_mut()) {
            let (t1, t2) = (x.real(), y.real());
            *x = T::from_real(cs.mul_add(t1, -(sn * t2)));
            *y = T::from_real(sn.mul_add(t1, cs * t2));
        }
    } else {
        for (x, y) in x.iter_mut().zip(y.iter_mut()) {
            let (t1, t2) = (*x, *y);
            *x = t1.mul_real(cs) - sn * t2;
            *y = sn.conj() * t1 + t2.mul_real(cs);
        }
    }
}

/// Sum of the squared moduli of the entries of `x`, as `squaredNorm` of Eigen
/// forms it in the oracle.
///
/// For a real scalar the sum is vectorized ([`packet_sum`]). For a complex
/// scalar it runs in index order, and the squared modulus `re^2 + im^2` of an
/// entry is contracted into a fused multiply-add.
#[inline(always)]
fn squared_norm<T: Scalar>(x: &[T]) -> Real<T> {
    let zero = <Real<T> as Zero>::zero();
    if T::IS_REAL {
        let square = |k: usize| x[k].abs2();
        packet_sum(x.len(), packet_size::<T>(), zero, square, square)
    } else {
        x.iter()
            .map(|entry| {
                let (re, im) = (entry.real(), entry.imag());
                re.mul_add(re, im * im)
            })
            .reduce(|sum, term| sum + term)
            .unwrap_or(zero)
    }
}

/// Inner product `x^H y`, as `dot` of Eigen forms it in the oracle.
///
/// The sum is vectorized ([`packet_sum`]). A complex term outside the packets
/// is multiplied by a formula of Eigen's own (the scalar `pmul`), which the
/// compiler of the oracle contracts into fused multiply-adds.
#[inline(always)]
fn dot<T: Scalar>(x: &[T], y: &[T]) -> T {
    let zero = T::from_real(<Real<T> as Zero>::zero());
    let in_packet = |k: usize| x[k].conj() * y[k];
    let single = |k: usize| {
        if T::IS_REAL {
            return x[k] * y[k];
        }
        // conj(x) y with conj(x) = a + ib and y = c + id.
        let (a, b) = (x[k].real(), -x[k].imag());
        let (c, d) = (y[k].real(), y[k].imag());
        T::from_re_im(a.mul_add(c, -(b * d)), b.mul_add(c, a * d))
    };
    packet_sum(x.len(), packet_size::<T>(), zero, in_packet, single)
}

/// Number of scalars of type `T` in a SIMD packet of the oracle, which is
/// built for NEON: 128 bits.
#[inline(always)]
fn packet_size<T>() -> usize {
    16 / size_of::<T>()
}

/// The sum of `len` terms in the order of the vectorized reduction of Eigen
/// (`redux_impl` with `LinearVectorizedTraversal`), for packets of `packet`
/// terms, 1, 2 or 4.
///
/// The terms are taken a packet at a time and added into two packets of
/// partial sums in turn. The two packets are added, then a last packet
/// without a partner, then the lanes of the result, and at the end the terms
/// that do not fill a packet. Term `k` is `term(k)` inside a packet and
/// `single(k)` outside; the two may differ in rounding.
///
/// The sums over a column feed the rotation angles, and rounding differences
/// in them are amplified in the singular vectors by the inverse of the gaps
/// between the singular values; in the order of the oracle the port follows
/// it through the sweeps.
#[inline(always)]
fn packet_sum<S: Copy + Add<Output = S>>(
    len: usize,
    packet: usize,
    zero: S,
    term: impl Fn(usize) -> S,
    single: impl Fn(usize) -> S,
) -> S {
    debug_assert!(matches!(packet, 1 | 2 | 4));
    let vectorized = len / packet * packet;
    let unrolled = len / (2 * packet) * (2 * packet);
    if vectorized == 0 {
        return (0..len)
            .map(single)
            .reduce(|sum, term| sum + term)
            .unwrap_or(zero);
    }
    let mut sums = [zero; 4];
    for (lane, sum) in sums.iter_mut().enumerate().take(packet) {
        *sum = term(lane);
    }
    if vectorized > packet {
        let mut sums_1 = [zero; 4];
        for (lane, sum) in sums_1.iter_mut().enumerate().take(packet) {
            *sum = term(packet + lane);
        }
        for start in (2 * packet..unrolled).step_by(2 * packet) {
            for lane in 0..packet {
                sums[lane] = sums[lane] + term(start + lane);
                sums_1[lane] = sums_1[lane] + term(start + packet + lane);
            }
        }
        for lane in 0..packet {
            sums[lane] = sums[lane] + sums_1[lane];
        }
        if vectorized > unrolled {
            for (lane, sum) in sums.iter_mut().enumerate().take(packet) {
                *sum = *sum + term(unrolled + lane);
            }
        }
    }
    let mut sum = match packet {
        1 => sums[0],
        2 => sums[0] + sums[1],
        _ => (sums[0] + sums[2]) + (sums[1] + sums[3]),
    };
    for k in vectorized..len {
        sum = sum + single(k);
    }
    sum
}

/// Column `j` of `mat` as a slice.
#[inline(always)]
fn column<T: Scalar>(mat: MatMut<'_, T>, j: usize) -> &mut [T] {
    as_slice(mat.col_mut(j))
}

/// The distinct columns `i` and `j` of `mat` as slices.
#[inline(always)]
fn two_columns<T: Scalar>(mat: MatMut<'_, T>, i: usize, j: usize) -> (&mut [T], &mut [T]) {
    let (col_i, col_j) = mat.two_cols_mut(i, j);
    (as_slice(col_i), as_slice(col_j))
}

#[inline(always)]
fn as_slice<T: Scalar>(col: ColMut<'_, T>) -> &mut [T] {
    col.try_as_col_major_mut()
        .expect("the matrix is stored column by column with unit row stride")
        .as_slice_mut()
}

// DIAGNOSTIC ONLY (issue #58, not to be merged).
#[cfg(test)]
static DIAG_SWEEP_LIMIT: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(usize::MAX);
#[cfg(all(test, target_arch = "x86_64"))]
mod diag;

#[cfg(test)]
mod tests {
    use faer::Mat;
    use num_complex::Complex;
    use num_traits::ToPrimitive;
    use serde_json::Value;

    use super::*;
    use crate::fixtures;
    use crate::scalar::Field;
    use crate::test_support::{Random, TestScalar};

    /// Machine epsilon of the real type of `T`.
    fn epsilon<T: Scalar>() -> f64 {
        <Real<T> as Float>::epsilon().to_f64().unwrap()
    }

    fn to_c64<T: Scalar>(z: T) -> Complex<f64> {
        Complex::new(z.real().to_f64().unwrap(), z.imag().to_f64().unwrap())
    }

    /// A matrix of a fixture.
    fn parse_matrix<T: TestScalar>(value: &Value) -> Mat<T> {
        let rows = value["rows"].as_u64().unwrap() as usize;
        let cols = value["cols"].as_u64().unwrap() as usize;
        let data = value["data"].as_array().unwrap();
        assert_eq!(data.len(), rows * cols);
        Mat::from_fn(rows, cols, |i, j| T::from_fixture(&data[i + j * rows]))
    }

    /// The matrix with the given rows, of real entries.
    fn matrix<T: Scalar, const N: usize>(rows: &[[f64; N]]) -> Mat<T> {
        Mat::from_fn(rows.len(), N, |i, j| {
            T::from_real(<Real<T> as num_traits::NumCast>::from(rows[i][j]).unwrap())
        })
    }

    struct Svd<T: Scalar> {
        u: Mat<T>,
        singular_values: Vec<Real<T>>,
        v: Mat<T>,
        sweeps: JacobiSweeps,
    }

    fn svd<T: Scalar>(a: &Mat<T>, tolerance: Real<T>) -> Svd<T> {
        let n = a.ncols();
        let mut u = a.clone();
        let mut singular_values = vec![<Real<T> as Zero>::zero(); n];
        // The kernel must not depend on the content of `v` on entry.
        let mut v = Mat::from_fn(n, n, |_, _| T::from_real(<Real<T> as One>::one()));
        let sweeps = one_sided_jacobi_svd(
            u.as_mut(),
            &mut singular_values,
            Some(v.as_mut()),
            tolerance,
        );
        Svd {
            u,
            singular_values,
            v,
            sweeps,
        }
    }

    /// The tolerance the con-eigensolver passes: `ε sqrt(n)`.
    fn default_tolerance<T: Scalar>(n: usize) -> Real<T> {
        <Real<T> as Float>::epsilon()
            * Float::sqrt(<Real<T> as num_traits::NumCast>::from(n).unwrap())
    }

    /// Asserts that `got` agrees with `expected` to `factor · ε`
    /// componentwise; an expected zero must be reproduced exactly.
    fn assert_values_agree<T: Scalar>(got: &[Real<T>], expected: &[f64], factor: f64, what: &str) {
        assert_eq!(got.len(), expected.len(), "{what}: length");
        for (j, (got, expected)) in got.iter().zip(expected).enumerate() {
            let got = got.to_f64().unwrap();
            let error = (got - expected).abs();
            assert!(
                error <= factor * epsilon::<T>() * expected.abs(),
                "{what}[{j}]: got {got:e}, expected {expected:e}"
            );
        }
    }

    /// Asserts that every column of `got` agrees with the column of
    /// `expected` to `factor · ε` relative to the norm of the column, after
    /// aligning the phase of the column (ADR 0001).
    fn assert_columns_agree<T: Scalar>(got: &Mat<T>, expected: &Mat<T>, factor: f64, what: &str) {
        assert_eq!(
            (got.nrows(), got.ncols()),
            (expected.nrows(), expected.ncols()),
            "{what}: shape"
        );
        for j in 0..expected.ncols() {
            let got: Vec<_> = (0..got.nrows()).map(|i| to_c64(got[(i, j)])).collect();
            let expected: Vec<_> = (0..expected.nrows())
                .map(|i| to_c64(expected[(i, j)]))
                .collect();
            let overlap: Complex<f64> = expected.iter().zip(&got).map(|(e, g)| e.conj() * g).sum();
            assert!(overlap.norm() > 0.0, "{what}: column {j} has no overlap");
            let phase = Field::div_real(overlap, overlap.norm());
            let error = expected
                .iter()
                .zip(&got)
                .map(|(e, g)| (g * phase.conj() - e).norm_sqr())
                .sum::<f64>()
                .sqrt();
            let norm = expected.iter().map(|e| e.norm_sqr()).sum::<f64>().sqrt();
            assert!(
                error <= factor * epsilon::<T>() * norm,
                "{what}: column {j} differs by {:.3e} relative to its norm",
                error / norm
            );
        }
    }

    fn agrees_with_the_oracle<T: TestScalar>(variant: &str) {
        let name = format!("kernel/jacobi_svd_{variant}_{}.json", T::TAG);
        let Some(fixture) = fixtures::load(&name) else {
            return;
        };
        let a: Mat<T> = parse_matrix(&fixture.input["A"]);
        let tolerance = <Real<T> as num_traits::NumCast>::from(
            fixtures::real(&fixture.input["tolerance"]).unwrap(),
        )
        .unwrap();
        let expected_values: Vec<f64> = fixture.output["singular_values"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| fixtures::real(value).unwrap())
            .collect();

        let got = svd(&a, tolerance);

        assert_values_agree::<T>(
            &got.singular_values,
            &expected_values,
            100.0,
            "singular_values",
        );
        assert_columns_agree(&got.u, &parse_matrix(&fixture.output["U"]), 100.0, "U");
        assert_columns_agree(&got.v, &parse_matrix(&fixture.output["V"]), 100.0, "V");
    }

    fn sweeps_stop_below_the_limit_once_the_columns_are_orthogonal<T: TestScalar>() {
        let name = format!("kernel/jacobi_svd_random_{}.json", T::TAG);
        let Some(fixture) = fixtures::load(&name) else {
            return;
        };
        let a: Mat<T> = parse_matrix(&fixture.input["A"]);
        let n = a.ncols();

        let got = svd(&a, default_tolerance::<T>(n));

        assert!(!got.sweeps.limit_reached);
        assert!(
            (2..n * (n - 1) / 2).contains(&got.sweeps.count),
            "{} sweeps",
            got.sweeps.count
        );
    }

    fn a_diagonal_matrix_takes_one_sweep_and_is_sorted<T: Scalar>() {
        let a: Mat<T> = matrix(&[[2.0, 0.0], [0.0, 3.0], [0.0, 0.0]]);

        let got = svd(&a, default_tolerance::<T>(2));

        assert_eq!(
            got.sweeps,
            JacobiSweeps {
                count: 1,
                limit_reached: false
            }
        );
        assert_values_agree::<T>(&got.singular_values, &[3.0, 2.0], 0.0, "singular_values");
        assert_eq!(got.u, matrix(&[[0.0, 1.0], [1.0, 0.0], [0.0, 0.0]]));
        assert_eq!(got.v, matrix(&[[0.0, 1.0], [1.0, 0.0]]));
    }

    fn the_sweep_limit_is_reported_and_the_result_is_kept<T: Scalar>() {
        // Two columns allow a single sweep, whose one rotation makes them
        // orthogonal; the sweep that would observe it is not made.
        let a: Mat<T> = matrix(&[[1.0, 1.0], [0.0, 1.0]]);
        let golden_ratio = (1.0 + 5.0_f64.sqrt()) / 2.0;

        let got = svd(&a, default_tolerance::<T>(2));

        assert_eq!(
            got.sweeps,
            JacobiSweeps {
                count: 1,
                limit_reached: true
            }
        );
        assert_values_agree::<T>(
            &got.singular_values,
            &[golden_ratio, 1.0 / golden_ratio],
            4.0,
            "singular_values",
        );
        let reconstructed = Mat::from_fn(2, 2, |i, j| {
            (0..2).fold(T::from_real(<Real<T> as Zero>::zero()), |sum, k| {
                sum + (got.u[(i, k)] * got.v[(j, k)].conj()).mul_real(got.singular_values[k])
            })
        });
        assert_columns_agree(&reconstructed, &a, 4.0, "U S V^H");
    }

    fn a_single_column_needs_no_sweep<T: Scalar>() {
        let a: Mat<T> = matrix(&[[3.0], [4.0]]);

        let got = svd(&a, default_tolerance::<T>(1));

        assert_eq!(
            got.sweeps,
            JacobiSweeps {
                count: 0,
                limit_reached: false
            }
        );
        assert_values_agree::<T>(&got.singular_values, &[5.0], 0.0, "singular_values");
        assert_columns_agree(&got.u, &matrix(&[[0.6], [0.8]]), 1.0, "U");
        assert_eq!(got.v, matrix(&[[1.0]]));
    }

    fn the_right_singular_vectors_are_optional<T: TestScalar>() {
        let name = format!("kernel/jacobi_svd_random_{}.json", T::TAG);
        let Some(fixture) = fixtures::load(&name) else {
            return;
        };
        let a: Mat<T> = parse_matrix(&fixture.input["A"]);
        let tolerance = default_tolerance::<T>(a.ncols());
        let with_v = svd(&a, tolerance);

        let mut u = a.clone();
        let mut singular_values = vec![<Real<T> as Zero>::zero(); a.ncols()];
        let sweeps = one_sided_jacobi_svd(u.as_mut(), &mut singular_values, None, tolerance);

        assert_eq!(sweeps, with_v.sweeps);
        assert_eq!(singular_values, with_v.singular_values);
        assert_eq!(u, with_v.u);
    }

    /// On x86_64 the kernel runs the sweeps with fused multiply-add
    /// instructions where the processor has them. A fused multiply-add is
    /// correctly rounded however it is computed, so the result must be that
    /// of the portable sweeps to the last bit. Elsewhere the two are the same
    /// code.
    fn the_dispatched_sweeps_are_the_portable_ones_to_the_last_bit<T: TestScalar>() {
        let mut random = Random(0x5eed_0fad_15c0);
        for (nrows, ncols) in [(1, 1), (5, 3), (12, 12), (40, 17)] {
            let a: Mat<T> = random.matrix(nrows, ncols);
            let tolerance = default_tolerance::<T>(ncols);
            let dispatched = svd(&a, tolerance);

            let mut u = a.clone();
            let mut singular_values = vec![<Real<T> as Zero>::zero(); ncols];
            let mut v = Mat::<T>::zeros(ncols, ncols);
            let sweeps = run_sweeps(
                u.as_mut(),
                &mut singular_values,
                Some(v.as_mut()),
                tolerance,
            );

            assert_eq!(sweeps, dispatched.sweeps, "{nrows} x {ncols}");
            assert_eq!(
                singular_values, dispatched.singular_values,
                "{nrows} x {ncols}"
            );
            assert_eq!(u, dispatched.u, "{nrows} x {ncols}");
            assert_eq!(v, dispatched.v, "{nrows} x {ncols}");
        }
    }

    /// The modulus is written out so that it does not depend on the C library
    /// of the platform. Where the C library is that of the oracle, the two
    /// must agree to the bit.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn the_modulus_is_that_of_the_c_library_of_the_oracle() {
        fn component(state: &mut u64) -> f64 {
            let mut next = || {
                *state ^= *state << 13;
                *state ^= *state >> 7;
                *state ^= *state << 17;
                *state
            };
            let mantissa = (next() >> 11) as f64 / (1_u64 << 53) as f64 - 0.5;
            // Down to subnormal numbers and up to overflow in single
            // precision.
            let exponent = (next() % 321) as i32 - 160;
            mantissa * 2.0_f64.powi(exponent)
        }
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        for _ in 0..200_000 {
            let z = Complex::new(component(&mut state), component(&mut state));
            assert_eq!(modulus(z).to_bits(), z.re.hypot(z.im).to_bits(), "{z:?}");
            let z = Complex::new(z.re as f32, z.im as f32);
            assert_eq!(modulus(z).to_bits(), z.re.hypot(z.im).to_bits(), "{z:?}");
        }
    }

    macro_rules! tests_in_all_scalars {
        ($($module:ident: $scalar:ty,)*) => {$(
            mod $module {
                use super::*;

                #[test]
                fn agrees_with_the_oracle_on_a_random_matrix() {
                    agrees_with_the_oracle::<$scalar>("random");
                }

                #[test]
                fn agrees_with_the_oracle_on_the_matrix_of_the_coneigensolver() {
                    agrees_with_the_oracle::<$scalar>("example3");
                }

                #[test]
                fn sweeps_stop_below_the_limit_once_the_columns_are_orthogonal() {
                    super::sweeps_stop_below_the_limit_once_the_columns_are_orthogonal::<$scalar>();
                }

                #[test]
                fn a_diagonal_matrix_takes_one_sweep_and_is_sorted() {
                    super::a_diagonal_matrix_takes_one_sweep_and_is_sorted::<$scalar>();
                }

                #[test]
                fn the_sweep_limit_is_reported_and_the_result_is_kept() {
                    super::the_sweep_limit_is_reported_and_the_result_is_kept::<$scalar>();
                }

                #[test]
                fn a_single_column_needs_no_sweep() {
                    super::a_single_column_needs_no_sweep::<$scalar>();
                }

                #[test]
                fn the_right_singular_vectors_are_optional() {
                    super::the_right_singular_vectors_are_optional::<$scalar>();
                }

                #[test]
                fn the_dispatched_sweeps_are_the_portable_ones_to_the_last_bit() {
                    super::the_dispatched_sweeps_are_the_portable_ones_to_the_last_bit::<$scalar>();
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
