//! The signal subspace of the fast ESPRIT method: the space spanned by the
//! right singular vectors of the Hankel matrix of the samples that belong to
//! the terms of a fit, from which the [Prony roots](crate::prony::PronyRoots)
//! are computed.
//!
//! [`SignalSubspace`] takes the scaled samples and the accuracy of the fit and
//! returns an orthonormal basis. It drives the partial Lanczos
//! bidiagonalization ([`lanczos`](crate::lanczos)) of the Hankel matrix, and
//! owns what the fit needs beyond that kernel:
//!
//! - the starting vector;
//! - the number of steps, a few more than the maximum number of terms, and the
//!   truncation of the Lanczos subspace to that number (ADR 0003);
//! - the restart from the row space of a bidiagonalization that a dimension
//!   of the matrix stopped (ADR 0005).
//!
//! Port of the first part of `fast_esprit.hpp`, with the departures of these
//! decisions.

use faer::dyn_stack::MemStack;
use faer::linalg::matmul::matmul;
use faer::matrix_free::{BiLinOp, LinOp};
use faer::reborrow::ReborrowMut;
use faer::{Accum, ColMut, ColRef, MatMut, MatRef, Par};
use num_complex::Complex;
use num_traits::{Float, NumCast, One, Zero};

use crate::dense_decomposition::{SingularVectors, SvdWorkspace};
use crate::error::{Error, Parameter, Stage};
use crate::hankel::HankelOperator;
use crate::lanczos::PartialLanczosBidiagonalization;
use crate::pairwise::norm;
use crate::prony::{Dimensions, check_finite};
use crate::scalar::{Real, Scalar};
use crate::scratch::{Scratch, refill};
use crate::storage::Storage;
use crate::vector_state::zero_upper;

/// The Lanczos bidiagonalization runs for at most this many steps more than
/// the maximum number of terms (ADR 0003).
const EXTRA_LANCZOS_STEPS: usize = 5;

/// The seed of the default starting vector of the Lanczos bidiagonalization.
const START_VECTOR_SEED: u64 = 0x6d78_7066_6974_5f31;

/// What [`SignalSubspace::compute`] found.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SubspaceBasis<'a, T> {
    /// The orthonormal basis: one row per column of the Hankel matrix, and at
    /// most as many columns as the maximum number of terms. It has no columns
    /// when the Hankel matrix maps the starting vector to zero.
    ///
    /// Without a restart or a truncation it is the whole Lanczos subspace,
    /// which contains the signal subspace and has in general one direction
    /// more, from the part of the starting vector outside the row space.
    pub(crate) basis: MatRef<'a, T>,
    /// The Lanczos rank; that of the restart for a bidiagonalization that was
    /// restarted.
    pub(crate) lanczos_rank: usize,
    /// Whether the Lanczos rank exceeds the maximum number of terms and the
    /// Lanczos subspace was truncated; `false` for a basis without columns.
    pub(crate) capped: bool,
}

/// The computation of the signal subspace for samples of fixed dimensions,
/// with its storage.
///
/// [`new`](Self::new) allocates the storage of the bidiagonalization. That of
/// the truncation and the scratch memory grow to the size the computations
/// need and are kept, so that a repeated computation allocates nothing here.
#[derive(Debug)]
pub(crate) struct SignalSubspace<T: Scalar> {
    max_terms: usize,
    hankel: HankelOperator<T>,
    lanczos: PartialLanczosBidiagonalization<T>,
    /// The starting vector of the first bidiagonalization, of norm one.
    start_vector: Vec<T>,
    /// The starting vector of a restarted bidiagonalization, in the row
    /// space of the Hankel matrix of the fit and of norm one; before the
    /// restart, the work space of the test whether to restart.
    row_space_start: Vec<T>,
    /// The sum of the left Lanczos vectors, of norm one: the product of the
    /// adjoint of the Hankel matrix with it is `row_space_start`.
    left_start: Vec<T>,
    truncation: SubspaceTruncation<T>,
    scratch: Scratch,
    /// Whether the last computation restarted the bidiagonalization.
    #[cfg(test)]
    restarted: bool,
}

/// The storage of the truncation of the Lanczos subspace.
#[derive(Debug)]
struct SubspaceTruncation<T: Scalar> {
    /// The bidiagonal matrix, dense and column-major.
    bidiagonal: Vec<Real<T>>,
    /// Its singular value decomposition.
    svd: SvdWorkspace<Real<T>>,
    /// The dominant right singular vectors in the type of the samples.
    v_dominant: Vec<T>,
    /// The basis of the truncated subspace.
    basis: Vec<T>,
}

impl<T: Scalar> SignalSubspace<T> {
    /// The storage for samples of these dimensions, with the default starting
    /// vector. The caller has checked [`storage`](Self::storage).
    pub(crate) fn new(dimensions: &Dimensions) -> Self {
        let Dimensions {
            n_samples,
            rows,
            cols,
            max_terms,
        } = *dimensions;
        let zero = T::zero_impl();
        let mut start_vector = default_start_vector::<T>(cols);
        let normalized = normalize(&mut start_vector);
        debug_assert!(normalized, "the default starting vector is not zero");
        Self {
            max_terms,
            hankel: HankelOperator::new(rows, cols, &vec![zero; n_samples]),
            lanczos: PartialLanczosBidiagonalization::new(rows, cols, max_steps(dimensions)),
            start_vector,
            row_space_start: vec![zero; cols],
            left_start: vec![zero; rows],
            truncation: SubspaceTruncation {
                bidiagonal: Vec::new(),
                svd: SvdWorkspace::new(),
                v_dominant: Vec::new(),
                basis: Vec::new(),
            },
            scratch: Scratch::new(),
            #[cfg(test)]
            restarted: false,
        }
    }

    /// The large buffers for samples of these dimensions, in a computation
    /// that truncates the Lanczos subspace.
    pub(crate) fn storage(dimensions: &Dimensions) -> Storage {
        let Dimensions {
            n_samples,
            rows,
            cols,
            max_terms,
        } = *dimensions;
        let nsteps = max_steps(dimensions);
        Storage::new()
            // The zero samples of `new`; two vectors as long as a row of the
            // Hankel matrix and one as long as a column.
            .vectors::<T>(1, n_samples)
            .vectors::<T>(2, cols)
            .vectors::<T>(1, rows)
            // The FFTs, whose length is less than twice the number of
            // samples but for the smallest: the signal, two spectra, the
            // scratch buffer and the twiddle factors of two plans.
            .vectors::<T>(2, n_samples)
            .vectors::<Complex<Real<T>>>(2 * 5, n_samples)
            // The Lanczos vectors.
            .matrices::<T>(1, rows, nsteps)
            .matrices::<T>(1, cols, nsteps)
            // The truncation of the Lanczos subspace: the bidiagonal matrix
            // and its singular value decomposition; the dominant singular
            // vectors and the basis.
            .matrices::<Real<T>>(1, nsteps, nsteps)
            .and(SvdWorkspace::<Real<T>>::storage(
                nsteps,
                nsteps,
                SingularVectors::Right,
            ))
            .matrices::<T>(1, nsteps, max_terms)
            .matrices::<T>(1, cols, max_terms)
    }

    /// Replaces the starting vector by `start_vector`, scaled to norm one;
    /// see [`FastEsprit::set_start_vector`](crate::FastEsprit::set_start_vector)
    /// for the errors. The starting vector is unchanged after one.
    pub(crate) fn set_start_vector(&mut self, start_vector: &[T]) -> Result<(), Error> {
        let expected = self.start_vector.len();
        if start_vector.len() != expected {
            return Err(Error::LengthMismatch {
                expected,
                found: start_vector.len(),
            });
        }
        check_finite(start_vector)?;
        if start_vector.iter().all(|&x| x == T::zero_impl()) {
            return Err(Error::InvalidParameter(Parameter::StartVector));
        }
        self.start_vector.copy_from_slice(start_vector);
        let normalized = normalize(&mut self.start_vector);
        debug_assert!(normalized, "a finite nonzero vector can be normalized");
        Ok(())
    }

    /// Computes a basis of the signal subspace of `scaled_samples`, whose
    /// largest is of the size one, to the accuracy `eps`, relative to the
    /// Frobenius norm of the Hankel matrix.
    ///
    /// # Errors
    ///
    /// At the stage [`Stage::PronyRoots`]:
    ///
    /// - [`Error::NumericalBreakdown`] when the bidiagonal matrix is not
    ///   finite, as for samples that are not;
    /// - [`Error::NoConvergence`] when the singular value decomposition of
    ///   the truncation does not converge.
    pub(crate) fn compute(
        &mut self,
        scaled_samples: &[T],
        eps: Real<T>,
    ) -> Result<SubspaceBasis<'_, T>, Error> {
        #[cfg(test)]
        {
            self.restarted = false;
        }
        //
        // Partial Lanczos bidiagonalization of the Hankel matrix, H = P B Q^H.
        //
        let stack = self.scratch.stack(self.hankel.set_coeffs_scratch());
        self.hankel.set_coeffs(scaled_samples, stack);
        let stack = self
            .scratch
            .stack(PartialLanczosBidiagonalization::<T>::compute_scratch(
                &self.hankel,
            ));
        self.lanczos
            .compute(&self.hankel, eps, &self.start_vector, stack);
        check_bidiagonal(&self.lanczos)?;
        if self.lanczos.alpha()[0] == Real::<T>::zero() {
            // The Hankel matrix maps the starting vector to zero: for the
            // default vector, the samples are all zero. A vector of the
            // caller can lie in the null space of the matrix of samples that
            // are not zero; there is no basis then as well, and the fit is
            // the empty sum, as in the oracle.
            return Ok(SubspaceBasis {
                basis: self.lanczos.q().get(.., ..0),
                lanczos_rank: self.lanczos.rank(),
                capped: false,
            });
        }

        //
        // A bidiagonalization that took as many steps as the Hankel matrix
        // has rows or columns was stopped by the matrix (it stops one step
        // short of its limit when it reaches the accuracy). From the vector
        // `v` in `start_vector`, which has a part outside the row space of the
        // matrix, the right Lanczos vectors span that space one step after
        // the number of terms of the samples, a step such a matrix may have
        // no room for. The bidiagonalization is then restarted from a vector
        // in the row space, from which the right vectors stay in it and
        // span it at the number of terms (ADR 0005).
        //
        // A bidiagonalization that stopped on a breakdown is not restarted
        // for it: its right vectors span the row space, and it has taken
        // fewer steps than the matrix has rows and columns (ADR 0006). The
        // one stop that has not is that of a left vector in the last step
        // the matrix allows, which the number of steps does not tell from
        // a bidiagonalization that ran out of them; the test of ADR 0005
        // decides as for any other. With more columns than rows the
        // coefficient of the step that would follow is exactly zero, the
        // left vector being zero, and there is no restart. With as many
        // steps as columns the right vectors span every vector, breakdown
        // or not, and the restart is needed.
        //
        if lanczos_spans_too_little(
            &mut self.lanczos,
            &self.hankel,
            eps,
            &mut self.row_space_start,
            stack,
        ) {
            // `H^H u`, where `u` is the sum of the left Lanczos vectors: a
            // vector with a part along every direction they found.
            let p = self.lanczos.p();
            for (i, u) in self.left_start.iter_mut().enumerate() {
                *u = (0..p.ncols()).fold(T::zero_impl(), |sum, j| sum + p[(i, j)]);
            }
            let restarted = self.left_start.iter().all(|x| x.is_finite())
                && normalize(&mut self.left_start)
                && {
                    self.hankel.adjoint_apply(
                        ColMut::from_slice_mut(&mut self.row_space_start).as_mat_mut(),
                        ColRef::from_slice(&self.left_start).as_mat(),
                        Par::Seq,
                        stack,
                    );
                    self.row_space_start.iter().all(|x| x.is_finite())
                        && normalize(&mut self.row_space_start)
                };
            // A vector that overflowed, or underflowed to zero, leaves the
            // first bidiagonalization in place.
            if restarted {
                self.lanczos.compute(
                    &self.hankel,
                    restart_accuracy::<T>(eps),
                    &self.row_space_start,
                    stack,
                );
                #[cfg(test)]
                {
                    self.restarted = true;
                }
                check_bidiagonal(&self.lanczos)?;
            }
        }

        //
        // If the Lanczos rank exceeds the maximum number of terms the
        // Lanczos subspace is truncated to its dominant directions: with the
        // SVD of the bidiagonal matrix, B = U S V^T, the Hankel matrix is
        // H = (P U) S (Q V)^H, and the first `max_terms` columns of Q V are
        // its approximate dominant right singular vectors (ADR 0003).
        //
        let lanczos_rank = self.lanczos.rank();
        let capped = lanczos_rank > self.max_terms;
        let basis = if capped {
            self.truncation.compute(
                self.lanczos.q(),
                self.lanczos.alpha(),
                self.lanczos.beta(),
                self.max_terms,
            )?
        } else {
            self.lanczos.q()
        };
        Ok(SubspaceBasis {
            basis,
            lanczos_rank,
            capped,
        })
    }

    /// Whether the last [`compute`](Self::compute) restarted the
    /// bidiagonalization from the row space of the Hankel matrix (ADR 0005).
    #[cfg(test)]
    pub(crate) fn restarted(&self) -> bool {
        self.restarted
    }
}

/// Refuses a bidiagonal matrix that is not finite: that of samples which are
/// not, as [`FastEsprit::fit_unchecked`](crate::FastEsprit::fit_unchecked)
/// lets them pass.
fn check_bidiagonal<T: Scalar>(lanczos: &PartialLanczosBidiagonalization<T>) -> Result<(), Error> {
    let (alpha, beta) = (lanczos.alpha(), lanczos.beta());
    if alpha.iter().chain(beta).all(|x| Float::is_finite(*x)) {
        Ok(())
    } else {
        Err(Error::NumericalBreakdown {
            stage: Stage::PronyRoots,
        })
    }
}

/// The number of steps the Lanczos bidiagonalization is allowed.
fn max_steps(dimensions: &Dimensions) -> usize {
    let Dimensions {
        rows,
        cols,
        max_terms,
        ..
    } = *dimensions;
    rows.min(cols)
        .min(max_terms.saturating_add(EXTRA_LANCZOS_STEPS))
}

impl<T: Scalar> SubspaceTruncation<T> {
    /// The basis `Q V_M` of the truncated Lanczos subspace: `q` holds the
    /// right Lanczos vectors, `alpha` and `beta` the bidiagonal matrix, and
    /// `V_M` its `max_terms` dominant right singular vectors.
    fn compute(
        &mut self,
        q: MatRef<'_, T>,
        alpha: &[Real<T>],
        beta: &[Real<T>],
        max_terms: usize,
    ) -> Result<MatRef<'_, T>, Error> {
        let k = alpha.len();
        let zero = Real::<T>::zero();
        let par = Par::Seq;

        refill(&mut self.bidiagonal, k * k, zero);
        for (i, &a) in alpha.iter().enumerate() {
            self.bidiagonal[i + i * k] = a;
        }
        for (i, &b) in beta.iter().enumerate() {
            self.bidiagonal[i + (i + 1) * k] = b;
        }
        let svd = self.svd.compute(
            MatRef::from_column_major_slice(&self.bidiagonal, k, k),
            SingularVectors::Right,
            Stage::PronyRoots,
        )?;

        self.v_dominant.clear();
        // The iterator does not tell its length: without this the buffer would
        // grow in steps, to up to twice the size needed.
        self.v_dominant.reserve_exact(k * max_terms);
        self.v_dominant
            .extend((0..max_terms).flat_map(|j| svd.v.col(j).iter().map(|&x| T::from_real(x))));
        refill(&mut self.basis, q.nrows() * max_terms, T::zero_impl());
        // Column by column: a product of two matrices goes through a kernel of
        // faer that allocates its packing buffers, a product with a vector
        // does not.
        let v_dominant = MatRef::from_column_major_slice(&self.v_dominant, k, max_terms);
        let mut basis = MatMut::from_column_major_slice_mut(&mut self.basis, q.nrows(), max_terms);
        for j in 0..max_terms {
            matmul(
                basis.rb_mut().get_mut(.., j..j + 1),
                Accum::Replace,
                q,
                v_dominant.get(.., j..j + 1),
                T::one_impl(),
                par,
            );
            zero_upper();
        }
        Ok(MatRef::from_column_major_slice(
            &self.basis,
            q.nrows(),
            max_terms,
        ))
    }
}

/// The accuracy of a restarted Lanczos bidiagonalization and of the test
/// whether to restart (ADR 0005): `eps`, and at least the rounding errors of
/// the products with the Hankel matrix, taken as $u^{3/4}$ for the machine
/// epsilon $u$ (errors of up to $2000 u$ were measured).
///
/// It defines the threshold of a miss in the [root fit](crate::root_fit) as
/// well, a multiple of this accuracy (ADR 0007): a change here moves both.
pub(crate) fn restart_accuracy<T: Scalar>(eps: Real<T>) -> Real<T> {
    let epsilon = <Real<T> as Float>::epsilon();
    Float::max(eps, Float::sqrt(epsilon * Float::sqrt(epsilon)))
}

/// Whether the right vectors of a finished bidiagonalization of `hankel`
/// may not span the row space of the matrix, although the bidiagonalization
/// took all the steps the matrix allows: as many as it has rows or columns.
///
/// With as many steps as columns the right vectors span every vector, the
/// row space and a part outside it, and are of no use to the Prony roots.
/// With as many steps as rows, and more columns, they span the row space
/// when the step that would follow has a coefficient $\\beta$ within the
/// accuracy of a restart ([`restart_accuracy`]), by the stopping test of
/// the bidiagonalization. `work` holds one entry per column.
///
/// A stop on a breakdown is not asked for: the number of steps decides, and
/// a bidiagonalization that stopped has taken fewer than the matrix has rows
/// and columns unless the breakdown is that of its last left vector.
fn lanczos_spans_too_little<T: Scalar>(
    lanczos: &mut PartialLanczosBidiagonalization<T>,
    hankel: &HankelOperator<T>,
    eps: Real<T>,
    work: &mut [T],
    stack: &mut MemStack,
) -> bool {
    let (rows, cols) = (hankel.nrows(), hankel.ncols());
    if lanczos.rank() < rows.min(cols) {
        return false;
    }
    if rows >= cols {
        return true;
    }
    let next_beta = lanczos.next_beta(hankel, work, stack);
    let tolerance = restart_accuracy::<T>(eps);
    let tol2 = tolerance * tolerance;
    let norm2 = lanczos
        .alpha()
        .iter()
        .chain(lanczos.beta())
        .fold(next_beta * next_beta, |sum, &x| sum + x * x);
    // A coefficient that is not finite does not span the row space either.
    let spans_row_space = next_beta * next_beta <= tol2 * norm2;
    !spans_row_space
}

/// Scales the finite vector `v` to norm one; `false`, with `v` unchanged,
/// when it is zero.
fn normalize<T: Scalar>(v: &mut [T]) -> bool {
    let zero = Real::<T>::zero();
    // Scaled by the largest component first: the sum of squares of a finite
    // vector can overflow or underflow.
    let largest = v.iter().fold(zero, |largest, x| {
        Float::max(
            largest,
            Float::max(Float::abs(x.real()), Float::abs(x.imag())),
        )
    });
    if largest == zero {
        return false;
    }
    for x in v.iter_mut() {
        *x = x.div_real(largest);
    }
    let scale = Real::<T>::one() / norm(v);
    for x in v.iter_mut() {
        *x = x.mul_real(scale);
    }
    true
}

/// The generator SplitMix64 (Steele, Lea and Flood 2014).
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// A number uniform in `[-1, 1)`, from the 24 high bits of one draw, so
    /// that it is exact in single precision as well.
    fn uniform<R: Float>(&mut self) -> R {
        let k = (self.next() >> 40) as f64;
        <R as NumCast>::from(k / 8_388_608.0 - 1.0).expect("a number in [-1, 1) converts")
    }
}

/// The default starting vector, before it is normalized: every component,
/// the real and the imaginary part of a complex one apart, uniform in
/// `[-1, 1)`.
fn default_start_vector<T: Scalar>(len: usize) -> Vec<T> {
    let mut generator = SplitMix64(START_VECTOR_SEED);
    (0..len)
        .map(|_| {
            let re = generator.uniform();
            let im = if T::IS_REAL {
                Real::<T>::zero()
            } else {
                generator.uniform()
            };
            T::from_re_im(re, im)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use faer::Mat;

    use super::*;
    use crate::allocations;
    use crate::test_support::{
        C64, Random, TestScalar, assert_storage_is_close, in_all_scalars, unit_norm_defect,
    };

    /// The accuracy of the computations: below the smallest singular value of
    /// the Hankel matrices of [`four_terms`], and above the rounding errors. In
    /// single precision those of a restart in few columns reach `5e-4`.
    fn accuracy<T: TestScalar>() -> f64 {
        if T::EPSILON > 1.0e-10 {
            5.0e-3
        } else {
            1.0e-10
        }
    }

    /// The bound on what rounding errors and the accuracy leave of a quantity
    /// that is zero in exact arithmetic.
    fn tolerance<T: TestScalar>() -> f64 {
        2.0 * accuracy::<T>()
    }

    /// `n` samples of four undamped terms, whose Hankel matrices have the
    /// rank four and no small singular value: two cosines for a real scalar,
    /// and for a complex one four terms of which no two are conjugate.
    fn four_terms<T: TestScalar>(n: usize) -> Vec<T> {
        (0..n)
            .map(|k| {
                let k = k as f64;
                if T::IS_REAL {
                    T::from_parts((0.6 * k).cos() + 0.8 * (1.9 * k + 0.4).cos(), 0.0)
                } else {
                    let term = |w: f64, angle: f64| C64::from_polar(w, angle * k);
                    T::from_c64(term(0.5, 0.6) + term(0.4, 1.9) + term(0.5, -1.1) + term(0.6, 2.8))
                }
            })
            .collect()
    }

    /// Samples with independent random values: every Hankel matrix has full
    /// numerical rank.
    fn noise<T: TestScalar>(n: usize) -> Vec<T> {
        let mut random = Random(11);
        (0..n).map(|_| random.scalar()).collect()
    }

    /// [`four_terms`] with noise of the size `size`.
    fn noisy_four_terms<T: TestScalar>(n: usize, size: f64) -> Vec<T> {
        four_terms::<T>(n)
            .iter()
            .zip(noise::<T>(n))
            .map(|(x, r)| T::from_c64(x.to_c64() + r.to_c64() * size))
            .collect()
    }

    fn subspace<T: TestScalar>(n: usize, window_len: usize, max_terms: usize) -> SignalSubspace<T> {
        SignalSubspace::new(&Dimensions::new(n, window_len, max_terms).unwrap())
    }

    /// What the tests look at after a computation, the basis widened.
    struct Computed {
        basis: Mat<C64>,
        lanczos_rank: usize,
        capped: bool,
        restarted: bool,
    }

    fn compute<T: TestScalar>(solver: &mut SignalSubspace<T>, samples: &[T]) -> Computed {
        let eps = T::real_from_f64(accuracy::<T>());
        let SubspaceBasis {
            basis,
            lanczos_rank,
            capped,
        } = solver.compute(samples, eps).unwrap();
        let basis = Mat::from_fn(basis.nrows(), basis.ncols(), |i, j| basis[(i, j)].to_c64());
        Computed {
            basis,
            lanczos_rank,
            capped,
            restarted: solver.restarted(),
        }
    }

    /// The singular values of the Hankel matrix of `samples` with
    /// `window_len` rows, and its first `count` right singular vectors: by a
    /// dense decomposition in double precision.
    fn dense_svd<T: TestScalar>(
        samples: &[T],
        window_len: usize,
        count: usize,
    ) -> (Vec<f64>, Mat<C64>) {
        let hankel = Mat::from_fn(window_len, samples.len() - window_len + 1, |i, j| {
            samples[i + j].to_c64()
        });
        let decomposition = hankel.thin_svd().unwrap();
        let s = decomposition.S().column_vector();
        let values = (0..s.nrows()).map(|i| s[i].re).collect();
        (values, decomposition.V().get(.., ..count).to_owned())
    }

    /// The largest norm of the part of a column of `vectors` outside the
    /// space of the orthonormal columns of `basis`.
    fn distance_outside(vectors: &Mat<C64>, basis: &Mat<C64>) -> f64 {
        let rest = vectors - basis * (basis.adjoint() * vectors);
        (0..rest.ncols())
            .map(|j| rest.col(j).norm_l2())
            .fold(0.0, f64::max)
    }

    /// Shapes `(n, window_len, max_terms)` for [`four_terms`], and whether
    /// the bidiagonalization is restarted. From the vector of the solver it
    /// spans the row space at the fifth step.
    const FOUR_TERM_SHAPES: [(usize, usize, usize, bool); 6] = [
        // As many rows as terms stop it before that step, and one row more
        // does not.
        (32, 4, 4, true),
        (32, 5, 5, false),
        // Five columns leave it no vector outside its space; with six it
        // reaches the accuracy within the matrix.
        (32, 28, 5, true),
        (32, 27, 5, false),
        // Neither dimension is near.
        (32, 16, 8, false),
        (100, 30, 12, false),
    ];

    /// A matrix that stops the bidiagonalization before its right vectors
    /// span the row space has it restarted, and no other (ADR 0005).
    fn a_dimension_of_the_matrix_that_stops_too_early_causes_a_restart<T: TestScalar>() {
        for (n, window_len, max_terms, restarted) in FOUR_TERM_SHAPES {
            let case = format!("{}: ({n}, {window_len}, {max_terms})", T::TAG);
            let mut solver = subspace::<T>(n, window_len, max_terms);

            let found = compute(&mut solver, &four_terms::<T>(n));

            assert_eq!(found.restarted, restarted, "{case}");
            // From the row space it takes one step fewer.
            let rank = if restarted { 4 } else { 5 };
            assert_eq!((found.lanczos_rank, found.capped), (rank, false), "{case}");

            // The accessor tells of the last computation only.
            let zero = vec![T::from_parts(0.0, 0.0); n];
            assert!(!compute(&mut solver, &zero).restarted, "{case}");
        }
    }

    #[test]
    fn a_dimension_of_the_matrix_that_stops_too_early_causes_a_restart_in_all_scalars() {
        in_all_scalars!(a_dimension_of_the_matrix_that_stops_too_early_causes_a_restart);
    }

    /// Samples of full rank run through all the steps allowed: five more than
    /// the maximum number of terms. That limit alone is no reason to restart,
    /// a dimension of the matrix that it reaches is.
    fn the_limit_on_the_steps_causes_no_restart_below_the_dimensions<T: TestScalar>() {
        // Eight rows, and eight columns.
        for window_len in [8, 25] {
            for (max_terms, lanczos_rank, restarted) in [(2, 7, false), (3, 8, true), (8, 8, true)]
            {
                let case = format!("{}: window {window_len}, {max_terms} terms", T::TAG);
                let mut solver = subspace::<T>(32, window_len, max_terms);

                let found = compute(&mut solver, &noise::<T>(32));

                assert_eq!(found.restarted, restarted, "{case}");
                assert_eq!(found.lanczos_rank, lanczos_rank, "{case}");
                assert_eq!(found.capped, max_terms < lanczos_rank, "{case}");
                assert_eq!(found.basis.ncols(), max_terms, "{case}");
            }
        }
    }

    #[test]
    fn the_limit_on_the_steps_causes_no_restart_below_the_dimensions_in_all_scalars() {
        in_all_scalars!(the_limit_on_the_steps_causes_no_restart_below_the_dimensions);
    }

    /// Constant samples whose number is the FFT length: the second left
    /// Lanczos vector breaks down (ADR 0006). With more steps left, and with
    /// two rows, the right vectors span the row space and there is no
    /// restart. With two columns they span every vector, and the restart
    /// stops on a breakdown itself, after one step.
    fn a_breakdown_causes_a_restart_with_as_many_steps_as_columns_only<T: TestScalar>() {
        let samples = vec![T::from_parts(1.0, 0.0); 16];
        for (window_len, lanczos_rank, restarted) in
            [(8, 2, false), (4, 2, false), (2, 2, false), (15, 1, true)]
        {
            let case = format!("{}: window {window_len}", T::TAG);
            let mut solver = subspace::<T>(16, window_len, 2);

            let found = compute(&mut solver, &samples);

            assert_eq!(found.restarted, restarted, "{case}");
            assert_eq!(found.lanczos_rank, lanczos_rank, "{case}");
            if !restarted {
                // The premise: the last left vector broke down.
                let last = solver.lanczos.alpha()[lanczos_rank - 1];
                assert_eq!(T::real_to_f64(last), 0.0, "{case}");
            }
            // The row space is that of the vector of ones.
            let cols = 17 - window_len;
            let ones = Mat::from_fn(cols, 1, |_, _| C64::new(1.0 / (cols as f64).sqrt(), 0.0));
            let distance = distance_outside(&ones, &found.basis);
            assert!(distance <= tolerance::<T>(), "{case}: {distance:e}");
        }
    }

    #[test]
    fn a_breakdown_causes_a_restart_with_as_many_steps_as_columns_only_in_all_scalars() {
        in_all_scalars!(a_breakdown_causes_a_restart_with_as_many_steps_as_columns_only);
    }

    /// The basis spans the row space of the Hankel matrix, as a dense
    /// singular value decomposition finds it. A bidiagonalization that was
    /// not restarted has one vector more, for the part of the starting vector
    /// outside that space.
    fn the_basis_spans_the_row_space_of_the_hankel_matrix<T: TestScalar>() {
        for (n, window_len, max_terms, restarted) in FOUR_TERM_SHAPES {
            let case = format!("{}: ({n}, {window_len}, {max_terms})", T::TAG);
            let samples = four_terms::<T>(n);
            let (values, row_space) = dense_svd(&samples, window_len, 4);
            // The premise: the rank four, beyond doubt.
            assert!(values[3] > 0.05 * values[0], "{case}: {values:?}");
            let mut solver = subspace::<T>(n, window_len, max_terms);

            let found = compute(&mut solver, &samples);

            let distance = distance_outside(&row_space, &found.basis);
            assert!(distance <= tolerance::<T>(), "{case}: {distance:e}");
            assert_eq!(found.basis.ncols(), if restarted { 4 } else { 5 }, "{case}");
            if restarted {
                let distance = distance_outside(&found.basis, &row_space);
                assert!(distance <= tolerance::<T>(), "{case}: {distance:e}");
            }
        }
    }

    #[test]
    fn the_basis_spans_the_row_space_of_the_hankel_matrix_in_all_scalars() {
        in_all_scalars!(the_basis_spans_the_row_space_of_the_hankel_matrix);
    }

    /// Four terms and noise far below them, with four terms allowed: the
    /// truncated basis is that of the four dominant right singular vectors.
    /// The distance is far below the ratio of the singular values on both
    /// sides of the gap, the size of what the noise does to these vectors.
    fn a_truncated_basis_is_close_to_the_dominant_singular_vectors<T: TestScalar>() {
        for size in [1.0e-1, 3.0e-2] {
            for (n, window_len) in [(64, 32), (100, 20), (64, 50)] {
                let case = format!("{}: ({n}, {window_len}), noise {size}", T::TAG);
                let samples = noisy_four_terms::<T>(n, size);
                let (values, dominant) = dense_svd(&samples, window_len, 4);
                let gap = values[4] / values[3];
                assert!(gap < size, "{case}: {gap:e}");
                let mut solver = subspace::<T>(n, window_len, 4);

                let found = compute(&mut solver, &samples);

                assert!(found.capped && !found.restarted, "{case}");
                assert_eq!(found.basis.ncols(), 4, "{case}");
                let distance = distance_outside(&dominant, &found.basis);
                assert!(distance <= 1.0e-2 * gap, "{case}: {distance:e} of {gap:e}");
            }
        }
    }

    #[test]
    fn a_truncated_basis_is_close_to_the_dominant_singular_vectors_in_all_scalars() {
        in_all_scalars!(a_truncated_basis_is_close_to_the_dominant_singular_vectors);
    }

    /// The basis is orthonormal: that of a bidiagonalization as it is,
    /// restarted, truncated, and both.
    fn the_basis_is_orthonormal<T: TestScalar>() {
        for (samples, window_len, max_terms, restarted, capped) in [
            (four_terms::<T>(32), 16, 8, false, false),
            (four_terms::<T>(32), 4, 4, true, false),
            (noisy_four_terms::<T>(64, 3.0e-2), 32, 4, false, true),
            (noise::<T>(32), 8, 4, true, true),
            (noise::<T>(32), 25, 4, true, true),
        ] {
            let case = format!("{}: window {window_len}, {max_terms} terms", T::TAG);
            let mut solver = subspace::<T>(samples.len(), window_len, max_terms);

            let found = compute(&mut solver, &samples);

            assert_eq!(
                (found.restarted, found.capped),
                (restarted, capped),
                "{case}"
            );
            let gram = found.basis.adjoint() * &found.basis;
            for j in 0..gram.ncols() {
                for i in 0..gram.nrows() {
                    let identity = if i == j { 1.0 } else { 0.0 };
                    let defect = (gram[(i, j)] - identity).norm();
                    assert!(defect <= 20.0 * T::EPSILON, "{case}: {defect:e}");
                }
            }
        }
    }

    #[test]
    fn the_basis_is_orthonormal_in_all_scalars() {
        in_all_scalars!(the_basis_is_orthonormal);
    }

    /// The basis has no columns when the Hankel matrix maps the starting
    /// vector to zero: for samples that are all zero, and for constant ones
    /// with a vector whose entries sum to zero, where the products are exact
    /// because the number of samples is the FFT length.
    fn a_starting_vector_mapped_to_zero_gives_a_basis_without_columns<T: TestScalar>() {
        let (n, cols) = (64, 33);
        let [zero, one, minus_one] = [0.0, 1.0, -1.0].map(|x| T::from_parts(x, 0.0));
        let mut sums_to_zero = vec![zero; cols];
        sums_to_zero[..2].copy_from_slice(&[one, minus_one]);
        for (value, start_vector) in [(zero, None), (one, Some(&sums_to_zero))] {
            let mut solver = subspace::<T>(n, 32, 6);
            if let Some(vector) = start_vector {
                solver.set_start_vector(vector).unwrap();
            }

            let found = compute(&mut solver, &vec![value; n]);

            let shape = (found.basis.nrows(), found.basis.ncols());
            assert_eq!(shape, (cols, 0), "{}", T::TAG);
            assert!(!found.capped && !found.restarted, "{}", T::TAG);

            // The storage is usable after it.
            assert_eq!(compute(&mut solver, &four_terms::<T>(n)).basis.ncols(), 5);
        }
    }

    #[test]
    fn a_starting_vector_mapped_to_zero_gives_a_basis_without_columns_in_all_scalars() {
        in_all_scalars!(a_starting_vector_mapped_to_zero_gives_a_basis_without_columns);
    }

    /// A repeated computation allocates nothing: restarted, truncated, both,
    /// or neither.
    fn a_repeated_computation_allocates_nothing<T: TestScalar>() {
        let eps = T::real_from_f64(accuracy::<T>());
        for (samples, window_len, max_terms) in [
            (four_terms::<T>(32), 16, 8),
            (four_terms::<T>(32), 4, 4),
            (noisy_four_terms::<T>(64, 3.0e-2), 32, 4),
            (noise::<T>(32), 8, 4),
        ] {
            let mut solver = subspace::<T>(samples.len(), window_len, max_terms);
            let mut run = || {
                std::hint::black_box(solver.compute(&samples, eps).unwrap());
            };
            run();

            let allocations = allocations::count(run);

            assert_eq!(allocations, 0, "{}: window {window_len}", T::TAG);
        }
    }

    #[test]
    fn a_repeated_computation_allocates_nothing_in_all_scalars() {
        in_all_scalars!(a_repeated_computation_allocates_nothing);
    }

    fn the_default_starting_vector_is_uniform_and_fixed<T: Scalar>() {
        let n = 4096;
        let vector = default_start_vector::<T>(n);

        assert_eq!(vector, default_start_vector::<T>(n));
        // A shorter vector is the head of a longer one.
        assert_eq!(default_start_vector::<T>(10), vector[..10]);
        let one = Real::<T>::one();
        let components: Vec<Real<T>> = if T::IS_REAL {
            vector.iter().map(|x| x.real()).collect()
        } else {
            vector.iter().flat_map(|x| [x.real(), x.imag()]).collect()
        };
        assert!(components.iter().all(|&x| -one <= x && x < one));
        // Mean about 0, mean square about 1/3: within five standard errors.
        let count = components.len() as f64;
        let widen = |x: Real<T>| <f64 as NumCast>::from(x).unwrap();
        let mean = components.iter().map(|&x| widen(x)).sum::<f64>() / count;
        let mean_square = components.iter().map(|&x| widen(x).powi(2)).sum::<f64>() / count;
        assert!(mean.abs() < 5.0 * (1.0 / 3.0 / count).sqrt(), "{mean}");
        assert!(
            (mean_square - 1.0 / 3.0).abs() < 5.0 * (4.0 / 45.0 / count).sqrt(),
            "{mean_square}"
        );
        if !T::IS_REAL {
            // The real and the imaginary parts are drawn apart.
            assert!(vector.iter().all(|x| x.real() != x.imag()));
        }
    }

    #[test]
    fn the_default_starting_vector_is_uniform_and_fixed_in_all_scalars() {
        the_default_starting_vector_is_uniform_and_fixed::<f32>();
        the_default_starting_vector_is_uniform_and_fixed::<Complex<f32>>();
        the_default_starting_vector_is_uniform_and_fixed::<f64>();
        the_default_starting_vector_is_uniform_and_fixed::<Complex<f64>>();
    }

    /// A long starting vector, too, has norm one up to a few rounding errors.
    fn a_long_starting_vector_is_scaled_to_norm_one<T: TestScalar>() {
        let mut vector = default_start_vector::<T>(1 << 17);

        assert!(normalize(&mut vector));

        let defect = unit_norm_defect(&vector);
        assert!(defect <= 8.0, "{}: {defect:.1} eps", T::TAG);
    }

    #[test]
    fn a_long_starting_vector_is_scaled_to_norm_one_in_all_scalars() {
        a_long_starting_vector_is_scaled_to_norm_one::<f32>();
        a_long_starting_vector_is_scaled_to_norm_one::<Complex<f32>>();
        a_long_starting_vector_is_scaled_to_norm_one::<f64>();
        a_long_starting_vector_is_scaled_to_norm_one::<Complex<f64>>();
    }

    /// The generator is SplitMix64: the first outputs for the seed 0 are
    /// those of `splitmix64.c` by Vigna, the published source of the
    /// generator.
    #[test]
    fn the_generator_is_splitmix64() {
        let mut generator = SplitMix64(0);

        assert_eq!(generator.next(), 0xe220_a839_7b1d_cdaf);
        assert_eq!(generator.next(), 0x6e78_9e6a_a1b9_65f4);
        assert_eq!(generator.next(), 0x06c4_5d18_8009_454f);
    }

    /// The estimate against the bytes held after a computation that truncates
    /// the Lanczos subspace: not below them but for buffers of a lower order.
    /// The FFTs count for more than they need, up to a factor of about two in
    /// the sum when there are few terms.
    fn the_storage_is_close_to_what_is_held<T: TestScalar>() {
        for (n_samples, max_terms) in [(1000, 100), (1000, 300), (4096, 30), (10_000, 1)] {
            let dimensions = Dimensions::new(n_samples, n_samples / 2, max_terms).unwrap();
            let samples: Vec<T> = noise(n_samples);

            let run = || {
                let mut kernel = SignalSubspace::<T>::new(&dimensions);
                let eps = T::real_from_f64(1e-4);
                assert!(kernel.compute(&samples, eps).unwrap().capped);
                kernel
            };
            let counted = SignalSubspace::<T>::storage(&dimensions);
            let label = format!("{}, {n_samples}, {max_terms}", T::TAG);
            assert_storage_is_close(&label, counted, 0.95..2.5, run);
        }
    }

    #[test]
    fn the_storage_is_close_to_what_is_held_in_all_scalars() {
        in_all_scalars!(the_storage_is_close_to_what_is_held);
    }

    /// A truncation of a Lanczos subspace a little larger than that of the
    /// computation before leaves its buffers with no more than they need.
    fn the_buffers_of_the_truncation_grow_to_the_size_needed<T: TestScalar>() {
        let (n_samples, max_terms) = (64, 3);
        let dimensions = Dimensions::new(n_samples, n_samples / 2, max_terms).unwrap();
        let mut kernel = SignalSubspace::<T>::new(&dimensions);
        let eps = T::real_from_f64(accuracy::<T>());

        let first = kernel.compute(&four_terms::<T>(n_samples), eps).unwrap();
        assert!(first.capped);
        let first = first.lanczos_rank;
        let second = kernel.compute(&noise::<T>(n_samples), eps).unwrap();
        let second = second.lanczos_rank;

        assert!(first < second && second < 2 * first, "{first}, {second}");
        let truncation = &kernel.truncation;
        assert_eq!(truncation.v_dominant.capacity(), second * max_terms);
        assert_eq!(truncation.bidiagonal.capacity(), second * second);
    }

    #[test]
    fn the_buffers_of_the_truncation_grow_to_the_size_needed_in_all_scalars() {
        in_all_scalars!(the_buffers_of_the_truncation_grow_to_the_size_needed);
    }
}
