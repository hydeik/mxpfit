//! What comes before the Prony roots of a fit, and the roots themselves: the
//! sampling grid, the dimensions, the checks of the input, and the Prony roots
//! from a basis of the signal subspace. The roots are eigenvalues, which the
//! [dense decompositions](crate::dense_decomposition) compute. What follows
//! from the roots, the weights and the exponential sum, is the
//! [root fit](crate::root_fit).
//!
//! Port of the common part of `fast_esprit.hpp` and `esprit.hpp` and of
//! `prony_like_method_common.hpp`.

use faer::MatRef;
use num_traits::{Float, One, Zero};

use crate::dense_decomposition::EigenvalueWorkspace;
use crate::error::{Error, Parameter, Stage};
use crate::pairwise::inner_product;
use crate::scalar::{Field, Real, Scalar};
use crate::scratch::refill;
use crate::storage::Storage;

/// The complex scalar over the real type of `T`, as a scalar of the crate:
/// `Complex<Real<T>>`.
pub(crate) type ComplexOf<T> = <T as Field>::Complex;

/// When a Prony root is zero, the spectral matrix counts as not existing if
/// $1 - \\| \nu \\|^2$, with $\nu^{\ast}$ the last row of the basis, is at most
/// this many times the machine epsilon. In 5800 fits of short samples with
/// such a root, in all four scalars, that number was at most 52 or more than
/// `1e5` (measured for issue #95).
const NO_SPECTRAL_MATRIX_FACTOR: f64 = 1000.0;

/// The uniform sampling grid $x_k = x_0 + k \\, \delta$, $k = 0, 1, \dots$,
/// of the samples of a fit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Grid<R> {
    /// The first point $x_0$ of the grid; finite.
    pub x0: R,
    /// The spacing $\delta$ of the grid; positive and finite.
    pub delta: R,
}

/// The dimensions of a fit: the number of samples and the shape of the
/// Hankel matrix they fill.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Dimensions {
    pub(crate) n_samples: usize,
    /// Rows of the Hankel matrix: the window length.
    pub(crate) rows: usize,
    /// Columns of the Hankel matrix: `n_samples - rows + 1`.
    pub(crate) cols: usize,
    pub(crate) max_terms: usize,
}

impl Dimensions {
    /// The dimensions, unless they violate
    /// `1 <= max_terms <= min(window_len, n_samples - window_len + 1)`.
    pub(crate) fn new(
        n_samples: usize,
        window_len: usize,
        max_terms: usize,
    ) -> Result<Self, Error> {
        let invalid = Error::InvalidDimensions {
            n_samples,
            window_len,
            max_terms,
        };
        // A window of no rows first: `n_samples - window_len + 1` overflows
        // for it when `n_samples` is `usize::MAX`.
        if window_len < 1 || window_len > n_samples {
            return Err(invalid);
        }
        let cols = n_samples - window_len + 1;
        if max_terms < 1 || max_terms > window_len || max_terms > cols {
            return Err(invalid);
        }
        Ok(Self {
            n_samples,
            rows: window_len,
            cols,
            max_terms,
        })
    }
}

/// The checks of a fit that do not look at the samples: their number, `eps`
/// and the grid.
pub(crate) fn check_parameters<R: Float>(
    n_samples: usize,
    found: usize,
    grid: Grid<R>,
    eps: R,
) -> Result<(), Error> {
    if found != n_samples {
        return Err(Error::LengthMismatch {
            expected: n_samples,
            found,
        });
    }
    let positive_finite = |x: R| x > R::zero() && x.is_finite();
    if !positive_finite(eps) {
        return Err(Error::InvalidParameter(Parameter::Eps));
    }
    if !positive_finite(grid.delta) {
        return Err(Error::InvalidParameter(Parameter::Delta));
    }
    if !grid.x0.is_finite() {
        return Err(Error::InvalidParameter(Parameter::X0));
    }
    Ok(())
}

/// Rejects a value that is NaN or infinite, with the index of the first.
pub(crate) fn check_finite<T: Scalar>(values: &[T]) -> Result<(), Error> {
    match values.iter().position(|value| !value.is_finite()) {
        Some(index) => Err(Error::NonFinite { index }),
        None => Ok(()),
    }
}

/// The scalar `value` in the complex type.
pub(crate) fn to_complex<T: Scalar>(value: T) -> ComplexOf<T> {
    <ComplexOf<T> as Field>::from_re_im(value.real(), value.imag())
}

/// The storage of the computation of the Prony roots, kept by a solver
/// between its fits; the buffers grow to the size the largest fit so far
/// needed.
#[derive(Debug)]
pub(crate) struct PronyRoots<T: Scalar> {
    /// The spectral matrix, column-major.
    spectral: Vec<T>,
    nu: Vec<T>,
    phi: Vec<T>,
    eigenvalues: EigenvalueWorkspace<T>,
    /// The Prony roots of the last computation.
    roots: Vec<ComplexOf<T>>,
}

impl<T: Scalar> PronyRoots<T> {
    /// Empty storage; nothing is allocated.
    pub(crate) fn new() -> Self {
        Self {
            spectral: Vec::new(),
            nu: Vec::new(),
            phi: Vec::new(),
            eigenvalues: EigenvalueWorkspace::new(),
            roots: Vec::new(),
        }
    }

    /// The large buffers for at most `max_terms` roots: the spectral matrix and
    /// those of its eigenvalue solve. Nothing is allocated.
    pub(crate) fn storage(max_terms: usize) -> Storage {
        EigenvalueWorkspace::<T>::storage(max_terms).matrices::<T>(1, max_terms, max_terms)
    }

    /// Computes the Prony roots that belong to the signal subspace spanned
    /// by the orthonormal columns of `basis`: a basis of the dominant right
    /// singular subspace of the Hankel matrix. There are as many roots as
    /// columns, as they are computed: one can be zero.
    ///
    /// With $W_0$ the basis without its last row, $W_1$ the basis without
    /// its first row and $\nu^{\ast}$ its last row, the roots are the
    /// eigenvalues of the spectral matrix
    ///
    /// $$ G = W_0^{+} W_1 = W_0^{\ast} W_1
    ///      + \frac{\nu \\, (G_0^{\ast} \nu)^{\ast}}{1 - \\| \nu \\|^2},
    ///    \qquad G_0 = W_0^{\ast} W_1, $$
    ///
    /// which needs no pseudo-inverse because $W_0^{\ast} W_0 = I - \nu \nu^{\ast}$.
    /// For a complex scalar the eigenvalues are conjugated: the Hankel matrix
    /// factors as $V(z) \\, \mathrm{diag}(w) \\, V(z)^{T}$, with a transpose,
    /// so the columns of the basis span the powers of the conjugated roots.
    ///
    /// The inner products of $G_0$ are pairwise sums: a root on the unit
    /// circle that is off by $d$ has its phase off by $N d$ at the end of
    /// the $N$ samples.
    ///
    /// A basis without columns has no roots.
    ///
    /// # Panics
    ///
    /// If the columns of `basis` are not contiguous.
    ///
    /// # Errors
    ///
    /// - [`Error::NumericalBreakdown`] at the stage [`Stage::PronyRoots`]
    ///   when the spectral matrix or a root is not finite, or when it has a
    ///   root that is zero and $1 - \\| \nu \\|^2$ is a rounding error;
    /// - [`Error::NoConvergence`] at that stage when the eigenvalue solve
    ///   fails.
    pub(crate) fn compute(&mut self, basis: MatRef<'_, T>) -> Result<&[ComplexOf<T>], Error> {
        let (nc, nterms) = (basis.nrows(), basis.ncols());
        let zero = T::zero_impl();
        let Self {
            spectral,
            nu,
            phi,
            eigenvalues,
            roots,
        } = self;
        roots.clear();
        if nc == 0 || nterms == 0 {
            return Ok(roots);
        }

        // G <- W0^H W1
        refill(spectral, nterms * nterms, zero);
        let at = |i: usize, j: usize| i + j * nterms;
        let column = |j: usize| {
            let column = basis.col(j).try_as_col_major();
            column.expect("the columns are contiguous").as_slice()
        };
        for j in 0..nterms {
            for i in 0..nterms {
                spectral[at(i, j)] = inner_product(&column(i)[..nc - 1], &column(j)[1..]);
            }
        }
        // nu: the adjoint of the last row of the basis.
        nu.clear();
        nu.extend((0..nterms).map(|j| basis[(nc - 1, j)].conj()));
        // phi <- G^H nu
        phi.clear();
        phi.extend((0..nterms).map(|i| {
            let mut s = zero;
            for (j, &nu_j) in nu.iter().enumerate() {
                s += spectral[at(j, i)].conj() * nu_j;
            }
            s
        }));
        let mut nu_norm2 = Real::<T>::zero();
        for &value in nu.iter() {
            nu_norm2 += value.abs2();
        }
        let scale = Real::<T>::one() / (Real::<T>::one() - nu_norm2);
        // G <- G + scale nu phi^H
        for (j, &phi_j) in phi.iter().enumerate() {
            for (i, &nu_i) in nu.iter().enumerate() {
                spectral[at(i, j)] += nu_i.mul_real(scale) * phi_j.conj();
            }
        }
        let spectral = MatRef::from_column_major_slice(spectral, nterms, nterms);
        let eigenvalues = eigenvalues.compute(spectral, Stage::PronyRoots)?;

        let conjugate = !T::IS_REAL;
        roots.extend(eigenvalues.iter().map(|z| {
            let im = if conjugate { -z.im } else { z.im };
            <ComplexOf<T> as Field>::from_re_im(z.re, im)
        }));
        // With a last row of norm one the spectral matrix does not exist, but
        // rounding can leave it finite, and zero: that is no root of the
        // samples to replace.
        let no_spectral_matrix = Real::<T>::one() - nu_norm2
            <= real_of::<T>(NO_SPECTRAL_MATRIX_FACTOR) * <Real<T> as Float>::epsilon();
        if no_spectral_matrix && roots.iter().any(|&z| is_below_normal::<T>(z)) {
            return Err(Error::NumericalBreakdown {
                stage: Stage::PronyRoots,
            });
        }
        Ok(roots)
    }
}

/// Whether the Prony root `z` is zero or below the normal numbers.
pub(crate) fn is_below_normal<T: Scalar>(z: ComplexOf<T>) -> bool {
    z.abs() < Real::<T>::min_positive_value()
}

/// The number `value` in the real type of the scalar `T`.
pub(crate) fn real_of<T: Scalar>(value: f64) -> Real<T> {
    <Real<T> as num_traits::NumCast>::from(value).expect("a finite number converts")
}

#[cfg(test)]
mod tests {
    use faer::Mat;

    use super::*;
    use crate::allocations;
    use crate::test_support::{Random, TestScalar, in_all_scalars};

    /// The estimate against the bytes held after a computation, for so many
    /// roots that the vectors are small next to the matrices.
    fn the_storage_is_close_to_what_is_held<T: TestScalar>() {
        for terms in [150, 300] {
            let basis: Mat<T> = Random(162).matrix(terms + 100, terms);
            let basis = basis.qr().compute_thin_Q();

            let run = || {
                let mut kernel = PronyRoots::<T>::new();
                kernel.compute(basis.as_ref()).unwrap();
                kernel
            };
            // The library of the matrix products keeps a buffer of the size of
            // the cache for each thread, from the first large product on.
            drop(run());
            let held = allocations::held_bytes(run);

            let counted = PronyRoots::<T>::storage(terms).bytes().unwrap();
            let ratio = counted as f64 / held as f64;
            eprintln!("{}, {terms}: {ratio:.3}", T::TAG);
            assert!((0.9..1.1).contains(&ratio), "{}, {terms}: {ratio}", T::TAG);
        }
    }

    #[test]
    fn the_storage_is_close_to_what_is_held_in_all_scalars() {
        in_all_scalars!(the_storage_is_close_to_what_is_held);
    }
}
