//! The ESPIRA methods: a fit of samples on a uniform grid by an exponential
//! sum, through a rational approximation of their DFT (ADRs 0011, 0012 and
//! 0013).

use std::fmt;

use num_complex::Complex;
use num_traits::NumCast;

use crate::approximant_weights::SelectionMethod;
use crate::error::Error;
use crate::espira_roots::{EspiraRoots, PencilMethod, RootMethod};
use crate::exponential_sum::ExponentialSum;
use crate::prony::{Grid, check_finite, check_parameters};
use crate::root_fit::{self, RootFit, RootPolicy};
use crate::scalar::{Real, Scalar};
use crate::storage::Storage;
use crate::support_points::SupportPoints;

/// How an [`Espira`] selects the support points, and how it obtains the Prony
/// roots from them.
///
/// Use [`FastI`](Self::FastI) or [`FastII`](Self::FastII). [`I`](Self::I) and
/// [`II`](Self::II) are the plain methods, there as a reference: they solve the
/// same minimization problems with a new singular value decomposition of the
/// whole Loewner matrix for every support point, where the fast variants update
/// a QR factorization. For $N$ samples and $M$ terms the selection costs
/// $O(N M^3)$ operations in the plain variants and $O(N M^2 + M^4)$ in the
/// fast ones. `FastII` also computes the roots faster than `II`, from a smaller
/// matrix; those of `FastI` are computed as in `I`.
///
/// `I` and `II` select the same support points, and so do `FastI` and
/// `FastII`. Those of a fast variant can differ from those of the plain one
/// because of rounding errors, and the sum with them. The roots of `FastII`
/// can differ from those of `II` by rounding errors for the same support points
/// too.
///
/// All variants solve for the weights of the sum in the same way. There is no
/// default, as neither ESPIRA-I nor ESPIRA-II is recommended over the other;
/// [`Espira`] has measurements of all four variants.
///
/// For `f32` samples the fast variants can in rare cases have a larger residual
/// than the plain ones. Convert the samples to `f64` where the accuracy counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum EspiraVariant {
    /// ESPIRA-I, plain: the roots are the poles of the approximant.
    I,
    /// ESPIRA-II, plain: the roots are the eigenvalues of a matrix pencil,
    /// formed by the Loewner matrices of the DFT for the support points.
    ///
    /// The rank of the pencil is cut at the rounding errors, one below the
    /// number of support points, and at the maximum number of terms. It takes
    /// a singular value decomposition of both Loewner matrices beyond the work
    /// of ESPIRA-I.
    II,
    /// The fast variant of ESPIRA-I: the roots are the poles of the
    /// approximant, as with [`I`](Self::I).
    FastI,
    /// The fast variant of ESPIRA-II: the roots are the eigenvalues of the
    /// matrix pencil, as with [`II`](Self::II).
    ///
    /// With three samples or more for each support point a QR factorization
    /// reduces the Loewner matrices to one row more than support points before
    /// the singular value decomposition, which changes the result by rounding
    /// errors only.
    FastII,
}

impl EspiraVariant {
    /// How the support points are selected.
    fn selection_method(self) -> SelectionMethod {
        match self {
            Self::I | Self::II => SelectionMethod::Plain,
            Self::FastI | Self::FastII => SelectionMethod::Fast,
        }
    }

    /// How the Prony roots are obtained from the support points.
    fn root_method(self) -> RootMethod {
        match self {
            Self::I | Self::FastI => RootMethod::Poles,
            Self::II => RootMethod::LoewnerPencil(PencilMethod::Full),
            Self::FastII => RootMethod::LoewnerPencil(PencilMethod::Reduced),
        }
    }
}

/// What the last fit of an [`Espira`] did; see [`Espira::last_fit`].
///
/// For samples that are all zero and with `eps >= 1`, a fit selects no support
/// point, is not capped and returns the empty sum. Its approximant error and
/// its residual are then equal: 0 for samples that are all zero, and 1 for
/// others.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct EspiraFitInfo {
    /// The number of support points: the DFT frequencies the greedy selection
    /// has chosen. At most `max_terms + 1`, or `max_terms + 2` for real
    /// samples, whose support points come in pairs.
    pub support_points: usize,
    /// The approximant error, which `eps` bounds: the largest modulus of the
    /// difference between the DFT values of the samples and the approximant,
    /// relative to the largest modulus of a DFT value. For real samples it is
    /// that of the approximant taken in the last step, of the two computed.
    ///
    /// It is infinite when the approximant has a pole at a DFT frequency that
    /// is no support point, which only a selection that is
    /// [`capped`](Self::capped) can end with.
    pub approximant_error: f64,
    /// `true` when the selection ended without reaching the accuracy `eps`,
    /// after `eps` was raised to 100 times the machine epsilon: the maximum
    /// number of terms left no room for another support point.
    ///
    /// With `n_samples = 2 max_terms + 2` real samples a selection can reach
    /// `eps` for any samples, also for noise. The [`residual`](Self::residual)
    /// then tells a fit from a miss, and this field does not.
    pub capped: bool,
    /// The number of negative real Prony roots of real samples in the sum
    /// returned, each split into two terms with conjugate exponents. Zero for
    /// a complex scalar.
    ///
    /// The maximum number of terms bounds the Prony roots, and a split root
    /// counts once: the sum has at most `max_terms + split_roots` terms. The
    /// two terms of a split root oscillate between the points of the grid.
    pub split_roots: usize,
    /// The residual of the sum returned: the largest modulus of the
    /// difference between the samples and the sum on the grid, relative to
    /// the largest modulus of a sample.
    ///
    /// - It is 0 for samples that are all zero.
    /// - It is 1 for the empty sum of samples that are not, as with
    ///   `eps >= 1`, or when every Prony root was dropped.
    /// - It is `f64::INFINITY` when it is not finite: the exponents and
    ///   weights of the sum are finite, and its values overflow on the grid.
    ///
    /// The solver does not act on it: a fit that misses the samples is an
    /// `Ok`. It is computed in the scalar of the fit, as
    /// [`FastEspritFitInfo::residual`](crate::FastEspritFitInfo::residual),
    /// and carries rounding errors itself.
    pub residual: f64,
}

/// The ESPIRA methods for a fixed number of samples, next to the recommended
/// solver [`FastEsprit`](crate::FastEsprit).
///
/// The solver fits samples $f_k = f(x_0 + k \\, \delta)$, $k = 0, \dots, N - 1$,
/// by an exponential sum
///
/// $$ f(x) \approx \sum_{j=1}^{M} w_j \\, e^{-a_j x} $$
///
/// with at most `max_terms` Prony roots $z_j = e^{-a_j \delta}$. For samples
/// that are such a sum the DFT values
/// $F_k = \sum_l f_l \\, e^{-2 \pi i k l / N}$ are the values of a rational
/// function with the poles $z_j$ at the roots of unity. The method therefore
/// approximates the DFT by a rational function, the approximant, with the
/// greedy algorithm AAA: it takes the DFT value of the samples at the support
/// points, and the next support point is the DFT frequency where it is off
/// the most, until it is within `eps` everywhere. The [`EspiraVariant`] says
/// how the support points are selected and how the Prony roots follow from
/// them. The weights are the least-squares solution of the Vandermonde system
/// in the roots.
///
/// # When to use it
///
/// Use [`FastEsprit`](crate::FastEsprit), unless the ESPIRA method itself is
/// wanted, for example to compare with the literature or with another solver.
///
/// Then use the variant [`FastI`](EspiraVariant::FastI) or
/// [`FastII`](EspiraVariant::FastII). The variants [`I`](EspiraVariant::I) and
/// [`II`](EspiraVariant::II) are the plain reference. They compute a new
/// singular value decomposition for every support point, $O(N M^3)$ operations
/// for $M$ terms. The fast variants solve the same minimization problems by a
/// QR factorization that is updated from step to step, in $O(N M^2 + M^4)$
/// operations. `FastII` also reduces the matrix pencil of the roots by a QR
/// factorization before its singular value decomposition.
///
/// The support points of a fast variant can differ from those of the plain one
/// because of rounding errors, and with them the terms and the residual of the
/// fit. They are the same only between `I` and `II`, and between `FastI` and
/// `FastII`. The reduced pencil of `FastII` gives other rounding errors than the
/// full one of `II`, which can change the fit as well. For `f32` samples see
/// [below](#accuracy-in-single-precision).
///
/// # Measurements
///
/// The tables are the output of `cargo run --release --example espira`,
/// measured on arm64 (Apple M4 Pro, macOS 27.3.1, Rust 1.101, the release
/// profile, one thread), in double precision. The solvers `I`, `FastI`, `II`
/// and `FastII` are the variants of `Espira`.
/// [`FastEsprit`](crate::FastEsprit) has the window length $N / 2$. The times
/// are those of [`fit`](Self::fit) alone and depend on the machine.
///
/// Some of the other numbers depend on rounding errors, and so on the
/// platform. With every sample moved by one unit in the last place, 40 times,
/// `I` and `FastI` took 50 to 53 terms and `II` and `FastII` 48 to 50 for the
/// last function in the first table, and the residual changed by about three
/// orders of magnitude for `I` and `FastI` and two for `II` and `FastII`. In
/// the second table `II` needed 45 to 48 terms and `FastII` 46 to 48 for the
/// residual `1e-8` of that function, and some entries for `1e-12` changed
/// between "-" and a number.
///
/// Samples without noise, `eps = 1e-10`:
///
/// | $f(x)$ | $N$ | solver | terms | residual | approximant error | time (ms) |
/// |---|---|---|---|---|---|---|
/// | $1 / (1 + x)$ | 120 | `FastEsprit` | 5 | 1.8e-10 | - | 0.013 |
/// | $1 / (1 + x)$ | 120 | `I` | 5 | 5.6e-10 | 3.8e-11 | 0.035 |
/// | $1 / (1 + x)$ | 120 | `FastI` | 5 | 5.6e-10 | 3.8e-11 | 0.027 |
/// | $1 / (1 + x)$ | 120 | `II` | 5 | 4.7e-10 | 3.8e-11 | 0.047 |
/// | $1 / (1 + x)$ | 120 | `FastII` | 5 | 4.7e-10 | 3.8e-11 | 0.033 |
/// | $J_0(100 \pi x)$ | 1030 | `FastEsprit` | 25 | 7.9e-11 | - | 0.540 |
/// | $J_0(100 \pi x)$ | 1030 | `I` | 27 | 2.3e-10 | 2.6e-11 | 4.532 |
/// | $J_0(100 \pi x)$ | 1030 | `FastI` | 27 | 2.3e-10 | 2.6e-11 | 1.765 |
/// | $J_0(100 \pi x)$ | 1030 | `II` | 27 | 4.5e-11 | 2.6e-11 | 5.600 |
/// | $J_0(100 \pi x)$ | 1030 | `FastII` | 27 | 4.5e-11 | 2.6e-11 | 2.151 |
/// | $\sin(x) / x$ | 1024 | `FastEsprit` | 19 | 1.1e-10 | - | 0.277 |
/// | $\sin(x) / x$ | 1024 | `I` | 19 | 4.1e-11 | 3.3e-11 | 2.063 |
/// | $\sin(x) / x$ | 1024 | `FastI` | 19 | 4.1e-11 | 3.3e-11 | 1.021 |
/// | $\sin(x) / x$ | 1024 | `II` | 19 | 6.6e-11 | 3.3e-11 | 2.587 |
/// | $\sin(x) / x$ | 1024 | `FastII` | 19 | 6.6e-11 | 3.3e-11 | 1.209 |
/// | $x^2 e^{-x^2/2}$ | 256 | `FastEsprit` | 13 | 4.7e-10 | - | 0.051 |
/// | $x^2 e^{-x^2/2}$ | 256 | `I` | 13 | 5.5e-11 | 4.5e-11 | 0.310 |
/// | $x^2 e^{-x^2/2}$ | 256 | `FastI` | 13 | 5.5e-11 | 4.5e-11 | 0.191 |
/// | $x^2 e^{-x^2/2}$ | 256 | `II` | 13 | 5.6e-11 | 4.5e-11 | 0.393 |
/// | $x^2 e^{-x^2/2}$ | 256 | `FastII` | 13 | 5.7e-11 | 4.5e-11 | 0.233 |
/// | $H_0^{(1)}(1 + x)$ | 1024 | `FastEsprit` | 14 | 2.2e-10 | - | 0.374 |
/// | $H_0^{(1)}(1 + x)$ | 1024 | `I` | 13 | 8.7e-10 | 5.9e-11 | 1.780 |
/// | $H_0^{(1)}(1 + x)$ | 1024 | `FastI` | 13 | 8.7e-10 | 5.9e-11 | 0.761 |
/// | $H_0^{(1)}(1 + x)$ | 1024 | `II` | 13 | 1.0e-9 | 5.9e-11 | 2.519 |
/// | $H_0^{(1)}(1 + x)$ | 1024 | `FastII` | 13 | 1.0e-9 | 5.9e-11 | 1.047 |
/// | $e^{-(x - 4)^2/2 + 1.3 i x}$ | 256 | `FastEsprit` | 18 | 1.4e-10 | - | 0.147 |
/// | $e^{-(x - 4)^2/2 + 1.3 i x}$ | 256 | `I` | 18 | 1.9e-10 | 1.4e-11 | 0.966 |
/// | $e^{-(x - 4)^2/2 + 1.3 i x}$ | 256 | `FastI` | 18 | 1.9e-10 | 1.4e-11 | 0.502 |
/// | $e^{-(x - 4)^2/2 + 1.3 i x}$ | 256 | `II` | 18 | 7.9e-11 | 1.4e-11 | 1.310 |
/// | $e^{-(x - 4)^2/2 + 1.3 i x}$ | 256 | `FastII` | 18 | 7.9e-11 | 1.4e-11 | 0.677 |
/// | $\sin(101 \pi x) / (101 \sin(\pi x))$ | 2000 | `FastEsprit` | 41 | 1.9e-9 | - | 1.619 |
/// | $\sin(101 \pi x) / (101 \sin(\pi x))$ | 2000 | `I` | 50 | 9.3e-11 | 8.2e-12 | 36.645 |
/// | $\sin(101 \pi x) / (101 \sin(\pi x))$ | 2000 | `FastI` | 50 | 9.2e-11 | 8.2e-12 | 12.240 |
/// | $\sin(101 \pi x) / (101 \sin(\pi x))$ | 2000 | `II` | 50 | 5.9e-12 | 8.2e-12 | 41.737 |
/// | $\sin(101 \pi x) / (101 \sin(\pi x))$ | 2000 | `FastII` | 50 | 2.8e-12 | 8.2e-12 | 14.425 |
///
/// The smallest `max_terms` with a residual of at most `r`, `eps = 1e-17`:
///
/// | $f(x)$ | `r` | `FastEsprit` | `I` | `FastI` | `II` | `FastII` |
/// |---|---|---|---|---|---|---|
/// | $1 / (1 + x)$ | 1e-4 | 3 | 3 | 3 | 3 | 3 |
/// | $1 / (1 + x)$ | 1e-8 | 5 | 5 | 5 | 5 | 5 |
/// | $1 / (1 + x)$ | 1e-12 | 7 | 7 | 7 | 7 | 7 |
/// | $J_0(100 \pi x)$ | 1e-4 | 12 | 14 | 14 | 14 | 14 |
/// | $J_0(100 \pi x)$ | 1e-8 | 21 | 23 | 23 | 23 | 23 |
/// | $J_0(100 \pi x)$ | 1e-12 | 29 | 29 | 29 | 30 | 30 |
/// | $\sin(x) / x$ | 1e-4 | 9 | 11 | 11 | 11 | 11 |
/// | $\sin(x) / x$ | 1e-8 | 15 | 17 | 17 | 16 | 16 |
/// | $\sin(x) / x$ | 1e-12 | 21 | 21 | 21 | - | 21 |
/// | $x^2 e^{-x^2/2}$ | 1e-4 | 7 | 7 | 7 | 7 | 7 |
/// | $x^2 e^{-x^2/2}$ | 1e-8 | 11 | 12 | 12 | 11 | 11 |
/// | $x^2 e^{-x^2/2}$ | 1e-12 | 15 | - | - | 15 | 15 |
/// | $H_0^{(1)}(1 + x)$ | 1e-4 | 6 | 7 | 7 | 6 | 6 |
/// | $H_0^{(1)}(1 + x)$ | 1e-8 | 12 | 12 | 12 | 12 | 12 |
/// | $H_0^{(1)}(1 + x)$ | 1e-12 | 17 | 18 | 18 | - | 18 |
/// | $e^{-(x - 4)^2/2 + 1.3 i x}$ | 1e-4 | 10 | 11 | 11 | 11 | 11 |
/// | $e^{-(x - 4)^2/2 + 1.3 i x}$ | 1e-8 | 15 | 16 | 16 | 16 | 16 |
/// | $e^{-(x - 4)^2/2 + 1.3 i x}$ | 1e-12 | - | 22 | 21 | - | 20 |
/// | $\sin(101 \pi x) / (101 \sin(\pi x))$ | 1e-4 | 39 | 39 | 39 | 40 | 40 |
/// | $\sin(101 \pi x) / (101 \sin(\pi x))$ | 1e-8 | 45 | 46 | 46 | 47 | 47 |
/// | $\sin(101 \pi x) / (101 \sin(\pi x))$ | 1e-12 | - | 52 | 52 | - | - |
///
/// Real samples with normal noise of the standard deviation 1e-3, relative to
/// the largest sample, $N = 1024$, `max_terms = 40`, medians of 20 draws:
///
/// | Prony roots | `eps` | solver | terms | residual | approximant error | error without noise | error of the roots | time (ms) |
/// |---|---|---|---|---|---|---|---|---|
/// | four pairs | 1e-2 | `FastEsprit` | 9 | 3.2e-3 | - | 8.0e-4 | 4.2e-6 | 0.130 |
/// | four pairs | 1e-2 | `I` | 8 | 3.2e-3 | 1.7e-3 | 6.3e-4 | 6.7e-6 | 0.440 |
/// | four pairs | 1e-2 | `FastI` | 8 | 3.2e-3 | 1.7e-3 | 6.3e-4 | 6.7e-6 | 0.252 |
/// | four pairs | 1e-2 | `II` | 8 | 3.2e-3 | 1.7e-3 | 5.2e-4 | 5.1e-6 | 0.586 |
/// | four pairs | 1e-2 | `FastII` | 8 | 3.2e-3 | 1.7e-3 | 5.2e-4 | 5.1e-6 | 0.311 |
/// | four pairs | 1e-5 | `FastEsprit` | 31 | 3.3e-3 | - | 1.9e-3 | 4.2e-6 | 1.219 |
/// | four pairs | 1e-5 | `I` | 40 | 3.3e-3 | 1.6e-3 | 1.6e-3 | 7.1e-6 | 10.998 |
/// | four pairs | 1e-5 | `FastI` | 40 | 3.3e-3 | 1.6e-3 | 1.6e-3 | 7.1e-6 | 3.927 |
/// | four pairs | 1e-5 | `II` | 40.5 | 3.2e-3 | 1.6e-3 | 1.3e-3 | 5.0e-6 | 12.884 |
/// | four pairs | 1e-5 | `FastII` | 40.5 | 3.2e-3 | 1.6e-3 | 1.3e-3 | 5.0e-6 | 4.753 |
/// | one real, two pairs | 1e-2 | `FastEsprit` | 6 | 3.2e-3 | - | 7.7e-4 | 6.4e-5 | 0.079 |
/// | one real, two pairs | 1e-2 | `I` | 5 | 9.1e-3 | 2.6e-3 | 9.0e-3 | 2.5e-3 | 0.214 |
/// | one real, two pairs | 1e-2 | `FastI` | 5 | 9.1e-3 | 2.6e-3 | 9.0e-3 | 2.5e-3 | 0.139 |
/// | one real, two pairs | 1e-2 | `II` | 5 | 6.9e-3 | 2.6e-3 | 6.3e-3 | 1.9e-3 | 0.281 |
/// | one real, two pairs | 1e-2 | `FastII` | 5 | 6.9e-3 | 2.6e-3 | 6.3e-3 | 1.9e-3 | 0.170 |
/// | one real, two pairs | 1e-5 | `FastEsprit` | 31 | 3.2e-3 | - | 1.8e-3 | 7.0e-5 | 1.261 |
/// | one real, two pairs | 1e-5 | `I` | 40 | 3.5e-3 | 1.9e-3 | 2.2e-3 | 6.2e-4 | 11.087 |
/// | one real, two pairs | 1e-5 | `FastI` | 40 | 3.5e-3 | 1.9e-3 | 2.2e-3 | 6.2e-4 | 3.995 |
/// | one real, two pairs | 1e-5 | `II` | 40 | 3.2e-3 | 1.9e-3 | 1.3e-3 | 1.8e-4 | 12.957 |
/// | one real, two pairs | 1e-5 | `FastII` | 40 | 3.2e-3 | 1.9e-3 | 1.3e-3 | 1.8e-4 | 4.857 |
///
/// In the second table `eps` is below the rounding errors, and `Espira` raises
/// it to 100 times the machine epsilon; "-" stands for a residual that no
/// `max_terms` reached, up to 12, 48, 48, 32, 32, 32 and 60 for the seven
/// functions. In the third, "error without noise" is the largest error of the
/// sum on the grid against the samples before the noise was added, relative to
/// the largest of them, and "error of the roots" the largest distance of a
/// Prony root of the signal to the nearest one of the fit. A median can lie
/// halfway between two numbers of terms.
///
/// What they say about the choice of a solver:
///
/// - **Fast and plain variants.** A fast variant has the terms and the errors
///   of the plain one, but for three residuals in the first table, of which
///   only that of `FastII` for the last function differs by more than the last
///   digit, and four entries for `1e-12` in the second, one of `FastI` and three
///   of `FastII`.
/// - **Terms.** For the residuals `1e-4` and `1e-8` all variants need as many
///   terms as `FastEsprit`, or one or two more.
/// - **Small residuals.** No solver reaches `1e-12` for all of the functions.
///   `I`, `FastI` and `FastII` do for six of the seven, `FastEsprit` for five
///   and `II` for three. The advantage of `FastII` over `II` is no accident of
///   the rounding errors: with the 40 moves of the samples above, `FastII`
///   reached `1e-12` in all for the third and the fifth function and in 35 for
///   the sixth, and `II` in two, none and none.
/// - **Noise, four conjugate pairs.** All solvers are on a par: the errors of
///   the roots differ by less than a factor of two.
/// - **Noise, one real root and two pairs.** The variants are worse than
///   `FastEsprit`. At `eps = 1e-2` the errors of the roots are 30 to 40 times
///   larger, and the residual is two to three times larger. At `eps = 1e-5`
///   the errors of the roots are nine (ESPIRA-I) and three times (ESPIRA-II)
///   larger, and the residual is about the same. See
///   [below](#the-terms-of-a-fit) for the part of the support points in this.
/// - **An `eps` below the noise** costs more than 20 surplus terms, in
///   `Espira` and in `FastEsprit` alike.
/// - **Time.** `FastI` is 1.3 to 3.0 times faster than `I`, and `FastII` 1.4 to
///   2.9 times faster than `II`; the gain is the largest for the fits with the
///   most terms. `FastEsprit` is faster still: `FastI` takes 1.8 to 7.6 times
///   as long, and `I` 2.7 to 23 times. `FastII` takes 1.2 to 1.4 times as long
///   as `FastI`, and `II` 1.1 to 1.4 times as long as `I`.
///
/// So `FastEsprit` is the solver to use, and a fast variant where ESPIRA is
/// wanted. Between `FastI` and `FastII` there is no clear choice: `FastI` is
/// faster, `FastII` has the smaller errors in the third table, both reach
/// `1e-12` for six of the functions, and neither has the smaller residual
/// throughout the first table.
///
/// # The accuracy `eps`
///
/// `eps` bounds the approximant error, relative to the largest DFT value
/// ([`EspiraFitInfo::approximant_error`]). It is **not a bound on the
/// residual** of the fit, for which look at [`EspiraFitInfo::residual`]. The
/// largest ratio of the residual to `eps` was measured on the machine
/// [above](#measurements) for the samples $f(x_0 + k \\, \delta)$,
/// $k = 0, \dots, N - 1$, of nine functions, with 20 values of `eps` in every
/// decade, from `1e-4` to `1e-10` in double and from `1e-2` to `1e-4` in single
/// precision:
///
/// | $f(x)$ | $x_0$ | $\delta$ | $N$ | `I`, `f64` | `FastI`, `f64` | `II`, `f64` | `FastII`, `f64` | `I`, `f32` | `FastI`, `f32` | `II`, `f32` | `FastII`, `f32` |
/// |---|---|---|---|---|---|---|---|---|---|---|---|
/// | $\sin(x) / x$ | 0 | 1/16 | 1024 | 8.9 | 8.9 | 4.5 | 4.5 | 2.3 | 5.4 | 0.5 | 0.4 |
/// | $1 / (1 + x)$ | 0 | 1/120 | 120 | 18 | 18 | 7.3 | 7.3 | 2.7 | 14 | 1.5 | 1.4 |
/// | $J_0(100 \pi x)$ | 0 | 1/1030 | 1030 | 13 | 13 | 13 | 13 | 3.7 | 11 | 3.5 | 8.5 |
/// | $x^2 e^{-x^2/2}$ | 0 | 20/256 | 256 | 6.9 | 6.9 | 7.4 | 7.4 | 6.6 | 6.6 | 1.9 | 1.9 |
/// | $e^{-x^2/2}$ | -4 | 12/256 | 256 | 27 | 27 | 78 | 78 | 2.0 | 5.0 | 0.9 | 1.0 |
/// | $e^{-x^2/2} \cos(1.3 x)$ | -4 | 12/256 | 256 | 38 | 38 | 2400 | 2400 | 6.0 | 6.0 | 3.3 | 3.3 |
/// | $e^{-x^2/2 + 1.3 i x}$ | -4 | 12/256 | 256 | 12 | 12 | 6.3 | 6.3 | 10 | 10 | 2.9 | 2.9 |
/// | $H_0^{(1)}(1 + x)$ | 0 | 1/16 | 1024 | 57 | 57 | 46 | 46 | 22 | 22 | 17 | 17 |
/// | $\sin(101 \pi x) / (101 \sin(\pi x))$ | 0 | 1/2000 | 2000 | 1.8 | 1.8 | 1.0 | 1.4 | missed | missed | missed | missed |
///
/// The ratios of the last function depend on rounding errors. With every
/// sample moved by one unit in the last place, 40 times, they were 1.7 to 7.3
/// (`I`), 1.8 to 7.1 (`FastI`), 0.8 to 47 (`II`) and 1.1 to 220 (`FastII`) in
/// double precision, with the medians 3.4, 5.9, 3.9 and 11.
///
/// That function is missed in single precision at `eps = 1e-4`, with a residual
/// of 0.24 (`I`), 0.28 (`FastI`), 0.33 (`II`) and 0.26 (`FastII`). Its samples
/// have a second peak, at the end of the grid, and the terms that make it up
/// grow over the samples by more than the range of `f32`, so that the rule for
/// the growth below drops them. [`FastEsprit`](crate::FastEsprit) misses it in
/// `f32` as well.
///
/// An `eps` below 100 times the machine epsilon of the scalar, `2.2e-14` in
/// double and `1.2e-5` in single precision, is raised to that.
///
/// For samples with noise choose `eps` clearly above the noise, ten times for
/// example, or a small `max_terms`. With an `eps` below the noise the
/// selection runs to the maximum number of terms or close to it, and the fit
/// has surplus roots, which belong to no term of the samples. The solver does
/// not look for them. Real samples with an odd number of real roots are an
/// exception, where an `eps` closer to the noise can be better; see
/// [the terms of a fit](#the-terms-of-a-fit).
///
/// # The terms of a fit
///
/// Every Prony root gives one term, except that each negative real root of
/// real samples is split into two terms with conjugate exponents and half the
/// weight, so that the sum is real on the grid: a sum has at most
/// `2 max_terms` terms.
///
/// A root is kept unless its growth over the samples, $|z|^{N-1}$, exceeds
/// `1 / MIN_POSITIVE` of the scalar, `8.5e37` in single and `4.5e307` in
/// double precision; such a root is dropped without an error. Surplus roots
/// can grow strongly over the samples. The sum therefore serves on the grid
/// only: beyond it, and between its points, it can be far from the function.
///
/// For **real samples** (`f32` and `f64`) the exponents are real or in exact
/// conjugate pairs, and the weights of a pair are conjugate up to rounding
/// errors. The type of the scalar decides, and not the values: samples of a
/// complex type whose imaginary parts are zero have no such symmetry.
/// The support points of real samples are chosen in pairs. With an odd number
/// of real roots in noisy samples this has a price: the roots can be less
/// accurate than with support points chosen one at a time, as they are for the
/// same samples in a complex type. The two were compared for the signal with
/// one real root and two pairs of the third table, with 256 to 4096 samples,
/// noise of `1e-3` and `1e-4` and `max_terms = 40`, by the medians of 20 draws.
/// With `eps` ten times the noise the errors were up to about one order larger
/// in all cases but one, and about 40 times larger for ESPIRA-II, plain and
/// fast, with 4096 samples and noise of `1e-3`. An `eps` closer to the noise
/// reduces the loss: with `eps` equal to the noise the errors were at most
/// twice those with points chosen one at a time, at the price of surplus terms,
/// up to four from 1024 samples on and up to the maximum number of terms for
/// 256.
///
/// ESPIRA-I and ESPIRA-II can differ by one term for real samples, as
/// ESPIRA-II bounds the number of roots by that of the support points and not
/// by that of the poles.
///
/// A fit does not depend on the size of the samples: they are multiplied by a
/// power of two that brings the largest to the size one, and the weights by
/// the inverse power. Both products are exact unless a number is subnormal or
/// overflows.
///
/// # Accuracy in single precision
///
/// No accuracy is promised for a fit in `f32` or `Complex<f32>`; look at
/// [`EspiraFitInfo::residual`]. With a small `eps` a fit can carry surplus
/// terms: at `eps = 1e-5` `I` takes 16 terms and `FastI` 13 for
/// $\sin(x) / x$, sampled as above, in `f32`, and both take 11 in `f64`.
///
/// For `f32` samples [`FastI`](EspiraVariant::FastI) and
/// [`FastII`](EspiraVariant::FastII) can in rare cases have a larger residual
/// than [`I`](EspiraVariant::I) and [`II`](EspiraVariant::II). In the table
/// [above](#the-accuracy-eps) the largest ratio of the residual to `eps` is two
/// to five times that of the plain variant for four of the functions with
/// `FastI` and for one with `FastII`, and about the same for the others. It
/// can be larger for other samples.
///
/// Convert the samples to `f64` where the accuracy or the number of terms
/// counts.
///
/// # Differences from the paper
///
/// - **Two degrees of the approximant.** The support points of real samples
///   come in pairs, and an approximant with an even number of them has an odd
///   number of poles, at least one of them real, whether the samples have a real
///   root or not. In every step the solver therefore computes a second
///   approximant, whose weights add up to zero and which has one pole less.
///   It takes the one with the smaller error, and the second one whenever
///   that is within `eps`.
/// - **Weights.** All variants solve the Vandermonde system in the time
///   domain, with scaled columns, and not the Cauchy system of the paper in
///   the DFT of the samples. The Cauchy system does not cover roots with
///   $z^N = 1$ and loses accuracy near them. The better condition the paper
///   finds for it is one over the Vandermonde matrix without the scaling.
/// - **Roots with $z^N = 1$** are treated like all others. The paper finds
///   them by index sets with thresholds; here such a root is a support point
///   whose weight in the approximant vanishes, and so a pole already.
/// - **A misprint.** Step 4 of Algorithm 6 of the paper (ESPIRA-II) is
///   misprinted. With the singular value decomposition
///   $U \Sigma W$ of the Loewner matrices $[L(0), L(1)]$ for $m$ support points
///   the roots are the eigenvalues of
///   $(W_{1:M,\\,1:m}^T)^{+} \\, W_{1:M,\\,m+1:2m}^T$, with plain transposes.
///
/// # Reference
///
/// N. Derevianko, G. Plonka and M. Petz, "From ESPRIT to ESPIRA: estimation
/// of signal parameters by iterative rational approximation", IMA J. Numer.
/// Anal. **43** (2023) 789-827,
/// [arXiv:2106.15140](https://arxiv.org/abs/2106.15140).
///
/// Y. Nakatsukasa, O. Sète and L. N. Trefethen, "The AAA algorithm for
/// rational approximation", SIAM J. Sci. Comput. **40** (2018) A1494-A1522.
///
/// # Example
///
/// ```
/// use mxpfit::{Espira, EspiraVariant, Grid};
///
/// // 64 samples of 2 exp(-x) + exp(-3 x) on the grid x_k = 0.1 k.
/// let samples: Vec<f64> = (0..64)
///     .map(|k| {
///         let x = 0.1 * k as f64;
///         2.0 * (-x).exp() + (-3.0 * x).exp()
///     })
///     .collect();
///
/// let mut solver = Espira::new(64, 8, EspiraVariant::FastI)?;
/// let grid = Grid { x0: 0.0, delta: 0.1 };
/// let sum = solver.fit(&samples, grid, 1e-10)?;
///
/// assert_eq!(sum.as_ref().len(), 2);
/// assert!(solver.last_fit().unwrap().residual < 1e-9);
/// # Ok::<(), mxpfit::Error>(())
/// ```
pub struct Espira<T: Scalar> {
    n_samples: usize,
    max_terms: usize,
    variant: EspiraVariant,
    support: SupportPoints<T>,
    prony_roots: EspiraRoots<T>,
    root_fit: RootFit<T>,
    last_fit: Option<EspiraFitInfo>,
}

impl<T: Scalar> fmt::Debug for Espira<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Espira")
            .field("n_samples", &self.n_samples)
            .field("max_terms", &self.max_terms)
            .field("variant", &self.variant)
            .field("last_fit", &self.last_fit)
            .finish_non_exhaustive()
    }
}

impl<T: Scalar> Espira<T> {
    /// Creates the solver for `n_samples` samples and at most `max_terms`
    /// Prony roots in a fit, each of which gives one term, or two when it is
    /// split.
    ///
    /// The condition on `max_terms` is the same for the four scalars. The
    /// solver plans the FFT here; the other work buffers grow to the size the
    /// fits need and are kept.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidMaxTerms`] unless `1 <= max_terms` and
    ///   `2 max_terms + 2 <= n_samples`;
    /// - [`Error::StorageTooLarge`] when an upper estimate of the storage of
    ///   the solver, for the largest fit of `max_terms` terms, exceeds
    ///   `isize::MAX` bytes. The bound is on the address space: without the
    ///   memory for a storage within it, this function or a fit aborts the
    ///   process, see [Memory](crate#memory).
    pub fn new(n_samples: usize, max_terms: usize, variant: EspiraVariant) -> Result<Self, Error> {
        if !SupportPoints::<T>::accepts(n_samples, max_terms) {
            return Err(Error::InvalidMaxTerms {
                n_samples,
                max_terms,
            });
        }
        Self::storage(n_samples, max_terms, variant).check()?;
        Ok(Self {
            n_samples,
            max_terms,
            variant,
            support: SupportPoints::new(n_samples, max_terms, variant.selection_method()),
            prony_roots: EspiraRoots::new(),
            root_fit: RootFit::new(),
            last_fit: None,
        })
    }

    /// The large buffers of a solver in a fit with the most support points,
    /// unless `max_terms` violates the condition of [`new`](Self::new).
    fn storage(n_samples: usize, max_terms: usize, variant: EspiraVariant) -> Storage {
        root_fit::fit_storage::<T>(n_samples, max_terms)
            .and(SupportPoints::<T>::storage(
                n_samples,
                max_terms,
                variant.selection_method(),
            ))
            .and(EspiraRoots::<T>::storage(
                n_samples,
                max_terms,
                variant.root_method(),
            ))
    }

    /// The number of samples the solver fits.
    pub fn n_samples(&self) -> usize {
        self.n_samples
    }

    /// Fits `samples`, taken on `grid`, by an exponential sum whose
    /// approximant error is at most `eps`.
    ///
    /// `eps` is relative to the size of the samples and does not bound the
    /// residual of the fit (see [`Espira`]). With `eps >= 1` the fit is the
    /// empty sum, as it is for samples that are all zero. A selection that
    /// the maximum number of terms ends before it reaches `eps` gives the fit
    /// it has, as an `Ok` ([`EspiraFitInfo::capped`]).
    ///
    /// The exponents and weights of the sum are complex also for real
    /// samples; the terms then come in conjugate pairs or are real. A negative
    /// real Prony root of real samples gives two terms, so the sum can have
    /// more terms than the maximum, up to twice as many.
    ///
    /// # Errors
    ///
    /// - [`Error::LengthMismatch`] when `samples` does not have the length
    ///   the solver was created for;
    /// - [`Error::InvalidParameter`] when `eps` or `grid.delta` is not
    ///   positive and finite, or `grid.x0` is not finite;
    /// - [`Error::NonFinite`] when a sample is NaN or infinite, with the
    ///   index of the first;
    /// - [`Error::NoConvergence`] when a singular value decomposition or the
    ///   eigenvalue solve does not converge: at the stage
    ///   [`Stage::PronyRoots`](crate::Stage::PronyRoots) in the selection of
    ///   the support points or for the Prony roots, at the stage
    ///   [`Stage::Weights`](crate::Stage::Weights) for the weights. This is
    ///   not expected for finite samples, and not guaranteed against, the
    ///   decompositions being iterative;
    /// - [`Error::NumericalBreakdown`] when an exponent or a weight is not
    ///   finite, or a matrix they are computed from or the result of its
    ///   decomposition, so that there is no sum to return. The known cause is
    ///   a weight, at the stage [`Stage::Weights`](crate::Stage::Weights),
    ///   that leaves the range of the scalar as it is scaled back to the size
    ///   of the samples or shifted by `grid.x0`. Use smaller samples, an
    ///   origin of $x$ close to the grid, so that `grid.x0` is small, or
    ///   `f64`.
    ///
    /// A fit of finite samples is never an error because it is poor: a sum
    /// that misses the samples is an `Ok`, and [`EspiraFitInfo::residual`]
    /// tells.
    ///
    /// The solver stays usable after an error.
    pub fn fit(
        &mut self,
        samples: &[T],
        grid: Grid<Real<T>>,
        eps: Real<T>,
    ) -> Result<ExponentialSum<Complex<Real<T>>>, Error> {
        self.last_fit = None;
        check_parameters(self.n_samples, samples.len(), grid, eps)?;
        check_finite(samples)?;
        self.fit_with_checked_parameters(samples, grid, eps)
    }

    /// [`fit`](Self::fit) without the check of the samples for values that
    /// are NaN or infinite.
    ///
    /// The length of `samples`, `eps` and `grid` are checked as in `fit`.
    /// With a sample that is not finite the call neither panics nor fails to
    /// return; it ends with [`Error::NumericalBreakdown`], and does not say
    /// which sample it was. A sum that is returned has finite exponents and
    /// weights. The samples are read once all the same, for their size.
    ///
    /// # Errors
    ///
    /// Those of [`fit`](Self::fit), except [`Error::NonFinite`].
    pub fn fit_unchecked(
        &mut self,
        samples: &[T],
        grid: Grid<Real<T>>,
        eps: Real<T>,
    ) -> Result<ExponentialSum<Complex<Real<T>>>, Error> {
        self.last_fit = None;
        check_parameters(self.n_samples, samples.len(), grid, eps)?;
        self.fit_with_checked_parameters(samples, grid, eps)
    }

    /// What the last call of [`fit`](Self::fit) or
    /// [`fit_unchecked`](Self::fit_unchecked) did; `None` before the first
    /// call and after a call that failed.
    pub fn last_fit(&self) -> Option<&EspiraFitInfo> {
        self.last_fit.as_ref()
    }

    /// The fit proper. The length of the samples, `eps` and the grid have
    /// been checked; the samples have been scanned for values that are not
    /// finite by `fit` only, not by `fit_unchecked`.
    fn fit_with_checked_parameters(
        &mut self,
        samples: &[T],
        grid: Grid<Real<T>>,
        eps: Real<T>,
    ) -> Result<ExponentialSum<Complex<Real<T>>>, Error> {
        let scaled_samples = self.root_fit.scale(samples)?;

        //
        // The support points, and the Prony roots from them. There are none
        // for samples that are all zero and for `eps >= 1`, where the
        // approximant without a support point is within `eps` of the DFT.
        //
        let selection = self.support.select(scaled_samples, eps)?;
        let roots = match self.variant.root_method() {
            RootMethod::Poles => self.prony_roots.poles_of_the_approximant(&selection)?,
            RootMethod::LoewnerPencil(method) => self.prony_roots.roots_of_the_loewner_pencil(
                selection.loewner,
                self.max_terms,
                method,
            )?,
        };
        debug_assert!(roots.len() <= self.max_terms);

        let fitted = self.root_fit.fit(roots, grid, RootPolicy::SplitAll)?;
        self.last_fit = Some(EspiraFitInfo {
            support_points: selection.loewner.points().len(),
            approximant_error: <f64 as NumCast>::from(selection.approximant_error)
                .expect("a real scalar converts to `f64`"),
            capped: selection.capped,
            split_roots: fitted.split_roots,
            residual: fitted.residual,
        });
        Ok(fitted.sum)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::allocations;
    use crate::dense_decomposition::{SingularVectors, SvdWorkspace};
    use crate::loewner::LoewnerMatrices;

    /// All variants. A new one does not compile until it has its place here;
    /// it then belongs into `ESPIRA_VARIANTS` in `tests/common/mod.rs` and into
    /// `tests/solver_contract.rs` as well, where the compiler does not ask for
    /// it.
    fn variants() -> impl Iterator<Item = EspiraVariant> {
        std::iter::successors(Some(EspiraVariant::I), |variant| match variant {
            EspiraVariant::I => Some(EspiraVariant::II),
            EspiraVariant::II => Some(EspiraVariant::FastI),
            EspiraVariant::FastI => Some(EspiraVariant::FastII),
            EspiraVariant::FastII => None,
        })
    }

    /// A fit of one term holds less than 150 numbers for each sample; with
    /// that many, the storage would fill the largest allocation.
    fn dimensions_below_the_bound_are_accepted<T: Scalar>() {
        let n_samples = isize::MAX as usize / (150 * size_of::<T>());
        for variant in variants() {
            let allocations = allocations::count(|| {
                let storage = Espira::<T>::storage(n_samples, 1, variant);
                assert_eq!(storage.check(), Ok(()));
            });

            assert_eq!(allocations, 0);
        }
    }

    #[test]
    fn dimensions_below_the_bound_are_accepted_in_all_scalars() {
        dimensions_below_the_bound_are_accepted::<f32>();
        dimensions_below_the_bound_are_accepted::<Complex<f32>>();
        dimensions_below_the_bound_are_accepted::<f64>();
        dimensions_below_the_bound_are_accepted::<Complex<f64>>();
    }

    /// The buffers counted are not below the largest Loewner matrix, its
    /// right singular vectors and the scratch space faer asks for, for the
    /// selection and, with twice the columns, for ESPIRA-II. The fast variants
    /// decompose these matrices only with few samples for a support point.
    fn the_storage_is_not_below_what_the_decompositions_need<T: Scalar>() {
        for (n_samples, max_terms) in [(1000, 1), (1000, 100), (1000, 499), (100_000, 50)] {
            let points = SupportPoints::<T>::most_points(max_terms);
            let rows = n_samples - points;
            let needed = |cols: usize, vectors| {
                let scratch = SvdWorkspace::<T>::scratch_bytes(rows, cols, vectors);
                (rows * cols + cols * cols) * size_of::<T>() + scratch
            };
            let selection = needed(points, SingularVectors::FullRight);
            let pencil = needed(2 * points, SingularVectors::Right);
            let counted = |variant| {
                let storage = Espira::<T>::storage(n_samples, max_terms, variant);
                storage.bytes().unwrap()
            };

            assert!(counted(EspiraVariant::I) >= selection);
            assert!(counted(EspiraVariant::II) >= selection + pencil);
            if points > LoewnerMatrices::<T>::most_points_of_a_factorization(n_samples) {
                assert!(counted(EspiraVariant::FastI) >= selection);
                assert!(counted(EspiraVariant::FastII) >= selection + pencil);
            }
        }
    }

    #[test]
    fn the_storage_is_not_below_what_the_decompositions_need_in_all_scalars() {
        the_storage_is_not_below_what_the_decompositions_need::<f32>();
        the_storage_is_not_below_what_the_decompositions_need::<Complex<f32>>();
        the_storage_is_not_below_what_the_decompositions_need::<f64>();
        the_storage_is_not_below_what_the_decompositions_need::<Complex<f64>>();
    }
}
