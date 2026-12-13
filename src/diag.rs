//! DIAGNOSTIC ONLY (branch diag/ubuntu-slow-tests, not to be merged).
//!
//! Switches read from the environment, to find out where the single-precision
//! complex tests spend their time on the Intel processors of the CI runners:
//!
//! - `MXPFIT_DIAG_DAZ=1`: subnormal numbers are flushed to zero in the thread
//!   that enters a kernel (x86_64 only). The results change, so a comparison
//!   with the oracle may fail.
//! - `MXPFIT_DIAG_TRACE=1`: the kernels print where their time goes.

use std::sync::OnceLock;

use num_traits::{Float, Zero};

use crate::scalar::{Real, Scalar};

fn flag(name: &str) -> bool {
    std::env::var(name).is_ok_and(|value| value == "1")
}

/// Whether the kernels print where their time goes.
pub(crate) fn trace() -> bool {
    static TRACE: OnceLock<bool> = OnceLock::new();
    *TRACE.get_or_init(|| flag("MXPFIT_DIAG_TRACE"))
}

/// Sets the flush-to-zero and denormals-are-zero bits of MXCSR in this thread
/// when `MXPFIT_DIAG_DAZ=1`.
pub(crate) fn flush_subnormals_if_asked() {
    static DAZ: OnceLock<bool> = OnceLock::new();
    if *DAZ.get_or_init(|| flag("MXPFIT_DIAG_DAZ")) {
        #[cfg(target_arch = "x86_64")]
        #[allow(deprecated)]
        // SAFETY: only the two bits named above are set.
        unsafe {
            use core::arch::x86_64::{_mm_getcsr, _mm_setcsr};
            _mm_setcsr(_mm_getcsr() | 0x8040);
        }
    }
}

/// Counts over the entries of `x`: those with a subnormal real or imaginary
/// part; those that are not zero but so small that their square is subnormal
/// or underflows (each of them makes subnormal products in the norms, inner
/// products and rotations); those equal to zero.
pub(crate) fn census<T: Scalar>(x: &[T]) -> (usize, usize, usize) {
    let zero = <Real<T> as Zero>::zero();
    let tiny = <Real<T> as Float>::min_positive_value();
    let small = Float::sqrt(tiny);
    let subnormal = |r: Real<T>| r != zero && Float::abs(r) < tiny;
    let mut counts = (0, 0, 0);
    for entry in x {
        let (re, im) = (entry.real(), entry.imag());
        if subnormal(re) || subnormal(im) {
            counts.0 += 1;
        }
        let largest = Float::max(Float::abs(re), Float::abs(im));
        if largest != zero && largest < small {
            counts.1 += 1;
        }
        if largest == zero {
            counts.2 += 1;
        }
    }
    counts
}
