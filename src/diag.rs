//! MEASUREMENT ONLY (issue #72, from the branch `diag/59-complex-division`),
//! not to be merged.

/// Clears the upper parts of the vector registers.
#[cfg(feature = "diag-vz")]
#[inline(always)]
pub(crate) fn zero_upper() {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx") {
        // SAFETY: the processor has AVX; the lower halves stay.
        unsafe {
            std::arch::asm!("vzeroupper", options(nomem, nostack, preserves_flags));
        }
    }
}

/// A call of faer, followed by `vzeroupper` with the feature `diag-vz`.
macro_rules! vz {
    ($call:expr) => {{
        let result = $call;
        #[cfg(feature = "diag-vz")]
        crate::diag::zero_upper();
        result
    }};
}
pub(crate) use vz;
