//! The upper parts of the vector registers of x86_64, which faer leaves in
//! use.

/// Clears the upper parts of the vector registers, bits 128 and up, on
/// x86_64 with AVX; does nothing elsewhere. To be called after every call of
/// a product or a decomposition of faer, before its error is returned. The
/// [products](crate::matrix_product) and the
/// [dense decompositions](crate::dense_decomposition) do it for their callers;
/// whoever else calls such a function of faer does it itself.
///
/// The kernels of faer return without `vzeroupper`. As long as the upper
/// parts are in use, the instructions of the baseline of x86_64, which the
/// rest of the crate and the code of its caller are compiled to, run several
/// times slower on many processors, also in later calls on the same thread.
/// The measurements are in issue #59 of the repository: without this function
/// a truncation in `c64` takes up to 1.8 times as long.
///
/// The defect is reported upstream (`sarah-quinones/gemm-x64-v2`, issue 3).
/// This function can go once the crate depends on a faer with the fix.
#[inline]
pub(crate) fn zero_upper() {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx") {
        // SAFETY: the processor has AVX.
        unsafe { zero_upper_with_avx() }
    }
}

/// The instruction `vzeroupper`, as a call of its own.
///
/// The call is what makes it sound in a build with AVX enabled for the whole
/// crate (`-C target-cpu=native`), where the compiler may hold values in the
/// upper parts: no calling convention of x86_64 preserves them over a call.
/// Hence `inline(never)`, and no inline assembly in [`zero_upper`].
///
/// # Safety
///
/// The processor must have AVX.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
#[inline(never)]
// The intrinsic is safe here in recent versions of Rust, not in 1.85.
#[allow(unused_unsafe)]
unsafe fn zero_upper_with_avx() {
    // SAFETY: by the contract of the function.
    unsafe { std::arch::x86_64::_mm256_zeroupper() }
}
