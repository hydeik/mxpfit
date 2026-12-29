//! The state in which the solvers leave the vector registers of x86_64.
//!
//! The kernels of faer return with the upper parts of the registers in use,
//! which slows down every baseline instruction after them on the thread. A
//! solver must not hand this state to its caller.
#![cfg(target_arch = "x86_64")]

use std::arch::asm;
use std::arch::x86_64::__cpuid_count;
use std::io::{self, Write};
use std::sync::OnceLock;

use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, Par};
use mxpfit::{
    BalancedTruncation, Complex, Error, Espira, EspiraVariant, Esprit, ExponentialSum, FastEsprit,
    Grid, Real,
};

#[macro_use]
mod common;
use common::{Literal, far_right};

for_all_scalars!(
    fast_esprit_leaves_the_upper_parts_clear,
    esprit_leaves_the_upper_parts_clear,
    esprit_leaves_the_upper_parts_clear_after_a_failed_decomposition,
    espira_leaves_the_upper_parts_clear,
    espira_leaves_the_upper_parts_clear_after_an_error,
    balanced_truncation_leaves_the_upper_parts_clear,
);

/// The components of XINUSE that hold bits 128 and up of the registers 0 to
/// 15: the upper halves of `ymm0-15` (bit 2) and of `zmm0-15` (bit 6). The
/// registers 16 to 31 do not matter: no SSE instruction reaches them, and
/// `vzeroupper` leaves them alone.
const UPPER_PARTS: u32 = 1 << 2 | 1 << 6;

/// Whether the upper parts of the vector registers are in use. Call it only
/// if [`state_is_reported`].
///
/// It is not inlined: in a build with AVX enabled the compiler clears what it
/// has used itself before a call, but not before inline assembly.
#[inline(never)]
fn upper_parts_in_use() -> bool {
    let in_use: u32;
    // SAFETY: the caller has checked that the processor supports `xgetbv`
    // with `ecx = 1`, which only reads the state.
    unsafe {
        asm!("xgetbv", in("ecx") 1, out("eax") in_use, out("edx") _,
            options(nomem, nostack, preserves_flags));
    }
    in_use & UPPER_PARTS != 0
}

/// The state reported right after a write to the whole of `ymm0`, and after
/// a `vzeroupper` that follows. It is one block of assembly, so that nothing
/// the compiler inserts comes in between.
///
/// # Safety
///
/// The processor must have AVX and support `xgetbv` with `ecx = 1`.
unsafe fn state_after_write_and_after_clearing() -> (bool, bool) {
    let (written, cleared): (u32, u32);
    // SAFETY: by the contract of the function; every register the block
    // writes is an output or a clobber.
    unsafe {
        asm!(
            "vxorps xmm0, xmm0, xmm0",
            // The predicate "true": all bits of ymm0 are set.
            "vcmpps ymm0, ymm0, ymm0, 15",
            "mov ecx, 1",
            "xgetbv",
            "mov r8d, eax",
            "vzeroupper",
            "xgetbv",
            out("r8d") written,
            out("eax") cleared,
            out("ecx") _,
            out("edx") _,
            clobber_abi("C"),
            options(nomem, nostack),
        );
    }
    (written & UPPER_PARTS != 0, cleared & UPPER_PARTS != 0)
}

/// Whether the processor reports the state, so that the tests can run. If it
/// does not, a notice says why.
///
/// The check is made on the processor at hand: a write to a register must be
/// reported, or the tests could not fail.
fn state_is_reported() -> bool {
    static REPORTED: OnceLock<bool> = OnceLock::new();
    *REPORTED.get_or_init(|| match reason_to_skip() {
        None => {
            notice(&format!(
                "the upper parts of the vector registers are {} after a bare `matmul` of faer",
                if matmul_leaves_upper_parts_in_use() {
                    "in use"
                } else {
                    "clear"
                }
            ));
            true
        }
        Some(reason) => {
            notice(&format!(
                "the tests of the vector registers are skipped: {reason}"
            ));
            false
        }
    })
}

fn reason_to_skip() -> Option<&'static str> {
    if !std::arch::is_x86_feature_detected!("avx") {
        return Some("the processor has no AVX");
    }
    // The function is safe in recent versions of Rust.
    #[allow(unused_unsafe)]
    // SAFETY: a processor with AVX has the leaf 0xd.
    let leaf = unsafe { __cpuid_count(0xd, 1) };
    if leaf.eax & 1 << 2 == 0 {
        return Some("the processor does not support `xgetbv` with ecx = 1");
    }
    // SAFETY: both conditions have been checked.
    let (written, cleared) = unsafe { state_after_write_and_after_clearing() };
    // The architecture guarantees this one: a component that is not reported
    // is in its initial state.
    assert!(written, "a write to ymm0 is not reported as in use");
    // It allows a processor to report a component in its initial state.
    cleared.then_some("the processor reports the registers as in use even after `vzeroupper`")
}

/// What faer does without the helper of the crate. It depends on the
/// processor and on the version of faer, so it is printed and not asserted:
/// "clear" on every processor means that the helper can go.
fn matmul_leaves_upper_parts_in_use() -> bool {
    let a = Mat::<f64>::from_fn(64, 64, |i, j| (i + 2 * j) as f64);
    let mut product = Mat::<f64>::zeros(64, 64);
    matmul(
        product.as_mut(),
        Accum::Replace,
        a.transpose(),
        &a,
        1.0,
        Par::Seq,
    );
    upper_parts_in_use()
}

/// Prints to the standard error itself: the test harness captures what
/// `eprintln!` prints and drops it when the test passes.
fn notice(message: &str) {
    let _ = writeln!(io::stderr(), "notice: {message}");
}

/// Checks that `call`, entered with the upper parts clear, leaves them so.
/// Call it only if [`state_is_reported`].
fn assert_clear_after<R>(call: impl FnOnce() -> R) -> R {
    // SAFETY: the processor has AVX and reports the state.
    let (_, in_use) = unsafe { state_after_write_and_after_clearing() };
    assert!(!in_use, "in use before the call");
    let result = call();
    assert!(!upper_parts_in_use(), "in use after the call");
    result
}

const N: usize = 256;

const VARIANTS: [EspiraVariant; 4] = [
    EspiraVariant::I,
    EspiraVariant::II,
    EspiraVariant::FastI,
    EspiraVariant::FastII,
];

/// Samples of a sum of four terms on `[0, 1]`.
fn samples<T: Literal>() -> Vec<T> {
    let terms = [
        (Complex::new(0.5, 3.0), 1.0),
        (Complex::new(2.0, -7.0), 0.5),
        (Complex::new(5.0, 20.0), 0.75),
        (Complex::new(9.0, 0.0), 1.5),
    ];
    (0..N)
        .map(|k| {
            let x = k as f64 / (N - 1) as f64;
            let value: Complex<f64> = terms.iter().map(|&(a, w)| (-a * x).exp() * w).sum();
            T::of(value.re, value.im)
        })
        .collect()
}

fn grid<T: Literal>() -> Grid<Real<T>> {
    Grid {
        x0: T::real_of(0.0),
        delta: T::real_of(1.0 / (N - 1) as f64),
    }
}

fn eps<T: Literal>() -> Real<T> {
    T::real_of(1.0e3 * T::EPSILON)
}

fn fast_esprit_leaves_the_upper_parts_clear<T: Literal>() {
    if !state_is_reported() {
        return;
    }
    let samples = samples::<T>();
    let mut solver = FastEsprit::<T>::new(N, N / 2, 20).unwrap();

    let fit = assert_clear_after(|| solver.fit(&samples, grid::<T>(), eps::<T>()));

    assert!(fit.is_ok());
}

fn esprit_leaves_the_upper_parts_clear<T: Literal>() {
    if !state_is_reported() {
        return;
    }
    let samples = samples::<T>();
    let mut solver = Esprit::<T>::new(N, N / 2, 20).unwrap();

    let fit = assert_clear_after(|| solver.fit(&samples, grid::<T>(), eps::<T>()));

    assert!(fit.is_ok());
}

fn esprit_leaves_the_upper_parts_clear_after_a_failed_decomposition<T: Literal>() {
    if !state_is_reported() {
        return;
    }
    let mut samples = samples::<T>();
    samples[N / 3] = T::of(f64::NAN, 0.0);
    let mut solver = Esprit::<T>::new(N, N / 2, 20).unwrap();

    let fit = assert_clear_after(|| solver.fit_unchecked(&samples, grid::<T>(), eps::<T>()));

    assert!(matches!(fit, Err(Error::NumericalBreakdown { .. })));
}

fn espira_leaves_the_upper_parts_clear<T: Literal>() {
    if !state_is_reported() {
        return;
    }
    let samples = samples::<T>();
    for variant in VARIANTS {
        let mut solver = Espira::<T>::new(N, 20, variant).unwrap();

        let fit = assert_clear_after(|| solver.fit(&samples, grid::<T>(), eps::<T>()));

        assert!(fit.is_ok());
    }
}

/// The weights overflow for a grid far to the right: the error comes after
/// every decomposition of the fit.
fn espira_leaves_the_upper_parts_clear_after_an_error<T: Literal>() {
    if !state_is_reported() {
        return;
    }
    let samples = samples::<T>();
    for variant in VARIANTS {
        let mut solver = Espira::<T>::new(N, 20, variant).unwrap();

        let fit = assert_clear_after(|| solver.fit(&samples, far_right::<T>(), eps::<T>()));

        assert!(matches!(fit, Err(Error::NumericalBreakdown { .. })));
    }
}

fn balanced_truncation_leaves_the_upper_parts_clear<T: Literal>() {
    if !state_is_reported() {
        return;
    }
    let sum = sum_of_many_terms::<T>();
    let mut solver = BalancedTruncation::<T>::new();

    let truncated = assert_clear_after(|| solver.truncate(sum.as_ref(), eps::<T>()));

    let terms = truncated.unwrap().as_ref().len();
    assert!(0 < terms && terms < sum.as_ref().len());
}

/// A sum of 60 terms with exponents close to each other, so that fewer do.
fn sum_of_many_terms<T: Literal>() -> ExponentialSum<T> {
    let exponents = (0..60).map(|k| {
        let k = f64::from(k);
        T::of(0.1 * (0.1 * k).exp(), 0.02 * k)
    });
    ExponentialSum::new(exponents.collect(), vec![T::of(1.0, 0.0); 60]).unwrap()
}
