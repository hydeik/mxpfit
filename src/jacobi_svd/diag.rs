//! DIAGNOSTIC ONLY (issue #58, not to be merged).
//!
//! Does the state in which `matmul` of faer leaves the upper parts of the
//! vector registers slow down the sweeps that are compiled for the baseline
//! of x86_64? Every condition runs the same sweeps on the same matrix; only
//! what happens right before them differs.

use std::arch::asm;
use std::arch::x86_64::__cpuid_count;
use std::sync::atomic::Ordering;
use std::time::Instant;

use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, Par};
use num_complex::Complex;

use super::{DIAG_SWEEP_LIMIT, one_sided_jacobi_svd, run_sweeps};
use crate::fixtures;
use crate::test_support::TestScalar;

type C32 = Complex<f32>;

const SWEEPS: usize = 60;
const REPETITIONS: usize = 3;

/// The components of the vector state that are not in their initial state
/// (XINUSE, read by `xgetbv` with ecx = 1).
fn state_in_use() -> String {
    #[allow(unused_unsafe)]
    // SAFETY: the leaf only reports features.
    if unsafe { __cpuid_count(0xd, 1) }.eax & 4 == 0 {
        return "unknown".into();
    }
    let bits: u32;
    // SAFETY: the processor supports `xgetbv` with ecx = 1.
    unsafe {
        asm!("xgetbv", in("ecx") 1, out("eax") bits, out("edx") _, options(nomem, nostack));
    }
    let names = [(2, "ymm0-15 upper"), (6, "zmm0-15 upper"), (7, "zmm16-31")];
    let used: Vec<&str> = names
        .iter()
        .filter(|(bit, _)| bits >> bit & 1 == 1)
        .map(|&(_, name)| name)
        .collect();
    if used.is_empty() {
        "clean".into()
    } else {
        used.join(" + ")
    }
}

fn zero_upper() {
    // SAFETY: called on processors with AVX only; the lower halves stay.
    unsafe { asm!("vzeroupper", options(nomem, nostack, preserves_flags)) }
}

/// Sets the upper parts of registers 0 to 15 without any call of faer.
fn dirty_upper(avx512: bool) {
    macro_rules! fill {
        ($template:literal) => {
            asm!(
                $template,
                out("xmm0") _, out("xmm1") _, out("xmm2") _, out("xmm3") _,
                out("xmm4") _, out("xmm5") _, out("xmm6") _, out("xmm7") _,
                out("xmm8") _, out("xmm9") _, out("xmm10") _, out("xmm11") _,
                out("xmm12") _, out("xmm13") _, out("xmm14") _, out("xmm15") _,
                options(nomem, nostack, preserves_flags)
            )
        };
    }
    // SAFETY: the caller checked the features.
    unsafe {
        if avx512 {
            fill!(
                ".irp i,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
                 vpternlogd zmm\\i, zmm\\i, zmm\\i, 255
                 .endr"
            );
        } else {
            fill!(
                ".irp i,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
                 vcmpps ymm\\i, ymm\\i, ymm\\i, 15
                 .endr"
            );
        }
    }
}

#[test]
#[ignore = "diagnostic"]
fn upper_vector_state() {
    assert!(std::arch::is_x86_feature_detected!("avx"));
    let avx512 = std::arch::is_x86_feature_detected!("avx512f");
    println!("DIAG avx512f: {avx512}");
    let fixture = fixtures::load("kernel/jacobi_svd_example3_c32.json").expect("the fixture");
    let input = &fixture.input["A"];
    let n = input["cols"].as_u64().unwrap() as usize;
    let rows = input["rows"].as_u64().unwrap() as usize;
    let data = input["data"].as_array().unwrap();
    let a = Mat::<C32>::from_fn(rows, n, |i, j| C32::from_fixture(&data[i + j * rows]));
    let tolerance = f32::EPSILON * (n as f32).sqrt();
    // Shaped as the factor X the con-eigensolver multiplies.
    let x = Mat::<C32>::from_fn(500, n, |i, j| {
        Complex::new((i * 7 + j) as f32 % 13.0, (i + j * 3) as f32 % 11.0)
    });
    DIAG_SWEEP_LIMIT.store(SWEEPS, Ordering::Relaxed);

    let product = |g: &mut Mat<C32>| {
        let one = Complex::new(1.0, 0.0);
        matmul(g.as_mut(), Accum::Replace, x.transpose(), &x, one, Par::Seq);
    };
    let mut reference: Option<Vec<u32>> = None;
    for repetition in 1..=REPETITIONS {
        for library_calls in [true, false] {
            for condition in [
                "clean",
                "matmul",
                "matmul, vzeroupper",
                "registers filled by hand",
                "registers filled by hand, vzeroupper",
            ] {
                let mut u = a.clone();
                let mut v = Mat::<C32>::zeros(n, n);
                let mut values = vec![0.0f32; n];
                let mut g = Mat::<C32>::zeros(n, n);
                zero_upper();
                if condition.starts_with("matmul") {
                    product(&mut g);
                } else if condition.starts_with("registers") {
                    dirty_upper(avx512);
                }
                if condition.ends_with("vzeroupper") {
                    zero_upper();
                }
                let before = state_in_use();
                let start = Instant::now();
                let sweeps = if library_calls {
                    run_sweeps(u.as_mut(), &mut values, Some(v.as_mut()), tolerance)
                } else {
                    one_sided_jacobi_svd(u.as_mut(), &mut values, Some(v.as_mut()), tolerance)
                };
                let elapsed = start.elapsed().as_secs_f64();
                let after = state_in_use();
                assert_eq!(sweeps.count, SWEEPS);
                let bits: Vec<u32> = values.iter().map(|value| value.to_bits()).collect();
                assert_eq!(reference.get_or_insert_with(|| bits.clone()), &bits);
                let path = if library_calls {
                    "fmaf calls"
                } else {
                    "fma target feature"
                };
                println!(
                    "DIAG {repetition} | {path} | {condition} | {elapsed:.3} s | before: {before} | after: {after}"
                );
            }
        }
    }
}
