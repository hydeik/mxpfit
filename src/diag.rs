//! DIAGNOSTIC ONLY (issue #59, not to be merged).

use std::hint::black_box;
use std::sync::atomic::AtomicU64;
use std::time::Instant;

use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, Par};
use num_complex::Complex;

use crate::coneigensolver::solve_upper_triangular_in_place;
use crate::quasi_cauchy_rrd::self_adjoint_quasi_cauchy_rrd;
use crate::scalar::Field;
use crate::weights_solve::GramianLdlt;
use crate::{Real, Scalar};

/// The complex divisions so far (feature `diag-count`).
pub static DIVISIONS: AtomicU64 = AtomicU64::new(0);

/// Clears the upper parts of the vector registers.
#[inline(always)]
pub fn zero_upper() {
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

/// The upper parts of the vector registers in use (XINUSE).
pub fn upper_state() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::__cpuid_count;
        #[allow(unused_unsafe)]
        // SAFETY: the leaf only reports features.
        let supported = std::arch::is_x86_feature_detected!("avx")
            && unsafe { __cpuid_count(0xd, 1) }.eax & 4 != 0;
        if !supported {
            return "unknown";
        }
        let bits: u32;
        // SAFETY: the processor supports `xgetbv` with ecx = 1.
        unsafe {
            std::arch::asm!("xgetbv", in("ecx") 1, out("eax") bits, out("edx") _,
                options(nomem, nostack));
        }
        match (bits >> 2 & 1, bits >> 6 & 1) {
            (0, 0) => "clean",
            (1, 0) => "ymm",
            (0, _) => "zmm",
            _ => "ymm+zmm",
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    "none"
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Times the kernels that divide, each with a clean vector state, right
/// after a `matmul` of faer, and after a `matmul` and `vzeroupper`.
pub fn kernels<T: Scalar>(scalar: &str, exponents: &[T], weights: &[T], threshold: Real<T>) {
    let real = |x: f64| -> Real<T> { num_traits::NumCast::from(x).unwrap() };
    let c = |re: f64, im: f64| T::from_re_im(real(re), real(im));
    let one = c(1.0, 0.0);
    let m = Mat::<T>::from_fn(64, 64, |i, j| {
        c((i * 7 + j) as f64 % 13.0, (i + 3 * j) as f64 % 11.0)
    });
    let mut g = Mat::<T>::zeros(64, 64);

    let z: Vec<T> = (0..4096)
        .map(|i| c(1.0 + (i % 17) as f64, 0.5 - (i % 23) as f64))
        .collect();
    let w: Vec<T> = (0..4096)
        .map(|i| c(0.3 + (i % 19) as f64, 0.7 + (i % 29) as f64))
        .collect();
    let mut q = z.clone();

    let n = 121;
    let r = Mat::<T>::from_fn(n, n, |i, j| {
        if i == j {
            c(3.0, 0.5)
        } else {
            c(0.01 * ((i + j) % 7) as f64, 0.02)
        }
    });
    let b = Mat::<T>::from_fn(n, n, |i, j| c(((i * j) % 5) as f64, 1.0));
    let mut y = b.clone();

    let roots: Vec<T> = (0..60)
        .map(|k| {
            let (radius, angle) = (0.98 - 0.004 * k as f64, 0.1 * k as f64 - 3.0);
            c(radius * angle.cos(), radius * angle.sin())
        })
        .collect();
    let mut ldlt = GramianLdlt::<T>::empty();

    for kernel in [
        "division x4096",
        "rrd 500",
        "back substitution 121",
        "ldlt 60",
    ] {
        for condition in ["clean", "matmul", "matmul+vz"] {
            let (mut before, mut after) = ("", "");
            let mut times = Vec::new();
            let total = Instant::now();
            while times.len() < 5 || (total.elapsed().as_secs_f64() < 0.1 && times.len() < 1000) {
                y.copy_from(&b);
                zero_upper();
                if condition != "clean" {
                    matmul(g.as_mut(), Accum::Replace, m.transpose(), &m, one, Par::Seq);
                }
                if condition == "matmul+vz" {
                    zero_upper();
                }
                before = upper_state();
                let start = Instant::now();
                match kernel {
                    "division x4096" => {
                        for ((q, &z), &w) in q.iter_mut().zip(&z).zip(&w) {
                            *q = Field::div(z, w);
                        }
                        black_box(&mut q);
                    }
                    "rrd 500" => {
                        black_box(self_adjoint_quasi_cauchy_rrd(weights, exponents, threshold));
                    }
                    "back substitution 121" => {
                        solve_upper_triangular_in_place(r.as_ref(), y.as_mut());
                    }
                    _ => ldlt.factorize(1024, black_box(&roots)),
                }
                times.push(start.elapsed().as_secs_f64());
                after = upper_state();
            }
            println!(
                "KERNEL,{scalar},{kernel},{condition},{:.6e},{before},{after}",
                median(times)
            );
        }
    }
    black_box((&g, Complex::new(0.0, 0.0)));
}
