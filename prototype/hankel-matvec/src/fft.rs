//! PROTOTYPE (issue #12): one generic entry point to the FFT pair the Hankel
//! product needs. Real scalars go to realfft (R2C / C2R, spectrum of length
//! `n / 2 + 1`), complex scalars to rustfft (C2C, spectrum of length `n`).
//!
//! The dispatch is an associated type of a trait implemented for exactly the
//! four scalars, so `HankelMatrix<T>` contains no real/complex branching.

use std::sync::Arc;

use num_complex::Complex;
use realfft::{ComplexToReal, FftError, RealFftPlanner, RealToComplex};
use rustfft::{Fft, FftPlanner};

use crate::scalar::Scalar;

/// A forward / backward transform pair of one length, unnormalized, with the
/// sign convention of FFTW (`FFTW_FORWARD` = `exp(-2 pi i jk/n)`).
pub trait FftPair<T: Scalar>: Sized {
    fn new(n: usize) -> Self;
    /// Length of the spectrum of a signal of length `n`.
    fn spectrum_len(n: usize) -> usize;
    /// Length of the scratch buffer both directions accept.
    fn scratch_len(&self) -> usize;
    /// `spectrum <- FFT[signal]`. `signal` is destroyed.
    fn forward(&self, signal: &mut [T], spectrum: &mut [Complex<T::Real>], scratch: &mut [Complex<T::Real>]);
    /// `signal <- IFFT[spectrum]` (unnormalized). `spectrum` is destroyed.
    fn backward(&self, spectrum: &mut [Complex<T::Real>], signal: &mut [T], scratch: &mut [Complex<T::Real>]);
}

pub trait FftScalar: Scalar {
    type Fft: FftPair<Self>;
}

pub struct RealFftPair<R> {
    r2c: Arc<dyn RealToComplex<R>>,
    c2r: Arc<dyn ComplexToReal<R>>,
}

pub struct ComplexFftPair<R> {
    fwd: Arc<dyn Fft<R>>,
    bwd: Arc<dyn Fft<R>>,
}

macro_rules! impl_fft {
    ($r:ty) => {
        impl FftScalar for $r {
            type Fft = RealFftPair<$r>;
        }
        impl FftScalar for Complex<$r> {
            type Fft = ComplexFftPair<$r>;
        }

        impl FftPair<$r> for RealFftPair<$r> {
            fn new(n: usize) -> Self {
                let mut planner = RealFftPlanner::<$r>::new();
                Self { r2c: planner.plan_fft_forward(n), c2r: planner.plan_fft_inverse(n) }
            }
            fn spectrum_len(n: usize) -> usize {
                n / 2 + 1
            }
            fn scratch_len(&self) -> usize {
                self.r2c.get_scratch_len().max(self.c2r.get_scratch_len())
            }
            fn forward(&self, signal: &mut [$r], spectrum: &mut [Complex<$r>], scratch: &mut [Complex<$r>]) {
                // The only error of R2C is a wrong buffer length: a bug.
                self.r2c.process_with_scratch(signal, spectrum, scratch).expect("buffer lengths");
            }
            fn backward(&self, spectrum: &mut [Complex<$r>], signal: &mut [$r], scratch: &mut [Complex<$r>]) {
                match self.c2r.process_with_scratch(spectrum, signal, scratch) {
                    Ok(()) => {}
                    // realfft found a nonzero imaginary part in bin 0 or n/2,
                    // zeroed it and transformed anyway. For finite data the
                    // product of two R2C spectra never has one; for non-finite
                    // data `0 * inf = NaN` appears there and the output is
                    // non-finite regardless. Nothing to report at this level.
                    Err(FftError::InputValues(..)) => {
                        crate::INPUT_VALUES_SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    Err(e) => panic!("buffer lengths: {e}"),
                }
            }
        }

        impl FftPair<Complex<$r>> for ComplexFftPair<$r> {
            fn new(n: usize) -> Self {
                let mut planner = FftPlanner::<$r>::new();
                Self { fwd: planner.plan_fft_forward(n), bwd: planner.plan_fft_inverse(n) }
            }
            fn spectrum_len(n: usize) -> usize {
                n
            }
            fn scratch_len(&self) -> usize {
                self.fwd.get_outofplace_scratch_len().max(self.bwd.get_outofplace_scratch_len())
            }
            fn forward(&self, signal: &mut [Complex<$r>], spectrum: &mut [Complex<$r>], scratch: &mut [Complex<$r>]) {
                self.fwd.process_outofplace_with_scratch(signal, spectrum, scratch);
            }
            fn backward(&self, spectrum: &mut [Complex<$r>], signal: &mut [Complex<$r>], scratch: &mut [Complex<$r>]) {
                self.bwd.process_outofplace_with_scratch(spectrum, signal, scratch);
            }
        }
    };
}

impl_fft!(f32);
impl_fft!(f64);
