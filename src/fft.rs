//! The FFT of the crate: a forward and a backward transform of one length, for
//! real and for complex signals, and the storage they take.

use std::sync::Arc;

use num_complex::Complex;
use realfft::{ComplexToReal, FftError, RealFftPlanner, RealToComplex};
use rustfft::{Fft, FftPlanner};

use crate::scalar::{Field, Real, Scalar};
use crate::storage::Storage;

/// The real type of a scalar, named through the sealed side of the scalar
/// trait: the FFT pair is an associated type of that side.
type FieldReal<T> = <T as faer::traits::ComplexField>::Real;

/// A forward and a backward transform of one length, unnormalized, with the
/// sign convention of FFTW (forward: $e^{-2 \pi i jk / N}$). The plans are
/// created once, by [`FftPair::new`].
///
/// The pair of a scalar is the associated type `Fft` of its sealed side:
/// `realfft` for the real scalars, `rustfft` for the complex ones.
pub trait FftPair<T: Field>: Sized + Send + Sync {
    /// Plans both transforms of length `n`.
    fn new(n: usize) -> Self;
    /// Length of the spectrum of a signal of length `n`.
    fn spectrum_len(n: usize) -> usize;
    /// Length of the scratch buffer either direction needs.
    fn scratch_len(&self) -> usize;
    /// `spectrum <- FFT[signal]`; `signal` is overwritten.
    fn forward(
        &self,
        signal: &mut [T],
        spectrum: &mut [Complex<FieldReal<T>>],
        scratch: &mut [Complex<FieldReal<T>>],
    );
    /// `signal <- IFFT[spectrum]`, unnormalized; `spectrum` is overwritten.
    fn backward(
        &self,
        spectrum: &mut [Complex<FieldReal<T>>],
        signal: &mut [T],
        scratch: &mut [Complex<FieldReal<T>>],
    );
}

/// R2C and C2R transforms of `realfft`; the spectrum has `n / 2 + 1` entries.
pub struct RealFftPair<R> {
    r2c: Arc<dyn RealToComplex<R>>,
    c2r: Arc<dyn ComplexToReal<R>>,
}

/// C2C transforms of `rustfft`.
pub struct ComplexFftPair<R> {
    forward: Arc<dyn Fft<R>>,
    backward: Arc<dyn Fft<R>>,
}

macro_rules! impl_fft_scalar {
    ($real:ty) => {
        impl FftPair<$real> for RealFftPair<$real> {
            fn new(n: usize) -> Self {
                let mut planner = RealFftPlanner::<$real>::new();
                Self {
                    r2c: planner.plan_fft_forward(n),
                    c2r: planner.plan_fft_inverse(n),
                }
            }

            fn spectrum_len(n: usize) -> usize {
                n / 2 + 1
            }

            fn scratch_len(&self) -> usize {
                self.r2c.get_scratch_len().max(self.c2r.get_scratch_len())
            }

            fn forward(
                &self,
                signal: &mut [$real],
                spectrum: &mut [Complex<$real>],
                scratch: &mut [Complex<$real>],
            ) {
                let scratch = &mut scratch[..self.r2c.get_scratch_len()];
                // The only error of R2C is a wrong buffer length: a bug.
                self.r2c
                    .process_with_scratch(signal, spectrum, scratch)
                    .expect("the buffers have the lengths of the plan");
            }

            fn backward(
                &self,
                spectrum: &mut [Complex<$real>],
                signal: &mut [$real],
                scratch: &mut [Complex<$real>],
            ) {
                let scratch = &mut scratch[..self.c2r.get_scratch_len()];
                match self.c2r.process_with_scratch(spectrum, signal, scratch) {
                    // `InputValues`: realfft found a nonzero imaginary part
                    // in bin 0 or n / 2, zeroed it and transformed anyway.
                    // The product of two R2C spectra of finite data has none;
                    // with non-finite data the product is non-finite either
                    // way. Rejecting such data is not the task of this kernel.
                    Ok(()) | Err(FftError::InputValues(..)) => {}
                    Err(error) => panic!("the buffers have the lengths of the plan: {error}"),
                }
            }
        }

        impl FftPair<Complex<$real>> for ComplexFftPair<$real> {
            fn new(n: usize) -> Self {
                let mut planner = FftPlanner::<$real>::new();
                Self {
                    forward: planner.plan_fft_forward(n),
                    backward: planner.plan_fft_inverse(n),
                }
            }

            fn spectrum_len(n: usize) -> usize {
                n
            }

            fn scratch_len(&self) -> usize {
                self.forward
                    .get_outofplace_scratch_len()
                    .max(self.backward.get_outofplace_scratch_len())
            }

            fn forward(
                &self,
                signal: &mut [Complex<$real>],
                spectrum: &mut [Complex<$real>],
                scratch: &mut [Complex<$real>],
            ) {
                let scratch = &mut scratch[..self.forward.get_outofplace_scratch_len()];
                self.forward
                    .process_outofplace_with_scratch(signal, spectrum, scratch);
            }

            fn backward(
                &self,
                spectrum: &mut [Complex<$real>],
                signal: &mut [Complex<$real>],
                scratch: &mut [Complex<$real>],
            ) {
                let scratch = &mut scratch[..self.backward.get_outofplace_scratch_len()];
                self.backward
                    .process_outofplace_with_scratch(spectrum, signal, scratch);
            }
        }
    };
}

impl_fft_scalar!(f32);
impl_fft_scalar!(f64);

/// The large buffers of an [`FftPair`] of the length `n`: the two plans, and a
/// scratch buffer of the length it asks for. Nothing is allocated.
///
/// The numbers of vectors are measured on arm64, with rustfft 6.4 and realfft
/// 3.5; rustfft chooses its algorithms by the features of the processor. For
/// the lengths $2^a$ and $3 \cdot 2^a$ the plans take the twiddle factors, about
/// 2 vectors, and there is no scratch buffer. Every other length counts as the
/// worst case: with a large prime factor, rustfft computes the transform as a
/// convolution with FFTs of a larger length, for which the plans take up to 14
/// vectors and the scratch buffer up to 7.
pub(crate) fn storage<T: Scalar>(n: usize) -> Storage {
    let short = n.is_power_of_two() || (n % 3 == 0 && (n / 3).is_power_of_two());
    Storage::new().vectors::<Complex<Real<T>>>(if short { 3 } else { 21 }, n)
}

#[cfg(test)]
mod tests {
    use std::ops::Range;

    use super::*;
    use crate::test_support::{TestScalar, assert_storage_is_close, in_all_scalars};

    /// The estimate against the bytes held by a pair of the length `n` and its
    /// scratch buffer.
    fn compare_with_held<T: TestScalar>(n: usize, bounds: Range<f64>) {
        let run = || {
            let pair = <T::Fft as FftPair<T>>::new(n);
            let zero = Complex::new(T::real_from_f64(0.0), T::real_from_f64(0.0));
            let scratch = vec![zero; pair.scratch_len()];
            (pair, scratch)
        };
        let label = format!("{}, {n}", T::TAG);
        assert_storage_is_close(&label, storage::<T>(n), bounds, run);
    }

    fn the_storage_is_close_to_what_is_held<T: TestScalar>() {
        for n in [1024, 1536, 4096, 6144, 65_536] {
            compare_with_held::<T>(n, 1.0..3.0);
        }
        // Prime numbers that take the most of all lengths measured. With AVX
        // rustfft takes a shorter convolution for them, and less storage.
        for n in [1031, 4099, 65_539] {
            compare_with_held::<T>(n, 0.99..1.6);
        }
        // Lengths that take less, down to those without a large prime factor.
        for n in [1000, 10_007, 60_060] {
            compare_with_held::<T>(n, 1.0..20.0);
        }
    }

    #[test]
    fn the_storage_is_close_to_what_is_held_in_all_scalars() {
        in_all_scalars!(the_storage_is_close_to_what_is_held);
    }
}
