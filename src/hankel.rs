//! The Hankel matrix as an operator: products with the matrix and with its
//! transpose by FFT, without forming the matrix.
//!
//! Port of `hankel_matrix.hpp`. The $m \times n$ Hankel matrix
//! $H_{ij} = h_{i+j}$ is a block of a circulant matrix of order $N \ge m + n - 1$,
//! so a product with it is a cyclic convolution: three FFTs of length $N$,
//! one of which (the spectrum of the coefficients) is computed once.
//!
//! [`HankelOperator`] implements faer's `LinOp` / `BiLinOp`.

use std::fmt;
use std::sync::Arc;

use faer::dyn_stack::{MemBuffer, MemStack, StackReq};
use faer::matrix_free::{BiLinOp, LinOp};
use faer::reborrow::ReborrowMut;
use faer::{MatMut, MatRef, Par};
use num_complex::Complex;
use num_traits::{NumCast, One, Zero};
use realfft::{ComplexToReal, FftError, RealFftPlanner, RealToComplex};
use rustfft::{Fft, FftPlanner};

use crate::scalar::{Field, Real, Scalar};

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

/// The FFT length of a `rows x cols` Hankel matrix: the smallest even number
/// of the form $2^a$ or $3 \cdot 2^a$ that is at least `rows + cols - 1`.
///
/// The oracle takes the smallest even number instead, which is slow in
/// rustfft when it has a large prime factor. Both rules give the same length
/// when `rows + cols - 1` is a power of two.
fn fft_len(rows: usize, cols: usize) -> usize {
    let even = 2 * ((rows + cols) / 2);
    let power = even.next_power_of_two();
    if power >= 4 && power / 4 * 3 >= even {
        power / 4 * 3
    } else {
        power
    }
}

fn complex_zero<T: Scalar>() -> Complex<Real<T>> {
    Complex::new(Real::<T>::zero(), Real::<T>::zero())
}

fn zero<T: Scalar>() -> T {
    T::from_real(Real::<T>::zero())
}

/// The `rows x cols` Hankel matrix $H_{ij} = h_{i+j}$ of the coefficients
/// $h_0, \dots, h_{\mathrm{rows} + \mathrm{cols} - 2}$, as an operator.
///
/// The four products of faer's `LinOp` / `BiLinOp` (`apply`, `conj_apply`,
/// `transpose_apply`, `adjoint_apply`) overwrite their destination. They take
/// their work buffers from the `MemStack`, sized by `apply_scratch`, and
/// allocate nothing; a block right-hand side is processed column by column
/// and `Par` is ignored.
///
/// The operator holds the FFT plans and the spectrum of the coefficients, not
/// the coefficients. The plans are created by [`HankelOperator::new`] and
/// kept by [`HankelOperator::set_coeffs`].
pub(crate) struct HankelOperator<T: Scalar> {
    rows: usize,
    cols: usize,
    /// FFT length.
    n: usize,
    fft: T::Fft,
    fft_scratch_len: usize,
    /// Spectrum of the first column of the circulant matrix, scaled by
    /// `1 / n`.
    spectrum: Vec<Complex<Real<T>>>,
    /// [DEBUG-86] the same operator in double precision.
    wide: Option<Box<HankelOperator<crate::diag::C64>>>,
}

impl<T: Scalar> fmt::Debug for HankelOperator<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HankelOperator")
            .field("rows", &self.rows)
            .field("cols", &self.cols)
            .field("fft_len", &self.n)
            .finish_non_exhaustive()
    }
}

impl<T: Scalar> HankelOperator<T> {
    /// The `rows x cols` Hankel matrix of `coeffs`.
    ///
    /// # Panics
    ///
    /// When `rows` or `cols` is zero or `coeffs.len() != rows + cols - 1`.
    pub(crate) fn new(rows: usize, cols: usize, coeffs: &[T]) -> Self {
        assert!(rows > 0 && cols > 0, "a Hankel matrix has no empty side");
        let n = fft_len(rows, cols);
        let fft = <T::Fft as FftPair<T>>::new(n);
        let mut operator = Self {
            rows,
            cols,
            n,
            fft_scratch_len: fft.scratch_len(),
            fft,
            spectrum: vec![complex_zero::<T>(); <T::Fft as FftPair<T>>::spectrum_len(n)],
            wide: None,
        };
        let mut buffer = MemBuffer::new(operator.set_coeffs_scratch());
        operator.set_coeffs(coeffs, MemStack::new(&mut buffer));
        operator
    }

    /// Length of the FFTs of a product.
    #[cfg(test)]
    pub(crate) fn fft_len(&self) -> usize {
        self.n
    }

    /// The stack [`HankelOperator::set_coeffs`] needs.
    pub(crate) fn set_coeffs_scratch(&self) -> StackReq {
        StackReq::new::<T>(self.n).and(StackReq::new::<Complex<Real<T>>>(self.fft_scratch_len))
    }

    /// Replaces the coefficients, keeping the shape and the FFT plans.
    ///
    /// # Panics
    ///
    /// When `coeffs.len() != rows + cols - 1`.
    pub(crate) fn set_coeffs(&mut self, coeffs: &[T], stack: &mut MemStack) {
        assert_eq!(coeffs.len(), self.rows + self.cols - 1);
        if crate::diag::audited::<T>("fft") {
            let wide: Vec<_> = coeffs.iter().map(|&x| crate::diag::w(x)).collect();
            self.wide = Some(Box::new(HankelOperator::new(self.rows, self.cols, &wide)));
        }
        let n = self.n;
        let (mut work, stack) = stack.make_with(n, |_| zero::<T>());
        let (mut scratch, _) = stack.make_with(self.fft_scratch_len, |_| complex_zero::<T>());

        // First column of the circulant matrix: the last `rows` coefficients,
        // the zero padding, the first `cols - 1` coefficients.
        let nhead = self.rows;
        let ntail = self.cols - 1;
        work[..nhead].copy_from_slice(&coeffs[coeffs.len() - nhead..]);
        work[n - ntail..].copy_from_slice(&coeffs[..ntail]);

        self.fft
            .forward(&mut work, &mut self.spectrum, &mut scratch);
        let scale = Real::<T>::one() / <Real<T> as NumCast>::from(n).unwrap();
        for c in &mut self.spectrum {
            *c = Complex::new(c.re * scale, c.im * scale);
        }
    }

    fn product_scratch(&self) -> StackReq {
        StackReq::new::<T>(self.n)
            .and(StackReq::new::<Complex<Real<T>>>(self.spectrum.len()))
            .and(StackReq::new::<Complex<Real<T>>>(self.fft_scratch_len))
    }

    /// `out <- H rhs` (`transpose == false`) or `out <- H^T rhs`, column by
    /// column; with `conj`, the product with the conjugate of the matrix.
    fn product(
        &self,
        mut out: MatMut<'_, T>,
        rhs: MatRef<'_, T>,
        transpose: bool,
        conj: bool,
        stack: &mut MemStack,
    ) {
        let n = self.n;
        let (nin, nout) = if transpose {
            (self.rows, self.cols)
        } else {
            (self.cols, self.rows)
        };
        assert_eq!(rhs.nrows(), nin);
        assert_eq!(out.nrows(), nout);
        assert_eq!(out.ncols(), rhs.ncols());
        let (mut work, stack) = stack.make_with(n, |_| zero::<T>());
        let (mut xaux, stack) = stack.make_with(self.spectrum.len(), |_| complex_zero::<T>());
        let (mut scratch, _) = stack.make_with(self.fft_scratch_len, |_| complex_zero::<T>());
        let conj_if = |x: T| if conj { x.conj() } else { x };

        // The reversed right-hand side goes to the head of the work vector
        // for `H` and to its tail for `H^T`; the product is read from the
        // head for `H` and from the tail for `H^T`.
        let (in_at, out_at) = if transpose {
            (n - nin, n - nout)
        } else {
            (0, 0)
        };
        for j in 0..rhs.ncols() {
            work[..in_at].fill(zero::<T>());
            work[in_at + nin..].fill(zero::<T>());
            let reversed = &mut work[in_at..in_at + nin];
            if let Some(column) = rhs.col(j).try_as_col_major() {
                for (w, &x) in reversed.iter_mut().zip(column.as_slice().iter().rev()) {
                    *w = conj_if(x);
                }
            } else {
                for (i, w) in reversed.iter_mut().enumerate() {
                    *w = conj_if(rhs[(nin - 1 - i, j)]);
                }
            }

            self.fft.forward(&mut work, &mut xaux, &mut scratch);
            for (x, &c) in xaux.iter_mut().zip(&self.spectrum) {
                *x *= c;
            }
            self.fft.backward(&mut xaux, &mut work, &mut scratch);

            let product = &work[out_at..out_at + nout];
            if let Some(column) = out.rb_mut().col_mut(j).try_as_col_major_mut() {
                for (y, &w) in column.as_slice_mut().iter_mut().zip(product) {
                    *y = conj_if(w);
                }
            } else {
                for (i, &w) in product.iter().enumerate() {
                    out[(i, j)] = conj_if(w);
                }
            }
        }
        if let Some(wide) = &self.wide {
            // [DEBUG-86]
            use crate::diag;
            let x: Vec<_> = (0..nin).map(|i| diag::w(rhs[(i, 0)])).collect();
            let mut y = vec![diag::C64::new(0.0, 0.0); nout];
            let mut buffer = MemBuffer::new(wide.product_scratch());
            wide.product(
                MatMut::from_column_major_slice_mut(&mut y, nout, 1),
                MatRef::from_column_major_slice(&x, nin, 1),
                transpose,
                conj,
                MemStack::new(&mut buffer),
            );
            let (mut error, mut size) = (0.0f64, 0.0f64);
            for (i, &y) in y.iter().enumerate() {
                error += (diag::w(out[(i, 0)]) - y).norm_sqr();
                size += y.norm_sqr();
                if diag::wide("fft") {
                    out[(i, 0)] = diag::n(y);
                }
            }
            diag::record("fft", nout, (error / size).sqrt());
        }
        if let Ok(level) = std::env::var("DIAG_NOISE") {
            // [DEBUG-79] white noise of the relative size `level` on the
            // product, as the rounding errors of the FFTs in single precision.
            use std::sync::atomic::{AtomicU64, Ordering};
            static STATE: AtomicU64 = AtomicU64::new(0x79);
            let level: f64 = level.parse().unwrap();
            let nrows = out.nrows();
            for j in 0..out.ncols() {
                let mut norm2 = 0.0f64;
                for i in 0..nrows {
                    norm2 += <f64 as NumCast>::from(out[(i, j)].abs2()).unwrap();
                }
                let sigma = level * (3.0 * norm2 / nrows as f64).sqrt();
                let mut state = STATE.load(Ordering::Relaxed);
                for i in 0..nrows {
                    state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                    let mut z = state;
                    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                    z ^= z >> 31;
                    let uniform = (z >> 11) as f64 / (1u64 << 52) as f64 - 1.0;
                    let noise = <Real<T> as NumCast>::from(sigma * uniform).unwrap();
                    out[(i, j)] = out[(i, j)] + T::from_real(noise);
                }
                STATE.store(state, Ordering::Relaxed);
            }
        }
    }
}

impl<T: Scalar> LinOp<T> for HankelOperator<T> {
    fn apply_scratch(&self, _rhs_ncols: usize, _par: Par) -> StackReq {
        self.product_scratch()
    }

    fn nrows(&self) -> usize {
        self.rows
    }

    fn ncols(&self) -> usize {
        self.cols
    }

    fn apply(&self, out: MatMut<'_, T>, rhs: MatRef<'_, T>, _par: Par, stack: &mut MemStack) {
        self.product(out, rhs, false, false, stack);
    }

    fn conj_apply(&self, out: MatMut<'_, T>, rhs: MatRef<'_, T>, _par: Par, stack: &mut MemStack) {
        self.product(out, rhs, false, true, stack);
    }
}

impl<T: Scalar> BiLinOp<T> for HankelOperator<T> {
    fn transpose_apply_scratch(&self, _rhs_ncols: usize, _par: Par) -> StackReq {
        self.product_scratch()
    }

    fn transpose_apply(
        &self,
        out: MatMut<'_, T>,
        rhs: MatRef<'_, T>,
        _par: Par,
        stack: &mut MemStack,
    ) {
        self.product(out, rhs, true, false, stack);
    }

    fn adjoint_apply(
        &self,
        out: MatMut<'_, T>,
        rhs: MatRef<'_, T>,
        _par: Par,
        stack: &mut MemStack,
    ) {
        self.product(out, rhs, true, true, stack);
    }
}

#[cfg(test)]
mod tests {
    use faer::Mat;
    use serde_json::Value;

    use super::*;
    use crate::fixtures;
    use crate::test_support::{Random, TestScalar};

    /// [DEBUG-79] The rounding error of a product with the Hankel matrix of
    /// the sinc samples in single precision, against double precision, by
    /// block of rows.
    #[test]
    fn diag_79_product_error() {
        for log2 in [14u32, 16, 18, 20] {
            let n = 1usize << log2;
            let (rows, cols) = (n / 2, n / 2 + 1);
            let sinc = |k: usize| {
                let x = k as f64 / 16.0;
                if x < 1e-4 {
                    1.0 - x * x / 6.0
                } else {
                    x.sin() / x
                }
            };
            let wide: Vec<f64> = (0..n).map(sinc).collect();
            let narrow: Vec<f32> = wide.iter().map(|&x| x as f32).collect();
            let mut state = 7u64;
            let v: Vec<f32> = (0..cols)
                .map(|_| {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    ((state >> 40) as f64 / 8_388_608.0 - 1.0) as f32
                })
                .collect();
            let norm = v.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
            let v64: Vec<f64> = v.iter().map(|&x| x as f64 / norm).collect();
            let v32: Vec<f32> = v64.iter().map(|&x| x as f32).collect();
            let v64: Vec<f64> = v32.iter().map(|&x| x as f64).collect();
            let h64 = HankelOperator::<f64>::new(rows, cols, &wide);
            let h32 = HankelOperator::<f32>::new(rows, cols, &narrow);
            let rhs64 = Mat::from_fn(cols, 1, |i, _| v64[i]);
            let rhs32 = Mat::from_fn(cols, 1, |i, _| v32[i]);
            let y64 = multiply(&h64, Product::Apply, &rhs64);
            let y32 = multiply(&h32, Product::Apply, &rhs32);
            let total = (0..rows).map(|i| y64[(i, 0)].powi(2)).sum::<f64>().sqrt();
            let total_err = (0..rows)
                .map(|i| (y32[(i, 0)] as f64 - y64[(i, 0)]).powi(2))
                .sum::<f64>()
                .sqrt();
            println!(
                "[DEBUG-79] N=2^{log2}: |Hv| {total:.3e} |error| {total_err:.3e} relative {:.3e}",
                total_err / total
            );
            let blocks = 8;
            for b in 0..blocks {
                let range = b * rows / blocks..(b + 1) * rows / blocks;
                let len = range.len() as f64;
                let rms = (range.clone().map(|i| y64[(i, 0)].powi(2)).sum::<f64>() / len).sqrt();
                let err = (range
                    .map(|i| (y32[(i, 0)] as f64 - y64[(i, 0)]).powi(2))
                    .sum::<f64>()
                    / len)
                    .sqrt();
                println!(
                    "[DEBUG-79]   rows block {b}: rms(Hv) {rms:.3e} rms(error) {err:.3e} ratio {:.3e}",
                    err / rms
                );
            }
        }
    }

    fn vector<T: TestScalar>(value: &Value) -> Vec<T> {
        value
            .as_array()
            .unwrap()
            .iter()
            .map(T::from_fixture)
            .collect()
    }

    /// The four products of a `BiLinOp`.
    #[derive(Clone, Copy, Debug)]
    enum Product {
        Apply,
        Conjugate,
        Transpose,
        Adjoint,
    }

    /// One product of `operator` with the columns of `rhs`, on a stack of
    /// exactly the size the operator asks for.
    fn multiply<T: Scalar>(operator: &impl BiLinOp<T>, product: Product, rhs: &Mat<T>) -> Mat<T> {
        let par = Par::Seq;
        let (nout, req) = match product {
            Product::Apply | Product::Conjugate => {
                (operator.nrows(), operator.apply_scratch(rhs.ncols(), par))
            }
            Product::Transpose | Product::Adjoint => (
                operator.ncols(),
                operator.transpose_apply_scratch(rhs.ncols(), par),
            ),
        };
        let mut out = Mat::from_fn(nout, rhs.ncols(), |_, _| {
            T::from_real(<Real<T> as num_traits::Float>::nan())
        });
        let mut buffer = MemBuffer::new(req);
        let stack = MemStack::new(&mut buffer);
        match product {
            Product::Apply => operator.apply(out.as_mut(), rhs.as_ref(), par, stack),
            Product::Conjugate => operator.conj_apply(out.as_mut(), rhs.as_ref(), par, stack),
            Product::Transpose => operator.transpose_apply(out.as_mut(), rhs.as_ref(), par, stack),
            Product::Adjoint => operator.adjoint_apply(out.as_mut(), rhs.as_ref(), par, stack),
        }
        out
    }

    /// The error of the vector `got` relative to the norm of `expected`, in
    /// units of the machine epsilon of the real type (ADR 0001).
    fn deviation<T: TestScalar>(got: &[T], expected: &[Complex<f64>]) -> f64 {
        assert_eq!(got.len(), expected.len());
        let norm = |squares: f64| squares.sqrt();
        let error = norm(
            got.iter()
                .zip(expected)
                .map(|(&g, &e)| (g.to_c64() - e).norm_sqr())
                .sum(),
        );
        let scale = norm(expected.iter().map(|e| e.norm_sqr()).sum());
        let deviation = error / scale / T::EPSILON;
        // A NaN in the product must not pass as "not greater than".
        if deviation.is_nan() {
            f64::INFINITY
        } else {
            deviation
        }
    }

    fn column<T: Scalar>(matrix: &Mat<T>, j: usize) -> Vec<T> {
        (0..matrix.nrows()).map(|i| matrix[(i, j)]).collect()
    }

    fn products_agree_with_the_oracle<T: TestScalar>(variant: &str) {
        let name = format!("kernel/hankel_matvec_{variant}_{}.json", T::TAG);
        let Some(fixture) = fixtures::load(&name) else {
            return;
        };
        let rows = fixture.input["rows"].as_u64().unwrap() as usize;
        let cols = fixture.input["cols"].as_u64().unwrap() as usize;
        let coeffs: Vec<T> = vector(&fixture.input["coeffs"]);
        let x: Vec<T> = vector(&fixture.input["x"]);
        let y: Vec<T> = vector(&fixture.input["y"]);
        let x = Mat::from_fn(cols, 1, |i, _| x[i]);
        let y = Mat::from_fn(rows, 1, |i, _| y[i]);

        let operator = HankelOperator::new(rows, cols, &coeffs);

        for (product, rhs, key) in [
            (Product::Apply, &x, "apply"),
            (Product::Conjugate, &x, "apply_conjugate"),
            (Product::Transpose, &y, "apply_transpose"),
            (Product::Adjoint, &y, "apply_adjoint"),
        ] {
            let got = column(&multiply(&operator, product, rhs), 0);
            let expected: Vec<Complex<f64>> = vector::<T>(&fixture.output[key])
                .into_iter()
                .map(T::to_c64)
                .collect();
            let deviation = deviation(&got, &expected);
            assert!(
                deviation <= 100.0,
                "{name}, {key}: {deviation} epsilon from the oracle"
            );
        }
    }

    macro_rules! oracle_tests {
        ($($name:ident: $variant:literal;)*) => {$(
            #[test]
            fn $name() {
                products_agree_with_the_oracle::<f32>($variant);
                products_agree_with_the_oracle::<Complex<f32>>($variant);
                products_agree_with_the_oracle::<f64>($variant);
                products_agree_with_the_oracle::<Complex<f64>>($variant);
            }
        )*};
    }

    oracle_tests! {
        products_agree_with_the_oracle_with_zero_padding: "random_60x41";
        products_agree_with_the_oracle_without_zero_padding: "random_60x40";
        products_agree_with_the_oracle_on_samples_of_the_sinc_function: "sinc_n256";
    }

    #[test]
    fn the_fft_length_is_the_smallest_even_power_of_two_or_three_times_one() {
        // (rows, cols, length); rows + cols - 1 is given in the comments.
        for (rows, cols, expected) in [
            (1, 1, 2),          // 1
            (2, 1, 2),          // 2
            (2, 2, 4),          // 3: 3 = 3 * 2^0 is odd
            (3, 3, 6),          // 5
            (4, 4, 8),          // 7
            (5, 5, 12),         // 9
            (7, 7, 16),         // 13
            (60, 40, 128),      // 99
            (60, 41, 128),      // 100
            (49, 48, 96),       // 96
            (49, 49, 128),      // 97
            (128, 129, 256),    // 256
            (129, 129, 384),    // 257
            (2000, 2001, 4096), // 4000
        ] {
            let coeffs = vec![0.0f64; rows + cols - 1];

            let operator = HankelOperator::new(rows, cols, &coeffs);

            assert_eq!(operator.fft_len(), expected, "{rows} x {cols}");
        }
    }

    const PRODUCTS: [Product; 4] = [
        Product::Apply,
        Product::Conjugate,
        Product::Transpose,
        Product::Adjoint,
    ];

    /// The shapes of the tests that do not read the oracle: `rows + cols - 1`
    /// even and odd, a single row, a single column, with and without zero
    /// padding in the FFT.
    const SHAPES: [(usize, usize); 12] = [
        (1, 1),
        (1, 6),
        (6, 1),
        (2, 2),
        (6, 4),
        (4, 6),
        (7, 5),
        (6, 5),
        (5, 6),
        (33, 20),
        (64, 65),
        (65, 65),
    ];

    fn products_agree_with_the_dense_matrix<T: TestScalar>() {
        let mut random = Random(0x33);
        for (rows, cols) in SHAPES {
            let coeffs: Vec<T> = (0..rows + cols - 1).map(|_| random.scalar()).collect();
            let dense = Mat::from_fn(rows, cols, |i, j| coeffs[i + j]);
            let operator = HankelOperator::new(rows, cols, &coeffs);
            assert_eq!((operator.nrows(), operator.ncols()), (rows, cols));

            for product in PRODUCTS {
                let nin = match product {
                    Product::Apply | Product::Conjugate => cols,
                    Product::Transpose | Product::Adjoint => rows,
                };
                // A block right-hand side: every column is a product.
                let rhs = random.matrix::<T>(nin, 3);

                let got = multiply(&operator, product, &rhs);

                let expected = multiply(&dense, product, &rhs);
                for j in 0..rhs.ncols() {
                    let expected: Vec<_> =
                        column(&expected, j).into_iter().map(T::to_c64).collect();
                    let deviation = deviation(&column(&got, j), &expected);
                    assert!(
                        deviation <= 100.0,
                        "{} {rows} x {cols}, {product:?}, column {j}: \
                         {deviation} epsilon from the dense product",
                        T::TAG
                    );
                }
            }
        }
    }

    #[test]
    fn products_agree_with_the_dense_matrix_for_even_and_odd_dimensions() {
        products_agree_with_the_dense_matrix::<f32>();
        products_agree_with_the_dense_matrix::<Complex<f32>>();
        products_agree_with_the_dense_matrix::<f64>();
        products_agree_with_the_dense_matrix::<Complex<f64>>();
    }

    fn strided_columns_give_the_product_of_contiguous_ones<T: TestScalar>() {
        let mut random = Random(0x12);
        let (rows, cols) = (7, 5);
        let coeffs: Vec<T> = (0..rows + cols - 1).map(|_| random.scalar()).collect();
        let operator = HankelOperator::new(rows, cols, &coeffs);
        let par = Par::Seq;
        let mut buffer = MemBuffer::new(
            operator
                .apply_scratch(2, par)
                .or(operator.transpose_apply_scratch(2, par)),
        );
        let stack = MemStack::new(&mut buffer);

        for product in PRODUCTS {
            let (nin, nout) = match product {
                Product::Apply | Product::Conjugate => (cols, rows),
                Product::Transpose | Product::Adjoint => (rows, cols),
            };
            let rhs = random.matrix::<T>(nin, 2);
            // The same right-hand side, stored upside down and read through
            // a view with a negative row stride; the destination likewise.
            let stored = Mat::from_fn(nin, 2, |i, j| rhs[(nin - 1 - i, j)]);
            let rhs_view = stored.as_ref().reverse_rows();
            let mut out_stored = Mat::from_fn(nout, 2, |_, _| zero::<T>());
            let out_view = out_stored.as_mut().reverse_rows_mut();

            match product {
                Product::Apply => operator.apply(out_view, rhs_view, par, stack),
                Product::Conjugate => operator.conj_apply(out_view, rhs_view, par, stack),
                Product::Transpose => operator.transpose_apply(out_view, rhs_view, par, stack),
                Product::Adjoint => operator.adjoint_apply(out_view, rhs_view, par, stack),
            }

            let expected = multiply(&operator, product, &rhs);
            let got = Mat::from_fn(nout, 2, |i, j| out_stored[(nout - 1 - i, j)]);
            assert_eq!(got, expected, "{} {product:?}", T::TAG);
        }
    }

    #[test]
    fn strided_columns_give_the_product_of_contiguous_ones_in_all_scalars() {
        strided_columns_give_the_product_of_contiguous_ones::<f32>();
        strided_columns_give_the_product_of_contiguous_ones::<Complex<f32>>();
        strided_columns_give_the_product_of_contiguous_ones::<f64>();
        strided_columns_give_the_product_of_contiguous_ones::<Complex<f64>>();
    }

    fn replaced_coefficients_give_the_operator_of_the_new_ones<T: TestScalar>() {
        let mut random = Random(0x5e7);
        let (rows, cols) = (9, 6);
        let old: Vec<T> = (0..rows + cols - 1).map(|_| random.scalar()).collect();
        let new: Vec<T> = (0..rows + cols - 1).map(|_| random.scalar()).collect();
        let mut operator = HankelOperator::new(rows, cols, &old);
        let mut buffer = MemBuffer::new(operator.set_coeffs_scratch());

        operator.set_coeffs(&new, MemStack::new(&mut buffer));

        let fresh = HankelOperator::new(rows, cols, &new);
        let x = random.matrix::<T>(cols, 1);
        let y = random.matrix::<T>(rows, 1);
        for (product, rhs) in [(Product::Apply, &x), (Product::Adjoint, &y)] {
            assert_eq!(
                multiply(&operator, product, rhs),
                multiply(&fresh, product, rhs),
                "{} {product:?}",
                T::TAG
            );
        }
    }

    #[test]
    fn replaced_coefficients_give_the_operator_of_the_new_ones_in_all_scalars() {
        replaced_coefficients_give_the_operator_of_the_new_ones::<f32>();
        replaced_coefficients_give_the_operator_of_the_new_ones::<Complex<f32>>();
        replaced_coefficients_give_the_operator_of_the_new_ones::<f64>();
        replaced_coefficients_give_the_operator_of_the_new_ones::<Complex<f64>>();
    }

    fn repeated_products_allocate_nothing<T: TestScalar>() {
        let mut random = Random(0xa110c);
        // FFT lengths 2^a, 3 * 2^a, and one with zero padding.
        for (rows, cols) in [(128, 129), (49, 48), (60, 41)] {
            let coeffs: Vec<T> = (0..rows + cols - 1).map(|_| random.scalar()).collect();
            let mut operator = HankelOperator::new(rows, cols, &coeffs);
            let x = random.matrix::<T>(cols, 2);
            let y = random.matrix::<T>(rows, 2);
            let mut hx = Mat::from_fn(rows, 2, |_, _| zero::<T>());
            let mut hty = Mat::from_fn(cols, 2, |_, _| zero::<T>());
            let par = Par::Seq;
            let mut buffer = MemBuffer::new(
                operator
                    .apply_scratch(2, par)
                    .or(operator.transpose_apply_scratch(2, par))
                    .or(operator.set_coeffs_scratch()),
            );

            let allocations = crate::allocations::count(|| {
                let stack = MemStack::new(&mut buffer);
                for _ in 0..3 {
                    operator.apply(hx.as_mut(), x.as_ref(), par, stack);
                    operator.conj_apply(hx.as_mut(), x.as_ref(), par, stack);
                    operator.transpose_apply(hty.as_mut(), y.as_ref(), par, stack);
                    operator.adjoint_apply(hty.as_mut(), y.as_ref(), par, stack);
                    // Nor does a change of the coefficients.
                    operator.set_coeffs(&coeffs, stack);
                }
            });

            assert_eq!(allocations, 0, "{} {rows} x {cols}", T::TAG);
        }
    }

    #[test]
    fn repeated_products_allocate_nothing_in_all_scalars() {
        repeated_products_allocate_nothing::<f32>();
        repeated_products_allocate_nothing::<Complex<f32>>();
        repeated_products_allocate_nothing::<f64>();
        repeated_products_allocate_nothing::<Complex<f64>>();
    }
}
