//! PROTOTYPE (issue #12): port of `hankel_matrix.hpp`.
//!
//! The arithmetic is that of the C++ class, step for step: the circulant
//! embedding, the scaling of the auxiliary spectrum by `1 / n`, the reversed
//! right-hand side. Differences in shape, not in arithmetic:
//!
//! - no reference to the coefficients is kept (only their spectrum is needed);
//! - the products overwrite `y` (`y <- H x`) instead of `dst += alpha * H x`:
//!   the only caller passes `alpha = 1` and a zeroed destination;
//! - the FFT length is chosen by a `LengthRule`.

use num_complex::Complex;

use crate::fft::{FftPair, FftScalar};
use crate::linop::LinearOperator;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LengthRule {
    /// The rule of the C++ version: the smallest even `n >= rows + cols - 1`.
    Oracle,
    /// The smallest power of two `>= rows + cols - 1`.
    PowerOfTwo,
    /// The smallest number of the form `2^a` or `3 * 2^a` (`a >= 1`)
    /// `>= rows + cols - 1`.
    PowerOfTwoTimes3,
    /// The smallest even 5-smooth number (`2^a 3^b 5^c`) `>= rows + cols - 1`.
    Smooth5,
    /// The smallest even 11-smooth number `>= rows + cols - 1`.
    Smooth11,
}

fn is_smooth(mut n: usize, primes: &[usize]) -> bool {
    for &p in primes {
        while n % p == 0 {
            n /= p;
        }
    }
    n == 1
}

impl LengthRule {
    pub fn fft_len(self, rows: usize, cols: usize) -> usize {
        let even = 2 * ((rows + cols) / 2);
        match self {
            LengthRule::Oracle => even,
            LengthRule::PowerOfTwo => even.next_power_of_two(),
            LengthRule::PowerOfTwoTimes3 => {
                let p = even.next_power_of_two();
                if p / 4 * 3 >= even && p >= 4 { p / 4 * 3 } else { p }
            }
            LengthRule::Smooth5 => (even..).step_by(2).find(|&n| is_smooth(n, &[2, 3, 5])).unwrap(),
            LengthRule::Smooth11 => (even..).step_by(2).find(|&n| is_smooth(n, &[2, 3, 5, 7, 11])).unwrap(),
        }
    }
}

pub struct HankelMatrix<T: FftScalar> {
    rows: usize,
    cols: usize,
    fft: T::Fft,
    /// Spectrum of the first column of the circulant matrix, scaled by `1/n`.
    caux: Vec<Complex<T::Real>>,
    work: Vec<T>,
    xaux: Vec<Complex<T::Real>>,
    scratch: Vec<Complex<T::Real>>,
}

impl<T: FftScalar> HankelMatrix<T> {
    pub fn new(rows: usize, cols: usize, rule: LengthRule) -> Self {
        Self::with_fft_len(rows, cols, rule.fft_len(rows, cols))
    }

    pub fn with_fft_len(rows: usize, cols: usize, n: usize) -> Self {
        assert!(n + 1 >= rows + cols);
        let fft = T::Fft::new(n);
        let ns = T::Fft::spectrum_len(n);
        let czero = Complex::new(<T::Real as num_traits::Zero>::zero(), <T::Real as num_traits::Zero>::zero());
        Self {
            rows,
            cols,
            caux: vec![czero; ns],
            xaux: vec![czero; ns],
            scratch: vec![czero; fft.scratch_len()],
            work: vec![T::zero(); n],
            fft,
        }
    }

    pub fn fft_len(&self) -> usize {
        self.work.len()
    }

    /// Sets the matrix `H(i, j) = h[i + j]`. `h.len() == rows + cols - 1`.
    pub fn set_coeffs(&mut self, h: &[T]) {
        assert_eq!(h.len(), self.rows + self.cols - 1);
        let n = self.work.len();
        let nhead = self.rows;
        let ntail = self.cols - 1;
        self.work[..nhead].copy_from_slice(&h[h.len() - nhead..]);
        self.work[nhead..n - ntail].fill(T::zero());
        self.work[n - ntail..].copy_from_slice(&h[..ntail]);

        self.fft.forward(&mut self.work, &mut self.caux, &mut self.scratch);
        let scale = <T::Real as num_traits::One>::one() / <T::Real as num_traits::NumCast>::from(n).unwrap();
        for c in &mut self.caux {
            *c = Complex::new(c.re * scale, c.im * scale);
        }
    }

    fn convolve(&mut self) {
        self.fft.forward(&mut self.work, &mut self.xaux, &mut self.scratch);
        for (x, &c) in self.xaux.iter_mut().zip(&self.caux) {
            *x = *x * c;
        }
        self.fft.backward(&mut self.xaux, &mut self.work, &mut self.scratch);
    }

    fn apply_impl(&mut self, x: &[T], y: &mut [T], conj: bool) {
        assert_eq!(x.len(), self.cols);
        assert_eq!(y.len(), self.rows);
        // x' = [x(n-1), ..., x(0), 0, ..., 0]
        for (w, &xi) in self.work.iter_mut().zip(x.iter().rev()) {
            *w = if conj { xi.conj() } else { xi };
        }
        self.work[self.cols..].fill(T::zero());
        self.convolve();
        for (yi, &w) in y.iter_mut().zip(&self.work) {
            *yi = if conj { w.conj() } else { w };
        }
    }

    fn apply_transpose_impl(&mut self, x: &[T], y: &mut [T], conj: bool) {
        assert_eq!(x.len(), self.rows);
        assert_eq!(y.len(), self.cols);
        let n = self.work.len();
        // x' = [0, ..., 0, x(m-1), ..., x(0)]
        self.work[..n - self.rows].fill(T::zero());
        for (w, &xi) in self.work[n - self.rows..].iter_mut().zip(x.iter().rev()) {
            *w = if conj { xi.conj() } else { xi };
        }
        self.convolve();
        for (yi, &w) in y.iter_mut().zip(&self.work[n - self.cols..]) {
            *yi = if conj { w.conj() } else { w };
        }
    }

    /// `y <- conj(H) x`
    pub fn apply_conjugate(&mut self, x: &[T], y: &mut [T]) {
        self.apply_impl(x, y, !T::IS_REAL);
    }

    /// `y <- H^T x`
    pub fn apply_transpose(&mut self, x: &[T], y: &mut [T]) {
        self.apply_transpose_impl(x, y, false);
    }
}

impl<T: FftScalar> LinearOperator<T> for HankelMatrix<T> {
    fn nrows(&self) -> usize {
        self.rows
    }
    fn ncols(&self) -> usize {
        self.cols
    }
    fn apply(&mut self, x: &[T], y: &mut [T]) {
        self.apply_impl(x, y, false);
    }
    fn apply_adjoint(&mut self, x: &[T], y: &mut [T]) {
        self.apply_transpose_impl(x, y, !T::IS_REAL);
    }
}

