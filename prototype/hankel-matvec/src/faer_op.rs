//! PROTOTYPE (issue #12), second take on the seam: the Hankel operator behind
//! faer's own `LinOp` / `BiLinOp` (`faer::matrix_free`) instead of a
//! crate-local trait.
//!
//! faer's traits take `&self`, so the operator holds only immutable state
//! (the FFT pair and the spectrum of the coefficients). The work buffers of
//! one product are carved out of the `MemStack` the caller passes; their size
//! is reported by `apply_scratch`. The operator is `Sync`, so several
//! products can run at once, each with its own stack.

use faer::dyn_stack::{MemStack, StackReq};
use faer::matrix_free::{BiLinOp, LinOp};
use faer::reborrow::ReborrowMut;
use faer::{MatMut, MatRef, Par};
use num_complex::Complex;

use crate::fft::{FftPair, FftScalar};
use crate::hankel::LengthRule;
use crate::scalar::Scalar;

pub struct HankelOperator<T: FftScalar> {
    rows: usize,
    cols: usize,
    n: usize,
    fft: T::Fft,
    fft_scratch_len: usize,
    /// Spectrum of the first column of the circulant matrix, scaled by `1/n`.
    caux: Vec<Complex<T::Real>>,
}

impl<T: FftScalar> core::fmt::Debug for HankelOperator<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("HankelOperator").field("rows", &self.rows).field("cols", &self.cols).field("fft_len", &self.n).finish()
    }
}

fn czero<T: Scalar>() -> Complex<T::Real> {
    Complex::new(<T::Real as num_traits::Zero>::zero(), <T::Real as num_traits::Zero>::zero())
}

impl<T: FftScalar> HankelOperator<T> {
    /// The matrix `H(i, j) = h[i + j]`, `h.len() == rows + cols - 1`.
    pub fn new(rows: usize, cols: usize, h: &[T], rule: LengthRule) -> Self {
        assert_eq!(h.len(), rows + cols - 1);
        let n = rule.fft_len(rows, cols);
        let fft = T::Fft::new(n);
        let fft_scratch_len = fft.scratch_len();
        let mut caux = vec![czero::<T>(); T::Fft::spectrum_len(n)];
        let mut work = vec![T::zero(); n];
        let mut scratch = vec![czero::<T>(); fft_scratch_len];
        let nhead = rows;
        let ntail = cols - 1;
        work[..nhead].copy_from_slice(&h[h.len() - nhead..]);
        work[n - ntail..].copy_from_slice(&h[..ntail]);
        fft.forward(&mut work, &mut caux, &mut scratch);
        let scale = <T::Real as num_traits::One>::one() / <T::Real as num_traits::NumCast>::from(n).unwrap();
        for c in &mut caux {
            *c = Complex::new(c.re * scale, c.im * scale);
        }
        Self { rows, cols, n, fft, fft_scratch_len, caux }
    }

    pub fn fft_len(&self) -> usize {
        self.n
    }

    fn scratch(&self, rhs_ncols: usize, par: Par) -> StackReq {
        let one = StackReq::new::<T>(self.n)
            .and(StackReq::new::<Complex<T::Real>>(self.caux.len()))
            .and(StackReq::new::<Complex<T::Real>>(self.fft_scratch_len));
        let _ = (rhs_ncols, par);
        one
    }

    /// `transpose == false`: `out <- H rhs` (or `conj(H) rhs`);
    /// `transpose == true`: `out <- H^T rhs` (or `H^H rhs`). Column by column.
    fn product(&self, mut out: MatMut<'_, T>, rhs: MatRef<'_, T>, transpose: bool, conj: bool, stack: &mut MemStack) {
        let n = self.n;
        let (nin, nout) = if transpose { (self.rows, self.cols) } else { (self.cols, self.rows) };
        assert_eq!(rhs.nrows(), nin);
        assert_eq!(out.nrows(), nout);
        assert_eq!(out.ncols(), rhs.ncols());
        let (mut work, stack) = stack.make_with(n, |_| T::zero());
        let (mut xaux, stack) = stack.make_with(self.caux.len(), |_| czero::<T>());
        let (mut scratch, _) = stack.make_with(self.fft_scratch_len, |_| czero::<T>());
        // Where the reversed right-hand side sits and where the result is read.
        let (in_at, out_at) = if transpose { (n - nin, n - nout) } else { (0, 0) };
        for j in 0..rhs.ncols() {
            work[..in_at].fill(T::zero());
            work[in_at + nin..].fill(T::zero());
            let dst = &mut work[in_at..in_at + nin];
            if let Some(col) = rhs.col(j).try_as_col_major() {
                for (w, &x) in dst.iter_mut().zip(col.as_slice().iter().rev()) {
                    *w = if conj { x.conj() } else { x };
                }
            } else {
                for (i, w) in dst.iter_mut().enumerate() {
                    let x = rhs[(nin - 1 - i, j)];
                    *w = if conj { x.conj() } else { x };
                }
            }
            self.fft.forward(&mut work, &mut xaux, &mut scratch);
            for (x, &c) in xaux.iter_mut().zip(&self.caux) {
                *x = *x * c;
            }
            self.fft.backward(&mut xaux, &mut work, &mut scratch);
            let src = &work[out_at..out_at + nout];
            if let Some(col) = out.rb_mut().col_mut(j).try_as_col_major_mut() {
                for (y, &w) in col.as_slice_mut().iter_mut().zip(src) {
                    *y = if conj { w.conj() } else { w };
                }
            } else {
                for (i, &w) in src.iter().enumerate() {
                    out[(i, j)] = if conj { w.conj() } else { w };
                }
            }
        }
    }
}

impl<T: FftScalar> LinOp<T> for HankelOperator<T>
where
    T::Fft: Sync,
{
    fn apply_scratch(&self, rhs_ncols: usize, par: Par) -> StackReq {
        self.scratch(rhs_ncols, par)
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
        self.product(out, rhs, false, !T::IS_REAL, stack);
    }
}

impl<T: FftScalar> BiLinOp<T> for HankelOperator<T>
where
    T::Fft: Sync,
{
    fn transpose_apply_scratch(&self, rhs_ncols: usize, par: Par) -> StackReq {
        self.scratch(rhs_ncols, par)
    }
    fn transpose_apply(&self, out: MatMut<'_, T>, rhs: MatRef<'_, T>, _par: Par, stack: &mut MemStack) {
        self.product(out, rhs, true, false, stack);
    }
    fn adjoint_apply(&self, out: MatMut<'_, T>, rhs: MatRef<'_, T>, _par: Par, stack: &mut MemStack) {
        self.product(out, rhs, true, !T::IS_REAL, stack);
    }
}

/// Adapter so that the Lanczos port (written against the crate-local trait
/// in the first take) runs on any `BiLinOp`: it owns the stack.
pub struct OnStack<'a, A> {
    pub op: &'a A,
    pub par: Par,
    buf: faer::dyn_stack::MemBuffer,
}

impl<'a, A> OnStack<'a, A> {
    pub fn new<T: Scalar>(op: &'a A, par: Par) -> Self
    where
        A: BiLinOp<T>,
    {
        let req = op.apply_scratch(1, par).or(op.transpose_apply_scratch(1, par));
        Self { op, par, buf: faer::dyn_stack::MemBuffer::new(req) }
    }
}

impl<'a, T: Scalar, A: BiLinOp<T>> crate::linop::LinearOperator<T> for OnStack<'a, A> {
    fn nrows(&self) -> usize {
        self.op.nrows()
    }
    fn ncols(&self) -> usize {
        self.op.ncols()
    }
    fn apply(&mut self, x: &[T], y: &mut [T]) {
        use faer::{ColMut, ColRef};
        self.op.apply(ColMut::from_slice_mut(y).as_mat_mut(), ColRef::from_slice(x).as_mat(), self.par, MemStack::new(&mut self.buf));
    }
    fn apply_adjoint(&mut self, x: &[T], y: &mut [T]) {
        use faer::{ColMut, ColRef};
        self.op.adjoint_apply(ColMut::from_slice_mut(y).as_mat_mut(), ColRef::from_slice(x).as_mat(), self.par, MemStack::new(&mut self.buf));
    }
}
