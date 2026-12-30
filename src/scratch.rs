//! A work buffer for the faer routines that grows on demand and is kept.

use std::fmt;

use faer::dyn_stack::{MemBuffer, MemStack, StackReq};

/// The memory behind the `MemStack` of the faer routines of a solver.
///
/// The buffer grows to the largest requirement it has been asked for and
/// never shrinks, so a solver that repeats a computation allocates nothing
/// the second time.
///
/// The type is `pub` for the sealed side of the scalars, whose
/// [eigenvalue solver](crate::dense_decomposition::EigenvalueSolver) takes it;
/// it cannot be named outside the crate.
pub struct Scratch {
    buffer: MemBuffer,
    /// What the buffer satisfies.
    req: StackReq,
}

impl Scratch {
    /// An empty buffer; nothing is allocated.
    pub(crate) fn new() -> Self {
        Self {
            buffer: MemBuffer::new(StackReq::EMPTY),
            req: StackReq::EMPTY,
        }
    }

    /// A stack that satisfies `req`.
    pub(crate) fn stack(&mut self, req: StackReq) -> &mut MemStack {
        if req.size_bytes() > self.req.size_bytes() || req.align_bytes() > self.req.align_bytes() {
            self.req = self.req.or(req);
            self.buffer = MemBuffer::new(self.req);
        }
        MemStack::new(&mut self.buffer)
    }
}

impl fmt::Debug for Scratch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Scratch")
            .field("size_bytes", &self.req.size_bytes())
            .finish()
    }
}

/// Sets `values` to `len` copies of `value`, keeping its storage: nothing is
/// allocated unless `len` exceeds the capacity, which then becomes `len`. The
/// storage estimates count on that: a `Vec` that grows by itself takes up to
/// twice the size needed.
pub(crate) fn refill<T: Copy>(values: &mut Vec<T>, len: usize, value: T) {
    values.clear();
    values.reserve_exact(len);
    values.resize(len, value);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::allocations;

    #[test]
    fn the_buffer_grows_once_and_is_kept() {
        let mut scratch = Scratch::new();
        let large = StackReq::new::<f64>(1000);
        let small = StackReq::new::<f32>(10);

        let first = allocations::count(|| {
            scratch.stack(large);
        });
        let later = allocations::count(|| {
            scratch.stack(small);
            let (values, _) = scratch.stack(large).make_with(1000, |i| i as f64);
            assert_eq!(values[999], 999.0);
        });

        assert_eq!(first, 1);
        assert_eq!(later, 0);
    }

    #[test]
    fn refilling_within_the_capacity_allocates_nothing() {
        let mut values = vec![1.0; 100];

        let allocations = allocations::count(|| refill(&mut values, 60, 2.0));

        assert_eq!(allocations, 0);
        assert_eq!(values, vec![2.0; 60]);
    }

    #[test]
    fn refilling_beyond_the_capacity_holds_no_more_than_the_new_length() {
        let held = allocations::held_bytes(|| {
            let mut values = vec![1.0; 100];
            refill(&mut values, 110, 2.0);
            values
        });

        assert_eq!(held, 110 * size_of::<f64>());
    }
}
