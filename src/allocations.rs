//! Counts the heap allocations of the test binary and their bytes, for the
//! tests of the kernels that must not allocate and of the storage estimates.
//!
//! A test binary has one global allocator, so every such test shares this
//! one. The counts are kept per thread: tests running in parallel do not see
//! each other's allocations.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

struct CountingAllocator;

/// The bytes the current thread holds. The thread can free what another one
/// has allocated, so the numbers can be negative.
#[derive(Clone, Copy)]
struct Bytes {
    held: isize,
    /// The most that were held.
    peak: isize,
}

// The thread-locals are gone while a thread is torn down; allocations made
// then belong to no test, and `try_with` passes over them.
thread_local! {
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
    static BYTES: Cell<Bytes> = const { Cell::new(Bytes { held: 0, peak: 0 }) };
}

fn record_allocation(size: usize) {
    let _ = ALLOCATIONS.try_with(|count| count.set(count.get() + 1));
    let _ = BYTES.try_with(|bytes| {
        let Bytes { held, peak } = bytes.get();
        let held = held + size as isize;
        let peak = peak.max(held);
        bytes.set(Bytes { held, peak });
    });
}

fn record_release(size: usize) {
    let _ = BYTES.try_with(|bytes| {
        let Bytes { held, peak } = bytes.get();
        let held = held - size as isize;
        bytes.set(Bytes { held, peak });
    });
}

// SAFETY: every request is forwarded unchanged to the system allocator.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_allocation(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_allocation(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // Both blocks are held while the contents are moved.
        record_allocation(new_size);
        record_release(layout.size());
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        record_release(layout.size());
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

/// The number of heap allocations (and reallocations) the current thread
/// makes while `f` runs.
pub(crate) fn count(f: impl FnOnce()) -> usize {
    let before = ALLOCATIONS.get();
    f();
    ALLOCATIONS.get() - before
}

/// The most bytes the current thread holds at a time while `f` runs, beyond
/// those it held before. A block that is reallocated counts with its old and
/// its new size until its contents are moved.
pub(crate) fn peak_bytes(f: impl FnOnce()) -> usize {
    let before = BYTES.get().held;
    BYTES.set(Bytes {
        held: before,
        peak: before,
    });
    f();
    (BYTES.get().peak - before) as usize
}

/// The bytes the current thread holds for the value of `f` once `f` has
/// returned, without what `f` has released again.
pub(crate) fn held_bytes<R>(f: impl FnOnce() -> R) -> usize {
    let before = BYTES.get().held;
    let value = f();
    let held = BYTES.get().held - before;
    drop(value);
    held as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_allocation_is_counted() {
        let allocations = count(|| drop(std::hint::black_box(vec![0u8; 64])));

        assert_eq!(allocations, 1);
    }

    #[test]
    fn the_peak_is_that_of_the_blocks_held_at_the_same_time() {
        let held = std::hint::black_box(vec![0u8; 1000]);

        let peak = peak_bytes(|| {
            drop(held);
            drop(std::hint::black_box(vec![0u8; 1300]));
            let mut grown = std::hint::black_box(Vec::<u8>::with_capacity(400));
            grown.reserve_exact(700);
            drop(std::hint::black_box(grown));
        });

        // 1300 - 1000 for the vector, 400 + 700 - 1000 for the one that grows.
        assert_eq!(peak, 300);
        let peak = peak_bytes(|| {
            let mut grown = std::hint::black_box(Vec::<u8>::with_capacity(400));
            grown.push(0);
            grown.reserve_exact(700);
            drop(std::hint::black_box(grown));
        });
        // The old block and the new one, for the entry and 700 more.
        assert_eq!(peak, 400 + 701);
    }

    #[test]
    fn the_bytes_held_are_those_of_the_value() {
        let held = held_bytes(|| {
            drop(std::hint::black_box(vec![0u8; 1300]));
            std::hint::black_box(vec![0u8; 400])
        });

        assert_eq!(held, 400);
    }

    #[test]
    fn code_that_does_not_allocate_counts_zero() {
        let mut buffer = [0u8; 64];

        let allocations = count(|| std::hint::black_box(&mut buffer).fill(1));

        assert_eq!(allocations, 0);
    }
}
