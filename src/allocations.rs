//! Counts the heap allocations of the test binary, for the tests of the
//! kernels that must not allocate.
//!
//! A test binary has one global allocator, so every such test shares this
//! one. The count is kept per thread: tests running in parallel do not see
//! each other's allocations.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

struct CountingAllocator;

thread_local! {
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

fn record() {
    // The thread-local is gone while a thread is torn down; allocations made
    // then belong to no test.
    let _ = ALLOCATIONS.try_with(|count| count.set(count.get() + 1));
}

// SAFETY: every request is forwarded unchanged to the system allocator.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record();
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record();
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record();
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_allocation_is_counted() {
        let allocations = count(|| drop(std::hint::black_box(vec![0u8; 64])));

        assert_eq!(allocations, 1);
    }

    #[test]
    fn code_that_does_not_allocate_counts_zero() {
        let mut buffer = [0u8; 64];

        let allocations = count(|| std::hint::black_box(&mut buffer).fill(1));

        assert_eq!(allocations, 0);
    }
}
