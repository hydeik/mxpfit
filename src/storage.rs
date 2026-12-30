//! The bound on the bytes of the storage of a solver or of a truncation.

use crate::error::Error;

/// The number of bytes of the large buffers of a computation, added up from
/// its dimensions before anything is allocated.
///
/// The sum is taken in checked arithmetic and allocates nothing; it depends
/// on the dimensions and on the width of `usize` only. It counts the large
/// buffers that a solver holds, each with at least its size: where the sum is
/// within the bound of [`check`](Self::check), so is each of them, and the
/// product of the dimensions of a matrix does not overflow. Buffers of a lower
/// order than those counted (the diagonals, the coefficients of the Householder
/// reflectors) are left out, and so are the temporary buffers of faer, in its
/// decompositions and products of matrices, which depend on its version. The peak of a computation
/// can therefore exceed the sum.
///
/// A module that holds buffers gives the sum of its own, as `storage`, and a
/// solver adds up those of the modules it has.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Storage {
    /// `None` once the sum has overflowed.
    bytes: Option<usize>,
}

impl Storage {
    /// The storage without a buffer.
    pub(crate) fn new() -> Self {
        Self { bytes: Some(0) }
    }

    /// Adds `count` matrices of the shape `rows x cols` with entries of the
    /// type `V`.
    pub(crate) fn matrices<V>(self, count: usize, rows: usize, cols: usize) -> Self {
        let bytes = self.bytes.and_then(|bytes| {
            rows.checked_mul(cols)?
                .checked_mul(count)?
                .checked_mul(size_of::<V>())?
                .checked_add(bytes)
        });
        Self { bytes }
    }

    /// Adds `count` vectors of `len` entries of the type `V`.
    pub(crate) fn vectors<V>(self, count: usize, len: usize) -> Self {
        self.matrices::<V>(count, len, 1)
    }

    /// Adds a matrix that grows column by column to the shape `rows x cols`, in
    /// a `Vec`: its buffer can have twice the size needed, and the one it
    /// replaces is held until the entries are moved.
    pub(crate) fn growing_matrix<V>(self, rows: usize, cols: usize) -> Self {
        self.matrices::<V>(3, rows, cols)
    }

    /// Adds the buffers of `other`.
    pub(crate) fn and(self, other: Self) -> Self {
        let bytes = self
            .bytes
            .zip(other.bytes)
            .and_then(|(a, b)| a.checked_add(b));
        Self { bytes }
    }

    /// The number of bytes; `None` when the sum has overflowed.
    #[cfg(test)]
    pub(crate) fn bytes(self) -> Option<usize> {
        self.bytes
    }

    /// Refuses the storage, with [`Error::StorageTooLarge`], when it has more
    /// bytes than an allocation can have, `isize::MAX`.
    /// This is a bound on the address space and not on the memory.
    pub(crate) fn check(self) -> Result<(), Error> {
        match self.bytes {
            Some(bytes) if bytes <= isize::MAX as usize => Ok(()),
            _ => Err(Error::StorageTooLarge),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::allocations;

    const LARGEST: usize = isize::MAX as usize;

    #[test]
    fn storage_is_accepted_up_to_the_largest_allocation() {
        let largest = Storage::new().vectors::<u8>(1, LARGEST);

        assert_eq!(largest.check(), Ok(()));
        assert_eq!(
            largest.vectors::<u8>(1, 1).check(),
            Err(Error::StorageTooLarge)
        );
    }

    #[test]
    fn a_sum_that_overflows_is_refused() {
        let half = 1 << (usize::BITS / 2);
        let too_large = [
            // The shape, the count, the size of an entry and the sum.
            Storage::new().matrices::<u8>(1, half, half),
            Storage::new().matrices::<u8>(half, half, 1),
            Storage::new().vectors::<u64>(1, usize::MAX / 8 + 1),
            Storage::new()
                .vectors::<u8>(1, usize::MAX)
                .vectors::<u8>(1, 1),
            Storage::new()
                .vectors::<u8>(1, usize::MAX)
                .and(Storage::new().vectors::<u8>(1, 1)),
        ];

        for storage in too_large {
            assert_eq!(storage.check(), Err(Error::StorageTooLarge));
            // A later buffer does not bring the sum back into range.
            assert_eq!(
                storage.vectors::<u8>(1, 1).check(),
                Err(Error::StorageTooLarge)
            );
            assert_eq!(
                Storage::new().and(storage).check(),
                Err(Error::StorageTooLarge)
            );
        }
    }

    #[test]
    fn the_check_allocates_nothing() {
        let allocations = allocations::count(|| {
            let storage = std::hint::black_box(Storage::new().vectors::<u8>(1, LARGEST));
            assert!(storage.check().is_ok());
            assert!(storage.vectors::<u8>(1, 1).check().is_err());
        });

        assert_eq!(allocations, 0);
    }
}
