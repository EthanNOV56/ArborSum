//! Cache-line aligned contiguous vector with strict provenance and panic-safe drops.

#![deny(unsafe_code)]

use core::fmt;
use core::ops::{Deref, DerefMut, Index, IndexMut};
use core::slice::SliceIndex;
use std::alloc::{self, Layout};

use linearspan_core::AlignedVec as Storage;

use crate::arena::zeroable::Zeroable;
use crate::error::{ArborError, Result};

/// Maximum logical element count enforced for both sized and zero-sized element types.
const MAX_LEN: usize = isize::MAX as usize;

/// Contiguous growable array whose backing storage is guaranteed to be aligned to `ALIGN`
/// bytes (default: 64-byte L1/L2 cache line).
///
/// `ALIGN` must be a power of two satisfying `align_of::<T>() <= ALIGN <= 2^29`, enforced
/// at compile time by every constructor.
#[repr(transparent)]
pub struct AlignedVec<T, const ALIGN: usize = 64>(Storage<T, ALIGN>);

impl<T, const ALIGN: usize> AlignedVec<T, ALIGN> {
    #[inline]
    const fn assert_valid_align() {
        const {
            assert!(
                ALIGN.is_power_of_two(),
                "AlignedVec ALIGN must be a power of two"
            );
            assert!(
                ALIGN >= core::mem::align_of::<T>(),
                "AlignedVec ALIGN must be >= align_of::<T>()"
            );
            assert!(
                ALIGN <= (1usize << 29),
                "AlignedVec ALIGN must be <= 2^29 bytes"
            );
        }
    }

    // LinearSpan represents both an impossible layout and a failed allocation
    // as AllocationFailed. Keep those failures distinct in the ArborSum API.
    #[cold]
    fn allocation_error(error: linearspan_core::Error) -> ArborError {
        if let linearspan_core::Error::AllocationFailed { bytes, align } = error
            && Layout::from_size_align(bytes, align).is_err()
        {
            return ArborError::InvalidConfig {
                field: "capacity",
                reason: error.to_string(),
            };
        }
        ArborError::InvalidData {
            context: "AlignedVec",
            reason: error.to_string(),
        }
    }

    #[inline]
    fn check_capacity(len: usize) -> Result<()> {
        Self::assert_valid_align();
        // The upstream ZST capacity is usize::MAX. ArborSum indexes through isize::MAX.
        if len > MAX_LEN {
            return Err(ArborError::InvalidConfig {
                field: "capacity",
                reason: format!("capacity {len} exceeds isize::MAX"),
            });
        }
        Ok(())
    }

    /// Creates an empty aligned vector without allocating heap memory.
    #[inline]
    pub const fn new() -> Self {
        Self::assert_valid_align();
        Self(Storage::new())
    }

    /// Creates an empty aligned vector with room for at least `capacity` elements.
    pub fn try_with_capacity(capacity: usize) -> Result<Self> {
        Self::check_capacity(capacity)?;
        Storage::try_with_capacity(capacity)
            .map(Self)
            .map_err(Self::allocation_error)
    }

    /// Allocates `len` zeroed elements directly through the allocator.
    pub fn try_zeroed(len: usize) -> Result<Self>
    where
        T: Zeroable,
    {
        Self::check_capacity(len)?;
        Storage::try_zeroed(len)
            .map(Self)
            .map_err(Self::allocation_error)
    }

    /// Returns the number of initialized elements in the vector.
    #[inline]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Returns `true` if the vector contains no elements.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Returns the number of elements the vector can hold without reallocating.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.0.capacity().min(MAX_LEN)
    }

    /// Returns a raw pointer to the vector's buffer (always aligned to `ALIGN` bytes).
    #[inline]
    pub fn as_ptr(&self) -> *const T {
        self.0.as_ptr()
    }

    /// Returns a mutable raw pointer to the vector's buffer (always aligned to `ALIGN` bytes).
    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.0.as_mut_ptr()
    }

    /// Returns a shared slice over all initialized elements.
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        self.0.as_slice()
    }

    /// Returns a mutable slice over all initialized elements.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        self.0.as_mut_slice()
    }

    /// Reserves room for `additional` elements, preserving the vector on failure.
    pub fn try_reserve(&mut self, additional: usize) -> Result<()> {
        Self::check_capacity(self.len().saturating_add(additional))?;
        self.0
            .try_reserve(additional)
            .map_err(Self::allocation_error)
    }

    /// Appends an element, growing aligned storage if needed.
    #[inline]
    pub fn try_push(&mut self, value: T) -> Result<()> {
        if core::mem::size_of::<T>() == 0 {
            Self::check_capacity(self.len() + 1)?;
        }
        self.0.try_push(value).map_err(Self::allocation_error)
    }

    /// Removes and returns the last element, retaining capacity.
    #[inline]
    pub fn pop(&mut self) -> Option<T> {
        self.0.pop()
    }

    /// Drops elements beyond `new_len`, retaining capacity.
    #[inline]
    pub fn truncate(&mut self, new_len: usize) {
        self.0.truncate(new_len);
    }

    /// Drops all initialized elements while keeping the allocated buffer for reuse.
    #[inline]
    pub fn clear(&mut self) {
        self.0.clear();
    }

    /// Resizes the vector in-place to `new_len`, invoking `f` for each newly appended element.
    ///
    /// Panic-safe: if `f` panics partway through growth, `self.len()` accurately reflects
    /// the initialized prefix so unwinding drops only initialized elements and leaks nothing.
    pub fn try_resize_with<F>(&mut self, new_len: usize, f: F) -> Result<()>
    where
        F: FnMut() -> T,
    {
        Self::check_capacity(new_len)?;
        self.0
            .try_resize_with(new_len, f)
            .map_err(Self::allocation_error)
    }

    /// Alias for [`Self::try_resize_with`] returning `Result<()>` so growth never panics on
    /// capacity overflow or allocation failure.
    #[inline]
    pub fn resize_with<F>(&mut self, new_len: usize, f: F) -> Result<()>
    where
        F: FnMut() -> T,
    {
        self.try_resize_with(new_len, f)
    }

    /// Resizes the vector in-place to `new_len`, cloning `value` for newly appended elements.
    pub fn try_resize(&mut self, new_len: usize, value: T) -> Result<()>
    where
        T: Clone,
    {
        Self::check_capacity(new_len)?;
        self.0
            .try_resize(new_len, value)
            .map_err(Self::allocation_error)
    }

    /// Shrinks allocated capacity to match `self.len()` while preserving `ALIGN` alignment.
    pub fn try_shrink_to_fit(&mut self) -> Result<()> {
        self.0.try_shrink_to_fit().map_err(Self::allocation_error)
    }

    /// Clears the initialized elements in place without reallocating.
    #[inline]
    pub fn zero_fill(&mut self)
    where
        T: Zeroable,
    {
        self.0.zero_fill();
    }

    /// Fallibly clones the initialized elements into a new aligned buffer.
    pub fn try_clone(&self) -> Result<Self>
    where
        T: Clone,
    {
        self.0.try_clone().map(Self).map_err(Self::allocation_error)
    }
}

impl<T, const ALIGN: usize> Default for AlignedVec<T, ALIGN> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<T, const ALIGN: usize> Deref for AlignedVec<T, ALIGN> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl<T, const ALIGN: usize> DerefMut for AlignedVec<T, ALIGN> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.as_mut_slice()
    }
}

impl<T, const ALIGN: usize> AsRef<[T]> for AlignedVec<T, ALIGN> {
    #[inline]
    fn as_ref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T, const ALIGN: usize> AsMut<[T]> for AlignedVec<T, ALIGN> {
    #[inline]
    fn as_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

impl<T, I: SliceIndex<[T]>, const ALIGN: usize> Index<I> for AlignedVec<T, ALIGN> {
    type Output = I::Output;

    #[inline]
    fn index(&self, index: I) -> &Self::Output {
        Index::index(self.as_slice(), index)
    }
}

impl<T, I: SliceIndex<[T]>, const ALIGN: usize> IndexMut<I> for AlignedVec<T, ALIGN> {
    #[inline]
    fn index_mut(&mut self, index: I) -> &mut Self::Output {
        IndexMut::index_mut(self.as_mut_slice(), index)
    }
}

impl<T: fmt::Debug, const ALIGN: usize> fmt::Debug for AlignedVec<T, ALIGN> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self.as_slice(), f)
    }
}

impl<T: PartialEq, const ALIGN: usize> PartialEq for AlignedVec<T, ALIGN> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<T: Eq, const ALIGN: usize> Eq for AlignedVec<T, ALIGN> {}

impl<T: Clone, const ALIGN: usize> Clone for AlignedVec<T, ALIGN> {
    fn clone(&self) -> Self {
        match self.try_clone() {
            Ok(cloned) => cloned,
            Err(_) => match Layout::from_size_align(core::mem::size_of_val(self.as_slice()), ALIGN)
            {
                Ok(layout) => alloc::handle_alloc_error(layout),
                Err(_) => unreachable!("live AlignedVec length always has a valid layout"),
            },
        }
    }
}

impl<'a, T, const ALIGN: usize> IntoIterator for &'a AlignedVec<T, ALIGN> {
    type Item = &'a T;
    type IntoIter = core::slice::Iter<'a, T>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

impl<'a, T, const ALIGN: usize> IntoIterator for &'a mut AlignedVec<T, ALIGN> {
    type Item = &'a mut T;
    type IntoIter = core::slice::IterMut<'a, T>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.as_mut_slice().iter_mut()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parallel::{CacheLineAligned, CachePadded};
    use crate::types::{GradHess, HistBin};
    use core::cell::Cell;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    // Test #26
    #[test]
    fn aligned_vec_empty_and_default_are_64b_aligned_without_alloc() {
        let v = AlignedVec::<HistBin, 64>::new();
        assert_eq!(v.len(), 0);
        assert!(v.is_empty());
        assert_eq!(v.capacity(), 0);
        assert!(v.as_ptr().addr().is_multiple_of(64));
        assert!(v.as_slice().is_empty());

        let mut d: AlignedVec<HistBin, 64> = AlignedVec::default();
        assert_eq!(d.len(), 0);
        assert!(d.is_empty());
        assert_eq!(d.capacity(), 0);
        assert!(d.as_ptr().addr().is_multiple_of(64));
        assert!(d.as_mut_ptr().addr().is_multiple_of(64));
        assert!(d.as_mut_slice().is_empty());

        let empty_zeroed = AlignedVec::<HistBin, 64>::try_zeroed(0).unwrap();
        assert_eq!(empty_zeroed.len(), 0);
        assert_eq!(empty_zeroed.capacity(), 0);
        assert!(empty_zeroed.as_ptr().addr().is_multiple_of(64));

        let empty_cap = AlignedVec::<u8, 128>::try_with_capacity(0).unwrap();
        assert_eq!(empty_cap.capacity(), 0);
        assert!(empty_cap.as_ptr().addr().is_multiple_of(128));
    }

    // Test #27
    #[test]
    fn aligned_vec_supports_64_128_256_alignments_across_reallocs() {
        fn check_alignment<const ALIGN: usize>() {
            let mut v = AlignedVec::<u32, ALIGN>::new();
            assert!(v.as_ptr().addr().is_multiple_of(ALIGN));

            for i in 0..100u32 {
                v.try_push(i * 3 + 1).unwrap();
                assert!(v.as_ptr().addr().is_multiple_of(ALIGN));
                assert_eq!(v.len(), (i + 1) as usize);
            }

            v.try_reserve(150).unwrap();
            assert!(v.as_ptr().addr().is_multiple_of(ALIGN));
            assert!(v.capacity() >= 250);

            for (i, &val) in v.iter().enumerate() {
                assert_eq!(val, (i as u32) * 3 + 1);
            }
        }

        check_alignment::<64>();
        check_alignment::<128>();
        check_alignment::<256>();
    }

    // Test #28
    #[test]
    fn aligned_vec_try_zeroed_and_zero_fill_for_primitives_and_core_types() {
        let mut hists = AlignedVec::<HistBin, 64>::try_zeroed(17).unwrap();
        assert_eq!(hists.len(), 17);
        assert!(hists.as_ptr().addr().is_multiple_of(64));
        assert!(hists.iter().all(|&b| b == HistBin::zero()));

        let ptr_before = hists.as_ptr();
        for (i, bin) in hists.iter_mut().enumerate() {
            bin.sum_grad = i as f64 + 1.5;
            bin.sum_hess = i as f64 + 0.25;
        }
        hists.zero_fill();
        assert_eq!(hists.as_ptr(), ptr_before);
        assert!(hists.iter().all(|&b| b == HistBin::zero()));

        let mut grads = AlignedVec::<GradHess, 64>::try_zeroed(13).unwrap();
        assert!(grads.as_ptr().addr().is_multiple_of(64));
        assert!(grads.iter().all(|&g| g == GradHess::new(0.0, 0.0)));
        grads[5] = GradHess::new(-3.5, 2.0);
        grads.zero_fill();
        assert!(grads.iter().all(|&g| g == GradHess::new(0.0, 0.0)));

        let mut ints = AlignedVec::<u32, 64>::try_zeroed(32).unwrap();
        assert!(ints.iter().all(|&x| x == 0));
        ints[0] = 0xDEAD_BEEF;
        ints[31] = 42;
        ints.zero_fill();
        assert!(ints.iter().all(|&x| x == 0));

        let mut bytes = AlignedVec::<u8, 64>::try_zeroed(65).unwrap();
        assert!(bytes.iter().all(|&b| b == 0));
        bytes[64] = 0xFF;
        bytes.zero_fill();
        assert!(bytes.iter().all(|&b| b == 0));

        let mut arrs = AlignedVec::<[u16; 3], 64>::try_zeroed(4).unwrap();
        assert!(arrs.iter().all(|&a| a == [0, 0, 0]));
        arrs[2] = [1, 2, 3];
        arrs.zero_fill();
        assert!(arrs.iter().all(|&a| a == [0, 0, 0]));

        let mut zst = AlignedVec::<[u8; 0], 64>::try_zeroed(9).unwrap();
        assert_eq!(zst.len(), 9);
        assert!(zst.as_ptr().addr().is_multiple_of(64));
        zst.zero_fill();
        assert_eq!(zst.len(), 9);

        let mut padded = AlignedVec::<CachePadded<u64>, 128>::try_zeroed(4).unwrap();
        assert!(padded.as_ptr().addr().is_multiple_of(128));
        assert!(padded.iter().all(|p| p.value == 0));
        padded[2].value = 99;
        padded.zero_fill();
        assert!(padded.iter().all(|p| p.value == 0));

        let mut line_aligned = AlignedVec::<CacheLineAligned<HistBin>, 64>::try_zeroed(4).unwrap();
        assert!(line_aligned.as_ptr().addr().is_multiple_of(64));
        assert!(line_aligned.iter().all(|p| p.value == HistBin::zero()));
        line_aligned[1].value = HistBin {
            sum_grad: -2.0,
            sum_hess: 3.0,
        };
        line_aligned.zero_fill();
        assert!(line_aligned.iter().all(|p| p.value == HistBin::zero()));
    }

    // Test #29
    #[test]
    fn aligned_vec_zst_full_lifecycle_and_drop_counting() {
        thread_local! {
            static ZST_DROPS: Cell<usize> = const { Cell::new(0) };
        }

        #[derive(Debug)]
        struct DropTrackerZst;

        impl Drop for DropTrackerZst {
            fn drop(&mut self) {
                ZST_DROPS.with(|c| c.set(c.get() + 1));
            }
        }

        assert_eq!(core::mem::size_of::<DropTrackerZst>(), 0);
        ZST_DROPS.with(|c| c.set(0));

        {
            let mut v = AlignedVec::<DropTrackerZst, 64>::new();
            assert!(v.as_ptr().addr().is_multiple_of(64));
            assert_eq!(v.len(), 0);

            for _ in 0..50 {
                v.try_push(DropTrackerZst).unwrap();
            }
            assert_eq!(v.len(), 50);
            assert_eq!(ZST_DROPS.with(Cell::get), 0);

            v.truncate(20);
            assert_eq!(v.len(), 20);
            assert_eq!(ZST_DROPS.with(Cell::get), 30);

            v.resize_with(35, || DropTrackerZst).unwrap();
            assert_eq!(v.len(), 35);
            assert_eq!(ZST_DROPS.with(Cell::get), 30);

            let popped = v.pop();
            assert!(popped.is_some());
            assert_eq!(v.len(), 34);
            assert_eq!(ZST_DROPS.with(Cell::get), 30);
            drop(popped);
            assert_eq!(ZST_DROPS.with(Cell::get), 31);

            v.clear();
            assert_eq!(v.len(), 0);
            assert_eq!(ZST_DROPS.with(Cell::get), 65);

            v.try_push(DropTrackerZst).unwrap();
            v.try_push(DropTrackerZst).unwrap();
            assert_eq!(v.len(), 2);
        }

        // Total constructed: 50 + 15 + 2 = 67; all 67 dropped.
        assert_eq!(ZST_DROPS.with(Cell::get), 67);
    }

    // Test #30
    #[test]
    fn aligned_vec_non_copy_drop_tracking_across_push_pop_truncate_clear_drop() {
        #[derive(Debug)]
        struct DropCounter {
            id: usize,
            drops: Arc<AtomicUsize>,
        }

        impl Drop for DropCounter {
            fn drop(&mut self) {
                self.drops.fetch_add(1, Ordering::SeqCst);
            }
        }

        let drops = Arc::new(AtomicUsize::new(0));
        {
            let mut v = AlignedVec::<DropCounter, 64>::new();
            for id in 0..12 {
                v.try_push(DropCounter {
                    id,
                    drops: Arc::clone(&drops),
                })
                .unwrap();
            }
            assert!(v.as_ptr().addr().is_multiple_of(64));
            assert_eq!(v.len(), 12);
            assert_eq!(drops.load(Ordering::SeqCst), 0);

            let last = v.pop().unwrap();
            assert_eq!(last.id, 11);
            drop(last);
            assert_eq!(v.len(), 11);
            assert_eq!(drops.load(Ordering::SeqCst), 1);

            v.truncate(6);
            assert_eq!(v.len(), 6);
            assert_eq!(drops.load(Ordering::SeqCst), 6);
            assert_eq!(v[5].id, 5);

            let cap_before_clear = v.capacity();
            let ptr_before_clear = v.as_ptr();
            v.clear();
            assert_eq!(v.len(), 0);
            assert_eq!(v.capacity(), cap_before_clear);
            assert_eq!(v.as_ptr(), ptr_before_clear);
            assert_eq!(drops.load(Ordering::SeqCst), 12);

            for id in 100..104 {
                v.try_push(DropCounter {
                    id,
                    drops: Arc::clone(&drops),
                })
                .unwrap();
            }
            assert_eq!(v.as_ptr(), ptr_before_clear);
            assert_eq!(v.len(), 4);
        }

        assert_eq!(drops.load(Ordering::SeqCst), 16);
    }

    // Test #31
    #[test]
    fn aligned_vec_overflow_capacity_returns_structured_error() {
        let err_max = AlignedVec::<HistBin, 64>::try_with_capacity(usize::MAX).unwrap_err();
        assert!(matches!(
            err_max,
            ArborError::InvalidConfig {
                field: "capacity",
                ..
            }
        ));

        let over_isize = (isize::MAX as usize) / core::mem::size_of::<HistBin>() + 1;
        let err_hist = AlignedVec::<HistBin, 64>::try_with_capacity(over_isize).unwrap_err();
        assert!(matches!(
            err_hist,
            ArborError::InvalidConfig {
                field: "capacity",
                ..
            }
        ));

        let err_zeroed = AlignedVec::<HistBin, 64>::try_zeroed(over_isize).unwrap_err();
        assert!(matches!(
            err_zeroed,
            ArborError::InvalidConfig {
                field: "capacity",
                ..
            }
        ));

        let over_zst = (isize::MAX as usize) + 1;
        let err_zst_cap = AlignedVec::<(), 64>::try_with_capacity(over_zst).unwrap_err();
        assert!(matches!(
            err_zst_cap,
            ArborError::InvalidConfig {
                field: "capacity",
                ..
            }
        ));

        let err_zst_zeroed = AlignedVec::<[u8; 0], 64>::try_zeroed(over_zst).unwrap_err();
        assert!(matches!(
            err_zst_zeroed,
            ArborError::InvalidConfig {
                field: "capacity",
                ..
            }
        ));

        let mut existing = AlignedVec::<u32, 64>::new();
        existing.try_push(7).unwrap();
        let err_reserve = existing.try_reserve(usize::MAX).unwrap_err();
        assert!(matches!(
            err_reserve,
            ArborError::InvalidConfig {
                field: "capacity",
                ..
            }
        ));
        assert_eq!(existing.as_slice(), &[7]);

        // `try_resize` and `try_resize_with` must also enforce `MAX_LEN` (including for ZSTs).
        let mut zst = AlignedVec::<(), 64>::new();
        assert!(matches!(
            zst.try_resize(over_zst, ()),
            Err(ArborError::InvalidConfig {
                field: "capacity",
                ..
            })
        ));
        assert!(matches!(
            zst.try_resize_with(over_zst, || ()),
            Err(ArborError::InvalidConfig {
                field: "capacity",
                ..
            })
        ));
        assert_eq!(zst.len(), 0);
    }

    #[test]
    fn aligned_vec_try_shrink_to_fit_preserves_alignment_and_frees_when_empty() {
        let mut v = AlignedVec::<u32, 128>::try_with_capacity(64).unwrap();
        v.try_resize(5, 42).unwrap();
        assert!(v.capacity() >= 64);
        v.try_shrink_to_fit().unwrap();
        assert_eq!(v.len(), 5);
        assert_eq!(v.capacity(), 5);
        assert!(v.as_ptr().addr().is_multiple_of(128));
        assert_eq!(v.as_slice(), &[42; 5]);

        // Already tight buffer is a no-op.
        v.try_shrink_to_fit().unwrap();
        assert_eq!(v.capacity(), 5);

        // Emptying and shrinking frees backing storage and keeps alignment.
        v.clear();
        v.try_shrink_to_fit().unwrap();
        assert_eq!(v.len(), 0);
        assert_eq!(v.capacity(), 0);
        assert!(v.as_ptr().addr().is_multiple_of(128));

        // ZST shrink succeeds without allocating or overflowing.
        let mut zst = AlignedVec::<(), 64>::new();
        zst.try_resize(7, ()).unwrap();
        zst.try_shrink_to_fit().unwrap();
        assert_eq!(zst.len(), 7);
        assert!(zst.as_ptr().addr().is_multiple_of(64));
    }

    // Test #32
    #[test]
    fn aligned_vec_resize_with_closure_panic_drops_initialized_and_leaks_nothing() {
        #[derive(Debug)]
        struct Tracked {
            _id: usize,
            drops: Arc<AtomicUsize>,
        }

        impl Drop for Tracked {
            fn drop(&mut self) {
                self.drops.fetch_add(1, Ordering::SeqCst);
            }
        }

        let drops = Arc::new(AtomicUsize::new(0));
        let drops_clone = Arc::clone(&drops);

        let result = catch_unwind(AssertUnwindSafe(move || {
            let mut v = AlignedVec::<Tracked, 64>::new();
            let mut next_id = 0usize;
            let _ = v.resize_with(10, || {
                assert_ne!(next_id, 6, "simulated panic at element 6");
                let id = next_id;
                next_id += 1;
                Tracked {
                    _id: id,
                    drops: Arc::clone(&drops_clone),
                }
            });
        }));

        assert!(result.is_err());
        assert_eq!(drops.load(Ordering::SeqCst), 6);
    }

    // Test #33
    #[test]
    fn aligned_vec_drop_when_element_drop_panics_still_frees_backing_memory() {
        #[derive(Debug)]
        struct PanicOnDrop {
            id: usize,
            panic_id: usize,
            drops: Arc<AtomicUsize>,
        }

        impl Drop for PanicOnDrop {
            fn drop(&mut self) {
                self.drops.fetch_add(1, Ordering::SeqCst);
                assert_ne!(
                    self.id, self.panic_id,
                    "simulated destructor panic on element {}",
                    self.id
                );
            }
        }

        let drops = Arc::new(AtomicUsize::new(0));
        let mut v = AlignedVec::<PanicOnDrop, 64>::try_with_capacity(8).unwrap();
        for id in 0..8 {
            v.try_push(PanicOnDrop {
                id,
                panic_id: 3,
                drops: Arc::clone(&drops),
            })
            .unwrap();
        }

        let result = catch_unwind(AssertUnwindSafe(move || {
            drop(v);
        }));

        assert!(result.is_err());
        // Element 3 panicked on drop, and Rust's slice drop glue still dropped all 7 other elements.
        assert_eq!(drops.load(Ordering::SeqCst), 8);
    }

    // Test #34
    #[test]
    fn aligned_vec_clone_preserves_alignment_and_values() {
        let mut original = AlignedVec::<String, 64>::new();
        for i in 0..10 {
            original.try_push(format!("feature_{i}")).unwrap();
        }
        assert!(original.as_ptr().addr().is_multiple_of(64));

        let mut cloned = original.clone();
        assert!(cloned.as_ptr().addr().is_multiple_of(64));
        assert_eq!(cloned, original);
        assert_ne!(cloned.as_ptr(), original.as_ptr());

        cloned[0].push_str("_mutated");
        assert_ne!(cloned, original);
        assert_eq!(original[0], "feature_0");

        cloned.try_resize(14, String::from("pad")).unwrap();
        assert_eq!(cloned.len(), 14);
        assert!(cloned.as_ptr().addr().is_multiple_of(64));
        assert_eq!(cloned[13], "pad");
        cloned.try_resize(3, String::from("unused")).unwrap();
        assert_eq!(cloned.len(), 3);
    }
}
