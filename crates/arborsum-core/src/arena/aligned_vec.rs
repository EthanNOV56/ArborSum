//! Cache-line aligned contiguous vector with strict provenance and panic-safe drops.

#![deny(unsafe_code)]

use core::fmt;
use core::marker::PhantomData;
use core::ops::{Deref, DerefMut, Index, IndexMut};
use core::ptr::NonNull;
use core::slice::SliceIndex;
use std::alloc::{self, Layout};

use crate::arena::zeroable::Zeroable;
use crate::error::{ArborError, Result};

/// Maximum logical element count enforced for both sized and zero-sized element types.
const MAX_LEN: usize = isize::MAX as usize;

/// RAII deallocation guard used in [`AlignedVec::drop`] so backing memory is still
/// released if an element's `Drop::drop` panics.
struct DeallocGuard {
    ptr: NonNull<u8>,
    layout: Layout,
}

impl Drop for DeallocGuard {
    #[allow(unsafe_code)]
    fn drop(&mut self) {
        // SAFETY: `self.ptr` and `self.layout` identify an active non-zero-sized global
        // allocation owned by `AlignedVec`, and `DeallocGuard` runs once after all
        // element drops have executed (even while unwinding).
        unsafe {
            alloc::dealloc(self.ptr.as_ptr(), self.layout);
        }
    }
}

/// Contiguous growable array whose backing storage is guaranteed to be aligned to `ALIGN`
/// bytes (default: 64-byte L1/L2 cache line).
///
/// `ALIGN` must be a power of two satisfying `align_of::<T>() <= ALIGN <= 2^29`, enforced
/// at compile time by every constructor.
pub struct AlignedVec<T, const ALIGN: usize = 64> {
    ptr: NonNull<T>,
    len: usize,
    cap: usize,
    _marker: PhantomData<T>,
}

// SAFETY: `AlignedVec<T, ALIGN>` exclusively owns its heap allocation and all initialized
// elements of type `T`, so moving it across threads is sound whenever `T: Send`.
#[allow(unsafe_code)]
unsafe impl<T: Send, const ALIGN: usize> Send for AlignedVec<T, ALIGN> {}

// SAFETY: Shared references `&AlignedVec<T, ALIGN>` expose only shared `&[T]` access with
// no interior mutability, so sharing across threads is sound whenever `T: Sync`.
#[allow(unsafe_code)]
unsafe impl<T: Sync, const ALIGN: usize> Sync for AlignedVec<T, ALIGN> {}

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

    #[inline]
    const fn dangling() -> NonNull<T> {
        Self::assert_valid_align();
        let ptr = core::ptr::without_provenance_mut::<T>(ALIGN);
        match NonNull::new(ptr) {
            Some(nn) => nn,
            None => unreachable!(),
        }
    }

    #[inline]
    fn checked_layout(cap: usize) -> Result<Layout> {
        Self::assert_valid_align();
        let bytes = cap.checked_mul(core::mem::size_of::<T>()).ok_or_else(|| {
            ArborError::InvalidConfig {
                field: "capacity",
                reason: format!("capacity {cap} overflows byte length"),
            }
        })?;
        Layout::from_size_align(bytes, ALIGN).map_err(|_| ArborError::InvalidConfig {
            field: "capacity",
            reason: format!(
                "allocation of {bytes} bytes with alignment {ALIGN} exceeds layout limit"
            ),
        })
    }

    #[inline]
    #[allow(unsafe_code)]
    fn current_layout_unchecked(cap: usize) -> Layout {
        let bytes = cap * core::mem::size_of::<T>();
        // SAFETY: `cap` was previously validated by `Self::checked_layout` for this
        // non-ZST `T` and `ALIGN`, so `bytes` did not overflow and `(bytes, ALIGN)`
        // satisfies all `Layout::from_size_align` invariants.
        unsafe { Layout::from_size_align_unchecked(bytes, ALIGN) }
    }

    #[allow(unsafe_code)]
    fn alloc_raw(layout: Layout) -> Result<NonNull<T>> {
        // SAFETY: Callers guarantee `layout.size() > 0` and `layout` was constructed via
        // `Self::checked_layout`.
        let raw = unsafe { alloc::alloc(layout) };
        NonNull::new(raw.cast::<T>()).ok_or_else(|| ArborError::InvalidData {
            context: "AlignedVec",
            reason: "memory allocation failed".to_string(),
        })
    }

    #[allow(unsafe_code)]
    fn alloc_zeroed_raw(layout: Layout) -> Result<NonNull<T>> {
        // SAFETY: Callers guarantee `layout.size() > 0` and `layout` was constructed via
        // `Self::checked_layout`.
        let raw = unsafe { alloc::alloc_zeroed(layout) };
        NonNull::new(raw.cast::<T>()).ok_or_else(|| ArborError::InvalidData {
            context: "AlignedVec",
            reason: "memory allocation failed".to_string(),
        })
    }

    #[allow(unsafe_code)]
    fn realloc_raw(ptr: NonNull<T>, old_layout: Layout, new_layout: Layout) -> Result<NonNull<T>> {
        let old_ptr = ptr.as_ptr().cast::<u8>();
        let new_size = new_layout.size();
        // SAFETY: `old_ptr` was allocated from the global allocator with `old_layout`
        // (sharing alignment `ALIGN` with `new_layout`), and `new_size > 0` satisfies
        // `Layout`'s `isize::MAX` rounding invariant.
        let raw = unsafe { alloc::realloc(old_ptr, old_layout, new_size) };
        NonNull::new(raw.cast::<T>()).ok_or_else(|| ArborError::InvalidData {
            context: "AlignedVec",
            reason: "memory allocation failed".to_string(),
        })
    }

    /// Creates an empty `AlignedVec` without allocating heap memory.
    ///
    /// Its base pointer is still guaranteed to be aligned to `ALIGN` bytes.
    #[inline]
    pub const fn new() -> Self {
        Self::assert_valid_align();
        let cap = if core::mem::size_of::<T>() == 0 {
            MAX_LEN
        } else {
            0
        };
        Self {
            ptr: Self::dangling(),
            len: 0,
            cap,
            _marker: PhantomData,
        }
    }

    /// Creates an empty `AlignedVec` with pre-allocated capacity for at least `capacity` elements.
    ///
    /// Returns [`ArborError::InvalidConfig`] if `capacity` overflows layout limits or
    /// [`ArborError::InvalidData`] if allocation fails.
    pub fn try_with_capacity(capacity: usize) -> Result<Self> {
        Self::assert_valid_align();
        if core::mem::size_of::<T>() == 0 {
            if capacity > MAX_LEN {
                return Err(ArborError::InvalidConfig {
                    field: "capacity",
                    reason: format!("ZST capacity {capacity} exceeds isize::MAX ({MAX_LEN})"),
                });
            }
            return Ok(Self::new());
        }
        if capacity == 0 {
            return Ok(Self::new());
        }
        let layout = Self::checked_layout(capacity)?;
        let ptr = Self::alloc_raw(layout)?;
        Ok(Self {
            ptr,
            len: 0,
            cap: capacity,
            _marker: PhantomData,
        })
    }

    /// Allocates an `AlignedVec` of length `len` initialized to all-zero bytes.
    ///
    /// Uses the allocator's zeroed allocation path directly without an extra initialization pass.
    pub fn try_zeroed(len: usize) -> Result<Self>
    where
        T: Zeroable,
    {
        Self::assert_valid_align();
        if core::mem::size_of::<T>() == 0 {
            if len > MAX_LEN {
                return Err(ArborError::InvalidConfig {
                    field: "capacity",
                    reason: format!("ZST length {len} exceeds isize::MAX ({MAX_LEN})"),
                });
            }
            return Ok(Self {
                ptr: Self::dangling(),
                len,
                cap: MAX_LEN,
                _marker: PhantomData,
            });
        }
        if len == 0 {
            return Ok(Self::new());
        }
        let layout = Self::checked_layout(len)?;
        let ptr = Self::alloc_zeroed_raw(layout)?;
        Ok(Self {
            ptr,
            len,
            cap: len,
            _marker: PhantomData,
        })
    }

    /// Returns the number of initialized elements in the vector.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the vector contains no elements.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the number of elements the vector can hold without reallocating.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.cap
    }

    /// Returns a raw pointer to the vector's buffer (always aligned to `ALIGN` bytes).
    #[inline]
    pub fn as_ptr(&self) -> *const T {
        self.ptr.as_ptr()
    }

    /// Returns a mutable raw pointer to the vector's buffer (always aligned to `ALIGN` bytes).
    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr.as_ptr()
    }

    /// Returns a shared slice over all initialized elements.
    #[inline]
    #[allow(unsafe_code)]
    pub fn as_slice(&self) -> &[T] {
        // SAFETY: `self.ptr` is non-null and aligned to `ALIGN >= align_of::<T>()`;
        // `self.len` elements are initialized within a single allocation (or dangling
        // when `self.len == 0` or `size_of::<T>() == 0`), and `self.len * size_of::<T>() <= isize::MAX`.
        unsafe { core::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    /// Returns a mutable slice over all initialized elements.
    #[inline]
    #[allow(unsafe_code)]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        // SAFETY: `self.ptr` is non-null, aligned to `ALIGN >= align_of::<T>()`, and
        // exclusively borrowed by `&mut self`; `self.len` elements are initialized within
        // a single allocation (or dangling when `self.len == 0` or `size_of::<T>() == 0`),
        // and `self.len * size_of::<T>() <= isize::MAX`.
        unsafe { core::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }

    /// Ensures capacity for at least `additional` more elements beyond `self.len()`.
    ///
    /// Preserves `self` intact if layout computation overflows or allocation fails.
    pub fn try_reserve(&mut self, additional: usize) -> Result<()> {
        let required =
            self.len
                .checked_add(additional)
                .ok_or_else(|| ArborError::InvalidConfig {
                    field: "capacity",
                    reason: format!(
                        "reserving {additional} elements beyond length {} overflows usize",
                        self.len
                    ),
                })?;

        if core::mem::size_of::<T>() == 0 {
            if required > MAX_LEN {
                return Err(ArborError::InvalidConfig {
                    field: "capacity",
                    reason: format!("ZST capacity {required} exceeds isize::MAX ({MAX_LEN})"),
                });
            }
            return Ok(());
        }

        if required <= self.cap {
            return Ok(());
        }

        let candidate_cap = self.cap.saturating_mul(2).max(required);
        let (new_cap, new_layout) = match Self::checked_layout(candidate_cap) {
            Ok(layout) => (candidate_cap, layout),
            Err(_) => (required, Self::checked_layout(required)?),
        };

        let new_ptr = if self.cap == 0 {
            Self::alloc_raw(new_layout)?
        } else {
            let old_layout = Self::current_layout_unchecked(self.cap);
            Self::realloc_raw(self.ptr, old_layout, new_layout)?
        };

        self.ptr = new_ptr;
        self.cap = new_cap;
        Ok(())
    }

    /// Appends an element to the back of the vector, growing aligned storage if needed.
    #[inline]
    #[allow(unsafe_code)]
    pub fn try_push(&mut self, value: T) -> Result<()> {
        if self.len == self.cap {
            self.try_reserve(1)?;
        }
        let idx = self.len;
        // SAFETY: `idx < self.cap` is guaranteed after `try_reserve(1)`, so `add(idx)`
        // stays within the allocated object (or is a zero-byte ZST offset).
        let dst = unsafe { self.ptr.as_ptr().add(idx) };
        // SAFETY: `dst` is aligned to `ALIGN >= align_of::<T>()` and points to an
        // uninitialized writable element slot within `self.cap`.
        unsafe { dst.write(value) };
        self.len = idx + 1;
        Ok(())
    }

    /// Removes the last element from the vector and returns it, or `None` if empty.
    #[inline]
    #[allow(unsafe_code)]
    pub fn pop(&mut self) -> Option<T> {
        if self.len == 0 {
            return None;
        }
        let new_len = self.len - 1;
        self.len = new_len;
        // SAFETY: `new_len < old_len <= self.cap`, so `add(new_len)` is in bounds of the
        // active allocation (or a zero-byte ZST offset).
        let src = unsafe { self.ptr.as_ptr().add(new_len) };
        // SAFETY: Slot `new_len` held an initialized `T` and `self.len` has already been
        // decremented so ownership moves out cleanly without double-drop.
        Some(unsafe { src.read() })
    }

    /// Shortens the vector to `new_len` elements, dropping the truncated tail in-place.
    ///
    /// Has no effect if `new_len >= self.len()`. Retains allocated capacity for reuse.
    #[allow(unsafe_code)]
    pub fn truncate(&mut self, new_len: usize) {
        if new_len >= self.len {
            return;
        }
        let remaining = self.len - new_len;
        // Decrement `self.len` before dropping so a panicking `T::drop` cannot cause
        // double-drops when `self` is later dropped.
        self.len = new_len;
        // SAFETY: `new_len < old_len <= self.cap`, so `add(new_len)` is in bounds of the
        // active allocation (or a zero-byte ZST offset).
        let tail_ptr = unsafe { self.ptr.as_ptr().add(new_len) };
        let tail_slice = core::ptr::slice_from_raw_parts_mut(tail_ptr, remaining);
        // SAFETY: `tail_slice` covers `remaining` exclusively owned, initialized elements
        // detached from `self.len`; `drop_in_place` drops all of them cleanly.
        unsafe { core::ptr::drop_in_place(tail_slice) };
    }

    /// Drops all initialized elements while keeping the allocated buffer for zero-alloc reuse.
    #[inline]
    pub fn clear(&mut self) {
        self.truncate(0);
    }

    /// Resizes the vector in-place to `new_len`, invoking `f` for each newly appended element.
    ///
    /// Panic-safe: if `f` panics partway through growth, `self.len()` accurately reflects
    /// the initialized prefix so unwinding drops only initialized elements and leaks nothing.
    pub fn try_resize_with<F>(&mut self, new_len: usize, mut f: F) -> Result<()>
    where
        F: FnMut() -> T,
    {
        if new_len <= self.len {
            self.truncate(new_len);
            return Ok(());
        }
        let additional = new_len - self.len;
        self.try_reserve(additional)?;
        while self.len < new_len {
            let value = f();
            self.try_push(value)?;
        }
        Ok(())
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
        if new_len <= self.len {
            self.truncate(new_len);
            return Ok(());
        }
        let additional = new_len - self.len;
        self.try_reserve(additional)?;
        let clone_until = new_len - 1;
        while self.len < clone_until {
            let cloned = value.clone();
            self.try_push(cloned)?;
        }
        self.try_push(value)
    }

    /// Overwrites all `self.len()` initialized elements with all-zero bytes in-place without
    /// reallocating.
    #[inline]
    #[allow(unsafe_code)]
    pub fn zero_fill(&mut self)
    where
        T: Zeroable,
    {
        if core::mem::size_of::<T>() > 0 && self.len > 0 {
            // SAFETY: `self.ptr` points to a live allocation of at least `self.len`
            // elements, `&mut self` grants exclusive access, and `T: Zeroable` guarantees
            // all-zero bytes represent a valid `T` with no drop glue.
            unsafe {
                core::ptr::write_bytes(self.ptr.as_ptr(), 0, self.len);
            }
        }
    }

    /// Fallibly clones the vector into a fresh `ALIGN`-byte aligned allocation.
    pub fn try_clone(&self) -> Result<Self>
    where
        T: Clone,
    {
        let mut out = Self::try_with_capacity(self.len)?;
        for elem in self.as_slice() {
            out.try_push(elem.clone())?;
        }
        Ok(out)
    }
}

impl<T, const ALIGN: usize> Drop for AlignedVec<T, ALIGN> {
    #[allow(unsafe_code)]
    fn drop(&mut self) {
        let _guard = if core::mem::size_of::<T>() > 0 && self.cap > 0 {
            let layout = Self::current_layout_unchecked(self.cap);
            Some(DeallocGuard {
                ptr: self.ptr.cast::<u8>(),
                layout,
            })
        } else {
            None
        };

        let len = self.len;
        self.len = 0;
        if len > 0 {
            let slice_ptr = core::ptr::slice_from_raw_parts_mut(self.ptr.as_ptr(), len);
            // SAFETY: `slice_ptr` covers the `len` exclusively owned initialized elements.
            // `_guard` was constructed earlier in this frame so backing memory is released
            // only after `drop_in_place` completes (even if an element destructor panics).
            unsafe {
                core::ptr::drop_in_place(slice_ptr);
            }
        }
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
            Err(_) => match Self::checked_layout(self.len) {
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
