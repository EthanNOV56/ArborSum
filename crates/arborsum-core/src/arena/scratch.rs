//! Pre-allocated 64-byte aligned histogram, sample-index, and gradient scratch workspaces.

#![deny(unsafe_code)]

use core::ops::Range;

use crate::arena::aligned_vec::AlignedVec;
use crate::config::GradHessPrecision;
use crate::error::{ArborError, Result};
use crate::parallel::{CachePadded, MAX_POOL_THREADS, ThreadPool};
use crate::types::{GradHess, GradHessF64, GradSample, HistBin};

/// Number of 16-byte [`HistBin`] entries per 64-byte cache line.
const HIST_BINS_PER_CACHE_LINE: usize = 64 / core::mem::size_of::<HistBin>();

/// Number of 4-byte `u32` bin-count entries per 64-byte cache line.
const COUNTS_PER_CACHE_LINE: usize = 64 / core::mem::size_of::<u32>();

const _: () = {
    assert!(core::mem::size_of::<HistBin>() == 16);
    assert!(HIST_BINS_PER_CACHE_LINE == 4);
    assert!(core::mem::size_of::<u32>() == 4);
    assert!(COUNTS_PER_CACHE_LINE == 16);
};

/// Shared `(bins, counts)` slice pair for one slot in [`HistogramPool`].
pub type HistSlotRef<'a> = (&'a [HistBin], &'a [u32]);

/// Mutable `(bins, counts)` slice pair for one slot in [`HistogramPool`].
pub type HistSlotMut<'a> = (&'a mut [HistBin], &'a mut [u32]);

#[inline]
fn split_two_disjoint_mut<T>(
    slice: &mut [T],
    stride: usize,
    len: usize,
    slot_a: usize,
    slot_b: usize,
) -> (&mut [T], &mut [T]) {
    if slot_a < slot_b {
        let (left, right) = slice.split_at_mut(slot_b * stride);
        let start_a = slot_a * stride;
        (&mut left[start_a..start_a + len], &mut right[..len])
    } else {
        let (left, right) = slice.split_at_mut(slot_a * stride);
        let start_b = slot_b * stride;
        (&mut right[..len], &mut left[start_b..start_b + len])
    }
}

#[inline]
fn split_three_for_subtract<T>(
    slice: &mut [T],
    stride: usize,
    len: usize,
    parent: usize,
    sibling: usize,
    dst: usize,
) -> (&[T], &[T], &mut [T]) {
    let (before_dst, from_dst) = slice.split_at_mut(dst * stride);
    let (dst_region, after_dst) = from_dst.split_at_mut(stride);

    let before: &[T] = before_dst;
    let after: &[T] = after_dst;
    let pick = |idx: usize| -> &[T] {
        if idx < dst {
            let start = idx * stride;
            &before[start..start + len]
        } else {
            let start = (idx - dst - 1) * stride;
            &after[start..start + len]
        }
    };

    (pick(parent), pick(sibling), &mut dst_region[..len])
}

/// Contiguous 64-byte aligned dual-plane pool of fixed-width histogram slots.
///
/// Each slot stores two 64-byte cache-line-aligned planes:
/// - `HistBin` `(sum_grad, sum_hess)` accumulators (physical stride rounded up to a multiple
///   of 4 [`HistBin`]s = 64 bytes), and
/// - exact `u32` sample counts (physical stride rounded up to a multiple of 16 `u32`s = 64 bytes).
///
/// Every slot in both planes begins on an exact 64-byte cache-line boundary to prevent
/// cross-slot false sharing.
#[derive(Clone, Debug)]
pub struct HistogramPool {
    buf: AlignedVec<HistBin, 64>,
    counts: AlignedVec<u32, 64>,
    num_slots: usize,
    bins_per_slot: usize,
    slot_stride: usize,
    count_slot_stride: usize,
}

impl HistogramPool {
    /// Allocates a zero-initialized dual-plane pool with `num_slots` slots and `bins_per_slot`
    /// logical [`HistBin`]s and `u32` counts per slot.
    ///
    /// Rejects `num_slots == 0`, `bins_per_slot == 0`, or size overflow with
    /// [`ArborError::InvalidConfig`].
    pub fn try_new(num_slots: usize, bins_per_slot: usize) -> Result<Self> {
        if num_slots == 0 {
            return Err(ArborError::InvalidConfig {
                field: "num_slots",
                reason: "must be >= 1".to_string(),
            });
        }
        if bins_per_slot == 0 {
            return Err(ArborError::InvalidConfig {
                field: "bins_per_slot",
                reason: "must be >= 1".to_string(),
            });
        }

        let slot_stride = bins_per_slot
            .div_ceil(HIST_BINS_PER_CACHE_LINE)
            .checked_mul(HIST_BINS_PER_CACHE_LINE)
            .ok_or_else(|| ArborError::InvalidConfig {
                field: "bins_per_slot",
                reason: format!("slot stride for {bins_per_slot} bins overflows usize"),
            })?;

        let count_slot_stride = bins_per_slot
            .div_ceil(COUNTS_PER_CACHE_LINE)
            .checked_mul(COUNTS_PER_CACHE_LINE)
            .ok_or_else(|| ArborError::InvalidConfig {
                field: "bins_per_slot",
                reason: format!("count slot stride for {bins_per_slot} bins overflows usize"),
            })?;

        let total_bins =
            num_slots
                .checked_mul(slot_stride)
                .ok_or_else(|| ArborError::InvalidConfig {
                    field: "num_slots",
                    reason: format!(
                        "{num_slots} slots with stride {slot_stride} overflows total bin count"
                    ),
                })?;

        let total_counts =
            num_slots
                .checked_mul(count_slot_stride)
                .ok_or_else(|| ArborError::InvalidConfig {
                    field: "num_slots",
                    reason: format!(
                        "{num_slots} slots with count stride {count_slot_stride} overflows total count buffer"
                    ),
                })?;

        let buf = AlignedVec::<HistBin, 64>::try_zeroed(total_bins)?;
        let counts = AlignedVec::<u32, 64>::try_zeroed(total_counts)?;
        Ok(Self {
            buf,
            counts,
            num_slots,
            bins_per_slot,
            slot_stride,
            count_slot_stride,
        })
    }

    /// Computes exact pre-flight heap allocation bytes for a [`HistogramPool`] with `num_slots`
    /// slots and `bins_per_slot` logical bins per slot without allocating.
    pub fn estimated_bytes(num_slots: usize, bins_per_slot: usize) -> Result<usize> {
        if num_slots == 0 {
            return Err(ArborError::InvalidConfig {
                field: "num_slots",
                reason: "must be >= 1".to_string(),
            });
        }
        if bins_per_slot == 0 {
            return Err(ArborError::InvalidConfig {
                field: "bins_per_slot",
                reason: "must be >= 1".to_string(),
            });
        }

        let slot_stride = bins_per_slot
            .div_ceil(HIST_BINS_PER_CACHE_LINE)
            .checked_mul(HIST_BINS_PER_CACHE_LINE)
            .ok_or_else(|| ArborError::InvalidConfig {
                field: "bins_per_slot",
                reason: format!("slot stride for {bins_per_slot} bins overflows usize"),
            })?;

        let count_slot_stride = bins_per_slot
            .div_ceil(COUNTS_PER_CACHE_LINE)
            .checked_mul(COUNTS_PER_CACHE_LINE)
            .ok_or_else(|| ArborError::InvalidConfig {
                field: "bins_per_slot",
                reason: format!("count slot stride for {bins_per_slot} bins overflows usize"),
            })?;

        let hist_slot_bytes = slot_stride
            .checked_mul(core::mem::size_of::<HistBin>())
            .ok_or_else(|| ArborError::InvalidConfig {
                field: "bins_per_slot",
                reason: format!(
                    "histogram slot byte size for {bins_per_slot} bins overflows usize"
                ),
            })?;
        let count_slot_bytes = count_slot_stride
            .checked_mul(core::mem::size_of::<u32>())
            .ok_or_else(|| ArborError::InvalidConfig {
                field: "bins_per_slot",
                reason: format!("count slot byte size for {bins_per_slot} bins overflows usize"),
            })?;
        let per_slot_bytes = hist_slot_bytes
            .checked_add(count_slot_bytes)
            .ok_or_else(|| ArborError::InvalidConfig {
                field: "bins_per_slot",
                reason: format!("total slot byte size for {bins_per_slot} bins overflows usize"),
            })?;
        num_slots
            .checked_mul(per_slot_bytes)
            .ok_or_else(|| ArborError::InvalidConfig {
                field: "num_slots",
                reason: format!("{num_slots} slots * {per_slot_bytes} bytes/slot overflows usize"),
            })
    }

    /// Number of histogram slots in the pool.
    #[inline]
    pub fn num_slots(&self) -> usize {
        self.num_slots
    }

    /// Logical number of [`HistBin`]s exposed per slot.
    #[inline]
    pub fn bins_per_slot(&self) -> usize {
        self.bins_per_slot
    }

    /// Physical stride (in [`HistBin`]s) between adjacent slots (always a multiple of 4 = 64B).
    #[inline]
    pub fn slot_stride(&self) -> usize {
        self.slot_stride
    }

    /// Physical stride (in `u32` elements) between adjacent count slots (multiple of 16 = 64B).
    #[inline]
    pub fn count_slot_stride(&self) -> usize {
        self.count_slot_stride
    }

    /// Zeroes all slots in both `HistBin` and `u32` count planes in-place without reallocating.
    #[inline]
    pub fn zero_all(&mut self) {
        self.buf.zero_fill();
        self.counts.zero_fill();
    }

    /// Zeroes a single slot (including its alignment padding tail) across both planes in-place.
    pub fn zero_slot(&mut self, slot: usize) -> Result<()> {
        self.check_slot_bounds(slot)?;
        let start = slot * self.slot_stride;
        self.buf.as_mut_slice()[start..start + self.slot_stride].fill(HistBin::zero());
        let count_start = slot * self.count_slot_stride;
        self.counts.as_mut_slice()[count_start..count_start + self.count_slot_stride].fill(0);
        Ok(())
    }

    /// Returns a shared slice over slot `slot`'s logical bins (`len == bins_per_slot`).
    pub fn get_slot(&self, slot: usize) -> Result<&[HistBin]> {
        self.check_slot_bounds(slot)?;
        let start = slot * self.slot_stride;
        Ok(&self.buf.as_slice()[start..start + self.bins_per_slot])
    }

    /// Returns a mutable slice over slot `slot`'s logical bins (`len == bins_per_slot`).
    pub fn get_slot_mut(&mut self, slot: usize) -> Result<&mut [HistBin]> {
        self.check_slot_bounds(slot)?;
        let start = slot * self.slot_stride;
        Ok(&mut self.buf.as_mut_slice()[start..start + self.bins_per_slot])
    }

    /// Shared slice over slot `slot`'s logical bin counts (`len == bins_per_slot`).
    pub fn get_counts(&self, slot: usize) -> Result<&[u32]> {
        self.check_slot_bounds(slot)?;
        let start = slot * self.count_slot_stride;
        Ok(&self.counts.as_slice()[start..start + self.bins_per_slot])
    }

    /// Mutable slice over slot `slot`'s logical bin counts (`len == bins_per_slot`).
    pub fn get_counts_mut(&mut self, slot: usize) -> Result<&mut [u32]> {
        self.check_slot_bounds(slot)?;
        let start = slot * self.count_slot_stride;
        Ok(&mut self.counts.as_mut_slice()[start..start + self.bins_per_slot])
    }

    /// Shared `(bins, counts)` slices for `slot`.
    pub fn get_slot_and_counts(&self, slot: usize) -> Result<HistSlotRef<'_>> {
        self.check_slot_bounds(slot)?;
        let bin_start = slot * self.slot_stride;
        let count_start = slot * self.count_slot_stride;
        Ok((
            &self.buf.as_slice()[bin_start..bin_start + self.bins_per_slot],
            &self.counts.as_slice()[count_start..count_start + self.bins_per_slot],
        ))
    }

    /// Mutable `(bins, counts)` slices for `slot`.
    pub fn get_slot_and_counts_mut(&mut self, slot: usize) -> Result<HistSlotMut<'_>> {
        self.check_slot_bounds(slot)?;
        let bin_start = slot * self.slot_stride;
        let count_start = slot * self.count_slot_stride;
        Ok((
            &mut self.buf.as_mut_slice()[bin_start..bin_start + self.bins_per_slot],
            &mut self.counts.as_mut_slice()[count_start..count_start + self.bins_per_slot],
        ))
    }

    /// Returns two disjoint mutable slot slices for in-place histogram subtraction
    /// (e.g., `parent -= smaller_child`).
    ///
    /// Rejects out-of-bounds indices or `slot_a == slot_b` with [`ArborError::InvalidData`].
    pub fn get_two_slots_mut(
        &mut self,
        slot_a: usize,
        slot_b: usize,
    ) -> Result<(&mut [HistBin], &mut [HistBin])> {
        self.check_slot_bounds(slot_a)?;
        self.check_slot_bounds(slot_b)?;
        if slot_a == slot_b {
            return Err(ArborError::InvalidData {
                context: "HistogramPool",
                reason: format!("aliased mutable slot index {slot_a}"),
            });
        }

        Ok(split_two_disjoint_mut(
            self.buf.as_mut_slice(),
            self.slot_stride,
            self.bins_per_slot,
            slot_a,
            slot_b,
        ))
    }

    /// Two disjoint mutable `(bins, counts)` slot pairs (for in-place `parent -= built`).
    ///
    /// Rejects out-of-bounds indices or `slot_a == slot_b` with [`ArborError::InvalidData`].
    pub fn get_two_slots_and_counts_mut(
        &mut self,
        slot_a: usize,
        slot_b: usize,
    ) -> Result<(HistSlotMut<'_>, HistSlotMut<'_>)> {
        self.check_slot_bounds(slot_a)?;
        self.check_slot_bounds(slot_b)?;
        if slot_a == slot_b {
            return Err(ArborError::InvalidData {
                context: "HistogramPool",
                reason: format!("aliased mutable slot index {slot_a}"),
            });
        }

        let (bins_a, bins_b) = split_two_disjoint_mut(
            self.buf.as_mut_slice(),
            self.slot_stride,
            self.bins_per_slot,
            slot_a,
            slot_b,
        );
        let (counts_a, counts_b) = split_two_disjoint_mut(
            self.counts.as_mut_slice(),
            self.count_slot_stride,
            self.bins_per_slot,
            slot_a,
            slot_b,
        );
        Ok(((bins_a, counts_a), (bins_b, counts_b)))
    }

    /// Returns two shared source slots and one disjoint mutable destination slot for
    /// out-of-place histogram subtraction (`dst = parent - sibling`).
    ///
    /// Rejects out-of-bounds or duplicate indices with [`ArborError::InvalidData`].
    pub fn get_three_slots_for_subtract(
        &mut self,
        parent: usize,
        sibling: usize,
        dst: usize,
    ) -> Result<(&[HistBin], &[HistBin], &mut [HistBin])> {
        self.check_slot_bounds(parent)?;
        self.check_slot_bounds(sibling)?;
        self.check_slot_bounds(dst)?;
        if parent == sibling || parent == dst || sibling == dst {
            return Err(ArborError::InvalidData {
                context: "HistogramPool",
                reason: format!(
                    "histogram subtraction requires distinct slots, got parent={parent}, sibling={sibling}, dst={dst}"
                ),
            });
        }

        Ok(split_three_for_subtract(
            self.buf.as_mut_slice(),
            self.slot_stride,
            self.bins_per_slot,
            parent,
            sibling,
            dst,
        ))
    }

    /// Two shared source slots and one disjoint mutable destination slot with counts.
    ///
    /// Rejects out-of-bounds or duplicate indices with [`ArborError::InvalidData`].
    pub fn get_three_slots_and_counts_for_subtract(
        &mut self,
        parent: usize,
        sibling: usize,
        dst: usize,
    ) -> Result<(HistSlotRef<'_>, HistSlotRef<'_>, HistSlotMut<'_>)> {
        self.check_slot_bounds(parent)?;
        self.check_slot_bounds(sibling)?;
        self.check_slot_bounds(dst)?;
        if parent == sibling || parent == dst || sibling == dst {
            return Err(ArborError::InvalidData {
                context: "HistogramPool",
                reason: format!(
                    "histogram subtraction requires distinct slots, got parent={parent}, sibling={sibling}, dst={dst}"
                ),
            });
        }

        let (p_bins, s_bins, d_bins) = split_three_for_subtract(
            self.buf.as_mut_slice(),
            self.slot_stride,
            self.bins_per_slot,
            parent,
            sibling,
            dst,
        );
        let (p_counts, s_counts, d_counts) = split_three_for_subtract(
            self.counts.as_mut_slice(),
            self.count_slot_stride,
            self.bins_per_slot,
            parent,
            sibling,
            dst,
        );
        Ok(((p_bins, p_counts), (s_bins, s_counts), (d_bins, d_counts)))
    }

    #[inline]
    fn check_slot_bounds(&self, slot: usize) -> Result<()> {
        if slot >= self.num_slots {
            return Err(ArborError::InvalidData {
                context: "HistogramPool",
                reason: format!("slot {slot} out of bounds for {} slots", self.num_slots),
            });
        }
        Ok(())
    }
}

/// Ping-pong pair of 64-byte aligned `u32` sample-index buffers for leaf partitioning.
#[derive(Clone, Debug)]
pub struct DoubleIndexBuf {
    active: AlignedVec<u32, 64>,
    scratch: AlignedVec<u32, 64>,
}

impl DoubleIndexBuf {
    /// Allocates an `active` buffer initialized to the identity permutation `0..num_rows`
    /// and a zeroed `scratch` buffer of length `num_rows`.
    ///
    /// Rejects `num_rows == 0` or `num_rows > u32::MAX as usize` with [`ArborError::InvalidConfig`].
    pub fn try_new(num_rows: usize) -> Result<Self> {
        if num_rows == 0 {
            return Err(ArborError::InvalidConfig {
                field: "num_rows",
                reason: "must be >= 1".to_string(),
            });
        }
        if u32::try_from(num_rows).is_err() {
            return Err(ArborError::InvalidConfig {
                field: "num_rows",
                reason: format!("must be <= {}, got {num_rows}", u32::MAX),
            });
        }

        let mut active = AlignedVec::<u32, 64>::try_zeroed(num_rows)?;
        for (i, slot) in active.as_mut_slice().iter_mut().enumerate() {
            *slot = i as u32;
        }
        let scratch = AlignedVec::<u32, 64>::try_zeroed(num_rows)?;
        Ok(Self { active, scratch })
    }

    /// Number of sample indices held in each buffer.
    #[inline]
    pub fn len(&self) -> usize {
        self.active.len()
    }

    /// Returns `true` if the buffers hold zero elements (always `false` after construction).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.active.is_empty()
    }

    /// Resets `active` to the identity permutation `0..len` in-place with zero allocations.
    #[inline]
    pub fn reset_identity(&mut self) {
        for (i, slot) in self.active.as_mut_slice().iter_mut().enumerate() {
            *slot = i as u32;
        }
    }

    /// Shared slice over the active sample-index buffer.
    #[inline]
    pub fn active(&self) -> &[u32] {
        self.active.as_slice()
    }

    /// Mutable slice over the active sample-index buffer.
    #[inline]
    pub fn active_mut(&mut self) -> &mut [u32] {
        self.active.as_mut_slice()
    }

    /// Shared slice over the scratch sample-index buffer.
    #[inline]
    pub fn scratch(&self) -> &[u32] {
        self.scratch.as_slice()
    }

    /// Mutable slice over the scratch sample-index buffer.
    #[inline]
    pub fn scratch_mut(&mut self) -> &mut [u32] {
        self.scratch.as_mut_slice()
    }

    /// Returns a shared view of `active` alongside a mutable view of `scratch`.
    #[inline]
    pub fn active_and_scratch_mut(&mut self) -> (&[u32], &mut [u32]) {
        (self.active.as_slice(), self.scratch.as_mut_slice())
    }

    /// Returns disjoint mutable views of both `active` and `scratch`.
    #[inline]
    pub fn both_mut(&mut self) -> (&mut [u32], &mut [u32]) {
        (self.active.as_mut_slice(), self.scratch.as_mut_slice())
    }

    /// Swaps `active` and `scratch` in `O(1)` time with zero allocations.
    #[inline]
    pub fn swap(&mut self) {
        core::mem::swap(&mut self.active, &mut self.scratch);
    }

    /// Copies `scratch[range]` into `active[range]` after validating range bounds.
    ///
    /// Useful when partitioning a single leaf subrange without swapping the entire buffer.
    pub fn copy_scratch_range_to_active(&mut self, range: Range<usize>) -> Result<()> {
        if range.start > range.end || range.end > self.active.len() {
            return Err(ArborError::InvalidData {
                context: "DoubleIndexBuf",
                reason: format!(
                    "range {}..{} out of bounds for length {}",
                    range.start,
                    range.end,
                    self.active.len()
                ),
            });
        }
        self.active.as_mut_slice()[range.clone()].copy_from_slice(&self.scratch.as_slice()[range]);
        Ok(())
    }
}

/// 64-byte aligned contiguous buffer for gathered leaf `(grad, hess)` pairs of type `G`.
#[derive(Clone, Debug)]
pub struct OrderedGradBufGeneric<G: GradSample> {
    buf: AlignedVec<G, 64>,
}

/// 64-byte aligned contiguous buffer for gathered leaf `f32` [`GradHess`] pairs.
pub type OrderedGradBuf = OrderedGradBufGeneric<GradHess>;

/// 64-byte aligned contiguous buffer for gathered leaf `f64` [`GradHessF64`] pairs.
pub type OrderedGradBufF64 = OrderedGradBufGeneric<GradHessF64>;

impl<G: GradSample> OrderedGradBufGeneric<G> {
    /// Allocates a zero-initialized 64-byte aligned buffer of `num_rows` entries.
    ///
    /// Rejects `num_rows == 0` with [`ArborError::InvalidConfig`].
    pub fn try_new(num_rows: usize) -> Result<Self> {
        if num_rows == 0 {
            return Err(ArborError::InvalidConfig {
                field: "num_rows",
                reason: "must be >= 1".to_string(),
            });
        }
        let buf = AlignedVec::<G, 64>::try_zeroed(num_rows)?;
        Ok(Self { buf })
    }

    /// Creates an empty zero-capacity buffer with zero heap allocations.
    #[inline]
    pub(crate) const fn empty() -> Self {
        Self {
            buf: AlignedVec::new(),
        }
    }

    /// Maximum number of gathered gradients the buffer can store.
    #[inline]
    pub fn len(&self) -> usize {
        self.buf.len()
    }

    /// Returns `true` if the buffer has zero capacity.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    /// Shared view of the underlying 64-byte aligned gradient buffer.
    #[inline]
    pub fn as_slice(&self) -> &[G] {
        self.buf.as_slice()
    }

    /// Mutable view of the underlying 64-byte aligned gradient buffer.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [G] {
        self.buf.as_mut_slice()
    }

    /// Gathers `source[idx]` for each `idx` in `indices` into the prefix `0..indices.len()`
    /// with zero heap allocations.
    ///
    /// Returns [`ArborError::ShapeMismatch`] if `indices.len() > self.len()`, or
    /// [`ArborError::InvalidData`] if any index exceeds `source.len()`.
    pub fn gather_from_indices(&mut self, source: &[G], indices: &[u32]) -> Result<&[G]> {
        if indices.len() > self.buf.len() {
            return Err(ArborError::ShapeMismatch {
                context: "OrderedGradBuf",
                expected: self.buf.len(),
                actual: indices.len(),
            });
        }

        let dst_slice = &mut self.buf.as_mut_slice()[..indices.len()];
        for (dst, &raw_idx) in dst_slice.iter_mut().zip(indices.iter()) {
            let src_idx = raw_idx as usize;
            let Some(&gh) = source.get(src_idx) else {
                return Err(ArborError::InvalidData {
                    context: "OrderedGradBuf",
                    reason: format!(
                        "sample index {src_idx} out of bounds for source length {}",
                        source.len()
                    ),
                });
            };
            *dst = gh;
        }

        Ok(&self.buf.as_slice()[..indices.len()])
    }
}

/// Internal raw-pointer wrapper enabling strictly disjoint per-thread mutable access
/// to [`PerThreadScratch`] slots inside scoped [`ThreadPool`] epochs.
struct DisjointSlotPtr<S>(*mut CachePadded<S>);

// SAFETY: `DisjointSlotPtr<S>` is strictly private to `PerThreadScratch` and is only
// shared across threads inside `&mut self` scoped epochs where `ThreadPool` guarantees
// each thread index `tid` accesses a unique, non-overlapping slot `base.add(tid)` on at
// most one thread at a time. Because `S: Send`, transferring exclusive mutable access
// to slot `tid` to worker `tid` for the epoch duration is sound.
#[allow(unsafe_code)]
unsafe impl<S: Send> Sync for DisjointSlotPtr<S> {}

impl<S> DisjointSlotPtr<S> {
    /// Invokes `f` with an exclusive mutable reference to slot `tid`.
    ///
    /// # Safety
    /// - `self.0` must point to a live `CachePadded<S>` allocation of length `> tid`.
    /// - No other reference or concurrent thread may access slot `tid` during this call.
    #[inline]
    #[allow(unsafe_code)]
    unsafe fn with_slot_mut<R>(&self, tid: usize, f: impl FnOnce(&mut S) -> R) -> R {
        // SAFETY: Caller guarantees `tid` is strictly in bounds of the live
        // `PerThreadScratch` backing buffer (or is a zero-byte ZST offset).
        let slot_ptr = unsafe { self.0.add(tid) };
        // SAFETY: Caller guarantees exclusive non-aliasing access to slot `tid` for
        // the duration of `f`, and `slot_ptr` is 128-byte aligned and initialized.
        let slot_ref = unsafe { &mut *slot_ptr };
        f(&mut slot_ref.value)
    }
}

/// 128-byte cache-padded per-thread scratch storage preventing L1/L2 cache-line and
/// spatial-prefetcher sector false sharing across worker threads.
///
/// Adjacent slots are guaranteed to be separated by at least 128 bytes whenever
/// `size_of::<S>() > 0`.
#[derive(Clone, Debug)]
pub struct PerThreadScratch<S> {
    slots: Vec<CachePadded<S>>,
}

impl<S> PerThreadScratch<S> {
    /// Allocates `num_threads` 128-byte padded slots initialized by `init(thread_id)`.
    ///
    /// Rejects `num_threads == 0` or `num_threads > MAX_POOL_THREADS` with
    /// [`ArborError::InvalidConfig`].
    pub fn try_new_with<F>(num_threads: usize, mut init: F) -> Result<Self>
    where
        F: FnMut(usize) -> S,
    {
        if num_threads == 0 {
            return Err(ArborError::InvalidConfig {
                field: "num_threads",
                reason: "must be >= 1, got 0".to_string(),
            });
        }
        if num_threads > MAX_POOL_THREADS {
            return Err(ArborError::InvalidConfig {
                field: "num_threads",
                reason: format!("must be <= {MAX_POOL_THREADS}, got {num_threads}"),
            });
        }

        let mut slots = Vec::with_capacity(num_threads);
        for tid in 0..num_threads {
            slots.push(CachePadded::new(init(tid)));
        }
        Ok(Self { slots })
    }

    /// Allocates `num_threads` 128-byte padded slots initialized via [`Default::default`].
    pub fn try_new_default(num_threads: usize) -> Result<Self>
    where
        S: Default,
    {
        Self::try_new_with(num_threads, |_| S::default())
    }

    /// Number of allocated per-thread slots.
    #[inline]
    pub fn num_threads(&self) -> usize {
        self.slots.len()
    }

    /// Returns a shared reference to slot `thread_id`, or `None` if out of bounds.
    #[inline]
    pub fn get(&self, thread_id: usize) -> Option<&S> {
        self.slots.get(thread_id).map(|slot| &slot.value)
    }

    /// Returns a mutable reference to slot `thread_id`, or `None` if out of bounds.
    #[inline]
    pub fn get_mut(&mut self, thread_id: usize) -> Option<&mut S> {
        self.slots.get_mut(thread_id).map(|slot| &mut slot.value)
    }

    /// Returns the underlying slice of 128-byte padded slots.
    #[inline]
    pub fn as_padded_slice(&self) -> &[CachePadded<S>] {
        &self.slots
    }

    /// Returns a mutable slice over the underlying 128-byte padded slots.
    #[inline]
    pub fn as_padded_mut_slice(&mut self) -> &mut [CachePadded<S>] {
        &mut self.slots
    }

    /// Iterates sequentially over shared references to all per-thread states in thread-ID order.
    #[inline]
    pub fn iter(&self) -> impl ExactSizeIterator<Item = &S> + DoubleEndedIterator {
        self.slots.iter().map(|slot| &slot.value)
    }

    /// Iterates sequentially over mutable references to all per-thread states in thread-ID order.
    #[inline]
    pub fn iter_mut(&mut self) -> impl ExactSizeIterator<Item = &mut S> + DoubleEndedIterator {
        self.slots.iter_mut().map(|slot| &mut slot.value)
    }

    /// Executes `f(thread_id, &mut slot)` once per thread in `0..pool.num_threads()` with
    /// exclusive mutable access to each thread's own 128-byte padded slot.
    ///
    /// Returns [`ArborError::ShapeMismatch`] if `self.num_threads() < pool.num_threads()`.
    #[allow(unsafe_code)]
    pub fn for_each_thread<F>(&mut self, pool: &ThreadPool, f: F) -> Result<()>
    where
        S: Send,
        F: Fn(usize, &mut S) + Sync,
    {
        if self.slots.len() < pool.num_threads() {
            return Err(ArborError::ShapeMismatch {
                context: "PerThreadScratch",
                expected: pool.num_threads(),
                actual: self.slots.len(),
            });
        }

        let base = DisjointSlotPtr(self.slots.as_mut_ptr());
        pool.broadcast(|tid, _num_threads| {
            // SAFETY: `self.slots.len() >= pool.num_threads()` so `tid < self.slots.len()`.
            // Requiring `&mut self` prevents `f` from re-entering `self`, `self.slots` is
            // untouched until `pool.broadcast` completes its `Acquire` barrier, and
            // `ThreadPool::broadcast` runs each `tid` on at most one thread at a time.
            unsafe {
                base.with_slot_mut(tid, |slot| f(tid, slot));
            }
        });
        Ok(())
    }

    /// Dynamically claims chunks of `0..len` (size `chunk_size.max(1)`) across `pool`,
    /// passing each thread exclusive mutable access to its own 128-byte padded slot.
    ///
    /// Returns [`ArborError::ShapeMismatch`] if `self.num_threads() < pool.num_threads()`.
    #[allow(unsafe_code)]
    pub fn for_each_dynamic<F>(
        &mut self,
        pool: &ThreadPool,
        len: usize,
        chunk_size: usize,
        f: F,
    ) -> Result<()>
    where
        S: Send,
        F: Fn(usize, &mut S, Range<usize>) + Sync,
    {
        if self.slots.len() < pool.num_threads() {
            return Err(ArborError::ShapeMismatch {
                context: "PerThreadScratch",
                expected: pool.num_threads(),
                actual: self.slots.len(),
            });
        }

        let base = DisjointSlotPtr(self.slots.as_mut_ptr());
        pool.for_each_dynamic(len, chunk_size, |tid, range| {
            // SAFETY: `self.slots.len() >= pool.num_threads()` so `tid < self.slots.len()`.
            // Requiring `&mut self` prevents `f` from re-entering `self`, `self.slots` is
            // untouched until `pool.for_each_dynamic` completes its `Acquire` barrier, and
            // each worker `tid` claims and executes its own chunks sequentially without
            // sharing `tid` with any other thread.
            unsafe {
                base.with_slot_mut(tid, |slot| f(tid, slot, range));
            }
        });
        Ok(())
    }
}

/// Sizing specification for a pre-allocated zero-iteration-allocation training arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArenaSpec {
    /// Dataset row count (`1..=u32::MAX as usize`).
    pub num_rows: usize,
    /// Number of leaf-histogram slots (`>= 1`, e.g., `num_leaves` or active cache capacity).
    pub hist_slots: usize,
    /// Logical [`HistBin`] count per leaf slot (`>= 1`, internally padded to a multiple of 4 = 64B).
    pub bins_per_slot: usize,
    /// Worker thread count (`1..=MAX_POOL_THREADS`).
    pub num_threads: usize,
}

impl ArenaSpec {
    /// Validates all arena sizing invariants without clamping.
    pub fn validate(&self) -> Result<()> {
        if self.num_rows == 0 {
            return Err(ArborError::InvalidConfig {
                field: "num_rows",
                reason: "must be >= 1".to_string(),
            });
        }
        if u32::try_from(self.num_rows).is_err() {
            return Err(ArborError::InvalidConfig {
                field: "num_rows",
                reason: format!("must be <= {}, got {}", u32::MAX, self.num_rows),
            });
        }
        if self.hist_slots == 0 {
            return Err(ArborError::InvalidConfig {
                field: "hist_slots",
                reason: "must be >= 1".to_string(),
            });
        }
        if self.bins_per_slot == 0 {
            return Err(ArborError::InvalidConfig {
                field: "bins_per_slot",
                reason: "must be >= 1".to_string(),
            });
        }
        if self.num_threads == 0 {
            return Err(ArborError::InvalidConfig {
                field: "num_threads",
                reason: "must be >= 1, got 0".to_string(),
            });
        }
        if self.num_threads > MAX_POOL_THREADS {
            return Err(ArborError::InvalidConfig {
                field: "num_threads",
                reason: format!("must be <= {MAX_POOL_THREADS}, got {}", self.num_threads),
            });
        }
        Ok(())
    }

    /// Estimates exact heap allocation bytes for [`TrainingScratchArena`] under default
    /// [`GradHessPrecision::F32`] without allocating.
    pub fn estimated_bytes(&self) -> Result<usize> {
        self.estimated_bytes_for_precision(GradHessPrecision::F32)
    }

    /// Estimates exact heap allocation bytes for [`TrainingScratchArena`] under `precision`
    /// without allocating.
    pub fn estimated_bytes_for_precision(&self, precision: GradHessPrecision) -> Result<usize> {
        self.validate()?;
        let hist_bytes = HistogramPool::estimated_bytes(self.hist_slots, self.bins_per_slot)?;
        let index_bytes = self
            .num_rows
            .checked_mul(2 * core::mem::size_of::<u32>())
            .ok_or_else(|| ArborError::InvalidConfig {
                field: "num_rows",
                reason: format!(
                    "DoubleIndexBuf byte size for {} rows overflows usize",
                    self.num_rows
                ),
            })?;
        let gh_elem_bytes = match precision {
            GradHessPrecision::F32 => core::mem::size_of::<GradHess>(),
            GradHessPrecision::F64 => core::mem::size_of::<GradHessF64>(),
        };
        let grad_bytes =
            self.num_rows
                .checked_mul(gh_elem_bytes)
                .ok_or_else(|| ArborError::InvalidConfig {
                    field: "num_rows",
                    reason: format!(
                        "OrderedGradBuf byte size for {} rows overflows usize",
                        self.num_rows
                    ),
                })?;
        let scratch_bytes =
            self.num_threads
                .checked_mul(128)
                .ok_or_else(|| ArborError::InvalidConfig {
                    field: "num_threads",
                    reason: format!(
                        "PerThreadScratch byte size for {} threads overflows usize",
                        self.num_threads
                    ),
                })?;

        hist_bytes
            .checked_add(index_bytes)
            .and_then(|v| v.checked_add(grad_bytes))
            .and_then(|v| v.checked_add(scratch_bytes))
            .ok_or_else(|| ArborError::InvalidConfig {
                field: "num_rows",
                reason: "total ArenaSpec estimated_bytes overflows usize".to_string(),
            })
    }
}

/// Unified pre-allocated training workspace eliminating heap allocations inside boosting loops.
#[derive(Clone, Debug)]
pub struct TrainingScratchArena<S = ()> {
    /// Contiguous 64-byte aligned histogram slot pool.
    pub histograms: HistogramPool,
    /// Ping-pong 64-byte aligned sample-index buffers.
    pub indices: DoubleIndexBuf,
    /// 64-byte aligned gathered leaf `f32` gradient buffer (empty when constructed with `F64`).
    pub ordered_grads: OrderedGradBuf,
    /// 64-byte aligned gathered leaf `f64` gradient buffer (empty when constructed with `F32`).
    pub ordered_grads_f64: OrderedGradBufF64,
    /// 128-byte cache-padded per-thread scratch slots.
    pub thread_scratch: PerThreadScratch<S>,
}

impl TrainingScratchArena<()> {
    /// Pre-allocates a [`TrainingScratchArena`] with unit per-thread scratch slots under default
    /// [`GradHessPrecision::F32`].
    pub fn try_new(spec: ArenaSpec) -> Result<Self> {
        Self::try_new_with_scratch(spec, |_| ())
    }
}

impl<S> TrainingScratchArena<S> {
    /// Pre-allocates a [`TrainingScratchArena`] with per-thread scratch slots initialized by
    /// `init(thread_id)` under default [`GradHessPrecision::F32`].
    pub fn try_new_with_scratch<F>(spec: ArenaSpec, init: F) -> Result<Self>
    where
        F: FnMut(usize) -> S,
    {
        Self::try_new_with_precision(spec, GradHessPrecision::F32, init)
    }

    /// Pre-allocates a [`TrainingScratchArena`] for `precision` with zero double-allocation:
    /// `ordered_grads` is allocated iff `precision == F32`, and `ordered_grads_f64` is allocated
    /// iff `precision == F64`.
    pub fn try_new_with_precision<F>(
        spec: ArenaSpec,
        precision: GradHessPrecision,
        init: F,
    ) -> Result<Self>
    where
        F: FnMut(usize) -> S,
    {
        spec.validate()?;
        let histograms = HistogramPool::try_new(spec.hist_slots, spec.bins_per_slot)?;
        let indices = DoubleIndexBuf::try_new(spec.num_rows)?;
        let (ordered_grads, ordered_grads_f64) = match precision {
            GradHessPrecision::F32 => (
                OrderedGradBuf::try_new(spec.num_rows)?,
                OrderedGradBufF64::empty(),
            ),
            GradHessPrecision::F64 => (
                OrderedGradBuf::empty(),
                OrderedGradBufF64::try_new(spec.num_rows)?,
            ),
        };
        let thread_scratch = PerThreadScratch::try_new_with(spec.num_threads, init)?;
        Ok(Self {
            histograms,
            indices,
            ordered_grads,
            ordered_grads_f64,
            thread_scratch,
        })
    }

    /// Resets per-tree transient state (`indices` to `0..num_rows`) with zero heap allocations.
    #[inline]
    pub fn reset_for_tree(&mut self) {
        self.indices.reset_identity();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Test #35
    #[test]
    fn histogram_pool_slot_stride_rounding_and_64b_slot_boundaries() {
        for bins_per_slot in [1usize, 3, 4, 5, 255, 256, 257] {
            let pool = HistogramPool::try_new(5, bins_per_slot).unwrap();
            assert_eq!(pool.num_slots(), 5);
            assert_eq!(pool.bins_per_slot(), bins_per_slot);
            assert!(pool.slot_stride().is_multiple_of(4));
            assert!(pool.slot_stride() >= bins_per_slot);
            assert!(pool.slot_stride() < bins_per_slot + 4);

            for s in 0..5 {
                let slot = pool.get_slot(s).unwrap();
                assert_eq!(slot.len(), bins_per_slot);
                assert!(
                    slot.as_ptr().addr().is_multiple_of(64),
                    "slot {s} for bins_per_slot={bins_per_slot} was not 64B-aligned"
                );
            }
        }
    }

    // Test #36
    #[test]
    fn histogram_pool_rejects_zero_slots_zero_bins_and_overflow() {
        assert!(matches!(
            HistogramPool::try_new(0, 256),
            Err(ArborError::InvalidConfig {
                field: "num_slots",
                ..
            })
        ));
        assert!(matches!(
            HistogramPool::try_new(4, 0),
            Err(ArborError::InvalidConfig {
                field: "bins_per_slot",
                ..
            })
        ));
        assert!(matches!(
            HistogramPool::try_new(usize::MAX, 256),
            Err(ArborError::InvalidConfig { .. })
        ));
        assert!(matches!(
            HistogramPool::try_new(1, usize::MAX),
            Err(ArborError::InvalidConfig { .. })
        ));
    }

    // Test #37
    #[test]
    fn histogram_pool_get_two_slots_mut_disjoint_and_alias_rejection() {
        let mut pool = HistogramPool::try_new(4, 7).unwrap();

        {
            let (a, b) = pool.get_two_slots_mut(0, 2).unwrap();
            assert_eq!(a.len(), 7);
            assert_eq!(b.len(), 7);
            a[0] = HistBin {
                sum_grad: 1.5,
                sum_hess: 2.5,
            };
            b[6] = HistBin {
                sum_grad: -3.0,
                sum_hess: 4.0,
            };
        }
        assert_eq!(
            pool.get_slot(0).unwrap()[0],
            HistBin {
                sum_grad: 1.5,
                sum_hess: 2.5
            }
        );
        assert_eq!(
            pool.get_slot(2).unwrap()[6],
            HistBin {
                sum_grad: -3.0,
                sum_hess: 4.0
            }
        );

        {
            let (a, b) = pool.get_two_slots_mut(3, 1).unwrap();
            a[3] = HistBin {
                sum_grad: 10.0,
                sum_hess: 5.0,
            };
            b[3] = HistBin {
                sum_grad: -2.0,
                sum_hess: 1.0,
            };
        }
        assert_eq!(
            pool.get_slot(3).unwrap()[3],
            HistBin {
                sum_grad: 10.0,
                sum_hess: 5.0
            }
        );
        assert_eq!(
            pool.get_slot(1).unwrap()[3],
            HistBin {
                sum_grad: -2.0,
                sum_hess: 1.0
            }
        );

        assert!(matches!(
            pool.get_two_slots_mut(1, 1),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            pool.get_two_slots_mut(4, 0),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            pool.get_two_slots_mut(0, 4),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            pool.get_slot(4),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            pool.get_slot_mut(4),
            Err(ArborError::InvalidData { .. })
        ));
    }

    // Test #38
    #[test]
    fn histogram_pool_get_three_slots_for_subtract_exact_f64_subtraction() {
        let mut pool = HistogramPool::try_new(5, 5).unwrap();
        let orderings = [
            (0, 1, 2),
            (0, 2, 1),
            (1, 0, 2),
            (1, 2, 0),
            (2, 0, 1),
            (2, 1, 0),
            (0, 4, 2),
            (4, 1, 3),
        ];

        for (parent, sibling, dst) in orderings {
            pool.zero_all();
            {
                let p = pool.get_slot_mut(parent).unwrap();
                for (i, bin) in p.iter_mut().enumerate() {
                    bin.sum_grad = 16_777_216.0 + (i as f64) * 0.125;
                    bin.sum_hess = 16_777_216.0 + (i as f64) * 0.25;
                }
            }
            {
                let s = pool.get_slot_mut(sibling).unwrap();
                for bin in s.iter_mut() {
                    bin.sum_grad = 16_777_216.0;
                    bin.sum_hess = 16_777_216.0;
                }
            }

            {
                let (p, s, d) = pool
                    .get_three_slots_for_subtract(parent, sibling, dst)
                    .unwrap();
                assert_eq!(p.len(), 5);
                assert_eq!(s.len(), 5);
                assert_eq!(d.len(), 5);
                for i in 0..5 {
                    d[i] = HistBin::subtract(p[i], s[i]);
                }
            }

            let out = pool.get_slot(dst).unwrap();
            for (i, &bin) in out.iter().enumerate() {
                assert_eq!(
                    bin,
                    HistBin {
                        sum_grad: (i as f64) * 0.125,
                        sum_hess: (i as f64) * 0.25,
                    }
                );
            }
        }

        for invalid in [
            (0, 0, 1),
            (0, 1, 0),
            (1, 0, 0),
            (2, 2, 2),
            (5, 0, 1),
            (0, 5, 1),
            (0, 1, 5),
        ] {
            assert!(matches!(
                pool.get_three_slots_for_subtract(invalid.0, invalid.1, invalid.2),
                Err(ArborError::InvalidData { .. })
            ));
        }
    }

    // Test #39
    #[test]
    fn histogram_pool_zero_slot_and_zero_all_isolation() {
        let mut pool = HistogramPool::try_new(3, 5).unwrap();
        for s in 0..3 {
            for (i, bin) in pool.get_slot_mut(s).unwrap().iter_mut().enumerate() {
                *bin = HistBin {
                    sum_grad: (s * 10 + i + 1) as f64,
                    sum_hess: (s * 10 + i + 100) as f64,
                };
            }
        }

        pool.zero_slot(1).unwrap();
        assert!(
            pool.get_slot(1)
                .unwrap()
                .iter()
                .all(|&b| b == HistBin::zero())
        );
        assert_eq!(pool.get_slot(0).unwrap()[0].sum_grad, 1.0);
        assert_eq!(pool.get_slot(2).unwrap()[4].sum_grad, 25.0);
        assert!(matches!(
            pool.zero_slot(3),
            Err(ArborError::InvalidData { .. })
        ));

        pool.zero_all();
        for s in 0..3 {
            assert!(
                pool.get_slot(s)
                    .unwrap()
                    .iter()
                    .all(|&b| b == HistBin::zero())
            );
        }
    }

    // Test #40
    #[test]
    fn double_index_buf_identity_ping_pong_swap_and_range_copy() {
        let mut buf = DoubleIndexBuf::try_new(16).unwrap();
        assert_eq!(buf.len(), 16);
        assert!(!buf.is_empty());
        assert!(buf.active().as_ptr().addr().is_multiple_of(64));
        assert!(buf.scratch().as_ptr().addr().is_multiple_of(64));
        assert_eq!(buf.active(), &(0..16u32).collect::<Vec<_>>()[..]);
        assert_eq!(buf.scratch(), &[0u32; 16]);

        let active_ptr_before = buf.active().as_ptr();
        let scratch_ptr_before = buf.scratch().as_ptr();

        {
            let (active, scratch) = buf.active_and_scratch_mut();
            for (i, dst) in scratch.iter_mut().enumerate() {
                *dst = active[15 - i];
            }
        }
        buf.swap();
        assert_eq!(buf.active().as_ptr(), scratch_ptr_before);
        assert_eq!(buf.scratch().as_ptr(), active_ptr_before);
        assert_eq!(buf.active()[0], 15);
        assert_eq!(buf.active()[15], 0);
        assert_eq!(buf.scratch()[0], 0);

        {
            let (_active, scratch) = buf.both_mut();
            for (offset, dst) in scratch[4..10].iter_mut().enumerate() {
                *dst = 100 + offset as u32;
            }
        }
        buf.copy_scratch_range_to_active(4..10).unwrap();
        assert_eq!(buf.active()[3], 12);
        assert_eq!(&buf.active()[4..10], &[100, 101, 102, 103, 104, 105]);
        assert_eq!(buf.active()[10], 5);

        // Empty range is a valid no-op; out-of-bounds and inverted ranges return errors.
        buf.copy_scratch_range_to_active(5..5).unwrap();
        assert!(matches!(
            buf.copy_scratch_range_to_active(10..17),
            Err(ArborError::InvalidData { .. })
        ));
        let inverted_range = Range { start: 8, end: 4 };
        assert!(matches!(
            buf.copy_scratch_range_to_active(inverted_range),
            Err(ArborError::InvalidData { .. })
        ));

        buf.reset_identity();
        assert_eq!(buf.active(), &(0..16u32).collect::<Vec<_>>()[..]);
    }

    // Test #41
    #[test]
    fn double_index_buf_rejects_zero_and_over_u32_max() {
        assert!(matches!(
            DoubleIndexBuf::try_new(0),
            Err(ArborError::InvalidConfig {
                field: "num_rows",
                ..
            })
        ));

        #[cfg(target_pointer_width = "64")]
        {
            let over_u32 = (u32::MAX as usize) + 1;
            assert!(matches!(
                DoubleIndexBuf::try_new(over_u32),
                Err(ArborError::InvalidConfig {
                    field: "num_rows",
                    ..
                })
            ));
        }
    }

    // Test #42
    #[test]
    fn ordered_grad_buf_64b_alignment_and_gather_validation() {
        assert!(matches!(
            OrderedGradBuf::try_new(0),
            Err(ArborError::InvalidConfig {
                field: "num_rows",
                ..
            })
        ));

        let mut buf = OrderedGradBuf::try_new(8).unwrap();
        assert_eq!(buf.len(), 8);
        assert!(!buf.is_empty());
        assert!(buf.as_slice().as_ptr().addr().is_multiple_of(64));

        let source: Vec<GradHess> = (0..10)
            .map(|i| GradHess::new(i as f32 * -0.5, (i + 1) as f32))
            .collect();

        let gathered = buf.gather_from_indices(&source, &[7, 2, 9, 0, 4]).unwrap();
        assert!(gathered.as_ptr().addr().is_multiple_of(64));
        assert_eq!(
            gathered,
            &[source[7], source[2], source[9], source[0], source[4]]
        );

        let empty = buf.gather_from_indices(&source, &[]).unwrap();
        assert!(empty.is_empty());

        assert!(matches!(
            buf.gather_from_indices(&source, &[0, 1, 2, 3, 4, 5, 6, 7, 8]),
            Err(ArborError::ShapeMismatch {
                context: "OrderedGradBuf",
                expected: 8,
                actual: 9,
            })
        ));

        assert!(matches!(
            buf.gather_from_indices(&source, &[1, 10, 2]),
            Err(ArborError::InvalidData {
                context: "OrderedGradBuf",
                ..
            })
        ));
    }

    // Test #43
    #[test]
    fn per_thread_scratch_128b_address_separation() {
        assert!(matches!(
            PerThreadScratch::<u64>::try_new_default(0),
            Err(ArborError::InvalidConfig {
                field: "num_threads",
                ..
            })
        ));
        assert!(matches!(
            PerThreadScratch::<u64>::try_new_default(MAX_POOL_THREADS + 1),
            Err(ArborError::InvalidConfig {
                field: "num_threads",
                ..
            })
        ));

        let mut scratch = PerThreadScratch::<u64>::try_new_with(8, |tid| tid as u64 * 10).unwrap();
        assert_eq!(scratch.num_threads(), 8);
        assert!(scratch.get(8).is_none());
        assert!(scratch.get_mut(8).is_none());

        for t in 0..8 {
            let slot_ref = scratch.get(t).unwrap();
            assert_eq!(*slot_ref, t as u64 * 10);
            assert!(core::ptr::from_ref(slot_ref).addr().is_multiple_of(128));
            assert!(
                core::ptr::from_ref(&scratch.as_padded_slice()[t])
                    .addr()
                    .is_multiple_of(128)
            );
        }

        for t in 0..7 {
            let addr_curr = core::ptr::from_ref(scratch.get(t).unwrap()).addr();
            let addr_next = core::ptr::from_ref(scratch.get(t + 1).unwrap()).addr();
            assert!(
                addr_next - addr_curr >= 128,
                "slots {t} and {} separated by only {} bytes",
                t + 1,
                addr_next - addr_curr
            );
        }

        for (i, slot) in scratch.iter_mut().enumerate() {
            *slot += i as u64;
        }
        let rev_vals: Vec<u64> = scratch.iter().rev().copied().collect();
        assert_eq!(rev_vals, vec![77, 66, 55, 44, 33, 22, 11, 0]);
        assert_eq!(scratch.as_padded_mut_slice().len(), 8);
    }

    // Test #44
    #[test]
    fn per_thread_scratch_for_each_thread_parallel_mutation_and_reduction() {
        use core::cell::Cell;

        // `Cell<u64>` makes `NonSyncState` `!Sync` while remaining `Send`.
        #[derive(Debug)]
        struct NonSyncState {
            acc: Cell<u64>,
            log: Vec<u32>,
        }

        let pool = ThreadPool::new(4).unwrap();
        let mut scratch = PerThreadScratch::try_new_with(4, |_| NonSyncState {
            acc: Cell::new(0),
            log: Vec::with_capacity(2),
        })
        .unwrap();

        scratch
            .for_each_thread(&pool, |tid, state| {
                state.acc.set((tid as u64 + 1) * 10);
                state.log.push(tid as u32);
                state.log.push((tid as u32) * 3 + 1);
            })
            .unwrap();

        let total: u64 = scratch.iter().map(|s| s.acc.get()).sum();
        assert_eq!(total, 100);
        for (tid, state) in scratch.iter().enumerate() {
            assert_eq!(state.log, vec![tid as u32, (tid as u32) * 3 + 1]);
        }
    }

    // Test #45
    #[test]
    fn per_thread_scratch_for_each_dynamic_accumulates_exact_sum() {
        let pool = ThreadPool::new(4).unwrap();
        let mut scratch = PerThreadScratch::<[u64; 4]>::try_new_default(4).unwrap();
        let data: Vec<u64> = (1..=127u64).collect();

        scratch
            .for_each_dynamic(&pool, data.len(), 5, |tid, slot, range| {
                for &v in &data[range] {
                    slot[tid % 4] += v;
                }
            })
            .unwrap();

        // Zero-length call must be a clean no-op.
        scratch
            .for_each_dynamic(&pool, 0, 4, |_tid, slot, _range| {
                slot[0] += 999_999;
            })
            .unwrap();

        let parallel_sum: u64 = scratch.iter().flat_map(|arr| arr.iter()).sum();
        let expected_sum: u64 = data.iter().sum();
        assert_eq!(parallel_sum, expected_sum);
    }

    // Test #46
    #[test]
    fn per_thread_scratch_zst_parallel_mutation_under_miri() {
        use core::sync::atomic::{AtomicUsize, Ordering};

        let pool = ThreadPool::new(4).unwrap();
        let mut scratch = PerThreadScratch::<()>::try_new_default(4).unwrap();
        let visits = AtomicUsize::new(0);
        let covered = AtomicUsize::new(0);

        scratch
            .for_each_thread(&pool, |_tid, unit| {
                *unit = ();
                visits.fetch_add(1, Ordering::Relaxed);
            })
            .unwrap();
        assert_eq!(visits.load(Ordering::Relaxed), 4);

        scratch
            .for_each_dynamic(&pool, 25, 3, |_tid, unit, range| {
                *unit = ();
                covered.fetch_add(range.len(), Ordering::Relaxed);
            })
            .unwrap();
        assert_eq!(covered.load(Ordering::Relaxed), 25);
    }

    // Test #47
    #[test]
    fn per_thread_scratch_rejects_pool_larger_than_scratch_slots() {
        let pool = ThreadPool::new(4).unwrap();
        let mut scratch = PerThreadScratch::<u64>::try_new_default(2).unwrap();

        assert!(matches!(
            scratch.for_each_thread(&pool, |_tid, slot| *slot += 1),
            Err(ArborError::ShapeMismatch {
                context: "PerThreadScratch",
                expected: 4,
                actual: 2,
            })
        ));
        assert!(matches!(
            scratch.for_each_dynamic(&pool, 16, 4, |_tid, slot, _r| *slot += 1),
            Err(ArborError::ShapeMismatch {
                context: "PerThreadScratch",
                expected: 4,
                actual: 2,
            })
        ));
    }

    // Test #48
    #[test]
    fn training_scratch_arena_end_to_end_simulated_leaf_split_cycle() {
        const NUM_ROWS: usize = 32;
        const NUM_FEATURES: usize = 4;
        const BINS_PER_FEATURE: usize = 8;
        const TOTAL_BINS: usize = NUM_FEATURES * BINS_PER_FEATURE;

        #[derive(Debug)]
        struct LocalWorkspace {
            local_hist: AlignedVec<HistBin, 64>,
            best_feature: usize,
            best_gain: f64,
        }

        let pool = ThreadPool::new(4).unwrap();
        let spec = ArenaSpec {
            num_rows: NUM_ROWS,
            hist_slots: 4,
            bins_per_slot: TOTAL_BINS,
            num_threads: pool.num_threads(),
        };
        let mut arena = TrainingScratchArena::try_new_with_scratch(spec, |_| LocalWorkspace {
            local_hist: AlignedVec::try_zeroed(TOTAL_BINS).unwrap(),
            best_feature: usize::MAX,
            best_gain: f64::NEG_INFINITY,
        })
        .unwrap();

        // Synthetic quantized bin matrix (row-major [row * NUM_FEATURES + feat]) and gradients.
        let bins: Vec<u8> = (0..NUM_ROWS * NUM_FEATURES)
            .map(|i| ((i * 5 + 3) % BINS_PER_FEATURE) as u8)
            .collect();
        let source_grads: Vec<GradHess> = (0..NUM_ROWS)
            .map(|r| GradHess::new((r as f32) * 0.25 - 4.0, 1.0 + (r % 3) as f32 * 0.5))
            .collect();

        arena.reset_for_tree();
        arena.histograms.zero_all();

        // 1. Gather ordered leaf gradients into 64B-aligned OrderedGradBuf.
        let ordered = arena
            .ordered_grads
            .gather_from_indices(&source_grads, arena.indices.active())
            .unwrap();
        assert_eq!(ordered.len(), NUM_ROWS);

        // 2. Parallel row-wise local histogram accumulation into 128B-padded PerThreadScratch.
        let ordered_slice = arena.ordered_grads.as_slice();
        arena
            .thread_scratch
            .for_each_dynamic(&pool, NUM_ROWS, 4, |_tid, ws, row_range| {
                for r in row_range {
                    let gh = ordered_slice[r];
                    for f in 0..NUM_FEATURES {
                        let bin = bins[r * NUM_FEATURES + f] as usize;
                        ws.local_hist[f * BINS_PER_FEATURE + bin].accumulate(gh);
                    }
                }
            })
            .unwrap();

        // Deterministically reduce per-thread histograms into root slot 0.
        {
            let root = arena.histograms.get_slot_mut(0).unwrap();
            for ws in arena.thread_scratch.iter() {
                for (dst, &src) in root.iter_mut().zip(ws.local_hist.iter()) {
                    dst.add_assign(src);
                }
            }
        }

        // 3. Partition rows into smaller left child (r % 3 == 0) and larger right child.
        let left_count = {
            let (active, scratch) = arena.indices.active_and_scratch_mut();
            let mut left_pos = 0usize;
            let mut right_pos = active.len();
            for &row_id in active {
                if row_id.is_multiple_of(3) {
                    scratch[left_pos] = row_id;
                    left_pos += 1;
                } else {
                    right_pos -= 1;
                    scratch[right_pos] = row_id;
                }
            }
            assert_eq!(left_pos, right_pos);
            left_pos
        };
        arena.indices.swap();

        // 4. Build smaller left-child histogram directly in slot 1.
        let left_indices = &arena.indices.active()[..left_count];
        let left_grads = arena
            .ordered_grads
            .gather_from_indices(&source_grads, left_indices)
            .unwrap();
        {
            let left_slot = arena.histograms.get_slot_mut(1).unwrap();
            for (&row_id, &gh) in left_indices.iter().zip(left_grads.iter()) {
                let r = row_id as usize;
                for f in 0..NUM_FEATURES {
                    let bin = bins[r * NUM_FEATURES + f] as usize;
                    left_slot[f * BINS_PER_FEATURE + bin].accumulate(gh);
                }
            }
        }

        // 5. Subtract `right (slot 2) = root (slot 0) - left (slot 1)` and verify against
        // direct recomputation + in-place `get_two_slots_mut` subtraction on slot 3.
        {
            let (root, left, right) = arena
                .histograms
                .get_three_slots_for_subtract(0, 1, 2)
                .unwrap();
            for i in 0..TOTAL_BINS {
                right[i] = HistBin::subtract(root[i], left[i]);
            }
        }
        {
            let root_copy = arena.histograms.get_slot(0).unwrap().to_vec();
            arena
                .histograms
                .get_slot_mut(3)
                .unwrap()
                .copy_from_slice(&root_copy);
            let (slot3, left) = arena.histograms.get_two_slots_mut(3, 1).unwrap();
            for i in 0..TOTAL_BINS {
                slot3[i] = HistBin::subtract(slot3[i], left[i]);
            }
        }

        let mut expected_right = vec![HistBin::zero(); TOTAL_BINS];
        for &row_id in &arena.indices.active()[left_count..] {
            let r = row_id as usize;
            let gh = source_grads[r];
            for f in 0..NUM_FEATURES {
                let bin = bins[r * NUM_FEATURES + f] as usize;
                expected_right[f * BINS_PER_FEATURE + bin].accumulate(gh);
            }
        }
        for (i, expected) in expected_right.iter().enumerate() {
            let got = arena.histograms.get_slot(2).unwrap()[i];
            let got_inplace = arena.histograms.get_slot(3).unwrap()[i];
            assert!((got.sum_grad - expected.sum_grad).abs() < 1e-12);
            assert!((got.sum_hess - expected.sum_hess).abs() < 1e-12);
            assert_eq!(got, got_inplace);
        }

        // 6. Parallel best-split scan across features using PerThreadScratch.
        let right_hist = arena.histograms.get_slot(2).unwrap();
        arena
            .thread_scratch
            .for_each_dynamic(&pool, NUM_FEATURES, 1, |_tid, ws, feat_range| {
                for f in feat_range {
                    let f_slice = &right_hist[f * BINS_PER_FEATURE..(f + 1) * BINS_PER_FEATURE];
                    let total_g: f64 = f_slice.iter().map(|b| b.sum_grad).sum();
                    let total_h: f64 = f_slice.iter().map(|b| b.sum_hess).sum();
                    let gain = (total_g * total_g) / (total_h + 1.0);
                    if gain > ws.best_gain {
                        ws.best_gain = gain;
                        ws.best_feature = f;
                    }
                }
            })
            .unwrap();

        let best = arena
            .thread_scratch
            .iter()
            .filter(|ws| ws.best_feature != usize::MAX)
            .max_by(|a, b| a.best_gain.total_cmp(&b.best_gain))
            .unwrap();
        assert!(best.best_feature < NUM_FEATURES);
        assert!(best.best_gain >= 0.0);
    }

    // Test #49
    #[test]
    fn training_scratch_arena_rejects_invalid_spec_fields() {
        let valid = ArenaSpec {
            num_rows: 16,
            hist_slots: 4,
            bins_per_slot: 32,
            num_threads: 2,
        };
        let arena = TrainingScratchArena::try_new(valid).unwrap();
        assert_eq!(arena.indices.len(), 16);
        assert_eq!(arena.histograms.num_slots(), 4);
        assert_eq!(arena.histograms.bins_per_slot(), 32);
        assert_eq!(arena.ordered_grads.len(), 16);
        assert_eq!(arena.thread_scratch.num_threads(), 2);

        assert!(matches!(
            TrainingScratchArena::try_new(ArenaSpec {
                num_rows: 0,
                ..valid
            }),
            Err(ArborError::InvalidConfig {
                field: "num_rows",
                ..
            })
        ));
        assert!(matches!(
            TrainingScratchArena::try_new(ArenaSpec {
                hist_slots: 0,
                ..valid
            }),
            Err(ArborError::InvalidConfig {
                field: "hist_slots",
                ..
            })
        ));
        assert!(matches!(
            TrainingScratchArena::try_new(ArenaSpec {
                bins_per_slot: 0,
                ..valid
            }),
            Err(ArborError::InvalidConfig {
                field: "bins_per_slot",
                ..
            })
        ));
        assert!(matches!(
            TrainingScratchArena::try_new(ArenaSpec {
                num_threads: 0,
                ..valid
            }),
            Err(ArborError::InvalidConfig {
                field: "num_threads",
                ..
            })
        ));
        assert!(matches!(
            TrainingScratchArena::try_new(ArenaSpec {
                num_threads: MAX_POOL_THREADS + 1,
                ..valid
            }),
            Err(ArborError::InvalidConfig {
                field: "num_threads",
                ..
            })
        ));
    }

    // Test #50
    #[test]
    fn arena_and_pool_send_sync_static_assertions() {
        fn assert_send_sync<T: Send + Sync>() {}

        assert_send_sync::<ThreadPool>();
        assert_send_sync::<AlignedVec<HistBin, 64>>();
        assert_send_sync::<AlignedVec<GradHess, 64>>();
        assert_send_sync::<AlignedVec<CachePadded<u64>, 128>>();
        assert_send_sync::<HistogramPool>();
        assert_send_sync::<DoubleIndexBuf>();
        assert_send_sync::<OrderedGradBuf>();
        assert_send_sync::<PerThreadScratch<u64>>();
        assert_send_sync::<TrainingScratchArena<u64>>();
        assert_send_sync::<TrainingScratchArena<()>>();
    }

    // M3-T01
    #[test]
    fn histogram_pool_dual_plane_alignment_disjoint_borrows_and_zeroing() {
        for bins_per_slot in [1usize, 7, 16, 255, 257] {
            let pool = HistogramPool::try_new(5, bins_per_slot).unwrap();
            assert!(pool.slot_stride().is_multiple_of(4));
            assert!(pool.count_slot_stride().is_multiple_of(16));
            assert!(pool.count_slot_stride() >= bins_per_slot);
            assert!(pool.count_slot_stride() < bins_per_slot + 16);

            for s in 0..5 {
                let (bins, counts) = pool.get_slot_and_counts(s).unwrap();
                assert_eq!(bins.len(), bins_per_slot);
                assert_eq!(counts.len(), bins_per_slot);
                assert!(
                    bins.as_ptr().addr().is_multiple_of(64),
                    "bins slot {s} for bins_per_slot={bins_per_slot} not 64B-aligned"
                );
                assert!(
                    counts.as_ptr().addr().is_multiple_of(64),
                    "counts slot {s} for bins_per_slot={bins_per_slot} not 64B-aligned"
                );
                assert_eq!(pool.get_counts(s).unwrap(), counts);
            }
        }

        let mut pool = HistogramPool::try_new(5, 7).unwrap();
        {
            let ((b0, c0), (b3, c3)) = pool.get_two_slots_and_counts_mut(0, 3).unwrap();
            b0[2] = HistBin {
                sum_grad: 4.5,
                sum_hess: 9.0,
            };
            c0[2] = 11;
            b3[6] = HistBin {
                sum_grad: -1.5,
                sum_hess: 3.0,
            };
            c3[6] = 7;
        }
        {
            let ((b3, c3), (b1, c1)) = pool.get_two_slots_and_counts_mut(3, 1).unwrap();
            assert_eq!(c3[6], 7);
            b1[0] = HistBin {
                sum_grad: 2.0,
                sum_hess: 5.0,
            };
            c1[0] = 4;
            b3[0] = HistBin {
                sum_grad: 6.0,
                sum_hess: 10.0,
            };
            c3[0] = 9;
        }

        // Verify all 6 distinct orderings for get_three_slots_and_counts_for_subtract.
        for (parent, sibling, dst) in [
            (0, 1, 2),
            (0, 2, 1),
            (1, 0, 2),
            (1, 2, 0),
            (2, 0, 1),
            (2, 1, 0),
        ] {
            pool.zero_all();
            {
                let (pb, pc) = pool.get_slot_and_counts_mut(parent).unwrap();
                for i in 0..7 {
                    pb[i] = HistBin {
                        sum_grad: 100.0 + i as f64,
                        sum_hess: 50.0 + (i as f64) * 2.0,
                    };
                    pc[i] = 20 + i as u32;
                }
            }
            {
                let (sb, sc) = pool.get_slot_and_counts_mut(sibling).unwrap();
                for i in 0..7 {
                    sb[i] = HistBin {
                        sum_grad: 40.0,
                        sum_hess: 15.0,
                    };
                    sc[i] = 8;
                }
            }
            {
                let ((pb, pc), (sb, sc), (db, dc)) = pool
                    .get_three_slots_and_counts_for_subtract(parent, sibling, dst)
                    .unwrap();
                for i in 0..7 {
                    db[i] = HistBin::subtract(pb[i], sb[i]);
                    dc[i] = pc[i] - sc[i];
                }
            }
            let (db, dc) = pool.get_slot_and_counts(dst).unwrap();
            for i in 0..7 {
                assert_eq!(db[i].sum_grad, 60.0 + i as f64);
                assert_eq!(db[i].sum_hess, 35.0 + (i as f64) * 2.0);
                assert_eq!(dc[i], 12 + i as u32);
            }
        }

        // Aliasing and out-of-bounds rejection.
        assert!(matches!(
            pool.get_counts(5),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            pool.get_counts_mut(5),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            pool.get_slot_and_counts(5),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            pool.get_slot_and_counts_mut(5),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            pool.get_two_slots_and_counts_mut(2, 2),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            pool.get_two_slots_and_counts_mut(5, 0),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            pool.get_three_slots_and_counts_for_subtract(1, 1, 2),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            pool.get_three_slots_and_counts_for_subtract(1, 2, 1),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            pool.get_three_slots_and_counts_for_subtract(0, 1, 5),
            Err(ArborError::InvalidData { .. })
        ));

        // zero_slot clears both planes of target slot only; zero_all clears all slots in both planes.
        for s in 0..5 {
            let (b, c) = pool.get_slot_and_counts_mut(s).unwrap();
            b[0] = HistBin {
                sum_grad: (s + 1) as f64,
                sum_hess: (s + 10) as f64,
            };
            c[0] = (s + 1) as u32;
        }
        pool.zero_slot(2).unwrap();
        assert!(
            pool.get_slot(2)
                .unwrap()
                .iter()
                .all(|&b| b == HistBin::zero())
        );
        assert!(pool.get_counts(2).unwrap().iter().all(|&c| c == 0));
        assert_eq!(pool.get_slot(1).unwrap()[0].sum_grad, 2.0);
        assert_eq!(pool.get_counts(1).unwrap()[0], 2);
        assert_eq!(pool.get_counts(3).unwrap()[0], 4);

        pool.zero_all();
        for s in 0..5 {
            let (b, c) = pool.get_slot_and_counts(s).unwrap();
            assert!(b.iter().all(|&x| x == HistBin::zero()));
            assert!(c.iter().all(|&x| x == 0));
        }
    }

    #[test]
    fn arena_precision_zero_double_alloc_and_estimated_bytes() {
        let spec = ArenaSpec {
            num_rows: 128,
            hist_slots: 4,
            bins_per_slot: 37,
            num_threads: 2,
        };

        let arena_f32 =
            TrainingScratchArena::try_new_with_precision(spec, GradHessPrecision::F32, |_| ())
                .unwrap();
        assert_eq!(arena_f32.ordered_grads.len(), 128);
        assert!(!arena_f32.ordered_grads.is_empty());
        assert!(arena_f32.ordered_grads_f64.is_empty());
        assert_eq!(arena_f32.ordered_grads_f64.as_slice().len(), 0);

        let mut arena_f64 =
            TrainingScratchArena::try_new_with_precision(spec, GradHessPrecision::F64, |_| ())
                .unwrap();
        assert!(arena_f64.ordered_grads.is_empty());
        assert_eq!(arena_f64.ordered_grads.as_slice().len(), 0);
        assert_eq!(arena_f64.ordered_grads_f64.len(), 128);
        assert!(
            arena_f64
                .ordered_grads_f64
                .as_slice()
                .as_ptr()
                .addr()
                .is_multiple_of(64)
        );

        let src: Vec<GradHessF64> = (0..128)
            .map(|i| GradHessF64::new(1e-50 * (i as f64 + 1.0), 1e12 + i as f64))
            .collect();
        let idxs = [127u32, 0, 64, 15];
        let gathered = arena_f64
            .ordered_grads_f64
            .gather_from_indices(&src, &idxs)
            .unwrap();
        assert_eq!(gathered.len(), 4);
        assert_eq!(gathered[0], src[127]);
        assert_eq!(gathered[1], src[0]);
        assert_eq!(gathered[2], src[64]);
        assert_eq!(gathered[3], src[15]);

        // #15a estimators: exact stride formulas & exact +8 * N delta for F64 vs F32.
        let hp_bytes = HistogramPool::estimated_bytes(4, 37).unwrap();
        // slot_stride = ceil(37/4)*4 = 40 -> 40*16 = 640 B; count_stride = ceil(37/16)*16 = 48 -> 48*4 = 192 B
        assert_eq!(hp_bytes, 4 * (40 * 16 + 48 * 4));
        assert!(HistogramPool::estimated_bytes(0, 37).is_err());
        assert!(HistogramPool::estimated_bytes(4, 0).is_err());

        let est_f32 = spec.estimated_bytes().unwrap();
        assert_eq!(
            est_f32,
            spec.estimated_bytes_for_precision(GradHessPrecision::F32)
                .unwrap()
        );
        let est_f64 = spec
            .estimated_bytes_for_precision(GradHessPrecision::F64)
            .unwrap();
        assert_eq!(est_f64 - est_f32, 8 * spec.num_rows);
    }
}
