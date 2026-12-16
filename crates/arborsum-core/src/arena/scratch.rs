//! Pre-allocated 64-byte aligned histogram, sample-index, and gradient scratch workspaces.

#![deny(unsafe_code)]

use core::ops::Range;

use crate::arena::aligned_vec::AlignedVec;
use crate::error::{ArborError, Result};
use crate::types::{GradHess, HistBin};

/// Number of 16-byte [`HistBin`] entries per 64-byte cache line.
const HIST_BINS_PER_CACHE_LINE: usize = 64 / core::mem::size_of::<HistBin>();

const _: () = {
    assert!(core::mem::size_of::<HistBin>() == 16);
    assert!(HIST_BINS_PER_CACHE_LINE == 4);
};

/// Contiguous 64-byte aligned pool of fixed-width histogram slots.
///
/// Each slot's physical stride is rounded up to a multiple of 4 [`HistBin`]s (64 bytes),
/// guaranteeing every slot begins on an exact 64-byte cache-line boundary to prevent
/// cross-slot false sharing.
#[derive(Clone, Debug)]
pub struct HistogramPool {
    buf: AlignedVec<HistBin, 64>,
    num_slots: usize,
    bins_per_slot: usize,
    slot_stride: usize,
}

impl HistogramPool {
    /// Allocates a zero-initialized pool with `num_slots` slots and `bins_per_slot` logical
    /// [`HistBin`]s per slot.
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

        let total_bins =
            num_slots
                .checked_mul(slot_stride)
                .ok_or_else(|| ArborError::InvalidConfig {
                    field: "num_slots",
                    reason: format!(
                        "{num_slots} slots with stride {slot_stride} overflows total bin count"
                    ),
                })?;

        let buf = AlignedVec::<HistBin, 64>::try_zeroed(total_bins)?;
        Ok(Self {
            buf,
            num_slots,
            bins_per_slot,
            slot_stride,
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

    /// Zeroes all slots in-place without reallocating.
    #[inline]
    pub fn zero_all(&mut self) {
        self.buf.zero_fill();
    }

    /// Zeroes a single slot (including its alignment padding tail) in-place.
    pub fn zero_slot(&mut self, slot: usize) -> Result<()> {
        self.check_slot_bounds(slot)?;
        let start = slot * self.slot_stride;
        self.buf.as_mut_slice()[start..start + self.slot_stride].fill(HistBin::zero());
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

        let stride = self.slot_stride;
        let bins = self.bins_per_slot;
        if slot_a < slot_b {
            let (left, right) = self.buf.as_mut_slice().split_at_mut(slot_b * stride);
            let start_a = slot_a * stride;
            Ok((&mut left[start_a..start_a + bins], &mut right[..bins]))
        } else {
            let (left, right) = self.buf.as_mut_slice().split_at_mut(slot_a * stride);
            let start_b = slot_b * stride;
            Ok((&mut right[..bins], &mut left[start_b..start_b + bins]))
        }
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

        let stride = self.slot_stride;
        let bins = self.bins_per_slot;
        let (before_dst, from_dst) = self.buf.as_mut_slice().split_at_mut(dst * stride);
        let (dst_region, after_dst) = from_dst.split_at_mut(stride);

        let before: &[HistBin] = before_dst;
        let after: &[HistBin] = after_dst;
        let pick = |idx: usize| -> &[HistBin] {
            if idx < dst {
                let start = idx * stride;
                &before[start..start + bins]
            } else {
                let start = (idx - dst - 1) * stride;
                &after[start..start + bins]
            }
        };

        Ok((pick(parent), pick(sibling), &mut dst_region[..bins]))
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

/// 64-byte aligned contiguous buffer for gathered leaf `(grad, hess)` pairs.
#[derive(Clone, Debug)]
pub struct OrderedGradBuf {
    buf: AlignedVec<GradHess, 64>,
}

impl OrderedGradBuf {
    /// Allocates a zero-initialized 64-byte aligned buffer of `num_rows` [`GradHess`] entries.
    ///
    /// Rejects `num_rows == 0` with [`ArborError::InvalidConfig`].
    pub fn try_new(num_rows: usize) -> Result<Self> {
        if num_rows == 0 {
            return Err(ArborError::InvalidConfig {
                field: "num_rows",
                reason: "must be >= 1".to_string(),
            });
        }
        let buf = AlignedVec::<GradHess, 64>::try_zeroed(num_rows)?;
        Ok(Self { buf })
    }

    /// Maximum number of gathered gradients the buffer can store.
    #[inline]
    pub fn len(&self) -> usize {
        self.buf.len()
    }

    /// Returns `true` if the buffer has zero capacity (always `false` after construction).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    /// Shared view of the underlying 64-byte aligned gradient buffer.
    #[inline]
    pub fn as_slice(&self) -> &[GradHess] {
        self.buf.as_slice()
    }

    /// Mutable view of the underlying 64-byte aligned gradient buffer.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [GradHess] {
        self.buf.as_mut_slice()
    }

    /// Gathers `source[idx]` for each `idx` in `indices` into the prefix `0..indices.len()`
    /// with zero heap allocations.
    ///
    /// Returns [`ArborError::ShapeMismatch`] if `indices.len() > self.len()`, or
    /// [`ArborError::InvalidData`] if any index exceeds `source.len()`.
    pub fn gather_from_indices(
        &mut self,
        source: &[GradHess],
        indices: &[u32],
    ) -> Result<&[GradHess]> {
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
            assert_eq!(pool.slot_stride() % 4, 0);
            assert!(pool.slot_stride() >= bins_per_slot);
            assert!(pool.slot_stride() < bins_per_slot + 4);

            for s in 0..5 {
                let slot = pool.get_slot(s).unwrap();
                assert_eq!(slot.len(), bins_per_slot);
                assert_eq!(
                    (slot.as_ptr() as usize) % 64,
                    0,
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
        assert_eq!((buf.active().as_ptr() as usize) % 64, 0);
        assert_eq!((buf.scratch().as_ptr() as usize) % 64, 0);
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
        assert_eq!((buf.as_slice().as_ptr() as usize) % 64, 0);

        let source: Vec<GradHess> = (0..10)
            .map(|i| GradHess::new(i as f32 * -0.5, (i + 1) as f32))
            .collect();

        let gathered = buf.gather_from_indices(&source, &[7, 2, 9, 0, 4]).unwrap();
        assert_eq!((gathered.as_ptr() as usize) % 64, 0);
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
}
