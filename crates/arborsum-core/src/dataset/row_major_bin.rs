//! 64-byte aligned row-major multi-value bin table (`RowMajorMultiValBin`) for row-parallel
//! single-pass histogram construction.
//!
//! This module is 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks, zero non-test
//! `.unwrap()`/`.expect()`, zero heap allocations inside [`RowMajorMultiValBin::build_block_contiguous`]
//! and [`RowMajorMultiValBin::build_block_indexed`]).
//!
//! # Key Design Properties
//! - **Decoupled input sources ([`RowMajorGroupSource`])**: Accepts unbundled `DenseU4`,
//!   `DenseU8`, `DenseU16`, `SparseU8`, `SparseU16`, and EFB-bundled `DenseU8`/`DenseU16`/
//!   `SparseU8`/`SparseU16` columns directly.
//! - **Four compact 64-byte aligned layouts ([`RowMajorStorage`])**:
//!   - [`RowMajorStorage::DenseU8`] / [`RowMajorStorage::DenseU16`] when `overall_omitted_rate < sparse_threshold`
//!     (pure branch-free 4x-column-unrolled streaming scatter when `!has_any_omitted_feature`).
//!   - [`RowMajorStorage::SparseU16`] / [`RowMajorStorage::SparseU32`] CSR with pre-offset global
//!     `slot_bin = slot_offset + local_bin` entries for a 2-line inner scatter loop when
//!     `overall_omitted_rate >= sparse_threshold`.
//! - **Zero-copy `colsample_bytree` filtering**: Filters groups via `active_groups` and 16-bin
//!   `LeafHistLayout` chunks via `active_chunk_mask` without ever copying the row-major matrix.
//! - **`0`-ULP parity with column-wise deterministic blocks**: Unbundled dense sources never omit
//!   `most_freq_bin`, while sparse and EFB-bundled sources omit `most_freq_bin` / `0` and
//!   reconstruct `most_freq_bin` via the identical ascending-bin subtraction and 3-trigger M3
//!   cancellation fallback (`check_bin_cancellation`).

#![deny(unsafe_code)]

use core::ops::Range;
use std::sync::Mutex;

use crate::arena::{AlignedVec, Zeroable};
use crate::error::{ArborError, Result};
use crate::kernels::histogram::reconstruct_most_freq_bin_from_hist;
use crate::parallel::{CacheLineAligned, ThreadPool};
use crate::types::{GradHess, GradHessF64, GradSample, HistBin};

/// 16-bin cache-line isolation stride matching `LeafHistLayout`.
const FEATURE_BIN_STRIDE: usize = 16;

/// Maximum number of bins representable in 4-bit nibble storage (`0..=15`).
const MAX_U4_BINS: u16 = 16;

/// Maximum number of bins representable in 8-bit storage (`0..=255`).
const MAX_U8_BINS: u16 = 256;

/// Minimum cell count before parallelizing source validation across [`ThreadPool`].
#[cfg(not(miri))]
const PARALLEL_VALIDATE_CELLS: usize = 8_192;

/// Reduced parallel validation threshold under Miri so multi-thread paths run briskly.
#[cfg(miri)]
const PARALLEL_VALIDATE_CELLS: usize = 32;

/// Minimum rows per horizontal worker strip during parallel construction.
#[cfg(not(miri))]
const PARALLEL_STRIP_MIN_ROWS: usize = 4_096;

/// Reduced horizontal strip threshold under Miri so multi-thread construction is exercised cleanly.
#[cfg(miri)]
const PARALLEL_STRIP_MIN_ROWS: usize = 4;

/// Maximum tile height for L2-resident transpose / CSR scatter.
#[cfg(not(miri))]
const MAX_CONSTRUCT_TILE_ROWS: usize = 4_096;

/// Reduced tile height under Miri to exercise multi-tile logic cleanly with small allocations.
#[cfg(miri)]
const MAX_CONSTRUCT_TILE_ROWS: usize = 16;

/// Target L2 tile footprint in bytes for dense transpose (`64 KiB`).
#[cfg(not(miri))]
const TARGET_DENSE_TILE_BYTES: usize = 65_536;

/// Maximum stack-allocated 16-bin chunk mask words (`64 * 64 = 4,096` chunks = `65,536` bins = `512 B`).
const STACK_MASK_WORDS: usize = 64;

/// Sub-feature slot mapping for an EFB-bundled group inside [`RowMajorGroupSource`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowMajorSubFeatureSpec {
    /// Zero-based logical feature index in the parent dataset.
    pub feature: u32,
    /// Starting 16-bin-aligned bin offset inside `LeafHistLayout`.
    pub slot_offset: usize,
    /// Inclusive starting encoded bin offset inside the bundle (`>= 1`).
    pub bin_offset: u16,
    /// Logical bin count of this sub-feature (`>= 2`).
    pub num_bins: u16,
    /// Logical `most_freq_bin` omitted by bundle bin `0` and other sub-features' ranges.
    pub most_freq_bin: u16,
}

/// Borrowed column/bundle descriptor for constructing [`RowMajorMultiValBin`].
#[derive(Clone, Copy, Debug)]
pub enum RowMajorGroupSource<'a> {
    /// Unbundled 4-bit nibble-packed dense column (`0.5` bytes/row, never omits `most_freq_bin`).
    DenseU4 {
        /// Logical number of rows (`packed_bins.len() == num_rows.div_ceil(2)`).
        num_rows: usize,
        /// Nibble-packed bin values (even row in low nibble, odd row in high nibble; odd tail high nibble `0`).
        packed_bins: &'a [u8],
        /// Logical bin count (`1..=16`).
        num_bins: u16,
        /// 16-bin-aligned starting bin offset inside `LeafHistLayout`.
        slot_offset: usize,
    },
    /// 8-bit dense column (`FeatureColumn::DenseU8` when `bundled_subs == None`, or
    /// `BundledColumn::DenseU8` when `bundled_subs == Some(subs)`).
    DenseU8 {
        /// Canonical bin indices (`len == num_rows`).
        bins: &'a [u8],
        /// Total bin count (`1..=256`).
        num_bins: u16,
        /// `None` for unbundled `FeatureColumn::DenseU8` (all bins emitted, zero subtraction!);
        /// `Some(subs)` for `BundledColumn::DenseU8` (bin `0` omitted -> per-sub `most_freq_bin` reconstructed).
        bundled_subs: Option<&'a [RowMajorSubFeatureSpec]>,
        /// 16-bin-aligned starting bin offset inside `LeafHistLayout` (used when `bundled_subs == None`).
        slot_offset: usize,
    },
    /// 16-bit dense column (`FeatureColumn::DenseU16` when `bundled_subs == None`, or
    /// `BundledColumn::DenseU16` when `bundled_subs == Some(subs)`).
    DenseU16 {
        /// Canonical bin indices (`len == num_rows`).
        bins: &'a [u16],
        /// Total bin count (`1..=65_535`).
        num_bins: u16,
        /// `None` for unbundled `FeatureColumn::DenseU16` (all bins emitted, zero subtraction!);
        /// `Some(subs)` for `BundledColumn::DenseU16` (bin `0` omitted -> per-sub `most_freq_bin` reconstructed).
        bundled_subs: Option<&'a [RowMajorSubFeatureSpec]>,
        /// 16-bin-aligned starting bin offset inside `LeafHistLayout` (used when `bundled_subs == None`).
        slot_offset: usize,
    },
    /// 8-bit sparse column (`FeatureColumn::SparseU8` when `unbundled == Some`, or
    /// `BundledColumn::SparseU8` when `bundled_subs == Some`).
    SparseU8 {
        /// Logical number of rows.
        num_rows: usize,
        /// Strictly ascending row indices of non-omitted entries.
        row_indices: &'a [u32],
        /// Non-omitted bin values aligned 1:1 with `row_indices`.
        bins: &'a [u8],
        /// Total bin count (`1..=256`).
        num_bins: u16,
        /// `Some((most_freq_bin, slot_offset))` for unbundled `SparseU8`, or `None` when `bundled_subs` is `Some`.
        unbundled: Option<(u8, usize)>,
        /// `Some(subs)` for bundled `SparseU8`, or `None` when `unbundled` is `Some`.
        bundled_subs: Option<&'a [RowMajorSubFeatureSpec]>,
    },
    /// 16-bit sparse column (`FeatureColumn::SparseU16` when `unbundled == Some`, or
    /// `BundledColumn::SparseU16` when `bundled_subs == Some`).
    SparseU16 {
        /// Logical number of rows.
        num_rows: usize,
        /// Strictly ascending row indices of non-omitted entries.
        row_indices: &'a [u32],
        /// Non-omitted bin values aligned 1:1 with `row_indices`.
        bins: &'a [u16],
        /// Total bin count (`1..=65_535`).
        num_bins: u16,
        /// `Some((most_freq_bin, slot_offset))` for unbundled `SparseU16`, or `None` when `bundled_subs` is `Some`.
        unbundled: Option<(u16, usize)>,
        /// `Some(subs)` for bundled `SparseU16`, or `None` when `unbundled` is `Some`.
        bundled_subs: Option<&'a [RowMajorSubFeatureSpec]>,
    },
}

/// Underlying 64-byte-aligned row-major bin table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RowMajorStorage {
    /// Fixed-stride `n_rows * n_groups` `u8` local/encoded bins (`max_group_bins <= 256` and
    /// `overall_omitted_rate < sparse_threshold`).
    DenseU8 {
        /// Row-major `data[row * n_groups + group]` bin values.
        data: AlignedVec<u8, 64>,
        /// Number of execution groups per row.
        n_groups: usize,
    },
    /// Fixed-stride `n_rows * n_groups` `u16` local/encoded bins (`max_group_bins > 256` and
    /// `overall_omitted_rate < sparse_threshold`).
    DenseU16 {
        /// Row-major `data[row * n_groups + group]` bin values.
        data: AlignedVec<u16, 64>,
        /// Number of execution groups per row.
        n_groups: usize,
    },
    /// CSR row-major pre-offset global `slot_bin: u16` entries (`total_padded_bins <= 65_535`,
    /// `nnz <= u32::MAX as usize`, and `overall_omitted_rate >= sparse_threshold`).
    SparseU16 {
        /// Row prefix offsets of length `num_rows + 1`.
        row_ptr: AlignedVec<u32, 64>,
        /// Strictly ascending per-row global `slot_offset + local_bin` entries.
        entries: AlignedVec<u16, 64>,
    },
    /// CSR row-major pre-offset global `slot_bin: u32` entries (`total_padded_bins > 65_535` or
    /// `nnz > u32::MAX as usize`, and `overall_omitted_rate >= sparse_threshold`).
    SparseU32 {
        /// Row prefix offsets of length `num_rows + 1`.
        row_ptr: AlignedVec<u64, 64>,
        /// Strictly ascending per-row global `slot_offset + local_bin` entries.
        entries: AlignedVec<u32, 64>,
    },
}

/// Per-group metadata for `DenseU8`/`DenseU16` decoding and active-slot zeroing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GroupKind {
    UnbundledDense {
        slot_offset: usize,
        num_bins: u16,
    },
    UnbundledSparse {
        slot_offset: usize,
        num_bins: u16,
        most_freq_bin: u16,
    },
    Bundled {
        lut_offset: usize,
        sub_start: usize,
        sub_end: usize,
    },
}

/// Compact slot descriptor for a single logical feature inside [`RowMajorMultiValBin`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FeatureSlotDesc {
    group: u32,
    slot_offset: usize,
    num_bins: u16,
}

/// Descriptor for a logical feature whose `most_freq_bin` is omitted and reconstructed after
/// row-major accumulation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct OmittedFeatureDesc {
    group: u32,
    slot_offset: usize,
    num_bins: u16,
    most_freq_bin: u16,
    /// `None` for unbundled `Sparse*`; `Some(bin_offset)` for a bundled sub-feature.
    bundle_bin_offset: Option<u16>,
}

/// Pre-computed CSR filter strategy for zero-allocation `colsample_bytree` masking.
enum SparseFilter<'a> {
    All,
    Mask(&'a [u64]),
    MaskAndGroups {
        mask: Option<&'a [u64]>,
        groups: &'a [u32],
    },
}

/// Private helper trait unifying `u8` and `u16` dense storage elements.
trait DenseStorageElem: Copy + Zeroable + Send + Sync {
    fn from_u8_val(v: u8) -> Self;
    fn from_u16_val(v: u16) -> Self;
    fn to_usize_val(self) -> usize;
}

impl DenseStorageElem for u8 {
    #[inline]
    fn from_u8_val(v: u8) -> Self {
        v
    }
    #[inline]
    fn from_u16_val(v: u16) -> Self {
        v as u8
    }
    #[inline]
    fn to_usize_val(self) -> usize {
        usize::from(self)
    }
}

impl DenseStorageElem for u16 {
    #[inline]
    fn from_u8_val(v: u8) -> Self {
        u16::from(v)
    }
    #[inline]
    fn from_u16_val(v: u16) -> Self {
        v
    }
    #[inline]
    fn to_usize_val(self) -> usize {
        usize::from(self)
    }
}

/// Private helper trait unifying `u32`/`u64` CSR row pointers.
trait CsrPtrElem: Copy + Zeroable + Send + Sync {
    fn from_usize_val(v: usize) -> Self;
    fn to_usize_val(self) -> usize;
    fn add_assign_usize(&mut self, delta: usize);
}

impl CsrPtrElem for u32 {
    #[inline]
    fn from_usize_val(v: usize) -> Self {
        v as u32
    }
    #[inline]
    fn to_usize_val(self) -> usize {
        self as usize
    }
    #[inline]
    fn add_assign_usize(&mut self, delta: usize) {
        *self += delta as u32;
    }
}

impl CsrPtrElem for u64 {
    #[inline]
    fn from_usize_val(v: usize) -> Self {
        v as u64
    }
    #[inline]
    fn to_usize_val(self) -> usize {
        self as usize
    }
    #[inline]
    fn add_assign_usize(&mut self, delta: usize) {
        *self += delta as u64;
    }
}

/// Private helper trait unifying `u16`/`u32` CSR slot-bin entries.
trait CsrEntryElem: Copy + Zeroable + Ord + Send + Sync {
    fn from_usize_val(v: usize) -> Self;
    fn to_usize_val(self) -> usize;
}

impl CsrEntryElem for u16 {
    #[inline]
    fn from_usize_val(v: usize) -> Self {
        v as u16
    }
    #[inline]
    fn to_usize_val(self) -> usize {
        usize::from(self)
    }
}

impl CsrEntryElem for u32 {
    #[inline]
    fn from_usize_val(v: usize) -> Self {
        v as u32
    }
    #[inline]
    fn to_usize_val(self) -> usize {
        self as usize
    }
}

#[cold]
#[inline(never)]
fn oob_row_error(context: &'static str, rid: u32, num_rows: usize) -> ArborError {
    ArborError::InvalidData {
        context,
        reason: format!("sample index {rid} out of bounds for num_rows={num_rows}"),
    }
}

#[inline]
fn is_chunk_active(mask: &[u64], chunk: usize) -> bool {
    ((mask[chunk >> 6] >> (chunk & 63)) & 1) != 0
}

#[inline]
fn set_feature_chunks_in_stack_mask(
    words: &mut [u64; STACK_MASK_WORDS],
    slot_offset: usize,
    num_bins: u16,
    external_mask: Option<&[u64]>,
) {
    let start_chunk = slot_offset / FEATURE_BIN_STRIDE;
    let end_chunk = (slot_offset + usize::from(num_bins)).div_ceil(FEATURE_BIN_STRIDE);
    for chunk in start_chunk..end_chunk {
        if external_mask.is_none_or(|m| is_chunk_active(m, chunk)) {
            words[chunk >> 6] |= 1u64 << (chunk & 63);
        }
    }
}

#[inline]
fn validate_slot_range(
    context: &'static str,
    slot_offset: usize,
    num_bins: u16,
    total_padded_bins: usize,
) -> Result<()> {
    if !slot_offset.is_multiple_of(FEATURE_BIN_STRIDE) {
        return Err(ArborError::InvalidData {
            context,
            reason: format!(
                "slot_offset ({slot_offset}) must be a multiple of {FEATURE_BIN_STRIDE}"
            ),
        });
    }
    let end = slot_offset
        .checked_add(usize::from(num_bins))
        .ok_or_else(|| ArborError::InvalidData {
            context,
            reason: format!("slot_offset ({slot_offset}) + num_bins ({num_bins}) overflows usize"),
        })?;
    if end > total_padded_bins {
        return Err(ArborError::InvalidData {
            context,
            reason: format!(
                "feature slot range {slot_offset}..{end} exceeds total_padded_bins={total_padded_bins}"
            ),
        });
    }
    Ok(())
}

/// Validates and compiles a bundled group's sub-feature descriptors into `bundle_eb_to_slot`.
#[allow(clippy::too_many_arguments)]
fn compile_bundled_group(
    context: &'static str,
    group_idx: usize,
    group_num_bins: u16,
    subs: &[RowMajorSubFeatureSpec],
    total_padded_bins: usize,
    bundle_eb_to_slot: &mut AlignedVec<u32, 64>,
    bundled_sub_slots: &mut Vec<FeatureSlotDesc>,
    features_by_slot: &mut Vec<FeatureSlotDesc>,
    omitted_features: &mut Vec<OmittedFeatureDesc>,
) -> Result<GroupKind> {
    if subs.is_empty() {
        return Err(ArborError::InvalidData {
            context,
            reason: format!("group {group_idx} bundled_subs must be non-empty"),
        });
    }
    if group_num_bins < 2 {
        return Err(ArborError::InvalidData {
            context,
            reason: format!(
                "group {group_idx} bundled num_bins must be >= 2, got {group_num_bins}"
            ),
        });
    }

    let nb = usize::from(group_num_bins);
    let lut_offset = bundle_eb_to_slot.len();
    bundle_eb_to_slot.try_reserve(nb)?;
    for _ in 0..nb {
        bundle_eb_to_slot.try_push(u32::MAX)?;
    }

    let sub_start = bundled_sub_slots.len();
    let mut covered_bins = 1usize; // encoded bin 0 is omitted

    for (sub_i, &sub) in subs.iter().enumerate() {
        if sub.num_bins < 2 {
            return Err(ArborError::InvalidData {
                context,
                reason: format!(
                    "group {group_idx} sub-feature {sub_i} (feature {}) num_bins must be >= 2, got {}",
                    sub.feature, sub.num_bins
                ),
            });
        }
        if sub.most_freq_bin >= sub.num_bins {
            return Err(ArborError::InvalidData {
                context,
                reason: format!(
                    "group {group_idx} sub-feature {sub_i} (feature {}) most_freq_bin ({}) >= num_bins ({})",
                    sub.feature, sub.most_freq_bin, sub.num_bins
                ),
            });
        }
        if sub.bin_offset == 0 {
            return Err(ArborError::InvalidData {
                context,
                reason: format!(
                    "group {group_idx} sub-feature {sub_i} (feature {}) bin_offset must be >= 1, got 0",
                    sub.feature
                ),
            });
        }
        validate_slot_range(context, sub.slot_offset, sub.num_bins, total_padded_bins)?;

        let span = usize::from(sub.num_bins - 1);
        let eb_start = usize::from(sub.bin_offset);
        let eb_end = eb_start
            .checked_add(span)
            .ok_or_else(|| ArborError::InvalidData {
                context,
                reason: format!("group {group_idx} sub-feature {sub_i} bin_offset + span overflow"),
            })?;
        if eb_end > nb {
            return Err(ArborError::InvalidData {
                context,
                reason: format!(
                    "group {group_idx} sub-feature {sub_i} encoded range {eb_start}..{eb_end} exceeds group num_bins={group_num_bins}"
                ),
            });
        }

        let lut_slice = &mut bundle_eb_to_slot.as_mut_slice()[lut_offset..lut_offset + nb];
        for rel in 0..span {
            let eb = eb_start + rel;
            if lut_slice[eb] != u32::MAX {
                return Err(ArborError::InvalidData {
                    context,
                    reason: format!(
                        "group {group_idx} sub-feature {sub_i} overlaps encoded bin {eb}"
                    ),
                });
            }
            let rel_u16 = rel as u16;
            let local_bin = rel_u16 + u16::from(rel_u16 >= sub.most_freq_bin);
            let global_slot = sub.slot_offset + usize::from(local_bin);
            lut_slice[eb] = global_slot as u32;
        }
        covered_bins += span;

        let slot_desc = FeatureSlotDesc {
            group: group_idx as u32,
            slot_offset: sub.slot_offset,
            num_bins: sub.num_bins,
        };
        bundled_sub_slots.push(slot_desc);
        features_by_slot.push(slot_desc);
        omitted_features.push(OmittedFeatureDesc {
            group: group_idx as u32,
            slot_offset: sub.slot_offset,
            num_bins: sub.num_bins,
            most_freq_bin: sub.most_freq_bin,
            bundle_bin_offset: Some(sub.bin_offset),
        });
    }

    if covered_bins != nb {
        return Err(ArborError::InvalidData {
            context,
            reason: format!(
                "group {group_idx} bundled sub-features cover {covered_bins} encoded bins, expected group num_bins={group_num_bins}"
            ),
        });
    }
    let lut_slice = &bundle_eb_to_slot.as_slice()[lut_offset..lut_offset + nb];
    for (eb, &mapped) in lut_slice.iter().enumerate().skip(1) {
        if mapped == u32::MAX {
            return Err(ArborError::InvalidData {
                context,
                reason: format!("group {group_idx} has unmapped encoded bin {eb}"),
            });
        }
    }

    Ok(GroupKind::Bundled {
        lut_offset,
        sub_start,
        sub_end: bundled_sub_slots.len(),
    })
}

fn validate_sparse_source_entries<B: Copy + Into<u16> + PartialEq + core::fmt::Display>(
    context: &'static str,
    group_idx: usize,
    num_rows: usize,
    row_indices: &[u32],
    bins: &[B],
    num_bins: u16,
    omitted: B,
) -> Result<usize> {
    let label = if core::mem::size_of::<B>() == 1 {
        "SparseU8"
    } else {
        "SparseU16"
    };
    let num_rows_u32 = num_rows as u32;
    let mut prev_row: Option<u32> = None;
    for (entry_idx, (&r, &b)) in row_indices.iter().zip(bins.iter()).enumerate() {
        if r >= num_rows_u32 {
            return Err(ArborError::InvalidData {
                context,
                reason: format!(
                    "group {group_idx} {label} row {r} at entry {entry_idx} out of bounds for num_rows={num_rows}"
                ),
            });
        }
        if let Some(prev) = prev_row
            && r <= prev
        {
            return Err(ArborError::InvalidData {
                context,
                reason: format!(
                    "group {group_idx} {label} row_indices not strictly ascending at entry {entry_idx}: {prev} followed by {r}"
                ),
            });
        }
        if b.into() >= num_bins {
            return Err(ArborError::InvalidData {
                context,
                reason: format!(
                    "group {group_idx} {label} bin {b} at entry {entry_idx} (row {r}) out of bounds for num_bins={num_bins}"
                ),
            });
        }
        if b == omitted {
            return Err(ArborError::InvalidData {
                context,
                reason: format!(
                    "group {group_idx} {label} entry {entry_idx} (row {r}) explicitly stores omitted bin {omitted}"
                ),
            });
        }
        prev_row = Some(r);
    }
    Ok(row_indices.len())
}

/// Validates all bin values and sparse indices of a single [`RowMajorGroupSource`] and returns its
/// exact count of non-omitted entries.
fn validate_and_count_source(
    context: &'static str,
    group_idx: usize,
    num_rows: usize,
    source: &RowMajorGroupSource<'_>,
) -> Result<usize> {
    match *source {
        RowMajorGroupSource::DenseU4 {
            packed_bins,
            num_bins,
            ..
        } => {
            let full_pairs = num_rows / 2;
            if num_bins < MAX_U4_BINS {
                let nb_u8 = num_bins as u8;
                for (pair_idx, &byte) in packed_bins[..full_pairs].iter().enumerate() {
                    let lo = byte & 0x0F;
                    if lo >= nb_u8 {
                        return Err(ArborError::InvalidData {
                            context,
                            reason: format!(
                                "group {group_idx} DenseU4 bin {lo} at row {} out of bounds for num_bins={num_bins}",
                                pair_idx * 2
                            ),
                        });
                    }
                    let hi = (byte >> 4) & 0x0F;
                    if hi >= nb_u8 {
                        return Err(ArborError::InvalidData {
                            context,
                            reason: format!(
                                "group {group_idx} DenseU4 bin {hi} at row {} out of bounds for num_bins={num_bins}",
                                pair_idx * 2 + 1
                            ),
                        });
                    }
                }
            }
            if (num_rows & 1) == 1 {
                let tail_byte = packed_bins[full_pairs];
                let unused_hi = tail_byte >> 4;
                if unused_hi != 0 {
                    return Err(ArborError::InvalidData {
                        context,
                        reason: format!(
                            "group {group_idx} DenseU4 odd-row tail byte has non-zero unused high nibble {unused_hi}"
                        ),
                    });
                }
                let lo = tail_byte & 0x0F;
                if u16::from(lo) >= num_bins {
                    return Err(ArborError::InvalidData {
                        context,
                        reason: format!(
                            "group {group_idx} DenseU4 bin {lo} at row {} out of bounds for num_bins={num_bins}",
                            num_rows - 1
                        ),
                    });
                }
            }
            Ok(num_rows)
        }
        RowMajorGroupSource::DenseU8 {
            bins,
            num_bins,
            bundled_subs,
            ..
        } => {
            if num_bins < MAX_U8_BINS {
                let nb_u8 = num_bins as u8;
                for (row, &b) in bins.iter().enumerate() {
                    if b >= nb_u8 {
                        return Err(ArborError::InvalidData {
                            context,
                            reason: format!(
                                "group {group_idx} DenseU8 bin {b} at row {row} out of bounds for num_bins={num_bins}"
                            ),
                        });
                    }
                }
            }
            if bundled_subs.is_some() {
                let mut nnz = 0usize;
                for &b in bins {
                    nnz += usize::from(b != 0);
                }
                Ok(nnz)
            } else {
                Ok(num_rows)
            }
        }
        RowMajorGroupSource::DenseU16 {
            bins,
            num_bins,
            bundled_subs,
            ..
        } => {
            for (row, &b) in bins.iter().enumerate() {
                if b >= num_bins {
                    return Err(ArborError::InvalidData {
                        context,
                        reason: format!(
                            "group {group_idx} DenseU16 bin {b} at row {row} out of bounds for num_bins={num_bins}"
                        ),
                    });
                }
            }
            if bundled_subs.is_some() {
                let mut nnz = 0usize;
                for &b in bins {
                    nnz += usize::from(b != 0);
                }
                Ok(nnz)
            } else {
                Ok(num_rows)
            }
        }
        RowMajorGroupSource::SparseU8 {
            row_indices,
            bins,
            num_bins,
            unbundled,
            ..
        } => {
            let omitted = unbundled.map_or(0u8, |(mfb, _)| mfb);
            validate_sparse_source_entries(
                context,
                group_idx,
                num_rows,
                row_indices,
                bins,
                num_bins,
                omitted,
            )
        }
        RowMajorGroupSource::SparseU16 {
            row_indices,
            bins,
            num_bins,
            unbundled,
            ..
        } => {
            let omitted = unbundled.map_or(0u16, |(mfb, _)| mfb);
            validate_sparse_source_entries(
                context,
                group_idx,
                num_rows,
                row_indices,
                bins,
                num_bins,
                omitted,
            )
        }
    }
}

/// Safe parallel horizontal-strip builder for `DenseU8` / `DenseU16` storage.
fn build_dense_storage<B: DenseStorageElem>(
    num_rows: usize,
    sources: &[RowMajorGroupSource<'_>],
    pool: &ThreadPool,
) -> Result<AlignedVec<B, 64>> {
    let n_groups = sources.len();
    let total_len = num_rows
        .checked_mul(n_groups)
        .ok_or_else(|| ArborError::InvalidConfig {
            field: "row_major_dense_cells",
            reason: format!("num_rows ({num_rows}) * n_groups ({n_groups}) overflows usize"),
        })?;
    let mut data = AlignedVec::<B, 64>::try_zeroed(total_len)?;

    let parts = pool
        .num_threads()
        .min(num_rows.div_ceil(PARALLEL_STRIP_MIN_ROWS))
        .max(1);

    let tile_rows = {
        #[cfg(not(miri))]
        {
            let bytes_per_row = n_groups.saturating_mul(core::mem::size_of::<B>()).max(1);
            (TARGET_DENSE_TILE_BYTES / bytes_per_row).clamp(64, MAX_CONSTRUCT_TILE_ROWS)
        }
        #[cfg(miri)]
        {
            MAX_CONSTRUCT_TILE_ROWS
        }
    };

    if parts <= 1 {
        fill_dense_strip(0, num_rows, data.as_mut_slice(), sources, tile_rows);
        return Ok(data);
    }

    let base_rows = num_rows / parts;
    let rem_rows = num_rows % parts;
    type StripSlot<'a, T> = CacheLineAligned<Mutex<Option<(usize, usize, &'a mut [T])>>>;
    let mut slots: Vec<StripSlot<'_, B>> = Vec::with_capacity(parts);
    let mut rest = data.as_mut_slice();
    let mut row_cursor = 0usize;
    for t in 0..parts {
        let strip_rows = base_rows + usize::from(t < rem_rows);
        let (head, tail) = rest.split_at_mut(strip_rows * n_groups);
        slots.push(CacheLineAligned::new(Mutex::new(Some((
            row_cursor, strip_rows, head,
        )))));
        row_cursor += strip_rows;
        rest = tail;
    }

    pool.broadcast(|tid, _| {
        if let Some(slot) = slots.get(tid)
            && let Some((strip_start, strip_rows, dst_strip)) =
                slot.lock().unwrap_or_else(|e| e.into_inner()).take()
        {
            fill_dense_strip(strip_start, strip_rows, dst_strip, sources, tile_rows);
        }
    });

    Ok(data)
}

fn fill_dense_strip<B: DenseStorageElem>(
    strip_start: usize,
    strip_rows: usize,
    dst_strip: &mut [B],
    sources: &[RowMajorGroupSource<'_>],
    tile_rows: usize,
) {
    let n_groups = sources.len();
    let strip_end = strip_start + strip_rows;
    let mut tile_start = strip_start;
    while tile_start < strip_end {
        let tile_end = (tile_start + tile_rows).min(strip_end);
        let tile_len = tile_end - tile_start;
        let dst_off = (tile_start - strip_start) * n_groups;
        let dst_tile = &mut dst_strip[dst_off..dst_off + tile_len * n_groups];

        for (g, source) in sources.iter().enumerate() {
            match *source {
                RowMajorGroupSource::DenseU4 { packed_bins, .. } => {
                    for local_r in 0..tile_len {
                        let r = tile_start + local_r;
                        let byte = packed_bins[r >> 1];
                        let bin = (byte >> ((r & 1) << 2)) & 0x0F;
                        dst_tile[local_r * n_groups + g] = B::from_u8_val(bin);
                    }
                }
                RowMajorGroupSource::DenseU8 { bins, .. } => {
                    for local_r in 0..tile_len {
                        dst_tile[local_r * n_groups + g] =
                            B::from_u8_val(bins[tile_start + local_r]);
                    }
                }
                RowMajorGroupSource::DenseU16 { bins, .. } => {
                    for local_r in 0..tile_len {
                        dst_tile[local_r * n_groups + g] =
                            B::from_u16_val(bins[tile_start + local_r]);
                    }
                }
                RowMajorGroupSource::SparseU8 {
                    row_indices,
                    bins,
                    unbundled,
                    ..
                } => {
                    if let Some((mfb, _)) = unbundled
                        && mfb != 0
                    {
                        let fill_val = B::from_u8_val(mfb);
                        for local_r in 0..tile_len {
                            dst_tile[local_r * n_groups + g] = fill_val;
                        }
                    }
                    let lo = row_indices.partition_point(|&r| (r as usize) < tile_start);
                    let hi = lo + row_indices[lo..].partition_point(|&r| (r as usize) < tile_end);
                    for p in lo..hi {
                        let local_r = (row_indices[p] as usize) - tile_start;
                        dst_tile[local_r * n_groups + g] = B::from_u8_val(bins[p]);
                    }
                }
                RowMajorGroupSource::SparseU16 {
                    row_indices,
                    bins,
                    unbundled,
                    ..
                } => {
                    if let Some((mfb, _)) = unbundled
                        && mfb != 0
                    {
                        let fill_val = B::from_u16_val(mfb);
                        for local_r in 0..tile_len {
                            dst_tile[local_r * n_groups + g] = fill_val;
                        }
                    }
                    let lo = row_indices.partition_point(|&r| (r as usize) < tile_start);
                    let hi = lo + row_indices[lo..].partition_point(|&r| (r as usize) < tile_end);
                    for p in lo..hi {
                        let local_r = (row_indices[p] as usize) - tile_start;
                        dst_tile[local_r * n_groups + g] = B::from_u16_val(bins[p]);
                    }
                }
            }
        }
        tile_start = tile_end;
    }
}

/// Safe parallel 2-pass horizontal-strip builder for `SparseU16` / `SparseU32` CSR storage.
#[allow(clippy::too_many_arguments)]
fn build_sparse_storage<P: CsrPtrElem, E: CsrEntryElem>(
    num_rows: usize,
    total_non_omitted: usize,
    sources: &[RowMajorGroupSource<'_>],
    groups: &[GroupKind],
    bundle_eb_to_slot: &[u32],
    sources_slot_sorted: bool,
    pool: &ThreadPool,
) -> Result<(AlignedVec<P, 64>, AlignedVec<E, 64>)> {
    let mut row_ptr = AlignedVec::<P, 64>::try_zeroed(num_rows + 1)?;
    let parts = pool
        .num_threads()
        .min(num_rows.div_ceil(PARALLEL_STRIP_MIN_ROWS))
        .max(1);

    let dense_unbundled_count = sources
        .iter()
        .filter(|s| {
            matches!(
                s,
                RowMajorGroupSource::DenseU4 { .. }
                    | RowMajorGroupSource::DenseU8 {
                        bundled_subs: None,
                        ..
                    }
                    | RowMajorGroupSource::DenseU16 {
                        bundled_subs: None,
                        ..
                    }
            )
        })
        .count();

    // Pass 1: count non-omitted entries per row into `row_ptr[1..=num_rows]`.
    if parts <= 1 {
        count_sparse_strip(
            0,
            num_rows,
            &mut row_ptr.as_mut_slice()[1..],
            sources,
            dense_unbundled_count,
        );
    } else {
        let base_rows = num_rows / parts;
        let rem_rows = num_rows % parts;
        type CountSlot<'a, T> = CacheLineAligned<Mutex<Option<(usize, usize, &'a mut [T])>>>;
        let mut slots: Vec<CountSlot<'_, P>> = Vec::with_capacity(parts);
        let mut rest = &mut row_ptr.as_mut_slice()[1..];
        let mut row_cursor = 0usize;
        for t in 0..parts {
            let strip_rows = base_rows + usize::from(t < rem_rows);
            let (head, tail) = rest.split_at_mut(strip_rows);
            slots.push(CacheLineAligned::new(Mutex::new(Some((
                row_cursor, strip_rows, head,
            )))));
            row_cursor += strip_rows;
            rest = tail;
        }
        pool.broadcast(|tid, _| {
            if let Some(slot) = slots.get(tid)
                && let Some((strip_start, strip_rows, dst_counts)) =
                    slot.lock().unwrap_or_else(|e| e.into_inner()).take()
            {
                count_sparse_strip(
                    strip_start,
                    strip_rows,
                    dst_counts,
                    sources,
                    dense_unbundled_count,
                );
            }
        });
    }

    // Prefix sum into exact CSR offsets.
    let ptr_slice = row_ptr.as_mut_slice();
    ptr_slice[0] = P::from_usize_val(0);
    let mut acc = 0usize;
    for r in 0..num_rows {
        acc += ptr_slice[r + 1].to_usize_val();
        ptr_slice[r + 1] = P::from_usize_val(acc);
    }
    if acc != total_non_omitted {
        return Err(ArborError::InvalidData {
            context: "RowMajorMultiValBin::try_from_sources",
            reason: format!(
                "internal CSR non-omitted count mismatch: prefix sum {acc} != expected {total_non_omitted}"
            ),
        });
    }

    let mut entries = AlignedVec::<E, 64>::try_zeroed(total_non_omitted)?;
    if total_non_omitted == 0 {
        return Ok((row_ptr, entries));
    }

    // Pass 2: scatter pre-offset global `slot_bin` entries into disjoint strip slices.
    let row_ptr_ref = row_ptr.as_slice();
    if parts <= 1 {
        fill_sparse_strip(
            0,
            num_rows,
            row_ptr_ref,
            entries.as_mut_slice(),
            sources,
            groups,
            bundle_eb_to_slot,
            sources_slot_sorted,
        );
    } else {
        let base_rows = num_rows / parts;
        let rem_rows = num_rows % parts;
        type EntrySlot<'a, T> = CacheLineAligned<Mutex<Option<(usize, usize, &'a mut [T])>>>;
        let mut slots: Vec<EntrySlot<'_, E>> = Vec::with_capacity(parts);
        let mut rest = entries.as_mut_slice();
        let mut row_cursor = 0usize;
        for t in 0..parts {
            let strip_rows = base_rows + usize::from(t < rem_rows);
            let strip_end = row_cursor + strip_rows;
            let strip_nnz =
                row_ptr_ref[strip_end].to_usize_val() - row_ptr_ref[row_cursor].to_usize_val();
            let (head, tail) = rest.split_at_mut(strip_nnz);
            slots.push(CacheLineAligned::new(Mutex::new(Some((
                row_cursor, strip_rows, head,
            )))));
            row_cursor = strip_end;
            rest = tail;
        }
        pool.broadcast(|tid, _| {
            if let Some(slot) = slots.get(tid)
                && let Some((strip_start, strip_rows, dst_entries)) =
                    slot.lock().unwrap_or_else(|e| e.into_inner()).take()
            {
                fill_sparse_strip(
                    strip_start,
                    strip_rows,
                    row_ptr_ref,
                    dst_entries,
                    sources,
                    groups,
                    bundle_eb_to_slot,
                    sources_slot_sorted,
                );
            }
        });
    }

    Ok((row_ptr, entries))
}

fn count_sparse_strip<P: CsrPtrElem>(
    strip_start: usize,
    strip_rows: usize,
    dst_counts: &mut [P],
    sources: &[RowMajorGroupSource<'_>],
    dense_unbundled_count: usize,
) {
    let strip_end = strip_start + strip_rows;
    if dense_unbundled_count > 0 {
        let init = P::from_usize_val(dense_unbundled_count);
        dst_counts.fill(init);
    }
    for source in sources {
        match *source {
            RowMajorGroupSource::DenseU4 { .. } => {}
            RowMajorGroupSource::DenseU8 {
                bins,
                bundled_subs: Some(_),
                ..
            } => {
                for (dst, &b) in dst_counts.iter_mut().zip(&bins[strip_start..strip_end]) {
                    if b != 0 {
                        dst.add_assign_usize(1);
                    }
                }
            }
            RowMajorGroupSource::DenseU8 {
                bundled_subs: None, ..
            } => {}
            RowMajorGroupSource::DenseU16 {
                bins,
                bundled_subs: Some(_),
                ..
            } => {
                for (dst, &b) in dst_counts.iter_mut().zip(&bins[strip_start..strip_end]) {
                    if b != 0 {
                        dst.add_assign_usize(1);
                    }
                }
            }
            RowMajorGroupSource::DenseU16 {
                bundled_subs: None, ..
            } => {}
            RowMajorGroupSource::SparseU8 { row_indices, .. }
            | RowMajorGroupSource::SparseU16 { row_indices, .. } => {
                let lo = row_indices.partition_point(|&r| (r as usize) < strip_start);
                let hi = lo + row_indices[lo..].partition_point(|&r| (r as usize) < strip_end);
                for &r in &row_indices[lo..hi] {
                    dst_counts[(r as usize) - strip_start].add_assign_usize(1);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn fill_sparse_strip<P: CsrPtrElem, E: CsrEntryElem>(
    strip_start: usize,
    strip_rows: usize,
    row_ptr: &[P],
    dst_entries: &mut [E],
    sources: &[RowMajorGroupSource<'_>],
    groups: &[GroupKind],
    bundle_eb_to_slot: &[u32],
    sources_slot_sorted: bool,
) {
    if dst_entries.is_empty() {
        return;
    }
    let strip_end = strip_start + strip_rows;
    let base_offset = row_ptr[strip_start].to_usize_val();
    let max_tile = strip_rows.min(MAX_CONSTRUCT_TILE_ROWS);
    let mut cursors = vec![0usize; max_tile];

    let mut tile_start = strip_start;
    while tile_start < strip_end {
        let tile_end = (tile_start + max_tile).min(strip_end);
        let tile_len = tile_end - tile_start;
        let cur = &mut cursors[..tile_len];
        for (local_r, c) in cur.iter_mut().enumerate() {
            *c = row_ptr[tile_start + local_r].to_usize_val() - base_offset;
        }

        for (g, source) in sources.iter().enumerate() {
            match *source {
                RowMajorGroupSource::DenseU4 {
                    packed_bins,
                    slot_offset,
                    ..
                } => {
                    for (local_r, c) in cur.iter_mut().enumerate() {
                        let r = tile_start + local_r;
                        let bin = (packed_bins[r >> 1] >> ((r & 1) << 2)) & 0x0F;
                        let pos = *c;
                        *c = pos + 1;
                        dst_entries[pos] = E::from_usize_val(slot_offset + usize::from(bin));
                    }
                }
                RowMajorGroupSource::DenseU8 {
                    bins,
                    bundled_subs: None,
                    slot_offset,
                    ..
                } => {
                    for (local_r, c) in cur.iter_mut().enumerate() {
                        let pos = *c;
                        *c = pos + 1;
                        dst_entries[pos] = E::from_usize_val(
                            slot_offset + usize::from(bins[tile_start + local_r]),
                        );
                    }
                }
                RowMajorGroupSource::DenseU8 {
                    bins,
                    bundled_subs: Some(_),
                    ..
                } => {
                    let GroupKind::Bundled { lut_offset, .. } = groups[g] else {
                        continue;
                    };
                    for (local_r, c) in cur.iter_mut().enumerate() {
                        let eb = usize::from(bins[tile_start + local_r]);
                        if eb != 0 {
                            let sb = bundle_eb_to_slot[lut_offset + eb] as usize;
                            let pos = *c;
                            *c = pos + 1;
                            dst_entries[pos] = E::from_usize_val(sb);
                        }
                    }
                }
                RowMajorGroupSource::DenseU16 {
                    bins,
                    bundled_subs: None,
                    slot_offset,
                    ..
                } => {
                    for (local_r, c) in cur.iter_mut().enumerate() {
                        let pos = *c;
                        *c = pos + 1;
                        dst_entries[pos] = E::from_usize_val(
                            slot_offset + usize::from(bins[tile_start + local_r]),
                        );
                    }
                }
                RowMajorGroupSource::DenseU16 {
                    bins,
                    bundled_subs: Some(_),
                    ..
                } => {
                    let GroupKind::Bundled { lut_offset, .. } = groups[g] else {
                        continue;
                    };
                    for (local_r, c) in cur.iter_mut().enumerate() {
                        let eb = usize::from(bins[tile_start + local_r]);
                        if eb != 0 {
                            let sb = bundle_eb_to_slot[lut_offset + eb] as usize;
                            let pos = *c;
                            *c = pos + 1;
                            dst_entries[pos] = E::from_usize_val(sb);
                        }
                    }
                }
                RowMajorGroupSource::SparseU8 {
                    row_indices,
                    bins,
                    unbundled,
                    ..
                } => {
                    let lo = row_indices.partition_point(|&r| (r as usize) < tile_start);
                    let hi = lo + row_indices[lo..].partition_point(|&r| (r as usize) < tile_end);
                    if let Some((_, slot_offset)) = unbundled {
                        for p in lo..hi {
                            let local_r = (row_indices[p] as usize) - tile_start;
                            let pos = cur[local_r];
                            cur[local_r] = pos + 1;
                            dst_entries[pos] =
                                E::from_usize_val(slot_offset + usize::from(bins[p]));
                        }
                    } else if let GroupKind::Bundled { lut_offset, .. } = groups[g] {
                        for p in lo..hi {
                            let local_r = (row_indices[p] as usize) - tile_start;
                            let eb = usize::from(bins[p]);
                            let sb = bundle_eb_to_slot[lut_offset + eb] as usize;
                            let pos = cur[local_r];
                            cur[local_r] = pos + 1;
                            dst_entries[pos] = E::from_usize_val(sb);
                        }
                    }
                }
                RowMajorGroupSource::SparseU16 {
                    row_indices,
                    bins,
                    unbundled,
                    ..
                } => {
                    let lo = row_indices.partition_point(|&r| (r as usize) < tile_start);
                    let hi = lo + row_indices[lo..].partition_point(|&r| (r as usize) < tile_end);
                    if let Some((_, slot_offset)) = unbundled {
                        for p in lo..hi {
                            let local_r = (row_indices[p] as usize) - tile_start;
                            let pos = cur[local_r];
                            cur[local_r] = pos + 1;
                            dst_entries[pos] =
                                E::from_usize_val(slot_offset + usize::from(bins[p]));
                        }
                    } else if let GroupKind::Bundled { lut_offset, .. } = groups[g] {
                        for p in lo..hi {
                            let local_r = (row_indices[p] as usize) - tile_start;
                            let eb = usize::from(bins[p]);
                            let sb = bundle_eb_to_slot[lut_offset + eb] as usize;
                            let pos = cur[local_r];
                            cur[local_r] = pos + 1;
                            dst_entries[pos] = E::from_usize_val(sb);
                        }
                    }
                }
            }
        }

        if !sources_slot_sorted {
            for local_r in 0..tile_len {
                let r = tile_start + local_r;
                let s = row_ptr[r].to_usize_val() - base_offset;
                let e = row_ptr[r + 1].to_usize_val() - base_offset;
                if e - s > 1 {
                    dst_entries[s..e].sort_unstable();
                }
            }
        }

        tile_start = tile_end;
    }
}

/// Branch-free 4x-column-unrolled streaming scatter for dense unmasked rows.
#[inline]
fn accumulate_dense_row_unmasked<B: DenseStorageElem, G: GradSample>(
    row_bins: &[B],
    offsets: &[u32],
    gh: G,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) {
    let (bin_chunks, bin_tail) = row_bins.as_chunks::<4>();
    let (off_chunks, off_tail) = offsets.as_chunks::<4>();
    for (&b4, &o4) in bin_chunks.iter().zip(off_chunks.iter()) {
        let i0 = o4[0] as usize + b4[0].to_usize_val();
        let i1 = o4[1] as usize + b4[1].to_usize_val();
        let i2 = o4[2] as usize + b4[2].to_usize_val();
        let i3 = o4[3] as usize + b4[3].to_usize_val();

        gh.accumulate_into(&mut out_hist[i0]);
        out_counts[i0] += 1;
        gh.accumulate_into(&mut out_hist[i1]);
        out_counts[i1] += 1;
        gh.accumulate_into(&mut out_hist[i2]);
        out_counts[i2] += 1;
        gh.accumulate_into(&mut out_hist[i3]);
        out_counts[i3] += 1;
    }
    for (&b, &o) in bin_tail.iter().zip(off_tail.iter()) {
        let idx = o as usize + b.to_usize_val();
        gh.accumulate_into(&mut out_hist[idx]);
        out_counts[idx] += 1;
    }
}

#[inline]
fn accumulate_dense_group_val<G: GradSample>(
    kind: GroupKind,
    val: usize,
    bundle_eb_to_slot: &[u32],
    mask: Option<&[u64]>,
    gh: G,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) {
    let idx = match kind {
        GroupKind::UnbundledDense { slot_offset, .. } => slot_offset + val,
        GroupKind::UnbundledSparse {
            slot_offset,
            most_freq_bin,
            ..
        } => {
            if val == usize::from(most_freq_bin) {
                return;
            }
            slot_offset + val
        }
        GroupKind::Bundled { lut_offset, .. } => {
            if val == 0 {
                return;
            }
            bundle_eb_to_slot[lut_offset + val] as usize
        }
    };
    if mask.is_none_or(|m| is_chunk_active(m, idx >> 4)) {
        gh.accumulate_into(&mut out_hist[idx]);
        out_counts[idx] += 1;
    }
}

/// Accumulates a single mixed (dense + sparse/bundled) dense-table row into `(out_hist, out_counts)`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn accumulate_dense_row_mixed<B: DenseStorageElem, G: GradSample>(
    row_bins: &[B],
    groups: &[GroupKind],
    bundle_eb_to_slot: &[u32],
    active_groups: Option<&[u32]>,
    active_chunk_mask: Option<&[u64]>,
    gh: G,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) {
    match (active_groups, active_chunk_mask) {
        (None, None) => {
            for (g, &val_raw) in row_bins.iter().enumerate() {
                accumulate_dense_group_val(
                    groups[g],
                    val_raw.to_usize_val(),
                    bundle_eb_to_slot,
                    None,
                    gh,
                    out_hist,
                    out_counts,
                );
            }
        }
        (Some(act_groups), None) => {
            for &g_u32 in act_groups {
                let g = g_u32 as usize;
                accumulate_dense_group_val(
                    groups[g],
                    row_bins[g].to_usize_val(),
                    bundle_eb_to_slot,
                    None,
                    gh,
                    out_hist,
                    out_counts,
                );
            }
        }
        (None, Some(mask)) => {
            for (g, &val_raw) in row_bins.iter().enumerate() {
                accumulate_dense_group_val(
                    groups[g],
                    val_raw.to_usize_val(),
                    bundle_eb_to_slot,
                    Some(mask),
                    gh,
                    out_hist,
                    out_counts,
                );
            }
        }
        (Some(act_groups), Some(mask)) => {
            for &g_u32 in act_groups {
                let g = g_u32 as usize;
                accumulate_dense_group_val(
                    groups[g],
                    row_bins[g].to_usize_val(),
                    bundle_eb_to_slot,
                    Some(mask),
                    gh,
                    out_hist,
                    out_counts,
                );
            }
        }
    }
}

/// 64-byte aligned row-major multi-value bin container enabling single-pass row-parallel
/// histogram construction with zero-copy `colsample_bytree` filtering and `0`-ULP deterministic
/// parity against column-wise accumulation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RowMajorMultiValBin {
    num_rows: usize,
    num_groups: usize,
    total_padded_bins: usize,
    storage: RowMajorStorage,
    has_any_omitted_feature: bool,
    group_slot_offsets: AlignedVec<u32, 64>,
    groups: Vec<GroupKind>,
    bundle_eb_to_slot: AlignedVec<u32, 64>,
    bundled_sub_slots: Vec<FeatureSlotDesc>,
    features_by_slot: Vec<FeatureSlotDesc>,
    omitted_features: Vec<OmittedFeatureDesc>,
}

impl RowMajorMultiValBin {
    /// Constructs a validated 64-byte aligned [`RowMajorMultiValBin`] in parallel across `pool`.
    ///
    /// Storage selection rules:
    /// - `overall_omitted_rate < sparse_threshold && max_group_bins <= 256` -> [`RowMajorStorage::DenseU8`].
    /// - `overall_omitted_rate < sparse_threshold && max_group_bins > 256` -> [`RowMajorStorage::DenseU16`].
    /// - `overall_omitted_rate >= sparse_threshold && total_padded_bins <= 65_535 && nnz <= u32::MAX` -> [`RowMajorStorage::SparseU16`].
    /// - Otherwise -> [`RowMajorStorage::SparseU32`].
    pub fn try_from_sources(
        num_rows: usize,
        total_padded_bins: usize,
        sources: &[RowMajorGroupSource<'_>],
        sparse_threshold: f64,
        pool: &ThreadPool,
    ) -> Result<Self> {
        const CTX: &str = "RowMajorMultiValBin::try_from_sources";

        if num_rows == 0 || u32::try_from(num_rows).is_err() {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("num_rows must be in 1..={}, got {num_rows}", u32::MAX),
            });
        }
        if total_padded_bins == 0 || u32::try_from(total_padded_bins).is_err() {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "total_padded_bins must be in 1..={}, got {total_padded_bins}",
                    u32::MAX
                ),
            });
        }
        if sources.is_empty() || u32::try_from(sources.len()).is_err() {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "sources length must be in 1..={}, got {}",
                    u32::MAX,
                    sources.len()
                ),
            });
        }
        if !sparse_threshold.is_finite() || sparse_threshold <= 0.0 || sparse_threshold > 1.0 {
            return Err(ArborError::InvalidConfig {
                field: "sparse_threshold",
                reason: format!("must be finite and in (0.0, 1.0], got {sparse_threshold}"),
            });
        }

        let n_groups = sources.len();
        let mut group_slot_offsets = AlignedVec::<u32, 64>::try_with_capacity(n_groups)?;
        let mut groups = Vec::with_capacity(n_groups);
        let mut bundle_eb_to_slot = AlignedVec::<u32, 64>::new();
        let mut bundled_sub_slots = Vec::new();
        let mut features_by_slot = Vec::with_capacity(n_groups);
        let mut omitted_features = Vec::new();

        let mut max_group_bins = 0u16;
        let mut has_any_omitted_feature = false;
        let mut sources_slot_sorted = true;
        let mut prev_group_max_slot_end = 0usize;

        for (g, source) in sources.iter().enumerate() {
            let group_min_slot: usize;
            let group_max_slot_end: usize;

            match *source {
                RowMajorGroupSource::DenseU4 {
                    num_rows: src_rows,
                    packed_bins,
                    num_bins,
                    slot_offset,
                } => {
                    if src_rows != num_rows {
                        return Err(ArborError::ShapeMismatch {
                            context: CTX,
                            expected: num_rows,
                            actual: src_rows,
                        });
                    }
                    let expected_bytes = num_rows.div_ceil(2);
                    if packed_bins.len() != expected_bytes {
                        return Err(ArborError::ShapeMismatch {
                            context: CTX,
                            expected: expected_bytes,
                            actual: packed_bins.len(),
                        });
                    }
                    if num_bins == 0 || num_bins > MAX_U4_BINS {
                        return Err(ArborError::InvalidData {
                            context: CTX,
                            reason: format!(
                                "group {g} DenseU4 num_bins must be in 1..={MAX_U4_BINS}, got {num_bins}"
                            ),
                        });
                    }
                    validate_slot_range(CTX, slot_offset, num_bins, total_padded_bins)?;
                    max_group_bins = max_group_bins.max(num_bins);
                    group_slot_offsets.try_push(slot_offset as u32)?;
                    groups.push(GroupKind::UnbundledDense {
                        slot_offset,
                        num_bins,
                    });
                    features_by_slot.push(FeatureSlotDesc {
                        group: g as u32,
                        slot_offset,
                        num_bins,
                    });
                    group_min_slot = slot_offset;
                    group_max_slot_end = slot_offset + usize::from(num_bins);
                }
                RowMajorGroupSource::DenseU8 {
                    bins,
                    num_bins,
                    bundled_subs,
                    slot_offset,
                } => {
                    if bins.len() != num_rows {
                        return Err(ArborError::ShapeMismatch {
                            context: CTX,
                            expected: num_rows,
                            actual: bins.len(),
                        });
                    }
                    if num_bins == 0 || num_bins > MAX_U8_BINS {
                        return Err(ArborError::InvalidData {
                            context: CTX,
                            reason: format!(
                                "group {g} DenseU8 num_bins must be in 1..={MAX_U8_BINS}, got {num_bins}"
                            ),
                        });
                    }
                    max_group_bins = max_group_bins.max(num_bins);
                    if let Some(subs) = bundled_subs {
                        has_any_omitted_feature = true;
                        let kind = compile_bundled_group(
                            CTX,
                            g,
                            num_bins,
                            subs,
                            total_padded_bins,
                            &mut bundle_eb_to_slot,
                            &mut bundled_sub_slots,
                            &mut features_by_slot,
                            &mut omitted_features,
                        )?;
                        let min_s = subs.iter().map(|s| s.slot_offset).min().unwrap_or(0);
                        let max_e = subs
                            .iter()
                            .map(|s| s.slot_offset + usize::from(s.num_bins))
                            .max()
                            .unwrap_or(0);
                        group_slot_offsets.try_push(min_s as u32)?;
                        groups.push(kind);
                        group_min_slot = min_s;
                        group_max_slot_end = max_e;
                    } else {
                        validate_slot_range(CTX, slot_offset, num_bins, total_padded_bins)?;
                        group_slot_offsets.try_push(slot_offset as u32)?;
                        groups.push(GroupKind::UnbundledDense {
                            slot_offset,
                            num_bins,
                        });
                        features_by_slot.push(FeatureSlotDesc {
                            group: g as u32,
                            slot_offset,
                            num_bins,
                        });
                        group_min_slot = slot_offset;
                        group_max_slot_end = slot_offset + usize::from(num_bins);
                    }
                }
                RowMajorGroupSource::DenseU16 {
                    bins,
                    num_bins,
                    bundled_subs,
                    slot_offset,
                } => {
                    if bins.len() != num_rows {
                        return Err(ArborError::ShapeMismatch {
                            context: CTX,
                            expected: num_rows,
                            actual: bins.len(),
                        });
                    }
                    if num_bins == 0 {
                        return Err(ArborError::InvalidData {
                            context: CTX,
                            reason: format!("group {g} DenseU16 num_bins must be >= 1, got 0"),
                        });
                    }
                    max_group_bins = max_group_bins.max(num_bins);
                    if let Some(subs) = bundled_subs {
                        has_any_omitted_feature = true;
                        let kind = compile_bundled_group(
                            CTX,
                            g,
                            num_bins,
                            subs,
                            total_padded_bins,
                            &mut bundle_eb_to_slot,
                            &mut bundled_sub_slots,
                            &mut features_by_slot,
                            &mut omitted_features,
                        )?;
                        let min_s = subs.iter().map(|s| s.slot_offset).min().unwrap_or(0);
                        let max_e = subs
                            .iter()
                            .map(|s| s.slot_offset + usize::from(s.num_bins))
                            .max()
                            .unwrap_or(0);
                        group_slot_offsets.try_push(min_s as u32)?;
                        groups.push(kind);
                        group_min_slot = min_s;
                        group_max_slot_end = max_e;
                    } else {
                        validate_slot_range(CTX, slot_offset, num_bins, total_padded_bins)?;
                        group_slot_offsets.try_push(slot_offset as u32)?;
                        groups.push(GroupKind::UnbundledDense {
                            slot_offset,
                            num_bins,
                        });
                        features_by_slot.push(FeatureSlotDesc {
                            group: g as u32,
                            slot_offset,
                            num_bins,
                        });
                        group_min_slot = slot_offset;
                        group_max_slot_end = slot_offset + usize::from(num_bins);
                    }
                }
                RowMajorGroupSource::SparseU8 {
                    num_rows: src_rows,
                    row_indices,
                    bins,
                    num_bins,
                    unbundled,
                    bundled_subs,
                } => {
                    if src_rows != num_rows {
                        return Err(ArborError::ShapeMismatch {
                            context: CTX,
                            expected: num_rows,
                            actual: src_rows,
                        });
                    }
                    if row_indices.len() != bins.len() {
                        return Err(ArborError::ShapeMismatch {
                            context: CTX,
                            expected: row_indices.len(),
                            actual: bins.len(),
                        });
                    }
                    if row_indices.len() > num_rows {
                        return Err(ArborError::InvalidData {
                            context: CTX,
                            reason: format!(
                                "group {g} SparseU8 nnz ({}) exceeds num_rows ({num_rows})",
                                row_indices.len()
                            ),
                        });
                    }
                    if num_bins == 0 || num_bins > MAX_U8_BINS {
                        return Err(ArborError::InvalidData {
                            context: CTX,
                            reason: format!(
                                "group {g} SparseU8 num_bins must be in 1..={MAX_U8_BINS}, got {num_bins}"
                            ),
                        });
                    }
                    max_group_bins = max_group_bins.max(num_bins);
                    has_any_omitted_feature = true;
                    match (unbundled, bundled_subs) {
                        (Some((mfb, slot_offset)), None) => {
                            if u16::from(mfb) >= num_bins {
                                return Err(ArborError::InvalidData {
                                    context: CTX,
                                    reason: format!(
                                        "group {g} SparseU8 most_freq_bin ({mfb}) >= num_bins ({num_bins})"
                                    ),
                                });
                            }
                            validate_slot_range(CTX, slot_offset, num_bins, total_padded_bins)?;
                            group_slot_offsets.try_push(slot_offset as u32)?;
                            groups.push(GroupKind::UnbundledSparse {
                                slot_offset,
                                num_bins,
                                most_freq_bin: u16::from(mfb),
                            });
                            features_by_slot.push(FeatureSlotDesc {
                                group: g as u32,
                                slot_offset,
                                num_bins,
                            });
                            omitted_features.push(OmittedFeatureDesc {
                                group: g as u32,
                                slot_offset,
                                num_bins,
                                most_freq_bin: u16::from(mfb),
                                bundle_bin_offset: None,
                            });
                            group_min_slot = slot_offset;
                            group_max_slot_end = slot_offset + usize::from(num_bins);
                        }
                        (None, Some(subs)) => {
                            let kind = compile_bundled_group(
                                CTX,
                                g,
                                num_bins,
                                subs,
                                total_padded_bins,
                                &mut bundle_eb_to_slot,
                                &mut bundled_sub_slots,
                                &mut features_by_slot,
                                &mut omitted_features,
                            )?;
                            let min_s = subs.iter().map(|s| s.slot_offset).min().unwrap_or(0);
                            let max_e = subs
                                .iter()
                                .map(|s| s.slot_offset + usize::from(s.num_bins))
                                .max()
                                .unwrap_or(0);
                            group_slot_offsets.try_push(min_s as u32)?;
                            groups.push(kind);
                            group_min_slot = min_s;
                            group_max_slot_end = max_e;
                        }
                        _ => {
                            return Err(ArborError::InvalidData {
                                context: CTX,
                                reason: format!(
                                    "group {g} SparseU8 must set exactly one of unbundled or bundled_subs"
                                ),
                            });
                        }
                    }
                }
                RowMajorGroupSource::SparseU16 {
                    num_rows: src_rows,
                    row_indices,
                    bins,
                    num_bins,
                    unbundled,
                    bundled_subs,
                } => {
                    if src_rows != num_rows {
                        return Err(ArborError::ShapeMismatch {
                            context: CTX,
                            expected: num_rows,
                            actual: src_rows,
                        });
                    }
                    if row_indices.len() != bins.len() {
                        return Err(ArborError::ShapeMismatch {
                            context: CTX,
                            expected: row_indices.len(),
                            actual: bins.len(),
                        });
                    }
                    if row_indices.len() > num_rows {
                        return Err(ArborError::InvalidData {
                            context: CTX,
                            reason: format!(
                                "group {g} SparseU16 nnz ({}) exceeds num_rows ({num_rows})",
                                row_indices.len()
                            ),
                        });
                    }
                    if num_bins == 0 {
                        return Err(ArborError::InvalidData {
                            context: CTX,
                            reason: format!("group {g} SparseU16 num_bins must be >= 1, got 0"),
                        });
                    }
                    max_group_bins = max_group_bins.max(num_bins);
                    has_any_omitted_feature = true;
                    match (unbundled, bundled_subs) {
                        (Some((mfb, slot_offset)), None) => {
                            if mfb >= num_bins {
                                return Err(ArborError::InvalidData {
                                    context: CTX,
                                    reason: format!(
                                        "group {g} SparseU16 most_freq_bin ({mfb}) >= num_bins ({num_bins})"
                                    ),
                                });
                            }
                            validate_slot_range(CTX, slot_offset, num_bins, total_padded_bins)?;
                            group_slot_offsets.try_push(slot_offset as u32)?;
                            groups.push(GroupKind::UnbundledSparse {
                                slot_offset,
                                num_bins,
                                most_freq_bin: mfb,
                            });
                            features_by_slot.push(FeatureSlotDesc {
                                group: g as u32,
                                slot_offset,
                                num_bins,
                            });
                            omitted_features.push(OmittedFeatureDesc {
                                group: g as u32,
                                slot_offset,
                                num_bins,
                                most_freq_bin: mfb,
                                bundle_bin_offset: None,
                            });
                            group_min_slot = slot_offset;
                            group_max_slot_end = slot_offset + usize::from(num_bins);
                        }
                        (None, Some(subs)) => {
                            let kind = compile_bundled_group(
                                CTX,
                                g,
                                num_bins,
                                subs,
                                total_padded_bins,
                                &mut bundle_eb_to_slot,
                                &mut bundled_sub_slots,
                                &mut features_by_slot,
                                &mut omitted_features,
                            )?;
                            let min_s = subs.iter().map(|s| s.slot_offset).min().unwrap_or(0);
                            let max_e = subs
                                .iter()
                                .map(|s| s.slot_offset + usize::from(s.num_bins))
                                .max()
                                .unwrap_or(0);
                            group_slot_offsets.try_push(min_s as u32)?;
                            groups.push(kind);
                            group_min_slot = min_s;
                            group_max_slot_end = max_e;
                        }
                        _ => {
                            return Err(ArborError::InvalidData {
                                context: CTX,
                                reason: format!(
                                    "group {g} SparseU16 must set exactly one of unbundled or bundled_subs"
                                ),
                            });
                        }
                    }
                }
            }

            if g > 0 && group_min_slot < prev_group_max_slot_end {
                sources_slot_sorted = false;
            }
            prev_group_max_slot_end = group_max_slot_end;
        }

        // Validate disjointness of 16-bin histogram chunks across all logical features.
        features_by_slot.sort_unstable_by_key(|f| f.slot_offset);
        for pair in features_by_slot.windows(2) {
            let prev = pair[0];
            let next = pair[1];
            let prev_end_chunk =
                (prev.slot_offset + usize::from(prev.num_bins)).div_ceil(FEATURE_BIN_STRIDE);
            let next_start_chunk = next.slot_offset / FEATURE_BIN_STRIDE;
            if next_start_chunk < prev_end_chunk {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "overlapping 16-bin LeafHistLayout chunks between slot {}..{} and slot {}..{}",
                        prev.slot_offset,
                        prev.slot_offset + usize::from(prev.num_bins),
                        next.slot_offset,
                        next.slot_offset + usize::from(next.num_bins)
                    ),
                });
            }
        }

        // Validate bin values & sparse invariants across all sources and tally exact non-omitted entries.
        let total_cells_u128 = (num_rows as u128) * (n_groups as u128);
        let run_parallel_validate = pool.num_threads() > 1
            && n_groups > 1
            && total_cells_u128 >= (PARALLEL_VALIDATE_CELLS as u128);

        let mut total_non_omitted_u128 = 0u128;
        if !run_parallel_validate {
            for (g, source) in sources.iter().enumerate() {
                let nnz = validate_and_count_source(CTX, g, num_rows, source)?;
                total_non_omitted_u128 += nnz as u128;
            }
        } else {
            let mut results: Vec<Result<usize>> = (0..n_groups).map(|_| Ok(0)).collect();
            let parts = pool.num_threads().min(n_groups);
            let base = n_groups / parts;
            let rem = n_groups % parts;
            type ValSlot<'a> = CacheLineAligned<Mutex<Option<(usize, &'a mut [Result<usize>])>>>;
            let mut slots: Vec<ValSlot<'_>> = Vec::with_capacity(parts);
            let mut rest = results.as_mut_slice();
            let mut offset = 0usize;
            for t in 0..parts {
                let len = base + usize::from(t < rem);
                let (head, tail) = rest.split_at_mut(len);
                slots.push(CacheLineAligned::new(Mutex::new(Some((offset, head)))));
                offset += len;
                rest = tail;
            }
            pool.broadcast(|tid, _| {
                if let Some(slot) = slots.get(tid)
                    && let Some((start_g, out_chunk)) =
                        slot.lock().unwrap_or_else(|e| e.into_inner()).take()
                {
                    for (local_i, dst) in out_chunk.iter_mut().enumerate() {
                        let g = start_g + local_i;
                        *dst = validate_and_count_source(CTX, g, num_rows, &sources[g]);
                    }
                }
            });
            for res in results {
                total_non_omitted_u128 += res? as u128;
            }
        }

        let overall_omitted_rate =
            ((total_cells_u128 - total_non_omitted_u128) as f64) / (total_cells_u128 as f64);

        let storage = if overall_omitted_rate < sparse_threshold {
            if max_group_bins <= MAX_U8_BINS {
                let data = build_dense_storage::<u8>(num_rows, sources, pool)?;
                RowMajorStorage::DenseU8 { data, n_groups }
            } else {
                let data = build_dense_storage::<u16>(num_rows, sources, pool)?;
                RowMajorStorage::DenseU16 { data, n_groups }
            }
        } else {
            let total_non_omitted =
                usize::try_from(total_non_omitted_u128).map_err(|_| ArborError::InvalidConfig {
                    field: "row_major_sparse_nnz",
                    reason: format!(
                        "total non-omitted entries ({total_non_omitted_u128}) overflows usize"
                    ),
                })?;
            if total_padded_bins <= usize::from(u16::MAX)
                && total_non_omitted_u128 <= u128::from(u32::MAX)
            {
                let (row_ptr, entries) = build_sparse_storage::<u32, u16>(
                    num_rows,
                    total_non_omitted,
                    sources,
                    &groups,
                    bundle_eb_to_slot.as_slice(),
                    sources_slot_sorted,
                    pool,
                )?;
                RowMajorStorage::SparseU16 { row_ptr, entries }
            } else {
                let (row_ptr, entries) = build_sparse_storage::<u64, u32>(
                    num_rows,
                    total_non_omitted,
                    sources,
                    &groups,
                    bundle_eb_to_slot.as_slice(),
                    sources_slot_sorted,
                    pool,
                )?;
                RowMajorStorage::SparseU32 { row_ptr, entries }
            }
        };

        Ok(Self {
            num_rows,
            num_groups: n_groups,
            total_padded_bins,
            storage,
            has_any_omitted_feature,
            group_slot_offsets,
            groups,
            bundle_eb_to_slot,
            bundled_sub_slots,
            features_by_slot,
            omitted_features,
        })
    }

    /// Returns the number of rows in this row-major table (`>= 1`).
    #[inline]
    pub fn num_rows(&self) -> usize {
        self.num_rows
    }

    /// Returns the number of execution groups encoded in this table (`>= 1`).
    #[inline]
    pub fn num_groups(&self) -> usize {
        self.num_groups
    }

    /// Returns the total padded histogram slot length across all features.
    #[inline]
    pub fn total_padded_bins(&self) -> usize {
        self.total_padded_bins
    }

    /// Returns a shared reference to the underlying 64-byte aligned [`RowMajorStorage`].
    #[inline]
    pub fn storage(&self) -> &RowMajorStorage {
        &self.storage
    }

    /// Returns active payload bytes of the backing [`RowMajorStorage`] buffers.
    #[inline]
    pub fn storage_bytes(&self) -> usize {
        match &self.storage {
            RowMajorStorage::DenseU8 { data, .. } => data.len() * core::mem::size_of::<u8>(),
            RowMajorStorage::DenseU16 { data, .. } => data.len() * core::mem::size_of::<u16>(),
            RowMajorStorage::SparseU16 { row_ptr, entries } => {
                row_ptr.len() * core::mem::size_of::<u32>()
                    + entries.len() * core::mem::size_of::<u16>()
            }
            RowMajorStorage::SparseU32 { row_ptr, entries } => {
                row_ptr.len() * core::mem::size_of::<u64>()
                    + entries.len() * core::mem::size_of::<u32>()
            }
        }
    }

    #[inline]
    fn required_mask_words(&self) -> usize {
        self.total_padded_bins
            .div_ceil(FEATURE_BIN_STRIDE)
            .div_ceil(64)
    }

    fn validate_build_args(
        &self,
        context: &'static str,
        active_groups: Option<&[u32]>,
        active_chunk_mask: Option<&[u64]>,
        out_hist: &[HistBin],
        out_counts: &[u32],
    ) -> Result<()> {
        if out_hist.len() < self.total_padded_bins {
            return Err(ArborError::ShapeMismatch {
                context,
                expected: self.total_padded_bins,
                actual: out_hist.len(),
            });
        }
        if out_counts.len() < self.total_padded_bins {
            return Err(ArborError::ShapeMismatch {
                context,
                expected: self.total_padded_bins,
                actual: out_counts.len(),
            });
        }
        if let Some(groups) = active_groups {
            let mut prev: Option<u32> = None;
            for (i, &g) in groups.iter().enumerate() {
                if (g as usize) >= self.num_groups {
                    return Err(ArborError::InvalidData {
                        context,
                        reason: format!(
                            "active_groups[{i}] = {g} out of bounds for num_groups={}",
                            self.num_groups
                        ),
                    });
                }
                if let Some(p) = prev
                    && g <= p
                {
                    return Err(ArborError::InvalidData {
                        context,
                        reason: format!(
                            "active_groups must be strictly ascending at index {i}: {p} followed by {g}"
                        ),
                    });
                }
                prev = Some(g);
            }
        }
        if let Some(mask) = active_chunk_mask {
            let required = self.required_mask_words();
            if mask.len() < required {
                return Err(ArborError::ShapeMismatch {
                    context,
                    expected: required,
                    actual: mask.len(),
                });
            }
            for feat in &self.features_by_slot {
                if usize::from(feat.num_bins) > FEATURE_BIN_STRIDE {
                    let start_c = feat.slot_offset / FEATURE_BIN_STRIDE;
                    let end_c = (feat.slot_offset + usize::from(feat.num_bins))
                        .div_ceil(FEATURE_BIN_STRIDE);
                    let first_active = is_chunk_active(mask, start_c);
                    for c in (start_c + 1)..end_c {
                        if is_chunk_active(mask, c) != first_active {
                            return Err(ArborError::InvalidData {
                                context,
                                reason: format!(
                                    "split active_chunk_mask across multi-chunk feature at slot {}..{} (chunk {start_c} is {first_active}, chunk {c} differs)",
                                    feat.slot_offset,
                                    feat.slot_offset + usize::from(feat.num_bins),
                                ),
                            });
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn zero_active_slots(
        &self,
        active_groups: Option<&[u32]>,
        active_chunk_mask: Option<&[u64]>,
        out_hist: &mut [HistBin],
        out_counts: &mut [u32],
    ) {
        if active_groups.is_none() && active_chunk_mask.is_none() {
            out_hist[..self.total_padded_bins].fill(HistBin::zero());
            out_counts[..self.total_padded_bins].fill(0);
            return;
        }
        if let Some(groups) = active_groups {
            for &g_u32 in groups {
                match self.groups[g_u32 as usize] {
                    GroupKind::UnbundledDense {
                        slot_offset,
                        num_bins,
                    }
                    | GroupKind::UnbundledSparse {
                        slot_offset,
                        num_bins,
                        ..
                    } => {
                        if active_chunk_mask
                            .is_none_or(|m| is_chunk_active(m, slot_offset / FEATURE_BIN_STRIDE))
                        {
                            let end = slot_offset + usize::from(num_bins);
                            out_hist[slot_offset..end].fill(HistBin::zero());
                            out_counts[slot_offset..end].fill(0);
                        }
                    }
                    GroupKind::Bundled {
                        sub_start, sub_end, ..
                    } => {
                        for sub in &self.bundled_sub_slots[sub_start..sub_end] {
                            if active_chunk_mask.is_none_or(|m| {
                                is_chunk_active(m, sub.slot_offset / FEATURE_BIN_STRIDE)
                            }) {
                                let end = sub.slot_offset + usize::from(sub.num_bins);
                                out_hist[sub.slot_offset..end].fill(HistBin::zero());
                                out_counts[sub.slot_offset..end].fill(0);
                            }
                        }
                    }
                }
            }
        } else if let Some(mask) = active_chunk_mask {
            for feat in &self.features_by_slot {
                if is_chunk_active(mask, feat.slot_offset / FEATURE_BIN_STRIDE) {
                    let end = feat.slot_offset + usize::from(feat.num_bins);
                    out_hist[feat.slot_offset..end].fill(HistBin::zero());
                    out_counts[feat.slot_offset..end].fill(0);
                }
            }
        }
    }

    #[inline]
    fn all_active_groups_enabled_in_mask(&self, groups: &[u32], mask: &[u64]) -> bool {
        for &g_u32 in groups {
            match self.groups[g_u32 as usize] {
                GroupKind::UnbundledDense {
                    slot_offset,
                    num_bins,
                }
                | GroupKind::UnbundledSparse {
                    slot_offset,
                    num_bins,
                    ..
                } => {
                    let start_c = slot_offset / FEATURE_BIN_STRIDE;
                    let end_c = (slot_offset + usize::from(num_bins)).div_ceil(FEATURE_BIN_STRIDE);
                    for c in start_c..end_c {
                        if !is_chunk_active(mask, c) {
                            return false;
                        }
                    }
                }
                GroupKind::Bundled { .. } => return false,
            }
        }
        true
    }

    fn prepare_sparse_filter<'a>(
        &self,
        active_groups: Option<&'a [u32]>,
        active_chunk_mask: Option<&'a [u64]>,
        stack_mask: &'a mut [u64; STACK_MASK_WORDS],
    ) -> SparseFilter<'a> {
        match (active_groups, active_chunk_mask) {
            (None, None) => SparseFilter::All,
            (None, Some(mask)) => SparseFilter::Mask(mask),
            (Some(groups), mask_opt) => {
                if groups.len() == self.num_groups {
                    return match mask_opt {
                        None => SparseFilter::All,
                        Some(mask) => SparseFilter::Mask(mask),
                    };
                }
                if let Some(mask) = mask_opt {
                    let mut mask_already_subset = true;
                    for feat in &self.features_by_slot {
                        let start_c = feat.slot_offset / FEATURE_BIN_STRIDE;
                        let end_c = (feat.slot_offset + usize::from(feat.num_bins))
                            .div_ceil(FEATURE_BIN_STRIDE);
                        let mut any_set = false;
                        for c in start_c..end_c {
                            if is_chunk_active(mask, c) {
                                any_set = true;
                                break;
                            }
                        }
                        if any_set && groups.binary_search(&feat.group).is_err() {
                            mask_already_subset = false;
                            break;
                        }
                    }
                    if mask_already_subset {
                        return SparseFilter::Mask(mask);
                    }
                }
                if self.required_mask_words() <= STACK_MASK_WORDS {
                    stack_mask.fill(0);
                    for &g_u32 in groups {
                        match self.groups[g_u32 as usize] {
                            GroupKind::UnbundledDense {
                                slot_offset,
                                num_bins,
                            }
                            | GroupKind::UnbundledSparse {
                                slot_offset,
                                num_bins,
                                ..
                            } => {
                                set_feature_chunks_in_stack_mask(
                                    stack_mask,
                                    slot_offset,
                                    num_bins,
                                    mask_opt,
                                );
                            }
                            GroupKind::Bundled {
                                sub_start, sub_end, ..
                            } => {
                                for sub in &self.bundled_sub_slots[sub_start..sub_end] {
                                    set_feature_chunks_in_stack_mask(
                                        stack_mask,
                                        sub.slot_offset,
                                        sub.num_bins,
                                        mask_opt,
                                    );
                                }
                            }
                        }
                    }
                    SparseFilter::Mask(stack_mask.as_slice())
                } else {
                    SparseFilter::MaskAndGroups {
                        mask: mask_opt,
                        groups,
                    }
                }
            }
        }
    }

    #[inline]
    fn slot_bin_in_groups(&self, slot_bin: usize, groups: &[u32]) -> bool {
        let idx = self
            .features_by_slot
            .partition_point(|f| f.slot_offset <= slot_bin);
        if idx == 0 {
            return false;
        }
        let feat = self.features_by_slot[idx - 1];
        slot_bin < feat.slot_offset + usize::from(feat.num_bins)
            && groups.binary_search(&feat.group).is_ok()
    }

    #[inline]
    fn is_row_mfb_for_omitted_feature(&self, row: usize, feat: OmittedFeatureDesc) -> bool {
        match &self.storage {
            RowMajorStorage::DenseU8 { data, n_groups } => {
                let raw = u16::from(data[row * *n_groups + feat.group as usize]);
                if let Some(bin_offset) = feat.bundle_bin_offset {
                    let span = feat.num_bins - 1;
                    raw.wrapping_sub(bin_offset) >= span
                } else {
                    raw == feat.most_freq_bin
                }
            }
            RowMajorStorage::DenseU16 { data, n_groups } => {
                let raw = data[row * *n_groups + feat.group as usize];
                if let Some(bin_offset) = feat.bundle_bin_offset {
                    let span = feat.num_bins - 1;
                    raw.wrapping_sub(bin_offset) >= span
                } else {
                    raw == feat.most_freq_bin
                }
            }
            RowMajorStorage::SparseU16 { row_ptr, entries } => {
                let start = row_ptr[row] as usize;
                let end = row_ptr[row + 1] as usize;
                let row_entries = &entries[start..end];
                let lo_slot = feat.slot_offset;
                let hi_slot = lo_slot + usize::from(feat.num_bins);
                let idx = row_entries.partition_point(|&sb| usize::from(sb) < lo_slot);
                !(idx < row_entries.len() && usize::from(row_entries[idx]) < hi_slot)
            }
            RowMajorStorage::SparseU32 { row_ptr, entries } => {
                let start = row_ptr[row] as usize;
                let end = row_ptr[row + 1] as usize;
                let row_entries = &entries[start..end];
                let lo_slot = feat.slot_offset;
                let hi_slot = lo_slot + usize::from(feat.num_bins);
                let idx = row_entries.partition_point(|&sb| (sb as usize) < lo_slot);
                !(idx < row_entries.len() && (row_entries[idx] as usize) < hi_slot)
            }
        }
    }

    fn fallback_sum_mfb_contiguous<G: GradSample>(
        &self,
        feat: OmittedFeatureDesc,
        row_range: Range<usize>,
        grads: &[G],
    ) -> Result<HistBin> {
        let mut mfb_hist = HistBin::zero();
        for (pos, &gh) in grads.iter().enumerate() {
            let row = row_range.start + pos;
            if self.is_row_mfb_for_omitted_feature(row, feat) {
                gh.accumulate_into(&mut mfb_hist);
            }
        }
        Ok(mfb_hist)
    }

    fn fallback_sum_mfb_indexed<G: GradSample>(
        &self,
        feat: OmittedFeatureDesc,
        indices: &[u32],
        ordered_grads: &[G],
    ) -> Result<HistBin> {
        let mut mfb_hist = HistBin::zero();
        for (&rid, &gh) in indices.iter().zip(ordered_grads.iter()) {
            if self.is_row_mfb_for_omitted_feature(rid as usize, feat) {
                gh.accumulate_into(&mut mfb_hist);
            }
        }
        Ok(mfb_hist)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_dense_contiguous_impl<B: DenseStorageElem, G: GradSample>(
        &self,
        data: &[B],
        n_groups: usize,
        row_range: Range<usize>,
        grads: &[G],
        active_groups: Option<&[u32]>,
        active_chunk_mask: Option<&[u64]>,
        out_hist: &mut [HistBin],
        out_counts: &mut [u32],
    ) {
        if !self.has_any_omitted_feature {
            let offsets = self.group_slot_offsets.as_slice();
            match (active_groups, active_chunk_mask) {
                (None, None) => {
                    for (pos, &gh) in grads.iter().enumerate() {
                        let row = row_range.start + pos;
                        let row_bins = &data[row * n_groups..(row + 1) * n_groups];
                        accumulate_dense_row_unmasked(row_bins, offsets, gh, out_hist, out_counts);
                    }
                }
                (Some(act_groups), None) => {
                    for (pos, &gh) in grads.iter().enumerate() {
                        let row = row_range.start + pos;
                        let row_bins = &data[row * n_groups..(row + 1) * n_groups];
                        for &g_u32 in act_groups {
                            let g = g_u32 as usize;
                            let idx = offsets[g] as usize + row_bins[g].to_usize_val();
                            gh.accumulate_into(&mut out_hist[idx]);
                            out_counts[idx] += 1;
                        }
                    }
                }
                (Some(act_groups), Some(mask))
                    if self.all_active_groups_enabled_in_mask(act_groups, mask) =>
                {
                    for (pos, &gh) in grads.iter().enumerate() {
                        let row = row_range.start + pos;
                        let row_bins = &data[row * n_groups..(row + 1) * n_groups];
                        for &g_u32 in act_groups {
                            let g = g_u32 as usize;
                            let idx = offsets[g] as usize + row_bins[g].to_usize_val();
                            gh.accumulate_into(&mut out_hist[idx]);
                            out_counts[idx] += 1;
                        }
                    }
                }
                (Some(act_groups), Some(mask)) => {
                    for (pos, &gh) in grads.iter().enumerate() {
                        let row = row_range.start + pos;
                        let row_bins = &data[row * n_groups..(row + 1) * n_groups];
                        for &g_u32 in act_groups {
                            let g = g_u32 as usize;
                            let idx = offsets[g] as usize + row_bins[g].to_usize_val();
                            if is_chunk_active(mask, idx >> 4) {
                                gh.accumulate_into(&mut out_hist[idx]);
                                out_counts[idx] += 1;
                            }
                        }
                    }
                }
                (None, Some(mask)) => {
                    for (pos, &gh) in grads.iter().enumerate() {
                        let row = row_range.start + pos;
                        let row_bins = &data[row * n_groups..(row + 1) * n_groups];
                        for (&b, &o) in row_bins.iter().zip(offsets.iter()) {
                            let idx = o as usize + b.to_usize_val();
                            if is_chunk_active(mask, idx >> 4) {
                                gh.accumulate_into(&mut out_hist[idx]);
                                out_counts[idx] += 1;
                            }
                        }
                    }
                }
            }
            return;
        }

        let groups = self.groups.as_slice();
        let lut = self.bundle_eb_to_slot.as_slice();
        for (pos, &gh) in grads.iter().enumerate() {
            let row = row_range.start + pos;
            let row_bins = &data[row * n_groups..(row + 1) * n_groups];
            accumulate_dense_row_mixed(
                row_bins,
                groups,
                lut,
                active_groups,
                active_chunk_mask,
                gh,
                out_hist,
                out_counts,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_dense_indexed_impl<B: DenseStorageElem, G: GradSample>(
        &self,
        context: &'static str,
        data: &[B],
        n_groups: usize,
        indices: &[u32],
        ordered_grads: &[G],
        active_groups: Option<&[u32]>,
        active_chunk_mask: Option<&[u64]>,
        out_hist: &mut [HistBin],
        out_counts: &mut [u32],
    ) -> Result<()> {
        if !self.has_any_omitted_feature {
            let offsets = self.group_slot_offsets.as_slice();
            match (active_groups, active_chunk_mask) {
                (None, None) => {
                    for (&rid, &gh) in indices.iter().zip(ordered_grads.iter()) {
                        let row = rid as usize;
                        if row >= self.num_rows {
                            return Err(oob_row_error(context, rid, self.num_rows));
                        }
                        let row_bins = &data[row * n_groups..(row + 1) * n_groups];
                        accumulate_dense_row_unmasked(row_bins, offsets, gh, out_hist, out_counts);
                    }
                }
                (Some(act_groups), None) => {
                    for (&rid, &gh) in indices.iter().zip(ordered_grads.iter()) {
                        let row = rid as usize;
                        if row >= self.num_rows {
                            return Err(oob_row_error(context, rid, self.num_rows));
                        }
                        let row_bins = &data[row * n_groups..(row + 1) * n_groups];
                        for &g_u32 in act_groups {
                            let g = g_u32 as usize;
                            let idx = offsets[g] as usize + row_bins[g].to_usize_val();
                            gh.accumulate_into(&mut out_hist[idx]);
                            out_counts[idx] += 1;
                        }
                    }
                }
                (Some(act_groups), Some(mask))
                    if self.all_active_groups_enabled_in_mask(act_groups, mask) =>
                {
                    for (&rid, &gh) in indices.iter().zip(ordered_grads.iter()) {
                        let row = rid as usize;
                        if row >= self.num_rows {
                            return Err(oob_row_error(context, rid, self.num_rows));
                        }
                        let row_bins = &data[row * n_groups..(row + 1) * n_groups];
                        for &g_u32 in act_groups {
                            let g = g_u32 as usize;
                            let idx = offsets[g] as usize + row_bins[g].to_usize_val();
                            gh.accumulate_into(&mut out_hist[idx]);
                            out_counts[idx] += 1;
                        }
                    }
                }
                (Some(act_groups), Some(mask)) => {
                    for (&rid, &gh) in indices.iter().zip(ordered_grads.iter()) {
                        let row = rid as usize;
                        if row >= self.num_rows {
                            return Err(oob_row_error(context, rid, self.num_rows));
                        }
                        let row_bins = &data[row * n_groups..(row + 1) * n_groups];
                        for &g_u32 in act_groups {
                            let g = g_u32 as usize;
                            let idx = offsets[g] as usize + row_bins[g].to_usize_val();
                            if is_chunk_active(mask, idx >> 4) {
                                gh.accumulate_into(&mut out_hist[idx]);
                                out_counts[idx] += 1;
                            }
                        }
                    }
                }
                (None, Some(mask)) => {
                    for (&rid, &gh) in indices.iter().zip(ordered_grads.iter()) {
                        let row = rid as usize;
                        if row >= self.num_rows {
                            return Err(oob_row_error(context, rid, self.num_rows));
                        }
                        let row_bins = &data[row * n_groups..(row + 1) * n_groups];
                        for (&b, &o) in row_bins.iter().zip(offsets.iter()) {
                            let idx = o as usize + b.to_usize_val();
                            if is_chunk_active(mask, idx >> 4) {
                                gh.accumulate_into(&mut out_hist[idx]);
                                out_counts[idx] += 1;
                            }
                        }
                    }
                }
            }
            return Ok(());
        }

        let groups = self.groups.as_slice();
        let lut = self.bundle_eb_to_slot.as_slice();
        for (&rid, &gh) in indices.iter().zip(ordered_grads.iter()) {
            let row = rid as usize;
            if row >= self.num_rows {
                return Err(oob_row_error(context, rid, self.num_rows));
            }
            let row_bins = &data[row * n_groups..(row + 1) * n_groups];
            accumulate_dense_row_mixed(
                row_bins,
                groups,
                lut,
                active_groups,
                active_chunk_mask,
                gh,
                out_hist,
                out_counts,
            );
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn build_sparse_contiguous_impl<P: CsrPtrElem, E: CsrEntryElem, G: GradSample>(
        &self,
        row_ptr: &[P],
        entries: &[E],
        row_range: Range<usize>,
        grads: &[G],
        filter: SparseFilter<'_>,
        out_hist: &mut [HistBin],
        out_counts: &mut [u32],
    ) {
        match filter {
            SparseFilter::All => {
                for (pos, &gh) in grads.iter().enumerate() {
                    let row = row_range.start + pos;
                    let start = row_ptr[row].to_usize_val();
                    let end = row_ptr[row + 1].to_usize_val();
                    for &slot_bin in &entries[start..end] {
                        let idx = slot_bin.to_usize_val();
                        gh.accumulate_into(&mut out_hist[idx]);
                        out_counts[idx] += 1;
                    }
                }
            }
            SparseFilter::Mask(mask) => {
                for (pos, &gh) in grads.iter().enumerate() {
                    let row = row_range.start + pos;
                    let start = row_ptr[row].to_usize_val();
                    let end = row_ptr[row + 1].to_usize_val();
                    for &slot_bin in &entries[start..end] {
                        let idx = slot_bin.to_usize_val();
                        if is_chunk_active(mask, idx >> 4) {
                            gh.accumulate_into(&mut out_hist[idx]);
                            out_counts[idx] += 1;
                        }
                    }
                }
            }
            SparseFilter::MaskAndGroups { mask, groups } => {
                for (pos, &gh) in grads.iter().enumerate() {
                    let row = row_range.start + pos;
                    let start = row_ptr[row].to_usize_val();
                    let end = row_ptr[row + 1].to_usize_val();
                    for &slot_bin in &entries[start..end] {
                        let idx = slot_bin.to_usize_val();
                        if mask.is_none_or(|m| is_chunk_active(m, idx >> 4))
                            && self.slot_bin_in_groups(idx, groups)
                        {
                            gh.accumulate_into(&mut out_hist[idx]);
                            out_counts[idx] += 1;
                        }
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_sparse_indexed_impl<P: CsrPtrElem, E: CsrEntryElem, G: GradSample>(
        &self,
        context: &'static str,
        row_ptr: &[P],
        entries: &[E],
        indices: &[u32],
        ordered_grads: &[G],
        filter: SparseFilter<'_>,
        out_hist: &mut [HistBin],
        out_counts: &mut [u32],
    ) -> Result<()> {
        match filter {
            SparseFilter::All => {
                for (&rid, &gh) in indices.iter().zip(ordered_grads.iter()) {
                    let row = rid as usize;
                    if row >= self.num_rows {
                        return Err(oob_row_error(context, rid, self.num_rows));
                    }
                    let start = row_ptr[row].to_usize_val();
                    let end = row_ptr[row + 1].to_usize_val();
                    for &slot_bin in &entries[start..end] {
                        let idx = slot_bin.to_usize_val();
                        gh.accumulate_into(&mut out_hist[idx]);
                        out_counts[idx] += 1;
                    }
                }
            }
            SparseFilter::Mask(mask) => {
                for (&rid, &gh) in indices.iter().zip(ordered_grads.iter()) {
                    let row = rid as usize;
                    if row >= self.num_rows {
                        return Err(oob_row_error(context, rid, self.num_rows));
                    }
                    let start = row_ptr[row].to_usize_val();
                    let end = row_ptr[row + 1].to_usize_val();
                    for &slot_bin in &entries[start..end] {
                        let idx = slot_bin.to_usize_val();
                        if is_chunk_active(mask, idx >> 4) {
                            gh.accumulate_into(&mut out_hist[idx]);
                            out_counts[idx] += 1;
                        }
                    }
                }
            }
            SparseFilter::MaskAndGroups { mask, groups } => {
                for (&rid, &gh) in indices.iter().zip(ordered_grads.iter()) {
                    let row = rid as usize;
                    if row >= self.num_rows {
                        return Err(oob_row_error(context, rid, self.num_rows));
                    }
                    let start = row_ptr[row].to_usize_val();
                    let end = row_ptr[row + 1].to_usize_val();
                    for &slot_bin in &entries[start..end] {
                        let idx = slot_bin.to_usize_val();
                        if mask.is_none_or(|m| is_chunk_active(m, idx >> 4))
                            && self.slot_bin_in_groups(idx, groups)
                        {
                            gh.accumulate_into(&mut out_hist[idx]);
                            out_counts[idx] += 1;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn build_block_contiguous_generic<G: GradSample>(
        &self,
        row_range: Range<usize>,
        grads: &[G],
        block_total: HistBin,
        active_groups: Option<&[u32]>,
        active_chunk_mask: Option<&[u64]>,
        out_hist: &mut [HistBin],
        out_counts: &mut [u32],
    ) -> Result<()> {
        const CTX: &str = "RowMajorMultiValBin::build_block_contiguous";

        if row_range.start > row_range.end || row_range.end > self.num_rows {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "row_range {}..{} out of bounds for num_rows={}",
                    row_range.start, row_range.end, self.num_rows
                ),
            });
        }
        if grads.len() != row_range.len() {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: row_range.len(),
                actual: grads.len(),
            });
        }
        let Ok(block_count) = u32::try_from(row_range.len()) else {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("row_range length {} exceeds u32::MAX", row_range.len()),
            });
        };
        self.validate_build_args(CTX, active_groups, active_chunk_mask, out_hist, out_counts)?;
        self.zero_active_slots(active_groups, active_chunk_mask, out_hist, out_counts);

        if block_count == 0 {
            return Ok(());
        }

        match &self.storage {
            RowMajorStorage::DenseU8 { data, n_groups } => {
                self.build_dense_contiguous_impl(
                    data.as_slice(),
                    *n_groups,
                    row_range.clone(),
                    grads,
                    active_groups,
                    active_chunk_mask,
                    out_hist,
                    out_counts,
                );
            }
            RowMajorStorage::DenseU16 { data, n_groups } => {
                self.build_dense_contiguous_impl(
                    data.as_slice(),
                    *n_groups,
                    row_range.clone(),
                    grads,
                    active_groups,
                    active_chunk_mask,
                    out_hist,
                    out_counts,
                );
            }
            RowMajorStorage::SparseU16 { row_ptr, entries } => {
                let mut stack_mask = [0u64; STACK_MASK_WORDS];
                let filter =
                    self.prepare_sparse_filter(active_groups, active_chunk_mask, &mut stack_mask);
                self.build_sparse_contiguous_impl(
                    row_ptr.as_slice(),
                    entries.as_slice(),
                    row_range.clone(),
                    grads,
                    filter,
                    out_hist,
                    out_counts,
                );
            }
            RowMajorStorage::SparseU32 { row_ptr, entries } => {
                let mut stack_mask = [0u64; STACK_MASK_WORDS];
                let filter =
                    self.prepare_sparse_filter(active_groups, active_chunk_mask, &mut stack_mask);
                self.build_sparse_contiguous_impl(
                    row_ptr.as_slice(),
                    entries.as_slice(),
                    row_range.clone(),
                    grads,
                    filter,
                    out_hist,
                    out_counts,
                );
            }
        }

        if self.has_any_omitted_feature {
            for &feat in &self.omitted_features {
                if let Some(groups) = active_groups
                    && groups.binary_search(&feat.group).is_err()
                {
                    continue;
                }
                if let Some(mask) = active_chunk_mask
                    && !is_chunk_active(mask, feat.slot_offset / FEATURE_BIN_STRIDE)
                {
                    continue;
                }
                let start = feat.slot_offset;
                let end = start + usize::from(feat.num_bins);
                reconstruct_most_freq_bin_from_hist(
                    CTX,
                    &mut out_hist[start..end],
                    &mut out_counts[start..end],
                    feat.num_bins,
                    feat.most_freq_bin,
                    block_count,
                    block_total,
                    || self.fallback_sum_mfb_contiguous(feat, row_range.clone(), grads),
                )?;
            }
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn build_block_indexed_generic<G: GradSample>(
        &self,
        indices: &[u32],
        ordered_grads: &[G],
        block_total: HistBin,
        active_groups: Option<&[u32]>,
        active_chunk_mask: Option<&[u64]>,
        out_hist: &mut [HistBin],
        out_counts: &mut [u32],
    ) -> Result<()> {
        const CTX: &str = "RowMajorMultiValBin::build_block_indexed";

        if indices.len() != ordered_grads.len() {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: indices.len(),
                actual: ordered_grads.len(),
            });
        }
        let Ok(block_count) = u32::try_from(indices.len()) else {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("indices length {} exceeds u32::MAX", indices.len()),
            });
        };
        self.validate_build_args(CTX, active_groups, active_chunk_mask, out_hist, out_counts)?;
        self.zero_active_slots(active_groups, active_chunk_mask, out_hist, out_counts);

        if block_count == 0 {
            return Ok(());
        }

        match &self.storage {
            RowMajorStorage::DenseU8 { data, n_groups } => {
                self.build_dense_indexed_impl(
                    CTX,
                    data.as_slice(),
                    *n_groups,
                    indices,
                    ordered_grads,
                    active_groups,
                    active_chunk_mask,
                    out_hist,
                    out_counts,
                )?;
            }
            RowMajorStorage::DenseU16 { data, n_groups } => {
                self.build_dense_indexed_impl(
                    CTX,
                    data.as_slice(),
                    *n_groups,
                    indices,
                    ordered_grads,
                    active_groups,
                    active_chunk_mask,
                    out_hist,
                    out_counts,
                )?;
            }
            RowMajorStorage::SparseU16 { row_ptr, entries } => {
                let mut stack_mask = [0u64; STACK_MASK_WORDS];
                let filter =
                    self.prepare_sparse_filter(active_groups, active_chunk_mask, &mut stack_mask);
                self.build_sparse_indexed_impl(
                    CTX,
                    row_ptr.as_slice(),
                    entries.as_slice(),
                    indices,
                    ordered_grads,
                    filter,
                    out_hist,
                    out_counts,
                )?;
            }
            RowMajorStorage::SparseU32 { row_ptr, entries } => {
                let mut stack_mask = [0u64; STACK_MASK_WORDS];
                let filter =
                    self.prepare_sparse_filter(active_groups, active_chunk_mask, &mut stack_mask);
                self.build_sparse_indexed_impl(
                    CTX,
                    row_ptr.as_slice(),
                    entries.as_slice(),
                    indices,
                    ordered_grads,
                    filter,
                    out_hist,
                    out_counts,
                )?;
            }
        }

        if self.has_any_omitted_feature {
            for &feat in &self.omitted_features {
                if let Some(groups) = active_groups
                    && groups.binary_search(&feat.group).is_err()
                {
                    continue;
                }
                if let Some(mask) = active_chunk_mask
                    && !is_chunk_active(mask, feat.slot_offset / FEATURE_BIN_STRIDE)
                {
                    continue;
                }
                let start = feat.slot_offset;
                let end = start + usize::from(feat.num_bins);
                reconstruct_most_freq_bin_from_hist(
                    CTX,
                    &mut out_hist[start..end],
                    &mut out_counts[start..end],
                    feat.num_bins,
                    feat.most_freq_bin,
                    block_count,
                    block_total,
                    || self.fallback_sum_mfb_indexed(feat, indices, ordered_grads),
                )?;
            }
        }

        Ok(())
    }

    /// Builds histograms for a contiguous row block `row_range` (`grads.len() == row_range.len()`)
    /// in a single sequential row pass (`0` heap allocations).
    ///
    /// - `active_groups`: `None` when all groups are active (`colsample_bytree == 1.0`), else
    ///   strictly ascending active group indices `0..num_groups` (used by `Dense*`).
    /// - `active_chunk_mask`: `None` when all features are active, else packed `u64` bitset with
    ///   bit `(slot_bin >> 4)` set iff the 16-bin `LeafHistLayout` chunk at `slot_bin & !15`
    ///   belongs to an active feature (used by `Sparse*` and bundled sub-features for `O(1)`
    ///   zero-copy `colsample_bytree` filtering).
    #[allow(clippy::too_many_arguments)]
    pub fn build_block_contiguous(
        &self,
        row_range: Range<usize>,
        grads: &[GradHess],
        block_total: HistBin,
        active_groups: Option<&[u32]>,
        active_chunk_mask: Option<&[u64]>,
        out_hist: &mut [HistBin],
        out_counts: &mut [u32],
    ) -> Result<()> {
        self.build_block_contiguous_generic(
            row_range,
            grads,
            block_total,
            active_groups,
            active_chunk_mask,
            out_hist,
            out_counts,
        )
    }

    /// High-precision [`GradHessF64`] counterpart to [`Self::build_block_contiguous`]
    /// (`0` heap allocations, `0`-ULP parity with column-wise deterministic blocks).
    #[allow(clippy::too_many_arguments)]
    pub fn build_block_contiguous_f64(
        &self,
        row_range: Range<usize>,
        grads: &[GradHessF64],
        block_total: HistBin,
        active_groups: Option<&[u32]>,
        active_chunk_mask: Option<&[u64]>,
        out_hist: &mut [HistBin],
        out_counts: &mut [u32],
    ) -> Result<()> {
        self.build_block_contiguous_generic(
            row_range,
            grads,
            block_total,
            active_groups,
            active_chunk_mask,
            out_hist,
            out_counts,
        )
    }

    /// Builds histograms for an indexed row slice `indices` (`ordered_grads.len() == indices.len()`)
    /// in a single row pass (`0` heap allocations).
    ///
    /// Supports sorted, unsorted/shuffled, and bagged duplicate row indices while matching
    /// column-wise deterministic 1-buffer accumulation to `0` ULPs (`to_bits()`).
    #[allow(clippy::too_many_arguments)]
    pub fn build_block_indexed(
        &self,
        indices: &[u32],
        ordered_grads: &[GradHess],
        block_total: HistBin,
        active_groups: Option<&[u32]>,
        active_chunk_mask: Option<&[u64]>,
        out_hist: &mut [HistBin],
        out_counts: &mut [u32],
    ) -> Result<()> {
        self.build_block_indexed_generic(
            indices,
            ordered_grads,
            block_total,
            active_groups,
            active_chunk_mask,
            out_hist,
            out_counts,
        )
    }

    /// High-precision [`GradHessF64`] counterpart to [`Self::build_block_indexed`]
    /// (`0` heap allocations, `0`-ULP parity with column-wise deterministic blocks).
    #[allow(clippy::too_many_arguments)]
    pub fn build_block_indexed_f64(
        &self,
        indices: &[u32],
        ordered_grads: &[GradHessF64],
        block_total: HistBin,
        active_groups: Option<&[u32]>,
        active_chunk_mask: Option<&[u64]>,
        out_hist: &mut [HistBin],
        out_counts: &mut [u32],
    ) -> Result<()> {
        self.build_block_indexed_generic(
            indices,
            ordered_grads,
            block_total,
            active_groups,
            active_chunk_mask,
            out_hist,
            out_counts,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::FeatureColumn;
    use crate::kernels::histogram::check_bin_cancellation;
    use crate::kernels::{
        build_histogram_sparse_contiguous, build_histogram_sparse_indexed, merge_histograms,
    };
    use crate::rng::Xoshiro256PlusPlus;

    fn assert_send_sync<T: Send + Sync>() {}

    fn assert_hist_bit_exact(
        actual_h: &[HistBin],
        actual_c: &[u32],
        expected_h: &[HistBin],
        expected_c: &[u32],
    ) {
        assert_eq!(actual_h.len(), expected_h.len());
        assert_eq!(actual_c.len(), expected_c.len());
        for i in 0..actual_h.len() {
            assert_eq!(
                actual_c[i], expected_c[i],
                "count mismatch at slot_bin {i}: actual={}, expected={}",
                actual_c[i], expected_c[i]
            );
            assert_eq!(
                actual_h[i].sum_grad.to_bits(),
                expected_h[i].sum_grad.to_bits(),
                "sum_grad ULP mismatch at slot_bin {i}: actual={:?}, expected={:?}",
                actual_h[i].sum_grad,
                expected_h[i].sum_grad
            );
            assert_eq!(
                actual_h[i].sum_hess.to_bits(),
                expected_h[i].sum_hess.to_bits(),
                "sum_hess ULP mismatch at slot_bin {i}: actual={:?}, expected={:?}",
                actual_h[i].sum_hess,
                expected_h[i].sum_hess
            );
        }
    }

    fn compute_block_total(grads: &[GradHess]) -> HistBin {
        let mut total = HistBin::zero();
        for &gh in grads {
            total.accumulate(gh);
        }
        total
    }

    fn pack_dense_u4(bins: &[u8]) -> AlignedVec<u8, 64> {
        let mut packed = AlignedVec::<u8, 64>::try_zeroed(bins.len().div_ceil(2)).unwrap();
        for (r, &b) in bins.iter().enumerate() {
            assert!(b < 16);
            if (r & 1) == 0 {
                packed[r >> 1] |= b & 0x0F;
            } else {
                packed[r >> 1] |= (b & 0x0F) << 4;
            }
        }
        packed
    }

    fn encode_bundle_bin(local_bin: u16, bin_offset: u16, most_freq_bin: u16) -> u16 {
        assert_ne!(local_bin, most_freq_bin);
        bin_offset + local_bin - u16::from(local_bin > most_freq_bin)
    }

    fn decode_bundle_bin(eb: u16, sub: RowMajorSubFeatureSpec) -> u16 {
        let span = sub.num_bins - 1;
        let rel = eb.wrapping_sub(sub.bin_offset);
        if rel < span {
            rel + u16::from(rel >= sub.most_freq_bin)
        } else {
            sub.most_freq_bin
        }
    }

    fn build_chunk_mask(total_padded_bins: usize, active_slots: &[(usize, u16)]) -> Vec<u64> {
        let words = total_padded_bins.div_ceil(FEATURE_BIN_STRIDE).div_ceil(64);
        let mut mask = vec![0u64; words];
        for &(slot_offset, num_bins) in active_slots {
            let start_c = slot_offset / FEATURE_BIN_STRIDE;
            let end_c = (slot_offset + usize::from(num_bins)).div_ceil(FEATURE_BIN_STRIDE);
            for c in start_c..end_c {
                mask[c >> 6] |= 1u64 << (c & 63);
            }
        }
        mask
    }

    fn gen_grads(n: usize, seed: u64) -> Vec<GradHess> {
        let mut rng = Xoshiro256PlusPlus::from_seed(seed);
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let g = ((rng.next_u64() as i64 % 2001) as f32) * 0.013_75 - 1.25;
            let h = ((rng.next_u64() % 500) as f32) * 0.007_5 + 0.05 + ((i % 7) as f32) * 0.01;
            out.push(GradHess::new(g, h));
        }
        out
    }

    /// Reference column-wise 1-buffer deterministic block oracle matching `m4_spec.md` §3.1.3 & §3.2.4.
    #[allow(clippy::too_many_arguments)]
    fn colwise_det_block_oracle(
        sources: &[RowMajorGroupSource<'_>],
        total_padded_bins: usize,
        row_ids: &[u32],
        grads: &[GradHess],
        block_total: HistBin,
        active_groups: Option<&[u32]>,
        active_chunk_mask: Option<&[u64]>,
        out_hist: &mut [HistBin],
        out_counts: &mut [u32],
    ) {
        let is_feat_active = |g: u32, slot_offset: usize| -> bool {
            if let Some(groups) = active_groups
                && groups.binary_search(&g).is_err()
            {
                return false;
            }
            if let Some(mask) = active_chunk_mask
                && !is_chunk_active(mask, slot_offset / FEATURE_BIN_STRIDE)
            {
                return false;
            }
            true
        };

        let block_count = row_ids.len() as u32;
        if active_groups.is_none() && active_chunk_mask.is_none() {
            out_hist[..total_padded_bins].fill(HistBin::zero());
            out_counts[..total_padded_bins].fill(0);
        }

        for (g_idx, source) in sources.iter().enumerate() {
            let g = g_idx as u32;
            match *source {
                RowMajorGroupSource::DenseU4 {
                    packed_bins,
                    num_bins,
                    slot_offset,
                    ..
                } => {
                    if !is_feat_active(g, slot_offset) {
                        continue;
                    }
                    let nb = usize::from(num_bins);
                    out_hist[slot_offset..slot_offset + nb].fill(HistBin::zero());
                    out_counts[slot_offset..slot_offset + nb].fill(0);
                    for (&rid, &gh) in row_ids.iter().zip(grads.iter()) {
                        let r = rid as usize;
                        let b = usize::from((packed_bins[r >> 1] >> ((r & 1) << 2)) & 0x0F);
                        out_hist[slot_offset + b].accumulate(gh);
                        out_counts[slot_offset + b] += 1;
                    }
                }
                RowMajorGroupSource::DenseU8 {
                    bins,
                    num_bins,
                    bundled_subs: None,
                    slot_offset,
                } => {
                    if !is_feat_active(g, slot_offset) {
                        continue;
                    }
                    let nb = usize::from(num_bins);
                    out_hist[slot_offset..slot_offset + nb].fill(HistBin::zero());
                    out_counts[slot_offset..slot_offset + nb].fill(0);
                    for (&rid, &gh) in row_ids.iter().zip(grads.iter()) {
                        let b = usize::from(bins[rid as usize]);
                        out_hist[slot_offset + b].accumulate(gh);
                        out_counts[slot_offset + b] += 1;
                    }
                }
                RowMajorGroupSource::DenseU16 {
                    bins,
                    num_bins,
                    bundled_subs: None,
                    slot_offset,
                } => {
                    if !is_feat_active(g, slot_offset) {
                        continue;
                    }
                    let nb = usize::from(num_bins);
                    out_hist[slot_offset..slot_offset + nb].fill(HistBin::zero());
                    out_counts[slot_offset..slot_offset + nb].fill(0);
                    for (&rid, &gh) in row_ids.iter().zip(grads.iter()) {
                        let b = usize::from(bins[rid as usize]);
                        out_hist[slot_offset + b].accumulate(gh);
                        out_counts[slot_offset + b] += 1;
                    }
                }
                RowMajorGroupSource::DenseU8 {
                    bins,
                    bundled_subs: Some(subs),
                    ..
                } => {
                    for &sub in subs {
                        if !is_feat_active(g, sub.slot_offset) {
                            continue;
                        }
                        let nb = usize::from(sub.num_bins);
                        let s = sub.slot_offset;
                        out_hist[s..s + nb].fill(HistBin::zero());
                        out_counts[s..s + nb].fill(0);
                        for (&rid, &gh) in row_ids.iter().zip(grads.iter()) {
                            let eb = u16::from(bins[rid as usize]);
                            let lb = decode_bundle_bin(eb, sub);
                            if lb != sub.most_freq_bin {
                                out_hist[s + usize::from(lb)].accumulate(gh);
                                out_counts[s + usize::from(lb)] += 1;
                            }
                        }
                        if block_count > 0 {
                            reconstruct_most_freq_bin_from_hist(
                                "oracle_bundled_dense_u8",
                                &mut out_hist[s..s + nb],
                                &mut out_counts[s..s + nb],
                                sub.num_bins,
                                sub.most_freq_bin,
                                block_count,
                                block_total,
                                || {
                                    let mut acc = HistBin::zero();
                                    for (&rid, &gh) in row_ids.iter().zip(grads.iter()) {
                                        let eb = u16::from(bins[rid as usize]);
                                        if decode_bundle_bin(eb, sub) == sub.most_freq_bin {
                                            acc.accumulate(gh);
                                        }
                                    }
                                    Ok(acc)
                                },
                            )
                            .unwrap();
                        }
                    }
                }
                RowMajorGroupSource::DenseU16 {
                    bins,
                    bundled_subs: Some(subs),
                    ..
                } => {
                    for &sub in subs {
                        if !is_feat_active(g, sub.slot_offset) {
                            continue;
                        }
                        let nb = usize::from(sub.num_bins);
                        let s = sub.slot_offset;
                        out_hist[s..s + nb].fill(HistBin::zero());
                        out_counts[s..s + nb].fill(0);
                        for (&rid, &gh) in row_ids.iter().zip(grads.iter()) {
                            let eb = bins[rid as usize];
                            let lb = decode_bundle_bin(eb, sub);
                            if lb != sub.most_freq_bin {
                                out_hist[s + usize::from(lb)].accumulate(gh);
                                out_counts[s + usize::from(lb)] += 1;
                            }
                        }
                        if block_count > 0 {
                            reconstruct_most_freq_bin_from_hist(
                                "oracle_bundled_dense_u16",
                                &mut out_hist[s..s + nb],
                                &mut out_counts[s..s + nb],
                                sub.num_bins,
                                sub.most_freq_bin,
                                block_count,
                                block_total,
                                || {
                                    let mut acc = HistBin::zero();
                                    for (&rid, &gh) in row_ids.iter().zip(grads.iter()) {
                                        let eb = bins[rid as usize];
                                        if decode_bundle_bin(eb, sub) == sub.most_freq_bin {
                                            acc.accumulate(gh);
                                        }
                                    }
                                    Ok(acc)
                                },
                            )
                            .unwrap();
                        }
                    }
                }
                RowMajorGroupSource::SparseU8 {
                    row_indices,
                    bins,
                    num_bins,
                    unbundled: Some((mfb, slot_offset)),
                    ..
                } => {
                    if !is_feat_active(g, slot_offset) {
                        continue;
                    }
                    let nb = usize::from(num_bins);
                    out_hist[slot_offset..slot_offset + nb].fill(HistBin::zero());
                    out_counts[slot_offset..slot_offset + nb].fill(0);
                    for (&rid, &gh) in row_ids.iter().zip(grads.iter()) {
                        if let Ok(p) = row_indices.binary_search(&rid) {
                            let b = usize::from(bins[p]);
                            out_hist[slot_offset + b].accumulate(gh);
                            out_counts[slot_offset + b] += 1;
                        }
                    }
                    if block_count > 0 {
                        reconstruct_most_freq_bin_from_hist(
                            "oracle_sparse_u8",
                            &mut out_hist[slot_offset..slot_offset + nb],
                            &mut out_counts[slot_offset..slot_offset + nb],
                            num_bins,
                            u16::from(mfb),
                            block_count,
                            block_total,
                            || {
                                let mut acc = HistBin::zero();
                                for (&rid, &gh) in row_ids.iter().zip(grads.iter()) {
                                    if row_indices.binary_search(&rid).is_err() {
                                        acc.accumulate(gh);
                                    }
                                }
                                Ok(acc)
                            },
                        )
                        .unwrap();
                    }
                }
                RowMajorGroupSource::SparseU8 {
                    row_indices,
                    bins,
                    bundled_subs: Some(subs),
                    ..
                } => {
                    for &sub in subs {
                        if !is_feat_active(g, sub.slot_offset) {
                            continue;
                        }
                        let nb = usize::from(sub.num_bins);
                        let s = sub.slot_offset;
                        out_hist[s..s + nb].fill(HistBin::zero());
                        out_counts[s..s + nb].fill(0);
                        for (&rid, &gh) in row_ids.iter().zip(grads.iter()) {
                            let eb = row_indices
                                .binary_search(&rid)
                                .map_or(0u16, |p| u16::from(bins[p]));
                            let lb = decode_bundle_bin(eb, sub);
                            if lb != sub.most_freq_bin {
                                out_hist[s + usize::from(lb)].accumulate(gh);
                                out_counts[s + usize::from(lb)] += 1;
                            }
                        }
                        if block_count > 0 {
                            reconstruct_most_freq_bin_from_hist(
                                "oracle_bundled_sparse_u8",
                                &mut out_hist[s..s + nb],
                                &mut out_counts[s..s + nb],
                                sub.num_bins,
                                sub.most_freq_bin,
                                block_count,
                                block_total,
                                || {
                                    let mut acc = HistBin::zero();
                                    for (&rid, &gh) in row_ids.iter().zip(grads.iter()) {
                                        let eb = row_indices
                                            .binary_search(&rid)
                                            .map_or(0u16, |p| u16::from(bins[p]));
                                        if decode_bundle_bin(eb, sub) == sub.most_freq_bin {
                                            acc.accumulate(gh);
                                        }
                                    }
                                    Ok(acc)
                                },
                            )
                            .unwrap();
                        }
                    }
                }
                RowMajorGroupSource::SparseU16 {
                    row_indices,
                    bins,
                    num_bins,
                    unbundled: Some((mfb, slot_offset)),
                    ..
                } => {
                    if !is_feat_active(g, slot_offset) {
                        continue;
                    }
                    let nb = usize::from(num_bins);
                    out_hist[slot_offset..slot_offset + nb].fill(HistBin::zero());
                    out_counts[slot_offset..slot_offset + nb].fill(0);
                    for (&rid, &gh) in row_ids.iter().zip(grads.iter()) {
                        if let Ok(p) = row_indices.binary_search(&rid) {
                            let b = usize::from(bins[p]);
                            out_hist[slot_offset + b].accumulate(gh);
                            out_counts[slot_offset + b] += 1;
                        }
                    }
                    if block_count > 0 {
                        reconstruct_most_freq_bin_from_hist(
                            "oracle_sparse_u16",
                            &mut out_hist[slot_offset..slot_offset + nb],
                            &mut out_counts[slot_offset..slot_offset + nb],
                            num_bins,
                            mfb,
                            block_count,
                            block_total,
                            || {
                                let mut acc = HistBin::zero();
                                for (&rid, &gh) in row_ids.iter().zip(grads.iter()) {
                                    if row_indices.binary_search(&rid).is_err() {
                                        acc.accumulate(gh);
                                    }
                                }
                                Ok(acc)
                            },
                        )
                        .unwrap();
                    }
                }
                RowMajorGroupSource::SparseU16 {
                    row_indices,
                    bins,
                    bundled_subs: Some(subs),
                    ..
                } => {
                    for &sub in subs {
                        if !is_feat_active(g, sub.slot_offset) {
                            continue;
                        }
                        let nb = usize::from(sub.num_bins);
                        let s = sub.slot_offset;
                        out_hist[s..s + nb].fill(HistBin::zero());
                        out_counts[s..s + nb].fill(0);
                        for (&rid, &gh) in row_ids.iter().zip(grads.iter()) {
                            let eb = row_indices.binary_search(&rid).map_or(0u16, |p| bins[p]);
                            let lb = decode_bundle_bin(eb, sub);
                            if lb != sub.most_freq_bin {
                                out_hist[s + usize::from(lb)].accumulate(gh);
                                out_counts[s + usize::from(lb)] += 1;
                            }
                        }
                        if block_count > 0 {
                            reconstruct_most_freq_bin_from_hist(
                                "oracle_bundled_sparse_u16",
                                &mut out_hist[s..s + nb],
                                &mut out_counts[s..s + nb],
                                sub.num_bins,
                                sub.most_freq_bin,
                                block_count,
                                block_total,
                                || {
                                    let mut acc = HistBin::zero();
                                    for (&rid, &gh) in row_ids.iter().zip(grads.iter()) {
                                        let eb = row_indices
                                            .binary_search(&rid)
                                            .map_or(0u16, |p| bins[p]);
                                        if decode_bundle_bin(eb, sub) == sub.most_freq_bin {
                                            acc.accumulate(gh);
                                        }
                                    }
                                    Ok(acc)
                                },
                            )
                            .unwrap();
                        }
                    }
                }
                _ => unreachable!("invalid test source"),
            }
        }
    }

    /// Simulates wave-of-`T` fixed-block deterministic reduction across `pool`.
    fn reduce_row_major_fixed_blocks(
        rmb: &RowMajorMultiValBin,
        indices: Option<&[u32]>,
        grads: &[GradHess],
        block_size: usize,
        pool: &ThreadPool,
    ) -> (Vec<HistBin>, Vec<u32>) {
        let n = grads.len();
        let total_bins = rmb.total_padded_bins();
        let mut out_h = vec![HistBin::zero(); total_bins];
        let mut out_c = vec![0u32; total_bins];
        if n == 0 {
            return (out_h, out_c);
        }

        let num_blocks = n.div_ceil(block_size);
        let n_threads = pool.num_threads();
        type LocalHistSlot = CacheLineAligned<Mutex<(Vec<HistBin>, Vec<u32>)>>;
        let mut local_slots: Vec<LocalHistSlot> = (0..n_threads)
            .map(|_| {
                CacheLineAligned::new(Mutex::new((
                    vec![HistBin::zero(); total_bins],
                    vec![0u32; total_bins],
                )))
            })
            .collect();

        let mut wave_start = 0usize;
        while wave_start < num_blocks {
            let wave_len = (num_blocks - wave_start).min(n_threads);
            pool.broadcast(|tid, _| {
                if tid < wave_len {
                    let b = wave_start + tid;
                    let start = b * block_size;
                    let end = (start + block_size).min(n);
                    let blk_grads = &grads[start..end];
                    let blk_total = compute_block_total(blk_grads);
                    let mut guard = local_slots[tid].lock().unwrap();
                    let (ref mut lh, ref mut lc) = *guard;
                    if let Some(idxs) = indices {
                        rmb.build_block_indexed(
                            &idxs[start..end],
                            blk_grads,
                            blk_total,
                            None,
                            None,
                            lh,
                            lc,
                        )
                        .unwrap();
                    } else {
                        rmb.build_block_contiguous(
                            start..end,
                            blk_grads,
                            blk_total,
                            None,
                            None,
                            lh,
                            lc,
                        )
                        .unwrap();
                    }
                }
            });
            for slot in local_slots.iter_mut().take(wave_len) {
                let guard = slot.lock().unwrap();
                let (ref lh, ref lc) = *guard;
                merge_histograms(
                    &mut out_h,
                    &mut out_c,
                    lh,
                    lc,
                    crate::kernels::KernelBackend::Scalar,
                )
                .unwrap();
            }
            wave_start += wave_len;
        }
        (out_h, out_c)
    }

    #[test]
    fn row_major_multi_val_bin_is_send_and_sync() {
        assert_send_sync::<RowMajorMultiValBin>();
        assert_send_sync::<RowMajorStorage>();
    }

    // M4-T12 (Part 1): Pure unbundled DenseU4 (odd & even rows) + DenseU8 branch-free fast path.
    #[test]
    fn dense_u8_pure_branch_free_fast_path_1t_4t_and_colwise_0ulp_parity() {
        #[cfg(miri)]
        const N: usize = 33; // intentionally odd for DenseU4 odd-tail coverage
        #[cfg(not(miri))]
        const N: usize = 5_125;

        let mut rng = Xoshiro256PlusPlus::from_seed(0x4C01_1001);
        let u4_a_raw: Vec<u8> = (0..N).map(|_| (rng.next_u64() % 16) as u8).collect();
        let u4_b_raw: Vec<u8> = (0..N).map(|_| (rng.next_u64() % 7) as u8).collect();
        let u4_a = pack_dense_u4(&u4_a_raw);
        let u4_b = pack_dense_u4(&u4_b_raw);
        let u8_a: Vec<u8> = (0..N).map(|_| (rng.next_u64() % 256) as u8).collect();
        let u8_b: Vec<u8> = (0..N).map(|_| (rng.next_u64() % 41) as u8).collect();
        let u8_c: Vec<u8> = (0..N).map(|_| (rng.next_u64() % 19) as u8).collect();

        // 5 groups -> exercises both 4-wide chunks and 1-wide remainder in `accumulate_dense_row_unmasked`.
        let sources = [
            RowMajorGroupSource::DenseU4 {
                num_rows: N,
                packed_bins: u4_a.as_slice(),
                num_bins: 16,
                slot_offset: 0,
            },
            RowMajorGroupSource::DenseU4 {
                num_rows: N,
                packed_bins: u4_b.as_slice(),
                num_bins: 7,
                slot_offset: 16,
            },
            RowMajorGroupSource::DenseU8 {
                bins: &u8_a,
                num_bins: 256,
                bundled_subs: None,
                slot_offset: 32,
            },
            RowMajorGroupSource::DenseU8 {
                bins: &u8_b,
                num_bins: 41,
                bundled_subs: None,
                slot_offset: 288,
            },
            RowMajorGroupSource::DenseU8 {
                bins: &u8_c,
                num_bins: 19,
                bundled_subs: None,
                slot_offset: 336,
            },
        ];
        let total_padded_bins = 368;

        let pool1 = ThreadPool::new(1).unwrap();
        let pool4 = ThreadPool::new(4).unwrap();
        let rmb_1t =
            RowMajorMultiValBin::try_from_sources(N, total_padded_bins, &sources, 0.7, &pool1)
                .unwrap();
        let rmb_4t =
            RowMajorMultiValBin::try_from_sources(N, total_padded_bins, &sources, 0.7, &pool4)
                .unwrap();

        assert_eq!(rmb_1t, rmb_4t);
        assert_eq!(rmb_1t.num_rows(), N);
        assert_eq!(rmb_1t.num_groups(), 5);
        assert_eq!(rmb_1t.total_padded_bins(), total_padded_bins);
        assert!(!rmb_1t.has_any_omitted_feature);
        assert_eq!(rmb_1t.storage_bytes(), N * 5);
        match rmb_1t.storage() {
            RowMajorStorage::DenseU8 { data, n_groups } => {
                assert_eq!(*n_groups, 5);
                assert_eq!(data.len(), N * 5);
                assert_eq!(data.as_ptr() as usize % 64, 0);
            }
            other => panic!("expected DenseU8, got {other:?}"),
        }

        let grads = gen_grads(N, 0x4C01_1002);
        let mut got_h = vec![HistBin::zero(); total_padded_bins];
        let mut got_c = vec![0u32; total_padded_bins];
        let mut exp_h = vec![HistBin::zero(); total_padded_bins];
        let mut exp_c = vec![0u32; total_padded_bins];

        // Contiguous full, odd sub-range, single row, and empty range.
        for range in [0..N, 1..N.saturating_sub(2), 5..6, 3..3] {
            let sub_g = &grads[range.clone()];
            let blk_tot = compute_block_total(sub_g);
            let row_ids: Vec<u32> = range.clone().map(|r| r as u32).collect();

            rmb_4t
                .build_block_contiguous(
                    range.clone(),
                    sub_g,
                    blk_tot,
                    None,
                    None,
                    &mut got_h,
                    &mut got_c,
                )
                .unwrap();
            colwise_det_block_oracle(
                &sources,
                total_padded_bins,
                &row_ids,
                sub_g,
                blk_tot,
                None,
                None,
                &mut exp_h,
                &mut exp_c,
            );
            assert_hist_bit_exact(&got_h, &got_c, &exp_h, &exp_c);
        }

        // Indexed: shuffled + bagged duplicate indices, with colsample_bytree masks.
        let mut bagged_indices = Vec::new();
        for i in 0..(N / 2 + 5) {
            bagged_indices.push(((i * 13 + 7) % N) as u32);
        }
        bagged_indices.push(0);
        bagged_indices.push(0);
        bagged_indices.push((N - 1) as u32);
        bagged_indices.push((N - 1) as u32);
        let ord_g: Vec<GradHess> = bagged_indices.iter().map(|&r| grads[r as usize]).collect();
        let blk_tot = compute_block_total(&ord_g);

        let active_groups = [0u32, 2, 4];
        let mask_024 = build_chunk_mask(total_padded_bins, &[(0, 16), (32, 256), (336, 19)]);
        let mask_24 = build_chunk_mask(total_padded_bins, &[(32, 256), (336, 19)]);

        for (ag, am) in [
            (None, None),
            (Some(active_groups.as_slice()), None),
            (None, Some(mask_024.as_slice())),
            (Some(active_groups.as_slice()), Some(mask_024.as_slice())),
            (Some(active_groups.as_slice()), Some(mask_24.as_slice())),
            (Some(&[][..]), None),
        ] {
            // Fill with non-zero sentinel so we verify inactive slots are untouched and active ones zeroed.
            got_h.fill(HistBin {
                sum_grad: 99.0,
                sum_hess: 88.0,
            });
            got_c.fill(77);
            exp_h.fill(HistBin {
                sum_grad: 99.0,
                sum_hess: 88.0,
            });
            exp_c.fill(77);

            rmb_4t
                .build_block_indexed(
                    &bagged_indices,
                    &ord_g,
                    blk_tot,
                    ag,
                    am,
                    &mut got_h,
                    &mut got_c,
                )
                .unwrap();
            colwise_det_block_oracle(
                &sources,
                total_padded_bins,
                &bagged_indices,
                &ord_g,
                blk_tot,
                ag,
                am,
                &mut exp_h,
                &mut exp_c,
            );
            assert_hist_bit_exact(&got_h, &got_c, &exp_h, &exp_c);
        }
    }

    // M4-T12 (Part 2): Mixed DenseU8 (`has_any_omitted_feature = true`) with sparse + bundled sources.
    #[test]
    fn dense_u8_mixed_omitted_sparse_and_bundled_0ulp_parity() {
        #[cfg(miri)]
        const N: usize = 36;
        #[cfg(not(miri))]
        const N: usize = 1_024;

        let mut rng = Xoshiro256PlusPlus::from_seed(0x4C02_2001);
        let u4_raw: Vec<u8> = (0..N).map(|_| (rng.next_u64() % 12) as u8).collect();
        let u4_packed = pack_dense_u4(&u4_raw);
        let u8_dense: Vec<u8> = (0..N).map(|_| (rng.next_u64() % 60) as u8).collect();

        // SparseU8 with mfb = 5 and missing_bin = 15 (num_bins = 16).
        let mut sp8_rows = AlignedVec::<u32, 64>::new();
        let mut sp8_bins = AlignedVec::<u8, 64>::new();
        for r in 0..N {
            if rng.next_u64().is_multiple_of(4) {
                let mut b = (rng.next_u64() % 16) as u8;
                if b == 5 {
                    b = 15; // missing_bin
                }
                sp8_rows.try_push(r as u32).unwrap();
                sp8_bins.try_push(b).unwrap();
            }
        }

        // Bundled DenseU8: 2 sub-features (fA: 8 bins, mfb=0; fB: 10 bins, mfb=9 == missing_bin).
        let subs_d8 = [
            RowMajorSubFeatureSpec {
                feature: 3,
                slot_offset: 96,
                bin_offset: 1,
                num_bins: 8,
                most_freq_bin: 0,
            },
            RowMajorSubFeatureSpec {
                feature: 4,
                slot_offset: 112,
                bin_offset: 8,
                num_bins: 10,
                most_freq_bin: 9,
            },
        ];
        let mut b_d8 = vec![0u8; N];
        for (r, slot) in b_d8.iter_mut().enumerate() {
            match r % 5 {
                0 => {
                    let lb = 1 + (rng.next_u64() % 7) as u16;
                    *slot = encode_bundle_bin(lb, subs_d8[0].bin_offset, subs_d8[0].most_freq_bin)
                        as u8;
                }
                2 => {
                    let lb = (rng.next_u64() % 9) as u16;
                    *slot = encode_bundle_bin(lb, subs_d8[1].bin_offset, subs_d8[1].most_freq_bin)
                        as u8;
                }
                _ => *slot = 0,
            }
        }

        // Bundled SparseU8: 2 sub-features (fC: 6 bins, mfb=3; fD: 5 bins, mfb=2).
        let subs_s8 = [
            RowMajorSubFeatureSpec {
                feature: 5,
                slot_offset: 128,
                bin_offset: 1,
                num_bins: 6,
                most_freq_bin: 3,
            },
            RowMajorSubFeatureSpec {
                feature: 6,
                slot_offset: 144,
                bin_offset: 6,
                num_bins: 5,
                most_freq_bin: 2,
            },
        ];
        let mut b_s8_rows = Vec::new();
        let mut b_s8_bins = Vec::new();
        for r in 0..N {
            if r % 6 == 1 {
                let mut lb = (rng.next_u64() % 6) as u16;
                if lb == 3 {
                    lb = 5;
                }
                b_s8_rows.push(r as u32);
                b_s8_bins.push(encode_bundle_bin(
                    lb,
                    subs_s8[0].bin_offset,
                    subs_s8[0].most_freq_bin,
                ) as u8);
            } else if r % 6 == 4 {
                let mut lb = (rng.next_u64() % 5) as u16;
                if lb == 2 {
                    lb = 4;
                }
                b_s8_rows.push(r as u32);
                b_s8_bins.push(encode_bundle_bin(
                    lb,
                    subs_s8[1].bin_offset,
                    subs_s8[1].most_freq_bin,
                ) as u8);
            }
        }

        let sources = [
            RowMajorGroupSource::DenseU4 {
                num_rows: N,
                packed_bins: u4_packed.as_slice(),
                num_bins: 12,
                slot_offset: 0,
            },
            RowMajorGroupSource::DenseU8 {
                bins: &u8_dense,
                num_bins: 60,
                bundled_subs: None,
                slot_offset: 16,
            },
            RowMajorGroupSource::SparseU8 {
                num_rows: N,
                row_indices: sp8_rows.as_slice(),
                bins: sp8_bins.as_slice(),
                num_bins: 16,
                unbundled: Some((5, 80)),
                bundled_subs: None,
            },
            RowMajorGroupSource::DenseU8 {
                bins: &b_d8,
                num_bins: 17,
                bundled_subs: Some(&subs_d8),
                slot_offset: 0,
            },
            RowMajorGroupSource::SparseU8 {
                num_rows: N,
                row_indices: &b_s8_rows,
                bins: &b_s8_bins,
                num_bins: 10,
                unbundled: None,
                bundled_subs: Some(&subs_s8),
            },
        ];
        let total_padded_bins = 160;
        let pool1 = ThreadPool::new(1).unwrap();
        let pool4 = ThreadPool::new(4).unwrap();

        let rmb_1t =
            RowMajorMultiValBin::try_from_sources(N, total_padded_bins, &sources, 0.95, &pool1)
                .unwrap();
        let rmb_4t =
            RowMajorMultiValBin::try_from_sources(N, total_padded_bins, &sources, 0.95, &pool4)
                .unwrap();
        assert_eq!(rmb_1t, rmb_4t);
        assert!(matches!(rmb_4t.storage(), RowMajorStorage::DenseU8 { .. }));
        assert!(rmb_4t.has_any_omitted_feature);

        let grads = gen_grads(N, 0x4C02_2002);
        let blk_tot = compute_block_total(&grads);
        let mut got_h = vec![HistBin::zero(); total_padded_bins];
        let mut got_c = vec![0u32; total_padded_bins];
        let mut exp_h = vec![HistBin::zero(); total_padded_bins];
        let mut exp_c = vec![0u32; total_padded_bins];

        // Full contiguous + cross-check SparseU8 directly against `kernels::build_histogram_sparse_contiguous`.
        let all_ids: Vec<u32> = (0..N as u32).collect();
        rmb_4t
            .build_block_contiguous(0..N, &grads, blk_tot, None, None, &mut got_h, &mut got_c)
            .unwrap();
        colwise_det_block_oracle(
            &sources,
            total_padded_bins,
            &all_ids,
            &grads,
            blk_tot,
            None,
            None,
            &mut exp_h,
            &mut exp_c,
        );
        assert_hist_bit_exact(&got_h, &got_c, &exp_h, &exp_c);

        let sp8_col =
            FeatureColumn::try_new_sparse_u8(N, 16, sp8_rows.clone(), sp8_bins.clone(), 5).unwrap();
        let mut sp8_h = vec![HistBin::zero(); 16];
        let mut sp8_c = vec![0u32; 16];
        build_histogram_sparse_contiguous(
            &sp8_col,
            16,
            0..N,
            &grads,
            blk_tot,
            &mut sp8_h,
            &mut sp8_c,
        )
        .unwrap();
        // Verify non-mfb bins match `build_histogram_sparse_contiguous` bit-for-bit, and mfb matches within <= 1 ULP
        // (note: `build_histogram_sparse_contiguous` accumulates `non_mfb_sum` in row order, whereas
        // deterministic block reconstruction sums `non_mfb_sum` in ascending bin order).
        for b in 0..16 {
            assert_eq!(got_c[80 + b], sp8_c[b]);
            if b != 5 {
                assert_eq!(
                    got_h[80 + b].sum_grad.to_bits(),
                    sp8_h[b].sum_grad.to_bits()
                );
                assert_eq!(
                    got_h[80 + b].sum_hess.to_bits(),
                    sp8_h[b].sum_hess.to_bits()
                );
            } else {
                assert!((got_h[80 + b].sum_grad - sp8_h[b].sum_grad).abs() <= 1e-10);
                assert!((got_h[80 + b].sum_hess - sp8_h[b].sum_hess).abs() <= 1e-10);
            }
        }

        // Partial bundle sub-feature masking: enable only sub0 of bundle 3 (slot 96) and sub1 of bundle 4 (slot 144).
        let active_groups = [2u32, 3, 4];
        let mask_partial_bundle =
            build_chunk_mask(total_padded_bins, &[(80, 16), (96, 8), (144, 5)]);
        let shuf_idx: Vec<u32> = (0..N)
            .map(|i| ((i * 11 + 3) % N) as u32)
            .chain([0u32, 0, 5, 5])
            .collect();
        let shuf_g: Vec<GradHess> = shuf_idx.iter().map(|&r| grads[r as usize]).collect();
        let shuf_tot = compute_block_total(&shuf_g);

        got_h.fill(HistBin::zero());
        got_c.fill(0);
        exp_h.fill(HistBin::zero());
        exp_c.fill(0);
        rmb_4t
            .build_block_indexed(
                &shuf_idx,
                &shuf_g,
                shuf_tot,
                Some(&active_groups),
                Some(&mask_partial_bundle),
                &mut got_h,
                &mut got_c,
            )
            .unwrap();
        colwise_det_block_oracle(
            &sources,
            total_padded_bins,
            &shuf_idx,
            &shuf_g,
            shuf_tot,
            Some(&active_groups),
            Some(&mask_partial_bundle),
            &mut exp_h,
            &mut exp_c,
        );
        assert_hist_bit_exact(&got_h, &got_c, &exp_h, &exp_c);
        // Confirm masked-out sibling sub-features (slot 112 and slot 128) remained untouched (zero).
        assert!(got_c[112..122].iter().all(|&c| c == 0));
        assert!(got_c[128..134].iter().all(|&c| c == 0));
    }

    // M4-T12 (Part 3): DenseU16 (`max_group_bins > 256` & `overall_omitted_rate < sparse_threshold`).
    #[test]
    fn dense_u16_mixed_sources_with_omitted_mfb_missing_and_bundled_0ulp_parity() {
        #[cfg(miri)]
        const N: usize = 35;
        #[cfg(not(miri))]
        const N: usize = 1_500;

        let mut rng = Xoshiro256PlusPlus::from_seed(0x4C03_3001);
        let u4_raw: Vec<u8> = (0..N).map(|_| (rng.next_u64() % 16) as u8).collect();
        let u4_packed = pack_dense_u4(&u4_raw);
        let u16_dense: Vec<u16> = (0..N).map(|_| (rng.next_u64() % 400) as u16).collect();

        // SparseU16 with mfb = 319 == missing_bin (num_bins = 320).
        let mut sp16_rows = Vec::new();
        let mut sp16_bins = Vec::new();
        for r in 0..N {
            if rng.next_u64().is_multiple_of(5) {
                sp16_rows.push(r as u32);
                sp16_bins.push((rng.next_u64() % 319) as u16);
            }
        }

        // Bundled DenseU16: 2 sub-features (num_bins = 280 + 40 -> total_bins = 1 + 279 + 39 = 319 > 256).
        let subs_d16 = [
            RowMajorSubFeatureSpec {
                feature: 3,
                slot_offset: 752,
                bin_offset: 1,
                num_bins: 280,
                most_freq_bin: 12,
            },
            RowMajorSubFeatureSpec {
                feature: 4,
                slot_offset: 1040,
                bin_offset: 280,
                num_bins: 40,
                most_freq_bin: 39,
            },
        ];
        let mut b_d16 = vec![0u16; N];
        for (r, slot) in b_d16.iter_mut().enumerate() {
            match r % 4 {
                0 => {
                    let mut lb = (rng.next_u64() % 280) as u16;
                    if lb == 12 {
                        lb = 279;
                    }
                    *slot =
                        encode_bundle_bin(lb, subs_d16[0].bin_offset, subs_d16[0].most_freq_bin);
                }
                2 => {
                    let lb = (rng.next_u64() % 39) as u16;
                    *slot =
                        encode_bundle_bin(lb, subs_d16[1].bin_offset, subs_d16[1].most_freq_bin);
                }
                _ => *slot = 0,
            }
        }

        let sources = [
            RowMajorGroupSource::DenseU4 {
                num_rows: N,
                packed_bins: u4_packed.as_slice(),
                num_bins: 16,
                slot_offset: 0,
            },
            RowMajorGroupSource::DenseU16 {
                bins: &u16_dense,
                num_bins: 400,
                bundled_subs: None,
                slot_offset: 16,
            },
            RowMajorGroupSource::SparseU16 {
                num_rows: N,
                row_indices: &sp16_rows,
                bins: &sp16_bins,
                num_bins: 320,
                unbundled: Some((319, 432)),
                bundled_subs: None,
            },
            RowMajorGroupSource::DenseU16 {
                bins: &b_d16,
                num_bins: 319,
                bundled_subs: Some(&subs_d16),
                slot_offset: 0,
            },
        ];
        let total_padded_bins = 1088;

        let pool1 = ThreadPool::new(1).unwrap();
        let pool4 = ThreadPool::new(4).unwrap();
        let rmb_1t =
            RowMajorMultiValBin::try_from_sources(N, total_padded_bins, &sources, 0.95, &pool1)
                .unwrap();
        let rmb_4t =
            RowMajorMultiValBin::try_from_sources(N, total_padded_bins, &sources, 0.95, &pool4)
                .unwrap();
        assert_eq!(rmb_1t, rmb_4t);
        assert_eq!(rmb_4t.storage_bytes(), N * 4 * 2);
        match rmb_4t.storage() {
            RowMajorStorage::DenseU16 { data, n_groups } => {
                assert_eq!(*n_groups, 4);
                assert_eq!(data.len(), N * 4);
                assert_eq!(data.as_ptr() as usize % 64, 0);
            }
            other => panic!("expected DenseU16, got {other:?}"),
        }

        let grads = gen_grads(N, 0x4C03_3002);
        let mut got_h = vec![HistBin::zero(); total_padded_bins];
        let mut got_c = vec![0u32; total_padded_bins];
        let mut exp_h = vec![HistBin::zero(); total_padded_bins];
        let mut exp_c = vec![0u32; total_padded_bins];

        // Contiguous slice.
        let r = 3..N - 2;
        let sub_g = &grads[r.clone()];
        let sub_ids: Vec<u32> = r.clone().map(|x| x as u32).collect();
        let tot = compute_block_total(sub_g);
        rmb_4t
            .build_block_contiguous(r, sub_g, tot, None, None, &mut got_h, &mut got_c)
            .unwrap();
        colwise_det_block_oracle(
            &sources,
            total_padded_bins,
            &sub_ids,
            sub_g,
            tot,
            None,
            None,
            &mut exp_h,
            &mut exp_c,
        );
        assert_hist_bit_exact(&got_h, &got_c, &exp_h, &exp_c);

        // Indexed with shuffled + bagged duplicates and single-sub-feature mask inside bundle.
        let idxs: Vec<u32> = [N - 1, 2, 2, 0, 7, 1, 7, N / 2, 0]
            .into_iter()
            .map(|x| x as u32)
            .collect();
        let ord_g: Vec<GradHess> = idxs.iter().map(|&i| grads[i as usize]).collect();
        let ord_tot = compute_block_total(&ord_g);
        let mask = build_chunk_mask(total_padded_bins, &[(16, 400), (1040, 40)]);
        got_h.fill(HistBin::zero());
        got_c.fill(0);
        exp_h.fill(HistBin::zero());
        exp_c.fill(0);
        rmb_4t
            .build_block_indexed(
                &idxs,
                &ord_g,
                ord_tot,
                Some(&[1, 3]),
                Some(&mask),
                &mut got_h,
                &mut got_c,
            )
            .unwrap();
        colwise_det_block_oracle(
            &sources,
            total_padded_bins,
            &idxs,
            &ord_g,
            ord_tot,
            Some(&[1, 3]),
            Some(&mask),
            &mut exp_h,
            &mut exp_c,
        );
        assert_hist_bit_exact(&got_h, &got_c, &exp_h, &exp_c);
    }

    // M4-T12 (Part 4): SparseU16 CSR with non-sorted source slots + colsample_bytree masks.
    #[test]
    fn sparse_u16_mixed_sources_unsorted_slots_and_colsample_mask_0ulp_parity() {
        #[cfg(miri)]
        const N: usize = 40;
        #[cfg(not(miri))]
        const N: usize = 2_048;

        let mut rng = Xoshiro256PlusPlus::from_seed(0x4C04_4001);
        let u4_raw: Vec<u8> = (0..N).map(|_| (rng.next_u64() % 8) as u8).collect();
        let u4_packed = pack_dense_u4(&u4_raw);

        // 4 sparse groups + 1 bundled sparse + 1 DenseU4 -> overall omitted rate > 0.70.
        let mut sp_rows = [Vec::new(), Vec::new(), Vec::new()];
        let mut sp_bins8 = [Vec::new(), Vec::new()];
        let mut sp_bins16 = Vec::new();
        for r in 0..N {
            if rng.next_u64().is_multiple_of(10) {
                let mut b = (rng.next_u64() % 20) as u8;
                if b == 4 {
                    b = 19;
                }
                sp_rows[0].push(r as u32);
                sp_bins8[0].push(b);
            }
            if rng.next_u64().is_multiple_of(12) {
                let b = 1 + (rng.next_u64() % 30) as u8;
                sp_rows[1].push(r as u32);
                sp_bins8[1].push(b);
            }
            if rng.next_u64().is_multiple_of(15) {
                let mut b = (rng.next_u64() % 300) as u16;
                if b == 100 {
                    b = 299;
                }
                sp_rows[2].push(r as u32);
                sp_bins16.push(b);
            }
        }

        let subs_s16 = [
            RowMajorSubFeatureSpec {
                feature: 10,
                slot_offset: 32,
                bin_offset: 1,
                num_bins: 10,
                most_freq_bin: 0,
            },
            RowMajorSubFeatureSpec {
                feature: 11,
                slot_offset: 48,
                bin_offset: 10,
                num_bins: 270,
                most_freq_bin: 269,
            },
        ];
        let mut b_rows = Vec::new();
        let mut b_bins = Vec::new();
        for r in 0..N {
            if r % 14 == 0 {
                let lb = 1 + (rng.next_u64() % 9) as u16;
                b_rows.push(r as u32);
                b_bins.push(encode_bundle_bin(
                    lb,
                    subs_s16[0].bin_offset,
                    subs_s16[0].most_freq_bin,
                ));
            } else if r % 14 == 7 {
                let lb = (rng.next_u64() % 269) as u16;
                b_rows.push(r as u32);
                b_bins.push(encode_bundle_bin(
                    lb,
                    subs_s16[1].bin_offset,
                    subs_s16[1].most_freq_bin,
                ));
            }
        }

        // Intentionally provide sources in NON-sorted `slot_offset` order so CSR per-row sorting runs.
        let sources = [
            RowMajorGroupSource::SparseU16 {
                num_rows: N,
                row_indices: &sp_rows[2],
                bins: &sp_bins16,
                num_bins: 300,
                unbundled: Some((100, 416)),
                bundled_subs: None,
            },
            RowMajorGroupSource::DenseU4 {
                num_rows: N,
                packed_bins: u4_packed.as_slice(),
                num_bins: 8,
                slot_offset: 0,
            },
            RowMajorGroupSource::SparseU8 {
                num_rows: N,
                row_indices: &sp_rows[0],
                bins: &sp_bins8[0],
                num_bins: 20,
                unbundled: Some((4, 336)),
                bundled_subs: None,
            },
            RowMajorGroupSource::SparseU16 {
                num_rows: N,
                row_indices: &b_rows,
                bins: &b_bins,
                num_bins: 279,
                unbundled: None,
                bundled_subs: Some(&subs_s16),
            },
            RowMajorGroupSource::SparseU8 {
                num_rows: N,
                row_indices: &sp_rows[1],
                bins: &sp_bins8[1],
                num_bins: 31,
                unbundled: Some((0, 368)),
                bundled_subs: None,
            },
        ];
        let total_padded_bins = 736;

        let pool1 = ThreadPool::new(1).unwrap();
        let pool4 = ThreadPool::new(4).unwrap();
        let rmb_1t =
            RowMajorMultiValBin::try_from_sources(N, total_padded_bins, &sources, 0.70, &pool1)
                .unwrap();
        let rmb_4t =
            RowMajorMultiValBin::try_from_sources(N, total_padded_bins, &sources, 0.70, &pool4)
                .unwrap();
        assert_eq!(rmb_1t, rmb_4t);

        match rmb_4t.storage() {
            RowMajorStorage::SparseU16 { row_ptr, entries } => {
                assert_eq!(row_ptr.len(), N + 1);
                assert_eq!(row_ptr.as_ptr() as usize % 64, 0);
                assert_eq!(entries.as_ptr() as usize % 64, 0);
                assert_eq!(
                    rmb_4t.storage_bytes(),
                    row_ptr.len() * 4 + entries.len() * 2
                );
                // Verify every row's CSR entries are strictly ascending `slot_bin`.
                for r in 0..N {
                    let s = row_ptr[r] as usize;
                    let e = row_ptr[r + 1] as usize;
                    for pair in entries[s..e].windows(2) {
                        assert!(
                            pair[0] < pair[1],
                            "row {r} CSR entries not strictly ascending"
                        );
                    }
                }
            }
            other => panic!("expected SparseU16, got {other:?}"),
        }

        let grads = gen_grads(N, 0x4C04_4002);
        let mut got_h = vec![HistBin::zero(); total_padded_bins];
        let mut got_c = vec![0u32; total_padded_bins];
        let mut exp_h = vec![HistBin::zero(); total_padded_bins];
        let mut exp_c = vec![0u32; total_padded_bins];

        // Test all filtering combinations on both contiguous & shuffled+bagged indexed blocks.
        let idxs: Vec<u32> = (0..(N / 2))
            .map(|i| ((i * 7 + 5) % N) as u32)
            .chain([0u32, 0, 14, 14, (N - 1) as u32])
            .collect();
        let ord_g: Vec<GradHess> = idxs.iter().map(|&r| grads[r as usize]).collect();
        let ord_tot = compute_block_total(&ord_g);

        let ag_sub = [0u32, 1, 3];
        let mask_consistent = build_chunk_mask(total_padded_bins, &[(416, 300), (0, 8), (48, 270)]);
        // Broader mask includes group 2 (slot 336) which is NOT in `ag_sub` -> exercises intersection!
        let mask_broader = build_chunk_mask(
            total_padded_bins,
            &[(416, 300), (0, 8), (336, 20), (48, 270)],
        );
        let mask_empty = build_chunk_mask(total_padded_bins, &[]);

        for (ag, am) in [
            (None, None),
            (Some(ag_sub.as_slice()), None),
            (None, Some(mask_consistent.as_slice())),
            (Some(ag_sub.as_slice()), Some(mask_consistent.as_slice())),
            (Some(ag_sub.as_slice()), Some(mask_broader.as_slice())),
            (Some(&[][..]), None),
            (None, Some(mask_empty.as_slice())),
        ] {
            got_h.fill(HistBin::zero());
            got_c.fill(0);
            exp_h.fill(HistBin::zero());
            exp_c.fill(0);
            rmb_4t
                .build_block_indexed(&idxs, &ord_g, ord_tot, ag, am, &mut got_h, &mut got_c)
                .unwrap();
            colwise_det_block_oracle(
                &sources,
                total_padded_bins,
                &idxs,
                &ord_g,
                ord_tot,
                ag,
                am,
                &mut exp_h,
                &mut exp_c,
            );
            assert_hist_bit_exact(&got_h, &got_c, &exp_h, &exp_c);

            // Also verify contiguous slice under the exact same filter.
            let c_range = 2..N - 3;
            let c_g = &grads[c_range.clone()];
            let c_tot = compute_block_total(c_g);
            let c_ids: Vec<u32> = c_range.clone().map(|x| x as u32).collect();
            got_h.fill(HistBin::zero());
            got_c.fill(0);
            exp_h.fill(HistBin::zero());
            exp_c.fill(0);
            rmb_4t
                .build_block_contiguous(c_range, c_g, c_tot, ag, am, &mut got_h, &mut got_c)
                .unwrap();
            colwise_det_block_oracle(
                &sources,
                total_padded_bins,
                &c_ids,
                c_g,
                c_tot,
                ag,
                am,
                &mut exp_h,
                &mut exp_c,
            );
            assert_hist_bit_exact(&got_h, &got_c, &exp_h, &exp_c);
        }
    }

    // M4-T12 (Part 5): SparseU32 forced via `total_padded_bins > 65_535` (with actual slot_bins >= 65_536).
    #[test]
    fn sparse_u32_forced_by_total_padded_bins_gt_65535_0ulp_parity() {
        #[cfg(miri)]
        const N: usize = 16;
        #[cfg(not(miri))]
        const N: usize = 256;

        let total_padded_bins = 65_568; // > 65_535, multiple of 16 -> 4,098 chunks -> 65 mask words (> STACK_MASK_WORDS!)
        let sp0_rows: Vec<u32> = (0..N as u32).step_by(5).collect();
        let sp0_bins: Vec<u8> = sp0_rows.iter().map(|&r| ((r % 7) + 1) as u8).collect();

        let subs_hi = [
            RowMajorSubFeatureSpec {
                feature: 1,
                slot_offset: 65_536, // genuinely > u16::MAX!
                bin_offset: 1,
                num_bins: 10,
                most_freq_bin: 4,
            },
            RowMajorSubFeatureSpec {
                feature: 2,
                slot_offset: 65_552,
                bin_offset: 10,
                num_bins: 12,
                most_freq_bin: 0,
            },
        ];
        let mut b_rows = Vec::new();
        let mut b_bins = Vec::new();
        for r in 0..N {
            if r % 6 == 1 {
                b_rows.push(r as u32);
                let lb = ((r % 9) as u16) + u16::from((r % 9) >= 4);
                b_bins.push(encode_bundle_bin(
                    lb,
                    subs_hi[0].bin_offset,
                    subs_hi[0].most_freq_bin,
                ));
            } else if r % 6 == 3 {
                b_rows.push(r as u32);
                let lb = 1 + (r % 11) as u16;
                b_bins.push(encode_bundle_bin(
                    lb,
                    subs_hi[1].bin_offset,
                    subs_hi[1].most_freq_bin,
                ));
            }
        }

        let sources = [
            RowMajorGroupSource::SparseU8 {
                num_rows: N,
                row_indices: &sp0_rows,
                bins: &sp0_bins,
                num_bins: 10,
                unbundled: Some((0, 0)),
                bundled_subs: None,
            },
            RowMajorGroupSource::SparseU16 {
                num_rows: N,
                row_indices: &b_rows,
                bins: &b_bins,
                num_bins: 21,
                unbundled: None,
                bundled_subs: Some(&subs_hi),
            },
        ];

        let pool1 = ThreadPool::new(1).unwrap();
        let pool4 = ThreadPool::new(4).unwrap();
        let rmb_1t =
            RowMajorMultiValBin::try_from_sources(N, total_padded_bins, &sources, 0.5, &pool1)
                .unwrap();
        let rmb_4t =
            RowMajorMultiValBin::try_from_sources(N, total_padded_bins, &sources, 0.5, &pool4)
                .unwrap();
        assert_eq!(rmb_1t, rmb_4t);

        match rmb_4t.storage() {
            RowMajorStorage::SparseU32 { row_ptr, entries } => {
                assert_eq!(row_ptr.len(), N + 1);
                assert_eq!(row_ptr.as_ptr() as usize % 64, 0);
                assert_eq!(entries.as_ptr() as usize % 64, 0);
                assert_eq!(
                    rmb_4t.storage_bytes(),
                    row_ptr.len() * 8 + entries.len() * 4
                );
                assert!(entries.iter().any(|&sb| sb >= 65_536));
            }
            other => panic!("expected SparseU32, got {other:?}"),
        }

        let grads = gen_grads(N, 0x4C05_5001);
        let blk_tot = compute_block_total(&grads);
        let mut got_h = AlignedVec::<HistBin, 64>::try_zeroed(total_padded_bins).unwrap();
        let mut got_c = AlignedVec::<u32, 64>::try_zeroed(total_padded_bins).unwrap();
        let mut exp_h = AlignedVec::<HistBin, 64>::try_zeroed(total_padded_bins).unwrap();
        let mut exp_c = AlignedVec::<u32, 64>::try_zeroed(total_padded_bins).unwrap();

        // Contiguous full unmasked.
        let all_ids: Vec<u32> = (0..N as u32).collect();
        rmb_4t
            .build_block_contiguous(0..N, &grads, blk_tot, None, None, &mut got_h, &mut got_c)
            .unwrap();
        colwise_det_block_oracle(
            &sources,
            total_padded_bins,
            &all_ids,
            &grads,
            blk_tot,
            None,
            None,
            &mut exp_h,
            &mut exp_c,
        );
        // Check active slot ranges (fast under Miri too).
        for &(s, nb) in &[(0usize, 10usize), (65_536, 10), (65_552, 12)] {
            assert_hist_bit_exact(
                &got_h[s..s + nb],
                &got_c[s..s + nb],
                &exp_h[s..s + nb],
                &exp_c[s..s + nb],
            );
        }

        // Indexed with `active_groups` alone (exercises `SparseFilter::MaskAndGroups` since 65 > 64 words!)
        // AND with intersecting broader mask.
        let idxs: Vec<u32> = [N - 1, 1, 1, 3, 0, 5, 3]
            .into_iter()
            .map(|x| x as u32)
            .collect();
        let ord_g: Vec<GradHess> = idxs.iter().map(|&r| grads[r as usize]).collect();
        let ord_tot = compute_block_total(&ord_g);
        let mask_both = build_chunk_mask(total_padded_bins, &[(0, 10), (65_536, 10)]);

        for (ag, am) in [
            (Some(&[1u32][..]), None),
            (Some(&[1u32][..]), Some(mask_both.as_slice())),
            (None, Some(mask_both.as_slice())),
        ] {
            for &(s, nb) in &[(0usize, 10usize), (65_536, 10), (65_552, 12)] {
                got_h[s..s + nb].fill(HistBin::zero());
                got_c[s..s + nb].fill(0);
                exp_h[s..s + nb].fill(HistBin::zero());
                exp_c[s..s + nb].fill(0);
            }
            rmb_4t
                .build_block_indexed(&idxs, &ord_g, ord_tot, ag, am, &mut got_h, &mut got_c)
                .unwrap();
            colwise_det_block_oracle(
                &sources,
                total_padded_bins,
                &idxs,
                &ord_g,
                ord_tot,
                ag,
                am,
                &mut exp_h,
                &mut exp_c,
            );
            for &(s, nb) in &[(0usize, 10usize), (65_536, 10), (65_552, 12)] {
                assert_hist_bit_exact(
                    &got_h[s..s + nb],
                    &got_c[s..s + nb],
                    &exp_h[s..s + nb],
                    &exp_c[s..s + nb],
                );
            }
        }
    }

    // M4-T12 (Part 6): All-empty sparse table (`total_non_omitted == 0`) reconstructs full `block_total`.
    #[test]
    fn sparse_all_empty_zero_nnz_reconstructs_full_block_total() {
        const N: usize = 12;
        let sources = [
            RowMajorGroupSource::SparseU8 {
                num_rows: N,
                row_indices: &[],
                bins: &[],
                num_bins: 6,
                unbundled: Some((3, 0)),
                bundled_subs: None,
            },
            RowMajorGroupSource::SparseU16 {
                num_rows: N,
                row_indices: &[],
                bins: &[],
                num_bins: 300,
                unbundled: Some((299, 16)),
                bundled_subs: None,
            },
        ];
        let total_padded_bins = 320;
        let pool = ThreadPool::new(2).unwrap();
        let rmb = RowMajorMultiValBin::try_from_sources(N, total_padded_bins, &sources, 0.7, &pool)
            .unwrap();
        match rmb.storage() {
            RowMajorStorage::SparseU16 { row_ptr, entries } => {
                assert_eq!(row_ptr.len(), N + 1);
                assert!(entries.is_empty());
            }
            other => panic!("expected SparseU16, got {other:?}"),
        }
        let grads = gen_grads(N, 0x4C06_6001);
        let tot = compute_block_total(&grads);
        let mut h = vec![HistBin::zero(); total_padded_bins];
        let mut c = vec![0u32; total_padded_bins];
        rmb.build_block_contiguous(0..N, &grads, tot, None, None, &mut h, &mut c)
            .unwrap();
        assert_eq!(c[3], N as u32);
        assert_eq!(h[3].sum_grad.to_bits(), tot.sum_grad.to_bits());
        assert_eq!(h[3].sum_hess.to_bits(), tot.sum_hess.to_bits());
        assert_eq!(c[16 + 299], N as u32);
        assert_eq!(h[16 + 299].sum_grad.to_bits(), tot.sum_grad.to_bits());
        assert_eq!(h[16 + 299].sum_hess.to_bits(), tot.sum_hess.to_bits());
    }

    // M4-T12 (Part 7): Extreme `2^30` & `2^55` gradient/Hessian cancellation fallback across all
    // 4 storage modes (DenseU8 mixed, DenseU16 mixed, SparseU16, SparseU32).
    #[test]
    fn cancellation_fallback_extreme_gradients_across_all_storage_modes() {
        const N: usize = 8;
        // Row 0 & Row 1 carry huge non-mfb values (+2^55 / +1e12 hessian), rows 2..8 carry small
        // mfb values (1.0 grad, 1e-4 hess) that naive `block_total - non_mfb_sum` would wipe out!
        let grads = [
            GradHess::new(36_028_797_018_963_968.0_f32, 1.0e12_f32), // 2^55
            GradHess::new(1_073_741_824.0_f32, 1.0e12_f32),          // 2^30
            GradHess::new(1.25_f32, 1.0e-4_f32),
            GradHess::new(-0.5_f32, 2.0e-4_f32),
            GradHess::new(0.75_f32, 3.0e-4_f32),
            GradHess::new(0.125_f32, 4.0e-4_f32),
            GradHess::new(2.0_f32, 5.0e-4_f32),
            GradHess::new(-0.25_f32, 6.0e-4_f32),
        ];
        let blk_tot = compute_block_total(&grads);

        // Verify naive subtraction actually cancels completely on rows 2..8!
        let mut naive_non_mfb = HistBin::zero();
        naive_non_mfb.accumulate(grads[0]);
        naive_non_mfb.accumulate(grads[1]);
        let naive_diff = HistBin::subtract(blk_tot, naive_non_mfb);
        assert!(check_bin_cancellation(blk_tot, naive_non_mfb, naive_diff));

        let mut exact_mfb_2_8 = HistBin::zero();
        for &gh in &grads[2..8] {
            exact_mfb_2_8.accumulate(gh);
        }

        let sp_rows = [0u32, 1];
        let sp_bins8 = [1u8, 2];
        let sp_bins16 = [260u16, 261];
        let subs_8 = [
            RowMajorSubFeatureSpec {
                feature: 1,
                slot_offset: 16,
                bin_offset: 1,
                num_bins: 5,
                most_freq_bin: 3,
            },
            RowMajorSubFeatureSpec {
                feature: 2,
                slot_offset: 32,
                bin_offset: 5,
                num_bins: 5,
                most_freq_bin: 0,
            },
        ];
        let b_bins8 = [
            encode_bundle_bin(1, 1, 3) as u8, // row 0 -> sub 0 non-mfb
            encode_bundle_bin(2, 5, 0) as u8, // row 1 -> sub 1 non-mfb
        ];
        let b_dense8 = [b_bins8[0], b_bins8[1], 0, 0, 0, 0, 0, 0];

        let pool = ThreadPool::new(2).unwrap();

        // 1. DenseU8 mixed (sparse_threshold = 0.99 forces DenseU8).
        {
            let sources = [
                RowMajorGroupSource::SparseU8 {
                    num_rows: N,
                    row_indices: &sp_rows,
                    bins: &sp_bins8,
                    num_bins: 6,
                    unbundled: Some((4, 0)),
                    bundled_subs: None,
                },
                RowMajorGroupSource::DenseU8 {
                    bins: &b_dense8,
                    num_bins: 9,
                    bundled_subs: Some(&subs_8),
                    slot_offset: 0,
                },
            ];
            let rmb = RowMajorMultiValBin::try_from_sources(N, 48, &sources, 0.99, &pool).unwrap();
            assert!(matches!(rmb.storage(), RowMajorStorage::DenseU8 { .. }));
            let mut h = vec![HistBin::zero(); 48];
            let mut c = vec![0u32; 48];
            rmb.build_block_contiguous(0..N, &grads, blk_tot, None, None, &mut h, &mut c)
                .unwrap();
            assert_eq!(c[4], 6);
            assert_eq!(h[4].sum_grad.to_bits(), exact_mfb_2_8.sum_grad.to_bits());
            assert_eq!(h[4].sum_hess.to_bits(), exact_mfb_2_8.sum_hess.to_bits());
            assert!(h[4].sum_hess > 0.0);

            // Check bundled sub 0 (row 0 = 2^55 is non-mfb, rows 1..8 have 2^30 -> ratio 2^25 > 2^20
            // triggers exact cancellation fallback!).
            let mut exact_sub0 = HistBin::zero();
            for &gh in &grads[1..8] {
                exact_sub0.accumulate(gh);
            }
            assert_eq!(c[16 + 3], 7);
            assert_eq!(h[16 + 3].sum_grad.to_bits(), exact_sub0.sum_grad.to_bits());
            assert_eq!(h[16 + 3].sum_hess.to_bits(), exact_sub0.sum_hess.to_bits());

            // Check full 0-ULP parity across ALL bins (including sub 1 where row 0's 2^55 stays in
            // mfb so no cancellation fires and subtraction stays within <= 1 ULP of direct sum!).
            let mut exp_h = vec![HistBin::zero(); 48];
            let mut exp_c = vec![0u32; 48];
            let all_ids: Vec<u32> = (0..N as u32).collect();
            colwise_det_block_oracle(
                &sources, 48, &all_ids, &grads, blk_tot, None, None, &mut exp_h, &mut exp_c,
            );
            assert_hist_bit_exact(&h, &c, &exp_h, &exp_c);
            let mut exact_sub1 = HistBin::zero();
            exact_sub1.accumulate(grads[0]);
            for &gh in &grads[2..8] {
                exact_sub1.accumulate(gh);
            }
            assert_eq!(c[32], 7);
            assert_eq!(h[32].sum_grad.to_bits(), exact_sub1.sum_grad.to_bits());
            assert!(
                h[32]
                    .sum_hess
                    .to_bits()
                    .abs_diff(exact_sub1.sum_hess.to_bits())
                    <= 1
            );
        }

        // 2. DenseU16 mixed (max_group_bins = 300 > 256, sparse_threshold = 0.99).
        {
            let sources = [RowMajorGroupSource::SparseU16 {
                num_rows: N,
                row_indices: &sp_rows,
                bins: &sp_bins16,
                num_bins: 300,
                unbundled: Some((10, 0)),
                bundled_subs: None,
            }];
            let rmb = RowMajorMultiValBin::try_from_sources(N, 304, &sources, 0.99, &pool).unwrap();
            assert!(matches!(rmb.storage(), RowMajorStorage::DenseU16 { .. }));
            let mut h = vec![HistBin::zero(); 304];
            let mut c = vec![0u32; 304];
            let shuf = [2u32, 0, 5, 1, 7, 2, 3, 4];
            let ord_g: Vec<GradHess> = shuf.iter().map(|&r| grads[r as usize]).collect();
            let ord_tot = compute_block_total(&ord_g);
            rmb.build_block_indexed(&shuf, &ord_g, ord_tot, None, None, &mut h, &mut c)
                .unwrap();
            let mut exp_h = vec![HistBin::zero(); 304];
            let mut exp_c = vec![0u32; 304];
            colwise_det_block_oracle(
                &sources, 304, &shuf, &ord_g, ord_tot, None, None, &mut exp_h, &mut exp_c,
            );
            assert_hist_bit_exact(&h, &c, &exp_h, &exp_c);
            assert!(h[10].sum_hess > 0.0);
        }

        // 3. SparseU16 (sparse_threshold = 0.5).
        {
            let sources = [
                RowMajorGroupSource::SparseU8 {
                    num_rows: N,
                    row_indices: &sp_rows,
                    bins: &sp_bins8,
                    num_bins: 6,
                    unbundled: Some((4, 0)),
                    bundled_subs: None,
                },
                RowMajorGroupSource::SparseU8 {
                    num_rows: N,
                    row_indices: &sp_rows,
                    bins: &b_bins8,
                    num_bins: 9,
                    unbundled: None,
                    bundled_subs: Some(&subs_8),
                },
            ];
            let rmb = RowMajorMultiValBin::try_from_sources(N, 48, &sources, 0.5, &pool).unwrap();
            assert!(matches!(rmb.storage(), RowMajorStorage::SparseU16 { .. }));
            let mut h = vec![HistBin::zero(); 48];
            let mut c = vec![0u32; 48];
            let shuf = [7u32, 1, 0, 6, 5, 4, 3, 2];
            let ord_g: Vec<GradHess> = shuf.iter().map(|&r| grads[r as usize]).collect();
            let ord_tot = compute_block_total(&ord_g);
            rmb.build_block_indexed(&shuf, &ord_g, ord_tot, None, None, &mut h, &mut c)
                .unwrap();
            let mut exp_h = vec![HistBin::zero(); 48];
            let mut exp_c = vec![0u32; 48];
            colwise_det_block_oracle(
                &sources, 48, &shuf, &ord_g, ord_tot, None, None, &mut exp_h, &mut exp_c,
            );
            assert_hist_bit_exact(&h, &c, &exp_h, &exp_c);
            assert!(h[4].sum_hess > 0.0);
        }

        // 4. SparseU32 (total_padded_bins = 65_552 > 65_535).
        {
            let sources = [RowMajorGroupSource::SparseU8 {
                num_rows: N,
                row_indices: &sp_rows,
                bins: &sp_bins8,
                num_bins: 6,
                unbundled: Some((4, 65_536)),
                bundled_subs: None,
            }];
            let rmb =
                RowMajorMultiValBin::try_from_sources(N, 65_552, &sources, 0.5, &pool).unwrap();
            assert!(matches!(rmb.storage(), RowMajorStorage::SparseU32 { .. }));
            let mut h = AlignedVec::<HistBin, 64>::try_zeroed(65_552).unwrap();
            let mut c = AlignedVec::<u32, 64>::try_zeroed(65_552).unwrap();
            rmb.build_block_contiguous(0..N, &grads, blk_tot, None, None, &mut h, &mut c)
                .unwrap();
            assert_eq!(c[65_536 + 4], 6);
            assert_eq!(
                h[65_536 + 4].sum_grad.to_bits(),
                exact_mfb_2_8.sum_grad.to_bits()
            );
            assert_eq!(
                h[65_536 + 4].sum_hess.to_bits(),
                exact_mfb_2_8.sum_hess.to_bits()
            );
        }
    }

    // M4-T12 (Part 8): Deterministic fixed-block reduction `RowWise(1T) == RowWise(4T) == ColWise(1T)`.
    #[test]
    fn deterministic_fixed_block_1t_vs_4t_matches_colwise_to_0_ulps() {
        #[cfg(miri)]
        const N: usize = 64;
        #[cfg(not(miri))]
        const N: usize = 1_024;

        #[cfg(miri)]
        const BLK: usize = 16;
        #[cfg(not(miri))]
        const BLK: usize = 128;

        let mut rng = Xoshiro256PlusPlus::from_seed(0x4C08_8001);
        let u4_raw: Vec<u8> = (0..N).map(|_| (rng.next_u64() % 15) as u8).collect();
        let u4_packed = pack_dense_u4(&u4_raw);
        let u8_dense: Vec<u8> = (0..N).map(|_| (rng.next_u64() % 48) as u8).collect();
        let mut sp_rows = Vec::new();
        let mut sp_bins = Vec::new();
        for r in 0..N {
            if rng.next_u64().is_multiple_of(8) {
                let mut b = (rng.next_u64() % 24) as u8;
                if b == 7 {
                    b = 23;
                }
                sp_rows.push(r as u32);
                sp_bins.push(b);
            }
        }
        let subs = [
            RowMajorSubFeatureSpec {
                feature: 3,
                slot_offset: 96,
                bin_offset: 1,
                num_bins: 10,
                most_freq_bin: 2,
            },
            RowMajorSubFeatureSpec {
                feature: 4,
                slot_offset: 112,
                bin_offset: 10,
                num_bins: 12,
                most_freq_bin: 11,
            },
        ];
        let mut b_rows = Vec::new();
        let mut b_bins = Vec::new();
        for r in 0..N {
            if r % 9 == 0 {
                let mut lb = (rng.next_u64() % 10) as u16;
                if lb == 2 {
                    lb = 9;
                }
                b_rows.push(r as u32);
                b_bins.push(encode_bundle_bin(lb, 1, 2) as u8);
            } else if r % 9 == 4 {
                let lb = (rng.next_u64() % 11) as u16;
                b_rows.push(r as u32);
                b_bins.push(encode_bundle_bin(lb, 10, 11) as u8);
            }
        }

        let sources = [
            RowMajorGroupSource::DenseU4 {
                num_rows: N,
                packed_bins: u4_packed.as_slice(),
                num_bins: 15,
                slot_offset: 0,
            },
            RowMajorGroupSource::DenseU8 {
                bins: &u8_dense,
                num_bins: 48,
                bundled_subs: None,
                slot_offset: 16,
            },
            RowMajorGroupSource::SparseU8 {
                num_rows: N,
                row_indices: &sp_rows,
                bins: &sp_bins,
                num_bins: 24,
                unbundled: Some((7, 64)),
                bundled_subs: None,
            },
            RowMajorGroupSource::SparseU8 {
                num_rows: N,
                row_indices: &b_rows,
                bins: &b_bins,
                num_bins: 21,
                unbundled: None,
                bundled_subs: Some(&subs),
            },
        ];
        let total_padded_bins = 128;
        let grads = gen_grads(N, 0x4C08_8002);
        let pool1 = ThreadPool::new(1).unwrap();
        let pool4 = ThreadPool::new(4).unwrap();

        // Build both DenseU8 (threshold 0.99) and SparseU16 (threshold 0.35) representations and assert
        // 0-ULP identity across {DenseU8, SparseU16} x {1T, 4T} x {Contiguous, Indexed} vs ColWise oracle!
        let rmb_dense_1t =
            RowMajorMultiValBin::try_from_sources(N, total_padded_bins, &sources, 0.99, &pool1)
                .unwrap();
        let rmb_dense_4t =
            RowMajorMultiValBin::try_from_sources(N, total_padded_bins, &sources, 0.99, &pool4)
                .unwrap();
        let rmb_sparse_1t =
            RowMajorMultiValBin::try_from_sources(N, total_padded_bins, &sources, 0.35, &pool1)
                .unwrap();
        let rmb_sparse_4t =
            RowMajorMultiValBin::try_from_sources(N, total_padded_bins, &sources, 0.35, &pool4)
                .unwrap();
        assert_eq!(rmb_dense_1t, rmb_dense_4t);
        assert_eq!(rmb_sparse_1t, rmb_sparse_4t);
        assert!(matches!(
            rmb_dense_1t.storage(),
            RowMajorStorage::DenseU8 { .. }
        ));
        assert!(matches!(
            rmb_sparse_1t.storage(),
            RowMajorStorage::SparseU16 { .. }
        ));

        // 1. Contiguous fixed blocks.
        let mut col_h = vec![HistBin::zero(); total_padded_bins];
        let mut col_c = vec![0u32; total_padded_bins];
        let mut blk_h = vec![HistBin::zero(); total_padded_bins];
        let mut blk_c = vec![0u32; total_padded_bins];
        let mut start = 0usize;
        while start < N {
            let end = (start + BLK).min(N);
            let ids: Vec<u32> = (start as u32..end as u32).collect();
            let tot = compute_block_total(&grads[start..end]);
            colwise_det_block_oracle(
                &sources,
                total_padded_bins,
                &ids,
                &grads[start..end],
                tot,
                None,
                None,
                &mut blk_h,
                &mut blk_c,
            );
            merge_histograms(
                &mut col_h,
                &mut col_c,
                &blk_h,
                &blk_c,
                crate::kernels::KernelBackend::Scalar,
            )
            .unwrap();
            start = end;
        }

        let (d1_h, d1_c) = reduce_row_major_fixed_blocks(&rmb_dense_1t, None, &grads, BLK, &pool1);
        let (d4_h, d4_c) = reduce_row_major_fixed_blocks(&rmb_dense_4t, None, &grads, BLK, &pool4);
        let (s1_h, s1_c) = reduce_row_major_fixed_blocks(&rmb_sparse_1t, None, &grads, BLK, &pool1);
        let (s4_h, s4_c) = reduce_row_major_fixed_blocks(&rmb_sparse_4t, None, &grads, BLK, &pool4);
        assert_hist_bit_exact(&d1_h, &d1_c, &col_h, &col_c);
        assert_hist_bit_exact(&d4_h, &d4_c, &col_h, &col_c);
        assert_hist_bit_exact(&s1_h, &s1_c, &col_h, &col_c);
        assert_hist_bit_exact(&s4_h, &s4_c, &col_h, &col_c);

        // 2. Indexed (shuffled + bagged duplicates) fixed blocks.
        let idxs: Vec<u32> = (0..N + 7).map(|i| ((i * 19 + 3) % N) as u32).collect();
        let ord_g: Vec<GradHess> = idxs.iter().map(|&r| grads[r as usize]).collect();
        col_h.fill(HistBin::zero());
        col_c.fill(0);
        let mut pos = 0usize;
        while pos < idxs.len() {
            let end = (pos + BLK).min(idxs.len());
            let tot = compute_block_total(&ord_g[pos..end]);
            colwise_det_block_oracle(
                &sources,
                total_padded_bins,
                &idxs[pos..end],
                &ord_g[pos..end],
                tot,
                None,
                None,
                &mut blk_h,
                &mut blk_c,
            );
            merge_histograms(
                &mut col_h,
                &mut col_c,
                &blk_h,
                &blk_c,
                crate::kernels::KernelBackend::Scalar,
            )
            .unwrap();
            pos = end;
        }

        let (id1_h, id1_c) =
            reduce_row_major_fixed_blocks(&rmb_dense_1t, Some(&idxs), &ord_g, BLK, &pool1);
        let (id4_h, id4_c) =
            reduce_row_major_fixed_blocks(&rmb_dense_4t, Some(&idxs), &ord_g, BLK, &pool4);
        let (is1_h, is1_c) =
            reduce_row_major_fixed_blocks(&rmb_sparse_1t, Some(&idxs), &ord_g, BLK, &pool1);
        let (is4_h, is4_c) =
            reduce_row_major_fixed_blocks(&rmb_sparse_4t, Some(&idxs), &ord_g, BLK, &pool4);
        assert_hist_bit_exact(&id1_h, &id1_c, &col_h, &col_c);
        assert_hist_bit_exact(&id4_h, &id4_c, &col_h, &col_c);
        assert_hist_bit_exact(&is1_h, &is1_c, &col_h, &col_c);
        assert_hist_bit_exact(&is4_h, &is4_c, &col_h, &col_c);

        // Also cross-check sorted indexed SparseU8 directly against `kernels::build_histogram_sparse_indexed`.
        let mut sp_rows_av = AlignedVec::<u32, 64>::new();
        let mut sp_bins_av = AlignedVec::<u8, 64>::new();
        for (&r, &b) in sp_rows.iter().zip(sp_bins.iter()) {
            sp_rows_av.try_push(r).unwrap();
            sp_bins_av.try_push(b).unwrap();
        }
        let sp_col = FeatureColumn::try_new_sparse_u8(N, 24, sp_rows_av, sp_bins_av, 7).unwrap();
        let sorted_idx: Vec<u32> = (0..N as u32).step_by(2).collect();
        let sorted_g: Vec<GradHess> = sorted_idx.iter().map(|&r| grads[r as usize]).collect();
        let sorted_tot = compute_block_total(&sorted_g);
        let mut rmb_h = vec![HistBin::zero(); total_padded_bins];
        let mut rmb_c = vec![0u32; total_padded_bins];
        rmb_sparse_4t
            .build_block_indexed(
                &sorted_idx,
                &sorted_g,
                sorted_tot,
                None,
                None,
                &mut rmb_h,
                &mut rmb_c,
            )
            .unwrap();
        let mut sp_h = vec![HistBin::zero(); 24];
        let mut sp_c = vec![0u32; 24];
        build_histogram_sparse_indexed(
            &sp_col,
            24,
            &sorted_idx,
            &sorted_g,
            Some(true),
            sorted_tot,
            &mut sp_h,
            &mut sp_c,
        )
        .unwrap();
        for b in 0..24 {
            assert_eq!(rmb_c[64 + b], sp_c[b]);
            if b != 7 {
                assert_eq!(rmb_h[64 + b].sum_grad.to_bits(), sp_h[b].sum_grad.to_bits());
                assert_eq!(rmb_h[64 + b].sum_hess.to_bits(), sp_h[b].sum_hess.to_bits());
            }
        }
    }

    // M4-T13: Exhaustive error-handling audit (0 panics, explicit structured ArborError).
    #[test]
    fn error_handling_rejects_all_malformed_inputs_without_panicking() {
        let pool = ThreadPool::new(2).unwrap();
        let ok_u8 = [0u8, 1, 2, 3, 0];
        let ok_src = [RowMajorGroupSource::DenseU8 {
            bins: &ok_u8,
            num_bins: 4,
            bundled_subs: None,
            slot_offset: 0,
        }];

        // Invalid top-level arguments.
        assert!(matches!(
            RowMajorMultiValBin::try_from_sources(0, 16, &ok_src, 0.7, &pool),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            RowMajorMultiValBin::try_from_sources(5, 0, &ok_src, 0.7, &pool),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            RowMajorMultiValBin::try_from_sources(5, 16, &[], 0.7, &pool),
            Err(ArborError::InvalidData { .. })
        ));
        for bad_thresh in [0.0, -0.1, 1.01, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                RowMajorMultiValBin::try_from_sources(5, 16, &ok_src, bad_thresh, &pool),
                Err(ArborError::InvalidConfig {
                    field: "sparse_threshold",
                    ..
                })
            ));
        }

        // DenseU4 validation errors: wrong rows, wrong byte len, bad num_bins, corrupt nibble, nonzero odd tail.
        let good_u4 = pack_dense_u4(&[0, 1, 2, 3, 4]);
        assert!(matches!(
            RowMajorMultiValBin::try_from_sources(
                5,
                16,
                &[RowMajorGroupSource::DenseU4 {
                    num_rows: 4,
                    packed_bins: good_u4.as_slice(),
                    num_bins: 5,
                    slot_offset: 0,
                }],
                0.7,
                &pool,
            ),
            Err(ArborError::ShapeMismatch { .. })
        ));
        assert!(matches!(
            RowMajorMultiValBin::try_from_sources(
                5,
                16,
                &[RowMajorGroupSource::DenseU4 {
                    num_rows: 5,
                    packed_bins: &[0u8; 2],
                    num_bins: 5,
                    slot_offset: 0,
                }],
                0.7,
                &pool,
            ),
            Err(ArborError::ShapeMismatch { .. })
        ));
        assert!(matches!(
            RowMajorMultiValBin::try_from_sources(
                5,
                16,
                &[RowMajorGroupSource::DenseU4 {
                    num_rows: 5,
                    packed_bins: good_u4.as_slice(),
                    num_bins: 17,
                    slot_offset: 0,
                }],
                0.7,
                &pool,
            ),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            RowMajorMultiValBin::try_from_sources(
                5,
                16,
                &[RowMajorGroupSource::DenseU4 {
                    num_rows: 5,
                    packed_bins: good_u4.as_slice(),
                    num_bins: 4, // row 4 has nibble 4 >= 4
                    slot_offset: 0,
                }],
                0.7,
                &pool,
            ),
            Err(ArborError::InvalidData { .. })
        ));
        let mut bad_tail_u4 = good_u4.clone();
        bad_tail_u4[2] |= 0x20; // nonzero unused high nibble on odd row count
        assert!(matches!(
            RowMajorMultiValBin::try_from_sources(
                5,
                16,
                &[RowMajorGroupSource::DenseU4 {
                    num_rows: 5,
                    packed_bins: bad_tail_u4.as_slice(),
                    num_bins: 16,
                    slot_offset: 0,
                }],
                0.7,
                &pool,
            ),
            Err(ArborError::InvalidData { .. })
        ));

        // Corrupt DenseU8 & DenseU16 bin values, misaligned slot_offset, overlapping 16-bin chunks.
        assert!(matches!(
            RowMajorMultiValBin::try_from_sources(
                5,
                16,
                &[RowMajorGroupSource::DenseU8 {
                    bins: &[0, 1, 4, 2, 0],
                    num_bins: 4,
                    bundled_subs: None,
                    slot_offset: 0,
                }],
                0.7,
                &pool,
            ),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            RowMajorMultiValBin::try_from_sources(
                5,
                320,
                &[RowMajorGroupSource::DenseU16 {
                    bins: &[0, 300, 1, 2, 3],
                    num_bins: 300,
                    bundled_subs: None,
                    slot_offset: 0,
                }],
                0.7,
                &pool,
            ),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            RowMajorMultiValBin::try_from_sources(
                5,
                32,
                &[RowMajorGroupSource::DenseU8 {
                    bins: &ok_u8,
                    num_bins: 4,
                    bundled_subs: None,
                    slot_offset: 8, // not a multiple of 16
                }],
                0.7,
                &pool,
            ),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            RowMajorMultiValBin::try_from_sources(
                5,
                32,
                &[
                    RowMajorGroupSource::DenseU8 {
                        bins: &ok_u8,
                        num_bins: 20, // uses chunks 0 and 1 (0..32)
                        bundled_subs: None,
                        slot_offset: 0,
                    },
                    RowMajorGroupSource::DenseU8 {
                        bins: &ok_u8,
                        num_bins: 4,
                        bundled_subs: None,
                        slot_offset: 16, // overlaps chunk 1!
                    },
                ],
                0.7,
                &pool,
            ),
            Err(ArborError::InvalidData { .. })
        ));

        // SparseU8/SparseU16 validation: unsorted rows, duplicate rows, OOB row, explicit mfb, both/neither unbundled/bundled.
        assert!(matches!(
            RowMajorMultiValBin::try_from_sources(
                5,
                16,
                &[RowMajorGroupSource::SparseU8 {
                    num_rows: 5,
                    row_indices: &[3, 1],
                    bins: &[1, 2],
                    num_bins: 4,
                    unbundled: Some((0, 0)),
                    bundled_subs: None,
                }],
                0.5,
                &pool,
            ),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            RowMajorMultiValBin::try_from_sources(
                5,
                16,
                &[RowMajorGroupSource::SparseU8 {
                    num_rows: 5,
                    row_indices: &[1, 1],
                    bins: &[1, 2],
                    num_bins: 4,
                    unbundled: Some((0, 0)),
                    bundled_subs: None,
                }],
                0.5,
                &pool,
            ),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            RowMajorMultiValBin::try_from_sources(
                5,
                16,
                &[RowMajorGroupSource::SparseU8 {
                    num_rows: 5,
                    row_indices: &[5],
                    bins: &[1],
                    num_bins: 4,
                    unbundled: Some((0, 0)),
                    bundled_subs: None,
                }],
                0.5,
                &pool,
            ),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            RowMajorMultiValBin::try_from_sources(
                5,
                16,
                &[RowMajorGroupSource::SparseU8 {
                    num_rows: 5,
                    row_indices: &[1],
                    bins: &[2], // == mfb (2)
                    num_bins: 4,
                    unbundled: Some((2, 0)),
                    bundled_subs: None,
                }],
                0.5,
                &pool,
            ),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            RowMajorMultiValBin::try_from_sources(
                5,
                16,
                &[RowMajorGroupSource::SparseU8 {
                    num_rows: 5,
                    row_indices: &[],
                    bins: &[],
                    num_bins: 4,
                    unbundled: None,
                    bundled_subs: None,
                }],
                0.5,
                &pool,
            ),
            Err(ArborError::InvalidData { .. })
        ));
        // Bundled sub-feature gap / overlap / explicit bin 0.
        let bad_subs_gap = [RowMajorSubFeatureSpec {
            feature: 0,
            slot_offset: 0,
            bin_offset: 1,
            num_bins: 3, // covers 1..3, leaving bin 3 unmapped for num_bins=4
            most_freq_bin: 0,
        }];
        assert!(matches!(
            RowMajorMultiValBin::try_from_sources(
                5,
                16,
                &[RowMajorGroupSource::DenseU8 {
                    bins: &[0, 1, 2, 0, 0],
                    num_bins: 4,
                    bundled_subs: Some(&bad_subs_gap),
                    slot_offset: 0,
                }],
                0.7,
                &pool,
            ),
            Err(ArborError::InvalidData { .. })
        ));

        // Build valid DenseU8 & SparseU16 tables to test build_block_{contiguous,indexed} error paths.
        let rmb_dense = RowMajorMultiValBin::try_from_sources(5, 16, &ok_src, 0.7, &pool).unwrap();
        let sp_src = [RowMajorGroupSource::SparseU8 {
            num_rows: 5,
            row_indices: &[2],
            bins: &[1],
            num_bins: 4,
            unbundled: Some((0, 0)),
            bundled_subs: None,
        }];
        let rmb_sparse = RowMajorMultiValBin::try_from_sources(5, 16, &sp_src, 0.5, &pool).unwrap();

        let grads = gen_grads(5, 0x4C13_0001);
        let tot = compute_block_total(&grads);
        let mut h = vec![HistBin::zero(); 16];
        let mut c = vec![0u32; 16];

        for rmb in [&rmb_dense, &rmb_sparse] {
            // Reversed & OOB row_range.
            let reversed = Range { start: 3, end: 2 };
            assert!(matches!(
                rmb.build_block_contiguous(reversed, &[], tot, None, None, &mut h, &mut c),
                Err(ArborError::InvalidData { .. })
            ));
            assert!(matches!(
                rmb.build_block_contiguous(0..6, &grads, tot, None, None, &mut h, &mut c),
                Err(ArborError::InvalidData { .. })
            ));
            // Mismatched grads.len().
            assert!(matches!(
                rmb.build_block_contiguous(0..4, &grads, tot, None, None, &mut h, &mut c),
                Err(ArborError::ShapeMismatch { .. })
            ));
            // Undersized out_hist / out_counts.
            assert!(matches!(
                rmb.build_block_contiguous(0..5, &grads, tot, None, None, &mut h[..15], &mut c),
                Err(ArborError::ShapeMismatch { .. })
            ));
            assert!(matches!(
                rmb.build_block_contiguous(0..5, &grads, tot, None, None, &mut h, &mut c[..15]),
                Err(ArborError::ShapeMismatch { .. })
            ));
            // OOB & duplicate active_groups, undersized active_chunk_mask.
            assert!(matches!(
                rmb.build_block_contiguous(0..5, &grads, tot, Some(&[1]), None, &mut h, &mut c),
                Err(ArborError::InvalidData { .. })
            ));
            assert!(matches!(
                rmb.build_block_contiguous(0..5, &grads, tot, Some(&[0, 0]), None, &mut h, &mut c),
                Err(ArborError::InvalidData { .. })
            ));
            assert!(matches!(
                rmb.build_block_contiguous(0..5, &grads, tot, None, Some(&[]), &mut h, &mut c),
                Err(ArborError::ShapeMismatch { .. })
            ));

            // Indexed errors: mismatched grads, OOB row index (unmasked AND with empty active_groups).
            assert!(matches!(
                rmb.build_block_indexed(&[0, 1], &grads, tot, None, None, &mut h, &mut c),
                Err(ArborError::ShapeMismatch { .. })
            ));
            assert!(matches!(
                rmb.build_block_indexed(&[0, 5], &grads[..2], tot, None, None, &mut h, &mut c),
                Err(ArborError::InvalidData { .. })
            ));
            assert!(matches!(
                rmb.build_block_indexed(&[0, 5], &grads[..2], tot, Some(&[]), None, &mut h, &mut c),
                Err(ArborError::InvalidData { .. })
            ));
            assert!(matches!(
                rmb.build_block_indexed(
                    &[0, 1],
                    &grads[..2],
                    tot,
                    None,
                    None,
                    &mut h[..10],
                    &mut c
                ),
                Err(ArborError::ShapeMismatch { .. })
            ));
        }

        // F1-1C regression: split active_chunk_mask across multi-chunk features (num_bins > 16)
        // MUST be rejected cleanly with `ArborError::InvalidData` (both chunk_0=0/chunk_1=1 and
        // chunk_0=1/chunk_1=0) on dense, sparse, and bundled multi-chunk features.
        let mc_dense_bins = [0u8, 17, 2, 23, 5];
        let rmb_mc_dense = RowMajorMultiValBin::try_from_sources(
            5,
            32,
            &[RowMajorGroupSource::DenseU8 {
                bins: &mc_dense_bins,
                num_bins: 24, // spans 16-bin chunks 0 and 1
                bundled_subs: None,
                slot_offset: 0,
            }],
            0.7,
            &pool,
        )
        .unwrap();
        let rmb_mc_sparse = RowMajorMultiValBin::try_from_sources(
            5,
            32,
            &[RowMajorGroupSource::SparseU8 {
                num_rows: 5,
                row_indices: &[1, 3],
                bins: &[17, 23],
                num_bins: 24, // spans 16-bin chunks 0 and 1
                unbundled: Some((0, 0)),
                bundled_subs: None,
            }],
            0.5,
            &pool,
        )
        .unwrap();
        let mc_subs = [
            RowMajorSubFeatureSpec {
                feature: 0,
                slot_offset: 0,
                bin_offset: 1,
                num_bins: 20, // spans chunks 0 and 1
                most_freq_bin: 0,
            },
            RowMajorSubFeatureSpec {
                feature: 1,
                slot_offset: 32,
                bin_offset: 20,
                num_bins: 4, // chunk 2
                most_freq_bin: 0,
            },
        ];
        let rmb_mc_bundled = RowMajorMultiValBin::try_from_sources(
            5,
            48,
            &[RowMajorGroupSource::SparseU8 {
                num_rows: 5,
                row_indices: &[1],
                bins: &[18],
                num_bins: 23,
                unbundled: None,
                bundled_subs: Some(&mc_subs),
            }],
            0.5,
            &pool,
        )
        .unwrap();

        let mut h48 = vec![HistBin::zero(); 48];
        let mut c48 = vec![0u32; 48];
        for rmb in [&rmb_mc_dense, &rmb_mc_sparse, &rmb_mc_bundled] {
            // chunk_0 == 0, chunk_1 == 1
            let split_01 = [0b10u64];
            // chunk_0 == 1, chunk_1 == 0
            let split_10 = [0b01u64];
            for bad_mask in [&split_01[..], &split_10[..]] {
                assert!(matches!(
                    rmb.build_block_contiguous(
                        0..5,
                        &grads,
                        tot,
                        None,
                        Some(bad_mask),
                        &mut h48,
                        &mut c48
                    ),
                    Err(ArborError::InvalidData { .. })
                ));
                assert!(matches!(
                    rmb.build_block_indexed(
                        &[0, 1, 2, 3, 4],
                        &grads,
                        tot,
                        None,
                        Some(bad_mask),
                        &mut h48,
                        &mut c48
                    ),
                    Err(ArborError::InvalidData { .. })
                ));
            }
            // Uniform masks (both chunks 0 or both chunks 1) succeed cleanly.
            for good_mask in [&[0b00u64][..], &[0b11u64][..]] {
                rmb.build_block_contiguous(
                    0..5,
                    &grads,
                    tot,
                    None,
                    Some(good_mask),
                    &mut h48,
                    &mut c48,
                )
                .unwrap();
                rmb.build_block_indexed(
                    &[0, 1, 2, 3, 4],
                    &grads,
                    tot,
                    None,
                    Some(good_mask),
                    &mut h48,
                    &mut c48,
                )
                .unwrap();
            }
        }
    }

    #[test]
    fn row_major_bin_grad_hess_f64_matches_colwise_to_zero_ulp() {
        use crate::dataset::{FeatureColumn, FeatureColumnMeta, QuantizedDataset};
        use crate::kernels::histogram::{
            build_column_histogram_det_block_contiguous_f64,
            build_column_histogram_det_block_indexed_f64,
        };
        use crate::types::FeatureKind;

        let n = 48usize;
        let pool = ThreadPool::new(2).unwrap();

        let mut d_bins = AlignedVec::<u8, 64>::try_zeroed(n).unwrap();
        for (r, slot) in d_bins.as_mut_slice().iter_mut().enumerate() {
            *slot = (r % 6) as u8;
        }
        let mut s_rows = AlignedVec::<u32, 64>::try_with_capacity(n).unwrap();
        let mut s_bins = AlignedVec::<u8, 64>::try_with_capacity(n).unwrap();
        for r in 0..n {
            if r % 5 == 2 {
                s_rows.try_push(r as u32).unwrap();
                s_bins.try_push(((r % 3) + 1) as u8).unwrap();
            }
        }

        let ds = QuantizedDataset::try_new(
            n,
            vec![
                FeatureColumn::DenseU8 { bins: d_bins },
                FeatureColumn::SparseU8 {
                    num_rows: n,
                    row_indices: s_rows,
                    bins: s_bins,
                    most_freq_bin: 0,
                },
            ],
            vec![
                FeatureColumnMeta {
                    kind: FeatureKind::Numerical,
                    num_bins: 6,
                    default_bin: 0,
                    most_freq_bin: 0,
                    missing_bin: None,
                    has_missing: false,
                    is_trivial: false,
                    sparse_rate: 1.0 / 6.0,
                },
                FeatureColumnMeta {
                    kind: FeatureKind::Numerical,
                    num_bins: 4,
                    default_bin: 0,
                    most_freq_bin: 0,
                    missing_bin: None,
                    has_missing: false,
                    is_trivial: false,
                    sparse_rate: 0.8,
                },
            ],
        )
        .unwrap();
        let layout = ds.build_leaf_hist_layout().unwrap();
        let rmb = ds.build_row_major_bin(&layout, 0.7, &pool).unwrap();

        let grads: Vec<GradHessF64> = (0..n)
            .map(|i| GradHessF64::new(1e-50 * ((i as f64) - 20.5), 1e12 + (i as f64) * 1.5))
            .collect();
        let mut tot = HistBin::zero();
        for &g in &grads {
            tot.accumulate_f64(g);
        }

        let total_bins = layout.total_padded_bins();
        let mut rm_h = vec![HistBin::zero(); total_bins];
        let mut rm_c = vec![0u32; total_bins];
        rmb.build_block_contiguous_f64(0..n, &grads, tot, None, None, &mut rm_h, &mut rm_c)
            .unwrap();

        for f in 0..2 {
            let fm = layout.feature_meta(f).unwrap();
            let nb = usize::from(fm.num_bins);
            let mut col_h = vec![HistBin::zero(); nb];
            let mut col_c = vec![0u32; nb];
            build_column_histogram_det_block_contiguous_f64(
                ds.column(f).unwrap(),
                ds.column_meta(f).unwrap(),
                0..n,
                &grads,
                tot,
                &mut col_h,
                &mut col_c,
            )
            .unwrap();
            assert_eq!(&rm_c[fm.slot_offset..fm.slot_offset + nb], col_c.as_slice());
            for b in 0..nb {
                assert_eq!(
                    rm_h[fm.slot_offset + b].sum_grad.to_bits(),
                    col_h[b].sum_grad.to_bits()
                );
                assert_eq!(
                    rm_h[fm.slot_offset + b].sum_hess.to_bits(),
                    col_h[b].sum_hess.to_bits()
                );
            }
        }

        let idxs: Vec<u32> = (0..n as u32).filter(|r| r % 3 != 1).collect();
        let ord_g: Vec<GradHessF64> = idxs.iter().map(|&r| grads[r as usize]).collect();
        let mut idx_tot = HistBin::zero();
        for &g in &ord_g {
            idx_tot.accumulate_f64(g);
        }
        let mut rm_ih = vec![HistBin::zero(); total_bins];
        let mut rm_ic = vec![0u32; total_bins];
        rmb.build_block_indexed_f64(&idxs, &ord_g, idx_tot, None, None, &mut rm_ih, &mut rm_ic)
            .unwrap();

        for f in 0..2 {
            let fm = layout.feature_meta(f).unwrap();
            let nb = usize::from(fm.num_bins);
            let mut col_h = vec![HistBin::zero(); nb];
            let mut col_c = vec![0u32; nb];
            build_column_histogram_det_block_indexed_f64(
                ds.column(f).unwrap(),
                ds.column_meta(f).unwrap(),
                &idxs,
                &ord_g,
                Some(true),
                idx_tot,
                &mut col_h,
                &mut col_c,
            )
            .unwrap();
            assert_eq!(
                &rm_ic[fm.slot_offset..fm.slot_offset + nb],
                col_c.as_slice()
            );
            for b in 0..nb {
                assert_eq!(
                    rm_ih[fm.slot_offset + b].sum_grad.to_bits(),
                    col_h[b].sum_grad.to_bits()
                );
                assert_eq!(
                    rm_ih[fm.slot_offset + b].sum_hess.to_bits(),
                    col_h[b].sum_hess.to_bits()
                );
            }
        }
    }
}
