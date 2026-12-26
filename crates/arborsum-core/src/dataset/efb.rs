//! Exclusive Feature Bundling (EFB): deterministic greedy conflict-graph coloring,
//! overflow-proof bin-offset bijection, 64-byte aligned single-value-per-row bundled
//! storage, and zero-allocation single-pass multi-feature histogram construction.
//!
//! This module is 100% safe Rust (`#![deny(unsafe_code)]`) and neutralizes upstream
//! LightGBM EFB traps:
//! - **Unified `most_freq_bin` bijection**: omits each sub-feature's `most_freq_bin`
//!   uniformly (`1 + sum(num_bins - 1) <= 65_535`, checked in `usize`) with zero
//!   `default_bin` vs `most_freq_bin` capacity desynchronization and zero `u16` wrap-around
//!   ambiguity across `0..=65_534`.
//! - **Deterministic conflict graph**: exact full-`num_rows` `u64` occupancy bitmaps with
//!   `(sketch_degree DESC, nnz DESC, feature_id ASC)` ordering and `(new_conflicts ASC,
//!   bundle_id ASC)` placement — zero unseeded RNG shuffling and `1T == NT` bit identity.
//! - **Single-value-per-row conflict priority**: on any conflict row (`max_conflict_rate > 0`),
//!   the constituent sub-feature with the lowest logical `feature` index deterministically wins
//!   across dense/sparse bundles, contiguous root scans, indexed child scans, and `bin_at_sub`.
//! - **Guarded `most_freq_bin` reconstruction**: single-pass `eb_to_rel_slot_bin` scatter
//!   followed by per-sub-feature ascending-bin subtraction with the 3-trigger M3 cancellation
//!   guard and exact row-scan fallback.

#![deny(unsafe_code)]

use core::cmp::Reverse;
use core::ops::Range;
use std::collections::BinaryHeap;
use std::sync::Mutex;

use crate::arena::AlignedVec;
use crate::config::BinningConfig;
use crate::dataset::column::{FeatureColumn, FeatureColumnMeta};
use crate::error::{ArborError, Result};
use crate::kernels::histogram::{
    KernelBackend, LeafHistLayout, check_bin_cancellation, count_overflow_error, merge_histograms,
    reconstruct_most_freq_bin_from_hist,
};
use crate::parallel::{CacheLineAligned, ThreadPool};
use crate::partition::{BundledSubFeatureWindow, PartitionColumn};
use crate::types::{GradHess, GradHessF64, GradSample, HistBin};

/// Default maximum encoded bins per EFB bundle (`u16::MAX = 65_535`, enabling up to
/// `257` × `255`-bin sparse features per `SparseU16` bundle while automatically selecting
/// 8-bit storage whenever `total_bins <= 256`).
pub const DEFAULT_MAX_BUNDLE_BINS: u16 = 65_535;

/// Sentinel value in `eb_to_rel_slot_bin` indicating either omitted bundle bin `0` or an
/// inactive sub-feature masked out by `colsample_bytree`.
pub const INACTIVE_BUNDLE_BIN_SLOT: u32 = u32::MAX;

/// Maximum number of bins representable in 8-bit bundle storage (`0..=255`).
const MAX_U8_BINS: u16 = 256;

/// Deterministic cap on open bundles scanned per candidate feature during greedy coloring.
const MAX_SEARCH_BUNDLES: usize = 128;

/// Maximum candidate feature count for deterministic 4,096-bit sketch degree estimation.
const SKETCH_DEGREE_MAX_CANDIDATES: usize = 2_048;

/// Minimum candidate count to parallelize sketch construction and degree estimation across `pool`.
const PARALLEL_SKETCH_MIN_CANDIDATES: usize = 64;

/// Stack cap for distinct touched encoded bundle bins per deterministic block (`2 KiB` on stack;
/// compact under Miri).
#[cfg(miri)]
const BUNDLE_MULTI_BLOCK_TOUCHED_CAP: usize = 64;
#[cfg(not(miri))]
const BUNDLE_MULTI_BLOCK_TOUCHED_CAP: usize = 1024;

/// Returns exact unbundled sparse storage payload bytes for one candidate sparse column:
/// `5 * nnz` for `SparseU8` (`num_bins <= 256`) and `6 * nnz` for `SparseU16` (`num_bins > 256`).
#[inline]
const fn unbundled_sparse_bytes(nnz: usize, num_bins: u16) -> usize {
    let elem_bytes = if num_bins <= MAX_U8_BINS { 5 } else { 6 };
    nnz * elem_bytes
}

/// Returns dense bundle payload bytes (`num_rows` for `DenseU8`, `2 * num_rows` for `DenseU16`).
#[inline]
const fn projected_dense_bundle_bytes(num_rows: usize, total_bins: usize) -> usize {
    let elem_bytes = if total_bins <= (MAX_U8_BINS as usize) {
        1
    } else {
        2
    };
    num_rows * elem_bytes
}

/// Returns `true` iff dense bundle storage (`DenseU8` / `DenseU16`) is strictly byte-profitable
/// relative to unbundled sparse storage (`dense_bytes * 5 <= unbundled_bytes * 4`, i.e.,
/// `dense_bytes <= 0.80 * unbundled_bytes`).
///
/// Prevents greedy bundling from inflating sparse columns into unprofitable `DenseU8`/`DenseU16`
/// arrays (`dense_bytes > unbundled_bytes`) and regressing `O(nnz)` sparse scans into `O(N)` dense
/// scans. Note: for `SparseU16` bundles constructed from `SparseU8` inputs, each nonzero entry
/// inherently costs `6` bytes (`u32` row index + `u16` bundle bin) versus `5` bytes unbundled
/// (`u32 + u8`); `SparseU16` bundles are intentionally preserved to retain `O(nnz)` scanning and
/// multi-feature pass amortization while blocking unprofitable `DenseU16` (`2 * N` byte) blowup.
#[inline]
const fn is_dense_bundle_profitable(dense_bytes: usize, unbundled_bytes: usize) -> bool {
    (dense_bytes as u128) * 5 <= (unbundled_bytes as u128) * 4
}

/// Insertion-sorts a small slice of `u16` encoded bundle bins in ascending order.
#[inline]
fn insertion_sort_u16(slice: &mut [u16]) {
    for i in 1..slice.len() {
        let key = slice[i];
        let mut j = i;
        while j > 0 && slice[j - 1] > key {
            slice[j] = slice[j - 1];
            j -= 1;
        }
        slice[j] = key;
    }
}

/// 32-bit golden-ratio multiplicative hash constant preventing strided-pattern aliasing mod 4,096.
const SKETCH_HASH_MULT: usize = 0x9E37_79B1;

/// Encodes a non-`most_freq_bin` logical bin `bin` (`0..num_bins`, `bin != most_freq_bin`)
/// into its unique bundle bin inside `[bin_offset .. bin_offset + num_bins - 1)`.
///
/// The intermediate subtraction `bin - (bin > most_freq_bin) as u16` stays strictly within
/// `0..(num_bins - 1)`, so `bin_offset + rel <= total_bins - 1 <= 65_534` never overflows `u16`.
#[inline]
pub const fn encode_bundle_bin(bin: u16, bin_offset: u16, most_freq_bin: u16) -> u16 {
    bin_offset + (bin - (bin > most_freq_bin) as u16)
}

/// Decodes any bundle-encoded bin `eb` (`0..total_bins`, with `total_bins <= 65_535`) back
/// to a constituent sub-feature's canonical logical bin (`0..num_bins`).
///
/// Maps `[bin_offset .. bin_offset + span)` bijectively onto `{0..num_bins} \ {most_freq_bin}`,
/// and maps `0` as well as all other sub-features' ranges to `most_freq_bin` with zero
/// `u16` wrap-around ambiguity across `0..=65_534`.
#[inline]
pub const fn decode_bundle_bin(eb: u16, bin_offset: u16, span: u16, most_freq_bin: u16) -> u16 {
    let rel = eb.wrapping_sub(bin_offset);
    if rel < span {
        rel + (rel >= most_freq_bin) as u16
    } else {
        most_freq_bin
    }
}

/// Validated EFB graph-coloring and storage configuration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EfbSpec {
    /// Maximum allowed fraction of rows in `[0.0, 1.0)` with `>= 2` simultaneously
    /// non-`most_freq_bin` features in a single bundle (`0.0` => strictly lossless bundling).
    pub max_conflict_rate: f64,
    /// Minimum omitted-zero fraction in `(0.0, 1.0]` to select [`BundledColumn::SparseU8`] /
    /// [`BundledColumn::SparseU16`] over dense bundle storage.
    pub sparse_threshold: f64,
    /// Upper bound on `1 + sum(num_bins - 1)` per bundle (`2..=65_535`).
    pub max_bundle_bins: u16,
}

impl Default for EfbSpec {
    fn default() -> Self {
        Self {
            max_conflict_rate: 1e-4,
            sparse_threshold: 0.7,
            max_bundle_bins: DEFAULT_MAX_BUNDLE_BINS,
        }
    }
}

impl EfbSpec {
    /// Builds a validated [`EfbSpec`] from a [`BinningConfig`] without clamping.
    pub fn from_binning_config(cfg: &BinningConfig) -> Result<Self> {
        cfg.validate()?;
        let spec = Self {
            max_conflict_rate: cfg.max_efb_conflict_rate,
            sparse_threshold: cfg.sparse_threshold,
            max_bundle_bins: DEFAULT_MAX_BUNDLE_BINS,
        };
        spec.validate()?;
        Ok(spec)
    }

    /// Validates all EFB configuration bounds strictly without silent clamping.
    pub fn validate(&self) -> Result<()> {
        if !self.max_conflict_rate.is_finite()
            || self.max_conflict_rate < 0.0
            || self.max_conflict_rate >= 1.0
        {
            return Err(ArborError::InvalidConfig {
                field: "max_conflict_rate",
                reason: format!(
                    "must be finite and in [0.0, 1.0), got {}",
                    self.max_conflict_rate
                ),
            });
        }
        if !self.sparse_threshold.is_finite()
            || self.sparse_threshold <= 0.0
            || self.sparse_threshold > 1.0
        {
            return Err(ArborError::InvalidConfig {
                field: "sparse_threshold",
                reason: format!(
                    "must be finite and in (0.0, 1.0], got {}",
                    self.sparse_threshold
                ),
            });
        }
        if self.max_bundle_bins < 2 {
            return Err(ArborError::InvalidConfig {
                field: "max_bundle_bins",
                reason: format!(
                    "must be in 2..={DEFAULT_MAX_BUNDLE_BINS}, got {}",
                    self.max_bundle_bins
                ),
            });
        }
        Ok(())
    }
}

/// Metadata for one constituent logical feature inside a [`FeatureBundle`].
///
/// Constituent sub-features in a bundle are always sorted in strictly ascending `feature` order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EfbSubFeature {
    /// Zero-based logical feature index in `QuantizedDataset`.
    pub feature: u32,
    /// Starting encoded bin offset inside the bundle (`>= 1`).
    pub bin_offset: u16,
    /// Logical bin count (`meta.num_bins`, `>= 2`).
    pub num_bins: u16,
    /// Logical `most_freq_bin` (`< num_bins`), represented implicitly when the bundle bin is
    /// outside `[bin_offset .. bin_offset + num_bins - 1)`.
    pub most_freq_bin: u16,
}

impl EfbSubFeature {
    /// Returns the number of explicitly encoded non-`most_freq_bin` bins (`num_bins - 1`).
    #[inline]
    pub const fn span(&self) -> u16 {
        self.num_bins.saturating_sub(1)
    }

    /// Decodes a bundle-encoded bin `eb` (`0..total_bins`) into this sub-feature's canonical bin.
    #[inline]
    pub const fn decode_bin(&self, eb: u16) -> u16 {
        decode_bundle_bin(eb, self.bin_offset, self.span(), self.most_freq_bin)
    }
}

/// 64-byte aligned single-value-per-row storage for an EFB [`FeatureBundle`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BundledColumn {
    /// Dense 1-byte-per-row bundle storage (`total_bins <= 256`; bin `0` means all sub-features
    /// equal their respective `most_freq_bin`).
    DenseU8 {
        /// Encoded bundle bin per row (`0..total_bins`) of length `num_rows`.
        bins: AlignedVec<u8, 64>,
    },
    /// Dense 2-byte-per-row bundle storage (`257 <= total_bins <= 65_535`).
    DenseU16 {
        /// Encoded bundle bin per row (`0..total_bins`) of length `num_rows`.
        bins: AlignedVec<u16, 64>,
    },
    /// Sparse 8-bit bundle storage (`total_bins <= 256`), omitting encoded bin `0`.
    SparseU8 {
        /// Logical number of rows.
        num_rows: usize,
        /// Strictly ascending row indices `0..num_rows` where encoded bundle bin `!= 0`.
        row_indices: AlignedVec<u32, 64>,
        /// Encoded bundle bins strictly in `1..total_bins`, aligned 1:1 with `row_indices`.
        bins: AlignedVec<u8, 64>,
    },
    /// Sparse 16-bit bundle storage (`257 <= total_bins <= 65_535`), omitting encoded bin `0`.
    SparseU16 {
        /// Logical number of rows.
        num_rows: usize,
        /// Strictly ascending row indices `0..num_rows` where encoded bundle bin `!= 0`.
        row_indices: AlignedVec<u32, 64>,
        /// Encoded bundle bins strictly in `1..total_bins`, aligned 1:1 with `row_indices`.
        bins: AlignedVec<u16, 64>,
    },
}

impl BundledColumn {
    /// Returns the logical number of rows represented by this bundled column.
    #[inline]
    pub fn num_rows(&self) -> usize {
        match self {
            Self::DenseU8 { bins } => bins.len(),
            Self::DenseU16 { bins } => bins.len(),
            Self::SparseU8 { num_rows, .. } | Self::SparseU16 { num_rows, .. } => *num_rows,
        }
    }

    /// Returns `true` for [`Self::SparseU8`] and [`Self::SparseU16`].
    #[inline]
    pub const fn is_sparse(&self) -> bool {
        matches!(self, Self::SparseU8 { .. } | Self::SparseU16 { .. })
    }

    /// Returns exact active payload bytes (`len * size_of::<T>()`) across backing [`AlignedVec`]s.
    #[inline]
    pub fn storage_bytes(&self) -> usize {
        match self {
            Self::DenseU8 { bins } => bins.len() * core::mem::size_of::<u8>(),
            Self::DenseU16 { bins } => bins.len() * core::mem::size_of::<u16>(),
            Self::SparseU8 {
                row_indices, bins, ..
            } => {
                row_indices.len() * core::mem::size_of::<u32>()
                    + bins.len() * core::mem::size_of::<u8>()
            }
            Self::SparseU16 {
                row_indices, bins, ..
            } => {
                row_indices.len() * core::mem::size_of::<u32>()
                    + bins.len() * core::mem::size_of::<u16>()
            }
        }
    }

    /// Returns exact allocated heap payload bytes (`capacity * size_of::<T>()`) across backing
    /// [`AlignedVec`]s.
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        match self {
            Self::DenseU8 { bins } => bins.capacity() * core::mem::size_of::<u8>(),
            Self::DenseU16 { bins } => bins.capacity() * core::mem::size_of::<u16>(),
            Self::SparseU8 {
                row_indices, bins, ..
            } => {
                row_indices.capacity() * core::mem::size_of::<u32>()
                    + bins.capacity() * core::mem::size_of::<u8>()
            }
            Self::SparseU16 {
                row_indices, bins, ..
            } => {
                row_indices.capacity() * core::mem::size_of::<u32>()
                    + bins.capacity() * core::mem::size_of::<u16>()
            }
        }
    }

    /// Slices pre-validated rows `rows` from this bundled column, preserving storage layout and
    /// 64-byte alignment.
    pub(crate) fn slice_rows(&self, rows: &[u32], strictly_ascending: bool) -> Result<Self> {
        let m = rows.len();
        match self {
            Self::DenseU8 { bins } => {
                let src = bins.as_slice();
                let mut dst = AlignedVec::<u8, 64>::try_with_capacity(m)?;
                for &r in rows {
                    dst.try_push(src[r as usize])?;
                }
                Ok(Self::DenseU8 { bins: dst })
            }
            Self::DenseU16 { bins } => {
                let src = bins.as_slice();
                let mut dst = AlignedVec::<u16, 64>::try_with_capacity(m)?;
                for &r in rows {
                    dst.try_push(src[r as usize])?;
                }
                Ok(Self::DenseU16 { bins: dst })
            }
            Self::SparseU8 {
                row_indices, bins, ..
            } => {
                let (dst_rows, dst_bins) = slice_sparse_bundle_entries(
                    row_indices.as_slice(),
                    bins.as_slice(),
                    rows,
                    strictly_ascending,
                )?;
                Ok(Self::SparseU8 {
                    num_rows: m,
                    row_indices: dst_rows,
                    bins: dst_bins,
                })
            }
            Self::SparseU16 {
                row_indices, bins, ..
            } => {
                let (dst_rows, dst_bins) = slice_sparse_bundle_entries(
                    row_indices.as_slice(),
                    bins.as_slice(),
                    rows,
                    strictly_ascending,
                )?;
                Ok(Self::SparseU16 {
                    num_rows: m,
                    row_indices: dst_rows,
                    bins: dst_bins,
                })
            }
        }
    }

    /// Returns the raw bundle-encoded bin (`0..total_bins`) at `row`.
    ///
    /// Returns [`ArborError::InvalidData`] if `row >= self.num_rows()`.
    #[inline]
    pub fn encoded_bin_at(&self, row: usize) -> Result<u16> {
        const CTX: &str = "BundledColumn::encoded_bin_at";
        match self {
            Self::DenseU8 { bins } => {
                bins.get(row)
                    .copied()
                    .map(u16::from)
                    .ok_or_else(|| ArborError::InvalidData {
                        context: CTX,
                        reason: format!(
                            "row index {row} out of bounds for num_rows={}",
                            bins.len()
                        ),
                    })
            }
            Self::DenseU16 { bins } => {
                bins.get(row)
                    .copied()
                    .ok_or_else(|| ArborError::InvalidData {
                        context: CTX,
                        reason: format!(
                            "row index {row} out of bounds for num_rows={}",
                            bins.len()
                        ),
                    })
            }
            Self::SparseU8 {
                num_rows,
                row_indices,
                bins,
            } => {
                sparse_encoded_bin_at(CTX, *num_rows, row_indices.as_slice(), bins.as_slice(), row)
            }
            Self::SparseU16 {
                num_rows,
                row_indices,
                bins,
            } => {
                sparse_encoded_bin_at(CTX, *num_rows, row_indices.as_slice(), bins.as_slice(), row)
            }
        }
    }
}

/// A validated multi-feature exclusive bundle (`sub_features.len() >= 2`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FeatureBundle {
    sub_features: Vec<EfbSubFeature>,
    total_bins: u16,
    conflict_count: usize,
    column: BundledColumn,
}

/// Complete output of deterministic EFB graph coloring and bundle construction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EfbBundleSet {
    /// Multi-feature bundles sorted in strictly ascending `sub_features[0].feature` order.
    pub bundles: Vec<FeatureBundle>,
    /// Length `n_features`: `Some((bundle_idx, sub_idx))` if `feature` was bundled, else `None`.
    pub feature_to_bundle: Vec<Option<(u32, u16)>>,
}

/// Private helper trait unifying `u8` and `u16` bundle bin values without duplicating kernels.
trait BundleBinVal: Copy {
    fn as_u16(self) -> u16;
    fn as_usize(self) -> usize;
    fn from_validated_u16(v: u16) -> Self;
}

impl BundleBinVal for u8 {
    #[inline]
    fn as_u16(self) -> u16 {
        u16::from(self)
    }

    #[inline]
    fn as_usize(self) -> usize {
        usize::from(self)
    }

    #[inline]
    fn from_validated_u16(v: u16) -> Self {
        v as u8
    }
}

impl BundleBinVal for u16 {
    #[inline]
    fn as_u16(self) -> u16 {
        self
    }

    #[inline]
    fn as_usize(self) -> usize {
        usize::from(self)
    }

    #[inline]
    fn from_validated_u16(v: u16) -> Self {
        v
    }
}

#[inline]
fn sparse_encoded_bin_at<B: BundleBinVal>(
    context: &'static str,
    num_rows: usize,
    row_indices: &[u32],
    bins: &[B],
    row: usize,
) -> Result<u16> {
    if row >= num_rows {
        return Err(ArborError::InvalidData {
            context,
            reason: format!("row index {row} out of bounds for num_rows={num_rows}"),
        });
    }
    let target = u32::try_from(row).map_err(|_| ArborError::InvalidData {
        context,
        reason: format!("row index {row} exceeds u32::MAX"),
    })?;
    match row_indices.binary_search(&target) {
        Ok(idx) => bins
            .get(idx)
            .copied()
            .map(BundleBinVal::as_u16)
            .ok_or_else(|| ArborError::InvalidData {
                context,
                reason: format!(
                    "corrupted sparse bundle: row_indices index {idx} out of bounds for bins len {}",
                    bins.len()
                ),
            }),
        Err(_) => Ok(0),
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

#[cold]
#[inline(never)]
fn invalid_bundle_bin_error(
    context: &'static str,
    pos: usize,
    eb: usize,
    total_bins: u16,
) -> ArborError {
    ArborError::InvalidData {
        context,
        reason: format!(
            "encoded bundle bin {eb} at position {pos} out of bounds for total_bins={total_bins}"
        ),
    }
}

#[cold]
#[inline(never)]
fn invalid_lut_dst_error(
    context: &'static str,
    eb: usize,
    dst: usize,
    group_len: usize,
) -> ArborError {
    ArborError::InvalidData {
        context,
        reason: format!(
            "eb_to_rel_slot_bin[{eb}] = {dst} out of bounds for group slice length {group_len}"
        ),
    }
}

/// Validates O(1) header invariants on a sparse bundled column.
#[inline]
fn validate_sparse_bundle_header(
    context: &'static str,
    num_rows: usize,
    row_indices: &[u32],
    bins_len: usize,
) -> Result<()> {
    if num_rows == 0 || u32::try_from(num_rows).is_err() {
        return Err(ArborError::InvalidData {
            context,
            reason: format!("num_rows must be in 1..={}, got {num_rows}", u32::MAX),
        });
    }
    if row_indices.len() != bins_len {
        return Err(ArborError::ShapeMismatch {
            context,
            expected: row_indices.len(),
            actual: bins_len,
        });
    }
    if row_indices.len() > num_rows {
        return Err(ArborError::InvalidData {
            context,
            reason: format!(
                "sparse bundle entry count {} exceeds num_rows={num_rows}",
                row_indices.len()
            ),
        });
    }
    if let (Some(&first_sp), Some(&last_sp)) = (row_indices.first(), row_indices.last()) {
        if row_indices.len() > 1 && first_sp >= last_sp {
            return Err(ArborError::InvalidData {
                context,
                reason: format!(
                    "sparse bundle row_indices are not strictly ascending: first={first_sp}, last={last_sp}"
                ),
            });
        }
        if (last_sp as usize) >= num_rows {
            return Err(ArborError::InvalidData {
                context,
                reason: format!(
                    "sparse bundle row index {last_sp} out of bounds for num_rows={num_rows}"
                ),
            });
        }
    }
    Ok(())
}

/// Validates O(1) endpoint monotonicity and bounds when caller asserts `indices_known_sorted = Some(true)`.
#[inline]
fn validate_sorted_index_endpoints(
    context: &'static str,
    indices: &[u32],
    num_rows: usize,
) -> Result<()> {
    if let (Some(&first), Some(&last)) = (indices.first(), indices.last()) {
        if first > last {
            return Err(ArborError::InvalidData {
                context,
                reason: format!(
                    "indices_known_sorted=Some(true) violated: first index {first} > last index {last}"
                ),
            });
        }
        if (last as usize) >= num_rows {
            return Err(oob_row_error(context, last, num_rows));
        }
    }
    Ok(())
}

/// Zero-allocation stack lookup filter handling both pre-masked LUTs and unmodified base LUTs
/// when `active_sub_flags` masks out one or more sub-features.
enum EffectiveLut<'a> {
    /// Use `lut` directly (either the caller's slice or a stack-masked `<= 256`-entry scratch
    /// array); every inactive `eb` holds [`INACTIVE_BUNDLE_BIN_SLOT`].
    Direct(&'a [u32]),
    /// Base LUT for `total_bins > 256` paired with runtime sub-feature active flags.
    FilteredU16 {
        lut: &'a [u32],
        flags: &'a [bool],
        subs: &'a [EfbSubFeature],
    },
}

impl EffectiveLut<'_> {
    /// Resolves `eb` (`1..total_bins`) to `Some(dst_rel_slot_bin)` if active, or `None` if masked.
    #[inline]
    fn resolve(&self, eb: usize) -> Option<usize> {
        match self {
            Self::Direct(lut) => {
                let dst = lut[eb];
                if dst == INACTIVE_BUNDLE_BIN_SLOT {
                    None
                } else {
                    Some(dst as usize)
                }
            }
            Self::FilteredU16 { lut, flags, subs } => {
                let dst = lut[eb];
                if dst == INACTIVE_BUNDLE_BIN_SLOT {
                    return None;
                }
                let eb_u16 = eb as u16;
                let pp = subs.partition_point(|s| s.bin_offset <= eb_u16);
                if pp == 0 {
                    return None;
                }
                let sub_idx = pp - 1;
                if flags[sub_idx] {
                    Some(dst as usize)
                } else {
                    None
                }
            }
        }
    }
}

fn slice_sparse_bundle_entries<B: Copy>(
    src_rows: &[u32],
    src_bins: &[B],
    rows: &[u32],
    strictly_ascending: bool,
) -> Result<(AlignedVec<u32, 64>, AlignedVec<B, 64>)> {
    let mut dst_rows = AlignedVec::<u32, 64>::new();
    let mut dst_bins = AlignedVec::<B, 64>::new();
    if src_rows.is_empty() || rows.is_empty() {
        return Ok((dst_rows, dst_bins));
    }
    if strictly_ascending {
        if rows.len().saturating_mul(8) < src_rows.len() {
            let mut sp = 0usize;
            for (new_r, &old_r) in rows.iter().enumerate() {
                if sp >= src_rows.len() {
                    break;
                }
                if src_rows[sp] < old_r {
                    sp += src_rows[sp..].partition_point(|&sr| sr < old_r);
                }
                if sp < src_rows.len() && src_rows[sp] == old_r {
                    dst_rows.try_push(new_r as u32)?;
                    dst_bins.try_push(src_bins[sp])?;
                    sp += 1;
                }
            }
        } else {
            let mut sp = 0usize;
            for (new_r, &old_r) in rows.iter().enumerate() {
                while sp < src_rows.len() && src_rows[sp] < old_r {
                    sp += 1;
                }
                if sp >= src_rows.len() {
                    break;
                }
                if src_rows[sp] == old_r {
                    dst_rows.try_push(new_r as u32)?;
                    dst_bins.try_push(src_bins[sp])?;
                    sp += 1;
                }
            }
        }
    } else {
        for (new_r, &old_r) in rows.iter().enumerate() {
            if let Ok(idx) = src_rows.binary_search(&old_r) {
                dst_rows.try_push(new_r as u32)?;
                dst_bins.try_push(src_bins[idx])?;
            }
        }
    }
    Ok((dst_rows, dst_bins))
}

impl FeatureBundle {
    /// Slices pre-validated rows `rows` from this bundle, preserving all sub-feature metadata and
    /// encoded bin offsets.
    pub(crate) fn slice_rows(&self, rows: &[u32], strictly_ascending: bool) -> Result<Self> {
        let column = self.column.slice_rows(rows, strictly_ascending)?;
        Ok(Self {
            sub_features: self.sub_features.clone(),
            total_bins: self.total_bins,
            conflict_count: if self.conflict_count == 0 {
                0
            } else {
                self.conflict_count.min(rows.len())
            },
            column,
        })
    }

    /// Returns the constituent logical sub-features in strictly ascending `feature` order.
    #[inline]
    pub fn sub_features(&self) -> &[EfbSubFeature] {
        &self.sub_features
    }

    /// Returns the total encoded bin count of this bundle (`1 + sum(num_bins - 1) <= 65_535`).
    #[inline]
    pub const fn total_bins(&self) -> u16 {
        self.total_bins
    }

    /// Returns the total number of dropped conflicting non-`most_freq_bin` entries recorded
    /// during bundle construction (`0` iff lossless bundling).
    #[inline]
    pub const fn conflict_count(&self) -> usize {
        self.conflict_count
    }

    /// Borrows the underlying 64-byte aligned [`BundledColumn`].
    #[inline]
    pub const fn column(&self) -> &BundledColumn {
        &self.column
    }

    /// Returns exact active payload bytes (`len * size_of::<T>()`) of the bundled column.
    #[inline]
    pub fn storage_bytes(&self) -> usize {
        self.column.storage_bytes()
    }

    /// Returns exact allocated heap bytes (`capacity * size_of::<T>()`) of the bundled column.
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.column.memory_bytes()
    }

    /// Returns the logical number of rows represented by this bundle.
    #[inline]
    pub fn num_rows(&self) -> usize {
        self.column.num_rows()
    }

    /// Decodes the canonical bin (`0..sub.num_bins`) for constituent `sub_idx` at `row`.
    ///
    /// Returns [`ArborError::InvalidData`] if `sub_idx` or `row` is out of bounds or if the
    /// stored encoded bin exceeds `self.total_bins()`.
    #[inline]
    pub fn bin_at_sub(&self, row: usize, sub_idx: usize) -> Result<u16> {
        const CTX: &str = "FeatureBundle::bin_at_sub";
        let Some(&sub) = self.sub_features.get(sub_idx) else {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "sub_idx {sub_idx} out of bounds for bundle with {} sub-features",
                    self.sub_features.len()
                ),
            });
        };
        let eb = self.column.encoded_bin_at(row)?;
        if eb >= self.total_bins {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "encoded bundle bin {eb} at row {row} out of bounds for total_bins={}",
                    self.total_bins
                ),
            });
        }
        Ok(sub.decode_bin(eb))
    }

    /// Borrows this bundle as a zero-copy [`PartitionColumn`] (`BundledDenseU8`,
    /// `BundledSparseU8`, `BundledDenseU16`, or `BundledSparseU16`) targeting constituent
    /// sub-feature `sub_idx`.
    ///
    /// Returns [`ArborError::InvalidData`] if `sub_idx` is out of bounds or if the underlying
    /// column/window invariants fail validation.
    #[inline]
    pub fn as_partition_column_for_sub(&self, sub_idx: usize) -> Result<PartitionColumn<'_>> {
        const CTX: &str = "FeatureBundle::as_partition_column_for_sub";
        let Some(&sub) = self.sub_features.get(sub_idx) else {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "sub_idx {sub_idx} out of bounds for bundle with {} sub-features",
                    self.sub_features.len()
                ),
            });
        };
        let window = BundledSubFeatureWindow {
            total_bundle_bins: self.total_bins,
            bin_offset: sub.bin_offset,
            num_bins: sub.num_bins,
            most_freq_bin: sub.most_freq_bin,
        };
        let col = match &self.column {
            BundledColumn::DenseU8 { bins } => PartitionColumn::BundledDenseU8 {
                bins: bins.as_slice(),
                window,
            },
            BundledColumn::DenseU16 { bins } => PartitionColumn::BundledDenseU16 {
                bins: bins.as_slice(),
                window,
            },
            BundledColumn::SparseU8 {
                num_rows,
                row_indices,
                bins,
            } => PartitionColumn::BundledSparseU8 {
                num_rows: *num_rows,
                row_indices: row_indices.as_slice(),
                bins: bins.as_slice(),
                window,
            },
            BundledColumn::SparseU16 {
                num_rows,
                row_indices,
                bins,
            } => PartitionColumn::BundledSparseU16 {
                num_rows: *num_rows,
                row_indices: row_indices.as_slice(),
                bins: bins.as_slice(),
                window,
            },
        };
        col.validate()?;
        Ok(col)
    }

    /// Precomputes a 64-byte aligned lookup table of length `self.total_bins() as usize` mapping
    /// each encoded bundle bin `eb in 1..total_bins` to
    /// `(layout.features()[f].slot_offset - group_slot_start + local_bin) as u32`, where
    /// `group_slot_start = min_{sub} layout.features()[sub.feature].slot_offset`.
    ///
    /// Returns `(group_slot_start, group_slot_len, eb_to_rel_slot_bin)`. Entry `0` is set to
    /// [`INACTIVE_BUNDLE_BIN_SLOT`]. Intended to be allocated once at workspace construction.
    pub fn build_group_rel_slot_lut(
        &self,
        layout: &LeafHistLayout,
    ) -> Result<(usize, usize, AlignedVec<u32, 64>)> {
        const CTX: &str = "FeatureBundle::build_group_rel_slot_lut";
        if self.sub_features.is_empty() {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: "FeatureBundle has no constituent sub-features".to_string(),
            });
        }

        let mut group_slot_start = usize::MAX;
        let mut group_slot_end = 0usize;

        for sub in &self.sub_features {
            let slot_meta = layout.feature_meta(sub.feature as usize)?;
            if slot_meta.is_trivial {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "bundled sub-feature {} is marked trivial in LeafHistLayout",
                        sub.feature
                    ),
                });
            }
            if slot_meta.num_bins != sub.num_bins {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "bundled sub-feature {} has num_bins={}, but LeafHistLayout has {}",
                        sub.feature, sub.num_bins, slot_meta.num_bins
                    ),
                });
            }
            group_slot_start = group_slot_start.min(slot_meta.slot_offset);
            let sub_end = slot_meta
                .slot_offset
                .checked_add(slot_meta.padded_bins)
                .ok_or_else(|| ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "slot_offset + padded_bins overflows usize for feature {}",
                        sub.feature
                    ),
                })?;
            group_slot_end = group_slot_end.max(sub_end);
        }

        let group_slot_len = group_slot_end - group_slot_start;
        // Ensure every relative slot index (< group_slot_len) fits strictly below u32::MAX
        // (INACTIVE_BUNDLE_BIN_SLOT).
        if group_slot_len > u32::MAX as usize {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("group_slot_len ({group_slot_len}) exceeds u32::MAX"),
            });
        }

        let total = usize::from(self.total_bins);
        let mut lut = AlignedVec::<u32, 64>::try_with_capacity(total)?;
        lut.try_resize(total, INACTIVE_BUNDLE_BIN_SLOT)?;

        for sub in &self.sub_features {
            let slot_meta = layout.feature_meta(sub.feature as usize)?;
            let rel_off = slot_meta.slot_offset - group_slot_start;
            for b in 0..sub.num_bins {
                if b == sub.most_freq_bin {
                    continue;
                }
                let eb = usize::from(encode_bundle_bin(b, sub.bin_offset, sub.most_freq_bin));
                if eb >= total {
                    return Err(ArborError::InvalidData {
                        context: CTX,
                        reason: format!(
                            "encoded bin {eb} for feature {} bin {b} exceeds total_bins={total}",
                            sub.feature
                        ),
                    });
                }
                lut[eb] = (rel_off + usize::from(b)) as u32;
            }
        }

        Ok((group_slot_start, group_slot_len, lut))
    }

    /// Resolves `rel_off` inside `group_bins` for an active sub-feature from `eb_to_rel_slot_bin`.
    #[inline]
    fn active_sub_rel_off(
        context: &'static str,
        sub_idx: usize,
        sub: &EfbSubFeature,
        eb_to_rel_slot_bin: &[u32],
        group_bins_len: usize,
        group_counts_len: usize,
    ) -> Result<(usize, usize)> {
        let eb0 = usize::from(sub.bin_offset);
        let dst0 = eb_to_rel_slot_bin[eb0];
        if dst0 == INACTIVE_BUNDLE_BIN_SLOT {
            return Err(ArborError::InvalidData {
                context,
                reason: format!(
                    "active sub-feature {sub_idx} (feature {}) has INACTIVE_BUNDLE_BIN_SLOT at eb={eb0}",
                    sub.feature
                ),
            });
        }
        let b0 = usize::from(sub.most_freq_bin == 0);
        let Some(rel_off) = (dst0 as usize).checked_sub(b0) else {
            return Err(ArborError::InvalidData {
                context,
                reason: format!(
                    "invalid eb_to_rel_slot_bin[{eb0}] = {dst0} for sub-feature {sub_idx} with most_freq_bin={}",
                    sub.most_freq_bin
                ),
            });
        };
        let nb = usize::from(sub.num_bins);
        let Some(rel_end) = rel_off.checked_add(nb) else {
            return Err(ArborError::InvalidData {
                context,
                reason: format!("rel_off ({rel_off}) + num_bins ({nb}) overflows usize"),
            });
        };
        if group_bins_len < rel_end {
            return Err(ArborError::ShapeMismatch {
                context,
                expected: rel_end,
                actual: group_bins_len,
            });
        }
        if group_counts_len < rel_end {
            return Err(ArborError::ShapeMismatch {
                context,
                expected: rel_end,
                actual: group_counts_len,
            });
        }
        Ok((rel_off, rel_end))
    }

    /// Validates LUT/flags, zeroes all active sub-features' slices, and returns `(any_active,
    /// has_inactive)`.
    fn prepare_active_slices(
        &self,
        context: &'static str,
        eb_to_rel_slot_bin: &[u32],
        active_sub_flags: Option<&[bool]>,
        group_bins: &mut [HistBin],
        group_counts: &mut [u32],
    ) -> Result<(bool, bool)> {
        let total = usize::from(self.total_bins);
        if eb_to_rel_slot_bin.len() != total {
            return Err(ArborError::ShapeMismatch {
                context,
                expected: total,
                actual: eb_to_rel_slot_bin.len(),
            });
        }
        if let Some(flags) = active_sub_flags
            && flags.len() != self.sub_features.len()
        {
            return Err(ArborError::ShapeMismatch {
                context,
                expected: self.sub_features.len(),
                actual: flags.len(),
            });
        }

        let mut any_active = false;
        let mut has_inactive = false;
        for (sub_idx, sub) in self.sub_features.iter().enumerate() {
            if active_sub_flags.is_some_and(|flags| !flags[sub_idx]) {
                has_inactive = true;
                continue;
            }
            any_active = true;
            let (rel_off, rel_end) = Self::active_sub_rel_off(
                context,
                sub_idx,
                sub,
                eb_to_rel_slot_bin,
                group_bins.len(),
                group_counts.len(),
            )?;
            group_bins[rel_off..rel_end].fill(HistBin::zero());
            group_counts[rel_off..rel_end].fill(0);
        }
        Ok((any_active, has_inactive))
    }

    /// Builds a zero-allocation [`EffectiveLut`] guaranteeing inactive sub-features are never
    /// written to, whether or not the caller pre-masked `eb_to_rel_slot_bin`.
    fn build_effective_lut<'a>(
        &'a self,
        eb_to_rel_slot_bin: &'a [u32],
        active_sub_flags: Option<&'a [bool]>,
        has_inactive: bool,
        work_rows: usize,
        masked_u8_scratch: &'a mut [u32; 256],
    ) -> EffectiveLut<'a> {
        let Some(flags) = active_sub_flags else {
            return EffectiveLut::Direct(eb_to_rel_slot_bin);
        };
        if !has_inactive {
            return EffectiveLut::Direct(eb_to_rel_slot_bin);
        }
        let total = usize::from(self.total_bins);
        if total <= usize::from(MAX_U8_BINS) {
            masked_u8_scratch[..total].copy_from_slice(eb_to_rel_slot_bin);
            masked_u8_scratch[0] = INACTIVE_BUNDLE_BIN_SLOT;
            for (sub_idx, sub) in self.sub_features.iter().enumerate() {
                if !flags[sub_idx] {
                    let start = usize::from(sub.bin_offset);
                    let end = start + usize::from(sub.span());
                    masked_u8_scratch[start..end].fill(INACTIVE_BUNDLE_BIN_SLOT);
                }
            }
            return EffectiveLut::Direct(&masked_u8_scratch[..total]);
        }
        if work_rows >= total {
            let mut all_masked = true;
            for (sub_idx, sub) in self.sub_features.iter().enumerate() {
                if !flags[sub_idx] {
                    let start = usize::from(sub.bin_offset);
                    let end = start + usize::from(sub.span());
                    if eb_to_rel_slot_bin[start..end]
                        .iter()
                        .any(|&v| v != INACTIVE_BUNDLE_BIN_SLOT)
                    {
                        all_masked = false;
                        break;
                    }
                }
            }
            if all_masked {
                return EffectiveLut::Direct(eb_to_rel_slot_bin);
            }
        }
        EffectiveLut::FilteredU16 {
            lut: eb_to_rel_slot_bin,
            flags,
            subs: &self.sub_features,
        }
    }

    /// Populates all active sub-features' `most_freq_bin` entries directly with `leaf_total`
    /// and `leaf_count` when zero non-zero bundle entries intersect the leaf (`lo == hi`).
    #[allow(clippy::too_many_arguments)]
    fn fill_all_active_mfb(
        &self,
        context: &'static str,
        eb_to_rel_slot_bin: &[u32],
        active_sub_flags: Option<&[bool]>,
        leaf_total: HistBin,
        leaf_count: u32,
        group_bins: &mut [HistBin],
        group_counts: &mut [u32],
    ) -> Result<()> {
        for (sub_idx, sub) in self.sub_features.iter().enumerate() {
            if active_sub_flags.is_some_and(|flags| !flags[sub_idx]) {
                continue;
            }
            let (rel_off, _) = Self::active_sub_rel_off(
                context,
                sub_idx,
                sub,
                eb_to_rel_slot_bin,
                group_bins.len(),
                group_counts.len(),
            )?;
            let mfb_idx = rel_off + usize::from(sub.most_freq_bin);
            group_bins[mfb_idx] = leaf_total;
            group_counts[mfb_idx] = leaf_count;
        }
        Ok(())
    }

    /// Single-pass multi-feature contiguous histogram construction (`0` heap allocations),
    /// automatically dispatching dense bundles to AVX2 on `x86_64` (`KernelBackend::Auto`).
    ///
    /// - `row_range`: contiguous sample slice in `0..self.num_rows()` matching `grads.len()`.
    /// - `leaf_total`: pre-computed sum of `grads` over `row_range`.
    /// - `group_slot_start`: starting bin offset of `group_bins` inside [`LeafHistLayout`]
    ///   (matching the first element returned by [`Self::build_group_rel_slot_lut`]).
    /// - `eb_to_rel_slot_bin`: precomputed lookup table of length `self.total_bins()`.
    /// - `active_sub_flags`: optional slice of length `self.sub_features().len()` selecting
    ///   active sub-features (`None` => all sub-features active).
    /// - `deterministic_1buf`: when `true`, forces strictly sequential 1-buffer row accumulation
    ///   even for `DenseU8` so `ColWise`, lossless EFB, and `RowMajorMultiValBin` match to `0` ULPs.
    #[allow(clippy::too_many_arguments)]
    pub fn build_histograms_contiguous(
        &self,
        row_range: Range<usize>,
        grads: &[GradHess],
        leaf_total: HistBin,
        group_slot_start: usize,
        eb_to_rel_slot_bin: &[u32],
        active_sub_flags: Option<&[bool]>,
        deterministic_1buf: bool,
        group_bins: &mut [HistBin],
        group_counts: &mut [u32],
    ) -> Result<()> {
        self.build_histograms_contiguous_with_backend(
            row_range,
            grads,
            leaf_total,
            group_slot_start,
            eb_to_rel_slot_bin,
            active_sub_flags,
            deterministic_1buf,
            group_bins,
            group_counts,
            KernelBackend::Auto,
        )
    }

    /// Single-pass multi-feature contiguous histogram construction with explicit [`KernelBackend`]
    /// selection (`0`-ULP `Scalar == Avx2` bit identity across `DenseU8` and `DenseU16` bundles).
    #[allow(clippy::too_many_arguments)]
    pub fn build_histograms_contiguous_with_backend(
        &self,
        row_range: Range<usize>,
        grads: &[GradHess],
        leaf_total: HistBin,
        group_slot_start: usize,
        eb_to_rel_slot_bin: &[u32],
        active_sub_flags: Option<&[bool]>,
        deterministic_1buf: bool,
        group_bins: &mut [HistBin],
        group_counts: &mut [u32],
        backend: KernelBackend,
    ) -> Result<()> {
        const CTX: &str = "FeatureBundle::build_histograms_contiguous";
        let resolved = backend.resolve()?;
        let _ = group_slot_start;
        let num_rows = self.num_rows();
        if row_range.start > row_range.end || row_range.end > num_rows {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "row_range {}..{} out of bounds for num_rows={num_rows}",
                    row_range.start, row_range.end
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
        let Ok(leaf_count) = u32::try_from(row_range.len()) else {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("row_range length {} exceeds u32::MAX", row_range.len()),
            });
        };

        let (any_active, has_inactive) = self.prepare_active_slices(
            CTX,
            eb_to_rel_slot_bin,
            active_sub_flags,
            group_bins,
            group_counts,
        )?;

        // Validate sparse headers before any early return on empty leaf or all-inactive bundle.
        match &self.column {
            BundledColumn::SparseU8 {
                num_rows: sp_rows,
                row_indices,
                bins,
            } => validate_sparse_bundle_header(CTX, *sp_rows, row_indices.as_slice(), bins.len())?,
            BundledColumn::SparseU16 {
                num_rows: sp_rows,
                row_indices,
                bins,
            } => validate_sparse_bundle_header(CTX, *sp_rows, row_indices.as_slice(), bins.len())?,
            BundledColumn::DenseU8 { .. } | BundledColumn::DenseU16 { .. } => {}
        }

        if leaf_count == 0 || !any_active {
            return Ok(());
        }

        match &self.column {
            BundledColumn::DenseU8 { bins } => {
                let mut masked_u8 = [INACTIVE_BUNDLE_BIN_SLOT; 256];
                let eff_lut = self.build_effective_lut(
                    eb_to_rel_slot_bin,
                    active_sub_flags,
                    has_inactive,
                    row_range.len(),
                    &mut masked_u8,
                );
                let slice = &bins.as_slice()[row_range.clone()];
                let total = usize::from(self.total_bins);
                let used_avx2 = match eff_lut {
                    EffectiveLut::Direct(direct_lut) => {
                        crate::kernels::histogram::try_build_bundle_hist_dense_u8_contiguous_avx2(
                            resolved,
                            CTX,
                            slice,
                            grads,
                            self.total_bins,
                            direct_lut,
                            deterministic_1buf,
                            group_bins,
                            group_counts,
                        )?
                    }
                    EffectiveLut::FilteredU16 { .. } => false,
                };
                if !used_avx2 {
                    if !deterministic_1buf && slice.len() >= 4 * total {
                        self.scatter_dense_u8_contiguous_4buf(
                            CTX,
                            slice,
                            grads,
                            &eff_lut,
                            group_bins,
                            group_counts,
                        )?;
                    } else {
                        self.scatter_dense_contiguous_1buf(
                            CTX,
                            slice,
                            grads,
                            &eff_lut,
                            group_bins,
                            group_counts,
                        )?;
                    }
                }
                self.reconstruct_all_active_mfb_dense_contiguous(
                    CTX,
                    slice,
                    grads,
                    leaf_count,
                    leaf_total,
                    eb_to_rel_slot_bin,
                    active_sub_flags,
                    group_bins,
                    group_counts,
                )
            }
            BundledColumn::DenseU16 { bins } => {
                let mut masked_u8 = [INACTIVE_BUNDLE_BIN_SLOT; 256];
                let eff_lut = self.build_effective_lut(
                    eb_to_rel_slot_bin,
                    active_sub_flags,
                    has_inactive,
                    row_range.len(),
                    &mut masked_u8,
                );
                let slice = &bins.as_slice()[row_range.clone()];
                let used_avx2 = match eff_lut {
                    EffectiveLut::Direct(direct_lut) => {
                        crate::kernels::histogram::try_build_bundle_hist_dense_u16_contiguous_avx2(
                            resolved,
                            CTX,
                            slice,
                            grads,
                            self.total_bins,
                            direct_lut,
                            group_bins,
                            group_counts,
                        )?
                    }
                    EffectiveLut::FilteredU16 { .. } => false,
                };
                if !used_avx2 {
                    self.scatter_dense_contiguous_1buf(
                        CTX,
                        slice,
                        grads,
                        &eff_lut,
                        group_bins,
                        group_counts,
                    )?;
                }
                self.reconstruct_all_active_mfb_dense_contiguous(
                    CTX,
                    slice,
                    grads,
                    leaf_count,
                    leaf_total,
                    eb_to_rel_slot_bin,
                    active_sub_flags,
                    group_bins,
                    group_counts,
                )
            }
            BundledColumn::SparseU8 {
                row_indices, bins, ..
            } => self.build_histograms_sparse_contiguous_impl(
                CTX,
                row_indices.as_slice(),
                bins.as_slice(),
                row_range,
                grads,
                leaf_count,
                leaf_total,
                eb_to_rel_slot_bin,
                active_sub_flags,
                has_inactive,
                group_bins,
                group_counts,
            ),
            BundledColumn::SparseU16 {
                row_indices, bins, ..
            } => self.build_histograms_sparse_contiguous_impl(
                CTX,
                row_indices.as_slice(),
                bins.as_slice(),
                row_range,
                grads,
                leaf_count,
                leaf_total,
                eb_to_rel_slot_bin,
                active_sub_flags,
                has_inactive,
                group_bins,
                group_counts,
            ),
        }
    }

    /// High-precision [`GradHessF64`] counterpart to [`Self::build_histograms_contiguous`]
    /// (`0` heap allocations; LLVM SLP-vectorized safe 4-buffer `DenseU8` path when
    /// `!deterministic_1buf`, and `0`-ULP parity with `ColWise`/`RowMajorMultiValBin` when
    /// `deterministic_1buf = true`).
    #[allow(clippy::too_many_arguments)]
    pub fn build_histograms_contiguous_f64(
        &self,
        row_range: Range<usize>,
        grads: &[GradHessF64],
        leaf_total: HistBin,
        group_slot_start: usize,
        eb_to_rel_slot_bin: &[u32],
        active_sub_flags: Option<&[bool]>,
        deterministic_1buf: bool,
        group_bins: &mut [HistBin],
        group_counts: &mut [u32],
    ) -> Result<()> {
        self.build_histograms_contiguous_scalar_generic(
            row_range,
            grads,
            leaf_total,
            group_slot_start,
            eb_to_rel_slot_bin,
            active_sub_flags,
            deterministic_1buf,
            group_bins,
            group_counts,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build_histograms_contiguous_scalar_generic<G: GradSample>(
        &self,
        row_range: Range<usize>,
        grads: &[G],
        leaf_total: HistBin,
        group_slot_start: usize,
        eb_to_rel_slot_bin: &[u32],
        active_sub_flags: Option<&[bool]>,
        deterministic_1buf: bool,
        group_bins: &mut [HistBin],
        group_counts: &mut [u32],
    ) -> Result<()> {
        const CTX: &str = "FeatureBundle::build_histograms_contiguous";
        let _ = group_slot_start;
        let num_rows = self.num_rows();
        if row_range.start > row_range.end || row_range.end > num_rows {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "row_range {}..{} out of bounds for num_rows={num_rows}",
                    row_range.start, row_range.end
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
        let Ok(leaf_count) = u32::try_from(row_range.len()) else {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("row_range length {} exceeds u32::MAX", row_range.len()),
            });
        };

        let (any_active, has_inactive) = self.prepare_active_slices(
            CTX,
            eb_to_rel_slot_bin,
            active_sub_flags,
            group_bins,
            group_counts,
        )?;

        match &self.column {
            BundledColumn::SparseU8 {
                num_rows: sp_rows,
                row_indices,
                bins,
            } => validate_sparse_bundle_header(CTX, *sp_rows, row_indices.as_slice(), bins.len())?,
            BundledColumn::SparseU16 {
                num_rows: sp_rows,
                row_indices,
                bins,
            } => validate_sparse_bundle_header(CTX, *sp_rows, row_indices.as_slice(), bins.len())?,
            BundledColumn::DenseU8 { .. } | BundledColumn::DenseU16 { .. } => {}
        }

        if leaf_count == 0 || !any_active {
            return Ok(());
        }

        match &self.column {
            BundledColumn::DenseU8 { bins } => {
                let mut masked_u8 = [INACTIVE_BUNDLE_BIN_SLOT; 256];
                let eff_lut = self.build_effective_lut(
                    eb_to_rel_slot_bin,
                    active_sub_flags,
                    has_inactive,
                    row_range.len(),
                    &mut masked_u8,
                );
                let slice = &bins.as_slice()[row_range.clone()];
                let total = usize::from(self.total_bins);
                if !deterministic_1buf && slice.len() >= 4 * total {
                    self.scatter_dense_u8_contiguous_4buf(
                        CTX,
                        slice,
                        grads,
                        &eff_lut,
                        group_bins,
                        group_counts,
                    )?;
                } else {
                    self.scatter_dense_contiguous_1buf(
                        CTX,
                        slice,
                        grads,
                        &eff_lut,
                        group_bins,
                        group_counts,
                    )?;
                }
                self.reconstruct_all_active_mfb_dense_contiguous(
                    CTX,
                    slice,
                    grads,
                    leaf_count,
                    leaf_total,
                    eb_to_rel_slot_bin,
                    active_sub_flags,
                    group_bins,
                    group_counts,
                )
            }
            BundledColumn::DenseU16 { bins } => {
                let mut masked_u8 = [INACTIVE_BUNDLE_BIN_SLOT; 256];
                let eff_lut = self.build_effective_lut(
                    eb_to_rel_slot_bin,
                    active_sub_flags,
                    has_inactive,
                    row_range.len(),
                    &mut masked_u8,
                );
                let slice = &bins.as_slice()[row_range.clone()];
                self.scatter_dense_contiguous_1buf(
                    CTX,
                    slice,
                    grads,
                    &eff_lut,
                    group_bins,
                    group_counts,
                )?;
                self.reconstruct_all_active_mfb_dense_contiguous(
                    CTX,
                    slice,
                    grads,
                    leaf_count,
                    leaf_total,
                    eb_to_rel_slot_bin,
                    active_sub_flags,
                    group_bins,
                    group_counts,
                )
            }
            BundledColumn::SparseU8 {
                row_indices, bins, ..
            } => self.build_histograms_sparse_contiguous_impl(
                CTX,
                row_indices.as_slice(),
                bins.as_slice(),
                row_range,
                grads,
                leaf_count,
                leaf_total,
                eb_to_rel_slot_bin,
                active_sub_flags,
                has_inactive,
                group_bins,
                group_counts,
            ),
            BundledColumn::SparseU16 {
                row_indices, bins, ..
            } => self.build_histograms_sparse_contiguous_impl(
                CTX,
                row_indices.as_slice(),
                bins.as_slice(),
                row_range,
                grads,
                leaf_count,
                leaf_total,
                eb_to_rel_slot_bin,
                active_sub_flags,
                has_inactive,
                group_bins,
                group_counts,
            ),
        }
    }

    /// Single-pass multi-feature indexed histogram construction (`0` heap allocations),
    /// automatically dispatching dense bundles to AVX2 on `x86_64` (`KernelBackend::Auto`).
    ///
    /// - `indices`: sample row indices in `0..self.num_rows()` matching `ordered_grads.len()`.
    /// - `indices_known_sorted`: `Some(true)` if `indices` is monotone non-decreasing (enabling
    ///   3-tier sparse dispatch with duplicate bagged-row support), `Some(false)` to force direct
    ///   per-row lookup, or `None` to auto-detect monotonicity.
    /// - `leaf_total`: pre-computed sum of `ordered_grads`.
    /// - `group_slot_start`: starting bin offset of `group_bins` inside [`LeafHistLayout`].
    /// - `eb_to_rel_slot_bin`: precomputed lookup table of length `self.total_bins()`.
    /// - `active_sub_flags`: optional slice of length `self.sub_features().len()` (`None` => all).
    /// - `deterministic_1buf`: when `true`, forces strictly sequential 1-buffer row-position
    ///   accumulation for `0`-ULP parity with `ColWise` and `RowMajorMultiValBin`.
    #[allow(clippy::too_many_arguments)]
    pub fn build_histograms_indexed(
        &self,
        indices: &[u32],
        ordered_grads: &[GradHess],
        indices_known_sorted: Option<bool>,
        leaf_total: HistBin,
        group_slot_start: usize,
        eb_to_rel_slot_bin: &[u32],
        active_sub_flags: Option<&[bool]>,
        deterministic_1buf: bool,
        group_bins: &mut [HistBin],
        group_counts: &mut [u32],
    ) -> Result<()> {
        self.build_histograms_indexed_with_backend(
            indices,
            ordered_grads,
            indices_known_sorted,
            leaf_total,
            group_slot_start,
            eb_to_rel_slot_bin,
            active_sub_flags,
            deterministic_1buf,
            group_bins,
            group_counts,
            KernelBackend::Auto,
        )
    }

    /// Single-pass multi-feature indexed histogram construction with explicit [`KernelBackend`]
    /// selection (`0`-ULP `Scalar == Avx2` bit identity across `DenseU8` and `DenseU16` bundles).
    #[allow(clippy::too_many_arguments)]
    pub fn build_histograms_indexed_with_backend(
        &self,
        indices: &[u32],
        ordered_grads: &[GradHess],
        indices_known_sorted: Option<bool>,
        leaf_total: HistBin,
        group_slot_start: usize,
        eb_to_rel_slot_bin: &[u32],
        active_sub_flags: Option<&[bool]>,
        deterministic_1buf: bool,
        group_bins: &mut [HistBin],
        group_counts: &mut [u32],
        backend: KernelBackend,
    ) -> Result<()> {
        const CTX: &str = "FeatureBundle::build_histograms_indexed";
        let resolved = backend.resolve()?;
        let _ = group_slot_start;
        if indices.len() != ordered_grads.len() {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: indices.len(),
                actual: ordered_grads.len(),
            });
        }
        let Ok(leaf_count) = u32::try_from(indices.len()) else {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("index count {} exceeds u32::MAX", indices.len()),
            });
        };

        let (any_active, has_inactive) = self.prepare_active_slices(
            CTX,
            eb_to_rel_slot_bin,
            active_sub_flags,
            group_bins,
            group_counts,
        )?;

        match &self.column {
            BundledColumn::SparseU8 {
                num_rows: sp_rows,
                row_indices,
                bins,
            } => validate_sparse_bundle_header(CTX, *sp_rows, row_indices.as_slice(), bins.len())?,
            BundledColumn::SparseU16 {
                num_rows: sp_rows,
                row_indices,
                bins,
            } => validate_sparse_bundle_header(CTX, *sp_rows, row_indices.as_slice(), bins.len())?,
            BundledColumn::DenseU8 { .. } | BundledColumn::DenseU16 { .. } => {}
        }

        if indices_known_sorted == Some(true) {
            validate_sorted_index_endpoints(CTX, indices, self.num_rows())?;
        }

        if leaf_count == 0 || !any_active {
            return Ok(());
        }

        match &self.column {
            BundledColumn::DenseU8 { bins } => {
                let mut masked_u8 = [INACTIVE_BUNDLE_BIN_SLOT; 256];
                let eff_lut = self.build_effective_lut(
                    eb_to_rel_slot_bin,
                    active_sub_flags,
                    has_inactive,
                    indices.len(),
                    &mut masked_u8,
                );
                let total = usize::from(self.total_bins);
                let used_avx2 = match eff_lut {
                    EffectiveLut::Direct(direct_lut) => {
                        crate::kernels::histogram::try_build_bundle_hist_dense_u8_indexed_avx2(
                            resolved,
                            CTX,
                            bins.as_slice(),
                            indices,
                            ordered_grads,
                            self.total_bins,
                            direct_lut,
                            deterministic_1buf,
                            group_bins,
                            group_counts,
                        )?
                    }
                    EffectiveLut::FilteredU16 { .. } => false,
                };
                if !used_avx2 {
                    if !deterministic_1buf && indices.len() >= 4 * total {
                        self.scatter_dense_u8_indexed_4buf(
                            CTX,
                            bins.as_slice(),
                            indices,
                            ordered_grads,
                            &eff_lut,
                            group_bins,
                            group_counts,
                        )?;
                    } else {
                        self.scatter_dense_indexed_1buf(
                            CTX,
                            bins.as_slice(),
                            indices,
                            ordered_grads,
                            &eff_lut,
                            group_bins,
                            group_counts,
                        )?;
                    }
                }
                self.reconstruct_all_active_mfb_dense_indexed(
                    CTX,
                    bins.as_slice(),
                    indices,
                    ordered_grads,
                    leaf_count,
                    leaf_total,
                    eb_to_rel_slot_bin,
                    active_sub_flags,
                    group_bins,
                    group_counts,
                )
            }
            BundledColumn::DenseU16 { bins } => {
                let mut masked_u8 = [INACTIVE_BUNDLE_BIN_SLOT; 256];
                let eff_lut = self.build_effective_lut(
                    eb_to_rel_slot_bin,
                    active_sub_flags,
                    has_inactive,
                    indices.len(),
                    &mut masked_u8,
                );
                let used_avx2 = match eff_lut {
                    EffectiveLut::Direct(direct_lut) => {
                        crate::kernels::histogram::try_build_bundle_hist_dense_u16_indexed_avx2(
                            resolved,
                            CTX,
                            bins.as_slice(),
                            indices,
                            ordered_grads,
                            self.total_bins,
                            direct_lut,
                            group_bins,
                            group_counts,
                        )?
                    }
                    EffectiveLut::FilteredU16 { .. } => false,
                };
                if !used_avx2 {
                    self.scatter_dense_indexed_1buf(
                        CTX,
                        bins.as_slice(),
                        indices,
                        ordered_grads,
                        &eff_lut,
                        group_bins,
                        group_counts,
                    )?;
                }
                self.reconstruct_all_active_mfb_dense_indexed(
                    CTX,
                    bins.as_slice(),
                    indices,
                    ordered_grads,
                    leaf_count,
                    leaf_total,
                    eb_to_rel_slot_bin,
                    active_sub_flags,
                    group_bins,
                    group_counts,
                )
            }
            BundledColumn::SparseU8 {
                num_rows,
                row_indices,
                bins,
            } => self.build_histograms_sparse_indexed_impl(
                CTX,
                *num_rows,
                row_indices.as_slice(),
                bins.as_slice(),
                indices,
                ordered_grads,
                indices_known_sorted,
                leaf_count,
                leaf_total,
                eb_to_rel_slot_bin,
                active_sub_flags,
                has_inactive,
                group_bins,
                group_counts,
            ),
            BundledColumn::SparseU16 {
                num_rows,
                row_indices,
                bins,
            } => self.build_histograms_sparse_indexed_impl(
                CTX,
                *num_rows,
                row_indices.as_slice(),
                bins.as_slice(),
                indices,
                ordered_grads,
                indices_known_sorted,
                leaf_count,
                leaf_total,
                eb_to_rel_slot_bin,
                active_sub_flags,
                has_inactive,
                group_bins,
                group_counts,
            ),
        }
    }

    /// High-precision [`GradHessF64`] counterpart to [`Self::build_histograms_indexed`]
    /// (`0` heap allocations; `0`-ULP parity with `ColWise`/`RowMajorMultiValBin` when
    /// `deterministic_1buf = true`).
    #[allow(clippy::too_many_arguments)]
    pub fn build_histograms_indexed_f64(
        &self,
        indices: &[u32],
        ordered_grads: &[GradHessF64],
        indices_known_sorted: Option<bool>,
        leaf_total: HistBin,
        group_slot_start: usize,
        eb_to_rel_slot_bin: &[u32],
        active_sub_flags: Option<&[bool]>,
        deterministic_1buf: bool,
        group_bins: &mut [HistBin],
        group_counts: &mut [u32],
    ) -> Result<()> {
        self.build_histograms_indexed_scalar_generic(
            indices,
            ordered_grads,
            indices_known_sorted,
            leaf_total,
            group_slot_start,
            eb_to_rel_slot_bin,
            active_sub_flags,
            deterministic_1buf,
            group_bins,
            group_counts,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build_histograms_indexed_scalar_generic<G: GradSample>(
        &self,
        indices: &[u32],
        ordered_grads: &[G],
        indices_known_sorted: Option<bool>,
        leaf_total: HistBin,
        group_slot_start: usize,
        eb_to_rel_slot_bin: &[u32],
        active_sub_flags: Option<&[bool]>,
        deterministic_1buf: bool,
        group_bins: &mut [HistBin],
        group_counts: &mut [u32],
    ) -> Result<()> {
        const CTX: &str = "FeatureBundle::build_histograms_indexed";
        let _ = group_slot_start;
        if indices.len() != ordered_grads.len() {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: indices.len(),
                actual: ordered_grads.len(),
            });
        }
        let Ok(leaf_count) = u32::try_from(indices.len()) else {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("index count {} exceeds u32::MAX", indices.len()),
            });
        };

        let (any_active, has_inactive) = self.prepare_active_slices(
            CTX,
            eb_to_rel_slot_bin,
            active_sub_flags,
            group_bins,
            group_counts,
        )?;

        match &self.column {
            BundledColumn::SparseU8 {
                num_rows: sp_rows,
                row_indices,
                bins,
            } => validate_sparse_bundle_header(CTX, *sp_rows, row_indices.as_slice(), bins.len())?,
            BundledColumn::SparseU16 {
                num_rows: sp_rows,
                row_indices,
                bins,
            } => validate_sparse_bundle_header(CTX, *sp_rows, row_indices.as_slice(), bins.len())?,
            BundledColumn::DenseU8 { .. } | BundledColumn::DenseU16 { .. } => {}
        }

        if indices_known_sorted == Some(true) {
            validate_sorted_index_endpoints(CTX, indices, self.num_rows())?;
        }

        if leaf_count == 0 || !any_active {
            return Ok(());
        }

        match &self.column {
            BundledColumn::DenseU8 { bins } => {
                let mut masked_u8 = [INACTIVE_BUNDLE_BIN_SLOT; 256];
                let eff_lut = self.build_effective_lut(
                    eb_to_rel_slot_bin,
                    active_sub_flags,
                    has_inactive,
                    indices.len(),
                    &mut masked_u8,
                );
                let total = usize::from(self.total_bins);
                if !deterministic_1buf && indices.len() >= 4 * total {
                    self.scatter_dense_u8_indexed_4buf(
                        CTX,
                        bins.as_slice(),
                        indices,
                        ordered_grads,
                        &eff_lut,
                        group_bins,
                        group_counts,
                    )?;
                } else {
                    self.scatter_dense_indexed_1buf(
                        CTX,
                        bins.as_slice(),
                        indices,
                        ordered_grads,
                        &eff_lut,
                        group_bins,
                        group_counts,
                    )?;
                }
                self.reconstruct_all_active_mfb_dense_indexed(
                    CTX,
                    bins.as_slice(),
                    indices,
                    ordered_grads,
                    leaf_count,
                    leaf_total,
                    eb_to_rel_slot_bin,
                    active_sub_flags,
                    group_bins,
                    group_counts,
                )
            }
            BundledColumn::DenseU16 { bins } => {
                let mut masked_u8 = [INACTIVE_BUNDLE_BIN_SLOT; 256];
                let eff_lut = self.build_effective_lut(
                    eb_to_rel_slot_bin,
                    active_sub_flags,
                    has_inactive,
                    indices.len(),
                    &mut masked_u8,
                );
                self.scatter_dense_indexed_1buf(
                    CTX,
                    bins.as_slice(),
                    indices,
                    ordered_grads,
                    &eff_lut,
                    group_bins,
                    group_counts,
                )?;
                self.reconstruct_all_active_mfb_dense_indexed(
                    CTX,
                    bins.as_slice(),
                    indices,
                    ordered_grads,
                    leaf_count,
                    leaf_total,
                    eb_to_rel_slot_bin,
                    active_sub_flags,
                    group_bins,
                    group_counts,
                )
            }
            BundledColumn::SparseU8 {
                num_rows,
                row_indices,
                bins,
            } => self.build_histograms_sparse_indexed_impl(
                CTX,
                *num_rows,
                row_indices.as_slice(),
                bins.as_slice(),
                indices,
                ordered_grads,
                indices_known_sorted,
                leaf_count,
                leaf_total,
                eb_to_rel_slot_bin,
                active_sub_flags,
                has_inactive,
                group_bins,
                group_counts,
            ),
            BundledColumn::SparseU16 {
                num_rows,
                row_indices,
                bins,
            } => self.build_histograms_sparse_indexed_impl(
                CTX,
                *num_rows,
                row_indices.as_slice(),
                bins.as_slice(),
                indices,
                ordered_grads,
                indices_known_sorted,
                leaf_count,
                leaf_total,
                eb_to_rel_slot_bin,
                active_sub_flags,
                has_inactive,
                group_bins,
                group_counts,
            ),
        }
    }

    /// Deterministic multi-block contiguous bundle histogram builder (`(((0 + H_0) + H_1) + ...)`),
    /// providing `O(log nnz)` whole-leaf empty-sparse skip, `O(1)` per-block empty-sparse skip,
    /// and stack touched-bin sparse merging (`0` heap allocations, `0`-ULP identical to calling
    /// [`Self::build_histograms_contiguous`] with `deterministic_1buf = true` + [`merge_histograms`]
    /// per block).
    #[allow(clippy::too_many_arguments)]
    pub fn build_histograms_det_multi_block_contiguous(
        &self,
        row_range: Range<usize>,
        grads: &[GradHess],
        block_totals: &[HistBin],
        b_row: usize,
        group_slot_start: usize,
        eb_to_rel_slot_bin: &[u32],
        active_sub_flags: Option<&[bool]>,
        tmp_bins: &mut [HistBin],
        tmp_counts: &mut [u32],
        group_bins: &mut [HistBin],
        group_counts: &mut [u32],
    ) -> Result<()> {
        self.build_histograms_det_multi_block_contiguous_generic(
            row_range,
            grads,
            block_totals,
            b_row,
            group_slot_start,
            eb_to_rel_slot_bin,
            active_sub_flags,
            tmp_bins,
            tmp_counts,
            group_bins,
            group_counts,
            |rr, g, bt, tb, tc| {
                self.build_histograms_contiguous_with_backend(
                    rr,
                    g,
                    bt,
                    group_slot_start,
                    eb_to_rel_slot_bin,
                    active_sub_flags,
                    true,
                    tb,
                    tc,
                    KernelBackend::Auto,
                )
            },
        )
    }

    /// High-precision [`GradHessF64`] counterpart to
    /// [`Self::build_histograms_det_multi_block_contiguous`] (`0` heap allocations, `0`-ULP
    /// parity across `ColWise`, lossless EFB, and `RowMajorMultiValBin`).
    #[allow(clippy::too_many_arguments)]
    pub fn build_histograms_det_multi_block_contiguous_f64(
        &self,
        row_range: Range<usize>,
        grads: &[GradHessF64],
        block_totals: &[HistBin],
        b_row: usize,
        group_slot_start: usize,
        eb_to_rel_slot_bin: &[u32],
        active_sub_flags: Option<&[bool]>,
        tmp_bins: &mut [HistBin],
        tmp_counts: &mut [u32],
        group_bins: &mut [HistBin],
        group_counts: &mut [u32],
    ) -> Result<()> {
        self.build_histograms_det_multi_block_contiguous_generic(
            row_range,
            grads,
            block_totals,
            b_row,
            group_slot_start,
            eb_to_rel_slot_bin,
            active_sub_flags,
            tmp_bins,
            tmp_counts,
            group_bins,
            group_counts,
            |rr, g, bt, tb, tc| {
                self.build_histograms_contiguous_scalar_generic(
                    rr,
                    g,
                    bt,
                    group_slot_start,
                    eb_to_rel_slot_bin,
                    active_sub_flags,
                    true,
                    tb,
                    tc,
                )
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build_histograms_det_multi_block_contiguous_generic<G, F>(
        &self,
        row_range: Range<usize>,
        grads: &[G],
        block_totals: &[HistBin],
        b_row: usize,
        _group_slot_start: usize,
        eb_to_rel_slot_bin: &[u32],
        active_sub_flags: Option<&[bool]>,
        tmp_bins: &mut [HistBin],
        tmp_counts: &mut [u32],
        group_bins: &mut [HistBin],
        group_counts: &mut [u32],
        mut build_dense_block: F,
    ) -> Result<()>
    where
        G: GradSample,
        F: FnMut(Range<usize>, &[G], HistBin, &mut [HistBin], &mut [u32]) -> Result<()>,
    {
        const CTX: &str = "FeatureBundle::build_histograms_det_multi_block_contiguous";
        let num_rows = self.num_rows();
        if b_row == 0 {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: "b_row must be >= 1, got 0".to_string(),
            });
        }
        if row_range.start > row_range.end || row_range.end > num_rows {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "row_range {}..{} out of bounds for num_rows={num_rows}",
                    row_range.start, row_range.end
                ),
            });
        }
        let leaf_rows = row_range.len();
        if grads.len() != leaf_rows {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: leaf_rows,
                actual: grads.len(),
            });
        }
        if u32::try_from(leaf_rows).is_err() {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("row_range length {leaf_rows} exceeds u32::MAX"),
            });
        }
        let expected_blocks = if leaf_rows == 0 {
            0
        } else {
            leaf_rows.div_ceil(b_row)
        };
        if block_totals.len() != expected_blocks {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: expected_blocks,
                actual: block_totals.len(),
            });
        }

        let (any_active, has_inactive) = self.prepare_active_slices(
            CTX,
            eb_to_rel_slot_bin,
            active_sub_flags,
            group_bins,
            group_counts,
        )?;
        // Validate `tmp_bins`/`tmp_counts` bounds for active sub-features without zeroing yet.
        for (sub_idx, sub) in self.sub_features.iter().enumerate() {
            if active_sub_flags.is_some_and(|flags| !flags[sub_idx]) {
                continue;
            }
            let _ = Self::active_sub_rel_off(
                CTX,
                sub_idx,
                sub,
                eb_to_rel_slot_bin,
                tmp_bins.len(),
                tmp_counts.len(),
            )?;
        }

        match &self.column {
            BundledColumn::SparseU8 {
                num_rows: sp_rows,
                row_indices,
                bins,
            } => validate_sparse_bundle_header(CTX, *sp_rows, row_indices.as_slice(), bins.len())?,
            BundledColumn::SparseU16 {
                num_rows: sp_rows,
                row_indices,
                bins,
            } => validate_sparse_bundle_header(CTX, *sp_rows, row_indices.as_slice(), bins.len())?,
            BundledColumn::DenseU8 { .. } | BundledColumn::DenseU16 { .. } => {}
        }

        if leaf_rows == 0 || !any_active {
            return Ok(());
        }

        match &self.column {
            BundledColumn::SparseU8 {
                row_indices, bins, ..
            } => self.build_det_multi_block_sparse_contiguous_impl(
                CTX,
                row_indices.as_slice(),
                bins.as_slice(),
                row_range,
                grads,
                block_totals,
                b_row,
                eb_to_rel_slot_bin,
                active_sub_flags,
                has_inactive,
                tmp_bins,
                tmp_counts,
                group_bins,
                group_counts,
            ),
            BundledColumn::SparseU16 {
                row_indices, bins, ..
            } => self.build_det_multi_block_sparse_contiguous_impl(
                CTX,
                row_indices.as_slice(),
                bins.as_slice(),
                row_range,
                grads,
                block_totals,
                b_row,
                eb_to_rel_slot_bin,
                active_sub_flags,
                has_inactive,
                tmp_bins,
                tmp_counts,
                group_bins,
                group_counts,
            ),
            BundledColumn::DenseU8 { .. } | BundledColumn::DenseU16 { .. } => {
                for (b, &bt) in block_totals.iter().enumerate() {
                    let b_start = b * b_row;
                    let b_end = (b_start + b_row).min(leaf_rows);
                    build_dense_block(
                        (row_range.start + b_start)..(row_range.start + b_end),
                        &grads[b_start..b_end],
                        bt,
                        tmp_bins,
                        tmp_counts,
                    )?;
                    self.merge_active_subs_from_tmp(
                        CTX,
                        eb_to_rel_slot_bin,
                        active_sub_flags,
                        tmp_bins,
                        tmp_counts,
                        group_bins,
                        group_counts,
                    )?;
                }
                Ok(())
            }
        }
    }

    /// Deterministic multi-block indexed bundle histogram builder (`(((0 + H_0) + H_1) + ...)`),
    /// providing `O(log nnz)` whole-leaf empty-sparse skip, `O(1)` per-block empty-sparse skip,
    /// and stack touched-bin sparse merging (`0` heap allocations, `0`-ULP identical to calling
    /// [`Self::build_histograms_indexed`] with `deterministic_1buf = true` + [`merge_histograms`]
    /// per block).
    #[allow(clippy::too_many_arguments)]
    pub fn build_histograms_det_multi_block_indexed(
        &self,
        indices: &[u32],
        ordered_grads: &[GradHess],
        indices_known_sorted: Option<bool>,
        block_totals: &[HistBin],
        b_row: usize,
        group_slot_start: usize,
        eb_to_rel_slot_bin: &[u32],
        active_sub_flags: Option<&[bool]>,
        tmp_bins: &mut [HistBin],
        tmp_counts: &mut [u32],
        group_bins: &mut [HistBin],
        group_counts: &mut [u32],
    ) -> Result<()> {
        self.build_histograms_det_multi_block_indexed_generic(
            indices,
            ordered_grads,
            indices_known_sorted,
            block_totals,
            b_row,
            group_slot_start,
            eb_to_rel_slot_bin,
            active_sub_flags,
            tmp_bins,
            tmp_counts,
            group_bins,
            group_counts,
            |idx, og, bt, tb, tc| {
                self.build_histograms_indexed_with_backend(
                    idx,
                    og,
                    indices_known_sorted,
                    bt,
                    group_slot_start,
                    eb_to_rel_slot_bin,
                    active_sub_flags,
                    true,
                    tb,
                    tc,
                    KernelBackend::Auto,
                )
            },
        )
    }

    /// High-precision [`GradHessF64`] counterpart to
    /// [`Self::build_histograms_det_multi_block_indexed`] (`0` heap allocations, `0`-ULP parity
    /// across `ColWise`, lossless EFB, and `RowMajorMultiValBin`).
    #[allow(clippy::too_many_arguments)]
    pub fn build_histograms_det_multi_block_indexed_f64(
        &self,
        indices: &[u32],
        ordered_grads: &[GradHessF64],
        indices_known_sorted: Option<bool>,
        block_totals: &[HistBin],
        b_row: usize,
        group_slot_start: usize,
        eb_to_rel_slot_bin: &[u32],
        active_sub_flags: Option<&[bool]>,
        tmp_bins: &mut [HistBin],
        tmp_counts: &mut [u32],
        group_bins: &mut [HistBin],
        group_counts: &mut [u32],
    ) -> Result<()> {
        self.build_histograms_det_multi_block_indexed_generic(
            indices,
            ordered_grads,
            indices_known_sorted,
            block_totals,
            b_row,
            group_slot_start,
            eb_to_rel_slot_bin,
            active_sub_flags,
            tmp_bins,
            tmp_counts,
            group_bins,
            group_counts,
            |idx, og, bt, tb, tc| {
                self.build_histograms_indexed_scalar_generic(
                    idx,
                    og,
                    indices_known_sorted,
                    bt,
                    group_slot_start,
                    eb_to_rel_slot_bin,
                    active_sub_flags,
                    true,
                    tb,
                    tc,
                )
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build_histograms_det_multi_block_indexed_generic<G, F>(
        &self,
        indices: &[u32],
        ordered_grads: &[G],
        indices_known_sorted: Option<bool>,
        block_totals: &[HistBin],
        b_row: usize,
        group_slot_start: usize,
        eb_to_rel_slot_bin: &[u32],
        active_sub_flags: Option<&[bool]>,
        tmp_bins: &mut [HistBin],
        tmp_counts: &mut [u32],
        group_bins: &mut [HistBin],
        group_counts: &mut [u32],
        mut build_dense_block: F,
    ) -> Result<()>
    where
        G: GradSample,
        F: FnMut(&[u32], &[G], HistBin, &mut [HistBin], &mut [u32]) -> Result<()>,
    {
        const CTX: &str = "FeatureBundle::build_histograms_det_multi_block_indexed";
        if b_row == 0 {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: "b_row must be >= 1, got 0".to_string(),
            });
        }
        let leaf_rows = indices.len();
        if ordered_grads.len() != leaf_rows {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: leaf_rows,
                actual: ordered_grads.len(),
            });
        }
        if u32::try_from(leaf_rows).is_err() {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("index count {leaf_rows} exceeds u32::MAX"),
            });
        }
        let expected_blocks = if leaf_rows == 0 {
            0
        } else {
            leaf_rows.div_ceil(b_row)
        };
        if block_totals.len() != expected_blocks {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: expected_blocks,
                actual: block_totals.len(),
            });
        }

        let (any_active, has_inactive) = self.prepare_active_slices(
            CTX,
            eb_to_rel_slot_bin,
            active_sub_flags,
            group_bins,
            group_counts,
        )?;
        for (sub_idx, sub) in self.sub_features.iter().enumerate() {
            if active_sub_flags.is_some_and(|flags| !flags[sub_idx]) {
                continue;
            }
            let _ = Self::active_sub_rel_off(
                CTX,
                sub_idx,
                sub,
                eb_to_rel_slot_bin,
                tmp_bins.len(),
                tmp_counts.len(),
            )?;
        }

        match &self.column {
            BundledColumn::SparseU8 {
                num_rows: sp_rows,
                row_indices,
                bins,
            } => validate_sparse_bundle_header(CTX, *sp_rows, row_indices.as_slice(), bins.len())?,
            BundledColumn::SparseU16 {
                num_rows: sp_rows,
                row_indices,
                bins,
            } => validate_sparse_bundle_header(CTX, *sp_rows, row_indices.as_slice(), bins.len())?,
            BundledColumn::DenseU8 { .. } | BundledColumn::DenseU16 { .. } => {}
        }

        if indices_known_sorted == Some(true) {
            validate_sorted_index_endpoints(CTX, indices, self.num_rows())?;
        }

        if leaf_rows == 0 || !any_active {
            return Ok(());
        }

        match &self.column {
            BundledColumn::SparseU8 {
                num_rows,
                row_indices,
                bins,
            } => self.build_det_multi_block_sparse_indexed_impl(
                CTX,
                *num_rows,
                row_indices.as_slice(),
                bins.as_slice(),
                indices,
                ordered_grads,
                indices_known_sorted,
                block_totals,
                b_row,
                group_slot_start,
                eb_to_rel_slot_bin,
                active_sub_flags,
                has_inactive,
                tmp_bins,
                tmp_counts,
                group_bins,
                group_counts,
            ),
            BundledColumn::SparseU16 {
                num_rows,
                row_indices,
                bins,
            } => self.build_det_multi_block_sparse_indexed_impl(
                CTX,
                *num_rows,
                row_indices.as_slice(),
                bins.as_slice(),
                indices,
                ordered_grads,
                indices_known_sorted,
                block_totals,
                b_row,
                group_slot_start,
                eb_to_rel_slot_bin,
                active_sub_flags,
                has_inactive,
                tmp_bins,
                tmp_counts,
                group_bins,
                group_counts,
            ),
            BundledColumn::DenseU8 { .. } | BundledColumn::DenseU16 { .. } => {
                for (b, &bt) in block_totals.iter().enumerate() {
                    let b_start = b * b_row;
                    let b_end = (b_start + b_row).min(leaf_rows);
                    build_dense_block(
                        &indices[b_start..b_end],
                        &ordered_grads[b_start..b_end],
                        bt,
                        tmp_bins,
                        tmp_counts,
                    )?;
                    self.merge_active_subs_from_tmp(
                        CTX,
                        eb_to_rel_slot_bin,
                        active_sub_flags,
                        tmp_bins,
                        tmp_counts,
                        group_bins,
                        group_counts,
                    )?;
                }
                Ok(())
            }
        }
    }

    /// Merges all active sub-features from `tmp_*` into `group_*`.
    #[allow(clippy::too_many_arguments)]
    fn merge_active_subs_from_tmp(
        &self,
        context: &'static str,
        eb_to_rel_slot_bin: &[u32],
        active_sub_flags: Option<&[bool]>,
        tmp_bins: &[HistBin],
        tmp_counts: &[u32],
        group_bins: &mut [HistBin],
        group_counts: &mut [u32],
    ) -> Result<()> {
        for (sub_idx, sub) in self.sub_features.iter().enumerate() {
            if active_sub_flags.is_some_and(|flags| !flags[sub_idx]) {
                continue;
            }
            let (rel_off, rel_end) = Self::active_sub_rel_off(
                context,
                sub_idx,
                sub,
                eb_to_rel_slot_bin,
                group_bins.len(),
                group_counts.len(),
            )?;
            merge_histograms(
                &mut group_bins[rel_off..rel_end],
                &mut group_counts[rel_off..rel_end],
                &tmp_bins[rel_off..rel_end],
                &tmp_counts[rel_off..rel_end],
                KernelBackend::Auto,
            )?;
        }
        Ok(())
    }

    /// Adds an empty-non-mfb block (`block_total, block_count`) to every active sub-feature's
    /// `most_freq_bin` slot in `O(n_active_subs)`.
    #[allow(clippy::too_many_arguments)]
    fn add_empty_block_to_all_active_mfb<F>(
        &self,
        context: &'static str,
        block_count: u32,
        block_total: HistBin,
        eb_to_rel_slot_bin: &[u32],
        active_sub_flags: Option<&[bool]>,
        group_bins: &mut [HistBin],
        group_counts: &mut [u32],
        fallback_sum_block: F,
    ) -> Result<()>
    where
        F: FnOnce() -> HistBin,
    {
        if block_count == 0 {
            return Ok(());
        }
        let mfb_hist = if block_total.sum_grad.is_finite()
            && block_total.sum_hess.is_finite()
            && block_total.sum_hess >= 0.0
        {
            block_total
        } else {
            let diff = HistBin::subtract(block_total, HistBin::zero());
            if !check_bin_cancellation(block_total, HistBin::zero(), diff) {
                diff
            } else {
                fallback_sum_block()
            }
        };
        for (sub_idx, sub) in self.sub_features.iter().enumerate() {
            if active_sub_flags.is_some_and(|flags| !flags[sub_idx]) {
                continue;
            }
            let (rel_off, _) = Self::active_sub_rel_off(
                context,
                sub_idx,
                sub,
                eb_to_rel_slot_bin,
                group_bins.len(),
                group_counts.len(),
            )?;
            let mfb_idx = rel_off + usize::from(sub.most_freq_bin);
            let next_cnt = group_counts[mfb_idx]
                .checked_add(block_count)
                .ok_or_else(|| {
                    count_overflow_error(context, mfb_idx, group_counts[mfb_idx], block_count)
                })?;
            group_bins[mfb_idx].add_assign(mfb_hist);
            group_counts[mfb_idx] = next_cnt;
        }
        Ok(())
    }

    /// Flushes a sparse bundle block whose distinct touched encoded bundle bins fit in `touched_eb`
    /// (`<= BUNDLE_MULTI_BLOCK_TOUCHED_CAP`), walking `self.sub_features` in lockstep with sorted
    /// `touched_eb` (which preserves exact ascending `(sub_idx, local_bin)` order!) for `O(1)`
    /// untouched sub-feature updates and zero full-slice re-zeroing.
    #[allow(clippy::too_many_arguments)]
    fn flush_bundle_touched_block<F>(
        &self,
        context: &'static str,
        block_count: u32,
        block_total: HistBin,
        eb_to_rel_slot_bin: &[u32],
        active_sub_flags: Option<&[bool]>,
        touched_eb: &mut [u16],
        tmp_bins: &mut [HistBin],
        tmp_counts: &mut [u32],
        group_bins: &mut [HistBin],
        group_counts: &mut [u32],
        mut fallback_sum_sub_mfb: F,
    ) -> Result<()>
    where
        F: FnMut(&EfbSubFeature) -> Result<HistBin>,
    {
        if touched_eb.len() <= 32 {
            insertion_sort_u16(touched_eb);
        } else {
            touched_eb.sort_unstable();
        }
        let n_touched = touched_eb.len();
        let mut ti = 0usize;

        for (sub_idx, sub) in self.sub_features.iter().enumerate() {
            if active_sub_flags.is_some_and(|flags| !flags[sub_idx]) {
                continue;
            }
            let (rel_off, _) = Self::active_sub_rel_off(
                context,
                sub_idx,
                sub,
                eb_to_rel_slot_bin,
                group_bins.len(),
                group_counts.len(),
            )?;
            let mfb_idx = rel_off + usize::from(sub.most_freq_bin);
            let sub_start = usize::from(sub.bin_offset);
            let sub_end = sub_start + usize::from(sub.span());

            while ti < n_touched && usize::from(touched_eb[ti]) < sub_start {
                ti += 1;
            }
            let t_lo = ti;
            while ti < n_touched && usize::from(touched_eb[ti]) < sub_end {
                ti += 1;
            }
            let t_hi = ti;

            if t_lo == t_hi {
                // Zero non-mfb hits for this sub-feature in block `b`: O(1) mfb update!
                let mfb_hist = if block_total.sum_grad.is_finite()
                    && block_total.sum_hess.is_finite()
                    && block_total.sum_hess >= 0.0
                {
                    block_total
                } else {
                    let diff = HistBin::subtract(block_total, HistBin::zero());
                    if !check_bin_cancellation(block_total, HistBin::zero(), diff) {
                        diff
                    } else {
                        fallback_sum_sub_mfb(sub)?
                    }
                };
                let next_cnt = group_counts[mfb_idx]
                    .checked_add(block_count)
                    .ok_or_else(|| {
                        count_overflow_error(context, mfb_idx, group_counts[mfb_idx], block_count)
                    })?;
                group_bins[mfb_idx].add_assign(mfb_hist);
                group_counts[mfb_idx] = next_cnt;
                continue;
            }

            let mut non_mfb_sum = HistBin::zero();
            let mut non_mfb_count = 0u32;
            for &eb in &touched_eb[t_lo..t_hi] {
                let dst = eb_to_rel_slot_bin[usize::from(eb)] as usize;
                let c = tmp_counts[dst];
                non_mfb_count = non_mfb_count
                    .checked_add(c)
                    .ok_or_else(|| count_overflow_error(context, dst, non_mfb_count, c))?;
                if c > 0 {
                    non_mfb_sum.add_assign(tmp_bins[dst]);
                }
            }

            let Some(mfb_count) = block_count.checked_sub(non_mfb_count) else {
                return Err(ArborError::InvalidData {
                    context,
                    reason: format!(
                        "non-default bin count ({non_mfb_count}) exceeds block_count ({block_count})"
                    ),
                });
            };
            let mfb_hist = if mfb_count == 0 {
                HistBin::zero()
            } else if non_mfb_count == 0
                && block_total.sum_grad.is_finite()
                && block_total.sum_hess.is_finite()
                && block_total.sum_hess >= 0.0
            {
                block_total
            } else {
                let diff = HistBin::subtract(block_total, non_mfb_sum);
                if !check_bin_cancellation(block_total, non_mfb_sum, diff) {
                    diff
                } else {
                    fallback_sum_sub_mfb(sub)?
                }
            };

            if group_counts[mfb_idx].checked_add(mfb_count).is_none() {
                return Err(count_overflow_error(
                    context,
                    mfb_idx,
                    group_counts[mfb_idx],
                    mfb_count,
                ));
            }
            for &eb in &touched_eb[t_lo..t_hi] {
                let dst = eb_to_rel_slot_bin[usize::from(eb)] as usize;
                if group_counts[dst].checked_add(tmp_counts[dst]).is_none() {
                    return Err(count_overflow_error(
                        context,
                        dst,
                        group_counts[dst],
                        tmp_counts[dst],
                    ));
                }
            }

            group_bins[mfb_idx].add_assign(mfb_hist);
            group_counts[mfb_idx] += mfb_count;
            for &eb in &touched_eb[t_lo..t_hi] {
                let dst = eb_to_rel_slot_bin[usize::from(eb)] as usize;
                group_bins[dst].add_assign(tmp_bins[dst]);
                group_counts[dst] += tmp_counts[dst];
                tmp_bins[dst] = HistBin::zero();
                tmp_counts[dst] = 0;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn build_det_multi_block_sparse_contiguous_impl<B: BundleBinVal, G: GradSample>(
        &self,
        context: &'static str,
        row_indices: &[u32],
        sparse_bins: &[B],
        row_range: Range<usize>,
        grads: &[G],
        block_totals: &[HistBin],
        b_row: usize,
        eb_to_rel_slot_bin: &[u32],
        active_sub_flags: Option<&[bool]>,
        has_inactive: bool,
        tmp_bins: &mut [HistBin],
        tmp_counts: &mut [u32],
        group_bins: &mut [HistBin],
        group_counts: &mut [u32],
    ) -> Result<()> {
        let leaf_rows = row_range.len();
        let lo_leaf = row_indices.partition_point(|&r| (r as usize) < row_range.start);
        let hi_leaf =
            lo_leaf + row_indices[lo_leaf..].partition_point(|&r| (r as usize) < row_range.end);

        if lo_leaf == hi_leaf {
            // O(log nnz + num_blocks + n_subs) whole-leaf zero-NNZ fast path!
            let mut mfb_hist = HistBin::zero();
            let mut mfb_count = 0u32;
            for (b, &bt) in block_totals.iter().enumerate() {
                let b_start = b * b_row;
                let b_end = (b_start + b_row).min(leaf_rows);
                let block_count = (b_end - b_start) as u32;
                let blk_hist =
                    if bt.sum_grad.is_finite() && bt.sum_hess.is_finite() && bt.sum_hess >= 0.0 {
                        bt
                    } else {
                        let diff = HistBin::subtract(bt, HistBin::zero());
                        if !check_bin_cancellation(bt, HistBin::zero(), diff) {
                            diff
                        } else {
                            let mut s = HistBin::zero();
                            for &gh in &grads[b_start..b_end] {
                                gh.accumulate_into(&mut s);
                            }
                            s
                        }
                    };
                mfb_hist.add_assign(blk_hist);
                mfb_count += block_count;
            }
            return self.fill_all_active_mfb(
                context,
                eb_to_rel_slot_bin,
                active_sub_flags,
                mfb_hist,
                mfb_count,
                group_bins,
                group_counts,
            );
        }

        let mut masked_u8 = [INACTIVE_BUNDLE_BIN_SLOT; 256];
        let eff_lut = self.build_effective_lut(
            eb_to_rel_slot_bin,
            active_sub_flags,
            has_inactive,
            hi_leaf - lo_leaf,
            &mut masked_u8,
        );
        let active_total_bins: usize = self
            .sub_features
            .iter()
            .enumerate()
            .filter(|(idx, _)| !active_sub_flags.is_some_and(|f| !f[*idx]))
            .map(|(_, s)| usize::from(s.num_bins))
            .sum();
        let touched_limit = (active_total_bins / 4).min(BUNDLE_MULTI_BLOCK_TOUCHED_CAP);
        let total = usize::from(self.total_bins);
        let group_len = group_bins
            .len()
            .min(group_counts.len())
            .min(tmp_bins.len())
            .min(tmp_counts.len());

        let mut tmp_zeroed = false;
        let mut sp_cur = lo_leaf;

        for (b, &bt) in block_totals.iter().enumerate() {
            let b_start = b * b_row;
            let b_end = (b_start + b_row).min(leaf_rows);
            let block_count = (b_end - b_start) as u32;
            let blk_start = row_range.start + b_start;
            let blk_end = row_range.start + b_end;
            let blk_grads = &grads[b_start..b_end];

            let lo = sp_cur
                + row_indices[sp_cur..hi_leaf].partition_point(|&r| (r as usize) < blk_start);
            let hi = lo + row_indices[lo..hi_leaf].partition_point(|&r| (r as usize) < blk_end);
            sp_cur = hi;

            if lo == hi {
                self.add_empty_block_to_all_active_mfb(
                    context,
                    block_count,
                    bt,
                    eb_to_rel_slot_bin,
                    active_sub_flags,
                    group_bins,
                    group_counts,
                    || {
                        let mut s = HistBin::zero();
                        for &gh in blk_grads {
                            gh.accumulate_into(&mut s);
                        }
                        s
                    },
                )?;
                continue;
            }

            if lo > 0 && row_indices[lo] <= row_indices[lo - 1] {
                return Err(ArborError::InvalidData {
                    context,
                    reason: format!(
                        "sparse bundle row_indices are not strictly ascending at entry {lo}: {} followed by {}",
                        row_indices[lo - 1],
                        row_indices[lo]
                    ),
                });
            }

            if !tmp_zeroed {
                let _ = self.prepare_active_slices(
                    context,
                    eb_to_rel_slot_bin,
                    active_sub_flags,
                    tmp_bins,
                    tmp_counts,
                )?;
                tmp_zeroed = true;
            }

            let mut touched_eb = [0u16; BUNDLE_MULTI_BLOCK_TOUCHED_CAP];
            let mut n_touched = 0usize;
            let mut overflowed = touched_limit == 0;
            let mut any_hit = false;

            for p in lo..hi {
                let sp_row = row_indices[p];
                if p > lo && sp_row <= row_indices[p - 1] {
                    return Err(ArborError::InvalidData {
                        context,
                        reason: format!(
                            "sparse bundle row_indices are not strictly ascending at entry {p}: {} followed by {sp_row}",
                            row_indices[p - 1]
                        ),
                    });
                }
                let rid = sp_row as usize;
                if rid < blk_start || rid >= blk_end {
                    return Err(ArborError::InvalidData {
                        context,
                        reason: format!(
                            "sparse bundle row index {rid} at entry {p} outside row_range {blk_start}..{blk_end}"
                        ),
                    });
                }
                let eb = sparse_bins[p].as_usize();
                if eb == 0 || eb >= total {
                    return Err(ArborError::InvalidData {
                        context,
                        reason: format!(
                            "sparse bundle bin {eb} at entry {p} (row {rid}) must be in 1..{total}"
                        ),
                    });
                }
                if let Some(dst) = eff_lut.resolve(eb) {
                    if dst >= group_len {
                        return Err(invalid_lut_dst_error(context, eb, dst, group_len));
                    }
                    if !overflowed && tmp_counts[dst] == 0 {
                        if n_touched < touched_limit {
                            touched_eb[n_touched] = eb as u16;
                            n_touched += 1;
                        } else {
                            overflowed = true;
                        }
                    }
                    any_hit = true;
                    let gh = blk_grads[rid - blk_start];
                    gh.accumulate_into(&mut tmp_bins[dst]);
                    tmp_counts[dst] += 1;
                }
            }

            if !any_hit {
                self.add_empty_block_to_all_active_mfb(
                    context,
                    block_count,
                    bt,
                    eb_to_rel_slot_bin,
                    active_sub_flags,
                    group_bins,
                    group_counts,
                    || {
                        let mut s = HistBin::zero();
                        for &gh in blk_grads {
                            gh.accumulate_into(&mut s);
                        }
                        s
                    },
                )?;
            } else if !overflowed {
                self.flush_bundle_touched_block(
                    context,
                    block_count,
                    bt,
                    eb_to_rel_slot_bin,
                    active_sub_flags,
                    &mut touched_eb[..n_touched],
                    tmp_bins,
                    tmp_counts,
                    group_bins,
                    group_counts,
                    |sub| {
                        let mut mfb_hist = HistBin::zero();
                        let mut sp = lo;
                        for (offset, &gh) in blk_grads.iter().enumerate() {
                            let r = (blk_start + offset) as u32;
                            while sp < hi && row_indices[sp] < r {
                                sp += 1;
                            }
                            let is_mfb = if sp < hi && row_indices[sp] == r {
                                let eb = sparse_bins[sp].as_u16();
                                sp += 1;
                                sub.decode_bin(eb) == sub.most_freq_bin
                            } else {
                                true
                            };
                            if is_mfb {
                                gh.accumulate_into(&mut mfb_hist);
                            }
                        }
                        Ok(mfb_hist)
                    },
                )?;
            } else {
                for (sub_idx, sub) in self.sub_features.iter().enumerate() {
                    if active_sub_flags.is_some_and(|flags| !flags[sub_idx]) {
                        continue;
                    }
                    let (rel_off, rel_end) = Self::active_sub_rel_off(
                        context,
                        sub_idx,
                        sub,
                        eb_to_rel_slot_bin,
                        group_bins.len(),
                        group_counts.len(),
                    )?;
                    reconstruct_most_freq_bin_from_hist(
                        context,
                        &mut tmp_bins[rel_off..rel_end],
                        &mut tmp_counts[rel_off..rel_end],
                        sub.num_bins,
                        sub.most_freq_bin,
                        block_count,
                        bt,
                        || {
                            let mut mfb_hist = HistBin::zero();
                            let mut sp = lo;
                            for (offset, &gh) in blk_grads.iter().enumerate() {
                                let r = (blk_start + offset) as u32;
                                while sp < hi && row_indices[sp] < r {
                                    sp += 1;
                                }
                                let is_mfb = if sp < hi && row_indices[sp] == r {
                                    let eb = sparse_bins[sp].as_u16();
                                    sp += 1;
                                    sub.decode_bin(eb) == sub.most_freq_bin
                                } else {
                                    true
                                };
                                if is_mfb {
                                    gh.accumulate_into(&mut mfb_hist);
                                }
                            }
                            Ok(mfb_hist)
                        },
                    )?;
                    merge_histograms(
                        &mut group_bins[rel_off..rel_end],
                        &mut group_counts[rel_off..rel_end],
                        &tmp_bins[rel_off..rel_end],
                        &tmp_counts[rel_off..rel_end],
                        KernelBackend::Auto,
                    )?;
                }
                tmp_zeroed = false;
            }
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn build_det_multi_block_sparse_indexed_impl<B: BundleBinVal, G: GradSample>(
        &self,
        context: &'static str,
        num_rows: usize,
        row_indices: &[u32],
        sparse_bins: &[B],
        indices: &[u32],
        ordered_grads: &[G],
        indices_known_sorted: Option<bool>,
        block_totals: &[HistBin],
        b_row: usize,
        group_slot_start: usize,
        eb_to_rel_slot_bin: &[u32],
        active_sub_flags: Option<&[bool]>,
        has_inactive: bool,
        tmp_bins: &mut [HistBin],
        tmp_counts: &mut [u32],
        group_bins: &mut [HistBin],
        group_counts: &mut [u32],
    ) -> Result<()> {
        let leaf_rows = indices.len();
        let is_sorted = match indices_known_sorted {
            Some(true) => {
                validate_sorted_index_endpoints(context, indices, num_rows)?;
                true
            }
            Some(false) => false,
            None => {
                let mut sorted = true;
                let mut prev = 0u32;
                for (pos, &rid) in indices.iter().enumerate() {
                    if (rid as usize) >= num_rows {
                        return Err(oob_row_error(context, rid, num_rows));
                    }
                    if pos > 0 && rid < prev {
                        sorted = false;
                    }
                    prev = rid;
                }
                sorted
            }
        };

        if !is_sorted {
            for (b, &bt) in block_totals.iter().enumerate() {
                let b_start = b * b_row;
                let b_end = (b_start + b_row).min(leaf_rows);
                self.build_histograms_indexed_scalar_generic(
                    &indices[b_start..b_end],
                    &ordered_grads[b_start..b_end],
                    Some(false),
                    bt,
                    group_slot_start,
                    eb_to_rel_slot_bin,
                    active_sub_flags,
                    true,
                    tmp_bins,
                    tmp_counts,
                )?;
                self.merge_active_subs_from_tmp(
                    context,
                    eb_to_rel_slot_bin,
                    active_sub_flags,
                    tmp_bins,
                    tmp_counts,
                    group_bins,
                    group_counts,
                )?;
            }
            return Ok(());
        }

        let first_leaf = indices[0];
        let last_leaf = indices[leaf_rows - 1];
        let lo_leaf = row_indices.partition_point(|&r| r < first_leaf);
        let hi_leaf = lo_leaf + row_indices[lo_leaf..].partition_point(|&r| r <= last_leaf);

        if lo_leaf == hi_leaf {
            let mut mfb_hist = HistBin::zero();
            let mut mfb_count = 0u32;
            for (b, &bt) in block_totals.iter().enumerate() {
                let b_start = b * b_row;
                let b_end = (b_start + b_row).min(leaf_rows);
                let block_count = (b_end - b_start) as u32;
                let blk_hist =
                    if bt.sum_grad.is_finite() && bt.sum_hess.is_finite() && bt.sum_hess >= 0.0 {
                        bt
                    } else {
                        let diff = HistBin::subtract(bt, HistBin::zero());
                        if !check_bin_cancellation(bt, HistBin::zero(), diff) {
                            diff
                        } else {
                            let mut s = HistBin::zero();
                            for &gh in &ordered_grads[b_start..b_end] {
                                gh.accumulate_into(&mut s);
                            }
                            s
                        }
                    };
                mfb_hist.add_assign(blk_hist);
                mfb_count += block_count;
            }
            return self.fill_all_active_mfb(
                context,
                eb_to_rel_slot_bin,
                active_sub_flags,
                mfb_hist,
                mfb_count,
                group_bins,
                group_counts,
            );
        }

        let mut masked_u8 = [INACTIVE_BUNDLE_BIN_SLOT; 256];
        let eff_lut = self.build_effective_lut(
            eb_to_rel_slot_bin,
            active_sub_flags,
            has_inactive,
            (hi_leaf - lo_leaf).min(leaf_rows),
            &mut masked_u8,
        );
        let active_total_bins: usize = self
            .sub_features
            .iter()
            .enumerate()
            .filter(|(idx, _)| !active_sub_flags.is_some_and(|f| !f[*idx]))
            .map(|(_, s)| usize::from(s.num_bins))
            .sum();
        let touched_limit = (active_total_bins / 4).min(BUNDLE_MULTI_BLOCK_TOUCHED_CAP);
        let total = usize::from(self.total_bins);
        let group_len = group_bins
            .len()
            .min(group_counts.len())
            .min(tmp_bins.len())
            .min(tmp_counts.len());

        let mut tmp_zeroed = false;
        let mut sp_cur = lo_leaf;

        for (b, &bt) in block_totals.iter().enumerate() {
            let b_start = b * b_row;
            let b_end = (b_start + b_row).min(leaf_rows);
            let blk_indices = &indices[b_start..b_end];
            let blk_grads = &ordered_grads[b_start..b_end];
            let block_count = blk_indices.len() as u32;

            validate_sorted_index_endpoints(context, blk_indices, num_rows)?;
            let first_rid = blk_indices[0];
            let last_rid = blk_indices[blk_indices.len() - 1];
            let lo = sp_cur + row_indices[sp_cur..hi_leaf].partition_point(|&r| r < first_rid);
            let hi = lo + row_indices[lo..hi_leaf].partition_point(|&r| r <= last_rid);
            sp_cur = if hi > lo && row_indices[hi - 1] == last_rid {
                hi - 1
            } else {
                hi
            };

            if lo == hi {
                self.add_empty_block_to_all_active_mfb(
                    context,
                    block_count,
                    bt,
                    eb_to_rel_slot_bin,
                    active_sub_flags,
                    group_bins,
                    group_counts,
                    || {
                        let mut s = HistBin::zero();
                        for &gh in blk_grads {
                            gh.accumulate_into(&mut s);
                        }
                        s
                    },
                )?;
                continue;
            }

            if lo > 0 && row_indices[lo] <= row_indices[lo - 1] {
                return Err(ArborError::InvalidData {
                    context,
                    reason: format!(
                        "sparse bundle row_indices are not strictly ascending at entry {lo}: {} followed by {}",
                        row_indices[lo - 1],
                        row_indices[lo]
                    ),
                });
            }

            if !tmp_zeroed {
                let _ = self.prepare_active_slices(
                    context,
                    eb_to_rel_slot_bin,
                    active_sub_flags,
                    tmp_bins,
                    tmp_counts,
                )?;
                tmp_zeroed = true;
            }

            let mut touched_eb = [0u16; BUNDLE_MULTI_BLOCK_TOUCHED_CAP];
            let mut n_touched = 0usize;
            let mut overflowed = touched_limit == 0;
            let mut any_hit = false;

            if (hi - lo).saturating_mul(16) < blk_indices.len() {
                let mut cursor = 0usize;
                for p in lo..hi {
                    let sp_row = row_indices[p];
                    if p > lo && sp_row <= row_indices[p - 1] {
                        return Err(ArborError::InvalidData {
                            context,
                            reason: format!(
                                "sparse bundle row_indices are not strictly ascending at entry {p}: {} followed by {sp_row}",
                                row_indices[p - 1]
                            ),
                        });
                    }
                    if (sp_row as usize) >= num_rows {
                        return Err(ArborError::InvalidData {
                            context,
                            reason: format!(
                                "sparse bundle row index {sp_row} at entry {p} out of bounds for num_rows={num_rows}"
                            ),
                        });
                    }
                    let pos = cursor + blk_indices[cursor..].partition_point(|&r| r < sp_row);
                    cursor = pos;
                    if cursor >= blk_indices.len() {
                        continue;
                    }
                    if blk_indices[cursor] == sp_row {
                        let eb = sparse_bins[p].as_usize();
                        if eb == 0 || eb >= total {
                            return Err(ArborError::InvalidData {
                                context,
                                reason: format!(
                                    "sparse bundle bin {eb} at entry {p} (row {sp_row}) must be in 1..{total}"
                                ),
                            });
                        }
                        if let Some(dst) = eff_lut.resolve(eb) {
                            if dst >= group_len {
                                return Err(invalid_lut_dst_error(context, eb, dst, group_len));
                            }
                            if !overflowed && tmp_counts[dst] == 0 {
                                if n_touched < touched_limit {
                                    touched_eb[n_touched] = eb as u16;
                                    n_touched += 1;
                                } else {
                                    overflowed = true;
                                }
                            }
                            any_hit = true;
                            while cursor < blk_indices.len() && blk_indices[cursor] == sp_row {
                                blk_grads[cursor].accumulate_into(&mut tmp_bins[dst]);
                                tmp_counts[dst] += 1;
                                cursor += 1;
                            }
                        } else {
                            while cursor < blk_indices.len() && blk_indices[cursor] == sp_row {
                                cursor += 1;
                            }
                        }
                    }
                }
            } else {
                let mut i = 0usize;
                let mut p = lo;
                while i < blk_indices.len() && p < hi {
                    let rid = blk_indices[i];
                    if i > 0 && rid < blk_indices[i - 1] {
                        return Err(ArborError::InvalidData {
                            context,
                            reason: format!(
                                "indices_known_sorted=Some(true) violated at position {i}: {} followed by {rid}",
                                blk_indices[i - 1]
                            ),
                        });
                    }
                    if (rid as usize) >= num_rows {
                        return Err(oob_row_error(context, rid, num_rows));
                    }
                    let sp_row = row_indices[p];
                    if p > lo && sp_row <= row_indices[p - 1] {
                        return Err(ArborError::InvalidData {
                            context,
                            reason: format!(
                                "sparse bundle row_indices are not strictly ascending at entry {p}: {} followed by {sp_row}",
                                row_indices[p - 1]
                            ),
                        });
                    }
                    if (sp_row as usize) >= num_rows {
                        return Err(ArborError::InvalidData {
                            context,
                            reason: format!(
                                "sparse bundle row index {sp_row} at entry {p} out of bounds for num_rows={num_rows}"
                            ),
                        });
                    }
                    if rid < sp_row {
                        i += 1;
                    } else if rid > sp_row {
                        p += 1;
                    } else {
                        let eb = sparse_bins[p].as_usize();
                        if eb == 0 || eb >= total {
                            return Err(ArborError::InvalidData {
                                context,
                                reason: format!(
                                    "sparse bundle bin {eb} at entry {p} (row {sp_row}) must be in 1..{total}"
                                ),
                            });
                        }
                        if let Some(dst) = eff_lut.resolve(eb) {
                            if dst >= group_len {
                                return Err(invalid_lut_dst_error(context, eb, dst, group_len));
                            }
                            if !overflowed && tmp_counts[dst] == 0 {
                                if n_touched < touched_limit {
                                    touched_eb[n_touched] = eb as u16;
                                    n_touched += 1;
                                } else {
                                    overflowed = true;
                                }
                            }
                            any_hit = true;
                            blk_grads[i].accumulate_into(&mut tmp_bins[dst]);
                            tmp_counts[dst] += 1;
                        }
                        i += 1;
                        if i == blk_indices.len() || blk_indices[i] != sp_row {
                            p += 1;
                        }
                    }
                }
                while p < hi {
                    let sp_row = row_indices[p];
                    if p > lo && sp_row <= row_indices[p - 1] {
                        return Err(ArborError::InvalidData {
                            context,
                            reason: format!(
                                "sparse bundle row_indices are not strictly ascending at entry {p}: {} followed by {sp_row}",
                                row_indices[p - 1]
                            ),
                        });
                    }
                    p += 1;
                }
                while i < blk_indices.len() {
                    let rid = blk_indices[i];
                    if i > 0 && rid < blk_indices[i - 1] {
                        return Err(ArborError::InvalidData {
                            context,
                            reason: format!(
                                "indices_known_sorted=Some(true) violated at position {i}: {} followed by {rid}",
                                blk_indices[i - 1]
                            ),
                        });
                    }
                    if (rid as usize) >= num_rows {
                        return Err(oob_row_error(context, rid, num_rows));
                    }
                    i += 1;
                }
            }

            if !any_hit {
                self.add_empty_block_to_all_active_mfb(
                    context,
                    block_count,
                    bt,
                    eb_to_rel_slot_bin,
                    active_sub_flags,
                    group_bins,
                    group_counts,
                    || {
                        let mut s = HistBin::zero();
                        for &gh in blk_grads {
                            gh.accumulate_into(&mut s);
                        }
                        s
                    },
                )?;
            } else if !overflowed {
                self.flush_bundle_touched_block(
                    context,
                    block_count,
                    bt,
                    eb_to_rel_slot_bin,
                    active_sub_flags,
                    &mut touched_eb[..n_touched],
                    tmp_bins,
                    tmp_counts,
                    group_bins,
                    group_counts,
                    |sub| {
                        let mut mfb_hist = HistBin::zero();
                        let mut sp = lo;
                        for (&rid, &gh) in blk_indices.iter().zip(blk_grads.iter()) {
                            while sp < hi && row_indices[sp] < rid {
                                sp += 1;
                            }
                            let is_mfb = if sp < hi && row_indices[sp] == rid {
                                sub.decode_bin(sparse_bins[sp].as_u16()) == sub.most_freq_bin
                            } else {
                                true
                            };
                            if is_mfb {
                                gh.accumulate_into(&mut mfb_hist);
                            }
                        }
                        Ok(mfb_hist)
                    },
                )?;
            } else {
                for (sub_idx, sub) in self.sub_features.iter().enumerate() {
                    if active_sub_flags.is_some_and(|flags| !flags[sub_idx]) {
                        continue;
                    }
                    let (rel_off, rel_end) = Self::active_sub_rel_off(
                        context,
                        sub_idx,
                        sub,
                        eb_to_rel_slot_bin,
                        group_bins.len(),
                        group_counts.len(),
                    )?;
                    reconstruct_most_freq_bin_from_hist(
                        context,
                        &mut tmp_bins[rel_off..rel_end],
                        &mut tmp_counts[rel_off..rel_end],
                        sub.num_bins,
                        sub.most_freq_bin,
                        block_count,
                        bt,
                        || {
                            let mut mfb_hist = HistBin::zero();
                            let mut sp = lo;
                            for (&rid, &gh) in blk_indices.iter().zip(blk_grads.iter()) {
                                while sp < hi && row_indices[sp] < rid {
                                    sp += 1;
                                }
                                let is_mfb = if sp < hi && row_indices[sp] == rid {
                                    sub.decode_bin(sparse_bins[sp].as_u16()) == sub.most_freq_bin
                                } else {
                                    true
                                };
                                if is_mfb {
                                    gh.accumulate_into(&mut mfb_hist);
                                }
                            }
                            Ok(mfb_hist)
                        },
                    )?;
                    merge_histograms(
                        &mut group_bins[rel_off..rel_end],
                        &mut group_counts[rel_off..rel_end],
                        &tmp_bins[rel_off..rel_end],
                        &tmp_counts[rel_off..rel_end],
                        KernelBackend::Auto,
                    )?;
                }
                tmp_zeroed = false;
            }
        }

        Ok(())
    }

    /// 4-buffer L1d-friendly stack unrolled contiguous scatter for `BundledColumn::DenseU8`.
    fn scatter_dense_u8_contiguous_4buf<G: GradSample>(
        &self,
        context: &'static str,
        bins: &[u8],
        grads: &[G],
        eff_lut: &EffectiveLut<'_>,
        group_bins: &mut [HistBin],
        group_counts: &mut [u32],
    ) -> Result<()> {
        let total = usize::from(self.total_bins);
        let check_bounds = self.total_bins < MAX_U8_BINS;

        let mut buf0 = CacheLineAligned::new([HistBin::zero(); 256]);
        let mut buf1 = CacheLineAligned::new([HistBin::zero(); 256]);
        let mut buf2 = CacheLineAligned::new([HistBin::zero(); 256]);
        let mut buf3 = CacheLineAligned::new([HistBin::zero(); 256]);
        let mut cnt0 = CacheLineAligned::new([0u32; 256]);
        let mut cnt1 = CacheLineAligned::new([0u32; 256]);
        let mut cnt2 = CacheLineAligned::new([0u32; 256]);
        let mut cnt3 = CacheLineAligned::new([0u32; 256]);

        let (bin_chunks, bin_tail) = bins.as_chunks::<4>();
        let (gh_chunks, gh_tail) = grads.as_chunks::<4>();

        for (chunk_idx, (&b4, &gh4)) in bin_chunks.iter().zip(gh_chunks.iter()).enumerate() {
            if check_bounds {
                for (k, b) in b4.into_iter().enumerate() {
                    if u16::from(b) >= self.total_bins {
                        return Err(invalid_bundle_bin_error(
                            context,
                            chunk_idx * 4 + k,
                            usize::from(b),
                            self.total_bins,
                        ));
                    }
                }
            }
            let i0 = usize::from(b4[0]);
            let i1 = usize::from(b4[1]);
            let i2 = usize::from(b4[2]);
            let i3 = usize::from(b4[3]);

            gh4[0].accumulate_into(&mut buf0.value[i0]);
            cnt0.value[i0] += 1;
            gh4[1].accumulate_into(&mut buf1.value[i1]);
            cnt1.value[i1] += 1;
            gh4[2].accumulate_into(&mut buf2.value[i2]);
            cnt2.value[i2] += 1;
            gh4[3].accumulate_into(&mut buf3.value[i3]);
            cnt3.value[i3] += 1;
        }

        let group_len = group_bins.len().min(group_counts.len());
        for eb in 1..total {
            let Some(dst) = eff_lut.resolve(eb) else {
                continue;
            };
            if dst >= group_len {
                return Err(invalid_lut_dst_error(context, eb, dst, group_len));
            }
            let mut sum = buf0.value[eb];
            sum.add_assign(buf1.value[eb]);
            sum.add_assign(buf2.value[eb]);
            sum.add_assign(buf3.value[eb]);
            group_bins[dst] = sum;
            group_counts[dst] = cnt0.value[eb] + cnt1.value[eb] + cnt2.value[eb] + cnt3.value[eb];
        }

        let tail_base = bin_chunks.len() * 4;
        for (k, (&raw_eb, &gh)) in bin_tail.iter().zip(gh_tail.iter()).enumerate() {
            let eb = usize::from(raw_eb);
            if eb >= total {
                return Err(invalid_bundle_bin_error(
                    context,
                    tail_base + k,
                    eb,
                    self.total_bins,
                ));
            }
            if eb == 0 {
                continue;
            }
            if let Some(dst) = eff_lut.resolve(eb) {
                if dst >= group_len {
                    return Err(invalid_lut_dst_error(context, eb, dst, group_len));
                }
                gh.accumulate_into(&mut group_bins[dst]);
                group_counts[dst] += 1;
            }
        }

        Ok(())
    }

    /// 4-buffer L1d-friendly stack unrolled indexed scatter for `BundledColumn::DenseU8`.
    #[allow(clippy::too_many_arguments)]
    fn scatter_dense_u8_indexed_4buf<G: GradSample>(
        &self,
        context: &'static str,
        bins: &[u8],
        indices: &[u32],
        ordered_grads: &[G],
        eff_lut: &EffectiveLut<'_>,
        group_bins: &mut [HistBin],
        group_counts: &mut [u32],
    ) -> Result<()> {
        let total = usize::from(self.total_bins);
        let num_rows = bins.len();

        let mut buf0 = CacheLineAligned::new([HistBin::zero(); 256]);
        let mut buf1 = CacheLineAligned::new([HistBin::zero(); 256]);
        let mut buf2 = CacheLineAligned::new([HistBin::zero(); 256]);
        let mut buf3 = CacheLineAligned::new([HistBin::zero(); 256]);
        let mut cnt0 = CacheLineAligned::new([0u32; 256]);
        let mut cnt1 = CacheLineAligned::new([0u32; 256]);
        let mut cnt2 = CacheLineAligned::new([0u32; 256]);
        let mut cnt3 = CacheLineAligned::new([0u32; 256]);

        let (idx_chunks, idx_tail) = indices.as_chunks::<4>();
        let (gh_chunks, gh_tail) = ordered_grads.as_chunks::<4>();

        for (chunk_idx, (&idx4, &gh4)) in idx_chunks.iter().zip(gh_chunks.iter()).enumerate() {
            let mut b4 = [0u8; 4];
            for k in 0..4 {
                let rid = idx4[k];
                let Some(&b) = bins.get(rid as usize) else {
                    return Err(oob_row_error(context, rid, num_rows));
                };
                if u16::from(b) >= self.total_bins {
                    return Err(invalid_bundle_bin_error(
                        context,
                        chunk_idx * 4 + k,
                        usize::from(b),
                        self.total_bins,
                    ));
                }
                b4[k] = b;
            }
            let i0 = usize::from(b4[0]);
            let i1 = usize::from(b4[1]);
            let i2 = usize::from(b4[2]);
            let i3 = usize::from(b4[3]);

            gh4[0].accumulate_into(&mut buf0.value[i0]);
            cnt0.value[i0] += 1;
            gh4[1].accumulate_into(&mut buf1.value[i1]);
            cnt1.value[i1] += 1;
            gh4[2].accumulate_into(&mut buf2.value[i2]);
            cnt2.value[i2] += 1;
            gh4[3].accumulate_into(&mut buf3.value[i3]);
            cnt3.value[i3] += 1;
        }

        let group_len = group_bins.len().min(group_counts.len());
        for eb in 1..total {
            let Some(dst) = eff_lut.resolve(eb) else {
                continue;
            };
            if dst >= group_len {
                return Err(invalid_lut_dst_error(context, eb, dst, group_len));
            }
            let mut sum = buf0.value[eb];
            sum.add_assign(buf1.value[eb]);
            sum.add_assign(buf2.value[eb]);
            sum.add_assign(buf3.value[eb]);
            group_bins[dst] = sum;
            group_counts[dst] = cnt0.value[eb] + cnt1.value[eb] + cnt2.value[eb] + cnt3.value[eb];
        }

        let tail_base = idx_chunks.len() * 4;
        for (k, (&rid, &gh)) in idx_tail.iter().zip(gh_tail.iter()).enumerate() {
            let Some(&raw_eb) = bins.get(rid as usize) else {
                return Err(oob_row_error(context, rid, num_rows));
            };
            let eb = usize::from(raw_eb);
            if eb >= total {
                return Err(invalid_bundle_bin_error(
                    context,
                    tail_base + k,
                    eb,
                    self.total_bins,
                ));
            }
            if eb == 0 {
                continue;
            }
            if let Some(dst) = eff_lut.resolve(eb) {
                if dst >= group_len {
                    return Err(invalid_lut_dst_error(context, eb, dst, group_len));
                }
                gh.accumulate_into(&mut group_bins[dst]);
                group_counts[dst] += 1;
            }
        }

        Ok(())
    }

    /// Strict 1-buffer ascending-position contiguous scatter for `DenseU8` / `DenseU16`.
    fn scatter_dense_contiguous_1buf<B: BundleBinVal, G: GradSample>(
        &self,
        context: &'static str,
        bins: &[B],
        grads: &[G],
        eff_lut: &EffectiveLut<'_>,
        group_bins: &mut [HistBin],
        group_counts: &mut [u32],
    ) -> Result<()> {
        let total = usize::from(self.total_bins);
        let group_len = group_bins.len().min(group_counts.len());
        for (pos, (&raw_eb, &gh)) in bins.iter().zip(grads.iter()).enumerate() {
            let eb = raw_eb.as_usize();
            if eb >= total {
                return Err(invalid_bundle_bin_error(context, pos, eb, self.total_bins));
            }
            if eb == 0 {
                continue;
            }
            if let Some(dst) = eff_lut.resolve(eb) {
                if dst >= group_len {
                    return Err(invalid_lut_dst_error(context, eb, dst, group_len));
                }
                gh.accumulate_into(&mut group_bins[dst]);
                group_counts[dst] += 1;
            }
        }
        Ok(())
    }

    /// Strict 1-buffer ascending-position indexed scatter for `DenseU8` / `DenseU16`.
    #[allow(clippy::too_many_arguments)]
    fn scatter_dense_indexed_1buf<B: BundleBinVal, G: GradSample>(
        &self,
        context: &'static str,
        bins: &[B],
        indices: &[u32],
        ordered_grads: &[G],
        eff_lut: &EffectiveLut<'_>,
        group_bins: &mut [HistBin],
        group_counts: &mut [u32],
    ) -> Result<()> {
        let total = usize::from(self.total_bins);
        let num_rows = bins.len();
        let group_len = group_bins.len().min(group_counts.len());
        for (pos, (&rid, &gh)) in indices.iter().zip(ordered_grads.iter()).enumerate() {
            let Some(&raw_eb) = bins.get(rid as usize) else {
                return Err(oob_row_error(context, rid, num_rows));
            };
            let eb = raw_eb.as_usize();
            if eb >= total {
                return Err(invalid_bundle_bin_error(context, pos, eb, self.total_bins));
            }
            if eb == 0 {
                continue;
            }
            if let Some(dst) = eff_lut.resolve(eb) {
                if dst >= group_len {
                    return Err(invalid_lut_dst_error(context, eb, dst, group_len));
                }
                gh.accumulate_into(&mut group_bins[dst]);
                group_counts[dst] += 1;
            }
        }
        Ok(())
    }

    /// Reconstructs `most_freq_bin` for every active sub-feature on a dense contiguous slice.
    #[allow(clippy::too_many_arguments)]
    fn reconstruct_all_active_mfb_dense_contiguous<B: BundleBinVal, G: GradSample>(
        &self,
        context: &'static str,
        bins: &[B],
        grads: &[G],
        leaf_count: u32,
        leaf_total: HistBin,
        eb_to_rel_slot_bin: &[u32],
        active_sub_flags: Option<&[bool]>,
        group_bins: &mut [HistBin],
        group_counts: &mut [u32],
    ) -> Result<()> {
        for (sub_idx, sub) in self.sub_features.iter().enumerate() {
            if active_sub_flags.is_some_and(|flags| !flags[sub_idx]) {
                continue;
            }
            let (rel_off, rel_end) = Self::active_sub_rel_off(
                context,
                sub_idx,
                sub,
                eb_to_rel_slot_bin,
                group_bins.len(),
                group_counts.len(),
            )?;
            reconstruct_most_freq_bin_from_hist(
                context,
                &mut group_bins[rel_off..rel_end],
                &mut group_counts[rel_off..rel_end],
                sub.num_bins,
                sub.most_freq_bin,
                leaf_count,
                leaf_total,
                || {
                    let mut mfb_hist = HistBin::zero();
                    for (&raw_eb, &gh) in bins.iter().zip(grads.iter()) {
                        if sub.decode_bin(raw_eb.as_u16()) == sub.most_freq_bin {
                            gh.accumulate_into(&mut mfb_hist);
                        }
                    }
                    Ok(mfb_hist)
                },
            )?;
        }
        Ok(())
    }

    /// Reconstructs `most_freq_bin` for every active sub-feature on a dense indexed leaf.
    #[allow(clippy::too_many_arguments)]
    fn reconstruct_all_active_mfb_dense_indexed<B: BundleBinVal, G: GradSample>(
        &self,
        context: &'static str,
        bins: &[B],
        indices: &[u32],
        ordered_grads: &[G],
        leaf_count: u32,
        leaf_total: HistBin,
        eb_to_rel_slot_bin: &[u32],
        active_sub_flags: Option<&[bool]>,
        group_bins: &mut [HistBin],
        group_counts: &mut [u32],
    ) -> Result<()> {
        let num_rows = bins.len();
        for (sub_idx, sub) in self.sub_features.iter().enumerate() {
            if active_sub_flags.is_some_and(|flags| !flags[sub_idx]) {
                continue;
            }
            let (rel_off, rel_end) = Self::active_sub_rel_off(
                context,
                sub_idx,
                sub,
                eb_to_rel_slot_bin,
                group_bins.len(),
                group_counts.len(),
            )?;
            reconstruct_most_freq_bin_from_hist(
                context,
                &mut group_bins[rel_off..rel_end],
                &mut group_counts[rel_off..rel_end],
                sub.num_bins,
                sub.most_freq_bin,
                leaf_count,
                leaf_total,
                || {
                    let mut mfb_hist = HistBin::zero();
                    for (&rid, &gh) in indices.iter().zip(ordered_grads.iter()) {
                        let Some(&raw_eb) = bins.get(rid as usize) else {
                            return Err(oob_row_error(context, rid, num_rows));
                        };
                        if sub.decode_bin(raw_eb.as_u16()) == sub.most_freq_bin {
                            gh.accumulate_into(&mut mfb_hist);
                        }
                    }
                    Ok(mfb_hist)
                },
            )?;
        }
        Ok(())
    }

    /// Single-pass sparse bundle contiguous histogram builder (`SparseU8` & `SparseU16`).
    #[allow(clippy::too_many_arguments)]
    fn build_histograms_sparse_contiguous_impl<B: BundleBinVal, G: GradSample>(
        &self,
        context: &'static str,
        row_indices: &[u32],
        sparse_bins: &[B],
        row_range: Range<usize>,
        grads: &[G],
        leaf_count: u32,
        leaf_total: HistBin,
        eb_to_rel_slot_bin: &[u32],
        active_sub_flags: Option<&[bool]>,
        has_inactive: bool,
        group_bins: &mut [HistBin],
        group_counts: &mut [u32],
    ) -> Result<()> {
        let lo = row_indices.partition_point(|&r| (r as usize) < row_range.start);
        let hi = lo + row_indices[lo..].partition_point(|&r| (r as usize) < row_range.end);

        if lo == hi {
            return self.fill_all_active_mfb(
                context,
                eb_to_rel_slot_bin,
                active_sub_flags,
                leaf_total,
                leaf_count,
                group_bins,
                group_counts,
            );
        }

        if lo > 0 && row_indices[lo] <= row_indices[lo - 1] {
            return Err(ArborError::InvalidData {
                context,
                reason: format!(
                    "sparse bundle row_indices are not strictly ascending at entry {lo}: {} followed by {}",
                    row_indices[lo - 1],
                    row_indices[lo]
                ),
            });
        }

        let mut masked_u8 = [INACTIVE_BUNDLE_BIN_SLOT; 256];
        let eff_lut = self.build_effective_lut(
            eb_to_rel_slot_bin,
            active_sub_flags,
            has_inactive,
            hi - lo,
            &mut masked_u8,
        );
        let total = usize::from(self.total_bins);
        let group_len = group_bins.len().min(group_counts.len());

        for p in lo..hi {
            let sp_row = row_indices[p];
            if p > lo && sp_row <= row_indices[p - 1] {
                return Err(ArborError::InvalidData {
                    context,
                    reason: format!(
                        "sparse bundle row_indices are not strictly ascending at entry {p}: {} followed by {sp_row}",
                        row_indices[p - 1]
                    ),
                });
            }
            let rid = sp_row as usize;
            if rid < row_range.start || rid >= row_range.end {
                return Err(ArborError::InvalidData {
                    context,
                    reason: format!(
                        "sparse bundle row index {rid} at entry {p} outside row_range {}..{}",
                        row_range.start, row_range.end
                    ),
                });
            }
            let eb = sparse_bins[p].as_usize();
            if eb == 0 || eb >= total {
                return Err(ArborError::InvalidData {
                    context,
                    reason: format!(
                        "sparse bundle bin {eb} at entry {p} (row {rid}) must be in 1..{total}"
                    ),
                });
            }
            if let Some(dst) = eff_lut.resolve(eb) {
                if dst >= group_len {
                    return Err(invalid_lut_dst_error(context, eb, dst, group_len));
                }
                let gh = grads[rid - row_range.start];
                gh.accumulate_into(&mut group_bins[dst]);
                group_counts[dst] += 1;
            }
        }

        for (sub_idx, sub) in self.sub_features.iter().enumerate() {
            if active_sub_flags.is_some_and(|flags| !flags[sub_idx]) {
                continue;
            }
            let (rel_off, rel_end) = Self::active_sub_rel_off(
                context,
                sub_idx,
                sub,
                eb_to_rel_slot_bin,
                group_bins.len(),
                group_counts.len(),
            )?;
            reconstruct_most_freq_bin_from_hist(
                context,
                &mut group_bins[rel_off..rel_end],
                &mut group_counts[rel_off..rel_end],
                sub.num_bins,
                sub.most_freq_bin,
                leaf_count,
                leaf_total,
                || {
                    let mut mfb_hist = HistBin::zero();
                    let mut sp = lo;
                    for (offset, &gh) in grads.iter().enumerate() {
                        let r = (row_range.start + offset) as u32;
                        while sp < hi && row_indices[sp] < r {
                            sp += 1;
                        }
                        let is_mfb = if sp < hi && row_indices[sp] == r {
                            let eb = sparse_bins[sp].as_u16();
                            sp += 1;
                            sub.decode_bin(eb) == sub.most_freq_bin
                        } else {
                            true
                        };
                        if is_mfb {
                            gh.accumulate_into(&mut mfb_hist);
                        }
                    }
                    Ok(mfb_hist)
                },
            )?;
        }

        Ok(())
    }

    /// Single-pass sparse bundle indexed histogram builder (`SparseU8` & `SparseU16`).
    #[allow(clippy::too_many_arguments)]
    fn build_histograms_sparse_indexed_impl<B: BundleBinVal, G: GradSample>(
        &self,
        context: &'static str,
        num_rows: usize,
        row_indices: &[u32],
        sparse_bins: &[B],
        indices: &[u32],
        ordered_grads: &[G],
        indices_known_sorted: Option<bool>,
        leaf_count: u32,
        leaf_total: HistBin,
        eb_to_rel_slot_bin: &[u32],
        active_sub_flags: Option<&[bool]>,
        has_inactive: bool,
        group_bins: &mut [HistBin],
        group_counts: &mut [u32],
    ) -> Result<()> {
        let is_sorted = match indices_known_sorted {
            Some(true) => {
                validate_sorted_index_endpoints(context, indices, num_rows)?;
                true
            }
            Some(false) => false,
            None => {
                let mut sorted = true;
                let mut prev = 0u32;
                for (pos, &rid) in indices.iter().enumerate() {
                    if (rid as usize) >= num_rows {
                        return Err(oob_row_error(context, rid, num_rows));
                    }
                    if pos > 0 && rid < prev {
                        sorted = false;
                    }
                    prev = rid;
                }
                sorted
            }
        };

        let total = usize::from(self.total_bins);
        let group_len = group_bins.len().min(group_counts.len());

        if !is_sorted {
            let mut masked_u8 = [INACTIVE_BUNDLE_BIN_SLOT; 256];
            let eff_lut = self.build_effective_lut(
                eb_to_rel_slot_bin,
                active_sub_flags,
                has_inactive,
                indices.len(),
                &mut masked_u8,
            );
            for (&rid, &gh) in indices.iter().zip(ordered_grads.iter()) {
                if (rid as usize) >= num_rows {
                    return Err(oob_row_error(context, rid, num_rows));
                }
                if let Ok(p) = row_indices.binary_search(&rid) {
                    let eb = sparse_bins[p].as_usize();
                    if eb == 0 || eb >= total {
                        return Err(ArborError::InvalidData {
                            context,
                            reason: format!(
                                "sparse bundle bin {eb} at entry {p} (row {rid}) must be in 1..{total}"
                            ),
                        });
                    }
                    if let Some(dst) = eff_lut.resolve(eb) {
                        if dst >= group_len {
                            return Err(invalid_lut_dst_error(context, eb, dst, group_len));
                        }
                        gh.accumulate_into(&mut group_bins[dst]);
                        group_counts[dst] += 1;
                    }
                }
            }

            for (sub_idx, sub) in self.sub_features.iter().enumerate() {
                if active_sub_flags.is_some_and(|flags| !flags[sub_idx]) {
                    continue;
                }
                let (rel_off, rel_end) = Self::active_sub_rel_off(
                    context,
                    sub_idx,
                    sub,
                    eb_to_rel_slot_bin,
                    group_bins.len(),
                    group_counts.len(),
                )?;
                reconstruct_most_freq_bin_from_hist(
                    context,
                    &mut group_bins[rel_off..rel_end],
                    &mut group_counts[rel_off..rel_end],
                    sub.num_bins,
                    sub.most_freq_bin,
                    leaf_count,
                    leaf_total,
                    || {
                        let mut mfb_hist = HistBin::zero();
                        for (&rid, &gh) in indices.iter().zip(ordered_grads.iter()) {
                            let is_mfb = match row_indices.binary_search(&rid) {
                                Ok(p) => {
                                    sub.decode_bin(sparse_bins[p].as_u16()) == sub.most_freq_bin
                                }
                                Err(_) => true,
                            };
                            if is_mfb {
                                gh.accumulate_into(&mut mfb_hist);
                            }
                        }
                        Ok(mfb_hist)
                    },
                )?;
            }
            return Ok(());
        }

        // Sorted `indices` path (monotone non-decreasing, supporting duplicate bagged indices).
        let first_rid = indices[0];
        let last_rid = indices[indices.len() - 1];
        let lo = row_indices.partition_point(|&r| r < first_rid);
        let hi = lo + row_indices[lo..].partition_point(|&r| r <= last_rid);

        if lo == hi {
            return self.fill_all_active_mfb(
                context,
                eb_to_rel_slot_bin,
                active_sub_flags,
                leaf_total,
                leaf_count,
                group_bins,
                group_counts,
            );
        }

        if lo > 0 && row_indices[lo] <= row_indices[lo - 1] {
            return Err(ArborError::InvalidData {
                context,
                reason: format!(
                    "sparse bundle row_indices are not strictly ascending at entry {lo}: {} followed by {}",
                    row_indices[lo - 1],
                    row_indices[lo]
                ),
            });
        }

        let mut masked_u8 = [INACTIVE_BUNDLE_BIN_SLOT; 256];
        let eff_lut = self.build_effective_lut(
            eb_to_rel_slot_bin,
            active_sub_flags,
            has_inactive,
            (hi - lo).min(indices.len()),
            &mut masked_u8,
        );

        if (hi - lo).saturating_mul(16) < indices.len() {
            // Tier 2: galloping binary search when sparse entries are much rarer than leaf rows.
            let mut cursor = 0usize;
            for p in lo..hi {
                let sp_row = row_indices[p];
                if p > lo && sp_row <= row_indices[p - 1] {
                    return Err(ArborError::InvalidData {
                        context,
                        reason: format!(
                            "sparse bundle row_indices are not strictly ascending at entry {p}: {} followed by {sp_row}",
                            row_indices[p - 1]
                        ),
                    });
                }
                if (sp_row as usize) >= num_rows {
                    return Err(ArborError::InvalidData {
                        context,
                        reason: format!(
                            "sparse bundle row index {sp_row} at entry {p} out of bounds for num_rows={num_rows}"
                        ),
                    });
                }
                let pos = cursor + indices[cursor..].partition_point(|&r| r < sp_row);
                cursor = pos;
                if cursor >= indices.len() {
                    continue;
                }
                if indices[cursor] == sp_row {
                    let eb = sparse_bins[p].as_usize();
                    if eb == 0 || eb >= total {
                        return Err(ArborError::InvalidData {
                            context,
                            reason: format!(
                                "sparse bundle bin {eb} at entry {p} (row {sp_row}) must be in 1..{total}"
                            ),
                        });
                    }
                    let dst_opt = eff_lut.resolve(eb);
                    if let Some(dst) = dst_opt {
                        if dst >= group_len {
                            return Err(invalid_lut_dst_error(context, eb, dst, group_len));
                        }
                        while cursor < indices.len() && indices[cursor] == sp_row {
                            ordered_grads[cursor].accumulate_into(&mut group_bins[dst]);
                            group_counts[dst] += 1;
                            cursor += 1;
                        }
                    } else {
                        while cursor < indices.len() && indices[cursor] == sp_row {
                            cursor += 1;
                        }
                    }
                }
            }
        } else {
            // Tier 3: O(k + m) two-pointer merge.
            let mut i = 0usize;
            let mut p = lo;
            while i < indices.len() && p < hi {
                let rid = indices[i];
                if i > 0 && rid < indices[i - 1] {
                    return Err(ArborError::InvalidData {
                        context,
                        reason: format!(
                            "indices_known_sorted=Some(true) violated at position {i}: {} followed by {rid}",
                            indices[i - 1]
                        ),
                    });
                }
                if (rid as usize) >= num_rows {
                    return Err(oob_row_error(context, rid, num_rows));
                }
                let sp_row = row_indices[p];
                if p > lo && sp_row <= row_indices[p - 1] {
                    return Err(ArborError::InvalidData {
                        context,
                        reason: format!(
                            "sparse bundle row_indices are not strictly ascending at entry {p}: {} followed by {sp_row}",
                            row_indices[p - 1]
                        ),
                    });
                }
                if (sp_row as usize) >= num_rows {
                    return Err(ArborError::InvalidData {
                        context,
                        reason: format!(
                            "sparse bundle row index {sp_row} at entry {p} out of bounds for num_rows={num_rows}"
                        ),
                    });
                }
                if rid < sp_row {
                    i += 1;
                } else if rid > sp_row {
                    p += 1;
                } else {
                    let eb = sparse_bins[p].as_usize();
                    if eb == 0 || eb >= total {
                        return Err(ArborError::InvalidData {
                            context,
                            reason: format!(
                                "sparse bundle bin {eb} at entry {p} (row {sp_row}) must be in 1..{total}"
                            ),
                        });
                    }
                    if let Some(dst) = eff_lut.resolve(eb) {
                        if dst >= group_len {
                            return Err(invalid_lut_dst_error(context, eb, dst, group_len));
                        }
                        ordered_grads[i].accumulate_into(&mut group_bins[dst]);
                        group_counts[dst] += 1;
                    }
                    i += 1;
                    if i == indices.len() || indices[i] != sp_row {
                        p += 1;
                    }
                }
            }
            while p < hi {
                let sp_row = row_indices[p];
                if p > lo && sp_row <= row_indices[p - 1] {
                    return Err(ArborError::InvalidData {
                        context,
                        reason: format!(
                            "sparse bundle row_indices are not strictly ascending at entry {p}: {} followed by {sp_row}",
                            row_indices[p - 1]
                        ),
                    });
                }
                p += 1;
            }
            while i < indices.len() {
                let rid = indices[i];
                if i > 0 && rid < indices[i - 1] {
                    return Err(ArborError::InvalidData {
                        context,
                        reason: format!(
                            "indices_known_sorted=Some(true) violated at position {i}: {} followed by {rid}",
                            indices[i - 1]
                        ),
                    });
                }
                if (rid as usize) >= num_rows {
                    return Err(oob_row_error(context, rid, num_rows));
                }
                i += 1;
            }
        }

        for (sub_idx, sub) in self.sub_features.iter().enumerate() {
            if active_sub_flags.is_some_and(|flags| !flags[sub_idx]) {
                continue;
            }
            let (rel_off, rel_end) = Self::active_sub_rel_off(
                context,
                sub_idx,
                sub,
                eb_to_rel_slot_bin,
                group_bins.len(),
                group_counts.len(),
            )?;
            reconstruct_most_freq_bin_from_hist(
                context,
                &mut group_bins[rel_off..rel_end],
                &mut group_counts[rel_off..rel_end],
                sub.num_bins,
                sub.most_freq_bin,
                leaf_count,
                leaf_total,
                || {
                    let mut mfb_hist = HistBin::zero();
                    let mut sp = lo;
                    for (&rid, &gh) in indices.iter().zip(ordered_grads.iter()) {
                        while sp < hi && row_indices[sp] < rid {
                            sp += 1;
                        }
                        let is_mfb = if sp < hi && row_indices[sp] == rid {
                            // Do not advance `sp` so duplicate bagged indices match cleanly.
                            sub.decode_bin(sparse_bins[sp].as_u16()) == sub.most_freq_bin
                        } else {
                            true
                        };
                        if is_mfb {
                            gh.accumulate_into(&mut mfb_hist);
                        }
                    }
                    Ok(mfb_hist)
                },
            )?;
        }

        Ok(())
    }
}

/// Candidate sparse feature descriptor extracted during EFB graph coloring.
struct CandidateFeature<'a> {
    feature: usize,
    nnz: usize,
    span: u16,
    row_indices: &'a [u32],
    sketch_degree: u32,
}

/// Mutable open bundle state during exact full-`num_rows` bitmap greedy graph coloring.
struct BundleBuilder {
    occ_bits: Vec<u64>,
    total_bins_usize: usize,
    total_nnz: usize,
    unique_occupied: usize,
    conflict_count: usize,
    unbundled_bytes: usize,
    members: Vec<usize>,
}

/// Compact 4,096-bit occupancy sketch paired with a 64-bit non-zero word summary mask.
#[derive(Clone, Copy)]
struct OccupancySketch {
    words: [u64; 64],
    summary: u64,
}

impl OccupancySketch {
    const fn empty() -> Self {
        Self {
            words: [0u64; 64],
            summary: 0u64,
        }
    }

    fn from_row_indices(row_indices: &[u32], num_rows: usize) -> Self {
        let mut words = [0u64; 64];
        if num_rows > 4096 {
            for &r in row_indices {
                let bit = ((r as usize).wrapping_mul(SKETCH_HASH_MULT)) & 4095;
                words[bit >> 6] |= 1u64 << (bit & 63);
            }
        } else {
            for &r in row_indices {
                let bit = (r as usize) & 4095;
                words[bit >> 6] |= 1u64 << (bit & 63);
            }
        }
        let mut summary = 0u64;
        for (w, &word) in words.iter().enumerate() {
            if word != 0 {
                summary |= 1u64 << w;
            }
        }
        Self { words, summary }
    }

    #[inline]
    fn overlaps(&self, other: &Self) -> bool {
        let mut common = self.summary & other.summary;
        while common != 0 {
            let w = common.trailing_zeros() as usize;
            if (self.words[w] & other.words[w]) != 0 {
                return true;
            }
            common &= common - 1;
        }
        false
    }
}

/// Per-worker disjoint mutable slice slot for safe zero-`unsafe` parallel slice initialization.
type ChunkSlot<'a, T> = Mutex<Option<(usize, &'a mut [T])>>;

/// Computes deterministic sketch conflict degrees for all `candidates` (`<= 2_048`), parallelizing
/// across `pool` when `candidates.len() >= PARALLEL_SKETCH_MIN_CANDIDATES`.
fn compute_sketch_degrees(
    candidates: &mut [CandidateFeature<'_>],
    num_rows: usize,
    pool: &ThreadPool,
) {
    let f_cand = candidates.len();
    let mut sketches = vec![OccupancySketch::empty(); f_cand];

    if f_cand >= PARALLEL_SKETCH_MIN_CANDIDATES && pool.num_threads() > 1 {
        let parts = pool.num_threads().min(f_cand);
        let base = f_cand / parts;
        let rem = f_cand % parts;
        let mut slots: Vec<ChunkSlot<'_, OccupancySketch>> = Vec::with_capacity(parts);
        let mut rest = sketches.as_mut_slice();
        let mut start = 0usize;
        for t in 0..parts {
            let len = base + usize::from(t < rem);
            let (head, tail) = rest.split_at_mut(len);
            slots.push(Mutex::new(Some((start, head))));
            start += len;
            rest = tail;
        }
        let cands_ref: &[CandidateFeature<'_>] = candidates;
        pool.broadcast(|tid, _| {
            if tid < parts
                && let Some((offset, chunk)) =
                    slots[tid].lock().unwrap_or_else(|e| e.into_inner()).take()
            {
                for (local_i, slot) in chunk.iter_mut().enumerate() {
                    *slot = OccupancySketch::from_row_indices(
                        cands_ref[offset + local_i].row_indices,
                        num_rows,
                    );
                }
            }
        });
    } else {
        for (cand, slot) in candidates.iter().zip(sketches.iter_mut()) {
            *slot = OccupancySketch::from_row_indices(cand.row_indices, num_rows);
        }
    }

    let mut degrees = vec![0u32; f_cand];
    if f_cand >= PARALLEL_SKETCH_MIN_CANDIDATES && pool.num_threads() > 1 {
        let parts = pool.num_threads().min(f_cand);
        let base = f_cand / parts;
        let rem = f_cand % parts;
        let mut slots: Vec<ChunkSlot<'_, u32>> = Vec::with_capacity(parts);
        let mut rest = degrees.as_mut_slice();
        let mut start = 0usize;
        for t in 0..parts {
            let len = base + usize::from(t < rem);
            let (head, tail) = rest.split_at_mut(len);
            slots.push(Mutex::new(Some((start, head))));
            start += len;
            rest = tail;
        }
        let sketches_ref: &[OccupancySketch] = &sketches;
        pool.broadcast(|tid, _| {
            if tid < parts
                && let Some((offset, chunk)) =
                    slots[tid].lock().unwrap_or_else(|e| e.into_inner()).take()
            {
                for (local_i, deg_slot) in chunk.iter_mut().enumerate() {
                    let i = offset + local_i;
                    let sk_i = &sketches_ref[i];
                    if sk_i.summary == 0 {
                        *deg_slot = 0;
                        continue;
                    }
                    let mut deg = 0u32;
                    for (j, sk_j) in sketches_ref.iter().enumerate() {
                        if i != j && sk_i.overlaps(sk_j) {
                            deg += 1;
                        }
                    }
                    *deg_slot = deg;
                }
            }
        });
    } else {
        for i in 0..f_cand {
            if sketches[i].summary == 0 {
                continue;
            }
            for j in (i + 1)..f_cand {
                if sketches[i].overlaps(&sketches[j]) {
                    degrees[i] += 1;
                    degrees[j] += 1;
                }
            }
        }
    }

    for (cand, deg) in candidates.iter_mut().zip(degrees) {
        cand.sketch_degree = deg;
    }
}

/// Borrowed sparse `(row_indices, bins)` stream for one constituent sub-feature during merge.
#[derive(Clone, Copy)]
enum SparseStream<'a> {
    U8 {
        row_indices: &'a [u32],
        bins: &'a [u8],
    },
    U16 {
        row_indices: &'a [u32],
        bins: &'a [u16],
    },
}

impl<'a> SparseStream<'a> {
    fn from_column(context: &'static str, col: &'a FeatureColumn) -> Result<Self> {
        match col {
            FeatureColumn::SparseU8 {
                row_indices, bins, ..
            } => Ok(Self::U8 {
                row_indices: row_indices.as_slice(),
                bins: bins.as_slice(),
            }),
            FeatureColumn::SparseU16 {
                row_indices, bins, ..
            } => Ok(Self::U16 {
                row_indices: row_indices.as_slice(),
                bins: bins.as_slice(),
            }),
            _ => Err(ArborError::InvalidData {
                context,
                reason: "EFB bundle constituent must be FeatureColumn::SparseU8 or SparseU16"
                    .to_string(),
            }),
        }
    }

    #[inline]
    fn len(self) -> usize {
        match self {
            Self::U8 { row_indices, .. } | Self::U16 { row_indices, .. } => row_indices.len(),
        }
    }

    #[inline]
    fn row(self, idx: usize) -> u32 {
        match self {
            Self::U8 { row_indices, .. } | Self::U16 { row_indices, .. } => row_indices[idx],
        }
    }

    #[inline]
    fn bin_u16(self, idx: usize) -> u16 {
        match self {
            Self::U8 { bins, .. } => u16::from(bins[idx]),
            Self::U16 { bins, .. } => bins[idx],
        }
    }
}

/// Materializes a dense bundle column (`DenseU8` or `DenseU16`) in reverse sub-feature order so
/// the lowest logical `feature` index deterministically overwrites and wins on conflict rows.
fn materialize_dense_bundle<B: BundleBinVal + crate::arena::Zeroable>(
    context: &'static str,
    num_rows: usize,
    sub_features: &[EfbSubFeature],
    columns: &[FeatureColumn],
) -> Result<AlignedVec<B, 64>> {
    let mut out = AlignedVec::<B, 64>::try_zeroed(num_rows)?;
    let out_slice = out.as_mut_slice();
    for sub in sub_features.iter().rev() {
        let stream = SparseStream::from_column(context, &columns[sub.feature as usize])?;
        for idx in 0..stream.len() {
            let row = stream.row(idx) as usize;
            let b = stream.bin_u16(idx);
            let eb = encode_bundle_bin(b, sub.bin_offset, sub.most_freq_bin);
            out_slice[row] = B::from_validated_u16(eb);
        }
    }
    Ok(out)
}

/// Materializes a sparse bundle column (`SparseU8` or `SparseU16`) via deterministic k-way
/// min-heap merge ordered by `(row ASC, sub_idx ASC)` so the lowest logical `feature` index
/// deterministically wins on conflict rows with strictly ascending `row_indices`.
fn materialize_sparse_bundle<B: BundleBinVal>(
    context: &'static str,
    unique_occupied: usize,
    sub_features: &[EfbSubFeature],
    columns: &[FeatureColumn],
) -> Result<(AlignedVec<u32, 64>, AlignedVec<B, 64>)> {
    let k = sub_features.len();
    let mut streams = Vec::with_capacity(k);
    for sub in sub_features {
        streams.push(SparseStream::from_column(
            context,
            &columns[sub.feature as usize],
        )?);
    }

    let mut positions = vec![0usize; k];
    let mut heap: BinaryHeap<Reverse<(u32, usize)>> = BinaryHeap::with_capacity(k);
    for (sub_idx, &stream) in streams.iter().enumerate() {
        if stream.len() > 0 {
            heap.push(Reverse((stream.row(0), sub_idx)));
        }
    }

    let mut row_indices = AlignedVec::<u32, 64>::try_with_capacity(unique_occupied)?;
    let mut bins = AlignedVec::<B, 64>::try_with_capacity(unique_occupied)?;

    while let Some(Reverse((row, sub_idx))) = heap.pop() {
        let pos = positions[sub_idx];
        let b = streams[sub_idx].bin_u16(pos);
        let sub = sub_features[sub_idx];
        let eb = encode_bundle_bin(b, sub.bin_offset, sub.most_freq_bin);
        row_indices.try_push(row)?;
        bins.try_push(B::from_validated_u16(eb))?;

        let next_pos = pos + 1;
        positions[sub_idx] = next_pos;
        if next_pos < streams[sub_idx].len() {
            heap.push(Reverse((streams[sub_idx].row(next_pos), sub_idx)));
        }

        // Drain any higher-indexed conflicting sub-features on the same row (`lowest feature wins`).
        while let Some(&Reverse((peek_row, peek_sub))) = heap.peek() {
            if peek_row != row {
                break;
            }
            let _ = heap.pop();
            let dup_next = positions[peek_sub] + 1;
            positions[peek_sub] = dup_next;
            if dup_next < streams[peek_sub].len() {
                heap.push(Reverse((streams[peek_sub].row(dup_next), peek_sub)));
            }
        }
    }

    if row_indices.len() != unique_occupied {
        return Err(ArborError::InvalidData {
            context,
            reason: format!(
                "merged sparse bundle row count ({}) does not match occupancy popcount ({unique_occupied})",
                row_indices.len()
            ),
        });
    }

    Ok((row_indices, bins))
}

/// Computes exact `(unique_occupied, conflict_count)` over a subset of sparse constituent columns
/// via deterministic k-way min-heap merge (zero full-`num_rows` bitmap allocation).
fn exact_sub_bundle_occupancy_and_conflicts(
    context: &'static str,
    members: &[usize],
    columns: &[FeatureColumn],
) -> Result<(usize, usize)> {
    let k = members.len();
    let mut streams = Vec::with_capacity(k);
    for &feat in members {
        streams.push(SparseStream::from_column(context, &columns[feat])?);
    }
    let mut positions = vec![0usize; k];
    let mut heap: BinaryHeap<Reverse<(u32, usize)>> = BinaryHeap::with_capacity(k);
    for (sub_idx, &stream) in streams.iter().enumerate() {
        if stream.len() > 0 {
            heap.push(Reverse((stream.row(0), sub_idx)));
        }
    }

    let mut unique_occupied = 0usize;
    let mut conflict_count = 0usize;
    while let Some(Reverse((row, sub_idx))) = heap.pop() {
        unique_occupied += 1;
        let next_pos = positions[sub_idx] + 1;
        positions[sub_idx] = next_pos;
        if next_pos < streams[sub_idx].len() {
            heap.push(Reverse((streams[sub_idx].row(next_pos), sub_idx)));
        }
        while let Some(&Reverse((peek_row, peek_sub))) = heap.peek() {
            if peek_row != row {
                break;
            }
            let _ = heap.pop();
            conflict_count += 1;
            let dup_next = positions[peek_sub] + 1;
            positions[peek_sub] = dup_next;
            if dup_next < streams[peek_sub].len() {
                heap.push(Reverse((streams[peek_sub].row(dup_next), peek_sub)));
            }
        }
    }

    Ok((unique_occupied, conflict_count))
}

/// Materializes one validated [`FeatureBundle`] from its sorted constituent feature indices.
#[allow(clippy::too_many_arguments)]
fn materialize_bundle(
    num_rows: usize,
    sub_features: Vec<EfbSubFeature>,
    total_bins: u16,
    unique_occupied: usize,
    conflict_count: usize,
    sparse_threshold: f64,
    force_sparse: bool,
    columns: &[FeatureColumn],
) -> Result<FeatureBundle> {
    const CTX: &str = "build_efb_bundles::materialize_bundle";
    let bundle_sparse_rate = ((num_rows - unique_occupied) as f64) / (num_rows as f64);
    let is_sparse = force_sparse || bundle_sparse_rate >= sparse_threshold;
    let fits_u8 = total_bins <= MAX_U8_BINS;

    let column = match (is_sparse, fits_u8) {
        (true, true) => {
            let (row_indices, bins) =
                materialize_sparse_bundle::<u8>(CTX, unique_occupied, &sub_features, columns)?;
            BundledColumn::SparseU8 {
                num_rows,
                row_indices,
                bins,
            }
        }
        (true, false) => {
            let (row_indices, bins) =
                materialize_sparse_bundle::<u16>(CTX, unique_occupied, &sub_features, columns)?;
            BundledColumn::SparseU16 {
                num_rows,
                row_indices,
                bins,
            }
        }
        (false, true) => {
            let bins = materialize_dense_bundle::<u8>(CTX, num_rows, &sub_features, columns)?;
            BundledColumn::DenseU8 { bins }
        }
        (false, false) => {
            let bins = materialize_dense_bundle::<u16>(CTX, num_rows, &sub_features, columns)?;
            BundledColumn::DenseU16 { bins }
        }
    };

    Ok(FeatureBundle {
        sub_features,
        total_bins,
        conflict_count,
        column,
    })
}

/// Runs deterministic greedy Exclusive Feature Bundling (EFB) graph coloring and materializes
/// 64-byte aligned single-value-per-row [`FeatureBundle`]s across `pool`.
///
/// Guarantees:
/// - **Bit-exact `1T == NT` determinism**: identical [`EfbBundleSet`] across any thread count.
/// - **Strictly lossless when `spec.max_conflict_rate == 0.0`**: `conflict_count == 0` for every
///   bundle across all `num_rows` rows.
/// - **Overflow-proof bin capacity**: every bundle satisfies `1 + sum(num_bins - 1) <=
///   spec.max_bundle_bins <= 65_535`.
/// - **Singleton unboxing**: features that do not pair with at least one other feature remain
///   unbundled (`feature_to_bundle[f] == None`).
pub fn build_efb_bundles(
    num_rows: usize,
    columns: &[FeatureColumn],
    metas: &[FeatureColumnMeta],
    spec: EfbSpec,
    pool: &ThreadPool,
) -> Result<EfbBundleSet> {
    const CTX: &str = "build_efb_bundles";
    spec.validate()?;

    if num_rows == 0 || u32::try_from(num_rows).is_err() {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("num_rows must be in 1..={}, got {num_rows}", u32::MAX),
        });
    }
    if columns.len() != metas.len() {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: columns.len(),
            actual: metas.len(),
        });
    }
    let n_features = columns.len();
    if u32::try_from(n_features).is_err() {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("n_features ({n_features}) exceeds u32::MAX"),
        });
    }

    // Step 1: Validate metadata/row-counts and collect eligible sparse candidates.
    let max_candidate_bins = spec.max_bundle_bins - 1;
    let mut candidates = Vec::new();
    for feature in 0..n_features {
        let meta = &metas[feature];
        meta.validate()?;
        let col = &columns[feature];
        let col_rows = col.num_rows();
        if col_rows != num_rows {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: num_rows,
                actual: col_rows,
            });
        }
        if meta.is_trivial || meta.num_bins < 2 || meta.num_bins > max_candidate_bins {
            continue;
        }
        match col {
            FeatureColumn::SparseU8 { row_indices, .. }
            | FeatureColumn::SparseU16 { row_indices, .. } => {
                col.validate_against_meta(num_rows, meta)?;
                candidates.push(CandidateFeature {
                    feature,
                    nnz: row_indices.len(),
                    span: meta.num_bins - 1,
                    row_indices: row_indices.as_slice(),
                    sketch_degree: 0,
                });
            }
            _ => {}
        }
    }

    if candidates.len() < 2 {
        return Ok(EfbBundleSet {
            bundles: Vec::new(),
            feature_to_bundle: vec![None; n_features],
        });
    }

    // Step 2: Conflict budget across all `num_rows` rows.
    let max_conflicts = ((num_rows as f64) * spec.max_conflict_rate).floor() as usize;

    // Step 3: Deterministic degree-descending ordering.
    if candidates.len() <= SKETCH_DEGREE_MAX_CANDIDATES {
        compute_sketch_degrees(&mut candidates, num_rows, pool);
        candidates.sort_unstable_by(|a, b| {
            b.sketch_degree
                .cmp(&a.sketch_degree)
                .then_with(|| b.nnz.cmp(&a.nnz))
                .then_with(|| a.feature.cmp(&b.feature))
        });
    } else {
        candidates
            .sort_unstable_by(|a, b| b.nnz.cmp(&a.nnz).then_with(|| a.feature.cmp(&b.feature)));
    }

    // Step 4: Exact full-`num_rows` bitmap greedy bundle assignment.
    let bitmap_words = num_rows.div_ceil(64);
    let max_bundle_bins_usize = usize::from(spec.max_bundle_bins);
    let mut open: Vec<BundleBuilder> = Vec::new();

    for cand in &candidates {
        let span_f = usize::from(cand.span);
        let nnz_f = cand.nnz;
        let sig_limit = if max_conflicts > 0 && nnz_f > 0 {
            nnz_f / 2
        } else {
            usize::MAX
        };

        let search_start = open.len().saturating_sub(MAX_SEARCH_BUNDLES);
        let mut best: Option<(usize, usize)> = None;

        for (b_idx, bundle) in open.iter().enumerate().skip(search_start) {
            // 1. Overflow-proof bin capacity guard in `usize`.
            if bundle.total_bins_usize + span_f > max_bundle_bins_usize {
                continue;
            }
            // 2. Exact O(1) pigeonhole lower bound using `unique_occupied`
            //    (`unique_occupied == total_nnz - conflict_count`).
            let min_new_conflicts = bundle
                .unique_occupied
                .saturating_add(nnz_f)
                .saturating_sub(num_rows);
            let budget_remaining = max_conflicts - bundle.conflict_count;
            if min_new_conflicts > budget_remaining || min_new_conflicts > sig_limit {
                continue;
            }

            let best_limit = match best {
                Some((best_c, _)) => best_c.saturating_sub(1),
                None => usize::MAX,
            };
            let early_limit = budget_remaining.min(sig_limit).min(best_limit);

            // 3. Exact row-level conflict count with early exit.
            let mut new_conflicts = 0usize;
            let mut exceeded = false;
            for &r in cand.row_indices {
                let idx = r as usize;
                new_conflicts += ((bundle.occ_bits[idx >> 6] >> (idx & 63)) & 1) as usize;
                if new_conflicts > early_limit {
                    exceeded = true;
                    break;
                }
            }
            if exceeded {
                continue;
            }

            best = Some((new_conflicts, b_idx));
            if new_conflicts == 0 {
                break;
            }
        }

        if let Some((best_new_conflicts, best_b_idx)) = best {
            let bundle = &mut open[best_b_idx];
            for &r in cand.row_indices {
                let idx = r as usize;
                bundle.occ_bits[idx >> 6] |= 1u64 << (idx & 63);
            }
            bundle.total_bins_usize += span_f;
            bundle.total_nnz += nnz_f;
            bundle.unique_occupied += nnz_f - best_new_conflicts;
            bundle.conflict_count += best_new_conflicts;
            bundle.unbundled_bytes += unbundled_sparse_bytes(nnz_f, cand.span + 1);
            bundle.members.push(cand.feature);
        } else {
            // Reclaim and recycle the bitmap of the bundle leaving the trailing `MAX_SEARCH_BUNDLES`
            // window (`materialize_bundle` never reads `occ_bits`), capping live bitmap RAM at
            // `<= MAX_SEARCH_BUNDLES` bitmaps while allowing unlimited output bundles and immunity
            // to leading high-degree singleton poisoning.
            let mut occ_bits = if open.len() >= MAX_SEARCH_BUNDLES {
                let evict_idx = open.len() - MAX_SEARCH_BUNDLES;
                let mut recycled = core::mem::take(&mut open[evict_idx].occ_bits);
                recycled.fill(0);
                recycled
            } else {
                vec![0u64; bitmap_words]
            };
            for &r in cand.row_indices {
                let idx = r as usize;
                occ_bits[idx >> 6] |= 1u64 << (idx & 63);
            }
            open.push(BundleBuilder {
                occ_bits,
                total_bins_usize: 1 + span_f,
                total_nnz: nnz_f,
                unique_occupied: nnz_f,
                conflict_count: 0,
                unbundled_bytes: unbundled_sparse_bytes(nnz_f, cand.span + 1),
                members: vec![cand.feature],
            });
        }
    }

    // Step 5: Singleton unboxing, Two-Level Dense Profitability Guard (stay-sparse / split on
    // unprofitable dense transitions), and canonical ascending-feature ordering.
    //
    // Information-theoretic note:
    // - `SparseU8` (`5 * U`) is ALWAYS `<= unbundled_bytes` (`5 * total_nnz`).
    // - `DenseU8` (`1 * N`) and `DenseU16` (`2 * N`) are permitted ONLY when
    //   `bundle_sparse_rate < spec.sparse_threshold` AND `dense_bytes * 5 <= unbundled_bytes * 4`
    //   (>= 1.25x byte savings vs unbundled, eliminating unprofitable `DenseU16` bloat and `O(N)`
    //   dense-scan regressions on sparse columns!).
    // - `SparseU16` (`6 * U`, `u32` row index + `u16` offset bin vs `5 * U` unbundled `SparseU8`)
    //   is intentionally preserved for sparse bundles (`total_bins > 256`) to retain `O(nnz)`
    //   sparse scanning and single-pass multi-feature amortization.
    struct FinalGroup {
        members: Vec<usize>,
        unique_occupied: usize,
        conflict_count: usize,
        force_sparse: bool,
    }
    let max_sparse_nnz = ((1.0 - spec.sparse_threshold) * (num_rows as f64)).floor() as usize;
    let mut final_groups: Vec<FinalGroup> = Vec::new();

    for mut b in open.into_iter().filter(|b| b.members.len() >= 2) {
        b.members.sort_unstable();
        let bundle_sparse_rate = ((num_rows - b.unique_occupied) as f64) / (num_rows as f64);
        if bundle_sparse_rate >= spec.sparse_threshold {
            // Naturally sparse (`SparseU8` / `SparseU16`).
            final_groups.push(FinalGroup {
                members: b.members,
                unique_occupied: b.unique_occupied,
                conflict_count: b.conflict_count,
                force_sparse: true,
            });
            continue;
        }

        let dense_bytes = projected_dense_bundle_bytes(num_rows, b.total_bins_usize);
        if is_dense_bundle_profitable(dense_bytes, b.unbundled_bytes) {
            // Strictly profitable `DenseU8` / `DenseU16` (`dense_bytes <= 0.80 * unbundled_bytes`).
            final_groups.push(FinalGroup {
                members: b.members,
                unique_occupied: b.unique_occupied,
                conflict_count: b.conflict_count,
                force_sparse: false,
            });
            continue;
        }

        // Unprofitable Dense transition blocked!
        if b.total_bins_usize <= (MAX_U8_BINS as usize) {
            // `SparseU8` guarantees `5 * unique_occupied <= unbundled_bytes` and `O(nnz)` scans.
            final_groups.push(FinalGroup {
                members: b.members,
                unique_occupied: b.unique_occupied,
                conflict_count: b.conflict_count,
                force_sparse: true,
            });
        } else {
            // Unprofitable `DenseU16` (`2 * N > 0.80 * unbundled_bytes`): split deterministically
            // into stay-sparse chunks capped at `sparse_cap <= num_rows / 3` so bundles stay
            // `SparseU8`/`SparseU16` (`<= 2 * N`, fast `O(nnz)` scan) instead of bloating into
            // `DenseU16` (`O(N)` scans).
            let sparse_cap = max_sparse_nnz.min(num_rows / 3).max(num_rows / 4).max(1);
            let mut cur_members: Vec<usize> = Vec::new();
            let mut cur_est_nnz = 0usize;
            for feat in b.members {
                let feat_nnz = SparseStream::from_column(CTX, &columns[feat])?.len();
                if !cur_members.is_empty() && cur_est_nnz + feat_nnz > sparse_cap {
                    if cur_members.len() >= 2 {
                        let (occ, conf) =
                            exact_sub_bundle_occupancy_and_conflicts(CTX, &cur_members, columns)?;
                        let sub_bins: usize = 1 + cur_members
                            .iter()
                            .map(|&f| usize::from(metas[f].num_bins - 1))
                            .sum::<usize>();
                        if sub_bins <= (MAX_U8_BINS as usize) || occ.saturating_mul(3) <= num_rows {
                            final_groups.push(FinalGroup {
                                members: cur_members,
                                unique_occupied: occ,
                                conflict_count: conf,
                                force_sparse: true,
                            });
                        }
                    }
                    cur_members = vec![feat];
                    cur_est_nnz = feat_nnz;
                } else {
                    cur_members.push(feat);
                    cur_est_nnz += feat_nnz;
                }
            }
            if cur_members.len() >= 2 {
                let (occ, conf) =
                    exact_sub_bundle_occupancy_and_conflicts(CTX, &cur_members, columns)?;
                let sub_bins: usize = 1 + cur_members
                    .iter()
                    .map(|&f| usize::from(metas[f].num_bins - 1))
                    .sum::<usize>();
                if sub_bins <= (MAX_U8_BINS as usize) || occ.saturating_mul(3) <= num_rows {
                    final_groups.push(FinalGroup {
                        members: cur_members,
                        unique_occupied: occ,
                        conflict_count: conf,
                        force_sparse: true,
                    });
                }
            }
        }
    }

    if final_groups.is_empty() {
        return Ok(EfbBundleSet {
            bundles: Vec::new(),
            feature_to_bundle: vec![None; n_features],
        });
    }

    final_groups.sort_unstable_by_key(|g| g.members[0]);

    let mut feature_to_bundle = vec![None; n_features];
    struct BundlePlan {
        sub_features: Vec<EfbSubFeature>,
        total_bins: u16,
        unique_occupied: usize,
        conflict_count: usize,
        force_sparse: bool,
    }
    let mut plans = Vec::with_capacity(final_groups.len());

    for (bundle_idx, group) in final_groups.into_iter().enumerate() {
        let mut sub_features = Vec::with_capacity(group.members.len());
        let mut cursor = 1usize;
        for (sub_idx, &feat) in group.members.iter().enumerate() {
            let meta = &metas[feat];
            let bin_offset = u16::try_from(cursor).map_err(|_| ArborError::InvalidData {
                context: CTX,
                reason: format!("bundle bin_offset ({cursor}) overflows u16"),
            })?;
            let sub_idx_u16 = u16::try_from(sub_idx).map_err(|_| ArborError::InvalidData {
                context: CTX,
                reason: format!("bundle sub-feature index ({sub_idx}) overflows u16"),
            })?;
            sub_features.push(EfbSubFeature {
                feature: feat as u32,
                bin_offset,
                num_bins: meta.num_bins,
                most_freq_bin: meta.most_freq_bin,
            });
            feature_to_bundle[feat] = Some((bundle_idx as u32, sub_idx_u16));
            cursor += usize::from(meta.num_bins - 1);
        }
        let total_bins = u16::try_from(cursor).map_err(|_| ArborError::InvalidData {
            context: CTX,
            reason: format!("bundle total_bins ({cursor}) overflows u16"),
        })?;
        plans.push(BundlePlan {
            sub_features,
            total_bins,
            unique_occupied: group.unique_occupied,
            conflict_count: group.conflict_count,
            force_sparse: group.force_sparse,
        });
    }

    // Step 6: Parallel single-value-per-row priority materialization across bundles.
    let n_bundles = plans.len();
    let bundles = if n_bundles > 1 && pool.num_threads() > 1 {
        let slots: Vec<Mutex<Option<Result<FeatureBundle>>>> =
            (0..n_bundles).map(|_| Mutex::new(None)).collect();
        let plans_ref: &[BundlePlan] = &plans;
        pool.for_each_dynamic(n_bundles, 1, |_tid, range| {
            for b_idx in range {
                let plan = &plans_ref[b_idx];
                let res = materialize_bundle(
                    num_rows,
                    plan.sub_features.clone(),
                    plan.total_bins,
                    plan.unique_occupied,
                    plan.conflict_count,
                    spec.sparse_threshold,
                    plan.force_sparse,
                    columns,
                );
                *slots[b_idx].lock().unwrap_or_else(|e| e.into_inner()) = Some(res);
            }
        });
        let mut out = Vec::with_capacity(n_bundles);
        for (b_idx, slot) in slots.into_iter().enumerate() {
            let bundle_res = slot
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take()
                .ok_or_else(|| ArborError::InvalidData {
                    context: CTX,
                    reason: format!("parallel bundle materialization missed bundle {b_idx}"),
                })?;
            out.push(bundle_res?);
        }
        out
    } else {
        let mut out = Vec::with_capacity(n_bundles);
        for plan in plans {
            out.push(materialize_bundle(
                num_rows,
                plan.sub_features,
                plan.total_bins,
                plan.unique_occupied,
                plan.conflict_count,
                spec.sparse_threshold,
                plan.force_sparse,
                columns,
            )?);
        }
        out
    };

    Ok(EfbBundleSet {
        bundles,
        feature_to_bundle,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::column::ColumnChunkWriter;
    use crate::kernels::histogram::{
        KernelBackend, build_column_histogram_contiguous, build_column_histogram_indexed,
    };
    use crate::rng::Xoshiro256PlusPlus;
    use crate::types::FeatureKind;

    fn assert_send_sync<T: Send + Sync>() {}

    fn make_meta(
        num_bins: u16,
        default_bin: u16,
        most_freq_bin: u16,
        has_missing: bool,
        sparse_rate: f64,
    ) -> FeatureColumnMeta {
        FeatureColumnMeta {
            kind: FeatureKind::Numerical,
            num_bins,
            default_bin,
            most_freq_bin,
            missing_bin: has_missing.then_some(num_bins - 1),
            has_missing,
            is_trivial: num_bins == 1,
            sparse_rate,
        }
    }

    fn make_sparse_col(
        num_rows: usize,
        meta: &FeatureColumnMeta,
        entries: &[(u32, u16)],
    ) -> FeatureColumn {
        if meta.num_bins <= 256 {
            let mut rows = AlignedVec::<u32, 64>::try_with_capacity(entries.len()).unwrap();
            let mut bins = AlignedVec::<u8, 64>::try_with_capacity(entries.len()).unwrap();
            for &(r, b) in entries {
                rows.try_push(r).unwrap();
                bins.try_push(b as u8).unwrap();
            }
            FeatureColumn::try_new_sparse_u8(
                num_rows,
                meta.num_bins,
                rows,
                bins,
                meta.most_freq_bin as u8,
            )
            .unwrap()
        } else {
            let mut rows = AlignedVec::<u32, 64>::try_with_capacity(entries.len()).unwrap();
            let mut bins = AlignedVec::<u16, 64>::try_with_capacity(entries.len()).unwrap();
            for &(r, b) in entries {
                rows.try_push(r).unwrap();
                bins.try_push(b).unwrap();
            }
            FeatureColumn::try_new_sparse_u16(
                num_rows,
                meta.num_bins,
                rows,
                bins,
                meta.most_freq_bin,
            )
            .unwrap()
        }
    }

    fn sum_grads(grads: &[GradHess]) -> HistBin {
        let mut total = HistBin::zero();
        for &gh in grads {
            total.accumulate(gh);
        }
        total
    }

    /// Reference 1-buffer ascending-position + ascending-bin MFB reconstruction oracle for a
    /// single unbundled column (matching Wave 1A `build_column_histogram_det_block_*` to 0 ULPs).
    fn unbundled_det_oracle_contiguous(
        col: &FeatureColumn,
        meta: &FeatureColumnMeta,
        row_range: Range<usize>,
        grads: &[GradHess],
        leaf_total: HistBin,
    ) -> (Vec<HistBin>, Vec<u32>) {
        let nb = usize::from(meta.num_bins);
        let mut hist = vec![HistBin::zero(); nb];
        let mut counts = vec![0u32; nb];
        for (offset, &gh) in grads.iter().enumerate() {
            let b = col.bin_at(row_range.start + offset).unwrap();
            if b != meta.most_freq_bin {
                let idx = usize::from(b);
                hist[idx].accumulate(gh);
                counts[idx] += 1;
            }
        }
        reconstruct_most_freq_bin_from_hist(
            "oracle_contiguous",
            &mut hist,
            &mut counts,
            meta.num_bins,
            meta.most_freq_bin,
            grads.len() as u32,
            leaf_total,
            || {
                let mut mfb_hist = HistBin::zero();
                for (offset, &gh) in grads.iter().enumerate() {
                    if col.bin_at(row_range.start + offset).unwrap() == meta.most_freq_bin {
                        gh.accumulate_into(&mut mfb_hist);
                    }
                }
                Ok(mfb_hist)
            },
        )
        .unwrap();
        (hist, counts)
    }

    fn unbundled_det_oracle_indexed(
        col: &FeatureColumn,
        meta: &FeatureColumnMeta,
        indices: &[u32],
        ordered_grads: &[GradHess],
        leaf_total: HistBin,
    ) -> (Vec<HistBin>, Vec<u32>) {
        let nb = usize::from(meta.num_bins);
        let mut hist = vec![HistBin::zero(); nb];
        let mut counts = vec![0u32; nb];
        for (&rid, &gh) in indices.iter().zip(ordered_grads.iter()) {
            let b = col.bin_at(rid as usize).unwrap();
            if b != meta.most_freq_bin {
                let idx = usize::from(b);
                hist[idx].accumulate(gh);
                counts[idx] += 1;
            }
        }
        reconstruct_most_freq_bin_from_hist(
            "oracle_indexed",
            &mut hist,
            &mut counts,
            meta.num_bins,
            meta.most_freq_bin,
            indices.len() as u32,
            leaf_total,
            || {
                let mut mfb_hist = HistBin::zero();
                for (&rid, &gh) in indices.iter().zip(ordered_grads.iter()) {
                    if col.bin_at(rid as usize).unwrap() == meta.most_freq_bin {
                        gh.accumulate_into(&mut mfb_hist);
                    }
                }
                Ok(mfb_hist)
            },
        )
        .unwrap();
        (hist, counts)
    }

    fn assert_hist_0ulp(actual: &[HistBin], expected: &[HistBin]) {
        assert_eq!(actual.len(), expected.len());
        for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert_eq!(
                a.sum_grad.to_bits(),
                e.sum_grad.to_bits(),
                "sum_grad mismatch at bin {i}: actual={} expected={}",
                a.sum_grad,
                e.sum_grad
            );
            assert_eq!(
                a.sum_hess.to_bits(),
                e.sum_hess.to_bits(),
                "sum_hess mismatch at bin {i}: actual={} expected={}",
                a.sum_hess,
                e.sum_hess
            );
        }
    }

    #[test]
    fn efb_types_are_send_and_sync() {
        assert_send_sync::<EfbSpec>();
        assert_send_sync::<EfbSubFeature>();
        assert_send_sync::<BundledColumn>();
        assert_send_sync::<FeatureBundle>();
        assert_send_sync::<EfbBundleSet>();
    }

    #[test]
    fn efb_spec_strict_validation_without_clamping() {
        assert!(EfbSpec::default().validate().is_ok());
        assert!(
            EfbSpec {
                max_conflict_rate: 0.0,
                sparse_threshold: 1.0,
                max_bundle_bins: 2,
            }
            .validate()
            .is_ok()
        );
        assert!(
            EfbSpec {
                max_conflict_rate: 0.999,
                sparse_threshold: 1e-6,
                max_bundle_bins: DEFAULT_MAX_BUNDLE_BINS,
            }
            .validate()
            .is_ok()
        );

        for bad_rate in [
            -1e-12,
            -0.5,
            1.0,
            1.5,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            let err = EfbSpec {
                max_conflict_rate: bad_rate,
                ..EfbSpec::default()
            }
            .validate();
            assert!(matches!(
                err,
                Err(ArborError::InvalidConfig {
                    field: "max_conflict_rate",
                    ..
                })
            ));
        }
        for bad_sp in [0.0, -0.1, 1.0001, f64::NAN, f64::INFINITY] {
            let err = EfbSpec {
                sparse_threshold: bad_sp,
                ..EfbSpec::default()
            }
            .validate();
            assert!(matches!(
                err,
                Err(ArborError::InvalidConfig {
                    field: "sparse_threshold",
                    ..
                })
            ));
        }
        for bad_bins in [0u16, 1u16] {
            let err = EfbSpec {
                max_bundle_bins: bad_bins,
                ..EfbSpec::default()
            }
            .validate();
            assert!(matches!(
                err,
                Err(ArborError::InvalidConfig {
                    field: "max_bundle_bins",
                    ..
                })
            ));
        }

        // `from_binning_config` propagates BinningConfig validation strictly.
        let mut cfg = BinningConfig::default();
        assert!(EfbSpec::from_binning_config(&cfg).is_ok());
        cfg.max_efb_conflict_rate = 0.5;
        assert!(matches!(
            EfbSpec::from_binning_config(&cfg),
            Err(ArborError::InvalidConfig {
                field: "max_efb_conflict_rate",
                ..
            })
        ));
    }

    // M4-T08: Exhaustive & boundary bijection verification up to total_bins == 65_535.
    #[test]
    fn m4_t08_encode_decode_bijection_and_wraparound_safety_up_to_65535() {
        // 1. Small/medium exhaustive check across mfb == 0, interior, mfb == num_bins - 1,
        //    default_bin != most_freq_bin, and missing_bin == num_bins - 1.
        let subs_small = [
            EfbSubFeature {
                feature: 0,
                bin_offset: 1,
                num_bins: 5,
                most_freq_bin: 0, // mfb == 0, missing_bin = 4
            },
            EfbSubFeature {
                feature: 2,
                bin_offset: 5,
                num_bins: 7,
                most_freq_bin: 3, // interior mfb, default_bin != mfb
            },
            EfbSubFeature {
                feature: 5,
                bin_offset: 11,
                num_bins: 6,
                most_freq_bin: 5, // mfb == missing_bin == num_bins - 1
            },
            EfbSubFeature {
                feature: 9,
                bin_offset: 16,
                num_bins: 2,
                most_freq_bin: 1,
            },
        ];
        let total_small = 17u16;
        for sub in &subs_small {
            let span = sub.span();
            let mut seen = vec![false; usize::from(sub.num_bins)];
            for b in 0..sub.num_bins {
                if b == sub.most_freq_bin {
                    continue;
                }
                let eb = encode_bundle_bin(b, sub.bin_offset, sub.most_freq_bin);
                assert!(eb >= sub.bin_offset && eb < sub.bin_offset + span);
                assert_eq!(
                    decode_bundle_bin(eb, sub.bin_offset, span, sub.most_freq_bin),
                    b
                );
                assert_eq!(sub.decode_bin(eb), b);
                assert!(!seen[usize::from(b)]);
                seen[usize::from(b)] = true;
            }
            assert!(!seen[usize::from(sub.most_freq_bin)]);
            for eb in 0..total_small {
                let in_window = eb >= sub.bin_offset && eb < sub.bin_offset + span;
                if !in_window {
                    assert_eq!(sub.decode_bin(eb), sub.most_freq_bin);
                }
            }
        }

        // 2. Maximum total_bins == 65_535 multi-feature partition (proving zero u16 wrap-around).
        let subs_max = [
            EfbSubFeature {
                feature: 0,
                bin_offset: 1,
                num_bins: 256, // span 255 -> [1..256)
                most_freq_bin: 0,
            },
            EfbSubFeature {
                feature: 1,
                bin_offset: 256,
                num_bins: 32_768, // span 32_767 -> [256..33_023)
                most_freq_bin: 17_000,
            },
            EfbSubFeature {
                feature: 2,
                bin_offset: 33_023,
                num_bins: 32_512, // span 32_511 -> [33_023..65_534)
                most_freq_bin: 32_511,
            },
            EfbSubFeature {
                feature: 3,
                bin_offset: 65_534,
                num_bins: 2, // span 1 -> [65_534..65_535), total_bins == 65_535!
                most_freq_bin: 0,
            },
        ];

        #[cfg(not(miri))]
        {
            for sub in &subs_max {
                let span = sub.span();
                for b in 0..sub.num_bins {
                    if b == sub.most_freq_bin {
                        continue;
                    }
                    let eb = encode_bundle_bin(b, sub.bin_offset, sub.most_freq_bin);
                    assert!(eb >= sub.bin_offset && eb < sub.bin_offset + span);
                    assert_eq!(sub.decode_bin(eb), b);
                }
                for eb in 0..DEFAULT_MAX_BUNDLE_BINS {
                    let in_window = eb >= sub.bin_offset && eb < sub.bin_offset + span;
                    if !in_window {
                        assert_eq!(sub.decode_bin(eb), sub.most_freq_bin);
                    }
                }
            }
        }

        #[cfg(miri)]
        {
            // Brisk boundary coverage under Miri including extreme edges 0, offset-1, offset,
            // offset+span-1, offset+span, and 65_534.
            for sub in &subs_max {
                let span = sub.span();
                let sample_bins = [
                    0u16,
                    1,
                    sub.most_freq_bin.saturating_sub(1),
                    sub.most_freq_bin.saturating_add(1).min(sub.num_bins - 1),
                    sub.num_bins - 1,
                ];
                for b in sample_bins {
                    if b == sub.most_freq_bin {
                        continue;
                    }
                    let eb = encode_bundle_bin(b, sub.bin_offset, sub.most_freq_bin);
                    assert!(eb >= sub.bin_offset && eb < sub.bin_offset + span);
                    assert_eq!(sub.decode_bin(eb), b);
                }
                let boundary_ebs = [
                    0u16,
                    1,
                    sub.bin_offset.saturating_sub(1),
                    sub.bin_offset
                        .saturating_add(span)
                        .min(DEFAULT_MAX_BUNDLE_BINS - 1),
                    DEFAULT_MAX_BUNDLE_BINS - 1,
                ];
                for eb in boundary_ebs {
                    let in_window = eb >= sub.bin_offset && eb < sub.bin_offset + span;
                    if !in_window {
                        assert_eq!(sub.decode_bin(eb), sub.most_freq_bin);
                    }
                }
            }
        }

        // 3. Single maximal span (bin_offset=1, num_bins=65_535, span=65_534) boundary check.
        for mfb in [0u16, 1, 32_768, 65_533, 65_534] {
            let sub = EfbSubFeature {
                feature: 0,
                bin_offset: 1,
                num_bins: 65_535,
                most_freq_bin: mfb,
            };
            assert_eq!(sub.decode_bin(0), mfb);
            for b in [0u16, 1, 32_767, 32_768, 65_533, 65_534] {
                if b == mfb {
                    continue;
                }
                let eb = encode_bundle_bin(b, 1, mfb);
                assert!((1..65_535).contains(&eb));
                assert_eq!(sub.decode_bin(eb), b);
            }
        }
    }

    // M4-T09: Deterministic greedy graph coloring, 1T == 4T parity, capacity boundaries,
    // singleton unboxing, and WideSparseEfb-like 96-column -> 4-bundle packing.
    #[test]
    fn m4_t09_greedy_coloring_boundaries_singletons_and_wide_sparse_packing() {
        let pool1 = ThreadPool::new(1).unwrap();
        let pool4 = ThreadPool::new(4).unwrap();

        // Part A: Bin-capacity boundary (256 -> *U8 vs 257 -> *U16, and 65_535 vs 65_536).
        let n_rows = 32;
        let m129 = make_meta(129, 0, 0, false, 0.9);
        let m128 = make_meta(128, 0, 0, false, 0.9);
        let c0 = make_sparse_col(n_rows, &m129, &[(0, 1), (2, 128)]);
        let c1 = make_sparse_col(n_rows, &m128, &[(1, 1), (3, 127)]);
        let spec_lossless = EfbSpec {
            max_conflict_rate: 0.0,
            sparse_threshold: 0.7,
            max_bundle_bins: DEFAULT_MAX_BUNDLE_BINS,
        };
        let set_256 = build_efb_bundles(
            n_rows,
            &[c0.clone(), c1],
            &[m129, m128],
            spec_lossless,
            &pool1,
        )
        .unwrap();
        assert_eq!(set_256.bundles.len(), 1);
        assert_eq!(set_256.bundles[0].total_bins(), 256);
        assert!(matches!(
            set_256.bundles[0].column(),
            BundledColumn::SparseU8 { .. }
        ));

        // 1 + 128 + 128 = 257 -> SparseU16!
        let c1_129 = make_sparse_col(n_rows, &m129, &[(1, 1), (3, 128)]);
        let set_257 = build_efb_bundles(
            n_rows,
            &[c0.clone(), c1_129.clone()],
            &[m129, m129],
            spec_lossless,
            &pool1,
        )
        .unwrap();
        assert_eq!(set_257.bundles.len(), 1);
        assert_eq!(set_257.bundles[0].total_bins(), 257);
        assert!(matches!(
            set_257.bundles[0].column(),
            BundledColumn::SparseU16 { .. }
        ));

        // Capping max_bundle_bins = 256 prevents merging 129 + 129 (both remain singletons).
        let set_capped = build_efb_bundles(
            n_rows,
            &[c0, c1_129],
            &[m129, m129],
            EfbSpec {
                max_bundle_bins: 256,
                ..spec_lossless
            },
            &pool1,
        )
        .unwrap();
        assert!(set_capped.bundles.is_empty());
        assert_eq!(set_capped.feature_to_bundle, vec![None, None]);

        // Max u16 capacity boundary: 32_768 + 32_768 => 1 + 32_767 + 32_767 = 65_535 (fits!).
        let m32768 = make_meta(32_768, 0, 0, false, 0.9);
        let m32769 = make_meta(32_769, 0, 0, false, 0.9);
        let c_hi0 = make_sparse_col(n_rows, &m32768, &[(0, 32_767)]);
        let c_hi1 = make_sparse_col(n_rows, &m32768, &[(1, 32_767)]);
        let set_65535 = build_efb_bundles(
            n_rows,
            &[c_hi0.clone(), c_hi1],
            &[m32768, m32768],
            spec_lossless,
            &pool1,
        )
        .unwrap();
        assert_eq!(set_65535.bundles.len(), 1);
        assert_eq!(set_65535.bundles[0].total_bins(), 65_535);
        assert_eq!(set_65535.bundles[0].bin_at_sub(0, 0).unwrap(), 32_767);
        assert_eq!(set_65535.bundles[0].bin_at_sub(1, 1).unwrap(), 32_767);

        // 1 + 32_767 + 32_768 = 65_536 > 65_535 => MUST NOT merge or overflow u16!
        let c_hi2 = make_sparse_col(n_rows, &m32769, &[(1, 32_768)]);
        let set_65536 = build_efb_bundles(
            n_rows,
            &[c_hi0, c_hi2],
            &[m32768, m32769],
            spec_lossless,
            &pool1,
        )
        .unwrap();
        assert!(set_65536.bundles.is_empty());

        // Part B: WideSparseEfb-like 96 disjoint 255-bin sparse cols (4 blocks x 24)
        // + 1 Trivial + 1 DenseU8 + 1 conflicting sparse singleton -> exact 4 bundles & 1T == 4T!
        #[cfg(miri)]
        const WIDE_ROWS: usize = 96;
        #[cfg(not(miri))]
        const WIDE_ROWS: usize = 960;

        let mut cols = Vec::with_capacity(99);
        let mut metas = Vec::with_capacity(99);

        // Feature 0: Trivial.
        metas.push(make_meta(1, 0, 0, false, 1.0));
        cols.push(FeatureColumn::try_new_trivial(WIDE_ROWS).unwrap());

        // Feature 1: DenseU8 (never bundled).
        let dense_meta = make_meta(16, 0, 0, false, 0.2);
        let mut dw = ColumnChunkWriter::try_new_for_meta(WIDE_ROWS, &dense_meta, 0.7).unwrap();
        let dense_vals: Vec<u16> = (0..WIDE_ROWS).map(|r| (r % 16) as u16).collect();
        dw.write_dense_slice(0, &dense_vals).unwrap();
        metas.push(dense_meta);
        cols.push(dw.finish().unwrap());

        // Features 2..98: 4 blocks x 24 mutually exclusive 255-bin sparse columns.
        for block in 0..4usize {
            for slot in 0..24usize {
                let mut entries = Vec::new();
                for r in 0..WIDE_ROWS {
                    // Within each block, at most 1 of the 24 slots is active per row.
                    if (r + block * 7) % 24 == slot {
                        let b = 1 + ((r + slot) % 254) as u16;
                        entries.push((r as u32, b));
                    }
                }
                let sr = (WIDE_ROWS - entries.len()) as f64 / WIDE_ROWS as f64;
                let meta = make_meta(255, 0, 0, false, sr);
                cols.push(make_sparse_col(WIDE_ROWS, &meta, &entries));
                metas.push(meta);
            }
        }

        // Feature 98: Sparse column active on one row in every block's occupancy (conflicts with all 4).
        let singleton_entries: Vec<(u32, u16)> = (0..24).map(|r| (r as u32, 2)).collect();
        let sing_sr = (WIDE_ROWS - singleton_entries.len()) as f64 / WIDE_ROWS as f64;
        let sing_meta = make_meta(10, 0, 0, false, sing_sr);
        cols.push(make_sparse_col(WIDE_ROWS, &sing_meta, &singleton_entries));
        metas.push(sing_meta);

        let set_1t = build_efb_bundles(WIDE_ROWS, &cols, &metas, spec_lossless, &pool1).unwrap();
        let set_4t = build_efb_bundles(WIDE_ROWS, &cols, &metas, spec_lossless, &pool4).unwrap();
        assert_eq!(
            set_1t, set_4t,
            "1T and 4T EfbBundleSet must be bit-identical"
        );

        // Exact 4 bundles of 24 features each, with Trivial/DenseU8/conflicting singleton unbundled.
        assert_eq!(set_1t.bundles.len(), 4);
        assert_eq!(set_1t.feature_to_bundle[0], None);
        assert_eq!(set_1t.feature_to_bundle[1], None);
        assert_eq!(set_1t.feature_to_bundle[98], None);

        let mut total_unbundled_bytes = 0usize;
        let mut total_bundled_bytes = 0usize;
        for (b_idx, bundle) in set_1t.bundles.iter().enumerate() {
            assert_eq!(bundle.sub_features().len(), 24);
            assert_eq!(bundle.conflict_count(), 0);
            assert_eq!(bundle.total_bins(), 1 + 24 * 254);
            assert_eq!(bundle.storage_bytes(), bundle.memory_bytes());
            total_bundled_bytes += bundle.storage_bytes();
            if b_idx > 0 {
                assert!(
                    bundle.sub_features()[0].feature
                        > set_1t.bundles[b_idx - 1].sub_features()[0].feature
                );
            }
            for w in bundle.sub_features().windows(2) {
                assert!(w[0].feature < w[1].feature);
            }
        }
        for c in &cols[2..98] {
            total_unbundled_bytes += c.payload_bytes();
        }
        assert!(
            total_bundled_bytes < total_unbundled_bytes,
            "bundled bytes ({total_bundled_bytes}) should compress unbundled bytes ({total_unbundled_bytes})"
        );
    }

    // M4-T10: Single-pass histogram construction across all 4 BundledColumn variants,
    // partial active_sub_flags, sorted/unsorted/bagged indices, most_freq_bin != default_bin,
    // missing_bin, and extreme 2^30 gradient cancellation fallback.
    #[test]
    fn m4_t10_single_pass_histograms_all_variants_and_2_30_cancellation() {
        let pool = ThreadPool::new(2).unwrap();

        #[cfg(miri)]
        const N: usize = 128; // >= 4 * 28 = 112 so FourBufBundle256 is exercised under Miri too
        #[cfg(not(miri))]
        const N: usize = 640;

        let mut rng = Xoshiro256PlusPlus::from_seed(0xEFB0_1010);
        // Non-dyadic f32 gradients for strict 0-ULP comparison vs det_oracle, plus dyadic grads
        // for 0-ULP comparison against M3's `build_column_histogram_*`.
        let grads: Vec<GradHess> = (0..N)
            .map(|_| {
                let g = (rng.next_f64() * 6.0 - 3.0) as f32;
                let h = (0.1 + rng.next_f64() * 2.5) as f32;
                GradHess::new(g, h)
            })
            .collect();
        let dyadic_grads: Vec<GradHess> = (0..N)
            .map(|r| {
                let g = (((r % 9) as i32 - 4) as f32) * 0.25;
                let h = (((r % 5) + 1) as f32) * 0.5;
                GradHess::new(g, h)
            })
            .collect();

        // Exercise all 4 BundledColumn variants: (is_sparse, is_u16).
        let configs = [
            // (sparse_threshold, num_bins_f0, num_bins_f1, num_bins_f2, expected_sparse, expected_u16)
            (0.95, 8u16, 10u16, 12u16, false, false), // DenseU8 (total_bins = 28 <= 256)
            (0.10, 8u16, 10u16, 12u16, true, false),  // SparseU8 (total_bins = 28 <= 256)
            (0.95, 140u16, 140u16, 16u16, false, true), // DenseU16 (total_bins = 294 > 256)
            (0.10, 140u16, 140u16, 16u16, true, true), // SparseU16 (total_bins = 294 > 256)
        ];

        for &(sp_thresh, nb0, nb1, nb2, expect_sparse, expect_u16) in &configs {
            // Mix mfb == 0, interior mfb != default_bin, and mfb == missing_bin!
            let meta0 = make_meta(nb0, 0, 0, true, 0.85);
            let meta1 = make_meta(nb1, 1, 4, true, 0.85); // default_bin != most_freq_bin, has missing_bin!
            let meta2 = make_meta(nb2, 2, nb2 - 1, true, 0.85); // most_freq_bin == missing_bin!

            let mut e0 = Vec::new();
            let mut e1 = Vec::new();
            let mut e2 = Vec::new();
            // Leave rows [N/2 .. N/2 + 8) completely empty (all mfb) to exercise `lo == hi`!
            let empty_start = N / 2;
            let empty_end = (empty_start + 8).min(N);
            for r in 0..N {
                if (empty_start..empty_end).contains(&r) {
                    continue;
                }
                // Mutually exclusive assignment (0 conflicts), leaving ~25% of rows all-mfb.
                match r % 4 {
                    0 => {
                        let mut b = (r % usize::from(nb0)) as u16;
                        if b == meta0.most_freq_bin {
                            b = nb0 - 1;
                        }
                        e0.push((r as u32, b));
                    }
                    1 => {
                        let mut b = (r % usize::from(nb1)) as u16;
                        if b == meta1.most_freq_bin {
                            b = 0;
                        }
                        e1.push((r as u32, b));
                    }
                    2 => {
                        let mut b = (r % usize::from(nb2)) as u16;
                        if b == meta2.most_freq_bin {
                            b = 0;
                        }
                        e2.push((r as u32, b));
                    }
                    _ => {}
                }
            }

            let cols = vec![
                make_sparse_col(N, &meta0, &e0),
                make_sparse_col(N, &meta1, &e1),
                make_sparse_col(N, &meta2, &e2),
            ];
            let metas = vec![meta0, meta1, meta2];
            let spec = EfbSpec {
                max_conflict_rate: 0.0,
                sparse_threshold: sp_thresh,
                max_bundle_bins: DEFAULT_MAX_BUNDLE_BINS,
            };
            let set = build_efb_bundles(N, &cols, &metas, spec, &pool).unwrap();
            assert_eq!(set.bundles.len(), 1);
            let bundle = &set.bundles[0];
            assert_eq!(bundle.conflict_count(), 0);

            match (expect_sparse, expect_u16) {
                (false, false) => assert!(matches!(bundle.column(), BundledColumn::DenseU8 { .. })),
                (true, false) => assert!(matches!(bundle.column(), BundledColumn::SparseU8 { .. })),
                (false, true) => assert!(matches!(bundle.column(), BundledColumn::DenseU16 { .. })),
                (true, true) => assert!(matches!(bundle.column(), BundledColumn::SparseU16 { .. })),
            }

            // Exact `bin_at_sub` round-trip on every row and sub-feature.
            for (sub_idx, sub) in bundle.sub_features().iter().enumerate() {
                let f = sub.feature as usize;
                for r in 0..N {
                    assert_eq!(
                        bundle.bin_at_sub(r, sub_idx).unwrap(),
                        cols[f].bin_at(r).unwrap()
                    );
                }
            }

            let layout = LeafHistLayout::from_metas(&metas).unwrap();
            let (slot_start, slot_len, base_lut) =
                bundle.build_group_rel_slot_lut(&layout).unwrap();

            // 1. Contiguous full range + sub-range + `lo == hi` empty sub-range (deterministic_1buf = true & false).
            for range in [0..N, 3..(N - 5), empty_start..empty_end] {
                let g_slice = &grads[range.clone()];
                let leaf_total = sum_grads(g_slice);
                let mut gbins = vec![HistBin::zero(); slot_len];
                let mut gcnts = vec![0u32; slot_len];
                bundle
                    .build_histograms_contiguous(
                        range.clone(),
                        g_slice,
                        leaf_total,
                        slot_start,
                        base_lut.as_slice(),
                        None,
                        true,
                        &mut gbins,
                        &mut gcnts,
                    )
                    .unwrap();

                for f in 0..3 {
                    let fm = layout.feature_meta(f).unwrap();
                    let off = fm.slot_offset - slot_start;
                    let nb = usize::from(fm.num_bins);
                    let (exp_h, exp_c) = unbundled_det_oracle_contiguous(
                        &cols[f],
                        &metas[f],
                        range.clone(),
                        g_slice,
                        leaf_total,
                    );
                    assert_hist_0ulp(&gbins[off..off + nb], &exp_h);
                    assert_eq!(&gcnts[off..off + nb], exp_c.as_slice());
                }

                // Also verify dyadic grads match M3 `build_column_histogram_contiguous` to 0 ULPs
                // even under `deterministic_1buf = false` (exercises `FourBufBundle256`!).
                let dg_slice = &dyadic_grads[range.clone()];
                let dtotal = sum_grads(dg_slice);
                bundle
                    .build_histograms_contiguous(
                        range.clone(),
                        dg_slice,
                        dtotal,
                        slot_start,
                        base_lut.as_slice(),
                        None,
                        false,
                        &mut gbins,
                        &mut gcnts,
                    )
                    .unwrap();
                for f in 0..3 {
                    let fm = layout.feature_meta(f).unwrap();
                    let off = fm.slot_offset - slot_start;
                    let nb = usize::from(fm.num_bins);
                    let mut m3_h = vec![HistBin::zero(); nb];
                    let mut m3_c = vec![0u32; nb];
                    build_column_histogram_contiguous(
                        &cols[f],
                        &metas[f],
                        range.clone(),
                        dg_slice,
                        dtotal,
                        &mut m3_h,
                        &mut m3_c,
                        KernelBackend::Scalar,
                    )
                    .unwrap();
                    assert_hist_0ulp(&gbins[off..off + nb], &m3_h);
                    assert_eq!(&gcnts[off..off + nb], m3_c.as_slice());
                }
            }

            // 2. Indexed sorted (with duplicate bagged rows!), shuffled/unsorted, and partial `active_sub_flags`.
            let mut sorted_bagged: Vec<u32> = (0..N as u32).filter(|r| r % 3 != 0).collect();
            sorted_bagged.push(1);
            sorted_bagged.push(2);
            sorted_bagged.push((N - 1) as u32);
            sorted_bagged.sort_unstable();

            let mut shuffled = sorted_bagged.clone();
            shuffled.reverse();
            if shuffled.len() >= 4 {
                let mid = shuffled.len() / 2;
                shuffled.swap(0, mid);
            }

            let empty_idx: Vec<u32> = (empty_start..empty_end).map(|r| r as u32).collect();

            for (indices, known_sorted) in [
                (sorted_bagged.as_slice(), Some(true)),
                (sorted_bagged.as_slice(), None),
                (sorted_bagged.as_slice(), Some(false)),
                (shuffled.as_slice(), Some(false)),
                (shuffled.as_slice(), None),
                (empty_idx.as_slice(), Some(true)),
            ] {
                let ord_g: Vec<GradHess> = indices.iter().map(|&r| grads[r as usize]).collect();
                let leaf_total = sum_grads(&ord_g);
                let mut gbins = vec![HistBin::zero(); slot_len];
                let mut gcnts = vec![0u32; slot_len];

                // Test partial `active_sub_flags = Some(&[true, false, true])` with BOTH unmodified
                // base_lut AND sentinel values in inactive feature 1's slot!
                let sentinel = HistBin {
                    sum_grad: 999.5,
                    sum_hess: 777.25,
                };
                let fm1 = layout.feature_meta(1).unwrap();
                let off1 = fm1.slot_offset - slot_start;
                let nb1_usize = usize::from(fm1.num_bins);
                gbins[off1..off1 + nb1_usize].fill(sentinel);
                gcnts[off1..off1 + nb1_usize].fill(42);

                bundle
                    .build_histograms_indexed(
                        indices,
                        &ord_g,
                        known_sorted,
                        leaf_total,
                        slot_start,
                        base_lut.as_slice(),
                        Some(&[true, false, true]),
                        true,
                        &mut gbins,
                        &mut gcnts,
                    )
                    .unwrap();

                // Inactive sub-feature 1 MUST remain 100% untouched!
                for b in 0..nb1_usize {
                    assert_eq!(gbins[off1 + b], sentinel);
                    assert_eq!(gcnts[off1 + b], 42);
                }

                // Active sub-features 0 and 2 MUST match unbundled det oracle to 0 ULPs!
                for f in [0usize, 2usize] {
                    let fm = layout.feature_meta(f).unwrap();
                    let off = fm.slot_offset - slot_start;
                    let nb = usize::from(fm.num_bins);
                    let (exp_h, exp_c) = unbundled_det_oracle_indexed(
                        &cols[f], &metas[f], indices, &ord_g, leaf_total,
                    );
                    assert_hist_0ulp(&gbins[off..off + nb], &exp_h);
                    assert_eq!(&gcnts[off..off + nb], exp_c.as_slice());
                }

                // Also test pre-masked LUT + all-active dyadic parity vs M3 indexed builder.
                let mut masked_lut = base_lut.try_clone().unwrap();
                let sub1 = bundle.sub_features()[1];
                let s1 = usize::from(sub1.bin_offset);
                let e1_end = s1 + usize::from(sub1.span());
                masked_lut.as_mut_slice()[s1..e1_end].fill(INACTIVE_BUNDLE_BIN_SLOT);

                let ord_dg: Vec<GradHess> =
                    indices.iter().map(|&r| dyadic_grads[r as usize]).collect();
                let dtotal = sum_grads(&ord_dg);
                gbins[off1..off1 + nb1_usize].fill(sentinel);
                gcnts[off1..off1 + nb1_usize].fill(99);
                bundle
                    .build_histograms_indexed(
                        indices,
                        &ord_dg,
                        known_sorted,
                        dtotal,
                        slot_start,
                        masked_lut.as_slice(),
                        Some(&[true, false, true]),
                        false,
                        &mut gbins,
                        &mut gcnts,
                    )
                    .unwrap();
                for b in 0..nb1_usize {
                    assert_eq!(gbins[off1 + b], sentinel);
                    assert_eq!(gcnts[off1 + b], 99);
                }
                for f in [0usize, 2usize] {
                    let fm = layout.feature_meta(f).unwrap();
                    let off = fm.slot_offset - slot_start;
                    let nb = usize::from(fm.num_bins);
                    let mut m3_h = vec![HistBin::zero(); nb];
                    let mut m3_c = vec![0u32; nb];
                    build_column_histogram_indexed(
                        &cols[f],
                        &metas[f],
                        indices,
                        &ord_dg,
                        known_sorted,
                        dtotal,
                        &mut m3_h,
                        &mut m3_c,
                        KernelBackend::Scalar,
                    )
                    .unwrap();
                    assert_hist_0ulp(&gbins[off..off + nb], &m3_h);
                    assert_eq!(&gcnts[off..off + nb], m3_c.as_slice());
                }
            }

            // 3. Extreme 2^30 gradient & Hessian cancellation fallback on `most_freq_bin` across
            //    contiguous, sorted indexed, and unsorted indexed paths!
            let huge = (1u64 << 30) as f32; // 1.0737e9 -> triggers > 2^20 cancellation ratio!
            let first_rows = [e0[0].0 as usize, e1[0].0 as usize, e2[0].0 as usize];
            let all_sorted: Vec<u32> = (0..N as u32).collect();
            let all_rev: Vec<u32> = (0..N as u32).rev().collect();
            let mut gbins = vec![HistBin::zero(); slot_len];
            let mut gcnts = vec![0u32; slot_len];

            for target_f in 0..3 {
                let mut cancel_grads = vec![GradHess::new(0.001, 1.0e-4); N];
                // Place +2^30 on one non-mfb row of `target_f` so `leaf_total - non_mfb_sum`
                // suffers > 2^20 cancellation on `target_f`'s `most_freq_bin`.
                cancel_grads[first_rows[target_f]] = GradHess::new(huge, huge);
                // Place a distinct finite entry on another sub-feature's non-mfb row (where
                // `target_f` IS at its `most_freq_bin`) to verify the fallback includes BOTH
                // bundle-bin-0 rows AND other-sub-feature rows!
                cancel_grads[first_rows[(target_f + 1) % 3]] = GradHess::new(0.25, 0.5);

                let fm = layout.feature_meta(target_f).unwrap();
                let off = fm.slot_offset - slot_start;
                let mfb = usize::from(metas[target_f].most_freq_bin);

                let cancel_total = sum_grads(&cancel_grads);
                bundle
                    .build_histograms_contiguous(
                        0..N,
                        &cancel_grads,
                        cancel_total,
                        slot_start,
                        base_lut.as_slice(),
                        None,
                        true,
                        &mut gbins,
                        &mut gcnts,
                    )
                    .unwrap();

                let mut exact_mfb = HistBin::zero();
                let mut exact_cnt = 0u32;
                for (r, &gh) in cancel_grads.iter().enumerate() {
                    if cols[target_f].bin_at(r).unwrap() == metas[target_f].most_freq_bin {
                        exact_mfb.accumulate(gh);
                        exact_cnt += 1;
                    }
                }
                assert_eq!(gcnts[off + mfb], exact_cnt);
                assert!(gbins[off + mfb].sum_hess >= 0.0);
                assert_eq!(
                    gbins[off + mfb].sum_grad.to_bits(),
                    exact_mfb.sum_grad.to_bits(),
                    "2^30 cancellation fallback mismatch on feature {target_f} (contiguous)"
                );
                assert_eq!(
                    gbins[off + mfb].sum_hess.to_bits(),
                    exact_mfb.sum_hess.to_bits(),
                    "2^30 cancellation fallback hess mismatch on feature {target_f} (contiguous)"
                );

                for (idx_slice, known) in [
                    (all_sorted.as_slice(), Some(true)),
                    (all_rev.as_slice(), Some(false)),
                ] {
                    let ord_cg: Vec<GradHess> = idx_slice
                        .iter()
                        .map(|&r| cancel_grads[r as usize])
                        .collect();
                    let ord_tot = sum_grads(&ord_cg);
                    bundle
                        .build_histograms_indexed(
                            idx_slice,
                            &ord_cg,
                            known,
                            ord_tot,
                            slot_start,
                            base_lut.as_slice(),
                            None,
                            true,
                            &mut gbins,
                            &mut gcnts,
                        )
                        .unwrap();
                    let mut exact_idx_mfb = HistBin::zero();
                    for (&rid, &gh) in idx_slice.iter().zip(ord_cg.iter()) {
                        if cols[target_f].bin_at(rid as usize).unwrap()
                            == metas[target_f].most_freq_bin
                        {
                            exact_idx_mfb.accumulate(gh);
                        }
                    }
                    assert!(gbins[off + mfb].sum_hess >= 0.0);
                    assert_eq!(
                        gbins[off + mfb].sum_grad.to_bits(),
                        exact_idx_mfb.sum_grad.to_bits()
                    );
                    assert_eq!(
                        gbins[off + mfb].sum_hess.to_bits(),
                        exact_idx_mfb.sum_hess.to_bits()
                    );
                }
            }
        }
    }

    // M4-T10 extra: Tier 2 galloping sparse indexed path (`(hi - lo) * 16 < indices.len()`).
    #[test]
    fn sparse_bundle_indexed_tier2_gallop_and_duplicate_bagged_rows() {
        let pool = ThreadPool::new(1).unwrap();
        let n_rows = 256;
        let m0 = make_meta(10, 0, 0, false, 0.99);
        let m1 = make_meta(10, 0, 3, true, 0.99);
        // Only 4 non-zero rows across 256 rows -> (hi - lo) * 16 = 64 < 256 -> Tier 2 gallop!
        let c0 = make_sparse_col(n_rows, &m0, &[(10, 4), (100, 7)]);
        let c1 = make_sparse_col(n_rows, &m1, &[(50, 9), (200, 1)]);
        let spec = EfbSpec {
            max_conflict_rate: 0.0,
            sparse_threshold: 0.5,
            max_bundle_bins: DEFAULT_MAX_BUNDLE_BINS,
        };
        let set =
            build_efb_bundles(n_rows, &[c0.clone(), c1.clone()], &[m0, m1], spec, &pool).unwrap();
        assert_eq!(set.bundles.len(), 1);
        let bundle = &set.bundles[0];
        assert!(matches!(bundle.column(), BundledColumn::SparseU8 { .. }));

        let layout = LeafHistLayout::from_metas(&[m0, m1]).unwrap();
        let (slot_start, slot_len, lut) = bundle.build_group_rel_slot_lut(&layout).unwrap();

        // Duplicate bagged indices on sparse hit rows (10 and 50).
        let mut indices: Vec<u32> = (0..n_rows as u32).collect();
        indices.push(10);
        indices.push(10);
        indices.push(50);
        indices.sort_unstable();
        let grads: Vec<GradHess> = indices
            .iter()
            .enumerate()
            .map(|(i, &r)| GradHess::new(((i % 7) as f32 - 3.0) * 0.25, ((r % 5) + 1) as f32))
            .collect();
        let total = sum_grads(&grads);

        let mut gbins = vec![HistBin::zero(); slot_len];
        let mut gcnts = vec![0u32; slot_len];
        bundle
            .build_histograms_indexed(
                &indices,
                &grads,
                Some(true),
                total,
                slot_start,
                lut.as_slice(),
                None,
                true,
                &mut gbins,
                &mut gcnts,
            )
            .unwrap();

        for (f, (col, meta)) in [(c0, m0), (c1, m1)].iter().enumerate() {
            let fm = layout.feature_meta(f).unwrap();
            let off = fm.slot_offset - slot_start;
            let nb = usize::from(fm.num_bins);
            let (exp_h, exp_c) = unbundled_det_oracle_indexed(col, meta, &indices, &grads, total);
            assert_hist_0ulp(&gbins[off..off + nb], &exp_h);
            assert_eq!(&gcnts[off..off + nb], exp_c.as_slice());
        }
    }

    // M4-T11: Nonzero conflict resolution (`max_conflict_rate > 0.0`): lowest logical feature
    // deterministically wins across Dense* & Sparse*, root contiguous == child indexed sum ==
    // bin_at_sub, signal-preservation guard, exact pigeonhole prune, and 1T == 4T invariance.
    #[test]
    fn m4_t11_nonzero_conflict_lowest_feature_priority_and_root_child_consistency() {
        let pool1 = ThreadPool::new(1).unwrap();
        let pool4 = ThreadPool::new(4).unwrap();
        let n_rows = 40;

        // Feature 0: default_bin=0, most_freq_bin=2, has missing_bin=5.
        // Feature 1: default_bin=1, most_freq_bin=4, has missing_bin=7.
        // Feature 2: default_bin=0, most_freq_bin=0, has missing_bin=6.
        // Deliberate 2-way conflict at row 5 (f0 & f1) and row 12 (f1 & f2),
        // and 3-way conflict at row 20 (f0 & f1 & f2)!
        let m0 = make_meta(6, 0, 2, true, 0.75);
        let m1 = make_meta(8, 1, 4, true, 0.75);
        let m2 = make_meta(7, 0, 0, true, 0.75);

        let c0 = make_sparse_col(
            n_rows,
            &m0,
            &[(0, 0), (1, 5), (5, 3), (10, 1), (20, 5), (30, 4)],
        );
        let c1 = make_sparse_col(
            n_rows,
            &m1,
            &[(2, 0), (5, 6), (12, 7), (15, 2), (20, 3), (31, 5)],
        );
        let c2 = make_sparse_col(
            n_rows,
            &m2,
            &[(3, 1), (12, 5), (18, 6), (20, 4), (25, 2), (32, 3)],
        );
        let cols = vec![c0, c1, c2];
        let metas = vec![m0, m1, m2];

        // Test BOTH Dense* (`sparse_threshold = 0.99`) and Sparse* (`sparse_threshold = 0.20`).
        for (sp_thresh, expect_sparse) in [(0.99, false), (0.20, true)] {
            let spec = EfbSpec {
                max_conflict_rate: 0.2, // budget = 8 conflicts
                sparse_threshold: sp_thresh,
                max_bundle_bins: DEFAULT_MAX_BUNDLE_BINS,
            };
            let set1 = build_efb_bundles(n_rows, &cols, &metas, spec, &pool1).unwrap();
            let set4 = build_efb_bundles(n_rows, &cols, &metas, spec, &pool4).unwrap();
            assert_eq!(set1, set4);
            assert_eq!(set1.bundles.len(), 1);
            let bundle = &set1.bundles[0];
            assert_eq!(bundle.column().is_sparse(), expect_sparse);
            assert_eq!(bundle.sub_features().len(), 3);
            // Total conflicts: row 5 (f0 vs f1 -> 1), row 12 (f1 vs f2 -> 1), row 20 (f0 vs f1 vs f2 -> 2) = 4!
            assert_eq!(bundle.conflict_count(), 4);

            // Verify lowest logical feature wins on every conflict row!
            // Row 5 (f0=3, f1=6): f0 wins -> f0=3, f1=mfb(4), f2=mfb(0).
            assert_eq!(bundle.bin_at_sub(5, 0).unwrap(), 3);
            assert_eq!(bundle.bin_at_sub(5, 1).unwrap(), 4);
            assert_eq!(bundle.bin_at_sub(5, 2).unwrap(), 0);
            // Row 12 (f1=7, f2=5): f1 wins -> f0=mfb(2), f1=7, f2=mfb(0).
            assert_eq!(bundle.bin_at_sub(12, 0).unwrap(), 2);
            assert_eq!(bundle.bin_at_sub(12, 1).unwrap(), 7);
            assert_eq!(bundle.bin_at_sub(12, 2).unwrap(), 0);
            // Row 20 (f0=5, f1=3, f2=4): f0 wins -> f0=5, f1=mfb(4), f2=mfb(0).
            assert_eq!(bundle.bin_at_sub(20, 0).unwrap(), 5);
            assert_eq!(bundle.bin_at_sub(20, 1).unwrap(), 4);
            assert_eq!(bundle.bin_at_sub(20, 2).unwrap(), 0);
            // Non-conflicting rows remain exact.
            assert_eq!(bundle.bin_at_sub(1, 0).unwrap(), 5);
            assert_eq!(bundle.bin_at_sub(2, 1).unwrap(), 0);
            assert_eq!(bundle.bin_at_sub(3, 2).unwrap(), 1);

            // Verify root contiguous histogram == left_child_indexed + right_child_indexed == direct bin_at_sub!
            let grads: Vec<GradHess> = (0..n_rows)
                .map(|r| GradHess::new((((r % 7) as i32 - 3) as f32) * 0.5, ((r % 4) + 1) as f32))
                .collect();
            let root_total = sum_grads(&grads);
            let layout = LeafHistLayout::from_metas(&metas).unwrap();
            let (slot_start, slot_len, lut) = bundle.build_group_rel_slot_lut(&layout).unwrap();

            let mut root_bins = vec![HistBin::zero(); slot_len];
            let mut root_cnts = vec![0u32; slot_len];
            bundle
                .build_histograms_contiguous(
                    0..n_rows,
                    &grads,
                    root_total,
                    slot_start,
                    lut.as_slice(),
                    None,
                    true,
                    &mut root_bins,
                    &mut root_cnts,
                )
                .unwrap();

            // Partition rows into left (even rows) and right (odd rows), including conflict rows 5, 12, 20!
            let left_idx: Vec<u32> = (0..n_rows as u32).filter(|r| r % 2 == 0).collect();
            let right_idx: Vec<u32> = (0..n_rows as u32).filter(|r| r % 2 == 1).collect();
            let left_g: Vec<GradHess> = left_idx.iter().map(|&r| grads[r as usize]).collect();
            let right_g: Vec<GradHess> = right_idx.iter().map(|&r| grads[r as usize]).collect();

            let mut l_bins = vec![HistBin::zero(); slot_len];
            let mut l_cnts = vec![0u32; slot_len];
            let mut r_bins = vec![HistBin::zero(); slot_len];
            let mut r_cnts = vec![0u32; slot_len];

            bundle
                .build_histograms_indexed(
                    &left_idx,
                    &left_g,
                    Some(true),
                    sum_grads(&left_g),
                    slot_start,
                    lut.as_slice(),
                    None,
                    true,
                    &mut l_bins,
                    &mut l_cnts,
                )
                .unwrap();
            bundle
                .build_histograms_indexed(
                    &right_idx,
                    &right_g,
                    Some(true),
                    sum_grads(&right_g),
                    slot_start,
                    lut.as_slice(),
                    None,
                    true,
                    &mut r_bins,
                    &mut r_cnts,
                )
                .unwrap();

            // Exact equality: root == left + right == direct bin_at_sub across all sub-features!
            for f in 0..3 {
                let fm = layout.feature_meta(f).unwrap();
                let off = fm.slot_offset - slot_start;
                let nb = usize::from(fm.num_bins);
                let mut direct_bins = vec![HistBin::zero(); nb];
                let mut direct_cnts = vec![0u32; nb];
                for (r, &gh) in grads.iter().enumerate() {
                    let b = usize::from(bundle.bin_at_sub(r, f).unwrap());
                    direct_bins[b].accumulate(gh);
                    direct_cnts[b] += 1;
                }
                for b in 0..nb {
                    let mut sum_lr = l_bins[off + b];
                    sum_lr.add_assign(r_bins[off + b]);
                    let cnt_lr = l_cnts[off + b] + r_cnts[off + b];
                    assert_eq!(root_cnts[off + b], cnt_lr);
                    assert_eq!(root_cnts[off + b], direct_cnts[b]);
                    assert_eq!(
                        root_bins[off + b].sum_grad.to_bits(),
                        sum_lr.sum_grad.to_bits()
                    );
                    assert_eq!(
                        root_bins[off + b].sum_hess.to_bits(),
                        sum_lr.sum_hess.to_bits()
                    );
                    assert_eq!(
                        root_bins[off + b].sum_grad.to_bits(),
                        direct_bins[b].sum_grad.to_bits()
                    );
                    assert_eq!(
                        root_bins[off + b].sum_hess.to_bits(),
                        direct_bins[b].sum_hess.to_bits()
                    );
                }
            }
        }

        // Per-feature signal-preservation guard (`new_conflicts * 2 <= nnz_f`):
        // A tiny nnz=2 feature whose 2 active rows BOTH overlap an existing larger feature
        // MUST NOT be erased into that bundle even when max_conflicts == 2!
        let m_big = make_meta(4, 0, 0, false, 0.5);
        let m_tiny = make_meta(4, 0, 0, false, 0.8);
        let c_big = make_sparse_col(10, &m_big, &[(0, 1), (1, 1), (2, 1), (3, 1), (4, 1)]);
        let c_tiny = make_sparse_col(10, &m_tiny, &[(0, 2), (1, 2)]);
        let set_sig = build_efb_bundles(
            10,
            &[c_big, c_tiny],
            &[m_big, m_tiny],
            EfbSpec {
                max_conflict_rate: 0.25, // max_conflicts = 2
                sparse_threshold: 0.7,
                max_bundle_bins: DEFAULT_MAX_BUNDLE_BINS,
            },
            &pool1,
        )
        .unwrap();
        assert!(
            set_sig.bundles.is_empty(),
            "tiny nnz=2 feature with 2/2 (100%) overlap must be protected by signal-preservation guard"
        );

        // Exact pigeonhole bound verification:
        // num_rows = 10, max_conflicts = 2:
        // f0 = {0..5} (nnz=5), f1 = {0,5,6,7,8} (nnz=5, overlaps {0} -> U=9, conflict_count=1),
        // f2 = {8,9} (nnz=2, overlaps {8} -> new_conflicts=1 <= nnz/2=1, total conflicts=2 <= 2!).
        // All 3 MUST pack into 1 bundle (proving unique_occupied pigeonhole bound does not false-prune!).
        let m_p = make_meta(4, 0, 0, false, 0.5);
        let p0 = make_sparse_col(10, &m_p, &[(0, 1), (1, 1), (2, 1), (3, 1), (4, 1)]);
        let p1 = make_sparse_col(10, &m_p, &[(0, 2), (5, 2), (6, 2), (7, 2), (8, 2)]);
        let p2 = make_sparse_col(10, &m_p, &[(8, 3), (9, 3)]);
        let set_pigeon = build_efb_bundles(
            10,
            &[p0, p1, p2],
            &[m_p, m_p, m_p],
            EfbSpec {
                max_conflict_rate: 0.2, // max_conflicts = 2
                sparse_threshold: 0.7,
                max_bundle_bins: DEFAULT_MAX_BUNDLE_BINS,
            },
            &pool1,
        )
        .unwrap();
        assert_eq!(set_pigeon.bundles.len(), 1);
        assert_eq!(set_pigeon.bundles[0].sub_features().len(), 3);
        assert_eq!(set_pigeon.bundles[0].conflict_count(), 2);
    }

    #[test]
    fn build_efb_and_histogram_error_paths_reject_malformed_inputs() {
        let pool = ThreadPool::new(1).unwrap();
        let meta = make_meta(4, 0, 0, false, 0.75);
        let col = make_sparse_col(8, &meta, &[(1, 2), (5, 3)]);
        let spec = EfbSpec::default();

        // num_rows == 0
        assert!(matches!(
            build_efb_bundles(0, core::slice::from_ref(&col), &[meta], spec, &pool),
            Err(ArborError::InvalidData { .. })
        ));
        // columns vs metas length mismatch
        assert!(matches!(
            build_efb_bundles(8, core::slice::from_ref(&col), &[meta, meta], spec, &pool),
            Err(ArborError::ShapeMismatch { .. })
        ));
        // column row count mismatch
        assert!(matches!(
            build_efb_bundles(10, core::slice::from_ref(&col), &[meta], spec, &pool),
            Err(ArborError::ShapeMismatch { .. })
        ));
        // empty columns returns empty bundle set cleanly
        let empty = build_efb_bundles(8, &[], &[], spec, &pool).unwrap();
        assert!(empty.bundles.is_empty());
        assert!(empty.feature_to_bundle.is_empty());

        // Corrupted sparse column (unsorted row_indices) rejected.
        let mut bad_rows = AlignedVec::<u32, 64>::new();
        bad_rows.try_push(5).unwrap();
        bad_rows.try_push(2).unwrap();
        let mut bad_bins = AlignedVec::<u8, 64>::new();
        bad_bins.try_push(1).unwrap();
        bad_bins.try_push(2).unwrap();
        let bad_col = FeatureColumn::SparseU8 {
            num_rows: 8,
            row_indices: bad_rows,
            bins: bad_bins,
            most_freq_bin: 0,
        };
        assert!(matches!(
            build_efb_bundles(8, &[col.clone(), bad_col], &[meta, meta], spec, &pool),
            Err(ArborError::InvalidData { .. })
        ));

        // Valid bundle error checks on bin_at_sub and build_histograms_*.
        let col2 = make_sparse_col(8, &meta, &[(2, 1), (6, 2)]);
        let set = build_efb_bundles(8, &[col, col2], &[meta, meta], spec, &pool).unwrap();
        let bundle = &set.bundles[0];
        assert!(matches!(
            bundle.bin_at_sub(8, 0),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            bundle.bin_at_sub(0, 2),
            Err(ArborError::InvalidData { .. })
        ));

        let layout = LeafHistLayout::from_metas(&[meta, meta]).unwrap();
        let (slot_start, slot_len, lut) = bundle.build_group_rel_slot_lut(&layout).unwrap();
        let grads = vec![GradHess::new(1.0, 1.0); 8];
        let mut gbins = vec![HistBin::zero(); slot_len];
        let mut gcnts = vec![0u32; slot_len];

        // OOB row_range
        assert!(matches!(
            bundle.build_histograms_contiguous(
                0..9,
                &grads,
                HistBin::zero(),
                slot_start,
                lut.as_slice(),
                None,
                true,
                &mut gbins,
                &mut gcnts,
            ),
            Err(ArborError::InvalidData { .. })
        ));
        // Wrong LUT length
        assert!(matches!(
            bundle.build_histograms_contiguous(
                0..8,
                &grads,
                HistBin::zero(),
                slot_start,
                &lut.as_slice()[..2],
                None,
                true,
                &mut gbins,
                &mut gcnts,
            ),
            Err(ArborError::ShapeMismatch { .. })
        ));
        // Wrong active_sub_flags length
        assert!(matches!(
            bundle.build_histograms_contiguous(
                0..8,
                &grads,
                HistBin::zero(),
                slot_start,
                lut.as_slice(),
                Some(&[true]),
                true,
                &mut gbins,
                &mut gcnts,
            ),
            Err(ArborError::ShapeMismatch { .. })
        ));
        // Inverted indices_known_sorted = Some(true)
        assert!(matches!(
            bundle.build_histograms_indexed(
                &[5, 2],
                &grads[..2],
                Some(true),
                HistBin::zero(),
                slot_start,
                lut.as_slice(),
                None,
                true,
                &mut gbins,
                &mut gcnts,
            ),
            Err(ArborError::InvalidData { .. })
        ));
        // OOB index in indexed path
        assert!(matches!(
            bundle.build_histograms_indexed(
                &[0, 8],
                &grads[..2],
                Some(false),
                HistBin::zero(),
                slot_start,
                lut.as_slice(),
                None,
                true,
                &mut gbins,
                &mut gcnts,
            ),
            Err(ArborError::InvalidData { .. })
        ));
        // Undersized group_bins
        assert!(matches!(
            bundle.build_histograms_contiguous(
                0..8,
                &grads,
                HistBin::zero(),
                slot_start,
                lut.as_slice(),
                None,
                true,
                &mut gbins[..2],
                &mut gcnts,
            ),
            Err(ArborError::ShapeMismatch { .. })
        ));

        // Also test SparseU8 bundle with inverted interior indices under Some(true) and empty leaf.
        let sp_spec = EfbSpec {
            max_conflict_rate: 0.0,
            sparse_threshold: 0.4,
            max_bundle_bins: DEFAULT_MAX_BUNDLE_BINS,
        };
        let sp_col0 = make_sparse_col(8, &meta, &[(1, 2), (5, 3)]);
        let sp_col1 = make_sparse_col(8, &meta, &[(2, 1), (6, 2)]);
        let sp_set =
            build_efb_bundles(8, &[sp_col0, sp_col1], &[meta, meta], sp_spec, &pool).unwrap();
        let sp_bundle = &sp_set.bundles[0];
        assert!(matches!(sp_bundle.column(), BundledColumn::SparseU8 { .. }));
        let (sp_start, sp_len, sp_lut) = sp_bundle.build_group_rel_slot_lut(&layout).unwrap();
        let mut sp_bins = vec![HistBin::zero(); sp_len];
        let mut sp_cnts = vec![0u32; sp_len];
        assert!(matches!(
            sp_bundle.build_histograms_indexed(
                &[0, 5, 3, 7],
                &grads[..4],
                Some(true),
                HistBin::zero(),
                sp_start,
                sp_lut.as_slice(),
                None,
                true,
                &mut sp_bins,
                &mut sp_cnts,
            ),
            Err(ArborError::InvalidData { .. })
        ));
        // Empty leaf zeros active slices cleanly.
        sp_bins.fill(HistBin {
            sum_grad: 5.0,
            sum_hess: 5.0,
        });
        sp_cnts.fill(7);
        sp_bundle
            .build_histograms_contiguous(
                4..4,
                &[],
                HistBin::zero(),
                sp_start,
                sp_lut.as_slice(),
                Some(&[true, false]),
                true,
                &mut sp_bins,
                &mut sp_cnts,
            )
            .unwrap();
        let fm0 = layout.feature_meta(0).unwrap();
        let fm1 = layout.feature_meta(1).unwrap();
        for b in 0..usize::from(fm0.num_bins) {
            assert_eq!(sp_bins[fm0.slot_offset - sp_start + b], HistBin::zero());
            assert_eq!(sp_cnts[fm0.slot_offset - sp_start + b], 0);
        }
        for b in 0..usize::from(fm1.num_bins) {
            assert_eq!(
                sp_bins[fm1.slot_offset - sp_start + b],
                HistBin {
                    sum_grad: 5.0,
                    sum_hess: 5.0
                }
            );
            assert_eq!(sp_cnts[fm1.slot_offset - sp_start + b], 7);
        }

        // Degenerate nnz == 0 sparse column packs cleanly alongside another sparse column.
        let m_empty = make_meta(4, 0, 2, false, 1.0);
        let c_empty = make_sparse_col(8, &m_empty, &[]);
        let c_active = make_sparse_col(8, &meta, &[(3, 1)]);
        let set_zero_nnz =
            build_efb_bundles(8, &[c_empty, c_active], &[m_empty, meta], sp_spec, &pool).unwrap();
        assert_eq!(set_zero_nnz.bundles.len(), 1);
        for r in 0..8 {
            assert_eq!(set_zero_nnz.bundles[0].bin_at_sub(r, 0).unwrap(), 2);
        }
    }

    #[cfg(not(miri))]
    #[test]
    fn high_feature_count_over_2048_and_max_search_bundles_cap() {
        let pool = ThreadPool::new(2).unwrap();
        let n_rows = 64;
        let meta = make_meta(2, 0, 0, false, 63.0 / 64.0);
        let spec = EfbSpec {
            max_conflict_rate: 0.0,
            sparse_threshold: 0.7,
            max_bundle_bins: DEFAULT_MAX_BUNDLE_BINS,
        };

        // 1. F_cand = 2_060 > SKETCH_DEGREE_MAX_CANDIDATES (2_048): exercises (nnz DESC, feat ASC).
        let n_feats = SKETCH_DEGREE_MAX_CANDIDATES + 12;
        let mut cols = Vec::with_capacity(n_feats);
        let mut metas = Vec::with_capacity(n_feats);
        for f in 0..n_feats {
            cols.push(make_sparse_col(n_rows, &meta, &[((f % n_rows) as u32, 1)]));
            metas.push(meta);
        }
        let set = build_efb_bundles(n_rows, &cols, &metas, spec, &pool).unwrap();
        // Each bundle packs 64 disjoint single-row features => ceil(2060 / 64) = 33 bundles.
        assert_eq!(set.bundles.len(), n_feats.div_ceil(n_rows));
        assert!(set.feature_to_bundle.iter().all(Option::is_some));

        // 2. 135 mutually conflicting features (> MAX_SEARCH_BUNDLES = 128) stay unbundled cleanly.
        let n_conflict = MAX_SEARCH_BUNDLES + 7;
        let conflict_cols: Vec<FeatureColumn> = (0..n_conflict)
            .map(|_| make_sparse_col(n_rows, &meta, &[(0, 1)]))
            .collect();
        let conflict_metas = vec![meta; n_conflict];
        let set_c =
            build_efb_bundles(n_rows, &conflict_cols, &conflict_metas, spec, &pool).unwrap();
        assert!(set_c.bundles.is_empty());
        assert!(set_c.feature_to_bundle.iter().all(Option::is_none));

        // 3. F1-1B regression (singleton-poisoning immunity): 135 high-degree conflicting hubs
        //    (occupying rows 0..8, sorted first) + 16 one-hot columns (2 mutually exclusive blocks
        //    of 8 cols on rows {c, 16+c} and {c, 24+c}) MUST still produce 2 bundles of 8 cols!
        let hub_meta = make_meta(2, 0, 0, false, 56.0 / 64.0);
        let onehot_meta = make_meta(2, 0, 0, false, 62.0 / 64.0);
        let hub_entries: Vec<(u32, u16)> = (0..8u32).map(|r| (r, 1)).collect();
        let mut poison_cols = Vec::with_capacity(n_conflict + 16);
        let mut poison_metas = Vec::with_capacity(n_conflict + 16);
        for _ in 0..n_conflict {
            poison_cols.push(make_sparse_col(n_rows, &hub_meta, &hub_entries));
            poison_metas.push(hub_meta);
        }
        for c in 0..8u32 {
            poison_cols.push(make_sparse_col(
                n_rows,
                &onehot_meta,
                &[(c, 1), (16 + c, 1)],
            ));
            poison_metas.push(onehot_meta);
        }
        for c in 0..8u32 {
            poison_cols.push(make_sparse_col(
                n_rows,
                &onehot_meta,
                &[(c, 1), (24 + c, 1)],
            ));
            poison_metas.push(onehot_meta);
        }
        let set_poison =
            build_efb_bundles(n_rows, &poison_cols, &poison_metas, spec, &pool).unwrap();
        assert_eq!(set_poison.bundles.len(), 2);
        for bundle in &set_poison.bundles {
            assert_eq!(bundle.sub_features().len(), 8);
            assert_eq!(bundle.conflict_count(), 0);
        }
        assert!(
            set_poison.feature_to_bundle[..n_conflict]
                .iter()
                .all(Option::is_none),
            "conflicting hubs must remain unbundled singletons"
        );
        assert!(
            set_poison.feature_to_bundle[n_conflict..]
                .iter()
                .all(Option::is_some),
            "all 16 one-hot columns must bundle cleanly without singleton poisoning"
        );

        // 4. F1-1B regression (> 128 output bundles): 150 disjoint 2-feature blocks (300 cols,
        //    num_bins = 129, max_bundle_bins = 257 => at most 2 cols/bundle) MUST produce 150 bundles!
        let n_blocks = 150usize;
        let n_block_rows = n_blocks * 2;
        let block_meta = make_meta(
            129,
            0,
            0,
            false,
            (n_block_rows - 1) as f64 / n_block_rows as f64,
        );
        let mut block_cols = Vec::with_capacity(n_blocks * 2);
        let mut block_metas = Vec::with_capacity(n_blocks * 2);
        for f in 0..(n_blocks * 2) {
            block_cols.push(make_sparse_col(n_block_rows, &block_meta, &[(f as u32, 1)]));
            block_metas.push(block_meta);
        }
        let set_150 = build_efb_bundles(
            n_block_rows,
            &block_cols,
            &block_metas,
            EfbSpec {
                max_conflict_rate: 0.0,
                sparse_threshold: 0.7,
                max_bundle_bins: 257,
            },
            &pool,
        )
        .unwrap();
        assert_eq!(set_150.bundles.len(), n_blocks);
        assert!(set_150.feature_to_bundle.iter().all(Option::is_some));
        for bundle in &set_150.bundles {
            assert_eq!(bundle.sub_features().len(), 2);
            assert_eq!(bundle.total_bins(), 257);
            assert_eq!(bundle.conflict_count(), 0);
        }
    }

    // Real WideSparseEfb synthetic workload compression & 1T == 4T verification (skipped under Miri).
    #[cfg(not(miri))]
    #[test]
    fn wide_sparse_efb_synthetic_workload_compression_and_1t_4t_parity() {
        use crate::config::DeterminismConfig;
        use crate::dataset::{QuantizedDataset, RowMajorView};
        use crate::synthetic::{SyntheticDataset, SyntheticSpec, WorkloadKind, WorkloadScale};

        let spec =
            SyntheticSpec::for_workload(WorkloadKind::WideSparseEfb, WorkloadScale::Smoke, 42);
        let synth = SyntheticDataset::generate(&spec).unwrap();
        let view = RowMajorView::try_new(&synth.features, synth.n_rows, synth.n_cols).unwrap();
        let binning = BinningConfig {
            max_bin: 255,
            min_data_in_bin: 3,
            subsample_for_bin: synth.n_rows,
            enable_efb: true,
            max_efb_conflict_rate: 1e-4,
            sparse_threshold: 0.7,
        };
        let det = DeterminismConfig {
            seed: 42,
            deterministic: true,
            ..DeterminismConfig::default()
        };
        let pool1 = ThreadPool::new(1).unwrap();
        let pool4 = ThreadPool::new(4).unwrap();

        let unbundled_binning = BinningConfig {
            enable_efb: false,
            ..binning
        };
        let (qds, _) = QuantizedDataset::from_row_major_f32(
            view,
            &synth.feature_kinds,
            &unbundled_binning,
            &det,
            &pool4,
        )
        .unwrap();

        let efb_spec = EfbSpec::from_binning_config(&binning).unwrap();
        let set_1t = build_efb_bundles(
            qds.n_rows(),
            qds.columns(),
            qds.column_metas(),
            efb_spec,
            &pool1,
        )
        .unwrap();
        let set_4t = build_efb_bundles(
            qds.n_rows(),
            qds.columns(),
            qds.column_metas(),
            efb_spec,
            &pool4,
        )
        .unwrap();
        assert_eq!(set_1t, set_4t);

        let bundled_feature_count = set_1t
            .feature_to_bundle
            .iter()
            .filter(|x| x.is_some())
            .count();
        assert!(
            bundled_feature_count >= synth.n_cols / 2,
            "expected >=50% features bundled on WideSparseEfb, got {bundled_feature_count}/{}",
            synth.n_cols
        );
        assert!(
            set_1t.bundles.len() * 4 <= bundled_feature_count,
            "expected >=4x feature compression factor in bundles: {} features -> {} bundles",
            bundled_feature_count,
            set_1t.bundles.len()
        );
    }

    #[test]
    fn as_partition_column_for_sub_matches_unbundled_data_partition_across_all_variants() {
        use crate::arena::DoubleIndexBuf;
        use crate::config::DeterminismConfig;
        use crate::partition::{
            DataPartition, NodeRange, PartitionBackend, SplitDecision, SplitKind,
        };

        let n_rows = 64usize;
        let pool = ThreadPool::new(2).unwrap();
        let det = DeterminismConfig {
            seed: 7,
            deterministic: true,
            deterministic_row_block_size: 32,
        };

        // Construct 4 disjoint pairs covering all 4 BundledColumn layouts:
        // (sparse_threshold, num_bins, dense_fill) -> DenseU8, SparseU8, DenseU16, SparseU16.
        let cases: [(&str, f64, u16, bool); 4] = [
            ("DenseU8", 0.7, 10, true),
            ("SparseU8", 0.7, 10, false),
            ("DenseU16", 0.7, 180, true),
            ("SparseU16", 0.7, 180, false),
        ];

        for (label, sparse_threshold, num_bins, dense_bundle) in cases {
            let mfb0 = 0u16;
            let mfb1 = num_bins / 2;
            let meta0 = make_meta(num_bins, mfb0, mfb0, true, 0.85);
            let meta1 = make_meta(num_bins, mfb1, mfb1, true, 0.85);

            let mut e0 = Vec::new();
            let mut e1 = Vec::new();
            for r in 0..n_rows {
                let keep = if dense_bundle { r % 5 != 0 } else { r % 6 == 0 };
                if !keep {
                    continue;
                }
                if r % 2 == 0 {
                    let b = ((r / 2) as u16) % (num_bins - 1) + 1;
                    e0.push((r as u32, b));
                } else {
                    let raw = ((r / 2) as u16) % (num_bins - 1);
                    let b = raw + u16::from(raw >= mfb1);
                    e1.push((r as u32, b));
                }
            }
            let cols = vec![
                make_sparse_col(n_rows, &meta0, &e0),
                make_sparse_col(n_rows, &meta1, &e1),
            ];
            let metas = vec![meta0, meta1];
            let spec = EfbSpec {
                max_conflict_rate: 0.0,
                sparse_threshold,
                max_bundle_bins: DEFAULT_MAX_BUNDLE_BINS,
            };
            let set = build_efb_bundles(n_rows, &cols, &metas, spec, &pool).unwrap();
            assert_eq!(set.bundles.len(), 1, "{label}: expected 1 bundle");
            let bundle = &set.bundles[0];

            match (dense_bundle, num_bins > 128) {
                (true, false) => assert!(matches!(bundle.column(), BundledColumn::DenseU8 { .. })),
                (false, false) => {
                    assert!(matches!(bundle.column(), BundledColumn::SparseU8 { .. }))
                }
                (true, true) => assert!(matches!(bundle.column(), BundledColumn::DenseU16 { .. })),
                (false, true) => {
                    assert!(matches!(bundle.column(), BundledColumn::SparseU16 { .. }))
                }
            }

            // OOB sub_idx must return InvalidData.
            assert!(matches!(
                bundle.as_partition_column_for_sub(2),
                Err(ArborError::InvalidData { .. })
            ));

            for sub_idx in 0..2 {
                let bundled_pc = bundle.as_partition_column_for_sub(sub_idx).unwrap();
                let raw_pc = cols[sub_idx]
                    .as_partition_column_with_bins(metas[sub_idx].num_bins)
                    .unwrap();
                assert_eq!(bundled_pc.num_rows(), n_rows);
                assert_eq!(bundled_pc.num_bins(), metas[sub_idx].num_bins);

                for default_left in [false, true] {
                    let dec = SplitDecision {
                        kind: SplitKind::Numerical {
                            threshold: metas[sub_idx].num_bins / 3,
                        },
                        missing_bin: metas[sub_idx].missing_bin,
                        default_left,
                    };
                    for backend in [PartitionBackend::Scalar, PartitionBackend::Auto] {
                        let mut part_b = DataPartition::try_new(n_rows, 2)
                            .unwrap()
                            .with_backend(backend);
                        let mut part_r = DataPartition::try_new(n_rows, 2)
                            .unwrap()
                            .with_backend(backend);
                        let mut idx_b = DoubleIndexBuf::try_new(n_rows).unwrap();
                        let mut idx_r = DoubleIndexBuf::try_new(n_rows).unwrap();
                        let range = NodeRange::new(0, n_rows);
                        let (lb, rb) = part_b
                            .split(&mut idx_b, range, bundled_pc, dec, &det, &pool)
                            .unwrap();
                        let (lr, rr) = part_r
                            .split(&mut idx_r, range, raw_pc, dec, &det, &pool)
                            .unwrap();
                        assert_eq!(lb, lr, "{label} sub={sub_idx} backend={backend:?}");
                        assert_eq!(rb, rr, "{label} sub={sub_idx} backend={backend:?}");
                        assert_eq!(
                            idx_b.active(),
                            idx_r.active(),
                            "{label} sub={sub_idx} backend={backend:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn m6_t15_efb_dense_profitability_guard_and_avx2_dense_bundle_parity() {
        use crate::kernels::histogram::{
            build_column_histogram_det_block_contiguous, build_column_histogram_det_block_indexed,
        };

        let pool1 = ThreadPool::new(1).unwrap();
        let pool2 = ThreadPool::new(2).unwrap();

        let assert_hist_bit_eq = |a: &[HistBin], b: &[HistBin], label: &str| {
            assert_eq!(a.len(), b.len(), "{label}: hist len mismatch");
            for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
                assert_eq!(
                    x.sum_grad.to_bits(),
                    y.sum_grad.to_bits(),
                    "{label}: sum_grad bits differ at bin {i}: {} vs {}",
                    x.sum_grad,
                    y.sum_grad
                );
                assert_eq!(
                    x.sum_hess.to_bits(),
                    y.sum_hess.to_bits(),
                    "{label}: sum_hess bits differ at bin {i}: {} vs {}",
                    x.sum_hess,
                    y.sum_hess
                );
            }
        };

        // -----------------------------------------------------------------------------------------
        // Part A1: Blocked unprofitable DenseU16 bloat (`36%` combined density, `18` disjoint cols
        // of `255` bins, `2%` density each, default `sparse_threshold = 0.70`).
        // `dense_bytes = 2*N > 0.8 * (5 * 0.36 * N) = 1.44*N` => guard MUST prevent `DenseU16`!
        // -----------------------------------------------------------------------------------------
        let n_rows_a1 = if cfg!(miri) { 100usize } else { 1000usize };
        let n_cols_a1 = 18usize;
        let per_col_a1 = n_rows_a1 / 50; // 2% each => 36% combined
        let mut cols_a1 = Vec::with_capacity(n_cols_a1);
        let mut metas_a1 = Vec::with_capacity(n_cols_a1);
        for c in 0..n_cols_a1 {
            let meta = make_meta(255, 0, 0, true, 0.98);
            let entries: Vec<(u32, u16)> = (0..per_col_a1)
                .map(|k| {
                    (
                        (c * per_col_a1 + k) as u32,
                        ((k * 7 + c + 1) % 254 + 1) as u16,
                    )
                })
                .collect();
            cols_a1.push(make_sparse_col(n_rows_a1, &meta, &entries));
            metas_a1.push(meta);
        }
        let spec_a1 = EfbSpec {
            max_conflict_rate: 0.0,
            sparse_threshold: 0.70,
            max_bundle_bins: DEFAULT_MAX_BUNDLE_BINS,
        };
        let set_a1_1t = build_efb_bundles(n_rows_a1, &cols_a1, &metas_a1, spec_a1, &pool1).unwrap();
        let set_a1_2t = build_efb_bundles(n_rows_a1, &cols_a1, &metas_a1, spec_a1, &pool2).unwrap();
        assert_eq!(set_a1_1t, set_a1_2t, "A1 1T == 2T determinism");
        assert!(
            !set_a1_1t.bundles.is_empty(),
            "A1 should still emit stay-sparse bundles"
        );
        for (bi, b) in set_a1_1t.bundles.iter().enumerate() {
            assert!(
                b.column().is_sparse(),
                "A1 bundle {bi} must stay sparse instead of bloating into unprofitable DenseU16 (total_bins={})",
                b.total_bins()
            );
            assert!(
                b.storage_bytes() <= 2 * n_rows_a1,
                "A1 stay-sparse bundle {bi} bytes ({}) must not exceed DenseU16 ({})",
                b.storage_bytes(),
                2 * n_rows_a1
            );
        }

        // -----------------------------------------------------------------------------------------
        // Part A2: Blocked unprofitable DenseU8 bloat (`10%` combined density, `10` disjoint cols
        // of `16` bins, `1%` density each, high `sparse_threshold = 0.95`).
        // `dense_bytes = 1.0*N > 0.8 * (5 * 0.10 * N) = 0.40*N` => guard MUST keep `SparseU8`!
        // -----------------------------------------------------------------------------------------
        let n_rows_a2 = if cfg!(miri) { 100usize } else { 1000usize };
        let n_cols_a2 = 10usize;
        let per_col_a2 = n_rows_a2 / 100; // 1% each => 10% combined
        let mut cols_a2 = Vec::with_capacity(n_cols_a2);
        let mut metas_a2 = Vec::with_capacity(n_cols_a2);
        let mut unbundled_bytes_a2 = 0usize;
        for c in 0..n_cols_a2 {
            let meta = make_meta(16, 0, 0, true, 0.99);
            let entries: Vec<(u32, u16)> = (0..per_col_a2)
                .map(|k| ((c * per_col_a2 + k) as u32, ((k + c) % 15 + 1) as u16))
                .collect();
            unbundled_bytes_a2 += entries.len() * 5;
            cols_a2.push(make_sparse_col(n_rows_a2, &meta, &entries));
            metas_a2.push(meta);
        }
        let spec_a2 = EfbSpec {
            max_conflict_rate: 0.0,
            sparse_threshold: 0.95,
            max_bundle_bins: DEFAULT_MAX_BUNDLE_BINS,
        };
        let set_a2 = build_efb_bundles(n_rows_a2, &cols_a2, &metas_a2, spec_a2, &pool1).unwrap();
        assert_eq!(set_a2.bundles.len(), 1);
        assert!(
            matches!(set_a2.bundles[0].column(), BundledColumn::SparseU8 { .. }),
            "A2 10%-dense <=256-bin bundle must stay SparseU8 instead of bloating to DenseU8"
        );
        assert!(
            set_a2.bundles[0].storage_bytes() <= unbundled_bytes_a2,
            "A2 SparseU8 bytes ({}) must be <= unbundled bytes ({unbundled_bytes_a2})",
            set_a2.bundles[0].storage_bytes()
        );

        // -----------------------------------------------------------------------------------------
        // Part A3 + Part B: Profitable DenseU8 (`total_bins <= 256`) and DenseU16 (`total_bins >
        // 256`) bundles: verify `storage_bytes < unbundled_bytes`, `0`-ULP `Scalar == Avx2` (both
        // `deterministic_1buf = false` and `true`, contiguous + indexed + partial active flags +
        // tails + 4-buffer threshold), and `0`-ULP `Unbundled == Lossless EFB`!
        // -----------------------------------------------------------------------------------------
        let n_rows_dense = if cfg!(miri) { 64usize } else { 640usize };
        let dense_cases: [(&str, usize, u16, bool); 2] = [
            // 6 cols * 15 non-mfb = 91 bins (DenseU8), 75% combined density:
            // unbundled = 5 * 0.75 * N = 3.75*N, dense = 1.0*N (<= 0.8 * 3.75*N);
            // also `n_rows_dense (160/640) >= 4 * 91`? For non-miri 640 >= 364 triggers 4-buf!
            ("DenseU8", 6, 16, false),
            // 16 cols * 31 non-mfb = 497 bins (DenseU16), 80% combined density:
            // unbundled = 5 * 0.80 * N = 4.0*N, dense = 2.0*N (<= 0.8 * 4.0*N = 3.2*N).
            ("DenseU16", 16, 32, true),
        ];

        for (label, n_cols, num_bins, expect_u16) in dense_cases {
            let mut cols = Vec::with_capacity(n_cols);
            let mut metas = Vec::with_capacity(n_cols);
            let mut entries_per_col: Vec<Vec<(u32, u16)>> = vec![Vec::new(); n_cols];
            let mut unbundled_bytes = 0usize;
            for r in 0..n_rows_dense {
                if r % 5 == 4 {
                    continue; // 80% combined density -> 20% empty rows (`eb == 0`)
                }
                let c = r % n_cols;
                let mfb = (c as u16) % num_bins;
                let raw = ((r / n_cols + c * 3) as u16) % (num_bins - 1);
                let b = raw + u16::from(raw >= mfb);
                entries_per_col[c].push((r as u32, b));
                unbundled_bytes += 5;
            }
            for (c, entries) in entries_per_col.iter().enumerate() {
                let mfb = (c as u16) % num_bins;
                let meta = make_meta(num_bins, mfb, mfb, true, 0.90);
                cols.push(make_sparse_col(n_rows_dense, &meta, entries));
                metas.push(meta);
            }
            let spec = EfbSpec {
                max_conflict_rate: 0.0,
                sparse_threshold: 0.70,
                max_bundle_bins: DEFAULT_MAX_BUNDLE_BINS,
            };
            let set = build_efb_bundles(n_rows_dense, &cols, &metas, spec, &pool1).unwrap();
            assert_eq!(
                set.bundles.len(),
                1,
                "{label}: expected 1 profitable dense bundle"
            );
            let bundle = &set.bundles[0];
            if expect_u16 {
                assert!(matches!(bundle.column(), BundledColumn::DenseU16 { .. }));
            } else {
                assert!(matches!(bundle.column(), BundledColumn::DenseU8 { .. }));
            }
            assert!(
                bundle.storage_bytes() < unbundled_bytes,
                "{label}: profitable dense bytes ({}) must be < unbundled ({unbundled_bytes})",
                bundle.storage_bytes()
            );

            let layout = LeafHistLayout::from_metas(&metas).unwrap();
            let (group_start, group_len, lut) = bundle.build_group_rel_slot_lut(&layout).unwrap();

            // Extreme + alternating GradHess values.
            let grads: Vec<GradHess> = (0..n_rows_dense)
                .map(|r| {
                    let sign = if r % 2 == 0 { 1.0f32 } else { -1.0f32 };
                    let g = match r % 11 {
                        0 => 0.0f32,
                        1 => -0.0f32,
                        2 => sign * 1e-38f32,
                        3 => sign * 1e6f32,
                        _ => sign * (((r * 37 + 13) % 997) as f32) * 0.0125f32,
                    };
                    let h = (((r * 19 + 5) % 113) as f32) * 0.025f32 + 1e-4f32;
                    GradHess::new(g, h)
                })
                .collect();

            let mut backends = vec![KernelBackend::Auto];
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") {
                backends.push(KernelBackend::Avx2);
            }

            let sentinel_bin = HistBin {
                sum_grad: -777.5,
                sum_hess: 888.25,
            };
            let partial_flags: Vec<bool> = (0..n_cols).map(|i| i % 2 == 0).collect();

            let test_lens: &[usize] = if cfg!(miri) {
                &[0, 3, 15, n_rows_dense]
            } else {
                &[0, 1, 3, 4, 7, 15, 31, n_rows_dense]
            };

            for &len in test_lens {
                let range = 0..len;
                let sub_grads = &grads[range.clone()];
                let mut leaf_total = HistBin::zero();
                for &gh in sub_grads {
                    leaf_total.accumulate(gh);
                }

                // Contiguous parity across deterministic_1buf in {false, true} and full/partial flags.
                for det_1buf in [false, true] {
                    for active_flags in [None, Some(partial_flags.as_slice())] {
                        let mut ref_bins = vec![sentinel_bin; group_len];
                        let mut ref_counts = vec![0xDEAD_BEEFu32; group_len];
                        bundle
                            .build_histograms_contiguous_with_backend(
                                range.clone(),
                                sub_grads,
                                leaf_total,
                                group_start,
                                &lut,
                                active_flags,
                                det_1buf,
                                &mut ref_bins,
                                &mut ref_counts,
                                KernelBackend::Scalar,
                            )
                            .unwrap();

                        for &bk in &backends {
                            let mut got_bins = vec![sentinel_bin; group_len];
                            let mut got_counts = vec![0xDEAD_BEEFu32; group_len];
                            bundle
                                .build_histograms_contiguous_with_backend(
                                    range.clone(),
                                    sub_grads,
                                    leaf_total,
                                    group_start,
                                    &lut,
                                    active_flags,
                                    det_1buf,
                                    &mut got_bins,
                                    &mut got_counts,
                                    bk,
                                )
                                .unwrap();
                            assert_hist_bit_eq(
                                &ref_bins,
                                &got_bins,
                                &format!("{label} contig len={len} det={det_1buf} bk={bk:?}"),
                            );
                            assert_eq!(ref_counts, got_counts);
                        }

                        // Verify 0-ULP Unbundled == Lossless EFB when det_1buf=true & full flags.
                        if det_1buf && active_flags.is_none() {
                            for (sub_idx, sub) in bundle.sub_features().iter().enumerate() {
                                let feat = sub.feature as usize;
                                let nb = usize::from(sub.num_bins);
                                let rel_off = layout.features()[feat].slot_offset - group_start;
                                let mut col_h = vec![HistBin::zero(); nb];
                                let mut col_c = vec![0u32; nb];
                                build_column_histogram_det_block_contiguous(
                                    &cols[feat],
                                    &metas[feat],
                                    range.clone(),
                                    sub_grads,
                                    leaf_total,
                                    &mut col_h,
                                    &mut col_c,
                                )
                                .unwrap();
                                assert_hist_bit_eq(
                                    &col_h,
                                    &ref_bins[rel_off..rel_off + nb],
                                    &format!(
                                        "{label} unbundled==efb contig len={len} sub={sub_idx}"
                                    ),
                                );
                                assert_eq!(&col_c[..], &ref_counts[rel_off..rel_off + nb]);
                            }
                        }
                    }
                }

                // Indexed parity (unsorted + duplicate bagged rows).
                let indices: Vec<u32> = (0..len)
                    .map(|k| ((k * 17 + (k / 5) * 3) % n_rows_dense) as u32)
                    .collect();
                let ord_grads: Vec<GradHess> = indices.iter().map(|&r| grads[r as usize]).collect();
                let mut idx_total = HistBin::zero();
                for &gh in &ord_grads {
                    idx_total.accumulate(gh);
                }

                for det_1buf in [false, true] {
                    for active_flags in [None, Some(partial_flags.as_slice())] {
                        let mut ref_bins = vec![sentinel_bin; group_len];
                        let mut ref_counts = vec![0xDEAD_BEEFu32; group_len];
                        bundle
                            .build_histograms_indexed_with_backend(
                                &indices,
                                &ord_grads,
                                Some(false),
                                idx_total,
                                group_start,
                                &lut,
                                active_flags,
                                det_1buf,
                                &mut ref_bins,
                                &mut ref_counts,
                                KernelBackend::Scalar,
                            )
                            .unwrap();

                        for &bk in &backends {
                            let mut got_bins = vec![sentinel_bin; group_len];
                            let mut got_counts = vec![0xDEAD_BEEFu32; group_len];
                            bundle
                                .build_histograms_indexed_with_backend(
                                    &indices,
                                    &ord_grads,
                                    Some(false),
                                    idx_total,
                                    group_start,
                                    &lut,
                                    active_flags,
                                    det_1buf,
                                    &mut got_bins,
                                    &mut got_counts,
                                    bk,
                                )
                                .unwrap();
                            assert_hist_bit_eq(
                                &ref_bins,
                                &got_bins,
                                &format!("{label} indexed len={len} det={det_1buf} bk={bk:?}"),
                            );
                            assert_eq!(ref_counts, got_counts);
                        }

                        if det_1buf && active_flags.is_none() {
                            for (sub_idx, sub) in bundle.sub_features().iter().enumerate() {
                                let feat = sub.feature as usize;
                                let nb = usize::from(sub.num_bins);
                                let rel_off = layout.features()[feat].slot_offset - group_start;
                                let mut col_h = vec![HistBin::zero(); nb];
                                let mut col_c = vec![0u32; nb];
                                build_column_histogram_det_block_indexed(
                                    &cols[feat],
                                    &metas[feat],
                                    &indices,
                                    &ord_grads,
                                    Some(false),
                                    idx_total,
                                    &mut col_h,
                                    &mut col_c,
                                )
                                .unwrap();
                                assert_hist_bit_eq(
                                    &col_h,
                                    &ref_bins[rel_off..rel_off + nb],
                                    &format!("{label} unbundled==efb idx len={len} sub={sub_idx}"),
                                );
                                assert_eq!(&col_c[..], &ref_counts[rel_off..rel_off + nb]);
                            }
                        }
                    }
                }
            }
        }

        // -----------------------------------------------------------------------------------------
        // Part C: Multi-block deterministic sparse bundle helpers (`build_histograms_det_multi_block_*`)
        // across SparseU8, SparseU16, DenseU8, DenseU16 (including empty leaf, empty blocks,
        // touched-bin blocks, touched-cap overflow, duplicate bagged rows straddling block
        // boundaries, unsorted indices, partial active_sub_flags, and 2^30 cancellation).
        // -----------------------------------------------------------------------------------------
        let n_rows_c = if cfg!(miri) { 120usize } else { 320usize };
        let mb_cases: [(&str, usize, u16, bool); 4] = [
            ("SparseU8", 4, 20, false),
            ("SparseU16", 6, 80, false),
            ("DenseU8", 4, 16, true),
            ("DenseU16", 12, 32, true),
        ];

        for (label, n_cols, num_bins, dense_bundle) in mb_cases {
            let mut cols = Vec::with_capacity(n_cols);
            let mut metas = Vec::with_capacity(n_cols);
            let mut entries_per_col: Vec<Vec<(u32, u16)>> = vec![Vec::new(); n_cols];
            for r in 0..n_rows_c {
                // For sparse cases leave `[0..20)` and `[40..60)` empty to exercise whole-leaf
                // empty and middle empty blocks; for dense cases keep ~82% density so both
                // `DenseU8` and `DenseU16` pass the profitability guard under default threshold.
                if !dense_bundle && (r < 20 || (40..60).contains(&r)) {
                    continue;
                }
                if dense_bundle && r < 10 {
                    continue;
                }
                let keep = if dense_bundle {
                    r % 10 != 0
                } else {
                    let burst_end = if cfg!(miri) { 100 } else { 115 };
                    r % 7 == 0 || (80..burst_end).contains(&r)
                };
                if !keep {
                    continue;
                }
                let c = r % n_cols;
                let mfb = (c as u16) % num_bins;
                let raw = ((r * 3 + c) as u16) % (num_bins - 1);
                let b = raw + u16::from(raw >= mfb);
                entries_per_col[c].push((r as u32, b));
            }
            for (c, entries) in entries_per_col.iter().enumerate() {
                let mfb = (c as u16) % num_bins;
                let meta = make_meta(num_bins, mfb, mfb, true, 0.90);
                cols.push(make_sparse_col(n_rows_c, &meta, entries));
                metas.push(meta);
            }
            let spec = EfbSpec {
                max_conflict_rate: 0.0,
                sparse_threshold: 0.70,
                max_bundle_bins: DEFAULT_MAX_BUNDLE_BINS,
            };
            let set = build_efb_bundles(n_rows_c, &cols, &metas, spec, &pool1).unwrap();
            assert_eq!(set.bundles.len(), 1, "Part C {label}: expected 1 bundle");
            let bundle = &set.bundles[0];
            assert_eq!(bundle.sub_features().len(), n_cols);
            match label {
                "SparseU8" => assert!(matches!(bundle.column(), BundledColumn::SparseU8 { .. })),
                "SparseU16" => assert!(matches!(bundle.column(), BundledColumn::SparseU16 { .. })),
                "DenseU8" => assert!(matches!(bundle.column(), BundledColumn::DenseU8 { .. })),
                "DenseU16" => assert!(matches!(bundle.column(), BundledColumn::DenseU16 { .. })),
                _ => unreachable!(),
            }

            let layout = LeafHistLayout::from_metas(&metas).unwrap();
            let (group_start, group_len, lut) = bundle.build_group_rel_slot_lut(&layout).unwrap();
            let partial_flags: Vec<bool> = (0..bundle.sub_features().len())
                .map(|i| i % 2 == 0)
                .collect();

            // Include a 2^30 cancellation spike around rows 80..95.
            let grads: Vec<GradHess> = (0..n_rows_c)
                .map(|r| {
                    let g = if r == 84 {
                        1.0e9f32
                    } else if r == 85 {
                        -1.0e9f32
                    } else {
                        ((r as f32) * 0.37 - 11.5) * if r % 2 == 0 { 1.0 } else { -1.0 }
                    };
                    let h = ((r % 17) as f32) * 0.05 + 0.01;
                    GradHess::new(g, h)
                })
                .collect();

            let b_row = 13usize;

            // Error checks: b_row == 0 and wrong block_totals.len().
            let mut tmp_h = vec![HistBin::zero(); group_len];
            let mut tmp_c = vec![0u32; group_len];
            let mut out_h = vec![HistBin::zero(); group_len];
            let mut out_c = vec![0u32; group_len];
            assert!(
                bundle
                    .build_histograms_det_multi_block_contiguous(
                        0..10,
                        &grads[0..10],
                        &[],
                        0,
                        group_start,
                        &lut,
                        None,
                        &mut tmp_h,
                        &mut tmp_c,
                        &mut out_h,
                        &mut out_c,
                    )
                    .is_err()
            );
            assert!(
                bundle
                    .build_histograms_det_multi_block_indexed(
                        &[0, 1],
                        &grads[0..2],
                        Some(true),
                        &[],
                        b_row,
                        group_start,
                        &lut,
                        None,
                        &mut tmp_h,
                        &mut tmp_c,
                        &mut out_h,
                        &mut out_c,
                    )
                    .is_err()
            );

            // Contiguous multi-block parity across empty leaf, whole-leaf sparse empty, and full.
            for range in [0..0, 0..18, 0..n_rows_c] {
                let sub_grads = &grads[range.clone()];
                let n_blk = if sub_grads.is_empty() {
                    0
                } else {
                    sub_grads.len().div_ceil(b_row)
                };
                let block_totals: Vec<HistBin> = (0..n_blk)
                    .map(|b| {
                        let s = b * b_row;
                        let e = (s + b_row).min(sub_grads.len());
                        let mut tot = HistBin::zero();
                        for &gh in &sub_grads[s..e] {
                            tot.accumulate(gh);
                        }
                        tot
                    })
                    .collect();

                for active_flags in [None, Some(partial_flags.as_slice())] {
                    let sentinel = HistBin {
                        sum_grad: -123.5,
                        sum_hess: 456.25,
                    };
                    let mut ref_h = vec![sentinel; group_len];
                    let mut ref_c = vec![0xCAFE_BABEu32; group_len];
                    // Reference: prepare active slices to 0, then block-by-block build + merge.
                    for (si, sub) in bundle.sub_features().iter().enumerate() {
                        if active_flags.is_some_and(|f| !f[si]) {
                            continue;
                        }
                        let off = layout.features()[sub.feature as usize].slot_offset - group_start;
                        let nb = usize::from(sub.num_bins);
                        ref_h[off..off + nb].fill(HistBin::zero());
                        ref_c[off..off + nb].fill(0);
                    }
                    let mut ref_tmp_h = vec![HistBin::zero(); group_len];
                    let mut ref_tmp_c = vec![0u32; group_len];
                    for (b, &bt) in block_totals.iter().enumerate() {
                        let s = b * b_row;
                        let e = (s + b_row).min(sub_grads.len());
                        bundle
                            .build_histograms_contiguous_with_backend(
                                (range.start + s)..(range.start + e),
                                &sub_grads[s..e],
                                bt,
                                group_start,
                                &lut,
                                active_flags,
                                true,
                                &mut ref_tmp_h,
                                &mut ref_tmp_c,
                                KernelBackend::Scalar,
                            )
                            .unwrap();
                        for (si, sub) in bundle.sub_features().iter().enumerate() {
                            if active_flags.is_some_and(|f| !f[si]) {
                                continue;
                            }
                            let off =
                                layout.features()[sub.feature as usize].slot_offset - group_start;
                            let nb = usize::from(sub.num_bins);
                            merge_histograms(
                                &mut ref_h[off..off + nb],
                                &mut ref_c[off..off + nb],
                                &ref_tmp_h[off..off + nb],
                                &ref_tmp_c[off..off + nb],
                                KernelBackend::Scalar,
                            )
                            .unwrap();
                        }
                    }

                    let mut got_h = vec![sentinel; group_len];
                    let mut got_c = vec![0xCAFE_BABEu32; group_len];
                    let mut got_tmp_h = vec![sentinel; group_len];
                    let mut got_tmp_c = vec![999u32; group_len];
                    bundle
                        .build_histograms_det_multi_block_contiguous(
                            range.clone(),
                            sub_grads,
                            &block_totals,
                            b_row,
                            group_start,
                            &lut,
                            active_flags,
                            &mut got_tmp_h,
                            &mut got_tmp_c,
                            &mut got_h,
                            &mut got_c,
                        )
                        .unwrap();

                    assert_hist_bit_eq(
                        &ref_h,
                        &got_h,
                        &format!(
                            "Part C {label} contig {range:?} partial={}",
                            active_flags.is_some()
                        ),
                    );
                    assert_eq!(ref_c, got_c);
                }
            }

            // Indexed multi-block parity:
            // 1) sorted with duplicate bagged rows straddling block boundary `b_row = 13`
            // 2) whole-leaf sparse empty sorted (`0..18`)
            // 3) unsorted indices (`Some(false)` and `None`)
            let mut dup_sorted: Vec<u32> = Vec::new();
            for r in 0..n_rows_c {
                if r % 2 == 0 || r == 84 || r == 85 {
                    dup_sorted.push(r as u32);
                }
                // Force duplicates right at block boundaries `12, 13` and `25, 26`!
                #[allow(clippy::manual_is_multiple_of)]
                if dup_sorted.len() % b_row == 0 && !dup_sorted.is_empty() {
                    let last = dup_sorted[dup_sorted.len() - 1];
                    dup_sorted.push(last);
                    dup_sorted.push(last);
                }
            }
            let empty_sorted: Vec<u32> = (0..18u32).collect();
            let unsorted: Vec<u32> = (0..n_rows_c.min(90))
                .map(|k| ((k * 23 + 7) % n_rows_c) as u32)
                .collect();

            for (idx_label, idxs, known_sorted) in [
                ("dup_sorted", dup_sorted.as_slice(), Some(true)),
                ("empty_sorted", empty_sorted.as_slice(), Some(true)),
                ("unsorted_false", unsorted.as_slice(), Some(false)),
                ("unsorted_auto", unsorted.as_slice(), None),
            ] {
                let ord_grads: Vec<GradHess> = idxs.iter().map(|&r| grads[r as usize]).collect();
                let n_blk = idxs.len().div_ceil(b_row);
                let block_totals: Vec<HistBin> = (0..n_blk)
                    .map(|b| {
                        let s = b * b_row;
                        let e = (s + b_row).min(idxs.len());
                        let mut tot = HistBin::zero();
                        for &gh in &ord_grads[s..e] {
                            tot.accumulate(gh);
                        }
                        tot
                    })
                    .collect();

                for active_flags in [None, Some(partial_flags.as_slice())] {
                    let sentinel = HistBin {
                        sum_grad: -321.5,
                        sum_hess: 654.25,
                    };
                    let mut ref_h = vec![sentinel; group_len];
                    let mut ref_c = vec![0xBEEF_CAFEu32; group_len];
                    for (si, sub) in bundle.sub_features().iter().enumerate() {
                        if active_flags.is_some_and(|f| !f[si]) {
                            continue;
                        }
                        let off = layout.features()[sub.feature as usize].slot_offset - group_start;
                        let nb = usize::from(sub.num_bins);
                        ref_h[off..off + nb].fill(HistBin::zero());
                        ref_c[off..off + nb].fill(0);
                    }
                    let mut ref_tmp_h = vec![HistBin::zero(); group_len];
                    let mut ref_tmp_c = vec![0u32; group_len];
                    for (b, &bt) in block_totals.iter().enumerate() {
                        let s = b * b_row;
                        let e = (s + b_row).min(idxs.len());
                        bundle
                            .build_histograms_indexed_with_backend(
                                &idxs[s..e],
                                &ord_grads[s..e],
                                known_sorted,
                                bt,
                                group_start,
                                &lut,
                                active_flags,
                                true,
                                &mut ref_tmp_h,
                                &mut ref_tmp_c,
                                KernelBackend::Scalar,
                            )
                            .unwrap();
                        for (si, sub) in bundle.sub_features().iter().enumerate() {
                            if active_flags.is_some_and(|f| !f[si]) {
                                continue;
                            }
                            let off =
                                layout.features()[sub.feature as usize].slot_offset - group_start;
                            let nb = usize::from(sub.num_bins);
                            merge_histograms(
                                &mut ref_h[off..off + nb],
                                &mut ref_c[off..off + nb],
                                &ref_tmp_h[off..off + nb],
                                &ref_tmp_c[off..off + nb],
                                KernelBackend::Scalar,
                            )
                            .unwrap();
                        }
                    }

                    let mut got_h = vec![sentinel; group_len];
                    let mut got_c = vec![0xBEEF_CAFEu32; group_len];
                    let mut got_tmp_h = vec![sentinel; group_len];
                    let mut got_tmp_c = vec![777u32; group_len];
                    bundle
                        .build_histograms_det_multi_block_indexed(
                            idxs,
                            &ord_grads,
                            known_sorted,
                            &block_totals,
                            b_row,
                            group_start,
                            &lut,
                            active_flags,
                            &mut got_tmp_h,
                            &mut got_tmp_c,
                            &mut got_h,
                            &mut got_c,
                        )
                        .unwrap();

                    assert_hist_bit_eq(
                        &ref_h,
                        &got_h,
                        &format!(
                            "Part C {label} idx {idx_label} partial={}",
                            active_flags.is_some()
                        ),
                    );
                    assert_eq!(ref_c, got_c);
                }
            }
        }
    }

    #[test]
    fn efb_bundle_grad_hess_f64_matches_colwise_to_zero_ulp() {
        use crate::kernels::histogram::{
            build_column_histogram_det_block_contiguous_f64,
            build_column_histogram_det_block_indexed_f64,
        };
        use crate::types::FeatureKind;

        let n = 64usize;
        let pool = ThreadPool::new(2).unwrap();

        // Two strictly mutually exclusive sparse columns (lossless bundle).
        let mut r0 = AlignedVec::<u32, 64>::try_with_capacity(n).unwrap();
        let mut b0 = AlignedVec::<u8, 64>::try_with_capacity(n).unwrap();
        let mut r1 = AlignedVec::<u32, 64>::try_with_capacity(n).unwrap();
        let mut b1 = AlignedVec::<u8, 64>::try_with_capacity(n).unwrap();
        for r in 0..n {
            if r % 8 == 1 {
                r0.try_push(r as u32).unwrap();
                b0.try_push(((r / 8) % 3 + 1) as u8).unwrap();
            } else if r % 8 == 5 {
                r1.try_push(r as u32).unwrap();
                b1.try_push(((r / 8) % 2 + 1) as u8).unwrap();
            }
        }
        let cols = vec![
            FeatureColumn::SparseU8 {
                num_rows: n,
                row_indices: r0,
                bins: b0,
                most_freq_bin: 0,
            },
            FeatureColumn::SparseU8 {
                num_rows: n,
                row_indices: r1,
                bins: b1,
                most_freq_bin: 0,
            },
        ];
        let make_meta = |num_bins: u16, sparse_rate: f64| FeatureColumnMeta {
            kind: FeatureKind::Numerical,
            num_bins,
            default_bin: 0,
            most_freq_bin: 0,
            missing_bin: None,
            has_missing: false,
            is_trivial: num_bins == 1,
            sparse_rate,
        };
        let metas = vec![make_meta(4, 0.875), make_meta(3, 0.875)];
        let spec = EfbSpec {
            max_conflict_rate: 0.0,
            sparse_threshold: 0.5,
            max_bundle_bins: 255,
        };
        let efb_set = build_efb_bundles(n, &cols, &metas, spec, &pool).unwrap();
        assert_eq!(efb_set.bundles.len(), 1);
        let bundle = &efb_set.bundles[0];

        let layout = LeafHistLayout::from_metas(&metas).unwrap();
        let (group_start, group_len, lut) = bundle.build_group_rel_slot_lut(&layout).unwrap();

        let grads: Vec<GradHessF64> = (0..n)
            .map(|i| GradHessF64::new(1e-50 * ((i as f64) - 31.5), 1e12 + (i as f64) * 0.25))
            .collect();
        let mut total = HistBin::zero();
        for &g in &grads {
            total.accumulate_f64(g);
        }

        let mut efb_h = vec![HistBin::zero(); group_len];
        let mut efb_c = vec![0u32; group_len];
        bundle
            .build_histograms_contiguous_f64(
                0..n,
                &grads,
                total,
                group_start,
                lut.as_slice(),
                None,
                true,
                &mut efb_h,
                &mut efb_c,
            )
            .unwrap();

        for f in 0..2 {
            let fm = layout.feature_meta(f).unwrap();
            let nb = usize::from(metas[f].num_bins);
            let mut col_h = vec![HistBin::zero(); nb];
            let mut col_c = vec![0u32; nb];
            build_column_histogram_det_block_contiguous_f64(
                &cols[f],
                &metas[f],
                0..n,
                &grads,
                total,
                &mut col_h,
                &mut col_c,
            )
            .unwrap();
            let off = fm.slot_offset - group_start;
            assert_eq!(&efb_c[off..off + nb], col_c.as_slice());
            assert_hist_0ulp(&efb_h[off..off + nb], &col_h);
        }

        // Indexed + multi-block f64 parity.
        let idxs: Vec<u32> = (0..n as u32).step_by(2).collect();
        let ord_g: Vec<GradHessF64> = idxs.iter().map(|&r| grads[r as usize]).collect();
        let mut idx_total = HistBin::zero();
        for &g in &ord_g {
            idx_total.accumulate_f64(g);
        }
        let mut efb_ih = vec![HistBin::zero(); group_len];
        let mut efb_ic = vec![0u32; group_len];
        bundle
            .build_histograms_indexed_f64(
                &idxs,
                &ord_g,
                Some(true),
                idx_total,
                group_start,
                lut.as_slice(),
                None,
                true,
                &mut efb_ih,
                &mut efb_ic,
            )
            .unwrap();

        let mut mb_h = vec![HistBin::zero(); group_len];
        let mut mb_c = vec![0u32; group_len];
        let mut tmp_h = vec![HistBin::zero(); group_len];
        let mut tmp_c = vec![0u32; group_len];
        bundle
            .build_histograms_det_multi_block_indexed_f64(
                &idxs,
                &ord_g,
                Some(true),
                &[idx_total],
                idxs.len(),
                group_start,
                lut.as_slice(),
                None,
                &mut tmp_h,
                &mut tmp_c,
                &mut mb_h,
                &mut mb_c,
            )
            .unwrap();
        assert_eq!(efb_ic, mb_c);
        assert_hist_0ulp(&efb_ih, &mb_h);

        for f in 0..2 {
            let fm = layout.feature_meta(f).unwrap();
            let nb = usize::from(metas[f].num_bins);
            let mut col_h = vec![HistBin::zero(); nb];
            let mut col_c = vec![0u32; nb];
            build_column_histogram_det_block_indexed_f64(
                &cols[f],
                &metas[f],
                &idxs,
                &ord_g,
                Some(true),
                idx_total,
                &mut col_h,
                &mut col_c,
            )
            .unwrap();
            let off = fm.slot_offset - group_start;
            assert_eq!(&efb_ic[off..off + nb], col_c.as_slice());
            assert_hist_0ulp(&efb_ih[off..off + nb], &col_h);
        }
    }
}
