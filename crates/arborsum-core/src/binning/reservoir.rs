//! Deterministic, adaptive sparse-safe Algorithm R reservoir sampler for quantile binning.

#![deny(unsafe_code)]

use std::collections::BTreeSet;
use std::sync::Mutex;

use linearspan_core::{MatRef, check_slice_shape};

use crate::binning::mapper::{
    BinMapper, BinMappers, CategoricalSampleStats, GlobalCatCoverage, NumericalSampleStats,
    validate_categorical_training_value, validate_feature_kind,
};
use crate::binning::math::canonicalize_f64;
use crate::config::BinningConfig;
use crate::dataset::{CsrView, FloatElement};
use crate::error::{ArborError, Result};
use crate::parallel::ThreadPool;
use crate::rng::Xoshiro256PlusPlus;
use crate::types::FeatureKind;

/// Maximum dense reservoir cell count (`4,194,304` `f64`s = `32 MiB`) before switching
/// automatically to the sparse row reservoir layout.
pub const MAX_DENSE_RESERVOIR_CELLS: usize = 4_194_304;

/// Domain-separation stream ID passed to [`Xoshiro256PlusPlus::fork_stream`] so reservoir
/// row selection never correlates with raw `from_seed(seed)` streams used elsewhere.
const RESERVOIR_STREAM_ID: u64 = 0x5245_5345_5256_4F49;

/// Maximum categorical cardinality tracked with a compact bitset (`<= 512 B` per column).
const SMALL_CAT_BITSET_LIMIT: u32 = 4_096;

/// Minimum element count in a block before dispatching parallel validation across [`ThreadPool`].
#[cfg(not(miri))]
const PARALLEL_CELL_THRESHOLD: usize = 8_192;

/// Reduced threshold under Miri so parallel validation and fill paths execute quickly in the
/// interpreter.
#[cfg(miri)]
const PARALLEL_CELL_THRESHOLD: usize = 64;

type IndexedError = (usize, usize, ArborError);

#[inline]
fn merge_earliest_error(best: &mut Option<IndexedError>, candidate: Option<IndexedError>) {
    if let Some(cand) = candidate {
        let replace = match best {
            None => true,
            Some((br, bc, _)) => (cand.0, cand.1) < (*br, *bc),
        };
        if replace {
            *best = Some(cand);
        }
    }
}

/// Deterministic tracker of positive (`> 0`) distinct categories observed across all streamed rows.
///
/// Category `0` is tracked separately via `global_zero_counts` so dense and CSR streams record
/// identical tracker state without ever scanning omitted CSR zeros.
#[derive(Clone, Debug)]
enum GlobalCatTracker {
    None,
    Bitset {
        words: Vec<u64>,
    },
    CappedSet {
        cats: BTreeSet<u32>,
        max_tracked: usize,
        overflowed: bool,
    },
}

impl GlobalCatTracker {
    fn new(kind: FeatureKind, max_bin: u16) -> Self {
        match kind {
            FeatureKind::Numerical => Self::None,
            FeatureKind::Categorical { cardinality } => {
                if cardinality <= SMALL_CAT_BITSET_LIMIT {
                    let num_words = (cardinality as usize).div_ceil(64);
                    Self::Bitset {
                        words: vec![0u64; num_words],
                    }
                } else {
                    Self::CappedSet {
                        cats: BTreeSet::new(),
                        max_tracked: usize::from(max_bin),
                        overflowed: false,
                    }
                }
            }
        }
    }

    #[inline]
    fn mark_positive(&mut self, cat: u32) {
        debug_assert!(cat > 0);
        match self {
            Self::None => {}
            Self::Bitset { words } => {
                let word = (cat >> 6) as usize;
                let bit = cat & 63;
                if let Some(slot) = words.get_mut(word) {
                    *slot |= 1u64 << bit;
                }
            }
            Self::CappedSet {
                cats,
                max_tracked,
                overflowed,
            } => {
                if !*overflowed {
                    cats.insert(cat);
                    if cats.len() > *max_tracked {
                        *overflowed = true;
                        cats.clear();
                    }
                }
            }
        }
    }

    fn merge(&mut self, other: &Self) {
        match (self, other) {
            (Self::None, Self::None) => {}
            (Self::Bitset { words }, Self::Bitset { words: other_words }) => {
                for (dst, &src) in words.iter_mut().zip(other_words.iter()) {
                    *dst |= src;
                }
            }
            (
                Self::CappedSet {
                    cats,
                    max_tracked,
                    overflowed,
                },
                Self::CappedSet {
                    cats: other_cats,
                    overflowed: other_overflowed,
                    ..
                },
            ) => {
                if *overflowed {
                    return;
                }
                if *other_overflowed {
                    *overflowed = true;
                    cats.clear();
                    return;
                }
                for &c in other_cats {
                    cats.insert(c);
                    if cats.len() > *max_tracked {
                        *overflowed = true;
                        cats.clear();
                        break;
                    }
                }
            }
            _ => {
                debug_assert!(false, "mismatched GlobalCatTracker variants");
            }
        }
    }

    fn coverage(&self, global_zero_count: usize) -> GlobalCatCoverage {
        match self {
            Self::None => GlobalCatCoverage::Complete,
            Self::Bitset { words } => {
                let pos_distinct: usize = words.iter().map(|w| w.count_ones() as usize).sum();
                GlobalCatCoverage::ExactCount(pos_distinct + usize::from(global_zero_count > 0))
            }
            Self::CappedSet {
                cats, overflowed, ..
            } => {
                if *overflowed {
                    GlobalCatCoverage::Overflowed
                } else {
                    GlobalCatCoverage::ExactCount(cats.len() + usize::from(global_zero_count > 0))
                }
            }
        }
    }
}

/// Number of reservoir slots grouped into each adaptive [`SparseReservoirPage`].
///
/// `128` rows keeps dense page allocations strictly below common OS large-mmap thresholds
/// (`32 KiB` for `64`-col `f32`, `64 KiB` for `64`-col `f64`), eliminating kernel `mmap_lock`
/// contention and TLB shootdowns across threads while remaining L2-resident per worker.
const SPARSE_PAGE_SLOTS: usize = 128;

/// Column tile width (`4` columns <= half of an 8-way L1d cache set) used when transposing
/// column-major inputs into row-major dense reservoir pages, preventing set-associative cache
/// thrashing on power-of-2 column strides while keeping contiguous destination writes.
const COL_MAJOR_PAGE_COL_TILE: usize = 4;

/// Row sub-tile height (`16` rows = 1 exact 64-byte cache line per `f32` column, 2 per `f64`)
/// used for L1d-resident column-major transpose tiles when filling fresh dense pages without
/// redundant zero-initialization.
const COL_MAJOR_FUSED_ROW_TILE: usize = 16;

/// Row sub-tile height (`64` rows) bounding active destination page lines inside L1d/L2 across
/// column tiles during scattered column-major reservoir updates.
const COL_MAJOR_PAGE_HIT_TILE: usize = 64;

/// Prime row-offset rotation stride (`521` rows, coprime to every power-of-2 cache-set count)
/// de-phasing concurrent column scans across threads on power-of-2-strided column-major matrices.
const COL_PHASE_STRIDE_ROWS: usize = 521;

/// Private sealed trait for native-width float operations in [`ReservoirSampler`], avoiding
/// redundant `f32 -> f64` widening during validation and halving dense reservoir memory traffic
/// for `f32` streams (`0`-ULP lossless because every finite/NaN `f32` widens identically to `f64`).
pub(super) trait ReservoirFloat: FloatElement {
    const IS_F32: bool;
    fn is_nan_native(self) -> bool;
    fn is_infinite_native(self) -> bool;
    fn is_zero_native(self) -> bool;
    fn canonical_f32(self) -> f32;
    fn canonical_f64(self) -> f64;
}

impl ReservoirFloat for f32 {
    const IS_F32: bool = true;

    #[inline(always)]
    fn is_nan_native(self) -> bool {
        self.is_nan()
    }

    #[inline(always)]
    fn is_infinite_native(self) -> bool {
        self.is_infinite()
    }

    #[inline(always)]
    fn is_zero_native(self) -> bool {
        self == 0.0
    }

    #[inline(always)]
    fn canonical_f32(self) -> f32 {
        if self == 0.0 { 0.0_f32 } else { self }
    }

    #[inline(always)]
    fn canonical_f64(self) -> f64 {
        canonicalize_f64(f64::from(self))
    }
}

impl ReservoirFloat for f64 {
    const IS_F32: bool = false;

    #[inline(always)]
    fn is_nan_native(self) -> bool {
        self.is_nan()
    }

    #[inline(always)]
    fn is_infinite_native(self) -> bool {
        self.is_infinite()
    }

    #[inline(always)]
    fn is_zero_native(self) -> bool {
        self == 0.0
    }

    #[inline(always)]
    fn canonical_f32(self) -> f32 {
        debug_assert!(false, "canonical_f32 must only be called when T::IS_F32");
        self as f32
    }

    #[inline(always)]
    fn canonical_f64(self) -> f64 {
        canonicalize_f64(self)
    }
}

/// Per-128-slot adaptive page inside [`ReservoirStorage::SparseRow`].
///
/// Uses an exact byte-size breakeven (`4 B/cell` dense `f32` / `8 B/cell` dense `f64` vs
/// `16 B/entry` `(u32, f64)` tuple, i.e. `50%` non-zero/missing density):
/// - `DenseF32` stores a contiguous `len * n_cols` `f32` tile (`4 B/cell`), halving memory
///   footprint and write bandwidth for `f32` streams and promoting losslessly to `Dense` if an
///   `f64` block later updates the same page.
/// - `Dense` stores a contiguous `len * n_cols` `f64` tile (`8 B/cell`).
/// - `Sparse` stores a single flat `(u32, f64)` buffer plus `(offset, count)` slot ranges per
///   page (`1` arena per page instead of per-row `Vec`s), compacting dead entries from Algorithm R
///   overwrites whenever tombstones exceed live entries.
#[derive(Clone, Debug)]
enum SparseReservoirPage {
    DenseF32 {
        n_cols: usize,
        len: usize,
        values: Vec<f32>,
    },
    Dense {
        n_cols: usize,
        len: usize,
        values: Vec<f64>,
    },
    Sparse {
        n_cols: usize,
        ranges: Vec<(u32, u32)>,
        entries: Vec<(u32, f64)>,
        live_entries: usize,
    },
}

impl SparseReservoirPage {
    #[inline]
    fn new_empty(n_cols: usize) -> Self {
        Self::Sparse {
            n_cols,
            ranges: Vec::new(),
            entries: Vec::new(),
            live_entries: 0,
        }
    }

    #[inline]
    fn promote_f32_to_f64(&mut self) {
        if let Self::DenseF32 {
            n_cols,
            len,
            values,
        } = self
        {
            let widened: Vec<f64> = values.iter().map(|&v| f64::from(v)).collect();
            *self = Self::Dense {
                n_cols: *n_cols,
                len: *len,
                values: widened,
            };
        }
    }

    #[inline]
    fn ensure_len(&mut self, target_len: usize) {
        match self {
            Self::DenseF32 {
                n_cols,
                len,
                values,
            } => {
                if *len < target_len {
                    values.resize(target_len * *n_cols, 0.0_f32);
                    *len = target_len;
                }
            }
            Self::Dense {
                n_cols,
                len,
                values,
            } => {
                if *len < target_len {
                    values.resize(target_len * *n_cols, 0.0);
                    *len = target_len;
                }
            }
            Self::Sparse { ranges, .. } => {
                if ranges.len() < target_len {
                    ranges.resize(target_len, (0, 0));
                }
            }
        }
    }

    fn promote_to_dense(&mut self) {
        if let Self::Sparse {
            n_cols,
            ranges,
            entries,
            ..
        } = self
        {
            let nc = *n_cols;
            let len = ranges.len();
            let mut values = vec![0.0_f64; len * nc];
            for (r, &(off, cnt)) in ranges.iter().enumerate() {
                let dst_row = &mut values[r * nc..(r + 1) * nc];
                let start = off as usize;
                let end = start + (cnt as usize);
                for &(col_u32, v) in &entries[start..end] {
                    dst_row[col_u32 as usize] = v;
                }
            }
            *self = Self::Dense {
                n_cols: nc,
                len,
                values,
            };
        }
    }

    fn compact_or_promote(&mut self) {
        let should_promote = match self {
            Self::DenseF32 { .. } | Self::Dense { .. } => false,
            Self::Sparse {
                n_cols,
                ranges,
                live_entries,
                ..
            } => !ranges.is_empty() && (*live_entries).saturating_mul(2) >= ranges.len() * *n_cols,
        };
        if should_promote {
            self.promote_to_dense();
            return;
        }
        if let Self::Sparse {
            ranges,
            entries,
            live_entries,
            ..
        } = self
            && entries.len() > (*live_entries).saturating_mul(2).max(64)
        {
            let mut compact = Vec::with_capacity(*live_entries);
            for slot_range in ranges.iter_mut() {
                let start = slot_range.0 as usize;
                let cnt = slot_range.1 as usize;
                if cnt == 0 {
                    *slot_range = (0, 0);
                } else {
                    let new_off = compact.len() as u32;
                    compact.extend_from_slice(&entries[start..start + cnt]);
                    *slot_range = (new_off, cnt as u32);
                }
            }
            *entries = compact;
        }
    }

    fn update_from_row_major<T: ReservoirFloat>(
        &mut self,
        base_slot: usize,
        target_len: usize,
        page_hits: &[(usize, usize)],
        data: &[T],
        n_cols: usize,
    ) {
        if let Self::Sparse {
            ranges,
            live_entries,
            ..
        } = self
            && *live_entries == 0
            && let Some(&(_, first_row)) = page_hits.first()
        {
            let row_slice = &data[first_row * n_cols..(first_row + 1) * n_cols];
            let mut first_nnz = 0usize;
            for &raw in row_slice {
                if raw.is_nan_native() || !raw.is_zero_native() {
                    first_nnz += 1;
                }
            }
            if first_nnz.saturating_mul(2) >= n_cols {
                let full_overwrite = ranges.is_empty() && page_hits.len() == target_len;
                if T::IS_F32 {
                    if full_overwrite {
                        let mut values = Vec::with_capacity(target_len * n_cols);
                        for &(_, local_row) in page_hits {
                            let src_row = &data[local_row * n_cols..(local_row + 1) * n_cols];
                            values.extend(src_row.iter().map(|&raw| raw.canonical_f32()));
                        }
                        *self = Self::DenseF32 {
                            n_cols,
                            len: target_len,
                            values,
                        };
                        return;
                    }
                    *self = Self::DenseF32 {
                        n_cols,
                        len: target_len,
                        values: vec![0.0_f32; target_len * n_cols],
                    };
                } else {
                    if full_overwrite {
                        let mut values = Vec::with_capacity(target_len * n_cols);
                        for &(_, local_row) in page_hits {
                            let src_row = &data[local_row * n_cols..(local_row + 1) * n_cols];
                            values.extend(src_row.iter().map(|&raw| raw.canonical_f64()));
                        }
                        *self = Self::Dense {
                            n_cols,
                            len: target_len,
                            values,
                        };
                        return;
                    }
                    *self = Self::Dense {
                        n_cols,
                        len: target_len,
                        values: vec![0.0_f64; target_len * n_cols],
                    };
                }
            }
        }
        if !T::IS_F32 && matches!(self, Self::DenseF32 { .. }) {
            self.promote_f32_to_f64();
        }
        self.ensure_len(target_len);

        match self {
            Self::DenseF32 { values, .. } => {
                for &(slot, local_row) in page_hits {
                    let local_s = slot - base_slot;
                    let dst_row = &mut values[local_s * n_cols..(local_s + 1) * n_cols];
                    let src_row = &data[local_row * n_cols..(local_row + 1) * n_cols];
                    for (dst, &raw) in dst_row.iter_mut().zip(src_row.iter()) {
                        *dst = raw.canonical_f32();
                    }
                }
            }
            Self::Dense { values, .. } => {
                for &(slot, local_row) in page_hits {
                    let local_s = slot - base_slot;
                    let dst_row = &mut values[local_s * n_cols..(local_s + 1) * n_cols];
                    let src_row = &data[local_row * n_cols..(local_row + 1) * n_cols];
                    for (dst, &raw) in dst_row.iter_mut().zip(src_row.iter()) {
                        *dst = raw.canonical_f64();
                    }
                }
            }
            Self::Sparse {
                ranges,
                entries,
                live_entries,
                ..
            } => {
                for &(slot, local_row) in page_hits {
                    let local_s = slot - base_slot;
                    *live_entries -= ranges[local_s].1 as usize;
                    let start = entries.len() as u32;
                    let src_row = &data[local_row * n_cols..(local_row + 1) * n_cols];
                    for (c, &raw) in src_row.iter().enumerate() {
                        let v = raw.canonical_f64();
                        if v.is_nan() || v != 0.0 {
                            entries.push((c as u32, v));
                        }
                    }
                    let cnt = (entries.len() as u32) - start;
                    ranges[local_s] = (start, cnt);
                    *live_entries += cnt as usize;
                }
                self.compact_or_promote();
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn update_from_row_major_contiguous<T: ReservoirFloat>(
        &mut self,
        base_slot: usize,
        target_len: usize,
        slot_start: usize,
        row_start: usize,
        count: usize,
        data: &[T],
        n_cols: usize,
    ) {
        let local_s0 = slot_start - base_slot;
        if let Self::Sparse {
            ranges,
            live_entries,
            ..
        } = self
            && *live_entries == 0
            && count > 0
        {
            let row_slice = &data[row_start * n_cols..(row_start + 1) * n_cols];
            let mut first_nnz = 0usize;
            for &raw in row_slice {
                if raw.is_nan_native() || !raw.is_zero_native() {
                    first_nnz += 1;
                }
            }
            if first_nnz.saturating_mul(2) >= n_cols {
                let full_overwrite = ranges.is_empty() && local_s0 == 0 && count == target_len;
                let src = &data[row_start * n_cols..(row_start + count) * n_cols];
                if T::IS_F32 {
                    if full_overwrite {
                        let mut values = Vec::with_capacity(target_len * n_cols);
                        values.extend(src.iter().map(|&raw| raw.canonical_f32()));
                        *self = Self::DenseF32 {
                            n_cols,
                            len: target_len,
                            values,
                        };
                        return;
                    }
                    *self = Self::DenseF32 {
                        n_cols,
                        len: target_len,
                        values: vec![0.0_f32; target_len * n_cols],
                    };
                } else {
                    if full_overwrite {
                        let mut values = Vec::with_capacity(target_len * n_cols);
                        values.extend(src.iter().map(|&raw| raw.canonical_f64()));
                        *self = Self::Dense {
                            n_cols,
                            len: target_len,
                            values,
                        };
                        return;
                    }
                    *self = Self::Dense {
                        n_cols,
                        len: target_len,
                        values: vec![0.0_f64; target_len * n_cols],
                    };
                }
            }
        }
        if !T::IS_F32 && matches!(self, Self::DenseF32 { .. }) {
            self.promote_f32_to_f64();
        }
        self.ensure_len(target_len);

        match self {
            Self::DenseF32 { values, .. } => {
                let dst = &mut values[local_s0 * n_cols..(local_s0 + count) * n_cols];
                let src = &data[row_start * n_cols..(row_start + count) * n_cols];
                for (d, &raw) in dst.iter_mut().zip(src.iter()) {
                    *d = raw.canonical_f32();
                }
            }
            Self::Dense { values, .. } => {
                let dst = &mut values[local_s0 * n_cols..(local_s0 + count) * n_cols];
                let src = &data[row_start * n_cols..(row_start + count) * n_cols];
                for (d, &raw) in dst.iter_mut().zip(src.iter()) {
                    *d = raw.canonical_f64();
                }
            }
            Self::Sparse {
                ranges,
                entries,
                live_entries,
                ..
            } => {
                for i in 0..count {
                    let local_s = local_s0 + i;
                    let local_row = row_start + i;
                    *live_entries -= ranges[local_s].1 as usize;
                    let start = entries.len() as u32;
                    let src_row = &data[local_row * n_cols..(local_row + 1) * n_cols];
                    for (c, &raw) in src_row.iter().enumerate() {
                        let v = raw.canonical_f64();
                        if v.is_nan() || v != 0.0 {
                            entries.push((c as u32, v));
                        }
                    }
                    let cnt = (entries.len() as u32) - start;
                    ranges[local_s] = (start, cnt);
                    *live_entries += cnt as usize;
                }
                self.compact_or_promote();
            }
        }
    }

    fn update_from_col_major<T: ReservoirFloat>(
        &mut self,
        base_slot: usize,
        target_len: usize,
        page_hits: &[(usize, usize)],
        data: &[T],
        col_stride: usize,
        n_cols: usize,
    ) {
        if let Self::Sparse { live_entries, .. } = self
            && *live_entries == 0
            && let Some(&(_, first_row)) = page_hits.first()
        {
            let mut first_nnz = 0usize;
            for c in 0..n_cols {
                let raw = data[c * col_stride + first_row];
                if raw.is_nan_native() || !raw.is_zero_native() {
                    first_nnz += 1;
                }
            }
            if first_nnz.saturating_mul(2) >= n_cols {
                if T::IS_F32 {
                    *self = Self::DenseF32 {
                        n_cols,
                        len: target_len,
                        values: vec![0.0_f32; target_len * n_cols],
                    };
                } else {
                    *self = Self::Dense {
                        n_cols,
                        len: target_len,
                        values: vec![0.0_f64; target_len * n_cols],
                    };
                }
            }
        }
        if !T::IS_F32 && matches!(self, Self::DenseF32 { .. }) {
            self.promote_f32_to_f64();
        }
        self.ensure_len(target_len);

        match self {
            Self::DenseF32 { values, .. } => {
                for hit_chunk in page_hits.chunks(COL_MAJOR_PAGE_HIT_TILE) {
                    let mut c0 = 0usize;
                    while c0 + COL_MAJOR_PAGE_COL_TILE <= n_cols {
                        let col0 = &data[c0 * col_stride..];
                        let col1 = &data[(c0 + 1) * col_stride..];
                        let col2 = &data[(c0 + 2) * col_stride..];
                        let col3 = &data[(c0 + 3) * col_stride..];
                        for &(slot, local_row) in hit_chunk {
                            let row_off = (slot - base_slot) * n_cols + c0;
                            let dst = &mut values[row_off..row_off + COL_MAJOR_PAGE_COL_TILE];
                            dst[0] = col0[local_row].canonical_f32();
                            dst[1] = col1[local_row].canonical_f32();
                            dst[2] = col2[local_row].canonical_f32();
                            dst[3] = col3[local_row].canonical_f32();
                        }
                        c0 += COL_MAJOR_PAGE_COL_TILE;
                    }
                    if c0 < n_cols {
                        for &(slot, local_row) in hit_chunk {
                            let local_s = slot - base_slot;
                            let dst_row = &mut values[local_s * n_cols..(local_s + 1) * n_cols];
                            for (c, dst) in dst_row.iter_mut().enumerate().skip(c0) {
                                *dst = data[c * col_stride + local_row].canonical_f32();
                            }
                        }
                    }
                }
            }
            Self::Dense { values, .. } => {
                // Cache-associativity-safe `HIT_TILE × COL_TILE` (`64 × 4`) tiling: keeps at most
                // 4 source column streams active in L1d simultaneously (avoiding 8/12/16-way L1/L2
                // set-conflict thrashing on power-of-2 `col_stride`) while writing contiguous
                // 32-byte row segments in `values`.
                for hit_chunk in page_hits.chunks(COL_MAJOR_PAGE_HIT_TILE) {
                    let mut c0 = 0usize;
                    while c0 + COL_MAJOR_PAGE_COL_TILE <= n_cols {
                        let col0 = &data[c0 * col_stride..];
                        let col1 = &data[(c0 + 1) * col_stride..];
                        let col2 = &data[(c0 + 2) * col_stride..];
                        let col3 = &data[(c0 + 3) * col_stride..];
                        for &(slot, local_row) in hit_chunk {
                            let row_off = (slot - base_slot) * n_cols + c0;
                            let dst = &mut values[row_off..row_off + COL_MAJOR_PAGE_COL_TILE];
                            dst[0] = col0[local_row].canonical_f64();
                            dst[1] = col1[local_row].canonical_f64();
                            dst[2] = col2[local_row].canonical_f64();
                            dst[3] = col3[local_row].canonical_f64();
                        }
                        c0 += COL_MAJOR_PAGE_COL_TILE;
                    }
                    if c0 < n_cols {
                        for &(slot, local_row) in hit_chunk {
                            let local_s = slot - base_slot;
                            let dst_row = &mut values[local_s * n_cols..(local_s + 1) * n_cols];
                            for (c, dst) in dst_row.iter_mut().enumerate().skip(c0) {
                                *dst = data[c * col_stride + local_row].canonical_f64();
                            }
                        }
                    }
                }
            }
            Self::Sparse {
                ranges,
                entries,
                live_entries,
                ..
            } => {
                for &(slot, local_row) in page_hits {
                    let local_s = slot - base_slot;
                    *live_entries -= ranges[local_s].1 as usize;
                    let start = entries.len() as u32;
                    for c in 0..n_cols {
                        let v = data[c * col_stride + local_row].canonical_f64();
                        if v.is_nan() || v != 0.0 {
                            entries.push((c as u32, v));
                        }
                    }
                    let cnt = (entries.len() as u32) - start;
                    ranges[local_s] = (start, cnt);
                    *live_entries += cnt as usize;
                }
                self.compact_or_promote();
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn update_from_col_major_contiguous<T: ReservoirFloat>(
        &mut self,
        base_slot: usize,
        target_len: usize,
        slot_start: usize,
        row_start: usize,
        count: usize,
        data: &[T],
        col_stride: usize,
        n_cols: usize,
    ) {
        let local_s0 = slot_start - base_slot;
        if let Self::Sparse { live_entries, .. } = self
            && *live_entries == 0
            && count > 0
        {
            let mut first_nnz = 0usize;
            for c in 0..n_cols {
                let raw = data[c * col_stride + row_start];
                if raw.is_nan_native() || !raw.is_zero_native() {
                    first_nnz += 1;
                }
            }
            if first_nnz.saturating_mul(2) >= n_cols {
                if T::IS_F32 {
                    *self = Self::DenseF32 {
                        n_cols,
                        len: target_len,
                        values: vec![0.0_f32; target_len * n_cols],
                    };
                } else {
                    *self = Self::Dense {
                        n_cols,
                        len: target_len,
                        values: vec![0.0_f64; target_len * n_cols],
                    };
                }
            }
        }
        if !T::IS_F32 && matches!(self, Self::DenseF32 { .. }) {
            self.promote_f32_to_f64();
        }
        self.ensure_len(target_len);

        match self {
            Self::DenseF32 { values, .. } => {
                let mut r_off = 0usize;
                while r_off < count {
                    let tile_rows = (count - r_off).min(COL_MAJOR_PAGE_HIT_TILE);
                    let src_r0 = row_start + r_off;
                    let dst_s0 = local_s0 + r_off;

                    let mut c0 = 0usize;
                    while c0 + COL_MAJOR_PAGE_COL_TILE <= n_cols {
                        let col0 =
                            &data[c0 * col_stride + src_r0..c0 * col_stride + src_r0 + tile_rows];
                        let col1 = &data[(c0 + 1) * col_stride + src_r0
                            ..(c0 + 1) * col_stride + src_r0 + tile_rows];
                        let col2 = &data[(c0 + 2) * col_stride + src_r0
                            ..(c0 + 2) * col_stride + src_r0 + tile_rows];
                        let col3 = &data[(c0 + 3) * col_stride + src_r0
                            ..(c0 + 3) * col_stride + src_r0 + tile_rows];

                        let mut i = 0usize;
                        while i + 4 <= tile_rows {
                            let v00 = col0[i].canonical_f32();
                            let v10 = col0[i + 1].canonical_f32();
                            let v20 = col0[i + 2].canonical_f32();
                            let v30 = col0[i + 3].canonical_f32();

                            let v01 = col1[i].canonical_f32();
                            let v11 = col1[i + 1].canonical_f32();
                            let v21 = col1[i + 2].canonical_f32();
                            let v31 = col1[i + 3].canonical_f32();

                            let v02 = col2[i].canonical_f32();
                            let v12 = col2[i + 1].canonical_f32();
                            let v22 = col2[i + 2].canonical_f32();
                            let v32 = col2[i + 3].canonical_f32();

                            let v03 = col3[i].canonical_f32();
                            let v13 = col3[i + 1].canonical_f32();
                            let v23 = col3[i + 2].canonical_f32();
                            let v33 = col3[i + 3].canonical_f32();

                            let d0_off = (dst_s0 + i) * n_cols + c0;
                            values[d0_off..d0_off + 4].copy_from_slice(&[v00, v01, v02, v03]);
                            let d1_off = (dst_s0 + i + 1) * n_cols + c0;
                            values[d1_off..d1_off + 4].copy_from_slice(&[v10, v11, v12, v13]);
                            let d2_off = (dst_s0 + i + 2) * n_cols + c0;
                            values[d2_off..d2_off + 4].copy_from_slice(&[v20, v21, v22, v23]);
                            let d3_off = (dst_s0 + i + 3) * n_cols + c0;
                            values[d3_off..d3_off + 4].copy_from_slice(&[v30, v31, v32, v33]);
                            i += 4;
                        }
                        while i < tile_rows {
                            let d_off = (dst_s0 + i) * n_cols + c0;
                            let dst = &mut values[d_off..d_off + 4];
                            dst[0] = col0[i].canonical_f32();
                            dst[1] = col1[i].canonical_f32();
                            dst[2] = col2[i].canonical_f32();
                            dst[3] = col3[i].canonical_f32();
                            i += 1;
                        }
                        c0 += COL_MAJOR_PAGE_COL_TILE;
                    }
                    if c0 < n_cols {
                        for i in 0..tile_rows {
                            let local_row = src_r0 + i;
                            let local_s = dst_s0 + i;
                            let dst_row = &mut values[local_s * n_cols..(local_s + 1) * n_cols];
                            for (c, dst) in dst_row.iter_mut().enumerate().skip(c0) {
                                *dst = data[c * col_stride + local_row].canonical_f32();
                            }
                        }
                    }
                    r_off += tile_rows;
                }
            }
            Self::Dense { values, .. } => {
                // `64 × 4` outer tile with `4 × 4` inner register transpose: 4 contiguous column
                // loads transpose into 4 contiguous 32-byte row writes with <= 4 active L1d ways.
                let mut r_off = 0usize;
                while r_off < count {
                    let tile_rows = (count - r_off).min(COL_MAJOR_PAGE_HIT_TILE);
                    let src_r0 = row_start + r_off;
                    let dst_s0 = local_s0 + r_off;

                    let mut c0 = 0usize;
                    while c0 + COL_MAJOR_PAGE_COL_TILE <= n_cols {
                        let col0 =
                            &data[c0 * col_stride + src_r0..c0 * col_stride + src_r0 + tile_rows];
                        let col1 = &data[(c0 + 1) * col_stride + src_r0
                            ..(c0 + 1) * col_stride + src_r0 + tile_rows];
                        let col2 = &data[(c0 + 2) * col_stride + src_r0
                            ..(c0 + 2) * col_stride + src_r0 + tile_rows];
                        let col3 = &data[(c0 + 3) * col_stride + src_r0
                            ..(c0 + 3) * col_stride + src_r0 + tile_rows];

                        let mut i = 0usize;
                        while i + 4 <= tile_rows {
                            let v00 = col0[i].canonical_f64();
                            let v10 = col0[i + 1].canonical_f64();
                            let v20 = col0[i + 2].canonical_f64();
                            let v30 = col0[i + 3].canonical_f64();

                            let v01 = col1[i].canonical_f64();
                            let v11 = col1[i + 1].canonical_f64();
                            let v21 = col1[i + 2].canonical_f64();
                            let v31 = col1[i + 3].canonical_f64();

                            let v02 = col2[i].canonical_f64();
                            let v12 = col2[i + 1].canonical_f64();
                            let v22 = col2[i + 2].canonical_f64();
                            let v32 = col2[i + 3].canonical_f64();

                            let v03 = col3[i].canonical_f64();
                            let v13 = col3[i + 1].canonical_f64();
                            let v23 = col3[i + 2].canonical_f64();
                            let v33 = col3[i + 3].canonical_f64();

                            let d0_off = (dst_s0 + i) * n_cols + c0;
                            values[d0_off..d0_off + 4].copy_from_slice(&[v00, v01, v02, v03]);
                            let d1_off = (dst_s0 + i + 1) * n_cols + c0;
                            values[d1_off..d1_off + 4].copy_from_slice(&[v10, v11, v12, v13]);
                            let d2_off = (dst_s0 + i + 2) * n_cols + c0;
                            values[d2_off..d2_off + 4].copy_from_slice(&[v20, v21, v22, v23]);
                            let d3_off = (dst_s0 + i + 3) * n_cols + c0;
                            values[d3_off..d3_off + 4].copy_from_slice(&[v30, v31, v32, v33]);
                            i += 4;
                        }
                        while i < tile_rows {
                            let d_off = (dst_s0 + i) * n_cols + c0;
                            let dst = &mut values[d_off..d_off + 4];
                            dst[0] = col0[i].canonical_f64();
                            dst[1] = col1[i].canonical_f64();
                            dst[2] = col2[i].canonical_f64();
                            dst[3] = col3[i].canonical_f64();
                            i += 1;
                        }
                        c0 += COL_MAJOR_PAGE_COL_TILE;
                    }
                    if c0 < n_cols {
                        for i in 0..tile_rows {
                            let local_row = src_r0 + i;
                            let local_s = dst_s0 + i;
                            let dst_row = &mut values[local_s * n_cols..(local_s + 1) * n_cols];
                            for (c, dst) in dst_row.iter_mut().enumerate().skip(c0) {
                                *dst = data[c * col_stride + local_row].canonical_f64();
                            }
                        }
                    }
                    r_off += tile_rows;
                }
            }
            Self::Sparse {
                ranges,
                entries,
                live_entries,
                ..
            } => {
                for i in 0..count {
                    let local_s = local_s0 + i;
                    let local_row = row_start + i;
                    *live_entries -= ranges[local_s].1 as usize;
                    let start = entries.len() as u32;
                    for c in 0..n_cols {
                        let v = data[c * col_stride + local_row].canonical_f64();
                        if v.is_nan() || v != 0.0 {
                            entries.push((c as u32, v));
                        }
                    }
                    let cnt = (entries.len() as u32) - start;
                    ranges[local_s] = (start, cnt);
                    *live_entries += cnt as usize;
                }
                self.compact_or_promote();
            }
        }
    }

    fn update_from_csr<T: ReservoirFloat>(
        &mut self,
        base_slot: usize,
        target_len: usize,
        page_hits: &[(usize, usize)],
        view: CsrView<'_, T>,
    ) {
        let (indptr, indices, values) = (view.indptr(), view.indices(), view.values());
        let base = view.base_offset();
        if !T::IS_F32 && matches!(self, Self::DenseF32 { .. }) {
            self.promote_f32_to_f64();
        }
        self.ensure_len(target_len);
        match self {
            Self::DenseF32 {
                n_cols,
                values: page_vals,
                ..
            } => {
                let nc = *n_cols;
                for &(slot, local_row) in page_hits {
                    let local_s = slot - base_slot;
                    let dst_row = &mut page_vals[local_s * nc..(local_s + 1) * nc];
                    dst_row.fill(0.0_f32);
                    let start = indptr[local_row] - base;
                    let end = indptr[local_row + 1] - base;
                    for k in start..end {
                        let v = values[k].canonical_f32();
                        if v.is_nan() || v != 0.0 {
                            dst_row[indices[k] as usize] = v;
                        }
                    }
                }
            }
            Self::Dense {
                n_cols,
                values: page_vals,
                ..
            } => {
                let nc = *n_cols;
                for &(slot, local_row) in page_hits {
                    let local_s = slot - base_slot;
                    let dst_row = &mut page_vals[local_s * nc..(local_s + 1) * nc];
                    dst_row.fill(0.0);
                    let start = indptr[local_row] - base;
                    let end = indptr[local_row + 1] - base;
                    for k in start..end {
                        let v = values[k].canonical_f64();
                        if v.is_nan() || v != 0.0 {
                            dst_row[indices[k] as usize] = v;
                        }
                    }
                }
            }
            Self::Sparse {
                ranges,
                entries,
                live_entries,
                ..
            } => {
                for &(slot, local_row) in page_hits {
                    let local_s = slot - base_slot;
                    *live_entries -= ranges[local_s].1 as usize;
                    let ent_start = entries.len() as u32;
                    let start = indptr[local_row] - base;
                    let end = indptr[local_row + 1] - base;
                    for k in start..end {
                        let v = values[k].canonical_f64();
                        if v.is_nan() || v != 0.0 {
                            entries.push((indices[k], v));
                        }
                    }
                    let cnt = (entries.len() as u32) - ent_start;
                    ranges[local_s] = (ent_start, cnt);
                    *live_entries += cnt as usize;
                }
                self.compact_or_promote();
            }
        }
    }

    fn update_from_csr_contiguous<T: ReservoirFloat>(
        &mut self,
        base_slot: usize,
        target_len: usize,
        slot_start: usize,
        row_start: usize,
        count: usize,
        view: CsrView<'_, T>,
    ) {
        let (indptr, indices, values) = (view.indptr(), view.indices(), view.values());
        let base = view.base_offset();
        if !T::IS_F32 && matches!(self, Self::DenseF32 { .. }) {
            self.promote_f32_to_f64();
        }
        self.ensure_len(target_len);
        let local_s0 = slot_start - base_slot;
        match self {
            Self::DenseF32 {
                n_cols,
                values: page_vals,
                ..
            } => {
                let nc = *n_cols;
                for i in 0..count {
                    let local_s = local_s0 + i;
                    let local_row = row_start + i;
                    let dst_row = &mut page_vals[local_s * nc..(local_s + 1) * nc];
                    dst_row.fill(0.0_f32);
                    let start = indptr[local_row] - base;
                    let end = indptr[local_row + 1] - base;
                    for k in start..end {
                        let v = values[k].canonical_f32();
                        if v.is_nan() || v != 0.0 {
                            dst_row[indices[k] as usize] = v;
                        }
                    }
                }
            }
            Self::Dense {
                n_cols,
                values: page_vals,
                ..
            } => {
                let nc = *n_cols;
                for i in 0..count {
                    let local_s = local_s0 + i;
                    let local_row = row_start + i;
                    let dst_row = &mut page_vals[local_s * nc..(local_s + 1) * nc];
                    dst_row.fill(0.0);
                    let start = indptr[local_row] - base;
                    let end = indptr[local_row + 1] - base;
                    for k in start..end {
                        let v = values[k].canonical_f64();
                        if v.is_nan() || v != 0.0 {
                            dst_row[indices[k] as usize] = v;
                        }
                    }
                }
            }
            Self::Sparse {
                ranges,
                entries,
                live_entries,
                ..
            } => {
                let row_nnz_bound = indptr[row_start + count] - indptr[row_start];
                entries.reserve(row_nnz_bound);
                for i in 0..count {
                    let local_s = local_s0 + i;
                    let local_row = row_start + i;
                    *live_entries -= ranges[local_s].1 as usize;
                    let ent_start = entries.len() as u32;
                    let start = indptr[local_row] - base;
                    let end = indptr[local_row + 1] - base;
                    for k in start..end {
                        let v = values[k].canonical_f64();
                        if v.is_nan() || v != 0.0 {
                            entries.push((indices[k], v));
                        }
                    }
                    let cnt = (entries.len() as u32) - ent_start;
                    ranges[local_s] = (ent_start, cnt);
                    *live_entries += cnt as usize;
                }
                self.compact_or_promote();
            }
        }
    }
}

/// Adaptive storage backend for sampled reservoir rows.
#[derive(Clone, Debug)]
enum ReservoirStorage {
    /// Column-major dense storage (`n_features` columns, each of length `sampled_rows <= K`).
    DenseCol { cols: Vec<Vec<f64>> },
    /// Adaptive paged row reservoir (`ceil(sampled_rows / 256)` pages).
    SparseRow { pages: Vec<SparseReservoirPage> },
}

type ChunkSlot<'a, T> = Mutex<Option<(usize, &'a mut [T])>>;

/// Safe parallel mutable-slice chunk executor backed by [`ThreadPool::for_each_dynamic`].
fn parallel_for_each_mut_chunk<T: Send, F>(pool: &ThreadPool, slice: &mut [T], f: F)
where
    F: Fn(usize, &mut [T]) + Sync,
{
    if slice.is_empty() {
        return;
    }
    let n_threads = pool.num_threads().min(slice.len());
    if n_threads <= 1 {
        f(0, slice);
        return;
    }
    let n_chunks = (n_threads * 4).min(slice.len()).min(64);
    let base_size = slice.len() / n_chunks;
    let remainder = slice.len() % n_chunks;
    let mut chunks: Vec<ChunkSlot<'_, T>> = Vec::with_capacity(n_chunks);
    let mut rest = slice;
    let mut offset = 0usize;
    for cid in 0..n_chunks {
        let len = base_size + usize::from(cid < remainder);
        let (head, tail) = rest.split_at_mut(len);
        chunks.push(Mutex::new(Some((offset, head))));
        offset += len;
        rest = tail;
    }
    pool.for_each_dynamic(n_chunks, 1, |_, range| {
        for cid in range {
            if let Some(slot) = chunks.get(cid) {
                let taken = slot.lock().unwrap_or_else(|e| e.into_inner()).take();
                if let Some((start, chunk)) = taken {
                    f(start, chunk);
                }
            }
        }
    });
}

/// Deduplicated reservoir slot selections for an ingested row block.
enum BlockHits {
    /// Zero reservoir slots selected from this block.
    Empty,
    /// Every row `r in 0..len` maps deterministically to `slot = start_slot + r` without heap
    /// allocation (`prev_total + n_rows <= max_sample_rows`).
    Contiguous { start_slot: usize, len: usize },
    /// Deduplicated `(slot, local_row)` pairs sorted in ascending `slot` order.
    Sampled(Vec<(usize, usize)>),
}

impl BlockHits {
    #[inline]
    fn is_empty(&self) -> bool {
        matches!(self, Self::Empty)
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Empty => 0,
            Self::Contiguous { len, .. } => *len,
            Self::Sampled(hits) => hits.len(),
        }
    }
}

/// Deduplicates `(slot, local_row)` hits generated in ascending `local_row` order so each
/// overwritten slot appears at most once with its final surviving `local_row`, sorted by `slot`.
fn deduplicate_slot_hits(hits: &mut Vec<(usize, usize)>, has_possible_overwrites: bool) {
    if !has_possible_overwrites || hits.len() <= 1 {
        return;
    }
    hits.sort_unstable();
    let mut write = 0usize;
    for read in 0..hits.len() {
        if read + 1 < hits.len() && hits[read].0 == hits[read + 1].0 {
            continue;
        }
        hits[write] = hits[read];
        write += 1;
    }
    hits.truncate(write);
}

/// Per-column fitting payload extracted from the completed reservoir.
enum ColFitInput {
    DenseCol {
        values: Vec<f64>,
    },
    SparseNumerical {
        non_zero: Vec<f64>,
        sampled_nan: usize,
    },
    SparseCategorical {
        non_zero_cats: Vec<u32>,
        sampled_missing: usize,
    },
}

/// Adaptive sparse-safe, bit-exact deterministic Algorithm R reservoir sampler.
///
/// Guarantees three simultaneous invariances when producing [`BinMappers`]:
/// 1. **Thread-count invariance (`1T == NT`)**: Row selection depends strictly on global row
///    index and `seed`; parallel validation and per-column fitting write disjoint slots.
/// 2. **Chunk-size invariance**: Streaming `N` rows in arbitrary chunk sizes executes identical
///    [`Xoshiro256PlusPlus`] state transitions and produces bit-identical [`BinMappers`].
/// 3. **Format invariance (`RowMajor == ColMajor == Csr`)**: Explicit and omitted `0.0` / `-0.0`
///    entries yield identical sampled multisets and global missing/zero counts.
#[derive(Clone, Debug)]
pub struct ReservoirSampler {
    feature_kinds: Vec<FeatureKind>,
    config: BinningConfig,
    rng: Xoshiro256PlusPlus,
    max_sample_rows: usize,
    total_rows: usize,
    sampled_rows: usize,
    global_missing_counts: Vec<usize>,
    global_zero_counts: Vec<usize>,
    global_cat_trackers: Vec<GlobalCatTracker>,
    storage: ReservoirStorage,
}

impl ReservoirSampler {
    /// Creates a new [`ReservoirSampler`] for `feature_kinds`, validated `config`, and `seed`.
    ///
    /// Automatically selects the sparse row reservoir whenever
    /// `config.subsample_for_bin * feature_kinds.len() > MAX_DENSE_RESERVOIR_CELLS` (32 MiB).
    pub fn try_new(
        feature_kinds: Vec<FeatureKind>,
        config: BinningConfig,
        seed: u64,
    ) -> Result<Self> {
        config.validate()?;
        if feature_kinds.is_empty() {
            return Err(ArborError::InvalidData {
                context: "ReservoirSampler::try_new",
                reason: "feature_kinds must contain at least 1 feature".to_string(),
            });
        }
        if feature_kinds.len() > u32::MAX as usize {
            return Err(ArborError::InvalidData {
                context: "ReservoirSampler::try_new",
                reason: format!(
                    "feature count {} exceeds u32::MAX ({})",
                    feature_kinds.len(),
                    u32::MAX
                ),
            });
        }
        for &kind in &feature_kinds {
            validate_feature_kind(kind)?;
        }

        let n_features = feature_kinds.len();
        let max_sample_rows = config.subsample_for_bin;
        let use_dense = max_sample_rows
            .checked_mul(n_features)
            .is_some_and(|cells| cells <= MAX_DENSE_RESERVOIR_CELLS);

        let storage = if use_dense {
            ReservoirStorage::DenseCol {
                cols: (0..n_features).map(|_| Vec::new()).collect(),
            }
        } else {
            ReservoirStorage::SparseRow { pages: Vec::new() }
        };

        let global_cat_trackers = feature_kinds
            .iter()
            .map(|&kind| GlobalCatTracker::new(kind, config.max_bin))
            .collect();

        let rng = Xoshiro256PlusPlus::from_seed(seed).fork_stream(RESERVOIR_STREAM_ID);

        Ok(Self {
            feature_kinds,
            config,
            rng,
            max_sample_rows,
            total_rows: 0,
            sampled_rows: 0,
            global_missing_counts: vec![0usize; n_features],
            global_zero_counts: vec![0usize; n_features],
            global_cat_trackers,
            storage,
        })
    }

    /// Number of features tracked by this sampler.
    #[inline]
    pub fn n_features(&self) -> usize {
        self.feature_kinds.len()
    }

    /// Total number of rows validated and ingested across all pushed blocks.
    #[inline]
    pub fn total_rows(&self) -> usize {
        self.total_rows
    }

    /// Number of rows currently retained in the reservoir (`min(total_rows, max_sample_rows)`).
    #[inline]
    pub fn sampled_rows(&self) -> usize {
        self.sampled_rows
    }

    /// Configured reservoir capacity (`config.subsample_for_bin`).
    #[inline]
    pub fn max_sample_rows(&self) -> usize {
        self.max_sample_rows
    }

    /// Logical feature kinds for all columns.
    #[inline]
    pub fn feature_kinds(&self) -> &[FeatureKind] {
        &self.feature_kinds
    }

    /// Binning configuration used to fit final [`BinMappers`].
    #[inline]
    pub fn config(&self) -> &BinningConfig {
        &self.config
    }

    /// Exact full-stream missing counts per feature (`NaN` for numerical; `NaN` or `< 0` integer
    /// for categorical) across all `total_rows`.
    #[inline]
    pub fn global_missing_counts(&self) -> &[usize] {
        &self.global_missing_counts
    }

    /// Exact full-stream canonical `0.0` counts per feature across all `total_rows`.
    #[inline]
    pub fn global_zero_counts(&self) -> &[usize] {
        &self.global_zero_counts
    }

    /// Returns `true` when the sampler is currently backed by the sparse row reservoir.
    #[inline]
    pub fn is_sparse_storage(&self) -> bool {
        matches!(self.storage, ReservoirStorage::SparseRow { .. })
    }

    /// Validates and ingests a row-major `f32` block (`data[row * n_cols + col]`).
    pub fn push_row_major_f32(
        &mut self,
        data: &[f32],
        n_rows: usize,
        n_cols: usize,
        pool: &ThreadPool,
    ) -> Result<()> {
        self.push_row_major(data, n_rows, n_cols, pool)
    }

    /// Validates and ingests a row-major `f64` block (`data[row * n_cols + col]`).
    pub fn push_row_major_f64(
        &mut self,
        data: &[f64],
        n_rows: usize,
        n_cols: usize,
        pool: &ThreadPool,
    ) -> Result<()> {
        self.push_row_major(data, n_rows, n_cols, pool)
    }

    /// Validates and ingests a column-major `f32` block (`data[col * n_rows + row]`).
    pub fn push_col_major_f32(
        &mut self,
        data: &[f32],
        n_rows: usize,
        n_cols: usize,
        pool: &ThreadPool,
    ) -> Result<()> {
        self.push_col_major_contiguous(data, n_rows, n_cols, pool)
    }

    /// Validates and ingests a column-major `f64` block (`data[col * n_rows + row]`).
    pub fn push_col_major_f64(
        &mut self,
        data: &[f64],
        n_rows: usize,
        n_cols: usize,
        pool: &ThreadPool,
    ) -> Result<()> {
        self.push_col_major_contiguous(data, n_rows, n_cols, pool)
    }

    /// Validates and ingests a strided column-major `f32` row sub-block where column `c`
    /// occupies `data[c * col_stride + row_offset .. c * col_stride + row_offset + n_rows]`.
    pub fn push_col_major_strided_f32(
        &mut self,
        data: &[f32],
        n_rows: usize,
        n_cols: usize,
        col_stride: usize,
        row_offset: usize,
        pool: &ThreadPool,
    ) -> Result<()> {
        self.push_col_major_strided(data, n_rows, n_cols, col_stride, row_offset, pool)
    }

    /// Validates and ingests a strided column-major `f64` row sub-block where column `c`
    /// occupies `data[c * col_stride + row_offset .. c * col_stride + row_offset + n_rows]`.
    pub fn push_col_major_strided_f64(
        &mut self,
        data: &[f64],
        n_rows: usize,
        n_cols: usize,
        col_stride: usize,
        row_offset: usize,
        pool: &ThreadPool,
    ) -> Result<()> {
        self.push_col_major_strided(data, n_rows, n_cols, col_stride, row_offset, pool)
    }

    /// Validates and ingests a CSR `f32` block (supports non-zero `indptr[0]` base offset for
    /// zero-copy sliced CSR views).
    pub fn push_csr_f32(
        &mut self,
        n_rows: usize,
        n_cols: usize,
        indptr: &[usize],
        indices: &[u32],
        values: &[f32],
        pool: &ThreadPool,
    ) -> Result<()> {
        self.push_csr(n_rows, n_cols, indptr, indices, values, pool)
    }

    /// Validates and ingests a CSR `f64` block (supports non-zero `indptr[0]` base offset for
    /// zero-copy sliced CSR views).
    pub fn push_csr_f64(
        &mut self,
        n_rows: usize,
        n_cols: usize,
        indptr: &[usize],
        indices: &[u32],
        values: &[f64],
        pool: &ThreadPool,
    ) -> Result<()> {
        self.push_csr(n_rows, n_cols, indptr, indices, values, pool)
    }

    /// Fits all per-feature [`BinMapper`]s in parallel across `pool` from the completed reservoir.
    pub fn finish(self, pool: &ThreadPool) -> Result<BinMappers> {
        if self.total_rows == 0 {
            return Err(ArborError::InvalidData {
                context: "ReservoirSampler::finish",
                reason: "cannot fit BinMappers on 0 ingested rows".to_string(),
            });
        }

        let n_features = self.feature_kinds.len();
        let total_rows = self.total_rows;
        let sampled_rows = self.sampled_rows;
        let feature_kinds = self.feature_kinds;
        let config = self.config;
        let global_missing = self.global_missing_counts;
        let global_zero = self.global_zero_counts;
        let global_trackers = self.global_cat_trackers;

        let fit_ctx = ColumnFitContext {
            total_rows,
            sampled_rows,
            config: &config,
        };
        let output_slots: Vec<Mutex<Option<Result<BinMapper>>>> =
            (0..n_features).map(|_| Mutex::new(None)).collect();

        match self.storage {
            ReservoirStorage::DenseCol { cols } => {
                let input_slots: Vec<Mutex<Option<ColFitInput>>> = cols
                    .into_iter()
                    .map(|values| Mutex::new(Some(ColFitInput::DenseCol { values })))
                    .collect();
                pool.for_each_dynamic(n_features, 1, |_, range| {
                    for c in range {
                        let Some(input) = input_slots[c]
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .take()
                        else {
                            continue;
                        };
                        let res = fit_single_column(
                            feature_kinds[c],
                            input,
                            global_missing[c],
                            global_zero[c],
                            &global_trackers[c],
                            &fit_ctx,
                        );
                        *output_slots[c].lock().unwrap_or_else(|e| e.into_inner()) = Some(res);
                    }
                });
            }
            ReservoirStorage::SparseRow { pages } => {
                let all_dense_pages = !pages.is_empty()
                    && pages.iter().all(|p| {
                        matches!(
                            p,
                            SparseReservoirPage::Dense { .. }
                                | SparseReservoirPage::DenseF32 { .. }
                        )
                    });

                if all_dense_pages {
                    // Zero-transpose parallel extraction directly from contiguous dense pages:
                    // pre-allocates at most `pool.num_threads()` reusable scratch vectors on the
                    // caller thread so worker threads do not retain freed `>128 KiB` buffers in
                    // per-thread allocator arenas, then drops both scratch and `pages` on the
                    // caller thread.
                    let n_workers = pool.num_threads().max(1);
                    let has_num = feature_kinds
                        .iter()
                        .any(|k| matches!(k, FeatureKind::Numerical));
                    let has_cat = feature_kinds
                        .iter()
                        .any(|k| matches!(k, FeatureKind::Categorical { .. }));
                    let worker_scratch: Vec<Mutex<(Vec<f64>, Vec<u32>)>> = (0..n_workers)
                        .map(|_| {
                            let f_buf = if has_num {
                                Vec::with_capacity(sampled_rows)
                            } else {
                                Vec::new()
                            };
                            let c_buf = if has_cat {
                                Vec::with_capacity(sampled_rows)
                            } else {
                                Vec::new()
                            };
                            Mutex::new((f_buf, c_buf))
                        })
                        .collect();

                    pool.for_each_dynamic(n_features, 1, |tid, range| {
                        let slot_idx = tid.min(worker_scratch.len() - 1);
                        let mut scratch = worker_scratch[slot_idx]
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        let (f_buf, c_buf) = &mut *scratch;
                        for c in range {
                            let res = fit_single_column_from_dense_pages(
                                &pages,
                                c,
                                feature_kinds[c],
                                global_missing[c],
                                global_zero[c],
                                &global_trackers[c],
                                &fit_ctx,
                                f_buf,
                                c_buf,
                            );
                            *output_slots[c].lock().unwrap_or_else(|e| e.into_inner()) = Some(res);
                        }
                    });
                    drop(worker_scratch);
                    drop(pages);
                } else {
                    // Parallel O(nnz) sharded CSC transpose across `pool`, dropping `pages` before
                    // parallel per-column quantile fitting.
                    let n_shards = if pool.num_threads() > 1 && pages.len() > 1 {
                        pool.num_threads().min(pages.len()).min(64)
                    } else {
                        1
                    };
                    let base_p = pages.len() / n_shards.max(1);
                    let rem_p = pages.len() % n_shards.max(1);
                    let shard_slots: Vec<Mutex<Option<ReservoirShardCsc>>> =
                        (0..n_shards).map(|_| Mutex::new(None)).collect();

                    if n_shards <= 1 {
                        let csc = build_reservoir_shard_csc(&pages, &feature_kinds);
                        *shard_slots[0].lock().unwrap_or_else(|e| e.into_inner()) = Some(csc);
                    } else {
                        pool.for_each_dynamic(n_shards, 1, |_, range| {
                            for s in range {
                                let start_p = s * base_p + s.min(rem_p);
                                let len_p = base_p + usize::from(s < rem_p);
                                let csc = build_reservoir_shard_csc(
                                    &pages[start_p..start_p + len_p],
                                    &feature_kinds,
                                );
                                *shard_slots[s].lock().unwrap_or_else(|e| e.into_inner()) =
                                    Some(csc);
                            }
                        });
                    }
                    drop(pages);

                    let shards: Vec<ReservoirShardCsc> = shard_slots
                        .into_iter()
                        .filter_map(|slot| slot.lock().unwrap_or_else(|e| e.into_inner()).take())
                        .collect();

                    pool.for_each_dynamic(n_features, 1, |_, range| {
                        for c in range {
                            let mut sampled_missing = 0usize;
                            let mut total_nz = 0usize;
                            for s in &shards {
                                sampled_missing += s.missing[c];
                                total_nz += s.col_offsets[c + 1] - s.col_offsets[c];
                            }
                            let input = match feature_kinds[c] {
                                FeatureKind::Numerical => {
                                    let mut non_zero = Vec::with_capacity(total_nz);
                                    for s in &shards {
                                        non_zero.extend_from_slice(
                                            &s.vals[s.col_offsets[c]..s.col_offsets[c + 1]],
                                        );
                                    }
                                    ColFitInput::SparseNumerical {
                                        non_zero,
                                        sampled_nan: sampled_missing,
                                    }
                                }
                                FeatureKind::Categorical { .. } => {
                                    let mut non_zero_cats = Vec::with_capacity(total_nz);
                                    for s in &shards {
                                        for &v in &s.vals[s.col_offsets[c]..s.col_offsets[c + 1]] {
                                            non_zero_cats.push(v as u32);
                                        }
                                    }
                                    ColFitInput::SparseCategorical {
                                        non_zero_cats,
                                        sampled_missing,
                                    }
                                }
                            };
                            let res = fit_single_column(
                                feature_kinds[c],
                                input,
                                global_missing[c],
                                global_zero[c],
                                &global_trackers[c],
                                &fit_ctx,
                            );
                            *output_slots[c].lock().unwrap_or_else(|e| e.into_inner()) = Some(res);
                        }
                    });
                }
            }
        }

        let mut mappers = Vec::with_capacity(n_features);
        for (c, slot) in output_slots.into_iter().enumerate() {
            let res = slot
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take()
                .ok_or_else(|| ArborError::InvalidData {
                    context: "ReservoirSampler::finish",
                    reason: format!("missing fitted mapper output for feature {c}"),
                })?;
            mappers.push(res?);
        }

        BinMappers::try_new(mappers)
    }

    fn validate_block_dims(
        &self,
        n_rows: usize,
        n_cols: usize,
        context: &'static str,
    ) -> Result<()> {
        if n_cols != self.n_features() {
            return Err(ArborError::ShapeMismatch {
                context,
                expected: self.n_features(),
                actual: n_cols,
            });
        }
        if n_rows == 0 {
            return Err(ArborError::InvalidData {
                context,
                reason: "block must contain at least 1 row".to_string(),
            });
        }
        let next_total =
            self.total_rows
                .checked_add(n_rows)
                .ok_or_else(|| ArborError::InvalidData {
                    context,
                    reason: "total row count overflow".to_string(),
                })?;
        if next_total > u32::MAX as usize {
            return Err(ArborError::InvalidData {
                context,
                reason: format!(
                    "total row count {next_total} exceeds u32::MAX ({})",
                    u32::MAX
                ),
            });
        }
        Ok(())
    }

    fn select_block_hits(&mut self, n_rows: usize) -> (BlockHits, usize) {
        let prev_total = self.total_rows;
        let k = self.max_sample_rows;
        let end_total = prev_total + n_rows;
        if k == 0 || n_rows == 0 {
            return (BlockHits::Empty, prev_total.min(k));
        }
        if end_total <= k {
            return (
                BlockHits::Contiguous {
                    start_slot: prev_total,
                    len: n_rows,
                },
                end_total,
            );
        }

        let prefix_fill = k.saturating_sub(prev_total);
        let mut hits = Vec::with_capacity(prefix_fill.saturating_add(64));
        for r in 0..n_rows {
            let global_row = prev_total + r;
            if global_row < k {
                hits.push((global_row, r));
            } else {
                let slot = self.rng.next_usize_below(global_row + 1);
                if slot < k {
                    hits.push((slot, r));
                }
            }
        }
        deduplicate_slot_hits(&mut hits, true);
        let block_hits = if hits.is_empty() {
            BlockHits::Empty
        } else {
            BlockHits::Sampled(hits)
        };
        (block_hits, k)
    }

    fn ensure_sparse_storage(&mut self) {
        if let ReservoirStorage::DenseCol { cols } = &mut self.storage {
            let sampled_rows = self.sampled_rows;
            let n_features = self.feature_kinds.len();
            let n_pages = sampled_rows.div_ceil(SPARSE_PAGE_SLOTS);
            let mut pages: Vec<SparseReservoirPage> = Vec::with_capacity(n_pages);
            for p_idx in 0..n_pages {
                let base_slot = p_idx * SPARSE_PAGE_SLOTS;
                let page_len = (sampled_rows - base_slot).min(SPARSE_PAGE_SLOTS);
                let mut ranges = Vec::with_capacity(page_len);
                let mut entries = Vec::new();
                for local_s in 0..page_len {
                    let slot_idx = base_slot + local_s;
                    let start = entries.len() as u32;
                    for (c, col_vals) in cols.iter().enumerate().take(n_features) {
                        let v = col_vals[slot_idx];
                        if v.is_nan() || v != 0.0 {
                            entries.push((c as u32, v));
                        }
                    }
                    let cnt = (entries.len() as u32) - start;
                    ranges.push((start, cnt));
                }
                let live_entries = entries.len();
                let mut page = SparseReservoirPage::Sparse {
                    n_cols: n_features,
                    ranges,
                    entries,
                    live_entries,
                };
                page.compact_or_promote();
                pages.push(page);
            }
            self.storage = ReservoirStorage::SparseRow { pages };
        }
    }

    fn push_row_major<T: ReservoirFloat>(
        &mut self,
        data: &[T],
        n_rows: usize,
        n_cols: usize,
        pool: &ThreadPool,
    ) -> Result<()> {
        const CTX: &str = "ReservoirSampler::push_row_major";
        self.validate_block_dims(n_rows, n_cols, CTX)?;
        let expected_len = check_slice_shape(data.len(), n_rows, n_cols)
            .map_err(|e| ArborError::matrix(CTX, e))?;

        let prev_total = self.total_rows;
        let run_parallel = pool.num_threads() > 1 && expected_len >= PARALLEL_CELL_THRESHOLD;

        // Single-pass fused validate + global-stats + dense-page materialization for fresh
        // page-aligned contiguous fills (`prev_total + n_rows <= max_sample_rows`).
        // Leaves `self` completely untouched on any validation error (strong error atomicity).
        if matches!(self.storage, ReservoirStorage::SparseRow { .. })
            && prev_total + n_rows <= self.max_sample_rows
            && prev_total.is_multiple_of(SPARSE_PAGE_SLOTS)
            && is_row_major_row_dense(data, n_cols, 0)
        {
            return self.push_row_major_fused_dense_pages(data, n_rows, n_cols, pool, CTX);
        }

        if !run_parallel {
            // Read-only validation pass first for strong error atomicity (zero allocations).
            for r in 0..n_rows {
                let row_slice = &data[r * n_cols..(r + 1) * n_cols];
                let global_row = prev_total + r;
                for (c, &raw) in row_slice.iter().enumerate() {
                    validate_cell(raw.to_f64(), self.feature_kinds[c], CTX, global_row)?;
                }
            }
            // Infallible stats accumulation.
            for r in 0..n_rows {
                let row_slice = &data[r * n_cols..(r + 1) * n_cols];
                for (c, &raw) in row_slice.iter().enumerate() {
                    accumulate_validated_dense_cell(
                        raw.to_f64(),
                        self.feature_kinds[c],
                        &mut self.global_missing_counts[c],
                        &mut self.global_zero_counts[c],
                        &mut self.global_cat_trackers[c],
                    );
                }
            }
        } else {
            let n_parts = pool.num_threads().min(n_rows);
            let mut partials: Vec<BlockStats> = (0..n_parts)
                .map(|_| BlockStats::new(&self.feature_kinds, self.config.max_bin))
                .collect();
            let base_rows = n_rows / n_parts;
            let rem_rows = n_rows % n_parts;
            let feature_kinds = &self.feature_kinds;

            parallel_for_each_mut_chunk(pool, &mut partials, |part_idx, chunk| {
                for (off, stats) in chunk.iter_mut().enumerate() {
                    let p = part_idx + off;
                    let start_r = p * base_rows + p.min(rem_rows);
                    let len_r = base_rows + usize::from(p < rem_rows);
                    'rows: for r in start_r..(start_r + len_r) {
                        let row_slice = &data[r * n_cols..(r + 1) * n_cols];
                        let global_row = prev_total + r;
                        for (c, &raw) in row_slice.iter().enumerate() {
                            let val = raw.to_f64();
                            if let Err(err) = validate_cell(val, feature_kinds[c], CTX, global_row)
                            {
                                stats.first_err = Some((r, c, err));
                                break 'rows;
                            }
                            accumulate_validated_dense_cell(
                                val,
                                feature_kinds[c],
                                &mut stats.missing[c],
                                &mut stats.zero[c],
                                &mut stats.trackers[c],
                            );
                        }
                    }
                }
            });

            let mut earliest: Option<IndexedError> = None;
            for part in &mut partials {
                merge_earliest_error(&mut earliest, part.first_err.take());
            }
            if let Some((_, _, err)) = earliest {
                return Err(err);
            }

            for part in &partials {
                for c in 0..n_cols {
                    self.global_missing_counts[c] += part.missing[c];
                    self.global_zero_counts[c] += part.zero[c];
                    self.global_cat_trackers[c].merge(&part.trackers[c]);
                }
            }
        }

        // Validation succeeded — now update RNG and reservoir atomically.
        let (hits, new_sampled) = self.select_block_hits(n_rows);
        if !hits.is_empty() {
            let hit_count = hits.len();
            match &mut self.storage {
                ReservoirStorage::DenseCol { cols } => {
                    if pool.num_threads() > 1 && hit_count * n_cols >= PARALLEL_CELL_THRESHOLD {
                        parallel_for_each_mut_chunk(pool, cols, |start_c, col_chunk| {
                            for (off, col_buf) in col_chunk.iter_mut().enumerate() {
                                if col_buf.len() < new_sampled {
                                    col_buf.resize(new_sampled, 0.0);
                                }
                                let c = start_c + off;
                                match &hits {
                                    BlockHits::Empty => {}
                                    BlockHits::Contiguous { start_slot, len } => {
                                        for r in 0..*len {
                                            col_buf[*start_slot + r] =
                                                data[r * n_cols + c].canonical_f64();
                                        }
                                    }
                                    BlockHits::Sampled(pairs) => {
                                        for &(slot, local_row) in pairs {
                                            col_buf[slot] =
                                                data[local_row * n_cols + c].canonical_f64();
                                        }
                                    }
                                }
                            }
                        });
                    } else {
                        for col_buf in cols.iter_mut() {
                            if col_buf.len() < new_sampled {
                                col_buf.resize(new_sampled, 0.0);
                            }
                        }
                        match &hits {
                            BlockHits::Empty => {}
                            BlockHits::Contiguous { start_slot, len } => {
                                for r in 0..*len {
                                    let slot = *start_slot + r;
                                    let row_slice = &data[r * n_cols..(r + 1) * n_cols];
                                    for (c, &raw) in row_slice.iter().enumerate() {
                                        cols[c][slot] = raw.canonical_f64();
                                    }
                                }
                            }
                            BlockHits::Sampled(pairs) => {
                                for &(slot, local_row) in pairs {
                                    let row_slice =
                                        &data[local_row * n_cols..(local_row + 1) * n_cols];
                                    for (c, &raw) in row_slice.iter().enumerate() {
                                        cols[c][slot] = raw.canonical_f64();
                                    }
                                }
                            }
                        }
                    }
                }
                ReservoirStorage::SparseRow { pages } => {
                    let n_pages = new_sampled.div_ceil(SPARSE_PAGE_SLOTS);
                    if pages.len() < n_pages {
                        // Push lightweight empty shells on the caller thread so dense page
                        // buffers allocate and initialize in parallel inside `update_pages`.
                        pages.resize_with(n_pages, || SparseReservoirPage::new_empty(n_cols));
                    }
                    let update_pages = |start_p: usize, page_chunk: &mut [SparseReservoirPage]| {
                        for (off, page) in page_chunk.iter_mut().enumerate() {
                            let p_idx = start_p + off;
                            let base_slot = p_idx * SPARSE_PAGE_SLOTS;
                            let target_len = (new_sampled - base_slot).min(SPARSE_PAGE_SLOTS);
                            let end_slot = base_slot + target_len;
                            match &hits {
                                BlockHits::Empty => page.ensure_len(target_len),
                                BlockHits::Contiguous { start_slot, len } => {
                                    let ov_start = (*start_slot).max(base_slot);
                                    let ov_end = (*start_slot + *len).min(end_slot);
                                    if ov_start < ov_end {
                                        page.update_from_row_major_contiguous(
                                            base_slot,
                                            target_len,
                                            ov_start,
                                            ov_start - *start_slot,
                                            ov_end - ov_start,
                                            data,
                                            n_cols,
                                        );
                                    } else {
                                        page.ensure_len(target_len);
                                    }
                                }
                                BlockHits::Sampled(pairs) => {
                                    let lo = pairs.partition_point(|&(s, _)| s < base_slot);
                                    let hi = pairs.partition_point(|&(s, _)| s < end_slot);
                                    if lo < hi {
                                        page.update_from_row_major(
                                            base_slot,
                                            target_len,
                                            &pairs[lo..hi],
                                            data,
                                            n_cols,
                                        );
                                    } else {
                                        page.ensure_len(target_len);
                                    }
                                }
                            }
                        }
                    };
                    if pool.num_threads() > 1 && hit_count * n_cols >= PARALLEL_CELL_THRESHOLD {
                        parallel_for_each_mut_chunk(pool, pages, update_pages);
                    } else {
                        update_pages(0, pages);
                    }
                }
            }
        }
        self.sampled_rows = new_sampled;
        self.total_rows = prev_total + n_rows;
        Ok(())
    }

    fn push_col_major_contiguous<T: ReservoirFloat>(
        &mut self,
        data: &[T],
        n_rows: usize,
        n_cols: usize,
        pool: &ThreadPool,
    ) -> Result<()> {
        const CTX: &str = "ReservoirSampler::push_col_major";
        self.validate_block_dims(n_rows, n_cols, CTX)?;
        let view = MatRef::from_col_major_slice(data, n_rows, n_cols)
            .map_err(|e| ArborError::matrix(CTX, e))?;
        self.push_col_major_view(view, pool)
    }

    fn push_col_major_strided<T: ReservoirFloat>(
        &mut self,
        data: &[T],
        n_rows: usize,
        n_cols: usize,
        col_stride: usize,
        row_offset: usize,
        pool: &ThreadPool,
    ) -> Result<()> {
        const CTX: &str = "ReservoirSampler::push_col_major";
        self.validate_block_dims(n_rows, n_cols, CTX)?;
        let row_end = row_offset
            .checked_add(n_rows)
            .ok_or_else(|| ArborError::InvalidData {
                context: CTX,
                reason: "column-major row_offset + n_rows overflows usize".to_string(),
            })?;
        if row_end > col_stride {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "column-major row slice {row_offset}..{row_end} exceeds col_stride={col_stride}"
                ),
            });
        }
        let min_len = n_cols
            .checked_mul(col_stride)
            .ok_or_else(|| ArborError::InvalidData {
                context: CTX,
                reason: "column-major n_cols * col_stride overflows usize".to_string(),
            })?;
        if data.len() < min_len {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: min_len,
                actual: data.len(),
            });
        }
        // The raw strided API requires full columns, including trailing padding.
        let view = MatRef::from_col_major_slice(&data[..min_len], col_stride, n_cols)
            .and_then(|matrix| matrix.subrows(row_offset, n_rows))
            .map_err(|e| ArborError::matrix(CTX, e))?;
        self.push_col_major_view(view, pool)
    }

    /// Single-pass fused validation, global-count accumulation, and dense-page materialization
    /// for page-aligned contiguous `RowMajor` fills into [`ReservoirStorage::SparseRow`].
    ///
    /// Commits pages and stats to `self` only after every worker succeeds, preserving strong
    /// error atomicity and deterministic lexicographically earliest `(row, col)` errors.
    fn push_row_major_fused_dense_pages<T: ReservoirFloat>(
        &mut self,
        data: &[T],
        n_rows: usize,
        n_cols: usize,
        pool: &ThreadPool,
        context: &'static str,
    ) -> Result<()> {
        let prev_total = self.total_rows;
        let n_new_pages = n_rows.div_ceil(SPARSE_PAGE_SLOTS);
        let mut new_pages: Vec<SparseReservoirPage> = (0..n_new_pages)
            .map(|_| SparseReservoirPage::new_empty(n_cols))
            .collect();
        let all_numerical = self
            .feature_kinds
            .iter()
            .all(|k| matches!(k, FeatureKind::Numerical));
        let run_parallel =
            pool.num_threads() > 1 && n_new_pages > 1 && n_rows * n_cols >= PARALLEL_CELL_THRESHOLD;

        if !run_parallel {
            let mut stats = BlockStats::new(&self.feature_kinds, self.config.max_bin);
            for (p_idx, page) in new_pages.iter_mut().enumerate() {
                let r0 = p_idx * SPARSE_PAGE_SLOTS;
                let tile_rows = (n_rows - r0).min(SPARSE_PAGE_SLOTS);
                fill_fused_row_major_page(
                    page,
                    data,
                    r0,
                    tile_rows,
                    n_cols,
                    prev_total,
                    &self.feature_kinds,
                    all_numerical,
                    context,
                    &mut stats,
                );
                if stats.first_err.is_some() {
                    break;
                }
            }
            if let Some((_, _, err)) = stats.first_err.take() {
                return Err(err);
            }
            for c in 0..n_cols {
                self.global_missing_counts[c] += stats.missing[c];
                self.global_zero_counts[c] += stats.zero[c];
                self.global_cat_trackers[c].merge(&stats.trackers[c]);
            }
        } else {
            let n_workers = pool.num_threads().min(n_new_pages);
            let worker_stats: Vec<Mutex<BlockStats>> = (0..n_workers)
                .map(|_| Mutex::new(BlockStats::new(&self.feature_kinds, self.config.max_bin)))
                .collect();
            let feature_kinds = &self.feature_kinds;
            let n_chunks = (n_workers * 4).min(n_new_pages).min(64);
            let base_p = n_new_pages / n_chunks;
            let rem_p = n_new_pages % n_chunks;
            let mut page_chunks: Vec<ChunkSlot<'_, SparseReservoirPage>> =
                Vec::with_capacity(n_chunks);
            let mut rest = new_pages.as_mut_slice();
            let mut offset = 0usize;
            for cid in 0..n_chunks {
                let len = base_p + usize::from(cid < rem_p);
                let (head, tail) = rest.split_at_mut(len);
                page_chunks.push(Mutex::new(Some((offset, head))));
                offset += len;
                rest = tail;
            }
            pool.for_each_dynamic(n_chunks, 1, |tid, range| {
                let mut stats = worker_stats[tid.min(n_workers - 1)]
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                for cid in range {
                    let taken = page_chunks[cid]
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .take();
                    if let Some((start_p, chunk)) = taken {
                        for (off, page) in chunk.iter_mut().enumerate() {
                            let r0 = (start_p + off) * SPARSE_PAGE_SLOTS;
                            if stats.first_err.as_ref().is_some_and(|(er, _, _)| r0 >= *er) {
                                break;
                            }
                            let tile_rows = (n_rows - r0).min(SPARSE_PAGE_SLOTS);
                            fill_fused_row_major_page(
                                page,
                                data,
                                r0,
                                tile_rows,
                                n_cols,
                                prev_total,
                                feature_kinds,
                                all_numerical,
                                context,
                                &mut stats,
                            );
                        }
                    }
                }
            });
            let mut earliest: Option<IndexedError> = None;
            for slot in &worker_stats {
                let mut stats = slot.lock().unwrap_or_else(|e| e.into_inner());
                merge_earliest_error(&mut earliest, stats.first_err.take());
            }
            if let Some((_, _, err)) = earliest {
                return Err(err);
            }
            for slot in &worker_stats {
                let stats = slot.lock().unwrap_or_else(|e| e.into_inner());
                for c in 0..n_cols {
                    self.global_missing_counts[c] += stats.missing[c];
                    self.global_zero_counts[c] += stats.zero[c];
                    self.global_cat_trackers[c].merge(&stats.trackers[c]);
                }
            }
        }

        if let ReservoirStorage::SparseRow { pages } = &mut self.storage {
            pages.extend(new_pages);
        }
        self.sampled_rows = prev_total + n_rows;
        self.total_rows = prev_total + n_rows;
        Ok(())
    }

    /// Single-pass fused validation, global-count accumulation, and cache-associativity-safe
    /// L1d-tiled transpose for page-aligned contiguous `ColMajor` fills into
    /// [`ReservoirStorage::SparseRow`].
    ///
    /// Eliminates both the redundant second read of the input matrix and single-threaded
    /// zero-initialization of dense pages while keeping `<= 4` source column streams active per
    /// inner loop so packed and power-of-2 strided column-major matrices execute at matched speed.
    #[allow(clippy::too_many_arguments)]
    fn push_col_major_fused_dense_pages<T: ReservoirFloat>(
        &mut self,
        data: &[T],
        n_rows: usize,
        n_cols: usize,
        col_stride: usize,
        pool: &ThreadPool,
        context: &'static str,
    ) -> Result<()> {
        let prev_total = self.total_rows;
        let n_new_pages = n_rows.div_ceil(SPARSE_PAGE_SLOTS);
        let mut new_pages: Vec<SparseReservoirPage> = (0..n_new_pages)
            .map(|_| SparseReservoirPage::new_empty(n_cols))
            .collect();
        let all_numerical = self
            .feature_kinds
            .iter()
            .all(|k| matches!(k, FeatureKind::Numerical));
        let run_parallel =
            pool.num_threads() > 1 && n_new_pages > 1 && n_rows * n_cols >= PARALLEL_CELL_THRESHOLD;

        if !run_parallel {
            let mut stats = BlockStats::new(&self.feature_kinds, self.config.max_bin);
            let mut tile_f32 = if T::IS_F32 {
                vec![0.0_f32; COL_MAJOR_FUSED_ROW_TILE * n_cols]
            } else {
                Vec::new()
            };
            let mut tile_f64 = if !T::IS_F32 {
                vec![0.0_f64; COL_MAJOR_FUSED_ROW_TILE * n_cols]
            } else {
                Vec::new()
            };
            for (p_idx, page) in new_pages.iter_mut().enumerate() {
                let r0 = p_idx * SPARSE_PAGE_SLOTS;
                let tile_rows = (n_rows - r0).min(SPARSE_PAGE_SLOTS);
                fill_fused_col_major_page(
                    page,
                    data,
                    r0,
                    tile_rows,
                    n_cols,
                    col_stride,
                    prev_total,
                    &self.feature_kinds,
                    all_numerical,
                    context,
                    &mut stats,
                    &mut tile_f32,
                    &mut tile_f64,
                );
                if stats.first_err.is_some() {
                    break;
                }
            }
            if let Some((_, _, err)) = stats.first_err.take() {
                return Err(err);
            }
            for c in 0..n_cols {
                self.global_missing_counts[c] += stats.missing[c];
                self.global_zero_counts[c] += stats.zero[c];
                self.global_cat_trackers[c].merge(&stats.trackers[c]);
            }
        } else {
            let n_workers = pool.num_threads().min(n_new_pages);
            type FusedColWorkerSlot = Mutex<(BlockStats, Vec<f32>, Vec<f64>)>;
            let worker_state: Vec<FusedColWorkerSlot> = (0..n_workers)
                .map(|_| {
                    let tf32 = if T::IS_F32 {
                        vec![0.0_f32; COL_MAJOR_FUSED_ROW_TILE * n_cols]
                    } else {
                        Vec::new()
                    };
                    let tf64 = if !T::IS_F32 {
                        vec![0.0_f64; COL_MAJOR_FUSED_ROW_TILE * n_cols]
                    } else {
                        Vec::new()
                    };
                    Mutex::new((
                        BlockStats::new(&self.feature_kinds, self.config.max_bin),
                        tf32,
                        tf64,
                    ))
                })
                .collect();
            let feature_kinds = &self.feature_kinds;
            let n_chunks = (n_workers * 4).min(n_new_pages).min(64);
            let base_p = n_new_pages / n_chunks;
            let rem_p = n_new_pages % n_chunks;
            let mut page_chunks: Vec<ChunkSlot<'_, SparseReservoirPage>> =
                Vec::with_capacity(n_chunks);
            let mut rest = new_pages.as_mut_slice();
            let mut offset = 0usize;
            for cid in 0..n_chunks {
                let len = base_p + usize::from(cid < rem_p);
                let (head, tail) = rest.split_at_mut(len);
                page_chunks.push(Mutex::new(Some((offset, head))));
                offset += len;
                rest = tail;
            }
            pool.for_each_dynamic(n_chunks, 1, |tid, range| {
                let mut guard = worker_state[tid.min(n_workers - 1)]
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                let (stats, tile_f32, tile_f64) = &mut *guard;
                for cid in range {
                    let taken = page_chunks[cid]
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .take();
                    if let Some((start_p, chunk)) = taken {
                        for (off, page) in chunk.iter_mut().enumerate() {
                            let r0 = (start_p + off) * SPARSE_PAGE_SLOTS;
                            if stats.first_err.as_ref().is_some_and(|(er, _, _)| r0 >= *er) {
                                break;
                            }
                            let tile_rows = (n_rows - r0).min(SPARSE_PAGE_SLOTS);
                            fill_fused_col_major_page(
                                page,
                                data,
                                r0,
                                tile_rows,
                                n_cols,
                                col_stride,
                                prev_total,
                                feature_kinds,
                                all_numerical,
                                context,
                                stats,
                                tile_f32,
                                tile_f64,
                            );
                        }
                    }
                }
            });
            let mut earliest: Option<IndexedError> = None;
            for slot in &worker_state {
                let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());
                merge_earliest_error(&mut earliest, guard.0.first_err.take());
            }
            if let Some((_, _, err)) = earliest {
                return Err(err);
            }
            for slot in &worker_state {
                let guard = slot.lock().unwrap_or_else(|e| e.into_inner());
                let stats = &guard.0;
                for c in 0..n_cols {
                    self.global_missing_counts[c] += stats.missing[c];
                    self.global_zero_counts[c] += stats.zero[c];
                    self.global_cat_trackers[c].merge(&stats.trackers[c]);
                }
            }
        }

        if let ReservoirStorage::SparseRow { pages } = &mut self.storage {
            pages.extend(new_pages);
        }
        self.sampled_rows = prev_total + n_rows;
        self.total_rows = prev_total + n_rows;
        Ok(())
    }

    // Keep both column kernels out of the row/column/CSR dispatch in push_pass1.
    #[inline(never)]
    pub(super) fn push_col_major_view<T: ReservoirFloat>(
        &mut self,
        view: MatRef<'_, T>,
        pool: &ThreadPool,
    ) -> Result<()> {
        const CTX: &str = "ReservoirSampler::push_col_major";
        let (n_rows, n_cols) = view.shape();
        self.validate_block_dims(n_rows, n_cols, CTX)?;
        let (data, col_stride) =
            view.try_strided_col_major()
                .ok_or_else(|| ArborError::InvalidData {
                    context: CTX,
                    reason: "expected contiguous, non-overlapping columns".to_string(),
                })?;
        // MatRef starts at the first logical row and omits the trailing gap.
        let logical_cells = n_rows * n_cols;
        let prev_total = self.total_rows;

        // Single-pass fused validate + global-stats + dense-page transpose for fresh page-aligned
        // contiguous fills (`prev_total + n_rows <= max_sample_rows`).
        if matches!(self.storage, ReservoirStorage::SparseRow { .. })
            && prev_total + n_rows <= self.max_sample_rows
            && prev_total.is_multiple_of(SPARSE_PAGE_SLOTS)
            && is_col_major_row_dense(data, col_stride, n_cols, 0)
        {
            return self
                .push_col_major_fused_dense_pages(data, n_rows, n_cols, col_stride, pool, CTX);
        }

        let run_parallel =
            pool.num_threads() > 1 && n_cols > 1 && logical_cells >= PARALLEL_CELL_THRESHOLD;

        if !run_parallel {
            // Later columns can only beat the first error at a strictly earlier row.
            let mut row_limit = n_rows;
            let mut earliest = None;
            for (c, &kind) in self.feature_kinds.iter().enumerate() {
                let col_start = c * col_stride;
                let col_slice = &data[col_start..col_start + row_limit];
                for (r, &raw) in col_slice.iter().enumerate() {
                    if let Err(err) = validate_cell(raw.to_f64(), kind, CTX, prev_total + r) {
                        row_limit = r;
                        earliest = Some(err);
                        break;
                    }
                }
            }
            if let Some(err) = earliest {
                return Err(err);
            }
            // Reduce locally so per-feature indexing stays outside the cell loop.
            for (c, &kind) in self.feature_kinds.iter().enumerate() {
                let col_start = c * col_stride;
                let col_slice = &data[col_start..col_start + n_rows];
                let mut missing = 0;
                let mut zero = 0;
                let tracker = &mut self.global_cat_trackers[c];
                for &raw in col_slice {
                    accumulate_validated_dense_cell(
                        raw.to_f64(),
                        kind,
                        &mut missing,
                        &mut zero,
                        tracker,
                    );
                }
                self.global_missing_counts[c] += missing;
                self.global_zero_counts[c] += zero;
            }
        } else {
            let mut col_stats: Vec<ColStats> = self
                .feature_kinds
                .iter()
                .map(|&kind| ColStats {
                    missing: 0,
                    zero: 0,
                    tracker: GlobalCatTracker::new(kind, self.config.max_bin),
                    first_err: None,
                })
                .collect();
            let feature_kinds = &self.feature_kinds;

            parallel_for_each_mut_chunk(pool, &mut col_stats, |start_c, chunk| {
                for (off, stats) in chunk.iter_mut().enumerate() {
                    let c = start_c + off;
                    let col_start = c * col_stride;
                    let col_slice = &data[col_start..col_start + n_rows];
                    let kind = feature_kinds[c];
                    // Rotate each column's starting row by a prime stride (`c * 521 mod n_rows`)
                    // so concurrent threads scanning power-of-2-strided columns never march in
                    // lockstep through identical L2/L3 cache sets.
                    let split_r = c.wrapping_mul(COL_PHASE_STRIDE_ROWS) % n_rows;
                    let res_hi = validate_and_accumulate_col_slice(
                        &col_slice[split_r..],
                        split_r,
                        prev_total,
                        kind,
                        CTX,
                        &mut stats.missing,
                        &mut stats.zero,
                        &mut stats.tracker,
                    );
                    let res_lo = if split_r > 0 {
                        validate_and_accumulate_col_slice(
                            &col_slice[..split_r],
                            0,
                            prev_total,
                            kind,
                            CTX,
                            &mut stats.missing,
                            &mut stats.zero,
                            &mut stats.tracker,
                        )
                    } else {
                        Ok(())
                    };
                    // `0..split_r` strictly precedes `split_r..n_rows`, preserving deterministic
                    // earliest-(row, col) error precedence regardless of `split_r`.
                    if let Err((r, err)) = res_lo {
                        stats.first_err = Some((r, c, err));
                    } else if let Err((r, err)) = res_hi {
                        stats.first_err = Some((r, c, err));
                    }
                }
            });

            let mut earliest: Option<IndexedError> = None;
            for stats in &mut col_stats {
                merge_earliest_error(&mut earliest, stats.first_err.take());
            }
            if let Some((_, _, err)) = earliest {
                return Err(err);
            }

            for (c, stats) in col_stats.iter().enumerate() {
                self.global_missing_counts[c] += stats.missing;
                self.global_zero_counts[c] += stats.zero;
                self.global_cat_trackers[c].merge(&stats.tracker);
            }
        }

        let (hits, new_sampled) = self.select_block_hits(n_rows);
        if !hits.is_empty() {
            let hit_count = hits.len();
            match &mut self.storage {
                ReservoirStorage::DenseCol { cols } => {
                    let parallel_fill =
                        pool.num_threads() > 1 && hit_count * n_cols >= PARALLEL_CELL_THRESHOLD;
                    let fill_cols = |start_c: usize, col_chunk: &mut [Vec<f64>]| {
                        for (off, col_buf) in col_chunk.iter_mut().enumerate() {
                            if col_buf.len() < new_sampled {
                                col_buf.resize(new_sampled, 0.0);
                            }
                            let c = start_c + off;
                            let col_start = c * col_stride;
                            let col_slice = &data[col_start..col_start + n_rows];
                            match &hits {
                                BlockHits::Empty => {}
                                BlockHits::Contiguous { start_slot, len } => {
                                    let dst = &mut col_buf[*start_slot..*start_slot + *len];
                                    let src = &col_slice[..*len];
                                    let split = if parallel_fill {
                                        c.wrapping_mul(COL_PHASE_STRIDE_ROWS) % *len
                                    } else {
                                        0
                                    };
                                    for (d, &raw) in
                                        dst[split..].iter_mut().zip(src[split..].iter())
                                    {
                                        *d = raw.canonical_f64();
                                    }
                                    for (d, &raw) in
                                        dst[..split].iter_mut().zip(src[..split].iter())
                                    {
                                        *d = raw.canonical_f64();
                                    }
                                }
                                BlockHits::Sampled(pairs) => {
                                    let split = if parallel_fill {
                                        c.wrapping_mul(COL_PHASE_STRIDE_ROWS) % pairs.len()
                                    } else {
                                        0
                                    };
                                    for &(slot, local_row) in &pairs[split..] {
                                        col_buf[slot] = col_slice[local_row].canonical_f64();
                                    }
                                    for &(slot, local_row) in &pairs[..split] {
                                        col_buf[slot] = col_slice[local_row].canonical_f64();
                                    }
                                }
                            }
                        }
                    };
                    if parallel_fill {
                        parallel_for_each_mut_chunk(pool, cols, fill_cols);
                    } else {
                        fill_cols(0, cols);
                    }
                }
                ReservoirStorage::SparseRow { pages } => {
                    let n_pages = new_sampled.div_ceil(SPARSE_PAGE_SLOTS);
                    if pages.len() < n_pages {
                        // Push lightweight empty shells on the caller thread so dense page
                        // buffers allocate and initialize in parallel inside `update_pages`.
                        pages.resize_with(n_pages, || SparseReservoirPage::new_empty(n_cols));
                    }
                    let update_pages = |start_p: usize, page_chunk: &mut [SparseReservoirPage]| {
                        for (off, page) in page_chunk.iter_mut().enumerate() {
                            let p_idx = start_p + off;
                            let base_slot = p_idx * SPARSE_PAGE_SLOTS;
                            let target_len = (new_sampled - base_slot).min(SPARSE_PAGE_SLOTS);
                            let end_slot = base_slot + target_len;
                            match &hits {
                                BlockHits::Empty => page.ensure_len(target_len),
                                BlockHits::Contiguous { start_slot, len } => {
                                    let ov_start = (*start_slot).max(base_slot);
                                    let ov_end = (*start_slot + *len).min(end_slot);
                                    if ov_start < ov_end {
                                        page.update_from_col_major_contiguous(
                                            base_slot,
                                            target_len,
                                            ov_start,
                                            ov_start - *start_slot,
                                            ov_end - ov_start,
                                            data,
                                            col_stride,
                                            n_cols,
                                        );
                                    } else {
                                        page.ensure_len(target_len);
                                    }
                                }
                                BlockHits::Sampled(pairs) => {
                                    let lo = pairs.partition_point(|&(s, _)| s < base_slot);
                                    let hi = pairs.partition_point(|&(s, _)| s < end_slot);
                                    if lo < hi {
                                        page.update_from_col_major(
                                            base_slot,
                                            target_len,
                                            &pairs[lo..hi],
                                            data,
                                            col_stride,
                                            n_cols,
                                        );
                                    } else {
                                        page.ensure_len(target_len);
                                    }
                                }
                            }
                        }
                    };
                    if pool.num_threads() > 1 && hit_count * n_cols >= PARALLEL_CELL_THRESHOLD {
                        parallel_for_each_mut_chunk(pool, pages, update_pages);
                    } else {
                        update_pages(0, pages);
                    }
                }
            }
        }
        self.sampled_rows = new_sampled;
        self.total_rows = prev_total + n_rows;
        Ok(())
    }

    fn push_csr<T: ReservoirFloat>(
        &mut self,
        n_rows: usize,
        n_cols: usize,
        indptr: &[usize],
        indices: &[u32],
        values: &[T],
        pool: &ThreadPool,
    ) -> Result<()> {
        const CTX: &str = "ReservoirSampler::push_csr";
        self.validate_block_dims(n_rows, n_cols, CTX)?;
        let view =
            CsrView::try_new(n_rows, n_cols, indptr, indices, values).map_err(
                |error| match error {
                    ArborError::ShapeMismatch {
                        expected, actual, ..
                    } => ArborError::ShapeMismatch {
                        context: CTX,
                        expected,
                        actual,
                    },
                    ArborError::InvalidData { reason, .. } => ArborError::InvalidData {
                        context: CTX,
                        reason,
                    },
                    other => other,
                },
            )?;
        self.push_csr_view(view, pool)
    }

    pub(super) fn push_csr_view<T: ReservoirFloat>(
        &mut self,
        view: CsrView<'_, T>,
        pool: &ThreadPool,
    ) -> Result<()> {
        const CTX: &str = "ReservoirSampler::push_csr";
        let (n_rows, n_cols) = (view.n_rows(), view.n_cols());
        self.validate_block_dims(n_rows, n_cols, CTX)?;
        let (indptr, indices, values) = (view.indptr(), view.indices(), view.values());
        let base = view.base_offset();
        let prev_total = self.total_rows;
        let run_parallel = pool.num_threads() > 1 && values.len() >= PARALLEL_CELL_THRESHOLD;

        let mut block_non_zero_or_missing = vec![0usize; n_cols];
        if !run_parallel {
            // Read-only validation first for strong error atomicity.
            for r in 0..n_rows {
                let start = indptr[r] - base;
                let end = indptr[r + 1] - base;
                let global_row = prev_total + r;
                for k in start..end {
                    let col = indices[k];
                    validate_cell(
                        values[k].to_f64(),
                        self.feature_kinds[col as usize],
                        CTX,
                        global_row,
                    )?;
                }
            }
            // Infallible stats accumulation.
            for r in 0..n_rows {
                let start = indptr[r] - base;
                let end = indptr[r + 1] - base;
                for k in start..end {
                    let c = indices[k] as usize;
                    accumulate_validated_csr_cell(
                        values[k].to_f64(),
                        self.feature_kinds[c],
                        &mut self.global_missing_counts[c],
                        &mut block_non_zero_or_missing[c],
                        &mut self.global_cat_trackers[c],
                    );
                }
            }
            for (z_slot, &nz) in self
                .global_zero_counts
                .iter_mut()
                .zip(block_non_zero_or_missing.iter())
            {
                *z_slot += n_rows - nz;
            }
        } else {
            let n_parts = pool.num_threads().min(n_rows);
            let mut partials: Vec<BlockStats> = (0..n_parts)
                .map(|_| BlockStats::new(&self.feature_kinds, self.config.max_bin))
                .collect();
            let base_rows = n_rows / n_parts;
            let rem_rows = n_rows % n_parts;
            let feature_kinds = &self.feature_kinds;

            parallel_for_each_mut_chunk(pool, &mut partials, |part_idx, chunk| {
                for (off, stats) in chunk.iter_mut().enumerate() {
                    let p = part_idx + off;
                    let start_r = p * base_rows + p.min(rem_rows);
                    let len_r = base_rows + usize::from(p < rem_rows);
                    'rows: for r in start_r..(start_r + len_r) {
                        let start = indptr[r] - base;
                        let end = indptr[r + 1] - base;
                        let global_row = prev_total + r;
                        for k in start..end {
                            let c = indices[k] as usize;
                            let val = values[k].to_f64();
                            if let Err(err) = validate_cell(val, feature_kinds[c], CTX, global_row)
                            {
                                stats.first_err = Some((r, c, err));
                                break 'rows;
                            }
                            accumulate_validated_csr_cell(
                                val,
                                feature_kinds[c],
                                &mut stats.missing[c],
                                &mut stats.zero[c],
                                &mut stats.trackers[c],
                            );
                        }
                    }
                }
            });

            let mut earliest: Option<IndexedError> = None;
            for part in &mut partials {
                merge_earliest_error(&mut earliest, part.first_err.take());
            }
            if let Some((_, _, err)) = earliest {
                return Err(err);
            }

            for part in &partials {
                for c in 0..n_cols {
                    self.global_missing_counts[c] += part.missing[c];
                    block_non_zero_or_missing[c] += part.zero[c];
                    self.global_cat_trackers[c].merge(&part.trackers[c]);
                }
            }
            for (z_slot, &nz) in self
                .global_zero_counts
                .iter_mut()
                .zip(block_non_zero_or_missing.iter())
            {
                *z_slot += n_rows - nz;
            }
        }

        // Validation succeeded — switch to SparseRow if needed and apply Algorithm R updates.
        self.ensure_sparse_storage();
        let (hits, new_sampled) = self.select_block_hits(n_rows);
        if !hits.is_empty()
            && let ReservoirStorage::SparseRow { pages } = &mut self.storage
        {
            let n_pages = new_sampled.div_ceil(SPARSE_PAGE_SLOTS);
            if pages.len() < n_pages {
                pages.resize_with(n_pages, || SparseReservoirPage::new_empty(n_cols));
            }
            let update_pages = |start_p: usize, page_chunk: &mut [SparseReservoirPage]| {
                for (off, page) in page_chunk.iter_mut().enumerate() {
                    let p_idx = start_p + off;
                    let base_slot = p_idx * SPARSE_PAGE_SLOTS;
                    let target_len = (new_sampled - base_slot).min(SPARSE_PAGE_SLOTS);
                    let end_slot = base_slot + target_len;
                    match &hits {
                        BlockHits::Empty => page.ensure_len(target_len),
                        BlockHits::Contiguous { start_slot, len } => {
                            let ov_start = (*start_slot).max(base_slot);
                            let ov_end = (*start_slot + *len).min(end_slot);
                            if ov_start < ov_end {
                                page.update_from_csr_contiguous(
                                    base_slot,
                                    target_len,
                                    ov_start,
                                    ov_start - *start_slot,
                                    ov_end - ov_start,
                                    view,
                                );
                            } else {
                                page.ensure_len(target_len);
                            }
                        }
                        BlockHits::Sampled(pairs) => {
                            let lo = pairs.partition_point(|&(s, _)| s < base_slot);
                            let hi = pairs.partition_point(|&(s, _)| s < end_slot);
                            if lo < hi {
                                page.update_from_csr(base_slot, target_len, &pairs[lo..hi], view);
                            } else {
                                page.ensure_len(target_len);
                            }
                        }
                    }
                }
            };
            if pool.num_threads() > 1 && values.len() >= PARALLEL_CELL_THRESHOLD {
                parallel_for_each_mut_chunk(pool, pages, update_pages);
            } else {
                update_pages(0, pages);
            }
        }

        self.sampled_rows = new_sampled;
        self.total_rows = prev_total + n_rows;
        Ok(())
    }
}

struct BlockStats {
    missing: Vec<usize>,
    /// Holds zero counts for dense blocks, or non-zero-or-missing counts for CSR blocks.
    zero: Vec<usize>,
    trackers: Vec<GlobalCatTracker>,
    first_err: Option<IndexedError>,
}

impl BlockStats {
    fn new(feature_kinds: &[FeatureKind], max_bin: u16) -> Self {
        let n = feature_kinds.len();
        Self {
            missing: vec![0usize; n],
            zero: vec![0usize; n],
            trackers: feature_kinds
                .iter()
                .map(|&k| GlobalCatTracker::new(k, max_bin))
                .collect(),
            first_err: None,
        }
    }
}

struct ColStats {
    missing: usize,
    zero: usize,
    tracker: GlobalCatTracker,
    first_err: Option<IndexedError>,
}

/// Returns `true` iff row `row_idx` of a row-major block has `>= 50%` non-zero/missing entries.
#[inline]
fn is_row_major_row_dense<T: ReservoirFloat>(data: &[T], n_cols: usize, row_idx: usize) -> bool {
    let row = &data[row_idx * n_cols..(row_idx + 1) * n_cols];
    let mut nnz = 0usize;
    for &raw in row {
        if raw.is_nan_native() || !raw.is_zero_native() {
            nnz += 1;
        }
    }
    nnz.saturating_mul(2) >= n_cols
}

/// Returns `true` iff row `row_idx` of a column-major block has `>= 50%` non-zero/missing entries.
#[inline]
fn is_col_major_row_dense<T: ReservoirFloat>(
    data: &[T],
    col_stride: usize,
    n_cols: usize,
    row_idx: usize,
) -> bool {
    let mut nnz = 0usize;
    for c in 0..n_cols {
        let raw = data[c * col_stride + row_idx];
        if raw.is_nan_native() || !raw.is_zero_native() {
            nnz += 1;
        }
    }
    nnz.saturating_mul(2) >= n_cols
}

/// Fused single-pass validation, global-count accumulation, and dense page fill for one
/// row-major page `[r0 .. r0 + tile_rows)`.
#[allow(clippy::too_many_arguments)]
fn fill_fused_row_major_page<T: ReservoirFloat>(
    page: &mut SparseReservoirPage,
    data: &[T],
    r0: usize,
    tile_rows: usize,
    n_cols: usize,
    prev_total: usize,
    feature_kinds: &[FeatureKind],
    all_numerical: bool,
    context: &'static str,
    stats: &mut BlockStats,
) {
    let total_elems = tile_rows * n_cols;
    if T::IS_F32 {
        let mut values = Vec::with_capacity(total_elems);
        for lr in 0..tile_rows {
            let r = r0 + lr;
            let row = &data[r * n_cols..(r + 1) * n_cols];
            let global_row = prev_total + r;
            if all_numerical {
                for (c, &raw) in row.iter().enumerate() {
                    if raw.is_infinite_native() {
                        merge_earliest_error(
                            &mut stats.first_err,
                            Some((
                                r,
                                c,
                                ArborError::InvalidFloat {
                                    context,
                                    index: global_row,
                                    value: raw.to_f64(),
                                },
                            )),
                        );
                        return;
                    }
                    if raw.is_nan_native() {
                        stats.missing[c] += 1;
                    } else if raw.is_zero_native() {
                        stats.zero[c] += 1;
                    }
                    values.push(raw.canonical_f32());
                }
            } else {
                for (c, &raw) in row.iter().enumerate() {
                    let val = raw.to_f64();
                    if let Err(err) = validate_cell(val, feature_kinds[c], context, global_row) {
                        merge_earliest_error(&mut stats.first_err, Some((r, c, err)));
                        return;
                    }
                    accumulate_validated_dense_cell(
                        val,
                        feature_kinds[c],
                        &mut stats.missing[c],
                        &mut stats.zero[c],
                        &mut stats.trackers[c],
                    );
                    values.push(raw.canonical_f32());
                }
            }
        }
        *page = SparseReservoirPage::DenseF32 {
            n_cols,
            len: tile_rows,
            values,
        };
    } else {
        let mut values = Vec::with_capacity(total_elems);
        for lr in 0..tile_rows {
            let r = r0 + lr;
            let row = &data[r * n_cols..(r + 1) * n_cols];
            let global_row = prev_total + r;
            if all_numerical {
                for (c, &raw) in row.iter().enumerate() {
                    if raw.is_infinite_native() {
                        merge_earliest_error(
                            &mut stats.first_err,
                            Some((
                                r,
                                c,
                                ArborError::InvalidFloat {
                                    context,
                                    index: global_row,
                                    value: raw.to_f64(),
                                },
                            )),
                        );
                        return;
                    }
                    if raw.is_nan_native() {
                        stats.missing[c] += 1;
                    } else if raw.is_zero_native() {
                        stats.zero[c] += 1;
                    }
                    values.push(raw.canonical_f64());
                }
            } else {
                for (c, &raw) in row.iter().enumerate() {
                    let val = raw.to_f64();
                    if let Err(err) = validate_cell(val, feature_kinds[c], context, global_row) {
                        merge_earliest_error(&mut stats.first_err, Some((r, c, err)));
                        return;
                    }
                    accumulate_validated_dense_cell(
                        val,
                        feature_kinds[c],
                        &mut stats.missing[c],
                        &mut stats.zero[c],
                        &mut stats.trackers[c],
                    );
                    values.push(raw.canonical_f64());
                }
            }
        }
        *page = SparseReservoirPage::Dense {
            n_cols,
            len: tile_rows,
            values,
        };
    }
}

/// Validates, counts, and canonicalizes one contiguous numerical column sub-slice `[r_start .. +len)`
/// while writing column `col_idx` into a strided L1d row-major `f32` tile buffer.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn fused_validate_num_col_to_tile_f32<T: ReservoirFloat>(
    col_slice: &[T],
    r_start: usize,
    prev_total: usize,
    col_idx: usize,
    n_cols: usize,
    context: &'static str,
    missing: &mut usize,
    zero: &mut usize,
    tile: &mut [f32],
    first_err: &mut Option<IndexedError>,
) {
    let mut loc_m = 0usize;
    let mut loc_z = 0usize;
    for (i, &raw) in col_slice.iter().enumerate() {
        if raw.is_infinite_native() {
            merge_earliest_error(
                first_err,
                Some((
                    r_start + i,
                    col_idx,
                    ArborError::InvalidFloat {
                        context,
                        index: prev_total + r_start + i,
                        value: raw.to_f64(),
                    },
                )),
            );
            return;
        }
        if raw.is_nan_native() {
            loc_m += 1;
        } else if raw.is_zero_native() {
            loc_z += 1;
        }
        tile[i * n_cols + col_idx] = raw.canonical_f32();
    }
    *missing += loc_m;
    *zero += loc_z;
}

/// Validates, counts, and canonicalizes one contiguous numerical column sub-slice `[r_start .. +len)`
/// while writing column `col_idx` into a strided L1d row-major `f64` tile buffer.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn fused_validate_num_col_to_tile_f64<T: ReservoirFloat>(
    col_slice: &[T],
    r_start: usize,
    prev_total: usize,
    col_idx: usize,
    n_cols: usize,
    context: &'static str,
    missing: &mut usize,
    zero: &mut usize,
    tile: &mut [f64],
    first_err: &mut Option<IndexedError>,
) {
    let mut loc_m = 0usize;
    let mut loc_z = 0usize;
    for (i, &raw) in col_slice.iter().enumerate() {
        if raw.is_infinite_native() {
            merge_earliest_error(
                first_err,
                Some((
                    r_start + i,
                    col_idx,
                    ArborError::InvalidFloat {
                        context,
                        index: prev_total + r_start + i,
                        value: raw.to_f64(),
                    },
                )),
            );
            return;
        }
        if raw.is_nan_native() {
            loc_m += 1;
        } else if raw.is_zero_native() {
            loc_z += 1;
        }
        tile[i * n_cols + col_idx] = raw.canonical_f64();
    }
    *missing += loc_m;
    *zero += loc_z;
}

/// Fused single-pass validation, global-count accumulation, and `16 × 4` L1d-tiled transpose for
/// one column-major page `[r0 .. r0 + tile_rows)`.
#[allow(clippy::too_many_arguments)]
fn fill_fused_col_major_page<T: ReservoirFloat>(
    page: &mut SparseReservoirPage,
    data: &[T],
    r0: usize,
    tile_rows: usize,
    n_cols: usize,
    col_stride: usize,
    prev_total: usize,
    feature_kinds: &[FeatureKind],
    all_numerical: bool,
    context: &'static str,
    stats: &mut BlockStats,
    tile_f32: &mut [f32],
    tile_f64: &mut [f64],
) {
    let total_elems = tile_rows * n_cols;
    if T::IS_F32 {
        let mut values = Vec::with_capacity(total_elems);
        let mut r_sub = 0usize;
        while r_sub < tile_rows {
            let sub_rows = (tile_rows - r_sub).min(COL_MAJOR_FUSED_ROW_TILE);
            let src_r = r0 + r_sub;
            let mut sub_err: Option<IndexedError> = None;

            if all_numerical {
                let mut c0 = 0usize;
                while c0 + COL_MAJOR_PAGE_COL_TILE <= n_cols {
                    let col0 = &data[c0 * col_stride + src_r..c0 * col_stride + src_r + sub_rows];
                    let col1 = &data
                        [(c0 + 1) * col_stride + src_r..(c0 + 1) * col_stride + src_r + sub_rows];
                    let col2 = &data
                        [(c0 + 2) * col_stride + src_r..(c0 + 2) * col_stride + src_r + sub_rows];
                    let col3 = &data
                        [(c0 + 3) * col_stride + src_r..(c0 + 3) * col_stride + src_r + sub_rows];
                    let mut m0 = 0usize;
                    let mut m1 = 0usize;
                    let mut m2 = 0usize;
                    let mut m3 = 0usize;
                    let mut z0 = 0usize;
                    let mut z1 = 0usize;
                    let mut z2 = 0usize;
                    let mut z3 = 0usize;
                    let mut any_bad = false;
                    for i in 0..sub_rows {
                        let a = col0[i];
                        let b = col1[i];
                        let c = col2[i];
                        let d = col3[i];
                        if a.is_infinite_native()
                            || b.is_infinite_native()
                            || c.is_infinite_native()
                            || d.is_infinite_native()
                        {
                            any_bad = true;
                            break;
                        }
                        if a.is_nan_native() {
                            m0 += 1;
                        } else if a.is_zero_native() {
                            z0 += 1;
                        }
                        if b.is_nan_native() {
                            m1 += 1;
                        } else if b.is_zero_native() {
                            z1 += 1;
                        }
                        if c.is_nan_native() {
                            m2 += 1;
                        } else if c.is_zero_native() {
                            z2 += 1;
                        }
                        if d.is_nan_native() {
                            m3 += 1;
                        } else if d.is_zero_native() {
                            z3 += 1;
                        }
                        let off = i * n_cols + c0;
                        tile_f32[off] = a.canonical_f32();
                        tile_f32[off + 1] = b.canonical_f32();
                        tile_f32[off + 2] = c.canonical_f32();
                        tile_f32[off + 3] = d.canonical_f32();
                    }
                    if any_bad {
                        for dc in 0..COL_MAJOR_PAGE_COL_TILE {
                            let c = c0 + dc;
                            let cs =
                                &data[c * col_stride + src_r..c * col_stride + src_r + sub_rows];
                            fused_validate_num_col_to_tile_f32(
                                cs,
                                src_r,
                                prev_total,
                                c,
                                n_cols,
                                context,
                                &mut stats.missing[c],
                                &mut stats.zero[c],
                                tile_f32,
                                &mut sub_err,
                            );
                        }
                    } else {
                        stats.missing[c0] += m0;
                        stats.missing[c0 + 1] += m1;
                        stats.missing[c0 + 2] += m2;
                        stats.missing[c0 + 3] += m3;
                        stats.zero[c0] += z0;
                        stats.zero[c0 + 1] += z1;
                        stats.zero[c0 + 2] += z2;
                        stats.zero[c0 + 3] += z3;
                    }
                    c0 += COL_MAJOR_PAGE_COL_TILE;
                }
                while c0 < n_cols {
                    let cs = &data[c0 * col_stride + src_r..c0 * col_stride + src_r + sub_rows];
                    fused_validate_num_col_to_tile_f32(
                        cs,
                        src_r,
                        prev_total,
                        c0,
                        n_cols,
                        context,
                        &mut stats.missing[c0],
                        &mut stats.zero[c0],
                        tile_f32,
                        &mut sub_err,
                    );
                    c0 += 1;
                }
            } else {
                for (c, &kind) in feature_kinds.iter().enumerate() {
                    let cs = &data[c * col_stride + src_r..c * col_stride + src_r + sub_rows];
                    for (i, &raw) in cs.iter().enumerate() {
                        let val = raw.to_f64();
                        let r = src_r + i;
                        if let Err(err) = validate_cell(val, kind, context, prev_total + r) {
                            merge_earliest_error(&mut sub_err, Some((r, c, err)));
                            break;
                        }
                        accumulate_validated_dense_cell(
                            val,
                            kind,
                            &mut stats.missing[c],
                            &mut stats.zero[c],
                            &mut stats.trackers[c],
                        );
                        tile_f32[i * n_cols + c] = raw.canonical_f32();
                    }
                }
            }

            if sub_err.is_some() {
                merge_earliest_error(&mut stats.first_err, sub_err);
                return;
            }
            values.extend_from_slice(&tile_f32[..sub_rows * n_cols]);
            r_sub += sub_rows;
        }
        *page = SparseReservoirPage::DenseF32 {
            n_cols,
            len: tile_rows,
            values,
        };
    } else {
        let mut values = Vec::with_capacity(total_elems);
        let mut r_sub = 0usize;
        while r_sub < tile_rows {
            let sub_rows = (tile_rows - r_sub).min(COL_MAJOR_FUSED_ROW_TILE);
            let src_r = r0 + r_sub;
            let mut sub_err: Option<IndexedError> = None;

            if all_numerical {
                let mut c0 = 0usize;
                while c0 + COL_MAJOR_PAGE_COL_TILE <= n_cols {
                    let col0 = &data[c0 * col_stride + src_r..c0 * col_stride + src_r + sub_rows];
                    let col1 = &data
                        [(c0 + 1) * col_stride + src_r..(c0 + 1) * col_stride + src_r + sub_rows];
                    let col2 = &data
                        [(c0 + 2) * col_stride + src_r..(c0 + 2) * col_stride + src_r + sub_rows];
                    let col3 = &data
                        [(c0 + 3) * col_stride + src_r..(c0 + 3) * col_stride + src_r + sub_rows];
                    let mut m0 = 0usize;
                    let mut m1 = 0usize;
                    let mut m2 = 0usize;
                    let mut m3 = 0usize;
                    let mut z0 = 0usize;
                    let mut z1 = 0usize;
                    let mut z2 = 0usize;
                    let mut z3 = 0usize;
                    let mut any_bad = false;
                    for i in 0..sub_rows {
                        let a = col0[i];
                        let b = col1[i];
                        let c = col2[i];
                        let d = col3[i];
                        if a.is_infinite_native()
                            || b.is_infinite_native()
                            || c.is_infinite_native()
                            || d.is_infinite_native()
                        {
                            any_bad = true;
                            break;
                        }
                        if a.is_nan_native() {
                            m0 += 1;
                        } else if a.is_zero_native() {
                            z0 += 1;
                        }
                        if b.is_nan_native() {
                            m1 += 1;
                        } else if b.is_zero_native() {
                            z1 += 1;
                        }
                        if c.is_nan_native() {
                            m2 += 1;
                        } else if c.is_zero_native() {
                            z2 += 1;
                        }
                        if d.is_nan_native() {
                            m3 += 1;
                        } else if d.is_zero_native() {
                            z3 += 1;
                        }
                        let off = i * n_cols + c0;
                        tile_f64[off] = a.canonical_f64();
                        tile_f64[off + 1] = b.canonical_f64();
                        tile_f64[off + 2] = c.canonical_f64();
                        tile_f64[off + 3] = d.canonical_f64();
                    }
                    if any_bad {
                        for dc in 0..COL_MAJOR_PAGE_COL_TILE {
                            let c = c0 + dc;
                            let cs =
                                &data[c * col_stride + src_r..c * col_stride + src_r + sub_rows];
                            fused_validate_num_col_to_tile_f64(
                                cs,
                                src_r,
                                prev_total,
                                c,
                                n_cols,
                                context,
                                &mut stats.missing[c],
                                &mut stats.zero[c],
                                tile_f64,
                                &mut sub_err,
                            );
                        }
                    } else {
                        stats.missing[c0] += m0;
                        stats.missing[c0 + 1] += m1;
                        stats.missing[c0 + 2] += m2;
                        stats.missing[c0 + 3] += m3;
                        stats.zero[c0] += z0;
                        stats.zero[c0 + 1] += z1;
                        stats.zero[c0 + 2] += z2;
                        stats.zero[c0 + 3] += z3;
                    }
                    c0 += COL_MAJOR_PAGE_COL_TILE;
                }
                while c0 < n_cols {
                    let cs = &data[c0 * col_stride + src_r..c0 * col_stride + src_r + sub_rows];
                    fused_validate_num_col_to_tile_f64(
                        cs,
                        src_r,
                        prev_total,
                        c0,
                        n_cols,
                        context,
                        &mut stats.missing[c0],
                        &mut stats.zero[c0],
                        tile_f64,
                        &mut sub_err,
                    );
                    c0 += 1;
                }
            } else {
                for (c, &kind) in feature_kinds.iter().enumerate() {
                    let cs = &data[c * col_stride + src_r..c * col_stride + src_r + sub_rows];
                    for (i, &raw) in cs.iter().enumerate() {
                        let val = raw.to_f64();
                        let r = src_r + i;
                        if let Err(err) = validate_cell(val, kind, context, prev_total + r) {
                            merge_earliest_error(&mut sub_err, Some((r, c, err)));
                            break;
                        }
                        accumulate_validated_dense_cell(
                            val,
                            kind,
                            &mut stats.missing[c],
                            &mut stats.zero[c],
                            &mut stats.trackers[c],
                        );
                        tile_f64[i * n_cols + c] = raw.canonical_f64();
                    }
                }
            }

            if sub_err.is_some() {
                merge_earliest_error(&mut stats.first_err, sub_err);
                return;
            }
            values.extend_from_slice(&tile_f64[..sub_rows * n_cols]);
            r_sub += sub_rows;
        }
        *page = SparseReservoirPage::Dense {
            n_cols,
            len: tile_rows,
            values,
        };
    }
}

/// Validates and accumulates a contiguous column sub-slice `[row_base .. row_base + slice.len()]`
/// with `FeatureKind` hoisted outside the inner loop.
#[inline]
#[allow(clippy::too_many_arguments)]
fn validate_and_accumulate_col_slice<T: ReservoirFloat>(
    slice: &[T],
    row_base: usize,
    prev_total: usize,
    kind: FeatureKind,
    context: &'static str,
    missing_count: &mut usize,
    zero_count: &mut usize,
    tracker: &mut GlobalCatTracker,
) -> core::result::Result<(), (usize, ArborError)> {
    let mut loc_missing = 0usize;
    let mut loc_zero = 0usize;
    match kind {
        FeatureKind::Numerical => {
            for (i, &raw) in slice.iter().enumerate() {
                if raw.is_infinite_native() {
                    return Err((
                        row_base + i,
                        ArborError::InvalidFloat {
                            context,
                            index: prev_total + row_base + i,
                            value: raw.to_f64(),
                        },
                    ));
                }
                if raw.is_nan_native() {
                    loc_missing += 1;
                } else if raw.is_zero_native() {
                    loc_zero += 1;
                }
            }
        }
        FeatureKind::Categorical { cardinality } => {
            for (i, &raw) in slice.iter().enumerate() {
                let val = raw.to_f64();
                let global_row = prev_total + row_base + i;
                if let Err(err) =
                    validate_categorical_training_value(val, cardinality, context, global_row)
                {
                    return Err((row_base + i, err));
                }
                let v = canonicalize_f64(val);
                if v.is_nan() || v < 0.0 {
                    loc_missing += 1;
                } else if v == 0.0 {
                    loc_zero += 1;
                } else {
                    tracker.mark_positive(v as u32);
                }
            }
        }
    }
    *missing_count += loc_missing;
    *zero_count += loc_zero;
    Ok(())
}

#[inline]
fn validate_cell(
    val: f64,
    kind: FeatureKind,
    context: &'static str,
    global_row: usize,
) -> Result<()> {
    match kind {
        FeatureKind::Numerical => {
            if val.is_infinite() {
                return Err(ArborError::InvalidFloat {
                    context,
                    index: global_row,
                    value: val,
                });
            }
            Ok(())
        }
        FeatureKind::Categorical { cardinality } => {
            let _ = validate_categorical_training_value(val, cardinality, context, global_row)?;
            Ok(())
        }
    }
}

#[inline]
fn accumulate_validated_dense_cell(
    val: f64,
    kind: FeatureKind,
    missing_count: &mut usize,
    zero_count: &mut usize,
    tracker: &mut GlobalCatTracker,
) {
    let v = canonicalize_f64(val);
    match kind {
        FeatureKind::Numerical => {
            if v.is_nan() {
                *missing_count += 1;
            } else if v == 0.0 {
                *zero_count += 1;
            }
        }
        FeatureKind::Categorical { .. } => {
            if v.is_nan() || v < 0.0 {
                *missing_count += 1;
            } else if v == 0.0 {
                *zero_count += 1;
            } else {
                tracker.mark_positive(v as u32);
            }
        }
    }
}

#[inline]
fn accumulate_validated_csr_cell(
    val: f64,
    kind: FeatureKind,
    missing_count: &mut usize,
    non_zero_or_missing_count: &mut usize,
    tracker: &mut GlobalCatTracker,
) {
    let v = canonicalize_f64(val);
    match kind {
        FeatureKind::Numerical => {
            if v.is_nan() {
                *missing_count += 1;
                *non_zero_or_missing_count += 1;
            } else if v != 0.0 {
                *non_zero_or_missing_count += 1;
            }
        }
        FeatureKind::Categorical { .. } => {
            if v.is_nan() || v < 0.0 {
                *missing_count += 1;
                *non_zero_or_missing_count += 1;
            } else if v > 0.0 {
                *non_zero_or_missing_count += 1;
                tracker.mark_positive(v as u32);
            }
        }
    }
}

struct ReservoirShardCsc {
    col_offsets: Vec<usize>,
    vals: Vec<f64>,
    missing: Vec<usize>,
}

#[allow(clippy::too_many_arguments)]
fn fit_single_column_from_dense_pages(
    pages: &[SparseReservoirPage],
    col: usize,
    kind: FeatureKind,
    global_missing: usize,
    global_zero: usize,
    global_tracker: &GlobalCatTracker,
    ctx: &ColumnFitContext<'_>,
    f_buf: &mut Vec<f64>,
    c_buf: &mut Vec<u32>,
) -> Result<BinMapper> {
    let total_rows = ctx.total_rows;
    let sampled_rows = ctx.sampled_rows;
    let config = ctx.config;
    match kind {
        FeatureKind::Numerical => {
            f_buf.clear();
            let mut sampled_nan = 0usize;
            for page in pages {
                match page {
                    SparseReservoirPage::DenseF32 {
                        n_cols,
                        len,
                        values,
                    } => {
                        let stride = *n_cols;
                        for r in 0..*len {
                            let v = f64::from(values[r * stride + col]);
                            if v.is_nan() {
                                sampled_nan += 1;
                            } else if v != 0.0 {
                                f_buf.push(v);
                            }
                        }
                    }
                    SparseReservoirPage::Dense {
                        n_cols,
                        len,
                        values,
                    } => {
                        let stride = *n_cols;
                        for r in 0..*len {
                            let v = values[r * stride + col];
                            if v.is_nan() {
                                sampled_nan += 1;
                            } else if v != 0.0 {
                                f_buf.push(v);
                            }
                        }
                    }
                    SparseReservoirPage::Sparse { .. } => {}
                }
            }
            let sampled_zero = sampled_rows - sampled_nan - f_buf.len();
            BinMapper::fit_numerical_from_sample(
                NumericalSampleStats {
                    total_rows,
                    global_nan_count: global_missing,
                    sampled_rows,
                    sampled_nan_count: sampled_nan,
                    sampled_zero_count: sampled_zero,
                    sampled_non_zero: f_buf.as_mut_slice(),
                },
                config,
            )
        }
        FeatureKind::Categorical { cardinality } => {
            c_buf.clear();
            let mut sampled_missing = 0usize;
            for page in pages {
                match page {
                    SparseReservoirPage::DenseF32 {
                        n_cols,
                        len,
                        values,
                    } => {
                        let stride = *n_cols;
                        for r in 0..*len {
                            let v = f64::from(values[r * stride + col]);
                            if v.is_nan() || v < 0.0 {
                                sampled_missing += 1;
                            } else if v > 0.0 {
                                c_buf.push(v as u32);
                            }
                        }
                    }
                    SparseReservoirPage::Dense {
                        n_cols,
                        len,
                        values,
                    } => {
                        let stride = *n_cols;
                        for r in 0..*len {
                            let v = values[r * stride + col];
                            if v.is_nan() || v < 0.0 {
                                sampled_missing += 1;
                            } else if v > 0.0 {
                                c_buf.push(v as u32);
                            }
                        }
                    }
                    SparseReservoirPage::Sparse { .. } => {}
                }
            }
            let sampled_zero = sampled_rows - sampled_missing - c_buf.len();
            let global_coverage = if sampled_rows == total_rows {
                GlobalCatCoverage::Complete
            } else {
                global_tracker.coverage(global_zero)
            };
            BinMapper::fit_categorical_from_sample(
                CategoricalSampleStats {
                    cardinality,
                    total_rows,
                    global_missing_count: global_missing,
                    sampled_rows,
                    sampled_missing_count: sampled_missing,
                    sampled_zero_count: sampled_zero,
                    sampled_non_zero_cats: c_buf.as_mut_slice(),
                    global_coverage,
                },
                config,
            )
        }
    }
}

fn build_reservoir_shard_csc(
    pages: &[SparseReservoirPage],
    feature_kinds: &[FeatureKind],
) -> ReservoirShardCsc {
    let n_features = feature_kinds.len();
    let mut missing = vec![0usize; n_features];
    let mut nz = vec![0usize; n_features];

    for page in pages {
        match page {
            SparseReservoirPage::DenseF32 {
                n_cols,
                len,
                values,
            } => {
                let nc = *n_cols;
                for r in 0..*len {
                    let row = &values[r * nc..(r + 1) * nc];
                    for (c, &raw) in row.iter().enumerate() {
                        let v = f64::from(raw);
                        match feature_kinds[c] {
                            FeatureKind::Numerical => {
                                if v.is_nan() {
                                    missing[c] += 1;
                                } else if v != 0.0 {
                                    nz[c] += 1;
                                }
                            }
                            FeatureKind::Categorical { .. } => {
                                if v.is_nan() || v < 0.0 {
                                    missing[c] += 1;
                                } else if v > 0.0 {
                                    nz[c] += 1;
                                }
                            }
                        }
                    }
                }
            }
            SparseReservoirPage::Dense {
                n_cols,
                len,
                values,
            } => {
                let nc = *n_cols;
                for r in 0..*len {
                    let row = &values[r * nc..(r + 1) * nc];
                    for (c, &v) in row.iter().enumerate() {
                        match feature_kinds[c] {
                            FeatureKind::Numerical => {
                                if v.is_nan() {
                                    missing[c] += 1;
                                } else if v != 0.0 {
                                    nz[c] += 1;
                                }
                            }
                            FeatureKind::Categorical { .. } => {
                                if v.is_nan() || v < 0.0 {
                                    missing[c] += 1;
                                } else if v > 0.0 {
                                    nz[c] += 1;
                                }
                            }
                        }
                    }
                }
            }
            SparseReservoirPage::Sparse {
                ranges, entries, ..
            } => {
                for &(off, cnt) in ranges {
                    let start = off as usize;
                    let end = start + (cnt as usize);
                    for &(col_u32, v) in &entries[start..end] {
                        let c = col_u32 as usize;
                        match feature_kinds[c] {
                            FeatureKind::Numerical => {
                                if v.is_nan() {
                                    missing[c] += 1;
                                } else if v != 0.0 {
                                    nz[c] += 1;
                                }
                            }
                            FeatureKind::Categorical { .. } => {
                                if v.is_nan() || v < 0.0 {
                                    missing[c] += 1;
                                } else if v > 0.0 {
                                    nz[c] += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let mut col_offsets = Vec::with_capacity(n_features + 1);
    col_offsets.push(0);
    let mut running = 0usize;
    for &cnt in &nz {
        running += cnt;
        col_offsets.push(running);
    }

    let mut vals = vec![0.0_f64; running];
    let mut cursors = col_offsets[..n_features].to_vec();

    for page in pages {
        match page {
            SparseReservoirPage::DenseF32 {
                n_cols,
                len,
                values,
            } => {
                let nc = *n_cols;
                for r in 0..*len {
                    let row = &values[r * nc..(r + 1) * nc];
                    for (c, &raw) in row.iter().enumerate() {
                        let v = f64::from(raw);
                        let keep = match feature_kinds[c] {
                            FeatureKind::Numerical => !v.is_nan() && v != 0.0,
                            FeatureKind::Categorical { .. } => !v.is_nan() && v > 0.0,
                        };
                        if keep {
                            let dst = cursors[c];
                            vals[dst] = v;
                            cursors[c] = dst + 1;
                        }
                    }
                }
            }
            SparseReservoirPage::Dense {
                n_cols,
                len,
                values,
            } => {
                let nc = *n_cols;
                for r in 0..*len {
                    let row = &values[r * nc..(r + 1) * nc];
                    for (c, &v) in row.iter().enumerate() {
                        let keep = match feature_kinds[c] {
                            FeatureKind::Numerical => !v.is_nan() && v != 0.0,
                            FeatureKind::Categorical { .. } => !v.is_nan() && v > 0.0,
                        };
                        if keep {
                            let dst = cursors[c];
                            vals[dst] = v;
                            cursors[c] = dst + 1;
                        }
                    }
                }
            }
            SparseReservoirPage::Sparse {
                ranges, entries, ..
            } => {
                for &(off, cnt) in ranges {
                    let start = off as usize;
                    let end = start + (cnt as usize);
                    for &(col_u32, v) in &entries[start..end] {
                        let c = col_u32 as usize;
                        let keep = match feature_kinds[c] {
                            FeatureKind::Numerical => !v.is_nan() && v != 0.0,
                            FeatureKind::Categorical { .. } => !v.is_nan() && v > 0.0,
                        };
                        if keep {
                            let dst = cursors[c];
                            vals[dst] = v;
                            cursors[c] = dst + 1;
                        }
                    }
                }
            }
        }
    }

    ReservoirShardCsc {
        col_offsets,
        vals,
        missing,
    }
}

struct ColumnFitContext<'a> {
    total_rows: usize,
    sampled_rows: usize,
    config: &'a BinningConfig,
}

fn fit_single_column(
    kind: FeatureKind,
    input: ColFitInput,
    global_missing: usize,
    global_zero: usize,
    global_tracker: &GlobalCatTracker,
    ctx: &ColumnFitContext<'_>,
) -> Result<BinMapper> {
    let total_rows = ctx.total_rows;
    let sampled_rows = ctx.sampled_rows;
    let config = ctx.config;
    match (kind, input) {
        (FeatureKind::Numerical, ColFitInput::DenseCol { mut values }) => {
            let mut sampled_nan = 0usize;
            let mut sampled_zero = 0usize;
            let mut write = 0usize;
            for read in 0..values.len() {
                let v = values[read];
                if v.is_nan() {
                    sampled_nan += 1;
                } else if v == 0.0 {
                    sampled_zero += 1;
                } else {
                    values[write] = v;
                    write += 1;
                }
            }
            values.truncate(write);
            BinMapper::fit_numerical_from_sample(
                NumericalSampleStats {
                    total_rows,
                    global_nan_count: global_missing,
                    sampled_rows,
                    sampled_nan_count: sampled_nan,
                    sampled_zero_count: sampled_zero,
                    sampled_non_zero: &mut values,
                },
                config,
            )
        }
        (
            FeatureKind::Numerical,
            ColFitInput::SparseNumerical {
                mut non_zero,
                sampled_nan,
            },
        ) => {
            let sampled_zero = sampled_rows - sampled_nan - non_zero.len();
            BinMapper::fit_numerical_from_sample(
                NumericalSampleStats {
                    total_rows,
                    global_nan_count: global_missing,
                    sampled_rows,
                    sampled_nan_count: sampled_nan,
                    sampled_zero_count: sampled_zero,
                    sampled_non_zero: &mut non_zero,
                },
                config,
            )
        }
        (FeatureKind::Categorical { cardinality }, ColFitInput::DenseCol { values }) => {
            let mut sampled_missing = 0usize;
            let mut sampled_zero = 0usize;
            let mut non_zero_cats = Vec::new();
            for v in values {
                if v.is_nan() || v < 0.0 {
                    sampled_missing += 1;
                } else if v == 0.0 {
                    sampled_zero += 1;
                } else {
                    non_zero_cats.push(v as u32);
                }
            }
            let global_coverage = if sampled_rows == total_rows {
                GlobalCatCoverage::Complete
            } else {
                global_tracker.coverage(global_zero)
            };
            BinMapper::fit_categorical_from_sample(
                CategoricalSampleStats {
                    cardinality,
                    total_rows,
                    global_missing_count: global_missing,
                    sampled_rows,
                    sampled_missing_count: sampled_missing,
                    sampled_zero_count: sampled_zero,
                    sampled_non_zero_cats: &mut non_zero_cats,
                    global_coverage,
                },
                config,
            )
        }
        (
            FeatureKind::Categorical { cardinality },
            ColFitInput::SparseCategorical {
                mut non_zero_cats,
                sampled_missing,
            },
        ) => {
            let sampled_zero = sampled_rows - sampled_missing - non_zero_cats.len();
            let global_coverage = if sampled_rows == total_rows {
                GlobalCatCoverage::Complete
            } else {
                global_tracker.coverage(global_zero)
            };
            BinMapper::fit_categorical_from_sample(
                CategoricalSampleStats {
                    cardinality,
                    total_rows,
                    global_missing_count: global_missing,
                    sampled_rows,
                    sampled_missing_count: sampled_missing,
                    sampled_zero_count: sampled_zero,
                    sampled_non_zero_cats: &mut non_zero_cats,
                    global_coverage,
                },
                config,
            )
        }
        _ => Err(ArborError::InvalidData {
            context: "ReservoirSampler::finish",
            reason: "internal feature kind / reservoir bucket mismatch".to_string(),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::views::test_helpers::{dense_to_col_major, dense_to_csr};

    fn build_mixed_matrix(n_rows: usize, seed: u64) -> (Vec<FeatureKind>, Vec<f32>) {
        // 6 diverse columns:
        // 0: continuous numerical with ~5% NaNs and -0.0s
        // 1: numerical constructed with most_freq_bin != default_bin & sparse_rate >= 0.7 (85% value 5.0, 15% 0.0)
        // 2: all-NaN numerical
        // 3: constant numerical (7.5)
        // 4: categorical (cardinality 12) with -0.0, 0.0, rare & missing (< 0 / NaN)
        // 5: high-cardinality sparse categorical (cardinality 1_000_000) with codes 0, 500_000, 999_999
        let kinds = vec![
            FeatureKind::Numerical,
            FeatureKind::Numerical,
            FeatureKind::Numerical,
            FeatureKind::Numerical,
            FeatureKind::Categorical { cardinality: 12 },
            FeatureKind::Categorical {
                cardinality: 1_000_000,
            },
        ];
        let n_cols = kinds.len();
        let mut rng = Xoshiro256PlusPlus::from_seed(seed);
        let mut data = vec![0.0f32; n_rows * n_cols];

        for r in 0..n_rows {
            let u0 = rng.next_f64();
            data[r * n_cols] = if u0 < 0.05 {
                f32::NAN
            } else if u0 < 0.15 {
                -0.0
            } else if u0 < 0.25 {
                0.0
            } else {
                ((rng.next_f64() - 0.5) * 100.0) as f32
            };

            // Col 1: 85% equal to 5.0, 10% equal to 0.0, 5% equal to -2.0.
            // Ensures most_freq_bin (bin of 5.0) != default_bin (bin of 0.0) and sparse_rate >= 0.7!
            let u1 = rng.next_f64();
            data[r * n_cols + 1] = if u1 < 0.85 {
                5.0
            } else if u1 < 0.95 {
                0.0
            } else {
                -2.0
            };

            // Col 2: all-NaN
            data[r * n_cols + 2] = f32::NAN;

            // Col 3: constant
            data[r * n_cols + 3] = 7.5;

            // Col 4: categorical 0..12 with missing
            let u4 = rng.next_f64();
            data[r * n_cols + 4] = if u4 < 0.04 {
                f32::NAN
            } else if u4 < 0.08 {
                -1.0
            } else if u4 < 0.20 {
                -0.0
            } else {
                (rng.next_u64() % 8) as f32
            };

            // Col 5: high-code categorical (exact in f32: 0, 500_000, 999_999 < 2^24)
            let u5 = rng.next_f64();
            data[r * n_cols + 5] = if u5 < 0.75 {
                0.0
            } else if u5 < 0.90 {
                500_000.0
            } else {
                999_999.0
            };
        }

        (kinds, data)
    }

    #[test]
    fn t01_reservoir_rejects_infinities_across_row_col_csr_and_preserves_state_on_error() {
        let kinds = vec![
            FeatureKind::Numerical,
            FeatureKind::Categorical { cardinality: 8 },
        ];
        let cfg = BinningConfig::default();
        let pool = ThreadPool::new(2).unwrap();

        for (col_idx, _kind) in kinds.iter().enumerate() {
            for inf_val in [f64::INFINITY, f64::NEG_INFINITY] {
                for row_pos in [0usize, 5usize, 9usize] {
                    let n_rows = 10;
                    let n_cols = 2;
                    let mut rm = vec![0.0f64; n_rows * n_cols];
                    rm[row_pos * n_cols + col_idx] = inf_val;

                    // Push 1 valid prefix row first to verify global_row index reporting & atomicity.
                    let mut s_rm = ReservoirSampler::try_new(kinds.clone(), cfg, 7).unwrap();
                    s_rm.push_row_major_f64(&[1.0, 2.0], 1, 2, &pool).unwrap();
                    let err = s_rm
                        .push_row_major_f64(&rm, n_rows, n_cols, &pool)
                        .unwrap_err();
                    assert!(matches!(
                        err,
                        ArborError::InvalidFloat { index, value, .. }
                            if index == 1 + row_pos && value == inf_val
                    ));
                    assert_eq!(s_rm.total_rows(), 1);
                    assert_eq!(s_rm.sampled_rows(), 1);

                    // Col-major
                    let cm = dense_to_col_major(&rm, n_rows, n_cols);
                    let mut s_cm = ReservoirSampler::try_new(kinds.clone(), cfg, 7).unwrap();
                    s_cm.push_col_major_f64(&[1.0, 2.0], 1, 2, &pool).unwrap();
                    let err_cm = s_cm
                        .push_col_major_f64(&cm, n_rows, n_cols, &pool)
                        .unwrap_err();
                    assert!(matches!(
                        err_cm,
                        ArborError::InvalidFloat { index, value, .. }
                            if index == 1 + row_pos && value == inf_val
                    ));
                    assert_eq!(s_cm.total_rows(), 1);

                    // CSR
                    let rm_f32: Vec<f32> = rm.iter().map(|&v| v as f32).collect();
                    let (indptr, indices, values) = dense_to_csr(&rm_f32, n_rows, n_cols);
                    let mut s_csr = ReservoirSampler::try_new(kinds.clone(), cfg, 7).unwrap();
                    s_csr.push_row_major_f64(&[1.0, 2.0], 1, 2, &pool).unwrap();
                    let err_csr = s_csr
                        .push_csr_f32(n_rows, n_cols, &indptr, &indices, &values, &pool)
                        .unwrap_err();
                    assert!(matches!(
                        err_csr,
                        ArborError::InvalidFloat { index, value, .. }
                            if index == 1 + row_pos && value == inf_val
                    ));
                    assert_eq!(s_csr.total_rows(), 1);
                }
            }
        }
    }

    #[test]
    fn t07_unsampled_nan_and_unsampled_rare_category_allocate_missing_bin() {
        #[cfg(miri)]
        const N: usize = 512;
        #[cfg(miri)]
        const K: usize = 32;
        #[cfg(not(miri))]
        const N: usize = 50_000;
        #[cfg(not(miri))]
        const K: usize = 512;

        let seed = 2026_u64;
        // Determine a row index in K..N that Algorithm R does NOT select for this (seed, K, N).
        let mut probe_rng = Xoshiro256PlusPlus::from_seed(seed).fork_stream(RESERVOIR_STREAM_ID);
        let mut in_reservoir = vec![false; N];
        for flag in in_reservoir.iter_mut().take(K) {
            *flag = true;
        }
        let mut slots: Vec<usize> = (0..K).collect();
        for global_row in K..N {
            let slot = probe_rng.next_usize_below(global_row + 1);
            if slot < K {
                in_reservoir[slots[slot]] = false;
                slots[slot] = global_row;
                in_reservoir[global_row] = true;
            }
        }
        let unsampled_row = (K..N)
            .find(|&r| !in_reservoir[r])
            .expect("must have at least one unsampled row");

        let cfg = BinningConfig {
            max_bin: 32,
            min_data_in_bin: 3,
            subsample_for_bin: K,
            ..BinningConfig::default()
        };

        // 1. Numerical: single NaN on unsampled_row MUST still allocate missing_bin!
        let mut num_col: Vec<f64> = (0..N).map(|i| (i % 64) as f64).collect();
        num_col[unsampled_row] = f64::NAN;
        let pool = ThreadPool::new(2).unwrap();
        let mut sampler =
            ReservoirSampler::try_new(vec![FeatureKind::Numerical], cfg, seed).unwrap();
        sampler.push_col_major_f64(&num_col, N, 1, &pool).unwrap();
        assert_eq!(sampler.global_missing_counts(), &[1]);
        let mappers = sampler.finish(&pool).unwrap();
        let m_num = &mappers[0];
        assert!(m_num.has_missing());
        assert_eq!(m_num.missing_bin(), Some(m_num.num_bins() - 1));
        assert_eq!(
            m_num
                .value_to_bin_training(f64::NAN, unsampled_row)
                .unwrap(),
            m_num.num_bins() - 1
        );

        // Also check BinMapper::fit_column_sampled matches bit-for-bit!
        let m_direct =
            BinMapper::fit_column_sampled(&num_col, FeatureKind::Numerical, &cfg, seed).unwrap();
        assert_eq!(*m_num, m_direct);

        // 2. Categorical: single valid rare category on unsampled_row MUST allocate missing_bin
        // so Pass-2 quantization succeeds without error, whereas complete coverage allocates none!
        let cat_kind = FeatureKind::Categorical { cardinality: 100 };
        let mut cat_col: Vec<f64> = (0..N).map(|i| ((i % 3) + 1) as f64).collect();
        cat_col[unsampled_row] = 99.0; // unsampled valid category
        let m_cat = BinMapper::fit_column_sampled(&cat_col, cat_kind, &cfg, seed).unwrap();
        assert!(m_cat.has_missing());
        assert_eq!(
            m_cat.value_to_bin_training(99.0, unsampled_row).unwrap(),
            m_cat.missing_bin().unwrap()
        );

        // Same with single unsampled 0.0 category!
        cat_col[unsampled_row] = 0.0;
        let m_cat_zero = BinMapper::fit_column_sampled(&cat_col, cat_kind, &cfg, seed).unwrap();
        assert!(m_cat_zero.has_missing());
        assert_eq!(
            m_cat_zero
                .value_to_bin_training(0.0, unsampled_row)
                .unwrap(),
            m_cat_zero.missing_bin().unwrap()
        );

        // When ALL global categories {1, 2, 3} are present in the sample and no NaNs exist:
        cat_col[unsampled_row] = 1.0;
        let m_cat_clean = BinMapper::fit_column_sampled(&cat_col, cat_kind, &cfg, seed).unwrap();
        assert!(!m_cat_clean.has_missing());
        assert_eq!(m_cat_clean.missing_bin(), None);
        assert_eq!(m_cat_clean.num_bins(), 3);
    }

    #[test]
    fn t09_streaming_invariance_triad_threads_chunks_and_formats() {
        #[cfg(miri)]
        const N: usize = 320;
        #[cfg(miri)]
        const K: usize = 128;
        #[cfg(not(miri))]
        const N: usize = 4_500;
        #[cfg(not(miri))]
        const K: usize = 1_024;

        let (kinds, rm_f32) = build_mixed_matrix(N, 0xABCD_1234);
        let n_cols = kinds.len();
        let rm_f64: Vec<f64> = rm_f32.iter().map(|&v| f64::from(v)).collect();
        let cm_f32 = dense_to_col_major(&rm_f32, N, n_cols);
        let cm_f64 = dense_to_col_major(&rm_f64, N, n_cols);
        let (indptr, indices, csr_f32) = dense_to_csr(&rm_f32, N, n_cols);
        let csr_f64: Vec<f64> = csr_f32.iter().map(|&v| f64::from(v)).collect();

        let cfg = BinningConfig {
            max_bin: 32,
            min_data_in_bin: 3,
            subsample_for_bin: K,
            sparse_threshold: 0.7,
            ..BinningConfig::default()
        };
        let seed = 999_u64;

        // Baseline: 1T RowMajor f32 single chunk.
        let pool1 = ThreadPool::new(1).unwrap();
        let mut s_base = ReservoirSampler::try_new(kinds.clone(), cfg, seed).unwrap();
        assert!(!s_base.is_sparse_storage());
        s_base
            .push_row_major_f32(&rm_f32, N, n_cols, &pool1)
            .unwrap();
        let baseline = s_base.finish(&pool1).unwrap();

        // Verify col 1 specifically exercises `most_freq_bin != default_bin && sparse_rate >= 0.7`!
        let m1 = &baseline[1];
        assert_ne!(m1.most_freq_bin(), m1.default_bin());
        assert!(m1.sparse_rate() >= 0.7);
        assert!(baseline[2].is_trivial() && baseline[2].has_missing());
        assert!(baseline[3].is_trivial() && !baseline[3].has_missing());

        // 1. Thread-count invariance (1T == 2T == 4T [== 8T non-Miri]).
        #[cfg(miri)]
        let thread_counts = [2usize, 4usize];
        #[cfg(not(miri))]
        let thread_counts = [2usize, 4usize, 8usize];
        for &nt in &thread_counts {
            let pool = ThreadPool::new(nt).unwrap();
            let mut s_rm = ReservoirSampler::try_new(kinds.clone(), cfg, seed).unwrap();
            s_rm.push_row_major_f32(&rm_f32, N, n_cols, &pool).unwrap();
            assert_eq!(s_rm.finish(&pool).unwrap(), baseline, "RM 1T != {nt}T");

            let mut s_cm = ReservoirSampler::try_new(kinds.clone(), cfg, seed).unwrap();
            s_cm.push_col_major_f32(&cm_f32, N, n_cols, &pool).unwrap();
            assert_eq!(s_cm.finish(&pool).unwrap(), baseline, "CM 1T != {nt}T");

            let mut s_csr = ReservoirSampler::try_new(kinds.clone(), cfg, seed).unwrap();
            s_csr
                .push_csr_f32(N, n_cols, &indptr, &indices, &csr_f32, &pool)
                .unwrap();
            assert!(s_csr.is_sparse_storage());
            assert_eq!(s_csr.finish(&pool).unwrap(), baseline, "CSR 1T != {nt}T");
        }

        // 2. Chunk-size invariance across RowMajor, ColMajor, CSR (with non-zero indptr[0]!),
        // and mixed Dense -> CSR format switching mid-stream.
        #[cfg(miri)]
        let chunk_sizes = [1usize, 13usize, 64usize, N];
        #[cfg(not(miri))]
        let chunk_sizes = [1usize, 13usize, 256usize, 4_096usize, N];
        let pool4 = ThreadPool::new(4).unwrap();
        for &chunk in &chunk_sizes {
            let mut s_rm = ReservoirSampler::try_new(kinds.clone(), cfg, seed).unwrap();
            let mut s_cm = ReservoirSampler::try_new(kinds.clone(), cfg, seed).unwrap();
            let mut s_csr = ReservoirSampler::try_new(kinds.clone(), cfg, seed).unwrap();
            let mut s_mix = ReservoirSampler::try_new(kinds.clone(), cfg, seed).unwrap();

            let mut r0 = 0usize;
            let mut block_idx = 0usize;
            while r0 < N {
                let r1 = (r0 + chunk).min(N);
                let len = r1 - r0;
                let rm_slice = &rm_f64[r0 * n_cols..r1 * n_cols];
                s_rm.push_row_major_f64(rm_slice, len, n_cols, &pool4)
                    .unwrap();

                // Zero-copy strided ColMajor row sub-block!
                s_cm.push_col_major_strided_f32(&cm_f32, len, n_cols, N, r0, &pool4)
                    .unwrap();

                // Sliced CSR with non-zero indptr[0] base offset!
                let base = indptr[r0];
                let end = indptr[r1];
                s_csr
                    .push_csr_f64(
                        len,
                        n_cols,
                        &indptr[r0..=r1],
                        &indices[base..end],
                        &csr_f64[base..end],
                        &pool4,
                    )
                    .unwrap();

                // Alternate dense and CSR chunks to test live DenseCol -> SparseRow transition.
                if block_idx.is_multiple_of(2) {
                    s_mix
                        .push_col_major_strided_f64(&cm_f64, len, n_cols, N, r0, &pool4)
                        .unwrap();
                } else {
                    s_mix
                        .push_csr_f64(
                            len,
                            n_cols,
                            &indptr[r0..=r1],
                            &indices[base..end],
                            &csr_f64[base..end],
                            &pool4,
                        )
                        .unwrap();
                }

                r0 = r1;
                block_idx += 1;
            }
            assert_eq!(s_rm.finish(&pool4).unwrap(), baseline, "RM chunk={chunk}");
            assert_eq!(s_cm.finish(&pool4).unwrap(), baseline, "CM chunk={chunk}");
            assert_eq!(s_csr.finish(&pool4).unwrap(), baseline, "CSR chunk={chunk}");
            assert_eq!(s_mix.finish(&pool4).unwrap(), baseline, "Mix chunk={chunk}");
        }

        // 3. Explicit ColMajor f64 parity.
        let mut s_cm64 = ReservoirSampler::try_new(kinds, cfg, seed).unwrap();
        s_cm64
            .push_col_major_f64(&cm_f64, N, n_cols, &pool4)
            .unwrap();
        assert_eq!(s_cm64.finish(&pool4).unwrap(), baseline);
    }

    #[test]
    fn packed_and_sliced_f32_columns_match_row_major_samples_bit_for_bit() {
        const P: usize = 4;
        const N: usize = PARALLEL_CELL_THRESHOLD / P + 3;
        let rows: Vec<f32> = (0..N * P)
            .map(|i| match i % 37 {
                0 => f32::NAN,
                1 => 0.0,
                2 => -0.0,
                3 => f32::from_bits(1),
                _ => i as f32,
            })
            .collect();
        let cols = dense_to_col_major(&rows, N, P);
        // Any read of the padding during validation must fail.
        let mut padded = vec![f32::INFINITY; (N + 4) * P];
        let (src_cols, _) = cols.as_chunks::<N>();
        let (dst_cols, _) = padded.as_chunks_mut::<{ N + 4 }>();
        for (src, dst) in src_cols.iter().zip(dst_cols) {
            dst[2..2 + N].copy_from_slice(src);
        }
        let packed = MatRef::from_col_major_slice(&cols, N, P).unwrap();
        let sliced = MatRef::from_col_major_slice(&padded, N + 4, P)
            .unwrap()
            .subrows(2, N)
            .unwrap();
        let cfg = BinningConfig::default().with_subsample_for_bin(N / 8);
        let empty = ReservoirSampler::try_new(vec![FeatureKind::Numerical; P], cfg, 42).unwrap();
        let pool1 = ThreadPool::new(1).unwrap();
        let pool4 = ThreadPool::new(4).unwrap();
        let mut expected = empty.clone();
        expected.push_row_major_f32(&rows, N, P, &pool1).unwrap();
        let sample_bits = |s: &ReservoirSampler| {
            let ReservoirStorage::DenseCol { cols } = &s.storage else {
                panic!("expected dense reservoir");
            };
            cols.iter()
                .flatten()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        };
        for pool in [&pool1, &pool4] {
            for view in [packed, sliced] {
                let mut actual = empty.clone();
                actual.push_col_major_view(view, pool).unwrap();
                assert_eq!(
                    actual.global_missing_counts(),
                    expected.global_missing_counts()
                );
                assert_eq!(actual.global_zero_counts(), expected.global_zero_counts());
                assert_eq!(actual.rng, expected.rng);
                assert_eq!(sample_bits(&actual), sample_bits(&expected));
            }
        }
    }

    #[test]
    fn adaptive_sparse_reservoir_triggers_above_32mib_budget() {
        // K * F = 200_000 * 32 = 6,400,000 > MAX_DENSE_RESERVOIR_CELLS (4,194,304)
        let n_cols = 32;
        let kinds = vec![FeatureKind::Numerical; n_cols];
        let cfg = BinningConfig {
            subsample_for_bin: 200_000,
            ..BinningConfig::default()
        };
        let mut sampler = ReservoirSampler::try_new(kinds, cfg, 42).unwrap();
        assert!(sampler.is_sparse_storage());

        // Push a tiny dense block; must remain in SparseRow without ever allocating 200k*32*8B!
        let n_rows = 16;
        let mut data = vec![0.0f64; n_rows * n_cols];
        for r in 0..n_rows {
            data[r * n_cols + (r % n_cols)] = (r + 1) as f64;
        }
        let pool = ThreadPool::new(2).unwrap();
        sampler
            .push_row_major_f64(&data, n_rows, n_cols, &pool)
            .unwrap();
        assert!(sampler.is_sparse_storage());
        let mappers = sampler.finish(&pool).unwrap();
        assert_eq!(mappers.len(), n_cols);
    }

    #[test]
    fn reservoir_algorithm_r_inclusion_probabilities_are_unbiased() {
        const N: usize = 60;
        const K: usize = 10;
        #[cfg(miri)]
        const TRIALS: usize = 120;
        #[cfg(not(miri))]
        const TRIALS: usize = 6_000;

        let mut inclusion = [0usize; N];
        for trial in 0..TRIALS {
            let mut rng =
                Xoshiro256PlusPlus::from_seed(trial as u64).fork_stream(RESERVOIR_STREAM_ID);
            let mut slots = [0usize; K];
            for (i, slot) in slots.iter_mut().enumerate() {
                *slot = i;
            }
            for global_row in K..N {
                let s = rng.next_usize_below(global_row + 1);
                if s < K {
                    slots[s] = global_row;
                }
            }
            for &row in &slots {
                inclusion[row] += 1;
            }
        }

        let expected = (TRIALS as f64) * (K as f64) / (N as f64);
        let std_dev = (expected * (1.0 - (K as f64) / (N as f64))).sqrt();
        // 5-sigma bound per row catches any systematic LCG/index bias while avoiding flakes.
        let tol = 5.0 * std_dev;
        for (row, &cnt) in inclusion.iter().enumerate() {
            let diff = ((cnt as f64) - expected).abs();
            assert!(
                diff <= tol,
                "row {row} inclusion count {cnt} deviated from expected {expected:.1} by {diff:.1} (> {tol:.1})"
            );
        }
    }

    #[test]
    fn csr_and_empty_error_validation_contracts() {
        let pool = ThreadPool::new(1).unwrap();
        let cfg = BinningConfig::default();
        let kinds = vec![FeatureKind::Numerical; 4];

        // Empty finish rejected.
        let empty = ReservoirSampler::try_new(kinds.clone(), cfg, 1).unwrap();
        assert!(matches!(
            empty.finish(&pool),
            Err(ArborError::InvalidData { .. })
        ));

        let mut sampler = ReservoirSampler::try_new(kinds, cfg, 1).unwrap();
        // Unsorted column indices [3, 1].
        assert!(matches!(
            sampler.push_csr_f32(1, 4, &[0, 2], &[3, 1], &[1.0, 2.0], &pool),
            Err(ArborError::InvalidData { .. })
        ));
        // Duplicate column indices [2, 2].
        assert!(matches!(
            sampler.push_csr_f32(1, 4, &[0, 2], &[2, 2], &[1.0, 2.0], &pool),
            Err(ArborError::InvalidData { .. })
        ));
        // Out-of-bounds column index 4 >= n_cols.
        assert!(matches!(
            sampler.push_csr_f32(1, 4, &[0, 1], &[4], &[1.0], &pool),
            Err(ArborError::InvalidData { .. })
        ));
        // Non-monotonic indptr.
        assert!(matches!(
            sampler.push_csr_f32(2, 4, &[0, 2, 1], &[0, 1], &[1.0, 2.0], &pool),
            Err(ArborError::InvalidData { .. })
        ));
        // Wrong n_cols.
        assert!(matches!(
            sampler.push_row_major_f32(&[1.0, 2.0], 1, 2, &pool),
            Err(ArborError::ShapeMismatch { .. })
        ));
        // Zero rows.
        assert!(matches!(
            sampler.push_row_major_f32(&[], 0, 4, &pool),
            Err(ArborError::InvalidData { .. })
        ));
        // Invalid strided ColMajor bounds.
        assert!(matches!(
            sampler.push_col_major_strided_f32(&[0.0; 16], 3, 4, 4, 2, &pool),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            sampler.push_col_major_strided_f64(&[0.0; 12], 2, 4, 4, 0, &pool),
            Err(ArborError::ShapeMismatch { .. })
        ));
        assert_eq!(sampler.total_rows(), 0);
    }

    #[test]
    fn csr_all_zero_and_explicit_negative_zero_match_dense() {
        let pool = ThreadPool::new(2).unwrap();
        let kinds = vec![
            FeatureKind::Numerical,
            FeatureKind::Categorical { cardinality: 8 },
        ];
        let cfg = BinningConfig::default();

        // All-zero CSR block (indptr with non-zero base offset [7, 7, 7, 7, 7]).
        let mut s_csr_zero = ReservoirSampler::try_new(kinds.clone(), cfg, 11).unwrap();
        s_csr_zero
            .push_csr_f64(4, 2, &[7, 7, 7, 7, 7], &[], &[], &pool)
            .unwrap();
        let mut s_dense_zero = ReservoirSampler::try_new(kinds.clone(), cfg, 11).unwrap();
        s_dense_zero
            .push_row_major_f64(&[-0.0; 8], 4, 2, &pool)
            .unwrap();
        assert_eq!(
            s_csr_zero.global_zero_counts(),
            s_dense_zero.global_zero_counts()
        );
        assert_eq!(
            s_csr_zero.finish(&pool).unwrap(),
            s_dense_zero.finish(&pool).unwrap()
        );

        // Explicit -0.0 and +0.0 stored inside CSR values must equal omitted zeros.
        let mut s_explicit = ReservoirSampler::try_new(kinds.clone(), cfg, 12).unwrap();
        s_explicit
            .push_csr_f64(
                4,
                2,
                &[0, 2, 4, 6, 8],
                &[0, 1, 0, 1, 0, 1, 0, 1],
                &[-0.0, -0.0, 0.0, 0.0, 1.0, 2.0, 1.0, 2.0],
                &pool,
            )
            .unwrap();
        let mut s_omitted = ReservoirSampler::try_new(kinds, cfg, 12).unwrap();
        s_omitted
            .push_csr_f64(
                4,
                2,
                &[0, 0, 0, 2, 4],
                &[0, 1, 0, 1],
                &[1.0, 2.0, 1.0, 2.0],
                &pool,
            )
            .unwrap();
        assert_eq!(
            s_explicit.global_zero_counts(),
            s_omitted.global_zero_counts()
        );
        assert_eq!(
            s_explicit.finish(&pool).unwrap(),
            s_omitted.finish(&pool).unwrap()
        );
    }

    #[test]
    fn high_cardinality_capped_set_tracks_unsampled_and_overflow_categories() {
        let pool = ThreadPool::new(2).unwrap();
        let kind = FeatureKind::Categorical {
            cardinality: u32::MAX,
        };
        let cfg = BinningConfig {
            max_bin: 4,
            min_data_in_bin: 2,
            subsample_for_bin: 16,
            ..BinningConfig::default()
        };
        let seed = 77_u64;

        // Find an unsampled row for N = 128, K = 16.
        let mut probe_rng = Xoshiro256PlusPlus::from_seed(seed).fork_stream(RESERVOIR_STREAM_ID);
        let mut in_res = [false; 128];
        for flag in in_res.iter_mut().take(16) {
            *flag = true;
        }
        let mut slots: Vec<usize> = (0..16).collect();
        for global_row in 16..128 {
            let s = probe_rng.next_usize_below(global_row + 1);
            if s < 16 {
                in_res[slots[s]] = false;
                slots[s] = global_row;
                in_res[global_row] = true;
            }
        }
        let unsampled: Vec<usize> = (16..128).filter(|&r| !in_res[r]).collect();

        // Case 1: ExactCount branch (3 global cats, 2 sampled, 1 unsampled u32::MAX - 1).
        let mut col = vec![100_000.0; 128];
        for (i, v) in col.iter_mut().enumerate() {
            if i % 2 == 1 {
                *v = 200_000.0;
            }
        }
        col[unsampled[0]] = f64::from(u32::MAX - 1);
        let mut s1 = ReservoirSampler::try_new(vec![kind], cfg, seed).unwrap();
        s1.push_col_major_f64(&col, 128, 1, &pool).unwrap();
        let m1 = s1.finish(&pool).unwrap();
        assert!(m1[0].has_missing());
        assert_eq!(
            m1[0]
                .value_to_bin_training(f64::from(u32::MAX - 1), unsampled[0])
                .unwrap(),
            m1[0].missing_bin().unwrap()
        );

        // Case 2: Overflowed branch (> max_bin distinct global categories on unsampled rows).
        for (k, &row) in unsampled.iter().take(6).enumerate() {
            col[row] = (500_000 + k) as f64;
        }
        let mut s2 = ReservoirSampler::try_new(vec![kind], cfg, seed).unwrap();
        s2.push_col_major_f64(&col, 128, 1, &pool).unwrap();
        let m2 = s2.finish(&pool).unwrap();
        assert!(m2[0].has_missing());
        assert_eq!(
            m2[0]
                .value_to_bin_training(500_005.0, unsampled[5])
                .unwrap(),
            m2[0].missing_bin().unwrap()
        );
    }

    #[test]
    fn parallel_multi_error_selection_is_deterministic_across_threads_and_formats() {
        #[cfg(miri)]
        const N: usize = 40;
        #[cfg(not(miri))]
        const N: usize = 2_500;

        let kinds = vec![
            FeatureKind::Numerical,
            FeatureKind::Numerical,
            FeatureKind::Categorical { cardinality: 16 },
            FeatureKind::Numerical,
        ];
        let n_cols = kinds.len();
        let cfg = BinningConfig::default().with_subsample_for_bin(N / 8);

        let mut rm = vec![1.0f32; N * n_cols];
        rm[0] = f32::NAN;
        rm[n_cols + 1] = -0.0;
        // The fractional category is the first error in row-major order.
        let r_early = N / 5;
        let r_late = (4 * N) / 5;
        rm[r_early * n_cols + 2] = 1.5;
        rm[r_early * n_cols + 3] = f32::NEG_INFINITY;
        rm[r_late * n_cols] = f32::INFINITY;

        let cm = dense_to_col_major(&rm, N, n_cols);
        let (indptr, indices, csr_vals) = dense_to_csr(&rm, N, n_cols);

        let pool1 = ThreadPool::new(1).unwrap();
        let pool4 = ThreadPool::new(4).unwrap();

        let mut s1 = ReservoirSampler::try_new(kinds.clone(), cfg, 5).unwrap();
        let err_1t = s1.push_row_major_f32(&rm, N, n_cols, &pool1).unwrap_err();
        assert!(matches!(err_1t, ArborError::InvalidData { .. }));

        let mut s4_rm = ReservoirSampler::try_new(kinds.clone(), cfg, 5).unwrap();
        assert_eq!(
            s4_rm
                .push_row_major_f32(&rm, N, n_cols, &pool4)
                .unwrap_err(),
            err_1t
        );

        let mut s4_cm = ReservoirSampler::try_new(kinds.clone(), cfg, 5).unwrap();
        let err_cm = s4_cm
            .push_col_major_f32(&cm, N, n_cols, &pool4)
            .unwrap_err();
        assert!(matches!(err_cm, ArborError::InvalidData { .. }));

        let mut s1_cm = ReservoirSampler::try_new(kinds.clone(), cfg, 5).unwrap();
        let rng_before = s1_cm.rng;
        assert_eq!(
            s1_cm.push_col_major_f32(&cm, N, n_cols, &pool1),
            Err(err_cm)
        );
        assert_eq!(s1_cm.total_rows(), 0);
        assert_eq!(s1_cm.sampled_rows(), 0);
        assert_eq!(s1_cm.global_missing_counts(), &[0; 4]);
        assert_eq!(s1_cm.global_zero_counts(), &[0; 4]);
        assert_eq!(s1_cm.rng, rng_before);

        let mut s4_csr = ReservoirSampler::try_new(kinds, cfg, 5).unwrap();
        let err_csr = s4_csr
            .push_csr_f32(N, n_cols, &indptr, &indices, &csr_vals, &pool4)
            .unwrap_err();
        assert!(matches!(err_csr, ArborError::InvalidData { .. }));
    }

    #[test]
    fn col_major_pow2_stride_tiled_sparse_and_dense_reservoirs_match_row_major_zero_ulp() {
        // Test non-multiple-of-4 feature count (`35` cols) so both `COL_TILE = 4` and tail
        // columns execute across BOTH `SparseRow` (`subsample_for_bin * 35 > 4,194,304`) and
        // `DenseCol` reservoirs, across `Contiguous` (`N <= K`) and `Sampled` (`N > K`) blocks,
        // and across power-of-2 vs `+17` padded strides (`1T == NT`).
        #[cfg(miri)]
        const N_ROWS: usize = 64;
        #[cfg(not(miri))]
        const N_ROWS: usize = 4_096;
        #[cfg(miri)]
        const N_COLS: usize = 11;
        #[cfg(not(miri))]
        const N_COLS: usize = 35;

        let mut kinds = vec![FeatureKind::Numerical; N_COLS];
        kinds[2] = FeatureKind::Categorical { cardinality: 16 };
        kinds[N_COLS - 1] = FeatureKind::Categorical { cardinality: 64 };

        let mut rng = Xoshiro256PlusPlus::from_seed(0x00E6_0512_0000_2026);
        let mut rm = vec![0.0_f64; N_ROWS * N_COLS];
        for r in 0..N_ROWS {
            for c in 0..N_COLS {
                let u = rng.next_u64();
                rm[r * N_COLS + c] = match kinds[c] {
                    FeatureKind::Numerical => match u % 29 {
                        0 => f64::NAN,
                        1 => 0.0,
                        2 => -0.0,
                        3 => f64::from_bits(1),
                        _ => ((u >> 16) as f64) * 1e-9 - 250.0,
                    },
                    FeatureKind::Categorical { cardinality } => match u % 19 {
                        0 => f64::NAN,
                        1 => -1.0,
                        2 => -0.0,
                        _ => (u % u64::from(cardinality)) as f64,
                    },
                };
            }
        }

        let cm_pow2 = dense_to_col_major(&rm, N_ROWS, N_COLS);
        let stride_pad = N_ROWS + 17;
        let mut cm_padded = vec![f64::INFINITY; stride_pad * N_COLS];
        for c in 0..N_COLS {
            cm_padded[c * stride_pad..c * stride_pad + N_ROWS]
                .copy_from_slice(&cm_pow2[c * N_ROWS..(c + 1) * N_ROWS]);
        }

        let pool1 = ThreadPool::new(1).unwrap();
        let pool_nt = ThreadPool::new(4).unwrap();

        // Regime 1: `SparseRow` (`200_000 * 35 = 7,000,000 > MAX_DENSE_RESERVOIR_CELLS`) with `N <= K`.
        // Regime 2: `SparseRow` with `N > K` (`130_000 * 35 = 4,550,000 > 4,194,304`, pushed twice or with small K?
        // For `N > K` in `SparseRow`, push in chunks; for `N > K` in `DenseCol`, set `K = N_ROWS / 3`).
        for subsample in [400_000usize, N_ROWS / 3] {
            let cfg = BinningConfig {
                max_bin: 32,
                min_data_in_bin: 2,
                subsample_for_bin: subsample.max(16),
                ..BinningConfig::default()
            };

            let mut s_ref = ReservoirSampler::try_new(kinds.clone(), cfg, 12345).unwrap();
            s_ref
                .push_row_major_f64(&rm, N_ROWS, N_COLS, &pool1)
                .unwrap();
            let exp_missing = s_ref.global_missing_counts().to_vec();
            let exp_zero = s_ref.global_zero_counts().to_vec();
            let exp_mappers = s_ref.finish(&pool1).unwrap();

            for pool in [&pool1, &pool_nt] {
                let mut s_pow2 = ReservoirSampler::try_new(kinds.clone(), cfg, 12345).unwrap();
                s_pow2
                    .push_col_major_f64(&cm_pow2, N_ROWS, N_COLS, pool)
                    .unwrap();
                assert_eq!(s_pow2.global_missing_counts(), exp_missing.as_slice());
                assert_eq!(s_pow2.global_zero_counts(), exp_zero.as_slice());
                assert_eq!(s_pow2.finish(pool).unwrap(), exp_mappers);

                let mut s_pad = ReservoirSampler::try_new(kinds.clone(), cfg, 12345).unwrap();
                s_pad
                    .push_col_major_strided_f64(&cm_padded, N_ROWS, N_COLS, stride_pad, 0, pool)
                    .unwrap();
                assert_eq!(s_pad.global_missing_counts(), exp_missing.as_slice());
                assert_eq!(s_pad.global_zero_counts(), exp_zero.as_slice());
                assert_eq!(s_pad.finish(pool).unwrap(), exp_mappers);
            }
        }

        // Verify phase-rotated `split_r` error precedence: when a rotated column has errors BOTH
        // before and after `split_r = (c * 521) % N_ROWS`, the strictly earlier row ALWAYS wins!
        let mut cm_err = cm_pow2;
        let test_col = 3usize;
        let split_r = (test_col * COL_PHASE_STRIDE_ROWS) % N_ROWS;
        assert!(split_r > 2 && split_r + 2 < N_ROWS);
        cm_err[test_col * N_ROWS + (split_r + 1)] = f64::NEG_INFINITY;
        cm_err[test_col * N_ROWS + 1] = f64::INFINITY;
        let cfg_err = BinningConfig::default();
        let mut s1 = ReservoirSampler::try_new(kinds.clone(), cfg_err, 9).unwrap();
        let mut s4 = ReservoirSampler::try_new(kinds, cfg_err, 9).unwrap();
        let e1 = s1
            .push_col_major_f64(&cm_err, N_ROWS, N_COLS, &pool1)
            .unwrap_err();
        let e4 = s4
            .push_col_major_f64(&cm_err, N_ROWS, N_COLS, &pool_nt)
            .unwrap_err();
        assert_eq!(e1, e4);
        assert!(matches!(
            e4,
            ArborError::InvalidFloat { index: 1, value, .. } if value == f64::INFINITY
        ));
    }

    #[test]
    fn fused_dense_f32_pages_promote_to_f64_and_preserve_earliest_error_atomicity() {
        #[cfg(miri)]
        const N_ROWS: usize = 160;
        #[cfg(not(miri))]
        const N_ROWS: usize = 300;
        const N_COLS: usize = 16;

        let kinds = vec![FeatureKind::Numerical; N_COLS];
        // Force `SparseRow` storage (`subsample_for_bin * N_COLS > MAX_DENSE_RESERVOIR_CELLS`).
        let cfg = BinningConfig {
            subsample_for_bin: MAX_DENSE_RESERVOIR_CELLS / N_COLS + 64,
            ..BinningConfig::default()
        };
        let pool1 = ThreadPool::new(1).unwrap();
        let pool4 = ThreadPool::new(4).unwrap();

        let mut rng = Xoshiro256PlusPlus::from_seed(0x24F3_2F64);
        let rm_f32: Vec<f32> = (0..N_ROWS * N_COLS)
            .map(|i| {
                if i % 29 == 0 {
                    f32::NAN
                } else if i % 17 == 0 {
                    -0.0_f32
                } else {
                    ((rng.next_f64() - 0.5) * 10.0) as f32
                }
            })
            .collect();
        let rm_f64_b2: Vec<f64> = (0..64 * N_COLS)
            .map(|i| {
                if i % 23 == 0 {
                    f64::NAN
                } else {
                    (rng.next_f64() - 0.5) * 1e9 + 1e-7
                }
            })
            .collect();
        let cm_f32 = dense_to_col_major(&rm_f32, N_ROWS, N_COLS);
        let cm_f64_b2 = dense_to_col_major(&rm_f64_b2, 64, N_COLS);

        // Push block 1 (`f32`, creating `DenseF32` pages) then block 2 (`f64`, triggering
        // `DenseF32 -> Dense` promotion on the trailing partial page).
        let mut s_rm1 = ReservoirSampler::try_new(kinds.clone(), cfg, 77).unwrap();
        assert!(s_rm1.is_sparse_storage());
        s_rm1
            .push_row_major_f32(&rm_f32, N_ROWS, N_COLS, &pool1)
            .unwrap();
        s_rm1
            .push_row_major_f64(&rm_f64_b2, 64, N_COLS, &pool1)
            .unwrap();
        let exp_m = s_rm1.global_missing_counts().to_vec();
        let exp_z = s_rm1.global_zero_counts().to_vec();
        let exp_mappers = s_rm1.finish(&pool1).unwrap();

        let mut s_cm4 = ReservoirSampler::try_new(kinds.clone(), cfg, 77).unwrap();
        s_cm4
            .push_col_major_f32(&cm_f32, N_ROWS, N_COLS, &pool4)
            .unwrap();
        s_cm4
            .push_col_major_f64(&cm_f64_b2, 64, N_COLS, &pool4)
            .unwrap();
        assert_eq!(s_cm4.global_missing_counts(), exp_m.as_slice());
        assert_eq!(s_cm4.global_zero_counts(), exp_z.as_slice());
        assert_eq!(s_cm4.finish(&pool4).unwrap(), exp_mappers);

        // Fused `ColMajor` single-pass error atomicity & lexicographically earliest `(row, col)`:
        // put `+inf` at `(row=9, col=0)` and `-inf` at `(row=3, col=N_COLS-1)` -> row 3 MUST win
        // and sampler state MUST remain untouched.
        let mut cm_bad = cm_f32;
        cm_bad[9] = f32::INFINITY;
        cm_bad[(N_COLS - 1) * N_ROWS + 3] = f32::NEG_INFINITY;
        let mut s_err1 = ReservoirSampler::try_new(kinds.clone(), cfg, 77).unwrap();
        let mut s_err4 = ReservoirSampler::try_new(kinds, cfg, 77).unwrap();
        let e1 = s_err1
            .push_col_major_f32(&cm_bad, N_ROWS, N_COLS, &pool1)
            .unwrap_err();
        let e4 = s_err4
            .push_col_major_f32(&cm_bad, N_ROWS, N_COLS, &pool4)
            .unwrap_err();
        assert_eq!(e1, e4);
        assert!(matches!(
            e4,
            ArborError::InvalidFloat { index: 3, value, .. } if value == f64::NEG_INFINITY
        ));
        assert_eq!(s_err4.total_rows(), 0);
        assert_eq!(s_err4.sampled_rows(), 0);
    }
}
