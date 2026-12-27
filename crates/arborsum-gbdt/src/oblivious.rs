//! Symmetric (oblivious) level-split GBDT tree builder and shared vector-leaf histogram
//! accumulation primitives (`#![forbid(unsafe_code)]`).
//!
//! Architecture highlights:
//! - **Contiguous per-cell `NodeRange` partitioning:** Maintains `cell_ranges[0..2^l]` in MSB-first
//!   order (`Left = 2*c`, `Right = 2*c + 1`), keeping per-`(cell, feature)` histograms L1d-resident
//!   at every depth (`D = 1..=16`), scanning at most `N_bag / 2` rows per level via smaller-sibling
//!   subtraction, and yielding exact per-leaf row slices at level `D` for zero-traversal score
//!   updates and residual leaf renewal.
//! - **Row-interleaved multi-output gradients (`row_gh[row * K + k]`):** Packs all `K` `(grad, hess)`
//!   pairs of a row contiguously (e.g. `56B < 64B` single cache line for `K = 7` `GradHess`).
//! - **Cancellation-safe (`2^20`) subtraction & deep anti-OOM streaming:** Guards every `(cell, bin, k)`
//!   parent-minus-smaller subtraction against negative Hessian or `> 20`-bit cancellation, falling
//!   back to direct recomputation of only the affected `(feature, cell)`. Caps ping-pong level pool
//!   memory at `256 MiB` and streams deep levels (`D` up to `16`) one feature at a time without OOM.
//! - **Zero iteration-loop heap allocations & `0`-ULP `1T == NT` determinism.**

#![forbid(unsafe_code)]

use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;

use arborsum_core::arena::{AlignedVec, DoubleIndexBuf};
use arborsum_core::binning::{BinMapperKind, BinMappers};
use arborsum_core::config::{
    BoostingConfig, DeterminismConfig, GradHessPrecision, RegularizationConfig, TreeGrowthConfig,
};
use arborsum_core::dataset::{
    BundledColumn, ExecutionGroup, FeatureColumn, FeatureColumnMeta, INACTIVE_BUNDLE_BIN_SLOT,
    QuantizedDataset,
};
use arborsum_core::error::{ArborError, Result};
use arborsum_core::kernels::{
    KernelBackend, LeafHistLayout, SubtractionStatus, build_column_histogram_contiguous,
    build_column_histogram_contiguous_f64, build_column_histogram_indexed,
    build_column_histogram_indexed_f64,
};
use arborsum_core::parallel::{CacheLineAligned, ThreadPool};
use arborsum_core::partition::{DataPartition, FeatureSplit, NodeRange, SplitDecision, SplitKind};
use arborsum_core::tree::{MAX_OBLIVIOUS_DEPTH, ObliviousLeafStat, ObliviousSplit, ObliviousTree};
use arborsum_core::types::{FeatureKind, GradHess, GradHessF64, GradSample, HistBin};

use crate::builder::{BundleWorkspace, EVAL_UNSEEN_MISSING_BIN, ExecGroupSpan, ObjectiveDispatch};
use crate::objective::{LeafRenewalContext, TrainingTargets};
use crate::split::{
    CatBinEntry, CategoricalSplitParams, DEFAULT_MAX_CAT_THRESHOLD, InteractionTracker,
    MonotoneBounds, canonicalize_zero, compute_leaf_weight_with_bounds,
    encode_raw_categorical_bitset, fill_quantized_categorical_bitset_with_missing,
    leaf_gain_with_bounds, scalar_diff_cancelled,
};

/// Soft RAM budget (`256 MiB`) capping the 2-level oblivious ping-pong histogram pool.
pub(crate) const OBLIVIOUS_HIST_POOL_BUDGET_BYTES: usize = 256 * 1024 * 1024;

/// Maximum stack-allocated worker slots per parallel wave (`0` heap allocations).
const MAX_OBLIVIOUS_SLOTS: usize = 64;

/// Maximum `(cell, exec_group[, stripe])` work units dispatched in a single LPT-balanced
/// histogram build wave (`0` heap allocations).
const MAX_BUILD_WAVE_SLOTS: usize = 256;

/// Minimum `(rows * K)` work before parallelizing row-interleaved pack/gather.
#[cfg(not(miri))]
const PARALLEL_PACK_MIN_ITEMS: usize = 32_768;
#[cfg(miri)]
const PARALLEL_PACK_MIN_ITEMS: usize = 64;

/// Minimum row count before splitting a single cell into deterministic row stripes when
/// `G_act * num_build_cells < 2 * T`.
#[cfg(not(miri))]
const DET_STRIPE_MIN_ROWS: usize = 16_384;
#[cfg(miri)]
const DET_STRIPE_MIN_ROWS: usize = 64;

/// Minimum total rows before parallelizing level partitioning across disjoint cells.
#[cfg(not(miri))]
const PARALLEL_CELL_PART_MIN_ROWS: usize = 2_048;
#[cfg(miri)]
const PARALLEL_CELL_PART_MIN_ROWS: usize = 32;

/// Minimum feature count before parallelizing oblivious level split scanning across `pool`.
const PARALLEL_LEVEL_SPLIT_MIN_FEATURES: usize = 4;

/// Reusable pre-allocated output buffer receiving a compiled symmetric [`ObliviousTree`] with
/// zero heap allocations across boosting rounds.
#[derive(Clone, Debug)]
pub struct CompiledObliviousTreeBuffer {
    /// Actual depth of the compiled tree (`0..=MAX_OBLIVIOUS_DEPTH`).
    pub depth: usize,
    /// Per-leaf output vector dimensionality (`1` for scalar, `K >= 2` for vector-leaf).
    pub leaf_vector_dim: u32,
    /// Shared per-level splits (`len == depth`).
    pub splits: Vec<ObliviousSplit>,
    /// MSB-first leaf values (`len == (1 << depth) * leaf_vector_dim`).
    pub leaf_values: Vec<f64>,
    /// Complement-aware raw-category `u64` bitset words referenced by categorical level splits.
    pub cat_bitsets: Vec<u64>,
    /// Per-leaf cover statistics (`len == 1 << depth`, permitting `sample_count == 0`).
    pub leaf_stats: Vec<ObliviousLeafStat>,
    /// Per-level split loss reduction gains (`len == depth`).
    pub level_split_gains: Vec<f64>,
}

impl CompiledObliviousTreeBuffer {
    /// Pre-allocates output buffers for symmetric trees up to `max_depth`, `leaf_vector_dim`,
    /// and `cat_bitset_words` categorical raw bitset words.
    pub fn with_capacities(
        max_depth: usize,
        leaf_vector_dim: u32,
        cat_bitset_words: usize,
    ) -> Self {
        let d = max_depth.min(MAX_OBLIVIOUS_DEPTH);
        let max_leaves = 1usize << d;
        let dim = (leaf_vector_dim as usize).max(1);
        Self {
            depth: 0,
            leaf_vector_dim: dim as u32,
            splits: Vec::with_capacity(d),
            leaf_values: Vec::with_capacity(max_leaves.saturating_mul(dim)),
            cat_bitsets: Vec::with_capacity(cat_bitset_words),
            leaf_stats: Vec::with_capacity(max_leaves),
            level_split_gains: Vec::with_capacity(d),
        }
    }

    /// Converts the currently buffered oblivious tree into a validated 64-byte aligned
    /// [`ObliviousTree`].
    pub fn to_oblivious_tree(&self, n_features: usize) -> Result<ObliviousTree> {
        ObliviousTree::try_new(
            n_features,
            &self.splits,
            &self.leaf_values,
            self.leaf_vector_dim,
            self.cat_bitsets.clone(),
            Some(self.leaf_stats.clone()),
            Some(self.level_split_gains.clone()),
        )
    }
}

/// Compact quantized split descriptor for zero-raw-matrix oblivious OOB / DART / validation routing.
#[derive(Clone, Copy, Debug)]
pub(crate) struct QuantObliviousSplit {
    pub(crate) feature: u32,
    pub(crate) threshold_bin: u16,
    pub(crate) missing_bin: u16,
    pub(crate) default_left: bool,
    pub(crate) is_categorical: bool,
    pub(crate) cat_bitset_offset: u32,
    pub(crate) cat_bitset_words: u16,
}

impl QuantObliviousSplit {
    #[inline]
    pub(crate) fn eval_bin(&self, bin: u16, cat_bitsets: &[u64]) -> bool {
        if self.is_categorical {
            if bin == EVAL_UNSEEN_MISSING_BIN || bin == self.missing_bin {
                return self.default_left;
            }
            let word_idx = (bin as usize) >> 6;
            if word_idx >= usize::from(self.cat_bitset_words) {
                return false;
            }
            let word = cat_bitsets[self.cat_bitset_offset as usize + word_idx];
            ((word >> (bin & 63)) & 1) != 0
        } else {
            if bin == EVAL_UNSEEN_MISSING_BIN || bin == self.missing_bin {
                return self.default_left;
            }
            bin <= self.threshold_bin
        }
    }
}

// ============================================================================
// Shared Vector-Leaf Row-Interleaved Gradient & Histogram Primitives
// ============================================================================

/// Transposes class-major gradients `class_major[k * n_rows + row]` into row-interleaved layout
/// `out_row_gh[row * k_outputs + k]` with zero heap allocations (`1T == NT` `0`-ULP).
pub(crate) fn pack_row_interleaved_grads<G: GradSample>(
    class_major: &[G],
    n_rows: usize,
    k_outputs: usize,
    out_row_gh: &mut [G],
    pool: &ThreadPool,
) {
    debug_assert_eq!(class_major.len(), n_rows * k_outputs);
    debug_assert_eq!(out_row_gh.len(), n_rows * k_outputs);
    if k_outputs == 1 {
        out_row_gh.copy_from_slice(class_major);
        return;
    }

    let total_items = n_rows.saturating_mul(k_outputs);
    let parts = if total_items < PARALLEL_PACK_MIN_ITEMS || pool.num_threads() <= 1 {
        1
    } else {
        pool.num_threads()
            .saturating_mul(2)
            .min(n_rows / 1024)
            .clamp(1, MAX_OBLIVIOUS_SLOTS)
    };

    let pack_range = |row_start: usize, dst: &mut [G]| {
        let len = dst.len() / k_outputs;
        match k_outputs {
            2 => {
                let c0 = &class_major[row_start..row_start + len];
                let c1 = &class_major[n_rows + row_start..n_rows + row_start + len];
                for i in 0..len {
                    dst[i * 2] = c0[i];
                    dst[i * 2 + 1] = c1[i];
                }
            }
            3 => {
                let c0 = &class_major[row_start..row_start + len];
                let c1 = &class_major[n_rows + row_start..n_rows + row_start + len];
                let c2 = &class_major[2 * n_rows + row_start..2 * n_rows + row_start + len];
                for i in 0..len {
                    dst[i * 3] = c0[i];
                    dst[i * 3 + 1] = c1[i];
                    dst[i * 3 + 2] = c2[i];
                }
            }
            4 => {
                let c0 = &class_major[row_start..row_start + len];
                let c1 = &class_major[n_rows + row_start..n_rows + row_start + len];
                let c2 = &class_major[2 * n_rows + row_start..2 * n_rows + row_start + len];
                let c3 = &class_major[3 * n_rows + row_start..3 * n_rows + row_start + len];
                for i in 0..len {
                    dst[i * 4] = c0[i];
                    dst[i * 4 + 1] = c1[i];
                    dst[i * 4 + 2] = c2[i];
                    dst[i * 4 + 3] = c3[i];
                }
            }
            7 => {
                let c0 = &class_major[row_start..row_start + len];
                let c1 = &class_major[n_rows + row_start..n_rows + row_start + len];
                let c2 = &class_major[2 * n_rows + row_start..2 * n_rows + row_start + len];
                let c3 = &class_major[3 * n_rows + row_start..3 * n_rows + row_start + len];
                let c4 = &class_major[4 * n_rows + row_start..4 * n_rows + row_start + len];
                let c5 = &class_major[5 * n_rows + row_start..5 * n_rows + row_start + len];
                let c6 = &class_major[6 * n_rows + row_start..6 * n_rows + row_start + len];
                for i in 0..len {
                    let b = i * 7;
                    dst[b] = c0[i];
                    dst[b + 1] = c1[i];
                    dst[b + 2] = c2[i];
                    dst[b + 3] = c3[i];
                    dst[b + 4] = c4[i];
                    dst[b + 5] = c5[i];
                    dst[b + 6] = c6[i];
                }
            }
            _ => {
                for i in 0..len {
                    let row = row_start + i;
                    let base = i * k_outputs;
                    for k in 0..k_outputs {
                        dst[base + k] = class_major[k * n_rows + row];
                    }
                }
            }
        }
    };

    if parts <= 1 {
        pack_range(0, out_row_gh);
        return;
    }

    type PackSlot<'a, G> = CacheLineAligned<Mutex<Option<(usize, &'a mut [G])>>>;
    let slots: [PackSlot<'_, G>; MAX_OBLIVIOUS_SLOTS] =
        [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_OBLIVIOUS_SLOTS];
    let base = n_rows / parts;
    let rem = n_rows % parts;
    let mut rest = out_row_gh;
    let mut row_off = 0usize;
    for (p, slot) in slots.iter().take(parts).enumerate() {
        let len = base + usize::from(p < rem);
        let (head, tail) = rest.split_at_mut(len * k_outputs);
        *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some((row_off, head));
        row_off += len;
        rest = tail;
    }

    let next_p = AtomicUsize::new(0);
    let eff_t = pool.num_threads().min(parts);
    pool.broadcast_up_to(eff_t, |_tid, _| {
        loop {
            let pid = next_p.fetch_add(1, Ordering::Relaxed);
            if pid >= parts {
                return;
            }
            if let Some((start, dst)) = slots[pid].lock().unwrap_or_else(|e| e.into_inner()).take()
            {
                pack_range(start, dst);
            }
        }
    });
}

/// Gathers row-interleaved gradients `row_gh[indices[pos] * K + k]` into contiguous
/// `out_ordered[pos * K + k]` (`len == indices.len() * K`) with zero heap allocations.
pub(crate) fn gather_vector_ordered_grads<G: GradSample>(
    row_gh: &[G],
    indices: &[u32],
    k_outputs: usize,
    out_ordered: &mut [G],
    pool: &ThreadPool,
) {
    let n = indices.len();
    debug_assert_eq!(out_ordered.len(), n * k_outputs);
    if n == 0 {
        return;
    }

    let gather_slice = |idxs: &[u32], dst: &mut [G]| match k_outputs {
        1 => {
            for (pos, &r) in idxs.iter().enumerate() {
                dst[pos] = row_gh[r as usize];
            }
        }
        2 => {
            for (pos, &r) in idxs.iter().enumerate() {
                let s = (r as usize) * 2;
                let d = pos * 2;
                dst[d] = row_gh[s];
                dst[d + 1] = row_gh[s + 1];
            }
        }
        3 => {
            for (pos, &r) in idxs.iter().enumerate() {
                let s = (r as usize) * 3;
                let d = pos * 3;
                dst[d..d + 3].copy_from_slice(&row_gh[s..s + 3]);
            }
        }
        4 => {
            for (pos, &r) in idxs.iter().enumerate() {
                let s = (r as usize) * 4;
                let d = pos * 4;
                dst[d..d + 4].copy_from_slice(&row_gh[s..s + 4]);
            }
        }
        7 => {
            for (pos, &r) in idxs.iter().enumerate() {
                let s = (r as usize) * 7;
                let d = pos * 7;
                dst[d..d + 7].copy_from_slice(&row_gh[s..s + 7]);
            }
        }
        _ => {
            for (pos, &r) in idxs.iter().enumerate() {
                let s = (r as usize) * k_outputs;
                let d = pos * k_outputs;
                dst[d..d + k_outputs].copy_from_slice(&row_gh[s..s + k_outputs]);
            }
        }
    };

    let total_items = n.saturating_mul(k_outputs);
    let parts = if total_items < PARALLEL_PACK_MIN_ITEMS || pool.num_threads() <= 1 {
        1
    } else {
        pool.num_threads()
            .saturating_mul(2)
            .min(n / 1024)
            .clamp(1, MAX_OBLIVIOUS_SLOTS)
    };
    if parts <= 1 {
        gather_slice(indices, out_ordered);
        return;
    }

    type GatherSlot<'a, G> = CacheLineAligned<Mutex<Option<(&'a [u32], &'a mut [G])>>>;
    let slots: [GatherSlot<'_, G>; MAX_OBLIVIOUS_SLOTS] =
        [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_OBLIVIOUS_SLOTS];
    let base = n / parts;
    let rem = n % parts;
    let mut rest_idx = indices;
    let mut rest_dst = out_ordered;
    for (p, slot) in slots.iter().take(parts).enumerate() {
        let len = base + usize::from(p < rem);
        let (hi, ti) = rest_idx.split_at(len);
        let (hd, td) = rest_dst.split_at_mut(len * k_outputs);
        *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some((hi, hd));
        rest_idx = ti;
        rest_dst = td;
    }

    let next_p = AtomicUsize::new(0);
    let eff_t = pool.num_threads().min(parts);
    pool.broadcast_up_to(eff_t, |_tid, _| {
        loop {
            let pid = next_p.fetch_add(1, Ordering::Relaxed);
            if pid >= parts {
                return;
            }
            if let Some((idxs, dst)) = slots[pid].lock().unwrap_or_else(|e| e.into_inner()).take() {
                gather_slice(idxs, dst);
            }
        }
    });
}

/// Computes exact `K`-output `(sum_grad, sum_hess)` over a contiguous slice of row-interleaved
/// gradients `ordered_gh[0..len * K]` (`1T == NT` `0`-ULP deterministic via fixed blocks).
pub(crate) fn sum_vector_ordered_grads<G: GradSample>(
    ordered_gh: &[G],
    len: usize,
    k_outputs: usize,
    out_sums: &mut [HistBin],
    block_size: usize,
    pool: &ThreadPool,
) {
    debug_assert_eq!(ordered_gh.len(), len * k_outputs);
    debug_assert_eq!(out_sums.len(), k_outputs);
    out_sums.fill(HistBin::zero());
    if len == 0 {
        return;
    }

    let bs = block_size.max(32);
    let num_blocks = len.div_ceil(bs);
    let sum_block = |b_start: usize, b_end: usize, acc: &mut [HistBin]| {
        acc.fill(HistBin::zero());
        match k_outputs {
            2 => {
                let mut a0 = HistBin::zero();
                let mut a1 = HistBin::zero();
                for chunk in ordered_gh[b_start * 2..b_end * 2].as_chunks::<2>().0 {
                    chunk[0].accumulate_into(&mut a0);
                    chunk[1].accumulate_into(&mut a1);
                }
                acc[0] = a0;
                acc[1] = a1;
            }
            3 => {
                let mut a0 = HistBin::zero();
                let mut a1 = HistBin::zero();
                let mut a2 = HistBin::zero();
                for chunk in ordered_gh[b_start * 3..b_end * 3].as_chunks::<3>().0 {
                    chunk[0].accumulate_into(&mut a0);
                    chunk[1].accumulate_into(&mut a1);
                    chunk[2].accumulate_into(&mut a2);
                }
                acc[0] = a0;
                acc[1] = a1;
                acc[2] = a2;
            }
            4 => {
                let mut a = [HistBin::zero(); 4];
                for chunk in ordered_gh[b_start * 4..b_end * 4].as_chunks::<4>().0 {
                    chunk[0].accumulate_into(&mut a[0]);
                    chunk[1].accumulate_into(&mut a[1]);
                    chunk[2].accumulate_into(&mut a[2]);
                    chunk[3].accumulate_into(&mut a[3]);
                }
                acc[..4].copy_from_slice(&a);
            }
            7 => {
                let mut a = [HistBin::zero(); 7];
                for chunk in ordered_gh[b_start * 7..b_end * 7].as_chunks::<7>().0 {
                    for k in 0..7 {
                        chunk[k].accumulate_into(&mut a[k]);
                    }
                }
                acc[..7].copy_from_slice(&a);
            }
            _ => {
                for pos in b_start..b_end {
                    let src = &ordered_gh[pos * k_outputs..(pos + 1) * k_outputs];
                    for k in 0..k_outputs {
                        src[k].accumulate_into(&mut acc[k]);
                    }
                }
            }
        }
    };

    if len < PARALLEL_PACK_MIN_ITEMS || pool.num_threads() <= 1 || num_blocks <= 1 {
        // Use identical block order even at 1T so `1T == NT` matches to 0 ULP!
        let mut block_acc = [HistBin::zero(); 16];
        if k_outputs <= 16 {
            for b in 0..num_blocks {
                let s = b * bs;
                let e = (s + bs).min(len);
                sum_block(s, e, &mut block_acc[..k_outputs]);
                for k in 0..k_outputs {
                    out_sums[k].add_assign(block_acc[k]);
                }
            }
        } else {
            for pos in 0..len {
                let src = &ordered_gh[pos * k_outputs..(pos + 1) * k_outputs];
                for k in 0..k_outputs {
                    src[k].accumulate_into(&mut out_sums[k]);
                }
            }
        }
        return;
    }

    if k_outputs <= 16 {
        let slots: [CacheLineAligned<Mutex<[HistBin; 16]>>; MAX_OBLIVIOUS_SLOTS] =
            [const { CacheLineAligned::new(Mutex::new([HistBin::zero(); 16])) };
                MAX_OBLIVIOUS_SLOTS];
        let mut wave_start = 0usize;
        while wave_start < num_blocks {
            let wave_len = (num_blocks - wave_start).min(MAX_OBLIVIOUS_SLOTS);
            let next_b = AtomicUsize::new(0);
            let eff_t = pool.num_threads().min(wave_len);
            pool.broadcast_up_to(eff_t, |_tid, _| {
                loop {
                    let local_b = next_b.fetch_add(1, Ordering::Relaxed);
                    if local_b >= wave_len {
                        return;
                    }
                    let b = wave_start + local_b;
                    let s = b * bs;
                    let e = (s + bs).min(len);
                    let mut local = [HistBin::zero(); 16];
                    sum_block(s, e, &mut local[..k_outputs]);
                    *slots[local_b].lock().unwrap_or_else(|e| e.into_inner()) = local;
                }
            });
            for slot in slots.iter().take(wave_len) {
                let local = *slot.lock().unwrap_or_else(|e| e.into_inner());
                for k in 0..k_outputs {
                    out_sums[k].add_assign(local[k]);
                }
            }
            wave_start += wave_len;
        }
    } else {
        for pos in 0..len {
            let src = &ordered_gh[pos * k_outputs..(pos + 1) * k_outputs];
            for k in 0..k_outputs {
                src[k].accumulate_into(&mut out_sums[k]);
            }
        }
    }
}

/// Computes exact `K`-output `(sum_grad, sum_hess)` over arbitrary `indices` indexing `row_gh`
/// (`1T == NT` `0`-ULP deterministic via fixed blocks, zero heap allocations).
pub(crate) fn sum_vector_indexed_grads<G: GradSample>(
    row_gh: &[G],
    indices: &[u32],
    k_outputs: usize,
    out_sums: &mut [HistBin],
    block_size: usize,
    pool: &ThreadPool,
) {
    let len = indices.len();
    debug_assert_eq!(out_sums.len(), k_outputs);
    out_sums.fill(HistBin::zero());
    if len == 0 {
        return;
    }

    let bs = block_size.max(32);
    let num_blocks = len.div_ceil(bs);
    let sum_block = |b_start: usize, b_end: usize, acc: &mut [HistBin]| {
        acc.fill(HistBin::zero());
        match k_outputs {
            2 => {
                let mut a0 = HistBin::zero();
                let mut a1 = HistBin::zero();
                for &r in &indices[b_start..b_end] {
                    let base = (r as usize) * 2;
                    row_gh[base].accumulate_into(&mut a0);
                    row_gh[base + 1].accumulate_into(&mut a1);
                }
                acc[0] = a0;
                acc[1] = a1;
            }
            3 => {
                let mut a0 = HistBin::zero();
                let mut a1 = HistBin::zero();
                let mut a2 = HistBin::zero();
                for &r in &indices[b_start..b_end] {
                    let base = (r as usize) * 3;
                    row_gh[base].accumulate_into(&mut a0);
                    row_gh[base + 1].accumulate_into(&mut a1);
                    row_gh[base + 2].accumulate_into(&mut a2);
                }
                acc[0] = a0;
                acc[1] = a1;
                acc[2] = a2;
            }
            4 => {
                let mut a = [HistBin::zero(); 4];
                for &r in &indices[b_start..b_end] {
                    let base = (r as usize) * 4;
                    let src = &row_gh[base..base + 4];
                    src[0].accumulate_into(&mut a[0]);
                    src[1].accumulate_into(&mut a[1]);
                    src[2].accumulate_into(&mut a[2]);
                    src[3].accumulate_into(&mut a[3]);
                }
                acc[..4].copy_from_slice(&a);
            }
            7 => {
                let mut a = [HistBin::zero(); 7];
                for &r in &indices[b_start..b_end] {
                    let base = (r as usize) * 7;
                    let src = &row_gh[base..base + 7];
                    for k in 0..7 {
                        src[k].accumulate_into(&mut a[k]);
                    }
                }
                acc[..7].copy_from_slice(&a);
            }
            _ => {
                for &r in &indices[b_start..b_end] {
                    let row = r as usize;
                    let src = &row_gh[row * k_outputs..(row + 1) * k_outputs];
                    for k in 0..k_outputs {
                        src[k].accumulate_into(&mut acc[k]);
                    }
                }
            }
        }
    };

    if len < PARALLEL_PACK_MIN_ITEMS || pool.num_threads() <= 1 || num_blocks <= 1 {
        if k_outputs <= 16 {
            let mut block_acc = [HistBin::zero(); 16];
            for b in 0..num_blocks {
                let s = b * bs;
                let e = (s + bs).min(len);
                sum_block(s, e, &mut block_acc[..k_outputs]);
                for k in 0..k_outputs {
                    out_sums[k].add_assign(block_acc[k]);
                }
            }
        } else {
            for &r in indices {
                let row = r as usize;
                let src = &row_gh[row * k_outputs..(row + 1) * k_outputs];
                for k in 0..k_outputs {
                    src[k].accumulate_into(&mut out_sums[k]);
                }
            }
        }
        return;
    }

    if k_outputs <= 16 {
        let slots: [CacheLineAligned<Mutex<[HistBin; 16]>>; MAX_OBLIVIOUS_SLOTS] =
            [const { CacheLineAligned::new(Mutex::new([HistBin::zero(); 16])) };
                MAX_OBLIVIOUS_SLOTS];
        let mut wave_start = 0usize;
        while wave_start < num_blocks {
            let wave_len = (num_blocks - wave_start).min(MAX_OBLIVIOUS_SLOTS);
            let next_b = AtomicUsize::new(0);
            let eff_t = pool.num_threads().min(wave_len);
            pool.broadcast_up_to(eff_t, |_tid, _| {
                loop {
                    let local_b = next_b.fetch_add(1, Ordering::Relaxed);
                    if local_b >= wave_len {
                        return;
                    }
                    let b = wave_start + local_b;
                    let s = b * bs;
                    let e = (s + bs).min(len);
                    let mut local = [HistBin::zero(); 16];
                    sum_block(s, e, &mut local[..k_outputs]);
                    *slots[local_b].lock().unwrap_or_else(|e| e.into_inner()) = local;
                }
            });
            for slot in slots.iter().take(wave_len) {
                let local = *slot.lock().unwrap_or_else(|e| e.into_inner());
                for k in 0..k_outputs {
                    out_sums[k].add_assign(local[k]);
                }
            }
            wave_start += wave_len;
        }
    } else {
        for &r in indices {
            let row = r as usize;
            let src = &row_gh[row * k_outputs..(row + 1) * k_outputs];
            for k in 0..k_outputs {
                src[k].accumulate_into(&mut out_sums[k]);
            }
        }
    }
}

/// Const-generic inner accumulation of a single row's `K` `(grad, hess)` pairs into `hist[bin * K..]`.
#[inline(always)]
fn accum_row_k<G: GradSample, const K: usize>(
    hist: &mut [HistBin],
    counts: &mut [u32],
    bin: usize,
    src: &[G],
) {
    counts[bin] += 1;
    let dst = &mut hist[bin * K..(bin + 1) * K];
    for k in 0..K {
        src[k].accumulate_into(&mut dst[k]);
    }
}

/// Const-generic dense `u8` contiguous histogram accumulation with 4-row unrolled bin loads
/// and exact ascending accumulation order (`0`-ULP identical to scalar row-by-row).
#[inline]
fn accum_dense_u8_contiguous_k<G: GradSample, const K: usize>(
    bslice: &[u8],
    ordered_gh: &[G],
    hist: &mut [HistBin],
    counts: &mut [u32],
) {
    let n = bslice.len();
    let mut i = 0usize;
    let n4 = n & !3usize;
    while i < n4 {
        let b0 = usize::from(bslice[i]);
        let b1 = usize::from(bslice[i + 1]);
        let b2 = usize::from(bslice[i + 2]);
        let b3 = usize::from(bslice[i + 3]);
        let g_off = i * K;
        accum_row_k::<G, K>(hist, counts, b0, &ordered_gh[g_off..g_off + K]);
        accum_row_k::<G, K>(hist, counts, b1, &ordered_gh[g_off + K..g_off + 2 * K]);
        accum_row_k::<G, K>(hist, counts, b2, &ordered_gh[g_off + 2 * K..g_off + 3 * K]);
        accum_row_k::<G, K>(hist, counts, b3, &ordered_gh[g_off + 3 * K..g_off + 4 * K]);
        i += 4;
    }
    while i < n {
        let b = usize::from(bslice[i]);
        accum_row_k::<G, K>(hist, counts, b, &ordered_gh[i * K..(i + 1) * K]);
        i += 1;
    }
}

/// Const-generic dense `u8` indexed histogram accumulation with 4-row unrolled index/bin loads
/// and exact ascending accumulation order (`0`-ULP identical to scalar row-by-row).
#[inline]
fn accum_dense_u8_indexed_k<G: GradSample, const K: usize>(
    bins: &[u8],
    indices: &[u32],
    ordered_gh: &[G],
    hist: &mut [HistBin],
    counts: &mut [u32],
) {
    let n = indices.len();
    let mut i = 0usize;
    let n4 = n & !3usize;
    while i < n4 {
        let b0 = usize::from(bins[indices[i] as usize]);
        let b1 = usize::from(bins[indices[i + 1] as usize]);
        let b2 = usize::from(bins[indices[i + 2] as usize]);
        let b3 = usize::from(bins[indices[i + 3] as usize]);
        let g_off = i * K;
        accum_row_k::<G, K>(hist, counts, b0, &ordered_gh[g_off..g_off + K]);
        accum_row_k::<G, K>(hist, counts, b1, &ordered_gh[g_off + K..g_off + 2 * K]);
        accum_row_k::<G, K>(hist, counts, b2, &ordered_gh[g_off + 2 * K..g_off + 3 * K]);
        accum_row_k::<G, K>(hist, counts, b3, &ordered_gh[g_off + 3 * K..g_off + 4 * K]);
        i += 4;
    }
    while i < n {
        let b = usize::from(bins[indices[i] as usize]);
        accum_row_k::<G, K>(hist, counts, b, &ordered_gh[i * K..(i + 1) * K]);
        i += 1;
    }
}

/// Dynamic fallback inner accumulation for `K > 8`.
#[inline(always)]
fn accum_row_dyn<G: GradSample>(
    hist: &mut [HistBin],
    counts: &mut [u32],
    bin: usize,
    src: &[G],
    k_outputs: usize,
) {
    counts[bin] += 1;
    let dst = &mut hist[bin * k_outputs..(bin + 1) * k_outputs];
    for k in 0..k_outputs {
        src[k].accumulate_into(&mut dst[k]);
    }
}

/// Reconstructs `most_freq_bin` for a single feature `nb` bins across all `K` outputs by
/// subtracting non-`mfb` bins from `cell_sums[0..K]`, returning `NeedsRecompute` on `2^20`
/// cancellation or underflow.
#[inline]
pub(crate) fn reconstruct_vector_most_freq_bin(
    hist: &mut [HistBin],
    counts: &mut [u32],
    nb: usize,
    mfb: usize,
    k_outputs: usize,
    cell_sums: &[HistBin],
    cell_count: u32,
) -> SubtractionStatus {
    let mut other_cnt = 0u32;
    for (b, &c) in counts.iter().enumerate().take(nb) {
        if b != mfb {
            other_cnt = other_cnt.saturating_add(c);
        }
    }
    let Some(mfb_cnt) = cell_count.checked_sub(other_cnt) else {
        return SubtractionStatus::NeedsRecompute;
    };
    counts[mfb] = mfb_cnt;
    if mfb_cnt == 0 {
        for k in 0..k_outputs {
            hist[mfb * k_outputs + k] = HistBin::zero();
        }
        return SubtractionStatus::Exact;
    }

    for (k, &parent_k) in cell_sums.iter().enumerate().take(k_outputs) {
        let mut other_sum = HistBin::zero();
        for (b, &c) in counts.iter().enumerate().take(nb) {
            if b != mfb && c > 0 {
                other_sum.add_assign(hist[b * k_outputs + k]);
            }
        }
        let diff = HistBin::subtract(parent_k, other_sum);
        if scalar_diff_cancelled(parent_k, other_sum, diff) {
            return SubtractionStatus::NeedsRecompute;
        }
        hist[mfb * k_outputs + k] = diff;
    }
    SubtractionStatus::Exact
}

/// Accumulates a dense `u8` bin slice over contiguous rows `[row_start .. row_start + len)`
/// using `ordered_gh[0..len * K]` into `(hist, counts)` (does NOT zero `hist`/`counts`).
#[inline]
fn accum_dense_u8_contiguous<G: GradSample>(
    bins: &[u8],
    row_start: usize,
    len: usize,
    ordered_gh: &[G],
    k_outputs: usize,
    hist: &mut [HistBin],
    counts: &mut [u32],
) {
    let bslice = &bins[row_start..row_start + len];
    match k_outputs {
        1 => accum_dense_u8_contiguous_k::<G, 1>(bslice, ordered_gh, hist, counts),
        2 => accum_dense_u8_contiguous_k::<G, 2>(bslice, ordered_gh, hist, counts),
        3 => accum_dense_u8_contiguous_k::<G, 3>(bslice, ordered_gh, hist, counts),
        4 => accum_dense_u8_contiguous_k::<G, 4>(bslice, ordered_gh, hist, counts),
        5 => accum_dense_u8_contiguous_k::<G, 5>(bslice, ordered_gh, hist, counts),
        6 => accum_dense_u8_contiguous_k::<G, 6>(bslice, ordered_gh, hist, counts),
        7 => accum_dense_u8_contiguous_k::<G, 7>(bslice, ordered_gh, hist, counts),
        8 => accum_dense_u8_contiguous_k::<G, 8>(bslice, ordered_gh, hist, counts),
        _ => {
            for (pos, &b) in bslice.iter().enumerate() {
                accum_row_dyn(
                    hist,
                    counts,
                    usize::from(b),
                    &ordered_gh[pos * k_outputs..(pos + 1) * k_outputs],
                    k_outputs,
                );
            }
        }
    }
}

/// Accumulates a dense `u8` bin slice over indexed rows `indices[0..len]` using
/// `ordered_gh[0..len * K]` into `(hist, counts)` (does NOT zero `hist`/`counts`).
#[inline]
fn accum_dense_u8_indexed<G: GradSample>(
    bins: &[u8],
    indices: &[u32],
    ordered_gh: &[G],
    k_outputs: usize,
    hist: &mut [HistBin],
    counts: &mut [u32],
) {
    match k_outputs {
        1 => accum_dense_u8_indexed_k::<G, 1>(bins, indices, ordered_gh, hist, counts),
        2 => accum_dense_u8_indexed_k::<G, 2>(bins, indices, ordered_gh, hist, counts),
        3 => accum_dense_u8_indexed_k::<G, 3>(bins, indices, ordered_gh, hist, counts),
        4 => accum_dense_u8_indexed_k::<G, 4>(bins, indices, ordered_gh, hist, counts),
        5 => accum_dense_u8_indexed_k::<G, 5>(bins, indices, ordered_gh, hist, counts),
        6 => accum_dense_u8_indexed_k::<G, 6>(bins, indices, ordered_gh, hist, counts),
        7 => accum_dense_u8_indexed_k::<G, 7>(bins, indices, ordered_gh, hist, counts),
        8 => accum_dense_u8_indexed_k::<G, 8>(bins, indices, ordered_gh, hist, counts),
        _ => {
            for (pos, &row_u32) in indices.iter().enumerate() {
                let b = usize::from(bins[row_u32 as usize]);
                accum_row_dyn(
                    hist,
                    counts,
                    b,
                    &ordered_gh[pos * k_outputs..(pos + 1) * k_outputs],
                    k_outputs,
                );
            }
        }
    }
}

/// Accumulates a single `FeatureColumn` directly for every row (zeroing `hist[..nb*K]` and
/// `counts[..nb]` first). Works for ALL column encodings including sparse/bundled fallback.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_vector_single_feature_direct<G: GradSample>(
    col: &FeatureColumn,
    meta: &FeatureColumnMeta,
    indices: &[u32],
    contiguous_start: Option<usize>,
    indices_sorted: bool,
    ordered_gh: &[G],
    k_outputs: usize,
    cell_sums: &[HistBin],
    hist: &mut [HistBin],
    counts: &mut [u32],
) {
    let nb = usize::from(meta.num_bins);
    hist[..nb * k_outputs].fill(HistBin::zero());
    counts[..nb].fill(0);
    let len = indices.len();
    if len == 0 || meta.is_trivial {
        return;
    }

    match col {
        FeatureColumn::Trivial { .. } => {
            counts[0] = len as u32;
            hist[..k_outputs].copy_from_slice(&cell_sums[..k_outputs]);
        }
        FeatureColumn::DenseU4 { packed_bins, .. } => {
            if let Some(start) = contiguous_start {
                for pos in 0..len {
                    let r = start + pos;
                    let byte = packed_bins[r >> 1];
                    let b = usize::from(if (r & 1) == 0 { byte & 0x0f } else { byte >> 4 });
                    accum_row_dyn(
                        hist,
                        counts,
                        b,
                        &ordered_gh[pos * k_outputs..(pos + 1) * k_outputs],
                        k_outputs,
                    );
                }
            } else {
                for (pos, &r_u32) in indices.iter().enumerate() {
                    let r = r_u32 as usize;
                    let byte = packed_bins[r >> 1];
                    let b = usize::from(if (r & 1) == 0 { byte & 0x0f } else { byte >> 4 });
                    accum_row_dyn(
                        hist,
                        counts,
                        b,
                        &ordered_gh[pos * k_outputs..(pos + 1) * k_outputs],
                        k_outputs,
                    );
                }
            }
        }
        FeatureColumn::DenseU8 { bins } => {
            if let Some(start) = contiguous_start {
                accum_dense_u8_contiguous(bins, start, len, ordered_gh, k_outputs, hist, counts);
            } else {
                accum_dense_u8_indexed(bins, indices, ordered_gh, k_outputs, hist, counts);
            }
        }
        FeatureColumn::DenseU16 { bins } => {
            if let Some(start) = contiguous_start {
                for (pos, &b) in bins[start..start + len].iter().enumerate() {
                    accum_row_dyn(
                        hist,
                        counts,
                        usize::from(b),
                        &ordered_gh[pos * k_outputs..(pos + 1) * k_outputs],
                        k_outputs,
                    );
                }
            } else {
                for (pos, &r_u32) in indices.iter().enumerate() {
                    let b = usize::from(bins[r_u32 as usize]);
                    accum_row_dyn(
                        hist,
                        counts,
                        b,
                        &ordered_gh[pos * k_outputs..(pos + 1) * k_outputs],
                        k_outputs,
                    );
                }
            }
        }
        FeatureColumn::SparseU8 {
            row_indices,
            bins,
            most_freq_bin,
            ..
        } => {
            let mfb = usize::from(*most_freq_bin);
            if let Some(start) = contiguous_start {
                let end = start + len;
                let sp_start = row_indices.partition_point(|&r| (r as usize) < start);
                let mut sp = sp_start;
                while sp < row_indices.len() {
                    let r = row_indices[sp] as usize;
                    if r >= end {
                        break;
                    }
                    let pos = r - start;
                    accum_row_dyn(
                        hist,
                        counts,
                        usize::from(bins[sp]),
                        &ordered_gh[pos * k_outputs..(pos + 1) * k_outputs],
                        k_outputs,
                    );
                    sp += 1;
                }
                if reconstruct_vector_most_freq_bin(
                    hist, counts, nb, mfb, k_outputs, cell_sums, len as u32,
                ) == SubtractionStatus::NeedsRecompute
                {
                    // Exact cancellation-free direct fallback over every row in `[start..end)`.
                    hist[..nb * k_outputs].fill(HistBin::zero());
                    counts[..nb].fill(0);
                    let mut sp2 = sp_start;
                    for pos in 0..len {
                        let r = start + pos;
                        while sp2 < row_indices.len() && (row_indices[sp2] as usize) < r {
                            sp2 += 1;
                        }
                        let b = if sp2 < row_indices.len() && (row_indices[sp2] as usize) == r {
                            let val = usize::from(bins[sp2]);
                            sp2 += 1;
                            val
                        } else {
                            mfb
                        };
                        accum_row_dyn(
                            hist,
                            counts,
                            b,
                            &ordered_gh[pos * k_outputs..(pos + 1) * k_outputs],
                            k_outputs,
                        );
                    }
                }
            } else {
                // Indexed sparse column: accumulate non-default bins then reconstruct `mfb`
                // identically to the contiguous path (`0`-ULP parity + faster sparse scan).
                if indices_sorted {
                    let mut sp = 0usize;
                    for (pos, &r_u32) in indices.iter().enumerate() {
                        let r = r_u32 as usize;
                        if sp < row_indices.len() && (row_indices[sp] as usize) < r {
                            let next = sp + 1;
                            if next < row_indices.len() && (row_indices[next] as usize) < r {
                                sp += row_indices[sp..].partition_point(|&sr| (sr as usize) < r);
                            } else {
                                sp = next;
                            }
                        }
                        if sp < row_indices.len() && (row_indices[sp] as usize) == r {
                            let val = usize::from(bins[sp]);
                            sp += 1;
                            accum_row_dyn(
                                hist,
                                counts,
                                val,
                                &ordered_gh[pos * k_outputs..(pos + 1) * k_outputs],
                                k_outputs,
                            );
                        }
                    }
                } else {
                    for (pos, &r_u32) in indices.iter().enumerate() {
                        if let Ok(sp) = row_indices.binary_search(&r_u32) {
                            accum_row_dyn(
                                hist,
                                counts,
                                usize::from(bins[sp]),
                                &ordered_gh[pos * k_outputs..(pos + 1) * k_outputs],
                                k_outputs,
                            );
                        }
                    }
                }
                if reconstruct_vector_most_freq_bin(
                    hist, counts, nb, mfb, k_outputs, cell_sums, len as u32,
                ) == SubtractionStatus::NeedsRecompute
                {
                    hist[..nb * k_outputs].fill(HistBin::zero());
                    counts[..nb].fill(0);
                    if indices_sorted {
                        let mut sp = 0usize;
                        for (pos, &r_u32) in indices.iter().enumerate() {
                            let r = r_u32 as usize;
                            if sp < row_indices.len() && (row_indices[sp] as usize) < r {
                                let next = sp + 1;
                                if next < row_indices.len() && (row_indices[next] as usize) < r {
                                    sp +=
                                        row_indices[sp..].partition_point(|&sr| (sr as usize) < r);
                                } else {
                                    sp = next;
                                }
                            }
                            let b = if sp < row_indices.len() && (row_indices[sp] as usize) == r {
                                let val = usize::from(bins[sp]);
                                sp += 1;
                                val
                            } else {
                                mfb
                            };
                            accum_row_dyn(
                                hist,
                                counts,
                                b,
                                &ordered_gh[pos * k_outputs..(pos + 1) * k_outputs],
                                k_outputs,
                            );
                        }
                    } else {
                        for (pos, &r_u32) in indices.iter().enumerate() {
                            let b = match row_indices.binary_search(&r_u32) {
                                Ok(sp) => usize::from(bins[sp]),
                                Err(_) => mfb,
                            };
                            accum_row_dyn(
                                hist,
                                counts,
                                b,
                                &ordered_gh[pos * k_outputs..(pos + 1) * k_outputs],
                                k_outputs,
                            );
                        }
                    }
                }
            }
        }
        FeatureColumn::SparseU16 {
            row_indices,
            bins,
            most_freq_bin,
            ..
        } => {
            let mfb = usize::from(*most_freq_bin);
            if let Some(start) = contiguous_start {
                let end = start + len;
                let sp_start = row_indices.partition_point(|&r| (r as usize) < start);
                let mut sp = sp_start;
                while sp < row_indices.len() {
                    let r = row_indices[sp] as usize;
                    if r >= end {
                        break;
                    }
                    let pos = r - start;
                    accum_row_dyn(
                        hist,
                        counts,
                        usize::from(bins[sp]),
                        &ordered_gh[pos * k_outputs..(pos + 1) * k_outputs],
                        k_outputs,
                    );
                    sp += 1;
                }
                if reconstruct_vector_most_freq_bin(
                    hist, counts, nb, mfb, k_outputs, cell_sums, len as u32,
                ) == SubtractionStatus::NeedsRecompute
                {
                    hist[..nb * k_outputs].fill(HistBin::zero());
                    counts[..nb].fill(0);
                    let mut sp2 = sp_start;
                    for pos in 0..len {
                        let r = start + pos;
                        while sp2 < row_indices.len() && (row_indices[sp2] as usize) < r {
                            sp2 += 1;
                        }
                        let b = if sp2 < row_indices.len() && (row_indices[sp2] as usize) == r {
                            let val = usize::from(bins[sp2]);
                            sp2 += 1;
                            val
                        } else {
                            mfb
                        };
                        accum_row_dyn(
                            hist,
                            counts,
                            b,
                            &ordered_gh[pos * k_outputs..(pos + 1) * k_outputs],
                            k_outputs,
                        );
                    }
                }
            } else {
                if indices_sorted {
                    let mut sp = 0usize;
                    for (pos, &r_u32) in indices.iter().enumerate() {
                        let r = r_u32 as usize;
                        if sp < row_indices.len() && (row_indices[sp] as usize) < r {
                            let next = sp + 1;
                            if next < row_indices.len() && (row_indices[next] as usize) < r {
                                sp += row_indices[sp..].partition_point(|&sr| (sr as usize) < r);
                            } else {
                                sp = next;
                            }
                        }
                        if sp < row_indices.len() && (row_indices[sp] as usize) == r {
                            let val = usize::from(bins[sp]);
                            sp += 1;
                            accum_row_dyn(
                                hist,
                                counts,
                                val,
                                &ordered_gh[pos * k_outputs..(pos + 1) * k_outputs],
                                k_outputs,
                            );
                        }
                    }
                } else {
                    for (pos, &r_u32) in indices.iter().enumerate() {
                        if let Ok(sp) = row_indices.binary_search(&r_u32) {
                            accum_row_dyn(
                                hist,
                                counts,
                                usize::from(bins[sp]),
                                &ordered_gh[pos * k_outputs..(pos + 1) * k_outputs],
                                k_outputs,
                            );
                        }
                    }
                }
                if reconstruct_vector_most_freq_bin(
                    hist, counts, nb, mfb, k_outputs, cell_sums, len as u32,
                ) == SubtractionStatus::NeedsRecompute
                {
                    hist[..nb * k_outputs].fill(HistBin::zero());
                    counts[..nb].fill(0);
                    if indices_sorted {
                        let mut sp = 0usize;
                        for (pos, &r_u32) in indices.iter().enumerate() {
                            let r = r_u32 as usize;
                            if sp < row_indices.len() && (row_indices[sp] as usize) < r {
                                let next = sp + 1;
                                if next < row_indices.len() && (row_indices[next] as usize) < r {
                                    sp +=
                                        row_indices[sp..].partition_point(|&sr| (sr as usize) < r);
                                } else {
                                    sp = next;
                                }
                            }
                            let b = if sp < row_indices.len() && (row_indices[sp] as usize) == r {
                                let val = usize::from(bins[sp]);
                                sp += 1;
                                val
                            } else {
                                mfb
                            };
                            accum_row_dyn(
                                hist,
                                counts,
                                b,
                                &ordered_gh[pos * k_outputs..(pos + 1) * k_outputs],
                                k_outputs,
                            );
                        }
                    } else {
                        for (pos, &r_u32) in indices.iter().enumerate() {
                            let b = match row_indices.binary_search(&r_u32) {
                                Ok(sp) => usize::from(bins[sp]),
                                Err(_) => mfb,
                            };
                            accum_row_dyn(
                                hist,
                                counts,
                                b,
                                &ordered_gh[pos * k_outputs..(pos + 1) * k_outputs],
                                k_outputs,
                            );
                        }
                    }
                }
            }
        }
    }
}

/// Builds a vector histogram for one [`ExecutionGroup`] (`Single` or `Bundle`) into
/// `group_bins[0..span.slot_len * K]` and `group_counts[0..span.slot_len]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_vector_exec_group<G: GradSample>(
    group: ExecutionGroup,
    span: ExecGroupSpan,
    dataset: &QuantizedDataset,
    layout: &LeafHistLayout,
    bundle_workspaces: &[BundleWorkspace],
    indices: &[u32],
    contiguous_start: Option<usize>,
    indices_sorted: bool,
    ordered_gh: &[G],
    k_outputs: usize,
    cell_sums: &[HistBin],
    group_bins: &mut [HistBin],
    group_counts: &mut [u32],
) {
    let len = indices.len();
    match group {
        ExecutionGroup::Single { feature } => {
            let f = feature as usize;
            let col = &dataset.columns()[f];
            let meta = &dataset.column_metas()[f];
            build_vector_single_feature_direct(
                col,
                meta,
                indices,
                contiguous_start,
                indices_sorted,
                ordered_gh,
                k_outputs,
                cell_sums,
                group_bins,
                group_counts,
            );
        }
        ExecutionGroup::Bundle { bundle_id } => {
            let b_idx = bundle_id as usize;
            let bundle = &dataset.bundles()[b_idx];
            let bw = &bundle_workspaces[b_idx];
            let lut = if bw.all_subs_active {
                bw.base_lut.as_slice()
            } else {
                bw.masked_lut.as_slice()
            };

            group_bins[..span.slot_len * k_outputs].fill(HistBin::zero());
            group_counts[..span.slot_len].fill(0);
            if len == 0 {
                return;
            }

            macro_rules! accum_bundle_bin {
                ($bb:expr, $pos:expr) => {{
                    let rel_u32 = lut[usize::from($bb)];
                    if rel_u32 != INACTIVE_BUNDLE_BIN_SLOT {
                        let rel = rel_u32 as usize;
                        let pos = $pos;
                        match k_outputs {
                            1 => accum_row_k::<G, 1>(
                                group_bins,
                                group_counts,
                                rel,
                                &ordered_gh[pos..pos + 1],
                            ),
                            2 => accum_row_k::<G, 2>(
                                group_bins,
                                group_counts,
                                rel,
                                &ordered_gh[pos * 2..(pos + 1) * 2],
                            ),
                            3 => accum_row_k::<G, 3>(
                                group_bins,
                                group_counts,
                                rel,
                                &ordered_gh[pos * 3..(pos + 1) * 3],
                            ),
                            4 => accum_row_k::<G, 4>(
                                group_bins,
                                group_counts,
                                rel,
                                &ordered_gh[pos * 4..(pos + 1) * 4],
                            ),
                            7 => accum_row_k::<G, 7>(
                                group_bins,
                                group_counts,
                                rel,
                                &ordered_gh[pos * 7..(pos + 1) * 7],
                            ),
                            _ => accum_row_dyn(
                                group_bins,
                                group_counts,
                                rel,
                                &ordered_gh[pos * k_outputs..(pos + 1) * k_outputs],
                                k_outputs,
                            ),
                        }
                    }
                }};
            }

            match bundle.column() {
                BundledColumn::DenseU8 { bins } => {
                    if let Some(start) = contiguous_start {
                        for (pos, &bb) in bins[start..start + len].iter().enumerate() {
                            accum_bundle_bin!(bb, pos);
                        }
                    } else {
                        for (pos, &r_u32) in indices.iter().enumerate() {
                            accum_bundle_bin!(bins[r_u32 as usize], pos);
                        }
                    }
                }
                BundledColumn::DenseU16 { bins } => {
                    if let Some(start) = contiguous_start {
                        for (pos, &bb) in bins[start..start + len].iter().enumerate() {
                            accum_bundle_bin!(bb, pos);
                        }
                    } else {
                        for (pos, &r_u32) in indices.iter().enumerate() {
                            accum_bundle_bin!(bins[r_u32 as usize], pos);
                        }
                    }
                }
                BundledColumn::SparseU8 {
                    row_indices, bins, ..
                } => {
                    if let Some(start) = contiguous_start {
                        let end = start + len;
                        let mut sp = row_indices.partition_point(|&r| (r as usize) < start);
                        while sp < row_indices.len() {
                            let r = row_indices[sp] as usize;
                            if r >= end {
                                break;
                            }
                            accum_bundle_bin!(bins[sp], r - start);
                            sp += 1;
                        }
                    } else if indices_sorted {
                        let mut sp = 0usize;
                        for (pos, &r_u32) in indices.iter().enumerate() {
                            let r = r_u32 as usize;
                            if sp < row_indices.len() && (row_indices[sp] as usize) < r {
                                let next = sp + 1;
                                if next < row_indices.len() && (row_indices[next] as usize) < r {
                                    sp +=
                                        row_indices[sp..].partition_point(|&sr| (sr as usize) < r);
                                } else {
                                    sp = next;
                                }
                            }
                            if sp < row_indices.len() && (row_indices[sp] as usize) == r {
                                accum_bundle_bin!(bins[sp], pos);
                                sp += 1;
                            }
                        }
                    } else {
                        for (pos, &r_u32) in indices.iter().enumerate() {
                            if let Ok(sp) = row_indices.binary_search(&r_u32) {
                                accum_bundle_bin!(bins[sp], pos);
                            }
                        }
                    }
                }
                BundledColumn::SparseU16 {
                    row_indices, bins, ..
                } => {
                    if let Some(start) = contiguous_start {
                        let end = start + len;
                        let mut sp = row_indices.partition_point(|&r| (r as usize) < start);
                        while sp < row_indices.len() {
                            let r = row_indices[sp] as usize;
                            if r >= end {
                                break;
                            }
                            accum_bundle_bin!(bins[sp], r - start);
                            sp += 1;
                        }
                    } else if indices_sorted {
                        let mut sp = 0usize;
                        for (pos, &r_u32) in indices.iter().enumerate() {
                            let r = r_u32 as usize;
                            if sp < row_indices.len() && (row_indices[sp] as usize) < r {
                                let next = sp + 1;
                                if next < row_indices.len() && (row_indices[next] as usize) < r {
                                    sp +=
                                        row_indices[sp..].partition_point(|&sr| (sr as usize) < r);
                                } else {
                                    sp = next;
                                }
                            }
                            if sp < row_indices.len() && (row_indices[sp] as usize) == r {
                                accum_bundle_bin!(bins[sp], pos);
                                sp += 1;
                            }
                        }
                    } else {
                        for (pos, &r_u32) in indices.iter().enumerate() {
                            if let Ok(sp) = row_indices.binary_search(&r_u32) {
                                accum_bundle_bin!(bins[sp], pos);
                            }
                        }
                    }
                }
            }

            // Reconstruct `most_freq_bin` per active sub-feature with `2^20` cancellation fallback.
            finalize_vector_bundle_mfb(
                bundle,
                bw,
                span,
                dataset,
                layout,
                indices,
                contiguous_start,
                indices_sorted,
                ordered_gh,
                k_outputs,
                cell_sums,
                group_bins,
                group_counts,
            );
        }
    }
}

/// Accumulates raw bin sums for a row stripe of an [`ExecutionGroup`] (`Single` or `Bundle`)
/// WITHOUT reconstructing `most_freq_bin` on sparse or bundled columns (so multiple stripes can
/// be merged in strict ascending order before a single final `most_freq_bin` reconstruction).
#[allow(clippy::too_many_arguments)]
fn accum_vector_exec_group_raw<G: GradSample>(
    group: ExecutionGroup,
    span: ExecGroupSpan,
    dataset: &QuantizedDataset,
    bundle_workspaces: &[BundleWorkspace],
    indices: &[u32],
    contiguous_start: Option<usize>,
    indices_sorted: bool,
    ordered_gh: &[G],
    k_outputs: usize,
    group_bins: &mut [HistBin],
    group_counts: &mut [u32],
) {
    let len = indices.len();
    match group {
        ExecutionGroup::Single { feature } => {
            let f = feature as usize;
            let col = &dataset.columns()[f];
            let meta = &dataset.column_metas()[f];
            let nb = usize::from(meta.num_bins);
            group_bins[..nb * k_outputs].fill(HistBin::zero());
            group_counts[..nb].fill(0);
            if len == 0 || meta.is_trivial {
                return;
            }
            match col {
                FeatureColumn::Trivial { .. } => {
                    group_counts[0] = len as u32;
                }
                FeatureColumn::DenseU4 { packed_bins, .. } => {
                    if let Some(start) = contiguous_start {
                        for pos in 0..len {
                            let r = start + pos;
                            let byte = packed_bins[r >> 1];
                            let b = usize::from(if (r & 1) == 0 { byte & 0x0f } else { byte >> 4 });
                            accum_row_dyn(
                                group_bins,
                                group_counts,
                                b,
                                &ordered_gh[pos * k_outputs..(pos + 1) * k_outputs],
                                k_outputs,
                            );
                        }
                    } else {
                        for (pos, &r_u32) in indices.iter().enumerate() {
                            let r = r_u32 as usize;
                            let byte = packed_bins[r >> 1];
                            let b = usize::from(if (r & 1) == 0 { byte & 0x0f } else { byte >> 4 });
                            accum_row_dyn(
                                group_bins,
                                group_counts,
                                b,
                                &ordered_gh[pos * k_outputs..(pos + 1) * k_outputs],
                                k_outputs,
                            );
                        }
                    }
                }
                FeatureColumn::DenseU8 { bins } => {
                    if let Some(start) = contiguous_start {
                        accum_dense_u8_contiguous(
                            bins,
                            start,
                            len,
                            ordered_gh,
                            k_outputs,
                            group_bins,
                            group_counts,
                        );
                    } else {
                        accum_dense_u8_indexed(
                            bins,
                            indices,
                            ordered_gh,
                            k_outputs,
                            group_bins,
                            group_counts,
                        );
                    }
                }
                FeatureColumn::DenseU16 { bins } => {
                    if let Some(start) = contiguous_start {
                        for (pos, &b) in bins[start..start + len].iter().enumerate() {
                            accum_row_dyn(
                                group_bins,
                                group_counts,
                                usize::from(b),
                                &ordered_gh[pos * k_outputs..(pos + 1) * k_outputs],
                                k_outputs,
                            );
                        }
                    } else {
                        for (pos, &r_u32) in indices.iter().enumerate() {
                            let b = usize::from(bins[r_u32 as usize]);
                            accum_row_dyn(
                                group_bins,
                                group_counts,
                                b,
                                &ordered_gh[pos * k_outputs..(pos + 1) * k_outputs],
                                k_outputs,
                            );
                        }
                    }
                }
                FeatureColumn::SparseU8 {
                    row_indices, bins, ..
                } => {
                    if let Some(start) = contiguous_start {
                        let end = start + len;
                        let mut sp = row_indices.partition_point(|&r| (r as usize) < start);
                        while sp < row_indices.len() {
                            let r = row_indices[sp] as usize;
                            if r >= end {
                                break;
                            }
                            let pos = r - start;
                            accum_row_dyn(
                                group_bins,
                                group_counts,
                                usize::from(bins[sp]),
                                &ordered_gh[pos * k_outputs..(pos + 1) * k_outputs],
                                k_outputs,
                            );
                            sp += 1;
                        }
                    } else if indices_sorted {
                        let first_r = indices[0] as usize;
                        let mut sp = row_indices.partition_point(|&sr| (sr as usize) < first_r);
                        for (pos, &r_u32) in indices.iter().enumerate() {
                            let r = r_u32 as usize;
                            if sp < row_indices.len() && (row_indices[sp] as usize) < r {
                                let next = sp + 1;
                                if next < row_indices.len() && (row_indices[next] as usize) < r {
                                    sp +=
                                        row_indices[sp..].partition_point(|&sr| (sr as usize) < r);
                                } else {
                                    sp = next;
                                }
                            }
                            if sp < row_indices.len() && (row_indices[sp] as usize) == r {
                                accum_row_dyn(
                                    group_bins,
                                    group_counts,
                                    usize::from(bins[sp]),
                                    &ordered_gh[pos * k_outputs..(pos + 1) * k_outputs],
                                    k_outputs,
                                );
                                sp += 1;
                            }
                        }
                    } else {
                        for (pos, &r_u32) in indices.iter().enumerate() {
                            if let Ok(sp) = row_indices.binary_search(&r_u32) {
                                accum_row_dyn(
                                    group_bins,
                                    group_counts,
                                    usize::from(bins[sp]),
                                    &ordered_gh[pos * k_outputs..(pos + 1) * k_outputs],
                                    k_outputs,
                                );
                            }
                        }
                    }
                }
                FeatureColumn::SparseU16 {
                    row_indices, bins, ..
                } => {
                    if let Some(start) = contiguous_start {
                        let end = start + len;
                        let mut sp = row_indices.partition_point(|&r| (r as usize) < start);
                        while sp < row_indices.len() {
                            let r = row_indices[sp] as usize;
                            if r >= end {
                                break;
                            }
                            let pos = r - start;
                            accum_row_dyn(
                                group_bins,
                                group_counts,
                                usize::from(bins[sp]),
                                &ordered_gh[pos * k_outputs..(pos + 1) * k_outputs],
                                k_outputs,
                            );
                            sp += 1;
                        }
                    } else if indices_sorted {
                        let first_r = indices[0] as usize;
                        let mut sp = row_indices.partition_point(|&sr| (sr as usize) < first_r);
                        for (pos, &r_u32) in indices.iter().enumerate() {
                            let r = r_u32 as usize;
                            if sp < row_indices.len() && (row_indices[sp] as usize) < r {
                                let next = sp + 1;
                                if next < row_indices.len() && (row_indices[next] as usize) < r {
                                    sp +=
                                        row_indices[sp..].partition_point(|&sr| (sr as usize) < r);
                                } else {
                                    sp = next;
                                }
                            }
                            if sp < row_indices.len() && (row_indices[sp] as usize) == r {
                                accum_row_dyn(
                                    group_bins,
                                    group_counts,
                                    usize::from(bins[sp]),
                                    &ordered_gh[pos * k_outputs..(pos + 1) * k_outputs],
                                    k_outputs,
                                );
                                sp += 1;
                            }
                        }
                    } else {
                        for (pos, &r_u32) in indices.iter().enumerate() {
                            if let Ok(sp) = row_indices.binary_search(&r_u32) {
                                accum_row_dyn(
                                    group_bins,
                                    group_counts,
                                    usize::from(bins[sp]),
                                    &ordered_gh[pos * k_outputs..(pos + 1) * k_outputs],
                                    k_outputs,
                                );
                            }
                        }
                    }
                }
            }
        }
        ExecutionGroup::Bundle { bundle_id } => {
            let b_idx = bundle_id as usize;
            let bundle = &dataset.bundles()[b_idx];
            let bw = &bundle_workspaces[b_idx];
            let lut = if bw.all_subs_active {
                bw.base_lut.as_slice()
            } else {
                bw.masked_lut.as_slice()
            };

            group_bins[..span.slot_len * k_outputs].fill(HistBin::zero());
            group_counts[..span.slot_len].fill(0);
            if len == 0 {
                return;
            }

            macro_rules! accum_bundle_bin_raw {
                ($bb:expr, $pos:expr) => {{
                    let rel_u32 = lut[usize::from($bb)];
                    if rel_u32 != INACTIVE_BUNDLE_BIN_SLOT {
                        let rel = rel_u32 as usize;
                        let pos = $pos;
                        match k_outputs {
                            1 => accum_row_k::<G, 1>(
                                group_bins,
                                group_counts,
                                rel,
                                &ordered_gh[pos..pos + 1],
                            ),
                            2 => accum_row_k::<G, 2>(
                                group_bins,
                                group_counts,
                                rel,
                                &ordered_gh[pos * 2..(pos + 1) * 2],
                            ),
                            3 => accum_row_k::<G, 3>(
                                group_bins,
                                group_counts,
                                rel,
                                &ordered_gh[pos * 3..(pos + 1) * 3],
                            ),
                            4 => accum_row_k::<G, 4>(
                                group_bins,
                                group_counts,
                                rel,
                                &ordered_gh[pos * 4..(pos + 1) * 4],
                            ),
                            7 => accum_row_k::<G, 7>(
                                group_bins,
                                group_counts,
                                rel,
                                &ordered_gh[pos * 7..(pos + 1) * 7],
                            ),
                            _ => accum_row_dyn(
                                group_bins,
                                group_counts,
                                rel,
                                &ordered_gh[pos * k_outputs..(pos + 1) * k_outputs],
                                k_outputs,
                            ),
                        }
                    }
                }};
            }

            match bundle.column() {
                BundledColumn::DenseU8 { bins } => {
                    if let Some(start) = contiguous_start {
                        for (pos, &bb) in bins[start..start + len].iter().enumerate() {
                            accum_bundle_bin_raw!(bb, pos);
                        }
                    } else {
                        for (pos, &r_u32) in indices.iter().enumerate() {
                            accum_bundle_bin_raw!(bins[r_u32 as usize], pos);
                        }
                    }
                }
                BundledColumn::DenseU16 { bins } => {
                    if let Some(start) = contiguous_start {
                        for (pos, &bb) in bins[start..start + len].iter().enumerate() {
                            accum_bundle_bin_raw!(bb, pos);
                        }
                    } else {
                        for (pos, &r_u32) in indices.iter().enumerate() {
                            accum_bundle_bin_raw!(bins[r_u32 as usize], pos);
                        }
                    }
                }
                BundledColumn::SparseU8 {
                    row_indices, bins, ..
                } => {
                    if let Some(start) = contiguous_start {
                        let end = start + len;
                        let mut sp = row_indices.partition_point(|&r| (r as usize) < start);
                        while sp < row_indices.len() {
                            let r = row_indices[sp] as usize;
                            if r >= end {
                                break;
                            }
                            accum_bundle_bin_raw!(bins[sp], r - start);
                            sp += 1;
                        }
                    } else if indices_sorted {
                        let first_r = indices[0] as usize;
                        let mut sp = row_indices.partition_point(|&sr| (sr as usize) < first_r);
                        for (pos, &r_u32) in indices.iter().enumerate() {
                            let r = r_u32 as usize;
                            if sp < row_indices.len() && (row_indices[sp] as usize) < r {
                                let next = sp + 1;
                                if next < row_indices.len() && (row_indices[next] as usize) < r {
                                    sp +=
                                        row_indices[sp..].partition_point(|&sr| (sr as usize) < r);
                                } else {
                                    sp = next;
                                }
                            }
                            if sp < row_indices.len() && (row_indices[sp] as usize) == r {
                                accum_bundle_bin_raw!(bins[sp], pos);
                                sp += 1;
                            }
                        }
                    } else {
                        for (pos, &r_u32) in indices.iter().enumerate() {
                            if let Ok(sp) = row_indices.binary_search(&r_u32) {
                                accum_bundle_bin_raw!(bins[sp], pos);
                            }
                        }
                    }
                }
                BundledColumn::SparseU16 {
                    row_indices, bins, ..
                } => {
                    if let Some(start) = contiguous_start {
                        let end = start + len;
                        let mut sp = row_indices.partition_point(|&r| (r as usize) < start);
                        while sp < row_indices.len() {
                            let r = row_indices[sp] as usize;
                            if r >= end {
                                break;
                            }
                            accum_bundle_bin_raw!(bins[sp], r - start);
                            sp += 1;
                        }
                    } else if indices_sorted {
                        let first_r = indices[0] as usize;
                        let mut sp = row_indices.partition_point(|&sr| (sr as usize) < first_r);
                        for (pos, &r_u32) in indices.iter().enumerate() {
                            let r = r_u32 as usize;
                            if sp < row_indices.len() && (row_indices[sp] as usize) < r {
                                let next = sp + 1;
                                if next < row_indices.len() && (row_indices[next] as usize) < r {
                                    sp +=
                                        row_indices[sp..].partition_point(|&sr| (sr as usize) < r);
                                } else {
                                    sp = next;
                                }
                            }
                            if sp < row_indices.len() && (row_indices[sp] as usize) == r {
                                accum_bundle_bin_raw!(bins[sp], pos);
                                sp += 1;
                            }
                        }
                    } else {
                        for (pos, &r_u32) in indices.iter().enumerate() {
                            if let Ok(sp) = row_indices.binary_search(&r_u32) {
                                accum_bundle_bin_raw!(bins[sp], pos);
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Reconstructs `most_freq_bin` for all active sub-features of a [`FeatureBundle`] with `2^20`
/// direct recompute fallback.
#[allow(clippy::too_many_arguments)]
fn finalize_vector_bundle_mfb<G: GradSample>(
    bundle: &arborsum_core::dataset::FeatureBundle,
    bw: &BundleWorkspace,
    span: ExecGroupSpan,
    dataset: &QuantizedDataset,
    layout: &LeafHistLayout,
    indices: &[u32],
    contiguous_start: Option<usize>,
    indices_sorted: bool,
    ordered_gh: &[G],
    k_outputs: usize,
    cell_sums: &[HistBin],
    group_bins: &mut [HistBin],
    group_counts: &mut [u32],
) {
    let len = indices.len();
    let layout_feats = layout.features();
    for (sub_pos, sub_feat) in bundle.sub_features().iter().enumerate() {
        if !bw.active_sub_flags[sub_pos] {
            continue;
        }
        let sf = sub_feat.feature as usize;
        let fm = layout_feats[sf];
        let rel_off = fm.slot_offset - span.slot_start;
        let meta = &dataset.column_metas()[sf];
        let nb = usize::from(meta.num_bins);
        let mfb = usize::from(meta.most_freq_bin);
        let sub_bins = &mut group_bins[rel_off * k_outputs..(rel_off + nb) * k_outputs];
        let sub_counts = &mut group_counts[rel_off..rel_off + nb];
        if reconstruct_vector_most_freq_bin(
            sub_bins, sub_counts, nb, mfb, k_outputs, cell_sums, len as u32,
        ) == SubtractionStatus::NeedsRecompute
        {
            build_vector_single_feature_direct(
                &dataset.columns()[sf],
                meta,
                indices,
                contiguous_start,
                indices_sorted,
                ordered_gh,
                k_outputs,
                cell_sums,
                sub_bins,
                sub_counts,
            );
        }
    }
}

/// Finalizes `most_freq_bin` after merging raw stripes of an [`ExecutionGroup`].
#[allow(clippy::too_many_arguments)]
fn finalize_vector_exec_group_mfb<G: GradSample>(
    group: ExecutionGroup,
    span: ExecGroupSpan,
    dataset: &QuantizedDataset,
    layout: &LeafHistLayout,
    bundle_workspaces: &[BundleWorkspace],
    indices: &[u32],
    contiguous_start: Option<usize>,
    indices_sorted: bool,
    ordered_gh: &[G],
    k_outputs: usize,
    cell_sums: &[HistBin],
    group_bins: &mut [HistBin],
    group_counts: &mut [u32],
) {
    let len = indices.len();
    if len == 0 {
        return;
    }
    match group {
        ExecutionGroup::Single { feature } => {
            let f = feature as usize;
            let col = &dataset.columns()[f];
            let meta = &dataset.column_metas()[f];
            let nb = usize::from(meta.num_bins);
            match col {
                FeatureColumn::Trivial { .. } => {
                    group_counts[0] = len as u32;
                    group_bins[..k_outputs].copy_from_slice(&cell_sums[..k_outputs]);
                }
                FeatureColumn::SparseU8 { most_freq_bin, .. } => {
                    let mfb = usize::from(*most_freq_bin);
                    if reconstruct_vector_most_freq_bin(
                        &mut group_bins[..nb * k_outputs],
                        &mut group_counts[..nb],
                        nb,
                        mfb,
                        k_outputs,
                        cell_sums,
                        len as u32,
                    ) == SubtractionStatus::NeedsRecompute
                    {
                        build_vector_single_feature_direct(
                            col,
                            meta,
                            indices,
                            contiguous_start,
                            indices_sorted,
                            ordered_gh,
                            k_outputs,
                            cell_sums,
                            &mut group_bins[..nb * k_outputs],
                            &mut group_counts[..nb],
                        );
                    }
                }
                FeatureColumn::SparseU16 { most_freq_bin, .. } => {
                    let mfb = usize::from(*most_freq_bin);
                    if reconstruct_vector_most_freq_bin(
                        &mut group_bins[..nb * k_outputs],
                        &mut group_counts[..nb],
                        nb,
                        mfb,
                        k_outputs,
                        cell_sums,
                        len as u32,
                    ) == SubtractionStatus::NeedsRecompute
                    {
                        build_vector_single_feature_direct(
                            col,
                            meta,
                            indices,
                            contiguous_start,
                            indices_sorted,
                            ordered_gh,
                            k_outputs,
                            cell_sums,
                            &mut group_bins[..nb * k_outputs],
                            &mut group_counts[..nb],
                        );
                    }
                }
                _ => {}
            }
        }
        ExecutionGroup::Bundle { bundle_id } => {
            let b_idx = bundle_id as usize;
            finalize_vector_bundle_mfb(
                &dataset.bundles()[b_idx],
                &bundle_workspaces[b_idx],
                span,
                dataset,
                layout,
                indices,
                contiguous_start,
                indices_sorted,
                ordered_gh,
                k_outputs,
                cell_sums,
                group_bins,
                group_counts,
            );
        }
    }
}

/// Scalar `K == 1` fast path using existing `arborsum_core::kernels::build_column_histogram_*`
/// for single-feature execution groups (reusing AVX2 / 4-buffer stack unrolling).
#[allow(clippy::too_many_arguments)]
fn build_scalar_exec_group_f32(
    group: ExecutionGroup,
    span: ExecGroupSpan,
    dataset: &QuantizedDataset,
    layout: &LeafHistLayout,
    bundle_workspaces: &[BundleWorkspace],
    indices: &[u32],
    contiguous_start: Option<usize>,
    indices_sorted: bool,
    ordered_gh: &[GradHess],
    cell_sum: HistBin,
    group_bins: &mut [HistBin],
    group_counts: &mut [u32],
) {
    if let ExecutionGroup::Single { feature } = group {
        let f = feature as usize;
        let col = &dataset.columns()[f];
        let meta = &dataset.column_metas()[f];
        let nb = usize::from(meta.num_bins);
        if let Some(start) = contiguous_start {
            if build_column_histogram_contiguous(
                col,
                meta,
                start..start + indices.len(),
                ordered_gh,
                cell_sum,
                &mut group_bins[..nb],
                &mut group_counts[..nb],
                KernelBackend::Auto,
            )
            .is_ok()
            {
                return;
            }
        } else if build_column_histogram_indexed(
            col,
            meta,
            indices,
            ordered_gh,
            Some(indices_sorted),
            cell_sum,
            &mut group_bins[..nb],
            &mut group_counts[..nb],
            KernelBackend::Auto,
        )
        .is_ok()
        {
            return;
        }
    }
    build_vector_exec_group(
        group,
        span,
        dataset,
        layout,
        bundle_workspaces,
        indices,
        contiguous_start,
        indices_sorted,
        ordered_gh,
        1,
        &[cell_sum],
        group_bins,
        group_counts,
    );
}

/// Scalar `K == 1` `f64` fast path using existing `arborsum_core::kernels::build_column_histogram_*_f64`.
#[allow(clippy::too_many_arguments)]
fn build_scalar_exec_group_f64(
    group: ExecutionGroup,
    span: ExecGroupSpan,
    dataset: &QuantizedDataset,
    layout: &LeafHistLayout,
    bundle_workspaces: &[BundleWorkspace],
    indices: &[u32],
    contiguous_start: Option<usize>,
    indices_sorted: bool,
    ordered_gh: &[GradHessF64],
    cell_sum: HistBin,
    group_bins: &mut [HistBin],
    group_counts: &mut [u32],
) {
    if let ExecutionGroup::Single { feature } = group {
        let f = feature as usize;
        let col = &dataset.columns()[f];
        let meta = &dataset.column_metas()[f];
        let nb = usize::from(meta.num_bins);
        if let Some(start) = contiguous_start {
            if build_column_histogram_contiguous_f64(
                col,
                meta,
                start..start + indices.len(),
                ordered_gh,
                cell_sum,
                &mut group_bins[..nb],
                &mut group_counts[..nb],
                KernelBackend::Auto,
            )
            .is_ok()
            {
                return;
            }
        } else if build_column_histogram_indexed_f64(
            col,
            meta,
            indices,
            ordered_gh,
            Some(indices_sorted),
            cell_sum,
            &mut group_bins[..nb],
            &mut group_counts[..nb],
            KernelBackend::Auto,
        )
        .is_ok()
        {
            return;
        }
    }
    build_vector_exec_group(
        group,
        span,
        dataset,
        layout,
        bundle_workspaces,
        indices,
        contiguous_start,
        indices_sorted,
        ordered_gh,
        1,
        &[cell_sum],
        group_bins,
        group_counts,
    );
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn subtract_vector_feature_guarded_k<const K: usize>(
    parent_bins: &[HistBin],
    parent_counts: &[u32],
    built_bins: &[HistBin],
    built_counts: &[u32],
    nb: usize,
    dst_bins: &mut [HistBin],
    dst_counts: &mut [u32],
) -> SubtractionStatus {
    let (p_chunks, _) = parent_bins[..nb * K].as_chunks::<K>();
    let (b_chunks, _) = built_bins[..nb * K].as_chunks::<K>();
    let (d_chunks, _) = dst_bins[..nb * K].as_chunks_mut::<K>();
    for (b, ((p_row, b_row), d_row)) in p_chunks
        .iter()
        .zip(b_chunks.iter())
        .zip(d_chunks.iter_mut())
        .enumerate()
    {
        let Some(dc) = parent_counts[b].checked_sub(built_counts[b]) else {
            return SubtractionStatus::NeedsRecompute;
        };
        dst_counts[b] = dc;
        if dc == 0 {
            for d in d_row.iter_mut() {
                *d = HistBin::zero();
            }
        } else {
            for k in 0..K {
                let p_bk = p_row[k];
                let b_bk = b_row[k];
                let diff = HistBin::subtract(p_bk, b_bk);
                if scalar_diff_cancelled(p_bk, b_bk, diff) {
                    return SubtractionStatus::NeedsRecompute;
                }
                d_row[k] = diff;
            }
        }
    }
    SubtractionStatus::Exact
}

/// Guarded per-feature vector histogram subtraction (`dst = parent - built`) with exact
/// `dc == 0 => zero all K` and `2^20` cancellation check on every `(bin, k)`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn subtract_vector_feature_guarded(
    parent_bins: &[HistBin],
    parent_counts: &[u32],
    built_bins: &[HistBin],
    built_counts: &[u32],
    nb: usize,
    k_outputs: usize,
    dst_bins: &mut [HistBin],
    dst_counts: &mut [u32],
) -> SubtractionStatus {
    match k_outputs {
        1 => subtract_vector_feature_guarded_k::<1>(
            parent_bins,
            parent_counts,
            built_bins,
            built_counts,
            nb,
            dst_bins,
            dst_counts,
        ),
        2 => subtract_vector_feature_guarded_k::<2>(
            parent_bins,
            parent_counts,
            built_bins,
            built_counts,
            nb,
            dst_bins,
            dst_counts,
        ),
        3 => subtract_vector_feature_guarded_k::<3>(
            parent_bins,
            parent_counts,
            built_bins,
            built_counts,
            nb,
            dst_bins,
            dst_counts,
        ),
        4 => subtract_vector_feature_guarded_k::<4>(
            parent_bins,
            parent_counts,
            built_bins,
            built_counts,
            nb,
            dst_bins,
            dst_counts,
        ),
        7 => subtract_vector_feature_guarded_k::<7>(
            parent_bins,
            parent_counts,
            built_bins,
            built_counts,
            nb,
            dst_bins,
            dst_counts,
        ),
        _ => {
            for b in 0..nb {
                let Some(dc) = parent_counts[b].checked_sub(built_counts[b]) else {
                    return SubtractionStatus::NeedsRecompute;
                };
                dst_counts[b] = dc;
                let off = b * k_outputs;
                if dc == 0 {
                    dst_bins[off..off + k_outputs].fill(HistBin::zero());
                } else {
                    for k in 0..k_outputs {
                        let p_bk = parent_bins[off + k];
                        let b_bk = built_bins[off + k];
                        let diff = HistBin::subtract(p_bk, b_bk);
                        if scalar_diff_cancelled(p_bk, b_bk, diff) {
                            return SubtractionStatus::NeedsRecompute;
                        }
                        dst_bins[off + k] = diff;
                    }
                }
            }
            SubtractionStatus::Exact
        }
    }
}

// ============================================================================
// Oblivious Level Split Evaluation (Exact Part 2.3 Equations)
// ============================================================================

/// Per-thread pre-allocated scratch for zero-allocation oblivious level split evaluation.
#[derive(Clone, Debug)]
struct ObliviousSplitThreadScratch {
    left_sums: Vec<HistBin>,
    left_cnts: Vec<u32>,
    parent_gains: Vec<f64>,
    level_bin_cnt: Vec<u32>,
    /// Per-bin accumulated gain sum for cell-outer L1d-resident numerical split scanning.
    bin_gains: Vec<f64>,
    /// Per-bin non-empty valid-cell split marker (`0`/`1`) for cell-outer numerical scanning.
    bin_split_any: Vec<u8>,
    cat_entries: Vec<CatBinEntry>,
    cat_agg_sums: Vec<HistBin>,
    cat_cell_active_sums: Vec<HistBin>,
    cat_cell_active_cnts: Vec<u32>,
    cat_left_bins: Vec<u16>,
    best_cat_left_bins: Vec<u16>,
    /// Single-group stripe scratch for deterministic parallel accumulation on wide/shallow cells.
    stripe_bins: AlignedVec<HistBin, 64>,
    stripe_counts: AlignedVec<u32, 64>,
}

impl ObliviousSplitThreadScratch {
    fn try_new(
        max_cells: usize,
        k_outputs: usize,
        max_feature_bins: usize,
        max_group_padded_bins: usize,
    ) -> Result<Self> {
        let ck = max_cells.saturating_mul(k_outputs);
        Ok(Self {
            left_sums: vec![HistBin::zero(); ck],
            left_cnts: vec![0u32; max_cells],
            parent_gains: vec![0.0_f64; ck],
            level_bin_cnt: vec![0u32; max_feature_bins],
            bin_gains: vec![0.0_f64; max_feature_bins],
            bin_split_any: vec![0u8; max_feature_bins],
            cat_entries: Vec::with_capacity(max_feature_bins),
            cat_agg_sums: vec![HistBin::zero(); max_feature_bins.saturating_mul(k_outputs)],
            cat_cell_active_sums: vec![HistBin::zero(); ck],
            cat_cell_active_cnts: vec![0u32; max_cells],
            cat_left_bins: Vec::with_capacity(max_feature_bins),
            best_cat_left_bins: Vec::with_capacity(max_feature_bins),
            stripe_bins: AlignedVec::try_zeroed(max_group_padded_bins.saturating_mul(k_outputs))?,
            stripe_counts: AlignedVec::try_zeroed(max_group_padded_bins)?,
        })
    }
}

/// Internal winning level split candidate across all `2^l` cells.
#[derive(Clone, Copy, Debug)]
struct LevelSplitCandidate {
    gain: f64,
    feature: usize,
    threshold_bin: u16,
    default_left: bool,
    is_categorical: bool,
}

impl LevelSplitCandidate {
    #[inline]
    fn is_better_than(&self, other: &Self) -> bool {
        if !self.gain.is_finite() {
            return false;
        }
        if !other.gain.is_finite() {
            return true;
        }
        if self.gain != other.gain {
            self.gain > other.gain
        } else {
            (self.feature, self.threshold_bin, !self.default_left)
                < (other.feature, other.threshold_bin, !other.default_left)
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum ObliviousCatWinnerKind {
    OneHot(u16),
    PureMissing,
    FisherPrefix(usize),
}

/// Evaluates the exact multi-cell, multi-output gain sum `sum_{c, k} DeltaGain(c, k)` for a
/// single candidate split across `non_empty_cells` (strictly per `#54` Part 2.3).
#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_level_candidate_gain<F>(
    non_empty_cells: &[usize],
    k_outputs: usize,
    cell_ranges: &[NodeRange],
    cell_sums: &[HistBin],
    cell_weights: &[f64],
    cell_bounds: &[MonotoneBounds],
    parent_gains: &[f64],
    left_cnts: &[u32],
    left_sums: &[HistBin],
    eff_min_samples: u32,
    growth: &TreeGrowthConfig,
    eff_reg: &RegularizationConfig,
    monotone_sign: i8,
    gain_threshold: f64,
    mut right_sum_fn: F,
) -> Option<f64>
where
    F: FnMut(usize, usize, HistBin) -> HistBin,
{
    let mut total_left = 0u64;
    let mut total_right = 0u64;
    for &c in non_empty_cells {
        let n_c = cell_ranges[c].len as u32;
        let nl = left_cnts[c];
        let nr = n_c.saturating_sub(nl);
        total_left += u64::from(nl);
        total_right += u64::from(nr);
    }
    if total_left < u64::from(eff_min_samples) || total_right < u64::from(eff_min_samples) {
        return None;
    }

    let fast_unconstrained = eff_reg.reg_alpha == 0.0
        && eff_reg.max_delta_step.is_none()
        && eff_reg.path_smooth == 0.0
        && monotone_sign == 0
        && non_empty_cells.iter().all(|&c| {
            let ck_base = c * k_outputs;
            (0..k_outputs).all(|k| cell_bounds[ck_base + k].is_unconstrained())
        });

    let mut total_gain = 0.0_f64;
    let mut at_least_one_cell_split = false;

    if fast_unconstrained {
        let reg_lambda = eff_reg.reg_lambda;
        let min_child_weight = growth.min_child_weight;
        for &c in non_empty_cells {
            let n_c = cell_ranges[c].len as u32;
            let nl = left_cnts[c];
            let Some(nr) = n_c.checked_sub(nl) else {
                continue;
            };
            if nl < eff_min_samples || nr < eff_min_samples {
                continue;
            }
            let ck_base = c * k_outputs;
            for k in 0..k_outputs {
                let ck = ck_base + k;
                let l_sum = left_sums[ck];
                let r_sum = right_sum_fn(c, k, l_sum);
                if !l_sum.sum_grad.is_finite()
                    || !l_sum.sum_hess.is_finite()
                    || !r_sum.sum_grad.is_finite()
                    || !r_sum.sum_hess.is_finite()
                    || l_sum.sum_hess <= 0.0
                    || r_sum.sum_hess <= 0.0
                    || l_sum.sum_hess < min_child_weight
                    || r_sum.sum_hess < min_child_weight
                {
                    continue;
                }
                let dl = l_sum.sum_hess + reg_lambda;
                let dr = r_sum.sum_hess + reg_lambda;
                if dl <= 0.0 || dr <= 0.0 {
                    continue;
                }
                if (dl < 1e-150 && !(-l_sum.sum_grad / dl).is_finite())
                    || (dr < 1e-150 && !(-r_sum.sum_grad / dr).is_finite())
                {
                    continue;
                }
                at_least_one_cell_split = true;
                let lg = (l_sum.sum_grad * l_sum.sum_grad) / dl;
                let rg = (r_sum.sum_grad * r_sum.sum_grad) / dr;
                total_gain += lg + rg - parent_gains[ck];
            }
        }
        if !at_least_one_cell_split || !total_gain.is_finite() || total_gain <= gain_threshold {
            return None;
        }
        return Some(total_gain);
    }

    let single_cell = non_empty_cells.len() == 1;

    for &c in non_empty_cells {
        let n_c = cell_ranges[c].len as u32;
        let nl = left_cnts[c];
        let Some(nr) = n_c.checked_sub(nl) else {
            continue;
        };
        if nl < eff_min_samples || nr < eff_min_samples {
            continue;
        }
        let ck_base = c * k_outputs;
        for k in 0..k_outputs {
            let ck = ck_base + k;
            let l_sum = left_sums[ck];
            let r_sum = right_sum_fn(c, k, l_sum);
            if !l_sum.sum_grad.is_finite()
                || !l_sum.sum_hess.is_finite()
                || !r_sum.sum_grad.is_finite()
                || !r_sum.sum_hess.is_finite()
                || l_sum.sum_hess <= 0.0
                || r_sum.sum_hess <= 0.0
                || l_sum.sum_hess < growth.min_child_weight
                || r_sum.sum_hess < growth.min_child_weight
            {
                continue;
            }
            let bounds = cell_bounds[ck];
            let pw = cell_weights[ck];
            let wl = compute_leaf_weight_with_bounds(l_sum, nl, eff_reg, Some(pw), bounds);
            let wr = compute_leaf_weight_with_bounds(r_sum, nr, eff_reg, Some(pw), bounds);
            if !wl.is_finite() || !wr.is_finite() {
                continue;
            }
            if (monotone_sign == 1 && wl > wr) || (monotone_sign == -1 && wl < wr) {
                if single_cell {
                    return None;
                }
                // Multi-cell isotonic pooling: clamp both children to pooled cell weight.
                let w_pool =
                    compute_leaf_weight_with_bounds(cell_sums[ck], n_c, eff_reg, Some(pw), bounds);
                let lg = leaf_gain_with_bounds(l_sum, eff_reg, w_pool, bounds);
                let rg = leaf_gain_with_bounds(r_sum, eff_reg, w_pool, bounds);
                total_gain += lg + rg - parent_gains[ck];
            } else {
                at_least_one_cell_split = true;
                let lg = leaf_gain_with_bounds(l_sum, eff_reg, wl, bounds);
                let rg = leaf_gain_with_bounds(r_sum, eff_reg, wr, bounds);
                total_gain += lg + rg - parent_gains[ck];
            }
        }
    }

    if !at_least_one_cell_split || !total_gain.is_finite() || total_gain <= gain_threshold {
        return None;
    }
    Some(total_gain)
}

/// Cold exact suffix summation fallback for a single `(cell, k)` when scalar `parent - left`
/// triggers `2^20` cancellation inside the cell-outer numerical scanner.
#[cold]
#[inline(never)]
fn oblivious_right_sum_exact_k<const K: usize>(
    c_bin: &[HistBin],
    c_cnt: &[u32],
    start_b: usize,
    k_fin: usize,
    k: usize,
) -> HistBin {
    let mut exact = HistBin::zero();
    for b in start_b..k_fin {
        if c_cnt[b] > 0 {
            exact.add_assign(c_bin[b * K + k]);
        }
    }
    exact
}

/// Cell-outer L1d-resident unconstrained numerical level-split scanner specialized for const `K`.
///
/// Visits each cell `c` in `non_empty_cells` sequentially in ascending order, keeping `c`'s entire
/// contiguous `[0..k_fin, 0..K]` histogram hot in L1d and `left_sum: [HistBin; K]` in registers,
/// accumulating `bin_gains[t]` in the exact `((0.0 + dg(c_0, 0)) + dg(c_0, 1)) + ...` order for
/// `0`-ULP bit-for-bit identity with the general bin-outer `eval_level_candidate_gain` path.
#[allow(clippy::too_many_arguments)]
fn evaluate_oblivious_numerical_fast_unconstrained_k<const K: usize>(
    feature: usize,
    slot_off: usize,
    k_fin: usize,
    total_samples: u64,
    total_fin_cnt: u64,
    cell_bins: &[HistBin],
    cell_counts: &[u32],
    cell_bin_stride: usize,
    cell_cnt_stride: usize,
    non_empty_cells: &[usize],
    cell_ranges: &[NodeRange],
    cell_sums: &[HistBin],
    growth: &TreeGrowthConfig,
    reg_lambda: f64,
    gain_threshold: f64,
    scratch: &mut ObliviousSplitThreadScratch,
) -> Option<LevelSplitCandidate> {
    let n_cuts = k_fin.saturating_sub(1);
    if n_cuts == 0 {
        return None;
    }

    let eff_min_samples = growth.min_child_samples;
    let min_child_weight = growth.min_child_weight;
    let two_min_samples = eff_min_samples.saturating_mul(2);

    let bin_gains = &mut scratch.bin_gains[..n_cuts];
    let bin_split_any = &mut scratch.bin_split_any[..n_cuts];
    let level_bin_cnt = &scratch.level_bin_cnt[..n_cuts];
    let parent_gains = &scratch.parent_gains;
    bin_gains.fill(0.0);
    bin_split_any.fill(0);

    for &c in non_empty_cells {
        let n_c = cell_ranges[c].len as u32;
        if n_c < two_min_samples {
            continue;
        }
        let ck_base = c * K;
        let mut p_sum = [HistBin::zero(); K];
        let mut p_gain = [0.0_f64; K];
        p_sum.copy_from_slice(&cell_sums[ck_base..ck_base + K]);
        p_gain.copy_from_slice(&parent_gains[ck_base..ck_base + K]);

        let c_cnt =
            &cell_counts[c * cell_cnt_stride + slot_off..c * cell_cnt_stride + slot_off + k_fin];
        let c_bin = &cell_bins
            [c * cell_bin_stride + slot_off * K..c * cell_bin_stride + (slot_off + k_fin) * K];

        let mut nl = 0u32;
        let mut l_sum = [HistBin::zero(); K];
        let mut prev_dg = [0.0_f64; K];
        let mut prev_valid = [false; K];
        let mut prev_any = false;
        let mut have_cached = false;

        for t in 0..n_cuts {
            let cnt = c_cnt[t];
            if cnt > 0 {
                nl = nl.saturating_add(cnt);
                let b_off = t * K;
                for k in 0..K {
                    l_sum[k].add_assign(c_bin[b_off + k]);
                }
                have_cached = false;
                if nl < eff_min_samples {
                    continue;
                }
                let Some(nr) = n_c.checked_sub(nl) else {
                    break;
                };
                if nr < eff_min_samples {
                    break;
                }
            } else {
                if level_bin_cnt[t] == 0 {
                    continue;
                }
                if nl < eff_min_samples {
                    continue;
                }
                if have_cached {
                    if prev_any {
                        bin_split_any[t] = 1;
                        let mut acc = bin_gains[t];
                        for k in 0..K {
                            if prev_valid[k] {
                                acc += prev_dg[k];
                            }
                        }
                        bin_gains[t] = acc;
                    }
                    continue;
                }
            }

            let mut any_k = false;
            let mut acc = bin_gains[t];
            for k in 0..K {
                let ls = l_sum[k];
                let ps = p_sum[k];
                let diff = HistBin::subtract(ps, ls);
                let rs = if !scalar_diff_cancelled(ps, ls, diff) {
                    diff
                } else {
                    oblivious_right_sum_exact_k::<K>(c_bin, c_cnt, t + 1, k_fin, k)
                };
                if !ls.sum_grad.is_finite()
                    || !ls.sum_hess.is_finite()
                    || !rs.sum_grad.is_finite()
                    || !rs.sum_hess.is_finite()
                    || ls.sum_hess <= 0.0
                    || rs.sum_hess <= 0.0
                    || ls.sum_hess < min_child_weight
                    || rs.sum_hess < min_child_weight
                {
                    prev_valid[k] = false;
                    continue;
                }
                let dl = ls.sum_hess + reg_lambda;
                let dr = rs.sum_hess + reg_lambda;
                if dl <= 0.0 || dr <= 0.0 {
                    prev_valid[k] = false;
                    continue;
                }
                if (dl < 1e-150 && !(-ls.sum_grad / dl).is_finite())
                    || (dr < 1e-150 && !(-rs.sum_grad / dr).is_finite())
                {
                    prev_valid[k] = false;
                    continue;
                }
                let lg = (ls.sum_grad * ls.sum_grad) / dl;
                let rg = (rs.sum_grad * rs.sum_grad) / dr;
                let dg = lg + rg - p_gain[k];
                prev_dg[k] = dg;
                prev_valid[k] = true;
                any_k = true;
                acc += dg;
            }
            prev_any = any_k;
            have_cached = true;
            if any_k {
                bin_split_any[t] = 1;
                bin_gains[t] = acc;
            }
        }
    }

    let min_s = u64::from(eff_min_samples);
    let mut best: Option<LevelSplitCandidate> = None;
    let mut fin_l_total = 0u64;
    for t in 0..n_cuts {
        let lvl_c = level_bin_cnt[t];
        if lvl_c == 0 {
            continue;
        }
        fin_l_total += u64::from(lvl_c);
        if fin_l_total == 0 || fin_l_total >= total_fin_cnt {
            continue;
        }
        let total_r = total_samples - fin_l_total;
        if fin_l_total < min_s || total_r < min_s || bin_split_any[t] == 0 {
            continue;
        }
        let gain = bin_gains[t];
        if !gain.is_finite() || gain <= gain_threshold {
            continue;
        }
        let cand = LevelSplitCandidate {
            gain,
            feature,
            threshold_bin: t as u16,
            default_left: fin_l_total >= total_r,
            is_categorical: false,
        };
        if best.as_ref().is_none_or(|b| cand.is_better_than(b)) {
            best = Some(cand);
        }
    }

    best
}

/// Evaluates all numerical split thresholds for one feature `f` across `non_empty_cells` using
/// cached per-cell histograms (`cell_bins[c * cell_bin_stride + (slot_off + b) * K + k]`).
#[allow(clippy::too_many_arguments)]
fn evaluate_oblivious_numerical_feature(
    feature: usize,
    meta: &FeatureColumnMeta,
    slot_off: usize,
    cell_bins: &[HistBin],
    cell_counts: &[u32],
    cell_bin_stride: usize,
    cell_cnt_stride: usize,
    non_empty_cells: &[usize],
    k_outputs: usize,
    cell_ranges: &[NodeRange],
    cell_sums: &[HistBin],
    cell_weights: &[f64],
    cell_bounds: &[MonotoneBounds],
    growth: &TreeGrowthConfig,
    reg: &RegularizationConfig,
    monotone_sign: i8,
    scratch: &mut ObliviousSplitThreadScratch,
) -> Option<LevelSplitCandidate> {
    if meta.is_trivial || meta.num_bins <= 1 {
        return None;
    }
    let nb = usize::from(meta.num_bins);
    let k_fin = usize::from(meta.num_non_missing_bins());
    if k_fin == 0 {
        return None;
    }

    let mut parent_gain_abs_sum = 0.0_f64;
    let mut total_samples = 0u64;
    for &c in non_empty_cells {
        total_samples += cell_ranges[c].len as u64;
        for k in 0..k_outputs {
            let ck = c * k_outputs + k;
            let pg = leaf_gain_with_bounds(cell_sums[ck], reg, cell_weights[ck], cell_bounds[ck]);
            if !pg.is_finite() {
                return None;
            }
            scratch.parent_gains[ck] = pg;
            parent_gain_abs_sum += pg.abs();
        }
    }
    if total_samples < u64::from(growth.min_child_samples).saturating_mul(2) {
        return None;
    }
    let gain_threshold = growth
        .min_split_gain
        .max(64.0 * f64::EPSILON * parent_gain_abs_sum);

    // Aggregate per-bin counts across active cells to skip completely empty bins in O(1).
    let lvl_cnt = &mut scratch.level_bin_cnt[..nb];
    lvl_cnt.fill(0);
    for &c in non_empty_cells {
        let cnts =
            &cell_counts[c * cell_cnt_stride + slot_off..c * cell_cnt_stride + slot_off + nb];
        for (dst, &src) in lvl_cnt.iter_mut().zip(cnts.iter()) {
            *dst = dst.saturating_add(src);
        }
    }
    let (miss_bin_idx, total_miss_cnt) = if meta.has_missing {
        let mb = nb - 1;
        (Some(mb), scratch.level_bin_cnt[mb])
    } else {
        (None, 0)
    };
    let total_fin_cnt = total_samples.saturating_sub(u64::from(total_miss_cnt));

    // Fast L1d-resident cell-outer unconstrained path (`0`-ULP bit-identical to general path).
    if total_miss_cnt == 0
        && reg.reg_alpha == 0.0
        && reg.max_delta_step.is_none()
        && reg.path_smooth == 0.0
        && monotone_sign == 0
        && non_empty_cells.iter().all(|&c| {
            let ck_base = c * k_outputs;
            (0..k_outputs).all(|k| cell_bounds[ck_base + k].is_unconstrained())
        })
    {
        match k_outputs {
            1 => {
                return evaluate_oblivious_numerical_fast_unconstrained_k::<1>(
                    feature,
                    slot_off,
                    k_fin,
                    total_samples,
                    total_fin_cnt,
                    cell_bins,
                    cell_counts,
                    cell_bin_stride,
                    cell_cnt_stride,
                    non_empty_cells,
                    cell_ranges,
                    cell_sums,
                    growth,
                    reg.reg_lambda,
                    gain_threshold,
                    scratch,
                );
            }
            2 => {
                return evaluate_oblivious_numerical_fast_unconstrained_k::<2>(
                    feature,
                    slot_off,
                    k_fin,
                    total_samples,
                    total_fin_cnt,
                    cell_bins,
                    cell_counts,
                    cell_bin_stride,
                    cell_cnt_stride,
                    non_empty_cells,
                    cell_ranges,
                    cell_sums,
                    growth,
                    reg.reg_lambda,
                    gain_threshold,
                    scratch,
                );
            }
            3 => {
                return evaluate_oblivious_numerical_fast_unconstrained_k::<3>(
                    feature,
                    slot_off,
                    k_fin,
                    total_samples,
                    total_fin_cnt,
                    cell_bins,
                    cell_counts,
                    cell_bin_stride,
                    cell_cnt_stride,
                    non_empty_cells,
                    cell_ranges,
                    cell_sums,
                    growth,
                    reg.reg_lambda,
                    gain_threshold,
                    scratch,
                );
            }
            4 => {
                return evaluate_oblivious_numerical_fast_unconstrained_k::<4>(
                    feature,
                    slot_off,
                    k_fin,
                    total_samples,
                    total_fin_cnt,
                    cell_bins,
                    cell_counts,
                    cell_bin_stride,
                    cell_cnt_stride,
                    non_empty_cells,
                    cell_ranges,
                    cell_sums,
                    growth,
                    reg.reg_lambda,
                    gain_threshold,
                    scratch,
                );
            }
            7 => {
                return evaluate_oblivious_numerical_fast_unconstrained_k::<7>(
                    feature,
                    slot_off,
                    k_fin,
                    total_samples,
                    total_fin_cnt,
                    cell_bins,
                    cell_counts,
                    cell_bin_stride,
                    cell_cnt_stride,
                    non_empty_cells,
                    cell_ranges,
                    cell_sums,
                    growth,
                    reg.reg_lambda,
                    gain_threshold,
                    scratch,
                );
            }
            _ => {}
        }
    }

    for &c in non_empty_cells {
        scratch.left_cnts[c] = 0;
        scratch.left_sums[c * k_outputs..(c + 1) * k_outputs].fill(HistBin::zero());
    }

    let mut best: Option<LevelSplitCandidate> = None;
    let mut fin_l_total = 0u64;

    for t in 0..k_fin.saturating_sub(1) {
        let lvl_c = scratch.level_bin_cnt[t];
        if lvl_c == 0 {
            continue;
        }
        fin_l_total += u64::from(lvl_c);
        for &c in non_empty_cells {
            let cnt = cell_counts[c * cell_cnt_stride + slot_off + t];
            if cnt > 0 {
                scratch.left_cnts[c] = scratch.left_cnts[c].saturating_add(cnt);
                let src_off = c * cell_bin_stride + (slot_off + t) * k_outputs;
                let dst_off = c * k_outputs;
                for k in 0..k_outputs {
                    scratch.left_sums[dst_off + k].add_assign(cell_bins[src_off + k]);
                }
            }
        }
        if fin_l_total == 0 || fin_l_total >= total_fin_cnt {
            continue;
        }

        let tb = t as u16;
        if total_miss_cnt == 0 {
            let total_r = total_samples - fin_l_total;
            let default_left = fin_l_total >= total_r;
            if let Some(gain) = eval_level_candidate_gain(
                non_empty_cells,
                k_outputs,
                cell_ranges,
                cell_sums,
                cell_weights,
                cell_bounds,
                &scratch.parent_gains,
                &scratch.left_cnts,
                &scratch.left_sums,
                growth.min_child_samples,
                growth,
                reg,
                monotone_sign,
                gain_threshold,
                |c, k, l_sum| {
                    let parent = cell_sums[c * k_outputs + k];
                    let diff = HistBin::subtract(parent, l_sum);
                    if !scalar_diff_cancelled(parent, l_sum, diff) {
                        return diff;
                    }
                    let mut exact = HistBin::zero();
                    let c_cnt = &cell_counts[c * cell_cnt_stride + slot_off..];
                    let c_bin = &cell_bins[c * cell_bin_stride + slot_off * k_outputs..];
                    for b in (t + 1)..k_fin {
                        if c_cnt[b] > 0 {
                            exact.add_assign(c_bin[b * k_outputs + k]);
                        }
                    }
                    exact
                },
            ) {
                let cand = LevelSplitCandidate {
                    gain,
                    feature,
                    threshold_bin: tb,
                    default_left,
                    is_categorical: false,
                };
                if best.as_ref().is_none_or(|b| cand.is_better_than(b)) {
                    best = Some(cand);
                }
            }
        } else if let Some(mb) = miss_bin_idx {
            // Direction 1: `default_left = true` (temporarily add missing bin to `left_cnts/left_sums`).
            for &c in non_empty_cells {
                let mc = cell_counts[c * cell_cnt_stride + slot_off + mb];
                if mc > 0 {
                    scratch.left_cnts[c] = scratch.left_cnts[c].saturating_add(mc);
                    let src_off = c * cell_bin_stride + (slot_off + mb) * k_outputs;
                    let dst_off = c * k_outputs;
                    for k in 0..k_outputs {
                        scratch.left_sums[dst_off + k].add_assign(cell_bins[src_off + k]);
                    }
                }
            }
            if let Some(gain) = eval_level_candidate_gain(
                non_empty_cells,
                k_outputs,
                cell_ranges,
                cell_sums,
                cell_weights,
                cell_bounds,
                &scratch.parent_gains,
                &scratch.left_cnts,
                &scratch.left_sums,
                growth.min_child_samples,
                growth,
                reg,
                monotone_sign,
                gain_threshold,
                |c, k, l_sum| {
                    let parent = cell_sums[c * k_outputs + k];
                    let diff = HistBin::subtract(parent, l_sum);
                    if !scalar_diff_cancelled(parent, l_sum, diff) {
                        return diff;
                    }
                    let mut exact = HistBin::zero();
                    let c_cnt = &cell_counts[c * cell_cnt_stride + slot_off..];
                    let c_bin = &cell_bins[c * cell_bin_stride + slot_off * k_outputs..];
                    for b in (t + 1)..k_fin {
                        if c_cnt[b] > 0 {
                            exact.add_assign(c_bin[b * k_outputs + k]);
                        }
                    }
                    exact
                },
            ) {
                let cand = LevelSplitCandidate {
                    gain,
                    feature,
                    threshold_bin: tb,
                    default_left: true,
                    is_categorical: false,
                };
                if best.as_ref().is_none_or(|b| cand.is_better_than(b)) {
                    best = Some(cand);
                }
            }
            // Restore finite-only `left_cnts/left_sums` cleanly before Direction 2.
            for &c in non_empty_cells {
                let mc = cell_counts[c * cell_cnt_stride + slot_off + mb];
                if mc > 0 {
                    scratch.left_cnts[c] -= mc;
                    let src_off = c * cell_bin_stride + (slot_off + mb) * k_outputs;
                    let dst_off = c * k_outputs;
                    for k in 0..k_outputs {
                        scratch.left_sums[dst_off + k] = HistBin::subtract(
                            scratch.left_sums[dst_off + k],
                            cell_bins[src_off + k],
                        );
                    }
                }
            }

            // Direction 2: `default_left = false` (missing goes Right).
            if let Some(gain) = eval_level_candidate_gain(
                non_empty_cells,
                k_outputs,
                cell_ranges,
                cell_sums,
                cell_weights,
                cell_bounds,
                &scratch.parent_gains,
                &scratch.left_cnts,
                &scratch.left_sums,
                growth.min_child_samples,
                growth,
                reg,
                monotone_sign,
                gain_threshold,
                |c, k, l_sum| {
                    let parent = cell_sums[c * k_outputs + k];
                    let diff = HistBin::subtract(parent, l_sum);
                    if !scalar_diff_cancelled(parent, l_sum, diff) {
                        return diff;
                    }
                    let mut exact = HistBin::zero();
                    let c_cnt = &cell_counts[c * cell_cnt_stride + slot_off..];
                    let c_bin = &cell_bins[c * cell_bin_stride + slot_off * k_outputs..];
                    for b in (t + 1)..k_fin {
                        if c_cnt[b] > 0 {
                            exact.add_assign(c_bin[b * k_outputs + k]);
                        }
                    }
                    if c_cnt[mb] > 0 {
                        exact.add_assign(c_bin[mb * k_outputs + k]);
                    }
                    exact
                },
            ) {
                let cand = LevelSplitCandidate {
                    gain,
                    feature,
                    threshold_bin: tb,
                    default_left: false,
                    is_categorical: false,
                };
                if best.as_ref().is_none_or(|b| cand.is_better_than(b)) {
                    best = Some(cand);
                }
            }
        }
    }

    // Boundary `{all finite} vs {NaN}` split at `t = k_fin - 1, default_left = false`.
    if total_miss_cnt > 0
        && total_fin_cnt > 0
        && let Some(mb) = miss_bin_idx
    {
        let last_fin = k_fin - 1;
        if scratch.level_bin_cnt[last_fin] > 0 {
            for &c in non_empty_cells {
                let cnt = cell_counts[c * cell_cnt_stride + slot_off + last_fin];
                if cnt > 0 {
                    scratch.left_cnts[c] = scratch.left_cnts[c].saturating_add(cnt);
                    let src_off = c * cell_bin_stride + (slot_off + last_fin) * k_outputs;
                    let dst_off = c * k_outputs;
                    for k in 0..k_outputs {
                        scratch.left_sums[dst_off + k].add_assign(cell_bins[src_off + k]);
                    }
                }
            }
        }
        if let Some(gain) = eval_level_candidate_gain(
            non_empty_cells,
            k_outputs,
            cell_ranges,
            cell_sums,
            cell_weights,
            cell_bounds,
            &scratch.parent_gains,
            &scratch.left_cnts,
            &scratch.left_sums,
            growth.min_child_samples,
            growth,
            reg,
            monotone_sign,
            gain_threshold,
            |c, k, _l_sum| cell_bins[c * cell_bin_stride + (slot_off + mb) * k_outputs + k],
        ) {
            let cand = LevelSplitCandidate {
                gain,
                feature,
                threshold_bin: last_fin as u16,
                default_left: false,
                is_categorical: false,
            };
            if best.as_ref().is_none_or(|b| cand.is_better_than(b)) {
                best = Some(cand);
            }
        }
    }

    best
}

/// Evaluates categorical splits for one feature `f` across `non_empty_cells` (exact One-vs-Rest
/// when `k_act <= max_cat_to_onehot`, dominant-output Fisher prefix cuts otherwise).
#[allow(clippy::too_many_arguments)]
fn evaluate_oblivious_categorical_feature(
    feature: usize,
    meta: &FeatureColumnMeta,
    slot_off: usize,
    cell_bins: &[HistBin],
    cell_counts: &[u32],
    cell_bin_stride: usize,
    cell_cnt_stride: usize,
    non_empty_cells: &[usize],
    k_outputs: usize,
    cell_ranges: &[NodeRange],
    cell_sums: &[HistBin],
    cell_weights: &[f64],
    cell_bounds: &[MonotoneBounds],
    growth: &TreeGrowthConfig,
    reg: &RegularizationConfig,
    cat_params: CategoricalSplitParams,
    scratch: &mut ObliviousSplitThreadScratch,
) -> Option<LevelSplitCandidate> {
    scratch.cat_left_bins.clear();
    if meta.is_trivial || meta.num_bins <= 1 {
        return None;
    }
    let nb = usize::from(meta.num_bins);
    let k_non_missing = usize::from(meta.num_non_missing_bins());
    if k_non_missing == 0 {
        return None;
    }
    let eff_min_samples = growth.min_child_samples.max(cat_params.min_data_per_group);

    let cat_reg = RegularizationConfig {
        reg_lambda: reg.reg_lambda + reg.cat_l2,
        ..*reg
    };
    let mut parent_gain_abs_sum = 0.0_f64;
    let mut total_samples = 0u64;
    for &c in non_empty_cells {
        let n_c = cell_ranges[c].len as u32;
        total_samples += u64::from(n_c);
        for k in 0..k_outputs {
            let ck = c * k_outputs + k;
            let pw_eval = if reg.cat_l2 > 0.0 {
                compute_leaf_weight_with_bounds(cell_sums[ck], n_c, &cat_reg, None, cell_bounds[ck])
            } else {
                cell_weights[ck]
            };
            let pg = leaf_gain_with_bounds(cell_sums[ck], &cat_reg, pw_eval, cell_bounds[ck]);
            if !pg.is_finite() {
                return None;
            }
            scratch.parent_gains[ck] = pg;
            parent_gain_abs_sum += pg.abs();
        }
    }
    if total_samples < u64::from(eff_min_samples).saturating_mul(2) {
        return None;
    }
    let gain_threshold = growth
        .min_split_gain
        .max(64.0 * f64::EPSILON * parent_gain_abs_sum);

    let (miss_bin_idx, miss_bin_id) = if meta.has_missing {
        let mb = meta.missing_bin.map_or(nb - 1, usize::from);
        (Some(mb), mb as u16)
    } else {
        (None, k_non_missing as u16)
    };

    // Aggregate per-bin counts & sums across all active cells.
    scratch.level_bin_cnt[..nb].fill(0);
    scratch.cat_agg_sums[..nb * k_outputs].fill(HistBin::zero());
    for &c in non_empty_cells {
        scratch.cat_cell_active_cnts[c] = 0;
        scratch.cat_cell_active_sums[c * k_outputs..(c + 1) * k_outputs].fill(HistBin::zero());
        let c_cnt =
            &cell_counts[c * cell_cnt_stride + slot_off..c * cell_cnt_stride + slot_off + nb];
        let c_bin = &cell_bins[c * cell_bin_stride + slot_off * k_outputs
            ..c * cell_bin_stride + (slot_off + nb) * k_outputs];
        for b in 0..nb {
            let cnt = c_cnt[b];
            if cnt == 0 {
                continue;
            }
            scratch.level_bin_cnt[b] = scratch.level_bin_cnt[b].saturating_add(cnt);
            let b_off = b * k_outputs;
            for k in 0..k_outputs {
                let hb = c_bin[b_off + k];
                if !hb.sum_grad.is_finite() || !hb.sum_hess.is_finite() || hb.sum_hess < 0.0 {
                    return None;
                }
                scratch.cat_agg_sums[b_off + k].add_assign(hb);
            }
            if b < k_non_missing {
                scratch.cat_cell_active_cnts[c] =
                    scratch.cat_cell_active_cnts[c].saturating_add(cnt);
                for k in 0..k_outputs {
                    scratch.cat_cell_active_sums[c * k_outputs + k].add_assign(c_bin[b_off + k]);
                }
            }
        }
    }

    let total_miss_cnt = miss_bin_idx.map_or(0, |mb| scratch.level_bin_cnt[mb]);
    scratch.cat_entries.clear();
    let mut active_total_cnt = 0u64;
    for b in 0..k_non_missing {
        let cnt = scratch.level_bin_cnt[b];
        if cnt == 0 {
            continue;
        }
        active_total_cnt += u64::from(cnt);
        scratch.cat_entries.push(CatBinEntry {
            bin_id: b as u16,
            count: cnt,
            sum: HistBin::zero(),
            ratio: 0.0,
        });
    }

    let k_act = scratch.cat_entries.len();
    if k_act == 0 || (k_act == 1 && (total_miss_cnt == 0 || !cat_params.allow_missing_branch)) {
        return None;
    }

    let mut best: Option<(LevelSplitCandidate, ObliviousCatWinnerKind)> = None;

    if k_act <= reg.max_cat_to_onehot as usize {
        for idx in 0..k_act {
            let bin_id = scratch.cat_entries[idx].bin_id;
            let b = usize::from(bin_id);

            // Direction 1: `default_left = false`.
            for &c in non_empty_cells {
                let cnt = cell_counts[c * cell_cnt_stride + slot_off + b];
                scratch.left_cnts[c] = cnt;
                let dst = c * k_outputs;
                if cnt > 0 {
                    let src = c * cell_bin_stride + (slot_off + b) * k_outputs;
                    scratch.left_sums[dst..dst + k_outputs]
                        .copy_from_slice(&cell_bins[src..src + k_outputs]);
                } else {
                    scratch.left_sums[dst..dst + k_outputs].fill(HistBin::zero());
                }
            }
            if let Some(gain) = eval_level_candidate_gain(
                non_empty_cells,
                k_outputs,
                cell_ranges,
                cell_sums,
                cell_weights,
                cell_bounds,
                &scratch.parent_gains,
                &scratch.left_cnts,
                &scratch.left_sums,
                eff_min_samples,
                growth,
                &cat_reg,
                0,
                gain_threshold,
                |c, k, l_sum| {
                    let parent = cell_sums[c * k_outputs + k];
                    let diff = HistBin::subtract(parent, l_sum);
                    if !scalar_diff_cancelled(parent, l_sum, diff) {
                        return diff;
                    }
                    let mut exact = HistBin::zero();
                    let c_cnt = &cell_counts[c * cell_cnt_stride + slot_off..];
                    let c_bin = &cell_bins[c * cell_bin_stride + slot_off * k_outputs..];
                    for (j, entry) in scratch.cat_entries.iter().enumerate() {
                        if j != idx {
                            let bj = usize::from(entry.bin_id);
                            if c_cnt[bj] > 0 {
                                exact.add_assign(c_bin[bj * k_outputs + k]);
                            }
                        }
                    }
                    if let Some(mb) = miss_bin_idx
                        && c_cnt[mb] > 0
                    {
                        exact.add_assign(c_bin[mb * k_outputs + k]);
                    }
                    exact
                },
            ) {
                let cand = LevelSplitCandidate {
                    gain,
                    feature,
                    threshold_bin: bin_id,
                    default_left: false,
                    is_categorical: true,
                };
                if best.as_ref().is_none_or(|(bw, _)| cand.is_better_than(bw)) {
                    best = Some((cand, ObliviousCatWinnerKind::OneHot(bin_id)));
                }
            }

            // Direction 2: `default_left = true` when `total_miss_cnt > 0`.
            if total_miss_cnt > 0
                && let Some(mb) = miss_bin_idx
            {
                for &c in non_empty_cells {
                    let mc = cell_counts[c * cell_cnt_stride + slot_off + mb];
                    if mc > 0 {
                        scratch.left_cnts[c] = scratch.left_cnts[c].saturating_add(mc);
                        let src = c * cell_bin_stride + (slot_off + mb) * k_outputs;
                        let dst = c * k_outputs;
                        for k in 0..k_outputs {
                            scratch.left_sums[dst + k].add_assign(cell_bins[src + k]);
                        }
                    }
                }
                if let Some(gain) = eval_level_candidate_gain(
                    non_empty_cells,
                    k_outputs,
                    cell_ranges,
                    cell_sums,
                    cell_weights,
                    cell_bounds,
                    &scratch.parent_gains,
                    &scratch.left_cnts,
                    &scratch.left_sums,
                    eff_min_samples,
                    growth,
                    &cat_reg,
                    0,
                    gain_threshold,
                    |c, k, l_sum| {
                        let parent = cell_sums[c * k_outputs + k];
                        let diff = HistBin::subtract(parent, l_sum);
                        if !scalar_diff_cancelled(parent, l_sum, diff) {
                            return diff;
                        }
                        let mut exact = HistBin::zero();
                        let c_cnt = &cell_counts[c * cell_cnt_stride + slot_off..];
                        let c_bin = &cell_bins[c * cell_bin_stride + slot_off * k_outputs..];
                        for (j, entry) in scratch.cat_entries.iter().enumerate() {
                            if j != idx {
                                let bj = usize::from(entry.bin_id);
                                if c_cnt[bj] > 0 {
                                    exact.add_assign(c_bin[bj * k_outputs + k]);
                                }
                            }
                        }
                        exact
                    },
                ) {
                    let cand = LevelSplitCandidate {
                        gain,
                        feature,
                        threshold_bin: bin_id,
                        default_left: true,
                        is_categorical: true,
                    };
                    if best.as_ref().is_none_or(|(bw, _)| cand.is_better_than(bw)) {
                        best = Some((cand, ObliviousCatWinnerKind::OneHot(bin_id)));
                    }
                }
            }
        }

        // Pure missingness branch: `Left = {missing}` vs `Right = {all active}`.
        if cat_params.allow_missing_branch
            && total_miss_cnt > 0
            && active_total_cnt > 0
            && let Some(mb) = miss_bin_idx
        {
            for &c in non_empty_cells {
                let mc = cell_counts[c * cell_cnt_stride + slot_off + mb];
                scratch.left_cnts[c] = mc;
                let dst = c * k_outputs;
                if mc > 0 {
                    let src = c * cell_bin_stride + (slot_off + mb) * k_outputs;
                    scratch.left_sums[dst..dst + k_outputs]
                        .copy_from_slice(&cell_bins[src..src + k_outputs]);
                } else {
                    scratch.left_sums[dst..dst + k_outputs].fill(HistBin::zero());
                }
            }
            if let Some(gain) = eval_level_candidate_gain(
                non_empty_cells,
                k_outputs,
                cell_ranges,
                cell_sums,
                cell_weights,
                cell_bounds,
                &scratch.parent_gains,
                &scratch.left_cnts,
                &scratch.left_sums,
                eff_min_samples,
                growth,
                &cat_reg,
                0,
                gain_threshold,
                |c, k, _l_sum| scratch.cat_cell_active_sums[c * k_outputs + k],
            ) {
                let cand = LevelSplitCandidate {
                    gain,
                    feature,
                    threshold_bin: miss_bin_id,
                    default_left: true,
                    is_categorical: true,
                };
                if best.as_ref().is_none_or(|(bw, _)| cand.is_better_than(bw)) {
                    best = Some((cand, ObliviousCatWinnerKind::PureMissing));
                }
            }
        }
    } else {
        // Dominant Fisher output k* = argmax_k sum_b (sum_c G_{c,b,k})^2 / (sum_c H_{c,b,k} + cat_smooth).
        let mut best_k = 0usize;
        let mut best_score = f64::NEG_INFINITY;
        for k in 0..k_outputs {
            let mut score = 0.0_f64;
            for entry in &scratch.cat_entries {
                let hb = scratch.cat_agg_sums[usize::from(entry.bin_id) * k_outputs + k];
                let denom = hb.sum_hess + reg.cat_smooth;
                if denom > 0.0 {
                    score += (hb.sum_grad * hb.sum_grad) / denom;
                }
            }
            if score > best_score {
                best_score = score;
                best_k = k;
            }
        }
        for entry in &mut scratch.cat_entries {
            let hb = scratch.cat_agg_sums[usize::from(entry.bin_id) * k_outputs + best_k];
            let denom = hb.sum_hess + reg.cat_smooth;
            entry.ratio = if denom > 0.0 {
                canonicalize_zero(hb.sum_grad / denom)
            } else {
                0.0
            };
        }
        scratch.cat_entries.sort_unstable_by(|a, b| {
            a.ratio
                .total_cmp(&b.ratio)
                .then_with(|| a.bin_id.cmp(&b.bin_id))
        });

        // Pure missingness branch (`cut_rank = 0, default_left = true`).
        if cat_params.allow_missing_branch
            && total_miss_cnt > 0
            && active_total_cnt > 0
            && let Some(mb) = miss_bin_idx
        {
            for &c in non_empty_cells {
                let mc = cell_counts[c * cell_cnt_stride + slot_off + mb];
                scratch.left_cnts[c] = mc;
                let dst = c * k_outputs;
                if mc > 0 {
                    let src = c * cell_bin_stride + (slot_off + mb) * k_outputs;
                    scratch.left_sums[dst..dst + k_outputs]
                        .copy_from_slice(&cell_bins[src..src + k_outputs]);
                } else {
                    scratch.left_sums[dst..dst + k_outputs].fill(HistBin::zero());
                }
            }
            if let Some(gain) = eval_level_candidate_gain(
                non_empty_cells,
                k_outputs,
                cell_ranges,
                cell_sums,
                cell_weights,
                cell_bounds,
                &scratch.parent_gains,
                &scratch.left_cnts,
                &scratch.left_sums,
                eff_min_samples,
                growth,
                &cat_reg,
                0,
                gain_threshold,
                |c, k, _l_sum| scratch.cat_cell_active_sums[c * k_outputs + k],
            ) {
                let cand = LevelSplitCandidate {
                    gain,
                    feature,
                    threshold_bin: 0,
                    default_left: true,
                    is_categorical: true,
                };
                if best.as_ref().is_none_or(|(bw, _)| cand.is_better_than(bw)) {
                    best = Some((cand, ObliviousCatWinnerKind::PureMissing));
                }
            }
        }

        let max_thr = cat_params.max_cat_threshold as usize;
        let scan_all = k_act - 1 <= max_thr;
        let left_cuts = max_thr / 2;
        let right_cuts = max_thr - left_cuts;

        for &c in non_empty_cells {
            scratch.left_cnts[c] = 0;
            scratch.left_sums[c * k_outputs..(c + 1) * k_outputs].fill(HistBin::zero());
        }

        for p_idx in 0..(k_act - 1) {
            let b = usize::from(scratch.cat_entries[p_idx].bin_id);
            for &c in non_empty_cells {
                let cnt = cell_counts[c * cell_cnt_stride + slot_off + b];
                if cnt > 0 {
                    scratch.left_cnts[c] = scratch.left_cnts[c].saturating_add(cnt);
                    let src = c * cell_bin_stride + (slot_off + b) * k_outputs;
                    let dst = c * k_outputs;
                    for k in 0..k_outputs {
                        scratch.left_sums[dst + k].add_assign(cell_bins[src + k]);
                    }
                }
            }
            let p = p_idx + 1;
            let keep = scan_all || p <= left_cuts || (k_act - p) <= right_cuts;
            if !keep {
                continue;
            }
            let cut_rank = p as u16;

            // Direction 1: `default_left = false`.
            if let Some(gain) = eval_level_candidate_gain(
                non_empty_cells,
                k_outputs,
                cell_ranges,
                cell_sums,
                cell_weights,
                cell_bounds,
                &scratch.parent_gains,
                &scratch.left_cnts,
                &scratch.left_sums,
                eff_min_samples,
                growth,
                &cat_reg,
                0,
                gain_threshold,
                |c, k, l_sum| {
                    let parent = cell_sums[c * k_outputs + k];
                    let diff = HistBin::subtract(parent, l_sum);
                    if !scalar_diff_cancelled(parent, l_sum, diff) {
                        return diff;
                    }
                    let mut exact = HistBin::zero();
                    let c_cnt = &cell_counts[c * cell_cnt_stride + slot_off..];
                    let c_bin = &cell_bins[c * cell_bin_stride + slot_off * k_outputs..];
                    for entry in &scratch.cat_entries[p..] {
                        let bj = usize::from(entry.bin_id);
                        if c_cnt[bj] > 0 {
                            exact.add_assign(c_bin[bj * k_outputs + k]);
                        }
                    }
                    if let Some(mb) = miss_bin_idx
                        && c_cnt[mb] > 0
                    {
                        exact.add_assign(c_bin[mb * k_outputs + k]);
                    }
                    exact
                },
            ) {
                let cand = LevelSplitCandidate {
                    gain,
                    feature,
                    threshold_bin: cut_rank,
                    default_left: false,
                    is_categorical: true,
                };
                if best.as_ref().is_none_or(|(bw, _)| cand.is_better_than(bw)) {
                    best = Some((cand, ObliviousCatWinnerKind::FisherPrefix(p)));
                }
            }

            // Direction 2: `default_left = true` when `total_miss_cnt > 0`.
            if total_miss_cnt > 0
                && let Some(mb) = miss_bin_idx
            {
                for &c in non_empty_cells {
                    let mc = cell_counts[c * cell_cnt_stride + slot_off + mb];
                    if mc > 0 {
                        scratch.left_cnts[c] = scratch.left_cnts[c].saturating_add(mc);
                        let src = c * cell_bin_stride + (slot_off + mb) * k_outputs;
                        let dst = c * k_outputs;
                        for k in 0..k_outputs {
                            scratch.left_sums[dst + k].add_assign(cell_bins[src + k]);
                        }
                    }
                }
                if let Some(gain) = eval_level_candidate_gain(
                    non_empty_cells,
                    k_outputs,
                    cell_ranges,
                    cell_sums,
                    cell_weights,
                    cell_bounds,
                    &scratch.parent_gains,
                    &scratch.left_cnts,
                    &scratch.left_sums,
                    eff_min_samples,
                    growth,
                    &cat_reg,
                    0,
                    gain_threshold,
                    |c, k, l_sum| {
                        let parent = cell_sums[c * k_outputs + k];
                        let diff = HistBin::subtract(parent, l_sum);
                        if !scalar_diff_cancelled(parent, l_sum, diff) {
                            return diff;
                        }
                        let mut exact = HistBin::zero();
                        let c_cnt = &cell_counts[c * cell_cnt_stride + slot_off..];
                        let c_bin = &cell_bins[c * cell_bin_stride + slot_off * k_outputs..];
                        for entry in &scratch.cat_entries[p..] {
                            let bj = usize::from(entry.bin_id);
                            if c_cnt[bj] > 0 {
                                exact.add_assign(c_bin[bj * k_outputs + k]);
                            }
                        }
                        exact
                    },
                ) {
                    let cand = LevelSplitCandidate {
                        gain,
                        feature,
                        threshold_bin: cut_rank,
                        default_left: true,
                        is_categorical: true,
                    };
                    if best.as_ref().is_none_or(|(bw, _)| cand.is_better_than(bw)) {
                        best = Some((cand, ObliviousCatWinnerKind::FisherPrefix(p)));
                    }
                }
                for &c in non_empty_cells {
                    let mc = cell_counts[c * cell_cnt_stride + slot_off + mb];
                    if mc > 0 {
                        scratch.left_cnts[c] -= mc;
                        let src = c * cell_bin_stride + (slot_off + mb) * k_outputs;
                        let dst = c * k_outputs;
                        for k in 0..k_outputs {
                            scratch.left_sums[dst + k] =
                                HistBin::subtract(scratch.left_sums[dst + k], cell_bins[src + k]);
                        }
                    }
                }
            }
        }
    }

    let (winner, kind) = best?;
    match kind {
        ObliviousCatWinnerKind::OneHot(b) => scratch.cat_left_bins.push(b),
        ObliviousCatWinnerKind::PureMissing => {}
        ObliviousCatWinnerKind::FisherPrefix(p) => {
            for entry in &scratch.cat_entries[..p] {
                scratch.cat_left_bins.push(entry.bin_id);
            }
            scratch.cat_left_bins.sort_unstable();
        }
    }
    Some(winner)
}

// ============================================================================
// ObliviousBuildWorkspace (Zero-Allocation Per-Round Symmetric Tree Builder)
// ============================================================================

/// Pre-allocated zero-iteration-allocation workspace for symmetric (`ObliviousTree`) building
/// across scalar (`K == 1`) and vector-leaf (`K >= 2`) outputs.
#[derive(Debug)]
pub(crate) struct ObliviousBuildWorkspace {
    target_depth: usize,
    k_outputs: usize,
    total_padded_bins: usize,
    cell_bin_stride: usize,
    pool_cells: usize,
    /// Ping-pong level histogram buffers (`len == pool_cells * total_padded_bins * k_outputs`).
    level_bins_a: AlignedVec<HistBin, 64>,
    level_counts_a: AlignedVec<u32, 64>,
    level_bins_b: AlignedVec<HistBin, 64>,
    level_counts_b: AlignedVec<u32, 64>,
    /// Row-interleaved iteration gradients (`row_gh[row * K + k]`).
    row_gh_f32: AlignedVec<GradHess, 64>,
    row_gh_f64: AlignedVec<GradHessF64, 64>,
    /// Gathered sequential gradients for smaller-sibling builds (`ordered_gh[pos * K + k]`).
    ordered_gh_f32: AlignedVec<GradHess, 64>,
    ordered_gh_f64: AlignedVec<GradHessF64, 64>,
    /// Per-cell contiguous row ranges (double-buffered across levels, `len == max_leaves`).
    cell_ranges: Vec<NodeRange>,
    next_cell_ranges: Vec<NodeRange>,
    /// Exact per-`(cell, k)` `(sum_grad, sum_hess)` (`len == max_leaves * K`).
    cell_sums: Vec<HistBin>,
    next_cell_sums: Vec<HistBin>,
    /// Unshrunk per-`(cell, k)` weights (`len == max_leaves * K`).
    cell_weights: Vec<f64>,
    next_cell_weights: Vec<f64>,
    /// Per-`(cell, k)` monotone bounds (`len == max_leaves * K`).
    cell_bounds: Vec<MonotoneBounds>,
    next_cell_bounds: Vec<MonotoneBounds>,
    /// Scratch indices of non-empty cells and build-cells at the current level.
    non_empty_cells: Vec<usize>,
    build_cells: Vec<usize>,
    /// Per-cell offset into `ordered_gh` for the current level's `build_cells`.
    build_cell_ordered_off: Vec<usize>,
    /// Saved winning categorical left-bin IDs and quantized bitset for partitioning.
    winning_cat_left_bins: Vec<u16>,
    winning_quant_bitset: Vec<u64>,
    /// Quantized split representation of the most recently built oblivious tree (for OOB/EvalSet).
    pub(crate) quant_splits: Vec<QuantObliviousSplit>,
    pub(crate) quant_cat_bitsets: Vec<u64>,
    pub(crate) quant_leaf_values: Vec<f64>,
    /// Level-wise monotone signs recorded during build (used for parent-first residual renewal).
    level_monotone_signs: Vec<i8>,
    /// Parent-first residual renewal scratch (`len == max_leaves * K`).
    renewal_weights: Vec<f64>,
    renewal_next_weights: Vec<f64>,
    renewal_bounds: Vec<MonotoneBounds>,
    renewal_next_bounds: Vec<MonotoneBounds>,
    /// Per-thread pre-allocated split & deterministic-stripe scratch (`len == max_threads`).
    thread_scratch: Vec<Mutex<ObliviousSplitThreadScratch>>,
    /// Per-level reusable candidate feature buffer (after interaction + colsample_bynode).
    level_features: Vec<usize>,
    /// Reusable single-cell temporary sum buffer (`len == K`).
    tmp_sum_a: Vec<HistBin>,
    tmp_sum_b: Vec<HistBin>,
    /// Per-parent cancellation flags for parallel Step-B subtraction (`len == pool_cells`).
    sub_cancelled_parents: Vec<AtomicBool>,
    /// Precomputed effective work per 1024 rows for each `ExecutionGroup` (for LPT scheduling).
    group_work_per_1k_rows: Vec<u32>,
    /// Precomputed fixed bin-reconstruction work (bundle `total_bins`) for each `ExecutionGroup`.
    group_fixed_bins: Vec<u32>,
}

/// Estimates per-task work for LPT scheduling from effective-NNZ row density and fixed bundle bins.
#[inline]
fn estimate_group_task_weight(
    cell_rows: usize,
    eff_per_1k: u32,
    fixed_bins: u32,
    k_outputs: usize,
) -> u64 {
    let row_work = ((cell_rows as u64).saturating_mul(u64::from(eff_per_1k)) >> 10)
        .saturating_mul(k_outputs as u64);
    let bin_work = u64::from(fixed_bins).saturating_mul(k_outputs as u64);
    row_work.saturating_add(bin_work)
}

impl ObliviousBuildWorkspace {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_new(
        target_depth: usize,
        k_outputs: usize,
        n_rows: usize,
        n_features: usize,
        precision: GradHessPrecision,
        layout: &LeafHistLayout,
        exec_group_spans: &[ExecGroupSpan],
        dataset: &QuantizedDataset,
        max_feature_bins: usize,
        max_threads: usize,
    ) -> Result<Self> {
        let d = target_depth;
        if !(1..=MAX_OBLIVIOUS_DEPTH).contains(&d) {
            return Err(ArborError::InvalidConfig {
                field: "depth",
                reason: format!("must be in 1..={MAX_OBLIVIOUS_DEPTH}, got {d}"),
            });
        }
        let max_leaves = 1usize << d;
        let max_hist_level_cells = 1usize << (d - 1);
        let total_padded_bins = layout.total_padded_bins();
        let cell_bin_stride =
            total_padded_bins
                .checked_mul(k_outputs)
                .ok_or_else(|| ArborError::InvalidData {
                    context: "ObliviousBuildWorkspace::try_new",
                    reason: "total_padded_bins * k_outputs overflow".to_string(),
                })?;
        let bytes_per_cell = total_padded_bins
            .saturating_mul(
                k_outputs
                    .saturating_mul(core::mem::size_of::<HistBin>())
                    .saturating_add(core::mem::size_of::<u32>()),
            )
            .max(1);
        let max_budget_cells =
            (OBLIVIOUS_HIST_POOL_BUDGET_BYTES / (2 * bytes_per_cell).max(1)).max(2);
        let pool_cells = max_hist_level_cells.min(max_budget_cells).max(1);

        let level_bins_len =
            pool_cells
                .checked_mul(cell_bin_stride)
                .ok_or_else(|| ArborError::InvalidData {
                    context: "ObliviousBuildWorkspace::try_new",
                    reason: "oblivious histogram pool size overflow".to_string(),
                })?;
        let level_counts_len =
            pool_cells
                .checked_mul(total_padded_bins)
                .ok_or_else(|| ArborError::InvalidData {
                    context: "ObliviousBuildWorkspace::try_new",
                    reason: "oblivious count pool size overflow".to_string(),
                })?;

        let (row_gh_f32, ordered_gh_f32, row_gh_f64, ordered_gh_f64) = match precision {
            GradHessPrecision::F32 => {
                let len = n_rows
                    .checked_mul(k_outputs)
                    .ok_or_else(|| ArborError::InvalidData {
                        context: "ObliviousBuildWorkspace::try_new",
                        reason: "n_rows * k_outputs overflow".to_string(),
                    })?;
                (
                    AlignedVec::try_zeroed(len)?,
                    AlignedVec::try_zeroed(len)?,
                    AlignedVec::new(),
                    AlignedVec::new(),
                )
            }
            GradHessPrecision::F64 => {
                let len = n_rows
                    .checked_mul(k_outputs)
                    .ok_or_else(|| ArborError::InvalidData {
                        context: "ObliviousBuildWorkspace::try_new",
                        reason: "n_rows * k_outputs overflow".to_string(),
                    })?;
                (
                    AlignedVec::new(),
                    AlignedVec::new(),
                    AlignedVec::try_zeroed(len)?,
                    AlignedVec::try_zeroed(len)?,
                )
            }
        };

        let max_group_padded_bins = exec_group_spans
            .iter()
            .map(|s| s.slot_len)
            .max()
            .unwrap_or(1)
            .max(max_feature_bins);

        let mut thread_scratch = Vec::with_capacity(max_threads.max(1));
        for _ in 0..max_threads.max(1) {
            thread_scratch.push(Mutex::new(ObliviousSplitThreadScratch::try_new(
                max_leaves,
                k_outputs,
                max_feature_bins.max(1),
                max_group_padded_bins,
            )?));
        }

        let ck_max = max_leaves.saturating_mul(k_outputs);
        let max_cat_words = max_feature_bins.div_ceil(64).max(1);

        let ds_rows = dataset.n_rows().max(1);
        let columns = dataset.columns();
        let bundles = dataset.bundles();
        let exec_groups = dataset.execution_groups();
        let mut group_work_per_1k_rows = Vec::with_capacity(exec_groups.len());
        let mut group_fixed_bins = Vec::with_capacity(exec_groups.len());
        for &group in exec_groups {
            let (eff_per_1k, fixed_bins) = match group {
                ExecutionGroup::Single { feature } => {
                    let col = &columns[feature as usize];
                    let eff = match col {
                        FeatureColumn::SparseU8 { .. } | FeatureColumn::SparseU16 { .. } => {
                            let col_nnz = col.nnz();
                            ((col_nnz.saturating_mul(1024)).div_ceil(ds_rows)).clamp(16, 1024)
                                as u32
                        }
                        _ => 1024,
                    };
                    (eff, 0u32)
                }
                ExecutionGroup::Bundle { bundle_id } => {
                    let bundle = &bundles[bundle_id as usize];
                    (1536u32, u32::from(bundle.total_bins()))
                }
            };
            group_work_per_1k_rows.push(eff_per_1k);
            group_fixed_bins.push(fixed_bins);
        }

        Ok(Self {
            target_depth: d,
            k_outputs,
            total_padded_bins,
            cell_bin_stride,
            pool_cells,
            level_bins_a: AlignedVec::try_zeroed(level_bins_len)?,
            level_counts_a: AlignedVec::try_zeroed(level_counts_len)?,
            level_bins_b: AlignedVec::try_zeroed(level_bins_len)?,
            level_counts_b: AlignedVec::try_zeroed(level_counts_len)?,
            row_gh_f32,
            row_gh_f64,
            ordered_gh_f32,
            ordered_gh_f64,
            cell_ranges: vec![NodeRange::new(0, 0); max_leaves],
            next_cell_ranges: vec![NodeRange::new(0, 0); max_leaves],
            cell_sums: vec![HistBin::zero(); ck_max],
            next_cell_sums: vec![HistBin::zero(); ck_max],
            cell_weights: vec![0.0_f64; ck_max],
            next_cell_weights: vec![0.0_f64; ck_max],
            cell_bounds: vec![MonotoneBounds::UNCONSTRAINED; max_leaves * k_outputs],
            next_cell_bounds: vec![MonotoneBounds::UNCONSTRAINED; max_leaves * k_outputs],
            non_empty_cells: Vec::with_capacity(max_leaves),
            build_cells: Vec::with_capacity(max_leaves),
            build_cell_ordered_off: vec![0usize; max_leaves],
            winning_cat_left_bins: Vec::with_capacity(max_feature_bins),
            winning_quant_bitset: vec![0u64; max_cat_words],
            quant_splits: Vec::with_capacity(d),
            quant_cat_bitsets: Vec::with_capacity(d.saturating_mul(max_cat_words)),
            quant_leaf_values: Vec::with_capacity(ck_max),
            level_monotone_signs: Vec::with_capacity(d),
            renewal_weights: vec![0.0_f64; ck_max],
            renewal_next_weights: vec![0.0_f64; ck_max],
            renewal_bounds: vec![MonotoneBounds::UNCONSTRAINED; ck_max],
            renewal_next_bounds: vec![MonotoneBounds::UNCONSTRAINED; ck_max],
            thread_scratch,
            level_features: Vec::with_capacity(n_features),
            tmp_sum_a: vec![HistBin::zero(); k_outputs],
            tmp_sum_b: vec![HistBin::zero(); k_outputs],
            sub_cancelled_parents: (0..pool_cells).map(|_| AtomicBool::new(false)).collect(),
            group_work_per_1k_rows,
            group_fixed_bins,
        })
    }

    /// Packs iteration gradients for the current tree into row-interleaved layout (`0` allocs).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn pack_iteration_grads(
        &mut self,
        precision: GradHessPrecision,
        grads_f32: &[GradHess],
        grads_f64: &[GradHessF64],
        n_rows: usize,
        output_idx: usize,
        pool: &ThreadPool,
    ) {
        let k = self.k_outputs;
        match precision {
            GradHessPrecision::F32 => {
                if k == 1 {
                    let src = &grads_f32[output_idx * n_rows..(output_idx + 1) * n_rows];
                    self.row_gh_f32.as_mut_slice().copy_from_slice(src);
                } else {
                    pack_row_interleaved_grads(
                        grads_f32,
                        n_rows,
                        k,
                        self.row_gh_f32.as_mut_slice(),
                        pool,
                    );
                }
            }
            GradHessPrecision::F64 => {
                if k == 1 {
                    let src = &grads_f64[output_idx * n_rows..(output_idx + 1) * n_rows];
                    self.row_gh_f64.as_mut_slice().copy_from_slice(src);
                } else {
                    pack_row_interleaved_grads(
                        grads_f64,
                        n_rows,
                        k,
                        self.row_gh_f64.as_mut_slice(),
                        pool,
                    );
                }
            }
        }
    }

    /// Builds one complete symmetric [`ObliviousTree`] into `out` with zero heap allocations.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_tree_into_buffer(
        &mut self,
        config: &BoostingConfig,
        effective_reg: &RegularizationConfig,
        shrinkage: f64,
        bag_rows: usize,
        range_sorted_root: bool,
        train_rows: Option<&[u32]>,
        train_rows_sorted: bool,
        subset_ds_indices: &mut [u32],
        tree_features: &[usize],
        active_exec_groups: &[u32],
        execution_groups: &[ExecutionGroup],
        exec_group_spans: &[ExecGroupSpan],
        bundle_workspaces: &[BundleWorkspace],
        layout: &LeafHistLayout,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        monotone_constraints: &[i8],
        interaction_tracker: &mut InteractionTracker,
        indices: &mut DoubleIndexBuf,
        partitioner: &mut DataPartition,
        iter_rng: &mut arborsum_core::rng::Xoshiro256PlusPlus,
        needs_leaf_renewal: bool,
        objective: ObjectiveDispatch<'_>,
        output_idx_scalar: usize,
        num_outputs_total: usize,
        training_scores: &[f64],
        targets: &TrainingTargets<'_>,
        goss_multipliers: Option<&[f64]>,
        leaf_renewal_scratch: &mut [(f64, f64)],
        feature_split_counts: &mut [u64],
        feature_gain_sums: &mut [f64],
        pool: &ThreadPool,
        out: &mut CompiledObliviousTreeBuffer,
    ) -> Result<()> {
        let k_outputs = self.k_outputs;
        let d_target = self.target_depth;
        let precision = config.grad_hess_precision;
        let block_size = config.determinism.deterministic_row_block_size;
        let n_rows = train_rows.map_or_else(|| dataset.n_rows(), |tr| tr.len());

        out.splits.clear();
        out.leaf_values.clear();
        out.cat_bitsets.clear();
        out.leaf_stats.clear();
        out.level_split_gains.clear();
        out.depth = 0;
        out.leaf_vector_dim = k_outputs as u32;

        self.quant_splits.clear();
        self.quant_cat_bitsets.clear();
        self.quant_leaf_values.clear();
        self.level_monotone_signs.clear();

        // Initialize root cell 0.
        self.cell_ranges[0] = NodeRange::new(0, bag_rows);
        let root_contiguous = range_sorted_root && bag_rows == n_rows;

        // Compute exact root cell sum across `0..k_outputs`.
        let active_root = &indices.active()[..bag_rows];
        match precision {
            GradHessPrecision::F32 => {
                if root_contiguous {
                    sum_vector_ordered_grads(
                        &self.row_gh_f32.as_slice()[..bag_rows * k_outputs],
                        bag_rows,
                        k_outputs,
                        &mut self.cell_sums[..k_outputs],
                        block_size,
                        pool,
                    );
                } else {
                    sum_vector_indexed_grads(
                        self.row_gh_f32.as_slice(),
                        active_root,
                        k_outputs,
                        &mut self.cell_sums[..k_outputs],
                        block_size,
                        pool,
                    );
                }
            }
            GradHessPrecision::F64 => {
                if root_contiguous {
                    sum_vector_ordered_grads(
                        &self.row_gh_f64.as_slice()[..bag_rows * k_outputs],
                        bag_rows,
                        k_outputs,
                        &mut self.cell_sums[..k_outputs],
                        block_size,
                        pool,
                    );
                } else {
                    sum_vector_indexed_grads(
                        self.row_gh_f64.as_slice(),
                        active_root,
                        k_outputs,
                        &mut self.cell_sums[..k_outputs],
                        block_size,
                        pool,
                    );
                }
            }
        }

        for k in 0..k_outputs {
            self.cell_bounds[k] = MonotoneBounds::UNCONSTRAINED;
            self.cell_weights[k] = compute_leaf_weight_with_bounds(
                self.cell_sums[k],
                bag_rows as u32,
                effective_reg,
                None,
                MonotoneBounds::UNCONSTRAINED,
            );
        }

        // Interaction constraints use node 0 (already reset by caller's `reset_tree()`).

        let cat_params = CategoricalSplitParams::new(
            effective_reg.min_data_per_group,
            DEFAULT_MAX_CAT_THRESHOLD,
        );

        let mut prev_in_a = false; // tracks whether previous level histograms live in A (`true`) or B (`false`).
        let mut actual_depth = 0usize;

        for level in 0..d_target {
            let num_cells = 1usize << level;
            let use_cached_pool = num_cells <= self.pool_cells;

            // Collect non-empty cells at this level.
            self.non_empty_cells.clear();
            for c in 0..num_cells {
                if self.cell_ranges[c].len > 0 {
                    self.non_empty_cells.push(c);
                }
            }
            if self.non_empty_cells.is_empty() {
                break;
            }

            // Filter eligible features for this level (interaction constraints + colsample_bynode).
            self.level_features.clear();
            if interaction_tracker.is_active() {
                interaction_tracker.filter_allowed_features(
                    0,
                    tree_features,
                    &mut self.level_features,
                );
            } else {
                self.level_features.extend_from_slice(tree_features);
            }
            if config.colsample_bynode < 1.0 && !self.level_features.is_empty() {
                let target_k = ((self.level_features.len() as f64) * config.colsample_bynode)
                    .round()
                    .max(1.0) as usize;
                let keep = target_k.min(self.level_features.len());
                if keep < self.level_features.len() {
                    // Deterministic Knuth Algorithm S over `level_features`.
                    let total = self.level_features.len();
                    let mut selected = 0usize;
                    let mut write_pos = 0usize;
                    for i in 0..total {
                        let remaining = (total - i) as f64;
                        let needed = (keep - selected) as f64;
                        if iter_rng.next_f64() * remaining < needed {
                            self.level_features[write_pos] = self.level_features[i];
                            write_pos += 1;
                            selected += 1;
                            if selected == keep {
                                break;
                            }
                        }
                    }
                    self.level_features.truncate(keep);
                }
            }
            if self.level_features.is_empty() {
                break;
            }

            // Build / subtract histograms and scan splits for this level.
            let winner_opt = if use_cached_pool {
                self.build_level_histograms_cached(
                    level,
                    num_cells,
                    prev_in_a,
                    root_contiguous && level == 0,
                    train_rows,
                    train_rows_sorted,
                    subset_ds_indices,
                    precision,
                    config.determinism,
                    active_exec_groups,
                    execution_groups,
                    exec_group_spans,
                    bundle_workspaces,
                    layout,
                    dataset,
                    indices.active(),
                    pool,
                );
                let curr_in_a = !prev_in_a;
                prev_in_a = curr_in_a;

                self.find_best_level_split_cached(
                    curr_in_a,
                    layout,
                    dataset,
                    &config.growth,
                    effective_reg,
                    cat_params,
                    monotone_constraints,
                    pool,
                )
            } else {
                // Deep anti-OOM streaming regime (`num_cells > pool_cells`): evaluate each
                // eligible feature one at a time directly from rows with zero extra allocation.
                self.find_best_level_split_streaming(
                    precision,
                    train_rows,
                    train_rows_sorted,
                    subset_ds_indices,
                    dataset,
                    &config.growth,
                    effective_reg,
                    cat_params,
                    monotone_constraints,
                    indices.active(),
                    pool,
                )
            };

            let Some(winner) = winner_opt else {
                break;
            };

            let win_feat = winner.feature;
            let win_meta = &dataset.column_metas()[win_feat];
            let win_mono = monotone_constraints.get(win_feat).copied().unwrap_or(0);

            // Emit `ObliviousSplit` + `QuantObliviousSplit` + `SplitDecision` for partitioning.
            let (ob_split, q_split) = if winner.is_categorical {
                let mapper = &mappers.as_slice()[win_feat];
                let BinMapperKind::Categorical(cat_mapper) = mapper.kind() else {
                    return Err(ArborError::InvalidData {
                        context: "ObliviousBuildWorkspace::build_tree_into_buffer",
                        reason: format!("feature {win_feat} expected categorical mapper"),
                    });
                };

                // Quantized bitset for partitioning & OOB routing.
                let q_words = usize::from(win_meta.num_bins).div_ceil(64);
                self.winning_quant_bitset.resize(q_words, 0);
                self.winning_quant_bitset.fill(0);
                fill_quantized_categorical_bitset_with_missing(
                    &self.winning_cat_left_bins,
                    win_meta.missing_bin,
                    winner.default_left,
                    win_meta.num_bins,
                    &mut self.winning_quant_bitset,
                );
                let q_cat_off = self.quant_cat_bitsets.len() as u32;
                self.quant_cat_bitsets
                    .extend_from_slice(&self.winning_quant_bitset[..q_words]);

                // Raw-category complement-aware bitset for `ObliviousTree` inference.
                let (raw_off, raw_words) = encode_raw_categorical_bitset(
                    cat_mapper.bin_to_category(),
                    &self.winning_quant_bitset[..q_words],
                    winner.default_left,
                    &mut out.cat_bitsets,
                )?;

                (
                    ObliviousSplit::categorical(
                        win_feat as u32,
                        raw_off,
                        raw_words,
                        winner.default_left,
                    ),
                    QuantObliviousSplit {
                        feature: win_feat as u32,
                        threshold_bin: winner.threshold_bin,
                        missing_bin: win_meta.missing_bin.unwrap_or(u16::MAX),
                        default_left: winner.default_left,
                        is_categorical: true,
                        cat_bitset_offset: q_cat_off,
                        cat_bitset_words: q_words as u16,
                    },
                )
            } else {
                let mapper = &mappers.as_slice()[win_feat];
                let threshold = match mapper.kind() {
                    BinMapperKind::Numerical(num_mapper) => {
                        let bounds = num_mapper.upper_bounds();
                        bounds[usize::from(winner.threshold_bin)]
                    }
                    BinMapperKind::Categorical(_) => {
                        return Err(ArborError::InvalidData {
                            context: "ObliviousBuildWorkspace::build_tree_into_buffer",
                            reason: format!("feature {win_feat} expected numerical mapper"),
                        });
                    }
                };
                (
                    ObliviousSplit::numerical(win_feat as u32, threshold, winner.default_left),
                    QuantObliviousSplit {
                        feature: win_feat as u32,
                        threshold_bin: winner.threshold_bin,
                        missing_bin: win_meta.missing_bin.unwrap_or(u16::MAX),
                        default_left: winner.default_left,
                        is_categorical: false,
                        cat_bitset_offset: 0,
                        cat_bitset_words: 0,
                    },
                )
            };

            out.splits.push(ob_split);
            out.level_split_gains.push(winner.gain);
            self.quant_splits.push(q_split);
            self.level_monotone_signs.push(win_mono);
            feature_split_counts[win_feat] += 1;
            feature_gain_sums[win_feat] += winner.gain;
            actual_depth += 1;

            // Restrict whole-path interaction constraints on node 0 for subsequent levels
            // (using distinct scratch slot 1, then mirrored back into node 0).
            if interaction_tracker.is_active() {
                interaction_tracker.propagate_split(0, win_feat, 0, 1)?;
            }

            // Partition all `num_cells` cells in MSB-first order (`2*c` = Left, `2*c + 1` = Right).
            let q_words = usize::from(win_meta.num_bins).div_ceil(64);
            self.partition_level_cells(
                num_cells,
                bag_rows,
                win_feat,
                winner.is_categorical,
                winner.threshold_bin,
                q_words,
                win_meta.missing_bin,
                winner.default_left,
                train_rows,
                dataset,
                &config.determinism,
                indices,
                partitioner,
                pool,
            )?;

            // Advance `cell_sums`, `cell_weights`, and `cell_bounds` to level `level + 1`.
            let eff_reg_level = if winner.is_categorical {
                RegularizationConfig {
                    reg_lambda: effective_reg.reg_lambda + effective_reg.cat_l2,
                    ..*effective_reg
                }
            } else {
                *effective_reg
            };
            let eff_min_samples = if winner.is_categorical {
                config
                    .growth
                    .min_child_samples
                    .max(effective_reg.min_data_per_group)
            } else {
                config.growth.min_child_samples
            };
            self.advance_level_cell_stats(
                num_cells,
                precision,
                block_size,
                eff_min_samples,
                config.growth.min_child_weight,
                &eff_reg_level,
                win_mono,
                indices.active(),
                pool,
            )?;

            core::mem::swap(&mut self.cell_ranges, &mut self.next_cell_ranges);
            core::mem::swap(&mut self.cell_sums, &mut self.next_cell_sums);
            core::mem::swap(&mut self.cell_weights, &mut self.next_cell_weights);
            core::mem::swap(&mut self.cell_bounds, &mut self.next_cell_bounds);
        }

        let final_leaves = 1usize << actual_depth;

        // Optional exact zero-allocation leaf renewal (`L1`, `Mape`, `Quantile`, `MultiQuantile`).
        if needs_leaf_renewal {
            self.renew_oblivious_leaves(
                actual_depth,
                effective_reg,
                objective,
                output_idx_scalar,
                num_outputs_total,
                training_scores,
                targets,
                goss_multipliers,
                indices.active(),
                leaf_renewal_scratch,
                pool,
            )?;
        }

        // Apply shrinkage and emit final `leaf_values` + `ObliviousLeafStat`.
        out.depth = actual_depth;
        for leaf_id in 0..final_leaves {
            let n_l = self.cell_ranges[leaf_id].len as u32;
            let base = leaf_id * k_outputs;
            for k in 0..k_outputs {
                let shrunk = canonicalize_zero(self.cell_weights[base + k] * shrinkage);
                out.leaf_values.push(shrunk);
                self.quant_leaf_values.push(shrunk);
            }
            let sum_hess = if n_l == 0 {
                0.0
            } else if k_outputs == 1 {
                self.cell_sums[base].sum_hess.max(0.0)
            } else {
                let mut h = 0.0_f64;
                for k in 0..k_outputs {
                    h += self.cell_sums[base + k].sum_hess.max(0.0);
                }
                h
            };
            out.leaf_stats.push(ObliviousLeafStat {
                sum_hess,
                sample_count: n_l,
            });
        }

        Ok(())
    }

    /// Returns the final leaf row ranges `[0..(1 << depth)]` for zero-traversal in-bag score updates.
    #[inline]
    pub(crate) fn final_leaf_ranges(&self, depth: usize) -> &[NodeRange] {
        &self.cell_ranges[..(1usize << depth)]
    }

    /// Builds smaller-sibling histograms and performs cancellation-guarded parent-minus-smaller
    /// subtraction into the current level ping-pong buffer.
    #[allow(clippy::too_many_arguments)]
    fn build_level_histograms_cached(
        &mut self,
        level: usize,
        num_cells: usize,
        prev_in_a: bool,
        root_contiguous: bool,
        train_rows: Option<&[u32]>,
        train_rows_sorted: bool,
        subset_ds_indices: &mut [u32],
        precision: GradHessPrecision,
        determinism: DeterminismConfig,
        active_exec_groups: &[u32],
        execution_groups: &[ExecutionGroup],
        exec_group_spans: &[ExecGroupSpan],
        bundle_workspaces: &[BundleWorkspace],
        layout: &LeafHistLayout,
        dataset: &QuantizedDataset,
        active_indices: &[u32],
        pool: &ThreadPool,
    ) {
        let k_outputs = self.k_outputs;
        let cell_bin_stride = self.cell_bin_stride;
        let cell_cnt_stride = self.total_padded_bins;
        let n_active_groups = active_exec_groups.len();
        let ds_contiguous = root_contiguous && train_rows.is_none();
        let ds_indices_sorted = train_rows.is_none() || train_rows_sorted;

        // Decide which cells must be built from rows (`build_cells`) vs copied/subtracted.
        self.build_cells.clear();
        if level == 0 {
            self.build_cells.push(0);
        } else {
            let num_parents = num_cells / 2;
            for p in 0..num_parents {
                let n_l = self.cell_ranges[2 * p].len;
                let n_r = self.cell_ranges[2 * p + 1].len;
                if n_l > 0 && n_r > 0 {
                    let smaller = if n_l <= n_r { 2 * p } else { 2 * p + 1 };
                    self.build_cells.push(smaller);
                }
            }
        }

        // Gather sequential row-interleaved gradients ONCE for all `build_cells` (except
        // contiguous root `l == 0`, which reads `row_gh` directly with zero gather!).
        let mut total_build_rows = 0usize;
        for &c in &self.build_cells {
            self.build_cell_ordered_off[c] = total_build_rows;
            total_build_rows += self.cell_ranges[c].len;
        }
        if let Some(tr) = train_rows {
            for &c in &self.build_cells {
                let range = self.cell_ranges[c];
                let off = self.build_cell_ordered_off[c];
                if root_contiguous {
                    subset_ds_indices[off..off + range.len].copy_from_slice(&tr[range.as_range()]);
                } else {
                    let idxs = &active_indices[range.as_range()];
                    let dst = &mut subset_ds_indices[off..off + range.len];
                    for (slot, &local) in dst.iter_mut().zip(idxs.iter()) {
                        *slot = tr[local as usize];
                    }
                }
            }
        }
        if !root_contiguous && total_build_rows > 0 {
            let n_bc = self.build_cells.len();
            if n_bc >= 2
                && total_build_rows.saturating_mul(k_outputs) >= PARALLEL_PACK_MIN_ITEMS
                && pool.num_threads() > 1
            {
                // Single-barrier multi-cell gather across all `build_cells` (splitting large cells
                // into balanced sub-chunks so skewed cells load-balance across all threads).
                let target_chunks = pool
                    .num_threads()
                    .saturating_mul(2)
                    .clamp(n_bc, MAX_OBLIVIOUS_SLOTS);
                let chunk_rows = total_build_rows.div_ceil(target_chunks).max(1_024);

                match precision {
                    GradHessPrecision::F32 => {
                        type CellGatherSlot<'a> =
                            CacheLineAligned<Mutex<Option<(&'a [u32], &'a mut [GradHess])>>>;
                        let mut slots: [CellGatherSlot<'_>; MAX_OBLIVIOUS_SLOTS] =
                            [const { CacheLineAligned::new(Mutex::new(None)) };
                                MAX_OBLIVIOUS_SLOTS];
                        let mut n_tasks = 0usize;
                        let mut rest_dst =
                            &mut self.ordered_gh_f32.as_mut_slice()[..total_build_rows * k_outputs];
                        for &c in &self.build_cells {
                            let range = self.cell_ranges[c];
                            if range.len == 0 {
                                continue;
                            }
                            let (cell_dst, tail_dst) = rest_dst.split_at_mut(range.len * k_outputs);
                            rest_dst = tail_dst;
                            let mut cell_idxs = &active_indices[range.as_range()];
                            let mut cur_dst = cell_dst;
                            while !cell_idxs.is_empty() {
                                let rem_slots = MAX_OBLIVIOUS_SLOTS - n_tasks;
                                let take = if rem_slots <= 1 {
                                    cell_idxs.len()
                                } else {
                                    cell_idxs.len().min(chunk_rows)
                                };
                                let (hi, ti) = cell_idxs.split_at(take);
                                let (hd, td) = cur_dst.split_at_mut(take * k_outputs);
                                *slots[n_tasks].get_mut().unwrap_or_else(|e| e.into_inner()) =
                                    Some((hi, hd));
                                n_tasks += 1;
                                cell_idxs = ti;
                                cur_dst = td;
                            }
                        }
                        let row_gh = self.row_gh_f32.as_slice();
                        let next_t = AtomicUsize::new(0);
                        let eff_t = pool.num_threads().min(n_tasks);
                        pool.broadcast_up_to(eff_t, |_tid, _| {
                            loop {
                                let u = next_t.fetch_add(1, Ordering::Relaxed);
                                if u >= n_tasks {
                                    return;
                                }
                                let Some((idxs, dst)) =
                                    slots[u].lock().unwrap_or_else(|e| e.into_inner()).take()
                                else {
                                    continue;
                                };
                                match k_outputs {
                                    1 => {
                                        for (pos, &r) in idxs.iter().enumerate() {
                                            dst[pos] = row_gh[r as usize];
                                        }
                                    }
                                    2 => {
                                        for (pos, &r) in idxs.iter().enumerate() {
                                            let s = (r as usize) * 2;
                                            let d = pos * 2;
                                            dst[d] = row_gh[s];
                                            dst[d + 1] = row_gh[s + 1];
                                        }
                                    }
                                    3 => {
                                        for (pos, &r) in idxs.iter().enumerate() {
                                            let s = (r as usize) * 3;
                                            let d = pos * 3;
                                            dst[d..d + 3].copy_from_slice(&row_gh[s..s + 3]);
                                        }
                                    }
                                    4 => {
                                        for (pos, &r) in idxs.iter().enumerate() {
                                            let s = (r as usize) * 4;
                                            let d = pos * 4;
                                            dst[d..d + 4].copy_from_slice(&row_gh[s..s + 4]);
                                        }
                                    }
                                    7 => {
                                        for (pos, &r) in idxs.iter().enumerate() {
                                            let s = (r as usize) * 7;
                                            let d = pos * 7;
                                            dst[d..d + 7].copy_from_slice(&row_gh[s..s + 7]);
                                        }
                                    }
                                    _ => {
                                        for (pos, &r) in idxs.iter().enumerate() {
                                            let s = (r as usize) * k_outputs;
                                            let d = pos * k_outputs;
                                            dst[d..d + k_outputs]
                                                .copy_from_slice(&row_gh[s..s + k_outputs]);
                                        }
                                    }
                                }
                            }
                        });
                    }
                    GradHessPrecision::F64 => {
                        type CellGatherSlot64<'a> =
                            CacheLineAligned<Mutex<Option<(&'a [u32], &'a mut [GradHessF64])>>>;
                        let mut slots: [CellGatherSlot64<'_>; MAX_OBLIVIOUS_SLOTS] =
                            [const { CacheLineAligned::new(Mutex::new(None)) };
                                MAX_OBLIVIOUS_SLOTS];
                        let mut n_tasks = 0usize;
                        let mut rest_dst =
                            &mut self.ordered_gh_f64.as_mut_slice()[..total_build_rows * k_outputs];
                        for &c in &self.build_cells {
                            let range = self.cell_ranges[c];
                            if range.len == 0 {
                                continue;
                            }
                            let (cell_dst, tail_dst) = rest_dst.split_at_mut(range.len * k_outputs);
                            rest_dst = tail_dst;
                            let mut cell_idxs = &active_indices[range.as_range()];
                            let mut cur_dst = cell_dst;
                            while !cell_idxs.is_empty() {
                                let rem_slots = MAX_OBLIVIOUS_SLOTS - n_tasks;
                                let take = if rem_slots <= 1 {
                                    cell_idxs.len()
                                } else {
                                    cell_idxs.len().min(chunk_rows)
                                };
                                let (hi, ti) = cell_idxs.split_at(take);
                                let (hd, td) = cur_dst.split_at_mut(take * k_outputs);
                                *slots[n_tasks].get_mut().unwrap_or_else(|e| e.into_inner()) =
                                    Some((hi, hd));
                                n_tasks += 1;
                                cell_idxs = ti;
                                cur_dst = td;
                            }
                        }
                        let row_gh = self.row_gh_f64.as_slice();
                        let next_t = AtomicUsize::new(0);
                        let eff_t = pool.num_threads().min(n_tasks);
                        pool.broadcast_up_to(eff_t, |_tid, _| {
                            loop {
                                let u = next_t.fetch_add(1, Ordering::Relaxed);
                                if u >= n_tasks {
                                    return;
                                }
                                let Some((idxs, dst)) =
                                    slots[u].lock().unwrap_or_else(|e| e.into_inner()).take()
                                else {
                                    continue;
                                };
                                for (pos, &r) in idxs.iter().enumerate() {
                                    let s = (r as usize) * k_outputs;
                                    let d = pos * k_outputs;
                                    dst[d..d + k_outputs]
                                        .copy_from_slice(&row_gh[s..s + k_outputs]);
                                }
                            }
                        });
                    }
                }
            } else {
                for &c in &self.build_cells {
                    let range = self.cell_ranges[c];
                    let off = self.build_cell_ordered_off[c];
                    let idxs = &active_indices[range.as_range()];
                    match precision {
                        GradHessPrecision::F32 => {
                            gather_vector_ordered_grads(
                                self.row_gh_f32.as_slice(),
                                idxs,
                                k_outputs,
                                &mut self.ordered_gh_f32.as_mut_slice()
                                    [off * k_outputs..(off + range.len) * k_outputs],
                                pool,
                            );
                        }
                        GradHessPrecision::F64 => {
                            gather_vector_ordered_grads(
                                self.row_gh_f64.as_slice(),
                                idxs,
                                k_outputs,
                                &mut self.ordered_gh_f64.as_mut_slice()
                                    [off * k_outputs..(off + range.len) * k_outputs],
                                pool,
                            );
                        }
                    }
                }
            }
        }

        // Split ping-pong buffers cleanly into `(prev_bins, prev_counts)` and `(curr_bins, curr_counts)`.
        let (prev_bins, prev_counts, curr_bins, curr_counts) = if prev_in_a {
            (
                self.level_bins_a.as_slice(),
                self.level_counts_a.as_slice(),
                self.level_bins_b.as_mut_slice(),
                self.level_counts_b.as_mut_slice(),
            )
        } else {
            (
                self.level_bins_b.as_slice(),
                self.level_counts_b.as_slice(),
                self.level_bins_a.as_mut_slice(),
                self.level_counts_a.as_mut_slice(),
            )
        };

        // Step A: Build histograms for every `(exec_group, build_cell)` pair.
        // Under `deterministic == true`, stripe eligibility & count MUST NOT depend on
        // `pool.num_threads()` so `1T`, `4T`, and `14T` accumulate and merge the exact same
        // stripes in the exact same order (`0` ULP).
        // Under `deterministic == false`, stripe ONLY when `total_units < 2 * pool.num_threads()`
        // with work-proportional `target_s = (2 * T).div_ceil(total_units)` so `l >= 2` skips
        // extra scratch-slot zero/merge barriers and executes single-barrier Branch 3.
        let n_build_cells = self.build_cells.len();
        let total_units = n_active_groups.saturating_mul(n_build_cells);
        let usable_pool_slots = self.pool_cells.min(MAX_BUILD_WAVE_SLOTS);
        let free_slots = usable_pool_slots.saturating_sub(num_cells);
        let det_stripe_eligible = if determinism.deterministic {
            k_outputs <= 16
                && total_units > 0
                && total_units < 32
                && total_build_rows >= DET_STRIPE_MIN_ROWS
        } else {
            k_outputs <= 16
                && pool.num_threads() > 1
                && total_units > 0
                && total_units < 2 * pool.num_threads()
                && total_build_rows >= DET_STRIPE_MIN_ROWS
        };

        if det_stripe_eligible
            && free_slots >= n_build_cells
            && n_build_cells <= MAX_BUILD_WAVE_SLOTS
        {
            // Unused-slot multi-stripe parallel build for BOTH `Single` and `Bundle` groups!
            // Stripe 0 of build cell `c` writes directly into `curr_bins[c]`; stripes `1..s_cnt`
            // write into unused pool slots `num_cells..`, so all `(cell, group, stripe)` tasks
            // execute in ONE LPT-balanced parallel wave followed by ONE parallel merge wave!
            let max_s_by_slots = (free_slots / n_build_cells) + 1;
            let target_s = if determinism.deterministic {
                64usize.div_ceil(total_units)
            } else {
                (2 * pool.num_threads()).div_ceil(total_units)
            }
            .clamp(2, 6)
            .min(max_s_by_slots);

            let mut cell_s_cnt = [1usize; MAX_BUILD_WAVE_SLOTS];
            let mut cell_scratch_base = [0usize; MAX_BUILD_WAVE_SLOTS];
            let mut next_scratch_slot = num_cells;
            for (ci, &c) in self.build_cells.iter().enumerate() {
                let r_len = self.cell_ranges[c].len;
                let sc = if r_len >= DET_STRIPE_MIN_ROWS {
                    target_s.min((r_len / 4_096).max(1))
                } else {
                    1
                };
                cell_s_cnt[ci] = sc;
                cell_scratch_base[ci] = next_scratch_slot;
                next_scratch_slot += sc - 1;
            }

            // Build table mapping every active slot -> `(build_cell_idx, stripe_idx)`.
            let total_used_slots = next_scratch_slot;
            let mut slot_info = [(u16::MAX, 0u16); MAX_BUILD_WAVE_SLOTS];
            let mut slot_list = [0u16; MAX_BUILD_WAVE_SLOTS];
            let mut n_slot_list = 0usize;
            for (ci, &c) in self.build_cells.iter().enumerate() {
                slot_info[c] = (ci as u16, 0);
                slot_list[n_slot_list] = c as u16;
                n_slot_list += 1;
            }
            for (ci, &_c) in self.build_cells.iter().enumerate() {
                let sc = cell_s_cnt[ci];
                let sb = cell_scratch_base[ci];
                for s_idx in 1..sc {
                    let s_slot = sb + (s_idx - 1);
                    slot_info[s_slot] = (ci as u16, s_idx as u16);
                    slot_list[n_slot_list] = s_slot as u16;
                    n_slot_list += 1;
                }
            }
            // `slot_list[..n_slot_list]` is already strictly ascending (`build_cells` < `num_cells`
            // followed by sequential scratch slots `num_cells..total_used_slots`)!

            if pool.num_threads() <= 1 {
                for &s_slot_u16 in &slot_list[..n_slot_list] {
                    let s_slot = usize::from(s_slot_u16);
                    let (ci_u16, s_idx_u16) = slot_info[s_slot];
                    let ci = usize::from(ci_u16);
                    let s_idx = usize::from(s_idx_u16);
                    let c = self.build_cells[ci];
                    let sc = cell_s_cnt[ci];
                    let range = self.cell_ranges[c];
                    let ord_off = self.build_cell_ordered_off[c];
                    let s_len_step = range.len.div_ceil(sc).max(1);
                    let s_lo = (s_idx * s_len_step).min(range.len);
                    let s_hi = ((s_idx + 1) * s_len_step).min(range.len);
                    let cell_idxs = if train_rows.is_some() {
                        &subset_ds_indices[ord_off + s_lo..ord_off + s_hi]
                    } else {
                        &active_indices[range.start + s_lo..range.start + s_hi]
                    };
                    for &g_u32 in active_exec_groups {
                        let g_idx = g_u32 as usize;
                        let group = execution_groups[g_idx];
                        let span = exec_group_spans[g_idx];
                        let dst_b = &mut curr_bins[s_slot * cell_bin_stride
                            + span.slot_start * k_outputs
                            ..s_slot * cell_bin_stride
                                + (span.slot_start + span.slot_len) * k_outputs];
                        let dst_c = &mut curr_counts[s_slot * cell_cnt_stride + span.slot_start
                            ..s_slot * cell_cnt_stride + span.slot_start + span.slot_len];
                        match precision {
                            GradHessPrecision::F32 => {
                                let gh = if root_contiguous {
                                    &self.row_gh_f32.as_slice()[s_lo * k_outputs..s_hi * k_outputs]
                                } else {
                                    &self.ordered_gh_f32.as_slice()
                                        [(ord_off + s_lo) * k_outputs..(ord_off + s_hi) * k_outputs]
                                };
                                accum_vector_exec_group_raw(
                                    group,
                                    span,
                                    dataset,
                                    bundle_workspaces,
                                    cell_idxs,
                                    ds_contiguous.then_some(s_lo),
                                    ds_indices_sorted,
                                    gh,
                                    k_outputs,
                                    dst_b,
                                    dst_c,
                                );
                            }
                            GradHessPrecision::F64 => {
                                let gh = if root_contiguous {
                                    &self.row_gh_f64.as_slice()[s_lo * k_outputs..s_hi * k_outputs]
                                } else {
                                    &self.ordered_gh_f64.as_slice()
                                        [(ord_off + s_lo) * k_outputs..(ord_off + s_hi) * k_outputs]
                                };
                                accum_vector_exec_group_raw(
                                    group,
                                    span,
                                    dataset,
                                    bundle_workspaces,
                                    cell_idxs,
                                    ds_contiguous.then_some(s_lo),
                                    ds_indices_sorted,
                                    gh,
                                    k_outputs,
                                    dst_b,
                                    dst_c,
                                );
                            }
                        }
                    }
                }

                // Merge stripes `1..sc` into slot `c` in strict ascending order + finalize `mfb`.
                let (primary_bins, scratch_bins) =
                    curr_bins.split_at_mut(num_cells * cell_bin_stride);
                let (primary_counts, scratch_counts) =
                    curr_counts.split_at_mut(num_cells * cell_cnt_stride);
                for (ci, &c) in self.build_cells.iter().enumerate() {
                    let sc = cell_s_cnt[ci];
                    let sb = cell_scratch_base[ci];
                    let range = self.cell_ranges[c];
                    let ord_off = self.build_cell_ordered_off[c];
                    let cell_idxs = if train_rows.is_some() {
                        &subset_ds_indices[ord_off..ord_off + range.len]
                    } else {
                        &active_indices[range.as_range()]
                    };
                    let c_sums = &self.cell_sums[c * k_outputs..(c + 1) * k_outputs];
                    for &g_u32 in active_exec_groups {
                        let g_idx = g_u32 as usize;
                        let group = execution_groups[g_idx];
                        let span = exec_group_spans[g_idx];
                        let dst_b = &mut primary_bins[c * cell_bin_stride
                            + span.slot_start * k_outputs
                            ..c * cell_bin_stride + (span.slot_start + span.slot_len) * k_outputs];
                        let dst_c = &mut primary_counts[c * cell_cnt_stride + span.slot_start
                            ..c * cell_cnt_stride + span.slot_start + span.slot_len];
                        for s_idx in 1..sc {
                            let rel_slot = (sb + (s_idx - 1)) - num_cells;
                            let src_b = &scratch_bins[rel_slot * cell_bin_stride
                                + span.slot_start * k_outputs
                                ..rel_slot * cell_bin_stride
                                    + (span.slot_start + span.slot_len) * k_outputs];
                            let src_c = &scratch_counts[rel_slot * cell_cnt_stride + span.slot_start
                                ..rel_slot * cell_cnt_stride + span.slot_start + span.slot_len];
                            for b in 0..span.slot_len {
                                let cnt = src_c[b];
                                if cnt > 0 {
                                    dst_c[b] += cnt;
                                    let bo = b * k_outputs;
                                    for k in 0..k_outputs {
                                        dst_b[bo + k].add_assign(src_b[bo + k]);
                                    }
                                }
                            }
                        }
                        match precision {
                            GradHessPrecision::F32 => {
                                let gh = if root_contiguous {
                                    &self.row_gh_f32.as_slice()[..range.len * k_outputs]
                                } else {
                                    &self.ordered_gh_f32.as_slice()
                                        [ord_off * k_outputs..(ord_off + range.len) * k_outputs]
                                };
                                finalize_vector_exec_group_mfb(
                                    group,
                                    span,
                                    dataset,
                                    layout,
                                    bundle_workspaces,
                                    cell_idxs,
                                    ds_contiguous.then_some(0),
                                    ds_indices_sorted,
                                    gh,
                                    k_outputs,
                                    c_sums,
                                    dst_b,
                                    dst_c,
                                );
                            }
                            GradHessPrecision::F64 => {
                                let gh = if root_contiguous {
                                    &self.row_gh_f64.as_slice()[..range.len * k_outputs]
                                } else {
                                    &self.ordered_gh_f64.as_slice()
                                        [ord_off * k_outputs..(ord_off + range.len) * k_outputs]
                                };
                                finalize_vector_exec_group_mfb(
                                    group,
                                    span,
                                    dataset,
                                    layout,
                                    bundle_workspaces,
                                    cell_idxs,
                                    ds_contiguous.then_some(0),
                                    ds_indices_sorted,
                                    gh,
                                    k_outputs,
                                    c_sums,
                                    dst_b,
                                    dst_c,
                                );
                            }
                        }
                    }
                }
            } else {
                // Parallel wave 1: build ALL `(slot, group)` stripes in LPT-sorted waves
                // (`MAX_BUILD_WAVE_SLOTS = 256` -> single barrier for Covertype levels 0..2!).
                type StripeBuildUnit<'a> = (usize, usize, usize, &'a mut [HistBin], &'a mut [u32]);
                let mut rest_bins = &mut curr_bins[..total_used_slots * cell_bin_stride];
                let mut rest_counts = &mut curr_counts[..total_used_slots * cell_cnt_stride];
                let mut prev_slot = 0usize;
                let mut s_cursor = 0usize;
                let mut grp_cursor = 0usize;
                let mut within_slot_bins: &mut [HistBin] = &mut [];
                let mut within_slot_counts: &mut [u32] = &mut [];
                let mut within_slot_pos = 0usize;

                while s_cursor < n_slot_list {
                    let mut wave_slots: [CacheLineAligned<Mutex<Option<StripeBuildUnit<'_>>>>;
                        MAX_BUILD_WAVE_SLOTS] =
                        [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_BUILD_WAVE_SLOTS];
                    let mut weights = [0u64; MAX_BUILD_WAVE_SLOTS];
                    let mut order = [0u16; MAX_BUILD_WAVE_SLOTS];
                    let mut wave_len = 0usize;

                    while s_cursor < n_slot_list && wave_len < MAX_BUILD_WAVE_SLOTS {
                        let s_slot = usize::from(slot_list[s_cursor]);
                        let (ci_u16, s_idx_u16) = slot_info[s_slot];
                        let ci = usize::from(ci_u16);
                        let s_idx = usize::from(s_idx_u16);
                        if grp_cursor == 0 {
                            let skip_slots = s_slot - prev_slot;
                            let (_, ab) = rest_bins.split_at_mut(skip_slots * cell_bin_stride);
                            let (_, ac) = rest_counts.split_at_mut(skip_slots * cell_cnt_stride);
                            let (sb, tb) = ab.split_at_mut(cell_bin_stride);
                            let (sc, tc) = ac.split_at_mut(cell_cnt_stride);
                            within_slot_bins = sb;
                            within_slot_counts = sc;
                            within_slot_pos = 0;
                            rest_bins = tb;
                            rest_counts = tc;
                            prev_slot = s_slot + 1;
                        }
                        let c = self.build_cells[ci];
                        let r_len = self.cell_ranges[c].len;
                        let s_len_step = r_len.div_ceil(cell_s_cnt[ci]).max(1);
                        let s_lo = (s_idx * s_len_step).min(r_len);
                        let s_hi = ((s_idx + 1) * s_len_step).min(r_len);
                        let s_rows = s_hi - s_lo;

                        while grp_cursor < n_active_groups && wave_len < MAX_BUILD_WAVE_SLOTS {
                            let g_idx = active_exec_groups[grp_cursor] as usize;
                            let span = exec_group_spans[g_idx];
                            let skip_s = span.slot_start - within_slot_pos;
                            let (_, ab) = within_slot_bins.split_at_mut(skip_s * k_outputs);
                            let (_, ac) = within_slot_counts.split_at_mut(skip_s);
                            let (gb, tb) = ab.split_at_mut(span.slot_len * k_outputs);
                            let (gc, tc) = ac.split_at_mut(span.slot_len);
                            within_slot_bins = tb;
                            within_slot_counts = tc;
                            within_slot_pos = span.slot_start + span.slot_len;

                            *wave_slots[wave_len]
                                .get_mut()
                                .unwrap_or_else(|e| e.into_inner()) =
                                Some((ci, s_idx, g_idx, gb, gc));
                            weights[wave_len] = estimate_group_task_weight(
                                s_rows,
                                self.group_work_per_1k_rows[g_idx],
                                self.group_fixed_bins[g_idx],
                                k_outputs,
                            );
                            order[wave_len] = wave_len as u16;
                            wave_len += 1;
                            grp_cursor += 1;
                        }
                        if grp_cursor >= n_active_groups {
                            grp_cursor = 0;
                            s_cursor += 1;
                        }
                    }

                    if wave_len == 0 {
                        break;
                    }
                    // LPT insertion sort (heaviest bundles & stripes dispatched first).
                    for i in 1..wave_len {
                        let key = order[i];
                        let kw = weights[usize::from(key)];
                        let mut j = i;
                        while j > 0 && weights[usize::from(order[j - 1])] < kw {
                            order[j] = order[j - 1];
                            j -= 1;
                        }
                        order[j] = key;
                    }

                    let next_u = AtomicUsize::new(0);
                    let eff_t = pool.num_threads().min(wave_len);
                    let order_slice = &order[..wave_len];
                    let build_cells_ref = self.build_cells.as_slice();
                    let cell_ranges_ref = self.cell_ranges.as_slice();
                    let ord_off_ref = self.build_cell_ordered_off.as_slice();
                    let row_gh_f32_ref = self.row_gh_f32.as_slice();
                    let ord_gh_f32_ref = self.ordered_gh_f32.as_slice();
                    let row_gh_f64_ref = self.row_gh_f64.as_slice();
                    let ord_gh_f64_ref = self.ordered_gh_f64.as_slice();
                    let subset_ds_ref: &[u32] = subset_ds_indices;

                    pool.broadcast_up_to(eff_t, |_tid, _| {
                        loop {
                            let pos = next_u.fetch_add(1, Ordering::Relaxed);
                            if pos >= wave_len {
                                return;
                            }
                            let u = usize::from(order_slice[pos]);
                            let Some((ci, s_idx, g_idx, dst_b, dst_c)) = wave_slots[u]
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .take()
                            else {
                                continue;
                            };
                            let c = build_cells_ref[ci];
                            let sc = cell_s_cnt[ci];
                            let range = cell_ranges_ref[c];
                            let ord_off = ord_off_ref[c];
                            let s_len_step = range.len.div_ceil(sc).max(1);
                            let s_lo = (s_idx * s_len_step).min(range.len);
                            let s_hi = ((s_idx + 1) * s_len_step).min(range.len);
                            let cell_idxs = if train_rows.is_some() {
                                &subset_ds_ref[ord_off + s_lo..ord_off + s_hi]
                            } else {
                                &active_indices[range.start + s_lo..range.start + s_hi]
                            };
                            let group = execution_groups[g_idx];
                            let span = exec_group_spans[g_idx];
                            match precision {
                                GradHessPrecision::F32 => {
                                    let gh = if root_contiguous {
                                        &row_gh_f32_ref[s_lo * k_outputs..s_hi * k_outputs]
                                    } else {
                                        &ord_gh_f32_ref[(ord_off + s_lo) * k_outputs
                                            ..(ord_off + s_hi) * k_outputs]
                                    };
                                    accum_vector_exec_group_raw(
                                        group,
                                        span,
                                        dataset,
                                        bundle_workspaces,
                                        cell_idxs,
                                        ds_contiguous.then_some(s_lo),
                                        ds_indices_sorted,
                                        gh,
                                        k_outputs,
                                        dst_b,
                                        dst_c,
                                    );
                                }
                                GradHessPrecision::F64 => {
                                    let gh = if root_contiguous {
                                        &row_gh_f64_ref[s_lo * k_outputs..s_hi * k_outputs]
                                    } else {
                                        &ord_gh_f64_ref[(ord_off + s_lo) * k_outputs
                                            ..(ord_off + s_hi) * k_outputs]
                                    };
                                    accum_vector_exec_group_raw(
                                        group,
                                        span,
                                        dataset,
                                        bundle_workspaces,
                                        cell_idxs,
                                        ds_contiguous.then_some(s_lo),
                                        ds_indices_sorted,
                                        gh,
                                        k_outputs,
                                        dst_b,
                                        dst_c,
                                    );
                                }
                            }
                        }
                    });
                }

                // Parallel wave 2: merge stripes `1..sc` in strict ascending order into slot `c`
                // AND finalize `most_freq_bin` across ALL `(cell, group)` pairs in ONE barrier!
                let (primary_bins, scratch_bins) =
                    curr_bins.split_at_mut(num_cells * cell_bin_stride);
                let (primary_counts, scratch_counts) =
                    curr_counts.split_at_mut(num_cells * cell_cnt_stride);
                let scratch_bins_ro: &[HistBin] = scratch_bins;
                let scratch_counts_ro: &[u32] = scratch_counts;

                type MergeUnit<'a> = (usize, usize, &'a mut [HistBin], &'a mut [u32]);
                let mut rest_pb: &mut [HistBin] = primary_bins;
                let mut rest_pc: &mut [u32] = primary_counts;
                let mut prev_c = 0usize;
                let mut ci_cur = 0usize;
                let mut g_cur = 0usize;
                let mut cell_pb: &mut [HistBin] = &mut [];
                let mut cell_pc: &mut [u32] = &mut [];
                let mut cell_pos = 0usize;

                while ci_cur < n_build_cells {
                    let mut merge_slots: [CacheLineAligned<Mutex<Option<MergeUnit<'_>>>>;
                        MAX_BUILD_WAVE_SLOTS] =
                        [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_BUILD_WAVE_SLOTS];
                    let mut m_len = 0usize;

                    while ci_cur < n_build_cells && m_len < MAX_BUILD_WAVE_SLOTS {
                        let c = self.build_cells[ci_cur];
                        if g_cur == 0 {
                            let skip_c = c - prev_c;
                            let (_, ab) = rest_pb.split_at_mut(skip_c * cell_bin_stride);
                            let (_, ac) = rest_pc.split_at_mut(skip_c * cell_cnt_stride);
                            let (cb, tb) = ab.split_at_mut(cell_bin_stride);
                            let (cc, tc) = ac.split_at_mut(cell_cnt_stride);
                            cell_pb = cb;
                            cell_pc = cc;
                            cell_pos = 0;
                            rest_pb = tb;
                            rest_pc = tc;
                            prev_c = c + 1;
                        }
                        while g_cur < n_active_groups && m_len < MAX_BUILD_WAVE_SLOTS {
                            let g_idx = active_exec_groups[g_cur] as usize;
                            let span = exec_group_spans[g_idx];
                            let skip_s = span.slot_start - cell_pos;
                            let (_, ab) = cell_pb.split_at_mut(skip_s * k_outputs);
                            let (_, ac) = cell_pc.split_at_mut(skip_s);
                            let (gb, tb) = ab.split_at_mut(span.slot_len * k_outputs);
                            let (gc, tc) = ac.split_at_mut(span.slot_len);
                            cell_pb = tb;
                            cell_pc = tc;
                            cell_pos = span.slot_start + span.slot_len;
                            *merge_slots[m_len]
                                .get_mut()
                                .unwrap_or_else(|e| e.into_inner()) = Some((ci_cur, g_idx, gb, gc));
                            m_len += 1;
                            g_cur += 1;
                        }
                        if g_cur >= n_active_groups {
                            g_cur = 0;
                            ci_cur += 1;
                        }
                    }

                    if m_len == 0 {
                        break;
                    }
                    let next_m = AtomicUsize::new(0);
                    let eff_t = pool.num_threads().min(m_len);
                    let build_cells_ref = self.build_cells.as_slice();
                    let cell_ranges_ref = self.cell_ranges.as_slice();
                    let cell_sums_ref = self.cell_sums.as_slice();
                    let ord_off_ref = self.build_cell_ordered_off.as_slice();
                    let row_gh_f32_ref = self.row_gh_f32.as_slice();
                    let ord_gh_f32_ref = self.ordered_gh_f32.as_slice();
                    let row_gh_f64_ref = self.row_gh_f64.as_slice();
                    let ord_gh_f64_ref = self.ordered_gh_f64.as_slice();
                    let subset_ds_ref: &[u32] = subset_ds_indices;

                    pool.broadcast_up_to(eff_t, |_tid, _| {
                        loop {
                            let u = next_m.fetch_add(1, Ordering::Relaxed);
                            if u >= m_len {
                                return;
                            }
                            let Some((ci, g_idx, dst_b, dst_c)) = merge_slots[u]
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .take()
                            else {
                                continue;
                            };
                            let c = build_cells_ref[ci];
                            let sc = cell_s_cnt[ci];
                            let sb = cell_scratch_base[ci];
                            let group = execution_groups[g_idx];
                            let span = exec_group_spans[g_idx];
                            for s_idx in 1..sc {
                                let rel_slot = (sb + (s_idx - 1)) - num_cells;
                                let src_b = &scratch_bins_ro[rel_slot * cell_bin_stride
                                    + span.slot_start * k_outputs
                                    ..rel_slot * cell_bin_stride
                                        + (span.slot_start + span.slot_len) * k_outputs];
                                let src_c = &scratch_counts_ro[rel_slot * cell_cnt_stride
                                    + span.slot_start
                                    ..rel_slot * cell_cnt_stride + span.slot_start + span.slot_len];
                                for b in 0..span.slot_len {
                                    let cnt = src_c[b];
                                    if cnt > 0 {
                                        dst_c[b] += cnt;
                                        let bo = b * k_outputs;
                                        for k in 0..k_outputs {
                                            dst_b[bo + k].add_assign(src_b[bo + k]);
                                        }
                                    }
                                }
                            }
                            let range = cell_ranges_ref[c];
                            let ord_off = ord_off_ref[c];
                            let cell_idxs = if train_rows.is_some() {
                                &subset_ds_ref[ord_off..ord_off + range.len]
                            } else {
                                &active_indices[range.as_range()]
                            };
                            let c_sums = &cell_sums_ref[c * k_outputs..(c + 1) * k_outputs];
                            match precision {
                                GradHessPrecision::F32 => {
                                    let gh = if root_contiguous {
                                        &row_gh_f32_ref[..range.len * k_outputs]
                                    } else {
                                        &ord_gh_f32_ref
                                            [ord_off * k_outputs..(ord_off + range.len) * k_outputs]
                                    };
                                    finalize_vector_exec_group_mfb(
                                        group,
                                        span,
                                        dataset,
                                        layout,
                                        bundle_workspaces,
                                        cell_idxs,
                                        ds_contiguous.then_some(0),
                                        ds_indices_sorted,
                                        gh,
                                        k_outputs,
                                        c_sums,
                                        dst_b,
                                        dst_c,
                                    );
                                }
                                GradHessPrecision::F64 => {
                                    let gh = if root_contiguous {
                                        &row_gh_f64_ref[..range.len * k_outputs]
                                    } else {
                                        &ord_gh_f64_ref
                                            [ord_off * k_outputs..(ord_off + range.len) * k_outputs]
                                    };
                                    finalize_vector_exec_group_mfb(
                                        group,
                                        span,
                                        dataset,
                                        layout,
                                        bundle_workspaces,
                                        cell_idxs,
                                        ds_contiguous.then_some(0),
                                        ds_indices_sorted,
                                        gh,
                                        k_outputs,
                                        c_sums,
                                        dst_b,
                                        dst_c,
                                    );
                                }
                            }
                        }
                    });
                }
            }
        } else if determinism.deterministic && det_stripe_eligible {
            // Fixed-block deterministic stripe parallelization per `(cell, group)` (`0`-ULP `1T == NT`)
            // for BOTH `Single` and `Bundle` groups when `free_slots < n_build_cells`.
            // Under `nondet`, this branch is bypassed so execution falls through to parallel Branch 3.
            let bs = determinism.deterministic_row_block_size.max(32);
            let stripe_len = bs.saturating_mul(16).max(bs);
            let wave_width = pool.num_threads().min(self.thread_scratch.len()).max(1);

            for &c in &self.build_cells {
                let range = self.cell_ranges[c];
                let ord_off = self.build_cell_ordered_off[c];
                let cell_idxs = if train_rows.is_some() {
                    &subset_ds_indices[ord_off..ord_off + range.len]
                } else {
                    &active_indices[range.as_range()]
                };
                let c_sums = &self.cell_sums[c * k_outputs..(c + 1) * k_outputs];
                let num_stripes = range.len.div_ceil(stripe_len);

                for &g_u32 in active_exec_groups {
                    let g_idx = g_u32 as usize;
                    let group = execution_groups[g_idx];
                    let span = exec_group_spans[g_idx];
                    let dst_bins = &mut curr_bins[c * cell_bin_stride + span.slot_start * k_outputs
                        ..c * cell_bin_stride + (span.slot_start + span.slot_len) * k_outputs];
                    let dst_counts = &mut curr_counts[c * cell_cnt_stride + span.slot_start
                        ..c * cell_cnt_stride + span.slot_start + span.slot_len];

                    if num_stripes <= 1 {
                        // Single stripe: build sequentially in one shot.
                        match precision {
                            GradHessPrecision::F32 => {
                                let gh = if root_contiguous {
                                    &self.row_gh_f32.as_slice()[..range.len * k_outputs]
                                } else {
                                    &self.ordered_gh_f32.as_slice()
                                        [ord_off * k_outputs..(ord_off + range.len) * k_outputs]
                                };
                                if k_outputs == 1 {
                                    build_scalar_exec_group_f32(
                                        group,
                                        span,
                                        dataset,
                                        layout,
                                        bundle_workspaces,
                                        cell_idxs,
                                        ds_contiguous.then_some(0),
                                        ds_indices_sorted,
                                        gh,
                                        c_sums[0],
                                        dst_bins,
                                        dst_counts,
                                    );
                                } else {
                                    build_vector_exec_group(
                                        group,
                                        span,
                                        dataset,
                                        layout,
                                        bundle_workspaces,
                                        cell_idxs,
                                        ds_contiguous.then_some(0),
                                        ds_indices_sorted,
                                        gh,
                                        k_outputs,
                                        c_sums,
                                        dst_bins,
                                        dst_counts,
                                    );
                                }
                            }
                            GradHessPrecision::F64 => {
                                let gh = if root_contiguous {
                                    &self.row_gh_f64.as_slice()[..range.len * k_outputs]
                                } else {
                                    &self.ordered_gh_f64.as_slice()
                                        [ord_off * k_outputs..(ord_off + range.len) * k_outputs]
                                };
                                if k_outputs == 1 {
                                    build_scalar_exec_group_f64(
                                        group,
                                        span,
                                        dataset,
                                        layout,
                                        bundle_workspaces,
                                        cell_idxs,
                                        ds_contiguous.then_some(0),
                                        ds_indices_sorted,
                                        gh,
                                        c_sums[0],
                                        dst_bins,
                                        dst_counts,
                                    );
                                } else {
                                    build_vector_exec_group(
                                        group,
                                        span,
                                        dataset,
                                        layout,
                                        bundle_workspaces,
                                        cell_idxs,
                                        ds_contiguous.then_some(0),
                                        ds_indices_sorted,
                                        gh,
                                        k_outputs,
                                        c_sums,
                                        dst_bins,
                                        dst_counts,
                                    );
                                }
                            }
                        }
                        continue;
                    }

                    // Multi-stripe deterministic parallel build for BOTH `Single` and `Bundle`
                    // (`num_stripes >= 2`): accumulate raw stripes into per-thread scratch,
                    // merge in strict ascending stripe order, and finalize `most_freq_bin` once.
                    let active_bins = match group {
                        ExecutionGroup::Single { feature } => {
                            usize::from(dataset.column_metas()[feature as usize].num_bins)
                        }
                        ExecutionGroup::Bundle { .. } => span.slot_len,
                    };
                    dst_bins[..active_bins * k_outputs].fill(HistBin::zero());
                    dst_counts[..active_bins].fill(0);

                    let mut wave_start = 0usize;
                    while wave_start < num_stripes {
                        let wave_len = (num_stripes - wave_start).min(wave_width);
                        let row_gh_f32_ref = self.row_gh_f32.as_slice();
                        let ord_gh_f32_ref = self.ordered_gh_f32.as_slice();
                        let row_gh_f64_ref = self.row_gh_f64.as_slice();
                        let ord_gh_f64_ref = self.ordered_gh_f64.as_slice();
                        let thread_scratch_ref = self.thread_scratch.as_slice();

                        pool.broadcast_up_to(wave_len, |tid, _| {
                            if tid >= wave_len {
                                return;
                            }
                            let s_idx = wave_start + tid;
                            let s_lo = s_idx * stripe_len;
                            let s_hi = (s_lo + stripe_len).min(range.len);
                            let s_idxs = &cell_idxs[s_lo..s_hi];
                            let mut ts = thread_scratch_ref[tid]
                                .lock()
                                .unwrap_or_else(|e| e.into_inner());
                            let ObliviousSplitThreadScratch {
                                stripe_bins,
                                stripe_counts,
                                ..
                            } = &mut *ts;
                            let sb = &mut stripe_bins.as_mut_slice()[..active_bins * k_outputs];
                            let sc = &mut stripe_counts.as_mut_slice()[..active_bins];
                            match precision {
                                GradHessPrecision::F32 => {
                                    let gh = if root_contiguous {
                                        &row_gh_f32_ref[s_lo * k_outputs..s_hi * k_outputs]
                                    } else {
                                        &ord_gh_f32_ref[(ord_off + s_lo) * k_outputs
                                            ..(ord_off + s_hi) * k_outputs]
                                    };
                                    accum_vector_exec_group_raw(
                                        group,
                                        span,
                                        dataset,
                                        bundle_workspaces,
                                        s_idxs,
                                        ds_contiguous.then_some(s_lo),
                                        ds_indices_sorted,
                                        gh,
                                        k_outputs,
                                        sb,
                                        sc,
                                    );
                                }
                                GradHessPrecision::F64 => {
                                    let gh = if root_contiguous {
                                        &row_gh_f64_ref[s_lo * k_outputs..s_hi * k_outputs]
                                    } else {
                                        &ord_gh_f64_ref[(ord_off + s_lo) * k_outputs
                                            ..(ord_off + s_hi) * k_outputs]
                                    };
                                    accum_vector_exec_group_raw(
                                        group,
                                        span,
                                        dataset,
                                        bundle_workspaces,
                                        s_idxs,
                                        ds_contiguous.then_some(s_lo),
                                        ds_indices_sorted,
                                        gh,
                                        k_outputs,
                                        sb,
                                        sc,
                                    );
                                }
                            }
                        });

                        // Merge stripes in strict ascending order (`0..wave_len`).
                        for slot in self.thread_scratch.iter().take(wave_len) {
                            let ts = slot.lock().unwrap_or_else(|e| e.into_inner());
                            let sb = &ts.stripe_bins.as_slice()[..active_bins * k_outputs];
                            let sc = &ts.stripe_counts.as_slice()[..active_bins];
                            for b in 0..active_bins {
                                if sc[b] > 0 {
                                    dst_counts[b] += sc[b];
                                    let off = b * k_outputs;
                                    for k in 0..k_outputs {
                                        dst_bins[off + k].add_assign(sb[off + k]);
                                    }
                                }
                            }
                        }
                        wave_start += wave_len;
                    }

                    // Finalize `most_freq_bin` once on merged raw bins (`0`-ULP identical to `1T`).
                    match precision {
                        GradHessPrecision::F32 => {
                            let gh = if root_contiguous {
                                &self.row_gh_f32.as_slice()[..range.len * k_outputs]
                            } else {
                                &self.ordered_gh_f32.as_slice()
                                    [ord_off * k_outputs..(ord_off + range.len) * k_outputs]
                            };
                            finalize_vector_exec_group_mfb(
                                group,
                                span,
                                dataset,
                                layout,
                                bundle_workspaces,
                                cell_idxs,
                                ds_contiguous.then_some(0),
                                ds_indices_sorted,
                                gh,
                                k_outputs,
                                c_sums,
                                dst_bins,
                                dst_counts,
                            );
                        }
                        GradHessPrecision::F64 => {
                            let gh = if root_contiguous {
                                &self.row_gh_f64.as_slice()[..range.len * k_outputs]
                            } else {
                                &self.ordered_gh_f64.as_slice()
                                    [ord_off * k_outputs..(ord_off + range.len) * k_outputs]
                            };
                            finalize_vector_exec_group_mfb(
                                group,
                                span,
                                dataset,
                                layout,
                                bundle_workspaces,
                                cell_idxs,
                                ds_contiguous.then_some(0),
                                ds_indices_sorted,
                                gh,
                                k_outputs,
                                c_sums,
                                dst_bins,
                                dst_counts,
                            );
                        }
                    }
                }
            }
        } else if total_units > 0 {
            // Standard column-cell parallel regime: each `(build_cell, active_exec_group)` is one
            // atomic unit (inherently `0`-ULP `1T == NT` with zero stripe merge overhead!).
            if pool.num_threads() <= 1 || total_units == 1 {
                for &c in &self.build_cells {
                    let range = self.cell_ranges[c];
                    let ord_off = self.build_cell_ordered_off[c];
                    let cell_idxs = if train_rows.is_some() {
                        &subset_ds_indices[ord_off..ord_off + range.len]
                    } else {
                        &active_indices[range.as_range()]
                    };
                    let c_sums = &self.cell_sums[c * k_outputs..(c + 1) * k_outputs];
                    for &g_u32 in active_exec_groups {
                        let g_idx = g_u32 as usize;
                        let group = execution_groups[g_idx];
                        let span = exec_group_spans[g_idx];
                        let dst_bins = &mut curr_bins[c * cell_bin_stride
                            + span.slot_start * k_outputs
                            ..c * cell_bin_stride + (span.slot_start + span.slot_len) * k_outputs];
                        let dst_counts = &mut curr_counts[c * cell_cnt_stride + span.slot_start
                            ..c * cell_cnt_stride + span.slot_start + span.slot_len];
                        match precision {
                            GradHessPrecision::F32 => {
                                let gh = if root_contiguous {
                                    &self.row_gh_f32.as_slice()[..range.len * k_outputs]
                                } else {
                                    &self.ordered_gh_f32.as_slice()
                                        [ord_off * k_outputs..(ord_off + range.len) * k_outputs]
                                };
                                if k_outputs == 1 {
                                    build_scalar_exec_group_f32(
                                        group,
                                        span,
                                        dataset,
                                        layout,
                                        bundle_workspaces,
                                        cell_idxs,
                                        ds_contiguous.then_some(0),
                                        ds_indices_sorted,
                                        gh,
                                        c_sums[0],
                                        dst_bins,
                                        dst_counts,
                                    );
                                } else {
                                    build_vector_exec_group(
                                        group,
                                        span,
                                        dataset,
                                        layout,
                                        bundle_workspaces,
                                        cell_idxs,
                                        ds_contiguous.then_some(0),
                                        ds_indices_sorted,
                                        gh,
                                        k_outputs,
                                        c_sums,
                                        dst_bins,
                                        dst_counts,
                                    );
                                }
                            }
                            GradHessPrecision::F64 => {
                                let gh = if root_contiguous {
                                    &self.row_gh_f64.as_slice()[..range.len * k_outputs]
                                } else {
                                    &self.ordered_gh_f64.as_slice()
                                        [ord_off * k_outputs..(ord_off + range.len) * k_outputs]
                                };
                                if k_outputs == 1 {
                                    build_scalar_exec_group_f64(
                                        group,
                                        span,
                                        dataset,
                                        layout,
                                        bundle_workspaces,
                                        cell_idxs,
                                        ds_contiguous.then_some(0),
                                        ds_indices_sorted,
                                        gh,
                                        c_sums[0],
                                        dst_bins,
                                        dst_counts,
                                    );
                                } else {
                                    build_vector_exec_group(
                                        group,
                                        span,
                                        dataset,
                                        layout,
                                        bundle_workspaces,
                                        cell_idxs,
                                        ds_contiguous.then_some(0),
                                        ds_indices_sorted,
                                        gh,
                                        k_outputs,
                                        c_sums,
                                        dst_bins,
                                        dst_counts,
                                    );
                                }
                            }
                        }
                    }
                }
            } else {
                // Parallel wave over disjoint `(cell, exec_group)` slices using zero-alloc stack
                // slots (`MAX_BUILD_WAVE_SLOTS = 256` per wave) with LPT scheduling by descending
                // estimated work (`range.len * group_cost`) for `#![forbid(unsafe_code)]` soundness.
                type BuildUnit<'a> = (usize, usize, &'a mut [HistBin], &'a mut [u32]);
                let mut rest_bins = &mut curr_bins[..num_cells * cell_bin_stride];
                let mut rest_counts = &mut curr_counts[..num_cells * cell_cnt_stride];
                let mut prev_cell = 0usize;

                // Collect disjoint `(cell, group)` slices wave by wave in ascending `(cell, slot)` order.
                let mut cell_cursor = 0usize;
                let mut grp_cursor = 0usize;
                let mut within_cell_bins: &mut [HistBin] = &mut [];
                let mut within_cell_counts: &mut [u32] = &mut [];
                let mut within_cell_slot_pos = 0usize;

                while cell_cursor < n_build_cells {
                    let mut wave_slots: [CacheLineAligned<Mutex<Option<BuildUnit<'_>>>>;
                        MAX_BUILD_WAVE_SLOTS] =
                        [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_BUILD_WAVE_SLOTS];
                    let mut weights = [0u64; MAX_BUILD_WAVE_SLOTS];
                    let mut order = [0u16; MAX_BUILD_WAVE_SLOTS];
                    let mut wave_len = 0usize;

                    while cell_cursor < n_build_cells && wave_len < MAX_BUILD_WAVE_SLOTS {
                        let c = self.build_cells[cell_cursor];
                        if grp_cursor == 0 {
                            let skip_cells = c - prev_cell;
                            let (_, after_skip_b) =
                                rest_bins.split_at_mut(skip_cells * cell_bin_stride);
                            let (_, after_skip_c) =
                                rest_counts.split_at_mut(skip_cells * cell_cnt_stride);
                            let (cb, tb) = after_skip_b.split_at_mut(cell_bin_stride);
                            let (cc, tc) = after_skip_c.split_at_mut(cell_cnt_stride);
                            within_cell_bins = cb;
                            within_cell_counts = cc;
                            within_cell_slot_pos = 0;
                            rest_bins = tb;
                            rest_counts = tc;
                            prev_cell = c + 1;
                        }
                        let c_rows = self.cell_ranges[c].len;

                        while grp_cursor < n_active_groups && wave_len < MAX_BUILD_WAVE_SLOTS {
                            let g_idx = active_exec_groups[grp_cursor] as usize;
                            let span = exec_group_spans[g_idx];
                            let skip_s = span.slot_start - within_cell_slot_pos;
                            let (_, ab) = within_cell_bins.split_at_mut(skip_s * k_outputs);
                            let (_, ac) = within_cell_counts.split_at_mut(skip_s);
                            let (gb, tb) = ab.split_at_mut(span.slot_len * k_outputs);
                            let (gc, tc) = ac.split_at_mut(span.slot_len);
                            within_cell_bins = tb;
                            within_cell_counts = tc;
                            within_cell_slot_pos = span.slot_start + span.slot_len;

                            *wave_slots[wave_len]
                                .get_mut()
                                .unwrap_or_else(|e| e.into_inner()) = Some((c, g_idx, gb, gc));
                            weights[wave_len] = estimate_group_task_weight(
                                c_rows,
                                self.group_work_per_1k_rows[g_idx],
                                self.group_fixed_bins[g_idx],
                                k_outputs,
                            );
                            order[wave_len] = wave_len as u16;
                            wave_len += 1;
                            grp_cursor += 1;
                        }

                        if grp_cursor >= n_active_groups {
                            grp_cursor = 0;
                            cell_cursor += 1;
                        }
                    }

                    if wave_len == 0 {
                        break;
                    }
                    // LPT insertion sort (largest cells & bundles dispatched first).
                    for i in 1..wave_len {
                        let key = order[i];
                        let kw = weights[usize::from(key)];
                        let mut j = i;
                        while j > 0 && weights[usize::from(order[j - 1])] < kw {
                            order[j] = order[j - 1];
                            j -= 1;
                        }
                        order[j] = key;
                    }

                    let next_u = AtomicUsize::new(0);
                    let eff_t = pool.num_threads().min(wave_len);
                    let order_slice = &order[..wave_len];
                    let cell_ranges_ref = self.cell_ranges.as_slice();
                    let cell_sums_ref = self.cell_sums.as_slice();
                    let ord_off_ref = self.build_cell_ordered_off.as_slice();
                    let row_gh_f32_ref = self.row_gh_f32.as_slice();
                    let ord_gh_f32_ref = self.ordered_gh_f32.as_slice();
                    let row_gh_f64_ref = self.row_gh_f64.as_slice();
                    let ord_gh_f64_ref = self.ordered_gh_f64.as_slice();
                    let subset_ds_ref: &[u32] = subset_ds_indices;

                    pool.broadcast_up_to(eff_t, |_tid, _| {
                        loop {
                            let pos = next_u.fetch_add(1, Ordering::Relaxed);
                            if pos >= wave_len {
                                return;
                            }
                            let u = usize::from(order_slice[pos]);
                            let Some((c, g_idx, dst_bins, dst_counts)) = wave_slots[u]
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .take()
                            else {
                                continue;
                            };
                            let range = cell_ranges_ref[c];
                            let ord_off = ord_off_ref[c];
                            let cell_idxs = if train_rows.is_some() {
                                &subset_ds_ref[ord_off..ord_off + range.len]
                            } else {
                                &active_indices[range.as_range()]
                            };
                            let c_sums = &cell_sums_ref[c * k_outputs..(c + 1) * k_outputs];
                            let group = execution_groups[g_idx];
                            let span = exec_group_spans[g_idx];
                            match precision {
                                GradHessPrecision::F32 => {
                                    let gh = if root_contiguous {
                                        &row_gh_f32_ref[..range.len * k_outputs]
                                    } else {
                                        &ord_gh_f32_ref
                                            [ord_off * k_outputs..(ord_off + range.len) * k_outputs]
                                    };
                                    if k_outputs == 1 {
                                        build_scalar_exec_group_f32(
                                            group,
                                            span,
                                            dataset,
                                            layout,
                                            bundle_workspaces,
                                            cell_idxs,
                                            ds_contiguous.then_some(0),
                                            ds_indices_sorted,
                                            gh,
                                            c_sums[0],
                                            dst_bins,
                                            dst_counts,
                                        );
                                    } else {
                                        build_vector_exec_group(
                                            group,
                                            span,
                                            dataset,
                                            layout,
                                            bundle_workspaces,
                                            cell_idxs,
                                            ds_contiguous.then_some(0),
                                            ds_indices_sorted,
                                            gh,
                                            k_outputs,
                                            c_sums,
                                            dst_bins,
                                            dst_counts,
                                        );
                                    }
                                }
                                GradHessPrecision::F64 => {
                                    let gh = if root_contiguous {
                                        &row_gh_f64_ref[..range.len * k_outputs]
                                    } else {
                                        &ord_gh_f64_ref
                                            [ord_off * k_outputs..(ord_off + range.len) * k_outputs]
                                    };
                                    if k_outputs == 1 {
                                        build_scalar_exec_group_f64(
                                            group,
                                            span,
                                            dataset,
                                            layout,
                                            bundle_workspaces,
                                            cell_idxs,
                                            ds_contiguous.then_some(0),
                                            ds_indices_sorted,
                                            gh,
                                            c_sums[0],
                                            dst_bins,
                                            dst_counts,
                                        );
                                    } else {
                                        build_vector_exec_group(
                                            group,
                                            span,
                                            dataset,
                                            layout,
                                            bundle_workspaces,
                                            cell_idxs,
                                            ds_contiguous.then_some(0),
                                            ds_indices_sorted,
                                            gh,
                                            k_outputs,
                                            c_sums,
                                            dst_bins,
                                            dst_counts,
                                        );
                                    }
                                }
                            }
                        }
                    });
                }
            }
        }

        // Step B (`level >= 1`): Populate larger siblings via cancellation-guarded subtraction
        // (`prev[p] - curr[smaller]`) or verbatim parent copy when one sibling is empty.
        if level >= 1 {
            let num_parents = num_cells / 2;
            let layout_feats = layout.features();
            let sub_work = num_parents.saturating_mul(cell_bin_stride);
            let use_par_sub = pool.num_threads() > 1 && num_parents >= 2 && sub_work >= 4_096;

            if use_par_sub {
                let any_cancelled = AtomicBool::new(false);
                let mut rest_cb = &mut curr_bins[..num_cells * cell_bin_stride];
                let mut rest_cc = &mut curr_counts[..num_cells * cell_cnt_stride];
                let mut p_cursor = 0usize;

                while p_cursor < num_parents {
                    type ParentPairUnit<'a> = (usize, &'a mut [HistBin], &'a mut [u32]);
                    let mut slots: [CacheLineAligned<Mutex<Option<ParentPairUnit<'_>>>>;
                        MAX_OBLIVIOUS_SLOTS] =
                        [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_OBLIVIOUS_SLOTS];
                    let mut wave_len = 0usize;

                    while p_cursor < num_parents && wave_len < MAX_OBLIVIOUS_SLOTS {
                        let (pb_pair, tb) = rest_cb.split_at_mut(2 * cell_bin_stride);
                        let (pc_pair, tc) = rest_cc.split_at_mut(2 * cell_cnt_stride);
                        rest_cb = tb;
                        rest_cc = tc;
                        *slots[wave_len].get_mut().unwrap_or_else(|e| e.into_inner()) =
                            Some((p_cursor, pb_pair, pc_pair));
                        wave_len += 1;
                        p_cursor += 1;
                    }

                    let next_u = AtomicUsize::new(0);
                    let eff_t = pool.num_threads().min(wave_len);
                    let cell_ranges_ref = self.cell_ranges.as_slice();
                    let level_feats_ref = self.level_features.as_slice();
                    let col_metas = dataset.column_metas();
                    let sub_cancel_ref = self.sub_cancelled_parents.as_slice();

                    pool.broadcast_up_to(eff_t, |_tid, _| {
                        loop {
                            let u = next_u.fetch_add(1, Ordering::Relaxed);
                            if u >= wave_len {
                                return;
                            }
                            let Some((p, pair_b, pair_c)) =
                                slots[u].lock().unwrap_or_else(|e| e.into_inner()).take()
                            else {
                                continue;
                            };
                            let n_l = cell_ranges_ref[2 * p].len;
                            let n_r = cell_ranges_ref[2 * p + 1].len;
                            if n_l == 0 && n_r == 0 {
                                continue;
                            }
                            let parent_b =
                                &prev_bins[p * cell_bin_stride..(p + 1) * cell_bin_stride];
                            let parent_c =
                                &prev_counts[p * cell_cnt_stride..(p + 1) * cell_cnt_stride];
                            let (left_b, right_b) = pair_b.split_at_mut(cell_bin_stride);
                            let (left_c, right_c) = pair_c.split_at_mut(cell_cnt_stride);

                            if n_l == 0 || n_r == 0 {
                                if n_l > 0 {
                                    left_b.copy_from_slice(parent_b);
                                    left_c.copy_from_slice(parent_c);
                                } else {
                                    right_b.copy_from_slice(parent_b);
                                    right_c.copy_from_slice(parent_c);
                                }
                                continue;
                            }

                            let (smaller_b, larger_b, smaller_c, larger_c): (
                                &[HistBin],
                                &mut [HistBin],
                                &[u32],
                                &mut [u32],
                            ) = if n_l <= n_r {
                                (left_b, right_b, left_c, right_c)
                            } else {
                                (right_b, left_b, right_c, left_c)
                            };

                            let mut p_cancelled = false;
                            for &f in level_feats_ref {
                                let off = layout_feats[f].slot_offset;
                                let nb = usize::from(col_metas[f].num_bins);
                                if subtract_vector_feature_guarded(
                                    &parent_b[off * k_outputs..(off + nb) * k_outputs],
                                    &parent_c[off..off + nb],
                                    &smaller_b[off * k_outputs..(off + nb) * k_outputs],
                                    &smaller_c[off..off + nb],
                                    nb,
                                    k_outputs,
                                    &mut larger_b[off * k_outputs..(off + nb) * k_outputs],
                                    &mut larger_c[off..off + nb],
                                ) == SubtractionStatus::NeedsRecompute
                                {
                                    p_cancelled = true;
                                }
                            }
                            if p_cancelled {
                                sub_cancel_ref[p].store(true, Ordering::Relaxed);
                                any_cancelled.store(true, Ordering::Relaxed);
                            }
                        }
                    });
                }

                // Rare `<0.001%` fallback: recompute ONLY the cancelled `(p, f)` features.
                if any_cancelled.load(Ordering::Relaxed) {
                    for p in 0..num_parents {
                        if !self.sub_cancelled_parents[p].swap(false, Ordering::Relaxed) {
                            continue;
                        }
                        let left_c = 2 * p;
                        let right_c = 2 * p + 1;
                        let n_l = self.cell_ranges[left_c].len;
                        let n_r = self.cell_ranges[right_c].len;
                        let smaller = if n_l <= n_r { left_c } else { right_c };
                        let larger = smaller ^ 1;
                        let (smaller_b, larger_b) = if smaller < larger {
                            let (lo, hi) = curr_bins.split_at_mut(larger * cell_bin_stride);
                            (
                                &lo[smaller * cell_bin_stride..(smaller + 1) * cell_bin_stride],
                                &mut hi[..cell_bin_stride],
                            )
                        } else {
                            let (lo, hi) = curr_bins.split_at_mut(smaller * cell_bin_stride);
                            (
                                &hi[..cell_bin_stride],
                                &mut lo[larger * cell_bin_stride..(larger + 1) * cell_bin_stride],
                            )
                        };
                        let (smaller_c, larger_c) = if smaller < larger {
                            let (lo, hi) = curr_counts.split_at_mut(larger * cell_cnt_stride);
                            (
                                &lo[smaller * cell_cnt_stride..(smaller + 1) * cell_cnt_stride],
                                &mut hi[..cell_cnt_stride],
                            )
                        } else {
                            let (lo, hi) = curr_counts.split_at_mut(smaller * cell_cnt_stride);
                            (
                                &hi[..cell_cnt_stride],
                                &mut lo[larger * cell_cnt_stride..(larger + 1) * cell_cnt_stride],
                            )
                        };
                        let parent_b = &prev_bins[p * cell_bin_stride..(p + 1) * cell_bin_stride];
                        let parent_c = &prev_counts[p * cell_cnt_stride..(p + 1) * cell_cnt_stride];
                        let larger_range = self.cell_ranges[larger];
                        let larger_idxs = &active_indices[larger_range.as_range()];
                        let larger_sums =
                            &self.cell_sums[larger * k_outputs..(larger + 1) * k_outputs];
                        let mut gathered_larger_for_fallback = false;

                        for &f in &self.level_features {
                            let off = layout_feats[f].slot_offset;
                            let nb = usize::from(dataset.column_metas()[f].num_bins);
                            if subtract_vector_feature_guarded(
                                &parent_b[off * k_outputs..(off + nb) * k_outputs],
                                &parent_c[off..off + nb],
                                &smaller_b[off * k_outputs..(off + nb) * k_outputs],
                                &smaller_c[off..off + nb],
                                nb,
                                k_outputs,
                                &mut larger_b[off * k_outputs..(off + nb) * k_outputs],
                                &mut larger_c[off..off + nb],
                            ) == SubtractionStatus::NeedsRecompute
                            {
                                if !gathered_larger_for_fallback {
                                    if let Some(tr) = train_rows {
                                        for (slot, &local) in subset_ds_indices[..larger_range.len]
                                            .iter_mut()
                                            .zip(larger_idxs.iter())
                                        {
                                            *slot = tr[local as usize];
                                        }
                                    }
                                    match precision {
                                        GradHessPrecision::F32 => gather_vector_ordered_grads(
                                            self.row_gh_f32.as_slice(),
                                            larger_idxs,
                                            k_outputs,
                                            &mut self.ordered_gh_f32.as_mut_slice()
                                                [..larger_range.len * k_outputs],
                                            pool,
                                        ),
                                        GradHessPrecision::F64 => gather_vector_ordered_grads(
                                            self.row_gh_f64.as_slice(),
                                            larger_idxs,
                                            k_outputs,
                                            &mut self.ordered_gh_f64.as_mut_slice()
                                                [..larger_range.len * k_outputs],
                                            pool,
                                        ),
                                    }
                                    gathered_larger_for_fallback = true;
                                }
                                let meta = &dataset.column_metas()[f];
                                let col = &dataset.columns()[f];
                                let ds_larger = if train_rows.is_some() {
                                    &subset_ds_indices[..larger_range.len]
                                } else {
                                    larger_idxs
                                };
                                match precision {
                                    GradHessPrecision::F32 => build_vector_single_feature_direct(
                                        col,
                                        meta,
                                        ds_larger,
                                        None,
                                        ds_indices_sorted,
                                        &self.ordered_gh_f32.as_slice()
                                            [..larger_range.len * k_outputs],
                                        k_outputs,
                                        larger_sums,
                                        &mut larger_b[off * k_outputs..(off + nb) * k_outputs],
                                        &mut larger_c[off..off + nb],
                                    ),
                                    GradHessPrecision::F64 => build_vector_single_feature_direct(
                                        col,
                                        meta,
                                        ds_larger,
                                        None,
                                        ds_indices_sorted,
                                        &self.ordered_gh_f64.as_slice()
                                            [..larger_range.len * k_outputs],
                                        k_outputs,
                                        larger_sums,
                                        &mut larger_b[off * k_outputs..(off + nb) * k_outputs],
                                        &mut larger_c[off..off + nb],
                                    ),
                                }
                            }
                        }
                    }
                }
            } else {
                for p in 0..num_parents {
                    let left_c = 2 * p;
                    let right_c = 2 * p + 1;
                    let n_l = self.cell_ranges[left_c].len;
                    let n_r = self.cell_ranges[right_c].len;
                    if n_l == 0 && n_r == 0 {
                        continue;
                    }
                    if n_l == 0 || n_r == 0 {
                        let non_empty_c = if n_l > 0 { left_c } else { right_c };
                        let p_b = &prev_bins[p * cell_bin_stride..(p + 1) * cell_bin_stride];
                        let p_c = &prev_counts[p * cell_cnt_stride..(p + 1) * cell_cnt_stride];
                        curr_bins
                            [non_empty_c * cell_bin_stride..(non_empty_c + 1) * cell_bin_stride]
                            .copy_from_slice(p_b);
                        curr_counts
                            [non_empty_c * cell_cnt_stride..(non_empty_c + 1) * cell_cnt_stride]
                            .copy_from_slice(p_c);
                        continue;
                    }

                    let smaller = if n_l <= n_r { left_c } else { right_c };
                    let larger = smaller ^ 1;
                    let (smaller_b, larger_b) = if smaller < larger {
                        let (lo, hi) = curr_bins.split_at_mut(larger * cell_bin_stride);
                        (
                            &lo[smaller * cell_bin_stride..(smaller + 1) * cell_bin_stride],
                            &mut hi[..cell_bin_stride],
                        )
                    } else {
                        let (lo, hi) = curr_bins.split_at_mut(smaller * cell_bin_stride);
                        (
                            &hi[..cell_bin_stride],
                            &mut lo[larger * cell_bin_stride..(larger + 1) * cell_bin_stride],
                        )
                    };
                    let (smaller_c, larger_c) = if smaller < larger {
                        let (lo, hi) = curr_counts.split_at_mut(larger * cell_cnt_stride);
                        (
                            &lo[smaller * cell_cnt_stride..(smaller + 1) * cell_cnt_stride],
                            &mut hi[..cell_cnt_stride],
                        )
                    } else {
                        let (lo, hi) = curr_counts.split_at_mut(smaller * cell_cnt_stride);
                        (
                            &hi[..cell_cnt_stride],
                            &mut lo[larger * cell_cnt_stride..(larger + 1) * cell_cnt_stride],
                        )
                    };
                    let parent_b = &prev_bins[p * cell_bin_stride..(p + 1) * cell_bin_stride];
                    let parent_c = &prev_counts[p * cell_cnt_stride..(p + 1) * cell_cnt_stride];

                    let larger_range = self.cell_ranges[larger];
                    let larger_idxs = &active_indices[larger_range.as_range()];
                    let larger_sums = &self.cell_sums[larger * k_outputs..(larger + 1) * k_outputs];
                    let mut gathered_larger_for_fallback = false;

                    for &f in &self.level_features {
                        let fm = layout_feats[f];
                        let off = fm.slot_offset;
                        let nb = usize::from(dataset.column_metas()[f].num_bins);
                        let status = subtract_vector_feature_guarded(
                            &parent_b[off * k_outputs..(off + nb) * k_outputs],
                            &parent_c[off..off + nb],
                            &smaller_b[off * k_outputs..(off + nb) * k_outputs],
                            &smaller_c[off..off + nb],
                            nb,
                            k_outputs,
                            &mut larger_b[off * k_outputs..(off + nb) * k_outputs],
                            &mut larger_c[off..off + nb],
                        );
                        if status == SubtractionStatus::NeedsRecompute {
                            // Recompute ONLY `(f, larger)` directly from rows on `2^20` cancellation.
                            if !gathered_larger_for_fallback {
                                if let Some(tr) = train_rows {
                                    for (slot, &local) in subset_ds_indices[..larger_range.len]
                                        .iter_mut()
                                        .zip(larger_idxs.iter())
                                    {
                                        *slot = tr[local as usize];
                                    }
                                }
                                match precision {
                                    GradHessPrecision::F32 => gather_vector_ordered_grads(
                                        self.row_gh_f32.as_slice(),
                                        larger_idxs,
                                        k_outputs,
                                        &mut self.ordered_gh_f32.as_mut_slice()
                                            [..larger_range.len * k_outputs],
                                        pool,
                                    ),
                                    GradHessPrecision::F64 => gather_vector_ordered_grads(
                                        self.row_gh_f64.as_slice(),
                                        larger_idxs,
                                        k_outputs,
                                        &mut self.ordered_gh_f64.as_mut_slice()
                                            [..larger_range.len * k_outputs],
                                        pool,
                                    ),
                                }
                                gathered_larger_for_fallback = true;
                            }
                            let meta = &dataset.column_metas()[f];
                            let col = &dataset.columns()[f];
                            let ds_larger = if train_rows.is_some() {
                                &subset_ds_indices[..larger_range.len]
                            } else {
                                larger_idxs
                            };
                            match precision {
                                GradHessPrecision::F32 => build_vector_single_feature_direct(
                                    col,
                                    meta,
                                    ds_larger,
                                    None,
                                    ds_indices_sorted,
                                    &self.ordered_gh_f32.as_slice()[..larger_range.len * k_outputs],
                                    k_outputs,
                                    larger_sums,
                                    &mut larger_b[off * k_outputs..(off + nb) * k_outputs],
                                    &mut larger_c[off..off + nb],
                                ),
                                GradHessPrecision::F64 => build_vector_single_feature_direct(
                                    col,
                                    meta,
                                    ds_larger,
                                    None,
                                    ds_indices_sorted,
                                    &self.ordered_gh_f64.as_slice()[..larger_range.len * k_outputs],
                                    k_outputs,
                                    larger_sums,
                                    &mut larger_b[off * k_outputs..(off + nb) * k_outputs],
                                    &mut larger_c[off..off + nb],
                                ),
                            }
                        }
                    }
                }
            }
        }
    }

    /// Scans all eligible features in `self.level_features` over the cached level histograms
    /// (parallelized across features with strict total-order deterministic reduction).
    #[allow(clippy::too_many_arguments)]
    fn find_best_level_split_cached(
        &mut self,
        curr_in_a: bool,
        layout: &LeafHistLayout,
        dataset: &QuantizedDataset,
        growth: &TreeGrowthConfig,
        reg: &RegularizationConfig,
        cat_params: CategoricalSplitParams,
        monotone_constraints: &[i8],
        pool: &ThreadPool,
    ) -> Option<LevelSplitCandidate> {
        let cell_bins = if curr_in_a {
            self.level_bins_a.as_slice()
        } else {
            self.level_bins_b.as_slice()
        };
        let cell_counts = if curr_in_a {
            self.level_counts_a.as_slice()
        } else {
            self.level_counts_b.as_slice()
        };
        let cell_bin_stride = self.cell_bin_stride;
        let cell_cnt_stride = self.total_padded_bins;
        let k_outputs = self.k_outputs;
        let n_feats = self.level_features.len();
        let layout_feats = layout.features();
        let col_metas = dataset.column_metas();

        if pool.num_threads() <= 1 || n_feats < PARALLEL_LEVEL_SPLIT_MIN_FEATURES {
            let mut ts = self.thread_scratch[0]
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let mut best: Option<LevelSplitCandidate> = None;
            ts.best_cat_left_bins.clear();
            for &f in &self.level_features {
                let meta = &col_metas[f];
                let slot_off = layout_feats[f].slot_offset;
                let cand = match meta.kind {
                    FeatureKind::Numerical => {
                        let mono = monotone_constraints.get(f).copied().unwrap_or(0);
                        evaluate_oblivious_numerical_feature(
                            f,
                            meta,
                            slot_off,
                            cell_bins,
                            cell_counts,
                            cell_bin_stride,
                            cell_cnt_stride,
                            &self.non_empty_cells,
                            k_outputs,
                            &self.cell_ranges,
                            &self.cell_sums,
                            &self.cell_weights,
                            &self.cell_bounds,
                            growth,
                            reg,
                            mono,
                            &mut ts,
                        )
                    }
                    FeatureKind::Categorical { .. } => evaluate_oblivious_categorical_feature(
                        f,
                        meta,
                        slot_off,
                        cell_bins,
                        cell_counts,
                        cell_bin_stride,
                        cell_cnt_stride,
                        &self.non_empty_cells,
                        k_outputs,
                        &self.cell_ranges,
                        &self.cell_sums,
                        &self.cell_weights,
                        &self.cell_bounds,
                        growth,
                        reg,
                        cat_params,
                        &mut ts,
                    ),
                };
                if let Some(c) = cand
                    && best.as_ref().is_none_or(|b| c.is_better_than(b))
                {
                    best = Some(c);
                    if c.is_categorical {
                        let ObliviousSplitThreadScratch {
                            best_cat_left_bins,
                            cat_left_bins,
                            ..
                        } = &mut *ts;
                        best_cat_left_bins.clear();
                        best_cat_left_bins.extend_from_slice(cat_left_bins);
                    }
                }
            }
            if let Some(w) = best
                && w.is_categorical
            {
                self.winning_cat_left_bins.clear();
                self.winning_cat_left_bins
                    .extend_from_slice(&ts.best_cat_left_bins);
            }
            return best;
        }

        let eff_t = pool
            .num_threads()
            .min(n_feats)
            .min(self.thread_scratch.len())
            .min(MAX_OBLIVIOUS_SLOTS);
        let thread_best: [CacheLineAligned<Mutex<Option<LevelSplitCandidate>>>;
            MAX_OBLIVIOUS_SLOTS] =
            [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_OBLIVIOUS_SLOTS];
        let next_f = AtomicUsize::new(0);

        let level_features_ref = self.level_features.as_slice();
        let non_empty_ref = self.non_empty_cells.as_slice();
        let cell_ranges_ref = self.cell_ranges.as_slice();
        let cell_sums_ref = self.cell_sums.as_slice();
        let cell_weights_ref = self.cell_weights.as_slice();
        let cell_bounds_ref = self.cell_bounds.as_slice();
        let ts_ref = self.thread_scratch.as_slice();

        pool.broadcast_up_to(eff_t, |tid, _| {
            let mut ts = ts_ref[tid].lock().unwrap_or_else(|e| e.into_inner());
            let mut local_best: Option<LevelSplitCandidate> = None;
            ts.best_cat_left_bins.clear();
            loop {
                let idx = next_f.fetch_add(1, Ordering::Relaxed);
                if idx >= n_feats {
                    break;
                }
                let f = level_features_ref[idx];
                let meta = &col_metas[f];
                let slot_off = layout_feats[f].slot_offset;
                let cand = match meta.kind {
                    FeatureKind::Numerical => {
                        let mono = monotone_constraints.get(f).copied().unwrap_or(0);
                        evaluate_oblivious_numerical_feature(
                            f,
                            meta,
                            slot_off,
                            cell_bins,
                            cell_counts,
                            cell_bin_stride,
                            cell_cnt_stride,
                            non_empty_ref,
                            k_outputs,
                            cell_ranges_ref,
                            cell_sums_ref,
                            cell_weights_ref,
                            cell_bounds_ref,
                            growth,
                            reg,
                            mono,
                            &mut ts,
                        )
                    }
                    FeatureKind::Categorical { .. } => evaluate_oblivious_categorical_feature(
                        f,
                        meta,
                        slot_off,
                        cell_bins,
                        cell_counts,
                        cell_bin_stride,
                        cell_cnt_stride,
                        non_empty_ref,
                        k_outputs,
                        cell_ranges_ref,
                        cell_sums_ref,
                        cell_weights_ref,
                        cell_bounds_ref,
                        growth,
                        reg,
                        cat_params,
                        &mut ts,
                    ),
                };
                if let Some(c) = cand
                    && local_best.as_ref().is_none_or(|b| c.is_better_than(b))
                {
                    local_best = Some(c);
                    if c.is_categorical {
                        let ObliviousSplitThreadScratch {
                            best_cat_left_bins,
                            cat_left_bins,
                            ..
                        } = &mut *ts;
                        best_cat_left_bins.clear();
                        best_cat_left_bins.extend_from_slice(cat_left_bins);
                    }
                }
            }
            *thread_best[tid].lock().unwrap_or_else(|e| e.into_inner()) = local_best;
        });

        let mut global_best: Option<LevelSplitCandidate> = None;
        let mut winning_tid = 0usize;
        for (tid, slot) in thread_best.iter().take(eff_t).enumerate() {
            if let Some(c) = *slot.lock().unwrap_or_else(|e| e.into_inner())
                && global_best.as_ref().is_none_or(|b| c.is_better_than(b))
            {
                global_best = Some(c);
                winning_tid = tid;
            }
        }
        if let Some(w) = global_best
            && w.is_categorical
        {
            let ts = self.thread_scratch[winning_tid]
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            self.winning_cat_left_bins.clear();
            self.winning_cat_left_bins
                .extend_from_slice(&ts.best_cat_left_bins);
        }
        global_best
    }

    /// Deep anti-OOM streaming regime (`num_cells > pool_cells`): builds single-feature histograms
    /// across non-empty cells reusing `level_bins_a`/`level_counts_a` (zero allocation, zero OOM
    /// even at `D = 16`).
    #[allow(clippy::too_many_arguments)]
    fn find_best_level_split_streaming(
        &mut self,
        precision: GradHessPrecision,
        train_rows: Option<&[u32]>,
        train_rows_sorted: bool,
        subset_ds_indices: &mut [u32],
        dataset: &QuantizedDataset,
        growth: &TreeGrowthConfig,
        reg: &RegularizationConfig,
        cat_params: CategoricalSplitParams,
        monotone_constraints: &[i8],
        active_indices: &[u32],
        pool: &ThreadPool,
    ) -> Option<LevelSplitCandidate> {
        let k_outputs = self.k_outputs;
        let n_non_empty = self.non_empty_cells.len();
        if n_non_empty == 0 {
            return None;
        }
        let ds_indices_sorted = train_rows.is_none() || train_rows_sorted;

        // Gather ordered gradients once across all non-empty cells.
        let mut total_rows = 0usize;
        for &c in &self.non_empty_cells {
            self.build_cell_ordered_off[c] = total_rows;
            total_rows += self.cell_ranges[c].len;
        }
        for &c in &self.non_empty_cells {
            let range = self.cell_ranges[c];
            let off = self.build_cell_ordered_off[c];
            let idxs = &active_indices[range.as_range()];
            if let Some(tr) = train_rows {
                for (slot, &local) in subset_ds_indices[off..off + range.len]
                    .iter_mut()
                    .zip(idxs.iter())
                {
                    *slot = tr[local as usize];
                }
            }
            match precision {
                GradHessPrecision::F32 => gather_vector_ordered_grads(
                    self.row_gh_f32.as_slice(),
                    idxs,
                    k_outputs,
                    &mut self.ordered_gh_f32.as_mut_slice()
                        [off * k_outputs..(off + range.len) * k_outputs],
                    pool,
                ),
                GradHessPrecision::F64 => gather_vector_ordered_grads(
                    self.row_gh_f64.as_slice(),
                    idxs,
                    k_outputs,
                    &mut self.ordered_gh_f64.as_mut_slice()
                        [off * k_outputs..(off + range.len) * k_outputs],
                    pool,
                ),
            }
        }

        // Reuse `level_bins_a` / `level_counts_a` as compact `[compact_cell_idx * nb]` storage!
        // Since `level_counts_a.len() == pool_cells * total_padded_bins`, this fits `n_non_empty`
        // cells for a single feature whenever `n_non_empty * nb <= level_counts_a.len()`.
        let mut best: Option<LevelSplitCandidate> = None;
        let mut ts = self.thread_scratch[0]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        ts.best_cat_left_bins.clear();

        let cap_counts = self.level_counts_a.len();
        let cap_bins = self.level_bins_a.len();
        let col_metas = dataset.column_metas();
        let columns = dataset.columns();

        // Compact cell metadata for single-feature evaluation over `0..n_non_empty`.
        let compact_indices: Vec<usize> = (0..n_non_empty).collect();
        let mut compact_ranges = Vec::with_capacity(n_non_empty);
        let mut compact_sums = Vec::with_capacity(n_non_empty * k_outputs);
        let mut compact_weights = Vec::with_capacity(n_non_empty * k_outputs);
        let mut compact_bounds = Vec::with_capacity(n_non_empty * k_outputs);
        for &c in &self.non_empty_cells {
            compact_ranges.push(self.cell_ranges[c]);
            compact_sums.extend_from_slice(&self.cell_sums[c * k_outputs..(c + 1) * k_outputs]);
            compact_weights
                .extend_from_slice(&self.cell_weights[c * k_outputs..(c + 1) * k_outputs]);
            compact_bounds.extend_from_slice(&self.cell_bounds[c * k_outputs..(c + 1) * k_outputs]);
        }

        for &f in &self.level_features {
            let meta = &col_metas[f];
            if meta.is_trivial || meta.num_bins <= 1 {
                continue;
            }
            let nb = usize::from(meta.num_bins);
            let need_counts = n_non_empty.saturating_mul(nb);
            let need_bins = need_counts.saturating_mul(k_outputs);
            if need_counts > cap_counts || need_bins > cap_bins {
                continue;
            }
            let col = &columns[f];
            let f_bins = &mut self.level_bins_a.as_mut_slice()[..need_bins];
            let f_counts = &mut self.level_counts_a.as_mut_slice()[..need_counts];

            for (ci, &c) in self.non_empty_cells.iter().enumerate() {
                let range = self.cell_ranges[c];
                let ord_off = self.build_cell_ordered_off[c];
                let idxs = if train_rows.is_some() {
                    &subset_ds_indices[ord_off..ord_off + range.len]
                } else {
                    &active_indices[range.as_range()]
                };
                let c_sums = &self.cell_sums[c * k_outputs..(c + 1) * k_outputs];
                let dst_b = &mut f_bins[ci * nb * k_outputs..(ci + 1) * nb * k_outputs];
                let dst_c = &mut f_counts[ci * nb..(ci + 1) * nb];
                match precision {
                    GradHessPrecision::F32 => build_vector_single_feature_direct(
                        col,
                        meta,
                        idxs,
                        None,
                        ds_indices_sorted,
                        &self.ordered_gh_f32.as_slice()
                            [ord_off * k_outputs..(ord_off + range.len) * k_outputs],
                        k_outputs,
                        c_sums,
                        dst_b,
                        dst_c,
                    ),
                    GradHessPrecision::F64 => build_vector_single_feature_direct(
                        col,
                        meta,
                        idxs,
                        None,
                        ds_indices_sorted,
                        &self.ordered_gh_f64.as_slice()
                            [ord_off * k_outputs..(ord_off + range.len) * k_outputs],
                        k_outputs,
                        c_sums,
                        dst_b,
                        dst_c,
                    ),
                }
            }

            let cand = match meta.kind {
                FeatureKind::Numerical => {
                    let mono = monotone_constraints.get(f).copied().unwrap_or(0);
                    evaluate_oblivious_numerical_feature(
                        f,
                        meta,
                        0,
                        f_bins,
                        f_counts,
                        nb * k_outputs,
                        nb,
                        &compact_indices,
                        k_outputs,
                        &compact_ranges,
                        &compact_sums,
                        &compact_weights,
                        &compact_bounds,
                        growth,
                        reg,
                        mono,
                        &mut ts,
                    )
                }
                FeatureKind::Categorical { .. } => evaluate_oblivious_categorical_feature(
                    f,
                    meta,
                    0,
                    f_bins,
                    f_counts,
                    nb * k_outputs,
                    nb,
                    &compact_indices,
                    k_outputs,
                    &compact_ranges,
                    &compact_sums,
                    &compact_weights,
                    &compact_bounds,
                    growth,
                    reg,
                    cat_params,
                    &mut ts,
                ),
            };
            if let Some(c) = cand
                && best.as_ref().is_none_or(|b| c.is_better_than(b))
            {
                best = Some(c);
                if c.is_categorical {
                    let ObliviousSplitThreadScratch {
                        best_cat_left_bins,
                        cat_left_bins,
                        ..
                    } = &mut *ts;
                    best_cat_left_bins.clear();
                    best_cat_left_bins.extend_from_slice(cat_left_bins);
                }
            }
        }

        if let Some(w) = best
            && w.is_categorical
        {
            self.winning_cat_left_bins.clear();
            self.winning_cat_left_bins
                .extend_from_slice(&ts.best_cat_left_bins);
        }
        best
    }

    /// Order-preserving level partition across all `num_cells` cells into MSB-first children
    /// `next_cell_ranges[2*c]` (Left) and `next_cell_ranges[2*c + 1]` (Right).
    #[allow(clippy::too_many_arguments)]
    fn partition_level_cells(
        &mut self,
        num_cells: usize,
        bag_rows: usize,
        feature: usize,
        is_categorical: bool,
        threshold_bin: u16,
        q_words: usize,
        missing_bin: Option<u16>,
        default_left: bool,
        train_rows: Option<&[u32]>,
        dataset: &QuantizedDataset,
        determinism: &DeterminismConfig,
        indices: &mut DoubleIndexBuf,
        partitioner: &mut DataPartition,
        pool: &ThreadPool,
    ) -> Result<()> {
        let decision = if is_categorical {
            SplitDecision {
                kind: SplitKind::CategoricalBitset {
                    left_bitset: &self.winning_quant_bitset[..q_words],
                },
                missing_bin,
                default_left,
            }
        } else {
            SplitDecision {
                kind: SplitKind::Numerical {
                    threshold: threshold_bin,
                },
                missing_bin,
                default_left,
            }
        };
        let mut order_preserving_det = *determinism;
        order_preserving_det.deterministic = true;

        // Keep the fast `num_cells == 1` path (full-width parallel via `DataPartition::split_feature`)
        // as well as single-threaded or small-bag levels unchanged.
        if num_cells <= 1 || pool.num_threads() <= 1 || bag_rows < PARALLEL_CELL_PART_MIN_ROWS {
            for c in 0..num_cells {
                let r = self.cell_ranges[c];
                if r.len == 0 {
                    self.next_cell_ranges[2 * c] = NodeRange::new(r.start, 0);
                    self.next_cell_ranges[2 * c + 1] = NodeRange::new(r.start, 0);
                } else if let Some(tr) = train_rows {
                    let (lr, rr) = crate::builder::split_feature_subset(
                        indices, r, dataset, tr, feature, decision,
                    )?;
                    self.next_cell_ranges[2 * c] = lr;
                    self.next_cell_ranges[2 * c + 1] = rr;
                } else {
                    let (lr, rr) = partitioner.split_feature(
                        indices,
                        r,
                        dataset,
                        FeatureSplit::new(feature, decision),
                        &order_preserving_det,
                        pool,
                    )?;
                    self.next_cell_ranges[2 * c] = lr;
                    self.next_cell_ranges[2 * c + 1] = rr;
                }
            }
            return Ok(());
        }

        // 100% safe, zero-alloc, order-preserving 2-pass sub-striped multi-cell partition
        // (`#![forbid(unsafe_code)]`, `0`-ULP `1T == NT`). Saturates all `1..N` threads across
        // `num_cells >= 2` and skewed cells while preserving exact ascending row order.
        let col = dataset.partition_column(feature)?;
        let num_bins = col.num_bins();
        decision.validate(num_bins)?;

        // Precompute dense `u8` LUT (`[u8; 256]`) for fast O(1) decision evaluation when `nb <= 256`.
        let mut u8_lut = [0u8; 256];
        let use_u8_lut = num_bins <= 256;
        if use_u8_lut {
            for (b, slot) in u8_lut.iter_mut().enumerate().take(usize::from(num_bins)) {
                *slot = u8::from(decision.eval_bin(b as u16));
            }
        }

        let non_empty_count = self
            .cell_ranges
            .iter()
            .take(num_cells)
            .filter(|r| r.len > 0)
            .count();
        if non_empty_count == 0 {
            for c in 0..num_cells {
                let r = self.cell_ranges[c];
                self.next_cell_ranges[2 * c] = NodeRange::new(r.start, 0);
                self.next_cell_ranges[2 * c + 1] = NodeRange::new(r.start, 0);
            }
            return Ok(());
        }

        // Target sub-stripe grain: `bag_rows / (4 * T)` floored at `PARALLEL_CELL_PART_MIN_ROWS`,
        // widened when needed so all non-empty cells and their sub-stripes fit in ONE wave
        // (`<= MAX_BUILD_WAVE_SLOTS = 256`) whenever `non_empty_count < MAX_BUILD_WAVE_SLOTS`.
        let mut stripe_grain =
            (bag_rows / (4 * pool.num_threads())).max(PARALLEL_CELL_PART_MIN_ROWS);
        if non_empty_count < MAX_BUILD_WAVE_SLOTS {
            let budget = MAX_BUILD_WAVE_SLOTS - non_empty_count;
            let min_grain_one_wave = bag_rows.div_ceil(budget).max(1);
            if stripe_grain < min_grain_one_wave {
                stripe_grain = min_grain_one_wave;
            }
        } else {
            stripe_grain = usize::MAX;
        }

        let (active_all, scratch_all) = indices.both_mut();
        let mut rest_active = &mut active_all[..bag_rows];
        let mut rest_scratch = &mut scratch_all[..bag_rows];
        let raw_col = &dataset.columns()[feature];
        let mut cursor = 0usize;

        while cursor < num_cells {
            let mut wave_cell_ids = [0usize; MAX_BUILD_WAVE_SLOTS];
            let mut wave_cell_stripe_start = [0u16; MAX_BUILD_WAVE_SLOTS];
            let mut wave_cell_stripe_cnt = [0u16; MAX_BUILD_WAVE_SLOTS];
            let mut stripe_lens = [0usize; MAX_BUILD_WAVE_SLOTS];
            let mut order = [0u16; MAX_BUILD_WAVE_SLOTS];
            let mut n_wave_cells = 0usize;
            let mut n_stripes = 0usize;
            let mut wave_rows = 0usize;

            while cursor < num_cells {
                let c = cursor;
                let r = self.cell_ranges[c];
                if r.len == 0 {
                    self.next_cell_ranges[2 * c] = NodeRange::new(r.start, 0);
                    self.next_cell_ranges[2 * c + 1] = NodeRange::new(r.start, 0);
                    cursor += 1;
                    continue;
                }
                let s_cnt = r.len.div_ceil(stripe_grain).max(1);
                if n_stripes + s_cnt > MAX_BUILD_WAVE_SLOTS {
                    break;
                }
                wave_cell_ids[n_wave_cells] = c;
                wave_cell_stripe_start[n_wave_cells] = n_stripes as u16;
                wave_cell_stripe_cnt[n_wave_cells] = s_cnt as u16;
                n_wave_cells += 1;
                wave_rows += r.len;

                let step = r.len.div_ceil(s_cnt).max(1);
                let mut rem = r.len;
                for _ in 0..s_cnt {
                    let sub_len = rem.min(step);
                    stripe_lens[n_stripes] = sub_len;
                    order[n_stripes] = n_stripes as u16;
                    n_stripes += 1;
                    rem -= sub_len;
                }
                cursor += 1;
            }

            if n_stripes == 0 {
                break;
            }

            let (wave_active, tail_active) = rest_active.split_at_mut(wave_rows);
            let (wave_scratch, tail_scratch) = rest_scratch.split_at_mut(wave_rows);
            rest_active = tail_active;
            rest_scratch = tail_scratch;

            // LPT insertion sort by descending sub-stripe length so largest slices start first.
            for i in 1..n_stripes {
                let key = order[i];
                let kl = stripe_lens[usize::from(key)];
                let mut j = i;
                while j > 0 && stripe_lens[usize::from(order[j - 1])] < kl {
                    order[j] = order[j - 1];
                    j -= 1;
                }
                order[j] = key;
            }

            let eff_t = pool.num_threads().min(n_stripes);
            let order_slice = &order[..n_stripes];
            let mut stripe_left_cnt = [0usize; MAX_BUILD_WAVE_SLOTS];

            if n_stripes == n_wave_cells {
                // Fast 1-barrier path when every non-empty cell fits in 1 stripe (`S_c == 1`).
                type SingleCellSlot<'a> =
                    CacheLineAligned<Mutex<Option<(&'a mut [u32], &'a mut [u32])>>>;
                let mut slots: [SingleCellSlot<'_>; MAX_BUILD_WAVE_SLOTS] =
                    [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_BUILD_WAVE_SLOTS];
                let mut cur_act: &mut [u32] = wave_active;
                let mut cur_scr: &mut [u32] = wave_scratch;
                for u in 0..n_stripes {
                    let len = stripe_lens[u];
                    let (ha, ta) = cur_act.split_at_mut(len);
                    let (hs, ts) = cur_scr.split_at_mut(len);
                    cur_act = ta;
                    cur_scr = ts;
                    *slots[u].get_mut().unwrap_or_else(|e| e.into_inner()) = Some((ha, hs));
                }

                let out_left_cnt: [CacheLineAligned<AtomicUsize>; MAX_BUILD_WAVE_SLOTS] =
                    [const { CacheLineAligned::new(AtomicUsize::new(0)) }; MAX_BUILD_WAVE_SLOTS];
                let next_u = AtomicUsize::new(0);
                pool.broadcast_up_to(eff_t, |_tid, _| {
                    loop {
                        let pos = next_u.fetch_add(1, Ordering::Relaxed);
                        if pos >= n_stripes {
                            return;
                        }
                        let u = usize::from(order_slice[pos]);
                        let Some((act, scr)) =
                            slots[u].lock().unwrap_or_else(|e| e.into_inner()).take()
                        else {
                            continue;
                        };
                        let l_pos = partition_slice_into_scratch(
                            act, scr, raw_col, feature, train_rows, dataset, &decision, use_u8_lut,
                            &u8_lut,
                        );
                        act.copy_from_slice(scr);
                        out_left_cnt[u].store(l_pos, Ordering::Relaxed);
                    }
                });

                for wc in 0..n_wave_cells {
                    let c = wave_cell_ids[wc];
                    let r = self.cell_ranges[c];
                    let nl = out_left_cnt[wc].load(Ordering::Relaxed);
                    self.next_cell_ranges[2 * c] = NodeRange::new(r.start, nl);
                    self.next_cell_ranges[2 * c + 1] = NodeRange::new(r.start + nl, r.len - nl);
                }
            } else {
                // 2-pass sub-striped path:
                // Pass 1 (1 barrier, LPT-ordered): partition each sub-stripe into `wave_scratch`
                // with ascending left rows in `0..l_cnt` and ascending right rows in `l_cnt..sub_len`.
                {
                    type Pass1Slot<'a> =
                        CacheLineAligned<Mutex<Option<(&'a [u32], &'a mut [u32])>>>;
                    let mut pass1_slots: [Pass1Slot<'_>; MAX_BUILD_WAVE_SLOTS] =
                        [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_BUILD_WAVE_SLOTS];
                    let wave_active_ro: &[u32] = &*wave_active;
                    let mut cur_scr: &mut [u32] = wave_scratch;
                    let mut off = 0usize;
                    for u in 0..n_stripes {
                        let sub_len = stripe_lens[u];
                        let sub_act = &wave_active_ro[off..off + sub_len];
                        let (sub_scr, tail_scr) = cur_scr.split_at_mut(sub_len);
                        cur_scr = tail_scr;
                        off += sub_len;
                        *pass1_slots[u].get_mut().unwrap_or_else(|e| e.into_inner()) =
                            Some((sub_act, sub_scr));
                    }

                    let out_left_cnt: [CacheLineAligned<AtomicUsize>; MAX_BUILD_WAVE_SLOTS] =
                        [const { CacheLineAligned::new(AtomicUsize::new(0)) };
                            MAX_BUILD_WAVE_SLOTS];
                    let next_u = AtomicUsize::new(0);
                    pool.broadcast_up_to(eff_t, |_tid, _| {
                        loop {
                            let pos = next_u.fetch_add(1, Ordering::Relaxed);
                            if pos >= n_stripes {
                                return;
                            }
                            let u = usize::from(order_slice[pos]);
                            let Some((sub_act, sub_scr)) = pass1_slots[u]
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .take()
                            else {
                                continue;
                            };
                            let l_pos = partition_slice_into_scratch(
                                sub_act, sub_scr, raw_col, feature, train_rows, dataset, &decision,
                                use_u8_lut, &u8_lut,
                            );
                            out_left_cnt[u].store(l_pos, Ordering::Relaxed);
                        }
                    });

                    for u in 0..n_stripes {
                        stripe_left_cnt[u] = out_left_cnt[u].load(Ordering::Relaxed);
                    }
                }

                // Prefix offset scan + Pass 2 (1 barrier): copy each sub-stripe's ascending left
                // and right halves into exact disjoint destination slices inside `wave_active`.
                {
                    type CopyUnit<'a> = (&'a [u32], &'a [u32], &'a mut [u32], &'a mut [u32]);
                    let mut pass2_slots: [CacheLineAligned<Mutex<Option<CopyUnit<'_>>>>;
                        MAX_BUILD_WAVE_SLOTS] =
                        [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_BUILD_WAVE_SLOTS];
                    let wave_scratch_ro: &[u32] = &*wave_scratch;
                    let mut cur_act: &mut [u32] = wave_active;
                    let mut scr_off = 0usize;

                    for wc in 0..n_wave_cells {
                        let c = wave_cell_ids[wc];
                        let r = self.cell_ranges[c];
                        let s_start = usize::from(wave_cell_stripe_start[wc]);
                        let s_cnt = usize::from(wave_cell_stripe_cnt[wc]);
                        let mut cell_total_left = 0usize;
                        for &lc in &stripe_left_cnt[s_start..s_start + s_cnt] {
                            cell_total_left += lc;
                        }
                        self.next_cell_ranges[2 * c] = NodeRange::new(r.start, cell_total_left);
                        self.next_cell_ranges[2 * c + 1] =
                            NodeRange::new(r.start + cell_total_left, r.len - cell_total_left);

                        let (cell_act, tail_act) = cur_act.split_at_mut(r.len);
                        cur_act = tail_act;
                        let (mut cell_dst_l, mut cell_dst_r) =
                            cell_act.split_at_mut(cell_total_left);

                        for u in s_start..s_start + s_cnt {
                            let sub_len = stripe_lens[u];
                            let l_cnt = stripe_left_cnt[u];
                            let r_cnt = sub_len - l_cnt;
                            let src_l = &wave_scratch_ro[scr_off..scr_off + l_cnt];
                            let src_r = &wave_scratch_ro[scr_off + l_cnt..scr_off + sub_len];
                            scr_off += sub_len;
                            let (dst_l, tail_l) = cell_dst_l.split_at_mut(l_cnt);
                            let (dst_r, tail_r) = cell_dst_r.split_at_mut(r_cnt);
                            cell_dst_l = tail_l;
                            cell_dst_r = tail_r;
                            *pass2_slots[u].get_mut().unwrap_or_else(|e| e.into_inner()) =
                                Some((src_l, src_r, dst_l, dst_r));
                        }
                    }

                    let next_u2 = AtomicUsize::new(0);
                    pool.broadcast_up_to(eff_t, |_tid, _| {
                        loop {
                            let pos = next_u2.fetch_add(1, Ordering::Relaxed);
                            if pos >= n_stripes {
                                return;
                            }
                            let u = usize::from(order_slice[pos]);
                            let Some((src_l, src_r, dst_l, dst_r)) = pass2_slots[u]
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .take()
                            else {
                                continue;
                            };
                            if !src_l.is_empty() {
                                dst_l.copy_from_slice(src_l);
                            }
                            if !src_r.is_empty() {
                                dst_r.copy_from_slice(src_r);
                            }
                        }
                    });
                }
            }
        }
        Ok(())
    }

    /// Advances exact `(cell_sums, cell_weights, cell_bounds)` from `num_cells` parents to
    /// `2 * num_cells` MSB-first children (`2^20` cancellation-guarded) using split-gain-consistent
    /// ancestor pooling for inadmissible or empty symmetric children.
    #[allow(clippy::too_many_arguments)]
    fn advance_level_cell_stats(
        &mut self,
        num_cells: usize,
        precision: GradHessPrecision,
        block_size: usize,
        eff_min_samples: u32,
        min_child_weight: f64,
        eff_reg: &RegularizationConfig,
        monotone_sign: i8,
        active_indices: &[u32],
        pool: &ThreadPool,
    ) -> Result<()> {
        let k_outputs = self.k_outputs;
        let bs = block_size.max(32);

        // Step 1: Compute exact partitioned child `(sum_grad, sum_hess)` into `next_cell_sums`.
        // When `num_cells >= 4` and `pool.num_threads() > 1`, compute all smaller-child exact
        // block-ordered vector sums in ONE LPT-sorted parallel wave (`0`-ULP `1T == NT`, zero
        // heap allocs) instead of calling `sum_vector_indexed_grads` serially per cell!
        let mut used_parallel_sums = false;
        if num_cells >= 4 && pool.num_threads() > 1 && k_outputs <= 16 {
            let mut total_small = 0usize;
            for c in 0..num_cells {
                let nl = self.next_cell_ranges[2 * c].len;
                let nr = self.next_cell_ranges[2 * c + 1].len;
                if nl > 0 && nr > 0 {
                    total_small += nl.min(nr);
                }
            }
            if total_small.saturating_mul(k_outputs) >= 4_096 {
                used_parallel_sums = true;
                let mut rest_sums = &mut self.next_cell_sums[..2 * num_cells * k_outputs];
                let mut c_cursor = 0usize;

                while c_cursor < num_cells {
                    type CellSumUnit<'a> = (usize, &'a mut [HistBin]);
                    let mut slots: [CacheLineAligned<Mutex<Option<CellSumUnit<'_>>>>;
                        MAX_OBLIVIOUS_SLOTS] =
                        [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_OBLIVIOUS_SLOTS];
                    let mut small_lens = [0usize; MAX_OBLIVIOUS_SLOTS];
                    let mut order = [0u8; MAX_OBLIVIOUS_SLOTS];
                    let mut wave_len = 0usize;

                    while c_cursor < num_cells && wave_len < MAX_OBLIVIOUS_SLOTS {
                        let c = c_cursor;
                        c_cursor += 1;
                        let (pair_s, tail_s) = rest_sums.split_at_mut(2 * k_outputs);
                        rest_sums = tail_s;
                        let nl = self.next_cell_ranges[2 * c].len;
                        let nr = self.next_cell_ranges[2 * c + 1].len;
                        if nl == 0 || nr == 0 {
                            continue;
                        }
                        *slots[wave_len].get_mut().unwrap_or_else(|e| e.into_inner()) =
                            Some((c, pair_s));
                        small_lens[wave_len] = nl.min(nr);
                        order[wave_len] = wave_len as u8;
                        wave_len += 1;
                    }

                    if wave_len == 0 {
                        continue;
                    }
                    // LPT sort by descending smaller-child length.
                    for i in 1..wave_len {
                        let key = order[i];
                        let kl = small_lens[usize::from(key)];
                        let mut j = i;
                        while j > 0 && small_lens[usize::from(order[j - 1])] < kl {
                            order[j] = order[j - 1];
                            j -= 1;
                        }
                        order[j] = key;
                    }

                    let next_u = AtomicUsize::new(0);
                    let eff_t = pool.num_threads().min(wave_len);
                    let order_slice = &order[..wave_len];
                    let cell_sums_ref = self.cell_sums.as_slice();
                    let next_ranges_ref = self.next_cell_ranges.as_slice();
                    let row_gh_f32_ref = self.row_gh_f32.as_slice();
                    let row_gh_f64_ref = self.row_gh_f64.as_slice();

                    pool.broadcast_up_to(eff_t, |_tid, _| {
                        let sum_range_exact = |idxs: &[u32], dst: &mut [HistBin]| {
                            dst.fill(HistBin::zero());
                            let n = idxs.len();
                            let num_blocks = n.div_ceil(bs);
                            let mut b_acc = [HistBin::zero(); 16];
                            match precision {
                                GradHessPrecision::F32 => {
                                    for b in 0..num_blocks {
                                        let s = b * bs;
                                        let e = (s + bs).min(n);
                                        b_acc[..k_outputs].fill(HistBin::zero());
                                        for &r in &idxs[s..e] {
                                            let row = r as usize;
                                            let src = &row_gh_f32_ref
                                                [row * k_outputs..(row + 1) * k_outputs];
                                            for k in 0..k_outputs {
                                                src[k].accumulate_into(&mut b_acc[k]);
                                            }
                                        }
                                        for k in 0..k_outputs {
                                            dst[k].add_assign(b_acc[k]);
                                        }
                                    }
                                }
                                GradHessPrecision::F64 => {
                                    for b in 0..num_blocks {
                                        let s = b * bs;
                                        let e = (s + bs).min(n);
                                        b_acc[..k_outputs].fill(HistBin::zero());
                                        for &r in &idxs[s..e] {
                                            let row = r as usize;
                                            let src = &row_gh_f64_ref
                                                [row * k_outputs..(row + 1) * k_outputs];
                                            for k in 0..k_outputs {
                                                src[k].accumulate_into(&mut b_acc[k]);
                                            }
                                        }
                                        for k in 0..k_outputs {
                                            dst[k].add_assign(b_acc[k]);
                                        }
                                    }
                                }
                            }
                        };

                        loop {
                            let pos = next_u.fetch_add(1, Ordering::Relaxed);
                            if pos >= wave_len {
                                return;
                            }
                            let u = usize::from(order_slice[pos]);
                            let Some((c, pair_s)) =
                                slots[u].lock().unwrap_or_else(|e| e.into_inner()).take()
                            else {
                                continue;
                            };
                            let lr = next_ranges_ref[2 * c];
                            let rr = next_ranges_ref[2 * c + 1];
                            let left_smaller = lr.len <= rr.len;
                            let (small_range, large_range) =
                                if left_smaller { (lr, rr) } else { (rr, lr) };
                            let mut s_sum = [HistBin::zero(); 16];
                            let mut l_sum = [HistBin::zero(); 16];
                            sum_range_exact(
                                &active_indices[small_range.as_range()],
                                &mut s_sum[..k_outputs],
                            );
                            let p_base = c * k_outputs;
                            let mut need_recompute = false;
                            for k in 0..k_outputs {
                                let p_s = cell_sums_ref[p_base + k];
                                let diff = HistBin::subtract(p_s, s_sum[k]);
                                if scalar_diff_cancelled(p_s, s_sum[k], diff) {
                                    need_recompute = true;
                                    break;
                                }
                                l_sum[k] = diff;
                            }
                            if need_recompute {
                                sum_range_exact(
                                    &active_indices[large_range.as_range()],
                                    &mut l_sum[..k_outputs],
                                );
                            }
                            let (dst_l, dst_r) = pair_s.split_at_mut(k_outputs);
                            if left_smaller {
                                dst_l.copy_from_slice(&s_sum[..k_outputs]);
                                dst_r.copy_from_slice(&l_sum[..k_outputs]);
                            } else {
                                dst_l.copy_from_slice(&l_sum[..k_outputs]);
                                dst_r.copy_from_slice(&s_sum[..k_outputs]);
                            }
                        }
                    });
                }

                // Populate `next_cell_sums` for empty/degenerate cells skipped by the parallel wave.
                for c in 0..num_cells {
                    let p_base = c * k_outputs;
                    let l_base = (2 * c) * k_outputs;
                    let r_base = (2 * c + 1) * k_outputs;
                    let n_p = self.cell_ranges[c].len;
                    let n_l = self.next_cell_ranges[2 * c].len;
                    let n_r = self.next_cell_ranges[2 * c + 1].len;
                    if n_p == 0 {
                        self.next_cell_sums[l_base..l_base + k_outputs].fill(HistBin::zero());
                        self.next_cell_sums[r_base..r_base + k_outputs].fill(HistBin::zero());
                    } else if n_l == 0 {
                        self.next_cell_sums[l_base..l_base + k_outputs].fill(HistBin::zero());
                        self.next_cell_sums[r_base..r_base + k_outputs]
                            .copy_from_slice(&self.cell_sums[p_base..p_base + k_outputs]);
                    } else if n_r == 0 {
                        self.next_cell_sums[l_base..l_base + k_outputs]
                            .copy_from_slice(&self.cell_sums[p_base..p_base + k_outputs]);
                        self.next_cell_sums[r_base..r_base + k_outputs].fill(HistBin::zero());
                    }
                }
            }
        }

        if !used_parallel_sums {
            for c in 0..num_cells {
                let p_base = c * k_outputs;
                let l_idx = 2 * c;
                let r_idx = 2 * c + 1;
                let l_base = l_idx * k_outputs;
                let r_base = r_idx * k_outputs;
                let n_p = self.cell_ranges[c].len;
                let lr = self.next_cell_ranges[l_idx];
                let rr = self.next_cell_ranges[r_idx];
                let n_l = lr.len;
                let n_r = rr.len;

                if n_p == 0 {
                    self.next_cell_sums[l_base..l_base + k_outputs].fill(HistBin::zero());
                    self.next_cell_sums[r_base..r_base + k_outputs].fill(HistBin::zero());
                    continue;
                }
                if n_l == 0 {
                    self.next_cell_sums[l_base..l_base + k_outputs].fill(HistBin::zero());
                    self.next_cell_sums[r_base..r_base + k_outputs]
                        .copy_from_slice(&self.cell_sums[p_base..p_base + k_outputs]);
                    continue;
                }
                if n_r == 0 {
                    self.next_cell_sums[l_base..l_base + k_outputs]
                        .copy_from_slice(&self.cell_sums[p_base..p_base + k_outputs]);
                    self.next_cell_sums[r_base..r_base + k_outputs].fill(HistBin::zero());
                    continue;
                }

                // Both children non-empty: sum smaller child directly, derive larger child via
                // cancellation-guarded `parent - smaller` (recomputing directly on `2^20` trigger).
                let left_smaller = n_l <= n_r;
                let (small_range, large_range) = if left_smaller { (lr, rr) } else { (rr, lr) };
                match precision {
                    GradHessPrecision::F32 => sum_vector_indexed_grads(
                        self.row_gh_f32.as_slice(),
                        &active_indices[small_range.as_range()],
                        k_outputs,
                        &mut self.tmp_sum_a,
                        block_size,
                        pool,
                    ),
                    GradHessPrecision::F64 => sum_vector_indexed_grads(
                        self.row_gh_f64.as_slice(),
                        &active_indices[small_range.as_range()],
                        k_outputs,
                        &mut self.tmp_sum_a,
                        block_size,
                        pool,
                    ),
                }

                let mut need_large_recompute = false;
                for k in 0..k_outputs {
                    let p_sum = self.cell_sums[p_base + k];
                    let s_sum = self.tmp_sum_a[k];
                    let diff = HistBin::subtract(p_sum, s_sum);
                    if scalar_diff_cancelled(p_sum, s_sum, diff) {
                        need_large_recompute = true;
                        break;
                    }
                    self.tmp_sum_b[k] = diff;
                }
                if need_large_recompute {
                    match precision {
                        GradHessPrecision::F32 => sum_vector_indexed_grads(
                            self.row_gh_f32.as_slice(),
                            &active_indices[large_range.as_range()],
                            k_outputs,
                            &mut self.tmp_sum_b,
                            block_size,
                            pool,
                        ),
                        GradHessPrecision::F64 => sum_vector_indexed_grads(
                            self.row_gh_f64.as_slice(),
                            &active_indices[large_range.as_range()],
                            k_outputs,
                            &mut self.tmp_sum_b,
                            block_size,
                            pool,
                        ),
                    }
                }

                for k in 0..k_outputs {
                    let (sum_l, sum_r) = if left_smaller {
                        (self.tmp_sum_a[k], self.tmp_sum_b[k])
                    } else {
                        (self.tmp_sum_b[k], self.tmp_sum_a[k])
                    };
                    self.next_cell_sums[l_base + k] = sum_l;
                    self.next_cell_sums[r_base + k] = sum_r;
                }
            }
        }

        // Step 2: Unified split-gain-consistent weights & monotone bounds update across all `(c, k)`.
        for c in 0..num_cells {
            let p_base = c * k_outputs;
            let l_idx = 2 * c;
            let r_idx = 2 * c + 1;
            let l_base = l_idx * k_outputs;
            let r_base = r_idx * k_outputs;
            let n_p = self.cell_ranges[c].len as u32;
            let n_l = self.next_cell_ranges[l_idx].len as u32;
            let n_r = self.next_cell_ranges[r_idx].len as u32;

            for k in 0..k_outputs {
                let (wl, wr, bl, br) = compute_oblivious_child_weights_and_bounds(
                    self.cell_sums[p_base + k],
                    n_p,
                    self.next_cell_sums[l_base + k],
                    n_l,
                    self.next_cell_sums[r_base + k],
                    n_r,
                    eff_min_samples,
                    min_child_weight,
                    eff_reg,
                    self.cell_weights[p_base + k],
                    self.cell_bounds[p_base + k],
                    monotone_sign,
                )?;
                self.next_cell_weights[l_base + k] = wl;
                self.next_cell_weights[r_base + k] = wr;
                self.next_cell_bounds[l_base + k] = bl;
                self.next_cell_bounds[r_base + k] = br;
            }
        }
        Ok(())
    }

    /// Exact zero-allocation residual leaf renewal across all `(leaf_id, k)` of the oblivious tree,
    /// including parent-first residual smoothing/monotone bound propagation when active.
    #[allow(clippy::too_many_arguments)]
    fn renew_oblivious_leaves(
        &mut self,
        actual_depth: usize,
        reg: &RegularizationConfig,
        objective: ObjectiveDispatch<'_>,
        output_idx_scalar: usize,
        num_outputs_total: usize,
        training_scores: &[f64],
        targets: &TrainingTargets<'_>,
        goss_multipliers: Option<&[f64]>,
        active_indices: &[u32],
        leaf_renewal_scratch: &mut [(f64, f64)],
        _pool: &ThreadPool,
    ) -> Result<()> {
        let k_outputs = self.k_outputs;
        let residual_units = objective.renews_in_residual_units();
        let any_mono = self.level_monotone_signs.iter().any(|&s| s != 0);
        let needs_parent_first = residual_units && (reg.path_smooth > 0.0 || any_mono);

        if !needs_parent_first {
            let final_leaves = 1usize << actual_depth;
            for leaf_id in 0..final_leaves {
                let rows = &active_indices[self.cell_ranges[leaf_id].as_range()];
                for k in 0..k_outputs {
                    let out_k = if k_outputs == 1 { output_idx_scalar } else { k };
                    let idx = leaf_id * k_outputs + k;
                    let bounds = if residual_units {
                        MonotoneBounds::UNCONSTRAINED
                    } else {
                        self.cell_bounds[idx]
                    };
                    let ctx = LeafRenewalContext {
                        leaf_rows: rows,
                        scores: training_scores,
                        targets,
                        goss_multipliers,
                        regularization: reg,
                        parent_weight: None,
                        min_bound: bounds.min,
                        max_bound: bounds.max,
                        output_idx: out_k,
                        num_outputs: num_outputs_total,
                    };
                    self.cell_weights[idx] = objective.renew_leaf_value(
                        self.cell_weights[idx],
                        &ctx,
                        leaf_renewal_scratch,
                    )?;
                }
            }
            return Ok(());
        }

        // Parent-first residual renewal leveraging the exact contiguity of MSB-first ancestor
        // ranges in `active_indices`!
        for k in 0..k_outputs {
            self.renewal_bounds[k] = MonotoneBounds::UNCONSTRAINED;
            self.renewal_weights[k] = 0.0;
        }

        for lvl in 0..=actual_depth {
            let n_cells = 1usize << lvl;
            let shift = actual_depth - lvl;
            let mono_sign = if lvl < actual_depth {
                self.level_monotone_signs[lvl]
            } else {
                0
            };

            for c in 0..n_cells {
                let first_leaf = c << shift;
                let last_leaf = ((c + 1) << shift) - 1;
                let start = self.cell_ranges[first_leaf].start;
                let end = self.cell_ranges[last_leaf].end();
                let rows = &active_indices[start..end];

                for k in 0..k_outputs {
                    let out_k = if k_outputs == 1 { output_idx_scalar } else { k };
                    let ck = c * k_outputs + k;
                    let b = self.renewal_bounds[ck];
                    let pw = if lvl == 0 || reg.path_smooth == 0.0 {
                        None
                    } else {
                        Some(self.renewal_weights[ck])
                    };
                    let ctx = LeafRenewalContext {
                        leaf_rows: rows,
                        scores: training_scores,
                        targets,
                        goss_multipliers,
                        regularization: reg,
                        parent_weight: pw,
                        min_bound: b.min,
                        max_bound: b.max,
                        output_idx: out_k,
                        num_outputs: num_outputs_total,
                    };
                    let renewed = objective.renew_leaf_value(0.0, &ctx, leaf_renewal_scratch)?;
                    if lvl == actual_depth {
                        self.cell_weights[ck] = renewed;
                    } else {
                        let (bl, br) = b.propagate(mono_sign, renewed, renewed)?;
                        let lc = (2 * c) * k_outputs + k;
                        let rc = (2 * c + 1) * k_outputs + k;
                        self.renewal_next_weights[lc] = renewed;
                        self.renewal_next_weights[rc] = renewed;
                        self.renewal_next_bounds[lc] = bl;
                        self.renewal_next_bounds[rc] = br;
                    }
                }
            }

            if lvl < actual_depth {
                core::mem::swap(&mut self.renewal_weights, &mut self.renewal_next_weights);
                core::mem::swap(&mut self.renewal_bounds, &mut self.renewal_next_bounds);
            }
        }
        Ok(())
    }
}

/// Evaluates the leaf index of row `row` in `dataset` under `quant_splits` (`O(D)` branchless MSB).
#[inline]
pub(crate) fn route_quantized_row_oblivious(
    dataset: &QuantizedDataset,
    row: usize,
    splits: &[QuantObliviousSplit],
    cat_bitsets: &[u64],
) -> usize {
    let mut idx = 0usize;
    for sp in splits {
        let bin = dataset.bin_at(row, sp.feature as usize).unwrap_or(0);
        let goes_left = sp.eval_bin(bin, cat_bitsets);
        idx = (idx << 1) | usize::from(!goes_left);
    }
    idx
}

/// Evaluates the leaf index of row `row` in row-major pre-quantized `eval_bins` (`n_cols` stride).
#[inline]
pub(crate) fn route_eval_block_row_oblivious(
    eval_bins: &[u16],
    row_offset: usize,
    splits: &[QuantObliviousSplit],
    cat_bitsets: &[u64],
) -> usize {
    let mut idx = 0usize;
    for sp in splits {
        let bin = eval_bins[row_offset + sp.feature as usize];
        let goes_left = sp.eval_bin(bin, cat_bitsets);
        idx = (idx << 1) | usize::from(!goes_left);
    }
    idx
}

/// Stable single-slice partition kernel: writes ascending left-going rows to `scr[0..l_pos]`
/// and ascending right-going rows to `scr[l_pos..act.len()]`, returning `l_pos`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn partition_slice_into_scratch(
    act: &[u32],
    scr: &mut [u32],
    raw_col: &FeatureColumn,
    feature: usize,
    train_rows: Option<&[u32]>,
    dataset: &QuantizedDataset,
    decision: &SplitDecision<'_>,
    use_u8_lut: bool,
    u8_lut: &[u8; 256],
) -> usize {
    let n = act.len();
    let mut l_pos = 0usize;
    let mut r_pos = n;
    match raw_col {
        FeatureColumn::DenseU8 { bins } if use_u8_lut => {
            for &row_u32 in act.iter() {
                let ds_row = match train_rows {
                    Some(tr) => tr[row_u32 as usize] as usize,
                    None => row_u32 as usize,
                };
                let b = usize::from(bins[ds_row]);
                if u8_lut[b] != 0 {
                    scr[l_pos] = row_u32;
                    l_pos += 1;
                } else {
                    r_pos -= 1;
                    scr[r_pos] = row_u32;
                }
            }
        }
        FeatureColumn::SparseU8 {
            row_indices,
            bins,
            most_freq_bin,
            ..
        } if use_u8_lut && train_rows.is_none() && act.windows(2).all(|w| w[0] < w[1]) => {
            let mfb_left = u8_lut[usize::from(*most_freq_bin)] != 0;
            let mut sp = if let Some(&first_r) = act.first() {
                row_indices.partition_point(|&sr| sr < first_r)
            } else {
                0
            };
            for &row_u32 in act.iter() {
                if sp < row_indices.len() && row_indices[sp] < row_u32 {
                    let next = sp + 1;
                    if next < row_indices.len() && row_indices[next] < row_u32 {
                        sp += row_indices[sp..].partition_point(|&sr| sr < row_u32);
                    } else {
                        sp = next;
                    }
                }
                let goes_left = if sp < row_indices.len() && row_indices[sp] == row_u32 {
                    let gl = u8_lut[usize::from(bins[sp])] != 0;
                    sp += 1;
                    gl
                } else {
                    mfb_left
                };
                if goes_left {
                    scr[l_pos] = row_u32;
                    l_pos += 1;
                } else {
                    r_pos -= 1;
                    scr[r_pos] = row_u32;
                }
            }
        }
        _ => {
            for &row_u32 in act.iter() {
                let ds_row = match train_rows {
                    Some(tr) => tr[row_u32 as usize] as usize,
                    None => row_u32 as usize,
                };
                let b = dataset.bin_at(ds_row, feature).unwrap_or(0);
                let goes_left = if use_u8_lut {
                    u8_lut[usize::from(b)] != 0
                } else {
                    decision.eval_bin(b)
                };
                if goes_left {
                    scr[l_pos] = row_u32;
                    l_pos += 1;
                } else {
                    r_pos -= 1;
                    scr[r_pos] = row_u32;
                }
            }
        }
    }
    // Restore ascending order in the right half (`scr[l_pos..n]` was filled from back).
    scr[l_pos..n].reverse();
    l_pos
}

/// Unified split-gain-consistent child leaf weight & monotone bound computation for symmetric
/// oblivious cells. When either child is empty or fails `eff_min_samples`/`min_child_weight`,
/// both children pool at the best admissible ancestor estimate (matching `eval_level_candidate_gain`,
/// which scores such cells at `0.0` split gain).
#[inline]
#[allow(clippy::too_many_arguments)]
fn compute_oblivious_child_weights_and_bounds(
    p_sum: HistBin,
    n_p: u32,
    sum_l: HistBin,
    n_l: u32,
    sum_r: HistBin,
    n_r: u32,
    eff_min_samples: u32,
    min_child_weight: f64,
    eff_reg: &RegularizationConfig,
    pw: f64,
    pb: MonotoneBounds,
    monotone_sign: i8,
) -> Result<(f64, f64, MonotoneBounds, MonotoneBounds)> {
    // Case 1: parent cell is already empty.
    if n_p == 0 {
        return Ok((pw, pw, pb, pb));
    }

    // Case 2: inadmissible or degenerate child split -> pool at admissible ancestor estimate.
    let child_inadmissible = n_l == 0
        || n_r == 0
        || n_l < eff_min_samples
        || n_r < eff_min_samples
        || !sum_l.sum_grad.is_finite()
        || !sum_l.sum_hess.is_finite()
        || !sum_r.sum_grad.is_finite()
        || !sum_r.sum_hess.is_finite()
        || sum_l.sum_hess <= 0.0
        || sum_r.sum_hess <= 0.0
        || sum_l.sum_hess < min_child_weight
        || sum_r.sum_hess < min_child_weight;

    if child_inadmissible {
        let w_pool = if n_p >= eff_min_samples.max(1)
            && p_sum.sum_grad.is_finite()
            && p_sum.sum_hess.is_finite()
            && p_sum.sum_hess > 0.0
            && p_sum.sum_hess >= min_child_weight
        {
            compute_leaf_weight_with_bounds(p_sum, n_p, eff_reg, Some(pw), pb)
        } else {
            canonicalize_zero(pb.clamp(pw))
        };
        let (bl, br) = pb.propagate(monotone_sign, w_pool, w_pool)?;
        return Ok((w_pool, w_pool, bl, br));
    }

    // Case 3: both children admissible.
    let mut wl = compute_leaf_weight_with_bounds(sum_l, n_l, eff_reg, Some(pw), pb);
    let mut wr = compute_leaf_weight_with_bounds(sum_r, n_r, eff_reg, Some(pw), pb);
    if (monotone_sign == 1 && wl > wr) || (monotone_sign == -1 && wl < wr) {
        let w_pool = compute_leaf_weight_with_bounds(p_sum, n_p, eff_reg, Some(pw), pb);
        wl = w_pool;
        wr = w_pool;
    }
    let (bl, br) = pb.propagate(monotone_sign, wl, wr)?;
    Ok((wl, wr, bl, br))
}

#[cfg(test)]
mod partition_tests {
    use super::*;
    use arborsum_core::config::BinningConfig;
    use arborsum_core::dataset::RowMajorView;
    use arborsum_core::parallel::ThreadPool;
    use arborsum_core::types::FeatureKind;

    #[test]
    fn partition_level_cells_sub_striped_preserves_sorted_order_and_1t_eq_nt() {
        let n_rows = 24_000usize;
        let n_cols = 3usize;
        let mut data = vec![0.0_f32; n_rows * n_cols];
        for r in 0..n_rows {
            // Feature 0: dense numerical
            data[r * n_cols] = ((r * 37 + 13) % 100) as f32;
            // Feature 1: sparse (~6% non-zero -> SparseU8)
            data[r * n_cols + 1] = if r % 17 == 0 {
                ((r * 11) % 31 + 1) as f32
            } else {
                0.0
            };
            // Feature 2: dense with NaNs
            data[r * n_cols + 2] = if r % 23 == 0 {
                f32::NAN
            } else {
                ((r * 7) % 50) as f32
            };
        }
        let view = RowMajorView::try_new(&data, n_rows, n_cols).unwrap();
        let kinds = [FeatureKind::Numerical; 3];
        let det = DeterminismConfig::default();
        let pool1 = ThreadPool::new(1).unwrap();
        let pool4 = ThreadPool::new(4).unwrap();
        let pool8 = ThreadPool::new(8).unwrap();
        let (ds, _mappers) = QuantizedDataset::from_row_major_f32(
            view,
            &kinds,
            &BinningConfig::default(),
            &det,
            &pool1,
        )
        .unwrap();
        let layout = ds.build_leaf_hist_layout().unwrap();
        let spans: Vec<ExecGroupSpan> = ds
            .execution_groups()
            .iter()
            .map(|g| match *g {
                ExecutionGroup::Single { feature } => {
                    let fm = layout.feature_meta(feature as usize).unwrap();
                    ExecGroupSpan {
                        slot_start: fm.slot_offset,
                        slot_len: fm.padded_bins,
                    }
                }
                ExecutionGroup::Bundle { bundle_id } => {
                    let (slot_start, slot_len, _) = ds.bundles()[bundle_id as usize]
                        .build_group_rel_slot_lut(&layout)
                        .unwrap();
                    ExecGroupSpan {
                        slot_start,
                        slot_len,
                    }
                }
            })
            .collect();
        let max_bins = ds
            .column_metas()
            .iter()
            .map(|m| usize::from(m.num_bins))
            .max()
            .unwrap_or(1);

        // Test across multiple `num_cells` regimes (including skewed cells and `num_cells = 256`
        // multi-wave boundary!).
        for &num_cells in &[2usize, 4, 8, 16, 64, 128, 256] {
            let depth = ((num_cells * 2).ilog2() as usize).max(1);
            // Skewed partition of `0..n_rows` across `num_cells`: cell 0 gets ~65% of rows,
            // remaining cells get small chunks + some empty cells.
            let mut ranges = vec![NodeRange::new(0, 0); num_cells];
            let big = (n_rows * 65) / 100;
            ranges[0] = NodeRange::new(0, big);
            let mut pos = big;
            let rem_cells = num_cells - 1;
            let rem_rows = n_rows - big;
            for (c, slot) in ranges.iter_mut().enumerate().skip(1) {
                let len = if c == num_cells - 1 {
                    n_rows - pos
                } else if c % 5 == 0 {
                    0
                } else {
                    (rem_rows / rem_cells.max(1)).min(n_rows - pos)
                };
                *slot = NodeRange::new(pos, len);
                pos += len;
            }
            assert_eq!(pos, n_rows);

            for &(feat, default_left) in &[(0usize, true), (1, false), (2, true), (2, false)] {
                let meta = ds.column_meta(feat).unwrap();
                let thresh = (meta.num_bins / 2).saturating_sub(1);
                let q_words = usize::from(meta.num_bins).div_ceil(64);
                let mut ref_active: Option<Vec<u32>> = None;
                let mut ref_next: Option<Vec<NodeRange>> = None;

                for pool in [&pool1, &pool4, &pool8] {
                    let mut ws = ObliviousBuildWorkspace::try_new(
                        depth,
                        1,
                        n_rows,
                        n_cols,
                        GradHessPrecision::F32,
                        &layout,
                        &spans,
                        &ds,
                        max_bins,
                        pool.num_threads(),
                    )
                    .unwrap();
                    ws.cell_ranges[..num_cells].copy_from_slice(&ranges);
                    let mut idx_buf = DoubleIndexBuf::try_new(n_rows).unwrap();
                    idx_buf.reset_identity();
                    let mut part = DataPartition::try_new(n_rows, pool.num_threads()).unwrap();

                    ws.partition_level_cells(
                        num_cells,
                        n_rows,
                        feat,
                        false,
                        thresh,
                        q_words,
                        meta.missing_bin,
                        default_left,
                        None,
                        &ds,
                        &det,
                        &mut idx_buf,
                        &mut part,
                        pool,
                    )
                    .unwrap();

                    let next_r = ws.next_cell_ranges[..2 * num_cells].to_vec();
                    let active = idx_buf.active()[..n_rows].to_vec();

                    // Verify every child cell is strictly ascending and satisfies the split predicate.
                    let mut total_check = 0usize;
                    let dec = SplitDecision {
                        kind: SplitKind::Numerical { threshold: thresh },
                        missing_bin: meta.missing_bin,
                        default_left,
                    };
                    for c in 0..num_cells {
                        let lr = next_r[2 * c];
                        let rr = next_r[2 * c + 1];
                        assert_eq!(lr.start, ranges[c].start);
                        assert_eq!(rr.start, ranges[c].start + lr.len);
                        assert_eq!(lr.len + rr.len, ranges[c].len);
                        total_check += lr.len + rr.len;
                        let l_slice = &active[lr.as_range()];
                        let r_slice = &active[rr.as_range()];
                        assert!(
                            l_slice.windows(2).all(|w| w[0] < w[1]),
                            "left child not strictly ascending: num_cells={num_cells}, feat={feat}, c={c}, T={}",
                            pool.num_threads()
                        );
                        assert!(
                            r_slice.windows(2).all(|w| w[0] < w[1]),
                            "right child not strictly ascending: num_cells={num_cells}, feat={feat}, c={c}, T={}",
                            pool.num_threads()
                        );
                        for &row in l_slice {
                            let b = ds.bin_at(row as usize, feat).unwrap();
                            assert!(dec.eval_bin(b));
                        }
                        for &row in r_slice {
                            let b = ds.bin_at(row as usize, feat).unwrap();
                            assert!(!dec.eval_bin(b));
                        }
                    }
                    assert_eq!(total_check, n_rows);

                    if let Some(ref ra) = ref_active {
                        assert_eq!(
                            &active,
                            ra,
                            "1T != {}T active_indices mismatch for num_cells={num_cells}, feat={feat}",
                            pool.num_threads()
                        );
                        assert_eq!(&next_r, ref_next.as_ref().unwrap());
                    } else {
                        ref_active = Some(active);
                        ref_next = Some(next_r);
                    }
                }
            }
        }
    }
}
