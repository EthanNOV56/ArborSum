//! Shared continuous exact split-finding engine backing:
//!
//! 1. **Built-in Exact Numeric & Categorical Splitting** ([`SplitStrategy::Exact`](crate::SplitStrategy::Exact)
//!    and [`ExactForestWorkspace`]): continuous exact split search backed by native 4-byte `f32`
//!    columns (preserving full `f64` columns for `f64` inputs), packed 8-byte `(f32, u32)` radix
//!    sort keys, selective presorting + L1d per-node sorting, tie grouping, subtraction-free
//!    suffix accumulation, overflow-safe midpoint thresholds, exact `NaN` routing, raw
//!    categorical splitting, honesty, and zero-allocation workspaces.
//! 2. **Domain-Neutral Custom Split Rules** ([`ExactSplitRule`], [`ExactCustomForestBuilder`],
//!    [`FittedExactCustomForest`], [`ExactCustomForestWorkspace`], [`TreeSampleSplit`],
//!    [`CustomFitError`]): statically dispatched, zero-allocation custom numerical split scoring
//!    over externally supplied `(structure, estimation)` sample plans with deterministic lowest-tree
//!    error propagation and zero estimation-sample leakage.

use core::cmp::Ordering;
use core::fmt;
use core::marker::PhantomData;
use core::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
use std::sync::Mutex;

use arborsum_core::kernels::{axpy, neumaier_sum, scal};
use arborsum_core::{
    ArborError, ColMajorView, CsrView, DeterminismConfig, FeatureKind, FlatTree, FloatSlice,
    GradHessPrecision, LEAF_NODE_INDEX, ParallelismConfig, PerThreadScratch, PostTransform, Result,
    RowBlockView, RowMajorView, ThreadPool, TreeEnsemble, TreeNode, TreeNodeStat, WeightSlice,
    Xoshiro256PlusPlus, canonicalize_f64, safe_upper_bound_midpoint, validate_l2_targets_slice,
    validate_row_block_no_inf, validate_weights_slice, weighted_mean_f64_deterministic,
};

use crate::builder::{
    ForestFitOutput, ForestTaskInit, ForestTrainSpec, argmax_class, compute_oob_regression_r2,
    resolve_honest_sizes, validate_feature_kinds, validate_workspace_params,
};
use crate::config::{
    ClassificationCriterion, HonestConfig, MAX_FOREST_DEPTH, MaxFeatures, SamplingStrategy,
};
use crate::impurity::{
    CutSelection, ForestTask, MAX_EXACT_INT_XLNX_LEN, MAX_RAW_CAT_BITSET_ID, MIN_SPLIT_GAIN_EPS,
    binary_entropy_chi2_filter_scale, binary_node_impurity, bitset_contains, build_unit_xlnx_table,
    entropy_int_table_err_bound, entropy_scaled_err_bound, eval_multiclass_gain, eval_scalar_gain,
    multiclass_node_impurity, neg_x_ln_x_unit, pow2_norm_scale, prepare_classification_targets,
    prepare_regression_targets,
};
use crate::membership::{
    ForestLeafMembership, KernelWeightsWorkspace, PARALLEL_KERNEL_MIN_WORK, SparseKernelWeights,
    TreeLeafMembership, allocate_kernel_weights_workspace_for, eval_kernel_weights_block,
    eval_kernel_weights_block_into, eval_kernel_weights_block_with_workspace_into,
    eval_kernel_weights_row_into,
};
use crate::sampling::{
    PreparedSamplingContext, SamplingScratch, TreeGroupProvenance, TreeSamplePlan,
    validate_paired_group_size,
};

/// Maximum memory budget (`128 MiB`) for upfront shared column presort indices.
const MAX_PRESORT_BYTES: usize = 128 * 1024 * 1024;

/// Minimum dataset row count before upfront shared presort indices are materialized.
const MIN_PRESORT_ROWS: usize = 64;

/// Minimum finite sample count at a node before switching from `sort_unstable` to 4-pass 8-bit
/// LSD radix sort on packed `(key_u32 << 32 | payload_u32)` keys.
const RADIX_SORT_MIN_LEN: usize = 256;

/// Minimum finite sample count before switching from 4-pass 8-bit radix sort (4 KiB counts) to
/// 3-pass 11-11-10 bit radix sort (20 KiB counts, 25% fewer scatter passes on large nodes).
const RADIX_11BIT_MIN_LEN: usize = 2_048;

/// Sentinel order key encoding `f32::NAN` (strictly greater than every finite `f32` order key).
const F32_ORDER_KEY_NAN: u32 = u32::MAX;

/// Order key for `f32::MAX` (`0x7f7f_ffff ^ 0x8000_0000`).
const F32_ORDER_KEY_MAX_FINITE: u32 = 0xff7f_ffff;

/// Order key for canonical `+0.0_f32` (`0x0000_0000 ^ 0x8000_0000`).
const F32_ORDER_KEY_ZERO: u32 = 0x8000_0000;

/// Minimum node sample count before intra-node feature-parallel CART evaluation is considered.
const MIN_PARALLEL_CART_NODE_SAMPLES: usize = 256;

/// Minimum estimated element-pass work units per active worker thread (`16_384` operations,
/// ~35 µs of L1/L2 compute) required to amortize fork-join barrier synchronization, cross-core
/// cache-line fills, and dynamic work-stealing tail quantization.
const MIN_EXACT_CART_WORK_PER_THREAD: usize = 16_384;

/// Minimum matrix cell count per active worker thread (`32_768` cells = `128 KiB` `f32` /
/// `256 KiB` `f64`) before parallelizing RowMajor-to-ColMajor transposition.
const MIN_EXACT_TRANSPOSE_CELLS_PER_THREAD: usize = 32_768;

/// Minimum estimated sort work units per active worker thread (`32_768` `n * log2(n)` / radix
/// operations) before parallelizing upfront column presorting.
const MIN_EXACT_PRESORT_WORK_PER_THREAD: usize = 32_768;

// ============================================================================
// Shared ExactDataset & Hybrid Presort / L1d Per-Node Extraction
// ============================================================================

/// Maps any finite or `NaN` `f32` to an order-preserving `u32` key:
/// - `-0.0` and `+0.0` both canonicalize to `F32_ORDER_KEY_ZERO` (`0x8000_0000`), matching
///   `canonicalize_f64(f64::from(v))` tie semantics bit-for-bit.
/// - For all finite `a, b: f32`: `a < b <=> f32_to_order_key(a) < f32_to_order_key(b)`.
/// - `NaN` maps to `F32_ORDER_KEY_NAN` (`u32::MAX`), strictly above `F32_ORDER_KEY_MAX_FINITE`.
#[inline(always)]
fn f32_to_order_key(v: f32) -> u32 {
    if v.is_nan() {
        return F32_ORDER_KEY_NAN;
    }
    let canon = if v == 0.0 { 0.0_f32 } else { v };
    let bits = canon.to_bits();
    let mask = ((bits as i32) >> 31) as u32 | 0x8000_0000;
    bits ^ mask
}

/// Inverse of [`f32_to_order_key`] for finite order keys (`key < F32_ORDER_KEY_NAN`).
#[inline(always)]
fn order_key_to_f32(key: u32) -> f32 {
    let mask = (key >> 31).wrapping_sub(1) | 0x8000_0000;
    f32::from_bits(key ^ mask)
}

/// Decodes an `f32` order key (finite or `F32_ORDER_KEY_NAN`) into canonicalized `f64`.
#[inline(always)]
fn order_key_to_f64(key: u32) -> f64 {
    if key == F32_ORDER_KEY_NAN {
        f64::NAN
    } else {
        f64::from(order_key_to_f32(key))
    }
}

/// Maps an `f64` numerical split threshold to the maximum finite `f32` order key `k` satisfying
/// `f64::from(order_key_to_f32(k)) <= threshold`, or `None` if no finite `f32` satisfies it.
#[inline(always)]
fn f64_threshold_to_f32_max_left_key(threshold: f64) -> Option<u32> {
    if threshold >= f64::from(f32::MAX) {
        return Some(F32_ORDER_KEY_MAX_FINITE);
    }
    if threshold.is_nan() || threshold < f64::from(-f32::MAX) {
        return None;
    }
    let v = threshold as f32;
    let max_left = if f64::from(v) <= threshold {
        v
    } else {
        v.next_down()
    };
    Some(f32_to_order_key(max_left))
}

/// Executes 4-pass 8-bit LSD radix scatter on `src[..n]` using precomputed byte histograms
/// `c0..c3`, preserving relative order of ties.
fn radix_scatter_8bit<'a>(
    src: &'a mut [u64],
    tmp: &'a mut [u64],
    mut c0: [u32; 256],
    mut c1: [u32; 256],
    mut c2: [u32; 256],
    mut c3: [u32; 256],
) -> &'a [u64] {
    let n = src.len();
    let n_u32 = n as u32;
    let mut in_src = true;
    let counts_all = [&mut c0, &mut c1, &mut c2, &mut c3];
    for (pass, counts) in counts_all.into_iter().enumerate() {
        let shift = 32 + pass * 8;
        let sample = if in_src { src[0] } else { tmp[0] };
        let first_b = ((sample >> shift) & 0xff) as usize;
        if counts[first_b] == n_u32 {
            continue;
        }
        let mut sum = 0u32;
        for slot in counts.iter_mut() {
            let c = *slot;
            *slot = sum;
            sum += c;
        }
        if in_src {
            for &v in src.iter() {
                let b = ((v >> shift) & 0xff) as usize;
                let idx = counts[b] as usize;
                counts[b] = (idx + 1) as u32;
                tmp[idx] = v;
            }
        } else {
            for &v in tmp[..n].iter() {
                let b = ((v >> shift) & 0xff) as usize;
                let idx = counts[b] as usize;
                counts[b] = (idx + 1) as u32;
                src[idx] = v;
            }
        }
        in_src = !in_src;
    }
    if in_src { src } else { &tmp[..n] }
}

/// Executes 3-pass 11-11-10 bit LSD radix scatter on `src[..n]` using precomputed histograms
/// `c0` (bits 0..11), `c1` (bits 11..22), `c2` (bits 22..32), preserving relative order of ties.
fn radix_scatter_11bit<'a>(
    src: &'a mut [u64],
    tmp: &'a mut [u64],
    mut c0: [u32; 2048],
    mut c1: [u32; 2048],
    mut c2: [u32; 1024],
) -> &'a [u64] {
    let n = src.len();
    let n_u32 = n as u32;
    let mut in_src = true;

    // Pass 0: bits 0..11 of key (shift 32, mask 0x7ff).
    let first_b0 = ((src[0] >> 32) & 0x7ff) as usize;
    if c0[first_b0] != n_u32 {
        let mut sum = 0u32;
        for slot in c0.iter_mut() {
            let c = *slot;
            *slot = sum;
            sum += c;
        }
        for &v in src.iter() {
            let b = ((v >> 32) & 0x7ff) as usize;
            let idx = c0[b] as usize;
            c0[b] = (idx + 1) as u32;
            tmp[idx] = v;
        }
        in_src = false;
    }

    // Pass 1: bits 11..22 of key (shift 43, mask 0x7ff).
    let sample1 = if in_src { src[0] } else { tmp[0] };
    let first_b1 = ((sample1 >> 43) & 0x7ff) as usize;
    if c1[first_b1] != n_u32 {
        let mut sum = 0u32;
        for slot in c1.iter_mut() {
            let c = *slot;
            *slot = sum;
            sum += c;
        }
        if in_src {
            for &v in src.iter() {
                let b = ((v >> 43) & 0x7ff) as usize;
                let idx = c1[b] as usize;
                c1[b] = (idx + 1) as u32;
                tmp[idx] = v;
            }
        } else {
            for &v in tmp[..n].iter() {
                let b = ((v >> 43) & 0x7ff) as usize;
                let idx = c1[b] as usize;
                c1[b] = (idx + 1) as u32;
                src[idx] = v;
            }
        }
        in_src = !in_src;
    }

    // Pass 2: bits 22..32 of key (shift 54, mask 0x3ff).
    let sample2 = if in_src { src[0] } else { tmp[0] };
    let first_b2 = (sample2 >> 54) as usize;
    if c2[first_b2] != n_u32 {
        let mut sum = 0u32;
        for slot in c2.iter_mut() {
            let c = *slot;
            *slot = sum;
            sum += c;
        }
        if in_src {
            for &v in src.iter() {
                let b = (v >> 54) as usize;
                let idx = c2[b] as usize;
                c2[b] = (idx + 1) as u32;
                tmp[idx] = v;
            }
        } else {
            for &v in tmp[..n].iter() {
                let b = (v >> 54) as usize;
                let idx = c2[b] as usize;
                c2[b] = (idx + 1) as u32;
                src[idx] = v;
            }
        }
        in_src = !in_src;
    }

    if in_src { src } else { &tmp[..n] }
}

/// Sorts packed `u64` entries `((key_u32 as u64) << 32) | (idx_u32 as u64)` by ascending
/// `(key_u32, idx_u32)` with zero heap allocations.
///
/// Precondition for the radix branches: `src` is already ordered by ascending `idx_u32`.
/// Because LSD radix sort is stable on the upper 32 bits, ties preserve ascending `idx_u32`
/// identically to `sort_unstable()`.
fn sort_packed_u64_by_hi32<'a>(src: &'a mut [u64], tmp: &'a mut [u64]) -> &'a [u64] {
    let n = src.len();
    if n < RADIX_SORT_MIN_LEN {
        src.sort_unstable();
        return src;
    }
    if n >= RADIX_11BIT_MIN_LEN {
        let mut c0 = [0u32; 2048];
        let mut c1 = [0u32; 2048];
        let mut c2 = [0u32; 1024];
        for &v in src.iter() {
            let k = (v >> 32) as usize;
            c0[k & 0x7ff] += 1;
            c1[(k >> 11) & 0x7ff] += 1;
            c2[k >> 22] += 1;
        }
        return radix_scatter_11bit(src, tmp, c0, c1, c2);
    }

    let mut c0 = [0u32; 256];
    let mut c1 = [0u32; 256];
    let mut c2 = [0u32; 256];
    let mut c3 = [0u32; 256];

    for &v in src.iter() {
        let k = (v >> 32) as u32;
        c0[(k & 0xff) as usize] += 1;
        c1[((k >> 8) & 0xff) as usize] += 1;
        c2[((k >> 16) & 0xff) as usize] += 1;
        c3[(k >> 24) as usize] += 1;
    }

    radix_scatter_8bit(src, tmp, c0, c1, c2, c3)
}

#[derive(Clone, Copy, Debug, Default)]
struct ValPos {
    val: f64,
    local_pos: u32,
}

/// Column-major numerical storage retaining native `4B` order keys for `f32` inputs and full `8B`
/// canonicalized `f64` values for `f64` inputs.
#[derive(Clone, Debug)]
enum ExactColStorage {
    /// Column-major order-preserving `u32` keys `[col * n_rows + row]` for `f32` matrices.
    F32(Vec<u32>),
    /// Column-major canonicalized `f64` values `[col * n_rows + row]` for `f64` matrices.
    F64(Vec<f64>),
}

/// Column-major continuous dataset with native `4B`/`8B` storage and optional shared presort.
#[derive(Clone, Debug)]
pub(crate) struct ExactDataset {
    n_rows: usize,
    n_cols: usize,
    feature_kinds: Vec<FeatureKind>,
    /// Column-major feature storage (`4B` `u32` order keys for `f32`, `8B` `f64` for `f64`).
    storage: ExactColStorage,
    /// Per-column raw categorical codes (`u32::MAX` for missing); `None` for numerical columns.
    cat_codes: Vec<Option<Vec<u32>>>,
    /// Per-column flag indicating whether at least one `NaN` occurs in the column.
    has_missing_col: Vec<bool>,
    /// Indices of columns with at least two distinct values (including `NaN` vs finite).
    non_trivial_features: Vec<u32>,
    /// Shared presorted finite row indices across numerical `f64` columns (empty when disabled or `f32`).
    presorted_finite_rows: Vec<u32>,
    /// Shared presorted packed `(key_u32 << 32 | row_u32)` pairs across numerical `f32` columns
    /// (empty when disabled or `f64`), enabling zero-random-key fused sequential node scans.
    presorted_finite_pairs_f32: Vec<u64>,
    /// Per-column offsets (`len == n_cols + 1`) into `presorted_finite_*` (empty when disabled).
    presorted_offsets: Vec<usize>,
    /// Maximum categorical cardinality across all categorical columns (`0` if none).
    max_cat_cardinality: usize,
}

impl ExactDataset {
    /// Materializes a validated column-major continuous dataset from any [`RowBlockView`].
    pub(crate) fn from_block(
        view: RowBlockView<'_>,
        feature_kinds: Option<&[FeatureKind]>,
        enable_presort: bool,
        pool: &ThreadPool,
        context: &'static str,
    ) -> Result<Self> {
        let n_rows = view.n_rows();
        let n_cols = view.n_cols();
        if n_rows == 0 || n_cols == 0 {
            return Err(ArborError::InvalidData {
                context,
                reason: format!("dataset must be non-empty, got ({n_rows}, {n_cols})"),
            });
        }
        let kinds = match feature_kinds {
            Some(k) => {
                validate_feature_kinds(k, n_cols)?;
                k.to_vec()
            }
            None => vec![FeatureKind::Numerical; n_cols],
        };

        // Upfront ±inf validation at lexicographically earliest `(row, col)`.
        validate_row_block_no_inf(view, Some(pool), context)?;

        let total_cells = n_rows
            .checked_mul(n_cols)
            .ok_or_else(|| ArborError::InvalidData {
                context,
                reason: "matrix cell count overflows usize".to_string(),
            })?;

        let storage = match view {
            RowBlockView::RowMajorF32(v) => {
                let data = v.data();
                let mut col_keys = vec![0u32; total_cells];
                let active_t = pool
                    .num_threads()
                    .min(n_cols)
                    .min(total_cells / MIN_EXACT_TRANSPOSE_CELLS_PER_THREAD)
                    .max(1);
                if active_t <= 1 {
                    const TILE_R: usize = 64;
                    let mut r0 = 0usize;
                    while r0 < n_rows {
                        let r_end = (r0 + TILE_R).min(n_rows);
                        for c in 0..n_cols {
                            let col_dst = &mut col_keys[c * n_rows..(c + 1) * n_rows];
                            for r in r0..r_end {
                                col_dst[r] = f32_to_order_key(data[r * n_cols + c]);
                            }
                        }
                        r0 = r_end;
                    }
                } else {
                    type ChunkSlot<'a> = Mutex<Option<(usize, usize, &'a mut [u32])>>;
                    let mut slots: Vec<ChunkSlot<'_>> = Vec::with_capacity(active_t);
                    let base = n_cols / active_t;
                    let rem = n_cols % active_t;
                    let mut rest = col_keys.as_mut_slice();
                    let mut c_cur = 0usize;
                    for tid in 0..active_t {
                        let c_cnt = base + usize::from(tid < rem);
                        let (mine, tail) = rest.split_at_mut(c_cnt * n_rows);
                        rest = tail;
                        slots.push(Mutex::new(Some((c_cur, c_cnt, mine))));
                        c_cur += c_cnt;
                    }
                    pool.broadcast_up_to(active_t, |tid, _| {
                        if let Some(cell) = slots.get(tid)
                            && let Some((c_start, c_cnt, dst)) = cell
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner)
                                .take()
                        {
                            const TILE_R: usize = 64;
                            let mut r0 = 0usize;
                            while r0 < n_rows {
                                let r_end = (r0 + TILE_R).min(n_rows);
                                for lc in 0..c_cnt {
                                    let c = c_start + lc;
                                    let col_dst = &mut dst[lc * n_rows..(lc + 1) * n_rows];
                                    for r in r0..r_end {
                                        col_dst[r] = f32_to_order_key(data[r * n_cols + c]);
                                    }
                                }
                                r0 = r_end;
                            }
                        }
                    });
                }
                ExactColStorage::F32(col_keys)
            }
            RowBlockView::RowMajorF64(v) => {
                let data = v.data();
                let mut col_values = vec![0.0_f64; total_cells];
                let active_t = pool
                    .num_threads()
                    .min(n_cols)
                    .min(total_cells / MIN_EXACT_TRANSPOSE_CELLS_PER_THREAD)
                    .max(1);
                if active_t <= 1 {
                    const TILE_R: usize = 64;
                    let mut r0 = 0usize;
                    while r0 < n_rows {
                        let r_end = (r0 + TILE_R).min(n_rows);
                        for c in 0..n_cols {
                            let col_dst = &mut col_values[c * n_rows..(c + 1) * n_rows];
                            for r in r0..r_end {
                                col_dst[r] = canonicalize_f64(data[r * n_cols + c]);
                            }
                        }
                        r0 = r_end;
                    }
                } else {
                    type ChunkSlot<'a> = Mutex<Option<(usize, usize, &'a mut [f64])>>;
                    let mut slots: Vec<ChunkSlot<'_>> = Vec::with_capacity(active_t);
                    let base = n_cols / active_t;
                    let rem = n_cols % active_t;
                    let mut rest = col_values.as_mut_slice();
                    let mut c_cur = 0usize;
                    for tid in 0..active_t {
                        let c_cnt = base + usize::from(tid < rem);
                        let (mine, tail) = rest.split_at_mut(c_cnt * n_rows);
                        rest = tail;
                        slots.push(Mutex::new(Some((c_cur, c_cnt, mine))));
                        c_cur += c_cnt;
                    }
                    pool.broadcast_up_to(active_t, |tid, _| {
                        if let Some(cell) = slots.get(tid)
                            && let Some((c_start, c_cnt, dst)) = cell
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner)
                                .take()
                        {
                            const TILE_R: usize = 64;
                            let mut r0 = 0usize;
                            while r0 < n_rows {
                                let r_end = (r0 + TILE_R).min(n_rows);
                                for lc in 0..c_cnt {
                                    let c = c_start + lc;
                                    let col_dst = &mut dst[lc * n_rows..(lc + 1) * n_rows];
                                    for r in r0..r_end {
                                        col_dst[r] = canonicalize_f64(data[r * n_cols + c]);
                                    }
                                }
                                r0 = r_end;
                            }
                        }
                    });
                }
                ExactColStorage::F64(col_values)
            }
            RowBlockView::ColMajorF32(v) => {
                let mut col_keys = vec![0u32; total_cells];
                for c in 0..n_cols {
                    let src = v.col(c)?;
                    let dst = &mut col_keys[c * n_rows..(c + 1) * n_rows];
                    for r in 0..n_rows {
                        dst[r] = f32_to_order_key(src[r]);
                    }
                }
                ExactColStorage::F32(col_keys)
            }
            RowBlockView::ColMajorF64(v) => {
                let mut col_values = vec![0.0_f64; total_cells];
                for c in 0..n_cols {
                    let src = v.col(c)?;
                    let dst = &mut col_values[c * n_rows..(c + 1) * n_rows];
                    for r in 0..n_rows {
                        dst[r] = canonicalize_f64(src[r]);
                    }
                }
                ExactColStorage::F64(col_values)
            }
            RowBlockView::CsrF32(v) => {
                let mut col_keys = vec![F32_ORDER_KEY_ZERO; total_cells];
                for r in 0..n_rows {
                    let (cols, vals) = v.row(r)?;
                    for (&c, &val) in cols.iter().zip(vals.iter()) {
                        col_keys[(c as usize) * n_rows + r] = f32_to_order_key(val);
                    }
                }
                ExactColStorage::F32(col_keys)
            }
            RowBlockView::CsrF64(v) => {
                let mut col_values = vec![0.0_f64; total_cells];
                for r in 0..n_rows {
                    let (cols, vals) = v.row(r)?;
                    for (&c, &val) in cols.iter().zip(vals.iter()) {
                        col_values[(c as usize) * n_rows + r] = canonicalize_f64(val);
                    }
                }
                ExactColStorage::F64(col_values)
            }
        };

        // Validate categorical columns (earliest `(row, col)` order), detect missingness & triviality.
        let mut cat_codes: Vec<Option<Vec<u32>>> = vec![None; n_cols];
        let mut max_cat_cardinality = 0usize;
        let has_any_cat = kinds
            .iter()
            .any(|k| matches!(k, FeatureKind::Categorical { .. }));
        if has_any_cat {
            for (c, &kind) in kinds.iter().enumerate() {
                if let FeatureKind::Categorical { cardinality } = kind {
                    cat_codes[c] = Some(vec![u32::MAX; n_rows]);
                    max_cat_cardinality = max_cat_cardinality.max(cardinality as usize);
                }
            }
            for r in 0..n_rows {
                for (c, &kind) in kinds.iter().enumerate() {
                    if let FeatureKind::Categorical { cardinality } = kind {
                        let v = match &storage {
                            ExactColStorage::F32(keys) => order_key_to_f64(keys[c * n_rows + r]),
                            ExactColStorage::F64(vals) => vals[c * n_rows + r],
                        };
                        if !v.is_nan() {
                            if v < 0.0 || v.fract() != 0.0 || v >= f64::from(cardinality) {
                                return Err(ArborError::InvalidData {
                                    context,
                                    reason: format!(
                                        "categorical feature {c} at row {r} requires integer in 0..{cardinality}, got {v}"
                                    ),
                                });
                            }
                            if let Some(codes) = cat_codes[c].as_mut() {
                                codes[r] = v as u32;
                            }
                        }
                    }
                }
            }
        }

        let mut has_missing_col = vec![false; n_cols];
        let mut non_trivial_features = Vec::with_capacity(n_cols);
        match &storage {
            ExactColStorage::F32(keys) => {
                for c in 0..n_cols {
                    let col = &keys[c * n_rows..(c + 1) * n_rows];
                    let mut first_fin: Option<u32> = None;
                    let mut has_two_fin = false;
                    let mut has_nan = false;
                    for &k in col {
                        if k == F32_ORDER_KEY_NAN {
                            has_nan = true;
                        } else {
                            match first_fin {
                                None => first_fin = Some(k),
                                Some(k0) if k != k0 => has_two_fin = true,
                                _ => {}
                            }
                        }
                    }
                    has_missing_col[c] = has_nan;
                    if has_two_fin || (has_nan && first_fin.is_some()) {
                        non_trivial_features.push(c as u32);
                    }
                }
            }
            ExactColStorage::F64(vals) => {
                for c in 0..n_cols {
                    let col = &vals[c * n_rows..(c + 1) * n_rows];
                    let mut first_fin: Option<f64> = None;
                    let mut has_two_fin = false;
                    let mut has_nan = false;
                    for &v in col {
                        if v.is_nan() {
                            has_nan = true;
                        } else {
                            match first_fin {
                                None => first_fin = Some(v),
                                Some(v0) if v != v0 => has_two_fin = true,
                                _ => {}
                            }
                        }
                    }
                    has_missing_col[c] = has_nan;
                    if has_two_fin || (has_nan && first_fin.is_some()) {
                        non_trivial_features.push(c as u32);
                    }
                }
            }
        }

        // Build shared presorted finite row indices only when enabled and within budget,
        // sizing worker threads proportionally to total column-sort work.
        let num_presort_cols = kinds
            .iter()
            .filter(|&&k| matches!(k, FeatureKind::Numerical))
            .count();
        let is_f32_storage = matches!(storage, ExactColStorage::F32(_));
        let presort_elem_bytes = if is_f32_storage {
            core::mem::size_of::<u64>()
        } else {
            core::mem::size_of::<u32>()
        };
        let use_presort = enable_presort
            && num_presort_cols > 0
            && n_rows >= MIN_PRESORT_ROWS
            && total_cells
                .checked_mul(presort_elem_bytes)
                .is_some_and(|bytes| bytes <= MAX_PRESORT_BYTES);

        let (presorted_finite_rows, presorted_finite_pairs_f32, presorted_offsets) = if use_presort
        {
            let per_col_work = exact_feature_sort_work(is_f32_storage, n_rows, n_rows, false);
            let total_presort_work = num_presort_cols.saturating_mul(per_col_work);
            let presort_threads = pool
                .num_threads()
                .min(num_presort_cols)
                .min(total_presort_work / MIN_EXACT_PRESORT_WORK_PER_THREAD)
                .max(1);

            if presort_threads <= 1 {
                let mut offsets = Vec::with_capacity(n_cols + 1);
                offsets.push(0usize);
                match &storage {
                    ExactColStorage::F32(keys) => {
                        let mut flat_u64 =
                            Vec::with_capacity(num_presort_cols.saturating_mul(n_rows));
                        let mut packed = Vec::with_capacity(n_rows);
                        let mut tmp = vec![0u64; n_rows];
                        for (c, &kind) in kinds.iter().enumerate() {
                            if matches!(kind, FeatureKind::Numerical) {
                                let col = &keys[c * n_rows..(c + 1) * n_rows];
                                packed.clear();
                                for (r, &k) in col.iter().enumerate() {
                                    if k != F32_ORDER_KEY_NAN {
                                        packed.push((u64::from(k) << 32) | (r as u64));
                                    }
                                }
                                let n_fin = packed.len();
                                let sorted =
                                    sort_packed_u64_by_hi32(&mut packed, &mut tmp[..n_fin]);
                                flat_u64.extend_from_slice(sorted);
                            }
                            offsets.push(flat_u64.len());
                        }
                        (Vec::new(), flat_u64, offsets)
                    }
                    ExactColStorage::F64(vals) => {
                        let mut flat = Vec::with_capacity(num_presort_cols.saturating_mul(n_rows));
                        let mut pairs = Vec::with_capacity(n_rows);
                        for (c, &kind) in kinds.iter().enumerate() {
                            if matches!(kind, FeatureKind::Numerical) {
                                let col = &vals[c * n_rows..(c + 1) * n_rows];
                                pairs.clear();
                                for (r, &v) in col.iter().enumerate() {
                                    if !v.is_nan() {
                                        pairs.push(ValPos {
                                            val: v,
                                            local_pos: r as u32,
                                        });
                                    }
                                }
                                pairs.sort_unstable_by(|a, b| {
                                    a.val
                                        .total_cmp(&b.val)
                                        .then_with(|| a.local_pos.cmp(&b.local_pos))
                                });
                                flat.extend(pairs.iter().map(|vp| vp.local_pos));
                            }
                            offsets.push(flat.len());
                        }
                        (flat, Vec::new(), offsets)
                    }
                }
            } else {
                match &storage {
                    ExactColStorage::F32(keys) => {
                        let per_col_slots: Vec<Mutex<Vec<u64>>> =
                            (0..n_cols).map(|_| Mutex::new(Vec::new())).collect();
                        let next_col = AtomicUsize::new(0);
                        pool.broadcast_up_to(presort_threads, |_tid, _| {
                            let mut packed = Vec::with_capacity(n_rows);
                            let mut tmp = vec![0u64; n_rows];
                            loop {
                                let c = next_col.fetch_add(1, AtomicOrdering::Relaxed);
                                if c >= n_cols {
                                    break;
                                }
                                if !matches!(kinds[c], FeatureKind::Numerical) {
                                    continue;
                                }
                                let col = &keys[c * n_rows..(c + 1) * n_rows];
                                packed.clear();
                                for (r, &k) in col.iter().enumerate() {
                                    if k != F32_ORDER_KEY_NAN {
                                        packed.push((u64::from(k) << 32) | (r as u64));
                                    }
                                }
                                let n_fin = packed.len();
                                let sorted =
                                    sort_packed_u64_by_hi32(&mut packed, &mut tmp[..n_fin]);
                                *per_col_slots[c]
                                    .lock()
                                    .unwrap_or_else(std::sync::PoisonError::into_inner) =
                                    sorted.to_vec();
                            }
                        });
                        let mut offsets = Vec::with_capacity(n_cols + 1);
                        offsets.push(0usize);
                        let mut total_len = 0usize;
                        let mut cols_vec = Vec::with_capacity(n_cols);
                        for slot in per_col_slots {
                            let v = slot
                                .into_inner()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            total_len += v.len();
                            offsets.push(total_len);
                            cols_vec.push(v);
                        }
                        let mut flat_u64 = Vec::with_capacity(total_len);
                        for v in cols_vec {
                            flat_u64.extend_from_slice(&v);
                        }
                        (Vec::new(), flat_u64, offsets)
                    }
                    ExactColStorage::F64(vals) => {
                        let per_col_slots: Vec<Mutex<Vec<u32>>> =
                            (0..n_cols).map(|_| Mutex::new(Vec::new())).collect();
                        let next_col = AtomicUsize::new(0);
                        pool.broadcast_up_to(presort_threads, |_tid, _| {
                            let mut pairs = Vec::with_capacity(n_rows);
                            loop {
                                let c = next_col.fetch_add(1, AtomicOrdering::Relaxed);
                                if c >= n_cols {
                                    break;
                                }
                                if !matches!(kinds[c], FeatureKind::Numerical) {
                                    continue;
                                }
                                let col = &vals[c * n_rows..(c + 1) * n_rows];
                                pairs.clear();
                                for (r, &v) in col.iter().enumerate() {
                                    if !v.is_nan() {
                                        pairs.push(ValPos {
                                            val: v,
                                            local_pos: r as u32,
                                        });
                                    }
                                }
                                pairs.sort_unstable_by(|a, b| {
                                    a.val
                                        .total_cmp(&b.val)
                                        .then_with(|| a.local_pos.cmp(&b.local_pos))
                                });
                                let rows: Vec<u32> = pairs.iter().map(|vp| vp.local_pos).collect();
                                *per_col_slots[c]
                                    .lock()
                                    .unwrap_or_else(std::sync::PoisonError::into_inner) = rows;
                            }
                        });
                        let mut offsets = Vec::with_capacity(n_cols + 1);
                        offsets.push(0usize);
                        let mut total_len = 0usize;
                        let mut cols_vec = Vec::with_capacity(n_cols);
                        for slot in per_col_slots {
                            let v = slot
                                .into_inner()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            total_len += v.len();
                            offsets.push(total_len);
                            cols_vec.push(v);
                        }
                        let mut flat = Vec::with_capacity(total_len);
                        for v in cols_vec {
                            flat.extend_from_slice(&v);
                        }
                        (flat, Vec::new(), offsets)
                    }
                }
            }
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };

        Ok(Self {
            n_rows,
            n_cols,
            feature_kinds: kinds,
            storage,
            cat_codes,
            has_missing_col,
            non_trivial_features,
            presorted_finite_rows,
            presorted_finite_pairs_f32,
            presorted_offsets,
            max_cat_cardinality,
        })
    }

    #[inline]
    fn is_f32(&self) -> bool {
        matches!(self.storage, ExactColStorage::F32(_))
    }

    #[inline]
    fn col_slice_f32(&self, col: usize) -> &[u32] {
        match &self.storage {
            ExactColStorage::F32(keys) => &keys[col * self.n_rows..(col + 1) * self.n_rows],
            ExactColStorage::F64(_) => &[],
        }
    }

    #[inline]
    fn col_slice_f64(&self, col: usize) -> &[f64] {
        match &self.storage {
            ExactColStorage::F64(vals) => &vals[col * self.n_rows..(col + 1) * self.n_rows],
            ExactColStorage::F32(_) => &[],
        }
    }

    #[inline]
    fn value_f64(&self, col: usize, row: usize) -> f64 {
        match &self.storage {
            ExactColStorage::F32(keys) => order_key_to_f64(keys[col * self.n_rows + row]),
            ExactColStorage::F64(vals) => vals[col * self.n_rows + row],
        }
    }

    #[inline]
    fn can_use_presort_for_node(&self, m: usize, is_monotone: bool) -> bool {
        if !is_monotone || self.presorted_offsets.is_empty() {
            return false;
        }
        let log2_m = (m.max(2).ilog2()) as usize;
        m.saturating_mul(log2_m) >= self.n_rows
    }

    /// Populates `finite_local_order`, `sorted_values`, `distinct_cut_ends`, and
    /// `missing_local_positions` for numerical column `col` with zero heap allocations
    /// (used by custom [`ExactSplitRule`] builders).
    #[allow(clippy::too_many_arguments)]
    fn extract_sorted_numerical(
        &self,
        col: usize,
        structure_rows: &[u32],
        sort_u64: &mut Vec<u64>,
        radix_tmp: &mut [u64],
        sort_buf: &mut Vec<ValPos>,
        finite_local_order: &mut Vec<u32>,
        sorted_values: &mut Vec<f64>,
        distinct_cut_ends: &mut Vec<u32>,
        missing_local_positions: &mut Vec<u32>,
    ) {
        finite_local_order.clear();
        sorted_values.clear();
        distinct_cut_ends.clear();
        missing_local_positions.clear();

        match &self.storage {
            ExactColStorage::F32(keys) => {
                let col_keys = &keys[col * self.n_rows..(col + 1) * self.n_rows];
                sort_u64.clear();
                if self.has_missing_col[col] {
                    for (pos, &r) in structure_rows.iter().enumerate() {
                        let k = col_keys[r as usize];
                        if k == F32_ORDER_KEY_NAN {
                            missing_local_positions.push(pos as u32);
                        } else {
                            sort_u64.push((u64::from(k) << 32) | (pos as u64));
                        }
                    }
                } else {
                    for (pos, &r) in structure_rows.iter().enumerate() {
                        let k = col_keys[r as usize];
                        sort_u64.push((u64::from(k) << 32) | (pos as u64));
                    }
                }
                let sorted = sort_packed_u64_by_hi32(sort_u64.as_mut_slice(), radix_tmp);
                if !sorted.is_empty() {
                    let mut prev_k = (sorted[0] >> 32) as u32;
                    let mut prev_v = f64::from(order_key_to_f32(prev_k));
                    sorted_values.push(prev_v);
                    finite_local_order.push(sorted[0] as u32);
                    for (i, &packed) in sorted.iter().enumerate().skip(1) {
                        let k = (packed >> 32) as u32;
                        if k != prev_k {
                            distinct_cut_ends.push(i as u32);
                            prev_k = k;
                            prev_v = f64::from(order_key_to_f32(k));
                        }
                        sorted_values.push(prev_v);
                        finite_local_order.push(packed as u32);
                    }
                }
            }
            ExactColStorage::F64(vals) => {
                let col_vals = &vals[col * self.n_rows..(col + 1) * self.n_rows];
                sort_buf.clear();
                for (pos, &r) in structure_rows.iter().enumerate() {
                    let v = col_vals[r as usize];
                    if v.is_nan() {
                        missing_local_positions.push(pos as u32);
                    } else {
                        sort_buf.push(ValPos {
                            val: v,
                            local_pos: pos as u32,
                        });
                    }
                }
                sort_buf.sort_unstable_by(|a, b| {
                    a.val
                        .total_cmp(&b.val)
                        .then_with(|| a.local_pos.cmp(&b.local_pos))
                });
                for vp in sort_buf.iter() {
                    sorted_values.push(vp.val);
                    finite_local_order.push(vp.local_pos);
                }
                let n_fin = sorted_values.len();
                for i in 1..n_fin {
                    if sorted_values[i - 1] < sorted_values[i] {
                        distinct_cut_ends.push(i as u32);
                    }
                }
            }
        }
    }
}

/// Encodes a complement-aware raw categorical bitset directly over raw category IDs `0..card`.
fn encode_exact_cat_bitset(
    left_bitset: &[u64],
    cat_words: usize,
    default_left: bool,
    out_bitsets: &mut Vec<u64>,
) -> Result<(u32, u16)> {
    const CTX: &str = "encode_exact_cat_bitset";
    let mut max_cat: Option<usize> = None;
    for (w_idx, &word) in left_bitset.iter().enumerate().take(cat_words) {
        if word != 0 {
            let hi_bit = 63 - word.leading_zeros() as usize;
            max_cat = Some((w_idx << 6) + hi_bit);
        }
    }
    let max_cat_id = max_cat.unwrap_or(0) as u32;
    if max_cat_id > MAX_RAW_CAT_BITSET_ID {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!(
                "raw category ID {max_cat_id} exceeds maximum FlatTree bitset category ID {MAX_RAW_CAT_BITSET_ID}"
            ),
        });
    }
    let num_words = if default_left {
        cat_words.max(1)
    } else {
        ((max_cat_id as usize) >> 6) + 1
    };
    let num_words_u16 = u16::try_from(num_words).map_err(|_| ArborError::InvalidData {
        context: CTX,
        reason: format!("categorical bitset word count {num_words} exceeds u16::MAX"),
    })?;
    let start = out_bitsets.len();
    let offset = u32::try_from(start).map_err(|_| ArborError::InvalidData {
        context: CTX,
        reason: format!("cat_bitsets offset {start} exceeds u32::MAX"),
    })?;
    let end = start
        .checked_add(num_words)
        .filter(|&e| u32::try_from(e).is_ok())
        .ok_or_else(|| ArborError::InvalidData {
            context: CTX,
            reason: format!("cat_bitsets end ({start} + {num_words}) exceeds u32::MAX"),
        })?;
    out_bitsets.resize(end, 0u64);
    let dst = &mut out_bitsets[start..end];
    if !default_left {
        dst.copy_from_slice(&left_bitset[..num_words]);
    } else {
        // Complement-aware: unseen categories follow `default_left == true` (bit == 1),
        // only active right-side categories have bit == 0.
        dst.copy_from_slice(&left_bitset[..num_words]);
    }
    Ok((offset, num_words_u16))
}

#[inline]
fn set_bit(words: &mut [u64], idx: usize) {
    words[idx >> 6] |= 1u64 << (idx & 63);
}

// ============================================================================
// #10 Built-In Exact Numeric & Categorical Forest Engine
// ============================================================================

#[derive(Clone, Copy, Debug)]
struct ExactSplitCandidate {
    feature: u32,
    gain: f64,
    is_categorical: bool,
    threshold: f64,
    default_left: bool,
    cat_words: u16,
}

#[inline]
fn is_better_exact_cand(
    cand: &ExactSplitCandidate,
    cand_bs: &[u64],
    best: &ExactSplitCandidate,
    best_bs: &[u64],
) -> bool {
    if cand.gain != best.gain {
        return cand.gain > best.gain;
    }
    if cand.feature != best.feature {
        return cand.feature < best.feature;
    }
    if !cand.is_categorical && !best.is_categorical {
        match cand.threshold.total_cmp(&best.threshold) {
            Ordering::Less => return true,
            Ordering::Greater => return false,
            Ordering::Equal => {}
        }
    } else if cand.is_categorical != best.is_categorical {
        return !cand.is_categorical;
    }
    if cand.default_left != best.default_left {
        return cand.default_left;
    }
    if cand.is_categorical && best.is_categorical {
        return cand_bs < best_bs;
    }
    false
}

#[inline]
fn is_better_exact_fallback(
    bal: f64,
    cand: &ExactSplitCandidate,
    cand_bs: &[u64],
    best_bal: f64,
    best: &ExactSplitCandidate,
    best_bs: &[u64],
) -> bool {
    if bal != best_bal {
        return bal > best_bal;
    }
    if cand.feature != best.feature {
        return cand.feature < best.feature;
    }
    if !cand.is_categorical && !best.is_categorical {
        match cand.threshold.total_cmp(&best.threshold) {
            Ordering::Less => return true,
            Ordering::Greater => return false,
            Ordering::Equal => {}
        }
    }
    if cand.default_left != best.default_left {
        return cand.default_left;
    }
    if cand.is_categorical && best.is_categorical {
        return cand_bs < best_bs;
    }
    false
}

#[derive(Clone, Copy, Debug, Default)]
struct ScalarGroupF32 {
    key: u32,
    pref_n: u32,
    grp_g: f64,
    pref_g: f64,
}

#[derive(Clone, Debug)]
struct ExactFeatureScratch {
    sort_u64: Vec<u64>,
    radix_tmp: Vec<u64>,
    sort_buf: Vec<ValPos>,
    scalar_groups_f32: Vec<ScalarGroupF32>,
    // Tie-group prefix/suffix buffers (zero subtraction cancellation!).
    grp_key: Vec<u32>,
    grp_val: Vec<f64>,
    grp_cnt: Vec<u32>,
    grp_g: Vec<f64>,
    grp_w: Vec<f64>,
    pref_g: Vec<f64>,
    pref_w: Vec<f64>,
    suf_cnt: Vec<u32>,
    suf_g: Vec<f64>,
    suf_w: Vec<f64>,
    // Multiclass tie-group buffers (`max_groups * K`).
    grp_single_cls: Vec<u16>,
    grp_mc_cw: Vec<f64>,
    suf_mc_cw: Vec<f64>,
    mc_pref_cw: Vec<f64>,
    mc_right_cw: Vec<f64>,
    mc_miss_cw: Vec<f64>,
    mc_trial_cw: Vec<f64>,
    mc_peak_pref_cw: Vec<f64>,
    mc_fin_cnt: Vec<u32>,
    mc_miss_cnt: Vec<u32>,
    mc_left_cnt: Vec<u32>,
    mc_right_cnt: Vec<u32>,
    mc_peak_left_cnt: Vec<u32>,
    mc_left_xlnx: Vec<f64>,
    mc_right_xlnx: Vec<f64>,
    mc_left_miss_xlnx: Vec<f64>,
    mc_right_miss_xlnx: Vec<f64>,
    entropy_survivors: Vec<(usize, f64)>,
    // Raw categorical accumulator buffers (`len == max_cat_cardinality`).
    cat_cnt: Vec<u32>,
    cat_g: Vec<f64>,
    cat_w: Vec<f64>,
    cat_mc_cw: Vec<f64>,
    active_cats: Vec<u32>,
    cat_order: Vec<(f64, u32)>,
    et_subset_mask: Vec<u64>,
    cand_cat_bs: Vec<u64>,
    best_cat_bs: Vec<u64>,
    fb_cat_bs: Vec<u64>,
    best: Option<ExactSplitCandidate>,
    fallback: Option<(f64, ExactSplitCandidate)>,
}

impl ExactFeatureScratch {
    fn new(
        max_node_samples: usize,
        max_cat_cardinality: usize,
        num_classes: usize,
        is_f32: bool,
    ) -> Self {
        let m = max_node_samples.max(1);
        let is_mc = num_classes >= 3;
        let mc_k = if is_mc { num_classes } else { 0 };
        let cat_words = max_cat_cardinality.max(1).div_ceil(64).max(1);
        let cat_suf_cap = max_cat_cardinality.max(if is_mc { m } else { 1 });
        Self {
            sort_u64: if is_f32 { vec![0u64; m] } else { Vec::new() },
            radix_tmp: if is_f32 { vec![0u64; m] } else { Vec::new() },
            sort_buf: if is_f32 {
                Vec::new()
            } else {
                Vec::with_capacity(m)
            },
            scalar_groups_f32: if is_f32 && !is_mc {
                vec![ScalarGroupF32::default(); m]
            } else {
                Vec::new()
            },
            grp_key: if is_f32 && is_mc {
                Vec::with_capacity(m)
            } else {
                Vec::new()
            },
            grp_val: if is_f32 {
                Vec::new()
            } else {
                Vec::with_capacity(m)
            },
            grp_cnt: Vec::with_capacity(m),
            grp_g: if is_f32 && !is_mc {
                Vec::new()
            } else {
                Vec::with_capacity(m)
            },
            grp_w: Vec::with_capacity(m),
            pref_g: if is_f32 {
                Vec::new()
            } else {
                Vec::with_capacity(m)
            },
            pref_w: Vec::with_capacity(m),
            suf_cnt: vec![0u32; cat_suf_cap],
            suf_g: vec![0.0_f64; cat_suf_cap],
            suf_w: vec![0.0_f64; cat_suf_cap],
            grp_single_cls: if is_mc {
                Vec::with_capacity(m)
            } else {
                Vec::new()
            },
            grp_mc_cw: if is_mc {
                vec![0.0_f64; m * mc_k]
            } else {
                Vec::new()
            },
            suf_mc_cw: if is_mc {
                vec![0.0_f64; m * mc_k]
            } else {
                Vec::new()
            },
            mc_pref_cw: vec![0.0_f64; mc_k],
            mc_right_cw: vec![0.0_f64; mc_k],
            mc_miss_cw: vec![0.0_f64; mc_k],
            mc_trial_cw: vec![0.0_f64; mc_k],
            mc_peak_pref_cw: vec![0.0_f64; mc_k],
            mc_fin_cnt: vec![0u32; mc_k],
            mc_miss_cnt: vec![0u32; mc_k],
            mc_left_cnt: vec![0u32; mc_k],
            mc_right_cnt: vec![0u32; mc_k],
            mc_peak_left_cnt: vec![0u32; mc_k],
            mc_left_xlnx: vec![0.0_f64; mc_k],
            mc_right_xlnx: vec![0.0_f64; mc_k],
            mc_left_miss_xlnx: vec![0.0_f64; mc_k],
            mc_right_miss_xlnx: vec![0.0_f64; mc_k],
            entropy_survivors: if is_mc {
                Vec::with_capacity(m.saturating_mul(2).saturating_add(2))
            } else {
                Vec::new()
            },
            cat_cnt: vec![0u32; max_cat_cardinality],
            cat_g: vec![0.0_f64; max_cat_cardinality],
            cat_w: vec![0.0_f64; max_cat_cardinality],
            cat_mc_cw: if is_mc {
                vec![0.0_f64; max_cat_cardinality * mc_k]
            } else {
                Vec::new()
            },
            active_cats: Vec::with_capacity(max_cat_cardinality),
            cat_order: Vec::with_capacity(max_cat_cardinality),
            et_subset_mask: vec![0u64; cat_words],
            cand_cat_bs: vec![0u64; cat_words],
            best_cat_bs: vec![0u64; cat_words],
            fb_cat_bs: vec![0u64; cat_words],
            best: None,
            fallback: None,
        }
    }

    #[inline]
    fn reset_node(&mut self) {
        self.best = None;
        self.fallback = None;
    }

    #[inline]
    fn winner(&self) -> Option<ExactSplitCandidate> {
        self.best.or_else(|| self.fallback.map(|(_, c)| c))
    }

    #[inline]
    fn winner_cat_bs(&self) -> &[u64] {
        if let Some(b) = self.best {
            if b.is_categorical {
                return &self.best_cat_bs[..usize::from(b.cat_words)];
            }
            return &[];
        }
        if let Some((_, fb)) = self.fallback
            && fb.is_categorical
        {
            return &self.fb_cat_bs[..usize::from(fb.cat_words)];
        }
        &[]
    }

    #[inline]
    fn try_accept_num(
        &mut self,
        cand: ExactSplitCandidate,
        w_l: f64,
        w_r: f64,
        min_imp: f64,
        allow_fb: bool,
    ) {
        if cand.gain.is_finite() && cand.gain > min_imp {
            let replace = match self.best {
                None => true,
                Some(best) => is_better_exact_cand(&cand, &[], &best, &[]),
            };
            if replace {
                self.best = Some(cand);
            }
            return;
        }
        if self.best.is_none() && allow_fb && w_l > 0.0 && w_r > 0.0 {
            let bal = w_l.min(w_r);
            let fb_cand = ExactSplitCandidate { gain: 0.0, ..cand };
            let replace = match self.fallback {
                None => true,
                Some((best_bal, best_fb)) => {
                    is_better_exact_fallback(bal, &fb_cand, &[], best_bal, &best_fb, &[])
                }
            };
            if replace {
                self.fallback = Some((bal, fb_cand));
            }
        }
    }

    #[inline]
    fn try_accept_cat(
        &mut self,
        cand: ExactSplitCandidate,
        cat_words: usize,
        w_l: f64,
        w_r: f64,
        min_imp: f64,
        allow_fb: bool,
    ) {
        if cand.gain.is_finite() && cand.gain > min_imp {
            let replace = match self.best {
                None => true,
                Some(best) => {
                    let bw = usize::from(best.cat_words);
                    is_better_exact_cand(
                        &cand,
                        &self.cand_cat_bs[..cat_words],
                        &best,
                        &self.best_cat_bs[..bw],
                    )
                }
            };
            if replace {
                self.best_cat_bs[..cat_words].copy_from_slice(&self.cand_cat_bs[..cat_words]);
                self.best = Some(cand);
            }
            return;
        }
        if self.best.is_none() && allow_fb && w_l > 0.0 && w_r > 0.0 {
            let bal = w_l.min(w_r);
            let fb_cand = ExactSplitCandidate { gain: 0.0, ..cand };
            let replace = match self.fallback {
                None => true,
                Some((best_bal, best_fb)) => {
                    let bw = usize::from(best_fb.cat_words);
                    is_better_exact_fallback(
                        bal,
                        &fb_cand,
                        &self.cand_cat_bs[..cat_words],
                        best_bal,
                        &best_fb,
                        &self.fb_cat_bs[..bw],
                    )
                }
            };
            if replace {
                self.fb_cat_bs[..cat_words].copy_from_slice(&self.cand_cat_bs[..cat_words]);
                self.fallback = Some((bal, fb_cand));
            }
        }
    }

    fn merge_from(&mut self, other: &ExactFeatureScratch) {
        if let Some(cand) = other.best {
            let cw = usize::from(cand.cat_words);
            let replace = match self.best {
                None => true,
                Some(best) => {
                    let bw = usize::from(best.cat_words);
                    is_better_exact_cand(
                        &cand,
                        &other.best_cat_bs[..cw],
                        &best,
                        &self.best_cat_bs[..bw],
                    )
                }
            };
            if replace {
                if cand.is_categorical {
                    self.best_cat_bs[..cw].copy_from_slice(&other.best_cat_bs[..cw]);
                }
                self.best = Some(cand);
            }
        }
        if self.best.is_none()
            && let Some((bal, cand)) = other.fallback
        {
            let cw = usize::from(cand.cat_words);
            let replace = match self.fallback {
                None => true,
                Some((best_bal, best_fb)) => {
                    let bw = usize::from(best_fb.cat_words);
                    is_better_exact_fallback(
                        bal,
                        &cand,
                        &other.fb_cat_bs[..cw],
                        best_bal,
                        &best_fb,
                        &self.fb_cat_bs[..bw],
                    )
                }
            };
            if replace {
                if cand.is_categorical {
                    self.fb_cat_bs[..cw].copy_from_slice(&other.fb_cat_bs[..cw]);
                }
                self.fallback = Some((bal, cand));
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct ExactBuildNode {
    is_leaf: bool,
    is_categorical: bool,
    default_left: bool,
    feature: u32,
    threshold: f64,
    cat_bitset_offset: u32,
    cat_bitset_words: u16,
    left_child: u32,
    right_child: u32,
    gain: f64,
    sum_grad: f64,
    sum_hess: f64,
    sample_count: u32,
    range_start: usize,
    range_len: usize,
}

#[derive(Clone, Copy, Debug)]
struct ExactDfsFrame {
    node_id: usize,
    start: usize,
    len: usize,
    depth: u32,
}

#[derive(Clone, Copy, Debug)]
struct ExactBfsEntry {
    build_id: usize,
    parent_bfs: u32,
    depth: u32,
}

/// Shared read-only context for exact built-in forest training.
struct ExactSharedContext {
    dataset: ExactDataset,
    task: ForestTask,
    spec: ForestTrainSpec,
    mtry: usize,
    n_draw: usize,
    n_struct: usize,
    n_est: usize,
    p_1: usize,
    p_2: usize,
    sampling: PreparedSamplingContext,
    y_bar_0: f64,
    targets_f64: Vec<f64>,
    /// Native `f64` centered gradient `w_i * (y_i - y_bar_0)` (regression) or `w_i * y_i` (binary).
    scalar_g: Vec<f64>,
    /// Native `f64` sample weight `w_i` (`1.0` when unweighted).
    weights_f64: Option<Vec<f64>>,
    labels: Option<Vec<u16>>,
    /// Precomputed `n * ln(n)` lookup table (`len == n_struct + 1`) for unweighted hard-label
    /// `Entropy` / `EntropyLn` classification when `n_struct <= MAX_EXACT_INT_XLNX_LEN`.
    unit_xlnx: Vec<f64>,
    max_leaves: usize,
    max_nodes: usize,
    cat_words_cap: usize,
}

impl ExactSharedContext {
    #[inline]
    fn num_classes(&self) -> usize {
        match self.task {
            ForestTask::Regression => 1,
            ForestTask::BinaryClassification(_) => 2,
            ForestTask::MulticlassClassification { num_classes, .. } => num_classes,
        }
    }
}

/// Pre-allocated per-worker exact tree workspace (strictly 0 heap allocs during tree loop).
struct ExactWorkerWorkspace {
    active_rows: Vec<u32>,
    scratch_rows: Vec<u32>,
    bag_counts: Vec<u32>,
    sampling_scratch: Option<SamplingScratch>,
    actual_est_len: usize,
    row_mult: Vec<u32>,
    row_mult_u8: Vec<u8>,
    feat_perm: Vec<u32>,
    dfs_stack: Vec<ExactDfsFrame>,
    build_nodes: Vec<ExactBuildNode>,
    build_cat_bitsets: Vec<u64>,
    mc_node_cw: Vec<f64>,
    bfs_queue: Vec<ExactBfsEntry>,
    feat_scratch: ExactFeatureScratch,
    // Compiled tree buffers (pre-allocated, cleared per tree).
    compiled_nodes: Vec<TreeNode>,
    compiled_stats: Vec<TreeNodeStat>,
    compiled_impurities: Vec<f64>,
    compiled_cat_bitsets: Vec<u64>,
    compiled_leaf_probs_scaled: Vec<f64>,
    compiled_leaf_probs_unscaled: Vec<f64>,
    compiled_leaf_unscaled_deltas: Vec<f64>,
    compiled_node_base_probs_scaled: Vec<f64>,
    compiled_leaf_ranges: Vec<(usize, usize)>,
    compiled_tree_mdi: Vec<f64>,
    compiled_num_leaves: u32,
    in_bag_tmp: Vec<u64>,
    // Honesty buffers.
    pool_p1: Vec<u32>,
    pool_p2: Vec<u32>,
    est_indices: Vec<u32>,
    est_leaf_ids: Vec<u32>,
    est_count: Vec<u32>,
    est_sum_grad: Vec<f64>,
    est_sum_hess: Vec<f64>,
    est_mc_cw: Vec<f64>,
    build_to_bfs_leaf: Vec<u32>,
    build_to_bfs_node: Vec<u32>,
    // Huygens regression impurity scratch.
    bfs_sse: Vec<f64>,
    bfs_delta: Vec<f64>,
    bfs_w: Vec<f64>,
}

impl ExactWorkerWorkspace {
    fn new(ctx: &ExactSharedContext) -> Self {
        let n_rows = ctx.dataset.n_rows;
        let n_cols = ctx.dataset.n_cols;
        let num_classes = ctx.num_classes();
        let is_mc = num_classes >= 3;
        let is_reg = ctx.task == ForestTask::Regression;
        let is_honest = ctx.spec.honesty.is_some();
        let max_nodes = ctx.max_nodes;
        let max_leaves = ctx.max_leaves;
        let in_bag_words = if ctx.spec.oob_score {
            n_rows.div_ceil(64)
        } else {
            0
        };

        let sampling_scratch = if ctx.sampling.is_default_uniform_unpaired() {
            None
        } else {
            Some(SamplingScratch::new(&ctx.sampling))
        };

        Self {
            active_rows: vec![0u32; ctx.n_struct.max(1)],
            scratch_rows: vec![0u32; ctx.n_struct.max(1)],
            bag_counts: vec![0u32; n_rows],
            sampling_scratch,
            actual_est_len: ctx.n_est,
            row_mult: vec![0u32; n_rows],
            row_mult_u8: vec![0u8; n_rows],
            feat_perm: ctx.dataset.non_trivial_features.clone(),
            dfs_stack: Vec::with_capacity((ctx.spec.max_depth as usize) + 2),
            build_nodes: Vec::with_capacity(max_nodes),
            build_cat_bitsets: Vec::with_capacity(ctx.cat_words_cap),
            mc_node_cw: if is_mc {
                vec![0.0_f64; max_nodes * num_classes]
            } else {
                Vec::new()
            },
            bfs_queue: Vec::with_capacity(max_nodes),
            feat_scratch: ExactFeatureScratch::new(
                ctx.n_struct,
                ctx.dataset.max_cat_cardinality,
                num_classes,
                ctx.dataset.is_f32(),
            ),
            compiled_nodes: Vec::with_capacity(max_nodes),
            compiled_stats: Vec::with_capacity(max_nodes),
            compiled_impurities: Vec::with_capacity(max_nodes),
            compiled_cat_bitsets: Vec::with_capacity(ctx.cat_words_cap),
            compiled_leaf_probs_scaled: if is_mc {
                Vec::with_capacity(max_leaves * num_classes)
            } else {
                Vec::new()
            },
            compiled_leaf_probs_unscaled: if is_mc && ctx.spec.oob_score {
                Vec::with_capacity(max_leaves * num_classes)
            } else {
                Vec::new()
            },
            compiled_leaf_unscaled_deltas: if !is_mc && ctx.spec.oob_score {
                Vec::with_capacity(max_leaves)
            } else {
                Vec::new()
            },
            compiled_node_base_probs_scaled: if is_mc {
                Vec::with_capacity(max_nodes * num_classes)
            } else {
                Vec::new()
            },
            compiled_leaf_ranges: if !is_honest && ctx.spec.leaf_membership {
                Vec::with_capacity(max_leaves)
            } else {
                Vec::new()
            },
            compiled_tree_mdi: vec![0.0_f64; n_cols],
            compiled_num_leaves: 0,
            in_bag_tmp: vec![0u64; in_bag_words],
            pool_p1: if is_honest {
                vec![0u32; ctx.p_1]
            } else {
                Vec::new()
            },
            pool_p2: if is_honest {
                vec![0u32; ctx.p_2]
            } else {
                Vec::new()
            },
            est_indices: if is_honest {
                vec![0u32; ctx.n_est]
            } else {
                Vec::new()
            },
            est_leaf_ids: if is_honest {
                vec![0u32; ctx.n_est]
            } else {
                Vec::new()
            },
            est_count: if is_honest {
                vec![0u32; max_nodes]
            } else {
                Vec::new()
            },
            est_sum_grad: if is_honest {
                vec![0.0_f64; max_nodes]
            } else {
                Vec::new()
            },
            est_sum_hess: if is_honest {
                vec![0.0_f64; max_nodes]
            } else {
                Vec::new()
            },
            est_mc_cw: if is_honest && is_mc {
                vec![0.0_f64; max_nodes * num_classes]
            } else {
                Vec::new()
            },
            build_to_bfs_leaf: if is_honest {
                vec![0u32; max_nodes]
            } else {
                Vec::new()
            },
            build_to_bfs_node: if is_honest {
                vec![0u32; max_nodes]
            } else {
                Vec::new()
            },
            bfs_sse: if is_reg {
                vec![0.0_f64; max_nodes]
            } else {
                Vec::new()
            },
            bfs_delta: if is_reg {
                vec![0.0_f64; max_nodes]
            } else {
                Vec::new()
            },
            bfs_w: if is_reg {
                vec![0.0_f64; max_nodes]
            } else {
                Vec::new()
            },
        }
    }

    fn clear_compiled(&mut self) {
        self.compiled_nodes.clear();
        self.compiled_stats.clear();
        self.compiled_impurities.clear();
        self.compiled_cat_bitsets.clear();
        self.compiled_leaf_probs_scaled.clear();
        self.compiled_leaf_probs_unscaled.clear();
        self.compiled_leaf_unscaled_deltas.clear();
        self.compiled_node_base_probs_scaled.clear();
        self.compiled_leaf_ranges.clear();
        self.compiled_tree_mdi.fill(0.0);
        self.compiled_num_leaves = 0;
    }

    fn materialize_flat_trees(
        &self,
        n_features: usize,
        num_classes: usize,
    ) -> Result<Vec<FlatTree>> {
        if num_classes < 3 {
            let tree = FlatTree::try_new(
                n_features,
                &self.compiled_nodes,
                Some(self.compiled_stats.clone()),
                self.compiled_cat_bitsets.clone(),
            )?;
            Ok(vec![tree])
        } else {
            let k = num_classes;
            let mut trees = Vec::with_capacity(k);
            let mut class_nodes = self.compiled_nodes.clone();
            let mut class_stats = self.compiled_stats.clone();
            for c in 0..k {
                for idx in 0..self.compiled_nodes.len() {
                    let base_val = self.compiled_node_base_probs_scaled[idx * k + c];
                    class_stats[idx].base_value = base_val;
                    if class_nodes[idx].is_leaf() {
                        let lid = class_nodes[idx].leaf_id() as usize;
                        class_nodes[idx].threshold_or_value =
                            self.compiled_leaf_probs_scaled[lid * k + c];
                    }
                }
                let tree = FlatTree::try_new(
                    n_features,
                    &class_nodes,
                    Some(class_stats.clone()),
                    self.compiled_cat_bitsets.clone(),
                )?;
                trees.push(tree);
            }
            Ok(trees)
        }
    }
}

/// Returns `true` if the division-free squared gain proxy `lhs = (|num| + err_bound)^2` cannot
/// be strictly proven below `rhs = best_raw_thresh * (w_l * w_r)` (including `NaN`/`inf` cases).
#[inline(always)]
fn fast_filter_passes(lhs: f64, rhs: f64) -> bool {
    !rhs.is_finite() || lhs.partial_cmp(&rhs) != Some(Ordering::Less)
}

/// Sentinel group index denoting the pure missing-isolation cut `{all finite} vs {NaN}`
/// (`threshold = f64::INFINITY, default_left = false`).
const PURE_MISSING_CUT_IDX: usize = usize::MAX;

/// Computes the conservative upper bound `max_child_ent` on unscaled natural-log child entropy
/// `E_ln(L) + E_ln(R)` for unweighted integer-count binary/multiclass entropy filtering.
#[inline(always)]
fn entropy_unscaled_max_child(
    criterion: ClassificationCriterion,
    parent_ent_ln: f64,
    inv_w_root: f64,
    floor_gain: f64,
    beta: f64,
) -> f64 {
    let unit_mult = match criterion {
        ClassificationCriterion::EntropyLn => 1.0_f64,
        ClassificationCriterion::Entropy => core::f64::consts::LOG2_E,
        ClassificationCriterion::Gini => 1.0_f64,
    };
    let denom = inv_w_root * unit_mult;
    let thresh_de = if floor_gain > 1e-290 && denom > 0.0 && denom.is_finite() {
        let d = (floor_gain / denom) * (1.0 - 1e-11);
        if d.is_finite() && d > 0.0 { d } else { 0.0 }
    } else {
        0.0
    };
    parent_ent_ln - thresh_de + beta
}

/// Computes the conservative upper bound `max_child_ent` on power-of-2 scaled (`scale`) natural-log
/// child entropy `scale * (E_ln(L) + E_ln(R))` for weighted entropy filtering.
#[inline(always)]
fn entropy_scaled_max_child(
    criterion: ClassificationCriterion,
    parent_ent_scaled_ln: f64,
    inv_scale: f64,
    inv_w_root: f64,
    floor_gain: f64,
    beta: f64,
) -> f64 {
    let unit_mult = match criterion {
        ClassificationCriterion::EntropyLn => 1.0_f64,
        ClassificationCriterion::Entropy => core::f64::consts::LOG2_E,
        ClassificationCriterion::Gini => 1.0_f64,
    };
    let denom = inv_scale * inv_w_root * unit_mult;
    let thresh_de = if floor_gain > 1e-290 && denom > 0.0 && denom.is_finite() {
        let d = (floor_gain / denom) * (1.0 - 1e-11);
        if d.is_finite() && d > 0.0 { d } else { 0.0 }
    } else {
        0.0
    };
    parent_ent_scaled_ln - thresh_de + beta
}

/// Fast `unit_xlnx` integer-count child-entropy filter for unweighted hard-label binary (`K = 2`)
/// `Entropy` and `EntropyLn` splits (6 L1d table loads, 0 `ln`/`log2` calls).
#[inline(always)]
fn binary_int_entropy_passes(
    unit_xlnx: &[f64],
    s_l: f64,
    n_l: u32,
    s_r: f64,
    n_r: u32,
    max_child_ent: f64,
) -> bool {
    let nl = n_l as usize;
    let nr = n_r as usize;
    if nl >= unit_xlnx.len() || nr >= unit_xlnx.len() {
        return true;
    }
    let l1 = s_l as usize;
    let r1 = s_r as usize;
    if l1 > nl || r1 > nr {
        return true;
    }
    let e_l = (unit_xlnx[nl] - unit_xlnx[nl - l1] - unit_xlnx[l1]).max(0.0);
    let e_r = (unit_xlnx[nr] - unit_xlnx[nr - r1] - unit_xlnx[r1]).max(0.0);
    let child_ent = e_l + e_r;
    !child_ent.is_finite() || child_ent <= max_child_ent
}

#[derive(Clone, Copy)]
enum McGroupCoord {
    F32,
    F64,
}

#[inline(always)]
fn mc_threshold_at(coord: McGroupCoord, fs: &ExactFeatureScratch, g: usize) -> f64 {
    match coord {
        McGroupCoord::F32 => safe_upper_bound_midpoint(
            f64::from(order_key_to_f32(fs.grp_key[g])),
            f64::from(order_key_to_f32(fs.grp_key[g + 1])),
        ),
        McGroupCoord::F64 => safe_upper_bound_midpoint(fs.grp_val[g], fs.grp_val[g + 1]),
    }
}

/// Unified multiclass (`K >= 3`) split-scoring kernel shared across `F32` and `F64` exact storage:
/// - **Unweighted `Entropy` / `EntropyLn` (`unit_xlnx` table available):** single-pass L1d integer
///   count scan updating ONLY touched class(es) per tie-group (`0` `f64::ln()` / `f64::log2()` calls
///   and `0` divisions in the scan) with certified interval tightening + peak-first exact
///   `eval_multiclass_gain` confirmation (`0`-ULP identical to unpruned scan).
/// - **Unweighted `Gini`:** compact single-class-aware L1d scan with deferred single midpoint.
/// - **Weighted (or `n_struct > MAX_EXACT_INT_XLNX_LEN`) `Entropy` / `EntropyLn`:** exact
///   power-of-2 node scaling (`scale = 2^{-(e+2)}`, zero significand rounding) + subtraction-free
///   reverse suffix + touched-class `mc_left_xlnx`/`mc_right_xlnx` caching (`O(touched)` `ln()`
///   calls instead of `2K`, zero cancellation drift) + peak-first exact confirmation (`0`-ULP).
/// - **Weighted `Gini`:** subtraction-free reverse suffix + touched-class prefix + deferred midpoint.
#[allow(clippy::too_many_arguments)]
fn score_exact_mc_groups(
    coord: McGroupCoord,
    criterion: ClassificationCriterion,
    feat_u32: u32,
    k: usize,
    n_groups: usize,
    n_multi: usize,
    is_unweighted: bool,
    unit_xlnx: &[f64],
    fin_n_unweighted: u32,
    miss_n: u32,
    miss_w: f64,
    min_leaf: u32,
    parent_w: f64,
    parent_entropy: f64,
    inv_w_root: f64,
    min_imp: f64,
    allow_fb: bool,
    fs: &mut ExactFeatureScratch,
) {
    let is_entropy = matches!(
        criterion,
        ClassificationCriterion::Entropy | ClassificationCriterion::EntropyLn
    );
    let allow_fb_now = allow_fb && fs.best.is_none();

    if is_unweighted {
        let fin_n = fin_n_unweighted;
        let fin_w = f64::from(fin_n);
        let parent_n = fin_n + miss_n;

        if is_entropy && !unit_xlnx.is_empty() && (parent_n as usize) < unit_xlnx.len() {
            let parent_ent_ln = match criterion {
                ClassificationCriterion::EntropyLn => parent_entropy,
                ClassificationCriterion::Entropy => parent_entropy * core::f64::consts::LN_2,
                ClassificationCriterion::Gini => 0.0,
            };
            let beta = entropy_int_table_err_bound(
                k,
                unit_xlnx[parent_n as usize],
                parent_ent_ln,
                parent_n,
            );
            let floor_gain = fs.best.map_or(min_imp, |b| b.gain.max(min_imp));
            let cross_max_child_ent =
                entropy_unscaled_max_child(criterion, parent_ent_ln, inv_w_root, floor_gain, beta);
            let mut active_max_child_ent = cross_max_child_ent;

            fs.mc_left_cnt[..k].fill(0);
            fs.mc_right_cnt[..k].copy_from_slice(&fs.mc_fin_cnt[..k]);
            fs.mc_left_xlnx[..k].fill(0.0);
            for c in 0..k {
                fs.mc_right_xlnx[c] = unit_xlnx[fs.mc_fin_cnt[c] as usize];
            }
            if miss_n > 0 {
                for c in 0..k {
                    let mc = fs.mc_miss_cnt[c];
                    fs.mc_left_miss_xlnx[c] = unit_xlnx[mc as usize];
                    fs.mc_right_miss_xlnx[c] = unit_xlnx[(fs.mc_fin_cnt[c] + mc) as usize];
                }
            }

            fs.entropy_survivors.clear();
            let mut min_child_ent = f64::INFINITY;
            let mut peak_tag = usize::MAX;
            let mut peak_pref_n = 0u32;
            let mut local_fb: Option<(f64, usize)> = None;
            let mut multi_idx = 0usize;
            let mut pref_n = 0u32;

            if miss_n == 0 {
                for g in 0..n_groups.saturating_sub(1) {
                    let single_cls = fs.grp_single_cls[g];
                    let g_cnt = fs.grp_cnt[g];
                    if single_cls != u16::MAX {
                        let c = usize::from(single_cls);
                        let lc = fs.mc_left_cnt[c] + g_cnt;
                        let rc = fs.mc_right_cnt[c] - g_cnt;
                        fs.mc_left_cnt[c] = lc;
                        fs.mc_right_cnt[c] = rc;
                        fs.mc_left_xlnx[c] = unit_xlnx[lc as usize];
                        fs.mc_right_xlnx[c] = unit_xlnx[rc as usize];
                    } else {
                        let off = multi_idx * k;
                        multi_idx += 1;
                        for c in 0..k {
                            let cnt = fs.grp_mc_cw[off + c] as u32;
                            if cnt > 0 {
                                let lc = fs.mc_left_cnt[c] + cnt;
                                let rc = fs.mc_right_cnt[c] - cnt;
                                fs.mc_left_cnt[c] = lc;
                                fs.mc_right_cnt[c] = rc;
                                fs.mc_left_xlnx[c] = unit_xlnx[lc as usize];
                                fs.mc_right_xlnx[c] = unit_xlnx[rc as usize];
                            }
                        }
                    }
                    pref_n += g_cnt;
                    let suf_n = fin_n - pref_n;
                    if pref_n >= min_leaf && suf_n >= min_leaf {
                        let mut sum_c = 0.0_f64;
                        for c in 0..k {
                            sum_c += fs.mc_left_xlnx[c] + fs.mc_right_xlnx[c];
                        }
                        let child_ent = (unit_xlnx[pref_n as usize] + unit_xlnx[suf_n as usize]
                            - sum_c)
                            .max(0.0);
                        if child_ent <= active_max_child_ent || !child_ent.is_finite() {
                            fs.entropy_survivors.push((g, child_ent));
                            if child_ent < min_child_ent {
                                min_child_ent = child_ent;
                                peak_tag = g;
                                peak_pref_n = pref_n;
                                fs.mc_peak_left_cnt[..k].copy_from_slice(&fs.mc_left_cnt[..k]);
                                let tight = min_child_ent + 2.0 * beta;
                                if tight < active_max_child_ent {
                                    active_max_child_ent = tight;
                                }
                            }
                        }
                        if allow_fb_now {
                            let bal = f64::from(pref_n.min(suf_n));
                            if local_fb.is_none_or(|(bbal, _)| bal > bbal) {
                                local_fb = Some((bal, g));
                            }
                        }
                    }
                }
            } else {
                for g in 0..n_groups.saturating_sub(1) {
                    let single_cls = fs.grp_single_cls[g];
                    let g_cnt = fs.grp_cnt[g];
                    if single_cls != u16::MAX {
                        let c = usize::from(single_cls);
                        let lc = fs.mc_left_cnt[c] + g_cnt;
                        let rc = fs.mc_right_cnt[c] - g_cnt;
                        fs.mc_left_cnt[c] = lc;
                        fs.mc_right_cnt[c] = rc;
                        fs.mc_left_xlnx[c] = unit_xlnx[lc as usize];
                        fs.mc_right_xlnx[c] = unit_xlnx[rc as usize];
                        let mc = fs.mc_miss_cnt[c];
                        fs.mc_left_miss_xlnx[c] = unit_xlnx[(lc + mc) as usize];
                        fs.mc_right_miss_xlnx[c] = unit_xlnx[(rc + mc) as usize];
                    } else {
                        let off = multi_idx * k;
                        multi_idx += 1;
                        for c in 0..k {
                            let cnt = fs.grp_mc_cw[off + c] as u32;
                            if cnt > 0 {
                                let lc = fs.mc_left_cnt[c] + cnt;
                                let rc = fs.mc_right_cnt[c] - cnt;
                                fs.mc_left_cnt[c] = lc;
                                fs.mc_right_cnt[c] = rc;
                                fs.mc_left_xlnx[c] = unit_xlnx[lc as usize];
                                fs.mc_right_xlnx[c] = unit_xlnx[rc as usize];
                                let mc = fs.mc_miss_cnt[c];
                                fs.mc_left_miss_xlnx[c] = unit_xlnx[(lc + mc) as usize];
                                fs.mc_right_miss_xlnx[c] = unit_xlnx[(rc + mc) as usize];
                            }
                        }
                    }
                    pref_n += g_cnt;
                    let suf_n = fin_n - pref_n;

                    // Direction 1: default_left = true (`tag = g << 1`)
                    let l_n = pref_n + miss_n;
                    if l_n >= min_leaf && suf_n >= min_leaf {
                        let mut sum_c = 0.0_f64;
                        for c in 0..k {
                            sum_c += fs.mc_left_miss_xlnx[c] + fs.mc_right_xlnx[c];
                        }
                        let child_ent =
                            (unit_xlnx[l_n as usize] + unit_xlnx[suf_n as usize] - sum_c).max(0.0);
                        let tag = g << 1;
                        if child_ent <= active_max_child_ent || !child_ent.is_finite() {
                            fs.entropy_survivors.push((tag, child_ent));
                            if child_ent < min_child_ent {
                                min_child_ent = child_ent;
                                peak_tag = tag;
                                peak_pref_n = pref_n;
                                fs.mc_peak_left_cnt[..k].copy_from_slice(&fs.mc_left_cnt[..k]);
                                let tight = min_child_ent + 2.0 * beta;
                                if tight < active_max_child_ent {
                                    active_max_child_ent = tight;
                                }
                            }
                        }
                        if allow_fb_now {
                            let bal = f64::from(l_n.min(suf_n));
                            if local_fb.is_none_or(|(bbal, _)| bal > bbal) {
                                local_fb = Some((bal, tag));
                            }
                        }
                    }

                    // Direction 2: default_left = false (`tag = (g << 1) | 1`)
                    let r_n = suf_n + miss_n;
                    if pref_n >= min_leaf && r_n >= min_leaf {
                        let mut sum_c = 0.0_f64;
                        for c in 0..k {
                            sum_c += fs.mc_left_xlnx[c] + fs.mc_right_miss_xlnx[c];
                        }
                        let child_ent =
                            (unit_xlnx[pref_n as usize] + unit_xlnx[r_n as usize] - sum_c).max(0.0);
                        let tag = (g << 1) | 1;
                        if child_ent <= active_max_child_ent || !child_ent.is_finite() {
                            fs.entropy_survivors.push((tag, child_ent));
                            if child_ent < min_child_ent {
                                min_child_ent = child_ent;
                                peak_tag = tag;
                                peak_pref_n = pref_n;
                                fs.mc_peak_left_cnt[..k].copy_from_slice(&fs.mc_left_cnt[..k]);
                                let tight = min_child_ent + 2.0 * beta;
                                if tight < active_max_child_ent {
                                    active_max_child_ent = tight;
                                }
                            }
                        }
                        if allow_fb_now {
                            let bal = f64::from(pref_n.min(r_n));
                            if local_fb.is_none_or(|(bbal, _)| bal > bbal) {
                                local_fb = Some((bal, tag));
                            }
                        }
                    }
                }
            }

            // Peak-first exact confirmation across retained survivors.
            if !fs.entropy_survivors.is_empty() {
                let cutoff = (min_child_ent + 2.0 * beta).min(cross_max_child_ent);
                fs.entropy_survivors
                    .retain(|&(_, ce)| !ce.is_finite() || ce <= cutoff);
                if fs.entropy_survivors.len() == 1 && fs.entropy_survivors[0].0 == peak_tag {
                    let (g, dl) = if miss_n == 0 {
                        (peak_tag, peak_pref_n >= fin_n - peak_pref_n)
                    } else {
                        (peak_tag >> 1, (peak_tag & 1) == 0)
                    };
                    let pref_n = peak_pref_n;
                    let suf_n = fin_n - pref_n;
                    let (wl, wr) = if miss_n == 0 {
                        for c in 0..k {
                            let lc = fs.mc_peak_left_cnt[c];
                            fs.mc_pref_cw[c] = f64::from(lc);
                            fs.mc_right_cw[c] = f64::from(fs.mc_fin_cnt[c] - lc);
                        }
                        (f64::from(pref_n), f64::from(suf_n))
                    } else if dl {
                        for c in 0..k {
                            let lc = fs.mc_peak_left_cnt[c];
                            fs.mc_pref_cw[c] = f64::from(lc) + fs.mc_miss_cw[c];
                            fs.mc_right_cw[c] = f64::from(fs.mc_fin_cnt[c] - lc);
                        }
                        (f64::from(pref_n) + miss_w, f64::from(suf_n))
                    } else {
                        for c in 0..k {
                            let lc = fs.mc_peak_left_cnt[c];
                            fs.mc_pref_cw[c] = f64::from(lc);
                            fs.mc_right_cw[c] = f64::from(fs.mc_fin_cnt[c] - lc) + fs.mc_miss_cw[c];
                        }
                        (f64::from(pref_n), f64::from(suf_n) + miss_w)
                    };
                    let gain = eval_multiclass_gain(
                        criterion,
                        parent_entropy,
                        &fs.mc_pref_cw[..k],
                        wl,
                        &fs.mc_right_cw[..k],
                        wr,
                        parent_w,
                        inv_w_root,
                    );
                    if gain.is_finite() && gain > min_imp {
                        let threshold = mc_threshold_at(coord, fs, g);
                        fs.try_accept_num(
                            ExactSplitCandidate {
                                feature: feat_u32,
                                gain,
                                is_categorical: false,
                                threshold,
                                default_left: dl,
                                cat_words: 0,
                            },
                            wl,
                            wr,
                            min_imp,
                            false,
                        );
                    }
                } else if !fs.entropy_survivors.is_empty() {
                    // Exact ascending-tag replay across tied/near-tied survivors (`0`-ULP ties).
                    let last_tag = fs.entropy_survivors[fs.entropy_survivors.len() - 1].0;
                    let max_g = if miss_n == 0 { last_tag } else { last_tag >> 1 };
                    fs.mc_left_cnt[..k].fill(0);
                    fs.mc_right_cnt[..k].copy_from_slice(&fs.mc_fin_cnt[..k]);
                    let mut rep_multi = 0usize;
                    let mut rep_pref_n = 0u32;
                    let mut s_idx = 0usize;
                    let n_surv = fs.entropy_survivors.len();
                    let mut local_best: Option<(f64, usize, bool, f64, f64)> = None;

                    for g in 0..=max_g {
                        let single_cls = fs.grp_single_cls[g];
                        let g_cnt = fs.grp_cnt[g];
                        if single_cls != u16::MAX {
                            let c = usize::from(single_cls);
                            fs.mc_left_cnt[c] += g_cnt;
                            fs.mc_right_cnt[c] -= g_cnt;
                        } else {
                            let off = rep_multi * k;
                            rep_multi += 1;
                            for c in 0..k {
                                let cnt = fs.grp_mc_cw[off + c] as u32;
                                fs.mc_left_cnt[c] += cnt;
                                fs.mc_right_cnt[c] -= cnt;
                            }
                        }
                        rep_pref_n += g_cnt;
                        let rep_suf_n = fin_n - rep_pref_n;

                        while s_idx < n_surv {
                            let tag = fs.entropy_survivors[s_idx].0;
                            let sg = if miss_n == 0 { tag } else { tag >> 1 };
                            if sg != g {
                                break;
                            }
                            s_idx += 1;
                            let dl = if miss_n == 0 {
                                rep_pref_n >= rep_suf_n
                            } else {
                                (tag & 1) == 0
                            };
                            let (wl, wr) = if miss_n == 0 {
                                for c in 0..k {
                                    fs.mc_pref_cw[c] = f64::from(fs.mc_left_cnt[c]);
                                    fs.mc_right_cw[c] = f64::from(fs.mc_right_cnt[c]);
                                }
                                (f64::from(rep_pref_n), f64::from(rep_suf_n))
                            } else if dl {
                                for c in 0..k {
                                    fs.mc_pref_cw[c] =
                                        f64::from(fs.mc_left_cnt[c]) + fs.mc_miss_cw[c];
                                    fs.mc_right_cw[c] = f64::from(fs.mc_right_cnt[c]);
                                }
                                (f64::from(rep_pref_n) + miss_w, f64::from(rep_suf_n))
                            } else {
                                for c in 0..k {
                                    fs.mc_pref_cw[c] = f64::from(fs.mc_left_cnt[c]);
                                    fs.mc_right_cw[c] =
                                        f64::from(fs.mc_right_cnt[c]) + fs.mc_miss_cw[c];
                                }
                                (f64::from(rep_pref_n), f64::from(rep_suf_n) + miss_w)
                            };
                            let gain = eval_multiclass_gain(
                                criterion,
                                parent_entropy,
                                &fs.mc_pref_cw[..k],
                                wl,
                                &fs.mc_right_cw[..k],
                                wr,
                                parent_w,
                                inv_w_root,
                            );
                            if gain.is_finite()
                                && gain > min_imp
                                && local_best.is_none_or(|(bg, _, _, _, _)| gain > bg)
                            {
                                local_best = Some((gain, g, dl, wl, wr));
                            }
                        }
                    }

                    if let Some((gain, g, dl, wl, wr)) = local_best {
                        let threshold = mc_threshold_at(coord, fs, g);
                        fs.try_accept_num(
                            ExactSplitCandidate {
                                feature: feat_u32,
                                gain,
                                is_categorical: false,
                                threshold,
                                default_left: dl,
                                cat_words: 0,
                            },
                            wl,
                            wr,
                            min_imp,
                            false,
                        );
                    }
                }
            }

            if allow_fb_now
                && fs.best.is_none()
                && let Some((bal, fb_tag)) = local_fb
            {
                let (g, dl) = if miss_n == 0 {
                    // For unweighted no-missing fallback, compute `pref_n >= suf_n` via balance.
                    let mut p_n = 0u32;
                    for &c in &fs.grp_cnt[..=fb_tag] {
                        p_n += c;
                    }
                    (fb_tag, p_n >= fin_n - p_n)
                } else {
                    (fb_tag >> 1, (fb_tag & 1) == 0)
                };
                let threshold = mc_threshold_at(coord, fs, g);
                fs.try_accept_num(
                    ExactSplitCandidate {
                        feature: feat_u32,
                        gain: 0.0,
                        is_categorical: false,
                        threshold,
                        default_left: dl,
                        cat_words: 0,
                    },
                    bal,
                    bal,
                    min_imp,
                    true,
                );
            }

            if miss_n > 0 && fin_n >= min_leaf && miss_n >= min_leaf {
                for c in 0..k {
                    fs.mc_pref_cw[c] = f64::from(fs.mc_fin_cnt[c]);
                }
                let gain = eval_multiclass_gain(
                    criterion,
                    parent_entropy,
                    &fs.mc_pref_cw[..k],
                    fin_w,
                    &fs.mc_miss_cw[..k],
                    miss_w,
                    parent_w,
                    inv_w_root,
                );
                fs.try_accept_num(
                    ExactSplitCandidate {
                        feature: feat_u32,
                        gain,
                        is_categorical: false,
                        threshold: f64::INFINITY,
                        default_left: false,
                        cat_words: 0,
                    },
                    fin_w,
                    miss_w,
                    min_imp,
                    allow_fb,
                );
            }
            return;
        }

        // Unweighted Gini (or unweighted Entropy with `parent_n > MAX_EXACT_INT_XLNX_LEN`):
        // compact L1d integer-count scan with zero `suf_mc_cw` traffic and single deferred midpoint.
        fs.mc_left_cnt[..k].fill(0);
        fs.mc_right_cnt[..k].copy_from_slice(&fs.mc_fin_cnt[..k]);
        fs.mc_pref_cw[..k].fill(0.0);
        for c in 0..k {
            fs.mc_right_cw[c] = f64::from(fs.mc_fin_cnt[c]);
        }
        let mut multi_idx = 0usize;
        let mut pref_n = 0u32;
        let mut local_best: Option<(f64, usize, bool, f64, f64)> = None;
        let mut local_fb: Option<(f64, usize, bool)> = None;

        for g in 0..n_groups.saturating_sub(1) {
            let single_cls = fs.grp_single_cls[g];
            let g_cnt = fs.grp_cnt[g];
            if single_cls != u16::MAX {
                let c = usize::from(single_cls);
                let lc = fs.mc_left_cnt[c] + g_cnt;
                let rc = fs.mc_right_cnt[c] - g_cnt;
                fs.mc_left_cnt[c] = lc;
                fs.mc_right_cnt[c] = rc;
                fs.mc_pref_cw[c] = f64::from(lc);
                fs.mc_right_cw[c] = f64::from(rc);
            } else {
                let off = multi_idx * k;
                multi_idx += 1;
                for c in 0..k {
                    let cnt = fs.grp_mc_cw[off + c] as u32;
                    if cnt > 0 {
                        let lc = fs.mc_left_cnt[c] + cnt;
                        let rc = fs.mc_right_cnt[c] - cnt;
                        fs.mc_left_cnt[c] = lc;
                        fs.mc_right_cnt[c] = rc;
                        fs.mc_pref_cw[c] = f64::from(lc);
                        fs.mc_right_cw[c] = f64::from(rc);
                    }
                }
            }
            pref_n += g_cnt;
            let suf_n = fin_n - pref_n;
            let pref_w = f64::from(pref_n);
            let suf_w = f64::from(suf_n);

            if miss_n > 0 {
                if pref_n + miss_n >= min_leaf && suf_n >= min_leaf {
                    for c in 0..k {
                        fs.mc_trial_cw[c] = fs.mc_pref_cw[c] + fs.mc_miss_cw[c];
                    }
                    let wl = pref_w + miss_w;
                    let gain = eval_multiclass_gain(
                        criterion,
                        parent_entropy,
                        &fs.mc_trial_cw[..k],
                        wl,
                        &fs.mc_right_cw[..k],
                        suf_w,
                        parent_w,
                        inv_w_root,
                    );
                    if gain.is_finite() && gain > min_imp {
                        if local_best.is_none_or(|(bg, _, _, _, _)| gain > bg) {
                            local_best = Some((gain, g, true, wl, suf_w));
                        }
                    } else if allow_fb_now && local_best.is_none() && wl > 0.0 && suf_w > 0.0 {
                        let bal = wl.min(suf_w);
                        if local_fb.is_none_or(|(bbal, _, _)| bal > bbal) {
                            local_fb = Some((bal, g, true));
                        }
                    }
                }
                if pref_n >= min_leaf && suf_n + miss_n >= min_leaf {
                    for c in 0..k {
                        fs.mc_trial_cw[c] = fs.mc_right_cw[c] + fs.mc_miss_cw[c];
                    }
                    let wr = suf_w + miss_w;
                    let gain = eval_multiclass_gain(
                        criterion,
                        parent_entropy,
                        &fs.mc_pref_cw[..k],
                        pref_w,
                        &fs.mc_trial_cw[..k],
                        wr,
                        parent_w,
                        inv_w_root,
                    );
                    if gain.is_finite() && gain > min_imp {
                        if local_best.is_none_or(|(bg, _, _, _, _)| gain > bg) {
                            local_best = Some((gain, g, false, pref_w, wr));
                        }
                    } else if allow_fb_now && local_best.is_none() && pref_w > 0.0 && wr > 0.0 {
                        let bal = pref_w.min(wr);
                        if local_fb.is_none_or(|(bbal, _, _)| bal > bbal) {
                            local_fb = Some((bal, g, false));
                        }
                    }
                }
            } else if pref_n >= min_leaf && suf_n >= min_leaf {
                let gain = eval_multiclass_gain(
                    criterion,
                    parent_entropy,
                    &fs.mc_pref_cw[..k],
                    pref_w,
                    &fs.mc_right_cw[..k],
                    suf_w,
                    parent_w,
                    inv_w_root,
                );
                let dl = pref_n >= suf_n;
                if gain.is_finite() && gain > min_imp {
                    if local_best.is_none_or(|(bg, _, _, _, _)| gain > bg) {
                        local_best = Some((gain, g, dl, pref_w, suf_w));
                    }
                } else if allow_fb_now && local_best.is_none() && pref_w > 0.0 && suf_w > 0.0 {
                    let bal = pref_w.min(suf_w);
                    if local_fb.is_none_or(|(bbal, _, _)| bal > bbal) {
                        local_fb = Some((bal, g, dl));
                    }
                }
            }
        }

        if let Some((gain, g, dl, wl, wr)) = local_best {
            let threshold = mc_threshold_at(coord, fs, g);
            fs.try_accept_num(
                ExactSplitCandidate {
                    feature: feat_u32,
                    gain,
                    is_categorical: false,
                    threshold,
                    default_left: dl,
                    cat_words: 0,
                },
                wl,
                wr,
                min_imp,
                false,
            );
        } else if let Some((bal, g, dl)) = local_fb {
            let threshold = mc_threshold_at(coord, fs, g);
            fs.try_accept_num(
                ExactSplitCandidate {
                    feature: feat_u32,
                    gain: 0.0,
                    is_categorical: false,
                    threshold,
                    default_left: dl,
                    cat_words: 0,
                },
                bal,
                bal,
                min_imp,
                true,
            );
        }

        if miss_n > 0 && fin_n >= min_leaf && miss_n >= min_leaf {
            for c in 0..k {
                fs.mc_pref_cw[c] = f64::from(fs.mc_fin_cnt[c]);
            }
            let gain = eval_multiclass_gain(
                criterion,
                parent_entropy,
                &fs.mc_pref_cw[..k],
                fin_w,
                &fs.mc_miss_cw[..k],
                miss_w,
                parent_w,
                inv_w_root,
            );
            fs.try_accept_num(
                ExactSplitCandidate {
                    feature: feat_u32,
                    gain,
                    is_categorical: false,
                    threshold: f64::INFINITY,
                    default_left: false,
                    cat_words: 0,
                },
                fin_w,
                miss_w,
                min_imp,
                allow_fb,
            );
        }
        return;
    }

    // Weighted multiclass path: subtraction-free reverse suffix sums (`0`-ULP cancellation-free).
    let mut acc_n = 0u32;
    let mut acc_w = 0.0_f64;
    let mut multi_rev = n_multi;
    for g in (0..n_groups).rev() {
        acc_n += fs.grp_cnt[g];
        let gw = fs.grp_w[g];
        acc_w += gw;
        fs.suf_cnt[g] = acc_n;
        fs.suf_w[g] = acc_w;
        let off = g * k;
        let single_cls = fs.grp_single_cls[g];
        if g + 1 == n_groups {
            if single_cls != u16::MAX {
                fs.suf_mc_cw[off..off + k].fill(0.0);
                fs.suf_mc_cw[off + usize::from(single_cls)] = gw;
            } else {
                multi_rev -= 1;
                let m_off = multi_rev * k;
                fs.suf_mc_cw[off..off + k].copy_from_slice(&fs.grp_mc_cw[m_off..m_off + k]);
            }
        } else {
            let next_off = (g + 1) * k;
            if single_cls != u16::MAX {
                for c in 0..k {
                    fs.suf_mc_cw[off + c] = fs.suf_mc_cw[next_off + c];
                }
                let cls = usize::from(single_cls);
                fs.suf_mc_cw[off + cls] = gw + fs.suf_mc_cw[next_off + cls];
            } else {
                multi_rev -= 1;
                let m_off = multi_rev * k;
                for c in 0..k {
                    fs.suf_mc_cw[off + c] = fs.grp_mc_cw[m_off + c] + fs.suf_mc_cw[next_off + c];
                }
            }
        }
    }
    let fin_n = fs.suf_cnt[0];
    let fin_w = fs.suf_w[0];

    if is_entropy && let Some((scale, inv_scale)) = pow2_norm_scale(parent_w) {
        let parent_ent_ln = match criterion {
            ClassificationCriterion::EntropyLn => parent_entropy,
            ClassificationCriterion::Entropy => parent_entropy * core::f64::consts::LN_2,
            ClassificationCriterion::Gini => 0.0,
        };
        let parent_ent_scaled_ln = scale * parent_ent_ln;
        let beta = entropy_scaled_err_bound(k);
        let floor_gain = fs.best.map_or(min_imp, |b| b.gain.max(min_imp));
        let cross_max_child_ent = entropy_scaled_max_child(
            criterion,
            parent_ent_scaled_ln,
            inv_scale,
            inv_w_root,
            floor_gain,
            beta,
        );
        let mut active_max_child_ent = cross_max_child_ent;

        fs.mc_pref_cw[..k].fill(0.0);
        fs.mc_left_xlnx[..k].fill(0.0);
        for c in 0..k {
            fs.mc_right_xlnx[c] = neg_x_ln_x_unit(fs.suf_mc_cw[c] * scale);
        }
        if miss_n > 0 {
            for c in 0..k {
                let mw = fs.mc_miss_cw[c];
                fs.mc_left_miss_xlnx[c] = neg_x_ln_x_unit(mw * scale);
                fs.mc_right_miss_xlnx[c] = neg_x_ln_x_unit((fs.suf_mc_cw[c] + mw) * scale);
            }
        }

        fs.entropy_survivors.clear();
        let mut min_child_ent = f64::INFINITY;
        let mut peak_tag = usize::MAX;
        let mut peak_pref_w = 0.0_f64;
        let mut peak_pref_n = 0u32;
        let mut local_fb: Option<(f64, usize, bool)> = None;
        let mut multi_idx = 0usize;
        let mut pref_n = 0u32;
        let mut pref_w = 0.0_f64;

        for g in 0..n_groups.saturating_sub(1) {
            let suf_off = (g + 1) * k;
            let single_cls = fs.grp_single_cls[g];
            if single_cls != u16::MAX {
                let c = usize::from(single_cls);
                let gw = fs.grp_w[g];
                let lw = fs.mc_pref_cw[c] + gw;
                fs.mc_pref_cw[c] = lw;
                if gw > 0.0 {
                    let rw = fs.suf_mc_cw[suf_off + c];
                    fs.mc_left_xlnx[c] = neg_x_ln_x_unit(lw * scale);
                    fs.mc_right_xlnx[c] = neg_x_ln_x_unit(rw * scale);
                    if miss_n > 0 {
                        let mw = fs.mc_miss_cw[c];
                        fs.mc_left_miss_xlnx[c] = neg_x_ln_x_unit((lw + mw) * scale);
                        fs.mc_right_miss_xlnx[c] = neg_x_ln_x_unit((rw + mw) * scale);
                    }
                }
            } else {
                let m_off = multi_idx * k;
                multi_idx += 1;
                for c in 0..k {
                    let gw = fs.grp_mc_cw[m_off + c];
                    if gw > 0.0 {
                        let lw = fs.mc_pref_cw[c] + gw;
                        fs.mc_pref_cw[c] = lw;
                        let rw = fs.suf_mc_cw[suf_off + c];
                        fs.mc_left_xlnx[c] = neg_x_ln_x_unit(lw * scale);
                        fs.mc_right_xlnx[c] = neg_x_ln_x_unit(rw * scale);
                        if miss_n > 0 {
                            let mw = fs.mc_miss_cw[c];
                            fs.mc_left_miss_xlnx[c] = neg_x_ln_x_unit((lw + mw) * scale);
                            fs.mc_right_miss_xlnx[c] = neg_x_ln_x_unit((rw + mw) * scale);
                        }
                    }
                }
            }
            pref_n += fs.grp_cnt[g];
            pref_w += fs.grp_w[g];
            let suf_n = fs.suf_cnt[g + 1];
            let suf_w = fs.suf_w[g + 1];

            if miss_n == 0 {
                if pref_n >= min_leaf && suf_n >= min_leaf && pref_w > 0.0 && suf_w > 0.0 {
                    let wl_s = pref_w * scale;
                    let wr_s = suf_w * scale;
                    let child_ent = if wl_s > 0.0 && wr_s > 0.0 {
                        let mut s_l = 0.0_f64;
                        let mut s_r = 0.0_f64;
                        let mut wl_sum = 0.0_f64;
                        let mut wr_sum = 0.0_f64;
                        for c in 0..k {
                            s_l += fs.mc_left_xlnx[c];
                            s_r += fs.mc_right_xlnx[c];
                            wl_sum += fs.mc_pref_cw[c];
                            wr_sum += fs.suf_mc_cw[suf_off + c];
                        }
                        let b_l = -((wl_sum * scale) * wl_s.ln());
                        let b_r = -((wr_sum * scale) * wr_s.ln());
                        (s_l - b_l).max(0.0) + (s_r - b_r).max(0.0)
                    } else {
                        0.0_f64
                    };
                    if child_ent <= active_max_child_ent || !child_ent.is_finite() {
                        fs.entropy_survivors.push((g, child_ent));
                        if child_ent < min_child_ent {
                            min_child_ent = child_ent;
                            peak_tag = g;
                            peak_pref_w = pref_w;
                            peak_pref_n = pref_n;
                            fs.mc_peak_pref_cw[..k].copy_from_slice(&fs.mc_pref_cw[..k]);
                            let tight = min_child_ent + 2.0 * beta;
                            if tight < active_max_child_ent {
                                active_max_child_ent = tight;
                            }
                        }
                    }
                    if allow_fb_now {
                        let bal = pref_w.min(suf_w);
                        if local_fb.is_none_or(|(bbal, _, _)| bal > bbal) {
                            local_fb = Some((bal, g, pref_n >= suf_n));
                        }
                    }
                }
            } else {
                // Direction 1: default_left = true (`tag = g << 1`)
                let wl = pref_w + miss_w;
                if pref_n + miss_n >= min_leaf && suf_n >= min_leaf && wl > 0.0 && suf_w > 0.0 {
                    let wl_s = wl * scale;
                    let wr_s = suf_w * scale;
                    let child_ent = if wl_s > 0.0 && wr_s > 0.0 {
                        let mut s_l = 0.0_f64;
                        let mut s_r = 0.0_f64;
                        let mut wl_sum = 0.0_f64;
                        let mut wr_sum = 0.0_f64;
                        for c in 0..k {
                            s_l += fs.mc_left_miss_xlnx[c];
                            s_r += fs.mc_right_xlnx[c];
                            wl_sum += fs.mc_pref_cw[c] + fs.mc_miss_cw[c];
                            wr_sum += fs.suf_mc_cw[suf_off + c];
                        }
                        let b_l = -((wl_sum * scale) * wl_s.ln());
                        let b_r = -((wr_sum * scale) * wr_s.ln());
                        (s_l - b_l).max(0.0) + (s_r - b_r).max(0.0)
                    } else {
                        0.0_f64
                    };
                    let tag = g << 1;
                    if child_ent <= active_max_child_ent || !child_ent.is_finite() {
                        fs.entropy_survivors.push((tag, child_ent));
                        if child_ent < min_child_ent {
                            min_child_ent = child_ent;
                            peak_tag = tag;
                            peak_pref_w = pref_w;
                            peak_pref_n = pref_n;
                            fs.mc_peak_pref_cw[..k].copy_from_slice(&fs.mc_pref_cw[..k]);
                            let tight = min_child_ent + 2.0 * beta;
                            if tight < active_max_child_ent {
                                active_max_child_ent = tight;
                            }
                        }
                    }
                    if allow_fb_now {
                        let bal = wl.min(suf_w);
                        if local_fb.is_none_or(|(bbal, _, _)| bal > bbal) {
                            local_fb = Some((bal, g, true));
                        }
                    }
                }
                // Direction 2: default_left = false (`tag = (g << 1) | 1`)
                let wr = suf_w + miss_w;
                if pref_n >= min_leaf && suf_n + miss_n >= min_leaf && pref_w > 0.0 && wr > 0.0 {
                    let wl_s = pref_w * scale;
                    let wr_s = wr * scale;
                    let child_ent = if wl_s > 0.0 && wr_s > 0.0 {
                        let mut s_l = 0.0_f64;
                        let mut s_r = 0.0_f64;
                        let mut wl_sum = 0.0_f64;
                        let mut wr_sum = 0.0_f64;
                        for c in 0..k {
                            s_l += fs.mc_left_xlnx[c];
                            s_r += fs.mc_right_miss_xlnx[c];
                            wl_sum += fs.mc_pref_cw[c];
                            wr_sum += fs.suf_mc_cw[suf_off + c] + fs.mc_miss_cw[c];
                        }
                        let b_l = -((wl_sum * scale) * wl_s.ln());
                        let b_r = -((wr_sum * scale) * wr_s.ln());
                        (s_l - b_l).max(0.0) + (s_r - b_r).max(0.0)
                    } else {
                        0.0_f64
                    };
                    let tag = (g << 1) | 1;
                    if child_ent <= active_max_child_ent || !child_ent.is_finite() {
                        fs.entropy_survivors.push((tag, child_ent));
                        if child_ent < min_child_ent {
                            min_child_ent = child_ent;
                            peak_tag = tag;
                            peak_pref_w = pref_w;
                            peak_pref_n = pref_n;
                            fs.mc_peak_pref_cw[..k].copy_from_slice(&fs.mc_pref_cw[..k]);
                            let tight = min_child_ent + 2.0 * beta;
                            if tight < active_max_child_ent {
                                active_max_child_ent = tight;
                            }
                        }
                    }
                    if allow_fb_now {
                        let bal = pref_w.min(wr);
                        if local_fb.is_none_or(|(bbal, _, _)| bal > bbal) {
                            local_fb = Some((bal, g, false));
                        }
                    }
                }
            }
        }

        // Peak-first exact confirmation for weighted Entropy / EntropyLn (`0`-ULP exact).
        if !fs.entropy_survivors.is_empty() {
            let cutoff = (min_child_ent + 2.0 * beta).min(cross_max_child_ent);
            fs.entropy_survivors
                .retain(|&(_, ce)| !ce.is_finite() || ce <= cutoff);
            if fs.entropy_survivors.len() == 1 && fs.entropy_survivors[0].0 == peak_tag {
                let (g, dl) = if miss_n == 0 {
                    (peak_tag, peak_pref_n >= fs.suf_cnt[peak_tag + 1])
                } else {
                    (peak_tag >> 1, (peak_tag & 1) == 0)
                };
                let suf_off = (g + 1) * k;
                let suf_w = fs.suf_w[g + 1];
                let (gain, wl, wr) = if miss_n == 0 {
                    let gain = eval_multiclass_gain(
                        criterion,
                        parent_entropy,
                        &fs.mc_peak_pref_cw[..k],
                        peak_pref_w,
                        &fs.suf_mc_cw[suf_off..suf_off + k],
                        suf_w,
                        parent_w,
                        inv_w_root,
                    );
                    (gain, peak_pref_w, suf_w)
                } else if dl {
                    for c in 0..k {
                        fs.mc_trial_cw[c] = fs.mc_peak_pref_cw[c] + fs.mc_miss_cw[c];
                    }
                    let wl = peak_pref_w + miss_w;
                    let gain = eval_multiclass_gain(
                        criterion,
                        parent_entropy,
                        &fs.mc_trial_cw[..k],
                        wl,
                        &fs.suf_mc_cw[suf_off..suf_off + k],
                        suf_w,
                        parent_w,
                        inv_w_root,
                    );
                    (gain, wl, suf_w)
                } else {
                    for c in 0..k {
                        fs.mc_trial_cw[c] = fs.suf_mc_cw[suf_off + c] + fs.mc_miss_cw[c];
                    }
                    let wr = suf_w + miss_w;
                    let gain = eval_multiclass_gain(
                        criterion,
                        parent_entropy,
                        &fs.mc_peak_pref_cw[..k],
                        peak_pref_w,
                        &fs.mc_trial_cw[..k],
                        wr,
                        parent_w,
                        inv_w_root,
                    );
                    (gain, peak_pref_w, wr)
                };
                if gain.is_finite() && gain > min_imp {
                    let threshold = mc_threshold_at(coord, fs, g);
                    fs.try_accept_num(
                        ExactSplitCandidate {
                            feature: feat_u32,
                            gain,
                            is_categorical: false,
                            threshold,
                            default_left: dl,
                            cat_words: 0,
                        },
                        wl,
                        wr,
                        min_imp,
                        false,
                    );
                }
            } else if !fs.entropy_survivors.is_empty() {
                let last_tag = fs.entropy_survivors[fs.entropy_survivors.len() - 1].0;
                let max_g = if miss_n == 0 { last_tag } else { last_tag >> 1 };
                fs.mc_pref_cw[..k].fill(0.0);
                let mut rep_multi = 0usize;
                let mut rep_pref_n = 0u32;
                let mut rep_pref_w = 0.0_f64;
                let mut s_idx = 0usize;
                let n_surv = fs.entropy_survivors.len();
                let mut local_best: Option<(f64, usize, bool, f64, f64)> = None;

                for g in 0..=max_g {
                    let single_cls = fs.grp_single_cls[g];
                    if single_cls != u16::MAX {
                        fs.mc_pref_cw[usize::from(single_cls)] += fs.grp_w[g];
                    } else {
                        let m_off = rep_multi * k;
                        rep_multi += 1;
                        for c in 0..k {
                            fs.mc_pref_cw[c] += fs.grp_mc_cw[m_off + c];
                        }
                    }
                    rep_pref_n += fs.grp_cnt[g];
                    rep_pref_w += fs.grp_w[g];
                    let suf_n = fs.suf_cnt[g + 1];
                    let suf_w = fs.suf_w[g + 1];
                    let suf_off = (g + 1) * k;

                    while s_idx < n_surv {
                        let tag = fs.entropy_survivors[s_idx].0;
                        let sg = if miss_n == 0 { tag } else { tag >> 1 };
                        if sg != g {
                            break;
                        }
                        s_idx += 1;
                        let dl = if miss_n == 0 {
                            rep_pref_n >= suf_n
                        } else {
                            (tag & 1) == 0
                        };
                        let (gain, wl, wr) = if miss_n == 0 {
                            let gain = eval_multiclass_gain(
                                criterion,
                                parent_entropy,
                                &fs.mc_pref_cw[..k],
                                rep_pref_w,
                                &fs.suf_mc_cw[suf_off..suf_off + k],
                                suf_w,
                                parent_w,
                                inv_w_root,
                            );
                            (gain, rep_pref_w, suf_w)
                        } else if dl {
                            for c in 0..k {
                                fs.mc_trial_cw[c] = fs.mc_pref_cw[c] + fs.mc_miss_cw[c];
                            }
                            let wl = rep_pref_w + miss_w;
                            let gain = eval_multiclass_gain(
                                criterion,
                                parent_entropy,
                                &fs.mc_trial_cw[..k],
                                wl,
                                &fs.suf_mc_cw[suf_off..suf_off + k],
                                suf_w,
                                parent_w,
                                inv_w_root,
                            );
                            (gain, wl, suf_w)
                        } else {
                            for c in 0..k {
                                fs.mc_trial_cw[c] = fs.suf_mc_cw[suf_off + c] + fs.mc_miss_cw[c];
                            }
                            let wr = suf_w + miss_w;
                            let gain = eval_multiclass_gain(
                                criterion,
                                parent_entropy,
                                &fs.mc_pref_cw[..k],
                                rep_pref_w,
                                &fs.mc_trial_cw[..k],
                                wr,
                                parent_w,
                                inv_w_root,
                            );
                            (gain, rep_pref_w, wr)
                        };
                        if gain.is_finite()
                            && gain > min_imp
                            && local_best.is_none_or(|(bg, _, _, _, _)| gain > bg)
                        {
                            local_best = Some((gain, g, dl, wl, wr));
                        }
                    }
                }

                if let Some((gain, g, dl, wl, wr)) = local_best {
                    let threshold = mc_threshold_at(coord, fs, g);
                    fs.try_accept_num(
                        ExactSplitCandidate {
                            feature: feat_u32,
                            gain,
                            is_categorical: false,
                            threshold,
                            default_left: dl,
                            cat_words: 0,
                        },
                        wl,
                        wr,
                        min_imp,
                        false,
                    );
                }
            }
        }

        if allow_fb_now
            && fs.best.is_none()
            && let Some((bal, g, dl)) = local_fb
        {
            let threshold = mc_threshold_at(coord, fs, g);
            fs.try_accept_num(
                ExactSplitCandidate {
                    feature: feat_u32,
                    gain: 0.0,
                    is_categorical: false,
                    threshold,
                    default_left: dl,
                    cat_words: 0,
                },
                bal,
                bal,
                min_imp,
                true,
            );
        }

        if miss_n > 0 && fin_n >= min_leaf && miss_n >= min_leaf {
            let gain = eval_multiclass_gain(
                criterion,
                parent_entropy,
                &fs.suf_mc_cw[0..k],
                fin_w,
                &fs.mc_miss_cw[..k],
                miss_w,
                parent_w,
                inv_w_root,
            );
            fs.try_accept_num(
                ExactSplitCandidate {
                    feature: feat_u32,
                    gain,
                    is_categorical: false,
                    threshold: f64::INFINITY,
                    default_left: false,
                    cat_words: 0,
                },
                fin_w,
                miss_w,
                min_imp,
                allow_fb,
            );
        }
        return;
    }

    // Weighted Gini (or extreme-scale weighted Entropy outside `[1e-250, 1e250]`):
    // direct exact scan with single-class fast prefix updates and deferred midpoint.
    fs.mc_pref_cw[..k].fill(0.0);
    let mut multi_idx = 0usize;
    let mut pref_n = 0u32;
    let mut pref_w = 0.0_f64;
    let mut local_best: Option<(f64, usize, bool, f64, f64)> = None;
    let mut local_fb: Option<(f64, usize, bool)> = None;

    for g in 0..n_groups.saturating_sub(1) {
        let single_cls = fs.grp_single_cls[g];
        if single_cls != u16::MAX {
            fs.mc_pref_cw[usize::from(single_cls)] += fs.grp_w[g];
        } else {
            let m_off = multi_idx * k;
            multi_idx += 1;
            for c in 0..k {
                fs.mc_pref_cw[c] += fs.grp_mc_cw[m_off + c];
            }
        }
        pref_n += fs.grp_cnt[g];
        pref_w += fs.grp_w[g];
        let suf_n = fs.suf_cnt[g + 1];
        let suf_w = fs.suf_w[g + 1];
        let suf_off = (g + 1) * k;

        if miss_n > 0 {
            if pref_n + miss_n >= min_leaf && suf_n >= min_leaf {
                for c in 0..k {
                    fs.mc_trial_cw[c] = fs.mc_pref_cw[c] + fs.mc_miss_cw[c];
                }
                let wl = pref_w + miss_w;
                let gain = eval_multiclass_gain(
                    criterion,
                    parent_entropy,
                    &fs.mc_trial_cw[..k],
                    wl,
                    &fs.suf_mc_cw[suf_off..suf_off + k],
                    suf_w,
                    parent_w,
                    inv_w_root,
                );
                if gain.is_finite() && gain > min_imp {
                    if local_best.is_none_or(|(bg, _, _, _, _)| gain > bg) {
                        local_best = Some((gain, g, true, wl, suf_w));
                    }
                } else if allow_fb_now && local_best.is_none() && wl > 0.0 && suf_w > 0.0 {
                    let bal = wl.min(suf_w);
                    if local_fb.is_none_or(|(bbal, _, _)| bal > bbal) {
                        local_fb = Some((bal, g, true));
                    }
                }
            }
            if pref_n >= min_leaf && suf_n + miss_n >= min_leaf {
                for c in 0..k {
                    fs.mc_trial_cw[c] = fs.suf_mc_cw[suf_off + c] + fs.mc_miss_cw[c];
                }
                let wr = suf_w + miss_w;
                let gain = eval_multiclass_gain(
                    criterion,
                    parent_entropy,
                    &fs.mc_pref_cw[..k],
                    pref_w,
                    &fs.mc_trial_cw[..k],
                    wr,
                    parent_w,
                    inv_w_root,
                );
                if gain.is_finite() && gain > min_imp {
                    if local_best.is_none_or(|(bg, _, _, _, _)| gain > bg) {
                        local_best = Some((gain, g, false, pref_w, wr));
                    }
                } else if allow_fb_now && local_best.is_none() && pref_w > 0.0 && wr > 0.0 {
                    let bal = pref_w.min(wr);
                    if local_fb.is_none_or(|(bbal, _, _)| bal > bbal) {
                        local_fb = Some((bal, g, false));
                    }
                }
            }
        } else if pref_n >= min_leaf && suf_n >= min_leaf {
            let gain = eval_multiclass_gain(
                criterion,
                parent_entropy,
                &fs.mc_pref_cw[..k],
                pref_w,
                &fs.suf_mc_cw[suf_off..suf_off + k],
                suf_w,
                parent_w,
                inv_w_root,
            );
            let dl = pref_n >= suf_n;
            if gain.is_finite() && gain > min_imp {
                if local_best.is_none_or(|(bg, _, _, _, _)| gain > bg) {
                    local_best = Some((gain, g, dl, pref_w, suf_w));
                }
            } else if allow_fb_now && local_best.is_none() && pref_w > 0.0 && suf_w > 0.0 {
                let bal = pref_w.min(suf_w);
                if local_fb.is_none_or(|(bbal, _, _)| bal > bbal) {
                    local_fb = Some((bal, g, dl));
                }
            }
        }
    }

    if let Some((gain, g, dl, wl, wr)) = local_best {
        let threshold = mc_threshold_at(coord, fs, g);
        fs.try_accept_num(
            ExactSplitCandidate {
                feature: feat_u32,
                gain,
                is_categorical: false,
                threshold,
                default_left: dl,
                cat_words: 0,
            },
            wl,
            wr,
            min_imp,
            false,
        );
    } else if let Some((bal, g, dl)) = local_fb {
        let threshold = mc_threshold_at(coord, fs, g);
        fs.try_accept_num(
            ExactSplitCandidate {
                feature: feat_u32,
                gain: 0.0,
                is_categorical: false,
                threshold,
                default_left: dl,
                cat_words: 0,
            },
            bal,
            bal,
            min_imp,
            true,
        );
    }

    if miss_n > 0 && fin_n >= min_leaf && miss_n >= min_leaf {
        let gain = eval_multiclass_gain(
            criterion,
            parent_entropy,
            &fs.suf_mc_cw[0..k],
            fin_w,
            &fs.mc_miss_cw[..k],
            miss_w,
            parent_w,
            inv_w_root,
        );
        fs.try_accept_num(
            ExactSplitCandidate {
                feature: feat_u32,
                gain,
                is_categorical: false,
                threshold: f64::INFINITY,
                default_left: false,
                cat_words: 0,
            },
            fin_w,
            miss_w,
            min_imp,
            allow_fb,
        );
    }
}

/// Updates feature-local best / fallback state for a single evaluated scalar cut during a
/// descending-group reverse scan (where every later finite cut has strictly smaller threshold and,
/// at equal group `g`, `default_left == true` is evaluated after `default_left == false`).
///
/// For `cut_idx == PURE_MISSING_CUT_IDX`, `f64::INFINITY` is strictly larger than any finite
/// threshold, so it only replaces an existing finite winner on a strict improvement (`>`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn update_local_scalar_best(
    gain: f64,
    cut_idx: usize,
    default_left: bool,
    w_l: f64,
    w_r: f64,
    min_imp: f64,
    allow_fb_now: bool,
    prev_best_gain: f64,
    raw_scale: f64,
    local_best: &mut Option<(f64, usize, bool)>,
    local_fb: &mut Option<(f64, usize, bool)>,
    best_raw_thresh: &mut f64,
) {
    let is_pure_miss = cut_idx == PURE_MISSING_CUT_IDX;
    if gain.is_finite() && gain > min_imp {
        let replace = match *local_best {
            None => true,
            Some((bg, _, _)) => {
                if is_pure_miss {
                    gain > bg
                } else {
                    gain >= bg
                }
            }
        };
        if replace {
            *local_best = Some((gain, cut_idx, default_left));
            let floor = gain.max(prev_best_gain);
            if floor >= 1e-290 && raw_scale.is_finite() {
                let scaled = floor * raw_scale;
                if scaled >= 1e-290 && scaled.is_finite() {
                    *best_raw_thresh = scaled * (1.0 - 1e-11);
                }
            }
        }
    } else if allow_fb_now && local_best.is_none() && w_l > 0.0 && w_r > 0.0 {
        let bal = w_l.min(w_r);
        let replace = match *local_fb {
            None => true,
            Some((bbal, _, _)) => {
                if is_pure_miss {
                    bal > bbal
                } else {
                    bal >= bbal
                }
            }
        };
        if replace {
            *local_fb = Some((bal, cut_idx, default_left));
        }
    }
}

/// Fused numerical feature evaluator for native `4B` `f32` order-key columns:
/// 1. Single-pass gather into packed `8B` `(key_u32 << 32 | payload_u32)` fused with radix
///    histogram counting (eliminating a separate count pass), inline `NaN` stats, and `O(m)`
///    constant-feature early exit.
/// 2. In-place hybrid `sort_unstable` / 4-pass 8-bit / 3-pass 11-11-10 LSD radix sort.
/// 3. Fused tie-group + prefix pass directly over `sorted_u64` (zero intermediate copies).
/// 4. Reverse suffix + split-scoring scan (exact zero-cancellation reverse suffix sums in
///    registers, proven division-free exact filter for MSE/Gini, and deferred single midpoint
///    decoding per feature).
///
/// When `packed_mult == true`, each element of `structure_rows` packs `(row_id << 8) | mult`
/// (`mult in 1..=255`), cutting gather, sort, and tie-group work by ~37% on bootstrapped trees
/// while preserving exact `0`-ULP summation order.
#[allow(clippy::too_many_arguments)]
fn evaluate_exact_numerical_f32(
    ctx: &ExactSharedContext,
    feat_u32: u32,
    structure_rows: &[u32],
    packed_mult: bool,
    use_presort: bool,
    row_mult: &[u32],
    row_mult_u8: Option<&[u8]>,
    parent_w: f64,
    parent_entropy: f64,
    inv_w_root: f64,
    min_imp: f64,
    allow_fb: bool,
    fs: &mut ExactFeatureScratch,
) -> bool {
    let f = feat_u32 as usize;
    let m_entries = structure_rows.len();
    if m_entries == 0 {
        return false;
    }
    let col_keys = ctx.dataset.col_slice_f32(f);
    let has_missing = ctx.dataset.has_missing_col[f];
    let num_classes = ctx.num_classes();
    let is_mc = num_classes >= 3;
    let min_leaf = ctx.spec.min_samples_leaf;

    let mut miss_n = 0u32;
    let mut miss_g = 0.0_f64;
    let mut miss_w = 0.0_f64;
    if is_mc {
        fs.mc_miss_cw.fill(0.0);
        fs.mc_miss_cnt.fill(0);
    }

    // Fused single-pass sequential presort scan when unweighted & compact `u8` multiplicities
    // are available: eliminates random `col_keys[r]` reads and intermediate `fs.sort_u64` traffic.
    let fused_presort_u8 = if use_presort && ctx.weights_f64.is_none() {
        row_mult_u8
    } else {
        None
    };

    if let Some(rm_u8) = fused_presort_u8 {
        if has_missing {
            let labels = ctx.labels.as_deref();
            for &entry in structure_rows {
                let (ru, mult) = if packed_mult {
                    ((entry >> 8) as usize, entry & 0xff)
                } else {
                    (entry as usize, 1u32)
                };
                if col_keys[ru] == F32_ORDER_KEY_NAN {
                    miss_n += mult;
                    miss_w += f64::from(mult);
                    if !is_mc {
                        let g_r = ctx.scalar_g[ru];
                        let m2 = if mult >= 2 { g_r } else { 0.0 };
                        let m3 = if mult >= 3 { g_r } else { 0.0 };
                        miss_g = ((miss_g + g_r) + m2) + m3;
                        if mult > 3 {
                            for _ in 3..mult {
                                miss_g += g_r;
                            }
                        }
                    } else if let Some(lbls) = labels {
                        let cls = usize::from(lbls[ru]);
                        fs.mc_miss_cw[cls] += f64::from(mult);
                        fs.mc_miss_cnt[cls] += mult;
                    }
                }
            }
        }
        let p_start = ctx.dataset.presorted_offsets[f];
        let p_end = ctx.dataset.presorted_offsets[f + 1];
        let presorted = &ctx.dataset.presorted_finite_pairs_f32[p_start..p_end];

        if !is_mc {
            let scalar_g = ctx.scalar_g.as_slice();
            let groups_buf = fs.scalar_groups_f32.as_mut_slice();
            let mut n_groups = 0usize;
            let mut abs_g_sum = 0.0_f64;
            let mut has_first = false;
            let mut cur_key = 0u32;
            let mut cur_cnt = 0u32;
            let mut cur_g = 0.0_f64;
            let mut pref_n = 0u32;
            let mut pref_g = 0.0_f64;

            for &pair in presorted {
                let r = pair as u32 as usize;
                let mult = u32::from(rm_u8[r]);
                if mult == 0 {
                    continue;
                }
                let k = (pair >> 32) as u32;
                let gr = scalar_g[r];
                if !has_first {
                    has_first = true;
                    cur_key = k;
                    cur_cnt = mult;
                    if mult == 1 {
                        cur_g = gr;
                    } else {
                        let m2 = gr;
                        let m3 = if mult >= 3 { gr } else { 0.0 };
                        let mut g_val = (gr + m2) + m3;
                        if mult > 3 {
                            for _ in 3..mult {
                                g_val += gr;
                            }
                        }
                        cur_g = g_val;
                    }
                } else if k != cur_key {
                    pref_n += cur_cnt;
                    pref_g += cur_g;
                    abs_g_sum += cur_g.abs();
                    groups_buf[n_groups] = ScalarGroupF32 {
                        key: cur_key,
                        pref_n,
                        grp_g: cur_g,
                        pref_g,
                    };
                    n_groups += 1;
                    cur_key = k;
                    cur_cnt = mult;
                    if mult == 1 {
                        cur_g = gr;
                    } else {
                        let m2 = gr;
                        let m3 = if mult >= 3 { gr } else { 0.0 };
                        let mut g_val = (gr + m2) + m3;
                        if mult > 3 {
                            for _ in 3..mult {
                                g_val += gr;
                            }
                        }
                        cur_g = g_val;
                    }
                } else {
                    cur_cnt += mult;
                    if mult == 1 {
                        cur_g += gr;
                    } else {
                        let m2 = gr;
                        let m3 = if mult >= 3 { gr } else { 0.0 };
                        cur_g = ((cur_g + gr) + m2) + m3;
                        if mult > 3 {
                            for _ in 3..mult {
                                cur_g += gr;
                            }
                        }
                    }
                }
            }

            if !has_first {
                return false;
            }
            pref_n += cur_cnt;
            pref_g += cur_g;
            abs_g_sum += cur_g.abs();
            groups_buf[n_groups] = ScalarGroupF32 {
                key: cur_key,
                pref_n,
                grp_g: cur_g,
                pref_g,
            };
            n_groups += 1;
            if n_groups == 1 && miss_n == 0 {
                return false;
            }
            return score_exact_scalar_f32_groups(
                ctx,
                feat_u32,
                n_groups,
                abs_g_sum,
                miss_n,
                miss_g,
                miss_w,
                min_leaf,
                parent_w,
                parent_entropy,
                inv_w_root,
                min_imp,
                allow_fb,
                fs,
            );
        } else {
            let ForestTask::MulticlassClassification { criterion, .. } = ctx.task else {
                return false;
            };
            let Some(labels) = ctx.labels.as_deref() else {
                return false;
            };
            let k = num_classes;
            fs.grp_key.clear();
            fs.grp_cnt.clear();
            fs.grp_single_cls.clear();
            fs.mc_fin_cnt[..k].fill(0);

            let mut n_groups = 0usize;
            let mut n_multi = 0usize;
            let mut fin_n_unweighted = 0u32;
            let mut has_first = false;
            let mut cur_key = 0u32;
            let mut cur_cnt = 0u32;
            let mut cur_cls = 0u16;

            for &pair in presorted {
                let r = pair as u32 as usize;
                let mult = u32::from(rm_u8[r]);
                if mult == 0 {
                    continue;
                }
                let key = (pair >> 32) as u32;
                let cls = usize::from(labels[r]);
                fs.mc_fin_cnt[cls] += mult;
                fin_n_unweighted += mult;
                if !has_first {
                    has_first = true;
                    cur_key = key;
                    cur_cnt = mult;
                    cur_cls = cls as u16;
                } else if key != cur_key {
                    fs.grp_key.push(cur_key);
                    fs.grp_cnt.push(cur_cnt);
                    fs.grp_single_cls.push(cur_cls);
                    n_groups += 1;
                    cur_key = key;
                    cur_cnt = mult;
                    cur_cls = cls as u16;
                } else if cur_cls == cls as u16 {
                    cur_cnt += mult;
                } else if cur_cls != u16::MAX {
                    let off = n_multi * k;
                    fs.grp_mc_cw[off..off + k].fill(0.0);
                    fs.grp_mc_cw[off + usize::from(cur_cls)] = f64::from(cur_cnt);
                    fs.grp_mc_cw[off + cls] = f64::from(mult);
                    cur_cnt += mult;
                    cur_cls = u16::MAX;
                    n_multi += 1;
                } else {
                    let off = (n_multi - 1) * k;
                    fs.grp_mc_cw[off + cls] += f64::from(mult);
                    cur_cnt += mult;
                }
            }

            if !has_first {
                return false;
            }
            fs.grp_key.push(cur_key);
            fs.grp_cnt.push(cur_cnt);
            fs.grp_single_cls.push(cur_cls);
            n_groups += 1;

            if n_groups == 1 && miss_n == 0 {
                return false;
            }

            score_exact_mc_groups(
                McGroupCoord::F32,
                criterion,
                feat_u32,
                k,
                n_groups,
                n_multi,
                true,
                &ctx.unit_xlnx,
                fin_n_unweighted,
                miss_n,
                miss_w,
                min_leaf,
                parent_w,
                parent_entropy,
                inv_w_root,
                min_imp,
                allow_fb,
                fs,
            );
            return true;
        }
    }

    let sorted: &[u64] = if use_presort {
        let p_start = ctx.dataset.presorted_offsets[f];
        let p_end = ctx.dataset.presorted_offsets[f + 1];
        let mut n_fin = 0usize;
        if packed_mult {
            for &pair in &ctx.dataset.presorted_finite_pairs_f32[p_start..p_end] {
                let r = pair as u32;
                let mult = row_mult_u8
                    .map_or_else(|| row_mult[r as usize], |rm| u32::from(rm[r as usize]));
                if mult > 0 {
                    fs.sort_u64[n_fin] =
                        (pair & 0xffff_ffff_0000_0000) | u64::from((r << 8) | mult);
                    n_fin += 1;
                }
            }
        } else {
            for &pair in &ctx.dataset.presorted_finite_pairs_f32[p_start..p_end] {
                let r = pair as u32;
                let mult = row_mult_u8
                    .map_or_else(|| row_mult[r as usize], |rm| u32::from(rm[r as usize]));
                if mult > 0 {
                    for _ in 0..mult {
                        fs.sort_u64[n_fin] = pair;
                        n_fin += 1;
                    }
                }
            }
        }
        if has_missing {
            let labels = ctx.labels.as_deref();
            let weights = ctx.weights_f64.as_deref();
            for &entry in structure_rows {
                let (ru, mult) = if packed_mult {
                    ((entry >> 8) as usize, entry & 0xff)
                } else {
                    (entry as usize, 1u32)
                };
                if col_keys[ru] == F32_ORDER_KEY_NAN {
                    miss_n += mult;
                    let w = weights.map_or(1.0_f64, |ws| ws[ru]);
                    if mult == 1 {
                        miss_w += w;
                        if !is_mc {
                            miss_g += ctx.scalar_g[ru];
                        } else if let Some(lbls) = labels {
                            let cls = usize::from(lbls[ru]);
                            fs.mc_miss_cw[cls] += w;
                            fs.mc_miss_cnt[cls] += 1;
                        }
                    } else {
                        let g_r = if !is_mc { ctx.scalar_g[ru] } else { 0.0 };
                        for _ in 0..mult {
                            miss_w += w;
                            if !is_mc {
                                miss_g += g_r;
                            } else if let Some(lbls) = labels {
                                let cls = usize::from(lbls[ru]);
                                fs.mc_miss_cw[cls] += w;
                                fs.mc_miss_cnt[cls] += 1;
                            }
                        }
                    }
                }
            }
        }
        if n_fin == 0 {
            return false;
        }
        &fs.sort_u64[..n_fin]
    } else if !has_missing {
        let first_r = if packed_mult {
            (structure_rows[0] >> 8) as usize
        } else {
            structure_rows[0] as usize
        };
        let first_k = col_keys[first_r];
        let mut all_eq = true;
        let sort_dst = &mut fs.sort_u64[..m_entries];
        if m_entries >= RADIX_11BIT_MIN_LEN {
            let mut c0 = [0u32; 2048];
            let mut c1 = [0u32; 2048];
            let mut c2 = [0u32; 1024];
            if packed_mult {
                for (dst, &entry) in sort_dst.iter_mut().zip(structure_rows.iter()) {
                    let k = col_keys[(entry >> 8) as usize];
                    if k != first_k {
                        all_eq = false;
                    }
                    let ku = k as usize;
                    c0[ku & 0x7ff] += 1;
                    c1[(ku >> 11) & 0x7ff] += 1;
                    c2[ku >> 22] += 1;
                    *dst = (u64::from(k) << 32) | u64::from(entry);
                }
            } else {
                for (dst, &r) in sort_dst.iter_mut().zip(structure_rows.iter()) {
                    let k = col_keys[r as usize];
                    if k != first_k {
                        all_eq = false;
                    }
                    let ku = k as usize;
                    c0[ku & 0x7ff] += 1;
                    c1[(ku >> 11) & 0x7ff] += 1;
                    c2[ku >> 22] += 1;
                    *dst = (u64::from(k) << 32) | u64::from(r);
                }
            }
            if all_eq {
                return false;
            }
            radix_scatter_11bit(sort_dst, &mut fs.radix_tmp[..m_entries], c0, c1, c2)
        } else if m_entries >= RADIX_SORT_MIN_LEN {
            let mut c0 = [0u32; 256];
            let mut c1 = [0u32; 256];
            let mut c2 = [0u32; 256];
            let mut c3 = [0u32; 256];
            if packed_mult {
                for (dst, &entry) in sort_dst.iter_mut().zip(structure_rows.iter()) {
                    let k = col_keys[(entry >> 8) as usize];
                    if k != first_k {
                        all_eq = false;
                    }
                    c0[(k & 0xff) as usize] += 1;
                    c1[((k >> 8) & 0xff) as usize] += 1;
                    c2[((k >> 16) & 0xff) as usize] += 1;
                    c3[(k >> 24) as usize] += 1;
                    *dst = (u64::from(k) << 32) | u64::from(entry);
                }
            } else {
                for (dst, &r) in sort_dst.iter_mut().zip(structure_rows.iter()) {
                    let k = col_keys[r as usize];
                    if k != first_k {
                        all_eq = false;
                    }
                    c0[(k & 0xff) as usize] += 1;
                    c1[((k >> 8) & 0xff) as usize] += 1;
                    c2[((k >> 16) & 0xff) as usize] += 1;
                    c3[(k >> 24) as usize] += 1;
                    *dst = (u64::from(k) << 32) | u64::from(r);
                }
            }
            if all_eq {
                return false;
            }
            radix_scatter_8bit(sort_dst, &mut fs.radix_tmp[..m_entries], c0, c1, c2, c3)
        } else {
            if packed_mult {
                for (dst, &entry) in sort_dst.iter_mut().zip(structure_rows.iter()) {
                    let k = col_keys[(entry >> 8) as usize];
                    if k != first_k {
                        all_eq = false;
                    }
                    *dst = (u64::from(k) << 32) | u64::from(entry);
                }
            } else {
                for (dst, &r) in sort_dst.iter_mut().zip(structure_rows.iter()) {
                    let k = col_keys[r as usize];
                    if k != first_k {
                        all_eq = false;
                    }
                    *dst = (u64::from(k) << 32) | u64::from(r);
                }
            }
            if all_eq {
                return false;
            }
            sort_dst.sort_unstable();
            sort_dst
        }
    } else {
        let labels = ctx.labels.as_deref();
        let weights = ctx.weights_f64.as_deref();
        let mut first_k: Option<u32> = None;
        let mut all_eq = true;
        let mut n_fin = 0usize;
        for &entry in structure_rows {
            let (ru, mult) = if packed_mult {
                ((entry >> 8) as usize, entry & 0xff)
            } else {
                (entry as usize, 1u32)
            };
            let k = col_keys[ru];
            if k == F32_ORDER_KEY_NAN {
                miss_n += mult;
                let w = weights.map_or(1.0_f64, |ws| ws[ru]);
                if mult == 1 {
                    miss_w += w;
                    if !is_mc {
                        miss_g += ctx.scalar_g[ru];
                    } else if let Some(lbls) = labels {
                        let cls = usize::from(lbls[ru]);
                        fs.mc_miss_cw[cls] += w;
                        fs.mc_miss_cnt[cls] += 1;
                    }
                } else {
                    let g_r = if !is_mc { ctx.scalar_g[ru] } else { 0.0 };
                    for _ in 0..mult {
                        miss_w += w;
                        if !is_mc {
                            miss_g += g_r;
                        } else if let Some(lbls) = labels {
                            let cls = usize::from(lbls[ru]);
                            fs.mc_miss_cw[cls] += w;
                            fs.mc_miss_cnt[cls] += 1;
                        }
                    }
                }
            } else {
                match first_k {
                    None => first_k = Some(k),
                    Some(k0) if k != k0 => all_eq = false,
                    _ => {}
                }
                fs.sort_u64[n_fin] = (u64::from(k) << 32) | u64::from(entry);
                n_fin += 1;
            }
        }
        if n_fin == 0 || (all_eq && miss_n == 0) {
            return false;
        }
        if all_eq {
            &fs.sort_u64[..n_fin]
        } else {
            sort_packed_u64_by_hi32(&mut fs.sort_u64[..n_fin], &mut fs.radix_tmp[..n_fin])
        }
    };

    if !is_mc {
        let scalar_g = ctx.scalar_g.as_slice();
        let groups_buf = fs.scalar_groups_f32.as_mut_slice();
        let mut n_groups = 0usize;
        let mut abs_g_sum = 0.0_f64;

        if let Some(weights) = ctx.weights_f64.as_deref() {
            fs.grp_w.clear();
            fs.pref_w.clear();
            let first = sorted[0];
            let mut cur_key = (first >> 32) as u32;
            let (r0, m0) = if packed_mult {
                let p = first as u32;
                ((p >> 8) as usize, p & 0xff)
            } else {
                (first as u32 as usize, 1u32)
            };
            let mut cur_cnt = m0;
            let mut cur_g = 0.0_f64;
            let mut cur_w = 0.0_f64;
            if m0 == 1 {
                cur_g = scalar_g[r0];
                cur_w = weights[r0];
            } else {
                let g0 = scalar_g[r0];
                let w0 = weights[r0];
                for _ in 0..m0 {
                    cur_g += g0;
                    cur_w += w0;
                }
            }
            let mut pref_n = 0u32;
            let mut pref_g = 0.0_f64;
            let mut pref_w = 0.0_f64;

            for &packed in &sorted[1..] {
                let k = (packed >> 32) as u32;
                let (r, mult) = if packed_mult {
                    let p = packed as u32;
                    ((p >> 8) as usize, p & 0xff)
                } else {
                    (packed as u32 as usize, 1u32)
                };
                if k != cur_key {
                    pref_n += cur_cnt;
                    pref_g += cur_g;
                    pref_w += cur_w;
                    abs_g_sum += cur_g.abs();
                    groups_buf[n_groups] = ScalarGroupF32 {
                        key: cur_key,
                        pref_n,
                        grp_g: cur_g,
                        pref_g,
                    };
                    n_groups += 1;
                    fs.grp_w.push(cur_w);
                    fs.pref_w.push(pref_w);
                    cur_key = k;
                    cur_cnt = mult;
                    if mult == 1 {
                        cur_g = scalar_g[r];
                        cur_w = weights[r];
                    } else {
                        cur_g = 0.0;
                        cur_w = 0.0;
                        let gr = scalar_g[r];
                        let wr = weights[r];
                        for _ in 0..mult {
                            cur_g += gr;
                            cur_w += wr;
                        }
                    }
                } else {
                    cur_cnt += mult;
                    if mult == 1 {
                        cur_g += scalar_g[r];
                        cur_w += weights[r];
                    } else {
                        let gr = scalar_g[r];
                        let wr = weights[r];
                        for _ in 0..mult {
                            cur_g += gr;
                            cur_w += wr;
                        }
                    }
                }
            }
            pref_n += cur_cnt;
            pref_g += cur_g;
            pref_w += cur_w;
            abs_g_sum += cur_g.abs();
            groups_buf[n_groups] = ScalarGroupF32 {
                key: cur_key,
                pref_n,
                grp_g: cur_g,
                pref_g,
            };
            n_groups += 1;
            fs.grp_w.push(cur_w);
            fs.pref_w.push(pref_w);
        } else if packed_mult {
            let first = sorted[0];
            let mut cur_key = (first >> 32) as u32;
            let p0 = first as u32;
            let r0 = (p0 >> 8) as usize;
            let m0 = p0 & 0xff;
            let mut cur_cnt = m0;
            let g0 = scalar_g[r0];
            let mut cur_g = (g0 + if m0 >= 2 { g0 } else { 0.0 }) + if m0 >= 3 { g0 } else { 0.0 };
            if m0 > 3 {
                for _ in 3..m0 {
                    cur_g += g0;
                }
            }
            let mut pref_n = 0u32;
            let mut pref_g = 0.0_f64;

            for &packed in &sorted[1..] {
                let k = (packed >> 32) as u32;
                let p = packed as u32;
                let r = (p >> 8) as usize;
                let mult = p & 0xff;
                let gr = scalar_g[r];
                if k != cur_key {
                    pref_n += cur_cnt;
                    pref_g += cur_g;
                    abs_g_sum += cur_g.abs();
                    groups_buf[n_groups] = ScalarGroupF32 {
                        key: cur_key,
                        pref_n,
                        grp_g: cur_g,
                        pref_g,
                    };
                    n_groups += 1;
                    cur_key = k;
                    cur_cnt = mult;
                    // Branchless for mult in 1..=3 (97% of bootstrap rows), 0-ULP exact.
                    let m2 = if mult >= 2 { gr } else { 0.0 };
                    let m3 = if mult >= 3 { gr } else { 0.0 };
                    let mut g_val = (gr + m2) + m3;
                    if mult > 3 {
                        for _ in 3..mult {
                            g_val += gr;
                        }
                    }
                    cur_g = g_val;
                } else {
                    cur_cnt += mult;
                    let m2 = if mult >= 2 { gr } else { 0.0 };
                    let m3 = if mult >= 3 { gr } else { 0.0 };
                    cur_g = ((cur_g + gr) + m2) + m3;
                    if mult > 3 {
                        for _ in 3..mult {
                            cur_g += gr;
                        }
                    }
                }
            }
            pref_n += cur_cnt;
            pref_g += cur_g;
            abs_g_sum += cur_g.abs();
            groups_buf[n_groups] = ScalarGroupF32 {
                key: cur_key,
                pref_n,
                grp_g: cur_g,
                pref_g,
            };
            n_groups += 1;
        } else {
            let first = sorted[0];
            let mut cur_key = (first >> 32) as u32;
            let r0 = first as u32 as usize;
            let mut cur_cnt = 1u32;
            let mut cur_g = scalar_g[r0];
            let mut pref_n = 0u32;
            let mut pref_g = 0.0_f64;

            for &packed in &sorted[1..] {
                let k = (packed >> 32) as u32;
                let r = packed as u32 as usize;
                if k != cur_key {
                    pref_n += cur_cnt;
                    pref_g += cur_g;
                    abs_g_sum += cur_g.abs();
                    groups_buf[n_groups] = ScalarGroupF32 {
                        key: cur_key,
                        pref_n,
                        grp_g: cur_g,
                        pref_g,
                    };
                    n_groups += 1;
                    cur_key = k;
                    cur_cnt = 1;
                    cur_g = scalar_g[r];
                } else {
                    cur_cnt += 1;
                    cur_g += scalar_g[r];
                }
            }
            pref_n += cur_cnt;
            pref_g += cur_g;
            abs_g_sum += cur_g.abs();
            groups_buf[n_groups] = ScalarGroupF32 {
                key: cur_key,
                pref_n,
                grp_g: cur_g,
                pref_g,
            };
            n_groups += 1;
        }

        if n_groups == 1 && miss_n == 0 {
            return false;
        }
        return score_exact_scalar_f32_groups(
            ctx,
            feat_u32,
            n_groups,
            abs_g_sum,
            miss_n,
            miss_g,
            miss_w,
            min_leaf,
            parent_w,
            parent_entropy,
            inv_w_root,
            min_imp,
            allow_fb,
            fs,
        );
    }

    // Multiclass (`K >= 3`) on `F32` storage: single-class-aware compact tie-grouping
    // dispatched to the unified `score_exact_mc_groups` kernel (`0`-ULP identical to `F64`).
    let ForestTask::MulticlassClassification { criterion, .. } = ctx.task else {
        return false;
    };
    let Some(labels) = ctx.labels.as_deref() else {
        return false;
    };
    let weights = ctx.weights_f64.as_deref();
    let is_unweighted = weights.is_none();
    let k = num_classes;
    fs.grp_key.clear();
    fs.grp_cnt.clear();
    fs.grp_single_cls.clear();
    if !is_unweighted {
        fs.grp_w.clear();
    } else {
        fs.mc_fin_cnt[..k].fill(0);
    }

    let mut n_groups = 0usize;
    let mut n_multi = 0usize;
    let mut fin_n_unweighted = 0u32;
    if let Some(ws) = weights {
        let first = sorted[0];
        let mut cur_key = (first >> 32) as u32;
        let (r0, m0) = if packed_mult {
            let p = first as u32;
            ((p >> 8) as usize, p & 0xff)
        } else {
            (first as u32 as usize, 1u32)
        };
        let w0_unit = ws[r0];
        let mut w0 = 0.0_f64;
        if m0 == 1 {
            w0 = w0_unit;
        } else {
            for _ in 0..m0 {
                w0 += w0_unit;
            }
        }
        let c0 = usize::from(labels[r0]);
        let mut cur_cnt = m0;
        let mut cur_w = w0;
        let mut cur_cls = c0 as u16;
        let mut cur_c0_w = w0;

        for &packed in &sorted[1..] {
            let key = (packed >> 32) as u32;
            let (r, mult) = if packed_mult {
                let p = packed as u32;
                ((p >> 8) as usize, p & 0xff)
            } else {
                (packed as u32 as usize, 1u32)
            };
            let w_unit = ws[r];
            let cls = usize::from(labels[r]);
            if key != cur_key {
                fs.grp_key.push(cur_key);
                fs.grp_cnt.push(cur_cnt);
                fs.grp_single_cls.push(cur_cls);
                fs.grp_w.push(cur_w);
                n_groups += 1;
                cur_key = key;
                cur_cnt = mult;
                let mut w_tot = 0.0_f64;
                if mult == 1 {
                    w_tot = w_unit;
                } else {
                    for _ in 0..mult {
                        w_tot += w_unit;
                    }
                }
                cur_w = w_tot;
                cur_cls = cls as u16;
                cur_c0_w = w_tot;
            } else {
                cur_cnt += mult;
                if mult == 1 {
                    cur_w += w_unit;
                    if cur_cls == cls as u16 {
                        cur_c0_w += w_unit;
                    } else if cur_cls != u16::MAX {
                        let off = n_multi * k;
                        fs.grp_mc_cw[off..off + k].fill(0.0);
                        fs.grp_mc_cw[off + usize::from(cur_cls)] = cur_c0_w;
                        fs.grp_mc_cw[off + cls] = w_unit;
                        cur_cls = u16::MAX;
                        n_multi += 1;
                    } else {
                        let off = (n_multi - 1) * k;
                        fs.grp_mc_cw[off + cls] += w_unit;
                    }
                } else {
                    for _ in 0..mult {
                        cur_w += w_unit;
                        if cur_cls == cls as u16 {
                            cur_c0_w += w_unit;
                        } else if cur_cls != u16::MAX {
                            let off = n_multi * k;
                            fs.grp_mc_cw[off..off + k].fill(0.0);
                            fs.grp_mc_cw[off + usize::from(cur_cls)] = cur_c0_w;
                            fs.grp_mc_cw[off + cls] = w_unit;
                            cur_cls = u16::MAX;
                            n_multi += 1;
                        } else {
                            let off = (n_multi - 1) * k;
                            fs.grp_mc_cw[off + cls] += w_unit;
                        }
                    }
                }
            }
        }
        fs.grp_key.push(cur_key);
        fs.grp_cnt.push(cur_cnt);
        fs.grp_single_cls.push(cur_cls);
        fs.grp_w.push(cur_w);
        n_groups += 1;
    } else if packed_mult {
        let first = sorted[0];
        let mut cur_key = (first >> 32) as u32;
        let p0 = first as u32;
        let r0 = (p0 >> 8) as usize;
        let m0 = p0 & 0xff;
        let c0 = usize::from(labels[r0]);
        fs.mc_fin_cnt[c0] += m0;
        fin_n_unweighted += m0;
        let mut cur_cnt = m0;
        let mut cur_cls = c0 as u16;

        for &packed in &sorted[1..] {
            let key = (packed >> 32) as u32;
            let p = packed as u32;
            let r = (p >> 8) as usize;
            let mult = p & 0xff;
            let cls = usize::from(labels[r]);
            fs.mc_fin_cnt[cls] += mult;
            fin_n_unweighted += mult;
            if key != cur_key {
                fs.grp_key.push(cur_key);
                fs.grp_cnt.push(cur_cnt);
                fs.grp_single_cls.push(cur_cls);
                n_groups += 1;
                cur_key = key;
                cur_cnt = mult;
                cur_cls = cls as u16;
            } else if cur_cls == cls as u16 {
                cur_cnt += mult;
            } else if cur_cls != u16::MAX {
                let off = n_multi * k;
                fs.grp_mc_cw[off..off + k].fill(0.0);
                fs.grp_mc_cw[off + usize::from(cur_cls)] = f64::from(cur_cnt);
                fs.grp_mc_cw[off + cls] = f64::from(mult);
                cur_cnt += mult;
                cur_cls = u16::MAX;
                n_multi += 1;
            } else {
                let off = (n_multi - 1) * k;
                fs.grp_mc_cw[off + cls] += f64::from(mult);
                cur_cnt += mult;
            }
        }
        fs.grp_key.push(cur_key);
        fs.grp_cnt.push(cur_cnt);
        fs.grp_single_cls.push(cur_cls);
        n_groups += 1;
    } else {
        let first = sorted[0];
        let mut cur_key = (first >> 32) as u32;
        let r0 = first as u32 as usize;
        let c0 = usize::from(labels[r0]);
        fs.mc_fin_cnt[c0] += 1;
        let mut cur_cnt = 1u32;
        let mut cur_cls = c0 as u16;

        for &packed in &sorted[1..] {
            let key = (packed >> 32) as u32;
            let r = packed as u32 as usize;
            let cls = usize::from(labels[r]);
            fs.mc_fin_cnt[cls] += 1;
            if key != cur_key {
                fs.grp_key.push(cur_key);
                fs.grp_cnt.push(cur_cnt);
                fs.grp_single_cls.push(cur_cls);
                n_groups += 1;
                cur_key = key;
                cur_cnt = 1;
                cur_cls = cls as u16;
            } else {
                if cur_cls == cls as u16 {
                    cur_cnt += 1;
                } else if cur_cls != u16::MAX {
                    let off = n_multi * k;
                    fs.grp_mc_cw[off..off + k].fill(0.0);
                    fs.grp_mc_cw[off + usize::from(cur_cls)] = f64::from(cur_cnt);
                    fs.grp_mc_cw[off + cls] = 1.0_f64;
                    cur_cnt += 1;
                    cur_cls = u16::MAX;
                    n_multi += 1;
                } else {
                    let off = (n_multi - 1) * k;
                    fs.grp_mc_cw[off + cls] += 1.0_f64;
                    cur_cnt += 1;
                }
            }
        }
        fs.grp_key.push(cur_key);
        fs.grp_cnt.push(cur_cnt);
        fs.grp_single_cls.push(cur_cls);
        n_groups += 1;
        fin_n_unweighted = sorted.len() as u32;
    }

    if n_groups == 1 && miss_n == 0 {
        return false;
    }

    score_exact_mc_groups(
        McGroupCoord::F32,
        criterion,
        feat_u32,
        k,
        n_groups,
        n_multi,
        is_unweighted,
        &ctx.unit_xlnx,
        fin_n_unweighted,
        miss_n,
        miss_w,
        min_leaf,
        parent_w,
        parent_entropy,
        inv_w_root,
        min_imp,
        allow_fb,
        fs,
    );
    true
}

/// Scores tie-grouped scalar (`Regression` / `Binary`) `F32` groups populated in
/// `fs.scalar_groups_f32[..n_groups]` using subtraction-free suffix accumulation (`0`-ULP exact).
#[inline]
#[allow(clippy::too_many_arguments)]
fn score_exact_scalar_f32_groups(
    ctx: &ExactSharedContext,
    feat_u32: u32,
    n_groups: usize,
    abs_g_sum: f64,
    miss_n: u32,
    miss_g: f64,
    miss_w: f64,
    min_leaf: u32,
    parent_w: f64,
    parent_entropy: f64,
    inv_w_root: f64,
    min_imp: f64,
    allow_fb: bool,
    fs: &mut ExactFeatureScratch,
) -> bool {
    let groups = &fs.scalar_groups_f32[..n_groups];
    let n_fin_u32 = groups[n_groups - 1].pref_n;
    let parent_g_est = groups[n_groups - 1].pref_g + miss_g;
    let prev_best_gain = fs.best.map_or(0.0_f64, |b| b.gain);
    let allow_fb_now = allow_fb && fs.best.is_none();
    let fast_filter_scale = match ctx.task {
        ForestTask::Regression => 1.0_f64,
        ForestTask::BinaryClassification(ClassificationCriterion::Gini) => 2.0_f64,
        ForestTask::BinaryClassification(
            crit @ (ClassificationCriterion::Entropy | ClassificationCriterion::EntropyLn),
        ) => binary_entropy_chi2_filter_scale(crit, parent_g_est, parent_w),
        _ => 0.0_f64,
    };
    let use_fast_filter = fast_filter_scale > 0.0
        && (1e-40..=1e40).contains(&parent_w)
        && inv_w_root > 0.0
        && inv_w_root.is_finite();
    let raw_scale = if use_fast_filter {
        parent_w / (fast_filter_scale * inv_w_root)
    } else {
        0.0_f64
    };
    let mut best_raw_thresh = if use_fast_filter && !allow_fb_now {
        let floor = prev_best_gain.max(min_imp);
        if floor >= 1e-290 && raw_scale.is_finite() {
            let scaled = floor * raw_scale;
            if scaled >= 1e-290 && scaled.is_finite() {
                scaled * (1.0 - 1e-11)
            } else {
                0.0_f64
            }
        } else {
            0.0_f64
        }
    } else {
        0.0_f64
    };
    let err_bound = 16.0 * f64::EPSILON * (abs_g_sum + miss_g.abs()) * parent_w;
    let bin_ent_crit = match ctx.task {
        ForestTask::BinaryClassification(
            crit @ (ClassificationCriterion::Entropy | ClassificationCriterion::EntropyLn),
        ) if ctx.weights_f64.is_none()
            && !ctx.unit_xlnx.is_empty()
            && ((n_fin_u32 + miss_n) as usize) < ctx.unit_xlnx.len() =>
        {
            Some(crit)
        }
        _ => None,
    };
    let (bin_parent_ent_ln, bin_ent_beta, mut bin_max_child_ent) = if let Some(crit) = bin_ent_crit
    {
        let parent_n = n_fin_u32 + miss_n;
        let pe_ln = match crit {
            ClassificationCriterion::EntropyLn => parent_entropy,
            ClassificationCriterion::Entropy => parent_entropy * core::f64::consts::LN_2,
            ClassificationCriterion::Gini => 0.0,
        };
        let beta =
            entropy_int_table_err_bound(2, ctx.unit_xlnx[parent_n as usize], pe_ln, parent_n);
        let floor = prev_best_gain.max(min_imp);
        let max_ce = entropy_unscaled_max_child(crit, pe_ln, inv_w_root, floor, beta);
        (pe_ln, beta, max_ce)
    } else {
        (0.0_f64, 0.0_f64, f64::INFINITY)
    };

    let mut local_best: Option<(f64, usize, bool)> = None;
    let mut local_fb: Option<(f64, usize, bool)> = None;
    let mut suf_g = groups[n_groups - 1].grp_g;

    if ctx.weights_f64.is_none() {
        if miss_n == 0 {
            if use_fast_filter {
                for g in (0..n_groups - 1).rev() {
                    let grp = groups[g];
                    let pref_n = grp.pref_n;
                    let suf_n = n_fin_u32 - pref_n;
                    if pref_n >= min_leaf && suf_n >= min_leaf {
                        let pref_w = f64::from(pref_n);
                        let suf_w = f64::from(suf_n);
                        let wl_wr = pref_w * suf_w;
                        let num = grp.pref_g * suf_w - suf_g * pref_w;
                        let adj = num.abs() + err_bound;
                        let lhs = adj * adj;
                        let rhs = best_raw_thresh * wl_wr;
                        let pass_ent = if let Some(_crit) = bin_ent_crit {
                            (allow_fb_now && local_best.is_none())
                                || binary_int_entropy_passes(
                                    &ctx.unit_xlnx,
                                    grp.pref_g,
                                    pref_n,
                                    suf_g,
                                    suf_n,
                                    bin_max_child_ent,
                                )
                        } else {
                            true
                        };
                        if fast_filter_passes(lhs, rhs) && pass_ent {
                            let gain = eval_scalar_gain(
                                ctx.task,
                                parent_entropy,
                                grp.pref_g,
                                pref_w,
                                suf_g,
                                suf_w,
                                parent_w,
                                inv_w_root,
                            );
                            update_local_scalar_best(
                                gain,
                                g,
                                pref_n >= suf_n,
                                pref_w,
                                suf_w,
                                min_imp,
                                allow_fb_now,
                                prev_best_gain,
                                raw_scale,
                                &mut local_best,
                                &mut local_fb,
                                &mut best_raw_thresh,
                            );
                            if let (Some(crit), Some((bg, _, _))) = (bin_ent_crit, local_best) {
                                bin_max_child_ent = entropy_unscaled_max_child(
                                    crit,
                                    bin_parent_ent_ln,
                                    inv_w_root,
                                    bg.max(prev_best_gain),
                                    bin_ent_beta,
                                );
                            }
                        }
                    }
                    suf_g += grp.grp_g;
                }
            } else {
                for g in (0..n_groups - 1).rev() {
                    let grp = groups[g];
                    let pref_n = grp.pref_n;
                    let suf_n = n_fin_u32 - pref_n;
                    if pref_n >= min_leaf && suf_n >= min_leaf {
                        let pref_w = f64::from(pref_n);
                        let suf_w = f64::from(suf_n);
                        let pass_ent = if bin_ent_crit.is_some() {
                            (allow_fb_now && local_best.is_none())
                                || binary_int_entropy_passes(
                                    &ctx.unit_xlnx,
                                    grp.pref_g,
                                    pref_n,
                                    suf_g,
                                    suf_n,
                                    bin_max_child_ent,
                                )
                        } else {
                            true
                        };
                        if pass_ent {
                            let gain = eval_scalar_gain(
                                ctx.task,
                                parent_entropy,
                                grp.pref_g,
                                pref_w,
                                suf_g,
                                suf_w,
                                parent_w,
                                inv_w_root,
                            );
                            update_local_scalar_best(
                                gain,
                                g,
                                pref_n >= suf_n,
                                pref_w,
                                suf_w,
                                min_imp,
                                allow_fb_now,
                                prev_best_gain,
                                raw_scale,
                                &mut local_best,
                                &mut local_fb,
                                &mut best_raw_thresh,
                            );
                            if let (Some(crit), Some((bg, _, _))) = (bin_ent_crit, local_best) {
                                bin_max_child_ent = entropy_unscaled_max_child(
                                    crit,
                                    bin_parent_ent_ln,
                                    inv_w_root,
                                    bg.max(prev_best_gain),
                                    bin_ent_beta,
                                );
                            }
                        }
                    }
                    suf_g += grp.grp_g;
                }
            }
        } else {
            for g in (0..n_groups - 1).rev() {
                let grp = groups[g];
                let pref_n = grp.pref_n;
                let suf_n = n_fin_u32 - pref_n;
                let pref_w = f64::from(pref_n);
                let suf_w = f64::from(suf_n);
                // Evaluate `default_left = false` BEFORE `default_left = true` so `true` wins ties!
                if pref_n >= min_leaf && suf_n + miss_n >= min_leaf {
                    let wr = suf_w + miss_w;
                    let sr = suf_g + miss_g;
                    let pass = if use_fast_filter {
                        let adj = (grp.pref_g * wr - sr * pref_w).abs() + err_bound;
                        let rhs = best_raw_thresh * (pref_w * wr);
                        fast_filter_passes(adj * adj, rhs)
                    } else {
                        true
                    };
                    let pass_ent = if pass && bin_ent_crit.is_some() {
                        (allow_fb_now && local_best.is_none())
                            || binary_int_entropy_passes(
                                &ctx.unit_xlnx,
                                grp.pref_g,
                                pref_n,
                                sr,
                                suf_n + miss_n,
                                bin_max_child_ent,
                            )
                    } else {
                        pass
                    };
                    if pass_ent {
                        let gain = eval_scalar_gain(
                            ctx.task,
                            parent_entropy,
                            grp.pref_g,
                            pref_w,
                            sr,
                            wr,
                            parent_w,
                            inv_w_root,
                        );
                        update_local_scalar_best(
                            gain,
                            g,
                            false,
                            pref_w,
                            wr,
                            min_imp,
                            allow_fb_now,
                            prev_best_gain,
                            raw_scale,
                            &mut local_best,
                            &mut local_fb,
                            &mut best_raw_thresh,
                        );
                        if let (Some(crit), Some((bg, _, _))) = (bin_ent_crit, local_best) {
                            bin_max_child_ent = entropy_unscaled_max_child(
                                crit,
                                bin_parent_ent_ln,
                                inv_w_root,
                                bg.max(prev_best_gain),
                                bin_ent_beta,
                            );
                        }
                    }
                }
                if pref_n + miss_n >= min_leaf && suf_n >= min_leaf {
                    let wl = pref_w + miss_w;
                    let sl = grp.pref_g + miss_g;
                    let pass = if use_fast_filter {
                        let adj = (sl * suf_w - suf_g * wl).abs() + err_bound;
                        let rhs = best_raw_thresh * (wl * suf_w);
                        fast_filter_passes(adj * adj, rhs)
                    } else {
                        true
                    };
                    let pass_ent = if pass && bin_ent_crit.is_some() {
                        (allow_fb_now && local_best.is_none())
                            || binary_int_entropy_passes(
                                &ctx.unit_xlnx,
                                sl,
                                pref_n + miss_n,
                                suf_g,
                                suf_n,
                                bin_max_child_ent,
                            )
                    } else {
                        pass
                    };
                    if pass_ent {
                        let gain = eval_scalar_gain(
                            ctx.task,
                            parent_entropy,
                            sl,
                            wl,
                            suf_g,
                            suf_w,
                            parent_w,
                            inv_w_root,
                        );
                        update_local_scalar_best(
                            gain,
                            g,
                            true,
                            wl,
                            suf_w,
                            min_imp,
                            allow_fb_now,
                            prev_best_gain,
                            raw_scale,
                            &mut local_best,
                            &mut local_fb,
                            &mut best_raw_thresh,
                        );
                        if let (Some(crit), Some((bg, _, _))) = (bin_ent_crit, local_best) {
                            bin_max_child_ent = entropy_unscaled_max_child(
                                crit,
                                bin_parent_ent_ln,
                                inv_w_root,
                                bg.max(prev_best_gain),
                                bin_ent_beta,
                            );
                        }
                    }
                }
                suf_g += grp.grp_g;
            }
            if n_fin_u32 >= min_leaf && miss_n >= min_leaf {
                let fin_w = f64::from(n_fin_u32);
                let gain = eval_scalar_gain(
                    ctx.task,
                    parent_entropy,
                    suf_g,
                    fin_w,
                    miss_g,
                    miss_w,
                    parent_w,
                    inv_w_root,
                );
                update_local_scalar_best(
                    gain,
                    PURE_MISSING_CUT_IDX,
                    false,
                    fin_w,
                    miss_w,
                    min_imp,
                    allow_fb_now,
                    prev_best_gain,
                    raw_scale,
                    &mut local_best,
                    &mut local_fb,
                    &mut best_raw_thresh,
                );
            }
        }
    } else {
        let grp_w = fs.grp_w.as_slice();
        let pref_ws = fs.pref_w.as_slice();
        let mut suf_w = grp_w[n_groups - 1];
        if miss_n == 0 {
            for g in (0..n_groups - 1).rev() {
                let grp = groups[g];
                let pref_n = grp.pref_n;
                let suf_n = n_fin_u32 - pref_n;
                if pref_n >= min_leaf && suf_n >= min_leaf {
                    let pref_w = pref_ws[g];
                    let pass = if use_fast_filter && pref_w >= 1e-40 && suf_w >= 1e-40 {
                        let adj = (grp.pref_g * suf_w - suf_g * pref_w).abs() + err_bound;
                        let rhs = best_raw_thresh * (pref_w * suf_w);
                        fast_filter_passes(adj * adj, rhs)
                    } else {
                        true
                    };
                    if pass {
                        let gain = eval_scalar_gain(
                            ctx.task,
                            parent_entropy,
                            grp.pref_g,
                            pref_w,
                            suf_g,
                            suf_w,
                            parent_w,
                            inv_w_root,
                        );
                        update_local_scalar_best(
                            gain,
                            g,
                            pref_n >= suf_n,
                            pref_w,
                            suf_w,
                            min_imp,
                            allow_fb_now,
                            prev_best_gain,
                            raw_scale,
                            &mut local_best,
                            &mut local_fb,
                            &mut best_raw_thresh,
                        );
                    }
                }
                suf_g += grp.grp_g;
                suf_w += grp_w[g];
            }
        } else {
            for g in (0..n_groups - 1).rev() {
                let grp = groups[g];
                let pref_n = grp.pref_n;
                let suf_n = n_fin_u32 - pref_n;
                let pref_w = pref_ws[g];
                if pref_n >= min_leaf && suf_n + miss_n >= min_leaf {
                    let wr = suf_w + miss_w;
                    let sr = suf_g + miss_g;
                    let pass = if use_fast_filter && pref_w >= 1e-40 && wr >= 1e-40 {
                        let adj = (grp.pref_g * wr - sr * pref_w).abs() + err_bound;
                        let rhs = best_raw_thresh * (pref_w * wr);
                        fast_filter_passes(adj * adj, rhs)
                    } else {
                        true
                    };
                    if pass {
                        let gain = eval_scalar_gain(
                            ctx.task,
                            parent_entropy,
                            grp.pref_g,
                            pref_w,
                            sr,
                            wr,
                            parent_w,
                            inv_w_root,
                        );
                        update_local_scalar_best(
                            gain,
                            g,
                            false,
                            pref_w,
                            wr,
                            min_imp,
                            allow_fb_now,
                            prev_best_gain,
                            raw_scale,
                            &mut local_best,
                            &mut local_fb,
                            &mut best_raw_thresh,
                        );
                    }
                }
                if pref_n + miss_n >= min_leaf && suf_n >= min_leaf {
                    let wl = pref_w + miss_w;
                    let sl = grp.pref_g + miss_g;
                    let pass = if use_fast_filter && wl >= 1e-40 && suf_w >= 1e-40 {
                        let adj = (sl * suf_w - suf_g * wl).abs() + err_bound;
                        let rhs = best_raw_thresh * (wl * suf_w);
                        fast_filter_passes(adj * adj, rhs)
                    } else {
                        true
                    };
                    if pass {
                        let gain = eval_scalar_gain(
                            ctx.task,
                            parent_entropy,
                            sl,
                            wl,
                            suf_g,
                            suf_w,
                            parent_w,
                            inv_w_root,
                        );
                        update_local_scalar_best(
                            gain,
                            g,
                            true,
                            wl,
                            suf_w,
                            min_imp,
                            allow_fb_now,
                            prev_best_gain,
                            raw_scale,
                            &mut local_best,
                            &mut local_fb,
                            &mut best_raw_thresh,
                        );
                    }
                }
                suf_g += grp.grp_g;
                suf_w += grp_w[g];
            }
            if n_fin_u32 >= min_leaf && miss_n >= min_leaf {
                let gain = eval_scalar_gain(
                    ctx.task,
                    parent_entropy,
                    suf_g,
                    suf_w,
                    miss_g,
                    miss_w,
                    parent_w,
                    inv_w_root,
                );
                update_local_scalar_best(
                    gain,
                    PURE_MISSING_CUT_IDX,
                    false,
                    suf_w,
                    miss_w,
                    min_imp,
                    allow_fb_now,
                    prev_best_gain,
                    raw_scale,
                    &mut local_best,
                    &mut local_fb,
                    &mut best_raw_thresh,
                );
            }
        }
    }

    if let Some((gain, best_g, dl)) = local_best {
        let threshold = if best_g == PURE_MISSING_CUT_IDX {
            f64::INFINITY
        } else {
            safe_upper_bound_midpoint(
                f64::from(order_key_to_f32(groups[best_g].key)),
                f64::from(order_key_to_f32(groups[best_g + 1].key)),
            )
        };
        fs.try_accept_num(
            ExactSplitCandidate {
                feature: feat_u32,
                gain,
                is_categorical: false,
                threshold,
                default_left: dl,
                cat_words: 0,
            },
            1.0,
            1.0,
            min_imp,
            false,
        );
    } else if let Some((bal, fb_g, dl)) = local_fb {
        let threshold = if fb_g == PURE_MISSING_CUT_IDX {
            f64::INFINITY
        } else {
            safe_upper_bound_midpoint(
                f64::from(order_key_to_f32(groups[fb_g].key)),
                f64::from(order_key_to_f32(groups[fb_g + 1].key)),
            )
        };
        fs.try_accept_num(
            ExactSplitCandidate {
                feature: feat_u32,
                gain: 0.0,
                is_categorical: false,
                threshold,
                default_left: dl,
                cat_words: 0,
            },
            bal,
            bal,
            min_imp,
            true,
        );
    }
    true
}

/// Fused numerical feature evaluator for native `8B` `f64` columns (preserving full `f64`
/// precision while eliminating intermediate `sorted_values`/`finite_local_order`/`distinct_cut_ends`
/// copies and double indirection).
#[allow(clippy::too_many_arguments)]
fn evaluate_exact_numerical_f64(
    ctx: &ExactSharedContext,
    feat_u32: u32,
    structure_rows: &[u32],
    use_presort: bool,
    row_mult: &[u32],
    parent_w: f64,
    parent_entropy: f64,
    inv_w_root: f64,
    min_imp: f64,
    allow_fb: bool,
    fs: &mut ExactFeatureScratch,
) -> bool {
    let f = feat_u32 as usize;
    if structure_rows.is_empty() {
        return false;
    }
    let col_vals = ctx.dataset.col_slice_f64(f);
    let has_missing = ctx.dataset.has_missing_col[f];
    let num_classes = ctx.num_classes();
    let is_mc = num_classes >= 3;
    let min_leaf = ctx.spec.min_samples_leaf;

    let mut miss_n = 0u32;
    let mut miss_g = 0.0_f64;
    let mut miss_w = 0.0_f64;
    if is_mc {
        fs.mc_miss_cw.fill(0.0);
        fs.mc_miss_cnt.fill(0);
    }

    fs.sort_buf.clear();
    if use_presort {
        let p_start = ctx.dataset.presorted_offsets[f];
        let p_end = ctx.dataset.presorted_offsets[f + 1];
        for &r in &ctx.dataset.presorted_finite_rows[p_start..p_end] {
            let mult = row_mult[r as usize];
            if mult > 0 {
                let vp = ValPos {
                    val: col_vals[r as usize],
                    local_pos: r,
                };
                for _ in 0..mult {
                    fs.sort_buf.push(vp);
                }
            }
        }
        if has_missing {
            let labels = ctx.labels.as_deref();
            let weights = ctx.weights_f64.as_deref();
            for &r in structure_rows {
                let ru = r as usize;
                if col_vals[ru].is_nan() {
                    miss_n += 1;
                    let w = weights.map_or(1.0_f64, |ws| ws[ru]);
                    miss_w += w;
                    if !is_mc {
                        miss_g += ctx.scalar_g[ru];
                    } else if let Some(lbls) = labels {
                        let cls = usize::from(lbls[ru]);
                        fs.mc_miss_cw[cls] += w;
                        fs.mc_miss_cnt[cls] += 1;
                    }
                }
            }
        }
        if fs.sort_buf.is_empty() {
            return false;
        }
    } else {
        if !has_missing {
            let first_v = col_vals[structure_rows[0] as usize];
            let mut all_eq = true;
            for &r in structure_rows {
                let v = col_vals[r as usize];
                if v != first_v {
                    all_eq = false;
                }
                fs.sort_buf.push(ValPos {
                    val: v,
                    local_pos: r,
                });
            }
            if all_eq {
                return false;
            }
        } else {
            let labels = ctx.labels.as_deref();
            let weights = ctx.weights_f64.as_deref();
            let mut first_v: Option<f64> = None;
            let mut all_eq = true;
            for &r in structure_rows {
                let ru = r as usize;
                let v = col_vals[ru];
                if v.is_nan() {
                    miss_n += 1;
                    let w = weights.map_or(1.0_f64, |ws| ws[ru]);
                    miss_w += w;
                    if !is_mc {
                        miss_g += ctx.scalar_g[ru];
                    } else if let Some(lbls) = labels {
                        let cls = usize::from(lbls[ru]);
                        fs.mc_miss_cw[cls] += w;
                        fs.mc_miss_cnt[cls] += 1;
                    }
                } else {
                    match first_v {
                        None => first_v = Some(v),
                        Some(v0) if v != v0 => all_eq = false,
                        _ => {}
                    }
                    fs.sort_buf.push(ValPos {
                        val: v,
                        local_pos: r,
                    });
                }
            }
            if fs.sort_buf.is_empty() || (all_eq && miss_n == 0) {
                return false;
            }
        }
        fs.sort_buf.sort_unstable_by(|a, b| {
            a.val
                .total_cmp(&b.val)
                .then_with(|| a.local_pos.cmp(&b.local_pos))
        });
    }

    let n_fin = fs.sort_buf.len();
    let n_fin_u32 = n_fin as u32;

    if !is_mc {
        let scalar_g = ctx.scalar_g.as_slice();
        let weights = ctx.weights_f64.as_deref();
        fs.grp_val.clear();
        fs.grp_cnt.clear();
        fs.grp_g.clear();
        fs.pref_g.clear();
        fs.grp_w.clear();
        fs.pref_w.clear();

        let vp0 = fs.sort_buf[0];
        let mut cur_val = vp0.val;
        let r0 = vp0.local_pos as usize;
        let mut cur_cnt = 1u32;
        let mut cur_g = scalar_g[r0];
        let mut cur_w = weights.map_or(1.0_f64, |ws| ws[r0]);
        let mut pref_n = 0u32;
        let mut pref_g = 0.0_f64;
        let mut pref_w = 0.0_f64;
        let mut abs_g_sum = 0.0_f64;

        for &vp in &fs.sort_buf[1..] {
            let r = vp.local_pos as usize;
            let w = weights.map_or(1.0_f64, |ws| ws[r]);
            if vp.val != cur_val {
                pref_n += cur_cnt;
                pref_g += cur_g;
                pref_w += cur_w;
                abs_g_sum += cur_g.abs();
                fs.grp_val.push(cur_val);
                fs.grp_cnt.push(pref_n);
                fs.grp_g.push(cur_g);
                fs.pref_g.push(pref_g);
                if weights.is_some() {
                    fs.grp_w.push(cur_w);
                    fs.pref_w.push(pref_w);
                }
                cur_val = vp.val;
                cur_cnt = 1;
                cur_g = scalar_g[r];
                cur_w = w;
            } else {
                cur_cnt += 1;
                cur_g += scalar_g[r];
                cur_w += w;
            }
        }
        pref_n += cur_cnt;
        pref_g += cur_g;
        pref_w += cur_w;
        abs_g_sum += cur_g.abs();
        fs.grp_val.push(cur_val);
        fs.grp_cnt.push(pref_n);
        fs.grp_g.push(cur_g);
        fs.pref_g.push(pref_g);
        if weights.is_some() {
            fs.grp_w.push(cur_w);
            fs.pref_w.push(pref_w);
        }

        let n_groups = fs.grp_val.len();
        if n_groups == 1 && miss_n == 0 {
            return false;
        }

        let parent_g_est = fs.pref_g[n_groups - 1] + miss_g;
        let prev_best_gain = fs.best.map_or(0.0_f64, |b| b.gain);
        let allow_fb_now = allow_fb && fs.best.is_none();
        let fast_filter_scale = match ctx.task {
            ForestTask::Regression => 1.0_f64,
            ForestTask::BinaryClassification(ClassificationCriterion::Gini) => 2.0_f64,
            ForestTask::BinaryClassification(
                crit @ (ClassificationCriterion::Entropy | ClassificationCriterion::EntropyLn),
            ) => binary_entropy_chi2_filter_scale(crit, parent_g_est, parent_w),
            _ => 0.0_f64,
        };
        let use_fast_filter = fast_filter_scale > 0.0
            && (1e-40..=1e40).contains(&parent_w)
            && inv_w_root > 0.0
            && inv_w_root.is_finite();
        let raw_scale = if use_fast_filter {
            parent_w / (fast_filter_scale * inv_w_root)
        } else {
            0.0_f64
        };
        let mut best_raw_thresh = if use_fast_filter && !allow_fb_now {
            let floor = prev_best_gain.max(min_imp);
            if floor >= 1e-290 && raw_scale.is_finite() {
                let scaled = floor * raw_scale;
                if scaled >= 1e-290 && scaled.is_finite() {
                    scaled * (1.0 - 1e-11)
                } else {
                    0.0_f64
                }
            } else {
                0.0_f64
            }
        } else {
            0.0_f64
        };
        let err_bound = 16.0 * f64::EPSILON * (abs_g_sum + miss_g.abs()) * parent_w;
        let bin_ent_crit = match ctx.task {
            ForestTask::BinaryClassification(
                crit @ (ClassificationCriterion::Entropy | ClassificationCriterion::EntropyLn),
            ) if weights.is_none()
                && !ctx.unit_xlnx.is_empty()
                && ((n_fin_u32 + miss_n) as usize) < ctx.unit_xlnx.len() =>
            {
                Some(crit)
            }
            _ => None,
        };
        let (bin_parent_ent_ln, bin_ent_beta, mut bin_max_child_ent) = if let Some(crit) =
            bin_ent_crit
        {
            let parent_n = n_fin_u32 + miss_n;
            let pe_ln = match crit {
                ClassificationCriterion::EntropyLn => parent_entropy,
                ClassificationCriterion::Entropy => parent_entropy * core::f64::consts::LN_2,
                ClassificationCriterion::Gini => 0.0,
            };
            let beta =
                entropy_int_table_err_bound(2, ctx.unit_xlnx[parent_n as usize], pe_ln, parent_n);
            let floor = prev_best_gain.max(min_imp);
            let max_ce = entropy_unscaled_max_child(crit, pe_ln, inv_w_root, floor, beta);
            (pe_ln, beta, max_ce)
        } else {
            (0.0_f64, 0.0_f64, f64::INFINITY)
        };

        let mut local_best: Option<(f64, usize, bool)> = None;
        let mut local_fb: Option<(f64, usize, bool)> = None;
        let mut suf_g = fs.grp_g[n_groups - 1];
        let mut suf_w = if weights.is_some() {
            fs.grp_w[n_groups - 1]
        } else {
            0.0_f64
        };

        for g in (0..n_groups - 1).rev() {
            let p_n = fs.grp_cnt[g];
            let s_n = n_fin_u32 - p_n;
            let p_g = fs.pref_g[g];
            let p_w = if weights.is_some() {
                fs.pref_w[g]
            } else {
                f64::from(p_n)
            };
            let s_w = if weights.is_some() {
                suf_w
            } else {
                f64::from(s_n)
            };

            if miss_n > 0 {
                if p_n >= min_leaf && s_n + miss_n >= min_leaf {
                    let wr = s_w + miss_w;
                    let sr = suf_g + miss_g;
                    let pass = if use_fast_filter && p_w >= 1e-40 && wr >= 1e-40 {
                        let adj = (p_g * wr - sr * p_w).abs() + err_bound;
                        let rhs = best_raw_thresh * (p_w * wr);
                        fast_filter_passes(adj * adj, rhs)
                    } else {
                        true
                    };
                    let pass_ent = if pass && bin_ent_crit.is_some() {
                        (allow_fb_now && local_best.is_none())
                            || binary_int_entropy_passes(
                                &ctx.unit_xlnx,
                                p_g,
                                p_n,
                                sr,
                                s_n + miss_n,
                                bin_max_child_ent,
                            )
                    } else {
                        pass
                    };
                    if pass_ent {
                        let gain = eval_scalar_gain(
                            ctx.task,
                            parent_entropy,
                            p_g,
                            p_w,
                            sr,
                            wr,
                            parent_w,
                            inv_w_root,
                        );
                        update_local_scalar_best(
                            gain,
                            g,
                            false,
                            p_w,
                            wr,
                            min_imp,
                            allow_fb_now,
                            prev_best_gain,
                            raw_scale,
                            &mut local_best,
                            &mut local_fb,
                            &mut best_raw_thresh,
                        );
                        if let (Some(crit), Some((bg, _, _))) = (bin_ent_crit, local_best) {
                            bin_max_child_ent = entropy_unscaled_max_child(
                                crit,
                                bin_parent_ent_ln,
                                inv_w_root,
                                bg.max(prev_best_gain),
                                bin_ent_beta,
                            );
                        }
                    }
                }
                if p_n + miss_n >= min_leaf && s_n >= min_leaf {
                    let wl = p_w + miss_w;
                    let sl = p_g + miss_g;
                    let pass = if use_fast_filter && wl >= 1e-40 && s_w >= 1e-40 {
                        let adj = (sl * s_w - suf_g * wl).abs() + err_bound;
                        let rhs = best_raw_thresh * (wl * s_w);
                        fast_filter_passes(adj * adj, rhs)
                    } else {
                        true
                    };
                    let pass_ent = if pass && bin_ent_crit.is_some() {
                        (allow_fb_now && local_best.is_none())
                            || binary_int_entropy_passes(
                                &ctx.unit_xlnx,
                                sl,
                                p_n + miss_n,
                                suf_g,
                                s_n,
                                bin_max_child_ent,
                            )
                    } else {
                        pass
                    };
                    if pass_ent {
                        let gain = eval_scalar_gain(
                            ctx.task,
                            parent_entropy,
                            sl,
                            wl,
                            suf_g,
                            s_w,
                            parent_w,
                            inv_w_root,
                        );
                        update_local_scalar_best(
                            gain,
                            g,
                            true,
                            wl,
                            s_w,
                            min_imp,
                            allow_fb_now,
                            prev_best_gain,
                            raw_scale,
                            &mut local_best,
                            &mut local_fb,
                            &mut best_raw_thresh,
                        );
                        if let (Some(crit), Some((bg, _, _))) = (bin_ent_crit, local_best) {
                            bin_max_child_ent = entropy_unscaled_max_child(
                                crit,
                                bin_parent_ent_ln,
                                inv_w_root,
                                bg.max(prev_best_gain),
                                bin_ent_beta,
                            );
                        }
                    }
                }
            } else if p_n >= min_leaf && s_n >= min_leaf {
                let pass = if use_fast_filter && p_w >= 1e-40 && s_w >= 1e-40 {
                    let adj = (p_g * s_w - suf_g * p_w).abs() + err_bound;
                    let rhs = best_raw_thresh * (p_w * s_w);
                    fast_filter_passes(adj * adj, rhs)
                } else {
                    true
                };
                let pass_ent = if pass && bin_ent_crit.is_some() {
                    (allow_fb_now && local_best.is_none())
                        || binary_int_entropy_passes(
                            &ctx.unit_xlnx,
                            p_g,
                            p_n,
                            suf_g,
                            s_n,
                            bin_max_child_ent,
                        )
                } else {
                    pass
                };
                if pass_ent {
                    let gain = eval_scalar_gain(
                        ctx.task,
                        parent_entropy,
                        p_g,
                        p_w,
                        suf_g,
                        s_w,
                        parent_w,
                        inv_w_root,
                    );
                    update_local_scalar_best(
                        gain,
                        g,
                        p_n >= s_n,
                        p_w,
                        s_w,
                        min_imp,
                        allow_fb_now,
                        prev_best_gain,
                        raw_scale,
                        &mut local_best,
                        &mut local_fb,
                        &mut best_raw_thresh,
                    );
                    if let (Some(crit), Some((bg, _, _))) = (bin_ent_crit, local_best) {
                        bin_max_child_ent = entropy_unscaled_max_child(
                            crit,
                            bin_parent_ent_ln,
                            inv_w_root,
                            bg.max(prev_best_gain),
                            bin_ent_beta,
                        );
                    }
                }
            }

            suf_g += fs.grp_g[g];
            if weights.is_some() {
                suf_w += fs.grp_w[g];
            }
        }

        if miss_n > 0 && n_fin_u32 >= min_leaf && miss_n >= min_leaf {
            let fin_w = if weights.is_some() {
                suf_w
            } else {
                f64::from(n_fin_u32)
            };
            let gain = eval_scalar_gain(
                ctx.task,
                parent_entropy,
                suf_g,
                fin_w,
                miss_g,
                miss_w,
                parent_w,
                inv_w_root,
            );
            update_local_scalar_best(
                gain,
                PURE_MISSING_CUT_IDX,
                false,
                fin_w,
                miss_w,
                min_imp,
                allow_fb_now,
                prev_best_gain,
                raw_scale,
                &mut local_best,
                &mut local_fb,
                &mut best_raw_thresh,
            );
        }

        if let Some((gain, best_g, dl)) = local_best {
            let threshold = if best_g == PURE_MISSING_CUT_IDX {
                f64::INFINITY
            } else {
                safe_upper_bound_midpoint(fs.grp_val[best_g], fs.grp_val[best_g + 1])
            };
            fs.try_accept_num(
                ExactSplitCandidate {
                    feature: feat_u32,
                    gain,
                    is_categorical: false,
                    threshold,
                    default_left: dl,
                    cat_words: 0,
                },
                1.0,
                1.0,
                min_imp,
                false,
            );
        } else if let Some((bal, fb_g, dl)) = local_fb {
            let threshold = if fb_g == PURE_MISSING_CUT_IDX {
                f64::INFINITY
            } else {
                safe_upper_bound_midpoint(fs.grp_val[fb_g], fs.grp_val[fb_g + 1])
            };
            fs.try_accept_num(
                ExactSplitCandidate {
                    feature: feat_u32,
                    gain: 0.0,
                    is_categorical: false,
                    threshold,
                    default_left: dl,
                    cat_words: 0,
                },
                bal,
                bal,
                min_imp,
                true,
            );
        }
        return true;
    }

    // Multiclass (`K >= 3`) on `F64` storage: single-class-aware compact tie-grouping
    // dispatched to the unified `score_exact_mc_groups` kernel (`0`-ULP identical to `F32`).
    let ForestTask::MulticlassClassification { criterion, .. } = ctx.task else {
        return false;
    };
    let Some(labels) = ctx.labels.as_deref() else {
        return false;
    };
    let weights = ctx.weights_f64.as_deref();
    let is_unweighted = weights.is_none();
    let k = num_classes;
    fs.grp_val.clear();
    fs.grp_cnt.clear();
    fs.grp_single_cls.clear();
    if !is_unweighted {
        fs.grp_w.clear();
    } else {
        fs.mc_fin_cnt[..k].fill(0);
    }

    let mut n_groups = 0usize;
    let mut n_multi = 0usize;
    let mut fin_n_unweighted = 0u32;
    if let Some(ws) = weights {
        let vp0 = fs.sort_buf[0];
        let mut cur_val = vp0.val;
        let r0 = vp0.local_pos as usize;
        let w0 = ws[r0];
        let c0 = usize::from(labels[r0]);
        let mut cur_cnt = 1u32;
        let mut cur_w = w0;
        let mut cur_cls = c0 as u16;
        let mut cur_c0_w = w0;

        for &vp in &fs.sort_buf[1..] {
            let r = vp.local_pos as usize;
            let w = ws[r];
            let cls = usize::from(labels[r]);
            if vp.val != cur_val {
                fs.grp_val.push(cur_val);
                fs.grp_cnt.push(cur_cnt);
                fs.grp_single_cls.push(cur_cls);
                fs.grp_w.push(cur_w);
                n_groups += 1;
                cur_val = vp.val;
                cur_cnt = 1;
                cur_w = w;
                cur_cls = cls as u16;
                cur_c0_w = w;
            } else {
                cur_cnt += 1;
                cur_w += w;
                if cur_cls == cls as u16 {
                    cur_c0_w += w;
                } else if cur_cls != u16::MAX {
                    let off = n_multi * k;
                    fs.grp_mc_cw[off..off + k].fill(0.0);
                    fs.grp_mc_cw[off + usize::from(cur_cls)] = cur_c0_w;
                    fs.grp_mc_cw[off + cls] = w;
                    cur_cls = u16::MAX;
                    n_multi += 1;
                } else {
                    let off = (n_multi - 1) * k;
                    fs.grp_mc_cw[off + cls] += w;
                }
            }
        }
        fs.grp_val.push(cur_val);
        fs.grp_cnt.push(cur_cnt);
        fs.grp_single_cls.push(cur_cls);
        fs.grp_w.push(cur_w);
        n_groups += 1;
    } else {
        let vp0 = fs.sort_buf[0];
        let mut cur_val = vp0.val;
        let r0 = vp0.local_pos as usize;
        let c0 = usize::from(labels[r0]);
        fs.mc_fin_cnt[c0] += 1;
        let mut cur_cnt = 1u32;
        let mut cur_cls = c0 as u16;

        for &vp in &fs.sort_buf[1..] {
            let r = vp.local_pos as usize;
            let cls = usize::from(labels[r]);
            fs.mc_fin_cnt[cls] += 1;
            if vp.val != cur_val {
                fs.grp_val.push(cur_val);
                fs.grp_cnt.push(cur_cnt);
                fs.grp_single_cls.push(cur_cls);
                n_groups += 1;
                cur_val = vp.val;
                cur_cnt = 1;
                cur_cls = cls as u16;
            } else {
                if cur_cls == cls as u16 {
                    cur_cnt += 1;
                } else if cur_cls != u16::MAX {
                    let off = n_multi * k;
                    fs.grp_mc_cw[off..off + k].fill(0.0);
                    fs.grp_mc_cw[off + usize::from(cur_cls)] = f64::from(cur_cnt);
                    fs.grp_mc_cw[off + cls] = 1.0_f64;
                    cur_cnt += 1;
                    cur_cls = u16::MAX;
                    n_multi += 1;
                } else {
                    let off = (n_multi - 1) * k;
                    fs.grp_mc_cw[off + cls] += 1.0_f64;
                    cur_cnt += 1;
                }
            }
        }
        fs.grp_val.push(cur_val);
        fs.grp_cnt.push(cur_cnt);
        fs.grp_single_cls.push(cur_cls);
        n_groups += 1;
        fin_n_unweighted = n_fin_u32;
    }

    if n_groups == 1 && miss_n == 0 {
        return false;
    }

    score_exact_mc_groups(
        McGroupCoord::F64,
        criterion,
        feat_u32,
        k,
        n_groups,
        n_multi,
        is_unweighted,
        &ctx.unit_xlnx,
        fin_n_unweighted,
        miss_n,
        miss_w,
        min_leaf,
        parent_w,
        parent_entropy,
        inv_w_root,
        min_imp,
        allow_fb,
        fs,
    );
    true
}

/// Derives a deterministic, thread-count-independent PRNG stream for an exact ExtraTrees
/// candidate evaluation at `(tree_idx, node_id, feature)`.
#[inline]
fn extra_trees_feature_rng(
    master_rng: &Xoshiro256PlusPlus,
    tree_idx: usize,
    node_id: usize,
    feature: u32,
) -> Xoshiro256PlusPlus {
    let stream = (tree_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (node_id as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ u64::from(feature).wrapping_mul(0x94D0_49BB_1331_11EB)
        ^ 0xE7A1_53E2_91C4_7D05;
    master_rng.fork_stream(stream)
}

/// Draws an overflow-safe continuous uniform random cutpoint $t \in [v_{\min}, v_{\max})$
/// guaranteeing $v_{\min} \le t < v_{\max}$ so both left (`x <= t`) and right (`x > t`)
/// partitions are strictly non-empty for any finite $v_{\min} < v_{\max}$.
#[inline]
fn draw_uniform_continuous_cutpoint(v_min: f64, v_max: f64, rng: &mut Xoshiro256PlusPlus) -> f64 {
    debug_assert!(v_min.is_finite() && v_max.is_finite() && v_min < v_max);
    let u = rng.next_f64();
    let span = v_max - v_min;
    let raw_t = if span.is_finite() {
        v_min + u * span
    } else {
        // Opposite-sign extreme magnitudes where `v_max - v_min` overflows `f64::MAX`:
        // convex combination of opposite-sign terms is guaranteed finite.
        (1.0 - u) * v_min + u * v_max
    };
    let clamped = if !raw_t.is_finite() || raw_t >= v_max {
        let down = v_max.next_down();
        if down >= v_min && down < v_max {
            down
        } else {
            v_min
        }
    } else if raw_t < v_min {
        v_min
    } else {
        raw_t
    };
    canonicalize_f64(clamped)
}

/// Draws an unbiased uniform proper non-empty subset mask over `0..m` (`m >= 2`).
fn draw_exact_et_proper_subset_mask(m: usize, rng: &mut Xoshiro256PlusPlus, out_mask: &mut [u64]) {
    debug_assert!(m >= 2);
    let words = m.div_ceil(64);
    let tail_bits = m & 63;
    let tail_mask = if tail_bits == 0 {
        u64::MAX
    } else {
        (1u64 << tail_bits) - 1
    };
    loop {
        let mut ones = 0usize;
        for (w_idx, slot) in out_mask[..words].iter_mut().enumerate() {
            let mut word = rng.next_u64();
            if w_idx + 1 == words {
                word &= tail_mask;
            }
            *slot = word;
            ones += word.count_ones() as usize;
        }
        if ones > 0 && ones < m {
            return;
        }
    }
}

/// Single-pass $O(m)$ min/max + overflow-safe continuous uniform random cutpoint search for
/// `f32` numerical columns under `ExtraTrees` `SplitStrategy::Exact` (zero sorting, zero heap
/// allocations, subtraction-free left/right accumulation).
#[allow(clippy::too_many_arguments)]
fn evaluate_exact_extra_random_numerical_f32(
    ctx: &ExactSharedContext,
    feat_u32: u32,
    n_random_splits: u32,
    structure_rows: &[u32],
    packed_mult: bool,
    parent_w: f64,
    parent_entropy: f64,
    inv_w_root: f64,
    min_imp: f64,
    allow_fb: bool,
    rng: &mut Xoshiro256PlusPlus,
    fs: &mut ExactFeatureScratch,
) -> bool {
    let col = ctx.dataset.col_slice_f32(feat_u32 as usize);
    let num_classes = ctx.num_classes();
    let is_mc = num_classes >= 3;
    let min_leaf = ctx.spec.min_samples_leaf;

    let mut min_key = u32::MAX;
    let mut max_key = 0u32;
    let mut fin_n = 0u32;
    let mut miss_n = 0u32;
    let mut fin_g = 0.0_f64;
    let mut fin_w = 0.0_f64;
    let mut miss_g = 0.0_f64;
    let mut miss_w = 0.0_f64;

    if is_mc {
        fs.mc_pref_cw.fill(0.0);
        fs.mc_miss_cw.fill(0.0);
        if let Some(labels) = ctx.labels.as_deref() {
            if packed_mult {
                for &entry in structure_rows {
                    let r = (entry >> 8) as usize;
                    let mult = entry & 0xff;
                    let key = col[r];
                    let w = ctx.weights_f64.as_deref().map_or(1.0_f64, |ws| ws[r]);
                    let w_tot = w * f64::from(mult);
                    let cls = usize::from(labels[r]);
                    if key == F32_ORDER_KEY_NAN {
                        miss_n += mult;
                        miss_w += w_tot;
                        fs.mc_miss_cw[cls] += w_tot;
                    } else {
                        if key < min_key {
                            min_key = key;
                        }
                        if key > max_key {
                            max_key = key;
                        }
                        fin_n += mult;
                        fin_w += w_tot;
                        fs.mc_pref_cw[cls] += w_tot;
                    }
                }
            } else {
                for &rid in structure_rows {
                    let r = rid as usize;
                    let key = col[r];
                    let w = ctx.weights_f64.as_deref().map_or(1.0_f64, |ws| ws[r]);
                    let cls = usize::from(labels[r]);
                    if key == F32_ORDER_KEY_NAN {
                        miss_n += 1;
                        miss_w += w;
                        fs.mc_miss_cw[cls] += w;
                    } else {
                        if key < min_key {
                            min_key = key;
                        }
                        if key > max_key {
                            max_key = key;
                        }
                        fin_n += 1;
                        fin_w += w;
                        fs.mc_pref_cw[cls] += w;
                    }
                }
            }
        }
    } else if packed_mult {
        for &entry in structure_rows {
            let r = (entry >> 8) as usize;
            let mult = entry & 0xff;
            let key = col[r];
            let g = ctx.scalar_g[r];
            let w = ctx.weights_f64.as_deref().map_or(1.0_f64, |ws| ws[r]);
            let mult_f = f64::from(mult);
            if key == F32_ORDER_KEY_NAN {
                miss_n += mult;
                miss_g += g * mult_f;
                miss_w += w * mult_f;
            } else {
                if key < min_key {
                    min_key = key;
                }
                if key > max_key {
                    max_key = key;
                }
                fin_n += mult;
                fin_g += g * mult_f;
                fin_w += w * mult_f;
            }
        }
    } else {
        for &rid in structure_rows {
            let r = rid as usize;
            let key = col[r];
            let g = ctx.scalar_g[r];
            let w = ctx.weights_f64.as_deref().map_or(1.0_f64, |ws| ws[r]);
            if key == F32_ORDER_KEY_NAN {
                miss_n += 1;
                miss_g += g;
                miss_w += w;
            } else {
                if key < min_key {
                    min_key = key;
                }
                if key > max_key {
                    max_key = key;
                }
                fin_n += 1;
                fin_g += g;
                fin_w += w;
            }
        }
    }

    if fin_n == 0 {
        return false;
    }

    if min_key == max_key {
        if miss_n == 0 {
            return false;
        }
        // Only `{all finite} vs {NaN}` is possible when `miss_n > 0`.
        if fin_n >= min_leaf && miss_n >= min_leaf {
            let gain = if !is_mc {
                eval_scalar_gain(
                    ctx.task,
                    parent_entropy,
                    fin_g,
                    fin_w,
                    miss_g,
                    miss_w,
                    parent_w,
                    inv_w_root,
                )
            } else {
                let ForestTask::MulticlassClassification { criterion, .. } = ctx.task else {
                    return true;
                };
                eval_multiclass_gain(
                    criterion,
                    parent_entropy,
                    &fs.mc_pref_cw,
                    fin_w,
                    &fs.mc_miss_cw,
                    miss_w,
                    parent_w,
                    inv_w_root,
                )
            };
            fs.try_accept_num(
                ExactSplitCandidate {
                    feature: feat_u32,
                    gain,
                    is_categorical: false,
                    threshold: f64::INFINITY,
                    default_left: false,
                    cat_words: 0,
                },
                fin_w,
                miss_w,
                min_imp,
                allow_fb,
            );
        }
        return true;
    }

    let v_min = order_key_to_f64(min_key);
    let v_max = order_key_to_f64(max_key);
    if v_min.partial_cmp(&v_max) != Some(Ordering::Less) {
        return false;
    }

    for _ in 0..n_random_splits {
        let thresh = draw_uniform_continuous_cutpoint(v_min, v_max, rng);
        let Some(max_left_key) = f64_threshold_to_f32_max_left_key(thresh) else {
            continue;
        };

        if !is_mc {
            let mut l_n = 0u32;
            let mut r_n = 0u32;
            let mut l_g = 0.0_f64;
            let mut l_w = 0.0_f64;
            let mut r_g = 0.0_f64;
            let mut r_w = 0.0_f64;
            if packed_mult {
                for &entry in structure_rows {
                    let r = (entry >> 8) as usize;
                    let key = col[r];
                    if key == F32_ORDER_KEY_NAN {
                        continue;
                    }
                    let mult = entry & 0xff;
                    let mult_f = f64::from(mult);
                    let g = ctx.scalar_g[r] * mult_f;
                    let w = ctx.weights_f64.as_deref().map_or(1.0_f64, |ws| ws[r]) * mult_f;
                    if key <= max_left_key {
                        l_n += mult;
                        l_g += g;
                        l_w += w;
                    } else {
                        r_n += mult;
                        r_g += g;
                        r_w += w;
                    }
                }
            } else {
                for &rid in structure_rows {
                    let r = rid as usize;
                    let key = col[r];
                    if key == F32_ORDER_KEY_NAN {
                        continue;
                    }
                    let g = ctx.scalar_g[r];
                    let w = ctx.weights_f64.as_deref().map_or(1.0_f64, |ws| ws[r]);
                    if key <= max_left_key {
                        l_n += 1;
                        l_g += g;
                        l_w += w;
                    } else {
                        r_n += 1;
                        r_g += g;
                        r_w += w;
                    }
                }
            }

            if miss_n > 0 {
                if l_n + miss_n >= min_leaf && r_n >= min_leaf {
                    let wl = l_w + miss_w;
                    let gain = eval_scalar_gain(
                        ctx.task,
                        parent_entropy,
                        l_g + miss_g,
                        wl,
                        r_g,
                        r_w,
                        parent_w,
                        inv_w_root,
                    );
                    fs.try_accept_num(
                        ExactSplitCandidate {
                            feature: feat_u32,
                            gain,
                            is_categorical: false,
                            threshold: thresh,
                            default_left: true,
                            cat_words: 0,
                        },
                        wl,
                        r_w,
                        min_imp,
                        allow_fb,
                    );
                }
                if l_n >= min_leaf && r_n + miss_n >= min_leaf {
                    let wr = r_w + miss_w;
                    let gain = eval_scalar_gain(
                        ctx.task,
                        parent_entropy,
                        l_g,
                        l_w,
                        r_g + miss_g,
                        wr,
                        parent_w,
                        inv_w_root,
                    );
                    fs.try_accept_num(
                        ExactSplitCandidate {
                            feature: feat_u32,
                            gain,
                            is_categorical: false,
                            threshold: thresh,
                            default_left: false,
                            cat_words: 0,
                        },
                        l_w,
                        wr,
                        min_imp,
                        allow_fb,
                    );
                }
            } else if l_n >= min_leaf && r_n >= min_leaf {
                let gain = eval_scalar_gain(
                    ctx.task,
                    parent_entropy,
                    l_g,
                    l_w,
                    r_g,
                    r_w,
                    parent_w,
                    inv_w_root,
                );
                fs.try_accept_num(
                    ExactSplitCandidate {
                        feature: feat_u32,
                        gain,
                        is_categorical: false,
                        threshold: thresh,
                        default_left: l_n >= r_n,
                        cat_words: 0,
                    },
                    l_w,
                    r_w,
                    min_imp,
                    allow_fb,
                );
            }
        } else {
            let ForestTask::MulticlassClassification { criterion, .. } = ctx.task else {
                return true;
            };
            fs.mc_pref_cw.fill(0.0);
            fs.mc_right_cw.fill(0.0);
            let mut l_n = 0u32;
            let mut r_n = 0u32;
            let mut l_w = 0.0_f64;
            let mut r_w = 0.0_f64;
            if let Some(labels) = ctx.labels.as_deref() {
                if packed_mult {
                    for &entry in structure_rows {
                        let r = (entry >> 8) as usize;
                        let key = col[r];
                        if key == F32_ORDER_KEY_NAN {
                            continue;
                        }
                        let mult = entry & 0xff;
                        let w = ctx.weights_f64.as_deref().map_or(1.0_f64, |ws| ws[r])
                            * f64::from(mult);
                        let cls = usize::from(labels[r]);
                        if key <= max_left_key {
                            l_n += mult;
                            l_w += w;
                            fs.mc_pref_cw[cls] += w;
                        } else {
                            r_n += mult;
                            r_w += w;
                            fs.mc_right_cw[cls] += w;
                        }
                    }
                } else {
                    for &rid in structure_rows {
                        let r = rid as usize;
                        let key = col[r];
                        if key == F32_ORDER_KEY_NAN {
                            continue;
                        }
                        let w = ctx.weights_f64.as_deref().map_or(1.0_f64, |ws| ws[r]);
                        let cls = usize::from(labels[r]);
                        if key <= max_left_key {
                            l_n += 1;
                            l_w += w;
                            fs.mc_pref_cw[cls] += w;
                        } else {
                            r_n += 1;
                            r_w += w;
                            fs.mc_right_cw[cls] += w;
                        }
                    }
                }
            }

            if miss_n > 0 {
                if l_n + miss_n >= min_leaf && r_n >= min_leaf {
                    for c in 0..num_classes {
                        fs.mc_trial_cw[c] = fs.mc_pref_cw[c] + fs.mc_miss_cw[c];
                    }
                    let wl = l_w + miss_w;
                    let gain = eval_multiclass_gain(
                        criterion,
                        parent_entropy,
                        &fs.mc_trial_cw,
                        wl,
                        &fs.mc_right_cw,
                        r_w,
                        parent_w,
                        inv_w_root,
                    );
                    fs.try_accept_num(
                        ExactSplitCandidate {
                            feature: feat_u32,
                            gain,
                            is_categorical: false,
                            threshold: thresh,
                            default_left: true,
                            cat_words: 0,
                        },
                        wl,
                        r_w,
                        min_imp,
                        allow_fb,
                    );
                }
                if l_n >= min_leaf && r_n + miss_n >= min_leaf {
                    for c in 0..num_classes {
                        fs.mc_trial_cw[c] = fs.mc_right_cw[c] + fs.mc_miss_cw[c];
                    }
                    let wr = r_w + miss_w;
                    let gain = eval_multiclass_gain(
                        criterion,
                        parent_entropy,
                        &fs.mc_pref_cw,
                        l_w,
                        &fs.mc_trial_cw,
                        wr,
                        parent_w,
                        inv_w_root,
                    );
                    fs.try_accept_num(
                        ExactSplitCandidate {
                            feature: feat_u32,
                            gain,
                            is_categorical: false,
                            threshold: thresh,
                            default_left: false,
                            cat_words: 0,
                        },
                        l_w,
                        wr,
                        min_imp,
                        allow_fb,
                    );
                }
            } else if l_n >= min_leaf && r_n >= min_leaf {
                let gain = eval_multiclass_gain(
                    criterion,
                    parent_entropy,
                    &fs.mc_pref_cw,
                    l_w,
                    &fs.mc_right_cw,
                    r_w,
                    parent_w,
                    inv_w_root,
                );
                fs.try_accept_num(
                    ExactSplitCandidate {
                        feature: feat_u32,
                        gain,
                        is_categorical: false,
                        threshold: thresh,
                        default_left: l_n >= r_n,
                        cat_words: 0,
                    },
                    l_w,
                    r_w,
                    min_imp,
                    allow_fb,
                );
            }
        }
    }

    true
}

/// Single-pass $O(m)$ min/max + overflow-safe continuous uniform random cutpoint search for
/// `f64` numerical columns under `ExtraTrees` `SplitStrategy::Exact` (zero sorting, zero heap
/// allocations, subtraction-free left/right accumulation).
#[allow(clippy::too_many_arguments)]
fn evaluate_exact_extra_random_numerical_f64(
    ctx: &ExactSharedContext,
    feat_u32: u32,
    n_random_splits: u32,
    structure_rows: &[u32],
    parent_w: f64,
    parent_entropy: f64,
    inv_w_root: f64,
    min_imp: f64,
    allow_fb: bool,
    rng: &mut Xoshiro256PlusPlus,
    fs: &mut ExactFeatureScratch,
) -> bool {
    let col = ctx.dataset.col_slice_f64(feat_u32 as usize);
    let num_classes = ctx.num_classes();
    let is_mc = num_classes >= 3;
    let min_leaf = ctx.spec.min_samples_leaf;

    let mut v_min = f64::INFINITY;
    let mut v_max = f64::NEG_INFINITY;
    let mut fin_n = 0u32;
    let mut miss_n = 0u32;
    let mut fin_g = 0.0_f64;
    let mut fin_w = 0.0_f64;
    let mut miss_g = 0.0_f64;
    let mut miss_w = 0.0_f64;

    if is_mc {
        fs.mc_pref_cw.fill(0.0);
        fs.mc_miss_cw.fill(0.0);
        if let Some(labels) = ctx.labels.as_deref() {
            for &rid in structure_rows {
                let r = rid as usize;
                let v = col[r];
                let w = ctx.weights_f64.as_deref().map_or(1.0_f64, |ws| ws[r]);
                let cls = usize::from(labels[r]);
                if v.is_nan() {
                    miss_n += 1;
                    miss_w += w;
                    fs.mc_miss_cw[cls] += w;
                } else {
                    let vc = canonicalize_f64(v);
                    if vc < v_min {
                        v_min = vc;
                    }
                    if vc > v_max {
                        v_max = vc;
                    }
                    fin_n += 1;
                    fin_w += w;
                    fs.mc_pref_cw[cls] += w;
                }
            }
        }
    } else {
        for &rid in structure_rows {
            let r = rid as usize;
            let v = col[r];
            let g = ctx.scalar_g[r];
            let w = ctx.weights_f64.as_deref().map_or(1.0_f64, |ws| ws[r]);
            if v.is_nan() {
                miss_n += 1;
                miss_g += g;
                miss_w += w;
            } else {
                let vc = canonicalize_f64(v);
                if vc < v_min {
                    v_min = vc;
                }
                if vc > v_max {
                    v_max = vc;
                }
                fin_n += 1;
                fin_g += g;
                fin_w += w;
            }
        }
    }

    if fin_n == 0 {
        return false;
    }

    if v_min == v_max {
        if miss_n == 0 {
            return false;
        }
        if fin_n >= min_leaf && miss_n >= min_leaf {
            let gain = if !is_mc {
                eval_scalar_gain(
                    ctx.task,
                    parent_entropy,
                    fin_g,
                    fin_w,
                    miss_g,
                    miss_w,
                    parent_w,
                    inv_w_root,
                )
            } else {
                let ForestTask::MulticlassClassification { criterion, .. } = ctx.task else {
                    return true;
                };
                eval_multiclass_gain(
                    criterion,
                    parent_entropy,
                    &fs.mc_pref_cw,
                    fin_w,
                    &fs.mc_miss_cw,
                    miss_w,
                    parent_w,
                    inv_w_root,
                )
            };
            fs.try_accept_num(
                ExactSplitCandidate {
                    feature: feat_u32,
                    gain,
                    is_categorical: false,
                    threshold: f64::INFINITY,
                    default_left: false,
                    cat_words: 0,
                },
                fin_w,
                miss_w,
                min_imp,
                allow_fb,
            );
        }
        return true;
    }

    for _ in 0..n_random_splits {
        let thresh = draw_uniform_continuous_cutpoint(v_min, v_max, rng);
        if !is_mc {
            let mut l_n = 0u32;
            let mut r_n = 0u32;
            let mut l_g = 0.0_f64;
            let mut l_w = 0.0_f64;
            let mut r_g = 0.0_f64;
            let mut r_w = 0.0_f64;
            for &rid in structure_rows {
                let r = rid as usize;
                let v = col[r];
                if v.is_nan() {
                    continue;
                }
                let g = ctx.scalar_g[r];
                let w = ctx.weights_f64.as_deref().map_or(1.0_f64, |ws| ws[r]);
                if v <= thresh {
                    l_n += 1;
                    l_g += g;
                    l_w += w;
                } else {
                    r_n += 1;
                    r_g += g;
                    r_w += w;
                }
            }

            if miss_n > 0 {
                if l_n + miss_n >= min_leaf && r_n >= min_leaf {
                    let wl = l_w + miss_w;
                    let gain = eval_scalar_gain(
                        ctx.task,
                        parent_entropy,
                        l_g + miss_g,
                        wl,
                        r_g,
                        r_w,
                        parent_w,
                        inv_w_root,
                    );
                    fs.try_accept_num(
                        ExactSplitCandidate {
                            feature: feat_u32,
                            gain,
                            is_categorical: false,
                            threshold: thresh,
                            default_left: true,
                            cat_words: 0,
                        },
                        wl,
                        r_w,
                        min_imp,
                        allow_fb,
                    );
                }
                if l_n >= min_leaf && r_n + miss_n >= min_leaf {
                    let wr = r_w + miss_w;
                    let gain = eval_scalar_gain(
                        ctx.task,
                        parent_entropy,
                        l_g,
                        l_w,
                        r_g + miss_g,
                        wr,
                        parent_w,
                        inv_w_root,
                    );
                    fs.try_accept_num(
                        ExactSplitCandidate {
                            feature: feat_u32,
                            gain,
                            is_categorical: false,
                            threshold: thresh,
                            default_left: false,
                            cat_words: 0,
                        },
                        l_w,
                        wr,
                        min_imp,
                        allow_fb,
                    );
                }
            } else if l_n >= min_leaf && r_n >= min_leaf {
                let gain = eval_scalar_gain(
                    ctx.task,
                    parent_entropy,
                    l_g,
                    l_w,
                    r_g,
                    r_w,
                    parent_w,
                    inv_w_root,
                );
                fs.try_accept_num(
                    ExactSplitCandidate {
                        feature: feat_u32,
                        gain,
                        is_categorical: false,
                        threshold: thresh,
                        default_left: l_n >= r_n,
                        cat_words: 0,
                    },
                    l_w,
                    r_w,
                    min_imp,
                    allow_fb,
                );
            }
        } else {
            let ForestTask::MulticlassClassification { criterion, .. } = ctx.task else {
                return true;
            };
            fs.mc_pref_cw.fill(0.0);
            fs.mc_right_cw.fill(0.0);
            let mut l_n = 0u32;
            let mut r_n = 0u32;
            let mut l_w = 0.0_f64;
            let mut r_w = 0.0_f64;
            if let Some(labels) = ctx.labels.as_deref() {
                for &rid in structure_rows {
                    let r = rid as usize;
                    let v = col[r];
                    if v.is_nan() {
                        continue;
                    }
                    let w = ctx.weights_f64.as_deref().map_or(1.0_f64, |ws| ws[r]);
                    let cls = usize::from(labels[r]);
                    if v <= thresh {
                        l_n += 1;
                        l_w += w;
                        fs.mc_pref_cw[cls] += w;
                    } else {
                        r_n += 1;
                        r_w += w;
                        fs.mc_right_cw[cls] += w;
                    }
                }
            }

            if miss_n > 0 {
                if l_n + miss_n >= min_leaf && r_n >= min_leaf {
                    for c in 0..num_classes {
                        fs.mc_trial_cw[c] = fs.mc_pref_cw[c] + fs.mc_miss_cw[c];
                    }
                    let wl = l_w + miss_w;
                    let gain = eval_multiclass_gain(
                        criterion,
                        parent_entropy,
                        &fs.mc_trial_cw,
                        wl,
                        &fs.mc_right_cw,
                        r_w,
                        parent_w,
                        inv_w_root,
                    );
                    fs.try_accept_num(
                        ExactSplitCandidate {
                            feature: feat_u32,
                            gain,
                            is_categorical: false,
                            threshold: thresh,
                            default_left: true,
                            cat_words: 0,
                        },
                        wl,
                        r_w,
                        min_imp,
                        allow_fb,
                    );
                }
                if l_n >= min_leaf && r_n + miss_n >= min_leaf {
                    for c in 0..num_classes {
                        fs.mc_trial_cw[c] = fs.mc_right_cw[c] + fs.mc_miss_cw[c];
                    }
                    let wr = r_w + miss_w;
                    let gain = eval_multiclass_gain(
                        criterion,
                        parent_entropy,
                        &fs.mc_pref_cw,
                        l_w,
                        &fs.mc_trial_cw,
                        wr,
                        parent_w,
                        inv_w_root,
                    );
                    fs.try_accept_num(
                        ExactSplitCandidate {
                            feature: feat_u32,
                            gain,
                            is_categorical: false,
                            threshold: thresh,
                            default_left: false,
                            cat_words: 0,
                        },
                        l_w,
                        wr,
                        min_imp,
                        allow_fb,
                    );
                }
            } else if l_n >= min_leaf && r_n >= min_leaf {
                let gain = eval_multiclass_gain(
                    criterion,
                    parent_entropy,
                    &fs.mc_pref_cw,
                    l_w,
                    &fs.mc_right_cw,
                    r_w,
                    parent_w,
                    inv_w_root,
                );
                fs.try_accept_num(
                    ExactSplitCandidate {
                        feature: feat_u32,
                        gain,
                        is_categorical: false,
                        threshold: thresh,
                        default_left: l_n >= r_n,
                        cat_words: 0,
                    },
                    l_w,
                    r_w,
                    min_imp,
                    allow_fb,
                );
            }
        }
    }

    true
}

/// Evaluates raw categorical random proper-subset partitions under `ExtraTrees`
/// `SplitStrategy::Exact` (zero 255-bin folding, zero heap allocations, subtraction-free).
#[allow(clippy::too_many_arguments)]
fn evaluate_exact_extra_random_categorical(
    ctx: &ExactSharedContext,
    feat_u32: u32,
    cardinality: usize,
    n_random_splits: u32,
    structure_rows: &[u32],
    parent_w: f64,
    parent_entropy: f64,
    inv_w_root: f64,
    min_imp: f64,
    allow_fb: bool,
    rng: &mut Xoshiro256PlusPlus,
    fs: &mut ExactFeatureScratch,
) -> bool {
    let f = feat_u32 as usize;
    let Some(codes) = ctx.dataset.cat_codes[f].as_deref() else {
        return false;
    };
    let num_classes = ctx.num_classes();
    let is_mc = num_classes >= 3;
    let min_leaf = ctx.spec.min_samples_leaf;
    let cat_words = cardinality.div_ceil(64).max(1);

    fs.active_cats.clear();
    let mut miss_n = 0u32;
    let mut miss_g = 0.0_f64;
    let mut miss_w = 0.0_f64;
    if is_mc {
        fs.mc_miss_cw.fill(0.0);
    }

    for &rid in structure_rows {
        let r = rid as usize;
        let code = codes[r];
        let w = ctx.weights_f64.as_deref().map_or(1.0_f64, |ws| ws[r]);
        if code == u32::MAX {
            miss_n += 1;
            miss_w += w;
            if !is_mc {
                miss_g += ctx.scalar_g[r];
            } else if let Some(labels) = ctx.labels.as_deref() {
                fs.mc_miss_cw[usize::from(labels[r])] += w;
            }
        } else {
            let ci = code as usize;
            if fs.cat_cnt[ci] == 0 {
                fs.active_cats.push(code);
            }
            fs.cat_cnt[ci] += 1;
            fs.cat_w[ci] += w;
            if !is_mc {
                fs.cat_g[ci] += ctx.scalar_g[r];
            } else if let Some(labels) = ctx.labels.as_deref() {
                fs.cat_mc_cw[ci * num_classes + usize::from(labels[r])] += w;
            }
        }
    }

    let m = fs.active_cats.len();
    if m == 0 || (m == 1 && miss_n == 0) {
        for &c in &fs.active_cats {
            let ci = c as usize;
            fs.cat_cnt[ci] = 0;
            fs.cat_g[ci] = 0.0;
            fs.cat_w[ci] = 0.0;
            if is_mc {
                let off = ci * num_classes;
                fs.cat_mc_cw[off..off + num_classes].fill(0.0);
            }
        }
        return false;
    }

    fs.active_cats.sort_unstable();

    if m == 1 {
        let only_c = fs.active_cats[0] as usize;
        let fin_n = fs.cat_cnt[only_c];
        let fin_w = fs.cat_w[only_c];
        if miss_n > 0 && fin_n >= min_leaf && miss_n >= min_leaf {
            fs.cand_cat_bs[..cat_words].fill(0);
            set_bit(&mut fs.cand_cat_bs, only_c);
            let gain = if !is_mc {
                eval_scalar_gain(
                    ctx.task,
                    parent_entropy,
                    fs.cat_g[only_c],
                    fin_w,
                    miss_g,
                    miss_w,
                    parent_w,
                    inv_w_root,
                )
            } else if let ForestTask::MulticlassClassification { criterion, .. } = ctx.task {
                let off = only_c * num_classes;
                eval_multiclass_gain(
                    criterion,
                    parent_entropy,
                    &fs.cat_mc_cw[off..off + num_classes],
                    fin_w,
                    &fs.mc_miss_cw,
                    miss_w,
                    parent_w,
                    inv_w_root,
                )
            } else {
                0.0
            };
            fs.try_accept_cat(
                ExactSplitCandidate {
                    feature: feat_u32,
                    gain,
                    is_categorical: true,
                    threshold: f64::from(only_c as u32),
                    default_left: false,
                    cat_words: cat_words as u16,
                },
                cat_words,
                fin_w,
                miss_w,
                min_imp,
                allow_fb,
            );
        }
    } else {
        let mask_words = m.div_ceil(64);
        for _ in 0..n_random_splits {
            draw_exact_et_proper_subset_mask(m, rng, &mut fs.et_subset_mask[..mask_words]);
            let mut l_n = 0u32;
            let mut r_n = 0u32;
            let mut l_g = 0.0_f64;
            let mut l_w = 0.0_f64;
            let mut r_g = 0.0_f64;
            let mut r_w = 0.0_f64;
            let mut lowest_left = u32::MAX;
            if is_mc {
                fs.mc_pref_cw.fill(0.0);
                fs.mc_right_cw.fill(0.0);
            }

            for idx in 0..m {
                let c = fs.active_cats[idx];
                let ci = c as usize;
                let in_left = bitset_contains(&fs.et_subset_mask[..mask_words], idx);
                if in_left {
                    if c < lowest_left {
                        lowest_left = c;
                    }
                    l_n += fs.cat_cnt[ci];
                    l_w += fs.cat_w[ci];
                    if !is_mc {
                        l_g += fs.cat_g[ci];
                    } else {
                        let off = ci * num_classes;
                        for k in 0..num_classes {
                            fs.mc_pref_cw[k] += fs.cat_mc_cw[off + k];
                        }
                    }
                } else {
                    r_n += fs.cat_cnt[ci];
                    r_w += fs.cat_w[ci];
                    if !is_mc {
                        r_g += fs.cat_g[ci];
                    } else {
                        let off = ci * num_classes;
                        for k in 0..num_classes {
                            fs.mc_right_cw[k] += fs.cat_mc_cw[off + k];
                        }
                    }
                }
            }

            let build_bs =
                |default_left: bool, active_cats: &[u32], mask: &[u64], cand_bs: &mut [u64]| {
                    if default_left {
                        cand_bs[..cat_words].fill(u64::MAX);
                        for (idx, &c) in active_cats.iter().enumerate() {
                            if !bitset_contains(mask, idx) {
                                let ci = c as usize;
                                cand_bs[ci >> 6] &= !(1u64 << (ci & 63));
                            }
                        }
                    } else {
                        cand_bs[..cat_words].fill(0);
                        for (idx, &c) in active_cats.iter().enumerate() {
                            if bitset_contains(mask, idx) {
                                set_bit(cand_bs, c as usize);
                            }
                        }
                    }
                };

            if miss_n > 0 {
                if l_n + miss_n >= min_leaf && r_n >= min_leaf {
                    build_bs(
                        true,
                        &fs.active_cats,
                        &fs.et_subset_mask[..mask_words],
                        &mut fs.cand_cat_bs,
                    );
                    let wl = l_w + miss_w;
                    let gain = if !is_mc {
                        eval_scalar_gain(
                            ctx.task,
                            parent_entropy,
                            l_g + miss_g,
                            wl,
                            r_g,
                            r_w,
                            parent_w,
                            inv_w_root,
                        )
                    } else if let ForestTask::MulticlassClassification { criterion, .. } = ctx.task
                    {
                        for k in 0..num_classes {
                            fs.mc_trial_cw[k] = fs.mc_pref_cw[k] + fs.mc_miss_cw[k];
                        }
                        eval_multiclass_gain(
                            criterion,
                            parent_entropy,
                            &fs.mc_trial_cw,
                            wl,
                            &fs.mc_right_cw,
                            r_w,
                            parent_w,
                            inv_w_root,
                        )
                    } else {
                        0.0
                    };
                    fs.try_accept_cat(
                        ExactSplitCandidate {
                            feature: feat_u32,
                            gain,
                            is_categorical: true,
                            threshold: f64::from(lowest_left),
                            default_left: true,
                            cat_words: cat_words as u16,
                        },
                        cat_words,
                        wl,
                        r_w,
                        min_imp,
                        allow_fb,
                    );
                }
                if l_n >= min_leaf && r_n + miss_n >= min_leaf {
                    build_bs(
                        false,
                        &fs.active_cats,
                        &fs.et_subset_mask[..mask_words],
                        &mut fs.cand_cat_bs,
                    );
                    let wr = r_w + miss_w;
                    let gain = if !is_mc {
                        eval_scalar_gain(
                            ctx.task,
                            parent_entropy,
                            l_g,
                            l_w,
                            r_g + miss_g,
                            wr,
                            parent_w,
                            inv_w_root,
                        )
                    } else if let ForestTask::MulticlassClassification { criterion, .. } = ctx.task
                    {
                        for k in 0..num_classes {
                            fs.mc_trial_cw[k] = fs.mc_right_cw[k] + fs.mc_miss_cw[k];
                        }
                        eval_multiclass_gain(
                            criterion,
                            parent_entropy,
                            &fs.mc_pref_cw,
                            l_w,
                            &fs.mc_trial_cw,
                            wr,
                            parent_w,
                            inv_w_root,
                        )
                    } else {
                        0.0
                    };
                    fs.try_accept_cat(
                        ExactSplitCandidate {
                            feature: feat_u32,
                            gain,
                            is_categorical: true,
                            threshold: f64::from(lowest_left),
                            default_left: false,
                            cat_words: cat_words as u16,
                        },
                        cat_words,
                        l_w,
                        wr,
                        min_imp,
                        allow_fb,
                    );
                }
            } else if l_n >= min_leaf && r_n >= min_leaf {
                let default_left = l_n >= r_n;
                build_bs(
                    default_left,
                    &fs.active_cats,
                    &fs.et_subset_mask[..mask_words],
                    &mut fs.cand_cat_bs,
                );
                let gain = if !is_mc {
                    eval_scalar_gain(
                        ctx.task,
                        parent_entropy,
                        l_g,
                        l_w,
                        r_g,
                        r_w,
                        parent_w,
                        inv_w_root,
                    )
                } else if let ForestTask::MulticlassClassification { criterion, .. } = ctx.task {
                    eval_multiclass_gain(
                        criterion,
                        parent_entropy,
                        &fs.mc_pref_cw,
                        l_w,
                        &fs.mc_right_cw,
                        r_w,
                        parent_w,
                        inv_w_root,
                    )
                } else {
                    0.0
                };
                fs.try_accept_cat(
                    ExactSplitCandidate {
                        feature: feat_u32,
                        gain,
                        is_categorical: true,
                        threshold: f64::from(lowest_left),
                        default_left,
                        cat_words: cat_words as u16,
                    },
                    cat_words,
                    l_w,
                    r_w,
                    min_imp,
                    allow_fb,
                );
            }
        }
    }

    for &c in &fs.active_cats {
        let ci = c as usize;
        fs.cat_cnt[ci] = 0;
        fs.cat_g[ci] = 0.0;
        fs.cat_w[ci] = 0.0;
        if is_mc {
            let off = ci * num_classes;
            fs.cat_mc_cw[off..off + num_classes].fill(0.0);
        }
    }
    true
}

/// Evaluates a single numerical or categorical feature in `Exact` mode into `fs` with zero heap
/// allocations, returning `true` iff the feature was non-constant on `structure_rows`.
#[allow(clippy::too_many_arguments)]
fn evaluate_exact_feature(
    ctx: &ExactSharedContext,
    tree_idx: usize,
    node_id: usize,
    master_rng: &Xoshiro256PlusPlus,
    feat_u32: u32,
    structure_rows: &[u32],
    packed_mult: bool,
    use_presort: bool,
    row_mult: &[u32],
    row_mult_u8: Option<&[u8]>,
    parent_w: f64,
    parent_entropy: f64,
    inv_w_root: f64,
    min_imp: f64,
    allow_fb: bool,
    fs: &mut ExactFeatureScratch,
) -> bool {
    let f = feat_u32 as usize;

    if let CutSelection::ExtraRandom { n_random_splits } = ctx.spec.cut_selection {
        let mut feat_rng = extra_trees_feature_rng(master_rng, tree_idx, node_id, feat_u32);
        return match ctx.dataset.feature_kinds[f] {
            FeatureKind::Numerical => {
                if ctx.dataset.is_f32() {
                    evaluate_exact_extra_random_numerical_f32(
                        ctx,
                        feat_u32,
                        n_random_splits,
                        structure_rows,
                        packed_mult,
                        parent_w,
                        parent_entropy,
                        inv_w_root,
                        min_imp,
                        allow_fb,
                        &mut feat_rng,
                        fs,
                    )
                } else {
                    evaluate_exact_extra_random_numerical_f64(
                        ctx,
                        feat_u32,
                        n_random_splits,
                        structure_rows,
                        parent_w,
                        parent_entropy,
                        inv_w_root,
                        min_imp,
                        allow_fb,
                        &mut feat_rng,
                        fs,
                    )
                }
            }
            FeatureKind::Categorical { cardinality } => evaluate_exact_extra_random_categorical(
                ctx,
                feat_u32,
                cardinality as usize,
                n_random_splits,
                structure_rows,
                parent_w,
                parent_entropy,
                inv_w_root,
                min_imp,
                allow_fb,
                &mut feat_rng,
                fs,
            ),
        };
    }

    match ctx.dataset.feature_kinds[f] {
        FeatureKind::Numerical => {
            if ctx.dataset.is_f32() {
                evaluate_exact_numerical_f32(
                    ctx,
                    feat_u32,
                    structure_rows,
                    packed_mult,
                    use_presort,
                    row_mult,
                    row_mult_u8,
                    parent_w,
                    parent_entropy,
                    inv_w_root,
                    min_imp,
                    allow_fb,
                    fs,
                )
            } else {
                evaluate_exact_numerical_f64(
                    ctx,
                    feat_u32,
                    structure_rows,
                    use_presort,
                    row_mult,
                    parent_w,
                    parent_entropy,
                    inv_w_root,
                    min_imp,
                    allow_fb,
                    fs,
                )
            }
        }
        FeatureKind::Categorical { cardinality } => evaluate_exact_categorical(
            ctx,
            feat_u32,
            cardinality as usize,
            structure_rows,
            parent_w,
            parent_entropy,
            inv_w_root,
            min_imp,
            allow_fb,
            fs,
        ),
    }
}

/// Evaluates raw node-active categories in `Exact` mode (zero 255-bin folding, zero heap allocs).
#[allow(clippy::too_many_arguments)]
fn evaluate_exact_categorical(
    ctx: &ExactSharedContext,
    feat_u32: u32,
    cardinality: usize,
    structure_rows: &[u32],
    parent_w: f64,
    parent_entropy: f64,
    inv_w_root: f64,
    min_imp: f64,
    allow_fb: bool,
    fs: &mut ExactFeatureScratch,
) -> bool {
    let f = feat_u32 as usize;
    let Some(codes) = ctx.dataset.cat_codes[f].as_deref() else {
        return false;
    };
    let num_classes = ctx.num_classes();
    let is_mc = num_classes >= 3;
    let min_leaf = ctx.spec.min_samples_leaf;
    let cat_words = cardinality.div_ceil(64).max(1);

    fs.active_cats.clear();
    let mut miss_n = 0u32;
    let mut miss_g = 0.0_f64;
    let mut miss_w = 0.0_f64;
    if is_mc {
        fs.mc_miss_cw.fill(0.0);
    }

    for &rid in structure_rows {
        let r = rid as usize;
        let code = codes[r];
        let w = ctx.weights_f64.as_deref().map_or(1.0_f64, |ws| ws[r]);
        if code == u32::MAX {
            miss_n += 1;
            miss_w += w;
            if !is_mc {
                miss_g += ctx.scalar_g[r];
            } else if let Some(labels) = ctx.labels.as_deref() {
                fs.mc_miss_cw[usize::from(labels[r])] += w;
            }
        } else {
            let ci = code as usize;
            if fs.cat_cnt[ci] == 0 {
                fs.active_cats.push(code);
            }
            fs.cat_cnt[ci] += 1;
            fs.cat_w[ci] += w;
            if !is_mc {
                fs.cat_g[ci] += ctx.scalar_g[r];
            } else if let Some(labels) = ctx.labels.as_deref() {
                fs.cat_mc_cw[ci * num_classes + usize::from(labels[r])] += w;
            }
        }
    }

    let m = fs.active_cats.len();
    if m == 0 || (m == 1 && miss_n == 0) {
        // Clear touched category slots before returning.
        for &c in &fs.active_cats {
            let ci = c as usize;
            fs.cat_cnt[ci] = 0;
            fs.cat_g[ci] = 0.0;
            fs.cat_w[ci] = 0.0;
            if is_mc {
                let off = ci * num_classes;
                fs.cat_mc_cw[off..off + num_classes].fill(0.0);
            }
        }
        return false;
    }

    fs.active_cats.sort_unstable();

    // Helper closure-style complement-aware bitset builder:
    // For `default_left == false`: 0-initialized, set bits for left active categories.
    // For `default_left == true`: u64::MAX-initialized, clear bits for right active categories.
    if !is_mc {
        fs.cat_order.clear();
        let mut fin_n = 0u32;
        let mut fin_g = 0.0_f64;
        let mut fin_w = 0.0_f64;
        for &c in &fs.active_cats {
            let ci = c as usize;
            let w = fs.cat_w[ci];
            let g = fs.cat_g[ci];
            fin_n += fs.cat_cnt[ci];
            fin_g += g;
            fin_w += w;
            let key = if w > 0.0 {
                canonicalize_f64(g / w)
            } else {
                0.0
            };
            fs.cat_order.push((key, c));
        }

        if m == 1 {
            if miss_n > 0 && fin_n >= min_leaf && miss_n >= min_leaf {
                let only_c = fs.active_cats[0] as usize;
                fs.cand_cat_bs[..cat_words].fill(0);
                set_bit(&mut fs.cand_cat_bs, only_c);
                let gain = eval_scalar_gain(
                    ctx.task,
                    parent_entropy,
                    fin_g,
                    fin_w,
                    miss_g,
                    miss_w,
                    parent_w,
                    inv_w_root,
                );
                fs.try_accept_cat(
                    ExactSplitCandidate {
                        feature: feat_u32,
                        gain,
                        is_categorical: true,
                        threshold: f64::from(only_c as u32),
                        default_left: false,
                        cat_words: cat_words as u16,
                    },
                    cat_words,
                    fin_w,
                    miss_w,
                    min_imp,
                    allow_fb,
                );
            }
        } else {
            fs.cat_order
                .sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            // Reverse suffix over sorted categories.
            let mut acc_n = 0u32;
            let mut acc_g = 0.0_f64;
            let mut acc_w = 0.0_f64;
            for i in (0..m).rev() {
                let ci = fs.cat_order[i].1 as usize;
                acc_n += fs.cat_cnt[ci];
                acc_g += fs.cat_g[ci];
                acc_w += fs.cat_w[ci];
                fs.suf_cnt[i] = acc_n;
                fs.suf_g[i] = acc_g;
                fs.suf_w[i] = acc_w;
            }

            let mut pref_n = 0u32;
            let mut pref_g = 0.0_f64;
            let mut pref_w = 0.0_f64;
            for i in 0..(m - 1) {
                let ci = fs.cat_order[i].1 as usize;
                pref_n += fs.cat_cnt[ci];
                pref_g += fs.cat_g[ci];
                pref_w += fs.cat_w[ci];
                let suf_n = fs.suf_cnt[i + 1];
                let suf_g = fs.suf_g[i + 1];
                let suf_w = fs.suf_w[i + 1];

                if miss_n > 0 {
                    if pref_n + miss_n >= min_leaf && suf_n >= min_leaf {
                        fs.cand_cat_bs[..cat_words].fill(u64::MAX);
                        for j in (i + 1)..m {
                            let rc = fs.cat_order[j].1 as usize;
                            fs.cand_cat_bs[rc >> 6] &= !(1u64 << (rc & 63));
                        }
                        let wl = pref_w + miss_w;
                        let gain = eval_scalar_gain(
                            ctx.task,
                            parent_entropy,
                            pref_g + miss_g,
                            wl,
                            suf_g,
                            suf_w,
                            parent_w,
                            inv_w_root,
                        );
                        fs.try_accept_cat(
                            ExactSplitCandidate {
                                feature: feat_u32,
                                gain,
                                is_categorical: true,
                                threshold: 0.0,
                                default_left: true,
                                cat_words: cat_words as u16,
                            },
                            cat_words,
                            wl,
                            suf_w,
                            min_imp,
                            allow_fb,
                        );
                    }
                    if pref_n >= min_leaf && suf_n + miss_n >= min_leaf {
                        fs.cand_cat_bs[..cat_words].fill(0);
                        for j in 0..=i {
                            set_bit(&mut fs.cand_cat_bs, fs.cat_order[j].1 as usize);
                        }
                        let wr = suf_w + miss_w;
                        let gain = eval_scalar_gain(
                            ctx.task,
                            parent_entropy,
                            pref_g,
                            pref_w,
                            suf_g + miss_g,
                            wr,
                            parent_w,
                            inv_w_root,
                        );
                        fs.try_accept_cat(
                            ExactSplitCandidate {
                                feature: feat_u32,
                                gain,
                                is_categorical: true,
                                threshold: 0.0,
                                default_left: false,
                                cat_words: cat_words as u16,
                            },
                            cat_words,
                            pref_w,
                            wr,
                            min_imp,
                            allow_fb,
                        );
                    }
                } else if pref_n >= min_leaf && suf_n >= min_leaf {
                    let dl = pref_n >= suf_n;
                    if dl {
                        fs.cand_cat_bs[..cat_words].fill(u64::MAX);
                        for j in (i + 1)..m {
                            let rc = fs.cat_order[j].1 as usize;
                            fs.cand_cat_bs[rc >> 6] &= !(1u64 << (rc & 63));
                        }
                    } else {
                        fs.cand_cat_bs[..cat_words].fill(0);
                        for j in 0..=i {
                            set_bit(&mut fs.cand_cat_bs, fs.cat_order[j].1 as usize);
                        }
                    }
                    let gain = eval_scalar_gain(
                        ctx.task,
                        parent_entropy,
                        pref_g,
                        pref_w,
                        suf_g,
                        suf_w,
                        parent_w,
                        inv_w_root,
                    );
                    fs.try_accept_cat(
                        ExactSplitCandidate {
                            feature: feat_u32,
                            gain,
                            is_categorical: true,
                            threshold: 0.0,
                            default_left: dl,
                            cat_words: cat_words as u16,
                        },
                        cat_words,
                        pref_w,
                        suf_w,
                        min_imp,
                        allow_fb,
                    );
                }
            }

            if miss_n > 0 && fin_n >= min_leaf && miss_n >= min_leaf {
                fs.cand_cat_bs[..cat_words].fill(0);
                for &c in &fs.active_cats {
                    set_bit(&mut fs.cand_cat_bs, c as usize);
                }
                let gain = eval_scalar_gain(
                    ctx.task,
                    parent_entropy,
                    fin_g,
                    fin_w,
                    miss_g,
                    miss_w,
                    parent_w,
                    inv_w_root,
                );
                fs.try_accept_cat(
                    ExactSplitCandidate {
                        feature: feat_u32,
                        gain,
                        is_categorical: true,
                        threshold: 0.0,
                        default_left: false,
                        cat_words: cat_words as u16,
                    },
                    cat_words,
                    fin_w,
                    miss_w,
                    min_imp,
                    allow_fb,
                );
            }
        }
    } else if let ForestTask::MulticlassClassification { criterion, .. } = ctx.task {
        let k = num_classes;
        let mut fin_n = 0u32;
        let mut fin_w = 0.0_f64;
        fs.suf_mc_cw[0..k].fill(0.0);
        for &c in &fs.active_cats {
            let ci = c as usize;
            fin_n += fs.cat_cnt[ci];
            fin_w += fs.cat_w[ci];
            let off = ci * k;
            for cls in 0..k {
                fs.suf_mc_cw[cls] += fs.cat_mc_cw[off + cls];
            }
        }

        if m == 1 {
            if miss_n > 0 && fin_n >= min_leaf && miss_n >= min_leaf {
                let only_c = fs.active_cats[0] as usize;
                fs.cand_cat_bs[..cat_words].fill(0);
                set_bit(&mut fs.cand_cat_bs, only_c);
                let gain = eval_multiclass_gain(
                    criterion,
                    parent_entropy,
                    &fs.suf_mc_cw[0..k],
                    fin_w,
                    &fs.mc_miss_cw,
                    miss_w,
                    parent_w,
                    inv_w_root,
                );
                fs.try_accept_cat(
                    ExactSplitCandidate {
                        feature: feat_u32,
                        gain,
                        is_categorical: true,
                        threshold: 0.0,
                        default_left: false,
                        cat_words: cat_words as u16,
                    },
                    cat_words,
                    fin_w,
                    miss_w,
                    min_imp,
                    allow_fb,
                );
            }
        } else if m <= 8 {
            let total_masks = 1usize << (m - 1);
            for mask in 1..total_masks {
                fs.mc_pref_cw.fill(0.0);
                fs.grp_mc_cw[0..k].fill(0.0);
                let mut l_n = 0u32;
                let mut l_w = 0.0_f64;
                let mut r_n = 0u32;
                let mut r_w = 0.0_f64;
                for idx in 0..m {
                    let ci = fs.active_cats[idx] as usize;
                    let off = ci * k;
                    let in_left = idx < (m - 1) && ((mask >> idx) & 1) != 0;
                    if in_left {
                        l_n += fs.cat_cnt[ci];
                        l_w += fs.cat_w[ci];
                        for cls in 0..k {
                            fs.mc_pref_cw[cls] += fs.cat_mc_cw[off + cls];
                        }
                    } else {
                        r_n += fs.cat_cnt[ci];
                        r_w += fs.cat_w[ci];
                        for cls in 0..k {
                            fs.grp_mc_cw[cls] += fs.cat_mc_cw[off + cls];
                        }
                    }
                }
                // Copy active_cats snapshot via indices into mask closure? Avoid alloc: encode inline!
                let set_bs = |dst: &mut [u64], dl: bool, active: &[u32]| {
                    if dl {
                        dst.fill(u64::MAX);
                        for (idx, &cat) in active.iter().enumerate() {
                            let in_left = idx < (m - 1) && ((mask >> idx) & 1) != 0;
                            if !in_left {
                                let rc = cat as usize;
                                dst[rc >> 6] &= !(1u64 << (rc & 63));
                            }
                        }
                    } else {
                        dst.fill(0);
                        for (idx, &cat) in active.iter().enumerate() {
                            let in_left = idx < (m - 1) && ((mask >> idx) & 1) != 0;
                            if in_left {
                                set_bit(dst, cat as usize);
                            }
                        }
                    }
                };
                if miss_n > 0 {
                    if l_n + miss_n >= min_leaf && r_n >= min_leaf {
                        set_bs(&mut fs.cand_cat_bs[..cat_words], true, &fs.active_cats);
                        for cls in 0..k {
                            fs.mc_trial_cw[cls] = fs.mc_pref_cw[cls] + fs.mc_miss_cw[cls];
                        }
                        let wl = l_w + miss_w;
                        let gain = eval_multiclass_gain(
                            criterion,
                            parent_entropy,
                            &fs.mc_trial_cw,
                            wl,
                            &fs.grp_mc_cw[0..k],
                            r_w,
                            parent_w,
                            inv_w_root,
                        );
                        fs.try_accept_cat(
                            ExactSplitCandidate {
                                feature: feat_u32,
                                gain,
                                is_categorical: true,
                                threshold: 0.0,
                                default_left: true,
                                cat_words: cat_words as u16,
                            },
                            cat_words,
                            wl,
                            r_w,
                            min_imp,
                            allow_fb,
                        );
                    }
                    if l_n >= min_leaf && r_n + miss_n >= min_leaf {
                        set_bs(&mut fs.cand_cat_bs[..cat_words], false, &fs.active_cats);
                        for cls in 0..k {
                            fs.mc_trial_cw[cls] = fs.grp_mc_cw[cls] + fs.mc_miss_cw[cls];
                        }
                        let wr = r_w + miss_w;
                        let gain = eval_multiclass_gain(
                            criterion,
                            parent_entropy,
                            &fs.mc_pref_cw,
                            l_w,
                            &fs.mc_trial_cw,
                            wr,
                            parent_w,
                            inv_w_root,
                        );
                        fs.try_accept_cat(
                            ExactSplitCandidate {
                                feature: feat_u32,
                                gain,
                                is_categorical: true,
                                threshold: 0.0,
                                default_left: false,
                                cat_words: cat_words as u16,
                            },
                            cat_words,
                            l_w,
                            wr,
                            min_imp,
                            allow_fb,
                        );
                    }
                } else if l_n >= min_leaf && r_n >= min_leaf {
                    let dl = l_n >= r_n;
                    set_bs(&mut fs.cand_cat_bs[..cat_words], dl, &fs.active_cats);
                    let gain = eval_multiclass_gain(
                        criterion,
                        parent_entropy,
                        &fs.mc_pref_cw,
                        l_w,
                        &fs.grp_mc_cw[0..k],
                        r_w,
                        parent_w,
                        inv_w_root,
                    );
                    fs.try_accept_cat(
                        ExactSplitCandidate {
                            feature: feat_u32,
                            gain,
                            is_categorical: true,
                            threshold: 0.0,
                            default_left: dl,
                            cat_words: cat_words as u16,
                        },
                        cat_words,
                        l_w,
                        r_w,
                        min_imp,
                        allow_fb,
                    );
                }
            }
        } else {
            // m > 8: one-vs-rest + K class-probability sweeps (exact suffix accumulation).
            for idx in 0..m {
                let target_cat = fs.active_cats[idx];
                let ci = target_cat as usize;
                let off = ci * k;
                let l_n = fs.cat_cnt[ci];
                let l_w = fs.cat_w[ci];
                fs.mc_pref_cw.copy_from_slice(&fs.cat_mc_cw[off..off + k]);
                fs.grp_mc_cw[0..k].fill(0.0);
                let mut r_n = 0u32;
                let mut r_w = 0.0_f64;
                for (j, &cat) in fs.active_cats.iter().enumerate() {
                    if j != idx {
                        let cj = cat as usize;
                        r_n += fs.cat_cnt[cj];
                        r_w += fs.cat_w[cj];
                        let o2 = cj * k;
                        for cls in 0..k {
                            fs.grp_mc_cw[cls] += fs.cat_mc_cw[o2 + cls];
                        }
                    }
                }
                if miss_n > 0 {
                    if l_n + miss_n >= min_leaf && r_n >= min_leaf {
                        fs.cand_cat_bs[..cat_words].fill(u64::MAX);
                        for (j, &cat) in fs.active_cats.iter().enumerate() {
                            if j != idx {
                                let rc = cat as usize;
                                fs.cand_cat_bs[rc >> 6] &= !(1u64 << (rc & 63));
                            }
                        }
                        for cls in 0..k {
                            fs.mc_trial_cw[cls] = fs.mc_pref_cw[cls] + fs.mc_miss_cw[cls];
                        }
                        let wl = l_w + miss_w;
                        let gain = eval_multiclass_gain(
                            criterion,
                            parent_entropy,
                            &fs.mc_trial_cw,
                            wl,
                            &fs.grp_mc_cw[0..k],
                            r_w,
                            parent_w,
                            inv_w_root,
                        );
                        fs.try_accept_cat(
                            ExactSplitCandidate {
                                feature: feat_u32,
                                gain,
                                is_categorical: true,
                                threshold: 0.0,
                                default_left: true,
                                cat_words: cat_words as u16,
                            },
                            cat_words,
                            wl,
                            r_w,
                            min_imp,
                            allow_fb,
                        );
                    }
                    if l_n >= min_leaf && r_n + miss_n >= min_leaf {
                        fs.cand_cat_bs[..cat_words].fill(0);
                        set_bit(&mut fs.cand_cat_bs, ci);
                        for cls in 0..k {
                            fs.mc_trial_cw[cls] = fs.grp_mc_cw[cls] + fs.mc_miss_cw[cls];
                        }
                        let wr = r_w + miss_w;
                        let gain = eval_multiclass_gain(
                            criterion,
                            parent_entropy,
                            &fs.mc_pref_cw,
                            l_w,
                            &fs.mc_trial_cw,
                            wr,
                            parent_w,
                            inv_w_root,
                        );
                        fs.try_accept_cat(
                            ExactSplitCandidate {
                                feature: feat_u32,
                                gain,
                                is_categorical: true,
                                threshold: 0.0,
                                default_left: false,
                                cat_words: cat_words as u16,
                            },
                            cat_words,
                            l_w,
                            wr,
                            min_imp,
                            allow_fb,
                        );
                    }
                } else if l_n >= min_leaf && r_n >= min_leaf {
                    let dl = l_n >= r_n;
                    if dl {
                        fs.cand_cat_bs[..cat_words].fill(u64::MAX);
                        for (j, &cat) in fs.active_cats.iter().enumerate() {
                            if j != idx {
                                let rc = cat as usize;
                                fs.cand_cat_bs[rc >> 6] &= !(1u64 << (rc & 63));
                            }
                        }
                    } else {
                        fs.cand_cat_bs[..cat_words].fill(0);
                        set_bit(&mut fs.cand_cat_bs, ci);
                    }
                    let gain = eval_multiclass_gain(
                        criterion,
                        parent_entropy,
                        &fs.mc_pref_cw,
                        l_w,
                        &fs.grp_mc_cw[0..k],
                        r_w,
                        parent_w,
                        inv_w_root,
                    );
                    fs.try_accept_cat(
                        ExactSplitCandidate {
                            feature: feat_u32,
                            gain,
                            is_categorical: true,
                            threshold: 0.0,
                            default_left: dl,
                            cat_words: cat_words as u16,
                        },
                        cat_words,
                        l_w,
                        r_w,
                        min_imp,
                        allow_fb,
                    );
                }
            }

            // K per-class probability sweeps (with touched-class entropy pre-filtering and
            // deferred bitset materialization on non-winning cuts).
            let cat_ent_norm = if matches!(
                criterion,
                ClassificationCriterion::Entropy | ClassificationCriterion::EntropyLn
            ) {
                pow2_norm_scale(parent_w).map(|(scale, inv_scale)| {
                    let pe_ln = match criterion {
                        ClassificationCriterion::EntropyLn => parent_entropy,
                        ClassificationCriterion::Entropy => {
                            parent_entropy * core::f64::consts::LN_2
                        }
                        ClassificationCriterion::Gini => 0.0,
                    };
                    (scale, inv_scale, scale * pe_ln, entropy_scaled_err_bound(k))
                })
            } else {
                None
            };

            for class_idx in 0..k {
                fs.cat_order.clear();
                for &cat in &fs.active_cats {
                    let ci = cat as usize;
                    let w = fs.cat_w[ci];
                    let key = if w > 0.0 {
                        canonicalize_f64(fs.cat_mc_cw[ci * k + class_idx] / w)
                    } else {
                        0.0
                    };
                    fs.cat_order.push((key, cat));
                }
                fs.cat_order
                    .sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

                // Reverse suffix sums across sorted categories.
                let mut acc_n = 0u32;
                let mut acc_w = 0.0_f64;
                for i in (0..m).rev() {
                    let ci = fs.cat_order[i].1 as usize;
                    acc_n += fs.cat_cnt[ci];
                    acc_w += fs.cat_w[ci];
                    fs.suf_cnt[i] = acc_n;
                    fs.suf_w[i] = acc_w;
                    let off = i * k;
                    let c_off = ci * k;
                    if i + 1 == m {
                        fs.suf_mc_cw[off..off + k].copy_from_slice(&fs.cat_mc_cw[c_off..c_off + k]);
                    } else {
                        let next_off = (i + 1) * k;
                        for cls in 0..k {
                            fs.suf_mc_cw[off + cls] =
                                fs.cat_mc_cw[c_off + cls] + fs.suf_mc_cw[next_off + cls];
                        }
                    }
                }

                fs.mc_pref_cw.fill(0.0);
                let mut cat_max_ce = f64::INFINITY;
                if let Some((scale, inv_scale, pe_s_ln, beta)) = cat_ent_norm {
                    fs.mc_left_xlnx[..k].fill(0.0);
                    for cls in 0..k {
                        fs.mc_right_xlnx[cls] = neg_x_ln_x_unit(fs.suf_mc_cw[cls] * scale);
                    }
                    if miss_n > 0 {
                        for cls in 0..k {
                            let mw = fs.mc_miss_cw[cls];
                            fs.mc_left_miss_xlnx[cls] = neg_x_ln_x_unit(mw * scale);
                            fs.mc_right_miss_xlnx[cls] =
                                neg_x_ln_x_unit((fs.suf_mc_cw[cls] + mw) * scale);
                        }
                    }
                    let floor = fs.best.map_or(min_imp, |b| b.gain.max(min_imp));
                    cat_max_ce = entropy_scaled_max_child(
                        criterion, pe_s_ln, inv_scale, inv_w_root, floor, beta,
                    );
                }

                let mut l_n = 0u32;
                let mut l_w = 0.0_f64;
                for i in 0..(m - 1) {
                    let ci = fs.cat_order[i].1 as usize;
                    let c_off = ci * k;
                    let suf_off = (i + 1) * k;
                    l_n += fs.cat_cnt[ci];
                    l_w += fs.cat_w[ci];
                    if let Some((scale, _, _, _)) = cat_ent_norm {
                        for cls in 0..k {
                            let cw_add = fs.cat_mc_cw[c_off + cls];
                            if cw_add > 0.0 {
                                let lw_c = fs.mc_pref_cw[cls] + cw_add;
                                fs.mc_pref_cw[cls] = lw_c;
                                let rw_c = fs.suf_mc_cw[suf_off + cls];
                                fs.mc_left_xlnx[cls] = neg_x_ln_x_unit(lw_c * scale);
                                fs.mc_right_xlnx[cls] = neg_x_ln_x_unit(rw_c * scale);
                                if miss_n > 0 {
                                    let mw = fs.mc_miss_cw[cls];
                                    fs.mc_left_miss_xlnx[cls] =
                                        neg_x_ln_x_unit((lw_c + mw) * scale);
                                    fs.mc_right_miss_xlnx[cls] =
                                        neg_x_ln_x_unit((rw_c + mw) * scale);
                                }
                            }
                        }
                    } else {
                        for cls in 0..k {
                            fs.mc_pref_cw[cls] += fs.cat_mc_cw[c_off + cls];
                        }
                    }
                    let r_n = fs.suf_cnt[i + 1];
                    let r_w = fs.suf_w[i + 1];

                    if miss_n > 0 {
                        if l_n + miss_n >= min_leaf && r_n >= min_leaf {
                            let wl = l_w + miss_w;
                            let pass_ent = if let Some((scale, _, _, _)) = cat_ent_norm
                                && !(allow_fb && fs.best.is_none())
                                && wl > 0.0
                                && r_w > 0.0
                            {
                                let wl_s = wl * scale;
                                let wr_s = r_w * scale;
                                if wl_s > 0.0 && wr_s > 0.0 {
                                    let mut s_l = 0.0_f64;
                                    let mut s_r = 0.0_f64;
                                    let mut wl_sum = 0.0_f64;
                                    let mut wr_sum = 0.0_f64;
                                    for cls in 0..k {
                                        s_l += fs.mc_left_miss_xlnx[cls];
                                        s_r += fs.mc_right_xlnx[cls];
                                        wl_sum += fs.mc_pref_cw[cls] + fs.mc_miss_cw[cls];
                                        wr_sum += fs.suf_mc_cw[suf_off + cls];
                                    }
                                    let ce = (s_l + (wl_sum * scale) * wl_s.ln()).max(0.0)
                                        + (s_r + (wr_sum * scale) * wr_s.ln()).max(0.0);
                                    !ce.is_finite() || ce <= cat_max_ce
                                } else {
                                    true
                                }
                            } else {
                                true
                            };
                            if pass_ent {
                                for cls in 0..k {
                                    fs.mc_trial_cw[cls] = fs.mc_pref_cw[cls] + fs.mc_miss_cw[cls];
                                }
                                let gain = eval_multiclass_gain(
                                    criterion,
                                    parent_entropy,
                                    &fs.mc_trial_cw,
                                    wl,
                                    &fs.suf_mc_cw[suf_off..suf_off + k],
                                    r_w,
                                    parent_w,
                                    inv_w_root,
                                );
                                let need_bs = (gain.is_finite()
                                    && gain > min_imp
                                    && fs.best.is_none_or(|b| gain >= b.gain))
                                    || (fs.best.is_none() && allow_fb && wl > 0.0 && r_w > 0.0);
                                if need_bs {
                                    fs.cand_cat_bs[..cat_words].fill(u64::MAX);
                                    for j in (i + 1)..m {
                                        let rc = fs.cat_order[j].1 as usize;
                                        fs.cand_cat_bs[rc >> 6] &= !(1u64 << (rc & 63));
                                    }
                                    fs.try_accept_cat(
                                        ExactSplitCandidate {
                                            feature: feat_u32,
                                            gain,
                                            is_categorical: true,
                                            threshold: 0.0,
                                            default_left: true,
                                            cat_words: cat_words as u16,
                                        },
                                        cat_words,
                                        wl,
                                        r_w,
                                        min_imp,
                                        allow_fb,
                                    );
                                    if let (Some((_, inv_scale, pe_s_ln, beta)), Some(b)) =
                                        (cat_ent_norm, fs.best)
                                    {
                                        cat_max_ce = entropy_scaled_max_child(
                                            criterion,
                                            pe_s_ln,
                                            inv_scale,
                                            inv_w_root,
                                            b.gain.max(min_imp),
                                            beta,
                                        );
                                    }
                                }
                            }
                        }
                        if l_n >= min_leaf && r_n + miss_n >= min_leaf {
                            let wr = r_w + miss_w;
                            let pass_ent = if let Some((scale, _, _, _)) = cat_ent_norm
                                && !(allow_fb && fs.best.is_none())
                                && l_w > 0.0
                                && wr > 0.0
                            {
                                let wl_s = l_w * scale;
                                let wr_s = wr * scale;
                                if wl_s > 0.0 && wr_s > 0.0 {
                                    let mut s_l = 0.0_f64;
                                    let mut s_r = 0.0_f64;
                                    let mut wl_sum = 0.0_f64;
                                    let mut wr_sum = 0.0_f64;
                                    for cls in 0..k {
                                        s_l += fs.mc_left_xlnx[cls];
                                        s_r += fs.mc_right_miss_xlnx[cls];
                                        wl_sum += fs.mc_pref_cw[cls];
                                        wr_sum += fs.suf_mc_cw[suf_off + cls] + fs.mc_miss_cw[cls];
                                    }
                                    let ce = (s_l + (wl_sum * scale) * wl_s.ln()).max(0.0)
                                        + (s_r + (wr_sum * scale) * wr_s.ln()).max(0.0);
                                    !ce.is_finite() || ce <= cat_max_ce
                                } else {
                                    true
                                }
                            } else {
                                true
                            };
                            if pass_ent {
                                for cls in 0..k {
                                    fs.mc_trial_cw[cls] =
                                        fs.suf_mc_cw[suf_off + cls] + fs.mc_miss_cw[cls];
                                }
                                let gain = eval_multiclass_gain(
                                    criterion,
                                    parent_entropy,
                                    &fs.mc_pref_cw,
                                    l_w,
                                    &fs.mc_trial_cw,
                                    wr,
                                    parent_w,
                                    inv_w_root,
                                );
                                let need_bs = (gain.is_finite()
                                    && gain > min_imp
                                    && fs.best.is_none_or(|b| gain >= b.gain))
                                    || (fs.best.is_none() && allow_fb && l_w > 0.0 && wr > 0.0);
                                if need_bs {
                                    fs.cand_cat_bs[..cat_words].fill(0);
                                    for j in 0..=i {
                                        set_bit(&mut fs.cand_cat_bs, fs.cat_order[j].1 as usize);
                                    }
                                    fs.try_accept_cat(
                                        ExactSplitCandidate {
                                            feature: feat_u32,
                                            gain,
                                            is_categorical: true,
                                            threshold: 0.0,
                                            default_left: false,
                                            cat_words: cat_words as u16,
                                        },
                                        cat_words,
                                        l_w,
                                        wr,
                                        min_imp,
                                        allow_fb,
                                    );
                                    if let (Some((_, inv_scale, pe_s_ln, beta)), Some(b)) =
                                        (cat_ent_norm, fs.best)
                                    {
                                        cat_max_ce = entropy_scaled_max_child(
                                            criterion,
                                            pe_s_ln,
                                            inv_scale,
                                            inv_w_root,
                                            b.gain.max(min_imp),
                                            beta,
                                        );
                                    }
                                }
                            }
                        }
                    } else if l_n >= min_leaf && r_n >= min_leaf {
                        let pass_ent = if let Some((scale, _, _, _)) = cat_ent_norm
                            && !(allow_fb && fs.best.is_none())
                            && l_w > 0.0
                            && r_w > 0.0
                        {
                            let wl_s = l_w * scale;
                            let wr_s = r_w * scale;
                            if wl_s > 0.0 && wr_s > 0.0 {
                                let mut s_l = 0.0_f64;
                                let mut s_r = 0.0_f64;
                                let mut wl_sum = 0.0_f64;
                                let mut wr_sum = 0.0_f64;
                                for cls in 0..k {
                                    s_l += fs.mc_left_xlnx[cls];
                                    s_r += fs.mc_right_xlnx[cls];
                                    wl_sum += fs.mc_pref_cw[cls];
                                    wr_sum += fs.suf_mc_cw[suf_off + cls];
                                }
                                let ce = (s_l + (wl_sum * scale) * wl_s.ln()).max(0.0)
                                    + (s_r + (wr_sum * scale) * wr_s.ln()).max(0.0);
                                !ce.is_finite() || ce <= cat_max_ce
                            } else {
                                true
                            }
                        } else {
                            true
                        };
                        if pass_ent {
                            let dl = l_n >= r_n;
                            let gain = eval_multiclass_gain(
                                criterion,
                                parent_entropy,
                                &fs.mc_pref_cw,
                                l_w,
                                &fs.suf_mc_cw[suf_off..suf_off + k],
                                r_w,
                                parent_w,
                                inv_w_root,
                            );
                            let need_bs = (gain.is_finite()
                                && gain > min_imp
                                && fs.best.is_none_or(|b| gain >= b.gain))
                                || (fs.best.is_none() && allow_fb && l_w > 0.0 && r_w > 0.0);
                            if need_bs {
                                if dl {
                                    fs.cand_cat_bs[..cat_words].fill(u64::MAX);
                                    for j in (i + 1)..m {
                                        let rc = fs.cat_order[j].1 as usize;
                                        fs.cand_cat_bs[rc >> 6] &= !(1u64 << (rc & 63));
                                    }
                                } else {
                                    fs.cand_cat_bs[..cat_words].fill(0);
                                    for j in 0..=i {
                                        set_bit(&mut fs.cand_cat_bs, fs.cat_order[j].1 as usize);
                                    }
                                }
                                fs.try_accept_cat(
                                    ExactSplitCandidate {
                                        feature: feat_u32,
                                        gain,
                                        is_categorical: true,
                                        threshold: 0.0,
                                        default_left: dl,
                                        cat_words: cat_words as u16,
                                    },
                                    cat_words,
                                    l_w,
                                    r_w,
                                    min_imp,
                                    allow_fb,
                                );
                                if let (Some((_, inv_scale, pe_s_ln, beta)), Some(b)) =
                                    (cat_ent_norm, fs.best)
                                {
                                    cat_max_ce = entropy_scaled_max_child(
                                        criterion,
                                        pe_s_ln,
                                        inv_scale,
                                        inv_w_root,
                                        b.gain.max(min_imp),
                                        beta,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }

        if m >= 2 && miss_n > 0 && fin_n >= min_leaf && miss_n >= min_leaf {
            // Recompute fin_cw into mc_pref_cw.
            fs.mc_pref_cw.fill(0.0);
            fs.cand_cat_bs[..cat_words].fill(0);
            for &cat in &fs.active_cats {
                let ci = cat as usize;
                set_bit(&mut fs.cand_cat_bs, ci);
                let off = ci * k;
                for cls in 0..k {
                    fs.mc_pref_cw[cls] += fs.cat_mc_cw[off + cls];
                }
            }
            let gain = eval_multiclass_gain(
                criterion,
                parent_entropy,
                &fs.mc_pref_cw,
                fin_w,
                &fs.mc_miss_cw,
                miss_w,
                parent_w,
                inv_w_root,
            );
            fs.try_accept_cat(
                ExactSplitCandidate {
                    feature: feat_u32,
                    gain,
                    is_categorical: true,
                    threshold: 0.0,
                    default_left: false,
                    cat_words: cat_words as u16,
                },
                cat_words,
                fin_w,
                miss_w,
                min_imp,
                allow_fb,
            );
        }
    }

    // Clear touched category slots (`O(m)`).
    for &c in &fs.active_cats {
        let ci = c as usize;
        fs.cat_cnt[ci] = 0;
        fs.cat_g[ci] = 0.0;
        fs.cat_w[ci] = 0.0;
        if is_mc {
            let off = ci * num_classes;
            fs.cat_mc_cw[off..off + num_classes].fill(0.0);
        }
    }
    true
}

/// Routes a training row `row` down `build_nodes` using `ExactDataset` continuous values / raw categories.
#[inline]
fn route_row_down_exact_build_nodes(
    dataset: &ExactDataset,
    build_nodes: &[ExactBuildNode],
    cat_bitsets: &[u64],
    row: usize,
) -> usize {
    let mut u = 0usize;
    loop {
        let bn = build_nodes[u];
        if bn.is_leaf {
            return u;
        }
        let f = bn.feature as usize;
        let goes_left = if bn.is_categorical {
            let code = dataset.cat_codes[f].as_deref().map_or(u32::MAX, |c| c[row]);
            if code == u32::MAX {
                bn.default_left
            } else {
                let start = bn.cat_bitset_offset as usize;
                let words = usize::from(bn.cat_bitset_words);
                let word_idx = (code >> 6) as usize;
                if word_idx >= words {
                    bn.default_left
                } else {
                    bitset_contains(&cat_bitsets[start..start + words], code as usize)
                }
            }
        } else {
            let v = dataset.value_f64(f, row);
            if v.is_nan() {
                bn.default_left
            } else {
                v <= bn.threshold
            }
        };
        u = if goes_left {
            bn.left_child as usize
        } else {
            bn.right_child as usize
        };
    }
}

/// Stable order-preserving partition of `active[start..start + len]` using `scratch[..len]`,
/// returning `(n_left_entries, n_left_samples)`. When `packed_mult == true`, each entry packs
/// `(row_id << 8) | mult` (`mult in 1..=255`).
#[allow(clippy::too_many_arguments)]
fn partition_exact_rows(
    dataset: &ExactDataset,
    active: &mut [u32],
    scratch: &mut [u32],
    start: usize,
    len: usize,
    packed_mult: bool,
    feature: u32,
    is_categorical: bool,
    threshold: f64,
    default_left: bool,
    cat_bs: &[u64],
) -> (usize, usize) {
    let f = feature as usize;
    let slice = &mut active[start..start + len];
    let mut n_left = 0usize;
    let mut n_left_samples = 0usize;
    let mut n_right = 0usize;

    if is_categorical {
        let codes = dataset.cat_codes[f].as_deref().unwrap_or(&[]);
        let words = cat_bs.len();
        for i in 0..len {
            let entry = slice[i];
            let r = if packed_mult { entry >> 8 } else { entry };
            let code = codes[r as usize];
            let goes_left = if code == u32::MAX || ((code >> 6) as usize) >= words {
                default_left
            } else {
                bitset_contains(cat_bs, code as usize)
            };
            if goes_left {
                slice[n_left] = entry;
                n_left += 1;
                n_left_samples += if packed_mult {
                    (entry & 0xff) as usize
                } else {
                    1
                };
            } else {
                scratch[n_right] = entry;
                n_right += 1;
            }
        }
    } else if dataset.is_f32() {
        let col_keys = dataset.col_slice_f32(f);
        let has_missing = dataset.has_missing_col[f];
        match f64_threshold_to_f32_max_left_key(threshold) {
            Some(max_left_key) => {
                if packed_mult {
                    if !has_missing {
                        for i in 0..len {
                            let entry = slice[i];
                            if col_keys[(entry >> 8) as usize] <= max_left_key {
                                slice[n_left] = entry;
                                n_left += 1;
                                n_left_samples += (entry & 0xff) as usize;
                            } else {
                                scratch[n_right] = entry;
                                n_right += 1;
                            }
                        }
                    } else {
                        for i in 0..len {
                            let entry = slice[i];
                            let k = col_keys[(entry >> 8) as usize];
                            let goes_left = if k == F32_ORDER_KEY_NAN {
                                default_left
                            } else {
                                k <= max_left_key
                            };
                            if goes_left {
                                slice[n_left] = entry;
                                n_left += 1;
                                n_left_samples += (entry & 0xff) as usize;
                            } else {
                                scratch[n_right] = entry;
                                n_right += 1;
                            }
                        }
                    }
                } else if !has_missing {
                    for i in 0..len {
                        let r = slice[i];
                        if col_keys[r as usize] <= max_left_key {
                            slice[n_left] = r;
                            n_left += 1;
                        } else {
                            scratch[n_right] = r;
                            n_right += 1;
                        }
                    }
                    n_left_samples = n_left;
                } else {
                    for i in 0..len {
                        let r = slice[i];
                        let k = col_keys[r as usize];
                        let goes_left = if k == F32_ORDER_KEY_NAN {
                            default_left
                        } else {
                            k <= max_left_key
                        };
                        if goes_left {
                            slice[n_left] = r;
                            n_left += 1;
                        } else {
                            scratch[n_right] = r;
                            n_right += 1;
                        }
                    }
                    n_left_samples = n_left;
                }
            }
            None => {
                if !has_missing {
                    scratch[..len].copy_from_slice(slice);
                    n_right = len;
                } else {
                    for i in 0..len {
                        let entry = slice[i];
                        let r = if packed_mult { entry >> 8 } else { entry };
                        let k = col_keys[r as usize];
                        let goes_left = k == F32_ORDER_KEY_NAN && default_left;
                        if goes_left {
                            slice[n_left] = entry;
                            n_left += 1;
                            n_left_samples += if packed_mult {
                                (entry & 0xff) as usize
                            } else {
                                1
                            };
                        } else {
                            scratch[n_right] = entry;
                            n_right += 1;
                        }
                    }
                }
            }
        }
    } else {
        let col = dataset.col_slice_f64(f);
        for i in 0..len {
            let r = slice[i];
            let v = col[r as usize];
            let goes_left = if v.is_nan() {
                default_left
            } else {
                v <= threshold
            };
            if goes_left {
                slice[n_left] = r;
                n_left += 1;
            } else {
                scratch[n_right] = r;
                n_right += 1;
            }
        }
        n_left_samples = n_left;
    }

    if n_right > 0 {
        slice[n_left..len].copy_from_slice(&scratch[..n_right]);
    }
    (n_left, n_left_samples)
}

#[inline]
fn exact_node_has_target_variation(
    ctx: &ExactSharedContext,
    rows: &[u32],
    packed_mult: bool,
) -> bool {
    match ctx.task {
        ForestTask::MulticlassClassification { .. } => true,
        ForestTask::Regression | ForestTask::BinaryClassification(_) => {
            let mut first: Option<f64> = None;
            for &entry in rows {
                let r = if packed_mult {
                    (entry >> 8) as usize
                } else {
                    entry as usize
                };
                let w = ctx.weights_f64.as_deref().map_or(1.0_f64, |ws| ws[r]);
                if w > 0.0 {
                    let y = ctx.targets_f64[r];
                    match first {
                        None => first = Some(y),
                        Some(y0) if y != y0 => return true,
                        _ => {}
                    }
                }
            }
            false
        }
    }
}

#[inline]
fn can_exact_node_split(
    ctx: &ExactSharedContext,
    node_len: usize,
    depth: u32,
    sum_grad: f64,
    sum_hess: f64,
    mc_cw: Option<&[f64]>,
) -> bool {
    if ctx.dataset.non_trivial_features.is_empty() {
        return false;
    }
    if depth >= ctx.spec.max_depth {
        return false;
    }
    if node_len < (ctx.spec.min_samples_split as usize) {
        return false;
    }
    if node_len < (ctx.spec.min_samples_leaf as usize).saturating_mul(2) {
        return false;
    }
    if sum_hess <= 0.0 {
        return false;
    }
    match ctx.task {
        ForestTask::Regression => true,
        ForestTask::BinaryClassification(_) => sum_grad > 0.0 && sum_grad < sum_hess,
        ForestTask::MulticlassClassification { .. } => {
            if let Some(cw) = mc_cw {
                let mut active = 0usize;
                for &w in cw {
                    if w > 0.0 {
                        active += 1;
                        if active >= 2 {
                            return true;
                        }
                    }
                }
                false
            } else {
                false
            }
        }
    }
}

/// Monotonically non-decreasing per-feature extraction/sort operation estimate for `m_entries`
/// active node entries over a dataset of `n_rows` rows.
#[inline]
fn exact_feature_sort_work(
    is_f32: bool,
    n_rows: usize,
    m_entries: usize,
    use_presort: bool,
) -> usize {
    let m = m_entries.max(1);
    if use_presort {
        n_rows.saturating_add(m)
    } else if is_f32 {
        let log2_m = (m.max(2).ilog2() as usize).max(1);
        let cmp_work = m.saturating_mul(log2_m);
        if m >= RADIX_SORT_MIN_LEN {
            // Continuous monotone upper cap matching 4-pass 8-bit / 3-pass 11-bit radix passes.
            cmp_work.min(m.saturating_mul(4).saturating_add(1_024))
        } else {
            cmp_work
        }
    } else {
        let log2_m = (m.max(2).ilog2() as usize).max(1);
        m.saturating_mul(2).saturating_mul(log2_m)
    }
}

/// Per-sample tie-grouping and impurity-scoring operation multiplier for `task`.
#[inline]
fn exact_feature_score_mult(task: ForestTask) -> usize {
    match task {
        ForestTask::Regression
        | ForestTask::BinaryClassification(ClassificationCriterion::Gini) => 2,
        ForestTask::BinaryClassification(
            ClassificationCriterion::Entropy | ClassificationCriterion::EntropyLn,
        ) => 6,
        ForestTask::MulticlassClassification {
            criterion: ClassificationCriterion::Gini,
            num_classes,
        } => 2usize.saturating_add(num_classes),
        ForestTask::MulticlassClassification {
            criterion: ClassificationCriterion::Entropy | ClassificationCriterion::EntropyLn,
            num_classes,
        } => 2usize.saturating_add(num_classes.saturating_mul(4)),
    }
}

/// Computes the work-proportional active worker count (`1..=pool_threads.min(n_nt)`) for
/// intra-node feature-parallel Exact CART split evaluation at a single node.
#[inline]
fn exact_cart_node_threads(
    ctx: &ExactSharedContext,
    pool_threads: usize,
    m_entries: usize,
    sample_count: usize,
    use_presort: bool,
) -> usize {
    let n_nt = ctx.dataset.non_trivial_features.len();
    if ctx.mtry < n_nt
        || pool_threads <= 1
        || n_nt < 2
        || sample_count < MIN_PARALLEL_CART_NODE_SAMPLES
    {
        return 1;
    }
    let sort_work = exact_feature_sort_work(
        ctx.dataset.is_f32(),
        ctx.dataset.n_rows,
        m_entries,
        use_presort,
    );
    let score_mult = exact_feature_score_mult(ctx.task);
    let cat_extra = ctx.dataset.max_cat_cardinality.min(sample_count);
    let score_work = sample_count
        .max(m_entries)
        .saturating_add(cat_extra)
        .saturating_mul(score_mult);
    let per_feat_work = sort_work.saturating_add(score_work);
    let total_work = n_nt.saturating_mul(per_feat_work);
    let work_threads = total_work / MIN_EXACT_CART_WORK_PER_THREAD;
    pool_threads.min(n_nt).min(work_threads).max(1)
}

/// Monotone upper bound on [`exact_cart_node_threads`] across all nodes of a single-tree build
/// for `ctx` when executed on a pool with up to `max_pool_threads` threads.
#[inline]
fn max_exact_cart_threads(ctx: &ExactSharedContext, max_pool_threads: usize) -> usize {
    let max_m = ctx.n_struct;
    if ctx.dataset.presorted_offsets.is_empty() {
        return exact_cart_node_threads(ctx, max_pool_threads, max_m, max_m, false);
    }
    let t_presort = exact_cart_node_threads(ctx, max_pool_threads, max_m, max_m, true);
    // Binary-search the largest `m_entries <= max_m` where `can_use_presort_for_node(m, true)` is false.
    let mut lo = 0usize;
    let mut hi = max_m;
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if ctx.dataset.can_use_presort_for_node(mid, true) {
            hi = mid - 1;
        } else {
            lo = mid;
        }
    }
    if lo == 0 {
        t_presort
    } else {
        let max_samples_no_presort = if ctx.spec.bootstrap { max_m } else { lo };
        let t_no_presort =
            exact_cart_node_threads(ctx, max_pool_threads, lo, max_samples_no_presort, false);
        t_no_presort.max(t_presort)
    }
}

/// Builds a single exact tree `tree_idx` into `ws.compiled_*` with **zero heap allocations**.
fn build_exact_tree_into_ws(
    ctx: &ExactSharedContext,
    tree_idx: usize,
    master_rng: &Xoshiro256PlusPlus,
    ws: &mut ExactWorkerWorkspace,
    cart_par_scratch: Option<&mut PerThreadScratch<Option<ExactFeatureScratch>>>,
    pool: &ThreadPool,
) -> Result<()> {
    let n_rows = ctx.dataset.n_rows;
    let n_draw = ctx.n_draw;
    let n_struct = ctx.n_struct;
    let n_est = ctx.n_est;
    let num_classes = ctx.num_classes();
    let is_mc = num_classes >= 3;
    let mut tree_rng = master_rng.fork_stream(tree_idx as u64);

    // 1. Sample structure (and optional disjoint estimation) rows in monotone non-decreasing order.
    let is_default_sampling = ctx.sampling.is_default_uniform_unpaired();
    let can_pack_mult = is_default_sampling
        && ctx.spec.bootstrap
        && ctx.dataset.is_f32()
        && n_rows < (1usize << 24)
        && ctx.dataset.max_cat_cardinality == 0
        && (!ctx.spec.leaf_membership || ctx.spec.honesty.is_some());
    let mut packed_mult = false;
    let actual_struct_len: usize;
    let actual_est_len: usize;
    let mut root_active_len: usize;

    if !is_default_sampling {
        let Some(samp_scratch) = ws.sampling_scratch.as_mut() else {
            return Err(ArborError::InvalidData {
                context: "build_exact_tree_into_ws",
                reason: "missing SamplingScratch for non-default sampling strategy".to_string(),
            });
        };
        let drawn = ctx.sampling.draw_tree_sample(
            tree_idx,
            &mut tree_rng,
            samp_scratch,
            &mut ws.active_rows,
            &mut ws.est_indices,
            &mut ws.in_bag_tmp,
            ctx.spec.oob_score,
        );
        actual_struct_len = drawn.struct_len;
        actual_est_len = drawn.est_len;
        root_active_len = actual_struct_len;
    } else {
        actual_struct_len = n_struct;
        actual_est_len = n_est;
        root_active_len = n_struct;
        if ctx.spec.oob_score {
            ws.in_bag_tmp.fill(0);
        }
        if ctx.spec.honesty.is_none() {
            if ctx.spec.bootstrap {
                ws.bag_counts[..n_rows].fill(0);
                let mut max_cnt = 0u32;
                for _ in 0..n_draw {
                    let r = tree_rng.next_usize_below(n_rows);
                    ws.bag_counts[r] += 1;
                    if ws.bag_counts[r] > max_cnt {
                        max_cnt = ws.bag_counts[r];
                    }
                }
                packed_mult = can_pack_mult && max_cnt <= 255;
                let mut pos = 0usize;
                if packed_mult {
                    for (r, &cnt) in ws.bag_counts[..n_rows].iter().enumerate() {
                        if cnt > 0 {
                            if ctx.spec.oob_score {
                                ws.in_bag_tmp[r >> 6] |= 1u64 << (r & 63);
                            }
                            ws.active_rows[pos] = ((r as u32) << 8) | cnt;
                            pos += 1;
                        }
                    }
                    root_active_len = pos;
                } else {
                    for (r, &cnt) in ws.bag_counts[..n_rows].iter().enumerate() {
                        if cnt > 0 {
                            if ctx.spec.oob_score {
                                ws.in_bag_tmp[r >> 6] |= 1u64 << (r & 63);
                            }
                            for _ in 0..cnt {
                                ws.active_rows[pos] = r as u32;
                                pos += 1;
                            }
                        }
                    }
                }
            } else if n_draw < n_rows {
                let mut pos = 0usize;
                for r in 0..n_rows {
                    let needed = n_draw - pos;
                    if needed == 0 {
                        break;
                    }
                    let remaining = n_rows - r;
                    if tree_rng.next_usize_below(remaining) < needed {
                        ws.active_rows[pos] = r as u32;
                        pos += 1;
                        if ctx.spec.oob_score {
                            ws.in_bag_tmp[r >> 6] |= 1u64 << (r & 63);
                        }
                    }
                }
            } else {
                for r in 0..n_rows {
                    ws.active_rows[r] = r as u32;
                    if ctx.spec.oob_score {
                        ws.in_bag_tmp[r >> 6] |= 1u64 << (r & 63);
                    }
                }
            }
        } else if !ctx.spec.bootstrap {
            if n_draw == n_rows {
                for (r, slot) in ws.bag_counts.iter_mut().enumerate().take(n_rows) {
                    *slot = r as u32;
                }
            } else {
                let mut pos = 0usize;
                for r in 0..n_rows {
                    let needed = n_draw - pos;
                    if needed == 0 {
                        break;
                    }
                    let remaining = n_rows - r;
                    if tree_rng.next_usize_below(remaining) < needed {
                        ws.bag_counts[pos] = r as u32;
                        pos += 1;
                    }
                }
            }
            let mut pos1 = 0usize;
            let mut pos2 = 0usize;
            for k in 0..n_draw {
                let row = ws.bag_counts[k];
                if ctx.spec.oob_score {
                    let r = row as usize;
                    ws.in_bag_tmp[r >> 6] |= 1u64 << (r & 63);
                }
                let need1 = n_struct - pos1;
                let rem = n_draw - k;
                if need1 > 0 && tree_rng.next_usize_below(rem) < need1 {
                    ws.active_rows[pos1] = row;
                    pos1 += 1;
                } else {
                    ws.est_indices[pos2] = row;
                    pos2 += 1;
                }
            }
        } else {
            let p_1 = ctx.p_1;
            let p_2 = ctx.p_2;
            let mut pos1 = 0usize;
            let mut pos2 = 0usize;
            for r in 0..n_rows {
                let need1 = p_1 - pos1;
                let rem = n_rows - r;
                if need1 > 0 && tree_rng.next_usize_below(rem) < need1 {
                    ws.pool_p1[pos1] = r as u32;
                    pos1 += 1;
                } else {
                    ws.pool_p2[pos2] = r as u32;
                    pos2 += 1;
                }
            }
            ws.bag_counts[..n_rows].fill(0);
            let mut max_cnt1 = 0u32;
            for _ in 0..n_struct {
                let r = ws.pool_p1[tree_rng.next_usize_below(p_1)] as usize;
                ws.bag_counts[r] += 1;
                if ws.bag_counts[r] > max_cnt1 {
                    max_cnt1 = ws.bag_counts[r];
                }
            }
            for _ in 0..n_est {
                let r = ws.pool_p2[tree_rng.next_usize_below(p_2)] as usize;
                ws.bag_counts[r] += 1;
            }
            packed_mult = can_pack_mult && max_cnt1 <= 255;
            let mut out1 = 0usize;
            if packed_mult {
                for &row in &ws.pool_p1[..p_1] {
                    let cnt = ws.bag_counts[row as usize];
                    if cnt > 0 {
                        if ctx.spec.oob_score {
                            let r = row as usize;
                            ws.in_bag_tmp[r >> 6] |= 1u64 << (r & 63);
                        }
                        ws.active_rows[out1] = (row << 8) | cnt;
                        out1 += 1;
                    }
                }
                root_active_len = out1;
            } else {
                for &row in &ws.pool_p1[..p_1] {
                    let cnt = ws.bag_counts[row as usize];
                    if cnt > 0 {
                        if ctx.spec.oob_score {
                            let r = row as usize;
                            ws.in_bag_tmp[r >> 6] |= 1u64 << (r & 63);
                        }
                        for _ in 0..cnt {
                            ws.active_rows[out1] = row;
                            out1 += 1;
                        }
                    }
                }
            }
            let mut out2 = 0usize;
            for &row in &ws.pool_p2[..p_2] {
                let cnt = ws.bag_counts[row as usize];
                if cnt > 0 {
                    if ctx.spec.oob_score {
                        let r = row as usize;
                        ws.in_bag_tmp[r >> 6] |= 1u64 << (r & 63);
                    }
                    for _ in 0..cnt {
                        ws.est_indices[out2] = row;
                        out2 += 1;
                    }
                }
            }
        }
    }
    ws.actual_est_len = actual_est_len;

    ws.build_nodes.clear();
    ws.build_cat_bitsets.clear();
    ws.dfs_stack.clear();
    ws.clear_compiled();

    // 2. Root stats on structure sample.
    let (root_g, root_w) = if !is_mc {
        let mut sg = 0.0_f64;
        let mut sw = 0.0_f64;
        if packed_mult {
            for &entry in &ws.active_rows[..root_active_len] {
                let r = (entry >> 8) as usize;
                let mult = entry & 0xff;
                let gr = ctx.scalar_g[r];
                let wr = ctx.weights_f64.as_deref().map_or(1.0_f64, |ws| ws[r]);
                for _ in 0..mult {
                    sg += gr;
                    sw += wr;
                }
            }
        } else {
            for &rid in &ws.active_rows[..actual_struct_len] {
                let r = rid as usize;
                sg += ctx.scalar_g[r];
                sw += ctx.weights_f64.as_deref().map_or(1.0_f64, |ws| ws[r]);
            }
        }
        (sg, sw)
    } else {
        ws.mc_node_cw[0..num_classes].fill(0.0);
        let mut sw = 0.0_f64;
        if let Some(labels) = ctx.labels.as_deref() {
            if packed_mult {
                if let Some(weights) = ctx.weights_f64.as_deref() {
                    for &entry in &ws.active_rows[..root_active_len] {
                        let r = (entry >> 8) as usize;
                        let mult = entry & 0xff;
                        let w = weights[r];
                        let cls = usize::from(labels[r]);
                        for _ in 0..mult {
                            ws.mc_node_cw[cls] += w;
                            sw += w;
                        }
                    }
                } else {
                    for &entry in &ws.active_rows[..root_active_len] {
                        let r = (entry >> 8) as usize;
                        let mult = entry & 0xff;
                        ws.mc_node_cw[usize::from(labels[r])] += f64::from(mult);
                    }
                    sw = actual_struct_len as f64;
                }
            } else if let Some(weights) = ctx.weights_f64.as_deref() {
                for &rid in &ws.active_rows[..actual_struct_len] {
                    let r = rid as usize;
                    let w = weights[r];
                    ws.mc_node_cw[usize::from(labels[r])] += w;
                    sw += w;
                }
            } else {
                for &rid in &ws.active_rows[..actual_struct_len] {
                    let r = rid as usize;
                    ws.mc_node_cw[usize::from(labels[r])] += 1.0_f64;
                }
                sw = actual_struct_len as f64;
            }
        }
        (0.0, sw)
    };

    ws.build_nodes.push(ExactBuildNode {
        is_leaf: true,
        sum_grad: root_g,
        sum_hess: root_w,
        sample_count: actual_struct_len as u32,
        range_start: 0,
        range_len: root_active_len,
        ..ExactBuildNode::default()
    });

    let can_split_root = can_exact_node_split(
        ctx,
        actual_struct_len,
        0,
        root_g,
        root_w,
        if is_mc {
            Some(&ws.mc_node_cw[0..num_classes])
        } else {
            None
        },
    );

    if can_split_root {
        let inv_w_root = 1.0 / root_w;
        let gain_floor = if ctx.task == ForestTask::Regression {
            let mean = root_g * inv_w_root;
            let mut dispersion = 0.0_f64;
            if packed_mult {
                for &entry in &ws.active_rows[..root_active_len] {
                    let r = (entry >> 8) as usize;
                    let mult = entry & 0xff;
                    let w = ctx.weights_f64.as_deref().map_or(1.0_f64, |ws| ws[r]);
                    if w > 0.0 {
                        let res = ctx.scalar_g[r] - w * mean;
                        let term = res * res / w;
                        for _ in 0..mult {
                            dispersion += term;
                        }
                    }
                }
            } else {
                for &rid in &ws.active_rows[..actual_struct_len] {
                    let r = rid as usize;
                    let w = ctx.weights_f64.as_deref().map_or(1.0_f64, |ws| ws[r]);
                    if w > 0.0 {
                        let res = ctx.scalar_g[r] - w * mean;
                        dispersion += res * res / w;
                    }
                }
            }
            64.0 * f64::EPSILON * (dispersion * inv_w_root)
        } else {
            MIN_SPLIT_GAIN_EPS
        };
        let base_min_imp = ctx.spec.min_impurity_decrease.max(gain_floor);
        let fallback_enabled =
            ctx.spec.zero_gain_balanced_tiebreak && ctx.spec.min_impurity_decrease == 0.0;
        let n_nt = ctx.dataset.non_trivial_features.len();
        let use_all_ordered = ctx.mtry >= n_nt;

        let mut cart_par = cart_par_scratch;
        let allocated_cart_t = cart_par
            .as_ref()
            .map_or(0, |ps| ps.iter().take_while(|slot| slot.is_some()).count());

        ws.dfs_stack.push(ExactDfsFrame {
            node_id: 0,
            start: 0,
            len: root_active_len,
            depth: 0,
        });

        while let Some(frame) = ws.dfs_stack.pop() {
            let node = ws.build_nodes[frame.node_id];
            let node_rows = &ws.active_rows[frame.start..frame.start + frame.len];
            let allow_fb =
                fallback_enabled && exact_node_has_target_variation(ctx, node_rows, packed_mult);

            let parent_entropy = match ctx.task {
                ForestTask::BinaryClassification(ClassificationCriterion::Entropy) => {
                    crate::impurity::binary_weighted_entropy(node.sum_grad, node.sum_hess)
                }
                ForestTask::BinaryClassification(ClassificationCriterion::EntropyLn) => {
                    crate::impurity::binary_weighted_entropy_ln(node.sum_grad, node.sum_hess)
                }
                ForestTask::MulticlassClassification {
                    criterion: ClassificationCriterion::Entropy,
                    ..
                } => {
                    let off = frame.node_id * num_classes;
                    crate::impurity::multiclass_weighted_entropy(
                        &ws.mc_node_cw[off..off + num_classes],
                        node.sum_hess,
                    )
                }
                ForestTask::MulticlassClassification {
                    criterion: ClassificationCriterion::EntropyLn,
                    ..
                } => {
                    let off = frame.node_id * num_classes;
                    crate::impurity::multiclass_weighted_entropy_ln(
                        &ws.mc_node_cw[off..off + num_classes],
                        node.sum_hess,
                    )
                }
                _ => 0.0,
            };

            let use_presort = ctx.dataset.can_use_presort_for_node(frame.len, true);
            let use_u8_mult = use_presort
                && ctx.dataset.is_f32()
                && (packed_mult || (is_default_sampling && !ctx.spec.bootstrap));
            if use_u8_mult {
                if packed_mult {
                    for &entry in node_rows {
                        ws.row_mult_u8[(entry >> 8) as usize] = (entry & 0xff) as u8;
                    }
                } else {
                    for &r in node_rows {
                        ws.row_mult_u8[r as usize] = 1;
                    }
                }
            } else if use_presort {
                if packed_mult {
                    for &entry in node_rows {
                        ws.row_mult[(entry >> 8) as usize] = entry & 0xff;
                    }
                } else {
                    for &r in node_rows {
                        ws.row_mult[r as usize] += 1;
                    }
                }
            }
            let row_mult_u8_opt = if use_u8_mult {
                Some(ws.row_mult_u8.as_slice())
            } else {
                None
            };

            ws.feat_scratch.reset_node();

            let active_t = if use_all_ordered && allocated_cart_t > 1 {
                exact_cart_node_threads(
                    ctx,
                    pool.num_threads(),
                    frame.len,
                    node.sample_count as usize,
                    use_presort,
                )
                .min(allocated_cart_t)
            } else {
                1
            };

            if active_t > 1 {
                let par_scratch = cart_par.as_deref_mut().expect("allocated_cart_t > 1");
                for slot_opt in par_scratch.iter_mut().take(active_t) {
                    if let Some(s) = slot_opt.as_mut() {
                        s.reset_node();
                    }
                }
                let next_fi = AtomicUsize::new(0);
                let row_mult_ref = ws.row_mult.as_slice();
                par_scratch.for_each_dynamic(
                    pool,
                    active_t,
                    1,
                    |_tid, slot_opt, _slot_range| {
                        if next_fi.load(AtomicOrdering::Relaxed) >= n_nt {
                            return;
                        }
                        let Some(fs) = slot_opt.as_mut() else {
                            return;
                        };
                        loop {
                            let fi = next_fi.fetch_add(1, AtomicOrdering::Relaxed);
                            if fi >= n_nt {
                                break;
                            }
                            let feat_u32 = ctx.dataset.non_trivial_features[fi];
                            let _ = evaluate_exact_feature(
                                ctx,
                                tree_idx,
                                frame.node_id,
                                master_rng,
                                feat_u32,
                                node_rows,
                                packed_mult,
                                use_presort,
                                row_mult_ref,
                                row_mult_u8_opt,
                                node.sum_hess,
                                parent_entropy,
                                inv_w_root,
                                base_min_imp,
                                allow_fb,
                                fs,
                            );
                        }
                    },
                )?;
                // Deterministic reduction across strictly the `0..active_t` active workers.
                for slot_opt in par_scratch.iter().take(active_t) {
                    if let Some(s) = slot_opt.as_ref() {
                        ws.feat_scratch.merge_from(s);
                    }
                }
            } else if use_all_ordered {
                for &feat_u32 in &ctx.dataset.non_trivial_features {
                    let _ = evaluate_exact_feature(
                        ctx,
                        tree_idx,
                        frame.node_id,
                        master_rng,
                        feat_u32,
                        node_rows,
                        packed_mult,
                        use_presort,
                        &ws.row_mult,
                        row_mult_u8_opt,
                        node.sum_hess,
                        parent_entropy,
                        inv_w_root,
                        base_min_imp,
                        allow_fb,
                        &mut ws.feat_scratch,
                    );
                }
            } else {
                ws.feat_perm[..n_nt].copy_from_slice(&ctx.dataset.non_trivial_features);
                let mut evaluated = 0usize;
                let mut remaining = n_nt;
                while evaluated < ctx.mtry && remaining > 0 {
                    let pick = tree_rng.next_usize_below(remaining);
                    ws.feat_perm.swap(pick, remaining - 1);
                    remaining -= 1;
                    let feat_u32 = ws.feat_perm[remaining];
                    let non_const = evaluate_exact_feature(
                        ctx,
                        tree_idx,
                        frame.node_id,
                        master_rng,
                        feat_u32,
                        node_rows,
                        packed_mult,
                        use_presort,
                        &ws.row_mult,
                        row_mult_u8_opt,
                        node.sum_hess,
                        parent_entropy,
                        inv_w_root,
                        base_min_imp,
                        allow_fb,
                        &mut ws.feat_scratch,
                    );
                    if non_const {
                        evaluated += 1;
                    }
                }
            }

            if use_u8_mult {
                if packed_mult {
                    for &entry in node_rows {
                        ws.row_mult_u8[(entry >> 8) as usize] = 0;
                    }
                } else {
                    for &r in node_rows {
                        ws.row_mult_u8[r as usize] = 0;
                    }
                }
            } else if use_presort {
                if packed_mult {
                    for &entry in node_rows {
                        ws.row_mult[(entry >> 8) as usize] = 0;
                    }
                } else {
                    for &r in node_rows {
                        ws.row_mult[r as usize] = 0;
                    }
                }
            }

            let Some(best) = ws.feat_scratch.winner() else {
                continue;
            };

            let cat_words = usize::from(best.cat_words);
            let (n_left, n_left_samples) = partition_exact_rows(
                &ctx.dataset,
                &mut ws.active_rows,
                &mut ws.scratch_rows,
                frame.start,
                frame.len,
                packed_mult,
                best.feature,
                best.is_categorical,
                best.threshold,
                best.default_left,
                ws.feat_scratch.winner_cat_bs(),
            );
            let n_right = frame.len - n_left;
            let n_right_samples = (node.sample_count as usize) - n_left_samples;
            if n_left_samples < ctx.spec.min_samples_leaf as usize
                || n_right_samples < ctx.spec.min_samples_leaf as usize
            {
                continue;
            }

            let (cat_offset, stored_cat_words) = if best.is_categorical {
                let off = ws.build_cat_bitsets.len();
                let off_u32 = u32::try_from(off).map_err(|_| ArborError::InvalidData {
                    context: "build_exact_tree_into_ws",
                    reason: format!("exact cat bitset offset {off} exceeds u32::MAX"),
                })?;
                ws.build_cat_bitsets
                    .extend_from_slice(&ws.feat_scratch.winner_cat_bs()[..cat_words]);
                (off_u32, best.cat_words)
            } else {
                (0u32, 0u16)
            };

            let left_id = ws.build_nodes.len();
            let right_id = left_id + 1;
            if right_id >= ctx.max_nodes {
                return Err(ArborError::InvalidData {
                    context: "build_exact_tree_into_ws",
                    reason: format!(
                        "node count {} exceeded pre-allocated max_nodes {}",
                        right_id + 1,
                        ctx.max_nodes
                    ),
                });
            }
            let child_depth = frame.depth + 1;
            let left_start = frame.start;
            let right_start = frame.start + n_left;

            let (lg, lw, rg, rw) = if !is_mc {
                let mut lg = 0.0_f64;
                let mut lw = 0.0_f64;
                let mut rg = 0.0_f64;
                let mut rw = 0.0_f64;
                let scalar_g = ctx.scalar_g.as_slice();
                if let Some(weights) = ctx.weights_f64.as_deref() {
                    if packed_mult {
                        for &entry in &ws.active_rows[left_start..left_start + n_left] {
                            let r = (entry >> 8) as usize;
                            let mult = entry & 0xff;
                            let gr = scalar_g[r];
                            let wr = weights[r];
                            if mult == 1 {
                                lg += gr;
                                lw += wr;
                            } else {
                                for _ in 0..mult {
                                    lg += gr;
                                    lw += wr;
                                }
                            }
                        }
                        for &entry in &ws.active_rows[right_start..right_start + n_right] {
                            let r = (entry >> 8) as usize;
                            let mult = entry & 0xff;
                            let gr = scalar_g[r];
                            let wr = weights[r];
                            if mult == 1 {
                                rg += gr;
                                rw += wr;
                            } else {
                                for _ in 0..mult {
                                    rg += gr;
                                    rw += wr;
                                }
                            }
                        }
                    } else {
                        for &rid in &ws.active_rows[left_start..left_start + n_left] {
                            let r = rid as usize;
                            lg += scalar_g[r];
                            lw += weights[r];
                        }
                        for &rid in &ws.active_rows[right_start..right_start + n_right] {
                            let r = rid as usize;
                            rg += scalar_g[r];
                            rw += weights[r];
                        }
                    }
                } else {
                    lw = n_left_samples as f64;
                    rw = n_right_samples as f64;
                    if packed_mult {
                        for &entry in &ws.active_rows[left_start..left_start + n_left] {
                            let r = (entry >> 8) as usize;
                            let mult = entry & 0xff;
                            let gr = scalar_g[r];
                            if mult == 1 {
                                lg += gr;
                            } else {
                                let m2 = gr;
                                let m3 = if mult >= 3 { gr } else { 0.0 };
                                lg = ((lg + gr) + m2) + m3;
                                if mult > 3 {
                                    for _ in 3..mult {
                                        lg += gr;
                                    }
                                }
                            }
                        }
                        for &entry in &ws.active_rows[right_start..right_start + n_right] {
                            let r = (entry >> 8) as usize;
                            let mult = entry & 0xff;
                            let gr = scalar_g[r];
                            if mult == 1 {
                                rg += gr;
                            } else {
                                let m2 = gr;
                                let m3 = if mult >= 3 { gr } else { 0.0 };
                                rg = ((rg + gr) + m2) + m3;
                                if mult > 3 {
                                    for _ in 3..mult {
                                        rg += gr;
                                    }
                                }
                            }
                        }
                    } else {
                        for &rid in &ws.active_rows[left_start..left_start + n_left] {
                            lg += scalar_g[rid as usize];
                        }
                        for &rid in &ws.active_rows[right_start..right_start + n_right] {
                            rg += scalar_g[rid as usize];
                        }
                    }
                }
                (lg, lw, rg, rw)
            } else {
                let l_off = left_id * num_classes;
                let r_off = right_id * num_classes;
                ws.mc_node_cw[l_off..l_off + num_classes].fill(0.0);
                ws.mc_node_cw[r_off..r_off + num_classes].fill(0.0);
                let mut lw = 0.0_f64;
                let mut rw = 0.0_f64;
                if let Some(labels) = ctx.labels.as_deref() {
                    if let Some(weights) = ctx.weights_f64.as_deref() {
                        if packed_mult {
                            for &entry in &ws.active_rows[left_start..left_start + n_left] {
                                let r = (entry >> 8) as usize;
                                let mult = entry & 0xff;
                                let w = weights[r];
                                let cls = usize::from(labels[r]);
                                for _ in 0..mult {
                                    ws.mc_node_cw[l_off + cls] += w;
                                    lw += w;
                                }
                            }
                            for &entry in &ws.active_rows[right_start..right_start + n_right] {
                                let r = (entry >> 8) as usize;
                                let mult = entry & 0xff;
                                let w = weights[r];
                                let cls = usize::from(labels[r]);
                                for _ in 0..mult {
                                    ws.mc_node_cw[r_off + cls] += w;
                                    rw += w;
                                }
                            }
                        } else {
                            for &rid in &ws.active_rows[left_start..left_start + n_left] {
                                let r = rid as usize;
                                let w = weights[r];
                                ws.mc_node_cw[l_off + usize::from(labels[r])] += w;
                                lw += w;
                            }
                            for &rid in &ws.active_rows[right_start..right_start + n_right] {
                                let r = rid as usize;
                                let w = weights[r];
                                ws.mc_node_cw[r_off + usize::from(labels[r])] += w;
                                rw += w;
                            }
                        }
                    } else {
                        lw = n_left_samples as f64;
                        rw = n_right_samples as f64;
                        if packed_mult {
                            for &entry in &ws.active_rows[left_start..left_start + n_left] {
                                let r = (entry >> 8) as usize;
                                let mult = entry & 0xff;
                                ws.mc_node_cw[l_off + usize::from(labels[r])] += f64::from(mult);
                            }
                            for &entry in &ws.active_rows[right_start..right_start + n_right] {
                                let r = (entry >> 8) as usize;
                                let mult = entry & 0xff;
                                ws.mc_node_cw[r_off + usize::from(labels[r])] += f64::from(mult);
                            }
                        } else {
                            for &rid in &ws.active_rows[left_start..left_start + n_left] {
                                ws.mc_node_cw[l_off + usize::from(labels[rid as usize])] += 1.0_f64;
                            }
                            for &rid in &ws.active_rows[right_start..right_start + n_right] {
                                ws.mc_node_cw[r_off + usize::from(labels[rid as usize])] += 1.0_f64;
                            }
                        }
                    }
                }
                (0.0, lw, 0.0, rw)
            };

            {
                let parent_node = &mut ws.build_nodes[frame.node_id];
                parent_node.is_leaf = false;
                parent_node.is_categorical = best.is_categorical;
                parent_node.default_left = best.default_left;
                parent_node.feature = best.feature;
                parent_node.threshold = best.threshold;
                parent_node.cat_bitset_offset = cat_offset;
                parent_node.cat_bitset_words = stored_cat_words;
                parent_node.left_child = left_id as u32;
                parent_node.right_child = right_id as u32;
                parent_node.gain = best.gain;
            }

            ws.build_nodes.push(ExactBuildNode {
                is_leaf: true,
                sum_grad: lg,
                sum_hess: lw,
                sample_count: n_left_samples as u32,
                range_start: left_start,
                range_len: n_left,
                ..ExactBuildNode::default()
            });
            ws.build_nodes.push(ExactBuildNode {
                is_leaf: true,
                sum_grad: rg,
                sum_hess: rw,
                sample_count: n_right_samples as u32,
                range_start: right_start,
                range_len: n_right,
                ..ExactBuildNode::default()
            });

            let can_left = can_exact_node_split(
                ctx,
                n_left_samples,
                child_depth,
                lg,
                lw,
                if is_mc {
                    let off = left_id * num_classes;
                    Some(&ws.mc_node_cw[off..off + num_classes])
                } else {
                    None
                },
            );
            let can_right = can_exact_node_split(
                ctx,
                n_right_samples,
                child_depth,
                rg,
                rw,
                if is_mc {
                    let off = right_id * num_classes;
                    Some(&ws.mc_node_cw[off..off + num_classes])
                } else {
                    None
                },
            );

            if n_left_samples <= n_right_samples {
                if can_right {
                    ws.dfs_stack.push(ExactDfsFrame {
                        node_id: right_id,
                        start: right_start,
                        len: n_right,
                        depth: child_depth,
                    });
                }
                if can_left {
                    ws.dfs_stack.push(ExactDfsFrame {
                        node_id: left_id,
                        start: left_start,
                        len: n_left,
                        depth: child_depth,
                    });
                }
            } else {
                if can_left {
                    ws.dfs_stack.push(ExactDfsFrame {
                        node_id: left_id,
                        start: left_start,
                        len: n_left,
                        depth: child_depth,
                    });
                }
                if can_right {
                    ws.dfs_stack.push(ExactDfsFrame {
                        node_id: right_id,
                        start: right_start,
                        len: n_right,
                        depth: child_depth,
                    });
                }
            }
        }
    }

    // 3. Phase 2 (Honesty): route I_2 over ExactDataset & bottom-up prune empty I_2 leaves.
    let honest_zero_weight_root = if ctx.spec.honesty.is_some() {
        phase2_exact_honest_prune(ctx, ws)
    } else {
        false
    };

    // 4. Phase 3: BFS compilation + Huygens node_impurities() + honest est_leaf_ids.
    compile_exact_build_nodes_to_bfs(ctx, ws, honest_zero_weight_root, packed_mult)?;
    Ok(())
}

fn phase2_exact_honest_prune(ctx: &ExactSharedContext, ws: &mut ExactWorkerWorkspace) -> bool {
    let n_est = ws.actual_est_len;
    let num_classes = ctx.num_classes();
    let is_mc = num_classes >= 3;
    let nb_nodes = ws.build_nodes.len();

    let mut w_i2_root = 0.0_f64;
    match ctx.weights_f64.as_deref() {
        Some(w_slice) => {
            for &rid in &ws.est_indices[..n_est] {
                w_i2_root += w_slice[rid as usize];
            }
        }
        None => {
            w_i2_root = n_est as f64;
        }
    }

    if w_i2_root <= 0.0 {
        ws.build_nodes[0] = ExactBuildNode {
            is_leaf: true,
            sample_count: n_est as u32,
            sum_hess: 0.0,
            sum_grad: 0.0,
            gain: 0.0,
            ..ExactBuildNode::default()
        };
        if is_mc {
            ws.mc_node_cw[0..num_classes].fill(0.0);
        }
        return true;
    }

    ws.est_count[..nb_nodes].fill(0);
    ws.est_sum_hess[..nb_nodes].fill(0.0);
    ws.est_sum_grad[..nb_nodes].fill(0.0);
    if is_mc {
        ws.est_mc_cw[..nb_nodes * num_classes].fill(0.0);
    }

    if let ExactColStorage::F32(ref col_keys) = ctx.dataset.storage
        && ws.build_cat_bitsets.is_empty()
    {
        let n_rows = ctx.dataset.n_rows;
        let build_nodes = ws.build_nodes.as_slice();
        let weights_opt = ctx.weights_f64.as_deref();
        let scalar_g = ctx.scalar_g.as_slice();
        let labels_opt = ctx.labels.as_deref();
        for j in 0..n_est {
            let rid = ws.est_indices[j] as usize;
            let w = weights_opt.map_or(1.0_f64, |ws| ws[rid]);
            if w <= 0.0 {
                continue;
            }
            let mut u = 0usize;
            loop {
                let bn = build_nodes[u];
                if bn.is_leaf {
                    break;
                }
                let k = col_keys[(bn.feature as usize) * n_rows + rid];
                let goes_left = if k == F32_ORDER_KEY_NAN {
                    bn.default_left
                } else {
                    f64::from(order_key_to_f32(k)) <= bn.threshold
                };
                u = if goes_left {
                    bn.left_child as usize
                } else {
                    bn.right_child as usize
                };
            }
            ws.est_count[u] += 1;
            ws.est_sum_hess[u] += w;
            if !is_mc {
                ws.est_sum_grad[u] += scalar_g[rid];
            } else if let Some(labels) = labels_opt {
                ws.est_mc_cw[u * num_classes + usize::from(labels[rid])] += w;
            }
        }
    } else {
        for j in 0..n_est {
            let rid = ws.est_indices[j] as usize;
            let w = ctx.weights_f64.as_deref().map_or(1.0_f64, |ws| ws[rid]);
            if w <= 0.0 {
                continue;
            }
            let u = route_row_down_exact_build_nodes(
                &ctx.dataset,
                &ws.build_nodes,
                &ws.build_cat_bitsets,
                rid,
            );
            ws.est_count[u] += 1;
            ws.est_sum_hess[u] += w;
            if !is_mc {
                ws.est_sum_grad[u] += ctx.scalar_g[rid];
            } else if let Some(labels) = ctx.labels.as_deref() {
                ws.est_mc_cw[u * num_classes + usize::from(labels[rid])] += w;
            }
        }
    }

    for u in (0..nb_nodes).rev() {
        let bn = ws.build_nodes[u];
        if bn.is_leaf {
            ws.build_nodes[u].sample_count = ws.est_count[u];
            ws.build_nodes[u].sum_hess = ws.est_sum_hess[u];
            ws.build_nodes[u].sum_grad = ws.est_sum_grad[u];
            if is_mc {
                let off = u * num_classes;
                ws.mc_node_cw[off..off + num_classes]
                    .copy_from_slice(&ws.est_mc_cw[off..off + num_classes]);
            }
            continue;
        }
        let lc = bn.left_child as usize;
        let rc = bn.right_child as usize;
        let empty_l = ws.est_count[lc] == 0 || ws.est_sum_hess[lc] <= 0.0;
        let empty_r = ws.est_count[rc] == 0 || ws.est_sum_hess[rc] <= 0.0;

        if empty_l && empty_r {
            ws.est_count[u] = 0;
            ws.est_sum_hess[u] = 0.0;
            ws.est_sum_grad[u] = 0.0;
            ws.build_nodes[u].is_leaf = true;
            ws.build_nodes[u].gain = 0.0;
            ws.build_nodes[u].sample_count = 0;
            ws.build_nodes[u].sum_hess = 0.0;
            ws.build_nodes[u].sum_grad = 0.0;
            if is_mc {
                let off = u * num_classes;
                ws.est_mc_cw[off..off + num_classes].fill(0.0);
                ws.mc_node_cw[off..off + num_classes].fill(0.0);
            }
        } else if empty_l ^ empty_r {
            let surv = if empty_l { rc } else { lc };
            ws.build_nodes[u] = ws.build_nodes[surv];
            ws.est_count[u] = ws.est_count[surv];
            ws.est_sum_hess[u] = ws.est_sum_hess[surv];
            ws.est_sum_grad[u] = ws.est_sum_grad[surv];
            if is_mc {
                let u_off = u * num_classes;
                let s_off = surv * num_classes;
                for c in 0..num_classes {
                    let v = ws.est_mc_cw[s_off + c];
                    ws.est_mc_cw[u_off + c] = v;
                    ws.mc_node_cw[u_off + c] = v;
                }
            }
        } else {
            let cnt = ws.est_count[lc] + ws.est_count[rc];
            let sh = ws.est_sum_hess[lc] + ws.est_sum_hess[rc];
            let sg = ws.est_sum_grad[lc] + ws.est_sum_grad[rc];
            ws.est_count[u] = cnt;
            ws.est_sum_hess[u] = sh;
            ws.est_sum_grad[u] = sg;
            ws.build_nodes[u].sample_count = cnt;
            ws.build_nodes[u].sum_hess = sh;
            ws.build_nodes[u].sum_grad = sg;
            if is_mc {
                let u_off = u * num_classes;
                let l_off = lc * num_classes;
                let r_off = rc * num_classes;
                for c in 0..num_classes {
                    let v = ws.est_mc_cw[l_off + c] + ws.est_mc_cw[r_off + c];
                    ws.est_mc_cw[u_off + c] = v;
                    ws.mc_node_cw[u_off + c] = v;
                }
            }
        }
    }

    false
}

fn compile_exact_build_nodes_to_bfs(
    ctx: &ExactSharedContext,
    ws: &mut ExactWorkerWorkspace,
    honest_zero_weight_root: bool,
    packed_mult: bool,
) -> Result<()> {
    let n_trees_f = f64::from(ctx.spec.n_trees);
    let num_classes = ctx.num_classes();
    let is_honest = ctx.spec.honesty.is_some();
    let is_reg = ctx.task == ForestTask::Regression;

    ws.bfs_queue.clear();
    ws.bfs_queue.push(ExactBfsEntry {
        build_id: 0,
        parent_bfs: LEAF_NODE_INDEX,
        depth: 0,
    });

    let mut head = 0usize;
    let mut leaf_id_counter = 0u32;

    while head < ws.bfs_queue.len() {
        let entry = ws.bfs_queue[head];
        let bfs_idx = head as u32;
        head += 1;

        let bn = ws.build_nodes[entry.build_id];
        let depth_u8 = entry.depth.min(u32::from(u8::MAX)) as u8;

        if bn.is_leaf {
            let leaf_id = leaf_id_counter;
            leaf_id_counter += 1;
            if is_honest {
                ws.build_to_bfs_leaf[entry.build_id] = leaf_id;
                ws.build_to_bfs_node[entry.build_id] = bfs_idx;
            } else if ctx.spec.leaf_membership {
                ws.compiled_leaf_ranges.push((bn.range_start, bn.range_len));
            }

            let leaf_val_scaled = match ctx.task {
                ForestTask::Regression => {
                    let delta = if bn.sum_hess > 0.0 {
                        bn.sum_grad / bn.sum_hess
                    } else {
                        0.0
                    };
                    if ctx.spec.oob_score {
                        ws.compiled_leaf_unscaled_deltas.push(delta);
                    }
                    let unscaled = canonicalize_f64(ctx.y_bar_0 + delta);
                    canonicalize_f64(unscaled / n_trees_f)
                }
                ForestTask::BinaryClassification(_) => {
                    let unscaled = if bn.sum_hess > 0.0 {
                        canonicalize_f64((bn.sum_grad / bn.sum_hess).clamp(0.0, 1.0))
                    } else {
                        0.5
                    };
                    if ctx.spec.oob_score {
                        ws.compiled_leaf_unscaled_deltas.push(unscaled);
                    }
                    canonicalize_f64(unscaled / n_trees_f)
                }
                ForestTask::MulticlassClassification { .. } => {
                    let off = entry.build_id * num_classes;
                    let cw = &ws.mc_node_cw[off..off + num_classes];
                    let inv_w = if bn.sum_hess > 0.0 {
                        1.0 / bn.sum_hess
                    } else {
                        0.0
                    };
                    let uniform = 1.0 / (num_classes as f64);
                    for &w_c in cw {
                        let p_c = if inv_w > 0.0 {
                            canonicalize_f64((w_c * inv_w).clamp(0.0, 1.0))
                        } else {
                            uniform
                        };
                        let scaled = canonicalize_f64(p_c / n_trees_f);
                        ws.compiled_leaf_probs_scaled.push(scaled);
                        ws.compiled_node_base_probs_scaled.push(scaled);
                        if ctx.spec.oob_score {
                            ws.compiled_leaf_probs_unscaled.push(p_c);
                        }
                    }
                    ws.compiled_leaf_probs_scaled[ws.compiled_leaf_probs_scaled.len() - num_classes]
                }
            };

            let imp = match ctx.task {
                ForestTask::Regression => 0.0,
                ForestTask::BinaryClassification(c) => {
                    binary_node_impurity(c, bn.sum_grad, bn.sum_hess)
                }
                ForestTask::MulticlassClassification { criterion, .. } => {
                    let off = entry.build_id * num_classes;
                    multiclass_node_impurity(
                        criterion,
                        &ws.mc_node_cw[off..off + num_classes],
                        bn.sum_hess,
                    )
                }
            };
            ws.compiled_impurities.push(imp);

            if is_reg {
                let idx_u = bfs_idx as usize;
                ws.bfs_w[idx_u] = bn.sum_hess;
                ws.bfs_delta[idx_u] = if bn.sum_hess > 0.0 {
                    bn.sum_grad / bn.sum_hess
                } else {
                    0.0
                };
                ws.bfs_sse[idx_u] = 0.0;
                if !is_honest && bn.sum_hess > 0.0 {
                    let delta = ws.bfs_delta[idx_u];
                    let mut sse = 0.0_f64;
                    if packed_mult {
                        for &entry in &ws.active_rows[bn.range_start..bn.range_start + bn.range_len]
                        {
                            let r = (entry >> 8) as usize;
                            let mult = entry & 0xff;
                            let w = ctx.weights_f64.as_deref().map_or(1.0_f64, |ws| ws[r]);
                            if w > 0.0 {
                                let d = (ctx.targets_f64[r] - ctx.y_bar_0) - delta;
                                let term = w * d * d;
                                for _ in 0..mult {
                                    sse += term;
                                }
                            }
                        }
                    } else {
                        for &rid in &ws.active_rows[bn.range_start..bn.range_start + bn.range_len] {
                            let r = rid as usize;
                            let w = ctx.weights_f64.as_deref().map_or(1.0_f64, |ws| ws[r]);
                            if w > 0.0 {
                                let d = (ctx.targets_f64[r] - ctx.y_bar_0) - delta;
                                sse += w * d * d;
                            }
                        }
                    }
                    ws.bfs_sse[idx_u] = sse;
                }
            }

            ws.compiled_nodes
                .push(TreeNode::leaf(leaf_val_scaled, leaf_id, depth_u8));
            ws.compiled_stats.push(TreeNodeStat {
                sum_hess: bn.sum_hess,
                base_value: leaf_val_scaled,
                split_gain: 0.0,
                sample_count: bn.sample_count,
                parent: entry.parent_bfs,
            });
        } else {
            let lc_bfs = ws.bfs_queue.len() as u32;
            ws.bfs_queue.push(ExactBfsEntry {
                build_id: bn.left_child as usize,
                parent_bfs: bfs_idx,
                depth: entry.depth + 1,
            });
            let rc_bfs = ws.bfs_queue.len() as u32;
            ws.bfs_queue.push(ExactBfsEntry {
                build_id: bn.right_child as usize,
                parent_bfs: bfs_idx,
                depth: entry.depth + 1,
            });

            ws.compiled_tree_mdi[bn.feature as usize] += bn.gain;

            let base_val_scaled = match ctx.task {
                ForestTask::Regression => {
                    let unscaled = if bn.sum_hess > 0.0 {
                        canonicalize_f64(ctx.y_bar_0 + bn.sum_grad / bn.sum_hess)
                    } else {
                        ctx.y_bar_0
                    };
                    canonicalize_f64(unscaled / n_trees_f)
                }
                ForestTask::BinaryClassification(_) => {
                    let unscaled = if bn.sum_hess > 0.0 {
                        canonicalize_f64((bn.sum_grad / bn.sum_hess).clamp(0.0, 1.0))
                    } else {
                        0.5
                    };
                    canonicalize_f64(unscaled / n_trees_f)
                }
                ForestTask::MulticlassClassification { .. } => {
                    let off = entry.build_id * num_classes;
                    let cw = &ws.mc_node_cw[off..off + num_classes];
                    let inv_w = if bn.sum_hess > 0.0 {
                        1.0 / bn.sum_hess
                    } else {
                        0.0
                    };
                    let uniform = 1.0 / (num_classes as f64);
                    for &w_c in cw {
                        let p_c = if inv_w > 0.0 {
                            canonicalize_f64((w_c * inv_w).clamp(0.0, 1.0))
                        } else {
                            uniform
                        };
                        ws.compiled_node_base_probs_scaled
                            .push(canonicalize_f64(p_c / n_trees_f));
                    }
                    ws.compiled_node_base_probs_scaled
                        [ws.compiled_node_base_probs_scaled.len() - num_classes]
                }
            };

            let imp = match ctx.task {
                ForestTask::Regression => 0.0,
                ForestTask::BinaryClassification(c) => {
                    binary_node_impurity(c, bn.sum_grad, bn.sum_hess)
                }
                ForestTask::MulticlassClassification { criterion, .. } => {
                    let off = entry.build_id * num_classes;
                    multiclass_node_impurity(
                        criterion,
                        &ws.mc_node_cw[off..off + num_classes],
                        bn.sum_hess,
                    )
                }
            };
            ws.compiled_impurities.push(imp);

            if is_reg {
                let idx_u = bfs_idx as usize;
                ws.bfs_w[idx_u] = bn.sum_hess;
                ws.bfs_delta[idx_u] = if bn.sum_hess > 0.0 {
                    bn.sum_grad / bn.sum_hess
                } else {
                    0.0
                };
                ws.bfs_sse[idx_u] = 0.0;
            }

            if bn.is_categorical {
                let b_start = bn.cat_bitset_offset as usize;
                let b_words = usize::from(bn.cat_bitset_words);
                let (raw_off, raw_words) = encode_exact_cat_bitset(
                    &ws.build_cat_bitsets[b_start..b_start + b_words],
                    b_words,
                    bn.default_left,
                    &mut ws.compiled_cat_bitsets,
                )?;
                ws.compiled_nodes.push(TreeNode::categorical_split(
                    bn.feature,
                    raw_off,
                    raw_words,
                    lc_bfs,
                    rc_bfs,
                    bn.default_left,
                    depth_u8,
                ));
            } else {
                ws.compiled_nodes.push(TreeNode::numerical_split(
                    bn.feature,
                    bn.threshold,
                    lc_bfs,
                    rc_bfs,
                    bn.default_left,
                    depth_u8,
                ));
            }
            ws.compiled_stats.push(TreeNodeStat {
                sum_hess: bn.sum_hess,
                base_value: base_val_scaled,
                split_gain: bn.gain,
                sample_count: bn.sample_count,
                parent: entry.parent_bfs,
            });
        }
    }

    if is_honest && (is_reg || ctx.spec.leaf_membership) {
        let n_est = ws.actual_est_len;
        if honest_zero_weight_root {
            ws.est_leaf_ids[..n_est].fill(0);
        } else {
            for j in 0..n_est {
                let rid = ws.est_indices[j] as usize;
                let u = route_row_down_exact_build_nodes(
                    &ctx.dataset,
                    &ws.build_nodes,
                    &ws.build_cat_bitsets,
                    rid,
                );
                ws.est_leaf_ids[j] = ws.build_to_bfs_leaf[u];
                if is_reg {
                    let w = ctx.weights_f64.as_deref().map_or(1.0_f64, |ws| ws[rid]);
                    if w > 0.0 {
                        let bfs_idx = ws.build_to_bfs_node[u] as usize;
                        let d = (ctx.targets_f64[rid] - ctx.y_bar_0) - ws.bfs_delta[bfs_idx];
                        ws.bfs_sse[bfs_idx] += w * d * d;
                    }
                }
            }
        }
    }

    if is_reg {
        let n_nodes = ws.compiled_nodes.len();
        for idx in (0..n_nodes).rev() {
            let node = &ws.compiled_nodes[idx];
            if !node.is_leaf() {
                let lc = node.left_child as usize;
                let rc = node.right_child() as usize;
                let wl = ws.bfs_w[lc];
                let wr = ws.bfs_w[rc];
                let wp = ws.bfs_w[idx];
                let between = if wl > 0.0 && wr > 0.0 && wp > 0.0 {
                    let diff = ws.bfs_delta[lc] - ws.bfs_delta[rc];
                    ((wl * wr) / wp) * (diff * diff)
                } else {
                    0.0
                };
                ws.bfs_sse[idx] = ws.bfs_sse[lc] + ws.bfs_sse[rc] + between;
            }
            ws.compiled_impurities[idx] = if ws.bfs_w[idx] > 0.0 {
                canonicalize_f64((ws.bfs_sse[idx] / ws.bfs_w[idx]).max(0.0))
            } else {
                0.0
            };
        }
    }

    ws.compiled_num_leaves = leaf_id_counter;
    Ok(())
}

struct ExactBuiltSlot {
    flat_trees: Vec<FlatTree>,
    tree_mdi: Vec<f64>,
    node_impurities: Vec<f64>,
    leaf_probs_scaled: Vec<f64>,
    leaf_probs_unscaled: Vec<f64>,
    leaf_unscaled_deltas: Vec<f64>,
    in_bag_bits: Vec<u64>,
    leaf_membership: Option<TreeLeafMembership>,
}

fn materialize_exact_slot(
    ctx: &ExactSharedContext,
    ws: &ExactWorkerWorkspace,
) -> Result<ExactBuiltSlot> {
    let flat_trees = ws.materialize_flat_trees(ctx.dataset.n_cols, ctx.num_classes())?;
    let leaf_membership = if ctx.spec.leaf_membership {
        if ctx.spec.honesty.is_some() {
            Some(TreeLeafMembership::from_leaf_draws(
                ws.compiled_num_leaves as usize,
                &ws.est_indices[..ws.actual_est_len],
                &ws.est_leaf_ids[..ws.actual_est_len],
                ctx.weights_f64.as_deref(),
            ))
        } else {
            Some(TreeLeafMembership::from_contiguous_leaf_ranges(
                &ws.compiled_leaf_ranges,
                &ws.active_rows,
                ctx.weights_f64.as_deref(),
            ))
        }
    } else {
        None
    };
    Ok(ExactBuiltSlot {
        flat_trees,
        tree_mdi: ws.compiled_tree_mdi.clone(),
        node_impurities: ws.compiled_impurities.clone(),
        leaf_probs_scaled: ws.compiled_leaf_probs_scaled.clone(),
        leaf_probs_unscaled: ws.compiled_leaf_probs_unscaled.clone(),
        leaf_unscaled_deltas: ws.compiled_leaf_unscaled_deltas.clone(),
        in_bag_bits: if ctx.spec.oob_score {
            ws.in_bag_tmp.clone()
        } else {
            Vec::new()
        },
        leaf_membership,
    })
}

/// Evaluates a training row `row` down an exact `FlatTree` using `ExactDataset` to its `leaf_id`.
#[inline]
fn eval_exact_tree_leaf_id_f32_num(
    col_keys: &[u32],
    n_rows: usize,
    nodes: &[TreeNode],
    row: usize,
) -> usize {
    let mut idx = 0usize;
    loop {
        let node = &nodes[idx];
        if node.is_leaf() {
            return node.leaf_id() as usize;
        }
        let k = col_keys[(node.feature as usize) * n_rows + row];
        let goes_left = if k == F32_ORDER_KEY_NAN {
            node.default_left()
        } else {
            f64::from(order_key_to_f32(k)) <= node.threshold()
        };
        idx = if goes_left {
            node.left_child as usize
        } else {
            node.right_child() as usize
        };
    }
}

fn eval_exact_tree_leaf_id(dataset: &ExactDataset, tree: &FlatTree, row: usize) -> usize {
    let nodes = tree.nodes();
    let cat_bitsets = tree.cat_bitsets();
    let mut idx = 0usize;
    loop {
        let node = &nodes[idx];
        if node.is_leaf() {
            return node.leaf_id() as usize;
        }
        let f = node.feature as usize;
        let goes_left = if node.is_categorical() {
            let code = dataset.cat_codes[f].as_deref().map_or(u32::MAX, |c| c[row]);
            if code == u32::MAX {
                node.default_left()
            } else {
                let start = node.cat_bitset_offset as usize;
                let words = usize::from(node.cat_bitset_words);
                let word_idx = (code >> 6) as usize;
                if word_idx >= words {
                    node.default_left()
                } else {
                    bitset_contains(&cat_bitsets[start..start + words], code as usize)
                }
            }
        } else {
            let v = dataset.value_f64(f, row);
            if v.is_nan() {
                node.default_left()
            } else {
                v <= node.threshold()
            }
        };
        idx = if goes_left {
            node.left_child as usize
        } else {
            node.right_child() as usize
        };
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_exact_oob_parallel(
    dataset: &ExactDataset,
    ensemble: &TreeEnsemble,
    trees_stride: usize,
    n_trees: usize,
    oob_leaf_values: &[f64],
    oob_tree_offsets: &[usize],
    in_bag_bits: &[u64],
    words_per_tree: usize,
    task: ForestTask,
    y_bar_0: f64,
    targets_f64: &[f64],
    labels: Option<&[u16]>,
    sample_weight_f64: Option<&[f64]>,
    pool: &ThreadPool,
) -> Result<(f64, Vec<f64>)> {
    let n_rows = dataset.n_rows;
    let out_cols = match task {
        ForestTask::Regression => 1,
        ForestTask::BinaryClassification(_) => 2,
        ForestTask::MulticlassClassification { num_classes, .. } => num_classes,
    };

    let mut oob_out = vec![f64::NAN; n_rows * out_cols];
    let mut has_oob_row = vec![0u8; n_rows];
    let trees = ensemble
        .flat_trees()
        .ok_or_else(|| ArborError::InvalidData {
            context: "compute_exact_oob_predictions",
            reason: "exact forest OOB requires a FlatTree ensemble".to_string(),
        })?;

    let f32_keys_opt = match &dataset.storage {
        ExactColStorage::F32(keys) => Some(keys.as_slice()),
        ExactColStorage::F64(_) => None,
    };

    // 64-row word-aligned tree-major OOB evaluator: keeps each tree hot across ~32 OOB rows
    // and keeps column-major feature slices inside 4 L1d cache lines while preserving strict
    // ascending `t = 0..n_trees` summation order (`0`-ULP bit-identical to row-major).
    let eval_word_block = |word_start: usize,
                           word_end: usize,
                           my_out: &mut [f64],
                           my_flags: &mut [u8]|
     -> Result<()> {
        let base_row = word_start * 64;
        for word_idx in word_start..word_end {
            let r0 = word_idx * 64;
            let len = (n_rows - r0).min(64);
            let valid_mask = if len == 64 {
                u64::MAX
            } else {
                (1u64 << len) - 1
            };
            let local_base = r0 - base_row;

            match task {
                ForestTask::Regression => {
                    let mut sums = [0.0_f64; 64];
                    let mut cnts = [0u32; 64];
                    for t in 0..n_trees {
                        let mut oob_bits =
                            (!in_bag_bits[t * words_per_tree + word_idx]) & valid_mask;
                        if oob_bits == 0 {
                            continue;
                        }
                        let tree = &trees[t * trees_stride];
                        let t_off = oob_tree_offsets[t];
                        if let Some(col_keys) = f32_keys_opt
                            && tree.cat_bitsets().is_empty()
                        {
                            let nodes = tree.nodes();
                            while oob_bits != 0 {
                                let tz = oob_bits.trailing_zeros() as usize;
                                oob_bits &= oob_bits - 1;
                                let lid = eval_exact_tree_leaf_id_f32_num(
                                    col_keys,
                                    n_rows,
                                    nodes,
                                    r0 + tz,
                                );
                                sums[tz] += oob_leaf_values[t_off + lid];
                                cnts[tz] += 1;
                            }
                        } else {
                            while oob_bits != 0 {
                                let tz = oob_bits.trailing_zeros() as usize;
                                oob_bits &= oob_bits - 1;
                                let lid = eval_exact_tree_leaf_id(dataset, tree, r0 + tz);
                                sums[tz] += oob_leaf_values[t_off + lid];
                                cnts[tz] += 1;
                            }
                        }
                    }
                    for tz in 0..len {
                        let cnt = cnts[tz];
                        let pos = local_base + tz;
                        if cnt > 0 {
                            my_out[pos] = if cnt == 1 {
                                sums[tz]
                            } else {
                                sums[tz] / f64::from(cnt)
                            };
                            my_flags[pos] = 1;
                        } else {
                            my_out[pos] = f64::NAN;
                            my_flags[pos] = 0;
                        }
                    }
                }
                ForestTask::BinaryClassification(_) => {
                    let mut sums = [0.0_f64; 64];
                    let mut cnts = [0u32; 64];
                    for t in 0..n_trees {
                        let mut oob_bits =
                            (!in_bag_bits[t * words_per_tree + word_idx]) & valid_mask;
                        if oob_bits == 0 {
                            continue;
                        }
                        let tree = &trees[t * trees_stride];
                        let t_off = oob_tree_offsets[t];
                        if let Some(col_keys) = f32_keys_opt
                            && tree.cat_bitsets().is_empty()
                        {
                            let nodes = tree.nodes();
                            while oob_bits != 0 {
                                let tz = oob_bits.trailing_zeros() as usize;
                                oob_bits &= oob_bits - 1;
                                let lid = eval_exact_tree_leaf_id_f32_num(
                                    col_keys,
                                    n_rows,
                                    nodes,
                                    r0 + tz,
                                );
                                sums[tz] += oob_leaf_values[t_off + lid];
                                cnts[tz] += 1;
                            }
                        } else {
                            while oob_bits != 0 {
                                let tz = oob_bits.trailing_zeros() as usize;
                                oob_bits &= oob_bits - 1;
                                let lid = eval_exact_tree_leaf_id(dataset, tree, r0 + tz);
                                sums[tz] += oob_leaf_values[t_off + lid];
                                cnts[tz] += 1;
                            }
                        }
                    }
                    for tz in 0..len {
                        let cnt = cnts[tz];
                        let pos = local_base + tz;
                        let row_out = &mut my_out[pos * 2..(pos + 1) * 2];
                        if cnt > 0 {
                            let p1 = if cnt == 1 {
                                sums[tz]
                            } else {
                                sums[tz] / f64::from(cnt)
                            };
                            row_out[0] = (1.0 - p1).max(0.0);
                            row_out[1] = p1;
                            my_flags[pos] = 1;
                        } else {
                            row_out.fill(f64::NAN);
                            my_flags[pos] = 0;
                        }
                    }
                }
                ForestTask::MulticlassClassification { num_classes, .. } => {
                    let block_out =
                        &mut my_out[local_base * num_classes..(local_base + len) * num_classes];
                    block_out.fill(0.0);
                    let mut cnts = [0u32; 64];
                    for t in 0..n_trees {
                        let mut oob_bits =
                            (!in_bag_bits[t * words_per_tree + word_idx]) & valid_mask;
                        if oob_bits == 0 {
                            continue;
                        }
                        let tree = &trees[t * trees_stride];
                        let t_off = oob_tree_offsets[t];
                        if let Some(col_keys) = f32_keys_opt
                            && tree.cat_bitsets().is_empty()
                        {
                            let nodes = tree.nodes();
                            while oob_bits != 0 {
                                let tz = oob_bits.trailing_zeros() as usize;
                                oob_bits &= oob_bits - 1;
                                let lid = eval_exact_tree_leaf_id_f32_num(
                                    col_keys,
                                    n_rows,
                                    nodes,
                                    r0 + tz,
                                );
                                let base = t_off + lid * num_classes;
                                let probs = &oob_leaf_values[base..base + num_classes];
                                let row_out =
                                    &mut block_out[tz * num_classes..(tz + 1) * num_classes];
                                crate::builder::add_probs_in_place(row_out, probs);
                                cnts[tz] += 1;
                            }
                        } else {
                            while oob_bits != 0 {
                                let tz = oob_bits.trailing_zeros() as usize;
                                oob_bits &= oob_bits - 1;
                                let lid = eval_exact_tree_leaf_id(dataset, tree, r0 + tz);
                                let base = t_off + lid * num_classes;
                                let probs = &oob_leaf_values[base..base + num_classes];
                                let row_out =
                                    &mut block_out[tz * num_classes..(tz + 1) * num_classes];
                                crate::builder::add_probs_in_place(row_out, probs);
                                cnts[tz] += 1;
                            }
                        }
                    }
                    for tz in 0..len {
                        let cnt = cnts[tz];
                        let pos = local_base + tz;
                        let row_out = &mut block_out[tz * num_classes..(tz + 1) * num_classes];
                        if cnt > 0 {
                            if cnt > 1 {
                                scal(1.0 / f64::from(cnt), row_out);
                            }
                            my_flags[pos] = 1;
                        } else {
                            row_out.fill(f64::NAN);
                            my_flags[pos] = 0;
                        }
                    }
                }
            }
        }
        Ok(())
    };

    let active_threads = pool.num_threads().min(words_per_tree.max(1));
    if active_threads <= 1 {
        eval_word_block(0, words_per_tree, &mut oob_out, &mut has_oob_row)?;
    } else {
        let target_tasks = active_threads.saturating_mul(4);
        let words_per_task = (words_per_tree / target_tasks).clamp(1, 8);
        let n_tasks = words_per_tree.div_ceil(words_per_task);
        type OobSlot<'s> = Mutex<Option<(usize, usize, &'s mut [f64], &'s mut [u8])>>;
        let mut tasks: Vec<OobSlot<'_>> = Vec::with_capacity(n_tasks);
        let mut rest_out = oob_out.as_mut_slice();
        let mut rest_flags = has_oob_row.as_mut_slice();
        let mut w_cursor = 0usize;
        while w_cursor < words_per_tree {
            let w_end = (w_cursor + words_per_task).min(words_per_tree);
            let r0 = w_cursor * 64;
            let r1 = (w_end * 64).min(n_rows);
            let chunk_rows = r1 - r0;
            let (my_out, tail_out) = rest_out.split_at_mut(chunk_rows * out_cols);
            let (my_flags, tail_flags) = rest_flags.split_at_mut(chunk_rows);
            rest_out = tail_out;
            rest_flags = tail_flags;
            tasks.push(Mutex::new(Some((w_cursor, w_end, my_out, my_flags))));
            w_cursor = w_end;
        }
        let err_slot: Mutex<Option<ArborError>> = Mutex::new(None);
        let next_task = AtomicUsize::new(0);
        pool.broadcast_up_to(active_threads.min(n_tasks), |_tid, _| {
            loop {
                let idx = next_task.fetch_add(1, AtomicOrdering::Relaxed);
                if idx >= tasks.len() {
                    break;
                }
                let taken = tasks[idx]
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .take();
                if let Some((w0, w1, my_out, my_flags)) = taken
                    && let Err(e) = eval_word_block(w0, w1, my_out, my_flags)
                {
                    let mut eg = err_slot
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if eg.is_none() {
                        *eg = Some(e);
                    }
                    return;
                }
            }
        });
        if let Some(err) = err_slot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
        {
            return Err(err);
        }
    }

    let oob_row_count: usize = has_oob_row.iter().map(|&f| usize::from(f)).sum();
    if oob_row_count == 0 {
        return Ok((f64::NAN, oob_out));
    }

    let score = match task {
        ForestTask::Regression => {
            let r2 = compute_oob_regression_r2(
                targets_f64,
                y_bar_0,
                &oob_out,
                &has_oob_row,
                sample_weight_f64,
            );
            for (pred, &flag) in oob_out.iter_mut().zip(has_oob_row.iter()) {
                if flag != 0 {
                    *pred = canonicalize_f64(y_bar_0 + *pred);
                }
            }
            r2
        }
        ForestTask::BinaryClassification(_) | ForestTask::MulticlassClassification { .. } => {
            let Some(lbls) = labels else {
                return Err(ArborError::InvalidData {
                    context: "oob_score",
                    reason: "missing classification labels".to_string(),
                });
            };
            let mut total_w = 0.0_f64;
            let mut correct_w = 0.0_f64;
            for r in 0..n_rows {
                if has_oob_row[r] != 0 {
                    let w = sample_weight_f64.map_or(1.0_f64, |ws| ws[r]);
                    let probs = &oob_out[r * out_cols..(r + 1) * out_cols];
                    if argmax_class(probs) == u32::from(lbls[r]) {
                        correct_w += w;
                    }
                    total_w += w;
                }
            }
            if total_w > 0.0 {
                correct_w / total_w
            } else {
                f64::NAN
            }
        }
    };

    Ok((score, oob_out))
}

#[allow(clippy::too_many_arguments)]
fn build_exact_shared_context(
    view: RowBlockView<'_>,
    feature_kinds: Option<&[FeatureKind]>,
    targets: FloatSlice<'_>,
    sample_weight: Option<FloatSlice<'_>>,
    sampling_strategy: Option<&SamplingStrategy>,
    task_kind: ForestTaskInit,
    spec: ForestTrainSpec,
    pool: &ThreadPool,
) -> Result<ExactSharedContext> {
    let n_cols_view = view.n_cols();
    let mtry = if n_cols_view > 0 {
        spec.max_features.resolve(n_cols_view)?
    } else {
        0
    };
    // Skip full-matrix upfront presort for ExtraTrees (which never sorts continuous features!)
    // and when `mtry < p / 2` (e.g. `MaxFeatures::Sqrt`, where L1d/L2 per-node radix sort avoids
    // full-column scans and unpredictable skip-branch mispredictions on subsampled/bootstrapped nodes).
    let is_extra_random = matches!(spec.cut_selection, CutSelection::ExtraRandom { .. });
    let enable_presort = !is_extra_random && mtry.saturating_mul(2) >= n_cols_view;
    let dataset = ExactDataset::from_block(
        view,
        feature_kinds,
        enable_presort,
        pool,
        "fit_forest_exact",
    )?;
    let n_rows = dataset.n_rows;

    let (task, y_bar_0, targets_f64, scalar_g, weights_f64, labels) = match task_kind {
        ForestTaskInit::Regression => {
            // Exact mode always stores/accumulates targets and weights in native `f64`.
            let prep = prepare_regression_targets(
                targets,
                sample_weight,
                n_rows,
                GradHessPrecision::F64,
                spec.determinism.deterministic_row_block_size,
                pool,
            )?;
            let mut sg = Vec::with_capacity(n_rows);
            match prep.weights_f64.as_deref() {
                Some(ws) => {
                    for (&y, &w) in prep.targets_f64.iter().zip(ws.iter()) {
                        sg.push(w * (y - prep.y_bar_0));
                    }
                }
                None => {
                    for &y in &prep.targets_f64 {
                        sg.push(y - prep.y_bar_0);
                    }
                }
            }
            (
                ForestTask::Regression,
                prep.y_bar_0,
                prep.targets_f64,
                sg,
                prep.weights_f64,
                None,
            )
        }
        ForestTaskInit::Classification(criterion) => {
            let prep = prepare_classification_targets(
                targets,
                sample_weight,
                n_rows,
                GradHessPrecision::F64,
                spec.soft_binary_targets,
            )?;
            let t = if prep.num_classes == 2 {
                ForestTask::BinaryClassification(criterion)
            } else {
                ForestTask::MulticlassClassification {
                    criterion,
                    num_classes: prep.num_classes,
                }
            };
            let sg = if prep.num_classes == 2 {
                let mut v = Vec::with_capacity(n_rows);
                match prep.weights_f64.as_deref() {
                    Some(ws) => {
                        for (&y, &w) in prep.targets_f64.iter().zip(ws.iter()) {
                            v.push(w * y);
                        }
                    }
                    None => {
                        v.extend_from_slice(&prep.targets_f64);
                    }
                }
                v
            } else {
                Vec::new()
            };
            (
                t,
                0.0,
                prep.targets_f64,
                sg,
                prep.weights_f64,
                Some(prep.labels),
            )
        }
    };

    let sampling = PreparedSamplingContext::try_new(
        n_rows,
        spec.n_trees,
        spec.bootstrap,
        spec.max_samples,
        spec.honesty,
        sampling_strategy,
        spec.paired_group_size,
        spec.determinism.seed,
    )?;

    let (n_draw, n_struct, n_est, p_1, p_2) = if sampling.is_default_uniform_unpaired() {
        let nd = match spec.max_samples {
            Some(ms) => ms.resolve(n_rows, false)?,
            None => n_rows,
        };
        let (ns, ne, p1, p2) = resolve_honest_sizes(n_rows, nd, spec.bootstrap, spec.honesty)?;
        (nd, ns, ne, p1, p2)
    } else {
        (
            sampling
                .max_struct_len()
                .saturating_add(sampling.max_est_len()),
            sampling.max_struct_len(),
            sampling.max_est_len(),
            0,
            0,
        )
    };

    let depth_cap = 1usize
        .checked_shl(spec.max_depth.min(62))
        .unwrap_or(usize::MAX);
    let sample_cap = (n_struct / (spec.min_samples_leaf as usize).max(1)).max(1);
    let max_leaves = sample_cap.min(depth_cap).max(1);
    let max_nodes = max_leaves.saturating_mul(2).saturating_sub(1).max(1);
    let max_internal = max_leaves.saturating_sub(1);
    let cat_words_cap = if dataset.max_cat_cardinality > 0 {
        let words = dataset.max_cat_cardinality.div_ceil(64).max(1);
        max_internal.saturating_mul(words).min(524_288)
    } else {
        0
    };

    let use_unit_xlnx = weights_f64.is_none()
        && !spec.soft_binary_targets
        && n_struct <= MAX_EXACT_INT_XLNX_LEN
        && matches!(
            task,
            ForestTask::BinaryClassification(
                ClassificationCriterion::Entropy | ClassificationCriterion::EntropyLn
            ) | ForestTask::MulticlassClassification {
                criterion: ClassificationCriterion::Entropy | ClassificationCriterion::EntropyLn,
                ..
            }
        );
    let unit_xlnx = if use_unit_xlnx {
        build_unit_xlnx_table(n_struct)
    } else {
        Vec::new()
    };

    Ok(ExactSharedContext {
        dataset,
        task,
        spec,
        mtry,
        n_draw,
        n_struct,
        n_est,
        p_1,
        p_2,
        sampling,
        y_bar_0,
        targets_f64,
        scalar_g,
        weights_f64,
        labels,
        unit_xlnx,
        max_leaves,
        max_nodes,
        cat_words_cap,
    })
}

/// Core entry point for CART and Random Forest fitting under [`SplitStrategy::Exact`](crate::SplitStrategy::Exact).
#[allow(clippy::too_many_arguments)]
pub(crate) fn fit_forest_exact(
    view: RowBlockView<'_>,
    feature_kinds: Option<&[FeatureKind]>,
    targets: FloatSlice<'_>,
    sample_weight: Option<FloatSlice<'_>>,
    sampling_strategy: Option<&SamplingStrategy>,
    task_kind: ForestTaskInit,
    spec: ForestTrainSpec,
    pool: &ThreadPool,
) -> Result<ForestFitOutput> {
    let ctx = build_exact_shared_context(
        view,
        feature_kinds,
        targets,
        sample_weight,
        sampling_strategy,
        task_kind,
        spec,
        pool,
    )?;
    let n_rows = ctx.dataset.n_rows;
    let n_features = ctx.dataset.n_cols;
    let n_trees = spec.n_trees as usize;
    let num_classes = ctx.num_classes();
    let master_rng = Xoshiro256PlusPlus::from_seed(spec.determinism.seed);

    let mut built_slots: Vec<Option<ExactBuiltSlot>> = if n_trees == 1 {
        let mut ws = ExactWorkerWorkspace::new(&ctx);
        let max_cart_t = max_exact_cart_threads(&ctx, pool.num_threads());
        let mut par_scratch = if max_cart_t > 1 {
            Some(PerThreadScratch::try_new_with(pool.num_threads(), |tid| {
                if tid < max_cart_t {
                    Some(ExactFeatureScratch::new(
                        ctx.n_struct,
                        ctx.dataset.max_cat_cardinality,
                        num_classes,
                        ctx.dataset.is_f32(),
                    ))
                } else {
                    None
                }
            })?)
        } else {
            None
        };
        build_exact_tree_into_ws(&ctx, 0, &master_rng, &mut ws, par_scratch.as_mut(), pool)?;
        vec![Some(materialize_exact_slot(&ctx, &ws)?)]
    } else {
        let max_worker_t = pool.num_threads().min(n_trees);
        let mut workers = PerThreadScratch::try_new_with(pool.num_threads(), |tid| {
            if tid < max_worker_t {
                Some(ExactWorkerWorkspace::new(&ctx))
            } else {
                None
            }
        })?;
        let serial_pool = ThreadPool::new(1)?;
        let result_slots: Vec<Mutex<Option<ExactBuiltSlot>>> =
            (0..n_trees).map(|_| Mutex::new(None)).collect();
        let min_failed = AtomicUsize::new(usize::MAX);
        let err_slots: Vec<Mutex<Option<ArborError>>> =
            (0..n_trees).map(|_| Mutex::new(None)).collect();

        workers.for_each_dynamic(pool, n_trees, 1, |_tid, ws_opt, tree_range| {
            let Some(ws) = ws_opt.as_mut() else {
                return;
            };
            for t in tree_range {
                if t >= min_failed.load(AtomicOrdering::Acquire) {
                    return;
                }
                match build_exact_tree_into_ws(&ctx, t, &master_rng, ws, None, &serial_pool)
                    .and_then(|()| materialize_exact_slot(&ctx, ws))
                {
                    Ok(slot) => {
                        *result_slots[t]
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(slot);
                    }
                    Err(e) => {
                        min_failed.fetch_min(t, AtomicOrdering::AcqRel);
                        *err_slots[t]
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(e);
                        return;
                    }
                }
            }
        })?;

        let fail_idx = min_failed.load(AtomicOrdering::Acquire);
        if fail_idx < n_trees
            && let Some(err) = err_slots[fail_idx]
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take()
        {
            return Err(err);
        }

        let mut slots = Vec::with_capacity(n_trees);
        for cell in result_slots {
            slots.push(
                cell.into_inner()
                    .unwrap_or_else(std::sync::PoisonError::into_inner),
            );
        }
        slots
    };

    let trees_stride = if num_classes >= 3 { num_classes } else { 1 };
    let mut flat_trees = Vec::with_capacity(n_trees * trees_stride);
    let words_per_tree = n_rows.div_ceil(64);
    let mut in_bag_bits = if spec.oob_score {
        Vec::with_capacity(n_trees * words_per_tree)
    } else {
        Vec::new()
    };
    let mut tree_leaf_probs = Vec::new();
    let mut tree_leaf_prob_offsets = if num_classes >= 3 {
        Vec::with_capacity(n_trees)
    } else {
        Vec::new()
    };
    let mut oob_leaf_values = Vec::new();
    let mut oob_tree_offsets = if spec.oob_score {
        Vec::with_capacity(n_trees)
    } else {
        Vec::new()
    };
    let mut node_impurities = Vec::new();
    let mut tree_node_offsets = Vec::with_capacity(n_trees + 1);
    tree_node_offsets.push(0usize);
    let mut tree_memberships = if spec.leaf_membership {
        Vec::with_capacity(n_trees)
    } else {
        Vec::new()
    };

    let mut mdi = vec![0.0_f64; n_features];
    let mut non_stump_trees = 0usize;

    for (t, opt_slot) in built_slots.iter_mut().enumerate() {
        let Some(slot) = opt_slot.take() else {
            return Err(ArborError::InvalidData {
                context: "fit_forest_exact",
                reason: format!("missing built exact tree slot {t}"),
            });
        };
        flat_trees.extend(slot.flat_trees);
        node_impurities.extend_from_slice(&slot.node_impurities);
        tree_node_offsets.push(node_impurities.len());
        if spec.leaf_membership
            && let Some(tm) = slot.leaf_membership
        {
            tree_memberships.push(tm);
        }
        if spec.oob_score {
            in_bag_bits.extend_from_slice(&slot.in_bag_bits);
            oob_tree_offsets.push(oob_leaf_values.len());
            if num_classes >= 3 {
                oob_leaf_values.extend_from_slice(&slot.leaf_probs_unscaled);
            } else {
                oob_leaf_values.extend_from_slice(&slot.leaf_unscaled_deltas);
            }
        }
        if num_classes >= 3 {
            tree_leaf_prob_offsets.push(tree_leaf_probs.len());
            tree_leaf_probs.extend_from_slice(&slot.leaf_probs_scaled);
        }
        let tree_sum = neumaier_sum(&slot.tree_mdi)?;
        if tree_sum > 0.0 {
            non_stump_trees += 1;
            let inv_tree_sum = 1.0 / tree_sum;
            if inv_tree_sum.is_finite() {
                axpy(inv_tree_sum, &slot.tree_mdi, &mut mdi)?;
            } else {
                for (dst, &val) in mdi.iter_mut().zip(slot.tree_mdi.iter()) {
                    *dst += val / tree_sum;
                }
            }
        }
    }

    if non_stump_trees > 0 {
        let total = neumaier_sum(&mdi)?;
        if total > 0.0 {
            let inv_total = 1.0 / total;
            if inv_total.is_finite() {
                scal(inv_total, &mut mdi);
            } else {
                for dst in &mut mdi {
                    *dst /= total;
                }
            }
        }
    }

    let num_outputs = if num_classes >= 3 { num_classes } else { 1 };
    let ensemble = TreeEnsemble::try_new(
        n_features,
        vec![0.0_f64; num_outputs],
        PostTransform::Identity,
        flat_trees,
    )?;

    let (oob_score, oob_predictions) = if spec.oob_score {
        let (score, preds) = compute_exact_oob_parallel(
            &ctx.dataset,
            &ensemble,
            trees_stride,
            n_trees,
            &oob_leaf_values,
            &oob_tree_offsets,
            &in_bag_bits,
            words_per_tree,
            ctx.task,
            ctx.y_bar_0,
            &ctx.targets_f64,
            ctx.labels.as_deref(),
            ctx.weights_f64.as_deref(),
            pool,
        )?;
        (Some(score), Some(preds))
    } else {
        (None, None)
    };

    let leaf_membership = if spec.leaf_membership {
        Some(ForestLeafMembership::from_trees(n_rows, tree_memberships))
    } else {
        None
    };

    Ok(ForestFitOutput {
        ensemble,
        feature_importances: mdi,
        oob_score,
        oob_predictions,
        num_classes,
        tree_leaf_probs,
        tree_leaf_prob_offsets,
        node_impurities,
        tree_node_offsets,
        leaf_membership,
        group_provenance: ctx.sampling.provenance().cloned(),
    })
}

/// Reusable zero-allocation workspace for exact continuous `f64` forest construction
/// ([`SplitStrategy::Exact`](crate::SplitStrategy::Exact)), verified under `CountingAllocator`
/// to perform zero heap allocations across `1T` and `NT`.
pub struct ExactForestWorkspace {
    ctx: ExactSharedContext,
    workers: PerThreadScratch<Option<ExactWorkerWorkspace>>,
    cart_par_scratch: PerThreadScratch<Option<ExactFeatureScratch>>,
    serial_pool: ThreadPool,
}

impl fmt::Debug for ExactForestWorkspace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExactForestWorkspace")
            .field("n_trees", &self.ctx.spec.n_trees)
            .field("n_rows", &self.ctx.dataset.n_rows)
            .field("n_cols", &self.ctx.dataset.n_cols)
            .field("mtry", &self.ctx.mtry)
            .field("honesty", &self.ctx.spec.honesty)
            .field("num_threads", &self.workers.num_threads())
            .finish()
    }
}

impl ExactForestWorkspace {
    /// Pre-allocates an exact continuous `f64` regression forest workspace.
    ///
    /// # Errors
    /// Returns [`ArborError`] if inputs, feature kinds, targets, weights, or configuration are invalid.
    #[allow(clippy::too_many_arguments)]
    pub fn try_new_regression(
        view: RowBlockView<'_>,
        feature_kinds: Option<&[FeatureKind]>,
        targets: FloatSlice<'_>,
        sample_weight: Option<FloatSlice<'_>>,
        n_trees: u32,
        max_depth: Option<u32>,
        min_samples_split: u32,
        min_samples_leaf: u32,
        max_features: MaxFeatures,
        bootstrap: bool,
        honesty: Option<HonestConfig>,
        seed: u64,
        max_threads: usize,
        pool: &ThreadPool,
    ) -> Result<Self> {
        validate_workspace_params(
            n_trees,
            max_depth,
            min_samples_split,
            min_samples_leaf,
            max_features,
            None,
            honesty,
        )?;
        let spec = ForestTrainSpec {
            n_trees,
            max_depth: max_depth.unwrap_or(MAX_FOREST_DEPTH),
            min_samples_split,
            min_samples_leaf,
            max_features,
            min_impurity_decrease: 0.0,
            bootstrap,
            max_samples: None,
            oob_score: false,
            cut_selection: crate::impurity::CutSelection::Best,
            grad_hess_precision: GradHessPrecision::F64,
            honesty,
            paired_group_size: None,
            leaf_membership: false,
            soft_binary_targets: false,
            zero_gain_balanced_tiebreak: false,
            determinism: DeterminismConfig {
                seed,
                deterministic: true,
                ..DeterminismConfig::default()
            },
        };
        let ctx = build_exact_shared_context(
            view,
            feature_kinds,
            targets,
            sample_weight,
            None,
            ForestTaskInit::Regression,
            spec,
            pool,
        )?;
        Self::from_ctx(ctx, max_threads)
    }

    /// Pre-allocates an exact continuous `f64` ExtraTrees regression forest workspace.
    ///
    /// # Errors
    /// Returns [`ArborError`] if inputs, feature kinds, targets, weights, or configuration are invalid.
    #[allow(clippy::too_many_arguments)]
    pub fn try_new_extra_trees_regression(
        view: RowBlockView<'_>,
        feature_kinds: Option<&[FeatureKind]>,
        targets: FloatSlice<'_>,
        sample_weight: Option<FloatSlice<'_>>,
        n_trees: u32,
        max_depth: Option<u32>,
        min_samples_split: u32,
        min_samples_leaf: u32,
        max_features: MaxFeatures,
        n_random_splits: u32,
        bootstrap: bool,
        honesty: Option<HonestConfig>,
        seed: u64,
        max_threads: usize,
        pool: &ThreadPool,
    ) -> Result<Self> {
        validate_workspace_params(
            n_trees,
            max_depth,
            min_samples_split,
            min_samples_leaf,
            max_features,
            Some(n_random_splits),
            honesty,
        )?;
        let spec = ForestTrainSpec {
            n_trees,
            max_depth: max_depth.unwrap_or(MAX_FOREST_DEPTH),
            min_samples_split,
            min_samples_leaf,
            max_features,
            min_impurity_decrease: 0.0,
            bootstrap,
            max_samples: None,
            oob_score: false,
            cut_selection: CutSelection::ExtraRandom { n_random_splits },
            grad_hess_precision: GradHessPrecision::F64,
            honesty,
            paired_group_size: None,
            leaf_membership: false,
            soft_binary_targets: false,
            zero_gain_balanced_tiebreak: false,
            determinism: DeterminismConfig {
                seed,
                deterministic: true,
                ..DeterminismConfig::default()
            },
        };
        let ctx = build_exact_shared_context(
            view,
            feature_kinds,
            targets,
            sample_weight,
            None,
            ForestTaskInit::Regression,
            spec,
            pool,
        )?;
        Self::from_ctx(ctx, max_threads)
    }

    /// Pre-allocates an exact continuous `f64` classification forest workspace.
    ///
    /// # Errors
    /// Returns [`ArborError`] if inputs, feature kinds, targets, weights, or configuration are invalid.
    #[allow(clippy::too_many_arguments)]
    pub fn try_new_classification(
        view: RowBlockView<'_>,
        feature_kinds: Option<&[FeatureKind]>,
        targets: FloatSlice<'_>,
        sample_weight: Option<FloatSlice<'_>>,
        criterion: ClassificationCriterion,
        n_trees: u32,
        max_depth: Option<u32>,
        min_samples_split: u32,
        min_samples_leaf: u32,
        max_features: MaxFeatures,
        bootstrap: bool,
        honesty: Option<HonestConfig>,
        soft_binary_targets: bool,
        seed: u64,
        max_threads: usize,
        pool: &ThreadPool,
    ) -> Result<Self> {
        validate_workspace_params(
            n_trees,
            max_depth,
            min_samples_split,
            min_samples_leaf,
            max_features,
            None,
            honesty,
        )?;
        let spec = ForestTrainSpec {
            n_trees,
            max_depth: max_depth.unwrap_or(MAX_FOREST_DEPTH),
            min_samples_split,
            min_samples_leaf,
            max_features,
            min_impurity_decrease: 0.0,
            bootstrap,
            max_samples: None,
            oob_score: false,
            cut_selection: crate::impurity::CutSelection::Best,
            grad_hess_precision: GradHessPrecision::F64,
            honesty,
            paired_group_size: None,
            leaf_membership: false,
            soft_binary_targets,
            zero_gain_balanced_tiebreak: false,
            determinism: DeterminismConfig {
                seed,
                deterministic: true,
                ..DeterminismConfig::default()
            },
        };
        let ctx = build_exact_shared_context(
            view,
            feature_kinds,
            targets,
            sample_weight,
            None,
            ForestTaskInit::Classification(criterion),
            spec,
            pool,
        )?;
        Self::from_ctx(ctx, max_threads)
    }

    /// Pre-allocates an exact continuous `f64` ExtraTrees classification forest workspace.
    ///
    /// # Errors
    /// Returns [`ArborError`] if inputs, feature kinds, targets, weights, or configuration are invalid.
    #[allow(clippy::too_many_arguments)]
    pub fn try_new_extra_trees_classification(
        view: RowBlockView<'_>,
        feature_kinds: Option<&[FeatureKind]>,
        targets: FloatSlice<'_>,
        sample_weight: Option<FloatSlice<'_>>,
        criterion: ClassificationCriterion,
        n_trees: u32,
        max_depth: Option<u32>,
        min_samples_split: u32,
        min_samples_leaf: u32,
        max_features: MaxFeatures,
        n_random_splits: u32,
        bootstrap: bool,
        honesty: Option<HonestConfig>,
        soft_binary_targets: bool,
        seed: u64,
        max_threads: usize,
        pool: &ThreadPool,
    ) -> Result<Self> {
        validate_workspace_params(
            n_trees,
            max_depth,
            min_samples_split,
            min_samples_leaf,
            max_features,
            Some(n_random_splits),
            honesty,
        )?;
        let spec = ForestTrainSpec {
            n_trees,
            max_depth: max_depth.unwrap_or(MAX_FOREST_DEPTH),
            min_samples_split,
            min_samples_leaf,
            max_features,
            min_impurity_decrease: 0.0,
            bootstrap,
            max_samples: None,
            oob_score: false,
            cut_selection: CutSelection::ExtraRandom { n_random_splits },
            grad_hess_precision: GradHessPrecision::F64,
            honesty,
            paired_group_size: None,
            leaf_membership: false,
            soft_binary_targets,
            zero_gain_balanced_tiebreak: false,
            determinism: DeterminismConfig {
                seed,
                deterministic: true,
                ..DeterminismConfig::default()
            },
        };
        let ctx = build_exact_shared_context(
            view,
            feature_kinds,
            targets,
            sample_weight,
            None,
            ForestTaskInit::Classification(criterion),
            spec,
            pool,
        )?;
        Self::from_ctx(ctx, max_threads)
    }

    fn from_ctx(ctx: ExactSharedContext, max_threads: usize) -> Result<Self> {
        let n_slots = max_threads.max(1);
        let n_trees = ctx.spec.n_trees as usize;
        let num_classes = ctx.num_classes();
        let max_worker_t = n_slots.min(n_trees.max(1));
        let max_cart_t = if n_trees == 1 {
            max_exact_cart_threads(&ctx, n_slots)
        } else {
            0
        };
        let workers = PerThreadScratch::try_new_with(n_slots, |tid| {
            if tid < max_worker_t {
                Some(ExactWorkerWorkspace::new(&ctx))
            } else {
                None
            }
        })?;
        let cart_par_scratch = PerThreadScratch::try_new_with(n_slots, |tid| {
            if tid < max_cart_t {
                Some(ExactFeatureScratch::new(
                    ctx.n_struct,
                    ctx.dataset.max_cat_cardinality,
                    num_classes,
                    ctx.dataset.is_f32(),
                ))
            } else {
                None
            }
        })?;
        let serial_pool = ThreadPool::new(1)?;
        Ok(Self {
            ctx,
            workers,
            cart_par_scratch,
            serial_pool,
        })
    }

    /// Builds `n_trees` exact continuous trees across `pool` with **zero heap allocations**,
    /// returning the total compiled leaf count across all trees.
    ///
    /// # Errors
    /// Returns [`ArborError`] if tree construction encounters an internal bounds or validation failure.
    pub fn build_trees_zero_alloc(&mut self, pool: &ThreadPool) -> Result<usize> {
        if self.workers.num_threads() < pool.num_threads() {
            return Err(ArborError::ShapeMismatch {
                context: "PerThreadScratch",
                expected: pool.num_threads(),
                actual: self.workers.num_threads(),
            });
        }
        let master_rng = Xoshiro256PlusPlus::from_seed(self.ctx.spec.determinism.seed);
        let n_trees = self.ctx.spec.n_trees as usize;
        if n_trees == 1 {
            let Some(ws) = self.workers.get_mut(0).and_then(Option::as_mut) else {
                return Err(ArborError::InvalidData {
                    context: "ExactForestWorkspace::build_trees_zero_alloc",
                    reason: "worker slot 0 unavailable".to_string(),
                });
            };
            build_exact_tree_into_ws(
                &self.ctx,
                0,
                &master_rng,
                ws,
                Some(&mut self.cart_par_scratch),
                pool,
            )?;
            return Ok(ws.compiled_num_leaves as usize);
        }

        let ctx = &self.ctx;
        let serial_pool = &self.serial_pool;
        let first_err: Mutex<Option<ArborError>> = Mutex::new(None);
        let total_leaves = AtomicUsize::new(0);
        self.workers
            .for_each_dynamic(pool, n_trees, 1, |_tid, ws_opt, tree_range| {
                let Some(ws) = ws_opt.as_mut() else {
                    return;
                };
                for t in tree_range {
                    if first_err
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .is_some()
                    {
                        return;
                    }
                    match build_exact_tree_into_ws(ctx, t, &master_rng, ws, None, serial_pool) {
                        Ok(()) => {
                            total_leaves.fetch_add(
                                ws.compiled_num_leaves as usize,
                                AtomicOrdering::Relaxed,
                            );
                        }
                        Err(e) => {
                            let mut guard = first_err
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            if guard.is_none() {
                                *guard = Some(e);
                            }
                            return;
                        }
                    }
                }
            })?;
        if let Some(err) = first_err
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
        {
            return Err(err);
        }
        Ok(total_leaves.load(AtomicOrdering::Relaxed))
    }
}

// ============================================================================
// #11 Statically-Dispatched Custom Exact Split Rule & Forest Builder
// ============================================================================

/// Read-only per-node context delivered to [`ExactSplitRule::prepare_node`] and
/// [`ExactSplitRule::score_feature`].
#[derive(Clone, Copy, Debug)]
pub struct NodeSplitContext<'a> {
    /// Logical tree index in `0..n_trees`.
    pub tree_idx: usize,
    /// Current node depth (`0` at root).
    pub depth: u32,
    /// Structure row IDs (`0..n_rows`) at this node, preserving repeated draws & local positions `0..m`.
    pub structure_rows: &'a [u32],
    /// Per-local-position sample weights aligned with `structure_rows` (`1.0` when unweighted).
    pub structure_weights: &'a [f64],
    /// Sum of `structure_weights` at this node.
    pub total_weight: f64,
    /// Total structure-sample weight at the root of this tree.
    pub root_weight: f64,
    /// Configured minimum sample count required in each child leaf.
    pub min_samples_leaf: u32,
}

/// Sorted view of a single numerical feature at a node, delivered to [`ExactSplitRule::score_feature`].
#[derive(Clone, Copy, Debug)]
pub struct SortedNumericalFeature<'a> {
    /// Column index in `0..n_cols`.
    pub feature: u32,
    /// Local positions `0..m` with finite values, ordered by `(value ASC, local_pos ASC)`.
    pub finite_local_order: &'a [u32],
    /// Canonicalized finite values aligned 1:1 with `finite_local_order`.
    pub sorted_values: &'a [f64],
    /// Prefix lengths `k` (`1 <= k < n_finite`) where `sorted_values[k - 1] < sorted_values[k]`.
    pub distinct_cut_ends: &'a [u32],
    /// Local positions `0..m` where this feature is `NaN`, in ascending `local_pos` order.
    pub missing_local_positions: &'a [u32],
}

impl SortedNumericalFeature<'_> {
    /// Computes the overflow-safe split threshold for prefix length `cut_end`:
    /// - For `1 <= cut_end < sorted_values.len()` where `sorted_values[cut_end - 1] < sorted_values[cut_end]`,
    ///   returns `Some(safe_upper_bound_midpoint(sorted_values[cut_end - 1], sorted_values[cut_end]))`.
    /// - For `cut_end == sorted_values.len()` when `missing_local_positions` is non-empty,
    ///   returns `Some(f64::INFINITY)` (isolating `{all finite}` left vs `{NaN}` right).
    /// - Otherwise returns `None`.
    #[inline]
    pub fn threshold_at_cut(&self, cut_end: usize) -> Option<f64> {
        let n_fin = self.sorted_values.len();
        if cut_end == 0 || cut_end > n_fin {
            return None;
        }
        if cut_end == n_fin {
            if !self.missing_local_positions.is_empty() {
                return Some(f64::INFINITY);
            }
            return None;
        }
        let a = self.sorted_values[cut_end - 1];
        let b = self.sorted_values[cut_end];
        if a.partial_cmp(&b) != Some(Ordering::Less) {
            return None;
        }
        Some(safe_upper_bound_midpoint(a, b))
    }
}

/// Candidate numerical split returned by [`ExactSplitRule::score_feature`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NumericalSplitChoice {
    /// Prefix length `k` in `distinct_cut_ends` (or `n_finite` when isolating `NaN`s with
    /// `missing_left == Some(false)`).
    pub finite_left_len: u32,
    /// `NaN` routing direction (`None` when `missing_local_positions.is_empty()` uses `n_left >= n_right`).
    pub missing_left: Option<bool>,
    /// Finite non-negative split score (`>= 0.0`).
    pub score: f64,
}

/// Statically dispatched, zero-allocation custom numerical split rule for
/// [`ExactCustomForestBuilder`], optionally parameterized by an arbitrary read-only `&Ctx: Sync`
/// payload (defaulting to `Ctx = ()` for context-free rules).
pub trait ExactSplitRule<Ctx: Sync = ()>: Send + Sync {
    /// Per-worker reusable scratch buffer pre-allocated once per worker thread.
    type Scratch: Send;
    /// Custom rule error type returned through [`CustomFitError::Rule`].
    type Error: Send;

    /// Allocates reusable per-worker scratch sized for up to `max_node_samples` node rows.
    ///
    /// # Errors
    /// Returns `Self::Error` if rule scratch initialization fails.
    fn make_scratch(
        &self,
        max_node_samples: usize,
    ) -> core::result::Result<Self::Scratch, Self::Error>;

    /// Prepares node-level state in `scratch` before candidate feature scans (context-free hook).
    ///
    /// Returning `Ok(false)` terminates growth at this node (making it a leaf) without scanning
    /// any candidate features. Rules carrying a non-unit `Ctx` may implement
    /// [`Self::prepare_node_with_ctx`] directly.
    ///
    /// # Errors
    /// Returns `Self::Error` if node preparation fails.
    fn prepare_node(
        &self,
        node: &NodeSplitContext<'_>,
        scratch: &mut Self::Scratch,
    ) -> core::result::Result<bool, Self::Error> {
        let _ = (node, scratch);
        Ok(true)
    }

    /// Context-aware node preparation hook receiving the shared read-only `&Ctx: Sync` payload.
    ///
    /// Defaults to forwarding to [`Self::prepare_node`].
    ///
    /// # Errors
    /// Returns `Self::Error` if node preparation fails.
    fn prepare_node_with_ctx(
        &self,
        node: &NodeSplitContext<'_>,
        ctx: &Ctx,
        scratch: &mut Self::Scratch,
    ) -> core::result::Result<bool, Self::Error> {
        let _ = ctx;
        self.prepare_node(node, scratch)
    }

    /// Evaluates a single sorted numerical feature at `node` (context-free hook), returning
    /// `Ok(Some(choice))` for the best feasible cut on this feature or `Ok(None)` if no cut is
    /// admissible. Rules carrying a non-unit `Ctx` may implement [`Self::score_feature_with_ctx`]
    /// directly.
    ///
    /// # Errors
    /// Returns `Self::Error` if scoring encounters a rule-specific failure.
    fn score_feature(
        &self,
        node: &NodeSplitContext<'_>,
        feature: &SortedNumericalFeature<'_>,
        scratch: &mut Self::Scratch,
    ) -> core::result::Result<Option<NumericalSplitChoice>, Self::Error> {
        let _ = (node, feature, scratch);
        Ok(None)
    }

    /// Context-aware feature scoring hook receiving the shared read-only `&Ctx: Sync` payload.
    ///
    /// Defaults to forwarding to [`Self::score_feature`].
    ///
    /// # Errors
    /// Returns `Self::Error` if scoring encounters a rule-specific failure.
    fn score_feature_with_ctx(
        &self,
        node: &NodeSplitContext<'_>,
        feature: &SortedNumericalFeature<'_>,
        ctx: &Ctx,
        scratch: &mut Self::Scratch,
    ) -> core::result::Result<Option<NumericalSplitChoice>, Self::Error> {
        let _ = ctx;
        self.score_feature(node, feature, scratch)
    }
}

/// Externally supplied per-tree row assignment for [`ExactCustomForestBuilder`].
#[derive(Clone, Copy, Debug)]
pub enum TreeSampleSplit<'a> {
    /// Single in-bag sample used for both tree structure selection and leaf estimation.
    InBag {
        /// Training row indices (`0..n_rows`, repetitions permitted, must be non-empty).
        rows: &'a [u32],
    },
    /// Disjoint structure ($I_1$) and estimation ($I_2$) row slices.
    Honest {
        /// Structure sample row indices (`0..n_rows`, non-empty, disjoint from `estimation_rows`).
        structure_rows: &'a [u32],
        /// Estimation sample row indices (`0..n_rows`, non-empty, disjoint from `structure_rows`).
        estimation_rows: &'a [u32],
    },
}

impl<'a> TreeSampleSplit<'a> {
    #[inline]
    fn structure_rows(&self) -> &'a [u32] {
        match *self {
            Self::InBag { rows } => rows,
            Self::Honest { structure_rows, .. } => structure_rows,
        }
    }

    #[inline]
    fn estimation_rows(&self) -> Option<&'a [u32]> {
        match *self {
            Self::InBag { .. } => None,
            Self::Honest {
                estimation_rows, ..
            } => Some(estimation_rows),
        }
    }
}

/// Error returned by [`ExactCustomForestBuilder`] separating ArborSum framework errors from
/// custom [`ExactSplitRule::Error`] failures.
#[derive(Debug)]
pub enum CustomFitError<E> {
    /// Validation, shape, numerical, or tree construction error from ArborSum.
    Arbor(ArborError),
    /// Error returned by the user-provided [`ExactSplitRule`].
    Rule(E),
}

impl<E: fmt::Display> fmt::Display for CustomFitError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Arbor(e) => write!(f, "{e}"),
            Self::Rule(e) => write!(f, "custom split rule error: {e}"),
        }
    }
}

impl<E: fmt::Debug + fmt::Display + std::error::Error + 'static> std::error::Error
    for CustomFitError<E>
{
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Arbor(e) => Some(e),
            Self::Rule(e) => Some(e),
        }
    }
}

impl<E> From<ArborError> for CustomFitError<E> {
    #[inline]
    fn from(err: ArborError) -> Self {
        Self::Arbor(err)
    }
}

/// Configuration and builder for forests grown with a custom [`ExactSplitRule`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExactCustomForestBuilder {
    /// Number of trees in the forest (`>= 1`, must match `sample_splits.len()`).
    pub n_trees: u32,
    /// Optional maximum depth per tree (`0..=64` when `Some`, defaults to `MAX_FOREST_DEPTH = 64`).
    pub max_depth: Option<u32>,
    /// Minimum sample count required at an internal node to attempt splitting (`>= 2`, default `2`).
    pub min_samples_split: u32,
    /// Minimum sample count required in both left and right child leaves (`>= 1`, default `1`).
    pub min_samples_leaf: u32,
    /// Candidate feature subsampling policy per node (default [`MaxFeatures::All`]).
    pub max_features: MaxFeatures,
    /// Minimum split score required to accept a candidate split (`>= 0.0`, finite, default `0.0`).
    pub min_split_score: f64,
    /// Optional paired half-sample group size (`>= 2`, must divide `n_trees`) when generating
    /// sample plans via [`TreeSamplePlan`].
    pub paired_group_size: Option<usize>,
    /// Whether to retain compact CSR leaf membership for kernel weights (default `true`).
    pub leaf_membership: bool,
    /// Thread-pool parallelism settings.
    pub parallelism: ParallelismConfig,
    /// PRNG seed and determinism settings.
    pub determinism: DeterminismConfig,
}

impl Default for ExactCustomForestBuilder {
    fn default() -> Self {
        Self {
            n_trees: 100,
            max_depth: None,
            min_samples_split: 2,
            min_samples_leaf: 1,
            max_features: MaxFeatures::All,
            min_split_score: 0.0,
            paired_group_size: None,
            leaf_membership: true,
            parallelism: ParallelismConfig::default(),
            determinism: DeterminismConfig::default(),
        }
    }
}

impl ExactCustomForestBuilder {
    /// Creates an [`ExactCustomForestBuilder`] with the given tree count and sensible defaults.
    #[inline]
    pub fn new(n_trees: u32) -> Self {
        Self {
            n_trees,
            ..Self::default()
        }
    }

    /// Sets the number of trees (`>= 1`).
    #[inline]
    pub const fn with_n_trees(mut self, n_trees: u32) -> Self {
        self.n_trees = n_trees;
        self
    }

    /// Sets the optional maximum tree depth (`0..=64` when `Some`).
    #[inline]
    pub fn with_max_depth(mut self, max_depth: impl Into<Option<u32>>) -> Self {
        self.max_depth = max_depth.into();
        self
    }

    /// Sets the minimum sample count required at a node to attempt a split (`>= 2`).
    #[inline]
    pub const fn with_min_samples_split(mut self, min_samples_split: u32) -> Self {
        self.min_samples_split = min_samples_split;
        self
    }

    /// Sets the minimum sample count required in each child leaf (`>= 1`).
    #[inline]
    pub const fn with_min_samples_leaf(mut self, min_samples_leaf: u32) -> Self {
        self.min_samples_leaf = min_samples_leaf;
        self
    }

    /// Sets the candidate feature subsampling policy per node.
    #[inline]
    pub const fn with_max_features(mut self, max_features: MaxFeatures) -> Self {
        self.max_features = max_features;
        self
    }

    /// Sets the minimum admissible split score (`>= 0.0`, finite).
    #[inline]
    pub const fn with_min_split_score(mut self, min_split_score: f64) -> Self {
        self.min_split_score = min_split_score;
        self
    }

    /// Sets the optional paired half-sample group size (`>= 2`, must divide `n_trees`).
    #[inline]
    pub fn with_paired_group_size(mut self, paired_group_size: impl Into<Option<usize>>) -> Self {
        self.paired_group_size = paired_group_size.into();
        self
    }

    /// Enables or disables storing compact CSR leaf membership.
    #[inline]
    pub const fn with_leaf_membership(mut self, leaf_membership: bool) -> Self {
        self.leaf_membership = leaf_membership;
        self
    }

    /// Sets the execution thread count (`None` auto-detects).
    #[inline]
    pub fn with_threads(mut self, num_threads: impl Into<Option<usize>>) -> Self {
        self.parallelism.num_threads = num_threads.into();
        self
    }

    /// Sets the master PRNG seed.
    #[inline]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.determinism.seed = seed;
        self
    }

    /// Enables or disables deterministic execution mode.
    #[inline]
    pub const fn with_deterministic(mut self, deterministic: bool) -> Self {
        self.determinism.deterministic = deterministic;
        self
    }

    /// Validates all builder parameters without clamping.
    ///
    /// # Errors
    /// Returns [`ArborError::InvalidConfig`] on any invalid hyperparameter.
    pub fn validate(&self) -> Result<()> {
        if self.n_trees == 0 {
            return Err(ArborError::InvalidConfig {
                field: "n_trees",
                reason: "must be >= 1, got 0".to_string(),
            });
        }
        if let Some(d) = self.max_depth
            && d > MAX_FOREST_DEPTH
        {
            return Err(ArborError::InvalidConfig {
                field: "max_depth",
                reason: format!("must be in 0..={MAX_FOREST_DEPTH}, got {d}"),
            });
        }
        if self.min_samples_split < 2 {
            return Err(ArborError::InvalidConfig {
                field: "min_samples_split",
                reason: format!("must be >= 2, got {}", self.min_samples_split),
            });
        }
        if self.min_samples_leaf == 0 {
            return Err(ArborError::InvalidConfig {
                field: "min_samples_leaf",
                reason: "must be >= 1, got 0".to_string(),
            });
        }
        self.max_features.validate()?;
        if !self.min_split_score.is_finite() || self.min_split_score < 0.0 {
            return Err(ArborError::InvalidConfig {
                field: "min_split_score",
                reason: format!("must be finite and >= 0.0, got {}", self.min_split_score),
            });
        }
        validate_paired_group_size(self.paired_group_size, self.n_trees)?;
        self.parallelism.validate()?;
        self.determinism.validate()?;
        Ok(())
    }

    /// Fits a custom-rule forest over `view` using externally provided per-tree `sample_splits`
    /// and a context-free rule (`Ctx = ()`).
    ///
    /// # Errors
    /// Returns [`CustomFitError::Arbor`] on validation/data errors or [`CustomFitError::Rule`]
    /// for rule failures (deterministically reporting the lowest failing `tree_idx` across
    /// thread counts).
    pub fn fit_block<R: ExactSplitRule<()>>(
        &self,
        view: RowBlockView<'_>,
        sample_splits: &[TreeSampleSplit<'_>],
        rule: &R,
        sample_weight: Option<WeightSlice<'_>>,
        leaf_targets: Option<&[f64]>,
    ) -> core::result::Result<FittedExactCustomForest, CustomFitError<R::Error>> {
        self.fit_block_with_ctx(view, sample_splits, rule, &(), sample_weight, leaf_targets)
    }

    /// Fits a custom-rule forest over `view` using externally provided per-tree `sample_splits`
    /// and an arbitrary read-only `&Ctx: Sync` payload.
    ///
    /// # Errors
    /// Returns [`CustomFitError::Arbor`] on validation/data errors or [`CustomFitError::Rule`]
    /// for rule failures (deterministically reporting the lowest failing `tree_idx` across
    /// thread counts).
    pub fn fit_block_with_ctx<Ctx: Sync, R: ExactSplitRule<Ctx>>(
        &self,
        view: RowBlockView<'_>,
        sample_splits: &[TreeSampleSplit<'_>],
        rule: &R,
        ctx: &Ctx,
        sample_weight: Option<WeightSlice<'_>>,
        leaf_targets: Option<&[f64]>,
    ) -> core::result::Result<FittedExactCustomForest, CustomFitError<R::Error>> {
        self.validate()?;
        let pool = ThreadPool::from_config_cached(&self.parallelism)?;
        self.fit_block_with_ctx_and_pool(
            view,
            sample_splits,
            rule,
            ctx,
            sample_weight,
            leaf_targets,
            &pool,
        )
    }

    /// Fits a custom-rule forest over `view` using a materialized [`TreeSamplePlan`] (propagating
    /// any [`TreeGroupProvenance`] onto the fitted model) and an arbitrary read-only `&Ctx: Sync`.
    ///
    /// # Errors
    /// Returns [`CustomFitError::Arbor`] on validation/data errors or [`CustomFitError::Rule`]
    /// for rule failures.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_block_with_plan_and_ctx<Ctx: Sync, R: ExactSplitRule<Ctx>>(
        &self,
        view: RowBlockView<'_>,
        plan: &TreeSamplePlan,
        rule: &R,
        ctx: &Ctx,
        sample_weight: Option<WeightSlice<'_>>,
        leaf_targets: Option<&[f64]>,
        pool: &ThreadPool,
    ) -> core::result::Result<FittedExactCustomForest, CustomFitError<R::Error>> {
        let splits = plan.as_sample_splits();
        let mut fitted = self.fit_block_with_ctx_and_pool(
            view,
            &splits,
            rule,
            ctx,
            sample_weight,
            leaf_targets,
            pool,
        )?;
        fitted.group_provenance = plan.group_provenance().cloned();
        Ok(fitted)
    }

    /// Fits a custom-rule forest over `view` using an existing [`ThreadPool`] and a context-free
    /// rule (`Ctx = ()`).
    ///
    /// # Errors
    /// Returns [`CustomFitError::Arbor`] on validation/data errors or [`CustomFitError::Rule`]
    /// for rule failures (deterministically reporting the lowest failing `tree_idx` across
    /// thread counts).
    pub fn fit_block_with_pool<R: ExactSplitRule<()>>(
        &self,
        view: RowBlockView<'_>,
        sample_splits: &[TreeSampleSplit<'_>],
        rule: &R,
        sample_weight: Option<WeightSlice<'_>>,
        leaf_targets: Option<&[f64]>,
        pool: &ThreadPool,
    ) -> core::result::Result<FittedExactCustomForest, CustomFitError<R::Error>> {
        self.fit_block_with_ctx_and_pool(
            view,
            sample_splits,
            rule,
            &(),
            sample_weight,
            leaf_targets,
            pool,
        )
    }

    /// Fits a custom-rule forest over `view` using an existing [`ThreadPool`] and an arbitrary
    /// read-only `&Ctx: Sync` payload.
    ///
    /// # Errors
    /// Returns [`CustomFitError::Arbor`] on validation/data errors or [`CustomFitError::Rule`]
    /// for rule failures (deterministically reporting the lowest failing `tree_idx` across
    /// thread counts).
    #[allow(clippy::too_many_arguments)]
    pub fn fit_block_with_ctx_and_pool<Ctx: Sync, R: ExactSplitRule<Ctx>>(
        &self,
        view: RowBlockView<'_>,
        sample_splits: &[TreeSampleSplit<'_>],
        rule: &R,
        user_ctx: &Ctx,
        sample_weight: Option<WeightSlice<'_>>,
        leaf_targets: Option<&[f64]>,
        pool: &ThreadPool,
    ) -> core::result::Result<FittedExactCustomForest, CustomFitError<R::Error>> {
        let prepared = prepare_custom_fit(
            *self,
            view,
            sample_splits,
            sample_weight,
            leaf_targets,
            pool,
        )?;
        let n_trees = self.n_trees as usize;
        let n_rows = prepared.dataset.n_rows;
        let n_cols = prepared.dataset.n_cols;
        let master_rng = Xoshiro256PlusPlus::from_seed(self.determinism.seed);

        let n_workers = pool.num_threads().max(1);
        let mut init_rule_err: Option<R::Error> = None;
        let mut workers = PerThreadScratch::try_new_with(n_workers, |_| {
            if init_rule_err.is_some() {
                return None;
            }
            match rule.make_scratch(prepared.max_struct_len) {
                Ok(rs) => Some(CustomWorkerWorkspace::new(&prepared, rs)),
                Err(e) => {
                    init_rule_err = Some(e);
                    None
                }
            }
        })?;
        if let Some(err) = init_rule_err {
            return Err(CustomFitError::Rule(err));
        }

        let result_slots: Vec<Mutex<Option<CustomBuiltSlot>>> =
            (0..n_trees).map(|_| Mutex::new(None)).collect();
        let err_slots: Vec<Mutex<Option<CustomFitError<R::Error>>>> =
            (0..n_trees).map(|_| Mutex::new(None)).collect();
        let min_failed = AtomicUsize::new(usize::MAX);

        workers.for_each_dynamic(pool, n_trees, 1, |_tid, ws_opt, tree_range| {
            let Some(ws) = ws_opt.as_mut() else {
                return;
            };
            for t in tree_range {
                if t >= min_failed.load(AtomicOrdering::Acquire) {
                    return;
                }
                match build_custom_tree_into_ws(
                    &prepared,
                    t,
                    sample_splits[t],
                    rule,
                    user_ctx,
                    &master_rng,
                    ws,
                )
                .and_then(|()| {
                    materialize_custom_slot(&prepared, sample_splits[t], ws)
                        .map_err(CustomFitError::Arbor)
                }) {
                    Ok(slot) => {
                        *result_slots[t]
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(slot);
                    }
                    Err(e) => {
                        min_failed.fetch_min(t, AtomicOrdering::AcqRel);
                        *err_slots[t]
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(e);
                        return;
                    }
                }
            }
        })?;

        let fail_idx = min_failed.load(AtomicOrdering::Acquire);
        if fail_idx < n_trees
            && let Some(err) = err_slots[fail_idx]
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take()
        {
            return Err(err);
        }

        let mut flat_trees = Vec::with_capacity(n_trees);
        let mut tree_memberships = if self.leaf_membership {
            Vec::with_capacity(n_trees)
        } else {
            Vec::new()
        };
        let mut mdi = vec![0.0_f64; n_cols];
        let mut non_stump_trees = 0usize;

        for (t, cell) in result_slots.into_iter().enumerate() {
            let Some(slot) = cell
                .into_inner()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
            else {
                return Err(CustomFitError::Arbor(ArborError::InvalidData {
                    context: "ExactCustomForestBuilder::fit_block_with_ctx_and_pool",
                    reason: format!("missing built custom tree slot {t}"),
                }));
            };
            flat_trees.push(slot.flat_tree);
            if self.leaf_membership
                && let Some(tm) = slot.leaf_membership
            {
                tree_memberships.push(tm);
            }
            let tree_sum = neumaier_sum(&slot.tree_mdi)?;
            if tree_sum > 0.0 {
                non_stump_trees += 1;
                let inv_tree_sum = 1.0 / tree_sum;
                if inv_tree_sum.is_finite() {
                    axpy(inv_tree_sum, &slot.tree_mdi, &mut mdi)?;
                } else {
                    for (dst, &val) in mdi.iter_mut().zip(slot.tree_mdi.iter()) {
                        *dst += val / tree_sum;
                    }
                }
            }
        }

        if non_stump_trees > 0 {
            let total = neumaier_sum(&mdi)?;
            if total > 0.0 {
                let inv_total = 1.0 / total;
                if inv_total.is_finite() {
                    scal(inv_total, &mut mdi);
                } else {
                    for dst in &mut mdi {
                        *dst /= total;
                    }
                }
            }
        }

        let ensemble =
            TreeEnsemble::try_new(n_cols, vec![0.0_f64], PostTransform::Identity, flat_trees)?;
        let leaf_membership = if self.leaf_membership {
            Some(ForestLeafMembership::from_trees(n_rows, tree_memberships))
        } else {
            None
        };

        Ok(FittedExactCustomForest {
            builder: *self,
            ensemble,
            feature_importances: mdi,
            leaf_membership,
            group_provenance: None,
        })
    }
}

struct PreparedCustomContext {
    builder: ExactCustomForestBuilder,
    dataset: ExactDataset,
    mtry: usize,
    max_depth: u32,
    max_struct_len: usize,
    max_est_len: usize,
    max_leaves: usize,
    max_nodes: usize,
    weights_f64: Option<Vec<f64>>,
    leaf_targets_f64: Option<Vec<f64>>,
    y_bar_0: f64,
}

fn prepare_custom_fit(
    builder: ExactCustomForestBuilder,
    view: RowBlockView<'_>,
    sample_splits: &[TreeSampleSplit<'_>],
    sample_weight: Option<WeightSlice<'_>>,
    leaf_targets: Option<&[f64]>,
    pool: &ThreadPool,
) -> Result<PreparedCustomContext> {
    const CTX: &str = "ExactCustomForestBuilder";
    builder.validate()?;
    let n_trees = builder.n_trees as usize;
    if sample_splits.len() != n_trees {
        return Err(ArborError::ShapeMismatch {
            context: "sample_splits",
            expected: n_trees,
            actual: sample_splits.len(),
        });
    }

    let dataset = ExactDataset::from_block(view, None, false, pool, CTX)?;
    let n_rows = dataset.n_rows;
    let n_cols = dataset.n_cols;

    let weights_f64 = match sample_weight {
        Some(ws) => {
            validate_weights_slice(ws, n_rows)?;
            let mut v = Vec::with_capacity(n_rows);
            for w in ws.iter_f64() {
                v.push(canonicalize_f64(w));
            }
            Some(v)
        }
        None => None,
    };

    let (leaf_targets_f64, y_bar_0) = match leaf_targets {
        Some(yt) => {
            let slice = FloatSlice::from_f64(yt);
            validate_l2_targets_slice(slice, n_rows)?;
            let mean = weighted_mean_f64_deterministic(
                slice,
                sample_weight,
                builder.determinism.deterministic_row_block_size,
                pool,
            )?;
            let mut v = Vec::with_capacity(n_rows);
            for &y in yt {
                v.push(canonicalize_f64(y));
            }
            (Some(v), mean)
        }
        None => (None, 0.0),
    };

    // Validate every TreeSampleSplit upfront (non-empty, in-bounds, disjoint I_1 / I_2 in O(|I_1|+|I_2|)).
    let mut stamp = vec![0u32; n_rows];
    let mut current_stamp = 0u32;
    let mut max_struct_len = 0usize;
    let mut max_est_len = 0usize;

    for (t, split) in sample_splits.iter().enumerate() {
        let s_rows = split.structure_rows();
        if s_rows.is_empty() {
            return Err(ArborError::InvalidData {
                context: "TreeSampleSplit",
                reason: format!("tree {t} has empty structure_rows"),
            });
        }
        max_struct_len = max_struct_len.max(s_rows.len());

        current_stamp = current_stamp.wrapping_add(1);
        if current_stamp == 0 {
            stamp.fill(0);
            current_stamp = 1;
        }
        for &r in s_rows {
            if (r as usize) >= n_rows {
                return Err(ArborError::InvalidData {
                    context: "TreeSampleSplit",
                    reason: format!("tree {t} structure row {r} out of range 0..{n_rows}"),
                });
            }
            stamp[r as usize] = current_stamp;
        }

        if let Some(e_rows) = split.estimation_rows() {
            if e_rows.is_empty() {
                return Err(ArborError::InvalidData {
                    context: "TreeSampleSplit::Honest",
                    reason: format!("tree {t} has empty estimation_rows"),
                });
            }
            max_est_len = max_est_len.max(e_rows.len());
            for &r in e_rows {
                if (r as usize) >= n_rows {
                    return Err(ArborError::InvalidData {
                        context: "TreeSampleSplit::Honest",
                        reason: format!("tree {t} estimation row {r} out of range 0..{n_rows}"),
                    });
                }
                if stamp[r as usize] == current_stamp {
                    return Err(ArborError::InvalidData {
                        context: "TreeSampleSplit::Honest",
                        reason: format!(
                            "tree {t} has overlapping row {r} in both structure_rows and estimation_rows"
                        ),
                    });
                }
            }
        }
    }

    let mtry = builder.max_features.resolve(n_cols)?;
    let max_depth = builder.max_depth.unwrap_or(MAX_FOREST_DEPTH);
    let depth_cap = 1usize.checked_shl(max_depth.min(62)).unwrap_or(usize::MAX);
    let sample_cap = (max_struct_len / (builder.min_samples_leaf as usize).max(1)).max(1);
    let max_leaves = sample_cap.min(depth_cap).max(1);
    let max_nodes = max_leaves.saturating_mul(2).saturating_sub(1).max(1);

    Ok(PreparedCustomContext {
        builder,
        dataset,
        mtry,
        max_depth,
        max_struct_len,
        max_est_len,
        max_leaves,
        max_nodes,
        weights_f64,
        leaf_targets_f64,
        y_bar_0,
    })
}

struct CustomWorkerWorkspace<S> {
    rule_scratch: S,
    active_rows: Vec<u32>,
    active_weights: Vec<f64>,
    scratch_rows: Vec<u32>,
    scratch_weights: Vec<f64>,
    sort_u64: Vec<u64>,
    radix_tmp: Vec<u64>,
    sort_buf: Vec<ValPos>,
    finite_local_order: Vec<u32>,
    sorted_values: Vec<f64>,
    distinct_cut_ends: Vec<u32>,
    missing_local_positions: Vec<u32>,
    feat_perm: Vec<u32>,
    dfs_stack: Vec<ExactDfsFrame>,
    build_nodes: Vec<ExactBuildNode>,
    bfs_queue: Vec<ExactBfsEntry>,
    compiled_nodes: Vec<TreeNode>,
    compiled_stats: Vec<TreeNodeStat>,
    compiled_leaf_ranges: Vec<(usize, usize)>,
    compiled_tree_mdi: Vec<f64>,
    compiled_num_leaves: u32,
    est_count: Vec<u32>,
    est_sum_hess: Vec<f64>,
    est_sum_grad: Vec<f64>,
    est_leaf_ids: Vec<u32>,
    build_to_bfs_leaf: Vec<u32>,
}

impl<S> CustomWorkerWorkspace<S> {
    fn new(ctx: &PreparedCustomContext, rule_scratch: S) -> Self {
        let m = ctx.max_struct_len.max(1);
        let max_nodes = ctx.max_nodes;
        let max_leaves = ctx.max_leaves;
        let has_est = ctx.max_est_len > 0;
        Self {
            rule_scratch,
            active_rows: vec![0u32; m],
            active_weights: vec![1.0_f64; m],
            scratch_rows: vec![0u32; m],
            scratch_weights: vec![1.0_f64; m],
            sort_u64: if ctx.dataset.is_f32() {
                Vec::with_capacity(m)
            } else {
                Vec::new()
            },
            radix_tmp: if ctx.dataset.is_f32() {
                vec![0u64; m]
            } else {
                Vec::new()
            },
            sort_buf: if ctx.dataset.is_f32() {
                Vec::new()
            } else {
                Vec::with_capacity(m)
            },
            finite_local_order: Vec::with_capacity(m),
            sorted_values: Vec::with_capacity(m),
            distinct_cut_ends: Vec::with_capacity(m),
            missing_local_positions: Vec::with_capacity(m),
            feat_perm: ctx.dataset.non_trivial_features.clone(),
            dfs_stack: Vec::with_capacity((ctx.max_depth as usize) + 2),
            build_nodes: Vec::with_capacity(max_nodes),
            bfs_queue: Vec::with_capacity(max_nodes),
            compiled_nodes: Vec::with_capacity(max_nodes),
            compiled_stats: Vec::with_capacity(max_nodes),
            compiled_leaf_ranges: Vec::with_capacity(max_leaves),
            compiled_tree_mdi: vec![0.0_f64; ctx.dataset.n_cols],
            compiled_num_leaves: 0,
            est_count: if has_est {
                vec![0u32; max_nodes]
            } else {
                Vec::new()
            },
            est_sum_hess: if has_est {
                vec![0.0_f64; max_nodes]
            } else {
                Vec::new()
            },
            est_sum_grad: if has_est {
                vec![0.0_f64; max_nodes]
            } else {
                Vec::new()
            },
            est_leaf_ids: if has_est {
                vec![0u32; ctx.max_est_len]
            } else {
                Vec::new()
            },
            build_to_bfs_leaf: if has_est {
                vec![0u32; max_nodes]
            } else {
                Vec::new()
            },
        }
    }
}

struct CustomBuiltSlot {
    flat_tree: FlatTree,
    tree_mdi: Vec<f64>,
    leaf_membership: Option<TreeLeafMembership>,
}

fn build_custom_tree_into_ws<Ctx: Sync, R: ExactSplitRule<Ctx>>(
    ctx: &PreparedCustomContext,
    tree_idx: usize,
    split: TreeSampleSplit<'_>,
    rule: &R,
    user_ctx: &Ctx,
    master_rng: &Xoshiro256PlusPlus,
    ws: &mut CustomWorkerWorkspace<R::Scratch>,
) -> core::result::Result<(), CustomFitError<R::Error>> {
    let s_rows = split.structure_rows();
    let m_root = s_rows.len();
    let mut tree_rng = master_rng.fork_stream(tree_idx as u64);

    // Load initial structure rows and weights (preserving caller order).
    ws.active_rows[..m_root].copy_from_slice(s_rows);
    let mut root_w = 0.0_f64;
    match ctx.weights_f64.as_deref() {
        Some(w_slice) => {
            for (i, &r) in s_rows.iter().enumerate() {
                let w = w_slice[r as usize];
                ws.active_weights[i] = w;
                root_w += w;
            }
        }
        None => {
            ws.active_weights[..m_root].fill(1.0);
            root_w = m_root as f64;
        }
    }

    let root_g = match ctx.leaf_targets_f64.as_deref() {
        Some(yt) => {
            let mut sg = 0.0_f64;
            for i in 0..m_root {
                let r = ws.active_rows[i] as usize;
                sg += ws.active_weights[i] * (yt[r] - ctx.y_bar_0);
            }
            sg
        }
        None => 0.0,
    };

    ws.build_nodes.clear();
    ws.dfs_stack.clear();
    ws.compiled_nodes.clear();
    ws.compiled_stats.clear();
    ws.compiled_leaf_ranges.clear();
    ws.compiled_tree_mdi.fill(0.0);
    ws.compiled_num_leaves = 0;

    ws.build_nodes.push(ExactBuildNode {
        is_leaf: true,
        sum_grad: root_g,
        sum_hess: root_w,
        sample_count: m_root as u32,
        range_start: 0,
        range_len: m_root,
        ..ExactBuildNode::default()
    });

    let min_split = ctx.builder.min_samples_split as usize;
    let min_leaf = ctx.builder.min_samples_leaf as usize;
    let n_nt = ctx.dataset.non_trivial_features.len();
    let use_all_ordered = ctx.mtry >= n_nt;

    let can_split = |len: usize, depth: u32, w: f64| -> bool {
        n_nt > 0
            && depth < ctx.max_depth
            && len >= min_split
            && len >= min_leaf.saturating_mul(2)
            && w > 0.0
    };

    if can_split(m_root, 0, root_w) {
        ws.dfs_stack.push(ExactDfsFrame {
            node_id: 0,
            start: 0,
            len: m_root,
            depth: 0,
        });

        while let Some(frame) = ws.dfs_stack.pop() {
            let node_w = ws.build_nodes[frame.node_id].sum_hess;
            let node_ctx = NodeSplitContext {
                tree_idx,
                depth: frame.depth,
                structure_rows: &ws.active_rows[frame.start..frame.start + frame.len],
                structure_weights: &ws.active_weights[frame.start..frame.start + frame.len],
                total_weight: node_w,
                root_weight: root_w,
                min_samples_leaf: ctx.builder.min_samples_leaf,
            };

            let should_continue = rule
                .prepare_node_with_ctx(&node_ctx, user_ctx, &mut ws.rule_scratch)
                .map_err(CustomFitError::Rule)?;
            if !should_continue {
                continue;
            }

            let mut best: Option<(u32, f64, f64, bool)> = None; // (feature, score, threshold, default_left)

            if !use_all_ordered {
                ws.feat_perm[..n_nt].copy_from_slice(&ctx.dataset.non_trivial_features);
            }
            let mut evaluated = 0usize;
            let mut remaining = n_nt;
            let mut asc_idx = 0usize;

            while evaluated < ctx.mtry && remaining > 0 {
                let feat_u32 = if use_all_ordered {
                    let f = ctx.dataset.non_trivial_features[asc_idx];
                    asc_idx += 1;
                    remaining -= 1;
                    f
                } else {
                    let pick = tree_rng.next_usize_below(remaining);
                    ws.feat_perm.swap(pick, remaining - 1);
                    remaining -= 1;
                    ws.feat_perm[remaining]
                };

                // Extract sorted numerical feature (always per-node sort for arbitrary external row order).
                ctx.dataset.extract_sorted_numerical(
                    feat_u32 as usize,
                    &ws.active_rows[frame.start..frame.start + frame.len],
                    &mut ws.sort_u64,
                    &mut ws.radix_tmp,
                    &mut ws.sort_buf,
                    &mut ws.finite_local_order,
                    &mut ws.sorted_values,
                    &mut ws.distinct_cut_ends,
                    &mut ws.missing_local_positions,
                );

                let n_fin = ws.sorted_values.len();
                let miss_n = ws.missing_local_positions.len();
                if n_fin == 0 || (ws.distinct_cut_ends.is_empty() && miss_n == 0) {
                    continue;
                }
                evaluated += 1;

                let sorted_feat = SortedNumericalFeature {
                    feature: feat_u32,
                    finite_local_order: &ws.finite_local_order,
                    sorted_values: &ws.sorted_values,
                    distinct_cut_ends: &ws.distinct_cut_ends,
                    missing_local_positions: &ws.missing_local_positions,
                };
                let node_ctx_ref = NodeSplitContext {
                    tree_idx,
                    depth: frame.depth,
                    structure_rows: &ws.active_rows[frame.start..frame.start + frame.len],
                    structure_weights: &ws.active_weights[frame.start..frame.start + frame.len],
                    total_weight: node_w,
                    root_weight: root_w,
                    min_samples_leaf: ctx.builder.min_samples_leaf,
                };

                let choice_opt = rule
                    .score_feature_with_ctx(
                        &node_ctx_ref,
                        &sorted_feat,
                        user_ctx,
                        &mut ws.rule_scratch,
                    )
                    .map_err(CustomFitError::Rule)?;

                if let Some(choice) = choice_opt {
                    if !choice.score.is_finite() || choice.score < 0.0 {
                        return Err(CustomFitError::Arbor(ArborError::InvalidFloat {
                            context: "ExactSplitRule::score_feature",
                            index: feat_u32 as usize,
                            value: choice.score,
                        }));
                    }
                    let k = choice.finite_left_len as usize;
                    let threshold = sorted_feat.threshold_at_cut(k).ok_or_else(|| {
                        CustomFitError::Arbor(ArborError::InvalidData {
                            context: "ExactSplitRule::score_feature",
                            reason: format!(
                                "invalid finite_left_len {k} for feature {feat_u32} (n_finite={n_fin}, n_missing={miss_n})"
                            ),
                        })
                    })?;
                    let (n_left, n_right, default_left) = if miss_n == 0 {
                        let nl = k;
                        let nr = n_fin - k;
                        (nl, nr, choice.missing_left.unwrap_or(nl >= nr))
                    } else {
                        let Some(dl) = choice.missing_left else {
                            return Err(CustomFitError::Arbor(ArborError::InvalidData {
                                context: "ExactSplitRule::score_feature",
                                reason: format!(
                                    "feature {feat_u32} has {miss_n} missing values but missing_left was None"
                                ),
                            }));
                        };
                        if k == n_fin && dl {
                            return Err(CustomFitError::Arbor(ArborError::InvalidData {
                                context: "ExactSplitRule::score_feature",
                                reason: format!(
                                    "pure missing-isolation cut on feature {feat_u32} requires missing_left == Some(false)"
                                ),
                            }));
                        }
                        let nl = k + if dl { miss_n } else { 0 };
                        let nr = (n_fin - k) + if dl { 0 } else { miss_n };
                        (nl, nr, dl)
                    };
                    if n_left < min_leaf || n_right < min_leaf {
                        return Err(CustomFitError::Arbor(ArborError::InvalidData {
                            context: "ExactSplitRule::score_feature",
                            reason: format!(
                                "split on feature {feat_u32} violates min_samples_leaf={min_leaf} (n_left={n_left}, n_right={n_right})"
                            ),
                        }));
                    }

                    if choice.score >= ctx.builder.min_split_score {
                        let replace = match best {
                            None => true,
                            Some((bf, bs, bth, bdl)) => {
                                if choice.score != bs {
                                    choice.score > bs
                                } else if feat_u32 != bf {
                                    feat_u32 < bf
                                } else {
                                    match threshold.total_cmp(&bth) {
                                        Ordering::Less => true,
                                        Ordering::Greater => false,
                                        Ordering::Equal => default_left && !bdl,
                                    }
                                }
                            }
                        };
                        if replace {
                            best = Some((feat_u32, choice.score, threshold, default_left));
                        }
                    }
                }
            }

            let Some((best_feat, best_score, best_thresh, best_dl)) = best else {
                continue;
            };

            // Stable order-preserving partition of `active_rows` AND `active_weights`.
            let rows_slice = &mut ws.active_rows[frame.start..frame.start + frame.len];
            let weights_slice = &mut ws.active_weights[frame.start..frame.start + frame.len];
            let mut n_left = 0usize;
            let mut n_right = 0usize;
            let mut lw = 0.0_f64;
            let mut rw = 0.0_f64;
            if ctx.dataset.is_f32() {
                let col_keys = ctx.dataset.col_slice_f32(best_feat as usize);
                let max_left_key = f64_threshold_to_f32_max_left_key(best_thresh);
                for i in 0..frame.len {
                    let r = rows_slice[i];
                    let w = weights_slice[i];
                    let k = col_keys[r as usize];
                    let goes_left = if k == F32_ORDER_KEY_NAN {
                        best_dl
                    } else {
                        max_left_key.is_some_and(|mlk| k <= mlk)
                    };
                    if goes_left {
                        rows_slice[n_left] = r;
                        weights_slice[n_left] = w;
                        lw += w;
                        n_left += 1;
                    } else {
                        ws.scratch_rows[n_right] = r;
                        ws.scratch_weights[n_right] = w;
                        rw += w;
                        n_right += 1;
                    }
                }
            } else {
                let col = ctx.dataset.col_slice_f64(best_feat as usize);
                for i in 0..frame.len {
                    let r = rows_slice[i];
                    let w = weights_slice[i];
                    let v = col[r as usize];
                    let goes_left = if v.is_nan() {
                        best_dl
                    } else {
                        v <= best_thresh
                    };
                    if goes_left {
                        rows_slice[n_left] = r;
                        weights_slice[n_left] = w;
                        lw += w;
                        n_left += 1;
                    } else {
                        ws.scratch_rows[n_right] = r;
                        ws.scratch_weights[n_right] = w;
                        rw += w;
                        n_right += 1;
                    }
                }
            }
            if n_right > 0 {
                rows_slice[n_left..frame.len].copy_from_slice(&ws.scratch_rows[..n_right]);
                weights_slice[n_left..frame.len].copy_from_slice(&ws.scratch_weights[..n_right]);
            }

            if n_left < min_leaf || n_right < min_leaf {
                continue;
            }

            let left_id = ws.build_nodes.len();
            let right_id = left_id + 1;
            if right_id >= ctx.max_nodes {
                return Err(CustomFitError::Arbor(ArborError::InvalidData {
                    context: "ExactCustomForestBuilder",
                    reason: format!(
                        "node count {} exceeded max_nodes {}",
                        right_id + 1,
                        ctx.max_nodes
                    ),
                }));
            }
            let child_depth = frame.depth + 1;
            let left_start = frame.start;
            let right_start = frame.start + n_left;

            let (lg, rg) = match ctx.leaf_targets_f64.as_deref() {
                Some(yt) => {
                    let mut lg = 0.0_f64;
                    for i in left_start..left_start + n_left {
                        lg += ws.active_weights[i] * (yt[ws.active_rows[i] as usize] - ctx.y_bar_0);
                    }
                    let mut rg = 0.0_f64;
                    for i in right_start..right_start + n_right {
                        rg += ws.active_weights[i] * (yt[ws.active_rows[i] as usize] - ctx.y_bar_0);
                    }
                    (lg, rg)
                }
                None => (0.0, 0.0),
            };

            {
                let parent = &mut ws.build_nodes[frame.node_id];
                parent.is_leaf = false;
                parent.is_categorical = false;
                parent.default_left = best_dl;
                parent.feature = best_feat;
                parent.threshold = best_thresh;
                parent.left_child = left_id as u32;
                parent.right_child = right_id as u32;
                parent.gain = best_score;
            }

            ws.build_nodes.push(ExactBuildNode {
                is_leaf: true,
                sum_grad: lg,
                sum_hess: lw,
                sample_count: n_left as u32,
                range_start: left_start,
                range_len: n_left,
                ..ExactBuildNode::default()
            });
            ws.build_nodes.push(ExactBuildNode {
                is_leaf: true,
                sum_grad: rg,
                sum_hess: rw,
                sample_count: n_right as u32,
                range_start: right_start,
                range_len: n_right,
                ..ExactBuildNode::default()
            });

            if n_left <= n_right {
                if can_split(n_right, child_depth, rw) {
                    ws.dfs_stack.push(ExactDfsFrame {
                        node_id: right_id,
                        start: right_start,
                        len: n_right,
                        depth: child_depth,
                    });
                }
                if can_split(n_left, child_depth, lw) {
                    ws.dfs_stack.push(ExactDfsFrame {
                        node_id: left_id,
                        start: left_start,
                        len: n_left,
                        depth: child_depth,
                    });
                }
            } else {
                if can_split(n_left, child_depth, lw) {
                    ws.dfs_stack.push(ExactDfsFrame {
                        node_id: left_id,
                        start: left_start,
                        len: n_left,
                        depth: child_depth,
                    });
                }
                if can_split(n_right, child_depth, rw) {
                    ws.dfs_stack.push(ExactDfsFrame {
                        node_id: right_id,
                        start: right_start,
                        len: n_right,
                        depth: child_depth,
                    });
                }
            }
        }
    }

    // Phase 2: Bottom-up empty-I_2-leaf pruning when honest (depends ONLY on X_{I_2} & sample_weight!).
    let mut honest_zero_weight_root = false;
    if let Some(e_rows) = split.estimation_rows() {
        let nb_nodes = ws.build_nodes.len();
        let mut w_i2_root = 0.0_f64;
        match ctx.weights_f64.as_deref() {
            Some(w_slice) => {
                for &r in e_rows {
                    w_i2_root += w_slice[r as usize];
                }
            }
            None => {
                w_i2_root = e_rows.len() as f64;
            }
        }
        if w_i2_root <= 0.0 {
            honest_zero_weight_root = true;
            ws.build_nodes[0] = ExactBuildNode {
                is_leaf: true,
                sample_count: e_rows.len() as u32,
                sum_hess: 0.0,
                sum_grad: 0.0,
                gain: 0.0,
                ..ExactBuildNode::default()
            };
        } else {
            ws.est_count[..nb_nodes].fill(0);
            ws.est_sum_hess[..nb_nodes].fill(0.0);
            ws.est_sum_grad[..nb_nodes].fill(0.0);

            for &r in e_rows {
                let ru = r as usize;
                let w = ctx.weights_f64.as_deref().map_or(1.0_f64, |ws| ws[ru]);
                if w <= 0.0 {
                    continue;
                }
                let u = route_row_down_exact_build_nodes(&ctx.dataset, &ws.build_nodes, &[], ru);
                ws.est_count[u] += 1;
                ws.est_sum_hess[u] += w;
                if let Some(yt) = ctx.leaf_targets_f64.as_deref() {
                    ws.est_sum_grad[u] += w * (yt[ru] - ctx.y_bar_0);
                }
            }

            for u in (0..nb_nodes).rev() {
                let bn = ws.build_nodes[u];
                if bn.is_leaf {
                    ws.build_nodes[u].sample_count = ws.est_count[u];
                    ws.build_nodes[u].sum_hess = ws.est_sum_hess[u];
                    ws.build_nodes[u].sum_grad = ws.est_sum_grad[u];
                    continue;
                }
                let lc = bn.left_child as usize;
                let rc = bn.right_child as usize;
                let empty_l = ws.est_count[lc] == 0 || ws.est_sum_hess[lc] <= 0.0;
                let empty_r = ws.est_count[rc] == 0 || ws.est_sum_hess[rc] <= 0.0;
                if empty_l && empty_r {
                    ws.est_count[u] = 0;
                    ws.est_sum_hess[u] = 0.0;
                    ws.est_sum_grad[u] = 0.0;
                    ws.build_nodes[u].is_leaf = true;
                    ws.build_nodes[u].gain = 0.0;
                    ws.build_nodes[u].sample_count = 0;
                    ws.build_nodes[u].sum_hess = 0.0;
                    ws.build_nodes[u].sum_grad = 0.0;
                } else if empty_l ^ empty_r {
                    let surv = if empty_l { rc } else { lc };
                    ws.build_nodes[u] = ws.build_nodes[surv];
                    ws.est_count[u] = ws.est_count[surv];
                    ws.est_sum_hess[u] = ws.est_sum_hess[surv];
                    ws.est_sum_grad[u] = ws.est_sum_grad[surv];
                } else {
                    let cnt = ws.est_count[lc] + ws.est_count[rc];
                    let sh = ws.est_sum_hess[lc] + ws.est_sum_hess[rc];
                    let sg = ws.est_sum_grad[lc] + ws.est_sum_grad[rc];
                    ws.est_count[u] = cnt;
                    ws.est_sum_hess[u] = sh;
                    ws.est_sum_grad[u] = sg;
                    ws.build_nodes[u].sample_count = cnt;
                    ws.build_nodes[u].sum_hess = sh;
                    ws.build_nodes[u].sum_grad = sg;
                }
            }
        }
    }

    // Phase 3: Compile to BFS `TreeNode`s & `TreeNodeStat`s.
    let n_trees_f = f64::from(ctx.builder.n_trees);
    let has_leaf_targets = ctx.leaf_targets_f64.is_some();
    let is_honest = split.estimation_rows().is_some();

    ws.bfs_queue.clear();
    ws.bfs_queue.push(ExactBfsEntry {
        build_id: 0,
        parent_bfs: LEAF_NODE_INDEX,
        depth: 0,
    });
    let mut head = 0usize;
    let mut leaf_id_counter = 0u32;

    while head < ws.bfs_queue.len() {
        let entry = ws.bfs_queue[head];
        let bfs_idx = head as u32;
        head += 1;

        let bn = ws.build_nodes[entry.build_id];
        let depth_u8 = entry.depth.min(u32::from(u8::MAX)) as u8;

        let node_val_scaled = if has_leaf_targets {
            let unscaled = if bn.sum_hess > 0.0 {
                canonicalize_f64(ctx.y_bar_0 + bn.sum_grad / bn.sum_hess)
            } else {
                ctx.y_bar_0
            };
            canonicalize_f64(unscaled / n_trees_f)
        } else {
            0.0
        };

        if bn.is_leaf {
            let lid = leaf_id_counter;
            leaf_id_counter += 1;
            if is_honest {
                ws.build_to_bfs_leaf[entry.build_id] = lid;
            } else if ctx.builder.leaf_membership {
                ws.compiled_leaf_ranges.push((bn.range_start, bn.range_len));
            }
            ws.compiled_nodes
                .push(TreeNode::leaf(node_val_scaled, lid, depth_u8));
            ws.compiled_stats.push(TreeNodeStat {
                sum_hess: bn.sum_hess,
                base_value: node_val_scaled,
                split_gain: 0.0,
                sample_count: bn.sample_count,
                parent: entry.parent_bfs,
            });
        } else {
            let lc_bfs = ws.bfs_queue.len() as u32;
            ws.bfs_queue.push(ExactBfsEntry {
                build_id: bn.left_child as usize,
                parent_bfs: bfs_idx,
                depth: entry.depth + 1,
            });
            let rc_bfs = ws.bfs_queue.len() as u32;
            ws.bfs_queue.push(ExactBfsEntry {
                build_id: bn.right_child as usize,
                parent_bfs: bfs_idx,
                depth: entry.depth + 1,
            });
            ws.compiled_tree_mdi[bn.feature as usize] += bn.gain;
            ws.compiled_nodes.push(TreeNode::numerical_split(
                bn.feature,
                bn.threshold,
                lc_bfs,
                rc_bfs,
                bn.default_left,
                depth_u8,
            ));
            ws.compiled_stats.push(TreeNodeStat {
                sum_hess: bn.sum_hess,
                base_value: node_val_scaled,
                split_gain: bn.gain,
                sample_count: bn.sample_count,
                parent: entry.parent_bfs,
            });
        }
    }

    if let Some(e_rows) = split.estimation_rows()
        && ctx.builder.leaf_membership
    {
        if honest_zero_weight_root {
            ws.est_leaf_ids[..e_rows.len()].fill(0);
        } else {
            for (j, &r) in e_rows.iter().enumerate() {
                let u = route_row_down_exact_build_nodes(
                    &ctx.dataset,
                    &ws.build_nodes,
                    &[],
                    r as usize,
                );
                ws.est_leaf_ids[j] = ws.build_to_bfs_leaf[u];
            }
        }
    }

    ws.compiled_num_leaves = leaf_id_counter;
    Ok(())
}

fn materialize_custom_slot<S>(
    ctx: &PreparedCustomContext,
    split: TreeSampleSplit<'_>,
    ws: &CustomWorkerWorkspace<S>,
) -> Result<CustomBuiltSlot> {
    let flat_tree = FlatTree::try_new(
        ctx.dataset.n_cols,
        &ws.compiled_nodes,
        Some(ws.compiled_stats.clone()),
        Vec::new(),
    )?;
    let leaf_membership = if ctx.builder.leaf_membership {
        if let Some(e_rows) = split.estimation_rows() {
            Some(TreeLeafMembership::from_leaf_draws(
                ws.compiled_num_leaves as usize,
                e_rows,
                &ws.est_leaf_ids[..e_rows.len()],
                ctx.weights_f64.as_deref(),
            ))
        } else {
            Some(TreeLeafMembership::from_contiguous_leaf_ranges(
                &ws.compiled_leaf_ranges,
                &ws.active_rows,
                ctx.weights_f64.as_deref(),
            ))
        }
    } else {
        None
    };
    Ok(CustomBuiltSlot {
        flat_tree,
        tree_mdi: ws.compiled_tree_mdi.clone(),
        leaf_membership,
    })
}

/// Reusable zero-allocation workspace for verifying custom [`ExactSplitRule`] hot loops
/// under `CountingAllocator`.
pub struct ExactCustomForestWorkspace<R: ExactSplitRule<Ctx>, Ctx: Sync = ()> {
    ctx: PreparedCustomContext,
    workers: PerThreadScratch<Option<CustomWorkerWorkspace<R::Scratch>>>,
    stamp: Vec<u32>,
    stamp_gen: u32,
    _ctx_marker: PhantomData<fn(&Ctx)>,
}

impl<R: ExactSplitRule<Ctx>, Ctx: Sync> fmt::Debug for ExactCustomForestWorkspace<R, Ctx> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExactCustomForestWorkspace")
            .field("n_trees", &self.ctx.builder.n_trees)
            .field("n_rows", &self.ctx.dataset.n_rows)
            .field("n_cols", &self.ctx.dataset.n_cols)
            .field("num_threads", &self.workers.num_threads())
            .finish()
    }
}

impl<R: ExactSplitRule<()>> ExactCustomForestWorkspace<R, ()> {
    /// Pre-allocates per-worker framework and custom rule scratch buffers for a context-free rule.
    ///
    /// # Errors
    /// Returns [`CustomFitError::Arbor`] on validation failure or [`CustomFitError::Rule`] if
    /// [`ExactSplitRule::make_scratch`] fails.
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        builder: ExactCustomForestBuilder,
        view: RowBlockView<'_>,
        sample_splits: &[TreeSampleSplit<'_>],
        rule: &R,
        sample_weight: Option<WeightSlice<'_>>,
        leaf_targets: Option<&[f64]>,
        max_threads: usize,
        pool: &ThreadPool,
    ) -> core::result::Result<Self, CustomFitError<R::Error>> {
        Self::try_new_with_ctx(
            builder,
            view,
            sample_splits,
            rule,
            sample_weight,
            leaf_targets,
            max_threads,
            pool,
        )
    }

    /// Runs `n_trees` custom-rule tree builds into pre-allocated worker buffers with **zero
    /// per-node / per-threshold heap allocations**, returning total compiled leaves.
    ///
    /// # Errors
    /// Propagates [`CustomFitError::Arbor`] or [`CustomFitError::Rule`].
    pub fn build_trees_zero_alloc(
        &mut self,
        sample_splits: &[TreeSampleSplit<'_>],
        rule: &R,
        pool: &ThreadPool,
    ) -> core::result::Result<usize, CustomFitError<R::Error>> {
        self.build_trees_zero_alloc_with_ctx(sample_splits, rule, &(), pool)
    }
}

impl<Ctx: Sync, R: ExactSplitRule<Ctx>> ExactCustomForestWorkspace<R, Ctx> {
    /// Pre-allocates per-worker framework and custom rule scratch buffers for a context-aware rule.
    ///
    /// # Errors
    /// Returns [`CustomFitError::Arbor`] on validation failure or [`CustomFitError::Rule`] if
    /// [`ExactSplitRule::make_scratch`] fails.
    #[allow(clippy::too_many_arguments)]
    pub fn try_new_with_ctx(
        builder: ExactCustomForestBuilder,
        view: RowBlockView<'_>,
        sample_splits: &[TreeSampleSplit<'_>],
        rule: &R,
        sample_weight: Option<WeightSlice<'_>>,
        leaf_targets: Option<&[f64]>,
        max_threads: usize,
        pool: &ThreadPool,
    ) -> core::result::Result<Self, CustomFitError<R::Error>> {
        let ctx = prepare_custom_fit(
            builder,
            view,
            sample_splits,
            sample_weight,
            leaf_targets,
            pool,
        )?;
        let n_slots = max_threads.max(1);
        let mut init_err: Option<R::Error> = None;
        let workers = PerThreadScratch::try_new_with(n_slots, |_| {
            if init_err.is_some() {
                return None;
            }
            match rule.make_scratch(ctx.max_struct_len) {
                Ok(rs) => Some(CustomWorkerWorkspace::new(&ctx, rs)),
                Err(e) => {
                    init_err = Some(e);
                    None
                }
            }
        })?;
        if let Some(err) = init_err {
            return Err(CustomFitError::Rule(err));
        }
        let stamp = vec![0u32; ctx.dataset.n_rows];
        Ok(Self {
            ctx,
            workers,
            stamp,
            stamp_gen: 0,
            _ctx_marker: PhantomData,
        })
    }

    /// Runs `n_trees` custom-rule tree builds with `&Ctx: Sync` into pre-allocated worker buffers
    /// with **zero per-node / per-threshold heap allocations**, returning total compiled leaves.
    ///
    /// # Errors
    /// Propagates [`CustomFitError::Arbor`] (including invalid/oversized/overlapping
    /// `sample_splits`) or [`CustomFitError::Rule`] (deterministically lowest `tree_idx` error
    /// across thread counts).
    pub fn build_trees_zero_alloc_with_ctx(
        &mut self,
        sample_splits: &[TreeSampleSplit<'_>],
        rule: &R,
        user_ctx: &Ctx,
        pool: &ThreadPool,
    ) -> core::result::Result<usize, CustomFitError<R::Error>> {
        let n_trees = self.ctx.builder.n_trees as usize;
        if sample_splits.len() != n_trees {
            return Err(CustomFitError::Arbor(ArborError::ShapeMismatch {
                context: "sample_splits",
                expected: n_trees,
                actual: sample_splits.len(),
            }));
        }
        let n_rows = self.ctx.dataset.n_rows;
        let max_struct_len = self.ctx.max_struct_len;
        let max_est_len = self.ctx.max_est_len;
        for (t, split) in sample_splits.iter().enumerate() {
            let s_rows = split.structure_rows();
            if s_rows.is_empty() {
                return Err(CustomFitError::Arbor(ArborError::InvalidData {
                    context: "ExactCustomForestWorkspace::build_trees_zero_alloc",
                    reason: format!("tree {t} has empty structure_rows"),
                }));
            }
            if s_rows.len() > max_struct_len {
                return Err(CustomFitError::Arbor(ArborError::InvalidData {
                    context: "ExactCustomForestWorkspace::build_trees_zero_alloc",
                    reason: format!(
                        "tree {t} structure_rows len {} exceeds pre-allocated capacity {max_struct_len}",
                        s_rows.len()
                    ),
                }));
            }
            self.stamp_gen = self.stamp_gen.wrapping_add(1);
            if self.stamp_gen == 0 {
                self.stamp.fill(0);
                self.stamp_gen = 1;
            }
            let gen_tag = self.stamp_gen;
            for &r in s_rows {
                let ru = r as usize;
                if ru >= n_rows {
                    return Err(CustomFitError::Arbor(ArborError::InvalidData {
                        context: "ExactCustomForestWorkspace::build_trees_zero_alloc",
                        reason: format!(
                            "tree {t} structure row {r} out of bounds (n_rows={n_rows})"
                        ),
                    }));
                }
                self.stamp[ru] = gen_tag;
            }
            if let Some(e_rows) = split.estimation_rows() {
                if e_rows.is_empty() {
                    return Err(CustomFitError::Arbor(ArborError::InvalidData {
                        context: "ExactCustomForestWorkspace::build_trees_zero_alloc",
                        reason: format!("tree {t} has empty estimation_rows"),
                    }));
                }
                if e_rows.len() > max_est_len {
                    return Err(CustomFitError::Arbor(ArborError::InvalidData {
                        context: "ExactCustomForestWorkspace::build_trees_zero_alloc",
                        reason: format!(
                            "tree {t} estimation_rows len {} exceeds pre-allocated capacity {max_est_len}",
                            e_rows.len()
                        ),
                    }));
                }
                for &r in e_rows {
                    let ru = r as usize;
                    if ru >= n_rows {
                        return Err(CustomFitError::Arbor(ArborError::InvalidData {
                            context: "ExactCustomForestWorkspace::build_trees_zero_alloc",
                            reason: format!(
                                "tree {t} estimation row {r} out of bounds (n_rows={n_rows})"
                            ),
                        }));
                    }
                    if self.stamp[ru] == gen_tag {
                        return Err(CustomFitError::Arbor(ArborError::InvalidData {
                            context: "ExactCustomForestWorkspace::build_trees_zero_alloc",
                            reason: format!(
                                "tree {t} row {r} appears in both structure_rows and estimation_rows"
                            ),
                        }));
                    }
                }
            }
        }
        let master_rng = Xoshiro256PlusPlus::from_seed(self.ctx.builder.determinism.seed);
        let ctx = &self.ctx;
        let min_failed = AtomicUsize::new(usize::MAX);
        let best_err: Mutex<Option<(usize, CustomFitError<R::Error>)>> = Mutex::new(None);
        let total_leaves = AtomicUsize::new(0);

        self.workers
            .for_each_dynamic(pool, n_trees, 1, |_tid, ws_opt, tree_range| {
                let Some(ws) = ws_opt.as_mut() else {
                    return;
                };
                for t in tree_range {
                    if t >= min_failed.load(AtomicOrdering::Acquire) {
                        return;
                    }
                    match build_custom_tree_into_ws(
                        ctx,
                        t,
                        sample_splits[t],
                        rule,
                        user_ctx,
                        &master_rng,
                        ws,
                    ) {
                        Ok(()) => {
                            total_leaves.fetch_add(
                                ws.compiled_num_leaves as usize,
                                AtomicOrdering::Relaxed,
                            );
                        }
                        Err(e) => {
                            min_failed.fetch_min(t, AtomicOrdering::AcqRel);
                            let mut guard = best_err
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            let replace = match &*guard {
                                None => true,
                                Some((bt, _)) => t < *bt,
                            };
                            if replace {
                                *guard = Some((t, e));
                            }
                            return;
                        }
                    }
                }
            })?;

        if let Some((_, err)) = best_err
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
        {
            return Err(err);
        }
        Ok(total_leaves.load(AtomicOrdering::Relaxed))
    }
}

/// Fitted forest produced by [`ExactCustomForestBuilder`].
#[derive(Clone, Debug)]
pub struct FittedExactCustomForest {
    builder: ExactCustomForestBuilder,
    ensemble: TreeEnsemble,
    feature_importances: Vec<f64>,
    leaf_membership: Option<ForestLeafMembership>,
    group_provenance: Option<TreeGroupProvenance>,
}

impl FittedExactCustomForest {
    /// Returns the builder configuration used to fit this forest.
    #[inline]
    pub fn config(&self) -> &ExactCustomForestBuilder {
        &self.builder
    }

    /// Returns the underlying [`TreeEnsemble`] (`PostTransform::Identity`).
    #[inline]
    pub fn ensemble(&self) -> &TreeEnsemble {
        &self.ensemble
    }

    /// Consumes `self`, returning the underlying [`TreeEnsemble`].
    #[inline]
    pub fn into_ensemble(self) -> TreeEnsemble {
        self.ensemble
    }

    /// Consumes `self`, returning `(ensemble, leaf_membership, feature_importances)` without
    /// cloning CSR membership buffers.
    #[inline]
    pub fn into_parts(self) -> (TreeEnsemble, Option<ForestLeafMembership>, Vec<f64>) {
        (
            self.ensemble,
            self.leaf_membership,
            self.feature_importances,
        )
    }

    /// Number of input features expected at inference.
    #[inline]
    pub fn n_features(&self) -> usize {
        self.ensemble.n_features()
    }

    /// Number of trees in the forest.
    #[inline]
    pub fn num_trees(&self) -> usize {
        self.ensemble.num_trees()
    }

    /// Normalized split-score feature importances summing to `1.0` (or all `0.0` for stumps).
    #[inline]
    pub fn feature_importances(&self) -> &[f64] {
        &self.feature_importances
    }

    /// Returns compact CSR leaf membership when `leaf_membership == true`.
    #[inline]
    pub fn leaf_membership(&self) -> Option<&ForestLeafMembership> {
        self.leaf_membership.as_ref()
    }

    /// Returns paired half-sample group provenance when fitted from a paired [`TreeSamplePlan`].
    #[inline]
    pub fn group_provenance(&self) -> Option<&TreeGroupProvenance> {
        self.group_provenance.as_ref()
    }

    /// Predicts a single `f32` row.
    ///
    /// # Errors
    /// Propagates any shape or invalid-float error from [`TreeEnsemble::predict_row_f32`].
    #[inline]
    pub fn predict_row_f32(&self, row: &[f32]) -> Result<f64> {
        self.ensemble.predict_row_f32(row)
    }

    /// Predicts a single `f64` row.
    ///
    /// # Errors
    /// Propagates any shape or invalid-float error from [`TreeEnsemble::predict_row_f64`].
    #[inline]
    pub fn predict_row_f64(&self, row: &[f64]) -> Result<f64> {
        self.ensemble.predict_row_f64(row)
    }

    /// Predicts all rows of `view`, allocating the output vector.
    ///
    /// # Errors
    /// Propagates any shape, invalid-float, or pool error.
    pub fn predict_block(&self, view: RowBlockView<'_>) -> Result<Vec<f64>> {
        if self.builder.parallelism.num_threads == Some(1)
            || !self
                .ensemble
                .would_parallelize_predict(view.n_rows(), 0..self.ensemble.num_trees())
        {
            let mut out = vec![0.0_f64; view.n_rows()];
            self.ensemble
                .predict_block_seq_into(view, false, &mut out)?;
            Ok(out)
        } else {
            let pool = ThreadPool::from_config_cached(&self.builder.parallelism)?;
            self.ensemble.predict_block(view, false, &pool)
        }
    }

    /// Zero-allocation parallel batch prediction into `out` (`len == view.n_rows()`).
    ///
    /// # Errors
    /// Propagates any shape or invalid-float error from [`TreeEnsemble::predict_block_into`].
    pub fn predict_block_into(
        &self,
        view: RowBlockView<'_>,
        out: &mut [f64],
        pool: &ThreadPool,
    ) -> Result<()> {
        self.ensemble.predict_block_into(view, false, out, pool)
    }

    /// Pool-free sequential batch prediction over any [`RowBlockView`] into `out`.
    ///
    /// # Errors
    /// Propagates any shape or invalid-float error from [`TreeEnsemble::predict_block_seq_into`].
    pub fn predict_block_seq_into(&self, view: RowBlockView<'_>, out: &mut [f64]) -> Result<()> {
        self.ensemble.predict_block_seq_into(view, false, out)
    }

    /// Pool-free sequential batch prediction over a dense row-major `f32` matrix view.
    ///
    /// # Errors
    /// Propagates any shape or invalid-float error.
    pub fn predict_row_major_f32_seq_into(
        &self,
        view: RowMajorView<'_, f32>,
        out: &mut [f64],
    ) -> Result<()> {
        self.ensemble
            .predict_row_major_f32_seq_into(view, false, out)
    }

    /// Pool-free sequential batch prediction over a dense row-major `f64` matrix view.
    ///
    /// # Errors
    /// Propagates any shape or invalid-float error.
    pub fn predict_row_major_f64_seq_into(
        &self,
        view: RowMajorView<'_, f64>,
        out: &mut [f64],
    ) -> Result<()> {
        self.ensemble
            .predict_row_major_f64_seq_into(view, false, out)
    }

    /// Pool-free sequential batch prediction over a column-major `f32` matrix view.
    ///
    /// # Errors
    /// Propagates any shape or invalid-float error.
    pub fn predict_col_major_f32_seq_into(
        &self,
        view: ColMajorView<'_, f32>,
        out: &mut [f64],
    ) -> Result<()> {
        self.ensemble
            .predict_col_major_f32_seq_into(view, false, out)
    }

    /// Pool-free sequential batch prediction over a column-major `f64` matrix view.
    ///
    /// # Errors
    /// Propagates any shape or invalid-float error.
    pub fn predict_col_major_f64_seq_into(
        &self,
        view: ColMajorView<'_, f64>,
        out: &mut [f64],
    ) -> Result<()> {
        self.ensemble
            .predict_col_major_f64_seq_into(view, false, out)
    }

    /// Pool-free sequential batch prediction over a CSR `f32` matrix view.
    ///
    /// # Errors
    /// Propagates any shape or invalid-float error.
    pub fn predict_csr_f32_seq_into(&self, view: CsrView<'_, f32>, out: &mut [f64]) -> Result<()> {
        self.ensemble.predict_csr_f32_seq_into(view, false, out)
    }

    /// Pool-free sequential batch prediction over a CSR `f64` matrix view.
    ///
    /// # Errors
    /// Propagates any shape or invalid-float error.
    pub fn predict_csr_f64_seq_into(&self, view: CsrView<'_, f64>, out: &mut [f64]) -> Result<()> {
        self.ensemble.predict_csr_f64_seq_into(view, false, out)
    }

    /// Evaluates dense forest kernel weights $\alpha_i(x)$ for a single `f32` row into `out`.
    ///
    /// # Errors
    /// Returns [`ArborError::InvalidConfig`] if `leaf_membership == false`, or shape/float errors.
    pub fn kernel_weights_row_f32_into(&self, row: &[f32], out: &mut [f64]) -> Result<()> {
        eval_kernel_weights_row_into(
            &self.ensemble,
            1,
            self.leaf_membership.as_ref(),
            row,
            out,
            "FittedExactCustomForest::kernel_weights_row_f32_into",
        )
    }

    /// Evaluates dense forest kernel weights $\alpha_i(x)$ for a single `f64` row into `out`.
    ///
    /// # Errors
    /// Returns [`ArborError::InvalidConfig`] if `leaf_membership == false`, or shape/float errors.
    pub fn kernel_weights_row_f64_into(&self, row: &[f64], out: &mut [f64]) -> Result<()> {
        eval_kernel_weights_row_into(
            &self.ensemble,
            1,
            self.leaf_membership.as_ref(),
            row,
            out,
            "FittedExactCustomForest::kernel_weights_row_f64_into",
        )
    }

    /// Evaluates sparse CSR kernel weights for all query rows in `view`.
    ///
    /// # Errors
    /// Returns [`ArborError::InvalidConfig`] if `leaf_membership == false`, or shape/float errors.
    pub fn kernel_weights_block(&self, view: RowBlockView<'_>) -> Result<SparseKernelWeights> {
        let work = view.n_rows().saturating_mul(self.ensemble.num_trees());
        if self.leaf_membership.is_none()
            || view.n_rows() <= 1
            || self.builder.parallelism.num_threads == Some(1)
            || work < PARALLEL_KERNEL_MIN_WORK
        {
            eval_kernel_weights_block(
                &self.ensemble,
                1,
                self.leaf_membership.as_ref(),
                view,
                None,
                "FittedExactCustomForest::kernel_weights_block",
            )
        } else {
            let pool = ThreadPool::from_config_cached(&self.builder.parallelism)?;
            self.kernel_weights_block_with_pool(view, &pool)
        }
    }

    /// Evaluates sparse CSR kernel weights for all query rows in `view` using `pool`.
    ///
    /// # Errors
    /// Returns [`ArborError::InvalidConfig`] if `leaf_membership == false`, or shape/float errors.
    pub fn kernel_weights_block_with_pool(
        &self,
        view: RowBlockView<'_>,
        pool: &ThreadPool,
    ) -> Result<SparseKernelWeights> {
        eval_kernel_weights_block(
            &self.ensemble,
            1,
            self.leaf_membership.as_ref(),
            view,
            Some(pool),
            "FittedExactCustomForest::kernel_weights_block_with_pool",
        )
    }

    /// Pool-free sequential sparse CSR kernel weight evaluation over `view`.
    ///
    /// # Errors
    /// Returns [`ArborError::InvalidConfig`] if `leaf_membership == false`, or shape/float errors.
    pub fn kernel_weights_block_seq(&self, view: RowBlockView<'_>) -> Result<SparseKernelWeights> {
        eval_kernel_weights_block(
            &self.ensemble,
            1,
            self.leaf_membership.as_ref(),
            view,
            None,
            "FittedExactCustomForest::kernel_weights_block_seq",
        )
    }

    /// Pre-allocates a reusable [`KernelWeightsWorkspace`] sized for this model's leaf
    /// membership, up to `max_query_rows` queries, and `max_threads` worker threads.
    ///
    /// # Errors
    /// Returns [`ArborError::InvalidConfig`] if `leaf_membership == false` or `max_threads == 0`.
    pub fn allocate_kernel_weights_workspace(
        &self,
        max_query_rows: usize,
        max_threads: usize,
    ) -> Result<KernelWeightsWorkspace> {
        allocate_kernel_weights_workspace_for(
            self.leaf_membership.as_ref(),
            max_query_rows,
            max_threads,
        )
    }

    /// Evaluates sparse CSR kernel weights into reusable `out` using pre-allocated `workspace`
    /// and `pool` with zero heap allocations.
    ///
    /// # Errors
    /// Fails closed on missing `leaf_membership`, workspace mismatch, shape, or float errors.
    pub fn kernel_weights_block_with_workspace_into(
        &self,
        view: RowBlockView<'_>,
        workspace: &mut KernelWeightsWorkspace,
        out: &mut SparseKernelWeights,
        pool: &ThreadPool,
    ) -> Result<()> {
        eval_kernel_weights_block_with_workspace_into(
            &self.ensemble,
            1,
            self.leaf_membership.as_ref(),
            view,
            workspace,
            out,
            Some(pool),
            "FittedExactCustomForest::kernel_weights_block_with_workspace_into",
        )
    }

    /// Pool-free sequential sparse CSR kernel weight evaluation into reusable `out` using
    /// pre-allocated `workspace` with zero heap allocations.
    ///
    /// # Errors
    /// Fails closed on missing `leaf_membership`, workspace mismatch, shape, or float errors.
    pub fn kernel_weights_block_seq_with_workspace_into(
        &self,
        view: RowBlockView<'_>,
        workspace: &mut KernelWeightsWorkspace,
        out: &mut SparseKernelWeights,
    ) -> Result<()> {
        eval_kernel_weights_block_with_workspace_into(
            &self.ensemble,
            1,
            self.leaf_membership.as_ref(),
            view,
            workspace,
            out,
            None,
            "FittedExactCustomForest::kernel_weights_block_seq_with_workspace_into",
        )
    }

    /// Evaluates sparse CSR kernel weights in parallel over `pool` into reusable `out` without
    /// requiring an explicit [`KernelWeightsWorkspace`].
    ///
    /// # Errors
    /// Fails closed on missing `leaf_membership`, shape, or float errors.
    pub fn kernel_weights_block_into(
        &self,
        view: RowBlockView<'_>,
        out: &mut SparseKernelWeights,
        pool: &ThreadPool,
    ) -> Result<()> {
        eval_kernel_weights_block_into(
            &self.ensemble,
            1,
            self.leaf_membership.as_ref(),
            view,
            out,
            Some(pool),
            "FittedExactCustomForest::kernel_weights_block_into",
        )
    }

    /// Pool-free sequential sparse CSR kernel weight evaluation into reusable `out` without
    /// requiring an explicit [`KernelWeightsWorkspace`].
    ///
    /// # Errors
    /// Fails closed on missing `leaf_membership`, shape, or float errors.
    pub fn kernel_weights_block_seq_into(
        &self,
        view: RowBlockView<'_>,
        out: &mut SparseKernelWeights,
    ) -> Result<()> {
        eval_kernel_weights_block_into(
            &self.ensemble,
            1,
            self.leaf_membership.as_ref(),
            view,
            out,
            None,
            "FittedExactCustomForest::kernel_weights_block_seq_into",
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32_order_key_bijection_monotonicity_and_threshold_cutoff_exact() {
        let mut vals = vec![
            -f32::MAX,
            -1.0e38_f32,
            -1.0_f32 - f32::EPSILON,
            -1.0_f32,
            -f32::MIN_POSITIVE,
            -f32::from_bits(2),
            -f32::from_bits(1),
            -0.0_f32,
            0.0_f32,
            f32::from_bits(1),
            f32::from_bits(2),
            f32::MIN_POSITIVE,
            1.0_f32,
            f32::from_bits(1.0_f32.to_bits() + 1),
            f32::from_bits(1.0_f32.to_bits() + 2),
            1.0e38_f32,
            f32::from_bits(f32::MAX.to_bits() - 1),
            f32::MAX,
        ];
        // Canonical -0.0 == +0.0 key.
        assert_eq!(f32_to_order_key(-0.0_f32), F32_ORDER_KEY_ZERO);
        assert_eq!(f32_to_order_key(0.0_f32), F32_ORDER_KEY_ZERO);
        assert_eq!(f32_to_order_key(f32::NAN), F32_ORDER_KEY_NAN);
        assert_eq!(f32_to_order_key(f32::MAX), F32_ORDER_KEY_MAX_FINITE);
        assert!(order_key_to_f64(F32_ORDER_KEY_NAN).is_nan());

        // Strict roundtrip & monotonicity on canonical finite values.
        vals.retain(|v| !v.is_sign_negative() || *v != 0.0);
        for (i, &v) in vals.iter().enumerate() {
            let k = f32_to_order_key(v);
            assert!(k < F32_ORDER_KEY_NAN);
            let decoded = order_key_to_f32(k);
            assert_eq!(
                decoded.to_bits(),
                (if v == 0.0 { 0.0 } else { v }).to_bits()
            );
            assert_eq!(
                order_key_to_f64(k).to_bits(),
                canonicalize_f64(f64::from(v)).to_bits()
            );
            if i > 0 {
                let prev_k = f32_to_order_key(vals[i - 1]);
                assert!(prev_k < k, "order broken between {} and {}", vals[i - 1], v);
            }
        }

        // Verify f64_threshold_to_f32_max_left_key matches `f64::from(v) <= thr` for EVERY pair's midpoint
        // plus extreme f64 thresholds (-f64::MAX, f64::MAX, f64::INFINITY, +/-0.0, sub-f32 midpoints).
        let mut thresholds = vec![
            -f64::MAX,
            f64::from(-f32::MAX).next_down(),
            f64::from(-f32::MAX),
            -1.0e-50,
            -0.0_f64,
            0.0_f64,
            1.0e-50,
            f64::from(f32::MAX),
            f64::from(f32::MAX).next_up(),
            f64::MAX,
            f64::INFINITY,
        ];
        for pair in vals.windows(2) {
            thresholds.push(safe_upper_bound_midpoint(
                f64::from(pair[0]),
                f64::from(pair[1]),
            ));
        }
        for thr in thresholds {
            let cutoff = f64_threshold_to_f32_max_left_key(thr);
            for &v in &vals {
                let k = f32_to_order_key(v);
                let expected = f64::from(v) <= thr;
                let actual = cutoff.is_some_and(|mlk| k <= mlk);
                assert_eq!(
                    actual, expected,
                    "threshold {thr:e} vs f32 {v:e}: actual={actual} expected={expected}"
                );
            }
        }
    }

    #[test]
    fn sort_packed_u64_by_hi32_matches_unstable_across_all_size_regimes() {
        let mut rng = Xoshiro256PlusPlus::from_seed(0x5047_u64);
        for &n in &[1usize, 17, 255, 256, 700, 2_047, 2_048, 4_500] {
            let mut src = Vec::with_capacity(n);
            for i in 0..n {
                // Mix heavy ties, negative floats, subnormals, and wide exponents.
                let v: f32 = match i % 7 {
                    0 => -0.0_f32,
                    1 => 0.0_f32,
                    2 => -f32::from_bits(1 + (i as u32 % 5)),
                    3 => f32::from_bits(1 + (i as u32 % 5)),
                    4 => (rng.next_f64() * 2.0 - 1.0) as f32 * 1.0e30_f32,
                    _ => (rng.next_f64() * 20.0 - 10.0) as f32,
                };
                let k = f32_to_order_key(v);
                src.push((u64::from(k) << 32) | (i as u64));
            }
            let mut oracle = src.clone();
            oracle.sort_unstable();

            let mut tmp = vec![0u64; n];
            let sorted = sort_packed_u64_by_hi32(&mut src, &mut tmp);
            assert_eq!(sorted, oracle.as_slice(), "mismatch at n={n}");
        }
    }

    #[test]
    fn exact_mse_subnormal_targets_tiebreak_matches_general_oracle() {
        use crate::impurity::mse_split_gain;
        use crate::{CartConfig, CartRegressor, ForestFitOptions, SplitStrategy};

        // 4-row unweighted dataset with ~5e-162 targets whose exact MSE split gains are
        // positive IEEE-754 subnormals (~2 * 2^-1074). In the reverse scan over cuts:
        // - g = 2 (x <= 3.5, w_l = 3, w_r = 1) has larger |num| than g = 0 (x <= 1.5, w_l = 1, w_r = 3),
        //   yet both round to the exact same subnormal `mse_split_gain`.
        // - Without the `floor >= 1e-290` guard, `(gain * raw_scale) * (1.0 - 1e-11)` rounds
        //   back unchanged in subnormal arithmetic and skips the smaller-threshold tie winner g = 0.
        let y = [
            -4.97e-162_f64,
            4.97e-162_f64,
            -5.828e-162_f64,
            5.828e-162_f64,
        ];
        let x_f64 = [1.0_f64, 2.0_f64, 3.0_f64, 4.0_f64];
        let x_f32 = [1.0_f32, 2.0_f32, 3.0_f32, 4.0_f32];

        let n = y.len();
        let w_p = n as f64;
        let inv_w_root = 1.0 / w_p;

        // Brute-force general MSE split oracle (strictly lower threshold wins on exact gain tie).
        let oracle_best_1d = |col: &[f64]| -> (f64, f64) {
            let mut order: Vec<usize> = (0..col.len()).collect();
            order.sort_by(|&a, &b| col[a].total_cmp(&col[b]));
            let mut best: Option<(f64, f64)> = None;
            for cut in 0..col.len() - 1 {
                let v_l = col[order[cut]];
                let v_r = col[order[cut + 1]];
                if v_l == v_r {
                    continue;
                }
                let s_l: f64 = order[..=cut].iter().map(|&i| y[i]).sum();
                let s_r: f64 = order[cut + 1..].iter().map(|&i| y[i]).sum();
                let w_l = (cut + 1) as f64;
                let w_r = (col.len() - cut - 1) as f64;
                let gain = mse_split_gain(s_l, w_l, s_r, w_r, w_p, inv_w_root);
                let thr = safe_upper_bound_midpoint(v_l, v_r);
                let better = match best {
                    None => gain > 0.0,
                    Some((bg, bt)) => gain > bg || (gain == bg && thr < bt),
                };
                if better {
                    best = Some((gain, thr));
                }
            }
            best.expect("expected at least one positive-gain split")
        };

        let g0 = mse_split_gain(y[0], 1.0, y[1] + y[2] + y[3], 3.0, w_p, inv_w_root);
        let g1 = mse_split_gain(y[0] + y[1], 2.0, y[2] + y[3], 2.0, w_p, inv_w_root);
        let g2 = mse_split_gain(y[0] + y[1] + y[2], 3.0, y[3], 1.0, w_p, inv_w_root);
        assert!(
            g0 > 0.0 && g0 < f64::MIN_POSITIVE,
            "g0 must be subnormal: {g0:e}"
        );
        assert_eq!(
            g0.to_bits(),
            g2.to_bits(),
            "g0 and g2 must tie in subnormals"
        );
        assert_eq!(g1, 0.0);

        // Confirm this input triggers the unguarded subnormal filter corner (`lhs_0 < rhs_2`).
        let raw_scale = w_p / inv_w_root;
        let unguarded_thresh = (g2 * raw_scale) * (1.0 - 1e-11);
        let num0 = y[0] * 3.0 - (y[1] + y[2] + y[3]) * 1.0;
        let abs_sum: f64 = y.iter().map(|v| v.abs()).sum();
        let err_bound = 16.0 * f64::EPSILON * abs_sum * w_p;
        let lhs0 = (num0.abs() + err_bound) * (num0.abs() + err_bound);
        let rhs2 = unguarded_thresh * (1.0 * 3.0);
        assert!(
            lhs0 < rhs2,
            "test precondition failed: lhs0={lhs0:e} must be < rhs2={rhs2:e}"
        );

        let (oracle_gain, oracle_thr) = oracle_best_1d(&x_f64);
        assert_eq!(oracle_gain.to_bits(), g0.to_bits());
        assert_eq!(oracle_thr.to_bits(), 1.5_f64.to_bits());

        let cfg = CartConfig {
            max_depth: Some(1),
            min_samples_split: 2,
            min_samples_leaf: 1,
            min_impurity_decrease: 0.0,
            split_strategy: SplitStrategy::Exact,
            parallelism: ParallelismConfig::new().with_threads(1),
            ..CartConfig::default()
        };

        // 1. Single-feature f32 and f64 exact paths (`update_local_scalar_best` guard).
        for is_f32 in [true, false] {
            let fitted = if is_f32 {
                let view = RowBlockView::RowMajorF32(RowMajorView::try_new(&x_f32, n, 1).unwrap());
                CartRegressor::new(cfg)
                    .unwrap()
                    .fit_block_f64(view, &y, ForestFitOptions::default())
                    .unwrap()
            } else {
                let view = RowBlockView::RowMajorF64(RowMajorView::try_new(&x_f64, n, 1).unwrap());
                CartRegressor::new(cfg)
                    .unwrap()
                    .fit_block_f64(view, &y, ForestFitOptions::default())
                    .unwrap()
            };
            let tree = &fitted.ensemble().flat_trees().unwrap()[0];
            let root = tree.nodes()[0];
            assert!(!root.is_leaf(), "expected split (is_f32={is_f32})");
            assert_eq!(root.feature, 0);
            assert_eq!(
                root.threshold_or_value.to_bits(),
                oracle_thr.to_bits(),
                "threshold mismatch on subnormal tie (is_f32={is_f32}): got {}, expected {}",
                root.threshold_or_value,
                oracle_thr
            );
            let root_gain = tree.stats().unwrap()[0].split_gain;
            assert_eq!(root_gain.to_bits(), oracle_gain.to_bits());
            assert_eq!(fitted.feature_importances(), &[1.0]);
        }

        // 2. Subnormal `min_impurity_decrease = 2^-1074` exercises the initial
        //    `floor = prev_best_gain.max(min_imp)` guard in both f32 and f64 exact evaluators.
        let cfg_subnormal_min_imp = CartConfig {
            min_impurity_decrease: f64::from_bits(1),
            ..cfg
        };
        for is_f32 in [true, false] {
            let fitted = if is_f32 {
                let view = RowBlockView::RowMajorF32(RowMajorView::try_new(&x_f32, n, 1).unwrap());
                CartRegressor::new(cfg_subnormal_min_imp)
                    .unwrap()
                    .fit_block_f64(view, &y, ForestFitOptions::default())
                    .unwrap()
            } else {
                let view = RowBlockView::RowMajorF64(RowMajorView::try_new(&x_f64, n, 1).unwrap());
                CartRegressor::new(cfg_subnormal_min_imp)
                    .unwrap()
                    .fit_block_f64(view, &y, ForestFitOptions::default())
                    .unwrap()
            };
            let tree = &fitted.ensemble().flat_trees().unwrap()[0];
            let root = tree.nodes()[0];
            assert!(
                !root.is_leaf(),
                "expected split with subnormal min_imp (is_f32={is_f32})"
            );
            assert_eq!(root.threshold_or_value.to_bits(), oracle_thr.to_bits());
            assert_eq!(
                tree.stats().unwrap()[0].split_gain.to_bits(),
                oracle_gain.to_bits()
            );
            assert_eq!(fitted.feature_importances(), &[1.0]);
        }
    }

    #[test]
    fn work_proportional_cart_thread_sizing_monotonicity_and_bounds() {
        // 1. Verify `exact_feature_sort_work` is strictly non-decreasing across all `m`
        //    including the 255->256 and 2047->2048 radix transitions.
        for is_f32 in [true, false] {
            for use_presort in [false, true] {
                let mut prev = 0usize;
                for m in 1..=4_096 {
                    let w = exact_feature_sort_work(is_f32, 4_096, m, use_presort);
                    assert!(
                        w >= prev,
                        "non-monotone sort work at m={m} (is_f32={is_f32}, presort={use_presort}): {w} < {prev}"
                    );
                    prev = w;
                }
            }
        }

        let pool1 = ThreadPool::new(1).unwrap();
        let make_spec = || ForestTrainSpec {
            n_trees: 1,
            max_depth: 8,
            min_samples_split: 2,
            min_samples_leaf: 1,
            max_features: MaxFeatures::All,
            min_impurity_decrease: 0.0,
            bootstrap: false,
            max_samples: None,
            oob_score: false,
            cut_selection: crate::impurity::CutSelection::Best,
            grad_hess_precision: GradHessPrecision::F64,
            honesty: None,
            paired_group_size: None,
            leaf_membership: false,
            soft_binary_targets: false,
            zero_gain_balanced_tiebreak: false,
            determinism: DeterminismConfig::default(),
        };

        // 2. Smoke dataset (512 x 12 regression) stays inline (`max_exact_cart_threads == 1`).
        {
            let x: Vec<f32> = (0..(512 * 12)).map(|i| (i % 97) as f32).collect();
            let y: Vec<f64> = (0..512).map(|i| i as f64).collect();
            let v = RowMajorView::try_new(&x, 512, 12).unwrap();
            let ctx = build_exact_shared_context(
                RowBlockView::RowMajorF32(v),
                None,
                FloatSlice::from_f64(&y),
                None,
                None,
                ForestTaskInit::Regression,
                make_spec(),
                &pool1,
            )
            .unwrap();
            assert_eq!(max_exact_cart_threads(&ctx, 14), 1);
            assert_eq!(max_exact_cart_threads(&ctx, 72), 1);
        }

        // 3. `p = 8, n = 4096` regression activates all 8 feature threads at root on T >= 8,
        //    tapers smoothly on smaller nodes, and never exceeds `max_exact_cart_threads`.
        {
            let x: Vec<f32> = (0..(4_096 * 8)).map(|i| ((i * 7) % 509) as f32).collect();
            let y: Vec<f64> = (0..4_096).map(|i| (i % 31) as f64).collect();
            let v = RowMajorView::try_new(&x, 4_096, 8).unwrap();
            let ctx = build_exact_shared_context(
                RowBlockView::RowMajorF32(v),
                None,
                FloatSlice::from_f64(&y),
                None,
                None,
                ForestTaskInit::Regression,
                make_spec(),
                &pool1,
            )
            .unwrap();
            let cap14 = max_exact_cart_threads(&ctx, 14);
            assert_eq!(cap14, 8);
            assert_eq!(exact_cart_node_threads(&ctx, 14, 4_096, 4_096, true), 8);
            assert!(exact_cart_node_threads(&ctx, 14, 1_024, 1_024, true) < 8);
            assert_eq!(exact_cart_node_threads(&ctx, 14, 128, 128, false), 1);
            for m in [1usize, 64, 255, 256, 511, 512, 1_024, 2_048, 4_096] {
                let use_presort = ctx.dataset.can_use_presort_for_node(m, true);
                assert!(exact_cart_node_threads(&ctx, 14, m, m, use_presort) <= cap14);
            }
        }

        // 4. `p = 76, n = 800, K = 4, EntropyLn` exercises `active_t = 72 > 64` (zero 64-cap truncation).
        {
            let x: Vec<f32> = (0..(800 * 76)).map(|i| ((i * 13) % 251) as f32).collect();
            let y: Vec<f64> = (0..800).map(|i| (i % 4) as f64).collect();
            let v = RowMajorView::try_new(&x, 800, 76).unwrap();
            let ctx = build_exact_shared_context(
                RowBlockView::RowMajorF32(v),
                None,
                FloatSlice::from_f64(&y),
                None,
                None,
                ForestTaskInit::Classification(ClassificationCriterion::EntropyLn),
                make_spec(),
                &pool1,
            )
            .unwrap();
            let cap72 = max_exact_cart_threads(&ctx, 72);
            assert_eq!(cap72, 72);
            assert_eq!(exact_cart_node_threads(&ctx, 72, 800, 800, true), 72);
        }
    }
}
