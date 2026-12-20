//! Shared continuous `f64` exact split-finding engine backing:
//!
//! 1. **Built-in Exact Numeric & Categorical Splitting** ([`SplitStrategy::Exact`](crate::SplitStrategy::Exact)
//!    and [`ExactForestWorkspace`]): continuous `f64` split search with hybrid presort / L1d
//!    per-node sorting, tie grouping, subtraction-free suffix accumulation, overflow-safe midpoint
//!    thresholds, exact `NaN` routing, raw categorical splitting, honesty, and zero-allocation
//!    workspaces.
//! 2. **Domain-Neutral Custom Split Rules** ([`ExactSplitRule`], [`ExactCustomForestBuilder`],
//!    [`FittedExactCustomForest`], [`ExactCustomForestWorkspace`], [`TreeSampleSplit`],
//!    [`CustomFitError`]): statically dispatched, zero-allocation custom numerical split scoring
//!    over externally supplied `(structure, estimation)` sample plans with deterministic lowest-tree
//!    error propagation and zero estimation-sample leakage.

use core::cmp::Ordering;
use core::fmt;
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
use crate::config::{ClassificationCriterion, HonestConfig, MAX_FOREST_DEPTH, MaxFeatures};
use crate::impurity::{
    ForestTask, MAX_RAW_CAT_BITSET_ID, MIN_SPLIT_GAIN_EPS, binary_node_impurity, bitset_contains,
    eval_multiclass_gain, eval_scalar_gain, multiclass_node_impurity,
    prepare_classification_targets, prepare_regression_targets,
};
use crate::membership::{
    ForestLeafMembership, PARALLEL_KERNEL_MIN_WORK, SparseKernelWeights, TreeLeafMembership,
    eval_kernel_weights_block, eval_kernel_weights_row_into,
};

/// Maximum memory budget (`128 MiB`) for upfront shared column presort indices.
const MAX_PRESORT_BYTES: usize = 128 * 1024 * 1024;

/// Minimum dataset row count before upfront shared presort indices are materialized.
const MIN_PRESORT_ROWS: usize = 64;

/// Minimum `(rows * trees)` work units before convenience allocating predict methods spawn a pool.
const CONVENIENCE_PARALLEL_PREDICT_WORK: usize = 8_192;

/// Maximum stack-allocated worker slots for parallel CART exact feature evaluation.
const MAX_CART_WORKERS: usize = 64;

// ============================================================================
// Shared ExactDataset & Hybrid Presort / L1d Per-Node Extraction
// ============================================================================

#[derive(Clone, Copy, Debug, Default)]
struct ValPos {
    val: f64,
    local_pos: u32,
}

/// Column-major continuous `f64` dataset with optional shared presorted finite row indices.
#[derive(Clone, Debug)]
pub(crate) struct ExactDataset {
    n_rows: usize,
    n_cols: usize,
    feature_kinds: Vec<FeatureKind>,
    /// Column-major canonicalized `f64` values `[col * n_rows + row]`.
    col_values: Vec<f64>,
    /// Per-column raw categorical codes (`u32::MAX` for missing); `None` for numerical columns.
    cat_codes: Vec<Option<Vec<u32>>>,
    /// Per-column flag indicating whether at least one `NaN` occurs in the column.
    has_missing_col: Vec<bool>,
    /// Indices of columns with at least two distinct values (including `NaN` vs finite).
    non_trivial_features: Vec<u32>,
    /// Shared presorted finite row indices across numerical columns (empty when disabled).
    presorted_finite_rows: Vec<u32>,
    /// Per-column offsets (`len == n_cols + 1`) into `presorted_finite_rows` (empty when disabled).
    presorted_offsets: Vec<usize>,
    /// Maximum categorical cardinality across all categorical columns (`0` if none).
    max_cat_cardinality: usize,
}

impl ExactDataset {
    /// Materializes a validated column-major continuous dataset from any [`RowBlockView`].
    pub(crate) fn from_block(
        view: RowBlockView<'_>,
        feature_kinds: Option<&[FeatureKind]>,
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
        let mut col_values = vec![0.0_f64; total_cells];

        match view {
            RowBlockView::RowMajorF32(v) => {
                let data = v.data();
                for r in 0..n_rows {
                    let row = &data[r * n_cols..(r + 1) * n_cols];
                    for c in 0..n_cols {
                        col_values[c * n_rows + r] = canonicalize_f64(f64::from(row[c]));
                    }
                }
            }
            RowBlockView::RowMajorF64(v) => {
                let data = v.data();
                for r in 0..n_rows {
                    let row = &data[r * n_cols..(r + 1) * n_cols];
                    for c in 0..n_cols {
                        col_values[c * n_rows + r] = canonicalize_f64(row[c]);
                    }
                }
            }
            RowBlockView::ColMajorF32(v) => {
                for c in 0..n_cols {
                    let src = v.col(c)?;
                    let dst = &mut col_values[c * n_rows..(c + 1) * n_rows];
                    for r in 0..n_rows {
                        dst[r] = canonicalize_f64(f64::from(src[r]));
                    }
                }
            }
            RowBlockView::ColMajorF64(v) => {
                for c in 0..n_cols {
                    let src = v.col(c)?;
                    let dst = &mut col_values[c * n_rows..(c + 1) * n_rows];
                    for r in 0..n_rows {
                        dst[r] = canonicalize_f64(src[r]);
                    }
                }
            }
            RowBlockView::CsrF32(v) => {
                for r in 0..n_rows {
                    let (cols, vals) = v.row(r)?;
                    for (&c, &val) in cols.iter().zip(vals.iter()) {
                        col_values[(c as usize) * n_rows + r] = canonicalize_f64(f64::from(val));
                    }
                }
            }
            RowBlockView::CsrF64(v) => {
                for r in 0..n_rows {
                    let (cols, vals) = v.row(r)?;
                    for (&c, &val) in cols.iter().zip(vals.iter()) {
                        col_values[(c as usize) * n_rows + r] = canonicalize_f64(val);
                    }
                }
            }
        }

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
                        let v = col_values[c * n_rows + r];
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
        for c in 0..n_cols {
            let col = &col_values[c * n_rows..(c + 1) * n_rows];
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

        // Build shared presorted finite row indices in parallel when within memory budget.
        let use_presort = n_rows >= MIN_PRESORT_ROWS
            && total_cells
                .checked_mul(core::mem::size_of::<u32>())
                .is_some_and(|bytes| bytes <= MAX_PRESORT_BYTES);

        let (presorted_finite_rows, presorted_offsets) = if use_presort {
            let per_col_slots: Vec<Mutex<Vec<u32>>> =
                (0..n_cols).map(|_| Mutex::new(Vec::new())).collect();
            pool.for_each_dynamic(n_cols, 1, |_tid, crange| {
                for c in crange {
                    if !matches!(kinds[c], FeatureKind::Numerical) {
                        continue;
                    }
                    let col = &col_values[c * n_rows..(c + 1) * n_rows];
                    let mut rows = Vec::with_capacity(n_rows);
                    for (r, &v) in col.iter().enumerate() {
                        if !v.is_nan() {
                            rows.push(r as u32);
                        }
                    }
                    rows.sort_unstable_by(|&a, &b| {
                        col[a as usize]
                            .total_cmp(&col[b as usize])
                            .then_with(|| a.cmp(&b))
                    });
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
            (flat, offsets)
        } else {
            (Vec::new(), Vec::new())
        };

        Ok(Self {
            n_rows,
            n_cols,
            feature_kinds: kinds,
            col_values,
            cat_codes,
            has_missing_col,
            non_trivial_features,
            presorted_finite_rows,
            presorted_offsets,
            max_cat_cardinality,
        })
    }

    #[inline]
    fn col_slice(&self, col: usize) -> &[f64] {
        &self.col_values[col * self.n_rows..(col + 1) * self.n_rows]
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
    /// `missing_local_positions` for numerical column `col` with zero heap allocations.
    #[allow(clippy::too_many_arguments)]
    fn extract_sorted_numerical(
        &self,
        col: usize,
        structure_rows: &[u32],
        use_presort: bool,
        row_mult: &[u32],
        row_first_local: &[u32],
        sort_buf: &mut Vec<ValPos>,
        finite_local_order: &mut Vec<u32>,
        sorted_values: &mut Vec<f64>,
        distinct_cut_ends: &mut Vec<u32>,
        missing_local_positions: &mut Vec<u32>,
    ) {
        let col_vals = self.col_slice(col);
        finite_local_order.clear();
        sorted_values.clear();
        distinct_cut_ends.clear();
        missing_local_positions.clear();

        if use_presort {
            let p_start = self.presorted_offsets[col];
            let p_end = self.presorted_offsets[col + 1];
            for &r in &self.presorted_finite_rows[p_start..p_end] {
                let mult = row_mult[r as usize];
                if mult > 0 {
                    let v = col_vals[r as usize];
                    let first = row_first_local[r as usize];
                    for d in 0..mult {
                        sorted_values.push(v);
                        finite_local_order.push(first + d);
                    }
                }
            }
            if self.has_missing_col[col] {
                for (pos, &r) in structure_rows.iter().enumerate() {
                    if col_vals[r as usize].is_nan() {
                        missing_local_positions.push(pos as u32);
                    }
                }
            }
        } else {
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
        }

        let n_fin = sorted_values.len();
        for i in 1..n_fin {
            if sorted_values[i - 1] < sorted_values[i] {
                distinct_cut_ends.push(i as u32);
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

#[derive(Clone, Debug)]
struct ExactFeatureScratch {
    sort_buf: Vec<ValPos>,
    finite_local_order: Vec<u32>,
    sorted_values: Vec<f64>,
    distinct_cut_ends: Vec<u32>,
    missing_local_positions: Vec<u32>,
    // Tie-group prefix/suffix buffers (zero subtraction cancellation!).
    grp_val: Vec<f64>,
    grp_cnt: Vec<u32>,
    grp_g: Vec<f64>,
    grp_w: Vec<f64>,
    suf_cnt: Vec<u32>,
    suf_g: Vec<f64>,
    suf_w: Vec<f64>,
    // Multiclass tie-group buffers (`max_groups * K`).
    grp_mc_cw: Vec<f64>,
    suf_mc_cw: Vec<f64>,
    mc_pref_cw: Vec<f64>,
    mc_miss_cw: Vec<f64>,
    mc_trial_cw: Vec<f64>,
    // Raw categorical accumulator buffers (`len == max_cat_cardinality`).
    cat_cnt: Vec<u32>,
    cat_g: Vec<f64>,
    cat_w: Vec<f64>,
    cat_mc_cw: Vec<f64>,
    active_cats: Vec<u32>,
    cat_order: Vec<(f64, u32)>,
    cand_cat_bs: Vec<u64>,
    best_cat_bs: Vec<u64>,
    fb_cat_bs: Vec<u64>,
    best: Option<ExactSplitCandidate>,
    fallback: Option<(f64, ExactSplitCandidate)>,
}

impl ExactFeatureScratch {
    fn new(max_node_samples: usize, max_cat_cardinality: usize, num_classes: usize) -> Self {
        let m = max_node_samples.max(1);
        let is_mc = num_classes >= 3;
        let mc_k = if is_mc { num_classes } else { 0 };
        let cat_words = max_cat_cardinality.max(1).div_ceil(64).max(1);
        Self {
            sort_buf: Vec::with_capacity(m),
            finite_local_order: Vec::with_capacity(m),
            sorted_values: Vec::with_capacity(m),
            distinct_cut_ends: Vec::with_capacity(m),
            missing_local_positions: Vec::with_capacity(m),
            grp_val: Vec::with_capacity(m),
            grp_cnt: Vec::with_capacity(m),
            grp_g: Vec::with_capacity(m),
            grp_w: Vec::with_capacity(m),
            suf_cnt: vec![0u32; m],
            suf_g: vec![0.0_f64; m],
            suf_w: vec![0.0_f64; m],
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
            mc_miss_cw: vec![0.0_f64; mc_k],
            mc_trial_cw: vec![0.0_f64; mc_k],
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
    y_bar_0: f64,
    targets_f64: Vec<f64>,
    /// Native `f64` centered gradient `w_i * (y_i - y_bar_0)` (regression) or `w_i * y_i` (binary).
    scalar_g: Vec<f64>,
    /// Native `f64` sample weight `w_i` (`1.0` when unweighted).
    weights_f64: Option<Vec<f64>>,
    labels: Option<Vec<u16>>,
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
    row_mult: Vec<u32>,
    row_first_local: Vec<u32>,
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

        Self {
            active_rows: vec![0u32; ctx.n_struct.max(1)],
            scratch_rows: vec![0u32; ctx.n_struct.max(1)],
            bag_counts: vec![0u32; n_rows],
            row_mult: vec![0u32; n_rows],
            row_first_local: vec![0u32; n_rows],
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

/// Evaluates a single numerical or categorical feature in `Exact` mode into `fs` with zero heap
/// allocations, returning `true` iff the feature was non-constant on `structure_rows`.
#[allow(clippy::too_many_arguments)]
fn evaluate_exact_feature(
    ctx: &ExactSharedContext,
    feat_u32: u32,
    structure_rows: &[u32],
    use_presort: bool,
    row_mult: &[u32],
    row_first_local: &[u32],
    parent_w: f64,
    parent_n: u32,
    parent_entropy: f64,
    parent_mc_cw: &[f64],
    inv_w_root: f64,
    min_imp: f64,
    allow_fb: bool,
    fs: &mut ExactFeatureScratch,
) -> bool {
    let f = feat_u32 as usize;
    let num_classes = ctx.num_classes();
    let is_mc = num_classes >= 3;
    let min_leaf = ctx.spec.min_samples_leaf;

    match ctx.dataset.feature_kinds[f] {
        FeatureKind::Numerical => {
            ctx.dataset.extract_sorted_numerical(
                f,
                structure_rows,
                use_presort,
                row_mult,
                row_first_local,
                &mut fs.sort_buf,
                &mut fs.finite_local_order,
                &mut fs.sorted_values,
                &mut fs.distinct_cut_ends,
                &mut fs.missing_local_positions,
            );
            let n_fin = fs.sorted_values.len();
            let miss_n = fs.missing_local_positions.len() as u32;
            if n_fin == 0 {
                return false;
            }
            if fs.distinct_cut_ends.is_empty() && miss_n == 0 {
                return false;
            }

            // Build tie groups (strictly increasing finite values v_0 < v_1 < ... < v_{G-1}).
            fs.grp_val.clear();
            fs.grp_cnt.clear();
            fs.grp_g.clear();
            fs.grp_w.clear();

            let n_groups = fs.distinct_cut_ends.len() + 1;
            if !is_mc {
                let mut miss_g = 0.0_f64;
                let mut miss_w = 0.0_f64;
                for &lp in &fs.missing_local_positions {
                    let r = structure_rows[lp as usize] as usize;
                    miss_g += ctx.scalar_g[r];
                    miss_w += ctx.weights_f64.as_deref().map_or(1.0_f64, |ws| ws[r]);
                }

                let mut start = 0usize;
                for g_idx in 0..n_groups {
                    let end = if g_idx < fs.distinct_cut_ends.len() {
                        fs.distinct_cut_ends[g_idx] as usize
                    } else {
                        n_fin
                    };
                    let mut gg = 0.0_f64;
                    let mut gw = 0.0_f64;
                    for i in start..end {
                        let r = structure_rows[fs.finite_local_order[i] as usize] as usize;
                        gg += ctx.scalar_g[r];
                        gw += ctx.weights_f64.as_deref().map_or(1.0_f64, |ws| ws[r]);
                    }
                    fs.grp_val.push(fs.sorted_values[start]);
                    fs.grp_cnt.push((end - start) as u32);
                    fs.grp_g.push(gg);
                    fs.grp_w.push(gw);
                    start = end;
                }

                // Reverse suffix accumulation (ZERO `fin - pref` subtraction cancellation!).
                let mut acc_n = 0u32;
                let mut acc_g = 0.0_f64;
                let mut acc_w = 0.0_f64;
                for g in (0..n_groups).rev() {
                    acc_n += fs.grp_cnt[g];
                    acc_g += fs.grp_g[g];
                    acc_w += fs.grp_w[g];
                    fs.suf_cnt[g] = acc_n;
                    fs.suf_g[g] = acc_g;
                    fs.suf_w[g] = acc_w;
                }
                let fin_n = fs.suf_cnt[0];
                let fin_g = fs.suf_g[0];
                let fin_w = fs.suf_w[0];

                // Forward prefix scan over strict boundaries `0..(n_groups - 1)`.
                let mut pref_n = 0u32;
                let mut pref_g = 0.0_f64;
                let mut pref_w = 0.0_f64;
                for g in 0..n_groups.saturating_sub(1) {
                    pref_n += fs.grp_cnt[g];
                    pref_g += fs.grp_g[g];
                    pref_w += fs.grp_w[g];
                    let suf_n = fs.suf_cnt[g + 1];
                    let suf_g = fs.suf_g[g + 1];
                    let suf_w = fs.suf_w[g + 1];
                    let threshold = safe_upper_bound_midpoint(fs.grp_val[g], fs.grp_val[g + 1]);

                    if miss_n > 0 {
                        if pref_n + miss_n >= min_leaf && suf_n >= min_leaf {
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
                            fs.try_accept_num(
                                ExactSplitCandidate {
                                    feature: feat_u32,
                                    gain,
                                    is_categorical: false,
                                    threshold,
                                    default_left: true,
                                    cat_words: 0,
                                },
                                wl,
                                suf_w,
                                min_imp,
                                allow_fb,
                            );
                        }
                        if pref_n >= min_leaf && suf_n + miss_n >= min_leaf {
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
                            fs.try_accept_num(
                                ExactSplitCandidate {
                                    feature: feat_u32,
                                    gain,
                                    is_categorical: false,
                                    threshold,
                                    default_left: false,
                                    cat_words: 0,
                                },
                                pref_w,
                                wr,
                                min_imp,
                                allow_fb,
                            );
                        }
                    } else if pref_n >= min_leaf && suf_n >= min_leaf {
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
                        fs.try_accept_num(
                            ExactSplitCandidate {
                                feature: feat_u32,
                                gain,
                                is_categorical: false,
                                threshold,
                                default_left: pref_n >= suf_n,
                                cat_words: 0,
                            },
                            pref_w,
                            suf_w,
                            min_imp,
                            allow_fb,
                        );
                    }
                }

                // Pure missing-isolation cut `{all finite} vs {NaN}`.
                if miss_n > 0 && fin_n >= min_leaf && miss_n >= min_leaf {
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
            } else {
                let ForestTask::MulticlassClassification { criterion, .. } = ctx.task else {
                    return false;
                };
                let Some(labels) = ctx.labels.as_deref() else {
                    return false;
                };
                let k = num_classes;
                fs.mc_miss_cw.fill(0.0);
                let mut miss_w = 0.0_f64;
                for &lp in &fs.missing_local_positions {
                    let r = structure_rows[lp as usize] as usize;
                    let w = ctx.weights_f64.as_deref().map_or(1.0_f64, |ws| ws[r]);
                    fs.mc_miss_cw[usize::from(labels[r])] += w;
                    miss_w += w;
                }

                let mut start = 0usize;
                for g_idx in 0..n_groups {
                    let end = if g_idx < fs.distinct_cut_ends.len() {
                        fs.distinct_cut_ends[g_idx] as usize
                    } else {
                        n_fin
                    };
                    let off = g_idx * k;
                    fs.grp_mc_cw[off..off + k].fill(0.0);
                    let mut gw = 0.0_f64;
                    for i in start..end {
                        let r = structure_rows[fs.finite_local_order[i] as usize] as usize;
                        let w = ctx.weights_f64.as_deref().map_or(1.0_f64, |ws| ws[r]);
                        fs.grp_mc_cw[off + usize::from(labels[r])] += w;
                        gw += w;
                    }
                    fs.grp_val.push(fs.sorted_values[start]);
                    fs.grp_cnt.push((end - start) as u32);
                    fs.grp_w.push(gw);
                    start = end;
                }

                // Reverse suffix sums (zero subtraction cancellation).
                let mut acc_n = 0u32;
                let mut acc_w = 0.0_f64;
                for g in (0..n_groups).rev() {
                    acc_n += fs.grp_cnt[g];
                    acc_w += fs.grp_w[g];
                    fs.suf_cnt[g] = acc_n;
                    fs.suf_w[g] = acc_w;
                    let off = g * k;
                    if g + 1 == n_groups {
                        fs.suf_mc_cw[off..off + k].copy_from_slice(&fs.grp_mc_cw[off..off + k]);
                    } else {
                        let next_off = (g + 1) * k;
                        for c in 0..k {
                            fs.suf_mc_cw[off + c] =
                                fs.grp_mc_cw[off + c] + fs.suf_mc_cw[next_off + c];
                        }
                    }
                }
                let fin_n = fs.suf_cnt[0];
                let fin_w = fs.suf_w[0];

                fs.mc_pref_cw.fill(0.0);
                let mut pref_n = 0u32;
                let mut pref_w = 0.0_f64;
                for g in 0..n_groups.saturating_sub(1) {
                    let g_off = g * k;
                    for c in 0..k {
                        fs.mc_pref_cw[c] += fs.grp_mc_cw[g_off + c];
                    }
                    pref_n += fs.grp_cnt[g];
                    pref_w += fs.grp_w[g];
                    let suf_n = fs.suf_cnt[g + 1];
                    let suf_w = fs.suf_w[g + 1];
                    let suf_off = (g + 1) * k;
                    let threshold = safe_upper_bound_midpoint(fs.grp_val[g], fs.grp_val[g + 1]);

                    if miss_n > 0 {
                        if pref_n + miss_n >= min_leaf && suf_n >= min_leaf {
                            for c in 0..k {
                                fs.mc_trial_cw[c] = fs.mc_pref_cw[c] + fs.mc_miss_cw[c];
                            }
                            let wl = pref_w + miss_w;
                            let gain = eval_multiclass_gain(
                                criterion,
                                parent_entropy,
                                &fs.mc_trial_cw,
                                wl,
                                &fs.suf_mc_cw[suf_off..suf_off + k],
                                suf_w,
                                parent_w,
                                inv_w_root,
                            );
                            fs.try_accept_num(
                                ExactSplitCandidate {
                                    feature: feat_u32,
                                    gain,
                                    is_categorical: false,
                                    threshold,
                                    default_left: true,
                                    cat_words: 0,
                                },
                                wl,
                                suf_w,
                                min_imp,
                                allow_fb,
                            );
                        }
                        if pref_n >= min_leaf && suf_n + miss_n >= min_leaf {
                            for c in 0..k {
                                fs.mc_trial_cw[c] = fs.suf_mc_cw[suf_off + c] + fs.mc_miss_cw[c];
                            }
                            let wr = suf_w + miss_w;
                            let gain = eval_multiclass_gain(
                                criterion,
                                parent_entropy,
                                &fs.mc_pref_cw,
                                pref_w,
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
                                    threshold,
                                    default_left: false,
                                    cat_words: 0,
                                },
                                pref_w,
                                wr,
                                min_imp,
                                allow_fb,
                            );
                        }
                    } else if pref_n >= min_leaf && suf_n >= min_leaf {
                        let gain = eval_multiclass_gain(
                            criterion,
                            parent_entropy,
                            &fs.mc_pref_cw,
                            pref_w,
                            &fs.suf_mc_cw[suf_off..suf_off + k],
                            suf_w,
                            parent_w,
                            inv_w_root,
                        );
                        fs.try_accept_num(
                            ExactSplitCandidate {
                                feature: feat_u32,
                                gain,
                                is_categorical: false,
                                threshold,
                                default_left: pref_n >= suf_n,
                                cat_words: 0,
                            },
                            pref_w,
                            suf_w,
                            min_imp,
                            allow_fb,
                        );
                    }
                }

                if miss_n > 0 && fin_n >= min_leaf && miss_n >= min_leaf {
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
            let _ = (parent_n, parent_mc_cw);
            true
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

            // K per-class probability sweeps.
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
                let mut l_n = 0u32;
                let mut l_w = 0.0_f64;
                for i in 0..(m - 1) {
                    let ci = fs.cat_order[i].1 as usize;
                    let c_off = ci * k;
                    l_n += fs.cat_cnt[ci];
                    l_w += fs.cat_w[ci];
                    for cls in 0..k {
                        fs.mc_pref_cw[cls] += fs.cat_mc_cw[c_off + cls];
                    }
                    let r_n = fs.suf_cnt[i + 1];
                    let r_w = fs.suf_w[i + 1];
                    let suf_off = (i + 1) * k;

                    if miss_n > 0 {
                        if l_n + miss_n >= min_leaf && r_n >= min_leaf {
                            fs.cand_cat_bs[..cat_words].fill(u64::MAX);
                            for j in (i + 1)..m {
                                let rc = fs.cat_order[j].1 as usize;
                                fs.cand_cat_bs[rc >> 6] &= !(1u64 << (rc & 63));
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
                                &fs.suf_mc_cw[suf_off..suf_off + k],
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
                            for j in 0..=i {
                                set_bit(&mut fs.cand_cat_bs, fs.cat_order[j].1 as usize);
                            }
                            for cls in 0..k {
                                fs.mc_trial_cw[cls] =
                                    fs.suf_mc_cw[suf_off + cls] + fs.mc_miss_cw[cls];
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
            let v = dataset.col_values[f * dataset.n_rows + row];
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

/// Stable order-preserving partition of `active[start..start + len]` using `scratch[..len]`.
#[allow(clippy::too_many_arguments)]
fn partition_exact_rows(
    dataset: &ExactDataset,
    active: &mut [u32],
    scratch: &mut [u32],
    start: usize,
    len: usize,
    feature: u32,
    is_categorical: bool,
    threshold: f64,
    default_left: bool,
    cat_bs: &[u64],
) -> usize {
    let f = feature as usize;
    let slice = &mut active[start..start + len];
    let mut n_left = 0usize;
    let mut n_right = 0usize;

    if is_categorical {
        let codes = dataset.cat_codes[f].as_deref().unwrap_or(&[]);
        let words = cat_bs.len();
        for i in 0..len {
            let r = slice[i];
            let code = codes[r as usize];
            let goes_left = if code == u32::MAX || ((code >> 6) as usize) >= words {
                default_left
            } else {
                bitset_contains(cat_bs, code as usize)
            };
            if goes_left {
                slice[n_left] = r;
                n_left += 1;
            } else {
                scratch[n_right] = r;
                n_right += 1;
            }
        }
    } else {
        let col = dataset.col_slice(f);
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
    }

    if n_right > 0 {
        slice[n_left..len].copy_from_slice(&scratch[..n_right]);
    }
    n_left
}

#[inline]
fn exact_node_has_target_variation(ctx: &ExactSharedContext, rows: &[u32]) -> bool {
    match ctx.task {
        ForestTask::MulticlassClassification { .. } => true,
        ForestTask::Regression | ForestTask::BinaryClassification(_) => {
            let mut first: Option<f64> = None;
            for &rid in rows {
                let r = rid as usize;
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

/// Builds a single exact tree `tree_idx` into `ws.compiled_*` with **zero heap allocations**.
fn build_exact_tree_into_ws(
    ctx: &ExactSharedContext,
    tree_idx: usize,
    master_rng: &Xoshiro256PlusPlus,
    ws: &mut ExactWorkerWorkspace,
    cart_par_scratch: Option<&mut PerThreadScratch<ExactFeatureScratch>>,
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
    if ctx.spec.oob_score {
        ws.in_bag_tmp.fill(0);
    }
    if ctx.spec.honesty.is_none() {
        if ctx.spec.bootstrap {
            ws.bag_counts[..n_rows].fill(0);
            for _ in 0..n_draw {
                let r = tree_rng.next_usize_below(n_rows);
                ws.bag_counts[r] += 1;
            }
            let mut pos = 0usize;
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
        for _ in 0..n_struct {
            let r = ws.pool_p1[tree_rng.next_usize_below(p_1)] as usize;
            ws.bag_counts[r] += 1;
        }
        for _ in 0..n_est {
            let r = ws.pool_p2[tree_rng.next_usize_below(p_2)] as usize;
            ws.bag_counts[r] += 1;
        }
        let mut out1 = 0usize;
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

    ws.build_nodes.clear();
    ws.build_cat_bitsets.clear();
    ws.dfs_stack.clear();
    ws.clear_compiled();

    // 2. Root stats on structure sample.
    let (root_g, root_w) = if !is_mc {
        let mut sg = 0.0_f64;
        let mut sw = 0.0_f64;
        for &rid in &ws.active_rows[..n_struct] {
            let r = rid as usize;
            sg += ctx.scalar_g[r];
            sw += ctx.weights_f64.as_deref().map_or(1.0_f64, |ws| ws[r]);
        }
        (sg, sw)
    } else {
        ws.mc_node_cw[0..num_classes].fill(0.0);
        let mut sw = 0.0_f64;
        if let Some(labels) = ctx.labels.as_deref() {
            for &rid in &ws.active_rows[..n_struct] {
                let r = rid as usize;
                let w = ctx.weights_f64.as_deref().map_or(1.0_f64, |ws| ws[r]);
                ws.mc_node_cw[usize::from(labels[r])] += w;
                sw += w;
            }
        }
        (0.0, sw)
    };

    ws.build_nodes.push(ExactBuildNode {
        is_leaf: true,
        sum_grad: root_g,
        sum_hess: root_w,
        sample_count: n_struct as u32,
        range_start: 0,
        range_len: n_struct,
        ..ExactBuildNode::default()
    });

    let can_split_root = can_exact_node_split(
        ctx,
        n_struct,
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
            for &rid in &ws.active_rows[..n_struct] {
                let r = rid as usize;
                let w = ctx.weights_f64.as_deref().map_or(1.0_f64, |ws| ws[r]);
                if w > 0.0 {
                    let res = ctx.scalar_g[r] - w * mean;
                    dispersion += res * res / w;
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

        ws.dfs_stack.push(ExactDfsFrame {
            node_id: 0,
            start: 0,
            len: n_struct,
            depth: 0,
        });

        while let Some(frame) = ws.dfs_stack.pop() {
            let node = ws.build_nodes[frame.node_id];
            let node_rows = &ws.active_rows[frame.start..frame.start + frame.len];
            let allow_fb = fallback_enabled && exact_node_has_target_variation(ctx, node_rows);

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
            if use_presort {
                for (pos, &r) in node_rows.iter().enumerate() {
                    let ru = r as usize;
                    if ws.row_mult[ru] == 0 {
                        ws.row_first_local[ru] = pos as u32;
                    }
                    ws.row_mult[ru] += 1;
                }
            }

            ws.feat_scratch.reset_node();
            let parent_mc = if is_mc {
                let off = frame.node_id * num_classes;
                &ws.mc_node_cw[off..off + num_classes]
            } else {
                &[]
            };

            let can_parallel_cart = use_all_ordered
                && pool.num_threads() > 1
                && n_nt >= 2
                && frame.len >= 256
                && cart_par.is_some();

            if can_parallel_cart {
                let par_scratch = cart_par.as_deref_mut().expect("checked is_some");
                let active_t = pool.num_threads().min(n_nt).min(MAX_CART_WORKERS);
                for tid in 0..active_t {
                    if let Some(s) = par_scratch.get_mut(tid) {
                        s.reset_node();
                    }
                }
                let row_mult_ref = ws.row_mult.as_slice();
                let row_first_ref = ws.row_first_local.as_slice();
                par_scratch.for_each_dynamic(pool, n_nt, 1, |_tid, fs, frange| {
                    for fi in frange {
                        let feat_u32 = ctx.dataset.non_trivial_features[fi];
                        let _ = evaluate_exact_feature(
                            ctx,
                            feat_u32,
                            node_rows,
                            use_presort,
                            row_mult_ref,
                            row_first_ref,
                            node.sum_hess,
                            node.sample_count,
                            parent_entropy,
                            parent_mc,
                            inv_w_root,
                            base_min_imp,
                            allow_fb,
                            fs,
                        );
                    }
                })?;
                // Deterministic reduction across workers in ascending tid order.
                for tid in 0..par_scratch.num_threads() {
                    if let Some(s) = par_scratch.get_mut(tid) {
                        ws.feat_scratch.merge_from(s);
                    }
                }
            } else if use_all_ordered {
                for &feat_u32 in &ctx.dataset.non_trivial_features {
                    let _ = evaluate_exact_feature(
                        ctx,
                        feat_u32,
                        node_rows,
                        use_presort,
                        &ws.row_mult,
                        &ws.row_first_local,
                        node.sum_hess,
                        node.sample_count,
                        parent_entropy,
                        parent_mc,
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
                        feat_u32,
                        node_rows,
                        use_presort,
                        &ws.row_mult,
                        &ws.row_first_local,
                        node.sum_hess,
                        node.sample_count,
                        parent_entropy,
                        parent_mc,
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

            if use_presort {
                for &r in node_rows {
                    ws.row_mult[r as usize] = 0;
                }
            }

            let Some(best) = ws.feat_scratch.winner() else {
                continue;
            };

            let cat_words = usize::from(best.cat_words);
            let n_left = partition_exact_rows(
                &ctx.dataset,
                &mut ws.active_rows,
                &mut ws.scratch_rows,
                frame.start,
                frame.len,
                best.feature,
                best.is_categorical,
                best.threshold,
                best.default_left,
                ws.feat_scratch.winner_cat_bs(),
            );
            let n_right = frame.len - n_left;
            if n_left < ctx.spec.min_samples_leaf as usize
                || n_right < ctx.spec.min_samples_leaf as usize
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
                for &rid in &ws.active_rows[left_start..left_start + n_left] {
                    let r = rid as usize;
                    lg += ctx.scalar_g[r];
                    lw += ctx.weights_f64.as_deref().map_or(1.0_f64, |ws| ws[r]);
                }
                let mut rg = 0.0_f64;
                let mut rw = 0.0_f64;
                for &rid in &ws.active_rows[right_start..right_start + n_right] {
                    let r = rid as usize;
                    rg += ctx.scalar_g[r];
                    rw += ctx.weights_f64.as_deref().map_or(1.0_f64, |ws| ws[r]);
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
                    for &rid in &ws.active_rows[left_start..left_start + n_left] {
                        let r = rid as usize;
                        let w = ctx.weights_f64.as_deref().map_or(1.0_f64, |ws| ws[r]);
                        ws.mc_node_cw[l_off + usize::from(labels[r])] += w;
                        lw += w;
                    }
                    for &rid in &ws.active_rows[right_start..right_start + n_right] {
                        let r = rid as usize;
                        let w = ctx.weights_f64.as_deref().map_or(1.0_f64, |ws| ws[r]);
                        ws.mc_node_cw[r_off + usize::from(labels[r])] += w;
                        rw += w;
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

            let can_left = can_exact_node_split(
                ctx,
                n_left,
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
                n_right,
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

            if n_left <= n_right {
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
    compile_exact_build_nodes_to_bfs(ctx, ws, honest_zero_weight_root)?;
    Ok(())
}

fn phase2_exact_honest_prune(ctx: &ExactSharedContext, ws: &mut ExactWorkerWorkspace) -> bool {
    let n_est = ctx.n_est;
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
                    for &rid in &ws.active_rows[bn.range_start..bn.range_start + bn.range_len] {
                        let r = rid as usize;
                        let w = ctx.weights_f64.as_deref().map_or(1.0_f64, |ws| ws[r]);
                        if w > 0.0 {
                            let d = (ctx.targets_f64[r] - ctx.y_bar_0) - delta;
                            sse += w * d * d;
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
        if honest_zero_weight_root {
            ws.est_leaf_ids[..ctx.n_est].fill(0);
        } else {
            for j in 0..ctx.n_est {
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
                &ws.est_indices[..ctx.n_est],
                &ws.est_leaf_ids[..ctx.n_est],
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
            let v = dataset.col_values[f * dataset.n_rows + row];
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
    let trees = ensemble.trees();

    let eval_chunk = |r0: usize,
                      len: usize,
                      my_out: &mut [f64],
                      my_flags: &mut [u8]|
     -> Result<()> {
        for local_r in 0..len {
            let r = r0 + local_r;
            let word_idx = r >> 6;
            let bit_mask = 1u64 << (r & 63);
            let row_out = &mut my_out[local_r * out_cols..(local_r + 1) * out_cols];
            match task {
                ForestTask::Regression => {
                    let mut sum_delta = 0.0_f64;
                    let mut cnt = 0usize;
                    for t in 0..n_trees {
                        if (in_bag_bits[t * words_per_tree + word_idx] & bit_mask) == 0 {
                            let lid = eval_exact_tree_leaf_id(dataset, &trees[t * trees_stride], r);
                            sum_delta += oob_leaf_values[oob_tree_offsets[t] + lid];
                            cnt += 1;
                        }
                    }
                    if cnt > 0 {
                        let mean_delta = if cnt == 1 {
                            sum_delta
                        } else {
                            sum_delta / (cnt as f64)
                        };
                        row_out[0] = mean_delta;
                        my_flags[local_r] = 1;
                    } else {
                        row_out[0] = f64::NAN;
                        my_flags[local_r] = 0;
                    }
                }
                ForestTask::BinaryClassification(_) => {
                    let mut sum_p1 = 0.0_f64;
                    let mut cnt = 0usize;
                    for t in 0..n_trees {
                        if (in_bag_bits[t * words_per_tree + word_idx] & bit_mask) == 0 {
                            let lid = eval_exact_tree_leaf_id(dataset, &trees[t * trees_stride], r);
                            sum_p1 += oob_leaf_values[oob_tree_offsets[t] + lid];
                            cnt += 1;
                        }
                    }
                    if cnt > 0 {
                        let p1 = if cnt == 1 {
                            sum_p1
                        } else {
                            sum_p1 / (cnt as f64)
                        };
                        row_out[0] = (1.0 - p1).max(0.0);
                        row_out[1] = p1;
                        my_flags[local_r] = 1;
                    } else {
                        row_out.fill(f64::NAN);
                        my_flags[local_r] = 0;
                    }
                }
                ForestTask::MulticlassClassification { num_classes, .. } => {
                    row_out.fill(0.0);
                    let mut cnt = 0usize;
                    for t in 0..n_trees {
                        if (in_bag_bits[t * words_per_tree + word_idx] & bit_mask) == 0 {
                            let lid = eval_exact_tree_leaf_id(dataset, &trees[t * trees_stride], r);
                            let base = oob_tree_offsets[t] + lid * num_classes;
                            let probs = &oob_leaf_values[base..base + num_classes];
                            axpy(1.0, probs, row_out)?;
                            cnt += 1;
                        }
                    }
                    if cnt > 0 {
                        if cnt > 1 {
                            scal(1.0 / (cnt as f64), row_out);
                        }
                        my_flags[local_r] = 1;
                    } else {
                        row_out.fill(f64::NAN);
                        my_flags[local_r] = 0;
                    }
                }
            }
        }
        Ok(())
    };

    let active_threads = pool.num_threads().min(n_rows.div_ceil(64).max(1));
    if active_threads <= 1 {
        eval_chunk(0, n_rows, &mut oob_out, &mut has_oob_row)?;
    } else {
        type OobSlot<'s> = Mutex<Option<(usize, usize, &'s mut [f64], &'s mut [u8])>>;
        let mut chunks: Vec<OobSlot<'_>> = Vec::with_capacity(active_threads);
        let base = n_rows / active_threads;
        let rem = n_rows % active_threads;
        let mut rest_out = oob_out.as_mut_slice();
        let mut rest_flags = has_oob_row.as_mut_slice();
        let mut r_cursor = 0usize;
        for tid in 0..active_threads {
            let chunk_rows = base + usize::from(tid < rem);
            let (my_out, tail_out) = rest_out.split_at_mut(chunk_rows * out_cols);
            let (my_flags, tail_flags) = rest_flags.split_at_mut(chunk_rows);
            rest_out = tail_out;
            rest_flags = tail_flags;
            chunks.push(Mutex::new(Some((r_cursor, chunk_rows, my_out, my_flags))));
            r_cursor += chunk_rows;
        }
        let err_slot: Mutex<Option<ArborError>> = Mutex::new(None);
        pool.broadcast(|tid, _| {
            if let Some(cell) = chunks.get(tid)
                && let Some((r0, len, my_out, my_flags)) = cell
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .take()
                && let Err(e) = eval_chunk(r0, len, my_out, my_flags)
            {
                let mut eg = err_slot
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if eg.is_none() {
                    *eg = Some(e);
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

fn build_exact_shared_context(
    view: RowBlockView<'_>,
    feature_kinds: Option<&[FeatureKind]>,
    targets: FloatSlice<'_>,
    sample_weight: Option<FloatSlice<'_>>,
    task_kind: ForestTaskInit,
    spec: ForestTrainSpec,
    pool: &ThreadPool,
) -> Result<ExactSharedContext> {
    let dataset = ExactDataset::from_block(view, feature_kinds, pool, "fit_forest_exact")?;
    let n_rows = dataset.n_rows;
    let n_cols = dataset.n_cols;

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

    let n_draw = match spec.max_samples {
        Some(ms) => ms.resolve(n_rows, false)?,
        None => n_rows,
    };
    let (n_struct, n_est, p_1, p_2) =
        resolve_honest_sizes(n_rows, n_draw, spec.bootstrap, spec.honesty)?;
    let mtry = spec.max_features.resolve(n_cols)?;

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
        y_bar_0,
        targets_f64,
        scalar_g,
        weights_f64,
        labels,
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
    task_kind: ForestTaskInit,
    spec: ForestTrainSpec,
    pool: &ThreadPool,
) -> Result<ForestFitOutput> {
    let ctx = build_exact_shared_context(
        view,
        feature_kinds,
        targets,
        sample_weight,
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
        let mut par_scratch = if pool.num_threads() > 1 {
            Some(PerThreadScratch::try_new_with(pool.num_threads(), |_| {
                ExactFeatureScratch::new(ctx.n_struct, ctx.dataset.max_cat_cardinality, num_classes)
            })?)
        } else {
            None
        };
        build_exact_tree_into_ws(&ctx, 0, &master_rng, &mut ws, par_scratch.as_mut(), pool)?;
        vec![Some(materialize_exact_slot(&ctx, &ws)?)]
    } else {
        let mut workers = PerThreadScratch::try_new_with(pool.num_threads(), |_| {
            ExactWorkerWorkspace::new(&ctx)
        })?;
        let serial_pool = ThreadPool::new(1)?;
        let result_slots: Vec<Mutex<Option<ExactBuiltSlot>>> =
            (0..n_trees).map(|_| Mutex::new(None)).collect();
        let min_failed = AtomicUsize::new(usize::MAX);
        let err_slots: Vec<Mutex<Option<ArborError>>> =
            (0..n_trees).map(|_| Mutex::new(None)).collect();

        workers.for_each_dynamic(pool, n_trees, 1, |_tid, ws, tree_range| {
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
            axpy(1.0 / tree_sum, &slot.tree_mdi, &mut mdi)?;
        }
    }

    if non_stump_trees > 0 {
        let total = neumaier_sum(&mdi)?;
        if total > 0.0 {
            scal(1.0 / total, &mut mdi);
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
    })
}

/// Reusable zero-allocation workspace for exact continuous `f64` forest construction
/// ([`SplitStrategy::Exact`](crate::SplitStrategy::Exact)), verified under `CountingAllocator`
/// to perform zero heap allocations across `1T` and `NT`.
pub struct ExactForestWorkspace {
    ctx: ExactSharedContext,
    workers: PerThreadScratch<ExactWorkerWorkspace>,
    cart_par_scratch: PerThreadScratch<ExactFeatureScratch>,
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
            ForestTaskInit::Classification(criterion),
            spec,
            pool,
        )?;
        Self::from_ctx(ctx, max_threads)
    }

    fn from_ctx(ctx: ExactSharedContext, max_threads: usize) -> Result<Self> {
        let n_slots = max_threads.max(1);
        let num_classes = ctx.num_classes();
        let workers = PerThreadScratch::try_new_with(n_slots, |_| ExactWorkerWorkspace::new(&ctx))?;
        let cart_par_scratch = PerThreadScratch::try_new_with(n_slots, |_| {
            ExactFeatureScratch::new(ctx.n_struct, ctx.dataset.max_cat_cardinality, num_classes)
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
        let master_rng = Xoshiro256PlusPlus::from_seed(self.ctx.spec.determinism.seed);
        let n_trees = self.ctx.spec.n_trees as usize;
        if n_trees == 1 {
            let Some(ws) = self.workers.get_mut(0) else {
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
            .for_each_dynamic(pool, n_trees, 1, |_tid, ws, tree_range| {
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
/// [`ExactCustomForestBuilder`].
pub trait ExactSplitRule: Send + Sync {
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

    /// Prepares node-level state in `scratch` before candidate feature scans.
    ///
    /// Returning `Ok(false)` terminates growth at this node (making it a leaf) without scanning
    /// any candidate features.
    ///
    /// # Errors
    /// Returns `Self::Error` if node preparation fails.
    fn prepare_node(
        &self,
        node: &NodeSplitContext<'_>,
        scratch: &mut Self::Scratch,
    ) -> core::result::Result<bool, Self::Error>;

    /// Evaluates a single sorted numerical feature at `node`, returning `Ok(Some(choice))` for
    /// the best feasible cut on this feature or `Ok(None)` if no cut is admissible.
    ///
    /// # Errors
    /// Returns `Self::Error` if scoring encounters a rule-specific failure.
    fn score_feature(
        &self,
        node: &NodeSplitContext<'_>,
        feature: &SortedNumericalFeature<'_>,
        scratch: &mut Self::Scratch,
    ) -> core::result::Result<Option<NumericalSplitChoice>, Self::Error>;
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
        self.parallelism.validate()?;
        self.determinism.validate()?;
        Ok(())
    }

    /// Fits a custom-rule forest over `view` using externally provided per-tree `sample_splits`.
    ///
    /// # Errors
    /// Returns [`CustomFitError::Arbor`] on validation/data errors or [`CustomFitError::Rule`]
    /// for rule failures (deterministically reporting the lowest failing `tree_idx` across
    /// thread counts).
    pub fn fit_block<R: ExactSplitRule>(
        &self,
        view: RowBlockView<'_>,
        sample_splits: &[TreeSampleSplit<'_>],
        rule: &R,
        sample_weight: Option<WeightSlice<'_>>,
        leaf_targets: Option<&[f64]>,
    ) -> core::result::Result<FittedExactCustomForest, CustomFitError<R::Error>> {
        self.validate()?;
        let pool = ThreadPool::from_config(&self.parallelism)?;
        self.fit_block_with_pool(
            view,
            sample_splits,
            rule,
            sample_weight,
            leaf_targets,
            &pool,
        )
    }

    /// Fits a custom-rule forest over `view` using an existing [`ThreadPool`].
    ///
    /// # Errors
    /// Returns [`CustomFitError::Arbor`] on validation/data errors or [`CustomFitError::Rule`]
    /// for rule failures (deterministically reporting the lowest failing `tree_idx` across
    /// thread counts).
    pub fn fit_block_with_pool<R: ExactSplitRule>(
        &self,
        view: RowBlockView<'_>,
        sample_splits: &[TreeSampleSplit<'_>],
        rule: &R,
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
                    context: "ExactCustomForestBuilder::fit_block_with_pool",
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
                axpy(1.0 / tree_sum, &slot.tree_mdi, &mut mdi)?;
            }
        }

        if non_stump_trees > 0 {
            let total = neumaier_sum(&mdi)?;
            if total > 0.0 {
                scal(1.0 / total, &mut mdi);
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

    let dataset = ExactDataset::from_block(view, None, pool, CTX)?;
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
            sort_buf: Vec::with_capacity(m),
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

fn build_custom_tree_into_ws<R: ExactSplitRule>(
    ctx: &PreparedCustomContext,
    tree_idx: usize,
    split: TreeSampleSplit<'_>,
    rule: &R,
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
                .prepare_node(&node_ctx, &mut ws.rule_scratch)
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
                    false,
                    &[],
                    &[],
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
                    .score_feature(&node_ctx_ref, &sorted_feat, &mut ws.rule_scratch)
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
            let col = ctx.dataset.col_slice(best_feat as usize);
            let rows_slice = &mut ws.active_rows[frame.start..frame.start + frame.len];
            let weights_slice = &mut ws.active_weights[frame.start..frame.start + frame.len];
            let mut n_left = 0usize;
            let mut n_right = 0usize;
            let mut lw = 0.0_f64;
            let mut rw = 0.0_f64;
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
pub struct ExactCustomForestWorkspace<R: ExactSplitRule> {
    ctx: PreparedCustomContext,
    workers: PerThreadScratch<Option<CustomWorkerWorkspace<R::Scratch>>>,
    stamp: Vec<u32>,
    stamp_gen: u32,
}

impl<R: ExactSplitRule> fmt::Debug for ExactCustomForestWorkspace<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExactCustomForestWorkspace")
            .field("n_trees", &self.ctx.builder.n_trees)
            .field("n_rows", &self.ctx.dataset.n_rows)
            .field("n_cols", &self.ctx.dataset.n_cols)
            .field("num_threads", &self.workers.num_threads())
            .finish()
    }
}

impl<R: ExactSplitRule> ExactCustomForestWorkspace<R> {
    /// Pre-allocates per-worker framework and custom rule scratch buffers.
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
        })
    }

    /// Runs `n_trees` custom-rule tree builds into pre-allocated worker buffers with **zero
    /// per-node / per-threshold heap allocations**, returning total compiled leaves.
    ///
    /// # Errors
    /// Propagates [`CustomFitError::Arbor`] (including invalid/oversized/overlapping
    /// `sample_splits`) or [`CustomFitError::Rule`] (deterministically lowest `tree_idx` error
    /// across thread counts).
    pub fn build_trees_zero_alloc(
        &mut self,
        sample_splits: &[TreeSampleSplit<'_>],
        rule: &R,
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
                    match build_custom_tree_into_ws(ctx, t, sample_splits[t], rule, &master_rng, ws)
                    {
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
        let work = view
            .n_rows()
            .saturating_mul(self.ensemble.num_trees().max(1));
        if work < CONVENIENCE_PARALLEL_PREDICT_WORK {
            let mut out = vec![0.0_f64; view.n_rows()];
            self.ensemble
                .predict_block_seq_into(view, false, &mut out)?;
            Ok(out)
        } else {
            let pool = ThreadPool::from_config(&self.builder.parallelism)?;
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
        if self.leaf_membership.is_none() || work < PARALLEL_KERNEL_MIN_WORK {
            eval_kernel_weights_block(
                &self.ensemble,
                1,
                self.leaf_membership.as_ref(),
                view,
                None,
                "FittedExactCustomForest::kernel_weights_block",
            )
        } else {
            let pool = ThreadPool::from_config(&self.builder.parallelism)?;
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
}
