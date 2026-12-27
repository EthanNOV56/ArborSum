//! Zero-allocation unified leaf-wise and depth-wise histogram GBDT tree builder.
//!
//! This module is 100% safe Rust (`#![forbid(unsafe_code)]`) and guarantees:
//! - **Zero iteration-loop heap allocations** inside [`GbdtWorkspace::build_next_tree_into_buffer`].
//! - **Bit-for-bit `0`-ULP `1T == NT` identity within each parallel mode**
//!   (`ForceColWise`, `ForceRowWise`, `Auto`) and `Unbundled == Lossless EFB` within mode under
//!   `determinism.deterministic == true`, using native 4-buffer AVX2 `ColWise` single-pass
//!   accumulation for pure-`ColWise` / wide `Auto` workloads and fixed
//!   `deterministic_row_block_size` sequential block merging for `RowWise`-eligible workloads.
//! - **Exact `sub_depth < 32` + [`SubtractionStatus::NeedsRecompute`] fallback** preventing
//!   floating-point cancellation on deep trees and extreme sample weights (Trap T4).
//! - **Deterministic Knuth Algorithm S** row and feature subsampling via
//!   [`Xoshiro256PlusPlus::fork_stream`], plus zero-raw-matrix quantized OOB score updates.
//! - **BFS topological [`FlatTree`] compilation** preserving forward-only `idx < child` layout
//!   and complete cold [`TreeNodeStat`] metadata.

#![forbid(unsafe_code)]

use core::ops::Range;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;

use arborsum_core::arena::{
    AlignedVec, ArenaSpec, DoubleIndexBuf, HistogramPool, TrainingScratchArena,
};
use arborsum_core::binning::{BinMapperKind, BinMappers};
use arborsum_core::config::{
    BoostingConfig, BoostingType, DartConfig, GradHessPrecision, MultiOutputStrategy,
    ObjectiveSpec, ParallelMode, RegularizationConfig, TreeGrowthConfig, TreeGrowthPolicy,
};
use arborsum_core::dataset::{
    BundledColumn, ExecutionGroup, FeatureColumn, FeatureColumnMeta, INACTIVE_BUNDLE_BIN_SLOT,
    QuantizedDataset, RowMajorMultiValBin, check_slice_shape, validate_finite_slice_f64,
};
use arborsum_core::error::{ArborError, Result};
use arborsum_core::kernels::histogram::{
    HistAccumBufs, accum_bundle_dense_tile_contiguous, accum_bundle_dense_tile_contiguous_f64,
    accum_bundle_dense_tile_indexed, accum_bundle_dense_tile_indexed_f64,
    build_column_histogram_contiguous_with_bufs, build_column_histogram_contiguous_with_bufs_f64,
    build_column_histogram_det_multi_block_contiguous,
    build_column_histogram_det_multi_block_contiguous_f64,
    build_column_histogram_det_multi_block_indexed,
    build_column_histogram_det_multi_block_indexed_f64, build_column_histogram_indexed_with_bufs,
    build_column_histogram_indexed_with_bufs_f64, gather_ordered_grads_and_block_totals,
    gather_ordered_grads_and_block_totals_f64, reconstruct_most_freq_bin_from_hist,
};
use arborsum_core::kernels::vector_hist::merge_vector_histograms_in_place;
use arborsum_core::kernels::{
    FeatureHistSlotMeta, KernelBackend, LambdaRankScratch, LeafHistLayout, SubtractionStatus,
    build_column_histogram_det_block_contiguous, build_column_histogram_det_block_contiguous_f64,
    build_column_histogram_det_block_indexed, build_column_histogram_det_block_indexed_f64,
    gather_ordered_grads, gather_ordered_grads_f64, merge_histograms,
    scan_vector_unconstrained_numerical_split, subtract_histograms_in_place,
    subtract_vector_histograms_in_place,
};
use arborsum_core::parallel::{CacheLineAligned, CpuTopology, ThreadPool};
use arborsum_core::partition::{DataPartition, FeatureSplit, NodeRange, SplitDecision, SplitKind};
use arborsum_core::rng::{SplitMix64, Xoshiro256PlusPlus};
use arborsum_core::tree::{
    EnsembleTrees, FlatTree, LEAF_NODE_INDEX, ObliviousTree, PostTransform, TreeEnsemble, TreeNode,
    TreeNodeStat,
};
use arborsum_core::types::{FeatureKind, GradHess, GradHessF64, GradSample, HistBin};

use crate::objective::{
    BuiltinObjective, LeafRenewalContext, Objective, ObjectiveScratch, TrainingTargets,
    validate_supported_objective,
};
use crate::oblivious::{
    CompiledObliviousTreeBuffer, OBLIVIOUS_HIST_POOL_BUDGET_BYTES, ObliviousBuildWorkspace,
    QuantObliviousSplit, build_vector_exec_group, build_vector_single_feature_direct,
    gather_vector_ordered_grads, pack_row_interleaved_grads, resolved_vector_hist_backend,
    route_eval_block_row_oblivious, route_quantized_row_oblivious, sum_vector_indexed_grads,
    sum_vector_ordered_grads,
};
use crate::split::{
    CandidateSplit, CategoricalSplitParams, DEFAULT_MAX_CAT_THRESHOLD, InteractionTracker,
    MAX_RAW_CAT_BITSET_ID, MonotoneBounds, SplitWorkspace, VectorCandidateSplit, canonicalize_zero,
    compute_leaf_weight_with_bounds, encode_raw_categorical_bitset,
    evaluate_categorical_feature_split, evaluate_numerical_feature_split_with_bounds_backend,
    evaluate_vector_categorical_feature_split, evaluate_vector_numerical_feature_split,
    fill_quantized_categorical_bitset_with_missing, leaf_gain_given_weight, leaf_gain_with_bounds,
    propagate_monotone_bounds, scalar_diff_cancelled, validate_monotone_constraints,
};

/// `2^20` magnitude cancellation threshold matching `crate::split::SCALAR_CANCELLATION_RATIO`.
const FAST_NUM_CANCELLATION_RATIO: f64 = 1_048_576.0;
const FAST_NUM_CANCELLATION_R2_SAFE: f64 =
    FAST_NUM_CANCELLATION_RATIO * FAST_NUM_CANCELLATION_RATIO * 0.999_999_999;
const FAST_NUM_CANCELLATION_MG_SQ_LIMIT: f64 = 1.0e150;

#[cold]
#[inline(never)]
fn fast_num_diff_cancelled_exact(parent: HistBin, left: HistBin, diff: HistBin) -> bool {
    let dg = diff.sum_grad;
    let dh = diff.sum_hess;
    if !dg.is_finite() || !dh.is_finite() || dh < 0.0 {
        return true;
    }
    if parent.sum_hess > 0.0 && parent.sum_hess > FAST_NUM_CANCELLATION_RATIO * dh {
        return true;
    }
    let mg = parent.sum_grad.abs().max(left.sum_grad.abs());
    mg > FAST_NUM_CANCELLATION_RATIO * dg.abs().max(dh.max(0.0).sqrt())
}

#[inline]
fn fast_num_diff_cancelled(parent: HistBin, left: HistBin, diff: HistBin) -> bool {
    let dg = diff.sum_grad;
    let dh = diff.sum_hess;
    if !dg.is_finite() || !dh.is_finite() || dh < 0.0 {
        return true;
    }
    if parent.sum_hess > 0.0 && parent.sum_hess > FAST_NUM_CANCELLATION_RATIO * dh {
        return true;
    }
    let mg = parent.sum_grad.abs().max(left.sum_grad.abs());
    if mg <= FAST_NUM_CANCELLATION_RATIO * dg.abs() {
        return false;
    }
    if mg <= FAST_NUM_CANCELLATION_MG_SQ_LIMIT
        && dh >= f64::MIN_POSITIVE
        && mg * mg <= FAST_NUM_CANCELLATION_R2_SAFE * dh
    {
        return false;
    }
    fast_num_diff_cancelled_exact(parent, left, diff)
}

#[cold]
#[inline(never)]
fn fast_num_right_sum_exact_fallback(
    hist: &[HistBin],
    counts: &[u32],
    right_start: usize,
    k_fin: usize,
) -> HistBin {
    let mut exact = HistBin::zero();
    for b in right_start..k_fin {
        if counts[b] > 0 {
            exact.add_assign(hist[b]);
        }
    }
    exact
}

#[inline]
fn fast_num_right_sum_guarded(
    parent_sum: HistBin,
    left_sum: HistBin,
    hist: &[HistBin],
    counts: &[u32],
    right_start: usize,
    k_fin: usize,
) -> HistBin {
    let diff = HistBin::subtract(parent_sum, left_sum);
    if !fast_num_diff_cancelled(parent_sum, left_sum, diff) {
        return diff;
    }
    fast_num_right_sum_exact_fallback(hist, counts, right_start, k_fin)
}

/// Branchless 4-lane `[f64; 4]` Trap-T5 `-2 * obj(w)` evaluator for `max_delta_step`-clamped
/// numerical splits (`reg_alpha == 0.0`, `path_smooth == 0.0`, unconstrained monotone bounds).
///
/// Auto-vectorizes cleanly to 2x/4x SIMD `divpd`/`minpd`/`maxpd`/`fmadd` while preserving
/// unconditional `0`-ULP IEEE-754 bit-identity with `evaluate_numerical_feature_split_with_bounds`.
#[inline(always)]
fn eval_batch4_max_delta_step(
    l_gs: [f64; 4],
    l_hs: [f64; 4],
    r_gs: [f64; 4],
    r_hs: [f64; 4],
    lambda: f64,
    step: f64,
    parent_gain: f64,
) -> ([f64; 4], [f64; 4], [f64; 4]) {
    let mut gains = [0.0_f64; 4];
    let mut w_ls = [0.0_f64; 4];
    let mut w_rs = [0.0_f64; 4];
    let neg_step = -step;
    for k in 0..4 {
        let gl = l_gs[k];
        let dl = l_hs[k] + lambda;
        let wl_c = ((-gl) / dl).clamp(neg_step, step);
        let wl = if wl_c == 0.0 { 0.0 } else { wl_c };

        let gr = r_gs[k];
        let dr = r_hs[k] + lambda;
        let wr_c = ((-gr) / dr).clamp(neg_step, step);
        let wr = if wr_c == 0.0 { 0.0 } else { wr_c };

        let gain_l = -(2.0 * gl * wl + dl * wl * wl);
        let gain_r = -(2.0 * gr * wr + dr * wr * wr);
        gains[k] = gain_l + gain_r - parent_gain;
        w_ls[k] = wl;
        w_rs[k] = wr;
    }
    (gains, w_ls, w_rs)
}

/// Fast 4-wide batched numerical split scanner for the `max_delta_step`-only unconstrained
/// regime (notably `Poisson`, which sets `max_delta_step = Some(0.7)` by default).
///
/// Guarantees exact `0`-ULP bit-identity with `evaluate_numerical_feature_split_with_bounds`
/// (including `2^20` cancellation fallback, `-0.0` canonicalization, Trap-T5 `-2 * obj(w)` gain,
/// relative noise floor `64 * EPS * |parent_gain|`, and `(gain DESC, threshold_bin ASC)` tie-break).
#[allow(clippy::too_many_arguments)]
fn evaluate_numerical_feature_split_fast_max_delta_step(
    feature: usize,
    meta: &FeatureColumnMeta,
    hist: &[HistBin],
    counts: &[u32],
    parent_sum: HistBin,
    parent_count: u32,
    parent_weight: f64,
    growth: &TreeGrowthConfig,
    reg: &RegularizationConfig,
    step: f64,
) -> Option<CandidateSplit> {
    if meta.is_trivial || meta.num_bins <= 1 {
        return None;
    }
    let nb = usize::from(meta.num_bins);
    if hist.len() < nb || counts.len() < nb {
        return None;
    }
    let k_fin = usize::from(meta.num_non_missing_bins());
    if k_fin <= 1 {
        return None;
    }
    let min_samples = growth.min_child_samples;
    if parent_count < min_samples.saturating_mul(2)
        || !parent_sum.sum_grad.is_finite()
        || !parent_sum.sum_hess.is_finite()
        || parent_sum.sum_hess <= 0.0
        || !parent_weight.is_finite()
    {
        return None;
    }

    let parent_gain = leaf_gain_given_weight(parent_sum, reg, parent_weight);
    if !parent_gain.is_finite() {
        return None;
    }
    let gain_threshold = growth
        .min_split_gain
        .max(64.0 * f64::EPSILON * parent_gain.abs());
    let min_child_weight = growth.min_child_weight;
    let lambda = reg.reg_lambda;
    let max_left_cnt = parent_count - min_samples;

    let mut best_gain = gain_threshold;
    let mut has_best = false;
    let mut best_tb = 0u16;
    let mut best_wl = 0.0_f64;
    let mut best_wr = 0.0_f64;
    let mut best_ls = HistBin::zero();
    let mut best_rs = HistBin::zero();
    let mut best_lc = 0u32;

    let mut b_len = 0usize;
    let mut b_tbs = [0u16; 4];
    let mut b_lcs = [0u32; 4];
    let mut b_lgs = [0.0_f64; 4];
    let mut b_lhs = [1.0_f64; 4];
    let mut b_rgs = [0.0_f64; 4];
    let mut b_rhs = [1.0_f64; 4];

    let mut fin_l_sum = HistBin::zero();
    let mut fin_l_cnt = 0u32;

    for t in 0..(k_fin - 1) {
        let c = counts[t];
        if c == 0 {
            continue;
        }
        fin_l_sum.add_assign(hist[t]);
        fin_l_cnt = fin_l_cnt.saturating_add(c);
        if fin_l_cnt < min_samples {
            continue;
        }
        if fin_l_cnt > max_left_cnt {
            break;
        }
        if fin_l_cnt >= parent_count {
            break;
        }
        if !fin_l_sum.sum_grad.is_finite()
            || !fin_l_sum.sum_hess.is_finite()
            || fin_l_sum.sum_hess <= 0.0
            || fin_l_sum.sum_hess < min_child_weight
        {
            continue;
        }

        let right_sum =
            fast_num_right_sum_guarded(parent_sum, fin_l_sum, hist, counts, t + 1, k_fin);
        if !right_sum.sum_grad.is_finite()
            || !right_sum.sum_hess.is_finite()
            || right_sum.sum_hess <= 0.0
            || right_sum.sum_hess < min_child_weight
        {
            continue;
        }

        b_tbs[b_len] = t as u16;
        b_lcs[b_len] = fin_l_cnt;
        b_lgs[b_len] = fin_l_sum.sum_grad;
        b_lhs[b_len] = fin_l_sum.sum_hess;
        b_rgs[b_len] = right_sum.sum_grad;
        b_rhs[b_len] = right_sum.sum_hess;
        b_len += 1;

        if b_len == 4 {
            let (gains, w_ls, w_rs) =
                eval_batch4_max_delta_step(b_lgs, b_lhs, b_rgs, b_rhs, lambda, step, parent_gain);
            for k in 0..4 {
                let g = gains[k];
                let wl = w_ls[k];
                let wr = w_rs[k];
                if wl.is_finite() && wr.is_finite() && g.is_finite() && g > best_gain {
                    best_gain = g;
                    has_best = true;
                    best_tb = b_tbs[k];
                    best_wl = wl;
                    best_wr = wr;
                    best_ls = HistBin {
                        sum_grad: b_lgs[k],
                        sum_hess: b_lhs[k],
                    };
                    best_rs = HistBin {
                        sum_grad: b_rgs[k],
                        sum_hess: b_rhs[k],
                    };
                    best_lc = b_lcs[k];
                }
            }
            b_len = 0;
        }
    }

    if b_len > 0 {
        for k in b_len..4 {
            b_lgs[k] = 0.0;
            b_lhs[k] = 1.0;
            b_rgs[k] = 0.0;
            b_rhs[k] = 1.0;
        }
        let (gains, w_ls, w_rs) =
            eval_batch4_max_delta_step(b_lgs, b_lhs, b_rgs, b_rhs, lambda, step, parent_gain);
        for k in 0..b_len {
            let g = gains[k];
            let wl = w_ls[k];
            let wr = w_rs[k];
            if wl.is_finite() && wr.is_finite() && g.is_finite() && g > best_gain {
                best_gain = g;
                has_best = true;
                best_tb = b_tbs[k];
                best_wl = wl;
                best_wr = wr;
                best_ls = HistBin {
                    sum_grad: b_lgs[k],
                    sum_hess: b_lhs[k],
                };
                best_rs = HistBin {
                    sum_grad: b_rgs[k],
                    sum_hess: b_rhs[k],
                };
                best_lc = b_lcs[k];
            }
        }
    }

    if !has_best {
        return None;
    }

    let best_rc = parent_count - best_lc;
    Some(CandidateSplit {
        gain: best_gain,
        feature,
        threshold_bin: best_tb,
        default_left: best_lc >= best_rc,
        left_weight: best_wl,
        right_weight: best_wr,
        left_sum: best_ls,
        right_sum: best_rs,
        left_count: best_lc,
        right_count: best_rc,
    })
}

/// Dispatches numerical feature split evaluation, routing the `max_delta_step`-only unconstrained
/// zero-missing path (e.g. `Poisson`) through [`evaluate_numerical_feature_split_fast_max_delta_step`]
/// and all other regimes directly to [`evaluate_numerical_feature_split_with_bounds_backend`].
#[inline]
#[allow(clippy::too_many_arguments)]
fn evaluate_numerical_feature_split_dispatch(
    feature: usize,
    meta: &FeatureColumnMeta,
    hist: &[HistBin],
    counts: &[u32],
    parent_sum: HistBin,
    parent_count: u32,
    parent_weight: f64,
    growth: &TreeGrowthConfig,
    reg: &RegularizationConfig,
    monotone_sign: i8,
    bounds: MonotoneBounds,
    backend: KernelBackend,
) -> Option<CandidateSplit> {
    if reg.reg_alpha == 0.0
        && reg.reg_lambda >= 0.0
        && reg.path_smooth == 0.0
        && monotone_sign == 0
        && bounds.is_unconstrained()
        && let Some(step) = reg.max_delta_step
    {
        let nb = usize::from(meta.num_bins);
        if nb > 1 && counts.len() >= nb && (!meta.has_missing || counts[nb - 1] == 0) {
            return evaluate_numerical_feature_split_fast_max_delta_step(
                feature,
                meta,
                hist,
                counts,
                parent_sum,
                parent_count,
                parent_weight,
                growth,
                reg,
                step,
            );
        }
    }
    evaluate_numerical_feature_split_with_bounds_backend(
        feature,
        meta,
        hist,
        counts,
        parent_sum,
        parent_count,
        parent_weight,
        growth,
        reg,
        monotone_sign,
        bounds,
        backend,
    )
}

/// Dispatches multi-output `VectorLeaf` numerical split evaluation, routing unconstrained nodes
/// (`reg_alpha == 0`, `max_delta_step == None`, `path_smooth == 0`, `monotone_sign == 0`, all
/// bounds unconstrained) to isolated L0 SIMD [`scan_vector_unconstrained_numerical_split`]
/// (`0`-ULP bit-identical to [`evaluate_vector_numerical_feature_split`], zero heap allocations).
#[inline]
#[allow(clippy::too_many_arguments)]
fn evaluate_vector_numerical_feature_split_dispatch(
    feature: usize,
    meta: &FeatureColumnMeta,
    hist: &[HistBin],
    counts: &[u32],
    k_outputs: usize,
    parent_sums: &[HistBin],
    parent_count: u32,
    parent_weights: &[f64],
    growth: &TreeGrowthConfig,
    reg: &RegularizationConfig,
    monotone_sign: i8,
    bounds: &[MonotoneBounds],
    backend: KernelBackend,
    workspace: &mut SplitWorkspace,
) -> Option<VectorCandidateSplit> {
    if k_outputs > 0
        && k_outputs <= 32
        && reg.reg_alpha == 0.0
        && reg.max_delta_step.is_none()
        && reg.path_smooth == 0.0
        && monotone_sign == 0
        && bounds.len() == k_outputs
        && bounds.iter().all(|b| b.is_unconstrained())
    {
        if meta.is_trivial
            || meta.num_bins <= 1
            || parent_sums.len() != k_outputs
            || parent_weights.len() != k_outputs
        {
            return None;
        }
        let nb = usize::from(meta.num_bins);
        if hist.len() < nb.checked_mul(k_outputs)? || counts.len() < nb {
            return None;
        }
        let k_fin = usize::from(meta.num_non_missing_bins());
        if k_fin == 0
            || parent_count < growth.min_child_samples.saturating_mul(2)
            || counts[usize::from(meta.most_freq_bin)] == parent_count
        {
            return None;
        }
        let mut parent_gains = [0.0_f64; 32];
        let mut parent_gain_abs_sum = 0.0_f64;
        for k in 0..k_outputs {
            let b = bounds[k];
            if !b.is_valid()
                || !parent_sums[k].sum_grad.is_finite()
                || !parent_sums[k].sum_hess.is_finite()
                || !parent_weights[k].is_finite()
            {
                return None;
            }
            let pg = leaf_gain_with_bounds(parent_sums[k], reg, parent_weights[k], b);
            if !pg.is_finite() {
                return None;
            }
            parent_gains[k] = pg;
            parent_gain_abs_sum += pg.abs();
        }
        let gain_threshold = growth
            .min_split_gain
            .max(64.0 * f64::EPSILON * parent_gain_abs_sum);
        return scan_vector_unconstrained_numerical_split(
            hist,
            counts,
            nb,
            k_fin,
            meta.has_missing,
            k_outputs,
            parent_sums,
            &parent_gains[..k_outputs],
            parent_count,
            gain_threshold,
            growth.min_child_samples,
            growth.min_child_weight,
            reg.reg_lambda,
            backend,
        )
        .ok()
        .flatten()
        .map(|w| VectorCandidateSplit {
            gain: w.gain,
            feature,
            threshold_bin: w.threshold_bin,
            default_left: w.default_left,
            left_count: w.left_count,
            right_count: w.right_count,
        });
    }
    evaluate_vector_numerical_feature_split(
        feature,
        meta,
        hist,
        counts,
        k_outputs,
        parent_sums,
        parent_count,
        parent_weights,
        growth,
        reg,
        monotone_sign,
        bounds,
        workspace,
    )
}

/// Maximum concurrent stack-allocated worker slots per parallel epoch (`0` heap allocations).
const MAX_PARALLEL_SLOTS: usize = 64;

/// Maximum stack-allocated dynamic work-stealing units for LPT histogram construction,
/// subtraction, and merge (`64` native, `32` under Miri; `0` heap allocations).
#[cfg(not(miri))]
const MAX_HIST_WORK_UNITS: usize = 64;
#[cfg(miri)]
const MAX_HIST_WORK_UNITS: usize = 32;

/// Default maximum chained histogram subtraction depth before forcing exact row recomputation.
///
/// Every subtraction step is additionally guarded per bin by `check_bin_cancellation` (`2^20`
/// mantissa-loss / negative-Hessian trigger), so `32` avoids redundant `>300k`-row larger-child
/// rebuilds on deep asymmetric leaf-wise trees while bounding worst-case cumulative ULP drift.
const DEFAULT_MAX_HIST_SUB_DEPTH: u8 = 32;

/// Minimum leaf row count (`65,536`) before splitting a wide `ColWise` leaf across 2 disjoint
/// `HistogramPool` slots (`2x` execution-group work units in a single barrier epoch).
const COL_TWO_STRIPE_MIN_ROWS: usize = 65_536;

/// Narrow/medium schema (`<= 64` logical features) 2-stripe `ColWise` row threshold (`8,192`)
/// exposing `2 * P` fine-grained `(stripe, group)` LPT units on mid-sized leaves (`S3 gamma`).
const COL_TWO_STRIPE_NARROW_MIN_ROWS: usize = 8_192;

/// Maximum active logical features for the narrow/medium `8,192`-row 2-stripe gate.
const COL_TWO_STRIPE_NARROW_MAX_FEATS: usize = 64;

/// Fixed machine- and thread-independent L2 row tile (`16,384` rows = `192 KiB` of `(grad, idx)`)
/// for deterministic multi-column `ColWise` tiling (`0`-ULP `1T == NT`).
const DET_COL_ROW_TILE: usize = 16_384;

/// Minimum leaf row count (`4,096`) for 2-stripe `(stripe, group)` LPT sub-striping on
/// `VectorFlatState` leaves (`S2 k20-flattree-vl`).
const VECTOR_TWO_STRIPE_MIN_ROWS: usize = 4_096;

/// Returns the active (`tag == 0`) or scratch (`tag == 1`) side of a ping-pong [`DoubleIndexBuf`].
#[inline]
fn indices_side(indices: &DoubleIndexBuf, tag: u8) -> &[u32] {
    if tag == 0 {
        indices.active()
    } else {
        indices.scratch()
    }
}

/// First-principles dense stack-accumulator selection (`OneBuf`/`TwoBuf`/`FourBuf`):
/// - `deterministic == true`: fixed geometry (`FourBuf`, or `OneBuf` when `single_det_1buf`),
///   independent of thread count and `CpuTopology` (`0`-ULP `1T == NT` & cross-machine).
/// - `deterministic == false`: picks the widest accumulator fitting inside `eff_l1d - 2 KiB`
///   (`TwoBuf` = `10 KiB` fits two SMT siblings concurrently inside a `32 KiB` L1d!).
#[inline]
fn select_dense_accum_bufs(
    deterministic: bool,
    single_det_1buf: bool,
    eff_l1d: usize,
    num_bins: u16,
) -> HistAccumBufs {
    if single_det_1buf {
        return HistAccumBufs::OneBuf;
    }
    if deterministic {
        return HistAccumBufs::FourBuf;
    }
    let nb_cap = usize::from(num_bins).min(384);
    let budget = eff_l1d.saturating_sub(2_048);
    if 4usize.saturating_mul(nb_cap).saturating_mul(20) <= budget {
        HistAccumBufs::FourBuf
    } else if 2usize.saturating_mul(nb_cap).saturating_mul(20) <= budget {
        HistAccumBufs::TwoBuf
    } else {
        HistAccumBufs::OneBuf
    }
}

/// Per-core L2 working-set byte ceiling (`256 KiB`) for 2-stripe `ColWise` accumulation.
const COL_TWO_STRIPE_MAX_SLOT_BYTES: usize = 262_144;

/// Minimum leaf row count (`131,072`, `>= 32,768` rows per stripe) before splitting a compact
/// `ColWise` leaf across 4 disjoint stripes (`4x` execution-group work units in one barrier epoch).
const COL_FOUR_STRIPE_MIN_ROWS: usize = 131_072;

/// Per-core L2 working-set byte ceiling (`128 KiB`) for 4-stripe `ColWise` accumulation.
const COL_FOUR_STRIPE_MAX_SLOT_BYTES: usize = 131_072;

/// Maximum training rows for tree-level parallel multi-class (`SeparateTrees`) batching across
/// independent class trees (`1` barrier per round instead of `K * num_leaves` tiny barriers).
const PARALLEL_CLASS_TREE_MAX_ROWS: usize = 65_536;

/// Soft RAM cap (`128 MiB`, half of `HIST_POOL_BUDGET_BYTES` / `OBLIVIOUS_HIST_POOL_BUDGET_BYTES`)
/// for pre-allocated parallel multi-class tree-worker arenas.
const PARALLEL_CLASS_BATCHER_BUDGET_BYTES: usize = 128 * 1024 * 1024;

/// First-principles cost-model weights (nanosecond scale) comparing class-level parallelism
/// (`ParallelClassBatcher`: `min(K, T)` class workers × `threads_per_class`, `1` round barrier)
/// against feature-level parallelism (`ColWise`: `min(G_act, T)` threads, ~2 barriers per built leaf).
const PARALLEL_CLASS_HIST_NS_PER_CELL: f64 = 0.5;
const PARALLEL_CLASS_FAST_BIN_NS: f64 = 1.5;
const PARALLEL_CLASS_GENERAL_BIN_NS: f64 = 16.0;
const PARALLEL_CLASS_LEAF_BARRIER_NS: f64 = 16_000.0;

/// First-principles cost model deciding whether class-level parallel batching
/// (`ParallelClassBatcher`, running `K` independent class trees concurrently in one barrier
/// epoch) beats per-tree feature-parallel `ColWise` across `n_threads`.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn should_enable_parallel_class_batcher(
    num_outputs: usize,
    n_threads: usize,
    n_exec_groups: usize,
    max_tree_leaves: usize,
    total_group_nnz: usize,
    fast_split_bins: usize,
    general_split_bins: usize,
    subsample: f64,
    colsample_frac: f64,
) -> bool {
    should_enable_parallel_class_batcher_with_tpc(
        num_outputs,
        n_threads,
        1,
        n_exec_groups,
        max_tree_leaves,
        total_group_nnz,
        fast_split_bins,
        general_split_bins,
        subsample,
        colsample_frac,
    )
}

/// Generalization of [`should_enable_parallel_class_batcher`] accounting for `threads_per_class`
/// (`>= 1`) inner worker threads assigned to each concurrent class slot (e.g. `Oblivious`
/// `SeparateTrees` with `threads_per_class = (T / K).max(1)`).
#[allow(clippy::too_many_arguments)]
fn should_enable_parallel_class_batcher_with_tpc(
    num_outputs: usize,
    n_threads: usize,
    threads_per_class: usize,
    n_exec_groups: usize,
    max_tree_leaves: usize,
    total_group_nnz: usize,
    fast_split_bins: usize,
    general_split_bins: usize,
    subsample: f64,
    colsample_frac: f64,
) -> bool {
    if num_outputs < 2 || n_threads < 2 || n_exec_groups == 0 {
        return false;
    }
    let col_frac = colsample_frac.clamp(0.0, 1.0);
    let active_groups = ((n_exec_groups as f64) * col_frac).round() as usize;
    let active_groups = active_groups.clamp(1, n_exec_groups);

    let class_workers = num_outputs.min(n_threads);
    let class_waves = num_outputs.div_ceil(class_workers);
    let tpc = threads_per_class.max(1);
    let inner_workers = active_groups.min(tpc);
    let inner_waves = active_groups.div_ceil(inner_workers);
    let inner_c = (active_groups as f64) / (inner_waves as f64);
    let c_class = (((num_outputs as f64) / (class_waves as f64)) * inner_c).min(n_threads as f64);

    let feat_workers = active_groups.min(n_threads);
    let feat_waves = active_groups.div_ceil(feat_workers);
    let c_feat = (active_groups as f64) / (feat_waves as f64);

    if c_class >= c_feat {
        return true;
    }

    let leaves = (max_tree_leaves.max(2)) as f64;
    let depth_est = leaves.log2().max(1.0);
    let row_frac = subsample.clamp(0.0, 1.0);
    // Smaller-child histogram subtraction builds roughly `(1 + 0.5 * log2(L))` full-dataset
    // passes distributed across `L` built leaves.
    let hist_cells_per_leaf =
        ((total_group_nnz as f64) * row_frac * col_frac) * (1.0 + 0.5 * depth_est) / leaves;
    let hist_ns = hist_cells_per_leaf * PARALLEL_CLASS_HIST_NS_PER_CELL;
    let split_ns = ((fast_split_bins as f64) * PARALLEL_CLASS_FAST_BIN_NS
        + (general_split_bins as f64) * PARALLEL_CLASS_GENERAL_BIN_NS)
        * col_frac;
    let leaf_compute_ns = hist_ns + split_ns;
    let lost_parallel_ns = leaf_compute_ns * ((1.0 / c_class) - (1.0 / c_feat));
    lost_parallel_ns < PARALLEL_CLASS_LEAF_BARRIER_NS
}

/// Soft RAM budget (`256 MiB`) capping the number of pre-allocated leaf histogram pool slots.
const HIST_POOL_BUDGET_BYTES: usize = 256 * 1024 * 1024;

/// 64-entry L1 dTLB & per-core L2 working-set ceiling for row-wise histograms
/// (`64 * 4 KiB = 256 KiB`, corresponding to `B_slot <= 13_104` padded bins).
const ROW_WISE_MAX_HIST_BYTES: usize = 262_144;

/// Maximum active execution groups for `ParallelMode::Auto` to favor `RowMajorMultiValBin`
/// (`G_act <= 24` under `deterministic = true`; `G_act <= max(2 * T, 24)` otherwise).
const ROW_WISE_MAX_AUTO_GROUPS: usize = 24;

/// Minimum leaf row count before `ParallelMode::Auto` switches to `RowMajorMultiValBin`.
const ROW_WISE_AUTO_MIN_ROWS: usize = 4_096;

/// L1d cache working-set ceiling (`48 KiB`) above which per-thread row-wise histogram buffers
/// spill out of L1d into L2.
const ROW_WISE_L1D_HIST_BYTES: usize = 49_152;

/// Minimum active histogram bins before parallelizing whole-slot merge or subtraction across `pool`.
const PARALLEL_BIN_WORK_THRESHOLD: usize = 2_048;

/// Target histogram row-bin work units (`~2.5 µs` of column/bundle work) per active worker thread
/// for proportional column-wise thread sizing (`1..=pool.num_threads()`).
#[cfg(not(miri))]
const HIST_WORK_PER_THREAD: usize = 3_072;
#[cfg(miri)]
const HIST_WORK_PER_THREAD: usize = 64;

/// Minimum rows before parallelizing leaf block-total reductions across `pool`.
#[cfg(not(miri))]
const PARALLEL_TOTAL_MIN_ROWS: usize = 32_768;
#[cfg(miri)]
const PARALLEL_TOTAL_MIN_ROWS: usize = 64;

/// Minimum in-bag rows before parallelizing 64B-slab-disjoint leaf score accumulation across `pool`.
const PARALLEL_INBAG_SCORE_MIN_ROWS: usize = 8_192;

/// Target nanosecond-calibrated split-evaluation / fused-subtraction work per active worker thread.
#[cfg(not(miri))]
const SPLIT_WORK_NS_PER_THREAD: usize = 3_500;
#[cfg(miri)]
const SPLIT_WORK_NS_PER_THREAD: usize = 64;

/// Pure dataset-geometry predicate deciding whether `ParallelMode::Auto` belongs to the
/// `RowMajorMultiValBin` (`RowWise`) deterministic family, with zero dependence on thread count.
///
/// Requires BOTH the execution-group count AND the logical active feature count to stay within
/// [`ROW_WISE_MAX_AUTO_GROUPS`] so wide EFB-bundled schemas (e.g. 54 features bundled into 15
/// execution groups whose 58 KiB slot exceeds L1d) run single-pass 4-buffer AVX2 `ColWise`
/// without materializing an unused `RowMajorMultiValBin` table or falling into 1-buffer merges.
#[inline]
pub(crate) fn auto_row_wise_dataset_eligible(
    n_rows: usize,
    bytes_per_slot_raw: usize,
    min_active_groups: usize,
    min_active_features: usize,
) -> bool {
    n_rows >= ROW_WISE_AUTO_MIN_ROWS
        && bytes_per_slot_raw <= ROW_WISE_L1D_HIST_BYTES
        && min_active_groups > 0
        && min_active_groups <= ROW_WISE_MAX_AUTO_GROUPS
        && min_active_features <= ROW_WISE_MAX_AUTO_GROUPS
}

/// Minimum OOB rows before parallelizing quantized OOB score updates across `pool`.
const PARALLEL_OOB_MIN_ROWS: usize = 1_024;

/// Minimum `node_features` count before parallelizing split evaluation across `pool`.
const PARALLEL_SPLIT_MIN_FEATURES: usize = 4;

/// Sentinel bin index marking an unseen/missing value in a quantized validation block
/// (`num_bins <= u16::MAX` guarantees valid bin indices are strictly `< u16::MAX`).
pub(crate) const EVAL_UNSEEN_MISSING_BIN: u16 = u16::MAX;

/// Soft cap (`64 MiB` = `8_388_608` words) on eager `CompiledTreeBuffer::cat_bitsets` capacity
/// pre-reservation for extreme-cardinality categorical schemas.
const MAX_EAGER_CAT_BITSET_WORDS: usize = 8_388_608;

/// Reusable pre-allocated output buffers receiving a compiled topological decision tree from
/// [`GbdtWorkspace::build_next_tree_into_buffer`] with zero heap allocations.
#[derive(Clone, Debug)]
pub struct CompiledTreeBuffer {
    /// Compiled BFS-ordered 32-byte [`TreeNode`] entries (`len == 2 * num_leaves - 1`).
    pub nodes: Vec<TreeNode>,
    /// Compiled cold per-node [`TreeNodeStat`] metadata aligned 1:1 with `nodes`.
    pub stats: Vec<TreeNodeStat>,
    /// Compiled complement-aware raw-category `u64` bitset words referenced by categorical nodes.
    pub cat_bitsets: Vec<u64>,
    /// Per-leaf output vector dimensionality (`1` for scalar trees, `K >= 2` for vector-leaf).
    pub leaf_vector_dim: u32,
    /// Contiguous `num_leaves * leaf_vector_dim` vector-leaf slab (empty when `leaf_vector_dim == 1`).
    pub leaf_values: Vec<f64>,
    /// Exact number of terminal leaves (`>= 1`).
    pub num_leaves: u32,
    /// Maximum topological depth from root `0` (`0` for a 1-leaf stump).
    pub max_depth: u32,
}

impl CompiledTreeBuffer {
    /// Pre-allocates node and stat buffers for trees with up to `max_leaves` leaves.
    pub fn with_max_leaves(max_leaves: usize) -> Self {
        Self::with_capacities(max_leaves, 0)
    }

    /// Pre-allocates node, stat, and categorical raw-bitset buffers for trees with up to
    /// `max_leaves` leaves and `cat_bitset_words` total raw bitset `u64` words.
    pub fn with_capacities(max_leaves: usize, cat_bitset_words: usize) -> Self {
        Self::with_capacities_and_leaf_dim(max_leaves, cat_bitset_words, 1)
    }

    /// Pre-allocates node, stat, categorical raw-bitset, and vector-leaf buffers for trees with
    /// up to `max_leaves` leaves, `cat_bitset_words` bitset words, and `leaf_vector_dim` outputs.
    pub fn with_capacities_and_leaf_dim(
        max_leaves: usize,
        cat_bitset_words: usize,
        leaf_vector_dim: u32,
    ) -> Self {
        let max_nodes = max_leaves.max(1).saturating_mul(2).saturating_sub(1);
        let dim = leaf_vector_dim.max(1);
        let leaf_vals_cap = if dim >= 2 {
            max_leaves.max(1).saturating_mul(dim as usize)
        } else {
            0
        };
        Self {
            nodes: Vec::with_capacity(max_nodes),
            stats: Vec::with_capacity(max_nodes),
            cat_bitsets: Vec::with_capacity(cat_bitset_words),
            leaf_vector_dim: dim,
            leaf_values: Vec::with_capacity(leaf_vals_cap),
            num_leaves: 0,
            max_depth: 0,
        }
    }

    /// Converts the currently buffered tree into a validated 64-byte aligned [`FlatTree`].
    pub fn to_flat_tree(&self, n_features: usize) -> Result<FlatTree> {
        if self.leaf_vector_dim <= 1 {
            FlatTree::try_new(
                n_features,
                &self.nodes,
                Some(self.stats.clone()),
                self.cat_bitsets.clone(),
            )
        } else {
            FlatTree::try_new_vector(
                n_features,
                &self.nodes,
                self.leaf_vector_dim,
                Some(&self.leaf_values),
                Some(self.stats.clone()),
                self.cat_bitsets.clone(),
            )
        }
    }
}

/// 128-byte `CachePadded` per-thread scratch workspace owned by `TrainingScratchArena`.
#[derive(Debug)]
struct ThreadBuildScratch {
    /// Per-thread full-slot histogram accumulator for row-block-parallel mode (empty if unused).
    local_hist: AlignedVec<HistBin, 64>,
    /// Per-thread full-slot count accumulator for row-block-parallel mode (empty if unused).
    local_counts: AlignedVec<u32, 64>,
    /// Single-feature block histogram scratch (`len == max_feature_bins`) for deterministic ColWise.
    col_block_hist: AlignedVec<HistBin, 64>,
    /// Single-feature block count scratch (`len == max_feature_bins`) for deterministic ColWise.
    col_block_counts: AlignedVec<u32, 64>,
    /// Per-thread chunk gradient sum for non-deterministic row-wise mode.
    chunk_total: HistBin,
    /// Thread-local winning split candidate during parallel split finding (or smaller child in
    /// fused subtract+dual-split epochs).
    best_split: Option<CandidateSplit>,
    /// Whether `best_split` is a categorical feature split.
    best_is_cat: bool,
    /// First structured error encountered during parallel categorical split finding (or smaller
    /// child in fused epochs).
    split_err: Option<ArborError>,
    /// Feature index associated with `split_err` (`usize::MAX` if no error) for deterministic
    /// earliest-feature error reporting under dynamic work stealing.
    split_err_feat: usize,
    /// Thread-local winning split candidate for the larger child during fused subtract+dual-split.
    best_split_large: Option<CandidateSplit>,
    /// Whether `best_split_large` is a categorical feature split.
    best_is_cat_large: bool,
    /// First structured error encountered for the larger child during fused subtract+dual-split.
    split_err_large: Option<ArborError>,
    /// Feature index associated with `split_err_large` (`usize::MAX` if no error).
    split_err_feat_large: usize,
    /// Saved winning categorical left-bin list for the larger child during fused subtract+dual-split.
    best_cat_left_bins_large: Vec<u16>,
    /// Pre-allocated Fisher categorical split scratch for this thread.
    split_ws: SplitWorkspace,
}

/// Pre-allocated O(1)/LRU leaf-histogram slot allocator for [`arborsum_core::arena::HistogramPool`].
#[derive(Debug)]
struct HistSlotManager {
    num_slots: usize,
    owner: Vec<Option<usize>>,
    last_used: Vec<u64>,
    free_stack: Vec<usize>,
    clock: u64,
}

impl HistSlotManager {
    fn new(num_slots: usize) -> Self {
        let mut mgr = Self {
            num_slots,
            owner: vec![None; num_slots],
            last_used: vec![0; num_slots],
            free_stack: Vec::with_capacity(num_slots),
            clock: 0,
        };
        mgr.reset();
        mgr
    }

    fn reset(&mut self) {
        self.owner.fill(None);
        self.last_used.fill(0);
        self.free_stack.clear();
        for s in (0..self.num_slots).rev() {
            self.free_stack.push(s);
        }
        self.clock = 0;
    }

    fn acquire(
        &mut self,
        owner_node: usize,
        pinned_slot: Option<usize>,
        build_nodes: &mut [BuildNode],
    ) -> usize {
        self.clock = self.clock.wrapping_add(1);
        if let Some(slot) = self.free_stack.pop() {
            self.owner[slot] = Some(owner_node);
            self.last_used[slot] = self.clock;
            return slot;
        }

        // All slots live: deterministically evict least-recently-used unpinned slot.
        let mut victim = 0usize;
        let mut found = false;
        let mut oldest_tick = u64::MAX;
        for (s, &tick) in self.last_used.iter().enumerate() {
            if Some(s) == pinned_slot {
                continue;
            }
            if !found || tick < oldest_tick {
                found = true;
                oldest_tick = tick;
                victim = s;
            }
        }
        debug_assert!(found, "HistSlotManager requires at least 2 slots");
        if let Some(prev_node) = self.owner[victim] {
            build_nodes[prev_node].hist_slot = None;
        }
        self.owner[victim] = Some(owner_node);
        self.last_used[victim] = self.clock;
        victim
    }

    fn transfer(&mut self, slot: usize, new_owner: usize) {
        self.clock = self.clock.wrapping_add(1);
        self.owner[slot] = Some(new_owner);
        self.last_used[slot] = self.clock;
    }

    #[inline]
    fn try_acquire_temp(&mut self) -> Option<usize> {
        let slot = self.free_stack.pop()?;
        self.owner[slot] = Some(usize::MAX);
        Some(slot)
    }

    fn release(&mut self, slot: usize) {
        if self.owner[slot].is_some() {
            self.owner[slot] = None;
            self.last_used[slot] = 0;
            self.free_stack.push(slot);
        }
    }
}

/// Internal tree-building node descriptor stored in pre-allocated `GbdtWorkspace::build_nodes`.
#[derive(Clone, Copy, Debug)]
struct BuildNode {
    range: NodeRange,
    depth: u32,
    parent_build_id: u32,
    sum: HistBin,
    count: u32,
    unshrunk_weight: f64,
    bounds: MonotoneBounds,
    hist_slot: Option<usize>,
    sub_depth: u8,
    buf_tag: u8,
    range_sorted: bool,
    split_feature: u32,
    split_threshold_bin: u16,
    split_default_left: bool,
    split_is_categorical: bool,
    split_gain: f64,
    left_child: u32,
    right_child: u32,
}

impl BuildNode {
    #[inline]
    #[allow(clippy::too_many_arguments)]
    const fn new_leaf(
        range: NodeRange,
        depth: u32,
        parent_build_id: u32,
        sum: HistBin,
        count: u32,
        unshrunk_weight: f64,
        bounds: MonotoneBounds,
        range_sorted: bool,
    ) -> Self {
        Self {
            range,
            depth,
            parent_build_id,
            sum,
            count,
            unshrunk_weight,
            bounds,
            hist_slot: None,
            sub_depth: 0,
            buf_tag: 0,
            range_sorted,
            split_feature: 0,
            split_threshold_bin: 0,
            split_default_left: false,
            split_is_categorical: false,
            split_gain: 0.0,
            left_child: LEAF_NODE_INDEX,
            right_child: LEAF_NODE_INDEX,
        }
    }

    #[inline]
    const fn with_buf_tag(mut self, buf_tag: u8) -> Self {
        self.buf_tag = buf_tag;
        self
    }

    #[inline]
    const fn is_leaf(&self) -> bool {
        self.left_child == LEAF_NODE_INDEX
    }
}

/// Pending split entry stored in [`ExpandHeap`].
#[derive(Clone, Copy, Debug)]
struct QueueEntry {
    build_node_id: usize,
    depth: u32,
    split: CandidateSplit,
    is_categorical: bool,
}

#[inline]
fn queue_entry_higher_priority(a: &QueueEntry, b: &QueueEntry, depth_wise: bool) -> bool {
    if depth_wise {
        (a.depth, a.build_node_id) < (b.depth, b.build_node_id)
    } else if a.split.gain != b.split.gain {
        a.split.gain > b.split.gain
    } else {
        a.build_node_id < b.build_node_id
    }
}

/// Zero-allocation pre-reserved binary heap ordering pending leaf splits for both
/// `LeafWise` `(gain DESC, build_node_id ASC)` and `DepthWise` `(depth ASC, build_node_id ASC)`.
#[derive(Debug)]
struct ExpandHeap {
    entries: Vec<QueueEntry>,
}

impl ExpandHeap {
    fn with_capacity(capacity: usize) -> Self {
        Self {
            entries: Vec::with_capacity(capacity),
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.entries.clear();
    }

    fn push(&mut self, entry: QueueEntry, depth_wise: bool) {
        self.entries.push(entry);
        let mut idx = self.entries.len() - 1;
        while idx > 0 {
            let parent = (idx - 1) / 2;
            if queue_entry_higher_priority(&self.entries[idx], &self.entries[parent], depth_wise) {
                self.entries.swap(idx, parent);
                idx = parent;
            } else {
                break;
            }
        }
    }

    fn pop(&mut self, depth_wise: bool) -> Option<QueueEntry> {
        if self.entries.is_empty() {
            return None;
        }
        let top = self.entries.swap_remove(0);
        let len = self.entries.len();
        let mut idx = 0usize;
        loop {
            let left = 2 * idx + 1;
            if left >= len {
                break;
            }
            let right = left + 1;
            let best_child = if right < len
                && queue_entry_higher_priority(
                    &self.entries[right],
                    &self.entries[left],
                    depth_wise,
                ) {
                right
            } else {
                left
            };
            if queue_entry_higher_priority(
                &self.entries[best_child],
                &self.entries[idx],
                depth_wise,
            ) {
                self.entries.swap(idx, best_child);
                idx = best_child;
            } else {
                break;
            }
        }
        Some(top)
    }
}

/// Compact quantized-bin tree node enabling zero-raw-matrix OOB and incremental validation score
/// updates across both numerical and Fisher categorical splits.
#[derive(Clone, Copy, Debug)]
struct QuantTreeNode {
    feature: u32,
    threshold_bin: u16,
    missing_bin: Option<u16>,
    default_left: bool,
    is_leaf: bool,
    is_categorical: bool,
    cat_bitset_offset: u32,
    cat_bitset_words: u16,
    left_child: u32,
    right_child: u32,
    shrunk_leaf_value: f64,
}

/// Domain separator mixed into `determinism.seed` when `DartConfig::drop_seed` is `None`.
const DART_SEED_DOMAIN: u64 = 0x4441_5254_5F44_5250; // "DART_DRP"

/// Flat span inside `GbdtWorkspace::{dart_quant_nodes, dart_quant_cat_bitsets}` for one DART tree.
#[derive(Clone, Copy, Debug)]
struct DartTreeSpan {
    node_start: usize,
    node_len: usize,
    cat_start: usize,
    cat_len: usize,
}

/// Unsorted sparse indexed single-pass histogram builder matching `arborsum-core`'s sorted
/// `sparse_indexed_impl` MFB reconstruction (`leaf_total - non_mfb_sum` with guarded
/// cancellation fallback) bit-for-bit (`0` ULP) so shuffled `FitOptions::with_train_rows`
/// matches materialized `QuantizedDataset::slice_rows` to `0` ULPs on standalone sparse columns.
#[allow(clippy::too_many_arguments)]
fn build_sparse_column_unsorted_mfb_match<G: GradSample>(
    col: &FeatureColumn,
    meta: &FeatureColumnMeta,
    leaf_indices: &[u32],
    leaf_grads: &[G],
    leaf_total: HistBin,
    dst_b: &mut [HistBin],
    dst_c: &mut [u32],
) -> Result<()> {
    const CTX: &str = "build_sparse_column_unsorted_mfb_match";
    let nb = usize::from(meta.num_bins);
    let mfb = usize::from(meta.most_freq_bin);
    if nb == 0 || mfb >= nb || dst_b.len() < nb || dst_c.len() < nb {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!(
                "invalid sparse histogram shape: num_bins={nb}, most_freq_bin={mfb}, dst_b={}, dst_c={}",
                dst_b.len(),
                dst_c.len()
            ),
        });
    }
    if leaf_indices.len() != leaf_grads.len() {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: leaf_indices.len(),
            actual: leaf_grads.len(),
        });
    }
    let Ok(leaf_count) = u32::try_from(leaf_indices.len()) else {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("index count {} exceeds u32::MAX", leaf_indices.len()),
        });
    };
    dst_b[..nb].fill(HistBin::zero());
    dst_c[..nb].fill(0);
    if leaf_count == 0 {
        return Ok(());
    }

    let mut non_mfb_sum = HistBin::zero();
    let mut non_mfb_count = 0u32;
    let row_indices_slice: &[u32] = match col {
        FeatureColumn::SparseU8 {
            num_rows,
            row_indices,
            bins,
            most_freq_bin,
        } => {
            if usize::from(*most_freq_bin) != mfb {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "SparseU8 most_freq_bin ({most_freq_bin}) != meta.most_freq_bin ({mfb})"
                    ),
                });
            }
            let r_idx = row_indices.as_slice();
            let b_slice = bins.as_slice();
            for (&rid, &gh) in leaf_indices.iter().zip(leaf_grads.iter()) {
                if (rid as usize) >= *num_rows {
                    return Err(ArborError::InvalidData {
                        context: CTX,
                        reason: format!("row index {rid} out of bounds for num_rows={num_rows}"),
                    });
                }
                if let Ok(p) = r_idx.binary_search(&rid) {
                    let b = usize::from(b_slice[p]);
                    if b >= nb || b == mfb {
                        return Err(ArborError::InvalidData {
                            context: CTX,
                            reason: format!(
                                "invalid sparse bin {b} at entry {p} (num_bins={nb}, mfb={mfb})"
                            ),
                        });
                    }
                    gh.accumulate_into(&mut dst_b[b]);
                    dst_c[b] += 1;
                    gh.accumulate_into(&mut non_mfb_sum);
                    non_mfb_count += 1;
                }
            }
            r_idx
        }
        FeatureColumn::SparseU16 {
            num_rows,
            row_indices,
            bins,
            most_freq_bin,
        } => {
            if usize::from(*most_freq_bin) != mfb {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "SparseU16 most_freq_bin ({most_freq_bin}) != meta.most_freq_bin ({mfb})"
                    ),
                });
            }
            let r_idx = row_indices.as_slice();
            let b_slice = bins.as_slice();
            for (&rid, &gh) in leaf_indices.iter().zip(leaf_grads.iter()) {
                if (rid as usize) >= *num_rows {
                    return Err(ArborError::InvalidData {
                        context: CTX,
                        reason: format!("row index {rid} out of bounds for num_rows={num_rows}"),
                    });
                }
                if let Ok(p) = r_idx.binary_search(&rid) {
                    let b = usize::from(b_slice[p]);
                    if b >= nb || b == mfb {
                        return Err(ArborError::InvalidData {
                            context: CTX,
                            reason: format!(
                                "invalid sparse bin {b} at entry {p} (num_bins={nb}, mfb={mfb})"
                            ),
                        });
                    }
                    gh.accumulate_into(&mut dst_b[b]);
                    dst_c[b] += 1;
                    gh.accumulate_into(&mut non_mfb_sum);
                    non_mfb_count += 1;
                }
            }
            r_idx
        }
        _ => unreachable!("called only for SparseU8/SparseU16"),
    };

    let mfb_count = leaf_count - non_mfb_count;
    dst_c[mfb] = mfb_count;
    if mfb_count == 0 {
        dst_b[mfb] = HistBin::zero();
    } else if non_mfb_count == 0 {
        dst_b[mfb] = leaf_total;
    } else {
        let mut parent_b = [leaf_total];
        let mut parent_c = [leaf_count];
        let sib_b = [non_mfb_sum];
        let sib_c = [non_mfb_count];
        let status = subtract_histograms_in_place(
            &mut parent_b,
            &mut parent_c,
            &sib_b,
            &sib_c,
            KernelBackend::Auto,
        )?;
        if status == SubtractionStatus::Exact {
            dst_b[mfb] = parent_b[0];
        } else {
            let mut mfb_hist = HistBin::zero();
            for (&rid, &gh) in leaf_indices.iter().zip(leaf_grads.iter()) {
                if row_indices_slice.binary_search(&rid).is_err() {
                    gh.accumulate_into(&mut mfb_hist);
                }
            }
            dst_b[mfb] = mfb_hist;
        }
    }
    Ok(())
}

/// Internal monomorphization bridge unifying `GradHess` (`F32`) and `GradHessF64` (`F64`)
/// across all column, EFB bundle, and `RowMajorMultiValBin` histogram builders with zero code
/// duplication and zero impact on the default `F32` AVX2 hot path.
trait GbdtGradExt: GradSample {
    #[allow(clippy::too_many_arguments)]
    fn build_column_single_pass(
        col: &FeatureColumn,
        meta: &arborsum_core::dataset::FeatureColumnMeta,
        range: NodeRange,
        is_contiguous: bool,
        leaf_indices: &[u32],
        leaf_grads: &[Self],
        known_sorted: Option<bool>,
        leaf_total: HistBin,
        deterministic_1buf: bool,
        dense_bufs: HistAccumBufs,
        overwrite: bool,
        dst_b: &mut [HistBin],
        dst_c: &mut [u32],
    ) -> Result<()>;

    #[allow(clippy::too_many_arguments)]
    fn accum_bundle_dense_tile(
        col: &BundledColumn,
        total_bins: u16,
        range: NodeRange,
        is_contiguous: bool,
        leaf_indices: &[u32],
        leaf_grads: &[Self],
        lut: &[u32],
        dst_b: &mut [HistBin],
        dst_c: &mut [u32],
    ) -> Result<()>;

    #[allow(clippy::too_many_arguments)]
    fn build_column_det_multi_block(
        col: &FeatureColumn,
        meta: &arborsum_core::dataset::FeatureColumnMeta,
        range: NodeRange,
        is_contiguous: bool,
        known_sorted: Option<bool>,
        leaf_indices: &[u32],
        grads_all: &[Self],
        ordered_grads: &[Self],
        block_totals: &[HistBin],
        b_row: usize,
        tmp_bins: &mut [HistBin],
        tmp_counts: &mut [u32],
        dst_b: &mut [HistBin],
        dst_c: &mut [u32],
    ) -> Result<()>;

    #[allow(clippy::too_many_arguments)]
    fn build_bundle_single_pass(
        bundle: &arborsum_core::dataset::FeatureBundle,
        range: NodeRange,
        is_contiguous: bool,
        leaf_indices: &[u32],
        leaf_grads: &[Self],
        known_sorted: Option<bool>,
        leaf_total: HistBin,
        slot_start: usize,
        lut: &[u32],
        active_flags: Option<&[bool]>,
        deterministic_1buf: bool,
        dst_b: &mut [HistBin],
        dst_c: &mut [u32],
    ) -> Result<()>;

    #[allow(clippy::too_many_arguments)]
    fn build_bundle_det_multi_block(
        bundle: &arborsum_core::dataset::FeatureBundle,
        range: NodeRange,
        is_contiguous: bool,
        known_sorted: Option<bool>,
        leaf_indices: &[u32],
        grads_all: &[Self],
        ordered_grads: &[Self],
        block_totals: &[HistBin],
        b_row: usize,
        slot_start: usize,
        lut: &[u32],
        active_flags: Option<&[bool]>,
        tmp_bins: &mut [HistBin],
        tmp_counts: &mut [u32],
        dst_b: &mut [HistBin],
        dst_c: &mut [u32],
    ) -> Result<()>;

    #[allow(clippy::too_many_arguments)]
    fn rmb_build_block_contiguous(
        rmb: &RowMajorMultiValBin,
        row_range: Range<usize>,
        grads: &[Self],
        block_total: HistBin,
        active_groups: Option<&[u32]>,
        active_chunk_mask: Option<&[u64]>,
        dst_bins: &mut [HistBin],
        dst_counts: &mut [u32],
    ) -> Result<()>;

    #[allow(clippy::too_many_arguments)]
    fn rmb_build_block_indexed(
        rmb: &RowMajorMultiValBin,
        indices: &[u32],
        ordered_grads: &[Self],
        block_total: HistBin,
        active_groups: Option<&[u32]>,
        active_chunk_mask: Option<&[u64]>,
        dst_bins: &mut [HistBin],
        dst_counts: &mut [u32],
    ) -> Result<()>;
}

impl GbdtGradExt for GradHess {
    #[inline]
    fn build_column_single_pass(
        col: &FeatureColumn,
        meta: &arborsum_core::dataset::FeatureColumnMeta,
        range: NodeRange,
        is_contiguous: bool,
        leaf_indices: &[u32],
        leaf_grads: &[Self],
        known_sorted: Option<bool>,
        leaf_total: HistBin,
        deterministic_1buf: bool,
        dense_bufs: HistAccumBufs,
        overwrite: bool,
        dst_b: &mut [HistBin],
        dst_c: &mut [u32],
    ) -> Result<()> {
        if deterministic_1buf && overwrite {
            if is_contiguous {
                build_column_histogram_det_block_contiguous(
                    col,
                    meta,
                    range.as_range(),
                    leaf_grads,
                    leaf_total,
                    dst_b,
                    dst_c,
                )
            } else {
                build_column_histogram_det_block_indexed(
                    col,
                    meta,
                    leaf_indices,
                    leaf_grads,
                    known_sorted,
                    leaf_total,
                    dst_b,
                    dst_c,
                )
            }
        } else if is_contiguous {
            build_column_histogram_contiguous_with_bufs(
                col,
                meta,
                range.as_range(),
                leaf_grads,
                leaf_total,
                dense_bufs,
                overwrite,
                dst_b,
                dst_c,
                KernelBackend::Auto,
            )
        } else if known_sorted != Some(true)
            && matches!(
                col,
                FeatureColumn::SparseU8 { .. } | FeatureColumn::SparseU16 { .. }
            )
        {
            build_sparse_column_unsorted_mfb_match(
                col,
                meta,
                leaf_indices,
                leaf_grads,
                leaf_total,
                dst_b,
                dst_c,
            )
        } else {
            build_column_histogram_indexed_with_bufs(
                col,
                meta,
                leaf_indices,
                leaf_grads,
                known_sorted,
                leaf_total,
                dense_bufs,
                overwrite,
                dst_b,
                dst_c,
                KernelBackend::Auto,
            )
        }
    }

    #[inline]
    fn accum_bundle_dense_tile(
        col: &BundledColumn,
        total_bins: u16,
        range: NodeRange,
        is_contiguous: bool,
        leaf_indices: &[u32],
        leaf_grads: &[Self],
        lut: &[u32],
        dst_b: &mut [HistBin],
        dst_c: &mut [u32],
    ) -> Result<()> {
        if is_contiguous {
            accum_bundle_dense_tile_contiguous(
                col,
                total_bins,
                range.as_range(),
                leaf_grads,
                lut,
                dst_b,
                dst_c,
                KernelBackend::Auto,
            )
        } else {
            accum_bundle_dense_tile_indexed(
                col,
                total_bins,
                leaf_indices,
                leaf_grads,
                lut,
                dst_b,
                dst_c,
                KernelBackend::Auto,
            )
        }
    }

    #[inline]
    fn build_column_det_multi_block(
        col: &FeatureColumn,
        meta: &arborsum_core::dataset::FeatureColumnMeta,
        range: NodeRange,
        is_contiguous: bool,
        known_sorted: Option<bool>,
        leaf_indices: &[u32],
        grads_all: &[Self],
        ordered_grads: &[Self],
        block_totals: &[HistBin],
        b_row: usize,
        tmp_bins: &mut [HistBin],
        tmp_counts: &mut [u32],
        dst_b: &mut [HistBin],
        dst_c: &mut [u32],
    ) -> Result<()> {
        if is_contiguous {
            build_column_histogram_det_multi_block_contiguous(
                col,
                meta,
                range.as_range(),
                &grads_all[range.as_range()],
                block_totals,
                b_row,
                tmp_bins,
                tmp_counts,
                dst_b,
                dst_c,
            )
        } else {
            build_column_histogram_det_multi_block_indexed(
                col,
                meta,
                leaf_indices,
                ordered_grads,
                known_sorted,
                block_totals,
                b_row,
                tmp_bins,
                tmp_counts,
                dst_b,
                dst_c,
            )
        }
    }

    #[inline]
    fn build_bundle_single_pass(
        bundle: &arborsum_core::dataset::FeatureBundle,
        range: NodeRange,
        is_contiguous: bool,
        leaf_indices: &[u32],
        leaf_grads: &[Self],
        known_sorted: Option<bool>,
        leaf_total: HistBin,
        slot_start: usize,
        lut: &[u32],
        active_flags: Option<&[bool]>,
        deterministic_1buf: bool,
        dst_b: &mut [HistBin],
        dst_c: &mut [u32],
    ) -> Result<()> {
        if is_contiguous {
            bundle.build_histograms_contiguous(
                range.as_range(),
                leaf_grads,
                leaf_total,
                slot_start,
                lut,
                active_flags,
                deterministic_1buf,
                dst_b,
                dst_c,
            )
        } else {
            bundle.build_histograms_indexed(
                leaf_indices,
                leaf_grads,
                known_sorted,
                leaf_total,
                slot_start,
                lut,
                active_flags,
                deterministic_1buf,
                dst_b,
                dst_c,
            )
        }
    }

    #[inline]
    fn build_bundle_det_multi_block(
        bundle: &arborsum_core::dataset::FeatureBundle,
        range: NodeRange,
        is_contiguous: bool,
        known_sorted: Option<bool>,
        leaf_indices: &[u32],
        grads_all: &[Self],
        ordered_grads: &[Self],
        block_totals: &[HistBin],
        b_row: usize,
        slot_start: usize,
        lut: &[u32],
        active_flags: Option<&[bool]>,
        tmp_bins: &mut [HistBin],
        tmp_counts: &mut [u32],
        dst_b: &mut [HistBin],
        dst_c: &mut [u32],
    ) -> Result<()> {
        if is_contiguous {
            bundle.build_histograms_det_multi_block_contiguous(
                range.as_range(),
                &grads_all[range.as_range()],
                block_totals,
                b_row,
                slot_start,
                lut,
                active_flags,
                tmp_bins,
                tmp_counts,
                dst_b,
                dst_c,
            )
        } else {
            bundle.build_histograms_det_multi_block_indexed(
                leaf_indices,
                ordered_grads,
                known_sorted,
                block_totals,
                b_row,
                slot_start,
                lut,
                active_flags,
                tmp_bins,
                tmp_counts,
                dst_b,
                dst_c,
            )
        }
    }

    #[inline]
    fn rmb_build_block_contiguous(
        rmb: &RowMajorMultiValBin,
        row_range: Range<usize>,
        grads: &[Self],
        block_total: HistBin,
        active_groups: Option<&[u32]>,
        active_chunk_mask: Option<&[u64]>,
        dst_bins: &mut [HistBin],
        dst_counts: &mut [u32],
    ) -> Result<()> {
        rmb.build_block_contiguous(
            row_range,
            grads,
            block_total,
            active_groups,
            active_chunk_mask,
            dst_bins,
            dst_counts,
        )
    }

    #[inline]
    fn rmb_build_block_indexed(
        rmb: &RowMajorMultiValBin,
        indices: &[u32],
        ordered_grads: &[Self],
        block_total: HistBin,
        active_groups: Option<&[u32]>,
        active_chunk_mask: Option<&[u64]>,
        dst_bins: &mut [HistBin],
        dst_counts: &mut [u32],
    ) -> Result<()> {
        rmb.build_block_indexed(
            indices,
            ordered_grads,
            block_total,
            active_groups,
            active_chunk_mask,
            dst_bins,
            dst_counts,
        )
    }
}

impl GbdtGradExt for GradHessF64 {
    #[inline]
    fn build_column_single_pass(
        col: &FeatureColumn,
        meta: &arborsum_core::dataset::FeatureColumnMeta,
        range: NodeRange,
        is_contiguous: bool,
        leaf_indices: &[u32],
        leaf_grads: &[Self],
        known_sorted: Option<bool>,
        leaf_total: HistBin,
        deterministic_1buf: bool,
        dense_bufs: HistAccumBufs,
        overwrite: bool,
        dst_b: &mut [HistBin],
        dst_c: &mut [u32],
    ) -> Result<()> {
        if deterministic_1buf && overwrite {
            if is_contiguous {
                build_column_histogram_det_block_contiguous_f64(
                    col,
                    meta,
                    range.as_range(),
                    leaf_grads,
                    leaf_total,
                    dst_b,
                    dst_c,
                )
            } else {
                build_column_histogram_det_block_indexed_f64(
                    col,
                    meta,
                    leaf_indices,
                    leaf_grads,
                    known_sorted,
                    leaf_total,
                    dst_b,
                    dst_c,
                )
            }
        } else if is_contiguous {
            build_column_histogram_contiguous_with_bufs_f64(
                col,
                meta,
                range.as_range(),
                leaf_grads,
                leaf_total,
                dense_bufs,
                overwrite,
                dst_b,
                dst_c,
                KernelBackend::Auto,
            )
        } else if known_sorted != Some(true)
            && matches!(
                col,
                FeatureColumn::SparseU8 { .. } | FeatureColumn::SparseU16 { .. }
            )
        {
            build_sparse_column_unsorted_mfb_match(
                col,
                meta,
                leaf_indices,
                leaf_grads,
                leaf_total,
                dst_b,
                dst_c,
            )
        } else {
            build_column_histogram_indexed_with_bufs_f64(
                col,
                meta,
                leaf_indices,
                leaf_grads,
                known_sorted,
                leaf_total,
                dense_bufs,
                overwrite,
                dst_b,
                dst_c,
                KernelBackend::Auto,
            )
        }
    }

    #[inline]
    fn accum_bundle_dense_tile(
        col: &BundledColumn,
        total_bins: u16,
        range: NodeRange,
        is_contiguous: bool,
        leaf_indices: &[u32],
        leaf_grads: &[Self],
        lut: &[u32],
        dst_b: &mut [HistBin],
        dst_c: &mut [u32],
    ) -> Result<()> {
        if is_contiguous {
            accum_bundle_dense_tile_contiguous_f64(
                col,
                total_bins,
                range.as_range(),
                leaf_grads,
                lut,
                dst_b,
                dst_c,
            )
        } else {
            accum_bundle_dense_tile_indexed_f64(
                col,
                total_bins,
                leaf_indices,
                leaf_grads,
                lut,
                dst_b,
                dst_c,
            )
        }
    }

    #[inline]
    fn build_column_det_multi_block(
        col: &FeatureColumn,
        meta: &arborsum_core::dataset::FeatureColumnMeta,
        range: NodeRange,
        is_contiguous: bool,
        known_sorted: Option<bool>,
        leaf_indices: &[u32],
        grads_all: &[Self],
        ordered_grads: &[Self],
        block_totals: &[HistBin],
        b_row: usize,
        tmp_bins: &mut [HistBin],
        tmp_counts: &mut [u32],
        dst_b: &mut [HistBin],
        dst_c: &mut [u32],
    ) -> Result<()> {
        if is_contiguous {
            build_column_histogram_det_multi_block_contiguous_f64(
                col,
                meta,
                range.as_range(),
                &grads_all[range.as_range()],
                block_totals,
                b_row,
                tmp_bins,
                tmp_counts,
                dst_b,
                dst_c,
            )
        } else {
            build_column_histogram_det_multi_block_indexed_f64(
                col,
                meta,
                leaf_indices,
                ordered_grads,
                known_sorted,
                block_totals,
                b_row,
                tmp_bins,
                tmp_counts,
                dst_b,
                dst_c,
            )
        }
    }

    #[inline]
    fn build_bundle_single_pass(
        bundle: &arborsum_core::dataset::FeatureBundle,
        range: NodeRange,
        is_contiguous: bool,
        leaf_indices: &[u32],
        leaf_grads: &[Self],
        known_sorted: Option<bool>,
        leaf_total: HistBin,
        slot_start: usize,
        lut: &[u32],
        active_flags: Option<&[bool]>,
        deterministic_1buf: bool,
        dst_b: &mut [HistBin],
        dst_c: &mut [u32],
    ) -> Result<()> {
        if is_contiguous {
            bundle.build_histograms_contiguous_f64(
                range.as_range(),
                leaf_grads,
                leaf_total,
                slot_start,
                lut,
                active_flags,
                deterministic_1buf,
                dst_b,
                dst_c,
            )
        } else {
            bundle.build_histograms_indexed_f64(
                leaf_indices,
                leaf_grads,
                known_sorted,
                leaf_total,
                slot_start,
                lut,
                active_flags,
                deterministic_1buf,
                dst_b,
                dst_c,
            )
        }
    }

    #[inline]
    fn build_bundle_det_multi_block(
        bundle: &arborsum_core::dataset::FeatureBundle,
        range: NodeRange,
        is_contiguous: bool,
        known_sorted: Option<bool>,
        leaf_indices: &[u32],
        grads_all: &[Self],
        ordered_grads: &[Self],
        block_totals: &[HistBin],
        b_row: usize,
        slot_start: usize,
        lut: &[u32],
        active_flags: Option<&[bool]>,
        tmp_bins: &mut [HistBin],
        tmp_counts: &mut [u32],
        dst_b: &mut [HistBin],
        dst_c: &mut [u32],
    ) -> Result<()> {
        if is_contiguous {
            bundle.build_histograms_det_multi_block_contiguous_f64(
                range.as_range(),
                &grads_all[range.as_range()],
                block_totals,
                b_row,
                slot_start,
                lut,
                active_flags,
                tmp_bins,
                tmp_counts,
                dst_b,
                dst_c,
            )
        } else {
            bundle.build_histograms_det_multi_block_indexed_f64(
                leaf_indices,
                ordered_grads,
                known_sorted,
                block_totals,
                b_row,
                slot_start,
                lut,
                active_flags,
                tmp_bins,
                tmp_counts,
                dst_b,
                dst_c,
            )
        }
    }

    #[inline]
    fn rmb_build_block_contiguous(
        rmb: &RowMajorMultiValBin,
        row_range: Range<usize>,
        grads: &[Self],
        block_total: HistBin,
        active_groups: Option<&[u32]>,
        active_chunk_mask: Option<&[u64]>,
        dst_bins: &mut [HistBin],
        dst_counts: &mut [u32],
    ) -> Result<()> {
        rmb.build_block_contiguous_f64(
            row_range,
            grads,
            block_total,
            active_groups,
            active_chunk_mask,
            dst_bins,
            dst_counts,
        )
    }

    #[inline]
    fn rmb_build_block_indexed(
        rmb: &RowMajorMultiValBin,
        indices: &[u32],
        ordered_grads: &[Self],
        block_total: HistBin,
        active_groups: Option<&[u32]>,
        active_chunk_mask: Option<&[u64]>,
        dst_bins: &mut [HistBin],
        dst_counts: &mut [u32],
    ) -> Result<()> {
        rmb.build_block_indexed_f64(
            indices,
            ordered_grads,
            block_total,
            active_groups,
            active_chunk_mask,
            dst_bins,
            dst_counts,
        )
    }
}

/// Compact 48-byte histogram work unit so `CacheLineAligned<Mutex<Option<HistWorkUnit>>>`
/// fits within a single 64-byte cache line on Linux (`4 KiB` vs `16 KiB` stack init per epoch).
struct HistWorkUnit<'a> {
    start: u32,
    end: u32,
    base_off: usize,
    bins: &'a mut [HistBin],
    counts: &'a mut [u32],
}

#[cfg(target_os = "linux")]
const _: () =
    assert!(core::mem::size_of::<CacheLineAligned<Mutex<Option<HistWorkUnit<'static>>>>>() == 64);

/// Stack-allocated disjoint mutable histogram chunk assignment for zero-unsafe parallel column builds.
type FeatureHistChunkSlot<'a> = CacheLineAligned<Mutex<Option<HistWorkUnit<'a>>>>;

/// Stack-allocated 64B-slab-disjoint mutable score assignment for parallel in-bag score updates.
type InBagScoreSlabSlot<'a> = CacheLineAligned<Mutex<Option<(usize, usize, &'a mut [f64])>>>;

/// Stack-allocated disjoint mutable slice pair for parallel whole-slot merge/subtract.
type BinRangeChunkSlot<'a> =
    CacheLineAligned<Mutex<Option<(Range<usize>, &'a mut [HistBin], &'a mut [u32])>>>;

/// Stack-allocated disjoint mutable block-total slice assignment.
type BlockTotalSlot<'a> = CacheLineAligned<Mutex<Option<(usize, &'a mut [HistBin])>>>;

/// Stack-allocated disjoint mutable score chunk assignment for parallel OOB / EvalSet updates.
type OobScoreChunkSlot<'a> = CacheLineAligned<Mutex<Option<(Range<usize>, usize, &'a mut [f64])>>>;

/// Stack-allocated exclusive per-thread `ThreadBuildScratch` handoff for subset-thread epochs.
type ThreadScratchSlot<'a> = Mutex<Option<&'a mut ThreadBuildScratch>>;

/// Zero-overhead objective dispatch allowing `GbdtWorkspace` to drive both static built-in
/// objectives (including zero-alloc `LambdaRankScratch`) and arbitrary custom `&dyn Objective`.
#[derive(Clone, Copy, Debug)]
pub(crate) enum ObjectiveDispatch<'a> {
    Builtin(&'a BuiltinObjective),
    Custom(&'a dyn Objective),
}

impl ObjectiveDispatch<'_> {
    #[inline]
    pub(crate) fn num_outputs(self) -> usize {
        match self {
            Self::Builtin(o) => o.num_outputs(),
            Self::Custom(o) => o.num_outputs(),
        }
    }

    #[inline]
    pub(crate) fn target_cols(self) -> usize {
        match self {
            Self::Builtin(o) => o.target_cols(),
            Self::Custom(o) => o.target_cols(),
        }
    }

    #[inline]
    pub(crate) fn validate_config(self, config: &BoostingConfig) -> Result<()> {
        match self {
            Self::Builtin(o) => o.validate_config(config),
            Self::Custom(o) => o.validate_config(config),
        }
    }

    #[inline]
    pub(crate) fn prepare_scratch(self, n_rows: usize, scratch: &mut ObjectiveScratch) {
        match self {
            Self::Builtin(o) => o.prepare_scratch(n_rows, scratch),
            Self::Custom(o) => o.prepare_scratch(n_rows, scratch),
        }
    }

    #[inline]
    pub(crate) fn post_transform(self) -> PostTransform {
        match self {
            Self::Builtin(o) => o.post_transform(),
            Self::Custom(o) => o.post_transform(),
        }
    }

    #[inline]
    pub(crate) fn default_metric_name(self) -> &'static str {
        match self {
            Self::Builtin(o) => o.metric_name(),
            Self::Custom(o) => o.default_metric_name(),
        }
    }

    #[inline]
    pub(crate) fn effective_max_delta_step(self, reg_max_delta_step: Option<f64>) -> Option<f64> {
        match self {
            Self::Builtin(o) => o.effective_max_delta_step(reg_max_delta_step),
            Self::Custom(o) => o.effective_max_delta_step(reg_max_delta_step),
        }
    }

    #[inline]
    pub(crate) fn validate_targets(self, data: &TrainingTargets<'_>, n_rows: usize) -> Result<()> {
        match self {
            Self::Builtin(o) => o.validate_targets(data, n_rows),
            Self::Custom(o) => o.validate_targets(data, n_rows),
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compute_all_gradients_with_scratch(
        self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        seed: u64,
        iter_idx: u64,
        out_gh: &mut [GradHess],
        lambdarank_scratch: Option<&mut LambdaRankScratch>,
        objective_scratch: &mut ObjectiveScratch,
        pool: &ThreadPool,
    ) -> Result<()> {
        match self {
            Self::Builtin(o) => o.compute_all_gradients_with_scratch(
                scores,
                data,
                seed,
                iter_idx,
                out_gh,
                lambdarank_scratch,
                pool,
            ),
            Self::Custom(o) => {
                o.compute_all_gradients_with_scratch(scores, data, out_gh, objective_scratch, pool)
            }
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compute_all_gradients_with_scratch_f64(
        self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        seed: u64,
        iter_idx: u64,
        out_gh: &mut [GradHessF64],
        lambdarank_scratch: Option<&mut LambdaRankScratch>,
        objective_scratch: &mut ObjectiveScratch,
        pool: &ThreadPool,
    ) -> Result<()> {
        match self {
            Self::Builtin(o) => o.compute_all_gradients_with_scratch_f64(
                scores,
                data,
                seed,
                iter_idx,
                out_gh,
                lambdarank_scratch,
                pool,
            ),
            Self::Custom(o) => o.compute_all_gradients_f64_with_scratch(
                scores,
                data,
                out_gh,
                objective_scratch,
                pool,
            ),
        }
    }

    #[inline]
    pub(crate) fn eval_loss_with_scratch(
        self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        determinism: &arborsum_core::config::DeterminismConfig,
        lambdarank_scratch: Option<&mut LambdaRankScratch>,
        objective_scratch: &mut ObjectiveScratch,
        pool: &ThreadPool,
    ) -> Result<f64> {
        match self {
            Self::Builtin(o) => {
                o.eval_loss_with_scratch(scores, data, determinism, lambdarank_scratch, pool)
            }
            Self::Custom(o) => {
                o.eval_loss_with_scratch(scores, data, determinism, objective_scratch, pool)
            }
        }
    }

    #[inline]
    pub(crate) fn needs_leaf_renewal(self) -> bool {
        match self {
            Self::Builtin(o) => o.needs_leaf_renewal(),
            Self::Custom(o) => o.needs_leaf_renewal(),
        }
    }

    #[inline]
    pub(crate) fn renews_in_residual_units(self) -> bool {
        match self {
            Self::Builtin(o) => o.renews_in_residual_units(),
            Self::Custom(o) => o.renews_in_residual_units(),
        }
    }

    #[inline]
    pub(crate) fn renew_leaf_value(
        self,
        current_leaf_value: f64,
        ctx: &LeafRenewalContext<'_>,
        scratch: &mut [(f64, f64)],
    ) -> Result<f64> {
        match self {
            Self::Builtin(o) => o.renew_leaf_value(current_leaf_value, ctx, scratch),
            Self::Custom(o) => o.renew_leaf_value(current_leaf_value, ctx, scratch),
        }
    }
}

/// Validates a per-column [`FeatureKind`] slice for M5 GBDT training, rejecting zero or
/// out-of-range categorical cardinalities (`> MAX_RAW_CAT_BITSET_ID + 1`).
pub(crate) fn validate_feature_kinds(kinds: &[FeatureKind], expected_cols: usize) -> Result<()> {
    if kinds.len() != expected_cols {
        return Err(ArborError::ShapeMismatch {
            context: "GbdtBooster::feature_kinds",
            expected: expected_cols,
            actual: kinds.len(),
        });
    }
    let max_cardinality = MAX_RAW_CAT_BITSET_ID.saturating_add(1);
    for (col, &kind) in kinds.iter().enumerate() {
        if let FeatureKind::Categorical { cardinality } = kind
            && (cardinality == 0 || cardinality > max_cardinality)
        {
            return Err(ArborError::InvalidConfig {
                field: "feature_kinds",
                reason: format!(
                    "categorical feature {col} cardinality {cardinality} must be in 1..={max_cardinality}"
                ),
            });
        }
    }
    Ok(())
}

/// Validates that `dataset` and `mappers` are compatible across both numerical and categorical
/// features and structurally sound for M5 GBDT training and inference.
pub(crate) fn validate_dataset_and_mappers(
    dataset: &QuantizedDataset,
    mappers: &BinMappers,
) -> Result<()> {
    const CTX: &str = "GbdtWorkspace::validate_dataset_and_mappers";
    if mappers.len() != dataset.n_features() {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: dataset.n_features(),
            actual: mappers.len(),
        });
    }

    let max_cardinality = MAX_RAW_CAT_BITSET_ID.saturating_add(1);
    for (feat, (meta, mapper)) in dataset
        .column_metas()
        .iter()
        .zip(mappers.iter())
        .enumerate()
    {
        if meta.kind != mapper.feature_kind() {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "dataset metadata and BinMapper feature_kind disagree at feature {feat} ({:?} vs {:?})",
                    meta.kind,
                    mapper.feature_kind()
                ),
            });
        }
        if meta.num_bins != mapper.num_bins()
            || meta.has_missing != mapper.has_missing()
            || meta.missing_bin != mapper.missing_bin()
            || meta.is_trivial != mapper.is_trivial()
        {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "dataset metadata and BinMapper disagree at feature {feat} (num_bins={} vs {}, has_missing={} vs {})",
                    meta.num_bins,
                    mapper.num_bins(),
                    meta.has_missing,
                    mapper.has_missing()
                ),
            });
        }

        let expected_non_missing = usize::from(meta.num_non_missing_bins());
        match meta.kind {
            FeatureKind::Numerical => {
                let Some(ubs) = mapper.numerical_upper_bounds() else {
                    return Err(ArborError::InvalidData {
                        context: CTX,
                        reason: format!("feature {feat} is missing numerical upper_bounds"),
                    });
                };
                if ubs.len() != expected_non_missing {
                    return Err(ArborError::ShapeMismatch {
                        context: "NumericalBinMapper::upper_bounds",
                        expected: expected_non_missing,
                        actual: ubs.len(),
                    });
                }
            }
            FeatureKind::Categorical { cardinality } => {
                if cardinality == 0 || cardinality > max_cardinality {
                    return Err(ArborError::InvalidConfig {
                        field: "feature_kinds",
                        reason: format!(
                            "categorical feature {feat} cardinality {cardinality} must be in 1..={max_cardinality}"
                        ),
                    });
                }
                let BinMapperKind::Categorical(cat_mapper) = mapper.kind() else {
                    return Err(ArborError::InvalidData {
                        context: CTX,
                        reason: format!("feature {feat} is missing CategoricalBinMapper"),
                    });
                };
                let b2c = cat_mapper.bin_to_category();
                if b2c.len() != expected_non_missing {
                    return Err(ArborError::ShapeMismatch {
                        context: "CategoricalBinMapper::bin_to_category",
                        expected: expected_non_missing,
                        actual: b2c.len(),
                    });
                }
                for (b, &cat_id) in b2c.iter().enumerate() {
                    if cat_id > MAX_RAW_CAT_BITSET_ID {
                        return Err(ArborError::InvalidConfig {
                            field: "feature_kinds",
                            reason: format!(
                                "categorical feature {feat} bin {b} maps to category ID {cat_id} > {MAX_RAW_CAT_BITSET_ID}"
                            ),
                        });
                    }
                }
            }
        }
    }
    Ok(())
}

/// Computes the exact structural upper bound on terminal leaves for a single tree.
fn compute_max_tree_leaves(config: &BoostingConfig, n_rows: usize) -> usize {
    let sample_cap = (n_rows / (config.growth.min_child_samples as usize)).max(1);
    let policy_cap = match config.growth.policy {
        TreeGrowthPolicy::LeafWise {
            num_leaves,
            max_depth,
        } => {
            let depth_cap = max_depth
                .map(|d| 1usize.checked_shl(d.min(62)).unwrap_or(usize::MAX))
                .unwrap_or(usize::MAX);
            (num_leaves as usize).min(depth_cap)
        }
        TreeGrowthPolicy::DepthWise {
            max_depth,
            max_leaves,
        } => {
            let depth_cap = 1usize.checked_shl(max_depth).unwrap_or(usize::MAX);
            max_leaves.map_or(depth_cap, |l| (l as usize).min(depth_cap))
        }
        TreeGrowthPolicy::Oblivious { depth } => 1usize
            .checked_shl(depth.min(62) as u32)
            .unwrap_or(usize::MAX),
    };
    policy_cap.min(sample_cap).max(1)
}

/// Precomputed contiguous `LeafHistLayout` bin span for one [`ExecutionGroup`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ExecGroupSpan {
    /// Starting 16-bin-aligned offset inside a `HistogramPool` slot.
    pub(crate) slot_start: usize,
    /// Total padded bin span covering all features in this execution group.
    pub(crate) slot_len: usize,
}

/// Precomputed per-[`ExecutionGroup`] histogram work-cost profile used for LPT descending
/// work-unit scheduling (`0` per-leaf metadata scans or heap allocations).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ExecGroupCostProfile {
    /// `true` for dense columns / dense bundles; `false` for sparse columns / sparse bundles.
    is_dense: bool,
    /// Active nonzero count (`col.nnz()` for sparse single, `row_indices.len()` for sparse bundle;
    /// `n_rows` for dense).
    nnz: usize,
    /// Number of constituent features (`1` for single, `bundle.sub_features().len()` for bundle).
    num_members: usize,
    /// Total histogram bins (`meta.num_bins` for single, `bundle.total_bins()` for bundle).
    total_bins: usize,
}

impl ExecGroupCostProfile {
    /// Estimates per-leaf histogram construction work weight for this execution group (`>= 1`).
    #[inline]
    fn estimate_weight(&self, leaf_rows: usize, total_rows: usize) -> usize {
        let w = if self.is_dense {
            // A dense EFB bundle (`BundledColumn::DenseU8` / `DenseU16`) scans 1 bin per row plus
            // 1 LUT lookup (~1.25x a single dense column), NOT `num_members` row passes.
            let row_work = if self.num_members <= 1 {
                leaf_rows
            } else {
                leaf_rows.saturating_add(leaf_rows / 4)
            };
            row_work
                .saturating_add(self.total_bins.saturating_mul(2))
                .saturating_add(self.num_members.saturating_mul(16))
        } else {
            let denom = total_rows.max(1) as u64;
            let est_leaf_nnz =
                ((self.nnz as u64).saturating_mul(leaf_rows as u64) / denom) as usize;
            est_leaf_nnz
                .saturating_mul(2)
                .saturating_add(self.num_members.saturating_mul(64))
        };
        w.max(1)
    }

    /// Estimates actual per-leaf row + bin-zeroing work units for proportional thread sizing.
    #[inline]
    fn estimate_thread_work(
        &self,
        leaf_rows: usize,
        total_rows: usize,
        grad_bytes: usize,
    ) -> usize {
        let base = if self.is_dense {
            let rows_w = if self.num_members <= 1 {
                leaf_rows
            } else {
                leaf_rows.saturating_add(leaf_rows / 4)
            };
            rows_w
                .saturating_add(self.total_bins / 4)
                .saturating_add(self.num_members.saturating_mul(8))
        } else {
            let denom = total_rows.max(1) as u64;
            let est_leaf_nnz =
                ((self.nnz as u64).saturating_mul(leaf_rows as u64) / denom) as usize;
            est_leaf_nnz
                .saturating_mul(2)
                .saturating_add(self.num_members.saturating_mul(32))
        };
        let scaled = if grad_bytes > 8 {
            base.saturating_mul(3) / 2
        } else {
            base
        };
        scaled.max(1)
    }
}

/// Pre-allocated per-bundle lookup and sub-feature masking workspace (`0` per-tree allocations).
#[derive(Debug)]
pub(crate) struct BundleWorkspace {
    /// Starting 16-bin-aligned offset of this bundle's contiguous sub-feature range.
    pub(crate) slot_start: usize,
    /// Padded bin length of this bundle's contiguous sub-feature range.
    pub(crate) slot_len: usize,
    /// Immutable base LUT (`len == bundle.total_bins()`) mapping `eb -> rel_slot_bin`.
    pub(crate) base_lut: AlignedVec<u32, 64>,
    /// Pre-allocated working LUT masked per tree when `colsample_bytree < 1.0` (empty otherwise).
    pub(crate) masked_lut: AlignedVec<u32, 64>,
    /// Per-tree active flags aligned 1:1 with `bundle.sub_features()`.
    pub(crate) active_sub_flags: Vec<bool>,
    /// True iff every constituent sub-feature in this bundle is active in the current tree.
    pub(crate) all_subs_active: bool,
}

impl BundleWorkspace {
    #[inline]
    fn active_lut_and_flags(&self) -> (&[u32], Option<&[bool]>) {
        if self.all_subs_active {
            (self.base_lut.as_slice(), None)
        } else {
            (
                self.masked_lut.as_slice(),
                Some(self.active_sub_flags.as_slice()),
            )
        }
    }
}

/// Pending vector-leaf split entry ordered identically to [`QueueEntry`].
#[derive(Clone, Copy, Debug)]
struct VectorQueueEntry {
    build_node_id: usize,
    depth: u32,
    split: VectorCandidateSplit,
    is_categorical: bool,
}

#[inline]
fn vec_queue_higher_priority(a: &VectorQueueEntry, b: &VectorQueueEntry, depth_wise: bool) -> bool {
    if depth_wise {
        (a.depth, a.build_node_id) < (b.depth, b.build_node_id)
    } else if a.split.gain != b.split.gain {
        a.split.gain > b.split.gain
    } else {
        a.build_node_id < b.build_node_id
    }
}

/// Pre-allocated zero-iteration-allocation state for vector-leaf `FlatTree` growth
/// (`LeafWise` / `DepthWise` with `MultiOutputStrategy::VectorLeaf`, `K >= 2`).
#[derive(Debug)]
struct VectorFlatState {
    k_outputs: usize,
    kernel_backend: KernelBackend,
    total_padded_bins: usize,
    slot_bin_stride: usize,
    slot_mgr: HistSlotManager,
    hist_bins: AlignedVec<HistBin, 64>,
    hist_counts: AlignedVec<u32, 64>,
    row_gh_f32: AlignedVec<GradHess, 64>,
    row_gh_f64: AlignedVec<GradHessF64, 64>,
    ordered_gh_f32: AlignedVec<GradHess, 64>,
    ordered_gh_f64: AlignedVec<GradHessF64, 64>,
    node_sums: Vec<HistBin>,
    node_weights: Vec<f64>,
    node_bounds: Vec<MonotoneBounds>,
    quant_leaf_values: Vec<f64>,
    split_ws: Vec<Mutex<SplitWorkspace>>,
    expand_queue: Vec<VectorQueueEntry>,
    tmp_sum_a: Vec<HistBin>,
    tmp_sum_b: Vec<HistBin>,
    stripe_sums: Vec<HistBin>,
    sub_cancelled: Vec<AtomicBool>,
}

impl VectorFlatState {
    #[allow(clippy::too_many_arguments)]
    fn try_new(
        k_outputs: usize,
        n_rows: usize,
        n_features: usize,
        max_tree_leaves: usize,
        max_nodes: usize,
        precision: GradHessPrecision,
        layout: &LeafHistLayout,
        max_feature_bins: usize,
        max_threads: usize,
    ) -> Result<Self> {
        let total_padded_bins = layout.total_padded_bins();
        let slot_bin_stride =
            total_padded_bins
                .checked_mul(k_outputs)
                .ok_or_else(|| ArborError::InvalidData {
                    context: "VectorFlatState::try_new",
                    reason: "total_padded_bins * k_outputs overflow".to_string(),
                })?;
        let bytes_per_slot = total_padded_bins
            .saturating_mul(
                k_outputs
                    .saturating_mul(core::mem::size_of::<HistBin>())
                    .saturating_add(core::mem::size_of::<u32>()),
            )
            .max(1);
        let max_budget_slots = (HIST_POOL_BUDGET_BYTES / bytes_per_slot).max(4);
        let num_slots = max_tree_leaves.clamp(3, max_budget_slots);

        let hist_bins_len =
            num_slots
                .checked_mul(slot_bin_stride)
                .ok_or_else(|| ArborError::InvalidData {
                    context: "VectorFlatState::try_new",
                    reason: "vector histogram pool overflow".to_string(),
                })?;
        let hist_counts_len =
            num_slots
                .checked_mul(total_padded_bins)
                .ok_or_else(|| ArborError::InvalidData {
                    context: "VectorFlatState::try_new",
                    reason: "vector histogram count pool overflow".to_string(),
                })?;

        let (row_gh_f32, ordered_gh_f32, row_gh_f64, ordered_gh_f64) = match precision {
            GradHessPrecision::F32 => {
                let len = n_rows
                    .checked_mul(k_outputs)
                    .ok_or_else(|| ArborError::InvalidData {
                        context: "VectorFlatState::try_new",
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
                        context: "VectorFlatState::try_new",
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

        let mut split_ws = Vec::with_capacity(max_threads.max(1));
        for _ in 0..max_threads.max(1) {
            split_ws.push(Mutex::new(SplitWorkspace::with_max_bins_and_outputs(
                max_feature_bins.max(1),
                k_outputs,
            )));
        }

        let nk_nodes = max_nodes.saturating_mul(k_outputs);
        Ok(Self {
            k_outputs,
            kernel_backend: resolved_vector_hist_backend(),
            total_padded_bins,
            slot_bin_stride,
            slot_mgr: HistSlotManager::new(num_slots),
            hist_bins: AlignedVec::try_zeroed(hist_bins_len)?,
            hist_counts: AlignedVec::try_zeroed(hist_counts_len)?,
            row_gh_f32,
            row_gh_f64,
            ordered_gh_f32,
            ordered_gh_f64,
            node_sums: vec![HistBin::zero(); nk_nodes],
            node_weights: vec![0.0_f64; nk_nodes],
            node_bounds: vec![MonotoneBounds::UNCONSTRAINED; nk_nodes],
            quant_leaf_values: Vec::with_capacity(max_tree_leaves.saturating_mul(k_outputs)),
            split_ws,
            expand_queue: Vec::with_capacity(max_tree_leaves.saturating_add(1)),
            tmp_sum_a: vec![HistBin::zero(); k_outputs],
            tmp_sum_b: vec![HistBin::zero(); k_outputs],
            stripe_sums: vec![HistBin::zero(); k_outputs.saturating_mul(2)],
            sub_cancelled: (0..n_features).map(|_| AtomicBool::new(false)).collect(),
        })
    }

    fn push_queue(&mut self, entry: VectorQueueEntry, depth_wise: bool) {
        self.expand_queue.push(entry);
        let mut idx = self.expand_queue.len() - 1;
        while idx > 0 {
            let parent = (idx - 1) >> 1;
            if vec_queue_higher_priority(
                &self.expand_queue[idx],
                &self.expand_queue[parent],
                depth_wise,
            ) {
                self.expand_queue.swap(idx, parent);
                idx = parent;
            } else {
                break;
            }
        }
    }

    fn pop_queue(&mut self, depth_wise: bool) -> Option<VectorQueueEntry> {
        if self.expand_queue.is_empty() {
            return None;
        }
        let top = self.expand_queue.swap_remove(0);
        let len = self.expand_queue.len();
        let mut idx = 0usize;
        loop {
            let left = (idx << 1) + 1;
            if left >= len {
                break;
            }
            let right = left + 1;
            let best = if right < len
                && vec_queue_higher_priority(
                    &self.expand_queue[right],
                    &self.expand_queue[left],
                    depth_wise,
                ) {
                right
            } else {
                left
            };
            if vec_queue_higher_priority(
                &self.expand_queue[best],
                &self.expand_queue[idx],
                depth_wise,
            ) {
                self.expand_queue.swap(idx, best);
                idx = best;
            } else {
                break;
            }
        }
        Some(top)
    }
}

/// Tree buffer variant owned by a [`ParallelClassSlot`] (zero unused allocations).
#[derive(Debug)]
enum ParallelClassTreeBuf {
    Flat(CompiledTreeBuffer),
    Oblivious(CompiledObliviousTreeBuffer),
}

/// Pre-allocated worker slot for tree-level parallel `SeparateTrees` multi-class boosting rounds
/// (`0`-ULP `1T == NT` determinism, zero iteration-loop heap allocations).
#[derive(Debug)]
struct ParallelClassSlot {
    worker: Box<GbdtWorkspace>,
    pool_worker: ThreadPool,
    tree_buf: ParallelClassTreeBuf,
    ready: bool,
}

/// Pre-allocated `K`-class parallel tree batcher running all `K` independent class trees of a
/// moderate-`N` `SeparateTrees` boosting round concurrently in a single barrier epoch.
#[derive(Debug)]
struct ParallelClassBatcher {
    cached_iter: Option<usize>,
    slots: Vec<CacheLineAligned<Mutex<ParallelClassSlot>>>,
}

/// Zero-allocation copy of a compiled tree buffer into caller-owned `out`.
#[inline]
fn copy_compiled_tree_buffer(src: &CompiledTreeBuffer, dst: &mut CompiledTreeBuffer) {
    dst.nodes.clear();
    dst.nodes.extend_from_slice(&src.nodes);
    dst.stats.clear();
    dst.stats.extend_from_slice(&src.stats);
    dst.cat_bitsets.clear();
    dst.cat_bitsets.extend_from_slice(&src.cat_bitsets);
    dst.leaf_vector_dim = src.leaf_vector_dim;
    dst.leaf_values.clear();
    dst.leaf_values.extend_from_slice(&src.leaf_values);
    dst.num_leaves = src.num_leaves;
}

/// Zero-allocation copy of a compiled oblivious tree buffer into caller-owned `out`.
#[inline]
fn copy_compiled_oblivious_tree_buffer(
    src: &CompiledObliviousTreeBuffer,
    dst: &mut CompiledObliviousTreeBuffer,
) {
    dst.depth = src.depth;
    dst.leaf_vector_dim = src.leaf_vector_dim;
    dst.splits.clear();
    dst.splits.extend_from_slice(&src.splits);
    dst.leaf_values.clear();
    dst.leaf_values.extend_from_slice(&src.leaf_values);
    dst.cat_bitsets.clear();
    dst.cat_bitsets.extend_from_slice(&src.cat_bitsets);
    dst.leaf_stats.clear();
    dst.leaf_stats.extend_from_slice(&src.leaf_stats);
    dst.level_split_gains.clear();
    dst.level_split_gains
        .extend_from_slice(&src.level_split_gains);
}

/// Zero-allocation copy of quantized oblivious split/leaf state from a parallel worker into the
/// parent workspace (used by `eval_set` / OOB score updates).
#[inline]
fn copy_oblivious_quant_state(src: &ObliviousBuildWorkspace, dst: &mut ObliviousBuildWorkspace) {
    dst.quant_splits.clear();
    dst.quant_splits.extend_from_slice(&src.quant_splits);
    dst.quant_cat_bitsets.clear();
    dst.quant_cat_bitsets
        .extend_from_slice(&src.quant_cat_bitsets);
    dst.quant_leaf_values.clear();
    dst.quant_leaf_values
        .extend_from_slice(&src.quant_leaf_values);
}

/// Pre-allocated zero-iteration-allocation GBDT training workspace.
///
/// Allocates all histogram slots, 128-byte padded per-thread scratch buffers, sample partitioner
/// state, gradients, scores, tree-build arenas, EFB bundle LUTs, optional [`RowMajorMultiValBin`]
/// table, and subsampling buffers once prior to tree `0`. Subsequent calls to
/// [`Self::build_next_tree_into_buffer`] or [`Self::build_next_oblivious_tree_into_buffer`]
/// execute with **zero heap allocations**.
#[derive(Debug)]
pub struct GbdtWorkspace {
    config: BoostingConfig,
    objective: BuiltinObjective,
    num_outputs: usize,
    leaf_vector_dim: usize,
    trees_per_iteration: usize,
    is_oblivious: bool,
    effective_reg: RegularizationConfig,
    needs_leaf_renewal: bool,
    n_rows: usize,
    dataset_n_rows: usize,
    train_rows: Option<Vec<u32>>,
    train_rows_sorted: bool,
    subset_ds_indices: Vec<u32>,
    n_features: usize,
    max_threads: usize,
    topology: CpuTopology,
    max_active_dense_bins: usize,
    kernel_backend: KernelBackend,
    max_tree_leaves: usize,
    max_sub_depth: u8,
    active_output_idx: usize,
    prepared_grad_iter: Option<usize>,
    last_bag_rows: usize,
    layout: LeafHistLayout,
    auto_row_wise_family: bool,
    row_major_bin: Option<RowMajorMultiValBin>,
    execution_groups: Vec<ExecutionGroup>,
    exec_group_spans: Vec<ExecGroupSpan>,
    exec_group_profiles: Vec<ExecGroupCostProfile>,
    bundle_workspaces: Vec<BundleWorkspace>,
    arena: TrainingScratchArena<ThreadBuildScratch>,
    partitioner: DataPartition,
    slot_mgr: HistSlotManager,
    grads: AlignedVec<GradHess, 64>,
    grads_f64: AlignedVec<GradHessF64, 64>,
    scores: AlignedVec<f64, 64>,
    rf_init_scores: AlignedVec<f64, 64>,
    rf_tree_sum: AlignedVec<f64, 64>,
    rf_completed_rounds: usize,
    dart_init_scores: AlignedVec<f64, 64>,
    dart_fit_scores: AlignedVec<f64, 64>,
    dart_quant_nodes: Vec<QuantTreeNode>,
    dart_quant_cat_bitsets: Vec<u64>,
    dart_tree_spans: Vec<DartTreeSpan>,
    dart_iter_weights: Vec<f64>,
    dart_dropped_iters: Vec<usize>,
    dart_is_dropped: Vec<u8>,
    dart_current_shrinkage: f64,
    dart_current_drop_scale: f64,
    dart_has_dropped: bool,
    block_totals: Vec<HistBin>,
    build_nodes: Vec<BuildNode>,
    expand_queue: ExpandHeap,
    bfs_order: Vec<usize>,
    bfs_remap: Vec<u32>,
    quant_nodes: Vec<QuantTreeNode>,
    monotone_constraints: Vec<i8>,
    interaction_tracker: InteractionTracker,
    main_split_ws: SplitWorkspace,
    main_best_cat_left_bins_large: Vec<u16>,
    fused_feat_mask: Vec<u8>,
    max_cat_words: usize,
    max_raw_cat_words: usize,
    node_cat_bitsets: Vec<u64>,
    node_cat_bitset_words: Vec<u16>,
    quant_cat_bitsets: Vec<u64>,
    tmp_cat_bitset: Vec<u64>,
    leaf_renewal_scratch: Vec<(f64, f64)>,
    lambdarank_scratch: Option<LambdaRankScratch>,
    objective_scratch: ObjectiveScratch,
    oblivious_ws: Option<ObliviousBuildWorkspace>,
    vector_flat: Option<VectorFlatState>,
    col_stripe2_bins: AlignedVec<HistBin, 64>,
    col_stripe2_counts: AlignedVec<u32, 64>,
    col_stripe3_bins: AlignedVec<HistBin, 64>,
    col_stripe3_counts: AlignedVec<u32, 64>,
    parallel_class_batcher: Option<ParallelClassBatcher>,
    goss_rank_buf: Vec<(u64, u32)>,
    goss_state: Vec<u8>,
    goss_multipliers: Vec<f64>,
    goss_active_this_iter: bool,
    goss_bag_rows: usize,
    valid_features: Vec<usize>,
    valid_features_slot_ordered: Vec<usize>,
    feature_active_flag: Vec<bool>,
    tree_features: Vec<usize>,
    tree_features_slot_ordered: Vec<usize>,
    active_exec_groups: Vec<u32>,
    active_chunk_mask: Vec<u64>,
    all_features_active: bool,
    total_active_bins: usize,
    tree_split_scan_work_one: usize,
    node_features: Vec<usize>,
    feature_split_counts: Vec<u64>,
    feature_gain_sums: Vec<f64>,
}

impl GbdtWorkspace {
    /// Pre-allocates a zero-iteration-allocation [`GbdtWorkspace`] validated against `config`,
    /// `dataset`, `mappers`, and `pool` for the built-in objective specified in `config.objective`.
    pub fn try_new(
        config: &BoostingConfig,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        pool: &ThreadPool,
    ) -> Result<Self> {
        config.validate()?;
        let builtin = BuiltinObjective::from_spec(config.objective.clone())?;
        Self::try_new_internal(config, builtin, None, None, dataset, mappers, pool, true)
    }

    /// Pre-allocates a zero-iteration-allocation [`GbdtWorkspace`] sized for an arbitrary custom
    /// [`Objective`] implementation (`num_outputs`, `effective_max_delta_step`, `needs_leaf_renewal`).
    pub fn try_new_for_objective(
        config: &BoostingConfig,
        objective: &dyn Objective,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        pool: &ThreadPool,
    ) -> Result<Self> {
        config.validate()?;
        let fallback_builtin = BuiltinObjective::from_spec(config.objective.clone())?;
        Self::try_new_internal(
            config,
            fallback_builtin,
            Some(objective),
            None,
            dataset,
            mappers,
            pool,
            true,
        )
    }

    /// Crate-internal constructor supporting optional zero-copy `train_rows` row-subset training
    /// on a shared [`QuantizedDataset`] without copying feature columns.
    pub(crate) fn try_new_with_train_rows(
        config: &BoostingConfig,
        custom_objective: Option<&dyn Objective>,
        train_rows: Option<&[u32]>,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        pool: &ThreadPool,
    ) -> Result<Self> {
        config.validate()?;
        let fallback_builtin = BuiltinObjective::from_spec(config.objective.clone())?;
        Self::try_new_internal(
            config,
            fallback_builtin,
            custom_objective,
            train_rows,
            dataset,
            mappers,
            pool,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn try_new_internal(
        config: &BoostingConfig,
        objective: BuiltinObjective,
        custom_objective: Option<&dyn Objective>,
        train_rows: Option<&[u32]>,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        pool: &ThreadPool,
        allocate_scores: bool,
    ) -> Result<Self> {
        validate_dataset_and_mappers(dataset, mappers)?;
        let dispatch = match custom_objective {
            Some(c) => ObjectiveDispatch::Custom(c),
            None => ObjectiveDispatch::Builtin(&objective),
        };
        dispatch.validate_config(config)?;

        let num_outputs = dispatch.num_outputs();
        if num_outputs == 0 {
            return Err(ArborError::InvalidConfig {
                field: "objective",
                reason: "objective num_outputs must be >= 1, got 0".to_string(),
            });
        }
        let is_oblivious = matches!(config.growth.policy, TreeGrowthPolicy::Oblivious { .. });
        let leaf_vector_dim = if config.multi_output_strategy == MultiOutputStrategy::VectorLeaf
            && num_outputs >= 2
        {
            num_outputs
        } else {
            1
        };
        if matches!(config.boosting, BoostingType::Dart(_))
            && (is_oblivious || leaf_vector_dim >= 2)
        {
            return Err(ArborError::InvalidConfig {
                field: "boosting",
                reason: "BoostingType::Dart is only supported for scalar FlatTree ensembles (LeafWise/DepthWise with SeparateTrees)".to_string(),
            });
        }
        let trees_per_iteration = num_outputs / leaf_vector_dim;

        let needs_leaf_renewal = dispatch.needs_leaf_renewal();
        let mut effective_reg = config.regularization;
        effective_reg.max_delta_step =
            dispatch.effective_max_delta_step(config.regularization.max_delta_step);
        effective_reg.validate()?;

        let dataset_n_rows = dataset.n_rows();
        let (n_rows, train_rows_owned, train_rows_sorted) = match train_rows {
            Some(rows) => {
                let sorted =
                    validate_row_subset("FitOptions::train_rows", rows, dataset_n_rows, true)?;
                (rows.len(), Some(rows.to_vec()), sorted)
            }
            None => (dataset_n_rows, None, true),
        };
        let subset_ds_indices = if train_rows_owned.is_some() {
            vec![0u32; n_rows]
        } else {
            Vec::new()
        };
        let n_features = dataset.n_features();
        let max_threads = pool.num_threads();
        let layout = dataset.build_leaf_hist_layout()?;
        let total_padded_bins = layout.total_padded_bins();

        let max_tree_leaves = compute_max_tree_leaves(config, n_rows);
        let max_nodes = max_tree_leaves.saturating_mul(2).saturating_sub(1).max(1);

        let monotone_constraints = match &config.monotone_constraints {
            Some(mc) => {
                validate_monotone_constraints(mc, dataset.feature_kinds())?;
                mc.clone()
            }
            None => Vec::new(),
        };
        let interaction_tracker = match &config.interaction_constraints {
            Some(ic) => InteractionTracker::try_new(n_features, max_nodes, ic)?,
            None => InteractionTracker::unconstrained(n_features),
        };

        let max_cat_bins = dataset
            .column_metas()
            .iter()
            .filter(|m| matches!(m.kind, FeatureKind::Categorical { .. }))
            .map(|m| usize::from(m.num_bins))
            .max()
            .unwrap_or(0);
        let max_cat_words = max_cat_bins.div_ceil(64);
        let max_raw_cat_words = mappers
            .iter()
            .filter_map(|m| match m.kind() {
                BinMapperKind::Categorical(cat) => {
                    Some(cat.bin_to_category().iter().copied().max().unwrap_or(0))
                }
                BinMapperKind::Numerical(_) => None,
            })
            .map(|max_cat| ((max_cat as usize) >> 6) + 1)
            .max()
            .unwrap_or(0);

        let bytes_per_slot_raw = total_padded_bins
            .saturating_mul(core::mem::size_of::<HistBin>() + core::mem::size_of::<u32>());
        let max_budget_slots = (HIST_POOL_BUDGET_BYTES / bytes_per_slot_raw.max(1)).max(64);
        let hist_slots = if is_oblivious {
            // Symmetric trees use `ObliviousBuildWorkspace`'s ping-pong level buffers exclusively,
            // so keep the unused flat `HistogramPool` at its minimal valid 1-slot sentinel.
            1
        } else {
            max_tree_leaves.clamp(3, max_budget_slots)
        };

        let valid_features: Vec<usize> = dataset
            .column_metas()
            .iter()
            .enumerate()
            .filter_map(|(f, m)| (!m.is_trivial).then_some(f))
            .collect();

        let layout_feats = layout.features();
        let mut valid_features_slot_ordered = valid_features.clone();
        valid_features_slot_ordered.sort_unstable_by_key(|&f| layout_feats[f].slot_offset);

        let mut bundle_workspaces = Vec::with_capacity(dataset.bundles().len());
        for bundle in dataset.bundles() {
            let (slot_start, slot_len, base_lut) = bundle.build_group_rel_slot_lut(&layout)?;
            let masked_lut = if config.colsample_bytree < 1.0 {
                base_lut.try_clone()?
            } else {
                AlignedVec::new()
            };
            bundle_workspaces.push(BundleWorkspace {
                slot_start,
                slot_len,
                base_lut,
                masked_lut,
                active_sub_flags: vec![true; bundle.sub_features().len()],
                all_subs_active: true,
            });
        }

        let execution_groups = dataset.execution_groups().to_vec();
        let mut exec_group_spans = Vec::with_capacity(execution_groups.len());
        let mut exec_group_profiles = Vec::with_capacity(execution_groups.len());
        let columns = dataset.columns();
        let col_metas = dataset.column_metas();
        let bundles = dataset.bundles();
        let mut prev_end = 0usize;
        for &group in &execution_groups {
            let (span, profile) = match group {
                ExecutionGroup::Single { feature } => {
                    let f = feature as usize;
                    let fm = layout.feature_meta(f)?;
                    let col = &columns[f];
                    let meta = &col_metas[f];
                    let is_dense = matches!(
                        col,
                        FeatureColumn::DenseU4 { .. }
                            | FeatureColumn::DenseU8 { .. }
                            | FeatureColumn::DenseU16 { .. }
                    );
                    (
                        ExecGroupSpan {
                            slot_start: fm.slot_offset,
                            slot_len: fm.padded_bins,
                        },
                        ExecGroupCostProfile {
                            is_dense,
                            nnz: col.nnz(),
                            num_members: 1,
                            total_bins: usize::from(meta.num_bins),
                        },
                    )
                }
                ExecutionGroup::Bundle { bundle_id } => {
                    let b_idx = bundle_id as usize;
                    let bw = &bundle_workspaces[b_idx];
                    let bundle = &bundles[b_idx];
                    let (is_dense, nnz) = match bundle.column() {
                        BundledColumn::DenseU8 { bins } => (true, bins.len()),
                        BundledColumn::DenseU16 { bins } => (true, bins.len()),
                        BundledColumn::SparseU8 { row_indices, .. }
                        | BundledColumn::SparseU16 { row_indices, .. } => {
                            (false, row_indices.len())
                        }
                    };
                    (
                        ExecGroupSpan {
                            slot_start: bw.slot_start,
                            slot_len: bw.slot_len,
                        },
                        ExecGroupCostProfile {
                            is_dense,
                            nnz,
                            num_members: bundle.sub_features().len().max(1),
                            total_bins: usize::from(bundle.total_bins()),
                        },
                    )
                }
            };
            if span.slot_start < prev_end {
                return Err(ArborError::InvalidData {
                    context: "GbdtWorkspace::try_new",
                    reason: format!(
                        "execution group slot_start ({}) overlaps previous group end ({prev_end})",
                        span.slot_start
                    ),
                });
            }
            prev_end = span.slot_start + span.slot_len;
            exec_group_spans.push(span);
            exec_group_profiles.push(profile);
        }

        let n_exec_groups = execution_groups.len();
        let min_active_groups = if n_exec_groups == 0 {
            0
        } else if config.colsample_bytree < 1.0 {
            1
        } else {
            n_exec_groups
        };
        let n_valid_features = valid_features.len();
        let min_active_features = if n_valid_features == 0 {
            0
        } else if config.colsample_bytree < 1.0 {
            ((n_valid_features as f64 * config.colsample_bytree).round() as usize)
                .clamp(1, n_valid_features)
        } else {
            n_valid_features
        };

        let auto_row_wise_family = auto_row_wise_dataset_eligible(
            n_rows,
            bytes_per_slot_raw,
            min_active_groups,
            min_active_features,
        );

        let materialize_row_major = !is_oblivious
            && leaf_vector_dim == 1
            && if train_rows_owned.is_some() {
                // Zero-copy row-subset training avoids materializing an `N_full`-row RowMajor table;
                // deterministic col-wise multi-block matches row-wise to `0` ULP.
                false
            } else {
                match config.parallelism.mode {
                    ParallelMode::ForceColWise => false,
                    ParallelMode::ForceRowWise => n_exec_groups > 0,
                    ParallelMode::Auto => {
                        if config.determinism.deterministic {
                            max_threads > 1 && auto_row_wise_family
                        } else {
                            let max_nondet_groups = (2 * max_threads).max(ROW_WISE_MAX_AUTO_GROUPS);
                            max_threads > 1
                                && n_rows >= ROW_WISE_AUTO_MIN_ROWS
                                && bytes_per_slot_raw <= ROW_WISE_MAX_HIST_BYTES
                                && (bytes_per_slot_raw <= ROW_WISE_L1D_HIST_BYTES
                                    || min_active_groups < max_threads)
                                && min_active_groups > 0
                                && min_active_groups <= max_nondet_groups
                                && min_active_features <= max_nondet_groups
                        }
                    }
                }
            };

        let row_major_bin = if materialize_row_major {
            Some(dataset.build_row_major_bin(&layout, config.binning.sparse_threshold, pool)?)
        } else {
            None
        };
        let needs_row_wise_buf = row_major_bin.is_some();

        let needs_col_block_scratch = config.determinism.deterministic
            && ((matches!(config.parallelism.mode, ParallelMode::Auto) && auto_row_wise_family)
                || (train_rows_owned.is_some()
                    && matches!(config.parallelism.mode, ParallelMode::ForceRowWise)));
        let max_group_slot_bins = if needs_col_block_scratch {
            exec_group_spans
                .iter()
                .map(|s| s.slot_len)
                .max()
                .unwrap_or(16)
                .max(16)
        } else {
            0
        };

        let spec = ArenaSpec {
            num_rows: n_rows,
            hist_slots,
            bins_per_slot: total_padded_bins,
            num_threads: max_threads,
        };

        let mut init_err: Option<ArborError> = None;
        let arena =
            TrainingScratchArena::try_new_with_precision(spec, config.grad_hess_precision, |_| {
                let local_hist = if needs_row_wise_buf {
                    match AlignedVec::<HistBin, 64>::try_zeroed(total_padded_bins) {
                        Ok(v) => v,
                        Err(e) => {
                            if init_err.is_none() {
                                init_err = Some(e);
                            }
                            AlignedVec::new()
                        }
                    }
                } else {
                    AlignedVec::new()
                };
                let local_counts = if needs_row_wise_buf {
                    match AlignedVec::<u32, 64>::try_zeroed(total_padded_bins) {
                        Ok(v) => v,
                        Err(e) => {
                            if init_err.is_none() {
                                init_err = Some(e);
                            }
                            AlignedVec::new()
                        }
                    }
                } else {
                    AlignedVec::new()
                };
                let col_block_hist = if max_group_slot_bins > 0 {
                    match AlignedVec::<HistBin, 64>::try_zeroed(max_group_slot_bins) {
                        Ok(v) => v,
                        Err(e) => {
                            if init_err.is_none() {
                                init_err = Some(e);
                            }
                            AlignedVec::new()
                        }
                    }
                } else {
                    AlignedVec::new()
                };
                let col_block_counts = if max_group_slot_bins > 0 {
                    match AlignedVec::<u32, 64>::try_zeroed(max_group_slot_bins) {
                        Ok(v) => v,
                        Err(e) => {
                            if init_err.is_none() {
                                init_err = Some(e);
                            }
                            AlignedVec::new()
                        }
                    }
                } else {
                    AlignedVec::new()
                };
                let split_ws = if max_cat_bins > 0 {
                    SplitWorkspace::with_max_bins(max_cat_bins)
                } else {
                    SplitWorkspace::new()
                };
                let best_cat_left_bins_large = if max_cat_bins > 0 {
                    Vec::with_capacity(max_cat_bins)
                } else {
                    Vec::new()
                };
                ThreadBuildScratch {
                    local_hist,
                    local_counts,
                    col_block_hist,
                    col_block_counts,
                    chunk_total: HistBin::zero(),
                    best_split: None,
                    best_is_cat: false,
                    split_err: None,
                    split_err_feat: usize::MAX,
                    best_split_large: None,
                    best_is_cat_large: false,
                    split_err_large: None,
                    split_err_feat_large: usize::MAX,
                    best_cat_left_bins_large,
                    split_ws,
                }
            })?;
        if let Some(err) = init_err {
            return Err(err);
        }

        let total_output_len =
            n_rows
                .checked_mul(num_outputs)
                .ok_or_else(|| ArborError::InvalidData {
                    context: "GbdtWorkspace::try_new",
                    reason: format!(
                        "n_rows ({n_rows}) * num_outputs ({num_outputs}) overflows usize"
                    ),
                })?;

        let partitioner = DataPartition::try_new(n_rows, max_threads)?;
        let slot_mgr = HistSlotManager::new(hist_slots);
        let (grads, grads_f64) = match config.grad_hess_precision {
            GradHessPrecision::F32 => (
                AlignedVec::<GradHess, 64>::try_zeroed(total_output_len)?,
                AlignedVec::new(),
            ),
            GradHessPrecision::F64 => (
                AlignedVec::new(),
                AlignedVec::<GradHessF64, 64>::try_zeroed(total_output_len)?,
            ),
        };
        let scores = if allocate_scores {
            AlignedVec::<f64, 64>::try_zeroed(total_output_len)?
        } else {
            AlignedVec::new()
        };

        let (rf_init_scores, rf_tree_sum) = if matches!(config.boosting, BoostingType::Rf) {
            (
                AlignedVec::<f64, 64>::try_zeroed(total_output_len)?,
                AlignedVec::<f64, 64>::try_zeroed(total_output_len)?,
            )
        } else {
            (AlignedVec::new(), AlignedVec::new())
        };

        let (
            dart_init_scores,
            dart_fit_scores,
            dart_quant_nodes,
            dart_quant_cat_bitsets,
            dart_tree_spans,
            dart_iter_weights,
            dart_dropped_iters,
            dart_is_dropped,
        ) = if matches!(config.boosting, BoostingType::Dart(_)) {
            let m_est = config.n_estimators as usize;
            let max_trees = m_est.saturating_mul(num_outputs);
            let max_dart_nodes = max_trees.saturating_mul(max_nodes);
            let max_internal = max_tree_leaves.saturating_sub(1);
            let max_dart_cat_words = max_trees
                .saturating_mul(max_internal)
                .saturating_mul(max_cat_words)
                .min(MAX_EAGER_CAT_BITSET_WORDS);
            (
                AlignedVec::<f64, 64>::try_zeroed(total_output_len)?,
                AlignedVec::<f64, 64>::try_zeroed(total_output_len)?,
                Vec::with_capacity(max_dart_nodes),
                Vec::with_capacity(max_dart_cat_words),
                Vec::with_capacity(max_trees),
                Vec::with_capacity(m_est),
                Vec::with_capacity(m_est),
                vec![0u8; m_est],
            )
        } else {
            (
                AlignedVec::new(),
                AlignedVec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            )
        };
        let max_blocks = n_rows
            .div_ceil(config.determinism.deterministic_row_block_size)
            .max(max_threads)
            .max(1);
        let chunk_mask_words = (total_padded_bins / 16).div_ceil(64).max(1);

        let main_split_ws = if max_cat_bins > 0 {
            SplitWorkspace::with_max_bins(max_cat_bins)
        } else {
            SplitWorkspace::new()
        };
        let main_best_cat_left_bins_large = if max_cat_bins > 0 {
            Vec::with_capacity(max_cat_bins)
        } else {
            Vec::new()
        };
        let fused_feat_mask = vec![0u8; n_features];
        let node_cat_total = max_nodes.saturating_mul(max_cat_words);
        let node_cat_bitsets = if node_cat_total > 0 {
            vec![0u64; node_cat_total]
        } else {
            Vec::new()
        };
        let node_cat_bitset_words = if max_cat_words > 0 {
            vec![0u16; max_nodes]
        } else {
            Vec::new()
        };
        let quant_cat_bitsets = Vec::with_capacity(node_cat_total);
        let tmp_cat_bitset = Vec::with_capacity(max_cat_words);

        let leaf_renewal_scratch = if needs_leaf_renewal {
            let cap = n_rows.saturating_add(usize::from(effective_reg.reg_alpha > 0.0));
            vec![(0.0, 0.0); cap]
        } else {
            Vec::new()
        };
        let (goss_rank_buf, goss_state, goss_multipliers) = if config.goss.is_some() {
            (
                vec![(0u64, 0u32); n_rows],
                vec![0u8; n_rows],
                vec![1.0_f64; n_rows],
            )
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };

        let mut objective_scratch = ObjectiveScratch::new();
        dispatch.prepare_scratch(n_rows, &mut objective_scratch);

        let max_feature_bins_all = dataset
            .column_metas()
            .iter()
            .map(|m| usize::from(m.num_bins))
            .max()
            .unwrap_or(1)
            .max(1);

        let oblivious_ws = match config.growth.policy {
            TreeGrowthPolicy::Oblivious { depth } => Some(ObliviousBuildWorkspace::try_new(
                depth,
                leaf_vector_dim,
                n_rows,
                n_features,
                config.grad_hess_precision,
                &layout,
                &exec_group_spans,
                dataset,
                max_feature_bins_all,
                max_threads,
            )?),
            _ => None,
        };

        let vector_flat = if !is_oblivious && leaf_vector_dim >= 2 {
            Some(VectorFlatState::try_new(
                leaf_vector_dim,
                n_rows,
                n_features,
                max_tree_leaves,
                max_nodes,
                config.grad_hess_precision,
                &layout,
                max_feature_bins_all,
                max_threads,
            )?)
        } else {
            None
        };

        let needs_four_stripe_scratch = !is_oblivious
            && leaf_vector_dim == 1
            && n_rows >= COL_FOUR_STRIPE_MIN_ROWS
            && bytes_per_slot_raw <= COL_FOUR_STRIPE_MAX_SLOT_BYTES;
        let (col_stripe2_bins, col_stripe2_counts, col_stripe3_bins, col_stripe3_counts) =
            if needs_four_stripe_scratch {
                (
                    AlignedVec::<HistBin, 64>::try_zeroed(total_padded_bins)?,
                    AlignedVec::<u32, 64>::try_zeroed(total_padded_bins)?,
                    AlignedVec::<HistBin, 64>::try_zeroed(total_padded_bins)?,
                    AlignedVec::<u32, 64>::try_zeroed(total_padded_bins)?,
                )
            } else {
                (
                    AlignedVec::new(),
                    AlignedVec::new(),
                    AlignedVec::new(),
                    AlignedVec::new(),
                )
            };

        let threads_per_class = if is_oblivious {
            (max_threads / num_outputs.max(1)).max(1)
        } else {
            1
        };
        let parallel_class_cost_favorable = if allocate_scores
            && leaf_vector_dim == 1
            && num_outputs >= 2
            && max_threads >= 2
            && n_rows <= PARALLEL_CLASS_TREE_MAX_ROWS
        {
            let global_fast_split = effective_reg.reg_alpha == 0.0
                && effective_reg.max_delta_step.is_none()
                && effective_reg.path_smooth == 0.0;
            let mut fast_split_bins = 0usize;
            let mut general_split_bins = 0usize;
            for &f in &valid_features {
                let meta = &col_metas[f];
                let bins = usize::from(meta.num_bins);
                let mono = monotone_constraints.get(f).copied().unwrap_or(0);
                if global_fast_split
                    && matches!(meta.kind, FeatureKind::Numerical)
                    && meta.missing_bin.is_none()
                    && mono == 0
                {
                    fast_split_bins = fast_split_bins.saturating_add(bins);
                } else {
                    general_split_bins = general_split_bins.saturating_add(bins);
                }
            }
            let total_group_nnz: usize = exec_group_profiles
                .iter()
                .fold(0usize, |acc, p| acc.saturating_add(p.nnz));
            should_enable_parallel_class_batcher_with_tpc(
                num_outputs,
                max_threads,
                threads_per_class,
                n_exec_groups,
                max_tree_leaves,
                total_group_nnz,
                fast_split_bins,
                general_split_bins,
                config.subsample,
                config.colsample_bytree * config.colsample_bynode,
            )
        } else {
            false
        };

        let parallel_class_batcher = if parallel_class_cost_favorable
            && matches!(config.boosting, BoostingType::Gbdt)
            && !matches!(config.parallelism.mode, ParallelMode::ForceRowWise)
            && !needs_leaf_renewal
            && custom_objective.is_none()
            && train_rows_owned.is_none()
            && config.goss.is_none()
        {
            let gh_b = match config.grad_hess_precision {
                GradHessPrecision::F32 => core::mem::size_of::<GradHess>(),
                GradHessPrecision::F64 => core::mem::size_of::<GradHessF64>(),
            };
            let worker_hist_slots = match config.growth.policy {
                TreeGrowthPolicy::Oblivious { depth } => {
                    let max_hist_level_cells = 1usize << (depth.saturating_sub(1));
                    let max_budget_cells =
                        (OBLIVIOUS_HIST_POOL_BUDGET_BYTES / (2 * bytes_per_slot_raw).max(1)).max(2);
                    2usize
                        .saturating_mul(max_hist_level_cells.min(max_budget_cells).max(1))
                        .saturating_add(1)
                }
                _ => hist_slots,
            };
            let est_worker_bytes = worker_hist_slots
                .saturating_mul(bytes_per_slot_raw)
                .saturating_add(total_output_len.saturating_mul(gh_b))
                .saturating_add(n_rows.saturating_mul(24 + 2 * gh_b));
            if est_worker_bytes.saturating_mul(num_outputs) <= PARALLEL_CLASS_BATCHER_BUDGET_BYTES {
                let mut worker_cfg = config.clone();
                worker_cfg.parallelism.num_threads = Some(threads_per_class);
                let init_slots: Vec<CacheLineAligned<Mutex<Option<Result<ParallelClassSlot>>>>> =
                    (0..num_outputs)
                        .map(|_| CacheLineAligned::new(Mutex::new(None)))
                        .collect();
                let next_c = AtomicUsize::new(0);
                let eff_t = pool.num_threads().min(num_outputs);
                pool.broadcast_up_to(eff_t, |_tid, _| {
                    loop {
                        let c = next_c.fetch_add(1, Ordering::Relaxed);
                        if c >= num_outputs {
                            return;
                        }
                        let res = ThreadPool::new(threads_per_class).and_then(|pool_worker| {
                            let worker = Self::try_new_internal(
                                &worker_cfg,
                                objective.clone(),
                                None,
                                None,
                                dataset,
                                mappers,
                                &pool_worker,
                                false,
                            )?;
                            let tree_buf = if is_oblivious {
                                ParallelClassTreeBuf::Oblivious(
                                    worker.allocate_oblivious_tree_buffer(),
                                )
                            } else {
                                ParallelClassTreeBuf::Flat(worker.allocate_tree_buffer())
                            };
                            Ok(ParallelClassSlot {
                                worker: Box::new(worker),
                                pool_worker,
                                tree_buf,
                                ready: false,
                            })
                        });
                        *init_slots[c].lock().unwrap_or_else(|e| e.into_inner()) = Some(res);
                    }
                });
                let mut slots = Vec::with_capacity(num_outputs);
                for slot in init_slots {
                    let built = slot
                        .into_inner()
                        .into_inner()
                        .unwrap_or_else(|e| e.into_inner())
                        .ok_or_else(|| ArborError::InvalidData {
                            context: "GbdtWorkspace::try_new",
                            reason: "missing parallel class batcher slot".to_string(),
                        })??;
                    slots.push(CacheLineAligned::new(Mutex::new(built)));
                }
                Some(ParallelClassBatcher {
                    cached_iter: None,
                    slots,
                })
            } else {
                None
            }
        } else {
            None
        };

        Ok(Self {
            config: config.clone(),
            objective,
            num_outputs,
            leaf_vector_dim,
            trees_per_iteration,
            is_oblivious,
            effective_reg,
            needs_leaf_renewal,
            n_rows,
            dataset_n_rows,
            train_rows: train_rows_owned,
            train_rows_sorted,
            subset_ds_indices,
            n_features,
            max_threads,
            topology: CpuTopology::detect(),
            max_active_dense_bins: 0,
            kernel_backend: KernelBackend::Auto
                .resolve()
                .unwrap_or(KernelBackend::Scalar),
            max_tree_leaves,
            max_sub_depth: DEFAULT_MAX_HIST_SUB_DEPTH,
            active_output_idx: 0,
            prepared_grad_iter: None,
            last_bag_rows: n_rows,
            layout,
            auto_row_wise_family,
            row_major_bin,
            execution_groups,
            exec_group_spans,
            exec_group_profiles,
            bundle_workspaces,
            arena,
            partitioner,
            slot_mgr,
            grads,
            grads_f64,
            scores,
            rf_init_scores,
            rf_tree_sum,
            rf_completed_rounds: 0,
            dart_init_scores,
            dart_fit_scores,
            dart_quant_nodes,
            dart_quant_cat_bitsets,
            dart_tree_spans,
            dart_iter_weights,
            dart_dropped_iters,
            dart_is_dropped,
            dart_current_shrinkage: config.learning_rate,
            dart_current_drop_scale: 1.0,
            dart_has_dropped: false,
            block_totals: vec![HistBin::zero(); max_blocks],
            build_nodes: Vec::with_capacity(max_nodes),
            expand_queue: ExpandHeap::with_capacity(max_tree_leaves.saturating_add(1)),
            bfs_order: Vec::with_capacity(max_nodes),
            bfs_remap: vec![0; max_nodes],
            quant_nodes: Vec::with_capacity(max_nodes),
            monotone_constraints,
            interaction_tracker,
            main_split_ws,
            main_best_cat_left_bins_large,
            fused_feat_mask,
            max_cat_words,
            max_raw_cat_words,
            node_cat_bitsets,
            node_cat_bitset_words,
            quant_cat_bitsets,
            tmp_cat_bitset,
            leaf_renewal_scratch,
            lambdarank_scratch: None,
            objective_scratch,
            oblivious_ws,
            vector_flat,
            col_stripe2_bins,
            col_stripe2_counts,
            col_stripe3_bins,
            col_stripe3_counts,
            parallel_class_batcher,
            goss_rank_buf,
            goss_state,
            goss_multipliers,
            goss_active_this_iter: false,
            goss_bag_rows: n_rows,
            valid_features,
            valid_features_slot_ordered,
            feature_active_flag: vec![false; n_features],
            tree_features: Vec::with_capacity(n_features),
            tree_features_slot_ordered: Vec::with_capacity(n_features),
            active_exec_groups: Vec::with_capacity(n_exec_groups),
            active_chunk_mask: vec![0u64; chunk_mask_words],
            all_features_active: true,
            total_active_bins: 0,
            tree_split_scan_work_one: 0,
            node_features: Vec::with_capacity(n_features),
            feature_split_counts: vec![0; n_features],
            feature_gain_sums: vec![0.0; n_features],
        })
    }

    /// Number of raw margin outputs per sample (`1` for scalar tasks, `K >= 2` for multi-output).
    #[inline]
    pub fn num_outputs(&self) -> usize {
        self.num_outputs
    }

    /// Per-leaf output vector dimensionality (`1` for scalar / `SeparateTrees`, `num_outputs` for
    /// `MultiOutputStrategy::VectorLeaf`).
    #[inline]
    pub fn leaf_vector_dim(&self) -> usize {
        self.leaf_vector_dim
    }

    /// Number of trees built per boosting iteration (`num_outputs / leaf_vector_dim`).
    #[inline]
    pub fn trees_per_iteration(&self) -> usize {
        self.trees_per_iteration
    }

    /// Returns `true` if this workspace is configured for symmetric `TreeGrowthPolicy::Oblivious`.
    #[inline]
    pub fn is_oblivious(&self) -> bool {
        self.is_oblivious
    }

    /// Number of in-bag rows used to construct the most recently built tree (equals `top_k + other_k`
    /// when GOSS is active, or `bag_rows` under standard subsampling).
    #[inline]
    pub fn last_bag_rows(&self) -> usize {
        self.last_bag_rows
    }

    /// Pre-allocates or resizes the workspace's [`LambdaRankScratch`] for `groups` so subsequent
    /// boosting iterations execute with zero heap allocations.
    pub fn ensure_lambdarank_scratch(&mut self, groups: &[u32]) -> Result<()> {
        let mut max_group_len = 0usize;
        for (q_idx, &g) in groups.iter().enumerate() {
            if g == 0 {
                return Err(ArborError::InvalidData {
                    context: "LambdaRank::groups",
                    reason: format!("group {q_idx} size must be >= 1, got 0"),
                });
            }
            max_group_len = max_group_len.max(g as usize);
        }
        let needs_alloc = match &self.lambdarank_scratch {
            Some(sc) => {
                sc.max_group_len() < max_group_len
                    || sc.max_groups() < groups.len()
                    || sc.max_threads() < self.max_threads
            }
            None => true,
        };
        if needs_alloc {
            self.lambdarank_scratch = Some(LambdaRankScratch::try_new(
                max_group_len,
                groups.len(),
                self.max_threads,
            )?);
        }
        Ok(())
    }

    /// Returns `true` if this workspace materialized a [`RowMajorMultiValBin`] table according
    /// to the configured [`ParallelMode`] and L1-dTLB cost model.
    #[inline]
    pub fn has_row_major_bin(&self) -> bool {
        self.row_major_bin.is_some()
    }

    /// Returns active payload bytes of the materialized [`RowMajorMultiValBin`] table (`0` when
    /// running column-wise only).
    #[inline]
    pub fn row_major_storage_bytes(&self) -> usize {
        self.row_major_bin
            .as_ref()
            .map_or(0, RowMajorMultiValBin::storage_bytes)
    }

    /// Evaluates the per-leaf col-wise vs row-wise cost model for `leaf_rows` on `n_threads`.
    #[inline]
    pub(crate) fn should_use_row_wise(&self, leaf_rows: usize, n_threads: usize) -> bool {
        match self.config.parallelism.mode {
            ParallelMode::ForceColWise => false,
            ParallelMode::ForceRowWise => self.row_major_bin.is_some(),
            ParallelMode::Auto => {
                if self.row_major_bin.is_none() || n_threads <= 1 {
                    return false;
                }
                let bytes_per_slot = self
                    .layout
                    .total_padded_bins()
                    .saturating_mul(core::mem::size_of::<HistBin>() + core::mem::size_of::<u32>());
                if bytes_per_slot > ROW_WISE_MAX_HIST_BYTES {
                    return false;
                }
                let g_act = self.active_exec_groups.len();
                let max_auto_groups = if self.config.determinism.deterministic {
                    ROW_WISE_MAX_AUTO_GROUPS
                } else {
                    (2 * n_threads).max(ROW_WISE_MAX_AUTO_GROUPS)
                };
                if g_act == 0 || g_act > max_auto_groups {
                    return false;
                }
                if bytes_per_slot > ROW_WISE_L1D_HIST_BYTES {
                    // When a full row-wise histogram slot exceeds the 48 KiB L1d cache, prefer
                    // L1d-resident column-wise execution whenever `g_act` already saturates
                    // `n_threads` or matches/exceeds the active deterministic row-block wave width.
                    if g_act >= n_threads {
                        return false;
                    }
                    if self.config.determinism.deterministic {
                        let b_row = self.config.determinism.deterministic_row_block_size;
                        let det_blocks = n_threads.min(leaf_rows.div_ceil(b_row));
                        if det_blocks <= g_act {
                            return false;
                        }
                    }
                    let merge_floor = 8usize
                        .saturating_mul(n_threads)
                        .saturating_mul(self.total_active_bins)
                        / g_act;
                    return leaf_rows >= ROW_WISE_AUTO_MIN_ROWS.max(merge_floor);
                }
                let merge_floor = 4usize
                    .saturating_mul(n_threads)
                    .saturating_mul(self.total_active_bins)
                    / g_act;
                leaf_rows >= ROW_WISE_AUTO_MIN_ROWS.max(merge_floor)
            }
        }
    }

    /// Overrides the maximum chained histogram subtraction depth (`0` forces exact recomputation
    /// on every child node for differential verification).
    #[cfg(test)]
    pub(crate) fn set_max_sub_depth(&mut self, max_sub_depth: u8) {
        self.max_sub_depth = max_sub_depth;
        if let Some(batcher) = self.parallel_class_batcher.as_mut() {
            for slot in &batcher.slots {
                slot.lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .worker
                    .set_max_sub_depth(max_sub_depth);
            }
        }
    }

    /// Allocates a [`CompiledTreeBuffer`] sized for this workspace's maximum possible tree size,
    /// categorical raw-bitset capacity, and vector-leaf dimensionality.
    pub fn allocate_tree_buffer(&self) -> CompiledTreeBuffer {
        let max_internal = self.max_tree_leaves.saturating_sub(1);
        let cat_words = max_internal
            .saturating_mul(self.max_raw_cat_words)
            .min(MAX_EAGER_CAT_BITSET_WORDS);
        CompiledTreeBuffer::with_capacities_and_leaf_dim(
            self.max_tree_leaves,
            cat_words,
            self.leaf_vector_dim as u32,
        )
    }

    /// Allocates a [`CompiledObliviousTreeBuffer`] sized for this workspace's symmetric tree depth,
    /// categorical raw-bitset capacity, and vector-leaf dimensionality.
    pub fn allocate_oblivious_tree_buffer(&self) -> CompiledObliviousTreeBuffer {
        let max_depth = match self.config.growth.policy {
            TreeGrowthPolicy::Oblivious { depth } => depth,
            _ => 0,
        };
        let cat_words = max_depth
            .saturating_mul(self.max_raw_cat_words)
            .min(MAX_EAGER_CAT_BITSET_WORDS);
        CompiledObliviousTreeBuffer::with_capacities(
            max_depth,
            self.leaf_vector_dim as u32,
            cat_words,
        )
    }

    /// Current raw margin scores across all `n_rows * num_outputs` entries (row-major).
    #[inline]
    pub fn scores(&self) -> &[f64] {
        self.scores.as_slice()
    }

    /// Cumulative per-feature split counts across all trees built in this workspace.
    #[inline]
    pub fn feature_importance_split(&self) -> &[u64] {
        &self.feature_split_counts
    }

    /// Cumulative per-feature split loss reductions (`-2 * delta_obj`) across all trees built.
    #[inline]
    pub fn feature_importance_gain(&self) -> &[f64] {
        &self.feature_gain_sums
    }

    /// Evaluates current training objective loss with zero heap allocations (reusing
    /// pre-allocated [`LambdaRankScratch`] and [`ObjectiveScratch`]).
    pub fn eval_training_loss(
        &mut self,
        targets: &TrainingTargets<'_>,
        pool: &ThreadPool,
    ) -> Result<f64> {
        self.eval_training_loss_opt(None, targets, pool)
    }

    /// Evaluates current training objective loss for an arbitrary custom [`Objective`].
    pub fn eval_training_loss_with_objective(
        &mut self,
        objective: &dyn Objective,
        targets: &TrainingTargets<'_>,
        pool: &ThreadPool,
    ) -> Result<f64> {
        self.eval_training_loss_opt(Some(objective), targets, pool)
    }

    pub(crate) fn eval_training_loss_impl(
        &mut self,
        objective: ObjectiveDispatch<'_>,
        targets: &TrainingTargets<'_>,
        pool: &ThreadPool,
    ) -> Result<f64> {
        objective.eval_loss_with_scratch(
            self.scores.as_slice(),
            targets,
            &self.config.determinism,
            self.lambdarank_scratch.as_mut(),
            &mut self.objective_scratch,
            pool,
        )
    }

    fn eval_training_loss_opt(
        &mut self,
        custom_objective: Option<&dyn Objective>,
        targets: &TrainingTargets<'_>,
        pool: &ThreadPool,
    ) -> Result<f64> {
        let dispatch = match custom_objective {
            Some(c) => ObjectiveDispatch::Custom(c),
            None => ObjectiveDispatch::Builtin(&self.objective),
        };
        dispatch.eval_loss_with_scratch(
            self.scores.as_slice(),
            targets,
            &self.config.determinism,
            self.lambdarank_scratch.as_mut(),
            &mut self.objective_scratch,
            pool,
        )
    }

    /// Canonical training metric identifier for this workspace's objective.
    #[inline]
    pub fn metric_name(&self) -> &'static str {
        self.objective.metric_name()
    }

    /// Sample-level gradient storage precision configured for this workspace.
    #[inline]
    pub fn grad_hess_precision(&self) -> GradHessPrecision {
        self.config.grad_hess_precision
    }

    /// Returns `true` when the workspace holds an empty `f32` `ordered_grads` buffer (expected
    /// under [`GradHessPrecision::F64`] to guarantee zero double-allocation).
    #[inline]
    pub fn ordered_grads_f32_is_empty(&self) -> bool {
        self.arena.ordered_grads.as_slice().is_empty()
    }

    /// Returns `true` when the workspace holds an empty `f64` `ordered_grads_f64` buffer
    /// (expected under [`GradHessPrecision::F32`]).
    #[inline]
    pub fn ordered_grads_f64_is_empty(&self) -> bool {
        self.arena.ordered_grads_f64.as_slice().is_empty()
    }

    /// Resets raw scores to a uniform constant `value` and clears feature importance counters
    /// with zero heap allocations.
    pub fn reset_scores(&mut self, value: f64) -> Result<()> {
        if !value.is_finite() {
            return Err(ArborError::InvalidFloat {
                context: "GbdtWorkspace::reset_scores",
                index: 0,
                value,
            });
        }
        self.scores.as_mut_slice().fill(value);
        self.reset_boosting_mode_state_from_scores();
        self.feature_split_counts.fill(0);
        self.feature_gain_sums.fill(0.0);
        self.prepared_grad_iter = None;
        self.goss_active_this_iter = false;
        if let Some(batcher) = self.parallel_class_batcher.as_mut() {
            batcher.cached_iter = None;
        }
        Ok(())
    }

    #[inline]
    fn reset_boosting_mode_state_from_scores(&mut self) {
        match self.config.boosting {
            BoostingType::Gbdt => {}
            BoostingType::Rf => {
                self.rf_init_scores
                    .as_mut_slice()
                    .copy_from_slice(self.scores.as_slice());
                self.rf_tree_sum.as_mut_slice().fill(0.0);
                self.rf_completed_rounds = 0;
            }
            BoostingType::Dart(_) => {
                self.dart_init_scores
                    .as_mut_slice()
                    .copy_from_slice(self.scores.as_slice());
                self.dart_quant_nodes.clear();
                self.dart_quant_cat_bitsets.clear();
                self.dart_tree_spans.clear();
                self.dart_iter_weights.clear();
                self.dart_dropped_iters.clear();
                self.dart_is_dropped.fill(0);
                self.dart_current_shrinkage = self.config.learning_rate;
                self.dart_current_drop_scale = 1.0;
                self.dart_has_dropped = false;
            }
        }
    }

    #[inline]
    fn current_tree_shrinkage(&self) -> f64 {
        match self.config.boosting {
            BoostingType::Gbdt => self.config.learning_rate,
            BoostingType::Rf => 1.0,
            BoostingType::Dart(_) => self.dart_current_shrinkage,
        }
    }

    #[inline]
    pub(crate) fn dart_has_dropped(&self) -> bool {
        self.dart_has_dropped
    }

    #[inline]
    pub(crate) fn dart_dropped_iters(&self) -> &[usize] {
        &self.dart_dropped_iters
    }

    #[inline]
    pub(crate) fn dart_current_drop_scale(&self) -> f64 {
        self.dart_current_drop_scale
    }

    /// Validates `targets` and optional per-row `init_score`, initializes `self.scores`, resets
    /// feature importances, pre-allocates `LambdaRankScratch` if needed, and returns the scalar
    /// ensemble `base_score` (for single-output objectives).
    pub fn init_scores_from_targets(
        &mut self,
        targets: &TrainingTargets<'_>,
        init_score: Option<&[f64]>,
        pool: &ThreadPool,
    ) -> Result<f64> {
        if self.num_outputs != 1 {
            return Err(ArborError::InvalidData {
                context: "GbdtWorkspace::init_scores_from_targets",
                reason: format!(
                    "multi-output objective (num_outputs={}) requires init_scores_vec_from_targets",
                    self.num_outputs
                ),
            });
        }
        let base_scores = self.init_scores_vec_from_targets(targets, init_score, pool)?;
        Ok(base_scores[0])
    }

    /// Validates `targets` and optional `init_score` (`len == n_rows * num_outputs`, row-major),
    /// initializes `self.scores`, resets feature importances, pre-allocates `LambdaRankScratch`
    /// if needed, and returns the `num_outputs`-length `base_scores` vector.
    pub fn init_scores_vec_from_targets(
        &mut self,
        targets: &TrainingTargets<'_>,
        init_score: Option<&[f64]>,
        pool: &ThreadPool,
    ) -> Result<Vec<f64>> {
        self.init_scores_opt(None, targets, init_score, pool)
    }

    /// Multi-output score initializer for an arbitrary custom [`Objective`].
    pub fn init_scores_with_objective(
        &mut self,
        objective: &dyn Objective,
        targets: &TrainingTargets<'_>,
        init_score: Option<&[f64]>,
        pool: &ThreadPool,
    ) -> Result<Vec<f64>> {
        self.init_scores_opt(Some(objective), targets, init_score, pool)
    }

    pub(crate) fn init_scores_impl(
        &mut self,
        objective: ObjectiveDispatch<'_>,
        targets: &TrainingTargets<'_>,
        init_score: Option<&[f64]>,
        pool: &ThreadPool,
    ) -> Result<Vec<f64>> {
        match objective {
            ObjectiveDispatch::Builtin(_) => self.init_scores_opt(None, targets, init_score, pool),
            ObjectiveDispatch::Custom(c) => {
                self.init_scores_opt(Some(c), targets, init_score, pool)
            }
        }
    }

    /// Initializes workspace scores and feature importances for incremental continuation
    /// (`GbdtBooster::fit_continue`) by evaluating `prev_ensemble` onto `self.scores` in exact
    /// ascending tree order (`0`-ULP identical to uninterrupted training).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn init_continue_state_impl(
        &mut self,
        objective: ObjectiveDispatch<'_>,
        prev_ensemble: &TreeEnsemble,
        prev_split_importance: &[u64],
        prev_gain_importance: &[f64],
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: &TrainingTargets<'_>,
        init_score: Option<&[f64]>,
        pool: &ThreadPool,
    ) -> Result<()> {
        const CTX: &str = "GbdtWorkspace::init_continue_state";
        let num_outputs_obj = objective.num_outputs();
        if num_outputs_obj != self.num_outputs {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: self.num_outputs,
                actual: num_outputs_obj,
            });
        }
        objective.validate_targets(targets, self.n_rows)?;
        if matches!(objective, ObjectiveDispatch::Builtin(_))
            && matches!(
                self.objective,
                BuiltinObjective::LambdaRank(_) | BuiltinObjective::XeNdcg(_)
            )
            && let Some(groups) = targets.groups
        {
            self.ensure_lambdarank_scratch(groups)?;
        }

        if prev_split_importance.len() != self.n_features {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: self.n_features,
                actual: prev_split_importance.len(),
            });
        }
        if prev_gain_importance.len() != self.n_features {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: self.n_features,
                actual: prev_gain_importance.len(),
            });
        }
        self.feature_split_counts
            .copy_from_slice(prev_split_importance);
        self.feature_gain_sums.copy_from_slice(prev_gain_importance);
        self.prepared_grad_iter = None;
        self.goss_active_this_iter = false;

        let k = self.num_outputs;
        let base_scores = prev_ensemble.base_scores();
        if base_scores.len() != k {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: k,
                actual: base_scores.len(),
            });
        }

        if let Some(custom) = init_score {
            check_slice_shape("init_score", custom.len(), self.n_rows, k)?;
            validate_finite_slice_f64("init_score", custom)?;
            self.scores.as_mut_slice().copy_from_slice(custom);
        } else {
            let scores = self.scores.as_mut_slice();
            if k == 1 {
                scores.fill(base_scores[0]);
            } else {
                for row_chunk in scores.chunks_exact_mut(k) {
                    row_chunk.copy_from_slice(base_scores);
                }
            }
        }

        eval_ensemble_into_quantized_scores(
            prev_ensemble,
            mappers,
            dataset,
            self.train_rows.as_deref(),
            self.scores.as_mut_slice(),
            pool,
        )?;
        Ok(())
    }

    fn init_scores_opt(
        &mut self,
        custom_objective: Option<&dyn Objective>,
        targets: &TrainingTargets<'_>,
        init_score: Option<&[f64]>,
        pool: &ThreadPool,
    ) -> Result<Vec<f64>> {
        let num_outputs_obj = match custom_objective {
            Some(c) => c.num_outputs(),
            None => self.objective.num_outputs(),
        };
        if num_outputs_obj != self.num_outputs {
            return Err(ArborError::ShapeMismatch {
                context: "GbdtWorkspace::init_scores",
                expected: self.num_outputs,
                actual: num_outputs_obj,
            });
        }
        match custom_objective {
            Some(c) => c.validate_targets(targets, self.n_rows)?,
            None => self.objective.validate_targets(targets, self.n_rows)?,
        }
        if custom_objective.is_none()
            && matches!(
                self.objective,
                BuiltinObjective::LambdaRank(_) | BuiltinObjective::XeNdcg(_)
            )
            && let Some(groups) = targets.groups
        {
            self.ensure_lambdarank_scratch(groups)?;
        }

        self.feature_split_counts.fill(0);
        self.feature_gain_sums.fill(0.0);
        self.prepared_grad_iter = None;
        self.goss_active_this_iter = false;

        let k = self.num_outputs;

        let out_base_scores = if let Some(custom) = init_score {
            check_slice_shape("init_score", custom.len(), self.n_rows, k)?;
            validate_finite_slice_f64("init_score", custom)?;
            self.scores.as_mut_slice().copy_from_slice(custom);
            vec![0.0; k]
        } else {
            let base_scores = match custom_objective {
                Some(c) => c.init_scores(targets, &self.config.determinism, pool)?,
                None => self
                    .objective
                    .init_scores(targets, &self.config.determinism, pool)?,
            };
            if base_scores.len() != k {
                return Err(ArborError::ShapeMismatch {
                    context: "Objective::init_scores",
                    expected: k,
                    actual: base_scores.len(),
                });
            }
            validate_finite_slice_f64("Objective::init_scores", &base_scores)?;
            let scores = self.scores.as_mut_slice();
            if k == 1 {
                scores.fill(base_scores[0]);
            } else {
                for row_chunk in scores.chunks_exact_mut(k) {
                    row_chunk.copy_from_slice(&base_scores);
                }
            }
            base_scores
        };
        self.reset_boosting_mode_state_from_scores();
        Ok(out_base_scores)
    }

    /// Computes sample-level `(grad, hess)` across all `K = num_outputs()` outputs ONCE for
    /// `iter_idx` (and applies GOSS gradient selection/scaling when `config.goss.is_some()`)
    /// with **zero heap allocations**.
    ///
    /// For [`BoostingType::Dart`] when trees are dropped (`iter_idx > 0`), prefer
    /// [`Self::prepare_iteration_gradients_for_dataset`] (or let
    /// [`Self::build_next_tree_into_buffer`] prepare gradients automatically).
    pub fn prepare_iteration_gradients(
        &mut self,
        iter_idx: usize,
        targets: &TrainingTargets<'_>,
        pool: &ThreadPool,
    ) -> Result<()> {
        self.prepare_iteration_gradients_opt(iter_idx, None, None, targets, pool)
    }

    /// Computes sample-level `(grad, hess)` across all `K = num_outputs()` outputs ONCE for
    /// `iter_idx` (including DART dropped-tree active score reconstruction) with **zero heap
    /// allocations**.
    pub fn prepare_iteration_gradients_for_dataset(
        &mut self,
        iter_idx: usize,
        dataset: &QuantizedDataset,
        targets: &TrainingTargets<'_>,
        pool: &ThreadPool,
    ) -> Result<()> {
        self.prepare_iteration_gradients_opt(iter_idx, Some(dataset), None, targets, pool)
    }

    /// Zero-allocation iteration gradient & GOSS preparation for an arbitrary custom [`Objective`].
    pub fn prepare_iteration_gradients_with_objective(
        &mut self,
        iter_idx: usize,
        objective: &dyn Objective,
        targets: &TrainingTargets<'_>,
        pool: &ThreadPool,
    ) -> Result<()> {
        self.prepare_iteration_gradients_opt(iter_idx, None, Some(objective), targets, pool)
    }

    /// Zero-allocation iteration gradient, DART active-score reconstruction, and GOSS preparation
    /// for an arbitrary custom [`Objective`].
    pub fn prepare_iteration_gradients_for_dataset_with_objective(
        &mut self,
        iter_idx: usize,
        dataset: &QuantizedDataset,
        objective: &dyn Objective,
        targets: &TrainingTargets<'_>,
        pool: &ThreadPool,
    ) -> Result<()> {
        self.prepare_iteration_gradients_opt(
            iter_idx,
            Some(dataset),
            Some(objective),
            targets,
            pool,
        )
    }

    pub(crate) fn prepare_iteration_gradients_impl(
        &mut self,
        iter_idx: usize,
        dataset: Option<&QuantizedDataset>,
        objective: ObjectiveDispatch<'_>,
        targets: &TrainingTargets<'_>,
        pool: &ThreadPool,
    ) -> Result<()> {
        match objective {
            ObjectiveDispatch::Builtin(_) => {
                self.prepare_iteration_gradients_opt(iter_idx, dataset, None, targets, pool)
            }
            ObjectiveDispatch::Custom(c) => {
                self.prepare_iteration_gradients_opt(iter_idx, dataset, Some(c), targets, pool)
            }
        }
    }

    fn prepare_iteration_gradients_opt(
        &mut self,
        iter_idx: usize,
        dataset: Option<&QuantizedDataset>,
        custom_objective: Option<&dyn Objective>,
        targets: &TrainingTargets<'_>,
        pool: &ThreadPool,
    ) -> Result<()> {
        let num_outputs_obj = match custom_objective {
            Some(c) => c.num_outputs(),
            None => self.objective.num_outputs(),
        };
        if num_outputs_obj != self.num_outputs {
            return Err(ArborError::ShapeMismatch {
                context: "GbdtWorkspace::prepare_iteration_gradients",
                expected: self.num_outputs,
                actual: num_outputs_obj,
            });
        }
        if pool.num_threads() > self.max_threads {
            return Err(ArborError::ShapeMismatch {
                context: "GbdtWorkspace::pool",
                expected: self.max_threads,
                actual: pool.num_threads(),
            });
        }

        if let BoostingType::Dart(dart) = self.config.boosting {
            self.select_dart_dropped_iters(iter_idx, dart)?;
            if self.dart_has_dropped {
                let ds = dataset.ok_or_else(|| ArborError::InvalidData {
                    context: "GbdtWorkspace::prepare_iteration_gradients",
                    reason: "BoostingType::Dart with dropped trees requires prepare_iteration_gradients_for_dataset"
                        .to_string(),
                })?;
                self.compute_dart_fit_scores(iter_idx, ds, pool)?;
            }
        }

        let eval_scores = match self.config.boosting {
            BoostingType::Gbdt => self.scores.as_slice(),
            BoostingType::Rf => self.rf_init_scores.as_slice(),
            BoostingType::Dart(_) => {
                if self.dart_has_dropped {
                    self.dart_fit_scores.as_slice()
                } else {
                    self.scores.as_slice()
                }
            }
        };

        let seed = self.config.determinism.seed;
        let dispatch = match custom_objective {
            Some(c) => ObjectiveDispatch::Custom(c),
            None => ObjectiveDispatch::Builtin(&self.objective),
        };
        match self.config.grad_hess_precision {
            GradHessPrecision::F32 => {
                dispatch.compute_all_gradients_with_scratch(
                    eval_scores,
                    targets,
                    seed,
                    iter_idx as u64,
                    self.grads.as_mut_slice(),
                    self.lambdarank_scratch.as_mut(),
                    &mut self.objective_scratch,
                    pool,
                )?;
            }
            GradHessPrecision::F64 => {
                dispatch.compute_all_gradients_with_scratch_f64(
                    eval_scores,
                    targets,
                    seed,
                    iter_idx as u64,
                    self.grads_f64.as_mut_slice(),
                    self.lambdarank_scratch.as_mut(),
                    &mut self.objective_scratch,
                    pool,
                )?;
            }
        }
        self.apply_goss_to_gradients(iter_idx)?;
        self.prepared_grad_iter = Some(iter_idx);
        Ok(())
    }

    /// Deterministically selects dropped prior boosting iterations for DART round `iter_idx`
    /// (`0`-ULP `1T == NT`, zero heap allocations).
    fn select_dart_dropped_iters(&mut self, iter_idx: usize, dart: DartConfig) -> Result<()> {
        let m_est = self.config.n_estimators as usize;
        if iter_idx >= m_est {
            return Err(ArborError::InvalidData {
                context: "GbdtWorkspace::select_dart_dropped_iters",
                reason: format!(
                    "DART iteration index {iter_idx} exceeds configured n_estimators ({m_est})"
                ),
            });
        }
        let t = self.dart_iter_weights.len();
        if t != iter_idx {
            return Err(ArborError::InvalidData {
                context: "GbdtWorkspace::select_dart_dropped_iters",
                reason: format!(
                    "DART iteration index mismatch: expected iter_idx={t}, got {iter_idx}"
                ),
            });
        }
        self.dart_dropped_iters.clear();
        let eta = self.config.learning_rate;

        if iter_idx == 0 || dart.drop_rate == 0.0 {
            self.dart_has_dropped = false;
            self.dart_current_shrinkage = eta;
            self.dart_current_drop_scale = 1.0;
            return Ok(());
        }

        let eff_drop_seed = dart
            .drop_seed
            .unwrap_or(self.config.determinism.seed ^ DART_SEED_DOMAIN);
        let round_seed = eff_drop_seed ^ (iter_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let mut rng = Xoshiro256PlusPlus::from_seed(round_seed);

        let u_skip = rng.next_f64();
        if dart.skip_drop > 0.0 && (dart.skip_drop >= 1.0 || u_skip < dart.skip_drop) {
            self.dart_has_dropped = false;
            self.dart_current_shrinkage = eta;
            self.dart_current_drop_scale = 1.0;
            return Ok(());
        }

        let sum_w: f64 = self.dart_iter_weights[..t].iter().sum();
        for s in 0..t {
            let p_s = if dart.uniform_drop || sum_w <= 0.0 {
                dart.drop_rate
            } else {
                (dart.drop_rate * self.dart_iter_weights[s] * ((t as f64) / sum_w)).clamp(0.0, 1.0)
            };
            if rng.next_f64() < p_s {
                self.dart_dropped_iters.push(s);
            }
        }
        if self.dart_dropped_iters.is_empty() {
            self.dart_dropped_iters.push(rng.next_usize_below(t));
        }
        if let Some(cap) = dart.max_drop
            && self.dart_dropped_iters.len() > cap as usize
        {
            let len = self.dart_dropped_iters.len();
            for i in (1..len).rev() {
                let j = rng.next_usize_below(i + 1);
                self.dart_dropped_iters.swap(i, j);
            }
            self.dart_dropped_iters.truncate(cap as usize);
            self.dart_dropped_iters.sort_unstable();
        }

        let k_f = self.dart_dropped_iters.len() as f64;
        self.dart_has_dropped = true;
        if dart.xgboost_dart_mode {
            self.dart_current_shrinkage = eta / (k_f + 1.0);
            self.dart_current_drop_scale = k_f / (k_f + 1.0);
        } else {
            self.dart_current_shrinkage = eta / (k_f + eta);
            self.dart_current_drop_scale = k_f / (k_f + eta);
        }
        Ok(())
    }

    /// Reconstructs active non-dropped training scores `self.dart_fit_scores` in `O(N * min(k, t-k))`
    /// with zero heap allocations and `0`-ULP `1T == NT` parity.
    fn compute_dart_fit_scores(
        &mut self,
        iter_idx: usize,
        dataset: &QuantizedDataset,
        pool: &ThreadPool,
    ) -> Result<()> {
        let t = iter_idx;
        let k_drop = self.dart_dropped_iters.len();
        let k_out = self.num_outputs;
        let n_rows = self.n_rows;

        if 2 * k_drop <= t {
            self.dart_fit_scores
                .as_mut_slice()
                .copy_from_slice(self.scores.as_slice());
            let dart_nodes = &self.dart_quant_nodes;
            let dart_cats = &self.dart_quant_cat_bitsets;
            let spans = &self.dart_tree_spans;
            let dropped = &self.dart_dropped_iters;
            let train_rows_ref = self.train_rows.as_deref();
            let dst = self.dart_fit_scores.as_mut_slice();

            Self::apply_quant_rows_parallel(n_rows, k_out, dst, pool, |r, row_scores| {
                let ds_row = match train_rows_ref {
                    Some(tr) => tr[r] as usize,
                    None => r,
                };
                for &s in dropped {
                    for (c, score_slot) in row_scores.iter_mut().enumerate() {
                        let span = spans[s * k_out + c];
                        let q_nodes = &dart_nodes[span.node_start..span.node_start + span.node_len];
                        let q_cats = &dart_cats[span.cat_start..span.cat_start + span.cat_len];
                        *score_slot -= eval_quant_tree(q_nodes, q_cats, dataset, ds_row)?;
                    }
                }
                Ok(())
            })?;
        } else {
            self.dart_fit_scores
                .as_mut_slice()
                .copy_from_slice(self.dart_init_scores.as_slice());
            if k_drop < t {
                self.dart_is_dropped[..t].fill(0);
                for &s in &self.dart_dropped_iters {
                    self.dart_is_dropped[s] = 1;
                }
                let dart_nodes = &self.dart_quant_nodes;
                let dart_cats = &self.dart_quant_cat_bitsets;
                let spans = &self.dart_tree_spans;
                let is_dropped = &self.dart_is_dropped[..t];
                let train_rows_ref = self.train_rows.as_deref();
                let dst = self.dart_fit_scores.as_mut_slice();

                Self::apply_quant_rows_parallel(n_rows, k_out, dst, pool, |r, row_scores| {
                    let ds_row = match train_rows_ref {
                        Some(tr) => tr[r] as usize,
                        None => r,
                    };
                    for (s, &flag) in is_dropped.iter().enumerate() {
                        if flag != 0 {
                            continue;
                        }
                        for (c, score_slot) in row_scores.iter_mut().enumerate() {
                            let span = spans[s * k_out + c];
                            let q_nodes =
                                &dart_nodes[span.node_start..span.node_start + span.node_len];
                            let q_cats = &dart_cats[span.cat_start..span.cat_start + span.cat_len];
                            *score_slot += eval_quant_tree(q_nodes, q_cats, dataset, ds_row)?;
                        }
                    }
                    Ok(())
                })?;
            }
        }
        Ok(())
    }

    /// Applies a per-row quantized score update over `0..n_rows` across disjoint row chunks of
    /// row-major `scores` (`len == n_rows * k_out`) with zero heap allocations and `0`-ULP `1T == NT`.
    fn apply_quant_rows_parallel<F>(
        n_rows: usize,
        k_out: usize,
        scores: &mut [f64],
        pool: &ThreadPool,
        row_fn: F,
    ) -> Result<()>
    where
        F: Fn(usize, &mut [f64]) -> Result<()> + Sync,
    {
        if n_rows < PARALLEL_OOB_MIN_ROWS || pool.num_threads() <= 1 {
            for r in 0..n_rows {
                row_fn(r, &mut scores[r * k_out..(r + 1) * k_out])?;
            }
            return Ok(());
        }
        let num_chunks = pool
            .num_threads()
            .saturating_mul(4)
            .min(n_rows / (PARALLEL_OOB_MIN_ROWS / 2).max(1))
            .clamp(1, MAX_PARALLEL_SLOTS);
        if num_chunks <= 1 {
            for r in 0..n_rows {
                row_fn(r, &mut scores[r * k_out..(r + 1) * k_out])?;
            }
            return Ok(());
        }

        let mut slots: [OobScoreChunkSlot<'_>; MAX_PARALLEL_SLOTS] =
            [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_PARALLEL_SLOTS];
        let base = n_rows / num_chunks;
        let rem = n_rows % num_chunks;
        let mut rest_scores: &mut [f64] = scores;
        let mut row_start = 0usize;

        for (cid, slot) in slots.iter_mut().take(num_chunks).enumerate() {
            let len = base + usize::from(cid < rem);
            let (head, tail) = rest_scores.split_at_mut(len * k_out);
            *slot.get_mut().unwrap_or_else(|e| e.into_inner()) =
                Some((row_start..row_start + len, row_start, head));
            row_start += len;
            rest_scores = tail;
        }

        let next_chunk = AtomicUsize::new(0);
        let first_err_idx = AtomicUsize::new(usize::MAX);
        let first_err: Mutex<Option<ArborError>> = Mutex::new(None);
        let row_fn_ref = &row_fn;
        let eff_threads = pool.num_threads().min(num_chunks);

        pool.broadcast_up_to(eff_threads, |tid, _| {
            if tid >= num_chunks {
                return;
            }
            loop {
                let cid = next_chunk.fetch_add(1, Ordering::Relaxed);
                if cid >= num_chunks {
                    break;
                }
                let Some((row_range, base_row, scores_chunk)) =
                    slots[cid].lock().unwrap_or_else(|e| e.into_inner()).take()
                else {
                    continue;
                };
                for r in row_range {
                    let local = r - base_row;
                    if let Err(err) =
                        row_fn_ref(r, &mut scores_chunk[local * k_out..(local + 1) * k_out])
                    {
                        if r < first_err_idx.fetch_min(r, Ordering::Relaxed) {
                            *first_err.lock().unwrap_or_else(|e| e.into_inner()) = Some(err);
                        }
                        return;
                    }
                }
            }
        });

        if first_err_idx.load(Ordering::Relaxed) != usize::MAX {
            return Err(take_parallel_error(first_err, "apply_quant_rows_parallel"));
        }
        Ok(())
    }

    /// Applies exact per-row leaf rescaling delta `canonicalize_zero(v_old * alpha_drop) - v_old`
    /// for all DART dropped iterations onto pre-quantized validation `val_scores` BEFORE the
    /// workspace scales `dart_quant_nodes` in-place (zero heap allocations, `0`-ULP `1T == NT`).
    pub(crate) fn apply_dart_dropped_delta_to_quantized_eval(
        &self,
        dataset: &QuantizedDataset,
        val_scores: &mut [f64],
        pool: &ThreadPool,
    ) -> Result<()> {
        if !self.dart_has_dropped {
            return Ok(());
        }
        let n_val = dataset.n_rows();
        let k_out = self.num_outputs;
        check_slice_shape(
            "GbdtWorkspace::apply_dart_dropped_delta_to_quantized_eval",
            val_scores.len(),
            n_val,
            k_out,
        )?;
        let alpha = self.dart_current_drop_scale;
        let dart_nodes = &self.dart_quant_nodes;
        let dart_cats = &self.dart_quant_cat_bitsets;
        let spans = &self.dart_tree_spans;
        let dropped = &self.dart_dropped_iters;

        Self::apply_quant_rows_parallel(n_val, k_out, val_scores, pool, |r, row_scores| {
            for &s in dropped {
                for (c, score_slot) in row_scores.iter_mut().enumerate() {
                    let span = spans[s * k_out + c];
                    let q_nodes = &dart_nodes[span.node_start..span.node_start + span.node_len];
                    let q_cats = &dart_cats[span.cat_start..span.cat_start + span.cat_len];
                    let v_old = eval_quant_tree(q_nodes, q_cats, dataset, r)?;
                    let v_new = canonicalize_zero(v_old * alpha);
                    *score_slot += v_new - v_old;
                }
            }
            Ok(())
        })
    }

    /// Applies exact per-row leaf rescaling delta for all DART dropped iterations onto a
    /// zero-copy row subset of a pre-quantized validation dataset (`EvalFeatures::QuantizedSubset`).
    pub(crate) fn apply_dart_dropped_delta_to_quantized_subset_eval(
        &self,
        dataset: &QuantizedDataset,
        rows: &[u32],
        val_scores: &mut [f64],
        pool: &ThreadPool,
    ) -> Result<()> {
        if !self.dart_has_dropped {
            return Ok(());
        }
        let n_val = rows.len();
        let k_out = self.num_outputs;
        check_slice_shape(
            "GbdtWorkspace::apply_dart_dropped_delta_to_quantized_subset_eval",
            val_scores.len(),
            n_val,
            k_out,
        )?;
        let alpha = self.dart_current_drop_scale;
        let dart_nodes = &self.dart_quant_nodes;
        let dart_cats = &self.dart_quant_cat_bitsets;
        let spans = &self.dart_tree_spans;
        let dropped = &self.dart_dropped_iters;

        Self::apply_quant_rows_parallel(n_val, k_out, val_scores, pool, |r, row_scores| {
            let ds_row = rows[r] as usize;
            for &s in dropped {
                for (c, score_slot) in row_scores.iter_mut().enumerate() {
                    let span = spans[s * k_out + c];
                    let q_nodes = &dart_nodes[span.node_start..span.node_start + span.node_len];
                    let q_cats = &dart_cats[span.cat_start..span.cat_start + span.cat_len];
                    let v_old = eval_quant_tree(q_nodes, q_cats, dataset, ds_row)?;
                    let v_new = canonicalize_zero(v_old * alpha);
                    *score_slot += v_new - v_old;
                }
            }
            Ok(())
        })
    }

    /// Applies exact per-row leaf rescaling delta `canonicalize_zero(v_old * alpha_drop) - v_old`
    /// for all DART dropped iterations onto row-major bin validation `val_scores` BEFORE the
    /// workspace scales `dart_quant_nodes` in-place (zero heap allocations, `0`-ULP `1T == NT`).
    pub(crate) fn apply_dart_dropped_delta_to_block_eval(
        &self,
        eval_bins: &[u16],
        n_val_rows: usize,
        val_scores: &mut [f64],
        pool: &ThreadPool,
    ) -> Result<()> {
        if !self.dart_has_dropped {
            return Ok(());
        }
        let n_features = self.n_features;
        let k_out = self.num_outputs;
        check_slice_shape(
            "GbdtWorkspace::apply_dart_dropped_delta_to_block_eval",
            eval_bins.len(),
            n_val_rows,
            n_features,
        )?;
        check_slice_shape(
            "GbdtWorkspace::apply_dart_dropped_delta_to_block_eval",
            val_scores.len(),
            n_val_rows,
            k_out,
        )?;
        let alpha = self.dart_current_drop_scale;
        let dart_nodes = &self.dart_quant_nodes;
        let dart_cats = &self.dart_quant_cat_bitsets;
        let spans = &self.dart_tree_spans;
        let dropped = &self.dart_dropped_iters;

        Self::apply_quant_rows_parallel(n_val_rows, k_out, val_scores, pool, |r, row_scores| {
            let row_bins = &eval_bins[r * n_features..(r + 1) * n_features];
            for &s in dropped {
                for (c, score_slot) in row_scores.iter_mut().enumerate() {
                    let span = spans[s * k_out + c];
                    let q_nodes = &dart_nodes[span.node_start..span.node_start + span.node_len];
                    let q_cats = &dart_cats[span.cat_start..span.cat_start + span.cat_len];
                    let v_old = eval_quant_tree_row_bins(q_nodes, q_cats, row_bins);
                    let v_new = canonicalize_zero(v_old * alpha);
                    *score_slot += v_new - v_old;
                }
            }
            Ok(())
        })
    }

    /// Applies strictly `O(N)` zero-allocation GOSS selection and small-gradient amplification
    /// across all `K` outputs when `self.config.goss` is configured.
    fn apply_goss_to_gradients(&mut self, iter_idx: usize) -> Result<()> {
        let Some(goss) = self.config.goss else {
            self.goss_active_this_iter = false;
            self.goss_bag_rows = self.n_rows;
            return Ok(());
        };

        let n = self.n_rows;
        let top_k = ((n as f64) * goss.top_rate).floor() as usize;
        let other_k = ((n as f64) * goss.other_rate).floor() as usize;

        // Small-N degenerate fallback: run full dataset when GOSS cannot form both strata.
        if top_k == 0 || other_k == 0 || top_k.saturating_add(other_k) >= n {
            self.goss_active_this_iter = false;
            self.goss_bag_rows = n;
            self.goss_multipliers.fill(1.0);
            return Ok(());
        }

        let k = self.num_outputs;
        let fact = (1.0 - goss.top_rate) / goss.other_rate;

        match self.config.grad_hess_precision {
            GradHessPrecision::F32 => {
                let grads_slice = self.grads.as_slice();
                if k == 1 {
                    for (row, slot) in self.goss_rank_buf.iter_mut().enumerate() {
                        let mag = f64::from(grads_slice[row].grad).abs();
                        if !mag.is_finite() {
                            return Err(ArborError::InvalidFloat {
                                context: "GbdtWorkspace::apply_goss_to_gradients",
                                index: row,
                                value: mag,
                            });
                        }
                        let desc_bits = !(mag + 0.0).to_bits();
                        *slot = (desc_bits, row as u32);
                    }
                } else {
                    for (row, slot) in self.goss_rank_buf.iter_mut().enumerate() {
                        let mut mag = 0.0_f64;
                        for out_idx in 0..k {
                            mag += f64::from(grads_slice[out_idx * n + row].grad).abs();
                        }
                        if !mag.is_finite() {
                            return Err(ArborError::InvalidFloat {
                                context: "GbdtWorkspace::apply_goss_to_gradients",
                                index: row,
                                value: mag,
                            });
                        }
                        let desc_bits = !(mag + 0.0).to_bits();
                        *slot = (desc_bits, row as u32);
                    }
                }
            }
            GradHessPrecision::F64 => {
                let grads_slice = self.grads_f64.as_slice();
                if k == 1 {
                    for (row, slot) in self.goss_rank_buf.iter_mut().enumerate() {
                        let mag = grads_slice[row].grad.abs();
                        if !mag.is_finite() {
                            return Err(ArborError::InvalidFloat {
                                context: "GbdtWorkspace::apply_goss_to_gradients",
                                index: row,
                                value: mag,
                            });
                        }
                        let desc_bits = !(mag + 0.0).to_bits();
                        *slot = (desc_bits, row as u32);
                    }
                } else {
                    for (row, slot) in self.goss_rank_buf.iter_mut().enumerate() {
                        let mut mag = 0.0_f64;
                        for out_idx in 0..k {
                            mag += grads_slice[out_idx * n + row].grad.abs();
                        }
                        if !mag.is_finite() {
                            return Err(ArborError::InvalidFloat {
                                context: "GbdtWorkspace::apply_goss_to_gradients",
                                index: row,
                                value: mag,
                            });
                        }
                        let desc_bits = !(mag + 0.0).to_bits();
                        *slot = (desc_bits, row as u32);
                    }
                }
            }
        }

        // Strict O(N) total-order selection on `(|g_i| DESC, row_idx ASC)` with zero allocations.
        self.goss_rank_buf.select_nth_unstable(top_k);

        self.goss_state.fill(0);
        self.goss_multipliers.fill(0.0);
        for &(_, row_u32) in &self.goss_rank_buf[..top_k] {
            let r = row_u32 as usize;
            self.goss_state[r] = 1;
            self.goss_multipliers[r] = 1.0;
        }

        // Linear Knuth Algorithm S scan over remaining `N - top_k` rows in ascending `row` order.
        let goss_seed = self.config.determinism.seed
            ^ ((iter_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            ^ 0x474F_5353_5F53_454C;
        let mut rng = SplitMix64::new(goss_seed);
        let rem_pool = n - top_k;
        let mut seen_small = 0usize;
        let mut picked_other = 0usize;

        match self.config.grad_hess_precision {
            GradHessPrecision::F32 => {
                let grads_mut = self.grads.as_mut_slice();
                for row in 0..n {
                    if self.goss_state[row] != 0 {
                        continue;
                    }
                    let remaining_select = other_k - picked_other;
                    let remaining_total = rem_pool - seen_small;
                    seen_small += 1;
                    let take = if remaining_select == 0 {
                        false
                    } else if remaining_select == remaining_total {
                        true
                    } else {
                        splitmix_next_usize_below(&mut rng, remaining_total) < remaining_select
                    };
                    if take {
                        self.goss_state[row] = 2;
                        self.goss_multipliers[row] = fact;
                        for out_idx in 0..k {
                            let gh = &mut grads_mut[out_idx * n + row];
                            let g32 = (f64::from(gh.grad) * fact) as f32;
                            let h32 = (f64::from(gh.hess) * fact) as f32;
                            if !g32.is_finite() {
                                return Err(ArborError::InvalidFloat {
                                    context: "GbdtWorkspace::apply_goss_to_gradients",
                                    index: row,
                                    value: f64::from(g32),
                                });
                            }
                            if !h32.is_finite() {
                                return Err(ArborError::InvalidFloat {
                                    context: "GbdtWorkspace::apply_goss_to_gradients",
                                    index: row,
                                    value: f64::from(h32),
                                });
                            }
                            gh.grad = g32;
                            gh.hess = h32;
                        }
                        picked_other += 1;
                    }
                }
            }
            GradHessPrecision::F64 => {
                let grads_mut = self.grads_f64.as_mut_slice();
                for row in 0..n {
                    if self.goss_state[row] != 0 {
                        continue;
                    }
                    let remaining_select = other_k - picked_other;
                    let remaining_total = rem_pool - seen_small;
                    seen_small += 1;
                    let take = if remaining_select == 0 {
                        false
                    } else if remaining_select == remaining_total {
                        true
                    } else {
                        splitmix_next_usize_below(&mut rng, remaining_total) < remaining_select
                    };
                    if take {
                        self.goss_state[row] = 2;
                        self.goss_multipliers[row] = fact;
                        for out_idx in 0..k {
                            let gh = &mut grads_mut[out_idx * n + row];
                            let g64 = gh.grad * fact;
                            let h64 = gh.hess * fact;
                            if !g64.is_finite() {
                                return Err(ArborError::InvalidFloat {
                                    context: "GbdtWorkspace::apply_goss_to_gradients",
                                    index: row,
                                    value: g64,
                                });
                            }
                            if !h64.is_finite() {
                                return Err(ArborError::InvalidFloat {
                                    context: "GbdtWorkspace::apply_goss_to_gradients",
                                    index: row,
                                    value: h64,
                                });
                            }
                            gh.grad = g64;
                            gh.hess = h64;
                        }
                        picked_other += 1;
                    }
                }
            }
        }

        debug_assert_eq!(picked_other, other_k);
        self.goss_active_this_iter = true;
        self.goss_bag_rows = top_k + other_k;
        Ok(())
    }

    /// Builds boosting tree `(iter_idx, output_idx)` into the pre-allocated `out` buffer and
    /// updates `self.scores` in-place with **zero heap allocations**.
    ///
    /// When `output_idx == 0` (or iteration gradients have not yet been prepared for `iter_idx`),
    /// computes all `K = num_outputs()` gradients (and GOSS selection if active) once before
    /// growing tree `output_idx`; subsequent `output_idx in 1..K` calls within the same
    /// `iter_idx` reuse the prepared class-major gradients with zero redundant softmax passes.
    #[allow(clippy::too_many_arguments)]
    pub fn build_next_tree_into_buffer(
        &mut self,
        iter_idx: usize,
        output_idx: usize,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: &TrainingTargets<'_>,
        pool: &ThreadPool,
        out: &mut CompiledTreeBuffer,
    ) -> Result<()> {
        if self.prepared_grad_iter != Some(iter_idx) {
            self.prepare_iteration_gradients_opt(iter_idx, Some(dataset), None, targets, pool)?;
        }
        self.build_tree_for_output_opt(
            iter_idx, output_idx, None, dataset, mappers, targets, pool, out,
        )
    }

    /// Builds boosting tree `(iter_idx, output_idx)` into `out` for a custom [`Objective`] with
    /// zero workspace allocations.
    #[allow(clippy::too_many_arguments)]
    pub fn build_next_tree_with_objective_into_buffer(
        &mut self,
        iter_idx: usize,
        output_idx: usize,
        objective: &dyn Objective,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: &TrainingTargets<'_>,
        pool: &ThreadPool,
        out: &mut CompiledTreeBuffer,
    ) -> Result<()> {
        if self.prepared_grad_iter != Some(iter_idx) {
            self.prepare_iteration_gradients_opt(
                iter_idx,
                Some(dataset),
                Some(objective),
                targets,
                pool,
            )?;
        }
        self.build_tree_for_output_opt(
            iter_idx,
            output_idx,
            Some(objective),
            dataset,
            mappers,
            targets,
            pool,
            out,
        )
    }

    /// Builds symmetric boosting [`ObliviousTree`] `(iter_idx, output_idx)` into the pre-allocated
    /// `out` buffer and updates `self.scores` in-place with **zero heap allocations**.
    #[allow(clippy::too_many_arguments)]
    pub fn build_next_oblivious_tree_into_buffer(
        &mut self,
        iter_idx: usize,
        output_idx: usize,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: &TrainingTargets<'_>,
        pool: &ThreadPool,
        out: &mut CompiledObliviousTreeBuffer,
    ) -> Result<()> {
        if self.prepared_grad_iter != Some(iter_idx) {
            self.prepare_iteration_gradients_opt(iter_idx, Some(dataset), None, targets, pool)?;
        }
        self.build_oblivious_tree_for_output_opt(
            iter_idx, output_idx, None, dataset, mappers, targets, pool, out,
        )
    }

    /// Builds symmetric boosting [`ObliviousTree`] `(iter_idx, output_idx)` into `out` for an
    /// arbitrary custom [`Objective`] with zero workspace allocations.
    #[allow(clippy::too_many_arguments)]
    pub fn build_next_oblivious_tree_with_objective_into_buffer(
        &mut self,
        iter_idx: usize,
        output_idx: usize,
        objective: &dyn Objective,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: &TrainingTargets<'_>,
        pool: &ThreadPool,
        out: &mut CompiledObliviousTreeBuffer,
    ) -> Result<()> {
        if self.prepared_grad_iter != Some(iter_idx) {
            self.prepare_iteration_gradients_opt(
                iter_idx,
                Some(dataset),
                Some(objective),
                targets,
                pool,
            )?;
        }
        self.build_oblivious_tree_for_output_opt(
            iter_idx,
            output_idx,
            Some(objective),
            dataset,
            mappers,
            targets,
            pool,
            out,
        )
    }

    /// Convenience method compiling symmetric boosting tree `(iter_idx, output_idx)` into a
    /// validated 64-byte aligned [`ObliviousTree`] using a reusable scratch `buffer`.
    #[allow(clippy::too_many_arguments)]
    pub fn build_next_oblivious_tree(
        &mut self,
        iter_idx: usize,
        output_idx: usize,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: &TrainingTargets<'_>,
        pool: &ThreadPool,
        buffer: &mut CompiledObliviousTreeBuffer,
    ) -> Result<ObliviousTree> {
        self.build_next_oblivious_tree_into_buffer(
            iter_idx, output_idx, dataset, mappers, targets, pool, buffer,
        )?;
        buffer.to_oblivious_tree(self.n_features)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_oblivious_tree_for_output_impl(
        &mut self,
        iter_idx: usize,
        output_idx: usize,
        objective: ObjectiveDispatch<'_>,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: &TrainingTargets<'_>,
        pool: &ThreadPool,
        out: &mut CompiledObliviousTreeBuffer,
    ) -> Result<()> {
        match objective {
            ObjectiveDispatch::Builtin(_) => self.build_oblivious_tree_for_output_opt(
                iter_idx, output_idx, None, dataset, mappers, targets, pool, out,
            ),
            ObjectiveDispatch::Custom(c) => self.build_oblivious_tree_for_output_opt(
                iter_idx,
                output_idx,
                Some(c),
                dataset,
                mappers,
                targets,
                pool,
                out,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_tree_for_output_impl(
        &mut self,
        iter_idx: usize,
        output_idx: usize,
        objective: ObjectiveDispatch<'_>,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: &TrainingTargets<'_>,
        pool: &ThreadPool,
        out: &mut CompiledTreeBuffer,
    ) -> Result<()> {
        match objective {
            ObjectiveDispatch::Builtin(_) => self.build_tree_for_output_opt(
                iter_idx, output_idx, None, dataset, mappers, targets, pool, out,
            ),
            ObjectiveDispatch::Custom(c) => self.build_tree_for_output_opt(
                iter_idx,
                output_idx,
                Some(c),
                dataset,
                mappers,
                targets,
                pool,
                out,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_tree_for_output_opt(
        &mut self,
        iter_idx: usize,
        output_idx: usize,
        custom_objective: Option<&dyn Objective>,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: &TrainingTargets<'_>,
        pool: &ThreadPool,
        out: &mut CompiledTreeBuffer,
    ) -> Result<()> {
        if self.is_oblivious {
            return Err(ArborError::InvalidConfig {
                field: "growth.policy",
                reason: "workspace configured for TreeGrowthPolicy::Oblivious; call build_next_oblivious_tree_into_buffer".to_string(),
            });
        }
        let Some(ref _vf_check) = self.vector_flat else {
            // Standard scalar path continues below.
            return self.build_scalar_flat_tree_after_dispatch(
                iter_idx,
                output_idx,
                custom_objective,
                dataset,
                mappers,
                targets,
                pool,
                out,
            );
        };
        self.build_vector_flat_tree_opt(
            iter_idx,
            output_idx,
            custom_objective,
            dataset,
            mappers,
            targets,
            pool,
            out,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build_scalar_flat_tree_after_dispatch(
        &mut self,
        iter_idx: usize,
        output_idx: usize,
        custom_objective: Option<&dyn Objective>,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: &TrainingTargets<'_>,
        pool: &ThreadPool,
        out: &mut CompiledTreeBuffer,
    ) -> Result<()> {
        if custom_objective.is_none()
            && !self.goss_active_this_iter
            && pool.num_threads() >= 2
            && self.parallel_class_batcher.is_some()
        {
            if output_idx > 0 && self.try_consume_parallel_class_cached(iter_idx, output_idx, out) {
                return Ok(());
            }
            if output_idx == 0 {
                return self.build_all_classes_parallel_batch(
                    iter_idx, dataset, mappers, targets, pool, out,
                );
            }
            if let Some(batcher) = self.parallel_class_batcher.as_mut() {
                batcher.cached_iter = None;
            }
        }
        self.build_scalar_flat_tree_after_dispatch_core(
            iter_idx,
            output_idx,
            custom_objective,
            dataset,
            mappers,
            targets,
            pool,
            out,
            true,
        )
    }

    /// Consumes a pre-built tree for `output_idx > 0` produced during `output_idx == 0`'s
    /// single-barrier parallel multi-class round (`0` heap allocations).
    fn try_consume_parallel_class_cached(
        &mut self,
        iter_idx: usize,
        output_idx: usize,
        out: &mut CompiledTreeBuffer,
    ) -> bool {
        let Some(batcher) = self.parallel_class_batcher.as_mut() else {
            return false;
        };
        if batcher.cached_iter != Some(iter_idx) || output_idx >= batcher.slots.len() {
            return false;
        }
        let mut slot = batcher.slots[output_idx]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if !slot.ready {
            return false;
        }
        let ParallelClassTreeBuf::Flat(ref flat_buf) = slot.tree_buf else {
            return false;
        };
        copy_compiled_tree_buffer(flat_buf, out);
        self.quant_nodes.clear();
        self.quant_nodes.extend_from_slice(&slot.worker.quant_nodes);
        self.quant_cat_bitsets.clear();
        self.quant_cat_bitsets
            .extend_from_slice(&slot.worker.quant_cat_bitsets);
        self.last_bag_rows = slot.worker.last_bag_rows;
        slot.ready = false;
        drop(slot);
        if output_idx + 1 == self.num_outputs {
            self.prepared_grad_iter = None;
            batcher.cached_iter = None;
        }
        true
    }

    /// Builds all `K = num_outputs` independent `SeparateTrees` class trees for `iter_idx`
    /// concurrently across `pool` (one `1T` worker per class, ONE barrier per round), updates
    /// feature importances and `self.scores` in strict `0..K` order, and writes class `0` into
    /// `out` (`0`-ULP `1T == NT` identical, zero iteration-loop heap allocations).
    #[allow(clippy::too_many_arguments)]
    fn build_all_classes_parallel_batch(
        &mut self,
        iter_idx: usize,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: &TrainingTargets<'_>,
        pool: &ThreadPool,
        out: &mut CompiledTreeBuffer,
    ) -> Result<()> {
        let k = self.num_outputs;
        let n_rows = self.n_rows;
        let precision = self.config.grad_hess_precision;
        let lr = self.current_tree_shrinkage();
        let batcher = self.parallel_class_batcher.as_mut().unwrap();
        batcher.cached_iter = None;

        let grads_f32_ref = self.grads.as_slice();
        let grads_f64_ref = self.grads_f64.as_slice();
        let slots_ref = batcher.slots.as_slice();
        let next_c = AtomicUsize::new(0);
        let first_err_c = AtomicUsize::new(usize::MAX);
        let first_err: Mutex<Option<ArborError>> = Mutex::new(None);
        let eff_threads = pool.num_threads().min(k);

        pool.broadcast_up_to(eff_threads, |_tid, _| {
            loop {
                let c = next_c.fetch_add(1, Ordering::Relaxed);
                if c >= k {
                    return;
                }
                let mut slot_guard = slots_ref[c].lock().unwrap_or_else(|e| e.into_inner());
                let ParallelClassSlot {
                    worker,
                    pool_worker,
                    tree_buf,
                    ready,
                } = &mut *slot_guard;
                *ready = false;

                let ParallelClassTreeBuf::Flat(flat_buf) = tree_buf else {
                    return;
                };

                let off = c * n_rows;
                match precision {
                    GradHessPrecision::F32 => {
                        worker.grads.as_mut_slice()[off..off + n_rows]
                            .copy_from_slice(&grads_f32_ref[off..off + n_rows]);
                    }
                    GradHessPrecision::F64 => {
                        worker.grads_f64.as_mut_slice()[off..off + n_rows]
                            .copy_from_slice(&grads_f64_ref[off..off + n_rows]);
                    }
                }
                worker.prepared_grad_iter = Some(iter_idx);
                worker.feature_split_counts.fill(0);
                worker.feature_gain_sums.fill(0.0);

                match worker.build_scalar_flat_tree_after_dispatch_core(
                    iter_idx,
                    c,
                    None,
                    dataset,
                    mappers,
                    targets,
                    pool_worker,
                    flat_buf,
                    false,
                ) {
                    Ok(()) => {
                        *ready = true;
                    }
                    Err(err) => {
                        if c < first_err_c.fetch_min(c, Ordering::Relaxed) {
                            *first_err.lock().unwrap_or_else(|e| e.into_inner()) = Some(err);
                        }
                        return;
                    }
                }
            }
        });

        if first_err_c.load(Ordering::Relaxed) != usize::MAX {
            return Err(take_parallel_error(
                first_err,
                "GbdtWorkspace::build_all_classes_parallel_batch",
            ));
        }

        // Accumulate feature importances in strict `0..K` order, and check if all `K` trees
        // are full in-bag with sorted leaf ranges for a fused single-barrier `K`-class score pass.
        let mut all_full_sorted_inbag = n_rows >= PARALLEL_INBAG_SCORE_MIN_ROWS
            && pool.num_threads() > 1
            && n_rows <= u32::MAX as usize
            && k <= MAX_PARALLEL_SLOTS;
        for slot in batcher.slots.iter().take(k) {
            let slot_guard = slot.lock().unwrap_or_else(|e| e.into_inner());
            let w = &slot_guard.worker;
            let ParallelClassTreeBuf::Flat(ref flat_buf) = slot_guard.tree_buf else {
                continue;
            };
            for (node, stat) in flat_buf.nodes.iter().zip(flat_buf.stats.iter()) {
                if !node.is_leaf() {
                    let feat = node.feature as usize;
                    self.feature_split_counts[feat] =
                        self.feature_split_counts[feat].saturating_add(1);
                    self.feature_gain_sums[feat] += stat.split_gain;
                }
            }
            if all_full_sorted_inbag
                && (w.last_bag_rows != n_rows
                    || !w.build_nodes.iter().all(|n| !n.is_leaf() || n.range_sorted))
            {
                all_full_sorted_inbag = false;
            }
        }

        if all_full_sorted_inbag {
            // Fused single-barrier 64B-slab-disjoint update of ALL `K` classes in `self.scores`:
            // touches each cache line of `self.scores` once with 1 barrier and 0 heap allocations.
            let num_chunks = pool
                .num_threads()
                .saturating_mul(2)
                .min(n_rows / 2_048)
                .clamp(2, MAX_PARALLEL_SLOTS);
            let slab_rows_base = n_rows.div_ceil(num_chunks).next_multiple_of(8);
            let mut score_slots: [InBagScoreSlabSlot<'_>; MAX_PARALLEL_SLOTS] =
                [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_PARALLEL_SLOTS];
            let mut rest_scores: &mut [f64] = self.scores.as_mut_slice();
            let mut row_start = 0usize;
            let mut actual_chunks = 0usize;
            while row_start < n_rows && actual_chunks < MAX_PARALLEL_SLOTS {
                let remaining = n_rows - row_start;
                let slab_len = if actual_chunks + 1 == MAX_PARALLEL_SLOTS {
                    remaining
                } else {
                    remaining.min(slab_rows_base)
                };
                let (head, tail) = rest_scores.split_at_mut(slab_len * k);
                *score_slots[actual_chunks]
                    .get_mut()
                    .unwrap_or_else(|e| e.into_inner()) =
                    Some((row_start, row_start + slab_len, head));
                row_start += slab_len;
                rest_scores = tail;
                actual_chunks += 1;
            }
            let mut worker_refs: [Option<&GbdtWorkspace>; MAX_PARALLEL_SLOTS] =
                [None; MAX_PARALLEL_SLOTS];
            for (dst, slot) in worker_refs.iter_mut().zip(batcher.slots.iter_mut()) {
                let inner = slot.get_mut().unwrap_or_else(|e| e.into_inner());
                *dst = Some(&inner.worker);
            }
            let worker_slice = &worker_refs[..k];
            let next_slab = AtomicUsize::new(0);
            let eff_t = pool.num_threads().min(actual_chunks);
            pool.broadcast_up_to(eff_t, |_tid, _| {
                loop {
                    let sid = next_slab.fetch_add(1, Ordering::Relaxed);
                    if sid >= actual_chunks {
                        return;
                    }
                    let Some((r_lo, r_hi, score_slab)) = score_slots[sid]
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .take()
                    else {
                        continue;
                    };
                    let lo_u32 = r_lo as u32;
                    let hi_u32 = r_hi as u32;
                    for (c, w_opt) in worker_slice.iter().enumerate() {
                        let Some(w) = *w_opt else {
                            continue;
                        };
                        for node in &w.build_nodes {
                            if !node.is_leaf() {
                                continue;
                            }
                            let delta = canonicalize_zero(node.unshrunk_weight * lr);
                            if delta == 0.0 {
                                continue;
                            }
                            let leaf_rows = &indices_side(&w.arena.indices, node.buf_tag)
                                [node.range.as_range()];
                            if leaf_rows.is_empty()
                                || leaf_rows[leaf_rows.len() - 1] < lo_u32
                                || leaf_rows[0] >= hi_u32
                            {
                                continue;
                            }
                            let start_idx = leaf_rows.partition_point(|&r| r < lo_u32);
                            for &r_u32 in &leaf_rows[start_idx..] {
                                if r_u32 >= hi_u32 {
                                    break;
                                }
                                let local_r = (r_u32 as usize) - r_lo;
                                score_slab[local_r * k + c] += delta;
                            }
                        }
                    }
                }
            });
        } else {
            for (c, slot) in batcher.slots.iter().enumerate().take(k) {
                let slot_guard = slot.lock().unwrap_or_else(|e| e.into_inner());
                let w = &slot_guard.worker;
                Self::accumulate_current_tree_into_scores(
                    &w.build_nodes,
                    &w.quant_nodes,
                    &w.quant_cat_bitsets,
                    &w.arena.indices,
                    None,
                    self.scores.as_mut_slice(),
                    n_rows,
                    k,
                    c,
                    w.last_bag_rows,
                    lr,
                    dataset,
                    pool,
                )?;
            }
        }

        batcher.cached_iter = Some(iter_idx);
        let mut slot0 = batcher.slots[0].lock().unwrap_or_else(|e| e.into_inner());
        if let ParallelClassTreeBuf::Flat(ref flat_buf) = slot0.tree_buf {
            copy_compiled_tree_buffer(flat_buf, out);
        }
        self.quant_nodes.clear();
        self.quant_nodes
            .extend_from_slice(&slot0.worker.quant_nodes);
        self.quant_cat_bitsets.clear();
        self.quant_cat_bitsets
            .extend_from_slice(&slot0.worker.quant_cat_bitsets);
        self.last_bag_rows = slot0.worker.last_bag_rows;
        slot0.ready = false;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn build_scalar_flat_tree_after_dispatch_core(
        &mut self,
        iter_idx: usize,
        output_idx: usize,
        custom_objective: Option<&dyn Objective>,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: &TrainingTargets<'_>,
        pool: &ThreadPool,
        out: &mut CompiledTreeBuffer,
        update_scores: bool,
    ) -> Result<()> {
        const CTX: &str = "GbdtWorkspace::build_next_tree_into_buffer";
        if dataset.n_rows() != self.dataset_n_rows {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: self.dataset_n_rows,
                actual: dataset.n_rows(),
            });
        }
        if dataset.n_features() != self.n_features {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: self.n_features,
                actual: dataset.n_features(),
            });
        }
        if mappers.len() != self.n_features {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: self.n_features,
                actual: mappers.len(),
            });
        }
        if pool.num_threads() > self.max_threads {
            return Err(ArborError::ShapeMismatch {
                context: "GbdtWorkspace::pool",
                expected: self.max_threads,
                actual: pool.num_threads(),
            });
        }
        if output_idx >= self.num_outputs {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "output_idx {output_idx} out of bounds for num_outputs={}",
                    self.num_outputs
                ),
            });
        }

        // O(n_features + n_groups) zero-allocation schema verification guarding against
        // mismatched `dataset` / `mappers` instances passed after `GbdtWorkspace::try_new`.
        let layout_feats = self.layout.features();
        for (f, (meta, mapper)) in dataset
            .column_metas()
            .iter()
            .zip(mappers.iter())
            .enumerate()
        {
            let fm = layout_feats[f];
            if meta.kind != mapper.feature_kind()
                || meta.num_bins != fm.num_bins
                || meta.is_trivial != fm.is_trivial
                || mapper.num_bins() != meta.num_bins
                || mapper.has_missing() != meta.has_missing
                || mapper.missing_bin() != meta.missing_bin
            {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "dataset/mapper schema at feature {f} does not match workspace layout"
                    ),
                });
            }
        }
        if dataset.execution_groups() != self.execution_groups.as_slice() {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: "dataset execution_groups do not match workspace layout".to_string(),
            });
        }
        if dataset.bundles().len() != self.bundle_workspaces.len() {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: self.bundle_workspaces.len(),
                actual: dataset.bundles().len(),
            });
        }
        for (b_idx, (bundle, bw)) in dataset
            .bundles()
            .iter()
            .zip(self.bundle_workspaces.iter())
            .enumerate()
        {
            if usize::from(bundle.total_bins()) != bw.base_lut.len()
                || bundle.sub_features().len() != bw.active_sub_flags.len()
            {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "dataset bundle {b_idx} shape does not match workspace bundle LUT"
                    ),
                });
            }
        }

        // Select class-major gradient slice `output_idx * n_rows .. (output_idx + 1) * n_rows`.
        self.active_output_idx = output_idx;

        // 2. Deterministic per-tree RNG stream hierarchy (Xoshiro256++ + Knuth Algorithm S).
        let base_rng = Xoshiro256PlusPlus::from_seed(self.config.determinism.seed);
        let stream_id = ((iter_idx as u64) << 16) | (output_idx as u64);
        let tree_rng = base_rng.fork_stream(stream_id);

        let (bag_rows, is_root_contiguous) = if self.goss_active_this_iter {
            self.populate_goss_indices()
        } else {
            self.sample_rows_for_tree(&tree_rng)
        };
        self.last_bag_rows = bag_rows;
        self.sample_features_for_tree(&tree_rng);
        self.prepare_tree_execution_state(dataset);

        // 3. Reset transient per-tree arenas (zero allocations).
        self.slot_mgr.reset();
        self.build_nodes.clear();
        self.expand_queue.clear();
        self.interaction_tracker.reset_tree();

        let (max_leaves_limit, max_depth_limit, is_depth_wise) = match self.config.growth.policy {
            TreeGrowthPolicy::LeafWise {
                num_leaves,
                max_depth,
            } => (
                (num_leaves as usize).min(self.max_tree_leaves),
                max_depth.unwrap_or(u32::MAX),
                false,
            ),
            TreeGrowthPolicy::DepthWise {
                max_depth,
                max_leaves,
            } => (
                max_leaves.map_or(self.max_tree_leaves, |l| {
                    (l as usize).min(self.max_tree_leaves)
                }),
                max_depth,
                true,
            ),
            TreeGrowthPolicy::Oblivious { .. } => {
                return Err(ArborError::InvalidConfig {
                    field: "growth.policy",
                    reason: "TreeGrowthPolicy::Oblivious training is not yet implemented in arborsum-gbdt".to_string(),
                });
            }
        };

        // 4. Initialize root node (id = 0).
        let root_range = NodeRange::new(0, bag_rows);
        let root_count = bag_rows as u32;
        let root_can_split_count =
            root_count >= self.config.growth.min_child_samples.saturating_mul(2);
        let can_grow_tree = max_leaves_limit >= 2
            && max_depth_limit >= 1
            && root_can_split_count
            && !self.tree_features.is_empty();

        self.build_nodes.push(BuildNode::new_leaf(
            root_range,
            0,
            LEAF_NODE_INDEX,
            HistBin::zero(),
            root_count,
            0.0,
            MonotoneBounds::UNCONSTRAINED,
            true,
        ));

        if can_grow_tree {
            let root_slot = self.slot_mgr.acquire(0, None, &mut self.build_nodes);
            let root_total = self.build_leaf_histogram(
                root_slot,
                root_range,
                0,
                is_root_contiguous,
                true,
                dataset,
                pool,
            )?;
            let root_weight = compute_leaf_weight_with_bounds(
                root_total,
                root_count,
                &self.effective_reg,
                None,
                MonotoneBounds::UNCONSTRAINED,
            );
            self.build_nodes[0].sum = root_total;
            self.build_nodes[0].unshrunk_weight = root_weight;
            self.build_nodes[0].hist_slot = Some(root_slot);
            self.build_nodes[0].sub_depth = 0;

            if self.node_can_split(root_count, root_total.sum_hess) {
                if let Some((root_split, is_cat)) =
                    self.find_best_split(0, root_slot, dataset, &tree_rng, pool)?
                {
                    self.expand_queue.push(
                        QueueEntry {
                            build_node_id: 0,
                            depth: 0,
                            split: root_split,
                            is_categorical: is_cat,
                        },
                        is_depth_wise,
                    );
                } else {
                    self.release_node_slot(0);
                }
            } else {
                self.release_node_slot(0);
            }
        } else {
            // Degenerate / constant / stump-only tree: compute exact root total without building histograms.
            let root_total = self.compute_leaf_total_only(root_range, is_root_contiguous, pool)?;
            let root_weight = compute_leaf_weight_with_bounds(
                root_total,
                root_count,
                &self.effective_reg,
                None,
                MonotoneBounds::UNCONSTRAINED,
            );
            self.build_nodes[0].sum = root_total;
            self.build_nodes[0].unshrunk_weight = root_weight;
        }

        // 5. Unified Leaf-Wise / Depth-Wise expansion loop.
        let use_ping_pong = !(self.needs_leaf_renewal
            && (self.effective_reg.path_smooth > 0.0
                || self.monotone_constraints.iter().any(|&s| s != 0)));
        let mut cur_leaves = 1usize;
        while cur_leaves < max_leaves_limit {
            let Some(entry) = self.expand_queue.pop(is_depth_wise) else {
                break;
            };
            let parent_id = entry.build_node_id;
            let split = entry.split;
            let split_is_cat = entry.is_categorical;
            let parent_range = self.build_nodes[parent_id].range;
            let parent_depth = self.build_nodes[parent_id].depth;
            let parent_unshrunk_weight = self.build_nodes[parent_id].unshrunk_weight;
            let parent_bounds = self.build_nodes[parent_id].bounds;
            let parent_slot = self.build_nodes[parent_id].hist_slot;
            let parent_sub_depth = self.build_nodes[parent_id].sub_depth;
            let parent_buf_tag = self.build_nodes[parent_id].buf_tag;
            let parent_sorted = self.build_nodes[parent_id].range_sorted;

            let feat_meta = dataset.column_meta(split.feature)?;
            let decision = if split_is_cat {
                let words = usize::from(self.node_cat_bitset_words[parent_id]);
                let bs_start = parent_id * self.max_cat_words;
                SplitDecision {
                    kind: SplitKind::CategoricalBitset {
                        left_bitset: &self.node_cat_bitsets[bs_start..bs_start + words],
                    },
                    missing_bin: feat_meta.missing_bin,
                    default_left: split.default_left,
                }
            } else {
                SplitDecision {
                    kind: SplitKind::Numerical {
                        threshold: split.threshold_bin,
                    },
                    missing_bin: feat_meta.missing_bin,
                    default_left: split.default_left,
                }
            };

            // Always preserve ascending row-index order within child leaves (`deterministic: true`
            // on `DataPartition::split_feature[_with_side]`) even under
            // `config.determinism.deterministic == false`: ascending leaf indices keep `Sparse` /
            // EFB `Sparse` histograms on `O(nnz)` linear scans instead of `O(leaf_rows * log(nnz))`
            // binary searches, preserve monotonic DRAM access in `gather_ordered_grads`, and enable
            // parallel slab score accumulation.
            let order_preserving_det = arborsum_core::config::DeterminismConfig {
                deterministic: true,
                ..self.config.determinism
            };
            let (left_range, right_range, child_buf_tag) = if use_ping_pong {
                if let Some(tr) = self.train_rows.as_deref() {
                    split_feature_subset_with_side(
                        &mut self.arena.indices,
                        parent_range,
                        parent_buf_tag,
                        dataset,
                        tr,
                        split.feature,
                        decision,
                    )?
                } else {
                    self.partitioner.split_feature_with_side(
                        &mut self.arena.indices,
                        parent_range,
                        parent_buf_tag,
                        dataset,
                        FeatureSplit::new(split.feature, decision),
                        &order_preserving_det,
                        pool,
                    )?
                }
            } else {
                let (lr, rr) = if let Some(tr) = self.train_rows.as_deref() {
                    split_feature_subset(
                        &mut self.arena.indices,
                        parent_range,
                        dataset,
                        tr,
                        split.feature,
                        decision,
                    )?
                } else {
                    self.partitioner.split_feature(
                        &mut self.arena.indices,
                        parent_range,
                        dataset,
                        FeatureSplit::new(split.feature, decision),
                        &order_preserving_det,
                        pool,
                    )?
                };
                (lr, rr, 0u8)
            };

            debug_assert_eq!(left_range.len, split.left_count as usize);
            debug_assert_eq!(right_range.len, split.right_count as usize);

            let child_depth = parent_depth + 1;
            let child_sorted = parent_sorted;

            let left_id = self.build_nodes.len();
            let right_id = left_id + 1;

            // Propagate monotone bounds (`0` for categorical/unconstrained -> parent bounds unchanged)
            // and whole-path single-group interaction constraints.
            let split_mono_sign = if split_is_cat {
                0
            } else {
                self.monotone_sign(split.feature)
            };
            let (left_bounds, right_bounds) = propagate_monotone_bounds(
                parent_bounds,
                split_mono_sign,
                split.left_weight,
                split.right_weight,
            )?;
            self.interaction_tracker.propagate_split(
                parent_id,
                split.feature,
                left_id,
                right_id,
            )?;

            self.build_nodes[parent_id].split_feature = split.feature as u32;
            self.build_nodes[parent_id].split_threshold_bin = split.threshold_bin;
            self.build_nodes[parent_id].split_default_left = split.default_left;
            self.build_nodes[parent_id].split_is_categorical = split_is_cat;
            self.build_nodes[parent_id].split_gain = split.gain;
            self.build_nodes[parent_id].left_child = left_id as u32;
            self.build_nodes[parent_id].right_child = right_id as u32;

            self.build_nodes.push(
                BuildNode::new_leaf(
                    left_range,
                    child_depth,
                    parent_id as u32,
                    split.left_sum,
                    split.left_count,
                    split.left_weight,
                    left_bounds,
                    child_sorted,
                )
                .with_buf_tag(child_buf_tag),
            );
            self.build_nodes.push(
                BuildNode::new_leaf(
                    right_range,
                    child_depth,
                    parent_id as u32,
                    split.right_sum,
                    split.right_count,
                    split.right_weight,
                    right_bounds,
                    child_sorted,
                )
                .with_buf_tag(child_buf_tag),
            );

            cur_leaves += 1;

            if cur_leaves >= max_leaves_limit || child_depth >= max_depth_limit {
                self.release_node_slot(parent_id);
                if cur_leaves >= max_leaves_limit {
                    break;
                }
                continue;
            }

            let left_can_split = self.node_can_split(split.left_count, split.left_sum.sum_hess);
            let right_can_split = self.node_can_split(split.right_count, split.right_sum.sum_hess);

            if !left_can_split && !right_can_split {
                self.release_node_slot(parent_id);
                continue;
            }

            let child_reg = if split_is_cat && self.effective_reg.cat_l2 > 0.0 {
                RegularizationConfig {
                    reg_lambda: self.effective_reg.reg_lambda + self.effective_reg.cat_l2,
                    ..self.effective_reg
                }
            } else {
                self.effective_reg
            };

            let (smaller_id, larger_id, smaller_can_split, larger_can_split) =
                if left_range.len <= right_range.len {
                    (left_id, right_id, left_can_split, right_can_split)
                } else {
                    (right_id, left_id, right_can_split, left_can_split)
                };

            let can_subtract = larger_can_split
                && parent_slot.is_some()
                && parent_sub_depth < self.max_sub_depth
                && self.build_nodes[smaller_id].range.len < self.build_nodes[larger_id].range.len;

            if can_subtract && let Some(s_parent) = parent_slot {
                // Keep `s_parent` pinned while acquiring a slot for the smaller child.
                self.build_nodes[parent_id].hist_slot = None;
                let s_small =
                    self.slot_mgr
                        .acquire(smaller_id, Some(s_parent), &mut self.build_nodes);
                let small_range = self.build_nodes[smaller_id].range;
                let small_buf_tag = self.build_nodes[smaller_id].buf_tag;
                let small_sorted = self.build_nodes[smaller_id].range_sorted;
                let small_total = self.build_leaf_histogram(
                    s_small,
                    small_range,
                    small_buf_tag,
                    false,
                    small_sorted,
                    dataset,
                    pool,
                )?;
                let small_count = self.build_nodes[smaller_id].count;
                let small_bounds = self.build_nodes[smaller_id].bounds;
                self.build_nodes[smaller_id].sum = small_total;
                self.build_nodes[smaller_id].unshrunk_weight = compute_leaf_weight_with_bounds(
                    small_total,
                    small_count,
                    &child_reg,
                    Some(parent_unshrunk_weight),
                    small_bounds,
                );
                self.build_nodes[smaller_id].hist_slot = Some(s_small);
                self.build_nodes[smaller_id].sub_depth = 0;

                // Fused guarded in-place subtraction + dual-child split evaluation in ONE epoch:
                // `s_parent -= s_small`, immediately scanning `smaller_id` and `larger_id` while
                // both feature histograms are hot in L1d.
                let (sub_status, small_split_res, mut large_split_res) = self
                    .subtract_and_find_best_splits(
                        s_parent,
                        s_small,
                        smaller_id,
                        larger_id,
                        smaller_can_split,
                        dataset,
                        &tree_rng,
                        pool,
                    )?;
                self.slot_mgr.transfer(s_parent, larger_id);
                self.build_nodes[larger_id].hist_slot = Some(s_parent);

                if sub_status == SubtractionStatus::NeedsRecompute {
                    let large_range = self.build_nodes[larger_id].range;
                    let large_buf_tag = self.build_nodes[larger_id].buf_tag;
                    let large_sorted = self.build_nodes[larger_id].range_sorted;
                    let large_total = self.build_leaf_histogram(
                        s_parent,
                        large_range,
                        large_buf_tag,
                        false,
                        large_sorted,
                        dataset,
                        pool,
                    )?;
                    let large_count = self.build_nodes[larger_id].count;
                    let large_bounds = self.build_nodes[larger_id].bounds;
                    self.build_nodes[larger_id].sum = large_total;
                    self.build_nodes[larger_id].unshrunk_weight = compute_leaf_weight_with_bounds(
                        large_total,
                        large_count,
                        &child_reg,
                        Some(parent_unshrunk_weight),
                        large_bounds,
                    );
                    self.build_nodes[larger_id].sub_depth = 0;
                    large_split_res =
                        self.find_best_split(larger_id, s_parent, dataset, &tree_rng, pool)?;
                } else {
                    self.build_nodes[larger_id].sub_depth = parent_sub_depth + 1;
                }

                // Release `smaller_id`'s slot immediately if it cannot split further.
                if !smaller_can_split {
                    self.release_node_slot(smaller_id);
                }

                // Push winning splits into `expand_queue` in deterministic `(left_id, right_id)`
                // order so heap insertion is completely independent of child sizes.
                let (left_res, right_res) = if smaller_id == left_id {
                    (small_split_res, large_split_res)
                } else {
                    (large_split_res, small_split_res)
                };
                for (cid, can_split, res) in [
                    (left_id, left_can_split, left_res),
                    (right_id, right_can_split, right_res),
                ] {
                    if can_split {
                        if let Some((cand, is_cat)) = res {
                            self.expand_queue.push(
                                QueueEntry {
                                    build_node_id: cid,
                                    depth: child_depth,
                                    split: cand,
                                    is_categorical: is_cat,
                                },
                                is_depth_wise,
                            );
                        } else {
                            self.release_node_slot(cid);
                        }
                    }
                }
            } else {
                // Direct build without subtraction (either `sub_depth >= max_sub_depth`,
                // evicted parent slot, `!larger_can_split`, or equal child sizes where subtraction
                // saves zero rows).
                self.release_node_slot(parent_id);

                for (cid, can_split) in [(left_id, left_can_split), (right_id, right_can_split)] {
                    if !can_split {
                        continue;
                    }
                    let c_slot = self.slot_mgr.acquire(cid, None, &mut self.build_nodes);
                    let c_range = self.build_nodes[cid].range;
                    let c_buf_tag = self.build_nodes[cid].buf_tag;
                    let c_sorted = self.build_nodes[cid].range_sorted;
                    let c_total = self.build_leaf_histogram(
                        c_slot, c_range, c_buf_tag, false, c_sorted, dataset, pool,
                    )?;
                    let c_count = self.build_nodes[cid].count;
                    let c_bounds = self.build_nodes[cid].bounds;
                    self.build_nodes[cid].sum = c_total;
                    self.build_nodes[cid].unshrunk_weight = compute_leaf_weight_with_bounds(
                        c_total,
                        c_count,
                        &child_reg,
                        Some(parent_unshrunk_weight),
                        c_bounds,
                    );
                    self.build_nodes[cid].hist_slot = Some(c_slot);
                    self.build_nodes[cid].sub_depth = 0;

                    if let Some((cand, is_cat)) =
                        self.find_best_split(cid, c_slot, dataset, &tree_rng, pool)?
                    {
                        self.expand_queue.push(
                            QueueEntry {
                                build_node_id: cid,
                                depth: child_depth,
                                split: cand,
                                is_categorical: is_cat,
                            },
                            is_depth_wise,
                        );
                    } else {
                        self.release_node_slot(cid);
                    }
                }
            }
        }

        // 5b. Exact zero-allocation regularized leaf renewal for non-quadratic objectives (`L1`,
        //     `Quantile`, or custom objectives with `needs_leaf_renewal() == true`), respecting
        //     `monotone_constraints`, `reg_alpha`, `max_delta_step`, `path_smooth`,
        //     and GOSS sample multipliers (Erratum E2).
        if self.needs_leaf_renewal {
            self.renew_terminal_leaves(custom_objective, targets, pool)?;
        }

        // 6. Compile BFS topological `TreeNode`s, `TreeNodeStat`s, `cat_bitsets`, and `quant_nodes`,
        //    and accumulate feature importances deterministically (zero allocations).
        self.compile_bfs_into_buffer(dataset, mappers, out)?;

        // 7. Update training raw scores: in-bag rows via final leaf ranges + OOB rows via `quant_nodes`.
        if update_scores {
            self.update_scores_after_tree(iter_idx, output_idx, bag_rows, dataset, pool)?;
        }

        // Clear prepared iteration marker after completing the final output channel so subsequent
        // iterations (or re-runs of the same `iter_idx`) always recompute fresh gradients.
        if update_scores && output_idx + 1 == self.num_outputs {
            self.prepared_grad_iter = None;
        }

        Ok(())
    }

    /// Renews every terminal leaf's `unshrunk_weight` using pre-allocated `leaf_renewal_scratch`.
    fn renew_terminal_leaves(
        &mut self,
        custom_objective: Option<&dyn Objective>,
        targets: &TrainingTargets<'_>,
        pool: &ThreadPool,
    ) -> Result<()> {
        let objective = match custom_objective {
            Some(c) => ObjectiveDispatch::Custom(c),
            None => ObjectiveDispatch::Builtin(&self.objective),
        };
        let indices_ref = &self.arena.indices;
        let scores = match self.config.boosting {
            BoostingType::Gbdt => self.scores.as_slice(),
            BoostingType::Rf => self.rf_init_scores.as_slice(),
            BoostingType::Dart(_) => {
                if self.dart_has_dropped {
                    self.dart_fit_scores.as_slice()
                } else {
                    self.scores.as_slice()
                }
            }
        };
        let goss_mults = self
            .goss_active_this_iter
            .then_some(self.goss_multipliers.as_slice());
        let reg = &self.effective_reg;
        let n_nodes = self.build_nodes.len();
        let out_idx = self.active_output_idx;
        let num_outputs = self.num_outputs;

        let residual_units = objective.renews_in_residual_units();

        let needs_internal_renewal = residual_units
            && (reg.path_smooth > 0.0
                || self
                    .build_nodes
                    .iter()
                    .any(|n| !n.is_leaf() && self.monotone_sign(n.split_feature as usize) != 0));

        // Fast zero-allocation parallel terminal-leaf renewal (`0`-ULP `1T == NT` parity) when
        // internal nodes do not require sequential parent-first residual quantiles.
        if !needs_internal_renewal && pool.num_threads() > 1 && self.last_bag_rows >= 1_024 {
            if residual_units {
                for b_id in 0..n_nodes {
                    let b_node = self.build_nodes[b_id];
                    if !b_node.is_leaf() {
                        self.build_nodes[b_node.left_child as usize].bounds = b_node.bounds;
                        self.build_nodes[b_node.right_child as usize].bounds = b_node.bounds;
                    }
                }
            }

            type LeafRenewTask<'a> = (usize, Option<f64>, &'a mut [(f64, f64)]);
            let extra_per_leaf = usize::from(reg.reg_alpha > 0.0);
            let scratch_cap = self.leaf_renewal_scratch.len();
            let mut node_cursor = 0usize;

            while node_cursor < n_nodes {
                let mut slots: [CacheLineAligned<Mutex<Option<LeafRenewTask<'_>>>>;
                    MAX_PARALLEL_SLOTS] =
                    [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_PARALLEL_SLOTS];
                let results: [CacheLineAligned<Mutex<Option<Result<f64>>>>; MAX_PARALLEL_SLOTS] =
                    [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_PARALLEL_SLOTS];
                let mut b_ids = [0usize; MAX_PARALLEL_SLOTS];
                let mut leaf_lens = [0usize; MAX_PARALLEL_SLOTS];
                let mut order = [0u8; MAX_PARALLEL_SLOTS];
                let mut wave_count = 0usize;
                let mut used_scratch = 0usize;

                {
                    let mut rest_scratch: &mut [(f64, f64)] =
                        self.leaf_renewal_scratch.as_mut_slice();
                    while node_cursor < n_nodes && wave_count < MAX_PARALLEL_SLOTS {
                        let b_node = self.build_nodes[node_cursor];
                        if !b_node.is_leaf() {
                            node_cursor += 1;
                            continue;
                        }
                        let req = b_node.range.len.saturating_add(extra_per_leaf);
                        if req > scratch_cap {
                            return Err(ArborError::ShapeMismatch {
                                context: "Objective::renew_leaf_value",
                                expected: req,
                                actual: scratch_cap,
                            });
                        }
                        if wave_count > 0 && used_scratch + req > scratch_cap {
                            break;
                        }
                        let (head, tail) = rest_scratch.split_at_mut(req);
                        rest_scratch = tail;
                        used_scratch += req;

                        let parent_weight = if b_node.parent_build_id == LEAF_NODE_INDEX
                            || (residual_units && reg.path_smooth == 0.0)
                        {
                            None
                        } else {
                            Some(self.build_nodes[b_node.parent_build_id as usize].unshrunk_weight)
                        };
                        *slots[wave_count]
                            .get_mut()
                            .unwrap_or_else(|e| e.into_inner()) =
                            Some((node_cursor, parent_weight, head));
                        b_ids[wave_count] = node_cursor;
                        leaf_lens[wave_count] = b_node.range.len;
                        order[wave_count] = wave_count as u8;
                        wave_count += 1;
                        node_cursor += 1;
                    }
                }

                if wave_count == 0 {
                    break;
                }

                if wave_count == 1 {
                    let Some((b_id, parent_weight, leaf_scratch)) =
                        slots[0].get_mut().unwrap_or_else(|e| e.into_inner()).take()
                    else {
                        break;
                    };
                    let b_node = self.build_nodes[b_id];
                    let ctx = LeafRenewalContext {
                        leaf_rows: &indices_side(indices_ref, b_node.buf_tag)
                            [b_node.range.as_range()],
                        scores,
                        targets,
                        goss_multipliers: goss_mults,
                        regularization: reg,
                        parent_weight,
                        min_bound: b_node.bounds.min,
                        max_bound: b_node.bounds.max,
                        output_idx: out_idx,
                        num_outputs,
                    };
                    let renewed =
                        objective.renew_leaf_value(b_node.unshrunk_weight, &ctx, leaf_scratch)?;
                    self.build_nodes[b_id].unshrunk_weight = renewed;
                    continue;
                }

                // LPT descending leaf size order avoids large-leaf stragglers at wave tail.
                order[..wave_count].sort_unstable_by(|&a, &b| {
                    leaf_lens[usize::from(b)]
                        .cmp(&leaf_lens[usize::from(a)])
                        .then_with(|| a.cmp(&b))
                });

                let build_nodes_ref = self.build_nodes.as_slice();
                let order_slice = &order[..wave_count];
                let next_task = AtomicUsize::new(0);
                let eff_threads = pool
                    .num_threads()
                    .min(wave_count)
                    .min((used_scratch / 512).max(2));

                pool.broadcast_up_to(eff_threads, |_tid, _| {
                    loop {
                        let pos = next_task.fetch_add(1, Ordering::Relaxed);
                        if pos >= wave_count {
                            break;
                        }
                        let unit = usize::from(order_slice[pos]);
                        let Some((b_id, parent_weight, leaf_scratch)) =
                            slots[unit].lock().unwrap_or_else(|e| e.into_inner()).take()
                        else {
                            continue;
                        };
                        let b_node = build_nodes_ref[b_id];
                        let ctx = LeafRenewalContext {
                            leaf_rows: &indices_side(indices_ref, b_node.buf_tag)
                                [b_node.range.as_range()],
                            scores,
                            targets,
                            goss_multipliers: goss_mults,
                            regularization: reg,
                            parent_weight,
                            min_bound: b_node.bounds.min,
                            max_bound: b_node.bounds.max,
                            output_idx: out_idx,
                            num_outputs,
                        };
                        let res =
                            objective.renew_leaf_value(b_node.unshrunk_weight, &ctx, leaf_scratch);
                        *results[unit].lock().unwrap_or_else(|e| e.into_inner()) = Some(res);
                    }
                });

                for (unit, &b_id) in b_ids.iter().take(wave_count).enumerate() {
                    let res = results[unit]
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .take()
                        .ok_or_else(|| ArborError::InvalidData {
                            context: "GbdtWorkspace::renew_terminal_leaves",
                            reason: format!("missing parallel renewal result for node {b_id}"),
                        })?;
                    self.build_nodes[b_id].unshrunk_weight = res?;
                }
            }
            return Ok(());
        }

        // Build IDs are parent-first. A node's range still covers all of its
        // descendants after partitioning. Renew internal nodes only where their
        // residual quantile is needed for smoothing or a monotone separator.
        for b_id in 0..n_nodes {
            let b_node = self.build_nodes[b_id];
            let sign = if residual_units && !b_node.is_leaf() {
                self.monotone_sign(b_node.split_feature as usize)
            } else {
                0
            };
            if !b_node.is_leaf() {
                if !residual_units {
                    continue;
                }
                if sign == 0 && reg.path_smooth == 0.0 {
                    self.build_nodes[b_node.left_child as usize].bounds = b_node.bounds;
                    self.build_nodes[b_node.right_child as usize].bounds = b_node.bounds;
                    continue;
                }
            }
            let parent_weight = if b_node.parent_build_id == LEAF_NODE_INDEX
                || (residual_units && reg.path_smooth == 0.0)
            {
                None
            } else {
                Some(self.build_nodes[b_node.parent_build_id as usize].unshrunk_weight)
            };
            let ctx = LeafRenewalContext {
                leaf_rows: &indices_side(indices_ref, b_node.buf_tag)[b_node.range.as_range()],
                scores,
                targets,
                goss_multipliers: goss_mults,
                regularization: reg,
                parent_weight,
                min_bound: b_node.bounds.min,
                max_bound: b_node.bounds.max,
                output_idx: out_idx,
                num_outputs,
            };
            let renewed = objective.renew_leaf_value(
                b_node.unshrunk_weight,
                &ctx,
                &mut self.leaf_renewal_scratch,
            )?;
            self.build_nodes[b_id].unshrunk_weight = renewed;
            if !b_node.is_leaf() {
                // Separate the two subtrees at the parent residual quantile,
                // preserving the inherited bounds for every descendant.
                let (left, right) = b_node.bounds.propagate(sign, renewed, renewed)?;
                self.build_nodes[b_node.left_child as usize].bounds = left;
                self.build_nodes[b_node.right_child as usize].bounds = right;
            }
        }
        Ok(())
    }

    /// Convenience method compiling boosting tree `(iter_idx, output_idx)` into a validated
    /// 64-byte aligned [`FlatTree`] using a reusable scratch `buffer`.
    #[allow(clippy::too_many_arguments)]
    pub fn build_next_tree(
        &mut self,
        iter_idx: usize,
        output_idx: usize,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: &TrainingTargets<'_>,
        pool: &ThreadPool,
        buffer: &mut CompiledTreeBuffer,
    ) -> Result<FlatTree> {
        self.build_next_tree_into_buffer(
            iter_idx, output_idx, dataset, mappers, targets, pool, buffer,
        )?;
        buffer.to_flat_tree(self.n_features)
    }

    #[inline]
    fn monotone_sign(&self, feature: usize) -> i8 {
        self.monotone_constraints.get(feature).copied().unwrap_or(0)
    }

    #[inline]
    fn node_can_split(&self, count: u32, sum_hess: f64) -> bool {
        count >= self.config.growth.min_child_samples.saturating_mul(2)
            && sum_hess.is_finite()
            && sum_hess > 0.0
            && sum_hess >= 2.0 * self.config.growth.min_child_weight
    }

    #[inline]
    fn release_node_slot(&mut self, node_id: usize) {
        if let Some(slot) = self.build_nodes[node_id].hist_slot.take() {
            self.slot_mgr.release(slot);
        }
    }

    /// Populates `active[0..bag_rows]` (sorted ascending) and `active[bag_rows..n_rows]` (sorted
    /// ascending OOB) from the current iteration's precomputed `goss_state` with zero allocations.
    fn populate_goss_indices(&mut self) -> (usize, bool) {
        let n_rows = self.n_rows;
        let bag_rows = self.goss_bag_rows;
        let (active, scratch) = self.arena.indices.both_mut();
        let mut sel_pos = 0usize;
        let mut oob_pos = 0usize;
        for (row, &st) in self.goss_state.iter().enumerate() {
            if st != 0 {
                active[sel_pos] = row as u32;
                sel_pos += 1;
            } else {
                scratch[oob_pos] = row as u32;
                oob_pos += 1;
            }
        }
        debug_assert_eq!(sel_pos, bag_rows);
        debug_assert_eq!(sel_pos + oob_pos, n_rows);
        active[bag_rows..n_rows].copy_from_slice(&scratch[..oob_pos]);
        (bag_rows, false)
    }

    /// Selects `bag_rows` in strictly ascending order via Knuth Algorithm S (`active[0..bag_rows]`)
    /// and places unselected OOB rows in strictly ascending order in `active[bag_rows..n_rows]`.
    fn sample_rows_for_tree(&mut self, tree_rng: &Xoshiro256PlusPlus) -> (usize, bool) {
        let n_rows = self.n_rows;
        if self.config.subsample >= 1.0 {
            self.arena.indices.reset_identity();
            return (n_rows, true);
        }
        let bag_rows = ((n_rows as f64 * self.config.subsample).round() as usize).clamp(1, n_rows);
        if bag_rows == n_rows {
            self.arena.indices.reset_identity();
            return (n_rows, true);
        }

        let mut row_rng = tree_rng.fork_stream(1);
        let (active, scratch) = self.arena.indices.both_mut();
        let mut sel_pos = 0usize;
        let mut oob_pos = 0usize;
        for row in 0..n_rows {
            let remaining_select = bag_rows - sel_pos;
            let remaining_total = n_rows - row;
            let take = if remaining_select == 0 {
                false
            } else if remaining_select == remaining_total {
                true
            } else {
                row_rng.next_usize_below(remaining_total) < remaining_select
            };
            if take {
                active[sel_pos] = row as u32;
                sel_pos += 1;
            } else {
                scratch[oob_pos] = row as u32;
                oob_pos += 1;
            }
        }
        debug_assert_eq!(sel_pos, bag_rows);
        debug_assert_eq!(sel_pos + oob_pos, n_rows);
        active[bag_rows..n_rows].copy_from_slice(&scratch[..oob_pos]);
        (bag_rows, false)
    }

    /// Selects `tree_features` in strictly ascending order from `valid_features` via Knuth Algorithm S.
    fn sample_features_for_tree(&mut self, tree_rng: &Xoshiro256PlusPlus) {
        self.tree_features.clear();
        let n_valid = self.valid_features.len();
        if n_valid == 0 {
            return;
        }
        if self.config.colsample_bytree >= 1.0 {
            self.tree_features.extend_from_slice(&self.valid_features);
            return;
        }
        let k_tree =
            ((n_valid as f64 * self.config.colsample_bytree).round() as usize).clamp(1, n_valid);
        if k_tree == n_valid {
            self.tree_features.extend_from_slice(&self.valid_features);
            return;
        }

        let mut col_rng = tree_rng.fork_stream(2);
        let mut selected = 0usize;
        for (idx, &feat) in self.valid_features.iter().enumerate() {
            let remaining_select = k_tree - selected;
            let remaining_total = n_valid - idx;
            let take = if remaining_select == 0 {
                false
            } else if remaining_select == remaining_total {
                true
            } else {
                col_rng.next_usize_below(remaining_total) < remaining_select
            };
            if take {
                self.tree_features.push(feat);
                selected += 1;
                if selected == k_tree {
                    break;
                }
            }
        }
    }

    /// Updates pre-allocated per-tree slot-ordered feature lists, active execution groups,
    /// per-bundle LUT masks, and 16-bin `RowMajorMultiValBin` chunk bitmasks with zero allocations.
    fn prepare_tree_execution_state(&mut self, dataset: &QuantizedDataset) {
        self.feature_active_flag.fill(false);
        let layout_feats = self.layout.features();
        let col_metas = dataset.column_metas();
        let base_num_fast = self.effective_reg.reg_alpha == 0.0
            && self.effective_reg.max_delta_step.is_none()
            && self.effective_reg.path_smooth == 0.0;
        let base_num_step_fast = self.effective_reg.reg_alpha == 0.0
            && self.effective_reg.max_delta_step.is_some()
            && self.effective_reg.path_smooth == 0.0;
        let mut total_active_bins = 0usize;
        let mut split_scan_work_one = 0usize;
        for &f in &self.tree_features {
            self.feature_active_flag[f] = true;
            let nb = usize::from(layout_feats[f].num_bins);
            total_active_bins += nb;
            let meta = &col_metas[f];
            let mono_sign = self.monotone_constraints.get(f).copied().unwrap_or(0);
            let feat_scan_w = match meta.kind {
                FeatureKind::Numerical => {
                    if base_num_fast && !meta.has_missing && mono_sign == 0 {
                        nb.saturating_mul(2)
                    } else if base_num_step_fast && !meta.has_missing && mono_sign == 0 {
                        nb.saturating_mul(5)
                    } else {
                        nb.saturating_mul(28)
                    }
                }
                FeatureKind::Categorical { .. } => nb.saturating_mul(48).saturating_add(256),
            };
            split_scan_work_one = split_scan_work_one.saturating_add(feat_scan_w);
        }
        self.total_active_bins = total_active_bins;
        self.tree_split_scan_work_one = split_scan_work_one;
        self.all_features_active = self.tree_features.len() == self.valid_features.len();

        self.tree_features_slot_ordered.clear();
        if self.all_features_active {
            self.tree_features_slot_ordered
                .extend_from_slice(&self.valid_features_slot_ordered);
        } else {
            for &f in &self.valid_features_slot_ordered {
                if self.feature_active_flag[f] {
                    self.tree_features_slot_ordered.push(f);
                }
            }
        }

        self.active_exec_groups.clear();
        let bundles = dataset.bundles();
        let columns = dataset.columns();
        let mut max_dense_bins = 0usize;
        for (g_idx, &group) in self.execution_groups.iter().enumerate() {
            match group {
                ExecutionGroup::Single { feature } => {
                    let f = feature as usize;
                    if self.feature_active_flag[f] {
                        self.active_exec_groups.push(g_idx as u32);
                        if matches!(
                            columns[f],
                            FeatureColumn::DenseU4 { .. }
                                | FeatureColumn::DenseU8 { .. }
                                | FeatureColumn::DenseU16 { .. }
                        ) {
                            let nb = usize::from(layout_feats[f].num_bins).min(384);
                            if nb > max_dense_bins {
                                max_dense_bins = nb;
                            }
                        }
                    }
                }
                ExecutionGroup::Bundle { bundle_id } => {
                    let b_idx = bundle_id as usize;
                    let bundle = &bundles[b_idx];
                    let bw = &mut self.bundle_workspaces[b_idx];
                    if self.all_features_active {
                        bw.all_subs_active = true;
                        bw.active_sub_flags.fill(true);
                        self.active_exec_groups.push(g_idx as u32);
                    } else {
                        let mut any_active = false;
                        let mut all_active = true;
                        for (sub_idx, sub) in bundle.sub_features().iter().enumerate() {
                            let act = self.feature_active_flag[sub.feature as usize];
                            bw.active_sub_flags[sub_idx] = act;
                            any_active |= act;
                            all_active &= act;
                        }
                        bw.all_subs_active = all_active;
                        if any_active {
                            self.active_exec_groups.push(g_idx as u32);
                            if !all_active {
                                bw.masked_lut
                                    .as_mut_slice()
                                    .copy_from_slice(bw.base_lut.as_slice());
                                let masked = bw.masked_lut.as_mut_slice();
                                for (sub_idx, sub) in bundle.sub_features().iter().enumerate() {
                                    if !bw.active_sub_flags[sub_idx] {
                                        let start = usize::from(sub.bin_offset);
                                        let end = start + usize::from(sub.span());
                                        masked[start..end].fill(INACTIVE_BUNDLE_BIN_SLOT);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        self.max_active_dense_bins = max_dense_bins;

        if !self.all_features_active && self.row_major_bin.is_some() {
            self.active_chunk_mask.fill(0);
            for &f in &self.tree_features_slot_ordered {
                let fm = layout_feats[f];
                let start_chunk = fm.slot_offset / 16;
                let end_chunk = (fm.slot_offset + fm.padded_bins) / 16;
                for chunk in start_chunk..end_chunk {
                    self.active_chunk_mask[chunk >> 6] |= 1u64 << (chunk & 63);
                }
            }
        }
    }

    /// Selects `node_features` in strictly ascending order from `tree_features` via Knuth Algorithm S.
    fn sample_features_for_node(&mut self, build_node_id: usize, tree_rng: &Xoshiro256PlusPlus) {
        self.node_features.clear();
        let n_tree = self.tree_features.len();
        if n_tree == 0 {
            return;
        }
        if self.config.colsample_bynode >= 1.0 {
            self.node_features.extend_from_slice(&self.tree_features);
            return;
        }
        let k_node =
            ((n_tree as f64 * self.config.colsample_bynode).round() as usize).clamp(1, n_tree);
        if k_node == n_tree {
            self.node_features.extend_from_slice(&self.tree_features);
            return;
        }

        let mut node_rng = tree_rng.fork_stream(0x1000_u64.wrapping_add(build_node_id as u64));
        let mut selected = 0usize;
        for (idx, &feat) in self.tree_features.iter().enumerate() {
            let remaining_select = k_node - selected;
            let remaining_total = n_tree - idx;
            let take = if remaining_select == 0 {
                false
            } else if remaining_select == remaining_total {
                true
            } else {
                node_rng.next_usize_below(remaining_total) < remaining_select
            };
            if take {
                self.node_features.push(feat);
                selected += 1;
                if selected == k_node {
                    break;
                }
            }
        }
    }

    /// Computes exact fixed-block totals into `self.block_totals[..num_blocks]` and returns their
    /// sequential left-associative sum (`1T == NT` bit-identical, zero heap allocations).
    fn compute_fixed_block_totals_generic<G: GradSample>(
        block_totals: &mut [HistBin],
        leaf_grads: &[G],
        block_size: usize,
        pool: &ThreadPool,
    ) -> (HistBin, usize) {
        let n = leaf_grads.len();
        let num_blocks = n.div_ceil(block_size);
        let totals = &mut block_totals[..num_blocks];

        let num_chunks =
            if num_blocks <= 1 || n < PARALLEL_TOTAL_MIN_ROWS || pool.num_threads() <= 1 {
                1
            } else {
                pool.num_threads()
                    .saturating_mul(4)
                    .min(num_blocks)
                    .min(MAX_PARALLEL_SLOTS)
            };

        if num_chunks <= 1 {
            for (b, slot) in totals.iter_mut().enumerate() {
                let start = b * block_size;
                let end = (start + block_size).min(n);
                let mut acc = HistBin::zero();
                for &gh in &leaf_grads[start..end] {
                    gh.accumulate_into(&mut acc);
                }
                *slot = acc;
            }
        } else {
            let mut slots: [BlockTotalSlot<'_>; MAX_PARALLEL_SLOTS] =
                [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_PARALLEL_SLOTS];
            let base = num_blocks / num_chunks;
            let rem = num_blocks % num_chunks;
            let mut rest: &mut [HistBin] = totals;
            let mut b_off = 0usize;
            for (cid, slot) in slots.iter_mut().take(num_chunks).enumerate() {
                let len = base + usize::from(cid < rem);
                let (head, tail) = rest.split_at_mut(len);
                *slot.get_mut().unwrap_or_else(|e| e.into_inner()) = Some((b_off, head));
                b_off += len;
                rest = tail;
            }

            let next_chunk = AtomicUsize::new(0);
            let eff_threads = pool
                .num_threads()
                .min(num_chunks)
                .min((n / (PARALLEL_TOTAL_MIN_ROWS / 2).max(1)).max(2));
            pool.broadcast_up_to(eff_threads, |tid, _| {
                if tid >= num_chunks {
                    return;
                }
                loop {
                    let cid = next_chunk.fetch_add(1, Ordering::Relaxed);
                    if cid >= num_chunks {
                        break;
                    }
                    if let Some((b_start, dst)) =
                        slots[cid].lock().unwrap_or_else(|e| e.into_inner()).take()
                    {
                        for (local_b, slot_val) in dst.iter_mut().enumerate() {
                            let b = b_start + local_b;
                            let start = b * block_size;
                            let end = (start + block_size).min(n);
                            let mut acc = HistBin::zero();
                            for &gh in &leaf_grads[start..end] {
                                gh.accumulate_into(&mut acc);
                            }
                            *slot_val = acc;
                        }
                    }
                }
            });
        }

        let mut leaf_total = HistBin::zero();
        for &bt in totals.iter() {
            leaf_total.add_assign(bt);
        }
        (leaf_total, num_blocks)
    }

    /// Returns the physical-core-aware `ColWise` histogram thread cap:
    /// - Under `deterministic == true`, caps `ColWise` histogram workers to `physical_cores`
    ///   whenever `4 * max_active_dense_bins * 20` exceeds `effective_l1d_per_thread(nt) - 2 KiB`
    ///   (eliminating SMT L1d thrash while keeping `FourBuf` fixed-geometry `0`-ULP `1T == NT`).
    /// - Under `deterministic == false`, retains all `pool.num_threads()` workers (and uses
    ///   `TwoBuf` / `OneBuf` per-column sizing inside `select_dense_accum_bufs`).
    #[inline]
    fn col_wise_hist_thread_cap(&self, pool: &ThreadPool) -> usize {
        let nt = pool.num_threads();
        if self.config.determinism.deterministic
            && nt > self.topology.physical_cores()
            && self.max_active_dense_bins > 0
            && 4usize
                .saturating_mul(self.max_active_dense_bins)
                .saturating_mul(20)
                > self
                    .topology
                    .effective_l1d_per_thread(nt)
                    .saturating_sub(2_048)
        {
            nt.min(self.topology.physical_cores()).max(1)
        } else {
            nt
        }
    }

    /// Computes exact root total when the tree cannot grow past a 1-leaf stump.
    fn compute_leaf_total_only(
        &mut self,
        range: NodeRange,
        is_contiguous: bool,
        pool: &ThreadPool,
    ) -> Result<HistBin> {
        let grad_off = self.active_output_idx * self.n_rows;
        let block_size = self.config.determinism.deterministic_row_block_size;
        match self.config.grad_hess_precision {
            GradHessPrecision::F32 => {
                let grads_all = &self.grads.as_slice()[grad_off..grad_off + self.n_rows];
                if !is_contiguous {
                    let (_, total) = gather_ordered_grads_and_block_totals(
                        &mut self.arena.ordered_grads,
                        grads_all,
                        &self.arena.indices.active()[range.as_range()],
                        block_size,
                        &mut self.block_totals,
                        pool,
                    )?;
                    return Ok(total);
                }
                let leaf_grads = &grads_all[range.as_range()];
                let (total, _) = Self::compute_fixed_block_totals_generic(
                    &mut self.block_totals,
                    leaf_grads,
                    block_size,
                    pool,
                );
                Ok(total)
            }
            GradHessPrecision::F64 => {
                let grads_all = &self.grads_f64.as_slice()[grad_off..grad_off + self.n_rows];
                if !is_contiguous {
                    let (_, total) = gather_ordered_grads_and_block_totals_f64(
                        &mut self.arena.ordered_grads_f64,
                        grads_all,
                        &self.arena.indices.active()[range.as_range()],
                        block_size,
                        &mut self.block_totals,
                        pool,
                    )?;
                    return Ok(total);
                }
                let leaf_grads = &grads_all[range.as_range()];
                let (total, _) = Self::compute_fixed_block_totals_generic(
                    &mut self.block_totals,
                    leaf_grads,
                    block_size,
                    pool,
                );
                Ok(total)
            }
        }
    }

    /// Builds a leaf's histograms across all active `tree_features` into `slot`, returning the
    /// leaf's exact `(sum_grad, sum_hess)` total.
    #[allow(clippy::too_many_arguments)]
    fn build_leaf_histogram(
        &mut self,
        slot: usize,
        range: NodeRange,
        buf_tag: u8,
        is_contiguous: bool,
        range_sorted: bool,
        dataset: &QuantizedDataset,
        pool: &ThreadPool,
    ) -> Result<HistBin> {
        let leaf_rows = range.len;
        let grad_off = self.active_output_idx * self.n_rows;
        let has_subset = self.train_rows.is_some();
        let b_row = self.config.determinism.deterministic_row_block_size;
        let use_row_wise = self.should_use_row_wise(leaf_rows, pool.num_threads());
        let skip_block_totals = use_row_wise
            && !self.config.determinism.deterministic
            && pool.num_threads() > 1
            && leaf_rows > b_row;

        let mut precomputed_totals: Option<(HistBin, usize)> = None;
        match self.config.grad_hess_precision {
            GradHessPrecision::F32 => {
                if !is_contiguous {
                    let grads_all = &self.grads.as_slice()[grad_off..grad_off + self.n_rows];
                    let leaf_local_indices =
                        &indices_side(&self.arena.indices, buf_tag)[range.as_range()];
                    if skip_block_totals {
                        let _ = gather_ordered_grads(
                            &mut self.arena.ordered_grads,
                            grads_all,
                            leaf_local_indices,
                            pool,
                        )?;
                    } else {
                        let (num_blocks, total) = gather_ordered_grads_and_block_totals(
                            &mut self.arena.ordered_grads,
                            grads_all,
                            leaf_local_indices,
                            b_row,
                            &mut self.block_totals,
                            pool,
                        )?;
                        precomputed_totals = Some((total, num_blocks));
                    }
                } else if has_subset {
                    let grads_all = &self.grads.as_slice()[grad_off..grad_off + self.n_rows];
                    self.arena.ordered_grads.as_mut_slice()[..leaf_rows]
                        .copy_from_slice(&grads_all[range.as_range()]);
                }
            }
            GradHessPrecision::F64 => {
                if !is_contiguous {
                    let grads_all = &self.grads_f64.as_slice()[grad_off..grad_off + self.n_rows];
                    let leaf_local_indices =
                        &indices_side(&self.arena.indices, buf_tag)[range.as_range()];
                    if skip_block_totals {
                        let _ = gather_ordered_grads_f64(
                            &mut self.arena.ordered_grads_f64,
                            grads_all,
                            leaf_local_indices,
                            pool,
                        )?;
                    } else {
                        let (num_blocks, total) = gather_ordered_grads_and_block_totals_f64(
                            &mut self.arena.ordered_grads_f64,
                            grads_all,
                            leaf_local_indices,
                            b_row,
                            &mut self.block_totals,
                            pool,
                        )?;
                        precomputed_totals = Some((total, num_blocks));
                    }
                } else if has_subset {
                    let grads_all = &self.grads_f64.as_slice()[grad_off..grad_off + self.n_rows];
                    self.arena.ordered_grads_f64.as_mut_slice()[..leaf_rows]
                        .copy_from_slice(&grads_all[range.as_range()]);
                }
            }
        }
        if let Some(tr) = self.train_rows.as_deref() {
            if is_contiguous {
                self.subset_ds_indices[..leaf_rows].copy_from_slice(&tr[range.as_range()]);
            } else {
                let active = &indices_side(&self.arena.indices, buf_tag)[range.as_range()];
                for (dst, &local) in self.subset_ds_indices[..leaf_rows]
                    .iter_mut()
                    .zip(active.iter())
                {
                    *dst = tr[local as usize];
                }
            }
        }

        if self.config.determinism.deterministic {
            self.build_leaf_histogram_deterministic(
                slot,
                range,
                buf_tag,
                is_contiguous,
                use_row_wise,
                precomputed_totals,
                dataset,
                pool,
            )
        } else {
            self.build_leaf_histogram_fast(
                slot,
                range,
                buf_tag,
                is_contiguous,
                range_sorted,
                use_row_wise,
                precomputed_totals,
                dataset,
                pool,
            )
        }
    }

    /// Deterministic leaf histogram builder guaranteeing `0`-ULP bit-for-bit `1T == NT` identity
    /// within each parallel mode (`ForceColWise`, `ForceRowWise`, `Auto`) and `0`-ULP
    /// `Unbundled == Lossless EFB` identity within mode.
    #[allow(clippy::too_many_arguments)]
    fn build_leaf_histogram_deterministic(
        &mut self,
        slot: usize,
        range: NodeRange,
        buf_tag: u8,
        is_contiguous: bool,
        use_row_wise: bool,
        precomputed_totals: Option<(HistBin, usize)>,
        dataset: &QuantizedDataset,
        pool: &ThreadPool,
    ) -> Result<HistBin> {
        let leaf_rows = range.len;
        let b_row = self.config.determinism.deterministic_row_block_size;
        let grad_off = self.active_output_idx * self.n_rows;

        let (leaf_total, num_blocks) = if let Some(pair) = precomputed_totals {
            pair
        } else {
            match self.config.grad_hess_precision {
                GradHessPrecision::F32 => {
                    let grads_all = &self.grads.as_slice()[grad_off..grad_off + self.n_rows];
                    let leaf_grads = if is_contiguous {
                        &grads_all[range.as_range()]
                    } else {
                        &self.arena.ordered_grads.as_slice()[..leaf_rows]
                    };
                    Self::compute_fixed_block_totals_generic(
                        &mut self.block_totals,
                        leaf_grads,
                        b_row,
                        pool,
                    )
                }
                GradHessPrecision::F64 => {
                    let grads_all = &self.grads_f64.as_slice()[grad_off..grad_off + self.n_rows];
                    let leaf_grads = if is_contiguous {
                        &grads_all[range.as_range()]
                    } else {
                        &self.arena.ordered_grads_f64.as_slice()[..leaf_rows]
                    };
                    Self::compute_fixed_block_totals_generic(
                        &mut self.block_totals,
                        leaf_grads,
                        b_row,
                        pool,
                    )
                }
            }
        };

        if self.active_exec_groups.is_empty() {
            return Ok(leaf_total);
        }

        // Pure `ColWise` (`ForceColWise` or `Auto` outside the narrow high-row `RowWise` family)
        // runs native single-pass 4-buffer AVX2 accumulation per unbundled feature (`single_det_1buf = false`)
        // and single-pass 1-buffer ascending accumulation per EFB bundle (`bundle_det_1buf = true`),
        // guaranteeing `0`-ULP `1T == NT` and `Unbundled == Lossless EFB` with zero multi-block merges.
        let col_wise_4buf_det = matches!(self.config.parallelism.mode, ParallelMode::ForceColWise)
            || (matches!(self.config.parallelism.mode, ParallelMode::Auto)
                && !self.auto_row_wise_family);
        if col_wise_4buf_det {
            let bytes_per_slot_raw = self
                .layout
                .total_padded_bins()
                .saturating_mul(core::mem::size_of::<HistBin>() + core::mem::size_of::<u32>());
            let hist_thread_cap = self.col_wise_hist_thread_cap(pool);
            // Strictly thread-count- and bundle-count-independent predicate: `leaf_rows`,
            // `num_blocks`, `bytes_per_slot_raw`, `tree_features.len()`, and `HistSlotManager`
            // capacity depend solely on logical-feature bin layout and leaf geometry, guaranteeing
            // bit-for-bit `0`-ULP `1T == NT` and `Unbundled == Lossless EFB` invariance.
            if leaf_rows >= COL_FOUR_STRIPE_MIN_ROWS
                && num_blocks >= 4
                && bytes_per_slot_raw <= COL_FOUR_STRIPE_MAX_SLOT_BYTES
                && !self.col_stripe2_bins.is_empty()
                && let Some(tmp_slot) = self.slot_mgr.try_acquire_temp()
            {
                let k1 = num_blocks / 4;
                let k2 = num_blocks / 2;
                let k3 = (num_blocks * 3) / 4;
                let mids = [k1 * b_row, k2 * b_row, k3 * b_row];
                let mut totals = [HistBin::zero(); 4];
                for &bt in &self.block_totals[..k1] {
                    totals[0].add_assign(bt);
                }
                for &bt in &self.block_totals[k1..k2] {
                    totals[1].add_assign(bt);
                }
                for &bt in &self.block_totals[k2..k3] {
                    totals[2].add_assign(bt);
                }
                for &bt in &self.block_totals[k3..num_blocks] {
                    totals[3].add_assign(bt);
                }
                let res = self.build_four_stripe_col_wise(
                    slot,
                    tmp_slot,
                    range,
                    buf_tag,
                    mids,
                    is_contiguous,
                    true,
                    totals,
                    false,
                    true,
                    hist_thread_cap,
                    dataset,
                    pool,
                );
                self.slot_mgr.release(tmp_slot);
                res?;
                return Ok(leaf_total);
            }

            let is_narrow = self.tree_features.len() <= COL_TWO_STRIPE_NARROW_MAX_FEATS;
            let two_stripe_min_rows = if is_narrow {
                COL_TWO_STRIPE_NARROW_MIN_ROWS
            } else {
                COL_TWO_STRIPE_MIN_ROWS
            };
            let two_stripe_min_blocks = if is_narrow { 4 } else { 2 };
            if leaf_rows >= two_stripe_min_rows
                && num_blocks >= two_stripe_min_blocks
                && bytes_per_slot_raw <= COL_TWO_STRIPE_MAX_SLOT_BYTES
                && let Some(tmp_slot) = self.slot_mgr.try_acquire_temp()
            {
                let k_mid = num_blocks / 2;
                let mid = k_mid * b_row;
                let mut total_0 = HistBin::zero();
                for &bt in &self.block_totals[..k_mid] {
                    total_0.add_assign(bt);
                }
                let mut total_1 = HistBin::zero();
                for &bt in &self.block_totals[k_mid..num_blocks] {
                    total_1.add_assign(bt);
                }
                let res = self.build_two_stripe_col_wise(
                    slot,
                    tmp_slot,
                    range,
                    buf_tag,
                    mid,
                    is_contiguous,
                    true,
                    total_0,
                    total_1,
                    false,
                    true,
                    hist_thread_cap,
                    dataset,
                    pool,
                );
                self.slot_mgr.release(tmp_slot);
                res?;
                return Ok(leaf_total);
            }

            // L2 Row-Tiled Multi-Column ColWise for large wide leaves (`leaf_rows > b_tile`),
            // keeping `(tile_grads, tile_indices)` (`192 KiB`) hot in L2 across `~16` columns/unit.
            let b_tile = DET_COL_ROW_TILE.max(b_row).next_multiple_of(b_row);
            if leaf_rows > b_tile && self.tree_features.len() >= 8 {
                self.build_row_tiled_col_wise(
                    slot,
                    range,
                    buf_tag,
                    is_contiguous,
                    true,
                    leaf_total,
                    b_tile,
                    false,
                    true,
                    hist_thread_cap,
                    dataset,
                    pool,
                )?;
                return Ok(leaf_total);
            }

            self.build_single_pass_col_wise(
                slot,
                range,
                buf_tag,
                is_contiguous,
                true,
                leaf_total,
                false,
                true,
                true,
                hist_thread_cap,
                dataset,
                pool,
            )?;
            return Ok(leaf_total);
        }

        // `ForceRowWise` or narrow high-row `Auto` (`auto_row_wise_family == true`):
        // Single-block leaves (`leaf_rows <= b_row`) build directly into `slot` in both ColWise
        // (1-buffer deterministic block kernels) and RowWise (`RowMajorMultiValBin`) with zero
        // intermediate merges and `0`-ULP bit identity across per-leaf switching.
        if num_blocks == 1 {
            if use_row_wise {
                self.build_single_pass_row_wise(slot, range, buf_tag, is_contiguous, leaf_total)?;
            } else {
                self.build_single_pass_col_wise(
                    slot,
                    range,
                    buf_tag,
                    is_contiguous,
                    true,
                    leaf_total,
                    true,
                    true,
                    true,
                    pool.num_threads(),
                    dataset,
                    pool,
                )?;
            }
            return Ok(leaf_total);
        }

        if !use_row_wise {
            self.build_det_multi_block_col_wise(
                slot,
                range,
                buf_tag,
                is_contiguous,
                num_blocks,
                b_row,
                dataset,
                pool,
            )?;
        } else {
            self.build_det_multi_block_row_wise(
                slot,
                range,
                buf_tag,
                is_contiguous,
                num_blocks,
                b_row,
                pool,
            )?;
        }

        Ok(leaf_total)
    }

    /// Non-deterministic fast leaf histogram builder (still deterministic for same thread count).
    #[allow(clippy::too_many_arguments)]
    fn build_leaf_histogram_fast(
        &mut self,
        slot: usize,
        range: NodeRange,
        buf_tag: u8,
        is_contiguous: bool,
        range_sorted: bool,
        use_row_wise: bool,
        precomputed_totals: Option<(HistBin, usize)>,
        dataset: &QuantizedDataset,
        pool: &ThreadPool,
    ) -> Result<HistBin> {
        let leaf_rows = range.len;
        let n_threads = pool.num_threads();
        let block_size = self.config.determinism.deterministic_row_block_size;
        let grad_off = self.active_output_idx * self.n_rows;

        if !use_row_wise {
            let (leaf_total, num_blocks) = if let Some(pair) = precomputed_totals {
                pair
            } else {
                match self.config.grad_hess_precision {
                    GradHessPrecision::F32 => {
                        let grads_all = &self.grads.as_slice()[grad_off..grad_off + self.n_rows];
                        let leaf_grads = if is_contiguous {
                            &grads_all[range.as_range()]
                        } else {
                            &self.arena.ordered_grads.as_slice()[..leaf_rows]
                        };
                        Self::compute_fixed_block_totals_generic(
                            &mut self.block_totals,
                            leaf_grads,
                            block_size,
                            pool,
                        )
                    }
                    GradHessPrecision::F64 => {
                        let grads_all =
                            &self.grads_f64.as_slice()[grad_off..grad_off + self.n_rows];
                        let leaf_grads = if is_contiguous {
                            &grads_all[range.as_range()]
                        } else {
                            &self.arena.ordered_grads_f64.as_slice()[..leaf_rows]
                        };
                        Self::compute_fixed_block_totals_generic(
                            &mut self.block_totals,
                            leaf_grads,
                            block_size,
                            pool,
                        )
                    }
                }
            };
            if !self.active_exec_groups.is_empty() {
                let bytes_per_slot_raw = self
                    .layout
                    .total_padded_bins()
                    .saturating_mul(core::mem::size_of::<HistBin>() + core::mem::size_of::<u32>());
                let hist_thread_cap = n_threads;
                if n_threads > 1
                    && leaf_rows >= COL_FOUR_STRIPE_MIN_ROWS
                    && num_blocks >= 4
                    && bytes_per_slot_raw <= COL_FOUR_STRIPE_MAX_SLOT_BYTES
                    && !self.col_stripe2_bins.is_empty()
                    && let Some(tmp_slot) = self.slot_mgr.try_acquire_temp()
                {
                    let k1 = num_blocks / 4;
                    let k2 = num_blocks / 2;
                    let k3 = (num_blocks * 3) / 4;
                    let mids = [k1 * block_size, k2 * block_size, k3 * block_size];
                    let mut totals = [HistBin::zero(); 4];
                    for &bt in &self.block_totals[..k1] {
                        totals[0].add_assign(bt);
                    }
                    for &bt in &self.block_totals[k1..k2] {
                        totals[1].add_assign(bt);
                    }
                    for &bt in &self.block_totals[k2..k3] {
                        totals[2].add_assign(bt);
                    }
                    for &bt in &self.block_totals[k3..num_blocks] {
                        totals[3].add_assign(bt);
                    }
                    let res = self.build_four_stripe_col_wise(
                        slot,
                        tmp_slot,
                        range,
                        buf_tag,
                        mids,
                        is_contiguous,
                        range_sorted,
                        totals,
                        false,
                        true,
                        hist_thread_cap,
                        dataset,
                        pool,
                    );
                    self.slot_mgr.release(tmp_slot);
                    res?;
                    return Ok(leaf_total);
                }

                let is_narrow = self.tree_features.len() <= COL_TWO_STRIPE_NARROW_MAX_FEATS;
                let two_stripe_min_rows = if is_narrow {
                    COL_TWO_STRIPE_NARROW_MIN_ROWS
                } else {
                    COL_TWO_STRIPE_MIN_ROWS
                };
                let two_stripe_min_blocks = if is_narrow { 4 } else { 2 };
                if n_threads > 1
                    && leaf_rows >= two_stripe_min_rows
                    && num_blocks >= two_stripe_min_blocks
                    && bytes_per_slot_raw <= COL_TWO_STRIPE_MAX_SLOT_BYTES
                    && let Some(tmp_slot) = self.slot_mgr.try_acquire_temp()
                {
                    let k_mid = num_blocks / 2;
                    let mid = k_mid * block_size;
                    let mut total_0 = HistBin::zero();
                    for &bt in &self.block_totals[..k_mid] {
                        total_0.add_assign(bt);
                    }
                    let mut total_1 = HistBin::zero();
                    for &bt in &self.block_totals[k_mid..num_blocks] {
                        total_1.add_assign(bt);
                    }
                    let res = self.build_two_stripe_col_wise(
                        slot,
                        tmp_slot,
                        range,
                        buf_tag,
                        mid,
                        is_contiguous,
                        range_sorted,
                        total_0,
                        total_1,
                        false,
                        true,
                        hist_thread_cap,
                        dataset,
                        pool,
                    );
                    self.slot_mgr.release(tmp_slot);
                    res?;
                    return Ok(leaf_total);
                }

                let eff_contiguous = is_contiguous && self.train_rows.is_none();
                let eff_l2 = self.topology.effective_l2_per_thread(hist_thread_cap);
                let usable = (eff_l2 / 2).saturating_sub(96 * 1024);
                let grad_bytes = match self.config.grad_hess_precision {
                    GradHessPrecision::F32 => core::mem::size_of::<GradHess>(),
                    GradHessPrecision::F64 => core::mem::size_of::<GradHessF64>(),
                };
                let row_bytes = grad_bytes + if eff_contiguous { 0 } else { 4 };
                let b_tile = ((usable / row_bytes.max(1)).clamp(8_192, 32_768) / 256) * 256;
                if leaf_rows > b_tile && self.active_exec_groups.len() >= 8 {
                    self.build_row_tiled_col_wise(
                        slot,
                        range,
                        buf_tag,
                        is_contiguous,
                        range_sorted,
                        leaf_total,
                        b_tile,
                        false,
                        true,
                        hist_thread_cap,
                        dataset,
                        pool,
                    )?;
                    return Ok(leaf_total);
                }

                self.build_single_pass_col_wise(
                    slot,
                    range,
                    buf_tag,
                    is_contiguous,
                    range_sorted,
                    leaf_total,
                    false,
                    true,
                    true,
                    hist_thread_cap,
                    dataset,
                    pool,
                )?;
            }
            return Ok(leaf_total);
        }

        if n_threads <= 1 || leaf_rows <= block_size {
            let (leaf_total, _) = if let Some(pair) = precomputed_totals {
                pair
            } else {
                match self.config.grad_hess_precision {
                    GradHessPrecision::F32 => {
                        let grads_all = &self.grads.as_slice()[grad_off..grad_off + self.n_rows];
                        let leaf_grads = if is_contiguous {
                            &grads_all[range.as_range()]
                        } else {
                            &self.arena.ordered_grads.as_slice()[..leaf_rows]
                        };
                        Self::compute_fixed_block_totals_generic(
                            &mut self.block_totals,
                            leaf_grads,
                            block_size,
                            pool,
                        )
                    }
                    GradHessPrecision::F64 => {
                        let grads_all =
                            &self.grads_f64.as_slice()[grad_off..grad_off + self.n_rows];
                        let leaf_grads = if is_contiguous {
                            &grads_all[range.as_range()]
                        } else {
                            &self.arena.ordered_grads_f64.as_slice()[..leaf_rows]
                        };
                        Self::compute_fixed_block_totals_generic(
                            &mut self.block_totals,
                            leaf_grads,
                            block_size,
                            pool,
                        )
                    }
                }
            };
            if !self.active_exec_groups.is_empty() {
                self.build_single_pass_row_wise(slot, range, buf_tag, is_contiguous, leaf_total)?;
            }
            return Ok(leaf_total);
        }

        match self.config.grad_hess_precision {
            GradHessPrecision::F32 => {
                let grads_all = &self.grads.as_slice()[grad_off..grad_off + self.n_rows];
                let ordered_grads = &self.arena.ordered_grads.as_slice()[..leaf_rows];
                Self::build_leaf_histogram_fast_row_wise_generic(
                    self.row_major_bin.as_ref(),
                    self.all_features_active,
                    &self.active_exec_groups,
                    &self.active_chunk_mask,
                    &self.layout,
                    &self.tree_features_slot_ordered,
                    self.total_active_bins,
                    &mut self.arena.histograms,
                    &mut self.arena.thread_scratch,
                    indices_side(&self.arena.indices, buf_tag),
                    grads_all,
                    ordered_grads,
                    slot,
                    range,
                    is_contiguous,
                    block_size,
                    pool,
                )
            }
            GradHessPrecision::F64 => {
                let grads_all = &self.grads_f64.as_slice()[grad_off..grad_off + self.n_rows];
                let ordered_grads = &self.arena.ordered_grads_f64.as_slice()[..leaf_rows];
                Self::build_leaf_histogram_fast_row_wise_generic(
                    self.row_major_bin.as_ref(),
                    self.all_features_active,
                    &self.active_exec_groups,
                    &self.active_chunk_mask,
                    &self.layout,
                    &self.tree_features_slot_ordered,
                    self.total_active_bins,
                    &mut self.arena.histograms,
                    &mut self.arena.thread_scratch,
                    indices_side(&self.arena.indices, buf_tag),
                    grads_all,
                    ordered_grads,
                    slot,
                    range,
                    is_contiguous,
                    block_size,
                    pool,
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_leaf_histogram_fast_row_wise_generic<G: GbdtGradExt>(
        row_major_bin: Option<&RowMajorMultiValBin>,
        all_features_active: bool,
        active_exec_groups: &[u32],
        active_chunk_mask: &[u64],
        layout: &LeafHistLayout,
        tree_features_slot_ordered: &[usize],
        total_active_bins: usize,
        histograms: &mut HistogramPool,
        thread_scratch: &mut arborsum_core::arena::PerThreadScratch<ThreadBuildScratch>,
        indices_active: &[u32],
        grads_all: &[G],
        ordered_grads: &[G],
        slot: usize,
        range: NodeRange,
        is_contiguous: bool,
        block_size: usize,
        pool: &ThreadPool,
    ) -> Result<HistBin> {
        let leaf_rows = range.len;
        let n_threads = pool.num_threads();
        let rmb = row_major_bin.ok_or_else(|| ArborError::InvalidData {
            context: "build_leaf_histogram_fast",
            reason: "row-wise mode selected without materialized RowMajorMultiValBin".to_string(),
        })?;
        let parts = n_threads
            .min(leaf_rows.div_ceil(block_size))
            .min(MAX_PARALLEL_SLOTS);

        let (act_groups, act_mask) = if all_features_active {
            (None, None)
        } else {
            (Some(active_exec_groups), Some(active_chunk_mask))
        };
        let leaf_indices = &indices_active[range.as_range()];

        let first_err_idx = AtomicUsize::new(usize::MAX);
        let first_err: Mutex<Option<ArborError>> = Mutex::new(None);
        let base_rows = leaf_rows / parts;
        let rem_rows = leaf_rows % parts;

        {
            let mut scratch_slots: [ThreadScratchSlot<'_>; MAX_PARALLEL_SLOTS] =
                [const { Mutex::new(None) }; MAX_PARALLEL_SLOTS];
            for (p_idx, padded_scratch) in thread_scratch
                .as_padded_mut_slice()
                .iter_mut()
                .take(parts)
                .enumerate()
            {
                *scratch_slots[p_idx]
                    .get_mut()
                    .unwrap_or_else(|e| e.into_inner()) = Some(&mut padded_scratch.value);
            }
            let next_part = AtomicUsize::new(0);

            pool.broadcast_up_to(parts, |_tid, _| {
                loop {
                    let p_idx = next_part.fetch_add(1, Ordering::Relaxed);
                    if p_idx >= parts {
                        break;
                    }
                    let Some(scratch) = scratch_slots[p_idx]
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .take()
                    else {
                        continue;
                    };
                    let c_start = p_idx * base_rows + p_idx.min(rem_rows);
                    let c_end = c_start + base_rows + usize::from(p_idx < rem_rows);
                    let chunk_grads = if is_contiguous {
                        &grads_all[range.start + c_start..range.start + c_end]
                    } else {
                        &ordered_grads[c_start..c_end]
                    };
                    let mut chunk_total = HistBin::zero();
                    for &gh in chunk_grads {
                        gh.accumulate_into(&mut chunk_total);
                    }
                    scratch.chunk_total = chunk_total;

                    let local_bins = scratch.local_hist.as_mut_slice();
                    let local_counts = scratch.local_counts.as_mut_slice();

                    let res = if is_contiguous {
                        G::rmb_build_block_contiguous(
                            rmb,
                            (range.start + c_start)..(range.start + c_end),
                            chunk_grads,
                            chunk_total,
                            act_groups,
                            act_mask,
                            local_bins,
                            local_counts,
                        )
                    } else {
                        G::rmb_build_block_indexed(
                            rmb,
                            &leaf_indices[c_start..c_end],
                            chunk_grads,
                            chunk_total,
                            act_groups,
                            act_mask,
                            local_bins,
                            local_counts,
                        )
                    };
                    if let Err(err) = res
                        && p_idx < first_err_idx.fetch_min(p_idx, Ordering::Relaxed)
                    {
                        *first_err.lock().unwrap_or_else(|e| e.into_inner()) = Some(err);
                    }
                }
            });
        }

        if first_err_idx.load(Ordering::Relaxed) != usize::MAX {
            return Err(take_parallel_error(first_err, "build_leaf_histogram_fast"));
        }

        let mut leaf_total = HistBin::zero();
        for scratch in thread_scratch.iter().take(parts) {
            leaf_total.add_assign(scratch.chunk_total);
        }

        if !tree_features_slot_ordered.is_empty() {
            let (dst_bins, dst_counts) = histograms.get_slot_and_counts_mut(slot)?;
            let scratches = thread_scratch.as_padded_slice();
            Self::merge_wave_into_slot(
                layout,
                tree_features_slot_ordered,
                total_active_bins,
                dst_bins,
                dst_counts,
                scratches,
                parts,
                true,
                pool,
            )?;
        }

        Ok(leaf_total)
    }

    /// Single-pass `RowMajorMultiValBin` build directly into `slot` (zero merge, zero copy).
    fn build_single_pass_row_wise(
        &mut self,
        slot: usize,
        range: NodeRange,
        buf_tag: u8,
        is_contiguous: bool,
        leaf_total: HistBin,
    ) -> Result<()> {
        let leaf_rows = range.len;
        let rmb = self
            .row_major_bin
            .as_ref()
            .ok_or_else(|| ArborError::InvalidData {
                context: "build_single_pass_row_wise",
                reason: "row-wise mode selected without materialized RowMajorMultiValBin"
                    .to_string(),
            })?;
        let (act_groups, act_mask) = if self.all_features_active {
            (None, None)
        } else {
            (
                Some(self.active_exec_groups.as_slice()),
                Some(self.active_chunk_mask.as_slice()),
            )
        };
        let grad_off = self.active_output_idx * self.n_rows;
        let leaf_indices = &indices_side(&self.arena.indices, buf_tag)[range.as_range()];
        let (dst_bins, dst_counts) = self.arena.histograms.get_slot_and_counts_mut(slot)?;

        match self.config.grad_hess_precision {
            GradHessPrecision::F32 => {
                let grads_all = &self.grads.as_slice()[grad_off..grad_off + self.n_rows];
                let leaf_grads = if is_contiguous {
                    &grads_all[range.as_range()]
                } else {
                    &self.arena.ordered_grads.as_slice()[..leaf_rows]
                };
                if is_contiguous {
                    GradHess::rmb_build_block_contiguous(
                        rmb,
                        range.as_range(),
                        leaf_grads,
                        leaf_total,
                        act_groups,
                        act_mask,
                        dst_bins,
                        dst_counts,
                    )
                } else {
                    GradHess::rmb_build_block_indexed(
                        rmb,
                        leaf_indices,
                        leaf_grads,
                        leaf_total,
                        act_groups,
                        act_mask,
                        dst_bins,
                        dst_counts,
                    )
                }
            }
            GradHessPrecision::F64 => {
                let grads_all = &self.grads_f64.as_slice()[grad_off..grad_off + self.n_rows];
                let leaf_grads = if is_contiguous {
                    &grads_all[range.as_range()]
                } else {
                    &self.arena.ordered_grads_f64.as_slice()[..leaf_rows]
                };
                if is_contiguous {
                    GradHessF64::rmb_build_block_contiguous(
                        rmb,
                        range.as_range(),
                        leaf_grads,
                        leaf_total,
                        act_groups,
                        act_mask,
                        dst_bins,
                        dst_counts,
                    )
                } else {
                    GradHessF64::rmb_build_block_indexed(
                        rmb,
                        leaf_indices,
                        leaf_grads,
                        leaf_total,
                        act_groups,
                        act_mask,
                        dst_bins,
                        dst_counts,
                    )
                }
            }
        }
    }

    /// Single-pass column/bundle histogram build directly into `slot` (optionally parallelized
    /// across `active_exec_groups` via disjoint monotonic `ExecGroupSpan` stack slots).
    #[allow(clippy::too_many_arguments)]
    fn build_single_pass_col_wise(
        &mut self,
        slot: usize,
        range: NodeRange,
        buf_tag: u8,
        is_contiguous: bool,
        range_sorted: bool,
        leaf_total: HistBin,
        single_det_1buf: bool,
        bundle_det_1buf: bool,
        allow_parallel: bool,
        hist_thread_cap: usize,
        dataset: &QuantizedDataset,
        pool: &ThreadPool,
    ) -> Result<()> {
        let leaf_rows = range.len;
        let grad_off = self.active_output_idx * self.n_rows;
        let has_subset = self.train_rows.is_some();
        let eff_contiguous = is_contiguous && !has_subset;
        let eff_sorted = range_sorted && (!has_subset || self.train_rows_sorted);
        let deterministic = self.config.determinism.deterministic;
        let leaf_indices = if has_subset {
            &self.subset_ds_indices[..leaf_rows]
        } else {
            &indices_side(&self.arena.indices, buf_tag)[range.as_range()]
        };
        let (dst_bins, dst_counts) = self.arena.histograms.get_slot_and_counts_mut(slot)?;
        match self.config.grad_hess_precision {
            GradHessPrecision::F32 => {
                let grads_all = &self.grads.as_slice()[grad_off..grad_off + self.n_rows];
                let leaf_grads = if eff_contiguous {
                    &grads_all[range.as_range()]
                } else {
                    &self.arena.ordered_grads.as_slice()[..leaf_rows]
                };
                Self::build_single_pass_col_wise_generic(
                    &self.execution_groups,
                    &self.exec_group_spans,
                    &self.exec_group_profiles,
                    &self.active_exec_groups,
                    &self.bundle_workspaces,
                    self.layout.features(),
                    self.n_rows,
                    range,
                    eff_contiguous,
                    eff_sorted,
                    leaf_indices,
                    leaf_grads,
                    leaf_total,
                    deterministic,
                    single_det_1buf,
                    bundle_det_1buf,
                    allow_parallel,
                    hist_thread_cap,
                    &self.topology,
                    dataset,
                    dst_bins,
                    dst_counts,
                    pool,
                )
            }
            GradHessPrecision::F64 => {
                let grads_all = &self.grads_f64.as_slice()[grad_off..grad_off + self.n_rows];
                let leaf_grads = if eff_contiguous {
                    &grads_all[range.as_range()]
                } else {
                    &self.arena.ordered_grads_f64.as_slice()[..leaf_rows]
                };
                Self::build_single_pass_col_wise_generic(
                    &self.execution_groups,
                    &self.exec_group_spans,
                    &self.exec_group_profiles,
                    &self.active_exec_groups,
                    &self.bundle_workspaces,
                    self.layout.features(),
                    self.n_rows,
                    range,
                    eff_contiguous,
                    eff_sorted,
                    leaf_indices,
                    leaf_grads,
                    leaf_total,
                    deterministic,
                    single_det_1buf,
                    bundle_det_1buf,
                    allow_parallel,
                    hist_thread_cap,
                    &self.topology,
                    dataset,
                    dst_bins,
                    dst_counts,
                    pool,
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_single_pass_col_wise_generic<G: GbdtGradExt>(
        execution_groups: &[ExecutionGroup],
        exec_group_spans: &[ExecGroupSpan],
        exec_group_profiles: &[ExecGroupCostProfile],
        active_exec_groups: &[u32],
        bundle_workspaces: &[BundleWorkspace],
        layout_feats: &[FeatureHistSlotMeta],
        total_rows: usize,
        range: NodeRange,
        is_contiguous: bool,
        range_sorted: bool,
        leaf_indices: &[u32],
        leaf_grads: &[G],
        leaf_total: HistBin,
        deterministic: bool,
        single_det_1buf: bool,
        bundle_det_1buf: bool,
        allow_parallel: bool,
        hist_thread_cap: usize,
        topology: &CpuTopology,
        dataset: &QuantizedDataset,
        dst_bins: &mut [HistBin],
        dst_counts: &mut [u32],
        pool: &ThreadPool,
    ) -> Result<()> {
        let leaf_rows = range.len;
        let n_active_groups = active_exec_groups.len();
        let mut total_weight = 0usize;
        let mut thread_work = 0usize;
        let grad_bytes = core::mem::size_of::<G>();
        let max_t = pool.num_threads().min(hist_thread_cap.max(1));
        let active_threads = if !allow_parallel || n_active_groups <= 1 || max_t <= 1 {
            1
        } else {
            for &g_u32 in active_exec_groups {
                let prof = &exec_group_profiles[g_u32 as usize];
                total_weight =
                    total_weight.saturating_add(prof.estimate_weight(leaf_rows, total_rows));
                thread_work = thread_work
                    .saturating_add(prof.estimate_thread_work(leaf_rows, total_rows, grad_bytes));
            }
            (thread_work / HIST_WORK_PER_THREAD)
                .min(max_t)
                .min(n_active_groups)
        };

        let columns = dataset.columns();
        let col_metas = dataset.column_metas();
        let bundles = dataset.bundles();
        let known_sorted = if range_sorted { Some(true) } else { None };

        if active_threads <= 1 {
            let eff_l1d = topology.effective_l1d_per_thread(1);
            for &g_u32 in active_exec_groups {
                build_exec_group_single_pass(
                    execution_groups[g_u32 as usize],
                    columns,
                    col_metas,
                    bundles,
                    bundle_workspaces,
                    layout_feats,
                    0,
                    range,
                    is_contiguous,
                    leaf_indices,
                    leaf_grads,
                    known_sorted,
                    leaf_total,
                    deterministic,
                    single_det_1buf,
                    bundle_det_1buf,
                    eff_l1d,
                    dst_bins,
                    dst_counts,
                )?;
            }
            return Ok(());
        }

        let mut slots: [FeatureHistChunkSlot<'_>; MAX_HIST_WORK_UNITS] =
            [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_HIST_WORK_UNITS];
        let mut order = [0u8; MAX_HIST_WORK_UNITS];
        let num_units = distribute_exec_group_hist_work_units(
            exec_group_spans,
            exec_group_profiles,
            active_exec_groups,
            leaf_rows,
            total_rows,
            total_weight,
            dst_bins,
            dst_counts,
            active_threads,
            &mut slots,
            &mut order,
        );
        let eff_threads = active_threads.min(num_units);
        let eff_l1d = topology.effective_l1d_per_thread(eff_threads);

        let next_task = AtomicUsize::new(0);
        let order_slice = &order[..num_units];
        let first_err_idx = AtomicUsize::new(usize::MAX);
        let first_err: Mutex<Option<ArborError>> = Mutex::new(None);

        pool.broadcast_up_to(eff_threads, |tid, _| {
            if tid >= eff_threads {
                return;
            }
            loop {
                let task_pos = next_task.fetch_add(1, Ordering::Relaxed);
                if task_pos >= num_units {
                    break;
                }
                let unit_id = usize::from(order_slice[task_pos]);
                let Some(HistWorkUnit {
                    start,
                    end,
                    base_off,
                    bins: bins_chunk,
                    counts: counts_chunk,
                }) = slots[unit_id]
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take()
                else {
                    continue;
                };
                for &g_u32 in &active_exec_groups[(start as usize)..(end as usize)] {
                    let g = g_u32 as usize;
                    let res = build_exec_group_single_pass(
                        execution_groups[g],
                        columns,
                        col_metas,
                        bundles,
                        bundle_workspaces,
                        layout_feats,
                        base_off,
                        range,
                        is_contiguous,
                        leaf_indices,
                        leaf_grads,
                        known_sorted,
                        leaf_total,
                        deterministic,
                        single_det_1buf,
                        bundle_det_1buf,
                        eff_l1d,
                        bins_chunk,
                        counts_chunk,
                    );
                    if let Err(err) = res {
                        if g < first_err_idx.fetch_min(g, Ordering::Relaxed) {
                            *first_err.lock().unwrap_or_else(|e| e.into_inner()) = Some(err);
                        }
                        return;
                    }
                }
            }
        });

        if first_err_idx.load(Ordering::Relaxed) != usize::MAX {
            return Err(take_parallel_error(first_err, "build_single_pass_col_wise"));
        }
        Ok(())
    }

    /// L2 row-tiled multi-column `ColWise` histogram builder (`0` heap allocations):
    /// partitions `active_exec_groups` into contiguous `~16`-column work units so each worker
    /// keeps `(tile_grads, tile_indices)` (`<= 192 KiB`) hot in private L2 across all dense
    /// columns and dense EFB bundles in its unit (`~13-16x` less L3/DRAM `(grad, idx)` traffic).
    #[allow(clippy::too_many_arguments)]
    fn build_row_tiled_col_wise(
        &mut self,
        slot: usize,
        range: NodeRange,
        buf_tag: u8,
        is_contiguous: bool,
        range_sorted: bool,
        leaf_total: HistBin,
        b_tile: usize,
        single_det_1buf: bool,
        bundle_det_1buf: bool,
        hist_thread_cap: usize,
        dataset: &QuantizedDataset,
        pool: &ThreadPool,
    ) -> Result<()> {
        let leaf_rows = range.len;
        let grad_off = self.active_output_idx * self.n_rows;
        let has_subset = self.train_rows.is_some();
        let eff_contiguous = is_contiguous && !has_subset;
        let eff_sorted = range_sorted && (!has_subset || self.train_rows_sorted);
        let deterministic = self.config.determinism.deterministic;
        let leaf_indices = if has_subset {
            &self.subset_ds_indices[..leaf_rows]
        } else {
            &indices_side(&self.arena.indices, buf_tag)[range.as_range()]
        };
        let (dst_bins, dst_counts) = self.arena.histograms.get_slot_and_counts_mut(slot)?;
        match self.config.grad_hess_precision {
            GradHessPrecision::F32 => {
                let grads_all = &self.grads.as_slice()[grad_off..grad_off + self.n_rows];
                let leaf_grads = if eff_contiguous {
                    &grads_all[range.as_range()]
                } else {
                    &self.arena.ordered_grads.as_slice()[..leaf_rows]
                };
                Self::build_row_tiled_col_wise_generic(
                    &self.execution_groups,
                    &self.exec_group_spans,
                    &self.exec_group_profiles,
                    &self.active_exec_groups,
                    &self.bundle_workspaces,
                    self.layout.features(),
                    self.n_rows,
                    range,
                    eff_contiguous,
                    eff_sorted,
                    leaf_indices,
                    leaf_grads,
                    leaf_total,
                    b_tile,
                    deterministic,
                    single_det_1buf,
                    bundle_det_1buf,
                    hist_thread_cap,
                    &self.topology,
                    dataset,
                    dst_bins,
                    dst_counts,
                    pool,
                )
            }
            GradHessPrecision::F64 => {
                let grads_all = &self.grads_f64.as_slice()[grad_off..grad_off + self.n_rows];
                let leaf_grads = if eff_contiguous {
                    &grads_all[range.as_range()]
                } else {
                    &self.arena.ordered_grads_f64.as_slice()[..leaf_rows]
                };
                Self::build_row_tiled_col_wise_generic(
                    &self.execution_groups,
                    &self.exec_group_spans,
                    &self.exec_group_profiles,
                    &self.active_exec_groups,
                    &self.bundle_workspaces,
                    self.layout.features(),
                    self.n_rows,
                    range,
                    eff_contiguous,
                    eff_sorted,
                    leaf_indices,
                    leaf_grads,
                    leaf_total,
                    b_tile,
                    deterministic,
                    single_det_1buf,
                    bundle_det_1buf,
                    hist_thread_cap,
                    &self.topology,
                    dataset,
                    dst_bins,
                    dst_counts,
                    pool,
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_row_tiled_col_wise_generic<G: GbdtGradExt>(
        execution_groups: &[ExecutionGroup],
        exec_group_spans: &[ExecGroupSpan],
        exec_group_profiles: &[ExecGroupCostProfile],
        active_exec_groups: &[u32],
        bundle_workspaces: &[BundleWorkspace],
        layout_feats: &[FeatureHistSlotMeta],
        total_rows: usize,
        range: NodeRange,
        is_contiguous: bool,
        range_sorted: bool,
        leaf_indices: &[u32],
        leaf_grads: &[G],
        leaf_total: HistBin,
        b_tile: usize,
        deterministic: bool,
        single_det_1buf: bool,
        bundle_det_1buf: bool,
        hist_thread_cap: usize,
        topology: &CpuTopology,
        dataset: &QuantizedDataset,
        dst_bins: &mut [HistBin],
        dst_counts: &mut [u32],
        pool: &ThreadPool,
    ) -> Result<()> {
        let leaf_rows = range.len;
        let n_active_groups = active_exec_groups.len();
        let columns = dataset.columns();
        let col_metas = dataset.column_metas();
        let bundles = dataset.bundles();
        let known_sorted = if range_sorted { Some(true) } else { None };
        let max_t = pool.num_threads().min(hist_thread_cap.max(1));

        let mut total_weight = 0usize;
        let mut thread_work = 0usize;
        let grad_bytes = core::mem::size_of::<G>();
        for &g_u32 in active_exec_groups {
            let prof = &exec_group_profiles[g_u32 as usize];
            total_weight = total_weight.saturating_add(prof.estimate_weight(leaf_rows, total_rows));
            thread_work = thread_work
                .saturating_add(prof.estimate_thread_work(leaf_rows, total_rows, grad_bytes));
        }
        let hist_threads = if n_active_groups <= 1 || max_t <= 1 {
            1
        } else {
            (thread_work / HIST_WORK_PER_THREAD)
                .min(max_t)
                .min(n_active_groups)
                .max(1)
        };

        let target_units = (n_active_groups / 16)
            .clamp(hist_threads.min(n_active_groups), MAX_HIST_WORK_UNITS)
            .clamp(1, n_active_groups);

        let mut slots: [FeatureHistChunkSlot<'_>; MAX_HIST_WORK_UNITS] =
            [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_HIST_WORK_UNITS];
        let mut order = [0u8; MAX_HIST_WORK_UNITS];
        let num_units = distribute_exec_group_hist_work_units_with_target(
            exec_group_spans,
            exec_group_profiles,
            active_exec_groups,
            leaf_rows,
            total_rows,
            total_weight,
            dst_bins,
            dst_counts,
            target_units,
            &mut slots,
            &mut order,
        );
        let eff_threads = hist_threads.min(num_units).max(1);
        let eff_l1d = topology.effective_l1d_per_thread(eff_threads);

        let run_unit = |unit: HistWorkUnit<'_>| -> Result<()> {
            let HistWorkUnit {
                start,
                end,
                base_off,
                bins: bins_chunk,
                counts: counts_chunk,
            } = unit;
            let unit_groups = &active_exec_groups[(start as usize)..(end as usize)];

            // 1. Execute sparse/trivial groups ONCE untiled (preserving `O(nnz)`), and prepare
            //    dense EFB bundle destination slices while counting dense groups in this unit.
            let mut has_dense = false;
            let mut has_dense_bundle = false;
            for &g_u32 in unit_groups {
                let g = g_u32 as usize;
                match execution_groups[g] {
                    ExecutionGroup::Single { feature } => {
                        let f = feature as usize;
                        if matches!(
                            columns[f],
                            FeatureColumn::DenseU4 { .. }
                                | FeatureColumn::DenseU8 { .. }
                                | FeatureColumn::DenseU16 { .. }
                        ) {
                            has_dense = true;
                        } else {
                            build_exec_group_single_pass(
                                execution_groups[g],
                                columns,
                                col_metas,
                                bundles,
                                bundle_workspaces,
                                layout_feats,
                                base_off,
                                range,
                                is_contiguous,
                                leaf_indices,
                                leaf_grads,
                                known_sorted,
                                leaf_total,
                                deterministic,
                                single_det_1buf,
                                bundle_det_1buf,
                                eff_l1d,
                                bins_chunk,
                                counts_chunk,
                            )?;
                        }
                    }
                    ExecutionGroup::Bundle { bundle_id } => {
                        let b_id = bundle_id as usize;
                        let bundle = &bundles[b_id];
                        if matches!(
                            bundle.column(),
                            BundledColumn::DenseU8 { .. } | BundledColumn::DenseU16 { .. }
                        ) && bundle_det_1buf
                        {
                            has_dense = true;
                            has_dense_bundle = true;
                            let bw = &bundle_workspaces[b_id];
                            let (_, active_flags) = bw.active_lut_and_flags();
                            for (sub_idx, sub) in bundle.sub_features().iter().enumerate() {
                                if active_flags.is_some_and(|flags| !flags[sub_idx]) {
                                    continue;
                                }
                                let sub_rel =
                                    layout_feats[sub.feature as usize].slot_offset - base_off;
                                let sub_nb = usize::from(sub.num_bins);
                                bins_chunk[sub_rel..sub_rel + sub_nb].fill(HistBin::zero());
                                counts_chunk[sub_rel..sub_rel + sub_nb].fill(0);
                            }
                        } else {
                            build_exec_group_single_pass(
                                execution_groups[g],
                                columns,
                                col_metas,
                                bundles,
                                bundle_workspaces,
                                layout_feats,
                                base_off,
                                range,
                                is_contiguous,
                                leaf_indices,
                                leaf_grads,
                                known_sorted,
                                leaf_total,
                                deterministic,
                                single_det_1buf,
                                bundle_det_1buf,
                                eff_l1d,
                                bins_chunk,
                                counts_chunk,
                            )?;
                        }
                    }
                }
            }

            if !has_dense {
                return Ok(());
            }

            // 2. Tile rows in `b_tile` chunks (`<= 192 KiB` of `(grad, idx)` hot in L2) across all
            //    dense columns and dense EFB bundles in this unit.
            let mut tile_idx = 0usize;
            let mut t_start = 0usize;
            while t_start < leaf_rows {
                let t_end = (t_start + b_tile).min(leaf_rows);
                let t_len = t_end - t_start;
                let tile_range = NodeRange::new(range.start + t_start, t_len);
                let tile_indices = if is_contiguous {
                    &leaf_indices[..0]
                } else {
                    &leaf_indices[t_start..t_end]
                };
                let tile_grads = &leaf_grads[t_start..t_end];
                let overwrite = tile_idx == 0;

                for &g_u32 in unit_groups {
                    let g = g_u32 as usize;
                    match execution_groups[g] {
                        ExecutionGroup::Single { feature } => {
                            let f = feature as usize;
                            if !matches!(
                                columns[f],
                                FeatureColumn::DenseU4 { .. }
                                    | FeatureColumn::DenseU8 { .. }
                                    | FeatureColumn::DenseU16 { .. }
                            ) {
                                continue;
                            }
                            let fm = layout_feats[f];
                            let rel_off = fm.slot_offset - base_off;
                            let nb = usize::from(fm.num_bins);
                            let dense_bufs = select_dense_accum_bufs(
                                deterministic,
                                single_det_1buf,
                                eff_l1d,
                                fm.num_bins,
                            );
                            G::build_column_single_pass(
                                &columns[f],
                                &col_metas[f],
                                tile_range,
                                is_contiguous,
                                tile_indices,
                                tile_grads,
                                known_sorted,
                                leaf_total,
                                single_det_1buf,
                                dense_bufs,
                                overwrite,
                                &mut bins_chunk[rel_off..rel_off + nb],
                                &mut counts_chunk[rel_off..rel_off + nb],
                            )?;
                        }
                        ExecutionGroup::Bundle { bundle_id } => {
                            if !bundle_det_1buf {
                                continue;
                            }
                            let b_id = bundle_id as usize;
                            let bundle = &bundles[b_id];
                            if !matches!(
                                bundle.column(),
                                BundledColumn::DenseU8 { .. } | BundledColumn::DenseU16 { .. }
                            ) {
                                continue;
                            }
                            let bw = &bundle_workspaces[b_id];
                            let rel_off = bw.slot_start - base_off;
                            let (lut, _) = bw.active_lut_and_flags();
                            G::accum_bundle_dense_tile(
                                bundle.column(),
                                bundle.total_bins(),
                                tile_range,
                                is_contiguous,
                                tile_indices,
                                tile_grads,
                                lut,
                                &mut bins_chunk[rel_off..rel_off + bw.slot_len],
                                &mut counts_chunk[rel_off..rel_off + bw.slot_len],
                            )?;
                        }
                    }
                }

                t_start = t_end;
                tile_idx += 1;
            }

            // 3. Reconstruct `most_freq_bin` once after the final tile for each dense EFB bundle
            //    (`0`-ULP `Unbundled == Lossless EFB` even for `leaf_rows > 16_384`).
            if has_dense_bundle {
                let leaf_count = leaf_rows as u32;
                for &g_u32 in unit_groups {
                    if let ExecutionGroup::Bundle { bundle_id } = execution_groups[g_u32 as usize] {
                        let b_id = bundle_id as usize;
                        let bundle = &bundles[b_id];
                        if !matches!(
                            bundle.column(),
                            BundledColumn::DenseU8 { .. } | BundledColumn::DenseU16 { .. }
                        ) {
                            continue;
                        }
                        let bw = &bundle_workspaces[b_id];
                        let (_, active_flags) = bw.active_lut_and_flags();
                        for (sub_idx, sub) in bundle.sub_features().iter().enumerate() {
                            if active_flags.is_some_and(|flags| !flags[sub_idx]) {
                                continue;
                            }
                            let sub_rel = layout_feats[sub.feature as usize].slot_offset - base_off;
                            let sub_nb = usize::from(sub.num_bins);
                            let lo_eb = sub.bin_offset;
                            let hi_eb = lo_eb + sub.span();
                            reconstruct_most_freq_bin_from_hist(
                                "build_row_tiled_col_wise",
                                &mut bins_chunk[sub_rel..sub_rel + sub_nb],
                                &mut counts_chunk[sub_rel..sub_rel + sub_nb],
                                sub.num_bins,
                                sub.most_freq_bin,
                                leaf_count,
                                leaf_total,
                                || {
                                    Ok(fallback_sum_dense_bundle_sub_mfb(
                                        bundle.column(),
                                        range,
                                        is_contiguous,
                                        leaf_indices,
                                        leaf_grads,
                                        lo_eb,
                                        hi_eb,
                                    ))
                                },
                            )?;
                        }
                    }
                }
            }

            Ok(())
        };

        if eff_threads <= 1 {
            for &unit_u8 in &order[..num_units] {
                if let Some(unit) = slots[usize::from(unit_u8)]
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take()
                {
                    run_unit(unit)?;
                }
            }
            return Ok(());
        }

        let next_task = AtomicUsize::new(0);
        let order_slice = &order[..num_units];
        let first_err_idx = AtomicUsize::new(usize::MAX);
        let first_err: Mutex<Option<ArborError>> = Mutex::new(None);

        pool.broadcast_up_to(eff_threads, |tid, _| {
            if tid >= eff_threads {
                return;
            }
            loop {
                let task_pos = next_task.fetch_add(1, Ordering::Relaxed);
                if task_pos >= num_units {
                    break;
                }
                let unit_id = usize::from(order_slice[task_pos]);
                let Some(unit) = slots[unit_id]
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take()
                else {
                    continue;
                };
                if let Err(err) = run_unit(unit) {
                    if unit_id < first_err_idx.fetch_min(unit_id, Ordering::Relaxed) {
                        *first_err.lock().unwrap_or_else(|e| e.into_inner()) = Some(err);
                    }
                    return;
                }
            }
        });

        if first_err_idx.load(Ordering::Relaxed) != usize::MAX {
            return Err(take_parallel_error(first_err, "build_row_tiled_col_wise"));
        }
        Ok(())
    }

    /// Zero-allocation 2-stripe `ColWise` build over `(slot, tmp_slot)` exposing `2x` independent
    /// `(stripe, execution_group)` work units in a single unified LPT barrier epoch, followed by
    /// an exact ascending `slot += tmp_slot` merge (`0`-ULP `1T == NT` and `Unbundled == Lossless EFB`).
    #[allow(clippy::too_many_arguments)]
    fn build_two_stripe_col_wise(
        &mut self,
        slot: usize,
        tmp_slot: usize,
        range: NodeRange,
        buf_tag: u8,
        mid: usize,
        is_contiguous: bool,
        range_sorted: bool,
        total_0: HistBin,
        total_1: HistBin,
        single_det_1buf: bool,
        bundle_det_1buf: bool,
        hist_thread_cap: usize,
        dataset: &QuantizedDataset,
        pool: &ThreadPool,
    ) -> Result<()> {
        let leaf_rows = range.len;
        let grad_off = self.active_output_idx * self.n_rows;
        let has_subset = self.train_rows.is_some();
        let eff_contiguous = is_contiguous && !has_subset;
        let eff_sorted = range_sorted && (!has_subset || self.train_rows_sorted);
        let deterministic = self.config.determinism.deterministic;
        let leaf_indices = if has_subset {
            &self.subset_ds_indices[..leaf_rows]
        } else {
            &indices_side(&self.arena.indices, buf_tag)[range.as_range()]
        };
        let ((dst0_bins, dst0_counts), (dst1_bins, dst1_counts)) = self
            .arena
            .histograms
            .get_two_slots_and_counts_mut(slot, tmp_slot)?;

        match self.config.grad_hess_precision {
            GradHessPrecision::F32 => {
                let grads_all = &self.grads.as_slice()[grad_off..grad_off + self.n_rows];
                let leaf_grads = if eff_contiguous {
                    &grads_all[range.as_range()]
                } else {
                    &self.arena.ordered_grads.as_slice()[..leaf_rows]
                };
                Self::build_two_stripe_col_wise_generic(
                    &self.execution_groups,
                    &self.exec_group_spans,
                    &self.exec_group_profiles,
                    &self.active_exec_groups,
                    &self.bundle_workspaces,
                    self.layout.features(),
                    &self.tree_features_slot_ordered,
                    self.n_rows,
                    range,
                    mid,
                    eff_contiguous,
                    eff_sorted,
                    leaf_indices,
                    leaf_grads,
                    total_0,
                    total_1,
                    deterministic,
                    single_det_1buf,
                    bundle_det_1buf,
                    hist_thread_cap,
                    &self.topology,
                    dataset,
                    dst0_bins,
                    dst0_counts,
                    dst1_bins,
                    dst1_counts,
                    pool,
                )
            }
            GradHessPrecision::F64 => {
                let grads_all = &self.grads_f64.as_slice()[grad_off..grad_off + self.n_rows];
                let leaf_grads = if eff_contiguous {
                    &grads_all[range.as_range()]
                } else {
                    &self.arena.ordered_grads_f64.as_slice()[..leaf_rows]
                };
                Self::build_two_stripe_col_wise_generic(
                    &self.execution_groups,
                    &self.exec_group_spans,
                    &self.exec_group_profiles,
                    &self.active_exec_groups,
                    &self.bundle_workspaces,
                    self.layout.features(),
                    &self.tree_features_slot_ordered,
                    self.n_rows,
                    range,
                    mid,
                    eff_contiguous,
                    eff_sorted,
                    leaf_indices,
                    leaf_grads,
                    total_0,
                    total_1,
                    deterministic,
                    single_det_1buf,
                    bundle_det_1buf,
                    hist_thread_cap,
                    &self.topology,
                    dataset,
                    dst0_bins,
                    dst0_counts,
                    dst1_bins,
                    dst1_counts,
                    pool,
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_two_stripe_col_wise_generic<G: GbdtGradExt>(
        execution_groups: &[ExecutionGroup],
        exec_group_spans: &[ExecGroupSpan],
        exec_group_profiles: &[ExecGroupCostProfile],
        active_exec_groups: &[u32],
        bundle_workspaces: &[BundleWorkspace],
        layout_feats: &[FeatureHistSlotMeta],
        tree_features_slot_ordered: &[usize],
        total_rows: usize,
        range: NodeRange,
        mid: usize,
        is_contiguous: bool,
        range_sorted: bool,
        leaf_indices: &[u32],
        leaf_grads: &[G],
        total_0: HistBin,
        total_1: HistBin,
        deterministic: bool,
        single_det_1buf: bool,
        bundle_det_1buf: bool,
        hist_thread_cap: usize,
        topology: &CpuTopology,
        dataset: &QuantizedDataset,
        dst0_bins: &mut [HistBin],
        dst0_counts: &mut [u32],
        dst1_bins: &mut [HistBin],
        dst1_counts: &mut [u32],
        pool: &ThreadPool,
    ) -> Result<()> {
        let rows_0 = mid;
        let rows_1 = range.len - mid;
        let range_0 = NodeRange::new(range.start, rows_0);
        let range_1 = NodeRange::new(range.start + mid, rows_1);
        let indices_0 = &leaf_indices[..mid];
        let indices_1 = &leaf_indices[mid..];
        let grads_0 = &leaf_grads[..mid];
        let grads_1 = &leaf_grads[mid..];

        let columns = dataset.columns();
        let col_metas = dataset.column_metas();
        let bundles = dataset.bundles();
        let known_sorted = if range_sorted { Some(true) } else { None };
        let max_t = pool.num_threads().min(hist_thread_cap.max(1));

        if max_t <= 1 {
            let eff_l1d = topology.effective_l1d_per_thread(1);
            for &g_u32 in active_exec_groups {
                build_exec_group_single_pass(
                    execution_groups[g_u32 as usize],
                    columns,
                    col_metas,
                    bundles,
                    bundle_workspaces,
                    layout_feats,
                    0,
                    range_0,
                    is_contiguous,
                    indices_0,
                    grads_0,
                    known_sorted,
                    total_0,
                    deterministic,
                    single_det_1buf,
                    bundle_det_1buf,
                    eff_l1d,
                    dst0_bins,
                    dst0_counts,
                )?;
                build_exec_group_single_pass(
                    execution_groups[g_u32 as usize],
                    columns,
                    col_metas,
                    bundles,
                    bundle_workspaces,
                    layout_feats,
                    0,
                    range_1,
                    is_contiguous,
                    indices_1,
                    grads_1,
                    known_sorted,
                    total_1,
                    deterministic,
                    single_det_1buf,
                    bundle_det_1buf,
                    eff_l1d,
                    dst1_bins,
                    dst1_counts,
                )?;
            }
        } else {
            let mut weight_0 = 0usize;
            let mut weight_1 = 0usize;
            for &g_u32 in active_exec_groups {
                let prof = &exec_group_profiles[g_u32 as usize];
                weight_0 = weight_0.saturating_add(prof.estimate_weight(rows_0, total_rows));
                weight_1 = weight_1.saturating_add(prof.estimate_weight(rows_1, total_rows));
            }
            let n_active_groups = active_exec_groups.len();
            // 1 execution group per unit whenever `2 * n_active_groups <= MAX_HIST_WORK_UNITS * 2`
            // (`<= 128`, e.g. `2 * 32 = 64` fine-grained units on `S3 gamma`).
            let per_stripe_target = if n_active_groups <= MAX_HIST_WORK_UNITS {
                n_active_groups
            } else {
                max_t.saturating_mul(2).clamp(1, MAX_HIST_WORK_UNITS)
            };

            let mut slots_0: [FeatureHistChunkSlot<'_>; MAX_HIST_WORK_UNITS] =
                [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_HIST_WORK_UNITS];
            let mut weights_0 = [0usize; MAX_HIST_WORK_UNITS];
            let num_0 = distribute_exec_group_hist_work_units_weighted(
                exec_group_spans,
                exec_group_profiles,
                active_exec_groups,
                rows_0,
                total_rows,
                weight_0,
                dst0_bins,
                dst0_counts,
                per_stripe_target,
                &mut slots_0,
                &mut weights_0,
            );

            let mut slots_1: [FeatureHistChunkSlot<'_>; MAX_HIST_WORK_UNITS] =
                [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_HIST_WORK_UNITS];
            let mut weights_1 = [0usize; MAX_HIST_WORK_UNITS];
            let num_1 = distribute_exec_group_hist_work_units_weighted(
                exec_group_spans,
                exec_group_profiles,
                active_exec_groups,
                rows_1,
                total_rows,
                weight_1,
                dst1_bins,
                dst1_counts,
                per_stripe_target,
                &mut slots_1,
                &mut weights_1,
            );

            // Single unified `(stripe, unit)` LPT queue sorted globally by
            // `(est_weight DESC, stripe_id ASC, unit_id ASC)`.
            let total_units = num_0 + num_1;
            let eff_threads = max_t.min(total_units);
            let eff_l1d = topology.effective_l1d_per_thread(eff_threads);
            let mut combined = [(0u8, 0u8, 0usize); MAX_HIST_WORK_UNITS * 2];
            let mut c_len = 0usize;
            for (u, &w) in weights_0.iter().take(num_0).enumerate() {
                combined[c_len] = (0, u as u8, w);
                c_len += 1;
            }
            for (u, &w) in weights_1.iter().take(num_1).enumerate() {
                combined[c_len] = (1, u as u8, w);
                c_len += 1;
            }
            for i in 1..c_len {
                let key = combined[i];
                let mut j = i;
                while j > 0 {
                    let prev = combined[j - 1];
                    let prev_ahead = prev.2 > key.2
                        || (prev.2 == key.2
                            && (prev.0 < key.0 || (prev.0 == key.0 && prev.1 <= key.1)));
                    if prev_ahead {
                        break;
                    }
                    combined[j] = prev;
                    j -= 1;
                }
                combined[j] = key;
            }

            let next_task = AtomicUsize::new(0);
            let combined_slice = &combined[..c_len];
            let first_err_idx = AtomicUsize::new(usize::MAX);
            let first_err: Mutex<Option<ArborError>> = Mutex::new(None);

            pool.broadcast_up_to(eff_threads, |tid, _| {
                if tid >= eff_threads {
                    return;
                }
                loop {
                    let pos = next_task.fetch_add(1, Ordering::Relaxed);
                    if pos >= c_len {
                        break;
                    }
                    let (stripe_id, unit_u8, _) = combined_slice[pos];
                    let unit_id = usize::from(unit_u8);
                    let (unit_opt, s_range, s_indices, s_grads, s_total) = if stripe_id == 0 {
                        (
                            slots_0[unit_id]
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .take(),
                            range_0,
                            indices_0,
                            grads_0,
                            total_0,
                        )
                    } else {
                        (
                            slots_1[unit_id]
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .take(),
                            range_1,
                            indices_1,
                            grads_1,
                            total_1,
                        )
                    };
                    let Some(HistWorkUnit {
                        start,
                        end,
                        base_off,
                        bins: bins_chunk,
                        counts: counts_chunk,
                    }) = unit_opt
                    else {
                        continue;
                    };
                    for &g_u32 in &active_exec_groups[(start as usize)..(end as usize)] {
                        let g = g_u32 as usize;
                        let res = build_exec_group_single_pass(
                            execution_groups[g],
                            columns,
                            col_metas,
                            bundles,
                            bundle_workspaces,
                            layout_feats,
                            base_off,
                            s_range,
                            is_contiguous,
                            s_indices,
                            s_grads,
                            known_sorted,
                            s_total,
                            deterministic,
                            single_det_1buf,
                            bundle_det_1buf,
                            eff_l1d,
                            bins_chunk,
                            counts_chunk,
                        );
                        if let Err(err) = res {
                            let err_key = (usize::from(stripe_id) << 24) | g;
                            if err_key < first_err_idx.fetch_min(err_key, Ordering::Relaxed) {
                                *first_err.lock().unwrap_or_else(|e| e.into_inner()) = Some(err);
                            }
                            return;
                        }
                    }
                }
            });

            if first_err_idx.load(Ordering::Relaxed) != usize::MAX {
                return Err(take_parallel_error(first_err, "build_two_stripe_col_wise"));
            }
        }

        // Merge Stripe 1 (`dst1_*`) into Stripe 0 (`dst0_*`) across all active features (`0`-ULP
        // per-bin addition, L2-resident `<= 256 KiB`).
        for &f in tree_features_slot_ordered {
            let fm = layout_feats[f];
            let off = fm.slot_offset;
            let nb = usize::from(fm.num_bins);
            merge_histograms(
                &mut dst0_bins[off..off + nb],
                &mut dst0_counts[off..off + nb],
                &dst1_bins[off..off + nb],
                &dst1_counts[off..off + nb],
                KernelBackend::Auto,
            )?;
        }
        Ok(())
    }

    /// Zero-allocation 4-stripe `ColWise` build over `(slot, tmp_slot, col_stripe2, col_stripe3)`
    /// exposing `4x` independent `(stripe, execution_group)` work units in a single barrier epoch,
    /// followed by exact ascending `slot += tmp_slot; slot += stripe2; slot += stripe3` merge
    /// (`0`-ULP `1T == NT` and `Unbundled == Lossless EFB`).
    #[allow(clippy::too_many_arguments)]
    fn build_four_stripe_col_wise(
        &mut self,
        slot: usize,
        tmp_slot: usize,
        range: NodeRange,
        buf_tag: u8,
        mids: [usize; 3],
        is_contiguous: bool,
        range_sorted: bool,
        totals: [HistBin; 4],
        single_det_1buf: bool,
        bundle_det_1buf: bool,
        hist_thread_cap: usize,
        dataset: &QuantizedDataset,
        pool: &ThreadPool,
    ) -> Result<()> {
        let leaf_rows = range.len;
        let grad_off = self.active_output_idx * self.n_rows;
        let has_subset = self.train_rows.is_some();
        let eff_contiguous = is_contiguous && !has_subset;
        let eff_sorted = range_sorted && (!has_subset || self.train_rows_sorted);
        let deterministic = self.config.determinism.deterministic;
        let leaf_indices = if has_subset {
            &self.subset_ds_indices[..leaf_rows]
        } else {
            &indices_side(&self.arena.indices, buf_tag)[range.as_range()]
        };
        let ((dst0_bins, dst0_counts), (dst1_bins, dst1_counts)) = self
            .arena
            .histograms
            .get_two_slots_and_counts_mut(slot, tmp_slot)?;
        let dst2_bins = self.col_stripe2_bins.as_mut_slice();
        let dst2_counts = self.col_stripe2_counts.as_mut_slice();
        let dst3_bins = self.col_stripe3_bins.as_mut_slice();
        let dst3_counts = self.col_stripe3_counts.as_mut_slice();

        match self.config.grad_hess_precision {
            GradHessPrecision::F32 => {
                let grads_all = &self.grads.as_slice()[grad_off..grad_off + self.n_rows];
                let leaf_grads = if eff_contiguous {
                    &grads_all[range.as_range()]
                } else {
                    &self.arena.ordered_grads.as_slice()[..leaf_rows]
                };
                Self::build_four_stripe_col_wise_generic(
                    &self.execution_groups,
                    &self.exec_group_spans,
                    &self.exec_group_profiles,
                    &self.active_exec_groups,
                    &self.bundle_workspaces,
                    self.layout.features(),
                    &self.tree_features_slot_ordered,
                    self.n_rows,
                    range,
                    mids,
                    eff_contiguous,
                    eff_sorted,
                    leaf_indices,
                    leaf_grads,
                    totals,
                    deterministic,
                    single_det_1buf,
                    bundle_det_1buf,
                    hist_thread_cap,
                    &self.topology,
                    dataset,
                    [dst0_bins, dst1_bins, dst2_bins, dst3_bins],
                    [dst0_counts, dst1_counts, dst2_counts, dst3_counts],
                    pool,
                )
            }
            GradHessPrecision::F64 => {
                let grads_all = &self.grads_f64.as_slice()[grad_off..grad_off + self.n_rows];
                let leaf_grads = if eff_contiguous {
                    &grads_all[range.as_range()]
                } else {
                    &self.arena.ordered_grads_f64.as_slice()[..leaf_rows]
                };
                Self::build_four_stripe_col_wise_generic(
                    &self.execution_groups,
                    &self.exec_group_spans,
                    &self.exec_group_profiles,
                    &self.active_exec_groups,
                    &self.bundle_workspaces,
                    self.layout.features(),
                    &self.tree_features_slot_ordered,
                    self.n_rows,
                    range,
                    mids,
                    eff_contiguous,
                    eff_sorted,
                    leaf_indices,
                    leaf_grads,
                    totals,
                    deterministic,
                    single_det_1buf,
                    bundle_det_1buf,
                    hist_thread_cap,
                    &self.topology,
                    dataset,
                    [dst0_bins, dst1_bins, dst2_bins, dst3_bins],
                    [dst0_counts, dst1_counts, dst2_counts, dst3_counts],
                    pool,
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_four_stripe_col_wise_generic<G: GbdtGradExt>(
        execution_groups: &[ExecutionGroup],
        exec_group_spans: &[ExecGroupSpan],
        exec_group_profiles: &[ExecGroupCostProfile],
        active_exec_groups: &[u32],
        bundle_workspaces: &[BundleWorkspace],
        layout_feats: &[FeatureHistSlotMeta],
        tree_features_slot_ordered: &[usize],
        total_rows: usize,
        range: NodeRange,
        mids: [usize; 3],
        is_contiguous: bool,
        range_sorted: bool,
        leaf_indices: &[u32],
        leaf_grads: &[G],
        totals: [HistBin; 4],
        deterministic: bool,
        single_det_1buf: bool,
        bundle_det_1buf: bool,
        hist_thread_cap: usize,
        topology: &CpuTopology,
        dataset: &QuantizedDataset,
        dst_bins: [&mut [HistBin]; 4],
        dst_counts: [&mut [u32]; 4],
        pool: &ThreadPool,
    ) -> Result<()> {
        let bounds = [0usize, mids[0], mids[1], mids[2], range.len];
        let s_ranges = [
            NodeRange::new(range.start + bounds[0], bounds[1] - bounds[0]),
            NodeRange::new(range.start + bounds[1], bounds[2] - bounds[1]),
            NodeRange::new(range.start + bounds[2], bounds[3] - bounds[2]),
            NodeRange::new(range.start + bounds[3], bounds[4] - bounds[3]),
        ];
        let s_indices = [
            &leaf_indices[bounds[0]..bounds[1]],
            &leaf_indices[bounds[1]..bounds[2]],
            &leaf_indices[bounds[2]..bounds[3]],
            &leaf_indices[bounds[3]..bounds[4]],
        ];
        let s_grads = [
            &leaf_grads[bounds[0]..bounds[1]],
            &leaf_grads[bounds[1]..bounds[2]],
            &leaf_grads[bounds[2]..bounds[3]],
            &leaf_grads[bounds[3]..bounds[4]],
        ];

        let columns = dataset.columns();
        let col_metas = dataset.column_metas();
        let bundles = dataset.bundles();
        let known_sorted = if range_sorted { Some(true) } else { None };
        let [dst0_bins, dst1_bins, dst2_bins, dst3_bins] = dst_bins;
        let [dst0_counts, dst1_counts, dst2_counts, dst3_counts] = dst_counts;
        let max_t = pool.num_threads().min(hist_thread_cap.max(1));

        if max_t <= 1 {
            let eff_l1d = topology.effective_l1d_per_thread(1);
            let all_bins = [
                &mut *dst0_bins,
                &mut *dst1_bins,
                &mut *dst2_bins,
                &mut *dst3_bins,
            ];
            let all_counts = [
                &mut *dst0_counts,
                &mut *dst1_counts,
                &mut *dst2_counts,
                &mut *dst3_counts,
            ];
            for &g_u32 in active_exec_groups {
                for s in 0..4 {
                    build_exec_group_single_pass(
                        execution_groups[g_u32 as usize],
                        columns,
                        col_metas,
                        bundles,
                        bundle_workspaces,
                        layout_feats,
                        0,
                        s_ranges[s],
                        is_contiguous,
                        s_indices[s],
                        s_grads[s],
                        known_sorted,
                        totals[s],
                        deterministic,
                        single_det_1buf,
                        bundle_det_1buf,
                        eff_l1d,
                        all_bins[s],
                        all_counts[s],
                    )?;
                }
            }
        } else {
            let mut weights = [0usize; 4];
            for &g_u32 in active_exec_groups {
                let prof = &exec_group_profiles[g_u32 as usize];
                for s in 0..4 {
                    weights[s] = weights[s]
                        .saturating_add(prof.estimate_weight(s_ranges[s].len, total_rows));
                }
            }
            let n_active_groups = active_exec_groups.len();
            let stripe_target_threads = max_t.min(n_active_groups).max(1);

            let mut slots_0: [FeatureHistChunkSlot<'_>; MAX_HIST_WORK_UNITS] =
                [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_HIST_WORK_UNITS];
            let mut order_0 = [0u8; MAX_HIST_WORK_UNITS];
            let num_0 = distribute_exec_group_hist_work_units(
                exec_group_spans,
                exec_group_profiles,
                active_exec_groups,
                s_ranges[0].len,
                total_rows,
                weights[0],
                dst0_bins,
                dst0_counts,
                stripe_target_threads,
                &mut slots_0,
                &mut order_0,
            );

            let mut slots_1: [FeatureHistChunkSlot<'_>; MAX_HIST_WORK_UNITS] =
                [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_HIST_WORK_UNITS];
            let mut order_1 = [0u8; MAX_HIST_WORK_UNITS];
            let num_1 = distribute_exec_group_hist_work_units(
                exec_group_spans,
                exec_group_profiles,
                active_exec_groups,
                s_ranges[1].len,
                total_rows,
                weights[1],
                dst1_bins,
                dst1_counts,
                stripe_target_threads,
                &mut slots_1,
                &mut order_1,
            );

            let mut slots_2: [FeatureHistChunkSlot<'_>; MAX_HIST_WORK_UNITS] =
                [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_HIST_WORK_UNITS];
            let mut order_2 = [0u8; MAX_HIST_WORK_UNITS];
            let num_2 = distribute_exec_group_hist_work_units(
                exec_group_spans,
                exec_group_profiles,
                active_exec_groups,
                s_ranges[2].len,
                total_rows,
                weights[2],
                dst2_bins,
                dst2_counts,
                stripe_target_threads,
                &mut slots_2,
                &mut order_2,
            );

            let mut slots_3: [FeatureHistChunkSlot<'_>; MAX_HIST_WORK_UNITS] =
                [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_HIST_WORK_UNITS];
            let mut order_3 = [0u8; MAX_HIST_WORK_UNITS];
            let num_3 = distribute_exec_group_hist_work_units(
                exec_group_spans,
                exec_group_profiles,
                active_exec_groups,
                s_ranges[3].len,
                total_rows,
                weights[3],
                dst3_bins,
                dst3_counts,
                stripe_target_threads,
                &mut slots_3,
                &mut order_3,
            );

            let total_units = num_0 + num_1 + num_2 + num_3;
            let eff_threads = max_t.min(total_units);
            let eff_l1d = topology.effective_l1d_per_thread(eff_threads);
            let max_rank = num_0.max(num_1).max(num_2).max(num_3);
            let mut combined = [(0u8, 0u8); MAX_HIST_WORK_UNITS * 4];
            let mut c_len = 0usize;
            for r in 0..max_rank {
                if r < num_0 {
                    combined[c_len] = (0, order_0[r]);
                    c_len += 1;
                }
                if r < num_1 {
                    combined[c_len] = (1, order_1[r]);
                    c_len += 1;
                }
                if r < num_2 {
                    combined[c_len] = (2, order_2[r]);
                    c_len += 1;
                }
                if r < num_3 {
                    combined[c_len] = (3, order_3[r]);
                    c_len += 1;
                }
            }

            let next_task = AtomicUsize::new(0);
            let combined_slice = &combined[..c_len];
            let first_err_idx = AtomicUsize::new(usize::MAX);
            let first_err: Mutex<Option<ArborError>> = Mutex::new(None);

            pool.broadcast_up_to(eff_threads, |tid, _| {
                if tid >= eff_threads {
                    return;
                }
                loop {
                    let pos = next_task.fetch_add(1, Ordering::Relaxed);
                    if pos >= c_len {
                        break;
                    }
                    let (stripe_id, unit_u8) = combined_slice[pos];
                    let s = usize::from(stripe_id);
                    let unit_id = usize::from(unit_u8);
                    let unit_opt = match stripe_id {
                        0 => slots_0[unit_id]
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .take(),
                        1 => slots_1[unit_id]
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .take(),
                        2 => slots_2[unit_id]
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .take(),
                        _ => slots_3[unit_id]
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .take(),
                    };
                    let Some(HistWorkUnit {
                        start,
                        end,
                        base_off,
                        bins: bins_chunk,
                        counts: counts_chunk,
                    }) = unit_opt
                    else {
                        continue;
                    };
                    for &g_u32 in &active_exec_groups[(start as usize)..(end as usize)] {
                        let g = g_u32 as usize;
                        let res = build_exec_group_single_pass(
                            execution_groups[g],
                            columns,
                            col_metas,
                            bundles,
                            bundle_workspaces,
                            layout_feats,
                            base_off,
                            s_ranges[s],
                            is_contiguous,
                            s_indices[s],
                            s_grads[s],
                            known_sorted,
                            totals[s],
                            deterministic,
                            single_det_1buf,
                            bundle_det_1buf,
                            eff_l1d,
                            bins_chunk,
                            counts_chunk,
                        );
                        if let Err(err) = res {
                            let err_key = (s << 24) | g;
                            if err_key < first_err_idx.fetch_min(err_key, Ordering::Relaxed) {
                                *first_err.lock().unwrap_or_else(|e| e.into_inner()) = Some(err);
                            }
                            return;
                        }
                    }
                }
            });

            if first_err_idx.load(Ordering::Relaxed) != usize::MAX {
                return Err(take_parallel_error(first_err, "build_four_stripe_col_wise"));
            }
        }

        // Strict ascending merge `dst0 += dst1; dst0 += dst2; dst0 += dst3` (`0`-ULP `1T == NT`).
        for &f in tree_features_slot_ordered {
            let fm = layout_feats[f];
            let off = fm.slot_offset;
            let nb = usize::from(fm.num_bins);
            merge_histograms(
                &mut dst0_bins[off..off + nb],
                &mut dst0_counts[off..off + nb],
                &dst1_bins[off..off + nb],
                &dst1_counts[off..off + nb],
                KernelBackend::Auto,
            )?;
            merge_histograms(
                &mut dst0_bins[off..off + nb],
                &mut dst0_counts[off..off + nb],
                &dst2_bins[off..off + nb],
                &dst2_counts[off..off + nb],
                KernelBackend::Auto,
            )?;
            merge_histograms(
                &mut dst0_bins[off..off + nb],
                &mut dst0_counts[off..off + nb],
                &dst3_bins[off..off + nb],
                &dst3_counts[off..off + nb],
                KernelBackend::Auto,
            )?;
        }
        Ok(())
    }

    /// Deterministic multi-block column/bundle-parallel build accumulating
    /// `(((0 + H_0) + H_1) + ...)` per group using 1-buffer deterministic block kernels for
    /// exact `0`-ULP bit identity with [`Self::build_det_multi_block_row_wise`] and unbundled EFB.
    #[allow(clippy::too_many_arguments)]
    fn build_det_multi_block_col_wise(
        &mut self,
        slot: usize,
        range: NodeRange,
        buf_tag: u8,
        is_contiguous: bool,
        num_blocks: usize,
        b_row: usize,
        dataset: &QuantizedDataset,
        pool: &ThreadPool,
    ) -> Result<()> {
        let leaf_rows = range.len;
        let grad_off = self.active_output_idx * self.n_rows;
        let block_totals = &self.block_totals[..num_blocks];
        let has_subset = self.train_rows.is_some();
        let eff_contiguous = is_contiguous && !has_subset;
        let known_sorted = Some(!has_subset || self.train_rows_sorted);
        let leaf_indices = if has_subset {
            &self.subset_ds_indices[..leaf_rows]
        } else {
            &indices_side(&self.arena.indices, buf_tag)[range.as_range()]
        };
        let (dst_bins, dst_counts) = self.arena.histograms.get_slot_and_counts_mut(slot)?;

        match self.config.grad_hess_precision {
            GradHessPrecision::F32 => {
                let grads_all = &self.grads.as_slice()[grad_off..grad_off + self.n_rows];
                let ordered_grads = &self.arena.ordered_grads.as_slice()[..leaf_rows];
                Self::build_det_multi_block_col_wise_generic(
                    &self.execution_groups,
                    &self.exec_group_spans,
                    &self.exec_group_profiles,
                    &self.active_exec_groups,
                    &self.bundle_workspaces,
                    self.layout.features(),
                    self.n_rows,
                    &mut self.arena.thread_scratch,
                    range,
                    eff_contiguous,
                    known_sorted,
                    leaf_indices,
                    grads_all,
                    ordered_grads,
                    block_totals,
                    b_row,
                    dataset,
                    dst_bins,
                    dst_counts,
                    pool,
                )
            }
            GradHessPrecision::F64 => {
                let grads_all = &self.grads_f64.as_slice()[grad_off..grad_off + self.n_rows];
                let ordered_grads = &self.arena.ordered_grads_f64.as_slice()[..leaf_rows];
                Self::build_det_multi_block_col_wise_generic(
                    &self.execution_groups,
                    &self.exec_group_spans,
                    &self.exec_group_profiles,
                    &self.active_exec_groups,
                    &self.bundle_workspaces,
                    self.layout.features(),
                    self.n_rows,
                    &mut self.arena.thread_scratch,
                    range,
                    eff_contiguous,
                    known_sorted,
                    leaf_indices,
                    grads_all,
                    ordered_grads,
                    block_totals,
                    b_row,
                    dataset,
                    dst_bins,
                    dst_counts,
                    pool,
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_det_multi_block_col_wise_generic<G: GbdtGradExt>(
        execution_groups: &[ExecutionGroup],
        exec_group_spans: &[ExecGroupSpan],
        exec_group_profiles: &[ExecGroupCostProfile],
        active_exec_groups: &[u32],
        bundle_workspaces: &[BundleWorkspace],
        layout_feats: &[FeatureHistSlotMeta],
        total_rows: usize,
        thread_scratch: &mut arborsum_core::arena::PerThreadScratch<ThreadBuildScratch>,
        range: NodeRange,
        is_contiguous: bool,
        known_sorted: Option<bool>,
        leaf_indices: &[u32],
        grads_all: &[G],
        ordered_grads: &[G],
        block_totals: &[HistBin],
        b_row: usize,
        dataset: &QuantizedDataset,
        dst_bins: &mut [HistBin],
        dst_counts: &mut [u32],
        pool: &ThreadPool,
    ) -> Result<()> {
        let leaf_rows = range.len;
        let n_active_groups = active_exec_groups.len();
        let mut total_weight = 0usize;
        let mut thread_work = 0usize;
        let grad_bytes = core::mem::size_of::<G>();
        let active_threads = if n_active_groups <= 1 || pool.num_threads() <= 1 {
            1
        } else {
            for &g_u32 in active_exec_groups {
                let prof = &exec_group_profiles[g_u32 as usize];
                total_weight =
                    total_weight.saturating_add(prof.estimate_weight(leaf_rows, total_rows));
                thread_work = thread_work
                    .saturating_add(prof.estimate_thread_work(leaf_rows, total_rows, grad_bytes));
            }
            // Deterministic multi-block does per-block 1-buffer builds + merges (~1.5x single-pass).
            (thread_work.saturating_mul(3) / (2 * HIST_WORK_PER_THREAD))
                .min(pool.num_threads())
                .min(n_active_groups)
        };

        let columns = dataset.columns();
        let col_metas = dataset.column_metas();
        let bundles = dataset.bundles();

        if active_threads <= 1 {
            let scratch0 = thread_scratch
                .get_mut(0)
                .ok_or_else(|| ArborError::InvalidData {
                    context: "build_det_multi_block_col_wise",
                    reason: "missing thread 0 scratch slot".to_string(),
                })?;
            let tmp_bins = scratch0.col_block_hist.as_mut_slice();
            let tmp_counts = scratch0.col_block_counts.as_mut_slice();

            for &g_u32 in active_exec_groups {
                build_exec_group_det_multi_block(
                    execution_groups[g_u32 as usize],
                    columns,
                    col_metas,
                    bundles,
                    bundle_workspaces,
                    layout_feats,
                    0,
                    range,
                    is_contiguous,
                    known_sorted,
                    leaf_indices,
                    grads_all,
                    ordered_grads,
                    block_totals,
                    b_row,
                    tmp_bins,
                    tmp_counts,
                    dst_bins,
                    dst_counts,
                )?;
            }
            return Ok(());
        }

        let mut slots: [FeatureHistChunkSlot<'_>; MAX_HIST_WORK_UNITS] =
            [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_HIST_WORK_UNITS];
        let mut order = [0u8; MAX_HIST_WORK_UNITS];
        let num_units = distribute_exec_group_hist_work_units(
            exec_group_spans,
            exec_group_profiles,
            active_exec_groups,
            leaf_rows,
            total_rows,
            total_weight,
            dst_bins,
            dst_counts,
            active_threads,
            &mut slots,
            &mut order,
        );
        let eff_threads = active_threads.min(num_units);

        let next_task = AtomicUsize::new(0);
        let order_slice = &order[..num_units];
        let first_err_idx = AtomicUsize::new(usize::MAX);
        let first_err: Mutex<Option<ArborError>> = Mutex::new(None);

        thread_scratch.for_each_dynamic(pool, eff_threads, 1, |_tid, scratch, _range| {
            if next_task.load(Ordering::Relaxed) >= num_units {
                return;
            }
            let tmp_bins = scratch.col_block_hist.as_mut_slice();
            let tmp_counts = scratch.col_block_counts.as_mut_slice();

            loop {
                let task_pos = next_task.fetch_add(1, Ordering::Relaxed);
                if task_pos >= num_units {
                    break;
                }
                let unit_id = usize::from(order_slice[task_pos]);
                let Some(HistWorkUnit {
                    start,
                    end,
                    base_off,
                    bins: bins_chunk,
                    counts: counts_chunk,
                }) = slots[unit_id]
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take()
                else {
                    continue;
                };

                for &g_u32 in &active_exec_groups[(start as usize)..(end as usize)] {
                    let g = g_u32 as usize;
                    if let Err(err) = build_exec_group_det_multi_block(
                        execution_groups[g],
                        columns,
                        col_metas,
                        bundles,
                        bundle_workspaces,
                        layout_feats,
                        base_off,
                        range,
                        is_contiguous,
                        known_sorted,
                        leaf_indices,
                        grads_all,
                        ordered_grads,
                        block_totals,
                        b_row,
                        tmp_bins,
                        tmp_counts,
                        bins_chunk,
                        counts_chunk,
                    ) {
                        if g < first_err_idx.fetch_min(g, Ordering::Relaxed) {
                            *first_err.lock().unwrap_or_else(|e| e.into_inner()) = Some(err);
                        }
                        return;
                    }
                }
            }
        })?;

        if first_err_idx.load(Ordering::Relaxed) != usize::MAX {
            return Err(take_parallel_error(
                first_err,
                "build_det_multi_block_col_wise",
            ));
        }
        Ok(())
    }

    /// Wave-deterministic `RowMajorMultiValBin` build accumulating `(((0 + H_0) + H_1) + ...)`
    /// in waves of `T` blocks (`0`-ULP identical across `1T == NT` and `ForceColWise`).
    #[allow(clippy::too_many_arguments)]
    fn build_det_multi_block_row_wise(
        &mut self,
        slot: usize,
        range: NodeRange,
        buf_tag: u8,
        is_contiguous: bool,
        num_blocks: usize,
        b_row: usize,
        pool: &ThreadPool,
    ) -> Result<()> {
        let leaf_rows = range.len;
        let grad_off = self.active_output_idx * self.n_rows;
        let side_indices = indices_side(&self.arena.indices, buf_tag);
        match self.config.grad_hess_precision {
            GradHessPrecision::F32 => {
                let grads_all = &self.grads.as_slice()[grad_off..grad_off + self.n_rows];
                let ordered_grads = &self.arena.ordered_grads.as_slice()[..leaf_rows];
                Self::build_det_multi_block_row_wise_generic(
                    self.row_major_bin.as_ref(),
                    self.all_features_active,
                    &self.active_exec_groups,
                    &self.active_chunk_mask,
                    &self.layout,
                    &self.tree_features_slot_ordered,
                    self.total_active_bins,
                    &self.block_totals[..num_blocks],
                    &mut self.arena.histograms,
                    &mut self.arena.thread_scratch,
                    side_indices,
                    grads_all,
                    ordered_grads,
                    slot,
                    range,
                    is_contiguous,
                    num_blocks,
                    b_row,
                    pool,
                )
            }
            GradHessPrecision::F64 => {
                let grads_all = &self.grads_f64.as_slice()[grad_off..grad_off + self.n_rows];
                let ordered_grads = &self.arena.ordered_grads_f64.as_slice()[..leaf_rows];
                Self::build_det_multi_block_row_wise_generic(
                    self.row_major_bin.as_ref(),
                    self.all_features_active,
                    &self.active_exec_groups,
                    &self.active_chunk_mask,
                    &self.layout,
                    &self.tree_features_slot_ordered,
                    self.total_active_bins,
                    &self.block_totals[..num_blocks],
                    &mut self.arena.histograms,
                    &mut self.arena.thread_scratch,
                    side_indices,
                    grads_all,
                    ordered_grads,
                    slot,
                    range,
                    is_contiguous,
                    num_blocks,
                    b_row,
                    pool,
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_det_multi_block_row_wise_generic<G: GbdtGradExt>(
        row_major_bin: Option<&RowMajorMultiValBin>,
        all_features_active: bool,
        active_exec_groups: &[u32],
        active_chunk_mask: &[u64],
        layout: &LeafHistLayout,
        tree_features_slot_ordered: &[usize],
        total_active_bins: usize,
        block_totals: &[HistBin],
        histograms: &mut HistogramPool,
        thread_scratch: &mut arborsum_core::arena::PerThreadScratch<ThreadBuildScratch>,
        indices_active: &[u32],
        grads_all: &[G],
        ordered_grads: &[G],
        slot: usize,
        range: NodeRange,
        is_contiguous: bool,
        num_blocks: usize,
        b_row: usize,
        pool: &ThreadPool,
    ) -> Result<()> {
        let leaf_rows = range.len;
        let wave_width = pool.num_threads().min(MAX_PARALLEL_SLOTS);
        let rmb = row_major_bin.ok_or_else(|| ArborError::InvalidData {
            context: "build_det_multi_block_row_wise",
            reason: "row-wise mode selected without materialized RowMajorMultiValBin".to_string(),
        })?;
        let (act_groups, act_mask) = if all_features_active {
            (None, None)
        } else {
            (Some(active_exec_groups), Some(active_chunk_mask))
        };
        let leaf_indices = &indices_active[range.as_range()];

        if tree_features_slot_ordered.is_empty() {
            return Ok(());
        }

        let mut wave_start = 0usize;
        while wave_start < num_blocks {
            let wave_len = (num_blocks - wave_start).min(wave_width);
            let overwrite = wave_start == 0;

            // Single-block initial wave (e.g. `1T`): build block 0 directly into `(dst_bins, dst_counts)`
            // with zero intermediate scratch write or merge.
            if wave_len == 1 && overwrite {
                let b_end = b_row.min(leaf_rows);
                let bt = block_totals[0];
                let (dst_bins, dst_counts) = histograms.get_slot_and_counts_mut(slot)?;
                if is_contiguous {
                    G::rmb_build_block_contiguous(
                        rmb,
                        range.start..(range.start + b_end),
                        &grads_all[range.start..range.start + b_end],
                        bt,
                        act_groups,
                        act_mask,
                        dst_bins,
                        dst_counts,
                    )?;
                } else {
                    G::rmb_build_block_indexed(
                        rmb,
                        &leaf_indices[..b_end],
                        &ordered_grads[..b_end],
                        bt,
                        act_groups,
                        act_mask,
                        dst_bins,
                        dst_counts,
                    )?;
                }
                wave_start += 1;
                continue;
            }

            // Epoch 1: Build up to `wave_len` fixed row blocks in parallel into `thread_scratch`.
            if wave_len == 1 {
                let b = wave_start;
                let b_start = b * b_row;
                let b_end = (b_start + b_row).min(leaf_rows);
                let bt = block_totals[b];
                let scratch0 =
                    thread_scratch
                        .get_mut(0)
                        .ok_or_else(|| ArborError::InvalidData {
                            context: "build_det_multi_block_row_wise",
                            reason: "missing thread 0 scratch slot".to_string(),
                        })?;
                let local_bins = scratch0.local_hist.as_mut_slice();
                let local_counts = scratch0.local_counts.as_mut_slice();

                if is_contiguous {
                    G::rmb_build_block_contiguous(
                        rmb,
                        (range.start + b_start)..(range.start + b_end),
                        &grads_all[range.start + b_start..range.start + b_end],
                        bt,
                        act_groups,
                        act_mask,
                        local_bins,
                        local_counts,
                    )?;
                } else {
                    G::rmb_build_block_indexed(
                        rmb,
                        &leaf_indices[b_start..b_end],
                        &ordered_grads[b_start..b_end],
                        bt,
                        act_groups,
                        act_mask,
                        local_bins,
                        local_counts,
                    )?;
                }
            } else {
                let first_err_idx = AtomicUsize::new(usize::MAX);
                let first_err: Mutex<Option<ArborError>> = Mutex::new(None);
                let mut scratch_slots: [ThreadScratchSlot<'_>; MAX_PARALLEL_SLOTS] =
                    [const { Mutex::new(None) }; MAX_PARALLEL_SLOTS];
                for (w_idx, padded_scratch) in thread_scratch
                    .as_padded_mut_slice()
                    .iter_mut()
                    .take(wave_len)
                    .enumerate()
                {
                    *scratch_slots[w_idx]
                        .get_mut()
                        .unwrap_or_else(|e| e.into_inner()) = Some(&mut padded_scratch.value);
                }
                let next_blk = AtomicUsize::new(0);

                pool.broadcast_up_to(wave_len, |_tid, _| {
                    loop {
                        let w_idx = next_blk.fetch_add(1, Ordering::Relaxed);
                        if w_idx >= wave_len {
                            break;
                        }
                        let Some(scratch) = scratch_slots[w_idx]
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .take()
                        else {
                            continue;
                        };
                        let b = wave_start + w_idx;
                        let b_start = b * b_row;
                        let b_end = (b_start + b_row).min(leaf_rows);
                        let bt = block_totals[b];
                        let local_bins = scratch.local_hist.as_mut_slice();
                        let local_counts = scratch.local_counts.as_mut_slice();

                        let res = if is_contiguous {
                            G::rmb_build_block_contiguous(
                                rmb,
                                (range.start + b_start)..(range.start + b_end),
                                &grads_all[range.start + b_start..range.start + b_end],
                                bt,
                                act_groups,
                                act_mask,
                                local_bins,
                                local_counts,
                            )
                        } else {
                            G::rmb_build_block_indexed(
                                rmb,
                                &leaf_indices[b_start..b_end],
                                &ordered_grads[b_start..b_end],
                                bt,
                                act_groups,
                                act_mask,
                                local_bins,
                                local_counts,
                            )
                        };
                        if let Err(err) = res
                            && w_idx < first_err_idx.fetch_min(w_idx, Ordering::Relaxed)
                        {
                            *first_err.lock().unwrap_or_else(|e| e.into_inner()) = Some(err);
                        }
                    }
                });

                if first_err_idx.load(Ordering::Relaxed) != usize::MAX {
                    return Err(take_parallel_error(
                        first_err,
                        "build_det_multi_block_row_wise",
                    ));
                }
            }

            // Epoch 2: Accumulate wave histograms `0..wave_len` in exact ascending order into `slot`.
            let (dst_bins, dst_counts) = histograms.get_slot_and_counts_mut(slot)?;
            let scratches = thread_scratch.as_padded_slice();
            Self::merge_wave_into_slot(
                layout,
                tree_features_slot_ordered,
                total_active_bins,
                dst_bins,
                dst_counts,
                scratches,
                wave_len,
                overwrite,
                pool,
            )?;

            wave_start += wave_len;
        }

        Ok(())
    }

    /// Single-write 4-bin register-tiled deterministic ascending merge of `scratches[0..wave_len]`
    /// covering global bin offset `global_off .. global_off + d_b.len()`.
    ///
    /// When `overwrite == true`, accumulates from `HistBin::zero()` without reading `(d_b, d_c)`.
    /// Preserves bit-for-bit `0`-ULP left-associative summation `(((init + s_0) + s_1) + ...)`
    /// and exact `u32` count overflow detection (`wave_len <= 64`, so `u64` sum cannot wrap).
    #[inline]
    fn merge_wave_bin_range_ascending(
        d_b: &mut [HistBin],
        d_c: &mut [u32],
        scratches: &[arborsum_core::parallel::CachePadded<ThreadBuildScratch>],
        wave_len: usize,
        global_off: usize,
        overwrite: bool,
    ) -> Result<()> {
        let len = d_b.len();
        debug_assert_eq!(len, d_c.len());
        let active_scratches = &scratches[..wave_len];
        let u32_max_u64 = u64::from(u32::MAX);

        let mut i = 0usize;
        while i + 4 <= len {
            let (mut g, mut h, mut c) = if overwrite {
                ([0.0_f64; 4], [0.0_f64; 4], [0u64; 4])
            } else {
                (
                    [
                        d_b[i].sum_grad,
                        d_b[i + 1].sum_grad,
                        d_b[i + 2].sum_grad,
                        d_b[i + 3].sum_grad,
                    ],
                    [
                        d_b[i].sum_hess,
                        d_b[i + 1].sum_hess,
                        d_b[i + 2].sum_hess,
                        d_b[i + 3].sum_hess,
                    ],
                    [
                        u64::from(d_c[i]),
                        u64::from(d_c[i + 1]),
                        u64::from(d_c[i + 2]),
                        u64::from(d_c[i + 3]),
                    ],
                )
            };
            let g_off = global_off + i;
            for s in active_scratches {
                let sb = &s.value.local_hist.as_slice()[g_off..g_off + 4];
                let sc = &s.value.local_counts.as_slice()[g_off..g_off + 4];
                g[0] += sb[0].sum_grad;
                g[1] += sb[1].sum_grad;
                g[2] += sb[2].sum_grad;
                g[3] += sb[3].sum_grad;
                h[0] += sb[0].sum_hess;
                h[1] += sb[1].sum_hess;
                h[2] += sb[2].sum_hess;
                h[3] += sb[3].sum_hess;
                c[0] += u64::from(sc[0]);
                c[1] += u64::from(sc[1]);
                c[2] += u64::from(sc[2]);
                c[3] += u64::from(sc[3]);
            }
            if (c[0] | c[1] | c[2] | c[3]) > u32_max_u64 {
                return Err(ArborError::InvalidData {
                    context: "merge_wave_into_slot",
                    reason: "histogram bin count overflows u32 during wave merge".to_string(),
                });
            }
            d_b[i] = HistBin {
                sum_grad: g[0],
                sum_hess: h[0],
            };
            d_b[i + 1] = HistBin {
                sum_grad: g[1],
                sum_hess: h[1],
            };
            d_b[i + 2] = HistBin {
                sum_grad: g[2],
                sum_hess: h[2],
            };
            d_b[i + 3] = HistBin {
                sum_grad: g[3],
                sum_hess: h[3],
            };
            d_c[i] = c[0] as u32;
            d_c[i + 1] = c[1] as u32;
            d_c[i + 2] = c[2] as u32;
            d_c[i + 3] = c[3] as u32;
            i += 4;
        }

        while i < len {
            let (mut g, mut h, mut c) = if overwrite {
                (0.0_f64, 0.0_f64, 0u64)
            } else {
                (d_b[i].sum_grad, d_b[i].sum_hess, u64::from(d_c[i]))
            };
            let g_idx = global_off + i;
            for s in active_scratches {
                let sb = s.value.local_hist.as_slice()[g_idx];
                let sc = s.value.local_counts.as_slice()[g_idx];
                g += sb.sum_grad;
                h += sb.sum_hess;
                c += u64::from(sc);
            }
            if c > u32_max_u64 {
                return Err(ArborError::InvalidData {
                    context: "merge_wave_into_slot",
                    reason: "histogram bin count overflows u32 during wave merge".to_string(),
                });
            }
            d_b[i] = HistBin {
                sum_grad: g,
                sum_hess: h,
            };
            d_c[i] = c as u32;
            i += 1;
        }

        Ok(())
    }

    /// Merges `scratches[0..wave_len]` in exact ascending `k = 0..wave_len` order across all
    /// active `tree_features` into `(dst_bins, dst_counts)` with zero `unsafe` and zero allocations.
    #[allow(clippy::too_many_arguments)]
    fn merge_wave_into_slot(
        layout: &LeafHistLayout,
        tree_features: &[usize],
        total_active_bins: usize,
        dst_bins: &mut [HistBin],
        dst_counts: &mut [u32],
        scratches: &[arborsum_core::parallel::CachePadded<ThreadBuildScratch>],
        wave_len: usize,
        overwrite: bool,
        pool: &ThreadPool,
    ) -> Result<()> {
        let layout_feats = layout.features();
        let total_merge_ops = total_active_bins.saturating_mul(wave_len);

        if total_merge_ops < PARALLEL_BIN_WORK_THRESHOLD || pool.num_threads() <= 1 {
            for &f in tree_features {
                let fm = layout_feats[f];
                let off = fm.slot_offset;
                let nb = usize::from(fm.num_bins);
                Self::merge_wave_bin_range_ascending(
                    &mut dst_bins[off..off + nb],
                    &mut dst_counts[off..off + nb],
                    scratches,
                    wave_len,
                    off,
                    overwrite,
                )?;
            }
            return Ok(());
        }

        let n_active = tree_features.len();
        if n_active >= 2 {
            // Partition slot-ordered active features directly into balanced contiguous stripes
            // (zero LPT sorting overhead, dynamic claiming for P/E load balance).
            let merge_threads = pool
                .num_threads()
                .min(n_active)
                .min((total_merge_ops / 1_024).max(2));
            let target_units = merge_threads
                .saturating_mul(2)
                .min(n_active)
                .min(MAX_PARALLEL_SLOTS);
            let mut slots: [FeatureHistChunkSlot<'_>; MAX_PARALLEL_SLOTS] =
                [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_PARALLEL_SLOTS];

            let mut num_units = 0usize;
            let mut f_cursor = 0usize;
            let mut rem_bins = total_active_bins;
            let mut slice_base = 0usize;
            let mut rest_bins = dst_bins;
            let mut rest_counts = dst_counts;

            for u in 0..target_units {
                if f_cursor >= n_active {
                    break;
                }
                let rem_units = target_units - u;
                let max_f_end = n_active - (rem_units - 1);
                let f_end = if rem_units == 1 {
                    n_active
                } else {
                    let target_b = (rem_bins / rem_units).max(1);
                    let mut acc_b = 0usize;
                    let mut cur = f_cursor;
                    while cur < max_f_end {
                        acc_b += usize::from(layout_feats[tree_features[cur]].num_bins);
                        cur += 1;
                        if acc_b >= target_b {
                            break;
                        }
                    }
                    rem_bins = rem_bins.saturating_sub(acc_b);
                    cur
                };

                let last_fm = layout_feats[tree_features[f_end - 1]];
                let global_end = last_fm.slot_offset + usize::from(last_fm.num_bins);
                let split_len = global_end - slice_base;
                let (b_head, b_tail) = rest_bins.split_at_mut(split_len);
                let (c_head, c_tail) = rest_counts.split_at_mut(split_len);

                *slots[num_units]
                    .get_mut()
                    .unwrap_or_else(|e| e.into_inner()) = Some(HistWorkUnit {
                    start: f_cursor as u32,
                    end: f_end as u32,
                    base_off: slice_base,
                    bins: b_head,
                    counts: c_head,
                });
                num_units += 1;
                slice_base = global_end;
                rest_bins = b_tail;
                rest_counts = c_tail;
                f_cursor = f_end;
            }

            let eff_threads = merge_threads.min(num_units);
            let next_task = AtomicUsize::new(0);
            let first_err_idx = AtomicUsize::new(usize::MAX);
            let first_err: Mutex<Option<ArborError>> = Mutex::new(None);

            pool.broadcast_up_to(eff_threads, |tid, _| {
                if tid >= eff_threads {
                    return;
                }
                loop {
                    let unit_id = next_task.fetch_add(1, Ordering::Relaxed);
                    if unit_id >= num_units {
                        break;
                    }
                    let Some(HistWorkUnit {
                        start,
                        end,
                        base_off,
                        bins: bins_chunk,
                        counts: counts_chunk,
                    }) = slots[unit_id]
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .take()
                    else {
                        continue;
                    };
                    for &f in &tree_features[(start as usize)..(end as usize)] {
                        let fm = layout_feats[f];
                        let off = fm.slot_offset;
                        let rel_off = off - base_off;
                        let nb = usize::from(fm.num_bins);
                        if let Err(err) = Self::merge_wave_bin_range_ascending(
                            &mut bins_chunk[rel_off..rel_off + nb],
                            &mut counts_chunk[rel_off..rel_off + nb],
                            scratches,
                            wave_len,
                            off,
                            overwrite,
                        ) {
                            if f < first_err_idx.fetch_min(f, Ordering::Relaxed) {
                                *first_err.lock().unwrap_or_else(|e| e.into_inner()) = Some(err);
                            }
                            return;
                        }
                    }
                }
            });

            if first_err_idx.load(Ordering::Relaxed) != usize::MAX {
                return Err(take_parallel_error(first_err, "merge_wave_into_slot"));
            }
            return Ok(());
        }

        // Single huge active feature (`total_merge_ops >= 2048`, e.g. SparseU16): split in 16-bin chunks.
        let f = tree_features[0];
        let fm = layout_feats[f];
        let off = fm.slot_offset;
        let nb = usize::from(fm.num_bins);
        let num_chunks = pool
            .num_threads()
            .saturating_mul(4)
            .min(nb.div_ceil(16))
            .clamp(1, MAX_PARALLEL_SLOTS);
        let mut slots: [BinRangeChunkSlot<'_>; MAX_PARALLEL_SLOTS] =
            [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_PARALLEL_SLOTS];

        let mut rest_b = &mut dst_bins[off..off + nb];
        let mut rest_c = &mut dst_counts[off..off + nb];
        let mut cur = 0usize;
        for (cid, slot) in slots.iter_mut().take(num_chunks).enumerate() {
            let remaining = nb - cur;
            let remaining_parts = num_chunks - cid;
            let len = if remaining_parts == 1 {
                remaining
            } else {
                (remaining / remaining_parts)
                    .div_ceil(16)
                    .saturating_mul(16)
                    .min(remaining)
            };
            let (hb, tb) = rest_b.split_at_mut(len);
            let (hc, tc) = rest_c.split_at_mut(len);
            *slot.get_mut().unwrap_or_else(|e| e.into_inner()) =
                Some((off + cur..off + cur + len, hb, hc));
            cur += len;
            rest_b = tb;
            rest_c = tc;
        }

        let next_chunk = AtomicUsize::new(0);
        let first_err_idx = AtomicUsize::new(usize::MAX);
        let first_err: Mutex<Option<ArborError>> = Mutex::new(None);
        let eff_threads = pool.num_threads().min(num_chunks);
        pool.broadcast_up_to(eff_threads, |tid, _| {
            if tid >= num_chunks {
                return;
            }
            loop {
                let cid = next_chunk.fetch_add(1, Ordering::Relaxed);
                if cid >= num_chunks {
                    break;
                }
                let Some((bin_range, d_b, d_c)) =
                    slots[cid].lock().unwrap_or_else(|e| e.into_inner()).take()
                else {
                    continue;
                };
                if let Err(err) = Self::merge_wave_bin_range_ascending(
                    d_b,
                    d_c,
                    scratches,
                    wave_len,
                    bin_range.start,
                    overwrite,
                ) {
                    if cid < first_err_idx.fetch_min(cid, Ordering::Relaxed) {
                        *first_err.lock().unwrap_or_else(|e| e.into_inner()) = Some(err);
                    }
                    return;
                }
            }
        });

        if first_err_idx.load(Ordering::Relaxed) != usize::MAX {
            return Err(take_parallel_error(first_err, "merge_wave_into_slot"));
        }
        Ok(())
    }

    /// Fuses guarded in-place subtraction `parent_slot -= small_slot` with dual-child split
    /// evaluation for BOTH `smaller_id` (if `smaller_can_split`) and `larger_id` into ONE
    /// lock-free `AtomicUsize`-dispatched feature-parallel epoch.
    ///
    /// Eliminates 2 `ThreadPool` barrier round-trips per internal split and keeps both child
    /// feature histograms hot in L1d during split scanning while preserving exact `0`-ULP
    /// `1T == NT` determinism via total-order `(gain DESC, feature ASC, threshold_bin ASC,
    /// default_left DESC)` reduction and deterministic earliest-feature error reporting.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn subtract_and_find_best_splits(
        &mut self,
        parent_slot: usize,
        small_slot: usize,
        smaller_id: usize,
        larger_id: usize,
        smaller_can_split: bool,
        dataset: &QuantizedDataset,
        tree_rng: &Xoshiro256PlusPlus,
        pool: &ThreadPool,
    ) -> Result<(
        SubtractionStatus,
        Option<(CandidateSplit, bool)>,
        Option<(CandidateSplit, bool)>,
    )> {
        if self.tree_features_slot_ordered.is_empty() {
            return Ok((SubtractionStatus::Exact, None, None));
        }

        let fast_all_feats =
            self.config.colsample_bynode >= 1.0 && !self.interaction_tracker.is_active();
        if !fast_all_feats {
            self.fused_feat_mask.fill(0);
            if smaller_can_split {
                self.sample_features_for_node(smaller_id, tree_rng);
                if self.interaction_tracker.is_active() {
                    let tracker = &self.interaction_tracker;
                    self.node_features
                        .retain(|&f| tracker.is_feature_allowed(smaller_id, f));
                }
                for &f in &self.node_features {
                    self.fused_feat_mask[f] |= 1;
                }
            }
            self.sample_features_for_node(larger_id, tree_rng);
            if self.interaction_tracker.is_active() {
                let tracker = &self.interaction_tracker;
                self.node_features
                    .retain(|&f| tracker.is_feature_allowed(larger_id, f));
            }
            for &f in &self.node_features {
                self.fused_feat_mask[f] |= 2;
            }
        }

        let small_node = self.build_nodes[smaller_id];
        let large_node = self.build_nodes[larger_id];
        let growth = &self.config.growth;
        let reg = &self.effective_reg;
        let cat_params = CategoricalSplitParams::new(reg.min_data_per_group, reg.max_cat_threshold);
        let mono_constraints = &self.monotone_constraints;
        let col_metas = dataset.column_metas();
        let layout_feats = self.layout.features();
        let tree_features = &self.tree_features_slot_ordered;
        let total_active_bins = self.total_active_bins;
        let fused_feat_mask = &self.fused_feat_mask;
        let kernel_backend = self.kernel_backend;

        let n_scans = 1usize + usize::from(smaller_can_split);
        let bounds_constrained =
            !small_node.bounds.is_unconstrained() || !large_node.bounds.is_unconstrained();
        let scan_one = if bounds_constrained {
            self.tree_split_scan_work_one
                .max(total_active_bins.saturating_mul(28))
        } else {
            self.tree_split_scan_work_one
        };
        let est_work_ns = total_active_bins.saturating_add(n_scans.saturating_mul(scan_one));
        let sized_threads = if pool.num_threads() <= 1
            || tree_features.len() <= 1
            || (tree_features.len() < PARALLEL_SPLIT_MIN_FEATURES
                && total_active_bins < PARALLEL_BIN_WORK_THRESHOLD)
        {
            1
        } else {
            (est_work_ns / SPLIT_WORK_NS_PER_THREAD)
                .min(pool.num_threads())
                .min(tree_features.len())
                .min(MAX_PARALLEL_SLOTS)
        };
        let run_parallel = sized_threads > 1;

        let ((p_bins, p_counts), (s_bins, s_counts)) = self
            .arena
            .histograms
            .get_two_slots_and_counts_mut(parent_slot, small_slot)?;

        if !run_parallel {
            let mut needs_recompute = false;
            self.main_split_ws.clear_best_categorical();
            self.main_best_cat_left_bins_large.clear();
            let mut small_best: Option<CandidateSplit> = None;
            let mut small_is_cat = false;
            let mut large_best: Option<CandidateSplit> = None;
            let mut large_is_cat = false;

            for &f in tree_features {
                let fm = layout_feats[f];
                let off = fm.slot_offset;
                let nb = usize::from(fm.num_bins);
                let pb = &mut p_bins[off..off + nb];
                let pc = &mut p_counts[off..off + nb];
                let sb = &s_bins[off..off + nb];
                let sc = &s_counts[off..off + nb];

                let status = subtract_histograms_in_place(pb, pc, sb, sc, KernelBackend::Auto)?;
                if status == SubtractionStatus::NeedsRecompute {
                    needs_recompute = true;
                }

                let meta = &col_metas[f];
                let mono_sign = mono_constraints.get(f).copied().unwrap_or(0);
                let mfb = usize::from(meta.most_freq_bin);

                let eval_small = if fast_all_feats {
                    smaller_can_split
                } else {
                    (fused_feat_mask[f] & 1) != 0
                };
                if eval_small && sc[mfb] != small_node.count {
                    match meta.kind {
                        FeatureKind::Numerical => {
                            if let Some(cand) = evaluate_numerical_feature_split_dispatch(
                                f,
                                meta,
                                sb,
                                sc,
                                small_node.sum,
                                small_node.count,
                                small_node.unshrunk_weight,
                                growth,
                                reg,
                                mono_sign,
                                small_node.bounds,
                                kernel_backend,
                            ) && small_best.as_ref().is_none_or(|b| cand.is_better_than(b))
                            {
                                small_best = Some(cand);
                                small_is_cat = false;
                            }
                        }
                        FeatureKind::Categorical { .. } => {
                            if let Some(cand) = evaluate_categorical_feature_split(
                                f,
                                meta,
                                sb,
                                sc,
                                small_node.sum,
                                small_node.count,
                                small_node.unshrunk_weight,
                                growth,
                                reg,
                                cat_params,
                                mono_sign,
                                small_node.bounds,
                                &mut self.main_split_ws,
                            )? && small_best.as_ref().is_none_or(|b| cand.is_better_than(b))
                            {
                                small_best = Some(cand);
                                small_is_cat = true;
                                self.main_split_ws.save_current_as_best_categorical();
                            }
                        }
                    }
                }

                let eval_large = !needs_recompute
                    && if fast_all_feats {
                        true
                    } else {
                        (fused_feat_mask[f] & 2) != 0
                    };
                if eval_large && pc[mfb] != large_node.count {
                    match meta.kind {
                        FeatureKind::Numerical => {
                            if let Some(cand) = evaluate_numerical_feature_split_dispatch(
                                f,
                                meta,
                                pb,
                                pc,
                                large_node.sum,
                                large_node.count,
                                large_node.unshrunk_weight,
                                growth,
                                reg,
                                mono_sign,
                                large_node.bounds,
                                kernel_backend,
                            ) && large_best.as_ref().is_none_or(|b| cand.is_better_than(b))
                            {
                                large_best = Some(cand);
                                large_is_cat = false;
                            }
                        }
                        FeatureKind::Categorical { .. } => {
                            if let Some(cand) = evaluate_categorical_feature_split(
                                f,
                                meta,
                                pb,
                                pc,
                                large_node.sum,
                                large_node.count,
                                large_node.unshrunk_weight,
                                growth,
                                reg,
                                cat_params,
                                mono_sign,
                                large_node.bounds,
                                &mut self.main_split_ws,
                            )? && large_best.as_ref().is_none_or(|b| cand.is_better_than(b))
                            {
                                large_best = Some(cand);
                                large_is_cat = true;
                                self.main_best_cat_left_bins_large.clear();
                                self.main_best_cat_left_bins_large
                                    .extend_from_slice(self.main_split_ws.cat_left_bins());
                            }
                        }
                    }
                }
            }

            if let Some(cand) = small_best {
                if small_is_cat {
                    let meta = &col_metas[cand.feature];
                    fill_quantized_categorical_bitset_with_missing(
                        self.main_split_ws.best_cat_left_bins(),
                        meta.missing_bin,
                        cand.default_left,
                        meta.num_bins,
                        &mut self.tmp_cat_bitset,
                    );
                    let words = self.tmp_cat_bitset.len();
                    let dst_start = smaller_id * self.max_cat_words;
                    self.node_cat_bitsets[dst_start..dst_start + words]
                        .copy_from_slice(&self.tmp_cat_bitset);
                    self.node_cat_bitset_words[smaller_id] = words as u16;
                } else if self.max_cat_words > 0 {
                    self.node_cat_bitset_words[smaller_id] = 0;
                }
            }

            let sub_status = if needs_recompute {
                SubtractionStatus::NeedsRecompute
            } else {
                if let Some(cand) = large_best {
                    if large_is_cat {
                        let meta = &col_metas[cand.feature];
                        fill_quantized_categorical_bitset_with_missing(
                            &self.main_best_cat_left_bins_large,
                            meta.missing_bin,
                            cand.default_left,
                            meta.num_bins,
                            &mut self.tmp_cat_bitset,
                        );
                        let words = self.tmp_cat_bitset.len();
                        let dst_start = larger_id * self.max_cat_words;
                        self.node_cat_bitsets[dst_start..dst_start + words]
                            .copy_from_slice(&self.tmp_cat_bitset);
                        self.node_cat_bitset_words[larger_id] = words as u16;
                    } else if self.max_cat_words > 0 {
                        self.node_cat_bitset_words[larger_id] = 0;
                    }
                }
                SubtractionStatus::Exact
            };

            return Ok((
                sub_status,
                small_best.map(|c| (c, small_is_cat)),
                if needs_recompute {
                    None
                } else {
                    large_best.map(|c| (c, large_is_cat))
                },
            ));
        }

        let mut slots: [FeatureHistChunkSlot<'_>; MAX_HIST_WORK_UNITS] =
            [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_HIST_WORK_UNITS];
        let mut order = [0u8; MAX_HIST_WORK_UNITS];
        let num_units = distribute_feature_hist_work_units(
            layout_feats,
            tree_features,
            total_active_bins,
            p_bins,
            p_counts,
            sized_threads,
            &mut slots,
            &mut order,
        );
        let active_threads = sized_threads.min(num_units);

        let next_task = AtomicUsize::new(0);
        let order_slice = &order[..num_units];
        let needs_recompute = AtomicBool::new(false);
        let first_sub_err_idx = AtomicUsize::new(usize::MAX);
        let first_sub_err: Mutex<Option<ArborError>> = Mutex::new(None);
        let small_bins_ref: &[HistBin] = s_bins;
        let small_counts_ref: &[u32] = s_counts;

        for sc in self.arena.thread_scratch.iter_mut().take(active_threads) {
            sc.best_split = None;
            sc.best_is_cat = false;
            sc.split_err = None;
            sc.split_err_feat = usize::MAX;
            sc.best_split_large = None;
            sc.best_is_cat_large = false;
            sc.split_err_large = None;
            sc.split_err_feat_large = usize::MAX;
            sc.split_ws.clear_best_categorical();
            sc.best_cat_left_bins_large.clear();
        }

        self.arena.thread_scratch.for_each_dynamic(
            pool,
            active_threads,
            1,
            |_tid, scratch, _range| {
                if next_task.load(Ordering::Relaxed) >= num_units {
                    return;
                }
                let mut local_small_best: Option<CandidateSplit> = scratch.best_split;
                let mut local_small_is_cat = scratch.best_is_cat;
                let mut local_large_best: Option<CandidateSplit> = scratch.best_split_large;
                let mut local_large_is_cat = scratch.best_is_cat_large;

                loop {
                    let task_pos = next_task.fetch_add(1, Ordering::Relaxed);
                    if task_pos >= num_units {
                        break;
                    }
                    let unit_id = usize::from(order_slice[task_pos]);
                    let Some(HistWorkUnit {
                        start,
                        end,
                        base_off,
                        bins: pb_chunk,
                        counts: pc_chunk,
                    }) = slots[unit_id]
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .take()
                    else {
                        continue;
                    };
                    for &f in &tree_features[(start as usize)..(end as usize)] {
                        let fm = layout_feats[f];
                        let off = fm.slot_offset;
                        let rel_off = off - base_off;
                        let nb = usize::from(fm.num_bins);
                        let pb = &mut pb_chunk[rel_off..rel_off + nb];
                        let pc = &mut pc_chunk[rel_off..rel_off + nb];
                        let sb = &small_bins_ref[off..off + nb];
                        let sc = &small_counts_ref[off..off + nb];

                        match subtract_histograms_in_place(pb, pc, sb, sc, KernelBackend::Auto) {
                            Ok(SubtractionStatus::NeedsRecompute) => {
                                needs_recompute.store(true, Ordering::Relaxed);
                            }
                            Ok(SubtractionStatus::Exact) => {}
                            Err(err) => {
                                if f < first_sub_err_idx.fetch_min(f, Ordering::Relaxed) {
                                    *first_sub_err.lock().unwrap_or_else(|e| e.into_inner()) =
                                        Some(err);
                                }
                                return;
                            }
                        }

                        let meta = &col_metas[f];
                        let mono_sign = mono_constraints.get(f).copied().unwrap_or(0);
                        let mfb = usize::from(meta.most_freq_bin);

                        let eval_small = if fast_all_feats {
                            smaller_can_split
                        } else {
                            (fused_feat_mask[f] & 1) != 0
                        };
                        if eval_small && sc[mfb] != small_node.count {
                            match meta.kind {
                                FeatureKind::Numerical => {
                                    if let Some(cand) = evaluate_numerical_feature_split_dispatch(
                                        f,
                                        meta,
                                        sb,
                                        sc,
                                        small_node.sum,
                                        small_node.count,
                                        small_node.unshrunk_weight,
                                        growth,
                                        reg,
                                        mono_sign,
                                        small_node.bounds,
                                        kernel_backend,
                                    ) && local_small_best
                                        .as_ref()
                                        .is_none_or(|b| cand.is_better_than(b))
                                    {
                                        local_small_best = Some(cand);
                                        local_small_is_cat = false;
                                    }
                                }
                                FeatureKind::Categorical { .. } => {
                                    match evaluate_categorical_feature_split(
                                        f,
                                        meta,
                                        sb,
                                        sc,
                                        small_node.sum,
                                        small_node.count,
                                        small_node.unshrunk_weight,
                                        growth,
                                        reg,
                                        cat_params,
                                        mono_sign,
                                        small_node.bounds,
                                        &mut scratch.split_ws,
                                    ) {
                                        Ok(Some(cand))
                                            if local_small_best
                                                .as_ref()
                                                .is_none_or(|b| cand.is_better_than(b)) =>
                                        {
                                            local_small_best = Some(cand);
                                            local_small_is_cat = true;
                                            scratch.split_ws.save_current_as_best_categorical();
                                        }
                                        Ok(_) => {}
                                        Err(err) => {
                                            if f < scratch.split_err_feat {
                                                scratch.split_err_feat = f;
                                                scratch.split_err = Some(err);
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        let eval_large = !needs_recompute.load(Ordering::Relaxed)
                            && if fast_all_feats {
                                true
                            } else {
                                (fused_feat_mask[f] & 2) != 0
                            };
                        if eval_large && pc[mfb] != large_node.count {
                            match meta.kind {
                                FeatureKind::Numerical => {
                                    if let Some(cand) = evaluate_numerical_feature_split_dispatch(
                                        f,
                                        meta,
                                        pb,
                                        pc,
                                        large_node.sum,
                                        large_node.count,
                                        large_node.unshrunk_weight,
                                        growth,
                                        reg,
                                        mono_sign,
                                        large_node.bounds,
                                        kernel_backend,
                                    ) && local_large_best
                                        .as_ref()
                                        .is_none_or(|b| cand.is_better_than(b))
                                    {
                                        local_large_best = Some(cand);
                                        local_large_is_cat = false;
                                    }
                                }
                                FeatureKind::Categorical { .. } => {
                                    match evaluate_categorical_feature_split(
                                        f,
                                        meta,
                                        pb,
                                        pc,
                                        large_node.sum,
                                        large_node.count,
                                        large_node.unshrunk_weight,
                                        growth,
                                        reg,
                                        cat_params,
                                        mono_sign,
                                        large_node.bounds,
                                        &mut scratch.split_ws,
                                    ) {
                                        Ok(Some(cand))
                                            if local_large_best
                                                .as_ref()
                                                .is_none_or(|b| cand.is_better_than(b)) =>
                                        {
                                            local_large_best = Some(cand);
                                            local_large_is_cat = true;
                                            scratch.best_cat_left_bins_large.clear();
                                            scratch.best_cat_left_bins_large.extend_from_slice(
                                                scratch.split_ws.cat_left_bins(),
                                            );
                                        }
                                        Ok(_) => {}
                                        Err(err) => {
                                            if f < scratch.split_err_feat_large {
                                                scratch.split_err_feat_large = f;
                                                scratch.split_err_large = Some(err);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                scratch.best_split = local_small_best;
                scratch.best_is_cat = local_small_is_cat;
                scratch.best_split_large = local_large_best;
                scratch.best_is_cat_large = local_large_is_cat;
            },
        )?;

        if first_sub_err_idx.load(Ordering::Relaxed) != usize::MAX {
            return Err(take_parallel_error(
                first_sub_err,
                "subtract_and_find_best_splits",
            ));
        }

        let recompute = needs_recompute.load(Ordering::Relaxed);

        let mut earliest_small_err_feat = usize::MAX;
        let mut earliest_small_err: Option<ArborError> = None;
        let mut earliest_large_err_feat = usize::MAX;
        let mut earliest_large_err: Option<ArborError> = None;
        for scratch in self.arena.thread_scratch.iter_mut().take(active_threads) {
            if let Some(err) = scratch.split_err.take()
                && scratch.split_err_feat < earliest_small_err_feat
            {
                earliest_small_err_feat = scratch.split_err_feat;
                earliest_small_err = Some(err);
            }
            if let Some(err) = scratch.split_err_large.take()
                && !recompute
                && scratch.split_err_feat_large < earliest_large_err_feat
            {
                earliest_large_err_feat = scratch.split_err_feat_large;
                earliest_large_err = Some(err);
            }
        }
        if smaller_id < larger_id {
            if let Some(err) = earliest_small_err {
                return Err(err);
            }
            if let Some(err) = earliest_large_err {
                return Err(err);
            }
        } else {
            if let Some(err) = earliest_large_err {
                return Err(err);
            }
            if let Some(err) = earliest_small_err {
                return Err(err);
            }
        }

        let mut small_best: Option<CandidateSplit> = None;
        let mut small_is_cat = false;
        let mut small_best_tid = 0usize;
        let mut large_best: Option<CandidateSplit> = None;
        let mut large_is_cat = false;
        let mut large_best_tid = 0usize;

        for (tid, scratch) in self
            .arena
            .thread_scratch
            .iter()
            .take(active_threads)
            .enumerate()
        {
            if let Some(cand) = scratch.best_split
                && small_best.as_ref().is_none_or(|b| cand.is_better_than(b))
            {
                small_best = Some(cand);
                small_is_cat = scratch.best_is_cat;
                small_best_tid = tid;
            }
            if !recompute
                && let Some(cand) = scratch.best_split_large
                && large_best.as_ref().is_none_or(|b| cand.is_better_than(b))
            {
                large_best = Some(cand);
                large_is_cat = scratch.best_is_cat_large;
                large_best_tid = tid;
            }
        }

        if let Some(cand) = small_best {
            if small_is_cat {
                let winning_scratch =
                    self.arena
                        .thread_scratch
                        .get(small_best_tid)
                        .ok_or_else(|| ArborError::InvalidData {
                            context: "GbdtWorkspace::subtract_and_find_best_splits",
                            reason: format!(
                                "missing thread scratch for winning thread {small_best_tid}"
                            ),
                        })?;
                let meta = &col_metas[cand.feature];
                fill_quantized_categorical_bitset_with_missing(
                    winning_scratch.split_ws.best_cat_left_bins(),
                    meta.missing_bin,
                    cand.default_left,
                    meta.num_bins,
                    &mut self.tmp_cat_bitset,
                );
                let words = self.tmp_cat_bitset.len();
                let dst_start = smaller_id * self.max_cat_words;
                self.node_cat_bitsets[dst_start..dst_start + words]
                    .copy_from_slice(&self.tmp_cat_bitset);
                self.node_cat_bitset_words[smaller_id] = words as u16;
            } else if self.max_cat_words > 0 {
                self.node_cat_bitset_words[smaller_id] = 0;
            }
        }

        if !recompute && let Some(cand) = large_best {
            if large_is_cat {
                let winning_scratch =
                    self.arena
                        .thread_scratch
                        .get(large_best_tid)
                        .ok_or_else(|| ArborError::InvalidData {
                            context: "GbdtWorkspace::subtract_and_find_best_splits",
                            reason: format!(
                                "missing thread scratch for winning thread {large_best_tid}"
                            ),
                        })?;
                let meta = &col_metas[cand.feature];
                fill_quantized_categorical_bitset_with_missing(
                    &winning_scratch.best_cat_left_bins_large,
                    meta.missing_bin,
                    cand.default_left,
                    meta.num_bins,
                    &mut self.tmp_cat_bitset,
                );
                let words = self.tmp_cat_bitset.len();
                let dst_start = larger_id * self.max_cat_words;
                self.node_cat_bitsets[dst_start..dst_start + words]
                    .copy_from_slice(&self.tmp_cat_bitset);
                self.node_cat_bitset_words[larger_id] = words as u16;
            } else if self.max_cat_words > 0 {
                self.node_cat_bitset_words[larger_id] = 0;
            }
        }

        Ok((
            if recompute {
                SubtractionStatus::NeedsRecompute
            } else {
                SubtractionStatus::Exact
            },
            small_best.map(|c| (c, small_is_cat)),
            if recompute {
                None
            } else {
                large_best.map(|c| (c, large_is_cat))
            },
        ))
    }

    /// Evaluates candidate splits across `node_features` (after `colsample_bynode` and optional
    /// `interaction_constraints`) across both numerical and Fisher categorical columns in parallel
    /// with strict total-order tie-breaking (`1T == NT` bit-identical, zero heap allocations).
    ///
    /// When the winning split is categorical, saves its quantized left-bitset (with missing-bin
    /// direction folded) into `self.node_cat_bitsets[build_node_id * max_cat_words ..]` and
    /// returns `Ok(Some((cand, true)))`.
    fn find_best_split(
        &mut self,
        build_node_id: usize,
        slot: usize,
        dataset: &QuantizedDataset,
        tree_rng: &Xoshiro256PlusPlus,
        pool: &ThreadPool,
    ) -> Result<Option<(CandidateSplit, bool)>> {
        self.sample_features_for_node(build_node_id, tree_rng);
        if self.interaction_tracker.is_active() {
            let tracker = &self.interaction_tracker;
            self.node_features
                .retain(|&f| tracker.is_feature_allowed(build_node_id, f));
        }
        let n_node_feats = self.node_features.len();
        if n_node_feats == 0 {
            return Ok(None);
        }

        let node = self.build_nodes[build_node_id];
        let parent_sum = node.sum;
        let parent_count = node.count;
        let parent_weight = node.unshrunk_weight;
        let parent_bounds = node.bounds;
        let growth = &self.config.growth;
        let reg = &self.effective_reg;
        let cat_params = CategoricalSplitParams::new(reg.min_data_per_group, reg.max_cat_threshold);
        let mono_constraints = &self.monotone_constraints;
        let col_metas = dataset.column_metas();
        let layout_feats = self.layout.features();
        let node_features = &self.node_features;
        let kernel_backend = self.kernel_backend;

        let active_threads = if n_node_feats < PARALLEL_SPLIT_MIN_FEATURES
            || pool.num_threads() <= 1
        {
            1
        } else {
            let est_work_ns = if n_node_feats == self.tree_features.len() {
                if parent_bounds.is_unconstrained() {
                    self.tree_split_scan_work_one
                } else {
                    self.tree_split_scan_work_one
                        .max(self.total_active_bins.saturating_mul(28))
                }
            } else {
                let base_num_fast = reg.reg_alpha == 0.0
                    && reg.max_delta_step.is_none()
                    && reg.path_smooth == 0.0
                    && parent_bounds.is_unconstrained();
                let base_num_step_fast = reg.reg_alpha == 0.0
                    && reg.max_delta_step.is_some()
                    && reg.path_smooth == 0.0
                    && parent_bounds.is_unconstrained();
                let mut w = 0usize;
                for &f in node_features {
                    let nb = usize::from(layout_feats[f].num_bins);
                    let meta = &col_metas[f];
                    let mono_sign = mono_constraints.get(f).copied().unwrap_or(0);
                    let fw = match meta.kind {
                        FeatureKind::Numerical => {
                            if base_num_fast && !meta.has_missing && mono_sign == 0 {
                                nb.saturating_mul(2)
                            } else if base_num_step_fast && !meta.has_missing && mono_sign == 0 {
                                nb.saturating_mul(5)
                            } else {
                                nb.saturating_mul(28)
                            }
                        }
                        FeatureKind::Categorical { .. } => {
                            nb.saturating_mul(48).saturating_add(256)
                        }
                    };
                    w = w.saturating_add(fw);
                }
                w
            };
            (est_work_ns / SPLIT_WORK_NS_PER_THREAD)
                .min(pool.num_threads())
                .min(n_node_feats)
                .min(MAX_PARALLEL_SLOTS)
        };

        if active_threads <= 1 {
            let (slot_bins, slot_counts) = self.arena.histograms.get_slot_and_counts(slot)?;
            self.main_split_ws.clear_best_categorical();
            let mut best: Option<CandidateSplit> = None;
            let mut best_is_cat = false;

            for &f in node_features {
                let fm = layout_feats[f];
                let off = fm.slot_offset;
                let nb = usize::from(fm.num_bins);
                let meta = &col_metas[f];
                let feat_counts = &slot_counts[off..off + nb];
                if feat_counts[usize::from(meta.most_freq_bin)] == parent_count {
                    // O(1) constant-leaf skip: all samples in this leaf occupy `most_freq_bin`,
                    // so every other bin has count 0 and no split satisfies min_child_samples >= 1.
                    continue;
                }
                let mono_sign = mono_constraints.get(f).copied().unwrap_or(0);
                match meta.kind {
                    FeatureKind::Numerical => {
                        if let Some(cand) = evaluate_numerical_feature_split_dispatch(
                            f,
                            meta,
                            &slot_bins[off..off + nb],
                            feat_counts,
                            parent_sum,
                            parent_count,
                            parent_weight,
                            growth,
                            reg,
                            mono_sign,
                            parent_bounds,
                            kernel_backend,
                        ) && best.as_ref().is_none_or(|b| cand.is_better_than(b))
                        {
                            best = Some(cand);
                            best_is_cat = false;
                        }
                    }
                    FeatureKind::Categorical { .. } => {
                        if let Some(cand) = evaluate_categorical_feature_split(
                            f,
                            meta,
                            &slot_bins[off..off + nb],
                            feat_counts,
                            parent_sum,
                            parent_count,
                            parent_weight,
                            growth,
                            reg,
                            cat_params,
                            mono_sign,
                            parent_bounds,
                            &mut self.main_split_ws,
                        )? && best.as_ref().is_none_or(|b| cand.is_better_than(b))
                        {
                            best = Some(cand);
                            best_is_cat = true;
                            self.main_split_ws.save_current_as_best_categorical();
                        }
                    }
                }
            }

            if let Some(cand) = best {
                if best_is_cat {
                    let meta = &col_metas[cand.feature];
                    fill_quantized_categorical_bitset_with_missing(
                        self.main_split_ws.best_cat_left_bins(),
                        meta.missing_bin,
                        cand.default_left,
                        meta.num_bins,
                        &mut self.tmp_cat_bitset,
                    );
                    let words = self.tmp_cat_bitset.len();
                    let dst_start = build_node_id * self.max_cat_words;
                    self.node_cat_bitsets[dst_start..dst_start + words]
                        .copy_from_slice(&self.tmp_cat_bitset);
                    self.node_cat_bitset_words[build_node_id] = words as u16;
                } else if self.max_cat_words > 0 {
                    self.node_cat_bitset_words[build_node_id] = 0;
                }
                return Ok(Some((cand, best_is_cat)));
            }
            return Ok(None);
        }

        let (slot_bins, slot_counts) = self.arena.histograms.get_slot_and_counts(slot)?;
        let chunk_size = (n_node_feats / active_threads.saturating_mul(4)).clamp(1, 16);
        let next_feat = AtomicUsize::new(0);
        let first_err_feat = AtomicUsize::new(usize::MAX);

        for sc in self.arena.thread_scratch.iter_mut().take(active_threads) {
            sc.best_split = None;
            sc.best_is_cat = false;
            sc.split_err = None;
            sc.split_err_feat = usize::MAX;
            sc.split_ws.clear_best_categorical();
        }

        self.arena.thread_scratch.for_each_dynamic(
            pool,
            active_threads,
            1,
            |_tid, scratch, _range| {
                if next_feat.load(Ordering::Relaxed) >= n_node_feats {
                    return;
                }
                let mut local_best: Option<CandidateSplit> = scratch.best_split;
                let mut local_is_cat = scratch.best_is_cat;

                loop {
                    let start = next_feat.fetch_add(chunk_size, Ordering::Relaxed);
                    if start >= n_node_feats {
                        break;
                    }
                    let end = (start + chunk_size).min(n_node_feats);
                    for &f in &node_features[start..end] {
                        if f >= first_err_feat.load(Ordering::Relaxed) {
                            break;
                        }
                        let fm = layout_feats[f];
                        let off = fm.slot_offset;
                        let nb = usize::from(fm.num_bins);
                        let meta = &col_metas[f];
                        let feat_counts = &slot_counts[off..off + nb];
                        if feat_counts[usize::from(meta.most_freq_bin)] == parent_count {
                            // O(1) constant-leaf skip: all leaf samples sit in `most_freq_bin`.
                            continue;
                        }
                        let mono_sign = mono_constraints.get(f).copied().unwrap_or(0);
                        match meta.kind {
                            FeatureKind::Numerical => {
                                if let Some(cand) = evaluate_numerical_feature_split_dispatch(
                                    f,
                                    meta,
                                    &slot_bins[off..off + nb],
                                    feat_counts,
                                    parent_sum,
                                    parent_count,
                                    parent_weight,
                                    growth,
                                    reg,
                                    mono_sign,
                                    parent_bounds,
                                    kernel_backend,
                                ) && local_best.as_ref().is_none_or(|b| cand.is_better_than(b))
                                {
                                    local_best = Some(cand);
                                    local_is_cat = false;
                                }
                            }
                            FeatureKind::Categorical { .. } => {
                                match evaluate_categorical_feature_split(
                                    f,
                                    meta,
                                    &slot_bins[off..off + nb],
                                    feat_counts,
                                    parent_sum,
                                    parent_count,
                                    parent_weight,
                                    growth,
                                    reg,
                                    cat_params,
                                    mono_sign,
                                    parent_bounds,
                                    &mut scratch.split_ws,
                                ) {
                                    Ok(Some(cand))
                                        if local_best
                                            .as_ref()
                                            .is_none_or(|b| cand.is_better_than(b)) =>
                                    {
                                        local_best = Some(cand);
                                        local_is_cat = true;
                                        scratch.split_ws.save_current_as_best_categorical();
                                    }
                                    Ok(_) => {}
                                    Err(err) => {
                                        first_err_feat.fetch_min(f, Ordering::Relaxed);
                                        if f < scratch.split_err_feat {
                                            scratch.split_err_feat = f;
                                            scratch.split_err = Some(err);
                                        }
                                        return;
                                    }
                                }
                            }
                        }
                    }
                }
                scratch.best_split = local_best;
                scratch.best_is_cat = local_is_cat;
            },
        )?;

        let mut earliest_err_feat = usize::MAX;
        let mut earliest_err: Option<ArborError> = None;
        for scratch in self.arena.thread_scratch.iter_mut().take(active_threads) {
            if let Some(err) = scratch.split_err.take()
                && scratch.split_err_feat < earliest_err_feat
            {
                earliest_err_feat = scratch.split_err_feat;
                earliest_err = Some(err);
            }
        }
        if let Some(err) = earliest_err {
            return Err(err);
        }

        let mut best: Option<CandidateSplit> = None;
        let mut best_is_cat = false;
        let mut best_tid = 0usize;
        for (tid, scratch) in self
            .arena
            .thread_scratch
            .iter()
            .take(active_threads)
            .enumerate()
        {
            if let Some(cand) = scratch.best_split
                && best.as_ref().is_none_or(|b| cand.is_better_than(b))
            {
                best = Some(cand);
                best_is_cat = scratch.best_is_cat;
                best_tid = tid;
            }
        }

        if let Some(cand) = best {
            if best_is_cat {
                let winning_scratch = self.arena.thread_scratch.get(best_tid).ok_or_else(|| {
                    ArborError::InvalidData {
                        context: "GbdtWorkspace::find_best_split",
                        reason: format!("missing thread scratch for winning thread {best_tid}"),
                    }
                })?;
                let meta = &col_metas[cand.feature];
                fill_quantized_categorical_bitset_with_missing(
                    winning_scratch.split_ws.best_cat_left_bins(),
                    meta.missing_bin,
                    cand.default_left,
                    meta.num_bins,
                    &mut self.tmp_cat_bitset,
                );
                let words = self.tmp_cat_bitset.len();
                let dst_start = build_node_id * self.max_cat_words;
                self.node_cat_bitsets[dst_start..dst_start + words]
                    .copy_from_slice(&self.tmp_cat_bitset);
                self.node_cat_bitset_words[build_node_id] = words as u16;
            } else if self.max_cat_words > 0 {
                self.node_cat_bitset_words[build_node_id] = 0;
            }
            Ok(Some((cand, best_is_cat)))
        } else {
            Ok(None)
        }
    }

    /// Compiles `self.build_nodes` into BFS topological order inside `out` and `self.quant_nodes`,
    /// encoding complement-aware categorical bitsets into `out.cat_bitsets`, scaling leaf weights
    /// & `TreeNodeStat::base_value` by `learning_rate` (canonicalizing `-0.0`), and updating
    /// cumulative split / gain feature importances with zero allocations.
    fn compile_bfs_into_buffer(
        &mut self,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        out: &mut CompiledTreeBuffer,
    ) -> Result<()> {
        let n_nodes = self.build_nodes.len();
        self.bfs_order.clear();
        self.quant_nodes.clear();
        self.quant_cat_bitsets.clear();
        out.nodes.clear();
        out.stats.clear();
        out.cat_bitsets.clear();
        out.leaf_vector_dim = 1;
        out.leaf_values.clear();

        self.bfs_order.push(0);
        self.bfs_remap[0] = 0;
        let mut next_bfs_idx = 1u32;

        let mut cursor = 0usize;
        while cursor < self.bfs_order.len() {
            let b_id = self.bfs_order[cursor];
            let b_node = self.build_nodes[b_id];
            if !b_node.is_leaf() {
                let lb = b_node.left_child as usize;
                let rb = b_node.right_child as usize;
                self.bfs_remap[lb] = next_bfs_idx;
                self.bfs_order.push(lb);
                next_bfs_idx += 1;
                self.bfs_remap[rb] = next_bfs_idx;
                self.bfs_order.push(rb);
                next_bfs_idx += 1;
            }
            cursor += 1;
        }
        debug_assert_eq!(self.bfs_order.len(), n_nodes);

        let lr = self.current_tree_shrinkage();
        let mut next_leaf_id = 0u32;
        let mut max_depth = 0u32;

        for &b_id in &self.bfs_order {
            let b_node = self.build_nodes[b_id];
            if b_node.depth > max_depth {
                max_depth = b_node.depth;
            }
            let depth_u8 = b_node.depth.min(u32::from(u8::MAX)) as u8;
            let parent_bfs = if b_node.parent_build_id == LEAF_NODE_INDEX {
                LEAF_NODE_INDEX
            } else {
                self.bfs_remap[b_node.parent_build_id as usize]
            };
            let shrunk_base = canonicalize_zero(b_node.unshrunk_weight * lr);
            if !shrunk_base.is_finite() {
                return Err(ArborError::InvalidFloat {
                    context: "GbdtWorkspace::compile_bfs_into_buffer",
                    index: b_id,
                    value: shrunk_base,
                });
            }

            if b_node.is_leaf() {
                let leaf_id = next_leaf_id;
                next_leaf_id += 1;
                out.nodes
                    .push(TreeNode::leaf(shrunk_base, leaf_id, depth_u8));
                out.stats.push(TreeNodeStat {
                    sum_hess: b_node.sum.sum_hess.max(0.0),
                    base_value: shrunk_base,
                    split_gain: 0.0,
                    sample_count: b_node.count,
                    parent: parent_bfs,
                });
                self.quant_nodes.push(QuantTreeNode {
                    feature: 0,
                    threshold_bin: 0,
                    missing_bin: None,
                    default_left: false,
                    is_leaf: true,
                    is_categorical: false,
                    cat_bitset_offset: 0,
                    cat_bitset_words: 0,
                    left_child: LEAF_NODE_INDEX,
                    right_child: LEAF_NODE_INDEX,
                    shrunk_leaf_value: shrunk_base,
                });
            } else {
                let feat = b_node.split_feature as usize;
                let left_bfs = self.bfs_remap[b_node.left_child as usize];
                let right_bfs = self.bfs_remap[b_node.right_child as usize];
                let mapper = &mappers[feat];
                let missing_bin = dataset.column_meta(feat)?.missing_bin;

                if b_node.split_is_categorical {
                    let BinMapperKind::Categorical(cat_mapper) = mapper.kind() else {
                        return Err(ArborError::InvalidData {
                            context: "GbdtWorkspace::compile_bfs_into_buffer",
                            reason: format!("feature {feat} missing CategoricalBinMapper"),
                        });
                    };
                    let words = usize::from(self.node_cat_bitset_words[b_id]);
                    let bs_start = b_id * self.max_cat_words;
                    let quant_bs = &self.node_cat_bitsets[bs_start..bs_start + words];

                    let (cat_offset, cat_words) = encode_raw_categorical_bitset(
                        cat_mapper.bin_to_category(),
                        quant_bs,
                        b_node.split_default_left,
                        &mut out.cat_bitsets,
                    )?;
                    out.nodes.push(TreeNode::categorical_split(
                        b_node.split_feature,
                        cat_offset,
                        cat_words,
                        left_bfs,
                        right_bfs,
                        b_node.split_default_left,
                        depth_u8,
                    ));

                    let q_off = self.quant_cat_bitsets.len() as u32;
                    self.quant_cat_bitsets.extend_from_slice(quant_bs);
                    self.quant_nodes.push(QuantTreeNode {
                        feature: b_node.split_feature,
                        threshold_bin: 0,
                        missing_bin,
                        default_left: b_node.split_default_left,
                        is_leaf: false,
                        is_categorical: true,
                        cat_bitset_offset: q_off,
                        cat_bitset_words: words as u16,
                        left_child: left_bfs,
                        right_child: right_bfs,
                        shrunk_leaf_value: 0.0,
                    });
                } else {
                    let ubs =
                        mapper
                            .numerical_upper_bounds()
                            .ok_or_else(|| ArborError::InvalidData {
                                context: "GbdtWorkspace::compile_bfs_into_buffer",
                                reason: format!("feature {feat} missing numerical upper_bounds"),
                            })?;
                    let threshold = ubs
                        .get(usize::from(b_node.split_threshold_bin))
                        .copied()
                        .ok_or_else(|| ArborError::InvalidData {
                            context: "GbdtWorkspace::compile_bfs_into_buffer",
                            reason: format!(
                                "threshold_bin {} out of bounds for feature {feat} (len={})",
                                b_node.split_threshold_bin,
                                ubs.len()
                            ),
                        })?;

                    out.nodes.push(TreeNode::numerical_split(
                        b_node.split_feature,
                        threshold,
                        left_bfs,
                        right_bfs,
                        b_node.split_default_left,
                        depth_u8,
                    ));
                    self.quant_nodes.push(QuantTreeNode {
                        feature: b_node.split_feature,
                        threshold_bin: b_node.split_threshold_bin,
                        missing_bin,
                        default_left: b_node.split_default_left,
                        is_leaf: false,
                        is_categorical: false,
                        cat_bitset_offset: 0,
                        cat_bitset_words: 0,
                        left_child: left_bfs,
                        right_child: right_bfs,
                        shrunk_leaf_value: 0.0,
                    });
                }

                out.stats.push(TreeNodeStat {
                    sum_hess: b_node.sum.sum_hess.max(0.0),
                    base_value: shrunk_base,
                    split_gain: b_node.split_gain.max(0.0),
                    sample_count: b_node.count,
                    parent: parent_bfs,
                });

                self.feature_split_counts[feat] += 1;
                self.feature_gain_sums[feat] += b_node.split_gain;
            }
        }

        out.num_leaves = next_leaf_id;
        out.max_depth = max_depth;
        Ok(())
    }

    /// Updates training raw scores (`self.scores`, or `rf_tree_sum` + running average for
    /// [`BoostingType::Rf`], or DART history + rescaling for [`BoostingType::Dart`]) with zero
    /// heap allocations.
    fn update_scores_after_tree(
        &mut self,
        iter_idx: usize,
        output_idx: usize,
        bag_rows: usize,
        dataset: &QuantizedDataset,
        pool: &ThreadPool,
    ) -> Result<()> {
        let lr = self.current_tree_shrinkage();
        let k = self.num_outputs;

        match self.config.boosting {
            BoostingType::Gbdt => {
                Self::accumulate_current_tree_into_scores(
                    &self.build_nodes,
                    &self.quant_nodes,
                    &self.quant_cat_bitsets,
                    &self.arena.indices,
                    self.train_rows.as_deref(),
                    self.scores.as_mut_slice(),
                    self.n_rows,
                    k,
                    output_idx,
                    bag_rows,
                    lr,
                    dataset,
                    pool,
                )?;
            }
            BoostingType::Rf => {
                Self::accumulate_current_tree_into_scores(
                    &self.build_nodes,
                    &self.quant_nodes,
                    &self.quant_cat_bitsets,
                    &self.arena.indices,
                    self.train_rows.as_deref(),
                    self.rf_tree_sum.as_mut_slice(),
                    self.n_rows,
                    k,
                    output_idx,
                    bag_rows,
                    lr,
                    dataset,
                    pool,
                )?;
                let m = (self.rf_completed_rounds + 1) as f64;
                let init = self.rf_init_scores.as_slice();
                let tree_sum = self.rf_tree_sum.as_slice();
                let scores = self.scores.as_mut_slice();
                if k == 1 {
                    for r in 0..self.n_rows {
                        scores[r] = init[r] + tree_sum[r] / m;
                    }
                } else {
                    for r in 0..self.n_rows {
                        let idx = r * k + output_idx;
                        scores[idx] = init[idx] + tree_sum[idx] / m;
                    }
                }
                if output_idx + 1 == k {
                    self.rf_completed_rounds += 1;
                }
            }
            BoostingType::Dart(_) => {
                // Append the newly compiled `QuantTree` to flat DART history.
                let node_start = self.dart_quant_nodes.len();
                let node_len = self.quant_nodes.len();
                let cat_start = self.dart_quant_cat_bitsets.len();
                let cat_len = self.quant_cat_bitsets.len();
                self.dart_quant_nodes.extend_from_slice(&self.quant_nodes);
                self.dart_quant_cat_bitsets
                    .extend_from_slice(&self.quant_cat_bitsets);
                self.dart_tree_spans.push(DartTreeSpan {
                    node_start,
                    node_len,
                    cat_start,
                    cat_len,
                });

                if !self.dart_has_dropped {
                    Self::accumulate_current_tree_into_scores(
                        &self.build_nodes,
                        &self.quant_nodes,
                        &self.quant_cat_bitsets,
                        &self.arena.indices,
                        self.train_rows.as_deref(),
                        self.scores.as_mut_slice(),
                        self.n_rows,
                        k,
                        output_idx,
                        bag_rows,
                        lr,
                        dataset,
                        pool,
                    )?;
                    if output_idx + 1 == k {
                        self.dart_iter_weights.push(self.dart_current_shrinkage);
                    }
                } else if output_idx + 1 == k {
                    self.finalize_dart_round(iter_idx, dataset, pool)?;
                }
            }
        }
        Ok(())
    }

    /// Rescales dropped DART `QuantTree` leaves & iteration weights, reconstructs full
    /// `self.scores` from `dart_fit_scores + rescaled(D_t) + new(t)`, and records `eta_new`.
    fn finalize_dart_round(
        &mut self,
        iter_idx: usize,
        dataset: &QuantizedDataset,
        pool: &ThreadPool,
    ) -> Result<()> {
        let k_out = self.num_outputs;
        let alpha_drop = self.dart_current_drop_scale;

        for &s in &self.dart_dropped_iters {
            self.dart_iter_weights[s] *= alpha_drop;
            for c in 0..k_out {
                let span = self.dart_tree_spans[s * k_out + c];
                let q_nodes =
                    &mut self.dart_quant_nodes[span.node_start..span.node_start + span.node_len];
                for node in q_nodes {
                    if node.is_leaf {
                        node.shrunk_leaf_value =
                            canonicalize_zero(node.shrunk_leaf_value * alpha_drop);
                    }
                }
            }
        }

        self.scores
            .as_mut_slice()
            .copy_from_slice(self.dart_fit_scores.as_slice());

        let dart_nodes = &self.dart_quant_nodes;
        let dart_cats = &self.dart_quant_cat_bitsets;
        let spans = &self.dart_tree_spans;
        let dropped = &self.dart_dropped_iters;
        let train_rows_ref = self.train_rows.as_deref();
        let dst = self.scores.as_mut_slice();

        Self::apply_quant_rows_parallel(self.n_rows, k_out, dst, pool, |r, row_scores| {
            let ds_row = match train_rows_ref {
                Some(tr) => tr[r] as usize,
                None => r,
            };
            for &s in dropped {
                for (c, score_slot) in row_scores.iter_mut().enumerate() {
                    let span = spans[s * k_out + c];
                    let q_nodes = &dart_nodes[span.node_start..span.node_start + span.node_len];
                    let q_cats = &dart_cats[span.cat_start..span.cat_start + span.cat_len];
                    *score_slot += eval_quant_tree(q_nodes, q_cats, dataset, ds_row)?;
                }
            }
            for (c, score_slot) in row_scores.iter_mut().enumerate() {
                let span = spans[iter_idx * k_out + c];
                let q_nodes = &dart_nodes[span.node_start..span.node_start + span.node_len];
                let q_cats = &dart_cats[span.cat_start..span.cat_start + span.cat_len];
                *score_slot += eval_quant_tree(q_nodes, q_cats, dataset, ds_row)?;
            }
            Ok(())
        })?;

        self.dart_iter_weights.push(self.dart_current_shrinkage);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn accumulate_current_tree_into_scores(
        build_nodes: &[BuildNode],
        quant_nodes: &[QuantTreeNode],
        quant_cat_bitsets: &[u64],
        indices: &DoubleIndexBuf,
        train_rows: Option<&[u32]>,
        scores: &mut [f64],
        n_rows: usize,
        k: usize,
        output_idx: usize,
        bag_rows: usize,
        lr: f64,
        dataset: &QuantizedDataset,
        pool: &ThreadPool,
    ) -> Result<()> {
        // In-bag leaf updates: parallel 64B-slab-disjoint row-slab pass when all terminal leaves
        // have ascending sorted row ranges (`0`-ULP `1T == NT`, zero false sharing, zero allocs).
        if bag_rows >= PARALLEL_INBAG_SCORE_MIN_ROWS
            && pool.num_threads() > 1
            && n_rows <= u32::MAX as usize
            && build_nodes.iter().all(|n| !n.is_leaf() || n.range_sorted)
        {
            let num_chunks = pool
                .num_threads()
                .saturating_mul(2)
                .min(n_rows / 2_048)
                .clamp(2, MAX_PARALLEL_SLOTS);
            let slab_rows_base = n_rows.div_ceil(num_chunks).next_multiple_of(8);
            let mut slots: [InBagScoreSlabSlot<'_>; MAX_PARALLEL_SLOTS] =
                [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_PARALLEL_SLOTS];
            let mut rest_scores: &mut [f64] = scores;
            let mut row_start = 0usize;
            let mut actual_chunks = 0usize;

            while row_start < n_rows && actual_chunks < num_chunks {
                let row_end = if actual_chunks + 1 == num_chunks {
                    n_rows
                } else {
                    (row_start + slab_rows_base).min(n_rows)
                };
                let take_rows = row_end - row_start;
                let (head, tail) = rest_scores.split_at_mut(take_rows * k);
                *slots[actual_chunks]
                    .get_mut()
                    .unwrap_or_else(|e| e.into_inner()) = Some((row_start, row_end, head));
                row_start = row_end;
                rest_scores = tail;
                actual_chunks += 1;
            }

            let next_chunk = AtomicUsize::new(0);
            let eff_threads = pool
                .num_threads()
                .min(actual_chunks)
                .min((n_rows.saturating_mul(k) / 4_096).max(2));
            pool.broadcast_up_to(eff_threads, |tid, _| {
                if tid >= actual_chunks {
                    return;
                }
                loop {
                    let cid = next_chunk.fetch_add(1, Ordering::Relaxed);
                    if cid >= actual_chunks {
                        break;
                    }
                    let Some((r_start, r_end, scores_chunk)) =
                        slots[cid].lock().unwrap_or_else(|e| e.into_inner()).take()
                    else {
                        continue;
                    };
                    let r_start_u32 = r_start as u32;
                    let r_end_u32 = r_end as u32;
                    let tile_rows = (32_768 / (k.saturating_mul(8)).max(8)).clamp(256, 4_096);
                    let mut cursors = [(0usize, 0usize, 0.0_f64, 0u8); 64];
                    let mut n_ov = 0usize;
                    let mut overflowed_cursors = false;

                    for b_node in build_nodes {
                        if !b_node.is_leaf() {
                            continue;
                        }
                        let base_idx = b_node.range.start;
                        let leaf_idx =
                            &indices_side(indices, b_node.buf_tag)[b_node.range.as_range()];
                        let (Some(&first), Some(&last)) = (leaf_idx.first(), leaf_idx.last())
                        else {
                            continue;
                        };
                        if last < r_start_u32 || first >= r_end_u32 {
                            continue;
                        }
                        let lo = if first >= r_start_u32 {
                            0
                        } else {
                            leaf_idx.partition_point(|&r| r < r_start_u32)
                        };
                        let hi = if last < r_end_u32 {
                            leaf_idx.len()
                        } else {
                            lo + leaf_idx[lo..].partition_point(|&r| r < r_end_u32)
                        };
                        if lo >= hi {
                            continue;
                        }
                        if n_ov < cursors.len() {
                            cursors[n_ov] = (
                                base_idx + lo,
                                base_idx + hi,
                                canonicalize_zero(b_node.unshrunk_weight * lr),
                                b_node.buf_tag,
                            );
                            n_ov += 1;
                        } else {
                            overflowed_cursors = true;
                            break;
                        }
                    }

                    if !overflowed_cursors {
                        // Sub-tile `[r_start..r_end)` so `scores_chunk` stays L1d-resident across
                        // all overlapping leaves with zero per-tile binary searches.
                        let mut t_start = r_start;
                        while t_start < r_end {
                            let t_end = (t_start + tile_rows).min(r_end);
                            let t_end_u32 = t_end as u32;
                            if k == 1 {
                                for (cur, end, delta, tag) in &mut cursors[..n_ov] {
                                    let side = indices_side(indices, *tag);
                                    let d = *delta;
                                    let mut p = *cur;
                                    let e = *end;
                                    while p < e {
                                        let rid = side[p];
                                        if rid >= t_end_u32 {
                                            break;
                                        }
                                        scores_chunk[rid as usize - r_start] += d;
                                        p += 1;
                                    }
                                    *cur = p;
                                }
                            } else {
                                for (cur, end, delta, tag) in &mut cursors[..n_ov] {
                                    let side = indices_side(indices, *tag);
                                    let d = *delta;
                                    let mut p = *cur;
                                    let e = *end;
                                    while p < e {
                                        let rid = side[p];
                                        if rid >= t_end_u32 {
                                            break;
                                        }
                                        scores_chunk[(rid as usize - r_start) * k + output_idx] +=
                                            d;
                                        p += 1;
                                    }
                                    *cur = p;
                                }
                            }
                            t_start = t_end;
                        }
                    } else {
                        let mut t_start = r_start;
                        while t_start < r_end {
                            let t_end = (t_start + tile_rows).min(r_end);
                            let t_start_u32 = t_start as u32;
                            let t_end_u32 = t_end as u32;
                            for b_node in build_nodes {
                                if !b_node.is_leaf() {
                                    continue;
                                }
                                let leaf_idx =
                                    &indices_side(indices, b_node.buf_tag)[b_node.range.as_range()];
                                let (Some(&first), Some(&last)) =
                                    (leaf_idx.first(), leaf_idx.last())
                                else {
                                    continue;
                                };
                                if last < t_start_u32 || first >= t_end_u32 {
                                    continue;
                                }
                                let lo = if first >= t_start_u32 {
                                    0
                                } else {
                                    leaf_idx.partition_point(|&r| r < t_start_u32)
                                };
                                let hi = if last < t_end_u32 {
                                    leaf_idx.len()
                                } else {
                                    lo + leaf_idx[lo..].partition_point(|&r| r < t_end_u32)
                                };
                                if lo >= hi {
                                    continue;
                                }
                                let delta = canonicalize_zero(b_node.unshrunk_weight * lr);
                                if k == 1 {
                                    for &rid in &leaf_idx[lo..hi] {
                                        scores_chunk[rid as usize - r_start] += delta;
                                    }
                                } else {
                                    for &rid in &leaf_idx[lo..hi] {
                                        scores_chunk[(rid as usize - r_start) * k + output_idx] +=
                                            delta;
                                    }
                                }
                            }
                            t_start = t_end;
                        }
                    }
                }
            });
        } else {
            for b_node in build_nodes {
                if b_node.is_leaf() {
                    let delta = canonicalize_zero(b_node.unshrunk_weight * lr);
                    let leaf_idx = &indices_side(indices, b_node.buf_tag)[b_node.range.as_range()];
                    if k == 1 {
                        for &rid in leaf_idx {
                            scores[rid as usize] += delta;
                        }
                    } else {
                        for &rid in leaf_idx {
                            scores[(rid as usize) * k + output_idx] += delta;
                        }
                    }
                }
            }
        }

        // OOB quantized traversal when `subsample < 1.0` or GOSS is active.
        // OOB indices always reside untouched in `indices.active()[bag_rows..n_rows]`.
        let oob_indices = &indices.active()[bag_rows..n_rows];
        if oob_indices.is_empty() {
            return Ok(());
        }

        if oob_indices.len() < PARALLEL_OOB_MIN_ROWS || pool.num_threads() <= 1 {
            for &rid in oob_indices {
                let r = rid as usize;
                let ds_row = match train_rows {
                    Some(tr) => tr[r] as usize,
                    None => r,
                };
                let delta = eval_quant_tree(quant_nodes, quant_cat_bitsets, dataset, ds_row)?;
                scores[r * k + output_idx] += delta;
            }
            return Ok(());
        }

        // `oob_indices` is strictly ascending (Knuth Algorithm S / GOSS linear scan), so
        // contiguous chunks of `oob_indices` map to strictly disjoint row chunks of `scores`!
        let num_chunks = pool
            .num_threads()
            .saturating_mul(4)
            .min(oob_indices.len() / (PARALLEL_OOB_MIN_ROWS / 2).max(1))
            .clamp(1, MAX_PARALLEL_SLOTS);
        if num_chunks <= 1 {
            for &rid in oob_indices {
                let r = rid as usize;
                let ds_row = match train_rows {
                    Some(tr) => tr[r] as usize,
                    None => r,
                };
                let delta = eval_quant_tree(quant_nodes, quant_cat_bitsets, dataset, ds_row)?;
                scores[r * k + output_idx] += delta;
            }
            return Ok(());
        }

        let mut slots: [OobScoreChunkSlot<'_>; MAX_PARALLEL_SLOTS] =
            [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_PARALLEL_SLOTS];
        let base = oob_indices.len() / num_chunks;
        let rem = oob_indices.len() % num_chunks;
        let mut rest_scores: &mut [f64] = scores;
        let mut score_base_row = 0usize;
        let mut idx_pos = 0usize;

        for (cid, slot) in slots.iter_mut().take(num_chunks).enumerate() {
            let chunk_len = base + usize::from(cid < rem);
            let chunk_end = idx_pos + chunk_len;
            let split_row = if cid + 1 < num_chunks {
                oob_indices[chunk_end] as usize
            } else {
                n_rows
            };
            let take_rows = split_row - score_base_row;
            let (head, tail) = rest_scores.split_at_mut(take_rows * k);
            *slot.get_mut().unwrap_or_else(|e| e.into_inner()) =
                Some((idx_pos..chunk_end, score_base_row, head));
            score_base_row = split_row;
            rest_scores = tail;
            idx_pos = chunk_end;
        }

        let next_chunk = AtomicUsize::new(0);
        let first_err_idx = AtomicUsize::new(usize::MAX);
        let first_err: Mutex<Option<ArborError>> = Mutex::new(None);
        let eff_threads = pool.num_threads().min(num_chunks);

        pool.broadcast_up_to(eff_threads, |tid, _| {
            if tid >= num_chunks {
                return;
            }
            loop {
                let cid = next_chunk.fetch_add(1, Ordering::Relaxed);
                if cid >= num_chunks {
                    break;
                }
                let Some((oob_range, base_row, scores_chunk)) =
                    slots[cid].lock().unwrap_or_else(|e| e.into_inner()).take()
                else {
                    continue;
                };
                for &rid in &oob_indices[oob_range] {
                    let r = rid as usize;
                    let ds_row = match train_rows {
                        Some(tr) => tr[r] as usize,
                        None => r,
                    };
                    match eval_quant_tree(quant_nodes, quant_cat_bitsets, dataset, ds_row) {
                        Ok(delta) => {
                            scores_chunk[(r - base_row) * k + output_idx] += delta;
                        }
                        Err(err) => {
                            if r < first_err_idx.fetch_min(r, Ordering::Relaxed) {
                                *first_err.lock().unwrap_or_else(|e| e.into_inner()) = Some(err);
                            }
                            return;
                        }
                    }
                }
            }
        });

        if first_err_idx.load(Ordering::Relaxed) != usize::MAX {
            return Err(take_parallel_error(first_err, "update_scores_after_tree"));
        }
        Ok(())
    }

    /// Incrementally adds the most recently built tree's predictions for output channel
    /// `output_idx` into row-major `val_scores` (`len == dataset.n_rows() * self.num_outputs()`)
    /// over a pre-quantized validation [`QuantizedDataset`] with **zero heap allocations** and
    /// **zero re-scoring of prior trees**.
    pub fn update_quantized_scores_for_last_tree(
        &self,
        dataset: &QuantizedDataset,
        output_idx: usize,
        val_scores: &mut [f64],
        pool: &ThreadPool,
    ) -> Result<()> {
        const CTX: &str = "GbdtWorkspace::update_quantized_scores_for_last_tree";
        if self.is_oblivious {
            return self
                .update_quantized_scores_for_last_oblivious_tree(dataset, output_idx, val_scores);
        }
        if self.quant_nodes.is_empty() {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: "no tree has been compiled into workspace yet".to_string(),
            });
        }
        if dataset.n_features() != self.n_features {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: self.n_features,
                actual: dataset.n_features(),
            });
        }
        let k = self.num_outputs;
        if output_idx >= k {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("output_idx {output_idx} out of bounds for num_outputs={k}"),
            });
        }
        let n_val = dataset.n_rows();
        check_slice_shape(CTX, val_scores.len(), n_val, k)?;

        if let Some(vf) = self.vector_flat.as_ref() {
            let q_nodes = self.quant_nodes.as_slice();
            let q_cats = self.quant_cat_bitsets.as_slice();
            let q_leaves = vf.quant_leaf_values.as_slice();
            for r in 0..n_val {
                let lid = eval_quant_tree_leaf_id(q_nodes, q_cats, dataset, r)?;
                let lv = &q_leaves[lid * k..(lid + 1) * k];
                let base = r * k;
                for c in 0..k {
                    val_scores[base + c] += lv[c];
                }
            }
            return Ok(());
        }

        let quant_nodes = &self.quant_nodes;
        let quant_cat_bitsets = &self.quant_cat_bitsets;
        if n_val < PARALLEL_OOB_MIN_ROWS || pool.num_threads() <= 1 {
            for r in 0..n_val {
                let delta = eval_quant_tree(quant_nodes, quant_cat_bitsets, dataset, r)?;
                val_scores[r * k + output_idx] += delta;
            }
            return Ok(());
        }

        let num_chunks = pool
            .num_threads()
            .saturating_mul(4)
            .min(n_val / (PARALLEL_OOB_MIN_ROWS / 2).max(1))
            .clamp(1, MAX_PARALLEL_SLOTS);
        if num_chunks <= 1 {
            for r in 0..n_val {
                let delta = eval_quant_tree(quant_nodes, quant_cat_bitsets, dataset, r)?;
                val_scores[r * k + output_idx] += delta;
            }
            return Ok(());
        }

        let mut slots: [OobScoreChunkSlot<'_>; MAX_PARALLEL_SLOTS] =
            [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_PARALLEL_SLOTS];
        let base = n_val / num_chunks;
        let rem = n_val % num_chunks;
        let mut rest_scores: &mut [f64] = val_scores;
        let mut row_start = 0usize;

        for (cid, slot) in slots.iter_mut().take(num_chunks).enumerate() {
            let len = base + usize::from(cid < rem);
            let (head, tail) = rest_scores.split_at_mut(len * k);
            *slot.get_mut().unwrap_or_else(|e| e.into_inner()) =
                Some((row_start..row_start + len, row_start, head));
            row_start += len;
            rest_scores = tail;
        }

        let next_chunk = AtomicUsize::new(0);
        let first_err_idx = AtomicUsize::new(usize::MAX);
        let first_err: Mutex<Option<ArborError>> = Mutex::new(None);
        let eff_threads = pool.num_threads().min(num_chunks);

        pool.broadcast_up_to(eff_threads, |tid, _| {
            if tid >= num_chunks {
                return;
            }
            loop {
                let cid = next_chunk.fetch_add(1, Ordering::Relaxed);
                if cid >= num_chunks {
                    break;
                }
                let Some((row_range, base_row, scores_chunk)) =
                    slots[cid].lock().unwrap_or_else(|e| e.into_inner()).take()
                else {
                    continue;
                };
                for r in row_range {
                    match eval_quant_tree(quant_nodes, quant_cat_bitsets, dataset, r) {
                        Ok(delta) => {
                            scores_chunk[(r - base_row) * k + output_idx] += delta;
                        }
                        Err(err) => {
                            if r < first_err_idx.fetch_min(r, Ordering::Relaxed) {
                                *first_err.lock().unwrap_or_else(|e| e.into_inner()) = Some(err);
                            }
                            return;
                        }
                    }
                }
            }
        });

        if first_err_idx.load(Ordering::Relaxed) != usize::MAX {
            return Err(take_parallel_error(first_err, CTX));
        }
        Ok(())
    }

    /// Incrementally adds the most recently built tree's predictions for output channel
    /// `output_idx` into row-major `val_scores` (`len == rows.len() * self.num_outputs()`)
    /// over a zero-copy row subset `rows` of a shared pre-quantized [`QuantizedDataset`] with
    /// **zero heap allocations** and **zero feature copying**.
    pub(crate) fn update_quantized_subset_scores_for_last_tree(
        &self,
        dataset: &QuantizedDataset,
        rows: &[u32],
        output_idx: usize,
        val_scores: &mut [f64],
        pool: &ThreadPool,
    ) -> Result<()> {
        const CTX: &str = "GbdtWorkspace::update_quantized_subset_scores_for_last_tree";
        if dataset.n_features() != self.n_features {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: self.n_features,
                actual: dataset.n_features(),
            });
        }
        let n_val = rows.len();
        let k = self.num_outputs;
        check_slice_shape(CTX, val_scores.len(), n_val, k)?;

        if self.is_oblivious {
            let ob = self
                .oblivious_ws
                .as_ref()
                .ok_or_else(|| ArborError::InvalidData {
                    context: CTX,
                    reason: "oblivious workspace not initialized".to_string(),
                })?;
            let leaf_dim = self.leaf_vector_dim;
            let q_splits = ob.quant_splits.as_slice();
            let q_cats = ob.quant_cat_bitsets.as_slice();
            let q_leaves = ob.quant_leaf_values.as_slice();
            if leaf_dim == 1 {
                if output_idx >= k {
                    return Err(ArborError::InvalidData {
                        context: CTX,
                        reason: format!(
                            "output_idx {output_idx} out of bounds for num_outputs={k}"
                        ),
                    });
                }
                for (local_r, &ds_r) in rows.iter().enumerate() {
                    let lid =
                        route_quantized_row_oblivious(dataset, ds_r as usize, q_splits, q_cats);
                    val_scores[local_r * k + output_idx] += q_leaves[lid];
                }
            } else {
                for (local_r, &ds_r) in rows.iter().enumerate() {
                    let lid =
                        route_quantized_row_oblivious(dataset, ds_r as usize, q_splits, q_cats);
                    let lv = &q_leaves[lid * leaf_dim..(lid + 1) * leaf_dim];
                    let base = local_r * leaf_dim;
                    for c in 0..leaf_dim {
                        val_scores[base + c] += lv[c];
                    }
                }
            }
            return Ok(());
        }

        if self.quant_nodes.is_empty() {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: "no tree has been compiled into workspace yet".to_string(),
            });
        }
        if output_idx >= k {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("output_idx {output_idx} out of bounds for num_outputs={k}"),
            });
        }

        if let Some(vf) = self.vector_flat.as_ref() {
            let q_nodes = self.quant_nodes.as_slice();
            let q_cats = self.quant_cat_bitsets.as_slice();
            let q_leaves = vf.quant_leaf_values.as_slice();
            for (local_r, &ds_r) in rows.iter().enumerate() {
                let lid = eval_quant_tree_leaf_id(q_nodes, q_cats, dataset, ds_r as usize)?;
                let lv = &q_leaves[lid * k..(lid + 1) * k];
                let base = local_r * k;
                for c in 0..k {
                    val_scores[base + c] += lv[c];
                }
            }
            return Ok(());
        }

        let quant_nodes = &self.quant_nodes;
        let quant_cat_bitsets = &self.quant_cat_bitsets;
        Self::apply_quant_rows_parallel(n_val, k, val_scores, pool, |local_r, row_scores| {
            let ds_row = rows[local_r] as usize;
            let delta = eval_quant_tree(quant_nodes, quant_cat_bitsets, dataset, ds_row)?;
            row_scores[output_idx] += delta;
            Ok(())
        })
    }

    /// Incrementally adds the most recently built tree's predictions for output channel
    /// `output_idx` into row-major `val_scores` (`len == n_val_rows * self.num_outputs()`)
    /// over a pre-quantized row-major validation bin matrix `eval_bins`
    /// (`len == n_val_rows * self.n_features`, using [`EVAL_UNSEEN_MISSING_BIN`] for unseen
    /// `NaN`/categories on features fitted without `missing_bin`) with **zero heap allocations**.
    pub(crate) fn update_eval_block_scores_for_last_tree(
        &self,
        eval_bins: &[u16],
        n_val_rows: usize,
        output_idx: usize,
        val_scores: &mut [f64],
        pool: &ThreadPool,
    ) -> Result<()> {
        const CTX: &str = "GbdtWorkspace::update_eval_block_scores_for_last_tree";
        if self.is_oblivious {
            return self.update_eval_block_scores_for_last_oblivious_tree(
                eval_bins, n_val_rows, output_idx, val_scores,
            );
        }
        if self.quant_nodes.is_empty() {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: "no tree has been compiled into workspace yet".to_string(),
            });
        }
        let n_features = self.n_features;
        check_slice_shape(CTX, eval_bins.len(), n_val_rows, n_features)?;
        let k = self.num_outputs;
        if output_idx >= k {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("output_idx {output_idx} out of bounds for num_outputs={k}"),
            });
        }
        check_slice_shape(CTX, val_scores.len(), n_val_rows, k)?;

        if let Some(vf) = self.vector_flat.as_ref() {
            let q_nodes = self.quant_nodes.as_slice();
            let q_cats = self.quant_cat_bitsets.as_slice();
            let q_leaves = vf.quant_leaf_values.as_slice();
            for r in 0..n_val_rows {
                let row_bins = &eval_bins[r * n_features..(r + 1) * n_features];
                let lid = eval_quant_tree_row_bins_leaf_id(q_nodes, q_cats, row_bins);
                let lv = &q_leaves[lid * k..(lid + 1) * k];
                let base = r * k;
                for c in 0..k {
                    val_scores[base + c] += lv[c];
                }
            }
            return Ok(());
        }

        let quant_nodes = &self.quant_nodes;
        let quant_cat_bitsets = &self.quant_cat_bitsets;
        if n_val_rows < PARALLEL_OOB_MIN_ROWS || pool.num_threads() <= 1 {
            for r in 0..n_val_rows {
                let row_bins = &eval_bins[r * n_features..(r + 1) * n_features];
                let delta = eval_quant_tree_row_bins(quant_nodes, quant_cat_bitsets, row_bins);
                val_scores[r * k + output_idx] += delta;
            }
            return Ok(());
        }

        let num_chunks = pool
            .num_threads()
            .saturating_mul(4)
            .min(n_val_rows / (PARALLEL_OOB_MIN_ROWS / 2).max(1))
            .clamp(1, MAX_PARALLEL_SLOTS);
        if num_chunks <= 1 {
            for r in 0..n_val_rows {
                let row_bins = &eval_bins[r * n_features..(r + 1) * n_features];
                let delta = eval_quant_tree_row_bins(quant_nodes, quant_cat_bitsets, row_bins);
                val_scores[r * k + output_idx] += delta;
            }
            return Ok(());
        }

        let mut slots: [OobScoreChunkSlot<'_>; MAX_PARALLEL_SLOTS] =
            [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_PARALLEL_SLOTS];
        let base = n_val_rows / num_chunks;
        let rem = n_val_rows % num_chunks;
        let mut rest_scores: &mut [f64] = val_scores;
        let mut row_start = 0usize;

        for (cid, slot) in slots.iter_mut().take(num_chunks).enumerate() {
            let len = base + usize::from(cid < rem);
            let (head, tail) = rest_scores.split_at_mut(len * k);
            *slot.get_mut().unwrap_or_else(|e| e.into_inner()) =
                Some((row_start..row_start + len, row_start, head));
            row_start += len;
            rest_scores = tail;
        }

        let next_chunk = AtomicUsize::new(0);
        let eff_threads = pool.num_threads().min(num_chunks);
        pool.broadcast_up_to(eff_threads, |tid, _| {
            if tid >= num_chunks {
                return;
            }
            loop {
                let cid = next_chunk.fetch_add(1, Ordering::Relaxed);
                if cid >= num_chunks {
                    break;
                }
                let Some((row_range, base_row, scores_chunk)) =
                    slots[cid].lock().unwrap_or_else(|e| e.into_inner()).take()
                else {
                    continue;
                };
                for r in row_range {
                    let row_bins = &eval_bins[r * n_features..(r + 1) * n_features];
                    let delta = eval_quant_tree_row_bins(quant_nodes, quant_cat_bitsets, row_bins);
                    scores_chunk[(r - base_row) * k + output_idx] += delta;
                }
            }
        });

        Ok(())
    }

    // ========================================================================
    // Oblivious Tree & Vector-Leaf FlatTree Builders (v0.3 Wave C2a)
    // ========================================================================

    /// Validates dataset/mapper schema compatibility against `self.layout` (`0` allocations).
    fn validate_runtime_schema(
        &self,
        ctx: &'static str,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        pool: &ThreadPool,
    ) -> Result<()> {
        if dataset.n_rows() != self.dataset_n_rows {
            return Err(ArborError::ShapeMismatch {
                context: ctx,
                expected: self.dataset_n_rows,
                actual: dataset.n_rows(),
            });
        }
        if dataset.n_features() != self.n_features {
            return Err(ArborError::ShapeMismatch {
                context: ctx,
                expected: self.n_features,
                actual: dataset.n_features(),
            });
        }
        if mappers.len() != self.n_features {
            return Err(ArborError::ShapeMismatch {
                context: ctx,
                expected: self.n_features,
                actual: mappers.len(),
            });
        }
        if pool.num_threads() > self.max_threads {
            return Err(ArborError::ShapeMismatch {
                context: "GbdtWorkspace::pool",
                expected: self.max_threads,
                actual: pool.num_threads(),
            });
        }
        let layout_feats = self.layout.features();
        for (f, (meta, mapper)) in dataset
            .column_metas()
            .iter()
            .zip(mappers.iter())
            .enumerate()
        {
            let fm = layout_feats[f];
            if meta.kind != mapper.feature_kind()
                || meta.num_bins != fm.num_bins
                || meta.is_trivial != fm.is_trivial
                || mapper.num_bins() != meta.num_bins
                || mapper.has_missing() != meta.has_missing
                || mapper.missing_bin() != meta.missing_bin
            {
                return Err(ArborError::InvalidData {
                    context: ctx,
                    reason: format!(
                        "dataset/mapper schema at feature {f} does not match workspace layout"
                    ),
                });
            }
        }
        if dataset.execution_groups() != self.execution_groups.as_slice() {
            return Err(ArborError::InvalidData {
                context: ctx,
                reason: "dataset execution_groups do not match workspace layout".to_string(),
            });
        }
        if dataset.bundles().len() != self.bundle_workspaces.len() {
            return Err(ArborError::ShapeMismatch {
                context: ctx,
                expected: self.bundle_workspaces.len(),
                actual: dataset.bundles().len(),
            });
        }
        for (b_idx, (bundle, bw)) in dataset
            .bundles()
            .iter()
            .zip(self.bundle_workspaces.iter())
            .enumerate()
        {
            if usize::from(bundle.total_bins()) != bw.base_lut.len()
                || bundle.sub_features().len() != bw.active_sub_flags.len()
            {
                return Err(ArborError::InvalidData {
                    context: ctx,
                    reason: format!(
                        "dataset bundle {b_idx} shape does not match workspace bundle LUT"
                    ),
                });
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn build_oblivious_tree_for_output_opt(
        &mut self,
        iter_idx: usize,
        output_idx: usize,
        custom_objective: Option<&dyn Objective>,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: &TrainingTargets<'_>,
        pool: &ThreadPool,
        out: &mut CompiledObliviousTreeBuffer,
    ) -> Result<()> {
        if custom_objective.is_none()
            && !self.goss_active_this_iter
            && pool.num_threads() >= 2
            && self.parallel_class_batcher.is_some()
        {
            if output_idx > 0
                && self.try_consume_parallel_oblivious_class_cached(iter_idx, output_idx, out)
            {
                return Ok(());
            }
            if output_idx == 0 {
                return self.build_all_oblivious_classes_parallel_batch(
                    iter_idx, dataset, mappers, targets, pool, out,
                );
            }
            if let Some(batcher) = self.parallel_class_batcher.as_mut() {
                batcher.cached_iter = None;
            }
        }
        self.build_oblivious_tree_for_output_core(
            iter_idx,
            output_idx,
            custom_objective,
            dataset,
            mappers,
            targets,
            pool,
            out,
            true,
        )
    }

    /// Consumes a pre-built symmetric (`ObliviousTree`) class tree for `output_idx > 0` produced
    /// during `output_idx == 0`'s single-barrier parallel multi-class round (`0` heap allocations).
    fn try_consume_parallel_oblivious_class_cached(
        &mut self,
        iter_idx: usize,
        output_idx: usize,
        out: &mut CompiledObliviousTreeBuffer,
    ) -> bool {
        let Some(batcher) = self.parallel_class_batcher.as_mut() else {
            return false;
        };
        if batcher.cached_iter != Some(iter_idx) || output_idx >= batcher.slots.len() {
            return false;
        }
        let mut slot = batcher.slots[output_idx]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if !slot.ready {
            return false;
        }
        let ParallelClassTreeBuf::Oblivious(ref ob_buf) = slot.tree_buf else {
            return false;
        };
        copy_compiled_oblivious_tree_buffer(ob_buf, out);
        if let (Some(src_ob), Some(dst_ob)) = (
            slot.worker.oblivious_ws.as_ref(),
            self.oblivious_ws.as_mut(),
        ) {
            copy_oblivious_quant_state(src_ob, dst_ob);
        }
        self.last_bag_rows = slot.worker.last_bag_rows;
        slot.ready = false;
        drop(slot);
        if output_idx + 1 == self.num_outputs {
            self.prepared_grad_iter = None;
            batcher.cached_iter = None;
        }
        true
    }

    /// Builds all `K = num_outputs` independent `SeparateTrees` symmetric (`ObliviousTree`)
    /// class trees for `iter_idx` concurrently across `pool` (`threads_per_class = (T / K).max(1)`
    /// per class slot, ONE round barrier), updates feature importances and `self.scores` in strict
    /// `0..K` order, and writes class `0` into `out` (`0`-ULP `1T == NT` identical, zero
    /// iteration-loop heap allocations).
    #[allow(clippy::too_many_arguments)]
    fn build_all_oblivious_classes_parallel_batch(
        &mut self,
        iter_idx: usize,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: &TrainingTargets<'_>,
        pool: &ThreadPool,
        out: &mut CompiledObliviousTreeBuffer,
    ) -> Result<()> {
        const CTX: &str = "GbdtWorkspace::build_all_oblivious_classes_parallel_batch";
        self.validate_runtime_schema(CTX, dataset, mappers, pool)?;
        let k = self.num_outputs;
        let n_rows = self.n_rows;
        let precision = self.config.grad_hess_precision;
        let batcher = self.parallel_class_batcher.as_mut().unwrap();
        batcher.cached_iter = None;

        let grads_f32_ref = self.grads.as_slice();
        let grads_f64_ref = self.grads_f64.as_slice();
        let slots_ref = batcher.slots.as_slice();
        let next_c = AtomicUsize::new(0);
        let first_err_c = AtomicUsize::new(usize::MAX);
        let first_err: Mutex<Option<ArborError>> = Mutex::new(None);
        let eff_threads = pool.num_threads().min(k);

        pool.broadcast_up_to(eff_threads, |_tid, _| {
            loop {
                let c = next_c.fetch_add(1, Ordering::Relaxed);
                if c >= k {
                    return;
                }
                let mut slot_guard = slots_ref[c].lock().unwrap_or_else(|e| e.into_inner());
                let ParallelClassSlot {
                    worker,
                    pool_worker,
                    tree_buf,
                    ready,
                } = &mut *slot_guard;
                *ready = false;

                let ParallelClassTreeBuf::Oblivious(ob_buf) = tree_buf else {
                    return;
                };

                let off = c * n_rows;
                match precision {
                    GradHessPrecision::F32 => {
                        worker.grads.as_mut_slice()[off..off + n_rows]
                            .copy_from_slice(&grads_f32_ref[off..off + n_rows]);
                    }
                    GradHessPrecision::F64 => {
                        worker.grads_f64.as_mut_slice()[off..off + n_rows]
                            .copy_from_slice(&grads_f64_ref[off..off + n_rows]);
                    }
                }
                worker.prepared_grad_iter = Some(iter_idx);
                worker.feature_split_counts.fill(0);
                worker.feature_gain_sums.fill(0.0);

                match worker.build_oblivious_tree_for_output_core(
                    iter_idx,
                    c,
                    None,
                    dataset,
                    mappers,
                    targets,
                    pool_worker,
                    ob_buf,
                    false,
                ) {
                    Ok(()) => {
                        *ready = true;
                    }
                    Err(err) => {
                        if c < first_err_c.fetch_min(c, Ordering::Relaxed) {
                            *first_err.lock().unwrap_or_else(|e| e.into_inner()) = Some(err);
                        }
                        return;
                    }
                }
            }
        });

        if first_err_c.load(Ordering::Relaxed) != usize::MAX {
            return Err(take_parallel_error(first_err, CTX));
        }

        // Accumulate feature importances in strict `0..K` order and check if all `K` trees
        // are full in-bag with sorted ascending leaf ranges for a fused single-barrier score pass.
        let mut all_full_sorted_inbag = n_rows >= PARALLEL_INBAG_SCORE_MIN_ROWS
            && pool.num_threads() > 1
            && n_rows <= u32::MAX as usize
            && k <= MAX_PARALLEL_SLOTS;
        let mut class_depths = [0usize; MAX_PARALLEL_SLOTS];
        for (c, slot) in batcher.slots.iter().enumerate().take(k) {
            let slot_guard = slot.lock().unwrap_or_else(|e| e.into_inner());
            let w = &slot_guard.worker;
            let ParallelClassTreeBuf::Oblivious(ref ob_buf) = slot_guard.tree_buf else {
                continue;
            };
            if c < MAX_PARALLEL_SLOTS {
                class_depths[c] = ob_buf.depth;
            }
            for (split, &gain) in ob_buf.splits.iter().zip(ob_buf.level_split_gains.iter()) {
                let feat = split.feature as usize;
                self.feature_split_counts[feat] = self.feature_split_counts[feat].saturating_add(1);
                self.feature_gain_sums[feat] += gain;
            }
            if all_full_sorted_inbag && (w.last_bag_rows != n_rows || w.goss_active_this_iter) {
                all_full_sorted_inbag = false;
            }
        }

        if all_full_sorted_inbag {
            // Fused single-barrier 64B-slab-disjoint update of ALL `K` classes in `self.scores`:
            // touches each cache line of `self.scores` once with 1 barrier and 0 heap allocations.
            let num_chunks = pool
                .num_threads()
                .saturating_mul(2)
                .min(n_rows / 2_048)
                .clamp(2, MAX_PARALLEL_SLOTS);
            let slab_rows_base = n_rows.div_ceil(num_chunks).next_multiple_of(8);
            let mut score_slots: [InBagScoreSlabSlot<'_>; MAX_PARALLEL_SLOTS] =
                [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_PARALLEL_SLOTS];
            let mut rest_scores: &mut [f64] = self.scores.as_mut_slice();
            let mut row_start = 0usize;
            let mut actual_chunks = 0usize;
            while row_start < n_rows && actual_chunks < MAX_PARALLEL_SLOTS {
                let remaining = n_rows - row_start;
                let slab_len = if actual_chunks + 1 == MAX_PARALLEL_SLOTS {
                    remaining
                } else {
                    remaining.min(slab_rows_base)
                };
                let (head, tail) = rest_scores.split_at_mut(slab_len * k);
                *score_slots[actual_chunks]
                    .get_mut()
                    .unwrap_or_else(|e| e.into_inner()) =
                    Some((row_start, row_start + slab_len, head));
                row_start += slab_len;
                rest_scores = tail;
                actual_chunks += 1;
            }
            let mut worker_refs: [Option<&GbdtWorkspace>; MAX_PARALLEL_SLOTS] =
                [None; MAX_PARALLEL_SLOTS];
            for (dst, slot) in worker_refs.iter_mut().zip(batcher.slots.iter_mut()) {
                let inner = slot.get_mut().unwrap_or_else(|e| e.into_inner());
                *dst = Some(&inner.worker);
            }
            let worker_slice = &worker_refs[..k];
            let next_slab = AtomicUsize::new(0);
            let eff_t = pool.num_threads().min(actual_chunks);
            pool.broadcast_up_to(eff_t, |_tid, _| {
                loop {
                    let sid = next_slab.fetch_add(1, Ordering::Relaxed);
                    if sid >= actual_chunks {
                        return;
                    }
                    let Some((r_lo, r_hi, score_slab)) = score_slots[sid]
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .take()
                    else {
                        continue;
                    };
                    let lo_u32 = r_lo as u32;
                    let hi_u32 = r_hi as u32;
                    for (c, w_opt) in worker_slice.iter().enumerate() {
                        let Some(w) = *w_opt else {
                            continue;
                        };
                        let Some(ob_ref) = w.oblivious_ws.as_ref() else {
                            continue;
                        };
                        let active = w.arena.indices.active();
                        let leaf_ranges = ob_ref.final_leaf_ranges(class_depths[c]);
                        let q_leaves = ob_ref.quant_leaf_values.as_slice();
                        for (leaf_id, range) in leaf_ranges.iter().enumerate() {
                            let delta = q_leaves[leaf_id];
                            if delta == 0.0 || range.len == 0 {
                                continue;
                            }
                            let leaf_rows = &active[range.as_range()];
                            if leaf_rows[leaf_rows.len() - 1] < lo_u32 || leaf_rows[0] >= hi_u32 {
                                continue;
                            }
                            let start_idx = leaf_rows.partition_point(|&r| r < lo_u32);
                            for &r_u32 in &leaf_rows[start_idx..] {
                                if r_u32 >= hi_u32 {
                                    break;
                                }
                                let local_r = (r_u32 as usize) - r_lo;
                                score_slab[local_r * k + c] += delta;
                            }
                        }
                    }
                }
            });
        } else {
            let target_scores = self.scores.as_mut_slice();
            for (c, slot) in batcher.slots.iter().enumerate().take(k) {
                let slot_guard = slot.lock().unwrap_or_else(|e| e.into_inner());
                let w = &slot_guard.worker;
                let ParallelClassTreeBuf::Oblivious(ref ob_buf) = slot_guard.tree_buf else {
                    continue;
                };
                let Some(ob_ref) = w.oblivious_ws.as_ref() else {
                    continue;
                };
                let bag_rows = w.last_bag_rows;
                let active = w.arena.indices.active();
                let leaf_ranges = ob_ref.final_leaf_ranges(ob_buf.depth);
                let q_splits = ob_ref.quant_splits.as_slice();
                let q_cats = ob_ref.quant_cat_bitsets.as_slice();
                let q_leaves = ob_ref.quant_leaf_values.as_slice();
                let ranges_sorted = !w.goss_active_this_iter;
                accumulate_oblivious_leaves_into_scores(
                    leaf_ranges,
                    q_leaves,
                    active,
                    target_scores,
                    n_rows,
                    k,
                    1,
                    c,
                    bag_rows,
                    ranges_sorted,
                    pool,
                );
                for &row_u32 in &active[bag_rows..n_rows] {
                    let r = row_u32 as usize;
                    let leaf_id = route_quantized_row_oblivious(dataset, r, q_splits, q_cats);
                    target_scores[r * k + c] += q_leaves[leaf_id];
                }
            }
        }

        batcher.cached_iter = Some(iter_idx);
        let mut slot0 = batcher.slots[0].lock().unwrap_or_else(|e| e.into_inner());
        if let ParallelClassTreeBuf::Oblivious(ref ob_buf) = slot0.tree_buf {
            copy_compiled_oblivious_tree_buffer(ob_buf, out);
        }
        if let (Some(src_ob), Some(dst_ob)) = (
            slot0.worker.oblivious_ws.as_ref(),
            self.oblivious_ws.as_mut(),
        ) {
            copy_oblivious_quant_state(src_ob, dst_ob);
        }
        self.last_bag_rows = slot0.worker.last_bag_rows;
        slot0.ready = false;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn build_oblivious_tree_for_output_core(
        &mut self,
        iter_idx: usize,
        output_idx: usize,
        custom_objective: Option<&dyn Objective>,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: &TrainingTargets<'_>,
        pool: &ThreadPool,
        out: &mut CompiledObliviousTreeBuffer,
        update_scores: bool,
    ) -> Result<()> {
        const CTX: &str = "GbdtWorkspace::build_next_oblivious_tree_into_buffer";
        if !self.is_oblivious {
            return Err(ArborError::InvalidConfig {
                field: "growth.policy",
                reason: "workspace is not configured for TreeGrowthPolicy::Oblivious".to_string(),
            });
        }
        self.validate_runtime_schema(CTX, dataset, mappers, pool)?;
        if output_idx >= self.trees_per_iteration {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "output_idx {output_idx} out of bounds for trees_per_iteration={}",
                    self.trees_per_iteration
                ),
            });
        }
        self.active_output_idx = output_idx;

        let base_rng = Xoshiro256PlusPlus::from_seed(self.config.determinism.seed);
        let stream_id = ((iter_idx as u64) << 16) | (output_idx as u64);
        let mut tree_rng = base_rng.fork_stream(stream_id);

        let (bag_rows, is_root_contiguous) = if self.goss_active_this_iter {
            self.populate_goss_indices()
        } else {
            self.sample_rows_for_tree(&tree_rng)
        };
        self.last_bag_rows = bag_rows;
        self.sample_features_for_tree(&tree_rng);
        self.prepare_tree_execution_state(dataset);
        self.interaction_tracker.reset_tree();

        let shrinkage = self.current_tree_shrinkage();
        let precision = self.config.grad_hess_precision;
        let n_rows = self.n_rows;
        let num_outputs = self.num_outputs;
        let leaf_dim = self.leaf_vector_dim;

        let training_scores = if update_scores {
            match self.config.boosting {
                BoostingType::Gbdt => self.scores.as_slice(),
                BoostingType::Rf => self.rf_init_scores.as_slice(),
                BoostingType::Dart(_) => {
                    if self.dart_has_dropped {
                        self.dart_fit_scores.as_slice()
                    } else {
                        self.scores.as_slice()
                    }
                }
            }
        } else {
            &[]
        };
        let goss_mults = self
            .goss_active_this_iter
            .then_some(self.goss_multipliers.as_slice());

        let ob = self
            .oblivious_ws
            .as_mut()
            .ok_or_else(|| ArborError::InvalidData {
                context: CTX,
                reason: "oblivious workspace not initialized".to_string(),
            })?;
        ob.pack_iteration_grads(
            precision,
            self.grads.as_slice(),
            self.grads_f64.as_slice(),
            n_rows,
            output_idx,
            pool,
        );

        let dispatch = match custom_objective {
            Some(c) => ObjectiveDispatch::Custom(c),
            None => ObjectiveDispatch::Builtin(&self.objective),
        };

        ob.build_tree_into_buffer(
            &self.config,
            &self.effective_reg,
            shrinkage,
            bag_rows,
            is_root_contiguous,
            self.train_rows.as_deref(),
            self.train_rows_sorted,
            &mut self.subset_ds_indices,
            &self.tree_features,
            &self.active_exec_groups,
            &self.execution_groups,
            &self.exec_group_spans,
            &self.bundle_workspaces,
            &self.layout,
            dataset,
            mappers,
            &self.monotone_constraints,
            &mut self.interaction_tracker,
            &mut self.arena.indices,
            &mut self.partitioner,
            &mut tree_rng,
            self.needs_leaf_renewal,
            dispatch,
            output_idx,
            num_outputs,
            training_scores,
            targets,
            goss_mults,
            &mut self.leaf_renewal_scratch,
            &mut self.feature_split_counts,
            &mut self.feature_gain_sums,
            pool,
            out,
        )?;

        if !update_scores {
            return Ok(());
        }

        // Update training scores: in-bag via final contiguous leaf ranges + OOB via `quant_splits`.
        let depth = out.depth;
        let ob_ref = self.oblivious_ws.as_ref().unwrap();
        let leaf_ranges = ob_ref.final_leaf_ranges(depth);
        let active = self.arena.indices.active();
        let train_rows_ref = self.train_rows.as_deref();
        let q_splits = ob_ref.quant_splits.as_slice();
        let q_cats = ob_ref.quant_cat_bitsets.as_slice();
        let q_leaves = ob_ref.quant_leaf_values.as_slice();

        let target_scores = match self.config.boosting {
            BoostingType::Gbdt | BoostingType::Dart(_) => self.scores.as_mut_slice(),
            BoostingType::Rf => self.rf_tree_sum.as_mut_slice(),
        };

        if leaf_dim == 1 {
            accumulate_oblivious_leaves_into_scores(
                leaf_ranges,
                q_leaves,
                active,
                target_scores,
                n_rows,
                num_outputs,
                1,
                output_idx,
                bag_rows,
                is_root_contiguous,
                pool,
            );
            if num_outputs == 1 {
                for &row_u32 in &active[bag_rows..n_rows] {
                    let r = row_u32 as usize;
                    let ds_row = match train_rows_ref {
                        Some(tr) => tr[r] as usize,
                        None => r,
                    };
                    let leaf_id = route_quantized_row_oblivious(dataset, ds_row, q_splits, q_cats);
                    target_scores[r] += q_leaves[leaf_id];
                }
            } else {
                for &row_u32 in &active[bag_rows..n_rows] {
                    let r = row_u32 as usize;
                    let ds_row = match train_rows_ref {
                        Some(tr) => tr[r] as usize,
                        None => r,
                    };
                    let leaf_id = route_quantized_row_oblivious(dataset, ds_row, q_splits, q_cats);
                    target_scores[r * num_outputs + output_idx] += q_leaves[leaf_id];
                }
            }
        } else {
            // Vector-leaf (`leaf_dim == num_outputs >= 2`): parallel L1d-tiled update of ALL `K`
            // output channels in one pass (`0`-ULP `1T == NT`, zero false sharing, zero allocs)!
            accumulate_oblivious_leaves_into_scores(
                leaf_ranges,
                q_leaves,
                active,
                target_scores,
                n_rows,
                num_outputs,
                leaf_dim,
                0,
                bag_rows,
                is_root_contiguous,
                pool,
            );
            for &row_u32 in &active[bag_rows..n_rows] {
                let r = row_u32 as usize;
                let ds_row = match train_rows_ref {
                    Some(tr) => tr[r] as usize,
                    None => r,
                };
                let leaf_id = route_quantized_row_oblivious(dataset, ds_row, q_splits, q_cats);
                let lv = &q_leaves[leaf_id * leaf_dim..(leaf_id + 1) * leaf_dim];
                let base = r * leaf_dim;
                for k in 0..leaf_dim {
                    target_scores[base + k] += lv[k];
                }
            }
        }

        if matches!(self.config.boosting, BoostingType::Rf) {
            let m = (self.rf_completed_rounds + 1) as f64;
            let init = self.rf_init_scores.as_slice();
            let tree_sum = self.rf_tree_sum.as_slice();
            let scores = self.scores.as_mut_slice();
            if leaf_dim >= 2 || num_outputs == 1 {
                for idx in 0..scores.len() {
                    scores[idx] = init[idx] + tree_sum[idx] / m;
                }
            } else {
                for r in 0..n_rows {
                    let idx = r * num_outputs + output_idx;
                    scores[idx] = init[idx] + tree_sum[idx] / m;
                }
            }
            if output_idx + 1 == self.trees_per_iteration {
                self.rf_completed_rounds += 1;
            }
        }

        if output_idx + 1 == self.trees_per_iteration {
            self.prepared_grad_iter = None;
        }
        Ok(())
    }

    /// Incrementally adds the most recently built oblivious or vector-leaf tree's predictions
    /// into row-major `val_scores` (`len == n_val_rows * num_outputs`) over a quantized dataset.
    pub(crate) fn update_quantized_scores_for_last_oblivious_tree(
        &self,
        dataset: &QuantizedDataset,
        output_idx: usize,
        val_scores: &mut [f64],
    ) -> Result<()> {
        const CTX: &str = "GbdtWorkspace::update_quantized_scores_for_last_oblivious_tree";
        let ob = self
            .oblivious_ws
            .as_ref()
            .ok_or_else(|| ArborError::InvalidData {
                context: CTX,
                reason: "oblivious workspace not initialized".to_string(),
            })?;
        let n_val = dataset.n_rows();
        let k_total = self.num_outputs;
        let leaf_dim = self.leaf_vector_dim;
        check_slice_shape(CTX, val_scores.len(), n_val, k_total)?;
        let q_splits = ob.quant_splits.as_slice();
        let q_cats = ob.quant_cat_bitsets.as_slice();
        let q_leaves = ob.quant_leaf_values.as_slice();
        if leaf_dim == 1 {
            for r in 0..n_val {
                let lid = route_quantized_row_oblivious(dataset, r, q_splits, q_cats);
                val_scores[r * k_total + output_idx] += q_leaves[lid];
            }
        } else {
            for r in 0..n_val {
                let lid = route_quantized_row_oblivious(dataset, r, q_splits, q_cats);
                let lv = &q_leaves[lid * leaf_dim..(lid + 1) * leaf_dim];
                let base = r * leaf_dim;
                for k in 0..leaf_dim {
                    val_scores[base + k] += lv[k];
                }
            }
        }
        Ok(())
    }

    /// Incrementally adds the most recently built oblivious tree's predictions into `val_scores`
    /// over a pre-quantized row-major validation bin matrix `eval_bins`.
    pub(crate) fn update_eval_block_scores_for_last_oblivious_tree(
        &self,
        eval_bins: &[u16],
        n_val_rows: usize,
        output_idx: usize,
        val_scores: &mut [f64],
    ) -> Result<()> {
        const CTX: &str = "GbdtWorkspace::update_eval_block_scores_for_last_oblivious_tree";
        let ob = self
            .oblivious_ws
            .as_ref()
            .ok_or_else(|| ArborError::InvalidData {
                context: CTX,
                reason: "oblivious workspace not initialized".to_string(),
            })?;
        let n_features = self.n_features;
        let k_total = self.num_outputs;
        let leaf_dim = self.leaf_vector_dim;
        check_slice_shape(CTX, eval_bins.len(), n_val_rows, n_features)?;
        check_slice_shape(CTX, val_scores.len(), n_val_rows, k_total)?;
        let q_splits = ob.quant_splits.as_slice();
        let q_cats = ob.quant_cat_bitsets.as_slice();
        let q_leaves = ob.quant_leaf_values.as_slice();
        if leaf_dim == 1 {
            for r in 0..n_val_rows {
                let lid =
                    route_eval_block_row_oblivious(eval_bins, r * n_features, q_splits, q_cats);
                val_scores[r * k_total + output_idx] += q_leaves[lid];
            }
        } else {
            for r in 0..n_val_rows {
                let lid =
                    route_eval_block_row_oblivious(eval_bins, r * n_features, q_splits, q_cats);
                let lv = &q_leaves[lid * leaf_dim..(lid + 1) * leaf_dim];
                let base = r * leaf_dim;
                for k in 0..leaf_dim {
                    val_scores[base + k] += lv[k];
                }
            }
        }
        Ok(())
    }

    /// Zero-allocation vector-leaf `FlatTree` builder (`LeafWise` / `DepthWise`, `K >= 2`).
    #[allow(clippy::too_many_arguments)]
    fn build_vector_flat_tree_opt(
        &mut self,
        iter_idx: usize,
        output_idx: usize,
        custom_objective: Option<&dyn Objective>,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: &TrainingTargets<'_>,
        pool: &ThreadPool,
        out: &mut CompiledTreeBuffer,
    ) -> Result<()> {
        const CTX: &str = "GbdtWorkspace::build_vector_flat_tree";
        self.validate_runtime_schema(CTX, dataset, mappers, pool)?;
        if output_idx != 0 {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "VectorLeaf builds 1 tree per iteration (output_idx must be 0, got {output_idx})"
                ),
            });
        }

        self.active_output_idx = 0;
        let base_rng = Xoshiro256PlusPlus::from_seed(self.config.determinism.seed);
        let stream_id = (iter_idx as u64) << 16;
        let tree_rng = base_rng.fork_stream(stream_id);

        let (bag_rows, is_root_contiguous) = if self.goss_active_this_iter {
            self.populate_goss_indices()
        } else {
            self.sample_rows_for_tree(&tree_rng)
        };
        self.last_bag_rows = bag_rows;
        self.sample_features_for_tree(&tree_rng);
        self.prepare_tree_execution_state(dataset);

        self.build_nodes.clear();
        self.interaction_tracker.reset_tree();

        let (max_leaves_limit, max_depth_limit, is_depth_wise) = match self.config.growth.policy {
            TreeGrowthPolicy::LeafWise {
                num_leaves,
                max_depth,
            } => (
                (num_leaves as usize).min(self.max_tree_leaves),
                max_depth.unwrap_or(u32::MAX),
                false,
            ),
            TreeGrowthPolicy::DepthWise {
                max_depth,
                max_leaves,
            } => (
                max_leaves.map_or(self.max_tree_leaves, |l| {
                    (l as usize).min(self.max_tree_leaves)
                }),
                max_depth,
                true,
            ),
            TreeGrowthPolicy::Oblivious { .. } => unreachable!(),
        };

        let k_outputs = self.leaf_vector_dim;
        let precision = self.config.grad_hess_precision;
        let block_size = self.config.determinism.deterministic_row_block_size;
        let n_rows = self.n_rows;
        let cat_params = CategoricalSplitParams::new(
            self.effective_reg.min_data_per_group,
            DEFAULT_MAX_CAT_THRESHOLD,
        );

        let vf = self
            .vector_flat
            .as_mut()
            .ok_or_else(|| ArborError::InvalidData {
                context: CTX,
                reason: "vector_flat workspace not initialized".to_string(),
            })?;
        vf.slot_mgr.reset();
        vf.expand_queue.clear();

        // Pack class-major iteration gradients into row-interleaved `row_gh[row * K + k]`.
        match precision {
            GradHessPrecision::F32 => pack_row_interleaved_grads(
                self.grads.as_slice(),
                n_rows,
                k_outputs,
                vf.row_gh_f32.as_mut_slice(),
                pool,
            ),
            GradHessPrecision::F64 => pack_row_interleaved_grads(
                self.grads_f64.as_slice(),
                n_rows,
                k_outputs,
                vf.row_gh_f64.as_mut_slice(),
                pool,
            ),
        }

        // Root node (id = 0).
        let root_range = NodeRange::new(0, bag_rows);
        let root_count = bag_rows as u32;
        let root_contiguous = is_root_contiguous && bag_rows == n_rows;
        {
            let active_root = &self.arena.indices.active()[..bag_rows];
            match precision {
                GradHessPrecision::F32 => {
                    if root_contiguous {
                        sum_vector_ordered_grads(
                            &vf.row_gh_f32.as_slice()[..bag_rows * k_outputs],
                            bag_rows,
                            k_outputs,
                            &mut vf.node_sums[..k_outputs],
                            block_size,
                            pool,
                        );
                    } else {
                        sum_vector_indexed_grads(
                            vf.row_gh_f32.as_slice(),
                            active_root,
                            k_outputs,
                            &mut vf.node_sums[..k_outputs],
                            block_size,
                            pool,
                        );
                    }
                }
                GradHessPrecision::F64 => {
                    if root_contiguous {
                        sum_vector_ordered_grads(
                            &vf.row_gh_f64.as_slice()[..bag_rows * k_outputs],
                            bag_rows,
                            k_outputs,
                            &mut vf.node_sums[..k_outputs],
                            block_size,
                            pool,
                        );
                    } else {
                        sum_vector_indexed_grads(
                            vf.row_gh_f64.as_slice(),
                            active_root,
                            k_outputs,
                            &mut vf.node_sums[..k_outputs],
                            block_size,
                            pool,
                        );
                    }
                }
            }
        }
        let mut root_hess_total = 0.0_f64;
        for k in 0..k_outputs {
            vf.node_bounds[k] = MonotoneBounds::UNCONSTRAINED;
            vf.node_weights[k] = compute_leaf_weight_with_bounds(
                vf.node_sums[k],
                root_count,
                &self.effective_reg,
                None,
                MonotoneBounds::UNCONSTRAINED,
            );
            root_hess_total += vf.node_sums[k].sum_hess.max(0.0);
        }

        self.build_nodes.push(BuildNode::new_leaf(
            root_range,
            0,
            LEAF_NODE_INDEX,
            HistBin {
                sum_grad: 0.0,
                sum_hess: root_hess_total,
            },
            root_count,
            vf.node_weights[0],
            MonotoneBounds::UNCONSTRAINED,
            is_root_contiguous,
        ));

        let can_grow = max_leaves_limit >= 2
            && max_depth_limit >= 1
            && root_count >= self.config.growth.min_child_samples.saturating_mul(2)
            && !self.tree_features.is_empty();

        if can_grow {
            let root_slot = vf.slot_mgr.acquire(0, None, &mut self.build_nodes);
            self.build_nodes[0].hist_slot = Some(root_slot);
            self.build_vector_node_histogram(0, root_slot, root_contiguous, dataset, pool);
            if let Some((cand, is_cat)) = self
                .find_best_vector_node_split(0, root_slot, &tree_rng, cat_params, dataset, pool)?
            {
                let vf = self.vector_flat.as_mut().unwrap();
                vf.push_queue(
                    VectorQueueEntry {
                        build_node_id: 0,
                        depth: 0,
                        split: cand,
                        is_categorical: is_cat,
                    },
                    is_depth_wise,
                );
            }
        }

        let mut current_leaves = 1usize;
        let mut order_preserving_det = self.config.determinism;
        order_preserving_det.deterministic = true;
        let use_ping_pong = !(self.needs_leaf_renewal
            && (self.effective_reg.path_smooth > 0.0
                || self.monotone_constraints.iter().any(|&s| s != 0)));

        while current_leaves < max_leaves_limit {
            let next_entry = {
                let vf = self.vector_flat.as_mut().unwrap();
                vf.pop_queue(is_depth_wise)
            };
            let Some(entry) = next_entry else {
                break;
            };

            let parent_id = entry.build_node_id;
            let parent_node = self.build_nodes[parent_id];
            if !parent_node.is_leaf() || parent_node.depth >= max_depth_limit {
                continue;
            }
            let split = entry.split;
            let feat = split.feature;
            let feat_meta = &dataset.column_metas()[feat];

            let decision = if entry.is_categorical {
                let words = usize::from(self.node_cat_bitset_words[parent_id]);
                let bs_start = parent_id * self.max_cat_words;
                self.tmp_cat_bitset.clear();
                self.tmp_cat_bitset
                    .extend_from_slice(&self.node_cat_bitsets[bs_start..bs_start + words]);
                SplitDecision {
                    kind: SplitKind::CategoricalBitset {
                        left_bitset: &self.tmp_cat_bitset[..words],
                    },
                    missing_bin: feat_meta.missing_bin,
                    default_left: split.default_left,
                }
            } else {
                SplitDecision {
                    kind: SplitKind::Numerical {
                        threshold: split.threshold_bin,
                    },
                    missing_bin: feat_meta.missing_bin,
                    default_left: split.default_left,
                }
            };

            let (left_range, right_range, child_buf_tag) = if use_ping_pong {
                if let Some(tr) = self.train_rows.as_deref() {
                    split_feature_subset_with_side(
                        &mut self.arena.indices,
                        parent_node.range,
                        parent_node.buf_tag,
                        dataset,
                        tr,
                        feat,
                        decision,
                    )?
                } else {
                    self.partitioner.split_feature_with_side(
                        &mut self.arena.indices,
                        parent_node.range,
                        parent_node.buf_tag,
                        dataset,
                        FeatureSplit::new(feat, decision),
                        &order_preserving_det,
                        pool,
                    )?
                }
            } else {
                let (l, r) = if let Some(tr) = self.train_rows.as_deref() {
                    split_feature_subset(
                        &mut self.arena.indices,
                        parent_node.range,
                        dataset,
                        tr,
                        feat,
                        decision,
                    )?
                } else {
                    self.partitioner.split_feature(
                        &mut self.arena.indices,
                        parent_node.range,
                        dataset,
                        FeatureSplit::new(feat, decision),
                        &order_preserving_det,
                        pool,
                    )?
                };
                (l, r, 0u8)
            };

            let left_id = self.build_nodes.len();
            let right_id = left_id + 1;
            let child_depth = parent_node.depth + 1;
            let n_l = left_range.len as u32;
            let n_r = right_range.len as u32;

            // Compute exact child vector sums (smaller child directly + guarded parent - smaller).
            let left_smaller = n_l <= n_r;
            let (small_range, large_range) = if left_smaller {
                (left_range, right_range)
            } else {
                (right_range, left_range)
            };
            let mono = self.monotone_sign(feat);
            {
                let vf = self.vector_flat.as_mut().unwrap();
                let child_indices = indices_side(&self.arena.indices, child_buf_tag);
                match precision {
                    GradHessPrecision::F32 => sum_vector_indexed_grads(
                        vf.row_gh_f32.as_slice(),
                        &child_indices[small_range.as_range()],
                        k_outputs,
                        &mut vf.tmp_sum_a,
                        block_size,
                        pool,
                    ),
                    GradHessPrecision::F64 => sum_vector_indexed_grads(
                        vf.row_gh_f64.as_slice(),
                        &child_indices[small_range.as_range()],
                        k_outputs,
                        &mut vf.tmp_sum_a,
                        block_size,
                        pool,
                    ),
                }
                let p_off = parent_id * k_outputs;
                let mut need_recompute = false;
                for k in 0..k_outputs {
                    let p_s = vf.node_sums[p_off + k];
                    let s_s = vf.tmp_sum_a[k];
                    let diff = HistBin::subtract(p_s, s_s);
                    if scalar_diff_cancelled(p_s, s_s, diff) {
                        need_recompute = true;
                        break;
                    }
                    vf.tmp_sum_b[k] = diff;
                }
                if need_recompute {
                    match precision {
                        GradHessPrecision::F32 => sum_vector_indexed_grads(
                            vf.row_gh_f32.as_slice(),
                            &child_indices[large_range.as_range()],
                            k_outputs,
                            &mut vf.tmp_sum_b,
                            block_size,
                            pool,
                        ),
                        GradHessPrecision::F64 => sum_vector_indexed_grads(
                            vf.row_gh_f64.as_slice(),
                            &child_indices[large_range.as_range()],
                            k_outputs,
                            &mut vf.tmp_sum_b,
                            block_size,
                            pool,
                        ),
                    }
                }
                let eff_reg_split = if entry.is_categorical {
                    RegularizationConfig {
                        reg_lambda: self.effective_reg.reg_lambda + self.effective_reg.cat_l2,
                        ..self.effective_reg
                    }
                } else {
                    self.effective_reg
                };
                let l_off = left_id * k_outputs;
                let r_off = right_id * k_outputs;
                let mut l_hess = 0.0_f64;
                let mut r_hess = 0.0_f64;
                for k in 0..k_outputs {
                    let (sl, sr) = if left_smaller {
                        (vf.tmp_sum_a[k], vf.tmp_sum_b[k])
                    } else {
                        (vf.tmp_sum_b[k], vf.tmp_sum_a[k])
                    };
                    vf.node_sums[l_off + k] = sl;
                    vf.node_sums[r_off + k] = sr;
                    l_hess += sl.sum_hess.max(0.0);
                    r_hess += sr.sum_hess.max(0.0);

                    let pw = vf.node_weights[p_off + k];
                    let pb = vf.node_bounds[p_off + k];
                    let wl = compute_leaf_weight_with_bounds(sl, n_l, &eff_reg_split, Some(pw), pb);
                    let wr = compute_leaf_weight_with_bounds(sr, n_r, &eff_reg_split, Some(pw), pb);
                    let (bl, br) = pb.propagate(mono, wl, wr)?;
                    vf.node_weights[l_off + k] = wl;
                    vf.node_weights[r_off + k] = wr;
                    vf.node_bounds[l_off + k] = bl;
                    vf.node_bounds[r_off + k] = br;
                }

                // Mark parent internal and push left/right children.
                self.build_nodes[parent_id].split_feature = feat as u32;
                self.build_nodes[parent_id].split_threshold_bin = split.threshold_bin;
                self.build_nodes[parent_id].split_default_left = split.default_left;
                self.build_nodes[parent_id].split_is_categorical = entry.is_categorical;
                self.build_nodes[parent_id].split_gain = split.gain;
                self.build_nodes[parent_id].left_child = left_id as u32;
                self.build_nodes[parent_id].right_child = right_id as u32;

                self.build_nodes.push(
                    BuildNode::new_leaf(
                        left_range,
                        child_depth,
                        parent_id as u32,
                        HistBin {
                            sum_grad: 0.0,
                            sum_hess: l_hess,
                        },
                        n_l,
                        vf.node_weights[l_off],
                        MonotoneBounds::UNCONSTRAINED,
                        parent_node.range_sorted,
                    )
                    .with_buf_tag(child_buf_tag),
                );
                self.build_nodes.push(
                    BuildNode::new_leaf(
                        right_range,
                        child_depth,
                        parent_id as u32,
                        HistBin {
                            sum_grad: 0.0,
                            sum_hess: r_hess,
                        },
                        n_r,
                        vf.node_weights[r_off],
                        MonotoneBounds::UNCONSTRAINED,
                        parent_node.range_sorted,
                    )
                    .with_buf_tag(child_buf_tag),
                );
            }

            if self.interaction_tracker.is_active() {
                self.interaction_tracker
                    .propagate_split(parent_id, feat, left_id, right_id)?;
            }
            current_leaves += 1;

            let can_expand_more =
                current_leaves < max_leaves_limit && child_depth < max_depth_limit;
            let parent_slot_opt = self.build_nodes[parent_id].hist_slot.take();
            if !can_expand_more {
                if let Some(ps) = parent_slot_opt {
                    self.vector_flat.as_mut().unwrap().slot_mgr.release(ps);
                }
                continue;
            }

            let min_split_samples = self.config.growth.min_child_samples.saturating_mul(2);
            let small_id = if left_smaller { left_id } else { right_id };
            let large_id = if left_smaller { right_id } else { left_id };
            let small_can = self.build_nodes[small_id].count >= min_split_samples;
            let large_can = self.build_nodes[large_id].count >= min_split_samples;

            if !small_can && !large_can {
                if let Some(ps) = parent_slot_opt {
                    self.vector_flat.as_mut().unwrap().slot_mgr.release(ps);
                }
                continue;
            }

            let can_subtract = parent_slot_opt.is_some()
                && parent_node.sub_depth < self.max_sub_depth
                && large_can;

            if can_subtract {
                let parent_slot = parent_slot_opt.unwrap();
                let small_slot = self.vector_flat.as_mut().unwrap().slot_mgr.acquire(
                    small_id,
                    Some(parent_slot),
                    &mut self.build_nodes,
                );
                self.build_nodes[small_id].hist_slot = Some(small_slot);
                self.build_nodes[small_id].sub_depth = 0;
                self.build_vector_node_histogram(small_id, small_slot, false, dataset, pool);

                // Transfer parent slot to large child and fuse guarded subtraction + sibling split
                // scanning in ONE L1d-hot barrier when `colsample_bynode >= 1.0` & no interaction
                // constraints (`0`-ULP `1T == NT`, zero heap allocs).
                self.vector_flat
                    .as_mut()
                    .unwrap()
                    .slot_mgr
                    .transfer(parent_slot, large_id);
                self.build_nodes[large_id].hist_slot = Some(parent_slot);
                self.build_nodes[large_id].sub_depth = parent_node.sub_depth.saturating_add(1);

                if self.config.colsample_bynode >= 1.0 && !self.interaction_tracker.is_active() {
                    let (small_best, large_best) = self.subtract_and_find_best_vector_splits(
                        parent_slot,
                        small_slot,
                        small_id,
                        large_id,
                        small_can,
                        cat_params,
                        dataset,
                        pool,
                    )?;
                    if let Some((cand, is_cat)) = small_best {
                        self.vector_flat.as_mut().unwrap().push_queue(
                            VectorQueueEntry {
                                build_node_id: small_id,
                                depth: child_depth,
                                split: cand,
                                is_categorical: is_cat,
                            },
                            is_depth_wise,
                        );
                    } else if let Some(s) = self.build_nodes[small_id].hist_slot.take() {
                        self.vector_flat.as_mut().unwrap().slot_mgr.release(s);
                    }
                    if let Some((cand, is_cat)) = large_best {
                        self.vector_flat.as_mut().unwrap().push_queue(
                            VectorQueueEntry {
                                build_node_id: large_id,
                                depth: child_depth,
                                split: cand,
                                is_categorical: is_cat,
                            },
                            is_depth_wise,
                        );
                    } else if let Some(s) = self.build_nodes[large_id].hist_slot.take() {
                        self.vector_flat.as_mut().unwrap().slot_mgr.release(s);
                    }
                } else {
                    self.subtract_vector_node_histogram_in_place(
                        parent_slot,
                        small_slot,
                        large_id,
                        dataset,
                        pool,
                    );
                    if small_can {
                        if let Some((cand, is_cat)) = self.find_best_vector_node_split(
                            small_id, small_slot, &tree_rng, cat_params, dataset, pool,
                        )? {
                            self.vector_flat.as_mut().unwrap().push_queue(
                                VectorQueueEntry {
                                    build_node_id: small_id,
                                    depth: child_depth,
                                    split: cand,
                                    is_categorical: is_cat,
                                },
                                is_depth_wise,
                            );
                        } else if let Some(s) = self.build_nodes[small_id].hist_slot.take() {
                            self.vector_flat.as_mut().unwrap().slot_mgr.release(s);
                        }
                    } else if let Some(s) = self.build_nodes[small_id].hist_slot.take() {
                        self.vector_flat.as_mut().unwrap().slot_mgr.release(s);
                    }

                    if let Some((cand, is_cat)) = self.find_best_vector_node_split(
                        large_id,
                        parent_slot,
                        &tree_rng,
                        cat_params,
                        dataset,
                        pool,
                    )? {
                        self.vector_flat.as_mut().unwrap().push_queue(
                            VectorQueueEntry {
                                build_node_id: large_id,
                                depth: child_depth,
                                split: cand,
                                is_categorical: is_cat,
                            },
                            is_depth_wise,
                        );
                    } else if let Some(s) = self.build_nodes[large_id].hist_slot.take() {
                        self.vector_flat.as_mut().unwrap().slot_mgr.release(s);
                    }
                }
            } else {
                if let Some(ps) = parent_slot_opt {
                    self.vector_flat.as_mut().unwrap().slot_mgr.release(ps);
                }
                for cid in [left_id, right_id] {
                    if self.build_nodes[cid].count < min_split_samples {
                        continue;
                    }
                    let c_slot = self.vector_flat.as_mut().unwrap().slot_mgr.acquire(
                        cid,
                        None,
                        &mut self.build_nodes,
                    );
                    self.build_nodes[cid].hist_slot = Some(c_slot);
                    self.build_nodes[cid].sub_depth = 0;
                    self.build_vector_node_histogram(cid, c_slot, false, dataset, pool);
                    if let Some((cand, is_cat)) = self.find_best_vector_node_split(
                        cid, c_slot, &tree_rng, cat_params, dataset, pool,
                    )? {
                        self.vector_flat.as_mut().unwrap().push_queue(
                            VectorQueueEntry {
                                build_node_id: cid,
                                depth: child_depth,
                                split: cand,
                                is_categorical: is_cat,
                            },
                            is_depth_wise,
                        );
                    } else if let Some(s) = self.build_nodes[cid].hist_slot.take() {
                        self.vector_flat.as_mut().unwrap().slot_mgr.release(s);
                    }
                }
            }
        }

        // Optional exact zero-allocation multi-output leaf renewal (e.g. `MultiQuantile`).
        if self.needs_leaf_renewal {
            self.renew_vector_flat_leaves(custom_objective, targets, pool)?;
        }

        // Compile BFS topological vector-leaf `FlatTree` into `out` and `self.quant_nodes`.
        self.compile_vector_bfs_into_buffer(dataset, mappers, out)?;

        // Update ALL `K` training score channels (in-bag + OOB).
        self.update_scores_after_vector_flat_tree(bag_rows, dataset, pool)?;

        self.prepared_grad_iter = None;
        Ok(())
    }

    fn build_vector_node_histogram(
        &mut self,
        node_id: usize,
        slot: usize,
        contiguous_root: bool,
        dataset: &QuantizedDataset,
        pool: &ThreadPool,
    ) {
        let vf = self.vector_flat.as_mut().unwrap();
        let k_outputs = vf.k_outputs;
        let kernel_backend = vf.kernel_backend;
        let node = self.build_nodes[node_id];
        let range = node.range;
        let active = indices_side(&self.arena.indices, node.buf_tag);
        let local_idxs = &active[range.as_range()];
        let has_subset = self.train_rows.is_some();
        let ds_contiguous = contiguous_root && !has_subset;
        let ds_sorted = !has_subset || self.train_rows_sorted;
        if let Some(tr) = self.train_rows.as_deref() {
            if contiguous_root {
                self.subset_ds_indices[..range.len].copy_from_slice(&tr[range.as_range()]);
            } else {
                for (dst, &local) in self.subset_ds_indices[..range.len]
                    .iter_mut()
                    .zip(local_idxs.iter())
                {
                    *dst = tr[local as usize];
                }
            }
        }
        let idxs = if has_subset {
            &self.subset_ds_indices[..range.len]
        } else {
            local_idxs
        };
        let precision = self.config.grad_hess_precision;
        let slot_bin_stride = vf.slot_bin_stride;
        let slot_cnt_stride = vf.total_padded_bins;

        if !contiguous_root {
            match precision {
                GradHessPrecision::F32 => gather_vector_ordered_grads(
                    vf.row_gh_f32.as_slice(),
                    local_idxs,
                    k_outputs,
                    &mut vf.ordered_gh_f32.as_mut_slice()[..range.len * k_outputs],
                    pool,
                ),
                GradHessPrecision::F64 => gather_vector_ordered_grads(
                    vf.row_gh_f64.as_slice(),
                    local_idxs,
                    k_outputs,
                    &mut vf.ordered_gh_f64.as_mut_slice()[..range.len * k_outputs],
                    pool,
                ),
            }
        }

        let n_active_groups = self.active_exec_groups.len();
        let b_row = self.config.determinism.deterministic_row_block_size.max(1);
        let num_blocks = range.len.div_ceil(b_row);
        let want_two_stripe = range.len >= VECTOR_TWO_STRIPE_MIN_ROWS
            && num_blocks >= 2
            && n_active_groups > 0
            && n_active_groups <= MAX_PARALLEL_SLOTS
            && if self.config.determinism.deterministic {
                self.tree_features.len() <= MAX_PARALLEL_SLOTS
            } else {
                pool.num_threads() > 1 && n_active_groups < pool.num_threads().saturating_mul(2)
            };

        if want_two_stripe && let Some(tmp_slot) = vf.slot_mgr.try_acquire_temp() {
            let mid = (num_blocks / 2) * b_row;
            let len_0 = mid;
            let len_1 = range.len - mid;
            let idxs_0 = &idxs[..mid];
            let idxs_1 = &idxs[mid..];

            match precision {
                GradHessPrecision::F32 => {
                    let gh_all = if contiguous_root {
                        &vf.row_gh_f32.as_slice()[..range.len * k_outputs]
                    } else {
                        &vf.ordered_gh_f32.as_slice()[..range.len * k_outputs]
                    };
                    sum_vector_ordered_grads(
                        &gh_all[..mid * k_outputs],
                        len_0,
                        k_outputs,
                        &mut vf.stripe_sums[..k_outputs],
                        b_row,
                        pool,
                    );
                    sum_vector_ordered_grads(
                        &gh_all[mid * k_outputs..],
                        len_1,
                        k_outputs,
                        &mut vf.stripe_sums[k_outputs..2 * k_outputs],
                        b_row,
                        pool,
                    );
                }
                GradHessPrecision::F64 => {
                    let gh_all = if contiguous_root {
                        &vf.row_gh_f64.as_slice()[..range.len * k_outputs]
                    } else {
                        &vf.ordered_gh_f64.as_slice()[..range.len * k_outputs]
                    };
                    sum_vector_ordered_grads(
                        &gh_all[..mid * k_outputs],
                        len_0,
                        k_outputs,
                        &mut vf.stripe_sums[..k_outputs],
                        b_row,
                        pool,
                    );
                    sum_vector_ordered_grads(
                        &gh_all[mid * k_outputs..],
                        len_1,
                        k_outputs,
                        &mut vf.stripe_sums[k_outputs..2 * k_outputs],
                        b_row,
                        pool,
                    );
                }
            }

            let sums_0 = &vf.stripe_sums[..k_outputs];
            let sums_1 = &vf.stripe_sums[k_outputs..2 * k_outputs];
            let (slot_bins, tmp_bins) = if slot < tmp_slot {
                let (lo, hi) = vf
                    .hist_bins
                    .as_mut_slice()
                    .split_at_mut(tmp_slot * slot_bin_stride);
                (
                    &mut lo[slot * slot_bin_stride..(slot + 1) * slot_bin_stride],
                    &mut hi[..slot_bin_stride],
                )
            } else {
                let (lo, hi) = vf
                    .hist_bins
                    .as_mut_slice()
                    .split_at_mut(slot * slot_bin_stride);
                (
                    &mut hi[..slot_bin_stride],
                    &mut lo[tmp_slot * slot_bin_stride..(tmp_slot + 1) * slot_bin_stride],
                )
            };
            let (slot_counts, tmp_counts) = if slot < tmp_slot {
                let (lo, hi) = vf
                    .hist_counts
                    .as_mut_slice()
                    .split_at_mut(tmp_slot * slot_cnt_stride);
                (
                    &mut lo[slot * slot_cnt_stride..(slot + 1) * slot_cnt_stride],
                    &mut hi[..slot_cnt_stride],
                )
            } else {
                let (lo, hi) = vf
                    .hist_counts
                    .as_mut_slice()
                    .split_at_mut(slot * slot_cnt_stride);
                (
                    &mut hi[..slot_cnt_stride],
                    &mut lo[tmp_slot * slot_cnt_stride..(tmp_slot + 1) * slot_cnt_stride],
                )
            };

            let total_units = n_active_groups * 2;
            let est_work = range
                .len
                .saturating_mul(n_active_groups)
                .saturating_mul(k_outputs);
            let eff_t = (est_work / 4_096)
                .min(pool.num_threads())
                .min(total_units)
                .max(1);
            let eff_l1d = self.topology.effective_l1d_per_thread(eff_t);

            if eff_t <= 1 {
                for (stripe_id, (dst_b_all, dst_c_all, s_idxs, s_contig, s_sums)) in [
                    (
                        slot_bins as &mut [HistBin],
                        slot_counts as &mut [u32],
                        idxs_0,
                        ds_contiguous.then_some(range.start),
                        sums_0,
                    ),
                    (
                        tmp_bins as &mut [HistBin],
                        tmp_counts as &mut [u32],
                        idxs_1,
                        ds_contiguous.then_some(range.start + mid),
                        sums_1,
                    ),
                ]
                .into_iter()
                .enumerate()
                {
                    let (gh_lo, gh_hi) = if stripe_id == 0 {
                        (0, mid * k_outputs)
                    } else {
                        (mid * k_outputs, range.len * k_outputs)
                    };
                    for &g_u32 in &self.active_exec_groups {
                        let g_idx = g_u32 as usize;
                        let group = self.execution_groups[g_idx];
                        let span = self.exec_group_spans[g_idx];
                        let gb = &mut dst_b_all[span.slot_start * k_outputs
                            ..(span.slot_start + span.slot_len) * k_outputs];
                        let gc = &mut dst_c_all[span.slot_start..span.slot_start + span.slot_len];
                        match precision {
                            GradHessPrecision::F32 => {
                                let gh = if contiguous_root {
                                    &vf.row_gh_f32.as_slice()[gh_lo..gh_hi]
                                } else {
                                    &vf.ordered_gh_f32.as_slice()[gh_lo..gh_hi]
                                };
                                build_vector_exec_group_tiled(
                                    group,
                                    span,
                                    dataset,
                                    &self.layout,
                                    &self.bundle_workspaces,
                                    s_idxs,
                                    s_contig,
                                    ds_sorted,
                                    gh,
                                    k_outputs,
                                    eff_l1d,
                                    s_sums,
                                    gb,
                                    gc,
                                );
                            }
                            GradHessPrecision::F64 => {
                                let gh = if contiguous_root {
                                    &vf.row_gh_f64.as_slice()[gh_lo..gh_hi]
                                } else {
                                    &vf.ordered_gh_f64.as_slice()[gh_lo..gh_hi]
                                };
                                build_vector_exec_group_tiled(
                                    group,
                                    span,
                                    dataset,
                                    &self.layout,
                                    &self.bundle_workspaces,
                                    s_idxs,
                                    s_contig,
                                    ds_sorted,
                                    gh,
                                    k_outputs,
                                    eff_l1d,
                                    s_sums,
                                    gb,
                                    gc,
                                );
                            }
                        }
                    }
                }
            } else {
                // Single unified `(stripe, group)` LPT queue (`0`-ULP `1T == NT`, zero heap allocs).
                type VecStripeGroupUnit<'a> = (u8, usize, &'a mut [HistBin], &'a mut [u32]);
                let mut units: [CacheLineAligned<Mutex<Option<VecStripeGroupUnit<'_>>>>;
                    MAX_PARALLEL_SLOTS * 2] =
                    [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_PARALLEL_SLOTS * 2];
                let mut weights = [0usize; MAX_PARALLEL_SLOTS * 2];
                let mut order = [0u8; MAX_PARALLEL_SLOTS * 2];
                let mut u_len = 0usize;
                let n_rows_total = self.n_rows;

                {
                    let mut rest_b0: &mut [HistBin] = slot_bins;
                    let mut rest_c0: &mut [u32] = slot_counts;
                    let mut pos0 = 0usize;
                    let mut rest_b1: &mut [HistBin] = tmp_bins;
                    let mut rest_c1: &mut [u32] = tmp_counts;
                    let mut pos1 = 0usize;

                    for &g_u32 in &self.active_exec_groups {
                        let g_idx = g_u32 as usize;
                        let span = self.exec_group_spans[g_idx];
                        let skip0 = span.slot_start - pos0;
                        let (_, ab0) = rest_b0.split_at_mut(skip0 * k_outputs);
                        let (_, ac0) = rest_c0.split_at_mut(skip0);
                        let (gb0, tb0) = ab0.split_at_mut(span.slot_len * k_outputs);
                        let (gc0, tc0) = ac0.split_at_mut(span.slot_len);
                        rest_b0 = tb0;
                        rest_c0 = tc0;
                        pos0 = span.slot_start + span.slot_len;

                        *units[u_len].get_mut().unwrap_or_else(|e| e.into_inner()) =
                            Some((0u8, g_idx, gb0, gc0));
                        weights[u_len] =
                            self.exec_group_profiles[g_idx].estimate_weight(len_0, n_rows_total);
                        order[u_len] = u_len as u8;
                        u_len += 1;

                        let skip1 = span.slot_start - pos1;
                        let (_, ab1) = rest_b1.split_at_mut(skip1 * k_outputs);
                        let (_, ac1) = rest_c1.split_at_mut(skip1);
                        let (gb1, tb1) = ab1.split_at_mut(span.slot_len * k_outputs);
                        let (gc1, tc1) = ac1.split_at_mut(span.slot_len);
                        rest_b1 = tb1;
                        rest_c1 = tc1;
                        pos1 = span.slot_start + span.slot_len;

                        *units[u_len].get_mut().unwrap_or_else(|e| e.into_inner()) =
                            Some((1u8, g_idx, gb1, gc1));
                        weights[u_len] =
                            self.exec_group_profiles[g_idx].estimate_weight(len_1, n_rows_total);
                        order[u_len] = u_len as u8;
                        u_len += 1;
                    }
                }

                sort_lpt_order_desc(&mut order[..u_len], &weights[..u_len]);

                let next_u = AtomicUsize::new(0);
                let order_slice = &order[..u_len];
                let exec_groups_ref = self.execution_groups.as_slice();
                let exec_spans_ref = self.exec_group_spans.as_slice();
                let layout_ref = &self.layout;
                let bw_ref = self.bundle_workspaces.as_slice();
                let row_gh_f32_ref = vf.row_gh_f32.as_slice();
                let ord_gh_f32_ref = vf.ordered_gh_f32.as_slice();
                let row_gh_f64_ref = vf.row_gh_f64.as_slice();
                let ord_gh_f64_ref = vf.ordered_gh_f64.as_slice();

                pool.broadcast_up_to(eff_t, |_tid, _| {
                    loop {
                        let pos = next_u.fetch_add(1, Ordering::Relaxed);
                        if pos >= u_len {
                            return;
                        }
                        let u = usize::from(order_slice[pos]);
                        let Some((stripe_id, g_idx, gb, gc)) =
                            units[u].lock().unwrap_or_else(|e| e.into_inner()).take()
                        else {
                            continue;
                        };
                        let group = exec_groups_ref[g_idx];
                        let span = exec_spans_ref[g_idx];
                        let (s_idxs, s_contig, s_sums, gh_lo, gh_hi) = if stripe_id == 0 {
                            (
                                idxs_0,
                                ds_contiguous.then_some(range.start),
                                sums_0,
                                0usize,
                                mid * k_outputs,
                            )
                        } else {
                            (
                                idxs_1,
                                ds_contiguous.then_some(range.start + mid),
                                sums_1,
                                mid * k_outputs,
                                range.len * k_outputs,
                            )
                        };
                        match precision {
                            GradHessPrecision::F32 => {
                                let gh = if contiguous_root {
                                    &row_gh_f32_ref[gh_lo..gh_hi]
                                } else {
                                    &ord_gh_f32_ref[gh_lo..gh_hi]
                                };
                                build_vector_exec_group_tiled(
                                    group, span, dataset, layout_ref, bw_ref, s_idxs, s_contig,
                                    ds_sorted, gh, k_outputs, eff_l1d, s_sums, gb, gc,
                                );
                            }
                            GradHessPrecision::F64 => {
                                let gh = if contiguous_root {
                                    &row_gh_f64_ref[gh_lo..gh_hi]
                                } else {
                                    &ord_gh_f64_ref[gh_lo..gh_hi]
                                };
                                build_vector_exec_group_tiled(
                                    group, span, dataset, layout_ref, bw_ref, s_idxs, s_contig,
                                    ds_sorted, gh, k_outputs, eff_l1d, s_sums, gb, gc,
                                );
                            }
                        }
                    }
                });
            }

            // Merge `slot += tmp_slot` across active features (`0`-ULP `1T == NT`).
            let layout_feats = self.layout.features();
            let col_metas = dataset.column_metas();
            let ordered_feats = self.tree_features_slot_ordered.as_slice();
            let n_feats = ordered_feats.len();
            let merge_items = slot_cnt_stride.saturating_mul(k_outputs);
            let merge_threads = (merge_items / 4_096)
                .min(pool.num_threads())
                .min(n_feats)
                .min(MAX_PARALLEL_SLOTS);
            if merge_threads >= 2 && n_feats >= 4 {
                type MergeChunk<'a> = (usize, usize, usize, &'a mut [HistBin], &'a mut [u32]);
                let mut m_slots: [CacheLineAligned<Mutex<Option<MergeChunk<'_>>>>;
                    MAX_PARALLEL_SLOTS] =
                    [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_PARALLEL_SLOTS];
                let mut rest_b: &mut [HistBin] = slot_bins;
                let mut rest_c: &mut [u32] = slot_counts;
                let mut cur_slot_pos = 0usize;
                let base = n_feats / merge_threads;
                let rem = n_feats % merge_threads;
                let mut f_start = 0usize;
                let mut actual_chunks = 0usize;
                for c_idx in 0..merge_threads {
                    let f_len = base + usize::from(c_idx < rem);
                    if f_len == 0 {
                        continue;
                    }
                    let f_end = f_start + f_len;
                    let first_off = layout_feats[ordered_feats[f_start]].slot_offset;
                    let last_f = ordered_feats[f_end - 1];
                    let last_end =
                        layout_feats[last_f].slot_offset + usize::from(col_metas[last_f].num_bins);
                    let skip = first_off - cur_slot_pos;
                    let span_len = last_end - first_off;
                    let (_, ab) = rest_b.split_at_mut(skip * k_outputs);
                    let (_, ac) = rest_c.split_at_mut(skip);
                    let (hb, tb) = ab.split_at_mut(span_len * k_outputs);
                    let (hc, tc) = ac.split_at_mut(span_len);
                    rest_b = tb;
                    rest_c = tc;
                    cur_slot_pos = last_end;
                    *m_slots[actual_chunks]
                        .get_mut()
                        .unwrap_or_else(|e| e.into_inner()) =
                        Some((f_start, f_end, first_off, hb, hc));
                    actual_chunks += 1;
                    f_start = f_end;
                }
                let next_c = AtomicUsize::new(0);
                let tmp_b_ref: &[HistBin] = tmp_bins;
                let tmp_c_ref: &[u32] = tmp_counts;
                pool.broadcast_up_to(pool.num_threads().min(actual_chunks), |_tid, _| {
                    loop {
                        let cid = next_c.fetch_add(1, Ordering::Relaxed);
                        if cid >= actual_chunks {
                            return;
                        }
                        let Some((fs, fe, base_off, lb_chunk, lc_chunk)) = m_slots[cid]
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .take()
                        else {
                            continue;
                        };
                        for &f in &ordered_feats[fs..fe] {
                            let off = layout_feats[f].slot_offset;
                            let rel = off - base_off;
                            let nb = usize::from(col_metas[f].num_bins);
                            let _ = merge_vector_histograms_in_place(
                                &mut lb_chunk[rel * k_outputs..(rel + nb) * k_outputs],
                                &mut lc_chunk[rel..rel + nb],
                                &tmp_b_ref[off * k_outputs..(off + nb) * k_outputs],
                                &tmp_c_ref[off..off + nb],
                                nb,
                                k_outputs,
                                kernel_backend,
                            );
                        }
                    }
                });
            } else {
                for &f in ordered_feats {
                    let off = layout_feats[f].slot_offset;
                    let nb = usize::from(col_metas[f].num_bins);
                    let _ = merge_vector_histograms_in_place(
                        &mut slot_bins[off * k_outputs..(off + nb) * k_outputs],
                        &mut slot_counts[off..off + nb],
                        &tmp_bins[off * k_outputs..(off + nb) * k_outputs],
                        &tmp_counts[off..off + nb],
                        nb,
                        k_outputs,
                        kernel_backend,
                    );
                }
            }

            vf.slot_mgr.release(tmp_slot);
            return;
        }

        let n_sums = &vf.node_sums[node_id * k_outputs..(node_id + 1) * k_outputs];
        let slot_bins =
            &mut vf.hist_bins.as_mut_slice()[slot * slot_bin_stride..(slot + 1) * slot_bin_stride];
        let slot_counts = &mut vf.hist_counts.as_mut_slice()
            [slot * slot_cnt_stride..(slot + 1) * slot_cnt_stride];
        let est_work = range
            .len
            .saturating_mul(n_active_groups)
            .saturating_mul(k_outputs);
        let hist_threads = (est_work / 4_096)
            .min(pool.num_threads())
            .min(n_active_groups);

        if hist_threads <= 1 {
            let eff_l1d = self.topology.effective_l1d_per_thread(1);
            for &g_u32 in &self.active_exec_groups {
                let g_idx = g_u32 as usize;
                let group = self.execution_groups[g_idx];
                let span = self.exec_group_spans[g_idx];
                let gb = &mut slot_bins
                    [span.slot_start * k_outputs..(span.slot_start + span.slot_len) * k_outputs];
                let gc = &mut slot_counts[span.slot_start..span.slot_start + span.slot_len];
                match precision {
                    GradHessPrecision::F32 => {
                        let gh = if contiguous_root {
                            &vf.row_gh_f32.as_slice()[..range.len * k_outputs]
                        } else {
                            &vf.ordered_gh_f32.as_slice()[..range.len * k_outputs]
                        };
                        build_vector_exec_group_tiled(
                            group,
                            span,
                            dataset,
                            &self.layout,
                            &self.bundle_workspaces,
                            idxs,
                            ds_contiguous.then_some(range.start),
                            ds_sorted,
                            gh,
                            k_outputs,
                            eff_l1d,
                            n_sums,
                            gb,
                            gc,
                        );
                    }
                    GradHessPrecision::F64 => {
                        let gh = if contiguous_root {
                            &vf.row_gh_f64.as_slice()[..range.len * k_outputs]
                        } else {
                            &vf.ordered_gh_f64.as_slice()[..range.len * k_outputs]
                        };
                        build_vector_exec_group_tiled(
                            group,
                            span,
                            dataset,
                            &self.layout,
                            &self.bundle_workspaces,
                            idxs,
                            ds_contiguous.then_some(range.start),
                            ds_sorted,
                            gh,
                            k_outputs,
                            eff_l1d,
                            n_sums,
                            gb,
                            gc,
                        );
                    }
                }
            }
            return;
        }

        // Parallel column/bundle-group histogram build in LPT-ordered waves (`0`-ULP `1T == NT`,
        // zero heap allocations, `#![forbid(unsafe_code)]`).
        type VecGroupUnit<'a> = (usize, &'a mut [HistBin], &'a mut [u32]);
        let mut rest_bins: &mut [HistBin] = slot_bins;
        let mut rest_counts: &mut [u32] = slot_counts;
        let mut slot_pos = 0usize;
        let mut grp_cursor = 0usize;
        let n_rows_total = self.n_rows;

        while grp_cursor < n_active_groups {
            let mut wave_slots: [CacheLineAligned<Mutex<Option<VecGroupUnit<'_>>>>;
                MAX_PARALLEL_SLOTS] =
                [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_PARALLEL_SLOTS];
            let mut weights = [0usize; MAX_PARALLEL_SLOTS];
            let mut order = [0u8; MAX_PARALLEL_SLOTS];
            let mut wave_len = 0usize;

            while grp_cursor < n_active_groups && wave_len < MAX_PARALLEL_SLOTS {
                let g_idx = self.active_exec_groups[grp_cursor] as usize;
                let span = self.exec_group_spans[g_idx];
                let skip = span.slot_start - slot_pos;
                let (_, ab) = rest_bins.split_at_mut(skip * k_outputs);
                let (_, ac) = rest_counts.split_at_mut(skip);
                let (gb, tb) = ab.split_at_mut(span.slot_len * k_outputs);
                let (gc, tc) = ac.split_at_mut(span.slot_len);
                rest_bins = tb;
                rest_counts = tc;
                slot_pos = span.slot_start + span.slot_len;

                *wave_slots[wave_len]
                    .get_mut()
                    .unwrap_or_else(|e| e.into_inner()) = Some((g_idx, gb, gc));
                weights[wave_len] =
                    self.exec_group_profiles[g_idx].estimate_weight(range.len, n_rows_total);
                order[wave_len] = wave_len as u8;
                wave_len += 1;
                grp_cursor += 1;
            }

            if wave_len == 0 {
                break;
            }
            // Insertion sort `order[..wave_len]` by descending estimated work (LPT scheduling).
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
            let eff_t = hist_threads.min(wave_len);
            let eff_l1d = self.topology.effective_l1d_per_thread(eff_t);
            let order_slice = &order[..wave_len];
            let exec_groups_ref = self.execution_groups.as_slice();
            let exec_spans_ref = self.exec_group_spans.as_slice();
            let layout_ref = &self.layout;
            let bw_ref = self.bundle_workspaces.as_slice();
            let row_gh_f32_ref = vf.row_gh_f32.as_slice();
            let ord_gh_f32_ref = vf.ordered_gh_f32.as_slice();
            let row_gh_f64_ref = vf.row_gh_f64.as_slice();
            let ord_gh_f64_ref = vf.ordered_gh_f64.as_slice();

            pool.broadcast_up_to(eff_t, |_tid, _| {
                loop {
                    let pos = next_u.fetch_add(1, Ordering::Relaxed);
                    if pos >= wave_len {
                        return;
                    }
                    let u = usize::from(order_slice[pos]);
                    let Some((g_idx, gb, gc)) = wave_slots[u]
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .take()
                    else {
                        continue;
                    };
                    let group = exec_groups_ref[g_idx];
                    let span = exec_spans_ref[g_idx];
                    match precision {
                        GradHessPrecision::F32 => {
                            let gh = if contiguous_root {
                                &row_gh_f32_ref[..range.len * k_outputs]
                            } else {
                                &ord_gh_f32_ref[..range.len * k_outputs]
                            };
                            build_vector_exec_group_tiled(
                                group,
                                span,
                                dataset,
                                layout_ref,
                                bw_ref,
                                idxs,
                                ds_contiguous.then_some(range.start),
                                ds_sorted,
                                gh,
                                k_outputs,
                                eff_l1d,
                                n_sums,
                                gb,
                                gc,
                            );
                        }
                        GradHessPrecision::F64 => {
                            let gh = if contiguous_root {
                                &row_gh_f64_ref[..range.len * k_outputs]
                            } else {
                                &ord_gh_f64_ref[..range.len * k_outputs]
                            };
                            build_vector_exec_group_tiled(
                                group,
                                span,
                                dataset,
                                layout_ref,
                                bw_ref,
                                idxs,
                                ds_contiguous.then_some(range.start),
                                ds_sorted,
                                gh,
                                k_outputs,
                                eff_l1d,
                                n_sums,
                                gb,
                                gc,
                            );
                        }
                    }
                }
            });
        }
    }

    fn subtract_vector_node_histogram_in_place(
        &mut self,
        parent_large_slot: usize,
        small_slot: usize,
        large_id: usize,
        dataset: &QuantizedDataset,
        pool: &ThreadPool,
    ) {
        let vf = self.vector_flat.as_mut().unwrap();
        let k_outputs = vf.k_outputs;
        let kernel_backend = vf.kernel_backend;
        let bin_stride = vf.slot_bin_stride;
        let cnt_stride = vf.total_padded_bins;
        let large_node = self.build_nodes[large_id];
        let range = large_node.range;
        let active = indices_side(&self.arena.indices, large_node.buf_tag);
        let idxs = &active[range.as_range()];
        let eff_l1d_single = self.topology.effective_l1d_per_thread(1);
        let precision = self.config.grad_hess_precision;
        let layout_feats = self.layout.features();
        let col_metas = dataset.column_metas();
        let columns = dataset.columns();
        let ordered_feats = self.tree_features_slot_ordered.as_slice();
        let n_feats = ordered_feats.len();

        let sub_items = cnt_stride.saturating_mul(k_outputs);
        let sub_threads = (sub_items / 4_096)
            .min(pool.num_threads())
            .min(n_feats)
            .min(MAX_PARALLEL_SLOTS);
        let use_parallel = sub_threads >= 2 && n_feats >= 4;

        if !use_parallel {
            let mut gathered = false;
            for &f in ordered_feats {
                let fm = layout_feats[f];
                let off = fm.slot_offset;
                let nb = usize::from(col_metas[f].num_bins);
                let status = {
                    let (small_b, large_b) = if small_slot < parent_large_slot {
                        let (lo, hi) = vf
                            .hist_bins
                            .as_mut_slice()
                            .split_at_mut(parent_large_slot * bin_stride);
                        (
                            &lo[small_slot * bin_stride..(small_slot + 1) * bin_stride],
                            &mut hi[..bin_stride],
                        )
                    } else {
                        let (lo, hi) = vf
                            .hist_bins
                            .as_mut_slice()
                            .split_at_mut(small_slot * bin_stride);
                        (
                            &hi[..bin_stride],
                            &mut lo[parent_large_slot * bin_stride
                                ..(parent_large_slot + 1) * bin_stride],
                        )
                    };
                    let (small_c, large_c) = if small_slot < parent_large_slot {
                        let (lo, hi) = vf
                            .hist_counts
                            .as_mut_slice()
                            .split_at_mut(parent_large_slot * cnt_stride);
                        (
                            &lo[small_slot * cnt_stride..(small_slot + 1) * cnt_stride],
                            &mut hi[..cnt_stride],
                        )
                    } else {
                        let (lo, hi) = vf
                            .hist_counts
                            .as_mut_slice()
                            .split_at_mut(small_slot * cnt_stride);
                        (
                            &hi[..cnt_stride],
                            &mut lo[parent_large_slot * cnt_stride
                                ..(parent_large_slot + 1) * cnt_stride],
                        )
                    };

                    subtract_vector_histograms_in_place(
                        &mut large_b[off * k_outputs..(off + nb) * k_outputs],
                        &mut large_c[off..off + nb],
                        &small_b[off * k_outputs..(off + nb) * k_outputs],
                        &small_c[off..off + nb],
                        nb,
                        k_outputs,
                        kernel_backend,
                    )
                    .unwrap_or(SubtractionStatus::NeedsRecompute)
                };

                if status == SubtractionStatus::NeedsRecompute {
                    let has_subset = self.train_rows.is_some();
                    let ds_sorted = !has_subset || self.train_rows_sorted;
                    if !gathered {
                        if let Some(tr) = self.train_rows.as_deref() {
                            for (dst, &local) in self.subset_ds_indices[..range.len]
                                .iter_mut()
                                .zip(idxs.iter())
                            {
                                *dst = tr[local as usize];
                            }
                        }
                        match precision {
                            GradHessPrecision::F32 => gather_vector_ordered_grads(
                                vf.row_gh_f32.as_slice(),
                                idxs,
                                k_outputs,
                                &mut vf.ordered_gh_f32.as_mut_slice()[..range.len * k_outputs],
                                pool,
                            ),
                            GradHessPrecision::F64 => gather_vector_ordered_grads(
                                vf.row_gh_f64.as_slice(),
                                idxs,
                                k_outputs,
                                &mut vf.ordered_gh_f64.as_mut_slice()[..range.len * k_outputs],
                                pool,
                            ),
                        }
                        gathered = true;
                    }
                    let ds_idxs = if has_subset {
                        &self.subset_ds_indices[..range.len]
                    } else {
                        idxs
                    };
                    let dst_b = &mut vf.hist_bins.as_mut_slice()[parent_large_slot * bin_stride
                        + off * k_outputs
                        ..parent_large_slot * bin_stride + (off + nb) * k_outputs];
                    let dst_c = &mut vf.hist_counts.as_mut_slice()[parent_large_slot * cnt_stride
                        + off
                        ..parent_large_slot * cnt_stride + off + nb];
                    let n_sums = &vf.node_sums[large_id * k_outputs..(large_id + 1) * k_outputs];
                    match precision {
                        GradHessPrecision::F32 => build_vector_single_feature_tiled(
                            &columns[f],
                            &col_metas[f],
                            ds_idxs,
                            None,
                            ds_sorted,
                            &vf.ordered_gh_f32.as_slice()[..range.len * k_outputs],
                            k_outputs,
                            eff_l1d_single,
                            n_sums,
                            dst_b,
                            dst_c,
                        ),
                        GradHessPrecision::F64 => build_vector_single_feature_tiled(
                            &columns[f],
                            &col_metas[f],
                            ds_idxs,
                            None,
                            ds_sorted,
                            &vf.ordered_gh_f64.as_slice()[..range.len * k_outputs],
                            k_outputs,
                            eff_l1d_single,
                            n_sums,
                            dst_b,
                            dst_c,
                        ),
                    }
                }
            }
            return;
        }

        // Parallel feature-chunk subtraction (`0`-ULP `1T == NT`, zero heap allocs).
        let any_cancelled = AtomicBool::new(false);
        {
            let (small_b, large_b) = if small_slot < parent_large_slot {
                let (lo, hi) = vf
                    .hist_bins
                    .as_mut_slice()
                    .split_at_mut(parent_large_slot * bin_stride);
                (
                    &lo[small_slot * bin_stride..(small_slot + 1) * bin_stride],
                    &mut hi[..bin_stride],
                )
            } else {
                let (lo, hi) = vf
                    .hist_bins
                    .as_mut_slice()
                    .split_at_mut(small_slot * bin_stride);
                (
                    &hi[..bin_stride],
                    &mut lo[parent_large_slot * bin_stride..(parent_large_slot + 1) * bin_stride],
                )
            };
            let (small_c, large_c) = if small_slot < parent_large_slot {
                let (lo, hi) = vf
                    .hist_counts
                    .as_mut_slice()
                    .split_at_mut(parent_large_slot * cnt_stride);
                (
                    &lo[small_slot * cnt_stride..(small_slot + 1) * cnt_stride],
                    &mut hi[..cnt_stride],
                )
            } else {
                let (lo, hi) = vf
                    .hist_counts
                    .as_mut_slice()
                    .split_at_mut(small_slot * cnt_stride);
                (
                    &hi[..cnt_stride],
                    &mut lo[parent_large_slot * cnt_stride..(parent_large_slot + 1) * cnt_stride],
                )
            };

            let num_chunks = sub_threads;
            type SubChunk<'a> = (usize, usize, usize, &'a mut [HistBin], &'a mut [u32]);
            let mut slots: [CacheLineAligned<Mutex<Option<SubChunk<'_>>>>; MAX_PARALLEL_SLOTS] =
                [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_PARALLEL_SLOTS];
            let mut rest_b: &mut [HistBin] = large_b;
            let mut rest_c: &mut [u32] = large_c;
            let mut cur_slot_pos = 0usize;
            let base = n_feats / num_chunks;
            let rem = n_feats % num_chunks;
            let mut f_start = 0usize;
            let mut actual_chunks = 0usize;
            for c_idx in 0..num_chunks {
                let f_len = base + usize::from(c_idx < rem);
                if f_len == 0 {
                    continue;
                }
                let f_end = f_start + f_len;
                let first_off = layout_feats[ordered_feats[f_start]].slot_offset;
                let last_f = ordered_feats[f_end - 1];
                let last_end =
                    layout_feats[last_f].slot_offset + usize::from(col_metas[last_f].num_bins);
                let skip = first_off - cur_slot_pos;
                let span_len = last_end - first_off;
                let (_, ab) = rest_b.split_at_mut(skip * k_outputs);
                let (_, ac) = rest_c.split_at_mut(skip);
                let (hb, tb) = ab.split_at_mut(span_len * k_outputs);
                let (hc, tc) = ac.split_at_mut(span_len);
                rest_b = tb;
                rest_c = tc;
                cur_slot_pos = last_end;
                *slots[actual_chunks]
                    .get_mut()
                    .unwrap_or_else(|e| e.into_inner()) = Some((f_start, f_end, first_off, hb, hc));
                actual_chunks += 1;
                f_start = f_end;
            }

            let next_c = AtomicUsize::new(0);
            let sub_cancelled_ref = vf.sub_cancelled.as_slice();
            let eff_t = pool.num_threads().min(actual_chunks);
            pool.broadcast_up_to(eff_t, |_tid, _| {
                loop {
                    let cid = next_c.fetch_add(1, Ordering::Relaxed);
                    if cid >= actual_chunks {
                        return;
                    }
                    let Some((fs, fe, base_off, lb_chunk, lc_chunk)) =
                        slots[cid].lock().unwrap_or_else(|e| e.into_inner()).take()
                    else {
                        continue;
                    };
                    for &f in &ordered_feats[fs..fe] {
                        let off = layout_feats[f].slot_offset;
                        let rel = off - base_off;
                        let nb = usize::from(col_metas[f].num_bins);
                        let cancelled = subtract_vector_histograms_in_place(
                            &mut lb_chunk[rel * k_outputs..(rel + nb) * k_outputs],
                            &mut lc_chunk[rel..rel + nb],
                            &small_b[off * k_outputs..(off + nb) * k_outputs],
                            &small_c[off..off + nb],
                            nb,
                            k_outputs,
                            kernel_backend,
                        )
                        .unwrap_or(SubtractionStatus::NeedsRecompute)
                            == SubtractionStatus::NeedsRecompute;
                        if cancelled {
                            sub_cancelled_ref[f].store(true, Ordering::Relaxed);
                            any_cancelled.store(true, Ordering::Relaxed);
                        }
                    }
                }
            });
        }

        if any_cancelled.load(Ordering::Relaxed) {
            let has_subset = self.train_rows.is_some();
            let ds_sorted = !has_subset || self.train_rows_sorted;
            if let Some(tr) = self.train_rows.as_deref() {
                for (dst, &local) in self.subset_ds_indices[..range.len]
                    .iter_mut()
                    .zip(idxs.iter())
                {
                    *dst = tr[local as usize];
                }
            }
            match precision {
                GradHessPrecision::F32 => gather_vector_ordered_grads(
                    vf.row_gh_f32.as_slice(),
                    idxs,
                    k_outputs,
                    &mut vf.ordered_gh_f32.as_mut_slice()[..range.len * k_outputs],
                    pool,
                ),
                GradHessPrecision::F64 => gather_vector_ordered_grads(
                    vf.row_gh_f64.as_slice(),
                    idxs,
                    k_outputs,
                    &mut vf.ordered_gh_f64.as_mut_slice()[..range.len * k_outputs],
                    pool,
                ),
            }
            let ds_idxs = if has_subset {
                &self.subset_ds_indices[..range.len]
            } else {
                idxs
            };
            let n_sums = &vf.node_sums[large_id * k_outputs..(large_id + 1) * k_outputs];
            for &f in ordered_feats {
                if !vf.sub_cancelled[f].swap(false, Ordering::Relaxed) {
                    continue;
                }
                let off = layout_feats[f].slot_offset;
                let nb = usize::from(col_metas[f].num_bins);
                let dst_b = &mut vf.hist_bins.as_mut_slice()[parent_large_slot * bin_stride
                    + off * k_outputs
                    ..parent_large_slot * bin_stride + (off + nb) * k_outputs];
                let dst_c = &mut vf.hist_counts.as_mut_slice()[parent_large_slot * cnt_stride + off
                    ..parent_large_slot * cnt_stride + off + nb];
                match precision {
                    GradHessPrecision::F32 => build_vector_single_feature_tiled(
                        &columns[f],
                        &col_metas[f],
                        ds_idxs,
                        None,
                        ds_sorted,
                        &vf.ordered_gh_f32.as_slice()[..range.len * k_outputs],
                        k_outputs,
                        eff_l1d_single,
                        n_sums,
                        dst_b,
                        dst_c,
                    ),
                    GradHessPrecision::F64 => build_vector_single_feature_tiled(
                        &columns[f],
                        &col_metas[f],
                        ds_idxs,
                        None,
                        ds_sorted,
                        &vf.ordered_gh_f64.as_slice()[..range.len * k_outputs],
                        k_outputs,
                        eff_l1d_single,
                        n_sums,
                        dst_b,
                        dst_c,
                    ),
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn find_best_vector_node_split(
        &mut self,
        node_id: usize,
        slot: usize,
        tree_rng: &Xoshiro256PlusPlus,
        cat_params: CategoricalSplitParams,
        dataset: &QuantizedDataset,
        pool: &ThreadPool,
    ) -> Result<Option<(VectorCandidateSplit, bool)>> {
        self.sample_features_for_node(node_id, tree_rng);
        let n_node_feats = self.node_features.len();
        if n_node_feats == 0 {
            return Ok(None);
        }

        let vf = self.vector_flat.as_mut().unwrap();
        let k_outputs = vf.k_outputs;
        let kernel_backend = vf.kernel_backend;
        let bin_stride = vf.slot_bin_stride;
        let cnt_stride = vf.total_padded_bins;
        let slot_bins = &vf.hist_bins.as_slice()[slot * bin_stride..(slot + 1) * bin_stride];
        let slot_counts = &vf.hist_counts.as_slice()[slot * cnt_stride..(slot + 1) * cnt_stride];
        let n_sums = &vf.node_sums[node_id * k_outputs..(node_id + 1) * k_outputs];
        let n_weights = &vf.node_weights[node_id * k_outputs..(node_id + 1) * k_outputs];
        let n_bounds = &vf.node_bounds[node_id * k_outputs..(node_id + 1) * k_outputs];
        let n_count = self.build_nodes[node_id].count;
        let layout_feats = self.layout.features();
        let col_metas = dataset.column_metas();

        let eff_bins = self
            .total_active_bins
            .min(n_node_feats.saturating_mul(n_count as usize));
        let split_items = eff_bins.saturating_mul(k_outputs);
        let split_threads = (split_items / 512)
            .min(pool.num_threads())
            .min(n_node_feats)
            .min(vf.split_ws.len())
            .min(MAX_PARALLEL_SLOTS);
        let use_parallel = split_threads >= 2 && n_node_feats >= PARALLEL_SPLIT_MIN_FEATURES;

        if !use_parallel {
            let mut ws = vf.split_ws[0].lock().unwrap_or_else(|e| e.into_inner());
            ws.clear_best_categorical();
            let mut best: Option<(VectorCandidateSplit, bool)> = None;

            for &f in &self.node_features {
                let meta = &col_metas[f];
                let fm = layout_feats[f];
                let off = fm.slot_offset;
                let nb = usize::from(meta.num_bins);
                let f_counts = &slot_counts[off..off + nb];
                if f_counts[usize::from(meta.most_freq_bin)] == n_count {
                    continue;
                }
                let f_bins = &slot_bins[off * k_outputs..(off + nb) * k_outputs];
                let mono = self.monotone_constraints.get(f).copied().unwrap_or(0);

                let (cand_opt, is_cat) = match meta.kind {
                    FeatureKind::Numerical => (
                        evaluate_vector_numerical_feature_split_dispatch(
                            f,
                            meta,
                            f_bins,
                            f_counts,
                            k_outputs,
                            n_sums,
                            n_count,
                            n_weights,
                            &self.config.growth,
                            &self.effective_reg,
                            mono,
                            n_bounds,
                            kernel_backend,
                            &mut ws,
                        ),
                        false,
                    ),
                    FeatureKind::Categorical { .. } => (
                        evaluate_vector_categorical_feature_split(
                            f,
                            meta,
                            f_bins,
                            f_counts,
                            k_outputs,
                            n_sums,
                            n_count,
                            n_weights,
                            &self.config.growth,
                            &self.effective_reg,
                            cat_params,
                            mono,
                            n_bounds,
                            &mut ws,
                        )?,
                        true,
                    ),
                };
                if let Some(c) = cand_opt
                    && best.as_ref().is_none_or(|(b, _)| c.is_better_than(b))
                {
                    best = Some((c, is_cat));
                    if is_cat {
                        ws.save_current_as_best_categorical();
                    }
                }
            }

            if let Some((_, true)) = best {
                let qbs = ws.best_quant_left_bitset();
                let words = qbs.len();
                let bs_start = node_id * self.max_cat_words;
                self.node_cat_bitsets[bs_start..bs_start + words].copy_from_slice(qbs);
                self.node_cat_bitset_words[node_id] = words as u16;
            }
            return Ok(best);
        }

        // Parallel dynamic feature split scan (`0`-ULP `1T == NT` via strict total-order
        // reduction across threads, zero heap allocations).
        let eff_t = split_threads;
        type ThreadVectorBestSlot = CacheLineAligned<Mutex<Option<(VectorCandidateSplit, bool)>>>;
        let thread_best: [ThreadVectorBestSlot; MAX_PARALLEL_SLOTS] =
            [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_PARALLEL_SLOTS];
        let next_f = AtomicUsize::new(0);
        let first_err_feat = AtomicUsize::new(usize::MAX);
        let first_err: Mutex<Option<ArborError>> = Mutex::new(None);

        let node_features_ref = self.node_features.as_slice();
        let mono_ref = self.monotone_constraints.as_slice();
        let growth_ref = &self.config.growth;
        let reg_ref = &self.effective_reg;
        let split_ws_ref = vf.split_ws.as_slice();

        pool.broadcast_up_to(eff_t, |tid, _| {
            if tid >= eff_t {
                return;
            }
            let mut ws = split_ws_ref[tid].lock().unwrap_or_else(|e| e.into_inner());
            ws.clear_best_categorical();
            let mut local_best: Option<(VectorCandidateSplit, bool)> = None;

            loop {
                let idx = next_f.fetch_add(1, Ordering::Relaxed);
                if idx >= n_node_feats {
                    break;
                }
                let f = node_features_ref[idx];
                if f >= first_err_feat.load(Ordering::Relaxed) {
                    break;
                }
                let meta = &col_metas[f];
                let fm = layout_feats[f];
                let off = fm.slot_offset;
                let nb = usize::from(meta.num_bins);
                let f_counts = &slot_counts[off..off + nb];
                if f_counts[usize::from(meta.most_freq_bin)] == n_count {
                    continue;
                }
                let f_bins = &slot_bins[off * k_outputs..(off + nb) * k_outputs];
                let mono = mono_ref.get(f).copied().unwrap_or(0);

                let res = match meta.kind {
                    FeatureKind::Numerical => Ok((
                        evaluate_vector_numerical_feature_split_dispatch(
                            f,
                            meta,
                            f_bins,
                            f_counts,
                            k_outputs,
                            n_sums,
                            n_count,
                            n_weights,
                            growth_ref,
                            reg_ref,
                            mono,
                            n_bounds,
                            kernel_backend,
                            &mut ws,
                        ),
                        false,
                    )),
                    FeatureKind::Categorical { .. } => evaluate_vector_categorical_feature_split(
                        f, meta, f_bins, f_counts, k_outputs, n_sums, n_count, n_weights,
                        growth_ref, reg_ref, cat_params, mono, n_bounds, &mut ws,
                    )
                    .map(|c| (c, true)),
                };
                match res {
                    Ok((Some(c), is_cat)) => {
                        if local_best.as_ref().is_none_or(|(b, _)| c.is_better_than(b)) {
                            local_best = Some((c, is_cat));
                            if is_cat {
                                ws.save_current_as_best_categorical();
                            }
                        }
                    }
                    Ok((None, _)) => {}
                    Err(err) => {
                        if f < first_err_feat.fetch_min(f, Ordering::Relaxed) {
                            *first_err.lock().unwrap_or_else(|e| e.into_inner()) = Some(err);
                        }
                        break;
                    }
                }
            }
            *thread_best[tid].lock().unwrap_or_else(|e| e.into_inner()) = local_best;
        });

        if first_err_feat.load(Ordering::Relaxed) != usize::MAX {
            return Err(take_parallel_error(
                first_err,
                "find_best_vector_node_split",
            ));
        }

        let mut global_best: Option<(VectorCandidateSplit, bool)> = None;
        let mut winning_tid = 0usize;
        for (tid, slot_b) in thread_best.iter().take(eff_t).enumerate() {
            if let Some((c, is_cat)) = *slot_b.lock().unwrap_or_else(|e| e.into_inner())
                && global_best
                    .as_ref()
                    .is_none_or(|(b, _)| c.is_better_than(b))
            {
                global_best = Some((c, is_cat));
                winning_tid = tid;
            }
        }
        if let Some((_, true)) = global_best {
            let ws = vf.split_ws[winning_tid]
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let qbs = ws.best_quant_left_bitset();
            let words = qbs.len();
            let bs_start = node_id * self.max_cat_words;
            self.node_cat_bitsets[bs_start..bs_start + words].copy_from_slice(qbs);
            self.node_cat_bitset_words[node_id] = words as u16;
        }
        Ok(global_best)
    }

    /// Fused L1d-hot guarded subtraction (`large = parent - small`) + sibling split evaluation
    /// across ALL `tree_features_slot_ordered` in ONE barrier (`0`-ULP `1T == NT`, zero heap
    /// allocations, `#![forbid(unsafe_code)]`).
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn subtract_and_find_best_vector_splits(
        &mut self,
        parent_large_slot: usize,
        small_slot: usize,
        small_id: usize,
        large_id: usize,
        small_can: bool,
        cat_params: CategoricalSplitParams,
        dataset: &QuantizedDataset,
        pool: &ThreadPool,
    ) -> Result<(
        Option<(VectorCandidateSplit, bool)>,
        Option<(VectorCandidateSplit, bool)>,
    )> {
        let ordered_feats = self.tree_features_slot_ordered.as_slice();
        let n_feats = ordered_feats.len();
        if n_feats == 0 {
            return Ok((None, None));
        }

        let vf = self.vector_flat.as_mut().unwrap();
        let k_outputs = vf.k_outputs;
        let kernel_backend = vf.kernel_backend;
        let bin_stride = vf.slot_bin_stride;
        let cnt_stride = vf.total_padded_bins;
        let layout_feats = self.layout.features();
        let col_metas = dataset.column_metas();
        let columns = dataset.columns();
        let mono_ref = self.monotone_constraints.as_slice();
        let growth_ref = &self.config.growth;
        let reg_ref = &self.effective_reg;

        let sums_s = &vf.node_sums[small_id * k_outputs..(small_id + 1) * k_outputs];
        let weights_s = &vf.node_weights[small_id * k_outputs..(small_id + 1) * k_outputs];
        let bounds_s = &vf.node_bounds[small_id * k_outputs..(small_id + 1) * k_outputs];
        let count_s = self.build_nodes[small_id].count;

        let sums_l = &vf.node_sums[large_id * k_outputs..(large_id + 1) * k_outputs];
        let weights_l = &vf.node_weights[large_id * k_outputs..(large_id + 1) * k_outputs];
        let bounds_l = &vf.node_bounds[large_id * k_outputs..(large_id + 1) * k_outputs];
        let count_l = self.build_nodes[large_id].count;

        let eff_bins = self
            .total_active_bins
            .min(n_feats.saturating_mul(count_l as usize))
            .saturating_add(if small_can {
                self.total_active_bins
                    .min(n_feats.saturating_mul(count_s as usize))
            } else {
                0
            });
        let eff_t = if pool.num_threads() <= 1 || n_feats < PARALLEL_SPLIT_MIN_FEATURES {
            1
        } else {
            (eff_bins.saturating_mul(k_outputs) / 512)
                .min(pool.num_threads())
                .min(n_feats)
                .min(vf.split_ws.len())
                .clamp(1, MAX_PARALLEL_SLOTS)
        };

        let any_cancelled = AtomicBool::new(false);
        let any_cat_winner = AtomicBool::new(false);
        let mut best_s: Option<(VectorCandidateSplit, bool)> = None;
        let mut best_l: Option<(VectorCandidateSplit, bool)> = None;

        {
            let (small_b, large_b) = if small_slot < parent_large_slot {
                let (lo, hi) = vf
                    .hist_bins
                    .as_mut_slice()
                    .split_at_mut(parent_large_slot * bin_stride);
                (
                    &lo[small_slot * bin_stride..(small_slot + 1) * bin_stride],
                    &mut hi[..bin_stride],
                )
            } else {
                let (lo, hi) = vf
                    .hist_bins
                    .as_mut_slice()
                    .split_at_mut(small_slot * bin_stride);
                (
                    &hi[..bin_stride],
                    &mut lo[parent_large_slot * bin_stride..(parent_large_slot + 1) * bin_stride],
                )
            };
            let (small_c, large_c) = if small_slot < parent_large_slot {
                let (lo, hi) = vf
                    .hist_counts
                    .as_mut_slice()
                    .split_at_mut(parent_large_slot * cnt_stride);
                (
                    &lo[small_slot * cnt_stride..(small_slot + 1) * cnt_stride],
                    &mut hi[..cnt_stride],
                )
            } else {
                let (lo, hi) = vf
                    .hist_counts
                    .as_mut_slice()
                    .split_at_mut(small_slot * cnt_stride);
                (
                    &hi[..cnt_stride],
                    &mut lo[parent_large_slot * cnt_stride..(parent_large_slot + 1) * cnt_stride],
                )
            };

            if eff_t <= 1 {
                let mut ws = vf.split_ws[0].lock().unwrap_or_else(|e| e.into_inner());
                for &f in ordered_feats {
                    let off = layout_feats[f].slot_offset;
                    let meta = &col_metas[f];
                    let nb = usize::from(meta.num_bins);
                    let sb_f = &small_b[off * k_outputs..(off + nb) * k_outputs];
                    let sc_f = &small_c[off..off + nb];
                    let lb_f = &mut large_b[off * k_outputs..(off + nb) * k_outputs];
                    let lc_f = &mut large_c[off..off + nb];

                    let cancelled = subtract_vector_histograms_in_place(
                        lb_f,
                        lc_f,
                        sb_f,
                        sc_f,
                        nb,
                        k_outputs,
                        kernel_backend,
                    )
                    .unwrap_or(SubtractionStatus::NeedsRecompute)
                        == SubtractionStatus::NeedsRecompute;

                    let mono = mono_ref.get(f).copied().unwrap_or(0);
                    if small_can && sc_f[usize::from(meta.most_freq_bin)] != count_s {
                        let (cand_opt, is_cat) = match meta.kind {
                            FeatureKind::Numerical => (
                                evaluate_vector_numerical_feature_split_dispatch(
                                    f,
                                    meta,
                                    sb_f,
                                    sc_f,
                                    k_outputs,
                                    sums_s,
                                    count_s,
                                    weights_s,
                                    growth_ref,
                                    reg_ref,
                                    mono,
                                    bounds_s,
                                    kernel_backend,
                                    &mut ws,
                                ),
                                false,
                            ),
                            FeatureKind::Categorical { .. } => (
                                evaluate_vector_categorical_feature_split(
                                    f, meta, sb_f, sc_f, k_outputs, sums_s, count_s, weights_s,
                                    growth_ref, reg_ref, cat_params, mono, bounds_s, &mut ws,
                                )?,
                                true,
                            ),
                        };
                        if let Some(c) = cand_opt
                            && best_s.as_ref().is_none_or(|(b, _)| c.is_better_than(b))
                        {
                            best_s = Some((c, is_cat));
                            if is_cat {
                                any_cat_winner.store(true, Ordering::Relaxed);
                            }
                        }
                    }

                    if cancelled {
                        vf.sub_cancelled[f].store(true, Ordering::Relaxed);
                        any_cancelled.store(true, Ordering::Relaxed);
                    } else if lc_f[usize::from(meta.most_freq_bin)] != count_l {
                        let (cand_opt, is_cat) = match meta.kind {
                            FeatureKind::Numerical => (
                                evaluate_vector_numerical_feature_split_dispatch(
                                    f,
                                    meta,
                                    lb_f,
                                    lc_f,
                                    k_outputs,
                                    sums_l,
                                    count_l,
                                    weights_l,
                                    growth_ref,
                                    reg_ref,
                                    mono,
                                    bounds_l,
                                    kernel_backend,
                                    &mut ws,
                                ),
                                false,
                            ),
                            FeatureKind::Categorical { .. } => (
                                evaluate_vector_categorical_feature_split(
                                    f, meta, lb_f, lc_f, k_outputs, sums_l, count_l, weights_l,
                                    growth_ref, reg_ref, cat_params, mono, bounds_l, &mut ws,
                                )?,
                                true,
                            ),
                        };
                        if let Some(c) = cand_opt
                            && best_l.as_ref().is_none_or(|(b, _)| c.is_better_than(b))
                        {
                            best_l = Some((c, is_cat));
                            if is_cat {
                                any_cat_winner.store(true, Ordering::Relaxed);
                            }
                        }
                    }
                }
            } else {
                // Parallel wave splitting `large_b` / `large_c` into per-feature (or fine-chunk)
                // disjoint slices so subtraction + both sibling scans happen in ONE L1d-hot pass!
                type FusedFeatUnit<'a> = (usize, usize, usize, &'a mut [HistBin], &'a mut [u32]);
                let num_units = n_feats.min(MAX_PARALLEL_SLOTS);
                let mut units: [CacheLineAligned<Mutex<Option<FusedFeatUnit<'_>>>>;
                    MAX_PARALLEL_SLOTS] =
                    [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_PARALLEL_SLOTS];
                let mut rest_b: &mut [HistBin] = large_b;
                let mut rest_c: &mut [u32] = large_c;
                let mut cur_slot_pos = 0usize;
                let base = n_feats / num_units;
                let rem = n_feats % num_units;
                let mut f_start = 0usize;
                let mut actual_units = 0usize;
                for u_idx in 0..num_units {
                    let f_len = base + usize::from(u_idx < rem);
                    if f_len == 0 {
                        continue;
                    }
                    let f_end = f_start + f_len;
                    let first_off = layout_feats[ordered_feats[f_start]].slot_offset;
                    let last_f = ordered_feats[f_end - 1];
                    let last_end =
                        layout_feats[last_f].slot_offset + usize::from(col_metas[last_f].num_bins);
                    let skip = first_off - cur_slot_pos;
                    let span_len = last_end - first_off;
                    let (_, ab) = rest_b.split_at_mut(skip * k_outputs);
                    let (_, ac) = rest_c.split_at_mut(skip);
                    let (hb, tb) = ab.split_at_mut(span_len * k_outputs);
                    let (hc, tc) = ac.split_at_mut(span_len);
                    rest_b = tb;
                    rest_c = tc;
                    cur_slot_pos = last_end;
                    *units[actual_units]
                        .get_mut()
                        .unwrap_or_else(|e| e.into_inner()) =
                        Some((f_start, f_end, first_off, hb, hc));
                    actual_units += 1;
                    f_start = f_end;
                }

                let thread_best_s: [CacheLineAligned<Mutex<Option<(VectorCandidateSplit, bool)>>>;
                    MAX_PARALLEL_SLOTS] =
                    [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_PARALLEL_SLOTS];
                let thread_best_l: [CacheLineAligned<Mutex<Option<(VectorCandidateSplit, bool)>>>;
                    MAX_PARALLEL_SLOTS] =
                    [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_PARALLEL_SLOTS];
                let next_u = AtomicUsize::new(0);
                let first_err_feat = AtomicUsize::new(usize::MAX);
                let first_err: Mutex<Option<ArborError>> = Mutex::new(None);
                let split_ws_ref = vf.split_ws.as_slice();
                let sub_cancelled_ref = vf.sub_cancelled.as_slice();
                let run_t = eff_t.min(actual_units);

                pool.broadcast_up_to(run_t, |tid, _| {
                    if tid >= run_t {
                        return;
                    }
                    let mut ws = split_ws_ref[tid].lock().unwrap_or_else(|e| e.into_inner());
                    let mut local_s: Option<(VectorCandidateSplit, bool)> = None;
                    let mut local_l: Option<(VectorCandidateSplit, bool)> = None;

                    loop {
                        let uid = next_u.fetch_add(1, Ordering::Relaxed);
                        if uid >= actual_units {
                            break;
                        }
                        let Some((fs, fe, base_off, lb_chunk, lc_chunk)) =
                            units[uid].lock().unwrap_or_else(|e| e.into_inner()).take()
                        else {
                            continue;
                        };
                        for &f in &ordered_feats[fs..fe] {
                            let off = layout_feats[f].slot_offset;
                            let rel = off - base_off;
                            let meta = &col_metas[f];
                            let nb = usize::from(meta.num_bins);
                            let sb_f = &small_b[off * k_outputs..(off + nb) * k_outputs];
                            let sc_f = &small_c[off..off + nb];
                            let lb_f = &mut lb_chunk[rel * k_outputs..(rel + nb) * k_outputs];
                            let lc_f = &mut lc_chunk[rel..rel + nb];

                            let cancelled = subtract_vector_histograms_in_place(
                                lb_f,
                                lc_f,
                                sb_f,
                                sc_f,
                                nb,
                                k_outputs,
                                kernel_backend,
                            )
                            .unwrap_or(SubtractionStatus::NeedsRecompute)
                                == SubtractionStatus::NeedsRecompute;
                            if cancelled {
                                sub_cancelled_ref[f].store(true, Ordering::Relaxed);
                                any_cancelled.store(true, Ordering::Relaxed);
                            }

                            if f >= first_err_feat.load(Ordering::Relaxed) {
                                continue;
                            }
                            let mono = mono_ref.get(f).copied().unwrap_or(0);

                            if small_can && sc_f[usize::from(meta.most_freq_bin)] != count_s {
                                let res = match meta.kind {
                                    FeatureKind::Numerical => Ok((
                                        evaluate_vector_numerical_feature_split_dispatch(
                                            f,
                                            meta,
                                            sb_f,
                                            sc_f,
                                            k_outputs,
                                            sums_s,
                                            count_s,
                                            weights_s,
                                            growth_ref,
                                            reg_ref,
                                            mono,
                                            bounds_s,
                                            kernel_backend,
                                            &mut ws,
                                        ),
                                        false,
                                    )),
                                    FeatureKind::Categorical { .. } => {
                                        evaluate_vector_categorical_feature_split(
                                            f, meta, sb_f, sc_f, k_outputs, sums_s, count_s,
                                            weights_s, growth_ref, reg_ref, cat_params, mono,
                                            bounds_s, &mut ws,
                                        )
                                        .map(|c| (c, true))
                                    }
                                };
                                match res {
                                    Ok((Some(c), is_cat)) => {
                                        if local_s.as_ref().is_none_or(|(b, _)| c.is_better_than(b))
                                        {
                                            local_s = Some((c, is_cat));
                                            if is_cat {
                                                any_cat_winner.store(true, Ordering::Relaxed);
                                            }
                                        }
                                    }
                                    Ok((None, _)) => {}
                                    Err(err) => {
                                        if f < first_err_feat.fetch_min(f, Ordering::Relaxed) {
                                            *first_err.lock().unwrap_or_else(|e| e.into_inner()) =
                                                Some(err);
                                        }
                                        continue;
                                    }
                                }
                            }

                            if !cancelled && lc_f[usize::from(meta.most_freq_bin)] != count_l {
                                let res = match meta.kind {
                                    FeatureKind::Numerical => Ok((
                                        evaluate_vector_numerical_feature_split_dispatch(
                                            f,
                                            meta,
                                            lb_f,
                                            lc_f,
                                            k_outputs,
                                            sums_l,
                                            count_l,
                                            weights_l,
                                            growth_ref,
                                            reg_ref,
                                            mono,
                                            bounds_l,
                                            kernel_backend,
                                            &mut ws,
                                        ),
                                        false,
                                    )),
                                    FeatureKind::Categorical { .. } => {
                                        evaluate_vector_categorical_feature_split(
                                            f, meta, lb_f, lc_f, k_outputs, sums_l, count_l,
                                            weights_l, growth_ref, reg_ref, cat_params, mono,
                                            bounds_l, &mut ws,
                                        )
                                        .map(|c| (c, true))
                                    }
                                };
                                match res {
                                    Ok((Some(c), is_cat)) => {
                                        if local_l.as_ref().is_none_or(|(b, _)| c.is_better_than(b))
                                        {
                                            local_l = Some((c, is_cat));
                                            if is_cat {
                                                any_cat_winner.store(true, Ordering::Relaxed);
                                            }
                                        }
                                    }
                                    Ok((None, _)) => {}
                                    Err(err) => {
                                        if f < first_err_feat.fetch_min(f, Ordering::Relaxed) {
                                            *first_err.lock().unwrap_or_else(|e| e.into_inner()) =
                                                Some(err);
                                        }
                                    }
                                }
                            }
                        }
                    }

                    *thread_best_s[tid].lock().unwrap_or_else(|e| e.into_inner()) = local_s;
                    *thread_best_l[tid].lock().unwrap_or_else(|e| e.into_inner()) = local_l;
                });

                if first_err_feat.load(Ordering::Relaxed) != usize::MAX {
                    return Err(take_parallel_error(
                        first_err,
                        "subtract_and_find_best_vector_splits",
                    ));
                }
                for tid in 0..run_t {
                    if let Some((c, is_cat)) =
                        *thread_best_s[tid].lock().unwrap_or_else(|e| e.into_inner())
                        && best_s.as_ref().is_none_or(|(b, _)| c.is_better_than(b))
                    {
                        best_s = Some((c, is_cat));
                    }
                    if let Some((c, is_cat)) =
                        *thread_best_l[tid].lock().unwrap_or_else(|e| e.into_inner())
                        && best_l.as_ref().is_none_or(|(b, _)| c.is_better_than(b))
                    {
                        best_l = Some((c, is_cat));
                    }
                }
            }
        }

        // Rare `<0.001%` fallback: recompute ONLY cancelled features of `large_id` directly from
        // rows and evaluate their split candidates into `best_l`.
        if any_cancelled.load(Ordering::Relaxed) {
            let large_node = self.build_nodes[large_id];
            let range = large_node.range;
            let active = indices_side(&self.arena.indices, large_node.buf_tag);
            let idxs = &active[range.as_range()];
            let precision = self.config.grad_hess_precision;
            let eff_l1d_single = self.topology.effective_l1d_per_thread(1);
            let has_subset = self.train_rows.is_some();
            let ds_sorted = !has_subset || self.train_rows_sorted;
            if let Some(tr) = self.train_rows.as_deref() {
                for (dst, &local) in self.subset_ds_indices[..range.len]
                    .iter_mut()
                    .zip(idxs.iter())
                {
                    *dst = tr[local as usize];
                }
            }
            match precision {
                GradHessPrecision::F32 => gather_vector_ordered_grads(
                    vf.row_gh_f32.as_slice(),
                    idxs,
                    k_outputs,
                    &mut vf.ordered_gh_f32.as_mut_slice()[..range.len * k_outputs],
                    pool,
                ),
                GradHessPrecision::F64 => gather_vector_ordered_grads(
                    vf.row_gh_f64.as_slice(),
                    idxs,
                    k_outputs,
                    &mut vf.ordered_gh_f64.as_mut_slice()[..range.len * k_outputs],
                    pool,
                ),
            }
            let ds_idxs = if has_subset {
                &self.subset_ds_indices[..range.len]
            } else {
                idxs
            };
            let mut ws = vf.split_ws[0].lock().unwrap_or_else(|e| e.into_inner());
            for &f in ordered_feats {
                if !vf.sub_cancelled[f].swap(false, Ordering::Relaxed) {
                    continue;
                }
                let off = layout_feats[f].slot_offset;
                let meta = &col_metas[f];
                let nb = usize::from(meta.num_bins);
                let dst_b = &mut vf.hist_bins.as_mut_slice()[parent_large_slot * bin_stride
                    + off * k_outputs
                    ..parent_large_slot * bin_stride + (off + nb) * k_outputs];
                let dst_c = &mut vf.hist_counts.as_mut_slice()[parent_large_slot * cnt_stride + off
                    ..parent_large_slot * cnt_stride + off + nb];
                match precision {
                    GradHessPrecision::F32 => build_vector_single_feature_tiled(
                        &columns[f],
                        meta,
                        ds_idxs,
                        None,
                        ds_sorted,
                        &vf.ordered_gh_f32.as_slice()[..range.len * k_outputs],
                        k_outputs,
                        eff_l1d_single,
                        sums_l,
                        dst_b,
                        dst_c,
                    ),
                    GradHessPrecision::F64 => build_vector_single_feature_tiled(
                        &columns[f],
                        meta,
                        ds_idxs,
                        None,
                        ds_sorted,
                        &vf.ordered_gh_f64.as_slice()[..range.len * k_outputs],
                        k_outputs,
                        eff_l1d_single,
                        sums_l,
                        dst_b,
                        dst_c,
                    ),
                }
                if dst_c[usize::from(meta.most_freq_bin)] != count_l {
                    let mono = mono_ref.get(f).copied().unwrap_or(0);
                    let (cand_opt, is_cat) = match meta.kind {
                        FeatureKind::Numerical => (
                            evaluate_vector_numerical_feature_split_dispatch(
                                f,
                                meta,
                                dst_b,
                                dst_c,
                                k_outputs,
                                sums_l,
                                count_l,
                                weights_l,
                                growth_ref,
                                reg_ref,
                                mono,
                                bounds_l,
                                kernel_backend,
                                &mut ws,
                            ),
                            false,
                        ),
                        FeatureKind::Categorical { .. } => (
                            evaluate_vector_categorical_feature_split(
                                f, meta, dst_b, dst_c, k_outputs, sums_l, count_l, weights_l,
                                growth_ref, reg_ref, cat_params, mono, bounds_l, &mut ws,
                            )?,
                            true,
                        ),
                    };
                    if let Some(c) = cand_opt
                        && best_l.as_ref().is_none_or(|(b, _)| c.is_better_than(b))
                    {
                        best_l = Some((c, is_cat));
                        if is_cat {
                            any_cat_winner.store(true, Ordering::Relaxed);
                        }
                    }
                }
            }
        }

        // Materialize winning categorical quantized bitset(s) if either sibling won on a
        // categorical feature (`O(nb)` once per split).
        if any_cat_winner.load(Ordering::Relaxed) {
            let all_bins = vf.hist_bins.as_slice();
            let all_counts = vf.hist_counts.as_slice();
            let mut ws = vf.split_ws[0].lock().unwrap_or_else(|e| e.into_inner());
            for (best_opt, nid, slot_idx, n_sums, n_weights, n_bounds, n_count) in [
                (
                    best_s, small_id, small_slot, sums_s, weights_s, bounds_s, count_s,
                ),
                (
                    best_l,
                    large_id,
                    parent_large_slot,
                    sums_l,
                    weights_l,
                    bounds_l,
                    count_l,
                ),
            ] {
                if let Some((cand, true)) = best_opt {
                    let f = cand.feature;
                    let meta = &col_metas[f];
                    let off = layout_feats[f].slot_offset;
                    let nb = usize::from(meta.num_bins);
                    let mono = mono_ref.get(f).copied().unwrap_or(0);
                    let s_bins = &all_bins[slot_idx * bin_stride + off * k_outputs
                        ..slot_idx * bin_stride + (off + nb) * k_outputs];
                    let s_counts =
                        &all_counts[slot_idx * cnt_stride + off..slot_idx * cnt_stride + off + nb];
                    ws.clear_best_categorical();
                    let _ = evaluate_vector_categorical_feature_split(
                        f, meta, s_bins, s_counts, k_outputs, n_sums, n_count, n_weights,
                        growth_ref, reg_ref, cat_params, mono, n_bounds, &mut ws,
                    )?;
                    ws.save_current_as_best_categorical();
                    let qbs = ws.best_quant_left_bitset();
                    let words = qbs.len();
                    let bs_start = nid * self.max_cat_words;
                    self.node_cat_bitsets[bs_start..bs_start + words].copy_from_slice(qbs);
                    self.node_cat_bitset_words[nid] = words as u16;
                }
            }
        }

        Ok((best_s, best_l))
    }

    fn renew_vector_flat_leaves(
        &mut self,
        custom_objective: Option<&dyn Objective>,
        targets: &TrainingTargets<'_>,
        pool: &ThreadPool,
    ) -> Result<()> {
        let objective = match custom_objective {
            Some(c) => ObjectiveDispatch::Custom(c),
            None => ObjectiveDispatch::Builtin(&self.objective),
        };
        let vf = self.vector_flat.as_mut().unwrap();
        let k_outputs = vf.k_outputs;
        let num_outputs = self.num_outputs;
        let indices_ref = &self.arena.indices;
        let scores = match self.config.boosting {
            BoostingType::Gbdt => self.scores.as_slice(),
            BoostingType::Rf => self.rf_init_scores.as_slice(),
            BoostingType::Dart(_) => {
                if self.dart_has_dropped {
                    self.dart_fit_scores.as_slice()
                } else {
                    self.scores.as_slice()
                }
            }
        };
        let goss_mults = self
            .goss_active_this_iter
            .then_some(self.goss_multipliers.as_slice());
        let reg = &self.effective_reg;
        let residual_units = objective.renews_in_residual_units();
        let n_nodes = self.build_nodes.len();
        let any_mono = self.monotone_constraints.iter().any(|&s| s != 0);
        let needs_parent_first = residual_units && (reg.path_smooth > 0.0 || any_mono);

        if pool.num_threads() > 1 && !needs_parent_first && n_nodes >= 3 {
            // Propagate unconstrained/inherited bounds down to terminal leaves first if needed.
            if residual_units {
                for b_id in 0..n_nodes {
                    let b_node = self.build_nodes[b_id];
                    if !b_node.is_leaf() {
                        let lc = b_node.left_child as usize;
                        let rc = b_node.right_child as usize;
                        for k in 0..k_outputs {
                            let pb = vf.node_bounds[b_id * k_outputs + k];
                            vf.node_bounds[lc * k_outputs + k] = pb;
                            vf.node_bounds[rc * k_outputs + k] = pb;
                        }
                    }
                }
            }

            type VecLeafRenewTask<'a> = (usize, &'a mut [f64], &'a mut [(f64, f64)]);
            let extra_per_leaf = usize::from(reg.reg_alpha > 0.0);
            let scratch_cap = self.leaf_renewal_scratch.len();
            let mut node_cursor = 0usize;

            while node_cursor < n_nodes {
                let mut slots: [CacheLineAligned<Mutex<Option<VecLeafRenewTask<'_>>>>;
                    MAX_PARALLEL_SLOTS] =
                    [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_PARALLEL_SLOTS];
                let mut leaf_lens = [0usize; MAX_PARALLEL_SLOTS];
                let mut order = [0u8; MAX_PARALLEL_SLOTS];
                let mut wave_count = 0usize;
                let mut used_scratch = 0usize;

                {
                    let mut rest_scratch: &mut [(f64, f64)] =
                        self.leaf_renewal_scratch.as_mut_slice();
                    let mut rest_weights: &mut [f64] =
                        &mut vf.node_weights[node_cursor * k_outputs..n_nodes * k_outputs];
                    let mut w_node_pos = node_cursor;

                    while node_cursor < n_nodes && wave_count < MAX_PARALLEL_SLOTS {
                        let b_node = self.build_nodes[node_cursor];
                        if !b_node.is_leaf() {
                            node_cursor += 1;
                            continue;
                        }
                        let req = b_node.range.len.saturating_add(extra_per_leaf);
                        if req > scratch_cap {
                            return Err(ArborError::ShapeMismatch {
                                context: "Objective::renew_leaf_value",
                                expected: req,
                                actual: scratch_cap,
                            });
                        }
                        if wave_count > 0 && used_scratch + req > scratch_cap {
                            break;
                        }
                        let (s_head, s_tail) = rest_scratch.split_at_mut(req);
                        rest_scratch = s_tail;
                        used_scratch += req;

                        let skip_nodes = node_cursor - w_node_pos;
                        let (_, aw) = rest_weights.split_at_mut(skip_nodes * k_outputs);
                        let (w_head, w_tail) = aw.split_at_mut(k_outputs);
                        rest_weights = w_tail;
                        w_node_pos = node_cursor + 1;

                        *slots[wave_count]
                            .get_mut()
                            .unwrap_or_else(|e| e.into_inner()) =
                            Some((node_cursor, w_head, s_head));
                        leaf_lens[wave_count] = b_node.range.len;
                        order[wave_count] = wave_count as u8;
                        wave_count += 1;
                        node_cursor += 1;
                    }
                }

                if wave_count == 0 {
                    break;
                }
                // LPT sort by descending leaf row count.
                for i in 1..wave_count {
                    let key = order[i];
                    let kl = leaf_lens[usize::from(key)];
                    let mut j = i;
                    while j > 0 && leaf_lens[usize::from(order[j - 1])] < kl {
                        order[j] = order[j - 1];
                        j -= 1;
                    }
                    order[j] = key;
                }

                let next_u = AtomicUsize::new(0);
                let first_err_node = AtomicUsize::new(usize::MAX);
                let first_err: Mutex<Option<ArborError>> = Mutex::new(None);
                let build_nodes_ref = self.build_nodes.as_slice();
                let node_bounds_ref = vf.node_bounds.as_slice();
                let order_slice = &order[..wave_count];
                let eff_t = pool.num_threads().min(wave_count);

                pool.broadcast_up_to(eff_t, |_tid, _| {
                    loop {
                        let pos = next_u.fetch_add(1, Ordering::Relaxed);
                        if pos >= wave_count {
                            return;
                        }
                        let u = usize::from(order_slice[pos]);
                        let Some((b_id, w_slice, leaf_scratch)) =
                            slots[u].lock().unwrap_or_else(|e| e.into_inner()).take()
                        else {
                            continue;
                        };
                        if b_id >= first_err_node.load(Ordering::Relaxed) {
                            continue;
                        }
                        let b_node = build_nodes_ref[b_id];
                        let rows =
                            &indices_side(indices_ref, b_node.buf_tag)[b_node.range.as_range()];
                        for k in 0..k_outputs {
                            let b = node_bounds_ref[b_id * k_outputs + k];
                            let ctx = LeafRenewalContext {
                                leaf_rows: rows,
                                scores,
                                targets,
                                goss_multipliers: goss_mults,
                                regularization: reg,
                                parent_weight: None,
                                min_bound: b.min,
                                max_bound: b.max,
                                output_idx: k,
                                num_outputs,
                            };
                            match objective.renew_leaf_value(w_slice[k], &ctx, leaf_scratch) {
                                Ok(renewed) => w_slice[k] = renewed,
                                Err(err) => {
                                    if b_id < first_err_node.fetch_min(b_id, Ordering::Relaxed) {
                                        *first_err.lock().unwrap_or_else(|e| e.into_inner()) =
                                            Some(err);
                                    }
                                    return;
                                }
                            }
                        }
                    }
                });

                if first_err_node.load(Ordering::Relaxed) != usize::MAX {
                    return Err(take_parallel_error(first_err, "renew_vector_flat_leaves"));
                }
            }
            return Ok(());
        }

        for b_id in 0..n_nodes {
            let b_node = self.build_nodes[b_id];
            let sign = if residual_units && !b_node.is_leaf() {
                self.monotone_constraints
                    .get(b_node.split_feature as usize)
                    .copied()
                    .unwrap_or(0)
            } else {
                0
            };
            if !b_node.is_leaf() {
                if !residual_units {
                    continue;
                }
                if sign == 0 && reg.path_smooth == 0.0 {
                    let lc = b_node.left_child as usize;
                    let rc = b_node.right_child as usize;
                    for k in 0..k_outputs {
                        let pb = vf.node_bounds[b_id * k_outputs + k];
                        vf.node_bounds[lc * k_outputs + k] = pb;
                        vf.node_bounds[rc * k_outputs + k] = pb;
                    }
                    continue;
                }
            }

            let rows = &indices_side(indices_ref, b_node.buf_tag)[b_node.range.as_range()];
            for k in 0..k_outputs {
                let idx = b_id * k_outputs + k;
                let parent_weight = if b_node.parent_build_id == LEAF_NODE_INDEX
                    || (residual_units && reg.path_smooth == 0.0)
                {
                    None
                } else {
                    Some(vf.node_weights[(b_node.parent_build_id as usize) * k_outputs + k])
                };
                let b = vf.node_bounds[idx];
                let ctx = LeafRenewalContext {
                    leaf_rows: rows,
                    scores,
                    targets,
                    goss_multipliers: goss_mults,
                    regularization: reg,
                    parent_weight,
                    min_bound: b.min,
                    max_bound: b.max,
                    output_idx: k,
                    num_outputs,
                };
                let renewed = objective.renew_leaf_value(
                    vf.node_weights[idx],
                    &ctx,
                    &mut self.leaf_renewal_scratch,
                )?;
                vf.node_weights[idx] = renewed;
                if !b_node.is_leaf() {
                    let (bl, br) = b.propagate(sign, renewed, renewed)?;
                    let lc = b_node.left_child as usize;
                    let rc = b_node.right_child as usize;
                    vf.node_bounds[lc * k_outputs + k] = bl;
                    vf.node_bounds[rc * k_outputs + k] = br;
                }
            }
        }
        Ok(())
    }

    fn compile_vector_bfs_into_buffer(
        &mut self,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        out: &mut CompiledTreeBuffer,
    ) -> Result<()> {
        let lr = self.current_tree_shrinkage();
        let vf = self.vector_flat.as_mut().unwrap();
        let k_outputs = vf.k_outputs;
        let n_nodes = self.build_nodes.len();
        self.bfs_order.clear();
        self.quant_nodes.clear();
        self.quant_cat_bitsets.clear();
        vf.quant_leaf_values.clear();
        out.nodes.clear();
        out.stats.clear();
        out.cat_bitsets.clear();
        out.leaf_values.clear();
        out.leaf_vector_dim = k_outputs as u32;

        self.bfs_order.push(0);
        self.bfs_remap[0] = 0;
        let mut next_bfs_idx = 1u32;
        let mut cursor = 0usize;
        while cursor < self.bfs_order.len() {
            let b_id = self.bfs_order[cursor];
            let b_node = self.build_nodes[b_id];
            if !b_node.is_leaf() {
                let lb = b_node.left_child as usize;
                let rb = b_node.right_child as usize;
                self.bfs_remap[lb] = next_bfs_idx;
                self.bfs_order.push(lb);
                next_bfs_idx += 1;
                self.bfs_remap[rb] = next_bfs_idx;
                self.bfs_order.push(rb);
                next_bfs_idx += 1;
            }
            cursor += 1;
        }
        debug_assert_eq!(self.bfs_order.len(), n_nodes);

        let mut next_leaf_id = 0u32;
        let mut max_depth = 0u32;

        for &b_id in &self.bfs_order {
            let b_node = self.build_nodes[b_id];
            if b_node.depth > max_depth {
                max_depth = b_node.depth;
            }
            let depth_u8 = b_node.depth.min(u32::from(u8::MAX)) as u8;
            let parent_bfs = if b_node.parent_build_id == LEAF_NODE_INDEX {
                LEAF_NODE_INDEX
            } else {
                self.bfs_remap[b_node.parent_build_id as usize]
            };
            let shrunk_k0 = canonicalize_zero(vf.node_weights[b_id * k_outputs] * lr);

            if b_node.is_leaf() {
                let leaf_id = next_leaf_id;
                next_leaf_id += 1;
                for k in 0..k_outputs {
                    let v = canonicalize_zero(vf.node_weights[b_id * k_outputs + k] * lr);
                    if !v.is_finite() {
                        return Err(ArborError::InvalidFloat {
                            context: "GbdtWorkspace::compile_vector_bfs_into_buffer",
                            index: b_id * k_outputs + k,
                            value: v,
                        });
                    }
                    out.leaf_values.push(v);
                    vf.quant_leaf_values.push(v);
                }
                out.nodes.push(TreeNode::leaf(shrunk_k0, leaf_id, depth_u8));
                out.stats.push(TreeNodeStat {
                    sum_hess: b_node.sum.sum_hess.max(0.0),
                    base_value: shrunk_k0,
                    split_gain: 0.0,
                    sample_count: b_node.count,
                    parent: parent_bfs,
                });
                self.quant_nodes.push(QuantTreeNode {
                    feature: 0,
                    threshold_bin: 0,
                    missing_bin: None,
                    default_left: false,
                    is_leaf: true,
                    is_categorical: false,
                    cat_bitset_offset: 0,
                    cat_bitset_words: 0,
                    left_child: LEAF_NODE_INDEX,
                    right_child: leaf_id,
                    shrunk_leaf_value: shrunk_k0,
                });
            } else {
                let feat = b_node.split_feature as usize;
                let left_bfs = self.bfs_remap[b_node.left_child as usize];
                let right_bfs = self.bfs_remap[b_node.right_child as usize];
                let mapper = &mappers[feat];
                let missing_bin = dataset.column_meta(feat)?.missing_bin;

                if b_node.split_is_categorical {
                    let BinMapperKind::Categorical(cat_mapper) = mapper.kind() else {
                        return Err(ArborError::InvalidData {
                            context: "GbdtWorkspace::compile_vector_bfs_into_buffer",
                            reason: format!("feature {feat} missing CategoricalBinMapper"),
                        });
                    };
                    let words = usize::from(self.node_cat_bitset_words[b_id]);
                    let bs_start = b_id * self.max_cat_words;
                    let quant_bs = &self.node_cat_bitsets[bs_start..bs_start + words];
                    let (cat_offset, cat_words) = encode_raw_categorical_bitset(
                        cat_mapper.bin_to_category(),
                        quant_bs,
                        b_node.split_default_left,
                        &mut out.cat_bitsets,
                    )?;
                    out.nodes.push(TreeNode::categorical_split(
                        b_node.split_feature,
                        cat_offset,
                        cat_words,
                        left_bfs,
                        right_bfs,
                        b_node.split_default_left,
                        depth_u8,
                    ));
                    let q_off = self.quant_cat_bitsets.len() as u32;
                    self.quant_cat_bitsets.extend_from_slice(quant_bs);
                    self.quant_nodes.push(QuantTreeNode {
                        feature: b_node.split_feature,
                        threshold_bin: 0,
                        missing_bin,
                        default_left: b_node.split_default_left,
                        is_leaf: false,
                        is_categorical: true,
                        cat_bitset_offset: q_off,
                        cat_bitset_words: words as u16,
                        left_child: left_bfs,
                        right_child: right_bfs,
                        shrunk_leaf_value: 0.0,
                    });
                } else {
                    let BinMapperKind::Numerical(num_mapper) = mapper.kind() else {
                        return Err(ArborError::InvalidData {
                            context: "GbdtWorkspace::compile_vector_bfs_into_buffer",
                            reason: format!("feature {feat} missing NumericalBinMapper"),
                        });
                    };
                    let threshold =
                        num_mapper.upper_bounds()[usize::from(b_node.split_threshold_bin)];
                    out.nodes.push(TreeNode::numerical_split(
                        b_node.split_feature,
                        threshold,
                        left_bfs,
                        right_bfs,
                        b_node.split_default_left,
                        depth_u8,
                    ));
                    self.quant_nodes.push(QuantTreeNode {
                        feature: b_node.split_feature,
                        threshold_bin: b_node.split_threshold_bin,
                        missing_bin,
                        default_left: b_node.split_default_left,
                        is_leaf: false,
                        is_categorical: false,
                        cat_bitset_offset: 0,
                        cat_bitset_words: 0,
                        left_child: left_bfs,
                        right_child: right_bfs,
                        shrunk_leaf_value: 0.0,
                    });
                }

                out.stats.push(TreeNodeStat {
                    sum_hess: b_node.sum.sum_hess.max(0.0),
                    base_value: shrunk_k0,
                    split_gain: b_node.split_gain,
                    sample_count: b_node.count,
                    parent: parent_bfs,
                });
                self.feature_split_counts[feat] += 1;
                self.feature_gain_sums[feat] += b_node.split_gain;
            }
        }

        out.num_leaves = next_leaf_id;
        out.max_depth = max_depth;
        Ok(())
    }

    fn update_scores_after_vector_flat_tree(
        &mut self,
        bag_rows: usize,
        dataset: &QuantizedDataset,
        pool: &ThreadPool,
    ) -> Result<()> {
        let vf = self.vector_flat.as_ref().unwrap();
        let k_outputs = vf.k_outputs;
        let lr = self.current_tree_shrinkage();
        let indices_ref = &self.arena.indices;
        let target_scores = match self.config.boosting {
            BoostingType::Gbdt | BoostingType::Dart(_) => self.scores.as_mut_slice(),
            BoostingType::Rf => self.rf_tree_sum.as_mut_slice(),
        };

        // In-bag rows directly via leaf `NodeRange`s (`0` tree traversals!): parallel 64B-slab-
        // disjoint L1d-tiled pass when all terminal leaves have ascending sorted row ranges.
        let all_sorted = self
            .build_nodes
            .iter()
            .all(|n| !n.is_leaf() || n.range_sorted);
        if bag_rows >= PARALLEL_INBAG_SCORE_MIN_ROWS
            && pool.num_threads() > 1
            && self.n_rows <= u32::MAX as usize
            && all_sorted
        {
            let n_rows = self.n_rows;
            let num_chunks = pool
                .num_threads()
                .saturating_mul(2)
                .min(n_rows / 1_024)
                .clamp(2, MAX_PARALLEL_SLOTS);
            let slab_rows_base = n_rows.div_ceil(num_chunks).next_multiple_of(8);
            let mut slots: [InBagScoreSlabSlot<'_>; MAX_PARALLEL_SLOTS] =
                [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_PARALLEL_SLOTS];
            let mut rest_scores: &mut [f64] = target_scores;
            let mut row_start = 0usize;
            let mut actual_chunks = 0usize;

            while row_start < n_rows && actual_chunks < num_chunks {
                let row_end = if actual_chunks + 1 == num_chunks {
                    n_rows
                } else {
                    (row_start + slab_rows_base).min(n_rows)
                };
                let take_rows = row_end - row_start;
                let (head, tail) = rest_scores.split_at_mut(take_rows * k_outputs);
                *slots[actual_chunks]
                    .get_mut()
                    .unwrap_or_else(|e| e.into_inner()) = Some((row_start, row_end, head));
                row_start = row_end;
                rest_scores = tail;
                actual_chunks += 1;
            }

            let next_chunk = AtomicUsize::new(0);
            let eff_threads = pool
                .num_threads()
                .min(actual_chunks)
                .min((n_rows.saturating_mul(k_outputs) / 4_096).max(2));
            let build_nodes_ref = self.build_nodes.as_slice();
            let node_weights_ref = vf.node_weights.as_slice();

            pool.broadcast_up_to(eff_threads, |tid, _| {
                if tid >= actual_chunks {
                    return;
                }
                loop {
                    let cid = next_chunk.fetch_add(1, Ordering::Relaxed);
                    if cid >= actual_chunks {
                        break;
                    }
                    let Some((r_start, r_end, scores_chunk)) =
                        slots[cid].lock().unwrap_or_else(|e| e.into_inner()).take()
                    else {
                        continue;
                    };
                    let r_start_u32 = r_start as u32;
                    let r_end_u32 = r_end as u32;
                    let tile_rows =
                        (32_768 / (k_outputs.saturating_mul(8)).max(8)).clamp(256, 4_096);
                    let mut cursors = [(0usize, 0usize, 0usize, 0u8); 64];
                    let mut n_ov = 0usize;
                    let mut overflowed = false;

                    for (b_id, b_node) in build_nodes_ref.iter().enumerate() {
                        if !b_node.is_leaf() {
                            continue;
                        }
                        let base_idx = b_node.range.start;
                        let leaf_idx =
                            &indices_side(indices_ref, b_node.buf_tag)[b_node.range.as_range()];
                        let (Some(&first), Some(&last)) = (leaf_idx.first(), leaf_idx.last())
                        else {
                            continue;
                        };
                        if last < r_start_u32 || first >= r_end_u32 {
                            continue;
                        }
                        let lo = if first >= r_start_u32 {
                            0
                        } else {
                            leaf_idx.partition_point(|&r| r < r_start_u32)
                        };
                        let hi = if last < r_end_u32 {
                            leaf_idx.len()
                        } else {
                            lo + leaf_idx[lo..].partition_point(|&r| r < r_end_u32)
                        };
                        if lo >= hi {
                            continue;
                        }
                        if n_ov < cursors.len() {
                            cursors[n_ov] = (base_idx + lo, base_idx + hi, b_id, b_node.buf_tag);
                            n_ov += 1;
                        } else {
                            overflowed = true;
                            break;
                        }
                    }

                    if !overflowed {
                        let mut t_start = r_start;
                        while t_start < r_end {
                            let t_end = (t_start + tile_rows).min(r_end);
                            let t_end_u32 = t_end as u32;
                            for (cur, end, b_id, tag) in &mut cursors[..n_ov] {
                                let side = indices_side(indices_ref, *tag);
                                let w_off = (*b_id) * k_outputs;
                                let mut p = *cur;
                                let e = *end;
                                match k_outputs {
                                    2 => {
                                        let d0 = canonicalize_zero(node_weights_ref[w_off] * lr);
                                        let d1 =
                                            canonicalize_zero(node_weights_ref[w_off + 1] * lr);
                                        while p < e {
                                            let rid = side[p];
                                            if rid >= t_end_u32 {
                                                break;
                                            }
                                            let s = (rid as usize - r_start) * 2;
                                            scores_chunk[s] += d0;
                                            scores_chunk[s + 1] += d1;
                                            p += 1;
                                        }
                                    }
                                    3 => {
                                        let d0 = canonicalize_zero(node_weights_ref[w_off] * lr);
                                        let d1 =
                                            canonicalize_zero(node_weights_ref[w_off + 1] * lr);
                                        let d2 =
                                            canonicalize_zero(node_weights_ref[w_off + 2] * lr);
                                        while p < e {
                                            let rid = side[p];
                                            if rid >= t_end_u32 {
                                                break;
                                            }
                                            let s = (rid as usize - r_start) * 3;
                                            scores_chunk[s] += d0;
                                            scores_chunk[s + 1] += d1;
                                            scores_chunk[s + 2] += d2;
                                            p += 1;
                                        }
                                    }
                                    7 => {
                                        let d0 = canonicalize_zero(node_weights_ref[w_off] * lr);
                                        let d1 =
                                            canonicalize_zero(node_weights_ref[w_off + 1] * lr);
                                        let d2 =
                                            canonicalize_zero(node_weights_ref[w_off + 2] * lr);
                                        let d3 =
                                            canonicalize_zero(node_weights_ref[w_off + 3] * lr);
                                        let d4 =
                                            canonicalize_zero(node_weights_ref[w_off + 4] * lr);
                                        let d5 =
                                            canonicalize_zero(node_weights_ref[w_off + 5] * lr);
                                        let d6 =
                                            canonicalize_zero(node_weights_ref[w_off + 6] * lr);
                                        while p < e {
                                            let rid = side[p];
                                            if rid >= t_end_u32 {
                                                break;
                                            }
                                            let s = (rid as usize - r_start) * 7;
                                            scores_chunk[s] += d0;
                                            scores_chunk[s + 1] += d1;
                                            scores_chunk[s + 2] += d2;
                                            scores_chunk[s + 3] += d3;
                                            scores_chunk[s + 4] += d4;
                                            scores_chunk[s + 5] += d5;
                                            scores_chunk[s + 6] += d6;
                                            p += 1;
                                        }
                                    }
                                    _ => {
                                        while p < e {
                                            let rid = side[p];
                                            if rid >= t_end_u32 {
                                                break;
                                            }
                                            let s = (rid as usize - r_start) * k_outputs;
                                            for k in 0..k_outputs {
                                                scores_chunk[s + k] += canonicalize_zero(
                                                    node_weights_ref[w_off + k] * lr,
                                                );
                                            }
                                            p += 1;
                                        }
                                    }
                                }
                                *cur = p;
                            }
                            t_start = t_end;
                        }
                    } else {
                        for (b_id, b_node) in build_nodes_ref.iter().enumerate() {
                            if !b_node.is_leaf() {
                                continue;
                            }
                            let leaf_idx =
                                &indices_side(indices_ref, b_node.buf_tag)[b_node.range.as_range()];
                            let (Some(&first), Some(&last)) = (leaf_idx.first(), leaf_idx.last())
                            else {
                                continue;
                            };
                            if last < r_start_u32 || first >= r_end_u32 {
                                continue;
                            }
                            let lo = if first >= r_start_u32 {
                                0
                            } else {
                                leaf_idx.partition_point(|&r| r < r_start_u32)
                            };
                            let hi = if last < r_end_u32 {
                                leaf_idx.len()
                            } else {
                                lo + leaf_idx[lo..].partition_point(|&r| r < r_end_u32)
                            };
                            let w_off = b_id * k_outputs;
                            for &rid in &leaf_idx[lo..hi] {
                                let s = (rid as usize - r_start) * k_outputs;
                                for k in 0..k_outputs {
                                    scores_chunk[s + k] +=
                                        canonicalize_zero(node_weights_ref[w_off + k] * lr);
                                }
                            }
                        }
                    }
                }
            });
        } else {
            for (b_id, b_node) in self.build_nodes.iter().enumerate() {
                if !b_node.is_leaf() {
                    continue;
                }
                let w_off = b_id * k_outputs;
                for &row_u32 in &indices_side(indices_ref, b_node.buf_tag)[b_node.range.as_range()]
                {
                    let s_off = (row_u32 as usize) * k_outputs;
                    for k in 0..k_outputs {
                        target_scores[s_off + k] +=
                            canonicalize_zero(vf.node_weights[w_off + k] * lr);
                    }
                }
            }
        }

        // OOB rows via `quant_nodes` leaf_id lookup + `quant_leaf_values`.
        // OOB indices always reside untouched in `indices_ref.active()[bag_rows..self.n_rows]`.
        let q_nodes = self.quant_nodes.as_slice();
        let q_cats = self.quant_cat_bitsets.as_slice();
        let q_leaves = vf.quant_leaf_values.as_slice();
        let train_rows_ref = self.train_rows.as_deref();
        for &row_u32 in &indices_ref.active()[bag_rows..self.n_rows] {
            let r = row_u32 as usize;
            let ds_row = match train_rows_ref {
                Some(tr) => tr[r] as usize,
                None => r,
            };
            let leaf_id = eval_quant_tree_leaf_id(q_nodes, q_cats, dataset, ds_row)?;
            let lv = &q_leaves[leaf_id * k_outputs..(leaf_id + 1) * k_outputs];
            let s_off = r * k_outputs;
            for k in 0..k_outputs {
                target_scores[s_off + k] += lv[k];
            }
        }

        if matches!(self.config.boosting, BoostingType::Rf) {
            let m = (self.rf_completed_rounds + 1) as f64;
            let init = self.rf_init_scores.as_slice();
            let tree_sum = self.rf_tree_sum.as_slice();
            let scores = self.scores.as_mut_slice();
            for idx in 0..scores.len() {
                scores[idx] = init[idx] + tree_sum[idx] / m;
            }
            self.rf_completed_rounds += 1;
        }
        Ok(())
    }
}

/// Parallel 64B-slab-disjoint L1d-tiled in-bag score accumulation for symmetric (`ObliviousTree`)
/// leaves (`leaf_dim == 1` or `leaf_dim >= 2`, `0`-ULP `1T == NT`, zero heap allocations).
#[allow(clippy::too_many_arguments)]
fn accumulate_oblivious_leaves_into_scores(
    leaf_ranges: &[NodeRange],
    q_leaves: &[f64],
    active: &[u32],
    target_scores: &mut [f64],
    n_rows: usize,
    num_outputs: usize,
    leaf_dim: usize,
    output_idx: usize,
    bag_rows: usize,
    ranges_sorted: bool,
    pool: &ThreadPool,
) {
    let row_stride = num_outputs;
    let use_parallel = bag_rows >= PARALLEL_INBAG_SCORE_MIN_ROWS
        && pool.num_threads() > 1
        && n_rows <= u32::MAX as usize
        && ranges_sorted;

    if !use_parallel {
        if leaf_dim == 1 {
            if num_outputs == 1 {
                for (leaf_id, range) in leaf_ranges.iter().enumerate() {
                    let delta = q_leaves[leaf_id];
                    for &row_u32 in &active[range.as_range()] {
                        target_scores[row_u32 as usize] += delta;
                    }
                }
            } else {
                for (leaf_id, range) in leaf_ranges.iter().enumerate() {
                    let delta = q_leaves[leaf_id];
                    for &row_u32 in &active[range.as_range()] {
                        target_scores[(row_u32 as usize) * num_outputs + output_idx] += delta;
                    }
                }
            }
        } else {
            for (leaf_id, range) in leaf_ranges.iter().enumerate() {
                let lv = &q_leaves[leaf_id * leaf_dim..(leaf_id + 1) * leaf_dim];
                for &row_u32 in &active[range.as_range()] {
                    let base = (row_u32 as usize) * leaf_dim;
                    for k in 0..leaf_dim {
                        target_scores[base + k] += lv[k];
                    }
                }
            }
        }
        return;
    }

    let num_chunks = pool
        .num_threads()
        .saturating_mul(2)
        .min(n_rows / 1_024)
        .clamp(2, MAX_PARALLEL_SLOTS);
    let slab_rows_base = n_rows.div_ceil(num_chunks).next_multiple_of(8);
    let mut slots: [InBagScoreSlabSlot<'_>; MAX_PARALLEL_SLOTS] =
        [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_PARALLEL_SLOTS];
    let mut rest_scores: &mut [f64] = target_scores;
    let mut row_start = 0usize;
    let mut actual_chunks = 0usize;

    while row_start < n_rows && actual_chunks < num_chunks {
        let row_end = if actual_chunks + 1 == num_chunks {
            n_rows
        } else {
            (row_start + slab_rows_base).min(n_rows)
        };
        let take_rows = row_end - row_start;
        let (head, tail) = rest_scores.split_at_mut(take_rows * row_stride);
        *slots[actual_chunks]
            .get_mut()
            .unwrap_or_else(|e| e.into_inner()) = Some((row_start, row_end, head));
        row_start = row_end;
        rest_scores = tail;
        actual_chunks += 1;
    }

    let next_chunk = AtomicUsize::new(0);
    let eff_threads = pool
        .num_threads()
        .min(actual_chunks)
        .min((n_rows.saturating_mul(row_stride) / 4_096).max(2));

    pool.broadcast_up_to(eff_threads, |tid, _| {
        if tid >= actual_chunks {
            return;
        }
        loop {
            let cid = next_chunk.fetch_add(1, Ordering::Relaxed);
            if cid >= actual_chunks {
                break;
            }
            let Some((r_start, r_end, scores_chunk)) =
                slots[cid].lock().unwrap_or_else(|e| e.into_inner()).take()
            else {
                continue;
            };
            let r_start_u32 = r_start as u32;
            let r_end_u32 = r_end as u32;
            let tile_rows = (32_768 / (row_stride.saturating_mul(8)).max(8)).clamp(256, 4_096);
            let mut cursors = [(0usize, 0usize, 0usize); 64];
            let mut n_ov = 0usize;
            let mut overflowed = false;

            for (leaf_id, range) in leaf_ranges.iter().enumerate() {
                if range.len == 0 {
                    continue;
                }
                let leaf_idx = &active[range.as_range()];
                let (Some(&first), Some(&last)) = (leaf_idx.first(), leaf_idx.last()) else {
                    continue;
                };
                if last < r_start_u32 || first >= r_end_u32 {
                    continue;
                }
                let lo = if first >= r_start_u32 {
                    0
                } else {
                    leaf_idx.partition_point(|&r| r < r_start_u32)
                };
                let hi = if last < r_end_u32 {
                    leaf_idx.len()
                } else {
                    lo + leaf_idx[lo..].partition_point(|&r| r < r_end_u32)
                };
                if lo >= hi {
                    continue;
                }
                if n_ov < cursors.len() {
                    cursors[n_ov] = (range.start + lo, range.start + hi, leaf_id);
                    n_ov += 1;
                } else {
                    overflowed = true;
                    break;
                }
            }

            if !overflowed {
                let mut t_start = r_start;
                while t_start < r_end {
                    let t_end = (t_start + tile_rows).min(r_end);
                    let t_end_u32 = t_end as u32;
                    if leaf_dim == 1 {
                        if num_outputs == 1 {
                            for (cur, end, leaf_id) in &mut cursors[..n_ov] {
                                let d = q_leaves[*leaf_id];
                                let mut p = *cur;
                                let e = *end;
                                while p < e {
                                    let rid = active[p];
                                    if rid >= t_end_u32 {
                                        break;
                                    }
                                    scores_chunk[rid as usize - r_start] += d;
                                    p += 1;
                                }
                                *cur = p;
                            }
                        } else {
                            for (cur, end, leaf_id) in &mut cursors[..n_ov] {
                                let d = q_leaves[*leaf_id];
                                let mut p = *cur;
                                let e = *end;
                                while p < e {
                                    let rid = active[p];
                                    if rid >= t_end_u32 {
                                        break;
                                    }
                                    scores_chunk
                                        [(rid as usize - r_start) * num_outputs + output_idx] += d;
                                    p += 1;
                                }
                                *cur = p;
                            }
                        }
                    } else {
                        for (cur, end, leaf_id) in &mut cursors[..n_ov] {
                            let lv = &q_leaves[(*leaf_id) * leaf_dim..(*leaf_id + 1) * leaf_dim];
                            let mut p = *cur;
                            let e = *end;
                            match leaf_dim {
                                2 => {
                                    let (d0, d1) = (lv[0], lv[1]);
                                    while p < e {
                                        let rid = active[p];
                                        if rid >= t_end_u32 {
                                            break;
                                        }
                                        let s = (rid as usize - r_start) * 2;
                                        scores_chunk[s] += d0;
                                        scores_chunk[s + 1] += d1;
                                        p += 1;
                                    }
                                }
                                3 => {
                                    let (d0, d1, d2) = (lv[0], lv[1], lv[2]);
                                    while p < e {
                                        let rid = active[p];
                                        if rid >= t_end_u32 {
                                            break;
                                        }
                                        let s = (rid as usize - r_start) * 3;
                                        scores_chunk[s] += d0;
                                        scores_chunk[s + 1] += d1;
                                        scores_chunk[s + 2] += d2;
                                        p += 1;
                                    }
                                }
                                4 => {
                                    let (d0, d1, d2, d3) = (lv[0], lv[1], lv[2], lv[3]);
                                    while p < e {
                                        let rid = active[p];
                                        if rid >= t_end_u32 {
                                            break;
                                        }
                                        let s = (rid as usize - r_start) * 4;
                                        scores_chunk[s] += d0;
                                        scores_chunk[s + 1] += d1;
                                        scores_chunk[s + 2] += d2;
                                        scores_chunk[s + 3] += d3;
                                        p += 1;
                                    }
                                }
                                7 => {
                                    let (d0, d1, d2, d3, d4, d5, d6) =
                                        (lv[0], lv[1], lv[2], lv[3], lv[4], lv[5], lv[6]);
                                    while p < e {
                                        let rid = active[p];
                                        if rid >= t_end_u32 {
                                            break;
                                        }
                                        let s = (rid as usize - r_start) * 7;
                                        scores_chunk[s] += d0;
                                        scores_chunk[s + 1] += d1;
                                        scores_chunk[s + 2] += d2;
                                        scores_chunk[s + 3] += d3;
                                        scores_chunk[s + 4] += d4;
                                        scores_chunk[s + 5] += d5;
                                        scores_chunk[s + 6] += d6;
                                        p += 1;
                                    }
                                }
                                _ => {
                                    while p < e {
                                        let rid = active[p];
                                        if rid >= t_end_u32 {
                                            break;
                                        }
                                        let s = (rid as usize - r_start) * leaf_dim;
                                        for k in 0..leaf_dim {
                                            scores_chunk[s + k] += lv[k];
                                        }
                                        p += 1;
                                    }
                                }
                            }
                            *cur = p;
                        }
                    }
                    t_start = t_end;
                }
            } else {
                for (leaf_id, range) in leaf_ranges.iter().enumerate() {
                    if range.len == 0 {
                        continue;
                    }
                    let leaf_idx = &active[range.as_range()];
                    let (Some(&first), Some(&last)) = (leaf_idx.first(), leaf_idx.last()) else {
                        continue;
                    };
                    if last < r_start_u32 || first >= r_end_u32 {
                        continue;
                    }
                    let lo = if first >= r_start_u32 {
                        0
                    } else {
                        leaf_idx.partition_point(|&r| r < r_start_u32)
                    };
                    let hi = if last < r_end_u32 {
                        leaf_idx.len()
                    } else {
                        lo + leaf_idx[lo..].partition_point(|&r| r < r_end_u32)
                    };
                    if leaf_dim == 1 {
                        let d = q_leaves[leaf_id];
                        if num_outputs == 1 {
                            for &rid in &leaf_idx[lo..hi] {
                                scores_chunk[rid as usize - r_start] += d;
                            }
                        } else {
                            for &rid in &leaf_idx[lo..hi] {
                                scores_chunk
                                    [(rid as usize - r_start) * num_outputs + output_idx] += d;
                            }
                        }
                    } else {
                        let lv = &q_leaves[leaf_id * leaf_dim..(leaf_id + 1) * leaf_dim];
                        for &rid in &leaf_idx[lo..hi] {
                            let s = (rid as usize - r_start) * leaf_dim;
                            for k in 0..leaf_dim {
                                scores_chunk[s + k] += lv[k];
                            }
                        }
                    }
                }
            }
        }
    });
}

#[inline]
fn eval_quant_tree_leaf_id(
    quant_nodes: &[QuantTreeNode],
    quant_cat_bitsets: &[u64],
    dataset: &QuantizedDataset,
    row: usize,
) -> Result<usize> {
    let mut idx = 0usize;
    loop {
        let node = quant_nodes[idx];
        if node.is_leaf {
            return Ok(node.right_child as usize);
        }
        let bin = dataset.bin_at(row, node.feature as usize)?;
        let go_left = eval_quant_node_bin(node, quant_cat_bitsets, bin);
        idx = if go_left {
            node.left_child as usize
        } else {
            node.right_child as usize
        };
    }
}

#[inline]
fn eval_quant_tree_row_bins_leaf_id(
    quant_nodes: &[QuantTreeNode],
    quant_cat_bitsets: &[u64],
    row_bins: &[u16],
) -> usize {
    let mut idx = 0usize;
    loop {
        let node = quant_nodes[idx];
        if node.is_leaf {
            return node.right_child as usize;
        }
        let bin = row_bins[node.feature as usize];
        let go_left = eval_quant_node_bin(node, quant_cat_bitsets, bin);
        idx = if go_left {
            node.left_child as usize
        } else {
            node.right_child as usize
        };
    }
}

#[inline]
fn splitmix_next_usize_below(rng: &mut SplitMix64, bound: usize) -> usize {
    debug_assert!(bound > 0);
    let bound_u64 = bound as u64;
    let threshold = bound_u64.wrapping_neg() % bound_u64;
    loop {
        let r = rng.next_u64();
        if r >= threshold {
            return (r % bound_u64) as usize;
        }
    }
}

#[inline]
fn eval_quant_node_bin(node: QuantTreeNode, quant_cat_bitsets: &[u64], bin: u16) -> bool {
    if bin == EVAL_UNSEEN_MISSING_BIN {
        return node.default_left;
    }
    if node.is_categorical {
        let start = node.cat_bitset_offset as usize;
        let words = usize::from(node.cat_bitset_words);
        let decision = SplitDecision {
            kind: SplitKind::CategoricalBitset {
                left_bitset: &quant_cat_bitsets[start..start + words],
            },
            missing_bin: node.missing_bin,
            default_left: node.default_left,
        };
        decision.eval_bin(bin)
    } else {
        let decision = SplitDecision {
            kind: SplitKind::Numerical {
                threshold: node.threshold_bin,
            },
            missing_bin: node.missing_bin,
            default_left: node.default_left,
        };
        decision.eval_bin(bin)
    }
}

#[inline]
fn eval_quant_tree(
    quant_nodes: &[QuantTreeNode],
    quant_cat_bitsets: &[u64],
    dataset: &QuantizedDataset,
    row: usize,
) -> Result<f64> {
    let mut idx = 0usize;
    loop {
        let node = quant_nodes[idx];
        if node.is_leaf {
            return Ok(node.shrunk_leaf_value);
        }
        let bin = dataset.bin_at(row, node.feature as usize)?;
        idx = if eval_quant_node_bin(node, quant_cat_bitsets, bin) {
            node.left_child as usize
        } else {
            node.right_child as usize
        };
    }
}

#[inline]
fn eval_quant_tree_row_bins(
    quant_nodes: &[QuantTreeNode],
    quant_cat_bitsets: &[u64],
    row_bins: &[u16],
) -> f64 {
    let mut idx = 0usize;
    loop {
        let node = quant_nodes[idx];
        if node.is_leaf {
            return node.shrunk_leaf_value;
        }
        let bin = row_bins[node.feature as usize];
        idx = if eval_quant_node_bin(node, quant_cat_bitsets, bin) {
            node.left_child as usize
        } else {
            node.right_child as usize
        };
    }
}

/// Validates a row-subset index slice against `dataset_n_rows`, returning `Ok(is_strictly_ascending)`.
///
/// Fails closed with [`ArborError::InvalidData`] on empty slices, length `> u32::MAX`, any
/// out-of-bounds index `>= dataset_n_rows`, and (when `require_unique == true`) any duplicate
/// row index.
pub(crate) fn validate_row_subset(
    context: &'static str,
    rows: &[u32],
    dataset_n_rows: usize,
    require_unique: bool,
) -> Result<bool> {
    if rows.is_empty() {
        return Err(ArborError::InvalidData {
            context,
            reason: "row subset must be non-empty".to_string(),
        });
    }
    if u32::try_from(rows.len()).is_err() {
        return Err(ArborError::InvalidData {
            context,
            reason: format!("row subset length ({}) exceeds u32::MAX", rows.len()),
        });
    }
    let mut strictly_ascending = true;
    let mut prev: Option<u32> = None;
    for (pos, &r) in rows.iter().enumerate() {
        if (r as usize) >= dataset_n_rows {
            return Err(ArborError::InvalidData {
                context,
                reason: format!(
                    "row index at position {pos} ({r}) out of bounds for n_rows={dataset_n_rows}"
                ),
            });
        }
        if let Some(p) = prev
            && r <= p
        {
            strictly_ascending = false;
        }
        prev = Some(r);
    }
    if require_unique && !strictly_ascending {
        let mut seen = vec![0u64; dataset_n_rows.div_ceil(64)];
        for (pos, &r) in rows.iter().enumerate() {
            let idx = r as usize;
            let word = idx >> 6;
            let mask = 1u64 << (idx & 63);
            if (seen[word] & mask) != 0 {
                return Err(ArborError::InvalidData {
                    context,
                    reason: format!("duplicate row index {r} at position {pos}"),
                });
            }
            seen[word] |= mask;
        }
    }
    Ok(strictly_ascending)
}

/// Zero-allocation, zero-copy-back ping-pong order-preserving feature partition for zero-copy
/// row-subset training (`indices_side(indices, src_side)[range]` holds local row IDs
/// `0..train_rows.len()` mapped to dataset row `train_rows[local]`).
///
/// Writes partitioned child ranges directly into the opposite side (`src_side ^ 1`) and returns
/// `(left_range, right_range, src_side ^ 1)`.
pub(crate) fn split_feature_subset_with_side(
    indices: &mut DoubleIndexBuf,
    range: NodeRange,
    src_side: u8,
    dataset: &QuantizedDataset,
    train_rows: &[u32],
    feature: usize,
    decision: SplitDecision<'_>,
) -> Result<(NodeRange, NodeRange, u8)> {
    let col = dataset.partition_column(feature)?;
    let num_bins = col.num_bins();
    decision.validate(num_bins)?;

    let mut u8_lut = [0u8; 256];
    let use_u8_lut = num_bins <= 256;
    if use_u8_lut {
        for (b, slot) in u8_lut.iter_mut().enumerate().take(usize::from(num_bins)) {
            *slot = u8::from(decision.eval_bin(b as u16));
        }
    }

    let (active_all, scratch_all) = indices.both_mut();
    let (src_all, dst_all) = if (src_side & 1) == 0 {
        (&*active_all, &mut *scratch_all)
    } else {
        (&*scratch_all, &mut *active_all)
    };
    let src = &src_all[range.as_range()];
    let dst = &mut dst_all[range.as_range()];
    let n = src.len();
    let mut l_pos = 0usize;
    let mut r_pos = n;
    let raw_col = &dataset.columns()[feature];

    match raw_col {
        FeatureColumn::DenseU8 { bins } if use_u8_lut => {
            for &local_u32 in src.iter() {
                let ds_row = train_rows[local_u32 as usize] as usize;
                if u8_lut[usize::from(bins[ds_row])] != 0 {
                    dst[l_pos] = local_u32;
                    l_pos += 1;
                } else {
                    r_pos -= 1;
                    dst[r_pos] = local_u32;
                }
            }
        }
        FeatureColumn::DenseU4 { packed_bins, .. } if use_u8_lut => {
            for &local_u32 in src.iter() {
                let ds_row = train_rows[local_u32 as usize] as usize;
                let byte = packed_bins[ds_row >> 1];
                let b = usize::from(if (ds_row & 1) == 0 {
                    byte & 0x0f
                } else {
                    byte >> 4
                });
                if u8_lut[b] != 0 {
                    dst[l_pos] = local_u32;
                    l_pos += 1;
                } else {
                    r_pos -= 1;
                    dst[r_pos] = local_u32;
                }
            }
        }
        _ => {
            for &local_u32 in src.iter() {
                let ds_row = train_rows[local_u32 as usize] as usize;
                let b = dataset.bin_at(ds_row, feature)?;
                let goes_left = if use_u8_lut {
                    u8_lut[usize::from(b)] != 0
                } else {
                    decision.eval_bin(b)
                };
                if goes_left {
                    dst[l_pos] = local_u32;
                    l_pos += 1;
                } else {
                    r_pos -= 1;
                    dst[r_pos] = local_u32;
                }
            }
        }
    }

    dst[l_pos..n].reverse();
    Ok((
        NodeRange::new(range.start, l_pos),
        NodeRange::new(range.start + l_pos, n - l_pos),
        (src_side & 1) ^ 1,
    ))
}

/// Zero-allocation order-preserving feature partition for zero-copy row-subset training
/// (`indices.active()[range]` holds local row IDs `0..train_rows.len()` mapped to dataset row
/// `train_rows[local]`).
pub(crate) fn split_feature_subset(
    indices: &mut DoubleIndexBuf,
    range: NodeRange,
    dataset: &QuantizedDataset,
    train_rows: &[u32],
    feature: usize,
    decision: SplitDecision<'_>,
) -> Result<(NodeRange, NodeRange)> {
    let (left, right, out_side) =
        split_feature_subset_with_side(indices, range, 0, dataset, train_rows, feature, decision)?;
    if out_side != 0 {
        let (active_all, scratch_all) = indices.both_mut();
        active_all[range.as_range()].copy_from_slice(&scratch_all[range.as_range()]);
    }
    Ok((left, right))
}

#[derive(Clone, Copy, Debug)]
struct CompiledQuantNode {
    feature: u32,
    threshold_bin: u16,
    always_right_finite: bool,
    missing_bin: Option<u16>,
    default_left: bool,
    is_leaf: bool,
    is_categorical: bool,
    cat_bitset_offset: u32,
    cat_bitset_words: u16,
    left_child: u32,
    right_child: u32,
    leaf_id: u32,
    leaf_value: f64,
}

#[inline]
fn eval_compiled_quant_node_bin(
    node: CompiledQuantNode,
    quant_cat_bitsets: &[u64],
    bin: u16,
) -> bool {
    if bin == EVAL_UNSEEN_MISSING_BIN {
        return node.default_left;
    }
    if node.missing_bin == Some(bin) {
        return node.default_left;
    }
    if node.is_categorical {
        let start = node.cat_bitset_offset as usize;
        let words = usize::from(node.cat_bitset_words);
        let w = usize::from(bin) >> 6;
        if w < words {
            ((quant_cat_bitsets[start + w] >> (bin & 63)) & 1) != 0
        } else {
            false
        }
    } else if node.always_right_finite {
        false
    } else {
        bin <= node.threshold_bin
    }
}

fn compile_flat_tree_for_quantized_eval(
    tree: &FlatTree,
    mappers: &BinMappers,
    out_nodes: &mut Vec<CompiledQuantNode>,
    out_cats: &mut Vec<u64>,
) -> Result<()> {
    const CTX: &str = "eval_ensemble_into_quantized_scores";
    out_nodes.clear();
    out_cats.clear();
    let mapper_slice = mappers.as_slice();
    let raw_cat_bitsets = tree.cat_bitsets();

    for node in tree.nodes() {
        if node.is_leaf() {
            out_nodes.push(CompiledQuantNode {
                feature: 0,
                threshold_bin: 0,
                always_right_finite: false,
                missing_bin: None,
                default_left: false,
                is_leaf: true,
                is_categorical: false,
                cat_bitset_offset: 0,
                cat_bitset_words: 0,
                left_child: LEAF_NODE_INDEX,
                right_child: LEAF_NODE_INDEX,
                leaf_id: node.leaf_id(),
                leaf_value: node.leaf_value(),
            });
            continue;
        }
        let feat = node.feature as usize;
        let mapper = mapper_slice
            .get(feat)
            .ok_or_else(|| ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "tree feature {feat} out of bounds for mappers len={}",
                    mapper_slice.len()
                ),
            })?;
        let missing_bin = mapper.missing_bin();
        let default_left = node.default_left();

        if node.is_categorical() {
            let BinMapperKind::Categorical(cat) = mapper.kind() else {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!("categorical split on numerical feature {feat}"),
                });
            };
            let raw_start = node.cat_bitset_offset as usize;
            let raw_words = usize::from(node.cat_bitset_words);
            let raw_bs = &raw_cat_bitsets[raw_start..raw_start + raw_words];
            let q_words = usize::from(mapper.num_bins()).div_ceil(64);
            let q_off = out_cats.len() as u32;
            out_cats.resize(out_cats.len() + q_words, 0u64);
            let q_bs = &mut out_cats[q_off as usize..q_off as usize + q_words];
            for (b, &cat_id) in cat.bin_to_category().iter().enumerate() {
                let w = (cat_id >> 6) as usize;
                let goes_left = if w < raw_bs.len() {
                    ((raw_bs[w] >> (cat_id & 63)) & 1) != 0
                } else {
                    default_left
                };
                if goes_left {
                    q_bs[b >> 6] |= 1u64 << (b & 63);
                }
            }
            if let Some(mb) = missing_bin
                && default_left
            {
                let mb_u = usize::from(mb);
                q_bs[mb_u >> 6] |= 1u64 << (mb_u & 63);
            }
            out_nodes.push(CompiledQuantNode {
                feature: node.feature,
                threshold_bin: 0,
                always_right_finite: false,
                missing_bin,
                default_left,
                is_leaf: false,
                is_categorical: true,
                cat_bitset_offset: q_off,
                cat_bitset_words: q_words as u16,
                left_child: node.left_child,
                right_child: node.right_child(),
                leaf_id: 0,
                leaf_value: 0.0,
            });
        } else {
            let BinMapperKind::Numerical(num) = mapper.kind() else {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!("numerical split on categorical feature {feat}"),
                });
            };
            let ubs = num.upper_bounds();
            let thresh = node.threshold_or_value;
            let left_cnt = if node.is_strict_lt() {
                ubs.partition_point(|&ub| ub < thresh)
            } else {
                ubs.partition_point(|&ub| ub <= thresh)
            };
            let (always_right_finite, threshold_bin) = if left_cnt == 0 {
                (true, 0)
            } else {
                (false, (left_cnt - 1) as u16)
            };
            out_nodes.push(CompiledQuantNode {
                feature: node.feature,
                threshold_bin,
                always_right_finite,
                missing_bin,
                default_left,
                is_leaf: false,
                is_categorical: false,
                cat_bitset_offset: 0,
                cat_bitset_words: 0,
                left_child: node.left_child,
                right_child: node.right_child(),
                leaf_id: 0,
                leaf_value: 0.0,
            });
        }
    }
    Ok(())
}

fn compile_oblivious_tree_for_quantized_eval(
    tree: &ObliviousTree,
    mappers: &BinMappers,
    out_splits: &mut Vec<QuantObliviousSplit>,
    out_always_right: &mut Vec<bool>,
    out_cats: &mut Vec<u64>,
) -> Result<()> {
    const CTX: &str = "eval_ensemble_into_quantized_scores";
    out_splits.clear();
    out_always_right.clear();
    out_cats.clear();
    let mapper_slice = mappers.as_slice();
    let raw_cat_bitsets = tree.cat_bitsets();

    for split in tree.splits() {
        let feat = split.feature as usize;
        let mapper = mapper_slice
            .get(feat)
            .ok_or_else(|| ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "oblivious split feature {feat} out of bounds for mappers len={}",
                    mapper_slice.len()
                ),
            })?;
        let missing_bin = mapper.missing_bin().unwrap_or(u16::MAX);
        let default_left = split.default_left();

        if split.is_categorical() {
            let BinMapperKind::Categorical(cat) = mapper.kind() else {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!("categorical split on numerical feature {feat}"),
                });
            };
            let raw_start = split.cat_bitset_offset as usize;
            let raw_words = usize::from(split.cat_bitset_words);
            let raw_bs = &raw_cat_bitsets[raw_start..raw_start + raw_words];
            let q_words = usize::from(mapper.num_bins()).div_ceil(64);
            let q_off = out_cats.len() as u32;
            out_cats.resize(out_cats.len() + q_words, 0u64);
            let q_bs = &mut out_cats[q_off as usize..q_off as usize + q_words];
            for (b, &cat_id) in cat.bin_to_category().iter().enumerate() {
                let w = (cat_id >> 6) as usize;
                let goes_left = if w < raw_bs.len() {
                    ((raw_bs[w] >> (cat_id & 63)) & 1) != 0
                } else {
                    default_left
                };
                if goes_left {
                    q_bs[b >> 6] |= 1u64 << (b & 63);
                }
            }
            if missing_bin != u16::MAX && default_left {
                let mb_u = usize::from(missing_bin);
                q_bs[mb_u >> 6] |= 1u64 << (mb_u & 63);
            }
            out_splits.push(QuantObliviousSplit {
                feature: split.feature,
                threshold_bin: 0,
                missing_bin,
                default_left,
                is_categorical: true,
                cat_bitset_offset: q_off,
                cat_bitset_words: q_words as u16,
            });
            out_always_right.push(false);
        } else {
            let BinMapperKind::Numerical(num) = mapper.kind() else {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!("numerical split on categorical feature {feat}"),
                });
            };
            let ubs = num.upper_bounds();
            let thresh = split.threshold;
            let left_cnt = if split.is_strict_lt() {
                ubs.partition_point(|&ub| ub < thresh)
            } else {
                ubs.partition_point(|&ub| ub <= thresh)
            };
            let (always_right, threshold_bin) = if left_cnt == 0 {
                (true, 0)
            } else {
                (false, (left_cnt - 1) as u16)
            };
            out_splits.push(QuantObliviousSplit {
                feature: split.feature,
                threshold_bin,
                missing_bin,
                default_left,
                is_categorical: false,
                cat_bitset_offset: 0,
                cat_bitset_words: 0,
            });
            out_always_right.push(always_right);
        }
    }
    Ok(())
}

/// Evaluates all trees in `ensemble` in exact ascending order `0..ensemble.num_trees()` onto
/// `scores` (`len == n_eval_rows * ensemble.num_outputs()`), matching the exact floating-point
/// accumulation order of incremental boosting (`0`-ULP parity).
pub(crate) fn eval_ensemble_into_quantized_scores(
    ensemble: &TreeEnsemble,
    mappers: &BinMappers,
    dataset: &QuantizedDataset,
    row_subset: Option<&[u32]>,
    scores: &mut [f64],
    pool: &ThreadPool,
) -> Result<()> {
    const CTX: &str = "eval_ensemble_into_quantized_scores";
    let n_rows = row_subset.map_or_else(|| dataset.n_rows(), |r| r.len());
    let k = ensemble.num_outputs();
    let leaf_dim = ensemble.leaf_vector_dim() as usize;
    check_slice_shape(CTX, scores.len(), n_rows, k)?;
    if ensemble.num_trees() == 0 {
        return Ok(());
    }

    match ensemble.tree_storage() {
        EnsembleTrees::Flat(trees) => {
            let mut q_nodes = Vec::new();
            let mut q_cats = Vec::new();
            for (t_idx, tree) in trees.iter().enumerate() {
                compile_flat_tree_for_quantized_eval(tree, mappers, &mut q_nodes, &mut q_cats)?;
                let nodes_ref = q_nodes.as_slice();
                let cats_ref = q_cats.as_slice();
                if leaf_dim == 1 {
                    let out_c = t_idx % k;
                    GbdtWorkspace::apply_quant_rows_parallel(
                        n_rows,
                        k,
                        scores,
                        pool,
                        |r, row_scores| {
                            let ds_row = row_subset.map_or(r, |rs| rs[r] as usize);
                            let mut idx = 0usize;
                            loop {
                                let node = nodes_ref[idx];
                                if node.is_leaf {
                                    row_scores[out_c] += node.leaf_value;
                                    return Ok(());
                                }
                                let bin = dataset.bin_at(ds_row, node.feature as usize)?;
                                idx = if eval_compiled_quant_node_bin(node, cats_ref, bin) {
                                    node.left_child as usize
                                } else {
                                    node.right_child as usize
                                };
                            }
                        },
                    )?;
                } else {
                    let leaf_vals = tree.leaf_values().ok_or_else(|| ArborError::InvalidData {
                        context: CTX,
                        reason: "vector-leaf FlatTree missing leaf_values slab".to_string(),
                    })?;
                    GbdtWorkspace::apply_quant_rows_parallel(
                        n_rows,
                        k,
                        scores,
                        pool,
                        |r, row_scores| {
                            let ds_row = row_subset.map_or(r, |rs| rs[r] as usize);
                            let mut idx = 0usize;
                            loop {
                                let node = nodes_ref[idx];
                                if node.is_leaf {
                                    let lid = node.leaf_id as usize;
                                    let lv = &leaf_vals[lid * leaf_dim..(lid + 1) * leaf_dim];
                                    for c in 0..leaf_dim {
                                        row_scores[c] += lv[c];
                                    }
                                    return Ok(());
                                }
                                let bin = dataset.bin_at(ds_row, node.feature as usize)?;
                                idx = if eval_compiled_quant_node_bin(node, cats_ref, bin) {
                                    node.left_child as usize
                                } else {
                                    node.right_child as usize
                                };
                            }
                        },
                    )?;
                }
            }
        }
        EnsembleTrees::Oblivious(trees) => {
            let mut q_splits = Vec::new();
            let mut always_right = Vec::new();
            let mut q_cats = Vec::new();
            for (t_idx, tree) in trees.iter().enumerate() {
                compile_oblivious_tree_for_quantized_eval(
                    tree,
                    mappers,
                    &mut q_splits,
                    &mut always_right,
                    &mut q_cats,
                )?;
                let splits_ref = q_splits.as_slice();
                let ar_ref = always_right.as_slice();
                let cats_ref = q_cats.as_slice();
                let leaf_vals = tree.leaf_values();
                if leaf_dim == 1 {
                    let out_c = t_idx % k;
                    GbdtWorkspace::apply_quant_rows_parallel(
                        n_rows,
                        k,
                        scores,
                        pool,
                        |r, row_scores| {
                            let ds_row = row_subset.map_or(r, |rs| rs[r] as usize);
                            let mut lid = 0usize;
                            for (sp, &ar) in splits_ref.iter().zip(ar_ref.iter()) {
                                let bin = dataset.bin_at(ds_row, sp.feature as usize)?;
                                let goes_left = if bin == sp.missing_bin {
                                    sp.default_left
                                } else if sp.is_categorical {
                                    let w = usize::from(bin) >> 6;
                                    if w < usize::from(sp.cat_bitset_words) {
                                        ((cats_ref[sp.cat_bitset_offset as usize + w]
                                            >> (bin & 63))
                                            & 1)
                                            != 0
                                    } else {
                                        false
                                    }
                                } else if ar {
                                    false
                                } else {
                                    bin <= sp.threshold_bin
                                };
                                lid = (lid << 1) | usize::from(!goes_left);
                            }
                            row_scores[out_c] += leaf_vals[lid];
                            Ok(())
                        },
                    )?;
                } else {
                    GbdtWorkspace::apply_quant_rows_parallel(
                        n_rows,
                        k,
                        scores,
                        pool,
                        |r, row_scores| {
                            let ds_row = row_subset.map_or(r, |rs| rs[r] as usize);
                            let mut lid = 0usize;
                            for (sp, &ar) in splits_ref.iter().zip(ar_ref.iter()) {
                                let bin = dataset.bin_at(ds_row, sp.feature as usize)?;
                                let goes_left = if bin == sp.missing_bin {
                                    sp.default_left
                                } else if sp.is_categorical {
                                    let w = usize::from(bin) >> 6;
                                    if w < usize::from(sp.cat_bitset_words) {
                                        ((cats_ref[sp.cat_bitset_offset as usize + w]
                                            >> (bin & 63))
                                            & 1)
                                            != 0
                                    } else {
                                        false
                                    }
                                } else if ar {
                                    false
                                } else {
                                    bin <= sp.threshold_bin
                                };
                                lid = (lid << 1) | usize::from(!goes_left);
                            }
                            let lv = &leaf_vals[lid * leaf_dim..(lid + 1) * leaf_dim];
                            for c in 0..leaf_dim {
                                row_scores[c] += lv[c];
                            }
                            Ok(())
                        },
                    )?;
                }
            }
        }
    }
    Ok(())
}

/// Evaluates all trees in `ensemble` in exact ascending order `0..ensemble.num_trees()` onto
/// `scores` over pre-quantized row-major validation bins `eval_bins` (`n_rows * n_features`).
pub(crate) fn eval_ensemble_into_block_bins_scores(
    ensemble: &TreeEnsemble,
    mappers: &BinMappers,
    eval_bins: &[u16],
    n_rows: usize,
    scores: &mut [f64],
    pool: &ThreadPool,
) -> Result<()> {
    const CTX: &str = "eval_ensemble_into_block_bins_scores";
    let n_features = ensemble.n_features();
    let k = ensemble.num_outputs();
    let leaf_dim = ensemble.leaf_vector_dim() as usize;
    check_slice_shape(CTX, eval_bins.len(), n_rows, n_features)?;
    check_slice_shape(CTX, scores.len(), n_rows, k)?;
    if ensemble.num_trees() == 0 {
        return Ok(());
    }

    match ensemble.tree_storage() {
        EnsembleTrees::Flat(trees) => {
            let mut q_nodes = Vec::new();
            let mut q_cats = Vec::new();
            for (t_idx, tree) in trees.iter().enumerate() {
                compile_flat_tree_for_quantized_eval(tree, mappers, &mut q_nodes, &mut q_cats)?;
                let nodes_ref = q_nodes.as_slice();
                let cats_ref = q_cats.as_slice();
                if leaf_dim == 1 {
                    let out_c = t_idx % k;
                    GbdtWorkspace::apply_quant_rows_parallel(
                        n_rows,
                        k,
                        scores,
                        pool,
                        |r, row_scores| {
                            let rb = &eval_bins[r * n_features..(r + 1) * n_features];
                            let mut idx = 0usize;
                            loop {
                                let node = nodes_ref[idx];
                                if node.is_leaf {
                                    row_scores[out_c] += node.leaf_value;
                                    return Ok(());
                                }
                                let bin = rb[node.feature as usize];
                                idx = if eval_compiled_quant_node_bin(node, cats_ref, bin) {
                                    node.left_child as usize
                                } else {
                                    node.right_child as usize
                                };
                            }
                        },
                    )?;
                } else {
                    let leaf_vals = tree.leaf_values().ok_or_else(|| ArborError::InvalidData {
                        context: CTX,
                        reason: "vector-leaf FlatTree missing leaf_values slab".to_string(),
                    })?;
                    GbdtWorkspace::apply_quant_rows_parallel(
                        n_rows,
                        k,
                        scores,
                        pool,
                        |r, row_scores| {
                            let rb = &eval_bins[r * n_features..(r + 1) * n_features];
                            let mut idx = 0usize;
                            loop {
                                let node = nodes_ref[idx];
                                if node.is_leaf {
                                    let lid = node.leaf_id as usize;
                                    let lv = &leaf_vals[lid * leaf_dim..(lid + 1) * leaf_dim];
                                    for c in 0..leaf_dim {
                                        row_scores[c] += lv[c];
                                    }
                                    return Ok(());
                                }
                                let bin = rb[node.feature as usize];
                                idx = if eval_compiled_quant_node_bin(node, cats_ref, bin) {
                                    node.left_child as usize
                                } else {
                                    node.right_child as usize
                                };
                            }
                        },
                    )?;
                }
            }
        }
        EnsembleTrees::Oblivious(trees) => {
            let mut q_splits = Vec::new();
            let mut always_right = Vec::new();
            let mut q_cats = Vec::new();
            for (t_idx, tree) in trees.iter().enumerate() {
                compile_oblivious_tree_for_quantized_eval(
                    tree,
                    mappers,
                    &mut q_splits,
                    &mut always_right,
                    &mut q_cats,
                )?;
                let splits_ref = q_splits.as_slice();
                let ar_ref = always_right.as_slice();
                let cats_ref = q_cats.as_slice();
                let leaf_vals = tree.leaf_values();
                if leaf_dim == 1 {
                    let out_c = t_idx % k;
                    GbdtWorkspace::apply_quant_rows_parallel(
                        n_rows,
                        k,
                        scores,
                        pool,
                        |r, row_scores| {
                            let rb = &eval_bins[r * n_features..(r + 1) * n_features];
                            let mut lid = 0usize;
                            for (sp, &ar) in splits_ref.iter().zip(ar_ref.iter()) {
                                let bin = rb[sp.feature as usize];
                                let goes_left =
                                    if bin == EVAL_UNSEEN_MISSING_BIN || bin == sp.missing_bin {
                                        sp.default_left
                                    } else if sp.is_categorical {
                                        let w = usize::from(bin) >> 6;
                                        if w < usize::from(sp.cat_bitset_words) {
                                            ((cats_ref[sp.cat_bitset_offset as usize + w]
                                                >> (bin & 63))
                                                & 1)
                                                != 0
                                        } else {
                                            false
                                        }
                                    } else if ar {
                                        false
                                    } else {
                                        bin <= sp.threshold_bin
                                    };
                                lid = (lid << 1) | usize::from(!goes_left);
                            }
                            row_scores[out_c] += leaf_vals[lid];
                            Ok(())
                        },
                    )?;
                } else {
                    GbdtWorkspace::apply_quant_rows_parallel(
                        n_rows,
                        k,
                        scores,
                        pool,
                        |r, row_scores| {
                            let rb = &eval_bins[r * n_features..(r + 1) * n_features];
                            let mut lid = 0usize;
                            for (sp, &ar) in splits_ref.iter().zip(ar_ref.iter()) {
                                let bin = rb[sp.feature as usize];
                                let goes_left =
                                    if bin == EVAL_UNSEEN_MISSING_BIN || bin == sp.missing_bin {
                                        sp.default_left
                                    } else if sp.is_categorical {
                                        let w = usize::from(bin) >> 6;
                                        if w < usize::from(sp.cat_bitset_words) {
                                            ((cats_ref[sp.cat_bitset_offset as usize + w]
                                                >> (bin & 63))
                                                & 1)
                                                != 0
                                        } else {
                                            false
                                        }
                                    } else if ar {
                                        false
                                    } else {
                                        bin <= sp.threshold_bin
                                    };
                                lid = (lid << 1) | usize::from(!goes_left);
                            }
                            let lv = &leaf_vals[lid * leaf_dim..(lid + 1) * leaf_dim];
                            for c in 0..leaf_dim {
                                row_scores[c] += lv[c];
                            }
                            Ok(())
                        },
                    )?;
                }
            }
        }
    }
    Ok(())
}

/// Builds a single-pass histogram for one [`ExecutionGroup`] (either unbundled `Single` or
/// multi-feature EFB `Bundle`) directly into `(bins_chunk, counts_chunk)` starting at `base_off`.
#[allow(clippy::too_many_arguments)]
fn build_exec_group_single_pass<G: GbdtGradExt>(
    group: ExecutionGroup,
    columns: &[arborsum_core::dataset::FeatureColumn],
    col_metas: &[arborsum_core::dataset::FeatureColumnMeta],
    bundles: &[arborsum_core::dataset::FeatureBundle],
    bundle_workspaces: &[BundleWorkspace],
    layout_feats: &[FeatureHistSlotMeta],
    base_off: usize,
    range: NodeRange,
    is_contiguous: bool,
    leaf_indices: &[u32],
    leaf_grads: &[G],
    known_sorted: Option<bool>,
    leaf_total: HistBin,
    deterministic: bool,
    single_det_1buf: bool,
    bundle_det_1buf: bool,
    eff_l1d: usize,
    bins_chunk: &mut [HistBin],
    counts_chunk: &mut [u32],
) -> Result<()> {
    match group {
        ExecutionGroup::Single { feature } => {
            let f = feature as usize;
            let fm = layout_feats[f];
            let rel_off = fm.slot_offset - base_off;
            let nb = usize::from(fm.num_bins);
            let dst_b = &mut bins_chunk[rel_off..rel_off + nb];
            let dst_c = &mut counts_chunk[rel_off..rel_off + nb];
            let dense_bufs =
                select_dense_accum_bufs(deterministic, single_det_1buf, eff_l1d, fm.num_bins);
            G::build_column_single_pass(
                &columns[f],
                &col_metas[f],
                range,
                is_contiguous,
                leaf_indices,
                leaf_grads,
                known_sorted,
                leaf_total,
                single_det_1buf,
                dense_bufs,
                true,
                dst_b,
                dst_c,
            )
        }
        ExecutionGroup::Bundle { bundle_id } => {
            let b_id = bundle_id as usize;
            let bundle = &bundles[b_id];
            let bw = &bundle_workspaces[b_id];
            let rel_off = bw.slot_start - base_off;
            let (lut, active_flags) = bw.active_lut_and_flags();
            let dst_b = &mut bins_chunk[rel_off..rel_off + bw.slot_len];
            let dst_c = &mut counts_chunk[rel_off..rel_off + bw.slot_len];
            G::build_bundle_single_pass(
                bundle,
                range,
                is_contiguous,
                leaf_indices,
                leaf_grads,
                known_sorted,
                leaf_total,
                bw.slot_start,
                lut,
                active_flags,
                bundle_det_1buf,
                dst_b,
                dst_c,
            )
        }
    }
}

/// Safe (`#![forbid(unsafe_code)]`) L1d channel-tiled vector histogram scatter (`K_TILE = 4` or
/// `8`) into a contiguous stack tile for `nb <= 256` (`<= 32 KiB`), keeping every random bin
/// scatter 100% L1d-resident and `0`-ULP bit-identical to untiled ascending accumulation.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn scatter_vector_dense_packed_tile<G: GradSample, const K_TILE: usize>(
    col: &FeatureColumn,
    nb: usize,
    indices: &[u32],
    contiguous_start: Option<usize>,
    ordered_gh: &[G],
    k_outputs: usize,
    hist: &mut [HistBin],
    counts: &mut [u32],
) {
    let mut tile = [[HistBin::zero(); K_TILE]; 256];
    counts[..nb].fill(0);
    let len = indices.len();
    let mut k0 = 0usize;
    while k0 < k_outputs {
        let k_end = (k0 + K_TILE).min(k_outputs);
        let tile_len = k_end - k0;
        let is_first = k0 == 0;
        for row_tile in &mut tile[..nb] {
            *row_tile = [HistBin::zero(); K_TILE];
        }

        if tile_len == K_TILE {
            match col {
                FeatureColumn::DenseU8 { bins } => {
                    if let Some(start) = contiguous_start {
                        for (i, &raw_b) in bins[start..start + len].iter().enumerate() {
                            let b = usize::from(raw_b);
                            if is_first {
                                counts[b] += 1;
                            }
                            let gh_row =
                                &ordered_gh[i * k_outputs + k0..i * k_outputs + k0 + K_TILE];
                            let dst = &mut tile[b];
                            for j in 0..K_TILE {
                                gh_row[j].accumulate_into(&mut dst[j]);
                            }
                        }
                    } else {
                        for (i, &r_u32) in indices.iter().enumerate() {
                            let b = usize::from(bins[r_u32 as usize]);
                            if is_first {
                                counts[b] += 1;
                            }
                            let gh_row =
                                &ordered_gh[i * k_outputs + k0..i * k_outputs + k0 + K_TILE];
                            let dst = &mut tile[b];
                            for j in 0..K_TILE {
                                gh_row[j].accumulate_into(&mut dst[j]);
                            }
                        }
                    }
                }
                FeatureColumn::DenseU4 { packed_bins, .. } => {
                    if let Some(start) = contiguous_start {
                        for i in 0..len {
                            let r = start + i;
                            let byte = packed_bins[r >> 1];
                            let b = usize::from(if (r & 1) == 0 { byte & 0x0f } else { byte >> 4 });
                            if is_first {
                                counts[b] += 1;
                            }
                            let gh_row =
                                &ordered_gh[i * k_outputs + k0..i * k_outputs + k0 + K_TILE];
                            let dst = &mut tile[b];
                            for j in 0..K_TILE {
                                gh_row[j].accumulate_into(&mut dst[j]);
                            }
                        }
                    } else {
                        for (i, &r_u32) in indices.iter().enumerate() {
                            let r = r_u32 as usize;
                            let byte = packed_bins[r >> 1];
                            let b = usize::from(if (r & 1) == 0 { byte & 0x0f } else { byte >> 4 });
                            if is_first {
                                counts[b] += 1;
                            }
                            let gh_row =
                                &ordered_gh[i * k_outputs + k0..i * k_outputs + k0 + K_TILE];
                            let dst = &mut tile[b];
                            for j in 0..K_TILE {
                                gh_row[j].accumulate_into(&mut dst[j]);
                            }
                        }
                    }
                }
                FeatureColumn::DenseU16 { bins } => {
                    if let Some(start) = contiguous_start {
                        for (i, &raw_b) in bins[start..start + len].iter().enumerate() {
                            let b = usize::from(raw_b);
                            if is_first {
                                counts[b] += 1;
                            }
                            let gh_row =
                                &ordered_gh[i * k_outputs + k0..i * k_outputs + k0 + K_TILE];
                            let dst = &mut tile[b];
                            for j in 0..K_TILE {
                                gh_row[j].accumulate_into(&mut dst[j]);
                            }
                        }
                    } else {
                        for (i, &r_u32) in indices.iter().enumerate() {
                            let b = usize::from(bins[r_u32 as usize]);
                            if is_first {
                                counts[b] += 1;
                            }
                            let gh_row =
                                &ordered_gh[i * k_outputs + k0..i * k_outputs + k0 + K_TILE];
                            let dst = &mut tile[b];
                            for j in 0..K_TILE {
                                gh_row[j].accumulate_into(&mut dst[j]);
                            }
                        }
                    }
                }
                _ => unreachable!("scatter_vector_dense_packed_tile called on non-dense column"),
            }
        } else {
            match col {
                FeatureColumn::DenseU8 { bins } => {
                    if let Some(start) = contiguous_start {
                        for (i, &raw_b) in bins[start..start + len].iter().enumerate() {
                            let b = usize::from(raw_b);
                            if is_first {
                                counts[b] += 1;
                            }
                            let gh_row = &ordered_gh[i * k_outputs + k0..i * k_outputs + k_end];
                            let dst = &mut tile[b][..tile_len];
                            for j in 0..tile_len {
                                gh_row[j].accumulate_into(&mut dst[j]);
                            }
                        }
                    } else {
                        for (i, &r_u32) in indices.iter().enumerate() {
                            let b = usize::from(bins[r_u32 as usize]);
                            if is_first {
                                counts[b] += 1;
                            }
                            let gh_row = &ordered_gh[i * k_outputs + k0..i * k_outputs + k_end];
                            let dst = &mut tile[b][..tile_len];
                            for j in 0..tile_len {
                                gh_row[j].accumulate_into(&mut dst[j]);
                            }
                        }
                    }
                }
                FeatureColumn::DenseU4 { packed_bins, .. } => {
                    if let Some(start) = contiguous_start {
                        for i in 0..len {
                            let r = start + i;
                            let byte = packed_bins[r >> 1];
                            let b = usize::from(if (r & 1) == 0 { byte & 0x0f } else { byte >> 4 });
                            if is_first {
                                counts[b] += 1;
                            }
                            let gh_row = &ordered_gh[i * k_outputs + k0..i * k_outputs + k_end];
                            let dst = &mut tile[b][..tile_len];
                            for j in 0..tile_len {
                                gh_row[j].accumulate_into(&mut dst[j]);
                            }
                        }
                    } else {
                        for (i, &r_u32) in indices.iter().enumerate() {
                            let r = r_u32 as usize;
                            let byte = packed_bins[r >> 1];
                            let b = usize::from(if (r & 1) == 0 { byte & 0x0f } else { byte >> 4 });
                            if is_first {
                                counts[b] += 1;
                            }
                            let gh_row = &ordered_gh[i * k_outputs + k0..i * k_outputs + k_end];
                            let dst = &mut tile[b][..tile_len];
                            for j in 0..tile_len {
                                gh_row[j].accumulate_into(&mut dst[j]);
                            }
                        }
                    }
                }
                FeatureColumn::DenseU16 { bins } => {
                    if let Some(start) = contiguous_start {
                        for (i, &raw_b) in bins[start..start + len].iter().enumerate() {
                            let b = usize::from(raw_b);
                            if is_first {
                                counts[b] += 1;
                            }
                            let gh_row = &ordered_gh[i * k_outputs + k0..i * k_outputs + k_end];
                            let dst = &mut tile[b][..tile_len];
                            for j in 0..tile_len {
                                gh_row[j].accumulate_into(&mut dst[j]);
                            }
                        }
                    } else {
                        for (i, &r_u32) in indices.iter().enumerate() {
                            let b = usize::from(bins[r_u32 as usize]);
                            if is_first {
                                counts[b] += 1;
                            }
                            let gh_row = &ordered_gh[i * k_outputs + k0..i * k_outputs + k_end];
                            let dst = &mut tile[b][..tile_len];
                            for j in 0..tile_len {
                                gh_row[j].accumulate_into(&mut dst[j]);
                            }
                        }
                    }
                }
                _ => unreachable!("scatter_vector_dense_packed_tile called on non-dense column"),
            }
        }

        for (b, row_tile) in tile.iter().take(nb).enumerate() {
            hist[b * k_outputs + k0..b * k_outputs + k_end].copy_from_slice(&row_tile[..tile_len]);
        }
        k0 = k_end;
    }
}

/// Safe (`#![forbid(unsafe_code)]`) direct channel-tiled vector histogram scatter for dense
/// `DenseU16` columns with `nb > 256` (`0`-ULP identical to untiled ascending accumulation).
#[allow(clippy::too_many_arguments)]
fn scatter_vector_dense_u16_direct_tiled<G: GradSample>(
    bins: &[u16],
    nb: usize,
    indices: &[u32],
    contiguous_start: Option<usize>,
    ordered_gh: &[G],
    k_outputs: usize,
    k_tile: usize,
    hist: &mut [HistBin],
    counts: &mut [u32],
) {
    hist[..nb * k_outputs].fill(HistBin::zero());
    counts[..nb].fill(0);
    let len = indices.len();
    let mut k0 = 0usize;
    while k0 < k_outputs {
        let k_end = (k0 + k_tile).min(k_outputs);
        let tile_len = k_end - k0;
        let is_first = k0 == 0;
        if let Some(start) = contiguous_start {
            for (i, &raw_b) in bins[start..start + len].iter().enumerate() {
                let b = usize::from(raw_b);
                if is_first {
                    counts[b] += 1;
                }
                let gh_row = &ordered_gh[i * k_outputs + k0..i * k_outputs + k_end];
                let dst = &mut hist[b * k_outputs + k0..b * k_outputs + k_end];
                for j in 0..tile_len {
                    gh_row[j].accumulate_into(&mut dst[j]);
                }
            }
        } else {
            for (i, &r_u32) in indices.iter().enumerate() {
                let b = usize::from(bins[r_u32 as usize]);
                if is_first {
                    counts[b] += 1;
                }
                let gh_row = &ordered_gh[i * k_outputs + k0..i * k_outputs + k_end];
                let dst = &mut hist[b * k_outputs + k0..b * k_outputs + k_end];
                for j in 0..tile_len {
                    gh_row[j].accumulate_into(&mut dst[j]);
                }
            }
        }
        k0 = k_end;
    }
}

/// L1d-aware channel-tiled wrapper over [`build_vector_single_feature_direct`].
///
/// Whenever a dense column's vector histogram (`nb * k_outputs * 16` bytes) exceeds `75%` of
/// `eff_l1d` and `k_outputs > 8`, scatters in `K_tile = 8` (or `4` on smaller/SMT L1d) channel
/// tiles so every bin update stays L1d-resident with `0`-ULP bit identity.
#[allow(clippy::too_many_arguments)]
fn build_vector_single_feature_tiled<G: GradSample>(
    col: &FeatureColumn,
    meta: &FeatureColumnMeta,
    indices: &[u32],
    contiguous_start: Option<usize>,
    indices_sorted: bool,
    ordered_gh: &[G],
    k_outputs: usize,
    eff_l1d: usize,
    cell_sums: &[HistBin],
    hist: &mut [HistBin],
    counts: &mut [u32],
) {
    let nb = usize::from(meta.num_bins);
    if indices.is_empty() || meta.is_trivial {
        hist[..nb * k_outputs].fill(HistBin::zero());
        counts[..nb].fill(0);
        return;
    }
    let hist_bytes = nb
        .saturating_mul(k_outputs)
        .saturating_mul(core::mem::size_of::<HistBin>());
    let is_dense = matches!(
        col,
        FeatureColumn::DenseU4 { .. }
            | FeatureColumn::DenseU8 { .. }
            | FeatureColumn::DenseU16 { .. }
    );
    if is_dense && k_outputs > 8 && hist_bytes > eff_l1d.saturating_mul(3) / 4 {
        let use_k8 = eff_l1d >= 36_864;
        if nb <= 256 {
            if use_k8 {
                scatter_vector_dense_packed_tile::<G, 8>(
                    col,
                    nb,
                    indices,
                    contiguous_start,
                    ordered_gh,
                    k_outputs,
                    hist,
                    counts,
                );
            } else {
                scatter_vector_dense_packed_tile::<G, 4>(
                    col,
                    nb,
                    indices,
                    contiguous_start,
                    ordered_gh,
                    k_outputs,
                    hist,
                    counts,
                );
            }
            return;
        }
        if let FeatureColumn::DenseU16 { bins } = col {
            scatter_vector_dense_u16_direct_tiled(
                bins,
                nb,
                indices,
                contiguous_start,
                ordered_gh,
                k_outputs,
                if use_k8 { 8 } else { 4 },
                hist,
                counts,
            );
            return;
        }
    }
    build_vector_single_feature_direct(
        col,
        meta,
        indices,
        contiguous_start,
        indices_sorted,
        ordered_gh,
        k_outputs,
        cell_sums,
        hist,
        counts,
    );
}

/// L1d-aware channel-tiled wrapper over [`build_vector_exec_group`].
#[allow(clippy::too_many_arguments)]
fn build_vector_exec_group_tiled<G: GradSample>(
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
    eff_l1d: usize,
    cell_sums: &[HistBin],
    group_bins: &mut [HistBin],
    group_counts: &mut [u32],
) {
    match group {
        ExecutionGroup::Single { feature } => {
            let f = feature as usize;
            build_vector_single_feature_tiled(
                &dataset.columns()[f],
                &dataset.column_metas()[f],
                indices,
                contiguous_start,
                indices_sorted,
                ordered_gh,
                k_outputs,
                eff_l1d,
                cell_sums,
                group_bins,
                group_counts,
            );
        }
        ExecutionGroup::Bundle { .. } => {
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
                k_outputs,
                cell_sums,
                group_bins,
                group_counts,
            );
        }
    }
}

/// Exact ascending fallback summation over rows whose dense EFB bundle bin falls outside
/// `[lo_eb, hi_eb)` (i.e., rows that took the sub-feature's `most_freq_bin`).
#[allow(clippy::too_many_arguments)]
fn fallback_sum_dense_bundle_sub_mfb<G: GbdtGradExt>(
    column: &BundledColumn,
    range: NodeRange,
    is_contiguous: bool,
    leaf_indices: &[u32],
    leaf_grads: &[G],
    lo_eb: u16,
    hi_eb: u16,
) -> HistBin {
    let mut acc = HistBin::zero();
    match column {
        BundledColumn::DenseU8 { bins } => {
            if is_contiguous {
                for (&raw_eb, &gh) in bins[range.as_range()].iter().zip(leaf_grads.iter()) {
                    let eb = u16::from(raw_eb);
                    if eb < lo_eb || eb >= hi_eb {
                        gh.accumulate_into(&mut acc);
                    }
                }
            } else {
                for (&row_u32, &gh) in leaf_indices.iter().zip(leaf_grads.iter()) {
                    let eb = u16::from(bins[row_u32 as usize]);
                    if eb < lo_eb || eb >= hi_eb {
                        gh.accumulate_into(&mut acc);
                    }
                }
            }
        }
        BundledColumn::DenseU16 { bins } => {
            if is_contiguous {
                for (&eb, &gh) in bins[range.as_range()].iter().zip(leaf_grads.iter()) {
                    if eb < lo_eb || eb >= hi_eb {
                        gh.accumulate_into(&mut acc);
                    }
                }
            } else {
                for (&row_u32, &gh) in leaf_indices.iter().zip(leaf_grads.iter()) {
                    let eb = bins[row_u32 as usize];
                    if eb < lo_eb || eb >= hi_eb {
                        gh.accumulate_into(&mut acc);
                    }
                }
            }
        }
        BundledColumn::SparseU8 { .. } | BundledColumn::SparseU16 { .. } => {}
    }
    acc
}

/// Builds a deterministic multi-block histogram `(((0 + H_0) + H_1) + ...)` for one
/// [`ExecutionGroup`] using Wave 1B's multi-block sparse empty-leaf/empty-block skip and
/// stack touched-bin merge kernels (`0` heap allocations, `0`-ULP identical to per-block merge).
#[allow(clippy::too_many_arguments)]
fn build_exec_group_det_multi_block<G: GbdtGradExt>(
    group: ExecutionGroup,
    columns: &[arborsum_core::dataset::FeatureColumn],
    col_metas: &[arborsum_core::dataset::FeatureColumnMeta],
    bundles: &[arborsum_core::dataset::FeatureBundle],
    bundle_workspaces: &[BundleWorkspace],
    layout_feats: &[FeatureHistSlotMeta],
    base_off: usize,
    range: NodeRange,
    is_contiguous: bool,
    known_sorted: Option<bool>,
    leaf_indices: &[u32],
    grads_all: &[G],
    ordered_grads: &[G],
    block_totals: &[HistBin],
    b_row: usize,
    tmp_bins: &mut [HistBin],
    tmp_counts: &mut [u32],
    bins_chunk: &mut [HistBin],
    counts_chunk: &mut [u32],
) -> Result<()> {
    match group {
        ExecutionGroup::Single { feature } => {
            let f = feature as usize;
            let fm = layout_feats[f];
            let rel_off = fm.slot_offset - base_off;
            let nb = usize::from(fm.num_bins);
            let feat_bins = &mut bins_chunk[rel_off..rel_off + nb];
            let feat_counts = &mut counts_chunk[rel_off..rel_off + nb];
            G::build_column_det_multi_block(
                &columns[f],
                &col_metas[f],
                range,
                is_contiguous,
                known_sorted,
                leaf_indices,
                grads_all,
                ordered_grads,
                block_totals,
                b_row,
                &mut tmp_bins[..nb],
                &mut tmp_counts[..nb],
                feat_bins,
                feat_counts,
            )
        }
        ExecutionGroup::Bundle { bundle_id } => {
            let b_id = bundle_id as usize;
            let bundle = &bundles[b_id];
            let bw = &bundle_workspaces[b_id];
            let rel_off = bw.slot_start - base_off;
            let (lut, active_flags) = bw.active_lut_and_flags();
            let group_bins = &mut bins_chunk[rel_off..rel_off + bw.slot_len];
            let group_counts = &mut counts_chunk[rel_off..rel_off + bw.slot_len];
            let blk_bins = &mut tmp_bins[..bw.slot_len];
            let blk_counts = &mut tmp_counts[..bw.slot_len];
            G::build_bundle_det_multi_block(
                bundle,
                range,
                is_contiguous,
                known_sorted,
                leaf_indices,
                grads_all,
                ordered_grads,
                block_totals,
                b_row,
                bw.slot_start,
                lut,
                active_flags,
                blk_bins,
                blk_counts,
                group_bins,
                group_counts,
            )
        }
    }
}

/// Zero-allocation stable insertion sort of `order[..]` by descending `weights[unit_id]`,
/// preserving ascending `unit_id` order on ties.
#[inline]
fn sort_lpt_order_desc(order: &mut [u8], weights: &[usize]) {
    let n = order.len();
    for i in 1..n {
        let key = order[i];
        let key_w = weights[usize::from(key)];
        let mut j = i;
        while j > 0 {
            let prev = order[j - 1];
            let prev_w = weights[usize::from(prev)];
            if prev_w >= key_w {
                break;
            }
            order[j] = prev;
            j -= 1;
        }
        order[j] = key;
    }
}

/// Decomposes `active_exec_groups` into up to `target_units` strictly disjoint mutable histogram
/// work units aligned to ascending `slot_start` boundaries, storing them in `slots` and recording
/// each unit's estimated weight in `unit_weights[..num_units]` (`0` heap allocations,
/// `#![forbid(unsafe_code)]`).
#[allow(clippy::too_many_arguments)]
fn distribute_exec_group_hist_work_units_weighted<'a>(
    exec_group_spans: &[ExecGroupSpan],
    exec_group_profiles: &[ExecGroupCostProfile],
    active_exec_groups: &[u32],
    leaf_rows: usize,
    total_rows: usize,
    total_weight: usize,
    dst_bins: &'a mut [HistBin],
    dst_counts: &'a mut [u32],
    target_units: usize,
    slots: &mut [FeatureHistChunkSlot<'a>; MAX_HIST_WORK_UNITS],
    unit_weights: &mut [usize; MAX_HIST_WORK_UNITS],
) -> usize {
    let n_active = active_exec_groups.len();
    if n_active == 0 {
        return 0;
    }
    let eff_target = target_units.clamp(1, n_active.min(MAX_HIST_WORK_UNITS));

    let mut rest_bins = dst_bins;
    let mut rest_counts = dst_counts;
    let mut cur_bin_offset = 0usize;
    let mut g_pos = 0usize;
    let mut num_units = 0usize;
    let mut remaining_weight = total_weight;

    while g_pos < n_active {
        let remaining_slots = eff_target - num_units;
        let g_start = g_pos;
        let (g_end, unit_w) = if remaining_slots <= 1 {
            (n_active, remaining_weight.max(1))
        } else {
            let dynamic_target = remaining_weight.div_ceil(remaining_slots).max(1);
            let mut w = exec_group_profiles[active_exec_groups[g_pos] as usize]
                .estimate_weight(leaf_rows, total_rows);
            let mut end = g_pos + 1;
            while end < n_active && (n_active - end) >= remaining_slots {
                let next_w = exec_group_profiles[active_exec_groups[end] as usize]
                    .estimate_weight(leaf_rows, total_rows);
                if w.saturating_add(next_w) > dynamic_target {
                    break;
                }
                w = w.saturating_add(next_w);
                end += 1;
            }
            (end, w)
        };

        let first_g = active_exec_groups[g_start] as usize;
        let start_off = exec_group_spans[first_g].slot_start;
        let skip = start_off - cur_bin_offset;
        let (_, aligned_bins) = rest_bins.split_at_mut(skip);
        let (_, aligned_counts) = rest_counts.split_at_mut(skip);

        let last_span = exec_group_spans[active_exec_groups[g_end - 1] as usize];
        let end_off = last_span.slot_start + last_span.slot_len;
        let chunk_bins_len = end_off - start_off;
        let (hb, tb) = aligned_bins.split_at_mut(chunk_bins_len);
        let (hc, tc) = aligned_counts.split_at_mut(chunk_bins_len);

        *slots[num_units]
            .get_mut()
            .unwrap_or_else(|e| e.into_inner()) = Some(HistWorkUnit {
            start: g_start as u32,
            end: g_end as u32,
            base_off: start_off,
            bins: hb,
            counts: hc,
        });
        unit_weights[num_units] = unit_w;

        remaining_weight = remaining_weight.saturating_sub(unit_w);
        cur_bin_offset = end_off;
        rest_bins = tb;
        rest_counts = tc;
        g_pos = g_end;
        num_units += 1;
    }

    num_units
}

/// Decomposes `active_exec_groups` into up to `target_units` strictly disjoint mutable histogram
/// work units and writes the Longest-Processing-Time (LPT) descending execution permutation into
/// `order[..num_units]` (`0` heap allocations, `#![forbid(unsafe_code)]`).
#[allow(clippy::too_many_arguments)]
fn distribute_exec_group_hist_work_units_with_target<'a>(
    exec_group_spans: &[ExecGroupSpan],
    exec_group_profiles: &[ExecGroupCostProfile],
    active_exec_groups: &[u32],
    leaf_rows: usize,
    total_rows: usize,
    total_weight: usize,
    dst_bins: &'a mut [HistBin],
    dst_counts: &'a mut [u32],
    target_units: usize,
    slots: &mut [FeatureHistChunkSlot<'a>; MAX_HIST_WORK_UNITS],
    order: &mut [u8; MAX_HIST_WORK_UNITS],
) -> usize {
    let mut unit_weights = [0usize; MAX_HIST_WORK_UNITS];
    let num_units = distribute_exec_group_hist_work_units_weighted(
        exec_group_spans,
        exec_group_profiles,
        active_exec_groups,
        leaf_rows,
        total_rows,
        total_weight,
        dst_bins,
        dst_counts,
        target_units,
        slots,
        &mut unit_weights,
    );
    for (u, slot) in order.iter_mut().take(num_units).enumerate() {
        *slot = u as u8;
    }
    sort_lpt_order_desc(&mut order[..num_units], &unit_weights[..num_units]);
    num_units
}

/// Decomposes `active_exec_groups` into up to `MAX_HIST_WORK_UNITS` strictly disjoint mutable
/// histogram work units aligned to ascending `slot_start` boundaries, storing them in `slots` and
/// writing the Longest-Processing-Time (LPT) descending work-weight execution permutation into
/// `order[..num_units]` (`0` heap allocations, `#![forbid(unsafe_code)]`).
#[allow(clippy::too_many_arguments)]
fn distribute_exec_group_hist_work_units<'a>(
    exec_group_spans: &[ExecGroupSpan],
    exec_group_profiles: &[ExecGroupCostProfile],
    active_exec_groups: &[u32],
    leaf_rows: usize,
    total_rows: usize,
    total_weight: usize,
    dst_bins: &'a mut [HistBin],
    dst_counts: &'a mut [u32],
    active_threads: usize,
    slots: &mut [FeatureHistChunkSlot<'a>; MAX_HIST_WORK_UNITS],
    order: &mut [u8; MAX_HIST_WORK_UNITS],
) -> usize {
    let n_active = active_exec_groups.len();
    let max_units = n_active.min(MAX_HIST_WORK_UNITS);
    let target_units = if n_active <= MAX_HIST_WORK_UNITS && leaf_rows >= 8_192 {
        n_active
    } else {
        active_threads
            .saturating_mul(2)
            .clamp(active_threads.min(max_units), max_units)
    };
    distribute_exec_group_hist_work_units_with_target(
        exec_group_spans,
        exec_group_profiles,
        active_exec_groups,
        leaf_rows,
        total_rows,
        total_weight,
        dst_bins,
        dst_counts,
        target_units,
        slots,
        order,
    )
}

/// Decomposes `tree_features` (ascending `slot_offset` order) into fine-grained strictly disjoint
/// mutable feature-histogram work units (`<= 16` features or `<= 4,096` bins target, capped at
/// `MAX_HIST_WORK_UNITS`), sorting `order[..num_units]` in LPT descending bin-count order (`0`
/// heap allocations, `#![forbid(unsafe_code)]`).
#[allow(clippy::too_many_arguments)]
fn distribute_feature_hist_work_units<'a>(
    layout_feats: &[FeatureHistSlotMeta],
    tree_features: &[usize],
    total_active_bins: usize,
    dst_bins: &'a mut [HistBin],
    dst_counts: &'a mut [u32],
    active_threads: usize,
    slots: &mut [FeatureHistChunkSlot<'a>; MAX_HIST_WORK_UNITS],
    order: &mut [u8; MAX_HIST_WORK_UNITS],
) -> usize {
    let n_active = tree_features.len();
    let max_units = n_active.min(MAX_HIST_WORK_UNITS);
    let target_units = active_threads
        .saturating_mul(2)
        .max(n_active.div_ceil(16))
        .max(total_active_bins.div_ceil(4_096))
        .clamp(1, max_units);

    let mut unit_bins = [0usize; MAX_HIST_WORK_UNITS];
    let mut rest_bins = dst_bins;
    let mut rest_counts = dst_counts;
    let mut cur_bin_offset = 0usize;
    let mut f_pos = 0usize;
    let mut num_units = 0usize;
    let mut remaining_bins = total_active_bins.max(1);

    while f_pos < n_active {
        let remaining_slots = target_units - num_units;
        let f_start = f_pos;
        let (f_end, bins_w) = if remaining_slots <= 1 {
            (n_active, remaining_bins.max(1))
        } else {
            let dynamic_target = remaining_bins.div_ceil(remaining_slots).max(1);
            let mut b = usize::from(layout_feats[tree_features[f_pos]].num_bins);
            let mut end = f_pos + 1;
            while end < n_active {
                let next_b = usize::from(layout_feats[tree_features[end]].num_bins);
                if b.saturating_add(next_b) > dynamic_target {
                    break;
                }
                b = b.saturating_add(next_b);
                end += 1;
            }
            (end, b.max(1))
        };

        let first_feat = tree_features[f_start];
        let start_off = layout_feats[first_feat].slot_offset;
        let skip = start_off - cur_bin_offset;
        let (_, aligned_bins) = rest_bins.split_at_mut(skip);
        let (_, aligned_counts) = rest_counts.split_at_mut(skip);

        let last_meta = layout_feats[tree_features[f_end - 1]];
        let end_off = last_meta.slot_offset + last_meta.padded_bins;
        let chunk_bins_len = end_off - start_off;
        let (hb, tb) = aligned_bins.split_at_mut(chunk_bins_len);
        let (hc, tc) = aligned_counts.split_at_mut(chunk_bins_len);

        *slots[num_units]
            .get_mut()
            .unwrap_or_else(|e| e.into_inner()) = Some(HistWorkUnit {
            start: f_start as u32,
            end: f_end as u32,
            base_off: start_off,
            bins: hb,
            counts: hc,
        });
        unit_bins[num_units] = bins_w;
        order[num_units] = num_units as u8;

        remaining_bins = remaining_bins.saturating_sub(bins_w);
        cur_bin_offset = end_off;
        rest_bins = tb;
        rest_counts = tc;
        f_pos = f_end;
        num_units += 1;
    }

    sort_lpt_order_desc(&mut order[..num_units], &unit_bins[..num_units]);
    num_units
}

#[cold]
#[inline(never)]
fn take_parallel_error(slot: Mutex<Option<ArborError>>, context: &'static str) -> ArborError {
    slot.into_inner()
        .unwrap_or_else(|e| e.into_inner())
        .unwrap_or_else(|| ArborError::InvalidData {
            context,
            reason: "parallel worker reported an error".to_string(),
        })
}

// ============================================================================
// Pre-Flight GBDT Training Memory Estimator (#15a)
// ============================================================================

/// Structured pre-flight memory estimate (in bytes) for GBDT quantization and training.
///
/// Mirrors the exact allocation formulas of [`QuantizedDataset`], [`TrainingScratchArena`],
/// [`DataPartition`], [`GbdtWorkspace`], and [`arborsum_core::tree::TreeEnsemble`] across
/// `GradHessPrecision::{F32, F64}`, `GOSS`, `Mape`/`L1`/`Quantile` leaf renewal, multi-output
/// (`MulticlassSoftmax`/`MulticlassOva`), `BoostingType::Rf`, and `BoostingType::Dart`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrainingMemoryEstimate {
    /// Peak temporary reservoir buffer bytes during pass-1 streaming quantile estimation (`0` when
    /// estimating from a pre-quantized dataset).
    pub reservoir_pass1_bytes: usize,
    /// Resident quantized feature column and bin-mapper bytes.
    pub quantized_dataset_bytes: usize,
    /// Materialized `RowMajorMultiValBin` bytes (`0` when running column-wise only).
    pub row_major_bin_bytes: usize,
    /// Pre-allocated leaf histogram pool + per-thread histogram scratch bytes.
    pub histogram_pool_bytes: usize,
    /// Pre-allocated gradient, score, partitioner, GOSS/renewal/RF/DART, and build-node state bytes.
    pub workspace_state_bytes: usize,
    /// Upper-bound bytes of the compiled output [`arborsum_core::tree::TreeEnsemble`].
    pub ensemble_output_bytes: usize,
    /// Peak bytes required by `fit_quantized*` (excluding the already-resident quantized dataset).
    pub peak_fit_quantized_bytes: usize,
    /// Peak bytes required by end-to-end `fit_block*` (`quantize + fit`).
    pub peak_quantize_and_fit_bytes: usize,
}

#[inline]
fn checked_add_bytes(a: usize, b: usize, context: &'static str) -> Result<usize> {
    a.checked_add(b).ok_or_else(|| ArborError::InvalidData {
        context,
        reason: "memory byte estimate overflowed usize".to_string(),
    })
}

#[inline]
fn checked_mul_bytes(a: usize, b: usize, context: &'static str) -> Result<usize> {
    a.checked_mul(b).ok_or_else(|| ArborError::InvalidData {
        context,
        reason: "memory byte estimate overflowed usize".to_string(),
    })
}

#[allow(clippy::too_many_arguments)]
fn estimate_training_memory_core(
    context: &'static str,
    n_rows: usize,
    n_features: usize,
    config: &BoostingConfig,
    reservoir_pass1_bytes: usize,
    quantized_dataset_bytes: usize,
    b_feat: usize,
    b_slot: usize,
    n_exec_groups: usize,
    n_valid_features: usize,
    row_major_elem_bytes: usize,
) -> Result<TrainingMemoryEstimate> {
    config.validate()?;
    validate_supported_objective(config.objective.clone())?;
    if n_rows == 0 {
        return Err(ArborError::InvalidData {
            context,
            reason: "n_rows must be >= 1, got 0".to_string(),
        });
    }
    if n_features == 0 {
        return Err(ArborError::InvalidData {
            context,
            reason: "n_features must be >= 1, got 0".to_string(),
        });
    }
    if let Some(mc) = &config.monotone_constraints
        && mc.len() != n_features
    {
        return Err(ArborError::ShapeMismatch {
            context: "monotone_constraints",
            expected: n_features,
            actual: mc.len(),
        });
    }
    if let Some(ic) = &config.interaction_constraints {
        let _ = InteractionTracker::try_new(n_features, 1, ic)?;
    }

    let k: usize = match &config.objective {
        ObjectiveSpec::MulticlassSoftmax { num_classes }
        | ObjectiveSpec::MulticlassOva { num_classes } => *num_classes as usize,
        ObjectiveSpec::MultiRMSE { num_targets } => *num_targets,
        ObjectiveSpec::MultiQuantile { alphas } => alphas.len(),
        ObjectiveSpec::NormalNLL => 2,
        _ => 1,
    };
    let gh_bytes: usize = match config.grad_hess_precision {
        GradHessPrecision::F32 => core::mem::size_of::<GradHess>(),
        GradHessPrecision::F64 => core::mem::size_of::<GradHessF64>(),
    };
    let t = match config.parallelism.num_threads {
        Some(n) => n.min(arborsum_core::parallel::MAX_POOL_THREADS),
        None => CpuTopology::detect().resolve_num_threads(&config.parallelism)?,
    };

    let l_max = compute_max_tree_leaves(config, n_rows);
    let m_nodes = checked_mul_bytes(l_max, 2, context)?
        .saturating_sub(1)
        .max(1);
    let m_est = config.n_estimators as usize;

    let bin_elem_bytes = core::mem::size_of::<HistBin>() + core::mem::size_of::<u32>();
    let bytes_per_slot_raw = checked_mul_bytes(b_slot, bin_elem_bytes, context)?;
    let max_budget_slots = (HIST_POOL_BUDGET_BYTES / bytes_per_slot_raw.max(1)).max(64);
    let hist_slots = l_max.clamp(3, max_budget_slots);

    let min_active_groups = if n_exec_groups == 0 {
        0
    } else if config.colsample_bytree < 1.0 {
        1
    } else {
        n_exec_groups
    };
    let min_active_features = if n_valid_features == 0 {
        0
    } else if config.colsample_bytree < 1.0 {
        ((n_valid_features as f64 * config.colsample_bytree).round() as usize)
            .clamp(1, n_valid_features)
    } else {
        n_valid_features
    };
    let auto_row_wise_family = auto_row_wise_dataset_eligible(
        n_rows,
        bytes_per_slot_raw,
        min_active_groups,
        min_active_features,
    );
    let materialize_row_major = match config.parallelism.mode {
        ParallelMode::ForceColWise => false,
        ParallelMode::ForceRowWise => n_exec_groups > 0,
        ParallelMode::Auto => {
            if config.determinism.deterministic {
                t > 1 && auto_row_wise_family
            } else {
                let max_nondet_groups = (2 * t).max(ROW_WISE_MAX_AUTO_GROUPS);
                t > 1
                    && n_rows >= ROW_WISE_AUTO_MIN_ROWS
                    && bytes_per_slot_raw <= ROW_WISE_MAX_HIST_BYTES
                    && (bytes_per_slot_raw <= ROW_WISE_L1D_HIST_BYTES || min_active_groups < t)
                    && min_active_groups > 0
                    && min_active_groups <= max_nondet_groups
                    && min_active_features <= max_nondet_groups
            }
        }
    };

    let row_major_bin_bytes = if materialize_row_major {
        let cells = checked_mul_bytes(n_rows, n_exec_groups, context)?;
        let payload = checked_mul_bytes(cells, row_major_elem_bytes, context)?;
        let meta = checked_mul_bytes(16, n_exec_groups, context)?;
        checked_add_bytes(payload, meta, context)?
    } else {
        0
    };

    let base_hist_pool_bytes = HistogramPool::estimated_bytes(hist_slots, b_slot)?;
    let thread_row_major_bytes = if materialize_row_major {
        bytes_per_slot_raw
    } else {
        0
    };
    let needs_col_block_scratch = config.determinism.deterministic
        && matches!(config.parallelism.mode, ParallelMode::Auto)
        && auto_row_wise_family;
    let thread_det_bytes = if needs_col_block_scratch {
        checked_mul_bytes(bin_elem_bytes, b_feat, context)?
    } else {
        0
    };
    let per_thread_hist_bytes =
        checked_add_bytes(thread_row_major_bytes, thread_det_bytes, context)?;
    let histogram_pool_bytes = checked_add_bytes(
        base_hist_pool_bytes,
        checked_mul_bytes(t, per_thread_hist_bytes, context)?,
        context,
    )?;

    let arena_spec = ArenaSpec {
        num_rows: n_rows,
        hist_slots,
        bins_per_slot: b_slot,
        num_threads: t,
    };
    let arena_total_bytes = arena_spec.estimated_bytes_for_precision(config.grad_hess_precision)?;
    let arena_non_hist_bytes = arena_total_bytes.saturating_sub(base_hist_pool_bytes);

    let nk = checked_mul_bytes(n_rows, k, context)?;
    let grads_bytes = checked_mul_bytes(gh_bytes, nk, context)?;
    let scores_bytes = checked_mul_bytes(8, nk, context)?;
    let part_bytes = DataPartition::estimated_bytes(n_rows, t)?;
    let goss_bytes = if config.goss.is_some() {
        checked_mul_bytes(25, n_rows, context)?
    } else {
        0
    };
    let renewal_bytes = if matches!(
        config.objective,
        ObjectiveSpec::L1
            | ObjectiveSpec::Mape
            | ObjectiveSpec::Quantile { .. }
            | ObjectiveSpec::MultiQuantile { .. }
    ) {
        let cap = checked_add_bytes(
            n_rows,
            usize::from(config.regularization.reg_alpha > 0.0),
            context,
        )?;
        checked_mul_bytes(16, cap, context)?
    } else {
        0
    };
    let mode_extra_bytes = match config.boosting {
        BoostingType::Gbdt => 0,
        BoostingType::Rf => checked_mul_bytes(16, nk, context)?,
        BoostingType::Dart(_) => {
            let init_and_fit = checked_mul_bytes(16, nk, context)?;
            let total_trees = checked_mul_bytes(m_est, k, context)?;
            let per_tree_quant = checked_add_bytes(
                checked_mul_bytes(m_nodes, core::mem::size_of::<QuantTreeNode>(), context)?,
                core::mem::size_of::<DartTreeSpan>(),
                context,
            )?;
            let hist_trees = checked_mul_bytes(total_trees, per_tree_quant, context)?;
            let iter_flags = checked_mul_bytes(17, m_est, context)?;
            checked_add_bytes(
                checked_add_bytes(init_and_fit, hist_trees, context)?,
                iter_flags,
                context,
            )?
        }
    };
    let build_nodes_bytes = checked_mul_bytes(
        m_nodes,
        core::mem::size_of::<BuildNode>() + core::mem::size_of::<QuantTreeNode>() + 12,
        context,
    )?;
    let block_totals_len = t.max(n_rows.div_ceil(config.determinism.deterministic_row_block_size));
    let block_totals_bytes = checked_mul_bytes(16, block_totals_len, context)?;
    let aux_bytes = checked_add_bytes(
        checked_mul_bytes(24, hist_slots, context)?,
        checked_mul_bytes(48, n_features, context)?,
        context,
    )?;

    let mut workspace_state_bytes = arena_non_hist_bytes;
    for part in [
        grads_bytes,
        scores_bytes,
        part_bytes,
        goss_bytes,
        renewal_bytes,
        mode_extra_bytes,
        build_nodes_bytes,
        block_totals_bytes,
        aux_bytes,
    ] {
        workspace_state_bytes = checked_add_bytes(workspace_state_bytes, part, context)?;
    }

    let total_trees = checked_mul_bytes(m_est, k, context)?;
    let node_pair_bytes = core::mem::size_of::<TreeNode>() + core::mem::size_of::<TreeNodeStat>();
    let per_tree_out = checked_mul_bytes(m_nodes, node_pair_bytes, context)?;
    let ensemble_output_bytes = checked_mul_bytes(total_trees, per_tree_out, context)?;

    let peak_fit_quantized_bytes = checked_add_bytes(
        checked_add_bytes(row_major_bin_bytes, histogram_pool_bytes, context)?,
        checked_add_bytes(workspace_state_bytes, ensemble_output_bytes, context)?,
        context,
    )?;
    let phase1_peak = checked_add_bytes(reservoir_pass1_bytes, quantized_dataset_bytes, context)?;
    let phase2_peak =
        checked_add_bytes(quantized_dataset_bytes, peak_fit_quantized_bytes, context)?;
    let peak_quantize_and_fit_bytes = phase1_peak.max(phase2_peak);

    Ok(TrainingMemoryEstimate {
        reservoir_pass1_bytes,
        quantized_dataset_bytes,
        row_major_bin_bytes,
        histogram_pool_bytes,
        workspace_state_bytes,
        ensemble_output_bytes,
        peak_fit_quantized_bytes,
        peak_quantize_and_fit_bytes,
    })
}

/// Estimates structured pre-flight memory requirements (in bytes) for quantizing and fitting a
/// GBDT model on `(n_rows, n_features)` with `config`.
///
/// # Errors
///
/// Returns [`ArborError::InvalidData`], [`ArborError::InvalidConfig`], or
/// [`ArborError::ShapeMismatch`] if `n_rows == 0`, `n_features == 0`, `config` is invalid, or
/// byte arithmetic overflows `usize`.
pub fn estimate_training_memory(
    n_rows: usize,
    n_features: usize,
    config: &BoostingConfig,
) -> Result<TrainingMemoryEstimate> {
    const CTX: &str = "estimate_training_memory";
    config.validate()?;
    validate_supported_objective(config.objective.clone())?;
    if n_rows == 0 {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: "n_rows must be >= 1, got 0".to_string(),
        });
    }
    if n_features == 0 {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: "n_features must be >= 1, got 0".to_string(),
        });
    }
    let (reservoir_pass1_bytes, quantized_dataset_bytes) =
        QuantizedDataset::estimate_quantization_bytes(n_rows, n_features, &config.binning)?;
    let b_feat = (usize::from(config.binning.max_bin) + 1).div_ceil(16) * 16;
    let b_slot = checked_mul_bytes(n_features, b_feat, CTX)?.max(16);
    let row_major_elem_bytes = if config.binning.max_bin <= 256 { 1 } else { 2 };

    estimate_training_memory_core(
        CTX,
        n_rows,
        n_features,
        config,
        reservoir_pass1_bytes,
        quantized_dataset_bytes,
        b_feat,
        b_slot,
        n_features,
        n_features,
        row_major_elem_bytes,
    )
}

/// Estimates total peak bytes required to quantize and fit a GBDT model on `(n_rows, n_features)`
/// with `config` (convenience wrapper returning `estimate_training_memory(...)?.peak_quantize_and_fit_bytes`).
///
/// # Errors
///
/// Propagates validation or overflow errors from [`estimate_training_memory`].
pub fn estimate_training_bytes(
    n_rows: usize,
    n_features: usize,
    config: &BoostingConfig,
) -> Result<usize> {
    Ok(estimate_training_memory(n_rows, n_features, config)?.peak_quantize_and_fit_bytes)
}

/// Estimates structured pre-flight memory requirements (in bytes) for fitting a GBDT model on an
/// already-quantized [`QuantizedDataset`] using its exact bin layout and execution groups.
///
/// # Errors
///
/// Returns [`ArborError::InvalidData`], [`ArborError::InvalidConfig`], or
/// [`ArborError::ShapeMismatch`] if `config` is invalid, the dataset is empty, or byte arithmetic
/// overflows `usize`.
pub fn estimate_quantized_training_memory(
    dataset: &QuantizedDataset,
    config: &BoostingConfig,
) -> Result<TrainingMemoryEstimate> {
    const CTX: &str = "estimate_quantized_training_memory";
    config.validate()?;
    validate_supported_objective(config.objective.clone())?;
    let n_rows = dataset.n_rows();
    let n_features = dataset.n_features();
    let layout = dataset.build_leaf_hist_layout()?;
    let b_slot = layout.total_padded_bins().max(16);
    let col_metas = dataset.column_metas();
    let bundles = dataset.bundles();
    let execution_groups = dataset.execution_groups();
    let n_exec_groups = execution_groups.len();
    let mut b_feat = 16usize;
    let mut max_group_bins = 0u16;
    for &group in execution_groups {
        match group {
            ExecutionGroup::Single { feature } => {
                let f = feature as usize;
                let fm = layout.feature_meta(f)?;
                b_feat = b_feat.max(fm.padded_bins);
                max_group_bins = max_group_bins.max(col_metas[f].num_bins);
            }
            ExecutionGroup::Bundle { bundle_id } => {
                let bundle = &bundles[bundle_id as usize];
                let mut group_slot_start = usize::MAX;
                let mut group_slot_end = 0usize;
                for sub in bundle.sub_features() {
                    let fm = layout.feature_meta(sub.feature as usize)?;
                    group_slot_start = group_slot_start.min(fm.slot_offset);
                    group_slot_end =
                        group_slot_end.max(checked_add_bytes(fm.slot_offset, fm.padded_bins, CTX)?);
                }
                let group_slot_len = group_slot_end.saturating_sub(group_slot_start);
                b_feat = b_feat.max(group_slot_len);
                max_group_bins = max_group_bins.max(bundle.total_bins());
            }
        }
    }
    let row_major_elem_bytes = if max_group_bins > 256 { 2 } else { 1 };

    let n_valid_features = col_metas.iter().filter(|m| !m.is_trivial).count();
    estimate_training_memory_core(
        CTX,
        n_rows,
        n_features,
        config,
        0,
        dataset.memory_bytes(),
        b_feat,
        b_slot,
        n_exec_groups,
        n_valid_features,
        row_major_elem_bytes,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics;
    use crate::model::{FitOptions, GbdtBooster};
    use crate::split::evaluate_numerical_feature_split_with_bounds;
    use arborsum_core::config::{
        BinningConfig, DeterminismConfig, ObjectiveSpec, ParallelismConfig, RegularizationConfig,
        TreeGrowthConfig,
    };
    use arborsum_core::dataset::RowMajorView;
    use arborsum_core::kernels::sigmoid_f64;
    use arborsum_core::synthetic::{SyntheticDataset, SyntheticSpec, WorkloadKind, WorkloadScale};

    // M3-T22: Analytic 1-tree step-function exact recovery (L2 & BinaryLogLoss).
    #[test]
    fn m3_t22_analytic_one_tree_step_function_exact_recovery() {
        // 4-quadrant step function on (x0, x1):
        // Q0 (x0 <= 0, x1 <= 0) => y = -3.0
        // Q1 (x0 <= 0, x1 >  0) => y = -1.0
        // Q2 (x0 >  0, x1 <= 0) => y = +2.0
        // Q3 (x0 >  0, x1 >  0) => y = +5.0
        let mut features = Vec::new();
        let mut l2_targets = Vec::new();
        let mut bin_targets = Vec::new();
        for &(x0, x1, y_l2, n_pos, n_total) in &[
            (-2.0_f32, -2.0_f32, -3.0_f32, 1usize, 10usize),
            (-2.0_f32, 2.0_f32, -1.0_f32, 3usize, 10usize),
            (2.0_f32, -2.0_f32, 2.0_f32, 7usize, 10usize),
            (2.0_f32, 2.0_f32, 5.0_f32, 9usize, 10usize),
        ] {
            for k in 0..n_total {
                features.push(x0);
                features.push(x1);
                l2_targets.push(y_l2);
                bin_targets.push(if k < n_pos { 1.0_f32 } else { 0.0_f32 });
            }
        }
        let n_rows = l2_targets.len();
        let view = RowMajorView::try_new(&features, n_rows, 2).unwrap();

        // L2 exact 1-tree recovery with lr=1.0, reg_lambda=0.0, num_leaves=4.
        let mut cfg_l2 = BoostingConfig {
            objective: ObjectiveSpec::L2,
            n_estimators: 1,
            learning_rate: 1.0,
            ..BoostingConfig::default()
        };
        cfg_l2.growth = TreeGrowthConfig {
            policy: TreeGrowthPolicy::LeafWise {
                num_leaves: 4,
                max_depth: None,
            },
            min_child_samples: 1,
            min_child_weight: 0.0,
            min_split_gain: 0.0,
        };
        cfg_l2.regularization = RegularizationConfig {
            reg_lambda: 0.0,
            reg_alpha: 0.0,
            ..RegularizationConfig::default()
        };
        cfg_l2.binning = BinningConfig {
            min_data_in_bin: 1,
            ..BinningConfig::default()
        };

        let model_l2 = GbdtBooster::new(cfg_l2)
            .unwrap()
            .fit_row_major_f32(view, &l2_targets)
            .unwrap();
        assert_eq!(model_l2.ensemble().flat_trees().unwrap()[0].num_leaves(), 4);
        let preds_l2 = model_l2.predict_row_major_f32(view).unwrap();
        for (pred, &y) in preds_l2.iter().zip(&l2_targets) {
            assert!(
                (*pred - f64::from(y)).abs() < 1e-6,
                "expected {y}, got {pred}"
            );
        }

        // BinaryLogLoss analytic 1-tree Newton step recovery:
        // Overall positive rate = (1+3+7+9)/40 = 0.5 => init_score = 0.0, p0 = 0.5, h0 = 0.25.
        // For quadrant with rate r: G = sum(0.5 - y) = 10*(0.5 - r), H = 10*0.25 = 2.5,
        // w = -G / H = (r - 0.5) / 0.25 = 4*(r - 0.5).
        let mut cfg_bin = BoostingConfig {
            objective: ObjectiveSpec::BinaryLogLoss,
            n_estimators: 1,
            learning_rate: 1.0,
            ..BoostingConfig::default()
        };
        cfg_bin.growth = TreeGrowthConfig {
            policy: TreeGrowthPolicy::LeafWise {
                num_leaves: 4,
                max_depth: None,
            },
            min_child_samples: 1,
            min_child_weight: 0.0,
            min_split_gain: 0.0,
        };
        cfg_bin.regularization = RegularizationConfig::default();
        cfg_bin.binning = BinningConfig {
            min_data_in_bin: 1,
            ..BinningConfig::default()
        };

        let model_bin = GbdtBooster::new(cfg_bin)
            .unwrap()
            .fit_row_major_f32(view, &bin_targets)
            .unwrap();
        assert_eq!(
            model_bin.ensemble().flat_trees().unwrap()[0].num_leaves(),
            4
        );
        for &(x0, x1, r) in &[
            (-2.0_f32, -2.0_f32, 0.1_f64),
            (-2.0_f32, 2.0_f32, 0.3_f64),
            (2.0_f32, -2.0_f32, 0.7_f64),
            (2.0_f32, 2.0_f32, 0.9_f64),
        ] {
            let expected_raw = 4.0 * (r - 0.5);
            let got_raw = model_bin.predict_row_raw_f32(&[x0, x1]).unwrap();
            assert!(
                (got_raw - expected_raw).abs() < 1e-6,
                "expected raw {expected_raw}, got {got_raw}"
            );
            let got_prob = model_bin.predict_row_f32(&[x0, x1]).unwrap();
            assert!((got_prob - sigmoid_f64(expected_raw)).abs() < 1e-6);
        }
    }

    // M3-T23: Multi-tree monotone training loss convergence on DenseRegression & DenseBinary.
    #[test]
    fn m3_t23_multi_tree_monotone_training_loss_convergence() {
        // DenseRegression (L2)
        let reg_ds = SyntheticDataset::generate(&SyntheticSpec::for_workload(
            WorkloadKind::DenseRegression,
            WorkloadScale::Smoke,
            42,
        ))
        .unwrap();
        let reg_view =
            RowMajorView::try_new(&reg_ds.features, reg_ds.n_rows, reg_ds.n_cols).unwrap();

        let mut cfg_l2 = BoostingConfig {
            objective: ObjectiveSpec::L2,
            n_estimators: 50,
            learning_rate: 0.1,
            ..BoostingConfig::default()
        };
        cfg_l2.regularization.reg_lambda = 1.0;
        cfg_l2.parallelism.num_threads = Some(2);
        let model_l2 = GbdtBooster::new(cfg_l2)
            .unwrap()
            .fit_row_major_f32(reg_view, &reg_ds.targets)
            .unwrap();

        let hist_l2 = model_l2.training_metrics();
        assert_eq!(hist_l2.len(), 50);
        for w in hist_l2.windows(2) {
            assert!(
                w[1].loss < w[0].loss,
                "L2 training loss must decrease strictly monotonically: iter {} ({}) -> iter {} ({})",
                w[0].iteration,
                w[0].loss,
                w[1].iteration,
                w[1].loss
            );
        }
        let preds_l2 = model_l2.predict_row_major_f32(reg_view).unwrap();
        let r2 = metrics::r2_score(&preds_l2, &reg_ds.targets, None).unwrap();
        assert!(r2 > 0.80, "expected DenseRegression R^2 > 0.80, got {r2}");

        // DenseBinary (BinaryLogLoss)
        let bin_ds = SyntheticDataset::generate(&SyntheticSpec::for_workload(
            WorkloadKind::DenseBinary,
            WorkloadScale::Smoke,
            42,
        ))
        .unwrap();
        let bin_view =
            RowMajorView::try_new(&bin_ds.features, bin_ds.n_rows, bin_ds.n_cols).unwrap();

        let mut cfg_bin = BoostingConfig {
            objective: ObjectiveSpec::BinaryLogLoss,
            n_estimators: 50,
            learning_rate: 0.1,
            ..BoostingConfig::default()
        };
        cfg_bin.regularization.reg_lambda = 1.0;
        cfg_bin.parallelism.num_threads = Some(2);
        let model_bin = GbdtBooster::new(cfg_bin)
            .unwrap()
            .fit_row_major_f32(bin_view, &bin_ds.targets)
            .unwrap();

        let hist_bin = model_bin.training_metrics();
        assert_eq!(hist_bin.len(), 50);
        for w in hist_bin.windows(2) {
            assert!(
                w[1].loss < w[0].loss,
                "BinaryLogLoss must decrease strictly monotonically: iter {} ({}) -> iter {} ({})",
                w[0].iteration,
                w[0].loss,
                w[1].iteration,
                w[1].loss
            );
        }
        let raw_bin = model_bin.predict_raw_row_major_f32(bin_view).unwrap();
        let final_ll = metrics::binary_logloss_from_raw(&raw_bin, &bin_ds.targets, None).unwrap();
        assert!(
            final_ll < 0.45,
            "expected DenseBinary logloss < 0.45, got {final_ll}"
        );
    }

    // M3-T24: LeafWise vs DepthWise structural invariants.
    #[test]
    fn m3_t24_leaf_wise_vs_depth_wise_structural_invariants() {
        let ds = SyntheticDataset::generate(&SyntheticSpec::for_workload(
            WorkloadKind::DenseRegression,
            WorkloadScale::Smoke,
            7,
        ))
        .unwrap();
        let view = RowMajorView::try_new(&ds.features, ds.n_rows, ds.n_cols).unwrap();

        // LeafWise { num_leaves: 15, max_depth: Some(5) }
        let mut cfg_lw = BoostingConfig {
            objective: ObjectiveSpec::L2,
            n_estimators: 5,
            learning_rate: 0.1,
            ..BoostingConfig::default()
        };
        cfg_lw.growth = TreeGrowthConfig {
            policy: TreeGrowthPolicy::LeafWise {
                num_leaves: 15,
                max_depth: Some(5),
            },
            min_child_samples: 5,
            min_child_weight: 1e-3,
            min_split_gain: 0.0,
        };
        cfg_lw.parallelism.num_threads = Some(2);
        let model_lw = GbdtBooster::new(cfg_lw)
            .unwrap()
            .fit_row_major_f32(view, &ds.targets)
            .unwrap();
        for tree in model_lw.ensemble().flat_trees().unwrap() {
            assert!(tree.num_leaves() <= 15);
            assert!(tree.max_depth() <= 5);
            assert_eq!(tree.num_leaves(), 15);
        }

        // Verify LeafWise expands strictly highest-gain leaf first on an asymmetric 3-region problem:
        // Left half splits cleanly with huge gain, right half splits with tiny gain -> LeafWise with
        // num_leaves=3 MUST expand the high-gain left child rather than the low-gain right child!
        let mut asym_x = Vec::new();
        let mut asym_y = Vec::new();
        for i in 0..40usize {
            let x0 = i as f32;
            let y = if i < 10 {
                -100.0_f32
            } else if i < 20 {
                100.0_f32
            } else if i < 30 {
                0.0_f32
            } else {
                0.5_f32
            };
            asym_x.push(x0);
            asym_y.push(y);
        }
        let asym_view = RowMajorView::try_new(&asym_x, 40, 1).unwrap();
        let mut cfg_asym = BoostingConfig {
            objective: ObjectiveSpec::L2,
            n_estimators: 1,
            learning_rate: 1.0,
            ..BoostingConfig::default()
        };
        cfg_asym.growth = TreeGrowthConfig {
            policy: TreeGrowthPolicy::LeafWise {
                num_leaves: 3,
                max_depth: None,
            },
            min_child_samples: 5,
            min_child_weight: 0.0,
            min_split_gain: 0.0,
        };
        let asym_model = GbdtBooster::new(cfg_asym)
            .unwrap()
            .fit_row_major_f32(asym_view, &asym_y)
            .unwrap();
        let t0 = &asym_model.ensemble().flat_trees().unwrap()[0];
        assert_eq!(t0.num_leaves(), 3);
        let root = t0.nodes()[0];
        let lc = t0.nodes()[root.left_child as usize];
        let rc = t0.nodes()[root.right_child() as usize];
        // Root splits at x0 ~ 9.5 separating {-100} from {+100, 0, 0.5}; right child has huge gain
        // (+100 vs ~0.25) so right child MUST be expanded while left child remains a pure leaf!
        assert!(lc.is_leaf() && !rc.is_leaf());

        // DepthWise { max_depth: 4, max_leaves: Some(11) } on DenseRegression.
        let mut cfg_dw = BoostingConfig {
            objective: ObjectiveSpec::L2,
            n_estimators: 5,
            learning_rate: 0.1,
            ..BoostingConfig::default()
        };
        cfg_dw.growth = TreeGrowthConfig {
            policy: TreeGrowthPolicy::DepthWise {
                max_depth: 4,
                max_leaves: Some(11),
            },
            min_child_samples: 5,
            min_child_weight: 1e-3,
            min_split_gain: 0.0,
        };
        cfg_dw.parallelism.num_threads = Some(2);
        let model_dw = GbdtBooster::new(cfg_dw.clone())
            .unwrap()
            .fit_row_major_f32(view, &ds.targets)
            .unwrap();
        for tree in model_dw.ensemble().flat_trees().unwrap() {
            assert_eq!(tree.num_leaves(), 11);
            assert!(tree.max_depth() <= 4);
        }

        // Strict level-by-level ascending node order check on a uniform 512-row 1D ramp where
        // every depth 0..=3 node is guaranteed splittable: DepthWise { max_depth: 4, max_leaves: Some(11) }
        // MUST split BFS nodes 0..10 (depth 0: 0; depth 1: 1,2; depth 2: 3,4,5,6; depth 3: 7,8,9)
        // in exact level-by-level order and leave nodes 10..21 as terminal leaves.
        let ramp_x: Vec<f32> = (0..512).map(|i| i as f32).collect();
        let ramp_y: Vec<f32> = (0..512).map(|i| (i as f32) * 0.5).collect();
        let ramp_view = RowMajorView::try_new(&ramp_x, 512, 1).unwrap();
        let mut cfg_ramp = cfg_dw;
        cfg_ramp.n_estimators = 1;
        cfg_ramp.growth.min_child_samples = 1;
        let model_ramp = GbdtBooster::new(cfg_ramp)
            .unwrap()
            .fit_row_major_f32(ramp_view, &ramp_y)
            .unwrap();
        let ramp_tree = &model_ramp.ensemble().flat_trees().unwrap()[0];
        assert_eq!(ramp_tree.num_leaves(), 11);
        assert_eq!(ramp_tree.max_depth(), 4);
        let nodes = ramp_tree.nodes();
        for (idx, node) in nodes.iter().enumerate().take(10) {
            assert!(
                !node.is_leaf(),
                "DepthWise with 11 leaves must split BFS node {idx} before leaving depth-3 gaps"
            );
        }
        for (idx, node) in nodes.iter().enumerate().skip(10) {
            assert!(
                node.is_leaf(),
                "DepthWise with 11 leaves must stop at node 10, found internal node {idx}"
            );
        }
    }

    // M3-T25: Deep-tree (32 levels) & extreme-weight (1e12 vs 1.0) subtraction parity vs
    // forced-no-subtraction full-recompute reference (within 1e-11, zero NaNs / panics).
    #[test]
    fn m3_t25_deep_tree_and_extreme_weight_subtraction_parity() {
        let mut rng = Xoshiro256PlusPlus::from_seed(2026);
        let n_rows = 256usize;
        let n_cols = 4usize;
        let mut features = vec![0.0_f32; n_rows * n_cols];
        let mut targets = vec![0.0_f32; n_rows];
        let mut weights = vec![1.0_f32; n_rows];

        for r in 0..n_rows {
            let x0 = r as f32;
            let x1 = rng.next_f32() * 10.0 - 5.0;
            let x2 = (r % 17) as f32;
            let x3 = rng.next_f32();
            features[r * n_cols] = x0;
            features[r * n_cols + 1] = x1;
            features[r * n_cols + 2] = x2;
            features[r * n_cols + 3] = x3;

            // Steep geometric decay across the first 28 rows forces a deep lopsided caterpillar
            // chain (> 20 levels) that repeatedly crosses `sub_depth >= 8` resets while also
            // exercising `1e12` vs `1.0` cancellation guards!
            if r < 28 {
                targets[r] = 1.45_f64.powi((28 - r) as i32) as f32;
            } else {
                targets[r] = 0.5 * (r as f32) / (n_rows as f32) + 0.05 * x1;
            }
            // Inject extreme 1e12 outlier weights on 4 rows in the remaining body so subtraction
            // against normal weight-1.0 rows triggers the 2^20 cancellation guard (`NeedsRecompute`).
            if r == 40 || r == 41 || r == 80 || r == 81 {
                weights[r] = 1.0e12_f32;
                targets[r] = if r % 2 == 0 { 10.0_f32 } else { -10.0_f32 };
            }
        }

        let mut cfg = BoostingConfig {
            objective: ObjectiveSpec::L2,
            n_estimators: 3,
            learning_rate: 0.3,
            ..BoostingConfig::default()
        };
        cfg.growth = TreeGrowthConfig {
            policy: TreeGrowthPolicy::LeafWise {
                num_leaves: 64,
                max_depth: Some(32),
            },
            min_child_samples: 1,
            min_child_weight: 0.0,
            min_split_gain: 0.0,
        };
        cfg.regularization.reg_lambda = 1e-6;
        cfg.binning = BinningConfig {
            max_bin: 255,
            min_data_in_bin: 1,
            ..BinningConfig::default()
        };
        cfg.determinism = DeterminismConfig {
            seed: 99,
            deterministic: true,
            deterministic_row_block_size: 64,
        };
        cfg.parallelism.num_threads = Some(2);

        let pool = ThreadPool::new(2).unwrap();
        let kinds = vec![FeatureKind::Numerical; n_cols];
        let view = RowMajorView::try_new(&features, n_rows, n_cols).unwrap();
        let (dataset, mappers) = QuantizedDataset::from_row_major_f32(
            view,
            &kinds,
            &cfg.binning,
            &cfg.determinism,
            &pool,
        )
        .unwrap();
        let train_targets = TrainingTargets::new(&targets).with_weights(&weights);

        // Run 1: Production guarded subtraction (`sub_depth < 32` + `NeedsRecompute` fallback).
        let mut ws_sub = GbdtWorkspace::try_new(&cfg, &dataset, &mappers, &pool).unwrap();
        let mut buf_sub = ws_sub.allocate_tree_buffer();
        let base_sub = ws_sub
            .init_scores_from_targets(&train_targets, None, &pool)
            .unwrap();
        let mut max_observed_depth = 0u32;
        let mut trees_sub = Vec::new();
        for iter in 0..cfg.n_estimators as usize {
            let tree = ws_sub
                .build_next_tree(
                    iter,
                    0,
                    &dataset,
                    &mappers,
                    &train_targets,
                    &pool,
                    &mut buf_sub,
                )
                .unwrap();
            max_observed_depth = max_observed_depth.max(tree.max_depth());
            trees_sub.push(tree);
        }
        assert!(
            max_observed_depth >= 10,
            "expected deep tree (>= 10 levels) to exercise sub_depth >= 8 reset, got depth {max_observed_depth}"
        );

        // Run 2: Forced-no-subtraction exact full-recompute oracle (`max_sub_depth = 0`).
        let mut ws_ref = GbdtWorkspace::try_new(&cfg, &dataset, &mappers, &pool).unwrap();
        ws_ref.set_max_sub_depth(0);
        let mut buf_ref = ws_ref.allocate_tree_buffer();
        let base_ref = ws_ref
            .init_scores_from_targets(&train_targets, None, &pool)
            .unwrap();
        assert_eq!(base_sub.to_bits(), base_ref.to_bits());
        let mut trees_ref = Vec::new();
        for iter in 0..cfg.n_estimators as usize {
            let tree = ws_ref
                .build_next_tree(
                    iter,
                    0,
                    &dataset,
                    &mappers,
                    &train_targets,
                    &pool,
                    &mut buf_ref,
                )
                .unwrap();
            trees_ref.push(tree);
        }

        let ens_sub = arborsum_core::tree::TreeEnsemble::try_new(
            n_cols,
            vec![base_sub],
            arborsum_core::tree::PostTransform::Identity,
            trees_sub,
        )
        .unwrap();
        let ens_ref = arborsum_core::tree::TreeEnsemble::try_new(
            n_cols,
            vec![base_ref],
            arborsum_core::tree::PostTransform::Identity,
            trees_ref,
        )
        .unwrap();

        let mut pred_sub = vec![0.0_f64; n_rows];
        let mut pred_ref = vec![0.0_f64; n_rows];
        ens_sub
            .predict_row_major_f32_into(view, false, &mut pred_sub, &pool)
            .unwrap();
        ens_ref
            .predict_row_major_f32_into(view, false, &mut pred_ref, &pool)
            .unwrap();

        for (r, (&a, &b)) in pred_sub.iter().zip(&pred_ref).enumerate() {
            assert!(
                a.is_finite() && b.is_finite(),
                "non-finite prediction at row {r}"
            );
            let diff = (a - b).abs();
            assert!(
                diff <= 1e-11,
                "row {r} subtraction drift {diff:.3e} exceeds 1e-11 (sub={a}, ref={b})"
            );
        }
    }

    // M3-T26: Degenerate dataset handling (all-NaN, all-constant, constant target, small n_rows).
    #[test]
    fn m3_t26_degenerate_datasets_emit_constant_stumps() {
        let mut cfg_l2 = BoostingConfig {
            objective: ObjectiveSpec::L2,
            n_estimators: 3,
            learning_rate: 0.1,
            ..BoostingConfig::default()
        };
        cfg_l2.growth.min_child_samples = 5;
        cfg_l2.parallelism.num_threads = Some(1);

        let mut cfg_bin = BoostingConfig {
            objective: ObjectiveSpec::BinaryLogLoss,
            n_estimators: 3,
            learning_rate: 0.1,
            ..BoostingConfig::default()
        };
        cfg_bin.growth.min_child_samples = 5;
        cfg_bin.parallelism.num_threads = Some(1);

        // 1. All-NaN features
        let nan_feats = vec![f32::NAN; 20 * 3];
        let nan_view = RowMajorView::try_new(&nan_feats, 20, 3).unwrap();
        let y_l2 = vec![3.5_f32; 20];
        let m_nan = GbdtBooster::new(cfg_l2.clone())
            .unwrap()
            .fit_row_major_f32(nan_view, &y_l2)
            .unwrap();
        for t in m_nan.ensemble().flat_trees().unwrap() {
            assert_eq!(t.num_leaves(), 1);
            assert_eq!(t.max_depth(), 0);
        }
        for p in m_nan.predict_row_major_f32(nan_view).unwrap() {
            assert!((p - 3.5).abs() < 1e-12);
        }

        // 2. All-constant features (BinaryLogLoss)
        let const_feats = vec![7.0_f32; 20 * 2];
        let const_view = RowMajorView::try_new(&const_feats, 20, 2).unwrap();
        let mut y_bin = vec![0.0_f32; 20];
        for v in y_bin.iter_mut().take(15) {
            *v = 1.0;
        }
        let m_const = GbdtBooster::new(cfg_bin.clone())
            .unwrap()
            .fit_row_major_f32(const_view, &y_bin)
            .unwrap();
        for t in m_const.ensemble().flat_trees().unwrap() {
            assert_eq!(t.num_leaves(), 1);
        }
        for p in m_const.predict_row_major_f32(const_view).unwrap() {
            assert!((p - 0.75).abs() < 1e-6);
        }

        // 3. Constant target with varying features
        let vary_feats: Vec<f32> = (0..40).map(|i| i as f32).collect();
        let vary_view = RowMajorView::try_new(&vary_feats, 20, 2).unwrap();
        let const_y = vec![-4.25_f32; 20];
        let m_cy = GbdtBooster::new(cfg_l2.clone())
            .unwrap()
            .fit_row_major_f32(vary_view, &const_y)
            .unwrap();
        for t in m_cy.ensemble().flat_trees().unwrap() {
            assert_eq!(t.num_leaves(), 1);
        }
        for p in m_cy.predict_row_major_f32(vary_view).unwrap() {
            assert!((p - (-4.25)).abs() < 1e-12);
        }

        // 4. n_rows = 5 < 2 * min_child_samples (20)
        let small_feats: Vec<f32> = (0..10).map(|i| i as f32).collect();
        let small_view = RowMajorView::try_new(&small_feats, 5, 2).unwrap();
        let small_y = [1.0_f32, 2.0, 3.0, 4.0, 5.0];
        let mut cfg_small = cfg_l2;
        cfg_small.growth.min_child_samples = 20;
        let m_small = GbdtBooster::new(cfg_small)
            .unwrap()
            .fit_row_major_f32(small_view, &small_y)
            .unwrap();
        for t in m_small.ensemble().flat_trees().unwrap() {
            assert_eq!(t.num_leaves(), 1);
        }
        for p in m_small.predict_row_major_f32(small_view).unwrap() {
            assert!((p - 3.0).abs() < 1e-6);
        }
    }

    // M3-T27: Strict 0-ULP 1T == 2T == 4T == 8T bit-for-bit identity within EACH mode
    // (`Auto`, `ForceColWise`, `ForceRowWise`) plus tight cross-mode numerical parity across
    // DenseRegression, DenseBinary, and WideSparseEfb with subsampling + colsampling.
    #[test]
    fn m3_t27_strict_1t_eq_nt_and_colwise_eq_rowwise_eq_auto_bit_identity() {
        let workloads = [
            (WorkloadKind::DenseRegression, ObjectiveSpec::L2),
            (WorkloadKind::DenseBinary, ObjectiveSpec::BinaryLogLoss),
            (WorkloadKind::WideSparseEfb, ObjectiveSpec::L2),
        ];

        for (kind, objective) in workloads {
            let ds = SyntheticDataset::generate(&SyntheticSpec::for_workload(
                kind,
                WorkloadScale::Smoke,
                42,
            ))
            .unwrap();
            let train_rows = (ds.n_rows * 4) / 5;
            let test_rows = ds.n_rows - train_rows;
            let train_view = RowMajorView::try_new(
                &ds.features[..train_rows * ds.n_cols],
                train_rows,
                ds.n_cols,
            )
            .unwrap();
            let test_view =
                RowMajorView::try_new(&ds.features[train_rows * ds.n_cols..], test_rows, ds.n_cols)
                    .unwrap();
            let train_y = &ds.targets[..train_rows];

            let mut base_cfg = BoostingConfig {
                objective,
                n_estimators: 30,
                learning_rate: 0.1,
                subsample: 0.7,
                colsample_bytree: 0.7,
                colsample_bynode: 0.7,
                ..BoostingConfig::default()
            };
            base_cfg.growth = TreeGrowthConfig {
                policy: TreeGrowthPolicy::LeafWise {
                    num_leaves: 15,
                    max_depth: Some(6),
                },
                min_child_samples: 5,
                min_child_weight: 1e-3,
                min_split_gain: 0.0,
            };
            base_cfg.regularization.reg_lambda = 1.0;
            // Use block size 256 so 1,600 training rows span 7 fixed blocks (exercising multi-wave
            // RowWise AND 4-buffer ColWise across 1, 2, 4, and 8 threads!).
            base_cfg.determinism = DeterminismConfig {
                seed: 1234,
                deterministic: true,
                deterministic_row_block_size: 256,
            };

            let mut mode_ref_preds: Vec<(ParallelMode, Vec<f64>)> = Vec::new();
            for mode in [
                ParallelMode::Auto,
                ParallelMode::ForceColWise,
                ParallelMode::ForceRowWise,
            ] {
                let mut ref_cfg = base_cfg.clone();
                ref_cfg.parallelism = ParallelismConfig {
                    num_threads: Some(1),
                    mode,
                };
                let ref_model = GbdtBooster::new(ref_cfg)
                    .unwrap()
                    .fit_row_major_f32_with_options(train_view, train_y, FitOptions::default())
                    .unwrap();
                let ref_preds = ref_model.predict_row_major_f32(test_view).unwrap();

                for n_threads in [2usize, 4, 8] {
                    let mut cfg = base_cfg.clone();
                    cfg.parallelism = ParallelismConfig {
                        num_threads: Some(n_threads),
                        mode,
                    };
                    let model = GbdtBooster::new(cfg)
                        .unwrap()
                        .fit_row_major_f32_with_options(train_view, train_y, FitOptions::default())
                        .unwrap();

                    assert_eq!(
                        model.ensemble(),
                        ref_model.ensemble(),
                        "ensemble mismatch for {kind:?} mode={mode:?} threads={n_threads} vs 1T"
                    );
                    let preds = model.predict_row_major_f32(test_view).unwrap();
                    assert_f64_slices_bit_exact(
                        &preds,
                        &ref_preds,
                        &format!("{kind:?} mode={mode:?} threads={n_threads} vs 1T"),
                    );
                }
                mode_ref_preds.push((mode, ref_preds));
            }

            // Cross-mode numerical parity: ForceColWise vs ForceRowWise vs Auto.
            let (_, ref col_preds) = mode_ref_preds[1];
            for (mode, preds) in &mode_ref_preds {
                let max_abs_diff = preds
                    .iter()
                    .zip(col_preds)
                    .map(|(&a, &b)| (a - b).abs())
                    .fold(0.0_f64, f64::max);
                assert!(
                    max_abs_diff <= 1e-12,
                    "cross-mode max_abs_diff={max_abs_diff:.3e} for {kind:?} ForceColWise vs {mode:?}"
                );
            }
        }
    }

    /// Helper fitting a workspace directly to collect exact `TreeEnsemble`, training scores,
    /// feature importances, and held-out predictions.
    #[allow(clippy::type_complexity)]
    fn fit_workspace_and_predict(
        cfg: &BoostingConfig,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        train_y: &[f32],
        test_view: RowMajorView<'_, f32>,
        pool: &ThreadPool,
    ) -> (
        arborsum_core::tree::TreeEnsemble,
        Vec<f64>,
        Vec<u64>,
        Vec<f64>,
        Vec<f64>,
    ) {
        let mut ws = GbdtWorkspace::try_new(cfg, dataset, mappers, pool).unwrap();
        let mut buf = ws.allocate_tree_buffer();
        let targets = TrainingTargets::new(train_y);
        let base_score = ws.init_scores_from_targets(&targets, None, pool).unwrap();
        let post = match cfg.objective {
            ObjectiveSpec::L2 => arborsum_core::tree::PostTransform::Identity,
            ObjectiveSpec::BinaryLogLoss => arborsum_core::tree::PostTransform::Sigmoid,
            _ => unreachable!(),
        };
        let mut ens = arborsum_core::tree::TreeEnsemble::try_empty(
            dataset.n_features(),
            vec![base_score],
            post,
        )
        .unwrap();
        for it in 0..cfg.n_estimators as usize {
            let tree = ws
                .build_next_tree(it, 0, dataset, mappers, &targets, pool, &mut buf)
                .unwrap();
            ens.push_tree(tree).unwrap();
        }
        let mut preds = vec![0.0_f64; test_view.n_rows()];
        ens.predict_row_major_f32_into(test_view, false, &mut preds, pool)
            .unwrap();
        (
            ens,
            ws.scores().to_vec(),
            ws.feature_importance_split().to_vec(),
            ws.feature_importance_gain().to_vec(),
            preds,
        )
    }

    fn assert_f64_slices_bit_exact(actual: &[f64], expected: &[f64], label: &str) {
        assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
        for (i, (&a, &b)) in actual.iter().zip(expected.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{label}: bit mismatch at index {i}: actual={a} expected={b}"
            );
        }
    }

    // M4-T14: Lossless EFB end-to-end 0-ULP bit identity across all 4 BundledColumn variants
    // (`DenseU8`, `DenseU16`, `SparseU8`, `SparseU16`), `WideSparseEfb`, `1T` & `4T`, and
    // `ForceColWise` & `ForceRowWise`.
    #[test]
    fn m4_t14_lossless_efb_end_to_end_zero_ulp_bit_identity() {
        use arborsum_core::dataset::BundledColumn;

        let n_rows = 2_000usize;
        let train_rows = 1_600usize;
        let test_rows = n_rows - train_rows;

        // Schema:
        // - 2 dense cols (col 0: 8 bins -> DenseU4; col 1: 32 bins -> DenseU8, with NaNs)
        // - 6 dense-bundle u8 blocks: 16 disjoint cols x 8 vals, 94% active -> BundledColumn::DenseU8
        // - 2 dense-bundle u16 blocks: 16 disjoint cols x 20 vals, 90% active -> BundledColumn::DenseU16
        // - 1 sparse-bundle u8 block: 12 disjoint cols x 8 vals, 20% active (r % 5 == 0) -> BundledColumn::SparseU8
        // - 1 sparse-bundle u16 block: 24 disjoint cols x 14 vals, 20% active (r % 5 == 0) -> BundledColumn::SparseU16
        // Both sparse blocks activate on the exact same `r % 5 == 0` rows so 0-conflict EFB keeps
        // them in separate `SparseU8` and `SparseU16` bundles!
        let n_dense = 2usize;
        let d8_blocks = 8usize;
        let d8_width = 16usize;
        let d16_blocks = 2usize;
        let d16_width = 16usize;
        let s8_width = 12usize;
        let s16_width = 24usize;
        let n_cols = n_dense + d8_blocks * d8_width + d16_blocks * d16_width + s8_width + s16_width;

        let mut rng = Xoshiro256PlusPlus::from_seed(202_604);
        let mut features = vec![0.0_f32; n_rows * n_cols];
        let mut targets = vec![0.0_f32; n_rows];

        let d8_start = n_dense;
        let d16_start = d8_start + d8_blocks * d8_width;
        let s8_start = d16_start + d16_blocks * d16_width;
        let s16_start = s8_start + s8_width;

        for (r, target_slot) in targets.iter_mut().enumerate() {
            let base = r * n_cols;
            let x0 = (r % 8) as f32;
            let x1 = if r.is_multiple_of(41) {
                f32::NAN
            } else {
                ((r * 13) % 32) as f32 - 16.0
            };
            features[base] = x0;
            features[base + 1] = x1;

            let mut signal = 0.2 * f64::from(x0)
                + if x1.is_nan() {
                    1.5
                } else {
                    -0.1 * f64::from(x1)
                };

            for blk in 0..d8_blocks {
                if rng.next_f64() < 0.94 {
                    let slot = rng.next_usize_below(d8_width);
                    let v = ((rng.next_usize_below(7) + 1) as f32)
                        * if (blk + slot).is_multiple_of(2) {
                            1.0
                        } else {
                            -1.0
                        };
                    features[base + d8_start + blk * d8_width + slot] = v;
                    signal += 0.25 * f64::from(v) * if slot < 8 { 1.0 } else { -0.5 };
                }
            }
            for blk in 0..d16_blocks {
                if rng.next_f64() < 0.90 {
                    let slot = rng.next_usize_below(d16_width);
                    let v = (rng.next_usize_below(19) + 1) as f32;
                    features[base + d16_start + blk * d16_width + slot] = v;
                    signal += 0.08 * f64::from(v) * if blk == 0 { 1.0 } else { -1.0 };
                }
            }
            if r.is_multiple_of(5) {
                let k = r / 5;
                let slot8 = k % s8_width;
                let v8 = ((k / s8_width) % 7 + 1) as f32;
                features[base + s8_start + slot8] = v8;
                signal += 0.4 * f64::from(v8);

                let slot16 = k % s16_width;
                let v16 = ((k / s16_width) % 13 + 1) as f32;
                features[base + s16_start + slot16] = v16;
                signal -= 0.15 * f64::from(v16);
            }
            *target_slot = (signal + (rng.next_f64() - 0.5) * 0.4) as f32;
        }

        let kinds = vec![FeatureKind::Numerical; n_cols];
        let train_view =
            RowMajorView::try_new(&features[..train_rows * n_cols], train_rows, n_cols).unwrap();
        let test_view =
            RowMajorView::try_new(&features[train_rows * n_cols..], test_rows, n_cols).unwrap();
        let train_y = &targets[..train_rows];

        let binning_off = BinningConfig {
            max_bin: 64,
            min_data_in_bin: 1,
            subsample_for_bin: train_rows,
            enable_efb: false,
            max_efb_conflict_rate: 0.0,
            sparse_threshold: 0.7,
        };
        let binning_on = BinningConfig {
            enable_efb: true,
            ..binning_off
        };
        let det = DeterminismConfig {
            seed: 42,
            deterministic: true,
            deterministic_row_block_size: 128,
        };

        let pool1 = ThreadPool::new(1).unwrap();
        let pool4 = ThreadPool::new(4).unwrap();

        let (ds_off, m_off) =
            QuantizedDataset::from_row_major_f32(train_view, &kinds, &binning_off, &det, &pool4)
                .unwrap();
        let (ds_on_1t, m_on_1t) =
            QuantizedDataset::from_row_major_f32(train_view, &kinds, &binning_on, &det, &pool1)
                .unwrap();
        let (ds_on_4t, m_on_4t) =
            QuantizedDataset::from_row_major_f32(train_view, &kinds, &binning_on, &det, &pool4)
                .unwrap();

        assert_eq!(m_off, m_on_1t);
        assert_eq!(m_on_1t, m_on_4t);
        assert_eq!(ds_on_1t, ds_on_4t);
        assert!(ds_on_4t.num_bundles() >= 4);

        let mut has_d8 = false;
        let mut has_d16 = false;
        let mut has_s8 = false;
        let mut has_s16 = false;
        for bundle in ds_on_4t.bundles() {
            assert_eq!(bundle.conflict_count(), 0);
            match bundle.column() {
                BundledColumn::DenseU8 { .. } => has_d8 = true,
                BundledColumn::DenseU16 { .. } => has_d16 = true,
                BundledColumn::SparseU8 { .. } => has_s8 = true,
                BundledColumn::SparseU16 { .. } => has_s16 = true,
            }
        }
        assert!(
            has_d8 && has_d16 && has_s8 && has_s16,
            "expected all 4 BundledColumn variants (d8={has_d8}, d16={has_d16}, s8={has_s8}, s16={has_s16})"
        );

        assert!(
            ds_on_4t.storage_bytes() * 3 < ds_off.storage_bytes(),
            "expected >3x EFB storage reduction: bundled={} B vs unbundled={} B",
            ds_on_4t.storage_bytes(),
            ds_off.storage_bytes()
        );
        for f in 0..n_cols {
            if ds_on_4t.feature_bundle_location(f).is_some() {
                assert!(ds_on_4t.column(f).unwrap().is_trivial());
            }
        }

        let mut base_cfg = BoostingConfig {
            objective: ObjectiveSpec::L2,
            n_estimators: 12,
            learning_rate: 0.1,
            subsample: 0.8,
            colsample_bytree: 0.75,
            colsample_bynode: 0.75,
            binning: binning_off,
            ..BoostingConfig::default()
        };
        base_cfg.growth = TreeGrowthConfig {
            policy: TreeGrowthPolicy::LeafWise {
                num_leaves: 15,
                max_depth: Some(6),
            },
            min_child_samples: 5,
            min_child_weight: 1e-3,
            min_split_gain: 0.0,
        };
        base_cfg.regularization.reg_lambda = 1.0;
        base_cfg.determinism = det;

        let mut ref_col_cfg = base_cfg.clone();
        ref_col_cfg.parallelism = ParallelismConfig {
            num_threads: Some(1),
            mode: ParallelMode::ForceColWise,
        };
        let (ref_ens, ref_scores, ref_imp_split, ref_imp_gain, ref_preds) =
            fit_workspace_and_predict(&ref_col_cfg, &ds_off, &m_off, train_y, test_view, &pool1);

        // Unbundled-1T-Col == EFB-1T-Col == EFB-4T-Col == EFB-4T-Auto at 0 ULP (`n_rows < 4096`).
        for (label, ds, mappers, pool, mode) in [
            (
                "efb-1t-col",
                &ds_on_1t,
                &m_on_1t,
                &pool1,
                ParallelMode::ForceColWise,
            ),
            (
                "efb-4t-col",
                &ds_on_4t,
                &m_on_4t,
                &pool4,
                ParallelMode::ForceColWise,
            ),
            (
                "efb-4t-auto",
                &ds_on_4t,
                &m_on_4t,
                &pool4,
                ParallelMode::Auto,
            ),
        ] {
            let mut cfg = base_cfg.clone();
            cfg.binning = binning_on;
            cfg.parallelism = ParallelismConfig {
                num_threads: Some(pool.num_threads()),
                mode,
            };
            let (ens, scores, imp_split, imp_gain, preds) =
                fit_workspace_and_predict(&cfg, ds, mappers, train_y, test_view, pool);

            assert_eq!(ens, ref_ens, "{label}: FlatTree / TreeNodeStat mismatch");
            assert_eq!(
                imp_split, ref_imp_split,
                "{label}: split importance mismatch"
            );
            assert_f64_slices_bit_exact(&imp_gain, &ref_imp_gain, &format!("{label} gain_imp"));
            assert_f64_slices_bit_exact(&scores, &ref_scores, &format!("{label} train scores"));
            assert_f64_slices_bit_exact(&preds, &ref_preds, &format!("{label} test preds"));
        }

        // Unbundled-1T-Row == EFB-1T-Row == EFB-4T-Row at 0 ULP + tight cross-mode parity.
        let mut ref_row_cfg = base_cfg.clone();
        ref_row_cfg.parallelism = ParallelismConfig {
            num_threads: Some(1),
            mode: ParallelMode::ForceRowWise,
        };
        let (ref_row_ens, ref_row_scores, ref_row_split, ref_row_gain, ref_row_preds) =
            fit_workspace_and_predict(&ref_row_cfg, &ds_off, &m_off, train_y, test_view, &pool1);

        for (label, ds, mappers, pool) in [
            ("efb-1t-row", &ds_on_1t, &m_on_1t, &pool1),
            ("efb-4t-row", &ds_on_4t, &m_on_4t, &pool4),
        ] {
            let mut cfg = base_cfg.clone();
            cfg.binning = binning_on;
            cfg.parallelism = ParallelismConfig {
                num_threads: Some(pool.num_threads()),
                mode: ParallelMode::ForceRowWise,
            };
            let (ens, scores, imp_split, imp_gain, preds) =
                fit_workspace_and_predict(&cfg, ds, mappers, train_y, test_view, pool);

            assert_eq!(
                ens, ref_row_ens,
                "{label}: FlatTree / TreeNodeStat mismatch"
            );
            assert_eq!(
                imp_split, ref_row_split,
                "{label}: split importance mismatch"
            );
            assert_f64_slices_bit_exact(&imp_gain, &ref_row_gain, &format!("{label} gain_imp"));
            assert_f64_slices_bit_exact(&scores, &ref_row_scores, &format!("{label} train scores"));
            assert_f64_slices_bit_exact(&preds, &ref_row_preds, &format!("{label} test preds"));
        }

        let cross_mode_diff = ref_row_preds
            .iter()
            .zip(&ref_preds)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            cross_mode_diff <= 1e-12,
            "m4_t14 cross-mode ColWise vs RowWise max_abs_diff={cross_mode_diff:.3e}"
        );

        // Also confirm 0-ULP lossless EFB parity on canonical `WideSparseEfb` Smoke workload.
        let wide = SyntheticDataset::generate(&SyntheticSpec::for_workload(
            WorkloadKind::WideSparseEfb,
            WorkloadScale::Smoke,
            77,
        ))
        .unwrap();
        let w_view = RowMajorView::try_new(&wide.features, wide.n_rows, wide.n_cols).unwrap();
        let mut w_cfg_off = BoostingConfig {
            objective: ObjectiveSpec::L2,
            n_estimators: 8,
            learning_rate: 0.1,
            subsample: 0.8,
            colsample_bytree: 0.8,
            colsample_bynode: 0.8,
            binning: BinningConfig {
                enable_efb: false,
                max_efb_conflict_rate: 0.0,
                ..BinningConfig::default()
            },
            determinism: DeterminismConfig {
                seed: 77,
                deterministic: true,
                deterministic_row_block_size: 256,
            },
            parallelism: ParallelismConfig {
                num_threads: Some(4),
                mode: ParallelMode::Auto,
            },
            ..BoostingConfig::default()
        };
        let mut w_cfg_on = w_cfg_off.clone();
        w_cfg_on.binning.enable_efb = true;
        w_cfg_off.growth.min_child_samples = 5;
        w_cfg_on.growth.min_child_samples = 5;

        let (w_ds_off, w_m_off) = QuantizedDataset::from_row_major_f32(
            w_view,
            &wide.feature_kinds,
            &w_cfg_off.binning,
            &w_cfg_off.determinism,
            &pool4,
        )
        .unwrap();
        let (w_ds_on, w_m_on) = QuantizedDataset::from_row_major_f32(
            w_view,
            &wide.feature_kinds,
            &w_cfg_on.binning,
            &w_cfg_on.determinism,
            &pool4,
        )
        .unwrap();
        assert!(w_ds_on.num_bundles() >= 2);
        let m_w_off = GbdtBooster::new(w_cfg_off)
            .unwrap()
            .fit_quantized_with_pool(
                &w_ds_off,
                &w_m_off,
                &wide.targets,
                FitOptions::default(),
                &pool4,
            )
            .unwrap();
        let m_w_on = GbdtBooster::new(w_cfg_on)
            .unwrap()
            .fit_quantized_with_pool(
                &w_ds_on,
                &w_m_on,
                &wide.targets,
                FitOptions::default(),
                &pool4,
            )
            .unwrap();
        assert_eq!(m_w_off.ensemble(), m_w_on.ensemble());
        let pw_off = m_w_off.predict_row_major_f32(w_view).unwrap();
        let pw_on = m_w_on.predict_row_major_f32(w_view).unwrap();
        assert_f64_slices_bit_exact(&pw_on, &pw_off, "WideSparseEfb lossless EFB preds");
    }

    // M4-T15: End-to-end GBDT training on `DenseU4` (`max_bin = 16`, `most_freq_bin > 0`),
    // `DenseU16` (`max_bin = 512`), lossy EFB (`max_efb_conflict_rate = 0.01` structural
    // consistency & bounded error <= 1.5% MSE with >= 4x storage compression), and
    // `WideSparseEfb` (`max_efb_conflict_rate = 1e-4`).
    #[test]
    fn m4_t15_dense_u4_u16_and_lossy_efb_consistency_and_convergence() {
        let pool1 = ThreadPool::new(1).unwrap();
        let pool4 = ThreadPool::new(4).unwrap();
        let det = DeterminismConfig {
            seed: 2026,
            deterministic: true,
            deterministic_row_block_size: 256,
        };

        // Part A1: `DenseU4` (`max_bin = 16` with `most_freq_bin > 0` on half the columns!).
        {
            let n_rows = 1_500usize;
            let n_cols = 8usize;
            let mut rng = Xoshiro256PlusPlus::from_seed(111);
            let mut x = vec![0.0_f32; n_rows * n_cols];
            let mut y = vec![0.0_f32; n_rows];
            for r in 0..n_rows {
                let mut s = 0.0_f64;
                for c in 0..n_cols {
                    // For even cols, center 16 discrete values around 0.0 (-7..=8) so bin 7
                    // (`default_bin == most_freq_bin == 7 > 0`, `sparse_rate < 0.7`) keeps all
                    // 16 bins strictly inside `DenseU4`!
                    let v = if c % 2 == 0 {
                        if rng.next_f64() < 0.40 {
                            0.0_f32
                        } else {
                            (rng.next_usize_below(16) as i32 - 7) as f32
                        }
                    } else {
                        (rng.next_usize_below(16)) as f32
                    };
                    x[r * n_cols + c] = v;
                    s += if c % 2 == 0 { 0.35 } else { -0.25 } * f64::from(v);
                }
                y[r] = (s + 0.05 * f64::from(x[r * n_cols]) * f64::from(x[r * n_cols + 1])) as f32;
            }
            let view = RowMajorView::try_new(&x, n_rows, n_cols).unwrap();
            let kinds = vec![FeatureKind::Numerical; n_cols];
            let binning = BinningConfig {
                max_bin: 16,
                min_data_in_bin: 1,
                subsample_for_bin: n_rows,
                enable_efb: false,
                max_efb_conflict_rate: 0.0,
                sparse_threshold: 0.7,
            };
            let (qds, mappers) =
                QuantizedDataset::from_row_major_f32(view, &kinds, &binning, &det, &pool4).unwrap();
            for f in 0..n_cols {
                assert!(
                    qds.column(f).unwrap().is_dense_u4(),
                    "col {f} must be DenseU4"
                );
            }
            assert!(qds.column_meta(0).unwrap().most_freq_bin > 0);
            assert_eq!(qds.storage_bytes(), n_cols * n_rows.div_ceil(2));

            let mut cfg = BoostingConfig {
                objective: ObjectiveSpec::L2,
                n_estimators: 20,
                learning_rate: 0.15,
                binning,
                determinism: det,
                parallelism: ParallelismConfig {
                    num_threads: Some(4),
                    mode: ParallelMode::ForceColWise,
                },
                ..BoostingConfig::default()
            };
            cfg.regularization.reg_lambda = 1.0;
            let m_col_4t = GbdtBooster::new(cfg.clone())
                .unwrap()
                .fit_quantized_with_pool(&qds, &mappers, &y, FitOptions::default(), &pool4)
                .unwrap();
            cfg.parallelism.num_threads = Some(1);
            let m_col_1t = GbdtBooster::new(cfg.clone())
                .unwrap()
                .fit_quantized_with_pool(&qds, &mappers, &y, FitOptions::default(), &pool1)
                .unwrap();
            cfg.parallelism.mode = ParallelMode::ForceRowWise;
            let m_row_1t = GbdtBooster::new(cfg.clone())
                .unwrap()
                .fit_quantized_with_pool(&qds, &mappers, &y, FitOptions::default(), &pool1)
                .unwrap();
            cfg.parallelism.num_threads = Some(4);
            let m_row_4t = GbdtBooster::new(cfg)
                .unwrap()
                .fit_quantized_with_pool(&qds, &mappers, &y, FitOptions::default(), &pool4)
                .unwrap();

            assert_eq!(m_col_4t.ensemble(), m_col_1t.ensemble());
            assert_eq!(m_row_4t.ensemble(), m_row_1t.ensemble());
            let preds = m_col_4t.predict_row_major_f32(view).unwrap();
            let preds_row = m_row_4t.predict_row_major_f32(view).unwrap();
            let cross_diff = preds
                .iter()
                .zip(&preds_row)
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                cross_diff <= 1e-12,
                "DenseU4 ColWise vs RowWise max_abs_diff={cross_diff:.3e}"
            );
            let r2 = metrics::r2_score(&preds, &y, None).unwrap();
            assert!(r2 > 0.85, "DenseU4 R^2 expected > 0.85, got {r2}");
        }

        // Part A2: `DenseU16` (`max_bin = 512`, exercising > 384-bin 1-buffer prefetch path).
        {
            let n_rows = 2_000usize;
            let n_cols = 4usize;
            let mut rng = Xoshiro256PlusPlus::from_seed(222);
            let mut x = vec![0.0_f32; n_rows * n_cols];
            let mut y = vec![0.0_f32; n_rows];
            for r in 0..n_rows {
                let x0 = (rng.next_f64() * 100.0 - 50.0) as f32;
                let x1 = (rng.next_f64() * 100.0 - 50.0) as f32;
                let x2 = (rng.next_f64() * 10.0 - 5.0) as f32;
                let x3 = (rng.next_f64() * 10.0 - 5.0) as f32;
                x[r * n_cols] = x0;
                x[r * n_cols + 1] = x1;
                x[r * n_cols + 2] = x2;
                x[r * n_cols + 3] = x3;
                y[r] = (0.04 * f64::from(x0) * f64::from(x2) - 0.03 * f64::from(x1)
                    + 0.5 * f64::from(x3).abs()) as f32;
            }
            let view = RowMajorView::try_new(&x, n_rows, n_cols).unwrap();
            let kinds = vec![FeatureKind::Numerical; n_cols];
            let binning = BinningConfig {
                max_bin: 512,
                min_data_in_bin: 1,
                subsample_for_bin: n_rows,
                enable_efb: false,
                max_efb_conflict_rate: 0.0,
                sparse_threshold: 0.7,
            };
            let (qds, mappers) =
                QuantizedDataset::from_row_major_f32(view, &kinds, &binning, &det, &pool4).unwrap();
            for f in 0..n_cols {
                assert!(
                    qds.column(f).unwrap().is_dense_u16(),
                    "col {f} must be DenseU16"
                );
                assert!(qds.column_meta(f).unwrap().num_bins > 384);
            }
            assert_eq!(qds.storage_bytes(), n_cols * n_rows * 2);

            let mut cfg = BoostingConfig {
                objective: ObjectiveSpec::L2,
                n_estimators: 25,
                learning_rate: 0.15,
                binning,
                determinism: det,
                parallelism: ParallelismConfig {
                    num_threads: Some(4),
                    mode: ParallelMode::ForceColWise,
                },
                ..BoostingConfig::default()
            };
            cfg.regularization.reg_lambda = 1.0;
            let m_col_4t = GbdtBooster::new(cfg.clone())
                .unwrap()
                .fit_quantized_with_pool(&qds, &mappers, &y, FitOptions::default(), &pool4)
                .unwrap();
            cfg.parallelism.num_threads = Some(1);
            let m_col_1t = GbdtBooster::new(cfg.clone())
                .unwrap()
                .fit_quantized_with_pool(&qds, &mappers, &y, FitOptions::default(), &pool1)
                .unwrap();
            cfg.parallelism.mode = ParallelMode::ForceRowWise;
            let m_row_1t = GbdtBooster::new(cfg.clone())
                .unwrap()
                .fit_quantized_with_pool(&qds, &mappers, &y, FitOptions::default(), &pool1)
                .unwrap();
            cfg.parallelism.num_threads = Some(4);
            let m_row_4t = GbdtBooster::new(cfg)
                .unwrap()
                .fit_quantized_with_pool(&qds, &mappers, &y, FitOptions::default(), &pool4)
                .unwrap();

            assert_eq!(m_col_4t.ensemble(), m_col_1t.ensemble());
            assert_eq!(m_row_4t.ensemble(), m_row_1t.ensemble());
            let preds = m_col_4t.predict_row_major_f32(view).unwrap();
            let preds_row = m_row_4t.predict_row_major_f32(view).unwrap();
            let cross_diff = preds
                .iter()
                .zip(&preds_row)
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                cross_diff <= 1e-12,
                "DenseU16 ColWise vs RowWise max_abs_diff={cross_diff:.3e}"
            );
            let r2 = metrics::r2_score(&preds, &y, None).unwrap();
            assert!(r2 > 0.85, "DenseU16 R^2 expected > 0.85, got {r2}");
        }

        // Part B: Lossy EFB (`max_efb_conflict_rate = 0.01`) on noisy multi-hot dataset with ~0.4%
        // within-block row overlaps -> 1T == 4T 0-ULP identity, exact split sample-count
        // conservation, >= 4x storage compression, and held-out validation MSE within <= 1.5%
        // of unbundled baseline.
        {
            let n_rows = 2_400usize;
            let train_rows = 1_920usize;
            let test_rows = n_rows - train_rows;
            // 16 blocks x 8 sparse cols (12% active each -> 88% sparse -> SparseU8; cross-block
            // overlap ~1.44% > 1.0% budget while within-block noise ~0.4% < 1.0% budget -> each
            // block packs cleanly into a 1 B/row BundledColumn::DenseU8 vs 4.8 B/row unbundled!).
            let n_blocks = 16usize;
            let width = 8usize;
            let n_cols = 1 + n_blocks * width;

            let mut rng = Xoshiro256PlusPlus::from_seed(333);
            let mut features = vec![0.0_f32; n_rows * n_cols];
            let mut targets = vec![0.0_f32; n_rows];

            for (r, target_slot) in targets.iter_mut().enumerate() {
                let base = r * n_cols;
                let x0 = (rng.next_f64() * 4.0 - 2.0) as f32;
                features[base] = x0;
                let mut sig = 2.0 * f64::from(x0);

                for blk in 0..n_blocks {
                    if rng.next_f64() < 0.96 {
                        let slot = rng.next_usize_below(width);
                        let val = ((rng.next_usize_below(6) + 1) as f32)
                            * if slot.is_multiple_of(2) { 1.0 } else { -1.0 };
                        features[base + 1 + blk * width + slot] = val;
                        sig += 0.25 * f64::from(val) * if blk < 8 { 1.0 } else { -0.8 };

                        // Inject ~0.4% conflict noise within each block (`conflict_count > 0`).
                        if rng.next_f64() < 0.004 {
                            let alt = (slot + 1 + rng.next_usize_below(width - 1)) % width;
                            let c_val = (rng.next_usize_below(4) + 1) as f32;
                            features[base + 1 + blk * width + alt] = c_val;
                        }
                    }
                }
                *target_slot = (sig + (rng.next_f64() - 0.5) * 0.5) as f32;
            }

            let kinds = vec![FeatureKind::Numerical; n_cols];
            let train_view =
                RowMajorView::try_new(&features[..train_rows * n_cols], train_rows, n_cols)
                    .unwrap();
            let test_view =
                RowMajorView::try_new(&features[train_rows * n_cols..], test_rows, n_cols).unwrap();
            let train_y = &targets[..train_rows];
            let test_y = &targets[train_rows..];

            let binning_off = BinningConfig {
                max_bin: 32,
                min_data_in_bin: 2,
                subsample_for_bin: train_rows,
                enable_efb: false,
                max_efb_conflict_rate: 0.0,
                sparse_threshold: 0.7,
            };
            let binning_lossy = BinningConfig {
                enable_efb: true,
                max_efb_conflict_rate: 0.01,
                ..binning_off
            };

            let (ds_off, m_off) = QuantizedDataset::from_row_major_f32(
                train_view,
                &kinds,
                &binning_off,
                &det,
                &pool4,
            )
            .unwrap();
            let (ds_lossy_1t, m_lossy_1t) = QuantizedDataset::from_row_major_f32(
                train_view,
                &kinds,
                &binning_lossy,
                &det,
                &pool1,
            )
            .unwrap();
            let (ds_lossy_4t, m_lossy_4t) = QuantizedDataset::from_row_major_f32(
                train_view,
                &kinds,
                &binning_lossy,
                &det,
                &pool4,
            )
            .unwrap();

            assert_eq!(ds_lossy_1t, ds_lossy_4t);
            assert_eq!(m_lossy_1t, m_lossy_4t);
            assert!(ds_lossy_4t.num_bundles() >= n_blocks);
            let total_conflicts: usize = ds_lossy_4t
                .bundles()
                .iter()
                .map(|b| b.conflict_count())
                .sum();
            assert!(
                total_conflicts > 0,
                "expected nonzero conflicts in lossy EFB test"
            );
            assert!(
                ds_lossy_4t.storage_bytes() * 4 <= ds_off.storage_bytes(),
                "expected >=4x column storage compression: lossy={} B vs unbundled={} B",
                ds_lossy_4t.storage_bytes(),
                ds_off.storage_bytes()
            );

            let mut cfg_off = BoostingConfig {
                objective: ObjectiveSpec::L2,
                n_estimators: 25,
                learning_rate: 0.1,
                binning: binning_off,
                determinism: det,
                parallelism: ParallelismConfig {
                    num_threads: Some(4),
                    mode: ParallelMode::Auto,
                },
                ..BoostingConfig::default()
            };
            cfg_off.regularization.reg_lambda = 1.0;

            let mut cfg_lossy_col_1t = cfg_off.clone();
            cfg_lossy_col_1t.binning = binning_lossy;
            cfg_lossy_col_1t.parallelism = ParallelismConfig {
                num_threads: Some(1),
                mode: ParallelMode::ForceColWise,
            };
            let mut cfg_lossy_col_4t = cfg_lossy_col_1t.clone();
            cfg_lossy_col_4t.parallelism.num_threads = Some(4);

            let mut cfg_lossy_row_1t = cfg_lossy_col_1t.clone();
            cfg_lossy_row_1t.parallelism.mode = ParallelMode::ForceRowWise;
            let mut cfg_lossy_row_4t = cfg_lossy_row_1t.clone();
            cfg_lossy_row_4t.parallelism.num_threads = Some(4);

            let model_off = GbdtBooster::new(cfg_off)
                .unwrap()
                .fit_quantized_with_pool(&ds_off, &m_off, train_y, FitOptions::default(), &pool4)
                .unwrap();
            let model_lossy_col_1t = GbdtBooster::new(cfg_lossy_col_1t)
                .unwrap()
                .fit_quantized_with_pool(
                    &ds_lossy_1t,
                    &m_lossy_1t,
                    train_y,
                    FitOptions::default(),
                    &pool1,
                )
                .unwrap();
            let model_lossy_col_4t = GbdtBooster::new(cfg_lossy_col_4t)
                .unwrap()
                .fit_quantized_with_pool(
                    &ds_lossy_4t,
                    &m_lossy_4t,
                    train_y,
                    FitOptions::default(),
                    &pool4,
                )
                .unwrap();
            let model_lossy_row_1t = GbdtBooster::new(cfg_lossy_row_1t)
                .unwrap()
                .fit_quantized_with_pool(
                    &ds_lossy_1t,
                    &m_lossy_1t,
                    train_y,
                    FitOptions::default(),
                    &pool1,
                )
                .unwrap();
            let model_lossy_4t = GbdtBooster::new(cfg_lossy_row_4t)
                .unwrap()
                .fit_quantized_with_pool(
                    &ds_lossy_4t,
                    &m_lossy_4t,
                    train_y,
                    FitOptions::default(),
                    &pool4,
                )
                .unwrap();

            assert_eq!(model_lossy_col_1t.ensemble(), model_lossy_col_4t.ensemble());
            assert_eq!(model_lossy_row_1t.ensemble(), model_lossy_4t.ensemble());
            let preds_col_1t = model_lossy_col_1t.predict_row_major_f32(test_view).unwrap();
            let preds_col_4t = model_lossy_col_4t.predict_row_major_f32(test_view).unwrap();
            let preds_row_1t = model_lossy_row_1t.predict_row_major_f32(test_view).unwrap();
            let preds_4t = model_lossy_4t.predict_row_major_f32(test_view).unwrap();
            assert_f64_slices_bit_exact(
                &preds_col_1t,
                &preds_col_4t,
                "lossy EFB ColWise 1T vs 4T preds",
            );
            assert_f64_slices_bit_exact(
                &preds_row_1t,
                &preds_4t,
                "lossy EFB RowWise 1T vs 4T preds",
            );
            let cross_diff = preds_col_4t
                .iter()
                .zip(&preds_4t)
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                cross_diff <= 1e-12,
                "lossy EFB ColWise vs RowWise max_abs_diff={cross_diff:.3e}"
            );

            // Exact structural consistency across every internal split (no root/child/partition desync).
            for tree in model_lossy_4t.ensemble().flat_trees().unwrap() {
                let stats = tree.stats().unwrap();
                let nodes = tree.nodes();
                let mut leaf_samples = 0u64;
                for (idx, (node, stat)) in nodes.iter().zip(stats.iter()).enumerate() {
                    if node.is_leaf() {
                        leaf_samples += u64::from(stat.sample_count);
                    } else {
                        let lc = stats[node.left_child as usize].sample_count;
                        let rc = stats[node.right_child() as usize].sample_count;
                        assert_eq!(
                            lc + rc,
                            stat.sample_count,
                            "tree node {idx} sample_count desync: {lc} + {rc} != {}",
                            stat.sample_count
                        );
                    }
                }
                assert_eq!(leaf_samples, train_rows as u64);
            }

            let preds_off = model_off.predict_row_major_f32(test_view).unwrap();
            let mse_off = metrics::mse(&preds_off, test_y, None).unwrap();
            let mse_lossy = metrics::mse(&preds_4t, test_y, None).unwrap();
            assert!(
                mse_lossy <= mse_off * 1.015,
                "lossy EFB MSE ({mse_lossy:.6}) exceeded 1.5% over unbundled ({mse_off:.6})"
            );
        }

        // Part C: `WideSparseEfb` with `max_efb_conflict_rate = 1e-4` converges cleanly with huge
        // bundle compression.
        {
            let wide = SyntheticDataset::generate(&SyntheticSpec::for_workload(
                WorkloadKind::WideSparseEfb,
                WorkloadScale::Smoke,
                42,
            ))
            .unwrap();
            let view = RowMajorView::try_new(&wide.features, wide.n_rows, wide.n_cols).unwrap();
            let binning = BinningConfig {
                enable_efb: true,
                max_efb_conflict_rate: 1e-4,
                ..BinningConfig::default()
            };
            let (qds, mappers) = QuantizedDataset::from_row_major_f32(
                view,
                &wide.feature_kinds,
                &binning,
                &det,
                &pool4,
            )
            .unwrap();
            assert!(
                qds.execution_groups().len() * 3 <= wide.n_cols,
                "expected >=3x group compression on WideSparseEfb: {} groups from {} cols",
                qds.execution_groups().len(),
                wide.n_cols
            );
            let mut cfg = BoostingConfig {
                objective: ObjectiveSpec::L2,
                n_estimators: 25,
                learning_rate: 0.1,
                binning,
                determinism: det,
                parallelism: ParallelismConfig {
                    num_threads: Some(4),
                    mode: ParallelMode::Auto,
                },
                ..BoostingConfig::default()
            };
            cfg.regularization.reg_lambda = 1.0;
            let model = GbdtBooster::new(cfg)
                .unwrap()
                .fit_quantized_with_pool(
                    &qds,
                    &mappers,
                    &wide.targets,
                    FitOptions::default(),
                    &pool4,
                )
                .unwrap();
            let preds = model.predict_row_major_f32(view).unwrap();
            let r2 = metrics::r2_score(&preds, &wide.targets, None).unwrap();
            assert!(r2 > 0.70, "WideSparseEfb EFB R^2 expected > 0.70, got {r2}");
        }
    }

    // M4-T16: Cost-model conditional materialization (`W_hist <= 256 KiB` L1-dTLB guard,
    // `G_act <= max(2*T, 24)`, `N_leaf >= N_min_row`) and per-leaf switching verification.
    #[test]
    fn m4_t16_cost_model_dispatch_and_conditional_materialization() {
        let pool1 = ThreadPool::new(1).unwrap();
        let pool4 = ThreadPool::new(4).unwrap();
        let det = DeterminismConfig {
            seed: 55,
            deterministic: true,
            ..DeterminismConfig::default()
        };

        // Helper building a dense `n_rows x n_cols` dataset with 255 distinct bins per column.
        let make_dense_255 = |n_rows: usize, n_cols: usize| -> (QuantizedDataset, BinMappers) {
            let mut data = vec![0.0_f32; n_rows * n_cols];
            for r in 0..n_rows {
                for c in 0..n_cols {
                    data[r * n_cols + c] = ((r + c * 17) % 255) as f32;
                }
            }
            let view = RowMajorView::try_new(&data, n_rows, n_cols).unwrap();
            let kinds = vec![FeatureKind::Numerical; n_cols];
            let binning = BinningConfig {
                max_bin: 255,
                min_data_in_bin: 1,
                subsample_for_bin: n_rows,
                enable_efb: false,
                max_efb_conflict_rate: 0.0,
                sparse_threshold: 0.7,
            };
            QuantizedDataset::from_row_major_f32(view, &kinds, &binning, &det, &pool4).unwrap()
        };

        // (a) 8192 x 8 dense (255 bins): W_hist = 8 * 256 * 20 = 40,960 B <= 256 KiB, G = 8 <= 24.
        let (ds_narrow, m_narrow) = make_dense_255(8_192, 8);
        let base_cfg = BoostingConfig {
            objective: ObjectiveSpec::L2,
            n_estimators: 1,
            determinism: det,
            ..BoostingConfig::default()
        };

        let mut cfg_auto_4t = base_cfg.clone();
        cfg_auto_4t.parallelism = ParallelismConfig {
            num_threads: Some(4),
            mode: ParallelMode::Auto,
        };
        let mut ws_auto_narrow =
            GbdtWorkspace::try_new(&cfg_auto_4t, &ds_narrow, &m_narrow, &pool4).unwrap();
        assert!(ws_auto_narrow.has_row_major_bin());
        assert!(ws_auto_narrow.row_major_storage_bytes() > 0);

        // Verify per-leaf switching on `Auto`: upper leaves use RowWise, small deep leaves use ColWise.
        let rng = Xoshiro256PlusPlus::from_seed(1);
        ws_auto_narrow.sample_features_for_tree(&rng);
        ws_auto_narrow.prepare_tree_execution_state(&ds_narrow);
        // For T=4, G_act=8, B_act=8*255=2040 -> N_min_row = max(4096, 4*4*2040/8) = 4096.
        assert!(ws_auto_narrow.should_use_row_wise(8_192, 4));
        assert!(ws_auto_narrow.should_use_row_wise(4_096, 4));
        assert!(!ws_auto_narrow.should_use_row_wise(2_048, 4));
        assert!(!ws_auto_narrow.should_use_row_wise(512, 4));

        // ForceColWise on narrow dataset must NOT allocate RowMajorMultiValBin (0 B).
        let mut cfg_col_4t = base_cfg.clone();
        cfg_col_4t.parallelism = ParallelismConfig {
            num_threads: Some(4),
            mode: ParallelMode::ForceColWise,
        };
        let ws_col_narrow =
            GbdtWorkspace::try_new(&cfg_col_4t, &ds_narrow, &m_narrow, &pool4).unwrap();
        assert!(!ws_col_narrow.has_row_major_bin());
        assert_eq!(ws_col_narrow.row_major_storage_bytes(), 0);
        assert!(!ws_col_narrow.should_use_row_wise(8_192, 4));

        // Auto on 1T must NOT allocate RowMajorMultiValBin (0 B).
        let mut cfg_auto_1t = base_cfg.clone();
        cfg_auto_1t.parallelism = ParallelismConfig {
            num_threads: Some(1),
            mode: ParallelMode::Auto,
        };
        let ws_auto_1t =
            GbdtWorkspace::try_new(&cfg_auto_1t, &ds_narrow, &m_narrow, &pool1).unwrap();
        assert!(!ws_auto_1t.has_row_major_bin());
        assert_eq!(ws_auto_1t.row_major_storage_bytes(), 0);

        // ForceRowWise on 1T MUST materialize and dispatch RowMajorMultiValBin on every leaf.
        let mut cfg_row_1t = base_cfg.clone();
        cfg_row_1t.parallelism = ParallelismConfig {
            num_threads: Some(1),
            mode: ParallelMode::ForceRowWise,
        };
        let ws_row_1t = GbdtWorkspace::try_new(&cfg_row_1t, &ds_narrow, &m_narrow, &pool1).unwrap();
        assert!(ws_row_1t.has_row_major_bin());
        assert!(ws_row_1t.should_use_row_wise(64, 1));

        // First-principles cost model for `ParallelClassBatcher` across concurrency & compute regimes:
        // - Barrier-bound fast AVX2 numerical split (`16k x 20, K=4, T=14`) -> enabled.
        assert!(should_enable_parallel_class_batcher(
            4,
            14,
            20,
            31,
            16_000 * 20,
            20 * 255,
            0,
            1.0,
            1.0,
        ));
        // - Compute-bound general/missing split (`16k x 32, K=4, T=14`) -> disabled so `ColWise` uses `T=14`.
        assert!(!should_enable_parallel_class_batcher(
            4,
            14,
            32,
            31,
            16_384 * 32,
            0,
            32 * 256,
            1.0,
            1.0,
        ));
        // - Same workload when `K >= T` (`T=4`) -> enabled (`C_class == C_feat`, saves all inner barriers).
        assert!(should_enable_parallel_class_batcher(
            4,
            4,
            32,
            31,
            16_384 * 32,
            0,
            32 * 256,
            1.0,
            1.0,
        ));
        // - Large compute-bound histogram workload (`64k x 32, K=4, T=14`) -> disabled.
        assert!(!should_enable_parallel_class_batcher(
            4,
            14,
            32,
            31,
            65_536 * 32,
            32 * 255,
            0,
            1.0,
            1.0,
        ));
        // - Degenerate / single-thread / single-output -> disabled.
        assert!(!should_enable_parallel_class_batcher(
            1, 14, 20, 31, 16_000, 5100, 0, 1.0, 1.0
        ));
        assert!(!should_enable_parallel_class_batcher(
            4, 1, 20, 31, 16_000, 5100, 0, 1.0, 1.0
        ));
        assert!(!should_enable_parallel_class_batcher(
            4, 14, 0, 31, 0, 0, 0, 1.0, 1.0
        ));

        // (b) 8192 x 80 dense (255 bins): W_hist = 80 * 256 * 20 = 409,600 B > 256 KiB!
        let (ds_wide, m_wide) = make_dense_255(8_192, 80);
        let ws_auto_wide = GbdtWorkspace::try_new(&cfg_auto_4t, &ds_wide, &m_wide, &pool4).unwrap();
        assert!(
            !ws_auto_wide.has_row_major_bin(),
            "Auto must keep row_major_bin == None when W_hist > 256 KiB"
        );
        assert_eq!(ws_auto_wide.row_major_storage_bytes(), 0);

        // ForceRowWise on 8192 x 80 MUST materialize RowMajorMultiValBin explicitly.
        let mut cfg_row_4t = base_cfg.clone();
        cfg_row_4t.parallelism = ParallelismConfig {
            num_threads: Some(4),
            mode: ParallelMode::ForceRowWise,
        };
        let ws_row_wide = GbdtWorkspace::try_new(&cfg_row_4t, &ds_wide, &m_wide, &pool4).unwrap();
        assert!(ws_row_wide.has_row_major_bin());
        assert!(ws_row_wide.row_major_storage_bytes() > 0);

        // (c) WideSparseEfb with W_hist > 256 KiB: Auto keeps row_major_bin == None (0 B).
        let wide_efb = SyntheticDataset::generate(&SyntheticSpec {
            kind: WorkloadKind::WideSparseEfb,
            scale: WorkloadScale::Smoke,
            n_rows: 4_200,
            n_cols: 320,
            seed: 42,
        })
        .unwrap();
        let wide_efb_view =
            RowMajorView::try_new(&wide_efb.features, wide_efb.n_rows, wide_efb.n_cols).unwrap();
        let wide_binning = BinningConfig {
            max_bin: 255,
            min_data_in_bin: 1,
            subsample_for_bin: wide_efb.n_rows,
            enable_efb: true,
            max_efb_conflict_rate: 1e-4,
            sparse_threshold: 0.7,
        };
        let (ds_efb_wide, m_efb_wide) = QuantizedDataset::from_row_major_f32(
            wide_efb_view,
            &wide_efb.feature_kinds,
            &wide_binning,
            &det,
            &pool4,
        )
        .unwrap();
        let layout_efb_wide = ds_efb_wide.build_leaf_hist_layout().unwrap();
        assert!(
            layout_efb_wide.total_padded_bins() * 20 > ROW_WISE_MAX_HIST_BYTES,
            "test fixture must exceed 256 KiB L1-dTLB threshold"
        );
        let ws_efb_auto =
            GbdtWorkspace::try_new(&cfg_auto_4t, &ds_efb_wide, &m_efb_wide, &pool4).unwrap();
        assert!(!ws_efb_auto.has_row_major_bin());
        assert_eq!(ws_efb_auto.row_major_storage_bytes(), 0);
    }

    // M4-T17: Strict 0-ULP `1T == 2T == 4T == 8T` per mode (`ForceColWise`, `ForceRowWise`,
    // `Auto`) plus tight cross-mode numerical parity across a single mixed dataset exercising ALL
    // layouts simultaneously (`DenseU4`, `DenseU8`, `DenseU16` (both <= 384 and > 384 bins),
    // `SparseU8`, `SparseU16`, and EFB bundles), both `LeafWise`/`DepthWise`, both
    // `L2`/`BinaryLogLoss`, and `subsample`/`colsample_* < 1.0`.
    #[test]
    fn m4_t17_all_mode_all_layout_zero_ulp_bit_identity() {
        use arborsum_core::dataset::FeatureColumn;

        let n_rows = 1_500usize;
        let train_rows = 1_200usize;
        let test_rows = n_rows - train_rows;
        // Column layout plan (31 cols total, quantized end-to-end with `max_bin = 512, enable_efb = true`):
        //  0..2 : DenseU4 (12 bins; col 0 has missing_bin, col 1 has most_freq_bin > 0)
        //  2..4 : DenseU8 (64 bins; col 2 has missing_bin)
        //  4    : DenseU16 (300 bins <= 384, 4-buf regime)
        //  5    : DenseU16 (420 bins > 384, 1-buf prefetch regime, with missing_bin)
        //  6..8 : unbundled SparseU8 (overlapping non-zeros on r % 4 == 0 so they stay unbundled)
        //  8    : unbundled SparseU16 (280 non-zero distinct values on r % 4 == 0 -> 281 bins, sparse_rate=0.75)
        //  9..15: EFB Bundle 0 (6 disjoint SparseU8 cols, 12 bins each, 85% active -> BundledDenseU8)
        // 15..31: EFB Bundle 1 (16 disjoint SparseU8 cols, 20 bins each, 25% active -> BundledSparseU16)
        let n_cols = 31usize;

        let mut rng = Xoshiro256PlusPlus::from_seed(9090);
        let mut features = vec![0.0_f32; n_rows * n_cols];
        let mut targets_l2 = vec![0.0_f32; n_rows];
        let mut targets_bin = vec![0.0_f32; n_rows];

        let mut sparse_active_counter = 0usize;
        for r in 0..n_rows {
            let base = r * n_cols;
            // Col 0: DenseU4 (11 finite values + NaN = 12 bins)
            features[base] = if r.is_multiple_of(19) {
                f32::NAN
            } else {
                (r % 11) as f32
            };
            // Col 1: DenseU4 centered around 0.0 (-5..=6 -> default_bin == most_freq_bin == 5 > 0)
            features[base + 1] = if rng.next_f64() < 0.40 {
                0.0
            } else {
                ((r % 12) as i32 - 5) as f32
            };
            // Col 2..4: DenseU8 (64 bins)
            features[base + 2] = if r.is_multiple_of(23) {
                f32::NAN
            } else {
                (r % 63) as f32
            };
            features[base + 3] = (r % 64) as f32;
            // Col 4: DenseU16 (300 distinct values -> 300 bins <= 384)
            features[base + 4] = (r % 300) as f32;
            // Col 5: DenseU16 (419 distinct finite values + NaN -> 420 bins > 384)
            features[base + 5] = if r.is_multiple_of(29) {
                f32::NAN
            } else {
                (r % 419) as f32
            };
            // Cols 6, 7, 8: overlapping sparse cols active on `r % 5 == 0 || r % 20 == 1`
            // (25% active => sparse_rate = 0.75 >= 0.7; overlaps Bundle 0 (`r % 7 != 0`),
            // Bundle 1 (`r % 4 == 1`), AND each other so all 3 stay unbundled `SparseU8`/`SparseU16`!).
            if r.is_multiple_of(5) || r % 20 == 1 {
                let k = sparse_active_counter;
                sparse_active_counter += 1;
                features[base + 6] = ((k % 31) + 1) as f32;
                features[base + 7] = if k.is_multiple_of(15) {
                    f32::NAN
                } else {
                    ((k % 30) + 1) as f32
                };
                features[base + 8] = ((k % 280) + 1) as f32;
            }
            // Bundle 0 (cols 9..15): 6 disjoint sparse cols, active on 85% of rows (r % 7 != 0)
            if r % 7 != 0 {
                let s = r % 6;
                features[base + 9 + s] = (((r / 6) % 11) + 1) as f32;
            }
            // Bundle 1 (cols 15..31): 16 disjoint sparse cols, active on 25% of rows (r % 4 == 1)
            if r % 4 == 1 {
                let k = r / 4;
                let s = k % 16;
                features[base + 15 + s] = (((k / 16) % 19) + 1) as f32;
            }

            let v0 = if features[base].is_nan() {
                4.0
            } else {
                f64::from(features[base])
            };
            let v1 = f64::from(features[base + 1]);
            let v4 = f64::from(features[base + 4]) / 100.0;
            let v5 = if features[base + 5].is_nan() {
                -2.0
            } else {
                f64::from(features[base + 5]) / 100.0
            };
            let v8 = f64::from(features[base + 8]) / 100.0;
            let b0_sum: f64 = (9..15).map(|c| f64::from(features[base + c])).sum();
            let b1_sum: f64 = (15..31).map(|c| f64::from(features[base + c])).sum();
            let eta = 0.25 * (v0 - 5.0) - 0.3 * (v1 - 5.0) + 0.9 * (v4 - 1.5) - 0.7 * (v5 - 2.0)
                + 0.8 * v8
                + 0.15 * b0_sum
                - 0.10 * b1_sum;
            targets_l2[r] = (eta + (rng.next_f64() - 0.5) * 0.5) as f32;
            targets_bin[r] = if eta + (rng.next_f64() - 0.5) > 0.0 {
                1.0
            } else {
                0.0
            };
        }

        let kinds = vec![FeatureKind::Numerical; n_cols];
        let train_view =
            RowMajorView::try_new(&features[..train_rows * n_cols], train_rows, n_cols).unwrap();
        let test_view =
            RowMajorView::try_new(&features[train_rows * n_cols..], test_rows, n_cols).unwrap();

        let binning = BinningConfig {
            max_bin: 512,
            min_data_in_bin: 1,
            subsample_for_bin: train_rows,
            enable_efb: true,
            max_efb_conflict_rate: 0.0,
            sparse_threshold: 0.7,
        };
        let quant_det = DeterminismConfig {
            seed: 4242,
            deterministic: true,
            deterministic_row_block_size: 128,
        };
        let pool4 = ThreadPool::new(4).unwrap();
        let (dataset, mappers) =
            QuantizedDataset::from_row_major_f32(train_view, &kinds, &binning, &quant_det, &pool4)
                .unwrap();

        // Verify ALL storage variants coexist in `dataset`!
        assert!(dataset.column(0).unwrap().is_dense_u4());
        assert!(dataset.column(1).unwrap().is_dense_u4());
        assert!(dataset.column_meta(1).unwrap().most_freq_bin > 0);
        assert!(dataset.column(2).unwrap().is_dense_u8());
        assert!(dataset.column(3).unwrap().is_dense_u8());
        assert!(dataset.column(4).unwrap().is_dense_u16());
        assert!(dataset.column_meta(4).unwrap().num_bins <= 384);
        assert!(dataset.column(5).unwrap().is_dense_u16());
        assert!(dataset.column_meta(5).unwrap().num_bins > 384);
        assert!(matches!(
            dataset.column(6).unwrap(),
            FeatureColumn::SparseU8 { .. }
        ));
        assert!(matches!(
            dataset.column(7).unwrap(),
            FeatureColumn::SparseU8 { .. }
        ));
        assert!(matches!(
            dataset.column(8).unwrap(),
            FeatureColumn::SparseU16 { .. }
        ));
        assert!(dataset.num_bundles() >= 2);

        let combos = [
            (
                "LeafWise-L2",
                ObjectiveSpec::L2,
                TreeGrowthPolicy::LeafWise {
                    num_leaves: 15,
                    max_depth: Some(6),
                },
                &targets_l2[..train_rows],
            ),
            (
                "DepthWise-BinaryLogLoss",
                ObjectiveSpec::BinaryLogLoss,
                TreeGrowthPolicy::DepthWise {
                    max_depth: 4,
                    max_leaves: Some(15),
                },
                &targets_bin[..train_rows],
            ),
        ];

        for (combo_label, objective, policy, train_y) in combos {
            let mut base_cfg = BoostingConfig {
                objective,
                n_estimators: 20,
                learning_rate: 0.1,
                subsample: 0.8,
                colsample_bytree: 0.7,
                colsample_bynode: 0.8,
                binning,
                determinism: quant_det,
                ..BoostingConfig::default()
            };
            base_cfg.growth = TreeGrowthConfig {
                policy,
                min_child_samples: 5,
                min_child_weight: 1e-3,
                min_split_gain: 0.0,
            };
            base_cfg.regularization.reg_lambda = 1.0;

            let pool1 = ThreadPool::new(1).unwrap();
            let mut mode_ref_preds: Vec<(ParallelMode, Vec<f64>)> = Vec::new();
            for mode in [
                ParallelMode::ForceColWise,
                ParallelMode::ForceRowWise,
                ParallelMode::Auto,
            ] {
                let mut ref_cfg = base_cfg.clone();
                ref_cfg.parallelism = ParallelismConfig {
                    num_threads: Some(1),
                    mode,
                };
                let (ref_ens, ref_scores, ref_split, ref_gain, ref_preds) =
                    fit_workspace_and_predict(
                        &ref_cfg, &dataset, &mappers, train_y, test_view, &pool1,
                    );

                for n_threads in [2usize, 4, 8] {
                    let pool = ThreadPool::new(n_threads).unwrap();
                    let mut cfg = base_cfg.clone();
                    cfg.parallelism = ParallelismConfig {
                        num_threads: Some(n_threads),
                        mode,
                    };
                    let (ens, scores, imp_split, imp_gain, preds) = fit_workspace_and_predict(
                        &cfg, &dataset, &mappers, train_y, test_view, &pool,
                    );
                    let tag = format!("{combo_label} mode={mode:?} threads={n_threads} vs 1T");
                    assert_eq!(ens, ref_ens, "{tag}: TreeEnsemble mismatch");
                    assert_eq!(imp_split, ref_split, "{tag}: split importance mismatch");
                    assert_f64_slices_bit_exact(&imp_gain, &ref_gain, &format!("{tag} gain_imp"));
                    assert_f64_slices_bit_exact(&scores, &ref_scores, &format!("{tag} scores"));
                    assert_f64_slices_bit_exact(&preds, &ref_preds, &format!("{tag} preds"));
                }
                mode_ref_preds.push((mode, ref_preds));
            }

            let (_, ref col_preds) = mode_ref_preds[0];
            for (mode, preds) in &mode_ref_preds[1..] {
                let cross_diff = preds
                    .iter()
                    .zip(col_preds)
                    .map(|(&a, &b)| (a - b).abs())
                    .fold(0.0_f64, f64::max);
                assert!(
                    cross_diff <= 1e-12,
                    "{combo_label}: ForceColWise vs {mode:?} max_abs_diff={cross_diff:.3e}"
                );
            }
        }
    }

    // M6-T21: LPT dynamic work-stealing + O(1) sparse empty-leaf/block skip + O(1) constant-leaf
    // split skip determinism (`1T == 2T == 4T == 8T` within each parallel mode and `Unbundled ==
    // Lossless EFB` bit-exact 0-ULP within mode) across WideSparseEfb, CategoricalRich, and
    // MulticlassSoftmax.
    #[test]
    fn m6_t21_lpt_work_stealing_and_sparse_constant_leaf_skip_zero_ulp_determinism() {
        use arborsum_core::synthetic::{
            SyntheticDataset, SyntheticSpec, WorkloadKind, WorkloadScale,
        };

        // 0. Direct unit check on LPT descending ordering helper.
        let weights = [10usize, 500, 100, 500, 25, 900];
        let mut order = [0u8, 1, 2, 3, 4, 5];
        sort_lpt_order_desc(&mut order, &weights);
        assert_eq!(order, [5, 1, 3, 2, 4, 0]);

        let det = DeterminismConfig {
            seed: 6021,
            deterministic: true,
            deterministic_row_block_size: 256,
        };
        let pool1 = ThreadPool::new(1).unwrap();
        let pool2 = ThreadPool::new(2).unwrap();
        let pool4 = ThreadPool::new(4).unwrap();
        let pool8 = ThreadPool::new(8).unwrap();

        // 1. WideSparseEfb (bundled lossless EFB vs unbundled; 1T == 2T == 4T == 8T, ColWise/Auto).
        let wide = SyntheticDataset::generate(&SyntheticSpec {
            kind: WorkloadKind::WideSparseEfb,
            scale: WorkloadScale::Smoke,
            n_rows: 1_800,
            n_cols: 120,
            seed: 6021,
        })
        .unwrap();
        let train_rows = 1_500usize;
        let test_rows = wide.n_rows - train_rows;
        let train_view = RowMajorView::try_new(
            &wide.features[..train_rows * wide.n_cols],
            train_rows,
            wide.n_cols,
        )
        .unwrap();
        let test_view = RowMajorView::try_new(
            &wide.features[train_rows * wide.n_cols..],
            test_rows,
            wide.n_cols,
        )
        .unwrap();

        let binning_unbundled = BinningConfig {
            max_bin: 64,
            min_data_in_bin: 2,
            subsample_for_bin: train_rows,
            enable_efb: false,
            max_efb_conflict_rate: 0.0,
            sparse_threshold: 0.7,
        };
        let binning_efb_lossless = BinningConfig {
            enable_efb: true,
            max_efb_conflict_rate: 0.0,
            ..binning_unbundled
        };
        let (ds_unb, map_unb) = QuantizedDataset::from_row_major_f32(
            train_view,
            &wide.feature_kinds,
            &binning_unbundled,
            &det,
            &pool4,
        )
        .unwrap();
        let (ds_efb, map_efb) = QuantizedDataset::from_row_major_f32(
            train_view,
            &wide.feature_kinds,
            &binning_efb_lossless,
            &det,
            &pool4,
        )
        .unwrap();
        assert!(
            ds_efb.num_bundles() >= 2,
            "expected lossless EFB bundles on WideSparseEfb, got {}",
            ds_efb.num_bundles()
        );

        let mut wide_base = BoostingConfig {
            objective: ObjectiveSpec::L2,
            n_estimators: 12,
            learning_rate: 0.1,
            subsample: 0.85,
            colsample_bytree: 0.8,
            colsample_bynode: 0.85,
            binning: binning_unbundled,
            determinism: det,
            ..BoostingConfig::default()
        };
        wide_base.growth = TreeGrowthConfig {
            policy: TreeGrowthPolicy::LeafWise {
                num_leaves: 23,
                max_depth: Some(7),
            },
            min_child_samples: 4,
            min_child_weight: 1e-3,
            min_split_gain: 0.0,
        };
        wide_base.regularization.reg_lambda = 1.0;

        let mut wide_ref_cfg = wide_base.clone();
        wide_ref_cfg.parallelism = ParallelismConfig {
            num_threads: Some(1),
            mode: ParallelMode::ForceColWise,
        };
        let (ref_ens, ref_scores, ref_split, ref_gain, ref_preds) = fit_workspace_and_predict(
            &wide_ref_cfg,
            &ds_unb,
            &map_unb,
            &wide.targets[..train_rows],
            test_view,
            &pool1,
        );

        for (ds_label, ds, mappers, binning_cfg) in [
            ("unbundled", &ds_unb, &map_unb, binning_unbundled),
            ("efb_lossless", &ds_efb, &map_efb, binning_efb_lossless),
        ] {
            for mode in [ParallelMode::ForceColWise, ParallelMode::Auto] {
                for (n_threads, pool) in [(1usize, &pool1), (2, &pool2), (4, &pool4), (8, &pool8)] {
                    let mut cfg = wide_base.clone();
                    cfg.binning = binning_cfg;
                    cfg.parallelism = ParallelismConfig {
                        num_threads: Some(n_threads),
                        mode,
                    };
                    let (ens, scores, imp_split, imp_gain, preds) = fit_workspace_and_predict(
                        &cfg,
                        ds,
                        mappers,
                        &wide.targets[..train_rows],
                        test_view,
                        pool,
                    );
                    let tag = format!("WideSparseEfb {ds_label} {mode:?} {n_threads}T");
                    assert_eq!(ens, ref_ens, "{tag}: TreeEnsemble mismatch");
                    assert_eq!(imp_split, ref_split, "{tag}: split importance mismatch");
                    assert_f64_slices_bit_exact(&imp_gain, &ref_gain, &format!("{tag} gain"));
                    assert_f64_slices_bit_exact(&scores, &ref_scores, &format!("{tag} scores"));
                    assert_f64_slices_bit_exact(&preds, &ref_preds, &format!("{tag} preds"));
                }
            }
        }

        // 2. CategoricalRich (numerical + Fisher categoricals, 1T == 2T == 4T == 8T).
        let cat = SyntheticDataset::generate(&SyntheticSpec {
            kind: WorkloadKind::CategoricalRich,
            scale: WorkloadScale::Smoke,
            n_rows: 1_200,
            n_cols: 20,
            seed: 6022,
        })
        .unwrap();
        let cat_view = RowMajorView::try_new(&cat.features, cat.n_rows, cat.n_cols).unwrap();
        let mut cat_cfg = BoostingConfig {
            objective: ObjectiveSpec::BinaryLogLoss,
            n_estimators: 10,
            learning_rate: 0.1,
            colsample_bytree: 0.85,
            colsample_bynode: 0.85,
            determinism: det,
            ..BoostingConfig::default()
        };
        cat_cfg.growth = TreeGrowthConfig {
            policy: TreeGrowthPolicy::LeafWise {
                num_leaves: 15,
                max_depth: Some(6),
            },
            min_child_samples: 5,
            min_child_weight: 1e-3,
            min_split_gain: 0.0,
        };
        cat_cfg.parallelism = ParallelismConfig {
            num_threads: Some(1),
            mode: ParallelMode::ForceColWise,
        };
        let cat_ref = GbdtBooster::new(cat_cfg.clone())
            .unwrap()
            .fit_block_with_pool(
                cat_view.into(),
                &cat.targets,
                FitOptions::new().with_feature_kinds(&cat.feature_kinds),
                &pool1,
            )
            .unwrap();
        let cat_ref_preds = cat_ref.predict_row_major_f32(cat_view).unwrap();
        for (n_threads, pool) in [(2usize, &pool2), (4, &pool4), (8, &pool8)] {
            let mut c = cat_cfg.clone();
            c.parallelism.num_threads = Some(n_threads);
            let m = GbdtBooster::new(c)
                .unwrap()
                .fit_block_with_pool(
                    cat_view.into(),
                    &cat.targets,
                    FitOptions::new().with_feature_kinds(&cat.feature_kinds),
                    pool,
                )
                .unwrap();
            assert_eq!(
                m.ensemble(),
                cat_ref.ensemble(),
                "CategoricalRich {n_threads}T"
            );
            let preds = m.predict_row_major_f32(cat_view).unwrap();
            assert_f64_slices_bit_exact(&preds, &cat_ref_preds, &format!("CatRich {n_threads}T"));
        }

        // 3. MulticlassSoftmax (K=4, 1T == 2T == 4T == 8T).
        let mc = SyntheticDataset::generate(&SyntheticSpec {
            kind: WorkloadKind::DenseRegression,
            scale: WorkloadScale::Smoke,
            n_rows: 1_000,
            n_cols: 24,
            seed: 6023,
        })
        .unwrap();
        let mc_targets: Vec<f32> = mc
            .targets
            .iter()
            .map(|&y| {
                if y < -1.0 {
                    0.0
                } else if y < 0.0 {
                    1.0
                } else if y < 1.0 {
                    2.0
                } else {
                    3.0
                }
            })
            .collect();
        let mc_view = RowMajorView::try_new(&mc.features, mc.n_rows, mc.n_cols).unwrap();
        let mut mc_cfg = BoostingConfig {
            objective: ObjectiveSpec::MulticlassSoftmax { num_classes: 4 },
            n_estimators: 6,
            learning_rate: 0.12,
            determinism: det,
            ..BoostingConfig::default()
        };
        mc_cfg.growth.min_child_samples = 5;
        mc_cfg.parallelism = ParallelismConfig {
            num_threads: Some(1),
            mode: ParallelMode::ForceColWise,
        };
        let mc_ref = GbdtBooster::new(mc_cfg.clone())
            .unwrap()
            .fit_block_with_pool(mc_view.into(), &mc_targets, FitOptions::default(), &pool1)
            .unwrap();
        let mc_ref_preds = mc_ref.predict_row_major_f32(mc_view).unwrap();
        for (n_threads, pool) in [(2usize, &pool2), (4, &pool4), (8, &pool8)] {
            let mut c = mc_cfg.clone();
            c.parallelism.num_threads = Some(n_threads);
            let m = GbdtBooster::new(c)
                .unwrap()
                .fit_block_with_pool(mc_view.into(), &mc_targets, FitOptions::default(), pool)
                .unwrap();
            assert_eq!(m.ensemble(), mc_ref.ensemble(), "Multiclass {n_threads}T");
            let preds = m.predict_row_major_f32(mc_view).unwrap();
            assert_f64_slices_bit_exact(&preds, &mc_ref_preds, &format!("Multiclass {n_threads}T"));
        }
    }

    #[test]
    fn f64_dynamic_range_weights_deep_tree_subtraction_matches_exact_recompute() {
        let pool = ThreadPool::new(2).unwrap();
        let n_rows = 512usize;
        let n_cols = 4usize;
        let mut x = vec![0.0_f64; n_rows * n_cols];
        let mut y = vec![0.0_f64; n_rows];
        let mut w = vec![1.0_f64; n_rows];
        w[0] = 1e12_f64;
        for r in 0..n_rows {
            let f0 = ((r * 37) % 101) as f64 / 100.0;
            let f1 = ((r * 53) % 97) as f64 / 96.0;
            let f2 = ((r * 71) % 89) as f64 / 88.0;
            let f3 = ((r * 19) % 83) as f64 / 82.0;
            x[r * n_cols] = f0;
            x[r * n_cols + 1] = f1;
            x[r * n_cols + 2] = f2;
            x[r * n_cols + 3] = f3;
            y[r] = 2.0 * f0 - 1.5 * f1 + 0.8 * f2 * f3;
        }
        let view = RowMajorView::try_new(&x, n_rows, n_cols).unwrap();
        let kinds = vec![FeatureKind::Numerical; n_cols];
        let cfg = BoostingConfig::l2()
            .with_n_estimators(3)
            .with_learning_rate(0.15)
            .with_leaf_wise(63, Some(10))
            .with_min_child_samples(2)
            .with_min_child_weight(0.0)
            .with_reg_lambda(1.0)
            .with_deterministic(true)
            .with_threads(2)
            .with_grad_hess_precision(GradHessPrecision::F64);
        let (ds, mappers) = QuantizedDataset::from_block(
            view.into(),
            &kinds,
            &cfg.binning,
            &cfg.determinism,
            &pool,
        )
        .unwrap();

        let mut ws_sub = GbdtWorkspace::try_new(&cfg, &ds, &mappers, &pool).unwrap();
        let mut ws_exact = GbdtWorkspace::try_new(&cfg, &ds, &mappers, &pool).unwrap();
        ws_exact.set_max_sub_depth(0);

        // Verify zero double-allocation in arena and workspace under GradHessPrecision::F64.
        assert!(ws_sub.arena.ordered_grads.as_slice().is_empty());
        assert_eq!(ws_sub.arena.ordered_grads_f64.as_slice().len(), n_rows);
        assert!(ws_sub.grads.as_slice().is_empty());
        assert_eq!(ws_sub.grads_f64.as_slice().len(), n_rows);

        let targets = TrainingTargets::new_f64(&y).with_weights_f64(&w);
        let b1 = ws_sub
            .init_scores_from_targets(&targets, None, &pool)
            .unwrap();
        let b2 = ws_exact
            .init_scores_from_targets(&targets, None, &pool)
            .unwrap();
        assert_eq!(b1.to_bits(), b2.to_bits());

        let mut buf_sub = ws_sub.allocate_tree_buffer();
        let mut buf_exact = ws_exact.allocate_tree_buffer();
        let mut trees_sub = Vec::new();
        let mut trees_exact = Vec::new();
        for iter in 0..3 {
            let t_sub = ws_sub
                .build_next_tree(iter, 0, &ds, &mappers, &targets, &pool, &mut buf_sub)
                .unwrap();
            let t_exact = ws_exact
                .build_next_tree(iter, 0, &ds, &mappers, &targets, &pool, &mut buf_exact)
                .unwrap();
            assert!(t_sub.max_depth() >= 5, "expected deep tree");
            assert!(
                t_sub.stats().unwrap().iter().all(|s| s.sum_hess.is_finite()
                    && s.sum_hess >= 0.0
                    && s.base_value.is_finite()),
                "non-finite or negative Hessian in F64 outlier subtraction tree at iter {iter}"
            );
            trees_sub.push(t_sub);
            trees_exact.push(t_exact);
        }

        let ens_sub = arborsum_core::tree::TreeEnsemble::try_new(
            n_cols,
            vec![b1],
            arborsum_core::tree::PostTransform::Identity,
            trees_sub,
        )
        .unwrap();
        let ens_exact = arborsum_core::tree::TreeEnsemble::try_new(
            n_cols,
            vec![b2],
            arborsum_core::tree::PostTransform::Identity,
            trees_exact,
        )
        .unwrap();
        let mut pred_sub = vec![0.0_f64; n_rows];
        let mut pred_exact = vec![0.0_f64; n_rows];
        ens_sub
            .predict_row_major_f64_into(view, false, &mut pred_sub, &pool)
            .unwrap();
        ens_exact
            .predict_row_major_f64_into(view, false, &mut pred_exact, &pool)
            .unwrap();
        for (r, (&a, &b)) in pred_sub.iter().zip(&pred_exact).enumerate() {
            assert!(
                a.is_finite() && b.is_finite(),
                "non-finite prediction at row {r}"
            );
            let diff = (a - b).abs();
            assert!(
                diff <= 1e-11,
                "F64 outlier-weight subtraction drift {diff:.3e} exceeds 1e-11 at row {r} (sub={a}, exact={b})"
            );
        }
    }

    #[test]
    fn dart_direct_workspace_call_past_n_estimators_returns_err_without_panic() {
        let pool = ThreadPool::new(1).unwrap();
        let n_rows = 64usize;
        let n_cols = 4usize;
        let x: Vec<f32> = (0..n_rows * n_cols)
            .map(|i| ((i * 17 + 3) % 29) as f32 * 0.1)
            .collect();
        let y: Vec<f32> = (0..n_rows).map(|r| (r as f32) * 0.25 - 4.0).collect();

        let cfg = BoostingConfig::l2()
            .with_n_estimators(3)
            .with_threads(1)
            .with_dart(
                DartConfig::new()
                    .with_drop_rate(0.9)
                    .with_uniform_drop(true)
                    .with_drop_seed(7),
            );
        let view = RowMajorView::try_new(&x, n_rows, n_cols).unwrap();
        let (ds, mappers) = QuantizedDataset::from_row_major_f32(
            view,
            &vec![FeatureKind::Numerical; n_cols],
            &cfg.binning,
            &cfg.determinism,
            &pool,
        )
        .unwrap();
        let targets = TrainingTargets::new(&y);
        let mut ws = GbdtWorkspace::try_new(&cfg, &ds, &mappers, &pool).unwrap();
        let _init = ws.init_scores_from_targets(&targets, None, &pool).unwrap();
        let mut buf = ws.allocate_tree_buffer();

        // Build all 3 configured DART iterations cleanly.
        for iter in 0..3 {
            ws.build_next_tree_into_buffer(iter, 0, &ds, &mappers, &targets, &pool, &mut buf)
                .unwrap();
        }

        // Direct call past configured n_estimators must return a structured Err, never panic.
        let err = ws
            .build_next_tree_into_buffer(3, 0, &ds, &mappers, &targets, &pool, &mut buf)
            .unwrap_err();
        assert!(
            matches!(
                err,
                ArborError::InvalidData {
                    context: "GbdtWorkspace::select_dart_dropped_iters",
                    ..
                }
            ),
            "expected structured InvalidData from select_dart_dropped_iters, got {err:?}"
        );
    }

    #[test]
    fn estimate_quantized_training_memory_accounts_for_active_efb_bundles() {
        use arborsum_core::dataset::{
            ColumnChunkWriter, EfbSpec, FeatureColumnMeta, build_efb_bundles,
        };

        let pool = ThreadPool::new(1).unwrap();
        // `n_rows = 4_200 >= ROW_WISE_AUTO_MIN_ROWS` with `1` execution group (<= 24) and
        // `320 * 20 = 6,400 B <= 256 KiB` -> `auto_row_wise_family == true` so `ParallelMode::Auto`
        // allocates `col_block_hist`/`col_block_counts` of span `320` under `deterministic = true`.
        let n_rows = 4_200usize;
        // Two mutually exclusive sparse columns, each with 150 bins (<= 256 individually),
        // bundled into a single EFB bundle with 1 + 149 + 149 = 299 total_bins (> 256)
        // and contiguous ExecGroupSpan::slot_len = 160 + 160 = 320 (vs single-feature 160).
        let meta = FeatureColumnMeta {
            kind: FeatureKind::Numerical,
            num_bins: 150,
            default_bin: 0,
            most_freq_bin: 0,
            missing_bin: None,
            has_missing: false,
            is_trivial: false,
            sparse_rate: 0.99,
        };
        let mut w0 = ColumnChunkWriter::try_new_for_meta(n_rows, &meta, 0.7).unwrap();
        let mut w1 = ColumnChunkWriter::try_new_for_meta(n_rows, &meta, 0.7).unwrap();
        let entries0: Vec<(u32, u16)> = (0..10u32).map(|i| (i * 2, 1 + (i as u16) * 14)).collect();
        let entries1: Vec<(u32, u16)> = (0..10u32)
            .map(|i| (i * 2 + 1, 1 + (i as u16) * 14))
            .collect();
        w0.extend_non_default(&entries0).unwrap();
        w1.extend_non_default(&entries1).unwrap();
        let col0 = w0.finish().unwrap();
        let col1 = w1.finish().unwrap();

        let efb_set = build_efb_bundles(
            n_rows,
            &[col0.clone(), col1.clone()],
            &[meta, meta],
            EfbSpec {
                max_conflict_rate: 0.0,
                sparse_threshold: 0.7,
                max_bundle_bins: 512,
            },
            &pool,
        )
        .unwrap();
        assert_eq!(efb_set.bundles.len(), 1);
        assert_eq!(efb_set.bundles[0].total_bins(), 299);

        let ds = QuantizedDataset::try_new_with_bundles(
            n_rows,
            vec![col0, col1],
            vec![meta, meta],
            efb_set.bundles,
        )
        .unwrap();
        assert_eq!(ds.num_bundles(), 1);
        assert_eq!(ds.execution_groups().len(), 1);

        let bin_elem_bytes = core::mem::size_of::<HistBin>() + core::mem::size_of::<u32>();

        // 1. Narrow high-row `Auto` (`auto_row_wise_family == true`):
        //    - `RowMajorMultiValBin` uses u16 (2 B/cell) because bundle.total_bins() == 299 > 256.
        //    - Deterministic `col_block_hist`/`col_block_counts` per thread matches the bundle's
        //      contiguous ExecGroupSpan::slot_len (`160 + 160 = 320`), not single-feature `160`.
        let cfg_det_auto = BoostingConfig::l2()
            .with_threads(4)
            .with_parallel_mode(ParallelMode::Auto)
            .with_deterministic(true);
        let cfg_nondet_auto = cfg_det_auto.clone().with_deterministic(false);
        let est_auto_det = estimate_quantized_training_memory(&ds, &cfg_det_auto).unwrap();
        let est_auto_nondet = estimate_quantized_training_memory(&ds, &cfg_nondet_auto).unwrap();
        assert_eq!(est_auto_det.row_major_bin_bytes, 2 * n_rows + 16);
        assert_eq!(
            est_auto_det.histogram_pool_bytes - est_auto_nondet.histogram_pool_bytes,
            4 * bin_elem_bytes * 320
        );

        // 2. `ForceRowWise` and `ForceColWise` prune `col_block_hist`/`col_block_counts` (`0 B`
        //    extra histogram scratch under `deterministic = true`).
        let cfg_det_row = cfg_det_auto
            .clone()
            .with_parallel_mode(ParallelMode::ForceRowWise);
        let cfg_nondet_row = cfg_det_row.clone().with_deterministic(false);
        let est_row_det = estimate_quantized_training_memory(&ds, &cfg_det_row).unwrap();
        let est_row_nondet = estimate_quantized_training_memory(&ds, &cfg_nondet_row).unwrap();
        assert_eq!(est_row_det.row_major_bin_bytes, 2 * n_rows + 16);
        assert_eq!(
            est_row_det.histogram_pool_bytes,
            est_row_nondet.histogram_pool_bytes
        );

        let cfg_det_col = cfg_det_auto
            .clone()
            .with_parallel_mode(ParallelMode::ForceColWise);
        let cfg_nondet_col = cfg_det_col.clone().with_deterministic(false);
        let est_col_det = estimate_quantized_training_memory(&ds, &cfg_det_col).unwrap();
        let est_col_nondet = estimate_quantized_training_memory(&ds, &cfg_nondet_col).unwrap();
        assert_eq!(est_col_det.row_major_bin_bytes, 0);
        assert_eq!(
            est_col_det.histogram_pool_bytes,
            est_col_nondet.histogram_pool_bytes
        );
    }

    #[test]
    fn auto_narrow_per_leaf_switching_and_parallel_inbag_score_slabs_zero_ulp_1t_eq_nt() {
        // `n_rows = 9_000 >= PARALLEL_INBAG_SCORE_MIN_ROWS (8_192)` and `>= ROW_WISE_AUTO_MIN_ROWS`
        // with `n_cols = 8 <= ROW_WISE_MAX_AUTO_GROUPS`: exercises BOTH
        // 1. Cut 1 narrow high-row `Auto` (`auto_row_wise_family == true`) per-leaf switching
        //    (`1T` pure 1-buf ColWise == `4T` mixed RowWise/ColWise at 0 ULP!), AND
        // 2. Cut 4b parallel 64B-slab-disjoint in-bag `accumulate_current_tree_into_scores`
        //    for both `k == 1` (L2) and `k == 4` (MulticlassSoftmax).
        let n_rows = 9_000usize;
        let n_cols = 8usize;
        let mut rng = Xoshiro256PlusPlus::from_seed(0xC074_004B);
        let mut x = vec![0.0_f32; n_rows * n_cols];
        let mut y_l2 = vec![0.0_f32; n_rows];
        let mut y_mc = vec![0.0_f32; n_rows];
        for r in 0..n_rows {
            let mut s = 0.0_f64;
            for c in 0..n_cols {
                let v = (rng.next_f64() * 4.0 - 2.0) as f32;
                x[r * n_cols + c] = v;
                s += f64::from(v) * if c % 2 == 0 { 0.4 } else { -0.3 };
            }
            y_l2[r] = s as f32;
            y_mc[r] = if s < -0.6 {
                0.0
            } else if s < 0.0 {
                1.0
            } else if s < 0.6 {
                2.0
            } else {
                3.0
            };
        }
        let view = RowMajorView::try_new(&x, n_rows, n_cols).unwrap();
        let kinds = vec![FeatureKind::Numerical; n_cols];
        let pool1 = ThreadPool::new(1).unwrap();
        let pool4 = ThreadPool::new(4).unwrap();
        let det = DeterminismConfig {
            seed: 4444,
            deterministic: true,
            deterministic_row_block_size: 2048,
        };
        let (qds, mappers) = QuantizedDataset::from_row_major_f32(
            view,
            &kinds,
            &BinningConfig::default(),
            &det,
            &pool4,
        )
        .unwrap();

        for (label, obj, y) in [
            ("L2-k1", ObjectiveSpec::L2, &y_l2[..]),
            (
                "Softmax-k4",
                ObjectiveSpec::MulticlassSoftmax { num_classes: 4 },
                &y_mc[..],
            ),
        ] {
            for mode in [
                ParallelMode::Auto,
                ParallelMode::ForceColWise,
                ParallelMode::ForceRowWise,
            ] {
                let make_cfg = |threads: usize| {
                    let mut c = BoostingConfig::default()
                        .with_objective(obj.clone())
                        .with_n_estimators(4)
                        .with_learning_rate(0.15)
                        .with_leaf_wise(15, Some(5))
                        .with_min_child_samples(20)
                        .with_reg_lambda(1.0)
                        .with_threads(threads)
                        .with_parallel_mode(mode)
                        .with_deterministic(true);
                    c.determinism = det;
                    c
                };
                let m1 = GbdtBooster::new(make_cfg(1))
                    .unwrap()
                    .fit_quantized_with_pool(&qds, &mappers, y, FitOptions::default(), &pool1)
                    .unwrap();
                let m4 = GbdtBooster::new(make_cfg(4))
                    .unwrap()
                    .fit_quantized_with_pool(&qds, &mappers, y, FitOptions::default(), &pool4)
                    .unwrap();
                assert_eq!(m1.ensemble(), m4.ensemble(), "{label} {mode:?}: 1T != 4T");
                let p1 = m1.predict_row_major_f32(view).unwrap();
                let p4 = m4.predict_row_major_f32(view).unwrap();
                assert_f64_slices_bit_exact(&p4, &p1, &format!("{label} {mode:?} 1T vs 4T preds"));
            }
        }
    }

    #[test]
    fn fused_subtract_dual_split_matches_recompute_and_1t_eq_4t_with_cat_colsample_interactions() {
        let n_rows = 480usize;
        let n_cols = 12usize;
        let mut x = vec![0.0_f32; n_rows * n_cols];
        let mut y = vec![0.0_f32; n_rows];
        let mut w = vec![1.0_f64; n_rows];
        let mut rng = Xoshiro256PlusPlus::from_seed(0xF05E_D5B1_7777);

        let feature_kinds: Vec<FeatureKind> = (0..n_cols)
            .map(|c| {
                if c % 3 == 0 {
                    FeatureKind::Categorical { cardinality: 8 }
                } else {
                    FeatureKind::Numerical
                }
            })
            .collect();

        for r in 0..n_rows {
            let mut target = 0.0_f64;
            for (c, kind) in feature_kinds.iter().enumerate() {
                let val = match kind {
                    FeatureKind::Categorical { cardinality } => {
                        let cat = (rng.next_u64() % u64::from(*cardinality)) as u32;
                        if cat % 2 == 1 {
                            target += 1.2 * ((c as f64) * 0.1 + 1.0);
                        }
                        cat as f32
                    }
                    FeatureKind::Numerical => {
                        let v = (rng.next_f64() - 0.5) * 4.0;
                        target += v * if c % 2 == 0 { 0.8 } else { -0.6 };
                        v as f32
                    }
                };
                x[r * n_cols + c] = val;
            }
            y[r] = target as f32;
            // Inject extreme sample weight outliers to trigger `NeedsRecompute` inside fused epoch.
            if r == 7 || r == 113 {
                w[r] = 1e12;
            }
        }

        let pool1 = ThreadPool::new(1).unwrap();
        let pool4 = ThreadPool::new(4).unwrap();
        let det = DeterminismConfig {
            seed: 4242,
            deterministic: true,
            deterministic_row_block_size: 64,
        };
        let binning = BinningConfig::default();
        let view = RowMajorView::try_new(&x, n_rows, n_cols).unwrap();
        let (ds, mappers) =
            QuantizedDataset::from_row_major_f32(view, &feature_kinds, &binning, &det, &pool4)
                .unwrap();

        let make_cfg = |threads: usize| {
            let mut cfg = BoostingConfig::l2()
                .with_n_estimators(10)
                .with_learning_rate(0.15)
                .with_leaf_wise(16, Some(6))
                .with_min_child_samples(4)
                .with_reg_lambda(1.0)
                .with_threads(threads)
                .with_parallel_mode(ParallelMode::ForceColWise)
                .with_deterministic(true)
                .with_seed(4242);
            cfg.colsample_bytree = 0.85;
            cfg.colsample_bynode = 0.75;
            cfg.subsample = 0.85;
            cfg.determinism.deterministic_row_block_size = 64;
            cfg.interaction_constraints =
                Some(vec![vec![0, 1, 2, 3, 4, 5], vec![6, 7, 8, 9, 10, 11]]);
            cfg
        };

        let targets = TrainingTargets::new(&y).with_weights_f64(&w);

        let build_trees = |threads: usize, max_sub_depth: u8, pool: &ThreadPool| {
            let cfg = make_cfg(threads);
            let mut ws = GbdtWorkspace::try_new(&cfg, &ds, &mappers, pool).unwrap();
            ws.set_max_sub_depth(max_sub_depth);
            ws.init_scores_from_targets(&targets, None, pool).unwrap();
            let mut buf = ws.allocate_tree_buffer();
            let mut trees = Vec::with_capacity(cfg.n_estimators as usize);
            for iter in 0..cfg.n_estimators as usize {
                let tree = ws
                    .build_next_tree(iter, 0, &ds, &mappers, &targets, pool, &mut buf)
                    .unwrap();
                trees.push(tree);
            }
            (trees, ws.scores().to_vec())
        };

        let (trees_1t_sub, scores_1t_sub) = build_trees(1, 8, &pool1);
        let (trees_4t_sub, scores_4t_sub) = build_trees(4, 8, &pool4);
        let (trees_4t_recomp, scores_4t_recomp) = build_trees(4, 0, &pool4);

        // 0-ULP 1T == 4T identity across fused subtraction + categorical + colsample_bynode + interactions.
        assert_eq!(trees_1t_sub, trees_4t_sub);
        for (i, (&a, &b)) in scores_1t_sub.iter().zip(&scores_4t_sub).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "1T vs 4T score mismatch at row {i}: {a} vs {b}"
            );
        }

        // Numerical parity between fused guarded subtraction (`max_sub_depth=8`) and exact recompute (`0`)
        // even under `1e12` outlier weights!
        let max_score_diff = scores_4t_sub
            .iter()
            .zip(&scores_4t_recomp)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_score_diff < 1e-9,
            "fused subtraction vs exact recompute diverged by {max_score_diff} (trees_sub={}, trees_recomp={})",
            trees_4t_sub.len(),
            trees_4t_recomp.len()
        );
    }

    #[test]
    fn fast_max_delta_step_numerical_split_matches_general_oracle_zero_ulp() {
        let mut rng = Xoshiro256PlusPlus::from_seed(0x9015_5011_4847);
        let bin_counts = [2u16, 3, 4, 5, 6, 7, 8, 9, 15, 16, 63, 255];
        let scales = [1e-50_f64, 1e-9, 1.0, 1e8, 1e13];
        let steps = [0.05_f64, 0.7, 5.0];
        let lambdas = [0.0_f64, 1.0];

        for &nb in &bin_counts {
            for &scale in &scales {
                for &step in &steps {
                    for &lambda in &lambdas {
                        let n_bins = usize::from(nb);
                        let mut hist = vec![HistBin::zero(); n_bins];
                        let mut counts = vec![0u32; n_bins];
                        let mut parent_sum = HistBin::zero();
                        let mut parent_count = 0u32;

                        for b in 0..n_bins {
                            // Leave some empty bins to test batching across sparse gaps.
                            if n_bins > 4 && b % 5 == 2 {
                                continue;
                            }
                            let c = 1 + (rng.next_u64() % 12) as u32;
                            let g = match b % 6 {
                                0 => -0.0,
                                1 => 0.0,
                                2 if b == 2 && scale == 1.0 => 1.0e12,
                                3 if b == 3 && scale == 1.0 => -1.0e12,
                                _ => (rng.next_f64() * 10.0 - 5.0) * scale,
                            };
                            let h = (0.1 + rng.next_f64() * 4.0) * scale;
                            hist[b] = HistBin {
                                sum_grad: g,
                                sum_hess: h,
                            };
                            counts[b] = c;
                            parent_sum.add_assign(hist[b]);
                            parent_count += c;
                        }

                        let meta = FeatureColumnMeta {
                            kind: FeatureKind::Numerical,
                            num_bins: nb,
                            has_missing: false,
                            missing_bin: None,
                            most_freq_bin: 0,
                            default_bin: 0,
                            sparse_rate: 0.0,
                            is_trivial: false,
                        };
                        let growth = TreeGrowthConfig {
                            policy: TreeGrowthPolicy::LeafWise {
                                num_leaves: 31,
                                max_depth: None,
                            },
                            min_child_samples: 1,
                            min_child_weight: 0.0,
                            min_split_gain: 0.0,
                        };
                        let reg = RegularizationConfig {
                            reg_lambda: lambda,
                            reg_alpha: 0.0,
                            max_delta_step: Some(step),
                            path_smooth: 0.0,
                            ..RegularizationConfig::default()
                        };
                        let parent_weight = compute_leaf_weight_with_bounds(
                            parent_sum,
                            parent_count,
                            &reg,
                            None,
                            MonotoneBounds::UNCONSTRAINED,
                        );

                        let fast = evaluate_numerical_feature_split_fast_max_delta_step(
                            3,
                            &meta,
                            &hist,
                            &counts,
                            parent_sum,
                            parent_count,
                            parent_weight,
                            &growth,
                            &reg,
                            step,
                        );
                        let general = evaluate_numerical_feature_split_with_bounds(
                            3,
                            &meta,
                            &hist,
                            &counts,
                            parent_sum,
                            parent_count,
                            parent_weight,
                            &growth,
                            &reg,
                            0,
                            MonotoneBounds::UNCONSTRAINED,
                        );

                        match (fast, general) {
                            (None, None) => {}
                            (Some(a), Some(b)) => {
                                assert_eq!(a.feature, b.feature);
                                assert_eq!(a.threshold_bin, b.threshold_bin);
                                assert_eq!(a.default_left, b.default_left);
                                assert_eq!(a.left_count, b.left_count);
                                assert_eq!(a.right_count, b.right_count);
                                assert_eq!(
                                    a.gain.to_bits(),
                                    b.gain.to_bits(),
                                    "gain 0-ULP mismatch nb={nb} scale={scale:e} step={step} lambda={lambda}: {} vs {}",
                                    a.gain,
                                    b.gain
                                );
                                assert_eq!(a.left_weight.to_bits(), b.left_weight.to_bits());
                                assert_eq!(a.right_weight.to_bits(), b.right_weight.to_bits());
                                assert_eq!(
                                    a.left_sum.sum_grad.to_bits(),
                                    b.left_sum.sum_grad.to_bits()
                                );
                                assert_eq!(
                                    a.left_sum.sum_hess.to_bits(),
                                    b.left_sum.sum_hess.to_bits()
                                );
                                assert_eq!(
                                    a.right_sum.sum_grad.to_bits(),
                                    b.right_sum.sum_grad.to_bits()
                                );
                                assert_eq!(
                                    a.right_sum.sum_hess.to_bits(),
                                    b.right_sum.sum_hess.to_bits()
                                );
                            }
                            (a, b) => panic!(
                                "Some/None mismatch nb={nb} scale={scale:e} step={step} lambda={lambda}: fast={a:?} general={b:?}"
                            ),
                        }
                    }
                }
            }
        }
    }
}
