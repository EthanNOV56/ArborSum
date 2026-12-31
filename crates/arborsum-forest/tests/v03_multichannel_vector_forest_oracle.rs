//! Tier-A & Tier-B independent oracle verification suite for multi-channel (`C >= 1`) &
//! vector-leaf (`leaf_vector_dim >= 1`) custom forests (`MultiChannelCustomForestBuilder`,
//! `FittedMultiChannelCustomForest`, `MultiChannelCustomForestWorkspace`).
//!
//! Covers:
//! - **B1:** Node-dependent `IS_NODE_INVARIANT = false` (fail-closed default) multi-channel
//!   splitting + vector-leaf estimation vs. standalone brute-force recursive oracle (zero
//!   histograms, zero EFB, zero subtraction), plus anti-corruption check.
//! - **B2:** Node-invariant `IS_NODE_INVARIANT = true` subtraction parity vs. `false` direct
//!   rebuild across `C in {1, 2, 5, 17, 64}`, `F32`/`F64`, `All`/`Sqrt`, and forced `2^20`
//!   single-channel cancellation recompute mid-tree.
//! - **B3:** Bit-exact `0`-ULP `1T == 4T` determinism on `FlatTree` nodes, `FlatTree::leaf_values`
//!   slabs, `predict_block`, `predict_quantized`, `oob_predictions`, `oob_counts`, and
//!   `kernel_weights_block`.
//! - **B4:** Vector-leaf cold slab (`dim in {1, 2, 5, 16}`), manual per-tree traversal oracle,
//!   `RowMajor == ColMajor == Csr == Quantized` (`0` ULP), `seq == 1T == 4T`, `.arbor` v3 &
//!   JSON v3 round-trip (`0` ULP), and `SparseKernelWeights` row-sum `== 1.0`.
//! - **B5:** Honest $I_1$/$I_2$ leaf estimation, reverse post-order empty-$I_2$ pruning, zero
//!   $I_1$ target leakage into terminal leaf estimates, and degenerate zero-weight $I_2$ root
//!   stump guard.
//! - **B6:** Vector OOB (`n_rows * dim`) `0`-ULP manual oracle across `1T == 4T`, `Clustered` /
//!   `Stratified` / `paired_group_size` / external `TreeSampleSplit`, `oob_counts == 0` -> `NaN`,
//!   and upfront rejection of full without-replacement OOB.
//! - **B7:** Scale equivariance (`1e-50..1e13`) under default `GradHessPrecision::F64`,
//!   deterministic `(score DESC, feature ASC, threshold_bin ASC, default_left DESC)` tie-breaking,
//!   and lowest-`tree_idx` error propagation across `Rule`, `Relabeler`, and `Estimator`.
//! - **B8:** `32 MiB`/worker histogram-pool cap fallback (`histogram_slot_cap() == 0`) parity
//!   (CountingAllocator `== 0` check lives in dedicated single-test binary `zero_alloc_forest.rs`).

#![forbid(unsafe_code)]

use core::convert::Infallible;
use std::collections::HashSet;

use arborsum_core::{
    ArborError, BinMappers, BinningConfig, ColMajorView, CsrMatrix, CsrView, DeterminismConfig,
    FeatureKind, GradHessPrecision, QuantizedDataset, RowBlockView, RowMajorView, ThreadPool,
    TreeEnsemble, WeightSlice, Xoshiro256PlusPlus,
};
use arborsum_forest::{
    FittedMultiChannelCustomForest, HistogramSplitChoice, HistogramSplitKind, HonestConfig,
    IdentityLeafMeanEstimator, LeafEstimationContext, LeafValueEstimator, MaxFeatures,
    MultiChannelCustomFitError, MultiChannelCustomForestBuilder, MultiChannelCustomForestWorkspace,
    MultiChannelFeatureHistogramView, MultiChannelHistogramNodeContext,
    MultiChannelHistogramSplitRule, MultiChannelNodeRelabeler, NodeSplitContext, SamplingStrategy,
    SubsampleSpec, TreeSamplePlan, TreeSampleSplit, WeightedTargetsRelabeler, bitset_contains,
};

/// Multi-channel variance-reduction split rule over `C = D + 1` channels:
/// channels `0..D` carry weighted centered targets `sum_i w_i * z_{i, d}`, and channel `D`
/// carries sample weight `sum_i w_i`.
///
/// Supports both numerical prefix scans (testing both `default_left = true/false` when missing
/// values are present) and exact exhaustive binary partitions for low-cardinality categoricals.
#[derive(Clone, Copy, Debug)]
struct MultiDimVarianceSplitRule {
    score_dims: usize,
    weight_channel: usize,
}

impl MultiDimVarianceSplitRule {
    fn new(score_dims: usize, weight_channel: usize) -> Self {
        Self {
            score_dims,
            weight_channel,
        }
    }

    #[inline]
    fn eval_split_score(&self, left_sums: &[f64], parent_sums: &[f64]) -> Option<f64> {
        let wp = parent_sums[self.weight_channel];
        let wl = left_sums[self.weight_channel];
        let wr = wp - wl;
        if wp <= 0.0 || wl <= 0.0 || wr <= 0.0 {
            return None;
        }
        let mut diff_sq = 0.0_f64;
        for d in 0..self.score_dims {
            let sl = left_sums[d];
            let sr = parent_sums[d] - sl;
            let mu_l = sl / wl;
            let mu_r = sr / wr;
            let delta = mu_l - mu_r;
            diff_sq += delta * delta;
        }
        let score = ((wl * wr) / wp) * diff_sq;
        if score.is_finite() && score > 1e-18 {
            Some(score)
        } else {
            None
        }
    }
}

impl MultiChannelHistogramSplitRule<()> for MultiDimVarianceSplitRule {
    type Scratch = Vec<f64>;
    type Error = Infallible;

    fn make_scratch(
        &self,
        _max_bins: usize,
        num_channels: usize,
    ) -> Result<Self::Scratch, Self::Error> {
        Ok(vec![0.0_f64; num_channels])
    }

    fn score_histogram(
        &self,
        node: &MultiChannelHistogramNodeContext<'_>,
        feature: &MultiChannelFeatureHistogramView<'_>,
        _ctx: &(),
        cat_bitset_out: &mut [u64],
        scratch: &mut Self::Scratch,
    ) -> Result<Option<HistogramSplitChoice>, Self::Error> {
        let c = feature.num_channels;
        let k_fin = usize::from(feature.meta.num_non_missing_bins());
        let miss_bin = feature
            .meta
            .missing_bin
            .filter(|_| feature.meta.has_missing);
        let miss_cnt = miss_bin.map_or(0u32, |mb| feature.counts[usize::from(mb)]);
        let tot_cnt = node.sample_count;
        let min_leaf = node.min_samples_leaf;

        match feature.meta.kind {
            FeatureKind::Numerical => {
                scratch[..c].fill(0.0);
                let mut fin_l_cnt = 0u32;
                let mut best: Option<HistogramSplitChoice> = None;

                let consider = |best: &mut Option<HistogramSplitChoice>,
                                tb: u16,
                                dl: Option<bool>,
                                score: f64| {
                    let replace = match *best {
                        None => true,
                        Some(prev) => {
                            if score != prev.score {
                                score > prev.score
                            } else {
                                let prev_tb = match prev.kind {
                                    HistogramSplitKind::Numerical { threshold_bin } => {
                                        threshold_bin
                                    }
                                    HistogramSplitKind::Categorical { .. } => u16::MAX,
                                };
                                if tb != prev_tb {
                                    tb < prev_tb
                                } else {
                                    dl.unwrap_or(false) && !prev.default_left.unwrap_or(false)
                                }
                            }
                        }
                    };
                    if replace {
                        *best = Some(HistogramSplitChoice {
                            kind: HistogramSplitKind::Numerical { threshold_bin: tb },
                            default_left: dl,
                            score,
                        });
                    }
                };

                for b in 0..k_fin {
                    let cnt_b = feature.counts[b];
                    if cnt_b > 0 {
                        let bs = feature.bin_sums(b);
                        for ch in 0..c {
                            scratch[ch] += bs[ch];
                        }
                        fin_l_cnt += cnt_b;
                    }
                    if b + 1 >= k_fin && miss_cnt == 0 {
                        continue;
                    }
                    if miss_cnt == 0 {
                        let r_cnt = tot_cnt.saturating_sub(fin_l_cnt);
                        if fin_l_cnt >= min_leaf
                            && r_cnt >= min_leaf
                            && let Some(score) =
                                self.eval_split_score(&scratch[..c], node.node_sums)
                        {
                            consider(&mut best, b as u16, None, score);
                        }
                    } else {
                        let mb = usize::from(miss_bin.unwrap());
                        let mb_sums = feature.bin_sums(mb);
                        // Option 1: missing goes right (`default_left = false`)
                        let r_cnt_dr = tot_cnt.saturating_sub(fin_l_cnt);
                        if fin_l_cnt >= min_leaf
                            && r_cnt_dr >= min_leaf
                            && let Some(score) =
                                self.eval_split_score(&scratch[..c], node.node_sums)
                        {
                            consider(&mut best, b as u16, Some(false), score);
                        }
                        // Option 2: missing goes left (`default_left = true`)
                        let l_cnt_dl = fin_l_cnt + miss_cnt;
                        let r_cnt_dl = tot_cnt.saturating_sub(l_cnt_dl);
                        if b + 1 < k_fin && l_cnt_dl >= min_leaf && r_cnt_dl >= min_leaf {
                            let mut left_with_miss = [0.0_f64; 128];
                            let use_stack = c <= left_with_miss.len();
                            if use_stack {
                                for ch in 0..c {
                                    left_with_miss[ch] = scratch[ch] + mb_sums[ch];
                                }
                                if let Some(score) =
                                    self.eval_split_score(&left_with_miss[..c], node.node_sums)
                                {
                                    consider(&mut best, b as u16, Some(true), score);
                                }
                            }
                        }
                    }
                }
                Ok(best)
            }
            FeatureKind::Categorical { .. } => {
                // Exhaustive subset enumeration for small categorical cardinality (`k_fin <= 10`).
                if !(2..=10).contains(&k_fin) {
                    return Ok(None);
                }
                let req_words = k_fin.div_ceil(64).max(1);
                let mut best_score = 0.0_f64;
                let mut best_mask = 0u64;
                let mut best_dl: Option<bool> = None;
                let mut found = false;
                let max_mask = (1u64 << k_fin) - 1;
                for mask in 1..max_mask {
                    if miss_cnt == 0 && (mask & 1) == 0 {
                        // Canonical symmetry breaking when no missing values exist.
                        continue;
                    }
                    scratch[..c].fill(0.0);
                    let mut l_cnt = 0u32;
                    for b in 0..k_fin {
                        if (mask >> b) & 1 != 0 && feature.counts[b] > 0 {
                            l_cnt += feature.counts[b];
                            let bs = feature.bin_sums(b);
                            for ch in 0..c {
                                scratch[ch] += bs[ch];
                            }
                        }
                    }
                    if miss_cnt == 0 {
                        let r_cnt = tot_cnt.saturating_sub(l_cnt);
                        if l_cnt >= min_leaf
                            && r_cnt >= min_leaf
                            && let Some(score) =
                                self.eval_split_score(&scratch[..c], node.node_sums)
                            && (!found
                                || score > best_score
                                || (score == best_score && mask < best_mask))
                        {
                            found = true;
                            best_score = score;
                            best_mask = mask;
                            best_dl = None;
                        }
                    } else {
                        let r_cnt_dr = tot_cnt.saturating_sub(l_cnt);
                        if l_cnt >= min_leaf
                            && r_cnt_dr >= min_leaf
                            && let Some(score) =
                                self.eval_split_score(&scratch[..c], node.node_sums)
                            && (!found
                                || score > best_score
                                || (score == best_score && mask < best_mask))
                        {
                            found = true;
                            best_score = score;
                            best_mask = mask;
                            best_dl = Some(false);
                        }
                    }
                }
                if found {
                    cat_bitset_out[..req_words].fill(0);
                    cat_bitset_out[0] = best_mask;
                    Ok(Some(HistogramSplitChoice {
                        kind: HistogramSplitKind::Categorical {
                            cat_words: req_words as u16,
                        },
                        default_left: best_dl,
                        score: best_score,
                    }))
                } else {
                    Ok(None)
                }
            }
        }
    }
}

/// Generates a rich mixed-feature dataset (dense numerical, sparse numerical, EFB-eligible
/// mutually exclusive sparse binary indicators, categorical, and missing `NaN` values) plus
/// multi-dimensional targets `y` of shape `(n_rows, dim)`.
fn make_mixed_vector_dataset(
    n_rows: usize,
    target_dim: usize,
    seed: u64,
) -> (Vec<f32>, Vec<FeatureKind>, Vec<f64>) {
    let n_cols = 8usize;
    let mut rng = Xoshiro256PlusPlus::from_seed(seed);
    let mut x = vec![0.0_f32; n_rows * n_cols];
    let mut y = vec![0.0_f64; n_rows * target_dim];
    let kinds = vec![
        FeatureKind::Numerical, // f0: dense continuous with occasional NaN
        FeatureKind::Numerical, // f1: dense continuous
        FeatureKind::Categorical { cardinality: 5 }, // f2: categorical 0..5
        FeatureKind::Numerical, // f3: sparse EFB-eligible indicator A
        FeatureKind::Numerical, // f4: sparse EFB-eligible indicator B
        FeatureKind::Numerical, // f5: sparse EFB-eligible indicator C
        FeatureKind::Numerical, // f6: sparse numerical (90% zero)
        FeatureKind::Numerical, // f7: constant trivial column
    ];

    for r in 0..n_rows {
        let u0 = rng.next_f64() * 4.0 - 2.0;
        let u1 = rng.next_f64() * 4.0 - 2.0;
        let cat = (r % 5) as u32;
        let is_nan = r % 19 == 0;
        x[r * n_cols] = if is_nan { f32::NAN } else { u0 as f32 };
        x[r * n_cols + 1] = u1 as f32;
        x[r * n_cols + 2] = cat as f32;
        // Mutually exclusive sparse indicators (EFB bundle candidate).
        let slot = r % 15;
        x[r * n_cols + 3] = if slot == 1 { 1.0 } else { 0.0 };
        x[r * n_cols + 4] = if slot == 2 { 2.0 } else { 0.0 };
        x[r * n_cols + 5] = if slot == 3 { 3.0 } else { 0.0 };
        x[r * n_cols + 6] = if r % 10 == 0 {
            (rng.next_f64() * 5.0) as f32
        } else {
            0.0
        };
        x[r * n_cols + 7] = 1.0;

        let base_sig = (if is_nan {
            -1.5
        } else if u0 > 0.0 {
            2.5
        } else {
            -2.0
        }) + 1.3 * u1
            + if matches!(cat, 1 | 3) { 3.0 } else { -1.0 }
            + if slot == 1 {
                1.5
            } else if slot == 2 {
                -1.5
            } else {
                0.0
            };
        for d in 0..target_dim {
            let phase = (d + 1) as f64;
            let (eps, _) = rng.next_normal_pair();
            y[r * target_dim + d] = phase * base_sig + (d as f64) * 0.7 * u1 + 0.1 * eps;
        }
    }
    (x, kinds, y)
}

// ============================================================================
// B1: Node-Dependent Multi-Channel Relabeler (IS_NODE_INVARIANT = false) +
//     Vector-Leaf Brute-Force Independent Oracle
// ============================================================================

/// Strictly node-dependent relabeler (`IS_NODE_INVARIANT = false` default!):
/// centers each sample's target vector by the **current node's** weighted mean and rescales
/// channel 0 by `(1.0 + 0.5 * depth)` and channel 1 by a nonlinear node-dependent sign flip based
/// on the node's weighted mean — so child channels mathematically depend on node membership and
/// depth, making parent-minus-child histogram subtraction mathematically invalid!
struct NodeDependentRelabeler<'a, const CLAIM_INVARIANT: bool = false> {
    targets: &'a [f64],
    dim: usize,
}

impl<const CLAIM_INVARIANT: bool> MultiChannelNodeRelabeler<()>
    for NodeDependentRelabeler<'_, CLAIM_INVARIANT>
{
    const IS_NODE_INVARIANT: bool = CLAIM_INVARIANT;

    type Scratch = ();
    type Error = Infallible;

    fn num_channels(&self, _ctx: &()) -> usize {
        self.dim + 1
    }

    fn make_scratch(
        &self,
        _max_node_samples: usize,
        _num_channels: usize,
    ) -> Result<Self::Scratch, Self::Error> {
        Ok(())
    }

    fn relabel_node(
        &self,
        node: &NodeSplitContext<'_>,
        _ctx: &(),
        out_channel_values: &mut [f64],
        _scratch: &mut Self::Scratch,
    ) -> Result<bool, Self::Error> {
        let d_dim = self.dim;
        let c = d_dim + 1;
        let mut node_means = [0.0_f64; 4];
        let mut w_tot = 0.0_f64;
        for (&r_u32, &w) in node
            .structure_rows
            .iter()
            .zip(node.structure_weights.iter())
        {
            let r = r_u32 as usize;
            w_tot += w;
            for d in 0..d_dim {
                node_means[d] += w * self.targets[r * d_dim + d];
            }
        }
        if w_tot <= 0.0 {
            return Ok(false);
        }
        for m in node_means.iter_mut().take(d_dim) {
            *m /= w_tot;
        }
        // Depth- and node-mean-dependent nonlinear weighting (strongly non-invariant!).
        let depth_scale = 1.0 + 0.5 * f64::from(node.depth);
        let flip = if node_means[0] >= 0.0 { 1.0 } else { -1.0 };
        for (i, (&r_u32, &w)) in node
            .structure_rows
            .iter()
            .zip(node.structure_weights.iter())
            .enumerate()
        {
            let r = r_u32 as usize;
            let dst = i * c;
            let z0 = self.targets[r * d_dim] - node_means[0];
            let z1 = self.targets[r * d_dim + 1] - node_means[1];
            out_channel_values[dst] = w * z0 * depth_scale;
            out_channel_values[dst + 1] = w * (z1 * flip + 0.25 * z0 * z0);
            out_channel_values[dst + 2] = w;
        }
        Ok(true)
    }
}

/// Custom `dim = 3` leaf estimator emitting `[mean_y0, mean_y1, weighted_var_y0]`.
struct MomentsLeafEstimator<'a> {
    targets: &'a [f64],
}

impl LeafValueEstimator<()> for MomentsLeafEstimator<'_> {
    type Scratch = ();
    type Error = Infallible;

    fn leaf_vector_dim(&self, _ctx: &()) -> usize {
        3
    }

    fn make_scratch(
        &self,
        _max_leaf_samples: usize,
        _leaf_vector_dim: usize,
    ) -> Result<Self::Scratch, Self::Error> {
        Ok(())
    }

    fn estimate_leaf(
        &self,
        leaf: &LeafEstimationContext<'_>,
        _ctx: &(),
        out_leaf_values: &mut [f64],
        _scratch: &mut Self::Scratch,
    ) -> Result<(), Self::Error> {
        if leaf.total_weight <= 0.0 || leaf.rows.is_empty() {
            out_leaf_values.fill(0.0);
            return Ok(());
        }
        let mut s0 = 0.0_f64;
        let mut s1 = 0.0_f64;
        for (&r_u32, &w) in leaf.rows.iter().zip(leaf.weights.iter()) {
            let r = r_u32 as usize;
            s0 += w * self.targets[r * 2];
            s1 += w * self.targets[r * 2 + 1];
        }
        let m0 = s0 / leaf.total_weight;
        let m1 = s1 / leaf.total_weight;
        let mut var0 = 0.0_f64;
        for (&r_u32, &w) in leaf.rows.iter().zip(leaf.weights.iter()) {
            let d = self.targets[(r_u32 as usize) * 2] - m0;
            var0 += w * d * d;
        }
        out_leaf_values[0] = m0;
        out_leaf_values[1] = m1;
        out_leaf_values[2] = var0 / leaf.total_weight;
        Ok(())
    }
}

/// Independent brute-force recursive oracle tree node (zero histograms, zero EFB, zero subtraction).
#[derive(Debug)]
enum BruteNode {
    Leaf {
        values: [f64; 3],
    },
    Split {
        feature: u32,
        is_categorical: bool,
        threshold_bin: u16,
        cat_mask: u64,
        default_left: bool,
        left: Box<BruteNode>,
        right: Box<BruteNode>,
    },
}

#[allow(clippy::too_many_arguments)]
fn build_brute_force_node_dependent_tree(
    dataset: &QuantizedDataset,
    targets: &[f64],
    weights: &[f64],
    rows: &[u32],
    depth: u32,
    max_depth: u32,
    min_samples_split: usize,
    min_samples_leaf: usize,
) -> BruteNode {
    let make_leaf = |rows: &[u32]| -> BruteNode {
        let mut wt = 0.0_f64;
        let mut s0 = 0.0_f64;
        let mut s1 = 0.0_f64;
        for &r_u32 in rows {
            let r = r_u32 as usize;
            let w = weights[r];
            wt += w;
            s0 += w * targets[r * 2];
            s1 += w * targets[r * 2 + 1];
        }
        let m0 = s0 / wt;
        let m1 = s1 / wt;
        let mut v0 = 0.0_f64;
        for &r_u32 in rows {
            let r = r_u32 as usize;
            let d = targets[r * 2] - m0;
            v0 += weights[r] * d * d;
        }
        BruteNode::Leaf {
            values: [m0, m1, v0 / wt],
        }
    };

    if depth >= max_depth || rows.len() < min_samples_split || rows.len() < 2 * min_samples_leaf {
        return make_leaf(rows);
    }

    // Recompute node-dependent 3-channel vectors from scratch directly on `rows`.
    let mut w_tot = 0.0_f64;
    let mut m0 = 0.0_f64;
    let mut m1 = 0.0_f64;
    for &r_u32 in rows {
        let r = r_u32 as usize;
        let w = weights[r];
        w_tot += w;
        m0 += w * targets[r * 2];
        m1 += w * targets[r * 2 + 1];
    }
    if w_tot <= 0.0 {
        return make_leaf(rows);
    }
    m0 /= w_tot;
    m1 /= w_tot;
    let depth_scale = 1.0 + 0.5 * f64::from(depth);
    let flip = if m0 >= 0.0 { 1.0 } else { -1.0 };

    let mut ch = vec![[0.0_f64; 3]; rows.len()];
    let mut parent_sums = [0.0_f64; 3];
    for (i, &r_u32) in rows.iter().enumerate() {
        let r = r_u32 as usize;
        let w = weights[r];
        let z0 = targets[r * 2] - m0;
        let z1 = targets[r * 2 + 1] - m1;
        ch[i] = [w * z0 * depth_scale, w * (z1 * flip + 0.25 * z0 * z0), w];
        for c in 0..3 {
            parent_sums[c] += ch[i][c];
        }
    }

    let eval_score = |ls: [f64; 3]| -> Option<f64> {
        let wp = parent_sums[2];
        let wl = ls[2];
        let wr = wp - wl;
        if wp <= 0.0 || wl <= 0.0 || wr <= 0.0 {
            return None;
        }
        let d0 = ls[0] / wl - (parent_sums[0] - ls[0]) / wr;
        let d1 = ls[1] / wl - (parent_sums[1] - ls[1]) / wr;
        let score = ((wl * wr) / wp) * (d0 * d0 + d1 * d1);
        if score.is_finite() && score > 1e-18 {
            Some(score)
        } else {
            None
        }
    };

    let mut best: Option<(f64, u32, bool, u16, u64, bool)> = None;
    let mut consider = |score: f64, f: u32, is_cat: bool, tb: u16, mask: u64, dl: bool| {
        let replace = match best {
            None => true,
            Some((bs, bf, bc, btb, bmask, bdl)) => {
                if score != bs {
                    score > bs
                } else if f != bf {
                    f < bf
                } else if is_cat != bc {
                    !is_cat
                } else if is_cat {
                    if mask != bmask {
                        mask < bmask
                    } else {
                        dl && !bdl
                    }
                } else if tb != btb {
                    tb < btb
                } else {
                    dl && !bdl
                }
            }
        };
        if replace {
            best = Some((score, f, is_cat, tb, mask, dl));
        }
    };

    for f in 0..dataset.n_features() {
        let meta = &dataset.column_metas()[f];
        if meta.is_trivial {
            continue;
        }
        let row_bins: Vec<u16> = rows
            .iter()
            .map(|&r| dataset.bin_at(r as usize, f).unwrap())
            .collect();
        // Check non-constant.
        let first_b = row_bins[0];
        if row_bins.iter().all(|&b| b == first_b) {
            continue;
        }
        let k_fin = usize::from(meta.num_non_missing_bins());
        let miss_bin = meta.missing_bin.filter(|_| meta.has_missing);
        let miss_cnt = miss_bin.map_or(0usize, |mb| row_bins.iter().filter(|&&b| b == mb).count());

        match meta.kind {
            FeatureKind::Numerical => {
                for tb in 0..k_fin {
                    if tb + 1 >= k_fin && miss_cnt == 0 {
                        continue;
                    }
                    let dls: &[bool] = if miss_cnt == 0 {
                        &[false]
                    } else {
                        &[false, true]
                    };
                    for &dl_try in dls {
                        if dl_try && tb + 1 >= k_fin {
                            continue;
                        }
                        let mut l_cnt = 0usize;
                        let mut ls = [0.0_f64; 3];
                        for (i, &b) in row_bins.iter().enumerate() {
                            let is_miss = miss_bin.is_some_and(|mb| b == mb);
                            let goes_left = if is_miss {
                                dl_try
                            } else {
                                usize::from(b) <= tb
                            };
                            if goes_left {
                                l_cnt += 1;
                                for c in 0..3 {
                                    ls[c] += ch[i][c];
                                }
                            }
                        }
                        let r_cnt = rows.len() - l_cnt;
                        if l_cnt >= min_samples_leaf
                            && r_cnt >= min_samples_leaf
                            && let Some(score) = eval_score(ls)
                        {
                            let eff_dl = if miss_cnt == 0 {
                                l_cnt >= r_cnt
                            } else {
                                dl_try
                            };
                            consider(score, f as u32, false, tb as u16, 0, eff_dl);
                        }
                    }
                }
            }
            FeatureKind::Categorical { .. } => {
                if !(2..=10).contains(&k_fin) {
                    continue;
                }
                let max_mask = (1u64 << k_fin) - 1;
                for mask in 1..max_mask {
                    if miss_cnt == 0 && (mask & 1) == 0 {
                        continue;
                    }
                    let mut l_cnt = 0usize;
                    let mut ls = [0.0_f64; 3];
                    for (i, &b) in row_bins.iter().enumerate() {
                        let is_miss = miss_bin.is_some_and(|mb| b == mb);
                        let goes_left = !is_miss && ((mask >> usize::from(b)) & 1 != 0);
                        if goes_left {
                            l_cnt += 1;
                            for c in 0..3 {
                                ls[c] += ch[i][c];
                            }
                        }
                    }
                    let r_cnt = rows.len() - l_cnt;
                    if l_cnt >= min_samples_leaf
                        && r_cnt >= min_samples_leaf
                        && let Some(score) = eval_score(ls)
                    {
                        let eff_dl = if miss_cnt == 0 { l_cnt >= r_cnt } else { false };
                        consider(score, f as u32, true, 0, mask, eff_dl);
                    }
                }
            }
        }
    }

    let Some((_, feat, is_cat, tb, mask, dl)) = best else {
        return make_leaf(rows);
    };
    let meta = &dataset.column_metas()[feat as usize];
    let miss_bin = meta.missing_bin.filter(|_| meta.has_missing);
    let mut left_rows = Vec::new();
    let mut right_rows = Vec::new();
    for &r_u32 in rows {
        let b = dataset.bin_at(r_u32 as usize, feat as usize).unwrap();
        let goes_left = if miss_bin.is_some_and(|mb| b == mb) {
            dl
        } else if is_cat {
            (mask >> usize::from(b)) & 1 != 0
        } else {
            b <= tb
        };
        if goes_left {
            left_rows.push(r_u32);
        } else {
            right_rows.push(r_u32);
        }
    }

    BruteNode::Split {
        feature: feat,
        is_categorical: is_cat,
        threshold_bin: tb,
        cat_mask: mask,
        default_left: dl,
        left: Box::new(build_brute_force_node_dependent_tree(
            dataset,
            targets,
            weights,
            &left_rows,
            depth + 1,
            max_depth,
            min_samples_split,
            min_samples_leaf,
        )),
        right: Box::new(build_brute_force_node_dependent_tree(
            dataset,
            targets,
            weights,
            &right_rows,
            depth + 1,
            max_depth,
            min_samples_split,
            min_samples_leaf,
        )),
    }
}

fn eval_brute_node(node: &BruteNode, dataset: &QuantizedDataset, row: usize) -> [f64; 3] {
    match node {
        BruteNode::Leaf { values } => *values,
        BruteNode::Split {
            feature,
            is_categorical,
            threshold_bin,
            cat_mask,
            default_left,
            left,
            right,
        } => {
            let meta = &dataset.column_metas()[*feature as usize];
            let b = dataset.bin_at(row, *feature as usize).unwrap();
            let goes_left = if meta.has_missing && meta.missing_bin == Some(b) {
                *default_left
            } else if *is_categorical {
                (*cat_mask >> usize::from(b)) & 1 != 0
            } else {
                b <= *threshold_bin
            };
            if goes_left {
                eval_brute_node(left, dataset, row)
            } else {
                eval_brute_node(right, dataset, row)
            }
        }
    }
}

fn assert_brute_matches_flat_tree(
    brute: &BruteNode,
    tree: &arborsum_core::FlatTree,
    mappers: &BinMappers,
    node_idx: usize,
    n_trees: f64,
) {
    let tn = tree.nodes()[node_idx];
    match brute {
        BruteNode::Leaf { values } => {
            assert!(tn.is_leaf(), "expected leaf at FlatTree node {node_idx}");
            let lid = tn.leaf_id() as usize;
            let slab = tree
                .leaf_values()
                .expect("dim=3 must have leaf_values slab");
            for d in 0..3 {
                let got = slab[lid * 3 + d];
                let exp = values[d] / n_trees;
                assert!(
                    (got - exp).abs() < 1e-11 * exp.abs().max(1.0),
                    "leaf {lid} dim {d}: expected {exp}, got {got}"
                );
            }
        }
        BruteNode::Split {
            feature,
            is_categorical,
            threshold_bin,
            cat_mask,
            default_left,
            left,
            right,
        } => {
            assert!(
                !tn.is_leaf(),
                "expected internal split at FlatTree node {node_idx}"
            );
            assert_eq!(tn.feature, *feature);
            assert_eq!(tn.is_categorical(), *is_categorical);
            assert_eq!(tn.default_left(), *default_left);
            if !is_categorical {
                let exp_thr = mappers[*feature as usize].numerical_upper_bounds().unwrap()
                    [usize::from(*threshold_bin)];
                assert_eq!(tn.threshold().to_bits(), exp_thr.to_bits());
            } else {
                let arborsum_core::BinMapperKind::Categorical(cm) =
                    mappers[*feature as usize].kind()
                else {
                    panic!("expected categorical mapper");
                };
                let off = tn.cat_bitset_offset as usize;
                let words = usize::from(tn.cat_bitset_words);
                let bs = &tree.cat_bitsets()[off..off + words];
                for (bin, &cat_id) in cm.bin_to_category().iter().enumerate() {
                    let exp_in_left = (*cat_mask >> bin) & 1 != 0;
                    assert_eq!(bitset_contains(bs, cat_id as usize), exp_in_left);
                }
            }
            assert_brute_matches_flat_tree(
                brute_left(left),
                tree,
                mappers,
                tn.left_child as usize,
                n_trees,
            );
            assert_brute_matches_flat_tree(
                brute_left(right),
                tree,
                mappers,
                tn.right_child() as usize,
                n_trees,
            );
        }
    }
}

#[inline]
fn brute_left(b: &BruteNode) -> &BruteNode {
    b
}

#[test]
fn b1_node_dependent_multichannel_brute_force_oracle() {
    let n_rows = 180usize;
    let (x, kinds, y2) = make_mixed_vector_dataset(n_rows, 2, 3101);
    let weights: Vec<f64> = (0..n_rows).map(|r| 0.5 + (r % 5) as f64 * 0.4).collect();
    let view = RowMajorView::try_new(&x, n_rows, 8).unwrap();
    let pool = ThreadPool::new(2).unwrap();
    let binning = BinningConfig::default().with_max_bin(16);
    let det = DeterminismConfig {
        seed: 3101,
        deterministic: true,
        ..DeterminismConfig::default()
    };
    let (dataset, mappers) =
        QuantizedDataset::from_block(RowBlockView::from(view), &kinds, &binning, &det, &pool)
            .unwrap();
    // Confirm EFB bundled the 3 mutually exclusive sparse columns!
    assert!(
        dataset.num_bundles() >= 1,
        "expected EFB bundle in mixed dataset"
    );

    let all_rows: Vec<u32> = (0..n_rows as u32).collect();
    let oracle_tree =
        build_brute_force_node_dependent_tree(&dataset, &y2, &weights, &all_rows, 0, 5, 6, 3);

    let rule = MultiDimVarianceSplitRule::new(2, 2);
    let relabeler_safe = NodeDependentRelabeler::<false> {
        targets: &y2,
        dim: 2,
    };
    let estimator = MomentsLeafEstimator { targets: &y2 };

    for &n_trees in &[1u32, 4u32] {
        let builder = MultiChannelCustomForestBuilder::new(n_trees)
            .with_max_depth(5)
            .with_min_samples_split(6)
            .with_min_samples_leaf(3)
            .with_max_features(MaxFeatures::All)
            .with_bootstrap(false)
            .with_seed(3101)
            .with_threads(2);

        let model = builder
            .fit_quantized_with_pool(
                &dataset,
                &mappers,
                &rule,
                &relabeler_safe,
                &estimator,
                &(),
                Some(WeightSlice::from_f64(&weights)),
                None,
                &pool,
            )
            .unwrap();

        assert_eq!(model.num_channels(), 3);
        assert_eq!(model.leaf_vector_dim(), 3);
        assert_eq!(model.ensemble().num_outputs(), 3);
        assert_eq!(model.ensemble().trees_per_iteration(), 1);
        for tree in model.ensemble().flat_trees().unwrap() {
            assert_brute_matches_flat_tree(&oracle_tree, tree, &mappers, 0, f64::from(n_trees));
        }

        let preds = model.predict_row_major_f32(view).unwrap();
        let qpreds = model.predict_quantized(&dataset).unwrap();
        for r in 0..n_rows {
            let exp = eval_brute_node(&oracle_tree, &dataset, r);
            for d in 0..3 {
                assert_eq!(preds[r * 3 + d].to_bits(), qpreds[r * 3 + d].to_bits());
                assert!(
                    (preds[r * 3 + d] - exp[d]).abs() < 1e-11 * exp[d].abs().max(1.0),
                    "row {r} dim {d}: expected {}, got {}",
                    exp[d],
                    preds[r * 3 + d]
                );
            }
        }
    }

    // Fail-closed anti-corruption check: verify workspace reports `uses_histogram_subtraction() == false`
    // for default `IS_NODE_INVARIANT = false`, whereas an unsound `CLAIM_INVARIANT = true` wrapper
    // activates subtraction and diverges from the node-dependent brute-force oracle!
    let ws_safe = MultiChannelCustomForestWorkspace::try_new(
        MultiChannelCustomForestBuilder::new(1)
            .with_max_depth(5)
            .with_min_samples_split(6)
            .with_min_samples_leaf(3)
            .with_bootstrap(false),
        &dataset,
        &mappers,
        &rule,
        &relabeler_safe,
        &estimator,
        &(),
        Some(WeightSlice::from_f64(&weights)),
        None,
        1,
    )
    .unwrap();
    assert!(!ws_safe.uses_histogram_subtraction());

    let relabeler_unsound = NodeDependentRelabeler::<true> {
        targets: &y2,
        dim: 2,
    };
    let unsound_model = MultiChannelCustomForestBuilder::new(1)
        .with_max_depth(5)
        .with_min_samples_split(6)
        .with_min_samples_leaf(3)
        .with_bootstrap(false)
        .fit_quantized_with_pool(
            &dataset,
            &mappers,
            &rule,
            &relabeler_unsound,
            &estimator,
            &(),
            Some(WeightSlice::from_f64(&weights)),
            None,
            &pool,
        )
        .unwrap();
    let p_safe = MultiChannelCustomForestBuilder::new(1)
        .with_max_depth(5)
        .with_min_samples_split(6)
        .with_min_samples_leaf(3)
        .with_bootstrap(false)
        .fit_quantized_with_pool(
            &dataset,
            &mappers,
            &rule,
            &relabeler_safe,
            &estimator,
            &(),
            Some(WeightSlice::from_f64(&weights)),
            None,
            &pool,
        )
        .unwrap()
        .predict_quantized(&dataset)
        .unwrap();
    let p_unsound = unsound_model.predict_quantized(&dataset).unwrap();
    assert_ne!(
        p_safe, p_unsound,
        "unsound IS_NODE_INVARIANT=true on node-dependent relabeler should diverge from true node-relabeling"
    );
}

// ============================================================================
// B2: Node-Invariant Subtraction & 2^20 Cancellation Recompute Parity
// ============================================================================

struct ConfigurableChannelRelabeler<'a, const INVARIANT: bool> {
    c_channels: usize,
    targets: &'a [f64],
    inject_cancel_last_channel: bool,
}

impl<const INVARIANT: bool> MultiChannelNodeRelabeler<()>
    for ConfigurableChannelRelabeler<'_, INVARIANT>
{
    const IS_NODE_INVARIANT: bool = INVARIANT;

    type Scratch = ();
    type Error = Infallible;

    fn num_channels(&self, _ctx: &()) -> usize {
        self.c_channels
    }

    fn make_scratch(
        &self,
        _max_node_samples: usize,
        _num_channels: usize,
    ) -> Result<Self::Scratch, Self::Error> {
        Ok(())
    }

    fn relabel_node(
        &self,
        node: &NodeSplitContext<'_>,
        _ctx: &(),
        out_channel_values: &mut [f64],
        _scratch: &mut Self::Scratch,
    ) -> Result<bool, Self::Error> {
        let c = self.c_channels;
        for (i, (&r_u32, &w)) in node
            .structure_rows
            .iter()
            .zip(node.structure_weights.iter())
            .enumerate()
        {
            let r = r_u32 as usize;
            let base = i * c;
            let y0 = self.targets[r];
            for ch in 0..c {
                if self.inject_cancel_last_channel && ch + 1 == c {
                    // Inject huge alternating 1e8 + 1e-9 disparity on the last channel so sibling
                    // subtraction triggers `SubtractionStatus::NeedsRecompute` (> 2^20 cancellation).
                    out_channel_values[base + ch] = if r.is_multiple_of(2) {
                        1.0e8 + 1.0e-9 * y0
                    } else {
                        -1.0e8 + 1.0e-9 * y0
                    };
                } else if ch == 0 {
                    out_channel_values[base + ch] = w * y0;
                } else if ch == 1 {
                    out_channel_values[base + ch] = w;
                } else {
                    let scale = 1.0 / (ch as f64 + 1.0);
                    out_channel_values[base + ch] = w * y0 * scale;
                }
            }
        }
        Ok(true)
    }
}

/// Split rule that works for any `C >= 1`: uses channel `0` (and `1` as weight if `C >= 2`,
/// else `sample_count`) plus incorporates the last channel if `C >= 3`.
struct GeneralChannelRule {
    c_channels: usize,
}

impl MultiChannelHistogramSplitRule<()> for GeneralChannelRule {
    type Scratch = Vec<f64>;
    type Error = Infallible;

    fn make_scratch(
        &self,
        _max_bins: usize,
        num_channels: usize,
    ) -> Result<Self::Scratch, Self::Error> {
        Ok(vec![0.0_f64; num_channels])
    }

    fn score_histogram(
        &self,
        node: &MultiChannelHistogramNodeContext<'_>,
        feature: &MultiChannelFeatureHistogramView<'_>,
        _ctx: &(),
        _cat_bitset_out: &mut [u64],
        scratch: &mut Self::Scratch,
    ) -> Result<Option<HistogramSplitChoice>, Self::Error> {
        if feature.meta.kind != FeatureKind::Numerical {
            return Ok(None);
        }
        let c = self.c_channels;
        let k_fin = usize::from(feature.meta.num_non_missing_bins());
        let miss_cnt = feature
            .meta
            .missing_bin
            .filter(|_| feature.meta.has_missing)
            .map_or(0u32, |mb| feature.counts[usize::from(mb)]);
        scratch[..c].fill(0.0);
        let mut l_cnt = 0u32;
        let mut best: Option<HistogramSplitChoice> = None;

        for b in 0..k_fin.saturating_sub(1) {
            let cb = feature.counts[b];
            if cb > 0 {
                l_cnt += cb;
                let bs = feature.bin_sums(b);
                for ch in 0..c {
                    scratch[ch] += bs[ch];
                }
            }
            let r_cnt = node.sample_count.saturating_sub(l_cnt);
            if l_cnt < node.min_samples_leaf || r_cnt < node.min_samples_leaf {
                continue;
            }
            let (wl, wr, wp) = if c >= 2 {
                let wp = node.node_sums[1];
                let wl = scratch[1];
                (wl, wp - wl, wp)
            } else {
                (
                    f64::from(l_cnt),
                    f64::from(r_cnt),
                    f64::from(node.sample_count),
                )
            };
            if wl <= 0.0 || wr <= 0.0 || wp <= 0.0 {
                continue;
            }
            let mut sum_sq = 0.0_f64;
            let s0_l = scratch[0];
            let s0_r = node.node_sums[0] - s0_l;
            let d0 = s0_l / wl - s0_r / wr;
            sum_sq += d0 * d0;
            if c >= 3 {
                let sl_last = scratch[c - 1];
                let sr_last = node.node_sums[c - 1] - sl_last;
                let dl = sl_last / wl - sr_last / wr;
                // Bound contribution so cancellation channel exercises exactness without dominating.
                if dl.is_finite() {
                    sum_sq += (dl * 1e-12) * (dl * 1e-12);
                }
            }
            let score = ((wl * wr) / wp) * sum_sq;
            if score.is_finite() && score > 1e-18 {
                let dl_opt = if miss_cnt > 0 { Some(false) } else { None };
                if best.is_none_or(|prev| score > prev.score) {
                    best = Some(HistogramSplitChoice {
                        kind: HistogramSplitKind::Numerical {
                            threshold_bin: b as u16,
                        },
                        default_left: dl_opt,
                        score,
                    });
                }
            }
        }
        Ok(best)
    }
}

#[test]
fn b2_node_invariant_subtraction_and_2p20_cancellation_parity() {
    let n_rows = 240usize;
    let (x, kinds, y1) = make_mixed_vector_dataset(n_rows, 1, 3202);
    let view = RowMajorView::try_new(&x, n_rows, 8).unwrap();
    let pool = ThreadPool::new(2).unwrap();
    let binning = BinningConfig::default().with_max_bin(32);
    let det = DeterminismConfig {
        seed: 3202,
        deterministic: true,
        ..DeterminismConfig::default()
    };
    let (dataset, mappers) =
        QuantizedDataset::from_block(RowBlockView::from(view), &kinds, &binning, &det, &pool)
            .unwrap();
    let estimator = IdentityLeafMeanEstimator::new(Some(&y1));

    for &c in &[1usize, 2, 5, 17, 64] {
        for &prec in &[GradHessPrecision::F64, GradHessPrecision::F32] {
            for &mf in &[MaxFeatures::All, MaxFeatures::Sqrt] {
                let inject_cancel =
                    c >= 5 && prec == GradHessPrecision::F64 && mf == MaxFeatures::All;
                let rule = GeneralChannelRule { c_channels: c };
                let rel_sub = ConfigurableChannelRelabeler::<true> {
                    c_channels: c,
                    targets: &y1,
                    inject_cancel_last_channel: inject_cancel,
                };
                let rel_direct = ConfigurableChannelRelabeler::<false> {
                    c_channels: c,
                    targets: &y1,
                    inject_cancel_last_channel: inject_cancel,
                };
                let builder = MultiChannelCustomForestBuilder::new(4)
                    .with_max_depth(8)
                    .with_min_samples_leaf(2)
                    .with_max_features(mf)
                    .with_channel_precision(prec)
                    .with_seed(3202)
                    .with_threads(2);

                let m_sub = builder
                    .fit_quantized_with_pool(
                        &dataset,
                        &mappers,
                        &rule,
                        &rel_sub,
                        &estimator,
                        &(),
                        None,
                        None,
                        &pool,
                    )
                    .unwrap();
                let m_dir = builder
                    .fit_quantized_with_pool(
                        &dataset,
                        &mappers,
                        &rule,
                        &rel_direct,
                        &estimator,
                        &(),
                        None,
                        None,
                        &pool,
                    )
                    .unwrap();

                let p_sub = m_sub.predict_quantized(&dataset).unwrap();
                let p_dir = m_dir.predict_quantized(&dataset).unwrap();
                let tol = if prec == GradHessPrecision::F64 {
                    1e-11
                } else {
                    1e-5
                };
                for (r, (&a, &b)) in p_sub.iter().zip(p_dir.iter()).enumerate() {
                    assert!(
                        (a - b).abs() <= tol * a.abs().max(b.abs()).max(1.0),
                        "C={c} prec={prec:?} mf={mf:?} cancel={inject_cancel} row {r}: sub={a} vs dir={b}"
                    );
                }
                if prec == GradHessPrecision::F64 {
                    // Identical topology on F64 even under forced 2^20 cancellation fallback!
                    for (t, (ts, td)) in m_sub
                        .ensemble()
                        .flat_trees()
                        .unwrap()
                        .iter()
                        .zip(m_dir.ensemble().flat_trees().unwrap().iter())
                        .enumerate()
                    {
                        assert_eq!(
                            ts.nodes().len(),
                            td.nodes().len(),
                            "C={c} mf={mf:?} cancel={inject_cancel} tree {t} node count mismatch"
                        );
                    }
                }
            }
        }
    }
}

// ============================================================================
// B3: Bit-Exact 0-ULP 1T == 4T Determinism
// ============================================================================

#[test]
fn b3_multithread_zero_ulp_determinism() {
    let n_rows = 220usize;
    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(4).unwrap();
    let binning = BinningConfig::default().with_max_bin(24);
    let det = DeterminismConfig {
        seed: 3303,
        deterministic: true,
        ..DeterminismConfig::default()
    };

    for &(c, dim, honest) in &[
        (3usize, 1usize, false),
        (3usize, 4usize, true),
        (17usize, 16usize, false),
        (17usize, 4usize, true),
    ] {
        let (x, kinds, y) = make_mixed_vector_dataset(n_rows, dim, 3303 + c as u64 + dim as u64);
        let view = RowMajorView::try_new(&x, n_rows, 8).unwrap();
        let (dataset, mappers) =
            QuantizedDataset::from_block(RowBlockView::from(view), &kinds, &binning, &det, &pool1)
                .unwrap();

        let y_first: Vec<f64> = (0..n_rows).map(|r| y[r * dim]).collect();
        let rule = GeneralChannelRule { c_channels: c };
        let relabeler = ConfigurableChannelRelabeler::<true> {
            c_channels: c,
            targets: &y_first,
            inject_cancel_last_channel: false,
        };
        let estimator = IdentityLeafMeanEstimator::with_dim(&y, dim).unwrap();

        let mut base = MultiChannelCustomForestBuilder::new(16)
            .with_max_depth(6)
            .with_min_samples_leaf(2)
            .with_max_features(MaxFeatures::Sqrt)
            .with_bootstrap(true)
            .with_oob_predictions(true)
            .with_leaf_membership(true)
            .with_seed(3303);
        if honest {
            base = base.with_honesty(HonestConfig::default());
        }

        let m1 = base
            .with_threads(1)
            .fit_quantized_with_pool(
                &dataset,
                &mappers,
                &rule,
                &relabeler,
                &estimator,
                &(),
                None,
                None,
                &pool1,
            )
            .unwrap();
        let m4 = base
            .with_threads(4)
            .fit_quantized_with_pool(
                &dataset,
                &mappers,
                &rule,
                &relabeler,
                &estimator,
                &(),
                None,
                None,
                &pool4,
            )
            .unwrap();

        // 0-ULP FlatTree nodes & cold leaf_values slabs
        let t1 = m1.ensemble().flat_trees().unwrap();
        let t4 = m4.ensemble().flat_trees().unwrap();
        assert_eq!(t1.len(), t4.len());
        for (a, b) in t1.iter().zip(t4.iter()) {
            assert_eq!(a.nodes(), b.nodes());
            assert_eq!(a.leaf_values(), b.leaf_values());
        }

        // 0-ULP predict_block & predict_quantized
        let p1 = m1.predict_block(RowBlockView::from(view)).unwrap();
        let p4 = m4.predict_block(RowBlockView::from(view)).unwrap();
        assert_eq!(p1.len(), n_rows * dim);
        for (a, b) in p1.iter().zip(p4.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        let mut q1 = vec![0.0_f64; n_rows * dim];
        let mut q4 = vec![0.0_f64; n_rows * dim];
        m1.predict_quantized_into(&dataset, &mut q1, &pool1)
            .unwrap();
        m4.predict_quantized_into(&dataset, &mut q4, &pool4)
            .unwrap();
        for (a, b) in q1.iter().zip(q4.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        // 0-ULP OOB predictions & counts
        assert_eq!(m1.oob_counts(), m4.oob_counts());
        let o1 = m1.oob_predictions().unwrap();
        let o4 = m4.oob_predictions().unwrap();
        assert_eq!(o1.len(), n_rows * dim);
        for (a, b) in o1.iter().zip(o4.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        // 0-ULP SparseKernelWeights
        let kw1 = m1
            .kernel_weights_block_with_pool(RowBlockView::from(view), &pool1)
            .unwrap();
        let kw4 = m4
            .kernel_weights_block_with_pool(RowBlockView::from(view), &pool4)
            .unwrap();
        assert_eq!(kw1.indptr(), kw4.indptr());
        assert_eq!(kw1.indices(), kw4.indices());
        for (a, b) in kw1.values().iter().zip(kw4.values().iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}

// ============================================================================
// B4: Vector-Leaf Slab (dim in {1, 2, 5, 16}), Views, Codecs & Kernel Weights
// ============================================================================

#[test]
fn b4_vector_leaf_slab_views_codecs_and_kernel_weights() {
    let n_rows = 160usize;
    let n_cols = 8usize;
    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(4).unwrap();
    let binning = BinningConfig::default().with_max_bin(20);
    let det = DeterminismConfig {
        seed: 3404,
        deterministic: true,
        ..DeterminismConfig::default()
    };

    for &dim in &[1usize, 2, 5, 16] {
        let (x_f32, kinds, y) = make_mixed_vector_dataset(n_rows, dim, 3404 + dim as u64);
        let x_f64: Vec<f64> = x_f32.iter().map(|&v| f64::from(v)).collect();
        let rm_f32 = RowMajorView::try_new(&x_f32, n_rows, n_cols).unwrap();
        let rm_f64 = RowMajorView::try_new(&x_f64, n_rows, n_cols).unwrap();

        // Build ColMajor & CSR views of the identical matrix.
        let mut cm_f32_buf = vec![0.0_f32; n_rows * n_cols];
        for r in 0..n_rows {
            for c in 0..n_cols {
                cm_f32_buf[c * n_rows + r] = x_f32[r * n_cols + c];
            }
        }
        let cm_f32 = ColMajorView::try_new(&cm_f32_buf, n_rows, n_cols).unwrap();
        let mut indptr = Vec::with_capacity(n_rows + 1);
        let mut indices = Vec::new();
        let mut values = Vec::new();
        indptr.push(0usize);
        for r in 0..n_rows {
            for c in 0..n_cols {
                let v = x_f32[r * n_cols + c];
                if v != 0.0 || v.is_nan() {
                    indices.push(c as u32);
                    values.push(v);
                }
            }
            indptr.push(indices.len());
        }
        let csr_mat = CsrMatrix {
            n_rows,
            n_cols,
            indptr,
            indices,
            values,
        };
        let csr_f32 = CsrView::try_new(
            n_rows,
            n_cols,
            &csr_mat.indptr,
            &csr_mat.indices,
            &csr_mat.values,
        )
        .unwrap();

        let (dataset, mappers) = QuantizedDataset::from_block(
            RowBlockView::from(rm_f32),
            &kinds,
            &binning,
            &det,
            &pool1,
        )
        .unwrap();

        let relabeler = WeightedTargetsRelabeler::try_new(&y, n_rows, dim, None).unwrap();
        let rule = MultiDimVarianceSplitRule::new(dim, dim);
        let estimator = IdentityLeafMeanEstimator::with_dim(&y, dim).unwrap();

        let model = MultiChannelCustomForestBuilder::new(12)
            .with_max_depth(6)
            .with_min_samples_leaf(3)
            .with_max_features(MaxFeatures::All)
            .with_seed(3404)
            .with_threads(4)
            .fit_quantized_with_pool(
                &dataset,
                &mappers,
                &rule,
                &relabeler,
                &estimator,
                &(),
                None,
                None,
                &pool4,
            )
            .unwrap();

        // Check FlatTree leaf slab invariants.
        assert_eq!(model.leaf_vector_dim(), dim);
        assert_eq!(model.ensemble().num_outputs(), dim);
        assert_eq!(model.ensemble().trees_per_iteration(), 1);
        for tree in model.ensemble().flat_trees().unwrap() {
            if dim == 1 {
                assert!(tree.leaf_values().is_none());
            } else {
                let slab = tree.leaf_values().expect("dim >= 2 must have leaf_values");
                assert_eq!(slab.len(), (tree.num_leaves() as usize) * dim);
                for node in tree.nodes() {
                    if node.is_leaf() {
                        assert_eq!(node.leaf_value(), 0.0);
                    }
                }
            }
        }

        // Manual per-tree leaf traversal oracle on row 0..n_rows.
        let mut pred_rm_seq = vec![0.0_f64; n_rows * dim];
        let mut pred_rm_1t = vec![0.0_f64; n_rows * dim];
        let mut pred_rm_4t = vec![0.0_f64; n_rows * dim];
        let mut pred_rm_f64 = vec![0.0_f64; n_rows * dim];
        let mut pred_cm = vec![0.0_f64; n_rows * dim];
        let mut pred_csr = vec![0.0_f64; n_rows * dim];
        let mut pred_q = vec![0.0_f64; n_rows * dim];

        model
            .predict_row_major_f32_seq_into(rm_f32, &mut pred_rm_seq)
            .unwrap();
        model
            .predict_block_into(RowBlockView::from(rm_f32), &mut pred_rm_1t, &pool1)
            .unwrap();
        model
            .predict_block_into(RowBlockView::from(rm_f32), &mut pred_rm_4t, &pool4)
            .unwrap();
        model
            .predict_row_major_f64_seq_into(rm_f64, &mut pred_rm_f64)
            .unwrap();
        model
            .predict_col_major_f32_seq_into(cm_f32, &mut pred_cm)
            .unwrap();
        model
            .predict_csr_f32_seq_into(csr_f32, &mut pred_csr)
            .unwrap();
        model
            .predict_quantized_seq_into(&dataset, &mut pred_q)
            .unwrap();

        for i in 0..n_rows * dim {
            let bits = pred_rm_seq[i].to_bits();
            assert_eq!(pred_rm_1t[i].to_bits(), bits);
            assert_eq!(pred_rm_4t[i].to_bits(), bits);
            assert_eq!(pred_rm_f64[i].to_bits(), bits);
            assert_eq!(pred_cm[i].to_bits(), bits);
            assert_eq!(pred_csr[i].to_bits(), bits);
            assert_eq!(pred_q[i].to_bits(), bits);
        }

        // Single-row into & manual leaf traversal oracle.
        let mut row_out = vec![0.0_f64; dim];
        for r in 0..16 {
            let row = &x_f32[r * n_cols..(r + 1) * n_cols];
            model.predict_row_f32_into(row, &mut row_out).unwrap();
            let mut oracle = vec![0.0_f64; dim];
            for tree in model.ensemble().flat_trees().unwrap() {
                let lid = tree.predict_leaf_f32(row).unwrap() as usize;
                if dim == 1 {
                    let leaf_node_idx = tree.leaf_node_indices()[lid] as usize;
                    oracle[0] += tree.nodes()[leaf_node_idx].leaf_value();
                } else {
                    let slab = tree.leaf_values().unwrap();
                    for d in 0..dim {
                        oracle[d] += slab[lid * dim + d];
                    }
                }
            }
            for d in 0..dim {
                assert_eq!(row_out[d].to_bits(), oracle[d].to_bits());
                assert_eq!(row_out[d].to_bits(), pred_rm_seq[r * dim + d].to_bits());
            }
        }

        // .arbor v3 binary & JSON v3 round-trip (0-ULP).
        let arbor_bytes = model.ensemble().to_arbor_bytes();
        let restored_bin = TreeEnsemble::from_arbor_bytes(&arbor_bytes).unwrap();
        let json_str = model.ensemble().to_json_string().unwrap();
        let restored_json = TreeEnsemble::from_json_str(&json_str).unwrap();
        let mut p_bin = vec![0.0_f64; n_rows * dim];
        let mut p_json = vec![0.0_f64; n_rows * dim];
        restored_bin
            .predict_block_seq_into(RowBlockView::from(rm_f32), false, &mut p_bin)
            .unwrap();
        restored_json
            .predict_block_seq_into(RowBlockView::from(rm_f32), false, &mut p_json)
            .unwrap();
        for i in 0..n_rows * dim {
            assert_eq!(p_bin[i].to_bits(), pred_rm_seq[i].to_bits());
            assert_eq!(p_json[i].to_bits(), pred_rm_seq[i].to_bits());
        }

        // SparseKernelWeights row-sum == 1.0 and dense row kernel weights parity.
        let kw = model
            .kernel_weights_block(RowBlockView::from(rm_f32))
            .unwrap();
        let mut dense_row = vec![0.0_f64; n_rows];
        for r in 0..n_rows {
            let (idxs, ws) = kw.row(r).unwrap();
            let sum: f64 = ws.iter().sum();
            assert!((sum - 1.0).abs() < 1e-12, "dim={dim} row {r} kw sum={sum}");
            if r < 8 {
                model
                    .kernel_weights_row_f32_into(
                        &x_f32[r * n_cols..(r + 1) * n_cols],
                        &mut dense_row,
                    )
                    .unwrap();
                for (&ti, &w) in idxs.iter().zip(ws.iter()) {
                    assert!((dense_row[ti as usize] - w).abs() < 1e-14);
                }
            }
        }
    }
}

// ============================================================================
// B5: Honest I_1/I_2 Estimation, Reverse Post-Order Empty-I_2 Pruning &
//     Degenerate Zero-Weight I_2 Root Stump Guard
// ============================================================================

#[test]
fn b5_honest_i1_i2_pruning_and_zero_weight_stump_guard() {
    let n_rows = 128usize;
    let pool = ThreadPool::new(2).unwrap();
    let binning = BinningConfig::default().with_max_bin(16);
    let det = DeterminismConfig {
        seed: 3505,
        deterministic: true,
        ..DeterminismConfig::default()
    };

    for &dim in &[1usize, 4usize] {
        let (x, kinds, y) = make_mixed_vector_dataset(n_rows, dim, 3505 + dim as u64);
        let view = RowMajorView::try_new(&x, n_rows, 8).unwrap();
        let (dataset, mappers) =
            QuantizedDataset::from_block(RowBlockView::from(view), &kinds, &binning, &det, &pool)
                .unwrap();

        // Explicit disjoint I_1 (75%) and I_2 (25%) forcing aggressive pruning of empty I_2 leaves.
        let i1: Vec<u32> = (0..96u32).collect();
        let i2: Vec<u32> = (96..128u32).collect();
        let splits = [TreeSampleSplit::Honest {
            structure_rows: &i1,
            estimation_rows: &i2,
        }];

        // Corrupt I_1 targets in `y_for_estimator` to prove ZERO I_1 leakage into terminal leaves!
        let mut y_for_estimator = y.clone();
        for r in 0..96 {
            for d in 0..dim {
                y_for_estimator[r * dim + d] = 1.0e9;
            }
        }

        let relabeler = WeightedTargetsRelabeler::try_new(&y, n_rows, dim, None).unwrap();
        let rule = MultiDimVarianceSplitRule::new(dim, dim);
        let est_clean = IdentityLeafMeanEstimator::with_dim(&y, dim).unwrap();
        let est_corrupted_i1 = IdentityLeafMeanEstimator::with_dim(&y_for_estimator, dim).unwrap();

        let builder = MultiChannelCustomForestBuilder::new(1)
            .with_max_depth(12)
            .with_min_samples_split(2)
            .with_min_samples_leaf(1)
            .with_max_features(MaxFeatures::All)
            .with_seed(3505);

        let m_clean = builder
            .fit_quantized_splits_with_pool(
                &dataset,
                &mappers,
                &splits,
                &rule,
                &relabeler,
                &est_clean,
                &(),
                None,
                &pool,
            )
            .unwrap();
        let m_corrupt = builder
            .fit_quantized_splits_with_pool(
                &dataset,
                &mappers,
                &splits,
                &rule,
                &relabeler,
                &est_corrupted_i1,
                &(),
                None,
                &pool,
            )
            .unwrap();

        assert!(m_clean.is_honest());
        // Verify zero empty I_2 leaves and valid sample_count/sum_hess on every surviving node.
        let tree = &m_clean.ensemble().flat_trees().unwrap()[0];
        let stats = tree.stats().expect("stats must exist");
        for (idx, st) in stats.iter().enumerate() {
            assert!(
                st.sample_count >= 1 && st.sum_hess > 0.0,
                "dim={dim} node {idx} failed non-empty honest invariant: {st:?}"
            );
        }
        assert_eq!(stats[0].sample_count, 32);

        // Predictions must be 0-ULP identical despite +1e9 corruption of I_1 targets!
        let p_clean = m_clean.predict_quantized(&dataset).unwrap();
        let p_corrupt = m_corrupt.predict_quantized(&dataset).unwrap();
        for (a, b) in p_clean.iter().zip(p_corrupt.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        // Degenerate zero-weight I_2 root stump guard: all I_2 rows have weight 0.0!
        let mut zero_i2_weights = vec![1.0_f64; n_rows];
        for w in &mut zero_i2_weights[96..128] {
            *w = 0.0;
        }
        let m_zero = builder
            .fit_quantized_splits_with_pool(
                &dataset,
                &mappers,
                &splits,
                &rule,
                &relabeler,
                &est_clean,
                &(),
                Some(WeightSlice::from_f64(&zero_i2_weights)),
                &pool,
            )
            .unwrap();
        let ztree = &m_zero.ensemble().flat_trees().unwrap()[0];
        assert_eq!(
            ztree.num_leaves(),
            1,
            "zero-weight I_2 must collapse to root stump"
        );
        let zstats = ztree.stats().unwrap();
        assert_eq!(zstats.len(), 1);
        assert_eq!(zstats[0].sample_count, 32);
        assert_eq!(zstats[0].sum_hess, 0.0);
        let zp = m_zero.predict_quantized(&dataset).unwrap();
        assert!(zp.iter().all(|v| v.is_finite()));
    }
}

// ============================================================================
// B6: Vector OOB Manual Oracle (0-ULP 1T == 4T) & Advanced Sampling Strategies
// ============================================================================

#[test]
fn b6_vector_oob_oracle_and_advanced_sampling() {
    let n_rows = 120usize;
    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(4).unwrap();
    let binning = BinningConfig::default().with_max_bin(16);
    let det = DeterminismConfig {
        seed: 3606,
        deterministic: true,
        ..DeterminismConfig::default()
    };

    let (x, kinds, y3) = make_mixed_vector_dataset(n_rows, 3, 3606);
    let view = RowMajorView::try_new(&x, n_rows, 8).unwrap();
    let (dataset, mappers) =
        QuantizedDataset::from_block(RowBlockView::from(view), &kinds, &binning, &det, &pool1)
            .unwrap();

    let relabeler = WeightedTargetsRelabeler::try_new(&y3, n_rows, 3, None).unwrap();
    let rule = MultiDimVarianceSplitRule::new(3, 3);
    let estimator = IdentityLeafMeanEstimator::with_dim(&y3, 3).unwrap();

    // 1. Upfront rejection of full without-replacement OOB (`bootstrap=false, max_samples=None`).
    let bad_oob = MultiChannelCustomForestBuilder::new(4)
        .with_bootstrap(false)
        .with_oob_predictions(true)
        .fit_quantized_with_pool(
            &dataset,
            &mappers,
            &rule,
            &relabeler,
            &estimator,
            &(),
            None,
            None,
            &pool1,
        );
    assert!(matches!(
        bad_oob,
        Err(MultiChannelCustomFitError::Arbor(
            ArborError::InvalidConfig {
                field: "oob_predictions",
                ..
            }
        ))
    ));

    // 2. Exact manual OOB oracle using explicit external `TreeSampleSplit::Honest` splits
    //    (including a row `r = 0` that is ALWAYS in-bag across every tree so `oob_counts[0] == 0`
    //    and `oob_predictions[0..3]` must be `[NaN, NaN, NaN]`!).
    let i1_t0: Vec<u32> = (0..40).collect();
    let i2_t0: Vec<u32> = (40..70).collect();
    let i1_t1: Vec<u32> = (0..30).chain(70..95).collect();
    let i2_t1: Vec<u32> = (30..50).collect();
    let i1_t2: Vec<u32> = (0..25).chain(60..100).collect();
    let i2_t2: Vec<u32> = (100..118).collect();
    let ext_splits = [
        TreeSampleSplit::Honest {
            structure_rows: &i1_t0,
            estimation_rows: &i2_t0,
        },
        TreeSampleSplit::Honest {
            structure_rows: &i1_t1,
            estimation_rows: &i2_t1,
        },
        TreeSampleSplit::Honest {
            structure_rows: &i1_t2,
            estimation_rows: &i2_t2,
        },
    ];

    let builder = MultiChannelCustomForestBuilder::new(3)
        .with_max_depth(5)
        .with_min_samples_leaf(2)
        .with_oob_predictions(true)
        .with_seed(3606);
    let m_ext_1 = builder
        .with_threads(1)
        .fit_quantized_splits_with_pool(
            &dataset,
            &mappers,
            &ext_splits,
            &rule,
            &relabeler,
            &estimator,
            &(),
            None,
            &pool1,
        )
        .unwrap();
    let m_ext_4 = builder
        .with_threads(4)
        .fit_quantized_splits_with_pool(
            &dataset,
            &mappers,
            &ext_splits,
            &rule,
            &relabeler,
            &estimator,
            &(),
            None,
            &pool4,
        )
        .unwrap();

    // Build per-tree manual unscaled predictions by fitting each single tree with `n_trees = 1`.
    let single_models: Vec<FittedMultiChannelCustomForest> = ext_splits
        .iter()
        .enumerate()
        .map(|(t, &sp)| {
            MultiChannelCustomForestBuilder::new(1)
                .with_max_depth(5)
                .with_min_samples_leaf(2)
                .with_seed(3606)
                .fit_quantized_splits_with_pool(
                    &dataset,
                    &mappers,
                    &[sp],
                    &rule,
                    &relabeler,
                    &estimator,
                    &(),
                    None,
                    &pool1,
                )
                .unwrap_or_else(|e| panic!("single tree {t} failed: {e:?}"))
        })
        .collect();
    let single_preds: Vec<Vec<f64>> = single_models
        .iter()
        .map(|m| m.predict_quantized(&dataset).unwrap())
        .collect();

    let in_bag_sets: Vec<HashSet<u32>> = ext_splits
        .iter()
        .map(|sp| match *sp {
            TreeSampleSplit::InBag { rows } => rows.iter().copied().collect(),
            TreeSampleSplit::Honest {
                structure_rows,
                estimation_rows,
            } => structure_rows
                .iter()
                .chain(estimation_rows.iter())
                .copied()
                .collect(),
        })
        .collect();

    let oob_p1 = m_ext_1.oob_predictions().unwrap();
    let oob_c1 = m_ext_1.oob_counts().unwrap();
    let oob_p4 = m_ext_4.oob_predictions().unwrap();
    let oob_c4 = m_ext_4.oob_counts().unwrap();
    assert_eq!(oob_c1, oob_c4);
    assert_eq!(oob_c1[0], 0, "row 0 is in-bag for all 3 trees");
    for d in 0..3 {
        assert!(oob_p1[d].is_nan());
        assert!(oob_p4[d].is_nan());
    }

    for r in 0..n_rows {
        let mut cnt = 0u32;
        let mut sum = [0.0_f64; 3];
        for t in 0..3 {
            if !in_bag_sets[t].contains(&(r as u32)) {
                cnt += 1;
                for d in 0..3 {
                    sum[d] += single_preds[t][r * 3 + d];
                }
            }
        }
        assert_eq!(oob_c1[r], cnt);
        if cnt == 0 {
            for d in 0..3 {
                assert!(oob_p1[r * 3 + d].is_nan());
            }
        } else {
            for d in 0..3 {
                let exp = if cnt == 1 {
                    sum[d]
                } else {
                    sum[d] / f64::from(cnt)
                };
                assert_eq!(oob_p1[r * 3 + d].to_bits(), exp.to_bits());
                assert_eq!(oob_p4[r * 3 + d].to_bits(), exp.to_bits());
            }
        }
    }

    // 3. Clustered + Honest + OOB + Stratified + paired_group_size + TreeSamplePlan provenance.
    let cluster_ids: Vec<u32> = (0..n_rows).map(|r| (r / 6) as u32).collect(); // 20 clusters of 6
    let clustered = SamplingStrategy::Clustered {
        cluster_ids: cluster_ids.clone(),
    };
    let m_clust = MultiChannelCustomForestBuilder::new(8)
        .with_max_depth(5)
        .with_min_samples_leaf(2)
        .with_bootstrap(false)
        .with_max_samples(SubsampleSpec::Fraction(0.4))
        .with_honesty(HonestConfig::default())
        .with_paired_group_size(2)
        .with_oob_predictions(true)
        .with_seed(3606)
        .fit_quantized_with_pool(
            &dataset,
            &mappers,
            &rule,
            &relabeler,
            &estimator,
            &(),
            None,
            Some(&clustered),
            &pool4,
        )
        .unwrap();
    let prov = m_clust
        .group_provenance()
        .expect("paired_group_size=2 must populate provenance");
    assert_eq!(prov.n_trees(), 8);
    assert_eq!(prov.paired_group_size(), 2);
    assert_eq!(prov.n_groups(), 4);
    assert!(m_clust.oob_counts().unwrap().iter().any(|&c| c > 0));
    // Verify cluster atomicity: within each cluster, all 6 rows have identical OOB counts!
    let c_cnts = m_clust.oob_counts().unwrap();
    for cl in 0..20 {
        let base = c_cnts[cl * 6];
        for k in 1..6 {
            assert_eq!(
                c_cnts[cl * 6 + k],
                base,
                "cluster {cl} split across in-bag / OOB boundary!"
            );
        }
    }

    // Stratified + TreeSamplePlan path.
    let strata: Vec<u32> = (0..n_rows).map(|r| (r % 4) as u32).collect();
    let stratified = SamplingStrategy::Stratified { strata };
    let plan = TreeSamplePlan::generate(
        n_rows,
        6,
        true,
        None,
        Some(HonestConfig::default()),
        &stratified,
        Some(2),
        3606,
    )
    .unwrap();
    let m_plan = MultiChannelCustomForestBuilder::new(6)
        .with_max_depth(5)
        .with_min_samples_leaf(2)
        .with_oob_predictions(true)
        .with_seed(3606)
        .fit_quantized_with_plan_pool(
            &dataset,
            &mappers,
            &plan,
            &rule,
            &relabeler,
            &estimator,
            &(),
            None,
            &pool4,
        )
        .unwrap();
    assert_eq!(m_plan.group_provenance(), plan.group_provenance());
    assert!(m_plan.oob_counts().unwrap().iter().any(|&c| c > 0));
}

// ============================================================================
// B7: Scale Equivariance (1e-50..1e13), Deterministic Tie-Breaking &
//     Lowest-tree_idx Error Propagation
// ============================================================================

#[test]
fn b7_scale_equivariance_tie_breaking_and_lowest_tree_idx_error() {
    let n_rows = 128usize;
    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(4).unwrap();
    let binning = BinningConfig::default().with_max_bin(16);
    let det = DeterminismConfig {
        seed: 3707,
        deterministic: true,
        ..DeterminismConfig::default()
    };

    // 1. Scale equivariance across `alpha in {1e-50, 1e-9, 1.0, 1e8, 1e13}` under default F64.
    let (x, kinds, y_base) = make_mixed_vector_dataset(n_rows, 2, 3707);
    let view = RowMajorView::try_new(&x, n_rows, 8).unwrap();
    let (dataset, mappers) =
        QuantizedDataset::from_block(RowBlockView::from(view), &kinds, &binning, &det, &pool1)
            .unwrap();

    // Scale-invariant normalized variance reduction rule (divides by parent variance scale so
    // `min_split_score = 0.0` threshold never drops `1e-50` splits!).
    struct ScaleInvariantRule;
    impl MultiChannelHistogramSplitRule<()> for ScaleInvariantRule {
        type Scratch = [f64; 3];
        type Error = Infallible;
        fn make_scratch(&self, _: usize, _: usize) -> Result<Self::Scratch, Self::Error> {
            Ok([0.0; 3])
        }
        fn score_histogram(
            &self,
            node: &MultiChannelHistogramNodeContext<'_>,
            feature: &MultiChannelFeatureHistogramView<'_>,
            _ctx: &(),
            _cat: &mut [u64],
            scratch: &mut Self::Scratch,
        ) -> Result<Option<HistogramSplitChoice>, Self::Error> {
            if feature.meta.kind != FeatureKind::Numerical || feature.meta.has_missing {
                return Ok(None);
            }
            let k_fin = usize::from(feature.meta.num_non_missing_bins());
            *scratch = [0.0; 3];
            let mut lc = 0u32;
            let mut best: Option<HistogramSplitChoice> = None;
            let wp = node.node_sums[2];
            for b in 0..k_fin.saturating_sub(1) {
                let cb = feature.counts[b];
                if cb > 0 {
                    lc += cb;
                    let bs = feature.bin_sums(b);
                    for ch in 0..3 {
                        scratch[ch] += bs[ch];
                    }
                }
                let rc = node.sample_count.saturating_sub(lc);
                let wl = scratch[2];
                let wr = wp - wl;
                if lc < node.min_samples_leaf
                    || rc < node.min_samples_leaf
                    || wl <= 0.0
                    || wr <= 0.0
                {
                    continue;
                }
                let mut sum_sq = 0.0_f64;
                let mut ref_scale = 0.0_f64;
                for d in 0..2 {
                    let sl = scratch[d];
                    let sr = node.node_sums[d] - sl;
                    let delta = sl / wl - sr / wr;
                    sum_sq += delta * delta;
                    ref_scale += (sl / wl).abs() + (sr / wr).abs();
                }
                if ref_scale == 0.0 {
                    continue;
                }
                // Dimensionless normalized score in `[0, inf)` so `1e-50^2` never underflows!
                let norm = ref_scale;
                let d0 = (scratch[0] / wl - (node.node_sums[0] - scratch[0]) / wr) / norm;
                let d1 = (scratch[1] / wl - (node.node_sums[1] - scratch[1]) / wr) / norm;
                let score = ((wl * wr) / wp) * (d0 * d0 + d1 * d1);
                let _ = sum_sq;
                if score.is_finite() && score > 1e-12 && best.is_none_or(|p| score > p.score) {
                    best = Some(HistogramSplitChoice {
                        kind: HistogramSplitKind::Numerical {
                            threshold_bin: b as u16,
                        },
                        default_left: None,
                        score,
                    });
                }
            }
            Ok(best)
        }
    }

    let fit_at_scale = |alpha: f64| -> Vec<f64> {
        let y_scaled: Vec<f64> = y_base.iter().map(|&v| v * alpha).collect();
        let rel = WeightedTargetsRelabeler::try_new(&y_scaled, n_rows, 2, None).unwrap();
        let est = IdentityLeafMeanEstimator::with_dim(&y_scaled, 2).unwrap();
        let m = MultiChannelCustomForestBuilder::new(6)
            .with_max_depth(5)
            .with_min_samples_leaf(3)
            .with_seed(3707)
            .fit_quantized_with_pool(
                &dataset,
                &mappers,
                &ScaleInvariantRule,
                &rel,
                &est,
                &(),
                None,
                None,
                &pool1,
            )
            .unwrap();
        m.predict_quantized(&dataset).unwrap()
    };

    let p_ref = fit_at_scale(1.0);
    for &alpha in &[1.0e-50_f64, 1.0e-9, 1.0e8, 1.0e13] {
        let p_s = fit_at_scale(alpha);
        assert!(
            p_s.iter().any(|&v| v.abs() > 0.0),
            "scale {alpha:e} underflowed to all zeros!"
        );
        for (i, (&got, &r)) in p_s.iter().zip(p_ref.iter()).enumerate() {
            let exp = r * alpha;
            let rel_err = (got - exp).abs() / exp.abs().max(alpha * 1e-12);
            assert!(
                rel_err < 1e-10,
                "scale {alpha:e} idx {i}: exp={exp:e}, got={got:e}, rel_err={rel_err:e}"
            );
        }
    }

    // 2. Deterministic tie-breaking: 3 identical cloned numerical columns -> must pick feature 0,
    //    lowest threshold_bin, and `default_left = true` over `false`!
    let mut x_tie = vec![0.0_f32; 64 * 3];
    for r in 0..64 {
        let v = if r % 8 == 0 { f32::NAN } else { (r % 4) as f32 };
        x_tie[r * 3] = v;
        x_tie[r * 3 + 1] = v;
        x_tie[r * 3 + 2] = v;
    }
    let tie_view = RowMajorView::try_new(&x_tie, 64, 3).unwrap();
    let (tie_ds, tie_mappers) = QuantizedDataset::from_block(
        RowBlockView::from(tie_view),
        &[FeatureKind::Numerical; 3],
        &binning,
        &det,
        &pool1,
    )
    .unwrap();

    struct ConstantScoreTieRule;
    impl MultiChannelHistogramSplitRule<()> for ConstantScoreTieRule {
        type Scratch = ();
        type Error = Infallible;
        fn make_scratch(&self, _: usize, _: usize) -> Result<(), Infallible> {
            Ok(())
        }
        fn score_histogram(
            &self,
            node: &MultiChannelHistogramNodeContext<'_>,
            feature: &MultiChannelFeatureHistogramView<'_>,
            _ctx: &(),
            _cat: &mut [u64],
            _scratch: &mut (),
        ) -> Result<Option<HistogramSplitChoice>, Infallible> {
            // Return identical score `1.0` for every valid feature, with `default_left = true`
            // on feature 0 and `default_left = false` on features 1..2; tie-breaker must pick
            // feature 0 and `default_left = true`.
            let k_fin = usize::from(feature.meta.num_non_missing_bins());
            let mut lc = 0u32;
            for b in 0..k_fin.saturating_sub(1) {
                lc += feature.counts[b];
                let rc = node.sample_count.saturating_sub(lc);
                if lc >= node.min_samples_leaf && rc >= node.min_samples_leaf {
                    return Ok(Some(HistogramSplitChoice {
                        kind: HistogramSplitKind::Numerical {
                            threshold_bin: b as u16,
                        },
                        default_left: Some(feature.feature == 0),
                        score: 1.0,
                    }));
                }
            }
            Ok(None)
        }
    }
    let y_tie = vec![1.0_f64; 64];
    let rel_tie = WeightedTargetsRelabeler::try_new(&y_tie, 64, 1, None).unwrap();
    let est_tie = IdentityLeafMeanEstimator::new(Some(&y_tie));
    let tie_model = MultiChannelCustomForestBuilder::new(1)
        .with_max_depth(1)
        .with_min_samples_leaf(2)
        .with_bootstrap(false)
        .fit_quantized_with_pool(
            &tie_ds,
            &tie_mappers,
            &ConstantScoreTieRule,
            &rel_tie,
            &est_tie,
            &(),
            None,
            None,
            &pool1,
        )
        .unwrap();
    let root = tie_model.ensemble().flat_trees().unwrap()[0].nodes()[0];
    assert!(!root.is_leaf());
    assert_eq!(root.feature, 0);
    assert!(root.default_left());

    // 3. Lowest-`tree_idx` error propagation across `Rule`, `Relabeler`, and `Estimator` under 1T == 4T!
    #[derive(Debug, PartialEq, Eq)]
    struct FailAt(usize);

    struct FailRule;
    impl MultiChannelHistogramSplitRule<()> for FailRule {
        type Scratch = ();
        type Error = FailAt;
        fn make_scratch(&self, _: usize, _: usize) -> Result<(), FailAt> {
            Ok(())
        }
        fn prepare_node(
            &self,
            node: &MultiChannelHistogramNodeContext<'_>,
            _: &(),
            _: &mut (),
        ) -> Result<bool, FailAt> {
            if node.tree_idx == 3 || node.tree_idx == 7 {
                return Err(FailAt(node.tree_idx));
            }
            Ok(false)
        }
        fn score_histogram(
            &self,
            _: &MultiChannelHistogramNodeContext<'_>,
            _: &MultiChannelFeatureHistogramView<'_>,
            _: &(),
            _: &mut [u64],
            _: &mut (),
        ) -> Result<Option<HistogramSplitChoice>, FailAt> {
            Ok(None)
        }
    }

    struct FailRelabeler;
    impl MultiChannelNodeRelabeler<()> for FailRelabeler {
        type Scratch = ();
        type Error = FailAt;
        fn num_channels(&self, _: &()) -> usize {
            2
        }
        fn make_scratch(&self, _: usize, _: usize) -> Result<(), FailAt> {
            Ok(())
        }
        fn relabel_node(
            &self,
            node: &NodeSplitContext<'_>,
            _: &(),
            out: &mut [f64],
            _: &mut (),
        ) -> Result<bool, FailAt> {
            if node.tree_idx == 3 || node.tree_idx == 7 {
                return Err(FailAt(node.tree_idx));
            }
            out.fill(1.0);
            Ok(false)
        }
    }

    struct FailEstimator;
    impl LeafValueEstimator<()> for FailEstimator {
        type Scratch = ();
        type Error = FailAt;
        fn leaf_vector_dim(&self, _: &()) -> usize {
            2
        }
        fn make_scratch(&self, _: usize, _: usize) -> Result<(), FailAt> {
            Ok(())
        }
        fn estimate_leaf(
            &self,
            leaf: &LeafEstimationContext<'_>,
            _: &(),
            out: &mut [f64],
            _: &mut (),
        ) -> Result<(), FailAt> {
            if leaf.tree_idx == 3 || leaf.tree_idx == 7 {
                return Err(FailAt(leaf.tree_idx));
            }
            out.fill(0.0);
            Ok(())
        }
    }

    let ok_rel = WeightedTargetsRelabeler::try_new(&y_base, n_rows, 2, None).unwrap();
    let ok_est = IdentityLeafMeanEstimator::with_dim(&y_base, 2).unwrap();
    let ok_rule = MultiDimVarianceSplitRule::new(2, 2);
    let err_builder = MultiChannelCustomForestBuilder::new(12)
        .with_max_depth(3)
        .with_seed(3707);

    for pool in [&pool1, &pool4] {
        let e_rule = err_builder.fit_quantized_with_pool(
            &dataset,
            &mappers,
            &FailRule,
            &ok_rel,
            &ok_est,
            &(),
            None,
            None,
            pool,
        );
        assert!(matches!(
            e_rule,
            Err(MultiChannelCustomFitError::Rule(FailAt(3)))
        ));

        let e_rel = err_builder.fit_quantized_with_pool(
            &dataset,
            &mappers,
            &ok_rule,
            &FailRelabeler,
            &ok_est,
            &(),
            None,
            None,
            pool,
        );
        assert!(matches!(
            e_rel,
            Err(MultiChannelCustomFitError::Relabeler(FailAt(3)))
        ));

        let e_est = err_builder.fit_quantized_with_pool(
            &dataset,
            &mappers,
            &ok_rule,
            &ok_rel,
            &FailEstimator,
            &(),
            None,
            None,
            pool,
        );
        assert!(matches!(
            e_est,
            Err(MultiChannelCustomFitError::Estimator(FailAt(3)))
        ));
    }
}

// ============================================================================
// B8 (Cap Fallback Parity): 32 MiB/worker Pool Cap Fallback (`slot_cap == 0`)
// ============================================================================

#[test]
fn b8_pool_32mib_cap_fallback_parity() {
    // Create 64 non-trivial features x 64 bins each -> `total_padded_bins >= 64 * 64 = 4096`.
    // With `C = 1200` channels, one slot costs `4096 * 1200 * 8 = 39.3 MiB > 32 MiB`,
    // cleanly triggering the `slot_cap == 0` single-feature fallback without blowing memory!
    let n_rows = 128usize;
    let n_cols = 64usize;
    let mut rng = Xoshiro256PlusPlus::from_seed(3808);
    let mut x = vec![0.0_f32; n_rows * n_cols];
    let mut y = vec![0.0_f64; n_rows];
    for r in 0..n_rows {
        for c in 0..n_cols {
            x[r * n_cols + c] = (rng.next_f64() * 100.0) as f32;
        }
        y[r] = f64::from(x[r * n_cols]) - 0.5 * f64::from(x[r * n_cols + 1]);
    }
    let view = RowMajorView::try_new(&x, n_rows, n_cols).unwrap();
    let pool = ThreadPool::new(2).unwrap();
    let binning = BinningConfig::default().with_max_bin(64);
    let det = DeterminismConfig {
        seed: 3808,
        deterministic: true,
        ..DeterminismConfig::default()
    };
    let (dataset, mappers) = QuantizedDataset::from_block(
        RowBlockView::from(view),
        &vec![FeatureKind::Numerical; n_cols],
        &binning,
        &det,
        &pool,
    )
    .unwrap();

    let c_big = 1_600usize;
    let rule = GeneralChannelRule { c_channels: c_big };
    let rel_inv = ConfigurableChannelRelabeler::<true> {
        c_channels: c_big,
        targets: &y,
        inject_cancel_last_channel: false,
    };
    let est = IdentityLeafMeanEstimator::new(Some(&y));

    let builder = MultiChannelCustomForestBuilder::new(2)
        .with_max_depth(3)
        .with_min_samples_leaf(4)
        .with_max_features(MaxFeatures::All)
        .with_seed(3808);

    let ws = MultiChannelCustomForestWorkspace::try_new(
        builder,
        &dataset,
        &mappers,
        &rule,
        &rel_inv,
        &est,
        &(),
        None,
        None,
        2,
    )
    .unwrap();
    assert_eq!(
        ws.histogram_slot_cap(),
        0,
        "expected 32 MiB/worker cap to force single-feature fallback (slot_cap == 0)"
    );
    assert!(!ws.uses_histogram_subtraction());

    let model = builder
        .fit_quantized_with_pool(
            &dataset,
            &mappers,
            &rule,
            &rel_inv,
            &est,
            &(),
            None,
            None,
            &pool,
        )
        .unwrap();
    let preds = model.predict_quantized(&dataset).unwrap();
    assert!(preds.iter().all(|v| v.is_finite()));
    assert!(model.ensemble().flat_trees().unwrap()[0].num_leaves() >= 2);
}
