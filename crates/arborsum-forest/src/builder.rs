//! Shared zero-allocation forest tree builder, parallelism engine, and `0`-ULP OOB evaluator.
//!
//! Key architectural invariants implemented in this module:
//! - **Per-Tree Independent PRNG Streams:** Tree `t` derives `master_rng.fork_stream(t as u64)`,
//!   decoupling bootstrap sampling, feature subsampling, and ExtraTrees random cuts completely
//!   from thread count and dynamic work-stealing schedules (`0`-ULP `1T == NT`).
//! - **Monotone Bagged `DoubleIndexBuf` (`M7-Trap-FOR-02`):** Bootstrap multiplicities
//!   $m_i \sim \text{Multinomial}(N_{\text{boot}}, 1/N)$ are expanded in one $O(N)$ counting-sort
//!   pass into `indices.active_mut()[0..N_boot]`, preserving monotone non-decreasing order for
//!   `DataPartition` and sparse/EFB histogram kernels while keeping `base_gh` immutable.
//! - **Dual-Path Adaptive Builder (`M7-Trap-FOR-03`):** Uses smaller-first DFS with guarded
//!   `HistogramPool` / `ClassHistPool` subtraction when `mtry >= n_non_trivial_features` (bounded
//!   to $\le 34$ slots even on depth-64 caterpillar trees), and a 1-slot L1d-resident lazy
//!   Fisher-Yates scanner when `mtry < n_non_trivial_features` (skipping node-constant features
//!   without wasting `mtry` draws).
//! - **Row-Parallel `0`-ULP OOB Evaluation (`M7-Trap-FOR-05`):** Evaluates compact `QuantTree`s
//!   in strict ascending `t = 0..T` order per row across disjoint row chunks, requiring zero raw
//!   floats and guaranteeing bit-identical OOB predictions & scores across `1T == NT`.

use std::sync::Mutex;

use arborsum_core::kernels::{axpy, neumaier_sum, scal};
use arborsum_core::{
    AlignedVec, ArborError, BinMapperKind, BinMappers, BundledColumn, CacheLineAligned,
    DataPartition, DeterminismConfig, DoubleIndexBuf, ExecutionGroup, FeatureBundle, FeatureColumn,
    FeatureColumnMeta, FeatureKind, FeatureSplit, FlatTree, FloatSlice, GradHess, GradHessF64,
    GradHessPrecision, GradSample, HistBin, HistogramPool, KernelBackend, LEAF_NODE_INDEX,
    LeafHistLayout, NodeRange, OrderedGradBuf, OrderedGradBufF64, PerThreadScratch, PostTransform,
    QuantizedDataset, Result, SplitDecision, SplitKind, SubtractionStatus, ThreadPool,
    TreeEnsemble, TreeNode, TreeNodeStat, Xoshiro256PlusPlus, build_column_histogram_indexed,
    build_column_histogram_indexed_f64, canonicalize_f64, gather_ordered_grads,
    gather_ordered_grads_f64, subtract_histograms_in_place,
};

use crate::config::{
    ClassificationCriterion, HonestConfig, MAX_FOREST_DEPTH, MaxFeatures, SamplingStrategy,
    SubsampleSpec,
};
use crate::impurity::{
    CutSelection, ForestTask, MAX_RAW_CAT_BITSET_ID, MIN_SPLIT_GAIN_EPS, PreparedGradHess,
    ScalarNodeStats, SplitCandidate, SplitEvalParams, SplitEvalScratch, binary_node_impurity,
    bitset_contains, encode_raw_categorical_bitset, evaluate_multiclass_feature,
    evaluate_scalar_feature, multiclass_node_impurity, prepare_classification_targets,
    prepare_regression_targets,
};
use crate::membership::{ForestLeafMembership, TreeLeafMembership};
use crate::sampling::{PreparedSamplingContext, SamplingScratch, TreeGroupProvenance};

/// Magnitude cancellation ratio limit (`2^20`, retaining >= 32 valid `f64` mantissa bits).
const CANCELLATION_RATIO_LIMIT: f64 = 1_048_576.0;

/// Maximum stack-allocated parallel dispatch wave width (zero heap allocations).
const MAX_WAVE_SLOTS: usize = 64;

/// Minimum `(node_rows * execution_groups)` histogram cell-updates per active worker thread
/// required to amortize fork-join barrier synchronization and ordered-grad cache fills in
/// standalone histogram CART (`n_trees == 1`).
const MIN_HIST_CART_WORK_PER_THREAD: usize = 32_768;

/// Computes the work-proportional active worker count (`1..=pool_threads.min(n_groups)`) for
/// intra-node feature-parallel standalone histogram CART.
#[inline]
fn hist_cart_node_threads(pool_threads: usize, node_rows: usize, n_groups: usize) -> usize {
    if pool_threads <= 1 || n_groups <= 1 || node_rows < 256 {
        return 1;
    }
    let total_work = node_rows.saturating_mul(n_groups);
    let work_threads = total_work / MIN_HIST_CART_WORK_PER_THREAD;
    pool_threads.min(n_groups).min(work_threads).max(1)
}

/// Maximum per-worker `ClassHistPool` memory budget (`32 MiB`) before transparently switching to
/// the L1d-compact 1-slot multiclass path.
const MAX_MC_POOL_BYTES_PER_WORKER: usize = 32 * 1024 * 1024;

/// Soft cap on eager per-tree categorical bitset capacity (`4 MiB` = `524_288` `u64` words).
const MAX_EAGER_CAT_WORDS: usize = 524_288;

/// Internal unified specification driving CART, Random Forest, and ExtraTrees training.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ForestTrainSpec {
    pub n_trees: u32,
    pub max_depth: u32,
    pub min_samples_split: u32,
    pub min_samples_leaf: u32,
    pub max_features: MaxFeatures,
    pub min_impurity_decrease: f64,
    pub bootstrap: bool,
    pub max_samples: Option<SubsampleSpec>,
    pub oob_score: bool,
    pub cut_selection: CutSelection,
    pub grad_hess_precision: GradHessPrecision,
    pub honesty: Option<HonestConfig>,
    pub paired_group_size: Option<usize>,
    pub leaf_membership: bool,
    pub soft_binary_targets: bool,
    pub zero_gain_balanced_tiebreak: bool,
    pub determinism: DeterminismConfig,
}

/// Validates honest sample split sizes upfront and returns `(n_struct, n_est, p_1, p_2)`.
pub(crate) fn resolve_honest_sizes(
    n_rows: usize,
    n_draw: usize,
    bootstrap: bool,
    honesty: Option<HonestConfig>,
) -> Result<(usize, usize, usize, usize)> {
    let Some(h) = honesty else {
        return Ok((n_draw, 0, 0, 0));
    };
    h.validate()?;
    let n_1 = ((n_draw as f64) * h.split_fraction).round() as usize;
    let n_2 = n_draw.saturating_sub(n_1);
    if n_rows < 2 || n_1 < 1 || n_2 < 1 {
        return Err(ArborError::InvalidData {
            context: "honesty",
            reason: format!(
                "honest splitting requires n_rows >= 2, n_struct >= 1, and n_est >= 1 (got n_rows={n_rows}, n_draw={n_draw}, n_struct={n_1}, n_est={n_2})"
            ),
        });
    }
    if bootstrap {
        let p_1 = ((n_rows as f64) * h.split_fraction).round() as usize;
        let p_2 = n_rows.saturating_sub(p_1);
        if p_1 < 1 || p_2 < 1 {
            return Err(ArborError::InvalidData {
                context: "honesty",
                reason: format!(
                    "bootstrap honest splitting requires candidate pool sizes p_1 >= 1 and p_2 >= 1 (got n_rows={n_rows}, p_1={p_1}, p_2={p_2})"
                ),
            });
        }
        Ok((n_1, n_2, p_1, p_2))
    } else {
        Ok((n_1, n_2, 0, 0))
    }
}

/// Validates per-column [`FeatureKind`] descriptors before quantization or fitting.
pub(crate) fn validate_feature_kinds(kinds: &[FeatureKind], expected_cols: usize) -> Result<()> {
    if kinds.len() != expected_cols {
        return Err(ArborError::ShapeMismatch {
            context: "forest::feature_kinds",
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

/// Validates compatibility between a pre-quantized [`QuantizedDataset`] and its [`BinMappers`].
pub(crate) fn validate_dataset_and_mappers(
    dataset: &QuantizedDataset,
    mappers: &BinMappers,
) -> Result<()> {
    const CTX: &str = "forest::validate_dataset_and_mappers";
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

/// Precomputed EFB bundle LUT metadata aligned with [`LeafHistLayout`].
#[derive(Clone, Debug)]
struct BundleHistMeta {
    group_slot_start: usize,
    group_slot_len: usize,
    eb_to_rel_slot_bin: AlignedVec<u32, 64>,
}

/// Pre-allocated contiguous multiclass histogram pool (`K >= 3`) supporting zero-allocation
/// smaller-first DFS subtraction with exact per-class integer count tracking.
#[derive(Clone, Debug)]
struct ClassHistPool {
    num_slots: usize,
    bins_per_slot: usize,
    num_classes: usize,
    weights: Vec<f64>,
    class_counts: Vec<u32>,
    counts: Vec<u32>,
}

impl ClassHistPool {
    fn new(num_slots: usize, bins_per_slot: usize, num_classes: usize) -> Self {
        let total_bins = num_slots * bins_per_slot;
        let total_cw = total_bins * num_classes;
        Self {
            num_slots,
            bins_per_slot,
            num_classes,
            weights: vec![0.0_f64; total_cw],
            class_counts: vec![0u32; total_cw],
            counts: vec![0u32; total_bins],
        }
    }

    #[inline]
    fn slot_mut(&mut self, slot: usize) -> (&mut [f64], &mut [u32], &mut [u32]) {
        let bin_start = slot * self.bins_per_slot;
        let bin_end = bin_start + self.bins_per_slot;
        let cw_start = bin_start * self.num_classes;
        let cw_end = bin_end * self.num_classes;
        (
            &mut self.weights[cw_start..cw_end],
            &mut self.class_counts[cw_start..cw_end],
            &mut self.counts[bin_start..bin_end],
        )
    }

    #[inline]
    fn slot_ref(&self, slot: usize) -> (&[f64], &[u32]) {
        let bin_start = slot * self.bins_per_slot;
        let bin_end = bin_start + self.bins_per_slot;
        let cw_start = bin_start * self.num_classes;
        let cw_end = bin_end * self.num_classes;
        (
            &self.weights[cw_start..cw_end],
            &self.counts[bin_start..bin_end],
        )
    }

    /// In-place guarded subtraction: `parent_slot -= small_slot`.
    fn subtract_in_place(&mut self, parent_slot: usize, small_slot: usize) -> SubtractionStatus {
        debug_assert!(parent_slot != small_slot);
        debug_assert!(parent_slot < self.num_slots && small_slot < self.num_slots);
        let k = self.num_classes;
        let bin_stride = self.bins_per_slot;
        let cw_stride = bin_stride * k;

        let (p_w, s_w) = split_two_disjoint(&mut self.weights, cw_stride, parent_slot, small_slot);
        let (p_cc, s_cc) =
            split_two_disjoint(&mut self.class_counts, cw_stride, parent_slot, small_slot);
        let (p_cnt, s_cnt) =
            split_two_disjoint(&mut self.counts, bin_stride, parent_slot, small_slot);

        let mut needs_recompute = false;
        for b in 0..bin_stride {
            let pc = p_cnt[b];
            let sc = s_cnt[b];
            if pc < sc {
                return SubtractionStatus::NeedsRecompute;
            }
            let dc = pc - sc;
            p_cnt[b] = dc;
            let off = b * k;
            if dc == 0 {
                p_w[off..off + k].fill(0.0);
                p_cc[off..off + k].fill(0);
            } else {
                for c in 0..k {
                    let idx = off + c;
                    let pcc = p_cc[idx];
                    let scc = s_cc[idx];
                    if pcc < scc {
                        return SubtractionStatus::NeedsRecompute;
                    }
                    let dcc = pcc - scc;
                    p_cc[idx] = dcc;
                    if dcc == 0 {
                        p_w[idx] = 0.0;
                    } else {
                        let pv = p_w[idx];
                        let sv = s_w[idx];
                        let dv = pv - sv;
                        p_w[idx] = dv;
                        if dv < 0.0
                            || (pv > 0.0 && sv > 0.0 && pv.max(sv) > CANCELLATION_RATIO_LIMIT * dv)
                        {
                            needs_recompute = true;
                        }
                    }
                }
            }
        }

        if needs_recompute {
            SubtractionStatus::NeedsRecompute
        } else {
            SubtractionStatus::Exact
        }
    }
}

#[inline]
fn split_two_disjoint<T>(
    slice: &mut [T],
    stride: usize,
    slot_a: usize,
    slot_b: usize,
) -> (&mut [T], &[T]) {
    if slot_a < slot_b {
        let (left, right) = slice.split_at_mut(slot_b * stride);
        let start_a = slot_a * stride;
        (&mut left[start_a..start_a + stride], &right[..stride])
    } else {
        let (left, right) = slice.split_at_mut(slot_a * stride);
        let start_b = slot_b * stride;
        (&mut right[..stride], &left[start_b..start_b + stride])
    }
}

#[inline]
pub(crate) fn check_scalar_bin_cancellation(parent: HistBin, sub: HistBin, diff: HistBin) -> bool {
    if !diff.sum_grad.is_finite() || !diff.sum_hess.is_finite() || diff.sum_hess < 0.0 {
        return true;
    }
    let max_h = parent.sum_hess.abs().max(sub.sum_hess.abs());
    if max_h > 0.0 && max_h > CANCELLATION_RATIO_LIMIT * diff.sum_hess {
        return true;
    }
    let max_g = parent.sum_grad.abs().max(sub.sum_grad.abs());
    if max_g > 0.0 && diff.sum_hess > 0.0 && max_g > CANCELLATION_RATIO_LIMIT * diff.sum_hess.sqrt()
    {
        // Guard gradient magnitude loss only when residual scale actually collapsed.
        if diff.sum_grad.abs() > 0.0 && max_g > CANCELLATION_RATIO_LIMIT * diff.sum_grad.abs() {
            return true;
        }
    }
    false
}

/// Compact quantized tree node used for zero-raw-float `0`-ULP OOB evaluation.
#[derive(Clone, Copy, Debug)]
pub(crate) struct QuantNode {
    pub is_leaf: bool,
    pub is_categorical: bool,
    pub default_left: bool,
    pub has_missing_bin: bool,
    pub missing_bin: u16,
    /// Numerical inclusive upper bin threshold, or `cat_bitset_words` when `is_categorical`.
    pub threshold_or_cat_words: u16,
    pub feature: u32,
    pub cat_bitset_offset: u32,
    pub left_child: u32,
    pub right_child_or_leaf_id: u32,
    /// Exact unscaled leaf prediction for Regression (`y_bar_0 + S/W`) or Binary (`p_1`).
    pub unscaled_value: f64,
}

/// Compact quantized decision tree evaluated directly over [`QuantizedDataset`] for OOB scoring.
#[derive(Clone, Debug)]
pub(crate) struct QuantTree {
    pub nodes: Vec<QuantNode>,
    pub cat_bitsets: Vec<u64>,
    /// Unscaled leaf probabilities `[num_leaves * K]` for multiclass `K >= 3` (empty otherwise).
    pub unscaled_leaf_probs: Vec<f64>,
}

impl QuantTree {
    #[inline]
    pub(crate) fn eval_leaf(&self, dataset: &QuantizedDataset, row: usize) -> Result<&QuantNode> {
        let mut idx = 0usize;
        loop {
            let node = &self.nodes[idx];
            if node.is_leaf {
                return Ok(node);
            }
            let bin = dataset.bin_at(row, node.feature as usize)?;
            let goes_left = if node.has_missing_bin && bin == node.missing_bin {
                node.default_left
            } else if node.is_categorical {
                let start = node.cat_bitset_offset as usize;
                let words = usize::from(node.threshold_or_cat_words);
                bitset_contains(&self.cat_bitsets[start..start + words], usize::from(bin))
            } else {
                bin <= node.threshold_or_cat_words
            };
            idx = if goes_left {
                node.left_child as usize
            } else {
                node.right_child_or_leaf_id as usize
            };
        }
    }
}

/// Internal DFS build-order node representation (zero heap allocations per node).
#[derive(Clone, Copy, Debug, Default)]
struct BuildNode {
    is_leaf: bool,
    is_categorical: bool,
    default_left: bool,
    has_missing_bin: bool,
    missing_bin: u16,
    threshold_bin: u16,
    feature: u32,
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
struct DfsFrame {
    node_id: usize,
    range: NodeRange,
    hist_slot: Option<usize>,
    depth: u32,
}

#[derive(Clone, Copy, Debug)]
struct BfsEntry {
    build_id: usize,
    parent_bfs: u32,
    depth: u32,
}

/// Reusable pre-allocated compiled-tree output buffer guaranteeing strictly zero heap allocations
/// inside repeated tree-building loops (`M7-T10`).
#[derive(Clone, Debug)]
pub struct CompiledForestTreeBuf {
    nodes: Vec<TreeNode>,
    stats: Vec<TreeNodeStat>,
    node_impurities: Vec<f64>,
    raw_cat_bitsets: Vec<u64>,
    quant_nodes: Vec<QuantNode>,
    quant_cat_bitsets: Vec<u64>,
    leaf_probs_scaled: Vec<f64>,
    leaf_probs_unscaled: Vec<f64>,
    node_base_probs_scaled: Vec<f64>,
    leaf_ranges: Vec<(usize, usize)>,
    tree_mdi: Vec<f64>,
    num_leaves: u32,
    num_classes: usize,
    n_features: usize,
}

impl CompiledForestTreeBuf {
    /// Pre-allocates a reusable output buffer sized for up to `max_leaves` terminal leaves.
    fn with_capacities(
        n_features: usize,
        num_classes: usize,
        max_leaves: usize,
        cat_words_cap: usize,
        need_quant: bool,
        need_leaf_ranges: bool,
    ) -> Self {
        let max_nodes = max_leaves.saturating_mul(2).saturating_sub(1).max(1);
        let mc_leaves = if num_classes >= 3 {
            max_leaves.saturating_mul(num_classes)
        } else {
            0
        };
        let mc_nodes = if num_classes >= 3 {
            max_nodes.saturating_mul(num_classes)
        } else {
            0
        };
        Self {
            nodes: Vec::with_capacity(max_nodes),
            stats: Vec::with_capacity(max_nodes),
            node_impurities: Vec::with_capacity(max_nodes),
            raw_cat_bitsets: Vec::with_capacity(cat_words_cap),
            quant_nodes: if need_quant {
                Vec::with_capacity(max_nodes)
            } else {
                Vec::new()
            },
            quant_cat_bitsets: if need_quant {
                Vec::with_capacity(cat_words_cap)
            } else {
                Vec::new()
            },
            leaf_probs_scaled: Vec::with_capacity(mc_leaves),
            leaf_probs_unscaled: if need_quant {
                Vec::with_capacity(mc_leaves)
            } else {
                Vec::new()
            },
            node_base_probs_scaled: Vec::with_capacity(mc_nodes),
            leaf_ranges: if need_leaf_ranges {
                Vec::with_capacity(max_leaves)
            } else {
                Vec::new()
            },
            tree_mdi: vec![0.0_f64; n_features],
            num_leaves: 0,
            num_classes,
            n_features,
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.nodes.clear();
        self.stats.clear();
        self.node_impurities.clear();
        self.raw_cat_bitsets.clear();
        self.quant_nodes.clear();
        self.quant_cat_bitsets.clear();
        self.leaf_probs_scaled.clear();
        self.leaf_probs_unscaled.clear();
        self.node_base_probs_scaled.clear();
        self.leaf_ranges.clear();
        self.tree_mdi.fill(0.0);
        self.num_leaves = 0;
    }

    /// Number of terminal leaves compiled in the most recent tree.
    #[inline]
    pub fn num_leaves(&self) -> u32 {
        self.num_leaves
    }

    /// Total number of nodes (`2 * num_leaves - 1`) compiled in the most recent tree.
    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.nodes.len()
    }

    /// Compiled raw `TreeNode` slice in BFS topological order.
    #[inline]
    pub fn nodes(&self) -> &[TreeNode] {
        &self.nodes
    }

    /// Per-node impurities aligned 1:1 with `self.nodes()`.
    #[inline]
    pub fn node_impurities(&self) -> &[f64] {
        &self.node_impurities
    }

    /// Compiled normalized MDI vector for the most recent tree.
    #[inline]
    pub fn tree_mdi(&self) -> &[f64] {
        &self.tree_mdi
    }

    /// Materializes owned `FlatTree` (or `K` value-specialized copies for multiclass `K >= 3`).
    fn materialize_flat_trees(&self) -> Result<Vec<FlatTree>> {
        if self.num_classes < 3 {
            let tree = FlatTree::try_new(
                self.n_features,
                &self.nodes,
                Some(self.stats.clone()),
                self.raw_cat_bitsets.clone(),
            )?;
            Ok(vec![tree])
        } else {
            let k = self.num_classes;
            let mut trees = Vec::with_capacity(k);
            let mut class_nodes = self.nodes.clone();
            let mut class_stats = self.stats.clone();
            for c in 0..k {
                for idx in 0..self.nodes.len() {
                    let base_val = self.node_base_probs_scaled[idx * k + c];
                    class_stats[idx].base_value = base_val;
                    if class_nodes[idx].is_leaf() {
                        let lid = class_nodes[idx].leaf_id() as usize;
                        class_nodes[idx].threshold_or_value = self.leaf_probs_scaled[lid * k + c];
                    }
                }
                let tree = FlatTree::try_new(
                    self.n_features,
                    &class_nodes,
                    Some(class_stats.clone()),
                    self.raw_cat_bitsets.clone(),
                )?;
                trees.push(tree);
            }
            Ok(trees)
        }
    }

    fn materialize_quant_tree(&self) -> QuantTree {
        QuantTree {
            nodes: self.quant_nodes.clone(),
            cat_bitsets: self.quant_cat_bitsets.clone(),
            unscaled_leaf_probs: self.leaf_probs_unscaled.clone(),
        }
    }
}

/// Shared read-only immutable context across all workers during a forest fit.
struct ForestSharedContext<'a> {
    dataset: &'a QuantizedDataset,
    mappers: &'a BinMappers,
    layout: LeafHistLayout,
    bundle_metas: Vec<BundleHistMeta>,
    non_trivial_features: Vec<u32>,
    task: ForestTask,
    spec: ForestTrainSpec,
    mtry: usize,
    n_draw: usize,
    n_struct: usize,
    n_est: usize,
    p_1: usize,
    p_2: usize,
    sampling: PreparedSamplingContext,
    use_subtraction: bool,
    y_bar_0: f64,
    base_gh: Option<Vec<GradHess>>,
    base_gh_f64: Option<Vec<GradHessF64>>,
    targets_f64: Vec<f64>,
    labels: Option<Vec<u16>>,
    sample_weight_f64: Option<Vec<f64>>,
    max_leaves: usize,
    max_nodes: usize,
    max_feature_bins: usize,
    max_cat_bins: usize,
    cat_words_cap: usize,
}

impl<'a> ForestSharedContext<'a> {
    #[allow(clippy::too_many_arguments)]
    fn try_new(
        dataset: &'a QuantizedDataset,
        mappers: &'a BinMappers,
        task: ForestTask,
        spec: ForestTrainSpec,
        sampling_strategy: Option<&SamplingStrategy>,
        y_bar_0: f64,
        prepared_gh: Option<PreparedGradHess>,
        targets_f64: Vec<f64>,
        labels: Option<Vec<u16>>,
        sample_weight_f64: Option<Vec<f64>>,
    ) -> Result<Self> {
        validate_dataset_and_mappers(dataset, mappers)?;
        let n_rows = dataset.n_rows();
        let n_features = dataset.n_features();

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
        let mtry = spec.max_features.resolve(n_features)?;

        let layout = dataset.build_leaf_hist_layout()?;
        let mut bundle_metas = Vec::with_capacity(dataset.num_bundles());
        for bundle in dataset.bundles() {
            let (group_slot_start, group_slot_len, eb_to_rel_slot_bin) =
                bundle.build_group_rel_slot_lut(&layout)?;
            bundle_metas.push(BundleHistMeta {
                group_slot_start,
                group_slot_len,
                eb_to_rel_slot_bin,
            });
        }

        let mut non_trivial_features = Vec::with_capacity(n_features);
        let mut max_feature_bins = 1usize;
        let mut max_cat_bins = 1usize;
        let mut max_raw_cat_words = 0usize;
        for (f, (meta, mapper)) in dataset
            .column_metas()
            .iter()
            .zip(mappers.iter())
            .enumerate()
        {
            if !meta.is_trivial {
                non_trivial_features.push(f as u32);
            }
            max_feature_bins = max_feature_bins.max(usize::from(meta.num_bins));
            if let BinMapperKind::Categorical(cat) = mapper.kind() {
                max_cat_bins = max_cat_bins.max(usize::from(meta.num_non_missing_bins()));
                let max_cat_id = cat.bin_to_category().iter().copied().max().unwrap_or(0);
                let words = ((max_cat_id as usize) >> 6) + 1;
                max_raw_cat_words = max_raw_cat_words.max(words);
            }
        }

        let depth_cap = 1usize
            .checked_shl(spec.max_depth.min(62))
            .unwrap_or(usize::MAX);
        let sample_cap = (n_struct / (spec.min_samples_leaf as usize).max(1)).max(1);
        let max_leaves = sample_cap.min(depth_cap).max(1);
        let max_nodes = max_leaves.saturating_mul(2).saturating_sub(1).max(1);
        let max_internal = max_leaves.saturating_sub(1);
        let cat_words_cap = if max_raw_cat_words > 0 {
            let max_quant_words = max_cat_bins.div_ceil(64).max(1);
            let words_per_split = max_raw_cat_words.max(max_quant_words);
            max_internal
                .saturating_mul(words_per_split)
                .min(MAX_EAGER_CAT_WORDS)
        } else {
            0
        };

        let slot_cap = compute_subtraction_slot_cap(spec.max_depth, n_struct);
        let use_subtraction =
            if non_trivial_features.is_empty() || mtry < non_trivial_features.len() {
                false
            } else {
                match task {
                    ForestTask::MulticlassClassification { num_classes, .. } => {
                        let bytes = slot_cap
                            .saturating_mul(layout.total_padded_bins())
                            .saturating_mul(num_classes)
                            .saturating_mul(12);
                        bytes <= MAX_MC_POOL_BYTES_PER_WORKER
                    }
                    ForestTask::Regression | ForestTask::BinaryClassification(_) => true,
                }
            };

        let (base_gh, base_gh_f64) = match prepared_gh {
            Some(PreparedGradHess::F32(v)) => (Some(v), None),
            Some(PreparedGradHess::F64(v)) => (None, Some(v)),
            None => (None, None),
        };

        Ok(Self {
            dataset,
            mappers,
            layout,
            bundle_metas,
            non_trivial_features,
            task,
            spec,
            mtry,
            n_draw,
            n_struct,
            n_est,
            p_1,
            p_2,
            sampling,
            use_subtraction,
            y_bar_0,
            base_gh,
            base_gh_f64,
            targets_f64,
            labels,
            sample_weight_f64,
            max_leaves,
            max_nodes,
            max_feature_bins,
            max_cat_bins,
            cat_words_cap,
        })
    }

    #[inline]
    fn num_classes(&self) -> usize {
        match self.task {
            ForestTask::Regression => 1,
            ForestTask::BinaryClassification(_) => 2,
            ForestTask::MulticlassClassification { num_classes, .. } => num_classes,
        }
    }
}

#[inline]
pub(crate) fn compute_subtraction_slot_cap(max_depth: u32, n_draw: usize) -> usize {
    let log2_n = (n_draw.max(2).ilog2()) as usize;
    (max_depth as usize).min(log2_n) + 2
}

/// Pre-allocated per-worker tree-construction workspace guaranteeing zero heap allocations across
/// tree growth, partitioning, histogram construction, honest pruning, and BFS compilation.
struct ForestWorkerWorkspace {
    indices: DoubleIndexBuf,
    ordered_grads: Option<OrderedGradBuf>,
    ordered_grads_f64: Option<OrderedGradBufF64>,
    partition: DataPartition,
    bag_counts: Vec<u32>,
    sampling_scratch: Option<SamplingScratch>,
    actual_est_len: usize,
    feat_perm: Vec<u32>,
    scalar_pool: Option<HistogramPool>,
    scalar_single_bins: Vec<HistBin>,
    scalar_single_counts: Vec<u32>,
    mc_pool: Option<ClassHistPool>,
    mc_single_weights: Vec<f64>,
    mc_single_class_counts: Vec<u32>,
    mc_single_counts: Vec<u32>,
    mc_non_mfb_w: Vec<f64>,
    mc_non_mfb_cc: Vec<u32>,
    mc_node_cw_arena: Vec<f64>,
    mc_node_cc_arena: Vec<u32>,
    free_slots: Vec<usize>,
    dfs_stack: Vec<DfsFrame>,
    build_nodes: Vec<BuildNode>,
    build_quant_cat_bitsets: Vec<u64>,
    bfs_queue: Vec<BfsEntry>,
    split_scratch: SplitEvalScratch,
    compiled_buf: CompiledForestTreeBuf,
    in_bag_tmp: Vec<u64>,
    // Pre-allocated honesty buffers (empty when `honesty.is_none()`).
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
    // Pre-allocated Huygens regression impurity scratch (empty for classification).
    bfs_sse: Vec<f64>,
    bfs_delta: Vec<f64>,
    bfs_w: Vec<f64>,
}

impl ForestWorkerWorkspace {
    fn try_new(ctx: &ForestSharedContext<'_>, partition_threads: usize) -> Result<Self> {
        let n_rows = ctx.dataset.n_rows();
        let num_classes = ctx.num_classes();
        let is_mc = num_classes >= 3;
        let is_reg = ctx.task == ForestTask::Regression;
        let is_honest = ctx.spec.honesty.is_some();
        let slot_cap = compute_subtraction_slot_cap(ctx.spec.max_depth, ctx.n_struct);
        let index_cap = n_rows.max(ctx.n_struct);

        let indices = DoubleIndexBuf::try_new(index_cap)?;
        let (ordered_grads, ordered_grads_f64) = if !is_mc {
            match ctx.spec.grad_hess_precision {
                GradHessPrecision::F32 => (Some(OrderedGradBuf::try_new(index_cap)?), None),
                GradHessPrecision::F64 => (None, Some(OrderedGradBufF64::try_new(index_cap)?)),
            }
        } else {
            (None, None)
        };
        let partition = DataPartition::try_new(index_cap, partition_threads)?;

        let (scalar_pool, scalar_single_bins, scalar_single_counts) = if !is_mc {
            if ctx.use_subtraction {
                (
                    Some(HistogramPool::try_new(
                        slot_cap,
                        ctx.layout.total_padded_bins(),
                    )?),
                    Vec::new(),
                    Vec::new(),
                )
            } else {
                (
                    None,
                    vec![HistBin::zero(); ctx.max_feature_bins],
                    vec![0u32; ctx.max_feature_bins],
                )
            }
        } else {
            (None, Vec::new(), Vec::new())
        };

        let (
            mc_pool,
            mc_single_weights,
            mc_single_class_counts,
            mc_single_counts,
            mc_non_mfb_w,
            mc_non_mfb_cc,
            mc_node_cw_arena,
            mc_node_cc_arena,
        ) = if is_mc {
            let single_len = ctx.max_feature_bins * num_classes;
            let node_arena_len = ctx.max_nodes * num_classes;
            if ctx.use_subtraction {
                (
                    Some(ClassHistPool::new(
                        slot_cap,
                        ctx.layout.total_padded_bins(),
                        num_classes,
                    )),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    vec![0.0_f64; num_classes],
                    vec![0u32; num_classes],
                    vec![0.0_f64; node_arena_len],
                    vec![0u32; node_arena_len],
                )
            } else {
                (
                    None,
                    vec![0.0_f64; single_len],
                    vec![0u32; single_len],
                    vec![0u32; ctx.max_feature_bins],
                    vec![0.0_f64; num_classes],
                    vec![0u32; num_classes],
                    vec![0.0_f64; node_arena_len],
                    vec![0u32; node_arena_len],
                )
            }
        } else {
            (
                None,
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            )
        };

        let mut free_slots = Vec::with_capacity(slot_cap);
        for s in (0..slot_cap).rev() {
            free_slots.push(s);
        }

        let compiled_buf = CompiledForestTreeBuf::with_capacities(
            ctx.dataset.n_features(),
            num_classes,
            ctx.max_leaves,
            ctx.cat_words_cap,
            ctx.spec.oob_score,
            !is_honest && ctx.spec.leaf_membership,
        );

        let in_bag_words = if ctx.spec.oob_score {
            n_rows.div_ceil(64)
        } else {
            0
        };

        let (
            pool_p1,
            pool_p2,
            est_indices,
            est_leaf_ids,
            est_count,
            est_sum_grad,
            est_sum_hess,
            est_mc_cw,
            build_to_bfs_leaf,
            build_to_bfs_node,
        ) = if is_honest {
            (
                vec![0u32; ctx.p_1],
                vec![0u32; ctx.p_2],
                vec![0u32; ctx.n_est],
                vec![0u32; ctx.n_est],
                vec![0u32; ctx.max_nodes],
                vec![0.0_f64; ctx.max_nodes],
                vec![0.0_f64; ctx.max_nodes],
                if is_mc {
                    vec![0.0_f64; ctx.max_nodes * num_classes]
                } else {
                    Vec::new()
                },
                vec![0u32; ctx.max_nodes],
                vec![0u32; ctx.max_nodes],
            )
        } else {
            (
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            )
        };

        let (bfs_sse, bfs_delta, bfs_w) = if is_reg {
            (
                vec![0.0_f64; ctx.max_nodes],
                vec![0.0_f64; ctx.max_nodes],
                vec![0.0_f64; ctx.max_nodes],
            )
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };

        let sampling_scratch = if ctx.sampling.is_default_uniform_unpaired() {
            None
        } else {
            Some(SamplingScratch::new(&ctx.sampling))
        };

        Ok(Self {
            indices,
            ordered_grads,
            ordered_grads_f64,
            partition,
            bag_counts: vec![0u32; n_rows],
            sampling_scratch,
            actual_est_len: ctx.n_est,
            feat_perm: ctx.non_trivial_features.clone(),
            scalar_pool,
            scalar_single_bins,
            scalar_single_counts,
            mc_pool,
            mc_single_weights,
            mc_single_class_counts,
            mc_single_counts,
            mc_non_mfb_w,
            mc_non_mfb_cc,
            mc_node_cw_arena,
            mc_node_cc_arena,
            free_slots,
            dfs_stack: Vec::with_capacity((ctx.spec.max_depth as usize) + 2),
            build_nodes: Vec::with_capacity(ctx.max_nodes),
            build_quant_cat_bitsets: Vec::with_capacity(ctx.cat_words_cap),
            bfs_queue: Vec::with_capacity(ctx.max_nodes),
            split_scratch: SplitEvalScratch::new(ctx.max_cat_bins, num_classes),
            compiled_buf,
            in_bag_tmp: vec![0u64; in_bag_words],
            pool_p1,
            pool_p2,
            est_indices,
            est_leaf_ids,
            est_count,
            est_sum_grad,
            est_sum_hess,
            est_mc_cw,
            build_to_bfs_leaf,
            build_to_bfs_node,
            bfs_sse,
            bfs_delta,
            bfs_w,
        })
    }

    fn reset_free_slots(&mut self, slot_cap: usize) {
        self.free_slots.clear();
        for s in (0..slot_cap).rev() {
            self.free_slots.push(s);
        }
    }
}

/// Output of fitting a complete forest ensemble (Regression, Binary, or Multiclass).
pub(crate) struct ForestFitOutput {
    pub ensemble: TreeEnsemble,
    pub feature_importances: Vec<f64>,
    pub oob_score: Option<f64>,
    pub oob_predictions: Option<Vec<f64>>,
    pub num_classes: usize,
    pub tree_leaf_probs: Vec<f64>,
    pub tree_leaf_prob_offsets: Vec<usize>,
    pub node_impurities: Vec<f64>,
    pub tree_node_offsets: Vec<usize>,
    pub leaf_membership: Option<ForestLeafMembership>,
    pub group_provenance: Option<TreeGroupProvenance>,
}

/// Validates hyperparameters for direct workspace constructors (`ForestBuilderWorkspace`,
/// `ExactForestWorkspace`) without silently clamping invalid inputs.
#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_workspace_params(
    n_trees: u32,
    max_depth: Option<u32>,
    min_samples_split: u32,
    min_samples_leaf: u32,
    max_features: MaxFeatures,
    n_random_splits: Option<u32>,
    honesty: Option<HonestConfig>,
) -> Result<()> {
    if n_trees == 0 {
        return Err(ArborError::InvalidConfig {
            field: "n_trees",
            reason: "must be >= 1, got 0".to_string(),
        });
    }
    if let Some(d) = max_depth
        && d > MAX_FOREST_DEPTH
    {
        return Err(ArborError::InvalidConfig {
            field: "max_depth",
            reason: format!("must be in 0..={MAX_FOREST_DEPTH}, got {d}"),
        });
    }
    if min_samples_split < 2 {
        return Err(ArborError::InvalidConfig {
            field: "min_samples_split",
            reason: format!("must be >= 2, got {min_samples_split}"),
        });
    }
    if min_samples_leaf == 0 {
        return Err(ArborError::InvalidConfig {
            field: "min_samples_leaf",
            reason: "must be >= 1, got 0".to_string(),
        });
    }
    max_features.validate()?;
    if let Some(0) = n_random_splits {
        return Err(ArborError::InvalidConfig {
            field: "n_random_splits",
            reason: "must be >= 1 when specified, got 0".to_string(),
        });
    }
    if let Some(h) = honesty {
        h.validate()?;
    }
    Ok(())
}

/// Reusable zero-allocation forest builder workspace exposed for deterministic repeated tree
/// construction and `CountingAllocator` zero-allocation verification (`M7-T10`).
pub struct ForestBuilderWorkspace {
    layout: LeafHistLayout,
    bundle_metas: Vec<BundleHistMeta>,
    non_trivial_features: Vec<u32>,
    task: ForestTask,
    spec: ForestTrainSpec,
    mtry: usize,
    n_draw: usize,
    n_struct: usize,
    n_est: usize,
    p_1: usize,
    p_2: usize,
    sampling: PreparedSamplingContext,
    use_subtraction: bool,
    y_bar_0: f64,
    base_gh: Option<Vec<GradHess>>,
    base_gh_f64: Option<Vec<GradHessF64>>,
    targets_f64: Vec<f64>,
    labels: Option<Vec<u16>>,
    sample_weight_f64: Option<Vec<f64>>,
    max_nodes: usize,
    workers: PerThreadScratch<Option<ForestWorkerWorkspace>>,
    serial_pool: ThreadPool,
}

impl core::fmt::Debug for ForestBuilderWorkspace {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ForestBuilderWorkspace")
            .field("n_trees", &self.spec.n_trees)
            .field("mtry", &self.mtry)
            .field("n_draw", &self.n_draw)
            .field("grad_hess_precision", &self.spec.grad_hess_precision)
            .field("honesty", &self.spec.honesty)
            .field("use_subtraction", &self.use_subtraction)
            .field("num_threads", &self.workers.num_threads())
            .finish()
    }
}

impl ForestBuilderWorkspace {
    /// Pre-allocates a reusable zero-allocation forest training workspace for regression (`f32`).
    #[allow(clippy::too_many_arguments)]
    pub fn try_new_regression(
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: &[f32],
        sample_weight: Option<&[f32]>,
        n_trees: u32,
        max_depth: Option<u32>,
        min_samples_split: u32,
        min_samples_leaf: u32,
        max_features: MaxFeatures,
        bootstrap: bool,
        n_random_splits: Option<u32>,
        seed: u64,
        max_threads: usize,
    ) -> Result<Self> {
        Self::try_new_regression_f64(
            dataset,
            mappers,
            FloatSlice::from_f32(targets),
            sample_weight.map(FloatSlice::from_f32),
            GradHessPrecision::F32,
            n_trees,
            max_depth,
            min_samples_split,
            min_samples_leaf,
            max_features,
            bootstrap,
            n_random_splits,
            None,
            seed,
            max_threads,
        )
    }

    /// Pre-allocates a reusable zero-allocation forest training workspace for regression with
    /// configurable `f32`/`f64` [`FloatSlice`] targets/weights, [`GradHessPrecision`], and
    /// optional [`HonestConfig`].
    #[allow(clippy::too_many_arguments)]
    pub fn try_new_regression_f64(
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: FloatSlice<'_>,
        sample_weight: Option<FloatSlice<'_>>,
        grad_hess_precision: GradHessPrecision,
        n_trees: u32,
        max_depth: Option<u32>,
        min_samples_split: u32,
        min_samples_leaf: u32,
        max_features: MaxFeatures,
        bootstrap: bool,
        n_random_splits: Option<u32>,
        honesty: Option<HonestConfig>,
        seed: u64,
        max_threads: usize,
    ) -> Result<Self> {
        let serial_pool = ThreadPool::new(1)?;
        let det = DeterminismConfig {
            seed,
            deterministic: true,
            ..DeterminismConfig::default()
        };
        validate_workspace_params(
            n_trees,
            max_depth,
            min_samples_split,
            min_samples_leaf,
            max_features,
            n_random_splits,
            honesty,
        )?;
        let prep = prepare_regression_targets(
            targets,
            sample_weight,
            dataset.n_rows(),
            grad_hess_precision,
            det.deterministic_row_block_size,
            &serial_pool,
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
            cut_selection: match n_random_splits {
                Some(k) => CutSelection::ExtraRandom { n_random_splits: k },
                None => CutSelection::Best,
            },
            grad_hess_precision,
            honesty,
            paired_group_size: None,
            leaf_membership: false,
            soft_binary_targets: false,
            zero_gain_balanced_tiebreak: false,
            determinism: det,
        };
        Self::try_new_internal(
            dataset,
            mappers,
            ForestTask::Regression,
            spec,
            prep.y_bar_0,
            Some(prep.base_gh),
            prep.targets_f64,
            None,
            prep.weights_f64,
            max_threads,
            serial_pool,
        )
    }

    /// Pre-allocates a reusable zero-allocation forest training workspace for classification
    /// (`K >= 2`, `f32`).
    #[allow(clippy::too_many_arguments)]
    pub fn try_new_classification(
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: &[f32],
        sample_weight: Option<&[f32]>,
        criterion: ClassificationCriterion,
        n_trees: u32,
        max_depth: Option<u32>,
        min_samples_split: u32,
        min_samples_leaf: u32,
        max_features: MaxFeatures,
        bootstrap: bool,
        n_random_splits: Option<u32>,
        seed: u64,
        max_threads: usize,
    ) -> Result<Self> {
        Self::try_new_classification_f64(
            dataset,
            mappers,
            FloatSlice::from_f32(targets),
            sample_weight.map(FloatSlice::from_f32),
            GradHessPrecision::F32,
            criterion,
            n_trees,
            max_depth,
            min_samples_split,
            min_samples_leaf,
            max_features,
            bootstrap,
            n_random_splits,
            None,
            false,
            seed,
            max_threads,
        )
    }

    /// Pre-allocates a reusable zero-allocation forest training workspace for classification with
    /// configurable `f32`/`f64` [`FloatSlice`] targets/weights, [`GradHessPrecision`], optional
    /// [`HonestConfig`], and opt-in `soft_binary_targets`.
    #[allow(clippy::too_many_arguments)]
    pub fn try_new_classification_f64(
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        targets: FloatSlice<'_>,
        sample_weight: Option<FloatSlice<'_>>,
        grad_hess_precision: GradHessPrecision,
        criterion: ClassificationCriterion,
        n_trees: u32,
        max_depth: Option<u32>,
        min_samples_split: u32,
        min_samples_leaf: u32,
        max_features: MaxFeatures,
        bootstrap: bool,
        n_random_splits: Option<u32>,
        honesty: Option<HonestConfig>,
        soft_binary_targets: bool,
        seed: u64,
        max_threads: usize,
    ) -> Result<Self> {
        validate_workspace_params(
            n_trees,
            max_depth,
            min_samples_split,
            min_samples_leaf,
            max_features,
            n_random_splits,
            honesty,
        )?;
        let serial_pool = ThreadPool::new(1)?;
        let prep = prepare_classification_targets(
            targets,
            sample_weight,
            dataset.n_rows(),
            grad_hess_precision,
            soft_binary_targets,
        )?;
        let task = if prep.num_classes == 2 {
            ForestTask::BinaryClassification(criterion)
        } else {
            ForestTask::MulticlassClassification {
                criterion,
                num_classes: prep.num_classes,
            }
        };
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
            cut_selection: match n_random_splits {
                Some(k) => CutSelection::ExtraRandom { n_random_splits: k },
                None => CutSelection::Best,
            },
            grad_hess_precision,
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
        Self::try_new_internal(
            dataset,
            mappers,
            task,
            spec,
            0.0,
            prep.binary_gh,
            prep.targets_f64,
            Some(prep.labels),
            prep.weights_f64,
            max_threads,
            serial_pool,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn try_new_internal(
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        task: ForestTask,
        spec: ForestTrainSpec,
        y_bar_0: f64,
        prepared_gh: Option<PreparedGradHess>,
        targets_f64: Vec<f64>,
        labels: Option<Vec<u16>>,
        sample_weight_f64: Option<Vec<f64>>,
        max_threads: usize,
        serial_pool: ThreadPool,
    ) -> Result<Self> {
        let ctx = ForestSharedContext::try_new(
            dataset,
            mappers,
            task,
            spec,
            None,
            y_bar_0,
            prepared_gh,
            targets_f64,
            labels,
            sample_weight_f64,
        )?;
        let part_threads = if spec.n_trees == 1 {
            max_threads.max(1)
        } else {
            1
        };
        let n_slots = max_threads.max(1);
        let mut init_err: Option<ArborError> = None;
        let workers = PerThreadScratch::try_new_with(n_slots, |_| {
            if init_err.is_some() {
                return None;
            }
            match ForestWorkerWorkspace::try_new(&ctx, part_threads) {
                Ok(ws) => Some(ws),
                Err(e) => {
                    init_err = Some(e);
                    None
                }
            }
        })?;
        if let Some(err) = init_err {
            return Err(err);
        }

        Ok(Self {
            layout: ctx.layout,
            bundle_metas: ctx.bundle_metas,
            non_trivial_features: ctx.non_trivial_features,
            task: ctx.task,
            spec: ctx.spec,
            mtry: ctx.mtry,
            n_draw: ctx.n_draw,
            n_struct: ctx.n_struct,
            n_est: ctx.n_est,
            p_1: ctx.p_1,
            p_2: ctx.p_2,
            sampling: ctx.sampling,
            use_subtraction: ctx.use_subtraction,
            y_bar_0: ctx.y_bar_0,
            base_gh: ctx.base_gh,
            base_gh_f64: ctx.base_gh_f64,
            targets_f64: ctx.targets_f64,
            labels: ctx.labels,
            sample_weight_f64: ctx.sample_weight_f64,
            max_nodes: ctx.max_nodes,
            workers,
            serial_pool,
        })
    }

    /// Builds `n_trees` trees in parallel across `pool` into the workspace's pre-allocated
    /// per-thread [`CompiledForestTreeBuf`]s with **zero heap allocations** inside the tree loop,
    /// returning the total leaf count built across all trees.
    pub fn build_trees_zero_alloc(
        &mut self,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        pool: &ThreadPool,
    ) -> Result<usize> {
        let expected_rows = self.targets_f64.len();
        if dataset.n_rows() != expected_rows {
            return Err(ArborError::ShapeMismatch {
                context: "ForestBuilderWorkspace::build_trees_zero_alloc(n_rows)",
                expected: expected_rows,
                actual: dataset.n_rows(),
            });
        }
        let expected_features = self.layout.features().len();
        if dataset.n_features() != expected_features {
            return Err(ArborError::ShapeMismatch {
                context: "ForestBuilderWorkspace::build_trees_zero_alloc(n_features)",
                expected: expected_features,
                actual: dataset.n_features(),
            });
        }
        if mappers.len() != expected_features {
            return Err(ArborError::ShapeMismatch {
                context: "ForestBuilderWorkspace::build_trees_zero_alloc(mappers)",
                expected: expected_features,
                actual: mappers.len(),
            });
        }
        let ctx = ForestSharedContextRef {
            dataset,
            mappers,
            layout: &self.layout,
            bundle_metas: &self.bundle_metas,
            non_trivial_features: &self.non_trivial_features,
            task: self.task,
            spec: self.spec,
            mtry: self.mtry,
            n_draw: self.n_draw,
            n_struct: self.n_struct,
            n_est: self.n_est,
            p_1: self.p_1,
            p_2: self.p_2,
            sampling: &self.sampling,
            use_subtraction: self.use_subtraction,
            y_bar_0: self.y_bar_0,
            base_gh: self.base_gh.as_deref(),
            base_gh_f64: self.base_gh_f64.as_deref(),
            targets_f64: &self.targets_f64,
            labels: self.labels.as_deref(),
            sample_weight_f64: self.sample_weight_f64.as_deref(),
            max_nodes: self.max_nodes,
        };
        let master_rng = Xoshiro256PlusPlus::from_seed(self.spec.determinism.seed);
        let n_trees = self.spec.n_trees as usize;
        let serial_pool = &self.serial_pool;

        if n_trees == 1 {
            let Some(ws) = self.workers.get_mut(0).and_then(Option::as_mut) else {
                return Err(ArborError::InvalidData {
                    context: "ForestBuilderWorkspace::build_trees_zero_alloc",
                    reason: "worker slot 0 unavailable".to_string(),
                });
            };
            build_tree_into_worker_buf(&ctx, 0, &master_rng, ws, pool)?;
            return Ok(ws.compiled_buf.num_leaves() as usize);
        }

        let first_err: Mutex<Option<ArborError>> = Mutex::new(None);
        let total_leaves = core::sync::atomic::AtomicUsize::new(0);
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
                    match build_tree_into_worker_buf(&ctx, t, &master_rng, ws, serial_pool) {
                        Ok(()) => {
                            total_leaves.fetch_add(
                                ws.compiled_buf.num_leaves() as usize,
                                core::sync::atomic::Ordering::Relaxed,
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
        Ok(total_leaves.load(core::sync::atomic::Ordering::Relaxed))
    }
}

/// Borrowed view of immutable shared context (avoids cloning vectors inside `ForestBuilderWorkspace`).
struct ForestSharedContextRef<'a> {
    dataset: &'a QuantizedDataset,
    mappers: &'a BinMappers,
    layout: &'a LeafHistLayout,
    bundle_metas: &'a [BundleHistMeta],
    non_trivial_features: &'a [u32],
    task: ForestTask,
    spec: ForestTrainSpec,
    mtry: usize,
    n_draw: usize,
    n_struct: usize,
    n_est: usize,
    p_1: usize,
    p_2: usize,
    sampling: &'a PreparedSamplingContext,
    use_subtraction: bool,
    y_bar_0: f64,
    base_gh: Option<&'a [GradHess]>,
    base_gh_f64: Option<&'a [GradHessF64]>,
    targets_f64: &'a [f64],
    labels: Option<&'a [u16]>,
    sample_weight_f64: Option<&'a [f64]>,
    max_nodes: usize,
}

impl ForestSharedContextRef<'_> {
    #[inline]
    fn num_classes(&self) -> usize {
        match self.task {
            ForestTask::Regression => 1,
            ForestTask::BinaryClassification(_) => 2,
            ForestTask::MulticlassClassification { num_classes, .. } => num_classes,
        }
    }
}

/// Per-tree completed output written into uncontended pre-sized slot `results[tree_idx]`.
struct BuiltTreeSlot {
    flat_trees: Vec<FlatTree>,
    quant_tree: Option<QuantTree>,
    tree_mdi: Vec<f64>,
    node_impurities: Vec<f64>,
    leaf_probs_scaled: Vec<f64>,
    in_bag_bits: Vec<u64>,
    leaf_membership: Option<TreeLeafMembership>,
}

/// Core shared training entry point for CART, Random Forest, and ExtraTrees (Regression &
/// Classification).
#[allow(clippy::too_many_arguments)]
pub(crate) fn fit_forest_quantized(
    dataset: &QuantizedDataset,
    mappers: &BinMappers,
    targets: FloatSlice<'_>,
    sample_weight: Option<FloatSlice<'_>>,
    sampling_strategy: Option<&SamplingStrategy>,
    task_kind: ForestTaskInit,
    spec: ForestTrainSpec,
    pool: &ThreadPool,
) -> Result<ForestFitOutput> {
    let n_rows = dataset.n_rows();
    let n_features = dataset.n_features();

    let (task, y_bar_0, prepared_gh, targets_f64, labels, sample_weight_f64) = match task_kind {
        ForestTaskInit::Regression => {
            let prep = prepare_regression_targets(
                targets,
                sample_weight,
                n_rows,
                spec.grad_hess_precision,
                spec.determinism.deterministic_row_block_size,
                pool,
            )?;
            (
                ForestTask::Regression,
                prep.y_bar_0,
                Some(prep.base_gh),
                prep.targets_f64,
                None,
                prep.weights_f64,
            )
        }
        ForestTaskInit::Classification(criterion) => {
            let prep = prepare_classification_targets(
                targets,
                sample_weight,
                n_rows,
                spec.grad_hess_precision,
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
            (
                t,
                0.0,
                prep.binary_gh,
                prep.targets_f64,
                Some(prep.labels),
                prep.weights_f64,
            )
        }
    };

    let owned_ctx = ForestSharedContext::try_new(
        dataset,
        mappers,
        task,
        spec,
        sampling_strategy,
        y_bar_0,
        prepared_gh,
        targets_f64,
        labels,
        sample_weight_f64,
    )?;

    let ctx = ForestSharedContextRef {
        dataset: owned_ctx.dataset,
        mappers: owned_ctx.mappers,
        layout: &owned_ctx.layout,
        bundle_metas: &owned_ctx.bundle_metas,
        non_trivial_features: &owned_ctx.non_trivial_features,
        task: owned_ctx.task,
        spec: owned_ctx.spec,
        mtry: owned_ctx.mtry,
        n_draw: owned_ctx.n_draw,
        n_struct: owned_ctx.n_struct,
        n_est: owned_ctx.n_est,
        p_1: owned_ctx.p_1,
        p_2: owned_ctx.p_2,
        sampling: &owned_ctx.sampling,
        use_subtraction: owned_ctx.use_subtraction,
        y_bar_0: owned_ctx.y_bar_0,
        base_gh: owned_ctx.base_gh.as_deref(),
        base_gh_f64: owned_ctx.base_gh_f64.as_deref(),
        targets_f64: &owned_ctx.targets_f64,
        labels: owned_ctx.labels.as_deref(),
        sample_weight_f64: owned_ctx.sample_weight_f64.as_deref(),
        max_nodes: owned_ctx.max_nodes,
    };

    let n_trees = spec.n_trees as usize;
    let master_rng = Xoshiro256PlusPlus::from_seed(spec.determinism.seed);
    let num_classes = ctx.num_classes();

    let mut built_slots: Vec<Option<BuiltTreeSlot>> = if n_trees == 1 {
        // Standalone CART: use full `pool` for intra-tree column/partition parallelism!
        let mut ws = ForestWorkerWorkspace::try_new(&owned_ctx, pool.num_threads())?;
        build_tree_into_worker_buf(&ctx, 0, &master_rng, &mut ws, pool)?;
        let slot = materialize_slot(&ctx, &ws, spec.oob_score)?;
        vec![Some(slot)]
    } else {
        // Forest / ExtraTrees: parallelize across trees using `PerThreadScratch`.
        let mut init_err: Option<ArborError> = None;
        let mut worker_scratch = PerThreadScratch::try_new_with(pool.num_threads(), |_| {
            if init_err.is_some() {
                return None;
            }
            match ForestWorkerWorkspace::try_new(&owned_ctx, 1) {
                Ok(ws) => Some(ws),
                Err(e) => {
                    init_err = Some(e);
                    None
                }
            }
        })?;
        if let Some(err) = init_err {
            return Err(err);
        }

        let serial_pool = ThreadPool::new(1)?;
        let result_slots: Vec<Mutex<Option<BuiltTreeSlot>>> =
            (0..n_trees).map(|_| Mutex::new(None)).collect();
        let first_err: Mutex<Option<ArborError>> = Mutex::new(None);

        worker_scratch.for_each_dynamic(pool, n_trees, 1, |_tid, ws_opt, tree_range| {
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
                match build_tree_into_worker_buf(&ctx, t, &master_rng, ws, &serial_pool)
                    .and_then(|()| materialize_slot(&ctx, ws, spec.oob_score))
                {
                    Ok(slot) => {
                        *result_slots[t]
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(slot);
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

        let mut slots = Vec::with_capacity(n_trees);
        for cell in result_slots {
            slots.push(
                cell.into_inner()
                    .unwrap_or_else(std::sync::PoisonError::into_inner),
            );
        }
        slots
    };

    // Assemble final ensemble, MDI feature importances, per-node impurities, leaf membership,
    // multiclass leaf probabilities, and OOB artifacts in strict ascending `t = 0..n_trees` order.
    let trees_per_slot = if num_classes >= 3 { num_classes } else { 1 };
    let mut flat_trees = Vec::with_capacity(n_trees * trees_per_slot);
    let mut quant_trees = if spec.oob_score {
        Vec::with_capacity(n_trees)
    } else {
        Vec::new()
    };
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
                context: "fit_forest_quantized",
                reason: format!("missing built tree slot {t}"),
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
            if let Some(qt) = slot.quant_tree {
                quant_trees.push(qt);
            }
            in_bag_bits.extend_from_slice(&slot.in_bag_bits);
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
        let (score, preds) = compute_oob_parallel(
            dataset,
            &quant_trees,
            &in_bag_bits,
            words_per_tree,
            task,
            owned_ctx.y_bar_0,
            &owned_ctx.targets_f64,
            owned_ctx.labels.as_deref(),
            owned_ctx.sample_weight_f64.as_deref(),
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
        group_provenance: owned_ctx.sampling.provenance().cloned(),
    })
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum ForestTaskInit {
    Regression,
    Classification(ClassificationCriterion),
}

fn materialize_slot(
    ctx: &ForestSharedContextRef<'_>,
    ws: &ForestWorkerWorkspace,
    need_oob: bool,
) -> Result<BuiltTreeSlot> {
    let flat_trees = ws.compiled_buf.materialize_flat_trees()?;
    let quant_tree = if need_oob {
        Some(ws.compiled_buf.materialize_quant_tree())
    } else {
        None
    };
    let leaf_membership = if ctx.spec.leaf_membership {
        if ctx.spec.honesty.is_some() {
            Some(TreeLeafMembership::from_leaf_draws(
                ws.compiled_buf.num_leaves as usize,
                &ws.est_indices[..ws.actual_est_len],
                &ws.est_leaf_ids[..ws.actual_est_len],
                ctx.sample_weight_f64,
            ))
        } else {
            Some(TreeLeafMembership::from_contiguous_leaf_ranges(
                &ws.compiled_buf.leaf_ranges,
                ws.indices.active(),
                ctx.sample_weight_f64,
            ))
        }
    } else {
        None
    };
    Ok(BuiltTreeSlot {
        flat_trees,
        quant_tree,
        tree_mdi: ws.compiled_buf.tree_mdi.clone(),
        node_impurities: ws.compiled_buf.node_impurities.clone(),
        leaf_probs_scaled: ws.compiled_buf.leaf_probs_scaled.clone(),
        in_bag_bits: if need_oob {
            ws.in_bag_tmp.clone()
        } else {
            Vec::new()
        },
        leaf_membership,
    })
}

/// Builds a single tree `tree_idx` into `ws.compiled_buf` with **zero heap allocations**.
fn build_tree_into_worker_buf(
    ctx: &ForestSharedContextRef<'_>,
    tree_idx: usize,
    master_rng: &Xoshiro256PlusPlus,
    ws: &mut ForestWorkerWorkspace,
    pool: &ThreadPool,
) -> Result<()> {
    let n_rows = ctx.dataset.n_rows();
    let n_draw = ctx.n_draw;
    let n_struct = ctx.n_struct;
    let n_est = ctx.n_est;
    let num_classes = ctx.num_classes();
    let is_mc = num_classes >= 3;
    let mut tree_rng = master_rng.fork_stream(tree_idx as u64);

    // 1. Sample structure (and optional disjoint estimation) indices into
    //    `ws.indices.active_mut()[0..actual_struct_len]` (and `ws.est_indices[0..actual_est_len]`)
    //    in monotone non-decreasing order (`M7-Trap-FOR-02` & #6).
    let actual_struct_len: usize;
    let actual_est_len: usize;
    if !ctx.sampling.is_default_uniform_unpaired() {
        let Some(samp_scratch) = ws.sampling_scratch.as_mut() else {
            return Err(ArborError::InvalidData {
                context: "build_tree_into_worker_buf",
                reason: "missing SamplingScratch for non-default sampling strategy".to_string(),
            });
        };
        let drawn = ctx.sampling.draw_tree_sample(
            tree_idx,
            &mut tree_rng,
            samp_scratch,
            ws.indices.active_mut(),
            &mut ws.est_indices,
            &mut ws.in_bag_tmp,
            ctx.spec.oob_score,
        );
        actual_struct_len = drawn.struct_len;
        actual_est_len = drawn.est_len;
    } else {
        actual_struct_len = n_struct;
        actual_est_len = n_est;
        if ctx.spec.oob_score {
            ws.in_bag_tmp.fill(0);
        }
        if ctx.spec.honesty.is_none() {
            // Preserve v0.1.3 PRNG consumption bit-for-bit when honesty == None.
            if ctx.spec.bootstrap {
                ws.bag_counts[..n_rows].fill(0);
                for _ in 0..n_draw {
                    let r = tree_rng.next_usize_below(n_rows);
                    ws.bag_counts[r] += 1;
                }
                let mut pos = 0usize;
                let active = ws.indices.active_mut();
                for (r, &cnt) in ws.bag_counts[..n_rows].iter().enumerate() {
                    if cnt > 0 {
                        if ctx.spec.oob_score {
                            ws.in_bag_tmp[r >> 6] |= 1u64 << (r & 63);
                        }
                        for _ in 0..cnt {
                            active[pos] = r as u32;
                            pos += 1;
                        }
                    }
                }
            } else if n_draw < n_rows {
                // Without-replacement uniform subset in strictly ascending order via Knuth Algorithm S.
                let mut pos = 0usize;
                let active = ws.indices.active_mut();
                for r in 0..n_rows {
                    let needed = n_draw - pos;
                    if needed == 0 {
                        break;
                    }
                    let remaining = n_rows - r;
                    if tree_rng.next_usize_below(remaining) < needed {
                        active[pos] = r as u32;
                        pos += 1;
                        if ctx.spec.oob_score {
                            ws.in_bag_tmp[r >> 6] |= 1u64 << (r & 63);
                        }
                    }
                }
            } else {
                ws.indices.reset_identity();
                if ctx.spec.oob_score {
                    for r in 0..n_rows {
                        ws.in_bag_tmp[r >> 6] |= 1u64 << (r & 63);
                    }
                }
            }
        } else if !ctx.spec.bootstrap {
            // Honest without-replacement (#6 §1.1):
            // 1. Draw S_b of size n_draw in strictly ascending order into `ws.bag_counts[0..n_draw]`.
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
            // 2. Partition S_b in one forward Knuth Algorithm S pass into disjoint I_1 and I_2.
            let mut pos1 = 0usize;
            let mut pos2 = 0usize;
            let active = ws.indices.active_mut();
            for k in 0..n_draw {
                let row = ws.bag_counts[k];
                if ctx.spec.oob_score {
                    let r = row as usize;
                    ws.in_bag_tmp[r >> 6] |= 1u64 << (r & 63);
                }
                let need1 = n_struct - pos1;
                let rem = n_draw - k;
                if need1 > 0 && tree_rng.next_usize_below(rem) < need1 {
                    active[pos1] = row;
                    pos1 += 1;
                } else {
                    ws.est_indices[pos2] = row;
                    pos2 += 1;
                }
            }
        } else {
            // Honest bootstrap: Disjoint-Pool Multinomial (#6 §1.1).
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
            let active = ws.indices.active_mut();
            for &row in &ws.pool_p1[..p_1] {
                let cnt = ws.bag_counts[row as usize];
                if cnt > 0 {
                    if ctx.spec.oob_score {
                        let r = row as usize;
                        ws.in_bag_tmp[r >> 6] |= 1u64 << (r & 63);
                    }
                    for _ in 0..cnt {
                        active[out1] = row;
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
    }
    ws.actual_est_len = actual_est_len;

    let root_range = NodeRange::new(0, actual_struct_len);

    // 2. Reset transient per-tree build buffers (zero heap allocations).
    ws.build_nodes.clear();
    ws.build_quant_cat_bitsets.clear();
    ws.dfs_stack.clear();
    ws.compiled_buf.clear();
    let slot_cap = compute_subtraction_slot_cap(ctx.spec.max_depth, ctx.n_struct);
    ws.reset_free_slots(slot_cap);

    // 3. Compute exact root statistics on structure sample (`W_root`, `S_root` or `cw_root[0..K]`).
    let (root_sum_grad, root_sum_hess) = if !is_mc {
        sum_scalar_range_ctx(ctx, &ws.indices.active()[root_range.as_range()])?
    } else {
        let Some(labels) = ctx.labels else {
            return Err(ArborError::InvalidData {
                context: "build_tree_into_worker_buf",
                reason: "missing labels for multiclass task".to_string(),
            });
        };
        let w_tot = sum_multiclass_range(
            labels,
            ctx.sample_weight_f64,
            &ws.indices.active()[root_range.as_range()],
            &mut ws.mc_node_cw_arena[0..num_classes],
            &mut ws.mc_node_cc_arena[0..num_classes],
        );
        (0.0, w_tot)
    };

    ws.build_nodes.push(BuildNode {
        is_leaf: true,
        sum_grad: root_sum_grad,
        sum_hess: root_sum_hess,
        sample_count: actual_struct_len as u32,
        range_start: root_range.start,
        range_len: root_range.len,
        ..BuildNode::default()
    });

    // If root cannot be split (zero weight, max_depth == 0, too few rows, pure class, or no
    // non-trivial features), skip DFS directly.
    let can_split_root = can_node_attempt_split(
        ctx,
        root_range.len,
        0,
        root_sum_grad,
        root_sum_hess,
        if is_mc {
            Some(&ws.mc_node_cw_arena[0..num_classes])
        } else {
            None
        },
    );

    if can_split_root {
        let inv_w_root = 1.0 / root_sum_hess;
        // Regression gains are normalized by W_root and have squared target units.
        // Use the same draw (including bootstrap multiplicities) as the histograms.
        let gain_floor = if ctx.task == ForestTask::Regression {
            compute_regression_gain_floor(
                ctx,
                &ws.indices.active()[root_range.as_range()],
                root_sum_grad,
                inv_w_root,
            )
        } else {
            MIN_SPLIT_GAIN_EPS
        };
        let base_min_imp = ctx.spec.min_impurity_decrease.max(gain_floor);
        let fallback_enabled =
            ctx.spec.zero_gain_balanced_tiebreak && ctx.spec.min_impurity_decrease == 0.0;
        // Force deterministic `DataPartition` so `indices` stay monotone non-decreasing across
        // both 1T and NT (CART) and RF/ET workers.
        let det_partition_cfg = DeterminismConfig {
            deterministic: true,
            ..ctx.spec.determinism
        };

        let root_slot = if ctx.use_subtraction {
            let Some(slot) = ws.free_slots.pop() else {
                return Err(ArborError::InvalidData {
                    context: "build_tree_into_worker_buf",
                    reason: "histogram slot pool unexpectedly empty at root".to_string(),
                });
            };
            build_full_slot_histogram(ctx, ws, 0, root_range, slot, pool)?;
            Some(slot)
        } else {
            None
        };

        ws.dfs_stack.push(DfsFrame {
            node_id: 0,
            range: root_range,
            hist_slot: root_slot,
            depth: 0,
        });

        while let Some(frame) = ws.dfs_stack.pop() {
            let node_id = frame.node_id;
            let range = frame.range;
            let depth = frame.depth;

            let allow_zero_gain_fallback = fallback_enabled
                && node_has_target_variation(ctx, &ws.indices.active()[range.as_range()]);
            let eval_params = SplitEvalParams {
                min_samples_leaf: ctx.spec.min_samples_leaf,
                min_impurity_decrease: base_min_imp,
                inv_w_root,
                cut_selection: ctx.spec.cut_selection,
                allow_zero_gain_fallback,
            };

            // Find best split for `node_id`.
            let best_opt = if ctx.use_subtraction {
                let Some(slot) = frame.hist_slot else {
                    return Err(ArborError::InvalidData {
                        context: "build_tree_into_worker_buf",
                        reason: "missing histogram slot in subtraction mode".to_string(),
                    });
                };
                find_best_split_from_full_slot(ctx, ws, node_id, slot, &eval_params, &mut tree_rng)?
            } else {
                find_best_split_mtry_single_slot(
                    ctx,
                    ws,
                    node_id,
                    range,
                    &eval_params,
                    &mut tree_rng,
                )?
            };

            let Some(best) = best_opt else {
                if let Some(slot) = frame.hist_slot {
                    ws.free_slots.push(slot);
                }
                continue;
            };

            // Partition sample indices using `DataPartition::split_feature`.
            let feat_idx = best.feature as usize;
            let cat_words = usize::from(best.cat_words);
            let decision = if best.is_categorical {
                SplitDecision {
                    kind: SplitKind::CategoricalBitset {
                        left_bitset: &ws.split_scratch.best_cat_bitset()[..cat_words],
                    },
                    missing_bin: best.missing_bin,
                    default_left: best.default_left,
                }
            } else {
                SplitDecision {
                    kind: SplitKind::Numerical {
                        threshold: best.threshold_bin,
                    },
                    missing_bin: best.missing_bin,
                    default_left: best.default_left,
                }
            };

            let (left_range, right_range) = ws.partition.split_feature(
                &mut ws.indices,
                range,
                ctx.dataset,
                FeatureSplit::new(feat_idx, decision),
                &det_partition_cfg,
                pool,
            )?;

            if left_range.len < ctx.spec.min_samples_leaf as usize
                || right_range.len < ctx.spec.min_samples_leaf as usize
            {
                if let Some(slot) = frame.hist_slot {
                    ws.free_slots.push(slot);
                }
                continue;
            }

            // Record winning categorical bitset into `ws.build_quant_cat_bitsets`.
            let (cat_offset, stored_cat_words) = if best.is_categorical {
                let off = ws.build_quant_cat_bitsets.len();
                let off_u32 = u32::try_from(off).map_err(|_| ArborError::InvalidData {
                    context: "build_tree_into_worker_buf",
                    reason: format!("quant cat bitset offset {off} exceeds u32::MAX"),
                })?;
                ws.build_quant_cat_bitsets
                    .extend_from_slice(&ws.split_scratch.best_cat_bitset()[..cat_words]);
                (off_u32, best.cat_words)
            } else {
                (0u32, 0u16)
            };

            // Allocate left & right `BuildNode`s and compute their exact sums.
            let left_id = ws.build_nodes.len();
            let right_id = left_id + 1;
            if right_id >= ctx.max_nodes {
                return Err(ArborError::InvalidData {
                    context: "build_tree_into_worker_buf",
                    reason: format!(
                        "node count {} exceeded pre-allocated max_nodes {}",
                        right_id + 1,
                        ctx.max_nodes
                    ),
                });
            }
            let child_depth = depth + 1;

            let (lg, lw, rg, rw) = if !is_mc {
                let (lg, lw) =
                    sum_scalar_range_ctx(ctx, &ws.indices.active()[left_range.as_range()])?;
                let (rg, rw) =
                    sum_scalar_range_ctx(ctx, &ws.indices.active()[right_range.as_range()])?;
                (lg, lw, rg, rw)
            } else {
                let Some(labels) = ctx.labels else {
                    return Err(ArborError::InvalidData {
                        context: "build_tree_into_worker_buf",
                        reason: "missing labels".to_string(),
                    });
                };
                let l_off = left_id * num_classes;
                let r_off = right_id * num_classes;
                let lw = sum_multiclass_range(
                    labels,
                    ctx.sample_weight_f64,
                    &ws.indices.active()[left_range.as_range()],
                    &mut ws.mc_node_cw_arena[l_off..l_off + num_classes],
                    &mut ws.mc_node_cc_arena[l_off..l_off + num_classes],
                );
                let rw = sum_multiclass_range(
                    labels,
                    ctx.sample_weight_f64,
                    &ws.indices.active()[right_range.as_range()],
                    &mut ws.mc_node_cw_arena[r_off..r_off + num_classes],
                    &mut ws.mc_node_cc_arena[r_off..r_off + num_classes],
                );
                (0.0, lw, 0.0, rw)
            };

            // Update parent node as internal split.
            {
                let parent_node = &mut ws.build_nodes[node_id];
                parent_node.is_leaf = false;
                parent_node.is_categorical = best.is_categorical;
                parent_node.default_left = best.default_left;
                parent_node.has_missing_bin = best.missing_bin.is_some();
                parent_node.missing_bin = best.missing_bin.unwrap_or(0);
                parent_node.threshold_bin = best.threshold_bin;
                parent_node.feature = best.feature;
                parent_node.cat_bitset_offset = cat_offset;
                parent_node.cat_bitset_words = stored_cat_words;
                parent_node.left_child = left_id as u32;
                parent_node.right_child = right_id as u32;
                parent_node.gain = best.gain;
            }

            ws.build_nodes.push(BuildNode {
                is_leaf: true,
                sum_grad: lg,
                sum_hess: lw,
                sample_count: left_range.len as u32,
                range_start: left_range.start,
                range_len: left_range.len,
                ..BuildNode::default()
            });
            ws.build_nodes.push(BuildNode {
                is_leaf: true,
                sum_grad: rg,
                sum_hess: rw,
                sample_count: right_range.len as u32,
                range_start: right_range.start,
                range_len: right_range.len,
                ..BuildNode::default()
            });

            let can_left = can_node_attempt_split(
                ctx,
                left_range.len,
                child_depth,
                lg,
                lw,
                if is_mc {
                    let off = left_id * num_classes;
                    Some(&ws.mc_node_cw_arena[off..off + num_classes])
                } else {
                    None
                },
            );
            let can_right = can_node_attempt_split(
                ctx,
                right_range.len,
                child_depth,
                rg,
                rw,
                if is_mc {
                    let off = right_id * num_classes;
                    Some(&ws.mc_node_cw_arena[off..off + num_classes])
                } else {
                    None
                },
            );

            if ctx.use_subtraction {
                let Some(parent_slot) = frame.hist_slot else {
                    return Err(ArborError::InvalidData {
                        context: "build_tree_into_worker_buf",
                        reason: "missing parent histogram slot".to_string(),
                    });
                };

                if !can_left && !can_right {
                    ws.free_slots.push(parent_slot);
                    continue;
                }

                let (small_id, small_range, can_small, large_id, large_range, can_large) =
                    if left_range.len <= right_range.len {
                        (
                            left_id,
                            left_range,
                            can_left,
                            right_id,
                            right_range,
                            can_right,
                        )
                    } else {
                        (
                            right_id,
                            right_range,
                            can_right,
                            left_id,
                            left_range,
                            can_left,
                        )
                    };

                if !can_large {
                    // Only `small` can split: reuse `parent_slot` directly!
                    build_full_slot_histogram(ctx, ws, small_id, small_range, parent_slot, pool)?;
                    ws.dfs_stack.push(DfsFrame {
                        node_id: small_id,
                        range: small_range,
                        hist_slot: Some(parent_slot),
                        depth: child_depth,
                    });
                } else {
                    // Build `small` into fresh slot, subtract in-place into `parent_slot` -> `large`.
                    let Some(small_slot) = ws.free_slots.pop() else {
                        return Err(ArborError::InvalidData {
                            context: "build_tree_into_worker_buf",
                            reason: "histogram slot pool exhausted".to_string(),
                        });
                    };
                    build_full_slot_histogram(ctx, ws, small_id, small_range, small_slot, pool)?;
                    let sub_status = subtract_full_slot_in_place(ws, parent_slot, small_slot)?;
                    if sub_status == SubtractionStatus::NeedsRecompute {
                        build_full_slot_histogram(
                            ctx,
                            ws,
                            large_id,
                            large_range,
                            parent_slot,
                            pool,
                        )?;
                    }

                    // Push `large` FIRST so `small` is popped and expanded FIRST (provably <= log2(N)+2 slots!).
                    ws.dfs_stack.push(DfsFrame {
                        node_id: large_id,
                        range: large_range,
                        hist_slot: Some(parent_slot),
                        depth: child_depth,
                    });
                    if can_small {
                        ws.dfs_stack.push(DfsFrame {
                            node_id: small_id,
                            range: small_range,
                            hist_slot: Some(small_slot),
                            depth: child_depth,
                        });
                    } else {
                        ws.free_slots.push(small_slot);
                    }
                }
            } else {
                // 1-slot L1d path (`mtry < n_non_trivial`): push larger first, smaller second
                // (or right then left) so stack depth <= max_depth + 2.
                if left_range.len <= right_range.len {
                    if can_right {
                        ws.dfs_stack.push(DfsFrame {
                            node_id: right_id,
                            range: right_range,
                            hist_slot: None,
                            depth: child_depth,
                        });
                    }
                    if can_left {
                        ws.dfs_stack.push(DfsFrame {
                            node_id: left_id,
                            range: left_range,
                            hist_slot: None,
                            depth: child_depth,
                        });
                    }
                } else {
                    if can_left {
                        ws.dfs_stack.push(DfsFrame {
                            node_id: left_id,
                            range: left_range,
                            hist_slot: None,
                            depth: child_depth,
                        });
                    }
                    if can_right {
                        ws.dfs_stack.push(DfsFrame {
                            node_id: right_id,
                            range: right_range,
                            hist_slot: None,
                            depth: child_depth,
                        });
                    }
                }
            }
        }
    }

    // 4. Phase 2 (Honesty): route I_2 down structure tree and bottom-up prune empty I_2 leaves.
    let honest_zero_weight_root = if ctx.spec.honesty.is_some() {
        phase2_honest_prune(ctx, ws)?
    } else {
        false
    };

    // 5. Phase 3: Compile DFS `build_nodes` into BFS topological order inside `ws.compiled_buf`,
    //    compute subtraction-free Huygens `node_impurities()`, and record `est_leaf_ids`
    //    (zero heap allocations!).
    compile_build_nodes_to_bfs(ctx, ws, honest_zero_weight_root)?;
    Ok(())
}

/// Routes a single training row `row` down `ws.build_nodes` (quantized bin space) to its leaf index.
#[inline]
fn route_row_down_build_nodes(
    dataset: &QuantizedDataset,
    build_nodes: &[BuildNode],
    quant_cat_bitsets: &[u64],
    row: usize,
) -> Result<usize> {
    let mut u = 0usize;
    loop {
        let bn = build_nodes[u];
        if bn.is_leaf {
            return Ok(u);
        }
        let bin = dataset.bin_at(row, bn.feature as usize)?;
        let goes_left = if bn.has_missing_bin && bin == bn.missing_bin {
            bn.default_left
        } else if bn.is_categorical {
            let start = bn.cat_bitset_offset as usize;
            let words = usize::from(bn.cat_bitset_words);
            bitset_contains(&quant_cat_bitsets[start..start + words], usize::from(bin))
        } else {
            bin <= bn.threshold_bin
        };
        u = if goes_left {
            bn.left_child as usize
        } else {
            bn.right_child as usize
        };
    }
}

/// Phase 2 honest estimation & bottom-up empty-$I_2$-leaf pruning (#6 §1.2).
///
/// Returns `true` if total $I_2$ weight $W_{I_2}(\text{root}) == 0.0$ (root collapsed to a 1-leaf stump).
fn phase2_honest_prune(
    ctx: &ForestSharedContextRef<'_>,
    ws: &mut ForestWorkerWorkspace,
) -> Result<bool> {
    let n_est = ws.actual_est_len;
    let num_classes = ctx.num_classes();
    let is_mc = num_classes >= 3;
    let nb_nodes = ws.build_nodes.len();

    let mut w_i2_root = 0.0_f64;
    match ctx.sample_weight_f64 {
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
        ws.build_nodes[0] = BuildNode {
            is_leaf: true,
            sample_count: n_est as u32,
            sum_hess: 0.0,
            sum_grad: 0.0,
            gain: 0.0,
            ..BuildNode::default()
        };
        if is_mc {
            ws.mc_node_cw_arena[0..num_classes].fill(0.0);
        }
        return Ok(true);
    }

    ws.est_count[..nb_nodes].fill(0);
    ws.est_sum_hess[..nb_nodes].fill(0.0);
    ws.est_sum_grad[..nb_nodes].fill(0.0);
    if is_mc {
        ws.est_mc_cw[..nb_nodes * num_classes].fill(0.0);
    }

    for j in 0..n_est {
        let rid = ws.est_indices[j] as usize;
        let w = ctx.sample_weight_f64.map_or(1.0_f64, |ws| ws[rid]);
        if w <= 0.0 {
            continue;
        }
        let u = route_row_down_build_nodes(
            ctx.dataset,
            &ws.build_nodes,
            &ws.build_quant_cat_bitsets,
            rid,
        )?;
        ws.est_count[u] += 1;
        ws.est_sum_hess[u] += w;
        match ctx.task {
            ForestTask::Regression => {
                ws.est_sum_grad[u] += w * (ctx.targets_f64[rid] - ctx.y_bar_0);
            }
            ForestTask::BinaryClassification(_) => {
                ws.est_sum_grad[u] += w * ctx.targets_f64[rid];
            }
            ForestTask::MulticlassClassification { .. } => {
                if let Some(labels) = ctx.labels {
                    let c = usize::from(labels[rid]);
                    ws.est_mc_cw[u * num_classes + c] += w;
                }
            }
        }
    }

    // Reverse post-order pass (`parent < left_child < right_child` in DFS `build_nodes`).
    for u in (0..nb_nodes).rev() {
        let bn = ws.build_nodes[u];
        if bn.is_leaf {
            ws.build_nodes[u].sample_count = ws.est_count[u];
            ws.build_nodes[u].sum_hess = ws.est_sum_hess[u];
            ws.build_nodes[u].sum_grad = ws.est_sum_grad[u];
            if is_mc {
                let off = u * num_classes;
                ws.mc_node_cw_arena[off..off + num_classes]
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
                ws.mc_node_cw_arena[off..off + num_classes].fill(0.0);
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
                    ws.mc_node_cw_arena[u_off + c] = v;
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
                    ws.mc_node_cw_arena[u_off + c] = v;
                }
            }
        }
    }

    Ok(false)
}

#[inline]
fn node_has_target_variation(ctx: &ForestSharedContextRef<'_>, indices: &[u32]) -> bool {
    match ctx.task {
        ForestTask::MulticlassClassification { .. } => {
            // `can_node_attempt_split` already guarantees >= 2 positive-weight classes.
            true
        }
        ForestTask::Regression | ForestTask::BinaryClassification(_) => {
            let mut first: Option<f64> = None;
            for &rid in indices {
                let r = rid as usize;
                let w = ctx.sample_weight_f64.map_or(1.0_f64, |ws| ws[r]);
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
fn compute_regression_gain_floor(
    ctx: &ForestSharedContextRef<'_>,
    indices: &[u32],
    root_sum_grad: f64,
    inv_w_root: f64,
) -> f64 {
    let mean = root_sum_grad * inv_w_root;
    let mut dispersion = 0.0_f64;
    if let Some(gh) = ctx.base_gh {
        for &row in indices {
            let sample = gh[row as usize];
            let weight = f64::from(sample.hess);
            if weight > 0.0 {
                let residual = f64::from(sample.grad) - weight * mean;
                dispersion += residual * residual / weight;
            }
        }
    } else if let Some(gh) = ctx.base_gh_f64 {
        for &row in indices {
            let sample = gh[row as usize];
            let weight = sample.hess;
            if weight > 0.0 {
                let residual = sample.grad - weight * mean;
                dispersion += residual * residual / weight;
            }
        }
    }
    64.0 * f64::EPSILON * (dispersion * inv_w_root)
}

#[inline]
fn sum_scalar_range_ctx(ctx: &ForestSharedContextRef<'_>, indices: &[u32]) -> Result<(f64, f64)> {
    if let Some(base_gh) = ctx.base_gh {
        Ok(sum_scalar_range(base_gh, indices))
    } else if let Some(base_gh_f64) = ctx.base_gh_f64 {
        Ok(sum_scalar_range_f64(base_gh_f64, indices))
    } else {
        Err(ArborError::InvalidData {
            context: "sum_scalar_range_ctx",
            reason: "missing base_gh for scalar task".to_string(),
        })
    }
}

#[inline]
fn sum_scalar_range_f64(base_gh: &[GradHessF64], indices: &[u32]) -> (f64, f64) {
    let mut sg = 0.0_f64;
    let mut sh = 0.0_f64;
    for &rid in indices {
        let gh = base_gh[rid as usize];
        sg += gh.grad;
        sh += gh.hess;
    }
    (sg, sh)
}

#[inline]
fn can_node_attempt_split(
    ctx: &ForestSharedContextRef<'_>,
    node_len: usize,
    depth: u32,
    sum_grad: f64,
    sum_hess: f64,
    mc_cw: Option<&[f64]>,
) -> bool {
    if ctx.non_trivial_features.is_empty() {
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

#[inline]
fn sum_scalar_range(base_gh: &[GradHess], indices: &[u32]) -> (f64, f64) {
    let mut sg = 0.0_f64;
    let mut sh = 0.0_f64;
    for &rid in indices {
        let gh = base_gh[rid as usize];
        sg += f64::from(gh.grad);
        sh += f64::from(gh.hess);
    }
    (sg, sh)
}

#[inline]
fn sum_multiclass_range(
    labels: &[u16],
    sample_weight: Option<&[f64]>,
    indices: &[u32],
    out_cw: &mut [f64],
    out_cc: &mut [u32],
) -> f64 {
    out_cw.fill(0.0);
    out_cc.fill(0);
    let mut total_w = 0.0_f64;
    match sample_weight {
        Some(weights) => {
            for &rid in indices {
                let r = rid as usize;
                let c = usize::from(labels[r]);
                let w = weights[r];
                out_cw[c] += w;
                out_cc[c] += 1;
                total_w += w;
            }
        }
        None => {
            for &rid in indices {
                let c = usize::from(labels[rid as usize]);
                out_cw[c] += 1.0;
                out_cc[c] += 1;
            }
            total_w = indices.len() as f64;
        }
    }
    total_w
}

fn subtract_full_slot_in_place(
    ws: &mut ForestWorkerWorkspace,
    parent_slot: usize,
    small_slot: usize,
) -> Result<SubtractionStatus> {
    if let Some(pool) = ws.scalar_pool.as_mut() {
        let ((p_bins, p_cnts), (s_bins, s_cnts)) =
            pool.get_two_slots_and_counts_mut(parent_slot, small_slot)?;
        subtract_histograms_in_place(p_bins, p_cnts, s_bins, s_cnts, KernelBackend::Auto)
    } else if let Some(mc_pool) = ws.mc_pool.as_mut() {
        Ok(mc_pool.subtract_in_place(parent_slot, small_slot))
    } else {
        Err(ArborError::InvalidData {
            context: "subtract_full_slot_in_place",
            reason: "no active histogram pool".to_string(),
        })
    }
}

#[derive(Clone, Copy)]
enum OrderedGradSlice<'a> {
    F32(&'a [GradHess]),
    F64(&'a [GradHessF64]),
}

/// Builds histograms across all `ExecutionGroup`s into `slot` (using `pool` in parallel when
/// `pool.num_threads() > 1`, i.e., standalone CART).
fn build_full_slot_histogram(
    ctx: &ForestSharedContextRef<'_>,
    ws: &mut ForestWorkerWorkspace,
    node_id: usize,
    range: NodeRange,
    slot: usize,
    pool: &ThreadPool,
) -> Result<()> {
    let indices = &ws.indices.active()[range.as_range()];
    let num_classes = ctx.num_classes();
    let is_mc = num_classes >= 3;
    let groups = ctx.dataset.execution_groups();

    if !is_mc {
        let ordered = match ctx.spec.grad_hess_precision {
            GradHessPrecision::F32 => {
                let Some(base_gh) = ctx.base_gh else {
                    return Err(ArborError::InvalidData {
                        context: "build_full_slot_histogram",
                        reason: "missing base_gh".to_string(),
                    });
                };
                let Some(og) = ws.ordered_grads.as_mut() else {
                    return Err(ArborError::InvalidData {
                        context: "build_full_slot_histogram",
                        reason: "missing ordered_grads".to_string(),
                    });
                };
                OrderedGradSlice::F32(gather_ordered_grads(og, base_gh, indices, pool)?)
            }
            GradHessPrecision::F64 => {
                let Some(base_gh_f64) = ctx.base_gh_f64 else {
                    return Err(ArborError::InvalidData {
                        context: "build_full_slot_histogram",
                        reason: "missing base_gh_f64".to_string(),
                    });
                };
                let Some(og_f64) = ws.ordered_grads_f64.as_mut() else {
                    return Err(ArborError::InvalidData {
                        context: "build_full_slot_histogram",
                        reason: "missing ordered_grads_f64".to_string(),
                    });
                };
                OrderedGradSlice::F64(gather_ordered_grads_f64(
                    og_f64,
                    base_gh_f64,
                    indices,
                    pool,
                )?)
            }
        };
        let node = ws.build_nodes[node_id];
        let leaf_total = HistBin {
            sum_grad: node.sum_grad,
            sum_hess: node.sum_hess,
        };
        let Some(hpool) = ws.scalar_pool.as_mut() else {
            return Err(ArborError::InvalidData {
                context: "build_full_slot_histogram",
                reason: "missing scalar_pool".to_string(),
            });
        };
        let (slot_bins, slot_counts) = hpool.get_slot_and_counts_mut(slot)?;

        let active_t = hist_cart_node_threads(pool.num_threads(), range.len, groups.len());
        if active_t <= 1 {
            for &group in groups {
                build_scalar_execution_group(
                    ctx,
                    group,
                    indices,
                    ordered,
                    leaf_total,
                    slot_bins,
                    slot_counts,
                )?;
            }
            return Ok(());
        }

        // Parallel zero-allocation dispatch across disjoint `ExecutionGroup` slice chunks,
        // waking only `active_t` workers via `broadcast_up_to` proportionally to node work.
        // Because `QuantizedDataset::build_leaf_hist_layout()` lays out `execution_groups`
        // contiguously in ascending slot order, we split `slot_bins` and `slot_counts` cleanly
        // into disjoint `&mut` sub-slices in waves of up to `MAX_WAVE_SLOTS`.
        type GroupWaveSlot<'s> = CacheLineAligned<
            Mutex<Option<(ExecutionGroup, usize, &'s mut [HistBin], &'s mut [u32])>>,
        >;

        let mut cursor = 0usize;
        let mut rem_bins = slot_bins;
        let mut rem_counts = slot_counts;
        let mut g_idx = 0usize;
        while g_idx < groups.len() {
            let wave_len = (groups.len() - g_idx).min(MAX_WAVE_SLOTS);
            let wave_slots: [GroupWaveSlot<'_>; MAX_WAVE_SLOTS] =
                [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_WAVE_SLOTS];

            for (w, cell) in wave_slots.iter().take(wave_len).enumerate() {
                let group = groups[g_idx + w];
                let (g_start, g_len) = execution_group_slot_range(ctx, group)?;
                let skip = g_start - cursor;
                if skip > 0 {
                    let (_, after_b) = rem_bins.split_at_mut(skip);
                    let (_, after_c) = rem_counts.split_at_mut(skip);
                    rem_bins = after_b;
                    rem_counts = after_c;
                    cursor = g_start;
                }
                let (my_b, rest_b) = rem_bins.split_at_mut(g_len);
                let (my_c, rest_c) = rem_counts.split_at_mut(g_len);
                rem_bins = rest_b;
                rem_counts = rest_c;
                cursor += g_len;
                *cell
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) =
                    Some((group, g_start, my_b, my_c));
            }

            let err_slot: Mutex<Option<ArborError>> = Mutex::new(None);
            let next_w = core::sync::atomic::AtomicUsize::new(0);
            let wave_threads = active_t.min(wave_len);
            pool.broadcast_up_to(wave_threads, |_tid, _| {
                loop {
                    let w = next_w.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
                    if w >= wave_len {
                        break;
                    }
                    let taken = wave_slots[w]
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .take();
                    if let Some((group, g_start, my_b, my_c)) = taken
                        && let Err(e) = build_scalar_execution_group_local(
                            ctx, group, g_start, indices, ordered, leaf_total, my_b, my_c,
                        )
                    {
                        let mut eg = err_slot
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        if eg.is_none() {
                            *eg = Some(e);
                        }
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
            g_idx += wave_len;
        }
        Ok(())
    } else {
        let Some(labels) = ctx.labels else {
            return Err(ArborError::InvalidData {
                context: "build_full_slot_histogram",
                reason: "missing labels".to_string(),
            });
        };
        let n_off = node_id * num_classes;
        let node_cw = &ws.mc_node_cw_arena[n_off..n_off + num_classes];
        let node_cc = &ws.mc_node_cc_arena[n_off..n_off + num_classes];
        let Some(mc_pool) = ws.mc_pool.as_mut() else {
            return Err(ArborError::InvalidData {
                context: "build_full_slot_histogram",
                reason: "missing mc_pool".to_string(),
            });
        };
        let (slot_w, slot_cc, slot_cnt) = mc_pool.slot_mut(slot);

        for &group in groups {
            match group {
                ExecutionGroup::Single { feature } => {
                    let f = feature as usize;
                    let fm = ctx.layout.feature_meta(f)?;
                    let nb = usize::from(fm.num_bins);
                    let b_start = fm.slot_offset;
                    let cw_start = b_start * num_classes;
                    build_multiclass_unbundled_column(
                        &ctx.dataset.columns()[f],
                        &ctx.dataset.column_metas()[f],
                        indices,
                        labels,
                        ctx.sample_weight_f64,
                        node_cw,
                        node_cc,
                        &mut ws.mc_non_mfb_w,
                        &mut ws.mc_non_mfb_cc,
                        &mut slot_w[cw_start..cw_start + nb * num_classes],
                        &mut slot_cc[cw_start..cw_start + nb * num_classes],
                        &mut slot_cnt[b_start..b_start + nb],
                    )?;
                }
                ExecutionGroup::Bundle { bundle_id } => {
                    let bundle = &ctx.dataset.bundles()[bundle_id as usize];
                    for (sub_idx, sub) in bundle.sub_features().iter().enumerate() {
                        let f = sub.feature as usize;
                        let fm = ctx.layout.feature_meta(f)?;
                        let nb = usize::from(fm.num_bins);
                        let b_start = fm.slot_offset;
                        let cw_start = b_start * num_classes;
                        build_multiclass_bundled_subfeature(
                            bundle,
                            sub_idx,
                            indices,
                            labels,
                            ctx.sample_weight_f64,
                            node_cw,
                            node_cc,
                            &mut ws.mc_non_mfb_w,
                            &mut ws.mc_non_mfb_cc,
                            &mut slot_w[cw_start..cw_start + nb * num_classes],
                            &mut slot_cc[cw_start..cw_start + nb * num_classes],
                            &mut slot_cnt[b_start..b_start + nb],
                        )?;
                    }
                }
            }
        }
        Ok(())
    }
}

#[inline]
fn execution_group_slot_range(
    ctx: &ForestSharedContextRef<'_>,
    group: ExecutionGroup,
) -> Result<(usize, usize)> {
    match group {
        ExecutionGroup::Single { feature } => {
            let fm = ctx.layout.feature_meta(feature as usize)?;
            Ok((fm.slot_offset, fm.padded_bins))
        }
        ExecutionGroup::Bundle { bundle_id } => {
            let bm = &ctx.bundle_metas[bundle_id as usize];
            Ok((bm.group_slot_start, bm.group_slot_len))
        }
    }
}

fn build_scalar_execution_group(
    ctx: &ForestSharedContextRef<'_>,
    group: ExecutionGroup,
    indices: &[u32],
    ordered: OrderedGradSlice<'_>,
    leaf_total: HistBin,
    slot_bins: &mut [HistBin],
    slot_counts: &mut [u32],
) -> Result<()> {
    match group {
        ExecutionGroup::Single { feature } => {
            let f = feature as usize;
            let (fbins, fcnts) = ctx.layout.slice_feature_mut(f, slot_bins, slot_counts)?;
            match ordered {
                OrderedGradSlice::F32(ord) => build_column_histogram_indexed(
                    &ctx.dataset.columns()[f],
                    &ctx.dataset.column_metas()[f],
                    indices,
                    ord,
                    Some(true),
                    leaf_total,
                    fbins,
                    fcnts,
                    KernelBackend::Auto,
                ),
                OrderedGradSlice::F64(ord) => build_column_histogram_indexed_f64(
                    &ctx.dataset.columns()[f],
                    &ctx.dataset.column_metas()[f],
                    indices,
                    ord,
                    Some(true),
                    leaf_total,
                    fbins,
                    fcnts,
                    KernelBackend::Auto,
                ),
            }
        }
        ExecutionGroup::Bundle { bundle_id } => {
            let b_id = bundle_id as usize;
            let bm = &ctx.bundle_metas[b_id];
            let end = bm.group_slot_start + bm.group_slot_len;
            match ordered {
                OrderedGradSlice::F32(ord) => ctx.dataset.bundles()[b_id].build_histograms_indexed(
                    indices,
                    ord,
                    Some(true),
                    leaf_total,
                    bm.group_slot_start,
                    bm.eb_to_rel_slot_bin.as_slice(),
                    None,
                    false,
                    &mut slot_bins[bm.group_slot_start..end],
                    &mut slot_counts[bm.group_slot_start..end],
                ),
                OrderedGradSlice::F64(ord) => ctx.dataset.bundles()[b_id]
                    .build_histograms_indexed_f64(
                        indices,
                        ord,
                        Some(true),
                        leaf_total,
                        bm.group_slot_start,
                        bm.eb_to_rel_slot_bin.as_slice(),
                        None,
                        false,
                        &mut slot_bins[bm.group_slot_start..end],
                        &mut slot_counts[bm.group_slot_start..end],
                    ),
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_scalar_execution_group_local(
    ctx: &ForestSharedContextRef<'_>,
    group: ExecutionGroup,
    g_start: usize,
    indices: &[u32],
    ordered: OrderedGradSlice<'_>,
    leaf_total: HistBin,
    local_bins: &mut [HistBin],
    local_counts: &mut [u32],
) -> Result<()> {
    match group {
        ExecutionGroup::Single { feature } => {
            let f = feature as usize;
            let nb = usize::from(ctx.dataset.column_metas()[f].num_bins);
            match ordered {
                OrderedGradSlice::F32(ord) => build_column_histogram_indexed(
                    &ctx.dataset.columns()[f],
                    &ctx.dataset.column_metas()[f],
                    indices,
                    ord,
                    Some(true),
                    leaf_total,
                    &mut local_bins[..nb],
                    &mut local_counts[..nb],
                    KernelBackend::Auto,
                ),
                OrderedGradSlice::F64(ord) => build_column_histogram_indexed_f64(
                    &ctx.dataset.columns()[f],
                    &ctx.dataset.column_metas()[f],
                    indices,
                    ord,
                    Some(true),
                    leaf_total,
                    &mut local_bins[..nb],
                    &mut local_counts[..nb],
                    KernelBackend::Auto,
                ),
            }
        }
        ExecutionGroup::Bundle { bundle_id } => {
            let b_id = bundle_id as usize;
            let bm = &ctx.bundle_metas[b_id];
            match ordered {
                OrderedGradSlice::F32(ord) => ctx.dataset.bundles()[b_id].build_histograms_indexed(
                    indices,
                    ord,
                    Some(true),
                    leaf_total,
                    g_start,
                    bm.eb_to_rel_slot_bin.as_slice(),
                    None,
                    false,
                    local_bins,
                    local_counts,
                ),
                OrderedGradSlice::F64(ord) => ctx.dataset.bundles()[b_id]
                    .build_histograms_indexed_f64(
                        indices,
                        ord,
                        Some(true),
                        leaf_total,
                        g_start,
                        bm.eb_to_rel_slot_bin.as_slice(),
                        None,
                        false,
                        local_bins,
                        local_counts,
                    ),
            }
        }
    }
}

/// Evaluates all non-trivial features in ascending `feature` order from a populated full slot.
fn find_best_split_from_full_slot(
    ctx: &ForestSharedContextRef<'_>,
    ws: &mut ForestWorkerWorkspace,
    node_id: usize,
    slot: usize,
    params: &SplitEvalParams,
    rng: &mut Xoshiro256PlusPlus,
) -> Result<Option<SplitCandidate>> {
    ws.split_scratch.reset_node();
    let node = ws.build_nodes[node_id];
    let num_classes = ctx.num_classes();
    let is_mc = num_classes >= 3;

    if !is_mc {
        let Some(hpool) = ws.scalar_pool.as_ref() else {
            return Err(ArborError::InvalidData {
                context: "find_best_split_from_full_slot",
                reason: "missing scalar_pool".to_string(),
            });
        };
        let (slot_bins, slot_counts) = hpool.get_slot_and_counts(slot)?;
        let parent = ScalarNodeStats {
            sum_grad: node.sum_grad,
            sum_hess: node.sum_hess,
            count: node.sample_count,
        };
        for &feat_u32 in ctx.non_trivial_features {
            let f = feat_u32 as usize;
            let (fbins, fcnts) = ctx.layout.slice_feature(f, slot_bins, slot_counts)?;
            let _ = evaluate_scalar_feature(
                feat_u32,
                &ctx.dataset.column_metas()[f],
                fbins,
                fcnts,
                parent,
                ctx.task,
                params,
                rng,
                &mut ws.split_scratch,
            );
        }
    } else {
        let ForestTask::MulticlassClassification { criterion, .. } = ctx.task else {
            return Ok(None);
        };
        let Some(mc_pool) = ws.mc_pool.as_ref() else {
            return Err(ArborError::InvalidData {
                context: "find_best_split_from_full_slot",
                reason: "missing mc_pool".to_string(),
            });
        };
        let (slot_w, slot_cnt) = mc_pool.slot_ref(slot);
        let n_off = node_id * num_classes;
        let parent_cw = &ws.mc_node_cw_arena[n_off..n_off + num_classes];
        for &feat_u32 in ctx.non_trivial_features {
            let f = feat_u32 as usize;
            let fm = ctx.layout.feature_meta(f)?;
            let nb = usize::from(fm.num_bins);
            let b_start = fm.slot_offset;
            let cw_start = b_start * num_classes;
            let _ = evaluate_multiclass_feature(
                feat_u32,
                &ctx.dataset.column_metas()[f],
                &slot_w[cw_start..cw_start + nb * num_classes],
                &slot_cnt[b_start..b_start + nb],
                parent_cw,
                node.sum_hess,
                node.sample_count,
                criterion,
                params,
                rng,
                &mut ws.split_scratch,
            );
        }
    }

    Ok(ws.split_scratch.best())
}

/// 1-slot L1d-resident lazy Fisher-Yates feature sampler (`mtry < n_non_trivial_features`),
/// scanning ONLY sampled features and skipping node-constant features without wasting `mtry` draws.
fn find_best_split_mtry_single_slot(
    ctx: &ForestSharedContextRef<'_>,
    ws: &mut ForestWorkerWorkspace,
    node_id: usize,
    range: NodeRange,
    params: &SplitEvalParams,
    rng: &mut Xoshiro256PlusPlus,
) -> Result<Option<SplitCandidate>> {
    ws.split_scratch.reset_node();
    let n_nt = ctx.non_trivial_features.len();
    if n_nt == 0 {
        return Ok(None);
    }

    let node = ws.build_nodes[node_id];
    let num_classes = ctx.num_classes();
    let is_mc = num_classes >= 3;
    let indices = &ws.indices.active()[range.as_range()];

    // Gather ordered grads once for this node (Regression & Binary).
    if !is_mc {
        match ctx.spec.grad_hess_precision {
            GradHessPrecision::F32 => {
                let Some(base_gh) = ctx.base_gh else {
                    return Err(ArborError::InvalidData {
                        context: "find_best_split_mtry_single_slot",
                        reason: "missing base_gh".to_string(),
                    });
                };
                let Some(og) = ws.ordered_grads.as_mut() else {
                    return Err(ArborError::InvalidData {
                        context: "find_best_split_mtry_single_slot",
                        reason: "missing ordered_grads".to_string(),
                    });
                };
                let _ = og.gather_from_indices(base_gh, indices)?;
            }
            GradHessPrecision::F64 => {
                let Some(base_gh_f64) = ctx.base_gh_f64 else {
                    return Err(ArborError::InvalidData {
                        context: "find_best_split_mtry_single_slot",
                        reason: "missing base_gh_f64".to_string(),
                    });
                };
                let Some(og_f64) = ws.ordered_grads_f64.as_mut() else {
                    return Err(ArborError::InvalidData {
                        context: "find_best_split_mtry_single_slot",
                        reason: "missing ordered_grads_f64".to_string(),
                    });
                };
                let _ = og_f64.gather_from_indices(base_gh_f64, indices)?;
            }
        }
    }

    let use_all_ordered = ctx.mtry >= n_nt;
    if !use_all_ordered {
        ws.feat_perm[..n_nt].copy_from_slice(ctx.non_trivial_features);
    }
    let mut evaluated = 0usize;
    let mut remaining = n_nt;
    let mut asc_idx = 0usize;

    let leaf_total = HistBin {
        sum_grad: node.sum_grad,
        sum_hess: node.sum_hess,
    };
    let parent_scalar = ScalarNodeStats {
        sum_grad: node.sum_grad,
        sum_hess: node.sum_hess,
        count: node.sample_count,
    };

    while evaluated < ctx.mtry && remaining > 0 {
        let feat_u32 = if use_all_ordered {
            let f = ctx.non_trivial_features[asc_idx];
            asc_idx += 1;
            remaining -= 1;
            f
        } else {
            let pick = rng.next_usize_below(remaining);
            ws.feat_perm.swap(pick, remaining - 1);
            remaining -= 1;
            ws.feat_perm[remaining]
        };
        let f = feat_u32 as usize;
        let meta = &ctx.dataset.column_metas()[f];
        let nb = usize::from(meta.num_bins);

        let non_constant = if !is_mc {
            match ctx.spec.grad_hess_precision {
                GradHessPrecision::F32 => {
                    let ordered = match ws.ordered_grads.as_ref() {
                        Some(og) => &og.as_slice()[..indices.len()],
                        None => {
                            return Err(ArborError::InvalidData {
                                context: "find_best_split_mtry_single_slot",
                                reason: "missing ordered_grads".to_string(),
                            });
                        }
                    };
                    if let Some((bundle_id, sub_idx)) = ctx.dataset.feature_bundle_location(f) {
                        build_single_bundled_scalar_hist(
                            &ctx.dataset.bundles()[bundle_id as usize],
                            sub_idx as usize,
                            indices,
                            ordered,
                            leaf_total,
                            &mut ws.scalar_single_bins[..nb],
                            &mut ws.scalar_single_counts[..nb],
                        )?;
                    } else {
                        build_column_histogram_indexed(
                            &ctx.dataset.columns()[f],
                            meta,
                            indices,
                            ordered,
                            Some(true),
                            leaf_total,
                            &mut ws.scalar_single_bins[..nb],
                            &mut ws.scalar_single_counts[..nb],
                            KernelBackend::Auto,
                        )?;
                    }
                }
                GradHessPrecision::F64 => {
                    let ordered = match ws.ordered_grads_f64.as_ref() {
                        Some(og) => &og.as_slice()[..indices.len()],
                        None => {
                            return Err(ArborError::InvalidData {
                                context: "find_best_split_mtry_single_slot",
                                reason: "missing ordered_grads_f64".to_string(),
                            });
                        }
                    };
                    if let Some((bundle_id, sub_idx)) = ctx.dataset.feature_bundle_location(f) {
                        build_single_bundled_scalar_hist(
                            &ctx.dataset.bundles()[bundle_id as usize],
                            sub_idx as usize,
                            indices,
                            ordered,
                            leaf_total,
                            &mut ws.scalar_single_bins[..nb],
                            &mut ws.scalar_single_counts[..nb],
                        )?;
                    } else {
                        build_column_histogram_indexed_f64(
                            &ctx.dataset.columns()[f],
                            meta,
                            indices,
                            ordered,
                            Some(true),
                            leaf_total,
                            &mut ws.scalar_single_bins[..nb],
                            &mut ws.scalar_single_counts[..nb],
                            KernelBackend::Auto,
                        )?;
                    }
                }
            }
            evaluate_scalar_feature(
                feat_u32,
                meta,
                &ws.scalar_single_bins[..nb],
                &ws.scalar_single_counts[..nb],
                parent_scalar,
                ctx.task,
                params,
                rng,
                &mut ws.split_scratch,
            )
        } else {
            let ForestTask::MulticlassClassification { criterion, .. } = ctx.task else {
                return Ok(None);
            };
            let Some(labels) = ctx.labels else {
                return Err(ArborError::InvalidData {
                    context: "find_best_split_mtry_single_slot",
                    reason: "missing labels".to_string(),
                });
            };
            let n_off = node_id * num_classes;
            let node_cw = &ws.mc_node_cw_arena[n_off..n_off + num_classes];
            let node_cc = &ws.mc_node_cc_arena[n_off..n_off + num_classes];
            if let Some((bundle_id, sub_idx)) = ctx.dataset.feature_bundle_location(f) {
                build_multiclass_bundled_subfeature(
                    &ctx.dataset.bundles()[bundle_id as usize],
                    sub_idx as usize,
                    indices,
                    labels,
                    ctx.sample_weight_f64,
                    node_cw,
                    node_cc,
                    &mut ws.mc_non_mfb_w,
                    &mut ws.mc_non_mfb_cc,
                    &mut ws.mc_single_weights[..nb * num_classes],
                    &mut ws.mc_single_class_counts[..nb * num_classes],
                    &mut ws.mc_single_counts[..nb],
                )?;
            } else {
                build_multiclass_unbundled_column(
                    &ctx.dataset.columns()[f],
                    meta,
                    indices,
                    labels,
                    ctx.sample_weight_f64,
                    node_cw,
                    node_cc,
                    &mut ws.mc_non_mfb_w,
                    &mut ws.mc_non_mfb_cc,
                    &mut ws.mc_single_weights[..nb * num_classes],
                    &mut ws.mc_single_class_counts[..nb * num_classes],
                    &mut ws.mc_single_counts[..nb],
                )?;
            }
            evaluate_multiclass_feature(
                feat_u32,
                meta,
                &ws.mc_single_weights[..nb * num_classes],
                &ws.mc_single_counts[..nb],
                node_cw,
                node.sum_hess,
                node.sample_count,
                criterion,
                params,
                rng,
                &mut ws.split_scratch,
            )
        };

        if non_constant {
            evaluated += 1;
        }
    }

    Ok(ws.split_scratch.best())
}

/// Zero-allocation single-sub-feature histogram builder over an EFB [`FeatureBundle`] for
/// Regression & Binary ($K = 2$), generic over [`GradSample`] (`GradHess` or `GradHessF64`).
fn build_single_bundled_scalar_hist<G: GradSample>(
    bundle: &FeatureBundle,
    sub_idx: usize,
    indices: &[u32],
    ordered_grads: &[G],
    leaf_total: HistBin,
    out_hist: &mut [HistBin],
    out_counts: &mut [u32],
) -> Result<()> {
    let sub = bundle.sub_features()[sub_idx];
    let nb = usize::from(sub.num_bins);
    let mfb = usize::from(sub.most_freq_bin);
    let lo_eb = sub.bin_offset;
    let hi_eb = lo_eb + sub.span();
    let leaf_count = indices.len() as u32;

    out_hist[..nb].fill(HistBin::zero());
    out_counts[..nb].fill(0);
    if leaf_count == 0 {
        return Ok(());
    }

    let mut non_mfb_sum = HistBin::zero();
    let mut non_mfb_count = 0u32;

    match bundle.column() {
        BundledColumn::DenseU8 { bins } => {
            let b_slice = bins.as_slice();
            for (&rid, &gh) in indices.iter().zip(ordered_grads.iter()) {
                let eb = u16::from(b_slice[rid as usize]);
                if eb >= lo_eb && eb < hi_eb {
                    let b = usize::from(sub.decode_bin(eb));
                    gh.accumulate_into(&mut out_hist[b]);
                    out_counts[b] += 1;
                    gh.accumulate_into(&mut non_mfb_sum);
                    non_mfb_count += 1;
                }
            }
        }
        BundledColumn::DenseU16 { bins } => {
            let b_slice = bins.as_slice();
            for (&rid, &gh) in indices.iter().zip(ordered_grads.iter()) {
                let eb = b_slice[rid as usize];
                if eb >= lo_eb && eb < hi_eb {
                    let b = usize::from(sub.decode_bin(eb));
                    gh.accumulate_into(&mut out_hist[b]);
                    out_counts[b] += 1;
                    gh.accumulate_into(&mut non_mfb_sum);
                    non_mfb_count += 1;
                }
            }
        }
        BundledColumn::SparseU8 {
            row_indices, bins, ..
        } => {
            let rows = row_indices.as_slice();
            let vals = bins.as_slice();
            scan_sparse_sorted_scalar(
                rows,
                indices,
                ordered_grads,
                |p| u16::from(vals[p]),
                |eb, gh| {
                    if eb >= lo_eb && eb < hi_eb {
                        let b = usize::from(sub.decode_bin(eb));
                        gh.accumulate_into(&mut out_hist[b]);
                        out_counts[b] += 1;
                        gh.accumulate_into(&mut non_mfb_sum);
                        non_mfb_count += 1;
                    }
                },
            );
        }
        BundledColumn::SparseU16 {
            row_indices, bins, ..
        } => {
            let rows = row_indices.as_slice();
            let vals = bins.as_slice();
            scan_sparse_sorted_scalar(
                rows,
                indices,
                ordered_grads,
                |p| vals[p],
                |eb, gh| {
                    if eb >= lo_eb && eb < hi_eb {
                        let b = usize::from(sub.decode_bin(eb));
                        gh.accumulate_into(&mut out_hist[b]);
                        out_counts[b] += 1;
                        gh.accumulate_into(&mut non_mfb_sum);
                        non_mfb_count += 1;
                    }
                },
            );
        }
    }

    let mfb_count = leaf_count.saturating_sub(non_mfb_count);
    out_counts[mfb] = mfb_count;
    if mfb_count == 0 {
        out_hist[mfb] = HistBin::zero();
    } else if non_mfb_count == 0 {
        out_hist[mfb] = leaf_total;
    } else {
        let diff = HistBin::subtract(leaf_total, non_mfb_sum);
        if !check_scalar_bin_cancellation(leaf_total, non_mfb_sum, diff) {
            out_hist[mfb] = diff;
        } else {
            let mut mfb_hist = HistBin::zero();
            for (&rid, &gh) in indices.iter().zip(ordered_grads.iter()) {
                let b = usize::from(bundle.bin_at_sub(rid as usize, sub_idx)?);
                if b == mfb {
                    gh.accumulate_into(&mut mfb_hist);
                }
            }
            out_hist[mfb] = mfb_hist;
        }
    }

    Ok(())
}

/// Two-pointer / galloping merge between strictly ascending `sparse_rows` and monotone
/// non-decreasing `indices` (supporting duplicate bagged indices).
#[inline]
fn scan_sparse_sorted_scalar<G: GradSample, GetBin, Visit>(
    sparse_rows: &[u32],
    indices: &[u32],
    ordered_grads: &[G],
    get_bin: GetBin,
    mut visit: Visit,
) where
    GetBin: Fn(usize) -> u16,
    Visit: FnMut(u16, G),
{
    if indices.is_empty() || sparse_rows.is_empty() {
        return;
    }
    let first_rid = indices[0];
    let last_rid = indices[indices.len() - 1];
    let lo = sparse_rows.partition_point(|&r| r < first_rid);
    let hi = lo + sparse_rows[lo..].partition_point(|&r| r <= last_rid);
    if lo == hi {
        return;
    }

    if (hi - lo).saturating_mul(16) < indices.len() {
        let mut cursor = 0usize;
        for (p, &sp_row) in sparse_rows.iter().enumerate().take(hi).skip(lo) {
            cursor += indices[cursor..].partition_point(|&r| r < sp_row);
            if cursor >= indices.len() {
                break;
            }
            if indices[cursor] == sp_row {
                let bin = get_bin(p);
                while cursor < indices.len() && indices[cursor] == sp_row {
                    visit(bin, ordered_grads[cursor]);
                    cursor += 1;
                }
            }
        }
    } else {
        let mut i = 0usize;
        let mut p = lo;
        while i < indices.len() && p < hi {
            let rid = indices[i];
            let sp_row = sparse_rows[p];
            if rid < sp_row {
                i += 1;
            } else if rid > sp_row {
                p += 1;
            } else {
                visit(get_bin(p), ordered_grads[i]);
                i += 1;
                if i == indices.len() || indices[i] != sp_row {
                    p += 1;
                }
            }
        }
    }
}

/// Two-pointer / galloping merge between strictly ascending `sparse_rows` and monotone
/// non-decreasing `indices` for multiclass histogram accumulation.
#[inline]
fn scan_sparse_sorted_rows<GetBin, Visit>(
    sparse_rows: &[u32],
    indices: &[u32],
    get_bin: GetBin,
    mut visit: Visit,
) where
    GetBin: Fn(usize) -> u16,
    Visit: FnMut(u16, usize),
{
    if indices.is_empty() || sparse_rows.is_empty() {
        return;
    }
    let first_rid = indices[0];
    let last_rid = indices[indices.len() - 1];
    let lo = sparse_rows.partition_point(|&r| r < first_rid);
    let hi = lo + sparse_rows[lo..].partition_point(|&r| r <= last_rid);
    if lo == hi {
        return;
    }

    if (hi - lo).saturating_mul(16) < indices.len() {
        let mut cursor = 0usize;
        for (p, &sp_row) in sparse_rows.iter().enumerate().take(hi).skip(lo) {
            cursor += indices[cursor..].partition_point(|&r| r < sp_row);
            if cursor >= indices.len() {
                break;
            }
            if indices[cursor] == sp_row {
                let bin = get_bin(p);
                while cursor < indices.len() && indices[cursor] == sp_row {
                    visit(bin, sp_row as usize);
                    cursor += 1;
                }
            }
        }
    } else {
        let mut i = 0usize;
        let mut p = lo;
        while i < indices.len() && p < hi {
            let rid = indices[i];
            let sp_row = sparse_rows[p];
            if rid < sp_row {
                i += 1;
            } else if rid > sp_row {
                p += 1;
            } else {
                visit(get_bin(p), rid as usize);
                i += 1;
                if i == indices.len() || indices[i] != sp_row {
                    p += 1;
                }
            }
        }
    }
}

/// Zero-allocation multiclass histogram builder over any unbundled [`FeatureColumn`].
#[allow(clippy::too_many_arguments)]
fn build_multiclass_unbundled_column(
    column: &FeatureColumn,
    meta: &FeatureColumnMeta,
    indices: &[u32],
    labels: &[u16],
    sample_weight: Option<&[f64]>,
    node_cw: &[f64],
    node_cc: &[u32],
    non_mfb_w: &mut [f64],
    non_mfb_cc: &mut [u32],
    out_w: &mut [f64],
    out_cc: &mut [u32],
    out_counts: &mut [u32],
) -> Result<()> {
    let k = node_cw.len();
    let nb = usize::from(meta.num_bins);
    out_w[..nb * k].fill(0.0);
    out_cc[..nb * k].fill(0);
    out_counts[..nb].fill(0);
    if indices.is_empty() {
        return Ok(());
    }

    match column {
        FeatureColumn::Trivial { .. } => {
            out_w[..k].copy_from_slice(node_cw);
            out_cc[..k].copy_from_slice(node_cc);
            out_counts[0] = indices.len() as u32;
        }
        FeatureColumn::DenseU4 { packed_bins, .. } => {
            let packed = packed_bins.as_slice();
            for &rid in indices {
                let r = rid as usize;
                let byte = packed[r >> 1];
                let b = if (r & 1) == 0 {
                    (byte & 0x0F) as usize
                } else {
                    (byte >> 4) as usize
                };
                let c = usize::from(labels[r]);
                let w = sample_weight.map_or(1.0_f64, |ws| ws[r]);
                out_w[b * k + c] += w;
                out_cc[b * k + c] += 1;
                out_counts[b] += 1;
            }
        }
        FeatureColumn::DenseU8 { bins } => {
            let b_slice = bins.as_slice();
            for &rid in indices {
                let r = rid as usize;
                let b = usize::from(b_slice[r]);
                let c = usize::from(labels[r]);
                let w = sample_weight.map_or(1.0_f64, |ws| ws[r]);
                out_w[b * k + c] += w;
                out_cc[b * k + c] += 1;
                out_counts[b] += 1;
            }
        }
        FeatureColumn::DenseU16 { bins } => {
            let b_slice = bins.as_slice();
            for &rid in indices {
                let r = rid as usize;
                let b = usize::from(b_slice[r]);
                let c = usize::from(labels[r]);
                let w = sample_weight.map_or(1.0_f64, |ws| ws[r]);
                out_w[b * k + c] += w;
                out_cc[b * k + c] += 1;
                out_counts[b] += 1;
            }
        }
        FeatureColumn::SparseU8 {
            row_indices,
            bins,
            most_freq_bin,
            ..
        } => {
            let mfb = usize::from(*most_freq_bin);
            non_mfb_w.fill(0.0);
            non_mfb_cc.fill(0);
            let mut non_mfb_cnt = 0u32;
            let vals = bins.as_slice();
            scan_sparse_sorted_rows(
                row_indices.as_slice(),
                indices,
                |p| u16::from(vals[p]),
                |bin, r| {
                    let b = usize::from(bin);
                    let c = usize::from(labels[r]);
                    let w = sample_weight.map_or(1.0_f64, |ws| ws[r]);
                    out_w[b * k + c] += w;
                    out_cc[b * k + c] += 1;
                    out_counts[b] += 1;
                    non_mfb_w[c] += w;
                    non_mfb_cc[c] += 1;
                    non_mfb_cnt += 1;
                },
            );
            reconstruct_mc_mfb(
                mfb,
                indices,
                labels,
                sample_weight,
                node_cw,
                node_cc,
                non_mfb_w,
                non_mfb_cc,
                non_mfb_cnt,
                out_w,
                out_cc,
                out_counts,
                |r| column.bin_at(r),
            )?;
        }
        FeatureColumn::SparseU16 {
            row_indices,
            bins,
            most_freq_bin,
            ..
        } => {
            let mfb = usize::from(*most_freq_bin);
            non_mfb_w.fill(0.0);
            non_mfb_cc.fill(0);
            let mut non_mfb_cnt = 0u32;
            let vals = bins.as_slice();
            scan_sparse_sorted_rows(
                row_indices.as_slice(),
                indices,
                |p| vals[p],
                |bin, r| {
                    let b = usize::from(bin);
                    let c = usize::from(labels[r]);
                    let w = sample_weight.map_or(1.0_f64, |ws| ws[r]);
                    out_w[b * k + c] += w;
                    out_cc[b * k + c] += 1;
                    out_counts[b] += 1;
                    non_mfb_w[c] += w;
                    non_mfb_cc[c] += 1;
                    non_mfb_cnt += 1;
                },
            );
            reconstruct_mc_mfb(
                mfb,
                indices,
                labels,
                sample_weight,
                node_cw,
                node_cc,
                non_mfb_w,
                non_mfb_cc,
                non_mfb_cnt,
                out_w,
                out_cc,
                out_counts,
                |r| column.bin_at(r),
            )?;
        }
    }
    Ok(())
}

/// Zero-allocation multiclass histogram builder for one sub-feature inside an EFB [`FeatureBundle`].
#[allow(clippy::too_many_arguments)]
fn build_multiclass_bundled_subfeature(
    bundle: &FeatureBundle,
    sub_idx: usize,
    indices: &[u32],
    labels: &[u16],
    sample_weight: Option<&[f64]>,
    node_cw: &[f64],
    node_cc: &[u32],
    non_mfb_w: &mut [f64],
    non_mfb_cc: &mut [u32],
    out_w: &mut [f64],
    out_cc: &mut [u32],
    out_counts: &mut [u32],
) -> Result<()> {
    let sub = bundle.sub_features()[sub_idx];
    let k = node_cw.len();
    let nb = usize::from(sub.num_bins);
    let mfb = usize::from(sub.most_freq_bin);
    let lo_eb = sub.bin_offset;
    let hi_eb = lo_eb + sub.span();

    out_w[..nb * k].fill(0.0);
    out_cc[..nb * k].fill(0);
    out_counts[..nb].fill(0);
    if indices.is_empty() {
        return Ok(());
    }

    non_mfb_w.fill(0.0);
    non_mfb_cc.fill(0);
    let mut non_mfb_cnt = 0u32;

    match bundle.column() {
        BundledColumn::DenseU8 { bins } => {
            let b_slice = bins.as_slice();
            for &rid in indices {
                let r = rid as usize;
                let eb = u16::from(b_slice[r]);
                if eb >= lo_eb && eb < hi_eb {
                    let b = usize::from(sub.decode_bin(eb));
                    let c = usize::from(labels[r]);
                    let w = sample_weight.map_or(1.0_f64, |ws| ws[r]);
                    out_w[b * k + c] += w;
                    out_cc[b * k + c] += 1;
                    out_counts[b] += 1;
                    non_mfb_w[c] += w;
                    non_mfb_cc[c] += 1;
                    non_mfb_cnt += 1;
                }
            }
        }
        BundledColumn::DenseU16 { bins } => {
            let b_slice = bins.as_slice();
            for &rid in indices {
                let r = rid as usize;
                let eb = b_slice[r];
                if eb >= lo_eb && eb < hi_eb {
                    let b = usize::from(sub.decode_bin(eb));
                    let c = usize::from(labels[r]);
                    let w = sample_weight.map_or(1.0_f64, |ws| ws[r]);
                    out_w[b * k + c] += w;
                    out_cc[b * k + c] += 1;
                    out_counts[b] += 1;
                    non_mfb_w[c] += w;
                    non_mfb_cc[c] += 1;
                    non_mfb_cnt += 1;
                }
            }
        }
        BundledColumn::SparseU8 {
            row_indices, bins, ..
        } => {
            let vals = bins.as_slice();
            scan_sparse_sorted_rows(
                row_indices.as_slice(),
                indices,
                |p| u16::from(vals[p]),
                |eb, r| {
                    if eb >= lo_eb && eb < hi_eb {
                        let b = usize::from(sub.decode_bin(eb));
                        let c = usize::from(labels[r]);
                        let w = sample_weight.map_or(1.0_f64, |ws| ws[r]);
                        out_w[b * k + c] += w;
                        out_cc[b * k + c] += 1;
                        out_counts[b] += 1;
                        non_mfb_w[c] += w;
                        non_mfb_cc[c] += 1;
                        non_mfb_cnt += 1;
                    }
                },
            );
        }
        BundledColumn::SparseU16 {
            row_indices, bins, ..
        } => {
            let vals = bins.as_slice();
            scan_sparse_sorted_rows(
                row_indices.as_slice(),
                indices,
                |p| vals[p],
                |eb, r| {
                    if eb >= lo_eb && eb < hi_eb {
                        let b = usize::from(sub.decode_bin(eb));
                        let c = usize::from(labels[r]);
                        let w = sample_weight.map_or(1.0_f64, |ws| ws[r]);
                        out_w[b * k + c] += w;
                        out_cc[b * k + c] += 1;
                        out_counts[b] += 1;
                        non_mfb_w[c] += w;
                        non_mfb_cc[c] += 1;
                        non_mfb_cnt += 1;
                    }
                },
            );
        }
    }

    reconstruct_mc_mfb(
        mfb,
        indices,
        labels,
        sample_weight,
        node_cw,
        node_cc,
        non_mfb_w,
        non_mfb_cc,
        non_mfb_cnt,
        out_w,
        out_cc,
        out_counts,
        |r| bundle.bin_at_sub(r, sub_idx),
    )
}

#[allow(clippy::too_many_arguments)]
fn reconstruct_mc_mfb<BinLookupFn>(
    mfb: usize,
    indices: &[u32],
    labels: &[u16],
    sample_weight: Option<&[f64]>,
    node_cw: &[f64],
    node_cc: &[u32],
    non_mfb_w: &[f64],
    non_mfb_cc: &[u32],
    non_mfb_cnt: u32,
    out_w: &mut [f64],
    out_cc: &mut [u32],
    out_counts: &mut [u32],
    bin_at_row: BinLookupFn,
) -> Result<()>
where
    BinLookupFn: Fn(usize) -> Result<u16>,
{
    let k = node_cw.len();
    let mfb_count = (indices.len() as u32).saturating_sub(non_mfb_cnt);
    out_counts[mfb] = mfb_count;
    let off = mfb * k;
    if mfb_count == 0 {
        out_w[off..off + k].fill(0.0);
        out_cc[off..off + k].fill(0);
        return Ok(());
    }
    if non_mfb_cnt == 0 {
        out_w[off..off + k].copy_from_slice(node_cw);
        out_cc[off..off + k].copy_from_slice(node_cc);
        return Ok(());
    }

    let mut cancelled = false;
    for c in 0..k {
        let dcc = node_cc[c].saturating_sub(non_mfb_cc[c]);
        out_cc[off + c] = dcc;
        if dcc == 0 {
            out_w[off + c] = 0.0;
        } else {
            let p = node_cw[c];
            let s = non_mfb_w[c];
            let d = p - s;
            out_w[off + c] = d;
            if d < 0.0 || (p > 0.0 && s > 0.0 && p.max(s) > CANCELLATION_RATIO_LIMIT * d) {
                cancelled = true;
            }
        }
    }

    if cancelled {
        out_w[off..off + k].fill(0.0);
        out_cc[off..off + k].fill(0);
        for &rid in indices {
            let r = rid as usize;
            if usize::from(bin_at_row(r)?) == mfb {
                let c = usize::from(labels[r]);
                let w = sample_weight.map_or(1.0_f64, |ws| ws[r]);
                out_w[off + c] += w;
                out_cc[off + c] += 1;
            }
        }
    }

    Ok(())
}

/// Compiles DFS `ws.build_nodes` into BFS topological order (`0 < lc < rc < n_nodes`) inside
/// `ws.compiled_buf`, computing subtraction-free Huygens `node_impurities()` and honest
/// `est_leaf_ids` with zero heap allocations.
fn compile_build_nodes_to_bfs(
    ctx: &ForestSharedContextRef<'_>,
    ws: &mut ForestWorkerWorkspace,
    honest_zero_weight_root: bool,
) -> Result<()> {
    let n_trees_f = f64::from(ctx.spec.n_trees);
    let num_classes = ctx.num_classes();
    let is_honest = ctx.spec.honesty.is_some();
    let is_reg = ctx.task == ForestTask::Regression;

    // Unconditionally finalize leaf/internal `(sum_grad, sum_hess)` from exact `f64` targets &
    // weights on non-honest F32 regression/binary trees (matching honest F32, multiclass F32, and
    // Exact). This guarantees `0`-ULP bit-identity across `leaf_membership: false` vs `true`,
    // exact `0.0` pure-leaf `node_impurities()` on non-`f32`-exact `f64` targets, and `< 1e-12`
    // Forest Kernel Identity while keeping the AVX2 F32 histogram split loop untouched.
    if !is_honest && ctx.spec.grad_hess_precision == GradHessPrecision::F32 && num_classes <= 2 {
        let nb_nodes = ws.build_nodes.len();
        for u in (0..nb_nodes).rev() {
            let bn = ws.build_nodes[u];
            if bn.is_leaf {
                let mut sg = 0.0_f64;
                let mut sw = 0.0_f64;
                let active = &ws.indices.active()[bn.range_start..bn.range_start + bn.range_len];
                match ctx.task {
                    ForestTask::Regression => {
                        for &rid in active {
                            let r = rid as usize;
                            let w = ctx.sample_weight_f64.map_or(1.0_f64, |ws| ws[r]);
                            sg += w * (ctx.targets_f64[r] - ctx.y_bar_0);
                            sw += w;
                        }
                    }
                    ForestTask::BinaryClassification(_) => {
                        for &rid in active {
                            let r = rid as usize;
                            let w = ctx.sample_weight_f64.map_or(1.0_f64, |ws| ws[r]);
                            sg += w * ctx.targets_f64[r];
                            sw += w;
                        }
                    }
                    ForestTask::MulticlassClassification { .. } => {}
                }
                ws.build_nodes[u].sum_grad = sg;
                ws.build_nodes[u].sum_hess = sw;
            } else {
                let lc = bn.left_child as usize;
                let rc = bn.right_child as usize;
                ws.build_nodes[u].sum_grad =
                    ws.build_nodes[lc].sum_grad + ws.build_nodes[rc].sum_grad;
                ws.build_nodes[u].sum_hess =
                    ws.build_nodes[lc].sum_hess + ws.build_nodes[rc].sum_hess;
            }
        }
    }

    ws.bfs_queue.clear();
    ws.bfs_queue.push(BfsEntry {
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
                ws.compiled_buf
                    .leaf_ranges
                    .push((bn.range_start, bn.range_len));
            }

            let (leaf_val_scaled, quant_unscaled) = match ctx.task {
                ForestTask::Regression => {
                    let delta = if bn.sum_hess > 0.0 {
                        bn.sum_grad / bn.sum_hess
                    } else {
                        0.0
                    };
                    let unscaled = canonicalize_f64(ctx.y_bar_0 + delta);
                    // Store centered `delta` in `QuantNode` so OOB averages `O(1)` residuals
                    // before adding `y_bar_0` (`+1e13` invariance).
                    (canonicalize_f64(unscaled / n_trees_f), delta)
                }
                ForestTask::BinaryClassification(_) => {
                    let unscaled = if bn.sum_hess > 0.0 {
                        canonicalize_f64((bn.sum_grad / bn.sum_hess).clamp(0.0, 1.0))
                    } else {
                        0.5
                    };
                    (canonicalize_f64(unscaled / n_trees_f), unscaled)
                }
                ForestTask::MulticlassClassification { .. } => {
                    let off = entry.build_id * num_classes;
                    let cw = &ws.mc_node_cw_arena[off..off + num_classes];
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
                        ws.compiled_buf.leaf_probs_scaled.push(scaled);
                        ws.compiled_buf.node_base_probs_scaled.push(scaled);
                        if ctx.spec.oob_score {
                            ws.compiled_buf.leaf_probs_unscaled.push(p_c);
                        }
                    }
                    let c0 = ws.compiled_buf.leaf_probs_scaled
                        [ws.compiled_buf.leaf_probs_scaled.len() - num_classes];
                    (c0, c0 * n_trees_f)
                }
            };

            let node_imp = match ctx.task {
                ForestTask::Regression => 0.0,
                ForestTask::BinaryClassification(criterion) => {
                    binary_node_impurity(criterion, bn.sum_grad, bn.sum_hess)
                }
                ForestTask::MulticlassClassification { criterion, .. } => {
                    let off = entry.build_id * num_classes;
                    multiclass_node_impurity(
                        criterion,
                        &ws.mc_node_cw_arena[off..off + num_classes],
                        bn.sum_hess,
                    )
                }
            };
            ws.compiled_buf.node_impurities.push(node_imp);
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
                    for &rid in &ws.indices.active()[bn.range_start..bn.range_start + bn.range_len]
                    {
                        let r = rid as usize;
                        let w = ctx.sample_weight_f64.map_or(1.0_f64, |ws| ws[r]);
                        if w > 0.0 {
                            let d = (ctx.targets_f64[r] - ctx.y_bar_0) - delta;
                            sse += w * d * d;
                        }
                    }
                    ws.bfs_sse[idx_u] = sse;
                }
            }

            ws.compiled_buf
                .nodes
                .push(TreeNode::leaf(leaf_val_scaled, leaf_id, depth_u8));
            ws.compiled_buf.stats.push(TreeNodeStat {
                sum_hess: bn.sum_hess,
                base_value: leaf_val_scaled,
                split_gain: 0.0,
                sample_count: bn.sample_count,
                parent: entry.parent_bfs,
            });
            if ctx.spec.oob_score {
                ws.compiled_buf.quant_nodes.push(QuantNode {
                    is_leaf: true,
                    is_categorical: false,
                    default_left: false,
                    has_missing_bin: false,
                    missing_bin: 0,
                    threshold_or_cat_words: 0,
                    feature: 0,
                    cat_bitset_offset: 0,
                    left_child: LEAF_NODE_INDEX,
                    right_child_or_leaf_id: leaf_id,
                    unscaled_value: quant_unscaled,
                });
            }
        } else {
            let lc_bfs = ws.bfs_queue.len() as u32;
            ws.bfs_queue.push(BfsEntry {
                build_id: bn.left_child as usize,
                parent_bfs: bfs_idx,
                depth: entry.depth + 1,
            });
            let rc_bfs = ws.bfs_queue.len() as u32;
            ws.bfs_queue.push(BfsEntry {
                build_id: bn.right_child as usize,
                parent_bfs: bfs_idx,
                depth: entry.depth + 1,
            });

            // Accumulate tree MDI feature importance (retains I_1 `bn.gain` on surviving splits).
            ws.compiled_buf.tree_mdi[bn.feature as usize] += bn.gain;

            // Compute internal node `base_value` (for TreeNodeStat / TreeSHAP compatibility).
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
                    let cw = &ws.mc_node_cw_arena[off..off + num_classes];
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
                        ws.compiled_buf
                            .node_base_probs_scaled
                            .push(canonicalize_f64(p_c / n_trees_f));
                    }
                    ws.compiled_buf.node_base_probs_scaled
                        [ws.compiled_buf.node_base_probs_scaled.len() - num_classes]
                }
            };

            let node_imp = match ctx.task {
                ForestTask::Regression => 0.0,
                ForestTask::BinaryClassification(criterion) => {
                    binary_node_impurity(criterion, bn.sum_grad, bn.sum_hess)
                }
                ForestTask::MulticlassClassification { criterion, .. } => {
                    let off = entry.build_id * num_classes;
                    multiclass_node_impurity(
                        criterion,
                        &ws.mc_node_cw_arena[off..off + num_classes],
                        bn.sum_hess,
                    )
                }
            };
            ws.compiled_buf.node_impurities.push(node_imp);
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

            let feat_idx = bn.feature as usize;
            let mapper = &ctx.mappers[feat_idx];

            if bn.is_categorical {
                let BinMapperKind::Categorical(cat_mapper) = mapper.kind() else {
                    return Err(ArborError::InvalidData {
                        context: "compile_build_nodes_to_bfs",
                        reason: format!("categorical split on non-categorical feature {feat_idx}"),
                    });
                };
                let q_start = bn.cat_bitset_offset as usize;
                let q_words = usize::from(bn.cat_bitset_words);
                let quant_slice = &ws.build_quant_cat_bitsets[q_start..q_start + q_words];
                let (raw_offset, raw_words) = encode_raw_categorical_bitset(
                    cat_mapper.bin_to_category(),
                    quant_slice,
                    bn.default_left,
                    &mut ws.compiled_buf.raw_cat_bitsets,
                )?;
                ws.compiled_buf.nodes.push(TreeNode::categorical_split(
                    bn.feature,
                    raw_offset,
                    raw_words,
                    lc_bfs,
                    rc_bfs,
                    bn.default_left,
                    depth_u8,
                ));
                if ctx.spec.oob_score {
                    let q_out_off = ws.compiled_buf.quant_cat_bitsets.len() as u32;
                    ws.compiled_buf
                        .quant_cat_bitsets
                        .extend_from_slice(quant_slice);
                    ws.compiled_buf.quant_nodes.push(QuantNode {
                        is_leaf: false,
                        is_categorical: true,
                        default_left: bn.default_left,
                        has_missing_bin: bn.has_missing_bin,
                        missing_bin: bn.missing_bin,
                        threshold_or_cat_words: bn.cat_bitset_words,
                        feature: bn.feature,
                        cat_bitset_offset: q_out_off,
                        left_child: lc_bfs,
                        right_child_or_leaf_id: rc_bfs,
                        unscaled_value: 0.0,
                    });
                }
            } else {
                let Some(ubs) = mapper.numerical_upper_bounds() else {
                    return Err(ArborError::InvalidData {
                        context: "compile_build_nodes_to_bfs",
                        reason: format!("numerical split on non-numerical feature {feat_idx}"),
                    });
                };
                let th_idx = usize::from(bn.threshold_bin);
                let Some(&threshold) = ubs.get(th_idx) else {
                    return Err(ArborError::InvalidData {
                        context: "compile_build_nodes_to_bfs",
                        reason: format!(
                            "threshold_bin {th_idx} out of bounds for upper_bounds.len()={}",
                            ubs.len()
                        ),
                    });
                };
                ws.compiled_buf.nodes.push(TreeNode::numerical_split(
                    bn.feature,
                    threshold,
                    lc_bfs,
                    rc_bfs,
                    bn.default_left,
                    depth_u8,
                ));
                if ctx.spec.oob_score {
                    ws.compiled_buf.quant_nodes.push(QuantNode {
                        is_leaf: false,
                        is_categorical: false,
                        default_left: bn.default_left,
                        has_missing_bin: bn.has_missing_bin,
                        missing_bin: bn.missing_bin,
                        threshold_or_cat_words: bn.threshold_bin,
                        feature: bn.feature,
                        cat_bitset_offset: 0,
                        left_child: lc_bfs,
                        right_child_or_leaf_id: rc_bfs,
                        unscaled_value: 0.0,
                    });
                }
            }

            ws.compiled_buf.stats.push(TreeNodeStat {
                sum_hess: bn.sum_hess,
                base_value: base_val_scaled,
                split_gain: bn.gain,
                sample_count: bn.sample_count,
                parent: entry.parent_bfs,
            });
        }
    }

    // Route honest estimation draws to surviving BFS leaves for leaf membership & leaf SSE.
    if is_honest && (is_reg || ctx.spec.leaf_membership) {
        let n_est = ws.actual_est_len;
        if honest_zero_weight_root {
            ws.est_leaf_ids[..n_est].fill(0);
        } else {
            for j in 0..n_est {
                let rid = ws.est_indices[j] as usize;
                let u = route_row_down_build_nodes(
                    ctx.dataset,
                    &ws.build_nodes,
                    &ws.build_quant_cat_bitsets,
                    rid,
                )?;
                ws.est_leaf_ids[j] = ws.build_to_bfs_leaf[u];
                if is_reg {
                    let w = ctx.sample_weight_f64.map_or(1.0_f64, |ws| ws[rid]);
                    if w > 0.0 {
                        let bfs_idx = ws.build_to_bfs_node[u] as usize;
                        let d = (ctx.targets_f64[rid] - ctx.y_bar_0) - ws.bfs_delta[bfs_idx];
                        ws.bfs_sse[bfs_idx] += w * d * d;
                    }
                }
            }
        }
    }

    // Subtraction-free Huygens parallel-axis bottom-up merge for Regression `node_impurities()`.
    if is_reg {
        let n_nodes = ws.compiled_buf.nodes.len();
        for idx in (0..n_nodes).rev() {
            let node = &ws.compiled_buf.nodes[idx];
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
            ws.compiled_buf.node_impurities[idx] = if ws.bfs_w[idx] > 0.0 {
                canonicalize_f64((ws.bfs_sse[idx] / ws.bfs_w[idx]).max(0.0))
            } else {
                0.0
            };
        }
    }

    ws.compiled_buf.num_leaves = leaf_id_counter;
    Ok(())
}

/// Shift-invariant weighted OOB $R^2$ score over rows with `has_oob_row[r] != 0`.
///
/// Takes centered OOB prediction deltas `oob_deltas[r] = oob_pred[r] - y_bar_0` so large target
/// offsets (e.g. `+1e13`) do not quantize `oob_pred[r]` prior to residual subtraction.
/// Returns `f64::NAN` when zero rows have OOB predictions or total OOB weight is `<= 0.0`.
pub(crate) fn compute_oob_regression_r2(
    targets_f64: &[f64],
    y_bar_0: f64,
    oob_deltas: &[f64],
    has_oob_row: &[u8],
    sample_weight_f64: Option<&[f64]>,
) -> f64 {
    let n_rows = targets_f64.len();
    let mut w_sum = 0.0_f64;
    let mut wd_sum = 0.0_f64;
    for r in 0..n_rows {
        if has_oob_row[r] != 0 {
            let w = sample_weight_f64.map_or(1.0_f64, |ws| ws[r]);
            if w > 0.0 {
                w_sum += w;
                wd_sum += w * (targets_f64[r] - y_bar_0);
            }
        }
    }
    if !w_sum.is_finite() || w_sum <= 0.0 {
        return f64::NAN;
    }

    let delta_bar = wd_sum / w_sum;
    let mut ss_res = 0.0_f64;
    let mut ss_tot = 0.0_f64;
    for r in 0..n_rows {
        if has_oob_row[r] != 0 {
            let w = sample_weight_f64.map_or(1.0_f64, |ws| ws[r]);
            if w > 0.0 {
                let d_y = targets_f64[r] - y_bar_0;
                let dr = d_y - oob_deltas[r];
                let dt = d_y - delta_bar;
                ss_res += w * dr * dr;
                ss_tot += w * dt * dt;
            }
        }
    }
    if ss_tot == 0.0 {
        0.0
    } else {
        1.0 - ss_res / ss_tot
    }
}

/// Row-parallel `0`-ULP `1T == NT` Out-of-Bag evaluator (`M7-Trap-FOR-05`).
#[allow(clippy::too_many_arguments)]
fn compute_oob_parallel(
    dataset: &QuantizedDataset,
    quant_trees: &[QuantTree],
    in_bag_bits: &[u64],
    words_per_tree: usize,
    task: ForestTask,
    y_bar_0: f64,
    targets_f64: &[f64],
    labels: Option<&[u16]>,
    sample_weight_f64: Option<&[f64]>,
    pool: &ThreadPool,
) -> Result<(f64, Vec<f64>)> {
    let n_rows = dataset.n_rows();
    let out_cols = match task {
        ForestTask::Regression => 1,
        ForestTask::BinaryClassification(_) => 2,
        ForestTask::MulticlassClassification { num_classes, .. } => num_classes,
    };

    let mut oob_out = vec![f64::NAN; n_rows * out_cols];
    let mut has_oob_row = vec![0u8; n_rows];

    // Partition `oob_out` and `has_oob_row` into 64-row word-aligned dynamic tasks across `pool`
    // (`0` unsafe, tree-major inner loop in strict ascending `t = 0..n_trees` for `0`-ULP parity).
    let active_threads = pool.num_threads().min(words_per_tree.max(1));
    let err_slot: Mutex<Option<ArborError>> = Mutex::new(None);

    if active_threads <= 1 {
        eval_oob_word_block(
            0,
            words_per_tree,
            n_rows,
            dataset,
            quant_trees,
            in_bag_bits,
            words_per_tree,
            task,
            out_cols,
            &mut oob_out,
            &mut has_oob_row,
        )?;
    } else {
        let target_tasks = active_threads.saturating_mul(4);
        let words_per_task = (words_per_tree / target_tasks).clamp(1, 8);
        let n_tasks = words_per_tree.div_ceil(words_per_task);
        type OobTaskSlot<'s> = Mutex<Option<(usize, usize, &'s mut [f64], &'s mut [u8])>>;
        let mut tasks: Vec<OobTaskSlot<'_>> = Vec::with_capacity(n_tasks);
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

        let next_task = core::sync::atomic::AtomicUsize::new(0);
        pool.broadcast_up_to(active_threads.min(n_tasks), |_tid, _| {
            loop {
                let idx = next_task.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
                if idx >= tasks.len() {
                    break;
                }
                let taken = tasks[idx]
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .take();
                if let Some((w0, w1, my_out, my_flags)) = taken
                    && let Err(e) = eval_oob_word_block(
                        w0,
                        w1,
                        n_rows,
                        dataset,
                        quant_trees,
                        in_bag_bits,
                        words_per_tree,
                        task,
                        out_cols,
                        my_out,
                        my_flags,
                    )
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
    }

    if let Some(err) = err_slot
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .take()
    {
        return Err(err);
    }

    let oob_row_count: usize = has_oob_row.iter().map(|&f| usize::from(f)).sum();
    if oob_row_count == 0 {
        // #18.2: zero OOB rows returns `NaN` score and all-`NaN` OOB predictions without error.
        return Ok((f64::NAN, oob_out));
    }

    // Strict ascending sequential row reduction guarantees `0`-ULP `1T == NT` OOB score.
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
                    let pred = argmax_class(probs);
                    if pred == u32::from(lbls[r]) {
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
fn eval_oob_word_block(
    word_start: usize,
    word_end: usize,
    n_rows: usize,
    dataset: &QuantizedDataset,
    quant_trees: &[QuantTree],
    in_bag_bits: &[u64],
    words_per_tree: usize,
    task: ForestTask,
    out_cols: usize,
    out_slice: &mut [f64],
    has_oob_slice: &mut [u8],
) -> Result<()> {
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
                for (t, qt) in quant_trees.iter().enumerate() {
                    let mut oob_bits = (!in_bag_bits[t * words_per_tree + word_idx]) & valid_mask;
                    while oob_bits != 0 {
                        let tz = oob_bits.trailing_zeros() as usize;
                        oob_bits &= oob_bits - 1;
                        let leaf = qt.eval_leaf(dataset, r0 + tz)?;
                        sums[tz] += leaf.unscaled_value;
                        cnts[tz] += 1;
                    }
                }
                for tz in 0..len {
                    let cnt = cnts[tz];
                    let pos = local_base + tz;
                    if cnt > 0 {
                        out_slice[pos] = if cnt == 1 {
                            sums[tz]
                        } else {
                            sums[tz] / f64::from(cnt)
                        };
                        has_oob_slice[pos] = 1;
                    } else {
                        out_slice[pos] = f64::NAN;
                        has_oob_slice[pos] = 0;
                    }
                }
            }
            ForestTask::BinaryClassification(_) => {
                let mut sums = [0.0_f64; 64];
                let mut cnts = [0u32; 64];
                for (t, qt) in quant_trees.iter().enumerate() {
                    let mut oob_bits = (!in_bag_bits[t * words_per_tree + word_idx]) & valid_mask;
                    while oob_bits != 0 {
                        let tz = oob_bits.trailing_zeros() as usize;
                        oob_bits &= oob_bits - 1;
                        let leaf = qt.eval_leaf(dataset, r0 + tz)?;
                        sums[tz] += leaf.unscaled_value;
                        cnts[tz] += 1;
                    }
                }
                for tz in 0..len {
                    let cnt = cnts[tz];
                    let pos = local_base + tz;
                    let row_out = &mut out_slice[pos * 2..(pos + 1) * 2];
                    if cnt > 0 {
                        let p1 = if cnt == 1 {
                            sums[tz]
                        } else {
                            sums[tz] / f64::from(cnt)
                        };
                        row_out[0] = (1.0 - p1).max(0.0);
                        row_out[1] = p1;
                        has_oob_slice[pos] = 1;
                    } else {
                        row_out.fill(f64::NAN);
                        has_oob_slice[pos] = 0;
                    }
                }
            }
            ForestTask::MulticlassClassification { num_classes, .. } => {
                let block_out =
                    &mut out_slice[local_base * num_classes..(local_base + len) * num_classes];
                block_out.fill(0.0);
                let mut cnts = [0u32; 64];
                for (t, qt) in quant_trees.iter().enumerate() {
                    let mut oob_bits = (!in_bag_bits[t * words_per_tree + word_idx]) & valid_mask;
                    while oob_bits != 0 {
                        let tz = oob_bits.trailing_zeros() as usize;
                        oob_bits &= oob_bits - 1;
                        let leaf = qt.eval_leaf(dataset, r0 + tz)?;
                        let lid = leaf.right_child_or_leaf_id as usize;
                        let probs =
                            &qt.unscaled_leaf_probs[lid * num_classes..(lid + 1) * num_classes];
                        let row_out = &mut block_out[tz * num_classes..(tz + 1) * num_classes];
                        axpy(1.0, probs, row_out)?;
                        cnts[tz] += 1;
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
                        has_oob_slice[pos] = 1;
                    } else {
                        row_out.fill(f64::NAN);
                        has_oob_slice[pos] = 0;
                    }
                }
            }
        }
    }
    let _ = out_cols;
    Ok(())
}

/// Deterministic lowest-index argmax across a non-empty probability slice.
#[inline]
pub(crate) fn argmax_class(probs: &[f64]) -> u32 {
    let mut best_c = 0usize;
    let mut best_p = f64::NEG_INFINITY;
    for (c, &p) in probs.iter().enumerate() {
        if p > best_p {
            best_p = p;
            best_c = c;
        }
    }
    best_c as u32
}
