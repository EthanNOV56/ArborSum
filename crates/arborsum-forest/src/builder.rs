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
    FeatureColumnMeta, FeatureKind, FeatureSplit, FlatTree, GradHess, HistBin, HistogramPool,
    KernelBackend, LEAF_NODE_INDEX, LeafHistLayout, NodeRange, OrderedGradBuf, PerThreadScratch,
    PostTransform, QuantizedDataset, Result, SplitDecision, SplitKind, SubtractionStatus,
    ThreadPool, TreeEnsemble, TreeNode, TreeNodeStat, Xoshiro256PlusPlus,
    build_column_histogram_indexed, canonicalize_f64, gather_ordered_grads,
    subtract_histograms_in_place,
};

use crate::config::{ClassificationCriterion, MAX_FOREST_DEPTH, MaxFeatures, SubsampleSpec};
use crate::impurity::{
    ForestTask, MAX_RAW_CAT_BITSET_ID, MIN_SPLIT_GAIN_EPS, ScalarNodeStats, SplitCandidate,
    SplitEvalParams, SplitEvalScratch, SplitStrategy, bitset_contains,
    encode_raw_categorical_bitset, evaluate_multiclass_feature, evaluate_scalar_feature,
    prepare_classification_targets, prepare_regression_targets,
};

/// Magnitude cancellation ratio limit (`2^20`, retaining >= 32 valid `f64` mantissa bits).
const CANCELLATION_RATIO_LIMIT: f64 = 1_048_576.0;

/// Maximum stack-allocated parallel dispatch wave width (zero heap allocations).
const MAX_WAVE_SLOTS: usize = 64;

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
    pub strategy: SplitStrategy,
    pub determinism: DeterminismConfig,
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
fn check_scalar_bin_cancellation(parent: HistBin, sub: HistBin, diff: HistBin) -> bool {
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
    raw_cat_bitsets: Vec<u64>,
    quant_nodes: Vec<QuantNode>,
    quant_cat_bitsets: Vec<u64>,
    leaf_probs_scaled: Vec<f64>,
    leaf_probs_unscaled: Vec<f64>,
    node_base_probs_scaled: Vec<f64>,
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
        self.raw_cat_bitsets.clear();
        self.quant_nodes.clear();
        self.quant_cat_bitsets.clear();
        self.leaf_probs_scaled.clear();
        self.leaf_probs_unscaled.clear();
        self.node_base_probs_scaled.clear();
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
    use_subtraction: bool,
    y_bar_0: f64,
    base_gh: Option<Vec<GradHess>>,
    labels: Option<Vec<u16>>,
    sample_weight: Option<&'a [f32]>,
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
        y_bar_0: f64,
        base_gh: Option<Vec<GradHess>>,
        labels: Option<Vec<u16>>,
        sample_weight: Option<&'a [f32]>,
    ) -> Result<Self> {
        validate_dataset_and_mappers(dataset, mappers)?;
        let n_rows = dataset.n_rows();
        let n_features = dataset.n_features();

        let n_draw = match spec.max_samples {
            Some(ms) => ms.resolve(n_rows, false)?,
            None => n_rows,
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
        let sample_cap = (n_draw / (spec.min_samples_leaf as usize).max(1)).max(1);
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

        let slot_cap = compute_subtraction_slot_cap(spec.max_depth, n_draw);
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
            use_subtraction,
            y_bar_0,
            base_gh,
            labels,
            sample_weight,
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
fn compute_subtraction_slot_cap(max_depth: u32, n_draw: usize) -> usize {
    let log2_n = (n_draw.max(2).ilog2()) as usize;
    (max_depth as usize).min(log2_n) + 2
}

/// Pre-allocated per-worker tree-construction workspace guaranteeing zero heap allocations across
/// tree growth, partitioning, histogram construction, and BFS compilation.
struct ForestWorkerWorkspace {
    indices: DoubleIndexBuf,
    ordered_grads: Option<OrderedGradBuf>,
    partition: DataPartition,
    bag_counts: Vec<u32>,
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
}

impl ForestWorkerWorkspace {
    fn try_new(ctx: &ForestSharedContext<'_>, partition_threads: usize) -> Result<Self> {
        let n_rows = ctx.dataset.n_rows();
        let num_classes = ctx.num_classes();
        let is_mc = num_classes >= 3;
        let slot_cap = compute_subtraction_slot_cap(ctx.spec.max_depth, ctx.n_draw);

        let indices = DoubleIndexBuf::try_new(n_rows)?;
        let ordered_grads = if !is_mc {
            Some(OrderedGradBuf::try_new(n_rows)?)
        } else {
            None
        };
        let partition = DataPartition::try_new(n_rows, partition_threads)?;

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
        );

        let in_bag_words = if ctx.spec.oob_score {
            n_rows.div_ceil(64)
        } else {
            0
        };

        Ok(Self {
            indices,
            ordered_grads,
            partition,
            bag_counts: vec![0u32; n_rows],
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
    use_subtraction: bool,
    y_bar_0: f64,
    base_gh: Option<Vec<GradHess>>,
    labels: Option<Vec<u16>>,
    sample_weight: Option<Vec<f32>>,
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
            .field("use_subtraction", &self.use_subtraction)
            .field("num_threads", &self.workers.num_threads())
            .finish()
    }
}

impl ForestBuilderWorkspace {
    /// Pre-allocates a reusable zero-allocation forest training workspace for regression.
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
        let (y_bar_0, base_gh) =
            prepare_regression_targets(targets, sample_weight, dataset.n_rows())?;
        let spec = ForestTrainSpec {
            n_trees: n_trees.max(1),
            max_depth: max_depth.unwrap_or(MAX_FOREST_DEPTH),
            min_samples_split: min_samples_split.max(2),
            min_samples_leaf: min_samples_leaf.max(1),
            max_features,
            min_impurity_decrease: 0.0,
            bootstrap,
            max_samples: None,
            oob_score: false,
            strategy: match n_random_splits {
                Some(k) => SplitStrategy::ExtraRandom {
                    n_random_splits: k.max(1),
                },
                None => SplitStrategy::Best,
            },
            determinism: DeterminismConfig {
                seed,
                deterministic: true,
                ..DeterminismConfig::default()
            },
        };
        Self::try_new_internal(
            dataset,
            mappers,
            ForestTask::Regression,
            spec,
            y_bar_0,
            Some(base_gh),
            None,
            sample_weight,
            max_threads,
        )
    }

    /// Pre-allocates a reusable zero-allocation forest training workspace for classification
    /// (`K >= 2`).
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
        let (num_classes, labels, binary_gh) =
            prepare_classification_targets(targets, sample_weight, dataset.n_rows())?;
        let task = if num_classes == 2 {
            ForestTask::BinaryClassification(criterion)
        } else {
            ForestTask::MulticlassClassification {
                criterion,
                num_classes,
            }
        };
        let spec = ForestTrainSpec {
            n_trees: n_trees.max(1),
            max_depth: max_depth.unwrap_or(MAX_FOREST_DEPTH),
            min_samples_split: min_samples_split.max(2),
            min_samples_leaf: min_samples_leaf.max(1),
            max_features,
            min_impurity_decrease: 0.0,
            bootstrap,
            max_samples: None,
            oob_score: false,
            strategy: match n_random_splits {
                Some(k) => SplitStrategy::ExtraRandom {
                    n_random_splits: k.max(1),
                },
                None => SplitStrategy::Best,
            },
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
            binary_gh,
            Some(labels),
            sample_weight,
            max_threads,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn try_new_internal(
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        task: ForestTask,
        spec: ForestTrainSpec,
        y_bar_0: f64,
        base_gh: Option<Vec<GradHess>>,
        labels: Option<Vec<u16>>,
        sample_weight: Option<&[f32]>,
        max_threads: usize,
    ) -> Result<Self> {
        let ctx = ForestSharedContext::try_new(
            dataset,
            mappers,
            task,
            spec,
            y_bar_0,
            base_gh,
            labels,
            sample_weight,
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

        let serial_pool = ThreadPool::new(1)?;
        Ok(Self {
            layout: ctx.layout,
            bundle_metas: ctx.bundle_metas,
            non_trivial_features: ctx.non_trivial_features,
            task: ctx.task,
            spec: ctx.spec,
            mtry: ctx.mtry,
            n_draw: ctx.n_draw,
            use_subtraction: ctx.use_subtraction,
            y_bar_0: ctx.y_bar_0,
            base_gh: ctx.base_gh,
            labels: ctx.labels,
            sample_weight: sample_weight.map(|w| w.to_vec()),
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
            use_subtraction: self.use_subtraction,
            y_bar_0: self.y_bar_0,
            base_gh: self.base_gh.as_deref(),
            labels: self.labels.as_deref(),
            sample_weight: self.sample_weight.as_deref(),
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
    use_subtraction: bool,
    y_bar_0: f64,
    base_gh: Option<&'a [GradHess]>,
    labels: Option<&'a [u16]>,
    sample_weight: Option<&'a [f32]>,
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
    leaf_probs_scaled: Vec<f64>,
    in_bag_bits: Vec<u64>,
}

/// Core shared training entry point for CART, Random Forest, and ExtraTrees (Regression &
/// Classification).
pub(crate) fn fit_forest_quantized(
    dataset: &QuantizedDataset,
    mappers: &BinMappers,
    targets: &[f32],
    sample_weight: Option<&[f32]>,
    task_kind: ForestTaskInit,
    spec: ForestTrainSpec,
    pool: &ThreadPool,
) -> Result<ForestFitOutput> {
    let n_rows = dataset.n_rows();
    let n_features = dataset.n_features();

    let (task, y_bar_0, base_gh, labels) = match task_kind {
        ForestTaskInit::Regression => {
            let (y_bar, gh) = prepare_regression_targets(targets, sample_weight, n_rows)?;
            (ForestTask::Regression, y_bar, Some(gh), None)
        }
        ForestTaskInit::Classification(criterion) => {
            let (num_classes, lbls, bin_gh) =
                prepare_classification_targets(targets, sample_weight, n_rows)?;
            let t = if num_classes == 2 {
                ForestTask::BinaryClassification(criterion)
            } else {
                ForestTask::MulticlassClassification {
                    criterion,
                    num_classes,
                }
            };
            (t, 0.0, bin_gh, Some(lbls))
        }
    };

    let owned_ctx = ForestSharedContext::try_new(
        dataset,
        mappers,
        task,
        spec,
        y_bar_0,
        base_gh,
        labels,
        sample_weight,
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
        use_subtraction: owned_ctx.use_subtraction,
        y_bar_0: owned_ctx.y_bar_0,
        base_gh: owned_ctx.base_gh.as_deref(),
        labels: owned_ctx.labels.as_deref(),
        sample_weight: owned_ctx.sample_weight,
        max_nodes: owned_ctx.max_nodes,
    };

    let n_trees = spec.n_trees as usize;
    let master_rng = Xoshiro256PlusPlus::from_seed(spec.determinism.seed);
    let num_classes = ctx.num_classes();

    let mut built_slots: Vec<Option<BuiltTreeSlot>> = if n_trees == 1 {
        // Standalone CART: use full `pool` for intra-tree column/partition parallelism!
        let mut ws = ForestWorkerWorkspace::try_new(&owned_ctx, pool.num_threads())?;
        build_tree_into_worker_buf(&ctx, 0, &master_rng, &mut ws, pool)?;
        let slot = materialize_slot(&ws, spec.oob_score)?;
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
                    .and_then(|()| materialize_slot(ws, spec.oob_score))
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

    // Assemble final ensemble, MDI feature importances, multiclass leaf probabilities, and OOB
    // artifacts in strict ascending `t = 0..n_trees` order (`0`-ULP `1T == NT`).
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
            targets,
            owned_ctx.labels.as_deref(),
            sample_weight,
            pool,
        )?;
        (Some(score), Some(preds))
    } else {
        (None, None)
    };

    Ok(ForestFitOutput {
        ensemble,
        feature_importances: mdi,
        oob_score,
        oob_predictions,
        num_classes,
        tree_leaf_probs,
        tree_leaf_prob_offsets,
    })
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum ForestTaskInit {
    Regression,
    Classification(ClassificationCriterion),
}

fn materialize_slot(ws: &ForestWorkerWorkspace, need_oob: bool) -> Result<BuiltTreeSlot> {
    let flat_trees = ws.compiled_buf.materialize_flat_trees()?;
    let quant_tree = if need_oob {
        Some(ws.compiled_buf.materialize_quant_tree())
    } else {
        None
    };
    Ok(BuiltTreeSlot {
        flat_trees,
        quant_tree,
        tree_mdi: ws.compiled_buf.tree_mdi.clone(),
        leaf_probs_scaled: ws.compiled_buf.leaf_probs_scaled.clone(),
        in_bag_bits: if need_oob {
            ws.in_bag_tmp.clone()
        } else {
            Vec::new()
        },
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
    let num_classes = ctx.num_classes();
    let is_mc = num_classes >= 3;
    let mut tree_rng = master_rng.fork_stream(tree_idx as u64);

    // 1. Sample bootstrap / subsample indices into `ws.indices.active_mut()[0..n_draw]` in
    //    monotone non-decreasing order (`M7-Trap-FOR-02`).
    if ctx.spec.oob_score {
        ws.in_bag_tmp.fill(0);
    }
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

    let root_range = NodeRange::new(0, n_draw);

    // 2. Reset transient per-tree build buffers (zero heap allocations).
    ws.build_nodes.clear();
    ws.build_quant_cat_bitsets.clear();
    ws.dfs_stack.clear();
    ws.compiled_buf.clear();
    let slot_cap = compute_subtraction_slot_cap(ctx.spec.max_depth, n_draw);
    ws.reset_free_slots(slot_cap);

    // 3. Compute exact root statistics (`W_root`, `S_root` or `cw_root[0..K]`).
    let (root_sum_grad, root_sum_hess) = if !is_mc {
        let Some(base_gh) = ctx.base_gh else {
            return Err(ArborError::InvalidData {
                context: "build_tree_into_worker_buf",
                reason: "missing base_gh for scalar task".to_string(),
            });
        };
        sum_scalar_range(base_gh, &ws.indices.active()[root_range.as_range()])
    } else {
        let Some(labels) = ctx.labels else {
            return Err(ArborError::InvalidData {
                context: "build_tree_into_worker_buf",
                reason: "missing labels for multiclass task".to_string(),
            });
        };
        let w_tot = sum_multiclass_range(
            labels,
            ctx.sample_weight,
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
        sample_count: n_draw as u32,
        ..BuildNode::default()
    });

    // If root cannot be split (zero weight, too few rows, pure class, or no non-trivial features),
    // compile stump directly.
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
        let gain_floor = if let (ForestTask::Regression, Some(gh)) = (ctx.task, ctx.base_gh) {
            let mean = root_sum_grad * inv_w_root;
            let mut dispersion = 0.0;
            for &row in &ws.indices.active()[root_range.as_range()] {
                let sample = gh[row as usize];
                let weight = f64::from(sample.hess);
                if weight > 0.0 {
                    // grad = weight * (target - global_mean). Center again on this draw
                    // before squaring, avoiding subtraction of two near-equal moments.
                    let residual = f64::from(sample.grad) - weight * mean;
                    dispersion += residual * residual / weight;
                }
            }
            64.0 * f64::EPSILON * (dispersion * inv_w_root)
        } else {
            MIN_SPLIT_GAIN_EPS
        };
        let eval_params = SplitEvalParams {
            min_samples_leaf: ctx.spec.min_samples_leaf,
            min_impurity_decrease: ctx.spec.min_impurity_decrease.max(gain_floor),
            inv_w_root,
            strategy: ctx.spec.strategy,
        };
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
                let Some(base_gh) = ctx.base_gh else {
                    return Err(ArborError::InvalidData {
                        context: "build_tree_into_worker_buf",
                        reason: "missing base_gh".to_string(),
                    });
                };
                let (lg, lw) =
                    sum_scalar_range(base_gh, &ws.indices.active()[left_range.as_range()]);
                let (rg, rw) =
                    sum_scalar_range(base_gh, &ws.indices.active()[right_range.as_range()]);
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
                    ctx.sample_weight,
                    &ws.indices.active()[left_range.as_range()],
                    &mut ws.mc_node_cw_arena[l_off..l_off + num_classes],
                    &mut ws.mc_node_cc_arena[l_off..l_off + num_classes],
                );
                let rw = sum_multiclass_range(
                    labels,
                    ctx.sample_weight,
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
                ..BuildNode::default()
            });
            ws.build_nodes.push(BuildNode {
                is_leaf: true,
                sum_grad: rg,
                sum_hess: rw,
                sample_count: right_range.len as u32,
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

    // 4. Compile DFS `build_nodes` into BFS topological order inside `ws.compiled_buf`
    //    (zero heap allocations!).
    compile_build_nodes_to_bfs(ctx, ws)?;
    Ok(())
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
    sample_weight: Option<&[f32]>,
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
                let w = f64::from(weights[r]);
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
        let ordered = gather_ordered_grads(og, base_gh, indices, pool)?;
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

        if pool.num_threads() <= 1 || groups.len() <= 1 || range.len < 256 {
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

        // Parallel zero-allocation dispatch across disjoint `ExecutionGroup` slice chunks.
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
            pool.for_each_dynamic(wave_len, 1, |_tid, wrange| {
                for w in wrange {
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
                        ctx.sample_weight,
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
                            ctx.sample_weight,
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
    ordered: &[GradHess],
    leaf_total: HistBin,
    slot_bins: &mut [HistBin],
    slot_counts: &mut [u32],
) -> Result<()> {
    match group {
        ExecutionGroup::Single { feature } => {
            let f = feature as usize;
            let (fbins, fcnts) = ctx.layout.slice_feature_mut(f, slot_bins, slot_counts)?;
            build_column_histogram_indexed(
                &ctx.dataset.columns()[f],
                &ctx.dataset.column_metas()[f],
                indices,
                ordered,
                Some(true),
                leaf_total,
                fbins,
                fcnts,
                KernelBackend::Auto,
            )
        }
        ExecutionGroup::Bundle { bundle_id } => {
            let b_id = bundle_id as usize;
            let bm = &ctx.bundle_metas[b_id];
            let end = bm.group_slot_start + bm.group_slot_len;
            ctx.dataset.bundles()[b_id].build_histograms_indexed(
                indices,
                ordered,
                Some(true),
                leaf_total,
                bm.group_slot_start,
                bm.eb_to_rel_slot_bin.as_slice(),
                None,
                false,
                &mut slot_bins[bm.group_slot_start..end],
                &mut slot_counts[bm.group_slot_start..end],
            )
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_scalar_execution_group_local(
    ctx: &ForestSharedContextRef<'_>,
    group: ExecutionGroup,
    g_start: usize,
    indices: &[u32],
    ordered: &[GradHess],
    leaf_total: HistBin,
    local_bins: &mut [HistBin],
    local_counts: &mut [u32],
) -> Result<()> {
    match group {
        ExecutionGroup::Single { feature } => {
            let f = feature as usize;
            let nb = usize::from(ctx.dataset.column_metas()[f].num_bins);
            build_column_histogram_indexed(
                &ctx.dataset.columns()[f],
                &ctx.dataset.column_metas()[f],
                indices,
                ordered,
                Some(true),
                leaf_total,
                &mut local_bins[..nb],
                &mut local_counts[..nb],
                KernelBackend::Auto,
            )
        }
        ExecutionGroup::Bundle { bundle_id } => {
            let b_id = bundle_id as usize;
            let bm = &ctx.bundle_metas[b_id];
            ctx.dataset.bundles()[b_id].build_histograms_indexed(
                indices,
                ordered,
                Some(true),
                leaf_total,
                g_start,
                bm.eb_to_rel_slot_bin.as_slice(),
                None,
                false,
                local_bins,
                local_counts,
            )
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
                    ctx.sample_weight,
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
                    ctx.sample_weight,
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
/// Regression & Binary ($K = 2$).
fn build_single_bundled_scalar_hist(
    bundle: &FeatureBundle,
    sub_idx: usize,
    indices: &[u32],
    ordered_grads: &[GradHess],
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
                    out_hist[b].accumulate(gh);
                    out_counts[b] += 1;
                    non_mfb_sum.accumulate(gh);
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
                    out_hist[b].accumulate(gh);
                    out_counts[b] += 1;
                    non_mfb_sum.accumulate(gh);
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
                        out_hist[b].accumulate(gh);
                        out_counts[b] += 1;
                        non_mfb_sum.accumulate(gh);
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
                        out_hist[b].accumulate(gh);
                        out_counts[b] += 1;
                        non_mfb_sum.accumulate(gh);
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
                    mfb_hist.accumulate(gh);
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
fn scan_sparse_sorted_scalar<GetBin, Visit>(
    sparse_rows: &[u32],
    indices: &[u32],
    ordered_grads: &[GradHess],
    get_bin: GetBin,
    mut visit: Visit,
) where
    GetBin: Fn(usize) -> u16,
    Visit: FnMut(u16, GradHess),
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
    sample_weight: Option<&[f32]>,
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
                let w = sample_weight.map_or(1.0_f64, |ws| f64::from(ws[r]));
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
                let w = sample_weight.map_or(1.0_f64, |ws| f64::from(ws[r]));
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
                let w = sample_weight.map_or(1.0_f64, |ws| f64::from(ws[r]));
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
                    let w = sample_weight.map_or(1.0_f64, |ws| f64::from(ws[r]));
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
                    let w = sample_weight.map_or(1.0_f64, |ws| f64::from(ws[r]));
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
    sample_weight: Option<&[f32]>,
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
                    let w = sample_weight.map_or(1.0_f64, |ws| f64::from(ws[r]));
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
                    let w = sample_weight.map_or(1.0_f64, |ws| f64::from(ws[r]));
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
                        let w = sample_weight.map_or(1.0_f64, |ws| f64::from(ws[r]));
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
                        let w = sample_weight.map_or(1.0_f64, |ws| f64::from(ws[r]));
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
    sample_weight: Option<&[f32]>,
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
                let w = sample_weight.map_or(1.0_f64, |ws| f64::from(ws[r]));
                out_w[off + c] += w;
                out_cc[off + c] += 1;
            }
        }
    }

    Ok(())
}

/// Compiles DFS `ws.build_nodes` into BFS topological order (`0 < lc < rc < n_nodes`) inside
/// `ws.compiled_buf` with zero heap allocations.
fn compile_build_nodes_to_bfs(
    ctx: &ForestSharedContextRef<'_>,
    ws: &mut ForestWorkerWorkspace,
) -> Result<()> {
    let n_trees_f = f64::from(ctx.spec.n_trees);
    let num_classes = ctx.num_classes();
    let is_mc = num_classes >= 3;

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

            let (leaf_val_scaled, leaf_val_unscaled) = match ctx.task {
                ForestTask::Regression => {
                    let unscaled = if bn.sum_hess > 0.0 {
                        canonicalize_f64(ctx.y_bar_0 + bn.sum_grad / bn.sum_hess)
                    } else {
                        ctx.y_bar_0
                    };
                    (canonicalize_f64(unscaled / n_trees_f), unscaled)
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
                    unscaled_value: leaf_val_unscaled,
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

            // Accumulate tree MDI feature importance.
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

    let _ = is_mc;
    ws.compiled_buf.num_leaves = leaf_id_counter;
    Ok(())
}

/// Row-parallel `0`-ULP `1T == NT` Out-of-Bag evaluator (`M7-Trap-FOR-05`).
#[allow(clippy::too_many_arguments)]
fn compute_oob_parallel(
    dataset: &QuantizedDataset,
    quant_trees: &[QuantTree],
    in_bag_bits: &[u64],
    words_per_tree: usize,
    task: ForestTask,
    targets: &[f32],
    labels: Option<&[u16]>,
    sample_weight: Option<&[f32]>,
    pool: &ThreadPool,
) -> Result<(f64, Vec<f64>)> {
    let n_rows = dataset.n_rows();
    let n_trees = quant_trees.len();
    let out_cols = match task {
        ForestTask::Regression => 1,
        ForestTask::BinaryClassification(_) => 2,
        ForestTask::MulticlassClassification { num_classes, .. } => num_classes,
    };

    let mut oob_out = vec![f64::NAN; n_rows * out_cols];
    let mut has_oob_row = vec![0u8; n_rows];

    // Partition `oob_out` and `has_oob_row` into disjoint row chunks across `pool` (`0` unsafe).
    let active_threads = pool.num_threads().min(n_rows.div_ceil(64).max(1));
    let err_slot: Mutex<Option<ArborError>> = Mutex::new(None);

    if active_threads <= 1 {
        eval_oob_row_chunk(
            0,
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
        type OobChunkSlot<'s> = Mutex<Option<(usize, usize, &'s mut [f64], &'s mut [u8])>>;
        let mut chunks: Vec<OobChunkSlot<'_>> = Vec::with_capacity(active_threads);
        let base = n_rows / active_threads;
        let rem = n_rows % active_threads;
        let mut rest_out = oob_out.as_mut_slice();
        let mut rest_flags = has_oob_row.as_mut_slice();
        let mut row_cursor = 0usize;
        for tid in 0..active_threads {
            let chunk_rows = base + usize::from(tid < rem);
            let (my_out, tail_out) = rest_out.split_at_mut(chunk_rows * out_cols);
            let (my_flags, tail_flags) = rest_flags.split_at_mut(chunk_rows);
            rest_out = tail_out;
            rest_flags = tail_flags;
            chunks.push(Mutex::new(Some((row_cursor, chunk_rows, my_out, my_flags))));
            row_cursor += chunk_rows;
        }

        pool.broadcast(|tid, _| {
            if let Some(cell) = chunks.get(tid) {
                let taken = cell
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .take();
                if let Some((r0, len, my_out, my_flags)) = taken
                    && let Err(e) = eval_oob_row_chunk(
                        r0,
                        len,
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
        return Err(ArborError::InvalidData {
            context: "oob_score",
            reason: format!(
                "no out-of-bag rows observed across {n_trees} trees; increase n_trees or reduce max_samples"
            ),
        });
    }

    // Strict ascending sequential row reduction guarantees `0`-ULP `1T == NT` OOB score.
    let score = match task {
        ForestTask::Regression => {
            let mut w_sum = 0.0_f64;
            let mut wy_sum = 0.0_f64;
            for r in 0..n_rows {
                if has_oob_row[r] != 0 {
                    let w = sample_weight.map_or(1.0_f64, |ws| f64::from(ws[r]));
                    w_sum += w;
                    wy_sum += w * f64::from(targets[r]);
                }
            }
            if w_sum <= 0.0 {
                0.0
            } else {
                let y_bar = wy_sum / w_sum;
                let mut ss_res = 0.0_f64;
                let mut ss_tot = 0.0_f64;
                for r in 0..n_rows {
                    if has_oob_row[r] != 0 {
                        let w = sample_weight.map_or(1.0_f64, |ws| f64::from(ws[r]));
                        let y = f64::from(targets[r]);
                        let dr = y - oob_out[r];
                        let dt = y - y_bar;
                        ss_res += w * dr * dr;
                        ss_tot += w * dt * dt;
                    }
                }
                if ss_tot == 0.0 {
                    0.0
                } else {
                    1.0 - ss_res / ss_tot
                }
            }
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
                    let w = sample_weight.map_or(1.0_f64, |ws| f64::from(ws[r]));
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
                0.0
            }
        }
    };

    Ok((score, oob_out))
}

#[allow(clippy::too_many_arguments)]
fn eval_oob_row_chunk(
    row_start: usize,
    chunk_rows: usize,
    dataset: &QuantizedDataset,
    quant_trees: &[QuantTree],
    in_bag_bits: &[u64],
    words_per_tree: usize,
    task: ForestTask,
    out_cols: usize,
    out_slice: &mut [f64],
    has_oob_slice: &mut [u8],
) -> Result<()> {
    let n_trees = quant_trees.len();
    for local_r in 0..chunk_rows {
        let r = row_start + local_r;
        let word_idx = r >> 6;
        let bit_mask = 1u64 << (r & 63);
        let row_out = &mut out_slice[local_r * out_cols..(local_r + 1) * out_cols];

        match task {
            ForestTask::Regression => {
                let mut sum = 0.0_f64;
                let mut cnt = 0usize;
                for (t, qt) in quant_trees.iter().enumerate() {
                    if (in_bag_bits[t * words_per_tree + word_idx] & bit_mask) == 0 {
                        let leaf = qt.eval_leaf(dataset, r)?;
                        sum += leaf.unscaled_value;
                        cnt += 1;
                    }
                }
                if cnt > 0 {
                    row_out[0] = if cnt == 1 { sum } else { sum / (cnt as f64) };
                    has_oob_slice[local_r] = 1;
                } else {
                    row_out[0] = f64::NAN;
                    has_oob_slice[local_r] = 0;
                }
            }
            ForestTask::BinaryClassification(_) => {
                let mut sum_p1 = 0.0_f64;
                let mut cnt = 0usize;
                for (t, qt) in quant_trees.iter().enumerate() {
                    if (in_bag_bits[t * words_per_tree + word_idx] & bit_mask) == 0 {
                        let leaf = qt.eval_leaf(dataset, r)?;
                        sum_p1 += leaf.unscaled_value;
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
                    has_oob_slice[local_r] = 1;
                } else {
                    row_out.fill(f64::NAN);
                    has_oob_slice[local_r] = 0;
                }
            }
            ForestTask::MulticlassClassification { num_classes, .. } => {
                row_out.fill(0.0);
                let mut cnt = 0usize;
                for t in 0..n_trees {
                    if (in_bag_bits[t * words_per_tree + word_idx] & bit_mask) == 0 {
                        let qt = &quant_trees[t];
                        let leaf = qt.eval_leaf(dataset, r)?;
                        let lid = leaf.right_child_or_leaf_id as usize;
                        let probs =
                            &qt.unscaled_leaf_probs[lid * num_classes..(lid + 1) * num_classes];
                        axpy(1.0, probs, row_out)?;
                        cnt += 1;
                    }
                }
                if cnt > 0 {
                    if cnt > 1 {
                        scal(1.0 / cnt as f64, row_out);
                    }
                    has_oob_slice[local_r] = 1;
                } else {
                    row_out.fill(f64::NAN);
                    has_oob_slice[local_r] = 0;
                }
            }
        }
    }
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
