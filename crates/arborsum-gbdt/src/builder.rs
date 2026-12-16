//! Zero-allocation unified leaf-wise and depth-wise histogram GBDT tree builder.
//!
//! This module is 100% safe Rust (`#![forbid(unsafe_code)]`) and guarantees:
//! - **Zero iteration-loop heap allocations** inside [`GbdtWorkspace::build_next_tree_into_buffer`].
//! - **Bit-for-bit `0`-ULP `1T == NT` AND `ForceColWise == ForceRowWise == Auto` identity**
//!   under `determinism.deterministic == true` via fixed `deterministic_row_block_size` sequential
//!   block accumulation `(((0 + H_0) + H_1) + ... + H_{M-1})`.
//! - **Exact `sub_depth < 8` + [`SubtractionStatus::NeedsRecompute`] fallback** preventing
//!   floating-point cancellation on deep trees and extreme sample weights (Trap T4).
//! - **Deterministic Knuth Algorithm S** row and feature subsampling via
//!   [`Xoshiro256PlusPlus::fork_stream`], plus zero-raw-matrix quantized OOB score updates.
//! - **BFS topological [`FlatTree`] compilation** preserving forward-only `idx < child` layout
//!   and complete cold [`TreeNodeStat`] metadata.

#![forbid(unsafe_code)]

use core::ops::Range;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;

use arborsum_core::arena::{AlignedVec, ArenaSpec, TrainingScratchArena};
use arborsum_core::binning::BinMappers;
use arborsum_core::config::{BoostingConfig, ParallelMode, TreeGrowthPolicy};
use arborsum_core::dataset::QuantizedDataset;
use arborsum_core::error::{ArborError, Result};
use arborsum_core::kernels::{
    KernelBackend, LeafHistLayout, SubtractionStatus, build_column_histogram_contiguous,
    build_column_histogram_indexed, gather_ordered_grads, merge_histograms,
    subtract_histograms_in_place,
};
use arborsum_core::parallel::{CacheLineAligned, ThreadPool};
use arborsum_core::partition::{DataPartition, FeatureSplit, NodeRange, SplitDecision, SplitKind};
use arborsum_core::rng::Xoshiro256PlusPlus;
use arborsum_core::tree::{FlatTree, LEAF_NODE_INDEX, TreeNode, TreeNodeStat};
use arborsum_core::types::{FeatureKind, GradHess, HistBin};

use crate::objective::{BuiltinObjective, Objective, TrainingTargets};
use crate::split::{
    CandidateSplit, canonicalize_zero, compute_leaf_weight, evaluate_numerical_feature_split,
};

/// Maximum concurrent stack-allocated worker slots per parallel epoch (`0` heap allocations).
const MAX_PARALLEL_SLOTS: usize = 64;

/// Default maximum chained histogram subtraction depth before forcing exact row recomputation.
const DEFAULT_MAX_HIST_SUB_DEPTH: u8 = 8;

/// Soft RAM budget (`256 MiB`) capping the number of pre-allocated leaf histogram pool slots.
const HIST_POOL_BUDGET_BYTES: usize = 256 * 1024 * 1024;

/// Minimum leaf rows before `ParallelMode::Auto` switches to row-block-parallel mode when
/// active features are fewer than worker threads.
const ROW_WISE_AUTO_MIN_ROWS: usize = 8_192;

/// Minimum active histogram bins before parallelizing whole-slot merge or subtraction across `pool`.
const PARALLEL_BIN_WORK_THRESHOLD: usize = 2_048;

/// Minimum rows before parallelizing leaf block-total reductions across `pool`.
const PARALLEL_TOTAL_MIN_ROWS: usize = 4_096;

/// Minimum OOB rows before parallelizing quantized OOB score updates across `pool`.
const PARALLEL_OOB_MIN_ROWS: usize = 1_024;

/// Minimum `node_features` count before parallelizing split evaluation across `pool`.
const PARALLEL_SPLIT_MIN_FEATURES: usize = 4;

/// Reusable pre-allocated output buffers receiving a compiled topological decision tree from
/// [`GbdtWorkspace::build_next_tree_into_buffer`] with zero heap allocations.
#[derive(Clone, Debug)]
pub struct CompiledTreeBuffer {
    /// Compiled BFS-ordered 32-byte [`TreeNode`] entries (`len == 2 * num_leaves - 1`).
    pub nodes: Vec<TreeNode>,
    /// Compiled cold per-node [`TreeNodeStat`] metadata aligned 1:1 with `nodes`.
    pub stats: Vec<TreeNodeStat>,
    /// Exact number of terminal leaves (`>= 1`).
    pub num_leaves: u32,
    /// Maximum topological depth from root `0` (`0` for a 1-leaf stump).
    pub max_depth: u32,
}

impl CompiledTreeBuffer {
    /// Pre-allocates node and stat buffers for trees with up to `max_leaves` leaves.
    pub fn with_max_leaves(max_leaves: usize) -> Self {
        let max_nodes = max_leaves.max(1).saturating_mul(2).saturating_sub(1);
        Self {
            nodes: Vec::with_capacity(max_nodes),
            stats: Vec::with_capacity(max_nodes),
            num_leaves: 0,
            max_depth: 0,
        }
    }

    /// Converts the currently buffered tree into a validated 64-byte aligned [`FlatTree`].
    pub fn to_flat_tree(&self, n_features: usize) -> Result<FlatTree> {
        FlatTree::try_new(
            n_features,
            &self.nodes,
            Some(self.stats.clone()),
            Vec::new(),
        )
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
    /// Thread-local winning split candidate during parallel split finding.
    best_split: Option<CandidateSplit>,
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
    hist_slot: Option<usize>,
    sub_depth: u8,
    range_sorted: bool,
    split_feature: u32,
    split_threshold_bin: u16,
    split_default_left: bool,
    split_gain: f64,
    left_child: u32,
    right_child: u32,
}

impl BuildNode {
    #[inline]
    const fn new_leaf(
        range: NodeRange,
        depth: u32,
        parent_build_id: u32,
        sum: HistBin,
        count: u32,
        unshrunk_weight: f64,
        range_sorted: bool,
    ) -> Self {
        Self {
            range,
            depth,
            parent_build_id,
            sum,
            count,
            unshrunk_weight,
            hist_slot: None,
            sub_depth: 0,
            range_sorted,
            split_feature: 0,
            split_threshold_bin: 0,
            split_default_left: false,
            split_gain: 0.0,
            left_child: LEAF_NODE_INDEX,
            right_child: LEAF_NODE_INDEX,
        }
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

/// Compact quantized-bin tree node enabling zero-raw-matrix OOB score updates when `subsample < 1.0`.
#[derive(Clone, Copy, Debug)]
struct QuantTreeNode {
    feature: u32,
    threshold_bin: u16,
    missing_bin: Option<u16>,
    default_left: bool,
    is_leaf: bool,
    left_child: u32,
    right_child: u32,
    shrunk_leaf_value: f64,
}

/// Stack-allocated disjoint mutable histogram chunk assignment for zero-unsafe parallel column builds.
type FeatureHistChunkSlot<'a> =
    CacheLineAligned<Mutex<Option<(Range<usize>, usize, &'a mut [HistBin], &'a mut [u32])>>>;

/// Stack-allocated disjoint mutable slice pair for parallel whole-slot merge/subtract.
type BinRangeChunkSlot<'a> =
    CacheLineAligned<Mutex<Option<(Range<usize>, &'a mut [HistBin], &'a mut [u32])>>>;

/// Stack-allocated disjoint mutable block-total slice assignment.
type BlockTotalSlot<'a> = CacheLineAligned<Mutex<Option<(usize, &'a mut [HistBin])>>>;

/// Stack-allocated disjoint mutable score chunk assignment for parallel OOB updates.
type OobScoreChunkSlot<'a> = CacheLineAligned<Mutex<Option<(Range<usize>, usize, &'a mut [f64])>>>;

/// Validates that `dataset` and `mappers` are compatible, numerical-only (M3), and structurally sound.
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

    for (feat, (meta, mapper)) in dataset
        .column_metas()
        .iter()
        .zip(mappers.iter())
        .enumerate()
    {
        if matches!(meta.kind, FeatureKind::Categorical { .. })
            || matches!(mapper.feature_kind(), FeatureKind::Categorical { .. })
        {
            return Err(ArborError::InvalidConfig {
                field: "feature_kinds",
                reason: format!(
                    "FeatureKind::Categorical at column {feat} is not yet supported in M3 (planned for M5)"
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
        let Some(ubs) = mapper.numerical_upper_bounds() else {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("feature {feat} is missing numerical upper_bounds"),
            });
        };
        let expected_non_missing = usize::from(meta.num_non_missing_bins());
        if ubs.len() != expected_non_missing {
            return Err(ArborError::ShapeMismatch {
                context: "NumericalBinMapper::upper_bounds",
                expected: expected_non_missing,
                actual: ubs.len(),
            });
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
    };
    policy_cap.min(sample_cap).max(1)
}

/// Pre-allocated zero-iteration-allocation GBDT training workspace.
///
/// Allocates all histogram slots, 128-byte padded per-thread scratch buffers, sample partitioner
/// state, gradients, scores, tree-build arenas, and subsampling buffers once prior to tree `0`.
/// Subsequent calls to [`Self::build_next_tree_into_buffer`] execute with **zero heap allocations**.
#[derive(Debug)]
pub struct GbdtWorkspace {
    config: BoostingConfig,
    objective: BuiltinObjective,
    n_rows: usize,
    n_features: usize,
    max_threads: usize,
    max_tree_leaves: usize,
    max_sub_depth: u8,
    layout: LeafHistLayout,
    arena: TrainingScratchArena<ThreadBuildScratch>,
    partitioner: DataPartition,
    slot_mgr: HistSlotManager,
    grads: AlignedVec<GradHess, 64>,
    scores: AlignedVec<f64, 64>,
    block_totals: Vec<HistBin>,
    build_nodes: Vec<BuildNode>,
    expand_queue: ExpandHeap,
    bfs_order: Vec<usize>,
    bfs_remap: Vec<u32>,
    quant_nodes: Vec<QuantTreeNode>,
    valid_features: Vec<usize>,
    tree_features: Vec<usize>,
    node_features: Vec<usize>,
    feature_split_counts: Vec<u64>,
    feature_gain_sums: Vec<f64>,
}

impl GbdtWorkspace {
    /// Pre-allocates a zero-iteration-allocation [`GbdtWorkspace`] validated against `config`,
    /// `dataset`, `mappers`, and `pool`.
    pub fn try_new(
        config: &BoostingConfig,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        pool: &ThreadPool,
    ) -> Result<Self> {
        config.validate()?;
        let objective = BuiltinObjective::from_spec(config.objective)?;
        validate_dataset_and_mappers(dataset, mappers)?;

        let n_rows = dataset.n_rows();
        let n_features = dataset.n_features();
        let max_threads = pool.num_threads();
        let layout = LeafHistLayout::from_metas(dataset.column_metas())?;
        let total_padded_bins = layout.total_padded_bins();

        let max_tree_leaves = compute_max_tree_leaves(config, n_rows);
        let max_nodes = max_tree_leaves.saturating_mul(2).saturating_sub(1).max(1);

        let bytes_per_slot = total_padded_bins
            .saturating_mul(core::mem::size_of::<HistBin>() + core::mem::size_of::<u32>())
            .max(1);
        let max_budget_slots = (HIST_POOL_BUDGET_BYTES / bytes_per_slot).max(64);
        let hist_slots = max_tree_leaves.clamp(3, max_budget_slots);

        let valid_features: Vec<usize> = dataset
            .column_metas()
            .iter()
            .enumerate()
            .filter_map(|(f, m)| (!m.is_trivial).then_some(f))
            .collect();

        let min_active_features = if valid_features.is_empty() {
            0
        } else if config.colsample_bytree < 1.0 {
            ((valid_features.len() as f64 * config.colsample_bytree).round() as usize)
                .clamp(1, valid_features.len())
        } else {
            valid_features.len()
        };

        let needs_row_wise_buf = match config.parallelism.mode {
            ParallelMode::ForceColWise => false,
            ParallelMode::ForceRowWise => true,
            ParallelMode::Auto => {
                max_threads > 1
                    && min_active_features > 0
                    && min_active_features < max_threads
                    && n_rows > ROW_WISE_AUTO_MIN_ROWS
            }
        };

        let max_feature_bins = dataset
            .column_metas()
            .iter()
            .map(|m| usize::from(m.num_bins))
            .max()
            .unwrap_or(1)
            .max(16);

        let spec = ArenaSpec {
            num_rows: n_rows,
            hist_slots,
            bins_per_slot: total_padded_bins,
            num_threads: max_threads,
        };

        let mut init_err: Option<ArborError> = None;
        let arena = TrainingScratchArena::try_new_with_scratch(spec, |_| {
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
            let col_block_hist = match AlignedVec::<HistBin, 64>::try_zeroed(max_feature_bins) {
                Ok(v) => v,
                Err(e) => {
                    if init_err.is_none() {
                        init_err = Some(e);
                    }
                    AlignedVec::new()
                }
            };
            let col_block_counts = match AlignedVec::<u32, 64>::try_zeroed(max_feature_bins) {
                Ok(v) => v,
                Err(e) => {
                    if init_err.is_none() {
                        init_err = Some(e);
                    }
                    AlignedVec::new()
                }
            };
            ThreadBuildScratch {
                local_hist,
                local_counts,
                col_block_hist,
                col_block_counts,
                chunk_total: HistBin::zero(),
                best_split: None,
            }
        })?;
        if let Some(err) = init_err {
            return Err(err);
        }

        let partitioner = DataPartition::try_new(n_rows, max_threads)?;
        let slot_mgr = HistSlotManager::new(hist_slots);
        let grads = AlignedVec::<GradHess, 64>::try_zeroed(n_rows)?;
        let scores = AlignedVec::<f64, 64>::try_zeroed(n_rows)?;
        let max_blocks = n_rows
            .div_ceil(config.determinism.deterministic_row_block_size)
            .max(max_threads)
            .max(1);

        Ok(Self {
            config: config.clone(),
            objective,
            n_rows,
            n_features,
            max_threads,
            max_tree_leaves,
            max_sub_depth: DEFAULT_MAX_HIST_SUB_DEPTH,
            layout,
            arena,
            partitioner,
            slot_mgr,
            grads,
            scores,
            block_totals: vec![HistBin::zero(); max_blocks],
            build_nodes: Vec::with_capacity(max_nodes),
            expand_queue: ExpandHeap::with_capacity(max_tree_leaves.saturating_add(1)),
            bfs_order: Vec::with_capacity(max_nodes),
            bfs_remap: vec![0; max_nodes],
            quant_nodes: Vec::with_capacity(max_nodes),
            valid_features,
            tree_features: Vec::with_capacity(n_features),
            node_features: Vec::with_capacity(n_features),
            feature_split_counts: vec![0; n_features],
            feature_gain_sums: vec![0.0; n_features],
        })
    }

    /// Overrides the maximum chained histogram subtraction depth (`0` forces exact recomputation
    /// on every child node for differential verification).
    #[cfg(test)]
    pub(crate) fn set_max_sub_depth(&mut self, max_sub_depth: u8) {
        self.max_sub_depth = max_sub_depth;
    }

    /// Allocates a [`CompiledTreeBuffer`] sized for this workspace's maximum possible tree size.
    pub fn allocate_tree_buffer(&self) -> CompiledTreeBuffer {
        CompiledTreeBuffer::with_max_leaves(self.max_tree_leaves)
    }

    /// Current raw margin scores across all `n_rows` training samples.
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

    /// Evaluates current training objective loss (weighted MSE or binary log-loss) with zero
    /// heap allocations.
    pub fn eval_training_loss(
        &self,
        targets: &TrainingTargets<'_>,
        pool: &ThreadPool,
    ) -> Result<f64> {
        self.objective.eval_loss(
            self.scores.as_slice(),
            targets,
            &self.config.determinism,
            pool,
        )
    }

    /// Canonical training metric identifier for this workspace's objective.
    #[inline]
    pub fn metric_name(&self) -> &'static str {
        self.objective.metric_name()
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
        self.feature_split_counts.fill(0);
        self.feature_gain_sums.fill(0.0);
        Ok(())
    }

    /// Validates `targets` and optional per-row `init_score`, initializes `self.scores`, resets
    /// feature importances, and returns the ensemble `base_score` (`0.0` if `init_score` is
    /// provided, else the objective's optimal constant margin).
    pub fn init_scores_from_targets(
        &mut self,
        targets: &TrainingTargets<'_>,
        init_score: Option<&[f64]>,
        pool: &ThreadPool,
    ) -> Result<f64> {
        self.objective.validate_targets(targets, self.n_rows)?;
        self.feature_split_counts.fill(0);
        self.feature_gain_sums.fill(0.0);

        if let Some(custom) = init_score {
            if custom.len() != self.n_rows {
                return Err(ArborError::ShapeMismatch {
                    context: "init_score",
                    expected: self.n_rows,
                    actual: custom.len(),
                });
            }
            for (idx, &v) in custom.iter().enumerate() {
                if !v.is_finite() {
                    return Err(ArborError::InvalidFloat {
                        context: "init_score",
                        index: idx,
                        value: v,
                    });
                }
            }
            self.scores.as_mut_slice().copy_from_slice(custom);
            Ok(0.0)
        } else {
            let base_score =
                self.objective
                    .init_scalar_score(targets, &self.config.determinism, pool)?;
            self.scores.as_mut_slice().fill(base_score);
            Ok(base_score)
        }
    }

    /// Builds boosting tree `(iter_idx, output_idx)` into the pre-allocated `out` buffer and
    /// updates `self.scores` in-place with **zero heap allocations**.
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
        const CTX: &str = "GbdtWorkspace::build_next_tree_into_buffer";
        if dataset.n_rows() != self.n_rows {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: self.n_rows,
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
        if output_idx != 0 {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("output_idx {output_idx} out of bounds for M3 scalar objective"),
            });
        }

        // O(n_features) zero-allocation schema verification guarding against mismatched
        // `dataset` / `mappers` instances passed after `GbdtWorkspace::try_new`.
        let layout_feats = self.layout.features();
        for (f, (meta, mapper)) in dataset
            .column_metas()
            .iter()
            .zip(mappers.iter())
            .enumerate()
        {
            if matches!(meta.kind, FeatureKind::Categorical { .. })
                || matches!(mapper.feature_kind(), FeatureKind::Categorical { .. })
            {
                return Err(ArborError::InvalidConfig {
                    field: "feature_kinds",
                    reason: format!(
                        "FeatureKind::Categorical at column {f} is not yet supported in M3 (planned for M5)"
                    ),
                });
            }
            let fm = layout_feats[f];
            if meta.num_bins != fm.num_bins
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

        // 1. Sample-level (grad, hess) computation (zero heap allocations).
        self.objective.compute_gradients(
            self.scores.as_slice(),
            targets,
            output_idx,
            self.grads.as_mut_slice(),
            pool,
        )?;

        // 2. Deterministic per-tree RNG stream hierarchy (Xoshiro256++ + Knuth Algorithm S).
        let base_rng = Xoshiro256PlusPlus::from_seed(self.config.determinism.seed);
        let stream_id = ((iter_idx as u64) << 16) | (output_idx as u64);
        let tree_rng = base_rng.fork_stream(stream_id);

        let (bag_rows, is_root_contiguous) = self.sample_rows_for_tree(&tree_rng);
        self.sample_features_for_tree(&tree_rng);

        // 3. Reset transient per-tree arenas (zero allocations).
        self.slot_mgr.reset();
        self.build_nodes.clear();
        self.expand_queue.clear();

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
            true,
        ));

        if can_grow_tree {
            let root_slot = self.slot_mgr.acquire(0, None, &mut self.build_nodes);
            let root_total = self.build_leaf_histogram(
                root_slot,
                root_range,
                is_root_contiguous,
                true,
                dataset,
                pool,
            )?;
            let root_weight =
                compute_leaf_weight(root_total, root_count, &self.config.regularization, None);
            self.build_nodes[0].sum = root_total;
            self.build_nodes[0].unshrunk_weight = root_weight;
            self.build_nodes[0].hist_slot = Some(root_slot);
            self.build_nodes[0].sub_depth = 0;

            if self.node_can_split(root_count, root_total.sum_hess) {
                if let Some(root_split) =
                    self.find_best_split(0, root_slot, dataset, &tree_rng, pool)?
                {
                    self.expand_queue.push(
                        QueueEntry {
                            build_node_id: 0,
                            depth: 0,
                            split: root_split,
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
            let root_weight =
                compute_leaf_weight(root_total, root_count, &self.config.regularization, None);
            self.build_nodes[0].sum = root_total;
            self.build_nodes[0].unshrunk_weight = root_weight;
        }

        // 5. Unified Leaf-Wise / Depth-Wise expansion loop.
        let mut cur_leaves = 1usize;
        while cur_leaves < max_leaves_limit {
            let Some(entry) = self.expand_queue.pop(is_depth_wise) else {
                break;
            };
            let parent_id = entry.build_node_id;
            let split = entry.split;
            let parent_range = self.build_nodes[parent_id].range;
            let parent_depth = self.build_nodes[parent_id].depth;
            let parent_unshrunk_weight = self.build_nodes[parent_id].unshrunk_weight;
            let parent_slot = self.build_nodes[parent_id].hist_slot;
            let parent_sub_depth = self.build_nodes[parent_id].sub_depth;
            let parent_sorted = self.build_nodes[parent_id].range_sorted;

            let feat_meta = dataset.column_meta(split.feature)?;
            let decision = SplitDecision {
                kind: SplitKind::Numerical {
                    threshold: split.threshold_bin,
                },
                missing_bin: feat_meta.missing_bin,
                default_left: split.default_left,
            };

            let (left_range, right_range) = self.partitioner.split_feature(
                &mut self.arena.indices,
                parent_range,
                dataset,
                FeatureSplit::new(split.feature, decision),
                &self.config.determinism,
                pool,
            )?;

            debug_assert_eq!(left_range.len, split.left_count as usize);
            debug_assert_eq!(right_range.len, split.right_count as usize);

            let child_depth = parent_depth + 1;
            let child_sorted =
                parent_sorted && (self.config.determinism.deterministic || pool.num_threads() == 1);

            let left_id = self.build_nodes.len();
            let right_id = left_id + 1;

            self.build_nodes[parent_id].split_feature = split.feature as u32;
            self.build_nodes[parent_id].split_threshold_bin = split.threshold_bin;
            self.build_nodes[parent_id].split_default_left = split.default_left;
            self.build_nodes[parent_id].split_gain = split.gain;
            self.build_nodes[parent_id].left_child = left_id as u32;
            self.build_nodes[parent_id].right_child = right_id as u32;

            self.build_nodes.push(BuildNode::new_leaf(
                left_range,
                child_depth,
                parent_id as u32,
                split.left_sum,
                split.left_count,
                split.left_weight,
                child_sorted,
            ));
            self.build_nodes.push(BuildNode::new_leaf(
                right_range,
                child_depth,
                parent_id as u32,
                split.right_sum,
                split.right_count,
                split.right_weight,
                child_sorted,
            ));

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
                let small_sorted = self.build_nodes[smaller_id].range_sorted;
                let small_total = self.build_leaf_histogram(
                    s_small,
                    small_range,
                    false,
                    small_sorted,
                    dataset,
                    pool,
                )?;
                let small_count = self.build_nodes[smaller_id].count;
                self.build_nodes[smaller_id].sum = small_total;
                self.build_nodes[smaller_id].unshrunk_weight = compute_leaf_weight(
                    small_total,
                    small_count,
                    &self.config.regularization,
                    Some(parent_unshrunk_weight),
                );
                self.build_nodes[smaller_id].hist_slot = Some(s_small);
                self.build_nodes[smaller_id].sub_depth = 0;

                // In-place guarded subtraction: `s_parent -= s_small`, transferring slot to `larger_id`.
                let sub_status = self.subtract_active_features_in_place(s_parent, s_small, pool)?;
                self.slot_mgr.transfer(s_parent, larger_id);
                self.build_nodes[larger_id].hist_slot = Some(s_parent);

                if sub_status == SubtractionStatus::NeedsRecompute {
                    let large_range = self.build_nodes[larger_id].range;
                    let large_sorted = self.build_nodes[larger_id].range_sorted;
                    let large_total = self.build_leaf_histogram(
                        s_parent,
                        large_range,
                        false,
                        large_sorted,
                        dataset,
                        pool,
                    )?;
                    let large_count = self.build_nodes[larger_id].count;
                    self.build_nodes[larger_id].sum = large_total;
                    self.build_nodes[larger_id].unshrunk_weight = compute_leaf_weight(
                        large_total,
                        large_count,
                        &self.config.regularization,
                        Some(parent_unshrunk_weight),
                    );
                    self.build_nodes[larger_id].sub_depth = 0;
                } else {
                    self.build_nodes[larger_id].sub_depth = parent_sub_depth + 1;
                }

                // Release `smaller_id`'s slot immediately if it cannot split further.
                if !smaller_can_split {
                    self.release_node_slot(smaller_id);
                }

                // Evaluate candidate splits in deterministic `(left_id, right_id)` order so
                // `colsample_bynode` streams and queue insertion are independent of child sizes.
                for (cid, can_split) in [(left_id, left_can_split), (right_id, right_can_split)] {
                    if can_split && let Some(c_slot) = self.build_nodes[cid].hist_slot {
                        if let Some(cand) =
                            self.find_best_split(cid, c_slot, dataset, &tree_rng, pool)?
                        {
                            self.expand_queue.push(
                                QueueEntry {
                                    build_node_id: cid,
                                    depth: child_depth,
                                    split: cand,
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
                    let c_sorted = self.build_nodes[cid].range_sorted;
                    let c_total =
                        self.build_leaf_histogram(c_slot, c_range, false, c_sorted, dataset, pool)?;
                    let c_count = self.build_nodes[cid].count;
                    self.build_nodes[cid].sum = c_total;
                    self.build_nodes[cid].unshrunk_weight = compute_leaf_weight(
                        c_total,
                        c_count,
                        &self.config.regularization,
                        Some(parent_unshrunk_weight),
                    );
                    self.build_nodes[cid].hist_slot = Some(c_slot);
                    self.build_nodes[cid].sub_depth = 0;

                    if let Some(cand) =
                        self.find_best_split(cid, c_slot, dataset, &tree_rng, pool)?
                    {
                        self.expand_queue.push(
                            QueueEntry {
                                build_node_id: cid,
                                depth: child_depth,
                                split: cand,
                            },
                            is_depth_wise,
                        );
                    } else {
                        self.release_node_slot(cid);
                    }
                }
            }
        }

        // 6. Compile BFS topological `TreeNode`s, `TreeNodeStat`s, and `quant_nodes`, and accumulate
        //    feature importances deterministically (zero allocations).
        self.compile_bfs_into_buffer(dataset, mappers, out)?;

        // 7. Update training raw scores: in-bag rows via final leaf ranges + OOB rows via `quant_nodes`.
        self.update_scores_after_tree(bag_rows, dataset, pool)?;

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
    fn compute_fixed_block_totals(
        block_totals: &mut [HistBin],
        leaf_grads: &[GradHess],
        block_size: usize,
        pool: &ThreadPool,
    ) -> (HistBin, usize) {
        let n = leaf_grads.len();
        let num_blocks = n.div_ceil(block_size);
        let totals = &mut block_totals[..num_blocks];

        let parts = if num_blocks <= 1 || n < PARALLEL_TOTAL_MIN_ROWS || pool.num_threads() <= 1 {
            1
        } else {
            pool.num_threads().min(num_blocks).min(MAX_PARALLEL_SLOTS)
        };

        if parts <= 1 {
            for (b, slot) in totals.iter_mut().enumerate() {
                let start = b * block_size;
                let end = (start + block_size).min(n);
                let mut acc = HistBin::zero();
                for &gh in &leaf_grads[start..end] {
                    acc.accumulate(gh);
                }
                *slot = acc;
            }
        } else {
            let slots: [BlockTotalSlot<'_>; MAX_PARALLEL_SLOTS] =
                [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_PARALLEL_SLOTS];
            let base = num_blocks / parts;
            let rem = num_blocks % parts;
            let mut rest: &mut [HistBin] = totals;
            let mut b_off = 0usize;
            for (tid, slot) in slots.iter().take(parts).enumerate() {
                let len = base + usize::from(tid < rem);
                let (head, tail) = rest.split_at_mut(len);
                *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some((b_off, head));
                b_off += len;
                rest = tail;
            }

            pool.broadcast(|tid, _| {
                if tid < parts
                    && let Some((b_start, dst)) =
                        slots[tid].lock().unwrap_or_else(|e| e.into_inner()).take()
                {
                    for (local_b, slot_val) in dst.iter_mut().enumerate() {
                        let b = b_start + local_b;
                        let start = b * block_size;
                        let end = (start + block_size).min(n);
                        let mut acc = HistBin::zero();
                        for &gh in &leaf_grads[start..end] {
                            acc.accumulate(gh);
                        }
                        *slot_val = acc;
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

    /// Computes exact root total when the tree cannot grow past a 1-leaf stump.
    fn compute_leaf_total_only(
        &mut self,
        range: NodeRange,
        is_contiguous: bool,
        pool: &ThreadPool,
    ) -> Result<HistBin> {
        if !is_contiguous {
            let _ = gather_ordered_grads(
                &mut self.arena.ordered_grads,
                self.grads.as_slice(),
                &self.arena.indices.active()[range.as_range()],
                pool,
            )?;
        }
        let leaf_grads = if is_contiguous {
            &self.grads.as_slice()[range.as_range()]
        } else {
            &self.arena.ordered_grads.as_slice()[..range.len]
        };
        let (total, _) = Self::compute_fixed_block_totals(
            &mut self.block_totals,
            leaf_grads,
            self.config.determinism.deterministic_row_block_size,
            pool,
        );
        Ok(total)
    }

    /// Zeroes active `tree_features` bins inside `slot` without touching unused features.
    fn zero_active_features_in_slot(
        layout: &LeafHistLayout,
        tree_features: &[usize],
        dst_bins: &mut [HistBin],
        dst_counts: &mut [u32],
    ) {
        let metas = layout.features();
        for &f in tree_features {
            let fm = metas[f];
            let start = fm.slot_offset;
            let end = start + usize::from(fm.num_bins);
            dst_bins[start..end].fill(HistBin::zero());
            dst_counts[start..end].fill(0);
        }
    }

    /// Builds a leaf's histograms across all active `tree_features` into `slot`, returning the
    /// leaf's exact `(sum_grad, sum_hess)` total.
    fn build_leaf_histogram(
        &mut self,
        slot: usize,
        range: NodeRange,
        is_contiguous: bool,
        range_sorted: bool,
        dataset: &QuantizedDataset,
        pool: &ThreadPool,
    ) -> Result<HistBin> {
        let leaf_rows = range.len;
        if !is_contiguous {
            let _ = gather_ordered_grads(
                &mut self.arena.ordered_grads,
                self.grads.as_slice(),
                &self.arena.indices.active()[range.as_range()],
                pool,
            )?;
        }

        let n_active = self.tree_features.len();
        let n_threads = pool.num_threads();
        let use_row_wise = match self.config.parallelism.mode {
            ParallelMode::ForceColWise => false,
            ParallelMode::ForceRowWise => true,
            ParallelMode::Auto => {
                n_threads > 1 && n_active < n_threads && leaf_rows > ROW_WISE_AUTO_MIN_ROWS
            }
        };

        if self.config.determinism.deterministic {
            self.build_leaf_histogram_deterministic(
                slot,
                range,
                is_contiguous,
                use_row_wise,
                dataset,
                pool,
            )
        } else {
            self.build_leaf_histogram_fast(
                slot,
                range,
                is_contiguous,
                range_sorted,
                use_row_wise,
                dataset,
                pool,
            )
        }
    }

    /// Deterministic leaf histogram builder guaranteeing 0-ULP bit-for-bit identity across
    /// `1..=N` threads AND across `ForceColWise`, `ForceRowWise`, and `Auto`.
    fn build_leaf_histogram_deterministic(
        &mut self,
        slot: usize,
        range: NodeRange,
        is_contiguous: bool,
        use_row_wise: bool,
        dataset: &QuantizedDataset,
        pool: &ThreadPool,
    ) -> Result<HistBin> {
        let leaf_rows = range.len;
        let b_row = self.config.determinism.deterministic_row_block_size;
        let leaf_grads = if is_contiguous {
            &self.grads.as_slice()[range.as_range()]
        } else {
            &self.arena.ordered_grads.as_slice()[..leaf_rows]
        };

        let (leaf_total, num_blocks) =
            Self::compute_fixed_block_totals(&mut self.block_totals, leaf_grads, b_row, pool);

        if self.tree_features.is_empty() {
            return Ok(leaf_total);
        }

        // Single-block leaves (`leaf_rows <= b_row`) build directly into `slot` in both ColWise
        // and RowWise with identical per-feature calls (`0`-ULP identical, zero merges!).
        if num_blocks == 1 {
            self.build_single_pass_col_wise(
                slot,
                range,
                is_contiguous,
                true,
                leaf_total,
                !use_row_wise,
                dataset,
                pool,
            )?;
            return Ok(leaf_total);
        }

        if !use_row_wise {
            self.build_det_multi_block_col_wise(
                slot,
                range,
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
                is_contiguous,
                num_blocks,
                b_row,
                dataset,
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
        is_contiguous: bool,
        range_sorted: bool,
        use_row_wise: bool,
        dataset: &QuantizedDataset,
        pool: &ThreadPool,
    ) -> Result<HistBin> {
        let leaf_rows = range.len;
        let n_threads = pool.num_threads();
        let block_size = self.config.determinism.deterministic_row_block_size;

        if !use_row_wise || n_threads <= 1 || leaf_rows <= block_size {
            let leaf_grads = if is_contiguous {
                &self.grads.as_slice()[range.as_range()]
            } else {
                &self.arena.ordered_grads.as_slice()[..leaf_rows]
            };
            let (leaf_total, _) = Self::compute_fixed_block_totals(
                &mut self.block_totals,
                leaf_grads,
                block_size,
                pool,
            );
            if !self.tree_features.is_empty() {
                self.build_single_pass_col_wise(
                    slot,
                    range,
                    is_contiguous,
                    range_sorted,
                    leaf_total,
                    !use_row_wise,
                    dataset,
                    pool,
                )?;
            }
            return Ok(leaf_total);
        }

        // Fast 1-wave row-parallel build across `parts` balanced chunks.
        let parts = n_threads
            .min(leaf_rows.div_ceil(block_size))
            .min(MAX_PARALLEL_SLOTS);

        let columns = dataset.columns();
        let col_metas = dataset.column_metas();
        let layout = &self.layout;
        let tree_features = &self.tree_features;
        let grads_all = self.grads.as_slice();
        let ordered_grads = &self.arena.ordered_grads.as_slice()[..leaf_rows];
        let leaf_indices = &self.arena.indices.active()[range.as_range()];
        let known_sorted = if range_sorted { Some(true) } else { None };

        let first_err_idx = AtomicUsize::new(usize::MAX);
        let first_err: Mutex<Option<ArborError>> = Mutex::new(None);
        let base_rows = leaf_rows / parts;
        let rem_rows = leaf_rows % parts;

        self.arena
            .thread_scratch
            .for_each_thread(pool, |tid, scratch| {
                if tid >= parts {
                    return;
                }
                let c_start = tid * base_rows + tid.min(rem_rows);
                let c_end = c_start + base_rows + usize::from(tid < rem_rows);
                let chunk_grads = if is_contiguous {
                    &grads_all[range.start + c_start..range.start + c_end]
                } else {
                    &ordered_grads[c_start..c_end]
                };
                let mut chunk_total = HistBin::zero();
                for &gh in chunk_grads {
                    chunk_total.accumulate(gh);
                }
                scratch.chunk_total = chunk_total;

                let layout_feats = layout.features();
                let local_bins = scratch.local_hist.as_mut_slice();
                let local_counts = scratch.local_counts.as_mut_slice();

                for &f in tree_features {
                    let fm = layout_feats[f];
                    let off = fm.slot_offset;
                    let nb = usize::from(fm.num_bins);
                    let res = if is_contiguous {
                        build_column_histogram_contiguous(
                            &columns[f],
                            &col_metas[f],
                            (range.start + c_start)..(range.start + c_end),
                            chunk_grads,
                            chunk_total,
                            &mut local_bins[off..off + nb],
                            &mut local_counts[off..off + nb],
                            KernelBackend::Auto,
                        )
                    } else {
                        build_column_histogram_indexed(
                            &columns[f],
                            &col_metas[f],
                            &leaf_indices[c_start..c_end],
                            chunk_grads,
                            known_sorted,
                            chunk_total,
                            &mut local_bins[off..off + nb],
                            &mut local_counts[off..off + nb],
                            KernelBackend::Auto,
                        )
                    };
                    if let Err(err) = res {
                        if tid < first_err_idx.fetch_min(tid, Ordering::Relaxed) {
                            *first_err.lock().unwrap_or_else(|e| e.into_inner()) = Some(err);
                        }
                        return;
                    }
                }
            })?;

        if first_err_idx.load(Ordering::Relaxed) != usize::MAX {
            return Err(take_parallel_error(first_err, "build_leaf_histogram_fast"));
        }

        let mut leaf_total = HistBin::zero();
        for scratch in self.arena.thread_scratch.iter().take(parts) {
            leaf_total.add_assign(scratch.chunk_total);
        }

        if !self.tree_features.is_empty() {
            let (dst_bins, dst_counts) = self.arena.histograms.get_slot_and_counts_mut(slot)?;
            Self::zero_active_features_in_slot(
                &self.layout,
                &self.tree_features,
                dst_bins,
                dst_counts,
            );
            let scratches = self.arena.thread_scratch.as_padded_slice();
            Self::merge_wave_into_slot(
                &self.layout,
                &self.tree_features,
                dst_bins,
                dst_counts,
                scratches,
                parts,
                pool,
            )?;
        }

        Ok(leaf_total)
    }

    /// Single-pass column histogram build directly into `slot` (optionally parallelized across
    /// `tree_features` via disjoint monotonic `slot_offset` stack slots).
    #[allow(clippy::too_many_arguments)]
    fn build_single_pass_col_wise(
        &mut self,
        slot: usize,
        range: NodeRange,
        is_contiguous: bool,
        range_sorted: bool,
        leaf_total: HistBin,
        allow_parallel: bool,
        dataset: &QuantizedDataset,
        pool: &ThreadPool,
    ) -> Result<()> {
        let leaf_rows = range.len;
        let n_active = self.tree_features.len();
        let parts = if !allow_parallel || n_active <= 1 || pool.num_threads() <= 1 {
            1
        } else {
            pool.num_threads().min(n_active).min(MAX_PARALLEL_SLOTS)
        };

        let columns = dataset.columns();
        let col_metas = dataset.column_metas();
        let layout_feats = self.layout.features();
        let tree_features = &self.tree_features;
        let leaf_grads = if is_contiguous {
            &self.grads.as_slice()[range.as_range()]
        } else {
            &self.arena.ordered_grads.as_slice()[..leaf_rows]
        };
        let leaf_indices = &self.arena.indices.active()[range.as_range()];
        let known_sorted = if range_sorted { Some(true) } else { None };
        let (dst_bins, dst_counts) = self.arena.histograms.get_slot_and_counts_mut(slot)?;

        if parts <= 1 {
            for &f in tree_features {
                let fm = layout_feats[f];
                let off = fm.slot_offset;
                let nb = usize::from(fm.num_bins);
                if is_contiguous {
                    build_column_histogram_contiguous(
                        &columns[f],
                        &col_metas[f],
                        range.as_range(),
                        leaf_grads,
                        leaf_total,
                        &mut dst_bins[off..off + nb],
                        &mut dst_counts[off..off + nb],
                        KernelBackend::Auto,
                    )?;
                } else {
                    build_column_histogram_indexed(
                        &columns[f],
                        &col_metas[f],
                        leaf_indices,
                        leaf_grads,
                        known_sorted,
                        leaf_total,
                        &mut dst_bins[off..off + nb],
                        &mut dst_counts[off..off + nb],
                        KernelBackend::Auto,
                    )?;
                }
            }
            return Ok(());
        }

        let slots: [FeatureHistChunkSlot<'_>; MAX_PARALLEL_SLOTS] =
            [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_PARALLEL_SLOTS];
        distribute_feature_hist_chunks(
            layout_feats,
            tree_features,
            dst_bins,
            dst_counts,
            parts,
            &slots,
        );

        let first_err_idx = AtomicUsize::new(usize::MAX);
        let first_err: Mutex<Option<ArborError>> = Mutex::new(None);

        pool.broadcast(|tid, _| {
            if tid >= parts {
                return;
            }
            let Some((f_range, base_off, bins_chunk, counts_chunk)) =
                slots[tid].lock().unwrap_or_else(|e| e.into_inner()).take()
            else {
                return;
            };
            for &f in &tree_features[f_range] {
                let fm = layout_feats[f];
                let rel_off = fm.slot_offset - base_off;
                let nb = usize::from(fm.num_bins);
                let res = if is_contiguous {
                    build_column_histogram_contiguous(
                        &columns[f],
                        &col_metas[f],
                        range.as_range(),
                        leaf_grads,
                        leaf_total,
                        &mut bins_chunk[rel_off..rel_off + nb],
                        &mut counts_chunk[rel_off..rel_off + nb],
                        KernelBackend::Auto,
                    )
                } else {
                    build_column_histogram_indexed(
                        &columns[f],
                        &col_metas[f],
                        leaf_indices,
                        leaf_grads,
                        known_sorted,
                        leaf_total,
                        &mut bins_chunk[rel_off..rel_off + nb],
                        &mut counts_chunk[rel_off..rel_off + nb],
                        KernelBackend::Auto,
                    )
                };
                if let Err(err) = res {
                    if f < first_err_idx.fetch_min(f, Ordering::Relaxed) {
                        *first_err.lock().unwrap_or_else(|e| e.into_inner()) = Some(err);
                    }
                    return;
                }
            }
        });

        if first_err_idx.load(Ordering::Relaxed) != usize::MAX {
            return Err(take_parallel_error(first_err, "build_single_pass_col_wise"));
        }
        Ok(())
    }

    /// Deterministic multi-block column-parallel build accumulating `(((0 + H_0) + H_1) + ...)`
    /// per feature for exact `0`-ULP bit identity with [`Self::build_det_multi_block_row_wise`].
    #[allow(clippy::too_many_arguments)]
    fn build_det_multi_block_col_wise(
        &mut self,
        slot: usize,
        range: NodeRange,
        is_contiguous: bool,
        num_blocks: usize,
        b_row: usize,
        dataset: &QuantizedDataset,
        pool: &ThreadPool,
    ) -> Result<()> {
        let leaf_rows = range.len;
        let n_active = self.tree_features.len();
        let parts = if n_active <= 1 || pool.num_threads() <= 1 {
            1
        } else {
            pool.num_threads().min(n_active).min(MAX_PARALLEL_SLOTS)
        };

        let columns = dataset.columns();
        let col_metas = dataset.column_metas();
        let layout_feats = self.layout.features();
        let tree_features = &self.tree_features;
        let block_totals = &self.block_totals[..num_blocks];
        let grads_all = self.grads.as_slice();
        let ordered_grads = &self.arena.ordered_grads.as_slice()[..leaf_rows];
        let leaf_indices = &self.arena.indices.active()[range.as_range()];
        let (dst_bins, dst_counts) = self.arena.histograms.get_slot_and_counts_mut(slot)?;

        if parts <= 1 {
            let scratch0 =
                self.arena
                    .thread_scratch
                    .get_mut(0)
                    .ok_or_else(|| ArborError::InvalidData {
                        context: "build_det_multi_block_col_wise",
                        reason: "missing thread 0 scratch slot".to_string(),
                    })?;
            let tmp_bins = scratch0.col_block_hist.as_mut_slice();
            let tmp_counts = scratch0.col_block_counts.as_mut_slice();

            for &f in tree_features {
                let fm = layout_feats[f];
                let off = fm.slot_offset;
                let nb = usize::from(fm.num_bins);
                let feat_bins = &mut dst_bins[off..off + nb];
                let feat_counts = &mut dst_counts[off..off + nb];
                feat_bins.fill(HistBin::zero());
                feat_counts.fill(0);

                for (b, &bt) in block_totals.iter().enumerate() {
                    let b_start = b * b_row;
                    let b_end = (b_start + b_row).min(leaf_rows);
                    if is_contiguous {
                        build_column_histogram_contiguous(
                            &columns[f],
                            &col_metas[f],
                            (range.start + b_start)..(range.start + b_end),
                            &grads_all[range.start + b_start..range.start + b_end],
                            bt,
                            &mut tmp_bins[..nb],
                            &mut tmp_counts[..nb],
                            KernelBackend::Auto,
                        )?;
                    } else {
                        build_column_histogram_indexed(
                            &columns[f],
                            &col_metas[f],
                            &leaf_indices[b_start..b_end],
                            &ordered_grads[b_start..b_end],
                            Some(true),
                            bt,
                            &mut tmp_bins[..nb],
                            &mut tmp_counts[..nb],
                            KernelBackend::Auto,
                        )?;
                    }
                    merge_histograms(
                        feat_bins,
                        feat_counts,
                        &tmp_bins[..nb],
                        &tmp_counts[..nb],
                        KernelBackend::Auto,
                    )?;
                }
            }
            return Ok(());
        }

        let slots: [FeatureHistChunkSlot<'_>; MAX_PARALLEL_SLOTS] =
            [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_PARALLEL_SLOTS];
        distribute_feature_hist_chunks(
            layout_feats,
            tree_features,
            dst_bins,
            dst_counts,
            parts,
            &slots,
        );

        let first_err_idx = AtomicUsize::new(usize::MAX);
        let first_err: Mutex<Option<ArborError>> = Mutex::new(None);

        self.arena
            .thread_scratch
            .for_each_thread(pool, |tid, scratch| {
                if tid >= parts {
                    return;
                }
                let Some((f_range, base_off, bins_chunk, counts_chunk)) =
                    slots[tid].lock().unwrap_or_else(|e| e.into_inner()).take()
                else {
                    return;
                };
                let tmp_bins = scratch.col_block_hist.as_mut_slice();
                let tmp_counts = scratch.col_block_counts.as_mut_slice();

                for &f in &tree_features[f_range] {
                    let fm = layout_feats[f];
                    let rel_off = fm.slot_offset - base_off;
                    let nb = usize::from(fm.num_bins);
                    let feat_bins = &mut bins_chunk[rel_off..rel_off + nb];
                    let feat_counts = &mut counts_chunk[rel_off..rel_off + nb];
                    feat_bins.fill(HistBin::zero());
                    feat_counts.fill(0);

                    for (b, &bt) in block_totals.iter().enumerate() {
                        let b_start = b * b_row;
                        let b_end = (b_start + b_row).min(leaf_rows);
                        let res = if is_contiguous {
                            build_column_histogram_contiguous(
                                &columns[f],
                                &col_metas[f],
                                (range.start + b_start)..(range.start + b_end),
                                &grads_all[range.start + b_start..range.start + b_end],
                                bt,
                                &mut tmp_bins[..nb],
                                &mut tmp_counts[..nb],
                                KernelBackend::Auto,
                            )
                        } else {
                            build_column_histogram_indexed(
                                &columns[f],
                                &col_metas[f],
                                &leaf_indices[b_start..b_end],
                                &ordered_grads[b_start..b_end],
                                Some(true),
                                bt,
                                &mut tmp_bins[..nb],
                                &mut tmp_counts[..nb],
                                KernelBackend::Auto,
                            )
                        };
                        if let Err(err) = res {
                            if f < first_err_idx.fetch_min(f, Ordering::Relaxed) {
                                *first_err.lock().unwrap_or_else(|e| e.into_inner()) = Some(err);
                            }
                            return;
                        }
                        if let Err(err) = merge_histograms(
                            feat_bins,
                            feat_counts,
                            &tmp_bins[..nb],
                            &tmp_counts[..nb],
                            KernelBackend::Auto,
                        ) {
                            if f < first_err_idx.fetch_min(f, Ordering::Relaxed) {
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

    /// Wave-deterministic row-block-parallel build accumulating `(((0 + H_0) + H_1) + ...)`
    /// in waves of `T` blocks (`0`-ULP identical across `1T == NT` and `ForceColWise`).
    #[allow(clippy::too_many_arguments)]
    fn build_det_multi_block_row_wise(
        &mut self,
        slot: usize,
        range: NodeRange,
        is_contiguous: bool,
        num_blocks: usize,
        b_row: usize,
        dataset: &QuantizedDataset,
        pool: &ThreadPool,
    ) -> Result<()> {
        let leaf_rows = range.len;
        let wave_width = pool.num_threads().min(MAX_PARALLEL_SLOTS);
        let columns = dataset.columns();
        let col_metas = dataset.column_metas();

        {
            let (dst_bins, dst_counts) = self.arena.histograms.get_slot_and_counts_mut(slot)?;
            Self::zero_active_features_in_slot(
                &self.layout,
                &self.tree_features,
                dst_bins,
                dst_counts,
            );
        }

        let mut wave_start = 0usize;
        while wave_start < num_blocks {
            let wave_len = (num_blocks - wave_start).min(wave_width);
            let layout_feats = self.layout.features();
            let tree_features = &self.tree_features;
            let block_totals = &self.block_totals[..num_blocks];
            let grads_all = self.grads.as_slice();
            let ordered_grads = &self.arena.ordered_grads.as_slice()[..leaf_rows];
            let leaf_indices = &self.arena.indices.active()[range.as_range()];

            // Epoch 1: Build up to `wave_len` fixed row blocks in parallel into `thread_scratch`.
            if wave_len == 1 {
                let b = wave_start;
                let b_start = b * b_row;
                let b_end = (b_start + b_row).min(leaf_rows);
                let bt = block_totals[b];
                let scratch0 = self.arena.thread_scratch.get_mut(0).ok_or_else(|| {
                    ArborError::InvalidData {
                        context: "build_det_multi_block_row_wise",
                        reason: "missing thread 0 scratch slot".to_string(),
                    }
                })?;
                let local_bins = scratch0.local_hist.as_mut_slice();
                let local_counts = scratch0.local_counts.as_mut_slice();

                for &f in tree_features {
                    let fm = layout_feats[f];
                    let off = fm.slot_offset;
                    let nb = usize::from(fm.num_bins);
                    if is_contiguous {
                        build_column_histogram_contiguous(
                            &columns[f],
                            &col_metas[f],
                            (range.start + b_start)..(range.start + b_end),
                            &grads_all[range.start + b_start..range.start + b_end],
                            bt,
                            &mut local_bins[off..off + nb],
                            &mut local_counts[off..off + nb],
                            KernelBackend::Auto,
                        )?;
                    } else {
                        build_column_histogram_indexed(
                            &columns[f],
                            &col_metas[f],
                            &leaf_indices[b_start..b_end],
                            &ordered_grads[b_start..b_end],
                            Some(true),
                            bt,
                            &mut local_bins[off..off + nb],
                            &mut local_counts[off..off + nb],
                            KernelBackend::Auto,
                        )?;
                    }
                }
            } else {
                let first_err_idx = AtomicUsize::new(usize::MAX);
                let first_err: Mutex<Option<ArborError>> = Mutex::new(None);

                self.arena
                    .thread_scratch
                    .for_each_thread(pool, |tid, scratch| {
                        if tid >= wave_len {
                            return;
                        }
                        let b = wave_start + tid;
                        let b_start = b * b_row;
                        let b_end = (b_start + b_row).min(leaf_rows);
                        let bt = block_totals[b];
                        let local_bins = scratch.local_hist.as_mut_slice();
                        let local_counts = scratch.local_counts.as_mut_slice();

                        for &f in tree_features {
                            let fm = layout_feats[f];
                            let off = fm.slot_offset;
                            let nb = usize::from(fm.num_bins);
                            let res = if is_contiguous {
                                build_column_histogram_contiguous(
                                    &columns[f],
                                    &col_metas[f],
                                    (range.start + b_start)..(range.start + b_end),
                                    &grads_all[range.start + b_start..range.start + b_end],
                                    bt,
                                    &mut local_bins[off..off + nb],
                                    &mut local_counts[off..off + nb],
                                    KernelBackend::Auto,
                                )
                            } else {
                                build_column_histogram_indexed(
                                    &columns[f],
                                    &col_metas[f],
                                    &leaf_indices[b_start..b_end],
                                    &ordered_grads[b_start..b_end],
                                    Some(true),
                                    bt,
                                    &mut local_bins[off..off + nb],
                                    &mut local_counts[off..off + nb],
                                    KernelBackend::Auto,
                                )
                            };
                            if let Err(err) = res {
                                if tid < first_err_idx.fetch_min(tid, Ordering::Relaxed) {
                                    *first_err.lock().unwrap_or_else(|e| e.into_inner()) =
                                        Some(err);
                                }
                                return;
                            }
                        }
                    })?;

                if first_err_idx.load(Ordering::Relaxed) != usize::MAX {
                    return Err(take_parallel_error(
                        first_err,
                        "build_det_multi_block_row_wise",
                    ));
                }
            }

            // Epoch 2: Accumulate wave histograms `0..wave_len` in exact ascending order into `slot`.
            let (dst_bins, dst_counts) = self.arena.histograms.get_slot_and_counts_mut(slot)?;
            let scratches = self.arena.thread_scratch.as_padded_slice();
            Self::merge_wave_into_slot(
                &self.layout,
                &self.tree_features,
                dst_bins,
                dst_counts,
                scratches,
                wave_len,
                pool,
            )?;

            wave_start += wave_len;
        }

        Ok(())
    }

    /// Merges `scratches[0..wave_len]` in exact ascending `k = 0..wave_len` order across all
    /// active `tree_features` into `(dst_bins, dst_counts)` with zero `unsafe` and zero allocations.
    fn merge_wave_into_slot(
        layout: &LeafHistLayout,
        tree_features: &[usize],
        dst_bins: &mut [HistBin],
        dst_counts: &mut [u32],
        scratches: &[arborsum_core::parallel::CachePadded<ThreadBuildScratch>],
        wave_len: usize,
        pool: &ThreadPool,
    ) -> Result<()> {
        let layout_feats = layout.features();
        let total_active_bins: usize = tree_features
            .iter()
            .map(|&f| usize::from(layout_feats[f].num_bins))
            .sum();

        if total_active_bins < PARALLEL_BIN_WORK_THRESHOLD || pool.num_threads() <= 1 {
            for &f in tree_features {
                let fm = layout_feats[f];
                let off = fm.slot_offset;
                let nb = usize::from(fm.num_bins);
                let d_b = &mut dst_bins[off..off + nb];
                let d_c = &mut dst_counts[off..off + nb];
                for s in scratches.iter().take(wave_len) {
                    let s_b = &s.value.local_hist.as_slice()[off..off + nb];
                    let s_c = &s.value.local_counts.as_slice()[off..off + nb];
                    merge_histograms(d_b, d_c, s_b, s_c, KernelBackend::Auto)?;
                }
            }
            return Ok(());
        }

        let n_active = tree_features.len();
        if n_active >= 2 {
            let parts = pool.num_threads().min(n_active).min(MAX_PARALLEL_SLOTS);
            let slots: [FeatureHistChunkSlot<'_>; MAX_PARALLEL_SLOTS] =
                [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_PARALLEL_SLOTS];
            distribute_feature_hist_chunks(
                layout_feats,
                tree_features,
                dst_bins,
                dst_counts,
                parts,
                &slots,
            );

            let first_err_idx = AtomicUsize::new(usize::MAX);
            let first_err: Mutex<Option<ArborError>> = Mutex::new(None);

            pool.broadcast(|tid, _| {
                if tid >= parts {
                    return;
                }
                let Some((f_range, base_off, bins_chunk, counts_chunk)) =
                    slots[tid].lock().unwrap_or_else(|e| e.into_inner()).take()
                else {
                    return;
                };
                for &f in &tree_features[f_range] {
                    let fm = layout_feats[f];
                    let off = fm.slot_offset;
                    let rel_off = off - base_off;
                    let nb = usize::from(fm.num_bins);
                    let d_b = &mut bins_chunk[rel_off..rel_off + nb];
                    let d_c = &mut counts_chunk[rel_off..rel_off + nb];
                    for s in scratches.iter().take(wave_len) {
                        let s_b = &s.value.local_hist.as_slice()[off..off + nb];
                        let s_c = &s.value.local_counts.as_slice()[off..off + nb];
                        if let Err(err) = merge_histograms(d_b, d_c, s_b, s_c, KernelBackend::Auto)
                        {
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

        // Single huge active feature (`>= 2048` bins, e.g. SparseU16): split its bin range in 16-bin chunks.
        let f = tree_features[0];
        let fm = layout_feats[f];
        let off = fm.slot_offset;
        let nb = usize::from(fm.num_bins);
        let parts = pool
            .num_threads()
            .min(nb.div_ceil(16))
            .min(MAX_PARALLEL_SLOTS);
        let slots: [BinRangeChunkSlot<'_>; MAX_PARALLEL_SLOTS] =
            [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_PARALLEL_SLOTS];

        let mut rest_b = &mut dst_bins[off..off + nb];
        let mut rest_c = &mut dst_counts[off..off + nb];
        let mut cur = 0usize;
        for (tid, slot) in slots.iter().take(parts).enumerate() {
            let remaining = nb - cur;
            let remaining_parts = parts - tid;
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
            *slot.lock().unwrap_or_else(|e| e.into_inner()) =
                Some((off + cur..off + cur + len, hb, hc));
            cur += len;
            rest_b = tb;
            rest_c = tc;
        }

        let first_err_idx = AtomicUsize::new(usize::MAX);
        let first_err: Mutex<Option<ArborError>> = Mutex::new(None);
        pool.broadcast(|tid, _| {
            if tid >= parts {
                return;
            }
            let Some((bin_range, d_b, d_c)) =
                slots[tid].lock().unwrap_or_else(|e| e.into_inner()).take()
            else {
                return;
            };
            for s in scratches.iter().take(wave_len) {
                let s_b = &s.value.local_hist.as_slice()[bin_range.clone()];
                let s_c = &s.value.local_counts.as_slice()[bin_range.clone()];
                if let Err(err) = merge_histograms(d_b, d_c, s_b, s_c, KernelBackend::Auto) {
                    if tid < first_err_idx.fetch_min(tid, Ordering::Relaxed) {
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

    /// Runs guarded in-place subtraction `parent_slot -= small_slot` across active `tree_features`
    /// (parallelized when active bins `>= 2048`).
    fn subtract_active_features_in_place(
        &mut self,
        parent_slot: usize,
        small_slot: usize,
        pool: &ThreadPool,
    ) -> Result<SubtractionStatus> {
        let layout_feats = self.layout.features();
        let tree_features = &self.tree_features;
        let total_active_bins: usize = tree_features
            .iter()
            .map(|&f| usize::from(layout_feats[f].num_bins))
            .sum();

        let ((p_bins, p_counts), (s_bins, s_counts)) = self
            .arena
            .histograms
            .get_two_slots_and_counts_mut(parent_slot, small_slot)?;

        if total_active_bins < PARALLEL_BIN_WORK_THRESHOLD
            || pool.num_threads() <= 1
            || tree_features.len() <= 1
        {
            let mut needs_recompute = false;
            for &f in tree_features {
                let fm = layout_feats[f];
                let off = fm.slot_offset;
                let nb = usize::from(fm.num_bins);
                let status = subtract_histograms_in_place(
                    &mut p_bins[off..off + nb],
                    &mut p_counts[off..off + nb],
                    &s_bins[off..off + nb],
                    &s_counts[off..off + nb],
                    KernelBackend::Auto,
                )?;
                if status == SubtractionStatus::NeedsRecompute {
                    needs_recompute = true;
                }
            }
            return Ok(if needs_recompute {
                SubtractionStatus::NeedsRecompute
            } else {
                SubtractionStatus::Exact
            });
        }

        let parts = pool
            .num_threads()
            .min(tree_features.len())
            .min(MAX_PARALLEL_SLOTS);
        let slots: [FeatureHistChunkSlot<'_>; MAX_PARALLEL_SLOTS] =
            [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_PARALLEL_SLOTS];
        distribute_feature_hist_chunks(
            layout_feats,
            tree_features,
            p_bins,
            p_counts,
            parts,
            &slots,
        );

        let needs_recompute = AtomicBool::new(false);
        let first_err_idx = AtomicUsize::new(usize::MAX);
        let first_err: Mutex<Option<ArborError>> = Mutex::new(None);
        let small_bins_ref: &[HistBin] = s_bins;
        let small_counts_ref: &[u32] = s_counts;

        pool.broadcast(|tid, _| {
            if tid >= parts {
                return;
            }
            let Some((f_range, base_off, pb_chunk, pc_chunk)) =
                slots[tid].lock().unwrap_or_else(|e| e.into_inner()).take()
            else {
                return;
            };
            for &f in &tree_features[f_range] {
                let fm = layout_feats[f];
                let off = fm.slot_offset;
                let rel_off = off - base_off;
                let nb = usize::from(fm.num_bins);
                match subtract_histograms_in_place(
                    &mut pb_chunk[rel_off..rel_off + nb],
                    &mut pc_chunk[rel_off..rel_off + nb],
                    &small_bins_ref[off..off + nb],
                    &small_counts_ref[off..off + nb],
                    KernelBackend::Auto,
                ) {
                    Ok(SubtractionStatus::NeedsRecompute) => {
                        needs_recompute.store(true, Ordering::Relaxed);
                    }
                    Ok(SubtractionStatus::Exact) => {}
                    Err(err) => {
                        if f < first_err_idx.fetch_min(f, Ordering::Relaxed) {
                            *first_err.lock().unwrap_or_else(|e| e.into_inner()) = Some(err);
                        }
                        return;
                    }
                }
            }
        });

        if first_err_idx.load(Ordering::Relaxed) != usize::MAX {
            return Err(take_parallel_error(
                first_err,
                "subtract_active_features_in_place",
            ));
        }

        Ok(if needs_recompute.load(Ordering::Relaxed) {
            SubtractionStatus::NeedsRecompute
        } else {
            SubtractionStatus::Exact
        })
    }

    /// Evaluates candidate splits across `node_features` (after `colsample_bynode`) in parallel
    /// with strict total-order tie-breaking (`1T == NT` bit-identical, zero heap allocations).
    fn find_best_split(
        &mut self,
        build_node_id: usize,
        slot: usize,
        dataset: &QuantizedDataset,
        tree_rng: &Xoshiro256PlusPlus,
        pool: &ThreadPool,
    ) -> Result<Option<CandidateSplit>> {
        self.sample_features_for_node(build_node_id, tree_rng);
        let n_node_feats = self.node_features.len();
        if n_node_feats == 0 {
            return Ok(None);
        }

        let node = self.build_nodes[build_node_id];
        let parent_sum = node.sum;
        let parent_count = node.count;
        let parent_weight = node.unshrunk_weight;
        let growth = &self.config.growth;
        let reg = &self.config.regularization;
        let col_metas = dataset.column_metas();
        let layout_feats = self.layout.features();
        let node_features = &self.node_features;
        let (slot_bins, slot_counts) = self.arena.histograms.get_slot_and_counts(slot)?;

        if n_node_feats < PARALLEL_SPLIT_MIN_FEATURES || pool.num_threads() <= 1 {
            let mut best: Option<CandidateSplit> = None;
            for &f in node_features {
                let fm = layout_feats[f];
                let off = fm.slot_offset;
                let nb = usize::from(fm.num_bins);
                if let Some(cand) = evaluate_numerical_feature_split(
                    f,
                    &col_metas[f],
                    &slot_bins[off..off + nb],
                    &slot_counts[off..off + nb],
                    parent_sum,
                    parent_count,
                    parent_weight,
                    growth,
                    reg,
                ) && best.as_ref().is_none_or(|b| cand.is_better_than(b))
                {
                    best = Some(cand);
                }
            }
            return Ok(best);
        }

        let parts = pool.num_threads().min(n_node_feats);
        let base = n_node_feats / parts;
        let rem = n_node_feats % parts;

        self.arena
            .thread_scratch
            .for_each_thread(pool, |tid, scratch| {
                scratch.best_split = None;
                if tid >= parts {
                    return;
                }
                let start = tid * base + tid.min(rem);
                let end = start + base + usize::from(tid < rem);
                let mut local_best: Option<CandidateSplit> = None;
                for &f in &node_features[start..end] {
                    let fm = layout_feats[f];
                    let off = fm.slot_offset;
                    let nb = usize::from(fm.num_bins);
                    if let Some(cand) = evaluate_numerical_feature_split(
                        f,
                        &col_metas[f],
                        &slot_bins[off..off + nb],
                        &slot_counts[off..off + nb],
                        parent_sum,
                        parent_count,
                        parent_weight,
                        growth,
                        reg,
                    ) && local_best.as_ref().is_none_or(|b| cand.is_better_than(b))
                    {
                        local_best = Some(cand);
                    }
                }
                scratch.best_split = local_best;
            })?;

        let mut best: Option<CandidateSplit> = None;
        for scratch in self.arena.thread_scratch.iter().take(parts) {
            if let Some(cand) = scratch.best_split
                && best.as_ref().is_none_or(|b| cand.is_better_than(b))
            {
                best = Some(cand);
            }
        }
        Ok(best)
    }

    /// Compiles `self.build_nodes` into BFS topological order inside `out` and `self.quant_nodes`,
    /// scaling leaf weights & `TreeNodeStat::base_value` by `learning_rate` (canonicalizing `-0.0`),
    /// and updating cumulative split / gain feature importances with zero allocations.
    fn compile_bfs_into_buffer(
        &mut self,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        out: &mut CompiledTreeBuffer,
    ) -> Result<()> {
        let n_nodes = self.build_nodes.len();
        self.bfs_order.clear();
        self.quant_nodes.clear();
        out.nodes.clear();
        out.stats.clear();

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

        let lr = self.config.learning_rate;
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
                    left_child: LEAF_NODE_INDEX,
                    right_child: LEAF_NODE_INDEX,
                    shrunk_leaf_value: shrunk_base,
                });
            } else {
                let feat = b_node.split_feature as usize;
                let left_bfs = self.bfs_remap[b_node.left_child as usize];
                let right_bfs = self.bfs_remap[b_node.right_child as usize];
                let mapper = &mappers[feat];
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
                out.stats.push(TreeNodeStat {
                    sum_hess: b_node.sum.sum_hess.max(0.0),
                    base_value: shrunk_base,
                    split_gain: b_node.split_gain.max(0.0),
                    sample_count: b_node.count,
                    parent: parent_bfs,
                });

                self.feature_split_counts[feat] += 1;
                self.feature_gain_sums[feat] += b_node.split_gain;

                let missing_bin = dataset.column_meta(feat)?.missing_bin;
                self.quant_nodes.push(QuantTreeNode {
                    feature: b_node.split_feature,
                    threshold_bin: b_node.split_threshold_bin,
                    missing_bin,
                    default_left: b_node.split_default_left,
                    is_leaf: false,
                    left_child: left_bfs,
                    right_child: right_bfs,
                    shrunk_leaf_value: 0.0,
                });
            }
        }

        out.num_leaves = next_leaf_id;
        out.max_depth = max_depth;
        Ok(())
    }

    /// Updates `self.scores` for all in-bag rows via final leaf sample ranges ($O(N_{\text{bag}})$)
    /// and for all OOB rows (`bag_rows..n_rows`) via quantized tree traversal (`0` raw matrix,
    /// `0` heap allocations).
    fn update_scores_after_tree(
        &mut self,
        bag_rows: usize,
        dataset: &QuantizedDataset,
        pool: &ThreadPool,
    ) -> Result<()> {
        let lr = self.config.learning_rate;
        let active = self.arena.indices.active();
        let scores = self.scores.as_mut_slice();

        // In-bag leaf updates: single O(bag_rows) pass across final leaves.
        for b_node in &self.build_nodes {
            if b_node.is_leaf() {
                let delta = canonicalize_zero(b_node.unshrunk_weight * lr);
                for &rid in &active[b_node.range.as_range()] {
                    scores[rid as usize] += delta;
                }
            }
        }

        // OOB quantized traversal when `subsample < 1.0`.
        let oob_indices = &active[bag_rows..self.n_rows];
        if oob_indices.is_empty() {
            return Ok(());
        }

        let quant_nodes = &self.quant_nodes;
        if oob_indices.len() < PARALLEL_OOB_MIN_ROWS || pool.num_threads() <= 1 {
            for &rid in oob_indices {
                let delta = eval_quant_tree(quant_nodes, dataset, rid as usize)?;
                scores[rid as usize] += delta;
            }
            return Ok(());
        }

        // `oob_indices` is strictly ascending (Knuth Algorithm S), so contiguous chunks of
        // `oob_indices` map to strictly disjoint contiguous slices of `scores`!
        let parts = pool
            .num_threads()
            .min(oob_indices.len() / (PARALLEL_OOB_MIN_ROWS / 2).max(1))
            .clamp(1, MAX_PARALLEL_SLOTS);
        if parts <= 1 {
            for &rid in oob_indices {
                let delta = eval_quant_tree(quant_nodes, dataset, rid as usize)?;
                scores[rid as usize] += delta;
            }
            return Ok(());
        }

        let slots: [OobScoreChunkSlot<'_>; MAX_PARALLEL_SLOTS] =
            [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_PARALLEL_SLOTS];
        let base = oob_indices.len() / parts;
        let rem = oob_indices.len() % parts;
        let mut rest_scores: &mut [f64] = scores;
        let mut score_base_row = 0usize;
        let mut idx_pos = 0usize;

        for (tid, slot) in slots.iter().take(parts).enumerate() {
            let chunk_len = base + usize::from(tid < rem);
            let chunk_end = idx_pos + chunk_len;
            let split_row = if tid + 1 < parts {
                oob_indices[chunk_end] as usize
            } else {
                self.n_rows
            };
            let take_rows = split_row - score_base_row;
            let (head, tail) = rest_scores.split_at_mut(take_rows);
            *slot.lock().unwrap_or_else(|e| e.into_inner()) =
                Some((idx_pos..chunk_end, score_base_row, head));
            score_base_row = split_row;
            rest_scores = tail;
            idx_pos = chunk_end;
        }

        let first_err_idx = AtomicUsize::new(usize::MAX);
        let first_err: Mutex<Option<ArborError>> = Mutex::new(None);

        pool.broadcast(|tid, _| {
            if tid >= parts {
                return;
            }
            let Some((oob_range, base_row, scores_chunk)) =
                slots[tid].lock().unwrap_or_else(|e| e.into_inner()).take()
            else {
                return;
            };
            for &rid in &oob_indices[oob_range] {
                let r = rid as usize;
                match eval_quant_tree(quant_nodes, dataset, r) {
                    Ok(delta) => {
                        scores_chunk[r - base_row] += delta;
                    }
                    Err(err) => {
                        if r < first_err_idx.fetch_min(r, Ordering::Relaxed) {
                            *first_err.lock().unwrap_or_else(|e| e.into_inner()) = Some(err);
                        }
                        return;
                    }
                }
            }
        });

        if first_err_idx.load(Ordering::Relaxed) != usize::MAX {
            return Err(take_parallel_error(first_err, "update_scores_after_tree"));
        }
        Ok(())
    }
}

#[inline]
fn eval_quant_tree(
    quant_nodes: &[QuantTreeNode],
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
        let decision = SplitDecision {
            kind: SplitKind::Numerical {
                threshold: node.threshold_bin,
            },
            missing_bin: node.missing_bin,
            default_left: node.default_left,
        };
        idx = if decision.eval_bin(bin) {
            node.left_child as usize
        } else {
            node.right_child as usize
        };
    }
}

/// Splits `(dst_bins, dst_counts)` into `parts` strictly disjoint mutable sub-slices aligned to
/// ascending `tree_features` `slot_offset` boundaries, storing them in stack `slots`.
fn distribute_feature_hist_chunks<'a>(
    layout_feats: &[arborsum_core::kernels::FeatureHistSlotMeta],
    tree_features: &[usize],
    dst_bins: &'a mut [HistBin],
    dst_counts: &'a mut [u32],
    parts: usize,
    slots: &[FeatureHistChunkSlot<'a>; MAX_PARALLEL_SLOTS],
) {
    let n_active = tree_features.len();
    let base = n_active / parts;
    let rem = n_active % parts;

    let mut rest_bins = dst_bins;
    let mut rest_counts = dst_counts;
    let mut cur_bin_offset = 0usize;
    let mut f_pos = 0usize;

    for (tid, slot) in slots.iter().take(parts).enumerate() {
        let len = base + usize::from(tid < rem);
        let f_end = f_pos + len;
        let first_feat = tree_features[f_pos];
        let start_off = layout_feats[first_feat].slot_offset;

        let skip = start_off - cur_bin_offset;
        let (_, aligned_bins) = rest_bins.split_at_mut(skip);
        let (_, aligned_counts) = rest_counts.split_at_mut(skip);

        let end_off = if tid + 1 < parts {
            layout_feats[tree_features[f_end]].slot_offset
        } else {
            let last_meta = layout_feats[tree_features[f_end - 1]];
            last_meta.slot_offset + last_meta.padded_bins
        };
        let chunk_bins_len = end_off - start_off;
        let (hb, tb) = aligned_bins.split_at_mut(chunk_bins_len);
        let (hc, tc) = aligned_counts.split_at_mut(chunk_bins_len);

        *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some((f_pos..f_end, start_off, hb, hc));
        cur_bin_offset = end_off;
        rest_bins = tb;
        rest_counts = tc;
        f_pos = f_end;
    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics;
    use crate::model::{FitOptions, GbdtBooster};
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
        assert_eq!(model_l2.ensemble().trees()[0].num_leaves(), 4);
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
        assert_eq!(model_bin.ensemble().trees()[0].num_leaves(), 4);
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
        for tree in model_lw.ensemble().trees() {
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
        let t0 = &asym_model.ensemble().trees()[0];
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
        for tree in model_dw.ensemble().trees() {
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
        let ramp_tree = &model_ramp.ensemble().trees()[0];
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

        // Run 1: Production guarded subtraction (`sub_depth < 8` + `NeedsRecompute` fallback).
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
        for t in m_nan.ensemble().trees() {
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
        for t in m_const.ensemble().trees() {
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
        for t in m_cy.ensemble().trees() {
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
        for t in m_small.ensemble().trees() {
            assert_eq!(t.num_leaves(), 1);
        }
        for p in m_small.predict_row_major_f32(small_view).unwrap() {
            assert!((p - 3.0).abs() < 1e-6);
        }
    }

    // M3-T27: Strict 1T == NT bit-for-bit identity AND ForceColWise == ForceRowWise == Auto
    // across DenseRegression, DenseBinary, and WideSparseEfb with subsampling + colsampling.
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
            // RowWise AND multi-block ColWise merging across 1, 2, 4, and 8 threads!).
            base_cfg.determinism = DeterminismConfig {
                seed: 1234,
                deterministic: true,
                deterministic_row_block_size: 256,
            };

            let mut ref_cfg = base_cfg.clone();
            ref_cfg.parallelism = ParallelismConfig {
                num_threads: Some(1),
                mode: ParallelMode::Auto,
            };
            let ref_model = GbdtBooster::new(ref_cfg)
                .unwrap()
                .fit_row_major_f32_with_options(train_view, train_y, FitOptions::default())
                .unwrap();
            let ref_preds = ref_model.predict_row_major_f32(test_view).unwrap();

            for mode in [
                ParallelMode::Auto,
                ParallelMode::ForceColWise,
                ParallelMode::ForceRowWise,
            ] {
                for n_threads in [1usize, 2, 4, 8] {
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
                        "ensemble mismatch for {kind:?} mode={mode:?} threads={n_threads}"
                    );
                    let preds = model.predict_row_major_f32(test_view).unwrap();
                    let max_abs_diff = preds
                        .iter()
                        .zip(&ref_preds)
                        .map(|(&a, &b)| (a - b).abs())
                        .fold(0.0_f64, f64::max);
                    assert_eq!(
                        max_abs_diff, 0.0,
                        "prediction max_abs_diff={max_abs_diff} for {kind:?} mode={mode:?} threads={n_threads}"
                    );
                    for (r, (&a, &b)) in preds.iter().zip(&ref_preds).enumerate() {
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "bit mismatch at row {r} for {kind:?} mode={mode:?} threads={n_threads}"
                        );
                    }
                }
            }
        }
    }
}
