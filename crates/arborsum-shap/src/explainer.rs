//! Public TreeSHAP explainers ([`TreeShapExplainer`] and [`InterventionalTreeShapExplainer`])
//! and pre-allocated zero-allocation [`ShapWorkspace`].

use core::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use arborsum_core::kernels::shap_simd::{
    ShapPopcntBackend, resolve_shap_backend, resolve_shap_popcnt_backend,
};
use arborsum_core::{
    ArborError, ColMajorView, EnsembleTrees, KernelBackend, ObliviousTree, ParallelismConfig,
    PerThreadScratch, Result, RowBlockView, RowMajorView, ThreadPool, TreeEnsemble,
};

use crate::config::{
    ShapInteractionLayout, ShapOutputLayout, TreeShapAlgorithm, TreeShapConfig,
    validate_parallelism,
};
use crate::interventional::{
    INT_STACK_MAX_DEPTH, INT_STACK_MAX_FEATS, INT_VEC_STACK_MAX_DIM, INT_VEC_STACK_MAX_FEATS,
    IntCompiledTree, IntScratchRef, InterventionalScratch,
    eval_tree_interventional_vec_with_backend, eval_tree_interventional_with_backend,
};
use crate::linear::{
    DynamicGlRule, FastInteractionInlineScratch, FastLinearNodes, INTER_INLINE_INTERNAL_CAP,
    INTER_INLINE_MAIN_CAP, INTER_INLINE_PCACHE_NQ4, INTER_INLINE_PCACHE_NQ8, InteractionScratch,
    LINEAR_STACK_MAX_DEPTH, LINEAR_STACK_MAX_FEATS, LINEAR_STACK_MAX_NQ,
    LINEAR_VEC_STACK_MAX_DEPTH, LINEAR_VEC_STACK_MAX_DIM, LINEAR_VEC_STACK_MAX_FEATS,
    LINEAR_VEC_STACK_MAX_NQ, LinearScratch, LinearScratchRef, LinearStackFrame,
    compute_dynamic_gl_rule, eval_oblivious_linear_vec_batch4,
    eval_oblivious_linear_vec_with_backend, eval_row_interactions,
    eval_row_interactions_fast_inline, eval_tile_interactions, eval_tile_interactions_fast_inline,
    eval_tree_linear_hot_batch4, eval_tree_linear_hot_single, eval_tree_linear_ref,
    eval_tree_linear_vec_ref, interaction_tile_rows, quadrature_order_for_depth,
};
use crate::path_dependent::{
    PD_STACK_MAX_DEPTH, PathDependentScratch, PdScratchRef, PdStackEntry,
    eval_oblivious_pd_fast_batch8, eval_oblivious_pd_vec_batch8, eval_tree_path_dependent_ref,
    eval_tree_path_dependent_vec_ref, eval_tree_pd_hot_batch8, eval_tree_pd_hot_with_backend,
};
use crate::routing::{
    BetaWeightTable, ColMajorContigSource, ColMajorStridedSource, CompiledShapTree,
    CompiledTreeKind, CsrSource, MatrixRows, RowHandle, RowMajorSource, ShapFloat,
    compile_oblivious_from_leaf_counts, compile_oblivious_from_stats,
    compile_tree_from_leaf_counts, compile_tree_from_stats, route_row_to_leaf,
    route_row_to_oblivious_leaf, try_count_flat_numerical_hits, try_count_oblivious_numerical_hits,
    validate_block_no_inf, validate_single_row_no_inf,
};

/// Stack-allocated dynamic tile slot capacity (zero heap allocations for any batch size).
#[cfg(not(miri))]
const MAX_STACK_TILES: usize = 256;

/// Reduced stack tile slot capacity under Miri.
#[cfg(miri)]
const MAX_STACK_TILES: usize = 32;

/// Target upper bound on rows per dynamic work-stealing tile and L1d tree-outer cache tile.
const DYNAMIC_ROW_TILE_MAX: usize = 16;

/// Row sub-tile size for tree-outer L1d cache blocking inside batch SHAP workers.
/// Keeps one compiled tree (`~4-16 KiB`) hot in L1d across `SHAP_L1_ROW_TILE` rows while
/// visiting trees in strict ascending order for `0`-ULP parity with single-row evaluation.
const SHAP_L1_ROW_TILE: usize = 16;

/// Maximum ensemble depth at which [`TreeShapAlgorithm::Auto`] dispatches to
/// [`TreeShapAlgorithm::PathDependent`].
///
/// With division-free precomputed edge quadrature tables, Gauss-Legendre [`TreeShapAlgorithm::Linear`]
/// outperforms [`TreeShapAlgorithm::PathDependent`] from depth `2` (`NQ = 1`) onward; only
/// trivial depth `<= 1` ensembles (stumps / single splits) use `PathDependent` under `Auto`.
const AUTO_PATH_DEPENDENT_MAX_DEPTH: usize = 1;

/// Minimum normalized `(rows * standard_tree_units)` work threshold before dispatching TreeSHAP
/// across multiple worker threads.
#[cfg(not(miri))]
const PARALLEL_SHAP_WORK: usize = 512;

/// Reduced parallel work threshold under Miri.
#[cfg(miri)]
const PARALLEL_SHAP_WORK: usize = 8;

/// Minimum normalized work units per active worker partition once `PARALLEL_SHAP_WORK` is reached
/// (`PARALLEL_SHAP_WORK / 2` guarantees `>= 2` partitions right at the parallel crossover).
const PARALLEL_SHAP_MIN_WORKER_WORK: usize = PARALLEL_SHAP_WORK / 2;

/// Reference `(num_nodes * N_q)` operation count of a canonical shallow `d = 6` (`N_q = 4`,
/// `<= 64` nodes) GBDT tree, normalizing per-row TreeSHAP complexity into standard tree units.
const REF_LINEAR_TREE_SHAP_OPS: usize = 256;

/// Reference internal node count of a canonical shallow `d = 6` tree (`63` internal nodes)
/// for bitmask-batched interventional work estimation.
const REF_INTERVENTIONAL_TREE_NODES: usize = 64;

/// Per-thread scratch state held inside [`ShapWorkspace`].
#[derive(Clone, Debug)]
struct ShapWorkerScratch {
    linear: Option<LinearScratch>,
    path_dependent: Option<PathDependentScratch>,
    interventional: Option<InterventionalScratch>,
    interactions: Option<Box<InteractionScratch>>,
}

/// Pre-allocated per-thread scratch workspace guaranteeing **zero heap allocations** during
/// single-row and multi-thread batch TreeSHAP evaluation via
/// [`TreeShapExplainer::explain_block_with_workspace_into`],
/// [`TreeShapExplainer::explain_interactions_block_with_workspace_into`],
/// [`TreeShapExplainer::explain_interactions_block_seq_with_workspace_into`], and
/// [`InterventionalTreeShapExplainer::explain_block_with_workspace_into`].
#[derive(Clone, Debug)]
pub struct ShapWorkspace {
    max_threads: usize,
    max_depth: usize,
    max_nq: usize,
    max_tree_features: usize,
    max_leaf_dim: usize,
    supports_linear: bool,
    supports_path_dependent: bool,
    supports_interventional: bool,
    supports_interactions: bool,
    inter_n_features: usize,
    inter_num_outputs: usize,
    inter_max_internal_nodes: usize,
    inter_main_phi_cap: usize,
    inter_has_general_fallback: bool,
    scratch: PerThreadScratch<ShapWorkerScratch>,
}

impl ShapWorkspace {
    /// Maximum worker thread count supported by this workspace (`>= 1`).
    #[inline]
    pub const fn max_threads(&self) -> usize {
        self.max_threads
    }

    fn new_linear(
        max_threads: usize,
        max_depth: usize,
        max_nq: usize,
        max_tree_features: usize,
        max_leaf_dim: usize,
    ) -> Result<Self> {
        let leaf_dim = max_leaf_dim.max(1);
        let scratch = PerThreadScratch::try_new_with(max_threads, |_| ShapWorkerScratch {
            linear: Some(LinearScratch::new(
                max_depth,
                max_nq,
                max_tree_features,
                leaf_dim,
            )),
            path_dependent: None,
            interventional: None,
            interactions: None,
        })?;
        Ok(Self {
            max_threads,
            max_depth,
            max_nq: max_nq.max(1),
            max_tree_features,
            max_leaf_dim: leaf_dim,
            supports_linear: true,
            supports_path_dependent: false,
            supports_interventional: false,
            supports_interactions: false,
            inter_n_features: 0,
            inter_num_outputs: 0,
            inter_max_internal_nodes: 0,
            inter_main_phi_cap: 0,
            inter_has_general_fallback: false,
            scratch,
        })
    }

    fn new_path_dependent(max_threads: usize, max_depth: usize) -> Result<Self> {
        let scratch = PerThreadScratch::try_new_with(max_threads, |_| ShapWorkerScratch {
            linear: None,
            path_dependent: Some(PathDependentScratch::new(max_depth)),
            interventional: None,
            interactions: None,
        })?;
        Ok(Self {
            max_threads,
            max_depth,
            max_nq: 1,
            max_tree_features: 0,
            max_leaf_dim: 1,
            supports_linear: false,
            supports_path_dependent: true,
            supports_interventional: false,
            supports_interactions: false,
            inter_n_features: 0,
            inter_num_outputs: 0,
            inter_max_internal_nodes: 0,
            inter_main_phi_cap: 0,
            inter_has_general_fallback: false,
            scratch,
        })
    }

    fn new_interventional(
        max_threads: usize,
        max_depth: usize,
        max_tree_features: usize,
        max_leaf_dim: usize,
    ) -> Result<Self> {
        let leaf_dim = max_leaf_dim.max(1);
        let scratch = PerThreadScratch::try_new_with(max_threads, |_| ShapWorkerScratch {
            linear: None,
            path_dependent: None,
            interventional: Some(InterventionalScratch::new(
                max_depth,
                max_tree_features,
                leaf_dim,
            )),
            interactions: None,
        })?;
        Ok(Self {
            max_threads,
            max_depth,
            max_nq: 1,
            max_tree_features,
            max_leaf_dim: leaf_dim,
            supports_linear: false,
            supports_path_dependent: false,
            supports_interventional: true,
            supports_interactions: false,
            inter_n_features: 0,
            inter_num_outputs: 0,
            inter_max_internal_nodes: 0,
            inter_main_phi_cap: 0,
            inter_has_general_fallback: false,
            scratch,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn new_interactions(
        max_threads: usize,
        num_outputs: usize,
        n_features: usize,
        max_depth: usize,
        max_nq: usize,
        max_tree_features: usize,
        max_internal_nodes: usize,
        max_leaf_dim: usize,
        sub_tile: usize,
        all_fast_inter: bool,
    ) -> Result<Self> {
        let leaf_dim = max_leaf_dim.max(1);
        let tile_cap = sub_tile.max(1);
        let main_phi_cap = tile_cap
            .saturating_mul(num_outputs)
            .saturating_mul(n_features);
        let scratch = PerThreadScratch::try_new_with(max_threads, |_| ShapWorkerScratch {
            linear: None,
            path_dependent: None,
            interventional: None,
            interactions: Some(Box::new(InteractionScratch::new(
                num_outputs,
                n_features,
                max_depth,
                max_nq,
                max_tree_features,
                max_internal_nodes,
                leaf_dim,
                tile_cap,
                all_fast_inter,
            ))),
        })?;
        Ok(Self {
            max_threads,
            max_depth,
            max_nq: max_nq.max(1),
            max_tree_features,
            max_leaf_dim: leaf_dim,
            supports_linear: false,
            supports_path_dependent: false,
            supports_interventional: false,
            supports_interactions: true,
            inter_n_features: n_features,
            inter_num_outputs: num_outputs,
            inter_max_internal_nodes: max_internal_nodes,
            inter_main_phi_cap: main_phi_cap,
            inter_has_general_fallback: !all_fast_inter,
            scratch,
        })
    }
}

type OutChunkSlot<'a> = Mutex<Option<(usize, &'a mut [f64])>>;

#[inline]
fn take_slot<'a>(slot: &OutChunkSlot<'a>) -> Option<(usize, &'a mut [f64])> {
    match slot.lock() {
        Ok(mut guard) => guard.take(),
        Err(poisoned) => poisoned.into_inner().take(),
    }
}

#[inline]
fn set_slot<'a>(slot: &mut OutChunkSlot<'a>, val: (usize, &'a mut [f64])) {
    match slot.get_mut() {
        Ok(guard) => *guard = Some(val),
        Err(poisoned) => *poisoned.into_inner() = Some(val),
    }
}

/// Dispatches `f(row_start, out_chunk, &mut worker_scratch)` in parallel across disjoint
/// row-aligned dynamic tiles of `out` (`out.len() == n_rows * row_stride`) via an
/// `AtomicUsize`-backed work-stealing cursor with zero `unsafe` and zero heap allocations.
#[allow(clippy::too_many_arguments)]
fn parallel_rows_with_scratch<S, F>(
    pool: &ThreadPool,
    scratch: &mut PerThreadScratch<S>,
    n_rows: usize,
    row_stride: usize,
    min_grain: usize,
    min_tile_rows: usize,
    out: &mut [f64],
    f: F,
) -> Result<()>
where
    S: Send,
    F: Fn(usize, &mut [f64], &mut S) + Sync,
{
    debug_assert_eq!(out.len(), n_rows * row_stride);
    if n_rows == 0 {
        return Ok(());
    }
    let grain = min_grain.max(1);
    let max_parts = n_rows.div_ceil(grain);
    let active_threads = pool.num_threads().min(max_parts);
    if active_threads <= 1 {
        if let Some(ws) = scratch.get_mut(0) {
            f(0, out, ws);
        }
        return Ok(());
    }

    // Pick a dynamic tile targeting >= 4 tiles per worker on large batches while honoring
    // `min_tile_rows` to preserve tree-outer L1d tiling and avoid odd-stride 64B false sharing.
    let target_tile = (n_rows / active_threads.saturating_mul(4)).clamp(1, DYNAMIC_ROW_TILE_MAX);
    let tile_rows = target_tile
        .max(min_tile_rows.max(1))
        .max(n_rows.div_ceil(MAX_STACK_TILES));
    if tile_rows >= n_rows {
        if let Some(ws) = scratch.get_mut(0) {
            f(0, out, ws);
        }
        return Ok(());
    }

    let mut slots: [OutChunkSlot<'_>; MAX_STACK_TILES] =
        [const { Mutex::new(None) }; MAX_STACK_TILES];
    let mut rest = out;
    let mut row_offset = 0usize;
    let mut n_tiles = 0usize;
    while row_offset < n_rows {
        let chunk_rows = tile_rows.min(n_rows - row_offset);
        let (head, tail) = rest.split_at_mut(chunk_rows * row_stride);
        set_slot(&mut slots[n_tiles], (row_offset, head));
        row_offset += chunk_rows;
        rest = tail;
        n_tiles += 1;
    }

    scratch.for_each_dynamic(pool, n_tiles, 1, |_tid, ws, tile_range| {
        for tile_idx in tile_range {
            if let Some((start_row, chunk)) = take_slot(&slots[tile_idx]) {
                f(start_row, chunk, ws);
            }
        }
    })?;

    Ok(())
}

/// Computes an even, cache-line-friendly minimum dynamic tile height when `row_stride` is not a
/// multiple of 8 `f64`s (64 B), preventing 1-row odd-stride false sharing across threads while
/// keeping all active workers saturated.
#[inline]
fn shap_min_tile_rows(n_rows: usize, row_stride: usize, active_threads: usize) -> usize {
    if (row_stride & 7) == 0 || active_threads <= 1 {
        1
    } else if n_rows >= active_threads.saturating_mul(4) {
        4
    } else if n_rows >= active_threads.saturating_mul(2) {
        2
    } else {
        1
    }
}

/// Computes the smallest positive row multiple `align_rows = 8 / gcd(row_stride, 8)` in
/// `{1, 2, 4, 8}` such that `align_rows * row_stride` `f64`s is an exact multiple of 64 bytes
/// (`8` `f64`s), eliminating cross-core RFO false sharing across parallel interaction worker claims
/// (`P = 32, K = 1 -> row_stride = 1025 -> align_rows = 8` rows = `65,600 B`, exact 64B multiple).
#[inline]
const fn interaction_cache_line_align_rows(row_stride: usize) -> usize {
    if row_stride == 0 {
        1
    } else {
        let tz = row_stride.trailing_zeros();
        let shift = if tz < 3 { tz } else { 3 };
        8 >> shift
    }
}

/// Computes per-output sorted deduplicated active global feature lists across `trees`.
fn build_active_feats_per_output(trees: &[CompiledShapTree], num_outputs: usize) -> Vec<Vec<u32>> {
    let mut per_out = vec![Vec::<u32>::new(); num_outputs];
    for (t_idx, tree) in trees.iter().enumerate() {
        if tree.leaf_dim == 1 {
            per_out[t_idx % num_outputs].extend_from_slice(&tree.local_to_global);
        } else {
            for feats in &mut per_out {
                feats.extend_from_slice(&tree.local_to_global);
            }
        }
    }
    for feats in &mut per_out {
        feats.sort_unstable();
        feats.dedup();
    }
    per_out
}

/// Computes a balanced minimum row grain for parallel TreeSHAP dispatch from complexity-normalized
/// `work_per_row` units.
#[inline]
fn shap_min_grain(n_rows: usize, work_per_row: usize) -> usize {
    if work_per_row == 0 || n_rows.saturating_mul(work_per_row) < PARALLEL_SHAP_WORK {
        n_rows.max(1)
    } else {
        (PARALLEL_SHAP_MIN_WORKER_WORK / work_per_row).clamp(1, 64)
    }
}

/// Formats a deterministic row-attributed categorical validation error.
#[cold]
fn attach_row_context(err: ArborError, row: usize, context: &'static str) -> ArborError {
    match err {
        ArborError::InvalidData { reason, .. } => ArborError::InvalidData {
            context,
            reason: format!("at row {row}: {reason}"),
        },
        other => other,
    }
}

/// Exact Path-Dependent (`O(T * L * D^2)`) and Gauss-Legendre Quadrature Linear
/// (`O(T * L * ceil(D / 2))`) TreeSHAP explainer with pairwise SHAP interactions.
///
/// Operates directly on any ArborSum [`TreeEnsemble`] — including GBDT models, CART / Random
/// Forest / ExtraTrees / Isolation Forest models, native `.arbor` / JSON models, imported
/// LightGBM `.txt` models, and (via [`Self::from_background_cover`]) imported XGBoost `.json`
/// models lacking `TreeNodeStat` metadata.
///
/// # Guarantees
/// - **Efficiency (Local Accuracy):** `expected_values[k] + sum_j phi_{j, k}(x) == f_raw_k(x)`
///   to `< 1e-11` via bottom-up cover conservation (`C[u] = C[lc] + C[rc]`).
/// - **Exact 6-Flag Routing Parity:** Matches `TreeEnsemble::predict_*` bit-for-bit across
///   `FLAG_STRICT_LT`, `FLAG_ZERO_AS_MISSING`, `FLAG_CAT_RIGHT_BITSET`, numerical, categorical,
///   and missing (`NaN`) splits.
/// - **Zero-ULP Parallel Determinism:** `single_row == batch_1t == batch_nt` bit-for-bit across
///   `RowMajor`, `ColMajor`, and `Csr` views.
#[derive(Clone, Debug)]
pub struct TreeShapExplainer {
    n_features: usize,
    num_outputs: usize,
    leaf_vector_dim: usize,
    max_depth: usize,
    max_nq: usize,
    max_tree_features: usize,
    max_internal_nodes: usize,
    all_fast_inter: bool,
    linear_work_per_row: usize,
    pd_work_per_row: usize,
    interaction_work_per_row: usize,
    config: TreeShapConfig,
    expected_values: Vec<f64>,
    trees: Vec<CompiledShapTree>,
    active_feats_per_output: Vec<Vec<u32>>,
    beta_weights: BetaWeightTable,
    dynamic_rule: Option<DynamicGlRule>,
}

impl TreeShapExplainer {
    /// Compiles a [`TreeShapExplainer`] from any [`TreeEnsemble`] (`FlatTree` or `ObliviousTree`,
    /// scalar `V == 1` or multi-output vector-leaf `V == K >= 2`) carrying cover metadata
    /// (`TreeNodeStat` or `ObliviousLeafStat`).
    ///
    /// Returns [`ArborError::InvalidData`] if any tree in `ensemble` lacks cover metadata (such
    /// as an imported XGBoost `.json` model), guiding callers to [`Self::from_background_cover`]
    /// or [`InterventionalTreeShapExplainer::new`].
    pub fn new(ensemble: &TreeEnsemble, config: TreeShapConfig) -> Result<Self> {
        config.validate()?;
        let trees = match ensemble.tree_storage() {
            EnsembleTrees::Flat(raw_trees) => {
                let mut compiled = Vec::with_capacity(raw_trees.len());
                for (t_idx, tree) in raw_trees.iter().enumerate() {
                    compiled.push(compile_tree_from_stats(tree, t_idx, config.cover_source)?);
                }
                compiled
            }
            EnsembleTrees::Oblivious(raw_trees) => {
                let mut compiled = Vec::with_capacity(raw_trees.len());
                for (t_idx, tree) in raw_trees.iter().enumerate() {
                    compiled.push(compile_oblivious_from_stats(
                        tree,
                        t_idx,
                        config.cover_source,
                    )?);
                }
                compiled
            }
        };
        Ok(Self::from_compiled_trees(ensemble, trees, config))
    }

    /// Compiles a [`TreeShapExplainer`] using default [`TreeShapConfig`] (`Auto`: `PathDependent`
    /// for `max_depth <= 1` and `Linear` for `max_depth >= 2`; `CoverSource::Auto`, auto-detected
    /// thread count).
    pub fn from_ensemble(ensemble: &TreeEnsemble) -> Result<Self> {
        Self::new(ensemble, TreeShapConfig::default())
    }

    /// Calibrates exact empirical node covers by routing `background` through `ensemble` once
    /// (`O(M * D)` per oblivious tree), unlocking `O(T * L * ceil(D / 2))` Gauss-Legendre Linear
    /// and Path-Dependent TreeSHAP on `stats == None` / `leaf_stats == None` models (both
    /// [`FlatTree`](arborsum_core::FlatTree) and [`ObliviousTree`], scalar and vector-leaf).
    pub fn from_background_cover(
        ensemble: &TreeEnsemble,
        background: RowBlockView<'_>,
        config: TreeShapConfig,
        pool: &ThreadPool,
    ) -> Result<Self> {
        const CTX: &str = "TreeShapExplainer::from_background_cover";
        config.validate()?;
        if background.n_cols() != ensemble.n_features() {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: ensemble.n_features(),
                actual: background.n_cols(),
            });
        }
        validate_block_no_inf(background, pool, CTX)?;

        let mut compiled = Vec::with_capacity(ensemble.num_trees());

        match ensemble.tree_storage() {
            EnsembleTrees::Flat(raw_trees) => match background {
                RowBlockView::RowMajorF32(v) => {
                    let src = RowMajorSource {
                        data: v.data(),
                        n_rows: v.n_rows(),
                        n_cols: v.n_cols(),
                    };
                    count_and_compile_trees(raw_trees, &src, pool, CTX, &mut compiled)?;
                }
                RowBlockView::RowMajorF64(v) => {
                    let src = RowMajorSource {
                        data: v.data(),
                        n_rows: v.n_rows(),
                        n_cols: v.n_cols(),
                    };
                    count_and_compile_trees(raw_trees, &src, pool, CTX, &mut compiled)?;
                }
                RowBlockView::ColMajorF32(v) => {
                    count_and_compile_col_major(raw_trees, v, pool, CTX, &mut compiled)?;
                }
                RowBlockView::ColMajorF64(v) => {
                    count_and_compile_col_major(raw_trees, v, pool, CTX, &mut compiled)?;
                }
                RowBlockView::CsrF32(v) => {
                    let src = CsrSource {
                        n_rows: v.n_rows(),
                        base: v.base_offset(),
                        indptr: v.indptr(),
                        indices: v.indices(),
                        values: v.values(),
                    };
                    count_and_compile_trees(raw_trees, &src, pool, CTX, &mut compiled)?;
                }
                RowBlockView::CsrF64(v) => {
                    let src = CsrSource {
                        n_rows: v.n_rows(),
                        base: v.base_offset(),
                        indptr: v.indptr(),
                        indices: v.indices(),
                        values: v.values(),
                    };
                    count_and_compile_trees(raw_trees, &src, pool, CTX, &mut compiled)?;
                }
            },
            EnsembleTrees::Oblivious(raw_trees) => match background {
                RowBlockView::RowMajorF32(v) => {
                    let src = RowMajorSource {
                        data: v.data(),
                        n_rows: v.n_rows(),
                        n_cols: v.n_cols(),
                    };
                    count_and_compile_oblivious_trees(raw_trees, &src, pool, CTX, &mut compiled)?;
                }
                RowBlockView::RowMajorF64(v) => {
                    let src = RowMajorSource {
                        data: v.data(),
                        n_rows: v.n_rows(),
                        n_cols: v.n_cols(),
                    };
                    count_and_compile_oblivious_trees(raw_trees, &src, pool, CTX, &mut compiled)?;
                }
                RowBlockView::ColMajorF32(v) => {
                    count_and_compile_oblivious_col_major(raw_trees, v, pool, CTX, &mut compiled)?;
                }
                RowBlockView::ColMajorF64(v) => {
                    count_and_compile_oblivious_col_major(raw_trees, v, pool, CTX, &mut compiled)?;
                }
                RowBlockView::CsrF32(v) => {
                    let src = CsrSource {
                        n_rows: v.n_rows(),
                        base: v.base_offset(),
                        indptr: v.indptr(),
                        indices: v.indices(),
                        values: v.values(),
                    };
                    count_and_compile_oblivious_trees(raw_trees, &src, pool, CTX, &mut compiled)?;
                }
                RowBlockView::CsrF64(v) => {
                    let src = CsrSource {
                        n_rows: v.n_rows(),
                        base: v.base_offset(),
                        indptr: v.indptr(),
                        indices: v.indices(),
                        values: v.values(),
                    };
                    count_and_compile_oblivious_trees(raw_trees, &src, pool, CTX, &mut compiled)?;
                }
            },
        }

        Ok(Self::from_compiled_trees(ensemble, compiled, config))
    }

    fn from_compiled_trees(
        ensemble: &TreeEnsemble,
        trees: Vec<CompiledShapTree>,
        config: TreeShapConfig,
    ) -> Self {
        let num_outputs = ensemble.num_outputs();
        let leaf_vector_dim = ensemble.leaf_vector_dim() as usize;
        let mut expected_values = ensemble.base_scores().to_vec();
        let mut max_depth = 0usize;
        let mut max_tree_features = 0usize;
        let mut max_internal_nodes = 0usize;
        let mut linear_ops = 0usize;
        let mut pd_ops = 0usize;
        let mut interaction_ops = 0usize;

        for (t_idx, tree) in trees.iter().enumerate() {
            if tree.leaf_dim == 1 {
                expected_values[t_idx % num_outputs] += tree.expected_values[0];
            } else {
                for (k, &ev) in tree.expected_values.iter().enumerate() {
                    expected_values[k] += ev;
                }
            }
            if tree.max_depth > max_depth {
                max_depth = tree.max_depth;
            }
            if tree.local_to_global.len() > max_tree_features {
                max_tree_features = tree.local_to_global.len();
            }
            if tree.linear_tables.num_internal > max_internal_nodes {
                max_internal_nodes = tree.linear_tables.num_internal;
            }
            let n_nodes = tree.num_nodes();
            let tree_nq = quadrature_order_for_depth(tree.max_depth);
            let tree_lin = n_nodes
                .saturating_mul(tree_nq)
                .saturating_mul(tree.leaf_dim);
            linear_ops = linear_ops.saturating_add(tree_lin);
            pd_ops = pd_ops.saturating_add(
                n_nodes
                    .saturating_mul(tree.max_depth.max(1))
                    .saturating_mul(tree.leaf_dim),
            );
            interaction_ops = interaction_ops
                .saturating_add(tree_lin.saturating_mul(tree.local_to_global.len().max(1)));
        }

        let n_trees = trees.len();
        let linear_work_per_row = if n_trees == 0 {
            0
        } else {
            linear_ops.div_ceil(REF_LINEAR_TREE_SHAP_OPS).max(n_trees)
        };
        let pd_work_per_row = if n_trees == 0 {
            0
        } else {
            pd_ops.div_ceil(REF_LINEAR_TREE_SHAP_OPS).max(n_trees)
        };
        let interaction_work_per_row = if n_trees == 0 {
            0
        } else {
            interaction_ops
                .div_ceil(REF_LINEAR_TREE_SHAP_OPS)
                .max(n_trees.saturating_mul(max_tree_features.max(1)))
        };

        let active_feats_per_output = build_active_feats_per_output(&trees, num_outputs);
        let all_fast_inter = leaf_vector_dim == 1
            && trees.iter().all(|t| {
                t.local_to_global.is_empty()
                    || t.max_depth == 0
                    || !matches!(t.linear_tables.fast_nodes, FastLinearNodes::None)
            });
        let max_nq = quadrature_order_for_depth(max_depth);
        let dynamic_rule = if max_nq > 32 {
            Some(compute_dynamic_gl_rule(max_nq))
        } else {
            None
        };
        let beta_weights = BetaWeightTable::new(max_depth);

        Self {
            n_features: ensemble.n_features(),
            num_outputs,
            leaf_vector_dim,
            max_depth,
            max_nq,
            max_tree_features,
            max_internal_nodes,
            all_fast_inter,
            linear_work_per_row,
            pd_work_per_row,
            interaction_work_per_row,
            config,
            expected_values,
            trees,
            active_feats_per_output,
            beta_weights,
            dynamic_rule,
        }
    }

    /// Number of input features expected by the explained ensemble (`>= 1`).
    #[inline]
    pub const fn n_features(&self) -> usize {
        self.n_features
    }

    /// Number of outputs per sample (`>= 1`).
    #[inline]
    pub const fn num_outputs(&self) -> usize {
        self.num_outputs
    }

    /// Number of trees in the compiled ensemble.
    #[inline]
    pub fn num_trees(&self) -> usize {
        self.trees.len()
    }

    /// Maximum depth across all trees in the ensemble (`0` for empty or stump-only ensembles).
    #[inline]
    pub const fn max_depth(&self) -> u32 {
        self.max_depth as u32
    }

    /// Validated configuration used to build this explainer.
    #[inline]
    pub const fn config(&self) -> &TreeShapConfig {
        &self.config
    }

    /// Expected raw prediction `phi_{0, k}` per output (`len == num_outputs()`).
    #[inline]
    pub fn expected_values(&self) -> &[f64] {
        &self.expected_values
    }

    /// Resolves [`TreeShapAlgorithm::Auto`] to [`TreeShapAlgorithm::PathDependent`] for trivial
    /// depth `<= 1` ensembles and [`TreeShapAlgorithm::Linear`] for `max_depth >= 2`,
    /// while preserving explicit caller overrides.
    #[inline]
    const fn resolved_algorithm(&self) -> TreeShapAlgorithm {
        match self.config.algorithm {
            TreeShapAlgorithm::Auto => {
                if self.max_depth <= AUTO_PATH_DEPENDENT_MAX_DEPTH {
                    TreeShapAlgorithm::PathDependent
                } else {
                    TreeShapAlgorithm::Linear
                }
            }
            explicit => explicit,
        }
    }

    /// Pre-allocates a reusable [`ShapWorkspace`] sized for `max_threads` worker threads.
    pub fn allocate_workspace(&self, max_threads: usize) -> Result<ShapWorkspace> {
        match self.resolved_algorithm() {
            TreeShapAlgorithm::Auto | TreeShapAlgorithm::Linear => ShapWorkspace::new_linear(
                max_threads,
                self.max_depth,
                self.max_nq,
                self.max_tree_features,
                self.leaf_vector_dim,
            ),
            TreeShapAlgorithm::PathDependent => {
                ShapWorkspace::new_path_dependent(max_threads, self.max_depth)
            }
        }
    }

    /// Pre-allocates a reusable [`ShapWorkspace`] sized for `max_threads` worker threads for
    /// zero-allocation pairwise interaction explanations via
    /// [`Self::explain_interactions_block_with_workspace_into`] and
    /// [`Self::explain_interactions_block_seq_with_workspace_into`].
    pub fn allocate_interaction_workspace(&self, max_threads: usize) -> Result<ShapWorkspace> {
        let sub_tile = interaction_tile_rows(self.num_outputs, self.n_features);
        ShapWorkspace::new_interactions(
            max_threads,
            self.num_outputs,
            self.n_features,
            self.max_depth,
            self.max_nq,
            self.max_tree_features,
            self.max_internal_nodes,
            self.leaf_vector_dim,
            sub_tile,
            self.all_fast_inter,
        )
    }

    /// Single-row zero-allocation TreeSHAP explanation for an `f32` row into `out`
    /// (`len == num_outputs() * (n_features() + 1)`).
    pub fn explain_row_f32_into(&self, row: &[f32], out: &mut [f64]) -> Result<()> {
        const CTX: &str = "TreeShapExplainer::explain_row_f32_into";
        validate_single_row_no_inf(row, self.n_features, CTX)?;
        self.validate_single_out_len(out.len(), CTX)?;
        self.explain_single_row_no_alloc(row, out)
    }

    /// Single-row zero-allocation TreeSHAP explanation for an `f64` row into `out`
    /// (`len == num_outputs() * (n_features() + 1)`).
    pub fn explain_row_f64_into(&self, row: &[f64], out: &mut [f64]) -> Result<()> {
        const CTX: &str = "TreeShapExplainer::explain_row_f64_into";
        validate_single_row_no_inf(row, self.n_features, CTX)?;
        self.validate_single_out_len(out.len(), CTX)?;
        self.explain_single_row_no_alloc(row, out)
    }

    /// Single-row convenience wrapper returning `Vec<f64>` of length
    /// `num_outputs() * (n_features() + 1)`.
    pub fn explain_row_f32(&self, row: &[f32]) -> Result<Vec<f64>> {
        let len = ShapOutputLayout {
            n_rows: 1,
            n_features: self.n_features,
        }
        .checked_multi_output_buffer_len(self.num_outputs)?;
        let mut out = vec![0.0_f64; len];
        self.explain_row_f32_into(row, &mut out)?;
        Ok(out)
    }

    /// Single-row convenience wrapper returning `Vec<f64>` of length
    /// `num_outputs() * (n_features() + 1)`.
    pub fn explain_row_f64(&self, row: &[f64]) -> Result<Vec<f64>> {
        let len = ShapOutputLayout {
            n_rows: 1,
            n_features: self.n_features,
        }
        .checked_multi_output_buffer_len(self.num_outputs)?;
        let mut out = vec![0.0_f64; len];
        self.explain_row_f64_into(row, &mut out)?;
        Ok(out)
    }

    /// Strictly zero-heap-allocation parallel batch TreeSHAP explanation using a pre-allocated
    /// [`ShapWorkspace`] and [`ThreadPool`].
    ///
    /// Guarantees `0`-ULP bit identity across `single_row == batch_1t == batch_nt` and across
    /// `RowMajor`, `ColMajor`, and `Csr` input views.
    pub fn explain_block_with_workspace_into(
        &self,
        view: RowBlockView<'_>,
        out: &mut [f64],
        workspace: &mut ShapWorkspace,
        pool: &ThreadPool,
    ) -> Result<()> {
        const CTX: &str = "TreeShapExplainer::explain_block_with_workspace_into";
        self.validate_batch_shapes(view.n_rows(), view.n_cols(), out.len(), CTX)?;
        self.validate_workspace(workspace, pool.num_threads(), CTX)?;

        match view {
            RowBlockView::RowMajorF32(v) => {
                let src = RowMajorSource {
                    data: v.data(),
                    n_rows: v.n_rows(),
                    n_cols: v.n_cols(),
                };
                self.eval_matrix_with_workspace(&src, out, workspace, pool, CTX)
            }
            RowBlockView::RowMajorF64(v) => {
                let src = RowMajorSource {
                    data: v.data(),
                    n_rows: v.n_rows(),
                    n_cols: v.n_cols(),
                };
                self.eval_matrix_with_workspace(&src, out, workspace, pool, CTX)
            }
            RowBlockView::ColMajorF32(v) => {
                self.eval_col_major_with_workspace(v, out, workspace, pool, CTX)
            }
            RowBlockView::ColMajorF64(v) => {
                self.eval_col_major_with_workspace(v, out, workspace, pool, CTX)
            }
            RowBlockView::CsrF32(v) => {
                let src = CsrSource {
                    n_rows: v.n_rows(),
                    base: v.base_offset(),
                    indptr: v.indptr(),
                    indices: v.indices(),
                    values: v.values(),
                };
                self.eval_matrix_with_workspace(&src, out, workspace, pool, CTX)
            }
            RowBlockView::CsrF64(v) => {
                let src = CsrSource {
                    n_rows: v.n_rows(),
                    base: v.base_offset(),
                    indptr: v.indptr(),
                    indices: v.indices(),
                    values: v.values(),
                };
                self.eval_matrix_with_workspace(&src, out, workspace, pool, CTX)
            }
        }
    }

    /// Parallel batch TreeSHAP explanation into caller-supplied `out`, allocating a temporary
    /// [`ShapWorkspace`] once for `pool.num_threads()`.
    pub fn explain_block_into(
        &self,
        view: RowBlockView<'_>,
        out: &mut [f64],
        pool: &ThreadPool,
    ) -> Result<()> {
        let mut workspace = self.allocate_workspace(pool.num_threads())?;
        self.explain_block_with_workspace_into(view, out, &mut workspace, pool)
    }

    /// Allocates and returns batch SHAP attributions of length
    /// `view.n_rows() * num_outputs() * (n_features() + 1)` using `config().parallelism`.
    pub fn explain_block(&self, view: RowBlockView<'_>) -> Result<Vec<f64>> {
        let out_len = ShapOutputLayout {
            n_rows: view.n_rows(),
            n_features: self.n_features,
        }
        .checked_multi_output_buffer_len(self.num_outputs)?;
        if view.n_cols() != self.n_features {
            return Err(ArborError::ShapeMismatch {
                context: "TreeShapExplainer::explain_block",
                expected: self.n_features,
                actual: view.n_cols(),
            });
        }
        let pool = ThreadPool::from_config(&self.config.parallelism)?;
        let mut out = vec![0.0_f64; out_len];
        self.explain_block_into(view, &mut out, &pool)?;
        Ok(out)
    }

    /// Convenience wrapper explaining a row-major `f32` matrix view.
    pub fn explain_row_major_f32(&self, view: RowMajorView<'_, f32>) -> Result<Vec<f64>> {
        self.explain_block(RowBlockView::RowMajorF32(view))
    }

    /// Returns `true` iff every non-stump tree uses pre-flattened [`FastLinearNodes`] within the
    /// stack-local zero-heap inline scratch caps (`max_internal_nodes <= 128`, `max_nq <= 8`, and
    /// `sub_tile * num_outputs * n_features <= INTER_INLINE_MAIN_CAP`).
    #[inline]
    const fn can_use_fast_interaction_inline(&self, sub_tile: usize) -> bool {
        self.all_fast_inter
            && self.max_internal_nodes <= INTER_INLINE_INTERNAL_CAP
            && self.max_nq <= 8
            && sub_tile
                .saturating_mul(self.num_outputs)
                .saturating_mul(self.n_features)
                <= INTER_INLINE_MAIN_CAP
    }

    /// Exact conditioned Linear TreeSHAP pairwise interaction values for a single `f32` row
    /// written into `out` (`len == num_outputs() * (n_features() * n_features() + 1)`).
    pub fn explain_interactions_row_f32_into(&self, row: &[f32], out: &mut [f64]) -> Result<()> {
        const CTX: &str = "TreeShapExplainer::explain_interactions_row_f32_into";
        validate_single_row_no_inf(row, self.n_features, CTX)?;
        let expected_len = ShapInteractionLayout {
            n_rows: 1,
            n_features: self.n_features,
            num_outputs: self.num_outputs,
        }
        .checked_buffer_len()?;
        if out.len() != expected_len {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: expected_len,
                actual: out.len(),
            });
        }
        if self.can_use_fast_interaction_inline(1) {
            if self.max_nq <= 4 {
                let mut scratch = FastInteractionInlineScratch::<INTER_INLINE_PCACHE_NQ4>::new();
                eval_row_interactions_fast_inline(
                    &self.trees,
                    &self.expected_values,
                    &self.active_feats_per_output,
                    self.n_features,
                    row,
                    &mut scratch,
                    out,
                );
            } else {
                let mut scratch = FastInteractionInlineScratch::<INTER_INLINE_PCACHE_NQ8>::new();
                eval_row_interactions_fast_inline(
                    &self.trees,
                    &self.expected_values,
                    &self.active_feats_per_output,
                    self.n_features,
                    row,
                    &mut scratch,
                    out,
                );
            }
            return Ok(());
        }
        let mut scratch = InteractionScratch::new(
            self.num_outputs,
            self.n_features,
            self.max_depth,
            self.max_nq,
            self.max_tree_features,
            self.max_internal_nodes,
            self.leaf_vector_dim,
            1,
            self.all_fast_inter,
        );
        eval_row_interactions(
            &self.trees,
            &self.expected_values,
            &self.active_feats_per_output,
            self.n_features,
            self.dynamic_rule.as_ref(),
            row,
            &mut scratch,
            out,
        )
    }

    /// Exact conditioned Linear TreeSHAP pairwise interaction values for a single `f64` row
    /// written into `out` (`len == num_outputs() * (n_features() * n_features() + 1)`).
    pub fn explain_interactions_row_f64_into(&self, row: &[f64], out: &mut [f64]) -> Result<()> {
        const CTX: &str = "TreeShapExplainer::explain_interactions_row_f64_into";
        validate_single_row_no_inf(row, self.n_features, CTX)?;
        let expected_len = ShapInteractionLayout {
            n_rows: 1,
            n_features: self.n_features,
            num_outputs: self.num_outputs,
        }
        .checked_buffer_len()?;
        if out.len() != expected_len {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: expected_len,
                actual: out.len(),
            });
        }
        if self.can_use_fast_interaction_inline(1) {
            if self.max_nq <= 4 {
                let mut scratch = FastInteractionInlineScratch::<INTER_INLINE_PCACHE_NQ4>::new();
                eval_row_interactions_fast_inline(
                    &self.trees,
                    &self.expected_values,
                    &self.active_feats_per_output,
                    self.n_features,
                    row,
                    &mut scratch,
                    out,
                );
            } else {
                let mut scratch = FastInteractionInlineScratch::<INTER_INLINE_PCACHE_NQ8>::new();
                eval_row_interactions_fast_inline(
                    &self.trees,
                    &self.expected_values,
                    &self.active_feats_per_output,
                    self.n_features,
                    row,
                    &mut scratch,
                    out,
                );
            }
            return Ok(());
        }
        let mut scratch = InteractionScratch::new(
            self.num_outputs,
            self.n_features,
            self.max_depth,
            self.max_nq,
            self.max_tree_features,
            self.max_internal_nodes,
            self.leaf_vector_dim,
            1,
            self.all_fast_inter,
        );
        eval_row_interactions(
            &self.trees,
            &self.expected_values,
            &self.active_feats_per_output,
            self.n_features,
            self.dynamic_rule.as_ref(),
            row,
            &mut scratch,
            out,
        )
    }

    /// Exact sequential zero-thread-pool, **strictly zero-heap-allocation** conditioned Linear
    /// TreeSHAP pairwise interaction values for a batch matrix written into `out`
    /// (`len == view.n_rows() * num_outputs() * (n_features()^2 + 1)`) using a pre-allocated
    /// interaction [`ShapWorkspace`] from [`Self::allocate_interaction_workspace`].
    pub fn explain_interactions_block_seq_with_workspace_into(
        &self,
        view: RowBlockView<'_>,
        out: &mut [f64],
        workspace: &mut ShapWorkspace,
    ) -> Result<()> {
        const CTX: &str = "TreeShapExplainer::explain_interactions_block_seq_with_workspace_into";
        self.validate_interaction_batch_shapes(view.n_rows(), view.n_cols(), out.len(), CTX)?;
        self.validate_interaction_workspace(workspace, 1, CTX)?;

        match view {
            RowBlockView::RowMajorF32(v) => {
                let src = RowMajorSource {
                    data: v.data(),
                    n_rows: v.n_rows(),
                    n_cols: v.n_cols(),
                };
                self.eval_interactions_matrix_seq_with_workspace(&src, out, workspace, CTX)
            }
            RowBlockView::RowMajorF64(v) => {
                let src = RowMajorSource {
                    data: v.data(),
                    n_rows: v.n_rows(),
                    n_cols: v.n_cols(),
                };
                self.eval_interactions_matrix_seq_with_workspace(&src, out, workspace, CTX)
            }
            RowBlockView::ColMajorF32(v) => {
                self.eval_interactions_col_major_seq_with_workspace(v, out, workspace, CTX)
            }
            RowBlockView::ColMajorF64(v) => {
                self.eval_interactions_col_major_seq_with_workspace(v, out, workspace, CTX)
            }
            RowBlockView::CsrF32(v) => {
                let src = CsrSource {
                    n_rows: v.n_rows(),
                    base: v.base_offset(),
                    indptr: v.indptr(),
                    indices: v.indices(),
                    values: v.values(),
                };
                self.eval_interactions_matrix_seq_with_workspace(&src, out, workspace, CTX)
            }
            RowBlockView::CsrF64(v) => {
                let src = CsrSource {
                    n_rows: v.n_rows(),
                    base: v.base_offset(),
                    indptr: v.indptr(),
                    indices: v.indices(),
                    values: v.values(),
                };
                self.eval_interactions_matrix_seq_with_workspace(&src, out, workspace, CTX)
            }
        }
    }

    /// Strictly zero-heap-allocation parallel batch conditioned Linear TreeSHAP pairwise
    /// interaction values written into `out`
    /// (`len == view.n_rows() * num_outputs() * (n_features()^2 + 1)`) using a pre-allocated
    /// interaction [`ShapWorkspace`] from [`Self::allocate_interaction_workspace`] and
    /// [`ThreadPool`].
    ///
    /// Guarantees `0`-ULP bit identity across `single_row == seq == batch_1t == batch_nt` and
    /// across all 6 `RowBlockView` layouts.
    pub fn explain_interactions_block_with_workspace_into(
        &self,
        view: RowBlockView<'_>,
        out: &mut [f64],
        workspace: &mut ShapWorkspace,
        pool: &ThreadPool,
    ) -> Result<()> {
        const CTX: &str = "TreeShapExplainer::explain_interactions_block_with_workspace_into";
        self.validate_interaction_batch_shapes(view.n_rows(), view.n_cols(), out.len(), CTX)?;
        self.validate_interaction_workspace(workspace, pool.num_threads(), CTX)?;

        match view {
            RowBlockView::RowMajorF32(v) => {
                let src = RowMajorSource {
                    data: v.data(),
                    n_rows: v.n_rows(),
                    n_cols: v.n_cols(),
                };
                self.eval_interactions_matrix_with_workspace(&src, out, workspace, pool, CTX)
            }
            RowBlockView::RowMajorF64(v) => {
                let src = RowMajorSource {
                    data: v.data(),
                    n_rows: v.n_rows(),
                    n_cols: v.n_cols(),
                };
                self.eval_interactions_matrix_with_workspace(&src, out, workspace, pool, CTX)
            }
            RowBlockView::ColMajorF32(v) => {
                self.eval_interactions_col_major_with_workspace(v, out, workspace, pool, CTX)
            }
            RowBlockView::ColMajorF64(v) => {
                self.eval_interactions_col_major_with_workspace(v, out, workspace, pool, CTX)
            }
            RowBlockView::CsrF32(v) => {
                let src = CsrSource {
                    n_rows: v.n_rows(),
                    base: v.base_offset(),
                    indptr: v.indptr(),
                    indices: v.indices(),
                    values: v.values(),
                };
                self.eval_interactions_matrix_with_workspace(&src, out, workspace, pool, CTX)
            }
            RowBlockView::CsrF64(v) => {
                let src = CsrSource {
                    n_rows: v.n_rows(),
                    base: v.base_offset(),
                    indptr: v.indptr(),
                    indices: v.indices(),
                    values: v.values(),
                };
                self.eval_interactions_matrix_with_workspace(&src, out, workspace, pool, CTX)
            }
        }
    }

    /// Exact sequential zero-thread-pool conditioned Linear TreeSHAP pairwise interaction values
    /// for a batch matrix written into `out`
    /// (`len == view.n_rows() * num_outputs() * (n_features()^2 + 1)`) with zero per-row heap
    /// allocations and `0`-ULP parity with [`Self::explain_interactions_block_into`].
    pub fn explain_interactions_block_seq_into(
        &self,
        view: RowBlockView<'_>,
        out: &mut [f64],
    ) -> Result<()> {
        const CTX: &str = "TreeShapExplainer::explain_interactions_block_seq_into";
        self.validate_interaction_batch_shapes(view.n_rows(), view.n_cols(), out.len(), CTX)?;

        match view {
            RowBlockView::RowMajorF32(v) => {
                let src = RowMajorSource {
                    data: v.data(),
                    n_rows: v.n_rows(),
                    n_cols: v.n_cols(),
                };
                self.eval_interactions_matrix_seq(&src, out, CTX)
            }
            RowBlockView::RowMajorF64(v) => {
                let src = RowMajorSource {
                    data: v.data(),
                    n_rows: v.n_rows(),
                    n_cols: v.n_cols(),
                };
                self.eval_interactions_matrix_seq(&src, out, CTX)
            }
            RowBlockView::ColMajorF32(v) => self.eval_interactions_col_major_seq(v, out, CTX),
            RowBlockView::ColMajorF64(v) => self.eval_interactions_col_major_seq(v, out, CTX),
            RowBlockView::CsrF32(v) => {
                let src = CsrSource {
                    n_rows: v.n_rows(),
                    base: v.base_offset(),
                    indptr: v.indptr(),
                    indices: v.indices(),
                    values: v.values(),
                };
                self.eval_interactions_matrix_seq(&src, out, CTX)
            }
            RowBlockView::CsrF64(v) => {
                let src = CsrSource {
                    n_rows: v.n_rows(),
                    base: v.base_offset(),
                    indptr: v.indptr(),
                    indices: v.indices(),
                    values: v.values(),
                };
                self.eval_interactions_matrix_seq(&src, out, CTX)
            }
        }
    }

    /// Exact conditioned Linear TreeSHAP pairwise interaction values for a batch matrix written
    /// into `out` (`len == view.n_rows() * num_outputs() * (n_features()^2 + 1)`) with zero
    /// per-row heap allocations (and zero heap allocations altogether on the bounded fast inline
    /// path).
    pub fn explain_interactions_block_into(
        &self,
        view: RowBlockView<'_>,
        out: &mut [f64],
        pool: &ThreadPool,
    ) -> Result<()> {
        const CTX: &str = "TreeShapExplainer::explain_interactions_block_into";
        self.validate_interaction_batch_shapes(view.n_rows(), view.n_cols(), out.len(), CTX)?;

        match view {
            RowBlockView::RowMajorF32(v) => {
                let src = RowMajorSource {
                    data: v.data(),
                    n_rows: v.n_rows(),
                    n_cols: v.n_cols(),
                };
                self.eval_interactions_matrix(&src, out, pool, CTX)
            }
            RowBlockView::RowMajorF64(v) => {
                let src = RowMajorSource {
                    data: v.data(),
                    n_rows: v.n_rows(),
                    n_cols: v.n_cols(),
                };
                self.eval_interactions_matrix(&src, out, pool, CTX)
            }
            RowBlockView::ColMajorF32(v) => self.eval_interactions_col_major(v, out, pool, CTX),
            RowBlockView::ColMajorF64(v) => self.eval_interactions_col_major(v, out, pool, CTX),
            RowBlockView::CsrF32(v) => {
                let src = CsrSource {
                    n_rows: v.n_rows(),
                    base: v.base_offset(),
                    indptr: v.indptr(),
                    indices: v.indices(),
                    values: v.values(),
                };
                self.eval_interactions_matrix(&src, out, pool, CTX)
            }
            RowBlockView::CsrF64(v) => {
                let src = CsrSource {
                    n_rows: v.n_rows(),
                    base: v.base_offset(),
                    indptr: v.indptr(),
                    indices: v.indices(),
                    values: v.values(),
                };
                self.eval_interactions_matrix(&src, out, pool, CTX)
            }
        }
    }

    /// Allocates and returns batch SHAP pairwise interaction matrices of length
    /// `view.n_rows() * num_outputs() * (n_features()^2 + 1)` using `config().parallelism`.
    pub fn explain_interactions_block(&self, view: RowBlockView<'_>) -> Result<Vec<f64>> {
        if view.n_cols() != self.n_features {
            return Err(ArborError::ShapeMismatch {
                context: "TreeShapExplainer::explain_interactions_block",
                expected: self.n_features,
                actual: view.n_cols(),
            });
        }
        let expected_len = ShapInteractionLayout {
            n_rows: view.n_rows(),
            n_features: self.n_features,
            num_outputs: self.num_outputs,
        }
        .checked_buffer_len()?;
        let pool = ThreadPool::from_config(&self.config.parallelism)?;
        let mut out = vec![0.0_f64; expected_len];
        self.explain_interactions_block_into(view, &mut out, &pool)?;
        Ok(out)
    }

    fn validate_single_out_len(&self, out_len: usize, context: &'static str) -> Result<()> {
        let expected = ShapOutputLayout {
            n_rows: 1,
            n_features: self.n_features,
        }
        .checked_multi_output_buffer_len(self.num_outputs)?;
        if out_len != expected {
            return Err(ArborError::ShapeMismatch {
                context,
                expected,
                actual: out_len,
            });
        }
        Ok(())
    }

    fn validate_interaction_batch_shapes(
        &self,
        n_rows: usize,
        n_cols: usize,
        out_len: usize,
        context: &'static str,
    ) -> Result<()> {
        if n_cols != self.n_features {
            return Err(ArborError::ShapeMismatch {
                context,
                expected: self.n_features,
                actual: n_cols,
            });
        }
        let expected_len = ShapInteractionLayout {
            n_rows,
            n_features: self.n_features,
            num_outputs: self.num_outputs,
        }
        .checked_buffer_len()?;
        if out_len != expected_len {
            return Err(ArborError::ShapeMismatch {
                context,
                expected: expected_len,
                actual: out_len,
            });
        }
        Ok(())
    }

    fn validate_interaction_workspace(
        &self,
        workspace: &ShapWorkspace,
        required_threads: usize,
        context: &'static str,
    ) -> Result<()> {
        if workspace.max_threads < required_threads {
            return Err(ArborError::ShapeMismatch {
                context,
                expected: required_threads,
                actual: workspace.max_threads,
            });
        }
        if !workspace.supports_interactions {
            return Err(ArborError::InvalidData {
                context,
                reason: "workspace was not allocated for TreeSHAP interactions (use TreeShapExplainer::allocate_interaction_workspace)"
                    .to_string(),
            });
        }
        let sub_tile = interaction_tile_rows(self.num_outputs, self.n_features);
        let req_main_phi = sub_tile
            .saturating_mul(self.num_outputs)
            .saturating_mul(self.n_features);
        if workspace.inter_n_features != self.n_features
            || workspace.inter_num_outputs != self.num_outputs
            || workspace.inter_main_phi_cap < req_main_phi
            || workspace.max_depth < self.max_depth
            || workspace.max_nq < self.max_nq
            || workspace.max_tree_features < self.max_tree_features
            || workspace.inter_max_internal_nodes < self.max_internal_nodes
            || workspace.max_leaf_dim < self.leaf_vector_dim
            || (!workspace.inter_has_general_fallback && !self.all_fast_inter)
        {
            return Err(ArborError::InvalidData {
                context,
                reason: format!(
                    "interaction workspace capacity (n_features={}, num_outputs={}, main_phi_cap={}, max_depth={}, max_nq={}, max_tree_features={}, max_internal_nodes={}, max_leaf_dim={}, general_fallback={}) is incompatible with explainer ({}, {}, {}, {}, {}, {}, {}, {}, {})",
                    workspace.inter_n_features,
                    workspace.inter_num_outputs,
                    workspace.inter_main_phi_cap,
                    workspace.max_depth,
                    workspace.max_nq,
                    workspace.max_tree_features,
                    workspace.inter_max_internal_nodes,
                    workspace.max_leaf_dim,
                    workspace.inter_has_general_fallback,
                    self.n_features,
                    self.num_outputs,
                    req_main_phi,
                    self.max_depth,
                    self.max_nq,
                    self.max_tree_features,
                    self.max_internal_nodes,
                    self.leaf_vector_dim,
                    !self.all_fast_inter,
                ),
            });
        }
        Ok(())
    }

    fn validate_batch_shapes(
        &self,
        n_rows: usize,
        n_cols: usize,
        out_len: usize,
        context: &'static str,
    ) -> Result<()> {
        if n_cols != self.n_features {
            return Err(ArborError::ShapeMismatch {
                context,
                expected: self.n_features,
                actual: n_cols,
            });
        }
        let expected_out = ShapOutputLayout {
            n_rows,
            n_features: self.n_features,
        }
        .checked_multi_output_buffer_len(self.num_outputs)?;
        if out_len != expected_out {
            return Err(ArborError::ShapeMismatch {
                context,
                expected: expected_out,
                actual: out_len,
            });
        }
        Ok(())
    }

    fn validate_workspace(
        &self,
        workspace: &ShapWorkspace,
        pool_threads: usize,
        context: &'static str,
    ) -> Result<()> {
        if workspace.max_threads < pool_threads {
            return Err(ArborError::ShapeMismatch {
                context,
                expected: pool_threads,
                actual: workspace.max_threads,
            });
        }
        match self.resolved_algorithm() {
            TreeShapAlgorithm::Auto | TreeShapAlgorithm::Linear => {
                if !workspace.supports_linear {
                    return Err(ArborError::InvalidData {
                        context,
                        reason: "workspace was not allocated for Linear TreeSHAP".to_string(),
                    });
                }
                if workspace.max_depth < self.max_depth
                    || workspace.max_nq < self.max_nq
                    || workspace.max_tree_features < self.max_tree_features
                    || workspace.max_leaf_dim < self.leaf_vector_dim
                {
                    return Err(ArborError::InvalidData {
                        context,
                        reason: format!(
                            "workspace capacity (max_depth={}, max_nq={}, max_tree_features={}, max_leaf_dim={}) is smaller than explainer requirements ({}, {}, {}, {})",
                            workspace.max_depth,
                            workspace.max_nq,
                            workspace.max_tree_features,
                            workspace.max_leaf_dim,
                            self.max_depth,
                            self.max_nq,
                            self.max_tree_features,
                            self.leaf_vector_dim
                        ),
                    });
                }
            }
            TreeShapAlgorithm::PathDependent => {
                if !workspace.supports_path_dependent {
                    return Err(ArborError::InvalidData {
                        context,
                        reason: "workspace was not allocated for Path-Dependent TreeSHAP"
                            .to_string(),
                    });
                }
                if workspace.max_depth < self.max_depth {
                    return Err(ArborError::InvalidData {
                        context,
                        reason: format!(
                            "workspace max_depth ({}) is smaller than explainer max_depth ({})",
                            workspace.max_depth, self.max_depth
                        ),
                    });
                }
            }
        }
        Ok(())
    }

    #[inline]
    fn init_row_out(&self, out_row: &mut [f64]) {
        let stride = self.n_features + 1;
        out_row.fill(0.0);
        for (k, &ev) in self.expected_values.iter().enumerate() {
            out_row[k * stride + self.n_features] = ev;
        }
    }

    fn explain_single_row_no_alloc<R: RowHandle>(&self, row: R, out_row: &mut [f64]) -> Result<()> {
        self.init_row_out(out_row);
        if self.trees.is_empty() {
            return Ok(());
        }
        let stride = self.n_features + 1;
        let is_vector = self.leaf_vector_dim > 1;
        match self.resolved_algorithm() {
            TreeShapAlgorithm::Auto | TreeShapAlgorithm::Linear => {
                if !is_vector {
                    if self.max_depth <= LINEAR_STACK_MAX_DEPTH
                        && self.max_nq <= LINEAR_STACK_MAX_NQ
                        && self.max_tree_features <= LINEAR_STACK_MAX_FEATS
                    {
                        const BUF_LEN: usize = (LINEAR_STACK_MAX_DEPTH + 1) * LINEAR_STACK_MAX_NQ;
                        let mut p_buf = [0.0_f64; BUF_LEN];
                        let mut b_buf = [0.0_f64; BUF_LEN];
                        let mut feat_o = [true; LINEAR_STACK_MAX_FEATS];
                        let mut stack = [LinearStackFrame::EMPTY; LINEAR_STACK_MAX_DEPTH + 1];
                        let mut sref = LinearScratchRef {
                            stride: self.max_nq.max(1),
                            p_buf: &mut p_buf,
                            b_buf: &mut b_buf,
                            b_aux: &mut [],
                            phi_local: &mut [],
                            feat_o: &mut feat_o,
                            stack: &mut stack,
                        };
                        for (t_idx, tree) in self.trees.iter().enumerate() {
                            let k = t_idx % self.num_outputs;
                            let phi = &mut out_row[k * stride..k * stride + self.n_features];
                            eval_tree_linear_ref(
                                tree,
                                row,
                                self.dynamic_rule.as_ref(),
                                &mut sref,
                                phi,
                            )?;
                        }
                    } else {
                        let mut scratch = LinearScratch::new(
                            self.max_depth,
                            self.max_nq,
                            self.max_tree_features,
                            1,
                        );
                        let mut sref = scratch.as_ref_mut();
                        for (t_idx, tree) in self.trees.iter().enumerate() {
                            let k = t_idx % self.num_outputs;
                            let phi = &mut out_row[k * stride..k * stride + self.n_features];
                            eval_tree_linear_ref(
                                tree,
                                row,
                                self.dynamic_rule.as_ref(),
                                &mut sref,
                                phi,
                            )?;
                        }
                    }
                } else if self.max_depth <= LINEAR_VEC_STACK_MAX_DEPTH
                    && self.max_nq <= LINEAR_VEC_STACK_MAX_NQ
                    && self.leaf_vector_dim <= LINEAR_VEC_STACK_MAX_DIM
                    && self.max_tree_features <= LINEAR_VEC_STACK_MAX_FEATS
                {
                    const B_AUX_LEN: usize = (LINEAR_VEC_STACK_MAX_DEPTH + 2)
                        * LINEAR_VEC_STACK_MAX_NQ
                        * LINEAR_VEC_STACK_MAX_DIM;
                    const PHI_LOCAL_LEN: usize =
                        LINEAR_VEC_STACK_MAX_FEATS * LINEAR_VEC_STACK_MAX_DIM;
                    let mut b_aux = [0.0_f64; B_AUX_LEN];
                    let mut phi_local = [0.0_f64; PHI_LOCAL_LEN];
                    let mut feat_o = [true; LINEAR_VEC_STACK_MAX_FEATS];
                    let mut sref = LinearScratchRef {
                        stride: self.max_nq.max(1),
                        p_buf: &mut [],
                        b_buf: &mut [],
                        b_aux: &mut b_aux,
                        phi_local: &mut phi_local,
                        feat_o: &mut feat_o,
                        stack: &mut [],
                    };
                    for tree in &self.trees {
                        eval_tree_linear_vec_ref(
                            tree,
                            row,
                            self.dynamic_rule.as_ref(),
                            &mut sref,
                            stride,
                            out_row,
                        )?;
                    }
                } else {
                    let mut scratch = LinearScratch::new(
                        self.max_depth,
                        self.max_nq,
                        self.max_tree_features,
                        self.leaf_vector_dim,
                    );
                    let mut sref = scratch.as_ref_mut();
                    for tree in &self.trees {
                        eval_tree_linear_vec_ref(
                            tree,
                            row,
                            self.dynamic_rule.as_ref(),
                            &mut sref,
                            stride,
                            out_row,
                        )?;
                    }
                }
            }
            TreeShapAlgorithm::PathDependent => {
                if self.max_depth <= PD_STACK_MAX_DEPTH {
                    const FRAMES: usize = PD_STACK_MAX_DEPTH + 1;
                    let mut coeffs = [0.0_f64; FRAMES * FRAMES];
                    let mut feats = [0u32; FRAMES * PD_STACK_MAX_DEPTH];
                    let mut z_vals = [0.0_f64; FRAMES * PD_STACK_MAX_DEPTH];
                    let mut o_vals = [false; FRAMES * PD_STACK_MAX_DEPTH];
                    let mut m_lens = [0usize; FRAMES];
                    let mut q_tmp = [0.0_f64; FRAMES];
                    let mut stack = [PdStackEntry::EMPTY; FRAMES];
                    let mut sref = PdScratchRef {
                        coeff_stride: self.max_depth + 1,
                        feat_stride: self.max_depth.max(1),
                        coeffs: &mut coeffs,
                        feats: &mut feats,
                        z_vals: &mut z_vals,
                        o_vals: &mut o_vals,
                        m_lens: &mut m_lens,
                        q_tmp: &mut q_tmp,
                        stack: &mut stack,
                    };
                    if !is_vector {
                        for (t_idx, tree) in self.trees.iter().enumerate() {
                            let k = t_idx % self.num_outputs;
                            let phi = &mut out_row[k * stride..k * stride + self.n_features];
                            eval_tree_path_dependent_ref(
                                tree,
                                row,
                                &self.beta_weights,
                                &mut sref,
                                phi,
                            )?;
                        }
                    } else {
                        for tree in &self.trees {
                            eval_tree_path_dependent_vec_ref(
                                tree,
                                row,
                                &self.beta_weights,
                                &mut sref,
                                stride,
                                out_row,
                            )?;
                        }
                    }
                } else {
                    let mut scratch = PathDependentScratch::new(self.max_depth);
                    let mut sref = scratch.as_ref_mut();
                    if !is_vector {
                        for (t_idx, tree) in self.trees.iter().enumerate() {
                            let k = t_idx % self.num_outputs;
                            let phi = &mut out_row[k * stride..k * stride + self.n_features];
                            eval_tree_path_dependent_ref(
                                tree,
                                row,
                                &self.beta_weights,
                                &mut sref,
                                phi,
                            )?;
                        }
                    } else {
                        for tree in &self.trees {
                            eval_tree_path_dependent_vec_ref(
                                tree,
                                row,
                                &self.beta_weights,
                                &mut sref,
                                stride,
                                out_row,
                            )?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn eval_col_major_with_workspace<T: ShapFloat>(
        &self,
        view: ColMajorView<'_, T>,
        out: &mut [f64],
        workspace: &mut ShapWorkspace,
        pool: &ThreadPool,
        context: &'static str,
    ) -> Result<()> {
        if let Some(data) = view.contiguous_data() {
            let src = ColMajorContigSource {
                data,
                n_rows: view.n_rows(),
                n_cols: view.n_cols(),
            };
            self.eval_matrix_with_workspace(&src, out, workspace, pool, context)
        } else {
            let src = ColMajorStridedSource { view };
            self.eval_matrix_with_workspace(&src, out, workspace, pool, context)
        }
    }

    fn eval_single_row_with_worker_scratch<R: RowHandle>(
        &self,
        row: R,
        out_row: &mut [f64],
        ws: &mut ShapWorkerScratch,
    ) -> Result<()> {
        self.init_row_out(out_row);
        if self.trees.is_empty() {
            return Ok(());
        }
        let stride = self.n_features + 1;
        let is_vector = self.leaf_vector_dim > 1;
        match self.resolved_algorithm() {
            TreeShapAlgorithm::Auto | TreeShapAlgorithm::Linear => {
                let Some(lin_scratch) = ws.linear.as_mut() else {
                    return Err(ArborError::InvalidData {
                        context: "TreeShapExplainer::eval_single_row_with_worker_scratch",
                        reason: "workspace missing linear scratch".to_string(),
                    });
                };
                let mut sref = lin_scratch.as_ref_mut();
                if !is_vector {
                    for (t_idx, tree) in self.trees.iter().enumerate() {
                        let k = t_idx % self.num_outputs;
                        let phi = &mut out_row[k * stride..k * stride + self.n_features];
                        eval_tree_linear_ref(
                            tree,
                            row,
                            self.dynamic_rule.as_ref(),
                            &mut sref,
                            phi,
                        )?;
                    }
                } else {
                    for tree in &self.trees {
                        eval_tree_linear_vec_ref(
                            tree,
                            row,
                            self.dynamic_rule.as_ref(),
                            &mut sref,
                            stride,
                            out_row,
                        )?;
                    }
                }
            }
            TreeShapAlgorithm::PathDependent => {
                let Some(pd_scratch) = ws.path_dependent.as_mut() else {
                    return Err(ArborError::InvalidData {
                        context: "TreeShapExplainer::eval_single_row_with_worker_scratch",
                        reason: "workspace missing path-dependent scratch".to_string(),
                    });
                };
                let mut sref = pd_scratch.as_ref_mut();
                if !is_vector {
                    for (t_idx, tree) in self.trees.iter().enumerate() {
                        let k = t_idx % self.num_outputs;
                        let phi = &mut out_row[k * stride..k * stride + self.n_features];
                        eval_tree_path_dependent_ref(
                            tree,
                            row,
                            &self.beta_weights,
                            &mut sref,
                            phi,
                        )?;
                    }
                } else {
                    for tree in &self.trees {
                        eval_tree_path_dependent_vec_ref(
                            tree,
                            row,
                            &self.beta_weights,
                            &mut sref,
                            stride,
                            out_row,
                        )?;
                    }
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn eval_linear_hot_tile<const NQ: usize, M: MatrixRows>(
        fast: &[arborsum_core::kernels::shap_simd::LinearSimdNode<NQ>],
        tree: &CompiledShapTree,
        matrix: &M,
        tile_start: usize,
        tile_out: &mut [f64],
        row_stride: usize,
        k_off: usize,
        n_features: usize,
        lin_scratch: &mut LinearScratch,
        backend: KernelBackend,
        earliest_cat_err: &AtomicUsize,
    ) {
        let mut chunks = tile_out.chunks_exact_mut(4 * row_stride);
        let mut local_r = 0usize;
        {
            let x_batch4 = lin_scratch.x_local_batch4_mut();
            for batch4 in &mut chunks {
                let global_r = tile_start + local_r;
                if global_r >= earliest_cat_err.load(Ordering::Relaxed) {
                    return;
                }
                let (r0, rest) = batch4.split_at_mut(row_stride);
                let (r1, rest) = rest.split_at_mut(row_stride);
                let (r2, r3) = rest.split_at_mut(row_stride);
                let mut phis = [
                    &mut r0[k_off..k_off + n_features],
                    &mut r1[k_off..k_off + n_features],
                    &mut r2[k_off..k_off + n_features],
                    &mut r3[k_off..k_off + n_features],
                ];
                let rows = [
                    matrix.row(global_r),
                    matrix.row(global_r + 1),
                    matrix.row(global_r + 2),
                    matrix.row(global_r + 3),
                ];
                eval_tree_linear_hot_batch4(fast, tree, rows, x_batch4, &mut phis, backend);
                local_r += 4;
            }
        }
        let rem = chunks.into_remainder();
        if !rem.is_empty() {
            let x_local_1 = lin_scratch.x_local_1_mut();
            for (j, out_row) in rem.chunks_exact_mut(row_stride).enumerate() {
                let global_r = tile_start + local_r + j;
                if global_r >= earliest_cat_err.load(Ordering::Relaxed) {
                    break;
                }
                eval_tree_linear_hot_single(
                    fast,
                    tree,
                    matrix.row(global_r),
                    x_local_1,
                    &mut out_row[k_off..k_off + n_features],
                    backend,
                );
            }
        }
    }

    /// Evaluates a cache-resident tile of rows (`tile_out.len() == tile_rows * row_stride`) in
    /// tree-outer order so each compiled tree stays L1d-resident across all rows in the tile while
    /// preserving strict ascending tree accumulation order (`0`-ULP identical to single-row).
    fn eval_tile_with_worker_scratch<M: MatrixRows>(
        &self,
        matrix: &M,
        tile_start: usize,
        tile_out: &mut [f64],
        ws: &mut ShapWorkerScratch,
        earliest_cat_err: &AtomicUsize,
    ) {
        let row_stride = self.num_outputs * (self.n_features + 1);
        for out_row in tile_out.chunks_exact_mut(row_stride) {
            self.init_row_out(out_row);
        }
        if self.trees.is_empty() {
            return;
        }
        let stride = self.n_features + 1;
        let n_features = self.n_features;
        let is_vector = self.leaf_vector_dim > 1;
        let backend = resolve_shap_backend(KernelBackend::Auto);

        match self.resolved_algorithm() {
            TreeShapAlgorithm::Auto | TreeShapAlgorithm::Linear => {
                let Some(lin_scratch) = ws.linear.as_mut() else {
                    earliest_cat_err.fetch_min(tile_start, Ordering::Relaxed);
                    return;
                };
                debug_assert!(lin_scratch.max_depth() >= self.max_depth);
                debug_assert!(lin_scratch.max_nq() >= self.max_nq);
                debug_assert!(lin_scratch.max_tree_features() >= self.max_tree_features);
                debug_assert!(lin_scratch.max_leaf_dim() >= self.leaf_vector_dim);
                if !is_vector {
                    for (t_idx, tree) in self.trees.iter().enumerate() {
                        if tile_start >= earliest_cat_err.load(Ordering::Relaxed) {
                            break;
                        }
                        let k_off = if self.num_outputs == 1 {
                            0
                        } else {
                            (t_idx % self.num_outputs) * stride
                        };
                        match &tree.linear_tables.fast_nodes {
                            FastLinearNodes::N1(fast) => Self::eval_linear_hot_tile(
                                fast,
                                tree,
                                matrix,
                                tile_start,
                                tile_out,
                                row_stride,
                                k_off,
                                n_features,
                                lin_scratch,
                                backend,
                                earliest_cat_err,
                            ),
                            FastLinearNodes::N2(fast) => Self::eval_linear_hot_tile(
                                fast,
                                tree,
                                matrix,
                                tile_start,
                                tile_out,
                                row_stride,
                                k_off,
                                n_features,
                                lin_scratch,
                                backend,
                                earliest_cat_err,
                            ),
                            FastLinearNodes::N4(fast) => Self::eval_linear_hot_tile(
                                fast,
                                tree,
                                matrix,
                                tile_start,
                                tile_out,
                                row_stride,
                                k_off,
                                n_features,
                                lin_scratch,
                                backend,
                                earliest_cat_err,
                            ),
                            FastLinearNodes::N8(fast) => Self::eval_linear_hot_tile(
                                fast,
                                tree,
                                matrix,
                                tile_start,
                                tile_out,
                                row_stride,
                                k_off,
                                n_features,
                                lin_scratch,
                                backend,
                                earliest_cat_err,
                            ),
                            FastLinearNodes::None => {
                                let mut sref = lin_scratch.as_ref_mut();
                                for (local_r, out_row) in
                                    tile_out.chunks_exact_mut(row_stride).enumerate()
                                {
                                    let global_r = tile_start + local_r;
                                    if global_r >= earliest_cat_err.load(Ordering::Relaxed) {
                                        break;
                                    }
                                    let phi = &mut out_row[k_off..k_off + n_features];
                                    if eval_tree_linear_ref(
                                        tree,
                                        matrix.row(global_r),
                                        self.dynamic_rule.as_ref(),
                                        &mut sref,
                                        phi,
                                    )
                                    .is_err()
                                    {
                                        earliest_cat_err.fetch_min(global_r, Ordering::Relaxed);
                                        break;
                                    }
                                }
                            }
                        }
                    }
                } else {
                    for tree in &self.trees {
                        if tile_start >= earliest_cat_err.load(Ordering::Relaxed) {
                            break;
                        }
                        if matches!(
                            &tree.kind,
                            CompiledTreeKind::Oblivious { depth, .. } if *depth >= 1
                        ) {
                            let (b_aux, phi_local) = lin_scratch.b_aux_and_phi_local_mut();
                            let mut chunks = tile_out.chunks_exact_mut(4 * row_stride);
                            let mut local_r = 0usize;
                            let mut hit_err = false;
                            for batch4 in &mut chunks {
                                let global_r = tile_start + local_r;
                                if global_r >= earliest_cat_err.load(Ordering::Relaxed) {
                                    hit_err = true;
                                    break;
                                }
                                let (r0, rest) = batch4.split_at_mut(row_stride);
                                let (r1, rest) = rest.split_at_mut(row_stride);
                                let (r2, r3) = rest.split_at_mut(row_stride);
                                let mut out_rows = [r0, r1, r2, r3];
                                let rows = [
                                    matrix.row(global_r),
                                    matrix.row(global_r + 1),
                                    matrix.row(global_r + 2),
                                    matrix.row(global_r + 3),
                                ];
                                if let Err((bad_lane, _)) = eval_oblivious_linear_vec_batch4(
                                    tree,
                                    rows,
                                    b_aux,
                                    phi_local,
                                    stride,
                                    &mut out_rows,
                                    backend,
                                ) {
                                    earliest_cat_err
                                        .fetch_min(global_r + bad_lane, Ordering::Relaxed);
                                    hit_err = true;
                                    break;
                                }
                                local_r += 4;
                            }
                            if !hit_err {
                                let rem = chunks.into_remainder();
                                for (j, out_row) in rem.chunks_exact_mut(row_stride).enumerate() {
                                    let global_r = tile_start + local_r + j;
                                    if global_r >= earliest_cat_err.load(Ordering::Relaxed) {
                                        break;
                                    }
                                    if eval_oblivious_linear_vec_with_backend(
                                        tree,
                                        matrix.row(global_r),
                                        b_aux,
                                        phi_local,
                                        stride,
                                        out_row,
                                        backend,
                                    )
                                    .is_err()
                                    {
                                        earliest_cat_err.fetch_min(global_r, Ordering::Relaxed);
                                        break;
                                    }
                                }
                            }
                        } else {
                            let mut sref = lin_scratch.as_ref_mut();
                            for (local_r, out_row) in
                                tile_out.chunks_exact_mut(row_stride).enumerate()
                            {
                                let global_r = tile_start + local_r;
                                if global_r >= earliest_cat_err.load(Ordering::Relaxed) {
                                    break;
                                }
                                if eval_tree_linear_vec_ref(
                                    tree,
                                    matrix.row(global_r),
                                    self.dynamic_rule.as_ref(),
                                    &mut sref,
                                    stride,
                                    out_row,
                                )
                                .is_err()
                                {
                                    earliest_cat_err.fetch_min(global_r, Ordering::Relaxed);
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            TreeShapAlgorithm::PathDependent => {
                let Some(pd_scratch) = ws.path_dependent.as_mut() else {
                    earliest_cat_err.fetch_min(tile_start, Ordering::Relaxed);
                    return;
                };
                debug_assert!(pd_scratch.max_depth() >= self.max_depth);
                let mut sref = pd_scratch.as_ref_mut();
                if !is_vector {
                    for (t_idx, tree) in self.trees.iter().enumerate() {
                        if tile_start >= earliest_cat_err.load(Ordering::Relaxed) {
                            break;
                        }
                        let k_off = if self.num_outputs == 1 {
                            0
                        } else {
                            (t_idx % self.num_outputs) * stride
                        };
                        if !tree.fast_pd.nodes.is_empty() {
                            let mut chunks = tile_out.chunks_exact_mut(8 * row_stride);
                            let mut local_r = 0usize;
                            let mut hit_err = false;
                            for batch8 in &mut chunks {
                                let global_r = tile_start + local_r;
                                if global_r >= earliest_cat_err.load(Ordering::Relaxed) {
                                    hit_err = true;
                                    break;
                                }
                                let (r0, rest) = batch8.split_at_mut(row_stride);
                                let (r1, rest) = rest.split_at_mut(row_stride);
                                let (r2, rest) = rest.split_at_mut(row_stride);
                                let (r3, rest) = rest.split_at_mut(row_stride);
                                let (r4, rest) = rest.split_at_mut(row_stride);
                                let (r5, rest) = rest.split_at_mut(row_stride);
                                let (r6, r7) = rest.split_at_mut(row_stride);
                                let mut phis = [
                                    &mut r0[k_off..k_off + n_features],
                                    &mut r1[k_off..k_off + n_features],
                                    &mut r2[k_off..k_off + n_features],
                                    &mut r3[k_off..k_off + n_features],
                                    &mut r4[k_off..k_off + n_features],
                                    &mut r5[k_off..k_off + n_features],
                                    &mut r6[k_off..k_off + n_features],
                                    &mut r7[k_off..k_off + n_features],
                                ];
                                let rows = [
                                    matrix.row(global_r),
                                    matrix.row(global_r + 1),
                                    matrix.row(global_r + 2),
                                    matrix.row(global_r + 3),
                                    matrix.row(global_r + 4),
                                    matrix.row(global_r + 5),
                                    matrix.row(global_r + 6),
                                    matrix.row(global_r + 7),
                                ];
                                eval_tree_pd_hot_batch8(
                                    tree,
                                    rows,
                                    &self.beta_weights,
                                    &mut phis,
                                    backend,
                                );
                                local_r += 8;
                            }
                            if !hit_err {
                                let rem = chunks.into_remainder();
                                for (j, out_row) in rem.chunks_exact_mut(row_stride).enumerate() {
                                    let global_r = tile_start + local_r + j;
                                    if global_r >= earliest_cat_err.load(Ordering::Relaxed) {
                                        break;
                                    }
                                    eval_tree_pd_hot_with_backend(
                                        tree,
                                        matrix.row(global_r),
                                        &self.beta_weights,
                                        &mut out_row[k_off..k_off + n_features],
                                        backend,
                                    );
                                }
                            }
                        } else if tree.fast_pd.oblivious_bounded && tree.max_depth >= 1 {
                            let mut chunks = tile_out.chunks_exact_mut(8 * row_stride);
                            let mut local_r = 0usize;
                            let mut hit_err = false;
                            for batch8 in &mut chunks {
                                let global_r = tile_start + local_r;
                                if global_r >= earliest_cat_err.load(Ordering::Relaxed) {
                                    hit_err = true;
                                    break;
                                }
                                let (r0, rest) = batch8.split_at_mut(row_stride);
                                let (r1, rest) = rest.split_at_mut(row_stride);
                                let (r2, rest) = rest.split_at_mut(row_stride);
                                let (r3, rest) = rest.split_at_mut(row_stride);
                                let (r4, rest) = rest.split_at_mut(row_stride);
                                let (r5, rest) = rest.split_at_mut(row_stride);
                                let (r6, r7) = rest.split_at_mut(row_stride);
                                let mut phis = [
                                    &mut r0[k_off..k_off + n_features],
                                    &mut r1[k_off..k_off + n_features],
                                    &mut r2[k_off..k_off + n_features],
                                    &mut r3[k_off..k_off + n_features],
                                    &mut r4[k_off..k_off + n_features],
                                    &mut r5[k_off..k_off + n_features],
                                    &mut r6[k_off..k_off + n_features],
                                    &mut r7[k_off..k_off + n_features],
                                ];
                                let rows = [
                                    matrix.row(global_r),
                                    matrix.row(global_r + 1),
                                    matrix.row(global_r + 2),
                                    matrix.row(global_r + 3),
                                    matrix.row(global_r + 4),
                                    matrix.row(global_r + 5),
                                    matrix.row(global_r + 6),
                                    matrix.row(global_r + 7),
                                ];
                                if let Err((bad_lane, _)) = eval_oblivious_pd_fast_batch8(
                                    tree,
                                    rows,
                                    &self.beta_weights,
                                    &mut phis,
                                    backend,
                                ) {
                                    earliest_cat_err
                                        .fetch_min(global_r + bad_lane, Ordering::Relaxed);
                                    hit_err = true;
                                    break;
                                }
                                local_r += 8;
                            }
                            if !hit_err {
                                let rem = chunks.into_remainder();
                                for (j, out_row) in rem.chunks_exact_mut(row_stride).enumerate() {
                                    let global_r = tile_start + local_r + j;
                                    if global_r >= earliest_cat_err.load(Ordering::Relaxed) {
                                        break;
                                    }
                                    if eval_tree_path_dependent_ref(
                                        tree,
                                        matrix.row(global_r),
                                        &self.beta_weights,
                                        &mut sref,
                                        &mut out_row[k_off..k_off + n_features],
                                    )
                                    .is_err()
                                    {
                                        earliest_cat_err.fetch_min(global_r, Ordering::Relaxed);
                                        break;
                                    }
                                }
                            }
                        } else {
                            for (local_r, out_row) in
                                tile_out.chunks_exact_mut(row_stride).enumerate()
                            {
                                let global_r = tile_start + local_r;
                                if global_r >= earliest_cat_err.load(Ordering::Relaxed) {
                                    break;
                                }
                                let phi = &mut out_row[k_off..k_off + n_features];
                                if eval_tree_path_dependent_ref(
                                    tree,
                                    matrix.row(global_r),
                                    &self.beta_weights,
                                    &mut sref,
                                    phi,
                                )
                                .is_err()
                                {
                                    earliest_cat_err.fetch_min(global_r, Ordering::Relaxed);
                                    break;
                                }
                            }
                        }
                    }
                } else {
                    for tree in &self.trees {
                        if tile_start >= earliest_cat_err.load(Ordering::Relaxed) {
                            break;
                        }
                        if matches!(
                            &tree.kind,
                            CompiledTreeKind::Oblivious { depth, .. } if *depth >= 1
                        ) {
                            let mut chunks = tile_out.chunks_exact_mut(8 * row_stride);
                            let mut local_r = 0usize;
                            let mut hit_err = false;
                            for batch8 in &mut chunks {
                                let global_r = tile_start + local_r;
                                if global_r >= earliest_cat_err.load(Ordering::Relaxed) {
                                    hit_err = true;
                                    break;
                                }
                                let (r0, rest) = batch8.split_at_mut(row_stride);
                                let (r1, rest) = rest.split_at_mut(row_stride);
                                let (r2, rest) = rest.split_at_mut(row_stride);
                                let (r3, rest) = rest.split_at_mut(row_stride);
                                let (r4, rest) = rest.split_at_mut(row_stride);
                                let (r5, rest) = rest.split_at_mut(row_stride);
                                let (r6, r7) = rest.split_at_mut(row_stride);
                                let mut out_rows = [r0, r1, r2, r3, r4, r5, r6, r7];
                                let rows = [
                                    matrix.row(global_r),
                                    matrix.row(global_r + 1),
                                    matrix.row(global_r + 2),
                                    matrix.row(global_r + 3),
                                    matrix.row(global_r + 4),
                                    matrix.row(global_r + 5),
                                    matrix.row(global_r + 6),
                                    matrix.row(global_r + 7),
                                ];
                                if let Err((bad_lane, _)) = eval_oblivious_pd_vec_batch8(
                                    tree,
                                    rows,
                                    &self.beta_weights,
                                    &mut sref,
                                    stride,
                                    &mut out_rows,
                                    backend,
                                ) {
                                    earliest_cat_err
                                        .fetch_min(global_r + bad_lane, Ordering::Relaxed);
                                    hit_err = true;
                                    break;
                                }
                                local_r += 8;
                            }
                            if !hit_err {
                                let rem = chunks.into_remainder();
                                for (j, out_row) in rem.chunks_exact_mut(row_stride).enumerate() {
                                    let global_r = tile_start + local_r + j;
                                    if global_r >= earliest_cat_err.load(Ordering::Relaxed) {
                                        break;
                                    }
                                    if eval_tree_path_dependent_vec_ref(
                                        tree,
                                        matrix.row(global_r),
                                        &self.beta_weights,
                                        &mut sref,
                                        stride,
                                        out_row,
                                    )
                                    .is_err()
                                    {
                                        earliest_cat_err.fetch_min(global_r, Ordering::Relaxed);
                                        break;
                                    }
                                }
                            }
                        } else {
                            for (local_r, out_row) in
                                tile_out.chunks_exact_mut(row_stride).enumerate()
                            {
                                let global_r = tile_start + local_r;
                                if global_r >= earliest_cat_err.load(Ordering::Relaxed) {
                                    break;
                                }
                                if eval_tree_path_dependent_vec_ref(
                                    tree,
                                    matrix.row(global_r),
                                    &self.beta_weights,
                                    &mut sref,
                                    stride,
                                    out_row,
                                )
                                .is_err()
                                {
                                    earliest_cat_err.fetch_min(global_r, Ordering::Relaxed);
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    fn eval_matrix_with_workspace<M: MatrixRows>(
        &self,
        matrix: &M,
        out: &mut [f64],
        workspace: &mut ShapWorkspace,
        pool: &ThreadPool,
        context: &'static str,
    ) -> Result<()> {
        let n_rows = matrix.n_rows();
        let row_stride = self.num_outputs * (self.n_features + 1);
        let work_per_row = match self.resolved_algorithm() {
            TreeShapAlgorithm::Auto | TreeShapAlgorithm::Linear => self.linear_work_per_row,
            TreeShapAlgorithm::PathDependent => self.pd_work_per_row,
        };
        let min_grain = shap_min_grain(n_rows, work_per_row);
        let active_threads = pool.num_threads().min(n_rows.div_ceil(min_grain.max(1)));
        let min_tile_rows = shap_min_tile_rows(n_rows, row_stride, active_threads);
        let earliest_inf_row = AtomicUsize::new(usize::MAX);
        let earliest_cat_err = AtomicUsize::new(usize::MAX);
        let tile_elems = SHAP_L1_ROW_TILE * row_stride;

        parallel_rows_with_scratch(
            pool,
            &mut workspace.scratch,
            n_rows,
            row_stride,
            min_grain,
            min_tile_rows,
            out,
            |start_row, chunk, ws| {
                let chunk_rows = chunk.len() / row_stride;
                // Barrier-fused ±Inf validation: NEVER gated on `earliest_cat_err` so ±Inf
                // always takes deterministic precedence over later/earlier categorical errors.
                if !matrix.validate_rows_no_inf(
                    start_row,
                    start_row + chunk_rows,
                    &earliest_inf_row,
                ) {
                    return;
                }
                if start_row >= earliest_cat_err.load(Ordering::Relaxed) {
                    return;
                }
                let mut cur_row = start_row;
                for sub_chunk in chunk.chunks_mut(tile_elems) {
                    if cur_row >= earliest_inf_row.load(Ordering::Relaxed)
                        || cur_row >= earliest_cat_err.load(Ordering::Relaxed)
                    {
                        break;
                    }
                    let sub_rows = sub_chunk.len() / row_stride;
                    self.eval_tile_with_worker_scratch(
                        matrix,
                        cur_row,
                        sub_chunk,
                        ws,
                        &earliest_cat_err,
                    );
                    cur_row += sub_rows;
                }
            },
        )?;

        let inf_row = earliest_inf_row.load(Ordering::Relaxed);
        if inf_row != usize::MAX
            && let Some((col, val)) = matrix.first_inf_in_row(inf_row)
        {
            return Err(ArborError::InvalidFloat {
                context,
                index: inf_row * self.n_features + col,
                value: val,
            });
        }

        let failed_row = earliest_cat_err.load(Ordering::Relaxed);
        if failed_row != usize::MAX
            && let Some(ws) = workspace.scratch.get_mut(0)
            && let Err(err) = self.eval_single_row_with_worker_scratch(
                matrix.row(failed_row),
                &mut out[..row_stride],
                ws,
            )
        {
            return Err(attach_row_context(err, failed_row, context));
        }
        Ok(())
    }

    fn eval_interactions_col_major_seq_with_workspace<T: ShapFloat>(
        &self,
        view: ColMajorView<'_, T>,
        out: &mut [f64],
        workspace: &mut ShapWorkspace,
        context: &'static str,
    ) -> Result<()> {
        if let Some(data) = view.contiguous_data() {
            let src = ColMajorContigSource {
                data,
                n_rows: view.n_rows(),
                n_cols: view.n_cols(),
            };
            self.eval_interactions_matrix_seq_with_workspace(&src, out, workspace, context)
        } else {
            let src = ColMajorStridedSource { view };
            self.eval_interactions_matrix_seq_with_workspace(&src, out, workspace, context)
        }
    }

    fn eval_interactions_matrix_seq_with_workspace<M: MatrixRows>(
        &self,
        matrix: &M,
        out: &mut [f64],
        workspace: &mut ShapWorkspace,
        context: &'static str,
    ) -> Result<()> {
        let n_rows = matrix.n_rows();
        if n_rows == 0 {
            return Ok(());
        }
        let earliest_inf_row = AtomicUsize::new(usize::MAX);
        if !matrix.validate_rows_no_inf(0, n_rows, &earliest_inf_row) {
            let inf_row = earliest_inf_row.load(Ordering::Relaxed);
            if let Some((col, val)) = matrix.first_inf_in_row(inf_row) {
                return Err(ArborError::InvalidFloat {
                    context,
                    index: inf_row * self.n_features + col,
                    value: val,
                });
            }
        }

        let row_stride = self.num_outputs * (self.n_features * self.n_features + 1);
        let sub_tile = interaction_tile_rows(self.num_outputs, self.n_features);
        let sub_tile_elems = sub_tile * row_stride;

        if self.can_use_fast_interaction_inline(sub_tile) {
            if self.max_nq <= 4 {
                let mut scratch = FastInteractionInlineScratch::<INTER_INLINE_PCACHE_NQ4>::new();
                let mut cur_row = 0usize;
                for sub_chunk in out.chunks_mut(sub_tile_elems) {
                    let sub_rows = sub_chunk.len() / row_stride;
                    eval_tile_interactions_fast_inline(
                        &self.trees,
                        &self.expected_values,
                        &self.active_feats_per_output,
                        self.n_features,
                        matrix,
                        cur_row,
                        sub_chunk,
                        &mut scratch,
                    );
                    cur_row += sub_rows;
                }
            } else {
                let mut scratch = FastInteractionInlineScratch::<INTER_INLINE_PCACHE_NQ8>::new();
                let mut cur_row = 0usize;
                for sub_chunk in out.chunks_mut(sub_tile_elems) {
                    let sub_rows = sub_chunk.len() / row_stride;
                    eval_tile_interactions_fast_inline(
                        &self.trees,
                        &self.expected_values,
                        &self.active_feats_per_output,
                        self.n_features,
                        matrix,
                        cur_row,
                        sub_chunk,
                        &mut scratch,
                    );
                    cur_row += sub_rows;
                }
            }
            return Ok(());
        }

        let Some(ws) = workspace
            .scratch
            .get_mut(0)
            .and_then(|s| s.interactions.as_deref_mut())
        else {
            return Err(ArborError::InvalidData {
                context,
                reason: "interaction workspace missing worker scratch slot 0".to_string(),
            });
        };
        let mut cur_row = 0usize;
        for sub_chunk in out.chunks_mut(sub_tile_elems) {
            let sub_rows = sub_chunk.len() / row_stride;
            if let Err((bad_row, err)) = eval_tile_interactions(
                &self.trees,
                &self.expected_values,
                &self.active_feats_per_output,
                self.n_features,
                self.dynamic_rule.as_ref(),
                matrix,
                cur_row,
                sub_chunk,
                ws,
            ) {
                return Err(attach_row_context(err, bad_row, context));
            }
            cur_row += sub_rows;
        }
        Ok(())
    }

    fn eval_interactions_col_major_with_workspace<T: ShapFloat>(
        &self,
        view: ColMajorView<'_, T>,
        out: &mut [f64],
        workspace: &mut ShapWorkspace,
        pool: &ThreadPool,
        context: &'static str,
    ) -> Result<()> {
        if let Some(data) = view.contiguous_data() {
            let src = ColMajorContigSource {
                data,
                n_rows: view.n_rows(),
                n_cols: view.n_cols(),
            };
            self.eval_interactions_matrix_with_workspace(&src, out, workspace, pool, context)
        } else {
            let src = ColMajorStridedSource { view };
            self.eval_interactions_matrix_with_workspace(&src, out, workspace, pool, context)
        }
    }

    fn eval_interactions_matrix_with_workspace<M: MatrixRows>(
        &self,
        matrix: &M,
        out: &mut [f64],
        workspace: &mut ShapWorkspace,
        pool: &ThreadPool,
        context: &'static str,
    ) -> Result<()> {
        let n_rows = matrix.n_rows();
        if n_rows == 0 {
            return Ok(());
        }
        let row_stride = self.num_outputs * (self.n_features * self.n_features + 1);
        let sub_tile = interaction_tile_rows(self.num_outputs, self.n_features);
        let sub_tile_elems = sub_tile * row_stride;
        let min_grain = shap_min_grain(n_rows, self.interaction_work_per_row);
        let active_threads = pool.num_threads().min(n_rows.div_ceil(min_grain.max(1)));
        let align_rows = interaction_cache_line_align_rows(row_stride);

        let outer_tile_rows = if active_threads <= 1 {
            n_rows
        } else {
            let target_tile =
                (n_rows / active_threads.saturating_mul(4)).clamp(1, DYNAMIC_ROW_TILE_MAX);
            target_tile
                .max(align_rows)
                .max(n_rows.div_ceil(MAX_STACK_TILES))
                .next_multiple_of(align_rows)
        };
        let n_tiles = n_rows.div_ceil(outer_tile_rows);
        let workers = active_threads.min(n_tiles);

        if self.can_use_fast_interaction_inline(sub_tile) {
            return if self.max_nq <= 4 {
                self.eval_interactions_matrix_fast_inline::<INTER_INLINE_PCACHE_NQ4, M>(
                    matrix,
                    out,
                    pool,
                    row_stride,
                    outer_tile_rows,
                    sub_tile_elems,
                    n_tiles,
                    workers,
                    context,
                )
            } else {
                self.eval_interactions_matrix_fast_inline::<INTER_INLINE_PCACHE_NQ8, M>(
                    matrix,
                    out,
                    pool,
                    row_stride,
                    outer_tile_rows,
                    sub_tile_elems,
                    n_tiles,
                    workers,
                    context,
                )
            };
        }

        if workers <= 1 {
            return self
                .eval_interactions_matrix_seq_with_workspace(matrix, out, workspace, context);
        }

        let earliest_inf_row = AtomicUsize::new(usize::MAX);
        let earliest_cat_err = AtomicUsize::new(usize::MAX);

        {
            let mut slots: [OutChunkSlot<'_>; MAX_STACK_TILES] =
                [const { Mutex::new(None) }; MAX_STACK_TILES];
            let mut rest: &mut [f64] = &mut *out;
            let mut row_offset = 0usize;
            let mut tile_idx = 0usize;
            while row_offset < n_rows {
                let chunk_rows = outer_tile_rows.min(n_rows - row_offset);
                let (head, tail) = rest.split_at_mut(chunk_rows * row_stride);
                set_slot(&mut slots[tile_idx], (row_offset, head));
                row_offset += chunk_rows;
                rest = tail;
                tile_idx += 1;
            }
            debug_assert_eq!(tile_idx, n_tiles);

            workspace.scratch.for_each_dynamic(
                pool,
                n_tiles,
                1,
                |_tid, worker_ws, tile_range| {
                    let Some(ws) = worker_ws.interactions.as_deref_mut() else {
                        earliest_cat_err.fetch_min(0, Ordering::Relaxed);
                        return;
                    };
                    for idx in tile_range {
                        if let Some((start_row, chunk)) = take_slot(&slots[idx]) {
                            let chunk_rows = chunk.len() / row_stride;
                            if !matrix.validate_rows_no_inf(
                                start_row,
                                start_row + chunk_rows,
                                &earliest_inf_row,
                            ) {
                                continue;
                            }
                            if start_row >= earliest_cat_err.load(Ordering::Relaxed) {
                                continue;
                            }
                            let mut cur_row = start_row;
                            for sub_chunk in chunk.chunks_mut(sub_tile_elems) {
                                if cur_row >= earliest_inf_row.load(Ordering::Relaxed)
                                    || cur_row >= earliest_cat_err.load(Ordering::Relaxed)
                                {
                                    break;
                                }
                                let sub_rows = sub_chunk.len() / row_stride;
                                if let Err((bad_row, _)) = eval_tile_interactions(
                                    &self.trees,
                                    &self.expected_values,
                                    &self.active_feats_per_output,
                                    self.n_features,
                                    self.dynamic_rule.as_ref(),
                                    matrix,
                                    cur_row,
                                    sub_chunk,
                                    ws,
                                ) {
                                    earliest_cat_err.fetch_min(bad_row, Ordering::Relaxed);
                                    break;
                                }
                                cur_row += sub_rows;
                            }
                        }
                    }
                },
            )?;
        }

        let inf_row = earliest_inf_row.load(Ordering::Relaxed);
        if inf_row != usize::MAX
            && let Some((col, val)) = matrix.first_inf_in_row(inf_row)
        {
            return Err(ArborError::InvalidFloat {
                context,
                index: inf_row * self.n_features + col,
                value: val,
            });
        }

        let failed_row = earliest_cat_err.load(Ordering::Relaxed);
        if failed_row != usize::MAX
            && let Some(ws) = workspace
                .scratch
                .get_mut(0)
                .and_then(|s| s.interactions.as_deref_mut())
            && let Err(err) = eval_row_interactions(
                &self.trees,
                &self.expected_values,
                &self.active_feats_per_output,
                self.n_features,
                self.dynamic_rule.as_ref(),
                matrix.row(failed_row),
                ws,
                &mut out[..row_stride],
            )
        {
            return Err(attach_row_context(err, failed_row, context));
        }
        Ok(())
    }

    fn eval_interactions_col_major_seq<T: ShapFloat>(
        &self,
        view: ColMajorView<'_, T>,
        out: &mut [f64],
        context: &'static str,
    ) -> Result<()> {
        if let Some(data) = view.contiguous_data() {
            let src = ColMajorContigSource {
                data,
                n_rows: view.n_rows(),
                n_cols: view.n_cols(),
            };
            self.eval_interactions_matrix_seq(&src, out, context)
        } else {
            let src = ColMajorStridedSource { view };
            self.eval_interactions_matrix_seq(&src, out, context)
        }
    }

    fn eval_interactions_matrix_seq<M: MatrixRows>(
        &self,
        matrix: &M,
        out: &mut [f64],
        context: &'static str,
    ) -> Result<()> {
        let n_rows = matrix.n_rows();
        if n_rows == 0 {
            return Ok(());
        }
        let earliest_inf_row = AtomicUsize::new(usize::MAX);
        if !matrix.validate_rows_no_inf(0, n_rows, &earliest_inf_row) {
            let inf_row = earliest_inf_row.load(Ordering::Relaxed);
            if let Some((col, val)) = matrix.first_inf_in_row(inf_row) {
                return Err(ArborError::InvalidFloat {
                    context,
                    index: inf_row * self.n_features + col,
                    value: val,
                });
            }
        }
        let row_stride = self.num_outputs * (self.n_features * self.n_features + 1);
        let sub_tile = interaction_tile_rows(self.num_outputs, self.n_features);
        let sub_tile_elems = sub_tile * row_stride;

        if self.can_use_fast_interaction_inline(sub_tile) {
            if self.max_nq <= 4 {
                let mut scratch = FastInteractionInlineScratch::<INTER_INLINE_PCACHE_NQ4>::new();
                let mut cur_row = 0usize;
                for sub_chunk in out.chunks_mut(sub_tile_elems) {
                    let sub_rows = sub_chunk.len() / row_stride;
                    eval_tile_interactions_fast_inline(
                        &self.trees,
                        &self.expected_values,
                        &self.active_feats_per_output,
                        self.n_features,
                        matrix,
                        cur_row,
                        sub_chunk,
                        &mut scratch,
                    );
                    cur_row += sub_rows;
                }
            } else {
                let mut scratch = FastInteractionInlineScratch::<INTER_INLINE_PCACHE_NQ8>::new();
                let mut cur_row = 0usize;
                for sub_chunk in out.chunks_mut(sub_tile_elems) {
                    let sub_rows = sub_chunk.len() / row_stride;
                    eval_tile_interactions_fast_inline(
                        &self.trees,
                        &self.expected_values,
                        &self.active_feats_per_output,
                        self.n_features,
                        matrix,
                        cur_row,
                        sub_chunk,
                        &mut scratch,
                    );
                    cur_row += sub_rows;
                }
            }
            return Ok(());
        }

        let mut scratch = InteractionScratch::new(
            self.num_outputs,
            self.n_features,
            self.max_depth,
            self.max_nq,
            self.max_tree_features,
            self.max_internal_nodes,
            self.leaf_vector_dim,
            sub_tile,
            self.all_fast_inter,
        );
        let mut cur_row = 0usize;
        for sub_chunk in out.chunks_mut(sub_tile_elems) {
            let sub_rows = sub_chunk.len() / row_stride;
            if let Err((bad_row, err)) = eval_tile_interactions(
                &self.trees,
                &self.expected_values,
                &self.active_feats_per_output,
                self.n_features,
                self.dynamic_rule.as_ref(),
                matrix,
                cur_row,
                sub_chunk,
                &mut scratch,
            ) {
                return Err(attach_row_context(err, bad_row, context));
            }
            cur_row += sub_rows;
        }
        Ok(())
    }

    fn eval_interactions_col_major<T: ShapFloat>(
        &self,
        view: ColMajorView<'_, T>,
        out: &mut [f64],
        pool: &ThreadPool,
        context: &'static str,
    ) -> Result<()> {
        if let Some(data) = view.contiguous_data() {
            let src = ColMajorContigSource {
                data,
                n_rows: view.n_rows(),
                n_cols: view.n_cols(),
            };
            self.eval_interactions_matrix(&src, out, pool, context)
        } else {
            let src = ColMajorStridedSource { view };
            self.eval_interactions_matrix(&src, out, pool, context)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_interactions_matrix_fast_inline<const P_CAP: usize, M: MatrixRows>(
        &self,
        matrix: &M,
        out: &mut [f64],
        pool: &ThreadPool,
        row_stride: usize,
        outer_tile_rows: usize,
        sub_tile_elems: usize,
        n_tiles: usize,
        workers: usize,
        context: &'static str,
    ) -> Result<()> {
        let n_rows = matrix.n_rows();
        let earliest_inf_row = AtomicUsize::new(usize::MAX);
        if workers <= 1 {
            if !matrix.validate_rows_no_inf(0, n_rows, &earliest_inf_row) {
                let inf_row = earliest_inf_row.load(Ordering::Relaxed);
                if let Some((col, val)) = matrix.first_inf_in_row(inf_row) {
                    return Err(ArborError::InvalidFloat {
                        context,
                        index: inf_row * self.n_features + col,
                        value: val,
                    });
                }
            }
            let mut scratch = FastInteractionInlineScratch::<P_CAP>::new();
            let mut cur_row = 0usize;
            for sub_chunk in out.chunks_mut(sub_tile_elems) {
                let sub_rows = sub_chunk.len() / row_stride;
                eval_tile_interactions_fast_inline(
                    &self.trees,
                    &self.expected_values,
                    &self.active_feats_per_output,
                    self.n_features,
                    matrix,
                    cur_row,
                    sub_chunk,
                    &mut scratch,
                );
                cur_row += sub_rows;
            }
            return Ok(());
        }

        let mut slots: [OutChunkSlot<'_>; MAX_STACK_TILES] =
            [const { Mutex::new(None) }; MAX_STACK_TILES];
        let mut rest = out;
        let mut row_offset = 0usize;
        let mut tile_idx = 0usize;
        while row_offset < n_rows {
            let chunk_rows = outer_tile_rows.min(n_rows - row_offset);
            let (head, tail) = rest.split_at_mut(chunk_rows * row_stride);
            set_slot(&mut slots[tile_idx], (row_offset, head));
            row_offset += chunk_rows;
            rest = tail;
            tile_idx += 1;
        }
        debug_assert_eq!(tile_idx, n_tiles);

        let next_tile = AtomicUsize::new(0);
        pool.broadcast_up_to(workers, |_tid, _active| {
            let mut scratch = FastInteractionInlineScratch::<P_CAP>::new();
            loop {
                let idx = next_tile.fetch_add(1, Ordering::Relaxed);
                if idx >= n_tiles {
                    break;
                }
                if let Some((start_row, chunk)) = take_slot(&slots[idx]) {
                    let chunk_rows = chunk.len() / row_stride;
                    if !matrix.validate_rows_no_inf(
                        start_row,
                        start_row + chunk_rows,
                        &earliest_inf_row,
                    ) {
                        continue;
                    }
                    let mut cur_row = start_row;
                    for sub_chunk in chunk.chunks_mut(sub_tile_elems) {
                        if cur_row >= earliest_inf_row.load(Ordering::Relaxed) {
                            break;
                        }
                        let sub_rows = sub_chunk.len() / row_stride;
                        eval_tile_interactions_fast_inline(
                            &self.trees,
                            &self.expected_values,
                            &self.active_feats_per_output,
                            self.n_features,
                            matrix,
                            cur_row,
                            sub_chunk,
                            &mut scratch,
                        );
                        cur_row += sub_rows;
                    }
                }
            }
        });

        let inf_row = earliest_inf_row.load(Ordering::Relaxed);
        if inf_row != usize::MAX
            && let Some((col, val)) = matrix.first_inf_in_row(inf_row)
        {
            return Err(ArborError::InvalidFloat {
                context,
                index: inf_row * self.n_features + col,
                value: val,
            });
        }
        Ok(())
    }

    fn eval_interactions_matrix<M: MatrixRows>(
        &self,
        matrix: &M,
        out: &mut [f64],
        pool: &ThreadPool,
        context: &'static str,
    ) -> Result<()> {
        let n_rows = matrix.n_rows();
        if n_rows == 0 {
            return Ok(());
        }
        let row_stride = self.num_outputs * (self.n_features * self.n_features + 1);
        let sub_tile = interaction_tile_rows(self.num_outputs, self.n_features);
        let sub_tile_elems = sub_tile * row_stride;
        let min_grain = shap_min_grain(n_rows, self.interaction_work_per_row);
        let active_threads = pool.num_threads().min(n_rows.div_ceil(min_grain.max(1)));
        let align_rows = interaction_cache_line_align_rows(row_stride);

        let outer_tile_rows = if active_threads <= 1 {
            n_rows
        } else {
            let target_tile =
                (n_rows / active_threads.saturating_mul(4)).clamp(1, DYNAMIC_ROW_TILE_MAX);
            target_tile
                .max(align_rows)
                .max(n_rows.div_ceil(MAX_STACK_TILES))
                .next_multiple_of(align_rows)
        };
        let n_tiles = n_rows.div_ceil(outer_tile_rows);
        let workers = active_threads.min(n_tiles);

        if self.can_use_fast_interaction_inline(sub_tile) {
            return if self.max_nq <= 4 {
                self.eval_interactions_matrix_fast_inline::<INTER_INLINE_PCACHE_NQ4, M>(
                    matrix,
                    out,
                    pool,
                    row_stride,
                    outer_tile_rows,
                    sub_tile_elems,
                    n_tiles,
                    workers,
                    context,
                )
            } else {
                self.eval_interactions_matrix_fast_inline::<INTER_INLINE_PCACHE_NQ8, M>(
                    matrix,
                    out,
                    pool,
                    row_stride,
                    outer_tile_rows,
                    sub_tile_elems,
                    n_tiles,
                    workers,
                    context,
                )
            };
        }

        if workers <= 1 {
            return self.eval_interactions_matrix_seq(matrix, out, context);
        }

        let scratch_slots = workers;
        let scratch = PerThreadScratch::try_new_with(scratch_slots, |_| {
            Mutex::new(InteractionScratch::new(
                self.num_outputs,
                self.n_features,
                self.max_depth,
                self.max_nq,
                self.max_tree_features,
                self.max_internal_nodes,
                self.leaf_vector_dim,
                sub_tile,
                self.all_fast_inter,
            ))
        })?;

        let mut slots: [OutChunkSlot<'_>; MAX_STACK_TILES] =
            [const { Mutex::new(None) }; MAX_STACK_TILES];
        let mut rest = out;
        let mut row_offset = 0usize;
        let mut tile_idx = 0usize;
        while row_offset < n_rows {
            let chunk_rows = outer_tile_rows.min(n_rows - row_offset);
            let (head, tail) = rest.split_at_mut(chunk_rows * row_stride);
            set_slot(&mut slots[tile_idx], (row_offset, head));
            row_offset += chunk_rows;
            rest = tail;
            tile_idx += 1;
        }
        debug_assert_eq!(tile_idx, n_tiles);

        let next_tile = AtomicUsize::new(0);
        let earliest_inf_row = AtomicUsize::new(usize::MAX);
        let earliest_cat_err = AtomicUsize::new(usize::MAX);
        pool.broadcast_up_to(workers, |tid, _active| {
            let Some(ws_mutex) = scratch.get(tid) else {
                return;
            };
            let mut ws = match ws_mutex.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            loop {
                let idx = next_tile.fetch_add(1, Ordering::Relaxed);
                if idx >= n_tiles {
                    break;
                }
                if let Some((start_row, chunk)) = take_slot(&slots[idx]) {
                    let chunk_rows = chunk.len() / row_stride;
                    if !matrix.validate_rows_no_inf(
                        start_row,
                        start_row + chunk_rows,
                        &earliest_inf_row,
                    ) {
                        continue;
                    }
                    if start_row >= earliest_cat_err.load(Ordering::Relaxed) {
                        continue;
                    }
                    let mut cur_row = start_row;
                    for sub_chunk in chunk.chunks_mut(sub_tile_elems) {
                        if cur_row >= earliest_inf_row.load(Ordering::Relaxed)
                            || cur_row >= earliest_cat_err.load(Ordering::Relaxed)
                        {
                            break;
                        }
                        let sub_rows = sub_chunk.len() / row_stride;
                        if let Err((bad_row, _)) = eval_tile_interactions(
                            &self.trees,
                            &self.expected_values,
                            &self.active_feats_per_output,
                            self.n_features,
                            self.dynamic_rule.as_ref(),
                            matrix,
                            cur_row,
                            sub_chunk,
                            &mut ws,
                        ) {
                            earliest_cat_err.fetch_min(bad_row, Ordering::Relaxed);
                            break;
                        }
                        cur_row += sub_rows;
                    }
                }
            }
        });

        let inf_row = earliest_inf_row.load(Ordering::Relaxed);
        if inf_row != usize::MAX
            && let Some((col, val)) = matrix.first_inf_in_row(inf_row)
        {
            return Err(ArborError::InvalidFloat {
                context,
                index: inf_row * self.n_features + col,
                value: val,
            });
        }

        let failed_row = earliest_cat_err.load(Ordering::Relaxed);
        if failed_row != usize::MAX {
            let mut tmp = vec![0.0_f64; row_stride];
            let mut local_ws = InteractionScratch::new(
                self.num_outputs,
                self.n_features,
                self.max_depth,
                self.max_nq,
                self.max_tree_features,
                self.max_internal_nodes,
                self.leaf_vector_dim,
                1,
                self.all_fast_inter,
            );
            if let Err(err) = eval_row_interactions(
                &self.trees,
                &self.expected_values,
                &self.active_feats_per_output,
                self.n_features,
                self.dynamic_rule.as_ref(),
                matrix.row(failed_row),
                &mut local_ws,
                &mut tmp,
            ) {
                return Err(attach_row_context(err, failed_row, context));
            }
        }
        Ok(())
    }
}

/// Counts empirical background leaf hits and compiles all trees for `from_background_cover`.
fn count_and_compile_trees<M: MatrixRows>(
    raw_trees: &[arborsum_core::FlatTree],
    matrix: &M,
    pool: &ThreadPool,
    context: &'static str,
    out: &mut Vec<CompiledShapTree>,
) -> Result<()> {
    let n_rows = matrix.n_rows();
    let n_trees = raw_trees.len();
    if n_trees == 0 {
        return Ok(());
    }

    let run_parallel =
        pool.num_threads() > 1 && n_trees > 1 && n_rows.saturating_mul(n_trees) >= 4096;
    if !run_parallel {
        let mut counts = Vec::new();
        for (t_idx, tree) in raw_trees.iter().enumerate() {
            counts.clear();
            counts.resize(tree.num_nodes(), 0);
            if !try_count_flat_numerical_hits(tree, matrix, &mut counts) {
                for r in 0..n_rows {
                    let leaf = route_row_to_leaf(tree, matrix.row(r))
                        .map_err(|e| attach_row_context(e, r, context))?;
                    counts[leaf] += 1;
                }
            }
            out.push(compile_tree_from_leaf_counts(tree, &counts, t_idx)?);
        }
        return Ok(());
    }

    let slots: Vec<Mutex<Option<Result<CompiledShapTree>>>> =
        (0..n_trees).map(|_| Mutex::new(None)).collect();
    let earliest_err_row = AtomicUsize::new(usize::MAX);

    pool.for_each_dynamic(n_trees, 1, |_tid, range| {
        let mut counts = Vec::new();
        for t_idx in range {
            let tree = &raw_trees[t_idx];
            counts.clear();
            counts.resize(tree.num_nodes(), 0);
            let mut tree_err = None;
            if !try_count_flat_numerical_hits(tree, matrix, &mut counts) {
                for r in 0..n_rows {
                    if r >= earliest_err_row.load(Ordering::Relaxed) {
                        break;
                    }
                    match route_row_to_leaf(tree, matrix.row(r)) {
                        Ok(leaf) => counts[leaf] += 1,
                        Err(e) => {
                            earliest_err_row.fetch_min(r, Ordering::Relaxed);
                            tree_err = Some(attach_row_context(e, r, context));
                            break;
                        }
                    }
                }
            }
            let res = match tree_err {
                Some(e) => Err(e),
                None => compile_tree_from_leaf_counts(tree, &counts, t_idx),
            };
            match slots[t_idx].lock() {
                Ok(mut guard) => *guard = Some(res),
                Err(poisoned) => *poisoned.into_inner() = Some(res),
            }
        }
    });

    let failed_row = earliest_err_row.load(Ordering::Relaxed);
    if failed_row != usize::MAX {
        for tree in raw_trees {
            if let Err(e) = route_row_to_leaf(tree, matrix.row(failed_row)) {
                return Err(attach_row_context(e, failed_row, context));
            }
        }
    }

    for (t_idx, slot) in slots.into_iter().enumerate() {
        let taken = match slot.into_inner() {
            Ok(val) => val,
            Err(poisoned) => poisoned.into_inner(),
        };
        match taken {
            Some(Ok(compiled)) => out.push(compiled),
            Some(Err(e)) => return Err(e),
            None => {
                return Err(ArborError::InvalidData {
                    context,
                    reason: format!("internal error: missing compiled tree slot {t_idx}"),
                });
            }
        }
    }
    Ok(())
}

fn count_and_compile_col_major<T: ShapFloat>(
    raw_trees: &[arborsum_core::FlatTree],
    view: ColMajorView<'_, T>,
    pool: &ThreadPool,
    context: &'static str,
    out: &mut Vec<CompiledShapTree>,
) -> Result<()> {
    if let Some(data) = view.contiguous_data() {
        let src = ColMajorContigSource {
            data,
            n_rows: view.n_rows(),
            n_cols: view.n_cols(),
        };
        count_and_compile_trees(raw_trees, &src, pool, context, out)
    } else {
        let src = ColMajorStridedSource { view };
        count_and_compile_trees(raw_trees, &src, pool, context, out)
    }
}

/// Counts empirical background leaf hits in `O(M * D)` per oblivious tree and compiles all trees
/// for `from_background_cover`.
fn count_and_compile_oblivious_trees<M: MatrixRows>(
    raw_trees: &[ObliviousTree],
    matrix: &M,
    pool: &ThreadPool,
    context: &'static str,
    out: &mut Vec<CompiledShapTree>,
) -> Result<()> {
    let n_rows = matrix.n_rows();
    let n_trees = raw_trees.len();
    if n_trees == 0 {
        return Ok(());
    }

    let run_parallel =
        pool.num_threads() > 1 && n_trees > 1 && n_rows.saturating_mul(n_trees) >= 4096;
    if !run_parallel {
        let mut counts = Vec::new();
        for (t_idx, tree) in raw_trees.iter().enumerate() {
            counts.clear();
            counts.resize(1usize << tree.depth(), 0);
            if !try_count_oblivious_numerical_hits(tree, matrix, &mut counts) {
                for r in 0..n_rows {
                    let leaf = route_row_to_oblivious_leaf(tree, matrix.row(r))
                        .map_err(|e| attach_row_context(e, r, context))?;
                    counts[leaf] += 1;
                }
            }
            out.push(compile_oblivious_from_leaf_counts(tree, &counts, t_idx)?);
        }
        return Ok(());
    }

    let slots: Vec<Mutex<Option<Result<CompiledShapTree>>>> =
        (0..n_trees).map(|_| Mutex::new(None)).collect();
    let earliest_err_row = AtomicUsize::new(usize::MAX);

    pool.for_each_dynamic(n_trees, 1, |_tid, range| {
        let mut counts = Vec::new();
        for t_idx in range {
            let tree = &raw_trees[t_idx];
            counts.clear();
            counts.resize(1usize << tree.depth(), 0);
            let mut tree_err = None;
            if !try_count_oblivious_numerical_hits(tree, matrix, &mut counts) {
                for r in 0..n_rows {
                    if r >= earliest_err_row.load(Ordering::Relaxed) {
                        break;
                    }
                    match route_row_to_oblivious_leaf(tree, matrix.row(r)) {
                        Ok(leaf) => counts[leaf] += 1,
                        Err(e) => {
                            earliest_err_row.fetch_min(r, Ordering::Relaxed);
                            tree_err = Some(attach_row_context(e, r, context));
                            break;
                        }
                    }
                }
            }
            let res = match tree_err {
                Some(e) => Err(e),
                None => compile_oblivious_from_leaf_counts(tree, &counts, t_idx),
            };
            match slots[t_idx].lock() {
                Ok(mut guard) => *guard = Some(res),
                Err(poisoned) => *poisoned.into_inner() = Some(res),
            }
        }
    });

    let failed_row = earliest_err_row.load(Ordering::Relaxed);
    if failed_row != usize::MAX {
        for tree in raw_trees {
            if let Err(e) = route_row_to_oblivious_leaf(tree, matrix.row(failed_row)) {
                return Err(attach_row_context(e, failed_row, context));
            }
        }
    }

    for (t_idx, slot) in slots.into_iter().enumerate() {
        let taken = match slot.into_inner() {
            Ok(val) => val,
            Err(poisoned) => poisoned.into_inner(),
        };
        match taken {
            Some(Ok(compiled)) => out.push(compiled),
            Some(Err(e)) => return Err(e),
            None => {
                return Err(ArborError::InvalidData {
                    context,
                    reason: format!("internal error: missing compiled tree slot {t_idx}"),
                });
            }
        }
    }
    Ok(())
}

fn count_and_compile_oblivious_col_major<T: ShapFloat>(
    raw_trees: &[ObliviousTree],
    view: ColMajorView<'_, T>,
    pool: &ThreadPool,
    context: &'static str,
    out: &mut Vec<CompiledShapTree>,
) -> Result<()> {
    if let Some(data) = view.contiguous_data() {
        let src = ColMajorContigSource {
            data,
            n_rows: view.n_rows(),
            n_cols: view.n_cols(),
        };
        count_and_compile_oblivious_trees(raw_trees, &src, pool, context, out)
    } else {
        let src = ColMajorStridedSource { view };
        count_and_compile_oblivious_trees(raw_trees, &src, pool, context, out)
    }
}

/// Exact Interventional TreeSHAP explainer (Lundberg et al., Nature MI 2020 Algorithm 3) for the
/// interventional coalition game `v_x(S) = (1 / M) * sum_{m=0}^{M-1} f(x_S, z^(m)_{~S})`.
///
/// Requires **zero** cover metadata on `ensemble` (explaining imported XGBoost `.json` models,
/// vector-leaf [`FlatTree`](arborsum_core::FlatTree)s, and [`ObliviousTree`]s natively),
/// satisfies Efficiency `phi_{0, k} + sum_j phi_{j, k}(x) == f_raw_k(x)` to `< 1e-12`, and
/// matches the `O(2^p)` interventional brute-force oracle to `< 1e-12`.
#[derive(Clone, Debug)]
pub struct InterventionalTreeShapExplainer {
    n_features: usize,
    num_outputs: usize,
    leaf_vector_dim: usize,
    max_depth: usize,
    max_tree_features: usize,
    n_bg: usize,
    work_per_row: usize,
    parallelism: ParallelismConfig,
    expected_values: Vec<f64>,
    trees: Vec<IntCompiledTree>,
    beta_weights: BetaWeightTable,
}

impl InterventionalTreeShapExplainer {
    /// Compiles an [`InterventionalTreeShapExplainer`] over `ensemble` and reference dataset
    /// `background` (`M >= 1` rows, `n_cols == ensemble.n_features()`).
    pub fn new(
        ensemble: &TreeEnsemble,
        background: RowBlockView<'_>,
        parallelism: ParallelismConfig,
    ) -> Result<Self> {
        const CTX: &str = "InterventionalTreeShapExplainer::new";
        validate_parallelism(&parallelism)?;
        let n_features = ensemble.n_features();
        if background.n_cols() != n_features {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: n_features,
                actual: background.n_cols(),
            });
        }
        let n_bg = background.n_rows();
        let total_cells = n_bg
            .checked_mul(n_features)
            .ok_or_else(|| ArborError::InvalidData {
                context: CTX,
                reason: format!("background size {n_bg} * {n_features} overflows usize"),
            })?;

        let pool = ThreadPool::from_config(&parallelism)?;
        validate_block_no_inf(background, &pool, CTX)?;

        // Materialize contiguous row-major `f64` background cache for fast O(1) inner-loop access.
        let mut background_f64 = vec![0.0_f64; total_cells];
        background.copy_to_row_major_f64(&mut background_f64)?;

        // Compute exact expected raw predictions `phi_{0, k} = base_scores[k] + (1/M) sum_m sum_t f_{t,k}(z^m)`
        // in strict ascending `(t, m)` order for `0`-ULP determinism across thread counts.
        let num_outputs = ensemble.num_outputs();
        let leaf_vector_dim = ensemble.leaf_vector_dim() as usize;
        let mut expected_values = ensemble.base_scores().to_vec();
        let inv_m = 1.0 / (n_bg as f64);

        let mut trees = Vec::with_capacity(ensemble.num_trees());
        let mut max_depth = 0usize;
        let mut max_tree_features = 0usize;
        let mut total_depth = 0usize;

        match ensemble.tree_storage() {
            EnsembleTrees::Flat(raw_trees) => {
                let mut tree_sums = vec![0.0_f64; leaf_vector_dim];
                for (t_idx, tree) in raw_trees.iter().enumerate() {
                    let nodes = tree.nodes();
                    if leaf_vector_dim == 1 {
                        let mut tree_sum = 0.0_f64;
                        for m in 0..n_bg {
                            let z_row = &background_f64[m * n_features..(m + 1) * n_features];
                            let leaf = route_row_to_leaf(tree, z_row)
                                .map_err(|e| attach_row_context(e, m, CTX))?;
                            tree_sum += nodes[leaf].leaf_value();
                        }
                        expected_values[t_idx % num_outputs] += tree_sum * inv_m;
                    } else {
                        let slab = tree.leaf_values().ok_or_else(|| ArborError::InvalidData {
                            context: CTX,
                            reason: format!(
                                "vector-leaf flat tree {t_idx} missing leaf_values slab"
                            ),
                        })?;
                        tree_sums.fill(0.0);
                        for m in 0..n_bg {
                            let z_row = &background_f64[m * n_features..(m + 1) * n_features];
                            let leaf = route_row_to_leaf(tree, z_row)
                                .map_err(|e| attach_row_context(e, m, CTX))?;
                            let lid = nodes[leaf].leaf_id() as usize;
                            let base = lid * leaf_vector_dim;
                            for k in 0..leaf_vector_dim {
                                tree_sums[k] += slab[base + k];
                            }
                        }
                        for k in 0..leaf_vector_dim {
                            expected_values[k] += tree_sums[k] * inv_m;
                        }
                    }

                    let compiled =
                        IntCompiledTree::from_flat(tree, &background_f64, n_bg, n_features, CTX)?;
                    if compiled.max_depth() > max_depth {
                        max_depth = compiled.max_depth();
                    }
                    if compiled.num_local_features() > max_tree_features {
                        max_tree_features = compiled.num_local_features();
                    }
                    total_depth = total_depth.saturating_add(
                        compiled
                            .num_internal_nodes()
                            .max(1)
                            .saturating_mul(leaf_vector_dim),
                    );
                    trees.push(compiled);
                }
            }
            EnsembleTrees::Oblivious(raw_trees) => {
                let mut tree_sums = vec![0.0_f64; leaf_vector_dim];
                for (t_idx, tree) in raw_trees.iter().enumerate() {
                    let lv = tree.leaf_values();
                    if leaf_vector_dim == 1 {
                        let mut tree_sum = 0.0_f64;
                        for m in 0..n_bg {
                            let z_row = &background_f64[m * n_features..(m + 1) * n_features];
                            let leaf = route_row_to_oblivious_leaf(tree, z_row)
                                .map_err(|e| attach_row_context(e, m, CTX))?;
                            tree_sum += lv[leaf];
                        }
                        expected_values[t_idx % num_outputs] += tree_sum * inv_m;
                    } else {
                        tree_sums.fill(0.0);
                        for m in 0..n_bg {
                            let z_row = &background_f64[m * n_features..(m + 1) * n_features];
                            let leaf = route_row_to_oblivious_leaf(tree, z_row)
                                .map_err(|e| attach_row_context(e, m, CTX))?;
                            let base = leaf * leaf_vector_dim;
                            for k in 0..leaf_vector_dim {
                                tree_sums[k] += lv[base + k];
                            }
                        }
                        for k in 0..leaf_vector_dim {
                            expected_values[k] += tree_sums[k] * inv_m;
                        }
                    }

                    let compiled = IntCompiledTree::from_oblivious(
                        tree,
                        &background_f64,
                        n_bg,
                        n_features,
                        CTX,
                    )?;
                    if compiled.max_depth() > max_depth {
                        max_depth = compiled.max_depth();
                    }
                    if compiled.num_local_features() > max_tree_features {
                        max_tree_features = compiled.num_local_features();
                    }
                    total_depth = total_depth.saturating_add(
                        compiled
                            .num_internal_nodes()
                            .max(1)
                            .saturating_mul(leaf_vector_dim),
                    );
                    trees.push(compiled);
                }
            }
        }

        let n_chunks = n_bg.div_ceil(64);
        let work_per_row = if trees.is_empty() {
            0
        } else {
            total_depth
                .saturating_mul(n_chunks)
                .div_ceil(REF_INTERVENTIONAL_TREE_NODES)
                .max(trees.len().saturating_mul(n_chunks))
        };
        let beta_weights = BetaWeightTable::new(max_depth);

        Ok(Self {
            n_features,
            num_outputs,
            leaf_vector_dim,
            max_depth,
            max_tree_features,
            n_bg,
            work_per_row,
            parallelism,
            expected_values,
            trees,
            beta_weights,
        })
    }

    /// Number of input features expected by the explained ensemble (`>= 1`).
    #[inline]
    pub const fn n_features(&self) -> usize {
        self.n_features
    }

    /// Number of outputs per sample (`>= 1`).
    #[inline]
    pub const fn num_outputs(&self) -> usize {
        self.num_outputs
    }

    /// Number of reference background rows `M` (`>= 1`).
    #[inline]
    pub const fn background_rows(&self) -> usize {
        self.n_bg
    }

    /// Expected raw prediction `phi_{0, k}^int` per output (`len == num_outputs()`).
    #[inline]
    pub fn expected_values(&self) -> &[f64] {
        &self.expected_values
    }

    /// Pre-allocates a reusable [`ShapWorkspace`] sized for `max_threads` worker threads.
    pub fn allocate_workspace(&self, max_threads: usize) -> Result<ShapWorkspace> {
        ShapWorkspace::new_interventional(
            max_threads,
            self.max_depth,
            self.max_tree_features,
            self.leaf_vector_dim,
        )
    }

    /// Single-row zero-allocation interventional SHAP explanation for an `f32` row into `out`
    /// (`len == num_outputs() * (n_features() + 1)`).
    pub fn explain_row_f32_into(&self, row: &[f32], out: &mut [f64]) -> Result<()> {
        const CTX: &str = "InterventionalTreeShapExplainer::explain_row_f32_into";
        validate_single_row_no_inf(row, self.n_features, CTX)?;
        self.validate_single_out_len(out.len(), CTX)?;
        self.explain_single_row_no_alloc(row, out)
    }

    /// Single-row zero-allocation interventional SHAP explanation for an `f64` row into `out`
    /// (`len == num_outputs() * (n_features() + 1)`).
    pub fn explain_row_f64_into(&self, row: &[f64], out: &mut [f64]) -> Result<()> {
        const CTX: &str = "InterventionalTreeShapExplainer::explain_row_f64_into";
        validate_single_row_no_inf(row, self.n_features, CTX)?;
        self.validate_single_out_len(out.len(), CTX)?;
        self.explain_single_row_no_alloc(row, out)
    }

    /// Strictly zero-heap-allocation parallel batch interventional explanation using a
    /// pre-allocated [`ShapWorkspace`] and [`ThreadPool`].
    pub fn explain_block_with_workspace_into(
        &self,
        view: RowBlockView<'_>,
        out: &mut [f64],
        workspace: &mut ShapWorkspace,
        pool: &ThreadPool,
    ) -> Result<()> {
        const CTX: &str = "InterventionalTreeShapExplainer::explain_block_with_workspace_into";
        self.validate_batch_shapes(view.n_rows(), view.n_cols(), out.len(), CTX)?;
        self.validate_workspace(workspace, pool.num_threads(), CTX)?;

        match view {
            RowBlockView::RowMajorF32(v) => {
                let src = RowMajorSource {
                    data: v.data(),
                    n_rows: v.n_rows(),
                    n_cols: v.n_cols(),
                };
                self.eval_matrix_with_workspace(&src, out, workspace, pool, CTX)
            }
            RowBlockView::RowMajorF64(v) => {
                let src = RowMajorSource {
                    data: v.data(),
                    n_rows: v.n_rows(),
                    n_cols: v.n_cols(),
                };
                self.eval_matrix_with_workspace(&src, out, workspace, pool, CTX)
            }
            RowBlockView::ColMajorF32(v) => {
                self.eval_col_major_with_workspace(v, out, workspace, pool, CTX)
            }
            RowBlockView::ColMajorF64(v) => {
                self.eval_col_major_with_workspace(v, out, workspace, pool, CTX)
            }
            RowBlockView::CsrF32(v) => {
                let src = CsrSource {
                    n_rows: v.n_rows(),
                    base: v.base_offset(),
                    indptr: v.indptr(),
                    indices: v.indices(),
                    values: v.values(),
                };
                self.eval_matrix_with_workspace(&src, out, workspace, pool, CTX)
            }
            RowBlockView::CsrF64(v) => {
                let src = CsrSource {
                    n_rows: v.n_rows(),
                    base: v.base_offset(),
                    indptr: v.indptr(),
                    indices: v.indices(),
                    values: v.values(),
                };
                self.eval_matrix_with_workspace(&src, out, workspace, pool, CTX)
            }
        }
    }

    /// Parallel batch interventional explanation into caller-supplied `out`, allocating a
    /// temporary [`ShapWorkspace`] once for `pool.num_threads()`.
    pub fn explain_block_into(
        &self,
        view: RowBlockView<'_>,
        out: &mut [f64],
        pool: &ThreadPool,
    ) -> Result<()> {
        let mut workspace = self.allocate_workspace(pool.num_threads())?;
        self.explain_block_with_workspace_into(view, out, &mut workspace, pool)
    }

    /// Allocates and returns batch interventional SHAP attributions of length
    /// `view.n_rows() * num_outputs() * (n_features() + 1)`.
    pub fn explain_block(&self, view: RowBlockView<'_>) -> Result<Vec<f64>> {
        if view.n_cols() != self.n_features {
            return Err(ArborError::ShapeMismatch {
                context: "InterventionalTreeShapExplainer::explain_block",
                expected: self.n_features,
                actual: view.n_cols(),
            });
        }
        let out_len = ShapOutputLayout {
            n_rows: view.n_rows(),
            n_features: self.n_features,
        }
        .checked_multi_output_buffer_len(self.num_outputs)?;
        let pool = ThreadPool::from_config(&self.parallelism)?;
        let mut out = vec![0.0_f64; out_len];
        self.explain_block_into(view, &mut out, &pool)?;
        Ok(out)
    }

    fn validate_single_out_len(&self, out_len: usize, context: &'static str) -> Result<()> {
        let expected = ShapOutputLayout {
            n_rows: 1,
            n_features: self.n_features,
        }
        .checked_multi_output_buffer_len(self.num_outputs)?;
        if out_len != expected {
            return Err(ArborError::ShapeMismatch {
                context,
                expected,
                actual: out_len,
            });
        }
        Ok(())
    }

    fn validate_batch_shapes(
        &self,
        n_rows: usize,
        n_cols: usize,
        out_len: usize,
        context: &'static str,
    ) -> Result<()> {
        if n_cols != self.n_features {
            return Err(ArborError::ShapeMismatch {
                context,
                expected: self.n_features,
                actual: n_cols,
            });
        }
        let expected_out = ShapOutputLayout {
            n_rows,
            n_features: self.n_features,
        }
        .checked_multi_output_buffer_len(self.num_outputs)?;
        if out_len != expected_out {
            return Err(ArborError::ShapeMismatch {
                context,
                expected: expected_out,
                actual: out_len,
            });
        }
        Ok(())
    }

    fn validate_workspace(
        &self,
        workspace: &ShapWorkspace,
        pool_threads: usize,
        context: &'static str,
    ) -> Result<()> {
        if workspace.max_threads < pool_threads {
            return Err(ArborError::ShapeMismatch {
                context,
                expected: pool_threads,
                actual: workspace.max_threads,
            });
        }
        if !workspace.supports_interventional {
            return Err(ArborError::InvalidData {
                context,
                reason: "workspace was not allocated for InterventionalTreeShapExplainer"
                    .to_string(),
            });
        }
        if workspace.max_depth < self.max_depth
            || workspace.max_tree_features < self.max_tree_features
            || workspace.max_leaf_dim < self.leaf_vector_dim
        {
            return Err(ArborError::InvalidData {
                context,
                reason: format!(
                    "workspace capacity (max_depth={}, max_tree_features={}, max_leaf_dim={}) is smaller than explainer requirements ({}, {}, {})",
                    workspace.max_depth,
                    workspace.max_tree_features,
                    workspace.max_leaf_dim,
                    self.max_depth,
                    self.max_tree_features,
                    self.leaf_vector_dim
                ),
            });
        }
        Ok(())
    }

    #[inline]
    fn init_row_out(&self, out_row: &mut [f64]) {
        let stride = self.n_features + 1;
        out_row.fill(0.0);
        for (k, &ev) in self.expected_values.iter().enumerate() {
            out_row[k * stride + self.n_features] = ev;
        }
    }

    fn explain_single_row_no_alloc<R: RowHandle>(&self, row: R, out_row: &mut [f64]) -> Result<()> {
        self.init_row_out(out_row);
        if self.trees.is_empty() {
            return Ok(());
        }
        let stride = self.n_features + 1;
        let is_vector = self.leaf_vector_dim > 1;
        let popcnt_backend = resolve_shap_popcnt_backend(ShapPopcntBackend::Auto);
        if !is_vector
            && self.max_depth <= INT_STACK_MAX_DEPTH
            && self.max_tree_features <= INT_STACK_MAX_FEATS
        {
            let mut feat_slot = [u16::MAX; INT_STACK_MAX_FEATS];
            let mut x_local = [0.0_f64; INT_STACK_MAX_FEATS];
            let mut phi_local = [0.0_f64; INT_STACK_MAX_FEATS];
            let mut sref = IntScratchRef {
                feat_slot: &mut feat_slot,
                x_local: &mut x_local,
                phi_local: &mut phi_local,
                deep_path_lf: &mut [],
                deep_x_ok: &mut [],
                deep_z_ok: &mut [],
                deep_pos_lf: &mut [],
                deep_pos_masks: &mut [],
                deep_pos_sums: &mut [],
                deep_cnt: &mut [],
                deep_nz_cnt: &mut [],
                deep_nz_wpos: &mut [],
                deep_stack: &mut [],
            };
            for (t_idx, tree) in self.trees.iter().enumerate() {
                let k = t_idx % self.num_outputs;
                let phi = &mut out_row[k * stride..k * stride + self.n_features];
                eval_tree_interventional_with_backend(
                    tree,
                    row,
                    self.n_bg,
                    &self.beta_weights,
                    popcnt_backend,
                    &mut sref,
                    phi,
                )?;
            }
        } else if is_vector
            && self.max_depth <= INT_STACK_MAX_DEPTH
            && self.max_tree_features <= INT_VEC_STACK_MAX_FEATS
            && self.leaf_vector_dim <= INT_VEC_STACK_MAX_DIM
        {
            let mut feat_slot = [u16::MAX; INT_VEC_STACK_MAX_FEATS];
            let mut x_local = [0.0_f64; INT_VEC_STACK_MAX_FEATS];
            let mut phi_local = [0.0_f64; INT_VEC_STACK_MAX_FEATS * INT_VEC_STACK_MAX_DIM];
            let mut sref = IntScratchRef {
                feat_slot: &mut feat_slot,
                x_local: &mut x_local,
                phi_local: &mut phi_local,
                deep_path_lf: &mut [],
                deep_x_ok: &mut [],
                deep_z_ok: &mut [],
                deep_pos_lf: &mut [],
                deep_pos_masks: &mut [],
                deep_pos_sums: &mut [],
                deep_cnt: &mut [],
                deep_nz_cnt: &mut [],
                deep_nz_wpos: &mut [],
                deep_stack: &mut [],
            };
            for tree in &self.trees {
                eval_tree_interventional_vec_with_backend(
                    tree,
                    row,
                    self.n_bg,
                    &self.beta_weights,
                    popcnt_backend,
                    &mut sref,
                    stride,
                    out_row,
                )?;
            }
        } else {
            let mut scratch = InterventionalScratch::new(
                self.max_depth,
                self.max_tree_features,
                self.leaf_vector_dim,
            );
            let mut sref = scratch.as_ref_mut();
            if !is_vector {
                for (t_idx, tree) in self.trees.iter().enumerate() {
                    let k = t_idx % self.num_outputs;
                    let phi = &mut out_row[k * stride..k * stride + self.n_features];
                    eval_tree_interventional_with_backend(
                        tree,
                        row,
                        self.n_bg,
                        &self.beta_weights,
                        popcnt_backend,
                        &mut sref,
                        phi,
                    )?;
                }
            } else {
                for tree in &self.trees {
                    eval_tree_interventional_vec_with_backend(
                        tree,
                        row,
                        self.n_bg,
                        &self.beta_weights,
                        popcnt_backend,
                        &mut sref,
                        stride,
                        out_row,
                    )?;
                }
            }
        }
        Ok(())
    }

    fn eval_single_row_with_worker_scratch<R: RowHandle>(
        &self,
        row: R,
        out_row: &mut [f64],
        ws: &mut ShapWorkerScratch,
    ) -> Result<()> {
        self.init_row_out(out_row);
        if self.trees.is_empty() {
            return Ok(());
        }
        let Some(int_scratch) = ws.interventional.as_mut() else {
            return Err(ArborError::InvalidData {
                context: "InterventionalTreeShapExplainer::eval_single_row_with_worker_scratch",
                reason: "workspace missing interventional scratch".to_string(),
            });
        };
        let stride = self.n_features + 1;
        let popcnt_backend = resolve_shap_popcnt_backend(ShapPopcntBackend::Auto);
        let mut sref = int_scratch.as_ref_mut();
        if self.leaf_vector_dim == 1 {
            for (t_idx, tree) in self.trees.iter().enumerate() {
                let k = t_idx % self.num_outputs;
                let phi = &mut out_row[k * stride..k * stride + self.n_features];
                eval_tree_interventional_with_backend(
                    tree,
                    row,
                    self.n_bg,
                    &self.beta_weights,
                    popcnt_backend,
                    &mut sref,
                    phi,
                )?;
            }
        } else {
            for tree in &self.trees {
                eval_tree_interventional_vec_with_backend(
                    tree,
                    row,
                    self.n_bg,
                    &self.beta_weights,
                    popcnt_backend,
                    &mut sref,
                    stride,
                    out_row,
                )?;
            }
        }
        Ok(())
    }

    fn eval_col_major_with_workspace<T: ShapFloat>(
        &self,
        view: ColMajorView<'_, T>,
        out: &mut [f64],
        workspace: &mut ShapWorkspace,
        pool: &ThreadPool,
        context: &'static str,
    ) -> Result<()> {
        if let Some(data) = view.contiguous_data() {
            let src = ColMajorContigSource {
                data,
                n_rows: view.n_rows(),
                n_cols: view.n_cols(),
            };
            self.eval_matrix_with_workspace(&src, out, workspace, pool, context)
        } else {
            let src = ColMajorStridedSource { view };
            self.eval_matrix_with_workspace(&src, out, workspace, pool, context)
        }
    }

    fn eval_tile_with_worker_scratch<M: MatrixRows>(
        &self,
        matrix: &M,
        tile_start: usize,
        tile_out: &mut [f64],
        ws: &mut ShapWorkerScratch,
        earliest_cat_err: &AtomicUsize,
    ) {
        let row_stride = self.num_outputs * (self.n_features + 1);
        for out_row in tile_out.chunks_exact_mut(row_stride) {
            self.init_row_out(out_row);
        }
        if self.trees.is_empty() {
            return;
        }
        let Some(int_scratch) = ws.interventional.as_mut() else {
            earliest_cat_err.fetch_min(tile_start, Ordering::Relaxed);
            return;
        };
        debug_assert!(int_scratch.max_depth() >= self.max_depth);
        debug_assert!(int_scratch.max_tree_features() >= self.max_tree_features);
        debug_assert!(int_scratch.max_leaf_dim() >= self.leaf_vector_dim);
        let stride = self.n_features + 1;
        let popcnt_backend = resolve_shap_popcnt_backend(ShapPopcntBackend::Auto);
        let mut sref = int_scratch.as_ref_mut();
        if self.leaf_vector_dim == 1 {
            if self.num_outputs == 1 {
                for tree in &self.trees {
                    for (local_r, out_row) in tile_out.chunks_exact_mut(row_stride).enumerate() {
                        let global_r = tile_start + local_r;
                        if global_r >= earliest_cat_err.load(Ordering::Relaxed) {
                            break;
                        }
                        let phi = &mut out_row[..self.n_features];
                        if eval_tree_interventional_with_backend(
                            tree,
                            matrix.row(global_r),
                            self.n_bg,
                            &self.beta_weights,
                            popcnt_backend,
                            &mut sref,
                            phi,
                        )
                        .is_err()
                        {
                            earliest_cat_err.fetch_min(global_r, Ordering::Relaxed);
                            break;
                        }
                    }
                }
            } else {
                for (t_idx, tree) in self.trees.iter().enumerate() {
                    let k = t_idx % self.num_outputs;
                    let k_off = k * stride;
                    for (local_r, out_row) in tile_out.chunks_exact_mut(row_stride).enumerate() {
                        let global_r = tile_start + local_r;
                        if global_r >= earliest_cat_err.load(Ordering::Relaxed) {
                            break;
                        }
                        let phi = &mut out_row[k_off..k_off + self.n_features];
                        if eval_tree_interventional_with_backend(
                            tree,
                            matrix.row(global_r),
                            self.n_bg,
                            &self.beta_weights,
                            popcnt_backend,
                            &mut sref,
                            phi,
                        )
                        .is_err()
                        {
                            earliest_cat_err.fetch_min(global_r, Ordering::Relaxed);
                            break;
                        }
                    }
                }
            }
        } else {
            for tree in &self.trees {
                for (local_r, out_row) in tile_out.chunks_exact_mut(row_stride).enumerate() {
                    let global_r = tile_start + local_r;
                    if global_r >= earliest_cat_err.load(Ordering::Relaxed) {
                        break;
                    }
                    if eval_tree_interventional_vec_with_backend(
                        tree,
                        matrix.row(global_r),
                        self.n_bg,
                        &self.beta_weights,
                        popcnt_backend,
                        &mut sref,
                        stride,
                        out_row,
                    )
                    .is_err()
                    {
                        earliest_cat_err.fetch_min(global_r, Ordering::Relaxed);
                        break;
                    }
                }
            }
        }
    }

    fn eval_matrix_with_workspace<M: MatrixRows>(
        &self,
        matrix: &M,
        out: &mut [f64],
        workspace: &mut ShapWorkspace,
        pool: &ThreadPool,
        context: &'static str,
    ) -> Result<()> {
        let n_rows = matrix.n_rows();
        let row_stride = self.num_outputs * (self.n_features + 1);
        let min_grain = shap_min_grain(n_rows, self.work_per_row);
        let active_threads = pool.num_threads().min(n_rows.div_ceil(min_grain.max(1)));
        let min_tile_rows = shap_min_tile_rows(n_rows, row_stride, active_threads);
        let earliest_inf_row = AtomicUsize::new(usize::MAX);
        let earliest_cat_err = AtomicUsize::new(usize::MAX);
        let tile_elems = SHAP_L1_ROW_TILE * row_stride;

        parallel_rows_with_scratch(
            pool,
            &mut workspace.scratch,
            n_rows,
            row_stride,
            min_grain,
            min_tile_rows,
            out,
            |start_row, chunk, ws| {
                let chunk_rows = chunk.len() / row_stride;
                if !matrix.validate_rows_no_inf(
                    start_row,
                    start_row + chunk_rows,
                    &earliest_inf_row,
                ) {
                    return;
                }
                if start_row >= earliest_cat_err.load(Ordering::Relaxed) {
                    return;
                }
                let mut cur_row = start_row;
                for sub_chunk in chunk.chunks_mut(tile_elems) {
                    if cur_row >= earliest_inf_row.load(Ordering::Relaxed)
                        || cur_row >= earliest_cat_err.load(Ordering::Relaxed)
                    {
                        break;
                    }
                    let sub_rows = sub_chunk.len() / row_stride;
                    self.eval_tile_with_worker_scratch(
                        matrix,
                        cur_row,
                        sub_chunk,
                        ws,
                        &earliest_cat_err,
                    );
                    cur_row += sub_rows;
                }
            },
        )?;

        let inf_row = earliest_inf_row.load(Ordering::Relaxed);
        if inf_row != usize::MAX
            && let Some((col, val)) = matrix.first_inf_in_row(inf_row)
        {
            return Err(ArborError::InvalidFloat {
                context,
                index: inf_row * self.n_features + col,
                value: val,
            });
        }

        let failed_row = earliest_cat_err.load(Ordering::Relaxed);
        if failed_row != usize::MAX
            && let Some(ws) = workspace.scratch.get_mut(0)
            && let Err(err) = self.eval_single_row_with_worker_scratch(
                matrix.row(failed_row),
                &mut out[..row_stride],
                ws,
            )
        {
            return Err(attach_row_context(err, failed_row, context));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use arborsum_core::{FlatTree, LEAF_NODE_INDEX, PostTransform, TreeNode, TreeNodeStat};

    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn public_explainers_and_workspace_are_send_sync() {
        assert_send_sync::<TreeShapExplainer>();
        assert_send_sync::<InterventionalTreeShapExplainer>();
        assert_send_sync::<ShapWorkspace>();
    }

    #[test]
    fn empty_and_stump_ensembles_satisfy_efficiency_exactly() {
        let empty = TreeEnsemble::try_new(3, vec![1.25, -0.5], PostTransform::Identity, Vec::new())
            .expect("empty ensemble");
        let exp = TreeShapExplainer::from_ensemble(&empty).expect("explainer");
        assert_eq!(exp.num_trees(), 0);
        assert_eq!(exp.max_depth(), 0);
        assert_eq!(exp.expected_values(), &[1.25, -0.5]);
        let row = [1.0_f64, 2.0, 3.0];
        let out = exp.explain_row_f64(&row).expect("explain");
        assert_eq!(out, vec![0.0, 0.0, 0.0, 1.25, 0.0, 0.0, 0.0, -0.5]);

        let stump = FlatTree::try_stump(
            3,
            2.75,
            Some(TreeNodeStat {
                sum_hess: 10.0,
                base_value: 2.75,
                split_gain: 0.0,
                sample_count: 10,
                parent: LEAF_NODE_INDEX,
            }),
        )
        .expect("stump");
        let ens =
            TreeEnsemble::try_new(3, vec![0.5], PostTransform::Identity, vec![stump]).expect("ens");
        let exp_s = TreeShapExplainer::from_ensemble(&ens).expect("exp");
        assert_eq!(exp_s.expected_values(), &[3.25]);
        let out_s = exp_s.explain_row_f64(&row).expect("explain");
        assert_eq!(out_s, vec![0.0, 0.0, 0.0, 3.25]);
    }

    #[test]
    fn stats_none_rejected_with_helpful_diagnostic_and_unlocked_via_background_cover() {
        let nodes = vec![
            TreeNode::numerical_split(0, 0.5, 1, 2, true, 0),
            TreeNode::leaf(-1.0, 0, 1),
            TreeNode::leaf(3.0, 1, 1),
        ];
        let tree = FlatTree::try_new(2, &nodes, None, Vec::new()).expect("stats=None tree");
        let ens =
            TreeEnsemble::try_new(2, vec![0.25], PostTransform::Identity, vec![tree]).expect("ens");

        let err = TreeShapExplainer::from_ensemble(&ens).expect_err("must reject stats==None");
        let msg = err.to_string();
        assert!(msg.contains("from_background_cover"), "msg={msg}");
        assert!(msg.contains("InterventionalTreeShapExplainer"), "msg={msg}");

        let bg = [0.1, 0.0, 0.2, 1.0, 0.9, 2.0, 1.5, 3.0];
        let bg_view = RowMajorView::try_new(&bg, 4, 2).expect("bg");
        let pool = ThreadPool::new(2).expect("pool");
        let exp = TreeShapExplainer::from_background_cover(
            &ens,
            bg_view.into(),
            TreeShapConfig::default(),
            &pool,
        )
        .expect("from_background_cover");
        // 2 rows left (-1.0), 2 rows right (+3.0) -> expected = 0.25 + 1.0 = 1.25
        assert!((exp.expected_values()[0] - 1.25).abs() < 1e-14);
        let out = exp.explain_row_f64(&[0.8, 5.0]).expect("explain");
        assert!((out[0] + out[1] + out[2] - 3.25).abs() < 1e-13);
        assert_eq!(out[1].to_bits(), 0);
    }

    #[test]
    fn auto_algorithm_selects_path_dependent_for_shallow_and_linear_for_deep() {
        fn build_chain_ensemble(depth: usize) -> TreeEnsemble {
            let mut nodes = Vec::with_capacity(2 * depth + 1);
            let mut stats = Vec::with_capacity(2 * depth + 1);
            for d in 0..depth {
                let idx = (2 * d) as u32;
                nodes.push(TreeNode::numerical_split(
                    (d % 3) as u32,
                    0.5,
                    idx + 1,
                    idx + 2,
                    true,
                    d as u8,
                ));
                stats.push(TreeNodeStat {
                    sum_hess: (depth - d + 1) as f64,
                    base_value: 0.0,
                    split_gain: 0.5,
                    sample_count: (depth - d + 1) as u32,
                    parent: if d == 0 { LEAF_NODE_INDEX } else { idx - 2 },
                });
                nodes.push(TreeNode::leaf(d as f64, d as u32, (d + 1) as u8));
                stats.push(TreeNodeStat {
                    sum_hess: 1.0,
                    base_value: d as f64,
                    split_gain: 0.0,
                    sample_count: 1,
                    parent: idx,
                });
            }
            nodes.push(TreeNode::leaf(depth as f64, depth as u32, depth as u8));
            stats.push(TreeNodeStat {
                sum_hess: 1.0,
                base_value: depth as f64,
                split_gain: 0.0,
                sample_count: 1,
                parent: (2 * (depth - 1)) as u32,
            });
            let tree = FlatTree::try_new(3, &nodes, Some(stats), Vec::new()).expect("chain");
            TreeEnsemble::try_new(3, vec![0.0], PostTransform::Identity, vec![tree]).expect("ens")
        }

        // Trivial depth == 1: Auto resolves to PathDependent; explicit Linear override respected.
        let shallow = build_chain_ensemble(1);
        let auto_shallow = TreeShapExplainer::from_ensemble(&shallow).expect("auto shallow");
        let lin_shallow = TreeShapExplainer::new(
            &shallow,
            TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::Linear),
        )
        .expect("lin shallow");
        let pd_shallow = TreeShapExplainer::new(
            &shallow,
            TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::PathDependent),
        )
        .expect("pd shallow");
        assert_eq!(
            auto_shallow.resolved_algorithm(),
            TreeShapAlgorithm::PathDependent
        );
        assert_eq!(lin_shallow.resolved_algorithm(), TreeShapAlgorithm::Linear);
        assert_eq!(
            pd_shallow.resolved_algorithm(),
            TreeShapAlgorithm::PathDependent
        );

        // Depth >= 2 (tested at depth == 2 and depth == 4): Auto resolves to Linear;
        // explicit PathDependent override respected.
        for depth in [2usize, 4] {
            let deep = build_chain_ensemble(depth);
            let auto_deep = TreeShapExplainer::from_ensemble(&deep).expect("auto deep");
            let pd_deep = TreeShapExplainer::new(
                &deep,
                TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::PathDependent),
            )
            .expect("pd deep");
            assert_eq!(auto_deep.resolved_algorithm(), TreeShapAlgorithm::Linear);
            assert_eq!(
                pd_deep.resolved_algorithm(),
                TreeShapAlgorithm::PathDependent
            );

            // Exact numerical parity across Auto, Linear, and PathDependent.
            let x = [0.25, 0.75, 0.1];
            for (a, b) in auto_deep
                .explain_row_f64(&x)
                .expect("a")
                .iter()
                .zip(pd_deep.explain_row_f64(&x).expect("b"))
            {
                assert!((a - b).abs() < 1e-12);
            }
        }

        // Exact numerical parity at depth == 1 across Auto and Linear.
        let x = [0.25, 0.75, 0.1];
        for (a, b) in auto_shallow
            .explain_row_f64(&x)
            .expect("a")
            .iter()
            .zip(lin_shallow.explain_row_f64(&x).expect("b"))
        {
            assert!((a - b).abs() < 1e-12);
        }
    }

    #[test]
    fn deep_dynamic_linear_shap_parallel_grain_and_zero_ulp_1t_vs_nt_parity() {
        const N_FEATS: usize = 16;
        const N_TREES: usize = 8;
        const N_ROWS: usize = 64;

        // Shallow d=4 (8 trees, <=64 nodes, N_q=2) preserves exact 1-unit-per-tree baseline.
        let shallow_trees: Vec<FlatTree> = (0..N_TREES)
            .map(|t| {
                let nodes = vec![
                    TreeNode::numerical_split((t % N_FEATS) as u32, 0.0, 1, 2, true, 0),
                    TreeNode::leaf(-0.25, 0, 1),
                    TreeNode::leaf(0.5, 1, 1),
                ];
                let stats = vec![
                    TreeNodeStat {
                        sum_hess: 20.0,
                        base_value: 0.125,
                        split_gain: 1.0,
                        sample_count: 20,
                        parent: LEAF_NODE_INDEX,
                    },
                    TreeNodeStat {
                        sum_hess: 10.0,
                        base_value: -0.25,
                        split_gain: 0.0,
                        sample_count: 10,
                        parent: 0,
                    },
                    TreeNodeStat {
                        sum_hess: 10.0,
                        base_value: 0.5,
                        split_gain: 0.0,
                        sample_count: 10,
                        parent: 0,
                    },
                ];
                FlatTree::try_new(N_FEATS, &nodes, Some(stats), Vec::new()).expect("shallow")
            })
            .collect();
        let shallow_ens =
            TreeEnsemble::try_new(N_FEATS, vec![0.1], PostTransform::Identity, shallow_trees)
                .expect("shallow ens");
        let shallow_exp = TreeShapExplainer::new(
            &shallow_ens,
            TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::Linear),
        )
        .expect("shallow exp");
        assert_eq!(shallow_exp.linear_work_per_row, N_TREES);

        // Deep d=72 & d=96 (8 trees, 64 rows): complexity-aware work_per_row dispatches across
        // all threads (min_grain == 1 -> 64 partitions >= 14T) with 0-ULP 1T == 4T == 14T parity.
        let pool1 = ThreadPool::new(1).expect("1T");
        let pool4 = ThreadPool::new(4).expect("4T");
        let pool14 = ThreadPool::new(14).expect("14T");

        let mut x_f32 = vec![0.0_f32; N_ROWS * N_FEATS];
        for (i, slot) in x_f32.iter_mut().enumerate() {
            *slot = if i % 19 == 0 {
                f32::NAN
            } else {
                (((i * 37 + 11) % 101) as f32 - 50.0) * 0.02
            };
        }
        let view =
            RowBlockView::from(RowMajorView::try_new(&x_f32, N_ROWS, N_FEATS).expect("view"));

        for depth in [72usize, 96usize] {
            let n_nodes = 2 * depth + 1;
            let trees: Vec<FlatTree> = (0..N_TREES)
                .map(|t| {
                    let mut nodes = Vec::with_capacity(n_nodes);
                    let mut stats = vec![
                        TreeNodeStat {
                            sum_hess: 0.0,
                            base_value: 0.0,
                            split_gain: 0.0,
                            sample_count: 1,
                            parent: LEAF_NODE_INDEX,
                        };
                        n_nodes
                    ];
                    for d in 0..depth {
                        let idx = (2 * d) as u32;
                        let feat = ((d * 3 + t * 5) % N_FEATS) as u32;
                        let thr = ((d as f64) / (depth as f64) - 0.5) * 1.6;
                        nodes.push(TreeNode::numerical_split(
                            feat,
                            thr,
                            idx + 1,
                            idx + 2,
                            ((d + t) & 1) == 0,
                            d as u8,
                        ));
                        let lv = ((d + t) as f64 * 0.013) - 0.4;
                        nodes.push(TreeNode::leaf(lv, d as u32, (d + 1) as u8));
                        let cnt = 8u32 + ((d + t) as u32 % 5);
                        stats[2 * d + 1] = TreeNodeStat {
                            sum_hess: f64::from(cnt),
                            base_value: lv,
                            split_gain: 0.0,
                            sample_count: cnt,
                            parent: idx,
                        };
                    }
                    let last_lv = 0.25 - (t as f64) * 0.03;
                    nodes.push(TreeNode::leaf(last_lv, depth as u32, depth as u8));
                    stats[2 * depth] = TreeNodeStat {
                        sum_hess: 11.0,
                        base_value: last_lv,
                        split_gain: 0.0,
                        sample_count: 11,
                        parent: (2 * (depth - 1)) as u32,
                    };
                    for d in (0..depth).rev() {
                        let l = stats[2 * d + 1];
                        let r = stats[2 * d + 2];
                        let sh = l.sum_hess + r.sum_hess;
                        stats[2 * d] = TreeNodeStat {
                            sum_hess: sh,
                            base_value: (l.sum_hess * l.base_value + r.sum_hess * r.base_value)
                                / sh,
                            split_gain: 0.25,
                            sample_count: l.sample_count + r.sample_count,
                            parent: if d == 0 {
                                LEAF_NODE_INDEX
                            } else {
                                (2 * (d - 1)) as u32
                            },
                        };
                    }
                    FlatTree::try_new(N_FEATS, &nodes, Some(stats), Vec::new()).expect("deep tree")
                })
                .collect();
            let ens = TreeEnsemble::try_new(N_FEATS, vec![0.125], PostTransform::Identity, trees)
                .expect("deep ens");
            let exp = TreeShapExplainer::from_ensemble(&ens).expect("deep exp");

            let grain = shap_min_grain(N_ROWS, exp.linear_work_per_row);
            assert!(
                N_ROWS.div_ceil(grain) >= 14,
                "depth={depth}: expected >=14 parallel partitions for 64x8 deep LinearSHAP, got grain={grain} (work_per_row={})",
                exp.linear_work_per_row
            );

            let out_len = N_ROWS * (N_FEATS + 1);
            let mut out_1t = vec![0.0_f64; out_len];
            let mut out_4t = vec![0.0_f64; out_len];
            let mut out_14t = vec![0.0_f64; out_len];
            let mut ws1 = exp.allocate_workspace(1).expect("ws1");
            let mut ws4 = exp.allocate_workspace(4).expect("ws4");
            let mut ws14 = exp.allocate_workspace(14).expect("ws14");

            exp.explain_block_with_workspace_into(view, &mut out_1t, &mut ws1, &pool1)
                .expect("1T");
            exp.explain_block_with_workspace_into(view, &mut out_4t, &mut ws4, &pool4)
                .expect("4T");
            exp.explain_block_with_workspace_into(view, &mut out_14t, &mut ws14, &pool14)
                .expect("14T");

            for r in 0..N_ROWS {
                let single = exp
                    .explain_row_f32(&x_f32[r * N_FEATS..(r + 1) * N_FEATS])
                    .expect("single");
                let stride = N_FEATS + 1;
                for (c, &expected) in single.iter().enumerate().take(stride) {
                    let idx = r * stride + c;
                    assert_eq!(expected.to_bits(), out_1t[idx].to_bits());
                    assert_eq!(out_1t[idx].to_bits(), out_4t[idx].to_bits());
                    assert_eq!(out_1t[idx].to_bits(), out_14t[idx].to_bits());
                }
            }
        }
    }
}
