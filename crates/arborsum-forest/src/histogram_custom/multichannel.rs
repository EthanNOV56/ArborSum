//! Multi-channel (`C >= 1`) quantized histogram custom forest engine with arbitrary vector-leaf
//! estimation (`leaf_vector_dim >= 1`), fail-closed `IS_NODE_INVARIANT = false` subtraction guard,
//! EFB + SIMD `C`-channel histogram kernels, honest $I_1$/$I_2$ empty-leaf pruning, `0`-ULP
//! `1T == NT` vector Out-of-Bag predictions, `FlatTree::leaf_values` cold-slab compilation, and
//! zero-allocation hot tree-building loops.

use core::convert::Infallible;
use core::fmt;
use core::marker::PhantomData;
use core::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
use std::sync::Mutex;

use arborsum_core::kernels::{axpy, neumaier_sum, scal};
use arborsum_core::{
    AlignedVec, ArborError, BinMapperKind, BinMappers, BinningConfig, ColMajorView, CsrView,
    DataPartition, DeterminismConfig, DoubleIndexBuf, ExecutionGroup, FeatureColumnMeta,
    FeatureKind, FeatureSplit, FlatTree, FloatSlice, GradHessPrecision, KernelBackend,
    LEAF_NODE_INDEX, LeafHistLayout, NodeRange, ParallelismConfig, PerThreadScratch, PostTransform,
    QuantizedDataset, Result, RowBlockView, RowMajorView, SplitDecision, SplitKind,
    SubtractionStatus, ThreadPool, TreeEnsemble, TreeNode, TreeNodeStat, WeightSlice,
    Xoshiro256PlusPlus, build_channel_bundle_histograms_indexed,
    build_channel_bundle_subfeature_histogram_indexed, build_channel_column_histogram_indexed,
    canonicalize_f64, subtract_channel_histograms_in_place, sum_channel_values_contiguous,
    validate_finite_slice_f64, validate_weights_slice, weighted_mean_f64_deterministic,
};

use super::{
    HistBfsEntry, HistBuildNode, HistCustomBundleMeta, HistCustomCandidate, HistDfsFrame,
    HistogramSplitChoice, MAX_EAGER_CAT_WORDS, is_better_hist_candidate,
    route_row_down_hist_custom_nodes, validate_and_build_candidate,
};
use crate::builder::{
    QuantNode, compute_subtraction_slot_cap, resolve_honest_sizes, validate_dataset_and_mappers,
    validate_feature_kinds,
};
use crate::config::{
    ForestFitOptions, HonestConfig, MAX_FOREST_DEPTH, MaxFeatures, SamplingStrategy, SubsampleSpec,
};
use crate::exact::{NodeSplitContext, TreeSampleSplit};
use crate::impurity::{bitset_contains, encode_raw_categorical_bitset, is_feature_non_constant};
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

/// Maximum per-worker `MultiChannelHistPool` memory budget (`32 MiB`) before transparently
/// falling back to a single-slot or single-feature L1d-compact path.
const MAX_MC_POOL_BYTES_PER_WORKER: usize = 32 * 1024 * 1024;

/// Node-level multi-channel sufficient-statistic relabeling hook writing `C >= 1` finite `f64`
/// channel values per active structure sample into pre-allocated scratch buffers.
///
/// # Fail-Closed Subtraction Invariance Guard
/// [`Self::IS_NODE_INVARIANT`] defaults to `false`. Whenever `IS_NODE_INVARIANT == false`,
/// parent-minus-child histogram subtraction is **unconditionally disabled** and child histograms
/// are built directly from each child node's freshly relabeled `out_channel_values`.
/// Only relabelers whose per-row `C`-channel vector depends strictly on row identity and sample
/// weight (never on node membership or depth) may set `const IS_NODE_INVARIANT: bool = true`.
pub trait MultiChannelNodeRelabeler<Ctx: Sync = ()>: Send + Sync {
    /// Whether per-row channel contributions are strictly invariant across parent and child nodes.
    ///
    /// Defaults to `false` (fail-closed: parent-minus-child subtraction is never used).
    const IS_NODE_INVARIANT: bool = false;

    /// Per-worker reusable scratch buffer allocated once per worker thread.
    type Scratch: Send;
    /// Custom relabeler error type surfaced via [`MultiChannelCustomFitError::Relabeler`].
    type Error: Send;

    /// Number of `f64` histogram channels `C` (`>= 1`) emitted per structure sample.
    fn num_channels(&self, ctx: &Ctx) -> usize;

    /// Allocates reusable per-worker scratch sized for up to `max_node_samples` rows and
    /// `num_channels` channels.
    ///
    /// # Errors
    /// Returns `Self::Error` if scratch allocation fails.
    fn make_scratch(
        &self,
        max_node_samples: usize,
        num_channels: usize,
    ) -> core::result::Result<Self::Scratch, Self::Error>;

    /// Writes finite row-major interleaved channel contributions into `out_channel_values`
    /// (`out_channel_values.len() == node.structure_rows.len() * num_channels`), where
    /// `out_channel_values[i * num_channels + c]` is the contribution of `node.structure_rows[i]`
    /// (with sample weight `node.structure_weights[i]`) to channel `c`.
    ///
    /// Returning `Ok(false)` terminates splitting at `node` (turning it into a leaf) without
    /// building histograms or invoking [`MultiChannelHistogramSplitRule`].
    ///
    /// # Errors
    /// Returns `Self::Error` if node relabeling fails.
    fn relabel_node(
        &self,
        node: &NodeSplitContext<'_>,
        ctx: &Ctx,
        out_channel_values: &mut [f64],
        scratch: &mut Self::Scratch,
    ) -> core::result::Result<bool, Self::Error>;
}

/// Built-in node-invariant (`IS_NODE_INVARIANT = true`) multi-output relabeler emitting
/// `target_dim + 1` channels per sample: centered weighted targets `w_i * (y_{r_i, d} - y_bar_d)`
/// for `d in 0..target_dim` plus sample weight `w_i` in channel `target_dim`.
#[derive(Clone, Debug)]
pub struct WeightedTargetsRelabeler<'a> {
    targets: &'a [f64],
    n_rows: usize,
    target_dim: usize,
    target_means: Vec<f64>,
}

impl<'a> WeightedTargetsRelabeler<'a> {
    /// Constructs a validated [`WeightedTargetsRelabeler`] over row-major `targets` of shape
    /// `(n_rows, target_dim)`, computing deterministic global weighted means for each target
    /// dimension to eliminate variance-reduction cancellation.
    ///
    /// # Errors
    /// Returns [`ArborError`] on zero `n_rows`/`target_dim`, shape mismatch, or non-finite values.
    pub fn try_new(
        targets: &'a [f64],
        n_rows: usize,
        target_dim: usize,
        sample_weight: Option<WeightSlice<'_>>,
    ) -> Result<Self> {
        const CTX: &str = "WeightedTargetsRelabeler::try_new";
        if n_rows == 0 {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: "n_rows must be >= 1, got 0".to_string(),
            });
        }
        if target_dim == 0 {
            return Err(ArborError::InvalidConfig {
                field: "target_dim",
                reason: "must be >= 1, got 0".to_string(),
            });
        }
        let expected = n_rows
            .checked_mul(target_dim)
            .ok_or_else(|| ArborError::InvalidData {
                context: CTX,
                reason: format!("n_rows ({n_rows}) * target_dim ({target_dim}) overflows usize"),
            })?;
        if targets.len() != expected {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected,
                actual: targets.len(),
            });
        }
        validate_finite_slice_f64(CTX, targets)?;
        if let Some(ws) = sample_weight {
            validate_weights_slice(ws, n_rows)?;
        }

        let det = DeterminismConfig::default();
        let pool = ThreadPool::new(1)?;
        let mut target_means = Vec::with_capacity(target_dim);
        let mut col_buf = vec![0.0_f64; n_rows];
        for d in 0..target_dim {
            for r in 0..n_rows {
                col_buf[r] = targets[r * target_dim + d];
            }
            let mean = weighted_mean_f64_deterministic(
                FloatSlice::from_f64(&col_buf),
                sample_weight,
                det.deterministic_row_block_size,
                &pool,
            )?;
            target_means.push(canonicalize_f64(mean));
        }

        Ok(Self {
            targets,
            n_rows,
            target_dim,
            target_means,
        })
    }

    /// Number of target dimensions (`>= 1`).
    #[inline]
    pub fn target_dim(&self) -> usize {
        self.target_dim
    }

    /// Precomputed deterministic global weighted means (`len == target_dim`).
    #[inline]
    pub fn target_means(&self) -> &[f64] {
        &self.target_means
    }
}

impl<Ctx: Sync> MultiChannelNodeRelabeler<Ctx> for WeightedTargetsRelabeler<'_> {
    const IS_NODE_INVARIANT: bool = true;

    type Scratch = ();
    type Error = ArborError;

    #[inline]
    fn num_channels(&self, _ctx: &Ctx) -> usize {
        self.target_dim + 1
    }

    #[inline]
    fn make_scratch(
        &self,
        _max_node_samples: usize,
        _num_channels: usize,
    ) -> core::result::Result<Self::Scratch, Self::Error> {
        Ok(())
    }

    fn relabel_node(
        &self,
        node: &NodeSplitContext<'_>,
        _ctx: &Ctx,
        out_channel_values: &mut [f64],
        _scratch: &mut Self::Scratch,
    ) -> core::result::Result<bool, Self::Error> {
        let d_dim = self.target_dim;
        let c = d_dim + 1;
        for (i, (&r_u32, &w)) in node
            .structure_rows
            .iter()
            .zip(node.structure_weights.iter())
            .enumerate()
        {
            let r = r_u32 as usize;
            if r >= self.n_rows {
                return Err(ArborError::InvalidData {
                    context: "WeightedTargetsRelabeler::relabel_node",
                    reason: format!("row index {r} out of bounds for n_rows={}", self.n_rows),
                });
            }
            let src_off = r * d_dim;
            let dst_off = i * c;
            for d in 0..d_dim {
                out_channel_values[dst_off + d] =
                    w * (self.targets[src_off + d] - self.target_means[d]);
            }
            out_channel_values[dst_off + d_dim] = w;
        }
        Ok(true)
    }
}

/// Read-only per-node summary delivered to [`MultiChannelHistogramSplitRule`].
#[derive(Clone, Copy, Debug)]
pub struct MultiChannelHistogramNodeContext<'a> {
    /// Logical tree index in `0..n_trees`.
    pub tree_idx: usize,
    /// Current node depth (`0` at root).
    pub depth: u32,
    /// Active structure row indices at this node (`len == sample_count as usize`).
    pub structure_rows: &'a [u32],
    /// Integer count of structure draws at this node.
    pub sample_count: u32,
    /// Number of histogram channels `C` (`>= 1`).
    pub num_channels: usize,
    /// Node-total channel sums (`len == num_channels`), accumulated at matching
    /// [`GradHessPrecision`] so `node_sums[c] - left_sums[c]` agrees with bin accumulators.
    pub node_sums: &'a [f64],
    /// Total structure sample weight (`sum_i w_i`) at this node.
    pub node_weight: f64,
    /// Total structure sample weight at the root of this tree.
    pub root_weight: f64,
    /// Reciprocal of root weight (`1.0 / root_weight`).
    pub inv_root_weight: f64,
    /// Minimum integer sample count required in each child leaf (`>= 1`).
    pub min_samples_leaf: u32,
    /// Configured minimum split score floor (`>= 0.0`).
    pub min_split_score: f64,
}

/// Read-only `C`-channel quantized feature histogram view (`sums[bin * num_channels + c]`).
#[derive(Clone, Copy, Debug)]
pub struct MultiChannelFeatureHistogramView<'a> {
    /// Logical feature index in `0..n_features`.
    pub feature: u32,
    /// Column metadata (bin counts, [`FeatureKind`], missing bin flags).
    pub meta: &'a FeatureColumnMeta,
    /// Number of `f64` channels `C` (`>= 1`).
    pub num_channels: usize,
    /// Bin-major channel accumulators (`len == usize::from(meta.num_bins) * num_channels`).
    pub sums: &'a [f64],
    /// Integer sample counts per bin (`len == usize::from(meta.num_bins)`).
    pub counts: &'a [u32],
}

impl<'a> MultiChannelFeatureHistogramView<'a> {
    /// Number of discrete bins for this feature (`meta.num_bins as usize`).
    #[inline]
    pub const fn num_bins(&self) -> usize {
        self.meta.num_bins as usize
    }

    /// Returns the `C`-element channel sum slice `&sums[bin * C .. (bin + 1) * C]` for `bin`.
    #[inline]
    pub fn bin_sums(&self, bin: usize) -> &'a [f64] {
        let c = self.num_channels;
        &self.sums[bin * c..(bin + 1) * c]
    }
}

/// Statically dispatched, zero-allocation custom split rule over `C`-channel quantized feature
/// histograms. Reuses [`HistogramSplitChoice`] and [`super::HistogramSplitKind`].
pub trait MultiChannelHistogramSplitRule<Ctx: Sync = ()>: Send + Sync {
    /// Per-worker reusable scratch buffer allocated once per worker thread.
    type Scratch: Send;
    /// Custom split-rule error type surfaced via [`MultiChannelCustomFitError::Rule`].
    type Error: Send;

    /// Allocates reusable per-worker scratch sized for up to `max_bins` bins and `num_channels`.
    ///
    /// # Errors
    /// Returns `Self::Error` if scratch allocation fails.
    fn make_scratch(
        &self,
        max_bins: usize,
        num_channels: usize,
    ) -> core::result::Result<Self::Scratch, Self::Error>;

    /// Optional node-level preparation hook invoked after relabeling and before scanning features.
    /// Returning `Ok(false)` terminates splitting at `node`.
    ///
    /// # Errors
    /// Returns `Self::Error` if node preparation fails.
    fn prepare_node(
        &self,
        node: &MultiChannelHistogramNodeContext<'_>,
        ctx: &Ctx,
        scratch: &mut Self::Scratch,
    ) -> core::result::Result<bool, Self::Error> {
        let _ = (node, ctx, scratch);
        Ok(true)
    }

    /// Scores one quantized `C`-channel feature histogram at `node`.
    ///
    /// # Errors
    /// Returns `Self::Error` if scoring encounters a rule-specific failure.
    fn score_histogram(
        &self,
        node: &MultiChannelHistogramNodeContext<'_>,
        feature: &MultiChannelFeatureHistogramView<'_>,
        ctx: &Ctx,
        cat_bitset_out: &mut [u64],
        scratch: &mut Self::Scratch,
    ) -> core::result::Result<Option<HistogramSplitChoice>, Self::Error>;
}

/// Read-only terminal leaf sample view delivered to [`LeafValueEstimator::estimate_leaf`].
#[derive(Clone, Copy, Debug)]
pub struct LeafEstimationContext<'a> {
    /// Logical tree index in `0..n_trees`.
    pub tree_idx: usize,
    /// Dense BFS leaf identifier in `0..num_leaves`.
    pub leaf_id: u32,
    /// Topological depth of this leaf (`0` for a root stump).
    pub depth: u32,
    /// `true` when `rows` are honest $I_2$ estimation draws; `false` when in-bag $I_1$ draws.
    pub is_honest: bool,
    /// Sample row indices (`0..n_rows`, monotone non-decreasing, preserving draw multiplicities).
    pub rows: &'a [u32],
    /// Sample weights aligned 1:1 with `rows` (`1.0` when unweighted).
    pub weights: &'a [f64],
    /// Exact `f64` sum of `weights` (`>= 0.0`).
    pub total_weight: f64,
}

/// Statically dispatched, zero-allocation terminal leaf estimator producing unscaled per-tree
/// prediction vectors of uniform length `leaf_vector_dim >= 1`.
///
/// The forest engine validates finiteness of `out_leaf_values`, stores unscaled values for exact
/// `0`-ULP Out-of-Bag averaging, scales by `1.0 / f64::from(n_trees)`, and populates [`FlatTree`]
/// inline (`dim == 1`) or [`FlatTree::leaf_values`] cold vector-leaf slab (`dim >= 2`).
pub trait LeafValueEstimator<Ctx: Sync = ()>: Send + Sync {
    /// Per-worker reusable scratch buffer allocated once per worker thread.
    type Scratch: Send;
    /// Custom estimator error type surfaced via [`MultiChannelCustomFitError::Estimator`].
    type Error: Send;

    /// Per-leaf output vector dimensionality `D` (`1 <= D <= u32::MAX as usize`).
    fn leaf_vector_dim(&self, ctx: &Ctx) -> usize;

    /// Allocates reusable per-worker scratch sized for up to `max_leaf_samples` draws and `dim`.
    ///
    /// # Errors
    /// Returns `Self::Error` if scratch allocation fails.
    fn make_scratch(
        &self,
        max_leaf_samples: usize,
        leaf_vector_dim: usize,
    ) -> core::result::Result<Self::Scratch, Self::Error>;

    /// Writes `leaf_vector_dim` finite unscaled prediction values for `leaf` into `out_leaf_values`
    /// (`out_leaf_values.len() == leaf_vector_dim`).
    ///
    /// # Errors
    /// Returns `Self::Error` if leaf estimation fails.
    fn estimate_leaf(
        &self,
        leaf: &LeafEstimationContext<'_>,
        ctx: &Ctx,
        out_leaf_values: &mut [f64],
        scratch: &mut Self::Scratch,
    ) -> core::result::Result<(), Self::Error>;
}

/// Default scalar (`dim == 1`) or multi-target (`dim >= 1`) shift-equivariant weighted leaf mean
/// estimator.
///
/// When `targets == None`, emits `0.0` leaves (`dim == 1`). When `targets == Some(t)`, anchors
/// each leaf mean at the first positive-weight sample in the leaf (`y0 + sum_i w_i (y_i - y0) / W`)
/// so constant leaves remain `0`-ULP exact across `1e-50..1e13` scales and large shifts.
#[derive(Clone, Copy, Debug)]
pub struct IdentityLeafMeanEstimator<'a> {
    targets: Option<&'a [f64]>,
    dim: usize,
}

impl Default for IdentityLeafMeanEstimator<'static> {
    #[inline]
    fn default() -> Self {
        Self::new(None)
    }
}

impl<'a> IdentityLeafMeanEstimator<'a> {
    /// Creates a scalar (`dim == 1`) leaf mean estimator (`None` emits `0.0` leaves).
    #[inline]
    pub const fn new(targets: Option<&'a [f64]>) -> Self {
        Self { targets, dim: 1 }
    }

    /// Creates a validated multi-target (`dim >= 1`) leaf mean estimator over row-major `targets`
    /// of shape `(n_rows, dim)`.
    ///
    /// # Errors
    /// Returns [`ArborError`] if `dim == 0`, `dim > u32::MAX`, `targets.len()` is not a multiple
    /// of `dim`, or any target value is non-finite.
    pub fn with_dim(targets: &'a [f64], dim: usize) -> Result<Self> {
        const CTX: &str = "IdentityLeafMeanEstimator::with_dim";
        if dim == 0 || u32::try_from(dim).is_err() {
            return Err(ArborError::InvalidConfig {
                field: "dim",
                reason: format!("must be in 1..={}, got {dim}", u32::MAX),
            });
        }
        if !targets.len().is_multiple_of(dim) {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "targets length ({}) is not a multiple of dim ({dim})",
                    targets.len()
                ),
            });
        }
        validate_finite_slice_f64(CTX, targets)?;
        Ok(Self {
            targets: Some(targets),
            dim,
        })
    }
}

impl<Ctx: Sync> LeafValueEstimator<Ctx> for IdentityLeafMeanEstimator<'_> {
    type Scratch = ();
    type Error = ArborError;

    #[inline]
    fn leaf_vector_dim(&self, _ctx: &Ctx) -> usize {
        self.dim
    }

    #[inline]
    fn make_scratch(
        &self,
        _max_leaf_samples: usize,
        _leaf_vector_dim: usize,
    ) -> core::result::Result<Self::Scratch, Self::Error> {
        Ok(())
    }

    fn estimate_leaf(
        &self,
        leaf: &LeafEstimationContext<'_>,
        _ctx: &Ctx,
        out_leaf_values: &mut [f64],
        _scratch: &mut Self::Scratch,
    ) -> core::result::Result<(), Self::Error> {
        const CTX: &str = "IdentityLeafMeanEstimator::estimate_leaf";
        let dim = self.dim;
        let Some(targets) = self.targets else {
            out_leaf_values.fill(0.0);
            return Ok(());
        };
        if leaf.rows.is_empty() {
            out_leaf_values.fill(0.0);
            return Ok(());
        }
        let n_rows = targets.len() / dim;
        for &r_u32 in leaf.rows {
            let r = r_u32 as usize;
            if r >= n_rows {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!("row index {r} out of bounds for targets n_rows={n_rows}"),
                });
            }
        }
        if leaf.total_weight > 0.0 {
            let anchor_idx = leaf.weights.iter().position(|&w| w > 0.0).unwrap_or(0);
            let r0 = leaf.rows[anchor_idx] as usize;
            for (d, dst) in out_leaf_values.iter_mut().enumerate().take(dim) {
                let y0 = targets[r0 * dim + d];
                if !y0.is_finite() {
                    return Err(ArborError::InvalidFloat {
                        context: CTX,
                        index: r0 * dim + d,
                        value: y0,
                    });
                }
                let mut acc = 0.0_f64;
                for (&r_u32, &w) in leaf.rows.iter().zip(leaf.weights.iter()) {
                    if w <= 0.0 {
                        continue;
                    }
                    let y = targets[(r_u32 as usize) * dim + d];
                    if !y.is_finite() {
                        return Err(ArborError::InvalidFloat {
                            context: CTX,
                            index: (r_u32 as usize) * dim + d,
                            value: y,
                        });
                    }
                    acc += w * (y - y0);
                }
                *dst = canonicalize_f64(y0 + acc / leaf.total_weight);
            }
        } else {
            let r0 = leaf.rows[0] as usize;
            let n_f = leaf.rows.len() as f64;
            for (d, dst) in out_leaf_values.iter_mut().enumerate().take(dim) {
                let y0 = targets[r0 * dim + d];
                if !y0.is_finite() {
                    return Err(ArborError::InvalidFloat {
                        context: CTX,
                        index: r0 * dim + d,
                        value: y0,
                    });
                }
                let mut acc = 0.0_f64;
                for &r_u32 in leaf.rows {
                    let y = targets[(r_u32 as usize) * dim + d];
                    if !y.is_finite() {
                        return Err(ArborError::InvalidFloat {
                            context: CTX,
                            index: (r_u32 as usize) * dim + d,
                            value: y,
                        });
                    }
                    acc += y - y0;
                }
                *dst = canonicalize_f64(y0 + acc / n_f);
            }
        }
        Ok(())
    }
}

/// Error returned by [`MultiChannelCustomForestBuilder`] separating framework, split-rule,
/// node-relabeler, and leaf-estimator failures.
#[derive(Debug)]
pub enum MultiChannelCustomFitError<RE, LE, EE = Infallible> {
    /// Validation, shape, numerical, or tree construction error from ArborSum.
    Arbor(ArborError),
    /// Error returned by the user-provided [`MultiChannelHistogramSplitRule`].
    Rule(RE),
    /// Error returned by the user-provided [`MultiChannelNodeRelabeler`].
    Relabeler(LE),
    /// Error returned by the user-provided [`LeafValueEstimator`].
    Estimator(EE),
}

impl<RE: fmt::Display, LE: fmt::Display, EE: fmt::Display> fmt::Display
    for MultiChannelCustomFitError<RE, LE, EE>
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Arbor(e) => write!(f, "{e}"),
            Self::Rule(e) => write!(f, "multi-channel histogram split rule error: {e}"),
            Self::Relabeler(e) => write!(f, "multi-channel node relabeler error: {e}"),
            Self::Estimator(e) => write!(f, "leaf value estimator error: {e}"),
        }
    }
}

impl<RE, LE, EE> std::error::Error for MultiChannelCustomFitError<RE, LE, EE>
where
    RE: fmt::Debug + fmt::Display + std::error::Error + 'static,
    LE: fmt::Debug + fmt::Display + std::error::Error + 'static,
    EE: fmt::Debug + fmt::Display + std::error::Error + 'static,
{
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Arbor(e) => Some(e),
            Self::Rule(e) => Some(e),
            Self::Relabeler(e) => Some(e),
            Self::Estimator(e) => Some(e),
        }
    }
}

impl<RE, LE, EE> From<ArborError> for MultiChannelCustomFitError<RE, LE, EE> {
    #[inline]
    fn from(err: ArborError) -> Self {
        Self::Arbor(err)
    }
}

/// Convenience result alias for [`MultiChannelCustomForestBuilder`] and
/// [`MultiChannelCustomForestWorkspace`] operations.
pub type MultiChannelFitResult<T, RE, LE, EE = Infallible> =
    core::result::Result<T, MultiChannelCustomFitError<RE, LE, EE>>;

/// Configuration and builder for multi-channel (`C >= 1`) quantized histogram forests with
/// arbitrary scalar or vector leaves (`leaf_vector_dim >= 1`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MultiChannelCustomForestBuilder {
    /// Number of trees in the forest (`>= 1`, default `100`).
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
    /// Whether to sample with replacement when using built-in sampling (default `true`).
    pub bootstrap: bool,
    /// Optional per-tree sample draw size when using built-in sampling (`None` -> full pool).
    pub max_samples: Option<SubsampleSpec>,
    /// Optional honest sample-splitting configuration separating structure ($I_1$) and estimation ($I_2$).
    pub honesty: Option<HonestConfig>,
    /// Optional paired half-sample group size (`>= 2`, must divide `n_trees`).
    pub paired_group_size: Option<usize>,
    /// Whether to retain compact CSR leaf membership for kernel weights (default `true`).
    pub leaf_membership: bool,
    /// Whether to compute `0`-ULP `1T == NT` Out-of-Bag predictions (`n_rows * leaf_vector_dim`)
    /// over `(I_1 \cup I_2)^c` (default `false`).
    pub oob_predictions: bool,
    /// Per-row channel storage precision for histogram accumulation (defaults to
    /// [`GradHessPrecision::F64`] so extreme pseudo-outcomes across `1e-50..1e13` never underflow
    /// `f32` unless callers explicitly opt into `F32`).
    pub channel_precision: GradHessPrecision,
    /// Feature quantization settings used by `fit_block*`.
    pub binning: BinningConfig,
    /// Thread-pool parallelism settings.
    pub parallelism: ParallelismConfig,
    /// PRNG seed and determinism settings.
    pub determinism: DeterminismConfig,
}

impl Default for MultiChannelCustomForestBuilder {
    fn default() -> Self {
        Self {
            n_trees: 100,
            max_depth: None,
            min_samples_split: 2,
            min_samples_leaf: 1,
            max_features: MaxFeatures::All,
            min_split_score: 0.0,
            bootstrap: true,
            max_samples: None,
            honesty: None,
            paired_group_size: None,
            leaf_membership: true,
            oob_predictions: false,
            channel_precision: GradHessPrecision::F64,
            binning: BinningConfig::default(),
            parallelism: ParallelismConfig::default(),
            determinism: DeterminismConfig::default(),
        }
    }
}

impl MultiChannelCustomForestBuilder {
    /// Creates a [`MultiChannelCustomForestBuilder`] with the given tree count and defaults.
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

    /// Enables or disables bootstrap sampling with replacement.
    #[inline]
    pub const fn with_bootstrap(mut self, bootstrap: bool) -> Self {
        self.bootstrap = bootstrap;
        self
    }

    /// Sets the optional per-tree sample draw size specification.
    #[inline]
    pub fn with_max_samples(mut self, max_samples: impl Into<Option<SubsampleSpec>>) -> Self {
        self.max_samples = max_samples.into();
        self
    }

    /// Sets optional honest sample-splitting configuration.
    #[inline]
    pub fn with_honesty(mut self, honesty: impl Into<Option<HonestConfig>>) -> Self {
        self.honesty = honesty.into();
        self
    }

    /// Sets optional paired half-sample group size (`>= 2`, must divide `n_trees`).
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

    /// Enables or disables computing `0`-ULP vector Out-of-Bag predictions (`n_rows * dim`).
    #[inline]
    pub const fn with_oob_predictions(mut self, oob_predictions: bool) -> Self {
        self.oob_predictions = oob_predictions;
        self
    }

    /// Sets the per-row channel precision (`F32` or `F64`, default `F64`).
    #[inline]
    pub const fn with_channel_precision(mut self, precision: GradHessPrecision) -> Self {
        self.channel_precision = precision;
        self
    }

    /// Sets the feature quantization configuration.
    #[inline]
    pub const fn with_binning(mut self, binning: BinningConfig) -> Self {
        self.binning = binning;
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
        if let Some(ms) = self.max_samples {
            ms.validate()?;
        }
        if let Some(h) = self.honesty {
            h.validate()?;
        }
        validate_paired_group_size(self.paired_group_size, self.n_trees)?;
        self.binning.validate()?;
        self.parallelism.validate()?;
        self.determinism.validate()?;
        Ok(())
    }

    /// Fits a multi-channel custom histogram forest from raw [`RowBlockView`] features using
    /// built-in sampling.
    ///
    /// # Errors
    /// Returns [`MultiChannelCustomFitError`] on validation, rule, relabeler, or estimator errors.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_block<
        Ctx: Sync,
        R: MultiChannelHistogramSplitRule<Ctx>,
        L: MultiChannelNodeRelabeler<Ctx>,
        E: LeafValueEstimator<Ctx>,
    >(
        &self,
        view: RowBlockView<'_>,
        rule: &R,
        relabeler: &L,
        estimator: &E,
        user_ctx: &Ctx,
        options: ForestFitOptions<'_>,
    ) -> MultiChannelFitResult<FittedMultiChannelCustomForest, R::Error, L::Error, E::Error> {
        self.validate()?;
        let pool = ThreadPool::from_config_cached(&self.parallelism)?;
        self.fit_block_with_pool(view, rule, relabeler, estimator, user_ctx, options, &pool)
    }

    /// Fits a multi-channel custom histogram forest from raw [`RowBlockView`] features using an
    /// existing [`ThreadPool`] and built-in sampling.
    ///
    /// # Errors
    /// Returns [`MultiChannelCustomFitError`] on validation, rule, relabeler, or estimator errors.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_block_with_pool<
        Ctx: Sync,
        R: MultiChannelHistogramSplitRule<Ctx>,
        L: MultiChannelNodeRelabeler<Ctx>,
        E: LeafValueEstimator<Ctx>,
    >(
        &self,
        view: RowBlockView<'_>,
        rule: &R,
        relabeler: &L,
        estimator: &E,
        user_ctx: &Ctx,
        options: ForestFitOptions<'_>,
        pool: &ThreadPool,
    ) -> MultiChannelFitResult<FittedMultiChannelCustomForest, R::Error, L::Error, E::Error> {
        self.validate()?;
        let default_kinds;
        let kinds: &[FeatureKind] = match options.feature_kinds {
            Some(k) => {
                validate_feature_kinds(k, view.n_cols())?;
                k
            }
            None => {
                default_kinds = vec![FeatureKind::Numerical; view.n_cols()];
                &default_kinds
            }
        };
        let (dataset, mappers) =
            QuantizedDataset::from_block(view, kinds, &self.binning, &self.determinism, pool)?;
        self.fit_quantized_with_pool(
            &dataset,
            &mappers,
            rule,
            relabeler,
            estimator,
            user_ctx,
            options.sample_weight,
            options.sampling_strategy,
            pool,
        )
    }

    /// Fits a multi-channel custom histogram forest from a pre-quantized [`QuantizedDataset`]
    /// using built-in sampling (uniform, clustered, stratified, honest, and/or paired half-sample).
    ///
    /// # Errors
    /// Returns [`MultiChannelCustomFitError`] on validation, rule, relabeler, or estimator errors.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_quantized<
        Ctx: Sync,
        R: MultiChannelHistogramSplitRule<Ctx>,
        L: MultiChannelNodeRelabeler<Ctx>,
        E: LeafValueEstimator<Ctx>,
    >(
        &self,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        rule: &R,
        relabeler: &L,
        estimator: &E,
        user_ctx: &Ctx,
        sample_weight: Option<WeightSlice<'_>>,
        sampling_strategy: Option<&SamplingStrategy>,
    ) -> MultiChannelFitResult<FittedMultiChannelCustomForest, R::Error, L::Error, E::Error> {
        self.validate()?;
        let pool = ThreadPool::from_config_cached(&self.parallelism)?;
        self.fit_quantized_with_pool(
            dataset,
            mappers,
            rule,
            relabeler,
            estimator,
            user_ctx,
            sample_weight,
            sampling_strategy,
            &pool,
        )
    }

    /// Fits a multi-channel custom histogram forest from a pre-quantized [`QuantizedDataset`]
    /// using an existing [`ThreadPool`] and built-in sampling.
    ///
    /// # Errors
    /// Returns [`MultiChannelCustomFitError`] on validation, rule, relabeler, or estimator errors.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_quantized_with_pool<
        Ctx: Sync,
        R: MultiChannelHistogramSplitRule<Ctx>,
        L: MultiChannelNodeRelabeler<Ctx>,
        E: LeafValueEstimator<Ctx>,
    >(
        &self,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        rule: &R,
        relabeler: &L,
        estimator: &E,
        user_ctx: &Ctx,
        sample_weight: Option<WeightSlice<'_>>,
        sampling_strategy: Option<&SamplingStrategy>,
        pool: &ThreadPool,
    ) -> MultiChannelFitResult<FittedMultiChannelCustomForest, R::Error, L::Error, E::Error> {
        let prepared = PreparedMcContext::try_new_sampled::<L, E, Ctx>(
            *self,
            dataset,
            mappers,
            relabeler,
            estimator,
            user_ctx,
            sample_weight,
            sampling_strategy,
        )?;
        fit_mc_internal(&prepared, None, rule, relabeler, estimator, user_ctx, pool)
    }

    /// Fits a multi-channel custom histogram forest from a pre-quantized [`QuantizedDataset`] and
    /// externally provided per-tree `sample_splits` using `pool`.
    ///
    /// # Errors
    /// Returns [`MultiChannelCustomFitError`] on validation, rule, relabeler, or estimator errors.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_quantized_splits_with_pool<
        Ctx: Sync,
        R: MultiChannelHistogramSplitRule<Ctx>,
        L: MultiChannelNodeRelabeler<Ctx>,
        E: LeafValueEstimator<Ctx>,
    >(
        &self,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        sample_splits: &[TreeSampleSplit<'_>],
        rule: &R,
        relabeler: &L,
        estimator: &E,
        user_ctx: &Ctx,
        sample_weight: Option<WeightSlice<'_>>,
        pool: &ThreadPool,
    ) -> MultiChannelFitResult<FittedMultiChannelCustomForest, R::Error, L::Error, E::Error> {
        let prepared = PreparedMcContext::try_new_external_splits::<L, E, Ctx>(
            *self,
            dataset,
            mappers,
            sample_splits,
            relabeler,
            estimator,
            user_ctx,
            sample_weight,
        )?;
        fit_mc_internal(
            &prepared,
            Some(sample_splits),
            rule,
            relabeler,
            estimator,
            user_ctx,
            pool,
        )
    }

    /// Fits a multi-channel custom histogram forest from a pre-quantized [`QuantizedDataset`] and
    /// a materialized [`TreeSamplePlan`] (propagating any [`TreeGroupProvenance`]).
    ///
    /// # Errors
    /// Returns [`MultiChannelCustomFitError`] on validation, rule, relabeler, or estimator errors.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_quantized_with_plan_pool<
        Ctx: Sync,
        R: MultiChannelHistogramSplitRule<Ctx>,
        L: MultiChannelNodeRelabeler<Ctx>,
        E: LeafValueEstimator<Ctx>,
    >(
        &self,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        plan: &TreeSamplePlan,
        rule: &R,
        relabeler: &L,
        estimator: &E,
        user_ctx: &Ctx,
        sample_weight: Option<WeightSlice<'_>>,
        pool: &ThreadPool,
    ) -> MultiChannelFitResult<FittedMultiChannelCustomForest, R::Error, L::Error, E::Error> {
        let splits = plan.as_sample_splits();
        let mut fitted = self.fit_quantized_splits_with_pool(
            dataset,
            mappers,
            &splits,
            rule,
            relabeler,
            estimator,
            user_ctx,
            sample_weight,
            pool,
        )?;
        fitted.group_provenance = plan.group_provenance().cloned();
        Ok(fitted)
    }
}

/// 64-byte aligned multi-channel histogram pool (`sums: [slot_cap * total_padded_bins * C]` `f64`,
/// `counts: [slot_cap * total_padded_bins]` `u32`).
///
/// Because `LeafHistLayout::FEATURE_BIN_STRIDE == 16`, every slot and every non-trivial feature's
/// `sums` (`128 * C` byte stride) and `counts` (`64` byte stride) slice starts on an exact
/// 64-byte cache-line boundary for every `C >= 1` with zero inter-channel padding.
struct MultiChannelHistPool {
    num_slots: usize,
    bins_per_slot: usize,
    num_channels: usize,
    sums: AlignedVec<f64, 64>,
    counts: AlignedVec<u32, 64>,
}

impl MultiChannelHistPool {
    fn try_new(num_slots: usize, bins_per_slot: usize, num_channels: usize) -> Result<Self> {
        const CTX: &str = "MultiChannelHistPool::try_new";
        let total_bins =
            num_slots
                .checked_mul(bins_per_slot)
                .ok_or_else(|| ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "num_slots ({num_slots}) * bins_per_slot ({bins_per_slot}) overflows usize"
                    ),
                })?;
        let total_sums =
            total_bins
                .checked_mul(num_channels)
                .ok_or_else(|| ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "total_bins ({total_bins}) * num_channels ({num_channels}) overflows usize"
                    ),
                })?;
        let sums = AlignedVec::<f64, 64>::try_zeroed(total_sums)?;
        let counts = AlignedVec::<u32, 64>::try_zeroed(total_bins)?;
        Ok(Self {
            num_slots,
            bins_per_slot,
            num_channels,
            sums,
            counts,
        })
    }

    #[inline]
    fn slot_mut(&mut self, slot: usize) -> (&mut [f64], &mut [u32]) {
        debug_assert!(slot < self.num_slots);
        let bin_start = slot * self.bins_per_slot;
        let bin_end = bin_start + self.bins_per_slot;
        let sum_start = bin_start * self.num_channels;
        let sum_end = bin_end * self.num_channels;
        (
            &mut self.sums.as_mut_slice()[sum_start..sum_end],
            &mut self.counts.as_mut_slice()[bin_start..bin_end],
        )
    }

    #[inline]
    fn slot_ref(&self, slot: usize) -> (&[f64], &[u32]) {
        debug_assert!(slot < self.num_slots);
        let bin_start = slot * self.bins_per_slot;
        let bin_end = bin_start + self.bins_per_slot;
        let sum_start = bin_start * self.num_channels;
        let sum_end = bin_end * self.num_channels;
        (
            &self.sums.as_slice()[sum_start..sum_end],
            &self.counts.as_slice()[bin_start..bin_end],
        )
    }

    fn subtract_in_place(
        &mut self,
        parent_slot: usize,
        small_slot: usize,
    ) -> Result<SubtractionStatus> {
        debug_assert!(parent_slot != small_slot);
        debug_assert!(parent_slot < self.num_slots && small_slot < self.num_slots);
        let bin_stride = self.bins_per_slot;
        let sum_stride = bin_stride * self.num_channels;
        let (p_sums, s_sums) = split_two_disjoint(
            self.sums.as_mut_slice(),
            sum_stride,
            parent_slot,
            small_slot,
        );
        let (p_cnts, s_cnts) = split_two_disjoint(
            self.counts.as_mut_slice(),
            bin_stride,
            parent_slot,
            small_slot,
        );
        subtract_channel_histograms_in_place(
            p_sums,
            p_cnts,
            s_sums,
            s_cnts,
            bin_stride,
            self.num_channels,
            KernelBackend::Auto,
        )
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

/// Compact quantized tree for fast `0`-ULP quantized inference and OOB evaluation.
#[derive(Clone, Debug)]
struct McQuantTree {
    nodes: Vec<QuantNode>,
    cat_bitsets: Vec<u64>,
}

impl McQuantTree {
    #[inline]
    fn eval_leaf(&self, dataset: &QuantizedDataset, row: usize) -> Result<&QuantNode> {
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

struct PreparedMcContext<'a> {
    builder: MultiChannelCustomForestBuilder,
    dataset: &'a QuantizedDataset,
    mappers: &'a BinMappers,
    layout: LeafHistLayout,
    bundle_metas: Vec<HistCustomBundleMeta>,
    non_trivial_features: Vec<u32>,
    num_channels: usize,
    leaf_vector_dim: usize,
    mtry: usize,
    max_depth: u32,
    n_draw: usize,
    max_struct_len: usize,
    max_est_len: usize,
    p_1: usize,
    p_2: usize,
    sampling: Option<PreparedSamplingContext>,
    is_honest_any: bool,
    use_subtraction: bool,
    use_full_slot_scan: bool,
    slot_cap: usize,
    weights_f64: Option<Vec<f64>>,
    max_leaves: usize,
    max_nodes: usize,
    max_feature_bins: usize,
    max_cat_words: usize,
    cat_words_cap: usize,
    words_per_tree: usize,
}

impl<'a> PreparedMcContext<'a> {
    #[allow(clippy::too_many_arguments)]
    fn try_new_sampled<L: MultiChannelNodeRelabeler<Ctx>, E: LeafValueEstimator<Ctx>, Ctx: Sync>(
        builder: MultiChannelCustomForestBuilder,
        dataset: &'a QuantizedDataset,
        mappers: &'a BinMappers,
        relabeler: &L,
        estimator: &E,
        user_ctx: &Ctx,
        sample_weight: Option<WeightSlice<'_>>,
        sampling_strategy: Option<&SamplingStrategy>,
    ) -> Result<Self> {
        builder.validate()?;
        validate_dataset_and_mappers(dataset, mappers)?;
        let n_rows = dataset.n_rows();

        // Upfront OOB eligibility check for built-in sampling.
        if builder.oob_predictions && !builder.bootstrap && builder.paired_group_size.is_none() {
            let valid_subsample = match builder.max_samples {
                Some(ms) => ms.resolve(n_rows, false)? < n_rows,
                None => false,
            };
            if !valid_subsample {
                return Err(ArborError::InvalidConfig {
                    field: "oob_predictions",
                    reason: "requires bootstrap = true, paired_group_size = Some(..), or max_samples strictly < n_rows"
                        .to_string(),
                });
            }
        }

        let sampling = PreparedSamplingContext::try_new(
            n_rows,
            builder.n_trees,
            builder.bootstrap,
            builder.max_samples,
            builder.honesty,
            sampling_strategy,
            builder.paired_group_size,
            builder.determinism.seed,
        )?;

        let (n_draw, max_struct_len, max_est_len, p_1, p_2) =
            if sampling.is_default_uniform_unpaired() {
                let nd = match builder.max_samples {
                    Some(ms) => ms.resolve(n_rows, false)?,
                    None => n_rows,
                };
                let (ns, ne, p1, p2) =
                    resolve_honest_sizes(n_rows, nd, builder.bootstrap, builder.honesty)?;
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

        let is_honest_any = builder.honesty.is_some();

        Self::finish_prepare::<L, E, Ctx>(
            builder,
            dataset,
            mappers,
            relabeler,
            estimator,
            user_ctx,
            sample_weight,
            n_draw,
            max_struct_len,
            max_est_len,
            p_1,
            p_2,
            Some(sampling),
            is_honest_any,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn try_new_external_splits<
        L: MultiChannelNodeRelabeler<Ctx>,
        E: LeafValueEstimator<Ctx>,
        Ctx: Sync,
    >(
        builder: MultiChannelCustomForestBuilder,
        dataset: &'a QuantizedDataset,
        mappers: &'a BinMappers,
        sample_splits: &[TreeSampleSplit<'_>],
        relabeler: &L,
        estimator: &E,
        user_ctx: &Ctx,
        sample_weight: Option<WeightSlice<'_>>,
    ) -> Result<Self> {
        builder.validate()?;
        validate_dataset_and_mappers(dataset, mappers)?;
        let n_trees = builder.n_trees as usize;
        if sample_splits.len() != n_trees {
            return Err(ArborError::ShapeMismatch {
                context: "sample_splits",
                expected: n_trees,
                actual: sample_splits.len(),
            });
        }
        let n_rows = dataset.n_rows();
        let mut stamp = vec![0u32; n_rows];
        let mut gen_tag = 0u32;
        let mut max_struct_len = 0usize;
        let mut max_est_len = 0usize;
        let mut is_honest_any = false;

        for (t, split) in sample_splits.iter().enumerate() {
            let s_rows = match *split {
                TreeSampleSplit::InBag { rows } => rows,
                TreeSampleSplit::Honest { structure_rows, .. } => structure_rows,
            };
            if s_rows.is_empty() {
                return Err(ArborError::InvalidData {
                    context: "TreeSampleSplit",
                    reason: format!("tree {t} has empty structure_rows"),
                });
            }
            max_struct_len = max_struct_len.max(s_rows.len());
            gen_tag = gen_tag.wrapping_add(1);
            if gen_tag == 0 {
                stamp.fill(0);
                gen_tag = 1;
            }
            for &r in s_rows {
                if (r as usize) >= n_rows {
                    return Err(ArborError::InvalidData {
                        context: "TreeSampleSplit",
                        reason: format!("tree {t} structure row {r} out of range 0..{n_rows}"),
                    });
                }
                stamp[r as usize] = gen_tag;
            }
            if let TreeSampleSplit::Honest {
                estimation_rows, ..
            } = *split
            {
                is_honest_any = true;
                if estimation_rows.is_empty() {
                    return Err(ArborError::InvalidData {
                        context: "TreeSampleSplit::Honest",
                        reason: format!("tree {t} has empty estimation_rows"),
                    });
                }
                max_est_len = max_est_len.max(estimation_rows.len());
                for &r in estimation_rows {
                    if (r as usize) >= n_rows {
                        return Err(ArborError::InvalidData {
                            context: "TreeSampleSplit::Honest",
                            reason: format!("tree {t} estimation row {r} out of range 0..{n_rows}"),
                        });
                    }
                    if stamp[r as usize] == gen_tag {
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

        Self::finish_prepare::<L, E, Ctx>(
            builder,
            dataset,
            mappers,
            relabeler,
            estimator,
            user_ctx,
            sample_weight,
            max_struct_len,
            max_struct_len,
            max_est_len,
            0,
            0,
            None,
            is_honest_any,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_prepare<L: MultiChannelNodeRelabeler<Ctx>, E: LeafValueEstimator<Ctx>, Ctx: Sync>(
        builder: MultiChannelCustomForestBuilder,
        dataset: &'a QuantizedDataset,
        mappers: &'a BinMappers,
        relabeler: &L,
        estimator: &E,
        user_ctx: &Ctx,
        sample_weight: Option<WeightSlice<'_>>,
        n_draw: usize,
        max_struct_len: usize,
        max_est_len: usize,
        p_1: usize,
        p_2: usize,
        sampling: Option<PreparedSamplingContext>,
        is_honest_any: bool,
    ) -> Result<Self> {
        const CTX: &str = "MultiChannelCustomForestBuilder";
        let n_rows = dataset.n_rows();
        let n_features = dataset.n_features();

        let num_channels = relabeler.num_channels(user_ctx);
        if num_channels == 0 {
            return Err(ArborError::InvalidConfig {
                field: "num_channels",
                reason: "MultiChannelNodeRelabeler::num_channels must be >= 1, got 0".to_string(),
            });
        }
        let leaf_vector_dim = estimator.leaf_vector_dim(user_ctx);
        if leaf_vector_dim == 0 || u32::try_from(leaf_vector_dim).is_err() {
            return Err(ArborError::InvalidConfig {
                field: "leaf_vector_dim",
                reason: format!(
                    "LeafValueEstimator::leaf_vector_dim must be in 1..={}, got {leaf_vector_dim}",
                    u32::MAX
                ),
            });
        }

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

        let layout = dataset.build_leaf_hist_layout()?;
        let mut bundle_metas = Vec::with_capacity(dataset.num_bundles());
        for bundle in dataset.bundles() {
            let (group_slot_start, group_slot_len, eb_to_rel_slot_bin) =
                bundle.build_group_rel_slot_lut(&layout)?;
            bundle_metas.push(HistCustomBundleMeta {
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
        let max_cat_words = max_cat_bins.div_ceil(64).max(1);

        let mtry = builder.max_features.resolve(n_features)?;
        let max_depth = builder.max_depth.unwrap_or(MAX_FOREST_DEPTH);
        let max_struct_len_nz = max_struct_len.max(1);
        let depth_cap = 1usize.checked_shl(max_depth.min(62)).unwrap_or(usize::MAX);
        let sample_cap = (max_struct_len_nz / (builder.min_samples_leaf as usize).max(1)).max(1);
        let max_leaves = sample_cap.min(depth_cap).max(1);
        let max_nodes = max_leaves.saturating_mul(2).saturating_sub(1).max(1);
        let max_internal = max_leaves.saturating_sub(1);
        let cat_words_cap = if max_raw_cat_words > 0 {
            let words_per_split = max_raw_cat_words.max(max_cat_words);
            max_internal
                .saturating_mul(words_per_split)
                .min(MAX_EAGER_CAT_WORDS)
        } else {
            0
        };

        // Guard buffer sizes against overflow upfront.
        let _ = max_struct_len_nz
            .checked_mul(num_channels)
            .ok_or_else(|| ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "max_struct_len ({max_struct_len_nz}) * num_channels ({num_channels}) overflows usize"
                ),
            })?;
        let _ = max_feature_bins
            .checked_mul(num_channels)
            .ok_or_else(|| ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "max_feature_bins ({max_feature_bins}) * num_channels ({num_channels}) overflows usize"
                ),
            })?;
        let _ = max_leaves
            .checked_mul(leaf_vector_dim)
            .ok_or_else(|| ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "max_leaves ({max_leaves}) * leaf_vector_dim ({leaf_vector_dim}) overflows usize"
                ),
            })?;

        // Decide full-slot vs single-feature and subtraction slot capacity under the 32 MiB/worker cap.
        let want_full_slot = !non_trivial_features.is_empty() && mtry >= non_trivial_features.len();
        let total_padded_bins = layout.total_padded_bins();
        let one_slot_sum_bytes = total_padded_bins
            .checked_mul(num_channels)
            .and_then(|n| n.checked_mul(core::mem::size_of::<f64>()));
        let one_slot_cnt_bytes = total_padded_bins.checked_mul(core::mem::size_of::<u32>());
        let one_slot_bytes = match (one_slot_sum_bytes, one_slot_cnt_bytes) {
            (Some(sb), Some(cb)) => sb.checked_add(cb),
            _ => None,
        };

        let (use_subtraction, use_full_slot_scan, slot_cap) = if want_full_slot {
            if L::IS_NODE_INVARIANT {
                let desired_slots = compute_subtraction_slot_cap(max_depth, max_struct_len_nz);
                let sub_fits = one_slot_bytes
                    .and_then(|b| b.checked_mul(desired_slots))
                    .is_some_and(|tot| tot <= MAX_MC_POOL_BYTES_PER_WORKER);
                if sub_fits {
                    (true, true, desired_slots)
                } else if one_slot_bytes.is_some_and(|b| b <= MAX_MC_POOL_BYTES_PER_WORKER) {
                    (false, true, 1)
                } else {
                    (false, false, 0)
                }
            } else if one_slot_bytes.is_some_and(|b| b <= MAX_MC_POOL_BYTES_PER_WORKER) {
                (false, true, 1)
            } else {
                (false, false, 0)
            }
        } else {
            (false, false, 0)
        };

        Ok(Self {
            builder,
            dataset,
            mappers,
            layout,
            bundle_metas,
            non_trivial_features,
            num_channels,
            leaf_vector_dim,
            mtry,
            max_depth,
            n_draw,
            max_struct_len: max_struct_len_nz,
            max_est_len,
            p_1,
            p_2,
            sampling,
            is_honest_any,
            use_subtraction,
            use_full_slot_scan,
            slot_cap,
            weights_f64,
            max_leaves,
            max_nodes,
            max_feature_bins,
            max_cat_words,
            cat_words_cap,
            words_per_tree: n_rows.div_ceil(64),
        })
    }
}

struct McWorkerWorkspace<RS, LS, ES> {
    rule_scratch: RS,
    relabel_scratch: LS,
    estimator_scratch: ES,
    indices: DoubleIndexBuf,
    partition: DataPartition,
    bag_counts: Vec<u32>,
    sampling_scratch: Option<SamplingScratch>,
    actual_est_len: usize,
    feat_perm: Vec<u32>,
    // Pre-allocated node relabeling & channel storage buffers.
    node_weights: Vec<f64>,
    relabel_out: Vec<f64>,
    ordered_channels_f32: AlignedVec<f32, 64>,
    ordered_channels_f64: AlignedVec<f64, 64>,
    // Compact invariant row cache (`min(n_rows, max_struct_len) * C`) when `L::IS_NODE_INVARIANT`.
    row_to_cache_slot: Vec<u32>,
    inv_cache_f32: Vec<f32>,
    inv_cache_f64: Vec<f64>,
    node_sums: Vec<f64>,
    // Histogram storage.
    hist_pool: Option<MultiChannelHistPool>,
    single_sums: AlignedVec<f64, 64>,
    single_counts: Vec<u32>,
    cand_cat_bs: Vec<u64>,
    best_cat_bs: Vec<u64>,
    free_slots: Vec<usize>,
    dfs_stack: Vec<HistDfsFrame>,
    build_nodes: Vec<HistBuildNode>,
    build_quant_cat_bitsets: Vec<u64>,
    bfs_queue: Vec<HistBfsEntry>,
    // Compiled tree outputs.
    compiled_nodes: Vec<TreeNode>,
    compiled_stats: Vec<TreeNodeStat>,
    compiled_raw_cat_bitsets: Vec<u64>,
    compiled_quant_nodes: Vec<QuantNode>,
    compiled_quant_cat_bitsets: Vec<u64>,
    compiled_scaled_leaf_values: Vec<f64>,
    compiled_unscaled_leaf_values: Vec<f64>,
    compiled_leaf_ranges: Vec<(usize, usize)>,
    compiled_tree_mdi: Vec<f64>,
    compiled_num_leaves: u32,
    // Leaf estimation & honesty buffers.
    leaf_val_buf: Vec<f64>,
    leaf_bfs_node_idx: Vec<u32>,
    leaf_depths: Vec<u32>,
    leaf_build_ids: Vec<usize>,
    pool_p1: Vec<u32>,
    pool_p2: Vec<u32>,
    est_indices: Vec<u32>,
    est_leaf_ids: Vec<u32>,
    est_count: Vec<u32>,
    est_sum_hess: Vec<f64>,
    build_to_bfs_leaf: Vec<u32>,
    leaf_est_offsets: Vec<usize>,
    leaf_est_cursors: Vec<usize>,
    est_grouped_rows: Vec<u32>,
    est_grouped_weights: Vec<f64>,
    // Per-tree in-bag bitmask when `oob_predictions == true`.
    in_bag_words: Vec<u64>,
}

impl<RS, LS, ES> McWorkerWorkspace<RS, LS, ES> {
    fn try_new<L: MultiChannelNodeRelabeler<Ctx>, Ctx: Sync>(
        ctx: &PreparedMcContext<'_>,
        rule_scratch: RS,
        relabel_scratch: LS,
        estimator_scratch: ES,
    ) -> Result<Self> {
        let n_rows = ctx.dataset.n_rows();
        let index_cap = n_rows.max(ctx.max_struct_len);
        let is_honest = ctx.max_est_len > 0;
        let c = ctx.num_channels;
        let dim = ctx.leaf_vector_dim;

        let indices = DoubleIndexBuf::try_new(index_cap)?;
        let partition = DataPartition::try_new(index_cap, 1)?;

        let ordered_len = ctx.max_struct_len * c;
        let (ordered_channels_f32, ordered_channels_f64) = match ctx.builder.channel_precision {
            GradHessPrecision::F32 => (
                AlignedVec::<f32, 64>::try_zeroed(ordered_len)?,
                AlignedVec::<f64, 64>::new(),
            ),
            GradHessPrecision::F64 => (
                AlignedVec::<f32, 64>::new(),
                AlignedVec::<f64, 64>::try_zeroed(ordered_len)?,
            ),
        };

        let (row_to_cache_slot, inv_cache_f32, inv_cache_f64) = if L::IS_NODE_INVARIANT {
            let unique_cap = n_rows.min(ctx.max_struct_len);
            let cache_elems = unique_cap * c;
            match ctx.builder.channel_precision {
                GradHessPrecision::F32 => {
                    (vec![0u32; n_rows], vec![0.0_f32; cache_elems], Vec::new())
                }
                GradHessPrecision::F64 => {
                    (vec![0u32; n_rows], Vec::new(), vec![0.0_f64; cache_elems])
                }
            }
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };

        let hist_pool = if ctx.slot_cap > 0 {
            Some(MultiChannelHistPool::try_new(
                ctx.slot_cap,
                ctx.layout.total_padded_bins(),
                c,
            )?)
        } else {
            None
        };
        let mut free_slots = Vec::with_capacity(ctx.slot_cap);
        for s in (0..ctx.slot_cap).rev() {
            free_slots.push(s);
        }

        let (single_sums, single_counts) = if !ctx.use_full_slot_scan {
            (
                AlignedVec::<f64, 64>::try_zeroed(ctx.max_feature_bins * c)?,
                vec![0u32; ctx.max_feature_bins],
            )
        } else {
            (AlignedVec::<f64, 64>::new(), Vec::new())
        };

        let sampling_scratch = ctx
            .sampling
            .as_ref()
            .filter(|s| !s.is_default_uniform_unpaired())
            .map(SamplingScratch::new);

        let grouped_cap = ctx.max_struct_len.max(ctx.max_est_len);
        let scaled_leaf_cap = if dim >= 2 { ctx.max_leaves * dim } else { 0 };
        let unscaled_leaf_cap = if ctx.builder.oob_predictions {
            ctx.max_leaves * dim
        } else {
            0
        };

        Ok(Self {
            rule_scratch,
            relabel_scratch,
            estimator_scratch,
            indices,
            partition,
            bag_counts: vec![0u32; n_rows],
            sampling_scratch,
            actual_est_len: ctx.max_est_len,
            feat_perm: ctx.non_trivial_features.clone(),
            node_weights: vec![1.0_f64; ctx.max_struct_len],
            relabel_out: vec![0.0_f64; ctx.max_struct_len * c],
            ordered_channels_f32,
            ordered_channels_f64,
            row_to_cache_slot,
            inv_cache_f32,
            inv_cache_f64,
            node_sums: vec![0.0_f64; c],
            hist_pool,
            single_sums,
            single_counts,
            cand_cat_bs: vec![0u64; ctx.max_cat_words],
            best_cat_bs: vec![0u64; ctx.max_cat_words],
            free_slots,
            dfs_stack: Vec::with_capacity((ctx.max_depth as usize) + 2),
            build_nodes: Vec::with_capacity(ctx.max_nodes),
            build_quant_cat_bitsets: Vec::with_capacity(ctx.cat_words_cap),
            bfs_queue: Vec::with_capacity(ctx.max_nodes),
            compiled_nodes: Vec::with_capacity(ctx.max_nodes),
            compiled_stats: Vec::with_capacity(ctx.max_nodes),
            compiled_raw_cat_bitsets: Vec::with_capacity(ctx.cat_words_cap),
            compiled_quant_nodes: Vec::with_capacity(ctx.max_nodes),
            compiled_quant_cat_bitsets: Vec::with_capacity(ctx.cat_words_cap),
            compiled_scaled_leaf_values: Vec::with_capacity(scaled_leaf_cap),
            compiled_unscaled_leaf_values: Vec::with_capacity(unscaled_leaf_cap),
            compiled_leaf_ranges: if !is_honest && ctx.builder.leaf_membership {
                Vec::with_capacity(ctx.max_leaves)
            } else {
                Vec::new()
            },
            compiled_tree_mdi: vec![0.0_f64; ctx.dataset.n_features()],
            compiled_num_leaves: 0,
            leaf_val_buf: vec![0.0_f64; dim],
            leaf_bfs_node_idx: Vec::with_capacity(ctx.max_leaves),
            leaf_depths: Vec::with_capacity(ctx.max_leaves),
            leaf_build_ids: Vec::with_capacity(ctx.max_leaves),
            pool_p1: vec![0u32; ctx.p_1],
            pool_p2: vec![0u32; ctx.p_2],
            est_indices: vec![0u32; ctx.max_est_len],
            est_leaf_ids: vec![0u32; ctx.max_est_len],
            est_count: if is_honest {
                vec![0u32; ctx.max_nodes]
            } else {
                Vec::new()
            },
            est_sum_hess: if is_honest {
                vec![0.0_f64; ctx.max_nodes]
            } else {
                Vec::new()
            },
            build_to_bfs_leaf: if is_honest {
                vec![0u32; ctx.max_nodes]
            } else {
                Vec::new()
            },
            leaf_est_offsets: if is_honest {
                vec![0usize; ctx.max_leaves + 1]
            } else {
                Vec::new()
            },
            leaf_est_cursors: if is_honest {
                vec![0usize; ctx.max_leaves]
            } else {
                Vec::new()
            },
            est_grouped_rows: vec![0u32; grouped_cap],
            est_grouped_weights: vec![0.0_f64; grouped_cap],
            in_bag_words: if ctx.builder.oob_predictions {
                vec![0u64; ctx.words_per_tree]
            } else {
                Vec::new()
            },
        })
    }

    #[inline]
    fn reset_free_slots(&mut self, slot_cap: usize) {
        self.free_slots.clear();
        for s in (0..slot_cap).rev() {
            self.free_slots.push(s);
        }
    }
}

type McErrSlot<RE, LE, EE> = Mutex<Option<MultiChannelCustomFitError<RE, LE, EE>>>;
type IndexedMcErrSlot<RE, LE, EE> = Mutex<Option<(usize, MultiChannelCustomFitError<RE, LE, EE>)>>;

struct McBuiltSlot {
    flat_tree: FlatTree,
    quant_tree: McQuantTree,
    unscaled_leaf_values: Vec<f64>,
    in_bag_words: Vec<u64>,
    tree_mdi: Vec<f64>,
    leaf_membership: Option<TreeLeafMembership>,
}

fn fit_mc_internal<
    Ctx: Sync,
    R: MultiChannelHistogramSplitRule<Ctx>,
    L: MultiChannelNodeRelabeler<Ctx>,
    E: LeafValueEstimator<Ctx>,
>(
    prepared: &PreparedMcContext<'_>,
    external_splits: Option<&[TreeSampleSplit<'_>]>,
    rule: &R,
    relabeler: &L,
    estimator: &E,
    user_ctx: &Ctx,
    pool: &ThreadPool,
) -> MultiChannelFitResult<FittedMultiChannelCustomForest, R::Error, L::Error, E::Error> {
    let n_trees = prepared.builder.n_trees as usize;
    let n_rows = prepared.dataset.n_rows();
    let n_cols = prepared.dataset.n_features();
    let dim = prepared.leaf_vector_dim;
    let master_rng = Xoshiro256PlusPlus::from_seed(prepared.builder.determinism.seed);
    let serial_pool = ThreadPool::new(1)?;

    let max_leaf_samples = prepared.max_struct_len.max(prepared.max_est_len);
    let n_workers = pool.num_threads().min(n_trees).max(1);
    let mut init_err: Option<MultiChannelCustomFitError<R::Error, L::Error, E::Error>> = None;
    let mut workers = PerThreadScratch::try_new_with(pool.num_threads().max(1), |tid| {
        if tid >= n_workers || init_err.is_some() {
            return None;
        }
        let rs = match rule.make_scratch(prepared.max_feature_bins, prepared.num_channels) {
            Ok(s) => s,
            Err(e) => {
                init_err = Some(MultiChannelCustomFitError::Rule(e));
                return None;
            }
        };
        let ls = match relabeler.make_scratch(prepared.max_struct_len, prepared.num_channels) {
            Ok(s) => s,
            Err(e) => {
                init_err = Some(MultiChannelCustomFitError::Relabeler(e));
                return None;
            }
        };
        let es = match estimator.make_scratch(max_leaf_samples, dim) {
            Ok(s) => s,
            Err(e) => {
                init_err = Some(MultiChannelCustomFitError::Estimator(e));
                return None;
            }
        };
        match McWorkerWorkspace::try_new::<L, Ctx>(prepared, rs, ls, es) {
            Ok(ws) => Some(ws),
            Err(e) => {
                init_err = Some(MultiChannelCustomFitError::Arbor(e));
                None
            }
        }
    })?;
    if let Some(err) = init_err {
        return Err(err);
    }

    let result_slots: Vec<Mutex<Option<McBuiltSlot>>> =
        (0..n_trees).map(|_| Mutex::new(None)).collect();
    let err_slots: Vec<McErrSlot<R::Error, L::Error, E::Error>> =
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
            let ext_split = external_splits.map(|s| s[t]);
            match build_mc_tree_into_ws(
                prepared,
                t,
                ext_split,
                rule,
                relabeler,
                estimator,
                user_ctx,
                &master_rng,
                ws,
                &serial_pool,
            )
            .and_then(|()| {
                materialize_mc_slot(prepared, ws).map_err(MultiChannelCustomFitError::Arbor)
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
    let mut quant_trees = Vec::with_capacity(n_trees);
    let mut unscaled_per_tree = if prepared.builder.oob_predictions {
        Vec::with_capacity(n_trees)
    } else {
        Vec::new()
    };
    let mut in_bag_per_tree = if prepared.builder.oob_predictions {
        Vec::with_capacity(n_trees)
    } else {
        Vec::new()
    };
    let mut tree_memberships = if prepared.builder.leaf_membership {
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
            return Err(MultiChannelCustomFitError::Arbor(ArborError::InvalidData {
                context: "MultiChannelCustomForestBuilder",
                reason: format!("missing built multi-channel tree slot {t}"),
            }));
        };
        flat_trees.push(slot.flat_tree);
        quant_trees.push(slot.quant_tree);
        if prepared.builder.oob_predictions {
            unscaled_per_tree.push(slot.unscaled_leaf_values);
            in_bag_per_tree.push(slot.in_bag_words);
        }
        if prepared.builder.leaf_membership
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

    let (oob_predictions, oob_counts) = if prepared.builder.oob_predictions {
        let (preds, counts) = compute_mc_oob_parallel(
            prepared.dataset,
            &quant_trees,
            &unscaled_per_tree,
            &in_bag_per_tree,
            prepared.words_per_tree,
            dim,
            pool,
        )?;
        (Some(preds), Some(counts))
    } else {
        (None, None)
    };

    let ensemble = TreeEnsemble::try_new_with_leaf_dim(
        n_cols,
        vec![0.0_f64; dim],
        PostTransform::Identity,
        dim as u32,
        flat_trees,
    )?;
    let leaf_membership = if prepared.builder.leaf_membership {
        Some(ForestLeafMembership::from_trees(n_rows, tree_memberships))
    } else {
        None
    };

    Ok(FittedMultiChannelCustomForest {
        builder: prepared.builder,
        ensemble,
        quant_trees,
        bin_mappers: prepared.mappers.clone(),
        num_channels: prepared.num_channels,
        leaf_vector_dim: dim,
        is_honest: prepared.is_honest_any,
        feature_importances: mdi,
        leaf_membership,
        group_provenance: prepared
            .sampling
            .as_ref()
            .and_then(|s| s.provenance().cloned()),
        oob_predictions,
        oob_counts,
    })
}

/// Builds a single multi-channel custom histogram tree `tree_idx` into `ws` with **zero heap
/// allocations**.
#[allow(clippy::too_many_arguments)]
fn build_mc_tree_into_ws<
    Ctx: Sync,
    R: MultiChannelHistogramSplitRule<Ctx>,
    L: MultiChannelNodeRelabeler<Ctx>,
    E: LeafValueEstimator<Ctx>,
>(
    ctx: &PreparedMcContext<'_>,
    tree_idx: usize,
    external_split: Option<TreeSampleSplit<'_>>,
    rule: &R,
    relabeler: &L,
    estimator: &E,
    user_ctx: &Ctx,
    master_rng: &Xoshiro256PlusPlus,
    ws: &mut McWorkerWorkspace<R::Scratch, L::Scratch, E::Scratch>,
    serial_pool: &ThreadPool,
) -> MultiChannelFitResult<(), R::Error, L::Error, E::Error> {
    let n_rows = ctx.dataset.n_rows();
    let mut tree_rng = master_rng.fork_stream(tree_idx as u64);

    // 1. Populate structure rows into `ws.indices.active_mut()[0..actual_struct_len]` (monotone
    //    non-decreasing order!) and optional honest estimation rows into `ws.est_indices`.
    let actual_struct_len: usize;
    let actual_est_len: usize;
    let is_honest: bool;
    if let Some(split) = external_split {
        match split {
            TreeSampleSplit::InBag { rows } => {
                actual_struct_len = rows.len();
                actual_est_len = 0;
                is_honest = false;
                let active = ws.indices.active_mut();
                active[..actual_struct_len].copy_from_slice(rows);
                active[..actual_struct_len].sort_unstable();
            }
            TreeSampleSplit::Honest {
                structure_rows,
                estimation_rows,
            } => {
                actual_struct_len = structure_rows.len();
                actual_est_len = estimation_rows.len();
                is_honest = true;
                let active = ws.indices.active_mut();
                active[..actual_struct_len].copy_from_slice(structure_rows);
                active[..actual_struct_len].sort_unstable();
                ws.est_indices[..actual_est_len].copy_from_slice(estimation_rows);
                ws.est_indices[..actual_est_len].sort_unstable();
            }
        }
    } else {
        let Some(sampling) = ctx.sampling.as_ref() else {
            return Err(MultiChannelCustomFitError::Arbor(ArborError::InvalidData {
                context: "build_mc_tree_into_ws",
                reason: "missing sampling context".to_string(),
            }));
        };
        is_honest = ctx.builder.honesty.is_some();
        if !sampling.is_default_uniform_unpaired() {
            let Some(samp_scratch) = ws.sampling_scratch.as_mut() else {
                return Err(MultiChannelCustomFitError::Arbor(ArborError::InvalidData {
                    context: "build_mc_tree_into_ws",
                    reason: "missing SamplingScratch".to_string(),
                }));
            };
            let drawn = sampling.draw_tree_sample(
                tree_idx,
                &mut tree_rng,
                samp_scratch,
                ws.indices.active_mut(),
                &mut ws.est_indices,
                &mut [],
                false,
            );
            actual_struct_len = drawn.struct_len;
            actual_est_len = drawn.est_len;
        } else {
            let n_draw = ctx.n_draw;
            let n_struct = ctx.max_struct_len;
            let n_est = ctx.max_est_len;
            actual_struct_len = n_struct;
            actual_est_len = n_est;
            if !is_honest {
                if ctx.builder.bootstrap {
                    ws.bag_counts[..n_rows].fill(0);
                    for _ in 0..n_draw {
                        let r = tree_rng.next_usize_below(n_rows);
                        ws.bag_counts[r] += 1;
                    }
                    let mut pos = 0usize;
                    let active = ws.indices.active_mut();
                    for (r, &cnt) in ws.bag_counts[..n_rows].iter().enumerate() {
                        for _ in 0..cnt {
                            active[pos] = r as u32;
                            pos += 1;
                        }
                    }
                } else if n_draw < n_rows {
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
                        }
                    }
                } else {
                    ws.indices.reset_identity();
                }
            } else if !ctx.builder.bootstrap {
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
                let active = ws.indices.active_mut();
                for k in 0..n_draw {
                    let row = ws.bag_counts[k];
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
                    for _ in 0..cnt {
                        active[out1] = row;
                        out1 += 1;
                    }
                }
                let mut out2 = 0usize;
                for &row in &ws.pool_p2[..p_2] {
                    let cnt = ws.bag_counts[row as usize];
                    for _ in 0..cnt {
                        ws.est_indices[out2] = row;
                        out2 += 1;
                    }
                }
            }
        }
    }
    ws.actual_est_len = actual_est_len;

    // Record exact `I_1 \cup I_2` in-bag bitmask before any partitioning when OOB is enabled.
    if ctx.builder.oob_predictions {
        ws.in_bag_words.fill(0);
        for &r in &ws.indices.active()[..actual_struct_len] {
            let ru = r as usize;
            ws.in_bag_words[ru >> 6] |= 1u64 << (ru & 63);
        }
        if is_honest {
            for &r in &ws.est_indices[..actual_est_len] {
                let ru = r as usize;
                ws.in_bag_words[ru >> 6] |= 1u64 << (ru & 63);
            }
        }
    }

    let root_range = NodeRange::new(0, actual_struct_len);

    // 2. Reset transient per-tree buffers.
    ws.build_nodes.clear();
    ws.build_quant_cat_bitsets.clear();
    ws.dfs_stack.clear();
    ws.compiled_nodes.clear();
    ws.compiled_stats.clear();
    ws.compiled_raw_cat_bitsets.clear();
    ws.compiled_quant_nodes.clear();
    ws.compiled_quant_cat_bitsets.clear();
    ws.compiled_scaled_leaf_values.clear();
    ws.compiled_unscaled_leaf_values.clear();
    ws.compiled_leaf_ranges.clear();
    ws.compiled_tree_mdi.fill(0.0);
    ws.compiled_num_leaves = 0;
    ws.leaf_bfs_node_idx.clear();
    ws.leaf_depths.clear();
    ws.leaf_build_ids.clear();

    if ctx.use_subtraction {
        ws.reset_free_slots(ctx.slot_cap);
    }

    // 3. Compute exact root sample weight and (if `L::IS_NODE_INVARIANT`) populate compact
    //    per-row invariant channel cache once at the root.
    let root_sum_hess = compute_node_weight(ctx, &ws.indices.active()[root_range.as_range()]);
    let root_relabel_ok = if L::IS_NODE_INVARIANT {
        populate_mc_invariant_cache::<Ctx, R::Error, L, E::Error>(
            ctx,
            ws,
            tree_idx,
            root_range,
            root_sum_hess,
            relabeler,
            user_ctx,
        )?
    } else {
        true
    };

    ws.build_nodes.push(HistBuildNode {
        is_leaf: true,
        sum_grad: 0.0,
        sum_hess: root_sum_hess,
        sample_count: actual_struct_len as u32,
        range_start: root_range.start,
        range_len: root_range.len,
        ..HistBuildNode::default()
    });

    let min_split = ctx.builder.min_samples_split as usize;
    let min_leaf = ctx.builder.min_samples_leaf as usize;
    let n_nt = ctx.non_trivial_features.len();

    let can_split_node = |len: usize, depth: u32, sum_hess: f64| -> bool {
        n_nt > 0
            && depth < ctx.max_depth
            && len >= min_split
            && len >= min_leaf.saturating_mul(2)
            && sum_hess > 0.0
    };

    if root_relabel_ok && can_split_node(actual_struct_len, 0, root_sum_hess) {
        let inv_w_root = 1.0 / root_sum_hess;
        let det_partition_cfg = DeterminismConfig {
            deterministic: true,
            ..ctx.builder.determinism
        };

        let root_slot = if ctx.use_subtraction {
            let Some(slot) = ws.free_slots.pop() else {
                return Err(MultiChannelCustomFitError::Arbor(ArborError::InvalidData {
                    context: "build_mc_tree_into_ws",
                    reason: "multi-channel histogram slot pool empty at root".to_string(),
                }));
            };
            gather_and_sum_invariant_channels(ctx, ws, root_range)?;
            build_mc_full_slot_hist(ctx, ws, root_range, slot)?;
            Some(slot)
        } else {
            None
        };

        ws.dfs_stack.push(HistDfsFrame {
            node_id: 0,
            range: root_range,
            hist_slot: root_slot,
            depth: 0,
        });

        while let Some(frame) = ws.dfs_stack.pop() {
            let node_id = frame.node_id;
            let range = frame.range;
            let depth = frame.depth;
            let node_w = ws.build_nodes[node_id].sum_hess;

            // Step A: Populate `ws.node_sums[..C]` and (when `!L::IS_NODE_INVARIANT`) invoke
            // `relabeler.relabel_node` to pack `ws.ordered_channels_{f32,f64}`.
            if L::IS_NODE_INVARIANT {
                if ctx.use_subtraction {
                    // In subtraction mode, compute exact `ws.node_sums[..C]` directly from the
                    // compact invariant row cache (no full gather needed for subtracted siblings).
                    sum_mc_invariant_cache(ctx, ws, range);
                } else {
                    gather_and_sum_invariant_channels(ctx, ws, range)?;
                }
            } else {
                let len = range.len;
                let active_slice = &ws.indices.active()[range.as_range()];
                match ctx.weights_f64.as_deref() {
                    Some(w_slice) => {
                        for (i, &r) in active_slice.iter().enumerate() {
                            ws.node_weights[i] = w_slice[r as usize];
                        }
                    }
                    None => {
                        ws.node_weights[..len].fill(1.0);
                    }
                }
                let relabel_ctx = NodeSplitContext {
                    tree_idx,
                    depth,
                    structure_rows: active_slice,
                    structure_weights: &ws.node_weights[..len],
                    total_weight: node_w,
                    root_weight: root_sum_hess,
                    min_samples_leaf: ctx.builder.min_samples_leaf,
                };
                let keep_going = relabeler
                    .relabel_node(
                        &relabel_ctx,
                        user_ctx,
                        &mut ws.relabel_out[..len * ctx.num_channels],
                        &mut ws.relabel_scratch,
                    )
                    .map_err(MultiChannelCustomFitError::Relabeler)?;
                if !keep_going {
                    if let Some(slot) = frame.hist_slot {
                        ws.free_slots.push(slot);
                    }
                    continue;
                }
                pack_and_sum_relabeled_channels(ctx, ws, len)?;
            }

            // Step B: Invoke `MultiChannelHistogramSplitRule::prepare_node`.
            let rule_continue = {
                let node_ctx = MultiChannelHistogramNodeContext {
                    tree_idx,
                    depth,
                    structure_rows: &ws.indices.active()[range.as_range()],
                    sample_count: range.len as u32,
                    num_channels: ctx.num_channels,
                    node_sums: &ws.node_sums[..ctx.num_channels],
                    node_weight: node_w,
                    root_weight: root_sum_hess,
                    inv_root_weight: inv_w_root,
                    min_samples_leaf: ctx.builder.min_samples_leaf,
                    min_split_score: ctx.builder.min_split_score,
                };
                rule.prepare_node(&node_ctx, user_ctx, &mut ws.rule_scratch)
                    .map_err(MultiChannelCustomFitError::Rule)?
            };
            if !rule_continue {
                if let Some(slot) = frame.hist_slot {
                    ws.free_slots.push(slot);
                }
                continue;
            }

            // Step C: Build & score multi-channel feature histograms.
            let best_opt = if ctx.use_subtraction {
                let Some(slot) = frame.hist_slot else {
                    return Err(MultiChannelCustomFitError::Arbor(ArborError::InvalidData {
                        context: "build_mc_tree_into_ws",
                        reason: "missing histogram slot in subtraction mode".to_string(),
                    }));
                };
                score_mc_full_slot_features::<Ctx, R, L::Scratch, L::Error, E::Scratch, E::Error>(
                    ctx,
                    ws,
                    slot,
                    tree_idx,
                    depth,
                    range,
                    node_w,
                    root_sum_hess,
                    inv_w_root,
                    rule,
                    user_ctx,
                )?
            } else if ctx.use_full_slot_scan {
                // Full-feature scan with subtraction bypassed (either `!IS_NODE_INVARIANT` or
                // pool cap allowed only 1 slot): build directly into slot 0.
                build_mc_full_slot_hist(ctx, ws, range, 0)?;
                score_mc_full_slot_features::<Ctx, R, L::Scratch, L::Error, E::Scratch, E::Error>(
                    ctx,
                    ws,
                    0,
                    tree_idx,
                    depth,
                    range,
                    node_w,
                    root_sum_hess,
                    inv_w_root,
                    rule,
                    user_ctx,
                )?
            } else {
                // Single-feature L1d-compact path (`mtry < n_nt` or `32 MiB` pool cap fallback).
                score_mc_single_slot_features::<Ctx, R, L, E>(
                    ctx,
                    ws,
                    tree_idx,
                    depth,
                    range,
                    node_w,
                    root_sum_hess,
                    inv_w_root,
                    rule,
                    user_ctx,
                    &mut tree_rng,
                )?
            };

            let Some(best) = best_opt else {
                if let Some(slot) = frame.hist_slot {
                    ws.free_slots.push(slot);
                }
                continue;
            };

            // Step D: Partition sample indices deterministically via `DataPartition`.
            let feat_idx = best.feature as usize;
            let cat_words = usize::from(best.cat_words);
            let decision = if best.is_categorical {
                SplitDecision {
                    kind: SplitKind::CategoricalBitset {
                        left_bitset: &ws.best_cat_bs[..cat_words],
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
                serial_pool,
            )?;

            if left_range.len < min_leaf || right_range.len < min_leaf {
                if let Some(slot) = frame.hist_slot {
                    ws.free_slots.push(slot);
                }
                continue;
            }

            let (cat_offset, stored_cat_words) = if best.is_categorical {
                let off = ws.build_quant_cat_bitsets.len();
                let off_u32 = u32::try_from(off).map_err(|_| {
                    MultiChannelCustomFitError::Arbor(ArborError::InvalidData {
                        context: "build_mc_tree_into_ws",
                        reason: format!("quant cat bitset offset {off} exceeds u32::MAX"),
                    })
                })?;
                ws.build_quant_cat_bitsets
                    .extend_from_slice(&ws.best_cat_bs[..cat_words]);
                (off_u32, best.cat_words)
            } else {
                (0u32, 0u16)
            };

            let left_id = ws.build_nodes.len();
            let right_id = left_id + 1;
            if right_id >= ctx.max_nodes {
                return Err(MultiChannelCustomFitError::Arbor(ArborError::InvalidData {
                    context: "build_mc_tree_into_ws",
                    reason: format!(
                        "node count {} exceeded max_nodes {}",
                        right_id + 1,
                        ctx.max_nodes
                    ),
                }));
            }
            let child_depth = depth + 1;

            let lw = compute_node_weight(ctx, &ws.indices.active()[left_range.as_range()]);
            let rw = compute_node_weight(ctx, &ws.indices.active()[right_range.as_range()]);

            let meta = &ctx.dataset.column_metas()[feat_idx];
            {
                let parent = &mut ws.build_nodes[node_id];
                parent.is_leaf = false;
                parent.is_categorical = best.is_categorical;
                parent.default_left = best.default_left;
                parent.has_missing_bin = meta.has_missing;
                parent.missing_bin = meta.missing_bin.unwrap_or(0);
                parent.threshold_bin = best.threshold_bin;
                parent.feature = best.feature;
                parent.cat_bitset_offset = cat_offset;
                parent.cat_bitset_words = stored_cat_words;
                parent.left_child = left_id as u32;
                parent.right_child = right_id as u32;
                parent.gain = best.score;
            }

            ws.build_nodes.push(HistBuildNode {
                is_leaf: true,
                sum_grad: 0.0,
                sum_hess: lw,
                sample_count: left_range.len as u32,
                range_start: left_range.start,
                range_len: left_range.len,
                ..HistBuildNode::default()
            });
            ws.build_nodes.push(HistBuildNode {
                is_leaf: true,
                sum_grad: 0.0,
                sum_hess: rw,
                sample_count: right_range.len as u32,
                range_start: right_range.start,
                range_len: right_range.len,
                ..HistBuildNode::default()
            });

            let can_left = can_split_node(left_range.len, child_depth, lw);
            let can_right = can_split_node(right_range.len, child_depth, rw);

            if ctx.use_subtraction {
                let parent_slot = frame.hist_slot.expect("use_subtraction has slot");
                if !can_left && !can_right {
                    ws.free_slots.push(parent_slot);
                } else if can_left && !can_right {
                    gather_and_sum_invariant_channels(ctx, ws, left_range)?;
                    build_mc_full_slot_hist(ctx, ws, left_range, parent_slot)?;
                    ws.dfs_stack.push(HistDfsFrame {
                        node_id: left_id,
                        range: left_range,
                        hist_slot: Some(parent_slot),
                        depth: child_depth,
                    });
                } else if !can_left && can_right {
                    gather_and_sum_invariant_channels(ctx, ws, right_range)?;
                    build_mc_full_slot_hist(ctx, ws, right_range, parent_slot)?;
                    ws.dfs_stack.push(HistDfsFrame {
                        node_id: right_id,
                        range: right_range,
                        hist_slot: Some(parent_slot),
                        depth: child_depth,
                    });
                } else {
                    // Both children splittable: smaller-child build + per-channel 2^20 guarded
                    // sibling subtraction!
                    let (small_id, small_range, large_id, large_range) =
                        if left_range.len <= right_range.len {
                            (left_id, left_range, right_id, right_range)
                        } else {
                            (right_id, right_range, left_id, left_range)
                        };
                    let Some(small_slot) = ws.free_slots.pop() else {
                        return Err(MultiChannelCustomFitError::Arbor(ArborError::InvalidData {
                            context: "build_mc_tree_into_ws",
                            reason: "multi-channel histogram slot pool exhausted during DFS"
                                .to_string(),
                        }));
                    };
                    gather_and_sum_invariant_channels(ctx, ws, small_range)?;
                    build_mc_full_slot_hist(ctx, ws, small_range, small_slot)?;
                    let status = {
                        let hist_pool = ws.hist_pool.as_mut().ok_or_else(|| {
                            MultiChannelCustomFitError::Arbor(ArborError::InvalidData {
                                context: "build_mc_tree_into_ws",
                                reason: "missing MultiChannelHistPool".to_string(),
                            })
                        })?;
                        hist_pool.subtract_in_place(parent_slot, small_slot)?
                    };
                    if status == SubtractionStatus::NeedsRecompute {
                        gather_and_sum_invariant_channels(ctx, ws, large_range)?;
                        build_mc_full_slot_hist(ctx, ws, large_range, parent_slot)?;
                    }
                    ws.dfs_stack.push(HistDfsFrame {
                        node_id: large_id,
                        range: large_range,
                        hist_slot: Some(parent_slot),
                        depth: child_depth,
                    });
                    ws.dfs_stack.push(HistDfsFrame {
                        node_id: small_id,
                        range: small_range,
                        hist_slot: Some(small_slot),
                        depth: child_depth,
                    });
                }
            } else if left_range.len <= right_range.len {
                if can_right {
                    ws.dfs_stack.push(HistDfsFrame {
                        node_id: right_id,
                        range: right_range,
                        hist_slot: None,
                        depth: child_depth,
                    });
                }
                if can_left {
                    ws.dfs_stack.push(HistDfsFrame {
                        node_id: left_id,
                        range: left_range,
                        hist_slot: None,
                        depth: child_depth,
                    });
                }
            } else {
                if can_left {
                    ws.dfs_stack.push(HistDfsFrame {
                        node_id: left_id,
                        range: left_range,
                        hist_slot: None,
                        depth: child_depth,
                    });
                }
                if can_right {
                    ws.dfs_stack.push(HistDfsFrame {
                        node_id: right_id,
                        range: right_range,
                        hist_slot: None,
                        depth: child_depth,
                    });
                }
            }
        }
    }

    // 4. Phase 2: Honest I_2 routing & reverse post-order empty-leaf pruning.
    let honest_zero_weight_root = if is_honest {
        phase2_mc_honest_prune(ctx, ws)?
    } else {
        false
    };

    // 5. Phase 3: Compile DFS `build_nodes` into BFS `TreeNode`s, `TreeNodeStat`s, `QuantNode`s,
    //    and invoke `LeafValueEstimator::estimate_leaf` for every surviving leaf.
    compile_mc_to_bfs::<Ctx, R::Error, L::Error, E>(
        ctx,
        ws,
        tree_idx,
        is_honest,
        honest_zero_weight_root,
        estimator,
        user_ctx,
    )?;
    Ok(())
}

#[inline]
fn compute_node_weight(ctx: &PreparedMcContext<'_>, rows: &[u32]) -> f64 {
    match ctx.weights_f64.as_deref() {
        Some(w_slice) => {
            let mut sw = 0.0_f64;
            for &r in rows {
                sw += w_slice[r as usize];
            }
            sw
        }
        None => rows.len() as f64,
    }
}

fn populate_mc_invariant_cache<Ctx: Sync, RE, L: MultiChannelNodeRelabeler<Ctx>, EE>(
    ctx: &PreparedMcContext<'_>,
    ws: &mut McWorkerWorkspace<impl Send, L::Scratch, impl Send>,
    tree_idx: usize,
    root_range: NodeRange,
    root_w: f64,
    relabeler: &L,
    user_ctx: &Ctx,
) -> core::result::Result<bool, MultiChannelCustomFitError<RE, L::Error, EE>> {
    let len = root_range.len;
    let c = ctx.num_channels;
    let active_slice = &ws.indices.active()[root_range.as_range()];
    match ctx.weights_f64.as_deref() {
        Some(w_slice) => {
            for (i, &r) in active_slice.iter().enumerate() {
                ws.node_weights[i] = w_slice[r as usize];
            }
        }
        None => {
            ws.node_weights[..len].fill(1.0);
        }
    }
    let relabel_ctx = NodeSplitContext {
        tree_idx,
        depth: 0,
        structure_rows: active_slice,
        structure_weights: &ws.node_weights[..len],
        total_weight: root_w,
        root_weight: root_w,
        min_samples_leaf: ctx.builder.min_samples_leaf,
    };
    let ok = relabeler
        .relabel_node(
            &relabel_ctx,
            user_ctx,
            &mut ws.relabel_out[..len * c],
            &mut ws.relabel_scratch,
        )
        .map_err(MultiChannelCustomFitError::Relabeler)?;
    if !ok {
        return Ok(false);
    }

    // Validate finiteness of all emitted channel values upfront.
    for (idx, &v) in ws.relabel_out[..len * c].iter().enumerate() {
        if !v.is_finite() {
            return Err(MultiChannelCustomFitError::Arbor(
                ArborError::InvalidFloat {
                    context: "MultiChannelNodeRelabeler::relabel_node",
                    index: idx,
                    value: v,
                },
            ));
        }
    }

    // Populate compact cache indexed by unique row slot (active_slice is sorted non-decreasing).
    let mut unique_cnt = 0usize;
    match ctx.builder.channel_precision {
        GradHessPrecision::F32 => {
            for i in 0..len {
                let r_u32 = active_slice[i];
                if i == 0 || r_u32 != active_slice[i - 1] {
                    let slot = unique_cnt;
                    unique_cnt += 1;
                    ws.row_to_cache_slot[r_u32 as usize] = slot as u32;
                    let src = &ws.relabel_out[i * c..(i + 1) * c];
                    let dst = &mut ws.inv_cache_f32[slot * c..(slot + 1) * c];
                    for ch in 0..c {
                        dst[ch] = src[ch] as f32;
                    }
                }
            }
        }
        GradHessPrecision::F64 => {
            for i in 0..len {
                let r_u32 = active_slice[i];
                if i == 0 || r_u32 != active_slice[i - 1] {
                    let slot = unique_cnt;
                    unique_cnt += 1;
                    ws.row_to_cache_slot[r_u32 as usize] = slot as u32;
                    let src = &ws.relabel_out[i * c..(i + 1) * c];
                    let dst = &mut ws.inv_cache_f64[slot * c..(slot + 1) * c];
                    dst.copy_from_slice(src);
                }
            }
        }
    }
    Ok(true)
}

fn sum_mc_invariant_cache<RS, LS, ES>(
    ctx: &PreparedMcContext<'_>,
    ws: &mut McWorkerWorkspace<RS, LS, ES>,
    range: NodeRange,
) {
    let c = ctx.num_channels;
    let active = &ws.indices.active()[range.as_range()];
    ws.node_sums[..c].fill(0.0);
    match ctx.builder.channel_precision {
        GradHessPrecision::F32 => {
            for &r_u32 in active {
                let slot = ws.row_to_cache_slot[r_u32 as usize] as usize;
                let src = &ws.inv_cache_f32[slot * c..(slot + 1) * c];
                for ch in 0..c {
                    ws.node_sums[ch] += f64::from(src[ch]);
                }
            }
        }
        GradHessPrecision::F64 => {
            for &r_u32 in active {
                let slot = ws.row_to_cache_slot[r_u32 as usize] as usize;
                let src = &ws.inv_cache_f64[slot * c..(slot + 1) * c];
                for ch in 0..c {
                    ws.node_sums[ch] += src[ch];
                }
            }
        }
    }
}

fn gather_and_sum_invariant_channels<RS, LS, ES>(
    ctx: &PreparedMcContext<'_>,
    ws: &mut McWorkerWorkspace<RS, LS, ES>,
    range: NodeRange,
) -> Result<()> {
    let c = ctx.num_channels;
    let len = range.len;
    let active = &ws.indices.active()[range.as_range()];
    match ctx.builder.channel_precision {
        GradHessPrecision::F32 => {
            let dst = ws.ordered_channels_f32.as_mut_slice();
            for (pos, &r_u32) in active.iter().enumerate() {
                let slot = ws.row_to_cache_slot[r_u32 as usize] as usize;
                let src = &ws.inv_cache_f32[slot * c..(slot + 1) * c];
                dst[pos * c..(pos + 1) * c].copy_from_slice(src);
            }
            sum_channel_values_contiguous(
                &ws.ordered_channels_f32.as_slice()[..len * c],
                len,
                c,
                len.max(1),
                &mut ws.node_sums[..c],
                KernelBackend::Auto,
            )
        }
        GradHessPrecision::F64 => {
            let dst = ws.ordered_channels_f64.as_mut_slice();
            for (pos, &r_u32) in active.iter().enumerate() {
                let slot = ws.row_to_cache_slot[r_u32 as usize] as usize;
                let src = &ws.inv_cache_f64[slot * c..(slot + 1) * c];
                dst[pos * c..(pos + 1) * c].copy_from_slice(src);
            }
            sum_channel_values_contiguous(
                &ws.ordered_channels_f64.as_slice()[..len * c],
                len,
                c,
                len.max(1),
                &mut ws.node_sums[..c],
                KernelBackend::Auto,
            )
        }
    }
}

fn pack_and_sum_relabeled_channels<RS, LS, ES>(
    ctx: &PreparedMcContext<'_>,
    ws: &mut McWorkerWorkspace<RS, LS, ES>,
    len: usize,
) -> Result<()> {
    let c = ctx.num_channels;
    let total = len * c;
    for (idx, &v) in ws.relabel_out[..total].iter().enumerate() {
        if !v.is_finite() {
            return Err(ArborError::InvalidFloat {
                context: "MultiChannelNodeRelabeler::relabel_node",
                index: idx,
                value: v,
            });
        }
    }
    match ctx.builder.channel_precision {
        GradHessPrecision::F32 => {
            let dst = &mut ws.ordered_channels_f32.as_mut_slice()[..total];
            for (d, &v) in dst.iter_mut().zip(ws.relabel_out[..total].iter()) {
                *d = v as f32;
            }
            sum_channel_values_contiguous(
                &ws.ordered_channels_f32.as_slice()[..total],
                len,
                c,
                len.max(1),
                &mut ws.node_sums[..c],
                KernelBackend::Auto,
            )
        }
        GradHessPrecision::F64 => {
            let dst = &mut ws.ordered_channels_f64.as_mut_slice()[..total];
            dst.copy_from_slice(&ws.relabel_out[..total]);
            sum_channel_values_contiguous(
                &ws.ordered_channels_f64.as_slice()[..total],
                len,
                c,
                len.max(1),
                &mut ws.node_sums[..c],
                KernelBackend::Auto,
            )
        }
    }
}

fn build_mc_full_slot_hist<RS, LS, ES>(
    ctx: &PreparedMcContext<'_>,
    ws: &mut McWorkerWorkspace<RS, LS, ES>,
    range: NodeRange,
    slot: usize,
) -> Result<()> {
    let c = ctx.num_channels;
    let active = &ws.indices.active()[range.as_range()];
    let total_in = range.len * c;
    let node_sums = &ws.node_sums[..c];
    let hist_pool = ws
        .hist_pool
        .as_mut()
        .ok_or_else(|| ArborError::InvalidData {
            context: "build_mc_full_slot_hist",
            reason: "missing MultiChannelHistPool".to_string(),
        })?;
    let (slot_sums, slot_counts) = hist_pool.slot_mut(slot);

    for &group in ctx.dataset.execution_groups() {
        match group {
            ExecutionGroup::Single { feature } => {
                let f = feature as usize;
                let meta = &ctx.dataset.column_metas()[f];
                if meta.is_trivial {
                    continue;
                }
                let fm = ctx.layout.feature_meta(f)?;
                let off = fm.slot_offset;
                let nb = usize::from(fm.num_bins);
                let out_s = &mut slot_sums[off * c..(off + nb) * c];
                let out_c = &mut slot_counts[off..off + nb];
                match ctx.builder.channel_precision {
                    GradHessPrecision::F32 => build_channel_column_histogram_indexed(
                        &ctx.dataset.columns()[f],
                        meta,
                        active,
                        true,
                        &ws.ordered_channels_f32.as_slice()[..total_in],
                        c,
                        node_sums,
                        true,
                        out_s,
                        out_c,
                        KernelBackend::Auto,
                    )?,
                    GradHessPrecision::F64 => build_channel_column_histogram_indexed(
                        &ctx.dataset.columns()[f],
                        meta,
                        active,
                        true,
                        &ws.ordered_channels_f64.as_slice()[..total_in],
                        c,
                        node_sums,
                        true,
                        out_s,
                        out_c,
                        KernelBackend::Auto,
                    )?,
                }
            }
            ExecutionGroup::Bundle { bundle_id } => {
                let b_id = bundle_id as usize;
                let bm = &ctx.bundle_metas[b_id];
                let start = bm.group_slot_start;
                let end = start + bm.group_slot_len;
                let g_sums = &mut slot_sums[start * c..end * c];
                let g_cnts = &mut slot_counts[start..end];
                match ctx.builder.channel_precision {
                    GradHessPrecision::F32 => build_channel_bundle_histograms_indexed(
                        &ctx.dataset.bundles()[b_id],
                        active,
                        true,
                        &ws.ordered_channels_f32.as_slice()[..total_in],
                        c,
                        node_sums,
                        bm.eb_to_rel_slot_bin.as_slice(),
                        None,
                        g_sums,
                        g_cnts,
                        KernelBackend::Auto,
                    )?,
                    GradHessPrecision::F64 => build_channel_bundle_histograms_indexed(
                        &ctx.dataset.bundles()[b_id],
                        active,
                        true,
                        &ws.ordered_channels_f64.as_slice()[..total_in],
                        c,
                        node_sums,
                        bm.eb_to_rel_slot_bin.as_slice(),
                        None,
                        g_sums,
                        g_cnts,
                        KernelBackend::Auto,
                    )?,
                }
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn score_mc_full_slot_features<
    Ctx: Sync,
    R: MultiChannelHistogramSplitRule<Ctx>,
    LS,
    LE,
    ES,
    EE,
>(
    ctx: &PreparedMcContext<'_>,
    ws: &mut McWorkerWorkspace<R::Scratch, LS, ES>,
    slot: usize,
    tree_idx: usize,
    depth: u32,
    range: NodeRange,
    node_weight: f64,
    root_weight: f64,
    inv_root_weight: f64,
    rule: &R,
    user_ctx: &Ctx,
) -> core::result::Result<Option<HistCustomCandidate>, MultiChannelCustomFitError<R::Error, LE, EE>>
{
    let c = ctx.num_channels;
    let mut best: Option<HistCustomCandidate> = None;
    let hist_pool = ws.hist_pool.as_ref().ok_or_else(|| {
        MultiChannelCustomFitError::Arbor(ArborError::InvalidData {
            context: "score_mc_full_slot_features",
            reason: "missing MultiChannelHistPool".to_string(),
        })
    })?;
    let (slot_sums, slot_counts) = hist_pool.slot_ref(slot);
    let node_ctx = MultiChannelHistogramNodeContext {
        tree_idx,
        depth,
        structure_rows: &ws.indices.active()[range.as_range()],
        sample_count: range.len as u32,
        num_channels: c,
        node_sums: &ws.node_sums[..c],
        node_weight,
        root_weight,
        inv_root_weight,
        min_samples_leaf: ctx.builder.min_samples_leaf,
        min_split_score: ctx.builder.min_split_score,
    };

    for &feat_u32 in &ctx.non_trivial_features {
        let feat_idx = feat_u32 as usize;
        let meta = &ctx.dataset.column_metas()[feat_idx];
        let fm = ctx.layout.feature_meta(feat_idx)?;
        let off = fm.slot_offset;
        let nb = usize::from(fm.num_bins);
        let sums = &slot_sums[off * c..(off + nb) * c];
        let counts = &slot_counts[off..off + nb];
        if !is_feature_non_constant(counts, nb) {
            continue;
        }
        if matches!(meta.kind, FeatureKind::Categorical { .. }) {
            let cat_words_clear = usize::from(meta.num_non_missing_bins()).div_ceil(64).max(1);
            ws.cand_cat_bs[..cat_words_clear].fill(0);
        }
        let feat_view = MultiChannelFeatureHistogramView {
            feature: feat_u32,
            meta,
            num_channels: c,
            sums,
            counts,
        };
        let choice_opt = rule
            .score_histogram(
                &node_ctx,
                &feat_view,
                user_ctx,
                &mut ws.cand_cat_bs,
                &mut ws.rule_scratch,
            )
            .map_err(MultiChannelCustomFitError::Rule)?;
        if let Some(choice) = choice_opt
            && let Some(cand) = validate_and_build_candidate(
                feat_u32,
                meta,
                counts,
                &ws.cand_cat_bs,
                choice,
                ctx.builder.min_samples_leaf,
                ctx.builder.min_split_score,
            )?
        {
            let cw = usize::from(cand.cat_words);
            let replace = match best {
                None => true,
                Some(b) => {
                    let bw = usize::from(b.cat_words);
                    is_better_hist_candidate(
                        &cand,
                        &ws.cand_cat_bs[..cw],
                        &b,
                        &ws.best_cat_bs[..bw],
                    )
                }
            };
            if replace {
                if cand.is_categorical {
                    ws.best_cat_bs[..cw].copy_from_slice(&ws.cand_cat_bs[..cw]);
                }
                best = Some(cand);
            }
        }
    }
    Ok(best)
}

#[allow(clippy::too_many_arguments)]
fn score_mc_single_slot_features<
    Ctx: Sync,
    R: MultiChannelHistogramSplitRule<Ctx>,
    L: MultiChannelNodeRelabeler<Ctx>,
    E: LeafValueEstimator<Ctx>,
>(
    ctx: &PreparedMcContext<'_>,
    ws: &mut McWorkerWorkspace<R::Scratch, L::Scratch, E::Scratch>,
    tree_idx: usize,
    depth: u32,
    range: NodeRange,
    node_weight: f64,
    root_weight: f64,
    inv_root_weight: f64,
    rule: &R,
    user_ctx: &Ctx,
    tree_rng: &mut Xoshiro256PlusPlus,
) -> MultiChannelFitResult<Option<HistCustomCandidate>, R::Error, L::Error, E::Error> {
    let c = ctx.num_channels;
    let total_in = range.len * c;
    let n_nt = ctx.non_trivial_features.len();
    let scan_all = ctx.mtry >= n_nt;
    if !scan_all {
        ws.feat_perm[..n_nt].copy_from_slice(&ctx.non_trivial_features);
    }

    let mut evaluated = 0usize;
    let mut remaining = n_nt;
    let mut idx_seq = 0usize;
    let mut best: Option<HistCustomCandidate> = None;

    let node_ctx = MultiChannelHistogramNodeContext {
        tree_idx,
        depth,
        structure_rows: &ws.indices.active()[range.as_range()],
        sample_count: range.len as u32,
        num_channels: c,
        node_sums: &ws.node_sums[..c],
        node_weight,
        root_weight,
        inv_root_weight,
        min_samples_leaf: ctx.builder.min_samples_leaf,
        min_split_score: ctx.builder.min_split_score,
    };

    while (scan_all && idx_seq < n_nt) || (!scan_all && evaluated < ctx.mtry && remaining > 0) {
        let feat_u32 = if scan_all {
            let f = ctx.non_trivial_features[idx_seq];
            idx_seq += 1;
            f
        } else {
            let pick = tree_rng.next_usize_below(remaining);
            ws.feat_perm.swap(pick, remaining - 1);
            remaining -= 1;
            ws.feat_perm[remaining]
        };
        let feat_idx = feat_u32 as usize;
        let meta = &ctx.dataset.column_metas()[feat_idx];
        let nb = usize::from(meta.num_bins);
        let active = node_ctx.structure_rows;

        if let Some((bundle_id, sub_idx)) = ctx.dataset.feature_bundle_location(feat_idx) {
            let bundle = &ctx.dataset.bundles()[bundle_id as usize];
            match ctx.builder.channel_precision {
                GradHessPrecision::F32 => build_channel_bundle_subfeature_histogram_indexed(
                    bundle,
                    sub_idx as usize,
                    active,
                    true,
                    &ws.ordered_channels_f32.as_slice()[..total_in],
                    c,
                    node_ctx.node_sums,
                    &mut ws.single_sums.as_mut_slice()[..nb * c],
                    &mut ws.single_counts[..nb],
                    KernelBackend::Auto,
                )?,
                GradHessPrecision::F64 => build_channel_bundle_subfeature_histogram_indexed(
                    bundle,
                    sub_idx as usize,
                    active,
                    true,
                    &ws.ordered_channels_f64.as_slice()[..total_in],
                    c,
                    node_ctx.node_sums,
                    &mut ws.single_sums.as_mut_slice()[..nb * c],
                    &mut ws.single_counts[..nb],
                    KernelBackend::Auto,
                )?,
            }
        } else {
            let col = &ctx.dataset.columns()[feat_idx];
            match ctx.builder.channel_precision {
                GradHessPrecision::F32 => build_channel_column_histogram_indexed(
                    col,
                    meta,
                    active,
                    true,
                    &ws.ordered_channels_f32.as_slice()[..total_in],
                    c,
                    node_ctx.node_sums,
                    true,
                    &mut ws.single_sums.as_mut_slice()[..nb * c],
                    &mut ws.single_counts[..nb],
                    KernelBackend::Auto,
                )?,
                GradHessPrecision::F64 => build_channel_column_histogram_indexed(
                    col,
                    meta,
                    active,
                    true,
                    &ws.ordered_channels_f64.as_slice()[..total_in],
                    c,
                    node_ctx.node_sums,
                    true,
                    &mut ws.single_sums.as_mut_slice()[..nb * c],
                    &mut ws.single_counts[..nb],
                    KernelBackend::Auto,
                )?,
            }
        }

        if !is_feature_non_constant(&ws.single_counts, nb) {
            continue;
        }
        evaluated += 1;

        if matches!(meta.kind, FeatureKind::Categorical { .. }) {
            let cat_words_clear = usize::from(meta.num_non_missing_bins()).div_ceil(64).max(1);
            ws.cand_cat_bs[..cat_words_clear].fill(0);
        }
        let feat_view = MultiChannelFeatureHistogramView {
            feature: feat_u32,
            meta,
            num_channels: c,
            sums: &ws.single_sums.as_slice()[..nb * c],
            counts: &ws.single_counts[..nb],
        };
        let choice_opt = rule
            .score_histogram(
                &node_ctx,
                &feat_view,
                user_ctx,
                &mut ws.cand_cat_bs,
                &mut ws.rule_scratch,
            )
            .map_err(MultiChannelCustomFitError::Rule)?;
        if let Some(choice) = choice_opt
            && let Some(cand) = validate_and_build_candidate(
                feat_u32,
                meta,
                &ws.single_counts[..nb],
                &ws.cand_cat_bs,
                choice,
                ctx.builder.min_samples_leaf,
                ctx.builder.min_split_score,
            )?
        {
            let cw = usize::from(cand.cat_words);
            let replace = match best {
                None => true,
                Some(b) => {
                    let bw = usize::from(b.cat_words);
                    is_better_hist_candidate(
                        &cand,
                        &ws.cand_cat_bs[..cw],
                        &b,
                        &ws.best_cat_bs[..bw],
                    )
                }
            };
            if replace {
                if cand.is_categorical {
                    ws.best_cat_bs[..cw].copy_from_slice(&ws.cand_cat_bs[..cw]);
                }
                best = Some(cand);
            }
        }
    }
    Ok(best)
}

fn phase2_mc_honest_prune<RS, LS, ES>(
    ctx: &PreparedMcContext<'_>,
    ws: &mut McWorkerWorkspace<RS, LS, ES>,
) -> Result<bool> {
    let n_est = ws.actual_est_len;
    let nb_nodes = ws.build_nodes.len();
    let w_i2_root = compute_node_weight(ctx, &ws.est_indices[..n_est]);
    if w_i2_root <= 0.0 {
        ws.build_nodes[0] = HistBuildNode {
            is_leaf: true,
            sample_count: n_est as u32,
            sum_hess: 0.0,
            sum_grad: 0.0,
            gain: 0.0,
            ..HistBuildNode::default()
        };
        return Ok(true);
    }

    ws.est_count[..nb_nodes].fill(0);
    ws.est_sum_hess[..nb_nodes].fill(0.0);

    for j in 0..n_est {
        let r = ws.est_indices[j] as usize;
        let w = ctx.weights_f64.as_deref().map_or(1.0_f64, |ws| ws[r]);
        if w <= 0.0 {
            continue;
        }
        let u = route_row_down_hist_custom_nodes(
            ctx.dataset,
            &ws.build_nodes,
            &ws.build_quant_cat_bitsets,
            r,
        )?;
        ws.est_count[u] += 1;
        ws.est_sum_hess[u] += w;
    }

    for u in (0..nb_nodes).rev() {
        let bn = ws.build_nodes[u];
        if bn.is_leaf {
            ws.build_nodes[u].sample_count = ws.est_count[u];
            ws.build_nodes[u].sum_hess = ws.est_sum_hess[u];
            continue;
        }
        let lc = bn.left_child as usize;
        let rc = bn.right_child as usize;
        let empty_l = ws.est_count[lc] == 0 || ws.est_sum_hess[lc] <= 0.0;
        let empty_r = ws.est_count[rc] == 0 || ws.est_sum_hess[rc] <= 0.0;
        if empty_l && empty_r {
            ws.est_count[u] = 0;
            ws.est_sum_hess[u] = 0.0;
            ws.build_nodes[u].is_leaf = true;
            ws.build_nodes[u].gain = 0.0;
            ws.build_nodes[u].sample_count = 0;
            ws.build_nodes[u].sum_hess = 0.0;
        } else if empty_l ^ empty_r {
            let surv = if empty_l { rc } else { lc };
            ws.build_nodes[u] = ws.build_nodes[surv];
            ws.est_count[u] = ws.est_count[surv];
            ws.est_sum_hess[u] = ws.est_sum_hess[surv];
        } else {
            let cnt = ws.est_count[lc] + ws.est_count[rc];
            let sh = ws.est_sum_hess[lc] + ws.est_sum_hess[rc];
            ws.est_count[u] = cnt;
            ws.est_sum_hess[u] = sh;
            ws.build_nodes[u].sample_count = cnt;
            ws.build_nodes[u].sum_hess = sh;
        }
    }
    Ok(false)
}

#[allow(clippy::too_many_arguments)]
fn compile_mc_to_bfs<Ctx: Sync, RE, LE, E: LeafValueEstimator<Ctx>>(
    ctx: &PreparedMcContext<'_>,
    ws: &mut McWorkerWorkspace<impl Send, impl Send, E::Scratch>,
    tree_idx: usize,
    is_honest: bool,
    honest_zero_weight_root: bool,
    estimator: &E,
    user_ctx: &Ctx,
) -> core::result::Result<(), MultiChannelCustomFitError<RE, LE, E::Error>> {
    let n_trees_f = f64::from(ctx.builder.n_trees);
    let dim = ctx.leaf_vector_dim;

    // Pass 3.1: BFS layout of pruned `build_nodes` into `compiled_nodes`, `compiled_stats`, and
    // `compiled_quant_nodes`.
    ws.bfs_queue.clear();
    ws.bfs_queue.push(HistBfsEntry {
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
            let lid = leaf_id_counter;
            leaf_id_counter += 1;
            ws.leaf_bfs_node_idx.push(bfs_idx);
            ws.leaf_depths.push(entry.depth);
            ws.leaf_build_ids.push(entry.build_id);
            if is_honest {
                ws.build_to_bfs_leaf[entry.build_id] = lid;
            } else if ctx.builder.leaf_membership {
                ws.compiled_leaf_ranges.push((bn.range_start, bn.range_len));
            }
            ws.compiled_nodes.push(TreeNode::leaf(0.0, lid, depth_u8));
            ws.compiled_stats.push(TreeNodeStat {
                sum_hess: bn.sum_hess,
                base_value: 0.0,
                split_gain: 0.0,
                sample_count: bn.sample_count,
                parent: entry.parent_bfs,
            });
            ws.compiled_quant_nodes.push(QuantNode {
                is_leaf: true,
                is_categorical: false,
                default_left: false,
                has_missing_bin: false,
                missing_bin: 0,
                threshold_or_cat_words: 0,
                feature: 0,
                cat_bitset_offset: 0,
                left_child: 0,
                right_child_or_leaf_id: lid,
                unscaled_value: 0.0,
            });
        } else {
            let lc_bfs = ws.bfs_queue.len() as u32;
            ws.bfs_queue.push(HistBfsEntry {
                build_id: bn.left_child as usize,
                parent_bfs: bfs_idx,
                depth: entry.depth + 1,
            });
            let rc_bfs = ws.bfs_queue.len() as u32;
            ws.bfs_queue.push(HistBfsEntry {
                build_id: bn.right_child as usize,
                parent_bfs: bfs_idx,
                depth: entry.depth + 1,
            });
            ws.compiled_tree_mdi[bn.feature as usize] += bn.gain;
            let mapper = &ctx.mappers[bn.feature as usize];
            if bn.is_categorical {
                let BinMapperKind::Categorical(cat_mapper) = mapper.kind() else {
                    return Err(MultiChannelCustomFitError::Arbor(ArborError::InvalidData {
                        context: "compile_mc_to_bfs",
                        reason: format!("expected categorical mapper at feature {}", bn.feature),
                    }));
                };
                let start = bn.cat_bitset_offset as usize;
                let words = usize::from(bn.cat_bitset_words);
                let (raw_offset, raw_words) = encode_raw_categorical_bitset(
                    cat_mapper.bin_to_category(),
                    &ws.build_quant_cat_bitsets[start..start + words],
                    bn.default_left,
                    &mut ws.compiled_raw_cat_bitsets,
                )?;
                let q_cat_off = ws.compiled_quant_cat_bitsets.len() as u32;
                ws.compiled_quant_cat_bitsets
                    .extend_from_slice(&ws.build_quant_cat_bitsets[start..start + words]);
                ws.compiled_nodes.push(TreeNode::categorical_split(
                    bn.feature,
                    raw_offset,
                    raw_words,
                    lc_bfs,
                    rc_bfs,
                    bn.default_left,
                    depth_u8,
                ));
                ws.compiled_quant_nodes.push(QuantNode {
                    is_leaf: false,
                    is_categorical: true,
                    default_left: bn.default_left,
                    has_missing_bin: bn.has_missing_bin,
                    missing_bin: bn.missing_bin,
                    threshold_or_cat_words: bn.cat_bitset_words,
                    feature: bn.feature,
                    cat_bitset_offset: q_cat_off,
                    left_child: lc_bfs,
                    right_child_or_leaf_id: rc_bfs,
                    unscaled_value: 0.0,
                });
            } else {
                let Some(ubs) = mapper.numerical_upper_bounds() else {
                    return Err(MultiChannelCustomFitError::Arbor(ArborError::InvalidData {
                        context: "compile_mc_to_bfs",
                        reason: format!("expected numerical mapper at feature {}", bn.feature),
                    }));
                };
                let threshold = ubs[usize::from(bn.threshold_bin)];
                ws.compiled_nodes.push(TreeNode::numerical_split(
                    bn.feature,
                    threshold,
                    lc_bfs,
                    rc_bfs,
                    bn.default_left,
                    depth_u8,
                ));
                ws.compiled_quant_nodes.push(QuantNode {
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
            ws.compiled_stats.push(TreeNodeStat {
                sum_hess: bn.sum_hess,
                base_value: 0.0,
                split_gain: bn.gain,
                sample_count: bn.sample_count,
                parent: entry.parent_bfs,
            });
        }
    }

    let num_leaves = leaf_id_counter as usize;
    if dim >= 2 {
        ws.compiled_scaled_leaf_values.resize(num_leaves * dim, 0.0);
    }
    if ctx.builder.oob_predictions {
        ws.compiled_unscaled_leaf_values
            .resize(num_leaves * dim, 0.0);
    }

    // Pass 3.2: Group terminal leaf draws (`O(n_est)` zero-alloc counting sort for honest $I_2$,
    // direct contiguous range for non-honest $I_1$) and invoke `LeafValueEstimator::estimate_leaf`.
    if is_honest {
        let n_est = ws.actual_est_len;
        if honest_zero_weight_root {
            ws.est_leaf_ids[..n_est].fill(0);
            ws.est_grouped_rows[..n_est].copy_from_slice(&ws.est_indices[..n_est]);
            ws.est_grouped_weights[..n_est].fill(0.0);
            let leaf_ctx = LeafEstimationContext {
                tree_idx,
                leaf_id: 0,
                depth: 0,
                is_honest: true,
                rows: &ws.est_grouped_rows[..n_est],
                weights: &ws.est_grouped_weights[..n_est],
                total_weight: 0.0,
            };
            estimator
                .estimate_leaf(
                    &leaf_ctx,
                    user_ctx,
                    &mut ws.leaf_val_buf[..dim],
                    &mut ws.estimator_scratch,
                )
                .map_err(MultiChannelCustomFitError::Estimator)?;
            store_estimated_leaf_values::<RE, LE, E::Error>(ctx, ws, 0, n_trees_f, dim)?;
        } else {
            ws.leaf_est_offsets[..=num_leaves].fill(0);
            for j in 0..n_est {
                let r = ws.est_indices[j] as usize;
                let u = route_row_down_hist_custom_nodes(
                    ctx.dataset,
                    &ws.build_nodes,
                    &ws.build_quant_cat_bitsets,
                    r,
                )?;
                let lid = ws.build_to_bfs_leaf[u];
                ws.est_leaf_ids[j] = lid;
                let w = ctx.weights_f64.as_deref().map_or(1.0_f64, |ws| ws[r]);
                if w > 0.0 {
                    ws.leaf_est_offsets[lid as usize + 1] += 1;
                }
            }
            for lid in 0..num_leaves {
                ws.leaf_est_offsets[lid + 1] += ws.leaf_est_offsets[lid];
            }
            ws.leaf_est_cursors[..num_leaves].copy_from_slice(&ws.leaf_est_offsets[..num_leaves]);
            for j in 0..n_est {
                let r_u32 = ws.est_indices[j];
                let w = ctx
                    .weights_f64
                    .as_deref()
                    .map_or(1.0_f64, |ws| ws[r_u32 as usize]);
                if w <= 0.0 {
                    continue;
                }
                let lid = ws.est_leaf_ids[j] as usize;
                let pos = ws.leaf_est_cursors[lid];
                ws.leaf_est_cursors[lid] = pos + 1;
                ws.est_grouped_rows[pos] = r_u32;
                ws.est_grouped_weights[pos] = w;
            }

            for lid in 0..num_leaves {
                let start = ws.leaf_est_offsets[lid];
                let end = ws.leaf_est_offsets[lid + 1];
                let bfs_idx = ws.leaf_bfs_node_idx[lid] as usize;
                let leaf_ctx = LeafEstimationContext {
                    tree_idx,
                    leaf_id: lid as u32,
                    depth: ws.leaf_depths[lid],
                    is_honest: true,
                    rows: &ws.est_grouped_rows[start..end],
                    weights: &ws.est_grouped_weights[start..end],
                    total_weight: ws.compiled_stats[bfs_idx].sum_hess,
                };
                estimator
                    .estimate_leaf(
                        &leaf_ctx,
                        user_ctx,
                        &mut ws.leaf_val_buf[..dim],
                        &mut ws.estimator_scratch,
                    )
                    .map_err(MultiChannelCustomFitError::Estimator)?;
                store_estimated_leaf_values::<RE, LE, E::Error>(ctx, ws, lid, n_trees_f, dim)?;
            }
        }
    } else {
        for lid in 0..num_leaves {
            let bn = ws.build_nodes[ws.leaf_build_ids[lid]];
            let active = &ws.indices.active()[bn.range_start..bn.range_start + bn.range_len];
            let (count_used, total_w) = if bn.sum_hess <= 0.0 {
                let len = active.len();
                ws.est_grouped_rows[..len].copy_from_slice(active);
                ws.est_grouped_weights[..len].fill(0.0);
                (len, 0.0)
            } else {
                match ctx.weights_f64.as_deref() {
                    Some(w_slice) => {
                        let mut pos = 0usize;
                        for &r_u32 in active {
                            let w = w_slice[r_u32 as usize];
                            if w > 0.0 {
                                ws.est_grouped_rows[pos] = r_u32;
                                ws.est_grouped_weights[pos] = w;
                                pos += 1;
                            }
                        }
                        (pos, bn.sum_hess)
                    }
                    None => {
                        let len = active.len();
                        ws.est_grouped_rows[..len].copy_from_slice(active);
                        ws.est_grouped_weights[..len].fill(1.0);
                        (len, bn.sum_hess)
                    }
                }
            };
            let leaf_ctx = LeafEstimationContext {
                tree_idx,
                leaf_id: lid as u32,
                depth: ws.leaf_depths[lid],
                is_honest: false,
                rows: &ws.est_grouped_rows[..count_used],
                weights: &ws.est_grouped_weights[..count_used],
                total_weight: total_w,
            };
            estimator
                .estimate_leaf(
                    &leaf_ctx,
                    user_ctx,
                    &mut ws.leaf_val_buf[..dim],
                    &mut ws.estimator_scratch,
                )
                .map_err(MultiChannelCustomFitError::Estimator)?;
            store_estimated_leaf_values::<RE, LE, E::Error>(ctx, ws, lid, n_trees_f, dim)?;
        }
    }

    // Pass 3.3: For scalar leaves (`dim == 1`), propagate `TreeNodeStat::base_value` bottom-up so
    // internal nodes carry exact weighted average leaf values matching `FlatTree` scalar stats.
    if dim == 1 {
        let n_nodes = ws.compiled_nodes.len();
        for idx in (0..n_nodes).rev() {
            let node = ws.compiled_nodes[idx];
            if !node.is_leaf() {
                let lc = node.left_child as usize;
                let rc = node.right_child() as usize;
                let wl = ws.compiled_stats[lc].sum_hess;
                let wr = ws.compiled_stats[rc].sum_hess;
                let wp = wl + wr;
                let bv = if wp > 0.0 {
                    canonicalize_f64(
                        (wl * ws.compiled_stats[lc].base_value
                            + wr * ws.compiled_stats[rc].base_value)
                            / wp,
                    )
                } else {
                    let nl = f64::from(ws.compiled_stats[lc].sample_count);
                    let nr = f64::from(ws.compiled_stats[rc].sample_count);
                    let np = nl + nr;
                    if np > 0.0 {
                        canonicalize_f64(
                            (nl * ws.compiled_stats[lc].base_value
                                + nr * ws.compiled_stats[rc].base_value)
                                / np,
                        )
                    } else {
                        0.0
                    }
                };
                ws.compiled_stats[idx].base_value = bv;
            }
        }
    }

    ws.compiled_num_leaves = leaf_id_counter;
    Ok(())
}

fn store_estimated_leaf_values<RE, LE, EE>(
    ctx: &PreparedMcContext<'_>,
    ws: &mut McWorkerWorkspace<impl Send, impl Send, impl Send>,
    lid: usize,
    n_trees_f: f64,
    dim: usize,
) -> core::result::Result<(), MultiChannelCustomFitError<RE, LE, EE>> {
    for (d, &v) in ws.leaf_val_buf[..dim].iter().enumerate() {
        if !v.is_finite() {
            return Err(MultiChannelCustomFitError::Arbor(
                ArborError::InvalidFloat {
                    context: "LeafValueEstimator::estimate_leaf",
                    index: d,
                    value: v,
                },
            ));
        }
    }
    let bfs_idx = ws.leaf_bfs_node_idx[lid] as usize;
    let depth_u8 = ws.leaf_depths[lid].min(u32::from(u8::MAX)) as u8;
    if dim == 1 {
        let unscaled = canonicalize_f64(ws.leaf_val_buf[0]);
        let scaled = canonicalize_f64(unscaled / n_trees_f);
        if ctx.builder.oob_predictions {
            ws.compiled_unscaled_leaf_values[lid] = unscaled;
        }
        ws.compiled_nodes[bfs_idx] = TreeNode::leaf(scaled, lid as u32, depth_u8);
        ws.compiled_stats[bfs_idx].base_value = scaled;
        ws.compiled_quant_nodes[bfs_idx].unscaled_value = scaled;
    } else {
        let base = lid * dim;
        for d in 0..dim {
            let unscaled = canonicalize_f64(ws.leaf_val_buf[d]);
            let scaled = canonicalize_f64(unscaled / n_trees_f);
            if ctx.builder.oob_predictions {
                ws.compiled_unscaled_leaf_values[base + d] = unscaled;
            }
            ws.compiled_scaled_leaf_values[base + d] = scaled;
        }
    }
    Ok(())
}

fn materialize_mc_slot<RS, LS, ES>(
    ctx: &PreparedMcContext<'_>,
    ws: &McWorkerWorkspace<RS, LS, ES>,
) -> Result<McBuiltSlot> {
    let dim = ctx.leaf_vector_dim;
    let flat_tree = if dim == 1 {
        FlatTree::try_new(
            ctx.dataset.n_features(),
            &ws.compiled_nodes,
            Some(ws.compiled_stats.clone()),
            ws.compiled_raw_cat_bitsets.clone(),
        )?
    } else {
        FlatTree::try_new_vector(
            ctx.dataset.n_features(),
            &ws.compiled_nodes,
            dim as u32,
            Some(&ws.compiled_scaled_leaf_values),
            Some(ws.compiled_stats.clone()),
            ws.compiled_raw_cat_bitsets.clone(),
        )?
    };
    let quant_tree = McQuantTree {
        nodes: ws.compiled_quant_nodes.clone(),
        cat_bitsets: ws.compiled_quant_cat_bitsets.clone(),
    };
    let leaf_membership = if ctx.builder.leaf_membership {
        if ws.actual_est_len > 0 {
            Some(TreeLeafMembership::from_leaf_draws(
                ws.compiled_num_leaves as usize,
                &ws.est_indices[..ws.actual_est_len],
                &ws.est_leaf_ids[..ws.actual_est_len],
                ctx.weights_f64.as_deref(),
            ))
        } else {
            Some(TreeLeafMembership::from_contiguous_leaf_ranges(
                &ws.compiled_leaf_ranges,
                ws.indices.active(),
                ctx.weights_f64.as_deref(),
            ))
        }
    } else {
        None
    };
    Ok(McBuiltSlot {
        flat_tree,
        quant_tree,
        unscaled_leaf_values: if ctx.builder.oob_predictions {
            ws.compiled_unscaled_leaf_values.clone()
        } else {
            Vec::new()
        },
        in_bag_words: if ctx.builder.oob_predictions {
            ws.in_bag_words.clone()
        } else {
            Vec::new()
        },
        tree_mdi: ws.compiled_tree_mdi.clone(),
        leaf_membership,
    })
}

/// Row-parallel `0`-ULP `1T == NT` vector Out-of-Bag evaluator over `(I_1 \cup I_2)^c`.
#[allow(clippy::too_many_arguments)]
fn compute_mc_oob_parallel(
    dataset: &QuantizedDataset,
    quant_trees: &[McQuantTree],
    unscaled_per_tree: &[Vec<f64>],
    in_bag_per_tree: &[Vec<u64>],
    words_per_tree: usize,
    dim: usize,
    pool: &ThreadPool,
) -> Result<(Vec<f64>, Vec<u32>)> {
    let n_rows = dataset.n_rows();
    let mut oob_out = vec![f64::NAN; n_rows * dim];
    let mut oob_counts = vec![0u32; n_rows];

    let active_threads = pool.num_threads().min(words_per_tree.max(1));
    let err_slot: Mutex<Option<ArborError>> = Mutex::new(None);

    if active_threads <= 1 {
        eval_mc_oob_word_block(
            0,
            words_per_tree,
            n_rows,
            dataset,
            quant_trees,
            unscaled_per_tree,
            in_bag_per_tree,
            dim,
            &mut oob_out,
            &mut oob_counts,
        )?;
    } else {
        let target_tasks = active_threads.saturating_mul(4);
        let words_per_task = (words_per_tree / target_tasks).clamp(1, 8);
        let n_tasks = words_per_tree.div_ceil(words_per_task);
        type OobTaskSlot<'s> = Mutex<Option<(usize, usize, &'s mut [f64], &'s mut [u32])>>;
        let mut tasks: Vec<OobTaskSlot<'_>> = Vec::with_capacity(n_tasks);
        let mut rest_out = oob_out.as_mut_slice();
        let mut rest_cnts = oob_counts.as_mut_slice();
        let mut w_cursor = 0usize;
        while w_cursor < words_per_tree {
            let w_end = (w_cursor + words_per_task).min(words_per_tree);
            let r0 = w_cursor * 64;
            let r1 = (w_end * 64).min(n_rows);
            let chunk_rows = r1 - r0;
            let (my_out, tail_out) = rest_out.split_at_mut(chunk_rows * dim);
            let (my_cnts, tail_cnts) = rest_cnts.split_at_mut(chunk_rows);
            rest_out = tail_out;
            rest_cnts = tail_cnts;
            tasks.push(Mutex::new(Some((w_cursor, w_end, my_out, my_cnts))));
            w_cursor = w_end;
        }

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
                if let Some((w0, w1, my_out, my_cnts)) = taken
                    && let Err(e) = eval_mc_oob_word_block(
                        w0,
                        w1,
                        n_rows,
                        dataset,
                        quant_trees,
                        unscaled_per_tree,
                        in_bag_per_tree,
                        dim,
                        my_out,
                        my_cnts,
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

    Ok((oob_out, oob_counts))
}

#[allow(clippy::too_many_arguments)]
fn eval_mc_oob_word_block(
    word_start: usize,
    word_end: usize,
    n_rows: usize,
    dataset: &QuantizedDataset,
    quant_trees: &[McQuantTree],
    unscaled_per_tree: &[Vec<f64>],
    in_bag_per_tree: &[Vec<u64>],
    dim: usize,
    out_slice: &mut [f64],
    out_counts: &mut [u32],
) -> Result<()> {
    let base_row = word_start * 64;
    let mut block_sums = vec![0.0_f64; 64 * dim];
    for word_idx in word_start..word_end {
        let r0 = word_idx * 64;
        let len = (n_rows - r0).min(64);
        let valid_mask = if len == 64 {
            u64::MAX
        } else {
            (1u64 << len) - 1
        };
        let local_base = r0 - base_row;
        block_sums[..len * dim].fill(0.0);
        let mut cnts = [0u32; 64];

        for ((qt, in_bag), leaf_vals) in quant_trees
            .iter()
            .zip(in_bag_per_tree.iter())
            .zip(unscaled_per_tree.iter())
        {
            let mut oob_bits = (!in_bag[word_idx]) & valid_mask;
            while oob_bits != 0 {
                let tz = oob_bits.trailing_zeros() as usize;
                oob_bits &= oob_bits - 1;
                let leaf = qt.eval_leaf(dataset, r0 + tz)?;
                let lid = leaf.right_child_or_leaf_id as usize;
                let src = &leaf_vals[lid * dim..(lid + 1) * dim];
                let dst = &mut block_sums[tz * dim..(tz + 1) * dim];
                for (d_val, &s_val) in dst.iter_mut().zip(src.iter()) {
                    *d_val += s_val;
                }
                cnts[tz] += 1;
            }
        }

        for tz in 0..len {
            let cnt = cnts[tz];
            let pos = local_base + tz;
            out_counts[pos] = cnt;
            let row_out = &mut out_slice[pos * dim..(pos + 1) * dim];
            if cnt == 0 {
                row_out.fill(f64::NAN);
            } else if cnt == 1 {
                let src = &block_sums[tz * dim..(tz + 1) * dim];
                for (d_val, &s_val) in row_out.iter_mut().zip(src.iter()) {
                    *d_val = canonicalize_f64(s_val);
                }
            } else {
                let cnt_f = f64::from(cnt);
                let src = &block_sums[tz * dim..(tz + 1) * dim];
                for (d_val, &s_val) in row_out.iter_mut().zip(src.iter()) {
                    *d_val = canonicalize_f64(s_val / cnt_f);
                }
            }
        }
    }
    Ok(())
}

type McWorkerScratchSlot<R, L, E, Ctx> = Option<
    McWorkerWorkspace<
        <R as MultiChannelHistogramSplitRule<Ctx>>::Scratch,
        <L as MultiChannelNodeRelabeler<Ctx>>::Scratch,
        <E as LeafValueEstimator<Ctx>>::Scratch,
    >,
>;

/// Reusable zero-allocation workspace for verifying [`MultiChannelCustomForestBuilder`] hot loops
/// under `CountingAllocator` (`1T` and `NT`).
pub struct MultiChannelCustomForestWorkspace<'a, R, L, E, Ctx = ()>
where
    Ctx: Sync,
    R: MultiChannelHistogramSplitRule<Ctx>,
    L: MultiChannelNodeRelabeler<Ctx>,
    E: LeafValueEstimator<Ctx>,
{
    ctx: PreparedMcContext<'a>,
    workers: PerThreadScratch<McWorkerScratchSlot<R, L, E, Ctx>>,
    serial_pool: ThreadPool,
    _markers: PhantomData<fn(&Ctx)>,
}

impl<R, L, E, Ctx> fmt::Debug for MultiChannelCustomForestWorkspace<'_, R, L, E, Ctx>
where
    Ctx: Sync,
    R: MultiChannelHistogramSplitRule<Ctx>,
    L: MultiChannelNodeRelabeler<Ctx>,
    E: LeafValueEstimator<Ctx>,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MultiChannelCustomForestWorkspace")
            .field("n_trees", &self.ctx.builder.n_trees)
            .field("n_rows", &self.ctx.dataset.n_rows())
            .field("n_features", &self.ctx.dataset.n_features())
            .field("num_channels", &self.ctx.num_channels)
            .field("leaf_vector_dim", &self.ctx.leaf_vector_dim)
            .field("use_subtraction", &self.ctx.use_subtraction)
            .field("slot_cap", &self.ctx.slot_cap)
            .field("num_threads", &self.workers.num_threads())
            .finish()
    }
}

impl<'a, Ctx, R, L, E> MultiChannelCustomForestWorkspace<'a, R, L, E, Ctx>
where
    Ctx: Sync,
    R: MultiChannelHistogramSplitRule<Ctx>,
    L: MultiChannelNodeRelabeler<Ctx>,
    E: LeafValueEstimator<Ctx>,
{
    /// Pre-allocates per-worker framework, split-rule, relabeler, and leaf-estimator scratch
    /// buffers.
    ///
    /// # Errors
    /// Returns [`MultiChannelCustomFitError`] on validation or scratch initialization failure.
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        builder: MultiChannelCustomForestBuilder,
        dataset: &'a QuantizedDataset,
        mappers: &'a BinMappers,
        rule: &R,
        relabeler: &L,
        estimator: &E,
        user_ctx: &Ctx,
        sample_weight: Option<WeightSlice<'_>>,
        sampling_strategy: Option<&SamplingStrategy>,
        max_threads: usize,
    ) -> MultiChannelFitResult<Self, R::Error, L::Error, E::Error> {
        let ctx = PreparedMcContext::try_new_sampled::<L, E, Ctx>(
            builder,
            dataset,
            mappers,
            relabeler,
            estimator,
            user_ctx,
            sample_weight,
            sampling_strategy,
        )?;
        let n_slots = max_threads.max(1);
        let max_leaf_samples = ctx.max_struct_len.max(ctx.max_est_len);
        let mut init_err: Option<MultiChannelCustomFitError<R::Error, L::Error, E::Error>> = None;
        let workers = PerThreadScratch::try_new_with(n_slots, |_| {
            if init_err.is_some() {
                return None;
            }
            let rs = match rule.make_scratch(ctx.max_feature_bins, ctx.num_channels) {
                Ok(s) => s,
                Err(e) => {
                    init_err = Some(MultiChannelCustomFitError::Rule(e));
                    return None;
                }
            };
            let ls = match relabeler.make_scratch(ctx.max_struct_len, ctx.num_channels) {
                Ok(s) => s,
                Err(e) => {
                    init_err = Some(MultiChannelCustomFitError::Relabeler(e));
                    return None;
                }
            };
            let es = match estimator.make_scratch(max_leaf_samples, ctx.leaf_vector_dim) {
                Ok(s) => s,
                Err(e) => {
                    init_err = Some(MultiChannelCustomFitError::Estimator(e));
                    return None;
                }
            };
            match McWorkerWorkspace::try_new::<L, Ctx>(&ctx, rs, ls, es) {
                Ok(ws) => Some(ws),
                Err(e) => {
                    init_err = Some(MultiChannelCustomFitError::Arbor(e));
                    None
                }
            }
        })?;
        if let Some(err) = init_err {
            return Err(err);
        }
        let serial_pool = ThreadPool::new(1)?;
        Ok(Self {
            ctx,
            workers,
            serial_pool,
            _markers: PhantomData,
        })
    }

    /// Returns whether parent-minus-child histogram subtraction is active in this workspace
    /// (guaranteed `false` whenever `L::IS_NODE_INVARIANT == false` or pool memory exceeds `32 MiB`).
    #[inline]
    pub fn uses_histogram_subtraction(&self) -> bool {
        self.ctx.use_subtraction
    }

    /// Configured histogram pool slot capacity per worker (`0` indicates single-feature fallback).
    #[inline]
    pub fn histogram_slot_cap(&self) -> usize {
        self.ctx.slot_cap
    }

    /// Number of histogram channels `C` (`>= 1`).
    #[inline]
    pub fn num_channels(&self) -> usize {
        self.ctx.num_channels
    }

    /// Terminal leaf output vector dimensionality (`>= 1`).
    #[inline]
    pub fn leaf_vector_dim(&self) -> usize {
        self.ctx.leaf_vector_dim
    }

    /// Runs `n_trees` multi-channel custom histogram tree builds into pre-allocated worker buffers
    /// with **zero heap allocations**, returning total compiled leaves.
    ///
    /// # Errors
    /// Propagates [`MultiChannelCustomFitError`] (deterministically lowest failing `tree_idx`).
    pub fn build_trees_zero_alloc(
        &mut self,
        rule: &R,
        relabeler: &L,
        estimator: &E,
        user_ctx: &Ctx,
        pool: &ThreadPool,
    ) -> MultiChannelFitResult<usize, R::Error, L::Error, E::Error> {
        let n_trees = self.ctx.builder.n_trees as usize;
        let master_rng = Xoshiro256PlusPlus::from_seed(self.ctx.builder.determinism.seed);
        let ctx = &self.ctx;
        let serial_pool = &self.serial_pool;
        let min_failed = AtomicUsize::new(usize::MAX);
        let best_err: IndexedMcErrSlot<R::Error, L::Error, E::Error> = Mutex::new(None);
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
                    match build_mc_tree_into_ws(
                        ctx,
                        t,
                        None,
                        rule,
                        relabeler,
                        estimator,
                        user_ctx,
                        &master_rng,
                        ws,
                        serial_pool,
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

/// Fitted multi-channel (`C >= 1`) & vector-leaf (`leaf_vector_dim >= 1`) custom forest produced
/// by [`MultiChannelCustomForestBuilder`].
#[derive(Clone, Debug)]
pub struct FittedMultiChannelCustomForest {
    builder: MultiChannelCustomForestBuilder,
    ensemble: TreeEnsemble,
    quant_trees: Vec<McQuantTree>,
    bin_mappers: BinMappers,
    num_channels: usize,
    leaf_vector_dim: usize,
    is_honest: bool,
    feature_importances: Vec<f64>,
    leaf_membership: Option<ForestLeafMembership>,
    group_provenance: Option<TreeGroupProvenance>,
    oob_predictions: Option<Vec<f64>>,
    oob_counts: Option<Vec<u32>>,
}

impl FittedMultiChannelCustomForest {
    /// Returns the builder configuration used to fit this forest.
    #[inline]
    pub fn config(&self) -> &MultiChannelCustomForestBuilder {
        &self.builder
    }

    /// Returns the underlying [`TreeEnsemble`] (`PostTransform::Identity`,
    /// `num_outputs() == leaf_vector_dim()`, `trees_per_iteration() == 1`).
    #[inline]
    pub fn ensemble(&self) -> &TreeEnsemble {
        &self.ensemble
    }

    /// Consumes `self`, returning the underlying [`TreeEnsemble`].
    #[inline]
    pub fn into_ensemble(self) -> TreeEnsemble {
        self.ensemble
    }

    /// Consumes `self`, returning `(ensemble, leaf_membership, feature_importances)`.
    #[inline]
    pub fn into_parts(self) -> (TreeEnsemble, Option<ForestLeafMembership>, Vec<f64>) {
        (
            self.ensemble,
            self.leaf_membership,
            self.feature_importances,
        )
    }

    /// Returns the fitted [`BinMappers`].
    #[inline]
    pub fn bin_mappers(&self) -> &BinMappers {
        &self.bin_mappers
    }

    /// Number of input features expected at inference.
    #[inline]
    pub fn n_features(&self) -> usize {
        self.ensemble.n_features()
    }

    /// Number of logical trees in the forest.
    #[inline]
    pub fn num_trees(&self) -> usize {
        self.ensemble.num_trees()
    }

    /// Number of histogram channels `C` used during splitting.
    #[inline]
    pub fn num_channels(&self) -> usize {
        self.num_channels
    }

    /// Terminal leaf prediction vector dimensionality `D` (`>= 1`).
    #[inline]
    pub fn leaf_vector_dim(&self) -> usize {
        self.leaf_vector_dim
    }

    /// Whether honest sample splitting ($I_1$/$I_2$) was active during fitting.
    #[inline]
    pub fn is_honest(&self) -> bool {
        self.is_honest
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

    /// Returns paired half-sample group provenance when `paired_group_size` was enabled.
    #[inline]
    pub fn group_provenance(&self) -> Option<&TreeGroupProvenance> {
        self.group_provenance.as_ref()
    }

    /// Returns row-major Out-of-Bag predictions (`len == n_rows * leaf_vector_dim`) when
    /// `oob_predictions == true` (`f64::NAN` entries for rows with `oob_counts[r] == 0`).
    #[inline]
    pub fn oob_predictions(&self) -> Option<&[f64]> {
        self.oob_predictions.as_deref()
    }

    /// Returns per-row Out-of-Bag tree counts (`len == n_rows`) when `oob_predictions == true`.
    #[inline]
    pub fn oob_counts(&self) -> Option<&[u32]> {
        self.oob_counts.as_deref()
    }

    /// Predicts a single scalar (`leaf_vector_dim == 1`) `f32` row.
    #[inline]
    pub fn predict_row_f32(&self, row: &[f32]) -> Result<f64> {
        self.ensemble.predict_row_f32(row)
    }

    /// Predicts a single scalar (`leaf_vector_dim == 1`) `f64` row.
    #[inline]
    pub fn predict_row_f64(&self, row: &[f64]) -> Result<f64> {
        self.ensemble.predict_row_f64(row)
    }

    /// Predicts all `leaf_vector_dim` outputs for a single `f32` row into `out`.
    #[inline]
    pub fn predict_row_f32_into(&self, row: &[f32], out: &mut [f64]) -> Result<()> {
        self.ensemble.predict_row_f32_into(row, out)
    }

    /// Predicts all `leaf_vector_dim` outputs for a single `f64` row into `out`.
    #[inline]
    pub fn predict_row_f64_into(&self, row: &[f64], out: &mut [f64]) -> Result<()> {
        self.ensemble.predict_row_f64_into(row, out)
    }

    /// Predicts all rows of `view` into a newly allocated row-major vector of length
    /// `view.n_rows() * self.leaf_vector_dim()`.
    pub fn predict_block(&self, view: RowBlockView<'_>) -> Result<Vec<f64>> {
        if self.builder.parallelism.num_threads == Some(1)
            || !self
                .ensemble
                .would_parallelize_predict(view.n_rows(), 0..self.ensemble.num_trees())
        {
            let expected = view
                .n_rows()
                .checked_mul(self.leaf_vector_dim)
                .ok_or_else(|| ArborError::InvalidData {
                    context: "FittedMultiChannelCustomForest::predict_block",
                    reason: "n_rows * leaf_vector_dim overflows usize".to_string(),
                })?;
            let mut out = vec![0.0_f64; expected];
            self.ensemble
                .predict_block_seq_into(view, false, &mut out)?;
            Ok(out)
        } else {
            let pool = ThreadPool::from_config_cached(&self.builder.parallelism)?;
            self.ensemble.predict_block(view, false, &pool)
        }
    }

    /// Zero-allocation parallel batch prediction into `out` (`len == view.n_rows() * dim`).
    pub fn predict_block_into(
        &self,
        view: RowBlockView<'_>,
        out: &mut [f64],
        pool: &ThreadPool,
    ) -> Result<()> {
        self.ensemble.predict_block_into(view, false, out, pool)
    }

    /// Pool-free sequential batch prediction into `out` (`len == view.n_rows() * dim`).
    pub fn predict_block_seq_into(&self, view: RowBlockView<'_>, out: &mut [f64]) -> Result<()> {
        self.ensemble.predict_block_seq_into(view, false, out)
    }

    /// Convenience wrapper predicting a dense row-major `f32` matrix view.
    pub fn predict_row_major_f32(&self, view: RowMajorView<'_, f32>) -> Result<Vec<f64>> {
        self.predict_block(RowBlockView::from(view))
    }

    /// Convenience wrapper predicting a dense row-major `f64` matrix view.
    pub fn predict_row_major_f64(&self, view: RowMajorView<'_, f64>) -> Result<Vec<f64>> {
        self.predict_block(RowBlockView::from(view))
    }

    /// Pool-free sequential batch prediction over a dense row-major `f32` matrix view.
    pub fn predict_row_major_f32_seq_into(
        &self,
        view: RowMajorView<'_, f32>,
        out: &mut [f64],
    ) -> Result<()> {
        self.ensemble
            .predict_row_major_f32_seq_into(view, false, out)
    }

    /// Pool-free sequential batch prediction over a dense row-major `f64` matrix view.
    pub fn predict_row_major_f64_seq_into(
        &self,
        view: RowMajorView<'_, f64>,
        out: &mut [f64],
    ) -> Result<()> {
        self.ensemble
            .predict_row_major_f64_seq_into(view, false, out)
    }

    /// Pool-free sequential batch prediction over a column-major `f32` matrix view.
    pub fn predict_col_major_f32_seq_into(
        &self,
        view: ColMajorView<'_, f32>,
        out: &mut [f64],
    ) -> Result<()> {
        self.ensemble
            .predict_col_major_f32_seq_into(view, false, out)
    }

    /// Pool-free sequential batch prediction over a column-major `f64` matrix view.
    pub fn predict_col_major_f64_seq_into(
        &self,
        view: ColMajorView<'_, f64>,
        out: &mut [f64],
    ) -> Result<()> {
        self.ensemble
            .predict_col_major_f64_seq_into(view, false, out)
    }

    /// Pool-free sequential batch prediction over a CSR `f32` matrix view.
    pub fn predict_csr_f32_seq_into(&self, view: CsrView<'_, f32>, out: &mut [f64]) -> Result<()> {
        self.ensemble.predict_csr_f32_seq_into(view, false, out)
    }

    /// Pool-free sequential batch prediction over a CSR `f64` matrix view.
    pub fn predict_csr_f64_seq_into(&self, view: CsrView<'_, f64>, out: &mut [f64]) -> Result<()> {
        self.ensemble.predict_csr_f64_seq_into(view, false, out)
    }

    /// Evaluates predictions directly on a [`QuantizedDataset`] (matching `bin_mappers`),
    /// returning a newly allocated row-major vector (`len == query.n_rows() * dim`).
    pub fn predict_quantized(&self, query: &QuantizedDataset) -> Result<Vec<f64>> {
        let expected = query
            .n_rows()
            .checked_mul(self.leaf_vector_dim)
            .ok_or_else(|| ArborError::InvalidData {
                context: "FittedMultiChannelCustomForest::predict_quantized",
                reason: "n_rows * leaf_vector_dim overflows usize".to_string(),
            })?;
        let mut out = vec![0.0_f64; expected];
        if self.builder.parallelism.num_threads == Some(1)
            || !self
                .ensemble
                .would_parallelize_predict(query.n_rows(), 0..self.ensemble.num_trees())
        {
            self.predict_quantized_seq_into(query, &mut out)?;
        } else {
            let pool = ThreadPool::from_config_cached(&self.builder.parallelism)?;
            self.predict_quantized_into(query, &mut out, &pool)?;
        }
        Ok(out)
    }

    /// Pool-free sequential prediction directly on quantized bins into `out`
    /// (`out.len() == query.n_rows() * self.leaf_vector_dim()`), matching `predict_block*` to
    /// `0` ULP in strict ascending tree order.
    pub fn predict_quantized_seq_into(
        &self,
        query: &QuantizedDataset,
        out: &mut [f64],
    ) -> Result<()> {
        self.predict_quantized_impl(query, out, None)
    }

    /// Zero-allocation parallel prediction directly on quantized bins into `out`
    /// (`out.len() == query.n_rows() * self.leaf_vector_dim()`), matching `predict_block*` to
    /// `0` ULP across `1T == NT`.
    pub fn predict_quantized_into(
        &self,
        query: &QuantizedDataset,
        out: &mut [f64],
        pool: &ThreadPool,
    ) -> Result<()> {
        self.predict_quantized_impl(query, out, Some(pool))
    }

    fn predict_quantized_impl(
        &self,
        query: &QuantizedDataset,
        out: &mut [f64],
        pool: Option<&ThreadPool>,
    ) -> Result<()> {
        const CTX: &str = "FittedMultiChannelCustomForest::predict_quantized_into";
        if query.n_features() != self.n_features() {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: self.n_features(),
                actual: query.n_features(),
            });
        }
        let n_rows = query.n_rows();
        let dim = self.leaf_vector_dim;
        let expected = n_rows
            .checked_mul(dim)
            .ok_or_else(|| ArborError::InvalidData {
                context: CTX,
                reason: "n_rows * leaf_vector_dim overflows usize".to_string(),
            })?;
        if out.len() != expected {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected,
                actual: out.len(),
            });
        }
        if n_rows == 0 {
            return Ok(());
        }
        let flat_trees = self
            .ensemble
            .flat_trees()
            .ok_or_else(|| ArborError::InvalidData {
                context: CTX,
                reason: "expected FlatTree-backed ensemble".to_string(),
            })?;

        let eval_chunk = |row_start: usize, chunk_out: &mut [f64]| -> Result<()> {
            let chunk_rows = chunk_out.len() / dim;
            chunk_out.fill(0.0);
            if dim == 1 {
                for (local_r, dst_val) in chunk_out.iter_mut().enumerate().take(chunk_rows) {
                    let r = row_start + local_r;
                    let mut acc = 0.0_f64;
                    for qt in &self.quant_trees {
                        let leaf = qt.eval_leaf(query, r)?;
                        acc += leaf.unscaled_value;
                    }
                    *dst_val = acc;
                }
            } else {
                for local_r in 0..chunk_rows {
                    let r = row_start + local_r;
                    let row_out = &mut chunk_out[local_r * dim..(local_r + 1) * dim];
                    for (t, qt) in self.quant_trees.iter().enumerate() {
                        let leaf = qt.eval_leaf(query, r)?;
                        let lid = leaf.right_child_or_leaf_id as usize;
                        let slab =
                            flat_trees[t]
                                .leaf_values()
                                .ok_or_else(|| ArborError::InvalidData {
                                    context: CTX,
                                    reason: format!("missing vector leaf_values on tree {t}"),
                                })?;
                        let src = &slab[lid * dim..(lid + 1) * dim];
                        for (dst_v, &src_v) in row_out.iter_mut().zip(src.iter()) {
                            *dst_v += src_v;
                        }
                    }
                }
            }
            Ok(())
        };

        let Some(p) = pool else {
            return eval_chunk(0, out);
        };
        if p.num_threads() <= 1
            || !self
                .ensemble
                .would_parallelize_predict(n_rows, 0..self.ensemble.num_trees())
        {
            return eval_chunk(0, out);
        }

        const MAX_QUANT_CHUNKS: usize = 64;
        type QuantChunkSlot<'s> = Mutex<Option<(usize, &'s mut [f64])>>;
        let n_threads = p.num_threads().min(n_rows).min(MAX_QUANT_CHUNKS);
        let n_chunks = n_threads
            .saturating_mul(4)
            .min(n_rows.div_ceil(16).max(1))
            .clamp(1, MAX_QUANT_CHUNKS);
        let rows_per_chunk = n_rows.div_ceil(n_chunks);
        let mut chunks: [QuantChunkSlot<'_>; MAX_QUANT_CHUNKS] =
            [const { Mutex::new(None) }; MAX_QUANT_CHUNKS];
        let mut rest = out;
        let mut r_cursor = 0usize;
        let mut actual_chunks = 0usize;
        while r_cursor < n_rows && actual_chunks < MAX_QUANT_CHUNKS {
            let take = if actual_chunks + 1 == MAX_QUANT_CHUNKS {
                n_rows - r_cursor
            } else {
                rows_per_chunk.min(n_rows - r_cursor)
            };
            let (head, tail) = rest.split_at_mut(take * dim);
            *chunks[actual_chunks]
                .get_mut()
                .unwrap_or_else(|e| e.into_inner()) = Some((r_cursor, head));
            rest = tail;
            r_cursor += take;
            actual_chunks += 1;
        }
        let next_idx = AtomicUsize::new(0);
        let err_slot: Mutex<Option<ArborError>> = Mutex::new(None);
        p.broadcast_up_to(n_threads.min(actual_chunks), |_tid, _| {
            loop {
                let idx = next_idx.fetch_add(1, AtomicOrdering::Relaxed);
                if idx >= actual_chunks {
                    break;
                }
                let taken = chunks[idx]
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .take();
                if let Some((r0, slice)) = taken
                    && let Err(e) = eval_chunk(r0, slice)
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
        Ok(())
    }

    /// Evaluates dense forest kernel weights for an `f32` row into `out`.
    pub fn kernel_weights_row_f32_into(&self, row: &[f32], out: &mut [f64]) -> Result<()> {
        eval_kernel_weights_row_into(
            &self.ensemble,
            1,
            self.leaf_membership.as_ref(),
            row,
            out,
            "FittedMultiChannelCustomForest::kernel_weights_row_f32_into",
        )
    }

    /// Evaluates dense forest kernel weights for an `f64` row into `out`.
    pub fn kernel_weights_row_f64_into(&self, row: &[f64], out: &mut [f64]) -> Result<()> {
        eval_kernel_weights_row_into(
            &self.ensemble,
            1,
            self.leaf_membership.as_ref(),
            row,
            out,
            "FittedMultiChannelCustomForest::kernel_weights_row_f64_into",
        )
    }

    /// Evaluates sparse CSR kernel weights for all query rows in `view`.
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
                "FittedMultiChannelCustomForest::kernel_weights_block",
            )
        } else {
            let pool = ThreadPool::from_config_cached(&self.builder.parallelism)?;
            eval_kernel_weights_block(
                &self.ensemble,
                1,
                self.leaf_membership.as_ref(),
                view,
                Some(&pool),
                "FittedMultiChannelCustomForest::kernel_weights_block",
            )
        }
    }

    /// Evaluates sparse CSR kernel weights for all query rows in `view` using `pool`.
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
            "FittedMultiChannelCustomForest::kernel_weights_block_with_pool",
        )
    }

    /// Pool-free sequential sparse CSR kernel weight evaluation over `view`.
    pub fn kernel_weights_block_seq(&self, view: RowBlockView<'_>) -> Result<SparseKernelWeights> {
        eval_kernel_weights_block(
            &self.ensemble,
            1,
            self.leaf_membership.as_ref(),
            view,
            None,
            "FittedMultiChannelCustomForest::kernel_weights_block_seq",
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
            "FittedMultiChannelCustomForest::kernel_weights_block_with_workspace_into",
        )
    }

    /// Pool-free sequential sparse CSR kernel weight evaluation into reusable `out` using
    /// pre-allocated `workspace` with zero heap allocations.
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
            "FittedMultiChannelCustomForest::kernel_weights_block_seq_with_workspace_into",
        )
    }

    /// Evaluates sparse CSR kernel weights in parallel over `pool` into reusable `out` without
    /// requiring an explicit [`KernelWeightsWorkspace`].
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
            "FittedMultiChannelCustomForest::kernel_weights_block_into",
        )
    }

    /// Pool-free sequential sparse CSR kernel weight evaluation into reusable `out` without
    /// requiring an explicit [`KernelWeightsWorkspace`].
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
            "FittedMultiChannelCustomForest::kernel_weights_block_seq_into",
        )
    }
}
