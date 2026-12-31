//! Statically dispatched quantized histogram custom forest engine with node-level parent
//! relabeling (`NodeRelabeler`), explicit subtraction-invariance guard (`IS_NODE_INVARIANT`),
//! EFB/AVX2 histogram construction, `HonestConfig`, `ForestLeafMembership`, and
//! `TreeGroupProvenance`.
//!
//! # Key Guarantees
//!
//! - **Fail-Closed Subtraction Guard (`IS_NODE_INVARIANT`):** [`NodeRelabeler::IS_NODE_INVARIANT`]
//!   defaults to `false`, strictly disabling parent-minus-child histogram subtraction in
//!   [`HistogramCustomForestBuilder`] unless an implementation explicitly proves node-invariance
//!   (`const IS_NODE_INVARIANT: bool = true`).
//! - **Zero-Overhead Identity Default:** [`IdentityRelabeler`] sets `IS_NODE_INVARIANT = true`
//!   and reuses immutable precomputed `GradHess` / `GradHessF64` buffers with guarded `HistogramPool`
//!   subtraction, achieving `0`-ULP parity with built-in `Histogram` Random Forest under MSE rules.
//! - **EFB + AVX2 Histogram Kernels:** Reuses `arborsum-core`'s `QuantizedDataset`,
//!   `LeafHistLayout`, `ExecutionGroup::{SingleFeature, Bundle}`, and `build_column_histogram_indexed`
//!   / `build_column_histogram_indexed_f64`.
//! - **Bit-Exact `0`-ULP `1T == NT` Determinism & Zero-Alloc Hot Loops:** Per-tree forked PRNG
//!   streams guarantee thread-count invariance; [`HistogramCustomForestWorkspace`] executes with
//!   zero heap allocations under `CountingAllocator`.

use core::convert::Infallible;
use core::fmt;
use core::marker::PhantomData;
use core::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
use std::sync::Mutex;

use arborsum_core::kernels::{axpy, neumaier_sum, scal};
use arborsum_core::{
    AlignedVec, ArborError, BinMapperKind, BinMappers, BinningConfig, BundledColumn, ColMajorView,
    CsrView, DataPartition, DeterminismConfig, DoubleIndexBuf, ExecutionGroup, FeatureBundle,
    FeatureColumnMeta, FeatureKind, FeatureSplit, FlatTree, FloatSlice, GradHess, GradHessF64,
    GradHessPrecision, GradSample, HistBin, HistogramPool, KernelBackend, LEAF_NODE_INDEX,
    LeafHistLayout, NodeRange, OrderedGradBuf, OrderedGradBufF64, ParallelismConfig,
    PerThreadScratch, PostTransform, QuantizedDataset, Result, RowBlockView, RowMajorView,
    SplitDecision, SplitKind, SubtractionStatus, ThreadPool, TreeEnsemble, TreeNode, TreeNodeStat,
    WeightSlice, Xoshiro256PlusPlus, build_column_histogram_indexed,
    build_column_histogram_indexed_f64, canonicalize_f64, gather_ordered_grads,
    gather_ordered_grads_f64, subtract_histograms_in_place, validate_l2_targets_slice,
    validate_weights_slice, weighted_mean_f64_deterministic,
};

use crate::builder::{
    check_scalar_bin_cancellation, compute_subtraction_slot_cap, resolve_honest_sizes,
    validate_dataset_and_mappers, validate_feature_kinds,
};
use crate::config::{
    ForestFitOptions, HonestConfig, MAX_FOREST_DEPTH, MaxFeatures, SamplingStrategy, SubsampleSpec,
};
use crate::exact::{NodeSplitContext, TreeSampleSplit};
use crate::impurity::{
    PreparedGradHess, bitset_contains, encode_raw_categorical_bitset, is_feature_non_constant,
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

/// Soft cap on eager per-tree categorical bitset capacity (`4 MiB`).
const MAX_EAGER_CAT_WORDS: usize = 524_288;

/// Node-level parent relabeling hook writing per-node pseudo-targets into pre-allocated scratch
/// buffers over an arbitrary read-only `&Ctx: Sync` payload.
///
/// # Subtraction Invariance Guard
/// [`Self::IS_NODE_INVARIANT`] defaults to `false`. When `false`, [`HistogramCustomForestBuilder`]
/// **strictly disables** parent-minus-child histogram subtraction and recomputes child histograms
/// directly from each child's relabeled pseudo-targets. Only relabelers whose per-row
/// pseudo-target depends solely on row identity (and never on node membership) may opt into
/// `const IS_NODE_INVARIANT: bool = true`.
pub trait NodeRelabeler<Ctx: Sync = ()>: Send + Sync {
    /// Whether per-row pseudo-targets are strictly invariant across parent and child nodes.
    ///
    /// Defaults to `false` (fail-closed: disables parent-minus-child histogram subtraction).
    const IS_NODE_INVARIANT: bool = false;

    /// Internal fast-path marker set strictly by [`IdentityRelabeler`].
    #[doc(hidden)]
    const __IS_IDENTITY: bool = false;

    /// Per-worker reusable scratch buffer pre-allocated once per worker thread.
    type Scratch: Send;
    /// Custom relabeler error type returned through [`HistogramCustomFitError::Relabeler`].
    type Error: Send;

    /// Allocates reusable per-worker scratch sized for up to `max_node_samples` rows.
    ///
    /// # Errors
    /// Returns `Self::Error` if scratch allocation fails.
    fn make_scratch(
        &self,
        max_node_samples: usize,
    ) -> core::result::Result<Self::Scratch, Self::Error>;

    /// Writes per-node finite pseudo-targets aligned 1:1 with `node.structure_rows` into
    /// `out_pseudo_targets` (`out_pseudo_targets.len() == node.structure_rows.len()`).
    ///
    /// Returning `Ok(false)` terminates splitting at this node (making it a leaf) without
    /// building histograms or invoking [`HistogramSplitRule::score_histogram`].
    ///
    /// # Errors
    /// Returns `Self::Error` if node relabeling fails.
    fn relabel_node(
        &self,
        node: &NodeSplitContext<'_>,
        ctx: &Ctx,
        out_pseudo_targets: &mut [f64],
        scratch: &mut Self::Scratch,
    ) -> core::result::Result<bool, Self::Error>;
}

/// Zero-overhead identity relabeler reusing pre-centered `leaf_targets` with
/// `IS_NODE_INVARIANT = true` (enabling guarded parent-minus-child histogram subtraction).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IdentityRelabeler;

impl<Ctx: Sync> NodeRelabeler<Ctx> for IdentityRelabeler {
    const IS_NODE_INVARIANT: bool = true;
    const __IS_IDENTITY: bool = true;

    type Scratch = ();
    type Error = Infallible;

    #[inline]
    fn make_scratch(
        &self,
        _max_node_samples: usize,
    ) -> core::result::Result<Self::Scratch, Self::Error> {
        Ok(())
    }

    #[inline]
    fn relabel_node(
        &self,
        _node: &NodeSplitContext<'_>,
        _ctx: &Ctx,
        _out_pseudo_targets: &mut [f64],
        _scratch: &mut Self::Scratch,
    ) -> core::result::Result<bool, Self::Error> {
        Ok(true)
    }
}

/// Read-only per-node histogram summary delivered to [`HistogramSplitRule`].
#[derive(Clone, Copy, Debug)]
pub struct HistogramNodeContext<'a> {
    /// Logical tree index in `0..n_trees`.
    pub tree_idx: usize,
    /// Current node depth (`0` at root).
    pub depth: u32,
    /// Active structure row indices at this node (`len == sample_count`).
    pub structure_rows: &'a [u32],
    /// Sum of relabeled weighted pseudo-targets (`sum_i w_i * z_i`) at this node.
    pub sum_grad: f64,
    /// Sum of sample weights (`sum_i w_i`) at this node.
    pub sum_hess: f64,
    /// Total structure-sample weight at the root of this tree.
    pub root_weight: f64,
    /// Reciprocal of root weight (`1.0 / root_weight`).
    pub inv_root_weight: f64,
    /// Minimum integer sample count required in each child leaf.
    pub min_samples_leaf: u32,
    /// Configured minimum split score floor (`>= 0.0`).
    pub min_split_score: f64,
}

/// Read-only quantized feature histogram view delivered to [`HistogramSplitRule::score_histogram`].
#[derive(Clone, Copy, Debug)]
pub struct FeatureHistogramView<'a> {
    /// Logical feature index in `0..n_features`.
    pub feature: u32,
    /// Column metadata (bin counts, [`FeatureKind`], missing bin flags).
    pub meta: &'a FeatureColumnMeta,
    /// Histogram accumulators (`len == meta.num_bins as usize`), built via EFB/AVX2 kernels.
    pub bins: &'a [HistBin],
    /// Integer sample counts per bin (`len == meta.num_bins as usize`).
    pub counts: &'a [u32],
}

/// Split geometry returned by [`HistogramSplitRule::score_histogram`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HistogramSplitKind {
    /// Numerical split routing finite bins `<= threshold_bin` left and `> threshold_bin` right.
    Numerical {
        /// Inclusive upper non-missing bin threshold (`0 <= threshold_bin < num_non_missing_bins`).
        threshold_bin: u16,
    },
    /// Categorical split routing non-missing bins whose bit is set in `cat_bitset_out` left.
    Categorical {
        /// Number of `u64` words populated in `cat_bitset_out`.
        cat_words: u16,
    },
}

/// Candidate quantized split returned by [`HistogramSplitRule::score_histogram`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HistogramSplitChoice {
    /// Numerical threshold bin or categorical bitset indicator.
    pub kind: HistogramSplitKind,
    /// Missing (`NaN`) bin routing direction (`None` when missing count is `0` defaults to
    /// `n_left >= n_right`).
    pub default_left: Option<bool>,
    /// Finite non-negative split score (`>= 0.0`).
    pub score: f64,
}

/// Statically dispatched, zero-allocation custom split rule over quantized feature histograms
/// for [`HistogramCustomForestBuilder`].
pub trait HistogramSplitRule<Ctx: Sync = ()>: Send + Sync {
    /// Per-worker reusable scratch buffer pre-allocated once per worker thread.
    type Scratch: Send;
    /// Custom rule error type returned through [`HistogramCustomFitError::Rule`].
    type Error: Send;

    /// Allocates reusable per-worker scratch sized for features with up to `max_bins` bins.
    ///
    /// # Errors
    /// Returns `Self::Error` if scratch allocation fails.
    fn make_scratch(&self, max_bins: usize) -> core::result::Result<Self::Scratch, Self::Error>;

    /// Optional node-level preparation hook invoked after relabeling and before scanning feature
    /// histograms. Returning `Ok(false)` turns the node into a leaf.
    ///
    /// # Errors
    /// Returns `Self::Error` if node preparation fails.
    fn prepare_node(
        &self,
        node: &HistogramNodeContext<'_>,
        ctx: &Ctx,
        scratch: &mut Self::Scratch,
    ) -> core::result::Result<bool, Self::Error> {
        let _ = (node, ctx, scratch);
        Ok(true)
    }

    /// Evaluates a single quantized feature histogram (`bins`, `counts`) at `node`.
    ///
    /// For categorical features, write the left-child bin bitset into `cat_bitset_out`
    /// (pre-zeroed to at least `meta.num_non_missing_bins().div_ceil(64)` words) and return
    /// [`HistogramSplitKind::Categorical`].
    ///
    /// # Errors
    /// Returns `Self::Error` if scoring encounters a rule-specific failure.
    fn score_histogram(
        &self,
        node: &HistogramNodeContext<'_>,
        feature: &FeatureHistogramView<'_>,
        ctx: &Ctx,
        cat_bitset_out: &mut [u64],
        scratch: &mut Self::Scratch,
    ) -> core::result::Result<Option<HistogramSplitChoice>, Self::Error>;
}

/// Error returned by [`HistogramCustomForestBuilder`] separating framework, split-rule, and
/// node-relabeler failures.
#[derive(Debug)]
pub enum HistogramCustomFitError<RE, LE> {
    /// Validation, shape, numerical, or tree construction error from ArborSum.
    Arbor(ArborError),
    /// Error returned by the user-provided [`HistogramSplitRule`].
    Rule(RE),
    /// Error returned by the user-provided [`NodeRelabeler`].
    Relabeler(LE),
}

impl<RE: fmt::Display, LE: fmt::Display> fmt::Display for HistogramCustomFitError<RE, LE> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Arbor(e) => write!(f, "{e}"),
            Self::Rule(e) => write!(f, "custom histogram split rule error: {e}"),
            Self::Relabeler(e) => write!(f, "node relabeler error: {e}"),
        }
    }
}

impl<RE, LE> std::error::Error for HistogramCustomFitError<RE, LE>
where
    RE: fmt::Debug + fmt::Display + std::error::Error + 'static,
    LE: fmt::Debug + fmt::Display + std::error::Error + 'static,
{
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Arbor(e) => Some(e),
            Self::Rule(e) => Some(e),
            Self::Relabeler(e) => Some(e),
        }
    }
}

impl<RE, LE> From<ArborError> for HistogramCustomFitError<RE, LE> {
    #[inline]
    fn from(err: ArborError) -> Self {
        Self::Arbor(err)
    }
}

/// Configuration and builder for quantized histogram forests grown with a custom
/// [`HistogramSplitRule`] and [`NodeRelabeler`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HistogramCustomForestBuilder {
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
    /// Per-sample gradient/weight storage precision for histogram accumulation (`F32` or `F64`).
    pub grad_hess_precision: GradHessPrecision,
    /// Feature quantization settings used by `fit_block*`.
    pub binning: BinningConfig,
    /// Thread-pool parallelism settings.
    pub parallelism: ParallelismConfig,
    /// PRNG seed and determinism settings.
    pub determinism: DeterminismConfig,
}

impl Default for HistogramCustomForestBuilder {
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
            grad_hess_precision: GradHessPrecision::F32,
            binning: BinningConfig::default(),
            parallelism: ParallelismConfig::default(),
            determinism: DeterminismConfig::default(),
        }
    }
}

impl HistogramCustomForestBuilder {
    /// Creates a [`HistogramCustomForestBuilder`] with the given tree count and defaults.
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

    /// Sets the sample gradient/weight precision (`F32` or `F64`).
    #[inline]
    pub const fn with_grad_hess_precision(mut self, precision: GradHessPrecision) -> Self {
        self.grad_hess_precision = precision;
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

    /// Fits a custom histogram forest from raw [`RowBlockView`] features using built-in sampling.
    ///
    /// # Errors
    /// Returns [`HistogramCustomFitError`] on validation, rule, or relabeler failures.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_block<Ctx: Sync, R: HistogramSplitRule<Ctx>, L: NodeRelabeler<Ctx>>(
        &self,
        view: RowBlockView<'_>,
        rule: &R,
        relabeler: &L,
        user_ctx: &Ctx,
        options: ForestFitOptions<'_>,
        leaf_targets: Option<&[f64]>,
    ) -> core::result::Result<
        FittedHistogramCustomForest,
        HistogramCustomFitError<R::Error, L::Error>,
    > {
        self.validate()?;
        let pool = ThreadPool::from_config_cached(&self.parallelism)?;
        self.fit_block_with_pool(
            view,
            rule,
            relabeler,
            user_ctx,
            options,
            leaf_targets,
            &pool,
        )
    }

    /// Fits a custom histogram forest from raw [`RowBlockView`] features using an existing
    /// [`ThreadPool`] and built-in sampling.
    ///
    /// # Errors
    /// Returns [`HistogramCustomFitError`] on validation, rule, or relabeler failures.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_block_with_pool<Ctx: Sync, R: HistogramSplitRule<Ctx>, L: NodeRelabeler<Ctx>>(
        &self,
        view: RowBlockView<'_>,
        rule: &R,
        relabeler: &L,
        user_ctx: &Ctx,
        options: ForestFitOptions<'_>,
        leaf_targets: Option<&[f64]>,
        pool: &ThreadPool,
    ) -> core::result::Result<
        FittedHistogramCustomForest,
        HistogramCustomFitError<R::Error, L::Error>,
    > {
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
            user_ctx,
            options.sample_weight,
            options.sampling_strategy,
            leaf_targets,
            pool,
        )
    }

    /// Fits a custom histogram forest from a pre-quantized [`QuantizedDataset`] using built-in
    /// sampling (uniform, clustered, stratified, honest, and/or paired half-sample).
    ///
    /// # Errors
    /// Returns [`HistogramCustomFitError`] on validation, rule, or relabeler failures.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_quantized<Ctx: Sync, R: HistogramSplitRule<Ctx>, L: NodeRelabeler<Ctx>>(
        &self,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        rule: &R,
        relabeler: &L,
        user_ctx: &Ctx,
        sample_weight: Option<WeightSlice<'_>>,
        sampling_strategy: Option<&SamplingStrategy>,
        leaf_targets: Option<&[f64]>,
    ) -> core::result::Result<
        FittedHistogramCustomForest,
        HistogramCustomFitError<R::Error, L::Error>,
    > {
        self.validate()?;
        let pool = ThreadPool::from_config_cached(&self.parallelism)?;
        self.fit_quantized_with_pool(
            dataset,
            mappers,
            rule,
            relabeler,
            user_ctx,
            sample_weight,
            sampling_strategy,
            leaf_targets,
            &pool,
        )
    }

    /// Fits a custom histogram forest from a pre-quantized [`QuantizedDataset`] using an existing
    /// [`ThreadPool`] and built-in sampling.
    ///
    /// # Errors
    /// Returns [`HistogramCustomFitError`] on validation, rule, or relabeler failures.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_quantized_with_pool<Ctx: Sync, R: HistogramSplitRule<Ctx>, L: NodeRelabeler<Ctx>>(
        &self,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        rule: &R,
        relabeler: &L,
        user_ctx: &Ctx,
        sample_weight: Option<WeightSlice<'_>>,
        sampling_strategy: Option<&SamplingStrategy>,
        leaf_targets: Option<&[f64]>,
        pool: &ThreadPool,
    ) -> core::result::Result<
        FittedHistogramCustomForest,
        HistogramCustomFitError<R::Error, L::Error>,
    > {
        let prepared = PreparedHistCustomContext::try_new_sampled::<L, Ctx>(
            *self,
            dataset,
            mappers,
            sample_weight,
            sampling_strategy,
            leaf_targets,
            pool,
        )?;
        fit_hist_custom_internal(&prepared, None, rule, relabeler, user_ctx, pool)
    }

    /// Fits a custom histogram forest from a pre-quantized [`QuantizedDataset`] and externally
    /// provided per-tree `sample_splits` using `pool`.
    ///
    /// # Errors
    /// Returns [`HistogramCustomFitError`] on validation, rule, or relabeler failures.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_quantized_splits_with_pool<
        Ctx: Sync,
        R: HistogramSplitRule<Ctx>,
        L: NodeRelabeler<Ctx>,
    >(
        &self,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        sample_splits: &[TreeSampleSplit<'_>],
        rule: &R,
        relabeler: &L,
        user_ctx: &Ctx,
        sample_weight: Option<WeightSlice<'_>>,
        leaf_targets: Option<&[f64]>,
        pool: &ThreadPool,
    ) -> core::result::Result<
        FittedHistogramCustomForest,
        HistogramCustomFitError<R::Error, L::Error>,
    > {
        let prepared = PreparedHistCustomContext::try_new_external_splits::<L, Ctx>(
            *self,
            dataset,
            mappers,
            sample_splits,
            sample_weight,
            leaf_targets,
            pool,
        )?;
        fit_hist_custom_internal(
            &prepared,
            Some(sample_splits),
            rule,
            relabeler,
            user_ctx,
            pool,
        )
    }

    /// Fits a custom histogram forest from a pre-quantized [`QuantizedDataset`] and a
    /// materialized [`TreeSamplePlan`] (propagating any [`TreeGroupProvenance`]).
    ///
    /// # Errors
    /// Returns [`HistogramCustomFitError`] on validation, rule, or relabeler failures.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_quantized_with_plan_pool<
        Ctx: Sync,
        R: HistogramSplitRule<Ctx>,
        L: NodeRelabeler<Ctx>,
    >(
        &self,
        dataset: &QuantizedDataset,
        mappers: &BinMappers,
        plan: &TreeSamplePlan,
        rule: &R,
        relabeler: &L,
        user_ctx: &Ctx,
        sample_weight: Option<WeightSlice<'_>>,
        leaf_targets: Option<&[f64]>,
        pool: &ThreadPool,
    ) -> core::result::Result<
        FittedHistogramCustomForest,
        HistogramCustomFitError<R::Error, L::Error>,
    > {
        let splits = plan.as_sample_splits();
        let mut fitted = self.fit_quantized_splits_with_pool(
            dataset,
            mappers,
            &splits,
            rule,
            relabeler,
            user_ctx,
            sample_weight,
            leaf_targets,
            pool,
        )?;
        fitted.group_provenance = plan.group_provenance().cloned();
        Ok(fitted)
    }
}

#[derive(Clone, Debug)]
struct HistCustomBundleMeta {
    group_slot_start: usize,
    group_slot_len: usize,
    eb_to_rel_slot_bin: AlignedVec<u32, 64>,
}

#[derive(Clone, Copy, Debug, Default)]
struct HistBuildNode {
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
struct HistDfsFrame {
    node_id: usize,
    range: NodeRange,
    hist_slot: Option<usize>,
    depth: u32,
}

#[derive(Clone, Copy, Debug)]
struct HistBfsEntry {
    build_id: usize,
    parent_bfs: u32,
    depth: u32,
}

#[derive(Clone, Copy, Debug)]
struct HistCustomCandidate {
    feature: u32,
    score: f64,
    is_categorical: bool,
    threshold_bin: u16,
    default_left: bool,
    missing_bin: Option<u16>,
    cat_words: u16,
}

fn is_better_hist_candidate(
    cand: &HistCustomCandidate,
    cand_bs: &[u64],
    best: &HistCustomCandidate,
    best_bs: &[u64],
) -> bool {
    if cand.score != best.score {
        return cand.score > best.score;
    }
    if cand.feature != best.feature {
        return cand.feature < best.feature;
    }
    if cand.is_categorical != best.is_categorical {
        return !cand.is_categorical;
    }
    if cand.is_categorical {
        for (&a, &b) in cand_bs.iter().zip(best_bs.iter()) {
            if a != b {
                return a < b;
            }
        }
        if cand_bs.len() != best_bs.len() {
            return cand_bs.len() < best_bs.len();
        }
    } else if cand.threshold_bin != best.threshold_bin {
        return cand.threshold_bin < best.threshold_bin;
    }
    cand.default_left && !best.default_left
}

struct PreparedHistCustomContext<'a> {
    builder: HistogramCustomForestBuilder,
    dataset: &'a QuantizedDataset,
    mappers: &'a BinMappers,
    layout: LeafHistLayout,
    bundle_metas: Vec<HistCustomBundleMeta>,
    non_trivial_features: Vec<u32>,
    mtry: usize,
    max_depth: u32,
    n_draw: usize,
    max_struct_len: usize,
    max_est_len: usize,
    p_1: usize,
    p_2: usize,
    sampling: Option<PreparedSamplingContext>,
    use_subtraction: bool,
    use_full_slot_scan: bool,
    y_bar_0: f64,
    base_gh: Option<Vec<GradHess>>,
    base_gh_f64: Option<Vec<GradHessF64>>,
    leaf_targets_f64: Option<Vec<f64>>,
    weights_f64: Option<Vec<f64>>,
    max_leaves: usize,
    max_nodes: usize,
    max_feature_bins: usize,
    max_cat_words: usize,
    cat_words_cap: usize,
}

impl<'a> PreparedHistCustomContext<'a> {
    #[allow(clippy::too_many_arguments)]
    fn try_new_sampled<L: NodeRelabeler<Ctx>, Ctx: Sync>(
        builder: HistogramCustomForestBuilder,
        dataset: &'a QuantizedDataset,
        mappers: &'a BinMappers,
        sample_weight: Option<WeightSlice<'_>>,
        sampling_strategy: Option<&SamplingStrategy>,
        leaf_targets: Option<&[f64]>,
        pool: &ThreadPool,
    ) -> Result<Self> {
        builder.validate()?;
        validate_dataset_and_mappers(dataset, mappers)?;
        let n_rows = dataset.n_rows();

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

        Self::finish_prepare::<L, Ctx>(
            builder,
            dataset,
            mappers,
            sample_weight,
            leaf_targets,
            n_draw,
            max_struct_len,
            max_est_len,
            p_1,
            p_2,
            Some(sampling),
            pool,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn try_new_external_splits<L: NodeRelabeler<Ctx>, Ctx: Sync>(
        builder: HistogramCustomForestBuilder,
        dataset: &'a QuantizedDataset,
        mappers: &'a BinMappers,
        sample_splits: &[TreeSampleSplit<'_>],
        sample_weight: Option<WeightSlice<'_>>,
        leaf_targets: Option<&[f64]>,
        pool: &ThreadPool,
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

        Self::finish_prepare::<L, Ctx>(
            builder,
            dataset,
            mappers,
            sample_weight,
            leaf_targets,
            max_struct_len,
            max_struct_len,
            max_est_len,
            0,
            0,
            None,
            pool,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_prepare<L: NodeRelabeler<Ctx>, Ctx: Sync>(
        builder: HistogramCustomForestBuilder,
        dataset: &'a QuantizedDataset,
        mappers: &'a BinMappers,
        sample_weight: Option<WeightSlice<'_>>,
        leaf_targets: Option<&[f64]>,
        n_draw: usize,
        max_struct_len: usize,
        max_est_len: usize,
        p_1: usize,
        p_2: usize,
        sampling: Option<PreparedSamplingContext>,
        pool: &ThreadPool,
    ) -> Result<Self> {
        let n_rows = dataset.n_rows();
        let n_features = dataset.n_features();

        if L::__IS_IDENTITY && leaf_targets.is_none() {
            return Err(ArborError::InvalidConfig {
                field: "leaf_targets",
                reason: "IdentityRelabeler requires leaf_targets = Some(&[f64])".to_string(),
            });
        }

        let (y_bar_0, base_gh, base_gh_f64, leaf_targets_f64, weights_f64) = if L::__IS_IDENTITY {
            let yt = leaf_targets.expect("checked above");
            let prep = prepare_regression_targets(
                FloatSlice::from_f64(yt),
                sample_weight,
                n_rows,
                builder.grad_hess_precision,
                builder.determinism.deterministic_row_block_size,
                pool,
            )?;
            let (b32, b64) = match prep.base_gh {
                PreparedGradHess::F32(v) => (Some(v), None),
                PreparedGradHess::F64(v) => (None, Some(v)),
            };
            (
                prep.y_bar_0,
                b32,
                b64,
                Some(prep.targets_f64),
                prep.weights_f64,
            )
        } else {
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
            let (lt, mean) = match leaf_targets {
                Some(yt) => {
                    let slice = FloatSlice::from_f64(yt);
                    validate_l2_targets_slice(slice, n_rows)?;
                    let m = weighted_mean_f64_deterministic(
                        slice,
                        sample_weight,
                        builder.determinism.deterministic_row_block_size,
                        pool,
                    )?;
                    let mut v = Vec::with_capacity(n_rows);
                    for &y in yt {
                        v.push(canonicalize_f64(y));
                    }
                    (Some(v), m)
                }
                None => (None, 0.0),
            };
            (mean, None, None, lt, weights_f64)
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
        let depth_cap = 1usize.checked_shl(max_depth.min(62)).unwrap_or(usize::MAX);
        let sample_cap = (max_struct_len / (builder.min_samples_leaf as usize).max(1)).max(1);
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

        let use_full_slot_scan =
            !non_trivial_features.is_empty() && mtry >= non_trivial_features.len();
        // STRICT SUBTRACTION GUARD: parent-minus-child histogram subtraction is strictly disabled
        // unless `L::IS_NODE_INVARIANT == true` AND all non-trivial features are scanned per node.
        let use_subtraction = L::IS_NODE_INVARIANT && use_full_slot_scan;

        Ok(Self {
            builder,
            dataset,
            mappers,
            layout,
            bundle_metas,
            non_trivial_features,
            mtry,
            max_depth,
            n_draw,
            max_struct_len: max_struct_len.max(1),
            max_est_len,
            p_1,
            p_2,
            sampling,
            use_subtraction,
            use_full_slot_scan,
            y_bar_0,
            base_gh,
            base_gh_f64,
            leaf_targets_f64,
            weights_f64,
            max_leaves,
            max_nodes,
            max_feature_bins,
            max_cat_words,
            cat_words_cap,
        })
    }
}

struct HistCustomWorkerWorkspace<RS, LS> {
    rule_scratch: RS,
    relabel_scratch: LS,
    indices: DoubleIndexBuf,
    ordered_grads: Option<OrderedGradBuf>,
    ordered_grads_f64: Option<OrderedGradBufF64>,
    partition: DataPartition,
    bag_counts: Vec<u32>,
    sampling_scratch: Option<SamplingScratch>,
    actual_est_len: usize,
    feat_perm: Vec<u32>,
    // Pre-allocated node relabeling buffers.
    node_weights: Vec<f64>,
    pseudo_targets: Vec<f64>,
    // Optional per-row cached invariant `(grad, hess)` for custom `IS_NODE_INVARIANT == true`
    // non-identity relabelers.
    row_gh_cache_f32: Vec<GradHess>,
    row_gh_cache_f64: Vec<GradHessF64>,
    // Histogram storage.
    hist_pool: Option<HistogramPool>,
    single_bins: Vec<HistBin>,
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
    compiled_leaf_ranges: Vec<(usize, usize)>,
    compiled_tree_mdi: Vec<f64>,
    compiled_num_leaves: u32,
    // Honesty buffers.
    pool_p1: Vec<u32>,
    pool_p2: Vec<u32>,
    est_indices: Vec<u32>,
    est_leaf_ids: Vec<u32>,
    est_count: Vec<u32>,
    est_sum_grad: Vec<f64>,
    est_sum_hess: Vec<f64>,
    build_to_bfs_leaf: Vec<u32>,
}

impl<RS, LS> HistCustomWorkerWorkspace<RS, LS> {
    fn try_new<L: NodeRelabeler<Ctx>, Ctx: Sync>(
        ctx: &PreparedHistCustomContext<'_>,
        rule_scratch: RS,
        relabel_scratch: LS,
    ) -> Result<Self> {
        let n_rows = ctx.dataset.n_rows();
        let index_cap = n_rows.max(ctx.max_struct_len);
        let is_honest = ctx.max_est_len > 0;

        let indices = DoubleIndexBuf::try_new(index_cap)?;
        let (ordered_grads, ordered_grads_f64) = match ctx.builder.grad_hess_precision {
            GradHessPrecision::F32 => (Some(OrderedGradBuf::try_new(index_cap)?), None),
            GradHessPrecision::F64 => (None, Some(OrderedGradBufF64::try_new(index_cap)?)),
        };
        let partition = DataPartition::try_new(index_cap, 1)?;

        let slot_cap = if ctx.use_subtraction {
            compute_subtraction_slot_cap(ctx.max_depth, ctx.max_struct_len)
        } else if ctx.use_full_slot_scan {
            1
        } else {
            0
        };
        let hist_pool = if slot_cap > 0 {
            Some(HistogramPool::try_new(
                slot_cap,
                ctx.layout.total_padded_bins(),
            )?)
        } else {
            None
        };
        let mut free_slots = Vec::with_capacity(slot_cap);
        for s in (0..slot_cap).rev() {
            free_slots.push(s);
        }

        let (single_bins, single_counts) = if !ctx.use_full_slot_scan {
            (
                vec![HistBin::zero(); ctx.max_feature_bins],
                vec![0u32; ctx.max_feature_bins],
            )
        } else {
            (Vec::new(), Vec::new())
        };

        let sampling_scratch = ctx
            .sampling
            .as_ref()
            .filter(|s| !s.is_default_uniform_unpaired())
            .map(SamplingScratch::new);

        let need_relabel_bufs = !L::__IS_IDENTITY;
        let need_row_cache = L::IS_NODE_INVARIANT && !L::__IS_IDENTITY;
        let (row_gh_cache_f32, row_gh_cache_f64) = if need_row_cache {
            match ctx.builder.grad_hess_precision {
                GradHessPrecision::F32 => (vec![GradHess::new(0.0, 0.0); n_rows], Vec::new()),
                GradHessPrecision::F64 => (Vec::new(), vec![GradHessF64::new(0.0, 0.0); n_rows]),
            }
        } else {
            (Vec::new(), Vec::new())
        };

        Ok(Self {
            rule_scratch,
            relabel_scratch,
            indices,
            ordered_grads,
            ordered_grads_f64,
            partition,
            bag_counts: vec![0u32; n_rows],
            sampling_scratch,
            actual_est_len: ctx.max_est_len,
            feat_perm: ctx.non_trivial_features.clone(),
            node_weights: if need_relabel_bufs {
                vec![1.0_f64; ctx.max_struct_len]
            } else {
                Vec::new()
            },
            pseudo_targets: if need_relabel_bufs {
                vec![0.0_f64; ctx.max_struct_len]
            } else {
                Vec::new()
            },
            row_gh_cache_f32,
            row_gh_cache_f64,
            hist_pool,
            single_bins,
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
            compiled_leaf_ranges: if !is_honest && ctx.builder.leaf_membership {
                Vec::with_capacity(ctx.max_leaves)
            } else {
                Vec::new()
            },
            compiled_tree_mdi: vec![0.0_f64; ctx.dataset.n_features()],
            compiled_num_leaves: 0,
            pool_p1: vec![0u32; ctx.p_1],
            pool_p2: vec![0u32; ctx.p_2],
            est_indices: vec![0u32; ctx.max_est_len],
            est_leaf_ids: vec![0u32; ctx.max_est_len],
            est_count: if is_honest {
                vec![0u32; ctx.max_nodes]
            } else {
                Vec::new()
            },
            est_sum_grad: if is_honest {
                vec![0.0_f64; ctx.max_nodes]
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

type HistCustomErrSlot<RE, LE> = Mutex<Option<HistogramCustomFitError<RE, LE>>>;
type IndexedHistCustomErrSlot<RE, LE> = Mutex<Option<(usize, HistogramCustomFitError<RE, LE>)>>;

struct HistCustomBuiltSlot {
    flat_tree: FlatTree,
    tree_mdi: Vec<f64>,
    leaf_membership: Option<TreeLeafMembership>,
}

fn fit_hist_custom_internal<Ctx: Sync, R: HistogramSplitRule<Ctx>, L: NodeRelabeler<Ctx>>(
    prepared: &PreparedHistCustomContext<'_>,
    external_splits: Option<&[TreeSampleSplit<'_>]>,
    rule: &R,
    relabeler: &L,
    user_ctx: &Ctx,
    pool: &ThreadPool,
) -> core::result::Result<FittedHistogramCustomForest, HistogramCustomFitError<R::Error, L::Error>>
{
    let n_trees = prepared.builder.n_trees as usize;
    let n_rows = prepared.dataset.n_rows();
    let n_cols = prepared.dataset.n_features();
    let master_rng = Xoshiro256PlusPlus::from_seed(prepared.builder.determinism.seed);
    let serial_pool = ThreadPool::new(1)?;

    let n_workers = pool.num_threads().min(n_trees).max(1);
    let mut init_err: Option<HistogramCustomFitError<R::Error, L::Error>> = None;
    let mut workers = PerThreadScratch::try_new_with(pool.num_threads().max(1), |tid| {
        if tid >= n_workers || init_err.is_some() {
            return None;
        }
        let rs = match rule.make_scratch(prepared.max_feature_bins) {
            Ok(s) => s,
            Err(e) => {
                init_err = Some(HistogramCustomFitError::Rule(e));
                return None;
            }
        };
        let ls = match relabeler.make_scratch(prepared.max_struct_len) {
            Ok(s) => s,
            Err(e) => {
                init_err = Some(HistogramCustomFitError::Relabeler(e));
                return None;
            }
        };
        match HistCustomWorkerWorkspace::try_new::<L, Ctx>(prepared, rs, ls) {
            Ok(ws) => Some(ws),
            Err(e) => {
                init_err = Some(HistogramCustomFitError::Arbor(e));
                None
            }
        }
    })?;
    if let Some(err) = init_err {
        return Err(err);
    }

    let result_slots: Vec<Mutex<Option<HistCustomBuiltSlot>>> =
        (0..n_trees).map(|_| Mutex::new(None)).collect();
    let err_slots: Vec<HistCustomErrSlot<R::Error, L::Error>> =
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
            match build_hist_custom_tree_into_ws(
                prepared,
                t,
                ext_split,
                rule,
                relabeler,
                user_ctx,
                &master_rng,
                ws,
                &serial_pool,
            )
            .and_then(|()| {
                materialize_hist_custom_slot(prepared, ws).map_err(HistogramCustomFitError::Arbor)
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
            return Err(HistogramCustomFitError::Arbor(ArborError::InvalidData {
                context: "HistogramCustomForestBuilder",
                reason: format!("missing built custom tree slot {t}"),
            }));
        };
        flat_trees.push(slot.flat_tree);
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

    let ensemble =
        TreeEnsemble::try_new(n_cols, vec![0.0_f64], PostTransform::Identity, flat_trees)?;
    let leaf_membership = if prepared.builder.leaf_membership {
        Some(ForestLeafMembership::from_trees(n_rows, tree_memberships))
    } else {
        None
    };

    Ok(FittedHistogramCustomForest {
        builder: prepared.builder,
        ensemble,
        bin_mappers: prepared.mappers.clone(),
        feature_importances: mdi,
        leaf_membership,
        group_provenance: prepared
            .sampling
            .as_ref()
            .and_then(|s| s.provenance().cloned()),
    })
}

/// Builds a single custom histogram tree `tree_idx` into `ws` with **zero heap allocations**.
#[allow(clippy::too_many_arguments)]
fn build_hist_custom_tree_into_ws<Ctx: Sync, R: HistogramSplitRule<Ctx>, L: NodeRelabeler<Ctx>>(
    ctx: &PreparedHistCustomContext<'_>,
    tree_idx: usize,
    external_split: Option<TreeSampleSplit<'_>>,
    rule: &R,
    relabeler: &L,
    user_ctx: &Ctx,
    master_rng: &Xoshiro256PlusPlus,
    ws: &mut HistCustomWorkerWorkspace<R::Scratch, L::Scratch>,
    serial_pool: &ThreadPool,
) -> core::result::Result<(), HistogramCustomFitError<R::Error, L::Error>> {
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
            return Err(HistogramCustomFitError::Arbor(ArborError::InvalidData {
                context: "build_hist_custom_tree_into_ws",
                reason: "missing sampling context".to_string(),
            }));
        };
        is_honest = ctx.builder.honesty.is_some();
        if !sampling.is_default_uniform_unpaired() {
            let Some(samp_scratch) = ws.sampling_scratch.as_mut() else {
                return Err(HistogramCustomFitError::Arbor(ArborError::InvalidData {
                    context: "build_hist_custom_tree_into_ws",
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
            // Preserve exact built-in Uniform PRNG consumption for 0-ULP parity with Histogram RF.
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

    let root_range = NodeRange::new(0, actual_struct_len);

    // 2. Reset transient buffers.
    ws.build_nodes.clear();
    ws.build_quant_cat_bitsets.clear();
    ws.dfs_stack.clear();
    ws.compiled_nodes.clear();
    ws.compiled_stats.clear();
    ws.compiled_raw_cat_bitsets.clear();
    ws.compiled_leaf_ranges.clear();
    ws.compiled_tree_mdi.fill(0.0);
    ws.compiled_num_leaves = 0;

    if ctx.use_subtraction {
        let slot_cap = compute_subtraction_slot_cap(ctx.max_depth, ctx.max_struct_len);
        ws.reset_free_slots(slot_cap);
    }

    // 3. Compute exact root sample weight & leaf target stats (plus invariant root relabeling
    //    if `L::IS_NODE_INVARIANT && !L::__IS_IDENTITY`).
    let root_rows = &ws.indices.active()[root_range.as_range()];
    let (root_sum_grad, root_sum_hess, root_relabel_ok) = if L::__IS_IDENTITY {
        let (sg, sh) = sum_base_gh(ctx, root_rows)?;
        (sg, sh, true)
    } else {
        let mut sw = 0.0_f64;
        match ctx.weights_f64.as_deref() {
            Some(w_slice) => {
                for &r in root_rows {
                    sw += w_slice[r as usize];
                }
            }
            None => {
                sw = actual_struct_len as f64;
            }
        }
        let leaf_sg = match ctx.leaf_targets_f64.as_deref() {
            Some(yt) => {
                let mut sg = 0.0_f64;
                for &r in root_rows {
                    let ru = r as usize;
                    let w = ctx.weights_f64.as_deref().map_or(1.0_f64, |ws| ws[ru]);
                    sg += w * (yt[ru] - ctx.y_bar_0);
                }
                sg
            }
            None => 0.0,
        };
        if L::IS_NODE_INVARIANT {
            // Custom invariant relabeler: invoke ONCE at root to populate per-row cache.
            let ok = populate_invariant_row_cache_err::<Ctx, R::Error, L>(
                ctx, ws, tree_idx, root_range, sw, relabeler, user_ctx,
            )?;
            (leaf_sg, sw, ok)
        } else {
            (leaf_sg, sw, true)
        }
    };

    ws.build_nodes.push(HistBuildNode {
        is_leaf: true,
        sum_grad: root_sum_grad,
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
                return Err(HistogramCustomFitError::Arbor(ArborError::InvalidData {
                    context: "build_hist_custom_tree_into_ws",
                    reason: "histogram slot pool empty at root".to_string(),
                }));
            };
            let (sg, sh) = if L::__IS_IDENTITY {
                (root_sum_grad, root_sum_hess)
            } else {
                sum_cached_gh(ctx, ws, root_range)
            };
            build_invariant_full_slot_hist::<L, Ctx, R::Scratch, L::Scratch>(
                ctx,
                ws,
                root_range,
                sg,
                sh,
                slot,
                serial_pool,
            )?;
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

            // Step A: Obtain node-level `(sum_grad, sum_hess)` and (if `!L::IS_NODE_INVARIANT`)
            // invoke `relabeler.relabel_node` to pack per-node `ordered_grads[_f64]`.
            let (eval_sum_grad, eval_sum_hess) = if L::__IS_IDENTITY {
                (
                    ws.build_nodes[node_id].sum_grad,
                    ws.build_nodes[node_id].sum_hess,
                )
            } else if L::IS_NODE_INVARIANT {
                sum_cached_gh(ctx, ws, range)
            } else {
                // Non-invariant NodeRelabeler: ALWAYS relabel this node directly!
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
                        &mut ws.pseudo_targets[..len],
                        &mut ws.relabel_scratch,
                    )
                    .map_err(HistogramCustomFitError::Relabeler)?;
                if !keep_going {
                    if let Some(slot) = frame.hist_slot {
                        ws.free_slots.push(slot);
                    }
                    continue;
                }
                pack_relabeled_ordered_grads(ctx, ws, len)?
            };

            // Step B: Invoke `HistogramSplitRule::prepare_node`.
            let rule_continue = {
                let hist_node_ctx = HistogramNodeContext {
                    tree_idx,
                    depth,
                    structure_rows: &ws.indices.active()[range.as_range()],
                    sum_grad: eval_sum_grad,
                    sum_hess: eval_sum_hess,
                    root_weight: root_sum_hess,
                    inv_root_weight: inv_w_root,
                    min_samples_leaf: ctx.builder.min_samples_leaf,
                    min_split_score: ctx.builder.min_split_score,
                };
                rule.prepare_node(&hist_node_ctx, user_ctx, &mut ws.rule_scratch)
                    .map_err(HistogramCustomFitError::Rule)?
            };
            if !rule_continue {
                if let Some(slot) = frame.hist_slot {
                    ws.free_slots.push(slot);
                }
                continue;
            }

            // Step C: Build & score feature histograms.
            let best_opt = if ctx.use_subtraction {
                let Some(slot) = frame.hist_slot else {
                    return Err(HistogramCustomFitError::Arbor(ArborError::InvalidData {
                        context: "build_hist_custom_tree_into_ws",
                        reason: "missing histogram slot in subtraction mode".to_string(),
                    }));
                };
                score_full_slot_features_err::<Ctx, R, L::Scratch, L::Error>(
                    ctx,
                    ws,
                    slot,
                    tree_idx,
                    depth,
                    range,
                    eval_sum_grad,
                    eval_sum_hess,
                    root_sum_hess,
                    inv_w_root,
                    rule,
                    user_ctx,
                )?
            } else if ctx.use_full_slot_scan {
                // Non-invariant full-feature scan (subtraction strictly bypassed!):
                // Build all execution groups (including EFB bundles) directly into slot 0
                // from the freshly relabeled `ordered_grads[_f64]`.
                build_relabeled_full_slot_hist(ctx, ws, range, eval_sum_grad, eval_sum_hess, 0)?;
                score_full_slot_features_err::<Ctx, R, L::Scratch, L::Error>(
                    ctx,
                    ws,
                    0,
                    tree_idx,
                    depth,
                    range,
                    eval_sum_grad,
                    eval_sum_hess,
                    root_sum_hess,
                    inv_w_root,
                    rule,
                    user_ctx,
                )?
            } else {
                // Subsampled `mtry < n_nt` single-slot lazy Fisher-Yates path.
                score_mtry_single_slot_features::<Ctx, R, L>(
                    ctx,
                    ws,
                    tree_idx,
                    depth,
                    range,
                    eval_sum_grad,
                    eval_sum_hess,
                    root_sum_hess,
                    inv_w_root,
                    rule,
                    user_ctx,
                    &mut tree_rng,
                    serial_pool,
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
                    HistogramCustomFitError::Arbor(ArborError::InvalidData {
                        context: "build_hist_custom_tree_into_ws",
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
                return Err(HistogramCustomFitError::Arbor(ArborError::InvalidData {
                    context: "build_hist_custom_tree_into_ws",
                    reason: format!(
                        "node count {} exceeded max_nodes {}",
                        right_id + 1,
                        ctx.max_nodes
                    ),
                }));
            }
            let child_depth = depth + 1;

            let (lg, lw) = compute_child_leaf_stats::<L, Ctx>(ctx, ws, left_range)?;
            let (rg, rw) = compute_child_leaf_stats::<L, Ctx>(ctx, ws, right_range)?;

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
                sum_grad: lg,
                sum_hess: lw,
                sample_count: left_range.len as u32,
                range_start: left_range.start,
                range_len: left_range.len,
                ..HistBuildNode::default()
            });
            ws.build_nodes.push(HistBuildNode {
                is_leaf: true,
                sum_grad: rg,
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
                    let (sg, sh) = if L::__IS_IDENTITY {
                        (lg, lw)
                    } else {
                        sum_cached_gh(ctx, ws, left_range)
                    };
                    build_invariant_full_slot_hist::<L, Ctx, R::Scratch, L::Scratch>(
                        ctx,
                        ws,
                        left_range,
                        sg,
                        sh,
                        parent_slot,
                        serial_pool,
                    )?;
                    ws.dfs_stack.push(HistDfsFrame {
                        node_id: left_id,
                        range: left_range,
                        hist_slot: Some(parent_slot),
                        depth: child_depth,
                    });
                } else if !can_left && can_right {
                    let (sg, sh) = if L::__IS_IDENTITY {
                        (rg, rw)
                    } else {
                        sum_cached_gh(ctx, ws, right_range)
                    };
                    build_invariant_full_slot_hist::<L, Ctx, R::Scratch, L::Scratch>(
                        ctx,
                        ws,
                        right_range,
                        sg,
                        sh,
                        parent_slot,
                        serial_pool,
                    )?;
                    ws.dfs_stack.push(HistDfsFrame {
                        node_id: right_id,
                        range: right_range,
                        hist_slot: Some(parent_slot),
                        depth: child_depth,
                    });
                } else {
                    // Both children splittable: smaller-child build + guarded parent-minus-child subtraction!
                    let (small_id, small_range, large_id, large_range) =
                        if left_range.len <= right_range.len {
                            (left_id, left_range, right_id, right_range)
                        } else {
                            (right_id, right_range, left_id, left_range)
                        };
                    let Some(small_slot) = ws.free_slots.pop() else {
                        return Err(HistogramCustomFitError::Arbor(ArborError::InvalidData {
                            context: "build_hist_custom_tree_into_ws",
                            reason: "histogram slot pool exhausted during smaller-first DFS"
                                .to_string(),
                        }));
                    };
                    let (sm_g, sm_h) = if L::__IS_IDENTITY {
                        (
                            ws.build_nodes[small_id].sum_grad,
                            ws.build_nodes[small_id].sum_hess,
                        )
                    } else {
                        sum_cached_gh(ctx, ws, small_range)
                    };
                    build_invariant_full_slot_hist::<L, Ctx, R::Scratch, L::Scratch>(
                        ctx,
                        ws,
                        small_range,
                        sm_g,
                        sm_h,
                        small_slot,
                        serial_pool,
                    )?;
                    let status = subtract_hist_slot_in_place(ws, parent_slot, small_slot)?;
                    if status == SubtractionStatus::NeedsRecompute {
                        let (lg_g, lg_h) = if L::__IS_IDENTITY {
                            (
                                ws.build_nodes[large_id].sum_grad,
                                ws.build_nodes[large_id].sum_hess,
                            )
                        } else {
                            sum_cached_gh(ctx, ws, large_range)
                        };
                        build_invariant_full_slot_hist::<L, Ctx, R::Scratch, L::Scratch>(
                            ctx,
                            ws,
                            large_range,
                            lg_g,
                            lg_h,
                            parent_slot,
                            serial_pool,
                        )?;
                    }
                    // Push larger first so smaller pops first (bounds stack depth to O(log N)).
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

    // 4. Phase 2: Honest estimation & bottom-up empty-I_2-leaf pruning.
    let honest_zero_weight_root = if is_honest {
        phase2_hist_custom_honest_prune(ctx, ws)?
    } else {
        false
    };

    // 5. Phase 3: Compile DFS `build_nodes` into BFS `TreeNode`s & `TreeNodeStat`s.
    compile_hist_custom_to_bfs(ctx, ws, is_honest, honest_zero_weight_root)?;
    Ok(())
}

fn sum_base_gh(ctx: &PreparedHistCustomContext<'_>, indices: &[u32]) -> Result<(f64, f64)> {
    match ctx.builder.grad_hess_precision {
        GradHessPrecision::F32 => {
            let Some(base) = ctx.base_gh.as_deref() else {
                return Err(ArborError::InvalidData {
                    context: "sum_base_gh",
                    reason: "missing F32 base_gh".to_string(),
                });
            };
            let mut sg = 0.0_f64;
            let mut sh = 0.0_f64;
            for &r in indices {
                let gh = base[r as usize];
                sg += f64::from(gh.grad);
                sh += f64::from(gh.hess);
            }
            Ok((sg, sh))
        }
        GradHessPrecision::F64 => {
            let Some(base) = ctx.base_gh_f64.as_deref() else {
                return Err(ArborError::InvalidData {
                    context: "sum_base_gh",
                    reason: "missing F64 base_gh".to_string(),
                });
            };
            let mut sg = 0.0_f64;
            let mut sh = 0.0_f64;
            for &r in indices {
                let gh = base[r as usize];
                sg += gh.grad;
                sh += gh.hess;
            }
            Ok((sg, sh))
        }
    }
}

fn compute_child_leaf_stats<L: NodeRelabeler<Ctx>, Ctx: Sync>(
    ctx: &PreparedHistCustomContext<'_>,
    ws: &HistCustomWorkerWorkspace<impl Send, impl Send>,
    range: NodeRange,
) -> Result<(f64, f64)> {
    let rows = &ws.indices.active()[range.as_range()];
    if L::__IS_IDENTITY {
        return sum_base_gh(ctx, rows);
    }
    let mut sw = 0.0_f64;
    let mut sg = 0.0_f64;
    match (ctx.leaf_targets_f64.as_deref(), ctx.weights_f64.as_deref()) {
        (Some(yt), Some(w_slice)) => {
            for &r in rows {
                let ru = r as usize;
                let w = w_slice[ru];
                sw += w;
                sg += w * (yt[ru] - ctx.y_bar_0);
            }
        }
        (Some(yt), None) => {
            sw = rows.len() as f64;
            for &r in rows {
                sg += yt[r as usize] - ctx.y_bar_0;
            }
        }
        (None, Some(w_slice)) => {
            for &r in rows {
                sw += w_slice[r as usize];
            }
        }
        (None, None) => {
            sw = rows.len() as f64;
        }
    }
    Ok((sg, sw))
}

fn populate_invariant_row_cache_err<Ctx: Sync, RE, L: NodeRelabeler<Ctx>>(
    ctx: &PreparedHistCustomContext<'_>,
    ws: &mut HistCustomWorkerWorkspace<impl Send, L::Scratch>,
    tree_idx: usize,
    root_range: NodeRange,
    root_w: f64,
    relabeler: &L,
    user_ctx: &Ctx,
) -> core::result::Result<bool, HistogramCustomFitError<RE, L::Error>> {
    let len = root_range.len;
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
            &mut ws.pseudo_targets[..len],
            &mut ws.relabel_scratch,
        )
        .map_err(HistogramCustomFitError::Relabeler)?;
    if !ok {
        return Ok(false);
    }
    match ctx.builder.grad_hess_precision {
        GradHessPrecision::F32 => {
            for i in 0..len {
                let z = ws.pseudo_targets[i];
                if !z.is_finite() {
                    return Err(HistogramCustomFitError::Arbor(ArborError::InvalidFloat {
                        context: "NodeRelabeler::relabel_node",
                        index: i,
                        value: z,
                    }));
                }
                let r = active_slice[i] as usize;
                let w = ws.node_weights[i];
                ws.row_gh_cache_f32[r] = GradHess::new((w * z) as f32, w as f32);
            }
        }
        GradHessPrecision::F64 => {
            for i in 0..len {
                let z = ws.pseudo_targets[i];
                if !z.is_finite() {
                    return Err(HistogramCustomFitError::Arbor(ArborError::InvalidFloat {
                        context: "NodeRelabeler::relabel_node",
                        index: i,
                        value: z,
                    }));
                }
                let r = active_slice[i] as usize;
                let w = ws.node_weights[i];
                ws.row_gh_cache_f64[r] = GradHessF64::new(w * z, w);
            }
        }
    }
    Ok(true)
}

fn sum_cached_gh<RS, LS>(
    ctx: &PreparedHistCustomContext<'_>,
    ws: &HistCustomWorkerWorkspace<RS, LS>,
    range: NodeRange,
) -> (f64, f64) {
    let rows = &ws.indices.active()[range.as_range()];
    let mut sg = 0.0_f64;
    let mut sh = 0.0_f64;
    match ctx.builder.grad_hess_precision {
        GradHessPrecision::F32 => {
            for &r in rows {
                let gh = ws.row_gh_cache_f32[r as usize];
                sg += f64::from(gh.grad);
                sh += f64::from(gh.hess);
            }
        }
        GradHessPrecision::F64 => {
            for &r in rows {
                let gh = ws.row_gh_cache_f64[r as usize];
                sg += gh.grad;
                sh += gh.hess;
            }
        }
    }
    (sg, sh)
}

fn pack_relabeled_ordered_grads<RS, LS>(
    ctx: &PreparedHistCustomContext<'_>,
    ws: &mut HistCustomWorkerWorkspace<RS, LS>,
    len: usize,
) -> Result<(f64, f64)> {
    let mut sg = 0.0_f64;
    let mut sh = 0.0_f64;
    match ctx.builder.grad_hess_precision {
        GradHessPrecision::F32 => {
            let Some(og) = ws.ordered_grads.as_mut() else {
                return Err(ArborError::InvalidData {
                    context: "pack_relabeled_ordered_grads",
                    reason: "missing F32 OrderedGradBuf".to_string(),
                });
            };
            let dst = &mut og.as_mut_slice()[..len];
            for i in 0..len {
                let z = ws.pseudo_targets[i];
                if !z.is_finite() {
                    return Err(ArborError::InvalidFloat {
                        context: "NodeRelabeler::relabel_node",
                        index: i,
                        value: z,
                    });
                }
                let w = ws.node_weights[i];
                let g32 = (w * z) as f32;
                let h32 = w as f32;
                dst[i] = GradHess::new(g32, h32);
                sg += f64::from(g32);
                sh += f64::from(h32);
            }
        }
        GradHessPrecision::F64 => {
            let Some(og) = ws.ordered_grads_f64.as_mut() else {
                return Err(ArborError::InvalidData {
                    context: "pack_relabeled_ordered_grads",
                    reason: "missing F64 OrderedGradBufF64".to_string(),
                });
            };
            let dst = &mut og.as_mut_slice()[..len];
            for i in 0..len {
                let z = ws.pseudo_targets[i];
                if !z.is_finite() {
                    return Err(ArborError::InvalidFloat {
                        context: "NodeRelabeler::relabel_node",
                        index: i,
                        value: z,
                    });
                }
                let w = ws.node_weights[i];
                let g = w * z;
                dst[i] = GradHessF64::new(g, w);
                sg += g;
                sh += w;
            }
        }
    }
    Ok((sg, sh))
}

#[derive(Clone, Copy)]
enum OrderedGradSlice<'a> {
    F32(&'a [GradHess]),
    F64(&'a [GradHessF64]),
}

fn gather_invariant_ordered_grads<L: NodeRelabeler<Ctx>, Ctx: Sync, RS, LS>(
    ctx: &PreparedHistCustomContext<'_>,
    ws: &mut HistCustomWorkerWorkspace<RS, LS>,
    range: NodeRange,
    serial_pool: &ThreadPool,
) -> Result<()> {
    let active = &ws.indices.active()[range.as_range()];
    match ctx.builder.grad_hess_precision {
        GradHessPrecision::F32 => {
            let base: &[GradHess] = if L::__IS_IDENTITY {
                ctx.base_gh
                    .as_deref()
                    .ok_or_else(|| ArborError::InvalidData {
                        context: "gather_invariant_ordered_grads",
                        reason: "missing F32 base_gh".to_string(),
                    })?
            } else {
                &ws.row_gh_cache_f32
            };
            let og = ws
                .ordered_grads
                .as_mut()
                .ok_or_else(|| ArborError::InvalidData {
                    context: "gather_invariant_ordered_grads",
                    reason: "missing F32 OrderedGradBuf".to_string(),
                })?;
            let _ = gather_ordered_grads(og, base, active, serial_pool)?;
        }
        GradHessPrecision::F64 => {
            let base: &[GradHessF64] = if L::__IS_IDENTITY {
                ctx.base_gh_f64
                    .as_deref()
                    .ok_or_else(|| ArborError::InvalidData {
                        context: "gather_invariant_ordered_grads",
                        reason: "missing F64 base_gh".to_string(),
                    })?
            } else {
                &ws.row_gh_cache_f64
            };
            let og = ws
                .ordered_grads_f64
                .as_mut()
                .ok_or_else(|| ArborError::InvalidData {
                    context: "gather_invariant_ordered_grads",
                    reason: "missing F64 OrderedGradBufF64".to_string(),
                })?;
            let _ = gather_ordered_grads_f64(og, base, active, serial_pool)?;
        }
    }
    Ok(())
}

fn build_invariant_full_slot_hist<L: NodeRelabeler<Ctx>, Ctx: Sync, RS, LS>(
    ctx: &PreparedHistCustomContext<'_>,
    ws: &mut HistCustomWorkerWorkspace<RS, LS>,
    range: NodeRange,
    sum_grad: f64,
    sum_hess: f64,
    slot: usize,
    serial_pool: &ThreadPool,
) -> Result<()> {
    gather_invariant_ordered_grads::<L, Ctx, RS, LS>(ctx, ws, range, serial_pool)?;
    build_relabeled_full_slot_hist(ctx, ws, range, sum_grad, sum_hess, slot)
}

fn build_relabeled_full_slot_hist<RS, LS>(
    ctx: &PreparedHistCustomContext<'_>,
    ws: &mut HistCustomWorkerWorkspace<RS, LS>,
    range: NodeRange,
    sum_grad: f64,
    sum_hess: f64,
    slot: usize,
) -> Result<()> {
    let active = &ws.indices.active()[range.as_range()];
    let leaf_total = HistBin { sum_grad, sum_hess };
    let ordered = match ctx.builder.grad_hess_precision {
        GradHessPrecision::F32 => OrderedGradSlice::F32(
            &ws.ordered_grads
                .as_ref()
                .ok_or_else(|| ArborError::InvalidData {
                    context: "build_relabeled_full_slot_hist",
                    reason: "missing F32 OrderedGradBuf".to_string(),
                })?
                .as_slice()[..range.len],
        ),
        GradHessPrecision::F64 => OrderedGradSlice::F64(
            &ws.ordered_grads_f64
                .as_ref()
                .ok_or_else(|| ArborError::InvalidData {
                    context: "build_relabeled_full_slot_hist",
                    reason: "missing F64 OrderedGradBufF64".to_string(),
                })?
                .as_slice()[..range.len],
        ),
    };

    let hist_pool = ws
        .hist_pool
        .as_mut()
        .ok_or_else(|| ArborError::InvalidData {
            context: "build_relabeled_full_slot_hist",
            reason: "missing HistogramPool".to_string(),
        })?;
    let (slot_bins, slot_counts) = hist_pool.get_slot_and_counts_mut(slot)?;
    let groups = ctx.dataset.execution_groups();
    for &group in groups {
        build_execution_group_into_slot(
            ctx,
            group,
            active,
            ordered,
            leaf_total,
            slot_bins,
            slot_counts,
        )?;
    }
    Ok(())
}

fn build_execution_group_into_slot(
    ctx: &PreparedHistCustomContext<'_>,
    group: ExecutionGroup,
    active: &[u32],
    ordered: OrderedGradSlice<'_>,
    leaf_total: HistBin,
    slot_bins: &mut [HistBin],
    slot_counts: &mut [u32],
) -> Result<()> {
    match group {
        ExecutionGroup::Single { feature } => {
            let f = feature as usize;
            let meta = &ctx.dataset.column_metas()[f];
            if meta.is_trivial {
                return Ok(());
            }
            let (out_h, out_c) = ctx.layout.slice_feature_mut(f, slot_bins, slot_counts)?;
            match ordered {
                OrderedGradSlice::F32(og) => build_column_histogram_indexed(
                    &ctx.dataset.columns()[f],
                    meta,
                    active,
                    og,
                    Some(true),
                    leaf_total,
                    out_h,
                    out_c,
                    KernelBackend::Auto,
                ),
                OrderedGradSlice::F64(og) => build_column_histogram_indexed_f64(
                    &ctx.dataset.columns()[f],
                    meta,
                    active,
                    og,
                    Some(true),
                    leaf_total,
                    out_h,
                    out_c,
                    KernelBackend::Auto,
                ),
            }
        }
        ExecutionGroup::Bundle { bundle_id } => {
            let b_id = bundle_id as usize;
            let bm = &ctx.bundle_metas[b_id];
            let end = bm.group_slot_start + bm.group_slot_len;
            match ordered {
                OrderedGradSlice::F32(og) => ctx.dataset.bundles()[b_id].build_histograms_indexed(
                    active,
                    og,
                    Some(true),
                    leaf_total,
                    bm.group_slot_start,
                    bm.eb_to_rel_slot_bin.as_slice(),
                    None,
                    false,
                    &mut slot_bins[bm.group_slot_start..end],
                    &mut slot_counts[bm.group_slot_start..end],
                ),
                OrderedGradSlice::F64(og) => ctx.dataset.bundles()[b_id]
                    .build_histograms_indexed_f64(
                        active,
                        og,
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

#[inline]
fn scan_sparse_sorted_rows<G: GradSample, Visit: FnMut(usize, G)>(
    active: &[u32],
    ordered: &[G],
    row_indices: &[u32],
    mut visit: Visit,
) {
    let mut sp = 0usize;
    let sp_len = row_indices.len();
    let mut ap = 0usize;
    let ap_len = active.len();
    while ap < ap_len && sp < sp_len {
        let a_row = active[ap];
        let s_row = row_indices[sp];
        if a_row == s_row {
            visit(sp, ordered[ap]);
            ap += 1;
        } else if a_row < s_row {
            ap += 1;
        } else {
            sp += 1;
        }
    }
}

fn build_single_bundled_feature_hist<G: GradSample>(
    bundle: &FeatureBundle,
    sub_idx: usize,
    active: &[u32],
    ordered: &[G],
    leaf_total: HistBin,
    out_h: &mut [HistBin],
    out_c: &mut [u32],
) -> Result<()> {
    let sub = bundle.sub_features()[sub_idx];
    let nb = usize::from(sub.num_bins);
    let mfb = usize::from(sub.most_freq_bin);
    let lo_eb = sub.bin_offset;
    let hi_eb = lo_eb + sub.span();
    let leaf_count = active.len() as u32;

    out_h[..nb].fill(HistBin::zero());
    out_c[..nb].fill(0);
    if leaf_count == 0 {
        return Ok(());
    }

    let mut non_mfb_sum = HistBin::zero();
    let mut non_mfb_count = 0u32;

    match bundle.column() {
        BundledColumn::DenseU8 { bins } => {
            let b_slice = bins.as_slice();
            for (&rid, &gh) in active.iter().zip(ordered.iter()) {
                let eb = u16::from(b_slice[rid as usize]);
                if eb >= lo_eb && eb < hi_eb {
                    let b = usize::from(sub.decode_bin(eb));
                    gh.accumulate_into(&mut out_h[b]);
                    out_c[b] += 1;
                    gh.accumulate_into(&mut non_mfb_sum);
                    non_mfb_count += 1;
                }
            }
        }
        BundledColumn::DenseU16 { bins } => {
            let b_slice = bins.as_slice();
            for (&rid, &gh) in active.iter().zip(ordered.iter()) {
                let eb = b_slice[rid as usize];
                if eb >= lo_eb && eb < hi_eb {
                    let b = usize::from(sub.decode_bin(eb));
                    gh.accumulate_into(&mut out_h[b]);
                    out_c[b] += 1;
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
            scan_sparse_sorted_rows(active, ordered, rows, |pos, gh| {
                let eb = u16::from(vals[pos]);
                if eb >= lo_eb && eb < hi_eb {
                    let b = usize::from(sub.decode_bin(eb));
                    gh.accumulate_into(&mut out_h[b]);
                    out_c[b] += 1;
                    gh.accumulate_into(&mut non_mfb_sum);
                    non_mfb_count += 1;
                }
            });
        }
        BundledColumn::SparseU16 {
            row_indices, bins, ..
        } => {
            let rows = row_indices.as_slice();
            let vals = bins.as_slice();
            scan_sparse_sorted_rows(active, ordered, rows, |pos, gh| {
                let eb = vals[pos];
                if eb >= lo_eb && eb < hi_eb {
                    let b = usize::from(sub.decode_bin(eb));
                    gh.accumulate_into(&mut out_h[b]);
                    out_c[b] += 1;
                    gh.accumulate_into(&mut non_mfb_sum);
                    non_mfb_count += 1;
                }
            });
        }
    }

    let mfb_count = leaf_count.saturating_sub(non_mfb_count);
    out_c[mfb] = mfb_count;
    if mfb_count == 0 {
        out_h[mfb] = HistBin::zero();
    } else if non_mfb_count == 0 {
        out_h[mfb] = leaf_total;
    } else {
        let diff = HistBin::subtract(leaf_total, non_mfb_sum);
        if !check_scalar_bin_cancellation(leaf_total, non_mfb_sum, diff) {
            out_h[mfb] = diff;
        } else {
            let mut mfb_hist = HistBin::zero();
            for (&rid, &gh) in active.iter().zip(ordered.iter()) {
                let b = usize::from(bundle.bin_at_sub(rid as usize, sub_idx)?);
                if b == mfb {
                    gh.accumulate_into(&mut mfb_hist);
                }
            }
            out_h[mfb] = mfb_hist;
        }
    }
    Ok(())
}

fn subtract_hist_slot_in_place<RS, LS>(
    ws: &mut HistCustomWorkerWorkspace<RS, LS>,
    parent_slot: usize,
    small_slot: usize,
) -> Result<SubtractionStatus> {
    let hist_pool = ws
        .hist_pool
        .as_mut()
        .ok_or_else(|| ArborError::InvalidData {
            context: "subtract_hist_slot_in_place",
            reason: "missing HistogramPool".to_string(),
        })?;
    let ((p_bins, p_cnts), (s_bins, s_cnts)) =
        hist_pool.get_two_slots_and_counts_mut(parent_slot, small_slot)?;
    subtract_histograms_in_place(p_bins, p_cnts, s_bins, s_cnts, KernelBackend::Auto)
}

fn validate_and_build_candidate(
    feature: u32,
    meta: &FeatureColumnMeta,
    counts: &[u32],
    cat_bitset_out: &[u64],
    choice: HistogramSplitChoice,
    min_samples_leaf: u32,
    min_split_score: f64,
) -> Result<Option<HistCustomCandidate>> {
    const CTX: &str = "HistogramSplitRule::score_histogram";
    if !choice.score.is_finite() || choice.score < 0.0 {
        return Err(ArborError::InvalidFloat {
            context: CTX,
            index: feature as usize,
            value: choice.score,
        });
    }
    let k_fin = usize::from(meta.num_non_missing_bins());
    let miss_n = match meta.missing_bin {
        Some(mb) if meta.has_missing => counts[usize::from(mb)],
        _ => 0,
    };

    let (is_categorical, threshold_bin, cat_words, fin_left_n, fin_right_n) = match choice.kind {
        HistogramSplitKind::Numerical { threshold_bin } => {
            if meta.kind != FeatureKind::Numerical {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!("numerical split returned for categorical feature {feature}"),
                });
            }
            let t = usize::from(threshold_bin);
            if t >= k_fin {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "threshold_bin {t} out of range 0..{k_fin} for feature {feature}"
                    ),
                });
            }
            let mut l_n = 0u32;
            let mut r_n = 0u32;
            for (b, &c) in counts[..k_fin].iter().enumerate() {
                if b <= t {
                    l_n += c;
                } else {
                    r_n += c;
                }
            }
            (false, threshold_bin, 0u16, l_n, r_n)
        }
        HistogramSplitKind::Categorical { cat_words } => {
            if !matches!(meta.kind, FeatureKind::Categorical { .. }) {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!("categorical split returned for numerical feature {feature}"),
                });
            }
            let req_words = k_fin.div_ceil(64).max(1);
            let cw = usize::from(cat_words);
            if cw == 0 || cw > cat_bitset_out.len() || cw < req_words {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "invalid cat_words {cw} for feature {feature} (required >= {req_words})"
                    ),
                });
            }
            let mut l_n = 0u32;
            let mut r_n = 0u32;
            for (b, &c) in counts[..k_fin].iter().enumerate() {
                if bitset_contains(&cat_bitset_out[..cw], b) {
                    l_n += c;
                } else {
                    r_n += c;
                }
            }
            (true, 0u16, cat_words, l_n, r_n)
        }
    };

    let (n_left, n_right, default_left) = if miss_n == 0 {
        let dl = choice.default_left.unwrap_or(fin_left_n >= fin_right_n);
        (fin_left_n, fin_right_n, dl)
    } else {
        let Some(dl) = choice.default_left else {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "feature {feature} has {miss_n} missing samples but default_left was None"
                ),
            });
        };
        let nl = fin_left_n + if dl { miss_n } else { 0 };
        let nr = fin_right_n + if dl { 0 } else { miss_n };
        (nl, nr, dl)
    };

    if n_left < min_samples_leaf || n_right < min_samples_leaf {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!(
                "split on feature {feature} violates min_samples_leaf={min_samples_leaf} (n_left={n_left}, n_right={n_right})"
            ),
        });
    }

    if choice.score < min_split_score {
        return Ok(None);
    }

    Ok(Some(HistCustomCandidate {
        feature,
        score: choice.score,
        is_categorical,
        threshold_bin,
        default_left,
        missing_bin: meta.missing_bin,
        cat_words,
    }))
}

#[allow(clippy::too_many_arguments)]
fn score_full_slot_features_err<Ctx: Sync, R: HistogramSplitRule<Ctx>, LS, LE>(
    ctx: &PreparedHistCustomContext<'_>,
    ws: &mut HistCustomWorkerWorkspace<R::Scratch, LS>,
    slot: usize,
    tree_idx: usize,
    depth: u32,
    range: NodeRange,
    sum_grad: f64,
    sum_hess: f64,
    root_weight: f64,
    inv_root_weight: f64,
    rule: &R,
    user_ctx: &Ctx,
) -> core::result::Result<Option<HistCustomCandidate>, HistogramCustomFitError<R::Error, LE>> {
    let mut best: Option<HistCustomCandidate> = None;
    let hist_pool = ws.hist_pool.as_ref().ok_or_else(|| {
        HistogramCustomFitError::Arbor(ArborError::InvalidData {
            context: "score_full_slot_features",
            reason: "missing HistogramPool".to_string(),
        })
    })?;
    let (slot_bins, slot_counts) = hist_pool.get_slot_and_counts(slot)?;
    let node_ctx = HistogramNodeContext {
        tree_idx,
        depth,
        structure_rows: &ws.indices.active()[range.as_range()],
        sum_grad,
        sum_hess,
        root_weight,
        inv_root_weight,
        min_samples_leaf: ctx.builder.min_samples_leaf,
        min_split_score: ctx.builder.min_split_score,
    };

    for &feat_u32 in &ctx.non_trivial_features {
        let feat_idx = feat_u32 as usize;
        let meta = &ctx.dataset.column_metas()[feat_idx];
        let (bins, counts) = ctx.layout.slice_feature(feat_idx, slot_bins, slot_counts)?;
        let num_bins = bins.len();
        if !is_feature_non_constant(counts, num_bins) {
            continue;
        }
        if matches!(meta.kind, FeatureKind::Categorical { .. }) {
            let cat_words_clear = usize::from(meta.num_non_missing_bins()).div_ceil(64).max(1);
            ws.cand_cat_bs[..cat_words_clear].fill(0);
        }
        let feat_view = FeatureHistogramView {
            feature: feat_u32,
            meta,
            bins,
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
            .map_err(HistogramCustomFitError::Rule)?;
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
fn score_mtry_single_slot_features<Ctx: Sync, R: HistogramSplitRule<Ctx>, L: NodeRelabeler<Ctx>>(
    ctx: &PreparedHistCustomContext<'_>,
    ws: &mut HistCustomWorkerWorkspace<R::Scratch, L::Scratch>,
    tree_idx: usize,
    depth: u32,
    range: NodeRange,
    sum_grad: f64,
    sum_hess: f64,
    root_weight: f64,
    inv_root_weight: f64,
    rule: &R,
    user_ctx: &Ctx,
    tree_rng: &mut Xoshiro256PlusPlus,
    serial_pool: &ThreadPool,
) -> core::result::Result<Option<HistCustomCandidate>, HistogramCustomFitError<R::Error, L::Error>>
{
    if L::IS_NODE_INVARIANT {
        gather_invariant_ordered_grads::<L, Ctx, R::Scratch, L::Scratch>(
            ctx,
            ws,
            range,
            serial_pool,
        )?;
    }

    let n_nt = ctx.non_trivial_features.len();
    ws.feat_perm[..n_nt].copy_from_slice(&ctx.non_trivial_features);
    let mut evaluated = 0usize;
    let mut remaining = n_nt;
    let mut best: Option<HistCustomCandidate> = None;
    let leaf_total = HistBin { sum_grad, sum_hess };
    let node_ctx = HistogramNodeContext {
        tree_idx,
        depth,
        structure_rows: &ws.indices.active()[range.as_range()],
        sum_grad,
        sum_hess,
        root_weight,
        inv_root_weight,
        min_samples_leaf: ctx.builder.min_samples_leaf,
        min_split_score: ctx.builder.min_split_score,
    };

    while evaluated < ctx.mtry && remaining > 0 {
        let pick = tree_rng.next_usize_below(remaining);
        ws.feat_perm.swap(pick, remaining - 1);
        remaining -= 1;
        let feat_u32 = ws.feat_perm[remaining];
        let feat_idx = feat_u32 as usize;
        let meta = &ctx.dataset.column_metas()[feat_idx];
        let num_bins = usize::from(meta.num_bins);

        let active = node_ctx.structure_rows;
        if let Some((bundle_id, sub_idx)) = ctx.dataset.feature_bundle_location(feat_idx) {
            let bundle = &ctx.dataset.bundles()[bundle_id as usize];
            match ctx.builder.grad_hess_precision {
                GradHessPrecision::F32 => {
                    let og = &ws
                        .ordered_grads
                        .as_ref()
                        .ok_or_else(|| {
                            HistogramCustomFitError::Arbor(ArborError::InvalidData {
                                context: "score_mtry_single_slot_features",
                                reason: "missing F32 OrderedGradBuf".to_string(),
                            })
                        })?
                        .as_slice()[..range.len];
                    build_single_bundled_feature_hist(
                        bundle,
                        sub_idx as usize,
                        active,
                        og,
                        leaf_total,
                        &mut ws.single_bins[..num_bins],
                        &mut ws.single_counts[..num_bins],
                    )?;
                }
                GradHessPrecision::F64 => {
                    let og = &ws
                        .ordered_grads_f64
                        .as_ref()
                        .ok_or_else(|| {
                            HistogramCustomFitError::Arbor(ArborError::InvalidData {
                                context: "score_mtry_single_slot_features",
                                reason: "missing F64 OrderedGradBufF64".to_string(),
                            })
                        })?
                        .as_slice()[..range.len];
                    build_single_bundled_feature_hist(
                        bundle,
                        sub_idx as usize,
                        active,
                        og,
                        leaf_total,
                        &mut ws.single_bins[..num_bins],
                        &mut ws.single_counts[..num_bins],
                    )?;
                }
            }
        } else {
            let col = &ctx.dataset.columns()[feat_idx];
            match ctx.builder.grad_hess_precision {
                GradHessPrecision::F32 => {
                    let og = &ws
                        .ordered_grads
                        .as_ref()
                        .ok_or_else(|| {
                            HistogramCustomFitError::Arbor(ArborError::InvalidData {
                                context: "score_mtry_single_slot_features",
                                reason: "missing F32 OrderedGradBuf".to_string(),
                            })
                        })?
                        .as_slice()[..range.len];
                    build_column_histogram_indexed(
                        col,
                        meta,
                        active,
                        og,
                        Some(true),
                        leaf_total,
                        &mut ws.single_bins[..num_bins],
                        &mut ws.single_counts[..num_bins],
                        KernelBackend::Auto,
                    )?;
                }
                GradHessPrecision::F64 => {
                    let og = &ws
                        .ordered_grads_f64
                        .as_ref()
                        .ok_or_else(|| {
                            HistogramCustomFitError::Arbor(ArborError::InvalidData {
                                context: "score_mtry_single_slot_features",
                                reason: "missing F64 OrderedGradBufF64".to_string(),
                            })
                        })?
                        .as_slice()[..range.len];
                    build_column_histogram_indexed_f64(
                        col,
                        meta,
                        active,
                        og,
                        Some(true),
                        leaf_total,
                        &mut ws.single_bins[..num_bins],
                        &mut ws.single_counts[..num_bins],
                        KernelBackend::Auto,
                    )?;
                }
            }
        }

        if !is_feature_non_constant(&ws.single_counts, num_bins) {
            continue;
        }
        evaluated += 1;

        if matches!(meta.kind, FeatureKind::Categorical { .. }) {
            let cat_words_clear = usize::from(meta.num_non_missing_bins()).div_ceil(64).max(1);
            ws.cand_cat_bs[..cat_words_clear].fill(0);
        }
        let feat_view = FeatureHistogramView {
            feature: feat_u32,
            meta,
            bins: &ws.single_bins[..num_bins],
            counts: &ws.single_counts[..num_bins],
        };
        let choice_opt = rule
            .score_histogram(
                &node_ctx,
                &feat_view,
                user_ctx,
                &mut ws.cand_cat_bs,
                &mut ws.rule_scratch,
            )
            .map_err(HistogramCustomFitError::Rule)?;
        if let Some(choice) = choice_opt
            && let Some(cand) = validate_and_build_candidate(
                feat_u32,
                meta,
                &ws.single_counts[..num_bins],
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

#[inline]
fn route_row_down_hist_custom_nodes(
    dataset: &QuantizedDataset,
    build_nodes: &[HistBuildNode],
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

fn phase2_hist_custom_honest_prune<RS, LS>(
    ctx: &PreparedHistCustomContext<'_>,
    ws: &mut HistCustomWorkerWorkspace<RS, LS>,
) -> Result<bool> {
    let n_est = ws.actual_est_len;
    let nb_nodes = ws.build_nodes.len();
    let mut w_i2_root = 0.0_f64;
    match ctx.weights_f64.as_deref() {
        Some(w_slice) => {
            for &r in &ws.est_indices[..n_est] {
                w_i2_root += w_slice[r as usize];
            }
        }
        None => {
            w_i2_root = n_est as f64;
        }
    }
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
    ws.est_sum_grad[..nb_nodes].fill(0.0);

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
        if let Some(yt) = ctx.leaf_targets_f64.as_deref() {
            ws.est_sum_grad[u] += w * (yt[r] - ctx.y_bar_0);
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
    Ok(false)
}

fn compile_hist_custom_to_bfs<RS, LS>(
    ctx: &PreparedHistCustomContext<'_>,
    ws: &mut HistCustomWorkerWorkspace<RS, LS>,
    is_honest: bool,
    honest_zero_weight_root: bool,
) -> Result<()> {
    let n_trees_f = f64::from(ctx.builder.n_trees);
    let has_leaf_targets = ctx.leaf_targets_f64.is_some();

    // Finalize non-honest F32 leaf/internal `(sum_grad, sum_hess)` from exact `f64` targets and
    // weights (matching built-in `Histogram` RF and preserving exact Forest Kernel Identity).
    if !is_honest
        && ctx.builder.grad_hess_precision == GradHessPrecision::F32
        && let Some(yt) = ctx.leaf_targets_f64.as_deref()
    {
        let nb_nodes = ws.build_nodes.len();
        for u in (0..nb_nodes).rev() {
            let bn = ws.build_nodes[u];
            if bn.is_leaf {
                let mut sg = 0.0_f64;
                let mut sw = 0.0_f64;
                let active = &ws.indices.active()[bn.range_start..bn.range_start + bn.range_len];
                for &rid in active {
                    let r = rid as usize;
                    let w = ctx.weights_f64.as_deref().map_or(1.0_f64, |ws| ws[r]);
                    sg += w * (yt[r] - ctx.y_bar_0);
                    sw += w;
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
                    return Err(ArborError::InvalidData {
                        context: "compile_hist_custom_to_bfs",
                        reason: format!("expected categorical mapper at feature {}", bn.feature),
                    });
                };
                let start = bn.cat_bitset_offset as usize;
                let words = usize::from(bn.cat_bitset_words);
                let (raw_offset, raw_words) = encode_raw_categorical_bitset(
                    cat_mapper.bin_to_category(),
                    &ws.build_quant_cat_bitsets[start..start + words],
                    bn.default_left,
                    &mut ws.compiled_raw_cat_bitsets,
                )?;
                ws.compiled_nodes.push(TreeNode::categorical_split(
                    bn.feature,
                    raw_offset,
                    raw_words,
                    lc_bfs,
                    rc_bfs,
                    bn.default_left,
                    depth_u8,
                ));
            } else {
                let Some(ubs) = mapper.numerical_upper_bounds() else {
                    return Err(ArborError::InvalidData {
                        context: "compile_hist_custom_to_bfs",
                        reason: format!("expected numerical mapper at feature {}", bn.feature),
                    });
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
            }
            ws.compiled_stats.push(TreeNodeStat {
                sum_hess: bn.sum_hess,
                base_value: node_val_scaled,
                split_gain: bn.gain,
                sample_count: bn.sample_count,
                parent: entry.parent_bfs,
            });
        }
    }

    if is_honest && ctx.builder.leaf_membership {
        let n_est = ws.actual_est_len;
        if honest_zero_weight_root {
            ws.est_leaf_ids[..n_est].fill(0);
        } else {
            for j in 0..n_est {
                let r = ws.est_indices[j] as usize;
                let u = route_row_down_hist_custom_nodes(
                    ctx.dataset,
                    &ws.build_nodes,
                    &ws.build_quant_cat_bitsets,
                    r,
                )?;
                ws.est_leaf_ids[j] = ws.build_to_bfs_leaf[u];
            }
        }
    }

    ws.compiled_num_leaves = leaf_id_counter;
    Ok(())
}

fn materialize_hist_custom_slot<RS, LS>(
    ctx: &PreparedHistCustomContext<'_>,
    ws: &HistCustomWorkerWorkspace<RS, LS>,
) -> Result<HistCustomBuiltSlot> {
    let flat_tree = FlatTree::try_new(
        ctx.dataset.n_features(),
        &ws.compiled_nodes,
        Some(ws.compiled_stats.clone()),
        ws.compiled_raw_cat_bitsets.clone(),
    )?;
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
    Ok(HistCustomBuiltSlot {
        flat_tree,
        tree_mdi: ws.compiled_tree_mdi.clone(),
        leaf_membership,
    })
}

/// Reusable zero-allocation workspace for verifying [`HistogramCustomForestBuilder`] hot loops
/// under `CountingAllocator` (both with [`IdentityRelabeler`] and custom [`NodeRelabeler`]s).
pub struct HistogramCustomForestWorkspace<'a, R, L, Ctx = ()>
where
    Ctx: Sync,
    R: HistogramSplitRule<Ctx>,
    L: NodeRelabeler<Ctx>,
{
    ctx: PreparedHistCustomContext<'a>,
    workers: PerThreadScratch<Option<HistCustomWorkerWorkspace<R::Scratch, L::Scratch>>>,
    serial_pool: ThreadPool,
    _markers: PhantomData<fn(&Ctx)>,
}

impl<R, L, Ctx> fmt::Debug for HistogramCustomForestWorkspace<'_, R, L, Ctx>
where
    Ctx: Sync,
    R: HistogramSplitRule<Ctx>,
    L: NodeRelabeler<Ctx>,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HistogramCustomForestWorkspace")
            .field("n_trees", &self.ctx.builder.n_trees)
            .field("n_rows", &self.ctx.dataset.n_rows())
            .field("n_features", &self.ctx.dataset.n_features())
            .field("use_subtraction", &self.ctx.use_subtraction)
            .field("num_threads", &self.workers.num_threads())
            .finish()
    }
}

impl<'a, Ctx, R, L> HistogramCustomForestWorkspace<'a, R, L, Ctx>
where
    Ctx: Sync,
    R: HistogramSplitRule<Ctx>,
    L: NodeRelabeler<Ctx>,
{
    /// Pre-allocates per-worker framework, split-rule, and relabeler scratch buffers.
    ///
    /// # Errors
    /// Returns [`HistogramCustomFitError`] on validation or scratch initialization failure.
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        builder: HistogramCustomForestBuilder,
        dataset: &'a QuantizedDataset,
        mappers: &'a BinMappers,
        rule: &R,
        relabeler: &L,
        sample_weight: Option<WeightSlice<'_>>,
        sampling_strategy: Option<&SamplingStrategy>,
        leaf_targets: Option<&[f64]>,
        max_threads: usize,
        pool: &ThreadPool,
    ) -> core::result::Result<Self, HistogramCustomFitError<R::Error, L::Error>> {
        let ctx = PreparedHistCustomContext::try_new_sampled::<L, Ctx>(
            builder,
            dataset,
            mappers,
            sample_weight,
            sampling_strategy,
            leaf_targets,
            pool,
        )?;
        let n_slots = max_threads.max(1);
        let mut init_err: Option<HistogramCustomFitError<R::Error, L::Error>> = None;
        let workers = PerThreadScratch::try_new_with(n_slots, |_| {
            if init_err.is_some() {
                return None;
            }
            let rs = match rule.make_scratch(ctx.max_feature_bins) {
                Ok(s) => s,
                Err(e) => {
                    init_err = Some(HistogramCustomFitError::Rule(e));
                    return None;
                }
            };
            let ls = match relabeler.make_scratch(ctx.max_struct_len) {
                Ok(s) => s,
                Err(e) => {
                    init_err = Some(HistogramCustomFitError::Relabeler(e));
                    return None;
                }
            };
            match HistCustomWorkerWorkspace::try_new::<L, Ctx>(&ctx, rs, ls) {
                Ok(ws) => Some(ws),
                Err(e) => {
                    init_err = Some(HistogramCustomFitError::Arbor(e));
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
    /// (guaranteed `false` whenever `L::IS_NODE_INVARIANT == false`).
    #[inline]
    pub fn uses_histogram_subtraction(&self) -> bool {
        self.ctx.use_subtraction
    }

    /// Runs `n_trees` custom histogram tree builds into pre-allocated worker buffers with
    /// **zero heap allocations**, returning total compiled leaves.
    ///
    /// # Errors
    /// Propagates [`HistogramCustomFitError`] (deterministically lowest failing `tree_idx`).
    pub fn build_trees_zero_alloc(
        &mut self,
        rule: &R,
        relabeler: &L,
        user_ctx: &Ctx,
        pool: &ThreadPool,
    ) -> core::result::Result<usize, HistogramCustomFitError<R::Error, L::Error>> {
        let n_trees = self.ctx.builder.n_trees as usize;
        let master_rng = Xoshiro256PlusPlus::from_seed(self.ctx.builder.determinism.seed);
        let ctx = &self.ctx;
        let serial_pool = &self.serial_pool;
        let min_failed = AtomicUsize::new(usize::MAX);
        let best_err: IndexedHistCustomErrSlot<R::Error, L::Error> = Mutex::new(None);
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
                    match build_hist_custom_tree_into_ws(
                        ctx,
                        t,
                        None,
                        rule,
                        relabeler,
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

/// Fitted quantized custom-rule forest produced by [`HistogramCustomForestBuilder`].
#[derive(Clone, Debug)]
pub struct FittedHistogramCustomForest {
    builder: HistogramCustomForestBuilder,
    ensemble: TreeEnsemble,
    bin_mappers: BinMappers,
    feature_importances: Vec<f64>,
    leaf_membership: Option<ForestLeafMembership>,
    group_provenance: Option<TreeGroupProvenance>,
}

impl FittedHistogramCustomForest {
    /// Returns the builder configuration used to fit this forest.
    #[inline]
    pub fn config(&self) -> &HistogramCustomForestBuilder {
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

    /// Returns paired half-sample group provenance when `paired_group_size` was enabled.
    #[inline]
    pub fn group_provenance(&self) -> Option<&TreeGroupProvenance> {
        self.group_provenance.as_ref()
    }

    /// Predicts a single `f32` row.
    #[inline]
    pub fn predict_row_f32(&self, row: &[f32]) -> Result<f64> {
        self.ensemble.predict_row_f32(row)
    }

    /// Predicts a single `f64` row.
    #[inline]
    pub fn predict_row_f64(&self, row: &[f64]) -> Result<f64> {
        self.ensemble.predict_row_f64(row)
    }

    /// Predicts all rows of `view`, allocating the output vector.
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

    /// Zero-allocation parallel batch prediction into `out`.
    pub fn predict_block_into(
        &self,
        view: RowBlockView<'_>,
        out: &mut [f64],
        pool: &ThreadPool,
    ) -> Result<()> {
        self.ensemble.predict_block_into(view, false, out, pool)
    }

    /// Pool-free sequential batch prediction into `out`.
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

    /// Evaluates dense forest kernel weights for an `f32` row into `out`.
    pub fn kernel_weights_row_f32_into(&self, row: &[f32], out: &mut [f64]) -> Result<()> {
        eval_kernel_weights_row_into(
            &self.ensemble,
            1,
            self.leaf_membership.as_ref(),
            row,
            out,
            "FittedHistogramCustomForest::kernel_weights_row_f32_into",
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
            "FittedHistogramCustomForest::kernel_weights_row_f64_into",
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
                "FittedHistogramCustomForest::kernel_weights_block",
            )
        } else {
            let pool = ThreadPool::from_config_cached(&self.builder.parallelism)?;
            eval_kernel_weights_block(
                &self.ensemble,
                1,
                self.leaf_membership.as_ref(),
                view,
                Some(&pool),
                "FittedHistogramCustomForest::kernel_weights_block",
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
            "FittedHistogramCustomForest::kernel_weights_block_with_pool",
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
            "FittedHistogramCustomForest::kernel_weights_block_seq",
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
            "FittedHistogramCustomForest::kernel_weights_block_with_workspace_into",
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
            "FittedHistogramCustomForest::kernel_weights_block_seq_with_workspace_into",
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
            "FittedHistogramCustomForest::kernel_weights_block_into",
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
            "FittedHistogramCustomForest::kernel_weights_block_seq_into",
        )
    }
}

mod multichannel;

pub use multichannel::{
    FittedMultiChannelCustomForest, IdentityLeafMeanEstimator, LeafEstimationContext,
    LeafValueEstimator, MultiChannelCustomFitError, MultiChannelCustomForestBuilder,
    MultiChannelCustomForestWorkspace, MultiChannelFeatureHistogramView, MultiChannelFitResult,
    MultiChannelHistogramNodeContext, MultiChannelHistogramSplitRule, MultiChannelNodeRelabeler,
    WeightedTargetsRelabeler,
};
