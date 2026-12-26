//! Strict, non-clamping validated configuration primitives.

use crate::error::{ArborError, Result};
use crate::tree::MAX_OBLIVIOUS_DEPTH;

/// Maximum supported leaf count for leaf-wise tree growth.
pub const MAX_LEAF_WISE_LEAVES: u32 = 131_072;

/// Maximum supported tree depth for leaf-wise tree growth.
pub const MAX_LEAF_WISE_DEPTH: u32 = 64;

/// Maximum supported tree depth for depth-wise tree growth (prevents `2^(d+1) - 1` overflow).
pub const MAX_DEPTH_WISE_DEPTH: u32 = 30;

fn invalid_config(field: &'static str, reason: impl Into<String>) -> ArborError {
    ArborError::InvalidConfig {
        field,
        reason: reason.into(),
    }
}

fn validate_non_negative_finite(field: &'static str, value: f64) -> Result<()> {
    if !value.is_finite() || value < 0.0 {
        return Err(invalid_config(
            field,
            format!("must be finite and >= 0.0, got {value}"),
        ));
    }
    Ok(())
}

fn validate_positive_finite(field: &'static str, value: f64) -> Result<()> {
    if !value.is_finite() || value <= 0.0 {
        return Err(invalid_config(
            field,
            format!("must be finite and > 0.0, got {value}"),
        ));
    }
    Ok(())
}

fn validate_unit_open_closed(field: &'static str, value: f64) -> Result<()> {
    if !value.is_finite() || value <= 0.0 || value > 1.0 {
        return Err(invalid_config(
            field,
            format!("must be finite and in (0.0, 1.0], got {value}"),
        ));
    }
    Ok(())
}

/// Histogram parallelization strategy selector.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ParallelMode {
    /// Select column-wise vs row-wise execution via a deterministic cost model.
    #[default]
    Auto,
    /// Force column-parallel histogram accumulation.
    ForceColWise,
    /// Force row-parallel histogram accumulation.
    ForceRowWise,
}

/// Thread-pool and parallel execution configuration.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ParallelismConfig {
    /// Explicit thread count (`None` auto-detects available parallelism; `Some(0)` is rejected).
    pub num_threads: Option<usize>,
    /// Column-wise vs row-wise histogram construction mode.
    pub mode: ParallelMode,
}

impl ParallelismConfig {
    /// Creates a default [`ParallelismConfig`] with auto-detected threads and [`ParallelMode::Auto`].
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            num_threads: None,
            mode: ParallelMode::Auto,
        }
    }

    /// Sets the explicit thread count (`None` auto-detects; `Some(0)` is rejected on validate).
    #[inline]
    #[must_use]
    pub fn with_threads(mut self, num_threads: impl Into<Option<usize>>) -> Self {
        self.num_threads = num_threads.into();
        self
    }

    /// Sets the histogram parallelization mode.
    #[inline]
    #[must_use]
    pub const fn with_mode(mut self, mode: ParallelMode) -> Self {
        self.mode = mode;
        self
    }

    /// Validates thread-count invariants without clamping.
    pub fn validate(&self) -> Result<()> {
        if let Some(0) = self.num_threads {
            return Err(invalid_config(
                "num_threads",
                "must be >= 1 when specified (use None for auto-detection)",
            ));
        }
        Ok(())
    }
}

/// Reproducibility and thread-count-invariance configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeterminismConfig {
    /// Master PRNG seed.
    pub seed: u64,
    /// When `true`, enforces bit-identical output across 1-thread and N-thread runs.
    pub deterministic: bool,
    /// Fixed row-block reduction granularity used under deterministic execution.
    pub deterministic_row_block_size: usize,
}

impl Default for DeterminismConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl DeterminismConfig {
    /// Creates a default [`DeterminismConfig`] (`seed = 42`, `deterministic = false`,
    /// `deterministic_row_block_size = 2048`).
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            seed: 42,
            deterministic: false,
            deterministic_row_block_size: 2048,
        }
    }

    /// Sets the master PRNG seed.
    #[inline]
    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Enables or disables bit-identical `1T == NT` deterministic execution.
    #[inline]
    #[must_use]
    pub const fn with_deterministic(mut self, deterministic: bool) -> Self {
        self.deterministic = deterministic;
        self
    }

    /// Sets the fixed row-block reduction granularity used under deterministic execution
    /// (must be a non-zero multiple of `32`).
    #[inline]
    #[must_use]
    pub const fn with_row_block_size(mut self, deterministic_row_block_size: usize) -> Self {
        self.deterministic_row_block_size = deterministic_row_block_size;
        self
    }

    /// Validates determinism configuration invariants.
    pub fn validate(&self) -> Result<()> {
        if self.deterministic_row_block_size == 0
            || !self.deterministic_row_block_size.is_multiple_of(32)
        {
            return Err(invalid_config(
                "deterministic_row_block_size",
                format!(
                    "must be a non-zero multiple of 32, got {}",
                    self.deterministic_row_block_size
                ),
            ));
        }
        Ok(())
    }
}

/// Feature quantization and exclusive feature bundling configuration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BinningConfig {
    /// Maximum number of bins per feature (`2..=65535`).
    pub max_bin: u16,
    /// Minimum number of samples required to form a bin (`>= 1`).
    pub min_data_in_bin: u32,
    /// Reservoir sample size used to estimate quantile bin boundaries (`>= 1`).
    pub subsample_for_bin: usize,
    /// Enable greedy Exclusive Feature Bundling (EFB) for sparse features.
    pub enable_efb: bool,
    /// Maximum allowed conflict ratio when bundling sparse features (`[0.0, 0.5)`).
    pub max_efb_conflict_rate: f64,
    /// Minimum default-value rate to select sparse column storage (`(0.0, 1.0]`).
    pub sparse_threshold: f64,
}

impl Default for BinningConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl BinningConfig {
    /// Creates a default [`BinningConfig`] (`max_bin = 255`, `enable_efb = true`).
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            max_bin: 255,
            min_data_in_bin: 3,
            subsample_for_bin: 200_000,
            enable_efb: true,
            max_efb_conflict_rate: 1e-4,
            sparse_threshold: 0.7,
        }
    }

    /// Sets the maximum number of bins per feature (`2..=65535`).
    #[inline]
    #[must_use]
    pub const fn with_max_bin(mut self, max_bin: u16) -> Self {
        self.max_bin = max_bin;
        self
    }

    /// Sets the minimum number of samples required to form a bin (`>= 1`).
    #[inline]
    #[must_use]
    pub const fn with_min_data_in_bin(mut self, min_data_in_bin: u32) -> Self {
        self.min_data_in_bin = min_data_in_bin;
        self
    }

    /// Sets the reservoir sample size used to estimate quantile bin boundaries (`>= 1`).
    #[inline]
    #[must_use]
    pub const fn with_subsample_for_bin(mut self, subsample_for_bin: usize) -> Self {
        self.subsample_for_bin = subsample_for_bin;
        self
    }

    /// Enables or disables greedy Exclusive Feature Bundling (EFB) for sparse features.
    #[inline]
    #[must_use]
    pub const fn with_efb(mut self, enable_efb: bool) -> Self {
        self.enable_efb = enable_efb;
        self
    }

    /// Sets the maximum allowed conflict ratio for EFB bundling (`[0.0, 0.5)`).
    #[inline]
    #[must_use]
    pub const fn with_max_efb_conflict_rate(mut self, max_efb_conflict_rate: f64) -> Self {
        self.max_efb_conflict_rate = max_efb_conflict_rate;
        self
    }

    /// Sets the minimum default-value rate required to choose sparse column storage (`(0.0, 1.0]`).
    #[inline]
    #[must_use]
    pub const fn with_sparse_threshold(mut self, sparse_threshold: f64) -> Self {
        self.sparse_threshold = sparse_threshold;
        self
    }

    /// Validates binning and bundling configuration invariants.
    pub fn validate(&self) -> Result<()> {
        if self.max_bin < 2 {
            return Err(invalid_config(
                "max_bin",
                format!("must be in 2..=65535, got {}", self.max_bin),
            ));
        }
        if self.min_data_in_bin == 0 {
            return Err(invalid_config("min_data_in_bin", "must be >= 1, got 0"));
        }
        if self.subsample_for_bin == 0 {
            return Err(invalid_config("subsample_for_bin", "must be >= 1, got 0"));
        }
        if !self.max_efb_conflict_rate.is_finite()
            || self.max_efb_conflict_rate < 0.0
            || self.max_efb_conflict_rate >= 0.5
        {
            return Err(invalid_config(
                "max_efb_conflict_rate",
                format!(
                    "must be finite and in [0.0, 0.5), got {}",
                    self.max_efb_conflict_rate
                ),
            ));
        }
        validate_unit_open_closed("sparse_threshold", self.sparse_threshold)?;
        Ok(())
    }
}

/// Tree expansion order and structural size limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TreeGrowthPolicy {
    /// Best-first (loss-guided) leaf expansion.
    LeafWise {
        /// Maximum number of leaves (`2..=131_072`).
        num_leaves: u32,
        /// Optional maximum depth (`0..=64`). Zero keeps only the root.
        max_depth: Option<u32>,
    },
    /// Level-by-level breadth-first expansion.
    DepthWise {
        /// Maximum tree depth (`0..=30`). Zero keeps only the root.
        max_depth: u32,
        /// Optional cap on total leaves (`>= 2` when specified).
        max_leaves: Option<u32>,
    },
    /// Symmetric (oblivious) level-shared split expansion producing `2^depth` leaves.
    Oblivious {
        /// Symmetric tree depth (`1..=MAX_OBLIVIOUS_DEPTH`).
        depth: usize,
    },
}

impl Default for TreeGrowthPolicy {
    fn default() -> Self {
        Self::LeafWise {
            num_leaves: 31,
            max_depth: None,
        }
    }
}

impl TreeGrowthPolicy {
    /// Validates tree growth policy limits.
    pub fn validate(&self) -> Result<()> {
        match *self {
            Self::LeafWise {
                num_leaves,
                max_depth,
            } => {
                if !(2..=MAX_LEAF_WISE_LEAVES).contains(&num_leaves) {
                    return Err(invalid_config(
                        "num_leaves",
                        format!("must be in 2..={MAX_LEAF_WISE_LEAVES}, got {num_leaves}"),
                    ));
                }
                if let Some(d) = max_depth
                    && d > MAX_LEAF_WISE_DEPTH
                {
                    return Err(invalid_config(
                        "max_depth",
                        format!("must be in 0..={MAX_LEAF_WISE_DEPTH}, got {d}"),
                    ));
                }
                Ok(())
            }
            Self::DepthWise {
                max_depth,
                max_leaves,
            } => {
                if max_depth > MAX_DEPTH_WISE_DEPTH {
                    return Err(invalid_config(
                        "max_depth",
                        format!("must be in 0..={MAX_DEPTH_WISE_DEPTH}, got {max_depth}"),
                    ));
                }
                if let Some(l) = max_leaves
                    && l < 2
                {
                    return Err(invalid_config(
                        "max_leaves",
                        format!("must be >= 2 when specified, got {l}"),
                    ));
                }
                Ok(())
            }
            Self::Oblivious { depth } => {
                if !(1..=MAX_OBLIVIOUS_DEPTH).contains(&depth) {
                    return Err(invalid_config(
                        "depth",
                        format!("must be in 1..={MAX_OBLIVIOUS_DEPTH}, got {depth}"),
                    ));
                }
                Ok(())
            }
        }
    }
}

/// Multi-output tree layout strategy for objectives with `num_outputs >= 2`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MultiOutputStrategy {
    /// Build `num_outputs` independent scalar trees per boosting iteration (default).
    #[default]
    SeparateTrees,
    /// Build a single vector-leaf tree per boosting iteration emitting all `num_outputs` values.
    VectorLeaf,
}

/// Tree growth and split eligibility constraints.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TreeGrowthConfig {
    /// Expansion policy (leaf-wise or depth-wise).
    pub policy: TreeGrowthPolicy,
    /// Minimum sample count required in each child leaf (`>= 1`).
    pub min_child_samples: u32,
    /// Minimum Hessian sum required in each child leaf (`>= 0.0`, finite).
    pub min_child_weight: f64,
    /// Minimum split gain required to accept a split (`>= 0.0`, finite).
    pub min_split_gain: f64,
}

impl Default for TreeGrowthConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl TreeGrowthConfig {
    /// Creates a default [`TreeGrowthConfig`] (`LeafWise { num_leaves: 31, max_depth: None }`).
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            policy: TreeGrowthPolicy::LeafWise {
                num_leaves: 31,
                max_depth: None,
            },
            min_child_samples: 20,
            min_child_weight: 1e-3,
            min_split_gain: 0.0,
        }
    }

    /// Sets the tree expansion policy directly.
    #[inline]
    #[must_use]
    pub const fn with_policy(mut self, policy: TreeGrowthPolicy) -> Self {
        self.policy = policy;
        self
    }

    /// Selects leaf-wise (best-first) tree growth with `num_leaves` and optional `max_depth`.
    #[inline]
    #[must_use]
    pub fn with_leaf_wise(mut self, num_leaves: u32, max_depth: impl Into<Option<u32>>) -> Self {
        self.policy = TreeGrowthPolicy::LeafWise {
            num_leaves,
            max_depth: max_depth.into(),
        };
        self
    }

    /// Selects depth-wise (level-by-level) tree growth with `max_depth` and optional `max_leaves`.
    #[inline]
    #[must_use]
    pub fn with_depth_wise(mut self, max_depth: u32, max_leaves: impl Into<Option<u32>>) -> Self {
        self.policy = TreeGrowthPolicy::DepthWise {
            max_depth,
            max_leaves: max_leaves.into(),
        };
        self
    }

    /// Selects symmetric (oblivious) tree growth with `depth` in `1..=MAX_OBLIVIOUS_DEPTH`.
    #[inline]
    #[must_use]
    pub const fn with_oblivious(mut self, depth: usize) -> Self {
        self.policy = TreeGrowthPolicy::Oblivious { depth };
        self
    }

    /// Sets the minimum integer sample count per child leaf (`>= 1`).
    #[inline]
    #[must_use]
    pub const fn with_min_child_samples(mut self, min_child_samples: u32) -> Self {
        self.min_child_samples = min_child_samples;
        self
    }

    /// Sets the minimum Hessian sum per child leaf (`>= 0.0`, finite).
    #[inline]
    #[must_use]
    pub const fn with_min_child_weight(mut self, min_child_weight: f64) -> Self {
        self.min_child_weight = min_child_weight;
        self
    }

    /// Sets the minimum split gain required to accept a split (`>= 0.0`, finite).
    #[inline]
    #[must_use]
    pub const fn with_min_split_gain(mut self, min_split_gain: f64) -> Self {
        self.min_split_gain = min_split_gain;
        self
    }

    /// Validates tree growth constraints.
    pub fn validate(&self) -> Result<()> {
        self.policy.validate()?;
        if self.min_child_samples == 0 {
            return Err(invalid_config("min_child_samples", "must be >= 1, got 0"));
        }
        validate_non_negative_finite("min_child_weight", self.min_child_weight)?;
        validate_non_negative_finite("min_split_gain", self.min_split_gain)?;
        Ok(())
    }
}

/// Gradient-based One-Side Sampling (GOSS) configuration (Ke et al., NeurIPS 2017).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GossConfig {
    /// Fraction `a in (0.0, 1.0)` of largest-`|grad|` rows retained verbatim every iteration.
    pub top_rate: f64,
    /// Fraction `b in (0.0, 1.0 - top_rate)` of all rows uniformly sampled from the remaining
    /// `(1 - top_rate)` small-gradient pool and amplified by `(1.0 - top_rate) / other_rate`.
    pub other_rate: f64,
}

impl Default for GossConfig {
    fn default() -> Self {
        Self {
            top_rate: 0.2,
            other_rate: 0.1,
        }
    }
}

impl GossConfig {
    /// Creates a [`GossConfig`] with explicit `top_rate` and `other_rate`.
    #[inline]
    #[must_use]
    pub const fn new(top_rate: f64, other_rate: f64) -> Self {
        Self {
            top_rate,
            other_rate,
        }
    }

    /// Sets the large-gradient retention fraction `a` in `(0.0, 1.0)`.
    #[inline]
    #[must_use]
    pub const fn with_top_rate(mut self, top_rate: f64) -> Self {
        self.top_rate = top_rate;
        self
    }

    /// Sets the small-gradient subsampling fraction `b` in `(0.0, 1.0 - top_rate)`.
    #[inline]
    #[must_use]
    pub const fn with_other_rate(mut self, other_rate: f64) -> Self {
        self.other_rate = other_rate;
        self
    }

    /// Validates GOSS sampling rates without clamping.
    pub fn validate(&self) -> Result<()> {
        if !self.top_rate.is_finite() || self.top_rate <= 0.0 || self.top_rate >= 1.0 {
            return Err(invalid_config(
                "goss.top_rate",
                format!("must be finite and in (0.0, 1.0), got {}", self.top_rate),
            ));
        }
        if !self.other_rate.is_finite() || self.other_rate <= 0.0 || self.other_rate >= 1.0 {
            return Err(invalid_config(
                "goss.other_rate",
                format!("must be finite and in (0.0, 1.0), got {}", self.other_rate),
            ));
        }
        if self.top_rate + self.other_rate >= 1.0 {
            return Err(invalid_config(
                "goss",
                format!(
                    "top_rate ({}) + other_rate ({}) must be < 1.0",
                    self.top_rate, self.other_rate
                ),
            ));
        }
        Ok(())
    }
}

/// Leaf weight and categorical split regularization hyperparameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RegularizationConfig {
    /// L1 leaf weight penalty (`>= 0.0`, finite).
    pub reg_alpha: f64,
    /// L2 leaf weight penalty (`>= 0.0`, finite).
    pub reg_lambda: f64,
    /// Optional absolute cap on leaf weight step (`> 0.0` finite when `Some`; use `None` for unconstrained).
    pub max_delta_step: Option<f64>,
    /// Parent-child leaf smoothing strength (`>= 0.0`, finite; requires `min_child_samples >= 2` when `> 0.0`).
    pub path_smooth: f64,
    /// L2 regularization specifically for categorical split evaluation (`>= 0.0`, finite).
    pub cat_l2: f64,
    /// Smoothing prior for categorical Fisher ordering (`>= 0.0`, finite).
    pub cat_smooth: f64,
    /// Maximum category cardinality evaluated via one-vs-rest splits (`>= 1`).
    pub max_cat_to_onehot: u32,
    /// Minimum sample count required in each categorical split group (`>= 1`).
    pub min_data_per_group: u32,
    /// Maximum prefix split cuts evaluated in Fisher categorical sorting (`>= 1`).
    pub max_cat_threshold: u32,
}

impl Default for RegularizationConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl RegularizationConfig {
    /// Creates a default [`RegularizationConfig`].
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            reg_alpha: 0.0,
            reg_lambda: 0.0,
            max_delta_step: None,
            path_smooth: 0.0,
            cat_l2: 10.0,
            cat_smooth: 10.0,
            max_cat_to_onehot: 4,
            min_data_per_group: 1,
            max_cat_threshold: 32,
        }
    }

    /// Sets the L1 leaf weight regularization penalty (`>= 0.0`, finite).
    #[inline]
    #[must_use]
    pub const fn with_reg_alpha(mut self, reg_alpha: f64) -> Self {
        self.reg_alpha = reg_alpha;
        self
    }

    /// Sets the L2 leaf weight regularization penalty (`>= 0.0`, finite).
    #[inline]
    #[must_use]
    pub const fn with_reg_lambda(mut self, reg_lambda: f64) -> Self {
        self.reg_lambda = reg_lambda;
        self
    }

    /// Sets the optional absolute leaf step cap (`> 0.0` finite when `Some`).
    #[inline]
    #[must_use]
    pub fn with_max_delta_step(mut self, max_delta_step: impl Into<Option<f64>>) -> Self {
        self.max_delta_step = max_delta_step.into();
        self
    }

    /// Sets the parent-child leaf smoothing strength (`>= 0.0`, finite).
    #[inline]
    #[must_use]
    pub const fn with_path_smooth(mut self, path_smooth: f64) -> Self {
        self.path_smooth = path_smooth;
        self
    }

    /// Sets the L2 regularization specifically for categorical split evaluation (`>= 0.0`, finite).
    #[inline]
    #[must_use]
    pub const fn with_cat_l2(mut self, cat_l2: f64) -> Self {
        self.cat_l2 = cat_l2;
        self
    }

    /// Sets the smoothing prior for categorical Fisher ordering (`>= 0.0`, finite).
    #[inline]
    #[must_use]
    pub const fn with_cat_smooth(mut self, cat_smooth: f64) -> Self {
        self.cat_smooth = cat_smooth;
        self
    }

    /// Sets the maximum category cardinality evaluated via one-vs-rest splits (`>= 1`).
    #[inline]
    #[must_use]
    pub const fn with_max_cat_to_onehot(mut self, max_cat_to_onehot: u32) -> Self {
        self.max_cat_to_onehot = max_cat_to_onehot;
        self
    }

    /// Sets the minimum sample count required in each categorical split group (`>= 1`).
    #[inline]
    #[must_use]
    pub const fn with_min_data_per_group(mut self, min_data_per_group: u32) -> Self {
        self.min_data_per_group = min_data_per_group;
        self
    }

    /// Sets the maximum prefix split cuts evaluated in Fisher categorical sorting (`>= 1`).
    #[inline]
    #[must_use]
    pub const fn with_max_cat_threshold(mut self, max_cat_threshold: u32) -> Self {
        self.max_cat_threshold = max_cat_threshold;
        self
    }

    /// Validates standalone regularization invariants.
    pub fn validate(&self) -> Result<()> {
        validate_non_negative_finite("reg_alpha", self.reg_alpha)?;
        validate_non_negative_finite("reg_lambda", self.reg_lambda)?;
        if let Some(step) = self.max_delta_step {
            validate_positive_finite("max_delta_step", step)?;
        }
        validate_non_negative_finite("path_smooth", self.path_smooth)?;
        validate_non_negative_finite("cat_l2", self.cat_l2)?;
        validate_non_negative_finite("cat_smooth", self.cat_smooth)?;
        if self.max_cat_to_onehot == 0 {
            return Err(invalid_config("max_cat_to_onehot", "must be >= 1, got 0"));
        }
        if self.min_data_per_group == 0 {
            return Err(invalid_config("min_data_per_group", "must be >= 1, got 0"));
        }
        if self.max_cat_threshold == 0 {
            return Err(invalid_config("max_cat_threshold", "must be >= 1, got 0"));
        }
        Ok(())
    }
}

/// Sample-level `(grad, hess)` storage precision selector.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GradHessPrecision {
    /// Fast 8-byte `(f32, f32)` sample gradients accumulated into `f64` `HistBin`s (default).
    #[default]
    F32,
    /// High-precision 16-byte `(f64, f64)` sample gradients accumulated into `f64` `HistBin`s.
    F64,
}

/// DART (Dropouts meet Multiple Additive Regression Trees) configuration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DartConfig {
    /// Probability of dropping each previous boosting iteration (`[0.0, 1.0]`, default `0.1`).
    pub drop_rate: f64,
    /// Optional cap on maximum dropped iterations per round (`Some(k >= 1)` or `None` for unlimited; default `Some(50)`).
    pub max_drop: Option<u32>,
    /// Probability of skipping dropout completely on a given round (`[0.0, 1.0]`, default `0.5`).
    pub skip_drop: f64,
    /// When `true`, sample dropped iterations uniformly rather than weighted by iteration weight (default `false`).
    pub uniform_drop: bool,
    /// When `true`, use XGBoost DART scaling `lr / (k + 1)` and `k / (k + 1)` instead of LightGBM `lr / (k + lr)` and `k / (k + lr)` (default `false`).
    pub xgboost_dart_mode: bool,
    /// Optional independent PRNG seed for DART tree dropout (`None` derives from `determinism.seed`).
    pub drop_seed: Option<u64>,
}

impl Default for DartConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl DartConfig {
    /// Creates a default [`DartConfig`] (`drop_rate = 0.1`, `max_drop = Some(50)`, `skip_drop = 0.5`).
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            drop_rate: 0.1,
            max_drop: Some(50),
            skip_drop: 0.5,
            uniform_drop: false,
            xgboost_dart_mode: false,
            drop_seed: None,
        }
    }

    /// Sets the per-iteration dropout probability in `[0.0, 1.0]`.
    #[inline]
    #[must_use]
    pub const fn with_drop_rate(mut self, drop_rate: f64) -> Self {
        self.drop_rate = drop_rate;
        self
    }

    /// Sets the optional maximum number of dropped iterations per round (`Some(k >= 1)` or `None`).
    #[inline]
    #[must_use]
    pub fn with_max_drop(mut self, max_drop: impl Into<Option<u32>>) -> Self {
        self.max_drop = max_drop.into();
        self
    }

    /// Sets the probability of skipping dropout on a given round in `[0.0, 1.0]`.
    #[inline]
    #[must_use]
    pub const fn with_skip_drop(mut self, skip_drop: f64) -> Self {
        self.skip_drop = skip_drop;
        self
    }

    /// Enables or disables uniform dropout sampling across prior iterations.
    #[inline]
    #[must_use]
    pub const fn with_uniform_drop(mut self, uniform_drop: bool) -> Self {
        self.uniform_drop = uniform_drop;
        self
    }

    /// Enables or disables XGBoost DART normalization (`lr / (k + 1)` vs LightGBM `lr / (k + lr)`).
    #[inline]
    #[must_use]
    pub const fn with_xgboost_dart_mode(mut self, xgboost_dart_mode: bool) -> Self {
        self.xgboost_dart_mode = xgboost_dart_mode;
        self
    }

    /// Sets an explicit PRNG seed for DART dropout sampling.
    #[inline]
    #[must_use]
    pub fn with_drop_seed(mut self, drop_seed: impl Into<Option<u64>>) -> Self {
        self.drop_seed = drop_seed.into();
        self
    }

    /// Validates all DART hyperparameters strictly without clamping.
    pub fn validate(&self) -> Result<()> {
        if !self.drop_rate.is_finite() || self.drop_rate < 0.0 || self.drop_rate > 1.0 {
            return Err(invalid_config(
                "dart.drop_rate",
                format!("must be finite and in [0.0, 1.0], got {}", self.drop_rate),
            ));
        }
        if let Some(0) = self.max_drop {
            return Err(invalid_config(
                "dart.max_drop",
                "must be >= 1 when Some, got 0",
            ));
        }
        if !self.skip_drop.is_finite() || self.skip_drop < 0.0 || self.skip_drop > 1.0 {
            return Err(invalid_config(
                "dart.skip_drop",
                format!("must be finite and in [0.0, 1.0], got {}", self.skip_drop),
            ));
        }
        Ok(())
    }
}

/// Top-level boosting algorithm mode.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum BoostingType {
    /// Standard sequential gradient boosting decision trees (default).
    #[default]
    Gbdt,
    /// Random-Forest-style bagged tree averaging at fixed initial margins (requires row or feature subsampling).
    Rf,
    /// Dropouts meet Multiple Additive Regression Trees (DART).
    Dart(DartConfig),
}

impl BoostingType {
    /// Validates mode-specific hyperparameters.
    pub fn validate(&self) -> Result<()> {
        match self {
            Self::Gbdt | Self::Rf => Ok(()),
            Self::Dart(dart) => dart.validate(),
        }
    }
}

/// Built-in loss objective specification.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum ObjectiveSpec {
    /// Mean squared error (L2 regression).
    #[default]
    L2,
    /// Mean absolute error (L1 regression).
    L1,
    /// Mean absolute percentage error regression with `max(1.0, |y_i|)` denominator guard.
    Mape,
    /// Pseudo-Huber / Huber regression with transition threshold `delta > 0.0`.
    Huber {
        /// Positive finite transition threshold.
        delta: f64,
    },
    /// Quantile (pinball) loss with quantile `alpha` in `(0.0, 1.0)`.
    Quantile {
        /// Target quantile strictly between `0.0` and `1.0`.
        alpha: f64,
    },
    /// Poisson count regression with positive step bound `max_delta_step > 0.0`.
    Poisson {
        /// Positive finite maximum step size per tree.
        max_delta_step: f64,
    },
    /// Tweedie compound Poisson-Gamma regression with `1.0 < variance_power < 2.0`.
    Tweedie {
        /// Variance power strictly between `1.0` and `2.0`.
        variance_power: f64,
    },
    /// Gamma deviance regression with log link (`y_i > 0.0`).
    Gamma,
    /// Multi-target squared-error regression (`num_targets >= 2`).
    MultiRMSE {
        /// Number of continuous target outputs (`>= 2`).
        num_targets: usize,
    },
    /// Joint multi-quantile (pinball) regression with strictly ascending `alphas` in `(0.0, 1.0)`.
    MultiQuantile {
        /// Strictly ascending target quantiles in `(0.0, 1.0)`.
        alphas: Vec<f64>,
    },
    /// Heteroscedastic Gaussian negative log-likelihood predicting `[mu, log_sigma]`.
    NormalNLL,
    /// Binary logistic cross-entropy loss.
    BinaryLogLoss,
    /// Multiclass softmax cross-entropy loss (`num_classes >= 3`).
    MulticlassSoftmax {
        /// Number of target classes (use `BinaryLogLoss` for 2 classes).
        num_classes: u32,
    },
    /// Multiclass one-vs-all independent binary logistic cross-entropy loss (`num_classes >= 3`).
    MulticlassOva {
        /// Number of target classes (use `BinaryLogLoss` for 2 classes).
        num_classes: u32,
    },
    /// Pairwise LambdaRank optimizing NDCG@`ndcg_truncation` (`>= 1`).
    LambdaRank {
        /// NDCG evaluation cutoff (`>= 1`).
        ndcg_truncation: u32,
    },
    /// Cross-entropy NDCG listwise ranking loss (Bruch 2020 / LightGBM `rank_xendcg`).
    XeNdcg {
        /// Optional NDCG evaluation cutoff (`Some(k >= 1)` or `None` for full-group NDCG).
        ndcg_truncation: Option<u32>,
    },
}

impl ObjectiveSpec {
    /// Validates objective-specific hyperparameters.
    pub fn validate(&self) -> Result<()> {
        match self {
            Self::L2
            | Self::L1
            | Self::Mape
            | Self::Gamma
            | Self::NormalNLL
            | Self::BinaryLogLoss => Ok(()),
            Self::Huber { delta } => validate_positive_finite("delta", *delta),
            Self::Quantile { alpha } => {
                if !alpha.is_finite() || *alpha <= 0.0 || *alpha >= 1.0 {
                    return Err(invalid_config(
                        "alpha",
                        format!("must be finite and in (0.0, 1.0), got {alpha}"),
                    ));
                }
                Ok(())
            }
            Self::Poisson { max_delta_step } => {
                validate_positive_finite("max_delta_step", *max_delta_step)
            }
            Self::Tweedie { variance_power } => {
                if !variance_power.is_finite() || *variance_power <= 1.0 || *variance_power >= 2.0 {
                    return Err(invalid_config(
                        "variance_power",
                        format!("must be finite and in (1.0, 2.0), got {variance_power}"),
                    ));
                }
                Ok(())
            }
            Self::MultiRMSE { num_targets } => {
                if *num_targets < 2 {
                    return Err(invalid_config(
                        "num_targets",
                        format!(
                            "must be >= 2 for MultiRMSE (use L2 for 1 target), got {num_targets}"
                        ),
                    ));
                }
                Ok(())
            }
            Self::MultiQuantile { alphas } => {
                if alphas.is_empty() {
                    return Err(invalid_config(
                        "alphas",
                        "must contain at least 1 quantile in (0.0, 1.0)",
                    ));
                }
                for (idx, &alpha) in alphas.iter().enumerate() {
                    if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
                        return Err(invalid_config(
                            "alphas",
                            format!("alphas[{idx}] must be finite and in (0.0, 1.0), got {alpha}"),
                        ));
                    }
                    if idx > 0 && alphas[idx - 1] >= alpha {
                        return Err(invalid_config(
                            "alphas",
                            format!(
                                "alphas must be strictly ascending: alphas[{}] ({}) >= alphas[{idx}] ({alpha})",
                                idx - 1,
                                alphas[idx - 1]
                            ),
                        ));
                    }
                }
                Ok(())
            }
            Self::MulticlassSoftmax { num_classes } => {
                if *num_classes < 3 {
                    return Err(invalid_config(
                        "num_classes",
                        format!(
                            "must be >= 3 for MulticlassSoftmax (use BinaryLogLoss for 2 classes), got {num_classes}"
                        ),
                    ));
                }
                Ok(())
            }
            Self::MulticlassOva { num_classes } => {
                if *num_classes < 3 {
                    return Err(invalid_config(
                        "num_classes",
                        format!(
                            "must be >= 3 for MulticlassOva (use BinaryLogLoss for 2 classes), got {num_classes}"
                        ),
                    ));
                }
                Ok(())
            }
            Self::LambdaRank { ndcg_truncation } => {
                if *ndcg_truncation == 0 {
                    return Err(invalid_config("ndcg_truncation", "must be >= 1, got 0"));
                }
                Ok(())
            }
            Self::XeNdcg { ndcg_truncation } => {
                if let Some(0) = ndcg_truncation {
                    return Err(invalid_config(
                        "ndcg_truncation",
                        "must be >= 1 when Some, got 0",
                    ));
                }
                Ok(())
            }
        }
    }
}

/// Top-level validated gradient boosting configuration.
///
/// Every field is public for direct inspection or struct-literal initialization, and
/// ergonomic fluent constructors and `.with_*()` builders are provided for every
/// objective and hyperparameter. Invalid values are rejected explicitly by
/// [`BoostingConfig::validate`] without silent clamping.
///
/// # Example
///
/// ```
/// use arborsum_core::{BoostingConfig, GossConfig, ParallelMode};
///
/// let cfg = BoostingConfig::binary()
///     .with_n_estimators(200)
///     .with_learning_rate(0.05)
///     .with_leaf_wise(63, Some(8))
///     .with_reg_lambda(1.0)
///     .with_goss(GossConfig::new(0.2, 0.1))
///     .with_threads(4)
///     .with_parallel_mode(ParallelMode::Auto)
///     .with_seed(42)
///     .with_deterministic(true)
///     .with_early_stopping_rounds(20);
///
/// assert!(cfg.validate().is_ok());
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct BoostingConfig {
    /// Training loss objective.
    pub objective: ObjectiveSpec,
    /// Number of boosting iterations (`>= 1`).
    pub n_estimators: u32,
    /// Shrinkage factor applied to each tree (`> 0.0`, finite).
    pub learning_rate: f64,
    /// Row subsampling fraction per iteration (`(0.0, 1.0]`, finite).
    pub subsample: f64,
    /// Feature subsampling fraction per tree (`(0.0, 1.0]`, finite).
    pub colsample_bytree: f64,
    /// Feature subsampling fraction per split node (`(0.0, 1.0]`, finite).
    pub colsample_bynode: f64,
    /// Feature quantization and bundling settings.
    pub binning: BinningConfig,
    /// Tree growth policy and split eligibility constraints.
    pub growth: TreeGrowthConfig,
    /// Leaf and categorical regularization parameters.
    pub regularization: RegularizationConfig,
    /// Parallel thread-pool settings.
    pub parallelism: ParallelismConfig,
    /// Seed and determinism controls.
    pub determinism: DeterminismConfig,
    /// Optional Gradient-based One-Side Sampling configuration (mutually exclusive with `subsample < 1.0`).
    pub goss: Option<GossConfig>,
    /// Optional per-feature monotone constraints in `{-1, 0, +1}`.
    pub monotone_constraints: Option<Vec<i8>>,
    /// Optional feature interaction constraint groups (each group must be non-empty).
    pub interaction_constraints: Option<Vec<Vec<usize>>>,
    /// Optional validation early-stopping patience in boosting rounds (`>= 1` when `Some`).
    pub early_stopping_rounds: Option<u32>,
    /// Boosting algorithm mode (`Gbdt`, `Rf`, or `Dart`).
    pub boosting: BoostingType,
    /// Sample-level gradient storage precision (`F32` default or high-precision `F64`).
    pub grad_hess_precision: GradHessPrecision,
    /// Multi-output tree layout strategy (`SeparateTrees` default or `VectorLeaf`).
    pub multi_output_strategy: MultiOutputStrategy,
}

impl Default for BoostingConfig {
    fn default() -> Self {
        Self {
            objective: ObjectiveSpec::default(),
            n_estimators: 100,
            learning_rate: 0.1,
            subsample: 1.0,
            colsample_bytree: 1.0,
            colsample_bynode: 1.0,
            binning: BinningConfig::default(),
            growth: TreeGrowthConfig::default(),
            regularization: RegularizationConfig::default(),
            parallelism: ParallelismConfig::default(),
            determinism: DeterminismConfig::default(),
            goss: None,
            monotone_constraints: None,
            interaction_constraints: None,
            early_stopping_rounds: None,
            boosting: BoostingType::default(),
            grad_hess_precision: GradHessPrecision::default(),
            multi_output_strategy: MultiOutputStrategy::default(),
        }
    }
}

impl BoostingConfig {
    /// Creates an L2 (mean squared error) regression configuration.
    #[inline]
    #[must_use]
    pub fn l2() -> Self {
        Self::default().with_objective(ObjectiveSpec::L2)
    }

    /// Creates an L1 (mean absolute error) regression configuration.
    #[inline]
    #[must_use]
    pub fn l1() -> Self {
        Self::default().with_objective(ObjectiveSpec::L1)
    }

    /// Creates a MAPE (mean absolute percentage error) regression configuration.
    #[inline]
    #[must_use]
    pub fn mape() -> Self {
        Self::default().with_objective(ObjectiveSpec::Mape)
    }

    /// Creates a Huber regression configuration with positive finite transition threshold `delta`.
    #[inline]
    #[must_use]
    pub fn huber(delta: f64) -> Self {
        Self::default().with_objective(ObjectiveSpec::Huber { delta })
    }

    /// Creates a quantile (pinball) regression configuration with `alpha` in `(0.0, 1.0)`.
    #[inline]
    #[must_use]
    pub fn quantile(alpha: f64) -> Self {
        Self::default().with_objective(ObjectiveSpec::Quantile { alpha })
    }

    /// Creates a Poisson count regression configuration with positive `max_delta_step`.
    #[inline]
    #[must_use]
    pub fn poisson(max_delta_step: f64) -> Self {
        Self::default().with_objective(ObjectiveSpec::Poisson { max_delta_step })
    }

    /// Creates a Tweedie regression configuration with `variance_power` strictly in `(1.0, 2.0)`.
    #[inline]
    #[must_use]
    pub fn tweedie(variance_power: f64) -> Self {
        Self::default().with_objective(ObjectiveSpec::Tweedie { variance_power })
    }

    /// Creates a Gamma deviance regression configuration with log link (`y_i > 0.0`).
    #[inline]
    #[must_use]
    pub fn gamma() -> Self {
        Self::default().with_objective(ObjectiveSpec::Gamma)
    }

    /// Creates a multi-target squared-error regression configuration (`num_targets >= 2`).
    #[inline]
    #[must_use]
    pub fn multi_rmse(num_targets: usize) -> Self {
        Self::default().with_objective(ObjectiveSpec::MultiRMSE { num_targets })
    }

    /// Creates a joint multi-quantile regression configuration with strictly ascending `alphas`.
    #[inline]
    #[must_use]
    pub fn multi_quantile(alphas: Vec<f64>) -> Self {
        Self::default().with_objective(ObjectiveSpec::MultiQuantile { alphas })
    }

    /// Creates a heteroscedastic Gaussian NLL configuration predicting `[mu, log_sigma]`.
    #[inline]
    #[must_use]
    pub fn normal_nll() -> Self {
        Self::default().with_objective(ObjectiveSpec::NormalNLL)
    }

    /// Creates a binary logistic cross-entropy classification configuration.
    #[inline]
    #[must_use]
    pub fn binary() -> Self {
        Self::default().with_objective(ObjectiveSpec::BinaryLogLoss)
    }

    /// Creates a multiclass softmax cross-entropy configuration (`num_classes >= 3`).
    #[inline]
    #[must_use]
    pub fn multiclass(num_classes: u32) -> Self {
        Self::default().with_objective(ObjectiveSpec::MulticlassSoftmax { num_classes })
    }

    /// Creates a multiclass one-vs-all binary logistic cross-entropy configuration (`num_classes >= 3`).
    #[inline]
    #[must_use]
    pub fn multiclass_ova(num_classes: u32) -> Self {
        Self::default().with_objective(ObjectiveSpec::MulticlassOva { num_classes })
    }

    /// Creates a pairwise LambdaRank configuration optimizing NDCG@`ndcg_truncation` (`>= 1`).
    #[inline]
    #[must_use]
    pub fn lambdarank(ndcg_truncation: u32) -> Self {
        Self::default().with_objective(ObjectiveSpec::LambdaRank { ndcg_truncation })
    }

    /// Creates a listwise XE-NDCG ranking configuration evaluating full-group NDCG (`ndcg_truncation = None`).
    #[inline]
    #[must_use]
    pub fn xendcg() -> Self {
        Self::default().with_objective(ObjectiveSpec::XeNdcg {
            ndcg_truncation: None,
        })
    }

    /// Creates a listwise XE-NDCG ranking configuration optimizing NDCG@`ndcg_truncation` (`>= 1`).
    #[inline]
    #[must_use]
    pub fn xendcg_at(ndcg_truncation: u32) -> Self {
        Self::default().with_objective(ObjectiveSpec::XeNdcg {
            ndcg_truncation: Some(ndcg_truncation),
        })
    }

    /// Sets the training loss objective.
    #[inline]
    #[must_use]
    pub fn with_objective(mut self, objective: ObjectiveSpec) -> Self {
        self.objective = objective;
        self
    }

    /// Sets the number of boosting iterations (`>= 1`).
    #[inline]
    #[must_use]
    pub fn with_n_estimators(mut self, n_estimators: u32) -> Self {
        self.n_estimators = n_estimators;
        self
    }

    /// Sets the per-tree shrinkage factor (`> 0.0`, finite).
    #[inline]
    #[must_use]
    pub fn with_learning_rate(mut self, learning_rate: f64) -> Self {
        self.learning_rate = learning_rate;
        self
    }

    /// Sets the row subsampling fraction per iteration (`(0.0, 1.0]`, finite).
    #[inline]
    #[must_use]
    pub fn with_subsample(mut self, subsample: f64) -> Self {
        self.subsample = subsample;
        self
    }

    /// Sets the feature subsampling fraction per tree (`(0.0, 1.0]`, finite).
    #[inline]
    #[must_use]
    pub fn with_colsample_bytree(mut self, colsample_bytree: f64) -> Self {
        self.colsample_bytree = colsample_bytree;
        self
    }

    /// Sets the feature subsampling fraction per split node (`(0.0, 1.0]`, finite).
    #[inline]
    #[must_use]
    pub fn with_colsample_bynode(mut self, colsample_bynode: f64) -> Self {
        self.colsample_bynode = colsample_bynode;
        self
    }

    /// Configures leaf-wise (best-first) tree growth with `num_leaves` and optional `max_depth`.
    #[inline]
    #[must_use]
    pub fn with_leaf_wise(mut self, num_leaves: u32, max_depth: impl Into<Option<u32>>) -> Self {
        self.growth = self.growth.with_leaf_wise(num_leaves, max_depth);
        self
    }

    /// Configures depth-wise (level-by-level) tree growth with `max_depth` and optional `max_leaves`.
    #[inline]
    #[must_use]
    pub fn with_depth_wise(mut self, max_depth: u32, max_leaves: impl Into<Option<u32>>) -> Self {
        self.growth = self.growth.with_depth_wise(max_depth, max_leaves);
        self
    }

    /// Configures symmetric (oblivious) tree growth with `depth` in `1..=MAX_OBLIVIOUS_DEPTH`.
    #[inline]
    #[must_use]
    pub fn with_oblivious(mut self, depth: usize) -> Self {
        self.growth = self.growth.with_oblivious(depth);
        self
    }

    /// Sets the minimum integer sample count per child leaf (`>= 1`).
    #[inline]
    #[must_use]
    pub fn with_min_child_samples(mut self, min_child_samples: u32) -> Self {
        self.growth.min_child_samples = min_child_samples;
        self
    }

    /// Sets the minimum Hessian sum per child leaf (`>= 0.0`, finite).
    #[inline]
    #[must_use]
    pub fn with_min_child_weight(mut self, min_child_weight: f64) -> Self {
        self.growth.min_child_weight = min_child_weight;
        self
    }

    /// Sets the minimum split gain required to accept a split (`>= 0.0`, finite).
    #[inline]
    #[must_use]
    pub fn with_min_split_gain(mut self, min_split_gain: f64) -> Self {
        self.growth.min_split_gain = min_split_gain;
        self
    }

    /// Sets the L1 leaf weight penalty (`>= 0.0`, finite).
    #[inline]
    #[must_use]
    pub fn with_reg_alpha(mut self, reg_alpha: f64) -> Self {
        self.regularization.reg_alpha = reg_alpha;
        self
    }

    /// Sets the L2 leaf weight penalty (`>= 0.0`, finite).
    #[inline]
    #[must_use]
    pub fn with_reg_lambda(mut self, reg_lambda: f64) -> Self {
        self.regularization.reg_lambda = reg_lambda;
        self
    }

    /// Sets the optional absolute cap on leaf weight steps (`> 0.0` finite when `Some`).
    #[inline]
    #[must_use]
    pub fn with_max_delta_step(mut self, max_delta_step: impl Into<Option<f64>>) -> Self {
        self.regularization.max_delta_step = max_delta_step.into();
        self
    }

    /// Sets the parent-child leaf smoothing strength (`>= 0.0`, finite).
    #[inline]
    #[must_use]
    pub fn with_path_smooth(mut self, path_smooth: f64) -> Self {
        self.regularization.path_smooth = path_smooth;
        self
    }

    /// Sets the maximum number of histogram bins per feature (`2..=65535`).
    #[inline]
    #[must_use]
    pub fn with_max_bin(mut self, max_bin: u16) -> Self {
        self.binning.max_bin = max_bin;
        self
    }

    /// Enables or disables Exclusive Feature Bundling (EFB) for sparse columns.
    #[inline]
    #[must_use]
    pub fn with_efb(mut self, enable_efb: bool) -> Self {
        self.binning.enable_efb = enable_efb;
        self
    }

    /// Sets the execution thread count (`None` auto-detects; `Some(0)` rejected on validate).
    #[inline]
    #[must_use]
    pub fn with_threads(mut self, num_threads: impl Into<Option<usize>>) -> Self {
        self.parallelism.num_threads = num_threads.into();
        self
    }

    /// Sets the histogram parallelization mode (`Auto`, `ForceColWise`, or `ForceRowWise`).
    #[inline]
    #[must_use]
    pub fn with_parallel_mode(mut self, mode: ParallelMode) -> Self {
        self.parallelism.mode = mode;
        self
    }

    /// Sets the master PRNG seed.
    #[inline]
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.determinism.seed = seed;
        self
    }

    /// Enables or disables bit-identical `1T == NT` deterministic execution.
    #[inline]
    #[must_use]
    pub fn with_deterministic(mut self, deterministic: bool) -> Self {
        self.determinism.deterministic = deterministic;
        self
    }

    /// Configures Gradient-based One-Side Sampling (mutually exclusive with `subsample < 1.0`).
    #[inline]
    #[must_use]
    pub fn with_goss(mut self, goss: impl Into<Option<GossConfig>>) -> Self {
        self.goss = goss.into();
        self
    }

    /// Sets optional per-feature monotone constraints in `{-1, 0, +1}`.
    #[inline]
    #[must_use]
    pub fn with_monotone_constraints(mut self, constraints: impl Into<Option<Vec<i8>>>) -> Self {
        self.monotone_constraints = constraints.into();
        self
    }

    /// Sets optional feature interaction constraint groups (each group must be non-empty).
    #[inline]
    #[must_use]
    pub fn with_interaction_constraints(
        mut self,
        constraints: impl Into<Option<Vec<Vec<usize>>>>,
    ) -> Self {
        self.interaction_constraints = constraints.into();
        self
    }

    /// Sets optional validation early-stopping patience in boosting rounds (`>= 1` when `Some`).
    #[inline]
    #[must_use]
    pub fn with_early_stopping_rounds(mut self, rounds: impl Into<Option<u32>>) -> Self {
        self.early_stopping_rounds = rounds.into();
        self
    }

    /// Replaces the full [`BinningConfig`].
    #[inline]
    #[must_use]
    pub fn with_binning(mut self, binning: BinningConfig) -> Self {
        self.binning = binning;
        self
    }

    /// Replaces the full [`TreeGrowthConfig`].
    #[inline]
    #[must_use]
    pub fn with_growth(mut self, growth: TreeGrowthConfig) -> Self {
        self.growth = growth;
        self
    }

    /// Replaces the full [`RegularizationConfig`].
    #[inline]
    #[must_use]
    pub fn with_regularization(mut self, regularization: RegularizationConfig) -> Self {
        self.regularization = regularization;
        self
    }

    /// Replaces the full [`ParallelismConfig`].
    #[inline]
    #[must_use]
    pub fn with_parallelism(mut self, parallelism: ParallelismConfig) -> Self {
        self.parallelism = parallelism;
        self
    }

    /// Replaces the full [`DeterminismConfig`].
    #[inline]
    #[must_use]
    pub fn with_determinism(mut self, determinism: DeterminismConfig) -> Self {
        self.determinism = determinism;
        self
    }

    /// Sets the boosting algorithm mode (`Gbdt`, `Rf`, or `Dart`).
    #[inline]
    #[must_use]
    pub fn with_boosting(mut self, boosting: BoostingType) -> Self {
        self.boosting = boosting;
        self
    }

    /// Selects Random-Forest-style bagged tree averaging ([`BoostingType::Rf`]).
    #[inline]
    #[must_use]
    pub fn with_rf(mut self) -> Self {
        self.boosting = BoostingType::Rf;
        self
    }

    /// Selects DART tree-dropout boosting ([`BoostingType::Dart`]).
    #[inline]
    #[must_use]
    pub fn with_dart(mut self, dart: DartConfig) -> Self {
        self.boosting = BoostingType::Dart(dart);
        self
    }

    /// Sets the sample-level gradient storage precision (`F32` default or `F64`).
    #[inline]
    #[must_use]
    pub fn with_grad_hess_precision(mut self, precision: GradHessPrecision) -> Self {
        self.grad_hess_precision = precision;
        self
    }

    /// Sets the multi-output tree layout strategy (`SeparateTrees` default or `VectorLeaf`).
    #[inline]
    #[must_use]
    pub fn with_multi_output_strategy(mut self, strategy: MultiOutputStrategy) -> Self {
        self.multi_output_strategy = strategy;
        self
    }

    /// Validates all nested configurations and cross-field constraints.
    pub fn validate(&self) -> Result<()> {
        self.objective.validate()?;
        self.boosting.validate()?;
        if self.n_estimators == 0 {
            return Err(invalid_config("n_estimators", "must be >= 1, got 0"));
        }
        validate_positive_finite("learning_rate", self.learning_rate)?;
        validate_unit_open_closed("subsample", self.subsample)?;
        validate_unit_open_closed("colsample_bytree", self.colsample_bytree)?;
        validate_unit_open_closed("colsample_bynode", self.colsample_bynode)?;
        self.binning.validate()?;
        self.growth.validate()?;
        self.regularization.validate()?;
        self.parallelism.validate()?;
        self.determinism.validate()?;

        if let Some(goss) = &self.goss {
            goss.validate()?;
            if self.subsample < 1.0 {
                return Err(invalid_config(
                    "goss",
                    "cannot combine goss with stochastic subsample < 1.0",
                ));
            }
            match self.boosting {
                BoostingType::Gbdt => {}
                BoostingType::Rf => {
                    return Err(invalid_config(
                        "goss",
                        "cannot combine goss with BoostingType::Rf",
                    ));
                }
                BoostingType::Dart(_) => {
                    return Err(invalid_config(
                        "goss",
                        "cannot combine goss with BoostingType::Dart",
                    ));
                }
            }
        }
        match self.boosting {
            BoostingType::Gbdt => {}
            BoostingType::Rf => {
                if self.subsample >= 1.0
                    && self.colsample_bytree >= 1.0
                    && self.colsample_bynode >= 1.0
                {
                    return Err(invalid_config(
                        "boosting",
                        "BoostingType::Rf requires row subsampling (subsample < 1.0) or feature subsampling (colsample_bytree < 1.0 or colsample_bynode < 1.0)",
                    ));
                }
            }
            BoostingType::Dart(_) => {
                if self.early_stopping_rounds.is_some() {
                    return Err(invalid_config(
                        "early_stopping_rounds",
                        "early_stopping_rounds is not supported with BoostingType::Dart because later rounds rescale earlier trees in-place",
                    ));
                }
            }
        }
        if let Some(mc) = &self.monotone_constraints {
            for (idx, &c) in mc.iter().enumerate() {
                if !(-1..=1).contains(&c) {
                    return Err(invalid_config(
                        "monotone_constraints",
                        format!("entry at index {idx} must be in {{-1, 0, 1}}, got {c}"),
                    ));
                }
            }
        }
        if let Some(ic) = &self.interaction_constraints {
            if ic.is_empty() {
                return Err(invalid_config(
                    "interaction_constraints",
                    "must contain at least one group when Some; use None for unconstrained",
                ));
            }
            for (idx, group) in ic.iter().enumerate() {
                if group.is_empty() {
                    return Err(invalid_config(
                        "interaction_constraints",
                        format!("interaction constraint group {idx} must not be empty"),
                    ));
                }
            }
        }
        if let Some(rounds) = self.early_stopping_rounds
            && rounds == 0
        {
            return Err(invalid_config(
                "early_stopping_rounds",
                "must be >= 1 when Some, got 0",
            ));
        }

        if self.regularization.path_smooth > 0.0 && self.growth.min_child_samples < 2 {
            return Err(invalid_config(
                "path_smooth",
                format!(
                    "path_smooth ({}) > 0.0 requires min_child_samples >= 2, got {}",
                    self.regularization.path_smooth, self.growth.min_child_samples
                ),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_invalid_field(result: Result<()>, expected_field: &str) {
        match result {
            Err(ArborError::InvalidConfig { field, .. }) => {
                assert_eq!(field, expected_field);
            }
            other => panic!("expected InvalidConfig on '{expected_field}', got {other:?}"),
        }
    }

    #[test]
    fn default_boosting_config_is_valid() {
        let cfg = BoostingConfig::default();
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn parallelism_accepts_none_and_positive_threads() {
        assert!(ParallelismConfig::default().validate().is_ok());
        assert!(
            ParallelismConfig {
                num_threads: Some(1),
                mode: ParallelMode::ForceColWise,
            }
            .validate()
            .is_ok()
        );
        assert!(
            ParallelismConfig {
                num_threads: Some(16),
                mode: ParallelMode::ForceRowWise,
            }
            .validate()
            .is_ok()
        );
    }

    #[test]
    fn parallelism_rejects_zero_threads() {
        assert_invalid_field(
            ParallelismConfig {
                num_threads: Some(0),
                mode: ParallelMode::Auto,
            }
            .validate(),
            "num_threads",
        );
    }

    #[test]
    fn determinism_accepts_multiples_of_32() {
        assert!(DeterminismConfig::default().validate().is_ok());
        assert!(
            DeterminismConfig {
                seed: 7,
                deterministic: true,
                deterministic_row_block_size: 32,
            }
            .validate()
            .is_ok()
        );
    }

    #[test]
    fn determinism_rejects_zero_and_non_multiples_of_32() {
        for bad in [0, 1, 17, 31, 33, 100] {
            assert_invalid_field(
                DeterminismConfig {
                    seed: 42,
                    deterministic: true,
                    deterministic_row_block_size: bad,
                }
                .validate(),
                "deterministic_row_block_size",
            );
        }
    }

    #[test]
    fn binning_rejects_max_bin_below_two() {
        assert!(BinningConfig::default().validate().is_ok());
        assert!(
            BinningConfig {
                max_bin: 2,
                ..BinningConfig::default()
            }
            .validate()
            .is_ok()
        );
        assert!(
            BinningConfig {
                max_bin: u16::MAX,
                ..BinningConfig::default()
            }
            .validate()
            .is_ok()
        );

        for bad_bin in [0u16, 1u16] {
            assert_invalid_field(
                BinningConfig {
                    max_bin: bad_bin,
                    ..BinningConfig::default()
                }
                .validate(),
                "max_bin",
            );
        }
    }

    #[test]
    fn binning_rejects_zero_min_data_and_subsample() {
        assert_invalid_field(
            BinningConfig {
                min_data_in_bin: 0,
                ..BinningConfig::default()
            }
            .validate(),
            "min_data_in_bin",
        );

        assert_invalid_field(
            BinningConfig {
                subsample_for_bin: 0,
                ..BinningConfig::default()
            }
            .validate(),
            "subsample_for_bin",
        );
    }

    #[test]
    fn binning_rejects_invalid_efb_conflict_rate() {
        assert!(
            BinningConfig {
                max_efb_conflict_rate: 0.0,
                ..BinningConfig::default()
            }
            .validate()
            .is_ok()
        );
        for bad in [-0.1, 0.5, 1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_invalid_field(
                BinningConfig {
                    max_efb_conflict_rate: bad,
                    ..BinningConfig::default()
                }
                .validate(),
                "max_efb_conflict_rate",
            );
        }
    }

    #[test]
    fn binning_rejects_invalid_sparse_threshold() {
        assert!(
            BinningConfig {
                sparse_threshold: 1.0,
                ..BinningConfig::default()
            }
            .validate()
            .is_ok()
        );
        for bad in [0.0, -0.5, 1.01, f64::NAN, f64::INFINITY] {
            assert_invalid_field(
                BinningConfig {
                    sparse_threshold: bad,
                    ..BinningConfig::default()
                }
                .validate(),
                "sparse_threshold",
            );
        }
    }

    #[test]
    fn leaf_wise_policy_validation() {
        assert!(
            TreeGrowthPolicy::LeafWise {
                num_leaves: 2,
                max_depth: Some(1),
            }
            .validate()
            .is_ok()
        );
        assert!(
            TreeGrowthPolicy::LeafWise {
                num_leaves: MAX_LEAF_WISE_LEAVES,
                max_depth: Some(MAX_LEAF_WISE_DEPTH),
            }
            .validate()
            .is_ok()
        );

        for bad_leaves in [0, 1, MAX_LEAF_WISE_LEAVES + 1] {
            assert_invalid_field(
                TreeGrowthPolicy::LeafWise {
                    num_leaves: bad_leaves,
                    max_depth: None,
                }
                .validate(),
                "num_leaves",
            );
        }

        for bad_depth in [MAX_LEAF_WISE_DEPTH + 1, u32::MAX] {
            assert_invalid_field(
                TreeGrowthPolicy::LeafWise {
                    num_leaves: 31,
                    max_depth: Some(bad_depth),
                }
                .validate(),
                "max_depth",
            );
        }
    }

    #[test]
    fn depth_wise_policy_validation() {
        assert!(
            TreeGrowthPolicy::DepthWise {
                max_depth: 6,
                max_leaves: None,
            }
            .validate()
            .is_ok()
        );
        assert!(
            TreeGrowthPolicy::DepthWise {
                max_depth: MAX_DEPTH_WISE_DEPTH,
                max_leaves: Some(64),
            }
            .validate()
            .is_ok()
        );

        for bad_depth in [MAX_DEPTH_WISE_DEPTH + 1, u32::MAX] {
            assert_invalid_field(
                TreeGrowthPolicy::DepthWise {
                    max_depth: bad_depth,
                    max_leaves: None,
                }
                .validate(),
                "max_depth",
            );
        }

        for bad_leaves in [0, 1] {
            assert_invalid_field(
                TreeGrowthPolicy::DepthWise {
                    max_depth: 6,
                    max_leaves: Some(bad_leaves),
                }
                .validate(),
                "max_leaves",
            );
        }
    }

    #[test]
    fn tree_growth_rejects_zero_min_child_samples() {
        assert_invalid_field(
            TreeGrowthConfig {
                min_child_samples: 0,
                ..TreeGrowthConfig::default()
            }
            .validate(),
            "min_child_samples",
        );
    }

    #[test]
    fn tree_growth_rejects_negative_and_non_finite_weight_and_gain() {
        for bad in [-1e-9, f64::NAN, f64::INFINITY] {
            assert_invalid_field(
                TreeGrowthConfig {
                    min_child_weight: bad,
                    ..TreeGrowthConfig::default()
                }
                .validate(),
                "min_child_weight",
            );
        }

        for bad in [-0.01, f64::NAN, f64::INFINITY] {
            assert_invalid_field(
                TreeGrowthConfig {
                    min_split_gain: bad,
                    ..TreeGrowthConfig::default()
                }
                .validate(),
                "min_split_gain",
            );
        }
    }

    #[test]
    fn regularization_rejects_negative_and_non_finite_penalties() {
        assert!(RegularizationConfig::default().validate().is_ok());
        assert!(
            RegularizationConfig {
                max_delta_step: Some(1.0),
                ..RegularizationConfig::default()
            }
            .validate()
            .is_ok()
        );

        for bad in [-1.0, f64::NAN, f64::INFINITY] {
            assert_invalid_field(
                RegularizationConfig {
                    reg_alpha: bad,
                    ..RegularizationConfig::default()
                }
                .validate(),
                "reg_alpha",
            );
            assert_invalid_field(
                RegularizationConfig {
                    reg_lambda: bad,
                    ..RegularizationConfig::default()
                }
                .validate(),
                "reg_lambda",
            );
            assert_invalid_field(
                RegularizationConfig {
                    path_smooth: bad,
                    ..RegularizationConfig::default()
                }
                .validate(),
                "path_smooth",
            );
            assert_invalid_field(
                RegularizationConfig {
                    cat_l2: bad,
                    ..RegularizationConfig::default()
                }
                .validate(),
                "cat_l2",
            );
            assert_invalid_field(
                RegularizationConfig {
                    cat_smooth: bad,
                    ..RegularizationConfig::default()
                }
                .validate(),
                "cat_smooth",
            );
        }
    }

    #[test]
    fn regularization_rejects_non_positive_max_delta_step_and_zero_onehot() {
        for bad_step in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert_invalid_field(
                RegularizationConfig {
                    max_delta_step: Some(bad_step),
                    ..RegularizationConfig::default()
                }
                .validate(),
                "max_delta_step",
            );
        }

        assert_invalid_field(
            RegularizationConfig {
                max_cat_to_onehot: 0,
                ..RegularizationConfig::default()
            }
            .validate(),
            "max_cat_to_onehot",
        );
    }

    #[test]
    fn boosting_cross_field_path_smooth_requires_min_child_samples_ge_2() {
        let mut cfg = BoostingConfig::default();
        cfg.regularization.path_smooth = 1.0;
        cfg.growth.min_child_samples = 1;
        assert_invalid_field(cfg.validate(), "path_smooth");

        cfg.growth.min_child_samples = 2;
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn boosting_rejects_zero_estimators_and_non_positive_learning_rate() {
        assert_invalid_field(
            BoostingConfig {
                n_estimators: 0,
                ..BoostingConfig::default()
            }
            .validate(),
            "n_estimators",
        );

        for bad in [0.0, -0.1, f64::NAN, f64::INFINITY] {
            assert_invalid_field(
                BoostingConfig {
                    learning_rate: bad,
                    ..BoostingConfig::default()
                }
                .validate(),
                "learning_rate",
            );
        }
    }

    #[test]
    fn boosting_rejects_out_of_range_subsampling_fractions() {
        for bad in [0.0, -0.1, 1.1, f64::NAN, f64::INFINITY] {
            assert_invalid_field(
                BoostingConfig {
                    subsample: bad,
                    ..BoostingConfig::default()
                }
                .validate(),
                "subsample",
            );
            assert_invalid_field(
                BoostingConfig {
                    colsample_bytree: bad,
                    ..BoostingConfig::default()
                }
                .validate(),
                "colsample_bytree",
            );
            assert_invalid_field(
                BoostingConfig {
                    colsample_bynode: bad,
                    ..BoostingConfig::default()
                }
                .validate(),
                "colsample_bynode",
            );
        }
    }

    #[test]
    fn objective_spec_accepts_all_valid_variants() {
        assert!(ObjectiveSpec::L2.validate().is_ok());
        assert!(ObjectiveSpec::L1.validate().is_ok());
        assert!(ObjectiveSpec::BinaryLogLoss.validate().is_ok());
        assert!(ObjectiveSpec::Huber { delta: 1.0 }.validate().is_ok());
        assert!(ObjectiveSpec::Quantile { alpha: 0.5 }.validate().is_ok());
        assert!(
            ObjectiveSpec::Poisson {
                max_delta_step: 0.7
            }
            .validate()
            .is_ok()
        );
        assert!(
            ObjectiveSpec::Tweedie {
                variance_power: 1.5
            }
            .validate()
            .is_ok()
        );
        assert!(
            ObjectiveSpec::MulticlassSoftmax { num_classes: 3 }
                .validate()
                .is_ok()
        );
        assert!(
            ObjectiveSpec::LambdaRank {
                ndcg_truncation: 10
            }
            .validate()
            .is_ok()
        );
    }

    #[test]
    fn objective_spec_rejects_invalid_huber_and_poisson() {
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert_invalid_field(ObjectiveSpec::Huber { delta: bad }.validate(), "delta");
            assert_invalid_field(
                ObjectiveSpec::Poisson {
                    max_delta_step: bad,
                }
                .validate(),
                "max_delta_step",
            );
        }
    }

    #[test]
    fn objective_spec_rejects_invalid_quantile_and_tweedie() {
        for bad in [0.0, 1.0, -0.2, 1.5, f64::NAN] {
            assert_invalid_field(ObjectiveSpec::Quantile { alpha: bad }.validate(), "alpha");
        }

        for bad in [1.0, 2.0, 0.5, 2.5, f64::NAN] {
            assert_invalid_field(
                ObjectiveSpec::Tweedie {
                    variance_power: bad,
                }
                .validate(),
                "variance_power",
            );
        }
    }

    #[test]
    fn objective_spec_rejects_invalid_multiclass_and_lambdarank() {
        for bad_classes in [0, 1, 2] {
            assert_invalid_field(
                ObjectiveSpec::MulticlassSoftmax {
                    num_classes: bad_classes,
                }
                .validate(),
                "num_classes",
            );
        }

        assert_invalid_field(
            ObjectiveSpec::LambdaRank { ndcg_truncation: 0 }.validate(),
            "ndcg_truncation",
        );
    }

    // M5-T01
    #[test]
    fn m5_t01_goss_regularization_and_boosting_config_validation() {
        // Default values and valid configs.
        let default_reg = RegularizationConfig::default();
        assert_eq!(default_reg.min_data_per_group, 1);
        assert_eq!(default_reg.max_cat_threshold, 32);
        assert!(default_reg.validate().is_ok());

        let default_goss = GossConfig::default();
        assert_eq!(default_goss.top_rate, 0.2);
        assert_eq!(default_goss.other_rate, 0.1);
        assert!(default_goss.validate().is_ok());

        // Invalid RegularizationConfig categorical group / threshold fields.
        assert_invalid_field(
            RegularizationConfig {
                min_data_per_group: 0,
                ..RegularizationConfig::default()
            }
            .validate(),
            "min_data_per_group",
        );
        assert_invalid_field(
            RegularizationConfig {
                max_cat_threshold: 0,
                ..RegularizationConfig::default()
            }
            .validate(),
            "max_cat_threshold",
        );

        // Invalid GossConfig rates and sum >= 1.0.
        for bad in [
            0.0,
            -0.1,
            1.0,
            1.5,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            assert_invalid_field(
                GossConfig {
                    top_rate: bad,
                    other_rate: 0.1,
                }
                .validate(),
                "goss.top_rate",
            );
            assert_invalid_field(
                GossConfig {
                    top_rate: 0.1,
                    other_rate: bad,
                }
                .validate(),
                "goss.other_rate",
            );
        }
        for (a, b) in [(0.5, 0.5), (0.6, 0.4), (0.7, 0.5)] {
            assert_invalid_field(
                GossConfig {
                    top_rate: a,
                    other_rate: b,
                }
                .validate(),
                "goss",
            );
        }

        // BoostingConfig: GOSS mutually exclusive with subsample < 1.0.
        let valid_goss_cfg = BoostingConfig {
            goss: Some(GossConfig::default()),
            subsample: 1.0,
            ..BoostingConfig::default()
        };
        assert!(valid_goss_cfg.validate().is_ok());

        let bad_goss_subsample = BoostingConfig {
            goss: Some(GossConfig::default()),
            subsample: 0.8,
            ..BoostingConfig::default()
        };
        assert_invalid_field(bad_goss_subsample.validate(), "goss");

        // Monotone constraints: only {-1, 0, 1} allowed.
        let valid_mc = BoostingConfig {
            objective: ObjectiveSpec::MulticlassSoftmax { num_classes: 3 },
            monotone_constraints: Some(vec![-1, 0, 1, 0]),
            ..BoostingConfig::default()
        };
        assert!(valid_mc.validate().is_ok());

        for bad_c in [-128i8, -2, 2, 127] {
            let bad_mc = BoostingConfig {
                monotone_constraints: Some(vec![0, bad_c, 1]),
                ..BoostingConfig::default()
            };
            assert_invalid_field(bad_mc.validate(), "monotone_constraints");
        }

        // Interaction constraints: every group must be non-empty.
        let valid_ic = BoostingConfig {
            interaction_constraints: Some(vec![vec![0, 1], vec![1, 2]]),
            ..BoostingConfig::default()
        };
        assert!(valid_ic.validate().is_ok());

        let bad_ic = BoostingConfig {
            interaction_constraints: Some(vec![vec![0, 1], Vec::new()]),
            ..BoostingConfig::default()
        };
        assert_invalid_field(bad_ic.validate(), "interaction_constraints");

        // F2-1A: `Some(vec![])` (zero groups) is rejected rather than silently building
        // single-feature paths.
        let empty_ic = BoostingConfig {
            interaction_constraints: Some(Vec::new()),
            ..BoostingConfig::default()
        };
        assert_invalid_field(empty_ic.validate(), "interaction_constraints");

        // Early stopping rounds: must be >= 1 when Some.
        assert!(
            BoostingConfig {
                early_stopping_rounds: Some(1),
                ..BoostingConfig::default()
            }
            .validate()
            .is_ok()
        );
        assert_invalid_field(
            BoostingConfig {
                early_stopping_rounds: Some(0),
                ..BoostingConfig::default()
            }
            .validate(),
            "early_stopping_rounds",
        );
    }

    #[test]
    fn fluent_builders_cover_all_configs_and_preserve_strict_validation() {
        let par = ParallelismConfig::new()
            .with_threads(4)
            .with_mode(ParallelMode::ForceColWise);
        assert_eq!(par.num_threads, Some(4));
        assert_eq!(par.mode, ParallelMode::ForceColWise);
        assert!(par.validate().is_ok());
        assert_eq!(par.with_threads(None).num_threads, None);

        let det = DeterminismConfig::new()
            .with_seed(99)
            .with_deterministic(true)
            .with_row_block_size(256);
        assert_eq!(det.seed, 99);
        assert!(det.deterministic);
        assert_eq!(det.deterministic_row_block_size, 256);
        assert!(det.validate().is_ok());

        let bin = BinningConfig::new()
            .with_max_bin(127)
            .with_min_data_in_bin(5)
            .with_subsample_for_bin(50_000)
            .with_efb(false)
            .with_max_efb_conflict_rate(0.01)
            .with_sparse_threshold(0.8);
        assert_eq!(bin.max_bin, 127);
        assert_eq!(bin.min_data_in_bin, 5);
        assert_eq!(bin.subsample_for_bin, 50_000);
        assert!(!bin.enable_efb);
        assert_eq!(bin.max_efb_conflict_rate, 0.01);
        assert_eq!(bin.sparse_threshold, 0.8);
        assert!(bin.validate().is_ok());

        let growth_lw = TreeGrowthConfig::new()
            .with_leaf_wise(63, 8)
            .with_min_child_samples(12)
            .with_min_child_weight(0.5)
            .with_min_split_gain(0.02);
        assert_eq!(
            growth_lw.policy,
            TreeGrowthPolicy::LeafWise {
                num_leaves: 63,
                max_depth: Some(8),
            }
        );
        assert_eq!(growth_lw.min_child_samples, 12);
        assert_eq!(growth_lw.min_child_weight, 0.5);
        assert_eq!(growth_lw.min_split_gain, 0.02);
        assert!(growth_lw.validate().is_ok());

        let growth_dw = TreeGrowthConfig::new()
            .with_depth_wise(6, None)
            .with_policy(TreeGrowthPolicy::DepthWise {
                max_depth: 5,
                max_leaves: Some(31),
            });
        assert_eq!(
            growth_dw.policy,
            TreeGrowthPolicy::DepthWise {
                max_depth: 5,
                max_leaves: Some(31),
            }
        );
        assert!(growth_dw.validate().is_ok());

        let reg = RegularizationConfig::new()
            .with_reg_alpha(0.25)
            .with_reg_lambda(2.5)
            .with_max_delta_step(1.5)
            .with_path_smooth(0.1)
            .with_cat_l2(5.0)
            .with_cat_smooth(4.0)
            .with_max_cat_to_onehot(6)
            .with_min_data_per_group(3)
            .with_max_cat_threshold(16);
        assert_eq!(reg.reg_alpha, 0.25);
        assert_eq!(reg.reg_lambda, 2.5);
        assert_eq!(reg.max_delta_step, Some(1.5));
        assert_eq!(reg.path_smooth, 0.1);
        assert_eq!(reg.cat_l2, 5.0);
        assert_eq!(reg.cat_smooth, 4.0);
        assert_eq!(reg.max_cat_to_onehot, 6);
        assert_eq!(reg.min_data_per_group, 3);
        assert_eq!(reg.max_cat_threshold, 16);
        assert!(reg.validate().is_ok());
        assert_eq!(reg.with_max_delta_step(None).max_delta_step, None);

        let goss = GossConfig::new(0.25, 0.15)
            .with_top_rate(0.3)
            .with_other_rate(0.1);
        assert_eq!(goss.top_rate, 0.3);
        assert_eq!(goss.other_rate, 0.1);
        assert!(goss.validate().is_ok());

        // All 9 objective-specific BoostingConfig constructors.
        assert_eq!(BoostingConfig::l2().objective, ObjectiveSpec::L2);
        assert_eq!(BoostingConfig::l1().objective, ObjectiveSpec::L1);
        assert_eq!(
            BoostingConfig::huber(1.5).objective,
            ObjectiveSpec::Huber { delta: 1.5 }
        );
        assert_eq!(
            BoostingConfig::quantile(0.9).objective,
            ObjectiveSpec::Quantile { alpha: 0.9 }
        );
        assert_eq!(
            BoostingConfig::poisson(0.7).objective,
            ObjectiveSpec::Poisson {
                max_delta_step: 0.7
            }
        );
        assert_eq!(
            BoostingConfig::tweedie(1.4).objective,
            ObjectiveSpec::Tweedie {
                variance_power: 1.4
            }
        );
        assert_eq!(
            BoostingConfig::binary().objective,
            ObjectiveSpec::BinaryLogLoss
        );
        assert_eq!(
            BoostingConfig::multiclass(4).objective,
            ObjectiveSpec::MulticlassSoftmax { num_classes: 4 }
        );
        assert_eq!(
            BoostingConfig::lambdarank(10).objective,
            ObjectiveSpec::LambdaRank {
                ndcg_truncation: 10
            }
        );

        // Chained BoostingConfig builders covering every hyperparameter.
        let cfg = BoostingConfig::l2()
            .with_n_estimators(150)
            .with_learning_rate(0.05)
            .with_subsample(0.85)
            .with_colsample_bytree(0.9)
            .with_colsample_bynode(0.8)
            .with_leaf_wise(31, Some(7))
            .with_min_child_samples(10)
            .with_min_child_weight(0.5)
            .with_min_split_gain(0.01)
            .with_reg_alpha(0.1)
            .with_reg_lambda(1.5)
            .with_max_delta_step(Some(2.0))
            .with_path_smooth(0.5)
            .with_max_bin(63)
            .with_efb(false)
            .with_threads(2)
            .with_parallel_mode(ParallelMode::ForceRowWise)
            .with_seed(1234)
            .with_deterministic(true)
            .with_monotone_constraints(vec![1, 0, -1])
            .with_interaction_constraints(vec![vec![0, 1], vec![2]])
            .with_early_stopping_rounds(12);
        assert!(cfg.validate().is_ok());
        assert_eq!(cfg.n_estimators, 150);
        assert_eq!(cfg.learning_rate, 0.05);
        assert_eq!(cfg.subsample, 0.85);
        assert_eq!(cfg.colsample_bytree, 0.9);
        assert_eq!(cfg.colsample_bynode, 0.8);
        assert_eq!(
            cfg.growth.policy,
            TreeGrowthPolicy::LeafWise {
                num_leaves: 31,
                max_depth: Some(7),
            }
        );
        assert_eq!(cfg.growth.min_child_samples, 10);
        assert_eq!(cfg.growth.min_child_weight, 0.5);
        assert_eq!(cfg.growth.min_split_gain, 0.01);
        assert_eq!(cfg.regularization.reg_alpha, 0.1);
        assert_eq!(cfg.regularization.reg_lambda, 1.5);
        assert_eq!(cfg.regularization.max_delta_step, Some(2.0));
        assert_eq!(cfg.regularization.path_smooth, 0.5);
        assert_eq!(cfg.binning.max_bin, 63);
        assert!(!cfg.binning.enable_efb);
        assert_eq!(cfg.parallelism.num_threads, Some(2));
        assert_eq!(cfg.parallelism.mode, ParallelMode::ForceRowWise);
        assert_eq!(cfg.determinism.seed, 1234);
        assert!(cfg.determinism.deterministic);
        assert_eq!(cfg.monotone_constraints, Some(vec![1, 0, -1]));
        assert_eq!(cfg.interaction_constraints, Some(vec![vec![0, 1], vec![2]]));
        assert_eq!(cfg.early_stopping_rounds, Some(12));

        // Depth-wise + GOSS + sub-config setters + strict non-clamping validation.
        let cfg_dw = BoostingConfig::binary()
            .with_depth_wise(6, 32)
            .with_goss(GossConfig::new(0.2, 0.1))
            .with_binning(bin)
            .with_growth(growth_dw)
            .with_regularization(reg)
            .with_parallelism(par)
            .with_determinism(det);
        assert!(cfg_dw.validate().is_ok());

        // Fluent builders never clamp invalid values; `validate()` still rejects them.
        assert_invalid_field(BoostingConfig::multiclass(2).validate(), "num_classes");
        assert_invalid_field(
            BoostingConfig::l2().with_threads(0).validate(),
            "num_threads",
        );
        assert_invalid_field(
            BoostingConfig::l2()
                .with_subsample(0.8)
                .with_goss(GossConfig::default())
                .validate(),
            "goss",
        );
    }

    #[test]
    fn issue4_precision_and_issue8_objectives_and_boosting_modes_validation() {
        // Default precision is F32; builder switches to F64.
        assert_eq!(
            BoostingConfig::default().grad_hess_precision,
            GradHessPrecision::F32
        );
        let f64_cfg = BoostingConfig::l2().with_grad_hess_precision(GradHessPrecision::F64);
        assert_eq!(f64_cfg.grad_hess_precision, GradHessPrecision::F64);
        assert!(f64_cfg.validate().is_ok());

        // New #8 objectives: Mape, MulticlassOva, XeNdcg.
        assert!(BoostingConfig::mape().validate().is_ok());
        assert_eq!(BoostingConfig::mape().objective, ObjectiveSpec::Mape);

        assert!(BoostingConfig::multiclass_ova(3).validate().is_ok());
        assert_invalid_field(BoostingConfig::multiclass_ova(2).validate(), "num_classes");
        assert_invalid_field(BoostingConfig::multiclass_ova(0).validate(), "num_classes");

        assert!(BoostingConfig::xendcg().validate().is_ok());
        assert_eq!(
            BoostingConfig::xendcg().objective,
            ObjectiveSpec::XeNdcg {
                ndcg_truncation: None
            }
        );
        assert!(BoostingConfig::xendcg_at(10).validate().is_ok());
        assert_invalid_field(BoostingConfig::xendcg_at(0).validate(), "ndcg_truncation");

        // BoostingType::Rf cross-field rules.
        assert_invalid_field(BoostingConfig::l2().with_rf().validate(), "boosting");
        assert!(
            BoostingConfig::l2()
                .with_rf()
                .with_subsample(0.8)
                .validate()
                .is_ok()
        );
        assert!(
            BoostingConfig::l2()
                .with_rf()
                .with_colsample_bytree(0.7)
                .validate()
                .is_ok()
        );
        assert!(
            BoostingConfig::l2()
                .with_rf()
                .with_colsample_bynode(0.5)
                .validate()
                .is_ok()
        );
        assert_invalid_field(
            BoostingConfig::l2()
                .with_rf()
                .with_colsample_bytree(0.8)
                .with_goss(GossConfig::default())
                .validate(),
            "goss",
        );

        // DartConfig standalone & cross-field rules.
        let dart = DartConfig::new()
            .with_drop_rate(0.25)
            .with_max_drop(Some(10))
            .with_skip_drop(0.2)
            .with_uniform_drop(true)
            .with_xgboost_dart_mode(true)
            .with_drop_seed(Some(99));
        assert!(dart.validate().is_ok());
        assert!(BoostingConfig::l2().with_dart(dart).validate().is_ok());
        assert!(
            BoostingConfig::l2()
                .with_boosting(BoostingType::Dart(
                    DartConfig::new()
                        .with_drop_rate(0.0)
                        .with_skip_drop(1.0)
                        .with_max_drop(None)
                ))
                .validate()
                .is_ok()
        );

        for bad in [-0.01, 1.01, f64::NAN, f64::INFINITY] {
            assert_invalid_field(
                DartConfig::new().with_drop_rate(bad).validate(),
                "dart.drop_rate",
            );
            assert_invalid_field(
                DartConfig::new().with_skip_drop(bad).validate(),
                "dart.skip_drop",
            );
        }
        assert_invalid_field(
            DartConfig::new().with_max_drop(Some(0)).validate(),
            "dart.max_drop",
        );
        assert_invalid_field(
            BoostingConfig::l2()
                .with_dart(DartConfig::new())
                .with_early_stopping_rounds(5)
                .validate(),
            "early_stopping_rounds",
        );
        assert_invalid_field(
            BoostingConfig::l2()
                .with_dart(DartConfig::new())
                .with_goss(GossConfig::default())
                .validate(),
            "goss",
        );
    }

    #[test]
    fn v03_oblivious_multi_output_and_new_objectives_validation() {
        // TreeGrowthPolicy::Oblivious { depth } in 1..=MAX_OBLIVIOUS_DEPTH.
        for valid_d in [1usize, 6, MAX_OBLIVIOUS_DEPTH] {
            assert!(
                TreeGrowthPolicy::Oblivious { depth: valid_d }
                    .validate()
                    .is_ok()
            );
            let cfg = BoostingConfig::l2().with_oblivious(valid_d);
            assert_eq!(
                cfg.growth.policy,
                TreeGrowthPolicy::Oblivious { depth: valid_d }
            );
            assert!(cfg.validate().is_ok());
        }
        for bad_d in [0usize, MAX_OBLIVIOUS_DEPTH + 1, 64] {
            assert_invalid_field(
                TreeGrowthPolicy::Oblivious { depth: bad_d }.validate(),
                "depth",
            );
        }

        // MultiOutputStrategy default & fluent builder.
        assert_eq!(
            BoostingConfig::default().multi_output_strategy,
            MultiOutputStrategy::SeparateTrees
        );
        let vec_cfg = BoostingConfig::multiclass(7)
            .with_oblivious(6)
            .with_multi_output_strategy(MultiOutputStrategy::VectorLeaf);
        assert_eq!(
            vec_cfg.multi_output_strategy,
            MultiOutputStrategy::VectorLeaf
        );
        assert!(vec_cfg.validate().is_ok());

        // Gamma & NormalNLL.
        assert_eq!(BoostingConfig::gamma().objective, ObjectiveSpec::Gamma);
        assert!(BoostingConfig::gamma().validate().is_ok());
        assert_eq!(
            BoostingConfig::normal_nll().objective,
            ObjectiveSpec::NormalNLL
        );
        assert!(BoostingConfig::normal_nll().validate().is_ok());

        // MultiRMSE { num_targets >= 2 }.
        assert!(BoostingConfig::multi_rmse(2).validate().is_ok());
        assert!(BoostingConfig::multi_rmse(8).validate().is_ok());
        for bad_k in [0usize, 1] {
            assert_invalid_field(
                ObjectiveSpec::MultiRMSE { num_targets: bad_k }.validate(),
                "num_targets",
            );
        }

        // MultiQuantile { alphas } strictly ascending in (0.0, 1.0).
        assert!(BoostingConfig::multi_quantile(vec![0.5]).validate().is_ok());
        assert!(
            BoostingConfig::multi_quantile(vec![0.05, 0.5, 0.95])
                .validate()
                .is_ok()
        );
        for bad_alphas in [
            vec![],
            vec![0.0],
            vec![1.0],
            vec![-0.1, 0.5],
            vec![0.5, 1.1],
            vec![f64::NAN],
            vec![0.2, f64::INFINITY],
            vec![0.5, 0.5],
            vec![0.7, 0.3],
            vec![0.1, 0.6, 0.4],
        ] {
            assert_invalid_field(
                ObjectiveSpec::MultiQuantile { alphas: bad_alphas }.validate(),
                "alphas",
            );
        }
    }
}
