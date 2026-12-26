//! Validated, non-clamping configuration hierarchy for ArborSum forest ensembles.
//!
//! Every configuration struct exposes both public fields and ergonomic fluent builder
//! methods (`.with_*()`), rejecting invalid hyperparameters explicitly via
//! [`ArborError::InvalidConfig`] without silent clamping.

use arborsum_core::{
    ArborError, BinningConfig, DeterminismConfig, FeatureKind, GradHessPrecision,
    ParallelismConfig, Result, WeightSlice,
};

pub use crate::sampling::SamplingStrategy;
use crate::sampling::validate_paired_group_size;

/// Maximum supported tree depth for CART, Random Forest, ExtraTrees, and Isolation Forest.
pub const MAX_FOREST_DEPTH: u32 = 64;

#[inline]
fn invalid_config(field: &'static str, reason: impl Into<String>) -> ArborError {
    ArborError::InvalidConfig {
        field,
        reason: reason.into(),
    }
}

fn validate_optional_max_depth(max_depth: Option<u32>) -> Result<()> {
    if let Some(d) = max_depth
        && d > MAX_FOREST_DEPTH
    {
        return Err(invalid_config(
            "max_depth",
            format!("must be in 0..={MAX_FOREST_DEPTH}, got {d}"),
        ));
    }
    Ok(())
}

fn validate_oob_config(
    oob_score: bool,
    bootstrap: bool,
    max_samples: Option<SubsampleSpec>,
    paired_group_size: Option<usize>,
) -> Result<()> {
    if oob_score && !bootstrap && paired_group_size.is_none() {
        let has_oob_possible = match max_samples {
            None => false,
            Some(SubsampleSpec::Fraction(f)) => f < 1.0,
            Some(SubsampleSpec::Count(_)) => true,
        };
        if !has_oob_possible {
            return Err(invalid_config(
                "oob_score",
                "requires bootstrap == true, paired_group_size.is_some(), or subsampling with max_samples < n_rows",
            ));
        }
    }
    Ok(())
}

fn validate_min_samples_split(min_samples_split: u32) -> Result<()> {
    if min_samples_split < 2 {
        return Err(invalid_config(
            "min_samples_split",
            format!("must be >= 2, got {min_samples_split}"),
        ));
    }
    Ok(())
}

fn validate_min_samples_leaf(min_samples_leaf: u32) -> Result<()> {
    if min_samples_leaf == 0 {
        return Err(invalid_config("min_samples_leaf", "must be >= 1, got 0"));
    }
    Ok(())
}

fn validate_min_impurity_decrease(min_impurity_decrease: f64) -> Result<()> {
    if !min_impurity_decrease.is_finite() || min_impurity_decrease < 0.0 {
        return Err(invalid_config(
            "min_impurity_decrease",
            format!("must be finite and >= 0.0, got {min_impurity_decrease}"),
        ));
    }
    Ok(())
}

/// Candidate feature subsampling policy (`mtry`) evaluated at each split node.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MaxFeatures {
    /// Evaluate all `n_features` candidate features (`mtry = p`).
    All,
    /// Evaluate `floor(sqrt(p)).max(1)` candidate features (default for classification RF/ET).
    Sqrt,
    /// Evaluate `floor(log2(p)).max(1)` candidate features.
    Log2,
    /// Evaluate `((fraction * p as f64).floor() as usize).clamp(1, p)` features;
    /// requires `fraction` finite and in `(0.0, 1.0]`.
    Fraction(f64),
    /// Evaluate `count.min(p)` features; requires `count >= 1`.
    Count(usize),
}

impl MaxFeatures {
    /// Validates `MaxFeatures` without clamping invalid user parameters (`<= 0`, `> 1`, `NaN`, `0`).
    pub fn validate(&self) -> Result<()> {
        match *self {
            Self::All | Self::Sqrt | Self::Log2 => Ok(()),
            Self::Fraction(f) => {
                if !f.is_finite() || f <= 0.0 || f > 1.0 {
                    return Err(invalid_config(
                        "max_features",
                        format!("Fraction must be finite and in (0.0, 1.0], got {f}"),
                    ));
                }
                Ok(())
            }
            Self::Count(0) => Err(invalid_config("max_features", "Count must be >= 1, got 0")),
            Self::Count(_) => Ok(()),
        }
    }

    /// Resolves `mtry` in `1..=n_features` for a dataset with `n_features >= 1` columns.
    pub fn resolve(&self, n_features: usize) -> Result<usize> {
        self.validate()?;
        if n_features == 0 {
            return Err(ArborError::InvalidData {
                context: "MaxFeatures::resolve",
                reason: "n_features must be >= 1, got 0".to_string(),
            });
        }
        let resolved = match *self {
            Self::All => n_features,
            Self::Sqrt => ((n_features as f64).sqrt().floor() as usize).clamp(1, n_features),
            Self::Log2 => ((n_features as f64).log2().floor() as usize).clamp(1, n_features),
            Self::Fraction(f) => ((f * (n_features as f64)).floor() as usize).clamp(1, n_features),
            Self::Count(c) => c.min(n_features).max(1),
        };
        Ok(resolved)
    }
}

/// Row subsampling / bootstrap draw size specification.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SubsampleSpec {
    /// Draw an exact sample count `count` (`>= 1`), capped to `n_rows` when
    /// `allow_cap_to_n_rows == true` (e.g., [`IsolationForest`](crate::IsolationForest)) or
    /// rejected if `> n_rows` otherwise.
    Count(usize),
    /// Draw `((fraction * n_rows as f64).round() as usize).clamp(1, n_rows)` rows;
    /// requires `fraction` finite and in `(0.0, 1.0]`.
    Fraction(f64),
}

impl SubsampleSpec {
    /// Validates `SubsampleSpec` without clamping invalid counts or fractions.
    pub fn validate(&self) -> Result<()> {
        match *self {
            Self::Count(0) => Err(invalid_config("max_samples", "Count must be >= 1, got 0")),
            Self::Count(_) => Ok(()),
            Self::Fraction(f) => {
                if !f.is_finite() || f <= 0.0 || f > 1.0 {
                    return Err(invalid_config(
                        "max_samples",
                        format!("Fraction must be finite and in (0.0, 1.0], got {f}"),
                    ));
                }
                Ok(())
            }
        }
    }

    /// Resolves the concrete per-tree draw size in `1..=n_rows`.
    pub fn resolve(&self, n_rows: usize, allow_cap_to_n_rows: bool) -> Result<usize> {
        self.validate()?;
        if n_rows == 0 {
            return Err(ArborError::InvalidData {
                context: "SubsampleSpec::resolve",
                reason: "n_rows must be >= 1, got 0".to_string(),
            });
        }
        match *self {
            Self::Count(c) => {
                if c > n_rows {
                    if allow_cap_to_n_rows {
                        Ok(n_rows)
                    } else {
                        Err(invalid_config(
                            "max_samples",
                            format!("Count({c}) exceeds dataset n_rows ({n_rows})"),
                        ))
                    }
                } else {
                    Ok(c)
                }
            }
            Self::Fraction(f) => Ok(((f * (n_rows as f64)).round() as usize).clamp(1, n_rows)),
        }
    }
}

/// Impurity criterion for classification trees (`K >= 2`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ClassificationCriterion {
    /// Gini impurity: $I(U) = 1 - \sum_{c=0}^{K-1} p_{U, c}^2$.
    #[default]
    Gini,
    /// Base-2 Shannon entropy: $I(U) = -\sum_{c: p_{U,c} > 0} p_{U, c} \log_2(p_{U, c})$.
    Entropy,
    /// Natural-log Shannon entropy (nats): $I(U) = -\sum_{c: p_{U,c} > 0} p_{U, c} \ln(p_{U, c})$.
    EntropyLn,
}

/// Numerical split-finding engine used by CART and Random Forest trainers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SplitStrategy {
    /// Quantized histogram split finding via [`arborsum_core::QuantizedDataset`] (default).
    #[default]
    Histogram,
    /// Exact continuous `f64` split search over sorted feature values without binning.
    Exact,
}

/// Honest sample-splitting configuration separating structure selection ($I_1$) from leaf
/// estimation ($I_2$).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HonestConfig {
    /// Structure sample fraction in `(0.0, 1.0)` (default `0.5`); `1.0 - split_fraction` populates leaves.
    pub split_fraction: f64,
}

impl Default for HonestConfig {
    fn default() -> Self {
        Self {
            split_fraction: 0.5,
        }
    }
}

impl HonestConfig {
    /// Creates an [`HonestConfig`] with the given structure split fraction in `(0.0, 1.0)`.
    #[inline]
    pub const fn new(split_fraction: f64) -> Self {
        Self { split_fraction }
    }

    /// Validates that `split_fraction` is finite and strictly inside `(0.0, 1.0)`.
    ///
    /// # Errors
    /// Returns [`ArborError::InvalidConfig`] if `split_fraction` is non-finite, `<= 0.0`, or `>= 1.0`.
    pub fn validate(&self) -> Result<()> {
        if !self.split_fraction.is_finite()
            || self.split_fraction <= 0.0
            || self.split_fraction >= 1.0
        {
            return Err(invalid_config(
                "honesty.split_fraction",
                format!(
                    "must be finite and in (0.0, 1.0), got {}",
                    self.split_fraction
                ),
            ));
        }
        Ok(())
    }
}

/// Impurity criterion for regression trees.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RegressionCriterion {
    /// Weighted variance / Mean Squared Error reduction.
    #[default]
    SquaredError,
}

/// Compact validated summary configuration convertible into [`RandomForestConfig`] or
/// [`CartConfig`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ForestConfig {
    /// Number of trees in the ensemble (`>= 1`).
    pub n_trees: u32,
    /// Optional maximum depth per tree (`0..=64` when specified).
    pub max_depth: Option<u32>,
    /// Minimum number of samples required in each leaf (`>= 1`).
    pub min_samples_leaf: u32,
    /// Optional number of candidate features sampled per split (`>= 1` when specified).
    pub max_features: Option<usize>,
    /// Split-finding engine ([`SplitStrategy::Histogram`] or [`SplitStrategy::Exact`]).
    pub split_strategy: SplitStrategy,
    /// Per-sample gradient/weight storage precision for histogram accumulation.
    pub grad_hess_precision: GradHessPrecision,
    /// Parallel thread-pool settings.
    pub parallelism: ParallelismConfig,
    /// Seed and determinism settings.
    pub determinism: DeterminismConfig,
}

impl Default for ForestConfig {
    fn default() -> Self {
        Self {
            n_trees: 100,
            max_depth: None,
            min_samples_leaf: 1,
            max_features: None,
            split_strategy: SplitStrategy::Histogram,
            grad_hess_precision: GradHessPrecision::F32,
            parallelism: ParallelismConfig::default(),
            determinism: DeterminismConfig::default(),
        }
    }
}

impl ForestConfig {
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

    /// Sets the minimum integer sample count per leaf (`>= 1`).
    #[inline]
    pub const fn with_min_samples_leaf(mut self, min_samples_leaf: u32) -> Self {
        self.min_samples_leaf = min_samples_leaf;
        self
    }

    /// Sets the optional exact candidate feature count per split (`>= 1` when `Some`).
    #[inline]
    pub fn with_max_features(mut self, max_features: impl Into<Option<usize>>) -> Self {
        self.max_features = max_features.into();
        self
    }

    /// Sets the numerical split-finding engine (`Histogram` or `Exact`).
    #[inline]
    pub const fn with_split_strategy(mut self, split_strategy: SplitStrategy) -> Self {
        self.split_strategy = split_strategy;
        self
    }

    /// Sets the sample gradient/weight precision for histogram accumulation (`F32` or `F64`).
    #[inline]
    pub const fn with_grad_hess_precision(mut self, precision: GradHessPrecision) -> Self {
        self.grad_hess_precision = precision;
        self
    }

    /// Sets the execution thread count (`None` auto-detects; `Some(0)` is rejected on validate).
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

    /// Enables or disables strict deterministic execution mode.
    #[inline]
    pub const fn with_deterministic(mut self, deterministic: bool) -> Self {
        self.determinism.deterministic = deterministic;
        self
    }

    /// Validates all forest configuration invariants without clamping.
    pub fn validate(&self) -> Result<()> {
        if self.n_trees == 0 {
            return Err(invalid_config("n_trees", "must be >= 1, got 0"));
        }
        validate_optional_max_depth(self.max_depth)?;
        validate_min_samples_leaf(self.min_samples_leaf)?;
        if let Some(0) = self.max_features {
            return Err(invalid_config(
                "max_features",
                "must be >= 1 when specified",
            ));
        }
        self.parallelism.validate()?;
        self.determinism.validate()?;
        Ok(())
    }
}

/// Standalone CART tree configuration (shared structural fields for
/// [`CartRegressor`](crate::CartRegressor) and [`CartClassifier`](crate::CartClassifier)).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CartConfig {
    /// Optional maximum tree depth (`Some(0..=64)` or `None` for `MAX_FOREST_DEPTH = 64`).
    pub max_depth: Option<u32>,
    /// Minimum integer sample count required at an internal node to attempt a split (`>= 2`, default `2`).
    pub min_samples_split: u32,
    /// Minimum integer sample count required in both left and right child leaves (`>= 1`, default `1`).
    pub min_samples_leaf: u32,
    /// Candidate feature policy per split (default [`MaxFeatures::All`]).
    pub max_features: MaxFeatures,
    /// Minimum normalized weighted impurity decrease required to split (`>= 0.0`, finite, default `0.0`).
    pub min_impurity_decrease: f64,
    /// Numerical split-finding engine (`Histogram` default, or continuous `Exact`).
    pub split_strategy: SplitStrategy,
    /// Per-sample gradient/weight precision for histogram accumulation (`F32` default, or `F64`).
    pub grad_hess_precision: GradHessPrecision,
    /// Optional honest sample-splitting configuration separating structure ($I_1$) and leaf estimation ($I_2$).
    pub honesty: Option<HonestConfig>,
    /// Whether to retain compact CSR training-row leaf membership for kernel weight evaluation (default `false`).
    pub leaf_membership: bool,
    /// Allow continuous binary targets in `[0.0, 1.0]` for binary classification (default `false`).
    pub soft_binary_targets: bool,
    /// Opt-in balanced zero-gain fallback split when `min_impurity_decrease == 0.0` and a node has
    /// target variation but zero immediate impurity gain (default `false`).
    pub zero_gain_balanced_tiebreak: bool,
    /// Quantization settings when fitting from raw matrix views.
    pub binning: BinningConfig,
    /// Parallelism settings (used for intra-tree column/partition parallelism in standalone CART).
    pub parallelism: ParallelismConfig,
    /// PRNG seed and determinism settings.
    pub determinism: DeterminismConfig,
}

impl Default for CartConfig {
    fn default() -> Self {
        Self {
            max_depth: None,
            min_samples_split: 2,
            min_samples_leaf: 1,
            max_features: MaxFeatures::All,
            min_impurity_decrease: 0.0,
            split_strategy: SplitStrategy::Histogram,
            grad_hess_precision: GradHessPrecision::F32,
            honesty: None,
            leaf_membership: false,
            soft_binary_targets: false,
            zero_gain_balanced_tiebreak: false,
            binning: BinningConfig::default(),
            parallelism: ParallelismConfig::default(),
            determinism: DeterminismConfig::default(),
        }
    }
}

impl From<ForestConfig> for CartConfig {
    fn from(cfg: ForestConfig) -> Self {
        Self {
            max_depth: cfg.max_depth,
            min_samples_split: 2,
            min_samples_leaf: cfg.min_samples_leaf,
            max_features: cfg
                .max_features
                .map_or(MaxFeatures::All, MaxFeatures::Count),
            min_impurity_decrease: 0.0,
            split_strategy: cfg.split_strategy,
            grad_hess_precision: cfg.grad_hess_precision,
            honesty: None,
            leaf_membership: false,
            soft_binary_targets: false,
            zero_gain_balanced_tiebreak: false,
            binning: BinningConfig::default(),
            parallelism: cfg.parallelism,
            determinism: cfg.determinism,
        }
    }
}

impl CartConfig {
    /// Sets the optional maximum tree depth (`0..=64` when `Some`).
    #[inline]
    pub fn with_max_depth(mut self, max_depth: impl Into<Option<u32>>) -> Self {
        self.max_depth = max_depth.into();
        self
    }

    /// Sets the minimum integer sample count to attempt splitting a node (`>= 2`).
    #[inline]
    pub const fn with_min_samples_split(mut self, min_samples_split: u32) -> Self {
        self.min_samples_split = min_samples_split;
        self
    }

    /// Sets the minimum integer sample count in each child leaf (`>= 1`).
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

    /// Sets the minimum normalized weighted impurity decrease required to split (`>= 0.0`).
    #[inline]
    pub const fn with_min_impurity_decrease(mut self, min_impurity_decrease: f64) -> Self {
        self.min_impurity_decrease = min_impurity_decrease;
        self
    }

    /// Sets the numerical split-finding engine (`Histogram` or `Exact`).
    #[inline]
    pub const fn with_split_strategy(mut self, split_strategy: SplitStrategy) -> Self {
        self.split_strategy = split_strategy;
        self
    }

    /// Sets the sample gradient/weight storage precision (`F32` or `F64`).
    #[inline]
    pub const fn with_grad_hess_precision(mut self, precision: GradHessPrecision) -> Self {
        self.grad_hess_precision = precision;
        self
    }

    /// Sets optional honest sample-splitting configuration.
    #[inline]
    pub fn with_honesty(mut self, honesty: impl Into<Option<HonestConfig>>) -> Self {
        self.honesty = honesty.into();
        self
    }

    /// Enables or disables storing compact CSR leaf membership for kernel weights.
    #[inline]
    pub const fn with_leaf_membership(mut self, leaf_membership: bool) -> Self {
        self.leaf_membership = leaf_membership;
        self
    }

    /// Enables or disables continuous `[0.0, 1.0]` binary classification targets.
    #[inline]
    pub const fn with_soft_binary_targets(mut self, soft_binary_targets: bool) -> Self {
        self.soft_binary_targets = soft_binary_targets;
        self
    }

    /// Enables or disables balanced zero-gain fallback splitting when `min_impurity_decrease == 0.0`.
    #[inline]
    pub const fn with_zero_gain_balanced_tiebreak(
        mut self,
        zero_gain_balanced_tiebreak: bool,
    ) -> Self {
        self.zero_gain_balanced_tiebreak = zero_gain_balanced_tiebreak;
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

    /// Enables or disables strict deterministic execution mode.
    #[inline]
    pub const fn with_deterministic(mut self, deterministic: bool) -> Self {
        self.determinism.deterministic = deterministic;
        self
    }

    /// Validates all CART configuration invariants without clamping.
    pub fn validate(&self) -> Result<()> {
        validate_optional_max_depth(self.max_depth)?;
        validate_min_samples_split(self.min_samples_split)?;
        validate_min_samples_leaf(self.min_samples_leaf)?;
        self.max_features.validate()?;
        validate_min_impurity_decrease(self.min_impurity_decrease)?;
        if let Some(h) = self.honesty {
            h.validate()?;
        }
        self.binning.validate()?;
        self.parallelism.validate()?;
        self.determinism.validate()?;
        Ok(())
    }
}

/// Bagged Random Forest configuration (Breiman 2001).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RandomForestConfig {
    /// Number of trees in the forest (`>= 1`, default `100`).
    pub n_trees: u32,
    /// Optional maximum tree depth (`Some(0..=64)` or `None` -> grows up to `MAX_FOREST_DEPTH = 64`).
    pub max_depth: Option<u32>,
    /// Minimum integer sample count (bootstrap multiplicity count) to attempt a split (`>= 2`, default `2`).
    pub min_samples_split: u32,
    /// Minimum integer sample count (bootstrap multiplicity count) in each child (`>= 1`, default `1`).
    pub min_samples_leaf: u32,
    /// Candidate feature subsampling policy per node (`None` resolves to [`MaxFeatures::All`] for
    /// regression and [`MaxFeatures::Sqrt`] for classification).
    pub max_features: Option<MaxFeatures>,
    /// Minimum normalized weighted impurity decrease (`>= 0.0`, finite, default `0.0`).
    pub min_impurity_decrease: f64,
    /// Whether to draw bootstrap samples with replacement (default `true`).
    pub bootstrap: bool,
    /// Optional bootstrap / subsample size per tree (`None` draws `n_rows` when `bootstrap == true`).
    pub max_samples: Option<SubsampleSpec>,
    /// Compute exact Out-of-Bag ($R^2$ for regression, accuracy for classification) and store
    /// `oob_predictions` / `oob_decision_function` (default `false`; requires `bootstrap == true`
    /// or without-replacement subsampling with `max_samples < n_rows`).
    pub oob_score: bool,
    /// Numerical split-finding engine (`Histogram` default, or continuous `Exact`).
    pub split_strategy: SplitStrategy,
    /// Per-sample gradient/weight precision for histogram accumulation (`F32` default, or `F64`).
    pub grad_hess_precision: GradHessPrecision,
    /// Optional honest sample-splitting configuration separating structure ($I_1$) and leaf estimation ($I_2$).
    pub honesty: Option<HonestConfig>,
    /// Optional paired half-sample group size (`>= 2`, must divide `n_trees`), grouping consecutive
    /// trees into shared outer half-samples recorded in [`TreeGroupProvenance`](crate::TreeGroupProvenance).
    pub paired_group_size: Option<usize>,
    /// Whether to retain compact CSR training-row leaf membership for kernel weight evaluation (default `false`).
    pub leaf_membership: bool,
    /// Allow continuous binary targets in `[0.0, 1.0]` for binary classification (default `false`).
    pub soft_binary_targets: bool,
    /// Opt-in balanced zero-gain fallback split when `min_impurity_decrease == 0.0` and a node has
    /// target variation but zero immediate impurity gain (default `false`).
    pub zero_gain_balanced_tiebreak: bool,
    /// Feature quantization settings.
    pub binning: BinningConfig,
    /// Parallelism settings (tree-level parallelism across `ThreadPool`).
    pub parallelism: ParallelismConfig,
    /// Seed and determinism settings (`0`-ULP `1T == NT` holds unconditionally).
    pub determinism: DeterminismConfig,
}

impl Default for RandomForestConfig {
    fn default() -> Self {
        Self {
            n_trees: 100,
            max_depth: None,
            min_samples_split: 2,
            min_samples_leaf: 1,
            max_features: None,
            min_impurity_decrease: 0.0,
            bootstrap: true,
            max_samples: None,
            oob_score: false,
            split_strategy: SplitStrategy::Histogram,
            grad_hess_precision: GradHessPrecision::F32,
            honesty: None,
            paired_group_size: None,
            leaf_membership: false,
            soft_binary_targets: false,
            zero_gain_balanced_tiebreak: false,
            binning: BinningConfig::default(),
            parallelism: ParallelismConfig::default(),
            determinism: DeterminismConfig::default(),
        }
    }
}

impl From<ForestConfig> for RandomForestConfig {
    fn from(cfg: ForestConfig) -> Self {
        Self {
            n_trees: cfg.n_trees,
            max_depth: cfg.max_depth,
            min_samples_split: 2,
            min_samples_leaf: cfg.min_samples_leaf,
            max_features: cfg.max_features.map(MaxFeatures::Count),
            min_impurity_decrease: 0.0,
            bootstrap: true,
            max_samples: None,
            oob_score: false,
            split_strategy: cfg.split_strategy,
            grad_hess_precision: cfg.grad_hess_precision,
            honesty: None,
            paired_group_size: None,
            leaf_membership: false,
            soft_binary_targets: false,
            zero_gain_balanced_tiebreak: false,
            binning: BinningConfig::default(),
            parallelism: cfg.parallelism,
            determinism: cfg.determinism,
        }
    }
}

impl RandomForestConfig {
    /// Sets the number of trees in the forest (`>= 1`).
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

    /// Sets the minimum integer sample count to attempt splitting a node (`>= 2`).
    #[inline]
    pub const fn with_min_samples_split(mut self, min_samples_split: u32) -> Self {
        self.min_samples_split = min_samples_split;
        self
    }

    /// Sets the minimum integer sample count in each child leaf (`>= 1`).
    #[inline]
    pub const fn with_min_samples_leaf(mut self, min_samples_leaf: u32) -> Self {
        self.min_samples_leaf = min_samples_leaf;
        self
    }

    /// Sets the candidate feature subsampling policy per node.
    #[inline]
    pub fn with_max_features(mut self, max_features: impl Into<Option<MaxFeatures>>) -> Self {
        self.max_features = max_features.into();
        self
    }

    /// Sets the minimum normalized weighted impurity decrease required to split (`>= 0.0`).
    #[inline]
    pub const fn with_min_impurity_decrease(mut self, min_impurity_decrease: f64) -> Self {
        self.min_impurity_decrease = min_impurity_decrease;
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

    /// Enables or disables Out-of-Bag score and prediction evaluation.
    #[inline]
    pub const fn with_oob_score(mut self, oob_score: bool) -> Self {
        self.oob_score = oob_score;
        self
    }

    /// Sets the numerical split-finding engine (`Histogram` or `Exact`).
    #[inline]
    pub const fn with_split_strategy(mut self, split_strategy: SplitStrategy) -> Self {
        self.split_strategy = split_strategy;
        self
    }

    /// Sets the sample gradient/weight storage precision (`F32` or `F64`).
    #[inline]
    pub const fn with_grad_hess_precision(mut self, precision: GradHessPrecision) -> Self {
        self.grad_hess_precision = precision;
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

    /// Enables or disables storing compact CSR leaf membership for kernel weights.
    #[inline]
    pub const fn with_leaf_membership(mut self, leaf_membership: bool) -> Self {
        self.leaf_membership = leaf_membership;
        self
    }

    /// Enables or disables continuous `[0.0, 1.0]` binary classification targets.
    #[inline]
    pub const fn with_soft_binary_targets(mut self, soft_binary_targets: bool) -> Self {
        self.soft_binary_targets = soft_binary_targets;
        self
    }

    /// Enables or disables balanced zero-gain fallback splitting when `min_impurity_decrease == 0.0`.
    #[inline]
    pub const fn with_zero_gain_balanced_tiebreak(
        mut self,
        zero_gain_balanced_tiebreak: bool,
    ) -> Self {
        self.zero_gain_balanced_tiebreak = zero_gain_balanced_tiebreak;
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

    /// Enables or disables strict deterministic execution mode.
    #[inline]
    pub const fn with_deterministic(mut self, deterministic: bool) -> Self {
        self.determinism.deterministic = deterministic;
        self
    }

    /// Validates all Random Forest configuration invariants without clamping.
    pub fn validate(&self) -> Result<()> {
        if self.n_trees == 0 {
            return Err(invalid_config("n_trees", "must be >= 1, got 0"));
        }
        validate_optional_max_depth(self.max_depth)?;
        validate_min_samples_split(self.min_samples_split)?;
        validate_min_samples_leaf(self.min_samples_leaf)?;
        if let Some(mf) = self.max_features {
            mf.validate()?;
        }
        validate_min_impurity_decrease(self.min_impurity_decrease)?;
        if let Some(ms) = self.max_samples {
            ms.validate()?;
        }
        validate_paired_group_size(self.paired_group_size, self.n_trees)?;
        validate_oob_config(
            self.oob_score,
            self.bootstrap,
            self.max_samples,
            self.paired_group_size,
        )?;
        if let Some(h) = self.honesty {
            h.validate()?;
        }
        self.binning.validate()?;
        self.parallelism.validate()?;
        self.determinism.validate()?;
        Ok(())
    }
}

/// Extremely Randomized Trees configuration (Geurts, Ernst & Wehenkel 2006).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExtraTreesConfig {
    /// Number of trees in the ensemble (`>= 1`, default `100`).
    pub n_trees: u32,
    /// Optional maximum depth (`Some(0..=64)` or `None`).
    pub max_depth: Option<u32>,
    /// Minimum sample count to attempt a split (`>= 2`, default `2`).
    pub min_samples_split: u32,
    /// Minimum sample count in each child (`>= 1`, default `1`).
    pub min_samples_leaf: u32,
    /// Candidate feature subsampling policy per node (`None` -> [`MaxFeatures::All`] for
    /// regression, [`MaxFeatures::Sqrt`] for classification).
    pub max_features: Option<MaxFeatures>,
    /// Number of random split thresholds drawn per candidate feature (`>= 1`, default `1`).
    pub n_random_splits: u32,
    /// Minimum normalized weighted impurity decrease (`>= 0.0`, finite, default `0.0`).
    pub min_impurity_decrease: f64,
    /// Bootstrap sampling (default `false` per Geurts et al. 2006).
    pub bootstrap: bool,
    /// Optional subsample size when `bootstrap == true` (or without replacement when `bootstrap == false`).
    pub max_samples: Option<SubsampleSpec>,
    /// Out-of-bag score (`false` default; rejected if `oob_score == true` while `bootstrap == false`
    /// and neither `paired_group_size` nor `max_samples < n_rows` is active).
    pub oob_score: bool,
    /// Numerical split-finding engine (`Histogram` default, or continuous `Exact`).
    pub split_strategy: SplitStrategy,
    /// Per-sample gradient/weight precision for histogram accumulation (`F32` default, or `F64`).
    pub grad_hess_precision: GradHessPrecision,
    /// Optional honest sample-splitting configuration separating structure ($I_1$) and leaf estimation ($I_2$).
    pub honesty: Option<HonestConfig>,
    /// Optional paired half-sample group size (`>= 2`, must divide `n_trees`), grouping consecutive
    /// trees into shared outer half-samples recorded in [`TreeGroupProvenance`](crate::TreeGroupProvenance).
    pub paired_group_size: Option<usize>,
    /// Whether to retain compact CSR training-row leaf membership for kernel weight evaluation (default `false`).
    pub leaf_membership: bool,
    /// Allow continuous binary targets in `[0.0, 1.0]` for binary classification (default `false`).
    pub soft_binary_targets: bool,
    /// Feature quantization settings.
    pub binning: BinningConfig,
    /// Parallelism settings.
    pub parallelism: ParallelismConfig,
    /// Seed and determinism settings.
    pub determinism: DeterminismConfig,
}

impl Default for ExtraTreesConfig {
    fn default() -> Self {
        Self {
            n_trees: 100,
            max_depth: None,
            min_samples_split: 2,
            min_samples_leaf: 1,
            max_features: None,
            n_random_splits: 1,
            min_impurity_decrease: 0.0,
            bootstrap: false,
            max_samples: None,
            oob_score: false,
            split_strategy: SplitStrategy::Histogram,
            grad_hess_precision: GradHessPrecision::F32,
            honesty: None,
            paired_group_size: None,
            leaf_membership: false,
            soft_binary_targets: false,
            binning: BinningConfig::default(),
            parallelism: ParallelismConfig::default(),
            determinism: DeterminismConfig::default(),
        }
    }
}

impl ExtraTreesConfig {
    /// Sets the number of trees in the ensemble (`>= 1`).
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

    /// Sets the minimum integer sample count to attempt splitting a node (`>= 2`).
    #[inline]
    pub const fn with_min_samples_split(mut self, min_samples_split: u32) -> Self {
        self.min_samples_split = min_samples_split;
        self
    }

    /// Sets the minimum integer sample count in each child leaf (`>= 1`).
    #[inline]
    pub const fn with_min_samples_leaf(mut self, min_samples_leaf: u32) -> Self {
        self.min_samples_leaf = min_samples_leaf;
        self
    }

    /// Sets the candidate feature subsampling policy per node.
    #[inline]
    pub fn with_max_features(mut self, max_features: impl Into<Option<MaxFeatures>>) -> Self {
        self.max_features = max_features.into();
        self
    }

    /// Sets the number of random thresholds drawn per candidate feature (`>= 1`).
    #[inline]
    pub const fn with_n_random_splits(mut self, n_random_splits: u32) -> Self {
        self.n_random_splits = n_random_splits;
        self
    }

    /// Sets the minimum normalized weighted impurity decrease required to split (`>= 0.0`).
    #[inline]
    pub const fn with_min_impurity_decrease(mut self, min_impurity_decrease: f64) -> Self {
        self.min_impurity_decrease = min_impurity_decrease;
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

    /// Enables or disables Out-of-Bag score and prediction evaluation.
    #[inline]
    pub const fn with_oob_score(mut self, oob_score: bool) -> Self {
        self.oob_score = oob_score;
        self
    }

    /// Sets the numerical split-finding engine (`Histogram` or `Exact`).
    #[inline]
    pub const fn with_split_strategy(mut self, split_strategy: SplitStrategy) -> Self {
        self.split_strategy = split_strategy;
        self
    }

    /// Sets the sample gradient/weight storage precision (`F32` or `F64`).
    #[inline]
    pub const fn with_grad_hess_precision(mut self, precision: GradHessPrecision) -> Self {
        self.grad_hess_precision = precision;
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

    /// Enables or disables storing compact CSR leaf membership for kernel weights.
    #[inline]
    pub const fn with_leaf_membership(mut self, leaf_membership: bool) -> Self {
        self.leaf_membership = leaf_membership;
        self
    }

    /// Enables or disables continuous `[0.0, 1.0]` binary classification targets.
    #[inline]
    pub const fn with_soft_binary_targets(mut self, soft_binary_targets: bool) -> Self {
        self.soft_binary_targets = soft_binary_targets;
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

    /// Enables or disables strict deterministic execution mode.
    #[inline]
    pub const fn with_deterministic(mut self, deterministic: bool) -> Self {
        self.determinism.deterministic = deterministic;
        self
    }

    /// Validates all ExtraTrees configuration invariants without clamping.
    pub fn validate(&self) -> Result<()> {
        if self.n_trees == 0 {
            return Err(invalid_config("n_trees", "must be >= 1, got 0"));
        }
        validate_optional_max_depth(self.max_depth)?;
        validate_min_samples_split(self.min_samples_split)?;
        validate_min_samples_leaf(self.min_samples_leaf)?;
        if let Some(mf) = self.max_features {
            mf.validate()?;
        }
        if self.n_random_splits == 0 {
            return Err(invalid_config("n_random_splits", "must be >= 1, got 0"));
        }
        validate_min_impurity_decrease(self.min_impurity_decrease)?;
        if let Some(ms) = self.max_samples {
            ms.validate()?;
        }
        validate_paired_group_size(self.paired_group_size, self.n_trees)?;
        validate_oob_config(
            self.oob_score,
            self.bootstrap,
            self.max_samples,
            self.paired_group_size,
        )?;
        if let Some(h) = self.honesty {
            h.validate()?;
        }
        self.binning.validate()?;
        self.parallelism.validate()?;
        self.determinism.validate()?;
        Ok(())
    }
}

/// Isolation Forest configuration (Liu, Ting & Zhou ICDM 2008).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IsolationForestConfig {
    /// Number of isolation trees (`>= 1`, default `100`).
    pub n_trees: u32,
    /// Subsample size $\psi$ per isolation tree (default `SubsampleSpec::Count(256)`, capped to `n_rows`).
    pub max_samples: SubsampleSpec,
    /// Optional explicit height limit (`None` defaults to `ceil(log2(psi.max(2)))`, `Some(0..=64)`).
    pub max_depth: Option<u32>,
    /// Whether to sample $\psi$ rows with replacement (`false` default per Liu et al. 2008).
    pub bootstrap: bool,
    /// Expected anomaly proportion in `(0.0, 0.5]` used to calibrate `threshold()` during `fit` (default `0.1`).
    pub contamination: f64,
    /// Parallelism settings (tree-level parallelism across `ThreadPool`).
    pub parallelism: ParallelismConfig,
    /// Seed and determinism settings (`0`-ULP `1T == NT` guaranteed).
    pub determinism: DeterminismConfig,
}

impl Default for IsolationForestConfig {
    fn default() -> Self {
        Self {
            n_trees: 100,
            max_samples: SubsampleSpec::Count(256),
            max_depth: None,
            bootstrap: false,
            contamination: 0.1,
            parallelism: ParallelismConfig::default(),
            determinism: DeterminismConfig::default(),
        }
    }
}

impl IsolationForestConfig {
    /// Sets the number of isolation trees (`>= 1`).
    #[inline]
    pub const fn with_n_trees(mut self, n_trees: u32) -> Self {
        self.n_trees = n_trees;
        self
    }

    /// Sets the per-tree subsample size specification.
    #[inline]
    pub const fn with_max_samples(mut self, max_samples: SubsampleSpec) -> Self {
        self.max_samples = max_samples;
        self
    }

    /// Sets the optional explicit tree height limit (`0..=64` when `Some`).
    #[inline]
    pub fn with_max_depth(mut self, max_depth: impl Into<Option<u32>>) -> Self {
        self.max_depth = max_depth.into();
        self
    }

    /// Enables or disables sampling with replacement.
    #[inline]
    pub const fn with_bootstrap(mut self, bootstrap: bool) -> Self {
        self.bootstrap = bootstrap;
        self
    }

    /// Sets the expected anomaly proportion in `(0.0, 0.5]` for threshold calibration.
    #[inline]
    pub const fn with_contamination(mut self, contamination: f64) -> Self {
        self.contamination = contamination;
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

    /// Enables or disables strict deterministic execution mode.
    #[inline]
    pub const fn with_deterministic(mut self, deterministic: bool) -> Self {
        self.determinism.deterministic = deterministic;
        self
    }

    /// Validates all Isolation Forest configuration invariants without clamping.
    pub fn validate(&self) -> Result<()> {
        if self.n_trees == 0 {
            return Err(invalid_config("n_trees", "must be >= 1, got 0"));
        }
        self.max_samples.validate()?;
        validate_optional_max_depth(self.max_depth)?;
        if !self.contamination.is_finite() || self.contamination <= 0.0 || self.contamination > 0.5
        {
            return Err(invalid_config(
                "contamination",
                format!(
                    "must be finite and in (0.0, 0.5], got {}",
                    self.contamination
                ),
            ));
        }
        self.parallelism.validate()?;
        self.determinism.validate()?;
        Ok(())
    }
}

/// Optional per-fit metadata (categorical feature kinds, sample weights, and sampling geometry).
#[derive(Clone, Copy, Debug, Default)]
pub struct ForestFitOptions<'a> {
    /// Optional logical feature domain kinds (`len == n_cols`; defaults to all [`FeatureKind::Numerical`]).
    pub feature_kinds: Option<&'a [FeatureKind]>,
    /// Optional finite non-negative sample weights (`len == n_rows`, `sum > 0.0`).
    pub sample_weight: Option<WeightSlice<'a>>,
    /// Optional row sampling geometry (`Uniform` default, `Clustered`, or `Stratified`).
    pub sampling_strategy: Option<&'a SamplingStrategy>,
}

impl<'a> ForestFitOptions<'a> {
    /// Creates default empty fit options (all numerical features, unit sample weights, uniform sampling).
    #[inline]
    pub const fn new() -> Self {
        Self {
            feature_kinds: None,
            sample_weight: None,
            sampling_strategy: None,
        }
    }

    /// Attaches explicit per-feature [`FeatureKind`] descriptors (`len == n_cols`).
    #[inline]
    pub const fn with_feature_kinds(mut self, feature_kinds: &'a [FeatureKind]) -> Self {
        self.feature_kinds = Some(feature_kinds);
        self
    }

    /// Attaches non-negative finite `f32` per-sample weights (`len == n_rows`).
    #[inline]
    pub const fn with_sample_weight(mut self, sample_weight: &'a [f32]) -> Self {
        self.sample_weight = Some(WeightSlice::from_f32(sample_weight));
        self
    }

    /// Attaches non-negative finite `f64` per-sample weights (`len == n_rows`).
    #[inline]
    pub const fn with_sample_weight_f64(mut self, sample_weight: &'a [f64]) -> Self {
        self.sample_weight = Some(WeightSlice::from_f64(sample_weight));
        self
    }

    /// Attaches non-negative finite per-sample weights from a [`WeightSlice`] (`len == n_rows`).
    #[inline]
    pub const fn with_sample_weight_slice(mut self, sample_weight: WeightSlice<'a>) -> Self {
        self.sample_weight = Some(sample_weight);
        self
    }

    /// Attaches a row sampling geometry ([`SamplingStrategy::Uniform`],
    /// [`SamplingStrategy::Clustered`], or [`SamplingStrategy::Stratified`]).
    #[inline]
    pub const fn with_sampling_strategy(mut self, sampling_strategy: &'a SamplingStrategy) -> Self {
        self.sampling_strategy = Some(sampling_strategy);
        self
    }
}
