//! Strict, non-clamping validated configuration primitives.

use crate::error::{ArborError, Result};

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
        Self {
            seed: 42,
            deterministic: false,
            deterministic_row_block_size: 2048,
        }
    }
}

impl DeterminismConfig {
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
        Self {
            max_bin: 255,
            min_data_in_bin: 3,
            subsample_for_bin: 200_000,
            enable_efb: true,
            max_efb_conflict_rate: 1e-4,
            sparse_threshold: 0.7,
        }
    }
}

impl BinningConfig {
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
        /// Optional maximum depth (`1..=64` when specified).
        max_depth: Option<u32>,
    },
    /// Level-by-level breadth-first expansion.
    DepthWise {
        /// Maximum tree depth (`1..=30`).
        max_depth: u32,
        /// Optional cap on total leaves (`>= 2` when specified).
        max_leaves: Option<u32>,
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
                    && !(1..=MAX_LEAF_WISE_DEPTH).contains(&d)
                {
                    return Err(invalid_config(
                        "max_depth",
                        format!("must be in 1..={MAX_LEAF_WISE_DEPTH}, got {d}"),
                    ));
                }
                Ok(())
            }
            Self::DepthWise {
                max_depth,
                max_leaves,
            } => {
                if !(1..=MAX_DEPTH_WISE_DEPTH).contains(&max_depth) {
                    return Err(invalid_config(
                        "max_depth",
                        format!("must be in 1..={MAX_DEPTH_WISE_DEPTH}, got {max_depth}"),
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
        }
    }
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
        Self {
            policy: TreeGrowthPolicy::default(),
            min_child_samples: 20,
            min_child_weight: 1e-3,
            min_split_gain: 0.0,
        }
    }
}

impl TreeGrowthConfig {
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
}

impl RegularizationConfig {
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

/// Built-in loss objective specification.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum ObjectiveSpec {
    /// Mean squared error (L2 regression).
    #[default]
    L2,
    /// Mean absolute error (L1 regression).
    L1,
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
    /// Binary logistic cross-entropy loss.
    BinaryLogLoss,
    /// Multiclass softmax cross-entropy loss (`num_classes >= 3`).
    MulticlassSoftmax {
        /// Number of target classes (use `BinaryLogLoss` for 2 classes).
        num_classes: u32,
    },
    /// Pairwise LambdaRank optimizing NDCG@`ndcg_truncation` (`>= 1`).
    LambdaRank {
        /// NDCG evaluation cutoff (`>= 1`).
        ndcg_truncation: u32,
    },
}

impl ObjectiveSpec {
    /// Validates objective-specific hyperparameters.
    pub fn validate(&self) -> Result<()> {
        match *self {
            Self::L2 | Self::L1 | Self::BinaryLogLoss => Ok(()),
            Self::Huber { delta } => validate_positive_finite("delta", delta),
            Self::Quantile { alpha } => {
                if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
                    return Err(invalid_config(
                        "alpha",
                        format!("must be finite and in (0.0, 1.0), got {alpha}"),
                    ));
                }
                Ok(())
            }
            Self::Poisson { max_delta_step } => {
                validate_positive_finite("max_delta_step", max_delta_step)
            }
            Self::Tweedie { variance_power } => {
                if !variance_power.is_finite() || variance_power <= 1.0 || variance_power >= 2.0 {
                    return Err(invalid_config(
                        "variance_power",
                        format!("must be finite and in (1.0, 2.0), got {variance_power}"),
                    ));
                }
                Ok(())
            }
            Self::MulticlassSoftmax { num_classes } => {
                if num_classes < 3 {
                    return Err(invalid_config(
                        "num_classes",
                        format!(
                            "must be >= 3 for MulticlassSoftmax (use BinaryLogLoss for 2 classes), got {num_classes}"
                        ),
                    ));
                }
                Ok(())
            }
            Self::LambdaRank { ndcg_truncation } => {
                if ndcg_truncation == 0 {
                    return Err(invalid_config("ndcg_truncation", "must be >= 1, got 0"));
                }
                Ok(())
            }
        }
    }
}

/// Top-level validated gradient boosting configuration.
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
        }
    }
}

impl BoostingConfig {
    /// Validates all nested configurations and cross-field constraints.
    pub fn validate(&self) -> Result<()> {
        self.objective.validate()?;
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

        for bad_depth in [0, MAX_LEAF_WISE_DEPTH + 1] {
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

        for bad_depth in [0, MAX_DEPTH_WISE_DEPTH + 1] {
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
}
