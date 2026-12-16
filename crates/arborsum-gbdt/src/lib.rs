//! Histogram gradient boosted decision trees (GBDT) for ArborSum.
//!
//! `arborsum-gbdt` is a 100% safe-Rust (`#![forbid(unsafe_code)]`), zero-external-dependency L1
//! algorithm crate built strictly atop `arborsum-core`:
//!
//! - [`objective`]: Extensible [`Objective`] trait, [`TrainingTargets`], and built-in
//!   [`L2Objective`] & [`BinaryLogLossObjective`].
//! - [`split`]: Exact `-2 * obj(w)` gain evaluation, L1/L2/`max_delta_step`/`path_smooth`
//!   regularization, single-pass missing-value routing, `{all finite} vs {NaN}` isolation,
//!   exact integer `u32` bin counts, and strict total-order tie-breaking.
//! - [`builder`]: Zero-allocation [`GbdtWorkspace`] implementing unified leaf-wise & depth-wise
//!   tree growth, `sub_depth < 8` cancellation-guarded histogram subtraction, Knuth Algorithm S
//!   row/feature subsampling, quantized OOB score updates, and `0`-ULP `1T == NT` /
//!   `ForceColWise == ForceRowWise == Auto` determinism.
//! - [`model`]: User-facing [`GbdtBooster`], [`FitOptions`], and [`GbdtModel`] fit/predict APIs.
//! - [`metrics`]: Weighted & unweighted regression (`mse`, `rmse`, `r2_score`) and binary
//!   classification (`binary_logloss`, `binary_logloss_from_raw`, `accuracy`) evaluation metrics.

#![forbid(unsafe_code)]

pub mod builder;
pub mod metrics;
pub mod model;
pub mod objective;
pub mod split;

pub use arborsum_core::{
    ArborError, BoostingConfig, ObjectiveSpec, Result, TreeGrowthConfig, TreeGrowthPolicy,
};
pub use builder::{CompiledTreeBuffer, GbdtWorkspace};
pub use metrics::TrainingMetric;
pub use model::{FitOptions, GbdtBooster, GbdtModel};
pub use objective::{
    BinaryLogLossObjective, L2Objective, Objective, TrainingTargets, objective_from_spec,
    validate_supported_objective,
};
pub use split::{
    CandidateSplit, compute_leaf_weight, evaluate_numerical_feature_split, leaf_gain,
    leaf_gain_given_weight, leaf_gain_unconstrained, soft_threshold_l1,
};

/// Validates a [`BoostingConfig`] for GBDT training without silent clamping.
pub fn validate_gbdt_config(cfg: &BoostingConfig) -> Result<()> {
    cfg.validate()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_gbdt_config_accepts_default_and_depth_wise_configs() {
        let default_cfg = BoostingConfig::default();
        assert!(validate_gbdt_config(&default_cfg).is_ok());

        let mut depth_cfg = BoostingConfig {
            objective: ObjectiveSpec::BinaryLogLoss,
            n_estimators: 250,
            learning_rate: 0.05,
            subsample: 0.8,
            colsample_bytree: 0.8,
            ..BoostingConfig::default()
        };
        depth_cfg.growth = TreeGrowthConfig {
            policy: TreeGrowthPolicy::DepthWise {
                max_depth: 6,
                max_leaves: Some(64),
            },
            min_child_samples: 10,
            min_child_weight: 1.0,
            min_split_gain: 0.01,
        };
        assert!(validate_gbdt_config(&depth_cfg).is_ok());
    }

    #[test]
    fn validate_gbdt_config_rejects_invalid_configs() {
        let bad_lr = BoostingConfig {
            learning_rate: 0.0,
            ..BoostingConfig::default()
        };
        assert!(matches!(
            validate_gbdt_config(&bad_lr),
            Err(ArborError::InvalidConfig {
                field: "learning_rate",
                ..
            })
        ));

        let mut bad_cross = BoostingConfig::default();
        bad_cross.regularization.path_smooth = 2.0;
        bad_cross.growth.min_child_samples = 1;
        assert!(matches!(
            validate_gbdt_config(&bad_cross),
            Err(ArborError::InvalidConfig {
                field: "path_smooth",
                ..
            })
        ));
    }
}
