//! Histogram gradient boosted decision trees (GBDT) for ArborSum.
//!
//! `arborsum-gbdt` is a safe-Rust L1 algorithm crate built strictly atop
//! `arborsum-core`. Planned Phase 1 functionality includes leaf-wise and
//! depth-wise histogram builders, built-in and extensible objectives/metrics,
//! Fisher categorical partitioning, GOSS, monotone and interaction constraints,
//! and cross-framework model codecs.
//!
//! Milestone M0 establishes the crate boundary, core boosting type re-exports,
//! and the validated [`validate_gbdt_config`] entry point.

#![forbid(unsafe_code)]

pub use arborsum_core::{
    ArborError, BoostingConfig, ObjectiveSpec, Result, TreeGrowthConfig, TreeGrowthPolicy,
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
