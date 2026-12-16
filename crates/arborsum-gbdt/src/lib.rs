//! Histogram gradient boosted decision trees (GBDT) for ArborSum.
//!
//! `arborsum-gbdt` is a 100% safe-Rust (`#![forbid(unsafe_code)]`), zero-external-dependency L1
//! algorithm crate built strictly atop `arborsum-core`:
//!
//! - [`objective`]: Extensible [`Objective`] trait, [`TrainingTargets`], [`LeafRenewalContext`],
//!   and all 9 built-in objectives (`L2`, `L1`, `Huber`, `Quantile`, `Poisson`, `Tweedie`,
//!   `BinaryLogLoss`, `MulticlassSoftmax`, `LambdaRank`).
//! - [`split`]: Exact `-2 * obj(w)` gain evaluation, L1/L2/`max_delta_step`/`path_smooth`
//!   regularization, single-pass missing-value routing, `{all finite} vs {NaN}` isolation,
//!   exact Fisher `O(K log K)` optimal categorical partitioning with complement-aware raw-category
//!   bitset encoding, monotone bound propagation, packed-`u64` whole-path interaction constraints,
//!   exact integer `u32` bin counts, and strict total-order tie-breaking.
//! - [`builder`]: Zero-allocation [`GbdtWorkspace`] implementing unified leaf-wise & depth-wise
//!   tree growth, multi-output softmax workspaces, `O(N)` GOSS sampling, `L1`/`Quantile` leaf
//!   renewal, `sub_depth < 8` cancellation-guarded histogram subtraction, Knuth Algorithm S
//!   row/feature subsampling, quantized OOB & incremental validation score updates, and `0`-ULP
//!   `1T == NT` / `ForceColWise == ForceRowWise == Auto` determinism.
//! - [`model`]: User-facing [`GbdtBooster`], [`FitOptions`], [`EvalSet`], [`EvalFeatures`],
//!   and [`GbdtModel`] fit/predict/early-stopping APIs.
//! - [`io`]: Zero-dependency `.arbor` v1 binary, strict RFC-8259 JSON, and LightGBM/XGBoost
//!   export codecs for [`GbdtModel`].
//! - [`metrics`]: Extensible [`Metric`] trait, 10 built-in deterministic metrics,
//!   [`EarlyStoppingTracker`], and weighted regression/classification evaluation helpers.

#![forbid(unsafe_code)]

pub mod builder;
pub mod io;
pub mod metrics;
pub mod model;
pub mod objective;
pub mod split;

pub use arborsum_core::{
    ArborError, BoostingConfig, FeatureKind, FlatTree, GossConfig, ObjectiveSpec, PostTransform,
    Result, TreeEnsemble, TreeGrowthConfig, TreeGrowthPolicy,
};
pub use builder::{CompiledTreeBuffer, GbdtWorkspace};
pub use io::{GBDT_MODEL_JSON_FORMAT, GBDT_MODEL_JSON_VERSION, GBDT_SECTION_VERSION};
pub use metrics::{
    BinaryAuc, BinaryLogLoss, BuiltinMetric, EarlyStopAction, EarlyStoppingTracker, EvalTargets,
    HuberLoss, Mae, Metric, MulticlassLogLoss, NdcgAtK, PoissonDeviance, QuantileLoss, Rmse,
    TrainingMetric, TweedieDeviance,
};
pub use model::{EvalFeatures, EvalSet, FitOptions, GbdtBooster, GbdtModel};
pub use objective::{
    BinaryLogLossObjective, HuberObjective, L1Objective, L2Objective, LambdaRankObjective,
    LeafRenewalContext, MulticlassSoftmaxObjective, Objective, PoissonObjective, QuantileObjective,
    TrainingTargets, TweedieObjective, objective_from_spec, validate_supported_objective,
};
pub use split::{
    CandidateSplit, CatBinEntry, CategoricalSplitParams, DEFAULT_MAX_CAT_THRESHOLD,
    InteractionTracker, MAX_RAW_CAT_BITSET_ID, MonotoneBounds, SplitWorkspace, compute_leaf_weight,
    compute_leaf_weight_with_bounds, compute_node_score_at_weight, encode_raw_categorical_bitset,
    evaluate_categorical_feature_split, evaluate_numerical_feature_split,
    evaluate_numerical_feature_split_with_bounds, fill_quantized_categorical_bitset,
    fill_quantized_categorical_bitset_with_missing, leaf_gain, leaf_gain_given_weight,
    leaf_gain_unconstrained, leaf_gain_with_bounds, propagate_monotone_bounds, soft_threshold_l1,
    validate_monotone_constraints,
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
