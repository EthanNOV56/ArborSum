//! Histogram gradient boosted decision trees (GBDT) for ArborSum.
//!
//! `arborsum-gbdt` is a 100% safe-Rust (`#![forbid(unsafe_code)]`) L1
//! algorithm crate built strictly atop `arborsum-core`:
//!
//! - [`objective`]: Extensible [`Objective`] trait, [`TrainingTargets`], [`ObjectiveScratch`],
//!   [`LeafRenewalContext`], and all 16 built-in objectives (`L2`, `L1`, `Mape`, `Huber`,
//!   `Quantile`, `Poisson`, `Tweedie`, `Gamma`, `BinaryLogLoss`, `MulticlassSoftmax`,
//!   `MulticlassOva`, `MultiRMSE`, `MultiQuantile`, `NormalNLL`, `LambdaRank`, `XeNdcg`).
//! - [`split`]: Exact `-2 * obj(w)` gain evaluation, L1/L2/`max_delta_step`/`path_smooth`
//!   regularization, single-pass missing-value routing, `{all finite} vs {NaN}` isolation,
//!   exact Fisher `O(K log K)` optimal categorical partitioning with complement-aware raw-category
//!   bitset encoding, monotone bound propagation, packed-`u64` whole-path interaction constraints,
//!   exact integer `u32` bin counts, and strict total-order tie-breaking.
//! - [`builder`] & [`oblivious`]: Zero-allocation [`GbdtWorkspace`] implementing unified
//!   leaf-wise, depth-wise, and symmetric oblivious tree growth, `SeparateTrees` & `VectorLeaf`
//!   multi-output layouts, `Gbdt`/`Rf`/`Dart` boosting modes, `GradHessPrecision::{F32, F64}`,
//!   `O(N)` GOSS sampling, `L1`/`Mape`/`Quantile`/`MultiQuantile` leaf renewal, `sub_depth < 32`
//!   and `2^20` cancellation-guarded histogram subtraction, Knuth Algorithm S row/feature
//!   subsampling, zero-copy row-subset training/eval, pre-flight [`estimate_training_memory`] /
//!   [`estimate_training_bytes`], and `0`-ULP `1T == NT` determinism.
//! - [`model`]: User-facing [`GbdtBooster`], [`FitOptions`] (including `with_train_rows`),
//!   [`EvalSet`], [`EvalFeatures`] (including `QuantizedSubset`), and [`GbdtModel`]
//!   fit/continue/predict/leaf-matrix/tree-range/early-stopping APIs.
//! - [`io`]: Zero-dependency `.arbor` v3 binary, strict RFC-8259 JSON v3 (with v1/v2
//!   backward-compatible decode), and LightGBM/XGBoost export codecs for [`GbdtModel`].
//! - [`metrics`]: Extensible [`Metric`] trait, [`EvalScratch`], 17 built-in deterministic metrics,
//!   [`EarlyStoppingTracker`] (with optional `rtol`), and weighted `f32`/`f64` evaluation helpers.
//!
//! # Examples
//!
//! ## Deterministic L2 Regression with Fluent Configuration
//!
//! ```
//! use arborsum_core::RowMajorView;
//! use arborsum_gbdt::{BoostingConfig, GbdtBooster};
//!
//! let n_rows = 64usize;
//! let n_cols = 2usize;
//! let mut x = vec![0.0_f32; n_rows * n_cols];
//! let mut y = vec![0.0_f32; n_rows];
//! for r in 0..n_rows {
//!     let x0 = (r as f32) / (n_rows as f32);
//!     let x1 = ((r * 5) % 11) as f32 / 11.0;
//!     x[r * n_cols] = x0;
//!     x[r * n_cols + 1] = x1;
//!     y[r] = 3.0 * x0 - 1.5 * x1;
//! }
//! let view = RowMajorView::try_new(&x, n_rows, n_cols)?;
//!
//! let cfg = BoostingConfig::l2()
//!     .with_n_estimators(16)
//!     .with_learning_rate(0.15)
//!     .with_leaf_wise(8, Some(4))
//!     .with_min_child_samples(4)
//!     .with_reg_lambda(1.0)
//!     .with_threads(1)
//!     .with_deterministic(true);
//!
//! let model = GbdtBooster::new(cfg)?.fit_row_major_f32(view, &y)?;
//! assert_eq!(model.num_trees(), 16);
//! let pred = model.predict_row_f32(&[0.5, 0.25])?;
//! assert!(pred.is_finite());
//! # Ok::<(), arborsum_core::ArborError>(())
//! ```
//!
//! ## Binary Classification with Categoricals, Validation Early Stopping, and `.arbor` Round-Trip
//!
//! ```
//! use arborsum_core::RowMajorView;
//! use arborsum_gbdt::{
//!     BinaryAuc, BoostingConfig, EvalSet, FeatureKind, FitOptions, GbdtBooster, GbdtModel,
//! };
//!
//! let n_cols = 2usize;
//! let build_split = |n: usize| {
//!     let mut x = vec![0.0_f32; n * n_cols];
//!     let mut y = vec![0.0_f32; n];
//!     for r in 0..n {
//!         let cat = (r % 4) as u32;
//!         let num = ((r * 7) % 19) as f32 / 19.0 - 0.5;
//!         x[r * n_cols] = num;
//!         x[r * n_cols + 1] = cat as f32;
//!         y[r] = if matches!(cat, 1 | 3) || num > 0.2 { 1.0 } else { 0.0 };
//!     }
//!     (x, y)
//! };
//! let (x_tr, y_tr) = build_split(80);
//! let (x_va, y_va) = build_split(32);
//! let tr_view = RowMajorView::try_new(&x_tr, 80, n_cols)?;
//! let va_view = RowMajorView::try_new(&x_va, 32, n_cols)?;
//! let kinds = [
//!     FeatureKind::Numerical,
//!     FeatureKind::Categorical { cardinality: 4 },
//! ];
//!
//! let cfg = BoostingConfig::binary()
//!     .with_n_estimators(25)
//!     .with_learning_rate(0.2)
//!     .with_depth_wise(3, Some(8))
//!     .with_min_child_samples(4)
//!     .with_early_stopping_rounds(5)
//!     .with_threads(1);
//!
//! let model = GbdtBooster::new(cfg)?.fit_row_major_f32_with_options(
//!     tr_view,
//!     &y_tr,
//!     FitOptions::new()
//!         .with_feature_kinds(&kinds)
//!         .with_eval_set(EvalSet::from_row_major_f32(va_view, &y_va).with_metric(&BinaryAuc)),
//! )?;
//! let bytes = model.to_arbor_bytes();
//! let restored = GbdtModel::from_arbor_bytes(&bytes)?;
//! assert_eq!(
//!     model.predict_row_f32(&[0.3, 1.0])?.to_bits(),
//!     restored.predict_row_f32(&[0.3, 1.0])?.to_bits(),
//! );
//! # Ok::<(), arborsum_core::ArborError>(())
//! ```

#![forbid(unsafe_code)]

pub mod builder;
pub mod io;
pub mod metrics;
pub mod model;
pub mod objective;
pub mod oblivious;
pub mod split;

pub use arborsum_core::{
    ArborError, BoostingConfig, BoostingType, DartConfig, FeatureKind, FlatTree, FloatSlice,
    GossConfig, GradHess, GradHessF64, GradHessPrecision, MultiOutputStrategy, ObjectiveSpec,
    ObliviousLeafStat, ObliviousSplit, ObliviousTree, PostTransform, Result, TargetSlice,
    TreeEnsemble, TreeGrowthConfig, TreeGrowthPolicy, WeightSlice,
};
pub use builder::{
    CompiledTreeBuffer, GbdtWorkspace, TrainingMemoryEstimate, estimate_quantized_training_memory,
    estimate_training_bytes, estimate_training_memory,
};
pub use io::{GBDT_MODEL_JSON_FORMAT, GBDT_MODEL_JSON_VERSION, GBDT_SECTION_VERSION};
pub use metrics::{
    BinaryAuc, BinaryLogLoss, BuiltinMetric, EarlyStopAction, EarlyStoppingTracker, EvalScratch,
    EvalTargets, GammaDeviance, HuberLoss, Mae, Mape, Metric, MultiPinball, MultiRmse,
    MulticlassError, MulticlassLogLoss, MulticlassOvaLogLoss, NdcgAtK, NormalNll, PoissonDeviance,
    QuantileLoss, Rmse, TrainingMetric, TweedieDeviance,
};
pub use model::{EvalFeatures, EvalSet, FitOptions, GbdtBooster, GbdtModel};
pub use objective::{
    BinaryLogLossObjective, GammaObjective, HuberObjective, L1Objective, L2Objective,
    LambdaRankObjective, LeafRenewalContext, MapeObjective, MultiQuantileObjective,
    MultiRmseObjective, MulticlassOvaObjective, MulticlassSoftmaxObjective, NormalNllObjective,
    Objective, ObjectiveScratch, PoissonObjective, QuantileObjective, TrainingTargets,
    TweedieObjective, XeNdcgObjective, objective_from_spec, validate_supported_objective,
};
pub use oblivious::CompiledObliviousTreeBuffer;
pub use split::{
    CandidateSplit, CatBinEntry, CategoricalSplitParams, DEFAULT_MAX_CAT_THRESHOLD,
    InteractionTracker, MAX_RAW_CAT_BITSET_ID, MonotoneBounds, SplitWorkspace,
    VectorCandidateSplit, compute_leaf_weight, compute_leaf_weight_with_bounds,
    compute_node_score_at_weight, encode_raw_categorical_bitset,
    evaluate_categorical_feature_split, evaluate_numerical_feature_split,
    evaluate_numerical_feature_split_with_bounds, evaluate_vector_categorical_feature_split,
    evaluate_vector_numerical_feature_split, fill_quantized_categorical_bitset,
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
