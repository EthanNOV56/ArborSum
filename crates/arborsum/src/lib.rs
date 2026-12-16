//! ArborSum public facade crate.
//!
//! Re-exports the layered workspace crates under a single stable entry point:
//! - [`core`]: L0 numeric primitives, errors, validated configurations, PRNGs, kernels,
//!   flat tree IR, and synthetic workloads.
//! - [`io`]: Zero-dependency `.arbor` v1 binary, strict RFC-8259 JSON, and LightGBM/XGBoost
//!   model codecs.
//! - [`gbdt`]: L1 histogram gradient boosted decision trees ([`GbdtBooster`], [`GbdtModel`],
//!   [`FitOptions`], model serialization, and evaluation metrics).
//! - [`forest`]: L1 tree ensemble algorithms.
//! - [`shap`]: L1 TreeSHAP interpretability algorithms.

#![forbid(unsafe_code)]

pub use arborsum_core as core;
pub use arborsum_core::io;
pub use arborsum_forest as forest;
pub use arborsum_gbdt as gbdt;
pub use arborsum_shap as shap;

pub use arborsum_core::{
    ArborError, BinMapper, BinMappers, BoostingConfig, ColMajorView, CsrView, FeatureKind,
    FlatTree, GossConfig, ObjectiveSpec, PostTransform, Result, RowBlockView, RowMajorView,
    TreeEnsemble, TreeGrowthConfig, TreeGrowthPolicy,
};
pub use arborsum_gbdt::{
    BinaryAuc, BinaryLogLoss, BuiltinMetric, EarlyStopAction, EarlyStoppingTracker, EvalFeatures,
    EvalSet, EvalTargets, FitOptions, GBDT_MODEL_JSON_FORMAT, GBDT_MODEL_JSON_VERSION,
    GBDT_SECTION_VERSION, GbdtBooster, GbdtModel, HuberLoss, LeafRenewalContext, Mae, Metric,
    MulticlassLogLoss, NdcgAtK, Objective, PoissonDeviance, QuantileLoss, Rmse, TrainingMetric,
    TrainingTargets, TweedieDeviance,
};

/// Semantic version of the ArborSum workspace crate.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
