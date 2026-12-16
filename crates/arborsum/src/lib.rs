//! ArborSum public facade crate.
//!
//! Re-exports the layered workspace crates under a single stable entry point:
//! - [`core`]: L0 numeric primitives, errors, validated configurations, PRNGs, kernels,
//!   flat tree IR, and synthetic workloads.
//! - [`gbdt`]: L1 histogram gradient boosted decision trees ([`GbdtBooster`], [`GbdtModel`],
//!   [`FitOptions`], and evaluation metrics).
//! - [`forest`]: L1 tree ensemble algorithms.
//! - [`shap`]: L1 TreeSHAP interpretability algorithms.

#![forbid(unsafe_code)]

pub use arborsum_core as core;
pub use arborsum_forest as forest;
pub use arborsum_gbdt as gbdt;
pub use arborsum_shap as shap;

pub use arborsum_core::{
    ArborError, BoostingConfig, FeatureKind, GossConfig, ObjectiveSpec, Result, RowBlockView,
    RowMajorView, TreeGrowthConfig, TreeGrowthPolicy,
};
pub use arborsum_gbdt::{
    BinaryAuc, BinaryLogLoss, BuiltinMetric, EarlyStopAction, EarlyStoppingTracker, EvalFeatures,
    EvalSet, EvalTargets, FitOptions, GbdtBooster, GbdtModel, HuberLoss, LeafRenewalContext, Mae,
    Metric, MulticlassLogLoss, NdcgAtK, Objective, PoissonDeviance, QuantileLoss, Rmse,
    TrainingMetric, TrainingTargets, TweedieDeviance,
};

/// Semantic version of the ArborSum workspace crate.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
