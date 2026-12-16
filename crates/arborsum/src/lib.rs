//! ArborSum public facade crate.
//!
//! Re-exports the layered workspace crates under a single stable entry point:
//! - [`core`]: L0 numeric primitives, errors, validated configurations, PRNGs, and synthetic workloads.
//! - [`gbdt`]: L1 histogram gradient boosted decision trees.
//! - [`forest`]: L1 tree ensemble algorithms.
//! - [`shap`]: L1 TreeSHAP interpretability algorithms.

#![forbid(unsafe_code)]

pub use arborsum_core as core;
pub use arborsum_forest as forest;
pub use arborsum_gbdt as gbdt;
pub use arborsum_shap as shap;

/// Semantic version of the ArborSum workspace crate.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
