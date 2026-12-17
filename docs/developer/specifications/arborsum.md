# Specification: `arborsum` (L2 Facade)

- **Crate:** `crates/arborsum` (`version = "0.1.0"`, `edition = "2024"`, `rust-version = "1.88"`)
- **Dependencies:** `arborsum-core`, `arborsum-gbdt`, `arborsum-forest`, `arborsum-shap` (zero external dependencies)
- **Safety Policy:** `#![forbid(unsafe_code)]` (100% safe Rust)

---

## 1. Purpose & Boundary Contract

`arborsum` is a pure re-export facade providing a single stable entry point for callers who want GBDT, CART/Random Forest/ExtraTrees/Isolation Forest, exact TreeSHAP, flat-tree inference, and native/LightGBM/XGBoost codecs without managing four separate crate imports.

It contains **zero algorithm logic and zero compatibility shims**: every symbol is re-exported directly from its owning L0 or L1 crate so downstream callers can mix `arborsum::*` and direct `arborsum_*::*` dependencies seamlessly with identical Rust types.

---

## 2. Exported Modules & Symbols

### Submodule Namespaces
- `pub use arborsum_core as core;`
- `pub use arborsum_core::io;`
- `pub use arborsum_gbdt as gbdt;`
- `pub use arborsum_forest as forest;`
- `pub use arborsum_shap as shap;`
- `pub const VERSION: &str = env!("CARGO_PKG_VERSION");`

### Top-Level Convenience Re-Exports
To keep common workflows ergonomic while preserving full submodule clarity, `arborsum` re-exports primary user-facing entry types at the crate root:
- **Core primitives, views & tree IR (`arborsum-core`):** `ArborError`, `Result`, `FeatureKind`, `BinMapper`, `BinMappers`, `RowMajorView`, `ColMajorView`, `CsrView`, `RowBlockView`, `BoostingConfig`, `GossConfig`, `ObjectiveSpec`, `TreeGrowthConfig`, `TreeGrowthPolicy`, `FlatTree`, `PostTransform`, `TreeEnsemble` (including `.arbor`/JSON/LightGBM/XGBoost codec methods).
- **GBDT (`arborsum-gbdt`):** `GbdtBooster`, `GbdtModel`, `FitOptions`, `EvalSet`, `EvalFeatures`, `EvalTargets`, `Objective`, `TrainingTargets`, `LeafRenewalContext`, `Metric`, `BuiltinMetric`, `TrainingMetric`, `EarlyStopAction`, `EarlyStoppingTracker`, all 10 built-in metric structs (`Rmse`, `Mae`, `HuberLoss`, `QuantileLoss`, `PoissonDeviance`, `TweedieDeviance`, `BinaryLogLoss`, `BinaryAuc`, `MulticlassLogLoss`, `NdcgAtK`), and GBDT codec format constants (`GBDT_SECTION_VERSION`, `GBDT_MODEL_JSON_FORMAT`, `GBDT_MODEL_JSON_VERSION`).
- **Forests (`arborsum::forest` and facade exports):** `ForestConfig`, `CartConfig`, `RandomForestConfig`, `ExtraTreesConfig`, `IsolationForestConfig`, `ForestFitOptions`, `MaxFeatures`, `SubsampleSpec`, `RegressionCriterion`, `ClassificationCriterion`, `CartRegressor`, `FittedCartRegressor`, `CartClassifier`, `FittedCartClassifier`, `RandomForestRegressor`, `FittedRandomForestRegressor`, `RandomForestClassifier`, `FittedRandomForestClassifier`, `ExtraTreesRegressor`, `FittedExtraTreesRegressor`, `ExtraTreesClassifier`, `FittedExtraTreesClassifier`, `IsolationForest`, `FittedIsolationForest`.
- **TreeSHAP (`arborsum::shap` and facade exports):** `TreeShapAlgorithm`, `CoverSource`, `TreeShapConfig`, `ShapOutputLayout`, `ShapInteractionLayout`, `ShapWorkspace`, `TreeShapExplainer`, `InterventionalTreeShapExplainer`.

---

## 3. Release & Packaging Contract

- Topological crates.io publication order: `arborsum-core` → (`arborsum-gbdt`, `arborsum-forest`, `arborsum-shap`) → `arborsum`.
- Verified offline via `just publish-check` (`cargo publish --dry-run -p arborsum-core`, `cargo publish --workspace --dry-run`, `cargo package --workspace --list`, `just doc`, `just msrv`, `just deny`).
