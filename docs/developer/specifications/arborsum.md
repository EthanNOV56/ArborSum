# Specification: `arborsum` (L2 Facade)

- **Crate:** `crates/arborsum` (`version = "0.3.0"`, `edition = "2024"`, `rust-version = "1.89"`)
- **Dependencies:** `arborsum-core`, `arborsum-gbdt`, `arborsum-forest`, `arborsum-shap`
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
- `pub use arborsum_gbdt::metrics;`
- `pub use arborsum_forest as forest;`
- `pub use arborsum_forest::{exact, histogram_custom, membership, sampling};`
- `pub use arborsum_shap as shap;`
- `pub mod prelude;` (curated everyday re-exports intentionally omitting `crate::Result` so `use arborsum::prelude::*;` never shadows `std::result::Result`)
- `pub const VERSION: &str = env!("CARGO_PKG_VERSION");`

### Top-Level Convenience Re-Exports
To keep common workflows ergonomic while preserving full submodule clarity, `arborsum` re-exports primary user-facing entry types at the crate root:
- **Core primitives, views & tree IR (`arborsum-core`):** `ArborError`, `Result`, `FeatureKind`, `FloatSlice`, `TargetSlice`, `WeightSlice`, `FloatSliceIter`, `GradHess`, `GradHessF64`, `GradHessPrecision`, `BinMapper`, `BinMappers`, `BinningConfig`, `QuantizedDataset`, `RowMajorView`, `ColMajorView`, `CsrView`, `RowBlockView`, `BoostingConfig`, `BoostingType`, `DartConfig`, `DeterminismConfig`, `GossConfig`, `MultiOutputStrategy`, `ObjectiveSpec`, `ParallelMode`, `ParallelismConfig`, `RegularizationConfig`, `ThreadPool`, `TreeGrowthConfig`, `TreeGrowthPolicy`, `EnsembleTrees`, `FlatTree`, `ObliviousTree`, `ObliviousSplit`, `ObliviousLeafStat`, `PostTransform`, `TreeEnsemble` (including `.arbor` v3 / JSON v3 / LightGBM / XGBoost codecs, `predict_leaf_matrix*`, `predict_block_with_range*`).
- **GBDT (`arborsum-gbdt`):** `GbdtBooster`, `GbdtModel`, `FitOptions`, `EvalSet`, `EvalFeatures`, `EvalTargets`, `Objective`, `ObjectiveScratch`, `EvalScratch`, `GammaObjective`, `MultiRmseObjective`, `MultiQuantileObjective`, `NormalNllObjective`, `MapeObjective`, `MulticlassOvaObjective`, `XeNdcgObjective`, `TrainingTargets`, `LeafRenewalContext`, `Metric`, `BuiltinMetric`, `TrainingMetric`, `EarlyStopAction`, `EarlyStoppingTracker`, all 17 built-in metric structs, memory estimators (`TrainingMemoryEstimate`, `estimate_training_memory`, `estimate_training_bytes`, `estimate_quantized_training_memory`), and GBDT codec format constants (`GBDT_SECTION_VERSION`, `GBDT_MODEL_JSON_FORMAT`, `GBDT_MODEL_JSON_VERSION`).
- **Forests (`arborsum::forest` and facade exports):** `ForestConfig`, `CartConfig`, `RandomForestConfig`, `ExtraTreesConfig`, `IsolationForestConfig`, `ForestFitOptions`, `HonestConfig`, `SplitStrategy`, `MaxFeatures`, `SubsampleSpec`, `RegressionCriterion`, `ClassificationCriterion`, `SamplingStrategy`, `TreeGroupProvenance`, `ForestLeafMembership`, `SparseKernelWeights`, `KernelWeightsWorkspace`, `WeightedQuantileWorkspace`, `ExactForestWorkspace`, `ExactSplitRule`, `NodeSplitContext`, `SortedNumericalFeature`, `NumericalSplitChoice`, `TreeSampleSplit`, `CustomFitError`, `ExactCustomForestBuilder`, `ExactCustomForestWorkspace`, `FittedExactCustomForest`, `NodeRelabeler`, `IdentityRelabeler`, `HistogramSplitRule`, `HistogramCustomForestBuilder`, `HistogramCustomForestWorkspace`, `FittedHistogramCustomForest`, `CartRegressor`, `FittedCartRegressor`, `CartClassifier`, `FittedCartClassifier`, `RandomForestRegressor`, `FittedRandomForestRegressor`, `RandomForestClassifier`, `FittedRandomForestClassifier`, `ExtraTreesRegressor`, `FittedExtraTreesRegressor`, `ExtraTreesClassifier`, `FittedExtraTreesClassifier`, `IsolationForest`, `FittedIsolationForest`.
- **TreeSHAP (`arborsum::shap` and facade exports):** `TreeShapAlgorithm`, `CoverSource`, `TreeShapConfig`, `ShapOutputLayout`, `ShapInteractionLayout`, `ShapWorkspace`, `TreeShapExplainer` (including `allocate_interaction_workspace` & `explain_interactions_block*_with_workspace_into`), `InterventionalTreeShapExplainer`.

---

## 3. Release & Packaging Contract

- Topological crates.io publication order: `arborsum-core` → (`arborsum-gbdt`, `arborsum-forest`, `arborsum-shap`) → `arborsum`.
- Verified offline via `just publish-check` (`cargo publish --dry-run -p arborsum-core`, `cargo publish --workspace --dry-run`, `cargo package --workspace --list`, `just doc`, `just msrv`, `just deny`).
