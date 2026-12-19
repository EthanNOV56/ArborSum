# Specification: `arborsum-forest` (L1)

- **Crate:** `crates/arborsum-forest` (`version = "0.1.3"`, `edition = "2024"`, `rust-version = "1.88"`)
- **Dependencies:** `arborsum-core` only
- **Safety Policy:** `#![forbid(unsafe_code)]` (100% safe Rust)

---

## 1. Configuration Hierarchy (`config`)

All configuration structs expose public fields, fluent `.with_*()` builders, and strict non-clamping `validate(&self) -> Result<()>`:
- `MAX_FOREST_DEPTH = 64`.
- `MaxFeatures`: `All`, `Sqrt`, `Log2`, `Fraction(f64)` (`(0.0, 1.0]`), `Count(usize)` (`>= 1`).
- `SubsampleSpec`: `Count(usize)` (`>= 1`), `Fraction(f64)` (`(0.0, 1.0]`).
- `RegressionCriterion::SquaredError`; `ClassificationCriterion::{Gini, Entropy}`.
- `ForestConfig`: compact summary convertible via `From<ForestConfig>` into `RandomForestConfig` and `CartConfig`.
- `CartConfig`: `max_depth: Option<u32>` (`1..=64`), `min_samples_split >= 2`, `min_samples_leaf >= 1`, `max_features: MaxFeatures`, `min_impurity_decrease >= 0.0`, `binning`, `parallelism`, `determinism`.
- `RandomForestConfig`: adds `n_trees >= 1`, `bootstrap: bool` (default `true`), `max_samples: Option<SubsampleSpec>`, `oob_score: bool` (requires `bootstrap == true`; rejected unconditionally when `oob_score && !bootstrap`).
- `ExtraTreesConfig`: adds `n_random_splits >= 1` (default `1`), `bootstrap: bool` (default `false`), `oob_score` (requires `bootstrap == true` or subsampling `< n_rows`).
- `IsolationForestConfig`: `n_trees >= 1` (default `100`), `max_samples: SubsampleSpec` (default `Count(256)`, capped cleanly to `n_rows`), `max_depth: Option<u32>` (default `ceil(log2(psi))`), `bootstrap: bool`, `contamination` in `(0.0, 0.5]`, `parallelism`, `determinism`.
- `ForestFitOptions<'a>`: optional `feature_kinds` and `sample_weight` (`with_feature_kinds`, `with_sample_weight`).

---

## 2. Estimators & Fitted Models (`models`, `isolation`)

Every estimator and fitted model is `Send + Sync` and compiles directly into a validated `arborsum_core::TreeEnsemble`:

| Family | Estimator | Fitted Model | Ensemble Representation |
| --- | --- | --- | --- |
| CART Regression | `CartRegressor` | `FittedCartRegressor` | 1 tree, `num_outputs = 1`, `PostTransform::Identity` |
| CART Classification | `CartClassifier` | `FittedCartClassifier` | Binary ($K = 2$): 1 tree, `num_outputs = 1` (class-1 probability); Multiclass ($K \ge 3$): $K$ trees (1 logical tree, 1 output tree per class), `num_outputs = K`, `PostTransform::Identity` |
| Random Forest Regression | `RandomForestRegressor` | `FittedRandomForestRegressor` | $T$ trees pre-scaled by $1/T$, `num_outputs = 1`, OOB $R^2$ & predictions, MDI |
| Random Forest Classification | `RandomForestClassifier` | `FittedRandomForestClassifier` | Binary ($K = 2$): $T$ trees pre-scaled by $1/T$, `num_outputs = 1` (class-1 probability); Multiclass ($K \ge 3$): $T \cdot K$ trees pre-scaled by $1/T$, `num_outputs = K`; OOB accuracy & decision function, MDI |
| ExtraTrees Regression | `ExtraTreesRegressor` | `FittedExtraTreesRegressor` | $T$ trees pre-scaled by $1/T$, `num_outputs = 1`, OOB $R^2$ & predictions, MDI |
| ExtraTrees Classification | `ExtraTreesClassifier` | `FittedExtraTreesClassifier` | Binary ($K = 2$): $T$ trees pre-scaled by $1/T$, `num_outputs = 1` (class-1 probability); Multiclass ($K \ge 3$): $T \cdot K$ trees pre-scaled by $1/T$, `num_outputs = K`; OOB accuracy & decision function, MDI |
| Isolation Forest | `IsolationForest` | `FittedIsolationForest` | $T$ continuous raw-float `FlatTree`s with leaves $(d_\ell + c(n_\ell))/T$, `num_outputs = 1` |

### Fit & Predict Contracts
- For CART, Random Forest and Extra Trees, the regression gain floor is `64 * f64::EPSILON * root_variance` for each weighted draw. Classification retains the dimensionless `MIN_SPLIT_GAIN_EPS`. Both thresholds are combined with the configured `min_impurity_decrease` by taking the maximum.
- **Supervised models:** `fit_block`, `fit_row_major_f32`, `fit_quantized`; regression prediction (`predict_row_{f32,f64}`, `predict_block`, `predict_block_into`, `predict_row_major_f32`); classification prediction (`predict_proba_row_{f32,f64}_into`, `predict_proba_block`, `predict_proba_block_into`, `predict_proba_row_major_f32`, `predict_class_row_{f32,f64}`, `predict_class_block`, `predict_class_row_major_f32`).
- **Isolation Forest:** `fit_block`, `fit_row_major_f32`; accessors `ensemble`, `subsample_size`, `normalization_c`, `threshold`; inference `mean_path_length_row_{f32,f64}`, `anomaly_score_row_{f32,f64}`, `anomaly_score_block_into`, `anomaly_score_block`, `anomaly_score_row_major_f32`, `predict_is_anomaly_{row_f32,row_f64,block,row_major_f32}`.
- **Public helper math (`isolation`, `impurity`):**
  - `average_path_length(n: u32) -> f64` (exact 65-entry compile-time `HARMONIC_LUT` + 5-term Euler-Maclaurin for $n - 1 > 64$).
  - `anomaly_score_from_mean_path(mean_path_length: f64, normalization_c: f64) -> f64`.
  - `mse_split_gain`, `binary_gini_split_gain`, `binary_weighted_entropy`, `binary_entropy_split_gain`, `multiclass_gini_split_gain`, `multiclass_weighted_entropy`, `multiclass_entropy_split_gain`, `bitset_contains`, `encode_raw_categorical_bitset` (`MAX_FOREST_CLASSES = 4096`, `MIN_SPLIT_GAIN_EPS = 1e-15`).

---

## 3. Zero-Allocation Workspaces & Determinism (`builder`, `isolation`)

- `ForestBuilderWorkspace` (`try_new_regression`, `try_new_classification`, `build_trees_zero_alloc`) and `CompiledForestTreeBuf` guarantee **0 heap allocations** inside tree-building loops.
- `IsolationBuilderWorkspace` (`try_new`, `build_trees_zero_alloc`) guarantees **0 heap allocations** inside continuous Isolation Tree construction.
- **Bit-exact `0`-ULP `1T == NT` determinism:** Independent per-tree `fork_stream(t)` PRNGs and row-parallel ascending-tree OOB scoring produce identical `TreeEnsemble`s, predictions, OOB metrics, and MDI importances regardless of thread count.

See [Forest & TreeSHAP Algorithm Reference](../algorithms/forest-and-treeshap.md) for mathematical derivations.
