# Specification: `arborsum-forest` (L1)

- **Crate:** `crates/arborsum-forest` (`version = "0.3.0"`, `edition = "2024"`, `rust-version = "1.89"`)
- **Dependencies:** `arborsum-core` only
- **Safety Policy:** `#![forbid(unsafe_code)]` (100% safe Rust)

---

## 1. Configuration Hierarchy (`config`)

All configuration structs expose public fields, fluent `.with_*()` builders, and strict non-clamping `validate(&self) -> Result<()>`:
- `MAX_FOREST_DEPTH = 64`.
- `MaxFeatures`: `All`, `Sqrt`, `Log2`, `Fraction(f64)` (`(0.0, 1.0]`), `Count(usize)` (`>= 1`).
- `SubsampleSpec`: `Count(usize)` (`>= 1`), `Fraction(f64)` (`(0.0, 1.0]`).
- `RegressionCriterion::SquaredError`; `ClassificationCriterion::{Gini, Entropy, EntropyLn}`.
- `SplitStrategy::{Histogram, Exact}` (default `Histogram`); `HonestConfig { split_fraction: f64 }` (`(0.0, 1.0)`, default `0.5`).
- `ForestConfig`: compact summary convertible via `From<ForestConfig>` into `RandomForestConfig` and `CartConfig`.
- `CartConfig`: `max_depth: Option<u32>` (`0..=64`), `min_samples_split >= 2`, `min_samples_leaf >= 1`, `max_features: MaxFeatures`, `min_impurity_decrease >= 0.0`, `split_strategy: SplitStrategy`, `grad_hess_precision: GradHessPrecision`, `soft_binary_targets: bool`, `zero_gain_balanced_tiebreak: bool`, `leaf_membership: bool`, `binning`, `parallelism`, `determinism`.
- `RandomForestConfig`: adds `n_trees >= 1`, `bootstrap: bool` (default `true`), `max_samples: Option<SubsampleSpec>`, `honesty: Option<HonestConfig>`, `oob_score: bool` (requires `bootstrap == true` or subsampling `< n_rows` when `!bootstrap`), `leaf_membership`, `split_strategy`, `grad_hess_precision`, `soft_binary_targets`, `zero_gain_balanced_tiebreak`.
- `ExtraTreesConfig`: adds `n_random_splits >= 1` (default `1`), `bootstrap: bool` (default `false`), `honesty: Option<HonestConfig>`, `oob_score` (requires `bootstrap == true` or subsampling `< n_rows`), `leaf_membership`, `split_strategy`, `grad_hess_precision`, `soft_binary_targets`, `zero_gain_balanced_tiebreak`.
- `IsolationForestConfig`: `n_trees >= 1` (default `100`), `max_samples: SubsampleSpec` (default `Count(256)`, capped cleanly to `n_rows`), `max_depth: Option<u32>` (`0..=64`, default `ceil(log2(psi))`), `bootstrap: bool`, `contamination` in `(0.0, 0.5]`, `parallelism`, `determinism`.
- `ForestFitOptions<'a>`: optional `feature_kinds` and `sample_weight: Option<WeightSlice<'a>>` (`with_feature_kinds`, `with_sample_weight`, `with_sample_weight_f64`, `with_sample_weight_slice`).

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
| Custom Exact Forest | `ExactCustomForestBuilder` | `FittedExactCustomForest` | $T$ exact numerical `FlatTree`s grown by user `ExactSplitRule<Ctx>` + optional `ForestLeafMembership`, `into_ensemble`, `into_parts` |
| Custom Histogram Forest | `HistogramCustomForestBuilder` | `FittedHistogramCustomForest` | $T$ quantized `FlatTree`s grown by user `HistogramSplitRule<Ctx>` + `NodeRelabeler<Ctx>` (`IdentityRelabeler`) + optional `ForestLeafMembership`, `into_ensemble`, `into_parts` |

### Fit, Predict, Membership & Impurity Contracts
- For CART, Random Forest and Extra Trees, the regression gain floor is `64 * f64::EPSILON * root_variance` for each weighted draw. Classification retains the dimensionless `MIN_SPLIT_GAIN_EPS`. Both thresholds are combined with the configured `min_impurity_decrease` by taking the maximum.
- **Supervised models:** `fit_block[_f64|_targets][_with_pool]`, `fit_row_major_{f32,f64}`, `fit_quantized[_f64|_targets][_with_pool]`; accessors `ensemble`, `into_ensemble`, `bin_mappers() -> Option<&BinMappers>` (`None` under `SplitStrategy::Exact`), `node_impurities() -> &[f64]`, `tree_node_impurities(tree_idx) -> Result<&[f64]>`, `leaf_membership() -> Option<&ForestLeafMembership>`, `kernel_weights_{row_f32_into,row_f64_into,block,block_with_pool,block_seq}`; zero-OOB rows return `NaN` (`oob_score() == Some(f64::NAN)` when no row is OOB); regression & classification predictions including pool-free allocation-free `*_seq_into` across all 7 input layouts (`RowBlockView`, `RowMajorView` `f32`/`f64`, `ColMajorView` `f32`/`f64`, `CsrView` `f32`/`f64`).
- **Isolation Forest:** `fit_block[_with_pool]`, `fit_row_major_{f32,f64}`; accessors `ensemble`, `into_ensemble`, `subsample_size`, `normalization_c`, `threshold`; inference `mean_path_length_row_{f32,f64}`, `anomaly_score_*` (including pool-free `*_seq_into` across all 7 layouts), `predict_is_anomaly_*`.
- **Leaf membership, sparse kernel weights & reusable workspaces (`membership`):** `ForestLeafMembership` (compact two-level CSR mapping `(tree, leaf) -> (train_indices, normalized_weights)`), `SparseKernelWeights` (`empty`, `with_capacity`, `clear`, `n_query_rows`, `n_train_rows`, `nnz`, `row(q)`, `as_csr_view`, `into_parts`, `weighted_quantiles_into[_with_workspace]` with `WeightedQuantileWorkspace`, satisfying $\sum_i \alpha_i(x) = 1.0$ with `0`-ULP `1T == NT == seq` parity), and reusable `KernelWeightsWorkspace` (`allocate_kernel_weights_workspace`, `kernel_weights_block{_seq}_with_workspace_into`) for zero-allocation repeated kernel-weight queries.
- **Structured sampling & provenance (`sampling`):** `SamplingStrategy` (`Uniform`, `Clustered`, `Stratified`) with optional paired half-sample `paired_group_size`, exposing `TreeGroupProvenance` alongside `ForestLeafMembership`.
- **Exact & quantized histogram custom split rules (`exact`, `histogram_custom`):** `ExactForestWorkspace`, `ExactSplitRule<Ctx>`, `NodeRelabeler<Ctx>` (`IdentityRelabeler`, `IS_NODE_INVARIANT`), `HistogramSplitRule<Ctx>`, `HistogramCustomForestBuilder`, `HistogramCustomForestWorkspace`, `FittedHistogramCustomForest`, `ExactCustomForestBuilder`, `ExactCustomForestWorkspace`, `FittedExactCustomForest`; multiclass histogram training delegates hot scatter & Gini/Entropy split scanning to L0 `arborsum_core::kernels::forest_hist` while keeping `arborsum-forest` `#![forbid(unsafe_code)]`.
- **Public helper math (`isolation`, `impurity`):**
  - `average_path_length(n: u32) -> f64` (exact 65-entry compile-time `HARMONIC_LUT` + 5-term Euler-Maclaurin for $n - 1 > 64$).
  - `anomaly_score_from_mean_path(mean_path_length: f64, normalization_c: f64) -> f64`.
  - `mse_split_gain`, `binary_gini_split_gain`, `binary_weighted_entropy`, `binary_entropy_split_gain`, `binary_weighted_entropy_ln`, `binary_entropy_ln_split_gain`, `multiclass_gini_split_gain`, `multiclass_weighted_entropy`, `multiclass_entropy_split_gain`, `multiclass_weighted_entropy_ln`, `multiclass_entropy_ln_split_gain`, `bitset_contains`, `encode_raw_categorical_bitset` (`MAX_FOREST_CLASSES = 4096`, `MIN_SPLIT_GAIN_EPS = 1e-15`).

---

## 3. Zero-Allocation Workspaces & Determinism (`builder`, `exact`, `isolation`)

- `ForestBuilderWorkspace` (`try_new_regression[_f64]`, `try_new_classification[_f64]`, `build_trees_zero_alloc`), `ExactForestWorkspace`, `ExactCustomForestWorkspace`, `HistogramCustomForestWorkspace`, `KernelWeightsWorkspace`, `WeightedQuantileWorkspace`, and `CompiledForestTreeBuf` guarantee **0 heap allocations** inside hot loops and validate all workspace arguments upfront without clamping or panics.
- `IsolationBuilderWorkspace` (`try_new`, `build_trees_zero_alloc`) guarantees **0 heap allocations** inside continuous Isolation Tree construction.
- **Bit-exact `0`-ULP `1T == NT` determinism:** Independent per-tree `fork_stream(t)` PRNGs and row-parallel ascending-tree OOB and kernel-weight reduction produce identical `TreeEnsemble`s, predictions, `SparseKernelWeights`, `node_impurities`, OOB metrics, and MDI importances regardless of thread count.

See [Forest & TreeSHAP Algorithm Reference](../algorithms/forest-and-treeshap.md) for mathematical derivations.
