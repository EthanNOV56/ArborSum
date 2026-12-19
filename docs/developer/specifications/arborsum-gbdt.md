# Specification: `arborsum-gbdt` (L1)

- **Crate:** `crates/arborsum-gbdt` (`version = "0.1.2"`, `edition = "2024"`, `rust-version = "1.88"`)
- **Dependencies:** `arborsum-core` only
- **Safety Policy:** `#![forbid(unsafe_code)]` (100% safe Rust)

---

## 1. Public Entry Points (`model`, `lib`)

### `GbdtBooster`
- `GbdtBooster::new(config: BoostingConfig) -> Result<Self>` — validates `config` strictly without clamping.
- Fitting over raw views: `fit_row_major_f32`, `fit_row_major_f32_with_options`, `fit_row_major_f64`, `fit_row_major_f64_with_options`, `fit_block`, `fit_block_with_options`, `fit_block_with_pool`.
- Fitting over pre-quantized datasets: `fit_quantized`, `fit_quantized_with_options`, `fit_quantized_with_pool`.

### `FitOptions<'a>` & `EvalSet<'a>`
- `FitOptions`: optional `sample_weight: Option<&'a [f32]>`, `init_score: Option<&'a [f64]>`, `feature_kinds: Option<&'a [FeatureKind]>`, `groups: Option<&'a [u32]>`, `eval_set: Option<EvalSet<'a>>`, `custom_objective: Option<&'a dyn Objective>`.
- `EvalFeatures<'a>`: `Block(RowBlockView<'a>)` | `Quantized(&'a QuantizedDataset)`.
- `EvalSet<'a>`: validation features, targets, optional weights, optional `init_score`, optional `groups`, and optional `&'a dyn Metric` (defaults to the canonical metric for `BoostingConfig::objective`).

### `GbdtModel`
- Accessors: `config`, `ensemble`, `mappers`, `n_features`, `num_outputs`, `num_trees`, `feature_importance_split`, `feature_importance_gain`, `training_metrics`, `eval_metrics`, `best_iteration`, `best_score`.
- Single-row inference: `predict_row_raw_{f32,f64}`, `predict_row_{f32,f64}`, `predict_row_raw_into_{f32,f64}`, `predict_row_into_{f32,f64}`.
- `predict_row_major_{f32,f64}_seq_into(view, raw_margin, out)` runs on the caller thread with zero allocations on success.
- Batch inference: allocating (`predict_{raw_,}{row_major_f32,row_major_f64,block}`) and zero-allocation buffer-filling (`predict_{raw_,}{row_major_f32,row_major_f64,block}_into`).

---

## 2. Objectives (`objective`)

- `TrainingTargets<'a>`: validated target slice with optional weights and ranking query groups.
- `LeafRenewalContext<'a>`: read-only leaf row slice, additive margins, targets, optional GOSS multipliers, regularization config, parent weight, and monotone `[min_bound, max_bound]` interval.
- `Objective` trait (`Send + Sync + Debug`): `name`, `default_metric_name`, `num_outputs`, `post_transform`, `effective_max_delta_step`, `validate_targets`, `init_scores`, `compute_gradients`, `compute_all_gradients`, `eval_loss`, `needs_leaf_renewal`, `renews_in_residual_units`, `renew_leaf_value`.
- 9 built-in implementations: `L2Objective`, `L1Objective`, `HuberObjective`, `QuantileObjective`, `PoissonObjective`, `TweedieObjective`, `BinaryLogLossObjective`, `MulticlassSoftmaxObjective`, `LambdaRankObjective` (plus `objective_from_spec`, `validate_supported_objective`).

---

## 3. Split Finding & Constraints (`split`)

- `CandidateSplit`: winning split descriptor with strict total-order comparator `is_better_than` (`gain DESC, feature ASC, threshold_bin ASC, default_left DESC`), rejecting non-finite gains and relative noise `<= min_split_gain.max(64 * EPS * |J_parent|)`.
- Regularization & leaf math: `soft_threshold_l1`, `compute_leaf_weight`, `compute_leaf_weight_with_bounds`, `leaf_gain_unconstrained`, `leaf_gain_given_weight`, `compute_node_score_at_weight`, `leaf_gain`, `leaf_gain_with_bounds`.
- Monotone constraints: `MonotoneBounds` (`UNCONSTRAINED`, `try_new`, `clamp`, `propagate`), `propagate_monotone_bounds`, `validate_monotone_constraints`.
- Numerical & categorical split evaluators: `evaluate_numerical_feature_split`, `evaluate_numerical_feature_split_with_bounds`, `CategoricalSplitParams`, `CatBinEntry`, `SplitWorkspace`, `evaluate_categorical_feature_split`, `fill_quantized_categorical_bitset`, `fill_quantized_categorical_bitset_with_missing`, `encode_raw_categorical_bitset` (`DEFAULT_MAX_CAT_THRESHOLD = 32`, `MAX_RAW_CAT_BITSET_ID = 4_194_239`).
- Feature interaction constraints: `InteractionTracker` (packed-`u64` whole-path single-group bitmask tracking, `O(1)` `is_feature_allowed`, zero-allocation `propagate_split`).

---

## 4. Zero-Allocation Tree Builder (`builder`)

- `CompiledTreeBuffer`: reusable compiled flat-tree buffer (`with_max_leaves`, `with_capacities`, `to_flat_tree`).
- `GbdtWorkspace`: pre-allocated boosting arena (`try_new`, `try_new_for_objective`, `ensure_lambdarank_scratch`, `has_row_major_bin`, `row_major_storage_bytes`, `last_bag_rows`).
- Key invariants:
  - Zero heap allocations inside tree-building iterations (verified by `crates/arborsum-gbdt/tests/zero_alloc_gbdt.rs`).
  - `sub_depth < 8` chained subtraction cap + `SubtractionStatus::NeedsRecompute` exact recomputation fallback.
  - `ParallelMode::Auto` switches to `RowMajorMultiValBin` when slot bytes `<= 262_144`, active groups `<= max(2 * T, 24)`, and leaf rows `>= 4,096`.
  - Under `deterministic = true`, `1T == NT == ForceColWise == ForceRowWise == Auto` to `0` ULP.

---

## 5. Metrics & Early Stopping (`metrics`)

- With early stopping, validation includes the initial scores and retains the shortest best prefix even at the iteration limit. A winning baseline has zero trees, zero feature importances, `best_iteration() == None` and a finite `best_score()`. Histories cover executed rounds only.
- `TrainingMetric { iteration, metric_name, loss }`, `EvalTargets<'a>`, `EarlyStopAction`, `EarlyStoppingTracker`.
- `Metric` trait (`Send + Sync + Debug`) with zero-allocation `evaluate_with_scratch` contract.
- 10 built-in deterministic metrics (`BuiltinMetric::default_for_objective`): `Rmse`, `Mae`, `HuberLoss`, `QuantileLoss`, `PoissonDeviance`, `TweedieDeviance`, `BinaryLogLoss`, `BinaryAuc`, `MulticlassLogLoss`, `NdcgAtK`.
- Standalone weighted helper functions: `mse`, `rmse`, `r2_score`, `binary_logloss_from_raw`, `binary_logloss`, `accuracy`, `accuracy_at_threshold`.

---

## 6. Model Serialization & Export (`io`)

- Constants: `GBDT_SECTION_VERSION = 1`, `GBDT_MODEL_JSON_FORMAT = "arborsum.gbdt_model.v1"`, `GBDT_MODEL_JSON_VERSION = 1`.
- Native `.arbor` v1 binary (Section 3 `"GBDT"` framing, `0`-ULP, CRC-32, anti-OOM): `GbdtModel::{to_arbor_bytes, from_arbor_bytes, save_arbor, load_arbor}`. Bytes written by `GbdtModel::to_arbor_bytes` can also be decoded directly by `TreeEnsemble::from_arbor_bytes` (which skips Section 3 cleanly).
- Native RFC-8259 JSON (`0`-ULP): `GbdtModel::{to_json_string, from_json_str, save_json, load_json}`.
- Cross-framework export: `GbdtModel::{to_lightgbm_text, to_xgboost_json}`.

See [Histogram SIMD & GBDT Objectives Algorithm Reference](../algorithms/histogram-simd-and-gbdt-objectives.md) for mathematical derivations.
