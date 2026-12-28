# ArborSum User Guide

This guide walks through common production workflows in **ArborSum** (`v0.3.0`): selecting crates, feeding dense/sparse/streaming tabular data, training GBDT and forest ensembles, running zero-allocation CPU inference, computing exact TreeSHAP explanations, and exchanging models with LightGBM and XGBoost.

---

## 1. Adding ArborSum to Your Project

Add the L2 facade crate `arborsum` for access to every algorithm and codec under one dependency:

```toml
[dependencies]
arborsum = "0.3.0"
```

Or depend selectively on individual L0/L1 crates to keep compile times minimal:

| Need | Dependency | Notes |
| --- | --- | --- |
| Inference & `.arbor`/JSON/LightGBM/XGBoost codecs only | `arborsum-core = "0.3.0"` | Pure Rust with LinearSpan `0.1.6` |
| Histogram GBDT training & inference | `arborsum-gbdt = "0.3.0"` | `#![forbid(unsafe_code)]`, depends only on `arborsum-core` |
| CART, Random Forest, ExtraTrees, Isolation Forest | `arborsum-forest = "0.3.0"` | `#![forbid(unsafe_code)]`, depends only on `arborsum-core` |
| Exact TreeSHAP over any `TreeEnsemble` | `arborsum-shap = "0.3.0"` | `#![forbid(unsafe_code)]`, depends only on `arborsum-core` |
| Full suite under one facade | `arborsum = "0.3.0"` | Re-exports `core`, `io`, `gbdt`, `forest`, `shap` |

Every publishable crate targets **Rust 2024** and **MSRV 1.89**. Cargo resolves `linearspan-core` and `linearspan-blas` through `arborsum-core`. You need no native BLAS installation or C/C++ toolchain.

---

## 2. Feeding Data: Zero-Copy Matrix Views & Streaming Quantization

ArborSum never forces your caller to copy data into a proprietary DataFrame. All trainers, predictors, and SHAP explainers accept borrowed zero-copy views via [`RowBlockView`](../developer/specifications/arborsum-core.md):

- `RowMajorView::try_new(&slice, n_rows, n_cols)` (`f32` or `f64`)
- `ColMajorView::try_new(&slice, n_rows, n_cols)` (`f32` or `f64`, with `O(1)` zero-copy `slice_rows`)
- `ColMajorView::try_new_strided(&slice, n_rows, n_cols, col_stride)` borrows columns separated by `col_stride` elements. Padding between columns is ignored. The last column can end at the last logical element.
- `CsrView::try_new(n_rows, n_cols, indptr, indices, values)` (`f32` or `f64`, supporting non-zero `indptr[0]` for `O(1)` row slicing)

### Missing Values & Non-Finite Policy
- **`NaN`** is treated as an explicit missing value everywhere (never silently coerced to `0.0`).
- **`±inf`** in feature matrices, targets, weights, or inference inputs is rejected upfront with `ArborError::InvalidFloat` at the earliest deterministic index.
- **`-0.0`** is canonicalized to `+0.0` during binning and routing; all IEEE-754 subnormals are preserved without underflow collapse.

### Streaming Two-Pass Quantization (Datasets Larger Than Dense `f64` RAM)
When training on very large matrices or chunked streams, quantize in two streaming passes without materializing the full raw matrix in memory:

```rust
use arborsum::core::{
    BinningConfig, DeterminismConfig, FeatureKind, Result, RowMajorView,
    StreamingRowBlockBuilder, ThreadPool,
};

fn stream_quantize(chunks: &[&[f32]], chunk_rows: usize, n_cols: usize) -> Result<()> {
    let pool = ThreadPool::new(4)?;
    let kinds = vec![FeatureKind::Numerical; n_cols];
    let mut builder = StreamingRowBlockBuilder::try_new(
        kinds,
        BinningConfig::default(),
        DeterminismConfig { seed: 42, deterministic: true, ..DeterminismConfig::default() },
    )?;

    // Pass 1: reservoir-sampled quantile estimation + exact global zero/missing counts.
    for chunk in chunks {
        let view = RowMajorView::try_new(chunk, chunk_rows, n_cols)?;
        builder.push_pass1(view.into(), &pool)?;
    }
    let mut quantizer = builder.finish_pass1(&pool)?;

    // Pass 2: direct quantization into 64-byte aligned DenseU4/DenseU8/DenseU16/Sparse columns.
    for chunk in chunks {
        let view = RowMajorView::try_new(chunk, chunk_rows, n_cols)?;
        quantizer.push_pass2(view.into(), &pool)?;
    }
    let (dataset, mappers) = quantizer.finish()?;
    assert_eq!(dataset.n_features(), mappers.len());
    Ok(())
}
```

You can then pass `(&dataset, &mappers)` directly to `GbdtBooster::fit_quantized*` or `RandomForestRegressor::fit_quantized` — quantizing once and reusing across hyperparameter sweeps or multiple objectives.

---

## 3. Training Histogram GBDT Models (`arborsum::gbdt`)

### 3.1 Built-In Objectives & Tree Growth Policies
`BoostingConfig` validates all hyperparameters without silent clamping:

- **Growth policies:** `TreeGrowthPolicy::LeafWise { num_leaves, max_depth }` (default: `31` leaves) or `TreeGrowthPolicy::DepthWise { max_depth, max_leaves }`.
- **Boosting modes (`BoostingType`):** `BoostingType::Gbdt` (default), `BoostingType::Rf` (Random Forest boosting mode with running-average validation & tree rescaling), and `BoostingType::Dart(DartConfig)` (deterministic dropout with LightGBM or XGBoost rescaling).
- **Target & gradient precision:** Both `f32` and `f64` targets/weights are accepted directly (`fit_row_major_f64*`, `fit_block_f64*`, `EvalSet::from_row_major_f64`). Opt into full `f64` sample gradients/hessians via `.with_grad_hess_precision(GradHessPrecision::F64)` for high-offset targets or extreme weights without double-allocating `f32` buffers.
- **Pre-flight memory estimation:** Call `estimate_training_memory`, `estimate_training_bytes`, or `estimate_quantized_training_memory` (or `GbdtBooster::estimate_training_bytes`) before allocating training buffers.
- **12 built-in objectives (`ObjectiveSpec`):**
  - Regression: `L2`, `L1` (regularized weighted median leaf renewal), `Mape` (`max(1.0, |y|)` guard + weighted median renewal), `Huber { delta }`, `Quantile { alpha }`, `Poisson { max_delta_step }`, `Tweedie { variance_power }`.
  - Classification: `BinaryLogLoss` (targets in `{0.0, 1.0}`), `MulticlassSoftmax { num_classes }` (`num_classes >= 3`, targets in `0..K`), `MulticlassOva { num_classes }` (`num_classes >= 3`, `0`-ULP parity with `K` binary models).
  - Ranking: `LambdaRank { ndcg_truncation }` and `XeNdcg { ndcg_truncation }` (require query `groups` via `FitOptions::with_groups`).

Set `max_depth` to zero for a root-only tree at each boosting round. This works with both growth policies. To reuse a pool across fits, pass it to `fit_block_with_pool` or `fit_quantized_with_pool`. An explicit thread count takes priority. In automatic mode, a positive `RAYON_NUM_THREADS` caps the topology-based budget. Zero or an unset variable leaves the default unchanged. Automatic pools run inline inside an ArborSum dispatch. When calling from a third-party worker pool, use `.with_threads(1)` to prevent nested parallelism.

### 3.2 Categorical Features, Constraints, GOSS, and Incremental Early Stopping

```rust
use arborsum::core::{
    BoostingConfig, FeatureKind, GossConfig, ObjectiveSpec, ParallelismConfig, Result,
    RowBlockView, RowMajorView,
};
use arborsum::gbdt::{BinaryAuc, EvalSet, FitOptions, GbdtBooster};

fn train_constrained_gbdt(
    train_x: RowMajorView<'_, f32>,
    train_y: &[f32],
    valid_x: RowMajorView<'_, f32>,
    valid_y: &[f32],
) -> Result<()> {
    let mut cfg = BoostingConfig::default();
    cfg.objective = ObjectiveSpec::BinaryLogLoss;
    cfg.n_estimators = 200;
    cfg.learning_rate = 0.05;
    cfg.goss = Some(GossConfig { top_rate: 0.2, other_rate: 0.1 });
    // Enforce monotone increasing response on feature 0, decreasing on feature 1.
    cfg.monotone_constraints = Some(vec![1, -1, 0, 0]);
    // Restrict root-to-leaf feature interactions to {0, 1} or {2, 3}.
    cfg.interaction_constraints = Some(vec![vec![0, 1], vec![2, 3]]);
    cfg.early_stopping_rounds = Some(20);
    cfg.determinism.deterministic = true; // 0-ULP 1T == NT bit-exactness
    cfg.parallelism = ParallelismConfig { num_threads: Some(4), ..ParallelismConfig::default() };

    let feature_kinds = [
        FeatureKind::Numerical,
        FeatureKind::Numerical,
        FeatureKind::Categorical { cardinality: 16 },
        FeatureKind::Numerical,
    ];

    let auc = BinaryAuc;
    let eval_set = EvalSet::from_row_major_f32(valid_x, valid_y).with_metric(&auc);
    let opts = FitOptions::new()
        .with_feature_kinds(&feature_kinds)
        .with_eval_set(eval_set);

    let booster = GbdtBooster::new(cfg)?;
    let model = booster.fit_block_with_options(RowBlockView::from(train_x), train_y, opts)?;

    println!(
        "Retained {} trees (best_iter={:?}, best_auc={:?})",
        model.num_trees(),
        model.best_iteration(),
        model.best_score()
    );
    Ok(())
}
```

With early stopping enabled, the initial validation score competes with all complete boosting rounds, and `FitOptions::with_early_stopping_rtol` sets an optional relative improvement tolerance (`>= 0.0`, default `0.0`). Training retains the best prefix even when the last round falls inside the patience window. If the initial score wins, `num_trees()` is zero, `best_iteration()` returns `None`, and `best_score()` returns the baseline score. Metric histories contain all executed rounds. Without early stopping, validation alone retains every tree. Use `GbdtModel::into_ensemble(self)` to extract the underlying `TreeEnsemble` without cloning.

For L1, Mape, and Quantile, `reg_lambda` regularizes split selection. Leaf renewal applies `reg_alpha`, smoothing, and monotone bounds in residual units. Scale an explicit `max_delta_step` with the response if you change units.

### 3.3 Custom Objectives and Metrics
Implement `arborsum::gbdt::Objective` (passing via `FitOptions::with_custom_objective`; implement `compute_gradients_f64` to support `GradHessPrecision::F64`) or `arborsum::gbdt::Metric` (passing via `EvalSet::with_metric`) to plug domain-specific losses or evaluation metrics directly into the zero-allocation boosting loop. Both traits receive `FloatSlice<'_>` targets (and optional `WeightSlice<'_>` weights) so the same implementation handles both `f32` and `f64` datasets.

---

## 4. CART, Random Forest, ExtraTrees, and Isolation Forest (`arborsum::forest`)

Every model family in `arborsum-forest` compiles to a native `TreeEnsemble`, so inference, serialization, and TreeSHAP work identically to GBDT models.

### 4.1 Random Forest & ExtraTrees with OOB Scoring and MDI Importances

```rust
use arborsum::core::{Result, RowMajorView};
use arborsum::forest::{
    ClassificationCriterion, ExtraTreesClassifier, ExtraTreesConfig, MaxFeatures,
    RandomForestConfig, RandomForestRegressor, SubsampleSpec,
};

fn train_forests(
    x: RowMajorView<'_, f32>,
    y_reg: &[f32],
    y_cls: &[f32],
) -> Result<()> {
    // 1. Random Forest Regressor with exact 0-ULP OOB R^2 and normalized MDI importances.
    let rf_cfg = RandomForestConfig::default()
        .with_n_trees(100)
        .with_max_depth(12)
        .with_max_features(MaxFeatures::Fraction(0.5))
        .with_oob_score(true)
        .with_threads(4)
        .with_seed(42);
    let rf = RandomForestRegressor::new(rf_cfg)?.fit_row_major_f32(x, y_reg)?;
    let _oob_r2 = rf.oob_score();
    let _mdi = rf.feature_importances();

    // 2. ExtraTrees Classifier (Gini or Entropy, binary or multiclass K <= 4096).
    let et_cfg = ExtraTreesConfig::default()
        .with_n_trees(100)
        .with_n_random_splits(1)
        .with_bootstrap(false)
        .with_max_samples(SubsampleSpec::Fraction(0.8))
        .with_oob_score(true)
        .with_seed(42);
    let et = ExtraTreesClassifier::new(et_cfg, ClassificationCriterion::Entropy)?
        .fit_row_major_f32(x, y_cls)?;
    let _probs = et.predict_proba_row_major_f32(x)?;
    let _classes = et.predict_class_row_major_f32(x)?;
    Ok(())
}
```

### 4.2 Honest Forests, Kernel Weights, Exact Splitters & Custom Split Rules
- **Honest subsampling & sparse kernel weights:** Configure `.with_honesty(HonestConfig::new(0.5))` and `.with_leaf_membership(true)` on `RandomForestConfig` or `ExtraTreesConfig` to split each tree's sample into disjoint structure ($I_1$) and estimation ($I_2$) halves, prune empty estimation leaves, and query exact normalized training-row weights via `kernel_weights_block` / `kernel_weights_block_seq` / `kernel_weights_row_f64_into` (`SparseKernelWeights`).
- **Exact numerical splitting (`SplitStrategy::Exact`):** Switch from histogram binning to exact numerical cut scanning (native 4-byte `f32` column storage, packed 8-byte `(f32, u32)` radix sort keys, selective presorting + L1d per-node sorting, and overflow-safe midpoints) via `.with_split_strategy(SplitStrategy::Exact)` or reusable `ExactForestWorkspace`. Fitted models return `bin_mappers() == None` under `Exact` and expose exact `node_impurities()` / `tree_node_impurities(t)` across both strategies.
- **Custom exact split rules:** Implement `ExactSplitRule` and fit through `ExactCustomForestBuilder` with explicit `TreeSampleSplit::{InBag, Honest}` partitions to run zero-allocation, statically dispatched split criteria while reusing ArborSum's exact sorting, parallel tree building, leaf membership, kernel weights, and `TreeEnsemble` inference/SHAP stack.
- **Classification criteria:** `ClassificationCriterion` supports `Gini`, base-2 `Entropy`, and natural-log `EntropyLn`, plus single-class binary folds and opt-in `soft_binary_targets`.

### 4.3 Continuous Raw-Float Isolation Forest
`IsolationForest` operates directly on raw `f64` subsamples (avoiding 255-bin quantization clipping on extreme outliers) and uses an exact 65-entry compile-time harmonic LUT + Euler-Maclaurin $c(n)$ normalizer:

```rust
use arborsum::core::{Result, RowMajorView};
use arborsum::forest::{IsolationForest, IsolationForestConfig, SubsampleSpec};

fn detect_anomalies(x: RowMajorView<'_, f32>) -> Result<Vec<bool>> {
    let cfg = IsolationForestConfig::default()
        .with_n_trees(100)
        .with_max_samples(SubsampleSpec::Count(256))
        .with_contamination(0.05)
        .with_threads(4)
        .with_seed(7);
    let model = IsolationForest::new(cfg)?.fit_row_major_f32(x)?;
    let _scores = model.anomaly_score_row_major_f32(x)?;
    model.predict_is_anomaly_row_major_f32(x)
}
```

---

## 5. Exact TreeSHAP Interpretability (`arborsum::shap`)

`TreeShapExplainer` and `InterventionalTreeShapExplainer` operate directly on `&TreeEnsemble` — meaning the exact same explainer code works for `GbdtModel::ensemble()`, `FittedRandomForestRegressor::ensemble()`, `FittedExtraTreesClassifier::ensemble()`, `FittedIsolationForest::ensemble()`, and models loaded from `.arbor`, JSON, LightGBM `.txt`, or XGBoost `.json`.

### 5.1 Selecting the Right SHAP Algorithm

| Use Case | Recommended API | Complexity | Notes |
| --- | --- | --- | --- |
| Any ArborSum model or LightGBM `.txt` import (has `TreeNodeStat`) | `TreeShapExplainer::from_ensemble` (`TreeShapAlgorithm::Auto` -> `PathDependent` for `max_depth <= 1`, `Linear` for `max_depth >= 2`) | $O(T L \lceil D / 2 \rceil)$ | Positive-weight Gauss-Legendre quadrature ($\kappa = 1.0$) with precomputed division-free edge tables & dynamic row tiling |
| Explicit Lundberg Alg. 2 reference | `TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::PathDependent)` | $O(T L D^2)$ | Division-by-`zero_fraction`-free unscaled polynomials |
| Pairwise SHAP interactions $\Phi_{i,j}(x)$ | `TreeShapExplainer::explain_interactions_block_with_workspace_into` (or `_seq_with_workspace_into` / `explain_interactions_row_f32_into`) | $O(T U_f L \lceil D / 2 \rceil)$ | Zero-alloc via `allocate_interaction_workspace`; output layout `n_rows * K * (p * p + 1)` |
| Interventional background attribution or XGBoost `.json` (`stats == None`) | `InterventionalTreeShapExplainer::new` | $O(M \cdot T \cdot L)$ | Exact Lundberg Alg. 3 over reference background $Z$ |
| Fast $O(T L D)$ Path-Dependent Linear TreeSHAP on `stats == None` imports | `TreeShapExplainer::from_background_cover` | $O(T L \lceil D / 2 \rceil)$ | Calibrates exact empirical node covers from background $Z$ |

### 5.2 Zero-Allocation Batch SHAP Evaluation

```rust
use arborsum::core::{Result, RowBlockView, ThreadPool, TreeEnsemble};
use arborsum::shap::{ShapOutputLayout, TreeShapExplainer};

fn explain_zero_alloc(ensemble: &TreeEnsemble, batch: RowBlockView<'_>) -> Result<Vec<f64>> {
    let pool = ThreadPool::new(4)?;
    let explainer = TreeShapExplainer::from_ensemble(ensemble)?;
    let mut ws = explainer.allocate_workspace(pool.num_threads())?;

    let layout = ShapOutputLayout {
        n_rows: batch.n_rows(),
        n_features: ensemble.n_features(),
    };
    let mut out = vec![0.0_f64; layout.checked_multi_output_buffer_len(ensemble.num_outputs())?];

    // Zero heap allocations inside this hot call:
    explainer.explain_block_with_workspace_into(batch, &mut out, &mut ws, &pool)?;
    Ok(out)
}
```

For sample `r` and output `k`, `out[base .. base + p]` holds $\phi_{0..p, k}(x_r)$ and `out[base + p]` holds the expected value $\phi_{0, k}$ (bias), where `base = (r * K + k) * (p + 1)`. Their sum recovers the exact raw ensemble margin $f_{\text{raw}, k}(x_r)$ to `< 1e-12` (Efficiency axiom).

---

## 6. Zero-Allocation CPU Inference & Shared `ThreadPool` Reuse

For low-latency serving or high-throughput batch scoring, create a `ThreadPool` once and pass it to `*_into` methods with caller-owned output buffers:

```rust
use arborsum::core::{Result, RowBlockView, ThreadPool, TreeEnsemble};

fn predict_zero_alloc(
    ensemble: &TreeEnsemble,
    batch: RowBlockView<'_>,
    pool: &ThreadPool,
    out: &mut [f64],
) -> Result<()> {
    // Set `raw_margin = false` to apply PostTransform (Sigmoid / Exp / Softmax),
    // or `true` for raw additive margins.
    ensemble.predict_block_into(batch, false, out, pool)
}
```

- For caller-thread batch inference without a thread pool, every layout (`RowMajorView`, `ColMajorView`, `CsrView`, `RowBlockView`) supports allocation-free `*_seq_into` methods across `TreeEnsemble`, `GbdtModel`, and all 7 fitted `arborsum-forest` models (e.g., `model.predict_row_major_f64_seq_into(view, false, &mut out)?`). All `*_seq_into` paths match `ThreadPool::new(1)` to `0` ULP.
- For leaf-ID routing without a thread pool, `FlatTree::predict_leaf_block_seq_into` and `FlatTree::visit_leaf_block_seq` route any `RowBlockView` (including strided `ColMajorView`) to dense leaf IDs in `0..num_leaves()` with `O(1)` node lookup via `FlatTree::leaf_node_indices()`.
- Single-row inference (`predict_row_f32` / `predict_row_f64`), sequential batch inference, 1-thread batch inference, and N-thread batch inference are guaranteed **`0`-ULP bit-identical**.
- Pure-numerical `FlatTree` and `ObliviousTree` ensembles automatically build a read-only `CompiledPredictPlan` (`OnceLock`, `32 MiB` cap) during `TreeEnsemble` construction (zero cold-call inference allocations), automatically dispatching runtime AVX-512 `16x f32` dual-chain `2×8` YMM-gather / Top-3 L1d transpose / `B=1` 4-tree pipelined / Oblivious L1d-fused `Softmax` kernels, AVX2, or safe scalar fallbacks.
- For repeated forest kernel-weight queries with zero per-call allocation, allocate a `KernelWeightsWorkspace` via `model.allocate_kernel_weights_workspace(pool.num_threads())` and call `kernel_weights_block_with_workspace_into` / `kernel_weights_block_seq_with_workspace_into`, then evaluate order statistics zero-alloc via `SparseKernelWeights::weighted_quantiles_into_with_workspace`.
- For complex-scenario performance verification on your own machine, run `cargo run --release -p arborsum-bench -- bench-complex --scale standard` (guarded by the portable Host-Load Pre-Flight Gate; see [Benchmarks](../BENCHMARKS.md)).

---

## 7. Serialization & LightGBM / XGBoost Model Interoperability

All codecs are 100% pure Rust with zero external dependencies:

| Format | Methods | Round-Trip Guarantee |
| --- | --- | --- |
| Native `.arbor` v3 binary | `to_arbor_bytes` / `from_arbor_bytes` / `save_arbor` / `load_arbor` | `0`-ULP bit-exact (v1/v2 backward-compatible decode), IEEE CRC-32 verified, anti-OOM checked. `GbdtModel` `.arbor` files can also be loaded directly as `TreeEnsemble`. |
| Native RFC-8259 JSON v3 | `to_json_string` / `from_json_str` | `0`-ULP bit-exact shortest `f64` (v1/v2 backward-compatible decode), lossless 16-hex `u64` seeds & categorical bitsets. |
| LightGBM v4 `.txt` | `TreeEnsemble::from_lightgbm_text` / `to_lightgbm_text` (also `GbdtModel::to_lightgbm_text`) | Exact bidirectional parity (`<= 1e-12` vs live C++ LightGBM). |
| XGBoost v3.5.0 `.json` | `TreeEnsemble::from_xgboost_json` / `to_xgboost_json` (also `GbdtModel::to_xgboost_json`) | Exact bidirectional parity (`<= 1e-5` vs live C++ XGBoost `f32` predictor; `0.0` `f64` self-round-trip). |

```rust
use arborsum::core::{Result, TreeEnsemble};

fn exchange_models(lgb_txt: &str) -> Result<String> {
    // Load a LightGBM v4 text model directly into ArborSum's universal TreeEnsemble:
    let ensemble = TreeEnsemble::from_lightgbm_text(lgb_txt)?;
    // Persist as compact CRC-32 protected binary or export to XGBoost JSON:
    let _arbor_bytes = ensemble.to_arbor_bytes();
    ensemble.to_xgboost_json()
}
```

---

## 8. Error Handling (`ArborError`)

ArborSum rejects invalid parameters and degenerate inputs upfront rather than clamping silently or emitting `NaN`:

- `ArborError::InvalidConfig { field, reason }` — out-of-domain hyperparameter or cross-field conflict (e.g., `goss` combined with `subsample < 1.0`, `path_smooth > 0.0` with `min_child_samples < 2`, `oob_score = true` without bootstrap or subsampling).
- `ArborError::ShapeMismatch { context, expected, actual }` — length mismatch across features, targets, weights, groups, or output buffers.
- `ArborError::InvalidFloat { context, index, value }` — `±inf` in features/inference, or `NaN`/`±inf`/negative values in weights or targets.
- `ArborError::InvalidData { context, reason }` — empty datasets, out-of-range categorical values, corrupted CRC-32, malformed JSON/LightGBM/XGBoost payloads, or `stats == None` passed to `TreeShapExplainer::from_ensemble`.
- `ArborError::Io { context, message }` — filesystem read/write errors in `save_*` / `load_*` helpers.

---

## Next Steps

- Inspect cross-platform benchmark results & hardware provenance in [Benchmarks](../BENCHMARKS.md) and live C++ parity in [Verification & Benchmarks](../verification/README.md).
- Dive into crate contracts and mathematical algorithms in the [Developer Reference](../developer/README.md).
