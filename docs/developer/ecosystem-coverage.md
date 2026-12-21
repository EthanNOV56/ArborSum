# Ecosystem Coverage & Competitive Capability Matrix

This document benchmarks **ArborSum** (`v0.2.1`) against the major C++/Python and Rust tree-model ecosystems across seven technical domains. Every ArborSum status cell is grounded directly in the current workspace codebase (`arborsum-core`, `arborsum-gbdt`, `arborsum-forest`, `arborsum-shap`, `arborsum`, and `arborsum-bench`).

**Status Legend:**
- **Implemented** — Present and verified in production crate code.
- **Partial** — Core building blocks exist, but specific variants or high-value extensions present in rival ecosystems are absent.
- **Planned** — Explicitly tracked in [`docs/ARCHITECTURE.md`](../ARCHITECTURE.md) §3.4 or [`roadmap.md`](roadmap.md), not yet implemented.
- **Gap** — Not currently implemented in ArborSum.
- **Out of Scope** — Explicitly outside the pure-Rust workspace boundary (see [`docs/ARCHITECTURE.md`](../ARCHITECTURE.md) §1).

---

## ArborSum's Existing Structural Advantages (`v0.2.1`)

Before examining remaining gaps, several architectural foundations already differentiate ArborSum from both Rust and C++ rivals:

1. **Numerical Rigor & Cancellation Protection:** Sample gradients default to `f32` with opt-in `GradHessPrecision::F64`, while all histogram accumulators (`HistBin`), split gains, leaf values, and score updates run in `f64` with a `2^20` magnitude cancellation guard (`NeedsRecompute`) on histogram subtraction. By contrast, Rust rivals (`perpetual`, `forust`) accumulate histograms in `f32`.
2. **Strict `0`-ULP Determinism:** Under `deterministic = true`, ArborSum guarantees bit-exact `1T == NT` parity within each `ParallelMode` (`ForceColWise`, `ForceRowWise`, `Auto`) and `Unbundled == Lossless EFB` identity, backed by differential tests against exact scalar oracles.
3. **Memory-Compact Polymorphic Storage & EFB:** 64-byte aligned `FeatureColumn` (`Trivial`, `DenseU4`, `DenseU8`, `DenseU16`, `SparseU8`, `SparseU16`), deterministic Exclusive Feature Bundling (EFB) with a `<= 0.80×` byte-profitability guard, and `RowMajorMultiValBin` auto-switched by a row-wise cost model.
4. **Zero-Heavy-Dependency Pure-Rust Core & Verified `unsafe` Isolation:** `arborsum-core` has zero C/C++ FFI, zero `serde`/Arrow/Polars dependencies, and isolates all `unsafe` code behind `#![deny(unsafe_code)]` with Miri strict-provenance (`+avx2`) and `0`-ULP scalar oracle verification; all L1/L2 crates enforce `#![forbid(unsafe_code)]`.
5. **Zero-Allocation Hot Loops & Pre-Flight Memory Accounting:** Training, inference, and SHAP loops reuse pre-allocated aligned arenas verified by `CountingAllocator` tests, paired with exact pre-flight memory estimators (`estimate_training_memory`).
6. **Universal `TreeEnsemble` IR Across Families & Ecosystems:** GBDT, CART, Random Forest, ExtraTrees, Honest Forests, Continuous Isolation Forest, and imported LightGBM v4 `.txt` / XGBoost v3.5.0 `.json` models all share one flat `TreeEnsemble` IR consumed uniformly by branchless CPU inference and exact `arborsum-shap`.

---

## Domain 1: Data, Binning & Memory

| Capability | ArborSum (`v0.2.1`) | XGBoost | LightGBM | CatBoost | sklearn (HGB/RF) | Ranger / GRF / YDF | Rust Rivals (Perpetual / Forust / smartcore / linfa) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Dense & Strided Views** | **Implemented** (`RowMajorView`, `ColMajorView` + `try_new_strided`, `f32`/`f64`) | `DMatrix` / `QuantileDMatrix` | `Dataset` | `Pool` | NumPy `f64`/`f32` | Dense C++ matrices | Perpetual: `Matrix` & `ColumnarMatrix`; Forust: `Matrix` |
| **Sparse Input Views** | **Partial** (`CsrView` `f32`/`f64`; no CSC/COO) | CSR, CSC, COO | CSR, CSC | CSR | CSR, CSC | Ranger: sparse/2-bit SNP; YDF: sparse | Forust/Perpetual: dense only |
| **Missing / `NaN` Semantics** | **Implemented** (dedicated `missing_bin`, learned `default_left`, `NaN` ≠ `0.0`, `±inf` rejected, `-0.0` canonicalized, `NODE_FLAG_ZERO_AS_MISSING` interop) | Learned `default_left`; sparse `0.0` often conflated with `missing` sentinel | Learned `default_left`; `NaN` ≠ `0.0` by default (`zero_as_missing=false`) | `ENanMode::{Min, Max, Forbidden}` | Learned `missing_go_to_left` | GRF: MIA; YDF: global/local imputation; Ranger: `na.action="order"` | Perpetual & Forust: learned direction **+ 3-way ternary missing branches** |
| **Quantile Binning** | **Implemented** (unweighted 2-pass streaming `StreamingQuantizer`, `max_bin: 2..=65535`, Algorithm R reservoir) | Global `hist` + **weighted GK/KLL quantile sketch** (`approx`) | Global quantile (`max_bin`, `max_bin_by_feature`) | GreedyLogSum / Median / Uniform / MinEntropy | Global quantile (`max_bins <= 255`, `u8`) | YDF: discretized numericals; Ranger/GRF: exact sort | Perpetual & Forust: global `u16` quantile bins |
| **Polymorphic Column Compression & EFB** | **Implemented** (`Trivial`, `DenseU4/U8/U16`, `SparseU8/U16`, EFB with `0.80×` guard, `RowMajorMultiValBin`) | Bit-packed ELLPACK / CSR (no EFB) | Dense/sparse + EFB | Quantized feature groups | Dense `u8` only | Ranger: `MEM_CHAR` 2-bit; YDF: vertical/horizontal | None (flat `u16` arrays) |
| **Categorical Encoding** | **Partial** (integer-coded `CategoricalBinMapper`, `max_cat_to_onehot` + Fisher $O(K\log K)$, `u64` bitsets; no string dict, ordered target stats, or greedy combinations) | Native bitsets + `max_cat_to_onehot` + pandas/Arrow `CatContainer` | Fisher $O(K\log K)$ + `cat_smooth`/`cat_l2` | **Gold standard:** one-hot + online **Ordered Target Statistics (CTR)** + greedy combinations + text/embeddings | Fisher $O(K\log K)$ (`<= 255` cats), `from_dtype` | YDF: CART/Random categoricals & categorical-sets | Perpetual: Fisher sorting; Forust: none |
| **Weights, Groups & `init_score`** | **Implemented** (`WeightSlice`, ranking `groups`, `init_score` in `FitOptions`/`EvalSet`) | Sample/group weights, `base_margin` | Sample/group weights, `init_score` | Sample/group weights, `baseline` | Sample weights | Ranger: case/class/split weights; GRF: sample/cluster weights | Perpetual & Forust: sample weights + `base_score` |
| **Out-of-Core / External Memory & Distributed** | **Gap** (2-pass streaming quantization, but `QuantizedDataset` is in-memory) | `ExtMemQuantileDMatrix`, Rabit/NCCL/Dask/Spark | Distributed MPI/Socket | Multi-node MPI/Spark | In-memory | In-memory (YDF supports distributed workers) | In-memory (Perpetual has cgroup `memory_limit`) |
| **DataFrame / Arrow Adapters** | **Gap** (zero-dep L0; optional L2 adapters not yet added) | pandas, Polars, Arrow, cuDF | pandas, Arrow (via Python) | pandas, Polars | pandas, Polars | YDF: pandas, Arrow, TFDS | Perpetual: `ColumnarMatrix` (Arrow-friendly) |

---

## Domain 2: GBDT Algorithms, Objectives & Metrics

| Capability | ArborSum (`v0.2.1`) | XGBoost | LightGBM | CatBoost | sklearn HGB | Perpetual / Forust |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Tree Growth Policies** | **Partial** (`LeafWise`, `DepthWise`; **Oblivious/Symmetric** planned) | `depthwise`, `lossguide` | Leaf-wise (depth-bounded) | **Symmetric (oblivious, default)**, `Depthwise`, `Lossguide`, `Region` | Leaf-wise | Leaf-wise / depth-wise (`forust`); self-generalizing leaf-wise (`perpetual`) |
| **Boosting Modes** | **Implemented** (`Gbdt`, `Rf`, `Dart` w/ LightGBM & XGBoost normalization) | `gbtree`, `gblinear`, `dart`, RF | `gbdt`, `rf`, `dart` | `Plain`, **Ordered Boosting** | Standard GBDT | Standard GBDT (`forust`); Self-generalizing (`perpetual`) |
| **Splitters & Leaf Models** | **Partial** (histogram + Fisher categorical; no `extra_trees` GBDT mode, no `linear_tree`) | `exact`, `approx`, `hist`, `gpu_hist` | Histogram + `extra_trees` + **`linear_tree`** (ridge leaves) | Oblivious/hist + `random_strength` noise | Histogram | Histogram (`forust`, `perpetual`) |
| **Row & Column Subsampling** | **Partial** (`colsample_bytree`, `colsample_bynode`, uniform `subsample`, `GossConfig`; no `colsample_bylevel`, `subsample_freq`, MVS, Bayesian) | Uniform, `gradient_based` (GPU), `colsample_by{tree,level,node}` | Uniform `bagging`, **GOSS**, `bagging_freq`, `feature_fraction[_bynode]` | **MVS**, Bayesian, Bernoulli, Poisson, `rsm` | None | `forust`: Random, GOSS; `perpetual`: 5-fold internal |
| **Regression Objectives** | **Partial** (`L2`, `L1`, `Mape`, `Huber`, `Poisson`, `Tweedie`, `Quantile`; missing `Gamma`, `Fair`, `Expectile`, `MSLE`, `MultiQuantile`, `NormalNLL`) | L2, L1, Pseudo-Huber, MSLE, Poisson, **Gamma**, Tweedie, **Multi-Quantile**, **Expectile**, **Normal NLL** | L2, L1, Huber, **Fair**, MAPE, Poisson, **Gamma**, Tweedie, Quantile | RMSE, MAE, Huber, MAPE/SMAPE, MSLE, Poisson, Tweedie, **MultiQuantile**, **Expectile**, **RMSEWithUncertainty** | L2, L1, Huber, Poisson, Gamma, Tweedie, Quantile | Perpetual: L2, L1, Huber, AdaptiveHuber, Fair, MAPE, MSLE, Poisson, Gamma, Tweedie, Quantile |
| **Classification & Ranking Objectives** | **Partial** (`BinaryLogLoss`, `MulticlassSoftmax`, `MulticlassOva`, `LambdaRank`, `XeNdcg`; missing `Focal`, continuous `CrossEntropy`, `YetiRank`/pairwise) | Logistic, `reg:logistic`, Hinge, Softmax, Multilabel, `rank:{ndcg,map,pairwise}` | Binary, CrossEntropy, Softmax, OVA, LambdaRank, XE-NDCG | Logloss, CrossEntropy, **Focal**, MultiClass, OVA, MultiLogloss, LambdaMart, **YetiRank**, QuerySoftMax | LogLoss (binary & multinomial) | Perpetual: LogLoss, CrossEntropy, Hinge, Brier, ListNet; Forust: LogLoss |
| **Survival Analysis Objectives** | **Gap** | **`survival:cox`**, **`survival:aft`** (interval-censored) | None | **`Cox`**, **`SurvivalAft`** | None | None |
| **Multi-Output Vector Leaves** | **Gap** (uses $K$ scalar trees per round for multiclass) | **`multi_output_tree`** (vector leaves + projection sketching) | None | **`MultiRMSE`**, **`MultiClass`** vector leaves | None | None (`MultiOutputBooster` wraps $K$ boosters) |
| **Constraints & Regularization** | **Partial** (L1/L2, `min_child_*`, `min_split_gain`, `max_delta_step`, `path_smooth`, `monotone_constraints`, `interaction_constraints`; no `monotone_constraints_method`, CEGB, `force_children_to_bound_parent`) | L1/L2, gamma, monotone, interaction, `feature_weights` | L1/L2, `path_smooth`, monotone (`basic`/`intermediate`/`advanced`), interaction, **CEGB** | L2, monotone, `feature_weights`, feature penalties, Armijo backtracking | L2, monotone, interaction (`pairwise`) | L1/L2, monotone, **`force_children_to_bound_parent`** |
| **Quantized Gradients (`int8`/`int16`)** | **Gap** (`f32`/`f64` gradients; fixed-point `i64` planned for GPU) | Fixed-point `i64` on GPU | **`use_quantized_grad`** (`int8`/`int16` w/ stochastic rounding) | GPU quantized | None | None |
| **Eval Metrics & Early Stopping** | **Partial** (13 built-in metrics + custom `Metric`; single `EvalSet` w/ `rtol`; missing `PrAuc`, `R2`, `F1`/`MCC`, `Brier`, multi-eval-set) | ~25 metrics (`aucpr`, `cox-nloglik`, `aft-nloglik`, etc.), multi-eval | ~25 metrics (`average_precision`, `r2`, `auc_mu`), multi-eval | ~50+ metrics (`PRAUC`, `F1`, `MCC`, `Brier`, `OverfittingDetector`) | Built-in scorer + `early_stopping="auto"` | Perpetual: 7 metrics + zero-val-set auto-stop |
| **Continuation / Refit / CV** | **Gap** (`init_score` exists; no `fit_continue`/`init_model`, `refit`, or built-in `cv()`) | `xgb_model`, `process_type=update`, `cv()` | `init_model`, **`refit()`** leaf decay, `cv()` | `init_model`, `update`, `cv()` (incl. TimeSeries) | `warm_start=True` | Perpetual: continuation + drift detection |

---

## Domain 3: Forests & Statistical Estimators

> **Architectural Boundary (`arborsum-forest`):** ArborSum does **not** implement domain-specific statistical forest estimators (Causal Forest, Instrumental/Multi-arm Causal Forest, Survival Forest, Local Linear Forest, or Objective-Bayes / IJ CI & variance estimators). Those belong in downstream statistical modeling crates (e.g., econometrics, causal, and survival layers). Instead, `arborsum-forest` provides general, zero-overhead **statistical forest engine primitives**—building on `HonestConfig`, `ForestLeafMembership`, `SparseKernelWeights`, and `ExactSplitRule`—alongside pure tree-engine primitives (SPORF, Extended IForest, Nembrini corrected MDI, OOB permutation importance).

| Capability | ArborSum (`v0.2.1`) | scikit-learn | Ranger | GRF | YDF | NGBoost / PGBM / River |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **CART, Random Forest & ExtraTrees** | **Implemented** (`Cart*`, `RandomForest*`, `ExtraTrees*` w/ both `Histogram` & `Exact` splitters, `max_depth <= 64`) | CART, RF, ExtraTrees (exact) | RF, ExtraTrees (`num_random_splits`) | Regression/Probability forests | CART, RF, ExtraTrees | N/A |
| **Isolation Forest & Extended IForest** | **Partial** (continuous raw-`f64` `IsolationForest` w/ exact $c(n)$ LUT + Euler-Maclaurin; **Extended IForest** hyperplane splits planned in `v0.5`) | Standard `IsolationForest` | None | None | `IsolationForest` | River: Half-Space Trees |
| **Statistical Forest Engine Primitives** | **Partial** (**Implemented:** `HonestConfig` $I_1$/$I_2$ w/ empty-leaf pruning, `ForestLeafMembership`, `SparseKernelWeights`, `ExactSplitRule`; **Planned (`v0.5`):** node-level `Relabeler` + generic `&Ctx`, `HistogramSplitRule` / `HistogramCustomForestBuilder`, clustered/stratified/paired half-sample `paired_group_size` subsampling & provenance, thin weighted-quantile helper over `SparseKernelWeights`) | None | Clustered/stratified sampling | **First-class** (`honesty_fraction`, `honesty_prune_leaves`, `RelabelingStrategy`, `ci_group_size`, adaptive kernel weights $\alpha_i(x)$) | Supported (`Honest` config) | N/A |
| **Causal / IV / Local-Linear Forests & Valid CIs** | **Out of Scope (Primitives Provided)** — Delegated to downstream statistical crates built on ArborSum's `HonestConfig`, `Relabeler` + `&Ctx`, `ExactSplitRule`/`HistogramSplitRule`, `paired_group_size` subsampling, and `SparseKernelWeights` primitives | None | None | **Gold standard:** Causal, IV, Multi-arm Causal, Causal Survival, Local Linear + paired half-sample/IJ CIs + clustered sampling | Uplift trees (KL, Euclidean, $\chi^2$) | N/A |
| **Survival & Specialized Statistical Forests** | **Out of Scope (Primitives Provided)** — Domain-specific Survival Forests are delegated to downstream crates via `Relabeler` + `&Ctx` + custom split rules; thin weighted-quantile prediction over `SparseKernelWeights` is **Planned (`v0.5`)** | None | **Log-rank**, **AUC/C-index** survival | **Quantile Forest** (multi-quantile relabeling), **Survival Forest** (`fast_logrank`) | Survival / uplift | N/A |
| **Oblique Splits (SPORF / MHLD)** | **Gap** | None | None | None | **SPORF**, **MHLD (LDA)**, Guided Oblique | N/A |
| **Forest Split Criteria** | **Partial** (`SquaredError`, `Gini`, `Entropy`, `EntropyLn`; missing MAE, Poisson, Beta, Hellinger, Maxstat) | MSE, MAE, Friedman-MSE, Poisson, Gini, Entropy, Log-loss | Variance, Gini, ExtraTrees, **Maxstat**, **Log-rank**, **AUC**, **Beta**, **Hellinger**, **Poisson** | Variance-maximizing on pluggable `RelabelingStrategy` | Gini, Entropy, Variance, Hessian, Uplift | NGBoost: natural gradient NLL/CRPS; PGBM: stochastic leaf variance |
| **OOB & Variable Importance** | **Partial** (exact `0`-ULP OOB predictions/scores, normalized MDI, subtraction-free Huygens `node_impurities`; missing Nembrini corrected MDI & OOB permutation MDA) | OOB score/preds, MDI (external permutation) | OOB, MDI, **Nembrini Corrected MDI**, **Permutation (`BREIMAN`/`LIAW`/`CASEWISE`)** | OOB + calibrated variance, depth-weighted split frequency | Periodic OOB, structural + OOB permutation | River: prequential |
| **Online / Streaming Trees** | **Gap** | None | None | None | None | River: Hoeffding Trees (ADWIN) & Mondrian Forests (AMF) |

---

## Domain 4: Explainability & SHAP

> **Deduplication Note:** ArborSum (`arborsum-shap`) **already implements** exact $O(T L \lceil D/2 \rceil)$ **Gauss-Legendre Linear TreeSHAP** (`TreeShapAlgorithm::Linear`, default via `Auto` for `max_depth >= 2`), exact $O(T L D^2)$ division-free **Path-Dependent TreeSHAP**, exact **Pairwise SHAP Interactions**, **Interventional TreeSHAP**, **empirical background cover calibration** (`from_background_cover`), and **multi-output** explanations across all native and imported `TreeEnsemble` models. The table below distinguishes these existing capabilities from the remaining upstream `shap` (2026 Quadrature-TreeSHAP) and ecosystem deltas.

| Capability | ArborSum (`v0.2.1`) | Upstream `shap` (incl. 2026 Quadrature-TreeSHAP) | LinearTreeSHAP / FastTreeSHAP | XGBoost / LightGBM / CatBoost Built-in |
| :--- | :--- | :--- | :--- | :--- |
| **Universal Multi-Family Ensemble Support** | **Implemented** (GBDT, CART, RF, ET, IForest, `.arbor`/JSON, LightGBM `.txt`, XGBoost `.json`, native categorical bitsets & missing flags) | Python model adapters for XGBoost, LightGBM, CatBoost, sklearn | Adapter-dependent (limited native unordered categoricals) | Own models only |
| **Exact Path-Dependent Values** | **Implemented** (`Linear` Gauss-Legendre $O(T L \lceil D/2 \rceil)$ default + `PathDependent` division-free $O(T L D^2)$) | **Quadrature-TreeSHAP** $O(T L D)$ (2026 default) + Lundberg $O(T L D^2)$ | LinearTreeSHAP $O(T L D)$ (Chebyshev interp; unstable at $D \gtrsim 20$); FastTreeSHAP v2 (high memory) | Lundberg $O(T L D^2)$ (XGBoost also has GPUTreeSHAP) |
| **Exact Pairwise Interactions** | **Implemented** (on `TreeShapExplainer`, symmetric $p \times p$, $\sum_j \Phi_{i,j} = \phi_i$; **Partial:** not yet single-pass Quadrature $O(T L D^2)$ or Interventional) | **Simultaneous single-pass Quadrature** $O(T L D^2)$ + Lundberg $O(T L D^2 P)$ + Interventional | Partial / follow-up extensions | XGBoost & CatBoost built-in |
| **Interventional TreeSHAP** | **Implemented** (`InterventionalTreeShapExplainer` exact Alg. 3 + `from_background_cover` for `stats == None` models) | Exact combinatorial Interventional TreeSHAP | Not primary focus | Limited (mostly path-dependent) |
| **Non-Linear Link Transforms (`probability`, `log_loss`)** | **Gap** (explains raw additive margins; interventional non-linear link transforms not yet implemented) | **Implemented** (`identity`, `logistic`, `logistic_nlogloss`, `squared_loss` under interventional semantics) | Margin only | Margin only (CatBoost adds `SAGE` global importance) |
| **Fast Approximate / Path Diagnostics (Saabas, PDP, SAGE)** | **Gap** | Saabas (`approximate=True`) | N/A | CatBoost: **SAGE** & `LossFunctionChange`; Perpetual: PDP & 7 contribution modes |
| **GPU TreeSHAP** | **Gap** (CPU-only exact engines) | Via XGBoost `GPUTreeSHAP` | CPU-only | XGBoost `GPUTreeSHAP` (19×–340× on large ensembles/interactions) |

---

## Domain 5: Fast Inference, Serialization & Model Interop

| Capability | ArborSum (`v0.2.1`) | Treelite / TL2cgen | RAPIDS cuML FIL | YDF Serving | `lleaves` / oneDAL / ONNX Runtime |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Single-Row & Batch CPU Inference** | **Implemented** (cache-tiled `64×32`, branchless `FlatArrayTree<6>` + hybrid Top-6 + sparse tail, 8-row deep ILP `ThinRowPtr`, `ColMajor` stack-tile transpose, pool-free `*_seq_into`, `0`-ULP `single == 1T == NT == seq`) | GTIL reference interpreter + TL2cgen C99 codegen | CPU DFS/BFS multi-threaded | Highway SIMD (`QuickScorerExtended`), 8-bit LUT | `lleaves`: LLVM JIT; oneDAL: hand-tuned AVX-512; ORT: C++ evaluator |
| **QuickScorer Bitvector Inference** | **Planned** (`docs/ARCHITECTURE.md` §3.4; $\le 64$-leaf bitmask batch SIMD) | No | No | **Flagship** (`QuickScorerExtended` + Highway AVX2/AVX-512/NEON) | No |
| **Deep-Tree Cache-Oblivious Layout (vEB)** | **Gap** (uses hybrid Top-6 + sparse tail; no fractal vEB layout for $D \ge 10$ RFs) | Flat SoA | `SPARSE` / `SPARSE8` | DFS / QuickScorer | Flat arrays |
| **GPU Inference** | **Gap** (planned via `arborsum-gpu-*`) | Via cuML FIL | **Flagship** (BFS Dense + Sparse, shared-mem top levels) | CPU-focused | ORT CUDA/TensorRT |
| **Leaf-Index & Staged Prefix Prediction** | **Partial** (`FlatTree` has `predict_leaf_*` / `visit_leaf_block_seq`; missing ensemble-wide `predict_leaf_matrix` and non-mutating `staged_predict` / `iteration_range`) | Leaf index + staged | Leaf index | Leaf index | Leaf index + `num_iteration` in XGB/LGB |
| **Native Serialization** | **Implemented** (zero-dep `.arbor` v1 binary w/ CRC-32 & anti-OOM + strict RFC-8259 JSON; no mmap zero-copy or optional `serde` yet) | Binary + JSON + zero-copy buffer frames | Imports Treelite | Protobuf + binary | ONNX protobuf; CatBoost `.cbm` FlatBuffers zero-copy; XGBoost **UBJ** |
| **Cross-Framework Codecs** | **Partial** (bidirectional **LightGBM v4 `.txt`** & **XGBoost v3.5.0 `.json`**; missing **XGBoost UBJ**, **ONNX `TreeEnsemble` v5**, **Treelite IR**, CatBoost `.cbm`/JSON) | Universal IR for XGB, LGB, CatBoost, sklearn | Imports Treelite | Imports/exports TF, ONNX | ONNX `ai.onnx.ml::TreeEnsemble` (opset 5); `lleaves` is LightGBM-only |

---

## Domain 6: Ergonomics, API & Zero-Tuning UX

| Capability | ArborSum (`v0.2.1`) | XGBoost / LightGBM | CatBoost | sklearn HGB | Perpetual / Forust |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Builder API & Presets** | **Implemented** (fluent `.with_*()`, 13 `BoostingConfig` objective presets, `From<ForestConfig>`, curated `arborsum::prelude::*`) | Low-level Booster + sklearn wrapper | Unified `CatBoost*` + `Pool` | Gold-standard zero-boilerplate estimator | Fluent setters w/ deferred `fit()` validation |
| **Error Semantics** | **Implemented** (structured `ArborError` + `CustomFitError<E>`, strict non-clamping validation) | Exceptions / error codes | Exceptions | `ValueError` | `PerpetualError` / `ForustError` |
| **Zero-Tuning / Self-Generalizing Mode** | **Gap** | Requires external HPO (Optuna/FLAML) | Strong defaults (`Auto`), still needs iteration tuning | `early_stopping="auto"` | **Perpetual's flagship:** single `budget` knob (5-fold in-bin generalization, no val set needed) |
| **Resource-Bounded Training (`timeout`, `memory_limit`)** | **Partial** (exact pre-flight `estimate_training_memory`; no runtime `timeout` or cgroup `memory_limit` guard) | Limited | `used_ram_limit` | None | Perpetual: `timeout`, `iteration_limit`, Linux cgroup v1/v2 `memory_limit` |
| **Model Inspection & Calibration** | **Partial** (`feature_importance_{split,gain}`, MDI, `node_impurities`, exact TreeSHAP; missing `cover`/`total_gain`, permutation importance, PDP/ICE, DOT/table export, conformal calibration) | `cover`/`total_gain`, `trees_to_dataframe`, Graphviz DOT | `LossFunctionChange`, `SAGE`, `VirtEnsembles` uncertainty | `permutation_importance`, `PartialDependenceDisplay`, `CalibratedClassifierCV` | Perpetual: `Cover`/`TotalGain`, PDP, Conformal/GRP/WeightVariance calibration |
| **Language Bindings (Python / R / C FFI)** | **Out of Scope** (pure-Rust workspace; bindings live in downstream crates) | C++, Python, R, JVM, Julia | C++, Python, R | Python / Cython | Rust + Python (`pyo3`) |

---

## Domain 7: Parallelism, SIMD, Determinism & GPU Backend

| Capability | ArborSum (`v0.2.1`) | XGBoost | LightGBM | CatBoost | Rust Rivals (Perpetual / Forust) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Thread Pool & Topology** | **Implemented** (custom spin-then-park `ThreadPool`, Linux sysfs + affinity `CpuTopology` excluding off-ring L3-less cores, `RAYON_NUM_THREADS` respected) | OpenMP | OpenMP | Custom C++ thread pool | Rayon |
| **Determinism Contract** | **Implemented** (`0`-ULP `1T == NT` within each `ParallelMode` + `Unbundled == Lossless EFB`) | Fixed-thread deterministic on CPU; fixed-point deterministic on GPU | `deterministic=true` (requires pinning col/row mode) | Fixed-thread deterministic on CPU; opt-in on GPU | Fixed-mode deterministic (`forust` tiled mode drifts) |
| **CPU SIMD Kernels** | **Partial** (`x86_64` **AVX2** partition, histogram, merge, subtraction, split scan w/ `0`-ULP scalar oracles & Miri `+avx2`; **`aarch64` NEON** planned; no AVX-512/WASM SIMD128) | AVX2 / AVX-512 (selective) | AVX2 / AVX-512 / NEON | AVX2 / AVX-512 / NEON | Auto-vectorization only (no explicit SIMD intrinsics) |
| **Memory Safety & Allocation Discipline** | **Implemented** (`#![forbid(unsafe_code)]` in L1/L2, `#![deny(unsafe_code)]` in 6 localized L0 files, Miri `+avx2`, `CountingAllocator` zero-alloc hot-loop proofs) | C++ (manual memory management) | C++ | C++ | Safe Rust (Rayon + per-node allocations) |
| **GPU Training & Inference** | **Gap** (no GPU backend or device trait yet; L0 prep & `CubeCL`/`cudarc` architecture specified in [`roadmap.md`](roadmap.md)) | **Mature CUDA** (bit-packed ELLPACK, smem privatization, `i64` fixed-point determinism, multi-GPU NCCL) | OpenCL (legacy) + native CUDA | **Mature CUDA** (oblivious trees, zero warp divergence) | CPU-only |

---

## Related Documents

- [**Phased Roadmap & Future GPU Architecture**](roadmap.md) — Prioritized release plan closing the gaps above while preserving `AGENTS.md` invariants.
- [**Benchmark & Numerical Parity Plan**](benchmark-plan.md) — Tiered real-world dataset matrix, inference/SHAP/forest benchmarks, stress regimes, and PMU methodology.
- [**System Architecture Overview**](architecture/overview.md) — Current acyclic crate topology and memory invariants.
- [**Cross-Ecosystem Parity Report**](../verification/cross-ecosystem-parity.md) — Measured parity results against C++ LightGBM and XGBoost.
