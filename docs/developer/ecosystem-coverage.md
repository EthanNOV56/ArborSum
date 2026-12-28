# Ecosystem Coverage & Competitive Capability Matrix

This document benchmarks **ArborSum** (`v0.3.0`) against major C++/Python and Rust general-purpose tree-model ecosystems across seven technical domains. Every ArborSum status cell is grounded directly in the current workspace codebase (`arborsum-core`, `arborsum-gbdt`, `arborsum-forest`, `arborsum-shap`, `arborsum`, and `arborsum-bench`).

**Status Legend:**
- **Implemented** — Present and verified in production crate code.
- **Partial** — Core building blocks exist, but specific variants or high-value extensions present in rival ecosystems are absent.
- **Planned** — Explicitly tracked in [`roadmap.md`](roadmap.md), not yet implemented.
- **Gap** — Not currently implemented in ArborSum.
- **Out of Scope** — Explicitly outside the pure-Rust general-purpose workspace boundary (see [`docs/ARCHITECTURE.md`](../ARCHITECTURE.md) §1).

---

## ArborSum's Existing Structural Advantages (`v0.3.0`)

1. **Numerical Rigor & Cancellation Protection:** Sample gradients default to `f32` with opt-in `GradHessPrecision::F64`, while all histogram accumulators (`HistBin`), split gains, leaf values, and score updates run in `f64` with a `2^20` magnitude cancellation guard (`NeedsRecompute`) on histogram subtraction across both scalar `FlatTree`, `VectorFlatState`, and `ObliviousTree` builders.
2. **Strict `0`-ULP Determinism:** Under `deterministic = true`, ArborSum guarantees bit-exact `1T == NT` parity within each `ParallelMode` (`ForceColWise`, `ForceRowWise`, `Auto`), across both `FlatTree` and `ObliviousTree` / `VectorLeaf` modes, and `Unbundled == Lossless EFB` identity, backed by differential tests against exact scalar oracles.
3. **Memory-Compact Polymorphic Storage & EFB:** 64-byte aligned `FeatureColumn` (`Trivial`, `DenseU4`, `DenseU8`, `DenseU16`, `SparseU8`, `SparseU16`), deterministic Exclusive Feature Bundling (EFB) with a `<= 0.80×` byte-profitability guard, zero-copy row-subset quantization (`QuantizedDataset::build_subset`), and `RowMajorMultiValBin` auto-switched by a row-wise cost model.
4. **Zero-Heavy-Dependency Pure-Rust Core & Verified `unsafe` Isolation:** `arborsum-core` depends only on pure-Rust `linearspan-core` and `linearspan-blas` (`0.1.6`), has zero C/C++ FFI and zero `serde`/Arrow/Polars dependencies, and isolates all `unsafe` code behind `#![deny(unsafe_code)]` across 13 audited L0 files with zero `_mm512_mask_storeu_{pd,epi32}` store-forwarding hazards, 3-mode Miri strict-provenance (`miri` / `miri-avx2` / `miri-avx512`, `0` UB), and 11/11 public-API independent scalar oracle verification; all L1/L2 crates enforce `#![forbid(unsafe_code)]`.
5. **Zero-Allocation Hot Loops & Pre-Flight Memory Accounting:** Training, inference, and SHAP loops reuse pre-allocated aligned arenas verified by `CountingAllocator` tests, paired with exact pre-flight memory estimators (`estimate_training_memory`).
6. **Universal `TreeEnsemble` IR Across Greedy & Oblivious Families:** Leaf-wise/depth-wise GBDT, symmetric `ObliviousTree` GBDT, multi-output `VectorLeaf` models, CART, Random Forest, Exact/Hist ExtraTrees, Honest & Custom Forests, Continuous Isolation Forest, and imported LightGBM `.txt` / XGBoost `.json` models all share one `TreeEnsemble` IR consumed uniformly by branchless CPU inference and exact `arborsum-shap`.

---

## Domain 1: Data, Binning & Memory

| Capability | ArborSum (`v0.3.0`) | XGBoost | LightGBM | CatBoost | sklearn (HGB/RF) | Ranger / YDF | Rust Rivals (Perpetual / Forust) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Dense & Strided Views** | **Implemented** (`RowMajorView`, `ColMajorView` + `try_new_strided`, `f32`/`f64`) | `DMatrix` / `QuantileDMatrix` | `Dataset` | `Pool` | NumPy `f64`/`f32` | Dense C++ matrices | Perpetual: `Matrix` & `ColumnarMatrix`; Forust: `Matrix` |
| **Sparse Input Views** | **Partial** (`CsrView` `f32`/`f64`; no CSC/COO) | CSR, CSC, COO | CSR, CSC | CSR | CSR, CSC | Ranger: sparse/2-bit; YDF: sparse | Forust/Perpetual: dense only |
| **Missing / `NaN` Semantics** | **Implemented** (dedicated `missing_bin`, learned `default_left`, `NaN` ≠ `0.0`, `±inf` rejected, `-0.0` canonicalized, `NODE_FLAG_ZERO_AS_MISSING` interop) | Learned `default_left`; sparse `0.0` often conflated with `missing` sentinel | Learned `default_left`; `NaN` ≠ `0.0` by default | `ENanMode::{Min, Max, Forbidden}` | Learned `missing_go_to_left` | YDF: global/local imputation; Ranger: `na.action="order"` | Perpetual & Forust: learned direction + 3-way missing branches |
| **Quantile & Subset Binning** | **Implemented** (2-pass streaming `StreamingQuantizer`, `QuantizedDataset::build_subset`, `max_bin: 2..=65535`, Algorithm R reservoir) | Global `hist` + weighted GK/KLL quantile sketch (`approx`) | Global quantile (`max_bin`, `max_bin_by_feature`) | GreedyLogSum / Median / Uniform / MinEntropy | Global quantile (`max_bins <= 255`, `u8`) | YDF: discretized numericals; Ranger: exact sort | Perpetual & Forust: global `u16` quantile bins |
| **Polymorphic Column Compression & EFB** | **Implemented** (`Trivial`, `DenseU4/U8/U16`, `SparseU8/U16`, EFB with `0.80×` guard, `RowMajorMultiValBin`) | Bit-packed ELLPACK / CSR (no EFB) | Dense/sparse + EFB | Quantized feature groups | Dense `u8` only | Ranger: `MEM_CHAR` 2-bit; YDF: vertical/horizontal | None (flat `u16` arrays) |
| **Categorical Encoding** | **Partial** (integer-coded `CategoricalBinMapper`, `max_cat_to_onehot` + Fisher $O(K\log K)$, `u64` bitsets; ordered CTR & greedy combinations planned in `v0.4`) | Native bitsets + `max_cat_to_onehot` + pandas/Arrow `CatContainer` | Fisher $O(K\log K)$ + `cat_smooth`/`cat_l2` | One-hot + online Ordered Target Statistics (CTR) + greedy combinations | Fisher $O(K\log K)$ (`<= 255` cats) | YDF: CART/Random categoricals & categorical-sets | Perpetual: Fisher sorting; Forust: none |
| **Weights, Groups & `init_score`** | **Implemented** (`WeightSlice`, ranking `groups`, `init_score`, `with_train_rows` in `FitOptions`/`EvalSet`) | Sample/group weights, `base_margin` | Sample/group weights, `init_score` | Sample/group weights, `baseline` | Sample weights | Ranger: case/class/split weights | Perpetual & Forust: sample weights + `base_score` |
| **Out-of-Core / External Memory & Distributed** | **Gap** (2-pass streaming quantization, in-memory `QuantizedDataset`; paged training planned in `v1.0`) | `ExtMemQuantileDMatrix`, Rabit/NCCL/Dask/Spark | Distributed MPI/Socket | Multi-node MPI/Spark | In-memory | In-memory (YDF supports distributed workers) | In-memory (Perpetual has cgroup `memory_limit`) |
| **DataFrame / Arrow Adapters** | **Planned (`v0.5`)** (zero-dep L0; optional feature-gated L2 adapters planned) | pandas, Polars, Arrow, cuDF | pandas, Arrow (via Python) | pandas, Polars | pandas, Polars | YDF: pandas, Arrow, TFDS | Perpetual: `ColumnarMatrix` |

---

## Domain 2: GBDT Algorithms, Objectives & Metrics

| Capability | ArborSum (`v0.3.0`) | XGBoost | LightGBM | CatBoost | sklearn HGB | Perpetual / Forust |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Tree Growth Policies** | **Implemented** (`LeafWise`, `DepthWise`, **`Oblivious { depth }`** up to `D <= 16`) | `depthwise`, `lossguide` | Leaf-wise (depth-bounded) | Symmetric (oblivious), `Depthwise`, `Lossguide`, `Region` | Leaf-wise | Leaf-wise / depth-wise (`forust`); leaf-wise (`perpetual`) |
| **Boosting Modes** | **Implemented** (`Gbdt`, `Rf`, `Dart` w/ LightGBM & XGBoost normalization) | `gbtree`, `gblinear`, `dart`, RF | `gbdt`, `rf`, `dart` | `Plain`, Ordered Boosting | Standard GBDT | Standard GBDT (`forust`); Self-generalizing (`perpetual`) |
| **Multi-Output Vector Leaves** | **Implemented** (`MultiOutputStrategy::{SeparateTrees, VectorLeaf}` on both `FlatTree` and `ObliviousTree`, fully parallelized at `14T`) | `multi_output_tree` (vector leaves + projection sketching) | None | `MultiRMSE`, `MultiClass`, `RMSEWithUncertainty` vector leaves | None | None (`MultiOutputBooster` wraps $K$ boosters) |
| **Splitters & Leaf Models** | **Partial** (histogram + Fisher categorical; GBDT `extra_trees` & `linear_tree` planned in `v0.4`) | `exact`, `approx`, `hist`, `gpu_hist` | Histogram + `extra_trees` + `linear_tree` | Oblivious/hist + `random_strength` | Histogram | Histogram (`forust`, `perpetual`) |
| **Row & Column Subsampling** | **Partial** (`colsample_bytree`, `colsample_bynode`, uniform `subsample`, `GossConfig`; `MVS`, `colsample_bylevel`, `subsample_freq` planned in `v0.4`) | Uniform, `gradient_based` (GPU), `colsample_by{tree,level,node}` | Uniform `bagging`, GOSS, `bagging_freq`, `feature_fraction[_bynode]` | MVS, Bayesian, Bernoulli, Poisson, `rsm` | None | `forust`: Random, GOSS; `perpetual`: 5-fold internal |
| **Regression & Multi-Output Objectives** | **Implemented (`v0.3` expanded)** (`L2`, `L1`, `Mape`, `Huber`, `Poisson`, **`Gamma`**, `Tweedie`, `Quantile`, **`MultiRmse`**, **`MultiQuantile`**, **`NormalNll`**; `Fair`/`Expectile` planned in `v0.4`) | L2, L1, Pseudo-Huber, MSLE, Poisson, Gamma, Tweedie, Multi-Quantile, Expectile, Normal NLL | L2, L1, Huber, Fair, MAPE, Poisson, Gamma, Tweedie, Quantile | RMSE, MAE, Huber, MAPE/SMAPE, MSLE, Poisson, Tweedie, MultiRMSE, MultiQuantile, Expectile, RMSEWithUncertainty | L2, L1, Huber, Poisson, Gamma, Tweedie, Quantile | Perpetual: L2, L1, Huber, Fair, MAPE, MSLE, Poisson, Gamma, Tweedie, Quantile |
| **Classification & Ranking Objectives** | **Partial** (`BinaryLogLoss`, `MulticlassSoftmax`, `MulticlassOva`, `LambdaRank`, `XeNdcg`; `Focal` & continuous `CrossEntropy` planned in `v0.4`) | Logistic, Hinge, Softmax, Multilabel, `rank:{ndcg,map,pairwise}` | Binary, CrossEntropy, Softmax, OVA, LambdaRank, XE-NDCG | Logloss, CrossEntropy, Focal, MultiClass, OVA, MultiLogloss, LambdaMart, YetiRank | LogLoss (binary & multinomial) | Perpetual: LogLoss, CrossEntropy, Hinge, Brier, ListNet; Forust: LogLoss |
| **Custom Objective & Metric Substrate** | **Implemented** (`Objective::validate_config`, `ObjectiveScratch`/`EvalScratch`, `LeafRenewalContext`, `row_indices`, `#19` fail-closed `EvalSet` guard, zero-alloc hot loops) | Custom Python/C++ callbacks | Custom Python/C++ callbacks | Custom Python/C++ callbacks | Limited | Limited |
| **Constraints & Regularization** | **Partial** (L1/L2, `min_child_*`, `min_split_gain`, `max_delta_step`, `path_smooth`, `monotone_constraints`, `interaction_constraints`; CEGB & parent bounding planned in `v0.4`) | L1/L2, gamma, monotone, interaction, `feature_weights` | L1/L2, `path_smooth`, monotone, interaction, CEGB | L2, monotone, `feature_weights`, feature penalties | L2, monotone, interaction | L1/L2, monotone, `force_children_to_bound_parent` |
| **Eval Metrics & Early Stopping** | **Partial** (17 built-in metrics + custom `Metric`; single `EvalSet` w/ `rtol`; `PrAuc`/`R2`/`F1`/`MCC`/`Brier` & multi-`EvalSet` planned in `v0.4`) | ~25 metrics, multi-eval | ~25 metrics, multi-eval | ~50+ metrics, OverfittingDetector | Built-in scorer + auto-stop | Perpetual: 7 metrics |
| **Continuation / Subset / Refit / CV** | **Partial** (`fit_continue`, `with_train_rows`, `init_score` **Implemented**; `refit` & built-in `cv()` planned in `v0.4`) | `xgb_model`, `process_type=update`, `cv()` | `init_model`, `refit()`, `cv()` | `init_model`, `update`, `cv()` | `warm_start=True` | Perpetual: continuation |

---

## Domain 3: Forests & Extensible Tree Engines

> **Architectural Boundary (`arborsum-forest`):** ArborSum implements general-purpose forest algorithms and zero-overhead **extensible custom forest engine substrates** only. Specialized domain estimators belong in downstream crates built atop ArborSum's public `HonestConfig`, `NodeRelabeler` + `&Ctx`, `ExactSplitRule`/`HistogramSplitRule`, `SamplingStrategy`, `ForestLeafMembership`, and `SparseKernelWeights` primitives.

| Capability | ArborSum (`v0.3.0`) | scikit-learn | Ranger | YDF | River |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **CART, Random Forest & ExtraTrees** | **Implemented** (`Cart*`, `RandomForest*`, `ExtraTrees*` all supporting both `Histogram` & **`Exact`** splitters, `max_depth <= 64`) | CART, RF, ExtraTrees (exact) | RF, ExtraTrees (`num_random_splits`) | CART, RF, ExtraTrees | N/A |
| **Isolation Forest & Extended IForest** | **Partial** (continuous raw-`f64` `IsolationForest` w/ exact $c(n)$ LUT + Euler-Maclaurin; Extended IForest planned in `v0.5`) | Standard `IsolationForest` | None | `IsolationForest` | Half-Space Trees |
| **Extensible Custom Forest Engine Substrates (`#21`)** | **Implemented** (`HonestConfig` $I_1$/$I_2$ w/ empty-leaf pruning, `ForestLeafMembership`, `SparseKernelWeights` + **`weighted_quantiles_into`**, `ExactSplitRule` / `ExactCustomForestBuilder`, **`NodeRelabeler`** + `&Ctx`, **`HistogramSplitRule` / `HistogramCustomForestBuilder`**, **`SamplingStrategy`** clustered/stratified/paired `paired_group_size` + **`TreeGroupProvenance`**) | None | Clustered/stratified sampling | `Honest` config | N/A |
| **Oblique Splits (SPORF / MHLD)** | **Planned (`v0.5`)** | None | None | SPORF, MHLD (LDA), Guided Oblique | N/A |
| **General Forest Split Criteria** | **Partial** (`SquaredError`, `Gini`, `Entropy`, `EntropyLn`; `MAE` & `Poisson` planned in `v0.5`; custom criteria via `ExactSplitRule` / `HistogramSplitRule`) | MSE, MAE, Friedman-MSE, Poisson, Gini, Entropy, Log-loss | Variance, Gini, ExtraTrees, Maxstat, Beta, Hellinger, Poisson | Gini, Entropy, Variance, Hessian | N/A |
| **OOB & Variable Importance** | **Partial** (exact `0`-ULP OOB predictions/scores, normalized MDI, subtraction-free Huygens `node_impurities`; Nembrini corrected MDI & OOB permutation MDA planned in `v0.4`) | OOB score/preds, MDI | OOB, MDI, Nembrini Corrected MDI, Permutation | Periodic OOB, structural + OOB permutation | Prequential |
| **Online / Streaming Trees** | **Out of Scope** (separate algorithmic paradigm from batch quantized/exact `FlatTree`) | None | None | None | Hoeffding Trees & Mondrian Forests |

---

## Domain 4: Explainability & SHAP

| Capability | ArborSum (`v0.3.0`) | Upstream `shap` | LinearTreeSHAP / FastTreeSHAP | XGBoost / LightGBM / CatBoost Built-in |
| :--- | :--- | :--- | :--- | :--- |
| **Universal Multi-Family & Oblivious/Vector-Leaf Support** | **Implemented** (greedy `FlatTree`, symmetric **`ObliviousTree`**, scalar & **`VectorLeaf`** multi-output across GBDT, CART, RF, ET, IForest, `.arbor`/JSON v1–v3, LightGBM `.txt`, XGBoost `.json`, exact `0.5/0.5` empty symmetric cell handling) | Python model adapters for XGBoost, LightGBM, CatBoost, sklearn | Adapter-dependent | Own models only |
| **Exact Path-Dependent Values** | **Implemented** (`Linear` Gauss-Legendre $O(T L \lceil D/2 \rceil)$ default + `PathDependent` division-free $O(T L D^2)$) | Quadrature-TreeSHAP $O(T L D)$ + Lundberg $O(T L D^2)$ | LinearTreeSHAP $O(T L D)$; FastTreeSHAP v2 | Lundberg $O(T L D^2)$ (XGBoost also has GPUTreeSHAP) |
| **Exact Pairwise Interactions** | **Implemented** (single-pass decomposition + two-leaf parent fusion on `TreeShapExplainer`, symmetric $p \times p$, $\sum_j \Phi_{i,j} = \phi_i$; Quadrature $O(T L D^2)$ & interventional interactions planned in `v0.4`) | Simultaneous single-pass Quadrature $O(T L D^2)$ + Lundberg + Interventional | Partial | XGBoost & CatBoost built-in |
| **Interventional TreeSHAP** | **Implemented** (`InterventionalTreeShapExplainer` exact Alg. 3 over `FlatTree` & `ObliviousTree` + `from_background_cover` for `stats == None` models) | Exact combinatorial Interventional TreeSHAP | Not primary focus | Limited |
| **Non-Linear Link Transforms (`probability`, `log_loss`)** | **Planned (`v0.4`)** (explains raw additive margins) | Implemented (`identity`, `logistic`, `logistic_nlogloss`, `squared_loss`) | Margin only | Margin only |
| **Fast Approximate / Path Diagnostics (Saabas, PDP, SAGE)** | **Planned (`v0.4`)** | Saabas (`approximate=True`) | N/A | CatBoost: SAGE & `LossFunctionChange`; Perpetual: PDP |
| **GPU TreeSHAP** | **Planned (`v1.0`)** | Via XGBoost `GPUTreeSHAP` | CPU-only | XGBoost `GPUTreeSHAP` |

---

## Domain 5: Fast Inference, Serialization & Model Interop

| Capability | ArborSum (`v0.3.0`) | Treelite / TL2cgen | RAPIDS cuML FIL | YDF Serving | `lleaves` / oneDAL / ONNX Runtime |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Single-Row & Batch CPU Inference** | **Implemented** (`CompiledPredictPlan` `OnceLock` `32 MiB` cap, runtime AVX-512 `16x f32` dual-chain `2×8` YMM-gather & AVX2/scalar `FlatTree` & `ObliviousTree` — `0.410 µs` `B=1` on Linux AVX2, `166.8 Mrows/s` `ColMajor` & `57.2 Mrows/s` `VectorLeaf K=7` on Zen 4 AVX-512, Top-3 L1d transpose, `B=1` 4-tree pipeline, Oblivious fused `Softmax`, `16×16` `predict_leaf_matrix*`, pool-free `*_seq_into`, `0`-ULP `single == 1T == NT == seq`) | GTIL reference interpreter + TL2cgen C99 codegen | CPU DFS/BFS multi-threaded | Highway SIMD (`QuickScorerExtended`), 8-bit LUT | `lleaves`: LLVM JIT; oneDAL: AVX-512; ORT: C++ evaluator |
| **QuickScorer Bitvector & vEB Deep-Tree Inference** | **Planned (`v0.5`)** | No | `SPARSE` / `SPARSE8` | `QuickScorerExtended` | No |
| **GPU Inference** | **Planned (`v1.0`)** (via `arborsum-gpu-*`) | Via cuML FIL | BFS Dense + Sparse | CPU-focused | ORT CUDA/TensorRT |
| **Leaf-Index & Staged Prefix Prediction** | **Implemented** (`FlatTree::predict_leaf_*`, ensemble-wide **`predict_leaf_matrix*`**, and non-mutating **`predict_block_with_range*`**) | Leaf index + staged | Leaf index | Leaf index | Leaf index + `num_iteration` in XGB/LGB |
| **Native Serialization** | **Implemented** (zero-dep `.arbor` **v3** binary w/ CRC-32 & anti-OOM + strict RFC-8259 JSON **v3**, backward-compatible with v1/v2; optional `serde` & mmap planned in `v0.5`) | Binary + JSON | Imports Treelite | Protobuf + binary | ONNX protobuf; CatBoost `.cbm` FlatBuffers; XGBoost UBJ |
| **Cross-Framework Codecs** | **Partial** (bidirectional LightGBM v4 `.txt` & XGBoost v3.5.0 `.json`; XGBoost UBJ, ONNX `TreeEnsemble` v5, & Treelite IR planned in `v0.5`) | Universal IR for XGB, LGB, CatBoost, sklearn | Imports Treelite | Imports/exports TF, ONNX | ONNX `ai.onnx.ml::TreeEnsemble` (opset 5); `lleaves` is LightGBM-only |

---

## Domain 6: Ergonomics, API & Resource Guards

| Capability | ArborSum (`v0.3.0`) | XGBoost / LightGBM | CatBoost | sklearn HGB | Perpetual / Forust |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Builder API & Presets** | **Implemented** (strongly typed fluent `.with_*()`, objective presets, `From<ForestConfig>`, curated `arborsum::prelude::*`; stringly-typed `from_lightgbm_params` `#23` permanently rejected to protect type safety) | Low-level Booster + sklearn wrapper | Unified `CatBoost*` + `Pool` | Zero-boilerplate estimator | Fluent setters w/ deferred `fit()` validation |
| **Error Semantics** | **Implemented** (structured `ArborError` + `CustomFitError<E>` / `HistogramCustomFitError<E>`, strict non-clamping validation, `#19` fail-closed custom `EvalSet` guard) | Exceptions / error codes | Exceptions | `ValueError` | `PerpetualError` / `ForustError` |
| **Zero-Tuning / AutoML Wrappers** | **Out of Scope** (opinionated AutoML/HPO stopping heuristics live downstream; core stays deterministic & explicit) | External HPO | Strong defaults (`Auto`) | `early_stopping="auto"` | Perpetual: single `budget` knob |
| **Resource-Bounded Training (`timeout`, `memory_limit`)** | **Partial** (exact pre-flight `estimate_training_memory`; runtime `timeout` & cgroup `memory_limit` planned in `v1.0`) | Limited | `used_ram_limit` | None | Perpetual: `timeout`, `memory_limit` |
| **Model Inspection & Diagnostics** | **Partial** (`feature_importance_{split,gain}`, MDI, `node_impurities`, exact TreeSHAP; `cover`/`total_gain`, OOB permutation MDA, Nembrini MDI, tree-recursion PDP planned in `v0.4`) | `cover`/`total_gain`, `trees_to_dataframe`, Graphviz DOT | `LossFunctionChange`, `SAGE` | `permutation_importance`, `PartialDependenceDisplay` | Perpetual: `Cover`/`TotalGain`, PDP |
| **Language Bindings (Python / R / C FFI)** | **Out of Scope** (pure-Rust workspace; bindings live in downstream crates) | C++, Python, R, JVM, Julia | C++, Python, R | Python / Cython | Rust + Python (`pyo3`) |

---

## Domain 7: Parallelism, SIMD, Determinism & GPU Backend

| Capability | ArborSum (`v0.3.0`) | XGBoost | LightGBM | CatBoost | Rust Rivals (Perpetual / Forust) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Thread Pool & Topology** | **Implemented** (custom three-phase adaptive-backoff `ThreadPool` with `DEFAULT_SPIN_ITERS = 32_768` & 128B `CachePadded` `done_epoch`, portable 3-tier CPUID/sysfs `CpuTopology` excluding off-ring L3-less cores & driving SMT L1d/L2 tiling gates, `RAYON_NUM_THREADS` respected) | OpenMP | OpenMP | Custom C++ thread pool | Rayon |
| **Determinism Contract** | **Implemented** (`0`-ULP `1T == NT` within each `ParallelMode`, across `FlatTree`, `ObliviousTree`, and `VectorLeaf`, plus `Unbundled == Lossless EFB`) | Fixed-thread deterministic on CPU; fixed-point deterministic on GPU | `deterministic=true` (requires pinning col/row mode) | Fixed-thread deterministic on CPU; opt-in on GPU | Fixed-mode deterministic (`forust` tiled mode drifts) |
| **CPU SIMD Kernels** | **Implemented (`x86_64` AVX2 + Runtime AVX-512)** (partition, histogram, merge, subtraction, `8x f64` split scan, L1d-tiled `kernels::math`, L0 `vector_hist` & `forest_hist`, `shap_simd` incl. `avx512vpopcntdq`, `16x f32` `FlatTree`/`ObliviousTree` predict, 3-mode Miri `0` UB & `0`-ULP scalar oracles; `aarch64` NEON planned in `v0.4`) | AVX2 / AVX-512 (selective) | AVX2 / AVX-512 / NEON | AVX2 / AVX-512 / NEON | Auto-vectorization only |
| **Memory Safety & Allocation Discipline** | **Implemented** (`#![forbid(unsafe_code)]` in L1/L2, `#![deny(unsafe_code)]` in 13 audited L0 files, 3-mode Miri `+avx2`/`+avx512*`, `CountingAllocator` zero-alloc hot-loop proofs) | C++ (manual memory management) | C++ | C++ | Safe Rust (Rayon + per-node allocations) |
| **GPU Training & Inference** | **Planned (`v0.6` / `v1.0`)** (L0 fixed-point prep & `CubeCL`/`cudarc` architecture specified in [`roadmap.md`](roadmap.md)) | Mature CUDA (ELLPACK, `i64` fixed-point determinism, multi-GPU NCCL) | OpenCL + native CUDA | Mature CUDA (oblivious trees) | CPU-only |

---

## Related Documents

- [**Phased Roadmap & Future GPU Architecture**](roadmap.md) — Completed `v0.3` scope and prioritized `v0.4+` release plan.
- [**Benchmark & Numerical Parity Plan**](benchmark-plan.md) — Tiered real-world dataset matrix, inference/SHAP/forest benchmarks, stress regimes, and PMU methodology.
- [**System Architecture Overview**](architecture/overview.md) — Current acyclic crate topology and memory invariants.
- [**Cross-Ecosystem Parity Report**](../verification/cross-ecosystem-parity.md) — Measured `v0.3` parity results against LightGBM, XGBoost, CatBoost, scikit-learn, and `shap`.
