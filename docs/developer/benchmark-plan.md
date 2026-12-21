# Benchmark & Numerical Parity Plan

This document specifies ArborSum's comprehensive benchmarking, cross-ecosystem accuracy parity, and hardware-counter verification plan. It builds directly on the existing `arborsum-bench` harness (`bench-m1` through `bench-m7`, live C++ LightGBM v4 and XGBoost v3.5.0 differential oracles, and the hybrid-PMU `perf stat` runner) documented in [`verification/reproducibility-manifest.md`](../verification/reproducibility-manifest.md) and [`architecture/verification-and-oracles.md`](architecture/verification-and-oracles.md).

---

## 1. Existing `arborsum-bench` Baseline (`v0.2.1`) & Tiered Coverage Policy

`arborsum-bench` already provides:
- **Deterministic Synthetic Milestones (`bench-m1`–`bench-m7`):** Five canonical workloads (`DenseRegression`, `DenseBinary`, `StreamingQuantPanel`, `WideSparseEfb`, `CategoricalRich`).
- **Live C++ Differential Oracles (`oracle-compare`):** Side-by-side training, prediction, and imported-model parity against C++ LightGBM v4 and XGBoost v3.5.0.
- **Hybrid-PMU Profiling (`perf.rs`):** Enforces `taskset -c <LIST>` strictly *outside* `perf stat -x, --no-scale` with tier-aware missing-event handling so P-core vs. E-core PMU counters never silently multiplex or corrupt.

### 1.1 Tier A / B / C Governance & Immediate `v0.2` Regression Coverage Checklist

Per [`AGENTS.md`](../../AGENTS.md) §4–§5, benchmark and oracle obligations follow a **3-Tier policy** so hot paths never regress silently without bloating the harness with trivial getter benchmarks:
- **Tier A (Mandatory Independent Oracle + `1T`/`NT` Bench + Cross-Ecosystem Rival Gate on PR):** All `unsafe`/SIMD kernels, safe algorithmic fast-paths and pruning filters, every `Objective`/`BoostingType`/`SplitStrategy`/`GradHessPrecision`/`TreeShapAlgorithm` mode, all input view layouts (`RowMajor`, packed & strided `ColMajor`, `Csr`), and `*_seq_into` / leaf-routing paths. Oracles must be **independent** (no shared pruning or threshold-filter helpers) and cover adversarial numerical scales (`1e-50..1e13`, subnormals, `2^40` accumulation drift, `NaN`/`±inf`/`±0.0`). Where mature ecosystem equivalents exist (LightGBM, XGBoost, CatBoost, scikit-learn, upstream `shap`), verify accuracy/numerical parity and `1T`/`NT` speed through portable, out-of-repo-discoverable `arborsum-bench` drivers without adding FFI/heavy dependencies to core crates or hardcoded local paths.
- **Tier B (Mandatory Composite/Property Oracle, No Standalone Bench):** Cross-feature contracts (`L1`/`Quantile`/`Mape` leaf renewal × monotone × `path_smooth`, early stopping `0`-tree baseline & unexhausted patience, scale equivariance, `HonestConfig` × custom rules × OOB/kernel weights, memory estimators).
- **Tier C (Unit/Smoke Tests Only):** Fluent config builders, accessors, `into_ensemble`, and L2 `arborsum` facade re-exports.

**Immediate `v0.2` Tier-A Regression Coverage Checklist** (implemented by `arborsum-bench bench-v02`, complemented by three portable, out-of-repo-discoverable cross-ecosystem rival harnesses; see [`crates/arborsum-bench/tools/README.md`](../../crates/arborsum-bench/tools/README.md) for the tracked `uv` Python environment, R packages, and C++ oracle setup):
- `arborsum-bench bench-rivals` + [`crates/arborsum-bench/tools/rival_driver.py`](../../crates/arborsum-bench/tools/rival_driver.py) — GBDT (13 objectives/modes), Forest (Exact CART / RF / ET / IForest), and TreeSHAP/interactions parity & `1T`/`NT` speed vs. LightGBM, XGBoost, CatBoost, scikit-learn, and upstream `shap`.
- `arborsum-bench bench-r-rivals` + [`crates/arborsum-bench/tools/rival_r_driver.R`](../../crates/arborsum-bench/tools/rival_r_driver.R) — Forest (`Hist` & `Exact` RF/ExtraTrees) and Honest Forest / `SparseKernelWeights` parity & `1T`/`NT` speed vs. R `ranger` and `grf`.
- `arborsum-bench bench-rivals-ext` + [`crates/arborsum-bench/tools/rival_ext_driver.py`](../../crates/arborsum-bench/tools/rival_ext_driver.py) — 4-regime inference (`B = 1`, micro-batch `B ∈ {8, 32, 64}`, offline `B = 100k`) vs. ONNX Runtime, `lleaves`, Treelite (`tl2cgen` + GTIL), YDF QuickScorer, LightGBM, XGBoost, and CatBoost; real-world public datasets (California Housing & Covertype); and large-scale synthetic GBDT scaling (`250k × 64` & `1M × 32`) with isolated `VmHWM` peak RSS and `T_det / T_nondet` reporting.

Completed `v0.2` Tier-A checklist:
- [x] **Data & Binning (`1T` & `NT`):** Packed vs. strided `ColMajorView` `push_pass1` alongside `RowMajorView` and `CsrView`.
- [x] **Core Kernels (`1T` & `NT`):** `scan_unconstrained_numerical_split`, `*_f64` histogram kernels, `det_block` / `det_multi_block`, `FlatTree::predict_leaf_*` / `visit_leaf_block_seq`, and `*_seq_into` vs. parallel micro-batch crossover (`B ∈ {1, 8, 32, 64}`).
- [x] **GBDT (`1T` & `NT`):** `BoostingType::{Rf, Dart}`, `Mape`, `MulticlassOva`, `XeNdcg`, `GradHessPrecision::F64`, and `*_seq_into` micro-batch predict.
- [x] **Forest (`1T` & `NT`):** `SplitStrategy::Exact` (`CartRegressor`, `CartClassifier` with `Gini`/`EntropyLn`), `HonestConfig`, `ExactCustomForestBuilder`, `ForestLeafMembership` + `SparseKernelWeights`, `f64` targets, and `*_seq_into`.
- [x] **TreeSHAP (`1T` & `NT`):** `explain_interactions_block_into` (`ShapInteractionLayout`).

Every new Tier-A capability landed in `v0.3+` must include both its independent oracle and its `1T`/`NT` regression benchmark entry in the same PR.

The sections below expand `arborsum-bench` into a full industry-standard evaluation harness covering real-world datasets, 4-regime inference, Forests, TreeSHAP, synthetic stress matrices, statistical significance, and future GPU backends.

---

## 2. Tiered Real-World Dataset Matrix

Aligned with `szilard/benchm-ml`, NVIDIA `gbm-bench`, **OpenML-CC18** (72 datasets), **Grinsztajn et al. (NeurIPS 2022)** (45 datasets), and **TabArena-v0.1 / BeyondArena (2025)** (51 IID + 142 extended datasets), ArborSum organizes real-world benchmarks into three execution tiers:

- **Tier 1 (CI / Nightly Fast):** `< 5` minutes total; catches performance regressions, numerical drift, and NaN leaks on every PR/nightly.
- **Tier 2 (Release Flagship):** Full CPU release gate across dense, wide, ultra-sparse, multiclass, and learning-to-rank regimes.
- **Tier 3 (Large-Scale / GPU Target):** `1M–45M` rows stressing streaming quantization, thread scaling, and CPU-vs-GPU crossover.

| Dataset | Task & Objective | Shape (`N × P`) | Feature Profile | Primary Regime Stressed | Tier |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **California Housing** | Regression (`L2`, `Huber`, `Quantile`) | `20.6k × 8` | Dense continuous | Fast parity, exact vs. hist split accuracy, TreeSHAP | **Tier 1** |
| **Adult (Census Income)** | Binary (`BinaryLogLoss`) | `48.8k × 14` | Mixed numeric + categorical + NaN | Fisher categorical splits, missing-value routing | **Tier 1** |
| **Credit Card Fraud (ULB)** | Imbalanced Binary (`AUC`, `PR-AUC`) | `284.8k × 30` | Dense PCA continuous (`0.17%` pos.) | Extreme imbalance, `f64` hessian stability, `IsolationForest` anomaly detection | **Tier 1** |
| **CoverType (Forest)** | Multiclass (`K = 7`, Softmax / OVA) | `581k × 54` | 10 numeric + 44 sparse binary | EFB bundling profitability, multiclass histogram bandwidth, RF/ET scaling | **Tier 2** |
| **YearPredictionMSD** | Regression (`L2`, `L1`, `Quantile`) | `515k × 90` | Dense continuous | Medium-tall dense histogram throughput, `RowMajorMultiValBin` vs. `ColWise` | **Tier 2** |
| **Epsilon** | Binary (`BinaryLogLoss`) | `500k × 2,000` | Wide dense continuous | Column-parallel scaling, cache thrashing, wide subsampling, GPU VRAM | **Tier 2** |
| **Bosch Production Line** | Binary (`BinaryLogLoss`, `MCC`) | `1.18M × 968` | **>80% missing (`NaN`) / sparse** | `SparseU8`/`SparseU16`, EFB conflict graph, `{all finite} vs {NaN}` isolation | **Tier 2** |
| **MSLR-WEB10K / Yahoo LTR** | Ranking (`LambdaRank`, `XeNdcg`) | `1.2M × 136` / `709k × 699` | Dense + sparse query-grouped | Query-group gradient kernels, NDCG@10 parity, non-uniform group sizes | **Tier 2** |
| **HIGGS** | Binary (`BinaryLogLoss`) | `11M × 28` | Tall-narrow dense continuous | `StreamingRowBlockBuilder`, row-major fast path, strong scaling, GPU speedup | **Tier 3** |
| **Airline (`1M` / `10M`)** | Binary (`BinaryLogLoss`) | `1M–10M × 8–13` | Numeric + high-card categoricals | High-card Fisher/CTR categoricals, `benchm-ml` weak/strong scaling | **Tier 3** |
| **Criteo Display Ads (Subsample)** | Binary CTR (`BinaryLogLoss`) | `1M–45M × 39` | Extreme cardinality (`10^3–10^6`) + NaN | Cardinality caps, ordered target encoding, sparse memory pressure | **Tier 3** |

**Broad Tabular Generalization Gate (Release Milestones):**
- Run the **TabArena-v0.1** (51 de-duplicated IID datasets) and **OpenML-CC18** (72 classification datasets) suites under shared serialized fold splits (`splits.json`) to verify zero crashes, zero `NaN` leaks, and competitive default/HPO accuracy against LightGBM, XGBoost, and CatBoost.

---

## 3. Four-Regime Inference Latency & Throughput Benchmarks

Because cache residency, branch prediction, and thread-pool dispatch overhead flip the fastest engine across batch sizes, inference is benchmarked across four operating regimes against **XGBoost** (`inplace_predict`), **LightGBM**, **CatBoost** (oblivious SIMD), **YDF** (`QuickScorerExtended`), **Treelite / TL2cgen**, **`lleaves`** (LLVM JIT), **ONNX Runtime**, and (for GPU) **RAPIDS cuML FIL**:

| Regime | Batch Size (`B`) | Protocol & Metrics | Key Architectural Target |
| :--- | :---: | :--- | :--- |
| **1. Single-Row Online (Warm & Cold)** | `B = 1` | `p50`, `p95`, `p99`, `p99.9` latency (ns/µs) over `>= 100k` queries. **Warm:** L1/L2-resident model. **Cold:** LLC flush (`>= 2× LLC` buffer, 64–128 MiB) between queries. | `FlatArrayTree<6>`, oblivious bit-index, pool-free `predict_row_*`, DRAM cold-start footprint |
| **2. Micro-Batch Real-Time Serving** | `B ∈ {8, 32, 64}` | Latency distribution + `Mrows/s`. Compare `*_seq_into` vs. `ThreadPool` to map exact crossover batch size `B_crossover`. | 8-row deep ILP (`ThinRowPtr`), `ColMajor` stack-tile transpose, future v-QuickScorer |
| **3. Large-Batch Offline Throughput** | `B ∈ {10k, 100k, 1M}` | Sustained `Mrows/s`, cycles/tree-node, peak RSS. For GPU, measure both **device-resident** and **H2D + Compute + D2H** end-to-end. | Multi-threaded tiled traversal, v-QuickScorer SIMD, vEB deep-tree layout, GPU FIL |
| **4. Model Footprint & Startup** | N/A | Serialized size (`.arbor` vs. `.txt`/`.json`/`.ubj`/ONNX), deserialize time (µs/ms), and in-memory bytes/node. | Compact `FlatTree`, anti-OOM validation, zero-copy `.arbor` mmap |

---

## 4. Forest & TreeSHAP Scaling Benchmarks

### 4.1 Forest & Specialized Tree Benchmarks
Baselines: **Ranger** (C++/R), **GRF** (C++/R), **scikit-learn** (`RandomForest*`, `ExtraTrees*`, `IsolationForest`), and **YDF**.
- **Training Throughput:** `N ∈ {10k, 100k, 500k}`, `P ∈ {20, 100, 500}`, `T ∈ {100, 500}` comparing `SplitStrategy::Histogram` vs. `SplitStrategy::Exact` and Ranger's `variance`/`gini`/`extratrees`.
- **Extensible Custom Forest Engine Primitives:** Measure `HonestConfig` + node-level `Relabeler` / custom split rules (`ExactSplitRule` & `HistogramSplitRule`) + clustered/stratified/paired `paired_group_size` subsampling + `ForestLeafMembership` / `SparseKernelWeights` (including `weighted_quantiles_into`) extraction throughput and CSR memory footprint against `grf` and `ranger` tree-building throughput (domain-specific estimator accuracy and statistical inference stay in downstream crates, not in `arborsum-forest`).
- **Isolation Forest & EIF:** ROC-AUC / PR-AUC + throughput on Credit Fraud, Shuttle, Mammography, and ForestCover anomaly benchmarks vs. scikit-learn `IsolationForest`.
- **OOB & Importance Overhead:** Wall-time delta with OOB scoring and MDI / Nembrini corrected MDI enabled vs. disabled.

### 4.2 TreeSHAP Scaling Benchmarks
Baselines: upstream **`shap`** (Lundberg C++ & 2026 Quadrature-TreeSHAP), **FastTreeSHAP** (v1/v2), XGBoost `pred_contribs`, LightGBM `pred_contrib`, and **GPUTreeSHAP**.
- **Depth Sweep:** `D ∈ {4, 6, 8, 10, 12, 16}` at fixed `T = 100`, `N = 1,000` — quantifies ArborSum's Gauss-Legendre `TreeShapAlgorithm::Linear` ($O(T L \lceil D/2 \rceil)$) vs. `PathDependent` ($O(T L D^2)$) crossover and numerical stability at `D = 16`.
- **Ensemble Size Sweep:** `T ∈ {100, 500, 1000, 5000}` (shallow GBDT vs. deep Random Forest).
- **Pairwise Interaction Sweep:** `P ∈ {10, 50, 100, 500}` for `explain_interactions_block_into` (`O(T L D^2)` Quadrature vs. Lundberg vs. GPUTreeSHAP).
- **Interventional Sweep:** Background size `B ∈ {100, 500, 1000}` × `N ∈ {100, 1000}` across raw margin and non-linear link transforms.

---

## 5. Eight Synthetic Stress & Adversarial Regimes

Extending `arborsum-core::synthetic`, these controlled generators isolate single hardware or numerical bottlenecks that real datasets conflate:

| # | Stress Regime | Parameters | Target Bottleneck / Invariant |
| :-: | :--- | :--- | :--- |
| 1 | **Ultra-Sparse** | `95%`, `99%`, `99.5%` zero/default (`N = 500k, P = 500..2000`) | `SparseU8`/`SparseU16` fast path, EFB `<= 0.80×` profitability guard, CSR ingestion |
| 2 | **High-Cardinality Categorical** | `K ∈ {32, 256, 1024, 4096}`, Zipfian vs. uniform | Fisher $O(K \log K)$ sort overhead, bitset width, ordered CTR regularization |
| 3 | **Wide Matrices** | `P ∈ {1k, 2k, 5k, 10k}`, `N ∈ {10k, 100k}` | Column-wise LPT work-stealing, `HistogramPool` RAM vs. `estimate_training_bytes`, LLC miss rate |
| 4 | **Deep Trees** | `max_depth ∈ {12, 16, 24, 32}`, `num_leaves ∈ {255, 1023, 4095}` | Subtraction `sub_depth < 32` & `2^20` cancellation fallback, deep-tree inference & SHAP |
| 5 | **Skewed / Heavy-Tailed Weights** | Log-normal / Pareto weights in `[10^-6, 10^9]`, shifted `y + 1e12` | `GradHessPrecision::F32` vs. `F64` stability, catastrophic cancellation in MSE/subtraction |
| 6 | **NaN-Heavy & Adversarial Floats** | `10%`, `50%`, `90%`, `100%` NaN; `±0.0`, subnormals, `±inf`, constant columns | `{all finite} vs {NaN}` isolation, `Trivial` 0-byte skip, zero NaN leaks into leaves |
| 7 | **High-Class Multiclass** | `K ∈ {10, 20, 50, 100}` (`MulticlassSoftmax`, `MulticlassOva`, vector leaves) | `K`-tree-per-round memory scaling, softmax overflow stability, vector-leaf speedup |
| 8 | **Strong & Weak Thread Scaling** | `T ∈ {1, 2, 4, 8, 16, 32, 64}` (P-core only vs. hybrid vs. multi-socket NUMA) | Barrier spin-wait contention, false sharing, determinism overhead ratio (`T_det / T_nondet`) |

---

## 6. Cross-Ecosystem Accuracy & Numerical Parity Tolerances

Verification separates **(A) Imported-Model Execution Parity** (identical tree parameters) from **(B) End-to-End Training Convergence Parity** (independent training on identical serialized splits and hyperparameters):

| Domain | Reference Ecosystem(s) | Primary Metrics | Pass Criteria |
| :--- | :--- | :--- | :--- |
| **Imported Tree Inference** | LightGBM v4 `.txt`, XGBoost v3.5 `.json`/UBJ, ONNX Runtime, Treelite GTIL | `max_abs_diff`, `rmse` on raw margin & post-processed output | `<= 1e-12` (`f64` thresholds, LightGBM) / `<= 1e-5` (`f32` thresholds, XGBoost); `0` routing disagreements on non-boundary inputs |
| **Regression GBDT** (`L2`, `L1`, `Huber`, `Mape`, `Poisson`, `Gamma`, `Tweedie`) | LightGBM, XGBoost, CatBoost | RMSE, MAE, MAPE, deviance | Within `±0.5%`–`1.0%` relative metric on shared splits; `Spearman rho >= 0.99` |
| **Quantile & Multi-Output GBDT** | LightGBM, XGBoost, CatBoost | Pinball loss ($\tau \in \{0.05, 0.1, 0.5, 0.9, 0.95\}$), NLL, MultiRMSE | Pinball/NLL/MultiRMSE within `±1%`; empirical quantile monotonicity |
| **Classification GBDT** (`Binary`, `Softmax`, `OVA`) | LightGBM, XGBoost, CatBoost, sklearn HGB | LogLoss, Brier, ROC-AUC, PR-AUC, Macro-F1 | LogLoss within `±0.5%`–`1.0%`; ROC-AUC within `±0.002` |
| **Ranking GBDT** (`LambdaRank`, `XeNdcg`) | LightGBM, XGBoost | NDCG@{1, 3, 5, 10}, MAP | NDCG@10 within `±0.005` on MSLR-WEB10K / Yahoo LTR |
| **Forests** (CART, RF, ET, Honest, IForest) | scikit-learn, Ranger, GRF | OOB RMSE/Acc, Test RMSE/AUC, MDI rank corr., exact single-tree split parity | Exact `Exact` CART split parity `<= 1e-10` on tie-free splits; RF/ET/IForest within `±1 SE` across seeds |
| **TreeSHAP** (Linear, PathDependent, Interventional, Interactions) | Upstream `shap` C++, XGBoost `pred_contribs`, exact $2^p$ coalition oracle | Efficiency ($\sum \phi_i + \phi_0 = f(x)$), Dummy, Symmetry, Interaction sum ($\sum_j \Phi_{i,j} = \phi_i$) | Efficiency error `<= 1e-12` (`f64`); `<= 1e-11` vs. $2^p$ brute-force oracle; `<= 1e-10` vs. `shap` C++ on identical trees |
| **Fixed-Point GPU vs. CPU Oracle** | `arborsum-core` CPU `FixedHistBin` oracle | Histogram bins, split indices, leaf values, predictions | **`0`-ULP bit-exact** parity between `arborsum-gpu-*` and CPU fixed-point scalar oracle |

---

## 7. Statistical Methodology & Hardware PMU Discipline

### 7.1 Statistical Testing & Seed Control
- **Serialized Splits:** Every dataset uses fixed, persisted fold indices (5-fold or 10-fold repeated stratified K-fold for IID; strictly temporal or query-grouped splits for Airline/MSLR/BeyondArena) so all rivals evaluate identical partitions.
- **Single-Dataset Multi-Seed Tests:** Paired **Wilcoxon signed-rank test** and paired **bootstrap 95% confidence intervals** (`10,000` resamples) on out-of-fold metric deltas; report effect size ± CI rather than raw p-values alone.
- **Multi-Dataset Suite Aggregation:** **Friedman test** + **Nemenyi post-hoc Critical Difference (CD) diagram** (Demšar 2006) alongside **TabArena-style Elo / Bradley-Terry win-rate** and mean normalized error.
- **Timing Discipline:** Discard `>= 2` warmup iterations; report **median, IQR (`p25–p75`), and min** across `>= 5` training runs (or `>= 100k` single-row inference queries). Always record the determinism cost ratio `T_det / T_nondet`.

### 7.2 Hardware PMU (`perf stat`) & Memory Profiling
Extend `arborsum-bench/src/perf.rs` with a two-pass PMU protocol (avoiding >4 programmable counters per pass to prevent multiplexing):
1. **Pass 1 (Compute & Branch):** `cycles`, `instructions` ($\to$ IPC), `branch-instructions`, `branch-misses` ($\to$ branch miss rate).
2. **Pass 2 (Memory Hierarchy):** `L1-dcache-loads`, `L1-dcache-load-misses`, `l2_rqsts.references`/`miss` (where supported), `LLC-loads`, `LLC-load-misses`, `dTLB-load-misses`.
3. **Roofline & Memory Accounting:** Compare effective histogram/partition bandwidth (`bytes_scanned / elapsed_sec`) against STREAM Triad measured on the same `taskset` core mask. Log Peak RSS, `QuantizedDataset` resident bytes, `actual_peak_rss / estimate_training_bytes` accuracy ratio, and `CountingAllocator` zero-alloc verification.
4. **Environment Manifest:** Every benchmark JSON/Markdown report must record CPU model, core mask (`taskset`), NUMA binding (`numactl`), governor (`performance`), turbo/SMT state, kernel version, `rustc --version`, and exact rival library versions.

---

## 8. Future GPU Benchmark Harness

When `arborsum-gpu-cubecl` (and optional `arborsum-gpu-cuda`) land in Phase 4, extend `arborsum-bench` with a `bench-gpu` subcommand:
- **Workloads:** Tier 2/3 datasets (HIGGS, Epsilon, CoverType, Bosch, Airline `10M`) plus synthetic wide/tall/deep stress matrices.
- **Baselines:** XGBoost `device="cuda"` (`tree_method="hist"`), CatBoost `task_type="GPU"`, LightGBM `device="cuda"`, RAPIDS cuML FIL (inference), and `GPUTreeSHAP`.
- **Two Timing Modes:** (1) **Device-resident** (measures pure kernel + smem/L2 efficiency) and (2) **End-to-end** (includes host-to-device ELLPACK upload and device-to-host model/prediction readback to establish the exact CPU-vs-GPU crossover point).
- **Hardware Telemetry:** Record GPU model, VRAM peak usage, achieved memory bandwidth vs. peak HBM/GDDR bandwidth, SM occupancy, and bit-exact repeatability across repeated GPU runs.

---

## Related Documents

- [**Ecosystem Coverage & Competitive Capability Matrix**](ecosystem-coverage.md) — Current `v0.2.1` baseline across all 7 domains.
- [**Phased Roadmap & Future GPU Architecture**](roadmap.md) — Releases and acceptance gates verified by this benchmark plan.
- [**Reproducibility Manifest**](../verification/reproducibility-manifest.md) — Existing measured M5/M6 benchmark tables and M7 protocol.
- [**Verification & Differential Oracle Architecture**](architecture/verification-and-oracles.md) — Unit/property/Miri/oracle testing layers.
