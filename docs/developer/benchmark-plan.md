# Benchmark & Numerical Parity Plan

This document specifies ArborSum's comprehensive benchmarking, cross-ecosystem accuracy parity, and hardware-counter verification plan. It builds directly on the existing `arborsum-bench` harness (`bench-complex` S1–S8 with Host-Load Pre-Flight Gate, `bench-v02`, `bench-rivals`, `bench-rivals-ext`, `bench-r-rivals`, `bench-m1`–`bench-m7`, live C++ LightGBM v4 and XGBoost v3.5.0 differential oracles, and the hybrid-PMU `perf stat` runner) documented in [`docs/BENCHMARKS.md`](../BENCHMARKS.md), [`verification/reproducibility-manifest.md`](../verification/reproducibility-manifest.md), and [`architecture/verification-and-oracles.md`](architecture/verification-and-oracles.md).

---

## 1. Existing `arborsum-bench` Baseline (`v0.3.0`) & Tiered Coverage Policy

`arborsum-bench` provides:
- **Embedded `RunEnvironment` Provenance:** Every Markdown and JSON benchmark report records git commit/branch, `rustc` version, runtime SIMD feature flags, CPU model, online vs. L3-coherent CPUs, RAM, kernel, CPU governor, SMT state, and exact rival library versions.
- **Complex-Scenario Regression Suite & Host-Load Pre-Flight Gate (`bench-complex`):** Eight composite stress scenarios (S1 LLC-exceeding `>128 MiB` `300k×256` mixed GBDT defeating `96 MiB` 3D V-Cache masking; S2 `K=7,20` + `18% NaN` `Oblivious`/`FlatTree` `VectorLeaf` vs `SeparateTrees`; S3 transcendental/log-link objectives; S4 deep `d=12,16` forests, short-slice `K=3,7` multiclass RF, `Honest`, `HistogramCustom`, `KernelWeightsWorkspace`, `weighted_quantiles_into`; S5 4-regime inference + `ColMajor` `65536`/`65537` stride aliasing + `LeafMatrix`; S6 TreeSHAP mix incl. reusable interaction workspace & `d=72`; S7 end-to-end composite pipeline; S8 5-canary `0`-ULP cross-ISA consistency hook). Before any timed run, a portable pre-flight gate (`linux-procfs` / `windows-cim`) enforces `avg CPU < 15%`, `max CPU < 25%`, and `free RAM >= 6 GiB` (aborting busy hosts unless `--allow-loaded` marks `"valid_for_ab": false`).
- **Deterministic Synthetic Milestones (`bench-m1`–`bench-m7`) & Tier-A Regression Suite (`bench-v02`):** Five canonical workloads (`DenseRegression`, `DenseBinary`, `StreamingQuantPanel`, `WideSparseEfb`, `CategoricalRich`) plus all `v0.2` and `v0.3` Tier-A regression suites.
- **Portable Cross-Ecosystem Rival Harnesses** (see [`crates/arborsum-bench/tools/README.md`](../../crates/arborsum-bench/tools/README.md) for the tracked `uv` Python lockfile, optional R setup, and C++ oracle build):
  - `arborsum-bench bench-rivals` + [`crates/arborsum-bench/tools/rival_driver.py`](../../crates/arborsum-bench/tools/rival_driver.py) — GBDT (16 objectives/modes incl. `Gamma`, `MultiRMSE`, `MultiQuantile`, `NormalNLL`), Forest (Exact CART / RF / Exact & Hist ExtraTrees / Isolation Forest), and TreeSHAP/interactions (greedy + `oblivious-vl-mc4`) parity & `1T`/`NT` speed vs. LightGBM, XGBoost, CatBoost, scikit-learn, and upstream `shap`.
  - `arborsum-bench bench-r-rivals` + [`crates/arborsum-bench/tools/rival_r_driver.R`](../../crates/arborsum-bench/tools/rival_r_driver.R) — Optional R forest rival driver (`Hist` & `Exact` RF/ExtraTrees and Honest Forest / `SparseKernelWeights` throughput) when optional R forest packages are installed in `.libPaths()`.
  - `arborsum-bench bench-rivals-ext` + [`crates/arborsum-bench/tools/rival_ext_driver.py`](../../crates/arborsum-bench/tools/rival_ext_driver.py) — 4-regime inference (`B = 1`, micro-batch `B ∈ {8, 32, 64}`, offline `B = 100k`, including matched `Oblivious d=6`) vs. ONNX Runtime, `lleaves`, Treelite (`tl2cgen` + GTIL), YDF QuickScorer, LightGBM, XGBoost, and CatBoost; real-world public datasets (California Housing & Covertype `mc-7` incl. Oblivious Vector-Leaf); and large-scale synthetic GBDT scaling (`250k × 64` & `1M × 32`) with isolated `VmHWM` peak RSS and `T_det / T_nondet` reporting.
- **Hybrid-PMU Profiling (`perf.rs`):** Enforces `taskset -c <LIST>` strictly *outside* `perf stat -x, --no-scale` with tier-aware missing-event handling so P-core vs. E-core PMU counters never silently multiplex or corrupt.

### 1.1 Tier A / B / C Governance & Completed `v0.2` / `v0.3` Tier-A Regression Coverage

Per [`AGENTS.md`](../../AGENTS.md) §4–§5, benchmark and oracle obligations follow a **3-Tier policy** so hot paths never regress silently without bloating the harness with trivial getter benchmarks:
- **Tier A (Mandatory Independent Oracle + `1T`/`NT` Bench + Cross-Ecosystem Rival Gate on PR):** All `unsafe`/SIMD kernels, safe algorithmic fast-paths and pruning filters, every `Objective`/`BoostingType`/`TreeGrowthPolicy`/`MultiOutputStrategy`/`SplitStrategy`/`GradHessPrecision`/`TreeShapAlgorithm` mode, all input view layouts (`RowMajor`, packed & strided `ColMajor`, `Csr`), and `*_seq_into` / leaf-routing paths. Oracles must be **independent** (no shared pruning or threshold-filter helpers) and cover adversarial numerical scales (`1e-50..1e13`, subnormals, `2^40` accumulation drift, `NaN`/`±inf`/`±0.0`).
- **Tier B (Mandatory Composite/Property Oracle, No Standalone Bench):** Cross-feature contracts (`L1`/`Quantile`/`Mape`/`MultiQuantile` leaf renewal × monotone × `path_smooth`, early stopping `0`-tree baseline & unexhausted patience, scale equivariance, `HonestConfig` × custom rules × `SamplingStrategy` × OOB/kernel weights, fail-closed `#19` `EvalSet` guard, memory estimators).
- **Tier C (Unit/Smoke Tests Only):** Fluent config builders, accessors, `into_ensemble`, and L2 `arborsum` facade re-exports.

Completed `v0.2` & `v0.3.0` Tier-A checklist (verified across `bench-complex`, `bench-v02`, `bench-rivals`, and `bench-rivals-ext`):
- [x] **Data & Binning (`1T` & `NT`):** Packed vs. strided `ColMajorView` `push_pass1` alongside `RowMajorView` and `CsrView`.
- [x] **Core Kernels & Predict (`1T` & `NT`):** `scan_unconstrained_numerical_split`, `*_f64` histogram kernels, `det_block` / `det_multi_block`, `FlatTree::predict_leaf_*` / `visit_leaf_block_seq`, `*_seq_into` vs. parallel micro-batch crossover (`B ∈ {1, 8, 32, 64}`), `Oblivious(6/8)` & `VectorLeaf` `RowMajor`/`ColMajor` predict, `predict_leaf_matrix_into`, and `predict_block_with_range_into`.
- [x] **GBDT (`1T` & `NT`):** `BoostingType::{Rf, Dart}`, `Mape`, `MulticlassOva`, `XeNdcg`, `GradHessPrecision::F64`, `Oblivious(6/8)`, `Oblivious` & `FlatTree` `VectorLeaf` (`mc7`), `Gamma`, `MultiRmse`, `MultiQuantile`, `NormalNll`, `with_train_rows` + `fit_continue`, Covertype `mc-7` Oblivious Vector-Leaf, and `250k×64` / `1M×32` scaling.
- [x] **Forest (`1T` & `NT`):** `SplitStrategy::Exact` (`Cart*`, `RandomForest*`, and `v0.3` `ExtraTrees*`), `HonestConfig`, `ExactCustomForestBuilder`, `HistogramCustomForestBuilder` + `NodeRelabeler`, `SamplingStrategy::Clustered` + `TreeGroupProvenance`, `ForestLeafMembership` + `SparseKernelWeights` + `weighted_quantiles_into`, `f64` targets, deep `d=12` predict, and `*_seq_into`.
- [x] **TreeSHAP (`1T` & `NT`):** `explain_interactions_block_into`, deep `d=72/96` dynamic LinearSHAP, and `v0.3` `oblivious-d6-scalar`, `oblivious-d6-vl-mc7`, `flattree-vl-mc7`, and `oblivious-vl-mc4` vs. CatBoost & `shap` C++.

Every new Tier-A capability landed in `v0.4+` must include both its independent oracle and its `1T`/`NT` regression benchmark entry in the same PR.

---

## 2. Tiered Real-World Dataset Matrix

Aligned with `szilard/benchm-ml`, NVIDIA `gbm-bench`, **OpenML-CC18** (72 datasets), **Grinsztajn et al. (NeurIPS 2022)** (45 datasets), and **TabArena-v0.1 / BeyondArena (2025)** (51 IID + 142 extended datasets), ArborSum organizes real-world benchmarks into three execution tiers:

- **Tier 1 (CI / Nightly Fast):** `< 5` minutes total; catches performance regressions, numerical drift, and NaN leaks on every PR/nightly.
- **Tier 2 (Release Flagship):** Full CPU release gate across dense, wide, ultra-sparse, multiclass, and learning-to-rank regimes.
- **Tier 3 (Large-Scale / GPU Target):** `1M–45M` rows stressing streaming quantization, thread scaling, and CPU-vs-GPU crossover.

| Dataset | Task & Objective | Shape (`N × P`) | Feature Profile | Primary Regime Stressed | Tier |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **California Housing** | Regression (`L2`, `Huber`, `Quantile`, RF) | `20.6k × 8` | Dense continuous | Fast parity, exact vs. hist split accuracy, TreeSHAP (implemented in `bench-rivals-ext`) | **Tier 1** |
| **Adult (Census Income)** | Binary (`BinaryLogLoss`) | `48.8k × 14` | Mixed numeric + categorical + NaN | Fisher categorical splits, missing-value routing | **Tier 1** |
| **Credit Card Fraud (ULB)** | Imbalanced Binary (`AUC`, `PR-AUC`) | `284.8k × 30` | Dense PCA continuous (`0.17%` pos.) | Extreme imbalance, `f64` hessian stability, `IsolationForest` anomaly detection | **Tier 1** |
| **CoverType (Forest)** | Multiclass (`K = 7`, LeafWise & Oblivious VL) | `581k × 54` | 10 numeric + 44 sparse binary | EFB bundling profitability, multiclass & vector-leaf histogram bandwidth (implemented in `bench-rivals-ext`) | **Tier 2** |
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

Inference is benchmarked across four operating regimes (implemented in `bench-rivals-ext`) against **XGBoost** (`inplace_predict`), **LightGBM**, **CatBoost** (oblivious SIMD), **YDF** (`QuickScorerExtended`), **Treelite / TL2cgen**, **`lleaves`** (LLVM JIT), **ONNX Runtime**, and (for future GPU) **RAPIDS cuML FIL**:

| Regime | Batch Size (`B`) | Protocol & Metrics | Key Architectural Target |
| :--- | :---: | :--- | :--- |
| **1. Single-Row Online (Warm & Cold)** | `B = 1` | `p50`, `p95`, `p99`, `p99.9` latency (ns/µs) over `>= 10k`–`100k` queries. **Warm:** L1/L2-resident model. **Cold:** LLC flush (`>= 2× LLC` buffer, 64–128 MiB) between queries. | `ObliviousTree` bit-index (`0.406 µs` p50), `FlatArrayTree<6>`, pool-free `predict_row_*` |
| **2. Micro-Batch Real-Time Serving** | `B ∈ {8, 32, 64}` | Latency distribution + `Mrows/s`. Compare `*_seq_into` vs. `ThreadPool` to map exact crossover batch size `B_crossover`. | `CompiledPredictPlan` (`OnceLock`, `32 MiB` cap), AVX-512 `16x f32` / AVX2 Top-6 hybrid spill + Top-3 L1d transpose, `ObliviousTree`, native `f32` `ColMajor` |
| **3. Large-Batch Offline Throughput** | `B ∈ {10k, 100k, 1M}` | Sustained `Mrows/s`, cycles/tree-node, peak RSS. For GPU, measure both **device-resident** and **H2D + Compute + D2H** end-to-end. | Multi-threaded 2D L1d-tiled traversal, `ObliviousTree`, future v-QuickScorer / vEB / GPU FIL |
| **4. Model Footprint & Startup** | N/A | Serialized size (`.arbor` v3 vs. `.txt`/`.json`/`.ubj`/ONNX), deserialize time (µs/ms), and in-memory bytes/node. | Compact `FlatTree` / `ObliviousTree`, anti-OOM validation, future zero-copy `.arbor` mmap |

---

## 4. Forest & TreeSHAP Scaling Benchmarks

### 4.1 Forest & General Tree-Engine Benchmarks
Baselines: **scikit-learn** (`RandomForest*`, `ExtraTrees*`, `IsolationForest`), **YDF**, and optional **Ranger** (C++/R).
- **Training Throughput:** `N ∈ {10k, 100k, 500k}`, `P ∈ {20, 100, 500}`, `T ∈ {100, 500}` comparing `SplitStrategy::Histogram` vs. `SplitStrategy::Exact` across RF and ExtraTrees.
- **Extensible Custom Forest Substrates (`#21`):** Measure `HonestConfig` + `NodeRelabeler` + `ExactSplitRule` / `HistogramCustomForestBuilder` + `SamplingStrategy` (`Clustered`, `Stratified`, `paired_group_size`) + `ForestLeafMembership` / `SparseKernelWeights` / `weighted_quantiles_into` throughput and CSR memory footprint (`bench-v02` Suites `4b`, `4f`, `4g`).
- **Isolation Forest & EIF:** ROC-AUC / PR-AUC + throughput on anomaly benchmarks vs. scikit-learn `IsolationForest`.
- **OOB & Importance Overhead:** Wall-time delta with OOB scoring and MDI / future Nembrini corrected MDI enabled vs. disabled.

### 4.2 TreeSHAP Scaling Benchmarks
Baselines: upstream **`shap`** (C++), **CatBoost** (`get_feature_importance(ShapValues)`), XGBoost `pred_contribs`, LightGBM `pred_contrib`, and (future) **GPUTreeSHAP**.
- **Depth Sweep:** `D ∈ {4, 6, 8, 10, 12, 16, 72, 96}` — quantifies ArborSum's Gauss-Legendre `TreeShapAlgorithm::Linear` ($O(T L \lceil D/2 \rceil)$) vs. `PathDependent` ($O(T L D^2)$) crossover and numerical stability on deep trees.
- **Multi-Output & Oblivious Sweep:** `oblivious-d6-scalar`, `oblivious-d6-vl-mc4/mc7`, and `flattree-vl-mc7` (`bench-v02` Suite 5c & `bench-rivals` Suite 3).
- **Pairwise Interaction Sweep:** `P ∈ {8, 16, 32, 100, 500}` for `explain_interactions_block_into`.
- **Interventional Sweep:** Background size `B ∈ {64, 100, 500, 1000}` × `N ∈ {100, 1000}` across raw margin and future non-linear link transforms.

---

## 5. Eight Synthetic Stress & Adversarial Regimes

Extending `arborsum-core::synthetic`, these controlled generators isolate single hardware or numerical bottlenecks that real datasets conflate:

| # | Stress Regime | Parameters | Target Bottleneck / Invariant |
| :-: | :--- | :--- | :--- |
| 1 | **Ultra-Sparse** | `95%`, `99%`, `99.5%` zero/default (`N = 500k, P = 500..2000`) | `SparseU8`/`SparseU16` fast path, EFB `<= 0.80×` profitability guard, CSR ingestion |
| 2 | **High-Cardinality Categorical** | `K ∈ {32, 256, 1024, 4096}`, Zipfian vs. uniform | Fisher $O(K \log K)$ sort overhead, bitset width, future ordered CTR regularization |
| 3 | **Wide Matrices** | `P ∈ {1k, 2k, 5k, 10k}`, `N ∈ {10k, 100k}` | Column-wise LPT work-stealing, `HistogramPool` RAM vs. `estimate_training_bytes`, LLC miss rate |
| 4 | **Deep Trees** | `max_depth ∈ {12, 16, 24, 32, 72, 96}`, `num_leaves ∈ {255, 1023, 4095}` | Subtraction `sub_depth < 32` & `2^20` cancellation fallback, deep-tree inference & dynamic LinearSHAP |
| 5 | **Skewed / Heavy-Tailed Weights** | Log-normal / Pareto weights in `[10^-6, 10^9]`, shifted `y + 1e13` & micro `1e-50` | `GradHessPrecision::F32` vs. `F64` stability, `NormalNLL` variance init, catastrophic cancellation in MSE/subtraction |
| 6 | **NaN-Heavy & Adversarial Floats** | `10%`, `50%`, `90%`, `100%` NaN; `±0.0`, subnormals, `±inf`, constant columns | `{all finite} vs {NaN}` isolation, `Trivial` 0-byte skip, zero NaN leaks into leaves |
| 7 | **High-Class Multiclass & Multi-Output** | `K ∈ {3, 4, 7, 10, 20, 50}` (`SeparateTrees` vs. `VectorLeaf`, `FlatTree` vs. `Oblivious`) | Vector-leaf histogram/score scaling, softmax overflow stability, oblivious inference speedup |
| 8 | **Strong & Weak Thread Scaling** | `T ∈ {1, 2, 4, 8, 14, 32, 64}` (P-core only vs. hybrid vs. multi-socket NUMA) | Barrier spin-wait contention, false sharing, determinism overhead ratio (`T_det / T_nondet`) |

---

## 6. Cross-Ecosystem Accuracy & Numerical Parity Tolerances

Verification separates **(A) Imported-Model Execution Parity** (identical tree parameters) from **(B) End-to-End Training Convergence Parity** (independent training on identical serialized splits and hyperparameters):

| Domain | Reference Ecosystem(s) | Primary Metrics | Pass Criteria |
| :--- | :--- | :--- | :--- |
| **Imported Tree Inference** | LightGBM v4 `.txt`, XGBoost `.json`/UBJ, ONNX Runtime, Treelite GTIL, `lleaves`, YDF | `max_abs_diff`, `rmse` on raw margin & post-processed output | `<= 1e-12` (`f64` thresholds, LightGBM) / `<= 1e-5` (`f32` thresholds, XGBoost); `0` routing disagreements on non-boundary inputs |
| **Regression GBDT** (`L2`, `L1`, `Huber`, `Mape`, `Poisson`, `Gamma`, `Tweedie`) | LightGBM, XGBoost, CatBoost | RMSE, MAE, MAPE, deviance | Competitive parity on shared splits; `0`-ULP `1T == NT` |
| **Quantile & Multi-Output GBDT** (`Quantile`, `MultiRmse`, `MultiQuantile`, `NormalNll`) | LightGBM, XGBoost, CatBoost | Pinball loss, NLL, MultiRMSE | Matched-topology convergence parity; empirical quantile monotonicity |
| **Classification GBDT** (`Binary`, `Softmax`, `OVA`, `Oblivious` VL) | LightGBM, XGBoost, CatBoost, sklearn HGB | LogLoss, Brier, ROC-AUC, Top-1 Acc | Matched-topology LogLoss & accuracy parity |
| **Ranking GBDT** (`LambdaRank`, `XeNdcg`) | LightGBM, XGBoost, CatBoost | NDCG@{1, 3, 5, 10}, MAP | NDCG@10 within `±0.005` on shared splits |
| **Forests** (CART, RF, Exact/Hist ET, Honest, IForest) | scikit-learn, optional Ranger | OOB RMSE/Acc, Test RMSE/AUC, exact single-tree split parity | Exact `Exact` CART split parity `<= 1e-10` on tie-free splits; RF/ET/IForest competitive accuracy & `0`-ULP `1T == NT` |
| **TreeSHAP** (Linear, PathDependent, Interventional, Interactions, Oblivious/Vector-Leaf) | Upstream `shap` C++, CatBoost, XGBoost `pred_contribs`, LightGBM `pred_contrib`, exact $2^p$ coalition oracle | Efficiency ($\sum \phi_i + \phi_0 = f(x)$), Dummy, Symmetry, Interaction sum ($\sum_j \Phi_{i,j} = \phi_i$) | Efficiency error `<= 1e-12` (`f64`); `<= 1e-11` vs. $2^p$ brute-force oracle; `<= 1e-10` (`f64`) / `<= 1e-4` (`f32`) vs. rivals |
| **Fixed-Point GPU vs. CPU Oracle** (future `v0.6`) | `arborsum-core` CPU `FixedHistBin` oracle | Histogram bins, split indices, leaf values, predictions | **`0`-ULP bit-exact** parity between `arborsum-gpu-*` and CPU fixed-point scalar oracle |

---

## 7. Statistical Methodology & Hardware PMU Discipline

### 7.1 Statistical Testing & Seed Control
- **Serialized Splits:** Every dataset uses fixed, persisted fold indices so all rivals evaluate identical partitions.
- **Single-Dataset Multi-Seed Tests:** Paired **Wilcoxon signed-rank test** and paired **bootstrap 95% confidence intervals** (`10,000` resamples) on out-of-fold metric deltas; report effect size ± CI rather than raw p-values alone.
- **Multi-Dataset Suite Aggregation:** **Friedman test** + **Nemenyi post-hoc Critical Difference (CD) diagram** (Demšar 2006) alongside **TabArena-style Elo / Bradley-Terry win-rate** and mean normalized error.
- **Timing Discipline:** Discard warmup iterations; report median across repeats (`repeats >= 3` for standard runs, `>= 10k` single-row inference queries). Always record the determinism cost ratio `T_det / T_nondet`.

### 7.2 Hardware PMU (`perf stat`) & Memory Profiling
`arborsum-bench/src/perf.rs` runs a two-pass PMU protocol (avoiding >4 programmable counters per pass to prevent multiplexing):
1. **Pass 1 (Compute & Branch):** `cycles`, `instructions` ($\to$ IPC), `branch-instructions`, `branch-misses` ($\to$ branch miss rate).
2. **Pass 2 (Memory Hierarchy):** `L1-dcache-loads`, `L1-dcache-load-misses`, `l2_rqsts.references`/`miss` (where supported), `LLC-loads`, `LLC-load-misses`, `dTLB-load-misses`.
3. **Roofline & Memory Accounting:** Compare effective histogram/partition bandwidth against STREAM Triad on the same core mask. Log isolated `VmHWM` peak RSS, `QuantizedDataset` resident bytes, `actual_peak_rss / estimate_training_bytes`, and `CountingAllocator` zero-alloc verification.
4. **Environment Manifest:** Every benchmark report embeds `RunEnvironment` (git SHA, `rustc`, SIMD flags, CPU model, online vs. L3-coherent CPUs, RAM, kernel, governor, SMT state, and exact rival library versions).

---

## 8. Future GPU Benchmark Harness (`v0.6+`)

When `arborsum-gpu-cubecl` (and optional `arborsum-gpu-cuda`) land in Phase 4, extend `arborsum-bench` with a `bench-gpu` subcommand:
- **Workloads:** Tier 2/3 datasets (HIGGS, Epsilon, CoverType, Bosch, Airline `10M`) plus synthetic wide/tall/deep stress matrices.
- **Baselines:** XGBoost `device="cuda"` (`tree_method="hist"`), CatBoost `task_type="GPU"`, LightGBM `device="cuda"`, RAPIDS cuML FIL (inference), and `GPUTreeSHAP`.
- **Two Timing Modes:** (1) **Device-resident** (measures pure kernel + smem/L2 efficiency) and (2) **End-to-end** (includes host-to-device ELLPACK upload and device-to-host model/prediction readback to establish the exact CPU-vs-GPU crossover point).
- **Hardware Telemetry:** Record GPU model, VRAM peak usage, achieved memory bandwidth vs. peak HBM/GDDR bandwidth, SM occupancy, and bit-exact repeatability across repeated GPU runs.

---

## Related Documents

- [**Benchmarks & Hardware Provenance**](../BENCHMARKS.md) — Hardware-separated `v0.3.0` Linux AVX2 rival & Windows AVX-512 `bench-complex` summary.
- [**Ecosystem Coverage & Competitive Capability Matrix**](ecosystem-coverage.md) — Current `v0.3.0` baseline across all 7 domains.
- [**Phased Roadmap & Future GPU Architecture**](roadmap.md) — Completed `v0.3` scope and prioritized `v0.4+` acceptance gates.
- [**Reproducibility Manifest**](../verification/reproducibility-manifest.md) — Verified `v0.3` `--release` benchmark tables and reproduction commands.
- [**Verification & Differential Oracle Architecture**](architecture/verification-and-oracles.md) — Unit/property/Miri/oracle testing layers.
