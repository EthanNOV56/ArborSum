# ArborSum Phased Roadmap & Future GPU Architecture

This roadmap charts ArborSum's progression from `v0.2.1` toward its target bar: **the most complete, accurate, fastest, and most ergonomic tree-model foundation in Rust, with portable and datacenter GPU backend support**.

Every item respects the engineering invariants in [`AGENTS.md`](../../AGENTS.md):
- **Acyclic layers:** `arborsum-core` (L0) $\to$ `arborsum-gbdt` / `arborsum-forest` / `arborsum-shap` (L1) $\to$ `arborsum` (L2) $\to$ `arborsum-bench` (dev).
- **Zero heavy core dependencies:** `arborsum-core` remains pure Rust with zero C/C++ FFI and no mandatory `serde`, `arrow`, `polars`, `cubecl`, `wgpu`, or `cudarc` dependencies.
- **Verification discipline:** Every new SIMD, `unsafe`, or GPU kernel ships with an exact safe scalar reference oracle (`0`-ULP differential tests), Miri/ASan gates where applicable, `CountingAllocator` zero-allocation proofs for hot loops, and reproducible `--release` benchmark numbers.

---

## Release Overview

| Phase | Target | Theme | Headline Deliverables |
| :---: | :---: | :--- | :--- |
| **Phase 1** | `v0.3` | **Core Ergonomics, Custom Substrate & High-Impact Gaps** | `fit_continue`/`refit`, `with_train_rows`, built-in `cv()`, ensemble `predict_leaf_matrix` & `staged_predict`, custom `Objective`/`Metric` substrate hardening (`validate_config`, fail-closed `EvalSet`, reusable scratch, `row_indices`), `Gamma`/`Fair`/`Focal`/`Expectile` objectives, `PrAuc`/`R2`/`F1`/`MCC`/`Brier` metrics, `MVS` & GBDT `extra_trees`, `cover`/`total_gain` & OOB permutation MDA, interventional SHAP link transforms, `aarch64` NEON SIMD |
| **Phase 2** | `v0.4` | **Oblivious Trees, Vector Leaves & Multi-Output Objectives** | `TreeGrowthPolicy::Oblivious`, multi-output vector-leaf trees, `MultiRMSE`/`MultiQuantile`/`NormalNLL`, ordered categorical target statistics (CTR), `linear_tree` ridge leaves, tree-structure & monotonicity constraints, single-pass Quadrature SHAP interactions |
| **Phase 3** | `v0.5` | **Extensible Custom Forest Primitives, Fast Serving & Universal Interop** | Extensible custom forest engine primitives (node-level `Relabeler` + `&Ctx`, `HistogramSplitRule`, clustered/stratified/paired `paired_group_size` subsampling, `SparseKernelWeights::weighted_quantiles_into` CSR weighted order-statistic utility), Extended Isolation Forest (EIF) & SPORF sparse oblique splits, Nembrini corrected MDI, v-QuickScorer bitvector + vEB deep-tree inference, XGBoost UBJ, ONNX `TreeEnsemble` v5, Treelite IR, optional L2 `serde`/Arrow adapters |
| **Phase 4** | `v0.6` | **L0 GPU-Readiness & Portable CubeCL / CUDA Backend** | Zero-dep L0 `HistogramBackend` trait, `FixedHistBin` (`i64`) + `GradientQuantizer` scalar oracle, ELLPACK bit-packed byte export, `#[repr(C)]` flat IR guarantees, `arborsum-gpu-cubecl` (CUDA/ROCm/Metal/Vulkan) + optional `arborsum-gpu-cuda` (`cudarc` + PTX) |
| **Phase 5** | `v1.0` | **Foundation Maturity & Ecosystem Completeness** | Runtime resource guards (`timeout`, Linux cgroup `memory_limit`), quantized `int8`/`int16` CPU histograms, external-memory paged training, AVX-512 & WASM SIMD128, GPU TreeSHAP & FIL-style GPU inference, API stability guarantee |

---

## Phase 1 (`v0.3`): Core Ergonomics & High-Impact Gaps

Focus: Close the highest-leverage everyday usability, objective/metric, and portability gaps without altering the L0 `FlatTree` IR.

| Priority | Item | Target Crate(s) | Rival Reference | Acceptance & Verification Gate |
| :---: | :--- | :--- | :--- | :--- |
| **P0** | **Continuation (`fit_continue` / `init_model`), `refit` Leaf Decay, & Multi-`EvalSet`** | `arborsum-gbdt` | LightGBM (`init_model`, `refit`), XGBoost (`xgb_model`) | Continued training (`50 + 50` rounds) matches `100`-round monolithic fit to `0`-ULP under `deterministic = true`; `CountingAllocator` zero hot-loop allocs. |
| **P0** | **Built-in Cross-Validation (`cv`)** (K-fold, stratified, query-grouped, time-series) | `arborsum-gbdt`, `arborsum` | XGBoost/LightGBM/CatBoost `cv()` | Zero data/group leakage verified by unit tests; deterministic fold indices; reuses single `QuantizedDataset` without re-binning per fold. |
| **P0** | **Ensemble `predict_leaf_matrix` & Non-Mutating `staged_predict` / `iteration_range`** | `arborsum-core`, `arborsum-gbdt` | XGBoost (`iteration_range`), LightGBM (`num_iteration`), sklearn (`apply`) | `0`-ULP parity between `predict_with_range(0..k)` and `truncate_trees(k)` + `predict()`; pool-free `*_seq_into` variant. |
| **P0** | **High-Value Scalar Objectives & Metrics:** `Gamma`, `Fair`, `Focal`, `Expectile`, continuous `CrossEntropy`; metrics `PrAuc`, `R2`, `F1`, `BalancedAccuracy`, `Mcc`, `BrierScore`, `GammaDeviance`, `Map` | `arborsum-gbdt` | XGBoost, LightGBM, CatBoost | Analytical gradient/hessian finite-difference checks (`<= 1e-7`); cross-ecosystem convergence parity (`±1%`) vs. LightGBM/XGBoost; NaN/overflow boundary tests. |
| **P0** | **Custom `Objective` / `Metric` Substrate Hardening:** `Objective::validate_config` (GOSS / mode / precision opt-out), fail-closed `EvalSet` metric check when `custom_objective.is_some()`, reusable `ObjectiveScratch` / `EvalScratch` buffers, `row_indices: Option<&[u32]>` in `TrainingTargets`/`EvalTargets` for zero-copy auxiliary columns under `with_train_rows`, and custom-objective `fit_continue` | `arborsum-gbdt` | LightGBM / XGBoost custom objective APIs | Zero-allocation custom stateful/sorting objectives under `CountingAllocator == 0`; fail-closed rejection of omitted `EvalSet` metric and incompatible boosting configs; `0`-ULP `fit_continue` and `1T == NT` parity; enables downstream domain losses (e.g., censored survival) with zero core coupling. |
| **P1** | **MVS Sampling, `colsample_bylevel`, `subsample_freq`, & GBDT `extra_trees`** | `arborsum-gbdt` | CatBoost (`MVS`), LightGBM (`extra_trees`, `bagging_freq`), XGBoost (`colsample_bylevel`) | `0`-ULP `1T == NT` determinism under `deterministic = true`; variance/accuracy benchmark vs. uniform & GOSS on Tier 1/2 datasets. |
| **P1** | **Expanded Tree-Intrinsic Feature Importance & Diagnostics:** `cover`, `total_cover`, `total_gain`, forest OOB permutation MDA, Saabas $O(TD)$ path deltas, & optional P2 tree-recursion PDP ($O(TL)$ cover traversal over `FlatTree`) | `arborsum-gbdt`, `arborsum-forest`, `arborsum-shap` | XGBoost, CatBoost, Perpetual, `shap` | Exact identity checks (`sum(gain) == total_gain`, Saabas path sum equals `f(x) - f_0` to `<= 1e-12`); model-agnostic ICE and validation permutation wrappers stay downstream. |
| **P1** | **Interventional SHAP Non-Linear Link Transforms** (`probability` / logistic, `log_loss`, `squared_loss`) | `arborsum-shap` | Upstream `shap` (`model_output="probability"`) | Efficiency check ($\sum_i \phi_i + \phi_0 = g(f(x))$ to `<= 1e-12`) and differential parity (`<= 1e-10`) against $2^p$ brute-force interventional coalition oracle. |
| **P1** | **`aarch64` NEON SIMD Kernels** (partition, histogram accumulate/merge/subtract, split scan) | `arborsum-core` | LightGBM, CatBoost, YDF Highway | `0`-ULP equivalence against safe scalar oracles on all tail/unaligned lengths; Miri/QEMU or native ARM64 CI pass; `--release` A/B speedup measured before merging `unsafe`. |

---

## Phase 2 (`v0.4`): Oblivious Trees, Multi-Output Vector Leaves & Multi-Output Objectives

Focus: Unlock symmetric oblivious trees, multi-output vector leaves (`MultiRMSE`, `MultiQuantile`, `NormalNLL`), high-cardinality categorical accuracy, and single-pass Quadrature SHAP interactions.

> **Architectural Boundary (`arborsum-gbdt`):** Domain-specific censored-target models (e.g., Cox / AFT survival losses and concordance metrics) and model-agnostic post-hoc calibration wrappers (e.g., split-conformal / CQR) stay in downstream crates built atop ArborSum's hardened `Objective` / `Metric` substrate (`v0.3`).

| Priority | Item | Target Crate(s) | Rival Reference | Acceptance & Verification Gate |
| :---: | :--- | :--- | :--- | :--- |
| **P0** | **Oblivious / Symmetric Trees (`TreeGrowthPolicy::Oblivious { depth }`)** | `arborsum-core`, `arborsum-gbdt` | CatBoost (`SymmetricTree`) | Dedicated compact `ObliviousTree` representation in `arborsum-core::tree::ir` (per-level split + $2^D$ leaves), branchless $O(D)$ bit-index CPU evaluator, `.arbor`/JSON v3 round-trip, `0`-ULP `1T == NT` determinism, and `>= 2×` inference speedup over depth-wise `FlatTree` at `D = 6..8`. |
| **P0** | **Multi-Output Vector-Leaf Trees** | `arborsum-core`, `arborsum-gbdt` | XGBoost (`multi_output_tree`), CatBoost (`MultiRMSE`) | Contiguous leaf-vector CSR slab in `FlatTree`; supports multi-target `MultiRMSE`, `MultiQuantile`, `NormalNLL`, and high-$K$ multiclass; `TreeShapExplainer` shares single tree traversal across all outputs. |
| **P0** | **Multi-Output Objectives (`MultiRMSE`, `MultiQuantile`, `NormalNLL`)** over Vector-Leaf IR | `arborsum-gbdt`, `arborsum` | CatBoost (`MultiRMSE`, `MultiQuantile`, `RMSEWithUncertainty`), XGBoost (`reg:normal`) | Pinball loss & NLL parity within `±1%` vs. CatBoost/XGBoost on standard tabular scalar/vector targets; exact finite-difference and multi-output TreeSHAP efficiency checks (`<= 1e-12`). |
| **P1** | **Ordered Categorical Target Statistics (CTR), Greedy Combinations & Optional L2 String-Dictionary Encoding** | `arborsum-core`, `arborsum-gbdt`, `arborsum` | CatBoost (Online Ordered CTR & greedy combinations) | Zero target leakage verified via permutation-prefix invariant test; L0 `arborsum-core` remains strictly integer `u32` category IDs while any optional string-dictionary encoder lives strictly in L2 `arborsum` or caller DataFrame adapters; measurable AUC/LogLoss improvement on high-cardinality benchmarks (Airline, Criteo). |
| **P1** | **Single-Pass Quadrature Pairwise SHAP Interactions** ($O(T L D^2)$) & Interventional Interactions | `arborsum-shap` | Upstream `shap` 2026 (`quadrature_tree_shap.h`) | Matches brute-force $2^p$ interaction oracle to `<= 1e-11`, satisfies $\sum_j \Phi_{i,j} = \phi_i$ to `<= 1e-12`, and beats path-dependent interaction runtime on `D >= 8`. |
| **P2** | **Piecewise-Linear Trees (`linear_tree`), 3-Way Missing Branches, & Tree-Structure / Monotonicity Constraints** (`force_children_to_bound_parent`, `monotone_constraints_method`, feature-cost regularization / CEGB) | `arborsum-gbdt`, `arborsum-core` | LightGBM (`linear_tree`, CEGB), Forust/Perpetual (3-way missing, parent bounding) | Ridge leaf solver verified against exact normal equations; strict monotonicity & parent-bounding invariants property-tested across random inputs. |

---

## Phase 3 (`v0.5`): Extensible Custom Forest Primitives, Fast Serving & Universal Interop

Focus: Make `arborsum-forest` a composable, zero-overhead **extensible custom forest engine substrate** and elevate `arborsum-core` serving/interop to drop-in deployment parity with YDF, Treelite, and ONNX.

> **Architectural Boundary (`arborsum-forest`):** ArborSum does **not** implement domain-specific estimators or specialized hypothesis-test split criteria (those belong in downstream domain crates). Instead, `arborsum-forest` exposes general, zero-overhead tree-engine primitives—building on `HonestConfig`, `ForestLeafMembership`, `SparseKernelWeights`, and `ExactSplitRule`—plus general tree algorithms (SPORF, Extended IForest, Nembrini corrected MDI, OOB permutation MDA).

| Priority | Item | Target Crate(s) | Rival Reference | Acceptance & Verification Gate |
| :---: | :--- | :--- | :--- | :--- |
| **P0** | **Node-Level `Relabeler` Hook & Generic Context (`&Ctx`)** | `arborsum-forest` | `grf` (`RelabelingStrategy`) | Enables per-parent-node target relabeling into pre-allocated arena buffers over arbitrary read-only multi-channel `&Ctx: Sync` payloads without restricting custom builders to a single `y: &[f64]` slice; enforces `IS_NODE_INVARIANT` subtraction gating, `CountingAllocator` zero hot-loop allocs, and `0`-ULP `1T == NT` determinism. |
| **P0** | **Histogram-Path Custom Split Primitive (`HistogramSplitRule` / `HistogramCustomForestBuilder`)** | `arborsum-forest`, `arborsum-core` | `grf` / `ranger` (extended to quantized histograms) | Extends statically dispatched custom split rules from exact-only (`ExactSplitRule`) to quantized histogram columns, unlocking EFB, SIMD, and future GPU acceleration for large-scale custom forests; verified via scalar oracle parity and zero dynamic dispatch in hot loops. |
| **P0** | **Clustered, Stratified & Paired Half-Sample (`paired_group_size`) Subsampling Primitives** | `arborsum-forest` | `grf` (clusters, `ci_group_size`), `ranger` (stratified) | Supports cluster-level sampling, stratified sampling, and paired tree-group provenance exposed alongside `ForestLeafMembership` for downstream grouped/paired forest consumers without re-implementing tree sampling or parallelism; verified for zero cluster overlap across honest $I_1$/$I_2$ splits, shared outer half-sample containment, and `0`-ULP `1T == NT` determinism. |
| **P1** | **CSR Weighted Order-Statistic Utility (`SparseKernelWeights::weighted_quantiles_into`)** | `arborsum-forest` | Weighted empirical CDF over CSR forest weights | Domain-neutral zero-alloc weighted quantile query directly over `SparseKernelWeights` CSR rows; verified against an exact rational/dense weighted order-statistic oracle across duplicate values, extreme weights, and `1.0 ± 2e-16` row sums with `0`-ULP `1T == NT == seq` parity. |
| **P0** | **v-QuickScorer Bitvector Batch Inference** ($\le 64$ leaves/tree) **+ Cache-Oblivious vEB Layout** ($> 64$ leaves/tree) | `arborsum-core` | YDF (`QuickScorerExtended`), v-QuickScorer, cuML FIL | Auto-dispatched by model geometry & batch size; `0`-ULP parity vs. `FlatTree` scalar oracle across `f32`/`f64`, categoricals, and `NaN`; `--release` throughput gains verified across `B ∈ {1, 32, 100k}` with `perf stat` branch-miss/LLC-miss deltas. |
| **P0** | **Universal Interop Codecs:** **XGBoost UBJ** (binary JSON), **ONNX `ai.onnx.ml::TreeEnsemble` (opset 5)** export/import, & **Treelite IR** JSON/binary | `arborsum-core`, `arborsum-gbdt` | XGBoost UBJ, ONNX ML opset 5, Treelite | Pure-Rust zero-FFI codecs; differential inference parity `<= 1e-12` (`f64`) / `<= 1e-5` (`f32`) against live XGBoost, ONNX Runtime, and Treelite GTIL; anti-OOM fuzz/corruption tests. |
| **P1** | **Sparse Oblique Splits (SPORF) & Extended Isolation Forest (EIF)** | `arborsum-core`, `arborsum-forest` | YDF (`SPORF`), Hariri et al. (EIF) | Compact CSR `(feature_idx, weight)` oblique split slab in `FlatTree`; standard `IsolationForest` equals EIF at extension level `0`; eliminates axis-aligned ghost artifacts on synthetic ring/diagonal anomaly benchmarks. |
| **P1** | **Nembrini Corrected Impurity Importance & Additional General Forest Criteria** (`MAE`, `Poisson`) | `arborsum-forest` | `ranger` (`IMP_GINI_CORRECTED`), sklearn (`absolute_error`, `poisson`) | Unbiased importance verified on null-noise high-cardinality synthetic test (noise feature mean importance $\approx 0$); zero extra dataset copy via virtual shadow permutation; specialized domain criteria stay downstream via `ExactSplitRule` / `HistogramSplitRule`. |
| **P1** | **Optional L2 Ecosystem Features:** `serde` feature flag, zero-copy `arrow` / `polars` / `ndarray` adapters, & `.arbor` zero-copy mmap loader | `arborsum` (L2 only) | Perpetual (`ColumnarMatrix`), CatBoost (`.cbm` zero-copy) | Strictly feature-gated in L2 `arborsum` (`--no-default-features` keeps zero heavy deps); `arborsum-core` dependency graph remains untouched. |

---

## Phase 4 (`v0.6`): Future GPU Backend Architecture & L0 Preparation

### Architectural Strategy: Why Hybrid `CubeCL` + Optional `cudarc`

Pure-Rust GPU compute presents a fundamental trade-off between **multi-vendor portability** (NVIDIA, AMD ROCm, Apple Metal, Vulkan) and **datacenter NVIDIA peak throughput**:

| Backend Option | Target Hardware | Strengths | Constraints | Role in ArborSum |
| :--- | :--- | :--- | :--- | :--- |
| **`CubeCL`** (Burn ecosystem) | CUDA, ROCm/HIP, Metal, Vulkan, WebGPU | Single-source Rust kernels (`#[cube]`), shared memory & plane/warp ops, autotuning, stable `rustc` | Fast-moving API; slight abstraction overhead vs. hand-tuned PTX | **Primary portable GPU backend** (`arborsum-gpu-cubecl`) |
| **`cudarc` + PTX/CUDA** | NVIDIA CUDA only | Maximum Hopper/Blackwell throughput, native `i64`/`f64` atomics, CUB radix sort, multi-GPU NCCL | Requires CUDA toolkit/driver; NVIDIA-only | **Optional peak-NVIDIA backend** (`arborsum-gpu-cuda`) |
| **`wgpu` (WGSL)** | Vulkan/Metal/DX12/WebGPU | Rock-solid portability incl. WASM | Core WGSL lacks `i64`/`f64` and `atomic<f32>` | **Deferred / WASM inference only** |
| **`rust-gpu`** | Vulkan SPIR-V | Rust shaders | Nightly `rustc` lock-in conflicts with MSRV `1.88` | **Not adopted** |

### Solving GPU Determinism & Portable Atomics Simultaneously: Fixed-Point Gradient Quantization

Floating-point `atomicAdd` is non-associative (breaking determinism under warp scheduling), and Apple Metal / WGSL / consumer GPUs either lack or severely throttle `f64` atomics. ArborSum adopts **XGBoost-style fixed-point integer gradient quantization**:

1. Per iteration, compute scale factors from $\max_i |g_i|$ and $\max_i |h_i|$.
2. Quantize $(g_i, h_i)$ into fixed-point signed integers (`i64` on CUDA/ROCm/CubeCL-native, or split `u32` hi/lo carry on 32-bit-only backends).
3. Accumulate node histograms via **associative integer `atomicAdd`** in SM shared memory (privatized when `total_bins` fits in 48–228 KiB smem, tiled otherwise).
4. Perform parent-minus-child histogram subtraction in exact integer arithmetic (zero cancellation drift!), then dequantize to `f64` before split-gain evaluation.

This single design delivers **bit-exact GPU determinism**, **full hardware throughput across vendors**, and **exact `0`-ULP CPU-vs-GPU verification** against a pure-Rust L0 scalar fixed-point oracle.

### Acyclic Workspace Topology (Preserving Zero-Heavy-Dep L0)

```text
L0       arborsum-core         (pure Rust, zero GPU deps; traits, #[repr(C)] Pod/Zeroable,
                                ELLPACK descriptor & raw-byte export, FixedHistBin +
                                GradientQuantizer scalar oracle, CpuBackend reference)
L1-GPU   arborsum-gpu-cubecl   (optional sibling crate: arborsum-core + cubecl)
         arborsum-gpu-cuda     (optional sibling crate: arborsum-core + cudarc)
L1-Algo  arborsum-gbdt / -forest / -shap  (coarse-grained dispatch over HistogramBackend)
L2       arborsum              (CPU default; optional `gpu-cubecl` / `gpu-cuda` features)
```

### Concrete L0 & GPU Deliverables

| Priority | Item | Target Crate(s) | Rival Reference | Acceptance & Verification Gate |
| :---: | :--- | :--- | :--- | :--- |
| **P0** | **L0 `#[repr(C)]` `Zeroable` Layouts & ELLPACK Byte Export** (`EllpackLayout` + `RowMajorMultiValBin::as_raw_bytes`) | `arborsum-core` | XGBoost ELLPACK | Zero regression on CPU M1–M7 benchmarks; bit-identical bin offsets between CPU `RowMajorMultiValBin` and ELLPACK descriptor; Miri clean. |
| **P0** | **L0 `FixedHistBin` (`i64`) & `GradientQuantizer` Scalar Oracle** | `arborsum-core` | XGBoost `GradientQuantiser` | Exact scalar reference + property tests verifying associative add/subtract invariance and bounded quantization error vs. `f64` histograms. |
| **P0** | **Coarse Level-Granular `HistogramBackend` Trait + `CpuBackend`** (anti-PCIe-bounce boundary: `upload_dataset`, `compute_gradients`, `build_level_histograms`, `subtract_histograms`, `find_best_splits`, `partition_level`, `update_predictions`) | `arborsum-core`, `arborsum-gbdt` | XGBoost/LightGBM CUDA device-resident loops | Zero host-device ping-pong per level; zero virtual dispatch inside inner loops; `0`-ULP parity between `CpuBackend` and pre-refactor CPU path. |
| **P0** | **`arborsum-gpu-cubecl` Training Backend** (ELLPACK fixed-point smem histogram, level-wise/oblivious split find, device radix partition, on-device prediction update) | `arborsum-gpu-cubecl` | XGBoost `gpu_hist`, CatBoost CUDA | `0`-ULP bit-exact match against `arborsum-core`'s CPU `FixedHistBin` oracle on Tier 1/2 datasets; repeatable bit-exact GPU runs; measured speedup on HIGGS/Epsilon/CoverType. |
| **P1** | **Optional `arborsum-gpu-cuda` Backend** (`cudarc` + PTX + optional multi-GPU NCCL `AllReduce` over compact node histograms) | `arborsum-gpu-cuda` | XGBoost CUDA + NCCL | Justified only if profiling shows a measurable gap vs. `arborsum-gpu-cubecl` on NVIDIA datacenter GPUs; identical `0`-ULP fixed-point oracle gate. |

---

## Phase 5 (`v1.0`): Foundation Maturity & Ecosystem Completeness

Focus: Production-scale resource bounds, extreme-scale memory/bandwidth optimization, GPU inference/SHAP, and public API stabilization.

| Priority | Item | Target Crate(s) | Rival Reference | Acceptance & Verification Gate |
| :---: | :--- | :--- | :--- | :--- |
| **P1** | **Runtime Resource Guards** (`timeout`, Linux cgroup v1/v2 `memory_limit`) | `arborsum-gbdt`, `arborsum` | Perpetual (`timeout`, `memory_limit`), CatBoost (`used_ram_limit`) | Hard memory/time bounds honored cleanly via structured `ArborError` without silent truncation or OOM kills; opinionated AutoML/zero-tuning heuristics stay downstream. |
| **P1** | **Quantized `int8`/`int16` CPU Histograms** (stochastic rounding) & **AVX-512 / WASM SIMD128** kernels | `arborsum-core`, `arborsum-gbdt` | LightGBM (`use_quantized_grad`), oneDAL | Opt-in mode; `0`-ULP scalar oracle parity for deterministic PRNG rounding; measured 1.5–3× histogram speedup on wide/tall workloads. |
| **P1** | **FIL-Style GPU Batch Inference & GPU TreeSHAP** (dense/sparse BFS `FlatTree` upload, warp-packed path SHapley) | `arborsum-gpu-*`, `arborsum-shap` | RAPIDS cuML FIL, `GPUTreeSHAP` | `<= 1e-12` (`f64`) / `<= 1e-5` (`f32`) parity vs. CPU inference and exact CPU TreeSHAP; end-to-end (H2D+compute+D2H) and device-resident throughput benchmarks. |
| **P2** | **External-Memory / Disk-Paged Quantized Training** | `arborsum-core`, `arborsum-gbdt` | XGBoost `ExtMemQuantileDMatrix` | Trains `10M+`-row datasets under strict RAM caps (`< 2 GiB` RSS) with bit-identical splits to in-memory `QuantizedDataset`. |

---

## Related Documents

- [**Ecosystem Coverage & Competitive Capability Matrix**](ecosystem-coverage.md) — Current `v0.2.1` ground-truth comparison across 7 domains.
- [**Benchmark & Numerical Parity Plan**](benchmark-plan.md) — Concrete datasets, stress tests, parity tolerances, and hardware PMU protocol for gating every phase above.
- [**Verification & Differential Oracle Architecture**](architecture/verification-and-oracles.md) — Testing hierarchy and Miri/oracle contracts.
