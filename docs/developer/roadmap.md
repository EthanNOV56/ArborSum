# ArborSum Phased Roadmap & Future GPU Architecture

This roadmap charts ArborSum's progression from unified **`v0.3.0`** toward its target bar: **the most complete, accurate, fastest, and most ergonomic general-purpose tree-model foundation in Rust, with portable and datacenter GPU backend support**.

Every item respects the engineering invariants in [`AGENTS.md`](../../AGENTS.md):
- **Acyclic layers:** `arborsum-core` (L0) $\to$ `arborsum-gbdt` / `arborsum-forest` / `arborsum-shap` (L1) $\to$ `arborsum` (L2) $\to$ `arborsum-bench` (dev).
- **Zero heavy core dependencies:** `arborsum-core` remains pure Rust with zero C/C++ FFI and no mandatory `serde`, `arrow`, `polars`, `cubecl`, `wgpu`, or `cudarc` dependencies.
- **Strict domain-neutral & strong-typed Rust purity:** ArborSum implements general-purpose tree models, tree interpretability, and zero-overhead extensible substrates only. Specialized domain estimators stay in downstream crates built atop ArborSum's public traits, and stringly-typed foreign parameter parsers (`#23` `from_lightgbm_params`, permanently closed/rejected) are excluded to protect strongly typed Rust configuration safety.
- **Verification discipline:** Every new Tier-A hot path, SIMD, `unsafe`, or GPU kernel ships with an independent safe scalar oracle (`0`-ULP differential tests), Miri/ASan gates where applicable, `CountingAllocator` zero-allocation proofs for hot loops, and reproducible `--release` `1T`/`NT` benchmarks.

---

## Release Overview

| Phase | Target | Status | Theme & Headline Deliverables |
| :---: | :---: | :---: | :--- |
| **Unified `v0.3`** | `v0.3.0` | **Completed** | **MSRV `1.89`, LinearSpan `0.1.6`, Runtime AVX-512, Cached Pool + Optional Rayon, Oblivious & Vector-Leaf IR, Domain-Neutral Multi-Channel Forest Substrates & Multi-Output SHAP:** Runtime-dispatched `x86_64` AVX-512 (`kernels::math`, `simd_avx512` + finite validation, `vpcompressd` partition, `vector_hist` `K_TILE = 4` + general $C$-channel SIMD histograms & sufficient-stat accumulators, `forest_hist`, `shap_simd` with `avx512vpopcntdq`, `16x f32` `predict_avx512` + ZMM `16×16` transpose, zero masked stores), `#26` cached/reusable `ThreadPool` + unified `would_parallelize_*` crossovers + optional `feature = "rayon"` backend, `CompiledPredictPlan` (`OnceLock`, `32 MiB` cap), Top-3 L1d transpose, `B=1` 4-tree pipeline, Oblivious fused `Softmax`, portable CPUID/sysfs `CpuTopology`, L2 row-tiled `ColWise`, ping-pong `DoubleIndexBuf`, `ObliviousTree` (`D <= 16`), cold `FlatTree::leaf_values` slab, homogeneous `TreeEnsemble`, `.arbor`/JSON v3, `predict_leaf_matrix*` & `predict_block_with_range*`, `Gamma`/`MultiRmse`/`MultiQuantile`/`NormalNll`, `with_train_rows`, `fit_continue`, `#19` custom substrate, `SplitStrategy::Exact` ExtraTrees, `#21`/`#27` domain-neutral L0/L1 substrates (27A quantized decoders/partition/sufficient-stats + 27B `MultiChannelCustomForestBuilder`/`LeafValueEstimator`, `NodeRelabeler`, `HistogramCustomForestBuilder`, `SamplingStrategy`, `KernelWeightsWorkspace`, CSR `weighted_quantiles_into`), multi-output/oblivious TreeSHAP + reusable interaction workspaces, and `bench-complex` S1–S10 with Host-Load Pre-Flight Gate |
| **Phase 2** | `v0.4` | **Next** | **Ergonomics, Extended Objectives/Metrics, Ordered CTR & `aarch64` NEON:** Built-in `cv()`, `refit` leaf decay, multi-`EvalSet`, `Fair`/`Focal`/`Expectile` objectives, `PrAuc`/`R2`/`F1`/`MCC`/`Brier` metrics, `MVS` / `colsample_bylevel` / `subsample_freq` / GBDT `extra_trees`, `cover`/`total_gain` & OOB permutation MDA / Nembrini corrected MDI, interventional SHAP link transforms, single-pass Quadrature SHAP interactions, ordered categorical target statistics (CTR), `linear_tree` ridge leaves, `aarch64` NEON SIMD |
| **Phase 3** | `v0.5` | **Planned** | **Fast Serving, Oblique/Extended Forests & Universal Interop:** v-QuickScorer bitvector + cache-oblivious vEB deep-tree inference, Extended Isolation Forest (EIF) & SPORF sparse oblique splits, `MAE`/`Poisson` general forest criteria, XGBoost UBJ, ONNX `TreeEnsemble` v5, Treelite IR, optional L2 `serde`/Arrow/Polars/`ndarray`/mmap adapters |
| **Phase 4** | `v0.6` | **Planned** | **L0 GPU-Readiness & Portable CubeCL / CUDA Backend:** Zero-dep L0 `HistogramBackend` trait, `FixedHistBin` (`i64`) + `GradientQuantizer` scalar oracle, ELLPACK bit-packed byte export, `#[repr(C)]` flat IR guarantees, `arborsum-gpu-cubecl` (CUDA/ROCm/Metal/Vulkan) + optional `arborsum-gpu-cuda` (`cudarc` + PTX) |
| **Phase 5** | `v1.0` | **Planned** | **Foundation Maturity & Ecosystem Completeness:** Runtime resource guards (`timeout`, Linux cgroup `memory_limit`), quantized `int8`/`int16` CPU histograms, external-memory paged training, AVX-512 & WASM SIMD128, GPU TreeSHAP & FIL-style GPU inference, API stability guarantee |

---

## Completed Scope: Unified `v0.3.0`

All Unified `v0.3.0` deliverables (Waves C1–C4, `#19`/`#20`/`#21`/`#22`/`#24`/`#25`/`#26`, pure domain-neutral `#27` Substrates 27A/27B, LinearSpan `0.1.6`, MSRV `1.89`, and Roofline Waves 1–6D) have landed on `master` and passed all CI (default and `--features arborsum/rayon`, `0` warnings across `clippy`/`doc`/`+1.89`), 3-mode Miri strict provenance (`miri`, `miri-avx2`, `miri-avx512` with `+avx512vpopcntdq`, `0` UB), independent public-API & multi-channel oracles, and quiet-host `--release` `bench-complex` S1–S10 & cross-ecosystem rival gates:

- [x] **Cached/Reusable `ThreadPool`, Unified Crossovers & Optional `rayon` Backend (`#26`):** `Arc<PoolRuntime>`-backed `Clone` `ThreadPool` with bounded 8-way process-wide cache (`cached`, `from_config_cached`, `from_config_with_backend`, `resolve_effective_threads`, `clear_cache`), zero-alloc warm lookups (`CpuTopology::get()`), unified `would_parallelize_*` small-work crossovers across L0/L1, and strictly opt-in `feature = "rayon"` (`ParallelBackend::Rayon`, disjoint-`tid` recursive binary slot-token splitting safe under nested `rayon::par_iter` cross-fitting; `linearspan-core/rayon` never enabled).
- [x] **Runtime-Dispatched AVX-512 & L1d-Tiled L0 SIMD (`#25`, Waves 1–6D):** `KernelBackend::Avx512` / `is_avx512_available()` / `is_partition_avx512_available()`, AVX-512 STLF-clean `vpcompressd` partitioning, ZMM `16×16` `f32` transpose + pure-`cm_buf` gather & zero-transpose `ColMajor` inference + SMT-aware tiling gates, AVX2/AVX-512 parallel earliest-index finite validation, `K_TILE = 4` `16 KiB` L1d-tiled `vector_hist`, self-contained `kernels::math` (`<= 1.0 ULP` vs 106-bit double-double oracle), `simd_avx512` `8x f64` split-scan, isolated L0 `vector_hist` (incl. cell-outer missing-value scan), `forest_hist`, `shap_simd` (`avx512vpopcntdq`), `16x f32` `predict_avx512` with zero `_mm512_mask_storeu_{pd,epi32}` store-forwarding hazards, `CompiledPredictPlan` (`OnceLock`, `32 MiB` cap), Top-3 L1d transpose, `B=1` 4-tree pipeline, Oblivious fused `Softmax`, portable CPUID/sysfs `CpuTopology`, L2 row-tiled `ColWise`, ping-pong `DoubleIndexBuf`, `LambdaRank` multi-query SIMD, `KernelWeightsWorkspace`, reusable TreeSHAP interaction workspaces, and `bench-complex` S1–S10 with mandatory Host-Load Pre-Flight Gate.
- [x] **Domain-Neutral `#27` Extensible Substrates (Substrates 27A & 27B, `#21`/`#27`):**
  - **27A (`arborsum-core` L0):** General $C$-channel `f64` SIMD histograms (`ChannelSample`, unmasked width-decomposed AVX2/AVX-512, adaptive `16 KiB` L1d channel tiling, per-channel `2^20` cancellation guard across unbundled & EFB columns), safe zero-alloc quantized column views/decoders (`FeatureColumn::{as_dense_u8, as_dense_u16, decode_rows_into}`, `QuantizedDataset::decode_feature_rows_into`), standalone index-slice partition helpers (`count_split_indices`, `partition_indices_into`), and SIMD indexed sufficient-statistic accumulators (`SufficientStatsF64`, `SplitSufficientStatsF64`, `accumulate_indexed_sums_f64`, `accumulate_split_stats_f64`, `accumulate_leaf_stats_by_id_f64`).
  - **27B (`arborsum-forest` L1 `#![forbid(unsafe_code)]` & `arborsum` L2):** `MultiChannelNodeRelabeler` (fail-closed `IS_NODE_INVARIANT = false`), `WeightedTargetsRelabeler`, `MultiChannelHistogramSplitRule`, `LeafValueEstimator`, `IdentityLeafMeanEstimator`, `MultiChannelCustomForestBuilder`, `MultiChannelCustomForestWorkspace::build_trees_zero_alloc`, and `FittedMultiChannelCustomForest` emitting scalar (`dim == 1`) or cold vector-leaf (`dim >= 2`) `TreeEnsemble`s with guarded sibling subtraction, honest $I_1$/$I_2$ pruning, `0`-ULP vector OOB, and multi-output TreeSHAP compatibility.

- [x] **L0 Oblivious & Vector-Leaf IR, Predict & v3 Codecs (Waves C1a–C1c):** `ObliviousTree` (32B `ObliviousSplit`, MSB-first, `depth <= 16`, `ObliviousLeafStat`), cold `FlatTree::leaf_values` slab (`TreeNode` 32B unchanged), homogeneous `TreeEnsemble` (`EnsembleTrees`, `flat_trees()`, `oblivious_trees()`, `tree_storage()`, `trees_per_iteration()`), `QuantizedDataset::build_subset`, branchless scalar/AVX2 oblivious & vector-leaf prediction, `predict_leaf_matrix*`, `predict_block_with_range*`, and `.arbor`/JSON v3 codecs (v1/v2 backward-compatible decode).
- [x] **L1 GBDT `Oblivious` & `VectorLeaf` Training, New Objectives & Custom Substrate (Waves C2a–C2b & C4-perf):** Fully parallelized `VectorFlatState` and unused-slot multi-stripe `Oblivious` Vector-Leaf trainers, `Gamma` (`y <= 0` fail-closed), `MultiRmse`, `MultiQuantile`, `NormalNll`, `FitOptions::with_train_rows`, `GbdtBooster::fit_continue`, `Objective::validate_config`, reusable `ObjectiveScratch` / `EvalScratch` / `LeafRenewalContext`, `row_indices` in `TrainingTargets`/`EvalTargets`, and `#19` fail-closed `EvalSet` metric guard.
- [x] **L1 Forest Exact ExtraTrees & `#21` Extensible Forest Substrates (Wave C3):** `SplitStrategy::Exact` for `ExtraTreesRegressor`/`ExtraTreesClassifier`, `NodeRelabeler` + `IdentityRelabeler` + `&Ctx`, `HistogramSplitRule` / `HistogramCustomForestBuilder`, `SamplingStrategy` (bootstrap, subsample, stratified, clustered, paired half-sample `paired_group_size`) + `TreeGroupProvenance`, and `SparseKernelWeights::weighted_quantiles_into`.
- [x] **L1 TreeSHAP Multi-Output & Oblivious Support (Wave C1d):** Native multi-output vector-leaf and symmetric `ObliviousTree` TreeSHAP (`Linear`, `PathDependent`, `Interventional`, pairwise interactions) with exact `0.5 / 0.5` zero-cover empty symmetric cell soundness.
- [x] **Permanent Design Decision (`#23` Closed):** Rejected `from_lightgbm_params` string-map configuration parsing to preserve ArborSum's strongly typed Rust config builders and zero-ambiguity validation.

---

## Phase 2 (`v0.4`): Core Ergonomics, Ordered CTR, Extended SHAP & `aarch64` NEON

| Priority | Item | Target Crate(s) | Rival Reference | Acceptance & Verification Gate |
| :---: | :--- | :--- | :--- | :--- |
| **P0** | **Built-in Cross-Validation (`cv`), `refit` Leaf Decay, & Multi-`EvalSet`** | `arborsum-gbdt`, `arborsum` | XGBoost/LightGBM/CatBoost `cv()`, LightGBM `refit` | Zero data/group leakage verified by unit tests; deterministic fold indices; reuses single `QuantizedDataset` without re-binning per fold (`with_train_rows`); `CountingAllocator` zero hot-loop allocs. |
| **P0** | **Additional Scalar Objectives & Metrics:** `Fair`, `Focal`, `Expectile`, continuous `CrossEntropy`; metrics `PrAuc`, `R2`, `F1`, `BalancedAccuracy`, `Mcc`, `BrierScore`, `Map` | `arborsum-gbdt` | XGBoost, LightGBM, CatBoost | Analytical gradient/hessian finite-difference checks (`<= 1e-7`); cross-ecosystem convergence parity (`±1%`); NaN/overflow boundary tests. |
| **P1** | **MVS Sampling, `colsample_bylevel`, `subsample_freq`, & GBDT `extra_trees`** | `arborsum-gbdt` | CatBoost (`MVS`), LightGBM (`extra_trees`, `bagging_freq`), XGBoost (`colsample_bylevel`) | `0`-ULP `1T == NT` determinism under `deterministic = true`; variance/accuracy benchmark vs. uniform & GOSS on Tier 1/2 datasets. |
| **P1** | **Expanded Tree-Intrinsic Feature Importance & Diagnostics:** `cover`, `total_cover`, `total_gain`, forest OOB permutation MDA, Nembrini corrected MDI, Saabas $O(TD)$ path deltas, & optional tree-recursion PDP ($O(TL)$ cover traversal) | `arborsum-gbdt`, `arborsum-forest`, `arborsum-shap` | XGBoost, CatBoost, Ranger, Perpetual, `shap` | Exact identity checks (`sum(gain) == total_gain`, Saabas path sum equals `f(x) - f_0` to `<= 1e-12`, unbiased null-noise Nembrini MDI $\approx 0$); model-agnostic ICE and post-hoc calibration wrappers stay downstream. |
| **P1** | **Interventional SHAP Non-Linear Link Transforms (`probability`, `log_loss`, `squared_loss`) & Single-Pass Quadrature SHAP Interactions** ($O(T L D^2)$) | `arborsum-shap` | Upstream `shap` (`model_output`, `quadrature_tree_shap.h`) | Efficiency ($\sum_i \phi_i + \phi_0 = g(f(x))$ to `<= 1e-12`), brute-force $2^p$ parity (`<= 1e-11`), and faster deep-tree interaction runtime on `D >= 8`. |
| **P1** | **Ordered Categorical Target Statistics (CTR), Greedy Combinations & Optional L2 String-Dictionary Encoding** | `arborsum-core`, `arborsum-gbdt`, `arborsum` | CatBoost (Online Ordered CTR & greedy combinations) | Zero target leakage verified via permutation-prefix invariant test; L0 `arborsum-core` remains strictly integer `u32` category IDs while any optional string-dictionary encoder lives in L2 `arborsum`; measurable AUC/LogLoss improvement on high-cardinality benchmarks. |
| **P1** | **`aarch64` NEON SIMD Kernels** (partition, histogram accumulate/merge/subtract, split scan) | `arborsum-core` | LightGBM, CatBoost, YDF Highway | `0`-ULP equivalence against safe scalar oracles on all tail/unaligned lengths; Miri/QEMU or native ARM64 CI pass; `--release` A/B speedup measured before merging `unsafe`. |
| **P2** | **Piecewise-Linear Trees (`linear_tree`), 3-Way Missing Branches, & Tree-Structure / Monotonicity Constraints** (`force_children_to_bound_parent`, `monotone_constraints_method`, feature-cost regularization / CEGB) | `arborsum-gbdt`, `arborsum-core` | LightGBM (`linear_tree`, CEGB), Forust/Perpetual | Ridge leaf solver verified against exact normal equations; strict monotonicity & parent-bounding invariants property-tested across random inputs. |

---

## Phase 3 (`v0.5`): Fast Serving, Oblique/Extended Forests & Universal Interop

Focus: Elevate `arborsum-core` serving/interop to drop-in deployment parity with YDF, Treelite, and ONNX, and add general oblique/extended forest algorithms.

| Priority | Item | Target Crate(s) | Rival Reference | Acceptance & Verification Gate |
| :---: | :--- | :--- | :--- | :--- |
| **P0** | **v-QuickScorer Bitvector Batch Inference** ($\le 64$ leaves/tree) **+ Cache-Oblivious vEB Layout** ($> 64$ leaves/tree) | `arborsum-core` | YDF (`QuickScorerExtended`), v-QuickScorer, cuML FIL | Auto-dispatched by model geometry & batch size; `0`-ULP parity vs. `FlatTree` scalar oracle across `f32`/`f64`, categoricals, and `NaN`; `--release` throughput gains verified across `B ∈ {1, 32, 100k}` with `perf stat` branch-miss/LLC-miss deltas. |
| **P0** | **Universal Interop Codecs:** **XGBoost UBJ** (binary JSON), **ONNX `ai.onnx.ml::TreeEnsemble` (opset 5)** export/import, & **Treelite IR** JSON/binary | `arborsum-core`, `arborsum-gbdt` | XGBoost UBJ, ONNX ML opset 5, Treelite | Pure-Rust zero-FFI codecs; differential inference parity `<= 1e-12` (`f64`) / `<= 1e-5` (`f32`) against live XGBoost, ONNX Runtime, and Treelite GTIL; anti-OOM fuzz/corruption tests. |
| **P1** | **Sparse Oblique Splits (SPORF), Extended Isolation Forest (EIF), & Additional General Forest Criteria** (`MAE`, `Poisson`) | `arborsum-core`, `arborsum-forest` | YDF (`SPORF`), Hariri et al. (EIF), sklearn/Ranger | Compact CSR `(feature_idx, weight)` oblique split slab in `FlatTree`; standard `IsolationForest` equals EIF at extension level `0`; eliminates axis-aligned ghost artifacts on synthetic ring/diagonal anomaly benchmarks. |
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
| **`rust-gpu`** | Vulkan SPIR-V | Rust shaders | Nightly `rustc` lock-in conflicts with MSRV `1.89` | **Not adopted** |

### Solving GPU Determinism & Portable Atomics Simultaneously: Fixed-Point Gradient Quantization

Floating-point `atomicAdd` is non-associative (breaking determinism under warp scheduling), and Apple Metal / WGSL / consumer GPUs either lack or severely throttle `f64` atomics. ArborSum adopts **XGBoost-style fixed-point integer gradient quantization**:

1. Per iteration, compute scale factors from $\max_i |g_i|$ and $\max_i |h_i|$.
2. Quantize $(g_i, h_i)$ into fixed-point signed integers (`i64` on CUDA/ROCm/CubeCL-native, or split `u32` hi/lo carry on 32-bit-only backends).
3. Accumulate node histograms via **associative integer `atomicAdd`** in SM shared memory (privatized when `total_bins` fits in 48–228 KiB smem, tiled otherwise).
4. Perform parent-minus-child histogram subtraction in exact integer arithmetic (zero cancellation drift), then dequantize to `f64` before split-gain evaluation.

This design delivers **bit-exact GPU determinism**, **full hardware throughput across vendors**, and **exact `0`-ULP CPU-vs-GPU verification** against a pure-Rust L0 scalar fixed-point oracle.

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
| **P0** | **L0 `#[repr(C)]` `Zeroable` Layouts & ELLPACK Byte Export** (`EllpackLayout` + `RowMajorMultiValBin::as_raw_bytes`) | `arborsum-core` | XGBoost ELLPACK | Zero regression on CPU benchmarks; bit-identical bin offsets between CPU `RowMajorMultiValBin` and ELLPACK descriptor; Miri clean. |
| **P0** | **L0 `FixedHistBin` (`i64`) & `GradientQuantizer` Scalar Oracle** | `arborsum-core` | XGBoost `GradientQuantiser` | Exact scalar reference + property tests verifying associative add/subtract invariance and bounded quantization error vs. `f64` histograms. |
| **P0** | **Coarse Level-Granular `HistogramBackend` Trait + `CpuBackend`** | `arborsum-core`, `arborsum-gbdt` | XGBoost/LightGBM CUDA device-resident loops | Zero host-device ping-pong per level; zero virtual dispatch inside inner loops; `0`-ULP parity between `CpuBackend` and pre-refactor CPU path. |
| **P0** | **`arborsum-gpu-cubecl` Training Backend** (ELLPACK fixed-point smem histogram, level-wise/oblivious split find, device radix partition, on-device prediction update) | `arborsum-gpu-cubecl` | XGBoost `gpu_hist`, CatBoost CUDA | `0`-ULP bit-exact match against `arborsum-core`'s CPU `FixedHistBin` oracle on Tier 1/2 datasets; repeatable bit-exact GPU runs; measured speedup on HIGGS/Epsilon/CoverType. |
| **P1** | **Optional `arborsum-gpu-cuda` Backend** (`cudarc` + PTX + optional multi-GPU NCCL `AllReduce` over compact node histograms) | `arborsum-gpu-cuda` | XGBoost CUDA + NCCL | Justified only if profiling shows a measurable gap vs. `arborsum-gpu-cubecl` on NVIDIA datacenter GPUs; identical `0`-ULP fixed-point oracle gate. |

---

## Phase 5 (`v1.0`): Foundation Maturity & Ecosystem Completeness

Focus: Production-scale resource bounds, extreme-scale memory/bandwidth optimization, GPU inference/SHAP, and public API stabilization.

| Priority | Item | Target Crate(s) | Rival Reference | Acceptance & Verification Gate |
| :---: | :--- | :--- | :--- | :--- |
| **P1** | **Runtime Resource Guards** (`timeout`, Linux cgroup v1/v2 `memory_limit`) | `arborsum-gbdt`, `arborsum` | Perpetual (`timeout`, `memory_limit`), CatBoost (`used_ram_limit`) | Hard memory/time bounds honored cleanly via structured `ArborError` without silent truncation or OOM kills; opinionated AutoML/zero-tuning heuristics stay downstream. |
| **P1** | **Quantized `int8`/`int16` CPU Histograms** (stochastic rounding) & **WASM SIMD128** kernels | `arborsum-core`, `arborsum-gbdt` | LightGBM (`use_quantized_grad`), oneDAL | Opt-in mode; `0`-ULP scalar oracle parity for deterministic PRNG rounding; measured 1.5–3× histogram speedup on wide/tall workloads. |
| **P1** | **FIL-Style GPU Batch Inference & GPU TreeSHAP** (dense/sparse BFS `FlatTree` upload, warp-packed path Shapley) | `arborsum-gpu-*`, `arborsum-shap` | RAPIDS cuML FIL, `GPUTreeSHAP` | `<= 1e-12` (`f64`) / `<= 1e-5` (`f32`) parity vs. CPU inference and exact CPU TreeSHAP; end-to-end (H2D+compute+D2H) and device-resident throughput benchmarks. |
| **P2** | **External-Memory / Disk-Paged Quantized Training** | `arborsum-core`, `arborsum-gbdt` | XGBoost `ExtMemQuantileDMatrix` | Trains `10M+`-row datasets under strict RAM caps (`< 2 GiB` RSS) with bit-identical splits to in-memory `QuantizedDataset`. |

---

## Related Documents

- [**Ecosystem Coverage & Competitive Capability Matrix**](ecosystem-coverage.md) — Current `v0.3.0` ground-truth comparison across 7 domains.
- [**Benchmark & Numerical Parity Plan**](benchmark-plan.md) — Concrete datasets, stress tests, parity tolerances, and hardware PMU protocol for gating every phase above.
- [**Verification & Differential Oracle Architecture**](architecture/verification-and-oracles.md) — Testing hierarchy and Miri/oracle contracts.
