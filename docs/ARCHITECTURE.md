# ArborSum Architecture & Design Specification

**ArborSum** is a pure-Rust, CPU-first, zero-FFI tree-model suite targeting high throughput, numerical rigor, and predictable memory behavior.

> **Status (`v0.3.0`):** All Phase 1 and Phase 2 milestones (`M0`–`M7`), `v0.2.0`/`v0.2.1`, LinearSpan `0.1.6` + CPU inference/runtime optimization phases, Unified `v0.3` Waves C1–C4, `#24` closure, and `#25` runtime-dispatched AVX-512 & L1d-tiled SIMD upgrades are implemented and verified:
> - **L0 (`arborsum-core`):** Rust `2024` / MSRV `1.89` with `linearspan-core` / `linearspan-blas` `0.1.6`; portable 3-tier `CpuTopology` (Linux sysfs + `x86_64` CPUID SMT/L1d/L2 + fallback) and `DEFAULT_SPIN_ITERS = 32_768` three-phase adaptive-backoff `ThreadPool`; `DenseF32` zero-fault streaming reservoir; runtime-dispatched AVX-512 (`KernelBackend::Avx512`, `is_avx512_available()`) across self-contained L1d-tiled `kernels::math`, `simd_avx512`, `vector_hist`, `forest_hist`, `shap_simd` (`avx512vpopcntdq`), and `16x f32` `predict_avx512`; `CompiledPredictPlan` (`OnceLock`, `32 MiB` cap), Top-3 L1d transpose, `B=1` 4-tree pipeline, and Oblivious fused `Softmax`; compact symmetric `ObliviousTree` (`depth <= MAX_OBLIVIOUS_DEPTH = 16`), cold `FlatTree::leaf_values` slab (`TreeNode` exact 32 bytes), homogeneous `TreeEnsemble`, `16×16` batched `u32`-transpose `predict_leaf_matrix*`, `predict_block_with_range*`, zero-copy row-subset quantization (`QuantizedDataset::build_subset`), and `.arbor` v3 / RFC-8259 JSON v3 codecs with v1/v2 backward-compatible decode.
> - **L1 (`arborsum-gbdt`):** Symmetric `Oblivious` (with specialized `K`-output kernels) and `FlatTree` `VectorLeaf` trainers, unified 2-stripe/4-stripe `ColWise` accumulation (`1M` `l2` `690.5 ms`, `binary` `nondet` `867.3 ms < det`), cost-modeled `ParallelClassBatcher` for `SeparateTrees` multi-class (`48.5/47.7 ms` beating CatBoost), 16 built-in objectives (adding `Gamma`, `MultiRmse`, `MultiQuantile`, `NormalNll`) and 17 built-in metrics, `FitOptions::with_train_rows`, `GbdtBooster::fit_continue`, hardened custom `Objective`/`Metric` substrate (`validate_config`, `ObjectiveScratch`, `EvalScratch`, `LeafRenewalContext`, `row_indices`), and `#19` fail-closed `EvalSet` metric guard.
> - **L1 (`arborsum-forest`):** `SplitStrategy::Exact` for `ExtraTreesRegressor`/`ExtraTreesClassifier`, certified touched-class `x * ln(x)` caching for exact `Entropy`/`EntropyLn`, inline short-slice scalar class-weight accumulation in `impurity.rs`, and `#21` generic forest substrates (`NodeRelabeler`, `IdentityRelabeler`, `&Ctx`, `HistogramSplitRule`, `HistogramCustomForestBuilder`, `SamplingStrategy` with clustered/stratified/paired `paired_group_size` + `TreeGroupProvenance`, and `SparseKernelWeights::weighted_quantiles_into`).
> - **L1 (`arborsum-shap`):** Multi-output vector-leaf and symmetric `ObliviousTree` TreeSHAP (`Linear`, `PathDependent`, `Interventional`, pairwise interactions) with exact `0.5 / 0.5` zero-cover empty symmetric cell soundness, single-pass interaction decomposition, `u64` bitmask-batched `InterventionalTreeShapExplainer` (`10×–13×` speedup, `167.6×` vs `shap-cpp`), pre-flattened `LinearHotNode` + L1d row-tiling (`-27%` `linear-treeshap`), and 8-row branchless `from_background_cover` calibration (`3.05×`).

> **Navigate the 3-Pillar Documentation:** [Documentation Hub](README.md) · [User Guide](user-guide/README.md) · [Verification & Benchmarks](verification/README.md) · [Developer Reference](developer/README.md)

---

## 1. Scope & Layered Workspace Topology

ArborSum is organized as a strictly acyclic multi-crate Cargo workspace so downstream libraries can depend only on the algorithms they need without transitive dependency bloat:

```text
L0  crates/arborsum-core    Low-level parallel runtime, cache-aligned arenas, SIMD kernels,
                            polymorphic quantized dataset & EFB, streaming & subset quantization,
                            sample partitioner, FlatTree & ObliviousTree IR, vector-leaf slabs,
                            branchless CPU inference, leaf-matrix/range routing, v3 codecs
L1  crates/arborsum-gbdt    Histogram GBDT (LeafWise, DepthWise, Oblivious; SeparateTrees &
                            VectorLeaf; Gbdt/Rf/Dart), 16 objectives + custom substrate, 17 metrics,
                            f64 targets/GradHess, Fisher categoricals, GOSS, constraints,
                            with_train_rows, fit_continue, rtol early stopping, memory estimator
    crates/arborsum-forest  CART, Random Forest, ExtraTrees (Histogram/Exact), continuous Isolation
                            Forest, HonestConfig, ForestLeafMembership, SparseKernelWeights +
                            weighted_quantiles_into, ExactCustomForestBuilder, NodeRelabeler +
                            HistogramCustomForestBuilder, SamplingStrategy + TreeGroupProvenance
    crates/arborsum-shap    Exact Gauss-Legendre Linear, division-free Path-Dependent, pairwise
                            interaction, and Interventional TreeSHAP over greedy FlatTree and
                            symmetric ObliviousTree (scalar & multi-output vector-leaf)
L2  crates/arborsum         Facade crate re-exporting stable user-facing APIs
Dev crates/arborsum-bench   Native benchmark, Tier-A regression, and cross-ecosystem rival harness
                            (dev-only, publish = false)
```

### Dependency & Boundary Rules
- Only `arborsum-core` depends on [LinearSpan](https://github.com/EthanNOV56/LinearSpan) (`linearspan-core 0.1.6` and `linearspan-blas 0.1.6`). It uses `linearspan-core` for aligned storage and matrix views and `linearspan-blas` for vector operations and tile transposition; hot short-slice scalar class-weight accumulations in `arborsum-forest/src/impurity.rs` remain inline scalar loops to avoid cross-crate call overhead. These pure-Rust crates add no native BLAS, Rayon, or solver dependencies (see [ADR-001](developer/decisions/ADR-001-zero-dep-core-and-unsafe-isolation.md)).
- **Strict `unsafe` isolation:** Every L1 and L2 crate enforces `#![forbid(unsafe_code)]`. Inside `arborsum-core` (`#![deny(unsafe_code)]`), targeted `#[allow(unsafe_code)]` blocks are confined strictly to 13 audited low-level files (`arena/{scratch,zeroable}.rs`, `parallel/pool.rs`, `partition/simd_x86.rs`, `kernels/{simd_x86,simd_avx512,math,vector_hist,forest_hist,shap_simd}.rs`, and `tree/{mod,predict,predict_avx512}.rs`) with zero `_mm512_mask_storeu_{pd,epi32}` store-forwarding hazards under the five gates in [`AGENTS.md`](../AGENTS.md) §3 (verified by 3-mode Miri strict-provenance `miri` / `miri-avx2` / `miri-avx512`).
- **No bindings bloat:** Language bindings (Python, R, C-ABI) are intentionally out of scope for the core workspace.
- **General-purpose boundary:** ArborSum focuses strictly on general-purpose tree models and tree interpretability. Strongly typed Rust configuration structs are preserved (stringly-typed parameter parsers such as `from_lightgbm_params` are intentionally excluded). Domain-specific downstream estimators compose ArborSum's public `arborsum-core` and L1 substrates directly.

See [System Architecture Overview](developer/architecture/overview.md) and [Crate Specifications](developer/specifications/README.md) for complete module contracts.

---

## 2. `arborsum-core` Architecture

### 2.1 Ingestion & Polymorphic Quantized Storage
Tree training on CPU is frequently memory-bandwidth bound. `arborsum-core` separates external zero-copy ingestion views from compact 64-byte aligned quantized storage:

1. **Zero-Copy, Streaming & Row-Subset Inputs:**
   - Dense row-major (`RowMajorView`) and column-major (`ColMajorView` packed & strided) slice views over `f32` and `f64`, plus CSR sparse views (`CsrView` with `O(1)` relative `indptr[0]` row slicing), unified under `RowBlockView`.
   - **Two-Pass Streaming Row-Block Builder:** `StreamingRowBlockBuilder` estimates bin boundaries via adaptive dense (`DenseF32` zero-fault column buffers with tiled row-major transpose) and sparse Algorithm R reservoir sampling (`ReservoirSampler`), then `StreamingQuantizer` ingests row blocks directly into compressed 64-byte aligned columns without materializing a full dense `f64` matrix in RAM.
   - **Zero-Copy Row-Subset Quantization:** `QuantizedDataset::build_subset` quantizes an arbitrary caller-supplied row subset directly for fold/subset workflows without copying external feature matrices.
2. **Column-Major Polymorphic `FeatureColumn` Storage:**
   A single column-major representation serves column-parallel histogram building, column subsampling (`colsample_bytree` / `colsample_bynode`), sample partitioning, and Random Forest `mtry` feature sampling:
   - `Trivial` (constant 1-bin column, 0 payload bytes)
   - `DenseU4` (`<= 16` bins, 4-bit nibble packing, halves memory bandwidth)
   - `DenseU8` (`<= 256` bins, primary workhorse)
   - `DenseU16` (`max_bin > 255` high-resolution binning)
   - `SparseU8` / `SparseU16` (omitting `most_freq_bin` and reconstructing it via guarded subtraction)
   - **Exclusive Feature Bundling (EFB):** Deterministic greedy conflict-graph coloring (`build_efb_bundles`) merges mutually exclusive sparse features into single offset-encoded `FeatureBundle` columns with an explicit dense-bundle byte profitability guard (`dense_bytes <= 0.80 * unbundled_bytes`).
3. **Row-Major Fast Path (`RowMajorMultiValBin`):**
   - 64-byte aligned row-major table (`DenseU8`, `DenseU16`, `SparseU16`, `SparseU32`) with zero-copy `colsample_bytree` filtering selected automatically by `ParallelMode::Auto` when active execution groups fit within the L1 dTLB / per-core L2 working-set ceiling. See [ADR-002](developer/decisions/ADR-002-deterministic-histogram-and-efb-architecture.md).

### 2.2 Universal Flat & Symmetric Oblivious Tree IR (`arborsum-core::tree::ir`)
ArborSum models both greedy and symmetric oblivious trees — scalar and multi-output vector-leaf — inside a single homogeneous `TreeEnsemble`:

- **`TreeNode` (exact 32 bytes, unchanged) & Cold `FlatTree::leaf_values` Slab:** Scalar `FlatTree`s (`leaf_vector_dim == 1`) store leaf values inline inside `TreeNode` with `leaf_values == None`. Multi-output vector-leaf `FlatTree`s (`leaf_vector_dim >= 2`) store a cold 64-byte aligned `AlignedVec<f64, 64>` `leaf_values` slab indexed by `node.leaf_id() * leaf_vector_dim`, adding zero memory overhead to scalar tree traversal.
- **`ObliviousTree` (`0 <= depth <= MAX_OBLIVIOUS_DEPTH = 16`):** Stores `depth` compact 32-byte `ObliviousSplit` records (one split shared across every node at level `d`), a contiguous 64-byte aligned `leaf_values` table of length `(1 << depth) * leaf_vector_dim` indexed **MSB-first** (level `0` controls bit `depth - 1`, level `depth - 1` controls bit `0`), optional `ObliviousLeafStat` covers (`sample_count`, `sum_hess`), and optional `level_gains`.
- **Homogeneous `TreeEnsemble` (`EnsembleTrees`):** Stores either `EnsembleTrees::Flat(&[FlatTree])` or `EnsembleTrees::Oblivious(&[ObliviousTree])`, exposed via `flat_trees()`, `oblivious_trees()`, `tree_storage()`, and `trees_per_iteration()` (`1` for scalar or `VectorLeaf` ensembles; `num_outputs` for `SeparateTrees` multi-output ensembles).

### 2.3 Numerical Precision & Determinism Contract
- **Sample gradients & hessians:** Default `GradHessPrecision::F32` (`GradHess { grad: f32, hess: f32 }`, 8 bytes/sample) halves random-gather memory bandwidth on the AVX2 hot path; opt-in `GradHessPrecision::F64` (`GradHessF64 { grad: f64, hess: f64 }`, 16-byte aligned) preserves full double-precision gradients, extreme weights (`> f32::MAX`), and high-offset targets (`+1e13`) with zero double-allocation of inactive buffers.
- **Targets & weights:** Both `f32` and `f64` slices are accepted zero-copy through `FloatSlice` (`TargetSlice`, `WeightSlice`) with shift-invariant deterministic weighted means and scale-relative initialization.
- **Histogram accumulators, split gains, leaf weights, and score summation:** `f64` (`HistBin { sum_grad: f64, sum_hess: f64 }`, 16 bytes aligned to 16 bytes; 256 bins = 4 KiB, L1d-resident) paired with exact `u32` sample counts and a `2^20` magnitude cancellation guard (`SubtractionStatus::NeedsRecompute`) during histogram subtraction across both scalar `FlatTree`, `VectorFlatState`, and `ObliviousTree` builders.
- **Determinism:**
  - Fixed-thread-count runs are strictly deterministic by default.
  - Explicit `deterministic: true` enforces thread-count-independent reduction ordering (native single-pass 4-buffer AVX2 `ColWise` accumulation, fixed-size `deterministic_row_block_size` sequential block accumulation for `ForceRowWise`, and deterministic ascending stripe merges in `Oblivious` vector-leaf training) plus order-preserving parallel partitioning so `1T == NT` runs within each parallel mode produce `0`-ULP bit-identical models and predictions.

### 2.4 CPU Performance Architecture
1. **Custom Low-Overhead Adaptive-Backoff Barrier Thread Pool (`arborsum-core::parallel`):**
   - Portable 3-tier `CpuTopology` (Linux sysfs + `x86_64` CPUID SMT/L1d/L2 discovery + fallback) automatically excludes off-ring L3-less cores from default thread counts and drives first-principles SMT L1d/L2 tiling gates (`arborsum-gbdt` `ColWise`, `arborsum-core` `FlatTree` Top-3 & `ObliviousTree` L1d transpose).
   - Scoped, zero-allocation `ThreadPool` with **`DEFAULT_SPIN_ITERS = 32_768`**, three-phase adaptive backoff (spin → cooperative `yield_now` → park), 128-byte `CachePadded` per-worker `done_epoch` lines (eliminating shared `LOCK XADD` cache-line bouncing), and selective inline/pool dispatch.
2. **64-Byte Cache-Line Aligned Scratch Arenas (`arborsum-core::arena`):**
   - Zero heap allocations inside hot training loops via pre-allocated `HistogramPool`, ping-pong `DoubleIndexBuf`, `OrderedGradBuf`, `PerThreadScratch` (128-byte `CachePadded`), and `TrainingScratchArena`.
3. **Explicit Runtime-Dispatched AVX-512 / AVX2 Micro-Kernels & Branchless Inference (`arborsum-core::kernels`, `partition`, `tree`):**
   - Runtime ISA dispatch (`AVX-512` via `KernelBackend::Avx512` / `is_avx512_available()` → `AVX2` → `Scalar`) paired with independent safe scalar oracles verified to `0`-ULP bit identity across edge cases and 3-mode Miri strict provenance (`just miri`, `just miri-avx2`, `just miri-avx512` including `+avx512vpopcntdq`), with zero `_mm512_mask_storeu_{pd,epi32}` store-forwarding hazards.
   - Targeted training & math kernels: self-contained L1d-tiled (`256`-element) `kernels::math` (`exp_f64`, `ln_f64`, `ln_1p_f64`, `exp_clamped_scaled_f64_into`, `exp_shifted_f64_into`, `sigmoid_pair_f64_into`; `<= 1.0 ULP` vs 106-bit double-double oracle), 4-buffer/SMT-aware 2-buffer dense & 3-tier sparse histogram accumulation, L2 row-tiled multi-column `ColWise`, squared-guard AVX2 histogram subtraction, AVX-512 `8x f64` & AVX2 `4x f64` unconstrained numerical split scanning (`scan_unconstrained_numerical_split`), isolated L0 `vector_hist` (including cell-outer missing-value split scan) & `forest_hist` multiclass SIMD kernels, `LambdaRank` multi-query SIMD batching, 8-wide LUT-compress sample partitioning, and L0 `shap_simd` quadrature + runtime-gated `avx512vpopcntdq` / AVX2 `pshufb` interventional popcount.
   - Targeted inference kernels: eagerly cached read-only `CompiledPredictPlan` (`OnceLock<Option<Arc<CompiledPredictPlan>>>`, `32 MiB` cap), AVX-512 `16x f32` dual-chain `2×8` YMM-gather & AVX2 `FlatTree` / `ObliviousTree` evaluators, `FlatTree` Top-3 `64×P` L1d stack transpose, `B = 1` 4-tree software-pipelined traversal, `Oblivious` `VectorLeaf` 64-row L1d-fused `Softmax`, unlocked `16,384`-node `CompactNodeF32` + 16-way deep tails, node-proportional `flat_tree_min_simd_tile_rows`, native `f32` `ColMajor` 2D L1d-batched predict, parallel `16×16` in-register `u32`-transpose `predict_leaf_matrix*` (with Hybrid Top-6 `d > 6` routing), and non-mutating `predict_block_with_range*`.

---

## 3. Algorithms, Serialization & Interop

### 3.1 `arborsum-gbdt`
- **Tree Growth, Multi-Output Layouts & Boosting Modes:** Supports `TreeGrowthPolicy::{LeafWise, DepthWise, Oblivious { depth }}`, `MultiOutputStrategy::{SeparateTrees, VectorLeaf}`, and `BoostingType::{Gbdt, Rf, Dart(DartConfig)}`, with unified 2-stripe/4-stripe `ColWise` histogram accumulation, cost-modeled `ParallelClassBatcher` for barrier-bound `SeparateTrees` multi-class rounds (single barrier epoch + fused `K`-class score update), fully parallelized `VectorFlatState` (fused L1d-hot subtraction + split scan, parallel leaf renewal & score scatter) and unused-slot multi-stripe parallel `Oblivious` Vector-Leaf training (with specialized `K`-output kernels), LPT dynamic work-stealing, `O(1)` sparse/constant-leaf skips, `sub_depth < 32` cancellation-guarded histogram subtraction, and pre-flight memory estimation (`estimate_training_memory`, `estimate_training_bytes`, `estimate_quantized_training_memory`).
- **Built-in Objectives & Hardened Custom Substrate:** 16 built-in objectives — `L2`, `L1`, `Mape`, `Huber`, `Quantile`, `Poisson`, `Gamma`, `Tweedie`, `BinaryLogLoss`, `MulticlassSoftmax`, `MulticlassOva`, `LambdaRank`, `XeNdcg`, `MultiRmse`, `MultiQuantile`, and `NormalNll` — plus 17 built-in metrics and hardened custom `Objective` / `Metric` traits (`Objective::validate_config`, reusable `ObjectiveScratch` / `EvalScratch`, `LeafRenewalContext`, `row_indices` in `TrainingTargets`/`EvalTargets`, and `#19` fail-closed `EvalSet` metric guard when `custom_objective.is_some()`).
- **Continuation, Subsetting, Constraints & Sampling:** `FitOptions::with_train_rows`, `GbdtBooster::fit_continue`, missing-value (`NaN`) routing plus `{all finite} vs {NaN}` isolation, exact Fisher $O(K \log K)$ categorical partitioning with complement-aware raw-float bitset encoding, L1/L2/`max_delta_step`/`path_smooth`, monotone constraints (Newton and quantile-renewed), packed-`u64` whole-path interaction constraints, `O(N)` tie-immune GOSS, row/feature subsampling, `f32`/`f64` targets and weights, `init_score`, incremental `EvalSet` early stopping with optional `rtol`, zero-clone `into_ensemble()`, pool-free `*_seq_into` and range prediction, and split/gain feature importance.
- **Model Formats & Cross-Framework Interop:** Zero-dependency `.arbor` v3 binary (`ARBOR_FORMAT_VERSION = 3`, `GBDT_SECTION_VERSION = 3`, IEEE CRC-32 + checked anti-OOM pre-allocation) and strict pure-Rust RFC-8259 JSON v3 (`TREE_ENSEMBLE_JSON_VERSION = 3`, `GBDT_MODEL_JSON_VERSION = 3`), both backward-compatible with `v1` and `v2` payloads, plus bidirectional LightGBM v4 `.txt` / XGBoost v3.5.0 `.json` codecs (see [ADR-003](developer/decisions/ADR-003-zero-dep-interop-and-universal-tree-ir.md)).

### 3.2 `arborsum-forest`
- **CART, Random Forest & ExtraTrees:** `CartRegressor`, `CartClassifier`, `RandomForestRegressor`, `RandomForestClassifier`, `ExtraTreesRegressor`, and `ExtraTreesClassifier` all support both `SplitStrategy::Histogram` over `QuantizedDataset` and `SplitStrategy::Exact` (native 4-byte `f32` column storage, packed 8-byte `(f32, u32)` radix sort keys, selective presorting, `O(m)` exact ExtraTrees min/max random splits, and certified touched-class `x * ln(x)` caching for `Entropy`/`EntropyLn`), `f32`/`f64` targets and `GradHessPrecision::{F32, F64}`, `f64`-centered cancellation-free MSE, factored `Gini` / `Entropy` / `EntropyLn` (`K <= 4096`), inline short-slice scalar accumulation in `impurity.rs`, Fisher/Breiman and exact/equivariant multiclass categorical partitioning, `HonestConfig` disjoint $I_1$/$I_2$ subsampling & reverse post-order empty-leaf pruning, compact two-level CSR `ForestLeafMembership` & `SparseKernelWeights` (with zero-alloc `weighted_quantiles_into[_with_workspace]`), exact row-parallel `0`-ULP OOB scoring, subtraction-free `node_impurities()`, normalized MDI, `into_ensemble()`, and pool-free `*_seq_into` prediction.
- **Extensible Generic Forest Substrates (`#21`):**
  - `ExactCustomForestBuilder` + `ExactSplitRule` for statically dispatched exact numerical custom split rules.
  - `NodeRelabeler` (`IdentityRelabeler`) + generic `&Ctx: Sync` and `HistogramSplitRule` / `HistogramCustomForestBuilder` / `HistogramCustomForestWorkspace` / `FittedHistogramCustomForest` for statically dispatched quantized histogram custom forests.
  - `SamplingStrategy` (bootstrap, subsample, stratified, clustered, and paired half-sample `paired_group_size`) exposing `TreeGroupProvenance` alongside `ForestLeafMembership`.
- **Continuous Isolation Forest (`IsolationForest`):** Operates on raw `f64` subsample slices (`max_depth: Some(0..=64)`) to preserve extreme outlier gaps without quantization clipping, uses an exact 65-entry compile-time harmonic LUT + 5-term Euler-Maclaurin $c(n)$ normalizer, and emits standard `FlatTree`s for native inference and TreeSHAP explainability.

### 3.3 `arborsum-shap`
- **Universal `&TreeEnsemble` Explainability:** Explains both greedy `FlatTree` and symmetric `ObliviousTree` ensembles — scalar and multi-output vector-leaf — across ArborSum GBDT, CART/Random Forest/ExtraTrees/Isolation Forest, native `.arbor`/JSON v1–v3 models, and imported LightGBM `.txt` / XGBoost `.json` models.
- **Exact Algorithms:**
  - **Gauss-Legendre Linear TreeSHAP (`TreeShapAlgorithm::Linear`, selected by `Auto` for `max_depth >= 2`):** $O(T L \lceil D / 2 \rceil)$ exact attributions with positive-weight quadrature ($\kappa = 1.0$), pre-flattened compact `LinearHotNode` + L1d row-tiling, division-free precomputed edge quadrature tables, analytically cancelled hot-to-cold divergence edges, exact `0.5 / 0.5` zero-cover handling on empty symmetric oblivious cells, and complexity-aware parallel dynamic row tiling.
  - **Division-Free Path-Dependent TreeSHAP (`TreeShapAlgorithm::PathDependent`, selected by `Auto` for `max_depth <= 1`):** $O(T L D^2)$ unscaled-polynomial algorithm with repeated-feature `UNWIND + EXTEND` and zero divisions by `zero_fraction`.
  - **Conditioned Pairwise Interactions (`explain_interactions_block_into`):** Single-pass interaction decomposition + two-leaf parent fusion producing exact symmetric $p \times p$ matrices satisfying $\sum_j \Phi_{i,j} = \phi_i$.
  - **Interventional TreeSHAP (`InterventionalTreeShapExplainer`) & Background Cover Calibration (`TreeShapExplainer::from_background_cover`):** `u64` bitmask-batched 64-background-row interventional traversal (`10×–13×` speedup) and 8-row branchless `from_background_cover` calibration (`3.05×`), explaining ensembles with or without `TreeNodeStat` / `ObliviousLeafStat` cover metadata.

### 3.4 Forward Roadmap (`v0.4+`)
See [`docs/developer/roadmap.md`](developer/roadmap.md) for the full phased roadmap: `v0.4` adds built-in `cv()`, `refit`, additional scalar objectives/metrics, `aarch64` NEON SIMD, ordered CTR, interventional SHAP link transforms, and single-pass Quadrature SHAP interactions; `v0.5` adds v-QuickScorer bitvector + vEB deep-tree inference, Extended Isolation Forest / SPORF, XGBoost UBJ / ONNX / Treelite codecs, and optional L2 adapters; `v0.6+` adds L0 fixed-point GPU readiness and portable `CubeCL` / optional `cudarc` backends.

---

## 4. Verification & Benchmark Standards

Every vertical slice passes three verification gates (detailed in [Verification & Benchmarks](verification/README.md) and [Verification & Oracles](developer/architecture/verification-and-oracles.md)):

1. **Numerical & Behavioral Correctness:** Independent analytic/brute-force oracles across 100% of public API surfaces (zero shared pruning/filter helpers), 106-bit double-double elementary math oracles, finite-difference gradient/hessian checks, $2^p$ brute-force Shapley coalition oracles, `0`-ULP `Scalar == AVX2 == AVX-512` differential parity, adversarial numerical boundary matrices (`1e-50..1e13`, subnormals, `2^40` drift), and live cross-ecosystem rival parity.
2. **Memory Safety & Zero-UB Discipline:** Documented `// SAFETY:` proofs on every `unsafe` block (1 unsafe op per block), 3-mode Miri strict-provenance execution (`just miri`, `just miri-avx2`, `just miri-avx512`), zero `_mm512_mask_storeu_{pd,epi32}` store-forwarding hazards, and `CountingAllocator` zero-allocation hot-loop tests across `arborsum-core`, `arborsum-gbdt`, `arborsum-forest`, and `arborsum-shap`.
3. **CPU Performance Verification:** Reproducible `--release` benchmarks (`bench-complex` S1–S8 with mandatory Host-Load Pre-Flight Gate, `bench-v02`, `bench-rivals`, `bench-rivals-ext`, `bench-r-rivals`, and `bench-m1`–`m7`; see [Benchmarks](BENCHMARKS.md)) with embedded `RunEnvironment` provenance, hardware PMU counters (`perf stat`), and topological release validation (`just publish-check`).
