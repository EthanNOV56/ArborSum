# ArborSum Architecture & Design Specification

**ArborSum** is a pure-Rust, CPU-first, zero-FFI tree-model suite targeting high throughput, numerical rigor, and predictable memory behavior.

> **Status (`v0.2.1`):** All Phase 1 and Phase 2 milestones (`M0` through `M7`), `v0.2.0` feature milestones, and `v0.2.1` CPU performance optimizations are implemented and verified on `master`: `M0`–`M7` established the complete pure-Rust workspace (LinearSpan `0.1.4`-backed `arborsum-core`, `#![forbid(unsafe_code)]` `arborsum-gbdt`, `arborsum-forest`, `arborsum-shap`, and `arborsum` facade, plus `arborsum-bench` and the 3-pillar documentation); `v0.2.0` added native `f64` targets/weights & opt-in `GradHessPrecision::F64`, GBDT parity objectives (`Mape`, `MulticlassOva`, `XeNdcg`) & boosting modes (`Rf`, `Dart`), `rtol` early stopping, zero-clone `into_ensemble`, pre-flight `estimate_training_memory` / `estimate_training_bytes`, `FlatTree` leaf-ID routing, pool-free sequential prediction across all layouts, honest forests (`HonestConfig`) with compact CSR `ForestLeafMembership` & `SparseKernelWeights`, exact numerical splitters (`SplitStrategy::Exact`) & custom statically dispatched `ExactSplitRule` forest builders, `ClassificationCriterion::EntropyLn`, and exact `node_impurities`; and `v0.2.1` added single-entry AVX2 unconstrained split scanning (`scan_unconstrained_numerical_split`), fused lock-free histogram subtraction + split evaluation, native 4-buffer AVX2 `ForceColWise` determinism, 64B `HistWorkUnit` work stealing, parallel 64B-slab score updates, multiclass Softmax cached-`exp` / `wave_reduce_3` scaling, portable Hybrid Top-6 `FlatArrayTree` + sparse tail inference, precomputed division-free TreeSHAP edge quadrature tables with dynamic row tiling, and native 4B `f32` columns + packed 8B radix sort + selective presorting in Exact RF.

> **Navigate the 3-Pillar Documentation:** [Documentation Hub](README.md) · [User Guide](user-guide/README.md) · [Verification & Benchmarks](verification/README.md) · [Developer Reference](developer/README.md)

---

## 1. Scope & Layered Workspace Topology

ArborSum is organized as a strictly acyclic multi-crate Cargo workspace so downstream libraries can depend only on the algorithms they need without transitive dependency bloat:

```text
L0  crates/arborsum-core    Low-level parallel runtime, cache-aligned arenas, SIMD kernels,
                            polymorphic quantized dataset & EFB, streaming row-block builder,
                            sample partitioner, flat tree IR, leaf routing & CPU inference, codecs
L1  crates/arborsum-gbdt    Histogram GBDT (leaf-wise & depth-wise; Gbdt/Rf/Dart), 12 objectives
                            + custom traits, 13 metrics, f64 targets/GradHess, Fisher categoricals,
                            GOSS, monotone/interaction constraints, rtol early stopping, memory est.
    crates/arborsum-forest  CART, Random Forest, ExtraTrees (Histogram/Exact, Honest, KernelWeights,
                            custom ExactSplitRule, Gini/Entropy/EntropyLn/MSE, OOB, MDI, impurities),
                            and continuous raw-float Isolation Forest
    crates/arborsum-shap    Exact Gauss-Legendre Linear, division-free Path-Dependent,
                            pairwise interaction, and Interventional TreeSHAP
L2  crates/arborsum         Facade crate re-exporting stable user-facing APIs
Dev crates/arborsum-bench   Native benchmark & differential oracle harness (dev-only, publish = false)
```

### Dependency & Boundary Rules
- Only `arborsum-core` depends on [LinearSpan](https://github.com/EthanNOV56/LinearSpan). It uses `linearspan-core` for storage and `linearspan-blas` for vector operations and tile transposition. These pure Rust crates add no native BLAS, Rayon or solver dependencies (see [ADR-001](developer/decisions/ADR-001-zero-dep-core-and-unsafe-isolation.md)).
- **Strict `unsafe` isolation:** Every L1 and L2 crate enforces `#![forbid(unsafe_code)]`. Inside `arborsum-core` (`#![deny(unsafe_code)]`), targeted `#[allow(unsafe_code)]` blocks are confined strictly to six audited low-level files across `arena`, `parallel/pool.rs`, `partition/simd_x86.rs`, `kernels/simd_x86.rs`, and `tree/predict.rs` under the five gates in [`AGENTS.md`](../AGENTS.md) §3.
- **No bindings bloat:** Language bindings (Python, R, C-ABI) are intentionally out of scope for the core workspace.
- **General-purpose boundary:** ArborSum focuses strictly on general-purpose tree models and tree interpretability. Domain-specific downstream estimators can compose ArborSum's public `arborsum-core` and L1 primitives directly.

See [System Architecture Overview](developer/architecture/overview.md) and [Crate Specifications](developer/specifications/README.md) for complete module contracts.

---

## 2. `arborsum-core` Architecture

### 2.1 Ingestion & Polymorphic Quantized Storage
Tree training on CPU is frequently memory-bandwidth bound. `arborsum-core` separates external zero-copy ingestion views from compact 64-byte aligned quantized storage:

1. **Zero-Copy & Streaming Inputs:**
   - Dense row-major (`RowMajorView`) and column-major (`ColMajorView`) slice views over `f32` and `f64`, plus CSR sparse views (`CsrView` with `O(1)` relative `indptr[0]` row slicing), unified under `RowBlockView`.
   - **Two-Pass Streaming Row-Block Builder:** `StreamingRowBlockBuilder` estimates bin boundaries via adaptive dense/sparse Algorithm R reservoir sampling (`ReservoirSampler`), then `StreamingQuantizer` ingests row blocks directly into compressed 64-byte aligned columns without materializing a full dense `f64` matrix in RAM.
2. **Column-Major Polymorphic `FeatureColumn` Storage:**
   A single column-major representation serves column-parallel histogram building, column subsampling (`colsample_bytree` / `colsample_bynode`), sample partitioning, and Random Forest `mtry` feature sampling:
   - `Trivial` (constant 1-bin column, 0 payload bytes)
   - `DenseU4` (`<= 16` bins, 4-bit nibble packing, halves memory bandwidth)
   - `DenseU8` (`<= 256` bins, primary workhorse)
   - `DenseU16` (`max_bin > 255` high-resolution binning)
   - `SparseU8` / `SparseU16` (omitting `most_freq_bin` and reconstructing it via guarded subtraction)
   - **Exclusive Feature Bundling (EFB):** Deterministic greedy conflict-graph coloring (`build_efb_bundles`) merges mutually exclusive sparse features into single offset-encoded `FeatureBundle` columns with an explicit dense-bundle byte profitability guard (`dense_bytes <= 0.80 * unbundled_bytes`).
3. **Row-Major Fast Path (`RowMajorMultiValBin`):**
   - 64-byte aligned row-major table (`DenseU8`, `DenseU16`, `SparseU16`, `SparseU32`) with zero-copy `colsample_bytree` filtering selected automatically by `ParallelMode::Auto` when active execution groups fit within the L1 dTLB / per-core L2 working-set ceiling (`<= 256 KiB` histogram slot, `<= 24` groups under `deterministic = true` or `<= max(2 * T, 24)` otherwise, `>= 4,096` leaf rows). See [ADR-002](developer/decisions/ADR-002-deterministic-histogram-and-efb-architecture.md).

### 2.2 Numerical Precision & Determinism Contract
- **Sample gradients & hessians:** Default `GradHessPrecision::F32` (`GradHess { grad: f32, hess: f32 }`, 8 bytes/sample) halves random-gather memory bandwidth on the AVX2 hot path; opt-in `GradHessPrecision::F64` (`GradHessF64 { grad: f64, hess: f64 }`, 16-byte aligned) preserves full double-precision gradients, extreme weights (`> f32::MAX`), and high-offset targets (`+1e13`) with zero double-allocation of inactive buffers.
- **Targets & weights:** Both `f32` and `f64` slices are accepted zero-copy through `FloatSlice` (`TargetSlice`, `WeightSlice`) with shift-invariant deterministic weighted means and scale-relative initialization.
- **Histogram accumulators, split gains, leaf weights, and score summation:** `f64` (`HistBin { sum_grad: f64, sum_hess: f64 }`, 16 bytes aligned to 16 bytes; 256 bins = 4 KiB, L1d-resident) paired with exact `u32` sample counts and a `2^20` magnitude cancellation guard (`SubtractionStatus::NeedsRecompute`) during histogram subtraction.
- **Determinism:**
  - Fixed-thread-count runs are strictly deterministic by default.
  - Explicit `deterministic: true` enforces thread-count-independent reduction ordering (native single-pass 4-buffer AVX2 `ColWise` accumulation for `ForceColWise` / wide `Auto`, fixed-size `deterministic_row_block_size` sequential block accumulation for `ForceRowWise` / narrow `Auto`) and order-preserving parallel partitioning so `1T == NT` runs within each parallel mode (`ForceColWise`, `ForceRowWise`, `Auto`) and `Unbundled == Lossless EFB` within mode produce `0`-ULP bit-identical models and predictions.

### 2.3 CPU Performance Architecture
1. **Custom Low-Overhead Barrier Thread Pool (`arborsum-core::parallel`):**
   - Linux sysfs + affinity `CpuTopology` automatically excludes off-ring L3-less cores from default thread counts.
   - Scoped, zero-allocation spin-then-park `ThreadPool` (`DEFAULT_SPIN_ITERS = 2048`) supports static balanced ranges, dynamic work-claiming, and broadcasts.
2. **64-Byte Cache-Line Aligned Scratch Arenas (`arborsum-core::arena`):**
   - Zero heap allocations inside hot training loops via pre-allocated `HistogramPool`, `DoubleIndexBuf`, `OrderedGradBuf`, `PerThreadScratch` (128-byte `CachePadded`), and `TrainingScratchArena`.
3. **Explicit SIMD Micro-Kernels (`arborsum-core::kernels`, `arborsum-core::partition`):**
   - Runtime ISA dispatch (`AVX2` on `x86_64`) paired with an identical safe scalar reference oracle verified to `0`-ULP bit identity across edge cases and Miri (`just miri-avx2`).
   - Targeted kernels: 4-buffer stack-unrolled dense and 3-tier sparse histogram accumulation, squared-guard AVX2 histogram subtraction, single-entry AVX2 unconstrained numerical split scanning (`scan_unconstrained_numerical_split`), 8-wide LUT-compress sample partitioning, overflow-safe objective gradient kernels (including cached-`exp` multiclass Softmax and `wave_reduce_3`), and portable Hybrid Top-6 `FlatArrayTree` + sparse tail / 8-row deep ILP / `ColMajor` stack-tile CPU inference.

---

## 3. Algorithms, Serialization & Interop

### 3.1 `arborsum-gbdt`
- **Tree Growth & Boosting Modes:** Unified leaf-wise (best-first priority queue with `num_leaves` / `max_depth: 0..=64`) and depth-wise (level-by-level) builders supporting `BoostingType::{Gbdt, Rf, Dart(DartConfig)}`, LPT dynamic work-stealing, `O(1)` sparse/constant-leaf skips, `sub_depth < 32` cancellation-guarded histogram subtraction, and pre-flight memory estimation (`estimate_training_memory`, `estimate_training_bytes`, `estimate_quantized_training_memory`).
- **Built-in Objectives & Extensibility:** All 12 built-in objectives — `L2`, `L1` (regularized weighted median leaf renewal), `Mape` (`max(1.0, |y|)` guard + weighted median renewal), `Huber`, `Quantile` (regularized weighted quantile leaf renewal), `Poisson`, `Tweedie`, `BinaryLogLoss`, `MulticlassSoftmax`, `MulticlassOva`, `LambdaRank`, and `XeNdcg` — plus custom `Objective` (with optional `compute_gradients_f64`) and `Metric` traits (13 built-in metrics).
- **Split Finding, Constraints & Sampling:** Missing-value (`NaN`) routing plus `{all finite} vs {NaN}` isolation, exact Fisher $O(K \log K)$ categorical partitioning with complement-aware raw-float bitset encoding, L1/L2/`max_delta_step`/`path_smooth`, monotone constraints (Newton and quantile-renewed), packed-`u64` whole-path interaction constraints, `O(N)` tie-immune GOSS, row/feature subsampling, `f32`/`f64` targets and sample weights, `init_score`, incremental `EvalSet` early stopping with optional `rtol`, zero-clone `into_ensemble()`, pool-free `*_seq_into` inference, and split/gain feature importance.
- **Model Formats & Cross-Framework Interop:** Zero-dependency `.arbor` binary (IEEE CRC-32 + anti-OOM checks + Section 3 GBDT framing v2 with backward-compatible v1 decode), strict pure-Rust RFC-8259 JSON (v2 with v1 backward compatibility), and bidirectional LightGBM v4 `.txt` (including `multiclassova`) / XGBoost v3.5.0 `.json` codecs (see [ADR-003](developer/decisions/ADR-003-zero-dep-interop-and-universal-tree-ir.md)).

### 3.2 `arborsum-forest`
- **CART (`CartRegressor`, `CartClassifier`), Random Forest (`RandomForestRegressor`, `RandomForestClassifier`), ExtraTrees (`ExtraTreesRegressor`, `ExtraTreesClassifier`):** Support both `SplitStrategy::Histogram` over `QuantizedDataset` and `SplitStrategy::Exact` (native 4-byte `f32` column storage, packed 8-byte `(f32, u32)` radix sort keys, and selective presorting + L1d per-node exact numerical splits with `ExactForestWorkspace`), `f32`/`f64` targets and `GradHessPrecision::{F32, F64}`, `f64`-centered cancellation-free MSE, factored `Gini`, base-2 `Entropy`, and natural-log `EntropyLn` (`K <= 4096`), single-class binary folds & opt-in `soft_binary_targets`, optimal Fisher/Breiman and exact/equivariant multiclass categorical partitioning, `HonestConfig` disjoint structure/estimation subsampling & reverse post-order empty-leaf pruning, compact two-level CSR `ForestLeafMembership` & `SparseKernelWeights`, exact row-parallel `0`-ULP OOB scoring (including subsampled `!bootstrap`), subtraction-free `node_impurities()`, normalized MDI, `into_ensemble()`, and pool-free `*_seq_into` prediction across all layouts.
- **Custom Exact Forests (`ExactCustomForestBuilder`, `ExactSplitRule`):** Statically dispatched, zero-allocation custom numerical split rules with caller-supplied `TreeSampleSplit::{InBag, Honest}` partitions and `FittedExactCustomForest::{into_ensemble, into_parts}`.
- **Continuous Isolation Forest (`IsolationForest`):** Operates on raw `f64` subsample slices (`max_depth: Some(0..=64)`) to preserve extreme outlier gaps without quantization clipping, uses an exact 65-entry compile-time harmonic LUT + 5-term Euler-Maclaurin $c(n)$ normalizer, and emits standard `FlatTree`s with leaf values $(d_\ell + c(n_\ell)) / T$ for native tiled/sequential inference and TreeSHAP explainability.

### 3.3 `arborsum-shap`
- **Universal `&TreeEnsemble` Explainability:** Explains ArborSum GBDT, CART/Random Forest/ExtraTrees/Isolation Forest, native `.arbor`/JSON models, and imported LightGBM `.txt` / XGBoost `.json` models (supporting numerical, categorical bitset, strict-`<`, zero-as-missing, and right-bitset splits).
- **Exact Algorithms:**
  - **Gauss-Legendre Linear TreeSHAP (`TreeShapAlgorithm::Linear`, selected by `Auto` for `max_depth >= 2`):** $O(T L \lceil D / 2 \rceil)$ exact attributions with positive-weight quadrature ($\kappa = 1.0$), division-free precomputed edge quadrature tables, analytically cancelled hot-to-cold divergence edges, and dynamic row tiling for parallel batches.
  - **Division-Free Path-Dependent TreeSHAP (`TreeShapAlgorithm::PathDependent`, selected by `Auto` for `max_depth <= 1`):** $O(T L D^2)$ unscaled-polynomial algorithm with repeated-feature `UNWIND + EXTEND` and zero divisions by `zero_fraction`.
  - **Conditioned Pairwise Interactions (`explain_interactions_block_into`):** Exact symmetric $p \times p$ matrices satisfying $\sum_j \Phi_{i,j} = \phi_i$.
  - **Interventional TreeSHAP (`InterventionalTreeShapExplainer`) & Background Cover Calibration (`TreeShapExplainer::from_background_cover`):** Explains ensembles with or without `TreeNodeStat` cover metadata.

### 3.4 Future Roadmap
Longer-term work includes symmetric / oblivious trees, bitvector-compiled batch inference (QuickScorer-style), and `aarch64` NEON explicit SIMD backends alongside the portable scalar and `x86_64` AVX2 implementations.

---

## 4. Verification & Benchmark Standards

Every vertical slice passes three verification gates (detailed in [Verification & Benchmarks](verification/README.md) and [Verification & Oracles](developer/architecture/verification-and-oracles.md)):

1. **Numerical & Behavioral Correctness:** Analytic closed-form oracles, finite-difference gradient/hessian checks, $2^p$ brute-force Shapley coalition oracles, `0`-ULP scalar-vs-AVX2 differential parity, adversarial numerical boundary matrices, and live C++ LightGBM/XGBoost parity.
2. **Memory Safety & Zero-UB Discipline:** Documented `// SAFETY:` proofs on every `unsafe` block, `just miri` and `just miri-avx2` strict-provenance execution, and `CountingAllocator` zero-allocation hot-loop tests across `arborsum-core`, `arborsum-gbdt`, `arborsum-forest`, and `arborsum-shap`.
3. **CPU Performance Verification:** Reproducible `--release` benchmarks (`bench-m1` through `bench-m7`) with hardware PMU counters (`perf stat`) and topological release validation (`just publish-check`).
