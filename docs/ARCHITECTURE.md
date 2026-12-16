# ArborSum Architecture & Design Specification

**ArborSum** is a pure-Rust, CPU-first, zero-FFI tree-model suite targeting high throughput, numerical rigor, and predictable memory behavior.

> **Status:** Milestones `M0` (workspace, core primitives, benchmark harness), `M1` (topology-aware spin-then-park `ThreadPool`, 64B/128B aligned `AlignedVec` & `TrainingScratchArena`, CI/Miri/MSRV gates), `M2` (numerically hardened `BinMapper`, deterministic `ReservoirSampler`, two-pass `StreamingRowBlockBuilder`, 64B-aligned `QuantizedDataset`, zero-allocation AVX2/scalar `DataPartition`, and `bench-m2`), `M3` (scalar/AVX2 histogram accumulation and cancellation-guarded subtraction kernels, overflow-safe `L2`/`BinaryLogLoss` objectives, 32-byte cache-aligned `FlatTree`/`TreeEnsemble` tiled CPU inference, zero-allocation leaf-wise/depth-wise `arborsum-gbdt` trainer with `0`-ULP `1T == NT` determinism, `arborsum` facade exports, and `bench-m3`), `M4` (4-bit `DenseU4` nibble-packed & 16-bit `DenseU16` columns with AVX2 nibble/partition kernels, deterministic Exclusive Feature Bundling graph coloring with immediate storage reclamation, 64B-aligned `RowMajorMultiValBin` with L1-dTLB cost-model switching and `0`-ULP `ForceColWise == ForceRowWise == Auto == 1T == NT` determinism, tuned small-leaf/sparse `DataPartition`, and `bench-m4`), `M5` (complete 9-objective suite `L2`/`L1`/`Huber`/`Quantile`/`Poisson`/`Tweedie`/`BinaryLogLoss`/`MulticlassSoftmax`/`LambdaRank` with zero-allocation regularized weighted quantile/median leaf renewal and `PostTransform::Exp`, exact Fisher `O(K log K)` optimal categorical partitioning with complement-aware raw-float vs quantized `0`-ULP bitset alignment, `O(N)` tie-immune GOSS, global monotone constraints across Newton and quantile-renewed objectives, whole-path packed-`u64` feature interaction constraints, extensible `Metric` trait with 10 built-in metrics, zero-allocation incremental `EvalSet` early stopping with ensemble/importance truncation, and `bench-m5`), and `M6` (zero-dependency `.arbor` v1 little-endian binary with IEEE CRC-32 and anti-OOM framing, strict pure-Rust RFC-8259 JSON, exact bidirectional LightGBM v4 `.txt` and XGBoost v3.5.0 `.json` codecs with extended routing flags, safe branchless stack `FlatArrayTree<6>` / 8-row deep ILP / `ColMajor` stack-tile inference, squared-guard AVX2 histogram subtraction, zero-GPR `vcvtps2pd` / `DenseU16` / hoisted `vpshufb` partition kernels, EFB profitability guard, LPT dynamic work-stealing with `O(1)` sparse empty-leaf/block and constant-leaf skips, and `bench-m6`) are implemented and verified. Subsequent milestone components (`M7`) remain planned until implemented and verified.

---

## 1. Scope & Layered Workspace Topology

ArborSum is organized as a strictly acyclic multi-crate Cargo workspace so downstream libraries can depend only on the algorithms they need without transitive dependency bloat:

```text
L0  crates/arborsum-core    Low-level parallel runtime, cache-aligned arenas, SIMD kernels,
                            polymorphic quantized dataset & EFB, streaming row-block builder,
                            sample partitioner, flat tree IR, CPU inference engine, codecs
L1  crates/arborsum-gbdt    Histogram GBDT (leaf-wise & depth-wise), objectives, metrics,
                            categorical Fisher partitioning, GOSS, monotone/interaction constraints
    crates/arborsum-forest  (Phase 2) CART, Random Forest, ExtraTrees, Isolation Forest
    crates/arborsum-shap    (Phase 2) Exact TreeSHAP & Linear TreeSHAP
L2  crates/arborsum         Facade crate re-exporting stable user-facing APIs
Dev crates/arborsum-bench   Native benchmark & differential oracle harness (dev-only)
```

### Dependency & Boundary Rules
- **Pure Rust core:** `arborsum-core` has zero C/C++ build dependencies and zero heavy data-frame dependencies (`arrow`, `polars`, etc.). Optional ecosystem adapters live behind feature flags outside the core dependency set.
- **No bindings bloat:** Language bindings (Python, R, C-ABI) are intentionally out of scope for the core workspace.
- **General-purpose boundary:** ArborSum focuses on general-purpose tree models and tree interpretability. Domain-specific econometric/causal inference estimators (e.g., generalized random forests with asymptotic confidence intervals) belong in specialized statistical crates that may optionally build on `arborsum-core` primitives.

---

## 2. `arborsum-core` Architecture

### 2.1 Ingestion & Polymorphic Quantized Storage
Tree training on CPU is frequently memory-bandwidth bound. `arborsum-core` separates external ingestion views from compact internal quantized storage:

1. **Zero-Copy & Streaming Inputs:**
   - Dense row-major and column-major slice views (`&[f32]`, `&[f64]`).
   - Sparse CSR matrix views.
   - **Streaming Row-Block Builder:** Estimates bin boundaries via reservoir-sampled quantiles, then ingests row blocks sequentially directly into compressed column storage without ever materializing a full dense `f64` matrix in RAM.
2. **Column-Major Polymorphic `FeatureGroup` Storage:**
   A single column-major representation serves column-parallel histogram building, column subsampling (`colsample_bynode`), sample partitioning, and Random Forest `mtry` feature sampling:
   - `DenseU8` (`<= 256` bins, primary workhorse)
   - `DenseU4` (`<= 16` bins, 4-bit nibble packing, halves memory bandwidth)
   - `DenseU16` (`max_bin > 255` high-resolution binning)
   - `SparseU8` / `SparseU16` (sparse column storage iterating only non-default entries, inferring the default bin by subtraction)
   - **Exclusive Feature Bundling (EFB):** Greedy graph coloring over feature conflict graphs merges mutually exclusive sparse features into single offset-encoded `FeatureGroup` columns.
3. **Optional Row-Major Fast Path (`RowMajorMultiValBin`):**
   - Reserved in the core storage interface for low-feature, high-row workloads where row-wise parallel histogram construction outperforms column-wise parallelism according to an explicit cost model.

### 2.2 Numerical Precision & Determinism Contract
- **Sample gradients & hessians:** `f32` (`GradHess { g: f32, h: f32 }`, 8 bytes/sample) to halve random-gather memory bandwidth during histogram accumulation.
- **Histogram accumulators, split gains, leaf weights, and score summation:** `f64` (`16` bytes per `(sum_g, sum_h)` bin; 256 bins = 4 KiB, comfortably L1d-resident) to prevent catastrophic cancellation during histogram subtraction (`parent - smaller_child`) and deep splits.
- **Determinism:**
  - Fixed-thread-count runs are strictly deterministic by default.
  - Explicit `deterministic: true` mode enforces fixed-size block reduction ordering (independent of thread count) and order-preserving parallel partitioning so 1-thread and N-thread runs produce bit-identical models and predictions.

### 2.3 CPU Performance Architecture
1. **Custom Low-Overhead Barrier Thread Pool (`arborsum-core::parallel`):**
   - Static/block fork-join parallelism with a spin-then-park barrier designed to minimize synchronization latency on small tree leaves where generic work-stealing pools incur noticeable overhead.
   - Scoped pool instances (configurable `num_threads`) avoid global state contention.
2. **64-Byte Cache-Line Aligned Scratch Arenas (`arborsum-core::arena`):**
   - Zero heap allocations inside boosting iterations: pre-allocated, cache-line-aligned histogram pools, per-thread scratch workspaces, double-buffered sample index arrays, and ordered gradient buffers eliminate false sharing and allocator jitter.
3. **Explicit SIMD Micro-Kernels (`arborsum-core::kernels`):**
   - Runtime ISA dispatch (`AVX-512` / `AVX2+FMA` on `x86_64`, `NEON` on `aarch64`) paired with an identical safe scalar reference implementation used for differential verification and portable fallback.
   - Targeted kernels:
     - 4x/8x unrolled histogram scatter-add with software prefetching (`_mm_prefetch`), contiguous-index fast paths, and `u4` nibble unpacking.
     - Vectorized histogram subtraction (`parent - smaller_child`).
     - Branchless / SIMD bitmask-compress sample partitioning with parallel prefix sums.
     - Vectorized objective gradient kernels (`exp`, `log`, `sigmoid`, `softmax`).
     - Flat cache-aligned tree IR with low-latency single-row inference and safe branchless `FlatArrayTree<6>`, 8-row interleaved ILP, and `ColMajor` stack row-tile batch inference.

---

## 3. Algorithms, Serialization & Interop

### 3.1 Phase 1 — `arborsum-gbdt`
- **Tree Growth:** Leaf-wise (best-first priority queue with `num_leaves` / `max_depth`) and Depth-wise (level-wise), both using histogram subtraction (always build the smaller child, subtract from parent).
- **Built-in Objectives & Extensibility:**
  - Regression: `L2` (MSE), `L1` (MAE with weighted median leaf re-estimation), `Huber`, `Quantile` (Pinball with weighted quantile leaf re-estimation), `Poisson`, `Tweedie`.
  - Classification: `BinaryLogLoss`, `MulticlassSoftmax`.
  - Ranking: `LambdaRank` (NDCG-weighted pairwise gradients and hessians per query group).
  - Extensible `Objective` and `Metric` traits for user-defined losses and evaluation metrics.
- **Split Finding, Constraints & Sampling:**
  - Sparsity-aware missing value (`NaN`) routing (explicitly distinct from numeric zero, learning optimal `default_left` direction).
  - Exact Fisher categorical partitioning ($O(K \log K)$ ordering by $G_k / (H_k + \text{cat\_smooth})$ with `cat_l2`, `min_data_per_group`, and bitset routing).
  - Regularization & constraints: L1 (`reg_alpha`), L2 (`reg_lambda`), `min_split_gain`, `min_child_weight`, `min_child_samples`, `path_smooth`, monotone constraints (with parent-to-child bound propagation), and feature interaction constraints.
  - Sampling & training utilities: GOSS (Gradient-based One-Side Sampling), row bagging, `colsample_bytree` / `colsample_bynode`, sample weights, `init_score`, early stopping, and split/gain feature importance.
- **Model Formats & Cross-Framework Interop:**
  - Zero-dependency native versioned compact binary (`.arbor` v1 with IEEE CRC-32 integrity and anti-OOM bounds checks) and strict pure-Rust RFC-8259 JSON serialization (`0`-ULP bit-exact round-trip across `TreeEnsemble` and `GbdtModel`).
  - Bidirectional LightGBM v4 text model (`.txt`) and XGBoost v3.5.0 JSON (`.json`) import/export (verified to match live C++ LightGBM within `1e-12` and live C++ XGBoost within `1e-5` `f32` accumulation / `1e-12` `f64` round-trip).

### 3.2 Phase 2 & Beyond
- **Phase 2:** `arborsum-forest` (CART, Random Forest, ExtraTrees, Isolation Forest) and `arborsum-shap` (Exact TreeSHAP `O(TLD^2)` and Linear TreeSHAP), reusing `arborsum-core` storage, partitioning, and flat tree IR.
- **Phase 3:** Symmetric / oblivious trees, DART, and bitvector-compiled batch inference (QuickScorer-style).

---

## 4. Verification & Benchmark Standards

Every vertical slice must pass three gates before merging:

1. **Numerical & Behavioral Correctness:**
   - Analytic closed-form solutions and finite-difference gradient/hessian verification for every objective.
   - Differential equivalence between every SIMD kernel and its scalar reference kernel (property/fuzz tested).
   - Edge-case regression matrix covering: deep-tree histogram subtraction cancellation, extreme/zero sample weights, all-`NaN`/constant/`±inf`/`±0.0`/subnormal/heavy-duplicate feature binning, weighted median/quantile leaf re-estimation, degenerate ranking groups, and `deterministic=true` 1-thread vs N-thread bit identity.
   - Reference parity against upstream LightGBM and XGBoost test scenarios and real tabular benchmarks.
2. **Memory Safety & Zero-UB Discipline:**
   - Every `unsafe` primitive (thread pool, aligned arena, SIMD kernels, partitioning) documents explicit safety invariants and passes Miri (on pure-logic paths) and/or AddressSanitizer with zero compiler warnings.
3. **CPU Performance Verification:**
   - Reproducible release benchmarks comparing wall-time, memory footprint, and hardware performance counters (`perf stat` / `perf record`: IPC, L1/L2/LLC misses, branch mispredictions, barrier overhead) against native release builds of C++ LightGBM and XGBoost on the same machine across dense, streaming quant-panel, wide-sparse (EFB), categorical-rich, and latency/batch inference workloads.

---

## 5. Phased Milestones

- **M0 — Workspace & Benchmark Harness:** Workspace layout, core error/config types, deterministic synthetic data generators, and reproducible benchmark oracle harness.
- **M1 — Parallel Runtime & Aligned Arena:** Low-overhead barrier thread pool, 64-byte aligned scratch arena, deterministic PRNG, micro-benchmarks, and Miri/ASan verification.
- **M2 — Quantization & Partitioning (Stage 1A):** Numerically hardened `BinMapper`, streaming `RowBlock` builder, `DenseU8` + `Sparse` storage, and SIMD/branchless `DataPartition`.
- **M3 — Histogram Kernels & Core GBDT:** Unrolled/prefetched histogram accumulation, SIMD histogram subtraction, Leaf-wise & Depth-wise builders, L2 & BinaryLogLoss, flat tree inference, initial C++ parity and `perf` analysis.
- **M4 — Compression & Parallel Fast Paths (Stage 1B):** `DenseU4` bit-packing, `DenseU16`, EFB graph-coloring bundling, and cost-model `RowMajorMultiValBin` switching.
- **M5 — Full Industrial GBDT Feature Set:** L1/Huber/Quantile/Poisson/Tweedie/Multiclass/LambdaRank, custom `Objective`/`Metric` traits, Fisher categorical optimal partitioning, GOSS, monotone & interaction constraints, early stopping, and full regression suite.
- **M6 — Interop & CPU Performance Sprint:** Native binary/JSON + LightGBM text / XGBoost JSON import/export, SIMD batch inference, and `perf`-guided optimization to meet or exceed C++ LightGBM/XGBoost throughput.
- **M7 — Phase 2 (`arborsum-forest` & `arborsum-shap`):** CART, Random Forest, ExtraTrees, Isolation Forest, and Exact/Linear TreeSHAP built directly on `arborsum-core`.
