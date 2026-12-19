# ArborSum Architecture & Design Specification

**ArborSum** is a pure-Rust, CPU-first, zero-FFI tree-model suite targeting high throughput, numerical rigor, and predictable memory behavior.

> **Status (`v0.1.2`):** All Phase 1 and Phase 2 milestones (`M0` through `M7`) are implemented and verified: `M0` (workspace, core primitives, benchmark harness), `M1` (topology-aware spin-then-park `ThreadPool`, 64B/128B aligned `AlignedVec` & `TrainingScratchArena`, CI/Miri/MSRV gates), `M2` (numerically hardened `BinMapper`, deterministic `ReservoirSampler`, two-pass `StreamingRowBlockBuilder`, 64B-aligned `QuantizedDataset`, zero-allocation AVX2/scalar `DataPartition`, and `bench-m2`), `M3` (scalar/AVX2 histogram accumulation and cancellation-guarded subtraction kernels, overflow-safe `L2`/`BinaryLogLoss` objectives, 32-byte cache-aligned `FlatTree`/`TreeEnsemble` tiled CPU inference, zero-allocation leaf-wise/depth-wise `arborsum-gbdt` trainer with `0`-ULP `1T == NT` determinism, and `bench-m3`), `M4` (4-bit `DenseU4` nibble-packed & 16-bit `DenseU16` columns, deterministic Exclusive Feature Bundling graph coloring with immediate storage reclamation, 64B-aligned `RowMajorMultiValBin` with L1-dTLB cost-model switching and `0`-ULP `ForceColWise == ForceRowWise == Auto == 1T == NT` determinism, and `bench-m4`), `M5` (complete 9-objective suite `L2`/`L1`/`Huber`/`Quantile`/`Poisson`/`Tweedie`/`BinaryLogLoss`/`MulticlassSoftmax`/`LambdaRank` with zero-allocation regularized weighted quantile/median leaf renewal and `PostTransform::Exp`, exact Fisher `O(K log K)` optimal categorical partitioning with complement-aware raw-float vs quantized `0`-ULP bitset alignment, `O(N)` tie-immune GOSS, global monotone constraints across Newton and quantile-renewed objectives, whole-path packed-`u64` feature interaction constraints, extensible `Metric` trait with 10 built-in metrics, zero-allocation incremental `EvalSet` early stopping, and `bench-m5`), `M6` (zero-dependency `.arbor` v1 little-endian binary with IEEE CRC-32 and anti-OOM framing, strict pure-Rust RFC-8259 JSON, exact bidirectional LightGBM v4 `.txt` and XGBoost v3.5.0 `.json` codecs with extended routing flags, safe branchless stack `FlatArrayTree<6>` / 8-row deep ILP / `ColMajor` stack-tile inference, squared-guard AVX2 histogram subtraction, LPT dynamic work-stealing with `O(1)` sparse/constant-leaf skips and EFB profitability guard, and `bench-m6`), and `M7` (`#![forbid(unsafe_code)]` `arborsum-forest` implementing CART, Random Forest, ExtraTrees, and continuous raw-float Isolation Forest with centered MSE, factored Gini/Entropy, exact OOB, and MDI; `#![forbid(unsafe_code)]` `arborsum-shap` implementing Gauss-Legendre Linear, division-free Path-Dependent, pairwise-interaction, and Interventional TreeSHAP over universal `&TreeEnsemble`; unified `arborsum` facade exports; `bench-m7` / `publish-check` release verification; and the 3-pillar documentation architecture).

> **Navigate the 3-Pillar Documentation:** [Documentation Hub](README.md) · [User Guide](user-guide/README.md) · [Verification & Benchmarks](verification/README.md) · [Developer Reference](developer/README.md)

---

## 1. Scope & Layered Workspace Topology

ArborSum is organized as a strictly acyclic multi-crate Cargo workspace so downstream libraries can depend only on the algorithms they need without transitive dependency bloat:

```text
L0  crates/arborsum-core    Low-level parallel runtime, cache-aligned arenas, SIMD kernels,
                            polymorphic quantized dataset & EFB, streaming row-block builder,
                            sample partitioner, flat tree IR, CPU inference engine, codecs
L1  crates/arborsum-gbdt    Histogram GBDT (leaf-wise & depth-wise), 9 objectives + custom traits,
                            10 metrics, Fisher categoricals, GOSS, monotone/interaction constraints
    crates/arborsum-forest  CART, Random Forest, ExtraTrees (Gini/Entropy/MSE, OOB, MDI),
                            and continuous raw-float Isolation Forest
    crates/arborsum-shap    Exact Gauss-Legendre Linear, division-free Path-Dependent,
                            pairwise interaction, and Interventional TreeSHAP
L2  crates/arborsum         Facade crate re-exporting stable user-facing APIs
Dev crates/arborsum-bench   Native benchmark & differential oracle harness (dev-only, publish = false)
```

### Dependency & Boundary Rules
- Only `arborsum-core` depends on [LinearSpan](https://github.com/EthanNOV56/LinearSpan). It uses `linearspan-core` for storage and `linearspan-blas` for vector operations and tile transposition. These pure Rust crates add no native BLAS, Rayon or solver dependencies (see [ADR-001](developer/decisions/ADR-001-zero-dep-core-and-unsafe-isolation.md)).
- **Strict `unsafe` isolation:** Every L1 and L2 crate enforces `#![forbid(unsafe_code)]`. Inside `arborsum-core` (`#![deny(unsafe_code)]`), targeted `#[allow(unsafe_code)]` blocks are confined strictly to five low-level files across `arena`, `parallel/pool.rs`, `partition/simd_x86.rs`, and `kernels/simd_x86.rs`.
- **No bindings bloat:** Language bindings (Python, R, C-ABI) are intentionally out of scope for the core workspace.
- **General-purpose boundary:** ArborSum focuses on general-purpose tree models and tree interpretability. Domain-specific statistical or causal estimators can build directly atop `arborsum-core` primitives.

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
   - 64-byte aligned row-major table (`DenseU8`, `DenseU16`, `SparseU16`, `SparseU32`) with zero-copy `colsample_bytree` filtering selected automatically by `ParallelMode::Auto` when active execution groups fit within the L1 dTLB / per-core L2 working-set ceiling (`<= 256 KiB` histogram slot, `<= max(2 * T, 24)` groups, `>= 4,096` leaf rows). See [ADR-002](developer/decisions/ADR-002-deterministic-histogram-and-efb-architecture.md).

### 2.2 Numerical Precision & Determinism Contract
- **Sample gradients & hessians:** `f32` (`GradHess { grad: f32, hess: f32 }`, 8 bytes/sample) to halve random-gather memory bandwidth during histogram accumulation.
- **Histogram accumulators, split gains, leaf weights, and score summation:** `f64` (`HistBin { sum_grad: f64, sum_hess: f64 }`, 16 bytes aligned to 16 bytes; 256 bins = 4 KiB, L1d-resident) paired with exact `u32` sample counts and a `2^20` magnitude cancellation guard (`SubtractionStatus::NeedsRecompute`) during histogram subtraction.
- **Determinism:**
  - Fixed-thread-count runs are strictly deterministic by default.
  - Explicit `deterministic: true` enforces fixed-size row-block reduction ordering and order-preserving parallel partitioning so 1-thread and N-thread runs (and `ForceColWise` / `ForceRowWise` / `Auto`) produce `0`-ULP bit-identical models and predictions.

### 2.3 CPU Performance Architecture
1. **Custom Low-Overhead Barrier Thread Pool (`arborsum-core::parallel`):**
   - Linux sysfs + affinity `CpuTopology` automatically excludes off-ring L3-less cores from default thread counts.
   - Scoped, zero-allocation spin-then-park `ThreadPool` (`DEFAULT_SPIN_ITERS = 2048`) supports static balanced ranges, dynamic work-claiming, and broadcasts.
2. **64-Byte Cache-Line Aligned Scratch Arenas (`arborsum-core::arena`):**
   - Zero heap allocations inside hot training loops via pre-allocated `HistogramPool`, `DoubleIndexBuf`, `OrderedGradBuf`, `PerThreadScratch` (128-byte `CachePadded`), and `TrainingScratchArena`.
3. **Explicit SIMD Micro-Kernels (`arborsum-core::kernels`, `arborsum-core::partition`):**
   - Runtime ISA dispatch (`AVX2` on `x86_64`) paired with an identical safe scalar reference oracle verified to `0`-ULP bit identity across edge cases and Miri (`just miri-avx2`).
   - Targeted kernels: 4-buffer stack-unrolled dense and 3-tier sparse histogram accumulation, squared-guard AVX2 histogram subtraction, 8-wide LUT-compress sample partitioning, overflow-safe objective gradient kernels, and safe stack-resident branchless `FlatArrayTree<6>` / 8-row deep ILP / `ColMajor` stack-tile CPU inference.

---

## 3. Algorithms, Serialization & Interop

### 3.1 `arborsum-gbdt`
- **Tree Growth:** Unified leaf-wise (best-first priority queue with `num_leaves` / `max_depth`) and depth-wise (level-by-level) builders using LPT dynamic work-stealing, `O(1)` sparse/constant-leaf skips, and `sub_depth < 8` cancellation-guarded histogram subtraction.
- **Built-in Objectives & Extensibility:** `L2`, `L1` (regularized weighted median leaf renewal), `Huber`, `Quantile` (regularized weighted quantile leaf renewal), `Poisson`, `Tweedie`, `BinaryLogLoss`, `MulticlassSoftmax`, `LambdaRank`, plus custom `Objective` and `Metric` traits (10 built-in metrics).
- **Split Finding, Constraints & Sampling:** Missing-value (`NaN`) routing plus `{all finite} vs {NaN}` isolation, exact Fisher $O(K \log K)$ categorical partitioning with complement-aware raw-float bitset encoding, L1/L2/`max_delta_step`/`path_smooth`, monotone constraints (Newton and quantile-renewed), packed-`u64` whole-path interaction constraints, `O(N)` tie-immune GOSS, row/feature subsampling, sample weights, `init_score`, incremental `EvalSet` early stopping, and split/gain feature importance.
- **Model Formats & Cross-Framework Interop:** Zero-dependency `.arbor` v1 binary (IEEE CRC-32 + anti-OOM checks + Section 3 GBDT framing), strict pure-Rust RFC-8259 JSON, and bidirectional LightGBM v4 `.txt` / XGBoost v3.5.0 `.json` codecs (see [ADR-003](developer/decisions/ADR-003-zero-dep-interop-and-universal-tree-ir.md)).

### 3.2 `arborsum-forest`
- **CART (`CartRegressor`, `CartClassifier`), Random Forest (`RandomForestRegressor`, `RandomForestClassifier`), ExtraTrees (`ExtraTreesRegressor`, `ExtraTreesClassifier`):** Histogram-accelerated ensembles over `QuantizedDataset` with `f64`-centered cancellation-free MSE, factored `Gini` and base-2 `Entropy` (`K <= 4096`), optimal Fisher/Breiman (`K = 2`/regression) and exact/equivariant multiclass categorical partitioning, monotone `DoubleIndexBuf` multinomial bootstrapping, adaptive dual-path `mtry` vs smaller-child subtraction, exact row-parallel `0`-ULP OOB scoring, and normalized MDI.
- **Continuous Isolation Forest (`IsolationForest`):** Operates on raw `f64` subsample slices to preserve extreme outlier gaps without quantization clipping, uses an exact 65-entry compile-time harmonic LUT + 5-term Euler-Maclaurin $c(n)$ normalizer, and emits standard `FlatTree`s with leaf values $(d_\ell + c(n_\ell)) / T$ for native tiled inference and TreeSHAP explainability.

### 3.3 `arborsum-shap`
- **Universal `&TreeEnsemble` Explainability:** Explains ArborSum GBDT, CART/Random Forest/ExtraTrees/Isolation Forest, native `.arbor`/JSON models, and imported LightGBM `.txt` / XGBoost `.json` models (supporting numerical, categorical bitset, strict-`<`, zero-as-missing, and right-bitset splits).
- **Exact Algorithms:**
  - **Gauss-Legendre Linear TreeSHAP (`TreeShapAlgorithm::Linear`):** $O(T L \lceil D / 2 \rceil)$ exact attributions with positive-weight quadrature ($\kappa = 1.0$) and analytically cancelled hot-to-cold divergence edges.
  - **Division-Free Path-Dependent TreeSHAP (`TreeShapAlgorithm::PathDependent`):** $O(T L D^2)$ unscaled-polynomial algorithm with repeated-feature `UNWIND + EXTEND` and zero divisions by `zero_fraction`.
  - **Conditioned Pairwise Interactions (`explain_interactions_block_into`):** Exact symmetric $p \times p$ matrices satisfying $\sum_j \Phi_{i,j} = \phi_i$.
  - **Interventional TreeSHAP (`InterventionalTreeShapExplainer`) & Background Cover Calibration (`TreeShapExplainer::from_background_cover`):** Explains ensembles with or without `TreeNodeStat` cover metadata.

### 3.4 Future Roadmap (Post-`v0.1.2`)
The 0.2.0 backlog includes [native f64 targets and weights](https://github.com/EthanNOV56/ArborSum/issues/4), [honest forests and leaf membership](https://github.com/EthanNOV56/ArborSum/issues/6), and [additional ranking, boosting and loss options](https://github.com/EthanNOV56/ArborSum/issues/8). Grouped LambdaRank is already available.

Longer-term work includes symmetric / oblivious trees, bitvector-compiled batch inference (QuickScorer-style), and `aarch64` NEON explicit SIMD backends alongside the portable scalar and `x86_64` AVX2 implementations.

---

## 4. Verification & Benchmark Standards

Every vertical slice passes three verification gates (detailed in [Verification & Benchmarks](verification/README.md) and [Verification & Oracles](developer/architecture/verification-and-oracles.md)):

1. **Numerical & Behavioral Correctness:** Analytic closed-form oracles, finite-difference gradient/hessian checks, $2^p$ brute-force Shapley coalition oracles, `0`-ULP scalar-vs-AVX2 differential parity, adversarial numerical boundary matrices, and live C++ LightGBM/XGBoost parity.
2. **Memory Safety & Zero-UB Discipline:** Documented `// SAFETY:` proofs on every `unsafe` block, `just miri` and `just miri-avx2` strict-provenance execution, and `CountingAllocator` zero-allocation hot-loop tests across `arborsum-core`, `arborsum-gbdt`, `arborsum-forest`, and `arborsum-shap`.
3. **CPU Performance Verification:** Reproducible `--release` benchmarks (`bench-m1` through `bench-m7`) with hardware PMU counters (`perf stat`) and topological release validation (`just publish-check`).
