# System Architecture Overview

ArborSum is architected as a strictly acyclic, pure-Rust multi-crate workspace built around one shared low-level foundation (`arborsum-core`) and one universal tree intermediate representation (`FlatTree` / `ObliviousTree` / `TreeEnsemble`).

---

## 1. Layered Workspace Dependency Graph

```text
                    +------------------------+
                    |    arborsum (L2)       |   #![forbid(unsafe_code)]
                    |  Public Facade Crate   |   workspace dependencies only
                    +-----------+------------+
                                |
          +---------------------+---------------------+
          |                     |                     |
          v                     v                     v
+-------------------+ +-------------------+ +-------------------+
| arborsum-gbdt(L1) | |arborsum-forest(L1)| | arborsum-shap(L1) |
| Histogram GBDT    | | CART/RF/ET/IsoFor | | Exact TreeSHAP    |
| forbid(unsafe)    | | forbid(unsafe)    | | forbid(unsafe)    |
+---------+---------+ +---------+---------+ +---------+---------+
          |                     |                     |
          +---------------------+---------------------+
                                |
                                v
                    +------------------------+
                    |   arborsum-core (L0)   |   #![deny(unsafe_code)]
                    | Runtime, Arena, Quant, |   13 audited unsafe files
                    | AVX2/512, Tree IR, IO  |   linearspan-core/blas 0.1.6
                    +------------------------+
                                ^
                                | (dev-only, publish = false)
                    +------------------------+
                    |  arborsum-bench (Dev)  |   clap, serde, serde_json
                    +------------------------+
```

### Enforced Workspace Invariants
1. **Acyclic single-direction dependencies:** L1 crates (`arborsum-gbdt`, `arborsum-forest`, `arborsum-shap`) depend ONLY on `arborsum-core` and never on one another. Because every trainer produces `arborsum_core::TreeEnsemble` and `arborsum-shap` consumes `&arborsum_core::TreeEnsemble`, cross-crate interoperability requires zero coupling between algorithm crates.
2. Only `arborsum-core` imports LinearSpan. The workspace enables runtime SIMD dispatch in `linearspan-blas` and keeps Rayon and Serde disabled. The complete production graph uses pure Rust 2024 with MSRV 1.89.
3. **Strict `unsafe` quarantine:** L1 and L2 crates enforce `#![forbid(unsafe_code)]`. `arborsum-core` enforces `#![deny(unsafe_code)]` at crate root, permitting scoped `#[allow(unsafe_code)]` blocks exclusively inside 13 audited low-level files (detailed in [ADR-001](../decisions/ADR-001-zero-dep-core-and-unsafe-isolation.md)), with zero `_mm512_mask_storeu_{pd,epi32}` store-forwarding hazards and 3-mode Miri strict-provenance verification (`miri`, `miri-avx2`, `miri-avx512`).

---

## 2. End-to-End Data & Execution Pipelines

### 2.1 Training Pipeline (`arborsum-gbdt` & `arborsum-forest`)
```text
RowMajorView / ColMajorView / CsrView (zero-copy RowBlockView)
   │
   ▼  Pass 1: ReservoirSampler (exact global missing/zero counts + quantiles)
   ▼  Pass 2: StreamingQuantizer -> 64B-aligned FeatureColumn (DenseU4/U8/U16, SparseU8/U16, Trivial)
   ▼  Optional EFB: build_efb_bundles -> FeatureBundle (conflict-colored + byte profitability guard)
   │
   ▼  QuantizedDataset + BinMappers  (or raw RowBlockView for SplitStrategy::Exact / IsolationForest)
   ├──► GbdtWorkspace (zero-alloc arena, Gbdt / Rf / Dart, F32 or F64 GradHess):
   │      • ParallelMode::Auto -> RowMajorMultiValBin (L1 dTLB <= 256 KiB) or ColWise LPT work-stealing
   │      • Histogram accumulation (f32 GradHess or f64 GradHessF64 -> f64 HistBin + u32 counts)
   │      • Guarded subtraction (sub_depth < 32, 2^20 ratio guard -> NeedsRecompute fallback)
   │      • Split evaluation (exact -2*obj(w), Fisher categorical, monotone & interaction constraints)
   │      • DataPartition::split (branchless AVX2/scalar DoubleIndexBuf ping-pong)
   │      • Optional L1/Mape/Quantile leaf renewal & incremental EvalSet early stopping (with rtol)
   │      • BFS FlatTree compilation -> TreeEnsemble (+ GbdtModel metadata, v2 binary/JSON)
   │
   └──► ForestBuilderWorkspace / ExactForestWorkspace / ExactCustomForestWorkspace (zero-alloc):
          • Per-tree forked PRNG streams (0-ULP 1T == NT)
          • Monotone DoubleIndexBuf bootstrapping & optional HonestConfig I_1 / I_2 splitting
          • Histogram (dual-path mtry vs subtraction), SplitStrategy::Exact, or custom ExactSplitRule
          • Optional ForestLeafMembership CSR & SparseKernelWeights, node_impurities()
          • Row-parallel ascending-tree 0-ULP OOB scoring & normalized MDI
          • BFS FlatTree compilation -> TreeEnsemble
```

*Note:* `IsolationForest` intentionally bypasses discrete 255-bin quantization and operates directly on column-major `f64` subsample buffers inside `IsolationBuilderWorkspace`, then emits standard `FlatTree`s with leaf values $(d_\ell + c(n_\ell)) / T$ into a `TreeEnsemble`.

### 2.2 Universal Inference, Serialization, and Explanation Pipeline
```text
                        ┌────────────────────────────────────┐
  GbdtModel ───────────►│                                    │──► .arbor v1 binary (CRC-32)
  FittedForest* ───────►│      arborsum_core::TreeEnsemble   │──► RFC-8259 JSON (0-ULP)
  FittedIsolation ─────►│   (32B TreeNode + TreeNodeStat +   │──► LightGBM v4 .txt
  LightGBM .txt ───────►│         cat_bitsets: Vec<u64>)     │──► XGBoost v3.5.0 .json
  XGBoost .json ───────►│                                    │
                        └─────────┬───────────────┬──────────┘
                                  │               │
                                  ▼               ▼
                      Tiled & Sequential CPU Inference    arborsum-shap
                      • Hybrid Top-6 FlatArrayTree + tail • Gauss-Legendre Linear O(TLD)
                      • 8-row deep ILP / ColMajor tile    • Division-free PathDependent O(TLD^2)
                      • Pool-free *_seq_into & leaf IDs   • Pairwise Interactions
                      • 0-ULP single==seq==1T==NT         • Interventional + Background Cover
```

---

## 3. Memory Alignment & Cache-Hierarchy Architecture

ArborSum aligns hot data structures explicitly to x86_64/aarch64 cache geometry:
- **64-byte alignment (`AlignedVec<T, 64>`, `CacheLineAligned<T>`):** Quantized columns, `RowMajorMultiValBin`, `DoubleIndexBuf`, `OrderedGradBuf`, `HistogramPool`, and `FlatTree::nodes` avoid split-line loads and enable aligned vectorization.
- **128-byte padding (`CachePadded<T>`, `PerThreadScratch<S>`):** Per-thread atomic counters and scratch workspaces are padded to two cache lines to prevent both same-line coherence thrashing and Intel/AMD L2 adjacent-line spatial prefetcher false sharing.
- **16-bin histogram isolation (`FEATURE_BIN_STRIDE = 16`):** Each feature slot in `LeafHistLayout` is padded to a multiple of 16 bins (`16 * 16 B = 256 B` for `HistBin`, `16 * 4 B = 64 B` for `u32` counts), guaranteeing independent features never share a cache line during column-parallel writes.
- **32-byte `TreeNode` (`#[repr(C, align(32))]`):** Exactly two hot nodes fit per 64-byte cache line; cold metadata (`TreeNodeStat`: 32 bytes) is split into a parallel optional slice so inference never pollutes L1d with training/SHAP statistics.

---

## 4. Related Documentation

- [Verification & Differential Oracle Architecture](verification-and-oracles.md)
- [ADR-001: Pure-Rust Core & Strict `unsafe` Isolation](../decisions/ADR-001-zero-dep-core-and-unsafe-isolation.md)
- [ADR-002: Deterministic Histogram, EFB & Cost Model](../decisions/ADR-002-deterministic-histogram-and-efb-architecture.md)
- [ADR-003: Zero-Dependency Interop & Universal Tree IR](../decisions/ADR-003-zero-dep-interop-and-universal-tree-ir.md)
- [Crate Specifications](../specifications/README.md)
