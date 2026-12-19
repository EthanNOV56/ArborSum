# Changelog

All notable changes to **ArborSum** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.3] - 2026-12-19

### Changed

- Raised the minimum versions of `linearspan-core` and `linearspan-blas` from 0.1.0 to 0.1.2.

### Fixed

- Restored single-threaded `push_pass1` throughput for packed `f32` columns while preserving zero-copy sampling of sliced columns (#9).

## [0.1.2] - 2026-12-19

Version 0.1.1 was tagged and its release was cancelled before upload. This release includes the LinearSpan migration.

### Fixed

- CART, Random Forest and Extra Trees now compare regression gains against a noise floor relative to the sampled root variance. Small targets retain informative splits (#1).
- L1 and Quantile renew smoothing parents and monotone bounds in residual units. The quadratic `reg_lambda` penalty applies only to split selection for these objectives (#2).
- Early stopping considers the zero-tree baseline and retains the best complete validation prefix even when the iteration budget runs out. Importances reflect only the retained trees (#3).

### Added

- `ColMajorView::try_new_strided` borrows padded columns. Both GBDT growth policies accept depth zero. Automatic thread pools respect `RAYON_NUM_THREADS` and run inline inside an ArborSum dispatch (#5).
- `TreeEnsemble` and `GbdtModel` support allocation-free sequential row-major prediction for both `f32` and `f64` inputs without a thread pool (#7).

### Changed

- `arborsum-core` uses `linearspan-core` and `linearspan-blas` 0.1 for aligned buffers, matrix views, widening and tiled inference. Streaming quantization now samples strided column blocks directly.
- TreeSHAP dot products and forest feature-importance updates use fused multiply-add. The reduction order can change low bits compared with 0.1.0. Tree traversal and per-row prediction order are unchanged.

## [0.1.0] - Initial Public Release

First complete pure-Rust, CPU-first, zero-external-dependency release spanning all five publishable workspace crates (`arborsum-core`, `arborsum-gbdt`, `arborsum-forest`, `arborsum-shap`, `arborsum`) and the development benchmark/oracle harness (`arborsum-bench`).

### Added

#### `arborsum-core` (L0 — Foundational Runtime, Storage, Kernels, IR, & Codecs)
- **Strict Configuration & Structured Errors:** Non-clamping validated configs (`BoostingConfig`, `BinningConfig`, `TreeGrowthConfig`, `RegularizationConfig`, `GossConfig`, `ParallelismConfig`, `DeterminismConfig`, `ObjectiveSpec`) returning structured `ArborError` diagnostics (`InvalidConfig`, `ShapeMismatch`, `InvalidFloat`, `InvalidData`, `Io`).
- **Deterministic PRNGs & Canonical Synthetic Workloads:** Pure-Rust `SplitMix64` and `Xoshiro256PlusPlus` (with $2^{128}$ `jump` and `fork_stream`) plus five deterministic synthetic benchmark generators (`DenseRegression`, `DenseBinary`, `StreamingQuantPanel`, `WideSparseEfb`, `CategoricalRich`).
- **Topology-Aware Parallel Runtime & Cache-Aligned Arenas:** Linux sysfs/affinity `CpuTopology` excluding off-ring L3-less cores from auto-detected thread counts; zero-allocation spin-then-park `ThreadPool`; 64-byte/128-byte `CacheLineAligned` and `CachePadded`; strict-provenance `AlignedVec<T, ALIGN>`; pre-allocated `HistogramPool`, `DoubleIndexBuf`, `OrderedGradBuf`, `PerThreadScratch`, and `TrainingScratchArena`.
- **Numerically Hardened Streaming Quantization:** IEEE-754 `-0.0 -> +0.0` `canonicalize_f64`, overflow-free 1-ULP `safe_upper_bound_midpoint`, `NumericalBinMapper` and `CategoricalBinMapper` with dedicated `missing_bin = Some(num_bins - 1)`, adaptive dense/sparse Algorithm R `ReservoirSampler`, and compile-time two-pass `StreamingRowBlockBuilder` / `StreamingQuantizer`.
- **Polymorphic Quantized Storage, EFB, & Row-Major Fast Path:** 64-byte aligned `FeatureColumn` (`Trivial`, `DenseU4`, `DenseU8`, `DenseU16`, `SparseU8`, `SparseU16`); deterministic greedy conflict-graph `build_efb_bundles` with unified `most_freq_bin` bijection and dense-bundle byte profitability guard; 64-byte aligned `RowMajorMultiValBin` (`DenseU8`, `DenseU16`, `SparseU16`, `SparseU32`) with zero-copy `colsample_bytree` filtering.
- **Branchless Scalar & AVX2 Partitioning and Histogram Kernels:** Zero-allocation `DataPartition` with `0`-ULP `Scalar == Avx2` parity across dense, sparse, nibble-packed, and EFB-bundled columns; 4-buffer stack-unrolled dense and 3-tier sparse histogram builders; squared-guard AVX2 histogram subtraction with `2^20` cancellation detection (`SubtractionStatus::NeedsRecompute`); overflow-safe objective micro-kernels for all nine GBDT losses plus regularized weighted quantile/median leaf solver.
- **Universal Flat Tree IR & High-Throughput CPU Inference:** 32-byte cache-aligned `TreeNode`, cold `TreeNodeStat`, cycle-free `FlatTree`, and `TreeEnsemble` supporting `PostTransform::{Identity, Sigmoid, Exp, Softmax}`, extended interop routing flags (`FLAG_STRICT_LT`, `FLAG_ZERO_AS_MISSING`, `FLAG_CAT_RIGHT_BITSET`), safe stack-resident branchless `FlatArrayTree<6>`, 8-row deep ILP, constant-stump fast path, and `ColMajor` stack-tile batch transpose with `0`-ULP `single == 1T == NT` parity.
- **Zero-Dependency Native & Cross-Framework Codecs:** `.arbor` v1 little-endian binary format with IEEE 802.3 CRC-32 integrity trailers, Section 3 GBDT metadata framing, and anti-OOM pre-allocation checks; strict pure-Rust RFC-8259 JSON parser/writer (`MAX_JSON_DEPTH = 64`, `0`-ULP shortest round-trip `f64`); exact bidirectional LightGBM v4 `.txt` and XGBoost v3.5.0 `.json` import/export codecs.

#### `arborsum-gbdt` (L1 — `#![forbid(unsafe_code)]` Histogram GBDT)
- **Unified Leaf-Wise & Depth-Wise Trainer:** Zero-allocation `GbdtWorkspace`, `GbdtBooster`, and `GbdtModel` with L1-dTLB cost-model switching (`ParallelMode::{Auto, ForceColWise, ForceRowWise}`), LPT dynamic work-stealing with `O(1)` sparse/constant-leaf skips, `sub_depth < 8` cancellation-guarded histogram subtraction, and `0`-ULP `1T == NT == ForceColWise == ForceRowWise == Auto` determinism.
- **Complete 9-Objective Suite & Extensibility:** `L2`, `L1` (regularized weighted median leaf renewal), `Huber`, `Quantile` (regularized weighted quantile leaf renewal), `Poisson`, `Tweedie`, `BinaryLogLoss`, `MulticlassSoftmax`, `LambdaRank` (`NDCG@k`), plus user-extensible `Objective` and `Metric` traits with 10 built-in deterministic metrics (`Rmse`, `Mae`, `HuberLoss`, `QuantileLoss`, `PoissonDeviance`, `TweedieDeviance`, `BinaryLogLoss`, `BinaryAuc`, `MulticlassLogLoss`, `NdcgAtK`).
- **Industrial Split Finding & Training Controls:** Exact Fisher `O(K log K)` optimal categorical partitioning with complement-aware raw-float bitset encoding, `O(N)` tie-immune GOSS, monotone constraints (across both Newton and quantile-renewed objectives with `0` global violations), packed-`u64` whole-path interaction constraints, `path_smooth`, sample weights, `init_score`, incremental `EvalSet` early stopping, and native `.arbor` / JSON / LightGBM / XGBoost serialization.

#### `arborsum-forest` (L1 — `#![forbid(unsafe_code)]` CART, Random Forest, ExtraTrees, & Isolation Forest)
- **Four Tree-Ensemble Families:** `CartRegressor`, `CartClassifier`, `RandomForestRegressor`, `RandomForestClassifier`, `ExtraTreesRegressor`, `ExtraTreesClassifier`, and continuous raw-float `IsolationForest` — all emitting native `TreeEnsemble` models compatible with `.arbor`/JSON/LightGBM/XGBoost codecs and `arborsum-shap`.
- **Numerical Rigor & Zero-Alloc Execution:** Exact `f64`-centered cancellation-free MSE split gain, factored `Gini` and base-2 `Entropy` criteria (`K <= 4096`), optimal Fisher/Breiman (`K = 2`/regression) and exact/equivariant multiclass categorical partitioning, monotone `DoubleIndexBuf` multinomial bootstrapping, adaptive dual-path `mtry` vs smaller-child subtraction, exact row-parallel `0`-ULP Out-of-Bag (OOB) predictions & scores, normalized Mean Decrease in Impurity (MDI), and continuous `IsolationForest` with 65-entry compile-time harmonic LUT + Euler-Maclaurin $c(n)$.

#### `arborsum-shap` (L1 — `#![forbid(unsafe_code)]` Exact TreeSHAP Interpretability)
- **Three Exact TreeSHAP Algorithms over Universal `&TreeEnsemble`:**
  - **Gauss-Legendre Quadrature Linear TreeSHAP (`TreeShapAlgorithm::Linear`):** Exact `O(T * L * ceil(D / 2))` attributions with positive-weight quadrature (`kappa = 1.0`) and analytically cancelled hot-to-cold divergence edges.
  - **Division-Free Path-Dependent TreeSHAP (`TreeShapAlgorithm::PathDependent`):** Exact `O(T * L * D^2)` unscaled-polynomial algorithm with repeated-feature `UNWIND + EXTEND` and zero divisions by `zero_fraction`.
  - **Exact Interventional TreeSHAP (`InterventionalTreeShapExplainer`) & Empirical Background Cover (`TreeShapExplainer::from_background_cover`):** Explains any `TreeEnsemble` including `stats == None` imported XGBoost `.json` models.
- **Pairwise Interactions & Zero-Allocation Batch Evaluation:** Symmetric `p x p` SHAP interaction matrices (`explain_interactions_block_into`), pre-allocated per-thread `ShapWorkspace`, and checked `ShapOutputLayout` / `ShapInteractionLayout` buffer geometries.

#### `arborsum` (L2 Facade), Documentation, & Governance
- Unified `arborsum` facade re-exporting all L0 and L1 crates with `#![forbid(unsafe_code)]`.
- Production 3-pillar documentation architecture under [`docs/`](docs/README.md) (User Guide, Verification & Benchmarks, Developer Specifications/Algorithms/ADRs), per-crate `README.md`s, and caller-first GitHub Issue Forms under `.github/ISSUE_TEMPLATE/`.
