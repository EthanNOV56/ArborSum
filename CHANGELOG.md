# Changelog

All notable changes to **ArborSum** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Breaking Changes

- **`ObjectiveSpec` is now `!Copy` (`Clone` only):** Adding `ObjectiveSpec::MultiQuantile { alphas: Vec<f64> }` carries an owned `Vec<f64>`, so `ObjectiveSpec` derives `Clone` instead of `Copy`. Callers that previously relied on implicit copies should pass `&ObjectiveSpec` or call `.clone()`.
- **`TreeEnsemble` homogeneous storage accessors:** `TreeEnsemble` now stores homogeneous flat or symmetric oblivious trees (`EnsembleTrees`). Direct slice access via `trees()` is replaced by `TreeEnsemble::flat_trees() -> Option<&[FlatTree]>`, `TreeEnsemble::oblivious_trees() -> Option<&[ObliviousTree]>`, and `TreeEnsemble::tree_storage() -> EnsembleTrees<'_>`.
- **Fail-closed `EvalSet` metric guard (`#19`):** Passing an `EvalSet` with `metric: None` when `custom_objective.is_some()` now returns `ArborError::InvalidConfig` instead of silently falling back to a default built-in metric.
- **Native `.arbor` & JSON serialization format bump (`v3`):** Bumped `ARBOR_FORMAT_VERSION`, `TREE_ENSEMBLE_JSON_VERSION`, `GBDT_SECTION_VERSION`, and `GBDT_MODEL_JSON_VERSION` to `3` to encode `ObliviousTree`, multi-output `leaf_values` slabs, `MultiOutputStrategy`, `TreeGrowthPolicy::Oblivious`, and new `ObjectiveSpec` variants. Decoders remain backward-compatible with `v1` and `v2` payloads.
- **New public enum variants:** Added `TreeGrowthPolicy::Oblivious { depth }`, `MultiOutputStrategy::{SeparateTrees, VectorLeaf}`, `ObjectiveSpec::{Gamma, MultiRmse, MultiQuantile, NormalNll}`, `BuiltinMetric::{GammaDeviance, MultiRmse, MultiPinball, NormalNll}`, `EnsembleTrees::{Flat, Oblivious}`, and `SamplingStrategy`.

### Added

- **L0 Oblivious Trees, Vector-Leaf IR, Predict & v3 Codecs (`arborsum-core`):**
  - Added compact symmetric `ObliviousTree` (`depth <= MAX_OBLIVIOUS_DEPTH = 16`, MSB-first level bit indexing), 32-byte `ObliviousSplit`, and `ObliviousLeafStat` alongside a cold `FlatTree::leaf_values` slab (`TreeNode` remains exactly 32 bytes unchanged) and homogeneous `TreeEnsemble` (`EnsembleTrees`, `trees_per_iteration()`).
  - Added `TreeGrowthPolicy::Oblivious { depth }`, `MultiOutputStrategy::{SeparateTrees, VectorLeaf}`, and zero-copy row-subset quantization (`QuantizedDataset::build_subset`).
  - Added branchless scalar & AVX2 `ObliviousTree` and vector-leaf prediction, ensemble-wide `predict_leaf_matrix*`, and non-mutating prefix/range prediction (`predict_block_with_range*`).
  - Upgraded `.arbor` binary and RFC-8259 JSON codecs to v3 (with v1/v2 backward-compatible decode and checked anti-OOM pre-allocation) plus oblivious/vector-leaf interop guards for LightGBM `.txt` and XGBoost `.json`.
- **L1 GBDT Oblivious/Vector-Leaf Training, Multi-Output Objectives, Continuation & Custom Substrate (`arborsum-gbdt`):**
  - Implemented symmetric `Oblivious` and `FlatTree` `VectorLeaf` trainers with `2^20`-guarded histogram subtraction, `0`-ULP `1T == NT` determinism, and zero hot-loop allocations.
  - Added 4 built-in objectives and 4 built-in metrics (bringing totals to 16 objectives and 17 metrics): `Gamma` (`GammaObjective`, `GammaDeviance`, fail-closed on `y <= 0`), `MultiRmse` (`MultiRmseObjective`, `MultiRmse`), `MultiQuantile` (`MultiQuantileObjective`, `MultiPinball`), and `NormalNll` (`NormalNllObjective`, `NormalNll`, scale-invariant zero-variance & `1e-50..1e13` handling).
  - Added zero-copy row-subset training (`FitOptions::with_train_rows`), stateful continuation (`GbdtBooster::fit_continue`), `Objective::validate_config`, reusable `ObjectiveScratch` / `EvalScratch`, `LeafRenewalContext`, and `row_indices` in `TrainingTargets` / `EvalTargets`.
- **L1 Forest Exact ExtraTrees & Extensible Custom Forest Substrates (`arborsum-forest`, `#21`):**
  - Added `SplitStrategy::Exact` support for `ExtraTreesRegressor` and `ExtraTreesClassifier` (`O(m)` per-feature min/max random thresholds).
  - Added node-level `NodeRelabeler` + `IdentityRelabeler` + generic `&Ctx: Sync` and quantized custom forest building (`HistogramSplitRule`, `HistogramCustomForestBuilder`, `HistogramCustomForestWorkspace`, `FittedHistogramCustomForest`).
  - Added `SamplingStrategy` (bootstrap, subsample, stratified, and clustered/paired half-sample `paired_group_size`) with `TreeGroupProvenance`.
  - Added zero-allocation CSR weighted order-statistic queries (`SparseKernelWeights::weighted_quantiles_into[_with_workspace]`, `WeightedQuantileWorkspace`).
- **L1 TreeSHAP Multi-Output & Oblivious Support (`arborsum-shap`):**
  - Extended `TreeShapExplainer` (`Linear`, `PathDependent`, pairwise interactions) and `InterventionalTreeShapExplainer` to native multi-output vector-leaf `FlatTree`s and symmetric `ObliviousTree`s, including exact `0.5 / 0.5` zero-cover handling for empty symmetric cells.
- **L2 Facade, Independent Oracles & Cross-Ecosystem Benchmark Harnesses (`arborsum`, `arborsum-bench`):**
  - Re-exported all `v0.3` L0/L1 types, enums, traits, and modules (`histogram_custom`, `sampling`) at top-level `arborsum::` and in `arborsum::prelude`.
  - Added independent brute-force and adversarial numerical oracle test suites across core, GBDT, forest, and SHAP.
  - Added portable cross-ecosystem benchmark harnesses (`bench-v02`, `bench-rivals`, `bench-r-rivals`, `bench-rivals-ext`), a tracked `uv` Python rival lockfile, and embedded `RunEnvironment` hardware/git provenance manifests in all benchmark reports.
  - Codified the portability & anti-overfitting red line (`AGENTS.md` §1.5) and 3-tier oracle/benchmark governance (`AGENTS.md` §5).

### Performance

- **LinearSpan `0.1.5` & Forest Impurity Fast Path (`arborsum-core`, `arborsum-forest`):**
  - Upgraded `linearspan-core` and `linearspan-blas` to `0.1.5` and added inline short-slice scalar class-weight accumulation in `arborsum-forest::impurity` (`M1`) with regression guards (`M2`).
  - Accelerated exact `Entropy` / `EntropyLn` split evaluation with certified touched-class `x * ln(x)` caching.
- **Parallel Runtime, SIMD Histograms, Streaming Quantization & CPU Inference (`arborsum-core`, `#24`):**
  - Upgraded `ThreadPool` to `DEFAULT_SPIN_ITERS = 32_768` with three-phase adaptive spin/yield/park backoff, 128-byte `CachePadded` per-worker `done_epoch` lines, and selective pool dispatch.
  - Added zero-fault `DenseF32` reservoir buffering and parallel tiled Pass-1 ingestion in `binning/reservoir.rs`, accelerating `push_pass1` `6.94×–8.26×` at `14T` (`1.31 ms` `ColMajor` packed/strided, `1.22 ms` `RowMajor`, `0.992×` packed/strided parity) and cutting `250k×64` `1T` peak RSS `26%` (`182 -> 134 MiB`).
  - Accelerated CPU inference with guided dynamic dispatch, 1-indexed unrolled `FlatArrayTree`, 2D L1d-tiled AVX2 `f32` inference, AVX2 Top-6 hybrid spill + compact `<128` path, stack-resident `16B` `CompactNodeF32` deep-tree (`d >= 12`) representation, branchless `narrow_threshold_f64_to_f32_le_const` + Level-6 AVX2 `vpermd`/`vpermps` (eliminating hardware gathers), work-proportional small-row parallel dispatch (`infer_flat_min_grain`), `NO_NAN` AVX2 micro-batch `FlatTree` prediction (`B=64` `21.63 µs`, beating `lleaves` `27.43 µs`; `100k` offline `2.78 ms` / `35.9 Mrows/s`, `+33%` NT), parallel 8×8 batched `u32`-transpose `predict_leaf_matrix_into` (`0.336 ms` `14T`, `5.04×` speedup, `119.2 Mrows/s`), chunk-amortized tree batching, native `f32` `ColMajor` predict, shared-topology multiclass predict, adaptive L1d tree batching, and accelerated `STRICT_LT` evaluation.
  - Fixed indexed AVX2 histogram store-forwarding stalls and added prefetch + `u4` spills and a `u4 f64` fast path.
- **GBDT Training & Multi-Output Scaling (`arborsum-gbdt`, `#24`):**
  - Accelerated EFB multiclass training, wide reservoir quantization, quantile leaf renewal, Poisson split/`exp` kernels, LambdaRank `14T` scaling, `ForceRowWise` deterministic merge, and cost-aware GBDT thread scaling.
  - Unified 2-stripe and 4-stripe `ColWise` histogram accumulation across deterministic and non-deterministic paths with an L1d `Auto` threshold (`1M×32` `binary` `nondet` `867.3 ms < det`, `1M×32` `l2` `690.5 ms`, Covertype LeafWise `1,470.8 ms` beating LightGBM `1,824.1 ms`), added a first-principles cost-modeled `ParallelClassBatcher` for barrier-bound `SeparateTrees` multi-class rounds (`48.5 / 47.7 ms` beating CatBoost `53.6 / 49.7 ms`), and specialized `Oblivious` `K`-output kernels (Covertype `Oblivious` Vector-Leaf `590.1 ms` `1.72×` vs CatBoost & `98.8–104.2 Mrows/s`; `normal-nll` `1T` `231.0 ms` beating CatBoost `264.0 ms`).
  - Parallelized `VectorFlatState` histogram building, fused subtraction + split scanning, `MultiQuantile` leaf renewal, and L1d-tiled score updates (`4.9×–7.3×` `14T` speedup on `flattree-vl-mc7` and `MultiRMSE`/`MultiQuantile`/`NormalNLL`).
- **Forest Kernel Weights, CART & Exact RF/ET (`arborsum-forest`):**
  - Replaced per-query sorting and serial CSR concatenation in `ForestLeafMembership::kernel_weights_into` with a two-level hierarchical bitset SPA (`KernelSpa`), dynamic work-stealing over 8-aligned query blocks, and parallel Pass-2 CSR scatter (`2.2×–2.5×` `1T` and `4.2×–6.1×` `14T` faster on `1k×8k, 200t`, `17.5×–20.9×` vs R `grf`).
  - Added work-proportional thread sizing (`hist_cart_node_threads` and `cart_one_shot_pool`) to single-tree Histogram CART (eliminating negative `0.95×` `14T` scaling on `4096×16`).
  - Enabled `packed_mult` for multiclass Exact RF/ExtraTrees and upgraded OOB scoring to 64-row-word-aligned tree-major dynamic work-stealing (`1.35×–1.50×` faster multiclass Exact RF/ET).
- **TreeSHAP (`arborsum-shap`, `#24`):**
  - Added `u64` bitmask-batched 64-background-row `InterventionalTreeShapExplainer` (`10.11 / 1.23 ms`, `10.0×` `1T` / `12.9×` `14T` speedup, `167.6×` vs `shap-cpp`), pre-flattened `LinearHotNode` + L1d row-tiling (`-27%` `linear-treeshap` on synthetic and `-25%..-34%` on California Housing), and 8-row branchless `from_background_cover` calibration (`3.05×` `1T` / `2.22×` `14T` speedup).
  - Added 56-byte cache-compact `PdHotNode` pre-flattening + penultimate-fused `ObliviousTree` walker + L1d row-tiling for `PathDependent` (`1.55×–1.74×` `1T`, beating `shap-cpp` even in $O(TLD^2)$ mode) and fused single-visit pre-flattened Step-1/Step-2 + L1d row-tiling for pairwise `Interactions` (`1.59×–1.73×` `1T`, `18.5×` vs `shap-cpp`, exact `0.00e0` symmetry).
  - Added single-pass pairwise interaction decomposition, two-leaf parent fusion, and complexity-aware parallel SHAP grain sizing.

### Fixed

- **Exact CART Parallel Scratch Bounds (`#22`, `arborsum-forest`):** Aligned Exact CART parallel scratch bounds and added work-proportional thread sizing.
- **LambdaRank Numerical Formulation (`arborsum-gbdt`):** Corrected LambdaRank to exact 1× diagonal Hessian, Burges score-gap weighting, and `ln_1p` query normalization.
- **Benchmark Harness Accuracy & Diagnostics (`arborsum-bench`):** Eliminated a `serde_json` 1-ULP midpoint test flake in `bench_v02`, accounted for upstream `shap` C++ `f32` interventional kernels while gating ArborSum `f64` efficiency, split XGBoost SHAP cover-calibration timing from pure explanation timing, and matched `normal-nll` topology to `Oblivious(6)` `VectorLeaf` against CatBoost `RMSEWithUncertainty`.

## [0.2.1] - 2026-12-20

### Performance

- **GBDT Training, Split Scanning & Multiclass Scaling (`arborsum-core`, `arborsum-gbdt`):**
  - Eliminated per-bin `sqrt`/division in unconstrained numerical split scanning and fused lock-free histogram subtraction + split evaluation into a single barrier epoch.
  - Added single-entry AVX2 `_mm256_div_pd` full-feature unconstrained numerical split scanning (`scan_unconstrained_numerical_split`, `UnconstrainedSplitWinner`) with unconditional `0`-ULP `Scalar == Avx2` and `fast_unconstrained == general` parity across cancellation and subnormal edge cases.
  - Added native single-pass 4-buffer AVX2 `ForceColWise` deterministic histogram accumulation (`FourBufAccum`), 64-byte cache-line-aligned `HistWorkUnit` work stealing, parallel 64-byte-slab-disjoint score accumulation, a 16k-row parallel partition dispatch threshold, and multiclass Softmax per-row `exp` caching with single-epoch dynamic work-stealing `wave_reduce_3`.
- **CPU Inference (`arborsum-core`):**
  - Added portable hybrid Top-6 `FlatArrayTree` + sparse tail inference preserving `0`-ULP `single == seq == 1T == NT` parity.
- **TreeSHAP (`arborsum-shap`):**
  - Precomputed division-free edge quadrature tables, tightened `TreeShapAlgorithm::Auto` to dispatch `PathDependent` only for `max_depth <= 1` (`Linear` for `max_depth >= 2`), and added dynamic row tiling for parallel batch explanations.
- **Exact Random Forest (`arborsum-forest`):**
  - Switched Exact RF feature storage to native 4-byte `f32` columns, packed 8-byte `(f32, u32)` radix sort keys, and selective presorting.

### Changed

- **GBDT Determinism Contract Clarification:** Under `deterministic = true`, ArborSum guarantees `0`-ULP `1T == NT` bit-exactness within each `ParallelMode` (`ForceColWise`, `ForceRowWise`, and `Auto` matching its active thread-count-independent deterministic family), with cross-mode numerical parity between `ForceColWise` and `ForceRowWise`.
- **Targeted `unsafe` Engineering Policy (`AGENTS.md` §3):** Clarified that targeted `unsafe` is permitted in vetted performance-critical modules strictly when `--release` A/B profiling demonstrates measurable speedup, `unsafe` is isolated under `#![deny(unsafe_code)]` with complete `// SAFETY:` proofs, a `0`-ULP scalar oracle passes differential tests, and Miri strict-provenance (`+avx2` where applicable) passes cleanly.

## [0.2.0] - 2026-12-20

### Added

- **Native `f64` Targets, Sample Weights & Opt-In `f64` Gradient Precision (#4):**
  - Added `FloatSlice`, `TargetSlice`, `WeightSlice`, `FloatSliceIter`, `GradHessF64` (`#[repr(C, align(16))]`), `GradHessPrecision::{F32, F64}`, `OrderedGradBufF64`, and `*_f64` histogram/objective kernels in `arborsum-core` with zero double-allocation and untouched default `F32` AVX2 hot paths.
  - Added `f64` target/weight training and evaluation paths across `arborsum-gbdt` (`fit_row_major_f64*`, `fit_block_f64*`, `EvalSet::from_row_major_f64`, `Objective::compute_gradients_f64`, `metrics::*_f64`) and `arborsum-forest` (`fit_row_major_f64`, `fit_block_f64*`, `fit_quantized_f64*`, `ForestFitOptions::with_sample_weight_f64`).
  - Added shift-invariant deterministic `weighted_mean_f64_deterministic` and scale-relative `huber_init_score_slice` eliminating cancellation at `+1e13` offsets and `1e-50` micro-scales.
- **GBDT Parity Objectives & Boosting Modes (#8):**
  - Added `ObjectiveSpec::Mape` (`MapeObjective`, `Mape` metric, `metrics::mape[_f64]`) with `max(1.0, |y|)` denominator guard and zero-allocation weighted-median leaf renewal.
  - Added `ObjectiveSpec::MulticlassOva { num_classes }` (`MulticlassOvaObjective`, `MulticlassOvaLogLoss`, `MulticlassError`, `PostTransform::Sigmoid` for `num_outputs >= 3`, and LightGBM `.txt` `multiclassova` import/export) with `0`-ULP parity against `K` independent binary GBDTs.
  - Added `ObjectiveSpec::XeNdcg { ndcg_truncation }` (`XeNdcgObjective`) with argmax-split 3rd-order Neumann operator, underflow-safe tail-softmax shift, stateless `1T == NT` `xendcg_query_rng`, and `eval_ndcg_loss[_with_scratch]`.
  - Added `BoostingType::{Gbdt, Rf, Dart(DartConfig)}` with `TreeEnsemble::scale_tree` / `scale_all_trees`, `FlatTree::scale_leaves`, zero-drift running-average `Rf` tracking, deterministic `Dart` dropout, and `0`-ULP `Gbdt` boundary parity.
- **Honest Forests, Leaf Membership & Sparse Kernel Weights (#6):**
  - Added `HonestConfig` (disjoint structure $I_1$ / estimation $I_2$ subsampling with reverse post-order empty-leaf pruning), `ForestLeafMembership` (compact two-level CSR), and `SparseKernelWeights` (`kernel_weights_row_{f32,f64}_into`, `kernel_weights_block[_with_pool|_seq]`) with `0`-ULP `1T == NT == seq` parity.
- **Exact Numerical Splitting & Custom Exact Split Rules (#10, #11):**
  - Added `SplitStrategy::{Histogram, Exact}` and reusable `ExactForestWorkspace` with hybrid presort / L1d per-node exact splitters, exact tie grouping, reverse suffix sums, overflow-safe `safe_upper_bound_midpoint`, and full `NaN` routing.
  - Added statically dispatched, zero-allocation custom exact forest building (`ExactSplitRule`, `NodeSplitContext`, `SortedNumericalFeature`, `NumericalSplitChoice`, `TreeSampleSplit`, `CustomFitError`, `ExactCustomForestBuilder`, `ExactCustomForestWorkspace`, `FittedExactCustomForest` with `into_parts()`).
- **Leaf-ID Routing & Pool-Free Sequential Prediction Across All Layouts (#12, #17):**
  - Added `FlatTree::leaf_node_indices`, `FlatTree::predict_leaf_block_seq_into`, and `FlatTree::visit_leaf_block_seq` with strided `ColMajorView` padding exclusion and zero heap allocations.
  - Extended allocation-free pool-free `*_seq_into` prediction to `RowBlockView`, `ColMajorView` (`f32`/`f64`), and `CsrView` (`f32`/`f64`) across `TreeEnsemble`, `GbdtModel`, and all 7 fitted `arborsum-forest` models with `0`-ULP parity against `ThreadPool::new(1)`.
- **Early-Stopping Relative Tolerance, Zero-Clone Extraction & Pre-Flight Memory Estimation (#13, #14, #15a):**
  - Added `EarlyStoppingTracker::{with_rtol, rtol}` and `FitOptions::with_early_stopping_rtol`.
  - Added `GbdtModel::into_ensemble(self) -> TreeEnsemble` and symmetric `into_ensemble` across all 7 fitted `arborsum-forest` models.
  - Added `TrainingMemoryEstimate`, `estimate_training_memory`, `estimate_training_bytes`, `estimate_quantized_training_memory`, `GbdtBooster::{estimate_training_memory, estimate_training_bytes}`, `QuantizedDataset::estimate_quantization_bytes`, `ArenaSpec::estimated_bytes_for_precision`, `HistogramPool::estimated_bytes`, and `DataPartition::estimated_bytes`.
- **Forest Parity Enhancements (#18):**
  - Added `max_depth: Some(0)` root-stump support (`0..=64`) across all forest families including `IsolationForest`.
  - Enabled OOB scoring when `bootstrap == false` with `max_samples < 1.0`.
  - Added single-class binary fold support (`K = 2`) and opt-in `soft_binary_targets`.
  - Added natural-log `ClassificationCriterion::EntropyLn` (`binary_weighted_entropy_ln`, `multiclass_weighted_entropy_ln`).
  - Added opt-in `zero_gain_balanced_tiebreak` for symmetric zero-gain splits.
  - Added subtraction-free Huygens `node_impurities()` / `tree_node_impurities(tree_idx)` across fitted forests.
  - Added symmetric `fit_block[_f64|_targets]_with_pool` and `fit_quantized[_f64|_targets]_with_pool` across all forest families.
- **L2 `arborsum` Facade Symmetry:**
  - Re-exported all new L0/L1 types, enums, traits, functions, and `metrics`/`exact`/`membership` modules at top-level `arborsum::` and in `arborsum::prelude` (keeping `Result` out of `prelude`).

### Changed

- **LinearSpan `0.1.4` Migration (#16):** Upgraded `linearspan-core` and `linearspan-blas` to `0.1.4` (adopting the `0.1.3` shared APIs and `0.1.4` BLAS kernel improvements) and consolidated aligned buffers, matrix views, vector arithmetic, norms, widening, and tile transpose onto shared LinearSpan primitives while keeping ArborSum's thread pool and unsafe isolation intact.
- **Breaking — GBDT Serialization Version Bump (`v1 -> v2`):** Bumped `GBDT_SECTION_VERSION` and `GBDT_MODEL_JSON_VERSION` from `1` to `2` to serialize `GradHessPrecision`, `BoostingType`/`DartConfig`, and the new `#8` `ObjectiveSpec` variants. Decoders remain backward-compatible with `v1` `.arbor` and JSON payloads.
- **Breaking — Custom `Objective` & `Metric` Target Slices:** `TrainingTargets::targets` and `EvalTargets::targets` (and `EvalSet::targets`) now carry `FloatSlice<'a>` instead of `&'a [f32]` to support both `f32` and `f64` targets without copies.
- **Breaking — `bin_mappers()` Option Return:** Fitted supervised forest models now return `bin_mappers() -> Option<&BinMappers>` (`None` when fitted with `SplitStrategy::Exact`).
- **Breaking — Zero-OOB Behavior:** When a row has zero out-of-bag trees (or no row is out-of-bag), forest OOB predictions return `NaN` for those rows and `oob_score()` returns `Some(f64::NAN)` instead of `Err`.
- **Breaking — New Enum Variants:** Added `ObjectiveSpec::{Mape, MulticlassOva, XeNdcg}`, `BoostingType::{Gbdt, Rf, Dart}`, `ClassificationCriterion::EntropyLn`, `GradHessPrecision::{F32, F64}`, and `SplitStrategy::{Histogram, Exact}`.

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
