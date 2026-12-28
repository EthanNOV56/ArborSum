# Specification: `arborsum-core` (L0)

- **Crate:** `crates/arborsum-core` (`version = "0.3.0"`, `edition = "2024"`, `rust-version = "1.89"`)
- **Dependencies:** `linearspan-core` and `linearspan-blas` (`0.1.6`) with runtime SIMD dispatch, no Rayon or native BLAS
- **Safety Policy:** `#![deny(unsafe_code)]` at crate root; scoped `#[allow(unsafe_code)]` strictly limited to 13 audited files (`arena/{scratch,zeroable}.rs`, `parallel/pool.rs`, `partition/simd_x86.rs`, `kernels/{simd_x86,simd_avx512,math,vector_hist,forest_hist,shap_simd}.rs`, and `tree/{mod,predict,predict_avx512}.rs`) with zero `_mm512_mask_storeu_{pd,epi32}` store-forwarding hazards (see [ADR-001](../decisions/ADR-001-zero-dep-core-and-unsafe-isolation.md)).

---

## 1. Error & Primitive Types (`error`, `types`, `rng`, `config`)

### `error`
- `ArborError` (`Clone, Debug, PartialEq`, implements `std::error::Error`):
  - `InvalidConfig { field: &'static str, reason: String }`
  - `ShapeMismatch { context: &'static str, expected: usize, actual: usize }`
  - `InvalidFloat { context: &'static str, index: usize, value: f64 }`
  - `InvalidData { context: &'static str, reason: String }`
  - `Io { context: &'static str, message: String }`
- `pub type Result<T> = core::result::Result<T, ArborError>;`

### `types`
- `FloatSlice<'a>` (`F32(&'a [f32]) | F64(&'a [f64])`), `TargetSlice<'a>`, `WeightSlice<'a>`, `FloatSliceIter<'a>`: zero-copy target/weight slice views with `.len()`, `.at_f64(i)`, `.iter_f64()`.
- `GradHess` (`#[repr(C)]`, 8 bytes, align 4): `{ grad: f32, hess: f32 }`, `.is_finite()`.
- `GradHessF64` (`#[repr(C, align(16))]`, 16 bytes, align 16): `{ grad: f64, hess: f64 }`, `.is_finite()`, `Zeroable`.
- `GradSample`: sealed precision trait unifying `GradHess` and `GradHessF64` (`from_f64_checked`).
- `HistBin` (`#[repr(C, align(16))]`, 16 bytes, align 16): `{ sum_grad: f64, sum_hess: f64 }`, `.zero()`, `.accumulate(GradHess)`, `.accumulate_f64(GradHessF64)`, `.add_assign(HistBin)`, `HistBin::subtract(parent, sibling)`.
- `FeatureKind`: `Numerical` | `Categorical { cardinality: u32 }`.

### `rng`
- `SplitMix64`: deterministic 64-bit PRNG used for seeding.
- `Xoshiro256PlusPlus`: deterministic 256-bit PRNG with `from_seed`, `next_u64`, $2^{128}$ `jump`, `fork_stream(stream_id)`, `next_f64`, `next_f32`, `next_normal_pair` (Marsaglia polar, avoiding libm `sin`/`cos` drift), and unbiased `next_usize_below`.

### `config`
Strict, non-clamping validated structures (`validate(&self) -> Result<()>`):
- `ParallelMode` (`Auto`, `ForceColWise`, `ForceRowWise`), `ParallelismConfig { num_threads: Option<usize>, mode: ParallelMode }` (`Some(0)` rejected).
- `DeterminismConfig { seed: u64, deterministic: bool, deterministic_row_block_size: usize }` (block size must be non-zero multiple of 32; default `2048`).
- `BinningConfig` (`max_bin` in `2..=65535`, `min_data_in_bin >= 1`, `subsample_for_bin >= 1`, `max_efb_conflict_rate` in `[0.0, 0.5)`, `sparse_threshold` in `(0.0, 1.0]`).
- `TreeGrowthPolicy`: `LeafWise { num_leaves: 2..=131_072, max_depth: Option<0..=64> }` | `DepthWise { max_depth: 0..=30, max_leaves: Option<>=2> }` | `Oblivious { depth: 0..=16 }`.
- `MultiOutputStrategy`: `SeparateTrees` | `VectorLeaf`.
- `TreeGrowthConfig`, `GossConfig` (`top_rate > 0`, `other_rate > 0`, `top_rate + other_rate < 1`), `RegularizationConfig`, `GradHessPrecision::{F32, F64}`, `DartConfig`, `BoostingType::{Gbdt, Rf, Dart(DartConfig)}`, `ObjectiveSpec` (all 16 objectives: `L2`, `L1`, `Mape`, `Huber`, `Quantile`, `Poisson`, `Gamma`, `Tweedie`, `BinaryLogLoss`, `MulticlassSoftmax`, `MulticlassOva`, `MultiRmse`, `MultiQuantile`, `NormalNll`, `LambdaRank`, `XeNdcg`; `Clone`), `BoostingConfig` (cross-validates `goss` vs `subsample < 1.0`, `Rf` subsampling/no-GOSS, `Dart` no-GOSS/no-early-stopping, `path_smooth > 0.0` vs `min_child_samples >= 2`, `monotone_constraints` in `{-1, 0, 1}`, non-empty `interaction_constraints`, `early_stopping_rounds >= 1`).

---

## 2. Parallel Runtime & Aligned Arenas (`parallel`, `arena`)

### `parallel`
- `CpuTopology::detect()`: portable 3-tier topology discovery (Linux sysfs + `x86_64` CPUID SMT/L1d/L2 + fallback) reporting `online_cpus`, `allowed_cpus`, `l3_coherent_cpus`, `off_ring_cpus`, physical cores, and per-thread effective L1d/L2 cache sizes; `default_num_threads()` excludes off-ring L3-less cores.
- `CachePadded<T>` (128-byte aligned) and `CacheLineAligned<T>` (64-byte aligned).
- `ThreadPool::from_config` bypasses topology detection for explicit counts. Automatic pools run inline inside ArborSum dispatches. Elsewhere, positive `RAYON_NUM_THREADS` values cap the topology default. Invalid values yield `InvalidConfig` and zero preserves automatic sizing.
- `ThreadPool`: `new`, `with_spin_iters` (`DEFAULT_SPIN_ITERS = 32_768`, `MAX_POOL_THREADS = 4096`), `from_config`, `for_each_range`, `for_each_dynamic`, `broadcast`, `broadcast_up_to`. Scoped execution guarantees zero heap allocations per parallel epoch.

### `arena`
- `Zeroable`: sealed marker trait for safe zero-byte initialization.
- `AlignedVec<T, const ALIGN: usize = 64>`: checked wrapper around `linearspan_core::AlignedVec` (`try_with_capacity`, `try_zeroed`, `try_reserve`, `try_push`, `try_resize`, `try_resize_with`, `try_shrink_to_fit`, `zero_fill`, `try_clone`).
- `HistogramPool`: contiguous 64-byte aligned `HistBin` + `u32` count slots with checked disjoint mutable borrows (`get_two_slots_mut`, `get_three_slots_for_subtract`, `get_three_slots_and_counts_for_subtract`) and `estimated_bytes`.
- `DoubleIndexBuf`: ping-pong 64-byte aligned sample-index buffers (`active`, `scratch`, `swap`, `reset_identity`).
- `OrderedGradBufGeneric<G>`, `OrderedGradBuf`, `OrderedGradBufF64`: 64-byte aligned leaf gradient gather buffers.
- `PerThreadScratch<S>`: 128-byte `CachePadded` per-thread state with scoped parallel disjoint access (`for_each_thread`, `for_each_dynamic`).
- `ArenaSpec` (`estimated_bytes`, `estimated_bytes_for_precision`) & `TrainingScratchArena<S>` (`try_new_with_precision`, `ordered_grads_f64` with zero double-allocation of inactive precision).

---

## 3. Quantization & Polymorphic Dataset Storage (`binning`, `dataset`)

### `binning`
- `canonicalize_f64` (`-0.0 -> +0.0`, preserves subnormals and `NaN`) and `safe_upper_bound_midpoint(a, b)` (guarantees finite `a <= u < b`).
- `BinMapper` (`NumericalBinMapper`, `CategoricalBinMapper`, `BinMapperKind`, `BinLookup`), `BinMappers`: upholds universal `missing_bin = Some(num_bins - 1)` invariant when `has_missing == true`, explicit `BinLookup::UnseenMissing` when `!has_missing`.
- `ReservoirSampler` (`MAX_DENSE_RESERVOIR_CELLS = 4_194_304`): deterministic Algorithm R reservoir sampling with exact global missing and zero counts.
- Two-pass streaming quantizer (`DEFAULT_STREAMING_BLOCK_ROWS = 16_384`): `StreamingRowBlockBuilder` (`push_pass1` → `finish_pass1`) → `StreamingQuantizer` (`push_pass2` → `finish() -> Result<(QuantizedDataset, BinMappers)>`).

### Caller-thread prediction & leaf-ID routing
- `FlatTree::leaf_node_indices(&self) -> &[u32]`: `O(1)` dense leaf ID -> flat node index lookup.
- `FlatTree::predict_leaf_block_seq_into(view, out)` and `FlatTree::visit_leaf_block_seq(view, visitor)`: pool-free, zero-allocation leaf-ID routing across any `RowBlockView` (strictly excluding strided `ColMajorView` padding).
- `TreeEnsemble::predict_{block,row_major_f32,row_major_f64,col_major_f32,col_major_f64,csr_f32,csr_f64}_seq_into(view, raw_margin, out)`: pool-free, zero-allocation caller-thread prediction matching `ThreadPool::new(1)` to `0` ULP across all layouts and transforms.

### `dataset`
- `FloatElement` re-exports `linearspan_core::Float` for `f32` and `f64`. `RowMajorView` and `ColMajorView` borrow a `MatRef`. `CsrView` borrows `CsrStorage` with a relative `indptr[0]` base for constant-time slicing. All enforce nonempty dimensions within `u32` and preserve missing values.
- `ColMajorView::try_new_strided` checks `col_stride >= n_rows` and uses checked arithmetic for the minimum length `(n_cols - 1) * col_stride + n_rows`. Padding is never a feature value.
- `RowBlockView::copy_to_row_major_f64` fills a caller-provided packed buffer for interventional TreeSHAP. Dense column blocks use the same widening transpose as padded inference tiles. Omitted sparse entries become positive zero.
- Slice & block validation helpers: `check_slice_shape`, `validate_finite_slice_{f32,f64}` (strict `NaN`/infinity rejection), and `NaN`-permitting `validate_{slice,row_major,col_major,csr,row_block}_no_inf`.
- `FeatureColumn`: `Trivial`, `DenseU4` (nibble-packed, `1..=16` bins), `DenseU8` (`1..=256`), `DenseU16` (`1..=65_535`), `SparseU8`, `SparseU16`.
- EFB (`dataset::efb`): `EfbSpec`, `FeatureBundle`, `BundledColumn`, `EfbBundleSet`, `encode_bundle_bin`, `decode_bundle_bin`, `build_efb_bundles` (`DEFAULT_MAX_BUNDLE_BINS = 65_535`, `INACTIVE_BUNDLE_BIN_SLOT = u32::MAX`).
- `QuantizedDataset`: owns columns, optional EFB bundles, and `ExecutionGroup` schedule; convenience constructors `from_block`, `from_row_major_{f32,f64}`, `from_col_major_{f32,f64}`, `from_csr_{f32,f64}`; `estimate_quantization_bytes`; constructs `LeafHistLayout` and `RowMajorMultiValBin`.
- `RowMajorMultiValBin`: 64-byte aligned row-major bin table (`RowMajorStorage::{DenseU8, DenseU16, SparseU16, SparseU32}`) with zero-allocation `build_block_contiguous` and `build_block_indexed`.

---

## 4. Partitioning & Micro-Kernels (`partition`, `kernels`)

### `partition`
- `NodeRange`, `SplitKind` (`Numerical`, `CategoricalBitset`), `SplitDecision`, `BundledSubFeatureWindow`, `PartitionColumn` (covering all unbundled and bundled dense/sparse layouts), `PartitionBackend` (`Auto`, `Scalar`, `Avx2`), `is_avx2_available()`.
- `DataPartition`: zero-allocation sample partitioner (`split`, `split_feature`, `estimated_bytes`) upholding `0`-ULP `Scalar == Avx2` and order-preserving deterministic execution.

### `kernels`
- LinearSpan `0.1.6`-backed vector, norm, widening, and transpose primitives: `dot`, `dot_f32`, `axpy`, `scal`, `vec_add_{in_place,into}`, `vec_sub_{in_place,into}`, `scale_into`, `hadamard_mul_into`, `widen_f32_to_f64`, `l1_norm`, `l2_norm`, `inf_norm`, `l2_diff_norm`, `linf_diff_norm`, `argmax_abs`, `neumaier_sum`, `transpose_row_to_col[_widening]`.
- `histogram` & `simd_avx512`: `KernelBackend` (`Auto`, `Scalar`, `Avx2`, `Avx512`), `is_avx512_available()`, `SubtractionStatus` (`Exact`, `NeedsRecompute`), `UnconstrainedSplitWinner`, `FeatureHistSlotMeta`, `LeafHistLayout` (16-bin cache-line isolation), `gather_ordered_grads[_f64]`, contiguous/indexed & deterministic-block dense (`u4`/`u8`/`u16`) and sparse histogram builders for both `GradHess` (`f32`) and `GradHessF64` (`f64`, `*_f64`) (`DENSE_U16_MAX_4BUF_BINS = 384`), `reconstruct_most_freq_bin_from_hist`, `merge_histograms`, `subtract_histograms`, `subtract_histograms_in_place`, and AVX-512 `8x f64` / AVX2 `4x f64` `scan_unconstrained_numerical_split` (`0`-ULP `Scalar == Avx2 == Avx512`).
- `math`: self-contained L1d-tiled (`MATH_TILE_LEN = 256`) `MathBackend::{Auto, Scalar, Avx2Fma, Avx512}`, `is_avx2_fma_available()`, `exp_f64`, `ln_f64`, `ln_1p_f64`, `*_into[_with_backend]`, `exp_clamped_scaled_f64_into`, `exp_shifted_f64_into`, and `sigmoid_pair_f64_into` (`<= 1.0 ULP` vs 106-bit double-double oracle, `0`-ULP cross-ISA).
- `vector_hist`: 14 safe zero-allocation L0 multi-output `VectorLeaf` SIMD APIs (pack/gather/sum/MFB/dense+sparse+bundle accumulate/merge/per-channel `2^20`-guarded subtract/FlatTree & Oblivious cell-outer missing-value split scan; `0`-ULP `Scalar == Avx2 == Avx512`).
- `forest_hist`: isolated L0 AVX2/AVX-512 multiclass Random Forest histogram accumulation & Gini/Entropy split-scan kernels (`0`-ULP `Scalar == Avx2 == Avx512`).
- `shap_simd`: isolated L0 AVX2/AVX-512 TreeSHAP quadrature, polynomial `extend`/`unwind`, interaction propagation, and runtime-gated `avx512vpopcntdq` / AVX2 `pshufb` interventional popcount kernels.
- `objective`: overflow-safe loss/gradient/hessian/init-score/validation kernels (`f32` and `*_slice` `FloatSlice` entrypoints) for all 16 GBDT objectives (including `gamma_*`, `normal_nll_*` with Fisher–Observed curvature `NORMAL_NLL_LOG_SIGMA_HESS_FLOOR = 2.0`, `multi_rmse_*`, `multi_quantile_*`, `mape_*`, `multiclass_ova_*`, `lambdarank_*` with multi-query LPT & small-query SIMD batching, `xendcg_*`), shift-invariant `weighted_mean_f64_deterministic`, `QuantileRenewalParams` + `solve_regularized_weighted_quantile_in_place`, and reusable `LambdaRankScratch`. Constants: `BINARY_LOGLOSS_HESS_FLOOR = 1e-16`, `GLM_HESS_FLOOR = 1e-16`, `BINARY_INIT_PROB_EPS = 1e-15`, `MULTICLASS_INIT_PROB_EPS = 1e-15`, `POISSON_SCORE_CLAMP = 50.0`, `TWEEDIE_SCORE_CLAMP = 50.0`, `LAMBDARANK_MAX_RELEVANCE = 30`, `LAMBDARANK_SIGMA = 1.0`.

---

## 5. Universal Tree IR, CPU Inference & Codecs (`tree`, `io`, `synthetic`)

### `tree`
- `TreeNode` (`#[repr(C, align(32))]`, 32 bytes): flags `NODE_FLAG_IS_LEAF` (`0x01`), `NODE_FLAG_DEFAULT_LEFT` (`0x02`), `NODE_FLAG_CATEGORICAL` (`0x04`), `NODE_FLAG_STRICT_LT` (`0x08`), `NODE_FLAG_ZERO_AS_MISSING` (`0x10`), `NODE_FLAG_CAT_RIGHT_BITSET` (`0x20`); `LEAF_NODE_INDEX = u32::MAX`; `LGB_ZERO_AS_MISSING_THRESHOLD = 1e-35_f32 as f64`.
- `TreeNodeStat`: `{ sum_hess: f64, base_value: f64, split_gain: f64, sample_count: u32, parent: u32 }`.
- `PostTransform`: `Identity`, `Sigmoid` (`num_outputs == 1 || num_outputs >= 3`), `Exp`, `Softmax`; `exp_link_f64`.
- `FlatTree`, `ObliviousTree` (`ObliviousSplit`, `ObliviousLeafStat`, `MAX_OBLIVIOUS_DEPTH = 16`, MSB-first indexing), & homogeneous `TreeEnsemble` (`EnsembleTrees::{Flat, Oblivious}`, `flat_trees()`, `oblivious_trees()`, `tree_storage()`, `trees_per_iteration()`, cold `FlatTree::leaf_values` slab): eagerly cached `OnceLock<Option<Arc<CompiledPredictPlan>>>` (`32 MiB` cap), AVX-512 `16x f32` dual-chain `2×8` YMM-gather & AVX2/scalar inference, `FlatTree` Top-3 `64×P` L1d transpose, `B=1` 4-tree pipeline, `Oblivious` fused L1d `Softmax`, `16,384`-node `CompactNodeF32` + 16-way deep tails, node-proportional `flat_tree_min_simd_tile_rows`, `16×16` `predict_leaf_matrix*` (incl. Hybrid Top-6 `d > 6`), `predict_block_with_range*`, atomic `scale_leaves`/`scale_tree`/`scale_all_trees`, `predict_leaf_block_seq_into`, `visit_leaf_block_seq`, and pool-free `predict_*_seq_into` (`0`-ULP `single == seq == 1T == NT` and `Scalar == Avx2 == Avx512`).

### `io`
- `binary`: `.arbor` v3 binary (`ARBOR_MAGIC = *b"ARBR"`, `ARBOR_FORMAT_VERSION = 3`, v1/v2 backward-compatible decode, `ARBOR_HEADER_SIZE = 32`, `ARBOR_TRAILER_SIZE = 4`, `SECTION_FLAG_GBDT_META = 0x0001`, `GBDT_SECTION_MAGIC = *b"GBDT"`, `crc32_ieee`, `BinaryWriter`, `BinaryReader`, `encode_arbor_with_gbdt_section`, `decode_arbor_with_gbdt_section`); `TreeEnsemble::{to_arbor_bytes, from_arbor_bytes, save_arbor, load_arbor}`.
- `json`: strict pure-Rust RFC-8259 JSON v3 (`MAX_JSON_DEPTH = 64`, `TREE_ENSEMBLE_JSON_FORMAT = "arborsum.tree_ensemble.v1"`, `TREE_ENSEMBLE_JSON_VERSION = 3`, v1/v2 backward-compatible decode, `parse_json`, `write_json*`); `TreeEnsemble::{to_json_string, from_json_str}`.
- `lightgbm`: `TreeEnsemble::{from_lightgbm_text, to_lightgbm_text}` (supports `multiclassova num_class:K sigmoid:1` for `K >= 3`).
- `xgboost`: `TreeEnsemble::{from_xgboost_json, to_xgboost_json}`.

### `synthetic`
- Five deterministic workloads (`WorkloadKind`: `DenseRegression`, `DenseBinary`, `StreamingQuantPanel`, `WideSparseEfb`, `CategoricalRich`) across `WorkloadScale::{Smoke, Standard, Full}`, `SyntheticSpec`, `CsrMatrix`, `SyntheticDataset` (with FNV-1a `checksum_u64`, `split_train_test`, `to_csr`).
