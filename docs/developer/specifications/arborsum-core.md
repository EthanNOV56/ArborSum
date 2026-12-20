# Specification: `arborsum-core` (L0)

- **Crate:** `crates/arborsum-core` (`version = "0.1.3"`, `edition = "2024"`, `rust-version = "1.88"`)
- **Dependencies:** `linearspan-core` and `linearspan-blas` with runtime SIMD dispatch, no Rayon or native BLAS
- **Safety Policy:** `#![deny(unsafe_code)]` at crate root; scoped `#[allow(unsafe_code)]` strictly limited to `arena/{scratch,zeroable}.rs`, `parallel/pool.rs`, `partition/simd_x86.rs`, and `kernels/simd_x86.rs` (see [ADR-001](../decisions/ADR-001-zero-dep-core-and-unsafe-isolation.md)).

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
- `GradHess` (`#[repr(C)]`, 8 bytes, align 4): `{ grad: f32, hess: f32 }`, `.is_finite()`.
- `HistBin` (`#[repr(C, align(16))]`, 16 bytes, align 16): `{ sum_grad: f64, sum_hess: f64 }`, `.zero()`, `.accumulate(GradHess)`, `.add_assign(HistBin)`, `HistBin::subtract(parent, sibling)`.
- `FeatureKind`: `Numerical` | `Categorical { cardinality: u32 }`.

### `rng`
- `SplitMix64`: deterministic 64-bit PRNG used for seeding.
- `Xoshiro256PlusPlus`: deterministic 256-bit PRNG with `from_seed`, `next_u64`, $2^{128}$ `jump`, `fork_stream(stream_id)`, `next_f64`, `next_f32`, `next_normal_pair` (Marsaglia polar, avoiding libm `sin`/`cos` drift), and unbiased `next_usize_below`.

### `config`
Strict, non-clamping validated structures (`validate(&self) -> Result<()>`):
- `ParallelMode` (`Auto`, `ForceColWise`, `ForceRowWise`), `ParallelismConfig { num_threads: Option<usize>, mode: ParallelMode }` (`Some(0)` rejected).
- `DeterminismConfig { seed: u64, deterministic: bool, deterministic_row_block_size: usize }` (block size must be non-zero multiple of 32; default `2048`).
- `BinningConfig` (`max_bin` in `2..=65535`, `min_data_in_bin >= 1`, `subsample_for_bin >= 1`, `max_efb_conflict_rate` in `[0.0, 0.5)`, `sparse_threshold` in `(0.0, 1.0]`).
- `TreeGrowthPolicy`: `LeafWise { num_leaves: 2..=131_072, max_depth: Option<0..=64> }` | `DepthWise { max_depth: 0..=30, max_leaves: Option<>=2> }`.
- `TreeGrowthConfig`, `GossConfig` (`top_rate > 0`, `other_rate > 0`, `top_rate + other_rate < 1`), `RegularizationConfig`, `ObjectiveSpec` (all 9 objectives), `BoostingConfig` (cross-validates `goss` vs `subsample < 1.0`, `path_smooth > 0.0` vs `min_child_samples >= 2`, `monotone_constraints` in `{-1, 0, 1}`, non-empty `interaction_constraints`, `early_stopping_rounds >= 1`).

---

## 2. Parallel Runtime & Aligned Arenas (`parallel`, `arena`)

### `parallel`
- `CpuTopology::detect()`: discovers `online_cpus`, `allowed_cpus`, `l3_coherent_cpus`, `off_ring_cpus`; `default_num_threads()` excludes off-ring L3-less cores.
- `CachePadded<T>` (128-byte aligned) and `CacheLineAligned<T>` (64-byte aligned).
- `ThreadPool::from_config` bypasses topology detection for explicit counts. Automatic pools run inline inside ArborSum dispatches. Elsewhere, positive `RAYON_NUM_THREADS` values cap the topology default. Invalid values yield `InvalidConfig` and zero preserves automatic sizing.
- `ThreadPool`: `new`, `with_spin_iters` (`DEFAULT_SPIN_ITERS = 2048`, `MAX_POOL_THREADS = 4096`), `from_config`, `for_each_range`, `for_each_dynamic`, `broadcast`. Scoped execution guarantees zero heap allocations per parallel epoch.

### `arena`
- `Zeroable`: sealed marker trait for safe zero-byte initialization.
- `AlignedVec<T, const ALIGN: usize = 64>`: checked wrapper around `linearspan_core::AlignedVec` (`try_with_capacity`, `try_zeroed`, `try_reserve`, `try_push`, `try_resize`, `try_resize_with`, `try_shrink_to_fit`, `zero_fill`, `try_clone`).
- `HistogramPool`: contiguous 64-byte aligned `HistBin` + `u32` count slots with checked disjoint mutable borrows (`get_two_slots_mut`, `get_three_slots_for_subtract`, `get_three_slots_and_counts_for_subtract`).
- `DoubleIndexBuf`: ping-pong 64-byte aligned sample-index buffers (`active`, `scratch`, `swap`, `reset_identity`).
- `OrderedGradBuf`: 64-byte aligned leaf gradient gather buffer.
- `PerThreadScratch<S>`: 128-byte `CachePadded` per-thread state with scoped parallel disjoint access (`for_each_thread`, `for_each_dynamic`).
- `ArenaSpec` & `TrainingScratchArena<S>`: unified pre-allocated training arena.

---

## 3. Quantization & Polymorphic Dataset Storage (`binning`, `dataset`)

### `binning`
- `canonicalize_f64` (`-0.0 -> +0.0`, preserves subnormals and `NaN`) and `safe_upper_bound_midpoint(a, b)` (guarantees finite `a <= u < b`).
- `BinMapper` (`NumericalBinMapper`, `CategoricalBinMapper`, `BinMapperKind`, `BinLookup`), `BinMappers`: upholds universal `missing_bin = Some(num_bins - 1)` invariant when `has_missing == true`, explicit `BinLookup::UnseenMissing` when `!has_missing`.
- `ReservoirSampler` (`MAX_DENSE_RESERVOIR_CELLS = 4_194_304`): deterministic Algorithm R reservoir sampling with exact global missing and zero counts.
- Two-pass streaming quantizer (`DEFAULT_STREAMING_BLOCK_ROWS = 16_384`): `StreamingRowBlockBuilder` (`push_pass1` → `finish_pass1`) → `StreamingQuantizer` (`push_pass2` → `finish() -> Result<(QuantizedDataset, BinMappers)>`).

### Caller-thread prediction
- `TreeEnsemble::predict_row_major_{f32,f64}_seq_into(view, raw_margin, out)` uses the same validation and tiled evaluation as the pooled path and never constructs a pool.

### `dataset`
- `FloatElement` re-exports `linearspan_core::Float` for `f32` and `f64`. `RowMajorView` and `ColMajorView` borrow a `MatRef`. `CsrView` borrows `CsrStorage` with a relative `indptr[0]` base for constant-time slicing. All enforce nonempty dimensions within `u32` and preserve missing values.
- `ColMajorView::try_new_strided` checks `col_stride >= n_rows` and uses checked arithmetic for the minimum length `(n_cols - 1) * col_stride + n_rows`. Padding is never a feature value.
- `RowBlockView::copy_to_row_major_f64` fills a caller-provided packed buffer for interventional TreeSHAP. Dense column blocks use the same widening transpose as padded inference tiles. Omitted sparse entries become positive zero.
- Slice & block validation helpers: `check_slice_shape`, `validate_finite_slice_{f32,f64}` (strict `NaN`/infinity rejection), and `NaN`-permitting `validate_{slice,row_major,col_major,csr,row_block}_no_inf`.
- `FeatureColumn`: `Trivial`, `DenseU4` (nibble-packed, `1..=16` bins), `DenseU8` (`1..=256`), `DenseU16` (`1..=65_535`), `SparseU8`, `SparseU16`.
- EFB (`dataset::efb`): `EfbSpec`, `FeatureBundle`, `BundledColumn`, `EfbBundleSet`, `encode_bundle_bin`, `decode_bundle_bin`, `build_efb_bundles` (`DEFAULT_MAX_BUNDLE_BINS = 65_535`, `INACTIVE_BUNDLE_BIN_SLOT = u32::MAX`).
- `QuantizedDataset`: owns columns, optional EFB bundles, and `ExecutionGroup` schedule; convenience constructors `from_block`, `from_row_major_{f32,f64}`, `from_col_major_{f32,f64}`, `from_csr_{f32,f64}`; constructs `LeafHistLayout` and `RowMajorMultiValBin`.
- `RowMajorMultiValBin`: 64-byte aligned row-major bin table (`RowMajorStorage::{DenseU8, DenseU16, SparseU16, SparseU32}`) with zero-allocation `build_block_contiguous` and `build_block_indexed`.

---

## 4. Partitioning & Micro-Kernels (`partition`, `kernels`)

### `partition`
- `NodeRange`, `SplitKind` (`Numerical`, `CategoricalBitset`), `SplitDecision`, `BundledSubFeatureWindow`, `PartitionColumn` (covering all unbundled and bundled dense/sparse layouts), `PartitionBackend` (`Auto`, `Scalar`, `Avx2`), `is_avx2_available()`.
- `DataPartition`: zero-allocation sample partitioner (`split`, `split_feature`) upholding `0`-ULP `Scalar == Avx2` and order-preserving deterministic execution.

### `kernels`
- LinearSpan-backed vector, norm, widening, and transpose primitives: `dot`, `dot_f32`, `axpy`, `scal`, `vec_add_{in_place,into}`, `vec_sub_{in_place,into}`, `scale_into`, `hadamard_mul_into`, `widen_f32_to_f64`, `l1_norm`, `l2_norm`, `inf_norm`, `l2_diff_norm`, `linf_diff_norm`, `argmax_abs`, `neumaier_sum`, `transpose_row_to_col[_widening]`.
- `histogram`: `KernelBackend`, `SubtractionStatus` (`Exact`, `NeedsRecompute`), `FeatureHistSlotMeta`, `LeafHistLayout` (16-bin cache-line isolation), `gather_ordered_grads`, contiguous/indexed & deterministic-block dense (`u4`/`u8`/`u16`) and sparse histogram builders (`DENSE_U16_MAX_4BUF_BINS = 384`), `reconstruct_most_freq_bin_from_hist`, `merge_histograms`, `subtract_histograms`, `subtract_histograms_in_place`.
- `objective`: overflow-safe loss/gradient/hessian/init-score/validation kernels for all 9 GBDT objectives, `QuantileRenewalParams` + `solve_regularized_weighted_quantile_in_place`, and reusable `LambdaRankScratch`. Constants: `BINARY_LOGLOSS_HESS_FLOOR = 1e-16`, `GLM_HESS_FLOOR = 1e-16`, `BINARY_INIT_PROB_EPS = 1e-15`, `MULTICLASS_INIT_PROB_EPS = 1e-15`, `POISSON_SCORE_CLAMP = 50.0`, `TWEEDIE_SCORE_CLAMP = 50.0`, `LAMBDARANK_MAX_RELEVANCE = 30`, `LAMBDARANK_SIGMA = 1.0`.

---

## 5. Universal Tree IR, CPU Inference & Codecs (`tree`, `io`, `synthetic`)

### `tree`
- `TreeNode` (`#[repr(C, align(32))]`, 32 bytes): flags `NODE_FLAG_IS_LEAF` (`0x01`), `NODE_FLAG_DEFAULT_LEFT` (`0x02`), `NODE_FLAG_CATEGORICAL` (`0x04`), `NODE_FLAG_STRICT_LT` (`0x08`), `NODE_FLAG_ZERO_AS_MISSING` (`0x10`), `NODE_FLAG_CAT_RIGHT_BITSET` (`0x20`); `LEAF_NODE_INDEX = u32::MAX`; `LGB_ZERO_AS_MISSING_THRESHOLD = 1e-35_f32 as f64`.
- `TreeNodeStat`: `{ sum_hess: f64, base_value: f64, split_gain: f64, sample_count: u32, parent: u32 }`.
- `PostTransform`: `Identity`, `Sigmoid`, `Exp`, `Softmax`; `exp_link_f64`.
- `FlatTree` & `TreeEnsemble`: validated cycle-free forward-topological trees; single-row (`predict_row*`, `predict_leaf*`) and zero-allocation tiled batch inference (`INFER_ROW_TILE = 64`, `INFER_TREE_TILE = 32`, `predict_block_into`, `predict_row_major_{f32,f64}_into`).

### `io`
- `binary`: `.arbor` v1 binary (`ARBOR_MAGIC = *b"ARBR"`, `ARBOR_FORMAT_VERSION = 1`, `ARBOR_HEADER_SIZE = 32`, `ARBOR_TRAILER_SIZE = 4`, `SECTION_FLAG_GBDT_META = 0x0001`, `GBDT_SECTION_MAGIC = *b"GBDT"`, `crc32_ieee`, `BinaryWriter`, `BinaryReader`, `encode_arbor_with_gbdt_section`, `decode_arbor_with_gbdt_section`); `TreeEnsemble::{to_arbor_bytes, from_arbor_bytes, save_arbor, load_arbor}`.
- `json`: strict pure-Rust RFC-8259 JSON (`MAX_JSON_DEPTH = 64`, `TREE_ENSEMBLE_JSON_FORMAT = "arborsum.tree_ensemble.v1"`, `TREE_ENSEMBLE_JSON_VERSION = 1`, `parse_json`, `write_json*`); `TreeEnsemble::{to_json_string, from_json_str}`.
- `lightgbm`: `TreeEnsemble::{from_lightgbm_text, to_lightgbm_text}`.
- `xgboost`: `TreeEnsemble::{from_xgboost_json, to_xgboost_json}`.

### `synthetic`
- Five deterministic workloads (`WorkloadKind`: `DenseRegression`, `DenseBinary`, `StreamingQuantPanel`, `WideSparseEfb`, `CategoricalRich`) across `WorkloadScale::{Smoke, Standard, Full}`, `SyntheticSpec`, `CsrMatrix`, `SyntheticDataset` (with FNV-1a `checksum_u64`, `split_train_test`, `to_csr`).
