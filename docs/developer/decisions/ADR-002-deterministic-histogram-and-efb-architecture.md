# ADR-002: Deterministic Histogram Accumulation, EFB & Cost-Model Switching

- **Status:** Accepted (`v0.1.0`)
- **Scope:** `arborsum-core` (`types`, `dataset`, `kernels`), `arborsum-gbdt` (`builder`)

---

## Context

Histogram GBDT training on modern CPUs faces four conflicting engineering pressures:

1. **Memory bandwidth vs numerical cancellation:** Storing per-sample gradients in `f64` doubles memory bandwidth during leaf gathering, yet accumulating histograms in `f32` suffers catastrophic cancellation under `parent - smaller_child` subtraction on deep trees and extreme sample weights.
2. **Thread-count determinism vs parallelism:** Parallel reduction over row strips produces thread-count-dependent IEEE-754 floating-point summation order unless explicitly structured.
3. **Wide sparse matrices vs dense memory bloat:** Exclusive Feature Bundling (EFB) compresses mutually exclusive sparse columns, but unseeded graph coloring breaks determinism and naive bundling can inflate sparse columns into dense `2 * N`-byte `DenseU16` arrays that regress `O(nnz)` scans to `O(N)`.
4. **Column-wise vs row-wise parallelism:** Column-parallel histogram building starves threads when `n_features < n_threads` or when a few wide bundles dominate; row-parallel histogram building thrashes L1 dTLB and per-core L2 when the per-thread histogram slot exceeds `256 KiB`.

## Decision

1. **Split precision (`f32` samples / `f64` accumulators + `u32` counts):**
   - Sample-level `GradHess` is 8 bytes (`grad: f32, hess: f32`, interleaved AoS), halving random-gather bandwidth.
   - Histogram accumulators `HistBin` are 16 bytes (`sum_grad: f64, sum_hess: f64`, 16-byte aligned; 256 bins = 4 KiB L1d-resident) paired with exact `u32` integer sample counts.
   - Histogram subtraction enforces `sub_depth < 8` AND a 3-trigger `2^20` magnitude cancellation guard (retaining `>= 32` valid `f64` mantissa bits), returning `SubtractionStatus::NeedsRecompute` to trigger exact row-scan fallback whenever cancellation or negative Hessians occur.
2. **Fixed row-block reduction ordering under `deterministic = true`:**
   - Both column-parallel and row-parallel builders partition active rows into fixed `deterministic_row_block_size` blocks (default `2048`, multiple of 32), compute block-local histograms in parallel, and merge blocks in strict ascending block index order `(((0 + H_0) + H_1) + ... + H_{M-1})`.
   - Combined with order-preserving `DataPartition`, this guarantees **`0`-ULP bit identity across `1T == NT == ForceColWise == ForceRowWise == Auto`**.
3. **Deterministic EFB with unified `most_freq_bin` bijection and profitability guard:**
   - Candidate sparse columns are sorted deterministically by `(sketch_degree DESC, nnz DESC, feature_id ASC)` using 4,096-bit occupancy sketches and exact full-`num_rows` `u64` conflict bitmaps (zero unseeded shuffling).
   - Every sub-feature uniformly omits `most_freq_bin` into bundle bin `0`, using overflow-checked `1 + sum(num_bins - 1) <= 65_535` offsets and lowest-`feature_id` conflict priority.
   - Dense bundle emission is gated by `dense_bytes * 5 <= unbundled_bytes * 4` (`<= 0.80x`), blocking unprofitable `DenseU8`/`DenseU16` memory blowup while preserving `O(nnz)` `SparseU8`/`SparseU16` bundles.
4. **L1-dTLB cost-model switching (`RowMajorMultiValBin`) + LPT column scheduling:**
   - Under `ParallelMode::Auto`, `GbdtWorkspace` selects `RowMajorMultiValBin` when the histogram slot fits within `ROW_WISE_MAX_HIST_BYTES = 262_144` (`256 KiB` = 64 × 4 KiB L1 dTLB pages), active execution groups `<= max(2 * T, 24)`, and leaf rows `>= 4,096`.
   - In column-wise mode, execution groups are scheduled via Longest Processing Time (LPT) dynamic work-stealing with `O(1)` sparse empty-leaf/block and constant-leaf skips.

## Consequences

### Positive
- Achieves both high IPC (`2.6–4.5` on P-cores) and `1.20x–3.18x` 14T training speedups over C++ LightGBM/XGBoost while maintaining `0`-ULP determinism across thread counts and parallel modes.
- Eliminates silent floating-point cancellation on deep trees and extreme sample weights.

### Trade-Offs
- `deterministic = true` maintains block-reduction buffers and incurs a small reduction pass overhead compared to unconstrained thread-local accumulation (`deterministic = false`).
- `RowMajorMultiValBin` holds an additional compact row-major table in `GbdtWorkspace` when enabled by `Auto` or `ForceRowWise`.
