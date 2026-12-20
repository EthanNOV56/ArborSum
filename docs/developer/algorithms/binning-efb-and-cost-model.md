# Quantization, Exclusive Feature Bundling & Row-Wise Cost Model

Covers `arborsum_core::binning`, `arborsum_core::dataset::{column, efb, quantized, row_major_bin}`, and the `ParallelMode::Auto` cost model in `arborsum_gbdt::builder`.

---

## 1. IEEE-754 Hardened Quantization (`binning`)

### 1.1 Canonicalization & Overflow-Free Midpoints (`binning/math.rs`)
- `canonicalize_f64(v)` normalizes `-0.0` (`0x8000_0000_0000_0000`) to `+0.0` while preserving every finite subnormal (`±5e-324 .. ±2.225e-308`) and `NaN` bit-for-bit.
- For any two distinct canonicalized finite floats $a < b$, `safe_upper_bound_midpoint(a, b)` computes:
  $$m = \begin{cases} a + 0.5 (b - a) & \text{if } (a \ge 0) = (b \ge 0), \\ 0.5 a + 0.5 b & \text{otherwise,} \end{cases}$$
  clamping to `b.next_down()` if rounding hits $b$ (and to $a$ if underflow hits below $a$), then canonicalizing `-0.0`. This guarantees finite $a \le u < b$ across all adjacent 1-ULP subnormals and `[1e308, f64::MAX]`, eliminating `(a + b) / 2.0` overflow.

### 1.2 Universal `missing_bin` Invariant (`BinMapper`)
- Numerical bins use closed-right intervals $(u_{b-1}, u_b]$ with $u_{K_{\text{fin}} - 1} = +\infty$, matching `FlatTree`'s `fval <= threshold` rule bit-for-bit.
- Whenever a feature observes `NaN` (or negative/missing category) during training, `missing_bin = Some(num_bins - 1)` is allocated as the final bin — never conflated with numeric `0.0`.
- If a feature observed zero missing values during training (`missing_bin == None`), `BinMapper::lookup(f64::NAN)` returns `BinLookup::UnseenMissing`, so inference routes unseen `NaN` via `TreeNode::default_left` rather than collapsing to bin `0`.

### 1.3 Deterministic Two-Pass Streaming Quantization
1. **Pass 1 (`StreamingRowBlockBuilder` + `ReservoirSampler`):** Streams `RowBlockView` chunks (dense `f32`/`f64` or CSR sparse), maintaining exact global missing and zero counts per column alongside a seeded Algorithm R reservoir (capped at `subsample_for_bin`, switching automatically to sparse reservoir storage when cells exceed `MAX_DENSE_RESERVOIR_CELLS = 4_194_304`). `finish_pass1` fits `BinMappers` in parallel with zero chunk-size dependence.
2. **Pass 2 (`StreamingQuantizer` + `ColumnChunkWriter`):** Allocates exact 64-byte aligned target columns upfront from each feature's `(num_bins, sparse_rate)` metadata and writes quantized chunks directly without ever materializing a full dense `f64` matrix:
   - `num_bins <= 1` → `FeatureColumn::Trivial` (`0` payload bytes)
   - `sparse_rate >= sparse_threshold` → `FeatureColumn::SparseU8` (`num_bins <= 256`, `5 B/nnz`) or `SparseU16` (`6 B/nnz`), omitting `most_freq_bin`
   - `num_bins <= 16` → `FeatureColumn::DenseU4` (`0.5 B/row`, even row in low nibble, odd row in high nibble, odd-tail high nibble zeroed)
   - `num_bins <= 256` → `FeatureColumn::DenseU8` (`1 B/row`)
   - `num_bins > 256` → `FeatureColumn::DenseU16` (`2 B/row`)

---

## 2. Deterministic Exclusive Feature Bundling (`dataset::efb`)

Sparse one-hot or mutually-exclusive columns waste pass bandwidth when scanned individually. `build_efb_bundles` bundles compatible sparse columns with strict determinism and zero memory-inflation regressions:

1. **Deterministic Candidate Ordering (Zero Unseeded Shuffling):**
   - For up to `SKETCH_DEGREE_MAX_CANDIDATES = 2_048` sparse columns, each column's nonzero rows are hashed via golden-ratio multiplicative hashing (`0x9E37_79B1`) into a 4,096-bit `OccupancySketch` to estimate conflict degree deterministically.
   - Candidates are sorted strictly by `(sketch_degree DESC, nnz DESC, feature_id ASC)`.
2. **Exact Conflict-Graph Greedy Coloring:**
   - Each open bundle maintains an exact full-`num_rows` `u64` occupancy bitmap and current conflict counter.
   - Scanning up to `MAX_SEARCH_BUNDLES = 128` open bundles, a feature joins the bundle minimizing `(new_conflicts ASC, bundle_id ASC)` provided:
     - `total_conflicts <= floor(max_conflict_rate * num_rows)`, and
     - `1 + sum(sub.num_bins - 1) <= max_bundle_bins` (`DEFAULT_MAX_BUNDLE_BINS = 65_535`, checked in `usize`).
3. **Unified `most_freq_bin` Bijection:**
   - Bundle bin `0` represents "every constituent feature takes its `most_freq_bin`".
   - Sub-feature $s$ owns encoded bins $[\text{bin\_offset}_s, \text{bin\_offset}_s + \text{num\_bins}_s - 1)$ via branchless `O(1)` bijection:
     $$\text{encode}(b) = \text{offset}_s + b - \mathbf{1}[b > \text{mfb}_s], \qquad \text{decode}(e) = \begin{cases} r + \mathbf{1}[r \ge \text{mfb}_s] & \text{if } r = e -_{\text{wrap}} \text{offset}_s < \text{num\_bins}_s - 1, \\ \text{mfb}_s & \text{otherwise.} \end{cases}$$
   - On conflict rows (`max_conflict_rate > 0`), the sub-feature with the **lowest logical `feature` index** deterministically wins.
4. **Dense-Bundle Byte Profitability Guard:**
   - If a candidate bundle's omitted-zero rate falls below `sparse_threshold`, it would materialize as `BundledColumn::DenseU8` (`N` bytes) or `DenseU16` (`2N` bytes).
   - `is_dense_bundle_profitable` rejects dense materialization unless `dense_bytes * 5 <= unbundled_bytes * 4` (`<= 0.80x` of the unbundled sparse bytes `5 * nnz` / `6 * nnz`), preventing greedy bundling from regressing `O(nnz)` sparse scans into `O(N)` dense scans.
   - Unbundled storage for accepted bundled columns is immediately reclaimed (`FeatureColumn::Trivial` placeholder) inside `QuantizedDataset::try_new_with_bundles`.

---

## 3. `RowMajorMultiValBin` & L1-dTLB Cost-Model Switching

When a dataset has relatively few active execution groups $G_{\text{act}}$ relative to threads $T$ (e.g., narrow dense tables or heavily bundled sparse tables), column-parallel histogram building leaves cores idle. Conversely, row-parallel histogram building requires one private `LeafHistLayout` slot per thread; if that slot exceeds L1 dTLB / per-core L2 capacity, random writes thrash caches.

### 3.1 Compact Row-Major Storage (`RowMajorMultiValBin`)
`RowMajorMultiValBin::try_from_sources` transposes execution groups into one of four 64-byte aligned formats:
- `DenseU8` / `DenseU16` when `overall_omitted_rate < sparse_threshold` (4x-column-unrolled branch-free streaming scatter when no group omits `most_freq_bin`).
- `SparseU16` / `SparseU32` CSR storing pre-offset global `slot_bin = slot_offset + local_bin` entries, collapsing the inner scatter loop to two instructions per nonzero entry.
- Supports **zero-copy `colsample_bytree` filtering** via `active_groups` and 16-bin chunk bitmasks without copying the table.

### 3.2 Deterministic `ParallelMode::Auto` Cost Model (`arborsum-gbdt::builder`)
`GbdtWorkspace` builds `RowMajorMultiValBin` and switches dynamically per leaf to row-parallel construction when all three hardware-anchored conditions hold:
1. **L1 dTLB & per-core L2 ceiling:** Total padded histogram slot bytes $\le \text{ROW\_WISE\_MAX\_HIST\_BYTES} = 262{,}144\text{ B}$ (`256 KiB` = 64 × 4 KiB L1 dTLB pages, $\le 13{,}104$ padded bins).
2. **Low group parallelism:** Active execution groups $G_{\text{act}} \le 24$ (`ROW_WISE_MAX_AUTO_GROUPS = 24`) under `deterministic = true` (pure dataset geometry, independent of $T$), or $G_{\text{act}} \le \max(2 T, 24)$ under `deterministic = false`.
3. **Sufficient row work:** Leaf sample count $\ge \text{ROW\_WISE\_AUTO\_MIN\_ROWS} = 4{,}096$.

Under `deterministic = true`, pure column-wise workloads (`ForceColWise`, or `Auto` outside the narrow high-row `RowWise` family) run single-pass 4-buffer AVX2 accumulation per unbundled feature and 1-buffer ascending accumulation per EFB bundle, while `ForceRowWise` and `RowWise`-eligible `Auto` workloads accumulate identical fixed `deterministic_row_block_size` blocks in ascending block index order (preserving `0`-ULP parity across per-leaf `RowWise <-> ColWise` switching) with `reconstruct_most_freq_bin_from_hist` (`2^20` cancellation fallback). This guarantees **`0`-ULP `1T == NT` within every mode (`ForceColWise`, `ForceRowWise`, `Auto`) and `0`-ULP `Unbundled == Lossless EFB` within mode**.
