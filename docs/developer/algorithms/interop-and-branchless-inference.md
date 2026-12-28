# Model Interoperability Codecs & Branchless CPU Inference

Covers `arborsum_core::io::{binary, json, lightgbm, xgboost}`, `arborsum_gbdt::io`, and `arborsum_core::tree::{ir, predict, predict_avx512}`.

---

## 1. Native Codecs: `.arbor` v3 Binary & Strict RFC-8259 JSON v3 (v1/v2 Backward-Compatible)

### 1.1 `.arbor` v1 Binary Wire Layout (`io/binary.rs`)
Every multi-byte integer and IEEE-754 `f64` (`to_bits()`) is serialized in explicit little-endian order for cross-architecture (`x86_64` ↔ `aarch64`) `0`-ULP fidelity:

```text
+-------------------------------------------------------------------+
| Section 1: Fixed Header (32 bytes)                                |
|   magic[4] = "ARBR" | format_version: u16 = 1 | section_flags: u16|
|   n_features: u32   | num_outputs: u32        | post_transform: u8|
|   reserved[3] = 0   | num_trees: u32          | ensemble_len: u64 |
+-------------------------------------------------------------------+
| Section 2: TreeEnsemble Payload (`ensemble_len` bytes)            |
|   base_scores[num_outputs]: f64                                   |
|   trees[num_trees]:                                               |
|     num_nodes: u32 | tree_flags: u8 | pad[3] | cat_words_len: u32 |
|     nodes[num_nodes] (32 B each)                                  |
|     optional stats[num_nodes] (32 B each, iff HAS_STATS flag)     |
|     cat_bitsets[cat_words_len] (u64 each)                         |
+-------------------------------------------------------------------+
| Section 3 (Optional, iff section_flags & 0x0001): GBDT Metadata   |
|   magic[4] = "GBDT" | section_len: u64 | opaque GBDT payload      |
|   (BoostingConfig, BinMappers, importances, metrics, best_iter)   |
+-------------------------------------------------------------------+
| Section 4: Integrity Trailer (4 bytes)                            |
|   crc32_ieee(bytes[0 .. len - 4]): u32 (poly 0xEDB8_8320)         |
+-------------------------------------------------------------------+
```

- **Untrusted-input safety:** Decoders verify magic, header length, CRC-32, and `count * MIN_RECORD_BYTES <= reader.remaining()` via `checked_mul` **before** calling `Vec::with_capacity`, defeating OOM-bomb payloads even with valid checksums.
- **Forward interoperability:** `TreeEnsemble::from_arbor_bytes` validates and skips Section 3 cleanly, so files saved by `GbdtModel::save_arbor` load seamlessly into `TreeEnsemble`-only inference or `arborsum-shap` services.

### 1.2 Pure-Rust RFC-8259 JSON (`io/json.rs`)
- Zero-dependency recursive-descent parser enforcing strict RFC-8259 syntax (rejecting `NaN`, `Infinity`, trailing commas, leading zeros, unescaped control bytes, and unpaired UTF-16 surrogates) with an explicit `MAX_JSON_DEPTH = 64` recursion guard.
- Shortest round-trip `f64` writer preserving `-0.0` bit-for-bit, 16-hex-character lossless `u64` serialization for categorical bitsets and PRNG seeds, and explicit `"threshold": null, "threshold_pos_inf": true` encoding for `{all finite} vs {NaN}` isolation splits.

---

## 2. Bidirectional LightGBM v4 `.txt` & XGBoost v3.5.0 `.json` Codecs

### 2.1 LightGBM v4 Text Codec (`io/lightgbm.rs`)
Faithfully maps every audited LightGBM C++ serialization invariant:
- **`decision_type` truth table (`MissingType::{None, Zero, NaN}`):**
  - `MissingType::None`: coerces `NaN -> 0.0` and evaluates `0.0 <= threshold`, ignoring `kDefaultLeftMask` (resolved into exact `default_left` at import time).
  - `MissingType::Zero`: sets `TreeNode::FLAG_ZERO_AS_MISSING` so `|val| <= 1e-35_f32 as f64` and `NaN` both route via `default_left`.
  - `MissingType::NaN`: routes only `NaN` via `default_left`.
- **Categorical splits:** Decodes LSB-first `uint32_t` `cat_threshold` words indexed by `cat_boundaries` into 64-bit `FlatTree::cat_bitsets`. Because LightGBM routes `NaN`/negative/OOB categorical values unconditionally right, export performs a lossless child-swap whenever an ArborSum categorical node has `default_left == true`.
- **Tree topology & scaling:** Decodes negative leaf indices `~leaf_id = -leaf_id - 1`, `num_leaves == 1` empty-array stumps, already-shrunk `leaf_value` (never double-multiplying `shrinkage`), `average_output` `1/N` scaling, BFS topological compaction (`parent < child`), and byte-exact `tree_sizes` header offsets on export.
- **Explicit rejections:** Rejects linear trees (`is_linear=1`), custom sigmoid scales (`binary sigmoid:s` with `s != 1`), `regression sqrt`, `cross_entropy_lambda`, and `gblinear` with `ArborError::InvalidData` (while supporting `multiclassova num_class:K sigmoid:1` for `K >= 3`).

### 2.2 XGBoost v3.5.0 JSON Codec (`io/xgboost.rs`)
Faithfully maps every audited XGBoost C++ JSON invariant:
- **Union leaf values:** Reads leaf predictions from `split_conditions[i] * weight_drop[t]` (never unshrunk `base_weights[i]`).
- **`base_score` link conversion:** Parses `ParamArray<float>` and applies `f32`-faithful `ProbToMargin` / `MarginToProb` link inversion (`logit` for `binary:logistic`, `ln` for `count:poisson`/`reg:tweedie`/`reg:gamma`, identity for `reg:squarederror`/`multi:softprob`/`rank:*`).
- **Strict `<` vs `<=` conversion:** Import sets `TreeNode::FLAG_STRICT_LT` (`val < threshold`). Export converts ArborSum's `val <= t` (`f64`) to XGBoost's `val < t_xgb` (`f32`) using provably exact `f32::next_up()` boundary adjustment across all finite `f32` values, and exports pure `{all finite} vs {NaN}` (`threshold = +inf`) splits via lossless child-swap with `-f32::MAX`.
- **Right-going categorical bitsets:** XGBoost `kCategorical` bitsets encode the **right-going** set, sending `NaN` via `default_left` and every non-`NaN` unseen/negative integer left. Import sets `TreeNode::FLAG_CAT_RIGHT_BITSET`; export performs lossless child-swap transforms as needed.
- **Topology:** Handles dual-typed `default_left` (`0`/`1` and `false`/`true`), root `parents[0] = i32::MAX`, `num_deleted > 0` BFS compaction, and `num_parallel_tree > 1` round-robin permutation; rejects `gblinear`, vector leaves (`size_leaf_vector > 1`), `num_target > 1`, `multi:softmax`, and DataFrame `cats`.

---

## 3. Branchless AVX-512 / AVX2 / Scalar & `CompiledPredictPlan` CPU Inference (`tree/{predict,predict_avx512}.rs`)

Inference in `arborsum-core::tree` enforces `#![deny(unsafe_code)]`, with `tree/ir.rs` 100% safe Rust and targeted, audited `#[allow(unsafe_code)]` confined strictly to `tree/{mod,predict,predict_avx512}.rs` (zero `_mm512_mask_storeu_{pd,epi32}` store-forwarding hazards; verified to `0`-ULP against a safe scalar oracle and under 3-mode Miri strict provenance per `AGENTS.md` §3). It sustains `0`-ULP `single == seq == 1T == NT` and `Scalar == Avx2 == Avx512` parity:

1. **Upfront deterministic `±inf` validation:** Scans input views once (in parallel above `16,384` cells) and reports the lexicographically earliest `(row, col)` infinity via `ArborError::InvalidFloat`.
2. **Eagerly Cached `CompiledPredictPlan` (`OnceLock<Option<Arc<CompiledPredictPlan>>>`, `32 MiB` cap):** Precomputes read-only SoA `FlatArrayTreeF32` (Top-6) + `16 B` `CompactNodeF32` (up to `16,384` nodes/tree) or narrowed `ObliviousTreeF32` descriptors during `TreeEnsemble` construction (zero cold-call inference allocations), eliminating per-call BFS table rebuilds on micro-batches `B ∈ {8, 32, 64}`.
3. **Specialized kernels dispatched per geometry & ISA:**
   - **Constant stump fast path (`max_depth == 0`):** Adds scalar leaf value across the row tile without branching.
   - **Single-row (`B = 1`) 4-tree software-pipelined traversal:** Steps 4 independent trees in lockstep to overlap L2 `TreeNode` loads across core MSHRs.
   - **AVX-512 `16x f32` dual-chain `2×8` YMM-gather & AVX2/scalar `FlatTree` / Hybrid Top-6 (`predict_avx512.rs`):** Keeps `D <= 6` tables resident in ZMM registers (`vpermd`/`vpermps` L1–L4, single-instruction `vpermt2d`/`vpermt2ps` L5), runs two independent 8-lane `_mm256_i32gather_ps` chains feeding unmasked width-decomposed (`512b → 256b → 128b → 64b`) `f64` leaf accumulation, applies `CpuTopology`-gated Top-3 `64×P` L1d stack transpose (`flat_top3_transpose_l1d_allowed`), routes `d > 6` via node-proportional `flat_tree_min_simd_tile_rows` + 16-way `CompactNodeF32` tails, and accelerates `predict_leaf_matrix*` via 4-stage `16×16` ZMM in-register `u32` transpose (including Hybrid Top-6 for `d > 6`).
   - **Symmetric `ObliviousTree` & `VectorLeaf`:** Zero-gather 2D L1d-batched `ColMajor` streaming (avoiding 64-entry L1 DTLB collapse on `ld = 65536`), SMT-gated `64×P` L1d RowMajor→ColMajor stack transpose (`oblivious_rm_transpose_l1d_allowed`), and 64-row L1d-fused `Softmax` for multi-output `VectorLeaf`.
   - **Mixed categorical / extended routing kernel:** Evaluates left/right categorical bitsets, `FLAG_STRICT_LT`, and `FLAG_ZERO_AS_MISSING` with exact parity.
