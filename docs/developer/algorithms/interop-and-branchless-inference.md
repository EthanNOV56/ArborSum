# Model Interoperability Codecs & Branchless CPU Inference

Covers `arborsum_core::io::{binary, json, lightgbm, xgboost}`, `arborsum_gbdt::io`, and `arborsum_core::tree::{ir, predict}`.

---

## 1. Native Codecs: `.arbor` v1 Binary & Strict RFC-8259 JSON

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

## 3. Branchless Hybrid Top-6 & Cache-Tiled CPU Inference (`tree/predict.rs`)

Inference in `arborsum-core::tree` enforces `#![deny(unsafe_code)]`, with `tree/ir.rs` 100% safe Rust and targeted, audited `#[allow(unsafe_code)]` inner-loop indexing confined strictly to `tree/predict.rs` (verified to `0`-ULP against a safe scalar oracle and under Miri strict-provenance per `AGENTS.md` §3). It achieves up to `6.22` IPC on P-cores with `0`-ULP `single == seq == 1T == NT` parity:

1. **Upfront deterministic `±inf` validation:** Scans input views once (in parallel above `16,384` cells) and reports the lexicographically earliest `(row, col)` infinity via `ArborError::InvalidFloat`.
2. **Cache-tiled outer loop (`INFER_ROW_TILE = 64`, `INFER_TREE_TILE = 32`):** Keeps output accumulators and active tree nodes hot in L1d/L2 while preserving strict sequential tree summation `(((base_score + tree_0) + tree_1) + ... + tree_{T-1})` per row.
3. **Specialized kernels dispatched per tree:**
   - **Constant stump fast path (`max_depth == 0`):** Adds scalar leaf value across the row tile without branching (`259.3 Mrows/s` on 200 stumps at 6T).
   - **Portable stack-resident branchless `FlatArrayTree<6>`:** For standard numerical trees with `max_depth <= 6` and tile height $\ge 16$, materializes a complete binary heap array on the stack (`63` internal slots + `64` leaf slots; shallow leaves are replicated down to depth 6 as dummy self-routing nodes). Traverses 8 rows simultaneously with **zero data-dependent branches** (`idx = 2 * idx + 1 + usize::from(!go_left)`), allowing out-of-order CPUs to sustain `4.6–5.3` IPC and `3.75–8.89 Mrows/s`.
   - **Portable Hybrid Top-6 `FlatArrayTree` + sparse tail (`max_depth > 6`, numerical, standard):** Runs the branchless Top-6 `FlatArrayTree` over all rows in a 64-row L1d sub-tile, immediately resolves rows terminating at depth $\le 6$, and compacts only the remaining deeper-path rows into stack-resident sparse tail queues finished by 8-row/4-row interleaved ILP (falling back directly to 8-row deep ILP on small tiles).
   - **Mixed categorical / extended routing kernel:** Evaluates left/right categorical bitsets, `FLAG_STRICT_LT`, and `FLAG_ZERO_AS_MISSING` with exact parity.
4. **Zero-allocation `ColMajorView` stack-tile transpose:** For narrow column-major inputs (`n_cols <= 64`), transposes row tiles (`64..=256` rows) into an odd-strided L1d-resident stack buffer (`~32.5 KiB`, avoiding 4K aliasing and L1d set conflicts) before invoking the row-major `FlatArrayTree<6>` / Hybrid Top-6 kernel.
