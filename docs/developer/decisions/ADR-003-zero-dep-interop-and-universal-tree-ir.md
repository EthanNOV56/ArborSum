# ADR-003: Zero-Dependency Model Interoperability & Universal Flat Tree IR

- **Status:** Accepted (`v0.1.0`)
- **Scope:** `arborsum-core` (`tree`, `io`), `arborsum-gbdt`, `arborsum-forest`, `arborsum-shap`

---

## Context

In many ML ecosystems, GBDT models, Random Forests, Isolation Forests, and imported LightGBM/XGBoost models each maintain incompatible tree data structures, separate inference loops, and duplicated SHAP explainers. Meanwhile, serialization often pulls in heavy third-party JSON/binary libraries that still struggle with exact IEEE-754 bit preservation (`-0.0`, `+inf` split thresholds, 64-bit categorical bitsets) and untrusted-input OOM bombs.

## Decision

1. **Universal 32-byte `TreeNode` + `FlatTree` + `TreeEnsemble` IR in `arborsum-core::tree`:**
   - Hot traversal state is stored in `#[repr(C, align(32))]` `TreeNode` (32 bytes, 2 per 64B cache line) inside 64-byte aligned `AlignedVec<TreeNode, 64>` in forward-topological BFS order (`parent < child`).
   - Cold training and interpretability metadata (`TreeNodeStat`: `sum_hess`, `base_value`, `split_gain`, `sample_count`, `parent`) lives in an optional parallel slice (`Option<Vec<TreeNodeStat>>`).
   - Every ArborSum model family compiles directly to `TreeEnsemble`:
     - `GbdtModel`: `PostTransform::{Identity, Sigmoid, Exp, Softmax}`, `num_outputs = 1` or `K`.
     - `Cart*`, `RandomForest*`, `ExtraTrees*`: pre-averaged `1 / T` leaf weights with `PostTransform::Identity` (`num_outputs = 1` for regression and binary $K = 2$ classification emitting $1$ / $T$ class-1 probability trees; `num_outputs = K` for multiclass $K \ge 3$ emitting $K$ / $T \cdot K$ trees).
     - `IsolationForest`: leaf values $(d_\ell + c(n_\ell)) / T$ with `PostTransform::Identity`, so `TreeEnsemble::predict_block_into` directly computes mean path length $E[h(x)]$.
2. **Three extended routing flags on `TreeNode::flags` for exact C++ codec fidelity:**
   - Standard ArborSum splits use `fval <= threshold`, `NaN -> default_left`, and left-going categorical bitsets.
   - To import upstream LightGBM v4 and XGBoost v3.5.0 models with zero semantic loss, `TreeNode::flags` adds three explicit bits:
     - `FLAG_STRICT_LT` (`0x08`): strict `fval < threshold` (XGBoost).
     - `FLAG_ZERO_AS_MISSING` (`0x10`): `|fval| <= 1e-35_f32 as f64` treated as missing (LightGBM `MissingType::Zero`).
     - `FLAG_CAT_RIGHT_BITSET` (`0x20`): right-going categorical bitset with asymmetric unseen-category routing (XGBoost `kCategorical`).
   - Standard trees (`!has_extended_routing()`) take the zero-overhead fast path (`FlatArrayTree<6>` / 8-row deep ILP) without branching on extended flags.
3. **Four zero-dependency, safe-Rust codecs in `arborsum-core::io` (plus `arborsum-gbdt::io`):**
   - **`.arbor` v1 binary:** Explicit little-endian framing, IEEE 802.3 CRC-32 trailer, `checked_mul` anti-OOM pre-allocation guards, and optional Section 3 `"GBDT"` metadata skipped transparently by `TreeEnsemble::from_arbor_bytes`.
   - **Strict RFC-8259 JSON:** Pure-Rust parser (`MAX_JSON_DEPTH = 64`), `0`-ULP shortest round-trip `f64` writer, and 16-hex `u64` bitset/seed encoding.
   - **LightGBM v4 `.txt` & XGBoost v3.5.0 `.json`:** Bidirectional codecs handling `decision_type` truth tables, `base_score` link inversions, `f32::next_up()` boundary conversion, and child-swap categorical/pure-`NaN` transforms.

## Consequences

### Positive
- One inference engine (`FlatArrayTree<6>`, 8-row ILP, `ColMajor` stack tile) accelerates GBDT, CART, Random Forest, ExtraTrees, Isolation Forest, and imported LightGBM/XGBoost models alike.
- One interpretability crate (`arborsum-shap`) explains every ArborSum and imported LightGBM/XGBoost model uniformly.
- Verified live bidirectional parity (`<= 1e-12` vs LightGBM v4; `<= 1e-5` `f32` / `0.0` `f64` round-trip vs XGBoost v3.5.0) and `0`-ULP native binary/JSON round-trips with zero external crates.

### Trade-Offs
- Imported XGBoost `.json` trees lack internal node sample covers (`stats == None`); `arborsum-shap` handles this cleanly via explicit `InterventionalTreeShapExplainer` or `TreeShapExplainer::from_background_cover`.
- Unsupported upstream extensions (LightGBM linear trees, XGBoost `gblinear` / vector leaves) are rejected explicitly with `ArborError::InvalidData` rather than approximated.
