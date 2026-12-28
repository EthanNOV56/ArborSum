# Specification: `arborsum-shap` (L1)

- **Crate:** `crates/arborsum-shap` (`version = "0.3.0"`, `edition = "2024"`, `rust-version = "1.89"`)
- **Dependencies:** `arborsum-core` only
- **Safety Policy:** `#![forbid(unsafe_code)]` (100% safe Rust)

---

## 1. Configuration & Checked Output Geometries (`config`)

### `ShapOutputLayout`
- Fields: `{ n_rows: usize, n_features: usize }`.
- `checked_buffer_len(&self) -> Result<usize>`: validates `n_rows >= 1`, `n_features >= 1`, and checked `n_rows * (n_features + 1)`.
- `checked_multi_output_buffer_len(&self, num_outputs: usize) -> Result<usize>`: checked `n_rows * num_outputs * (n_features + 1)`.
- **Memory layout:** For sample `r` and output `k in 0..K`, let `base = (r * K + k) * (p + 1)`:
  - `out[base + j] = phi_{j, k}(x_r)` for `j in 0..p`,
  - `out[base + p] = expected_values[k]` ($\phi_{0, k}$),
  - Satisfies Efficiency: `out[base .. base + p + 1].iter().sum::<f64>() == f_raw_k(x_r)`.

### `ShapInteractionLayout`
- Fields: `{ n_rows: usize, n_features: usize, num_outputs: usize }`.
- `checked_buffer_len(&self) -> Result<usize>`: checked `n_rows * num_outputs * (p * p + 1)`.
- **Memory layout:** For sample `r` and output `k`, let `base = (r * K + k) * (p * p + 1)`:
  - `out[base + i * p + j] = Phi_{i, j, k}(x_r)` (symmetric $\Phi_{i,j} = \Phi_{j,i}$, row sums $\sum_j \Phi_{i,j,k} = \phi_{i,k}$),
  - `out[base + p * p] = expected_values[k]`.

### `TreeShapConfig`
- `TreeShapAlgorithm`: `Auto` (selects `PathDependent` for trivial `max_depth <= 1` ensembles and `Linear` for `max_depth >= 2`), `Linear` (Gauss-Legendre $O(T L \lceil D / 2 \rceil)$ with division-free precomputed edge quadrature tables & dynamic row tiling), `PathDependent` (division-free $O(T L D^2)$).
- `CoverSource`: `Auto` (prefers `sum_hess` per tree when all leaves have finite `sum_hess > 0.0`, falling back to `sample_count` otherwise), `SampleCount`, `SumHess`.
- `TreeShapConfig`: `new`, `with_algorithm`, `with_cover_source`, `with_threads`, `with_parallelism`, `validate`.

---

## 2. Public Explainers & Workspaces (`explainer`)

### `ShapWorkspace` & Reusable Interaction Workspaces
- Pre-allocated per-thread scratch container (`max_threads(&self) -> usize`) allocated via `TreeShapExplainer::allocate_workspace` or `InterventionalTreeShapExplainer::allocate_workspace`, plus reusable interaction workspaces allocated via `TreeShapExplainer::allocate_interaction_workspace`.
- Guarantees **0 heap allocations** during single-row and multi-threaded batch SHAP & pairwise interaction evaluation (verified by `crates/arborsum-shap/tests/shap_axioms_and_zero_alloc.rs`).

### `TreeShapExplainer`
- **Constructors:**
  - `new(ensemble: &TreeEnsemble, config: TreeShapConfig) -> Result<Self>` (supports greedy `FlatTree` & symmetric `ObliviousTree`, scalar & multi-output vector-leaf; requires valid `TreeNodeStat` / `ObliviousLeafStat` covers on every tree; rejects `stats == None` with `ArborError::InvalidData`).
  - `from_ensemble(ensemble: &TreeEnsemble) -> Result<Self>` (uses `TreeShapConfig::default()`).
  - `from_background_cover(ensemble: &TreeEnsemble, background: RowBlockView<'_>, config: TreeShapConfig, pool: &ThreadPool) -> Result<Self>` (8-row branchless calibration routing `background` through `ensemble` to compute empirical bottom-up covers, enabling $O(T L D)$ Linear TreeSHAP on `stats == None` ensembles such as imported XGBoost `.json` models).
- **Accessors:** `n_features`, `num_outputs`, `num_trees`, `max_depth`, `config`, `expected_values`, `allocate_workspace`, `allocate_interaction_workspace`.
- **Main Attribution Methods:**
  - Single-row: `explain_row_f32_into`, `explain_row_f64_into`, `explain_row_f32`, `explain_row_f64`.
  - Batch: `explain_block_with_workspace_into` (zero-alloc, barrier-fused `validate_block_no_inf`), `explain_block_into`, `explain_block`, `explain_row_major_f32`.
- **Pairwise Interaction Methods:**
  - `explain_interactions_row_f32_into`, `explain_interactions_row_f64_into`, `explain_interactions_block_with_workspace_into` (zero-alloc), `explain_interactions_block_seq_with_workspace_into` (pool-free zero-alloc), `explain_interactions_block_into`, `explain_interactions_block`.
- **Isolated L0 SIMD:** Delegates fixed-width `f64` quadrature, polynomial `extend`/`unwind`, and runtime-gated `avx512vpopcntdq` / AVX2 `pshufb` interventional popcount kernels to `arborsum_core::kernels::shap_simd` while keeping `arborsum-shap` `#![forbid(unsafe_code)]`.

### `InterventionalTreeShapExplainer`
- **Constructor:** `new(ensemble: &TreeEnsemble, background: RowBlockView<'_>, parallelism: ParallelismConfig) -> Result<Self>` (works on any `TreeEnsemble`, including `stats == None`; rejects empty or `±inf` background matrices upfront).
- **Accessors:** `n_features`, `num_outputs`, `background_rows`, `expected_values`, `allocate_workspace`.
- **Attribution Methods:** `explain_row_f32_into`, `explain_row_f64_into`, `explain_block_with_workspace_into` (zero-alloc), `explain_block_into`, `explain_block`.

---

## 3. Universal Routing, Numerical & Determinism Contracts

1. **Full `TreeNode` routing parity:** Supports standard `<=` numerical splits, `NaN -> default_left`, left-going categorical bitsets, AND extended interop flags (`FLAG_STRICT_LT`, `FLAG_ZERO_AS_MISSING`, `FLAG_CAT_RIGHT_BITSET`).
2. **Non-finite rejection:** Any `±inf` in foreground or background inputs returns `Err(ArborError::InvalidFloat)` deterministically before evaluation.
3. **Shapley axioms:** Exact Efficiency ($\sum_j \phi_j + \phi_0 = f_{\text{raw}}(x)$), Dummy ($\phi_j = 0$ for unused/constant features), Symmetry, and Additivity across trees (`< 1e-12` vs $2^p$ brute-force oracles).
4. **Thread-count determinism:** `0`-ULP bit identity across `single == 1T == NT` for `Linear`, `PathDependent`, `Interactions`, and `Interventional`.

See [Forest & TreeSHAP Algorithm Reference](../algorithms/forest-and-treeshap.md) for mathematical derivations.
