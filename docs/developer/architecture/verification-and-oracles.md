# Verification & Differential Oracle Architecture

ArborSum's correctness guarantees rest on layered, automated verification rather than spot-checking. Every layer tests a distinct failure surface: undefined behavior, heap allocation regressions, floating-point drift, algorithmic correctness against independent mathematical oracles, and cross-ecosystem interoperability.

---

## 1. Five-Layer Verification Pyramid

### Layer 1: Static & Lint Invariants
Workspace-level lints in [`Cargo.toml`](../../../Cargo.toml) enforce at compile time:
- `unsafe_op_in_unsafe_fn = "deny"`
- `unused_must_use = "deny"`
- `clippy::undocumented_unsafe_blocks = "deny"`
- `clippy::multiple_unsafe_ops_per_block = "deny"`
- `clippy::dbg_macro = "deny"`, `clippy::todo = "deny"`, `clippy::unimplemented = "deny"`
- Crate-level `#![forbid(unsafe_code)]` on all L1/L2 crates and `#![deny(unsafe_code)]` on `arborsum-core`.
- Rustdoc link integrity (`RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`), MSRV (`cargo +1.88 check --all-targets`), and supply-chain policy (`cargo deny check` via [`deny.toml`](../../../deny.toml)).

### Layer 2: Miri Strict-Provenance & AVX2 UB Audits
All unsafe primitives inside `arborsum-core` are executed under Miri with strict pointer provenance (`-Zmiri-strict-provenance`):
- `just miri` tests `AlignedVec`, `HistogramPool` disjoint slot borrows, `PerThreadScratch` disjoint thread pointers, `ThreadPool` scoped synchronization, and safe core logic.
- `just miri-avx2` compiles with `RUSTFLAGS="-C target-feature=+avx2"` and runs the actual AVX2 SIMD `partition::` and `kernels::` intrinsics directly inside Miri to detect out-of-bounds loads, unaligned casts, or aliasing violations.

### Layer 3: Zero-Allocation Hot-Loop Audits (`CountingAllocator`)
Four dedicated integration test suites install a thread-safe `CountingAllocator` (`#[global_allocator]`) and assert strictly **`0` heap allocations** inside critical training, partitioning, inference, and explanation loops:
- `crates/arborsum-core/tests/zero_alloc.rs` — `TrainingScratchArena`, `ThreadPool`, and `TreeEnsemble` tiled inference.
- `crates/arborsum-core/tests/zero_alloc_partition.rs` — `DataPartition::split` across dense, sparse, nibble-packed, and EFB columns (both `Scalar` and `Avx2`).
- `crates/arborsum-gbdt/tests/zero_alloc_gbdt.rs` — `GbdtWorkspace::build_next_tree_into_buffer` across leaf-wise, depth-wise, row-wise, col-wise, categorical, GOSS, and quantile leaf renewal.
- `crates/arborsum-forest/tests/zero_alloc_forest.rs` — `ForestBuilderWorkspace::build_trees_zero_alloc` and `IsolationBuilderWorkspace::build_trees_zero_alloc`.
- `crates/arborsum-shap/tests/shap_axioms_and_zero_alloc.rs` — `TreeShapExplainer::explain_block_with_workspace_into` and `InterventionalTreeShapExplainer::explain_block_with_workspace_into`.

### Layer 4: Exact Mathematical & Differential Scalar Oracles
1. **Scalar-vs-AVX2 `0`-ULP parity:** Every SIMD kernel in `partition/simd_x86.rs` and `kernels/simd_x86.rs` has a 100% safe scalar counterpart selectable via `PartitionBackend::Scalar` / `KernelBackend::Scalar`. Differential tests verify exact bit-for-bit equality across odd tail lengths, unaligned slices, heavy duplicates, and extreme floats.
2. **Finite-difference & analytic loss checks:** Every objective in `arborsum-core::kernels::objective` is verified against central finite differences of its loss function and closed-form optimal constant predictions.
3. **Histogram subtraction oracle:** Guarded `parent - smaller_child` subtraction is differentially verified against direct row-scan recomputation on deep trees and $10^8$-scaled extreme weights.
4. **Authoritative $2^p$ Shapley coalition oracles:** `arborsum-shap` tests enumerate all $2^p$ feature subsets ($p \in \{3, 5, 7, 8\}$) for both path-dependent $v_x^{\text{path}}(S)$ and interventional $v_x^{\text{int}}(S)$ games, plus exact pairwise interaction indices $\Phi_{i,j}^{\text{oracle}}(x)$, asserting `< 1e-12` agreement against `Linear`, `PathDependent`, `Interventional`, and `explain_interactions_block_into`.
5. **Determinism oracle:** Automated suites verify `0`-ULP bit identity across `1T == 2T == 4T == NT` within each parallel mode (`ForceColWise`, `ForceRowWise`, `Auto`) and `Unbundled == Lossless EFB` within mode (plus tight cross-mode numerical parity for GBDT) and `single == 1T == NT` (for inference and SHAP).

### Layer 5: Live C++ Differential Oracles (`arborsum-bench`)
The dev-only [`arborsum-bench`](../../../crates/arborsum-bench/src/main.rs) harness drives live upstream C++ binaries over identical deterministic synthetic CSV splits generated from `arborsum_core::synthetic`:
- **LightGBM v4 (`lightgbm`):** Invoked with matched hyperparameters (`deterministic=true`, `force_col_wise=true`, matching `num_leaves`, `max_bin`, `lambda_l2`, `min_data_in_leaf`, `min_sum_hessian_in_leaf`) for training parity, and via `task=predict` for bidirectional `.txt` model interop (`<= 1e-12` gate).
- **XGBoost v3.5.0 (`xgb_oracle`):** A minimal C++ driver ([`crates/arborsum-bench/tools/xgb_oracle.cpp`](../../../crates/arborsum-bench/tools/xgb_oracle.cpp)) linking directly against `libxgboost` with `--grow-policy lossguide|depthwise` and `--model-in` / `--model-out` for exact bidirectional `.json` interop (`<= 1e-5` `f32` gate + `<= 1e-12` `f64` round-trip).
- **Hardware PMU Instrumentation (`perf.rs`):** Runs `perf stat -x, --no-scale` outside CPU affinity pinning (`taskset -c`) to capture exact cycles, instructions, IPC, L1d/LLC load miss ratios, and branch misprediction rates cleanly on hybrid P-core/E-core topologies.

---

## 2. Related Documentation

- [Verification & Benchmarks Hub](../../verification/README.md)
- [Cross-Ecosystem Parity](../../verification/cross-ecosystem-parity.md)
- [Adversarial Numerical Boundaries](../../verification/adversarial-numerical-boundaries.md)
- [Reproducibility Manifest](../../verification/reproducibility-manifest.md)
