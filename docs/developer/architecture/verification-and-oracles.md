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
- Rustdoc link integrity (`RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`), MSRV (`cargo +1.89 check --all-targets`), and supply-chain policy (`cargo deny check` via [`deny.toml`](../../../deny.toml)).

### Layer 2: 3-Mode Miri Strict-Provenance & SIMD UB Audits
All unsafe primitives inside `arborsum-core` are executed under Miri with strict pointer provenance (`-Zmiri-strict-provenance`):
- `just miri` tests `AlignedVec`, `HistogramPool` disjoint slot borrows, `PerThreadScratch` disjoint thread pointers, `ThreadPool` scoped synchronization, and safe core logic.
- `just miri-avx2` compiles with `RUSTFLAGS="-C target-feature=+avx2,+fma"` and runs AVX2 SIMD `partition::`, `kernels::`, and `tree::predict` intrinsics directly inside Miri.
- `just miri-avx512` compiles with `RUSTFLAGS="-C target-feature=+avx2,+fma,+avx512f,+avx512bw,+avx512dq,+avx512vl,+avx512vpopcntdq"` and verifies all AVX-512 load/store/masked-tail memory operations (`simd_avx512`, `math`, `vector_hist`, `forest_hist`, `shap_simd`, `predict_avx512`) under strict provenance (`0` UB).

### Layer 3: Zero-Allocation Hot-Loop Audits (`CountingAllocator`)
Dedicated single-threaded integration test suites (`-- --test-threads=1`) install a thread-safe `CountingAllocator` (`#[global_allocator]`) and assert strictly **`0` heap allocations** inside critical training, partitioning, SIMD, inference, and explanation loops:
- `crates/arborsum-core/tests/zero_alloc.rs` — `TrainingScratchArena`, `ThreadPool`, L0 SIMD `kernels::{math, vector_hist, shap_simd}`, `CompiledPredictPlan` (`PredictSimdMode::Avx512`), and `TreeEnsemble` tiled inference.
- `crates/arborsum-core/tests/zero_alloc_partition.rs` — `DataPartition::split` across dense, sparse, nibble-packed, and EFB columns (both `Scalar` and `Avx2`).
- `crates/arborsum-gbdt/tests/zero_alloc_gbdt.rs` — `GbdtWorkspace::build_next_tree_into_buffer` across leaf-wise, depth-wise, oblivious, vector-leaf, row-wise, col-wise, categorical, GOSS, and quantile leaf renewal.
- `crates/arborsum-forest/tests/zero_alloc_forest.rs` — `ForestBuilderWorkspace`, `KernelWeightsWorkspace`, `WeightedQuantileWorkspace`, `HistogramCustomForestWorkspace`, and `IsolationBuilderWorkspace`.
- `crates/arborsum-shap/tests/shap_axioms_and_zero_alloc.rs` — `TreeShapExplainer::explain_block_with_workspace_into`, `explain_interactions_block_with_workspace_into`, and `InterventionalTreeShapExplainer::explain_block_with_workspace_into`.

### Layer 4: 100% Public-API Independent Mathematical & Differential Oracles
1. **Scalar-vs-AVX2-vs-AVX-512 `0`-ULP parity:** Every SIMD kernel in `partition/simd_x86.rs`, `kernels/{simd_x86,simd_avx512,math,vector_hist,forest_hist,shap_simd}.rs`, and `tree/{predict,predict_avx512}.rs` has an independent 100% safe scalar oracle verified across odd tail lengths, unaligned slices, heavy duplicates, and adversarial numerical scales (`1e-50..1e13`, subnormals, `±0.0`, `±inf`, `NaN`).
2. **106-bit Double-Double elementary math oracle:** `kernels::math` (`exp_f64`, `ln_f64`, `ln_1p_f64`, `exp_clamped_scaled_f64_into`, `exp_shifted_f64_into`, `sigmoid_pair_f64_into`) is verified to `<= 1.0–2.0 ULP` against an independent 106-bit double-double reference with zero shared constants or polynomials and `0`-ULP `Scalar == Avx2Fma == Avx512`.
3. **Finite-difference, analytic loss & brute-force split oracles:** All 16 objectives in `arborsum-core::kernels::objective` are verified against central finite differences; scalar & multi-output vector splits (`split.rs`, `vector_hist_oracle.rs`, `forest_hist.rs`, `HistogramCustomForestBuilder`) are verified against unpruned brute-force scans.
4. **Histogram subtraction oracle:** Guarded `parent - smaller_child` subtraction is differentially verified against direct row-scan recomputation on deep trees, `2^40` drift, and mixed-channel `1e12` extreme weights.
5. **Authoritative $2^p$ Shapley coalition oracles:** `arborsum-shap` & `shap_simd_oracle.rs` enumerate all $2^p$ feature subsets ($p \in \{3, 5, 7, 8\}$) for path-dependent, interventional, and pairwise interaction games across both `FlatTree` and `ObliviousTree` (scalar & vector-leaf), asserting `<= 1e-12` accuracy and `0.00e0` interaction symmetry.
6. **Determinism & Host-Load-Gated Complex Regression (`bench-complex`):** Automated suites verify `0`-ULP bit identity across `1T == 2T == 4T == NT` within each parallel mode and `single == seq == 1T == NT`; `bench-complex` S1–S8 enforces a portable Host-Load Pre-Flight Gate (`avg CPU < 15%`, `max CPU < 25%`, `free RAM >= 6 GiB`) before timed A/B runs.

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
