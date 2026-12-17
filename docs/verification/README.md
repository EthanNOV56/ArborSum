# Verification & Benchmarks

ArborSum treats numerical correctness, bit-exact determinism, memory safety, and verifiable CPU performance as release-gating engineering artifacts rather than informal aspirations.

This pillar collects the empirical evidence, differential parity matrices, adversarial numerical boundary proofs, and reproducible benchmark protocols backing `v0.1.0`.

---

## Documents in This Pillar

| Document | Contents |
| --- | --- |
| [**Cross-Ecosystem Parity**](cross-ecosystem-parity.md) | Live bidirectional LightGBM v4 `.txt` and XGBoost v3.5.0 `.json` prediction parity (`<= 1e-12` / `<= 1e-5` `f32`), 9-objective training convergence parity, Fisher categorical parity, forest statistical parity, and exact $2^p$ brute-force Shapley oracle verification. |
| [**Adversarial Numerical Boundaries**](adversarial-numerical-boundaries.md) | Exhaustive catalogue of floating-point, cancellation, missing-value, categorical-bitset, EFB conflict, quantile-renewal, forest-impurity, Isolation Forest, codec anti-OOM, and TreeSHAP boundary traps verified in automated tests. |
| [**Reproducibility Manifest**](reproducibility-manifest.md) | Verified `--release` M5 & M6 benchmark tables across 6T P-core (`0-5`) and 14T hybrid (`0-13`) topologies, hardware PMU counters (`perf stat`), M7 benchmark suite protocol (`just bench-m7`), and exact reproduction commands. |

---

## Mandatory Workspace Verification Gates

Every change in ArborSum must pass the following verification layers sequentially (see [`justfile`](../../justfile) and [`AGENTS.md`](../../AGENTS.md)):

| Gate | Command | Scope & Pass Criteria |
| --- | --- | --- |
| **Formatting & Lint** | `just fmt-check` & `just clippy` | Rust 2024 formatting; zero compiler or Clippy warnings (`-D warnings`), including workspace `deny` lints on `unsafe_op_in_unsafe_fn`, `undocumented_unsafe_blocks`, `multiple_unsafe_ops_per_block`, `todo`, `unimplemented`, and `dbg_macro`. |
| **Full Unit & Integration Suite** | `just test` | All unit tests, property tests, differential `Scalar == Avx2` tests, $2^p$ brute-force Shapley coalition oracles, codec fuzz/anti-OOM tests, and CLI harness tests across all 6 workspace crates. |
| **Zero-Allocation Hot-Loop Audits** | `cargo test --test zero_alloc* --test shap_axioms_and_zero_alloc` | Custom `CountingAllocator` (`GlobalAlloc`) integration tests proving strictly **0 heap allocations** inside `DataPartition::split`, `TrainingScratchArena`, `GbdtWorkspace::build_next_tree_into_buffer`, `ForestBuilderWorkspace::build_trees_zero_alloc`, `IsolationBuilderWorkspace::build_trees_zero_alloc`, and `ShapWorkspace` batch evaluation. |
| **Miri Strict-Provenance & AVX2 Audits** | `just miri` & `just miri-avx2` | `MIRIFLAGS="-Zmiri-strict-provenance"` across `arborsum-core` unsafe primitives (`AlignedVec`, `HistogramPool`, `PerThreadScratch`, `ThreadPool`) plus `RUSTFLAGS="-C target-feature=+avx2"` across `partition::` and `kernels::` SIMD kernels. |
| **MSRV, Docs, & Supply-Chain Audit** | `just msrv`, `just doc`, `just deny` | Clean compilation on Rust `1.88`, `RUSTDOCFLAGS="-D warnings"` zero-warning rustdoc, and `cargo-deny` license/advisory/source verification. |
| **Topological Release Packaging** | `just publish-check` | Offline topological dry-run packaging across `arborsum-core` → `arborsum-gbdt` / `arborsum-forest` / `arborsum-shap` → `arborsum` (`publish = false` on `arborsum-bench`). |
| **Live C++ Differential Oracles** | `just bench-m5`, `just bench-m6`, `just bench-m7` | Live release comparisons against C++ LightGBM v4 and XGBoost v3.5.0 (`xgb_oracle`) over shared deterministic splits and exported/imported models. |

---

## Related Documentation

- [Verification & Differential Oracle Architecture](../developer/architecture/verification-and-oracles.md)
- [Documentation Hub](../README.md)
- [User Guide](../user-guide/README.md)
