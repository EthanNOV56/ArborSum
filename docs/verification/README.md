# Verification & Benchmarks

ArborSum treats numerical correctness, bit-exact determinism, memory safety, and verifiable CPU performance as release-gating engineering artifacts rather than informal aspirations.

This pillar collects the empirical evidence, cross-ecosystem differential parity matrices, adversarial numerical boundary proofs, and reproducible `--release` benchmark protocols backing the upcoming **`v0.3.0`** release (`master` `a5b4c10`, with unchanged inference/large-scale baselines from `b8acc3d`).

---

## Verified Release-Gate Snapshot (`master` `a5b4c10`)

- **Build & Runtime:** `git a5b4c10` (clean, `master`) · `--release` (`x86_64-linux`) · `rustc 1.100.0 (0ef1bc386 2026-11-09)` · SIMD runtime=`[sse4.2, avx2, fma]`
- **Hardware:** `Intel(R) Core(TM) Ultra 9 285H` · `16` online / `14` L3-coherent CPUs (allowed `0-15`) · `30.3 GiB` RAM · `Linux 7.0.0-56-generic` · `governor=powersave` · `smt=off`
- **Workspace Gates:**
  - `cargo fmt --all -- --check`: **PASS**
  - `cargo clippy --workspace --all-targets -- -D warnings`: **PASS (`0` warnings)**
  - `cargo test --workspace`: **PASS (`640/640` passed, `0` failed, `0` ignored across `49` suites)**
  - `MIRIFLAGS="-Zmiri-strict-provenance" RUSTFLAGS="-C target-feature=+avx2"` on `arborsum-core --lib -- partition:: kernels:: tree::predict::`: **PASS (`67/67` passed, `0` failed)**
  - `cargo package --workspace --list --offline`: **PASS**

---

## Documents in This Pillar

| Document | Contents |
| --- | --- |
| [**Cross-Ecosystem Parity**](cross-ecosystem-parity.md) | Live `--release` parity against LightGBM `4.7.0`, XGBoost `3.4.1`, CatBoost `1.2.10`, scikit-learn `1.10.0`, upstream `shap` `0.54.1`, ONNX Runtime `1.32.0`, `lleaves` `1.3.0`, Treelite `4.8.1` / `tl2cgen` `1.0.0`, and YDF `0.17.0` across 16 GBDT objectives/modes (including `Gamma`, `MultiRMSE`, `MultiQuantile`, `NormalNLL`, and Covertype `mc-7` Oblivious Vector-Leaf), Exact CART / RF / Exact ExtraTrees / Isolation Forest, and greedy + oblivious/vector-leaf TreeSHAP. |
| [**Adversarial Numerical Boundaries**](adversarial-numerical-boundaries.md) | Exhaustive catalogue of floating-point, `2^20` histogram-subtraction cancellation, missing-value, categorical-bitset, EFB conflict, `Gamma` (`y <= 0` fail-closed), `NormalNLL` (zero-variance & `1e-50..1e13`), fail-closed custom `EvalSet` (`#19`), forest-impurity, CSR weighted-quantile, `.arbor`/JSON v3 anti-OOM, and empty symmetric oblivious cell (`0.5/0.5`) zero-cover TreeSHAP boundary traps verified in automated tests. |
| [**Reproducibility Manifest**](reproducibility-manifest.md) | Verified `--release` `1T` & `14T` benchmark tables from `bench-v02`, `bench-rivals`, `bench-rivals-ext` (4-regime inference, California Housing, Covertype `mc-7`, `250k×64` & `1M×32` large-scale scaling + isolated RSS), transparent `bench-r-rivals` environment notes, and exact reproduction commands. |

---

## Mandatory Workspace Verification Gates

Every change in ArborSum must pass the following verification layers sequentially (see [`justfile`](../../justfile) and [`AGENTS.md`](../../AGENTS.md)):

| Gate | Command | Scope & Pass Criteria |
| --- | --- | --- |
| **Formatting & Lint** | `just fmt-check` & `just clippy` | Rust 2024 formatting; zero compiler or Clippy warnings (`-D warnings`), including workspace `deny` lints on `unsafe_op_in_unsafe_fn`, `undocumented_unsafe_blocks`, `multiple_unsafe_ops_per_block`, `todo`, `unimplemented`, and `dbg_macro`. |
| **Full Unit & Integration Suite** | `just test` | `640/640` tests across `49` suites covering unit tests, independent brute-force & adversarial numerical oracles, `Scalar == Avx2` differential tests, `1T == NT` determinism, $2^p$ Shapley coalition oracles (greedy & oblivious/vector-leaf), v1/v2/v3 codec fuzz/anti-OOM tests, and CLI harness tests across all 6 workspace crates. |
| **Zero-Allocation Hot-Loop Audits** | `cargo test --test zero_alloc* --test shap_axioms_and_zero_alloc` | Custom `CountingAllocator` (`GlobalAlloc`) integration tests proving strictly **0 heap allocations** inside `DataPartition::split`, `TrainingScratchArena`, `GbdtWorkspace::build_next_tree_into_buffer` (including `Oblivious` and `VectorLeaf`), `ForestBuilderWorkspace`, `ExactCustomForestBuilder`, `HistogramCustomForestBuilder`, `IsolationBuilderWorkspace`, and `ShapWorkspace` batch evaluation. |
| **Miri Strict-Provenance & AVX2 Audits** | `just miri` & `just miri-avx2` | `MIRIFLAGS="-Zmiri-strict-provenance"` across `arborsum-core` unsafe primitives (`AlignedVec`, `HistogramPool`, `PerThreadScratch`, `ThreadPool`) plus `RUSTFLAGS="-C target-feature=+avx2"` across `partition::`, `kernels::`, and `tree::predict::` (`67/67` PASS). |
| **MSRV, Docs, & Supply-Chain Audit** | `just msrv`, `just doc`, `just deny` | Clean compilation on Rust `1.88`, `RUSTDOCFLAGS="-D warnings"` zero-warning rustdoc, and `cargo-deny` license/advisory/source verification. |
| **Topological Release Packaging** | `just publish-check` | Offline topological dry-run packaging across `arborsum-core` → `arborsum-gbdt` / `arborsum-forest` / `arborsum-shap` → `arborsum` (`publish = false` on `arborsum-bench`). |
| **Tier-A & Cross-Ecosystem Rival Benchmarks** | `bench-v02`, `bench-rivals`, `bench-rivals-ext`, `bench-r-rivals`, `bench-m5`–`m7` | Quiet serialized `--release` `1T`/`NT` runs embedding full `RunEnvironment` provenance against LightGBM, XGBoost, CatBoost, scikit-learn, `shap`, ONNX Runtime, `lleaves`, Treelite, YDF, and optional R `ranger`/`grf`. |

---

## Related Documentation

- [Verification & Differential Oracle Architecture](../developer/architecture/verification-and-oracles.md)
- [Benchmark & Numerical Parity Plan](../developer/benchmark-plan.md)
- [Documentation Hub](../README.md)
- [User Guide](../user-guide/README.md)
