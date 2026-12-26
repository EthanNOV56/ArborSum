# Verification & Benchmarks

ArborSum treats numerical correctness, bit-exact determinism, memory safety, and verifiable CPU performance as release-gating engineering artifacts rather than informal aspirations.

This pillar collects the empirical evidence, cross-ecosystem differential parity matrices, adversarial numerical boundary proofs, and reproducible `--release` benchmark protocols backing the upcoming **`v0.3.0`** / **`#24`** (`v0.3.1`) release (`master` `34618f2`).

---

## Verified Release-Gate Snapshot (`master` `34618f2`)

- **Build & Runtime:** `git 34618f2` (clean, `master`) · `--release` (`x86_64-linux`) · `rustc 1.100.0 (0ef1bc386 2026-11-09)` · SIMD runtime=`[sse4.2, avx2, fma]`
- **Hardware:** `Intel(R) Core(TM) Ultra 9 285H` · `16` online / `14` L3-coherent CPUs (allowed `0-15`) · `30.3 GiB` RAM · `Linux 7.0.0-56-generic` · `governor=powersave` · `smt=off`
- **Workspace Gates:**
  - `cargo fmt --all -- --check`: **PASS**
  - `cargo clippy --workspace --all-targets -- -D warnings`: **PASS (`0` warnings)**
  - `cargo test --workspace`: **PASS (`646/646` passed, `0` failed, `0` ignored across all workspace suites)**
  - `MIRIFLAGS="-Zmiri-strict-provenance" RUSTFLAGS="-C target-feature=+avx2"` on `arborsum-core --lib -- partition:: kernels:: tree::predict::`: **PASS (`67/67` passed, `0` failed)**
  - `cargo package --workspace --list --offline`: **PASS**
- **Key `#24` Measured Highlights (`34618f2`, `1T` / `14T`):**
  - `predict_leaf_matrix_into`: `0.336 ms` `14T` (`5.04×` speedup, `119.2 Mrows/s`) · `push_pass1` `ColMajor` packed/strided `1.31 / 1.33 ms` (`6.94×–7.24×`, `RowMajor` `1.22 ms` `8.26×`)
  - Micro-batch `B=64`: `21.63 µs` (beating `lleaves` `27.43 µs`) · `100k` offline: `2.78 ms` (`35.9 Mrows/s`, `12.4×` LightGBM)
  - Large-scale & Covertype: `1M×32` `l2` `690.5 ms`, `binary` `nondet` `867.3 ms < det` (`901.8 ms`), `250k×64` `1T` RSS `134.2 MiB` (`-26%`); Covertype LeafWise `1,470.8 ms` (beating LightGBM `1,824.1 ms`), Oblivious Vector-Leaf `590.1 ms` (`1.72×` vs CatBoost) & `98.8–104.2 Mrows/s`
  - Multiclass & `normal-nll`: `multiclass-softmax`/`ova` `48.5 / 47.7 ms` (beating CatBoost `53.6 / 49.7 ms`), `normal-nll` `1T` `231.0 ms` (beating CatBoost `264.0 ms`)
  - TreeSHAP: `interventional` `10.11 / 1.23 ms` (`10.0×` `1T` / `12.9×` `14T`, `167.6×` vs `shap-cpp`), `linear-treeshap` `-27%`, `from_background_cover` `3.05×`

---

## Documents in This Pillar

| Document | Contents |
| --- | --- |
| [**Cross-Ecosystem Parity**](cross-ecosystem-parity.md) | Live `--release` parity against LightGBM `4.7.0`, XGBoost `3.4.1`, CatBoost `1.2.10`, scikit-learn `1.10.0`, upstream `shap` `0.54.1`, ONNX Runtime `1.32.0`, `lleaves` `1.3.0`, Treelite `4.8.1` / `tl2cgen` `1.0.0`, and YDF `0.17.0` across 16 GBDT objectives/modes (including `Gamma`, `MultiRMSE`, `MultiQuantile`, `NormalNLL`, and Covertype `mc-7` Oblivious Vector-Leaf), Exact CART / RF / Exact ExtraTrees / Isolation Forest, and greedy + oblivious/vector-leaf TreeSHAP. |
| [**Adversarial Numerical Boundaries**](adversarial-numerical-boundaries.md) | Exhaustive catalogue of floating-point, `2^20` histogram-subtraction cancellation, missing-value, categorical-bitset, EFB conflict, `Gamma` (`y <= 0` fail-closed), `NormalNLL` (zero-variance & `1e-50..1e13`), fail-closed custom `EvalSet` (`#19`), forest-impurity, CSR weighted-quantile, `.arbor`/JSON v3 anti-OOM, and empty symmetric oblivious cell (`0.5/0.5`) zero-cover TreeSHAP boundary traps verified in automated tests. |
| [**Reproducibility Manifest**](reproducibility-manifest.md) | Verified `--release` `1T` & `14T` benchmark tables from `bench-v02`, `bench-rivals`, `bench-rivals-ext` (4-regime inference, California Housing, Covertype `mc-7`, `250k×64` & `1M×32` large-scale scaling + isolated RSS), live `bench-r-rivals` (`ranger 0.18.0` & `grf 2.6.1`), and exact reproduction commands. |

---

## Mandatory Workspace Verification Gates

Every change in ArborSum must pass the following verification layers sequentially (see [`justfile`](../../justfile) and [`AGENTS.md`](../../AGENTS.md)):

| Gate | Command | Scope & Pass Criteria |
| --- | --- | --- |
| **Formatting & Lint** | `just fmt-check` & `just clippy` | Rust 2024 formatting; zero compiler or Clippy warnings (`-D warnings`), including workspace `deny` lints on `unsafe_op_in_unsafe_fn`, `undocumented_unsafe_blocks`, `multiple_unsafe_ops_per_block`, `todo`, `unimplemented`, and `dbg_macro`. |
| **Full Unit & Integration Suite** | `just test` | `646/646` tests covering unit tests, independent brute-force & adversarial numerical oracles, `Scalar == Avx2` differential tests, `1T == NT` determinism, $2^p$ Shapley coalition oracles (greedy & oblivious/vector-leaf), v1/v2/v3 codec fuzz/anti-OOM tests, and CLI harness tests across all 6 workspace crates. |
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
