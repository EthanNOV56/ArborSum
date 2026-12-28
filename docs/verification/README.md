# Verification & Benchmarks

ArborSum treats numerical correctness, bit-exact determinism, memory safety, and verifiable CPU performance as release-gating engineering artifacts rather than informal aspirations.

This pillar collects the empirical evidence, cross-ecosystem differential parity matrices, adversarial numerical boundary proofs, and reproducible `--release` benchmark protocols backing **`v0.3.0`** (cross-platform benchmark summary in [Benchmarks & Hardware Provenance](../BENCHMARKS.md)).

---

## Verified `v0.3.0` Release-Gate Snapshots

### 1. `v0.3.0` Final CI, Miri, & AVX-512 Complex-Scenario Gate (`master` `c9be954` / `2c6d0d3`)
- **Build & Runtime:** `--release` (`x86_64-windows`, `rustc 1.100.1`, `linearspan-{core,blas} 0.1.6`) · runtime SIMD `[sse4.2, avx2, fma, avx512f, avx512dq, avx512bw, avx512vl, avx512vnni, avx512vpopcntdq]`
- **Hardware:** `AMD Ryzen 7 7800X3D` (`8C/16T`, `2-way SMT`; `8×32 KiB` L1d / `8×1 MiB` L2 / `96 MiB` unified 3D V-Cache L3, `16` L3-coherent CPUs; `31.10 GiB` RAM)
- **Workspace Gates:**
  - `cargo fmt --all -- --check`: **PASS**
  - `cargo clippy --workspace --all-targets -- -D warnings`: **PASS (`0` warnings)**
  - `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`: **PASS (`0` warnings)**
  - `cargo test --workspace`: **PASS (`666/666` passed, `0` failed, `0` ignored across all 6 workspace crates, including 11/11 public-API independent oracle suites & all 17 single-entry `CountingAllocator == 0` gates)**
  - `cargo +1.89 check --workspace --all-targets`: **PASS (MSRV `1.89`)**
  - 3-mode Miri strict provenance (`just miri`, `just miri-avx2`, `just miri-avx512` with `+avx512f,+avx512dq,+avx512vl,+avx512bw,+avx512vpopcntdq,+fma`): **PASS (`0` UB)**
  - Quiet-host `bench-complex --scale standard` (`avg CPU 3.5%–4.7% < 15%`, `max 3.7%–7.5% < 25%`, `valid_for_ab = true`): **`100%` `0`-ULP** across S1–S8 and `LinearSpan 0.1.5 → 0.1.6` (`5/5` S8 canaries, `64/64` checksums); see [Benchmarks §2](../BENCHMARKS.md#2-platform-2--complex-scenario-avx-512--wave-6-roofline-suite-x86_64-windows-full-avx-512).

### 2. Cross-Ecosystem Linux AVX2 Rival Baseline (`a63b2e6`)

- **Build & Runtime:** `git a63b2e6` (clean, `master`) · `--release` (`x86_64-linux`) · `rustc 1.100.0 (0ef1bc386 2026-11-09)` / `LLVM 23.1.5` · `Ubuntu 26.04.1 LTS` / `Linux 7.0.0-56-generic` / `glibc 2.43` · SIMD runtime=`[sse4.2, avx2, fma]`
- **Hardware:** `Intel(R) Core(TM) Ultra 9 285H` (`16C/16T`, `smt=off`: `6 P-cores @ 5.4 GHz` [48 KiB L1d / 3 MiB L2] + `8 E-cores @ 4.5 GHz` [32 KiB L1d / 2×4 MiB shared L2] + `2 LP-E cores @ 2.5 GHz` [2 MiB shared L2, outside L3]; `24 MiB` shared L3 across CPUs `0-13` = `14` L3-coherent CPUs; `30.3 GiB` RAM; `governor=powersave`, `EPP=performance`)
- **Key Measured Rival Highlights (`a63b2e6`, `1T` / `14T`, `repeats=3`):**
  - **Core Predict & Binning:** `predict_leaf_matrix_into` `0.348 ms` `14T` (`115.0 Mrows/s`) · `push_pass1` `RowMajor` `1.36 ms` (`3,070 Mcells/s`), `ColMajor` packed `1.44 ms` (`2,885 Mcells/s`), `CSR` `1.20 ms` (`3,469 Mcells/s`) · `B=1` `Oblivious d=6` `0.410 µs` (`236×` vs CB) & `FlatTree` `1.456 µs` · `B=64` `21.35 µs` (beats `lleaves` `27.69 µs`) · `100k` `25.17 ms` `1T` / `3.24 ms` `14T` (`30.9 Mrows/s`) · `cal-l2`/`huber`/`quantile90` Pred `0.285–0.302 ms` (`#1`) · `cal-rf` (`d=12, 100t`) Pred `1.176–1.184 ms` (`19.9×` vs `sklearn`)
  - **GBDT & Covertype:** `1M×32` `l2` `699.3 ms`, `binary` `804.1 ms`, `250k×64` `312.4–313.6 ms` (`1T` RSS `134.1 MiB`, `~2×–2.5×` lower than rivals); Covertype `Oblivious VL` `699.3 ms` (`1.48×` vs CB `1,038 ms`) & `66.7–79.9 Mrows/s`; Covertype `LeafWise` `1,834.8 ms` (beats LGB `1,858 ms` & XGB `2,280 ms`); `gbdt-multiclass-ova-k4` `61.19 ms` (`6.17×`); `normal-nll` `1T` `230.4 ms` (beats CB `282.2 ms`)
  - **Forest & R Rivals (`ranger 0.18.0` / `grf 2.6.1`):** `Exact ExtraTrees` beats R `ranger` RMSE on both `8k` (`-0.83%`, `17.3×` train) and `50k` (`-1.54%`, `21.5×` train); `SparseKernelWeights` (`1k×8k, 200t`) `15.48 ms` `1T` / `3.23 ms` `14T` (`309.7 kQ/s`, **`20.21×` vs R `grf`**); Honest RF `33.9 ms` (`5.53×` train / `34.6×` pred vs `grf`); `cart-reg-hist-f64` positive `1.23×` scaling
  - **TreeSHAP:** `linear-treeshap` `3.77 / 0.44 ms` (`1.80×` vs `shap-cpp`); `path-dependent` `4.73 / 0.54 ms` (`1.43×` vs `shap-cpp` even in $O(TLD^2)$ mode!); `interventional` (`bg=64`) `10.09 / 1.22 ms` (**`20.4×` 1T / `168.8×` 14T vs `shap-cpp`**); `interactions` `13.84 / 2.18 ms` (**`18.4×` 1T vs `shap-cpp`**); `oblivious-vl-mc4` `12.03 / 1.97 ms` (`12.7×` / `17.2×` vs CB)

---

## Documents in This Pillar

| Document | Contents |
| --- | --- |
| [**Benchmarks & Hardware Provenance**](../BENCHMARKS.md) | Hardware-separated summary of both Platform 1 (`x86_64` Linux AVX2 cross-ecosystem rivals) and Platform 2 (`x86_64` Windows AVX-512 `bench-complex` S1–S8 Wave-1..6D & `LinearSpan 0.1.6` A/B results). |
| [**Cross-Ecosystem Parity**](cross-ecosystem-parity.md) | Live `--release` parity against LightGBM `4.7.0`, XGBoost `3.4.1`, CatBoost `1.2.10`, scikit-learn `1.10.0`, upstream `shap` `0.54.1`, ONNX Runtime `1.32.0`, `lleaves` `1.3.0`, Treelite `4.8.1` / `tl2cgen` `1.0.0`, and YDF `0.17.0` across 16 GBDT objectives/modes (including `Gamma`, `MultiRMSE`, `MultiQuantile`, `NormalNLL`, and Covertype `mc-7` Oblivious Vector-Leaf), Exact CART / RF / Exact ExtraTrees / Isolation Forest, and greedy + oblivious/vector-leaf TreeSHAP. |
| [**Adversarial Numerical Boundaries**](adversarial-numerical-boundaries.md) | Exhaustive catalogue of floating-point, `2^20` histogram-subtraction cancellation, missing-value, categorical-bitset, EFB conflict, `Gamma` (`y <= 0` fail-closed), `NormalNLL` (zero-variance & `1e-50..1e13`), fail-closed custom `EvalSet` (`#19`), forest-impurity, CSR weighted-quantile, `.arbor`/JSON v3 anti-OOM, and empty symmetric oblivious cell (`0.5/0.5`) zero-cover TreeSHAP boundary traps verified in automated tests. |
| [**Reproducibility Manifest**](reproducibility-manifest.md) | Verified `--release` `1T` & `14T` benchmark tables from `bench-v02`, `bench-rivals`, `bench-rivals-ext` (4-regime inference, California Housing, Covertype `mc-7`, `250k×64` & `1M×32` large-scale scaling + isolated RSS), live `bench-r-rivals` (`ranger 0.18.0` & `grf 2.6.1`), and exact reproduction commands. |

---

## Mandatory Workspace Verification Gates

Every change in ArborSum must pass the following verification layers sequentially (see [`justfile`](../../justfile) and [`AGENTS.md`](../../AGENTS.md)):

| Gate | Command | Scope & Pass Criteria |
| --- | --- | --- |
| **Formatting & Lint** | `just fmt-check` & `just clippy` | Rust 2024 formatting; zero compiler or Clippy warnings (`-D warnings`), including workspace `deny` lints on `unsafe_op_in_unsafe_fn`, `undocumented_unsafe_blocks`, `multiple_unsafe_ops_per_block`, `todo`, `unimplemented`, and `dbg_macro`. |
| **Full Unit & Integration Suite** | `just test` | `666/666` tests covering unit tests, 11/11 public-API independent brute-force & 106-bit double-double oracles, `Scalar == Avx2 == Avx512` differential tests, `1T == NT` determinism, $2^p$ Shapley coalition oracles (greedy & oblivious/vector-leaf), v1/v2/v3 codec fuzz/anti-OOM tests, and CLI harness tests across all 6 workspace crates. |
| **Zero-Allocation Hot-Loop Audits** | `cargo test --test zero_alloc* --test shap_axioms_and_zero_alloc -- --test-threads=1` | Custom `CountingAllocator` (`GlobalAlloc`) integration tests proving strictly **0 heap allocations** inside `DataPartition::split`, `TrainingScratchArena`, L0 SIMD `math`/`vector_hist`/`forest_hist`/`shap_simd`/`predict_avx512`, `GbdtWorkspace::build_next_tree_into_buffer` (including `Oblivious` and `VectorLeaf`), `ForestBuilderWorkspace`, `KernelWeightsWorkspace`, `ExactCustomForestBuilder`, `HistogramCustomForestBuilder`, `IsolationBuilderWorkspace`, and `ShapWorkspace` / interaction workspace batch evaluation. |
| **Miri Strict-Provenance & SIMD Audits** | `just miri`, `just miri-avx2`, `just miri-avx512` | `MIRIFLAGS="-Zmiri-strict-provenance"` across `arborsum-core` unsafe primitives (`AlignedVec`, `HistogramPool`, `PerThreadScratch`, `ThreadPool`) plus `+avx2` and `+avx512f,+avx512dq,+avx512vl,+avx512bw,+avx512vpopcntdq,+fma` across `partition::`, `kernels::`, and `tree::predict`. |
| **MSRV, Docs, & Supply-Chain Audit** | `just msrv`, `just doc`, `just deny` | Clean compilation on Rust `1.89`, `RUSTDOCFLAGS="-D warnings"` zero-warning rustdoc, and `cargo-deny` license/advisory/source verification. |
| **Topological Release Packaging** | `just publish-check` | Offline topological dry-run packaging across `arborsum-core` → `arborsum-gbdt` / `arborsum-forest` / `arborsum-shap` → `arborsum` (`publish = false` on `arborsum-bench`). |
| **Tier-A, Complex-Scenario & Rival Benchmarks** | `bench-complex`, `bench-v02`, `bench-rivals`, `bench-rivals-ext`, `bench-r-rivals` | Host-load-gated (`avg < 15%`, `max < 25%`, `free RAM >= 6 GiB`) `bench-complex` S1–S8 regression runs and quiet serialized `--release` `1T`/`NT` runs embedding full `RunEnvironment` provenance against LightGBM, XGBoost, CatBoost, scikit-learn, `shap`, ONNX Runtime, `lleaves`, Treelite, YDF, and optional R `ranger`/`grf`. |

---

## Related Documentation

- [Verification & Differential Oracle Architecture](../developer/architecture/verification-and-oracles.md)
- [Benchmark & Numerical Parity Plan](../developer/benchmark-plan.md)
- [Documentation Hub](../README.md)
- [User Guide](../user-guide/README.md)
