# Reproducibility Manifest & Verified Benchmarks

This manifest records the measured `--release` benchmark results for ArborSum **`v0.3.0`** alongside exact `RunEnvironment` provenance, CI/Miri verification gates, and reproduction commands. Every number below comes directly from quiet, serialized `--release` benchmark runs with zero extrapolation.

> **Cross-Platform Summary:** Sections 1–5 below record the complete **`x86_64` Linux AVX2** cross-ecosystem rival baseline (`a63b2e6` / `34618f2` on `Intel Core Ultra 9 285H`, `14` L3-coherent CPUs). For the **`x86_64` Windows AVX-512** `v0.3.0` `bench-complex` S1–S8 Roofline progression (`5d10812` → `258f2bf` → `c9be954`) and quiet-host `LinearSpan 0.1.5 → 0.1.6` A/B results on `AMD Ryzen 7 7800X3D` (`729/729` tests, MSRV `1.89`, 3-mode Miri `+avx512vpopcntdq`), see [**Benchmarks & Hardware Provenance (`docs/BENCHMARKS.md`)**](../BENCHMARKS.md).

---

## 1. Reference Environment, Hardware Architecture & Workspace Gates

- **Build & Codebase:**
  - `git a63b2e6` (clean, `master`) across all 6 quiet serialized `--release` benchmark suites (`bench-v02`, `bench-rivals`, `bench-r-rivals`, and `bench-rivals-ext` `inference`, `real`, `scale`; `predict-leaf-matrix-into` & `gbdt-multiclass-ova-k4` confirmed on follow-up cool spot check)
  - Compiler & Profile: `rustc 1.100.0 (0ef1bc386 2026-11-09)` / `LLVM 23.1.5` · `--release` (`opt-level = 3`, `lto = "thin"`, `codegen-units = 1`, `x86_64-linux`) · SIMD runtime=`[sse4.2, avx2, fma]`
- **Hardware & OS (Arrow Lake-H Hybrid Topology):**
  - **CPU:** `Intel(R) Core(TM) Ultra 9 285H` (Family `6`, Model `197`, Stepping `2`, `16C/16T`, `smt=off`, `1` socket / `1` NUMA node)
    - `6 P-cores` (CPUs `0–5`): max `5.40 GHz`, private `48 KiB` L1d / `64 KiB` L1i / `3 MiB` L2, connected to shared `24 MiB` L3
    - `8 E-cores` (CPUs `6–13`): max `4.50 GHz`, private `32 KiB` L1d / `64 KiB` L1i, `2 × 4 MiB` shared L2 (`6–9`, `10–13`), connected to shared `24 MiB` L3 (`14` L3-coherent CPUs total)
    - `2 LP-E cores` (CPUs `14–15`): max `2.50 GHz`, private `32 KiB` L1d / `64 KiB` L1i, `2 MiB` shared L2 (`14–15`, outside L3)
  - **ISA Extensions:** `SSE4.1/4.2`, `AVX`, `AVX2`, `FMA`, `AVX-VNNI`, `BMI1/2`, `POPCNT`, `AES-NI`, `VAES`, `SHA-NI`, `GFNI` (no `AVX-512`)
  - **Memory & OS:** `30.3 GiB` RAM · `Ubuntu 26.04.1 LTS` · `Linux 7.0.0-56-generic` (`PREEMPT_DYNAMIC`) · `glibc 2.43` · `scaling_governor = powersave`, `energy_performance_preference = performance`
- **Benchmark Config:** `scale=standard`, `threads=1T / 14T`, `repeats=3` (median reported), `spin_iters=32768`, `seed=42`
- **Rival Versions (`uv` lockfile + R):** `catboost==1.2.10`, `lightgbm==4.7.0`, `xgboost==3.4.1`, `sklearn==1.10.0`, `shap==0.54.1`, `onnxruntime==1.32.0`, `onnxmltools==1.17.0`, `skl2onnx==1.21.0`, `lleaves==1.3.0`, `llvmlite==0.44.0`, `treelite==4.8.1`, `tl2cgen==1.0.0`, `ydf==0.17.0`, `python==3.12.12`, `numpy==2.5.5`, `scipy==1.18.1`; R: `R==4.5.2`, `ranger==0.18.0`, `grf==2.6.1`, `jsonlite==2.0.0`, `Matrix==1.7.4`
- **Workspace Verification Gates (`a63b2e6`):**
  - `cargo fmt --all -- --check`: **PASS**
  - `cargo clippy --workspace --all-targets -- -D warnings`: **PASS (`0` warnings)**
  - `cargo test --workspace`: **PASS (`648/648` passed, `0` failed, `0` ignored across all workspace suites)**
  - Miri (`MIRIFLAGS="-Zmiri-strict-provenance" RUSTFLAGS="-C target-feature=+avx2"` on `arborsum-core` `partition:: kernels:: tree::predict::` + `compact_deep_tree_and_level6_permute_zero_ulp_oracle`): **PASS (`68/68` passed, `0` failed)**
  - `cargo package --workspace --list --offline`: **PASS**

### Flagship `v0.3` Headline Results (`a63b2e6`)

| Highlight | Measured Result (`a63b2e6`) | Rival Comparison |
| :--- | :--- | :--- |
| **Covertype `mc-7` Oblivious Vector-Leaf (`465k×54, K=7, 25r`)** | **`699.3 ms`** (`det`, `0`-ULP) / **`902.4 ms`** (`nondet`) train `14T`; **`66.7–79.9 Mrows/s`** (`1.454–1.743 ms`) pred `14T` | **`1.48×`** vs CatBoost `1,038.3 ms` & **`8.4×–10.1×`** pred (`7.90 Mrows/s`) |
| **Covertype `mc-7` LeafWise (`465k×54, K=7, 25r`)** | **`1,834.8 ms`** (`nondet`) / **`1,845.1 ms`** (`det`, `0`-ULP) train `14T`; `16.2 Mrows/s` pred | Beats LightGBM `1,858.1 ms` & XGBoost `2,280.2 ms`; `6.4×` faster pred than LGB |
| **Micro-Batch `B = 64` & `100k` Offline Inference (`FlatTree`)** | `B = 64`: **`21.35 µs`** (`lgb`) / **`21.53 µs`** (`xgb`); `100k`: **`25.17 ms`** `1T` / **`3.24 ms`** (`30.90 Mrows/s`) `14T` | `B = 64` beats `lleaves` (`27.69 µs`) & YDF (`39.58 µs`); `100k` is **`10.7×`** LGB & **`5.1×`** `lleaves` |
| **Online Single-Row (`B = 1`) & `100k` (`Oblivious d=6`)** | `B = 1`: **`0.410 µs`** p50 / **`0.453 µs`** p99; `100k`: **`9.59 ms`** `1T` · **`2.51 ms`** (`39.77 Mrows/s`) `14T` | `B = 1` **`236×`** vs CatBoost (`96.60 µs`); `100k` **`1.58×`** vs CatBoost (`3.96 ms`) |
| **`SparseKernelWeights` (`1k×8k, 200t`) & `Exact ExtraTrees`** | `SparseKernelWeights`: **`15.48 ms`** `1T` / **`3.23 ms`** `14T` (**`309.7 kQ/s`**); `et-reg` `50k` RMSE **`1.22574`** | **`20.21×` vs R `grf`** (`65.26 ms`); `Exact ET` beats R `ranger` RMSE (`-1.54%`) & **`21.5×`** train |
| **California Housing `4/4` (`cal-l2/huber/q90/rf`)** | GBDT Pred `14T`: **`0.285–0.302 ms`**; `cal-rf` (`d=12, 100t`) Train **`26.8 ms`**, Pred **`1.176 ms`** | **`#1` on BOTH train & pred across all 4 tasks** (`cal-rf` `19.9×` pred vs `sklearn`) |
| **TreeSHAP (`linear`, `path-dep`, `interventional`, `interactions`)** | `linear` **`3.77/0.44`**, `path-dep` **`4.73/0.54`**, `interventional` **`10.09/1.22`**, `interactions` **`13.84/2.18 ms`** | Beats `shap-cpp` in ALL 4 modes (**`1.80×` / `1.43×` / `20.4×–168.8×` / `18.4×–116.5×`**) |
| **Large-Scale GBDT (`250k×64` & `1M×32`, `l2` & `binary`)** | **`#1` on all 4:** `1m_l2` **`699.3 ms`**, `1m_binary` **`804.1 ms`**, `250k` **`312.4–313.6 ms`** (`1T` RSS **`134.1 MiB`**) | `1.8×–4.7×` faster than CB / LGB / XGB, `~2×` lower RSS (`134–319 MiB`), `0.00e0` det delta |

---

## 2. Tier-A Regression Benchmarks (`bench-v02`, `34618f2`, `1T` & `14T`)

### 2.1 Suite 1: Data & Binning (`push_pass1`)
Packed vs. strided `ColMajorView` `1T` ratio: `f32 = 0.992x`, `f64 = 0.968x` (both well inside `<= 1.05x` Issue #9 guard).

| View | Shape | Stride | 1T (ms) | 14T (ms) | 1T Mcells/s | 14T Mcells/s | Scaling | Exact |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `row-major-f32` | 65000 × 64 | — | 8.148 | 1.215 | 510.5 | 3,423.8 | 6.71x | PASS |
| `col-major-f32-packed` / `strided` | 65000 × 64 | 65000 / 65017 | 8.307 / 8.376 | 1.314 / 1.328 | 500.8 / 496.6 | 3,166.3 / 3,131.5 | 6.32x / 6.31x | PASS |
| `row-major-f64` | 65000 × 64 | — | 12.456 | 3.381 | 334.0 | 1,230.4 | 3.68x | PASS |
| `col-major-f64-packed` / `strided` | 65000 × 64 | 65000 / 65017 | 15.594 / 16.108 | 3.706 / 3.752 | 266.8 / 258.3 | 1,122.6 / 1,108.7 | 4.21x / 4.29x | PASS |
| `csr-f32-15pct-nnz` | 65000 × 64 | — | 5.068 | 1.127 | 820.8 | 3,689.9 | 4.50x | PASS |

### 2.2 Suite 2: Core Kernels (`scan_unconstrained_numerical_split`, `*_f64`/Deterministic Histograms, Leaf Routing & Predict)

| Kernel / Surface | Config | 1T | 14T | Throughput / Speedup | Parity |
| :--- | :--- | ---: | ---: | :--- | :---: |
| `scan_unconstrained_numerical_split` | `k_fin=64`, `64` feats (`avx2`) | `96.0 ns/feat` (scalar `351.2`) | `21.3 ns/feat` | `3.66x` SIMD · `4.50x` scale | `0`-ULP PASS |
| `scan_unconstrained_numerical_split` | `k_fin=255`, `64` feats (`avx2`) | `364.0 ns/feat` (scalar `1,408.4`) | `51.3 ns/feat` | `3.87x` SIMD · `7.10x` scale | `0`-ULP PASS |
| `dense-u8-contiguous` (`f32` / `f64`) | `65536 × 32` | `0.879 / 0.935 ms` | `0.094 / 0.120 ms` | `22,315 / 17,541 Mrows/s` (`9.35x / 7.82x`) | PASS |
| `dense-u8-indexed` (`f32` / `f64`) | `32768 × 32` | `0.482 / 0.556 ms` | `0.057 / 0.071 ms` | `18,545 / 14,800 Mrows/s` (`8.52x / 7.84x`) | PASS |
| `dense-u4-contiguous` (`f32` / `f64`) | `65536 × 32` | `0.867 / 0.894 ms` | `0.094 / 0.133 ms` | `22,308 / 15,730 Mrows/s` (`9.22x / 6.71x`) | PASS |
| `sparse-u8-contiguous` (`f32` / `f64`) | `65536 × 32` | `0.258 / 0.263 ms` | `0.033 / 0.048 ms` | `64,222 / 44,107 Mrows/s` (`7.89x / 5.53x`) | PASS |
| `det-block-contiguous` (`f32` / `f64`) | `65536 × 32` | `1.810 / 1.842 ms` | `0.212 / 0.230 ms` | `9,871 / 9,134 Mrows/s` (`8.52x / 8.02x`) | PASS |
| `det-multi-block-indexed` (`f32` / `f64`) | `32768 × 32` | `1.114 / 1.188 ms` | `0.119 / 0.134 ms` | `8,786 / 7,817 Mrows/s` (`9.33x / 8.86x`) | PASS |
| `predict-leaf-block-seq-rm` / `-cm` | `32768` rows | `1.082 / 1.068 ms` | — | `30.28 / 30.67 Mrows/s` (`33.0 / 32.6 ns/row`) | Exact PASS |
| `TreeEnsemble` micro-batch (`64` trees) | `B = 1 / 8 / 32 / 64` | `0.66 / 3.07 / 10.54 / 17.28 µs` (`seq`) | `0.68 / 3.06 / 10.57 / 17.33 µs` | `NT/seq = 1.00x–1.03x` | `0`-ULP PASS |
| `TreeEnsemble::predict_block_into` | `32768 × 32`, `64` trees (`rm f32` / `cm f64`) | `7.157 / 9.278 ms` | `1.142 / 1.082 ms` | `28.70 / 30.28 Mrows/s` (`6.27x / 8.57x`) | `0`-ULP PASS |

### 2.3 Suite 3: GBDT (`v0.2` Regression + `v0.3` Oblivious, Vector-Leaf, New Objectives & Inference)

| Case | Shape | Trees | 1T (ms) | 14T (ms) | Scaling | 0-ULP | Detail |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| `gbdt-l2-f32` / `gbdt-l2-f64` | 16384 × 32 | 24 | 231.80 / 235.88 | 42.64 / 59.39 | 5.44x / 3.97x | PASS | `GradHessPrecision::F32` / `F64` |
| `gbdt-rf-l2` / `gbdt-dart-l2` | 16384 × 32 | 24 | 218.09 / 290.60 | 48.29 / 50.08 | 4.52x / 5.80x | PASS | `BoostingType::Rf` / `Dart` |
| `gbdt-mape` / `gbdt-xendcg` | 16384 × 32 | 24 | 188.54 / 234.24 | 42.48 / 45.14 | 4.44x / 5.19x | PASS | `Mape` / `XeNdcg(@10)` |
| `gbdt-multiclass-ova-k4` | 16384 × 32 | 48 | 377.27 | 61.19 | 6.17x | PASS | `MulticlassOva(K=4)` (post-Pareto `ParallelClassBatcher` cost model) |
| `oblivious-d6-l2` / `oblivious-d8-l2` | 12000 × 20 | 30 | 214.69 / 642.76 | 54.50 / 118.12 | 3.94x / 5.44x | PASS | `Oblivious(6)` / `Oblivious(8)`, L2 |
| `oblivious-d6-vl-mc7` | 12000 × 20 | 16 | 531.47 | 105.74 | 5.03x | PASS | `Oblivious(6)`, `VectorLeaf`, `K=7` |
| `flattree-vl-mc7` | 12000 × 20 | 16 | 330.58 | 72.93 | 4.53x | PASS | `LeafWise(31, d=6)`, `VectorLeaf`, `K=7` |
| `gamma` / `normal-nll` | 12000 × 20 | 30 | 138.68 / 199.89 | 39.55 / 56.25 | 3.51x / 3.55x | PASS | `Gamma` / `NormalNLL` (`VectorLeaf`) |
| `multi-rmse-k3` / `multi-quantile-k3` | 12000 × 20 | 16 | 163.41 / 165.74 | 44.47 / 46.60 | 3.67x / 3.56x | PASS | `K=3`, `VectorLeaf` |
| `fit-continue-and-subset` | 9600 × 20 | 30 | 74.83 | 22.96 | 3.26x | PASS | `with_train_rows` + `fit_continue(+15) == one-shot` |

#### Suite 3d: `v0.3` Oblivious, Vector-Leaf, Leaf-Matrix & Range Inference (`40,000 × 20`)

| Case | View | Trees | `K` | 1T (ms) | 14T (ms) | 1T Mrows/s | 14T Mrows/s | vs Flat 1T | vs Flat 14T | 0-ULP |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `flat-d6-l2` | `rm` / `cm-packed` (`f32`) | 30 | 1 | 4.124 / 4.302 | 0.666 / 0.555 | 9.70 / 9.30 | 60.03 / 72.08 | — | — | PASS |
| `oblivious-d6-l2` | `rm` / `cm-packed` (`f32`) | 30 | 1 | **1.500 / 0.873** | **0.383 / 0.152** | 26.67 / **45.83** | 104.43 / **263.42** | **2.75x / 4.93x** | **1.74x / 3.65x** | PASS |
| `oblivious-d8-l2` | `rm` / `cm-packed` (`f32`) | 30 | 1 | **1.883 / 0.976** | **0.466 / 0.173** | 21.24 / **40.98** | 85.76 / **231.29** | **3.98x / 8.14x** | **2.07x / 5.25x** | PASS |
| `flat-sep-mc7` | `rm` / `cm-packed` (`f32`) | 112 | 7 | 15.322 / 15.935 | 1.968 / 1.725 | 2.61 / 2.51 | 20.33 / 23.19 | — | — | PASS |
| `oblivious-vl-mc7` | `rm` / `cm-packed` (`f32`) | 16 | 7 | **2.092 / 1.816** | **0.297 / 0.233** | 19.12 / **22.03** | 134.78 / **171.90** | **7.32x / 8.78x** | **6.63x / 7.41x** | PASS |
| `flattree-vl-mc7` | `rm` / `cm-packed` (`f32`) | 16 | 7 | **3.708 / 3.824** | **0.452 / 0.484** | 10.79 / 10.46 | 88.45 / 82.56 | **4.13x / 4.17x** | **4.35x / 3.56x** | PASS |
| `predict-leaf-matrix-into` | `rm` (`f32`) | 30 | 1 | **1.537** | **0.336** | 26.03 | **119.22** | — | — | PASS |
| `predict-block-with-range-into` | `rm` (`f32`) | 15 | 1 | 0.927 | 0.215 | 43.15 | 185.68 | — | — | PASS |

### 2.4 Suites 4 & 5: Forest Substrates & TreeSHAP (`bench-v02`, `34618f2`)

| Case | Shape / Params | 1T (ms) | 14T (ms) | Scaling | Detail / Accuracy |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `rf-reg-exact-honest-f64` / `hist-honest-f32` | `4096 × 16`, `32t` | 51.22 / 29.20 | 6.82 / 5.83 | 7.51x / 5.01x | Honest(0.5), `leaf_membership`, `0`-ULP PASS |
| `exact-custom-honest` | `4096 × 16`, `32t` | 45.74 | 5.32 | 8.60x | `ExactCustomForestBuilder`, `0`-ULP PASS |
| `et-reg-exact` / `et-clf-exact` (`v0.3`) | `4096 × 16`, `32t` / `128t` | 18.25 / 21.05 | 3.21 / 3.32 | 5.68x / 6.34x | `SplitStrategy::Exact`, `O(m)` min/max, `0`-ULP PASS |
| `histogram-custom-mse` (`v0.3`) | `4096 × 16`, `32t` | 28.12 | 4.48 | 6.28x | `HistogramCustomForestBuilder` + `IdentityRelabeler` |
| `rf-clustered-honest-paired` (`v0.3`) | `4096 × 16`, `32t` | 19.52 | 3.87 | 5.04x | `SamplingStrategy::Clustered`, `paired_group_size=2` |
| `SparseKernelWeights` extraction | `4096 × 512`, `253,302` NNZ | **1.87** (`seq`) | **0.37** | **6.59x** | **`1,386.7 kq/s`**, max RowSum err `0.00e0`, `0`-ULP PASS |
| `weighted_quantiles_into` (`v0.3`) | `512` queries, `3` alphas, `253,302` NNZ | 3.708 (`seq`) | 0.644 | 5.76x | **`795.3 kq/s`**, `0`-ULP PASS |
| `d12` Deep Forest Predict (`E1` guard) | `5000 × 32`, `100t`, `d=12`, `rm`/`cm` | **5.131 / 5.919** | **1.754 / 1.908** | 3.03x / 3.20x | `2.85 / 2.62 Mrows/s`, `0`-ULP PASS |
| `explain_interactions_block_into` | `P=8/16/32`, `24t`, `d=6`, `64r` | **1.55 / 1.62 / 1.60** | **0.61 / 0.25 / 0.25** | 2.53x–6.62x | Sym `0.00e0`, Eff `<= 4.44e-15`, `0`-ULP PASS |
| Deep `d=72` / `d=96` Dynamic LinearSHAP | `P=32`, `8t`, `64r` | 2.05 / 2.80 | **0.26 / 0.42** | 7.85x / 6.63x | Eff `1.39e-16` / `2.22e-16`, `0`-ULP PASS |
| `oblivious-d6-scalar` SHAP (`v0.3`) | `P=16, 32t, d=6, K=1, 256r` | 4.08 (`15.9 µs/r`) | 0.43 (`1.7 µs/r`) | 9.39x | Eff `3.55e-15`, Lin vs PD `1.20e-14`, `0`-ULP PASS |
| `oblivious-d6-vl-mc7` SHAP (`v0.3`) | `P=16, 32t, d=6, K=7, 256r` | 10.24 (`40.0 µs/r`) | **1.26** (`4.9 µs/r`) | **8.15x** | Eff `1.78e-15`, Lin vs PD `4.88e-15`, `0`-ULP PASS |
| `flattree-vl-mc7` SHAP (`v0.3`) | `P=16, 32t, d=6, K=7, 256r` | 7.43 (`29.0 µs/r`) | 1.16 (`4.5 µs/r`) | 6.40x | Eff `2.66e-15`, Lin vs PD `4.22e-15`, `0`-ULP PASS |

---

## 3. Four-Regime Inference Serving Benchmarks (`bench-rivals-ext` Suite 1, `34618f2`)

### 3.1 Regime 1: Online Single-Row (`B = 1`, `10,000` Warm Queries)

| Source | Engine | p50 (µs) | p95 (µs) | p99 (µs) | Mean (µs) | Note |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `lightgbm` | **`arborsum-oblivious-d6`** | **0.407** | **0.420** | **0.442** | **0.405** | matched depth-6 oblivious (own trees) |
| `lightgbm` | **`arborsum-row-f64`** | **1.439** | 1.690 | 1.818 | 1.455 | `predict_row_f64` |
| `lightgbm` | `arborsum-row-f32` | 1.451 | 1.710 | 1.844 | 1.474 | `predict_row_f32` |
| `lightgbm` | `arborsum-seq-b1` | 1.626 | 1.946 | 2.080 | 1.647 | `predict_block_seq_into(B=1)` |
| `lightgbm` | `lleaves` | 4.327 | 4.795 | 6.037 | 4.560 | LLVM JIT `f64` |
| `lightgbm` | `onnxruntime` | 4.966 | 5.354 | 6.479 | 5.001 | `f32` ONNX `TreeEnsemble` |
| `lightgbm` | `treelite-tl2cgen` | 6.112 | 6.719 | 8.898 | 6.341 | GCC C codegen (pre-DMatrix) |
| `lightgbm` | `lightgbm` | 13.165 | 13.859 | 17.000 | 13.318 | reference `.txt` |
| `lightgbm` | `ydf-quickscorer` | 13.800 | 14.841 | 16.407 | 13.962 | Highway QuickScorer (pre-VDS) |
| `lightgbm` | `treelite-gtil` | 15.493 | 16.227 | 20.494 | 15.828 | Treelite GTIL C++ |
| `lightgbm` | `catboost` | 95.854 | 104.224 | 108.527 | 96.174 | matched depth-6 oblivious (own trees) |
| `xgboost` | **`arborsum-row-f64`** / `f32` | **1.517** / 1.557 | 1.768 / 1.808 | 1.902 / 1.961 | 1.535 / 1.575 | beats ORT (`4.75`), `tl2cgen` (`6.20`), YDF (`13.75`), XGB (`33.44`) |

### 3.2 Regime 2: Micro-Batch (`B ∈ {8, 32, 64}`, `1T`)

| Source | Engine | `B = 8` (µs / M/s) | `B = 32` (µs / M/s) | `B = 64` (µs / M/s) |
| :--- | :--- | ---: | ---: | ---: |
| `lightgbm` | **`arborsum-oblivious-d6`** | **2.23** (`3.579`) | **4.35** (`7.355`) | **6.83** (`9.364`) |
| `lightgbm` | **`arborsum-seq`** | 4.69 (`1.705`) | 20.00 (`1.600`) | **21.63** (`2.958`) |
| `lightgbm` | `lleaves` | **4.68** (`1.709`) | **14.48** (`2.209`) | 27.43 (`2.334`) |
| `lightgbm` | `treelite-tl2cgen` | 8.35 (`0.959`) | 26.91 (`1.189`) | 61.49 (`1.041`) |
| `lightgbm` | `ydf-quickscorer` | 16.86 (`0.475`) | 27.76 (`1.153`) | 42.13 (`1.519`) |
| `lightgbm` | `onnxruntime` | 11.75 (`0.681`) | 70.85 (`0.452`) | 133.33 (`0.480`) |
| `lightgbm` | `lightgbm` | 24.00 (`0.333`) | 98.20 (`0.326`) | 208.30 (`0.307`) |
| `lightgbm` | `catboost` | 179.91 (`0.044`) | 124.35 (`0.257`) | 128.29 (`0.499`) |
| `xgboost` | **`arborsum-seq`** | **4.63** (`1.728`) | **14.81** (`2.160`) | **21.88** (`2.926`) |
| `xgboost` | `ydf-quickscorer` / `tl2cgen` / `xgb-inplace` | 16.99 / 7.63 / 60.61 | 27.10 / 34.16 / 63.24 | 41.31 / 69.40 / 77.33 |

### 3.3 Regimes 3 & 4: `100k` Offline Batch (`1T` & `14T`)
In addition to the imported LightGBM/XGBoost parity table in [Cross-Ecosystem Parity §1.2](cross-ecosystem-parity.md#12-100000-row-multi-engine-serving-parity-bench-rivals-ext-suite-1-34618f2), matched depth-6 oblivious inference reaches:
- **`arborsum-oblivious-d6`:** **`9.29 ms`** (`10.762 Mrows/s`) `1T` · **`2.14 ms`** (`46.831 Mrows/s`) `14T` (`0`-ULP `1T == 14T`)
- **`catboost` (matched depth-6 oblivious):** `11.72 ms` (`8.534 Mrows/s`) `1T` · `4.46 ms` (`22.423 Mrows/s`) `14T`

---

## 4. Large-Scale Synthetic GBDT Scaling & Isolated Peak RSS (`bench-rivals-ext` Suite 3, `34618f2`)

| Workload | Engine | Metric | Value | Train 1T (ms) | Train 14T (ms) | Pred 1T (ms) | Pred 14T (ms) | RSS 1T (MiB) | RSS 14T (MiB) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `250k_x_64_l2` | **`arborsum-det`** | `rmse` | `0.37718` | **2,070.4** | **320.5** | 4.52 | **0.68** | **134.2** | **243.5** |
| `250k_x_64_l2` | `arborsum-nondet` | `rmse` | `0.37718` | 2,247.9 | 333.3 | **4.50** | 0.85 | 134.6 | 243.7 |
| `250k_x_64_l2` | `catboost` / `xgboost` / `lightgbm` | `rmse` | `0.34373` / `0.37552` / `0.37613` | 3,252 / 3,156 / 3,536 | 572.7 / 647.6 / 1,010.4 | 10.57 / 7.78 / 39.95 | 2.42 / 0.96 / 9.06 | 317 / 386 / 405 | 331 / 389 / 450 |
| `250k_x_64_binary` | `arborsum-det` | `logloss` | `0.15450` | **2,247.5** | 358.8 | **4.50** | **0.74** | **134.5** | **242.8** |
| `250k_x_64_binary` | **`arborsum-nondet`** | `logloss` | `0.15450` | 2,415.1 | **316.9** | 4.55 | 1.36 | 134.6 | 243.6 |
| `250k_x_64_binary` | `catboost` / `xgboost` / `lightgbm` | `logloss` | `0.14381` / `0.15535` / `0.15456` | 3,504 / 3,211 / 3,670 | 656.4 / 1,430.9 / 1,203.6 | 11.37 / 7.92 / 35.61 | 3.07 / 0.94 / 8.47 | 320 / 383 / 405 | 332 / 386 / 450 |
| `1m_x_32_l2` | **`arborsum-det`** | `rmse` | `0.37024` | **5,437.0** | **690.5** | 7.95 | 1.48 | 249.5 | **317.9** |
| `1m_x_32_l2` | `arborsum-nondet` | `rmse` | `0.37024` | 5,460.3 | 699.0 | **7.84** | **1.15** | **249.4** | 318.0 |
| `1m_x_32_l2` | `catboost` / `xgboost` / `lightgbm` | `rmse` | `0.34097` / `0.37118` / `0.36893` | 6,820 / 6,183 / 6,500 | 1,432.9 / 5,281.2 / 1,759.3 | 10.92 / 14.34 / 78.32 | 2.48 / 4.41 / 17.65 | 600 / 637 / 402 | 629 / 641 / 448 |
| `1m_x_32_binary` | `arborsum-det` | `logloss` | `0.15527` | **6,151.4** | 901.8 | **7.90** | 2.66 | 249.5 | 318.6 |
| `1m_x_32_binary` | **`arborsum-nondet`** | `logloss` | `0.15527` | 6,164.2 | **867.3** | 8.13 | **1.13** | **249.4** | **317.2** |
| `1m_x_32_binary` | `xgboost` / `catboost` / `lightgbm` | `logloss` | `0.15534` / `0.14324` / `0.15555` | 6,386 / 7,835 / 7,014 | 1,283.6 / 1,480.8 / 2,122.8 | 14.37 / 10.84 / 69.58 | 1.53 / 3.74 / 16.84 | 636 / 581 / 402 | 638 / 610 / 448 |

**Determinism Overhead (`T_det / T_nondet`):** `250k_x_64_l2` (`0.921x` 1T / `0.962x` 14T), `250k_x_64_binary` (`0.931x` / `1.132x`), `1m_x_32_l2` (`0.996x` / `0.988x`), `1m_x_32_binary` (`0.998x` / `1.040x`, `nondet < det`), with **`0.00e0`** metric delta across all 4 workloads.

---

## 5. R Forest Rivals (`bench-r-rivals`, `a63b2e6`, `R 4.5.2`, `ranger 0.18.0`, `grf 2.6.1`)

Quiet serialized `--release` run (`scale=standard`, `threads=1T / 14T`, `repeats=3`, `seed=42`):

| Suite / Workload | Engine | Accuracy / Metric | Train 1T (ms) | Train 14T (ms) | 1T / 14T vs Rival | Pred / Extract 14T (ms) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `standard-8k` `et-reg` (`64t`) | **`arborsum-exact`** / `ranger` | RMSE **`1.12772`** (`-0.83%`) vs `1.13713` | `83.81` / `380.68` | **`12.01`** / `207.38` | **`4.54× / 17.27×`** | **`0.364`** / `5.841` (`16.0×`) |
| `large-50k` `et-reg` (`64t`) | **`arborsum-exact`** / `ranger` | RMSE **`1.22574`** (`-1.54%`) vs `1.24486` | `525.60` / `2885.79` | **`76.34`** / `1640.83` | **`5.49× / 21.49×`** | **`0.984`** / `18.706` (`19.0×`) |
| `large-50k` `rf-reg` (`64t`) | `arborsum-hist` / **`exact`** / `ranger` | RMSE `0.8648` / **`0.8478`** (`-6.35%`) vs `0.9053` | `435.7` / `1066` / `4345` | **`53.81`** / `123.88` / `575.20` | **`9.97× / 10.69×`** (`hist`) | `0.937` / **`0.815`** / `18.707` |
| `large-50k` `rf-clf` (`64t`) | **`arborsum-hist`** / `exact` / `ranger` | Acc **`0.7686`** / `0.7678` vs `0.7590` | `747.7` / `1214` / `4610` | **`86.64`** / `144.47` / `672.01` | **`6.17× / 7.76×`** (`hist`) | **`1.125`** / `1.367` / `25.764` |
| `large-50k` `et-clf` (`64t`) | `arborsum-hist` / `exact` / `ranger` | Acc `0.6738` / `0.6692` vs `0.6750` | `423.4` / `488.3` / `2815` | **`58.17`** / `76.58` / `1821.08` | **`6.65× / 31.31×`** (`hist`) | `1.313` / **`1.024`** / `26.195` |
| `honest-rf` (`8k×16, 200t`) | `arborsum-hist` / **`exact`** / `grf` | OOB $R^2$ **`0.91542`** / `0.91375` vs `0.91543` | `298.6` / **`287.3`** / `967.8` | `39.08` / **`33.90`** / `187.61` | **`3.37× / 5.53×`** (`exact`) | **`1.313`** / `1.341` / `46.434` (`35.4×`) |
| `SparseKernelWeights` (`1k×8k`) | **`arborsum-exact`** / `hist` / `grf` | RowSum `0.00e0`, `W*y 7.99e-15` | **`15.48`** / `15.67` / `76.57` | **`3.23`** / `3.36` / `65.26` | **`4.95× / 20.21×`** (`exact`) | **`309.72 kQ/s`** vs `15.32 kQ/s` |

---

## 6. Reproduction Commands

Run all commands from the repository root (see [`crates/arborsum-bench/tools/README.md`](../../crates/arborsum-bench/tools/README.md) for the tracked `uv` Python rival environment and optional R/C++ setup):

```sh
# 1. Full CI, Miri strict-provenance (+avx2), MSRV, and offline packaging gates
just ci
just miri
just miri-avx2
just msrv
just publish-check

# 2. Tier-A v0.2/v0.3 core, GBDT, Forest, and TreeSHAP regression suite
cargo run --release -p arborsum-bench -- bench-v02 --suite all --scale standard --threads 14 --repeats 3

# 3. Cross-ecosystem GBDT (16 tasks), Forest (CART/RF/ET/IForest), and TreeSHAP rival suite
cargo run --release -p arborsum-bench -- bench-rivals --suite all --scale standard --threads 14 --repeats 3

# 4. Extended 4-regime inference, real public datasets (California Housing & Covertype), and 250k/1M scaling
cargo run --release -p arborsum-bench -- bench-rivals-ext --suite all --scale standard --threads 14 --repeats 3

# 5. Optional R ranger & grf forest rival harness (requires R packages `jsonlite`, `ranger`, `grf`)
cargo run --release -p arborsum-bench -- bench-r-rivals --suite all --scale standard --threads 14 --repeats 3

# 6. Legacy milestone micro-kernel & PMU suites (M5/M6/M7)
just bench-m5 --suite all --scale standard --threads 6 --pin-cpus 0-5 --perf-stat
just bench-m6 --suite all --scale standard --threads 6 --pin-cpus 0-5 --perf-stat
just bench-m7 --suite all --scale standard --threads 6 --pin-cpus 0-5 --perf-stat
```
