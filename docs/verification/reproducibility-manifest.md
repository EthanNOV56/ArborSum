# Reproducibility Manifest & Verified Benchmarks

This manifest records the measured `--release` benchmark results for ArborSum's upcoming **`v0.3.0`** release alongside the exact `RunEnvironment` provenance, CI/Miri verification gates, and reproduction commands. Every number below comes directly from quiet, serialized `--release` benchmark runs with zero extrapolation.

---

## 1. Reference Environment, Provenance & Workspace Gates

- **Build & Codebase:**
  - `git a5b4c10` (clean, `master`) for `bench-v02`, `bench-rivals`, and `bench-rivals-ext --suite real`
  - `git b8acc3d` (clean, `master`) for unchanged `bench-rivals-ext` `inference` (Suite 1) and `large-scale` (Suite 3) tables
  - Compiler & Profile: `rustc 1.100.0 (0ef1bc386 2026-11-09)` · `--release` (`opt-level = 3`, `lto = "thin"`, `codegen-units = 1`, `x86_64-linux`) · SIMD runtime=`[sse4.2, avx2, fma]`
- **Hardware & OS:** `Intel(R) Core(TM) Ultra 9 285H` · `16` online / `14` L3-coherent CPUs (allowed `0-15`) · `30.3 GiB` RAM · `Linux 7.0.0-56-generic` · `governor=powersave` · `smt=off`
- **Benchmark Config:** `scale=standard`, `threads=1T / 14T`, `repeats=3` (median reported), `spin_iters=32768`, `seed=42`
- **Rival Versions (`uv` lockfile):** `catboost==1.2.10`, `lightgbm==4.7.0`, `xgboost==3.4.1`, `sklearn==1.10.0`, `shap==0.54.1`, `onnxruntime==1.32.0`, `onnxmltools==1.17.0`, `skl2onnx==1.21.0`, `lleaves==1.3.0`, `llvmlite==0.44.0`, `treelite==4.8.1`, `tl2cgen==1.0.0`, `ydf==0.17.0`, `python==3.12.12`, `numpy==2.5.5`, `scipy==1.18.1`
- **Workspace Verification Gates (`a5b4c10`):**
  - `cargo fmt --all -- --check`: **PASS**
  - `cargo clippy --workspace --all-targets -- -D warnings`: **PASS (`0` warnings)**
  - `cargo test --workspace`: **PASS (`640/640` passed, `0` failed, `0` ignored across `49` suites)**
  - Miri (`MIRIFLAGS="-Zmiri-strict-provenance" RUSTFLAGS="-C target-feature=+avx2"` on `arborsum-core --lib -- partition:: kernels:: tree::predict::`): **PASS (`67/67` passed, `0` failed)**
  - `cargo package --workspace --list --offline`: **PASS**

### Flagship `v0.3` Headline Results

| Highlight | Measured Result (`a5b4c10` / `b8acc3d`) | Rival Comparison |
| :--- | :--- | :--- |
| **Covertype `mc-7` Oblivious Vector-Leaf (`465k×54, K=7, 25r`)** | **`815.9 ms`** (`nondet`) / **`839.4 ms`** (`det`, `0`-ULP) train `14T`; **`81.17 Mrows/s`** (`1.432 ms`) pred `14T` | Beats CatBoost `1,106.0 ms` (`1.36×` / `1.32×` train) & **`11.45×`** pred (`7.09 Mrows/s`) |
| **Online Single-Row (`B = 1`) Latency (`Oblivious d=6`)** | **`0.406 µs`** p50 / **`0.458 µs`** p99 (`arborsum-oblivious-d6`) | **`237×`** vs CatBoost (`96.22 µs`), **`10.8×`** vs `lleaves` (`4.40 µs`), **`3.53×`** vs `FlatTree` (`1.43 µs`) |
| **`100k` Offline Batch Inference (`Oblivious d=6`)** | **`9.69 ms`** (`10.32 M/s`) `1T` · **`2.25 ms`** (`44.36 M/s`) `14T` | **#1 overall** — beats CatBoost `11.58 / 3.71 ms` (`1.20×` / `1.65×`) |
| **`v0.3` Objectives (`Gamma`, `MultiRMSE`, `MultiQuantile`, `NormalNLL`)** | `gamma 44.6 ms`, `multi-rmse 47.3 ms`, `multi-quantile 50.1 ms`, `normal-nll 73.6 ms` (`14T`) | **#1 `14T` train on all 4** vs LGB / XGB / CB (`4.9×–5.2×` `14T` pred vs CB on `MultiQuantile`/`NormalNLL`) |
| **Oblivious Vector-Leaf TreeSHAP (`oblivious-vl-mc4`, `K=4, d=6, T=50`)** | **`12.43 ms`** (`1T`) · **`1.744 ms`** (`14T`), `0` calib, `lin_vs_pd = 7.55e-15` | **`12.5×`** (`1T`) / **`20.7×`** (`14T`) vs CatBoost (`155.7 / 36.1 ms`); **`3.01×`** vs `shap` C++ (`37.4 ms`) |
| **`Exact ExtraTrees` (`et-reg`)** | **`1.01574` RMSE**, **`10.74 ms`** train `14T`, **`0.573 ms`** pred `14T` | Beats both `arborsum-hist` (`1.02015`) & `sklearn` (`1.04817`), `3.85×` train / `24.6×` pred vs `sklearn` |
| **Large-Scale GBDT (`250k×64` & `1M×32`, `l2` & `binary`)** | **`#1` on all 4 workloads** (`1m_x_32_l2`: `900.4 ms`, `1m_x_32_binary`: `877.9 ms` `det=true`) | `1.54×–2.21×` faster than CB / XGB / LGB, ~`2×` lower RSS (`182–305 MiB`), `0` determinism tax |

---

## 2. Tier-A Regression Benchmarks (`bench-v02`, `a5b4c10`, `1T` & `14T`)

### 2.1 Suite 1: Data & Binning (`push_pass1`)
Packed vs. strided `ColMajorView` `1T` ratio: `f32 = 0.990x`, `f64 = 1.004x` (both well inside `<= 1.05x` Issue #9 guard).

| View | Shape | Stride | 1T (ms) | 14T (ms) | 1T Mcells/s | 14T Mcells/s | Scaling | Exact |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `row-major-f32` | 65000 × 64 | — | 22.430 | 10.041 | 185.5 | 414.3 | 2.23x | PASS |
| `col-major-f32-packed` / `strided` | 65000 × 64 | 65000 / 65017 | 18.086 / 18.272 | 9.117 / 9.617 | 230.0 / 227.7 | 456.3 / 432.6 | 1.98x / 1.90x | PASS |
| `row-major-f64` | 65000 × 64 | — | 22.687 | 10.605 | 183.4 | 392.3 | 2.14x | PASS |
| `col-major-f64-packed` / `strided` | 65000 × 64 | 65000 / 65017 | 19.633 / 19.560 | 10.258 / 10.400 | 211.9 / 212.7 | 405.5 / 400.0 | 1.91x / 1.88x | PASS |
| `csr-f32-15pct-nnz` | 65000 × 64 | — | 5.943 | 1.569 | 700.0 | 2,651.0 | 3.79x | PASS |

### 2.2 Suite 2: Core Kernels (`scan_unconstrained_numerical_split`, `*_f64`/Deterministic Histograms, Leaf Routing & Predict)

| Kernel / Surface | Config | 1T | 14T | Throughput / Speedup | Parity |
| :--- | :--- | ---: | ---: | :--- | :---: |
| `scan_unconstrained_numerical_split` | `k_fin=64`, `64` feats (`avx2`) | `99.1 ns/feat` (scalar `356.1`) | `21.3 ns/feat` | `3.60x` SIMD · `4.65x` scale | `0`-ULP PASS |
| `scan_unconstrained_numerical_split` | `k_fin=255`, `64` feats (`avx2`) | `376.6 ns/feat` (scalar `1,456.9`) | `50.9 ns/feat` | `3.87x` SIMD · `7.40x` scale | `0`-ULP PASS |
| `dense-u8-contiguous` (`f32` / `f64`) | `65536 × 32` | `0.908 / 0.979 ms` | `0.115 / 0.122 ms` | `18,204 / 17,137 Mrows/s` (`7.88x / 8.00x`) | PASS |
| `dense-u8-indexed` (`f32` / `f64`) | `32768 × 32` | `0.512 / 0.640 ms` | `0.061 / 0.074 ms` | `17,271 / 14,244 Mrows/s` (`8.44x / 8.70x`) | PASS |
| `dense-u4-contiguous` (`f32` / `f64`) | `65536 × 32` | `0.897 / 0.930 ms` | `0.116 / 0.097 ms` | `18,028 / 21,536 Mrows/s` (`7.71x / 9.55x`) | PASS |
| `sparse-u8-contiguous` (`f32` / `f64`) | `65536 × 32` | `0.262 / 0.274 ms` | `0.044 / 0.036 ms` | `47,246 / 58,294 Mrows/s` (`5.90x / 7.60x`) | PASS |
| `det-block-contiguous` (`f32` / `f64`) | `65536 × 32` | `1.837 / 1.909 ms` | `0.231 / 0.237 ms` | `9,080 / 8,852 Mrows/s` (`7.96x / 8.06x`) | PASS |
| `det-multi-block-indexed` (`f32` / `f64`) | `32768 × 32` | `1.120 / 1.191 ms` | `0.133 / 0.140 ms` | `7,904 / 7,516 Mrows/s` (`8.44x / 8.54x`) | PASS |
| `predict-leaf-block-seq-rm` / `-cm` | `32768` rows | `1.123 / 1.113 ms` | — | `29.19 / 29.43 Mrows/s` (`34.3 / 34.0 ns/row`) | Exact PASS |
| `TreeEnsemble` micro-batch (`64` trees) | `B = 1 / 8 / 32 / 64` | `0.68 / 3.14 / 10.97 / 19.44 µs` (`seq`) | `0.70 / 3.17 / 11.01 / 19.21 µs` | `NT/seq = 0.99x–1.03x` | `0`-ULP PASS |
| `TreeEnsemble::predict_block_into` | `32768 × 32`, `64` trees (`rm f32` / `cm f64`) | `7.179 / 9.711 ms` | `1.099 / 1.087 ms` | `29.82 / 30.16 Mrows/s` (`6.53x / 8.94x`) | `0`-ULP PASS |

### 2.3 Suite 3: GBDT (`v0.2` Regression + `v0.3` Oblivious, Vector-Leaf, New Objectives & Inference)

| Case | Shape | Trees | 1T (ms) | 14T (ms) | Scaling | 0-ULP | Detail |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| `gbdt-l2-f32` / `gbdt-l2-f64` | 16384 × 32 | 24 | 238.67 / 239.42 | 71.72 / 54.54 | 3.33x / 4.39x | PASS | `GradHessPrecision::F32` / `F64` |
| `gbdt-rf-l2` / `gbdt-dart-l2` | 16384 × 32 | 24 | 219.00 / 290.59 | 46.93 / 50.54 | 4.67x / 5.75x | PASS | `BoostingType::Rf` / `Dart` |
| `gbdt-mape` / `gbdt-xendcg` | 16384 × 32 | 24 | 188.93 / 233.20 | 44.88 / 64.13 | 4.21x / 3.64x | PASS | `Mape` / `XeNdcg(@10)` |
| `gbdt-multiclass-ova-k4` | 16384 × 32 | 48 | 392.92 | 93.46 | 4.20x | PASS | `MulticlassOva(K=4)` |
| `oblivious-d6-l2` / `oblivious-d8-l2` | 12000 × 20 | 30 | 222.84 / 672.04 | 55.01 / 203.06 | 4.05x / 3.31x | PASS | `Oblivious(6)` / `Oblivious(8)`, L2 |
| `oblivious-d6-vl-mc7` | 12000 × 20 | 16 | 534.27 | 113.63 | 4.70x | PASS | `Oblivious(6)`, `VectorLeaf`, `K=7` |
| `flattree-vl-mc7` | 12000 × 20 | 16 | 335.67 | 69.23 | 4.85x | PASS | `LeafWise(31, d=6)`, `VectorLeaf`, `K=7` |
| `gamma` / `normal-nll` | 12000 × 20 | 30 | 148.78 / 200.98 | 74.30 / 59.63 | 2.00x / 3.37x | PASS | `Gamma` / `NormalNLL` (`VectorLeaf`) |
| `multi-rmse-k3` / `multi-quantile-k3` | 12000 × 20 | 16 | 168.13 / 167.39 | 66.28 / 48.40 | 2.54x / 3.46x | PASS | `K=3`, `VectorLeaf` |
| `fit-continue-and-subset` | 9600 × 20 | 30 | 79.76 | 44.82 | 1.78x | PASS | `with_train_rows` + `fit_continue(+15) == one-shot` |

#### Suite 3d: `v0.3` Oblivious, Vector-Leaf, Leaf-Matrix & Range Inference (`40,000 × 20`)

| Case | View | Trees | `K` | 1T (ms) | 14T (ms) | 1T Mrows/s | 14T Mrows/s | vs Flat 1T | vs Flat 14T | 0-ULP |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `flat-d6-l2` | `rm` / `cm-packed` (`f32`) | 30 | 1 | 4.036 / 4.377 | 0.617 / 0.609 | 9.91 / 9.14 | 64.80 / 65.66 | — | — | PASS |
| `oblivious-d6-l2` | `rm` / `cm-packed` (`f32`) | 30 | 1 | **1.532 / 0.803** | **0.367 / 0.153** | 26.10 / **49.80** | 109.11 / **260.86** | **2.63x / 5.45x** | **1.68x / 3.97x** | PASS |
| `oblivious-d8-l2` | `rm` / `cm-packed` (`f32`) | 30 | 1 | **1.915 / 0.896** | **0.440 / 0.166** | 20.89 / **44.66** | 90.83 / **240.57** | **3.92x / 8.74x** | **2.05x / 5.41x** | PASS |
| `flat-sep-mc7` | `rm` / `cm-packed` (`f32`) | 112 | 7 | 15.741 / 16.244 | 1.904 / 2.058 | 2.54 / 2.46 | 21.01 / 19.44 | — | — | PASS |
| `oblivious-vl-mc7` | `rm` / `cm-packed` (`f32`) | 16 | 7 | **2.118 / 1.813** | **0.331 / 0.240** | 18.88 / **22.06** | 120.96 / **166.47** | **7.43x / 8.96x** | **5.76x / 8.57x** | PASS |
| `flattree-vl-mc7` | `rm` / `cm-packed` (`f32`) | 16 | 7 | **3.698 / 3.856** | **0.468 / 0.464** | 10.82 / 10.37 | 85.44 / 86.18 | **4.26x / 4.21x** | **4.07x / 4.43x** | PASS |
| `predict-leaf-matrix-into` | `rm` (`f32`) | 30 | 1 | 1.615 | 1.694 | 24.76 | 23.61 | — | — | PASS |
| `predict-block-with-range-into` | `rm` (`f32`) | 15 | 1 | 0.937 | 0.220 | 42.68 | 181.43 | — | — | PASS |

### 2.4 Suites 4 & 5: Forest Substrates & TreeSHAP (`bench-v02`, `a5b4c10`)

| Case | Shape / Params | 1T (ms) | 14T (ms) | Scaling | Detail / Accuracy |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `rf-reg-exact-honest-f64` / `hist-honest-f32` | `4096 × 16`, `32t` | 52.00 / 29.16 | 7.14 / 5.10 | 7.28x / 5.71x | Honest(0.5), `leaf_membership`, `0`-ULP PASS |
| `exact-custom-honest` | `4096 × 16`, `32t` | 46.18 | 5.48 | 8.42x | `ExactCustomForestBuilder`, `0`-ULP PASS |
| `et-reg-exact` / `et-clf-exact` (`v0.3`) | `4096 × 16`, `32t` / `128t` | 18.39 / 21.02 | 3.10 / 4.40 | 5.94x / 4.77x | `SplitStrategy::Exact`, `O(m)` min/max, `0`-ULP PASS |
| `histogram-custom-mse` (`v0.3`) | `4096 × 16`, `32t` | 27.65 | 4.30 | 6.43x | `HistogramCustomForestBuilder` + `IdentityRelabeler` |
| `rf-clustered-honest-paired` (`v0.3`) | `4096 × 16`, `32t` | 19.57 | 4.10 | 4.78x | `SamplingStrategy::Clustered`, `paired_group_size=2` |
| `SparseKernelWeights` extraction | `4096 × 512`, `253,302` NNZ | 4.04 (`seq`) | 1.36 | 2.98x | `377.2 kq/s`, max RowSum err `0.00e0`, `0`-ULP PASS |
| `weighted_quantiles_into` (`v0.3`) | `512` queries, `3` alphas, `253,302` NNZ | 3.713 (`seq`) | 0.639 | 5.81x | **`801.4 kq/s`**, `0`-ULP PASS |
| `d12` Deep Forest Predict (`E1` guard) | `5000 × 32`, `100t`, `d=12`, `rm`/`cm` | 5.664 / 6.214 | 1.946 / 2.056 | 2.91x / 3.02x | `2.57 / 2.43 Mrows/s`, `0`-ULP PASS |
| `explain_interactions_block_into` | `P=8/16/32`, `24t`, `d=6`, `64r` | 2.53 / 2.68 / 2.58 | 0.31 / 0.32 / 0.39 | 6.71x–8.32x | Sym `0.00e0`, Eff `2.66e-15`, `0`-ULP PASS |
| Deep `d=72` / `d=96` Dynamic LinearSHAP | `P=32`, `8t`, `64r` | 1.84 / 2.67 | 0.31 / 0.42 | 6.00x / 6.37x | Eff `1.39e-16` / `2.22e-16`, `0`-ULP PASS |
| `oblivious-d6-scalar` SHAP (`v0.3`) | `P=16, 32t, d=6, K=1, 256r` | 4.31 (`16.8 µs/r`) | 0.57 (`2.2 µs/r`) | 7.57x | Eff `3.55e-15`, Lin vs PD `1.15e-14`, `0`-ULP PASS |
| `oblivious-d6-vl-mc7` SHAP (`v0.3`) | `P=16, 32t, d=6, K=7, 256r` | 10.53 (`41.1 µs/r`) | 1.90 (`7.4 µs/r`) | 5.53x | Eff `1.78e-15`, Lin vs PD `4.88e-15`, `0`-ULP PASS |
| `flattree-vl-mc7` SHAP (`v0.3`) | `P=16, 32t, d=6, K=7, 256r` | 7.96 (`31.1 µs/r`) | 1.41 (`5.5 µs/r`) | 5.64x | Eff `2.66e-15`, Lin vs PD `4.22e-15`, `0`-ULP PASS |

---

## 3. Four-Regime Inference Serving Benchmarks (`bench-rivals-ext` Suite 1, `b8acc3d`)

### 3.1 Regime 1: Online Single-Row (`B = 1`, `10,000` Warm Queries)

| Source | Engine | p50 (µs) | p95 (µs) | p99 (µs) | Mean (µs) | Note |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `lightgbm` | **`arborsum-oblivious-d6`** | **0.406** | **0.441** | **0.458** | **0.411** | matched depth-6 oblivious (own trees) |
| `lightgbm` | **`arborsum-row-f32`** | **1.433** | 1.693 | 1.826 | 1.454 | `predict_row_f32` |
| `lightgbm` | `arborsum-row-f64` | 1.443 | 1.706 | 1.835 | 1.462 | `predict_row_f64` |
| `lightgbm` | `arborsum-seq-b1` | 1.627 | 1.935 | 2.093 | 1.648 | `predict_block_seq_into(B=1)` |
| `lightgbm` | `lleaves` | 4.401 | 4.800 | 5.665 | 4.638 | LLVM JIT `f64` |
| `lightgbm` | `onnxruntime` | 5.058 | 5.397 | 5.581 | 5.119 | `f32` ONNX `TreeEnsemble` |
| `lightgbm` | `treelite-tl2cgen` | 6.091 | 6.699 | 9.459 | 6.308 | GCC C codegen (pre-DMatrix) |
| `lightgbm` | `lightgbm` | 13.202 | 13.873 | 16.342 | 13.333 | reference `.txt` |
| `lightgbm` | `ydf-quickscorer` | 14.018 | 15.436 | 17.197 | 14.296 | Highway QuickScorer (pre-VDS) |
| `lightgbm` | `treelite-gtil` | 15.615 | 16.409 | 20.833 | 16.022 | Treelite GTIL C++ |
| `lightgbm` | `catboost` | 96.219 | 105.086 | 109.418 | 96.584 | matched depth-6 oblivious (own trees) |
| `xgboost` | **`arborsum-row-f64`** / `f32` | **1.577** / 1.629 | 1.822 / 1.890 | 1.948 / 2.022 | 1.593 / 1.647 | beats ORT (`4.80`), `tl2cgen` (`6.56`), YDF (`13.75`), XGB (`33.36`) |

### 3.2 Regime 2: Micro-Batch (`B ∈ {8, 32, 64}`, `1T`)

| Source | Engine | `B = 8` (µs / M/s) | `B = 32` (µs / M/s) | `B = 64` (µs / M/s) |
| :--- | :--- | ---: | ---: | ---: |
| `lightgbm` | **`arborsum-oblivious-d6`** | **2.34** (`3.413`) | **4.54** (`7.041`) | **7.75** (`8.258`) |
| `lightgbm` | `arborsum-seq` | 4.89 (`1.637`) | 18.58 (`1.722`) | 42.24 (`1.515`) |
| `lightgbm` | `lleaves` | 4.56 (`1.754`) | 15.97 (`2.004`) | 28.43 (`2.251`) |
| `lightgbm` | `treelite-tl2cgen` | 7.99 (`1.001`) | 21.58 (`1.483`) | 62.21 (`1.029`) |
| `lightgbm` | `ydf-quickscorer` | 16.72 (`0.478`) | 26.20 (`1.221`) | 38.96 (`1.643`) |
| `lightgbm` | `onnxruntime` | 12.50 (`0.640`) | 94.99 (`0.337`) | 187.09 (`0.342`) |
| `lightgbm` | `lightgbm` | 23.02 (`0.348`) | 97.23 (`0.329`) | 206.74 (`0.310`) |
| `lightgbm` | `catboost` | 194.35 (`0.041`) | 131.38 (`0.244`) | 129.28 (`0.495`) |
| `xgboost` | **`arborsum-seq`** | **5.26** (`1.520`) | **18.44** (`1.735`) | **39.26** (`1.630`) |
| `xgboost` | `ydf-quickscorer` / `tl2cgen` / `xgb-inplace` | 17.21 / 7.40 / 66.32 | 27.93 / 29.39 / 65.15 | 43.15 / 55.11 / 76.95 |

### 3.3 Regimes 3 & 4: `100k` Offline Batch (`1T` & `14T`)
In addition to the imported LightGBM/XGBoost parity table in [Cross-Ecosystem Parity §1.2](cross-ecosystem-parity.md#12-100000-row-multi-engine-serving-parity-bench-rivals-ext-suite-1-b8acc3d), matched depth-6 oblivious inference reaches:
- **`arborsum-oblivious-d6`:** **`9.69 ms`** (`10.317 Mrows/s`) `1T` · **`2.25 ms`** (`44.355 Mrows/s`) `14T` (`0`-ULP `1T == 14T`)
- **`catboost` (matched depth-6 oblivious):** `11.58 ms` (`8.633 Mrows/s`) `1T` · `3.71 ms` (`26.952 Mrows/s`) `14T`

---

## 4. Large-Scale Synthetic GBDT Scaling & Isolated Peak RSS (`bench-rivals-ext` Suite 3, `b8acc3d`)

| Workload | Engine | Metric | Value | Train 1T (ms) | Train 14T (ms) | Pred 1T (ms) | Pred 14T (ms) | RSS 1T (MiB) | RSS 14T (MiB) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `250k_x_64_l2` | **`arborsum-det`** | `rmse` | `0.37718` | **2,159.5** | **471.6** | **4.81** | **1.02** | **182.1** | **290.2** |
| `250k_x_64_l2` | `arborsum-nondet` | `rmse` | `0.37718` | 2,325.5 | 471.9 | 4.97 | 1.73 | 182.0 | 290.2 |
| `250k_x_64_l2` | `catboost` / `xgboost` / `lightgbm` | `rmse` | `0.34373` / `0.37552` / `0.37613` | 3,260 / 3,173 / 3,556 | 568.5 / 760.5 / 1,086.0 | 10.34 / 7.86 / 39.87 | 4.03 / 2.43 / 9.14 | 309 / 380 / 400 | 321 / 383 / 446 |
| `250k_x_64_binary` | **`arborsum-det`** | `logloss` | `0.15450` | 2,474.5 | 382.4 | **4.89** | 1.99 | **182.0** | **290.0** |
| `250k_x_64_binary` | **`arborsum-nondet`** | `logloss` | `0.15450` | **2,459.3** | **376.7** | **4.89** | **0.79** | 182.3 | **290.0** |
| `250k_x_64_binary` | `catboost` / `xgboost` / `lightgbm` | `logloss` | `0.14381` / `0.15535` / `0.15456` | 3,641 / 3,205 / 3,718 | 606.5 / 702.8 / 1,210.8 | 10.79 / 7.96 / 35.47 | 2.10 / 0.93 / 8.37 | 311 / 377 / 400 | 322 / 381 / 446 |
| `1m_x_32_l2` | **`arborsum-det`** | `rmse` | `0.37024` | 5,509.0 | **900.4** | 8.74 | 1.77 | **249.3** | **304.7** |
| `1m_x_32_l2` | `arborsum-nondet` | `rmse` | `0.37024` | **5,481.2** | 924.4 | **8.70** | 1.60 | 249.5 | 305.5 |
| `1m_x_32_l2` | `catboost` / `xgboost` / `lightgbm` | `rmse` | `0.34097` / `0.37118` / `0.36893` | 6,927 / 6,381 / 6,474 | 1,390.6 / 1,447.3 / 1,743.6 | 10.94 / 14.41 / 76.79 | 3.31 / **1.53** / 16.80 | 592 / 632 / 398 | 626 / 633 / 444 |
| `1m_x_32_binary` | **`arborsum-det`** | `logloss` | `0.15527` | **6,257.2** | **877.9** | **9.04** | **1.17** | **249.3** | **304.5** |
| `1m_x_32_binary` | `arborsum-nondet` | `logloss` | `0.15527` | 6,369.5 | 1,404.5 | 9.19 | 2.52 | 249.4 | 305.4 |
| `1m_x_32_binary` | `xgboost` / `catboost` / `lightgbm` | `logloss` | `0.15534` / `0.14324` / `0.15555` | 6,699 / 8,082 / 7,052 | 1,406.2 / 1,564.2 / 1,937.6 | 14.55 / 10.63 / 69.15 | 4.21 / 2.85 / 16.23 | 631 / 570 / 398 | 632 / 599 / 444 |

**Determinism Overhead (`T_det / T_nondet`):** `250k_x_64_l2` (`0.929x` 1T / `0.999x` 14T), `250k_x_64_binary` (`1.006x` / `1.015x`), `1m_x_32_l2` (`1.005x` / `0.974x`), `1m_x_32_binary` (`0.982x` / `0.625x`), with **`0.00e0`** metric delta across all 4 workloads.

---

## 5. Optional R Rivals Note (`bench-r-rivals`)

During this release verification run, `Rscript` was present on the host, but R packages `ranger` and `grf` were not installed in host `.libPaths()` (`ranger=FALSE, grf=FALSE`), so `bench-r-rivals` exited cleanly with `R package 'ranger' is not installed in .libPaths()`. Forest accuracy and speed parity against `scikit-learn` (`Exact` CART, RF, `Exact`/`Hist` ExtraTrees, Isolation Forest) were verified in full via `bench-rivals` Suite 2 (`et-reg` `arborsum-exact` `1.01574` RMSE beating both `arborsum-hist` `1.02015` and `sklearn` `1.04817`). To include R `ranger`/`grf` comparisons on a host with those R packages installed, run `bench-r-rivals` below.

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
