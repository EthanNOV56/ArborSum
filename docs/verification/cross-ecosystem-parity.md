# Cross-Ecosystem Parity

This report documents ArborSum **`v0.3.0`**'s measured `--release` numerical and statistical parity on the **`x86_64` Linux AVX2 reference host** (`a63b2e6` / `34618f2`) against live installations of **LightGBM (`4.7.0`)**, **XGBoost (`3.4.1`)**, **CatBoost (`1.2.10`)**, **scikit-learn (`1.10.0`)**, upstream **`shap` (`0.54.1`)**, **ONNX Runtime (`1.32.0`)**, **`lleaves` (`1.3.0`)**, **Treelite (`4.8.1`) / `tl2cgen` (`1.0.0`)**, and **YDF (`0.17.0`)**, plus exact mathematical oracles in `arborsum-forest` and `arborsum-shap`. *(For the complementary `v0.3.0` `x86_64` Windows AVX-512 `bench-complex` S1–S8 & `LinearSpan 0.1.6` verification suite, see [Benchmarks & Hardware Provenance §2](../BENCHMARKS.md#2-platform-2--complex-scenario-avx-512--wave-6-roofline-suite-x86_64-windows-full-avx-512).)*

All measurements below are taken directly from quiet serialized `--release` runs (`scale=standard`, `threads=1T / 14T`, `repeats=3`, `seed=42`) on the reference host:
- **Build & Provenance:** `git a63b2e6` (clean, `master`) across all 6 suites (`bench-v02`, `bench-rivals`, `bench-r-rivals`, and `bench-rivals-ext` `inference`, `real`, and `scale`) · `rustc 1.100.0 (0ef1bc386 2026-11-09)` / `LLVM 23.1.5` · `release` (`x86_64-linux`) · SIMD runtime=`[sse4.2, avx2, fma]`
- **Hardware & OS:** `Intel(R) Core(TM) Ultra 9 285H` (`16C/16T`, `smt=off`: `6 P @ 5.4 GHz` [48 KiB L1d / 3 MiB L2] + `8 E @ 4.5 GHz` [32 KiB L1d / 2×4 MiB shared L2] + `2 LP-E @ 2.5 GHz` [2 MiB shared L2]; `24 MiB` L3 across CPUs `0-13` = `14` L3-coherent CPUs) · `30.3 GiB` RAM · `Ubuntu 26.04.1 LTS` / `Linux 7.0.0-56-generic` / `glibc 2.43` · `governor=powersave`, `EPP=performance`
- **Python Rival Environment:** `python==3.12.12`, `numpy==2.5.5`, `scipy==1.18.1`, `lightgbm==4.7.0`, `xgboost==3.4.1`, `catboost==1.2.10`, `sklearn==1.10.0`, `shap==0.54.1`, `onnxruntime==1.32.0`, `onnxmltools==1.17.0`, `skl2onnx==1.21.0`, `lleaves==1.3.0`, `llvmlite==0.44.0`, `treelite==4.8.1`, `tl2cgen==1.0.0`, `ydf==0.17.0`
- **R Rival Environment (`bench-r-rivals`, `a63b2e6`):** `R==4.5.2`, `ranger==0.18.0`, `grf==2.6.1`, `jsonlite==2.0.0`, `Matrix==1.7.4` (live quiet `--release` run, `threads=1T / 14T`, `repeats=3`, `seed=42`).

---

## 1. Imported-Model Exact Inference Parity

### 1.1 Imported LightGBM `.txt` & XGBoost `.json` Parity (`bench-rivals` Suite 1b, `34618f2`)

Every row trains a real model in LightGBM or XGBoost, imports the native `.txt`/`.json` artifact into ArborSum's `TreeEnsemble`, and compares raw margins and post-transformed predictions against the source engine on held-out validation rows:

- **LightGBM `.txt` gate:** `max_abs_diff <= 1e-12` (both engines accumulate in `f64`).
- **XGBoost `.json` gate:** `max_abs_diff <= 1e-5` (XGBoost accumulates predictions in `f32`, while ArborSum accumulates in `f64`).

| Task | Source | Trees | Max Diff Raw | Max Diff Post | Tol | Parity | Arbor 1T (ms) | Rival 1T (ms) | Arbor 14T (ms) | Rival 14T (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `l2` | `lightgbm` | 50 | `0.00e0` | `0.00e0` | `1e-12` | PASS | 0.552 | 8.537 | 0.137 | 1.560 |
| `l2` | `xgboost` | 50 | `2.87e-6` | `2.87e-6` | `1e-5` | PASS | 0.544 | 1.207 | 0.181 | 0.194 |
| `binary` | `lightgbm` | 50 | `0.00e0` | `1.11e-16` | `1e-12` | PASS | 0.572 | 7.401 | 0.189 | 1.263 |
| `binary` | `xgboost` | 50 | `1.59e-6` | `1.27e-7` | `1e-5` | PASS | 0.562 | 1.197 | 0.194 | 17.994 |
| `multiclass-softmax` | `lightgbm` | 80 | `0.00e0` | `0.00e0` | `1e-12` | PASS | 1.047 | 7.790 | 0.282 | 1.922 |
| `multiclass-softmax` | `xgboost` | 80 | `4.54e-7` | `1.27e-7` | `1e-5` | PASS | 1.057 | 6.698 | 0.260 | 0.285 |
| `multiclass-ova` | `lightgbm` | 80 | `0.00e0` | `1.11e-16` | `1e-12` | PASS | 1.052 | 8.769 | 0.270 | 1.792 |
| `poisson` | `lightgbm` | 50 | `0.00e0` | `0.00e0` | `1e-12` | PASS | 0.607 | 5.057 | 0.193 | 1.290 |

### 1.2 100,000-Row Multi-Engine Serving Parity (`bench-rivals-ext` Suite 1, `a63b2e6`)

Scoring `100,000` validation rows on identical imported LightGBM `.txt` and XGBoost `.json` ensembles across all serving rivals (`0`-ULP `1T == 14T` verified on ArborSum):

| Source | Engine | 1T (ms) | 14T (ms) | 14T (Mrows/s) | Max Abs Diff | Parity |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| `lightgbm` | `arborsum` | **25.17** | **3.24** | **30.897** | `0.00e0` | PASS |
| `lightgbm` | `lightgbm` (reference `.txt`) | 337.71 | 34.64 | 2.887 | `0.00e0` | PASS |
| `lightgbm` | `lleaves` (LLVM JIT `f64`) | 80.73 | 16.56 | 6.040 | `8.88e-15` | PASS |
| `lightgbm` | `ydf-quickscorer` | 40.16 | 14.27 | 7.009 | `4.18e-6` | PASS |
| `lightgbm` | `treelite-tl2cgen` | 143.40 | 15.34 | 6.521 | `0.00e0` | PASS |
| `lightgbm` | `onnxruntime` (`f32`) | 201.75 | 51.52 | 1.941 | `4.18e-6` | PASS |
| `lightgbm` | `treelite-gtil` | 369.04 | 53.00 | 1.887 | `0.00e0` | PASS |
| `xgboost` | `arborsum` | **25.57** | **3.95** | **25.317** | `5.65e-6` | PASS |
| `xgboost` | `xgboost-inplace` (reference `.json`) | 56.55 | 6.04 | 16.555 | `0.00e0` | PASS |
| `xgboost` | `treelite-tl2cgen` | 147.00 | 13.77 | 7.261 | `4.77e-6` | PASS |
| `xgboost` | `ydf-quickscorer` | 41.19 | 14.80 | 6.757 | `0.00e0` | PASS |
| `xgboost` | `onnxruntime` (`f32`) | 198.10 | 37.50 | 2.667 | `6.68e-6` | PASS |
| `xgboost` | `treelite-gtil` | 371.28 | 45.21 | 2.212 | `4.77e-6` | PASS |

### 1.3 Native `.arbor` v3 & RFC-8259 JSON v3 Bit-Exactness
Native `.arbor` v3 binary (`ARBOR_FORMAT_VERSION = 3`, `GBDT_SECTION_VERSION = 3`) and strict pure-Rust RFC-8259 JSON v3 (`TREE_ENSEMBLE_JSON_VERSION = 3`, `GBDT_MODEL_JSON_VERSION = 3`) round-trip scalar `FlatTree`, vector-leaf `FlatTree`, and scalar/vector-leaf `ObliviousTree` models with **`0`-ULP bit-exact parity** while preserving full backward-compatible decode of `v1` and `v2` payloads.

---

## 2. GBDT Convergence Parity Across 16 Objectives, Modes & Real Datasets

### 2.1 Synthetic Cross-Ecosystem Suite (`bench-rivals` Suite 1a, `34618f2`)

Every task trains independently on shared deterministic splits (`1T` and `14T`, `repeats=3`, `seed=42`). All ArborSum runs pass `0`-ULP `1T == 14T` verification under `deterministic = true`.

| Task | Metric | ArborSum | LightGBM | XGBoost | CatBoost | Notes |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `l2` | `rmse` | `0.32981` | `0.32664` (`-0.96%`) | `0.32620` (`-1.10%`) | `0.27028` (`-18.05%`) | ArborSum `#1` `1T`/`14T` train (`72.4 / 37.5 ms`) |
| `binary` | `binary_logloss` | `0.12683` | `0.12927` (`+1.92%`) | `0.12784` (`+0.80%`) | `0.12246` (`-3.45%`) | ArborSum beats LGB & XGB loss and speed (`80.7 / 36.8 ms`) |
| `multiclass-softmax` | `multiclass_logloss` | `0.68054` | `0.57866` (`-14.97%`) | `0.68134` (`+0.12%`) | `0.62318` (`-8.43%`) | `#1` `1T`/`14T` train (`112.4 / 48.5 ms`), beating CB (`53.6 ms`) & XGB (`74.8 ms`) |
| `multiclass-ova` | `multiclass_ova_logloss` | `1.10571` | `1.10535` (`-0.03%`) | — | `1.20329` (`+8.82%`) | Matches LGB (`-0.03%`); `#1` `1T`/`14T` train (`113.0 / 47.7 ms`), beating CB (`49.7 ms`) |
| `huber` | `huber(1.0)` | `0.25621` | `0.25394` (`-0.89%`) | `0.36205` (`+41.31%`) | `1.11507` (`+335.21%`) | XGB uses pseudo-Huber |
| `quantile` | `pinball(0.7)` | `0.15757` | `0.16150` (`+2.49%`) | `0.24661` (`+56.51%`) | `0.09872` (`-37.35%`) | ArborSum beats LGB & XGB pinball loss (`75.9 / 40.5 ms`) |
| `mape` | `mape` | `0.22567` | `0.22021` (`-2.42%`) | — | `0.11458` (`-49.23%`) | Exact weighted-median leaf renewal (`82.5 / 41.5 ms`) |
| `poisson` | `poisson_dev` | `0.07622` | `0.23633` (`+210.05%`) | `0.24222` (`+217.79%`) | `0.08331` (`+9.30%`) | ArborSum `#1` deviance & `14T` train (`44.3 ms`) |
| `tweedie` | `tweedie_dev(1.5)` | `0.02287` | `0.02235` (`-2.30%`) | `0.02354` (`+2.91%`) | `0.02621` (`+14.58%`) | Beats XGB & CB deviance (`78.0 / 37.3 ms`) |
| `lambdarank` | `ndcg@10` | `0.99465` | `0.99540` (`+0.08%`) | `0.99234` (`-0.23%`) | `0.99637` (`+0.17%`) | CB uses YetiRank; ArborSum `#1` `1T`/`14T` train (`121.1 / 40.4 ms`) |
| `xendcg` | `ndcg@10` | `0.99213` | `0.99296` (`+0.08%`) | — | — | Matches LGB within `+0.08%` (`92.2 / 37.7 ms`) |
| `rf` | `rmse` | `1.24323` | `1.19098` (`-4.20%`) | `1.15769` (`-6.88%`) | — | `BoostingType::Rf` vs LGB/XGB RF |
| `dart` | `rmse` | `0.48822` | `0.81668` (`+67.28%`) | `0.47215` (`-3.29%`) | — | Beats LGB DART by `40%` RMSE (`48.7 ms` `14T`) |
| **`gamma` (`v0.3`)** | `gamma_deviance` | **`0.01179`** | `0.01162` (`-1.42%`) | `0.01220` (`+3.48%`) | — | **#1 train (`73.3 / 35.3 ms`)** |
| **`multi-rmse` (`v0.3`)** | `multi_rmse(K=3)` | **`0.66880`** | — | `0.66275` (`-0.90%`) | `0.63644` (`-4.84%`) | Vector-leaf; matches XGB `-0.90%`, `#1` `1T` train (`142.1 ms`) & `14T` pred (`0.102 ms`) |
| **`multi-quantile` (`v0.3`)** | `multi_pinball(0.1,0.5,0.9)` | **`0.21742`** | — | — | `0.20419` (`-6.08%`) | Vector-leaf; `#1` `1T`/`14T` train (`145.4 / 51.1 ms`) & `6.1×` `14T` pred (`0.118 ms`) |
| **`normal-nll` (`v0.3`)** | `normal_nll` | **`0.35710`** | — | — | `0.30531` (`-14.50%`) | Matched oblivious `d=6` VectorLeaf; `#1` `1T` (`231.0` vs `264.0 ms`) & `14T` (`65.4` vs `83.9 ms`) train + `9.4×` pred |

### 2.2 Real-World Public Datasets (`bench-rivals-ext` Suite 2, `a63b2e6`)

| Dataset | Task | Engine | Metric | Value | Secondary | Train 14T (ms) | Pred 14T (ms) |
| :--- | :--- | :--- | :--- | ---: | :--- | ---: | ---: |
| `california_housing` | `cal-l2` | `arborsum` (`det=true`) | `rmse` | `0.46882` | — | **51.12** | **0.302** |
| `california_housing` | `cal-l2` | `lightgbm` / `xgboost` / `catboost` | `rmse` | `0.47312` / `0.46798` / `0.50499` | — | 334.36 / 141.80 / 105.77 | 2.713 / 0.682 / 0.735 |
| `california_housing` | `cal-huber` | `arborsum` (`det=true`) | `huber(1.0)` | `0.10318` | `mae=0.31905` | **46.47** | **0.298** |
| `california_housing` | `cal-huber` | `lightgbm` / `xgboost` / `catboost` | `huber(1.0)` | `0.10133` / `0.11876` / `0.14034` | `mae=0.31567` / `0.34844` / `0.38164` | 336.43 / 60.78 / 113.48 | 2.631 / 11.989 / 0.992 |
| `california_housing` | `cal-quantile90` | `arborsum` (`det=true`) | `pinball(0.9)` | `0.09388` | — | **50.49** | **0.285** |
| `california_housing` | `cal-quantile90` | `lightgbm` / `xgboost` / `catboost` | `pinball(0.9)` | `0.09310` / `0.11297` / `0.10758` | — | 317.29 / 73.18 / 122.28 | 2.367 / 0.321 / 0.504 |
| `covtype` (`465k×54, K=7, 25r`) | `covtype-mc` | **`arborsum-oblivious-vl-det`** | `multiclass_logloss` | **`0.71397`** | `top1_acc=0.71614` | **699.34** | **1.743** (`66.68 M/s`) |
| `covtype` (`465k×54, K=7, 25r`) | `covtype-mc` | **`arborsum-oblivious-vl-nondet`** | `multiclass_logloss` | **`0.71397`** | `top1_acc=0.71614` | **902.36** | **1.454** (`79.94 M/s`) |
| `covtype` (`465k×54, K=7, 25r`) | `covtype-mc` | `catboost` (symmetric `d=6`) | `multiclass_logloss` | `0.71277` | `top1_acc=0.71883` | 1,038.32 | 14.712 (`7.90 M/s`) |
| `covtype` (`465k×54, K=7, 25r`) | `covtype-mc` | **`arborsum-nondet` / `det`** (LeafWise) | `multiclass_logloss` | `0.59105` / `0.59105` | `top1_acc=0.76739` | **1,834.82 / 1,845.14** | **7.179 / 8.358** |
| `covtype` (`465k×54, K=7, 25r`) | `covtype-mc` | `lightgbm` / `xgboost` (LeafWise) | `multiclass_logloss` | `0.52732` / `0.59121` | `top1_acc=0.78064` / `0.76689` | 1,858.11 / 2,280.21 | 45.914 / 12.292 |

**Flagship Real-Dataset Verdicts (`a63b2e6`):**
- **California Housing `4/4` Clean Sweep:** ArborSum is `#1` in **both training AND `14T` inference** across all 4 tasks (`cal-l2`, `cal-huber`, `cal-quantile90`, and `cal-rf`), including `cal-rf` `d=12, 100t` prediction at `1.176–1.184 ms` (`19.9×` faster than `sklearn 23.45 ms`).
- **Covertype `mc-7` Oblivious Vector-Leaf & LeafWise:** `Oblivious(6)` `VectorLeaf` matches CatBoost logloss within `+0.17%` (`0.71397` vs `0.71277`, exact `0`-ULP `det == nondet`) while beating CatBoost on `1T` train (`2,849.7` / `3,034.5` vs `5,110.1 ms`), `14T` train (`699.3 ms` det = `1.48×` vs `1,038.3 ms`), and `14T` inference (`66.7–79.9 Mrows/s`, `8.4×–10.1×` vs CatBoost). LeafWise (`1,834.8 ms` `nondet` / `1,845.1 ms` `det`) also beats both LightGBM (`1,858.1 ms`) and XGBoost (`2,280.2 ms`) with `6.4×` faster inference than LightGBM.

---

## 3. Forest Ensembles Parity vs scikit-learn & `v0.3` Substrates

### 3.1 Exact Single-Tree CART Parity vs scikit-learn (`bench-rivals` Suite 2a, `34618f2`)

| Case | Max Abs Diff | Tol | Parity | Arbor Fit 1T (ms) | sklearn Fit 1T (ms) | Arbor Pred 1T (ms) | sklearn Pred 1T (ms) |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `cart-reg-exact` | `5.33e-15` | `1e-10` | PASS | **1.727** | 4.103 | **0.003** | 0.065 |
| `cart-clf-exact-gini` | `1.11e-16` | `1e-10` | PASS | **1.927** | 5.514 | **0.005** | 0.060 |
| `cart-clf-exact-entropy-ln` | `1.11e-16` | `1e-10` | PASS | **1.657** | 7.103 | **0.005** | 0.062 |

### 3.2 Forest Ensembles vs scikit-learn (`bench-rivals` Suite 2b & California Housing, `a63b2e6`)

| Case | Engine | Metric | Value | Train 1T (ms) | Train 14T (ms) | Pred 1T (ms) | Pred 14T (ms) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `rf-reg` | `arborsum-hist` / `arborsum-exact` | `rmse` | `0.76464` / `0.77016` | 117.45 / 164.72 | 21.36 / **20.36** | **0.984** / 0.995 | **0.277** / 0.285 |
| `rf-reg` | `sklearn` | `rmse` | `0.77637` | 511.52 | 72.49 | 8.489 | 22.882 |
| `rf-clf` | `arborsum-hist` / `arborsum-exact` | `accuracy` | `0.76250` / **`0.76300`** | 259.41 / **181.85** | 37.57 / **22.87** | **1.145** / 1.169 | **1.157** / 1.298 |
| `rf-clf` | `sklearn` | `accuracy` | `0.76200` | 655.03 | 102.87 | 8.525 | 23.145 |
| `et-reg` (`v0.3` Exact) | `arborsum-exact` / `arborsum-hist` | `rmse` | **`1.01574`** / `1.02015` | 83.50 / **50.54** | 10.98 / **8.75** | **0.987** / 0.997 | **0.284** / 0.292 |
| `et-reg` | `sklearn` | `rmse` | `1.04817` | 134.32 | 39.93 | 7.446 | 13.014 |
| `et-clf` (`v0.3` Exact) | `arborsum-exact` / `arborsum-hist` | `accuracy` | `0.67550` / **`0.67750`** | 98.80 / **76.70** | 15.80 / **11.02** | **1.226** / 1.234 | **1.038** / 1.195 |
| `et-clf` | `sklearn` | `accuracy` | `0.67500` | 143.84 | 70.66 | 9.457 | 23.869 |
| `isolation-forest` | `arborsum` / `sklearn` | `roc_auc` | `1.00000` / `1.00000` | **4.56** / 41.85 | **1.19** / 103.29 | **2.661** / 12.961 | **0.650** / 13.136 |
| `cal-rf` (`100t, d=12`) | `arborsum-hist` / `arborsum-exact` / `sklearn` | `rmse` | **`0.51505`** / `0.52166` / `0.52000` | **210.59** / 380.32 / 1,037.83 | **26.84** / 39.17 / 136.34 | 3.731 / **3.594** / 26.651 | 1.184 / **1.176** / 23.451 |

- **Exact ExtraTrees (`v0.3`) Verdict:** `arborsum-exact` achieves **`1.01574`** RMSE on `et-reg` — beating both `arborsum-hist` (`1.02015`) and `sklearn` (`1.04817`) while training `3.64×` faster (`10.98 ms` vs `39.93 ms`) and predicting **`45.8×` faster** (`0.284 ms` vs `13.014 ms`) at `14T`.
- **`v0.3` Forest Substrate Oracles:** `HistogramCustomForestBuilder` + `NodeRelabeler`, `SamplingStrategy::{Clustered, Stratified, Bootstrap, Subsample}` + `TreeGroupProvenance` (`paired_group_size`), and `SparseKernelWeights::weighted_quantiles_into` all pass independent scalar/dense oracle verification and `0`-ULP `1T == 14T` determinism in `bench-v02` Suites `4f`–`4g` and `cargo test --workspace`.

### 3.3 R `ranger` (`0.18.0`) & R `grf` (`2.6.1`) Live Parity & Speed (`bench-r-rivals`, `a63b2e6`)

| Tier (`N×P, T`) | Case | Engine | Metric | Test | OOB | Delta vs Rival | Train 1T / 14T (ms) | 1T / 14T vs Rival | Pred 1T / 14T (ms) |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `8k×16, 64t` | `rf-reg` | `arborsum-hist` / `exact` | `rmse` | **`0.79570`** / `0.82547` | `0.8080` / `0.8228` | `-1.54%` / `+2.15%` | `132.2/19.1` · `173.7/20.2` | `3.83×/3.80×` · `2.92×/3.58×` | `0.98/0.34` · `1.00/0.35` |
| `8k×16, 64t` | `rf-reg` | `ranger` | `rmse` | `0.80813` | `0.8216` | — | `506.6 / 72.4` | — | `16.03 / 6.80` |
| `8k×16, 64t` | `et-reg` (`v0.3`) | `arborsum-exact` / `hist` | `rmse` | **`1.12772`** / `1.15432` | **`1.1174`** / `1.1466` | **`-0.83%`** / `+1.51%` | `83.8/12.0` · `68.0/9.7` | **`4.54×/17.27×`** · `5.60×/21.48×` | `1.03/0.36` · `1.00/0.36` |
| `8k×16, 64t` | `et-reg` | `ranger` | `rmse` | `1.13713` | `1.1320` | — | `380.7 / 207.4` | — | `14.17 / 5.84` |
| `50k×20, 64t` | `rf-reg` | `arborsum-exact` / `hist` | `rmse` | **`0.84780`** / `0.86481` | **`0.8843`** / `0.8967` | **`-6.35%`** / `-4.48%` | `1066/123.9` · `435.7/53.8` | `4.07×/4.64×` · **`9.97×/10.69×`** | `2.35/0.82` · `2.21/0.94` |
| `50k×20, 64t` | `rf-reg` | `ranger` | `rmse` | `0.90533` | `0.9417` | — | `4345.0 / 575.2` | — | `38.90 / 18.71` |
| `50k×20, 64t` | `et-reg` (`v0.3`) | `arborsum-exact` / `hist` | `rmse` | **`1.22574`** / `1.25387` | **`1.2587`** / `1.2924` | **`-1.54%`** / `+0.72%` | `525.6/76.3` · `330.3/42.9` | **`5.49×/21.49×`** · **`8.74×/38.27×`** | `2.26/0.98` · `2.24/0.81` |
| `50k×20, 64t` | `et-reg` | `ranger` | `rmse` | `1.24486` | `1.2745` | — | `2885.8 / 1640.8` | — | `38.32 / 18.71` |
| `50k×20, 64t` | `rf-clf` / `et-clf` | `arborsum-hist` / `exact` | `acc` | `0.7686/0.7678` · `0.6738/0.6692` | — | `+1.26%/+1.16%` · `-0.18%/-0.86%` | `86.6/144.5` · `58.2/76.6` (`14T`) | `7.76×/4.65×` · **`31.3×/23.8×`** | `1.13/1.37` · `1.31/1.02` (`14T`) |
| `8k×16, 200t` | `honest-rf` | `arborsum-hist` / `exact` | `oob R²` | `0.8425 / 0.8446` (`rmse`) | **`0.91542`** / `0.91375` | `grf 0.91543` | `298.6/39.1` · `287.3/33.9` | `3.24×/4.80×` · **`3.37×/5.53×`** | `4.21/1.31` · **`4.06/1.34`** |
| `8k×16, 200t` | `honest-rf` | `grf` | `oob R²` | `0.83524` (`rmse`) | `0.91543` | — | `967.8 / 187.6` | — | `83.41 / 46.43` |
| `1k×8k` | `kernel-weights` | `arborsum-exact` / `hist` | `CSR` | `RowSum 0.00e0` | `W*y 7.99e-15` | `grf 6.44e-15 / 2.49e-14` | **`15.48/3.23`** · `15.67/3.36` | **`4.95×/20.21×`** · `4.89×/19.44×` | **`309.7 / 297.9 kQ/s`** (`grf 15.3`) |

- **R `ranger` ExtraTrees Gap Reversed:** Adding `SplitStrategy::Exact` (`O(m)` min/max random cutpoints without sorting) in `v0.3` completely eliminates the previous `Histogram` ExtraTrees RMSE gap (`+1.51%` on `8k`, `+0.72%` on `50k`) and **beats R `ranger` RMSE on both tiers (`-0.83%` on `8k`, `-1.54%` on `50k`)** while training **`17.3×–21.5×` faster** at `14T` and predicting **`16.0×–19.0×` faster**.
- **R `grf` Honest & Kernel Weights Parity:** `arborsum-honest-hist` matches `grf` OOB $R^2$ to 5 significant digits (`0.91542` vs `0.91543`); `arborsum-honest-exact` trains **`5.53×` faster** (`33.9` vs `187.6 ms`), predicts **`34.6×` faster** (`1.34` vs `46.43 ms`), and extracts `SparseKernelWeights` **`20.21×` faster** (`309.7` vs `15.3 kQ/s`, `3.23` vs `65.26 ms`) with exact `0.00e0` row-sum conservation.

---

## 4. Exact TreeSHAP, Interactions & Oblivious/Vector-Leaf Parity

### 4.1 Synthetic & Multi-Output Oblivious SHAP vs `shap` C++, LightGBM, XGBoost & CatBoost (`bench-rivals` Suite 3, `a63b2e6`)

| Model | Mode | Rival | Max Abs Diff | Tol | Parity | Arbor 1T (ms) | Arbor 14T (ms) | Rival 1T (ms) | Rival 14T (ms) | Note |
| :--- | :--- | :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :--- |
| `lightgbm` | `linear-treeshap` | `shap-cpp` | `1.15e-14` | `1e-10` | PASS | **3.771** | **0.441** | 6.779 | — | **`1.80×` vs `shap-cpp`** (1T C++) |
| `lightgbm` | `linear-treeshap` | `lightgbm-pred-contrib` | `1.15e-14` | `1e-10` | PASS | **3.771** | **0.441** | 29.347 | 7.303 | exact imported `.txt` (**`16.6×` 14T**) |
| `lightgbm` | `path-dependent` | `shap-cpp` | `1.11e-14` | `1e-10` | PASS | **4.734** | **0.539** | 6.779 | — | $O(T L D^2)$ (**`1.43×` faster than `shap-cpp` 1T!**) |
| `lightgbm` | `interventional` | `shap-cpp` | `8.11e-8` | `1e-5` | PASS | **10.090** | **1.221** | 206.074 | — | `bg=64`, eff=`4.44e-15`; **`20.4×` 1T / `168.8×` 14T vs `shap-cpp`** |
| `lightgbm` | `interactions` | `shap-cpp` | `1.20e-14` | `1e-10` | PASS | **13.838** | **2.184** | 254.498 | — | $P \times P$ symmetric + bias (**`18.4×` 1T / `116.5×` 14T**) |
| `xgboost` | `linear-treeshap` | `shap-cpp` | `1.40e-6` | `1e-4` | PASS | **3.969** (`5.710` e2e) | **0.469** (`0.732` e2e) | 9.969 | — | cover calib `1.742`/`0.263 ms`; XGB `f32` |
| `xgboost` | `linear-treeshap` | `xgboost-pred-contribs` | `1.40e-6` | `1e-4` | PASS | **3.969** (`5.710` e2e) | **0.469** (`0.732` e2e) | 9.150 | 6.043 | pure explain & e2e beat XGB `pred_contribs` |
| `xgboost` | `interactions` | `shap-cpp` / `xgb` | `3.80e-6` | `1e-4` | PASS | **14.480** (`16.221` e2e) | **2.083** (`2.346` e2e) | 8.664 / 27.054 | — / 8.757 | XGB `f32` thresholds/outputs |
| **`arborsum-oblivious-vl-mc4`** | `linear-treeshap` | `catboost-shap-values` | **`7.55e-15`** | `1e-10` | PASS | **12.028** | **1.966** | 152.793 | 33.768 | `K=4, d=6, T=50`; native `ObliviousLeafStat` (`0` calib); **`12.7×` 1T / `17.2×` 14T vs CB** |
| **`arborsum-oblivious-vl-mc4`** | `linear-treeshap` | `shap-cpp-catboost` | **`7.55e-15`** | `1e-10` | PASS | **12.028** | **1.966** | 35.346 | — | `lin_vs_pd=7.55e-15`, `eff=2.22e-15`; **`2.94×` 1T vs `shap` C++** |

### 4.2 Real-Dataset California Housing TreeSHAP (`bench-rivals-ext` Suite 2a, `a63b2e6`)

| Model | Mode | Rival | Max Abs Diff | Tol | Parity | Arbor 1T (ms) | Arbor 14T (ms) | Rival 1T (ms) | Rival 14T (ms) |
| :--- | :--- | :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `lightgbm` | `linear-treeshap` | `shap-cpp` / `lgb-pred-contrib` | `5.55e-15` | `1e-10` | PASS | **7.148** | **1.019** | 11.740 / 53.454 | — / 12.879 |
| `lightgbm` | `path-dependent` | `shap-cpp` | `4.44e-15` | `1e-10` | PASS | **9.466** | **1.946** | 11.740 | — |
| `xgboost` | `linear-treeshap` | `shap-cpp` / `xgb-pred-contribs` | `1.56e-6` | `1e-4` | PASS | **7.287** | **0.922** | 20.407 / 19.254 | — / 4.945 |

### 4.3 Authoritative $2^p$ Brute-Force & Deep-Tree Oracles (`arborsum-shap`, `bench-v02` Suite 5)
- **Exact $O(2^p)$ Coalition Oracles:** Both `PathDependent` and `Linear` (as well as `Interventional` and pairwise `explain_interactions_block_into`) match exact $2^p$ Shapley enumeration to `< 1e-12` across scalar `FlatTree`, vector-leaf `FlatTree`, and scalar/vector-leaf `ObliviousTree` (including empty symmetric cells, repeated-feature paths, categorical bitsets, and `NaN` routing).
- **Deep `d > 64` Dynamic LinearSHAP (`bench-v02` Suite 5b):** Verified at `depth = 72` (`Eff Err = 1.39e-16`, `0`-ULP PASS) and `depth = 96` (`Eff Err = 2.22e-16`, `0`-ULP PASS).
- **Vector-Leaf & Oblivious SHAP (`bench-v02` Suite 5c):** `oblivious-d6-scalar` (`Eff = 3.55e-15`, `Lin vs PD = 1.15e-14`), `oblivious-d6-vl-mc7` (`Eff = 1.78e-15`, `Lin vs PD = 4.88e-15`), and `flattree-vl-mc7` (`Eff = 2.66e-15`, `Lin vs PD = 4.22e-15`), all `0`-ULP `1T == 14T` PASS.

---

## Related Documentation

- [Adversarial Numerical Boundaries](adversarial-numerical-boundaries.md)
- [Reproducibility Manifest](reproducibility-manifest.md)
- [Verification & Differential Oracle Architecture](../developer/architecture/verification-and-oracles.md)
