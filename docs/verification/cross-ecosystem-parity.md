# Cross-Ecosystem Parity

This report documents ArborSum's measured `--release` numerical and statistical parity for upcoming **`v0.3.0`** against live installations of **LightGBM (`4.7.0`)**, **XGBoost (`3.4.1`)**, **CatBoost (`1.2.10`)**, **scikit-learn (`1.10.0`)**, upstream **`shap` (`0.54.1`)**, **ONNX Runtime (`1.32.0`)**, **`lleaves` (`1.3.0`)**, **Treelite (`4.8.1`) / `tl2cgen` (`1.0.0`)**, and **YDF (`0.17.0`)**, plus exact mathematical oracles in `arborsum-forest` and `arborsum-shap`.

All measurements below are taken directly from quiet serialized `--release` runs (`scale=standard`, `threads=1T / 14T`, `repeats=3`, `seed=42`) on the reference host:
- **Build & Provenance:** `git a5b4c10` (clean, `master`) for `bench-v02`, `bench-rivals`, and `bench-rivals-ext --suite real`; `git b8acc3d` (clean, `master`) for unchanged `bench-rivals-ext` `inference` and `large-scale` suites · `rustc 1.100.0 (0ef1bc386 2026-11-09)` · `release` (`x86_64-linux`) · SIMD runtime=`[sse4.2, avx2, fma]`
- **Hardware:** `Intel(R) Core(TM) Ultra 9 285H` · `16` online / `14` L3-coherent CPUs (allowed `0-15`) · `30.3 GiB` RAM · `Linux 7.0.0-56-generic` · `governor=powersave` · `smt=off`
- **Python Rival Environment:** `python==3.12.12`, `numpy==2.5.5`, `scipy==1.18.1`, `lightgbm==4.7.0`, `xgboost==3.4.1`, `catboost==1.2.10`, `sklearn==1.10.0`, `shap==0.54.1`, `onnxruntime==1.32.0`, `onnxmltools==1.17.0`, `skl2onnx==1.21.0`, `lleaves==1.3.0`, `llvmlite==0.44.0`, `treelite==4.8.1`, `tl2cgen==1.0.0`, `ydf==0.17.0`
- **Optional R Rivals (`bench-r-rivals`):** `Rscript` was detected on the host, but R packages `ranger` and `grf` were not installed in host `.libPaths()` during this rerun (`ranger=FALSE, grf=FALSE`), so optional R forest comparisons were skipped (recorded in `bench-rivals` header and `bench-r-rivals` output).

---

## 1. Imported-Model Exact Inference Parity

### 1.1 Imported LightGBM `.txt` & XGBoost `.json` Parity (`bench-rivals` Suite 1b, `a5b4c10`)

Every row trains a real model in LightGBM or XGBoost, imports the native `.txt`/`.json` artifact into ArborSum's `TreeEnsemble`, and compares raw margins and post-transformed predictions against the source engine on held-out validation rows:

- **LightGBM `.txt` gate:** `max_abs_diff <= 1e-12` (both engines accumulate in `f64`).
- **XGBoost `.json` gate:** `max_abs_diff <= 1e-5` (XGBoost accumulates predictions in `f32`, while ArborSum accumulates in `f64`).

| Task | Source | Trees | Max Diff Raw | Max Diff Post | Tol | Parity | Arbor 1T (ms) | Rival 1T (ms) | Arbor 14T (ms) | Rival 14T (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `l2` | `lightgbm` | 50 | `0.00e0` | `0.00e0` | `1e-12` | PASS | 0.643 | 7.965 | 0.238 | 1.582 |
| `l2` | `xgboost` | 50 | `2.87e-6` | `2.87e-6` | `1e-5` | PASS | 0.626 | 1.198 | 0.243 | 0.475 |
| `binary` | `lightgbm` | 50 | `0.00e0` | `1.11e-16` | `1e-12` | PASS | 0.678 | 6.001 | 0.248 | 1.360 |
| `binary` | `xgboost` | 50 | `1.59e-6` | `1.27e-7` | `1e-5` | PASS | 0.669 | 1.206 | 0.249 | 20.809 |
| `multiclass-softmax` | `lightgbm` | 80 | `0.00e0` | `0.00e0` | `1e-12` | PASS | 1.173 | 8.103 | 0.353 | 1.931 |
| `multiclass-softmax` | `xgboost` | 80 | `4.54e-7` | `1.27e-7` | `1e-5` | PASS | 1.198 | 1.896 | 0.345 | 0.657 |
| `multiclass-ova` | `lightgbm` | 80 | `0.00e0` | `1.11e-16` | `1e-12` | PASS | 1.183 | 8.558 | 0.344 | 1.794 |
| `poisson` | `lightgbm` | 50 | `0.00e0` | `0.00e0` | `1e-12` | PASS | 0.652 | 6.800 | 0.230 | 1.259 |

### 1.2 100,000-Row Multi-Engine Serving Parity (`bench-rivals-ext` Suite 1, `b8acc3d`)

Scoring `100,000` validation rows on identical imported LightGBM `.txt` and XGBoost `.json` ensembles across all serving rivals (`0`-ULP `1T == 14T` verified on ArborSum):

| Source | Engine | 1T (ms) | 14T (ms) | 14T (Mrows/s) | Max Abs Diff | Parity |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| `lightgbm` | `arborsum` | **31.33** | **3.70** | **27.006** | `0.00e0` | PASS |
| `lightgbm` | `lightgbm` (reference `.txt`) | 322.57 | 46.82 | 2.136 | `0.00e0` | PASS |
| `lightgbm` | `lleaves` (LLVM JIT `f64`) | 83.72 | 16.89 | 5.921 | `8.88e-15` | PASS |
| `lightgbm` | `ydf-quickscorer` | 39.06 | 15.02 | 6.657 | `4.18e-6` | PASS |
| `lightgbm` | `treelite-tl2cgen` | 145.01 | 25.15 | 3.977 | `0.00e0` | PASS |
| `lightgbm` | `onnxruntime` (`f32`) | 204.49 | 49.39 | 2.025 | `4.18e-6` | PASS |
| `lightgbm` | `treelite-gtil` | 379.99 | 49.48 | 2.021 | `0.00e0` | PASS |
| `xgboost` | `arborsum` | **31.36** | **3.96** | **25.224** | `5.65e-6` | PASS |
| `xgboost` | `xgboost-inplace` (reference `.json`) | 55.88 | 11.53 | 8.671 | `0.00e0` | PASS |
| `xgboost` | `treelite-tl2cgen` | 146.11 | 14.40 | 6.945 | `4.77e-6` | PASS |
| `xgboost` | `ydf-quickscorer` | 45.27 | 14.46 | 6.916 | `0.00e0` | PASS |
| `xgboost` | `onnxruntime` (`f32`) | 200.45 | 48.90 | 2.045 | `6.68e-6` | PASS |
| `xgboost` | `treelite-gtil` | 373.00 | 55.49 | 1.802 | `4.77e-6` | PASS |

### 1.3 Native `.arbor` v3 & RFC-8259 JSON v3 Bit-Exactness
Native `.arbor` v3 binary (`ARBOR_FORMAT_VERSION = 3`, `GBDT_SECTION_VERSION = 3`) and strict pure-Rust RFC-8259 JSON v3 (`TREE_ENSEMBLE_JSON_VERSION = 3`, `GBDT_MODEL_JSON_VERSION = 3`) round-trip scalar `FlatTree`, vector-leaf `FlatTree`, and scalar/vector-leaf `ObliviousTree` models with **`0`-ULP bit-exact parity** while preserving full backward-compatible decode of `v1` and `v2` payloads.

---

## 2. GBDT Convergence Parity Across 16 Objectives, Modes & Real Datasets

### 2.1 Synthetic Cross-Ecosystem Suite (`bench-rivals` Suite 1a, `a5b4c10`)

Every task trains independently on shared deterministic splits (`1T` and `14T`, `repeats=3`, `seed=42`). All ArborSum runs pass `0`-ULP `1T == 14T` verification under `deterministic = true`.

| Task | Metric | ArborSum | LightGBM | XGBoost | CatBoost | Notes |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `l2` | `rmse` | `0.32981` | `0.32664` (`-0.96%`) | `0.32620` (`-1.10%`) | `0.27028` (`-18.05%`) | ArborSum `#1` `1T`/`14T` train & `14T` pred |
| `binary` | `binary_logloss` | `0.12683` | `0.12927` (`+1.92%`) | `0.12784` (`+0.80%`) | `0.12246` (`-3.45%`) | ArborSum beats LGB & XGB loss and speed |
| `multiclass-softmax` | `multiclass_logloss` | `0.68054` | `0.57866` (`-14.97%`) | `0.68134` (`+0.12%`) | `0.62318` (`-8.43%`) | Matches XGB (`+0.12%`) |
| `multiclass-ova` | `multiclass_ova_logloss` | `1.10571` | `1.10535` (`-0.03%`) | — | `1.20329` (`+8.82%`) | Matches LGB within `-0.03%` |
| `huber` | `huber(1.0)` | `0.25621` | `0.25394` (`-0.89%`) | `0.36205` (`+41.31%`) | `1.11507` (`+335.21%`) | XGB uses pseudo-Huber |
| `quantile` | `pinball(0.7)` | `0.15757` | `0.16150` (`+2.49%`) | `0.24661` (`+56.51%`) | `0.09872` (`-37.35%`) | ArborSum beats LGB & XGB pinball loss |
| `mape` | `mape` | `0.22567` | `0.22021` (`-2.42%`) | — | `0.11458` (`-49.23%`) | Exact weighted-median leaf renewal |
| `poisson` | `poisson_dev` | `0.07622` | `0.23633` (`+210.05%`) | `0.24222` (`+217.79%`) | `0.08331` (`+9.30%`) | ArborSum `#1` deviance |
| `tweedie` | `tweedie_dev(1.5)` | `0.02287` | `0.02235` (`-2.30%`) | `0.02354` (`+2.91%`) | `0.02621` (`+14.58%`) | Beats XGB & CB deviance |
| `lambdarank` | `ndcg@10` | `0.99465` | `0.99540` (`+0.08%`) | `0.99234` (`-0.23%`) | `0.99637` (`+0.17%`) | CB uses YetiRank; ArborSum `#1` `14T` train |
| `xendcg` | `ndcg@10` | `0.99213` | `0.99296` (`+0.08%`) | — | — | Matches LGB within `+0.08%` |
| `rf` | `rmse` | `1.24323` | `1.19098` (`-4.20%`) | `1.15769` (`-6.88%`) | — | `BoostingType::Rf` vs LGB/XGB RF |
| `dart` | `rmse` | `0.48822` | `0.81668` (`+67.28%`) | `0.47215` (`-3.29%`) | — | Beats LGB DART by `40%` RMSE |
| **`gamma` (`v0.3`)** | `gamma_deviance` | **`0.01179`** | `0.01162` (`-1.42%`) | `0.01220` (`+3.48%`) | — | **#1 overall (`1T`/`14T` train & pred)** |
| **`multi-rmse` (`v0.3`)** | `multi_rmse(K=3)` | **`0.66880`** | — | `0.66275` (`-0.90%`) | `0.63644` (`-4.84%`) | Vector-leaf; matches XGB `-0.90%`, `#1` train |
| **`multi-quantile` (`v0.3`)** | `multi_pinball(0.1,0.5,0.9)` | **`0.21742`** | — | — | `0.20419` (`-6.08%`) | Vector-leaf; `#1` train + `5.1×` `14T` pred |
| **`normal-nll` (`v0.3`)** | `normal_nll` | **`0.35710`** | — | — | `0.30531` (`-14.50%`) | Matched oblivious `d=6` VectorLeaf; `#1` `14T` train + `4.9×` pred |

### 2.2 Real-World Public Datasets (`bench-rivals-ext` Suite 2, `a5b4c10`)

| Dataset | Task | Engine | Metric | Value | Secondary | Train 14T (ms) | Pred 14T (ms) |
| :--- | :--- | :--- | :--- | ---: | :--- | ---: | ---: |
| `california_housing` | `cal-l2` | `arborsum` (`det=true`) | `rmse` | `0.46882` | — | **45.87** | **0.458** |
| `california_housing` | `cal-l2` | `lightgbm` / `xgboost` / `catboost` | `rmse` | `0.47312` / `0.46798` / `0.50499` | — | 373.77 / 77.63 / 107.98 | 2.608 / 0.835 / 0.892 |
| `california_housing` | `cal-huber` | `arborsum` (`det=true`) | `huber(1.0)` | `0.10318` | `mae=0.31905` | **48.99** | **0.518** |
| `california_housing` | `cal-huber` | `lightgbm` / `xgboost` / `catboost` | `huber(1.0)` | `0.10133` / `0.11876` / `0.14034` | `mae=0.31567` / `0.34844` / `0.38164` | 399.86 / 73.91 / 93.01 | 2.860 / 0.862 / 1.345 |
| `california_housing` | `cal-quantile90` | `arborsum` (`det=true`) | `pinball(0.9)` | `0.09388` | — | **48.27** | 0.442 |
| `california_housing` | `cal-quantile90` | `lightgbm` / `xgboost` / `catboost` | `pinball(0.9)` | `0.09310` / `0.11297` / `0.10758` | — | 355.82 / 82.21 / 127.50 | 2.231 / 0.310 / 0.598 |
| `covtype` (`465k×54, K=7, 25r`) | `covtype-mc` | **`arborsum-oblivious-vl-nondet`** | `multiclass_logloss` | **`0.71397`** | `top1_acc=0.71614` | **815.91** | **1.432** (`81.17 M/s`) |
| `covtype` (`465k×54, K=7, 25r`) | `covtype-mc` | **`arborsum-oblivious-vl-det`** | `multiclass_logloss` | **`0.71397`** | `top1_acc=0.71614` | **839.40** | **1.541** (`75.39 M/s`) |
| `covtype` (`465k×54, K=7, 25r`) | `covtype-mc` | `catboost` (symmetric `d=6`) | `multiclass_logloss` | `0.71277` | `top1_acc=0.71883` | 1,106.01 | 16.394 (`7.09 M/s`) |
| `covtype` (`465k×54, K=7, 25r`) | `covtype-mc` | `arborsum-det` / `nondet` (LeafWise) | `multiclass_logloss` | `0.59105` / `0.59105` | `top1_acc=0.76739` | 2,378.28 / 2,672.63 | 9.822 / 8.290 |
| `covtype` (`465k×54, K=7, 25r`) | `covtype-mc` | `lightgbm` / `xgboost` (LeafWise) | `multiclass_logloss` | `0.52732` / `0.59121` | `top1_acc=0.78064` / `0.76689` | 2,054.77 / 2,538.99 | 48.150 / 21.933 |

**Flagship Covertype `mc-7` Oblivious Vector-Leaf Parity:** ArborSum's `Oblivious(6)` `VectorLeaf` matches CatBoost's symmetric depth-6 logloss within `+0.17%` (`0.71397` vs `0.71277`) with exact `0`-ULP `det == nondet` identity, while beating CatBoost on `1T` train (`3,036.9` / `3,297.5` vs `5,200.9 ms`), `14T` train (`815.9 ms` nondet / `839.4 ms` det vs `1,106.0 ms`), and `14T` inference (`81.17 Mrows/s`, **`11.45×`** vs CatBoost `7.09 Mrows/s`).

---

## 3. Forest Ensembles Parity vs scikit-learn & `v0.3` Substrates

### 3.1 Exact Single-Tree CART Parity vs scikit-learn (`bench-rivals` Suite 2a, `a5b4c10`)

| Case | Max Abs Diff | Tol | Parity | Arbor Fit 1T (ms) | sklearn Fit 1T (ms) | Arbor Pred 1T (ms) | sklearn Pred 1T (ms) |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `cart-reg-exact` | `5.33e-15` | `1e-10` | PASS | **1.733** | 4.203 | **0.003** | 0.070 |
| `cart-clf-exact-gini` | `1.11e-16` | `1e-10` | PASS | **1.936** | 5.495 | **0.005** | 0.063 |
| `cart-clf-exact-entropy-ln` | `1.11e-16` | `1e-10` | PASS | **1.694** | 7.133 | **0.005** | 0.062 |

### 3.2 Forest Ensembles vs scikit-learn (`bench-rivals` Suite 2b & California Housing, `a5b4c10`)

| Case | Engine | Metric | Value | Train 1T (ms) | Train 14T (ms) | Pred 1T (ms) | Pred 14T (ms) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `rf-reg` | `arborsum-hist` / `arborsum-exact` | `rmse` | `0.76464` / `0.77016` | 117.42 / 162.35 | 20.04 / **18.70** | 1.044 / **1.032** | **0.772** / 0.774 |
| `rf-reg` | `sklearn` | `rmse` | `0.77637` | 513.88 | 70.06 | 8.774 | 13.597 |
| `rf-clf` | `arborsum-hist` / `arborsum-exact` | `accuracy` | `0.76250` / **`0.76300`** | 259.55 / 254.88 | 38.44 / **32.03** | **1.165** / 1.193 | 1.040 / **0.947** |
| `rf-clf` | `sklearn` | `accuracy` | `0.76200` | 661.57 | 116.25 | 8.563 | 23.251 |
| `et-reg` (`v0.3` Exact) | `arborsum-exact` / `arborsum-hist` | `rmse` | **`1.01574`** / `1.02015` | 82.89 / **49.54** | 10.74 / **7.56** | 1.061 / **1.058** | **0.573** / 0.682 |
| `et-reg` | `sklearn` | `rmse` | `1.04817` | 134.96 | 41.37 | 9.922 | 14.081 |
| `et-clf` (`v0.3` Exact) | `arborsum-exact` / `arborsum-hist` | `accuracy` | `0.67550` / **`0.67750`** | 97.72 / **76.41** | 14.18 / **11.63** | 1.269 / **1.243** | **1.086** / 1.156 |
| `et-clf` | `sklearn` | `accuracy` | `0.67500` | 142.70 | 71.70 | 8.198 | 13.760 |
| `isolation-forest` | `arborsum` / `sklearn` | `roc_auc` | `1.00000` / `1.00000` | **4.95** / 41.69 | **1.40** / 82.68 | **2.908** / 15.629 | **0.670** / 13.225 |
| `cal-rf` (`100t, d=12`) | `arborsum-hist` / `arborsum-exact` / `sklearn` | `rmse` | **`0.51505`** / `0.52166` / `0.52000` | **216.63** / 378.21 / 1,038.10 | **29.60** / 39.16 / 126.13 | 4.197 / **4.158** / 27.031 | **2.403** / 3.040 / 23.809 |

- **Exact ExtraTrees (`v0.3`) Verdict:** `arborsum-exact` achieves **`1.01574`** RMSE on `et-reg` — beating both `arborsum-hist` (`1.02015`) and `sklearn` (`1.04817`) while training `3.85×` faster (`10.74 ms` vs `41.37 ms`) and predicting `24.6×` faster (`0.573 ms` vs `14.081 ms`) at `14T`.
- **`v0.3` Forest Substrate Oracles:** `HistogramCustomForestBuilder` + `NodeRelabeler`, `SamplingStrategy::{Clustered, Stratified, Bootstrap, Subsample}` + `TreeGroupProvenance` (`paired_group_size`), and `SparseKernelWeights::weighted_quantiles_into` all pass independent scalar/dense oracle verification and `0`-ULP `1T == 14T` determinism in `bench-v02` Suites `4f`–`4g` and `cargo test --workspace`.

---

## 4. Exact TreeSHAP, Interactions & Oblivious/Vector-Leaf Parity

### 4.1 Synthetic & Multi-Output Oblivious SHAP vs `shap` C++, LightGBM, XGBoost & CatBoost (`bench-rivals` Suite 3, `a5b4c10`)

| Model | Mode | Rival | Max Abs Diff | Tol | Parity | Arbor 1T (ms) | Arbor 14T (ms) | Rival 1T (ms) | Rival 14T (ms) | Note |
| :--- | :--- | :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :--- |
| `lightgbm` | `linear-treeshap` | `shap-cpp` | `1.15e-14` | `1e-10` | PASS | **5.409** | **0.607** | 6.465 | — | `shap` wheel is 1T C++ |
| `lightgbm` | `linear-treeshap` | `lightgbm-pred-contrib` | `1.15e-14` | `1e-10` | PASS | **5.409** | **0.607** | 30.141 | 7.574 | exact imported `.txt` |
| `lightgbm` | `path-dependent` | `shap-cpp` | `1.11e-14` | `1e-10` | PASS | 7.580 | **0.840** | 6.465 | — | $O(T L D^2)$ |
| `lightgbm` | `interventional` | `shap-cpp` | `8.11e-8` | `1e-5` | PASS | **101.504** | **15.830** | 207.247 | — | `bg=64`, ArborSum eff=`1.24e-13`; `shap` C++ uses `f32` |
| `lightgbm` | `interactions` | `shap-cpp` | `1.11e-14` | `1e-10` | PASS | **23.626** | **2.687** | 259.361 | — | $P \times P$ symmetric + bias |
| `xgboost` | `linear-treeshap` | `shap-cpp` | `1.40e-6` | `1e-4` | PASS | 5.715 (`10.836` e2e) | **0.608** (`1.147` e2e) | 2.946 | — | cover calib `5.122`/`0.539 ms`; XGB `f32` |
| `xgboost` | `linear-treeshap` | `xgboost-pred-contribs` | `1.40e-6` | `1e-4` | PASS | **5.715** (`10.836` e2e) | **0.608** (`1.147` e2e) | 9.063 | 2.960 | pure explain vs XGB `pred_contribs` |
| `xgboost` | `interactions` | `shap-cpp` / `xgb` | `3.80e-6` | `1e-4` | PASS | 24.654 (`29.775` e2e) | **3.022** (`3.561` e2e) | 11.731 / 26.701 | — / 8.387 | XGB `f32` thresholds/outputs |
| **`arborsum-oblivious-vl-mc4`** | `linear-treeshap` | `catboost-shap-values` | **`7.55e-15`** | `1e-10` | PASS | **12.433** | **1.744** | 155.701 | 36.135 | `K=4, d=6, T=50`; native `ObliviousLeafStat` (`0` calib); **`12.5×` 1T / `20.7×` 14T vs CB** |
| **`arborsum-oblivious-vl-mc4`** | `linear-treeshap` | `shap-cpp-catboost` | **`7.55e-15`** | `1e-10` | PASS | **12.433** | **1.744** | 37.408 | — | `lin_vs_pd=7.55e-15`, `eff=2.22e-15`; **`3.01×` 1T vs `shap` C++** |

### 4.2 Real-Dataset California Housing TreeSHAP (`bench-rivals-ext` Suite 2a, `a5b4c10`)

| Model | Mode | Rival | Max Abs Diff | Tol | Parity | Arbor 1T (ms) | Arbor 14T (ms) | Rival 1T (ms) | Rival 14T (ms) |
| :--- | :--- | :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `lightgbm` | `linear-treeshap` | `shap-cpp` / `lgb-pred-contrib` | `5.55e-15` | `1e-10` | PASS | **10.671** | **1.210** | 11.348 / 53.551 | — / 13.301 |
| `lightgbm` | `path-dependent` | `shap-cpp` | `7.11e-15` | `1e-10` | PASS | 15.800 | **1.676** | 11.348 | — |
| `xgboost` | `linear-treeshap` | `shap-cpp` / `xgb-pred-contribs` | `1.56e-6` | `1e-4` | PASS | **10.947** | **1.231** | 18.015 / 19.356 | — / 2.285 |

### 4.3 Authoritative $2^p$ Brute-Force & Deep-Tree Oracles (`arborsum-shap`, `bench-v02` Suite 5)
- **Exact $O(2^p)$ Coalition Oracles:** Both `PathDependent` and `Linear` (as well as `Interventional` and pairwise `explain_interactions_block_into`) match exact $2^p$ Shapley enumeration to `< 1e-12` across scalar `FlatTree`, vector-leaf `FlatTree`, and scalar/vector-leaf `ObliviousTree` (including empty symmetric cells, repeated-feature paths, categorical bitsets, and `NaN` routing).
- **Deep `d > 64` Dynamic LinearSHAP (`bench-v02` Suite 5b):** Verified at `depth = 72` (`Eff Err = 1.39e-16`, `0`-ULP PASS) and `depth = 96` (`Eff Err = 2.22e-16`, `0`-ULP PASS).
- **Vector-Leaf & Oblivious SHAP (`bench-v02` Suite 5c):** `oblivious-d6-scalar` (`Eff = 3.55e-15`, `Lin vs PD = 1.15e-14`), `oblivious-d6-vl-mc7` (`Eff = 1.78e-15`, `Lin vs PD = 4.88e-15`), and `flattree-vl-mc7` (`Eff = 2.66e-15`, `Lin vs PD = 4.22e-15`), all `0`-ULP `1T == 14T` PASS.

---

## Related Documentation

- [Adversarial Numerical Boundaries](adversarial-numerical-boundaries.md)
- [Reproducibility Manifest](reproducibility-manifest.md)
- [Verification & Differential Oracle Architecture](../developer/architecture/verification-and-oracles.md)
