# Cross-Ecosystem Parity

This report documents ArborSum's measured `--release` numerical and statistical parity for upcoming **`v0.3.0`** / **`#24`** (`v0.3.1`) against live installations of **LightGBM (`4.7.0`)**, **XGBoost (`3.4.1`)**, **CatBoost (`1.2.10`)**, **scikit-learn (`1.10.0`)**, upstream **`shap` (`0.54.1`)**, **ONNX Runtime (`1.32.0`)**, **`lleaves` (`1.3.0`)**, **Treelite (`4.8.1`) / `tl2cgen` (`1.0.0`)**, and **YDF (`0.17.0`)**, plus exact mathematical oracles in `arborsum-forest` and `arborsum-shap`.

All measurements below are taken directly from quiet serialized `--release` runs (`scale=standard`, `threads=1T / 14T`, `repeats=3`, `seed=42`) on the reference host:
- **Build & Provenance:** `git 34618f2` (clean, `master`) across all suites (`bench-v02`, `bench-rivals`, and `bench-rivals-ext` `inference`, `real`, and `scale`) · `rustc 1.100.0 (0ef1bc386 2026-11-09)` · `release` (`x86_64-linux`) · SIMD runtime=`[sse4.2, avx2, fma]`
- **Hardware:** `Intel(R) Core(TM) Ultra 9 285H` · `16` online / `14` L3-coherent CPUs (allowed `0-15`) · `30.3 GiB` RAM · `Linux 7.0.0-56-generic` · `governor=powersave` · `smt=off`
- **Python Rival Environment:** `python==3.12.12`, `numpy==2.5.5`, `scipy==1.18.1`, `lightgbm==4.7.0`, `xgboost==3.4.1`, `catboost==1.2.10`, `sklearn==1.10.0`, `shap==0.54.1`, `onnxruntime==1.32.0`, `onnxmltools==1.17.0`, `skl2onnx==1.21.0`, `lleaves==1.3.0`, `llvmlite==0.44.0`, `treelite==4.8.1`, `tl2cgen==1.0.0`, `ydf==0.17.0`
- **R Rival Environment (`bench-r-rivals`, `d1d51f1`):** `R==4.5.2`, `ranger==0.18.0`, `grf==2.6.1`, `jsonlite==2.0.0`, `Matrix==1.7.4` (live quiet `--release` run, `threads=1T / 14T`, `repeats=3`, `seed=42`).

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

### 1.2 100,000-Row Multi-Engine Serving Parity (`bench-rivals-ext` Suite 1, `34618f2`)

Scoring `100,000` validation rows on identical imported LightGBM `.txt` and XGBoost `.json` ensembles across all serving rivals (`0`-ULP `1T == 14T` verified on ArborSum):

| Source | Engine | 1T (ms) | 14T (ms) | 14T (Mrows/s) | Max Abs Diff | Parity |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| `lightgbm` | `arborsum` | **26.90** | **2.78** | **35.938** | `0.00e0` | PASS |
| `lightgbm` | `lightgbm` (reference `.txt`) | 323.63 | 34.34 | 2.912 | `0.00e0` | PASS |
| `lightgbm` | `lleaves` (LLVM JIT `f64`) | 79.31 | 16.87 | 5.926 | `8.88e-15` | PASS |
| `lightgbm` | `ydf-quickscorer` | 44.70 | 14.05 | 7.115 | `4.18e-6` | PASS |
| `lightgbm` | `treelite-tl2cgen` | 145.13 | 23.25 | 4.301 | `0.00e0` | PASS |
| `lightgbm` | `onnxruntime` (`f32`) | 204.60 | 40.62 | 2.462 | `4.18e-6` | PASS |
| `lightgbm` | `treelite-gtil` | 372.71 | 52.11 | 1.919 | `0.00e0` | PASS |
| `xgboost` | `arborsum` | **26.73** | **3.22** | **31.104** | `5.65e-6` | PASS |
| `xgboost` | `xgboost-inplace` (reference `.json`) | 56.65 | 6.06 | 16.509 | `0.00e0` | PASS |
| `xgboost` | `treelite-tl2cgen` | 151.42 | 14.03 | 7.128 | `4.77e-6` | PASS |
| `xgboost` | `ydf-quickscorer` | 43.12 | 14.31 | 6.989 | `0.00e0` | PASS |
| `xgboost` | `onnxruntime` (`f32`) | 200.20 | 39.94 | 2.503 | `6.68e-6` | PASS |
| `xgboost` | `treelite-gtil` | 369.11 | 44.49 | 2.247 | `4.77e-6` | PASS |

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

### 2.2 Real-World Public Datasets (`bench-rivals-ext` Suite 2, `34618f2`)

| Dataset | Task | Engine | Metric | Value | Secondary | Train 14T (ms) | Pred 14T (ms) |
| :--- | :--- | :--- | :--- | ---: | :--- | ---: | ---: |
| `california_housing` | `cal-l2` | `arborsum` (`det=true`) | `rmse` | `0.46882` | — | **44.39** | 0.468 |
| `california_housing` | `cal-l2` | `lightgbm` / `xgboost` / `catboost` | `rmse` | `0.47312` / `0.46798` / `0.50499` | — | 348.11 / 59.42 / 101.13 | 3.319 / **0.392** / 1.420 |
| `california_housing` | `cal-huber` | `arborsum` (`det=true`) | `huber(1.0)` | `0.10318` | `mae=0.31905` | **44.45** | **0.514** |
| `california_housing` | `cal-huber` | `lightgbm` / `xgboost` / `catboost` | `huber(1.0)` | `0.10133` / `0.11876` / `0.14034` | `mae=0.31567` / `0.34844` / `0.38164` | 359.76 / 60.49 / 86.54 | 2.783 / 0.766 / 1.493 |
| `california_housing` | `cal-quantile90` | `arborsum` (`det=true`) | `pinball(0.9)` | `0.09388` | — | **43.54** | 0.592 |
| `california_housing` | `cal-quantile90` | `lightgbm` / `xgboost` / `catboost` | `pinball(0.9)` | `0.09310` / `0.11297` / `0.10758` | — | 332.23 / 74.71 / 125.29 | 2.275 / **0.318** / 0.871 |
| `covtype` (`465k×54, K=7, 25r`) | `covtype-mc` | **`arborsum-oblivious-vl-det`** | `multiclass_logloss` | **`0.71397`** | `top1_acc=0.71614` | **590.09** | **1.177** (`98.76 M/s`) |
| `covtype` (`465k×54, K=7, 25r`) | `covtype-mc` | **`arborsum-oblivious-vl-nondet`** | `multiclass_logloss` | **`0.71397`** | `top1_acc=0.71614` | **702.91** | **1.116** (`104.15 M/s`) |
| `covtype` (`465k×54, K=7, 25r`) | `covtype-mc` | `catboost` (symmetric `d=6`) | `multiclass_logloss` | `0.71277` | `top1_acc=0.71883` | 1,013.36 | 13.960 (`8.32 M/s`) |
| `covtype` (`465k×54, K=7, 25r`) | `covtype-mc` | **`arborsum-nondet` / `det`** (LeafWise) | `multiclass_logloss` | `0.59105` / `0.59105` | `top1_acc=0.76739` | **1,470.83 / 1,554.65** | **7.035 / 6.949** |
| `covtype` (`465k×54, K=7, 25r`) | `covtype-mc` | `lightgbm` / `xgboost` (LeafWise) | `multiclass_logloss` | `0.52732` / `0.59121` | `top1_acc=0.78064` / `0.76689` | 1,824.10 / 3,731.18 | 36.146 / 12.245 |

**Flagship Covertype `mc-7` Parity & `#24` Speedups:**
- **Oblivious Vector-Leaf:** ArborSum's `Oblivious(6)` `VectorLeaf` matches CatBoost's symmetric depth-6 logloss within `+0.17%` (`0.71397` vs `0.71277`) with exact `0`-ULP `det == nondet` identity, while beating CatBoost on `1T` train (`2,814.5` / `2,946.9` vs `5,192.1 ms`), `14T` train (`590.1 ms` det = **`1.72×`** / `702.9 ms` nondet vs `1,013.4 ms`), and `14T` inference (`98.76–104.15 Mrows/s`, **`11.9×–12.5×`** vs CatBoost `8.32 Mrows/s`).
- **LeafWise:** ArborSum LeafWise (`1,470.8 ms` `nondet` / `1,554.7 ms` `det`, `0`-ULP parity) beats both LightGBM (`1,824.1 ms`, `1.24×`) and XGBoost (`3,731.2 ms`, `2.54×`) while predicting `5.2×` faster than LightGBM (`16.7 Mrows/s` vs `3.21 Mrows/s`).

---

## 3. Forest Ensembles Parity vs scikit-learn & `v0.3` Substrates

### 3.1 Exact Single-Tree CART Parity vs scikit-learn (`bench-rivals` Suite 2a, `34618f2`)

| Case | Max Abs Diff | Tol | Parity | Arbor Fit 1T (ms) | sklearn Fit 1T (ms) | Arbor Pred 1T (ms) | sklearn Pred 1T (ms) |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `cart-reg-exact` | `5.33e-15` | `1e-10` | PASS | **1.727** | 4.103 | **0.003** | 0.065 |
| `cart-clf-exact-gini` | `1.11e-16` | `1e-10` | PASS | **1.927** | 5.514 | **0.005** | 0.060 |
| `cart-clf-exact-entropy-ln` | `1.11e-16` | `1e-10` | PASS | **1.657** | 7.103 | **0.005** | 0.062 |

### 3.2 Forest Ensembles vs scikit-learn (`bench-rivals` Suite 2b & California Housing, `34618f2`)

| Case | Engine | Metric | Value | Train 1T (ms) | Train 14T (ms) | Pred 1T (ms) | Pred 14T (ms) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `rf-reg` | `arborsum-hist` / `arborsum-exact` | `rmse` | `0.76464` / `0.77016` | 117.11 / 164.63 | 19.48 / **19.27** | **0.992** / 0.995 | 0.988 / **0.915** |
| `rf-reg` | `sklearn` | `rmse` | `0.77637` | 509.36 | 69.84 | 10.529 | 13.849 |
| `rf-clf` | `arborsum-hist` / `arborsum-exact` | `accuracy` | `0.76250` / **`0.76300`** | **261.08** / 284.02 | **33.01** / 33.82 | **1.121** / 1.185 | 1.031 / **0.899** |
| `rf-clf` | `sklearn` | `accuracy` | `0.76200` | 656.88 | 103.42 | 13.572 | 23.594 |
| `et-reg` (`v0.3` Exact) | `arborsum-exact` / `arborsum-hist` | `rmse` | **`1.01574`** / `1.02015` | 82.43 / **50.19** | 11.57 / **7.91** | **1.009** / 1.078 | **0.666** / 0.676 |
| `et-reg` | `sklearn` | `rmse` | `1.04817` | 132.61 | 42.73 | 7.688 | 13.514 |
| `et-clf` (`v0.3` Exact) | `arborsum-exact` / `arborsum-hist` | `accuracy` | `0.67550` / **`0.67750`** | 98.09 / **76.49** | 16.57 / **13.15** | 1.253 / **1.224** | **0.905** / 1.005 |
| `et-clf` | `sklearn` | `accuracy` | `0.67500` | 143.82 | 72.97 | 7.968 | 24.246 |
| `isolation-forest` | `arborsum` / `sklearn` | `roc_auc` | `1.00000` / `1.00000` | **4.80** / 41.37 | **1.74** / 96.61 | **2.987** / 12.637 | **0.662** / 12.637 |
| `cal-rf` (`100t, d=12`) | `arborsum-hist` / `arborsum-exact` / `sklearn` | `rmse` | **`0.51505`** / `0.52166` / `0.52000` | **208.74** / 377.44 / 1,012.02 | **25.87** / 40.63 / 133.13 | 4.073 / **4.038** / 27.368 | **2.849** / 3.106 / 23.311 |

- **Exact ExtraTrees (`v0.3`) Verdict:** `arborsum-exact` achieves **`1.01574`** RMSE on `et-reg` — beating both `arborsum-hist` (`1.02015`) and `sklearn` (`1.04817`) while training `3.69×` faster (`11.57 ms` vs `42.73 ms`) and predicting `20.3×` faster (`0.666 ms` vs `13.514 ms`) at `14T`.
- **`v0.3` Forest Substrate Oracles:** `HistogramCustomForestBuilder` + `NodeRelabeler`, `SamplingStrategy::{Clustered, Stratified, Bootstrap, Subsample}` + `TreeGroupProvenance` (`paired_group_size`), and `SparseKernelWeights::weighted_quantiles_into` all pass independent scalar/dense oracle verification and `0`-ULP `1T == 14T` determinism in `bench-v02` Suites `4f`–`4g` and `cargo test --workspace`.

### 3.3 R `ranger` (`0.18.0`) & R `grf` (`2.6.1`) Live Parity & Speed (`bench-r-rivals`, `d1d51f1`)

| Tier (`N×P, T`) | Case | Engine | Metric | Test | OOB | Delta vs Rival | Train 1T / 14T (ms) | 1T / 14T vs Rival | Pred 1T / 14T (ms) |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `8k×16, 64t` | `rf-reg` | `arborsum-hist` / `exact` | `rmse` | **`0.79570`** / `0.82547` | `0.8080` / `0.8228` | `-1.54%` / `+2.15%` | `137.6/24.1` · `182.6/26.2` | `3.81×/3.33×` · `2.87×/3.06×` | `0.99/0.82` · `1.01/0.82` |
| `8k×16, 64t` | `rf-reg` | `ranger` | `rmse` | `0.80813` | `0.8216` | — | `524.2 / 80.2` | — | `16.34 / 6.91` |
| `8k×16, 64t` | `et-reg` (`v0.3`) | `arborsum-exact` / `hist` | `rmse` | **`1.12772`** / `1.15432` | **`1.1174`** / `1.1466` | **`-0.83%`** / `+1.51%` | `92.0/18.0` · `73.3/16.6` | **`4.12×/10.43×`** · `5.18×/11.31×` | `1.08/0.79` · `1.01/0.81` |
| `8k×16, 64t` | `et-reg` | `ranger` | `rmse` | `1.13713` | `1.1320` | — | `379.3 / 187.6` | — | `14.63 / 6.17` |
| `50k×20, 64t` | `rf-reg` | `arborsum-exact` / `hist` | `rmse` | **`0.84780`** / `0.86481` | **`0.8843`** / `0.8967` | **`-6.35%`** / `-4.48%` | `1123/131.7` · `479/56.9` | `4.21×/4.86×` · **`9.86×/11.24×`** | `2.55/0.88` · `2.50/1.26` |
| `50k×20, 64t` | `rf-reg` | `ranger` | `rmse` | `0.90533` | `0.9417` | — | `4727.9 / 639.7` | — | `40.33 / 17.44` |
| `50k×20, 64t` | `et-reg` (`v0.3`) | `arborsum-exact` / `hist` | `rmse` | **`1.22574`** / `1.25387` | **`1.2587`** / `1.2924` | **`-1.54%`** / `+0.72%` | `573.6/72.8` · `357.9/48.5` | **`5.23×/23.49×`** · `8.39×/35.23×` | `2.44/0.73` · `2.47/0.71` |
| `50k×20, 64t` | `et-reg` | `ranger` | `rmse` | `1.24486` | `1.2745` | — | `3001.4 / 1710.0` | — | `37.14 / 17.17` |
| `50k×20, 64t` | `rf-clf` / `et-clf` | `arborsum-hist` / `exact` | `acc` | `0.7686/0.7678` · `0.6738/0.6692` | — | `+1.26%/+1.16%` · `-0.18%/-0.86%` | `114/216` · `74.3/103.3` (`14T`) | `5.97×/3.15×` · `25.1×/18.0×` | `1.15/1.05` · `1.02/1.51` (`14T`) |
| `8k×16, 200t` | `honest-rf` | `arborsum-hist` / `exact` | `oob R²` | `0.8425 / 0.8446` (`rmse`) | **`0.91542`** / `0.91375` | `grf 0.91543` | `324/61.1` · `311/36.6` | `3.00×/3.11×` · **`3.12×/5.19×`** | `4.48/3.37` · **`4.50/2.97`** |
| `8k×16, 200t` | `honest-rf` | `grf` | `oob R²` | `0.83524` (`rmse`) | `0.91543` | — | `971.3 / 190.1` | — | `86.01 / 47.22` |
| `1k×8k` | `kernel-weights` | `arborsum-exact` / `hist` | `CSR` | `RowSum 0.00e0` | `W*y 7.99e-15` | `grf 6.44e-15 / 2.49e-14` | **`38.7/15.2`** · `39.9/15.7` | **`2.06×/4.17×`** · `1.99×/4.05×` | `65.7 / 63.8 kQ/s` (`grf 15.8`) |

- **R `ranger` ExtraTrees Gap Reversed:** Adding `SplitStrategy::Exact` (`O(m)` min/max random cutpoints without sorting) in `v0.3` completely eliminates the previous `Histogram` ExtraTrees RMSE gap (`+1.51%` on `8k`, `+0.72%` on `50k`) and **beats R `ranger` RMSE on both tiers (`-0.83%` on `8k`, `-1.54%` on `50k`)** while training **`10.4×–23.5×` faster** at `14T` and predicting **`7.8×–23.7×` faster**.
- **R `grf` Honest & Kernel Weights Parity:** `arborsum-honest-hist` matches `grf` OOB $R^2$ to 5 significant digits (`0.91542` vs `0.91543`); `arborsum-honest-exact` trains **`5.19×` faster** (`36.6` vs `190.1 ms`), predicts **`15.9×` faster** (`2.97` vs `47.22 ms`), and extracts `SparseKernelWeights` **`4.17×` faster** (`65.7` vs `15.8 kQ/s`) with exact `0.00e0` row-sum conservation.

---

## 4. Exact TreeSHAP, Interactions & Oblivious/Vector-Leaf Parity

### 4.1 Synthetic & Multi-Output Oblivious SHAP vs `shap` C++, LightGBM, XGBoost & CatBoost (`bench-rivals` Suite 3, `34618f2`)

| Model | Mode | Rival | Max Abs Diff | Tol | Parity | Arbor 1T (ms) | Arbor 14T (ms) | Rival 1T (ms) | Rival 14T (ms) | Note |
| :--- | :--- | :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :--- |
| `lightgbm` | `linear-treeshap` | `shap-cpp` | `1.15e-14` | `1e-10` | PASS | **3.933** | **0.440** | 6.776 | — | `-27.3%` 1T / `-27.5%` 14T; **`1.72×` vs `shap-cpp`** (1T C++) |
| `lightgbm` | `linear-treeshap` | `lightgbm-pred-contrib` | `1.15e-14` | `1e-10` | PASS | **3.933** | **0.440** | 29.744 | 7.907 | exact imported `.txt` (**`18.0×` 14T**) |
| `lightgbm` | `path-dependent` | `shap-cpp` | `1.11e-14` | `1e-10` | PASS | 7.494 | **0.795** | 6.776 | — | $O(T L D^2)$ |
| `lightgbm` | `interventional` | `shap-cpp` | `8.11e-8` | `1e-5` | PASS | **10.113** | **1.228** | 205.799 | — | `bg=64`, eff=`4.44e-15`; **`10.0×` 1T / `12.9×` 14T** (`20.3×` / **`167.6×`** vs `shap-cpp`) |
| `lightgbm` | `interactions` | `shap-cpp` | `1.11e-14` | `1e-10` | PASS | **23.648** | **2.808** | 258.337 | — | $P \times P$ symmetric + bias (**`10.9×` 1T**) |
| `xgboost` | `linear-treeshap` | `shap-cpp` | `1.40e-6` | `1e-4` | PASS | **3.947** (`5.628` e2e) | **0.584** (`0.827` e2e) | 20.033 | — | cover calib `1.681`/`0.243 ms` (**`3.05×` / `2.22×`**); XGB `f32` |
| `xgboost` | `linear-treeshap` | `xgboost-pred-contribs` | `1.40e-6` | `1e-4` | PASS | **3.947** (`5.628` e2e) | **0.584** (`0.827` e2e) | 9.214 | 1.042 | pure explain & e2e beat XGB `pred_contribs` |
| `xgboost` | `interactions` | `shap-cpp` / `xgb` | `3.80e-6` | `1e-4` | PASS | **24.483** (`26.164` e2e) | **3.194** (`3.437` e2e) | 27.757 / 26.845 | — / 13.744 | XGB `f32` thresholds/outputs |
| **`arborsum-oblivious-vl-mc4`** | `linear-treeshap` | `catboost-shap-values` | **`7.55e-15`** | `1e-10` | PASS | **12.416** | **1.894** | 154.590 | 40.979 | `K=4, d=6, T=50`; native `ObliviousLeafStat` (`0` calib); **`12.5×` 1T / `21.6×` 14T vs CB** |
| **`arborsum-oblivious-vl-mc4`** | `linear-treeshap` | `shap-cpp-catboost` | **`7.55e-15`** | `1e-10` | PASS | **12.416** | **1.894** | 42.946 | — | `lin_vs_pd=7.55e-15`, `eff=2.22e-15`; **`3.46×` 1T vs `shap` C++** |

### 4.2 Real-Dataset California Housing TreeSHAP (`bench-rivals-ext` Suite 2a, `34618f2`)

| Model | Mode | Rival | Max Abs Diff | Tol | Parity | Arbor 1T (ms) | Arbor 14T (ms) | Rival 1T (ms) | Rival 14T (ms) |
| :--- | :--- | :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `lightgbm` | `linear-treeshap` | `shap-cpp` / `lgb-pred-contrib` | `5.55e-15` | `1e-10` | PASS | **7.242** | **0.912** | 11.292 / 53.800 | — / 13.205 |
| `lightgbm` | `path-dependent` | `shap-cpp` | `7.11e-15` | `1e-10` | PASS | 15.984 | **1.741** | 11.292 | — |
| `xgboost` | `linear-treeshap` | `shap-cpp` / `xgb-pred-contribs` | `1.56e-6` | `1e-4` | PASS | **7.276** | **0.904** | 37.923 / 19.260 | — / 5.942 |

### 4.3 Authoritative $2^p$ Brute-Force & Deep-Tree Oracles (`arborsum-shap`, `bench-v02` Suite 5)
- **Exact $O(2^p)$ Coalition Oracles:** Both `PathDependent` and `Linear` (as well as `Interventional` and pairwise `explain_interactions_block_into`) match exact $2^p$ Shapley enumeration to `< 1e-12` across scalar `FlatTree`, vector-leaf `FlatTree`, and scalar/vector-leaf `ObliviousTree` (including empty symmetric cells, repeated-feature paths, categorical bitsets, and `NaN` routing).
- **Deep `d > 64` Dynamic LinearSHAP (`bench-v02` Suite 5b):** Verified at `depth = 72` (`Eff Err = 1.39e-16`, `0`-ULP PASS) and `depth = 96` (`Eff Err = 2.22e-16`, `0`-ULP PASS).
- **Vector-Leaf & Oblivious SHAP (`bench-v02` Suite 5c):** `oblivious-d6-scalar` (`Eff = 3.55e-15`, `Lin vs PD = 1.15e-14`), `oblivious-d6-vl-mc7` (`Eff = 1.78e-15`, `Lin vs PD = 4.88e-15`), and `flattree-vl-mc7` (`Eff = 2.66e-15`, `Lin vs PD = 4.22e-15`), all `0`-ULP `1T == 14T` PASS.

---

## Related Documentation

- [Adversarial Numerical Boundaries](adversarial-numerical-boundaries.md)
- [Reproducibility Manifest](reproducibility-manifest.md)
- [Verification & Differential Oracle Architecture](../developer/architecture/verification-and-oracles.md)
