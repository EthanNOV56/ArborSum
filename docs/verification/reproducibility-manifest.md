# Reproducibility Manifest & Verified Benchmarks

This manifest records the exact measured `--release` benchmark results for ArborSum `v0.1.0` alongside the reference testbed topology, live C++ oracle methodology, and exact commands to reproduce every table.

---

## 1. Reference Testbed & Measurement Protocol

All measured M5 and M6 tables below were captured on the same Linux `x86_64` host under `--release` (`opt-level = 3`, `lto = "thin"`, `codegen-units = 1`):

- **ArborSum version:** `0.1.0` (Rust 2024, AVX2 enabled at runtime)
- **Host CPU Topology:** 16 online logical CPUs (`0-15`), 14 L3-coherent ring CPUs (`0-13`, `default_threads = 14`), 2 off-ring low-power CPUs (`14-15`)
- **Pinned Measurement Profiles:**
  - **6-thread homogeneous P-core (`6T`):** `taskset -c 0-5` (`--threads 6 --pin-cpus 0-5`) with `perf stat -x, --no-scale` hardware counters (`cycles`, `instructions`, `IPC`, `L1d`, `LLC`, `branch-misses`).
  - **14-thread L3-coherent hybrid (`14T`):** `taskset -c 0-13` (`--threads 14 --pin-cpus 0-13`), matching `CpuTopology::default_num_threads()`.
- **Repeats & Determinism:** 3 repeats (median reported), `seed = 42`, `deterministic = true` on ArborSum and LightGBM.
- **Reference C++ Oracles:** Release builds of upstream LightGBM v4 (`lightgbm`) and XGBoost v3.5.0 (`xgb_oracle`), discovered via `PATH` or `ARBORSUM_LIGHTGBM_BIN` / `ARBORSUM_XGBOOST_BIN`.

---

## 2. Measured M6 Training & Micro-Kernel Sprint (`bench-m6`, Suite 3)

### 2.1 End-to-End Training & Prediction vs LightGBM & XGBoost (`scale = standard`)

#### 6 Threads Pinned to P-Cores (`0-5`) with Hardware IPC

| Workload | Engine | Quant (ms) | Boost (ms) | Total (ms) | Pred (ms) | Validation Metric | Storage (KiB) | Bundles | 1T == NT | IPC |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | :---: | ---: |
| `wide-sparse-efb` | `arborsum-unbundled` | 41.77 | 1,549.80 | **1,591.57** | 5.60 | `rmse=1.8605 (r2=0.3727)` | 1,120.9 | 0 | yes | 2.87 |
| `wide-sparse-efb` | `arborsum-efb-lossless` | 52.09 | 1,742.60 | 1,794.69 | 7.15 | `rmse=1.8605 (r2=0.3727)` | 1,244.2 | 20 | yes | 2.85 |
| `wide-sparse-efb` | `arborsum-efb-lossy` | 52.60 | 1,745.87 | 1,798.47 | 6.91 | `rmse=1.8272 (r2=0.3949)` | 1,244.6 | 48 | yes | 2.85 |
| `wide-sparse-efb` | `lightgbm-col` | — | — | 1,354.26 | 49.44 | `rmse=1.8327 (r2=0.3913)` | — | — | — | 1.88 |
| `wide-sparse-efb` | `xgboost-lossguide` | — | — | 1,929.58 | 4.82 | `rmse=1.8315 (r2=0.3921)` | — | — | — | 2.18 |
| `dense-u4-lowcard` | `arborsum-auto` | 15.97 | 121.02 | **136.99** | 1.99 | `rmse=0.8724 (r2=0.6647)` | 625.0 | 0 | yes | 2.63 |
| `dense-u4-lowcard` | `lightgbm-col` | — | — | 292.55 | 43.56 | `rmse=0.8743 (r2=0.6633)` | — | — | — | 2.09 |
| `dense-u4-lowcard` | `xgboost-lossguide` | — | — | 273.17 | 1.72 | `rmse=0.8724 (r2=0.6647)` | — | — | — | 2.27 |
| `dense-regression` | `arborsum-auto` | 40.96 | 319.54 | **360.50** | 2.29 | `rmse=2.7027 (r2=0.7465)` | 2,187.5 | 0 | yes | **4.44** |
| `dense-regression` | `lightgbm-col` | — | — | 380.47 | 46.60 | `rmse=2.8446 (r2=0.7191)` | — | — | — | 2.13 |
| `dense-regression` | `xgboost-lossguide` | — | — | 459.81 | 1.73 | `rmse=2.5635 (r2=0.7719)` | — | — | — | 2.71 |
| `multiclass-k4` | `arborsum-auto` | 12.37 | 543.21 | **555.58** | 4.94 | `multi_logloss=0.6424 (acc=0.7470)` | 562.5 | 0 | yes | 3.42 |
| `multiclass-k4` | `lightgbm-col` | — | — | 518.41 | 47.72 | `multi_logloss=0.6341 (acc=0.7440)` | — | — | — | 1.96 |
| `multiclass-k4` | `xgboost-lossguide` | — | — | 813.20 | 2.77 | `multi_logloss=0.6335 (acc=0.7472)` | — | — | — | 2.27 |

#### 14 Threads Pinned to L3-Coherent Hybrid Cores (`0-13`)

| Workload | Engine | Quant (ms) | Boost (ms) | Total (ms) | Pred (ms) | Speedup vs LightGBM | Speedup vs XGBoost | 1T == NT |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `wide-sparse-efb` | `arborsum-unbundled` | 36.98 | 1,369.56 | **1,406.54** | 4.70 | **1.88x** | **3.18x** | yes |
| `wide-sparse-efb` | `arborsum-efb-lossy` | 44.76 | 1,465.63 | 1,510.39 | 3.99 | 1.75x | 2.96x | yes |
| `wide-sparse-efb` | `lightgbm-col` | — | — | 2,637.99 | 56.54 | 1.00x | 1.69x | — |
| `wide-sparse-efb` | `xgboost-lossguide` | — | — | 4,468.83 | 10.69 | 0.59x | 1.00x | — |
| `dense-u4-lowcard` | `arborsum-auto` | 15.23 | 301.80 | **317.03** | 2.20 | **1.42x** | **1.74x** | yes |
| `dense-u4-lowcard` | `lightgbm-col` | — | — | 449.36 | 72.83 | 1.00x | 1.23x | — |
| `dense-u4-lowcard` | `xgboost-lossguide` | — | — | 551.94 | 1.45 | 0.81x | 1.00x | — |
| `dense-regression` | `arborsum-auto` | 38.24 | 412.17 | **450.41** | 1.88 | **1.20x** | **1.80x** | yes |
| `dense-regression` | `lightgbm-col` | — | — | 538.93 | 53.70 | 1.00x | 1.50x | — |
| `dense-regression` | `xgboost-lossguide` | — | — | 809.49 | 3.23 | 0.67x | 1.00x | — |
| `multiclass-k4` | `arborsum-auto` | 10.59 | 537.11 | **547.70** | 3.04 | **1.60x** | **2.97x** | yes |
| `multiclass-k4` | `lightgbm-col` | — | — | 875.95 | 57.28 | 1.00x | 1.85x | — |
| `multiclass-k4` | `xgboost-lossguide` | — | — | 1,624.75 | 3.07 | 0.54x | 1.00x | — |

### 2.2 Histogram Micro-Kernels (`6T` P-Core `0-5`, `0`-ULP `Scalar == Avx2`)

| Benchmark | Variant | Elements | Median (µs) | Bandwidth (GB/s) | Speedup vs Scalar | 0-ULP | IPC |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: |
| `hist_subtract_100f_x_256b` | `scalar` | 25,600 | 124.02 | 12.39 | 1.00x | yes | 2.14 |
| `hist_subtract_100f_x_256b` | `avx2` | 25,600 | **12.43** | **123.59** | **9.98x** | yes | 2.39 |
| `hist_dense_u8_16b_heavy_dup` | `scalar` | 262,144 | 178.04 | 13.25 | 1.00x | yes | 2.58 |
| `hist_dense_u8_16b_heavy_dup` | `avx2` | 262,144 | **168.92** | **13.97** | **1.05x** | yes | 2.37 |
| `hist_dense_u16_2048_indexed` | `scalar` | 32,768 | 21.71 | 21.13 | 1.00x | yes | 1.63 |
| `hist_dense_u16_2048_indexed` | `avx2` | 32,768 | 23.24 | 19.74 | 0.93x | yes | 1.66 |

---

## 3. Measured M6 Safe Branchless CPU Inference Sprint (`bench-m6`, Suite 2)

10,000 validation rows scored across 50-tree and 200-tree ensembles (`0`-ULP `single == 1T == NT` verified on every row):

### 6 Threads P-Core (`0-5`) with IPC

| Scenario | Execution Path | Layout | Type | Trees | MaxD | Single (ns/r) | 1T (ns/r) | 1T (Mrows/s) | 6T (ns/r) | 6T (Mrows/s) | IPC |
| :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `flat_array_d6_row_f32` | `FlatArrayTree<6>` (8-row branchless) | `row-major` | `f32` | 50 | 6 | 578.0 | 267.0 | 3.75 | 186.2 | 5.37 | 4.66 |
| `flat_array_d6_row_f64` | `FlatArrayTree<6>` (8-row branchless) | `row-major` | `f64` | 50 | 6 | 688.0 | 245.3 | 4.08 | 169.2 | 5.91 | 4.66 |
| `flat_array_d6_col_f32` | `ColMajor` stack tile + `FlatArrayTree<6>` | `col-major` | `f32` | 50 | 6 | 701.0 | 251.9 | 3.97 | 208.8 | 4.79 | 4.86 |
| `flat_array_d6_csr_f32` | `Csr` + `FlatArrayTree<6>` | `csr` | `f32` | 50 | 6 | 642.0 | 1,956.1 | 0.51 | 460.1 | 2.17 | 2.33 |
| `deep_ilp8_d8_row_f32` | 8-row deep ILP | `row-major` | `f32` | 50 | 8 | 995.5 | 357.1 | 2.80 | 261.6 | 3.82 | 5.65 |
| `stump_d0_row_f32` | 0-depth constant stump fast path | `row-major` | `f32` | 50 | 0 | 42.0 | 10.7 | 93.28 | 8.3 | 120.83 | 1.69 |
| `mixed_cat_row_f32` | Mixed categorical + numerical | `row-major` | `f32` | 50 | 5 | 1,101.0 | 1,121.8 | 0.89 | 268.3 | 3.73 | 2.26 |
| `flat_array_d6_row_f32` | `FlatArrayTree<6>` (8-row branchless) | `row-major` | `f32` | 200 | 6 | 2,820.0 | 1,043.7 | 0.96 | 564.5 | 1.77 | 4.88 |
| `deep_ilp8_d8_row_f32` | 8-row deep ILP | `row-major` | `f32` | 200 | 8 | 4,656.5 | 1,449.6 | 0.69 | 324.8 | 3.08 | **6.22** |
| `stump_d0_row_f32` | 0-depth constant stump fast path | `row-major` | `f32` | 200 | 0 | 97.0 | 22.9 | 43.62 | 3.9 | **259.31** | 1.45 |

*At `14T` (`0-13`), 50-tree `flat_array_d6_col_f64` reaches `8.89 Mrows/s` (`112.5 ns/row`) and 200-tree `flat_array_d6_row_f32` scales `4.00x` over 1T (`3.81 Mrows/s`, `262.4 ns/row`), all `0`-ULP verified.*

---

## 4. Measured M5 Full Objective & Feature Suite (`bench-m5`)

Selected `14T` (`0-13`) wall-times and `6T` (`0-5`) PMU hardware counters (`n_estimators=50`, `num_leaves=31`, `deterministic=true`):

| Case | ArborSum 14T (ms) | LightGBM 14T (ms) | XGBoost 14T (ms) | ArborSum 6T IPC | LightGBM 6T IPC | XGBoost 6T IPC | ArborSum 6T L1d Miss | ArborSum 6T Branch Miss |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `categorical-rich-binary` | **230.87** | 373.45 | 492.12 | 3.217 | 1.799 | 2.607 | 0.34% | 0.52% |
| `categorical-rich-regression` | **170.45** | 355.64 | 424.23 | 3.291 | 1.795 | 2.734 | 0.36% | 0.38% |
| `l1` (MAE) | **142.62** | 294.87 | 339.77 | 4.090 | 1.882 | 2.746 | 0.19% | 0.49% |
| `huber` (`delta=1.0`) | **161.31** | 288.99 | 395.45 | **4.506** | 1.889 | 2.734 | 0.16% | 0.36% |
| `quantile-p10` (`alpha=0.1`) | **127.54** | 294.43 | 391.40 | 3.705 | 1.885 | 2.704 | 0.21% | 0.58% |
| `quantile-p90` (`alpha=0.9`) | **140.75** | 293.01 | 412.95 | 3.917 | 1.880 | 2.701 | 0.20% | 0.57% |
| `poisson` | **123.50** | 264.85 | 412.23 | 2.596 | 1.946 | 2.559 | 0.21% | 0.51% |
| `tweedie-p15` (`p=1.5`) | **155.67** | 289.15 | 393.29 | 4.033 | 1.951 | 2.482 | 0.18% | 0.56% |
| `multiclass-k4` | **670.21** | 859.58 | 1,391.88 | 4.383 | 2.051 | 2.750 | 0.17% | 0.42% |
| `lambdarank-ndcg5` | **164.58** | 284.75 | 321.62 | 3.989 | 1.853 | 2.621 | 0.15% | 0.62% |
| `goss` (`0.2 / 0.1`) | **164.94** | 348.27 | — | 3.620 | 1.807 | — | 0.27% | 0.69% |

---

## 5. Measured M7 Forest Ensembles & Exact TreeSHAP (`bench-m7`)

All M7 runs below were captured with `-C target-cpu=native` (`--scale standard`, `repeats=3`, `seed=42`, `100%` safe Rust `#![forbid(unsafe_code)]`, `0` external dependencies, `1T == NT` `0`-ULP verified on every row).

### 5.1 Forest Ensembles Throughput, OOB Parity & PMU Counters (`forest`)

| Workload | Model | Train | Trees | Fit 1T (ms) | Fit 6T (ms) | Fit 14T (ms) | 14T Scale | Trees/s (14T) | Pred 6T (Mrows/s) | Test Metric | OOB (`|OOB-Test|`) | 6T IPC | 6T L1d / Br Miss |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- | ---: | :---: |
| `dense-regression` | `cart` | 8,000 | 1 | 33.53 | 21.34 | 33.43 | 1.01x | 29.9 | **42.51** | `r2=0.2439` | — | 3.69 | 0.37% / 0.59% |
| `dense-regression` | `random-forest` | 8,000 | 50 | 633.88 | 149.09 | **98.24** | **6.46x** | 509.0 | 1.85 | `r2=0.6118` | `0.5987` (`0.0131`) | **5.46** | 0.40% / **0.28%** |
| `dense-regression` | `extra-trees` | 8,000 | 50 | 458.98 | 112.98 | **73.67** | **6.23x** | 678.7 | 1.33 | `r2=0.5010` | — | 3.83 | 1.96% / 1.17% |
| `dense-binary` | `random-forest` | 8,000 | 50 | 153.99 | 44.60 | **31.04** | 5.34x | 1,610.8 | 4.35 | `acc=0.6850` | `0.6611` (`0.0239`) | 4.95 | 0.30% / 0.38% |
| `dense-binary` | `extra-trees` | 8,000 | 50 | 74.16 | 20.66 | **16.51** | 4.56x | 3,027.9 | **5.45** | `acc=0.6825` | — | 3.82 | 0.72% / 1.00% |
| `categorical-rich` | `random-forest` | 8,000 | 50 | 106.55 | 27.85 | **23.31** | 4.64x | 2,144.7 | 0.52 | `acc=0.6775` | `0.6850` (`0.0075`) | 4.07 | 0.41% / 0.86% |
| `multiclass-k4` | `random-forest` | 6,400 | 50 | 93.13 | 25.86 | **19.79** | 4.78x | 2,526.2 | 1.15 | `acc=0.9931` | `0.9867` (`0.0064`) | **5.27** | **0.10%** / **0.28%** |
| `isolation-outliers` | `isolation-forest` | 20,000 | 100 | 22.23 | 12.29 | **12.06** | 1.80x | **8,289.3** | 4.15 | `roc_auc=1.0000` | — | 4.05 | 0.20% / 1.56% |

### 5.2 TreeSHAP Depth Scaling (`O(TLD)` Gauss-Legendre Linear vs `O(TLD^2)` Path-Dependent, `T = 100`, 6T P-cores)

| Depth `D` | Leaves/Tree | Linear 1T (µs/r) | PD 1T (µs/r) | 1T Speedup | Linear 6T (µs/r) | PD 6T (µs/r) | 6T Speedup | `|Lin - PD|` | Eff. Residual | 6T IPC (Lin/PD) | 6T L1d (Lin/PD) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| 4 | 16 | 32.53 | 44.50 | 1.37x | 22.79 | 26.19 | 1.15x | `3.47e-17` | `3.33e-16` | 2.31 / 4.10 | 0.26% / 0.23% |
| 6 | 64 | 160.07 | 291.90 | 1.82x | 67.48 | 88.66 | 1.31x | `1.01e-16` | `5.00e-16` | 3.30 / 4.18 | 0.47% / 0.35% |
| 8 | 38 | 97.83 | 247.86 | 2.53x | 46.24 | 74.60 | 1.61x | `1.06e-16` | `6.11e-16` | 3.40 / 3.44 | 0.44% / 0.30% |
| 12 | 42 | 120.34 | 377.72 | 3.14x | 42.92 | 90.59 | 2.11x | `1.46e-16` | `8.88e-16` | 2.95 / 3.43 | 0.49% / 0.24% |
| 16 | 46 | 149.78 | 539.32 | **3.60x** | **39.79** | 132.07 | **3.32x** | `1.55e-16` | `7.22e-16` | 2.92 / 3.42 | 0.46% / 0.19% |

### 5.3 Universal `&TreeEnsemble` Cross-Model Explainability (`cross-model`, 11/11 PASS, 6T P-cores)

All 11 cross-model targets (`gbdt-l2`, `gbdt-binary`, `gbdt-multiclass-k4`, `gbdt-categorical`, `rf-regressor`, `rf-classifier-k4` with multiclass zero-sum `4.86e-16`, `extratrees-regressor`, `isolation-forest`, `lightgbm-txt-interop`, `xgboost-json-interventional`, and `xgboost-json-bg-cover`) pass Efficiency (`5.55e-16` to `9.33e-15` vs `< 1e-11` gate), Linear-vs-PathDependent parity (`7.22e-16` to `8.88e-15` vs `< 1e-10` gate), and `0`-ULP `1T == NT` determinism.

---

## 6. Reproduction Commands

Run all commands from the repository root (ensure `lightgbm` and compiled [`xgb_oracle`](../../crates/arborsum-bench/tools/xgb_oracle.cpp) are on `PATH` or set `ARBORSUM_LIGHTGBM_BIN` / `ARBORSUM_XGBOOST_BIN` for live C++ oracle columns):

```sh
# Full CI, Miri, MSRV, and Crates.io topological dry-run gates
just ci
just miri
just miri-avx2
just msrv
just publish-check

# M5 full objective, categorical, GOSS, constraint & early-stopping benchmark
just bench-m5 --suite all --scale standard --threads 6 --pin-cpus 0-5 --perf-stat
just bench-m5 --suite all --scale standard --threads 14 --pin-cpus 0-13

# M6 native/C++ interop, branchless inference & training sprint benchmark
just bench-m6 --suite all --scale standard --threads 6 --pin-cpus 0-5 --perf-stat
just bench-m6 --suite training-sprint --scale standard --threads 14 --pin-cpus 0-13
just bench-m6 --suite inference-sprint --scale standard --threads 14 --pin-cpus 0-13

# M7 forest ensembles, Linear-vs-PathDependent TreeSHAP depth scaling & cross-model audit
just bench-m7 --suite all --scale standard --threads 6 --pin-cpus 0-5 --perf-stat
just bench-m7 --suite all --scale standard --threads 14 --pin-cpus 0-13
```
