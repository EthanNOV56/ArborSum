# Cross-Ecosystem Parity

This report documents ArborSum's measured parity against live C++ builds of **LightGBM (v4)** and **XGBoost (v3.5.0 via `xgb_oracle`)**, as well as exact mathematical oracles for `arborsum-forest` and `arborsum-shap`.

All LightGBM and XGBoost measurements below are taken directly from verified `--release` runs of `arborsum-bench bench-m6` and `arborsum-bench bench-m5` at `scale=standard`, `seed=42`, `threads=6` (pinned CPUs `0-5`, AVX2 enabled).

---

## 1. Live Bidirectional Model Interoperability Parity (`bench-m6`, Suite 1)

Every row below trains a real model in the source engine, exports it via the native text/JSON interchange format, loads it into the target engine, scores the held-out validation matrix (including missing `NaN`s, categorical splits, multiclass softmax, and Poisson `exp` links), and measures the maximum absolute prediction difference across all validation rows and outputs.

**Verification Gates:**
- **LightGBM v4 `.txt` bidirectional:** `max_abs_diff <= 1e-12` (both engines accumulate in `f64`).
- **XGBoost v3.5.0 `.json` bidirectional:** `max_abs_diff <= 1e-5` against live C++ XGBoost (which accumulates predictions in `f32`) AND `f64` self-round-trip diff `<= 1e-12`.

| Task | Direction | Status | Model Size (B) | Max Abs Diff | Gate | f64 RT Diff | Oracle Pred (ms) | ArborSum Pred (ms) |
| :--- | :--- | :---: | ---: | ---: | :---: | ---: | ---: | ---: |
| `l2` | `lightgbm-to-arborsum` | PASS | 73,905 | `0.000e0` | `<= 1e-12` | — | 27.867 | 0.238 |
| `l2` | `arborsum-to-lightgbm` | PASS | 85,597 | `0.000e0` | `<= 1e-12` | — | 28.729 | 0.246 |
| `l2` | `xgboost-to-arborsum` | PASS | 93,099 | `1.062e-6` | `<= 1e-5` | `0.000e0` | 0.146 | 0.625 |
| `l2` | `arborsum-to-xgboost` | PASS | 86,843 | `1.284e-6` | `<= 1e-5` | `0.000e0` | 0.628 | 0.246 |
| `binary` | `lightgbm-to-arborsum` | PASS | 89,132 | `1.110e-16` | `<= 1e-12` | — | 28.400 | 0.235 |
| `binary` | `arborsum-to-lightgbm` | PASS | 107,866 | `1.665e-16` | `<= 1e-12` | — | 30.704 | 0.171 |
| `binary` | `xgboost-to-arborsum` | PASS | 100,987 | `7.941e-8` | `<= 1e-5` | `0.000e0` | 0.166 | 0.426 |
| `binary` | `arborsum-to-xgboost` | PASS | 92,923 | `1.242e-7` | `<= 1e-5` | `0.000e0` | 0.307 | 0.171 |
| `poisson` | `lightgbm-to-arborsum` | PASS | 89,339 | `0.000e0` | `<= 1e-12` | — | 26.920 | 0.254 |
| `poisson` | `arborsum-to-lightgbm` | PASS | 108,000 | `0.000e0` | `<= 1e-12` | — | 27.371 | 0.071 |
| `poisson` | `xgboost-to-arborsum` | PASS | 101,272 | `1.568e-6` | `<= 1e-5` | `0.000e0` | 0.184 | 0.483 |
| `poisson` | `arborsum-to-xgboost` | PASS | 92,332 | `4.002e-6` | `<= 1e-5` | `0.000e0` | 0.408 | 0.071 |
| `multiclass-k4` | `lightgbm-to-arborsum` | PASS | 343,661 | `0.000e0` | `<= 1e-12` | — | 30.905 | 0.220 |
| `multiclass-k4` | `arborsum-to-lightgbm` | PASS | 430,038 | `0.000e0` | `<= 1e-12` | — | 29.332 | 0.340 |
| `multiclass-k4` | `xgboost-to-arborsum` | PASS | 403,148 | `1.188e-7` | `<= 1e-5` | `0.000e0` | 0.406 | 0.616 |
| `multiclass-k4` | `arborsum-to-xgboost` | PASS | 371,553 | `1.061e-7` | `<= 1e-5` | `0.000e0` | 0.674 | 0.340 |
| `categorical-rich` | `lightgbm-to-arborsum` | PASS | 90,907 | `1.110e-16` | `<= 1e-12` | — | 32.394 | 0.893 |
| `categorical-rich` | `arborsum-to-lightgbm` | PASS | 130,530 | `1.110e-16` | `<= 1e-12` | — | 32.674 | 0.585 |
| `categorical-rich` | `xgboost-to-arborsum` | PASS | 101,967 | `9.631e-8` | `<= 1e-5` | `0.000e0` | 0.426 | 0.853 |
| `categorical-rich` | `arborsum-to-xgboost` | PASS | 219,633 | `9.238e-8` | `<= 1e-5` | `0.000e0` | 0.633 | 0.585 |

**Key takeaway:** All 20/20 live cross-engine directions pass with exact `0.0` to `1.665e-16` parity against LightGBM v4 and `7.941e-8` to `4.002e-6` (`f32` accumulation bound) with exact `0.000e0` `f64` self-round-trip parity against XGBoost v3.5.0.

### Native Format Bit-Exactness (`arbor-v1` & `native-json`)
Across all five tasks (`l2`, `binary`, `poisson`, `multiclass-k4`, `categorical-rich`), both native `.arbor` v1 binary (`527–602 MB/s` save, `446–506 MB/s` load) and native RFC-8259 JSON achieve **`0.000e0` max diff (`0`-ULP bit-exact)** across `TreeEnsemble` and `GbdtModel`.

---

## 2. GBDT Objective Convergence & Prediction Correlation Parity (`bench-m5`)

Trained on shared deterministic splits (`n_estimators=50`, `learning_rate=0.1`, `num_leaves=31`, `deterministic=true`, `seed=42`, `6T` pinned `0-5`):

### 2.1 Categorical Fisher Partitioning (`WorkloadKind::CategoricalRich`)

| Task | Engine | Validation Metrics | 1T == NT | Raw == Quant (0-ULP) | Pearson $r$ vs LightGBM |
| :--- | :--- | :--- | :---: | :---: | ---: |
| `categorical-rich-binary` | `arborsum-fisher` | `binary_logloss=0.52331, auc=0.8167, acc=74.28%` | PASS | PASS (180 adv) | `0.964100` |
| `categorical-rich-binary` | `lightgbm` | `binary_logloss=0.51441, auc=0.8235, acc=75.01%` | — | — | `1.000000` |
| `categorical-rich-binary` | `xgboost` | `binary_logloss=0.54354, auc=0.8023, acc=72.70%` | — | — | `0.882541` |
| `categorical-rich-regression` | `arborsum-fisher` | `rmse=1.08218, r2=0.8627` | PASS | PASS (180 adv) | `0.984838` |
| `categorical-rich-regression` | `lightgbm` | `rmse=1.03545, r2=0.8743` | — | — | `1.000000` |
| `categorical-rich-regression` | `xgboost` | `rmse=1.54960, r2=0.7185` | — | — | `0.917540` |

*Note: On `categorical-rich-regression`, ArborSum's exact Fisher categorical partitioning raises $R^2$ from `0.7298` (numerical baseline) to `0.8627`, matching LightGBM (`0.8743`, Pearson $r = 0.9848$) while passing `0`-ULP quantized-vs-raw-float bitset routing parity across 180 adversarial rows.*

### 2.2 All Seven M5 Objectives vs LightGBM & XGBoost

| Case | Objective | ArborSum Val Metric | LightGBM Val Metric | XGBoost Val Metric | Pearson $r$ (ArborSum vs LGB) | Pearson $r$ (ArborSum vs XGB) | 1T == NT |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: | :---: |
| `l1` | L1 (MAE) | `mae=0.97438` | `mae=0.95471` | `mae=1.00440` | `0.995857` | `0.993471` | PASS |
| `huber` | Huber (`delta=1.0`) | `huber=0.68681` | `huber=0.68961` | `huber=0.63243` | `0.998610` | `0.991191` | PASS |
| `quantile-p10` | Quantile (`alpha=0.1`) | `pinball@0.1=0.23396` | `pinball@0.1=0.23433` | `pinball@0.1=0.27961` | `0.991759` | `0.957489` | PASS |
| `quantile-p90` | Quantile (`alpha=0.9`) | `pinball@0.9=0.23698` | `pinball@0.9=0.23549` | `pinball@0.9=0.27966` | `0.992037` | `0.956519` | PASS |
| `poisson` | Poisson (`max_delta_step=0.7`) | `poisson_dev=1.17741` | `poisson_dev=1.18091` | `poisson_dev=1.17461` | `0.984642` | `0.980107` | PASS |
| `tweedie-p15` | Tweedie (`p=1.5`) | `tweedie_dev=2.07704` | `tweedie_dev=2.07533` | `tweedie_dev=2.08466` | `0.947140` | `0.939128` | PASS |
| `multiclass-k4` | MulticlassSoftmax (`K=4`) | `logloss=0.82192 (67.12%)` | `logloss=0.81332 (66.95%)` | `logloss=0.81092 (66.95%)` | `0.992194` | `0.991960` | PASS |
| `lambdarank-ndcg5` | LambdaRank (`ndcg@5`) | `ndcg@5=0.92658` | `ndcg@5=0.95279` | `ndcg@5=0.94259` | `0.964908` | `0.970245` | PASS |

### 2.3 Constraints & Early Stopping Parity (`bench-m5`, Suite 3)
- **Monotone constraints (`L2` & `L1`):** `0 / 10,000` global monotonicity violations on both `L2` and `L1` (where LightGBM aborts via `Log::Fatal` on `L1 + monotone_constraints`).
- **Interaction constraints (`[[0, 1], [2, 3]]`):** `0 / 1,550` illegal root-to-leaf paths across 50 trees (`1T == NT` PASS).
- **Incremental `EvalSet` early stopping:** Exact `0`-ULP parity between incremental validation scores and full batch re-prediction across `L2` (`rmse`), `BinaryLogLoss` (`auc`), and `LambdaRank` (`ndcg@5`).

---

## 3. Forest Ensembles & Exact TreeSHAP Oracle Verification

### 3.1 `arborsum-forest` Verification Matrix
Verified in `crates/arborsum-forest/src/lib.rs` and `crates/arborsum-forest/tests/zero_alloc_forest.rs`:
- **Piecewise-constant exact recovery:** `CartRegressor` ($R^2 > 0.999$) and binary/multiclass (`K=4`) `CartClassifier` (`accuracy = 1.0`) under both `Gini` and `Entropy` with mixed numerical, categorical, and `NaN` splits.
- **Statistical generalization & OOB parity:** On Friedman #1 and `DenseRegression`, `RandomForestRegressor` strictly beats single `CartRegressor`, tracks held-out test $R^2$ within $|R^2_{\text{OOB}} - R^2_{\text{test}}| < 0.06$, matches a manual single-tree OOB oracle to **`0`-ULP** with zero in-bag leakage, and ranks all 5 signal features strictly above all 5 noise features by normalized MDI ($\sum \text{MDI} = 1.0$ to `< 1e-12`).
- **Continuous Isolation Forest:** Exact $c(n)$ parity ($c(1)=0$, $c(2)=1$, $c(3)=5/3$, `< 1e-15` relative error up to $n = u32::\text{MAX}$) and high outlier separation (ROC-AUC) across continuous and extreme-magnitude outliers.
- **`0`-ULP `1T == NT` determinism:** Bit-identical `TreeEnsemble`, predictions, OOB scores, and MDI vectors across 1, 2, 4, and 8 threads.

### 3.2 `arborsum-shap` Authoritative $2^p$ Brute-Force Coalition Oracles
Verified in `crates/arborsum-shap/tests/shap_axioms_and_zero_alloc.rs`:
- **Exact $O(2^p)$ Path-Dependent Coalition Oracle ($p \in \{3, 5, 7, 8\}$):** Both `TreeShapAlgorithm::PathDependent` ($O(T L D^2)$) and `TreeShapAlgorithm::Linear` ($O(T L \lceil D / 2 \rceil)$) match exact $2^p$ Shapley enumeration to `< 1e-12` across single-output, multiclass (`K=4`), repeated-feature paths, categorical splits, missing `NaN` routing, and extended LightGBM/XGBoost flags.
- **Exact $O(2^p)$ Interventional Coalition Oracle:** `InterventionalTreeShapExplainer` matches exact $2^p$ interventional marginalization to `< 1e-12` on ensembles with `stats == None` (including imported XGBoost `.json` trees).
- **Exact Pairwise Interaction Oracle:** `explain_interactions_block_into` matches the exact $2^p$ Shapley interaction index to `< 1e-12`, satisfies exact symmetry $\Phi_{i,j} = \Phi_{j,i}$, recovers main attributions via row sums $\sum_j \Phi_{i,j} = \phi_i$, and recovers exact raw ensemble predictions via $\phi_0 + \sum_{i,j} \Phi_{i,j} = f_{\text{raw}}(x)$.
- **Shapley Axioms (Efficiency, Dummy, Symmetry, Linearity):** Verified across GBDT, CART, Random Forest, ExtraTrees, Isolation Forest, and imported LightGBM/XGBoost ensembles (`< 1e-11` Efficiency residual and `0`-ULP `1T == NT` determinism).

---

## Related Documentation

- [Adversarial Numerical Boundaries](adversarial-numerical-boundaries.md)
- [Reproducibility Manifest](reproducibility-manifest.md)
- [Verification & Differential Oracle Architecture](../developer/architecture/verification-and-oracles.md)
