# `arborsum-forest`

Pure-Rust, `#![forbid(unsafe_code)]`, zero-external-dependency decision tree and forest ensembles built on [`arborsum-core`](../arborsum-core/README.md).

All fitted models emit native `arborsum_core::TreeEnsemble` containers, unlocking zero-allocation tiled CPU inference, `.arbor`/JSON/LightGBM/XGBoost codecs, and exact [`arborsum-shap`](../arborsum-shap/README.md) explanations automatically.

## Implemented Model Families

- **CART (`CartRegressor`, `CartClassifier`):** Histogram-accelerated single decision trees for regression (centered MSE) and binary/multiclass classification (`Gini` and base-2 `Entropy`, `K <= 4096`) with intra-tree parallelism, native `NaN` routing, and optimal Fisher/Breiman (`K = 2`/regression) and exact/equivariant multiclass categorical splitting.
- **Random Forest (`RandomForestRegressor`, `RandomForestClassifier`):** Tree-parallel bagged ensembles (Breiman 2001) with monotone `DoubleIndexBuf` multinomial bootstrapping, adaptive dual-path `mtry` vs smaller-child subtraction, exact row-parallel `0`-ULP Out-of-Bag (OOB) predictions & scores, and normalized Mean Decrease in Impurity (MDI).
- **ExtraTrees (`ExtraTreesRegressor`, `ExtraTreesClassifier`):** Extremely Randomized Trees (Geurts, Ernst & Wehenkel 2006) supporting `n_random_splits >= 1` uniform continuous cuts and uniform proper-subset categorical splits.
- **Isolation Forest (`IsolationForest`):** Continuous raw-float anomaly detection (Liu, Ting & Zhou 2008) avoiding quantization artifacts on extreme outliers, using an exact compile-time 65-entry harmonic LUT + 5-term Euler-Maclaurin $c(n)$ normalizer and encoding leaf values $(d_\ell + c(n_\ell)) / T$ directly into `FlatTree`s.

## Numerical & Determinism Guarantees

- **Cancellation-Free MSE:** Centers targets by exact `f64` global weighted mean before `f32` packing and evaluates factored $\Delta I = \frac{W_L W_R}{W_{\text{root}} W_P}(\mu_L - \mu_R)^2 \ge 0$.
- **`0`-ULP `1T == NT` Determinism:** Independent per-tree `Xoshiro256PlusPlus::fork_stream(t)` streams and row-parallel ascending-tree OOB reduction guarantee bit-identical models, predictions, OOB scores, and MDI vectors across thread counts.
- **Zero-Allocation Hot Loops:** Reusable `ForestBuilderWorkspace`, `IsolationBuilderWorkspace`, and `*_into` batch predictors allocate zero heap memory inside hot loops.

## Quick Example

```rust
use arborsum_core::{Result, RowMajorView};
use arborsum_forest::{MaxFeatures, RandomForestConfig, RandomForestRegressor};

fn main() -> Result<()> {
    let n_rows = 128;
    let n_cols = 3;
    let mut x = vec![0.0_f32; n_rows * n_cols];
    let mut y = vec![0.0_f32; n_rows];
    for r in 0..n_rows {
        let x0 = (r as f32) / (n_rows as f32);
        let x1 = ((r * 7) % 13) as f32 / 13.0;
        x[r * n_cols] = x0;
        x[r * n_cols + 1] = x1;
        x[r * n_cols + 2] = 0.25;
        y[r] = 4.0 * x0 - 2.0 * x1;
    }
    let view = RowMajorView::try_new(&x, n_rows, n_cols)?;

    let cfg = RandomForestConfig::default()
        .with_n_trees(32)
        .with_max_depth(6)
        .with_max_features(MaxFeatures::All)
        .with_oob_score(true)
        .with_threads(2)
        .with_seed(42);

    let model = RandomForestRegressor::new(cfg)?.fit_row_major_f32(view, &y)?;
    assert!(model.oob_score().is_some());
    assert!(model.predict_row_f32(&[0.5, 0.5, 0.25])?.is_finite());
    Ok(())
}
```

## Documentation

- [User Guide](../../docs/user-guide/README.md)
- [Crate Specification (`arborsum-forest`)](../../docs/developer/specifications/arborsum-forest.md)
- [Algorithm Reference: Forests & TreeSHAP](../../docs/developer/algorithms/forest-and-treeshap.md)
- [Adversarial Numerical Boundaries](../../docs/verification/adversarial-numerical-boundaries.md)
- [Workspace Overview](../../README.md)

## License

Dual-licensed under [MIT](../../LICENSE-MIT) or [Apache-2.0](../../LICENSE-APACHE), at your option.
