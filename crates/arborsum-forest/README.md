# `arborsum-forest`

Pure-Rust, `#![forbid(unsafe_code)]` decision tree and forest ensembles built on [`arborsum-core`](../arborsum-core/README.md).

All fitted models emit native `arborsum_core::TreeEnsemble` containers, unlocking zero-allocation tiled CPU inference, `.arbor`/JSON/LightGBM/XGBoost codecs, and exact [`arborsum-shap`](../arborsum-shap/README.md) explanations automatically.

## Implemented Model Families

- **CART (`CartRegressor`, `CartClassifier`):** Single decision trees (histogram or `SplitStrategy::Exact`) for regression (centered MSE) and binary/multiclass classification (`Gini`, base-2 `Entropy`, and natural-log `EntropyLn`, `K <= 4096`) with intra-tree parallelism, native `NaN` routing, single-class binary & opt-in `soft_binary_targets` support, and optimal Fisher/Breiman (`K = 2`/regression) and exact/equivariant multiclass categorical splitting.
- **Random Forest (`RandomForestRegressor`, `RandomForestClassifier`):** Tree-parallel bagged or subsampled ensembles (Breiman 2001) supporting both `SplitStrategy::Histogram` (backed by L0 SIMD `forest_hist` multiclass histogram & Gini/Entropy kernels) and `SplitStrategy::Exact` (native 4-byte `f32` column storage, packed 8-byte `(f32, u32)` radix sort keys, and selective presorting), `HonestConfig` disjoint structure/estimation subsampling & empty-leaf pruning, `SamplingStrategy` (`Uniform`/`Clustered`/`Stratified` + `paired_group_size` + `TreeGroupProvenance`), compact `ForestLeafMembership` & `SparseKernelWeights` (with reusable `KernelWeightsWorkspace` and zero-alloc CSR `weighted_quantiles_into[_with_workspace]`), exact row-parallel `0`-ULP Out-of-Bag (OOB) predictions & scores (including subsampled `!bootstrap` OOB), subtraction-free `node_impurities()`, and normalized Mean Decrease in Impurity (MDI).
- **ExtraTrees (`ExtraTreesRegressor`, `ExtraTreesClassifier`):** Extremely Randomized Trees (Geurts, Ernst & Wehenkel 2006) supporting `n_random_splits >= 1` uniform continuous cuts, uniform proper-subset categorical splits, `HonestConfig`, `ForestLeafMembership`, and `SplitStrategy::Exact`.
- **Extensible Custom Forests (`ExactCustomForestBuilder`, `HistogramCustomForestBuilder`, `NodeRelabeler`):** Statically dispatched, zero-allocation custom exact (`ExactSplitRule<Ctx>`) and quantized histogram (`HistogramSplitRule<Ctx>` + `NodeRelabeler<Ctx>` / `IdentityRelabeler`) split builders with caller-supplied `&Ctx: Sync`, `TreeSampleSplit::{InBag, Honest}` partitions, leaf membership & kernel weights, and `into_parts()` destructuring.
- **Isolation Forest (`IsolationForest`):** Continuous raw-float anomaly detection (Liu, Ting & Zhou 2008) supporting `max_depth: Some(0..=64)`, avoiding quantization artifacts on extreme outliers, using an exact compile-time 65-entry harmonic LUT + 5-term Euler-Maclaurin $c(n)$ normalizer and encoding leaf values $(d_\ell + c(n_\ell)) / T$ directly into `FlatTree`s.

## Numerical & Determinism Guarantees

- **Native `f64` Targets & Cancellation-Free MSE:** Accepts both `f32` and `f64` targets/weights (`GradHessPrecision::{F32, F64}`), centers targets by exact `f64` global weighted mean, evaluates factored $\Delta I = \frac{W_L W_R}{W_{\text{root}} W_P}(\mu_L - \mu_R)^2 \ge 0$, and finalizes exact `f64` leaf/node statistics.
- **`0`-ULP `1T == NT` Determinism:** Independent per-tree `Xoshiro256PlusPlus::fork_stream(t)` streams and row-parallel ascending-tree OOB/kernel-weight reduction guarantee bit-identical models, predictions, kernel weights, OOB scores, and MDI vectors across thread counts.
- **Zero-Allocation Hot Loops & Pool-Free Inference:** Reusable `ForestBuilderWorkspace`, `ExactForestWorkspace`, `ExactCustomForestWorkspace`, `HistogramCustomForestWorkspace`, `KernelWeightsWorkspace`, `WeightedQuantileWorkspace`, `IsolationBuilderWorkspace`, `*_into` batch predictors, and pool-free `*_seq_into` predictors across all layouts allocate zero heap memory inside hot loops.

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
