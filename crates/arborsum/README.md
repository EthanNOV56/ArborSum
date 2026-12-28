# `arborsum`

Public L2 facade crate for **ArborSum** — a pure-Rust, CPU-first tree-model suite (`#![forbid(unsafe_code)]`, Rust 2024, `MSRV 1.89`).

Add `arborsum` to `Cargo.toml` to access GBDT, CART/Random Forest/ExtraTrees/Isolation Forest, exact TreeSHAP interpretability, flat-tree CPU inference, and `.arbor`/JSON/LightGBM/XGBoost codecs from a single stable entry point — or depend directly on individual L0/L1 crates when you only need a subset.

## Re-Exported Modules

| Module | Underlying Crate | Scope |
| --- | --- | --- |
| `arborsum::core` | [`arborsum-core`](../arborsum-core/README.md) | Portable `CpuTopology` & adaptive-backoff `ThreadPool`, aligned arenas, `FloatSlice`/`GradHessF64`, streaming & row-subset quantization, EFB, `RowMajorMultiValBin`, `DataPartition`, AVX-512/AVX2 histogram/math/vector/forest/SHAP kernels, `FlatTree` & `ObliviousTree` IR, `CompiledPredictPlan` branchless inference, `predict_leaf_matrix*` & `predict_block_with_range*` |
| `arborsum::io` | `arborsum_core::io` | Zero-dependency `.arbor` v3 binary (v1/v2 backward-compatible), strict RFC-8259 JSON v3, LightGBM `.txt`, and XGBoost `.json` codecs |
| `arborsum::gbdt` / `arborsum::metrics` | [`arborsum-gbdt`](../arborsum-gbdt/README.md) | Leaf-wise, depth-wise, & symmetric `Oblivious` histogram GBDT (`SeparateTrees`/`VectorLeaf`; `Gbdt`/`Rf`/`Dart`) across 16 objectives & 17 metrics, `f32`/`f64` targets & `GradHessPrecision`, `with_train_rows`, `fit_continue`, hardened custom `Objective`/`Metric`, Fisher categoricals, GOSS, monotone & interaction constraints, `rtol` early stopping, pre-flight memory estimation |
| `arborsum::forest` / `arborsum::{exact, histogram_custom, membership, sampling}` | [`arborsum-forest`](../arborsum-forest/README.md) | CART, Random Forest, ExtraTrees (histogram & exact splitters, honest subsampling, `SamplingStrategy` clustered/stratified/paired + `TreeGroupProvenance`, `ForestLeafMembership`/`SparseKernelWeights` + `KernelWeightsWorkspace` + CSR `weighted_quantiles_into`, custom `ExactSplitRule` & `HistogramCustomForestBuilder` + `NodeRelabeler`, `Gini`/`Entropy`/`EntropyLn`, OOB, `node_impurities`, MDI), and continuous Isolation Forest |
| `arborsum::shap` | [`arborsum-shap`](../arborsum-shap/README.md) | Exact Gauss-Legendre Linear (`O(TLD)`), division-free Path-Dependent (`O(TLD^2)`), reusable-workspace pairwise interactions, and bitmask-batched Interventional TreeSHAP over greedy `FlatTree` & symmetric `ObliviousTree` (scalar & vector-leaf) |

## Quick Example: Fit a Forest and Explain It with Exact TreeSHAP

```rust
use arborsum::core::{Result, RowMajorView};
use arborsum::forest::{MaxFeatures, RandomForestConfig, RandomForestRegressor};
use arborsum::shap::TreeShapExplainer;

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
        x[r * n_cols + 2] = 0.0;
        y[r] = 4.0 * x0 - 2.0 * x1;
    }
    let view = RowMajorView::try_new(&x, n_rows, n_cols)?;

    let cfg = RandomForestConfig::default()
        .with_n_trees(16)
        .with_max_depth(5)
        .with_max_features(MaxFeatures::All)
        .with_seed(42);
    let model = RandomForestRegressor::new(cfg)?.fit_row_major_f32(view, &y)?;

    let explainer = TreeShapExplainer::from_ensemble(model.ensemble())?;
    let row = [0.75_f32, 0.25, 0.0];
    let shap = explainer.explain_row_f32(&row)?;
    let pred = model.predict_row_f32(&row)?;

    // Exact Efficiency: sum(phi_j) + bias == model prediction.
    assert!((shap.iter().sum::<f64>() - pred).abs() < 1e-11);
    assert_eq!(shap[2], 0.0); // Feature 2 is constant -> exact zero attribution.
    Ok(())
}
```

## Documentation

- [Documentation Hub](../../docs/README.md)
- [User Guide](../../docs/user-guide/README.md)
- [Verification & Benchmarks](../../docs/verification/README.md)
- [Crate Specification (`arborsum`)](../../docs/developer/specifications/arborsum.md)
- [Changelog](../../CHANGELOG.md)
- [Workspace Overview](../../README.md)

## License

Dual-licensed under [MIT](../../LICENSE-MIT) or [Apache-2.0](../../LICENSE-APACHE), at your option.
