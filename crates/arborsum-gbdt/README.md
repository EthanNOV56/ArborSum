# `arborsum-gbdt`

Pure-Rust, `#![forbid(unsafe_code)]` histogram Gradient Boosted Decision Trees (GBDT) built on [`arborsum-core`](../arborsum-core/README.md).

## Capabilities

- **Unified Leaf-Wise, Depth-Wise & Symmetric Oblivious Training (`Gbdt`, `Rf`, `Dart`; `SeparateTrees` & `VectorLeaf`):** Zero-allocation `GbdtWorkspace` with L1-dTLB cost-model switching (`ParallelMode::{Auto, ForceColWise, ForceRowWise}`), L2 row-tiled multi-column `ColWise` + SMT-aware `CpuTopology` gating, ping-pong `DoubleIndexBuf`, `ParallelClassBatcher`, L0 AVX-512/AVX2 `vector_hist` (including cell-outer missing-value split scan) & L1d-tiled `kernels::math`, `BoostingType::{Gbdt, Rf, Dart(DartConfig)}`, `FitOptions::with_train_rows`, `GbdtBooster::fit_continue`, `f32`/`f64` targets and `GradHessPrecision::{F32, F64}`, LPT dynamic work-stealing, `sub_depth < 32` cancellation-guarded histogram subtraction, pre-flight memory estimation (`estimate_training_memory`, `estimate_training_bytes`, `estimate_quantized_training_memory`), and `0`-ULP `1T == NT` determinism within each parallel mode plus `Unbundled == Lossless EFB` under `deterministic = true`.
- **16 Built-In Objectives + Hardened Custom `Objective` Substrate:**
  - Regression & Distributional: `L2`, `L1` (regularized weighted median leaf renewal), `Mape` (`max(1.0, |y|)` guard + weighted median renewal), `Huber`, `Quantile` (regularized weighted quantile leaf renewal), `Poisson`, `Gamma`, `Tweedie`, `MultiRmse`, `MultiQuantile`, `NormalNll` (Fisher–Observed curvature majorizer `h_s = max(2z^2, 2.0)`).
  - Classification: `BinaryLogLoss`, `MulticlassSoftmax` (`K >= 3`), `MulticlassOva` (`K >= 3`, `0`-ULP parity with `K` independent binary models).
  - Ranking: `LambdaRank` (`NDCG@k`, multi-query LPT & small-query SIMD batching), `XeNdcg` (cross-entropy NDCG with argmax-split 3rd-order Neumann operator).
  - Custom substrate (`#19`): `Objective::validate_config`, reusable `ObjectiveScratch`, `LeafRenewalContext`, `row_indices`, and fail-closed `EvalSet` metric guard.
- **Industrial Split Finding & Constraints:** Exact `O(K log K)` Fisher optimal categorical partitioning with complement-aware raw-float bitset encoding, native missing-value (`NaN`) routing plus `{all finite} vs {NaN}` isolation, `O(N)` tie-immune GOSS, monotone constraints (across both Newton and quantile-renewed objectives with `0` global violations), whole-path packed-`u64` feature interaction constraints, `reg_alpha`, `reg_lambda`, `max_delta_step`, and `path_smooth`.
- **17 Built-In Metrics & Incremental `rtol` Early Stopping:** Extensible `Metric` trait with reusable `EvalScratch` (`Rmse`, `Mae`, `Mape`, `HuberLoss`, `QuantileLoss`, `PoissonDeviance`, `GammaDeviance`, `TweedieDeviance`, `BinaryLogLoss`, `BinaryAuc`, `MulticlassLogLoss`, `MulticlassOvaLogLoss`, `MulticlassError`, `MultiRmse`, `MultiPinball`, `NormalNll`, `NdcgAtK`) with `f32`/`f64` evaluation helpers, zero-allocation incremental `EvalSet` (`QuantizedSubset`) tracking, configurable `rtol`, and ensemble/importance truncation.
- **Pool-Free Inference, Zero-Clone Extraction & Serialization:** `GbdtModel` supports `CompiledPredictPlan`-accelerated batch & pool-free `*_seq_into` prediction, `predict_leaf_matrix*`, `predict_block_with_range*`, zero-clone `into_ensemble()`, `0`-ULP `.arbor` v3 binary and strict RFC-8259 JSON v3 (v1/v2 backward-compatible decode), and direct LightGBM `.txt` / XGBoost `.json` export.

## Quick Example

```rust
use arborsum_core::{BoostingConfig, ObjectiveSpec, Result, RowMajorView};
use arborsum_gbdt::{EvalSet, FitOptions, GbdtBooster};

fn main() -> Result<()> {
    let n_rows = 256;
    let n_cols = 4;
    let mut x = vec![0.0_f32; n_rows * n_cols];
    let mut y = vec![0.0_f32; n_rows];
    for r in 0..n_rows {
        let a = (r as f32) / (n_rows as f32);
        let b = ((r * 17) % 31) as f32 / 31.0;
        x[r * n_cols] = a;
        x[r * n_cols + 1] = b;
        x[r * n_cols + 2] = a - b;
        x[r * n_cols + 3] = if r % 11 == 0 { f32::NAN } else { a * b };
        y[r] = 3.0 * a - 1.5 * b + 0.5 * a * b;
    }

    let train = RowMajorView::try_new(&x[..192 * n_cols], 192, n_cols)?;
    let valid = RowMajorView::try_new(&x[192 * n_cols..], 64, n_cols)?;

    let mut cfg = BoostingConfig::default();
    cfg.objective = ObjectiveSpec::L2;
    cfg.n_estimators = 40;
    cfg.early_stopping_rounds = Some(10);
    cfg.determinism.deterministic = true;

    let booster = GbdtBooster::new(cfg)?;
    let opts = FitOptions::new().with_eval_set(EvalSet::from_row_major_f32(valid, &y[192..]));
    let model = booster.fit_row_major_f32_with_options(train, &y[..192], opts)?;

    let preds = model.predict_row_major_f32(valid)?;
    assert_eq!(preds.len(), 64);
    assert!(preds.iter().all(|v| v.is_finite()));

    let bytes = model.to_arbor_bytes();
    let roundtrip = arborsum_gbdt::GbdtModel::from_arbor_bytes(&bytes)?;
    assert_eq!(roundtrip.predict_row_major_f32(valid)?, preds);
    Ok(())
}
```

## Documentation

- [User Guide](../../docs/user-guide/README.md)
- [Crate Specification (`arborsum-gbdt`)](../../docs/developer/specifications/arborsum-gbdt.md)
- [Algorithm Reference: Histogram SIMD & GBDT Objectives](../../docs/developer/algorithms/histogram-simd-and-gbdt-objectives.md)
- [Cross-Ecosystem Parity & Benchmarks](../../docs/verification/cross-ecosystem-parity.md)
- [Workspace Overview](../../README.md)

## License

Dual-licensed under [MIT](../../LICENSE-MIT) or [Apache-2.0](../../LICENSE-APACHE), at your option.
