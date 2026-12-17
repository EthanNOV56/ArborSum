//! End-to-end GBDT quickstart using ArborSum's fluent `BoostingConfig` builders,
//! Fisher categorical splits, incremental `EvalSet` early stopping, and `.arbor` v1 I/O.
//!
//! Run with: `cargo run --example quickstart_gbdt`

#![forbid(unsafe_code)]

use arborsum::core::synthetic::{SyntheticDataset, SyntheticSpec, WorkloadKind, WorkloadScale};
use arborsum::gbdt::metrics;
use arborsum::prelude::*;

fn main() -> arborsum::Result<()> {
    // 1. Deterministic L2 regression on a dense numerical dataset with informative missingness.
    let reg_ds = SyntheticDataset::generate(&SyntheticSpec {
        kind: WorkloadKind::DenseRegression,
        scale: WorkloadScale::Smoke,
        n_rows: 2_000,
        n_cols: 12,
        seed: 42,
    })?;
    let split = 1_600usize;
    let reg_train = RowMajorView::try_new(
        &reg_ds.features[..split * reg_ds.n_cols],
        split,
        reg_ds.n_cols,
    )?;
    let reg_test = RowMajorView::try_new(
        &reg_ds.features[split * reg_ds.n_cols..],
        reg_ds.n_rows - split,
        reg_ds.n_cols,
    )?;

    let reg_cfg = BoostingConfig::l2()
        .with_n_estimators(60)
        .with_learning_rate(0.1)
        .with_leaf_wise(15, Some(6))
        .with_min_child_samples(10)
        .with_reg_lambda(1.0)
        .with_threads(2)
        .with_seed(42)
        .with_deterministic(true);

    let reg_model =
        GbdtBooster::new(reg_cfg)?.fit_row_major_f32(reg_train, &reg_ds.targets[..split])?;
    let reg_preds = reg_model.predict_row_major_f32(reg_test)?;
    let reg_rmse = metrics::rmse(&reg_preds, &reg_ds.targets[split..], None)?;
    let reg_r2 = metrics::r2_score(&reg_preds, &reg_ds.targets[split..], None)?;
    let single_row_pred = reg_model
        .predict_row_f32(&reg_ds.features[split * reg_ds.n_cols..(split + 1) * reg_ds.n_cols])?;
    let bit_exact = single_row_pred.to_bits() == reg_preds[0].to_bits();

    println!("=== Quickstart 1: Deterministic L2 GBDT ===");
    println!(
        "trees={}, held-out RMSE={reg_rmse:.4}, R^2={reg_r2:.4}, single==batch 0-ULP={bit_exact}",
        reg_model.num_trees()
    );

    // 2. Binary classification with Zipf-skewed categoricals, GOSS, and validation early stopping.
    let cat_ds = SyntheticDataset::generate(&SyntheticSpec {
        kind: WorkloadKind::CategoricalRich,
        scale: WorkloadScale::Smoke,
        n_rows: 1_200,
        n_cols: 12,
        seed: 77,
    })?;
    let cat_split = 900usize;
    let cat_train = RowMajorView::try_new(
        &cat_ds.features[..cat_split * cat_ds.n_cols],
        cat_split,
        cat_ds.n_cols,
    )?;
    let cat_val = RowMajorView::try_new(
        &cat_ds.features[cat_split * cat_ds.n_cols..],
        cat_ds.n_rows - cat_split,
        cat_ds.n_cols,
    )?;

    let cat_cfg = BoostingConfig::binary()
        .with_n_estimators(50)
        .with_learning_rate(0.12)
        .with_leaf_wise(15, Some(5))
        .with_min_child_samples(8)
        .with_reg_lambda(1.0)
        .with_goss(GossConfig::new(0.25, 0.15))
        .with_early_stopping_rounds(8)
        .with_threads(2)
        .with_seed(77)
        .with_deterministic(true);

    let eval_set =
        EvalSet::from_row_major_f32(cat_val, &cat_ds.targets[cat_split..]).with_metric(&BinaryAuc);
    let cat_model = GbdtBooster::new(cat_cfg)?.fit_row_major_f32_with_options(
        cat_train,
        &cat_ds.targets[..cat_split],
        FitOptions::new()
            .with_feature_kinds(&cat_ds.feature_kinds)
            .with_eval_set(eval_set),
    )?;

    // Lossless `.arbor` v1 binary serialization round-trip.
    let arbor_bytes = cat_model.to_arbor_bytes();
    let restored = GbdtModel::from_arbor_bytes(&arbor_bytes)?;
    let probs_orig = cat_model.predict_row_major_f32(cat_val)?;
    let probs_restored = restored.predict_row_major_f32(cat_val)?;
    let roundtrip_exact = probs_orig
        .iter()
        .zip(&probs_restored)
        .all(|(a, b)| a.to_bits() == b.to_bits());

    println!("\n=== Quickstart 2: Categorical Binary GBDT + GOSS + Early Stopping ===");
    println!(
        "trees={}, best_iter={:?}, best_auc={:.4}, .arbor bytes={}, 0-ULP round-trip={roundtrip_exact}",
        cat_model.num_trees(),
        cat_model.best_iteration(),
        cat_model.best_score().unwrap_or(f64::NAN),
        arbor_bytes.len()
    );

    Ok(())
}
