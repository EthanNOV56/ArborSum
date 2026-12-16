//! End-to-end facade smoke tests (M3-T31) verifying `L2` and `BinaryLogLoss` fit + predict
//! workflows through top-level `arborsum::` exports.

#![forbid(unsafe_code)]

use arborsum::core::synthetic::{SyntheticDataset, SyntheticSpec, WorkloadKind, WorkloadScale};
use arborsum::core::{GradHess, HistBin, Xoshiro256PlusPlus};
use arborsum::forest::ForestConfig;
use arborsum::gbdt::{metrics, validate_gbdt_config};
use arborsum::shap::ShapOutputLayout;
use arborsum::{
    BoostingConfig, GbdtBooster, ObjectiveSpec, RowMajorView, TreeGrowthPolicy, VERSION,
};

#[test]
fn facade_reexports_all_layers_cleanly() {
    assert_eq!(VERSION, "0.1.0");

    let cfg = BoostingConfig::default();
    assert!(validate_gbdt_config(&cfg).is_ok());

    let forest_cfg = ForestConfig::default();
    assert!(forest_cfg.validate().is_ok());

    let shap_layout = ShapOutputLayout {
        n_rows: 16,
        n_features: 8,
    };
    assert_eq!(shap_layout.checked_buffer_len().expect("valid layout"), 144);

    let mut bin = HistBin::zero();
    bin.accumulate(GradHess::new(1.5, 0.5));
    assert_eq!(bin.sum_grad, 1.5);
    assert_eq!(bin.sum_hess, 0.5);

    let mut rng = Xoshiro256PlusPlus::from_seed(42);
    assert_eq!(rng.next_u64(), 0xD076_4D4F_4476_689F);

    let ds = SyntheticSpec::for_workload(WorkloadKind::DenseRegression, WorkloadScale::Smoke, 42)
        .generate()
        .expect("smoke dataset");
    assert_eq!(ds.n_rows, 2_000);
    assert_eq!(ds.n_cols, 24);
}

// M3-T31
#[test]
fn facade_end_to_end_l2_and_binary_logloss_fit_predict_smoke() {
    assert!(!VERSION.is_empty());

    // 1. L2 regression smoke test through top-level `arborsum::` exports.
    let reg_ds = SyntheticDataset::generate(&SyntheticSpec::for_workload(
        WorkloadKind::DenseRegression,
        WorkloadScale::Smoke,
        42,
    ))
    .unwrap();
    let split_row = (reg_ds.n_rows * 4) / 5;
    let reg_train = RowMajorView::try_new(
        &reg_ds.features[..split_row * reg_ds.n_cols],
        split_row,
        reg_ds.n_cols,
    )
    .unwrap();
    let reg_test = RowMajorView::try_new(
        &reg_ds.features[split_row * reg_ds.n_cols..],
        reg_ds.n_rows - split_row,
        reg_ds.n_cols,
    )
    .unwrap();

    let mut reg_cfg = BoostingConfig {
        objective: ObjectiveSpec::L2,
        n_estimators: 50,
        learning_rate: 0.1,
        ..BoostingConfig::default()
    };
    reg_cfg.regularization.reg_lambda = 1.0;
    reg_cfg.parallelism.num_threads = Some(2);

    let reg_model = GbdtBooster::new(reg_cfg)
        .unwrap()
        .fit_row_major_f32(reg_train, &reg_ds.targets[..split_row])
        .unwrap();
    assert_eq!(reg_model.num_trees(), 50);
    assert_eq!(reg_model.n_features(), reg_ds.n_cols);

    let reg_preds = reg_model.predict_row_major_f32(reg_test).unwrap();
    let reg_r2 = metrics::r2_score(&reg_preds, &reg_ds.targets[split_row..], None).unwrap();
    let reg_rmse = metrics::rmse(&reg_preds, &reg_ds.targets[split_row..], None).unwrap();
    assert!(
        reg_r2 > 0.65,
        "expected held-out L2 R^2 > 0.65, got {reg_r2}"
    );
    assert!(reg_rmse.is_finite() && reg_rmse > 0.0);

    // Single-row prediction matches batch prediction bit-for-bit.
    let first_test_row =
        &reg_ds.features[split_row * reg_ds.n_cols..(split_row + 1) * reg_ds.n_cols];
    assert_eq!(
        reg_model.predict_row_f32(first_test_row).unwrap().to_bits(),
        reg_preds[0].to_bits()
    );

    // 2. BinaryLogLoss classification smoke test (DepthWise) through top-level `arborsum::` exports.
    let bin_ds = SyntheticDataset::generate(&SyntheticSpec::for_workload(
        WorkloadKind::DenseBinary,
        WorkloadScale::Smoke,
        42,
    ))
    .unwrap();
    let bin_split = (bin_ds.n_rows * 4) / 5;
    let bin_train = RowMajorView::try_new(
        &bin_ds.features[..bin_split * bin_ds.n_cols],
        bin_split,
        bin_ds.n_cols,
    )
    .unwrap();
    let bin_test = RowMajorView::try_new(
        &bin_ds.features[bin_split * bin_ds.n_cols..],
        bin_ds.n_rows - bin_split,
        bin_ds.n_cols,
    )
    .unwrap();

    let mut bin_cfg = BoostingConfig {
        objective: ObjectiveSpec::BinaryLogLoss,
        n_estimators: 50,
        learning_rate: 0.08,
        ..BoostingConfig::default()
    };
    bin_cfg.growth.policy = TreeGrowthPolicy::DepthWise {
        max_depth: 4,
        max_leaves: Some(15),
    };
    bin_cfg.regularization.reg_lambda = 5.0;
    bin_cfg.parallelism.num_threads = Some(2);

    let bin_model = GbdtBooster::new(bin_cfg)
        .unwrap()
        .fit_row_major_f32(bin_train, &bin_ds.targets[..bin_split])
        .unwrap();
    assert_eq!(bin_model.num_trees(), 50);

    let bin_probs = bin_model.predict_row_major_f32(bin_test).unwrap();
    let bin_raw = bin_model.predict_raw_row_major_f32(bin_test).unwrap();
    assert!(bin_probs.iter().all(|&p| (0.0..=1.0).contains(&p)));

    // Compare against constant null-model baseline on held-out test split.
    let train_pos_rate = bin_ds.targets[..bin_split]
        .iter()
        .map(|&y| f64::from(y))
        .sum::<f64>()
        / (bin_split as f64);
    let null_probs = vec![train_pos_rate; bin_ds.n_rows - bin_split];
    let null_ll = metrics::binary_logloss(&null_probs, &bin_ds.targets[bin_split..], None).unwrap();
    let ll =
        metrics::binary_logloss_from_raw(&bin_raw, &bin_ds.targets[bin_split..], None).unwrap();
    let acc = metrics::accuracy(&bin_probs, &bin_ds.targets[bin_split..], None).unwrap();
    assert!(
        ll < null_ll - 0.05,
        "expected held-out binary logloss ({ll}) to beat null baseline ({null_ll}) cleanly"
    );
    assert!(
        acc > 0.65,
        "expected held-out binary accuracy > 0.65, got {acc}"
    );
    assert!(
        bin_model.training_metrics().last().unwrap().loss
            < bin_model.training_metrics().first().unwrap().loss
    );

    let first_bin_row =
        &bin_ds.features[bin_split * bin_ds.n_cols..(bin_split + 1) * bin_ds.n_cols];
    assert_eq!(
        bin_model.predict_row_f32(first_bin_row).unwrap().to_bits(),
        bin_probs[0].to_bits()
    );
}
