//! End-to-end facade smoke tests (M3-T31) verifying `L2` and `BinaryLogLoss` fit + predict
//! workflows through top-level `arborsum::` exports.

#![forbid(unsafe_code)]

use arborsum::core::config::DeterminismConfig;
use arborsum::core::parallel::ThreadPool;
use arborsum::core::synthetic::{SyntheticDataset, SyntheticSpec, WorkloadKind, WorkloadScale};
use arborsum::core::tree::PostTransform;
use arborsum::core::{GradHess, HistBin, Xoshiro256PlusPlus};
use arborsum::forest::ForestConfig;
use arborsum::gbdt::{metrics, validate_gbdt_config};
use arborsum::shap::ShapOutputLayout;
use arborsum::{
    ArborError, BinaryAuc, BinaryLogLoss, BoostingConfig, BuiltinMetric, EarlyStopAction,
    EarlyStoppingTracker, EvalFeatures, EvalSet, EvalTargets, FeatureKind, FitOptions, GbdtBooster,
    GossConfig, HuberLoss, Mae, Metric, MulticlassLogLoss, NdcgAtK, Objective, ObjectiveSpec,
    PoissonDeviance, QuantileLoss, Result, Rmse, RowMajorView, TrainingTargets, TreeGrowthPolicy,
    TweedieDeviance, VERSION,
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

// M5-T26: Public facade re-exports for M5 types (GossConfig, EvalSet, EvalFeatures, Metric,
// all 10 built-in metrics, EarlyStoppingTracker) + categorical & early-stopping smoke test.
#[test]
fn m5_t26_facade_reexports_categorical_goss_and_early_stopping_smoke() {
    // Verify all M5 top-level re-exports resolve and construct cleanly.
    let goss = GossConfig::default();
    assert!(goss.validate().is_ok());
    let _metrics: [&dyn Metric; 10] = [
        &Rmse,
        &Mae,
        &HuberLoss::new(1.0).unwrap(),
        &QuantileLoss::new(0.5).unwrap(),
        &PoissonDeviance,
        &TweedieDeviance::new(1.5).unwrap(),
        &BinaryLogLoss,
        &BinaryAuc,
        &MulticlassLogLoss::new(3).unwrap(),
        &NdcgAtK::new(Some(5)).unwrap(),
    ];
    let _builtin = BuiltinMetric::default_for_objective(&ObjectiveSpec::L1).unwrap();
    let mut tracker = EarlyStoppingTracker::new(2, true).unwrap();
    assert_eq!(tracker.record(0, 0.7).unwrap(), EarlyStopAction::Improved);
    assert_eq!(tracker.record(1, 0.7).unwrap(), EarlyStopAction::Continue);
    assert!(matches!(
        tracker.record(2, 0.65).unwrap(),
        EarlyStopAction::Stop {
            best_iteration: 0,
            ..
        }
    ));

    // End-to-end CategoricalRich + GOSS + incremental EvalSet early stopping through `arborsum::`.
    let cat_ds = SyntheticDataset::generate(&SyntheticSpec {
        kind: WorkloadKind::CategoricalRich,
        scale: WorkloadScale::Smoke,
        n_rows: 1_500,
        n_cols: 16,
        seed: 526,
    })
    .unwrap();
    let split_row = 1_100usize;
    let train_view = RowMajorView::try_new(
        &cat_ds.features[..split_row * cat_ds.n_cols],
        split_row,
        cat_ds.n_cols,
    )
    .unwrap();
    let val_view = RowMajorView::try_new(
        &cat_ds.features[split_row * cat_ds.n_cols..],
        cat_ds.n_rows - split_row,
        cat_ds.n_cols,
    )
    .unwrap();

    let mut cfg = BoostingConfig {
        objective: ObjectiveSpec::BinaryLogLoss,
        n_estimators: 60,
        learning_rate: 0.12,
        goss: Some(GossConfig {
            top_rate: 0.25,
            other_rate: 0.15,
        }),
        early_stopping_rounds: Some(8),
        ..BoostingConfig::default()
    };
    cfg.growth.policy = TreeGrowthPolicy::LeafWise {
        num_leaves: 15,
        max_depth: Some(5),
    };
    cfg.growth.min_child_samples = 8;
    cfg.parallelism.num_threads = Some(2);

    let eval_set = EvalSet {
        features: EvalFeatures::Block(val_view.into()),
        targets: &cat_ds.targets[split_row..],
        sample_weight: None,
        init_score: None,
        groups: None,
        metric: Some(&BinaryAuc),
    };

    let model = GbdtBooster::new(cfg)
        .unwrap()
        .fit_row_major_f32_with_options(
            train_view,
            &cat_ds.targets[..split_row],
            FitOptions::new()
                .with_feature_kinds(&cat_ds.feature_kinds)
                .with_eval_set(eval_set),
        )
        .unwrap();

    assert!(model.best_iteration().is_some());
    assert!(model.best_score().unwrap() > 0.70);
    assert!(!model.eval_metrics().is_empty());
    assert_eq!(model.eval_metrics()[0].metric_name, "auc");
    assert!(
        model
            .ensemble()
            .trees()
            .iter()
            .any(arborsum::core::FlatTree::has_categorical_splits)
    );
}

// M5-T23: Custom `&dyn Objective` + custom `higher_is_better = true` `&dyn Metric` end-to-end
// training with `EvalSet` early stopping strictly through public `arborsum::` facade types.
#[derive(Debug)]
struct CustomPseudoHuberObjective {
    delta: f64,
}

impl Objective for CustomPseudoHuberObjective {
    fn name(&self) -> &'static str {
        "custom_pseudo_huber"
    }

    fn post_transform(&self) -> PostTransform {
        PostTransform::Identity
    }

    fn validate_targets(&self, data: &TrainingTargets<'_>, n_rows: usize) -> Result<()> {
        if data.targets.len() != n_rows {
            return Err(ArborError::ShapeMismatch {
                context: "custom_targets",
                expected: n_rows,
                actual: data.targets.len(),
            });
        }
        if data.targets.iter().any(|y| !y.is_finite()) {
            return Err(ArborError::InvalidData {
                context: "custom_targets",
                reason: "non-finite target".to_string(),
            });
        }
        Ok(())
    }

    fn init_scores(
        &self,
        data: &TrainingTargets<'_>,
        _determinism: &DeterminismConfig,
        _pool: &ThreadPool,
    ) -> Result<Vec<f64>> {
        let sum: f64 = data.targets.iter().map(|&y| f64::from(y)).sum();
        Ok(vec![sum / (data.targets.len().max(1) as f64)])
    }

    fn compute_gradients(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        _output_idx: usize,
        out_gh: &mut [GradHess],
        _pool: &ThreadPool,
    ) -> Result<()> {
        let d2 = self.delta * self.delta;
        for (i, gh) in out_gh.iter_mut().enumerate() {
            let r = scores[i] - f64::from(data.targets[i]);
            let denom = (1.0 + (r * r) / d2).sqrt();
            let g = r / denom;
            let h = 1.0 / (denom * denom * denom);
            *gh = GradHess::new(g as f32, h.max(1e-6) as f32);
        }
        Ok(())
    }

    fn eval_loss(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        _determinism: &DeterminismConfig,
        _pool: &ThreadPool,
    ) -> Result<f64> {
        let d2 = self.delta * self.delta;
        let sum: f64 = scores
            .iter()
            .zip(data.targets)
            .map(|(&s, &y)| {
                let r = s - f64::from(y);
                d2 * ((1.0 + (r * r) / d2).sqrt() - 1.0)
            })
            .sum();
        Ok(sum / (scores.len().max(1) as f64))
    }
}

#[derive(Debug)]
struct CustomNegRmseMetric;

impl Metric for CustomNegRmseMetric {
    fn name(&self) -> &'static str {
        "custom_neg_rmse"
    }

    fn higher_is_better(&self) -> bool {
        true
    }

    fn validate_targets(&self, eval: &EvalTargets<'_>, n_rows: usize) -> Result<()> {
        if eval.targets.len() != n_rows || n_rows == 0 {
            return Err(ArborError::ShapeMismatch {
                context: "custom_neg_rmse",
                expected: n_rows,
                actual: eval.targets.len(),
            });
        }
        Ok(())
    }

    fn evaluate(
        &self,
        raw_scores: &[f64],
        eval: &EvalTargets<'_>,
        _pool: &ThreadPool,
    ) -> Result<f64> {
        let mse: f64 = raw_scores
            .iter()
            .zip(eval.targets)
            .map(|(&s, &y)| {
                let d = s - f64::from(y);
                d * d
            })
            .sum::<f64>()
            / (raw_scores.len() as f64);
        Ok(-mse.sqrt())
    }
}

#[test]
fn m5_t23_custom_objective_and_custom_higher_is_better_metric_with_early_stopping() {
    let mut rng = Xoshiro256PlusPlus::from_seed(523);
    let n_train = 280usize;
    let n_val = 180usize;
    let n_cols = 8usize;

    let make_data = |n: usize, rng: &mut Xoshiro256PlusPlus| {
        let mut x = vec![0.0_f32; n * n_cols];
        let mut y = vec![0.0_f32; n];
        for r in 0..n {
            for c in 0..n_cols {
                let (z, _) = rng.next_normal_pair();
                x[r * n_cols + c] = z as f32;
            }
            let (noise, _) = rng.next_normal_pair();
            y[r] = (1.4 * f64::from(x[r * n_cols]) - 1.1 * f64::from(x[r * n_cols + 1])
                + 2.0 * noise) as f32;
        }
        (x, y)
    };
    let (x_tr, y_tr) = make_data(n_train, &mut rng);
    let (x_va, y_va) = make_data(n_val, &mut rng);
    let tr_view = RowMajorView::try_new(&x_tr, n_train, n_cols).unwrap();
    let va_view = RowMajorView::try_new(&x_va, n_val, n_cols).unwrap();

    let custom_obj = CustomPseudoHuberObjective { delta: 1.5 };
    let custom_metric = CustomNegRmseMetric;

    let mut cfg = BoostingConfig {
        n_estimators: 120,
        learning_rate: 0.25,
        early_stopping_rounds: Some(8),
        ..BoostingConfig::default()
    };
    cfg.growth.policy = TreeGrowthPolicy::LeafWise {
        num_leaves: 16,
        max_depth: Some(6),
    };
    cfg.growth.min_child_samples = 4;
    cfg.regularization.reg_lambda = 0.1;
    cfg.parallelism.num_threads = Some(2);

    let kinds = vec![FeatureKind::Numerical; n_cols];
    let eval_set = EvalSet::from_row_major_f32(va_view, &y_va).with_metric(&custom_metric);
    let model = GbdtBooster::new(cfg)
        .unwrap()
        .fit_row_major_f32_with_options(
            tr_view,
            &y_tr,
            FitOptions::new()
                .with_feature_kinds(&kinds)
                .with_custom_objective(&custom_obj)
                .with_eval_set(eval_set),
        )
        .unwrap();

    let best_iter = model.best_iteration().unwrap();
    assert!(
        model.num_trees() < 120,
        "expected custom higher_is_better metric to trigger early stopping before 120 trees, got {}",
        model.num_trees()
    );
    assert_eq!(model.num_trees(), best_iter + 1);
    assert_eq!(model.eval_metrics()[0].metric_name, "custom_neg_rmse");
    assert_eq!(
        model.training_metrics()[0].metric_name,
        "custom_pseudo_huber"
    );
    assert_eq!(
        model.best_score().unwrap().to_bits(),
        model.eval_metrics()[best_iter].loss.to_bits()
    );

    let raw_va = model.predict_raw_row_major_f32(va_view).unwrap();
    let pool = ThreadPool::new(1).unwrap();
    let batch_score = custom_metric
        .evaluate(&raw_va, &EvalTargets::new(&y_va), &pool)
        .unwrap();
    assert_eq!(
        model.best_score().unwrap().to_bits(),
        batch_score.to_bits(),
        "custom metric incremental best_score must match batch evaluation bit-for-bit"
    );
}
