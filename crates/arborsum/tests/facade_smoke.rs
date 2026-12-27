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
    EarlyStoppingTracker, EvalFeatures, EvalSet, EvalTargets, FeatureKind, FitOptions,
    GBDT_MODEL_JSON_FORMAT, GBDT_MODEL_JSON_VERSION, GBDT_SECTION_VERSION, GbdtBooster, GbdtModel,
    GossConfig, HuberLoss, Mae, Metric, MulticlassLogLoss, NdcgAtK, Objective, ObjectiveSpec,
    PoissonDeviance, QuantileLoss, Result, Rmse, RowMajorView, TrainingTargets, TreeEnsemble,
    TreeGrowthPolicy, TweedieDeviance, VERSION, io,
};

#[test]
fn facade_reexports_all_layers_cleanly() {
    assert_eq!(VERSION, env!("CARGO_PKG_VERSION"));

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
        targets: arborsum::FloatSlice::F32(&cat_ds.targets[split_row..]),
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
            .flat_trees()
            .unwrap()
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
        if data.targets.iter_f64().any(|y| !y.is_finite()) {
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
        let sum: f64 = data.targets.iter_f64().sum();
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
            let r = scores[i] - data.targets.at_f64(i);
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
            .zip(data.targets.iter_f64())
            .map(|(&s, y)| {
                let r = s - y;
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
            .zip(eval.targets.iter_f64())
            .map(|(&s, y)| {
                let d = s - y;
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

    // Custom objective/metric model also serializes cleanly via .arbor & JSON without leaking.
    let bin_bytes = model.to_arbor_bytes();
    let dec_bin = GbdtModel::from_arbor_bytes(&bin_bytes).unwrap();
    assert_eq!(dec_bin.ensemble(), model.ensemble());
    assert_eq!(dec_bin.training_metrics()[0].metric_name, "custom");
    assert_eq!(dec_bin.eval_metrics()[0].metric_name, "custom");

    let json_str = model.to_json_string().unwrap();
    let dec_json = GbdtModel::from_json_str(&json_str).unwrap();
    assert_eq!(dec_json.ensemble(), model.ensemble());
    assert_eq!(dec_json.training_metrics()[0].metric_name, "custom");
    assert_eq!(dec_json.eval_metrics()[0].metric_name, "custom");
}

// M6 Facade End-to-End Test: .arbor v1 binary, RFC-8259 JSON, LightGBM .txt & XGBoost .json
// round-trips, imported extended-routing inference, and 0-ULP 1T == NT determinism on WideSparseEfb.
#[test]
fn m6_facade_codecs_cross_framework_interop_extended_routing_and_determinism() {
    assert_eq!(io::ARBOR_FORMAT_VERSION, 3);
    assert_eq!(GBDT_SECTION_VERSION, 3);
    assert_eq!(GBDT_MODEL_JSON_FORMAT, "arborsum.gbdt_model.v1");
    assert_eq!(GBDT_MODEL_JSON_VERSION, 3);

    // 1. Train categorical + NaN binary model with early stopping and round-trip via .arbor & JSON.
    let cat_ds = SyntheticDataset::generate(&SyntheticSpec {
        kind: WorkloadKind::CategoricalRich,
        scale: WorkloadScale::Smoke,
        n_rows: 500,
        n_cols: 12,
        seed: 6001,
    })
    .unwrap();
    let split = 380usize;
    let mut feats = cat_ds.features.clone();
    for r in (0..cat_ds.n_rows).step_by(11) {
        feats[r * cat_ds.n_cols] = f32::NAN;
    }
    let tr = RowMajorView::try_new(&feats[..split * cat_ds.n_cols], split, cat_ds.n_cols).unwrap();
    let va = RowMajorView::try_new(
        &feats[split * cat_ds.n_cols..],
        cat_ds.n_rows - split,
        cat_ds.n_cols,
    )
    .unwrap();
    let va_f64: Vec<f64> = feats[split * cat_ds.n_cols..]
        .iter()
        .map(|&v| f64::from(v))
        .collect();
    let va_view_f64 = RowMajorView::try_new(&va_f64, cat_ds.n_rows - split, cat_ds.n_cols).unwrap();

    let mut cfg = BoostingConfig {
        objective: ObjectiveSpec::BinaryLogLoss,
        n_estimators: 12,
        learning_rate: 0.12,
        early_stopping_rounds: Some(5),
        ..BoostingConfig::default()
    };
    cfg.growth.policy = TreeGrowthPolicy::LeafWise {
        num_leaves: 9,
        max_depth: Some(4),
    };
    cfg.growth.min_child_samples = 6;
    cfg.regularization.reg_lambda = 1.0;
    cfg.parallelism.num_threads = Some(2);
    cfg.determinism.deterministic = true;

    let eval_set =
        EvalSet::from_row_major_f32(va, &cat_ds.targets[split..]).with_metric(&BinaryAuc);
    let model = GbdtBooster::new(cfg)
        .unwrap()
        .fit_row_major_f32_with_options(
            tr,
            &cat_ds.targets[..split],
            FitOptions::new()
                .with_feature_kinds(&cat_ds.feature_kinds)
                .with_eval_set(eval_set),
        )
        .unwrap();

    // .arbor v1 binary round-trip + TreeEnsemble::from_arbor_bytes skip.
    let arbor_bytes = model.to_arbor_bytes();
    let dec_bin = GbdtModel::from_arbor_bytes(&arbor_bytes).unwrap();
    assert_eq!(dec_bin, model);
    let dec_ens_only = TreeEnsemble::from_arbor_bytes(&arbor_bytes).unwrap();
    assert_eq!(&dec_ens_only, model.ensemble());

    // RFC-8259 JSON round-trip.
    let json_str = model.to_json_string().unwrap();
    let dec_json = GbdtModel::from_json_str(&json_str).unwrap();
    assert_eq!(dec_json, model);

    let orig_preds = model.predict_row_major_f32(va).unwrap();
    let bin_preds = dec_bin.predict_row_major_f32(va).unwrap();
    let json_preds = dec_json.predict_row_major_f32(va).unwrap();
    for (i, ((&o, &b), &j)) in orig_preds
        .iter()
        .zip(&bin_preds)
        .zip(&json_preds)
        .enumerate()
    {
        assert_eq!(o.to_bits(), b.to_bits(), "arbor pred[{i}] mismatch");
        assert_eq!(o.to_bits(), j.to_bits(), "json pred[{i}] mismatch");
    }

    // 2. LightGBM .txt export -> TreeEnsemble::from_lightgbm_text -> 0-ULP parity on f64.
    let pool = ThreadPool::new(2).unwrap();
    let lgb_txt = model.to_lightgbm_text().unwrap();
    let lgb_ens = TreeEnsemble::from_lightgbm_text(&lgb_txt).unwrap();
    let native_f64 = model
        .ensemble()
        .predict_block(va_view_f64.into(), false, &pool)
        .unwrap();
    let lgb_f64 = lgb_ens
        .predict_block(va_view_f64.into(), false, &pool)
        .unwrap();
    for (i, (&n, &l)) in native_f64.iter().zip(&lgb_f64).enumerate() {
        assert_eq!(n.to_bits(), l.to_bits(), "lgb pred[{i}] mismatch");
    }

    // 3. XGBoost .json export -> TreeEnsemble::from_xgboost_json (extended routing: STRICT_LT +
    //    CAT_RIGHT_BITSET) -> tight f32 parity.
    let xgb_json = model.to_xgboost_json().unwrap();
    let xgb_ens = TreeEnsemble::from_xgboost_json(&xgb_json).unwrap();
    assert!(xgb_ens.has_extended_routing());
    let xgb_preds = xgb_ens.predict_block(va.into(), false, &pool).unwrap();
    for (i, (&n, &x)) in orig_preds.iter().zip(&xgb_preds).enumerate() {
        assert!(
            (n - x).abs() <= 1e-5,
            "xgb pred[{i}] diff={} > 1e-5 (native={n}, xgb={x})",
            (n - x).abs()
        );
    }

    // 4. Imported LightGBM MissingType::Zero extended routing end-to-end through facade.
    let lgb_zero_txt = "\
tree
version=v4
num_class=1
num_tree_per_iteration=1
label_index=0
max_feature_idx=1
objective=regression
feature_names=f0 f1
feature_infos=none none

Tree=0
num_leaves=2
num_cat=0
split_feature=0
split_gain=1.0
threshold=-5.0
decision_type=6
left_child=-1
right_child=-2
leaf_value=-10.0 10.0
shrinkage=1

end of trees
";
    let lgb_zero_ens = TreeEnsemble::from_lightgbm_text(lgb_zero_txt).unwrap();
    assert!(lgb_zero_ens.has_extended_routing());
    assert_eq!(lgb_zero_ens.predict_row_f64(&[0.0, 0.0]).unwrap(), -10.0);
    assert_eq!(
        lgb_zero_ens.predict_row_f64(&[f64::NAN, 0.0]).unwrap(),
        -10.0
    );
    assert_eq!(lgb_zero_ens.predict_row_f64(&[1.0, 0.0]).unwrap(), 10.0);

    // 5. 0-ULP 1T == 4T determinism on WideSparseEfb through top-level `arborsum::GbdtBooster`.
    let wide = SyntheticDataset::generate(&SyntheticSpec {
        kind: WorkloadKind::WideSparseEfb,
        scale: WorkloadScale::Smoke,
        n_rows: 1_000,
        n_cols: 64,
        seed: 6002,
    })
    .unwrap();
    let wide_view = RowMajorView::try_new(&wide.features, wide.n_rows, wide.n_cols).unwrap();
    let mut det_cfg = BoostingConfig {
        objective: ObjectiveSpec::L2,
        n_estimators: 8,
        learning_rate: 0.1,
        ..BoostingConfig::default()
    };
    det_cfg.determinism.seed = 6002;
    det_cfg.determinism.deterministic = true;
    det_cfg.determinism.deterministic_row_block_size = 256;
    det_cfg.growth.min_child_samples = 4;

    let mut cfg1 = det_cfg.clone();
    cfg1.parallelism.num_threads = Some(1);
    let m1 = GbdtBooster::new(cfg1)
        .unwrap()
        .fit_row_major_f32(wide_view, &wide.targets)
        .unwrap();

    let mut cfg4 = det_cfg;
    cfg4.parallelism.num_threads = Some(4);
    let m4 = GbdtBooster::new(cfg4)
        .unwrap()
        .fit_row_major_f32(wide_view, &wide.targets)
        .unwrap();

    assert_eq!(m1.ensemble(), m4.ensemble());
    let p1 = m1.predict_row_major_f32(wide_view).unwrap();
    let p4 = m4.predict_row_major_f32(wide_view).unwrap();
    for (i, (&a, &b)) in p1.iter().zip(&p4).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "WideSparseEfb 1T vs 4T row {i}");
    }
}

fn assert_shap_efficiency_and_parity(
    label: &str,
    ensemble: &TreeEnsemble,
    test_view: RowMajorView<'_, f32>,
    raw_preds: &[f64],
    pool_1t: &ThreadPool,
    pool_nt: &ThreadPool,
) {
    let n_rows = test_view.n_rows();
    let n_cols = test_view.n_cols();
    let num_outputs = ensemble.num_outputs();
    let stride = n_cols + 1;

    let exp_lin = arborsum::TreeShapExplainer::new(
        ensemble,
        arborsum::TreeShapConfig::new()
            .with_algorithm(arborsum::TreeShapAlgorithm::Linear)
            .with_threads(2),
    )
    .unwrap();
    let exp_pd = arborsum::TreeShapExplainer::new(
        ensemble,
        arborsum::TreeShapConfig::new()
            .with_algorithm(arborsum::TreeShapAlgorithm::PathDependent)
            .with_threads(2),
    )
    .unwrap();

    let layout = arborsum::ShapOutputLayout {
        n_rows,
        n_features: n_cols,
    };
    let buf_len = layout.checked_multi_output_buffer_len(num_outputs).unwrap();
    let mut phi_lin_1t = vec![0.0_f64; buf_len];
    let mut phi_lin_nt = vec![0.0_f64; buf_len];
    let mut phi_pd_nt = vec![0.0_f64; buf_len];

    let mut ws_lin_1t = exp_lin.allocate_workspace(1).unwrap();
    let mut ws_lin_nt = exp_lin.allocate_workspace(pool_nt.num_threads()).unwrap();
    let mut ws_pd_nt = exp_pd.allocate_workspace(pool_nt.num_threads()).unwrap();

    exp_lin
        .explain_block_with_workspace_into(
            test_view.into(),
            &mut phi_lin_1t,
            &mut ws_lin_1t,
            pool_1t,
        )
        .unwrap();
    exp_lin
        .explain_block_with_workspace_into(
            test_view.into(),
            &mut phi_lin_nt,
            &mut ws_lin_nt,
            pool_nt,
        )
        .unwrap();
    exp_pd
        .explain_block_with_workspace_into(test_view.into(), &mut phi_pd_nt, &mut ws_pd_nt, pool_nt)
        .unwrap();

    // 0-ULP 1T == NT bit identity for Linear TreeSHAP.
    for (idx, (&a, &b)) in phi_lin_1t.iter().zip(&phi_lin_nt).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{label}: Linear TreeSHAP 1T vs NT mismatch at idx {idx}"
        );
    }

    // Efficiency < 1e-11 and Linear vs PathDependent < 1e-10 across every row and output.
    for r in 0..n_rows {
        for k in 0..num_outputs {
            let base = (r * num_outputs + k) * stride;
            let lin_sum: f64 = phi_lin_nt[base..base + stride].iter().sum();
            let pd_sum: f64 = phi_pd_nt[base..base + stride].iter().sum();
            let pred = raw_preds[r * num_outputs + k];
            assert!(
                (lin_sum - pred).abs() < 1e-11,
                "{label}: Linear efficiency failed at row {r} out {k}: sum={lin_sum}, pred={pred}, diff={:e}",
                (lin_sum - pred).abs()
            );
            assert!(
                (pd_sum - pred).abs() < 1e-11,
                "{label}: PathDependent efficiency failed at row {r} out {k}: sum={pd_sum}, pred={pred}, diff={:e}",
                (pd_sum - pred).abs()
            );
            for j in 0..stride {
                let diff = (phi_lin_nt[base + j] - phi_pd_nt[base + j]).abs();
                assert!(
                    diff < 1e-10,
                    "{label}: Linear vs PathDependent mismatch at row {r} out {k} col {j}: diff={diff:e}"
                );
            }
        }
    }
}

fn make_m7_multiclass_dataset(
    n_rows: usize,
    n_cols: usize,
    n_classes: usize,
    seed: u64,
) -> (Vec<f32>, Vec<f32>) {
    let mut rng = Xoshiro256PlusPlus::from_seed(seed);
    let mut x = vec![0.0_f32; n_rows * n_cols];
    let mut y = vec![0.0_f32; n_rows];
    for r in 0..n_rows {
        let cls = r % n_classes;
        let angle = (cls as f64) * (2.0 * core::f64::consts::PI / (n_classes as f64));
        let (z0, z1) = rng.next_normal_pair();
        x[r * n_cols] = (2.5 * angle.cos() + 0.6 * z0) as f32;
        x[r * n_cols + 1] = (2.5 * angle.sin() + 0.6 * z1) as f32;
        for c in 2..n_cols {
            let (zn, _) = rng.next_normal_pair();
            x[r * n_cols + c] = zn as f32;
        }
        y[r] = cls as f32;
    }
    (x, y)
}

// M7-T20: End-to-end L2 `arborsum` facade & prelude smoke test across all 4 forest families
// (CART, RandomForest, ExtraTrees, IsolationForest) and fluent GBDT.
#[test]
fn m7_t20_facade_all_forest_families_and_gbdt_via_prelude() {
    use arborsum::prelude::*;

    // Verify all Phase 2 top-level re-exports resolve cleanly via `arborsum::*`.
    let _rf_cfg: arborsum::RandomForestConfig = RandomForestConfig::from(ForestConfig::default());
    let _cart_cfg: arborsum::CartConfig = CartConfig::from(ForestConfig::default());
    let _et_cfg: arborsum::ExtraTreesConfig = ExtraTreesConfig::default();
    let _iso_cfg: arborsum::IsolationForestConfig = IsolationForestConfig::default();
    let _reg_crit: arborsum::RegressionCriterion = RegressionCriterion::SquaredError;
    let _shap_cfg: arborsum::TreeShapConfig = TreeShapConfig::new()
        .with_algorithm(TreeShapAlgorithm::Auto)
        .with_cover_source(CoverSource::Auto);
    let _inter_layout = ShapInteractionLayout {
        n_rows: 4,
        n_features: 4,
        num_outputs: 1,
    };
    assert_eq!(_inter_layout.checked_buffer_len().unwrap(), 68);

    // 1. Regression dataset for CART, RandomForest, ExtraTrees, and fluent GBDT.
    let reg_ds = SyntheticDataset::generate(&SyntheticSpec {
        kind: WorkloadKind::DenseRegression,
        scale: WorkloadScale::Smoke,
        n_rows: 800,
        n_cols: 8,
        seed: 720,
    })
    .unwrap();
    let split = 640usize;
    let tr = RowMajorView::try_new(&reg_ds.features[..split * 8], split, 8).unwrap();
    let te = RowMajorView::try_new(&reg_ds.features[split * 8..], 160, 8).unwrap();

    let cart_reg: FittedCartRegressor = CartRegressor::new(
        CartConfig::default()
            .with_max_depth(6)
            .with_threads(2)
            .with_seed(720),
    )
    .unwrap()
    .fit_row_major_f32(tr, &reg_ds.targets[..split])
    .unwrap();
    let cart_preds = cart_reg.predict_row_major_f32(te).unwrap();
    assert!(cart_preds.iter().all(|v| v.is_finite()));

    let rf_reg: FittedRandomForestRegressor = RandomForestRegressor::new(
        RandomForestConfig::default()
            .with_n_trees(16)
            .with_max_depth(8)
            .with_oob_score(true)
            .with_threads(2)
            .with_seed(720),
    )
    .unwrap()
    .fit_row_major_f32(tr, &reg_ds.targets[..split])
    .unwrap();
    assert!(rf_reg.oob_score().unwrap().is_finite());
    let rf_preds = rf_reg.predict_row_major_f32(te).unwrap();
    assert!(metrics::r2_score(&rf_preds, &reg_ds.targets[split..], None).unwrap() > 0.4);

    let et_reg: FittedExtraTreesRegressor = ExtraTreesRegressor::new(
        ExtraTreesConfig::default()
            .with_n_trees(16)
            .with_max_depth(8)
            .with_n_random_splits(2)
            .with_threads(2)
            .with_seed(720),
    )
    .unwrap()
    .fit_row_major_f32(tr, &reg_ds.targets[..split])
    .unwrap();
    assert!(
        et_reg
            .predict_row_major_f32(te)
            .unwrap()
            .iter()
            .all(|v| v.is_finite())
    );

    let gbdt_reg: GbdtModel = GbdtBooster::new(
        BoostingConfig::l2()
            .with_n_estimators(40)
            .with_learning_rate(0.1)
            .with_leaf_wise(15, Some(5))
            .with_min_child_samples(6)
            .with_reg_lambda(1.0)
            .with_threads(2)
            .with_seed(720)
            .with_deterministic(true),
    )
    .unwrap()
    .fit_row_major_f32(tr, &reg_ds.targets[..split])
    .unwrap();
    assert!(
        metrics::r2_score(
            &gbdt_reg.predict_row_major_f32(te).unwrap(),
            &reg_ds.targets[split..],
            None
        )
        .unwrap()
            > 0.5
    );

    // 2. Multiclass classification (K = 4) for CART, RandomForest, and ExtraTrees.
    let (mc_x, mc_y) = make_m7_multiclass_dataset(400, 6, 4, 7201);
    let mc_tr = RowMajorView::try_new(&mc_x[..320 * 6], 320, 6).unwrap();
    let mc_te = RowMajorView::try_new(&mc_x[320 * 6..], 80, 6).unwrap();

    let cart_clf: FittedCartClassifier = CartClassifier::new(
        CartConfig::default()
            .with_max_depth(6)
            .with_threads(2)
            .with_seed(7201),
        ClassificationCriterion::Entropy,
    )
    .unwrap()
    .fit_row_major_f32(mc_tr, &mc_y[..320])
    .unwrap();
    assert_eq!(cart_clf.num_classes(), 4);
    assert_eq!(
        cart_clf.predict_class_row_major_f32(mc_te).unwrap().len(),
        80
    );

    let rf_clf: FittedRandomForestClassifier = RandomForestClassifier::new(
        RandomForestConfig::default()
            .with_n_trees(16)
            .with_max_depth(6)
            .with_max_features(MaxFeatures::Sqrt)
            .with_oob_score(true)
            .with_threads(2)
            .with_seed(7201),
        ClassificationCriterion::Gini,
    )
    .unwrap()
    .fit_row_major_f32(mc_tr, &mc_y[..320])
    .unwrap();
    assert!(rf_clf.oob_score().unwrap() > 0.8);
    let rf_cls = rf_clf.predict_class_row_major_f32(mc_te).unwrap();
    let rf_acc = rf_cls
        .iter()
        .zip(&mc_y[320..])
        .filter(|&(&p, &y)| p == (y as u32))
        .count() as f64
        / 80.0;
    assert!(
        rf_acc > 0.8,
        "expected RF multiclass acc > 0.8, got {rf_acc}"
    );

    let et_clf: FittedExtraTreesClassifier = ExtraTreesClassifier::new(
        ExtraTreesConfig::default()
            .with_n_trees(16)
            .with_max_depth(6)
            .with_threads(2)
            .with_seed(7201),
        ClassificationCriterion::Gini,
    )
    .unwrap()
    .fit_row_major_f32(mc_tr, &mc_y[..320])
    .unwrap();
    assert_eq!(
        et_clf.predict_proba_row_major_f32(mc_te).unwrap().len(),
        320
    );

    // 3. IsolationForest anomaly detection + `.arbor` v1 round-trip of its TreeEnsemble.
    let mut rng = Xoshiro256PlusPlus::from_seed(7202);
    let mut iso_x = vec![0.0_f32; 220 * 4];
    for r in 0..200 {
        for c in 0..4 {
            let (z, _) = rng.next_normal_pair();
            iso_x[r * 4 + c] = z as f32;
        }
    }
    for r in 200..220 {
        for c in 0..4 {
            iso_x[r * 4 + c] = if (r + c).is_multiple_of(2) { 7.0 } else { -7.0 };
        }
    }
    let iso_view = RowMajorView::try_new(&iso_x, 220, 4).unwrap();
    let iso: FittedIsolationForest = IsolationForest::new(
        IsolationForestConfig::default()
            .with_n_trees(32)
            .with_max_samples(SubsampleSpec::Count(128))
            .with_contamination(0.1)
            .with_threads(2)
            .with_seed(7202),
    )
    .unwrap()
    .fit_row_major_f32(iso_view)
    .unwrap();
    let inlier_score = iso.anomaly_score_row_f32(&[0.0, 0.0, 0.0, 0.0]).unwrap();
    let outlier_score = iso.anomaly_score_row_f32(&[7.0, -7.0, 7.0, -7.0]).unwrap();
    assert!(
        outlier_score > inlier_score + 0.15,
        "expected outlier ({outlier_score}) >> inlier ({inlier_score})"
    );
    assert!(
        iso.predict_is_anomaly_row_f32(&[7.0, -7.0, 7.0, -7.0])
            .unwrap()
    );

    let iso_bytes = iso.ensemble().to_arbor_bytes();
    let iso_ens_rt = TreeEnsemble::from_arbor_bytes(&iso_bytes).unwrap();
    assert_eq!(
        iso.mean_path_length_row_f32(&[0.1, -0.2, 0.3, -0.4])
            .unwrap()
            .to_bits(),
        iso_ens_rt
            .predict_row_f32(&[0.1, -0.2, 0.3, -0.4])
            .unwrap()
            .to_bits()
    );
}

// M7-T21: Cross-crate `GbdtModel` + `arborsum-shap` explainability parity across L2, Binary,
// Poisson, Multiclass (K=4), LambdaRank, and CategoricalRich (with interactions).
#[test]
fn m7_t21_gbdt_treeshap_parity_across_six_tasks() {
    use arborsum::prelude::*;

    let pool_1t = ThreadPool::new(1).unwrap();
    let pool_2t = ThreadPool::new(2).unwrap();

    // 1. L2 Regression (plus pairwise SHAP interaction checks).
    let l2_ds = SyntheticDataset::generate(&SyntheticSpec {
        kind: WorkloadKind::DenseRegression,
        scale: WorkloadScale::Smoke,
        n_rows: 360,
        n_cols: 8,
        seed: 7210,
    })
    .unwrap();
    let l2_tr = RowMajorView::try_new(&l2_ds.features[..300 * 8], 300, 8).unwrap();
    let l2_te = RowMajorView::try_new(&l2_ds.features[300 * 8..324 * 8], 24, 8).unwrap();
    let l2_model = GbdtBooster::new(
        BoostingConfig::l2()
            .with_n_estimators(12)
            .with_learning_rate(0.1)
            .with_leaf_wise(9, Some(4))
            .with_min_child_samples(5)
            .with_reg_lambda(1.0)
            .with_threads(2)
            .with_deterministic(true),
    )
    .unwrap()
    .fit_row_major_f32(l2_tr, &l2_ds.targets[..300])
    .unwrap();
    let l2_raw = l2_model.predict_raw_row_major_f32(l2_te).unwrap();
    assert_shap_efficiency_and_parity(
        "gbdt-l2",
        l2_model.ensemble(),
        l2_te,
        &l2_raw,
        &pool_1t,
        &pool_2t,
    );

    // Pairwise interaction symmetry, row-sum == main phi, and grand sum + bias == f_raw.
    let l2_exp = TreeShapExplainer::from_ensemble(l2_model.ensemble()).unwrap();
    let l2_small = RowMajorView::try_new(&l2_ds.features[300 * 8..304 * 8], 4, 8).unwrap();
    let l2_main = l2_exp.explain_row_major_f32(l2_small).unwrap();
    let l2_inter = l2_exp.explain_interactions_block(l2_small.into()).unwrap();
    let p = 8usize;
    for (r, &pred_r) in l2_raw.iter().enumerate().take(4) {
        let base_i = r * (p * p + 1);
        let base_m = r * (p + 1);
        let grand_sum: f64 = l2_inter[base_i..base_i + p * p + 1].iter().sum();
        assert!((grand_sum - pred_r).abs() < 1e-11);
        for i in 0..p {
            let row_sum: f64 = l2_inter[base_i + i * p..base_i + (i + 1) * p].iter().sum();
            assert!((row_sum - l2_main[base_m + i]).abs() < 1e-11);
            for j in 0..p {
                let a = l2_inter[base_i + i * p + j];
                let b = l2_inter[base_i + j * p + i];
                assert!((a - b).abs() < 1e-12);
            }
        }
    }

    // 2. BinaryLogLoss.
    let bin_ds = SyntheticDataset::generate(&SyntheticSpec {
        kind: WorkloadKind::DenseBinary,
        scale: WorkloadScale::Smoke,
        n_rows: 360,
        n_cols: 8,
        seed: 7211,
    })
    .unwrap();
    let bin_tr = RowMajorView::try_new(&bin_ds.features[..300 * 8], 300, 8).unwrap();
    let bin_te = RowMajorView::try_new(&bin_ds.features[300 * 8..324 * 8], 24, 8).unwrap();
    let bin_model = GbdtBooster::new(
        BoostingConfig::binary()
            .with_n_estimators(12)
            .with_learning_rate(0.1)
            .with_depth_wise(4, Some(12))
            .with_min_child_samples(5)
            .with_reg_lambda(1.0)
            .with_threads(2)
            .with_deterministic(true),
    )
    .unwrap()
    .fit_row_major_f32(bin_tr, &bin_ds.targets[..300])
    .unwrap();
    let bin_raw = bin_model.predict_raw_row_major_f32(bin_te).unwrap();
    assert_shap_efficiency_and_parity(
        "gbdt-binary",
        bin_model.ensemble(),
        bin_te,
        &bin_raw,
        &pool_1t,
        &pool_2t,
    );

    // 3. Poisson count regression.
    let mut rng = Xoshiro256PlusPlus::from_seed(7212);
    let mut pois_x = vec![0.0_f32; 340 * 6];
    let mut pois_y = vec![0.0_f32; 340];
    for r in 0..340 {
        for c in 0..6 {
            pois_x[r * 6 + c] = (rng.next_f64() * 2.0 - 1.0) as f32;
        }
        let rate =
            (0.4 + 0.7 * f64::from(pois_x[r * 6]) - 0.5 * f64::from(pois_x[r * 6 + 1])).exp();
        pois_y[r] = rate.round().clamp(0.0, 20.0) as f32;
    }
    let pois_tr = RowMajorView::try_new(&pois_x[..300 * 6], 300, 6).unwrap();
    let pois_te = RowMajorView::try_new(&pois_x[300 * 6..324 * 6], 24, 6).unwrap();
    let pois_model = GbdtBooster::new(
        BoostingConfig::poisson(0.7)
            .with_n_estimators(10)
            .with_learning_rate(0.1)
            .with_leaf_wise(8, Some(4))
            .with_min_child_samples(5)
            .with_reg_lambda(1.0)
            .with_threads(2)
            .with_deterministic(true),
    )
    .unwrap()
    .fit_row_major_f32(pois_tr, &pois_y[..300])
    .unwrap();
    let pois_raw = pois_model.predict_raw_row_major_f32(pois_te).unwrap();
    assert_shap_efficiency_and_parity(
        "gbdt-poisson",
        pois_model.ensemble(),
        pois_te,
        &pois_raw,
        &pool_1t,
        &pool_2t,
    );

    // 4. MulticlassSoftmax (K = 4).
    let (mc_x, mc_y) = make_m7_multiclass_dataset(360, 6, 4, 7213);
    let mc_tr = RowMajorView::try_new(&mc_x[..300 * 6], 300, 6).unwrap();
    let mc_te = RowMajorView::try_new(&mc_x[300 * 6..324 * 6], 24, 6).unwrap();
    let mc_model = GbdtBooster::new(
        BoostingConfig::multiclass(4)
            .with_n_estimators(8)
            .with_learning_rate(0.15)
            .with_leaf_wise(8, Some(4))
            .with_min_child_samples(5)
            .with_reg_lambda(1.0)
            .with_threads(2)
            .with_deterministic(true),
    )
    .unwrap()
    .fit_row_major_f32(mc_tr, &mc_y[..300])
    .unwrap();
    let mc_raw = mc_model.predict_raw_row_major_f32(mc_te).unwrap();
    assert_shap_efficiency_and_parity(
        "gbdt-multiclass-k4",
        mc_model.ensemble(),
        mc_te,
        &mc_raw,
        &pool_1t,
        &pool_2t,
    );

    // 5. LambdaRank (exercises CoverSource::Auto fallback when ranking leaves have zero sum_hess!).
    let mut rank_rng = Xoshiro256PlusPlus::from_seed(7214);
    let n_groups = 30usize;
    let group_sz = 10usize;
    let n_rank = n_groups * group_sz;
    let mut rank_x = vec![0.0_f32; n_rank * 6];
    let mut rank_y = vec![0.0_f32; n_rank];
    let groups = vec![group_sz as u32; n_groups];
    for r in 0..n_rank {
        for c in 0..6 {
            rank_x[r * 6 + c] = (rank_rng.next_f64() * 2.0 - 1.0) as f32;
        }
        let s = f64::from(rank_x[r * 6]) - 0.6 * f64::from(rank_x[r * 6 + 1]);
        rank_y[r] = if s > 0.8 {
            3.0
        } else if s > 0.1 {
            2.0
        } else if s > -0.5 {
            1.0
        } else {
            0.0
        };
    }
    let rank_tr = RowMajorView::try_new(&rank_x, n_rank, 6).unwrap();
    let rank_te = RowMajorView::try_new(&rank_x[..24 * 6], 24, 6).unwrap();
    let rank_model = GbdtBooster::new(
        BoostingConfig::lambdarank(5)
            .with_n_estimators(10)
            .with_learning_rate(0.1)
            .with_leaf_wise(8, Some(4))
            .with_min_child_samples(4)
            .with_reg_lambda(1.0)
            .with_threads(2)
            .with_deterministic(true),
    )
    .unwrap()
    .fit_row_major_f32_with_options(rank_tr, &rank_y, FitOptions::new().with_groups(&groups))
    .unwrap();
    let rank_raw = rank_model.predict_raw_row_major_f32(rank_te).unwrap();
    assert_shap_efficiency_and_parity(
        "gbdt-lambdarank",
        rank_model.ensemble(),
        rank_te,
        &rank_raw,
        &pool_1t,
        &pool_2t,
    );

    // 6. CategoricalRich with NaNs.
    let cat_ds = SyntheticDataset::generate(&SyntheticSpec {
        kind: WorkloadKind::CategoricalRich,
        scale: WorkloadScale::Smoke,
        n_rows: 400,
        n_cols: 10,
        seed: 7215,
    })
    .unwrap();
    let mut cat_feats = cat_ds.features.clone();
    for r in (0..cat_ds.n_rows).step_by(9) {
        cat_feats[r * 10] = f32::NAN;
    }
    let cat_tr = RowMajorView::try_new(&cat_feats[..320 * 10], 320, 10).unwrap();
    let cat_te = RowMajorView::try_new(&cat_feats[320 * 10..344 * 10], 24, 10).unwrap();
    let cat_model = GbdtBooster::new(
        BoostingConfig::binary()
            .with_n_estimators(12)
            .with_learning_rate(0.12)
            .with_leaf_wise(9, Some(4))
            .with_min_child_samples(5)
            .with_reg_lambda(1.0)
            .with_threads(2)
            .with_deterministic(true),
    )
    .unwrap()
    .fit_row_major_f32_with_options(
        cat_tr,
        &cat_ds.targets[..320],
        FitOptions::new().with_feature_kinds(&cat_ds.feature_kinds),
    )
    .unwrap();
    assert!(
        cat_model
            .ensemble()
            .flat_trees()
            .unwrap()
            .iter()
            .any(FlatTree::has_categorical_splits)
    );
    let cat_raw = cat_model.predict_raw_row_major_f32(cat_te).unwrap();
    assert_shap_efficiency_and_parity(
        "gbdt-categorical",
        cat_model.ensemble(),
        cat_te,
        &cat_raw,
        &pool_1t,
        &pool_2t,
    );
}

// M7-T22: Cross-crate `arborsum-forest` + `arborsum-shap` explainability parity across RF
// regressor, RF binary/multiclass classifiers (verifying `sum_c phi_{j,c} == 0`), ExtraTrees,
// and IsolationForest (`E[h(x)]` attribution).
#[test]
fn m7_t22_forest_treeshap_parity_and_multiclass_zero_sum() {
    use arborsum::prelude::*;

    let pool_1t = ThreadPool::new(1).unwrap();
    let pool_2t = ThreadPool::new(2).unwrap();

    // 1. RandomForestRegressor & ExtraTreesRegressor.
    let reg_ds = SyntheticDataset::generate(&SyntheticSpec {
        kind: WorkloadKind::DenseRegression,
        scale: WorkloadScale::Smoke,
        n_rows: 360,
        n_cols: 8,
        seed: 7220,
    })
    .unwrap();
    let tr = RowMajorView::try_new(&reg_ds.features[..300 * 8], 300, 8).unwrap();
    let te = RowMajorView::try_new(&reg_ds.features[300 * 8..324 * 8], 24, 8).unwrap();

    let rf_reg = RandomForestRegressor::new(
        RandomForestConfig::default()
            .with_n_trees(16)
            .with_max_depth(6)
            .with_threads(2)
            .with_seed(7220),
    )
    .unwrap()
    .fit_row_major_f32(tr, &reg_ds.targets[..300])
    .unwrap();
    let rf_reg_raw = rf_reg.predict_row_major_f32(te).unwrap();
    assert_shap_efficiency_and_parity(
        "rf-regressor",
        rf_reg.ensemble(),
        te,
        &rf_reg_raw,
        &pool_1t,
        &pool_2t,
    );

    let et_reg = ExtraTreesRegressor::new(
        ExtraTreesConfig::default()
            .with_n_trees(16)
            .with_max_depth(6)
            .with_threads(2)
            .with_seed(7220),
    )
    .unwrap()
    .fit_row_major_f32(tr, &reg_ds.targets[..300])
    .unwrap();
    let et_reg_raw = et_reg.predict_row_major_f32(te).unwrap();
    assert_shap_efficiency_and_parity(
        "et-regressor",
        et_reg.ensemble(),
        te,
        &et_reg_raw,
        &pool_1t,
        &pool_2t,
    );

    // 2. RandomForestClassifier Binary (K = 2).
    let bin_ds = SyntheticDataset::generate(&SyntheticSpec {
        kind: WorkloadKind::DenseBinary,
        scale: WorkloadScale::Smoke,
        n_rows: 360,
        n_cols: 8,
        seed: 7221,
    })
    .unwrap();
    let b_tr = RowMajorView::try_new(&bin_ds.features[..300 * 8], 300, 8).unwrap();
    let b_te = RowMajorView::try_new(&bin_ds.features[300 * 8..324 * 8], 24, 8).unwrap();
    let rf_bin = RandomForestClassifier::new(
        RandomForestConfig::default()
            .with_n_trees(16)
            .with_max_depth(6)
            .with_threads(2)
            .with_seed(7221),
        ClassificationCriterion::Gini,
    )
    .unwrap()
    .fit_row_major_f32(b_tr, &bin_ds.targets[..300])
    .unwrap();
    let rf_bin_raw = rf_bin
        .ensemble()
        .predict_block(b_te.into(), true, &pool_2t)
        .unwrap();
    assert_shap_efficiency_and_parity(
        "rf-binary",
        rf_bin.ensemble(),
        b_te,
        &rf_bin_raw,
        &pool_1t,
        &pool_2t,
    );

    // 3. RandomForestClassifier Multiclass (K = 4): verify Efficiency, Linear==PD, AND
    //    `sum_c phi_{j,c}(x) == 0` for every row and feature (plus `sum_c phi_{0,c} == 1.0`).
    let (mc_x, mc_y) = make_m7_multiclass_dataset(360, 6, 4, 7222);
    let mc_tr = RowMajorView::try_new(&mc_x[..300 * 6], 300, 6).unwrap();
    let mc_te = RowMajorView::try_new(&mc_x[300 * 6..324 * 6], 24, 6).unwrap();
    let rf_mc = RandomForestClassifier::new(
        RandomForestConfig::default()
            .with_n_trees(16)
            .with_max_depth(6)
            .with_threads(2)
            .with_seed(7222),
        ClassificationCriterion::Gini,
    )
    .unwrap()
    .fit_row_major_f32(mc_tr, &mc_y[..300])
    .unwrap();
    let rf_mc_proba = rf_mc.predict_proba_row_major_f32(mc_te).unwrap();
    assert_shap_efficiency_and_parity(
        "rf-multiclass-k4",
        rf_mc.ensemble(),
        mc_te,
        &rf_mc_proba,
        &pool_1t,
        &pool_2t,
    );

    let mc_exp = TreeShapExplainer::from_ensemble(rf_mc.ensemble()).unwrap();
    let bias_sum: f64 = mc_exp.expected_values().iter().sum();
    assert!(
        (bias_sum - 1.0).abs() < 1e-11,
        "multiclass RF expected values must sum to 1.0, got {bias_sum}"
    );
    let mc_phi = mc_exp.explain_row_major_f32(mc_te).unwrap();
    let (p_mc, k_mc) = (6usize, 4usize);
    for r in 0..24 {
        for j in 0..p_mc {
            let sum_c: f64 = (0..k_mc)
                .map(|c| mc_phi[(r * k_mc + c) * (p_mc + 1) + j])
                .sum();
            assert!(
                sum_c.abs() < 1e-11,
                "multiclass RF sum_c phi[row={r}, feat={j}] = {sum_c:e} != 0"
            );
        }
    }

    // 4. IsolationForest: TreeSHAP attributes mean path length `E[h(x)]`.
    let mut rng = Xoshiro256PlusPlus::from_seed(7223);
    let mut iso_x = vec![0.0_f32; 220 * 4];
    for r in 0..200 {
        for c in 0..4 {
            let (z, _) = rng.next_normal_pair();
            iso_x[r * 4 + c] = z as f32;
        }
    }
    for r in 200..220 {
        for c in 0..4 {
            iso_x[r * 4 + c] = if (r + c).is_multiple_of(2) { 6.5 } else { -6.5 };
        }
    }
    let iso_view = RowMajorView::try_new(&iso_x, 220, 4).unwrap();
    let iso_te = RowMajorView::try_new(&iso_x[192 * 4..216 * 4], 24, 4).unwrap();
    let iso = IsolationForest::new(
        IsolationForestConfig::default()
            .with_n_trees(24)
            .with_max_samples(SubsampleSpec::Count(128))
            .with_threads(2)
            .with_seed(7223),
    )
    .unwrap()
    .fit_row_major_f32(iso_view)
    .unwrap();
    let iso_raw: Vec<f64> = (192..216)
        .map(|r| {
            iso.mean_path_length_row_f32(&iso_x[r * 4..(r + 1) * 4])
                .unwrap()
        })
        .collect();
    assert_shap_efficiency_and_parity(
        "isolation-forest",
        iso.ensemble(),
        iso_te,
        &iso_raw,
        &pool_1t,
        &pool_2t,
    );
}

// M7-T23: Imported LightGBM `.txt` & XGBoost `.json` end-to-end TreeSHAP, Interventional
// TreeSHAP, and empirical background-cover calibration Efficiency `< 1e-11`.
#[test]
fn m7_t23_lightgbm_xgboost_interop_and_treeshap_efficiency() {
    use arborsum::prelude::*;

    let pool_1t = ThreadPool::new(1).unwrap();
    let pool_2t = ThreadPool::new(2).unwrap();

    // 1. Categorical + NaN Binary GBDT -> LightGBM .txt & XGBoost .json round-trip.
    let cat_ds = SyntheticDataset::generate(&SyntheticSpec {
        kind: WorkloadKind::CategoricalRich,
        scale: WorkloadScale::Smoke,
        n_rows: 420,
        n_cols: 10,
        seed: 7230,
    })
    .unwrap();
    let mut feats = cat_ds.features.clone();
    for r in (0..cat_ds.n_rows).step_by(11) {
        feats[r * 10] = f32::NAN;
    }
    let tr = RowMajorView::try_new(&feats[..320 * 10], 320, 10).unwrap();
    let bg = RowMajorView::try_new(&feats[..48 * 10], 48, 10).unwrap();
    let te = RowMajorView::try_new(&feats[320 * 10..344 * 10], 24, 10).unwrap();

    let model = GbdtBooster::new(
        BoostingConfig::binary()
            .with_n_estimators(12)
            .with_learning_rate(0.12)
            .with_leaf_wise(9, Some(4))
            .with_min_child_samples(6)
            .with_reg_lambda(1.0)
            .with_threads(2)
            .with_deterministic(true),
    )
    .unwrap()
    .fit_row_major_f32_with_options(
        tr,
        &cat_ds.targets[..320],
        FitOptions::new().with_feature_kinds(&cat_ds.feature_kinds),
    )
    .unwrap();

    // 1a. LightGBM `.txt` import (ASCII-rounded covers conserved bottom-up) -> Linear & PathDependent.
    let lgb_txt = model.to_lightgbm_text().unwrap();
    let lgb_ens = TreeEnsemble::from_lightgbm_text(&lgb_txt).unwrap();
    let lgb_raw = lgb_ens.predict_block(te.into(), true, &pool_2t).unwrap();
    assert_shap_efficiency_and_parity(
        "interop-lgb-cat",
        &lgb_ens,
        te,
        &lgb_raw,
        &pool_1t,
        &pool_2t,
    );

    // 1b. XGBoost `.json` import (extended routing + `stats == None`):
    let xgb_json = model.to_xgboost_json().unwrap();
    let xgb_ens = TreeEnsemble::from_xgboost_json(&xgb_json).unwrap();
    assert!(xgb_ens.has_extended_routing());
    assert!(matches!(
        TreeShapExplainer::from_ensemble(&xgb_ens),
        Err(ArborError::InvalidData { .. })
    ));

    let xgb_raw = xgb_ens.predict_block(te.into(), true, &pool_2t).unwrap();

    // Exact Interventional TreeSHAP on `stats == None` XGBoost `.json`.
    let int_exp = InterventionalTreeShapExplainer::new(
        &xgb_ens,
        bg.into(),
        ParallelismConfig::new().with_threads(2),
    )
    .unwrap();
    let int_phi_1t = {
        let mut out = vec![0.0_f64; 24 * 11];
        let mut ws = int_exp.allocate_workspace(1).unwrap();
        int_exp
            .explain_block_with_workspace_into(te.into(), &mut out, &mut ws, &pool_1t)
            .unwrap();
        out
    };
    let int_phi_2t = {
        let mut out = vec![0.0_f64; 24 * 11];
        let mut ws = int_exp.allocate_workspace(2).unwrap();
        int_exp
            .explain_block_with_workspace_into(te.into(), &mut out, &mut ws, &pool_2t)
            .unwrap();
        out
    };
    for (idx, (&a, &b)) in int_phi_1t.iter().zip(&int_phi_2t).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "interventional 1T vs 2T mismatch at {idx}"
        );
    }
    for r in 0..24 {
        let sum: f64 = int_phi_2t[r * 11..(r + 1) * 11].iter().sum();
        assert!(
            (sum - xgb_raw[r]).abs() < 1e-11,
            "XGBoost Interventional efficiency failed at row {r}: diff={:e}",
            (sum - xgb_raw[r]).abs()
        );
    }

    // Empirical background-cover calibration unlocks O(TLD) Linear & PathDependent on XGBoost `.json`.
    let bg_lin = TreeShapExplainer::from_background_cover(
        &xgb_ens,
        bg.into(),
        TreeShapConfig::new()
            .with_algorithm(TreeShapAlgorithm::Linear)
            .with_threads(2),
        &pool_2t,
    )
    .unwrap();
    let bg_pd = TreeShapExplainer::from_background_cover(
        &xgb_ens,
        bg.into(),
        TreeShapConfig::new()
            .with_algorithm(TreeShapAlgorithm::PathDependent)
            .with_threads(2),
        &pool_2t,
    )
    .unwrap();
    let bg_phi_lin = bg_lin.explain_row_major_f32(te).unwrap();
    let bg_phi_pd = bg_pd.explain_row_major_f32(te).unwrap();
    for r in 0..24 {
        let sum: f64 = bg_phi_lin[r * 11..(r + 1) * 11].iter().sum();
        assert!(
            (sum - xgb_raw[r]).abs() < 1e-11,
            "XGBoost bg-cover efficiency failed at row {r}: diff={:e}",
            (sum - xgb_raw[r]).abs()
        );
        for j in 0..11 {
            assert!(
                (bg_phi_lin[r * 11 + j] - bg_phi_pd[r * 11 + j]).abs() < 1e-10,
                "XGBoost bg-cover Linear vs PD mismatch at row {r} col {j}"
            );
        }
    }

    // 2. Imported LightGBM `.txt` with MissingType::Zero (`FLAG_ZERO_AS_MISSING`, decision_type=6).
    let lgb_zero_txt = "\
tree
version=v4
num_class=1
num_tree_per_iteration=1
label_index=0
max_feature_idx=1
objective=regression
feature_names=f0 f1
feature_infos=none none

Tree=0
num_leaves=3
num_cat=0
split_feature=0 1
split_gain=2.0 1.0
threshold=-5.0 0.5
decision_type=6 2
left_child=-1 -2
right_child=1 -3
leaf_value=-10.0 2.0 8.0
leaf_weight=4.0 3.0 5.0
leaf_count=4 3 5
internal_value=0.0 0.0
internal_weight=12.0001 8.0002
internal_count=12 8
shrinkage=1

end of trees
";
    let lgb_zero_ens = TreeEnsemble::from_lightgbm_text(lgb_zero_txt).unwrap();
    assert!(lgb_zero_ens.has_extended_routing());
    let zero_probe = [
        0.0_f32,
        0.2,
        0.0,
        1.5,
        f32::NAN,
        0.0,
        -6.0,
        0.0,
        1.0,
        0.2,
        1.0,
        1.5,
    ];
    let zero_view = RowMajorView::try_new(&zero_probe, 6, 2).unwrap();
    let zero_raw = lgb_zero_ens
        .predict_block(zero_view.into(), true, &pool_2t)
        .unwrap();
    assert_shap_efficiency_and_parity(
        "interop-lgb-zero-as-missing",
        &lgb_zero_ens,
        zero_view,
        &zero_raw,
        &pool_1t,
        &pool_2t,
    );

    // 3. Multiclass (K = 4) XGBoost `.json` round-trip + Interventional Efficiency `< 1e-11`.
    let (mc_x, mc_y) = make_m7_multiclass_dataset(260, 6, 4, 7231);
    let mc_tr = RowMajorView::try_new(&mc_x[..220 * 6], 220, 6).unwrap();
    let mc_bg = RowMajorView::try_new(&mc_x[..32 * 6], 32, 6).unwrap();
    let mc_te = RowMajorView::try_new(&mc_x[220 * 6..236 * 6], 16, 6).unwrap();
    let mc_gbdt = GbdtBooster::new(
        BoostingConfig::multiclass(4)
            .with_n_estimators(6)
            .with_learning_rate(0.15)
            .with_leaf_wise(8, Some(4))
            .with_min_child_samples(5)
            .with_reg_lambda(1.0)
            .with_threads(2)
            .with_deterministic(true),
    )
    .unwrap()
    .fit_row_major_f32(mc_tr, &mc_y[..220])
    .unwrap();
    let mc_xgb_ens = TreeEnsemble::from_xgboost_json(&mc_gbdt.to_xgboost_json().unwrap()).unwrap();
    let mc_xgb_raw = mc_xgb_ens
        .predict_block(mc_te.into(), true, &pool_2t)
        .unwrap();
    let mc_int = InterventionalTreeShapExplainer::new(
        &mc_xgb_ens,
        mc_bg.into(),
        ParallelismConfig::new().with_threads(2),
    )
    .unwrap();
    let mc_int_phi = mc_int.explain_block(mc_te.into()).unwrap();
    for r in 0..16 {
        for k in 0..4 {
            let base = (r * 4 + k) * 7;
            let sum: f64 = mc_int_phi[base..base + 7].iter().sum();
            let pred = mc_xgb_raw[r * 4 + k];
            assert!(
                (sum - pred).abs() < 1e-11,
                "multiclass XGBoost Interventional efficiency failed at row {r} class {k}: diff={:e}",
                (sum - pred).abs()
            );
        }
    }
}

// Facade smoke test covering #4 (f64 targets & GradHessPrecision::F64), #8 (Mape,
// MulticlassOva, XeNdcg, BoostingType::Rf, BoostingType::Dart), #12 (leaf routing), #13 (rtol),
// #14 (into_ensemble), #15a (TrainingMemoryEstimate / estimate_training_bytes), and #17 (seq predict).
#[test]
fn facade_gbdt_f64_parity_leaf_routing_seq_and_memory_smoke() {
    use arborsum::prelude::*;

    // Verify all new core & GBDT re-exports (types, objectives, metrics, memory estimators).
    let _gh64 = GradHessF64::new(1.25, 0.5);
    assert_eq!(_gh64.grad, 1.25);
    let _objs: [&dyn Objective; 3] = [
        &MapeObjective,
        &MulticlassOvaObjective::try_new(3).unwrap(),
        &XeNdcgObjective::try_new(Some(5)).unwrap(),
    ];
    let _mets: [&dyn Metric; 3] = [
        &Mape,
        &MulticlassOvaLogLoss::new(3).unwrap(),
        &MulticlassError::new(3).unwrap(),
    ];

    let n_rows = 120usize;
    let n_cols = 4usize;
    let mut x = vec![0.0_f64; n_rows * n_cols];
    let mut y_reg = vec![0.0_f64; n_rows];
    let mut y_mc = vec![0.0_f64; n_rows];
    let mut y_rank = vec![0.0_f64; n_rows];
    for r in 0..n_rows {
        let a = (r as f64) / (n_rows as f64) - 0.5;
        let b = ((r * 7) % 19) as f64 / 19.0 - 0.5;
        x[r * n_cols] = a;
        x[r * n_cols + 1] = b;
        x[r * n_cols + 2] = a * b;
        x[r * n_cols + 3] = ((r % 5) as f64) * 0.2;
        y_reg[r] = 10.0 + 3.0 * a - 2.0 * b;
        y_mc[r] = (r % 3) as f64;
        y_rank[r] = (r % 4) as f64;
    }
    let tr = RowMajorView::try_new(&x[..96 * n_cols], 96, n_cols).unwrap();
    let va = RowMajorView::try_new(&x[96 * n_cols..], 24, n_cols).unwrap();

    // #4 + #13 (rtol) + #14 (into_ensemble) + #15a (memory estimate) + #12 (leaf routing) + #17 (seq).
    let cfg_f64 = BoostingConfig::l2()
        .with_n_estimators(16)
        .with_learning_rate(0.15)
        .with_leaf_wise(8, Some(4))
        .with_min_child_samples(4)
        .with_grad_hess_precision(GradHessPrecision::F64)
        .with_early_stopping_rounds(4)
        .with_threads(2)
        .with_deterministic(true);

    let est: TrainingMemoryEstimate = estimate_training_memory(96, n_cols, &cfg_f64).unwrap();
    assert_eq!(
        est.peak_quantize_and_fit_bytes,
        estimate_training_bytes(96, n_cols, &cfg_f64).unwrap()
    );
    let kinds = vec![FeatureKind::Numerical; n_cols];
    let (q_ds, _mappers) = arborsum::QuantizedDataset::from_row_major_f64(
        tr,
        &kinds,
        &cfg_f64.binning,
        &cfg_f64.determinism,
        &ThreadPool::new(1).unwrap(),
    )
    .unwrap();
    let q_est = estimate_quantized_training_memory(&q_ds, &cfg_f64).unwrap();
    assert!(q_est.peak_fit_quantized_bytes > 0);

    let mut tracker = EarlyStoppingTracker::with_rtol(2, false, 0.05).unwrap();
    assert_eq!(tracker.rtol(), 0.05);
    assert_eq!(tracker.record(0, 1.0).unwrap(), EarlyStopAction::Improved);
    assert_eq!(tracker.record(1, 0.98).unwrap(), EarlyStopAction::Continue);

    let eval_f64 = EvalSet::from_row_major_f64(va, &y_reg[96..]);
    let model_f64 = GbdtBooster::new(cfg_f64.clone())
        .unwrap()
        .fit_row_major_f64_with_options(
            tr,
            &y_reg[..96],
            FitOptions::new()
                .with_eval_set(eval_f64)
                .with_early_stopping_rtol(0.01),
        )
        .unwrap();

    let mut seq_preds = vec![0.0_f64; 24];
    model_f64
        .predict_row_major_f64_seq_into(va, false, &mut seq_preds)
        .unwrap();
    let batch_preds = model_f64.predict_row_major_f64(va).unwrap();
    for (&s, &b) in seq_preds.iter().zip(&batch_preds) {
        assert_eq!(s.to_bits(), b.to_bits());
    }
    assert!(
        arborsum::metrics::rmse_f64(&seq_preds, &y_reg[96..], None)
            .unwrap()
            .is_finite()
    );

    let tree0 = &model_f64.ensemble().flat_trees().unwrap()[0];
    assert_eq!(tree0.leaf_node_indices().len(), tree0.num_leaves() as usize);
    let mut leaf_ids = vec![0u32; 24];
    tree0
        .predict_leaf_block_seq_into(va.into(), &mut leaf_ids)
        .unwrap();
    let mut visited = Vec::with_capacity(24);
    tree0
        .visit_leaf_block_seq(va.into(), |row, lid| visited.push((row, lid)))
        .unwrap();
    assert_eq!(visited.len(), 24);
    for (r, &lid) in leaf_ids.iter().enumerate() {
        assert_eq!(visited[r], (r, lid));
        assert!(tree0.nodes()[tree0.leaf_node_indices()[lid as usize] as usize].is_leaf());
    }

    let ensemble: TreeEnsemble = model_f64.into_ensemble();
    let mut ens_seq = vec![0.0_f64; 24];
    ensemble
        .predict_block_seq_into(va.into(), false, &mut ens_seq)
        .unwrap();
    for (&a, &b) in ens_seq.iter().zip(&seq_preds) {
        assert_eq!(a.to_bits(), b.to_bits());
    }

    // #8: Mape, MulticlassOva, XeNdcg, BoostingType::Rf, BoostingType::Dart.
    let mape_model = GbdtBooster::new(
        BoostingConfig::mape()
            .with_n_estimators(6)
            .with_learning_rate(0.1)
            .with_leaf_wise(6, Some(3))
            .with_min_child_samples(4)
            .with_threads(1),
    )
    .unwrap()
    .fit_row_major_f64(tr, &y_reg[..96])
    .unwrap();
    assert!(
        arborsum::metrics::mape_f64(
            &mape_model.predict_row_major_f64(va).unwrap(),
            &y_reg[96..],
            None,
        )
        .unwrap()
        .is_finite()
    );

    let ova_model = GbdtBooster::new(
        BoostingConfig::multiclass_ova(3)
            .with_n_estimators(4)
            .with_learning_rate(0.1)
            .with_leaf_wise(6, Some(3))
            .with_min_child_samples(4)
            .with_threads(1),
    )
    .unwrap()
    .fit_row_major_f64(tr, &y_mc[..96])
    .unwrap();
    assert_eq!(ova_model.predict_row_major_f64(va).unwrap().len(), 24 * 3);

    let groups = vec![12u32; 8];
    let xendcg_model = GbdtBooster::new(
        BoostingConfig::xendcg()
            .with_n_estimators(4)
            .with_learning_rate(0.1)
            .with_leaf_wise(6, Some(3))
            .with_min_child_samples(4)
            .with_threads(1),
    )
    .unwrap()
    .fit_row_major_f64_with_options(tr, &y_rank[..96], FitOptions::new().with_groups(&groups))
    .unwrap();
    assert_eq!(xendcg_model.num_trees(), 4);

    let rf_mode = GbdtBooster::new(
        BoostingConfig::l2()
            .with_boosting(BoostingType::Rf)
            .with_n_estimators(6)
            .with_subsample(0.8)
            .with_colsample_bytree(0.75)
            .with_leaf_wise(6, Some(3))
            .with_min_child_samples(4)
            .with_threads(1),
    )
    .unwrap()
    .fit_row_major_f64(tr, &y_reg[..96])
    .unwrap();
    assert_eq!(rf_mode.num_trees(), 6);

    let dart_mode = GbdtBooster::new(
        BoostingConfig::l2()
            .with_boosting(BoostingType::Dart(DartConfig::default()))
            .with_n_estimators(6)
            .with_learning_rate(0.15)
            .with_leaf_wise(6, Some(3))
            .with_min_child_samples(4)
            .with_threads(1),
    )
    .unwrap()
    .fit_row_major_f64(tr, &y_reg[..96])
    .unwrap();
    assert_eq!(dart_mode.num_trees(), 6);
}

#[derive(Debug)]
struct FacadeVarianceSplitRule<'a> {
    y: &'a [f64],
}

impl arborsum::ExactSplitRule for FacadeVarianceSplitRule<'_> {
    type Scratch = f64;
    type Error = &'static str;

    fn make_scratch(
        &self,
        _max_node_samples: usize,
    ) -> std::result::Result<Self::Scratch, Self::Error> {
        Ok(0.0)
    }

    fn prepare_node(
        &self,
        node: &arborsum::NodeSplitContext<'_>,
        scratch: &mut Self::Scratch,
    ) -> std::result::Result<bool, Self::Error> {
        let mut sum = 0.0;
        for (&r, &w) in node.structure_rows.iter().zip(node.structure_weights) {
            sum += w * self.y[r as usize];
        }
        *scratch = sum;
        Ok(node.structure_rows.len() >= 2 * (node.min_samples_leaf as usize))
    }

    fn score_feature(
        &self,
        node: &arborsum::NodeSplitContext<'_>,
        feature: &arborsum::SortedNumericalFeature<'_>,
        scratch: &mut Self::Scratch,
    ) -> std::result::Result<Option<arborsum::NumericalSplitChoice>, Self::Error> {
        let total_y = *scratch;
        let total_w = node.total_weight;
        let min_leaf = node.min_samples_leaf as usize;
        let n_fin = feature.finite_local_order.len();
        let mut left_y = 0.0;
        let mut left_w = 0.0;
        let mut pos = 0usize;
        let mut best: Option<arborsum::NumericalSplitChoice> = None;

        for &cut_u32 in feature.distinct_cut_ends {
            let cut = cut_u32 as usize;
            while pos < cut {
                let lp = feature.finite_local_order[pos] as usize;
                let w = node.structure_weights[lp];
                left_w += w;
                left_y += w * self.y[node.structure_rows[lp] as usize];
                pos += 1;
            }
            if cut < min_leaf || n_fin - cut < min_leaf {
                continue;
            }
            let right_w = total_w - left_w;
            if left_w <= 0.0 || right_w <= 0.0 {
                continue;
            }
            let diff = left_y / left_w - (total_y - left_y) / right_w;
            let score = (left_w * right_w / total_w) * diff * diff;
            if best.is_none_or(|b| score > b.score) {
                best = Some(arborsum::NumericalSplitChoice {
                    finite_left_len: cut_u32,
                    missing_left: None,
                    score,
                });
            }
        }
        Ok(best)
    }
}

// Facade smoke test covering #6 (HonestConfig, ForestLeafMembership, SparseKernelWeights),
// #10 (SplitStrategy::Exact, ExactForestWorkspace), #11 (ExactSplitRule, ExactCustomForestBuilder),
// #17 (forest seq predict), and #18 (ClassificationCriterion::EntropyLn, node_impurities, bin_mappers).
#[test]
fn facade_forest_honest_exact_custom_entropy_ln_and_impurities_smoke() {
    use arborsum::prelude::*;

    let n_rows = 80usize;
    let n_cols = 3usize;
    let mut x = vec![0.0_f64; n_rows * n_cols];
    let mut y_reg = vec![0.0_f64; n_rows];
    let mut y_cls = vec![0.0_f64; n_rows];
    for r in 0..n_rows {
        let x0 = (r as f64) / (n_rows as f64) - 0.5;
        let x1 = ((r * 11) % 17) as f64 / 17.0 - 0.5;
        x[r * n_cols] = x0;
        x[r * n_cols + 1] = x1;
        x[r * n_cols + 2] = 0.0;
        y_reg[r] = 5.0 * x0 - 2.0 * x1;
        y_cls[r] = if x0 + 0.5 * x1 > 0.0 { 1.0 } else { 0.0 };
    }
    let tr = RowMajorView::try_new(&x[..64 * n_cols], 64, n_cols).unwrap();
    let te = RowMajorView::try_new(&x[64 * n_cols..], 16, n_cols).unwrap();

    // #6 + #10 + #17 + #18: Exact + Honest RandomForestRegressor + kernel weights + seq predict + node_impurities.
    let rf_exact = RandomForestRegressor::new(
        RandomForestConfig::default()
            .with_n_trees(8)
            .with_max_depth(4)
            .with_split_strategy(SplitStrategy::Exact)
            .with_honesty(HonestConfig::new(0.5))
            .with_leaf_membership(true)
            .with_grad_hess_precision(GradHessPrecision::F64)
            .with_threads(2)
            .with_seed(2020),
    )
    .unwrap()
    .fit_row_major_f64(tr, &y_reg[..64])
    .unwrap();
    assert!(rf_exact.bin_mappers().is_none());
    let membership: &ForestLeafMembership = rf_exact.leaf_membership().unwrap();
    assert_eq!(membership.n_trees(), 8);
    let exact_total_nodes: usize = rf_exact
        .ensemble()
        .flat_trees()
        .unwrap()
        .iter()
        .map(|t| t.nodes().len())
        .sum();
    assert_eq!(rf_exact.node_impurities().len(), exact_total_nodes);
    assert_eq!(
        rf_exact.tree_node_impurities(0).unwrap().len(),
        rf_exact.ensemble().flat_trees().unwrap()[0].nodes().len()
    );

    let kw: SparseKernelWeights = rf_exact.kernel_weights_block_seq(te.into()).unwrap();
    assert_eq!(kw.n_query_rows(), 16);
    for q in 0..16 {
        let (_idx, w) = kw.row(q).unwrap();
        let sum_w: f64 = w.iter().sum();
        assert!((sum_w - 1.0).abs() < 1e-12);
    }

    let mut rf_seq = vec![0.0_f64; 16];
    rf_exact
        .predict_row_major_f64_seq_into(te, &mut rf_seq)
        .unwrap();
    let rf_batch = rf_exact.predict_row_major_f64(te).unwrap();
    for (&s, &b) in rf_seq.iter().zip(&rf_batch) {
        assert_eq!(s.to_bits(), b.to_bits());
    }

    // #18: ClassificationCriterion::EntropyLn + bin_mappers Some on Histogram strategy.
    let rf_ent_ln = RandomForestClassifier::new(
        RandomForestConfig::default()
            .with_n_trees(8)
            .with_max_depth(4)
            .with_threads(2)
            .with_seed(2021),
        ClassificationCriterion::EntropyLn,
    )
    .unwrap()
    .fit_row_major_f64(tr, &y_cls[..64])
    .unwrap();
    assert!(rf_ent_ln.bin_mappers().is_some());
    let ent_total_nodes: usize = rf_ent_ln
        .ensemble()
        .flat_trees()
        .unwrap()
        .iter()
        .map(|t| t.nodes().len())
        .sum();
    assert_eq!(rf_ent_ln.node_impurities().len(), ent_total_nodes);
    assert_eq!(
        rf_ent_ln.tree_node_impurities(0).unwrap().len(),
        rf_ent_ln.ensemble().flat_trees().unwrap()[0].nodes().len()
    );

    // #11: ExactSplitRule + ExactCustomForestBuilder + TreeSampleSplit + FittedExactCustomForest.
    let s_rows: Vec<u32> = (0..32u32).collect();
    let e_rows: Vec<u32> = (32..64u32).collect();
    let splits = [
        TreeSampleSplit::Honest {
            structure_rows: &s_rows,
            estimation_rows: &e_rows,
        },
        TreeSampleSplit::Honest {
            structure_rows: &e_rows,
            estimation_rows: &s_rows,
        },
    ];
    let rule = FacadeVarianceSplitRule { y: &y_reg[..64] };
    let custom_fit: std::result::Result<FittedExactCustomForest, CustomFitError<&'static str>> =
        ExactCustomForestBuilder::new(2)
            .with_max_depth(3)
            .with_min_samples_leaf(4)
            .with_leaf_membership(true)
            .with_threads(1)
            .fit_block(tr.into(), &splits, &rule, None, Some(&y_reg[..64]));
    let custom = custom_fit.unwrap();
    assert_eq!(custom.num_trees(), 2);
    assert!(custom.leaf_membership().is_some());
    let custom_kw = custom.kernel_weights_block_seq(te.into()).unwrap();
    assert_eq!(custom_kw.n_query_rows(), 16);
    let (ens, mem_opt, imps) = custom.into_parts();
    assert_eq!(ens.num_trees(), 2);
    assert!(mem_opt.is_some());
    assert_eq!(imps.len(), 3);
}

// v0.3 facade smoke tests using strictly `arborsum::*` and `arborsum::prelude::*`.
struct FacadeHistMseRule;

impl arborsum::prelude::HistogramSplitRule<()> for FacadeHistMseRule {
    type Scratch = ();
    type Error = std::convert::Infallible;

    fn make_scratch(&self, _max_bins: usize) -> std::result::Result<(), Self::Error> {
        Ok(())
    }

    fn score_histogram(
        &self,
        node: &arborsum::prelude::HistogramNodeContext<'_>,
        feature: &arborsum::prelude::FeatureHistogramView<'_>,
        _ctx: &(),
        _cat_bitset_out: &mut [u64],
        _scratch: &mut Self::Scratch,
    ) -> std::result::Result<Option<arborsum::prelude::HistogramSplitChoice>, Self::Error> {
        let k_fin = feature.meta.num_non_missing_bins() as usize;
        if k_fin < 2 {
            return Ok(None);
        }
        let mut best: Option<arborsum::prelude::HistogramSplitChoice> = None;
        let mut gl = 0.0_f64;
        let mut hl = 0.0_f64;
        let mut nl = 0u32;
        let total_n = node.structure_rows.len() as u32;
        for b in 0..(k_fin - 1) {
            gl += feature.bins[b].sum_grad;
            hl += feature.bins[b].sum_hess;
            nl += feature.counts[b];
            let nr = total_n.saturating_sub(nl);
            if nl < node.min_samples_leaf || nr < node.min_samples_leaf {
                continue;
            }
            let gr = node.sum_grad - gl;
            let hr = node.sum_hess - hl;
            if hl <= 0.0 || hr <= 0.0 {
                continue;
            }
            let mu_l = gl / hl;
            let mu_r = gr / hr;
            let diff = mu_l - mu_r;
            let score = (hl * hr) / (node.sum_hess * node.root_weight) * diff * diff;
            if score >= node.min_split_score && best.is_none_or(|prev| score > prev.score) {
                best = Some(arborsum::prelude::HistogramSplitChoice {
                    kind: arborsum::prelude::HistogramSplitKind::Numerical {
                        threshold_bin: b as u16,
                    },
                    default_left: None,
                    score,
                });
            }
        }
        Ok(best)
    }
}

#[test]
fn v03_facade_oblivious_vector_leaf_objectives_continuation_and_forest_substrate() {
    use arborsum::prelude::*;

    assert_eq!(MAX_OBLIVIOUS_DEPTH, 16);

    // Deterministic synthetic data (160 rows x 4 features).
    let n_rows = 160usize;
    let n_train = 128usize;
    let n_test = n_rows - n_train;
    let n_cols = 4usize;
    let mut x = vec![0.0_f32; n_rows * n_cols];
    let mut y_reg = vec![0.0_f32; n_rows];
    let mut y_pos = vec![0.0_f32; n_rows];
    let mut y_mc = vec![0.0_f32; n_rows];
    let mut y_multi = vec![0.0_f32; n_rows * 3];

    for r in 0..n_rows {
        let t = (r as f64) / (n_rows as f64) * 4.0 - 2.0;
        let x0 = t as f32;
        let x1 = (((r * 13) % 29) as f32 / 29.0) * 3.0 - 1.5;
        let x2 = (((r * 7) % 19) as f32 / 19.0) * 2.0 - 1.0;
        let x3 = (((r * 11) % 23) as f32 / 23.0) - 0.5;
        x[r * n_cols] = x0;
        x[r * n_cols + 1] = x1;
        x[r * n_cols + 2] = x2;
        x[r * n_cols + 3] = x3;

        let s = 1.6 * f64::from(x0) - 1.1 * f64::from(x1) + 0.5 * f64::from(x2);
        y_reg[r] = s as f32;
        y_pos[r] = ((0.3 * s).clamp(-2.0, 2.0).exp() * 2.0 + 0.5) as f32;
        y_mc[r] = if s < -0.9 {
            0.0
        } else if s < 0.0 {
            1.0
        } else if s < 0.9 {
            2.0
        } else {
            3.0
        };
        y_multi[r * 3] = s as f32;
        y_multi[r * 3 + 1] = (0.7 * s + 0.6 * f64::from(x2)) as f32;
        y_multi[r * 3 + 2] = (-0.5 * s + 0.8 * f64::from(x3)) as f32;
    }

    let tr_view = RowMajorView::try_new(&x[..n_train * n_cols], n_train, n_cols).unwrap();
    let te_view = RowMajorView::try_new(&x[n_train * n_cols..], n_test, n_cols).unwrap();
    let pool_1t = ThreadPool::new(1).unwrap();
    let pool_2t = ThreadPool::new(2).unwrap();

    // 1. Oblivious + VectorLeaf Multiclass GBDT: fit, predict, TreeSHAP, .arbor v3 & JSON v3 round-trip.
    let ob_cfg = BoostingConfig::multiclass(4)
        .with_oblivious(4)
        .with_multi_output_strategy(MultiOutputStrategy::VectorLeaf)
        .with_n_estimators(12)
        .with_learning_rate(0.15)
        .with_min_child_samples(4)
        .with_deterministic(true)
        .with_threads(2)
        .with_seed(301);
    let ob_model = GbdtBooster::new(ob_cfg)
        .unwrap()
        .fit_row_major_f32(tr_view, &y_mc[..n_train])
        .unwrap();
    assert!(matches!(
        ob_model.ensemble().tree_storage(),
        EnsembleTrees::Oblivious(_)
    ));
    let ob_trees: &[ObliviousTree] = ob_model.ensemble().oblivious_trees().unwrap();
    assert_eq!(ob_trees.len(), 12);
    let _split_ref: &ObliviousSplit = &ob_trees[0].splits()[0];
    let _stat_ref: &ObliviousLeafStat = &ob_trees[0].leaf_stats().unwrap()[0];

    let ob_raw = ob_model.predict_raw_row_major_f32(te_view).unwrap();
    assert_eq!(ob_raw.len(), n_test * 4);
    let ob_arbor = ob_model.to_arbor_bytes();
    let ob_dec = GbdtModel::from_arbor_bytes(&ob_arbor).unwrap();
    assert_eq!(ob_dec, ob_model);
    let ob_json = ob_model.to_json_string().unwrap();
    let ob_json_dec = GbdtModel::from_json_str(&ob_json).unwrap();
    assert_eq!(ob_json_dec, ob_model);

    let ob_shap = TreeShapExplainer::new(
        ob_model.ensemble(),
        TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::Linear),
    )
    .unwrap();
    let shap_len = ShapOutputLayout {
        n_rows: n_test,
        n_features: n_cols,
    }
    .checked_multi_output_buffer_len(4)
    .unwrap();
    let mut phi_1t = vec![0.0_f64; shap_len];
    let mut phi_2t = vec![0.0_f64; shap_len];
    ob_shap
        .explain_block_into(te_view.into(), &mut phi_1t, &pool_1t)
        .unwrap();
    ob_shap
        .explain_block_into(te_view.into(), &mut phi_2t, &pool_2t)
        .unwrap();
    for (&a, &b) in phi_1t.iter().zip(&phi_2t) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    let stride = n_cols + 1;
    for r in 0..n_test {
        for k in 0..4 {
            let base = (r * 4 + k) * stride;
            let sum: f64 = phi_1t[base..base + stride].iter().sum();
            assert!((sum - ob_raw[r * 4 + k]).abs() < 1e-10);
        }
    }

    // 2. Gamma, MultiRMSE, MultiQuantile, NormalNLL via facade prelude.
    let _scratch_obj = ObjectiveScratch::default();
    let _scratch_eval = EvalScratch::default();
    let _obj_gamma = GammaObjective;
    let _obj_mrmse = MultiRmseObjective::try_new(3).unwrap();
    let _obj_mq = MultiQuantileObjective::try_new(vec![0.1, 0.5, 0.9]).unwrap();
    let _obj_nnll = NormalNllObjective;

    let gamma_model = GbdtBooster::new(
        BoostingConfig::gamma()
            .with_n_estimators(10)
            .with_learning_rate(0.1)
            .with_min_child_samples(4)
            .with_threads(2),
    )
    .unwrap()
    .fit_row_major_f32(tr_view, &y_pos[..n_train])
    .unwrap();
    let gamma_raw = gamma_model.predict_raw_row_major_f32(te_view).unwrap();
    let gamma_dev = GammaDeviance
        .evaluate(
            &gamma_raw,
            &arborsum::EvalTargets::new(&y_pos[n_train..]),
            &pool_1t,
        )
        .unwrap();
    assert!(gamma_dev.is_finite() && gamma_dev >= 0.0);

    let mrmse_model = GbdtBooster::new(
        BoostingConfig::multi_rmse(3)
            .with_multi_output_strategy(MultiOutputStrategy::VectorLeaf)
            .with_n_estimators(10)
            .with_learning_rate(0.1)
            .with_min_child_samples(4)
            .with_threads(2),
    )
    .unwrap()
    .fit_row_major_f32(tr_view, &y_multi[..n_train * 3])
    .unwrap();
    let mrmse_raw = mrmse_model.predict_raw_row_major_f32(te_view).unwrap();
    let mrmse_val = MultiRmse::new(3)
        .unwrap()
        .evaluate(
            &mrmse_raw,
            &arborsum::EvalTargets::new(&y_multi[n_train * 3..]),
            &pool_1t,
        )
        .unwrap();
    assert!(mrmse_val.is_finite() && mrmse_val >= 0.0);

    let mq_model = GbdtBooster::new(
        BoostingConfig::multi_quantile(vec![0.1, 0.5, 0.9])
            .with_multi_output_strategy(MultiOutputStrategy::VectorLeaf)
            .with_n_estimators(10)
            .with_learning_rate(0.1)
            .with_min_child_samples(4)
            .with_threads(2),
    )
    .unwrap()
    .fit_row_major_f32(tr_view, &y_reg[..n_train])
    .unwrap();
    let mq_raw = mq_model.predict_raw_row_major_f32(te_view).unwrap();
    let mq_loss = MultiPinball::new(vec![0.1, 0.5, 0.9])
        .unwrap()
        .evaluate(
            &mq_raw,
            &arborsum::EvalTargets::new(&y_reg[n_train..]),
            &pool_1t,
        )
        .unwrap();
    assert!(mq_loss.is_finite() && mq_loss >= 0.0);

    let nnll_model = GbdtBooster::new(
        BoostingConfig::normal_nll()
            .with_multi_output_strategy(MultiOutputStrategy::VectorLeaf)
            .with_n_estimators(10)
            .with_learning_rate(0.1)
            .with_min_child_samples(4)
            .with_threads(2),
    )
    .unwrap()
    .fit_row_major_f32(tr_view, &y_reg[..n_train])
    .unwrap();
    let nnll_raw = nnll_model.predict_raw_row_major_f32(te_view).unwrap();
    let nnll_loss = NormalNll
        .evaluate(
            &nnll_raw,
            &arborsum::EvalTargets::new(&y_reg[n_train..]),
            &pool_1t,
        )
        .unwrap();
    assert!(nnll_loss.is_finite());

    // 3. fit_continue + with_train_rows + EvalFeatures::QuantizedSubset + predict_leaf_matrix + predict_block_with_range.
    let full_view = RowMajorView::try_new(&x, n_rows, n_cols).unwrap();
    let kinds = vec![FeatureKind::Numerical; n_cols];
    let (qds, mappers) = arborsum::QuantizedDataset::from_block(
        full_view.into(),
        &kinds,
        &BinningConfig::default(),
        &DeterminismConfig::default(),
        &pool_2t,
    )
    .unwrap();
    let train_rows: Vec<u32> = (0..n_train as u32).collect();
    let val_rows: Vec<u32> = (n_train as u32..n_rows as u32).collect();

    let cont_cfg = BoostingConfig::l2()
        .with_n_estimators(10)
        .with_learning_rate(0.1)
        .with_min_child_samples(4)
        .with_deterministic(true)
        .with_threads(2)
        .with_seed(302);
    let eval_sub = EvalSet::from_quantized_subset(&qds, &val_rows, &y_reg[n_train..]);
    let full_10 = GbdtBooster::new(cont_cfg.clone())
        .unwrap()
        .fit_quantized_with_options(
            &qds,
            &mappers,
            &y_reg[..n_train],
            FitOptions::new()
                .with_train_rows(&train_rows)
                .with_eval_set(eval_sub),
        )
        .unwrap();
    let first_5 = GbdtBooster::new(cont_cfg.clone().with_n_estimators(5))
        .unwrap()
        .fit_quantized_with_options(
            &qds,
            &mappers,
            &y_reg[..n_train],
            FitOptions::new().with_train_rows(&train_rows),
        )
        .unwrap();
    let cont_10 = GbdtBooster::new(cont_cfg)
        .unwrap()
        .fit_continue_with_options(
            &first_5,
            &qds,
            &mappers,
            &y_reg[..n_train],
            5,
            FitOptions::new().with_train_rows(&train_rows),
        )
        .unwrap();
    assert_eq!(full_10.ensemble(), cont_10.ensemble());

    let mut leaf_mat = vec![0u32; n_test * 10];
    cont_10
        .predict_leaf_matrix_into(te_view.into(), &mut leaf_mat, &pool_2t)
        .unwrap();
    let mut range_out = vec![0.0_f64; n_test];
    cont_10
        .predict_block_with_range_into(te_view.into(), 0..5, false, &mut range_out, &pool_2t)
        .unwrap();
    let first_5_preds = first_5.predict_row_major_f32(te_view).unwrap();
    for (&r, &p) in range_out.iter().zip(&first_5_preds) {
        assert_eq!(r.to_bits(), p.to_bits());
    }

    // 4. Exact ExtraTrees (Regressor & Classifier).
    let et_reg = ExtraTreesRegressor::new(
        ExtraTreesConfig::default()
            .with_n_trees(12)
            .with_max_depth(5)
            .with_split_strategy(SplitStrategy::Exact)
            .with_threads(2)
            .with_seed(303),
    )
    .unwrap()
    .fit_row_major_f32(tr_view, &y_reg[..n_train])
    .unwrap();
    assert!(
        et_reg
            .predict_row_f32(&x[n_train * n_cols..(n_train + 1) * n_cols])
            .unwrap()
            .is_finite()
    );

    let et_clf = ExtraTreesClassifier::new(
        ExtraTreesConfig::default()
            .with_n_trees(12)
            .with_max_depth(5)
            .with_split_strategy(SplitStrategy::Exact)
            .with_threads(2)
            .with_seed(304),
        ClassificationCriterion::Gini,
    )
    .unwrap()
    .fit_row_major_f32(tr_view, &y_mc[..n_train])
    .unwrap();
    assert_eq!(et_clf.num_classes(), 4);

    // 5. HistogramCustomForestBuilder with IdentityRelabeler.
    let y_tr_f64: Vec<f64> = y_reg[..n_train].iter().map(|&v| f64::from(v)).collect();
    let hcf: FittedHistogramCustomForest = HistogramCustomForestBuilder::new(8)
        .with_max_depth(4)
        .with_min_samples_leaf(4)
        .with_leaf_membership(true)
        .with_threads(2)
        .with_seed(305)
        .fit_block(
            tr_view.into(),
            &FacadeHistMseRule,
            &IdentityRelabeler,
            &(),
            ForestFitOptions::new(),
            Some(&y_tr_f64),
        )
        .unwrap();
    assert_eq!(hcf.num_trees(), 8);
    assert!(hcf.leaf_membership().is_some());

    // 6. SamplingStrategy::Clustered + HonestConfig + paired_group_size + TreeGroupProvenance + weighted_quantiles_into.
    let cluster_ids: Vec<u32> = (0..n_train).map(|i| (i / 4) as u32).collect();
    let strategy = SamplingStrategy::Clustered { cluster_ids };
    let clustered_rf = RandomForestRegressor::new(
        RandomForestConfig::default()
            .with_n_trees(12)
            .with_max_depth(4)
            .with_min_samples_leaf(2)
            .with_bootstrap(false)
            .with_max_samples(SubsampleSpec::Fraction(0.5))
            .with_honesty(HonestConfig::new(0.5))
            .with_paired_group_size(2)
            .with_leaf_membership(true)
            .with_threads(2)
            .with_seed(306),
    )
    .unwrap()
    .fit_block(
        tr_view.into(),
        &y_reg[..n_train],
        ForestFitOptions::new().with_sampling_strategy(&strategy),
    )
    .unwrap();
    let prov: &TreeGroupProvenance = clustered_rf.group_provenance().unwrap();
    assert_eq!(prov.n_trees(), 12);
    assert_eq!(prov.paired_group_size(), 2);
    assert_eq!(prov.n_groups(), 6);

    let kw = clustered_rf
        .kernel_weights_block_with_pool(te_view.into(), &pool_2t)
        .unwrap();
    let alphas = [0.1_f64, 0.5, 0.9];
    let mut q_seq = vec![0.0_f64; n_test * alphas.len()];
    let mut q_par = vec![0.0_f64; n_test * alphas.len()];
    let mut q_ws = WeightedQuantileWorkspace::try_new(kw.max_row_nnz().max(1), 1).unwrap();
    kw.weighted_quantiles_seq_into_with_workspace(&y_tr_f64, &alphas, &mut q_seq, &mut q_ws)
        .unwrap();
    kw.weighted_quantiles_into(&y_tr_f64, &alphas, &mut q_par, &pool_2t)
        .unwrap();
    for (&a, &b) in q_seq.iter().zip(&q_par) {
        assert_eq!(a.to_bits(), b.to_bits());
        assert!(a.is_finite());
    }
    for r in 0..n_test {
        assert!(q_par[r * 3] <= q_par[r * 3 + 1] + 1e-12);
        assert!(q_par[r * 3 + 1] <= q_par[r * 3 + 2] + 1e-12);
    }
}

#[test]
fn wave6_facade_workspace_reexports_and_zero_ulp_parity() {
    use arborsum::prelude::*;

    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<arborsum::KernelWeightsWorkspace>();
    assert_send_sync::<KernelWeightsWorkspace>();
    assert_send_sync::<SparseKernelWeights>();
    assert_send_sync::<ShapWorkspace>();

    let n_train = 64usize;
    let n_test = 16usize;
    let n_cols = 5usize;
    let mut rng = Xoshiro256PlusPlus::from_seed(0x06C0_FACA_DE01);
    let mut x_tr = vec![0.0_f32; n_train * n_cols];
    let mut y_tr = vec![0.0_f32; n_train];
    let mut y_mc = vec![0.0_f32; n_train];
    for r in 0..n_train {
        let mut s = 0.0_f64;
        for c in 0..n_cols {
            let v = (rng.next_f64() - 0.5) * 3.0;
            x_tr[r * n_cols + c] = v as f32;
            s += match c {
                0 => 1.8 * v,
                1 => -1.3 * v,
                2 => 0.6 * v * v,
                _ => 0.1 * v,
            };
        }
        y_tr[r] = s as f32;
        y_mc[r] = if s < -0.8 {
            0.0
        } else if s < 0.8 {
            1.0
        } else {
            2.0
        };
    }
    let mut x_te = vec![0.0_f32; n_test * n_cols];
    for v in &mut x_te {
        *v = ((rng.next_f64() - 0.5) * 3.0) as f32;
    }

    let tr_view = RowMajorView::try_new(&x_tr, n_train, n_cols).unwrap();
    let te_view = RowMajorView::try_new(&x_te, n_test, n_cols).unwrap();
    let pool_2t = ThreadPool::new(2).unwrap();

    // 1. Forest `KernelWeightsWorkspace` + `SparseKernelWeights::with_capacity` via L2 facade.
    let rf = RandomForestRegressor::new(
        RandomForestConfig::default()
            .with_n_trees(12)
            .with_max_depth(5)
            .with_min_samples_leaf(3)
            .with_bootstrap(false)
            .with_max_samples(SubsampleSpec::Fraction(0.6))
            .with_honesty(HonestConfig::new(0.5))
            .with_leaf_membership(true)
            .with_threads(2)
            .with_seed(601),
    )
    .unwrap()
    .fit_row_major_f32(tr_view, &y_tr)
    .unwrap();

    let kw_ref = rf
        .kernel_weights_block_with_pool(te_view.into(), &pool_2t)
        .unwrap();
    let mut kw_ws_1t: KernelWeightsWorkspace =
        rf.allocate_kernel_weights_workspace(n_test, 1).unwrap();
    let mut kw_ws_2t: KernelWeightsWorkspace =
        KernelWeightsWorkspace::try_for_membership(rf.leaf_membership().unwrap(), n_test, 2)
            .unwrap();
    let mut kw_seq = SparseKernelWeights::with_capacity(n_test, kw_ref.nnz(), n_train);
    let mut kw_par = SparseKernelWeights::with_capacity(n_test, kw_ref.nnz(), n_train);

    rf.kernel_weights_block_seq_with_workspace_into(te_view.into(), &mut kw_ws_1t, &mut kw_seq)
        .unwrap();
    rf.kernel_weights_block_with_workspace_into(
        te_view.into(),
        &mut kw_ws_2t,
        &mut kw_par,
        &pool_2t,
    )
    .unwrap();

    assert_eq!(kw_seq.indptr(), kw_ref.indptr());
    assert_eq!(kw_seq.indices(), kw_ref.indices());
    assert_eq!(kw_par.indptr(), kw_ref.indptr());
    assert_eq!(kw_par.indices(), kw_ref.indices());
    for ((&a, &b), &c) in kw_seq
        .values()
        .iter()
        .zip(kw_par.values())
        .zip(kw_ref.values())
    {
        assert_eq!(a.to_bits(), c.to_bits());
        assert_eq!(b.to_bits(), c.to_bits());
    }

    // 2. TreeSHAP `allocate_interaction_workspace`, `explain_interactions_block*_with_workspace_into`,
    //    and `explain_interactions_row_f32_into` via L2 facade on both FlatTree and Oblivious VL.
    let flat_model = GbdtBooster::new(
        BoostingConfig::l2()
            .with_leaf_wise(8, Some(4))
            .with_n_estimators(8)
            .with_learning_rate(0.15)
            .with_min_child_samples(4)
            .with_deterministic(true)
            .with_threads(2)
            .with_seed(602),
    )
    .unwrap()
    .fit_row_major_f32(tr_view, &y_tr)
    .unwrap();

    let ob_vl_model = GbdtBooster::new(
        BoostingConfig::multiclass(3)
            .with_oblivious(4)
            .with_multi_output_strategy(MultiOutputStrategy::VectorLeaf)
            .with_n_estimators(6)
            .with_learning_rate(0.15)
            .with_min_child_samples(4)
            .with_deterministic(true)
            .with_threads(2)
            .with_seed(603),
    )
    .unwrap()
    .fit_row_major_f32(tr_view, &y_mc)
    .unwrap();

    for ens in [flat_model.ensemble(), ob_vl_model.ensemble()] {
        let k_out = ens.num_outputs();
        let exp = TreeShapExplainer::from_ensemble(ens).unwrap();
        let layout = ShapInteractionLayout {
            n_rows: n_test,
            n_features: n_cols,
            num_outputs: k_out,
        };
        let buf_len = layout.checked_buffer_len().unwrap();
        let row_stride = k_out * (n_cols * n_cols + 1);

        let mut out_ref = vec![0.0_f64; buf_len];
        let mut out_seq = vec![0.0_f64; buf_len];
        let mut out_par = vec![0.0_f64; buf_len];
        let mut ws_1t = exp.allocate_interaction_workspace(1).unwrap();
        let mut ws_2t = exp.allocate_interaction_workspace(2).unwrap();

        exp.explain_interactions_block_into(te_view.into(), &mut out_ref, &pool_2t)
            .unwrap();
        exp.explain_interactions_block_seq_with_workspace_into(
            te_view.into(),
            &mut out_seq,
            &mut ws_1t,
        )
        .unwrap();
        exp.explain_interactions_block_with_workspace_into(
            te_view.into(),
            &mut out_par,
            &mut ws_2t,
            &pool_2t,
        )
        .unwrap();

        for ((&a, &b), &c) in out_seq.iter().zip(&out_par).zip(&out_ref) {
            assert_eq!(a.to_bits(), c.to_bits());
            assert_eq!(b.to_bits(), c.to_bits());
        }

        // Single-row f32 interaction helper matches block row 0 bit-for-bit.
        let mut row0_f32 = vec![0.0_f64; row_stride];
        exp.explain_interactions_row_f32_into(&x_te[..n_cols], &mut row0_f32)
            .unwrap();
        for (&a, &b) in row0_f32.iter().zip(&out_ref[..row_stride]) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}
