//! Universal TreeSHAP explainability and LightGBM/XGBoost model interoperability showcase.
//!
//! Demonstrates:
//! 1. Exact Gauss-Legendre Linear (`O(TLD)`) vs Path-Dependent (`O(TLD^2)`) TreeSHAP + pairwise
//!    SHAP interactions on a categorical GBDT model with missing values.
//! 2. Multiclass Random Forest TreeSHAP verifying `sum_c phi_{j, c} == 0`.
//! 3. LightGBM `.txt` and XGBoost `.json` export/import explained via `TreeShapExplainer`,
//!    `InterventionalTreeShapExplainer`, and `TreeShapExplainer::from_background_cover`.
//!
//! Run with: `cargo run --example interop_and_shap`

#![forbid(unsafe_code)]

use arborsum::core::Xoshiro256PlusPlus;
use arborsum::core::synthetic::{SyntheticDataset, SyntheticSpec, WorkloadKind, WorkloadScale};
use arborsum::prelude::*;

fn max_efficiency_residual(
    shap_values: &[f64],
    raw_preds: &[f64],
    n_rows: usize,
    n_features: usize,
    num_outputs: usize,
) -> f64 {
    let stride = n_features + 1;
    let mut max_err = 0.0_f64;
    for r in 0..n_rows {
        for k in 0..num_outputs {
            let base = (r * num_outputs + k) * stride;
            let sum: f64 = shap_values[base..base + stride].iter().sum();
            let pred = raw_preds[r * num_outputs + k];
            max_err = max_err.max((sum - pred).abs());
        }
    }
    max_err
}

fn main() -> arborsum::Result<()> {
    let pool = ThreadPool::new(2)?;

    // 1. Train a categorical binary GBDT with NaN missing values.
    let cat_ds = SyntheticDataset::generate(&SyntheticSpec {
        kind: WorkloadKind::CategoricalRich,
        scale: WorkloadScale::Smoke,
        n_rows: 500,
        n_cols: 10,
        seed: 707,
    })?;
    let mut feats = cat_ds.features.clone();
    for r in (0..cat_ds.n_rows).step_by(13) {
        feats[r * cat_ds.n_cols] = f32::NAN;
    }
    let split = 400usize;
    let train_view = RowMajorView::try_new(&feats[..split * cat_ds.n_cols], split, cat_ds.n_cols)?;
    let test_rows = 32usize;
    let test_view = RowMajorView::try_new(
        &feats[split * cat_ds.n_cols..(split + test_rows) * cat_ds.n_cols],
        test_rows,
        cat_ds.n_cols,
    )?;

    let cfg = BoostingConfig::binary()
        .with_n_estimators(16)
        .with_learning_rate(0.12)
        .with_leaf_wise(9, Some(4))
        .with_min_child_samples(6)
        .with_reg_lambda(1.0)
        .with_threads(2)
        .with_seed(707)
        .with_deterministic(true);

    let gbdt = GbdtBooster::new(cfg)?.fit_row_major_f32_with_options(
        train_view,
        &cat_ds.targets[..split],
        FitOptions::new().with_feature_kinds(&cat_ds.feature_kinds),
    )?;

    let exp_lin = TreeShapExplainer::new(
        gbdt.ensemble(),
        TreeShapConfig::new()
            .with_algorithm(TreeShapAlgorithm::Linear)
            .with_threads(2),
    )?;
    let exp_pd = TreeShapExplainer::new(
        gbdt.ensemble(),
        TreeShapConfig::new()
            .with_algorithm(TreeShapAlgorithm::PathDependent)
            .with_threads(2),
    )?;

    let layout = ShapOutputLayout {
        n_rows: test_rows,
        n_features: cat_ds.n_cols,
    };
    let mut phi_lin = vec![0.0_f64; layout.checked_buffer_len()?];
    let mut phi_pd = vec![0.0_f64; layout.checked_buffer_len()?];
    let mut ws_lin = exp_lin.allocate_workspace(2)?;
    let mut ws_pd = exp_pd.allocate_workspace(2)?;
    exp_lin.explain_block_with_workspace_into(
        test_view.into(),
        &mut phi_lin,
        &mut ws_lin,
        &pool,
    )?;
    exp_pd.explain_block_with_workspace_into(test_view.into(), &mut phi_pd, &mut ws_pd, &pool)?;

    let raw_gbdt = gbdt.predict_raw_row_major_f32(test_view)?;
    let eff_gbdt = max_efficiency_residual(&phi_lin, &raw_gbdt, test_rows, cat_ds.n_cols, 1);
    let lin_vs_pd = phi_lin
        .iter()
        .zip(&phi_pd)
        .fold(0.0_f64, |acc, (a, b)| acc.max((a - b).abs()));

    // Pairwise SHAP interactions on first 4 rows.
    let small_view = RowMajorView::try_new(
        &feats[split * cat_ds.n_cols..(split + 4) * cat_ds.n_cols],
        4,
        cat_ds.n_cols,
    )?;
    let inter = exp_lin.explain_interactions_block(small_view.into())?;
    let p = cat_ds.n_cols;
    let mut max_row_sum_diff = 0.0_f64;
    for r in 0..4 {
        let base_i = r * (p * p + 1);
        let base_m = r * (p + 1);
        for i in 0..p {
            let row_sum: f64 = inter[base_i + i * p..base_i + (i + 1) * p].iter().sum();
            max_row_sum_diff = max_row_sum_diff.max((row_sum - phi_lin[base_m + i]).abs());
        }
    }

    println!("=== Part 1: Categorical GBDT TreeSHAP & Interactions ===");
    println!(
        "Efficiency max residual={eff_gbdt:.3e}, Linear vs PathDependent max diff={lin_vs_pd:.3e}, Interaction row-sum diff={max_row_sum_diff:.3e}"
    );

    // 2. Multiclass Random Forest (K = 3) TreeSHAP verifying sum_c phi_{j, c} == 0.
    let mut rng = Xoshiro256PlusPlus::from_seed(808);
    let (n_mc, p_mc, k_mc) = (240usize, 5usize, 3usize);
    let mut mc_x = vec![0.0_f32; n_mc * p_mc];
    let mut mc_y = vec![0.0_f32; n_mc];
    for r in 0..n_mc {
        let cls = r % k_mc;
        let angle = (cls as f64) * (2.0 * core::f64::consts::PI / (k_mc as f64));
        let (z0, z1) = rng.next_normal_pair();
        mc_x[r * p_mc] = (2.0 * angle.cos() + 0.5 * z0) as f32;
        mc_x[r * p_mc + 1] = (2.0 * angle.sin() + 0.5 * z1) as f32;
        for c in 2..p_mc {
            let (z, _) = rng.next_normal_pair();
            mc_x[r * p_mc + c] = z as f32;
        }
        mc_y[r] = cls as f32;
    }
    let mc_tr = RowMajorView::try_new(&mc_x[..200 * p_mc], 200, p_mc)?;
    let mc_te = RowMajorView::try_new(&mc_x[200 * p_mc..], 40, p_mc)?;
    let rf_mc = RandomForestClassifier::new(
        RandomForestConfig::default()
            .with_n_trees(16)
            .with_max_depth(6)
            .with_threads(2)
            .with_seed(808),
        ClassificationCriterion::Gini,
    )?
    .fit_row_major_f32(mc_tr, &mc_y[..200])?;

    let rf_exp = TreeShapExplainer::from_ensemble(rf_mc.ensemble())?;
    let rf_phi = rf_exp.explain_row_major_f32(mc_te)?;
    let rf_raw = rf_mc.ensemble().predict_block(mc_te.into(), true, &pool)?;
    let rf_eff = max_efficiency_residual(&rf_phi, &rf_raw, 40, p_mc, k_mc);
    let mut max_zero_sum = 0.0_f64;
    for r in 0..40 {
        for j in 0..p_mc {
            let sum_c: f64 = (0..k_mc)
                .map(|c| rf_phi[(r * k_mc + c) * (p_mc + 1) + j])
                .sum();
            max_zero_sum = max_zero_sum.max(sum_c.abs());
        }
    }

    println!("\n=== Part 2: Multiclass Random Forest (K=3) TreeSHAP ===");
    println!("Efficiency max residual={rf_eff:.3e}, max_j |sum_c phi_{{j,c}}|={max_zero_sum:.3e}");

    // 3. LightGBM .txt & XGBoost .json Interop + TreeSHAP / Interventional / Background Cover.
    let lgb_txt = gbdt.to_lightgbm_text()?;
    let lgb_ens = TreeEnsemble::from_lightgbm_text(&lgb_txt)?;
    let lgb_exp = TreeShapExplainer::from_ensemble(&lgb_ens)?;
    let lgb_phi = lgb_exp.explain_row_major_f32(test_view)?;
    let lgb_raw = lgb_ens.predict_block(test_view.into(), true, &pool)?;
    let lgb_eff = max_efficiency_residual(&lgb_phi, &lgb_raw, test_rows, cat_ds.n_cols, 1);

    let xgb_json = gbdt.to_xgboost_json()?;
    let xgb_ens = TreeEnsemble::from_xgboost_json(&xgb_json)?;
    let bg_view = RowMajorView::try_new(&feats[..64 * cat_ds.n_cols], 64, cat_ds.n_cols)?;
    let xgb_raw = xgb_ens.predict_block(test_view.into(), true, &pool)?;

    let int_exp = InterventionalTreeShapExplainer::new(
        &xgb_ens,
        bg_view.into(),
        ParallelismConfig::new().with_threads(2),
    )?;
    let int_phi = int_exp.explain_block(test_view.into())?;
    let int_eff = max_efficiency_residual(&int_phi, &xgb_raw, test_rows, cat_ds.n_cols, 1);

    let bg_cover_exp = TreeShapExplainer::from_background_cover(
        &xgb_ens,
        bg_view.into(),
        TreeShapConfig::new().with_threads(2),
        &pool,
    )?;
    let bg_phi = bg_cover_exp.explain_row_major_f32(test_view)?;
    let bg_eff = max_efficiency_residual(&bg_phi, &xgb_raw, test_rows, cat_ds.n_cols, 1);

    println!("\n=== Part 3: LightGBM .txt & XGBoost .json Interop + TreeSHAP ===");
    println!("LightGBM .txt TreeSHAP Efficiency residual={lgb_eff:.3e}");
    println!("XGBoost .json Interventional TreeSHAP Efficiency residual={int_eff:.3e}");
    println!("XGBoost .json Background-Cover Linear TreeSHAP Efficiency residual={bg_eff:.3e}");

    Ok(())
}
