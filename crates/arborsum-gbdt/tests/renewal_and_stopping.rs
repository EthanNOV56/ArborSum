//! Public fitting and codec contracts for residual renewal and validation prefixes.
#![forbid(unsafe_code)]

use arborsum_core::{Result, RowMajorView};
use arborsum_gbdt::{BoostingConfig, EvalSet, FitOptions, GbdtBooster, GbdtModel};

#[test]
fn renewal_preserves_response_units_with_monotonicity_and_smoothing() -> Result<()> {
    let x: Vec<_> = (0..64).map(|i| i as f32).collect();
    let view = RowMajorView::try_new(&x, 64, 1)?;
    for base in [
        BoostingConfig::l1(),
        BoostingConfig::quantile(0.5),
        BoostingConfig::quantile(0.8),
    ] {
        for (sign, smoothing, lambda) in [(1, 0., 0.), (-1, 3., 1.), (0, 0., 1.), (1, 3., 1.)] {
            let cfg = base
                .clone()
                .with_n_estimators(20)
                .with_learning_rate(0.2)
                .with_min_child_samples(2)
                .with_reg_lambda(lambda)
                .with_path_smooth(smoothing)
                .with_monotone_constraints(vec![sign])
                .with_threads(1)
                .with_deterministic(true);
            let booster = GbdtBooster::new(cfg)?;
            let y: Vec<_> = x
                .iter()
                .map(|&v| if sign < 0 { 63. - v } else { v })
                .collect();
            let big: Vec<_> = y.iter().map(|&v| v * 1e5).collect();
            let unit = booster
                .fit_row_major_f32(view, &y)?
                .predict_row_major_f32(view)?;
            let scaled = booster
                .fit_row_major_f32(view, &big)?
                .predict_row_major_f32(view)?;
            let objective = arborsum_gbdt::objective_from_spec(base.objective.clone())?;
            let dynamic = booster.fit_row_major_f32_with_options(
                view,
                &big,
                FitOptions::new().with_custom_objective(objective.as_ref()),
            )?;
            assert_eq!(scaled, dynamic.predict_row_major_f32(view)?);
            assert!((unit[60] - unit[3]).abs() > 20.);
            for (i, (&a, &b)) in unit.iter().zip(&scaled).enumerate() {
                assert!(
                    (a - b / 1e5).abs() < 0.01 * a.abs().max(1.),
                    "{:?} sign={sign} smoothing={smoothing} row={i}: {a} vs {}",
                    base.objective,
                    b / 1e5
                );
            }
            if sign != 0 {
                assert!(
                    scaled
                        .windows(2)
                        .all(|w| (w[1] - w[0]) * f64::from(sign) >= 0.)
                );
            }
        }
    }
    Ok(())
}

#[test]
fn patience_can_select_the_zero_tree_baseline_and_roundtrip_it() -> Result<()> {
    let x: Vec<_> = (0..40).map(|i| (i / 20) as f32).collect();
    let y: Vec<_> = x.iter().map(|&v| 2. * v - 1.).collect();
    let view = RowMajorView::try_new(&x, 40, 1)?;
    let cfg = BoostingConfig::l2()
        .with_learning_rate(0.5)
        .with_min_child_samples(2)
        .with_n_estimators(6)
        .with_early_stopping_rounds(2)
        .with_threads(1);
    let model = GbdtBooster::new(cfg)?.fit_row_major_f32_with_options(
        view,
        &y,
        FitOptions::new().with_eval_set(EvalSet::from_row_major_f32(view, &[0.; 40])),
    )?;
    assert_eq!(model.eval_metrics().len(), 2);
    let decoded = GbdtModel::from_arbor_bytes(&model.to_arbor_bytes())?;
    let json = GbdtModel::from_json_str(&model.to_json_string()?)?;
    for m in [&model, &decoded, &json] {
        assert_eq!(m.best_iteration(), None);
        assert_eq!(m.best_score(), Some(0.));
        assert_eq!(m.num_trees(), 0);
        assert_eq!(m.feature_importance_split(), &[0]);
        assert_eq!(m.feature_importance_gain(), &[0.]);
        assert_eq!(m.predict_row_f32(&[1.])?, 0.);
    }
    Ok(())
}

#[test]
fn validation_prefix_is_kept_even_when_budget_expires_before_patience() -> Result<()> {
    let x: Vec<_> = (0..40).map(|i| (i / 20) as f32).collect();
    let y: Vec<_> = x.iter().map(|&v| 2. * v - 1.).collect();
    let val: Vec<_> = y.iter().map(|&v| v * 0.75).collect();
    let view = RowMajorView::try_new(&x, 40, 1)?;
    let cfg = BoostingConfig::l2()
        .with_n_estimators(8)
        .with_learning_rate(0.5)
        .with_min_child_samples(2)
        .with_reg_lambda(0.)
        .with_threads(1);
    let opts = FitOptions::new().with_eval_set(EvalSet::from_row_major_f32(view, &val));
    let model = GbdtBooster::new(cfg.clone().with_early_stopping_rounds(10))?
        .fit_row_major_f32_with_options(view, &y, opts)?;
    let all = GbdtBooster::new(cfg.clone())?.fit_row_major_f32_with_options(view, &y, opts)?;
    let best = GbdtBooster::new(cfg.with_n_estimators(2))?.fit_row_major_f32(view, &y)?;
    assert_eq!(all.num_trees(), 8);
    assert_eq!(model.eval_metrics(), all.eval_metrics());
    assert_eq!(model.best_iteration(), Some(1));
    assert_eq!(model.num_trees(), 2);
    assert_eq!(model.ensemble(), best.ensemble());
    assert_eq!(
        model.feature_importance_split(),
        best.feature_importance_split()
    );
    assert_eq!(
        model.feature_importance_gain(),
        best.feature_importance_gain()
    );
    Ok(())
}

#[test]
fn multiclass_baseline_wins_before_patience_expires() -> Result<()> {
    // Training classes follow the feature, validation labels are deliberately rotated.
    let x: Vec<_> = (0..90).map(|i| (i / 30) as f32).collect();
    let val: Vec<_> = x.iter().map(|v| (v + 1.) % 3.).collect();
    let view = RowMajorView::try_new(&x, 90, 1)?;
    let cfg = BoostingConfig::multiclass(3)
        .with_threads(4)
        .with_n_estimators(3)
        .with_early_stopping_rounds(6);
    let model = GbdtBooster::new(cfg)?.fit_row_major_f32_with_options(
        view,
        &x,
        FitOptions::new().with_eval_set(EvalSet::from_row_major_f32(view, &val)),
    )?;
    assert_eq!(model.eval_metrics().len(), 3);
    assert_eq!(model.num_trees(), 0);
    assert_eq!(model.best_iteration(), None);
    assert!((model.best_score().unwrap() - 3_f64.ln()).abs() < 1e-12);
    let mut out = [0.; 270];
    model.predict_row_major_f32_seq_into(view, false, &mut out)?;
    assert!(out.iter().all(|&p| (p - 1. / 3.).abs() < 1e-14));
    Ok(())
}
