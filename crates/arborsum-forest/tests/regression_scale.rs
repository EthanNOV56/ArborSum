//! Regression gain thresholds have units of squared response.
#![forbid(unsafe_code)]

use arborsum_core::{FeatureKind, Result, RowMajorView};
use arborsum_forest::{
    CartConfig, CartRegressor, ExtraTreesConfig, ExtraTreesRegressor, ForestFitOptions,
    RandomForestConfig, RandomForestRegressor,
};

#[test]
fn small_responses_keep_informative_numerical_and_categorical_splits() -> Result<()> {
    let x: Vec<_> = (0..64).map(|i| (i / 32) as f32).collect();
    let y: Vec<_> = x.iter().map(|&v| 2.0 * v - 1.0).collect();
    let small: Vec<_> = y.iter().map(|&v| 1e-8 * v).collect();
    let weights: Vec<_> = (0..64).map(|i| (i % 4) as f32).collect();
    let view = RowMajorView::try_new(&x, 64, 1)?;
    for kind in [
        FeatureKind::Numerical,
        FeatureKind::Categorical { cardinality: 2 },
    ] {
        let kinds = [kind];
        let options = ForestFitOptions::new()
            .with_feature_kinds(&kinds)
            .with_sample_weight(&weights);
        let cfg = CartConfig::default().with_threads(1);
        let cart = CartRegressor::new(cfg)?;
        let unit = cart.fit_block(view.into(), &y, options)?;
        let tiny = cart.fit_block(view.into(), &small, options)?;
        assert_eq!(tiny.ensemble().flat_trees().unwrap()[0].num_leaves(), 2);
        for v in [0., 1.] {
            // Weighted sample products (e.g. 3 * 1e-8) round once to f32.
            let expected = f64::from(1e-8_f32) * unit.predict_row_f32(&[v])?;
            let actual = tiny.predict_row_f32(&[v])?;
            assert!((actual - expected).abs() <= f64::from(f32::EPSILON) * expected.abs());
        }
        let gated = CartRegressor::new(cfg.with_min_impurity_decrease(1e-12))?.fit_block(
            view.into(),
            &small,
            options,
        )?;
        assert_eq!(gated.ensemble().flat_trees().unwrap()[0].num_leaves(), 1);

        let rf = RandomForestRegressor::new(
            RandomForestConfig::default()
                .with_n_trees(8)
                .with_seed(42)
                .with_threads(4),
        )?
        .fit_block(view.into(), &small, options)?;
        let et = ExtraTreesRegressor::new(
            ExtraTreesConfig::default()
                .with_n_trees(8)
                .with_seed(42)
                .with_threads(1),
        )?
        .fit_block(view.into(), &small, options)?;
        assert!(rf.feature_importances()[0] > 0.);
        assert!(et.feature_importances()[0] > 0.);
    }
    Ok(())
}

#[test]
fn unweighted_step_function_scales_exactly_at_small_target_magnitudes() -> Result<()> {
    let x: Vec<_> = (0..64).map(|i| i as f32 / 64.).collect();
    let view = RowMajorView::try_new(&x, 64, 1)?;
    let cart = CartRegressor::new(CartConfig::default().with_threads(1))?;
    let unit: Vec<_> = x.iter().map(|&v| if v < 0.5 { -1. } else { 1. }).collect();
    let reference = cart.fit_row_major_f32(view, &unit)?;
    let leaves = reference.ensemble().flat_trees().unwrap()[0].num_leaves();
    assert!(leaves > 1);
    for scale in [1e-8_f32, 1e-20_f32] {
        let y: Vec<_> = x
            .iter()
            .map(|&v| if v < 0.5 { -scale } else { scale })
            .collect();
        let model = cart.fit_row_major_f32(view, &y)?;
        assert_eq!(
            model.ensemble().flat_trees().unwrap()[0].num_leaves(),
            leaves
        );
        assert_eq!(model.predict_row_f32(&[0.])?, -f64::from(scale));
        assert_eq!(model.predict_row_f32(&[0.9])?, f64::from(scale));
    }
    Ok(())
}
