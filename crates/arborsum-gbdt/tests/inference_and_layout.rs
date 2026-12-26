//! End-to-end regression coverage for padded features, root-only models and sequential prediction.
#![forbid(unsafe_code)]

use arborsum_core::{ArborError, ColMajorView, Result, RowMajorView, ThreadPool};
use arborsum_gbdt::{BoostingConfig, FitOptions, GbdtBooster, GbdtModel};

#[test]
fn strided_training_and_prediction_ignore_poisoned_padding() -> Result<()> {
    const N: usize = 257;
    let mut columns = vec![f64::INFINITY; 2 * (N + 7) + N];
    let mut rows = vec![];
    let mut y = vec![];
    for i in 0..N {
        for j in 0..3 {
            let value = ((i * (j + 1)) % 31) as f64;
            columns[j * (N + 7) + i] = value;
            rows.push(value);
        }
        y.push((i % 31) as f32);
    }
    let strided = ColMajorView::try_new_strided(&columns, N, 3, N + 7)?;
    let packed = RowMajorView::try_new(&rows, N, 3)?;
    let booster = GbdtBooster::new(
        BoostingConfig::l2()
            .with_n_estimators(4)
            .with_min_child_samples(2)
            .with_deterministic(true)
            .with_threads(1),
    )?;
    let pool = ThreadPool::new(4)?;
    let y_f64: Vec<f64> = y.iter().map(|&v| f64::from(v)).collect();
    let a = booster.fit_block_with_pool(strided.into(), &y, FitOptions::new(), &pool)?;
    let b = booster.fit_row_major_f64(packed, &y_f64)?;
    assert_eq!(a.ensemble(), b.ensemble());
    let mut predictions = vec![0.; N];
    a.predict_block_into(strided.into(), &mut predictions, &pool)?;
    assert_eq!(predictions, b.predict_row_major_f64(packed)?);
    Ok(())
}

#[test]
fn both_growth_policies_support_depth_zero_and_roundtrip() -> Result<()> {
    let x: Vec<_> = (0..64).map(|i| i as f32).collect();
    let view = RowMajorView::try_new(&x, 64, 1)?;
    let cfg = BoostingConfig::l2().with_n_estimators(3).with_threads(1);
    for cfg in [
        cfg.clone().with_leaf_wise(31, 0),
        cfg.with_depth_wise(0, None),
    ] {
        let model = GbdtBooster::new(cfg)?.fit_row_major_f32(view, &x)?;
        assert_eq!(model.num_trees(), 3);
        assert!(
            model
                .ensemble()
                .flat_trees()
                .unwrap()
                .iter()
                .all(|t| t.num_leaves() == 1 && t.max_depth() == 0)
        );
        assert_eq!(model.predict_row_major_f32(view)?, vec![31.5; 64]);
        assert_eq!(model.feature_importance_split(), &[0]);
        assert_eq!(
            GbdtModel::from_arbor_bytes(&model.to_arbor_bytes())?.ensemble(),
            model.ensemble()
        );
        assert_eq!(
            GbdtModel::from_json_str(&model.to_json_string()?)?.ensemble(),
            model.ensemble()
        );
    }
    Ok(())
}

#[test]
fn caller_thread_prediction_matches_parallel_multiclass_and_rejects_bad_inputs() -> Result<()> {
    let x: Vec<_> = (0..513).map(|i| (i % 17) as f32).collect();
    let x64: Vec<_> = x.iter().copied().map(f64::from).collect();
    let y: Vec<_> = x.iter().map(|&v| (v / 6.).floor()).collect();
    let v32 = RowMajorView::try_new(&x, x.len(), 1)?;
    let v64 = RowMajorView::try_new(&x64, x.len(), 1)?;
    let model = GbdtBooster::new(
        BoostingConfig::multiclass(3)
            .with_threads(1)
            .with_n_estimators(6),
    )?
    .fit_row_major_f32(v32, &y)?;
    let pool = ThreadPool::new(4)?;
    let mut out = vec![0.; x.len() * 3];
    let mut expected = out.clone();
    for raw in [true, false] {
        model
            .ensemble()
            .predict_row_major_f64_into(v64, raw, &mut expected, &pool)?;
        model.predict_row_major_f64_seq_into(v64, raw, &mut out)?;
        assert!(
            out.iter()
                .zip(&expected)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        model.predict_row_major_f32_seq_into(v32, raw, &mut out)?;
        assert!(
            out.iter()
                .zip(&expected)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }
    assert!(matches!(
        model.predict_row_major_f64_seq_into(v64, false, &mut out[..2]),
        Err(ArborError::ShapeMismatch { .. })
    ));
    let invalid = RowMajorView::try_new(&[0., f64::INFINITY, f64::NEG_INFINITY], 3, 1)?;
    out.fill(-1.);
    assert!(matches!(
        model.predict_row_major_f64_seq_into(invalid, false, &mut out[..9]),
        Err(ArborError::InvalidFloat { index: 1, .. })
    ));
    assert!(out.iter().all(|&v| v == -1.));
    Ok(())
}
