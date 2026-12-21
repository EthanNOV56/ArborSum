//! Zero-ULP `1T == NT` (`1T, 2T, 4T, 14T`) determinism and parallel-family equivalence tests
//! covering proportional thread sizing, L1d-aware `RowWise`/`ColWise` cost-model dispatch,
//! `DenseU8` & `DenseU4` (`F32` and `F64`), missing values, Fisher categoricals, monotone
//! constraints, subsampling, multiclass, and lossless EFB.

use arborsum_core::config::{
    BinningConfig, BoostingConfig, DeterminismConfig, GradHessPrecision, ObjectiveSpec,
    ParallelMode, ParallelismConfig,
};
use arborsum_core::dataset::{QuantizedDataset, RowMajorView};
use arborsum_core::parallel::ThreadPool;
use arborsum_core::rng::Xoshiro256PlusPlus;
use arborsum_core::types::FeatureKind;
use arborsum_gbdt::{FitOptions, GbdtBooster, GbdtModel};

fn assert_bits_eq(a: &[f64], b: &[f64], ctx: &str) {
    assert_eq!(a.len(), b.len(), "{ctx}: prediction length mismatch");
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{ctx}: 0-ULP mismatch at index {i}: {x} ({:#x}) vs {y} ({:#x})",
            x.to_bits(),
            y.to_bits()
        );
    }
}

#[test]
fn medium_20col_l1d_exceeding_auto_row_wise_family_zero_ulp_1t_to_14t_and_f64_u4() {
    // `n_rows = 4,608 >= ROW_WISE_AUTO_MIN_ROWS (4,096)`, `n_cols = 20 <= 24`:
    // For `max_bin = 255`: `bytes_per_slot = 20 * 256 * 20 = 102,400 B` (`> 48 KiB` L1d and
    // `<= 256 KiB` L1-dTLB), exercising the exact `auto_row_wise_family == true` L1d-exceeding
    // `ColWise` preference and `0`-ULP `Auto == ForceRowWise` & `1T == 2T == 4T == 14T` parity.
    let n_rows = 4_608usize;
    let n_cols = 20usize;
    let mut rng = Xoshiro256PlusPlus::from_seed(0x6BD7_5CA1_2026);
    let mut x = vec![0.0_f32; n_rows * n_cols];
    let mut y = vec![0.0_f32; n_rows];
    for r in 0..n_rows {
        let mut acc = 0.0_f64;
        for c in 0..n_cols {
            let v = (rng.next_f64() * 6.0 - 3.0) as f32;
            x[r * n_cols + c] = v;
            acc += f64::from(v) * if c.is_multiple_of(2) { 0.35 } else { -0.25 };
        }
        acc += 0.4 * f64::from(x[r * n_cols] * x[r * n_cols + 1]);
        y[r] = acc as f32;
    }

    let view = RowMajorView::try_new(&x, n_rows, n_cols).unwrap();
    let kinds = vec![FeatureKind::Numerical; n_cols];
    let det = DeterminismConfig {
        seed: 777,
        deterministic: true,
        deterministic_row_block_size: 1024,
    };

    let pool1 = ThreadPool::new(1).unwrap();
    let pool2 = ThreadPool::new(2).unwrap();
    let pool4 = ThreadPool::new(4).unwrap();
    let pool14 = ThreadPool::new(14).unwrap();
    let pools = [(1usize, &pool1), (2, &pool2), (4, &pool4), (14, &pool14)];

    for &(max_bin, prec) in &[
        (255u16, GradHessPrecision::F32),
        (15u16, GradHessPrecision::F64),
    ] {
        let binning = BinningConfig {
            max_bin,
            ..BinningConfig::default()
        };
        let (qds, mappers) =
            QuantizedDataset::from_row_major_f32(view, &kinds, &binning, &det, &pool14).unwrap();

        let mut auto_1t_preds: Option<Vec<f64>> = None;
        let mut row_1t_preds: Option<Vec<f64>> = None;

        for mode in [
            ParallelMode::Auto,
            ParallelMode::ForceColWise,
            ParallelMode::ForceRowWise,
        ] {
            let mut ref_model: Option<GbdtModel> = None;
            let mut ref_preds: Option<Vec<f64>> = None;

            for &(nt, pool) in &pools {
                let mut cfg = BoostingConfig::l2()
                    .with_n_estimators(8)
                    .with_learning_rate(0.12)
                    .with_leaf_wise(31, None)
                    .with_min_child_samples(20)
                    .with_reg_lambda(1.0)
                    .with_grad_hess_precision(prec)
                    .with_deterministic(true);
                cfg.determinism = det;
                cfg.binning = binning;
                cfg.parallelism = ParallelismConfig {
                    num_threads: Some(nt),
                    mode,
                };

                let model = GbdtBooster::new(cfg)
                    .unwrap()
                    .fit_quantized_with_pool(&qds, &mappers, &y, FitOptions::default(), pool)
                    .unwrap();
                let preds = model.predict_row_major_f32(view).unwrap();

                if let (Some(m0), Some(p0)) = (&ref_model, &ref_preds) {
                    assert_eq!(
                        m0.ensemble(),
                        model.ensemble(),
                        "max_bin={max_bin} {prec:?} {mode:?}: 1T != {nt}T ensemble"
                    );
                    assert_bits_eq(
                        p0,
                        &preds,
                        &format!("max_bin={max_bin} {prec:?} {mode:?}: 1T vs {nt}T preds"),
                    );
                } else {
                    if mode == ParallelMode::Auto {
                        auto_1t_preds = Some(preds.clone());
                    } else if mode == ParallelMode::ForceRowWise {
                        row_1t_preds = Some(preds.clone());
                    }
                    ref_model = Some(model);
                    ref_preds = Some(preds);
                }
            }
        }

        // `auto_row_wise_family == true` invariant: `Auto` must match `ForceRowWise` to 0 ULPs!
        assert_bits_eq(
            auto_1t_preds.as_ref().unwrap(),
            row_1t_preds.as_ref().unwrap(),
            &format!("max_bin={max_bin} {prec:?}: Auto vs ForceRowWise 0-ULP family parity"),
        );
    }
}

#[test]
fn mixed_missing_categorical_monotone_subsample_multiclass_zero_ulp_1t_eq_14t() {
    let n_rows = 2_400usize;
    let n_cols = 28usize;
    let mut rng = Xoshiro256PlusPlus::from_seed(0xCAFE_1414_9999);
    let mut x = vec![0.0_f32; n_rows * n_cols];
    let mut y_reg = vec![0.0_f32; n_rows];
    let mut y_cls = vec![0.0_f32; n_rows];

    let kinds: Vec<FeatureKind> = (0..n_cols)
        .map(|c| {
            if c % 7 == 0 {
                FeatureKind::Categorical { cardinality: 12 }
            } else {
                FeatureKind::Numerical
            }
        })
        .collect();
    let mut mono = vec![0i8; n_cols];
    mono[1] = 1;
    mono[2] = -1;

    for r in 0..n_rows {
        let mut s = 0.0_f64;
        for (c, &kind) in kinds.iter().enumerate() {
            match kind {
                FeatureKind::Categorical { cardinality } => {
                    let cat = (rng.next_u64() % u64::from(cardinality)) as u32;
                    x[r * n_cols + c] = cat as f32;
                    if cat.is_multiple_of(3) {
                        s += 0.5;
                    }
                }
                FeatureKind::Numerical => {
                    if rng.next_u64().is_multiple_of(29) {
                        x[r * n_cols + c] = f32::NAN;
                        s -= 0.15;
                    } else {
                        let v = (rng.next_f64() * 4.0 - 2.0) as f32;
                        x[r * n_cols + c] = v;
                        let w = if c == 1 {
                            0.6
                        } else if c == 2 {
                            -0.6
                        } else {
                            0.2
                        };
                        s += f64::from(v) * w;
                    }
                }
            }
        }
        y_reg[r] = s as f32;
        y_cls[r] = ((r + (if s > 0.0 { 1 } else { 0 })) % 4) as f32;
    }

    let view = RowMajorView::try_new(&x, n_rows, n_cols).unwrap();
    let pool1 = ThreadPool::new(1).unwrap();
    let pool14 = ThreadPool::new(14).unwrap();

    let det = DeterminismConfig {
        seed: 12345,
        deterministic: true,
        deterministic_row_block_size: 512,
    };
    let (qds, mappers) = QuantizedDataset::from_row_major_f32(
        view,
        &kinds,
        &BinningConfig::default(),
        &det,
        &pool14,
    )
    .unwrap();

    // 1. Constrained regression with missing values, categoricals, monotone bounds, subsampling & OOB.
    let make_reg_cfg = |nt: usize| {
        let mut cfg = BoostingConfig::l2()
            .with_n_estimators(10)
            .with_learning_rate(0.1)
            .with_leaf_wise(23, Some(6))
            .with_min_child_samples(15)
            .with_reg_lambda(1.0)
            .with_threads(nt)
            .with_deterministic(true)
            .with_seed(12345);
        cfg.subsample = 0.8;
        cfg.colsample_bytree = 0.85;
        cfg.colsample_bynode = 0.85;
        cfg.monotone_constraints = Some(mono.clone());
        cfg.determinism = det;
        cfg
    };

    let m1 = GbdtBooster::new(make_reg_cfg(1))
        .unwrap()
        .fit_quantized_with_pool(&qds, &mappers, &y_reg, FitOptions::default(), &pool1)
        .unwrap();
    let m14 = GbdtBooster::new(make_reg_cfg(14))
        .unwrap()
        .fit_quantized_with_pool(&qds, &mappers, &y_reg, FitOptions::default(), &pool14)
        .unwrap();
    assert_eq!(
        m1.ensemble(),
        m14.ensemble(),
        "mixed reg 1T != 14T ensemble"
    );
    let p1 = m1.predict_row_major_f32(view).unwrap();
    let p14 = m14.predict_row_major_f32(view).unwrap();
    assert_bits_eq(&p1, &p14, "mixed reg 1T vs 14T preds");

    // 2. MulticlassSoftmax (K=4) 1T == 14T 0-ULP parity.
    let make_mc_cfg = |nt: usize| {
        let mut cfg = BoostingConfig::default()
            .with_objective(ObjectiveSpec::MulticlassSoftmax { num_classes: 4 })
            .with_n_estimators(6)
            .with_learning_rate(0.15)
            .with_leaf_wise(15, Some(5))
            .with_min_child_samples(15)
            .with_threads(nt)
            .with_deterministic(true)
            .with_seed(67890);
        cfg.determinism.deterministic_row_block_size = 512;
        cfg
    };
    let mc1 = GbdtBooster::new(make_mc_cfg(1))
        .unwrap()
        .fit_quantized_with_pool(&qds, &mappers, &y_cls, FitOptions::default(), &pool1)
        .unwrap();
    let mc14 = GbdtBooster::new(make_mc_cfg(14))
        .unwrap()
        .fit_quantized_with_pool(&qds, &mappers, &y_cls, FitOptions::default(), &pool14)
        .unwrap();
    assert_eq!(
        mc1.ensemble(),
        mc14.ensemble(),
        "multiclass 1T != 14T ensemble"
    );
    let mcp1 = mc1.predict_row_major_f32(view).unwrap();
    let mcp14 = mc14.predict_row_major_f32(view).unwrap();
    assert_bits_eq(&mcp1, &mcp14, "multiclass 1T vs 14T preds");
}
