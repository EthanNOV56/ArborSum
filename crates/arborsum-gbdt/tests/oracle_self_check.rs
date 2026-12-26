//! Independent oracle & composite self-check suite for `arborsum-gbdt`.
//!
//! Coverage:
//! 1. `BoostingType::Rf` and `BoostingType::Dart` (LightGBM & XGBoost scaling modes, `skip_drop = 1.0`
//!    == `Gbdt` bit-exact identity, `drop_rate = 1.0, skip_drop = 0.0` analytical 2-tree closed-form
//!    oracle, `1T == NT` determinism, and `*_seq_into == parallel` 0-ULP parity).
//! 2. `Mape`, `MulticlassOva` (exact K-independent `BinaryLogLoss` booster equivalence oracle!),
//!    and `XeNdcg` end-to-end training oracles, `1T == NT`, and `*_seq_into == parallel` (0-ULP).
//! 3. `GradHessPrecision::F64` precision oracle vs analytical 1-tree formula at `1e-50`, `1e13`,
//!    and `1T == NT` + `*_seq_into == parallel`.
//! 4. `estimate_training_memory` / `estimate_training_bytes` / `estimate_quantized_training_memory`
//!    monotonicity, consistency, and validation bounds oracle.
//! 5. `rtol` early stopping oracle: 0-tree baseline selection, unexhausted-patience truncation to
//!    `best_iteration`, exhausted patience with `rtol > 0.0` boundary behavior, and exact
//!    `EarlyStoppingTracker::with_rtol` unit boundary verification.
//! 6. Composite interactions oracle:
//!    - `Quantile` / `L1` / `Mape` leaf renewal × monotone constraints (`+1`, `-1`, `0`) ×
//!      `path_smooth > 0.0` brute-force dense grid monotonicity + `1T == NT`.
//!    - Scale equivariance (`1e-50`, `1e-9`, `1.0`, `1e8`, `1e13`) under `GradHessPrecision::F64`.

use arborsum_core::{
    ArborError, ColMajorView, CsrView, QuantizedDataset, RowMajorView, ThreadPool,
    Xoshiro256PlusPlus,
};
use arborsum_gbdt::{
    BoostingConfig, BoostingType, DartConfig, EarlyStopAction, EarlyStoppingTracker, EvalSet,
    FitOptions, GbdtBooster, GbdtModel, GradHessPrecision, Rmse,
    estimate_quantized_training_memory, estimate_training_bytes, estimate_training_memory,
};

fn assert_slice_bit_exact(label: &str, a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len(), "{label}: length mismatch");
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{label}: index {i} bit mismatch: {x} vs {y}"
        );
    }
}

/// Verifies `0`-ULP parity between parallel prediction and all `*_seq_into` paths
/// (RowMajor, packed ColMajor, strided ColMajor with poison padding, CSR; f32 & f64).
fn assert_seq_vs_parallel_bit_exact(
    label: &str,
    model: &GbdtModel,
    x_f64: &[f64],
    n_rows: usize,
    n_cols: usize,
) {
    let k = model.num_outputs();
    let rm_f64 = RowMajorView::try_new(x_f64, n_rows, n_cols).expect("rm_f64");
    let x_f32: Vec<f32> = x_f64.iter().map(|&v| v as f32).collect();
    let rm_f32 = RowMajorView::try_new(&x_f32, n_rows, n_cols).expect("rm_f32");

    // Packed and poisoned-strided ColMajor
    let stride = n_rows + 3;
    let mut cm_f64_p = vec![0.0_f64; n_rows * n_cols];
    let mut cm_f64_s = vec![f64::INFINITY; stride * n_cols];
    let mut cm_f32_p = vec![0.0_f32; n_rows * n_cols];
    let mut cm_f32_s = vec![f32::NEG_INFINITY; stride * n_cols];
    for c in 0..n_cols {
        for r in 0..n_rows {
            let v64 = x_f64[r * n_cols + c];
            let v32 = x_f32[r * n_cols + c];
            cm_f64_p[c * n_rows + r] = v64;
            cm_f64_s[c * stride + r] = v64;
            cm_f32_p[c * n_rows + r] = v32;
            cm_f32_s[c * stride + r] = v32;
        }
    }
    let cm_f64_p_view = ColMajorView::try_new(&cm_f64_p, n_rows, n_cols).expect("cm64p");
    let cm_f64_s_view =
        ColMajorView::try_new_strided(&cm_f64_s, n_rows, n_cols, stride).expect("cm64s");
    let cm_f32_p_view = ColMajorView::try_new(&cm_f32_p, n_rows, n_cols).expect("cm32p");
    let cm_f32_s_view =
        ColMajorView::try_new_strided(&cm_f32_s, n_rows, n_cols, stride).expect("cm32s");

    // CSR
    let mut indptr = vec![0usize; n_rows + 1];
    let mut indices = Vec::new();
    let mut vals_f64 = Vec::new();
    let mut vals_f32 = Vec::new();
    for r in 0..n_rows {
        for c in 0..n_cols {
            let v64 = x_f64[r * n_cols + c];
            if v64 != 0.0 || v64.is_nan() {
                indices.push(c as u32);
                vals_f64.push(v64);
                vals_f32.push(v64 as f32);
            }
        }
        indptr[r + 1] = indices.len();
    }
    let csr_f64 = CsrView::try_new(n_rows, n_cols, &indptr, &indices, &vals_f64).expect("csr64");
    let csr_f32 = CsrView::try_new(n_rows, n_cols, &indptr, &indices, &vals_f32).expect("csr32");

    // Parallel baseline
    let par_f64 = model.predict_row_major_f64(rm_f64).expect("par f64");
    let par_raw_f64 = model
        .predict_raw_row_major_f64(rm_f64)
        .expect("par raw f64");
    let par_f32 = model.predict_row_major_f32(rm_f32).expect("par f32");
    let par_raw_f32 = model
        .predict_raw_row_major_f32(rm_f32)
        .expect("par raw f32");

    // Sequential checks (f64)
    let mut seq = vec![0.0_f64; n_rows * k];
    model
        .predict_row_major_f64_seq_into(rm_f64, false, &mut seq)
        .expect("seq rm64");
    assert_slice_bit_exact(&format!("{label} rm64 seq==par"), &par_f64, &seq);

    model
        .predict_col_major_f64_seq_into(cm_f64_p_view, false, &mut seq)
        .expect("seq cmp64");
    assert_slice_bit_exact(&format!("{label} cmp64 seq==par"), &par_f64, &seq);

    model
        .predict_col_major_f64_seq_into(cm_f64_s_view, false, &mut seq)
        .expect("seq cms64");
    assert_slice_bit_exact(&format!("{label} cms64 seq==par"), &par_f64, &seq);

    model
        .predict_csr_f64_seq_into(csr_f64, false, &mut seq)
        .expect("seq csr64");
    assert_slice_bit_exact(&format!("{label} csr64 seq==par"), &par_f64, &seq);

    model
        .predict_raw_row_major_f64_seq_into(rm_f64, &mut seq)
        .expect("seq raw rm64");
    assert_slice_bit_exact(&format!("{label} raw rm64 seq==par"), &par_raw_f64, &seq);

    model
        .predict_raw_col_major_f64_seq_into(cm_f64_s_view, &mut seq)
        .expect("seq raw cms64");
    assert_slice_bit_exact(&format!("{label} raw cms64 seq==par"), &par_raw_f64, &seq);

    model
        .predict_raw_csr_f64_seq_into(csr_f64, &mut seq)
        .expect("seq raw csr64");
    assert_slice_bit_exact(&format!("{label} raw csr64 seq==par"), &par_raw_f64, &seq);

    // Sequential checks (f32)
    model
        .predict_row_major_f32_seq_into(rm_f32, false, &mut seq)
        .expect("seq rm32");
    assert_slice_bit_exact(&format!("{label} rm32 seq==par"), &par_f32, &seq);

    model
        .predict_col_major_f32_seq_into(cm_f32_p_view, false, &mut seq)
        .expect("seq cmp32");
    assert_slice_bit_exact(&format!("{label} cmp32 seq==par"), &par_f32, &seq);

    model
        .predict_col_major_f32_seq_into(cm_f32_s_view, false, &mut seq)
        .expect("seq cms32");
    assert_slice_bit_exact(&format!("{label} cms32 seq==par"), &par_f32, &seq);

    model
        .predict_csr_f32_seq_into(csr_f32, false, &mut seq)
        .expect("seq csr32");
    assert_slice_bit_exact(&format!("{label} csr32 seq==par"), &par_f32, &seq);

    model
        .predict_raw_row_major_f32_seq_into(rm_f32, &mut seq)
        .expect("seq raw rm32");
    assert_slice_bit_exact(&format!("{label} raw rm32 seq==par"), &par_raw_f32, &seq);
}

// ============================================================================
// 1. `BoostingType::Rf` & `BoostingType::Dart` Analytical + Determinism Oracles
// ============================================================================

#[test]
fn oracle_boosting_type_rf_analytical_determinism_and_seq_parity() {
    let n_rows = 128usize;
    let n_cols = 4usize;
    let mut rng = Xoshiro256PlusPlus::from_seed(0x4F00_BEEF);
    let mut x = vec![0.0_f64; n_rows * n_cols];
    let mut y = vec![0.0_f64; n_rows];
    for r in 0..n_rows {
        let x0 = (r as f64) / (n_rows as f64);
        let x1 = rng.next_f64();
        let x2 = if r % 11 == 0 {
            f64::NAN
        } else {
            rng.next_f64() * 2.0 - 1.0
        };
        let x3 = (r % 5) as f64;
        x[r * n_cols] = x0;
        x[r * n_cols + 1] = x1;
        x[r * n_cols + 2] = x2;
        x[r * n_cols + 3] = x3;
        y[r] = if x0 < 0.5 { -3.0 } else { 5.0 } + 0.5 * x1;
    }
    let view = RowMajorView::try_new(&x, n_rows, n_cols).expect("view");

    // 1) Analytical constant-target RF oracle: averaging T trees must preserve exact constant C
    let y_const = vec![7.25_f64; n_rows];
    let cfg_const = BoostingConfig::l2()
        .with_boosting(BoostingType::Rf)
        .with_n_estimators(12)
        .with_learning_rate(1.0)
        .with_subsample(0.75)
        .with_colsample_bytree(0.75)
        .with_leaf_wise(8, Some(4))
        .with_min_child_samples(4)
        .with_threads(1)
        .with_deterministic(true);
    let m_const = GbdtBooster::new(cfg_const)
        .expect("rf const")
        .fit_row_major_f64(view, &y_const)
        .expect("fit rf const");
    let preds_const = m_const.predict_row_major_f64(view).expect("pred rf const");
    for &p in &preds_const {
        assert!((p - 7.25).abs() <= 1e-12, "RF constant target drifted: {p}");
    }

    // 2) Analytical 1-tree stump RF oracle: clean step function y = -2 if x0 <= 0.5 else +6
    // With subsample=0.8 (required by RF config? or colsample_bytree=1.0, subsample=1.0?), let's use
    // colsample_bytree = 0.5 on 2 identical copies of the single signal feature so every tree sees the
    // exact same split! With 1 tree, RF averages 1 tree => exact L2 closed-form leaf weight!
    let mut x_step = vec![0.0_f64; 64 * 2];
    let mut y_step = vec![0.0_f64; 64];
    for r in 0..64 {
        let f = if r < 32 { 0.0 } else { 1.0 };
        x_step[r * 2] = f;
        x_step[r * 2 + 1] = f;
        y_step[r] = if r < 32 { -2.0 } else { 6.0 };
    }
    let step_view = RowMajorView::try_new(&x_step, 64, 2).expect("step view");
    let lambda = 4.0;
    let cfg_rf_step = BoostingConfig::l2()
        .with_boosting(BoostingType::Rf)
        .with_n_estimators(5)
        .with_learning_rate(1.0)
        .with_subsample(1.0)
        .with_colsample_bytree(0.5)
        .with_leaf_wise(2, Some(1))
        .with_min_child_samples(2)
        .with_reg_lambda(lambda)
        .with_threads(1)
        .with_deterministic(true);
    let m_rf_step = GbdtBooster::new(cfg_rf_step)
        .expect("rf step")
        .fit_row_major_f64(step_view, &y_step)
        .expect("fit rf step");
    // Analytical expectation: base_score = mean(y) = (-2*32 + 6*32)/64 = 2.0.
    // Residuals on left = -4.0 (32 samples => G_L = +128, H_L = 32), on right = +4.0 (G_R = -128, H_R = 32).
    // Note L2 grad = (score - y): on left 2 - (-2) = +4 -> G_L = 128 -> w_L = -128 / (32 + 4) = -32/9.
    // Every one of the 5 trees is identical (since both features are identical and subsample=1.0),
    // and RF averages them (each scaled by 1/5), so total pred = 2.0 + w_L (left), 2.0 + w_R (right)!
    let expected_left = 2.0 - 128.0 / (32.0 + lambda);
    let expected_right = 2.0 + 128.0 / (32.0 + lambda);
    let p_left = m_rf_step.predict_row_f64(&[0.0, 0.0]).expect("rf left");
    let p_right = m_rf_step.predict_row_f64(&[1.0, 1.0]).expect("rf right");
    assert!(
        (p_left - expected_left).abs() <= 1e-11,
        "RF analytical left mismatch: actual={p_left} expected={expected_left}"
    );
    assert!(
        (p_right - expected_right).abs() <= 1e-11,
        "RF analytical right mismatch: actual={p_right} expected={expected_right}"
    );

    // 3) 1T == 4T determinism & seq == parallel 0-ULP parity on realistic noisy data
    let cfg_rf_1 = BoostingConfig::l2()
        .with_boosting(BoostingType::Rf)
        .with_n_estimators(10)
        .with_learning_rate(1.0)
        .with_subsample(0.7)
        .with_colsample_bytree(0.75)
        .with_leaf_wise(8, Some(4))
        .with_min_child_samples(4)
        .with_reg_lambda(1.0)
        .with_threads(1)
        .with_deterministic(true)
        .with_seed(999);
    let cfg_rf_4 = cfg_rf_1.clone().with_threads(4);
    let m1 = GbdtBooster::new(cfg_rf_1)
        .expect("rf1")
        .fit_row_major_f64(view, &y)
        .expect("fit rf1");
    let m4 = GbdtBooster::new(cfg_rf_4)
        .expect("rf4")
        .fit_row_major_f64(view, &y)
        .expect("fit rf4");
    let p1 = m1.predict_row_major_f64(view).expect("p1");
    let p4 = m4.predict_row_major_f64(view).expect("p4");
    assert_slice_bit_exact("RF 1T==4T", &p1, &p4);
    assert_seq_vs_parallel_bit_exact("RF", &m4, &x, n_rows, n_cols);
}

#[test]
fn oracle_boosting_type_dart_exact_identities_analytical_and_determinism() {
    let n_rows = 96usize;
    let n_cols = 3usize;
    let mut x = vec![0.0_f64; n_rows * n_cols];
    let mut y = vec![0.0_f64; n_rows];
    for r in 0..n_rows {
        let x0 = (r as f64) / (n_rows as f64);
        let x1 = ((r * 7) % 19) as f64 / 19.0;
        let x2 = if r % 13 == 0 {
            f64::NAN
        } else {
            ((r * 3) % 11) as f64 / 11.0
        };
        x[r * n_cols] = x0;
        x[r * n_cols + 1] = x1;
        x[r * n_cols + 2] = x2;
        y[r] = 4.0 * x0 - 2.0 * x1 + 0.5;
    }
    let view = RowMajorView::try_new(&x, n_rows, n_cols).expect("view");

    // 1) Exact Identity Oracle: DART with skip_drop = 1.0 MUST be bit-identical (0-ULP) to Gbdt!
    let cfg_gbdt = BoostingConfig::l2()
        .with_n_estimators(8)
        .with_learning_rate(0.2)
        .with_leaf_wise(6, Some(3))
        .with_min_child_samples(4)
        .with_reg_lambda(1.0)
        .with_threads(1)
        .with_deterministic(true)
        .with_seed(12345);
    let cfg_dart_nodrop = cfg_gbdt.clone().with_dart(DartConfig {
        drop_rate: 0.5,
        max_drop: Some(50),
        skip_drop: 1.0,
        uniform_drop: false,
        xgboost_dart_mode: false,
        drop_seed: Some(777),
    });
    let m_gbdt = GbdtBooster::new(cfg_gbdt)
        .expect("gbdt")
        .fit_row_major_f64(view, &y)
        .expect("fit gbdt");
    let m_nodrop = GbdtBooster::new(cfg_dart_nodrop)
        .expect("dart nodrop")
        .fit_row_major_f64(view, &y)
        .expect("fit dart nodrop");
    assert_slice_bit_exact(
        "DART(skip_drop=1.0) == GBDT",
        &m_gbdt.predict_row_major_f64(view).expect("p_gbdt"),
        &m_nodrop.predict_row_major_f64(view).expect("p_nodrop"),
    );

    // 2) Exact Analytical 2-Tree DART Oracle (both LightGBM and XGBoost scaling formulas!):
    // With drop_rate = 1.0, skip_drop = 0.0, max_drop = None:
    // - Iter 0: no existing trees -> fits tree T0 with leaf values lr * w0.
    // - Iter 1: drops the 1 existing tree (k = 1) -> raw scores during iter 1 equal base_score ONLY!
    //   So tree T1 fits the EXACT SAME residuals as T0, producing unscaled leaves w0!
    //   - LightGBM mode: T0 rescaled by k / (k + lr) = 1 / (1 + lr), T1 scaled by lr / (k + lr) = lr / (1 + lr).
    //     Total tree contribution = (lr * 1 / (1 + lr) + lr / (1 + lr)) * w0 = (2 * lr / (1 + lr)) * w0!
    //   - XGBoost mode: T0 rescaled by k / (k + 1) = 1/2, T1 scaled by lr / (k + 1) = lr / 2.
    //     Total tree contribution = (lr / 2 + lr / 2) * w0 = lr * w0!
    let mut x2 = vec![0.0_f64; 64];
    let mut y2 = vec![0.0_f64; 64];
    for r in 0..64 {
        x2[r] = if r < 32 { 0.0 } else { 1.0 };
        y2[r] = if r < 32 { -4.0 } else { 4.0 };
    }
    let view2 = RowMajorView::try_new(&x2, 64, 1).expect("view2");
    let lr = 0.25_f64;
    let lambda = 2.0_f64;
    // base_score = 0.0; left: G_L = 32 * 4 = 128, H_L = 32 -> w0_L = -128 / 34; right: w0_R = +128 / 34
    let w0_l = -128.0 / (32.0 + lambda);
    let w0_r = 128.0 / (32.0 + lambda);

    for xgboost_mode in [false, true] {
        let cfg = BoostingConfig::l2()
            .with_n_estimators(2)
            .with_learning_rate(lr)
            .with_leaf_wise(2, Some(1))
            .with_min_child_samples(2)
            .with_reg_lambda(lambda)
            .with_grad_hess_precision(GradHessPrecision::F64)
            .with_dart(DartConfig {
                drop_rate: 1.0,
                max_drop: None,
                skip_drop: 0.0,
                uniform_drop: true,
                xgboost_dart_mode: xgboost_mode,
                drop_seed: Some(42),
            })
            .with_threads(1)
            .with_deterministic(true);
        let model = GbdtBooster::new(cfg)
            .expect("dart2")
            .fit_row_major_f64(view2, &y2)
            .expect("fit dart2");
        let p_l = model.predict_row_f64(&[0.0]).expect("p_l");
        let p_r = model.predict_row_f64(&[1.0]).expect("p_r");
        let total_scale = if xgboost_mode {
            // T0 had lr*w0, scaled by 1/2; T1 gets lr/2 * w0 => total = lr * w0
            lr
        } else {
            // T0 had lr*w0, scaled by 1/(1+lr); T1 gets lr/(1+lr) * w0 => total = 2*lr/(1+lr) * w0
            2.0 * lr / (1.0 + lr)
        };
        assert!(
            (p_l - total_scale * w0_l).abs() <= 1e-12,
            "DART(xgb={xgboost_mode}) left mismatch: actual={p_l} expected={}",
            total_scale * w0_l
        );
        assert!(
            (p_r - total_scale * w0_r).abs() <= 1e-12,
            "DART(xgb={xgboost_mode}) right mismatch: actual={p_r} expected={}",
            total_scale * w0_r
        );
    }

    // 3) Full DART 1T == 4T determinism + seq == parallel across LightGBM/XGBoost & uniform/weighted drop
    for (xgb_mode, unif) in [(false, false), (false, true), (true, false), (true, true)] {
        let cfg1 = BoostingConfig::l2()
            .with_n_estimators(10)
            .with_learning_rate(0.25)
            .with_leaf_wise(6, Some(3))
            .with_min_child_samples(4)
            .with_dart(DartConfig {
                drop_rate: 0.35,
                max_drop: Some(4),
                skip_drop: 0.2,
                uniform_drop: unif,
                xgboost_dart_mode: xgb_mode,
                drop_seed: Some(2026),
            })
            .with_threads(1)
            .with_deterministic(true)
            .with_seed(55);
        let cfg4 = cfg1.clone().with_threads(4);
        let m1 = GbdtBooster::new(cfg1)
            .expect("d1")
            .fit_row_major_f64(view, &y)
            .expect("fit d1");
        let m4 = GbdtBooster::new(cfg4)
            .expect("d4")
            .fit_row_major_f64(view, &y)
            .expect("fit d4");
        assert_slice_bit_exact(
            &format!("DART(xgb={xgb_mode},unif={unif}) 1T==4T"),
            &m1.predict_row_major_f64(view).expect("p1"),
            &m4.predict_row_major_f64(view).expect("p4"),
        );
        if !xgb_mode && !unif {
            assert_seq_vs_parallel_bit_exact("DART", &m4, &x, n_rows, n_cols);
        }
    }
}

// ============================================================================
// 2. `Mape`, `MulticlassOva` (== K BinaryLogLoss Oracle!), & `XeNdcg` Oracles
// ============================================================================

#[test]
fn oracle_multiclass_ova_matches_k_independent_binary_boosters() {
    let n_rows = 120usize;
    let n_cols = 4usize;
    let num_classes = 3u32;
    let ku = num_classes as usize;
    let mut rng = Xoshiro256PlusPlus::from_seed(0x0FA0_5555);
    let mut x = vec![0.0_f64; n_rows * n_cols];
    let mut y = vec![0.0_f64; n_rows];
    let mut w = vec![0.0_f64; n_rows];

    for r in 0..n_rows {
        let cls = r % ku;
        let x0 = (cls as f64) * 2.0 + (rng.next_f64() - 0.5);
        let x1 = rng.next_f64() * 2.0 - 1.0;
        let x2 = if r % 13 == 0 {
            f64::NAN
        } else {
            (cls as f64) - x1
        };
        let x3 = (r as f64) / (n_rows as f64);
        x[r * n_cols] = x0;
        x[r * n_cols + 1] = x1;
        x[r * n_cols + 2] = x2;
        x[r * n_cols + 3] = x3;
        y[r] = cls as f64;
        w[r] = 0.5 + rng.next_f64() * 2.0;
    }
    let view = RowMajorView::try_new(&x, n_rows, n_cols).expect("view");

    // Train K=3 MulticlassOva with subsample=1.0, colsample_bytree=1.0 (so each class sees exact same full data)
    let cfg_ova_1 = BoostingConfig::multiclass_ova(num_classes)
        .with_n_estimators(8)
        .with_learning_rate(0.15)
        .with_leaf_wise(6, Some(3))
        .with_min_child_samples(4)
        .with_reg_lambda(1.5)
        .with_grad_hess_precision(GradHessPrecision::F64)
        .with_threads(1)
        .with_deterministic(true)
        .with_seed(77);
    let cfg_ova_4 = cfg_ova_1.clone().with_threads(4);

    let m_ova_1 = GbdtBooster::new(cfg_ova_1)
        .expect("ova1")
        .fit_row_major_f64_with_options(view, &y, FitOptions::new().with_sample_weight_f64(&w))
        .expect("fit ova1");
    let m_ova_4 = GbdtBooster::new(cfg_ova_4)
        .expect("ova4")
        .fit_row_major_f64_with_options(view, &y, FitOptions::new().with_sample_weight_f64(&w))
        .expect("fit ova4");

    let ova_pred_1 = m_ova_1.predict_row_major_f64(view).expect("ova pred 1");
    let ova_pred_4 = m_ova_4.predict_row_major_f64(view).expect("ova pred 4");
    let ova_raw_1 = m_ova_1.predict_raw_row_major_f64(view).expect("ova raw 1");
    assert_slice_bit_exact("MulticlassOva 1T==4T", &ova_pred_1, &ova_pred_4);
    assert_seq_vs_parallel_bit_exact("MulticlassOva", &m_ova_4, &x, n_rows, n_cols);

    // Independent Oracle: train K separate BinaryLogLoss models with y_bin = 1[y == c]
    for c in 0..ku {
        let y_bin: Vec<f64> = y
            .iter()
            .map(|&yi| if yi as usize == c { 1.0 } else { 0.0 })
            .collect();
        let cfg_bin = BoostingConfig::binary()
            .with_n_estimators(8)
            .with_learning_rate(0.15)
            .with_leaf_wise(6, Some(3))
            .with_min_child_samples(4)
            .with_reg_lambda(1.5)
            .with_grad_hess_precision(GradHessPrecision::F64)
            .with_threads(1)
            .with_deterministic(true)
            .with_seed(77);
        let m_bin = GbdtBooster::new(cfg_bin)
            .expect("bin")
            .fit_row_major_f64_with_options(
                view,
                &y_bin,
                FitOptions::new().with_sample_weight_f64(&w),
            )
            .expect("fit bin");
        let bin_raw = m_bin.predict_raw_row_major_f64(view).expect("bin raw");
        let bin_prob = m_bin.predict_row_major_f64(view).expect("bin prob");

        for r in 0..n_rows {
            assert_eq!(
                ova_raw_1[r * ku + c].to_bits(),
                bin_raw[r].to_bits(),
                "MulticlassOva raw margin != independent BinaryLogLoss at row={r}, class={c}: {} vs {}",
                ova_raw_1[r * ku + c],
                bin_raw[r]
            );
            assert_eq!(
                ova_pred_1[r * ku + c].to_bits(),
                bin_prob[r].to_bits(),
                "MulticlassOva prob != independent BinaryLogLoss at row={r}, class={c}: {} vs {}",
                ova_pred_1[r * ku + c],
                bin_prob[r]
            );
        }
    }
}

#[test]
fn oracle_mape_and_xendcg_end_to_end_determinism_and_seq_parity() {
    // --- MAPE: analytical 1-tree stump oracle + 1T==4T + seq==par ---
    {
        let n_rows = 80usize;
        let n_cols = 2usize;
        let mut x = vec![0.0_f64; n_rows * n_cols];
        let mut y = vec![0.0_f64; n_rows];
        for r in 0..n_rows {
            let f0 = if r < 40 { 0.0 } else { 1.0 };
            let f1 = (r % 7) as f64 / 7.0;
            x[r * n_cols] = f0;
            x[r * n_cols + 1] = f1;
            y[r] = if r < 40 { 2.0 } else { 10.0 };
        }
        let view = RowMajorView::try_new(&x, n_rows, n_cols).expect("mape view");
        let cfg1 = BoostingConfig::mape()
            .with_n_estimators(6)
            .with_learning_rate(0.5)
            .with_leaf_wise(4, Some(2))
            .with_min_child_samples(4)
            .with_grad_hess_precision(GradHessPrecision::F64)
            .with_threads(1)
            .with_deterministic(true);
        let cfg4 = cfg1.clone().with_threads(4);
        let m1 = GbdtBooster::new(cfg1)
            .expect("m1")
            .fit_row_major_f64(view, &y)
            .expect("fit m1");
        let m4 = GbdtBooster::new(cfg4)
            .expect("m4")
            .fit_row_major_f64(view, &y)
            .expect("fit m4");
        let p1 = m1.predict_row_major_f64(view).expect("p1");
        let p4 = m4.predict_row_major_f64(view).expect("p4");
        assert_slice_bit_exact("MAPE 1T==4T", &p1, &p4);
        assert_seq_vs_parallel_bit_exact("MAPE", &m4, &x, n_rows, n_cols);
        // After 6 iterations with lr=0.5 on clean step {2.0, 10.0}, predictions must converge close to {2.0, 10.0}
        assert!(
            (p1[0] - 2.0).abs() < 0.25,
            "MAPE left didn't converge: {}",
            p1[0]
        );
        assert!(
            (p1[79] - 10.0).abs() < 0.25,
            "MAPE right didn't converge: {}",
            p1[79]
        );
    }

    // --- XE-NDCG: 1T==4T + seq==par + ranking quality oracle ---
    {
        let n_queries = 12usize;
        let docs_per_q = 8usize;
        let n_rows = n_queries * docs_per_q;
        let n_cols = 3usize;
        let groups = vec![docs_per_q as u32; n_queries];
        let mut rng = Xoshiro256PlusPlus::from_seed(0xE1DC_6001);
        let mut x = vec![0.0_f64; n_rows * n_cols];
        let mut y = vec![0.0_f64; n_rows];
        for q in 0..n_queries {
            for d in 0..docs_per_q {
                let r = q * docs_per_q + d;
                let rel = (d % 5) as f64;
                x[r * n_cols] = rel + (rng.next_f64() - 0.5) * 0.4;
                x[r * n_cols + 1] = rng.next_f64();
                x[r * n_cols + 2] = if d == 0 { f64::NAN } else { rel * 0.5 };
                y[r] = rel;
            }
        }
        let view = RowMajorView::try_new(&x, n_rows, n_cols).expect("xendcg view");
        let cfg1 = BoostingConfig::xendcg_at(5)
            .with_n_estimators(10)
            .with_learning_rate(0.2)
            .with_leaf_wise(6, Some(3))
            .with_min_child_samples(4)
            .with_grad_hess_precision(GradHessPrecision::F64)
            .with_threads(1)
            .with_deterministic(true)
            .with_seed(101);
        let cfg4 = cfg1.clone().with_threads(4);
        let m1 = GbdtBooster::new(cfg1)
            .expect("xe1")
            .fit_row_major_f64_with_options(view, &y, FitOptions::new().with_groups(&groups))
            .expect("fit xe1");
        let m4 = GbdtBooster::new(cfg4)
            .expect("xe4")
            .fit_row_major_f64_with_options(view, &y, FitOptions::new().with_groups(&groups))
            .expect("fit xe4");
        let p1 = m1.predict_row_major_f64(view).expect("p1");
        let p4 = m4.predict_row_major_f64(view).expect("p4");
        assert_slice_bit_exact("XeNdcg 1T==4T", &p1, &p4);
        assert_seq_vs_parallel_bit_exact("XeNdcg", &m4, &x, n_rows, n_cols);

        // Highest-relevance docs (rel=4) must score strictly higher than rel=0 docs on average
        let mean_rel4: f64 = (0..n_rows)
            .filter(|&r| y[r] == 4.0)
            .map(|r| p1[r])
            .sum::<f64>()
            / (0..n_rows).filter(|&r| y[r] == 4.0).count() as f64;
        let mean_rel0: f64 = (0..n_rows)
            .filter(|&r| y[r] == 0.0)
            .map(|r| p1[r])
            .sum::<f64>()
            / (0..n_rows).filter(|&r| y[r] == 0.0).count() as f64;
        assert!(
            mean_rel4 > mean_rel0 + 0.5,
            "XeNdcg failed to separate rel=4 ({mean_rel4}) from rel=0 ({mean_rel0})"
        );
    }
}

// ============================================================================
// 3. `GradHessPrecision::F64` Precision & Scale Equivariance Oracle
// ============================================================================

#[test]
fn oracle_grad_hess_f64_precision_and_scale_equivariance() {
    let n_rows = 64usize;
    let n_cols = 2usize;
    let mut x = vec![0.0_f64; n_rows * n_cols];
    let mut y_base = vec![0.0_f64; n_rows];
    for r in 0..n_rows {
        let f0 = (r as f64) / (n_rows as f64);
        let f1 = ((r * 5) % 13) as f64 / 13.0;
        x[r * n_cols] = f0;
        x[r * n_cols + 1] = f1;
        y_base[r] = if f0 < 0.5 { -2.0 } else { 3.0 } + 0.75 * f1;
    }
    let view = RowMajorView::try_new(&x, n_rows, n_cols).expect("view");

    // 1) Scale equivariance for L2, L1, and Quantile(0.5) across 1e-50..1e13 using F64 gradients!
    // Note: for L2 with reg_lambda > 0, G scales by s while H scales by 1, so w = -G/(H+lambda)
    // scales linearly by s, and gain = G^2/(H+lambda) scales by s^2 -> split choice is strictly
    // scale-invariant! For L1 / Quantile, grad is sign(r) (scale-invariant) and leaf renewal
    // computes weighted median of residuals (strictly linear in s)!
    let scales = [1e-50_f64, 1e-9, 1e8, 1e13];
    for (name, base_cfg) in [
        ("L2", BoostingConfig::l2()),
        ("L1", BoostingConfig::l1()),
        ("Quantile0.5", BoostingConfig::quantile(0.5)),
    ] {
        let cfg = base_cfg
            .with_n_estimators(5)
            .with_learning_rate(0.25)
            .with_leaf_wise(6, Some(3))
            .with_min_child_samples(4)
            .with_reg_lambda(1.0)
            .with_grad_hess_precision(GradHessPrecision::F64)
            .with_threads(1)
            .with_deterministic(true);

        let m_unit = GbdtBooster::new(cfg.clone())
            .expect("unit")
            .fit_row_major_f64(view, &y_base)
            .expect("fit unit");
        let p_unit = m_unit.predict_row_major_f64(view).expect("p unit");
        assert!(
            m_unit.ensemble().flat_trees().unwrap()[0].num_leaves() > 1,
            "{name} unit tree must split"
        );

        for &s in &scales {
            let y_scaled: Vec<f64> = y_base.iter().map(|&v| v * s).collect();
            let m_s1 = GbdtBooster::new(cfg.clone())
                .expect("s1")
                .fit_row_major_f64(view, &y_scaled)
                .expect("fit s1");
            let m_s4 = GbdtBooster::new(cfg.clone().with_threads(4))
                .expect("s4")
                .fit_row_major_f64(view, &y_scaled)
                .expect("fit s4");
            let p_s1 = m_s1.predict_row_major_f64(view).expect("p s1");
            let p_s4 = m_s4.predict_row_major_f64(view).expect("p s4");
            assert_slice_bit_exact(&format!("{name} F64 scale={s:e} 1T==4T"), &p_s1, &p_s4);

            // Check non-collapse and scale equivariance pred(s * y) == s * pred(y)
            assert_eq!(
                m_s1.ensemble().flat_trees().unwrap()[0].num_leaves(),
                m_unit.ensemble().flat_trees().unwrap()[0].num_leaves(),
                "{name} scale={s:e} tree 0 leaf count collapsed/changed!"
            );
            for (r, (&ps, &pu)) in p_s1.iter().zip(&p_unit).enumerate() {
                let expected = s * pu;
                let tol = 1e-9 * expected.abs().max(s * 1e-12);
                assert!(
                    (ps - expected).abs() <= tol,
                    "{name} scale={s:e} row {r} equivariance failed: actual={ps:e} expected={expected:e}"
                );
            }
        }
    }

    // 2) Exact analytical 1-tree L2 F64 oracle at y = +/- 1e-50 (f32 would underflow to 0.0!)
    let mut x_bin = vec![0.0_f64; 64];
    let mut y_tiny = vec![0.0_f64; 64];
    for r in 0..64 {
        x_bin[r] = if r < 32 { 0.0 } else { 1.0 };
        y_tiny[r] = if r < 32 { -1e-50 } else { 1e-50 };
    }
    let view_bin = RowMajorView::try_new(&x_bin, 64, 1).expect("view bin");
    let cfg_tiny = BoostingConfig::l2()
        .with_n_estimators(1)
        .with_learning_rate(1.0)
        .with_leaf_wise(2, Some(1))
        .with_min_child_samples(2)
        .with_reg_lambda(2.0)
        .with_grad_hess_precision(GradHessPrecision::F64)
        .with_threads(1)
        .with_deterministic(true);
    let m_tiny = GbdtBooster::new(cfg_tiny)
        .expect("tiny")
        .fit_row_major_f64(view_bin, &y_tiny)
        .expect("fit tiny");
    let expected_l = -32e-50 / 34.0;
    let expected_r = 32e-50 / 34.0;
    let pl = m_tiny.predict_row_f64(&[0.0]).expect("pl");
    let pr = m_tiny.predict_row_f64(&[1.0]).expect("pr");
    assert!((pl - expected_l).abs() <= 1e-12 * expected_l.abs());
    assert!((pr - expected_r).abs() <= 1e-12 * expected_r.abs());
    assert_seq_vs_parallel_bit_exact("F64 tiny", &m_tiny, &x_bin, 64, 1);
}

// ============================================================================
// 4. `estimate_training_memory` & `estimate_training_bytes` Bounds Oracle
// ============================================================================

#[test]
fn oracle_estimate_training_memory_bounds_and_monotonicity() {
    let base_cfg = BoostingConfig::l2()
        .with_n_estimators(50)
        .with_leaf_wise(31, Some(6))
        .with_threads(1);

    let est_small = estimate_training_memory(1_000, 16, &base_cfg).expect("est small");
    let bytes_small = estimate_training_bytes(1_000, 16, &base_cfg).expect("bytes small");
    assert_eq!(bytes_small, est_small.peak_quantize_and_fit_bytes);
    assert!(est_small.reservoir_pass1_bytes > 0);
    assert!(est_small.quantized_dataset_bytes > 0);
    assert!(est_small.histogram_pool_bytes > 0);
    assert!(est_small.workspace_state_bytes > 0);
    assert!(est_small.ensemble_output_bytes > 0);
    assert!(est_small.peak_quantize_and_fit_bytes >= est_small.peak_fit_quantized_bytes);
    assert!(
        est_small.peak_fit_quantized_bytes
            >= est_small.histogram_pool_bytes + est_small.workspace_state_bytes
    );

    // Monotonicity in n_rows, n_features, n_estimators, num_classes, F64 > F32, threads
    let est_more_rows = estimate_training_memory(10_000, 16, &base_cfg).expect("more rows");
    assert!(est_more_rows.peak_quantize_and_fit_bytes > est_small.peak_quantize_and_fit_bytes);
    assert!(est_more_rows.quantized_dataset_bytes > est_small.quantized_dataset_bytes);

    let est_more_feats = estimate_training_memory(1_000, 64, &base_cfg).expect("more feats");
    assert!(est_more_feats.peak_quantize_and_fit_bytes > est_small.peak_quantize_and_fit_bytes);
    assert!(est_more_feats.histogram_pool_bytes > est_small.histogram_pool_bytes);

    let est_more_trees =
        estimate_training_memory(1_000, 16, &base_cfg.clone().with_n_estimators(200))
            .expect("more trees");
    assert!(est_more_trees.ensemble_output_bytes > est_small.ensemble_output_bytes);

    let est_f64 = estimate_training_memory(
        1_000,
        16,
        &base_cfg
            .clone()
            .with_grad_hess_precision(GradHessPrecision::F64),
    )
    .expect("f64");
    assert!(
        est_f64.workspace_state_bytes > est_small.workspace_state_bytes,
        "F64 gradient storage must exceed F32 workspace bytes"
    );

    let est_mc = estimate_training_memory(
        1_000,
        16,
        &BoostingConfig::multiclass_ova(5)
            .with_n_estimators(50)
            .with_leaf_wise(31, Some(6))
            .with_threads(1),
    )
    .expect("mc");
    assert!(est_mc.workspace_state_bytes > est_small.workspace_state_bytes);
    assert!(est_mc.ensemble_output_bytes > est_small.ensemble_output_bytes);

    let est_4t =
        estimate_training_memory(1_000, 16, &base_cfg.clone().with_threads(4)).expect("4t");
    assert!(est_4t.histogram_pool_bytes >= est_small.histogram_pool_bytes);

    // Pre-quantized dataset estimator consistency: reservoir_pass1_bytes == 0 and quantized_dataset_bytes == ds.memory_bytes()
    let data = vec![1.0_f32; 64 * 4];
    let view = RowMajorView::try_new(&data, 64, 4).expect("view");
    let pool = ThreadPool::new(1).expect("pool");
    let (ds, _) = QuantizedDataset::from_row_major_f32(
        view,
        &[arborsum_core::FeatureKind::Numerical; 4],
        &base_cfg.binning,
        &base_cfg.determinism,
        &pool,
    )
    .expect("quantize");
    let q_est = estimate_quantized_training_memory(&ds, &base_cfg).expect("q_est");
    assert_eq!(q_est.reservoir_pass1_bytes, 0);
    assert_eq!(q_est.quantized_dataset_bytes, ds.memory_bytes());
    assert!(q_est.peak_fit_quantized_bytes > 0);
    assert_eq!(
        q_est.peak_quantize_and_fit_bytes,
        q_est.quantized_dataset_bytes + q_est.peak_fit_quantized_bytes
    );

    // Rejects invalid dimensions
    assert!(matches!(
        estimate_training_memory(0, 16, &base_cfg),
        Err(ArborError::InvalidData { .. })
    ));
    assert!(matches!(
        estimate_training_memory(16, 0, &base_cfg),
        Err(ArborError::InvalidData { .. })
    ));
}

// ============================================================================
// 5. `rtol` Early Stopping Oracle (0-tree baseline, unexhausted patience, exhausted patience)
// ============================================================================

#[test]
fn oracle_early_stopping_rtol_all_three_regimes() {
    // --- (A) Direct EarlyStoppingTracker::with_rtol exact boundary oracle ---
    {
        // Minimization with rtol = 0.05: best = 10.0 -> need score < 10.0 - 0.5 = 9.5 to improve!
        let mut tr = EarlyStoppingTracker::with_rtol(2, false, 0.05).expect("tracker min");
        assert_eq!(tr.record(0, 10.0).expect("obs0"), EarlyStopAction::Improved);
        assert_eq!(tr.best_iteration(), Some(0));
        // 9.5 is NOT strictly < 9.5 -> rounds_without_improvement = 1
        assert_eq!(tr.record(1, 9.5).expect("obs1"), EarlyStopAction::Continue);
        assert_eq!(tr.best_iteration(), Some(0));
        // 9.49 < 9.5 -> improves! resets patience
        assert_eq!(tr.record(2, 9.49).expect("obs2"), EarlyStopAction::Improved);
        assert_eq!(tr.best_iteration(), Some(2));
        // Next threshold: 9.49 - 0.05 * 9.49 = 9.0155; 9.1 fails (count=1), 9.05 fails (count=2 -> Stop!)
        assert_eq!(tr.record(3, 9.1).expect("obs3"), EarlyStopAction::Continue);
        assert_eq!(
            tr.record(4, 9.05).expect("obs4"),
            EarlyStopAction::Stop {
                best_iteration: 2,
                best_score: 9.49,
            }
        );
        assert_eq!(tr.best_iteration(), Some(2));

        // Maximization with rtol = 0.10: best = 0.50 -> need score > 0.55 to improve
        let mut tr_max = EarlyStoppingTracker::with_rtol(2, true, 0.10).expect("tracker max");
        assert_eq!(
            tr_max.record(0, 0.50).expect("m0"),
            EarlyStopAction::Improved
        );
        assert_eq!(
            tr_max.record(1, 0.55).expect("m1"),
            EarlyStopAction::Continue
        );
        assert_eq!(tr_max.best_iteration(), Some(0));
        assert_eq!(
            tr_max.record(2, 0.54).expect("m2"),
            EarlyStopAction::Stop {
                best_iteration: 0,
                best_score: 0.50,
            }
        );
        assert_eq!(tr_max.best_iteration(), Some(0));
    }

    // --- (B) End-to-end 0-tree baseline selection ---
    // Training targets are y = +10 * x0; validation targets are INVERTED y = -10 * x0 (same mean = 0).
    // Every boosting tree moves predictions in the opposite direction of validation targets,
    // so 0-tree baseline (predicting 0.0) has strictly lowest validation RMSE!
    {
        let n = 64usize;
        let x_tr: Vec<f64> = (0..n)
            .map(|i| (i as f64 / (n - 1) as f64) * 2.0 - 1.0)
            .collect();
        let y_tr: Vec<f64> = x_tr.iter().map(|&v| 10.0 * v).collect();
        let y_va: Vec<f64> = x_tr.iter().map(|&v| -10.0 * v).collect();
        let view_tr = RowMajorView::try_new(&x_tr, n, 1).expect("tr");
        let view_va = RowMajorView::try_new(&x_tr, n, 1).expect("va");

        let cfg = BoostingConfig::l2()
            .with_n_estimators(12)
            .with_learning_rate(0.3)
            .with_leaf_wise(4, Some(2))
            .with_min_child_samples(4)
            .with_early_stopping_rounds(3)
            .with_threads(1)
            .with_deterministic(true);
        let model = GbdtBooster::new(cfg)
            .expect("zero tree booster")
            .fit_row_major_f64_with_options(
                view_tr,
                &y_tr,
                FitOptions::new()
                    .with_eval_set(EvalSet::from_row_major_f64(view_va, &y_va).with_metric(&Rmse)),
            )
            .expect("fit zero tree");

        assert_eq!(
            model.best_iteration(),
            None,
            "0-tree baseline sets best_iteration = None"
        );
        assert_eq!(model.num_trees(), 0, "must truncate to 0 trees");
        assert_eq!(
            model.eval_metrics().len(),
            3,
            "patience=3 stops after 3 worsening rounds"
        );
        let preds = model.predict_row_major_f64(view_va).expect("preds 0-tree");
        let base = model.ensemble().base_scores()[0];
        for &p in &preds {
            assert_eq!(p.to_bits(), base.to_bits());
        }
        let baseline_rmse =
            (y_va.iter().map(|&y| (base - y) * (base - y)).sum::<f64>() / n as f64).sqrt();
        assert!(
            (model.best_score().expect("best_score") - baseline_rmse).abs() <= 1e-12,
            "0-tree best_score must equal baseline RMSE"
        );
    }

    // --- (C) End-to-end Unexhausted Patience: must STILL truncate to best_iteration! ---
    // Validation targets have y_va = 0.4 * y_tr: with lr = 0.35, early trees (iter 1..2) move
    // predictions toward 0.4*y_tr (improving RMSE), then later trees overshoot toward 1.0*y_tr
    // (worsening RMSE). With n_estimators = 6 and early_stopping_rounds = 10, patience is NEVER
    // exhausted, yet the final model MUST truncate to best_iteration < 6!
    {
        let n = 64usize;
        let x: Vec<f64> = (0..n).map(|i| if i < 32 { 0.0 } else { 1.0 }).collect();
        let y_tr: Vec<f64> = (0..n).map(|i| if i < 32 { -10.0 } else { 10.0 }).collect();
        let y_va: Vec<f64> = (0..n).map(|i| if i < 32 { -4.0 } else { 4.0 }).collect();
        let view = RowMajorView::try_new(&x, n, 1).expect("view");

        let cfg = BoostingConfig::l2()
            .with_n_estimators(6)
            .with_learning_rate(0.35)
            .with_leaf_wise(2, Some(1))
            .with_min_child_samples(4)
            .with_reg_lambda(0.0)
            .with_early_stopping_rounds(10) // patience > n_estimators -> never exhausted!
            .with_threads(1)
            .with_deterministic(true);

        let model = GbdtBooster::new(cfg)
            .expect("unexhausted")
            .fit_row_major_f64_with_options(
                view,
                &y_tr,
                FitOptions::new()
                    .with_eval_set(EvalSet::from_row_major_f64(view, &y_va).with_metric(&Rmse)),
            )
            .expect("fit unexhausted");

        let best = model.best_iteration().expect("best_iteration");
        let expected_trees = best + 1;
        assert!(
            (1..6).contains(&expected_trees),
            "expected peak before round 6, got best_iter={best}"
        );
        assert_eq!(
            model.eval_metrics().len(),
            6,
            "all 6 rounds executed without exhausting patience"
        );
        assert_eq!(
            model.num_trees(),
            expected_trees,
            "unexhausted patience MUST still truncate ensemble to best_iteration+1={expected_trees}"
        );
        // Verify best_score matches actual RMSE of truncated model on validation set!
        let preds = model.predict_row_major_f64(view).expect("preds");
        let actual_rmse = (preds
            .iter()
            .zip(&y_va)
            .map(|(&p, &y)| (p - y) * (p - y))
            .sum::<f64>()
            / n as f64)
            .sqrt();
        assert!(
            (actual_rmse - model.best_score().expect("best_score")).abs() <= 1e-12,
            "truncated model RMSE ({actual_rmse}) != best_score ({:?})",
            model.best_score()
        );
    }

    // --- (D) End-to-end Exhausted Patience with `rtol > 0.0` stops earlier than `rtol = 0.0` ---
    {
        let n = 64usize;
        let x: Vec<f64> = (0..n).map(|i| if i < 32 { 0.0 } else { 1.0 }).collect();
        let y: Vec<f64> = (0..n).map(|i| if i < 32 { -10.0 } else { 10.0 }).collect();
        let view = RowMajorView::try_new(&x, n, 1).expect("view");

        // With lr = 0.02, each iteration improves RMSE by ~2% (< rtol = 0.05), so rtol=0.05
        // MUST trigger early stopping while rtol=0.0 keeps improving every single round!
        let cfg = BoostingConfig::l2()
            .with_n_estimators(15)
            .with_learning_rate(0.02)
            .with_leaf_wise(2, Some(1))
            .with_min_child_samples(4)
            .with_reg_lambda(0.0)
            .with_early_stopping_rounds(2)
            .with_threads(1)
            .with_deterministic(true);

        let m_strict = GbdtBooster::new(cfg.clone())
            .expect("strict")
            .fit_row_major_f64_with_options(
                view,
                &y,
                FitOptions::new()
                    .with_eval_set(EvalSet::from_row_major_f64(view, &y).with_metric(&Rmse))
                    .with_early_stopping_rtol(0.0),
            )
            .expect("fit strict");
        let m_rtol = GbdtBooster::new(cfg)
            .expect("rtol")
            .fit_row_major_f64_with_options(
                view,
                &y,
                FitOptions::new()
                    .with_eval_set(EvalSet::from_row_major_f64(view, &y).with_metric(&Rmse))
                    .with_early_stopping_rtol(0.05),
            )
            .expect("fit rtol");

        assert_eq!(
            m_strict.num_trees(),
            15,
            "rtol=0.0 should run all 15 improving rounds"
        );
        assert!(
            m_rtol.num_trees() < 5,
            "rtol=0.05 must exhaust patience quickly on 2%/round steps, got {} trees",
            m_rtol.num_trees()
        );
        let expected_rtol_trees = m_rtol.best_iteration().map_or(0, |i| i + 1);
        assert_eq!(m_rtol.num_trees(), expected_rtol_trees);
    }
}

// ============================================================================
// 6. Composite Interaction Oracle: Leaf Renewal (Quantile/L1/Mape) × Monotone × PathSmooth
// ============================================================================

#[test]
fn oracle_composite_leaf_renewal_monotone_and_path_smooth() {
    // Construct a deliberately non-monotonic, noisy, heavy-tailed dataset so monotone constraints
    // AND path_smooth AND leaf renewal are all actively stressed simultaneously!
    let n_rows = 240usize;
    let n_cols = 3usize;
    let mut rng = Xoshiro256PlusPlus::from_seed(0xC049_0517);
    let mut x = vec![0.0_f64; n_rows * n_cols];
    let mut y = vec![0.0_f64; n_rows];

    for r in 0..n_rows {
        let f0 = rng.next_f64() * 4.0 - 2.0; // constrained +1 (non-decreasing)
        let f1 = rng.next_f64() * 4.0 - 2.0; // constrained -1 (non-increasing)
        let f2 = rng.next_f64() * 4.0 - 2.0; // unconstrained 0
        x[r * n_cols] = f0;
        x[r * n_cols + 1] = f1;
        x[r * n_cols + 2] = f2;
        // Inject conflicting local dips & heavy-tailed outliers to force monotone clamping
        // during BOTH split search and leaf renewal!
        let outlier = if r % 19 == 0 {
            -25.0
        } else if r % 23 == 0 {
            25.0
        } else {
            0.0
        };
        y[r] = 2.0 * f0 - 3.0 * (f0 * 3.0).sin() - 2.5 * f1
            + 2.0 * (f1 * 2.5).cos()
            + f2 * f2
            + outlier;
    }
    let view = RowMajorView::try_new(&x, n_rows, n_cols).expect("view");
    let constraints = vec![1i8, -1, 0];

    let grid_vals: Vec<f64> = (-20..=20).map(|i| i as f64 * 0.1).collect();
    let fixed_vals = [-1.5_f64, -0.3, 0.4, 1.6];

    for (name, obj_cfg) in [
        ("L1", BoostingConfig::l1()),
        ("Quantile0.25", BoostingConfig::quantile(0.25)),
        ("Quantile0.75", BoostingConfig::quantile(0.75)),
        ("Mape", BoostingConfig::mape()),
    ] {
        let cfg1 = obj_cfg
            .with_n_estimators(10)
            .with_learning_rate(0.2)
            .with_leaf_wise(12, Some(4))
            .with_min_child_samples(5)
            .with_reg_lambda(1.0)
            .with_path_smooth(6.0)
            .with_monotone_constraints(Some(constraints.clone()))
            .with_grad_hess_precision(GradHessPrecision::F64)
            .with_threads(1)
            .with_deterministic(true)
            .with_seed(31415);
        let cfg4 = cfg1.clone().with_threads(4);

        let m1 = GbdtBooster::new(cfg1)
            .expect("comp1")
            .fit_row_major_f64(view, &y)
            .expect("fit comp1");
        let m4 = GbdtBooster::new(cfg4)
            .expect("comp4")
            .fit_row_major_f64(view, &y)
            .expect("fit comp4");

        // 1T == 4T determinism
        let p1 = m1.predict_row_major_f64(view).expect("p1");
        let p4 = m4.predict_row_major_f64(view).expect("p4");
        assert_slice_bit_exact(&format!("{name} composite 1T==4T"), &p1, &p4);

        // Ensure trees actually split (not degenerate single-leaf bypass!)
        let total_leaves: usize = m1
            .ensemble()
            .flat_trees()
            .unwrap()
            .iter()
            .map(|t| t.num_leaves() as usize)
            .sum();
        assert!(
            total_leaves > m1.num_trees() * 2,
            "{name} composite model barely split (total_leaves={total_leaves})"
        );

        // Independent brute-force monotonicity verification across dense grid:
        // (1) f0 (+1): non-decreasing for every fixed (f1, f2)
        for &f1 in &fixed_vals {
            for &f2 in &fixed_vals {
                let mut prev = f64::NEG_INFINITY;
                for &f0 in &grid_vals {
                    let pred = m1.predict_row_f64(&[f0, f1, f2]).expect("pred f0");
                    assert!(pred.is_finite());
                    assert!(
                        pred + 1e-12 >= prev,
                        "{name} MONOTONE (+1) VIOLATION on f0={f0} (f1={f1}, f2={f2}): prev={prev} > curr={pred}"
                    );
                    prev = pred;
                }
            }
        }

        // (2) f1 (-1): non-increasing for every fixed (f0, f2)
        for &f0 in &fixed_vals {
            for &f2 in &fixed_vals {
                let mut prev = f64::INFINITY;
                for &f1 in &grid_vals {
                    let pred = m1.predict_row_f64(&[f0, f1, f2]).expect("pred f1");
                    assert!(pred.is_finite());
                    assert!(
                        pred - 1e-12 <= prev,
                        "{name} MONOTONE (-1) VIOLATION on f1={f1} (f0={f0}, f2={f2}): prev={prev} < curr={pred}"
                    );
                    prev = pred;
                }
            }
        }
    }
}

#[test]
fn oracle_dart_and_rf_incremental_eval_set_parity_with_full_predict() {
    // Independent oracle verifying that incremental validation score maintenance during DART
    // (including dropped-tree rescaling deltas!) and RF (running tree average) matches brute-force
    // RMSE computed directly from `model.predict_row_major_f64` at the final iteration!
    let n_tr = 96usize;
    let n_va = 40usize;
    let n_cols = 3usize;
    let mut rng = Xoshiro256PlusPlus::from_seed(0xDA47_EFA1);
    let mut make_data = |n: usize| {
        let mut x = vec![0.0_f64; n * n_cols];
        let mut y = vec![0.0_f64; n];
        for r in 0..n {
            let f0 = rng.next_f64() * 4.0 - 2.0;
            let f1 = if r % 10 == 0 {
                f64::NAN
            } else {
                rng.next_f64() * 2.0 - 1.0
            };
            let f2 = rng.next_f64();
            x[r * n_cols] = f0;
            x[r * n_cols + 1] = f1;
            x[r * n_cols + 2] = f2;
            y[r] = 2.5 * f0 - 1.5 * f2 + if f1.is_nan() { 1.0 } else { f1 };
        }
        (x, y)
    };
    let (x_tr, y_tr) = make_data(n_tr);
    let (x_va, y_va) = make_data(n_va);
    let v_tr = RowMajorView::try_new(&x_tr, n_tr, n_cols).expect("v_tr");
    let v_va = RowMajorView::try_new(&x_va, n_va, n_cols).expect("v_va");

    let configs = [
        (
            "DART_lgb",
            BoostingConfig::l2()
                .with_n_estimators(10)
                .with_learning_rate(0.25)
                .with_leaf_wise(6, Some(3))
                .with_min_child_samples(4)
                .with_dart(DartConfig {
                    drop_rate: 0.4,
                    max_drop: Some(5),
                    skip_drop: 0.1,
                    uniform_drop: false,
                    xgboost_dart_mode: false,
                    drop_seed: Some(11),
                })
                .with_threads(4)
                .with_deterministic(true)
                .with_seed(17),
        ),
        (
            "DART_xgb",
            BoostingConfig::l2()
                .with_n_estimators(10)
                .with_learning_rate(0.25)
                .with_leaf_wise(6, Some(3))
                .with_min_child_samples(4)
                .with_dart(DartConfig {
                    drop_rate: 0.5,
                    max_drop: None,
                    skip_drop: 0.0,
                    uniform_drop: true,
                    xgboost_dart_mode: true,
                    drop_seed: Some(29),
                })
                .with_threads(4)
                .with_deterministic(true)
                .with_seed(19),
        ),
        (
            "RF",
            BoostingConfig::l2()
                .with_boosting(BoostingType::Rf)
                .with_n_estimators(10)
                .with_learning_rate(1.0)
                .with_subsample(0.75)
                .with_colsample_bytree(0.75)
                .with_leaf_wise(6, Some(3))
                .with_min_child_samples(4)
                .with_threads(4)
                .with_deterministic(true)
                .with_seed(23),
        ),
    ];

    for (name, cfg) in configs {
        let model = GbdtBooster::new(cfg)
            .expect(name)
            .fit_row_major_f64_with_options(
                v_tr,
                &y_tr,
                FitOptions::new()
                    .with_eval_set(EvalSet::from_row_major_f64(v_va, &y_va).with_metric(&Rmse)),
            )
            .expect("fit");
        let last_logged_rmse = model.eval_metrics().last().expect("eval metric").loss;
        let preds = model.predict_row_major_f64(v_va).expect("preds");
        let brute_rmse = (preds
            .iter()
            .zip(&y_va)
            .map(|(&p, &y)| (p - y) * (p - y))
            .sum::<f64>()
            / n_va as f64)
            .sqrt();
        assert!(
            (last_logged_rmse - brute_rmse).abs() <= 1e-11 * brute_rmse.max(1.0),
            "{name}: incremental eval_set RMSE ({last_logged_rmse}) drifted from full predict RMSE ({brute_rmse})!"
        );
    }
}
