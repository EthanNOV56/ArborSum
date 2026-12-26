//! Comprehensive adversarial verification suite for Wave 2B GBDT features:
//! - Issue #4: native `f64` targets/weights & `GradHessPrecision::F64` (`+1e13` offset invariance,
//!   `1e-9` & `1e-50` micro-scale equivariance, `1e12` macro weights & overflow rejection,
//!   integer-weight == row-replicated equivalence, custom `Objective` `F64` vs legacy rejection,
//!   and `0`-ULP `1T == 4T` within each mode (`ForceColWise`, `ForceRowWise`, `Auto`) plus
//!   cross-mode numerical parity across all 12 built-in objectives).
//! - Issue #8: `Mape`, `MulticlassOva` (0-ULP K-binary parity + empty/single-class + LightGBM `.txt`
//!   round-trip), `XeNdcg` (degenerate queries + extreme saturation + convergence + `1T == 4T`),
//!   `BoostingType::Rf` (config validation + single-round/multi-round exact averaging + running-avg
//!   early stopping), and `BoostingType::Dart` (config validation + `0`-ULP `Gbdt` boundary parity
//!   + active dropout `workspace.scores()`/`eval_metrics` vs `TreeEnsemble` parity + `1T == 4T`).
//! - Issue #13: `EarlyStoppingTracker` & `FitOptions` relative tolerance `rtol`.
//! - Issue #14: `GbdtModel::into_ensemble` zero-clone ownership transfer.
//! - Issue #15a: `estimate_training_memory` / `estimate_training_bytes` / `estimate_quantized_training_memory`.
//! - Issue #17: pool-free sequential prediction across `RowBlockView`, `ColMajorView` (including
//!   strided poisoned padding), and `CsrView`.
#![forbid(unsafe_code)]

use arborsum_core::config::{
    BinningConfig, BoostingConfig, BoostingType, DartConfig, DeterminismConfig, GossConfig,
    GradHessPrecision, ObjectiveSpec, ParallelMode,
};
use arborsum_core::dataset::{ColMajorView, CsrView, QuantizedDataset, RowBlockView, RowMajorView};
use arborsum_core::error::{ArborError, Result};
use arborsum_core::parallel::ThreadPool;
use arborsum_core::rng::Xoshiro256PlusPlus;
use arborsum_core::tree::TreeEnsemble;
use arborsum_core::types::{FeatureKind, GradHess, GradHessF64};
use arborsum_gbdt::{
    EarlyStopAction, EarlyStoppingTracker, EvalSet, EvalTargets, FitOptions, GbdtBooster, Mape,
    MapeObjective, Metric, MulticlassError, MulticlassOvaLogLoss, NdcgAtK, Objective,
    TrainingTargets, XeNdcgObjective, estimate_quantized_training_memory, estimate_training_bytes,
    estimate_training_memory, metrics,
};

fn assert_same_split_topology(a: &TreeEnsemble, b: &TreeEnsemble, label: &str) {
    assert_eq!(a.num_trees(), b.num_trees(), "{label}: num_trees mismatch");
    for (t_idx, (ta, tb)) in a
        .flat_trees()
        .unwrap()
        .iter()
        .zip(b.flat_trees().unwrap().iter())
        .enumerate()
    {
        assert_eq!(
            ta.nodes().len(),
            tb.nodes().len(),
            "{label}: tree {t_idx} node count mismatch"
        );
        for (n_idx, (na, nb)) in ta.nodes().iter().zip(tb.nodes().iter()).enumerate() {
            assert_eq!(
                na.is_leaf(),
                nb.is_leaf(),
                "{label}: tree {t_idx} node {n_idx} leaf mismatch"
            );
            if !na.is_leaf() {
                assert_eq!(
                    na.feature, nb.feature,
                    "{label}: tree {t_idx} node {n_idx} split feature mismatch"
                );
                assert_eq!(
                    na.threshold_or_value.to_bits(),
                    nb.threshold_or_value.to_bits(),
                    "{label}: tree {t_idx} node {n_idx} split threshold mismatch"
                );
                assert_eq!(na.left_child, nb.left_child);
                assert_eq!(na.right_child(), nb.right_child());
            }
        }
    }
}

fn assert_bits_eq(a: &[f64], b: &[f64], label: &str) {
    assert_eq!(a.len(), b.len(), "{label}: length mismatch");
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{label}: mismatch at index {i}: {x:.17e} vs {y:.17e}"
        );
    }
}

// ============================================================================
// Issue #4: +1e13 Target Offset Invariance (N = 4096 spanning >= 2 blocks)
// ============================================================================

#[test]
fn issue4_target_offset_1e13_invariance_across_regression_objectives() -> Result<()> {
    let n_rows = 4_096usize;
    let n_cols = 4usize;
    let mut x = vec![0.0_f64; n_rows * n_cols];
    let mut y_base = vec![0.0_f64; n_rows];
    let mut y_shift = vec![0.0_f64; n_rows];
    let offset = 1e13_f64;

    for r in 0..n_rows {
        let f0 = ((r * 37) % 101) as f64 / 50.0 - 1.0;
        let f1 = ((r * 53) % 97) as f64 / 48.5 - 1.0;
        let f2 = ((r * 71) % 89) as f64 / 44.5 - 1.0;
        let f3 = ((r * 19) % 83) as f64 / 41.5 - 1.0;
        x[r * n_cols] = f0;
        x[r * n_cols + 1] = f1;
        x[r * n_cols + 2] = f2;
        x[r * n_cols + 3] = f3;
        let signal = if f0 > 0.1 { 2.0 } else { -2.0 }
            + if f1 > 0.0 { 1.0 } else { -1.0 }
            + if f2 > -0.2 { 0.5 } else { -0.5 };
        y_shift[r] = offset + signal;
        y_base[r] = y_shift[r] - offset;
    }

    let view = RowMajorView::try_new(&x, n_rows, n_cols)?;
    let pool = ThreadPool::new(2)?;
    let kinds = vec![FeatureKind::Numerical; n_cols];
    let binning = BinningConfig::default();
    let det = DeterminismConfig::new()
        .with_seed(42)
        .with_deterministic(true);
    let (ds, mappers) = QuantizedDataset::from_block(view.into(), &kinds, &binning, &det, &pool)?;

    for (label, obj) in [
        ("L2", ObjectiveSpec::L2),
        ("Huber", ObjectiveSpec::Huber { delta: 0.5 }),
        ("L1", ObjectiveSpec::L1),
        ("Quantile(0.75)", ObjectiveSpec::Quantile { alpha: 0.75 }),
    ] {
        let cfg = BoostingConfig::default()
            .with_objective(obj)
            .with_n_estimators(6)
            .with_learning_rate(0.15)
            .with_leaf_wise(8, Some(4))
            .with_min_child_samples(16)
            .with_reg_lambda(1.0)
            .with_threads(2)
            .with_deterministic(true)
            .with_grad_hess_precision(GradHessPrecision::F64);
        let booster = GbdtBooster::new(cfg)?;
        let m_base = booster.fit_quantized_f64_with_pool(
            &ds,
            &mappers,
            &y_base,
            FitOptions::new(),
            &pool,
        )?;
        let m_shift = booster.fit_quantized_f64_with_pool(
            &ds,
            &mappers,
            &y_shift,
            FitOptions::new(),
            &pool,
        )?;

        assert_same_split_topology(m_base.ensemble(), m_shift.ensemble(), label);

        let mut p_base = vec![0.0_f64; n_rows];
        let mut p_shift = vec![0.0_f64; n_rows];
        m_base.predict_row_major_f64_seq_into(view, false, &mut p_base)?;
        m_shift.predict_row_major_f64_seq_into(view, false, &mut p_shift)?;
        let max_err = p_base
            .iter()
            .zip(&p_shift)
            .map(|(&pb, &ps)| (ps - (pb + offset)).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_err <= 1e-2,
            "{label}: +1e13 offset prediction error {max_err:e} exceeded 1e-2"
        );
    }

    // Also check shift-invariant `metrics::r2_score_f64` at +1e13!
    let r2_base = metrics::r2_score_f64(&y_base, &y_base, None)?;
    let r2_shift = metrics::r2_score_f64(&y_shift, &y_shift, None)?;
    assert!((r2_base - 1.0).abs() < 1e-12);
    assert!((r2_shift - 1.0).abs() < 1e-12);
    Ok(())
}

// ============================================================================
// Issue #4: 1e-9 & 1e-50 Micro-Scale Equivariance (below f32::MIN_POSITIVE!)
// ============================================================================

#[test]
fn issue4_micro_scale_1e_minus_9_and_1e_minus_50_equivariance() -> Result<()> {
    let n_rows = 256usize;
    let n_cols = 3usize;
    let mut x = vec![0.0_f64; n_rows * n_cols];
    let mut y_unit = vec![0.0_f64; n_rows];
    let mut y_pois_unit = vec![0.0_f64; n_rows];

    for r in 0..n_rows {
        let f0 = ((r * 13) % 64) as f64 / 32.0 - 1.0;
        let f1 = ((r * 29) % 61) as f64 / 30.5 - 1.0;
        let f2 = ((r * 47) % 59) as f64 / 29.5 - 1.0;
        x[r * n_cols] = f0;
        x[r * n_cols + 1] = f1;
        x[r * n_cols + 2] = f2;
        let sig = 1.4 * f0 - 0.9 * f1 + 0.4 * f2;
        y_unit[r] = sig;
        y_pois_unit[r] = (0.4 * sig).exp();
    }

    let view = RowMajorView::try_new(&x, n_rows, n_cols)?;
    let pool = ThreadPool::new(2)?;
    let kinds = vec![FeatureKind::Numerical; n_cols];
    let binning = BinningConfig::default();
    let det = DeterminismConfig::new()
        .with_seed(7)
        .with_deterministic(true);
    let (ds, mappers) = QuantizedDataset::from_block(view.into(), &kinds, &binning, &det, &pool)?;

    for scale in [1e-9_f64, 1e-50_f64] {
        let y_scaled: Vec<f64> = y_unit.iter().map(|&v| v * scale).collect();
        for (label, base_obj, scaled_obj) in [
            ("L2", ObjectiveSpec::L2, ObjectiveSpec::L2),
            ("L1", ObjectiveSpec::L1, ObjectiveSpec::L1),
            (
                "Quantile(0.25)",
                ObjectiveSpec::Quantile { alpha: 0.25 },
                ObjectiveSpec::Quantile { alpha: 0.25 },
            ),
            (
                "Huber",
                ObjectiveSpec::Huber { delta: 0.5 },
                ObjectiveSpec::Huber { delta: scale * 0.5 },
            ),
        ] {
            let make_cfg = |obj: ObjectiveSpec| {
                BoostingConfig::default()
                    .with_objective(obj)
                    .with_n_estimators(5)
                    .with_learning_rate(0.2)
                    .with_leaf_wise(8, Some(4))
                    .with_min_child_samples(8)
                    .with_min_child_weight(0.0)
                    .with_reg_alpha(0.0)
                    .with_reg_lambda(1.0)
                    .with_min_split_gain(0.0)
                    .with_threads(2)
                    .with_deterministic(true)
                    .with_grad_hess_precision(GradHessPrecision::F64)
            };
            let m_unit = GbdtBooster::new(make_cfg(base_obj))?.fit_quantized_f64_with_pool(
                &ds,
                &mappers,
                &y_unit,
                FitOptions::new(),
                &pool,
            )?;
            let m_scaled = GbdtBooster::new(make_cfg(scaled_obj))?.fit_quantized_f64_with_pool(
                &ds,
                &mappers,
                &y_scaled,
                FitOptions::new(),
                &pool,
            )?;

            assert!(
                m_scaled
                    .ensemble()
                    .flat_trees()
                    .unwrap()
                    .iter()
                    .any(|t| t.num_leaves() > 1),
                "{label} (scale={scale:e}) collapsed to constant stumps"
            );
            assert_same_split_topology(
                m_unit.ensemble(),
                m_scaled.ensemble(),
                &format!("{label} scale={scale:e}"),
            );

            let p_unit = m_unit.predict_row_major_f64(view)?;
            let p_scaled = m_scaled.predict_row_major_f64(view)?;
            let max_rel = p_unit
                .iter()
                .zip(&p_scaled)
                .map(|(&u, &s)| (s / scale - u).abs() / u.abs().max(1e-6))
                .fold(0.0_f64, f64::max);
            assert!(
                max_rel < 1e-12,
                "{label} (scale={scale:e}): max relative scaling error {max_rel:e} >= 1e-12"
            );
        }

        // Poisson micro-scale: y_scaled = scale * exp(signal) -> log-link shift by ln(scale).
        let y_pois_scaled: Vec<f64> = y_pois_unit.iter().map(|&v| v * scale).collect();
        let p_cfg = BoostingConfig::poisson(0.7)
            .with_n_estimators(4)
            .with_learning_rate(0.2)
            .with_leaf_wise(8, Some(4))
            .with_min_child_samples(8)
            .with_min_child_weight(0.0)
            .with_reg_lambda(0.0)
            .with_threads(2)
            .with_deterministic(true)
            .with_grad_hess_precision(GradHessPrecision::F64);
        let m_pois_s = GbdtBooster::new(p_cfg)?.fit_quantized_f64_with_pool(
            &ds,
            &mappers,
            &y_pois_scaled,
            FitOptions::new(),
            &pool,
        )?;
        let preds = m_pois_s.predict_row_major_f64(view)?;
        assert!(preds.iter().all(|p| p.is_finite() && *p > 0.0));
        if scale >= 1e-15 {
            // Within Poisson's `[-50, 50]` raw-margin clamp (`exp(-50) ~ 1.9e-22`),
            // trees split cleanly and preserve positive micro-scale predictions.
            assert!(
                m_pois_s
                    .ensemble()
                    .flat_trees()
                    .unwrap()
                    .iter()
                    .any(|t| t.num_leaves() > 1),
                "Poisson scale={scale:e} collapsed to constant stumps"
            );
        }
    }
    Ok(())
}

// ============================================================================
// Issue #4: 1e12 Macro Weights & Overflow Rejection
// ============================================================================

#[test]
fn issue4_macro_weights_1e12_and_overflow_rejection() -> Result<()> {
    let n_rows = 200usize;
    let n_cols = 3usize;
    let mut x = vec![0.0_f64; n_rows * n_cols];
    let mut y = vec![0.0_f64; n_rows];
    for r in 0..n_rows {
        let f0 = ((r * 17) % 53) as f64 / 52.0;
        let f1 = ((r * 31) % 47) as f64 / 46.0;
        let f2 = ((r * 11) % 43) as f64 / 42.0;
        x[r * n_cols] = f0;
        x[r * n_cols + 1] = f1;
        x[r * n_cols + 2] = f2;
        y[r] = 2.0 * f0 - 1.3 * f1 + 0.5 * f2;
    }
    let view = RowMajorView::try_new(&x, n_rows, n_cols)?;
    let w_1e12 = vec![1e12_f64; n_rows];

    let cfg_unw = BoostingConfig::l2()
        .with_n_estimators(5)
        .with_learning_rate(0.15)
        .with_leaf_wise(8, Some(4))
        .with_min_child_samples(6)
        .with_min_child_weight(1e-3)
        .with_reg_lambda(1.0)
        .with_threads(2)
        .with_deterministic(true)
        .with_grad_hess_precision(GradHessPrecision::F64);
    let cfg_1e12 = cfg_unw
        .clone()
        .with_min_child_weight(1e-3 * 1e12)
        .with_reg_lambda(1.0 * 1e12);

    let m_unw = GbdtBooster::new(cfg_unw)?.fit_row_major_f64(view, &y)?;
    let m_1e12 = GbdtBooster::new(cfg_1e12)?.fit_row_major_f64_with_options(
        view,
        &y,
        FitOptions::new().with_sample_weight_f64(&w_1e12),
    )?;
    assert_same_split_topology(m_unw.ensemble(), m_1e12.ensemble(), "w=1e12 vs unweighted");
    let p_unw = m_unw.predict_row_major_f64(view)?;
    let p_1e12 = m_1e12.predict_row_major_f64(view)?;
    let max_rel = p_unw
        .iter()
        .zip(&p_1e12)
        .map(|(&a, &b)| (a - b).abs() / a.abs().max(1.0))
        .fold(0.0_f64, f64::max);
    assert!(max_rel < 1e-12, "w=1e12 rel diff {max_rel:e} >= 1e-12");

    // Overflow rejection: w_i = 1e40 rejected on F32, accepted on F64!
    let w_1e40 = vec![1e40_f64; n_rows];
    let cfg_f32 = BoostingConfig::l2()
        .with_n_estimators(2)
        .with_min_child_samples(4)
        .with_threads(1)
        .with_grad_hess_precision(GradHessPrecision::F32);
    let cfg_f64 = cfg_f32
        .clone()
        .with_grad_hess_precision(GradHessPrecision::F64);
    assert!(matches!(
        GbdtBooster::new(cfg_f32.clone())?.fit_row_major_f64_with_options(
            view,
            &y,
            FitOptions::new().with_sample_weight_f64(&w_1e40),
        ),
        Err(ArborError::InvalidFloat { .. })
    ));
    assert!(
        GbdtBooster::new(cfg_f64.clone())?
            .fit_row_major_f64_with_options(
                view,
                &y,
                FitOptions::new().with_sample_weight_f64(&w_1e40),
            )
            .is_ok()
    );

    // sum_w = +inf (`[1e308, 1e308, ...]`) rejected cleanly in BOTH F32 and F64.
    let w_inf_sum = vec![1e308_f64; n_rows];
    for cfg in [cfg_f32, cfg_f64] {
        assert!(matches!(
            GbdtBooster::new(cfg)?.fit_row_major_f64_with_options(
                view,
                &y,
                FitOptions::new().with_sample_weight_f64(&w_inf_sum),
            ),
            Err(ArborError::InvalidData {
                context: "weights",
                ..
            })
        ));
    }
    Ok(())
}

// ============================================================================
// Issue #4: Integer-Weight == Row-Replicated Equivalence under F64
// ============================================================================

#[test]
fn issue4_integer_weight_vs_row_replicated_equivalence_f64() -> Result<()> {
    let n_base = 64usize;
    let n_cols = 3usize;
    let mults = [1usize, 2, 3, 5];
    let mut x_base = vec![0.0_f64; n_base * n_cols];
    let mut w_base = vec![0.0_f64; n_base];
    let mut y_reg = vec![0.0_f64; n_base];
    let mut y_bin = vec![0.0_f64; n_base];
    let mut y_mc = vec![0.0_f64; n_base];
    let mut y_pos = vec![0.0_f64; n_base];

    let mut x_rep = Vec::new();
    let mut y_reg_rep = Vec::new();
    let mut y_bin_rep = Vec::new();
    let mut y_mc_rep = Vec::new();
    let mut y_pos_rep = Vec::new();

    for i in 0..n_base {
        let f0 = ((i * 7) % 19) as f64 / 18.0;
        let f1 = ((i * 11) % 17) as f64 / 16.0;
        let f2 = ((i * 5) % 13) as f64 / 12.0;
        x_base[i * n_cols] = f0;
        x_base[i * n_cols + 1] = f1;
        x_base[i * n_cols + 2] = f2;
        let m = mults[i % mults.len()];
        w_base[i] = m as f64;
        let val = (i as f64 + 0.37).sin() + 0.1;
        y_reg[i] = val;
        y_bin[i] = if val > 0.1 { 1.0 } else { 0.0 };
        y_mc[i] = if val < -0.3 {
            0.0
        } else if val < 0.4 {
            1.0
        } else {
            2.0
        };
        y_pos[i] = (val + 1.5).max(0.05);

        for _ in 0..m {
            x_rep.extend_from_slice(&[f0, f1, f2]);
            y_reg_rep.push(y_reg[i]);
            y_bin_rep.push(y_bin[i]);
            y_mc_rep.push(y_mc[i]);
            y_pos_rep.push(y_pos[i]);
        }
    }

    let n_rep = y_reg_rep.len();
    let pool = ThreadPool::new(1)?;
    let kinds = vec![FeatureKind::Numerical; n_cols];
    let binning = BinningConfig::new()
        .with_max_bin(64)
        .with_min_data_in_bin(1)
        .with_subsample_for_bin(n_rep)
        .with_efb(false);
    let det = DeterminismConfig::new()
        .with_seed(11)
        .with_deterministic(true);

    let v_base = RowMajorView::try_new(&x_base, n_base, n_cols)?;
    let v_rep = RowMajorView::try_new(&x_rep, n_rep, n_cols)?;
    let (ds_base, mappers) =
        QuantizedDataset::from_block(v_base.into(), &kinds, &binning, &det, &pool)?;
    let mut sq = arborsum_core::StreamingQuantizer::try_from_mappers(mappers.clone(), n_rep, 0.7)?;
    sq.push_pass2(v_rep.into(), &pool)?;
    let (ds_rep, _) = sq.finish()?;

    let cases: [(&str, ObjectiveSpec, &[f64], &[f64]); 7] = [
        ("L2", ObjectiveSpec::L2, &y_reg, &y_reg_rep),
        (
            "Huber",
            ObjectiveSpec::Huber { delta: 0.7 },
            &y_reg,
            &y_reg_rep,
        ),
        ("Mape", ObjectiveSpec::Mape, &y_reg, &y_reg_rep),
        (
            "BinaryLogLoss",
            ObjectiveSpec::BinaryLogLoss,
            &y_bin,
            &y_bin_rep,
        ),
        (
            "MulticlassSoftmax(3)",
            ObjectiveSpec::MulticlassSoftmax { num_classes: 3 },
            &y_mc,
            &y_mc_rep,
        ),
        (
            "Poisson",
            ObjectiveSpec::Poisson {
                max_delta_step: 0.7,
            },
            &y_pos,
            &y_pos_rep,
        ),
        (
            "Tweedie",
            ObjectiveSpec::Tweedie {
                variance_power: 1.5,
            },
            &y_pos,
            &y_pos_rep,
        ),
    ];

    for (label, obj, yb, yr) in cases {
        let cfg = BoostingConfig::default()
            .with_objective(obj)
            .with_n_estimators(4)
            .with_learning_rate(0.15)
            .with_leaf_wise(6, Some(3))
            .with_min_child_samples(1)
            .with_min_child_weight(0.0)
            .with_reg_lambda(1.0)
            .with_path_smooth(0.0)
            .with_threads(1)
            .with_deterministic(true)
            .with_grad_hess_precision(GradHessPrecision::F64);
        let booster = GbdtBooster::new(cfg)?;
        let m_w = booster.fit_quantized_f64_with_pool(
            &ds_base,
            &mappers,
            yb,
            FitOptions::new().with_sample_weight_f64(&w_base),
            &pool,
        )?;
        let m_r =
            booster.fit_quantized_f64_with_pool(&ds_rep, &mappers, yr, FitOptions::new(), &pool)?;

        assert_same_split_topology(m_w.ensemble(), m_r.ensemble(), label);
        let p_w = m_w.predict_row_major_f64(v_base)?;
        let p_r = m_r.predict_row_major_f64(v_base)?;
        let max_rel = p_w
            .iter()
            .zip(&p_r)
            .map(|(&a, &b)| (a - b).abs() / a.abs().max(1.0))
            .fold(0.0_f64, f64::max);
        assert!(
            max_rel <= 1e-13,
            "{label}: F64 integer-weight vs row-replicated max_rel={max_rel:e} > 1e-13"
        );
    }

    // Dyadic targets + power-of-two weights `{1, 2, 4}` summing to `128 = 2^7` ->
    // `base_score`, gradients, and histogram sums are exact dyadic rationals -> 0-ULP bit-identical!
    let mut y_dyadic = vec![0.0_f64; n_base];
    let mut w_pow2 = vec![0.0_f64; n_base];
    let mut x_rep2 = Vec::new();
    let mut y_rep2 = Vec::new();
    let pow2_cycle = [1usize, 1, 2, 4]; // sum = 8 -> 16 * 8 = 128 (power of two)
    for i in 0..n_base {
        let m = pow2_cycle[i % pow2_cycle.len()];
        w_pow2[i] = m as f64;
        y_dyadic[i] = ((i % 8) as f64) * 0.25;
        for _ in 0..m {
            x_rep2.extend_from_slice(&x_base[i * n_cols..(i + 1) * n_cols]);
            y_rep2.push(y_dyadic[i]);
        }
    }
    let v_rep2 = RowMajorView::try_new(&x_rep2, y_rep2.len(), n_cols)?;
    let mut sq2 =
        arborsum_core::StreamingQuantizer::try_from_mappers(mappers.clone(), y_rep2.len(), 0.7)?;
    sq2.push_pass2(v_rep2.into(), &pool)?;
    let (ds_rep2, _) = sq2.finish()?;
    let cfg_dyadic = BoostingConfig::l2()
        .with_n_estimators(1)
        .with_learning_rate(0.25)
        .with_leaf_wise(6, Some(3))
        .with_min_child_samples(1)
        .with_min_child_weight(0.0)
        .with_reg_lambda(1.0)
        .with_threads(1)
        .with_deterministic(true)
        .with_grad_hess_precision(GradHessPrecision::F64);
    let m_w2 = GbdtBooster::new(cfg_dyadic.clone())?.fit_quantized_f64_with_pool(
        &ds_base,
        &mappers,
        &y_dyadic,
        FitOptions::new().with_sample_weight_f64(&w_pow2),
        &pool,
    )?;
    let m_r2 = GbdtBooster::new(cfg_dyadic)?.fit_quantized_f64_with_pool(
        &ds_rep2,
        &mappers,
        &y_rep2,
        FitOptions::new(),
        &pool,
    )?;
    assert_bits_eq(
        &m_w2.predict_row_major_f64(v_base)?,
        &m_r2.predict_row_major_f64(v_base)?,
        "dyadic pow2 0-ULP",
    );
    Ok(())
}

// ============================================================================
// Issue #4: Custom Objective F64 Support vs Legacy Custom Objective Rejection
// ============================================================================

#[test]
fn issue4_custom_objective_f64_and_legacy_rejection() -> Result<()> {
    #[derive(Debug)]
    struct LegacyF32OnlyObj;

    impl Objective for LegacyF32OnlyObj {
        fn name(&self) -> &'static str {
            "legacy_f32_only"
        }

        fn validate_targets(&self, data: &TrainingTargets<'_>, n_rows: usize) -> Result<()> {
            arborsum_core::validate_l2_targets_slice(data.targets, n_rows)
        }

        fn init_scores(
            &self,
            data: &TrainingTargets<'_>,
            det: &DeterminismConfig,
            pool: &ThreadPool,
        ) -> Result<Vec<f64>> {
            Ok(vec![arborsum_core::l2_init_score_slice(
                data.targets,
                data.weights,
                det,
                pool,
            )?])
        }

        fn compute_gradients(
            &self,
            scores: &[f64],
            data: &TrainingTargets<'_>,
            _output_idx: usize,
            out_gh: &mut [GradHess],
            _pool: &ThreadPool,
        ) -> Result<()> {
            for (i, dst) in out_gh.iter_mut().enumerate() {
                *dst = GradHess::new((scores[i] - data.targets.at_f64(i)) as f32, 1.0);
            }
            Ok(())
        }
    }

    #[derive(Debug)]
    struct NativeF64Obj;

    impl Objective for NativeF64Obj {
        fn name(&self) -> &'static str {
            "native_f64_obj"
        }

        fn validate_targets(&self, data: &TrainingTargets<'_>, n_rows: usize) -> Result<()> {
            arborsum_core::validate_l2_targets_slice(data.targets, n_rows)
        }

        fn init_scores(
            &self,
            data: &TrainingTargets<'_>,
            det: &DeterminismConfig,
            pool: &ThreadPool,
        ) -> Result<Vec<f64>> {
            Ok(vec![arborsum_core::l2_init_score_slice(
                data.targets,
                data.weights,
                det,
                pool,
            )?])
        }

        fn compute_gradients(
            &self,
            scores: &[f64],
            data: &TrainingTargets<'_>,
            _output_idx: usize,
            out_gh: &mut [GradHess],
            _pool: &ThreadPool,
        ) -> Result<()> {
            for (i, dst) in out_gh.iter_mut().enumerate() {
                *dst = GradHess::new((scores[i] - data.targets.at_f64(i)) as f32, 1.0);
            }
            Ok(())
        }

        fn compute_gradients_f64(
            &self,
            scores: &[f64],
            data: &TrainingTargets<'_>,
            _output_idx: usize,
            out_gh: &mut [GradHessF64],
            _pool: &ThreadPool,
        ) -> Result<()> {
            for (i, dst) in out_gh.iter_mut().enumerate() {
                *dst = GradHessF64::new(scores[i] - data.targets.at_f64(i), 1.0);
            }
            Ok(())
        }
    }

    let n = 64usize;
    let x: Vec<f64> = (0..n).map(|i| i as f64 / 64.0).collect();
    let y: Vec<f64> = x.iter().map(|&v| 2.0 * v + 1.0).collect();
    let view = RowMajorView::try_new(&x, n, 1)?;

    // Legacy custom objective succeeds on F32 and explicitly fails on F64.
    let cfg_f32 = BoostingConfig::l2()
        .with_n_estimators(3)
        .with_min_child_samples(4)
        .with_threads(1);
    let legacy = LegacyF32OnlyObj;
    assert!(
        GbdtBooster::new(cfg_f32.clone())?
            .fit_row_major_f64_with_options(
                view,
                &y,
                FitOptions::new().with_custom_objective(&legacy),
            )
            .is_ok()
    );
    let cfg_f64 = cfg_f32.with_grad_hess_precision(GradHessPrecision::F64);
    assert!(matches!(
        GbdtBooster::new(cfg_f64.clone())?.fit_row_major_f64_with_options(
            view,
            &y,
            FitOptions::new().with_custom_objective(&legacy),
        ),
        Err(ArborError::InvalidConfig {
            field: "grad_hess_precision",
            ..
        })
    ));

    // Native F64 custom objective fails closed when EvalSet omits an explicit metric (#19),
    // and succeeds with an explicit metric (`Rmse`), matching built-in L2!
    let native = NativeF64Obj;
    assert!(matches!(
        GbdtBooster::new(cfg_f64.clone())?.fit_row_major_f64_with_options(
            view,
            &y,
            FitOptions::new()
                .with_custom_objective(&native)
                .with_eval_set(EvalSet::from_row_major_f64(view, &y)),
        ),
        Err(ArborError::InvalidConfig {
            field: "eval_set.metric",
            ..
        })
    ));
    let m_custom = GbdtBooster::new(cfg_f64.clone())?.fit_row_major_f64_with_options(
        view,
        &y,
        FitOptions::new()
            .with_custom_objective(&native)
            .with_eval_set(EvalSet::from_row_major_f64(view, &y).with_metric(&arborsum_gbdt::Rmse)),
    )?;
    let m_builtin = GbdtBooster::new(cfg_f64)?.fit_row_major_f64(view, &y)?;
    assert_eq!(m_custom.ensemble(), m_builtin.ensemble());
    assert_eq!(m_custom.eval_metrics().len(), 3);
    Ok(())
}

// ============================================================================
// Issue #4 + #8: 0-ULP 1T == 4T & ColWise == RowWise == Auto Determinism
// across ALL 12 built-in objectives under GradHessPrecision::F64
// ============================================================================

#[test]
fn issue4_and_issue8_zero_ulp_1t_eq_4t_and_modes_all_12_objectives_f64() -> Result<()> {
    let n_rows = 320usize;
    let n_cols = 8usize;
    let kinds = [
        FeatureKind::Numerical,
        FeatureKind::Numerical,
        FeatureKind::Categorical { cardinality: 12 },
        FeatureKind::Numerical,
        FeatureKind::Numerical,
        FeatureKind::Numerical,
        FeatureKind::Numerical,
        FeatureKind::Numerical,
    ];
    let mut rng = Xoshiro256PlusPlus::from_seed(9001);
    let mut x = vec![0.0_f64; n_rows * n_cols];
    let mut y_reg = vec![0.0_f64; n_rows];
    let mut y_pos = vec![0.0_f64; n_rows];
    let mut y_bin = vec![0.0_f64; n_rows];
    let mut y_mc = vec![0.0_f64; n_rows];
    let mut y_rank = vec![0.0_f64; n_rows];
    for r in 0..n_rows {
        let base = r * n_cols;
        let f0 = (r % 16) as f64; // DenseU4
        let f1 = if r % 19 == 0 {
            f64::NAN
        } else {
            rng.next_f64() * 4.0 - 2.0
        };
        let c2 = (r % 12) as f64; // Categorical
        let f3 = if r % 5 == 0 {
            rng.next_f64() * 3.0
        } else {
            0.0
        }; // Sparse
        let f4 = if r % 6 == 0 {
            rng.next_f64() * 2.0
        } else {
            0.0
        }; // Sparse EFB candidate
        let f5 = (r % 300) as f64; // DenseU16
        let f6 = rng.next_f64() - 0.5;
        let f7 = if r % 7 == 0 { 1.0 } else { 0.0 };
        x[base..base + n_cols].copy_from_slice(&[f0, f1, c2, f3, f4, f5, f6, f7]);
        let sig = 0.2 * f0 + if f1.is_nan() { 0.5 } else { f1 } + if c2 < 6.0 { 0.8 } else { -0.8 };
        y_reg[r] = sig;
        y_pos[r] = (sig.abs() + 0.1).min(10.0);
        y_bin[r] = if sig > 1.5 { 1.0 } else { 0.0 };
        y_mc[r] = (r % 4) as f64;
        y_rank[r] = (r % 4) as f64;
    }
    let groups = vec![16_u32; n_rows / 16];
    let view = RowMajorView::try_new(&x, n_rows, n_cols)?;
    let pool1 = ThreadPool::new(1)?;
    let pool4 = ThreadPool::new(4)?;

    let binning = BinningConfig::new()
        .with_max_bin(512)
        .with_min_data_in_bin(1)
        .with_efb(true);
    let det = DeterminismConfig::new()
        .with_seed(9001)
        .with_deterministic(true)
        .with_row_block_size(64);
    let (ds, mappers) = QuantizedDataset::from_block(view.into(), &kinds, &binning, &det, &pool4)?;

    type ObjectiveCase<'a> = (ObjectiveSpec, &'a [f64], Option<&'a [u32]>);
    let all_12: [ObjectiveCase<'_>; 12] = [
        (ObjectiveSpec::L2, &y_reg, None),
        (ObjectiveSpec::L1, &y_reg, None),
        (ObjectiveSpec::Mape, &y_reg, None),
        (ObjectiveSpec::Huber { delta: 1.0 }, &y_reg, None),
        (ObjectiveSpec::Quantile { alpha: 0.4 }, &y_reg, None),
        (
            ObjectiveSpec::Poisson {
                max_delta_step: 0.7,
            },
            &y_pos,
            None,
        ),
        (
            ObjectiveSpec::Tweedie {
                variance_power: 1.5,
            },
            &y_pos,
            None,
        ),
        (ObjectiveSpec::BinaryLogLoss, &y_bin, None),
        (
            ObjectiveSpec::MulticlassSoftmax { num_classes: 4 },
            &y_mc,
            None,
        ),
        (ObjectiveSpec::MulticlassOva { num_classes: 4 }, &y_mc, None),
        (
            ObjectiveSpec::LambdaRank { ndcg_truncation: 5 },
            &y_rank,
            Some(&groups),
        ),
        (
            ObjectiveSpec::XeNdcg {
                ndcg_truncation: Some(5),
            },
            &y_rank,
            Some(&groups),
        ),
    ];

    for (obj, y, grps) in all_12 {
        let make_cfg = |threads: usize, mode: ParallelMode| {
            let mut c = BoostingConfig::default()
                .with_objective(obj.clone())
                .with_n_estimators(3)
                .with_learning_rate(0.15)
                .with_leaf_wise(8, Some(4))
                .with_min_child_samples(4)
                .with_reg_lambda(1.0)
                .with_threads(threads)
                .with_parallel_mode(mode)
                .with_seed(9001)
                .with_deterministic(true)
                .with_grad_hess_precision(GradHessPrecision::F64);
            c.determinism.deterministic_row_block_size = 64;
            c
        };
        let mut opts = FitOptions::new().with_eval_set(match grps {
            Some(g) => EvalSet::from_quantized_f64(&ds, y).with_groups(g),
            None => EvalSet::from_quantized_f64(&ds, y),
        });
        if let Some(g) = grps {
            opts = opts.with_groups(g);
        }

        let mut mode_preds: Vec<(ParallelMode, Vec<f64>)> = Vec::new();
        for mode in [
            ParallelMode::ForceColWise,
            ParallelMode::ForceRowWise,
            ParallelMode::Auto,
        ] {
            let m_1t = GbdtBooster::new(make_cfg(1, mode))?
                .fit_quantized_f64_with_pool(&ds, &mappers, y, opts, &pool1)?;
            let m_4t = GbdtBooster::new(make_cfg(4, mode))?
                .fit_quantized_f64_with_pool(&ds, &mappers, y, opts, &pool4)?;
            let p_1t = m_1t.predict_row_major_f64(view)?;
            let p_4t = m_4t.predict_row_major_f64(view)?;
            assert_eq!(
                m_1t.ensemble(),
                m_4t.ensemble(),
                "{obj:?} {mode:?} 1T vs 4T: ensemble mismatch"
            );
            assert_eq!(
                m_1t.training_metrics(),
                m_4t.training_metrics(),
                "{obj:?} {mode:?} 1T vs 4T: training_metrics mismatch"
            );
            assert_eq!(
                m_1t.eval_metrics(),
                m_4t.eval_metrics(),
                "{obj:?} {mode:?} 1T vs 4T: eval_metrics mismatch"
            );
            assert_bits_eq(&p_1t, &p_4t, &format!("{obj:?} {mode:?} 1T vs 4T"));
            mode_preds.push((mode, p_1t));
        }

        // Cross-mode numerical parity: Auto == ForceColWise at 0 ULP (`n_rows < 4096`) and
        // ForceColWise vs ForceRowWise within tight numerical tolerance (`<= 1e-12`).
        let (_, ref p_col) = mode_preds[0];
        let (_, ref p_row) = mode_preds[1];
        let (_, ref p_auto) = mode_preds[2];
        assert_bits_eq(p_col, p_auto, &format!("{obj:?} ColWise vs Auto"));
        let max_cross_diff = p_col
            .iter()
            .zip(p_row)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_cross_diff <= 1e-12,
            "{obj:?} ColWise vs RowWise max_abs_diff={max_cross_diff:.3e}"
        );
    }
    Ok(())
}

// ============================================================================
// Issue #8.1: MAPE Objective & Metric Adversarial Suite
// ============================================================================

#[test]
fn issue8_mape_near_zero_extreme_convergence_and_renewal() -> Result<()> {
    let pool = ThreadPool::new(2)?;
    let det = DeterminismConfig::new().with_deterministic(true);

    // Near-zero, negative, and macro targets verify `max(1.0, |y|)` denominator guard.
    let y_edge = [0.0_f64, -0.0, 1e-300, 0.5, -0.99, -50.0, 1e12];
    let t_edge = TrainingTargets::new_f64(&y_edge);
    let obj = MapeObjective;
    let init = obj.init_scores(&t_edge, &det, &pool)?;
    assert_eq!(init.len(), 1);
    assert!(init[0].is_finite());

    let scores = vec![init[0]; y_edge.len()];
    let mut gh64 = vec![GradHessF64::default(); y_edge.len()];
    obj.compute_gradients_f64(&scores, &t_edge, 0, &mut gh64, &pool)?;
    assert!(gh64.iter().all(|g| g.is_finite() && g.hess == 1.0));
    // For y = 1e12 > init[0], grad == -1 / 1e12 = -1e-12.
    assert!((gh64[6].grad + 1e-12).abs() < 1e-24);

    // Extreme ±1e307 overflow-safe loss evaluation.
    let y_ext = [-1e307_f64, 1e307];
    let f_ext = [1e307_f64, -1e307];
    let loss_ext = Mape.evaluate(&f_ext, &EvalTargets::new_f64(&y_ext), &pool)?;
    assert!(loss_ext.is_finite() && (loss_ext - 2.0).abs() < 1e-12);
    let free_mape = metrics::mape_f64(&f_ext, &y_ext, None)?;
    assert_eq!(free_mape.to_bits(), loss_ext.to_bits());

    // Monotone training loss convergence on a piecewise regression dataset.
    let n = 128usize;
    let x: Vec<f64> = (0..n).map(|i| (i as f64) / (n as f64)).collect();
    let y: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, &v)| if i % 16 == 0 { 0.0 } else { 10.0 * v - 3.0 })
        .collect();
    let view = RowMajorView::try_new(&x, n, 1)?;
    let cfg = BoostingConfig::mape()
        .with_n_estimators(15)
        .with_learning_rate(0.2)
        .with_leaf_wise(8, Some(4))
        .with_min_child_samples(4)
        .with_threads(2)
        .with_deterministic(true)
        .with_grad_hess_precision(GradHessPrecision::F64);
    let model = GbdtBooster::new(cfg)?.fit_row_major_f64(view, &y)?;
    let losses: Vec<f64> = model.training_metrics().iter().map(|m| m.loss).collect();
    assert!(losses.iter().all(|l| l.is_finite()));
    assert!(
        losses.last().unwrap() < &(losses[0] * 0.5),
        "MAPE loss failed to converge: first={}, last={}",
        losses[0],
        losses.last().unwrap()
    );
    Ok(())
}

// ============================================================================
// Issue #8.2: MulticlassOva Exact 0-ULP K-Binary Parity, Empty/Single Class,
// MulticlassOvaLogLoss & MulticlassError, and LightGBM .txt Round-Trip
// ============================================================================

#[test]
fn issue8_multiclass_ova_exact_k_binary_zero_ulp_parity_and_interop() -> Result<()> {
    let n_rows = 160usize;
    let n_cols = 4usize;
    let k = 4usize;
    let mut rng = Xoshiro256PlusPlus::from_seed(802);
    let mut x = vec![0.0_f64; n_rows * n_cols];
    let mut y = vec![0.0_f64; n_rows];
    let mut w = vec![0.0_f64; n_rows];
    for r in 0..n_rows {
        let f0 = rng.next_f64() * 4.0 - 2.0;
        let f1 = rng.next_f64() * 4.0 - 2.0;
        let f2 = rng.next_f64() * 2.0 - 1.0;
        let f3 = (r % 8) as f64;
        x[r * n_cols..r * n_cols + n_cols].copy_from_slice(&[f0, f1, f2, f3]);
        y[r] = if f0 < -0.5 {
            0.0
        } else if f1 < 0.0 {
            1.0
        } else if f2 < 0.2 {
            2.0
        } else {
            3.0
        };
        w[r] = 0.5 + (r % 5) as f64;
    }
    let view = RowMajorView::try_new(&x, n_rows, n_cols)?;
    let pool = ThreadPool::new(2)?;

    let cfg_ova = BoostingConfig::multiclass_ova(k as u32)
        .with_n_estimators(6)
        .with_learning_rate(0.15)
        .with_leaf_wise(8, Some(4))
        .with_min_child_samples(4)
        .with_reg_lambda(1.0)
        .with_threads(2)
        .with_deterministic(true)
        .with_grad_hess_precision(GradHessPrecision::F64);
    let ova_model = GbdtBooster::new(cfg_ova.clone())?.fit_block_f64_with_pool(
        view.into(),
        &y,
        FitOptions::new().with_sample_weight_f64(&w),
        &pool,
    )?;
    let ova_raw = ova_model.predict_raw_row_major_f64(view)?;
    let ova_prob = ova_model.predict_row_major_f64(view)?;

    // Fit K=4 independent BinaryLogLoss boosters on z_{i,c} = I(y_i == c) and assert 0-ULP parity!
    for c in 0..k {
        let z_c: Vec<f64> = y
            .iter()
            .map(|&cls| if cls as usize == c { 1.0 } else { 0.0 })
            .collect();
        let cfg_bin = cfg_ova.clone().with_objective(ObjectiveSpec::BinaryLogLoss);
        let bin_model = GbdtBooster::new(cfg_bin)?.fit_block_f64_with_pool(
            view.into(),
            &z_c,
            FitOptions::new().with_sample_weight_f64(&w),
            &pool,
        )?;
        assert_eq!(
            ova_model.ensemble().base_scores()[c].to_bits(),
            bin_model.ensemble().base_scores()[0].to_bits(),
            "class {c} base_score mismatch"
        );
        for t in 0..6 {
            assert_eq!(
                &ova_model.ensemble().flat_trees().unwrap()[t * k + c],
                &bin_model.ensemble().flat_trees().unwrap()[t],
                "class {c} tree {t} mismatch against independent BinaryLogLoss"
            );
        }
        let bin_raw = bin_model.predict_raw_row_major_f64(view)?;
        let bin_prob = bin_model.predict_row_major_f64(view)?;
        for r in 0..n_rows {
            assert_eq!(
                ova_raw[r * k + c].to_bits(),
                bin_raw[r].to_bits(),
                "raw mismatch row={r} class={c}"
            );
            assert_eq!(
                ova_prob[r * k + c].to_bits(),
                bin_prob[r].to_bits(),
                "prob mismatch row={r} class={c}"
            );
        }
    }

    // Empty class ({0, 2} for K=4) & single-class (all 1) folds produce finite ±34.538776394910684.
    let y_empty_cls: Vec<f64> = (0..n_rows)
        .map(|r| if r % 2 == 0 { 0.0 } else { 2.0 })
        .collect();
    let m_empty = GbdtBooster::new(cfg_ova.clone())?.fit_row_major_f64(view, &y_empty_cls)?;
    assert!(
        m_empty
            .ensemble()
            .base_scores()
            .iter()
            .all(|s| s.is_finite())
    );
    assert!((m_empty.ensemble().base_scores()[1] + 34.538776394910684).abs() < 1e-12);
    assert!((m_empty.ensemble().base_scores()[3] + 34.538776394910684).abs() < 1e-12);

    let y_single = vec![1.0_f64; n_rows];
    let m_single = GbdtBooster::new(cfg_ova)?.fit_row_major_f64(view, &y_single)?;
    assert!((m_single.ensemble().base_scores()[1] - 34.538776394910684).abs() < 1e-12);
    assert!((m_single.ensemble().base_scores()[0] + 34.538776394910684).abs() < 1e-12);

    // LightGBM v4 `.txt` export -> import round-trip (`multiclassova num_class:4 sigmoid:1`).
    let lgb_txt = ova_model.to_lightgbm_text()?;
    assert!(lgb_txt.contains("multiclassova num_class:4 sigmoid:1"));
    let restored_lgb = TreeEnsemble::from_lightgbm_text(&lgb_txt)?;
    let mut out_lgb = vec![0.0_f64; n_rows * k];
    restored_lgb.predict_row_major_f64_seq_into(view, false, &mut out_lgb)?;
    assert_bits_eq(&ova_prob, &out_lgb, "MulticlassOva LightGBM round-trip");

    // MulticlassOvaLogLoss & MulticlassError (including lowest-index tie-break & 1T == 4T 0-ULP).
    let pool1 = ThreadPool::new(1)?;
    let pool4 = ThreadPool::new(4)?;
    let ova_loss_m = MulticlassOvaLogLoss::new(k)?;
    let err_m = MulticlassError::new(k)?;
    let eval = EvalTargets::new_f64(&y).with_weights_f64(&w);
    assert_eq!(
        ova_loss_m.evaluate(&ova_raw, &eval, &pool1)?.to_bits(),
        ova_loss_m.evaluate(&ova_raw, &eval, &pool4)?.to_bits()
    );
    assert_eq!(
        err_m.evaluate(&ova_raw, &eval, &pool1)?.to_bits(),
        err_m.evaluate(&ova_raw, &eval, &pool4)?.to_bits()
    );
    // Strict `>` lowest-index argmax tie-break: scores `[1.0, 1.0, 1.0]` predicts class `0`.
    let err3 = MulticlassError::new(3)?;
    let tie_scores = [1.0, 1.0, 1.0, 0.0, 2.0, 2.0];
    let tie_y = [0.0_f64, 1.0];
    assert_eq!(
        err3.evaluate(&tie_scores, &EvalTargets::new_f64(&tie_y), &pool1)?,
        0.0
    );
    let tie_y_wrong = [1.0_f64, 2.0];
    assert_eq!(
        err3.evaluate(&tie_scores, &EvalTargets::new_f64(&tie_y_wrong), &pool1)?,
        1.0
    );
    Ok(())
}

// ============================================================================
// Issue #8.3: XeNdcg Degenerate Queries, Extreme Saturation, Convergence, 1T==4T
// ============================================================================

#[test]
fn issue8_xendcg_degenerate_saturation_convergence_and_determinism() -> Result<()> {
    let pool1 = ThreadPool::new(1)?;
    let pool4 = ThreadPool::new(4)?;
    let obj = XeNdcgObjective::try_new(Some(5))?;

    // Degenerate query suite: 1-item [3], all-zero [0,0,0,0], all-equal [2,2,2], 0-weight [3,1,0].
    let y_deg = [3.0_f64, 0.0, 0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 3.0, 1.0, 0.0];
    let w_deg = [1.0_f64, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0];
    let g_deg = [1_u32, 4, 3, 3];
    let s_deg = [0.5_f64; 11];
    let mut gh_deg = vec![GradHessF64::new(99.0, 99.0); 11];
    obj.compute_gradients_f64(
        &s_deg,
        &TrainingTargets::new_f64(&y_deg)
            .with_weights_f64(&w_deg)
            .with_groups(&g_deg),
        0,
        &mut gh_deg,
        &pool1,
    )?;
    for (i, g) in gh_deg.iter().enumerate() {
        assert_eq!(
            *g,
            GradHessF64::new(0.0, 0.0),
            "degenerate query row {i} must emit exact (0, 0)"
        );
    }

    // Extreme margin saturation ([100, 0, -100] and [800, 0, -800]): strictly finite, zero NaNs.
    for ext_scores in [[100.0_f64, 0.0, -100.0], [800.0_f64, 0.0, -800.0]] {
        let y_sat = [3.0_f64, 1.0, 0.0];
        let mut gh = [GradHessF64::default(); 3];
        obj.compute_gradients_f64(
            &ext_scores,
            &TrainingTargets::new_f64(&y_sat).with_groups(&[3]),
            0,
            &mut gh,
            &pool1,
        )?;
        assert!(gh.iter().all(|g| g.is_finite() && g.hess > 0.0));
    }

    // Multi-query convergence + 0-ULP 1T == 4T across 64 queries (640 rows).
    let n_queries = 64usize;
    let q_len = 10usize;
    let n_rows = n_queries * q_len;
    let n_cols = 4usize;
    let groups = vec![q_len as u32; n_queries];
    let mut rng = Xoshiro256PlusPlus::from_seed(803);
    let mut x = vec![0.0_f64; n_rows * n_cols];
    let mut y = vec![0.0_f64; n_rows];
    for r in 0..n_rows {
        let f0 = rng.next_f64() * 2.0 - 1.0;
        let f1 = rng.next_f64() * 2.0 - 1.0;
        let f2 = rng.next_f64() * 2.0 - 1.0;
        let f3 = rng.next_f64() * 2.0 - 1.0;
        x[r * n_cols..r * n_cols + n_cols].copy_from_slice(&[f0, f1, f2, f3]);
        let score = 2.0 * f0 - 1.5 * f1 + 0.5 * f2;
        y[r] = if score < -1.0 {
            0.0
        } else if score < 0.0 {
            1.0
        } else if score < 1.0 {
            2.0
        } else {
            3.0
        };
    }
    let view = RowMajorView::try_new(&x, n_rows, n_cols)?;
    let cfg = BoostingConfig::xendcg_at(5)
        .with_n_estimators(12)
        .with_learning_rate(0.2)
        .with_leaf_wise(8, Some(4))
        .with_min_child_samples(4)
        .with_seed(803)
        .with_deterministic(true)
        .with_grad_hess_precision(GradHessPrecision::F64);
    let opts = FitOptions::new().with_groups(&groups);
    let m1 = GbdtBooster::new(cfg.clone().with_threads(1))?.fit_block_f64_with_pool(
        view.into(),
        &y,
        opts,
        &pool1,
    )?;
    let m4 = GbdtBooster::new(cfg.with_threads(4))?.fit_block_f64_with_pool(
        view.into(),
        &y,
        opts,
        &pool4,
    )?;
    assert_eq!(m1.ensemble(), m4.ensemble());
    let p1 = m1.predict_row_major_f64(view)?;
    let p4 = m4.predict_row_major_f64(view)?;
    assert_bits_eq(&p1, &p4, "XeNdcg 1T == 4T");

    let ndcg5 = NdcgAtK::new(Some(5))?;
    let eval = EvalTargets::new_f64(&y).with_groups(&groups);
    let baseline = ndcg5.evaluate(&vec![0.0; n_rows], &eval, &pool1)?;
    let trained = ndcg5.evaluate(&p1, &eval, &pool1)?;
    assert!(
        trained > baseline + 0.15,
        "XeNdcg failed to improve NDCG@5: baseline={baseline:.4}, trained={trained:.4}"
    );
    Ok(())
}

// ============================================================================
// Issue #8.4: BoostingType::Rf Config Validation, Exact Averaging, Early Stop
// ============================================================================

#[test]
fn issue8_rf_boosting_mode_validation_averaging_and_early_stopping() -> Result<()> {
    // Config rejections.
    assert!(matches!(
        GbdtBooster::new(BoostingConfig::l2().with_rf()),
        Err(ArborError::InvalidConfig {
            field: "boosting",
            ..
        })
    ));
    assert!(matches!(
        GbdtBooster::new(
            BoostingConfig::l2()
                .with_rf()
                .with_colsample_bytree(0.8)
                .with_goss(GossConfig::new(0.2, 0.1))
        ),
        Err(ArborError::InvalidConfig { field: "goss", .. })
    ));

    let n_rows = 200usize;
    let n_cols = 4usize;
    let mut rng = Xoshiro256PlusPlus::from_seed(804);
    let mut x = vec![0.0_f64; n_rows * n_cols];
    let mut y = vec![0.0_f64; n_rows];
    for r in 0..n_rows {
        let f0 = rng.next_f64() * 2.0 - 1.0;
        let f1 = rng.next_f64() * 2.0 - 1.0;
        let f2 = rng.next_f64() * 2.0 - 1.0;
        let f3 = rng.next_f64() * 2.0 - 1.0;
        x[r * n_cols..r * n_cols + n_cols].copy_from_slice(&[f0, f1, f2, f3]);
        y[r] = 3.0 * f0 - 2.0 * f1 + f2 * f3;
    }
    let view = RowMajorView::try_new(&x, n_rows, n_cols)?;
    let pool1 = ThreadPool::new(1)?;
    let pool4 = ThreadPool::new(4)?;

    // Single-round (n_estimators = 1) RF == Gbdt (learning_rate = 1.0) to 0 ULPs!
    let cfg_rf1 = BoostingConfig::l2()
        .with_rf()
        .with_n_estimators(1)
        .with_learning_rate(0.05) // ignored by RF
        .with_subsample(0.8)
        .with_colsample_bytree(0.75)
        .with_leaf_wise(8, Some(4))
        .with_min_child_samples(4)
        .with_seed(804)
        .with_deterministic(true)
        .with_threads(1);
    let cfg_gbdt1 = cfg_rf1
        .clone()
        .with_boosting(BoostingType::Gbdt)
        .with_learning_rate(1.0);
    let m_rf1 = GbdtBooster::new(cfg_rf1)?.fit_row_major_f64(view, &y)?;
    let m_gbdt1 = GbdtBooster::new(cfg_gbdt1)?.fit_row_major_f64(view, &y)?;
    assert_eq!(m_rf1.ensemble(), m_gbdt1.ensemble());
    assert_bits_eq(
        &m_rf1.predict_row_major_f64(view)?,
        &m_gbdt1.predict_row_major_f64(view)?,
        "RF(1) == Gbdt(lr=1.0)",
    );

    // Multi-round RF (n_estimators = 8): predictions == exact average of the 8 individual trees
    // built at fixed f^(0) (and 0-ULP 1T == 4T!).
    let cfg_rf8 = BoostingConfig::l2()
        .with_rf()
        .with_n_estimators(8)
        .with_subsample(0.75)
        .with_colsample_bytree(0.75)
        .with_leaf_wise(8, Some(4))
        .with_min_child_samples(4)
        .with_seed(804)
        .with_deterministic(true)
        .with_grad_hess_precision(GradHessPrecision::F64);
    let m_rf8_1t = GbdtBooster::new(cfg_rf8.clone().with_threads(1))?.fit_block_f64_with_pool(
        view.into(),
        &y,
        FitOptions::new(),
        &pool1,
    )?;
    let m_rf8_4t = GbdtBooster::new(cfg_rf8.clone().with_threads(4))?.fit_block_f64_with_pool(
        view.into(),
        &y,
        FitOptions::new(),
        &pool4,
    )?;
    assert_eq!(m_rf8_1t.ensemble(), m_rf8_4t.ensemble());
    let p_rf8 = m_rf8_1t.predict_row_major_f64(view)?;

    // Verify final training loss matches MSE of `m_rf8_1t.predict_row_major_f64(view)`!
    let mse_pred = metrics::mse_f64(&p_rf8, &y, None)?;
    assert!(
        (m_rf8_1t.training_metrics().last().unwrap().loss - mse_pred).abs() < 1e-12,
        "RF final training loss {} vs ensemble MSE {}",
        m_rf8_1t.training_metrics().last().unwrap().loss,
        mse_pred
    );

    // Running-average early stopping truncates & rescales by `1 / best_prefix` matching `best_score`.
    let y_val_bad: Vec<f64> = y.iter().map(|&v| -v).collect();
    let cfg_rf_es = cfg_rf8
        .clone()
        .with_early_stopping_rounds(2)
        .with_threads(1);
    let m_rf_es = GbdtBooster::new(cfg_rf_es)?.fit_row_major_f64_with_options(
        view,
        &y,
        FitOptions::new().with_eval_set(EvalSet::from_row_major_f64(view, &y_val_bad)),
    )?;
    assert!(m_rf_es.num_trees() < 8);
    let es_preds = m_rf_es.predict_row_major_f64(view)?;
    let es_rmse = metrics::rmse_f64(&es_preds, &y_val_bad, None)?;
    assert!(
        (es_rmse - m_rf_es.best_score().unwrap()).abs() < 1e-12,
        "RF early-stopped ensemble RMSE {es_rmse} vs best_score {:?}",
        m_rf_es.best_score()
    );

    // Positive validation set: early stopping stops/keeps prefix with >0 trees and rescales by 1/m_final.
    let y_val_good: Vec<f64> = y.iter().map(|&v| v * 0.9).collect();
    let cfg_rf_es2 = cfg_rf8.with_early_stopping_rounds(3).with_threads(1);
    let m_rf_es2 = GbdtBooster::new(cfg_rf_es2)?.fit_row_major_f64_with_options(
        view,
        &y,
        FitOptions::new().with_eval_set(EvalSet::from_row_major_f64(view, &y_val_good)),
    )?;
    assert!(m_rf_es2.num_trees() >= 1);
    let es2_rmse = metrics::rmse_f64(&m_rf_es2.predict_row_major_f64(view)?, &y_val_good, None)?;
    assert!(
        (es2_rmse - m_rf_es2.best_score().unwrap()).abs() < 1e-12,
        "RF rescaled prefix RMSE {es2_rmse} vs best_score {:?}",
        m_rf_es2.best_score()
    );
    Ok(())
}

// ============================================================================
// Issue #8.5: BoostingType::Dart Validation, 0-ULP Gbdt Boundary Parity,
// Active Dropout (LightGBM & XGBoost, uniform/weighted, drop_rate=1.0, K=3),
// and 0-ULP 1T == 4T
// ============================================================================

#[test]
fn issue8_dart_validation_boundary_parity_and_active_dropout() -> Result<()> {
    // Config rejections.
    assert!(matches!(
        GbdtBooster::new(
            BoostingConfig::l2()
                .with_dart(DartConfig::new())
                .with_early_stopping_rounds(5)
        ),
        Err(ArborError::InvalidConfig {
            field: "early_stopping_rounds",
            ..
        })
    ));
    assert!(matches!(
        GbdtBooster::new(
            BoostingConfig::l2()
                .with_dart(DartConfig::new())
                .with_goss(GossConfig::new(0.2, 0.1))
        ),
        Err(ArborError::InvalidConfig { field: "goss", .. })
    ));
    assert!(matches!(
        GbdtBooster::new(BoostingConfig::l2().with_dart(DartConfig::new().with_max_drop(Some(0)))),
        Err(ArborError::InvalidConfig {
            field: "dart.max_drop",
            ..
        })
    ));
    assert!(matches!(
        GbdtBooster::new(BoostingConfig::l2().with_dart(DartConfig::new().with_drop_rate(-0.1))),
        Err(ArborError::InvalidConfig {
            field: "dart.drop_rate",
            ..
        })
    ));
    assert!(matches!(
        GbdtBooster::new(BoostingConfig::l2().with_dart(DartConfig::new().with_skip_drop(1.5))),
        Err(ArborError::InvalidConfig {
            field: "dart.skip_drop",
            ..
        })
    ));

    let n_train = 180usize;
    let n_val = 60usize;
    let n_cols = 4usize;
    let mut rng = Xoshiro256PlusPlus::from_seed(805);
    let mut make_data = |n: usize| {
        let mut x = vec![0.0_f64; n * n_cols];
        let mut y_reg = vec![0.0_f64; n];
        let mut y_mc = vec![0.0_f64; n];
        for r in 0..n {
            let f0 = rng.next_f64() * 2.0 - 1.0;
            let f1 = rng.next_f64() * 2.0 - 1.0;
            let f2 = rng.next_f64() * 2.0 - 1.0;
            let f3 = (r % 6) as f64;
            x[r * n_cols..r * n_cols + n_cols].copy_from_slice(&[f0, f1, f2, f3]);
            let sig = 2.0 * f0 - 1.4 * f1 + 0.5 * f2;
            y_reg[r] = sig;
            y_mc[r] = if sig < -0.5 {
                0.0
            } else if sig < 0.5 {
                1.0
            } else {
                2.0
            };
        }
        (x, y_reg, y_mc)
    };
    let (x_tr, y_tr_reg, y_tr_mc) = make_data(n_train);
    let (x_va, y_va_reg, y_va_mc) = make_data(n_val);
    let tr_view = RowMajorView::try_new(&x_tr, n_train, n_cols)?;
    let va_view = RowMajorView::try_new(&x_va, n_val, n_cols)?;
    let pool1 = ThreadPool::new(1)?;
    let pool4 = ThreadPool::new(4)?;

    // 1. Boundary parity (0 ULP): `drop_rate == 0.0` AND `skip_drop == 1.0` match `Gbdt` bit-for-bit
    //    for both scalar L2 and K=3 MulticlassSoftmax!
    for (obj, y_tr, y_va) in [
        (ObjectiveSpec::L2, &y_tr_reg, &y_va_reg),
        (
            ObjectiveSpec::MulticlassSoftmax { num_classes: 3 },
            &y_tr_mc,
            &y_va_mc,
        ),
    ] {
        let base_cfg = BoostingConfig::default()
            .with_objective(obj)
            .with_n_estimators(6)
            .with_learning_rate(0.15)
            .with_leaf_wise(8, Some(4))
            .with_min_child_samples(4)
            .with_seed(805)
            .with_deterministic(true)
            .with_threads(2)
            .with_grad_hess_precision(GradHessPrecision::F64);
        let opts = FitOptions::new().with_eval_set(EvalSet::from_row_major_f64(va_view, y_va));
        let m_gbdt = GbdtBooster::new(base_cfg.clone())?
            .fit_row_major_f64_with_options(tr_view, y_tr, opts)?;
        for dart in [
            DartConfig::new().with_drop_rate(0.0).with_skip_drop(0.0),
            DartConfig::new().with_drop_rate(0.5).with_skip_drop(1.0),
        ] {
            let m_dart = GbdtBooster::new(base_cfg.clone().with_dart(dart))?
                .fit_row_major_f64_with_options(tr_view, y_tr, opts)?;
            assert_eq!(m_gbdt.ensemble(), m_dart.ensemble());
            assert_eq!(m_gbdt.training_metrics(), m_dart.training_metrics());
            assert_eq!(m_gbdt.eval_metrics(), m_dart.eval_metrics());
            assert_bits_eq(
                &m_gbdt.predict_row_major_f64(va_view)?,
                &m_dart.predict_row_major_f64(va_view)?,
                "DART boundary == Gbdt",
            );
        }
    }

    // 2. Active dropout across LightGBM/XGBoost modes, weighted/uniform, drop_rate=1.0,
    //    scalar L2 & K=3 MulticlassSoftmax: verify eval_metrics.last() and training_metrics.last()
    //    match full TreeEnsemble::predict_raw_* within < 1e-12, plus 0-ULP 1T == 4T and LightGBM .txt!
    let dart_configs = [
        DartConfig::new()
            .with_drop_rate(0.3)
            .with_skip_drop(0.0)
            .with_uniform_drop(false)
            .with_xgboost_dart_mode(false),
        DartConfig::new()
            .with_drop_rate(0.3)
            .with_skip_drop(0.0)
            .with_uniform_drop(true)
            .with_xgboost_dart_mode(true),
        DartConfig::new()
            .with_drop_rate(1.0)
            .with_skip_drop(0.0)
            .with_max_drop(None),
    ];

    for dart in dart_configs {
        // Scalar L2 with non-stopping eval_set
        let cfg_s = BoostingConfig::l2()
            .with_dart(dart)
            .with_n_estimators(8)
            .with_learning_rate(0.2)
            .with_leaf_wise(8, Some(4))
            .with_min_child_samples(4)
            .with_seed(805)
            .with_deterministic(true)
            .with_grad_hess_precision(GradHessPrecision::F64);
        let opts_s =
            FitOptions::new().with_eval_set(EvalSet::from_row_major_f64(va_view, &y_va_reg));
        let m1 = GbdtBooster::new(cfg_s.clone().with_threads(1))?.fit_block_f64_with_pool(
            tr_view.into(),
            &y_tr_reg,
            opts_s,
            &pool1,
        )?;
        let m4 = GbdtBooster::new(cfg_s.with_threads(4))?.fit_block_f64_with_pool(
            tr_view.into(),
            &y_tr_reg,
            opts_s,
            &pool4,
        )?;
        assert_eq!(m1.ensemble(), m4.ensemble(), "DART scalar 1T == 4T");
        assert_eq!(m1.eval_metrics(), m4.eval_metrics());

        let tr_preds = m1.predict_raw_row_major_f64(tr_view)?;
        let va_preds = m1.predict_raw_row_major_f64(va_view)?;
        let expected_tr_mse = metrics::mse_f64(&tr_preds, &y_tr_reg, None)?;
        let expected_va_rmse = metrics::rmse_f64(&va_preds, &y_va_reg, None)?;
        assert!(
            (m1.training_metrics().last().unwrap().loss - expected_tr_mse).abs() < 1e-12,
            "DART scalar train MSE mismatch: {} vs {expected_tr_mse}",
            m1.training_metrics().last().unwrap().loss
        );
        assert!(
            (m1.eval_metrics().last().unwrap().loss - expected_va_rmse).abs() < 1e-12,
            "DART scalar val RMSE mismatch: {} vs {expected_va_rmse}",
            m1.eval_metrics().last().unwrap().loss
        );

        // LightGBM .txt round-trip
        let lgb_ens = TreeEnsemble::from_lightgbm_text(&m1.to_lightgbm_text()?)?;
        let mut lgb_out = vec![0.0_f64; n_val];
        lgb_ens.predict_row_major_f64_seq_into(va_view, true, &mut lgb_out)?;
        assert_bits_eq(&va_preds, &lgb_out, "DART LightGBM .txt round-trip");

        // Multiclass K=3 with active dropout
        let cfg_mc = BoostingConfig::multiclass(3)
            .with_dart(dart)
            .with_n_estimators(6)
            .with_learning_rate(0.2)
            .with_leaf_wise(8, Some(4))
            .with_min_child_samples(4)
            .with_seed(805)
            .with_deterministic(true)
            .with_grad_hess_precision(GradHessPrecision::F64);
        let opts_mc =
            FitOptions::new().with_eval_set(EvalSet::from_row_major_f64(va_view, &y_va_mc));
        let mc1 = GbdtBooster::new(cfg_mc.clone().with_threads(1))?.fit_block_f64_with_pool(
            tr_view.into(),
            &y_tr_mc,
            opts_mc,
            &pool1,
        )?;
        let mc4 = GbdtBooster::new(cfg_mc.with_threads(4))?.fit_block_f64_with_pool(
            tr_view.into(),
            &y_tr_mc,
            opts_mc,
            &pool4,
        )?;
        assert_eq!(mc1.ensemble(), mc4.ensemble(), "DART multiclass 1T == 4T");

        let va_raw_mc = mc1.predict_raw_row_major_f64(va_view)?;
        let expected_va_mc = arborsum_gbdt::MulticlassLogLoss::new(3)?.evaluate(
            &va_raw_mc,
            &EvalTargets::new_f64(&y_va_mc),
            &pool1,
        )?;
        assert!(
            (mc1.eval_metrics().last().unwrap().loss - expected_va_mc).abs() < 1e-12,
            "DART multiclass val logloss mismatch: {} vs {expected_va_mc}",
            mc1.eval_metrics().last().unwrap().loss
        );
    }
    Ok(())
}

// ============================================================================
// Issue #13: EarlyStoppingTracker & FitOptions Relative Tolerance `rtol`
// ============================================================================

#[test]
fn issue13_early_stopping_rtol_tracker_and_fit_options() -> Result<()> {
    // Reject negative and non-finite tolerances.
    for bad in [-1e-15_f64, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            EarlyStoppingTracker::with_rtol(2, false, bad),
            Err(ArborError::InvalidConfig { field: "rtol", .. })
        ));
    }

    // Exact acceptance scenario from Issue #13:
    // minimize [1.0, 1.0 - f64::EPSILON, 0.5] starting at iteration 0 with rtol = 64 * EPS.
    let rtol = 64.0 * f64::EPSILON;

    // Patience 1: stop after near-tie, keep iteration 0 baseline!
    let mut t1 = EarlyStoppingTracker::with_rtol(1, false, rtol)?;
    assert_eq!(t1.rtol(), rtol);
    assert_eq!(t1.record(0, 1.0)?, EarlyStopAction::Improved);
    assert_eq!(
        t1.record(1, 1.0 - f64::EPSILON)?,
        EarlyStopAction::Stop {
            best_iteration: 0,
            best_score: 1.0
        }
    );
    assert_eq!(t1.best_iteration(), Some(0));

    // Patience 2: survive near-tie, retain iteration 2!
    let mut t2 = EarlyStoppingTracker::with_rtol(2, false, rtol)?;
    assert_eq!(t2.record(0, 1.0)?, EarlyStopAction::Improved);
    assert_eq!(t2.record(1, 1.0 - f64::EPSILON)?, EarlyStopAction::Continue);
    assert_eq!(t2.record(2, 0.5)?, EarlyStopAction::Improved);
    assert_eq!(t2.best_iteration(), Some(2));
    assert_eq!(t2.best_score(), Some(0.5));

    // rtol = 0.0: iteration 1 is a strict improvement!
    let mut t0 = EarlyStoppingTracker::with_rtol(1, false, 0.0)?;
    assert_eq!(t0.record(0, 1.0)?, EarlyStopAction::Improved);
    assert_eq!(t0.record(1, 1.0 - f64::EPSILON)?, EarlyStopAction::Improved);
    assert_eq!(t0.best_iteration(), Some(1));

    // Maximization with negative scores: best = -10.0, rtol = 0.05 -> need > -9.5.
    let mut tmax_neg = EarlyStoppingTracker::with_rtol(2, true, 0.05)?;
    assert_eq!(tmax_neg.record(0, -10.0)?, EarlyStopAction::Improved);
    assert_eq!(tmax_neg.record(1, -9.8)?, EarlyStopAction::Continue);
    assert_eq!(
        tmax_neg.record(2, -9.5)?,
        EarlyStopAction::Stop {
            best_iteration: 0,
            best_score: -10.0
        }
    );
    let mut tmax_neg2 = EarlyStoppingTracker::with_rtol(2, true, 0.05)?;
    assert_eq!(tmax_neg2.record(0, -10.0)?, EarlyStopAction::Improved);
    assert_eq!(tmax_neg2.record(1, -9.4)?, EarlyStopAction::Improved);

    // Best score == 0.0 (both minimize and maximize): rtol * 0 == 0, strict sign comparison works!
    let mut t_zero_min = EarlyStoppingTracker::with_rtol(1, false, 0.1)?;
    assert_eq!(t_zero_min.record(0, 0.0)?, EarlyStopAction::Improved);
    assert_eq!(t_zero_min.record(1, -1e-300)?, EarlyStopAction::Improved);
    let mut t_zero_max = EarlyStoppingTracker::with_rtol(1, true, 0.1)?;
    assert_eq!(t_zero_max.record(0, 0.0)?, EarlyStopAction::Improved);
    assert_eq!(t_zero_max.record(1, 1e-300)?, EarlyStopAction::Improved);

    // Overflow guard: best = -1e308, rtol = 2.0 (maximize -> threshold is +1e308, finite!).
    let mut t_ovf_max = EarlyStoppingTracker::with_rtol(1, true, 2.0)?;
    assert_eq!(t_ovf_max.record(0, -1e308)?, EarlyStopAction::Improved);
    assert_eq!(t_ovf_max.record(1, 1.5e308)?, EarlyStopAction::Improved);
    let mut t_ovf_min = EarlyStoppingTracker::with_rtol(1, false, 2.0)?;
    assert_eq!(t_ovf_min.record(0, 1e308)?, EarlyStopAction::Improved);
    assert_eq!(t_ovf_min.record(1, -1.5e308)?, EarlyStopAction::Improved);

    // End-to-end GbdtBooster with FitOptions::with_early_stopping_rtol preserves raw eval_metrics
    // while rolling back early when relative improvement is below `rtol`.
    let n = 64usize;
    let x: Vec<f64> = (0..n).map(|i| (i as f64) / (n as f64)).collect();
    let y: Vec<f64> = x
        .iter()
        .map(|&v| if v > 0.5 { 1.0 } else { -1.0 })
        .collect();
    let view = RowMajorView::try_new(&x, n, 1)?;
    let cfg = BoostingConfig::l2()
        .with_n_estimators(10)
        .with_learning_rate(0.01) // tiny per-step improvement (~1% RMSE drop per iter)
        .with_min_child_samples(4)
        .with_early_stopping_rounds(1)
        .with_threads(1);
    let booster = GbdtBooster::new(cfg)?;
    let m_strict = booster.fit_row_major_f64_with_options(
        view,
        &y,
        FitOptions::new()
            .with_eval_set(EvalSet::from_row_major_f64(view, &y))
            .with_early_stopping_rtol(0.0),
    )?;
    let m_rtol = booster.fit_row_major_f64_with_options(
        view,
        &y,
        FitOptions::new()
            .with_eval_set(EvalSet::from_row_major_f64(view, &y))
            .with_early_stopping_rtol(0.05),
    )?;
    assert_eq!(m_strict.num_trees(), 10);
    assert_eq!(m_rtol.num_trees(), 0);
    assert_eq!(m_rtol.best_iteration(), None);
    // Raw eval_metrics[0].loss is identical to m_strict's raw metric (never mutated/clamped!).
    assert_eq!(
        m_rtol.eval_metrics()[0].loss.to_bits(),
        m_strict.eval_metrics()[0].loss.to_bits()
    );

    // FitOptions rejects negative/NaN early_stopping_rtol.
    assert!(matches!(
        booster.fit_row_major_f64_with_options(
            view,
            &y,
            FitOptions::new()
                .with_eval_set(EvalSet::from_row_major_f64(view, &y))
                .with_early_stopping_rtol(-0.01),
        ),
        Err(ArborError::InvalidConfig {
            field: "early_stopping_rtol",
            ..
        })
    ));
    Ok(())
}

// ============================================================================
// Issue #14: GbdtModel::into_ensemble Zero-Clone Ownership Transfer
// ============================================================================

#[test]
fn issue14_into_ensemble_moves_without_cloning_and_handles_zero_tree_baseline() -> Result<()> {
    let x: Vec<f64> = (0..40).map(|i| (i / 20) as f64).collect();
    let y: Vec<f64> = x.iter().map(|&v| 2.0 * v - 1.0).collect();
    let view = RowMajorView::try_new(&x, 40, 1)?;

    // Non-empty ensemble: same backing trees().as_ptr() and identical .arbor bytes!
    let model = GbdtBooster::new(
        BoostingConfig::l2()
            .with_n_estimators(5)
            .with_min_child_samples(2)
            .with_threads(1),
    )?
    .fit_row_major_f64(view, &y)?;
    let expected_bytes = model.ensemble().to_arbor_bytes();
    let expected_ptr = model.ensemble().flat_trees().unwrap().as_ptr();
    assert!(!model.ensemble().flat_trees().unwrap().is_empty());

    let moved = model.into_ensemble();
    assert_eq!(moved.flat_trees().unwrap().as_ptr(), expected_ptr);
    assert_eq!(moved.to_arbor_bytes(), expected_bytes);

    // Zero-tree baseline after early stopping.
    let zero_model = GbdtBooster::new(
        BoostingConfig::l2()
            .with_n_estimators(4)
            .with_min_child_samples(2)
            .with_early_stopping_rounds(1)
            .with_threads(1),
    )?
    .fit_row_major_f64_with_options(
        view,
        &y,
        FitOptions::new().with_eval_set(EvalSet::from_row_major_f64(view, &[0.0; 40])),
    )?;
    assert_eq!(zero_model.num_trees(), 0);
    let zero_bytes = zero_model.ensemble().to_arbor_bytes();
    let moved_zero = zero_model.into_ensemble();
    assert_eq!(moved_zero.num_trees(), 0);
    assert_eq!(moved_zero.to_arbor_bytes(), zero_bytes);
    Ok(())
}

// ============================================================================
// Issue #15a: Pre-Flight Training Memory Estimator
// ============================================================================

#[test]
fn issue15a_training_memory_estimator_exact_deltas_monotonicity_and_validation() -> Result<()> {
    let n = 10_000usize;
    let f = 16usize;

    // Invalid inputs rejected cleanly.
    let cfg_base = BoostingConfig::l2().with_threads(4).with_n_estimators(50);
    assert!(matches!(
        estimate_training_memory(0, f, &cfg_base),
        Err(ArborError::InvalidData { .. })
    ));
    assert!(matches!(
        estimate_training_memory(n, 0, &cfg_base),
        Err(ArborError::InvalidData { .. })
    ));
    assert!(matches!(
        estimate_training_bytes(n, f, &BoostingConfig::l2().with_learning_rate(0.0)),
        Err(ArborError::InvalidConfig { .. })
    ));
    assert!(matches!(
        estimate_training_memory(
            n,
            f,
            &cfg_base.clone().with_monotone_constraints(vec![1, -1])
        ),
        Err(ArborError::ShapeMismatch { .. })
    ));

    // Monotonicity wrt n_rows and n_features.
    let e_small = estimate_training_memory(1_000, 8, &cfg_base)?;
    let e_more_rows = estimate_training_memory(10_000, 8, &cfg_base)?;
    let e_more_feats = estimate_training_memory(10_000, 32, &cfg_base)?;
    assert!(e_small.peak_quantize_and_fit_bytes < e_more_rows.peak_quantize_and_fit_bytes);
    assert!(e_more_rows.peak_quantize_and_fit_bytes < e_more_feats.peak_quantize_and_fit_bytes);
    assert_eq!(
        estimate_training_bytes(n, f, &cfg_base)?,
        GbdtBooster::new(cfg_base.clone())?.estimate_training_bytes(n, f)?
    );

    // Exact `+8 * N * (1 + K)` delta between GradHessPrecision::F32 and F64!
    for (k, obj) in [
        (1usize, ObjectiveSpec::L2),
        (4usize, ObjectiveSpec::MulticlassSoftmax { num_classes: 4 }),
        (5usize, ObjectiveSpec::MulticlassOva { num_classes: 5 }),
    ] {
        let c32 = cfg_base
            .clone()
            .with_objective(obj.clone())
            .with_grad_hess_precision(GradHessPrecision::F32);
        let c64 = c32.clone().with_grad_hess_precision(GradHessPrecision::F64);
        let e32 = estimate_training_memory(n, f, &c32)?;
        let e64 = estimate_training_memory(n, f, &c64)?;
        assert_eq!(
            e64.workspace_state_bytes - e32.workspace_state_bytes,
            8 * n * (1 + k),
            "expected exact +8*N*(1+K) delta for {obj:?}"
        );
    }

    // GOSS, Mape leaf renewal, Rf, and Dart increase workspace_state_bytes strictly.
    let e_l2 = estimate_training_memory(n, f, &cfg_base)?;
    let e_goss =
        estimate_training_memory(n, f, &cfg_base.clone().with_goss(GossConfig::new(0.2, 0.1)))?;
    assert_eq!(
        e_goss.workspace_state_bytes - e_l2.workspace_state_bytes,
        25 * n
    );

    let e_mape =
        estimate_training_memory(n, f, &cfg_base.clone().with_objective(ObjectiveSpec::Mape))?;
    assert_eq!(
        e_mape.workspace_state_bytes - e_l2.workspace_state_bytes,
        16 * n
    );

    let e_rf = estimate_training_memory(n, f, &cfg_base.clone().with_rf().with_subsample(0.8))?;
    assert_eq!(
        e_rf.workspace_state_bytes - e_l2.workspace_state_bytes,
        16 * n
    );

    let e_dart = estimate_training_memory(n, f, &cfg_base.clone().with_dart(DartConfig::new()))?;
    assert!(e_dart.workspace_state_bytes > e_rf.workspace_state_bytes);

    // Pre-quantized estimator matches `dataset.memory_bytes()` exactly and has `reservoir_pass1_bytes == 0`.
    let pool = ThreadPool::new(1)?;
    let x = vec![0.25_f32; 512 * 4];
    let view = RowMajorView::try_new(&x, 512, 4)?;
    let (ds, _) = QuantizedDataset::from_row_major_f32(
        view,
        &[FeatureKind::Numerical; 4],
        &cfg_base.binning,
        &cfg_base.determinism,
        &pool,
    )?;
    let e_q = estimate_quantized_training_memory(&ds, &cfg_base)?;
    assert_eq!(e_q.reservoir_pass1_bytes, 0);
    assert_eq!(e_q.quantized_dataset_bytes, ds.memory_bytes());
    assert!(e_q.peak_fit_quantized_bytes > 0);
    Ok(())
}

// ============================================================================
// Issue #17: Pool-Free Sequential Prediction (`ColMajor`, Strided, `Csr`, `Block`)
// ============================================================================

#[test]
fn issue17_pool_free_sequential_prediction_zero_ulp_parity_all_views() -> Result<()> {
    let n_rows = 129usize;
    let n_cols = 4usize;
    let stride = n_rows + 9;
    let mut rm32 = vec![0.0_f32; n_rows * n_cols];
    let mut rm64 = vec![0.0_f64; n_rows * n_cols];
    let mut cm32 = vec![f32::INFINITY; n_cols * stride];
    let mut cm64 = vec![f64::NEG_INFINITY; n_cols * stride];
    let mut indptr = Vec::with_capacity(n_rows + 1);
    let mut indices = Vec::new();
    let mut csr32_vals = Vec::new();
    let mut csr64_vals = Vec::new();
    let mut y_mc = vec![0.0_f64; n_rows];

    indptr.push(0_usize);
    for r in 0..n_rows {
        for c in 0..n_cols {
            let v = if (r + c) % 3 == 0 {
                0.0_f32
            } else {
                (((r * (c + 3)) % 29) as f32) * 0.25 - 2.0
            };
            rm32[r * n_cols + c] = v;
            rm64[r * n_cols + c] = f64::from(v);
            cm32[c * stride + r] = v;
            cm64[c * stride + r] = f64::from(v);
            if v != 0.0 {
                indices.push(c as u32);
                csr32_vals.push(v);
                csr64_vals.push(f64::from(v));
            }
        }
        indptr.push(indices.len());
        y_mc[r] = (r % 3) as f64;
    }

    let v_rm32 = RowMajorView::try_new(&rm32, n_rows, n_cols)?;
    let v_rm64 = RowMajorView::try_new(&rm64, n_rows, n_cols)?;
    let v_cm32 = ColMajorView::try_new_strided(&cm32, n_rows, n_cols, stride)?;
    let v_cm64 = ColMajorView::try_new_strided(&cm64, n_rows, n_cols, stride)?;
    let v_csr32 = CsrView::try_new(n_rows, n_cols, &indptr, &indices, &csr32_vals)?;
    let v_csr64 = CsrView::try_new(n_rows, n_cols, &indptr, &indices, &csr64_vals)?;
    let pool1 = ThreadPool::new(1)?;

    for obj in [
        ObjectiveSpec::L2,
        ObjectiveSpec::MulticlassSoftmax { num_classes: 3 },
        ObjectiveSpec::MulticlassOva { num_classes: 3 },
    ] {
        let model = GbdtBooster::new(
            BoostingConfig::default()
                .with_objective(obj)
                .with_n_estimators(5)
                .with_min_child_samples(4)
                .with_threads(1),
        )?
        .fit_row_major_f64(v_rm64, &y_mc)?;
        let out_len = n_rows * model.num_outputs();

        for raw in [false, true] {
            let mut expected = vec![0.0_f64; out_len];
            if raw {
                model.predict_raw_block_into(v_rm64.into(), &mut expected, &pool1)?;
            } else {
                model.predict_block_into(v_rm64.into(), &mut expected, &pool1)?;
            }

            let mut out = vec![0.0_f64; out_len];
            model.predict_row_major_f32_seq_into(v_rm32, raw, &mut out)?;
            assert_bits_eq(&out, &expected, "rm32_seq");
            model.predict_row_major_f64_seq_into(v_rm64, raw, &mut out)?;
            assert_bits_eq(&out, &expected, "rm64_seq");
            model.predict_col_major_f32_seq_into(v_cm32, raw, &mut out)?;
            assert_bits_eq(&out, &expected, "cm32_seq");
            model.predict_col_major_f64_seq_into(v_cm64, raw, &mut out)?;
            assert_bits_eq(&out, &expected, "cm64_seq");
            model.predict_csr_f32_seq_into(v_csr32, raw, &mut out)?;
            assert_bits_eq(&out, &expected, "csr32_seq");
            model.predict_csr_f64_seq_into(v_csr64, raw, &mut out)?;
            assert_bits_eq(&out, &expected, "csr64_seq");
            model.predict_block_seq_into(RowBlockView::from(v_cm64), raw, &mut out)?;
            assert_bits_eq(&out, &expected, "block_cm64_seq");
            model.predict_block_seq_into(RowBlockView::from(v_csr64), raw, &mut out)?;
            assert_bits_eq(&out, &expected, "block_csr64_seq");

            if raw {
                model.predict_raw_row_major_f32_seq_into(v_rm32, &mut out)?;
                assert_bits_eq(&out, &expected, "raw_rm32_seq");
                model.predict_raw_row_major_f64_seq_into(v_rm64, &mut out)?;
                assert_bits_eq(&out, &expected, "raw_rm64_seq");
                model.predict_raw_col_major_f32_seq_into(v_cm32, &mut out)?;
                assert_bits_eq(&out, &expected, "raw_cm32_seq");
                model.predict_raw_col_major_f64_seq_into(v_cm64, &mut out)?;
                assert_bits_eq(&out, &expected, "raw_cm64_seq");
                model.predict_raw_csr_f32_seq_into(v_csr32, &mut out)?;
                assert_bits_eq(&out, &expected, "raw_csr32_seq");
                model.predict_raw_csr_f64_seq_into(v_csr64, &mut out)?;
                assert_bits_eq(&out, &expected, "raw_csr64_seq");
                model.predict_raw_block_seq_into(RowBlockView::from(v_cm32), &mut out)?;
                assert_bits_eq(&out, &expected, "raw_block_seq");
            }
        }
    }
    Ok(())
}
