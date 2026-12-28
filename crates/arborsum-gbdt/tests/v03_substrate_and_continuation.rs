//! Unified `v0.3` Wave C2b integration & independent-oracle verification suite:
//!
//! 1. `#20` `FitOptions::with_train_rows` & `EvalFeatures::QuantizedSubset`:
//!    - `0`-ULP bit-exact parity vs fitting on materialized `QuantizedDataset::slice_rows`
//!      across sorted & shuffled subsets, `LeafWise`, `DepthWise`, `Oblivious`, `VectorLeaf`,
//!      `GOSS`, `F64`, EFB, categoricals, `NaN`s, early stopping, `ForceColWise`/`ForceRowWise`,
//!      and `1T == 4T` determinism.
//!    - Fail-closed rejection on empty, out-of-bounds, and duplicate row indices.
//! 2. `#20` `GbdtBooster::fit_continue`:
//!    - Strict `50 + 50 == 100` `0`-ULP bit-for-bit parity under `deterministic = true` across
//!      `LeafWise`, `DepthWise`, `Oblivious`, `VectorLeaf` (`MulticlassSoftmax`, `MultiRMSE`,
//!      `MultiQuantile`, `NormalNLL`), `Gamma`, `GOSS`, row/col subsampling, `with_train_rows`,
//!      `init_score`, and stateful custom `Objective`/`Metric`.
//!    - Fail-closed mismatch checks (`additional_rounds == 0`, `Rf`/`Dart`, mismatched
//!      features/mappers/objective/outputs/growth/strategy/init_score).
//! 3. `#20` `GbdtModel::predict_leaf_matrix_{seq_,}into` & `predict_block_with_range_{seq_,}into`:
//!    - `0`-ULP `seq == 1T == 4T` parity, `0`-ULP `range(0..k) == truncate_trees(k)`,
//!      independent leaf-matrix value-sum oracle, zero heap allocations (`CountingAllocator == (0, 0)`),
//!      and fail-closed range/shape checks across `FlatTree`, `ObliviousTree`, and `VectorLeaf`.
//! 4. `#19` Custom `Objective` / `Metric` Fail-Closed Guard & Zero-Alloc Stateful Sorting Substrate:
//!    - Fail-closed when `custom_objective.is_some()` and `EvalSet::metric` is omitted (or
//!      mismatches `num_outputs`/`target_cols`).
//!    - Stateful sorting custom `Objective` (`ObjectiveScratch`) + custom `Metric` (`EvalScratch`)
//!      with `row_indices` auxiliary lookups passes `CountingAllocator == (0, 0)`, `0`-ULP `1T == 4T`,
//!      and `50 + 50 == 100` `fit_continue` exact parity.
//! 5. GBDT `.arbor` v3 & JSON v3 Codecs + v1/v2 Backward-Compatible Decode + Interop:
//!    - `0`-ULP round-trip encode/decode + prediction parity across every `v0.3` objective and
//!      tree storage (`Oblivious` scalar/vector, `FlatTree` scalar/vector, `Gamma`, `MultiRMSE`,
//!      `MultiQuantile`, `NormalNLL`).
//!    - Genuine v1 and v2 binary & JSON backward-compatible decode tests (`0`-ULP).
//!    - Lossless scalar `ObliviousTree` LightGBM/XGBoost export + fail-closed vector-leaf export.

use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::alloc::System;

use arborsum_core::config::{
    BoostingConfig, DartConfig, DeterminismConfig, GossConfig, GradHessPrecision,
    MultiOutputStrategy, ParallelMode, TreeGrowthPolicy,
};
use arborsum_core::dataset::{ColMajorView, CsrView, QuantizedDataset, RowBlockView, RowMajorView};
use arborsum_core::error::{ArborError, Result};
use arborsum_core::io::{
    BinaryWriter, decode_arbor_with_gbdt_section, encode_arbor_with_gbdt_section,
};
use arborsum_core::parallel::ThreadPool;
use arborsum_core::rng::SplitMix64;
use arborsum_core::tree::{EnsembleTrees, TreeEnsemble};
use arborsum_core::types::{FeatureKind, GradHess};
use arborsum_gbdt::{
    EvalScratch, EvalSet, EvalTargets, FitOptions, GBDT_MODEL_JSON_VERSION, GBDT_SECTION_VERSION,
    GbdtBooster, GbdtModel, GbdtWorkspace, Metric, MultiPinball, MulticlassLogLoss, Objective,
    ObjectiveScratch, Rmse, TrainingTargets,
};

struct CountingAllocator;

static TRACKING: AtomicBool = AtomicBool::new(false);
static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static REALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);

// SAFETY: Every method delegates directly to `std::alloc::System` with identical arguments
// after updating lock-free atomic counters.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: Caller upholds the `GlobalAlloc::alloc` contract for `layout`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Caller upholds the `GlobalAlloc::dealloc` contract for `(ptr, layout)`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: Caller upholds the `GlobalAlloc::alloc_zeroed` contract for `layout`.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            REALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: Caller upholds the `GlobalAlloc::realloc` contract for `(ptr, layout, new_size)`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

#[inline]
fn next_unit_f64(rng: &mut SplitMix64) -> f64 {
    ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

struct MixedDataset {
    n_rows: usize,
    n_cols: usize,
    x_f32: Vec<f32>,
    x_f64: Vec<f64>,
    kinds: Vec<FeatureKind>,
    y_reg: Vec<f32>,
    y_reg_f64: Vec<f64>,
    y_pos: Vec<f32>,
    y_bin: Vec<f32>,
    y_mc4: Vec<f32>,
    y_multi3: Vec<f64>,
    weights: Vec<f32>,
}

fn build_mixed_dataset(n_rows: usize, seed: u64) -> MixedDataset {
    let n_cols = 8usize;
    let kinds = vec![
        FeatureKind::Numerical,
        FeatureKind::Numerical, // sparse (~80% zeros)
        FeatureKind::Numerical, // includes NaNs
        FeatureKind::Categorical { cardinality: 6 },
        FeatureKind::Categorical { cardinality: 8 }, // includes NaNs
        FeatureKind::Numerical,                      // sparse EFB partner A
        FeatureKind::Numerical,                      // sparse EFB partner B
        FeatureKind::Numerical,
    ];
    let mut rng = SplitMix64::new(seed);
    let mut x_f32 = vec![0.0_f32; n_rows * n_cols];
    let mut y_reg = vec![0.0_f32; n_rows];
    let mut y_pos = vec![0.0_f32; n_rows];
    let mut y_bin = vec![0.0_f32; n_rows];
    let mut y_mc4 = vec![0.0_f32; n_rows];
    let mut y_multi3 = vec![0.0_f64; n_rows * 3];
    let mut weights = vec![0.0_f32; n_rows];

    for r in 0..n_rows {
        let f0 = (next_unit_f64(&mut rng) - 0.5) * 4.0;
        let f1 = if r % 5 == 0 {
            (next_unit_f64(&mut rng) - 0.5) * 3.0
        } else {
            0.0
        };
        let f2 = if r % 11 == 0 {
            f64::NAN
        } else {
            (next_unit_f64(&mut rng) - 0.5) * 3.0
        };
        let f3 = (r % 6) as f64;
        let f4 = if r % 13 == 0 {
            f64::NAN
        } else {
            ((r * 3 + 1) % 8) as f64
        };
        // Mutually exclusive sparse pair (EFB bundle candidates)
        let (f5, f6) = match r % 10 {
            0 => (next_unit_f64(&mut rng) * 2.0 + 0.5, 0.0),
            1 => (0.0, next_unit_f64(&mut rng) * 2.0 + 0.5),
            _ => (0.0, 0.0),
        };
        let f7 = (next_unit_f64(&mut rng) - 0.5) * 2.0;

        let base = r * n_cols;
        x_f32[base] = f0 as f32;
        x_f32[base + 1] = f1 as f32;
        x_f32[base + 2] = f2 as f32;
        x_f32[base + 3] = f3 as f32;
        x_f32[base + 4] = f4 as f32;
        x_f32[base + 5] = f5 as f32;
        x_f32[base + 6] = f6 as f32;
        x_f32[base + 7] = f7 as f32;

        let f2_eff = if f2.is_nan() { 0.8 } else { f2 };
        let cat_sig = if (r % 6) < 3 { 0.9 } else { -0.7 };
        let noise = (next_unit_f64(&mut rng) - 0.5) * 0.25;
        let sig =
            0.7 * f0 - 0.4 * f1 + 0.5 * f2_eff + cat_sig + 0.6 * f5 - 0.5 * f6 + 0.3 * f7 + noise;

        y_reg[r] = sig as f32;
        y_pos[r] = (sig.clamp(-2.5, 2.5) * 0.5).exp() as f32;
        y_bin[r] = if sig > 0.0 { 1.0 } else { 0.0 };
        y_mc4[r] = if sig < -0.9 {
            0.0
        } else if sig < 0.0 {
            1.0
        } else if sig < 0.9 {
            2.0
        } else {
            3.0
        };
        y_multi3[r * 3] = sig;
        y_multi3[r * 3 + 1] = -0.6 * sig + 0.4 * f7;
        y_multi3[r * 3 + 2] = 0.3 * sig * sig - 0.5;
        weights[r] = if r % 9 == 0 { 2.0 } else { 1.0 };
    }

    let x_f64: Vec<f64> = x_f32.iter().map(|&v| f64::from(v)).collect();
    let y_reg_f64: Vec<f64> = y_reg.iter().map(|&v| f64::from(v)).collect();
    MixedDataset {
        n_rows,
        n_cols,
        x_f32,
        x_f64,
        kinds,
        y_reg,
        y_reg_f64,
        y_pos,
        y_bin,
        y_mc4,
        y_multi3,
        weights,
    }
}

fn gather_f32(src: &[f32], rows: &[u32]) -> Vec<f32> {
    rows.iter().map(|&r| src[r as usize]).collect()
}

fn gather_f64(src: &[f64], rows: &[u32], cols: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(rows.len() * cols);
    for &r in rows {
        let base = (r as usize) * cols;
        out.extend_from_slice(&src[base..base + cols]);
    }
    out
}

fn assert_f64_bits_eq(label: &str, a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len(), "{label}: length mismatch");
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{label}[{i}]: bit mismatch {x:?} vs {y:?}"
        );
    }
}

fn assert_models_bit_exact(orig: &GbdtModel, other: &GbdtModel, label: &str) {
    assert_eq!(orig, other, "{label}: GbdtModel PartialEq mismatch");
    assert_eq!(
        orig.feature_importance_split(),
        other.feature_importance_split(),
        "{label}: split importance mismatch"
    );
    assert_f64_bits_eq(
        &format!("{label} gain_importance"),
        orig.feature_importance_gain(),
        other.feature_importance_gain(),
    );
    assert_eq!(
        orig.training_metrics().len(),
        other.training_metrics().len(),
        "{label}: training_metrics len"
    );
    for (i, (a, b)) in orig
        .training_metrics()
        .iter()
        .zip(other.training_metrics())
        .enumerate()
    {
        assert_eq!(a.iteration, b.iteration, "{label}: train_metric[{i}] iter");
        assert_eq!(
            a.metric_name, b.metric_name,
            "{label}: train_metric[{i}] name"
        );
        assert_eq!(
            a.loss.to_bits(),
            b.loss.to_bits(),
            "{label}: train_metric[{i}] loss bits"
        );
    }
    assert_eq!(
        orig.eval_metrics().len(),
        other.eval_metrics().len(),
        "{label}: eval_metrics len"
    );
    for (i, (a, b)) in orig
        .eval_metrics()
        .iter()
        .zip(other.eval_metrics())
        .enumerate()
    {
        assert_eq!(a.iteration, b.iteration, "{label}: eval_metric[{i}] iter");
        assert_eq!(
            a.metric_name, b.metric_name,
            "{label}: eval_metric[{i}] name"
        );
        assert_eq!(
            a.loss.to_bits(),
            b.loss.to_bits(),
            "{label}: eval_metric[{i}] loss bits"
        );
    }
    assert_eq!(
        orig.best_iteration(),
        other.best_iteration(),
        "{label}: best_iteration"
    );
    match (orig.best_score(), other.best_score()) {
        (None, None) => {}
        (Some(a), Some(b)) => assert_eq!(a.to_bits(), b.to_bits(), "{label}: best_score bits"),
        _ => panic!("{label}: best_score presence mismatch"),
    }
    assert_f64_bits_eq(
        &format!("{label} base_scores"),
        orig.ensemble().base_scores(),
        other.ensemble().base_scores(),
    );
    match (
        orig.ensemble().tree_storage(),
        other.ensemble().tree_storage(),
    ) {
        (EnsembleTrees::Flat(ta), EnsembleTrees::Flat(tb)) => {
            assert_eq!(ta.len(), tb.len(), "{label}: flat tree count");
            for (t_idx, (a, b)) in ta.iter().zip(tb).enumerate() {
                assert_eq!(a.nodes().len(), b.nodes().len());
                for (n_idx, (na, nb)) in a.nodes().iter().zip(b.nodes()).enumerate() {
                    assert_eq!(
                        na.threshold_or_value.to_bits(),
                        nb.threshold_or_value.to_bits(),
                        "{label}: flat tree {t_idx} node {n_idx} bits"
                    );
                }
                match (a.leaf_values(), b.leaf_values()) {
                    (None, None) => {}
                    (Some(la), Some(lb)) => assert_f64_bits_eq(
                        &format!("{label}: flat tree {t_idx} leaf_values"),
                        la,
                        lb,
                    ),
                    _ => panic!("{label}: flat tree {t_idx} leaf_values presence mismatch"),
                }
            }
        }
        (EnsembleTrees::Oblivious(ta), EnsembleTrees::Oblivious(tb)) => {
            assert_eq!(ta.len(), tb.len(), "{label}: oblivious tree count");
            for (t_idx, (a, b)) in ta.iter().zip(tb).enumerate() {
                assert_eq!(a.splits().len(), b.splits().len());
                for (l_idx, (sa, sb)) in a.splits().iter().zip(b.splits()).enumerate() {
                    assert_eq!(sa.feature, sb.feature);
                    assert_eq!(
                        sa.threshold.to_bits(),
                        sb.threshold.to_bits(),
                        "{label}: oblivious tree {t_idx} level {l_idx} threshold bits"
                    );
                }
                assert_f64_bits_eq(
                    &format!("{label}: oblivious tree {t_idx} leaf_values"),
                    a.leaf_values(),
                    b.leaf_values(),
                );
            }
        }
        _ => panic!("{label}: tree storage kind mismatch"),
    }
}

// ============================================================================
// 1. #20 FitOptions::with_train_rows & EvalFeatures::QuantizedSubset Oracle
// ============================================================================

fn train_rows_and_quantized_subset_match_slice_rows_0_ulp_and_fail_closed() {
    let ds = build_mixed_dataset(360, 0xC2B_0001);
    let view = RowMajorView::try_new(&ds.x_f32, ds.n_rows, ds.n_cols).unwrap();

    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(4).unwrap();
    // Synchronize newly spawned worker threads past runtime TLS startup before zero-alloc checks.
    pool4.broadcast(|_, _| {});
    let det = DeterminismConfig {
        seed: 4242,
        deterministic: true,
        deterministic_row_block_size: 64,
    };
    let binning = arborsum_core::BinningConfig::default();
    let (qds, mappers) =
        QuantizedDataset::from_row_major_f32(view, &ds.kinds, &binning, &det, &pool4).unwrap();

    // Shuffled, non-monotonic train & validation subsets (disjoint folds from shared QuantizedDataset).
    let mut all_idx: Vec<u32> = (0..ds.n_rows as u32).collect();
    let mut shuf_rng = SplitMix64::new(0x5A0F_F1E0);
    for i in (1..all_idx.len()).rev() {
        let j = (shuf_rng.next_u64() as usize) % (i + 1);
        all_idx.swap(i, j);
    }
    let train_rows_shuf = &all_idx[..240];
    let val_rows_shuf = &all_idx[240..360];

    let mut train_rows_sorted = train_rows_shuf.to_vec();
    train_rows_sorted.sort_unstable();
    let mut val_rows_sorted = val_rows_shuf.to_vec();
    val_rows_sorted.sort_unstable();

    // Materialized oracle slices.
    let q_tr_shuf = qds.slice_rows(train_rows_shuf).unwrap();
    let q_va_shuf = qds.slice_rows(val_rows_shuf).unwrap();
    let q_tr_sorted = qds.slice_rows(&train_rows_sorted).unwrap();
    let q_va_sorted = qds.slice_rows(&val_rows_sorted).unwrap();

    // Test matrix: LeafWise + early stopping + subsampling, ForceRowWise, DepthWise + GOSS,
    // Oblivious scalar (Gamma), Oblivious VectorLeaf (MulticlassSoftmax), FlatTree VectorLeaf (MultiRMSE).
    for (subset_label, tr_rows, va_rows, q_tr_mat, q_va_mat) in [
        (
            "shuffled",
            train_rows_shuf,
            val_rows_shuf,
            &q_tr_shuf,
            &q_va_shuf,
        ),
        (
            "sorted",
            train_rows_sorted.as_slice(),
            val_rows_sorted.as_slice(),
            &q_tr_sorted,
            &q_va_sorted,
        ),
    ] {
        let y_tr_reg = gather_f32(&ds.y_reg, tr_rows);
        let y_va_reg = gather_f32(&ds.y_reg, va_rows);
        let w_tr = gather_f32(&ds.weights, tr_rows);
        let w_va = gather_f32(&ds.weights, va_rows);
        let y_tr_pos = gather_f32(&ds.y_pos, tr_rows);
        let y_va_pos = gather_f32(&ds.y_pos, va_rows);
        let y_tr_mc = gather_f32(&ds.y_mc4, tr_rows);
        let y_va_mc = gather_f32(&ds.y_mc4, va_rows);
        let y_tr_m3 = gather_f64(&ds.y_multi3, tr_rows, 3);
        let y_va_m3 = gather_f64(&ds.y_multi3, va_rows, 3);

        // Case A: LeafWise + subsampling + early stopping + ForceColWise & ForceRowWise + 1T == 4T
        for mode in [
            ParallelMode::Auto,
            ParallelMode::ForceColWise,
            ParallelMode::ForceRowWise,
        ] {
            let mut cfg = BoostingConfig::l2()
                .with_n_estimators(14)
                .with_learning_rate(0.15)
                .with_leaf_wise(9, Some(4))
                .with_min_child_samples(4)
                .with_subsample(0.8)
                .with_colsample_bytree(0.8)
                .with_colsample_bynode(0.8)
                .with_early_stopping_rounds(5)
                .with_parallel_mode(mode)
                .with_seed(9001)
                .with_deterministic(true)
                .with_threads(4);
            cfg.determinism.deterministic_row_block_size = 64;

            let booster = GbdtBooster::new(cfg).unwrap();
            let m_sub_4t = booster
                .fit_quantized_with_pool(
                    &qds,
                    &mappers,
                    &y_tr_reg,
                    FitOptions::new()
                        .with_train_rows(tr_rows)
                        .with_sample_weight(&w_tr)
                        .with_eval_set(
                            EvalSet::from_quantized_subset(&qds, va_rows, &y_va_reg)
                                .with_sample_weight(&w_va),
                        ),
                    &pool4,
                )
                .unwrap();
            let m_sub_1t = booster
                .fit_quantized_with_pool(
                    &qds,
                    &mappers,
                    &y_tr_reg,
                    FitOptions::new()
                        .with_train_rows(tr_rows)
                        .with_sample_weight(&w_tr)
                        .with_eval_set(
                            EvalSet::from_quantized_subset(&qds, va_rows, &y_va_reg)
                                .with_sample_weight(&w_va),
                        ),
                    &pool1,
                )
                .unwrap();
            let m_mat_4t = booster
                .fit_quantized_with_pool(
                    q_tr_mat,
                    &mappers,
                    &y_tr_reg,
                    FitOptions::new().with_sample_weight(&w_tr).with_eval_set(
                        EvalSet::from_quantized(q_va_mat, &y_va_reg).with_sample_weight(&w_va),
                    ),
                    &pool4,
                )
                .unwrap();

            assert_models_bit_exact(&m_mat_4t, &m_sub_4t, &format!("{subset_label} {mode:?} 4T"));
            assert_models_bit_exact(
                &m_sub_1t,
                &m_sub_4t,
                &format!("{subset_label} {mode:?} 1T==4T"),
            );
        }

        // Case B: DepthWise + GOSS + F64
        let mut goss_cfg = BoostingConfig::l2()
            .with_n_estimators(10)
            .with_learning_rate(0.12)
            .with_depth_wise(3, Some(8))
            .with_min_child_samples(4)
            .with_goss(GossConfig::new(0.3, 0.25))
            .with_grad_hess_precision(GradHessPrecision::F64)
            .with_seed(9002)
            .with_deterministic(true)
            .with_threads(4);
        goss_cfg.determinism.deterministic_row_block_size = 64;
        let goss_booster = GbdtBooster::new(goss_cfg).unwrap();
        let m_goss_sub = goss_booster
            .fit_quantized_with_pool(
                &qds,
                &mappers,
                &y_tr_reg,
                FitOptions::new()
                    .with_train_rows(tr_rows)
                    .with_eval_set(EvalSet::from_quantized_subset(&qds, va_rows, &y_va_reg)),
                &pool4,
            )
            .unwrap();
        let m_goss_mat = goss_booster
            .fit_quantized_with_pool(
                q_tr_mat,
                &mappers,
                &y_tr_reg,
                FitOptions::new().with_eval_set(EvalSet::from_quantized(q_va_mat, &y_va_reg)),
                &pool4,
            )
            .unwrap();
        assert_models_bit_exact(&m_goss_mat, &m_goss_sub, &format!("{subset_label} GOSS"));

        // Case C: Oblivious scalar (Gamma)
        let ob_gamma_cfg = BoostingConfig::gamma()
            .with_n_estimators(10)
            .with_learning_rate(0.1)
            .with_oblivious(4)
            .with_min_child_samples(4)
            .with_subsample(0.8)
            .with_colsample_bytree(0.85)
            .with_seed(9003)
            .with_deterministic(true)
            .with_threads(4);
        let ob_gamma_booster = GbdtBooster::new(ob_gamma_cfg).unwrap();
        let m_obg_sub = ob_gamma_booster
            .fit_quantized_with_pool(
                &qds,
                &mappers,
                &y_tr_pos,
                FitOptions::new()
                    .with_train_rows(tr_rows)
                    .with_eval_set(EvalSet::from_quantized_subset(&qds, va_rows, &y_va_pos)),
                &pool4,
            )
            .unwrap();
        let m_obg_mat = ob_gamma_booster
            .fit_quantized_with_pool(
                q_tr_mat,
                &mappers,
                &y_tr_pos,
                FitOptions::new().with_eval_set(EvalSet::from_quantized(q_va_mat, &y_va_pos)),
                &pool4,
            )
            .unwrap();
        assert_models_bit_exact(
            &m_obg_mat,
            &m_obg_sub,
            &format!("{subset_label} Oblivious Gamma"),
        );

        // Case D: Oblivious VectorLeaf (MulticlassSoftmax)
        let ob_mc_cfg = BoostingConfig::multiclass(4)
            .with_n_estimators(10)
            .with_learning_rate(0.15)
            .with_oblivious(4)
            .with_multi_output_strategy(MultiOutputStrategy::VectorLeaf)
            .with_min_child_samples(4)
            .with_seed(9004)
            .with_deterministic(true)
            .with_threads(4);
        let ob_mc_booster = GbdtBooster::new(ob_mc_cfg).unwrap();
        let m_obmc_sub = ob_mc_booster
            .fit_quantized_with_pool(
                &qds,
                &mappers,
                &y_tr_mc,
                FitOptions::new()
                    .with_train_rows(tr_rows)
                    .with_eval_set(EvalSet::from_quantized_subset(&qds, va_rows, &y_va_mc)),
                &pool4,
            )
            .unwrap();
        let m_obmc_mat = ob_mc_booster
            .fit_quantized_with_pool(
                q_tr_mat,
                &mappers,
                &y_tr_mc,
                FitOptions::new().with_eval_set(EvalSet::from_quantized(q_va_mat, &y_va_mc)),
                &pool4,
            )
            .unwrap();
        assert_models_bit_exact(
            &m_obmc_mat,
            &m_obmc_sub,
            &format!("{subset_label} Oblivious VectorLeaf MC"),
        );

        // Case E: FlatTree VectorLeaf (MultiRMSE)
        let vf_m3_cfg = BoostingConfig::multi_rmse(3)
            .with_n_estimators(8)
            .with_learning_rate(0.15)
            .with_leaf_wise(8, Some(4))
            .with_multi_output_strategy(MultiOutputStrategy::VectorLeaf)
            .with_min_child_samples(4)
            .with_subsample(0.8)
            .with_seed(9005)
            .with_deterministic(true)
            .with_threads(4);
        let vf_m3_booster = GbdtBooster::new(vf_m3_cfg).unwrap();
        let m_vfm3_sub = vf_m3_booster
            .fit_quantized_f64_with_pool(
                &qds,
                &mappers,
                &y_tr_m3,
                FitOptions::new()
                    .with_train_rows(tr_rows)
                    .with_eval_set(EvalSet::from_quantized_subset_f64(&qds, va_rows, &y_va_m3)),
                &pool4,
            )
            .unwrap();
        let m_vfm3_mat = vf_m3_booster
            .fit_quantized_f64_with_pool(
                q_tr_mat,
                &mappers,
                &y_tr_m3,
                FitOptions::new().with_eval_set(EvalSet::from_quantized_f64(q_va_mat, &y_va_m3)),
                &pool4,
            )
            .unwrap();
        assert_models_bit_exact(
            &m_vfm3_mat,
            &m_vfm3_sub,
            &format!("{subset_label} FlatTree VectorLeaf MultiRMSE"),
        );
    }

    // Fail-closed validation checks for `train_rows` and `EvalFeatures::QuantizedSubset`.
    let booster = GbdtBooster::new(
        BoostingConfig::l2()
            .with_n_estimators(3)
            .with_min_child_samples(2)
            .with_threads(1),
    )
    .unwrap();
    // Empty train_rows
    assert!(matches!(
        booster.fit_quantized_with_options(
            &qds,
            &mappers,
            &[],
            FitOptions::new().with_train_rows(&[]),
        ),
        Err(ArborError::InvalidData { .. })
    ));
    // OOB train_rows
    assert!(matches!(
        booster.fit_quantized_with_options(
            &qds,
            &mappers,
            &[1.0, 2.0],
            FitOptions::new().with_train_rows(&[0, ds.n_rows as u32]),
        ),
        Err(ArborError::InvalidData { .. })
    ));
    // Duplicate train_rows (adjacent & non-adjacent)
    for dup in [&[3u32, 3, 5][..], &[7u32, 2, 7][..]] {
        assert!(matches!(
            booster.fit_quantized_with_options(
                &qds,
                &mappers,
                &[1.0, 2.0, 3.0],
                FitOptions::new().with_train_rows(dup),
            ),
            Err(ArborError::InvalidData { .. })
        ));
    }
    // Target length mismatch with train_rows
    assert!(matches!(
        booster.fit_quantized_with_options(
            &qds,
            &mappers,
            &ds.y_reg[..10],
            FitOptions::new().with_train_rows(&[0, 1, 2, 3]),
        ),
        Err(ArborError::ShapeMismatch { .. })
    ));
    // Empty & OOB EvalFeatures::QuantizedSubset
    assert!(matches!(
        booster.fit_quantized_with_options(
            &qds,
            &mappers,
            &ds.y_reg,
            FitOptions::new().with_eval_set(EvalSet::from_quantized_subset(&qds, &[], &[])),
        ),
        Err(ArborError::InvalidData { .. })
    ));
    assert!(matches!(
        booster.fit_quantized_with_options(
            &qds,
            &mappers,
            &ds.y_reg,
            FitOptions::new().with_eval_set(EvalSet::from_quantized_subset(
                &qds,
                &[0, ds.n_rows as u32],
                &[1.0, 2.0],
            )),
        ),
        Err(ArborError::InvalidData { .. })
    ));
}

// ============================================================================
// 2. #20 GbdtBooster::fit_continue (`50 + 50 == 100` 0-ULP + Fail-Closed)
// ============================================================================

fn fit_continue_50_plus_50_equals_100_0_ulp_across_all_modes_and_fail_closed() {
    let ds = build_mixed_dataset(260, 0xC2B_0002);
    let view = RowMajorView::try_new(&ds.x_f32, ds.n_rows, ds.n_cols).unwrap();
    let pool4 = ThreadPool::new(4).unwrap();
    let det = DeterminismConfig {
        seed: 7777,
        deterministic: true,
        deterministic_row_block_size: 64,
    };
    let (qds, mappers) = QuantizedDataset::from_row_major_f32(
        view,
        &ds.kinds,
        &arborsum_core::BinningConfig::default(),
        &det,
        &pool4,
    )
    .unwrap();

    let tr_rows: Vec<u32> = (0..180u32).collect();
    let va_rows: Vec<u32> = (180..260u32).collect();
    let y_tr_reg = gather_f32(&ds.y_reg, &tr_rows);
    let y_va_reg = gather_f32(&ds.y_reg, &va_rows);
    let y_tr_bin = gather_f32(&ds.y_bin, &tr_rows);
    let y_va_bin = gather_f32(&ds.y_bin, &va_rows);
    let y_tr_pos = gather_f32(&ds.y_pos, &tr_rows);
    let y_va_pos = gather_f32(&ds.y_pos, &va_rows);
    let y_tr_mc = gather_f32(&ds.y_mc4, &tr_rows);
    let y_va_mc = gather_f32(&ds.y_mc4, &va_rows);
    let y_tr_m3 = gather_f64(&ds.y_multi3, &tr_rows, 3);
    let y_va_m3 = gather_f64(&ds.y_multi3, &va_rows, 3);

    // Helper verifying `50 + 50 == 100` bit-exact (`0`-ULP) for `f32` targets.
    let check_f32 =
        |label: &str, mut cfg: BoostingConfig, y_tr: &[f32], y_va: &[f32], use_subset: bool| {
            cfg.determinism.deterministic = true;
            cfg.determinism.deterministic_row_block_size = 64;
            cfg.parallelism.num_threads = Some(4);

            let mut cfg_100 = cfg.clone();
            cfg_100.n_estimators = 100;
            let mut cfg_50 = cfg.clone();
            cfg_50.n_estimators = 50;

            let b100 = GbdtBooster::new(cfg_100).unwrap();
            let b50 = GbdtBooster::new(cfg_50).unwrap();

            let opts = if use_subset {
                FitOptions::new()
                    .with_train_rows(&tr_rows)
                    .with_eval_set(EvalSet::from_quantized_subset(&qds, &va_rows, y_va))
            } else {
                FitOptions::new()
            };
            let m100 = b100
                .fit_quantized_with_pool(&qds, &mappers, y_tr, opts, &pool4)
                .unwrap();
            let m50 = b50
                .fit_quantized_with_pool(&qds, &mappers, y_tr, opts, &pool4)
                .unwrap();
            let m50_50 = b50
                .fit_continue_targets_with_pool(
                    &m50,
                    &qds,
                    &mappers,
                    arborsum_core::FloatSlice::F32(y_tr),
                    50,
                    opts,
                    &pool4,
                )
                .unwrap();

            assert_models_bit_exact(&m100, &m50_50, label);
            let p100 = m100.predict_row_major_f32(view).unwrap();
            let p50_50 = m50_50.predict_row_major_f32(view).unwrap();
            assert_f64_bits_eq(&format!("{label} preds"), &p100, &p50_50);
        };

    // 1. LeafWise + L2 + row/col subsampling + train_rows + QuantizedSubset eval
    check_f32(
        "LeafWise L2 subsampled",
        BoostingConfig::l2()
            .with_learning_rate(0.08)
            .with_leaf_wise(9, Some(4))
            .with_min_child_samples(4)
            .with_subsample(0.75)
            .with_colsample_bytree(0.8)
            .with_colsample_bynode(0.8)
            .with_seed(1101),
        &y_tr_reg,
        &y_va_reg,
        true,
    );

    // 2. DepthWise + BinaryLogLoss + GOSS
    check_f32(
        "DepthWise Binary GOSS",
        BoostingConfig::binary()
            .with_learning_rate(0.08)
            .with_depth_wise(3, Some(8))
            .with_min_child_samples(4)
            .with_goss(GossConfig::new(0.25, 0.25))
            .with_colsample_bytree(0.85)
            .with_seed(1102),
        &y_tr_bin,
        &y_va_bin,
        true,
    );

    // 3. Oblivious scalar + Gamma + subsampling
    check_f32(
        "Oblivious Gamma",
        BoostingConfig::gamma()
            .with_learning_rate(0.06)
            .with_oblivious(4)
            .with_min_child_samples(4)
            .with_subsample(0.8)
            .with_colsample_bytree(0.8)
            .with_colsample_bynode(0.8)
            .with_seed(1103),
        &y_tr_pos,
        &y_va_pos,
        true,
    );

    // 4. Oblivious VectorLeaf + MulticlassSoftmax(4) + subsampling
    check_f32(
        "Oblivious VectorLeaf MulticlassSoftmax",
        BoostingConfig::multiclass(4)
            .with_learning_rate(0.08)
            .with_oblivious(4)
            .with_multi_output_strategy(MultiOutputStrategy::VectorLeaf)
            .with_min_child_samples(4)
            .with_subsample(0.8)
            .with_colsample_bytree(0.85)
            .with_seed(1104),
        &y_tr_mc,
        &y_va_mc,
        true,
    );

    // 5. Oblivious VectorLeaf + MultiQuantile (leaf renewal!)
    check_f32(
        "Oblivious VectorLeaf MultiQuantile",
        BoostingConfig::multi_quantile(vec![0.15, 0.5, 0.85])
            .with_learning_rate(0.08)
            .with_oblivious(3)
            .with_multi_output_strategy(MultiOutputStrategy::VectorLeaf)
            .with_min_child_samples(4)
            .with_seed(1105),
        &y_tr_reg,
        &y_va_reg,
        true,
    );

    // 6. FlatTree VectorLeaf + NormalNLL
    check_f32(
        "FlatTree VectorLeaf NormalNLL",
        BoostingConfig::normal_nll()
            .with_learning_rate(0.05)
            .with_leaf_wise(7, Some(3))
            .with_multi_output_strategy(MultiOutputStrategy::VectorLeaf)
            .with_min_child_samples(5)
            .with_seed(1106),
        &y_tr_reg,
        &y_va_reg,
        true,
    );

    // 7. FlatTree VectorLeaf + MultiRMSE(3) + F64 gradients + full dataset (no train_rows)
    {
        let mut cfg_100 = BoostingConfig::multi_rmse(3)
            .with_n_estimators(100)
            .with_learning_rate(0.07)
            .with_depth_wise(3, Some(8))
            .with_multi_output_strategy(MultiOutputStrategy::VectorLeaf)
            .with_grad_hess_precision(GradHessPrecision::F64)
            .with_min_child_samples(4)
            .with_subsample(0.85)
            .with_colsample_bytree(0.85)
            .with_seed(1107)
            .with_deterministic(true)
            .with_threads(4);
        cfg_100.determinism.deterministic_row_block_size = 64;
        let mut cfg_50 = cfg_100.clone();
        cfg_50.n_estimators = 50;

        let b100 = GbdtBooster::new(cfg_100).unwrap();
        let b50 = GbdtBooster::new(cfg_50).unwrap();
        let opts = FitOptions::new()
            .with_train_rows(&tr_rows)
            .with_eval_set(EvalSet::from_quantized_subset_f64(&qds, &va_rows, &y_va_m3));
        let m100 = b100
            .fit_quantized_f64_with_pool(&qds, &mappers, &y_tr_m3, opts, &pool4)
            .unwrap();
        let m50 = b50
            .fit_quantized_f64_with_pool(&qds, &mappers, &y_tr_m3, opts, &pool4)
            .unwrap();
        let m50_50 = b50
            .fit_continue_targets_with_pool(
                &m50,
                &qds,
                &mappers,
                arborsum_core::FloatSlice::F64(&y_tr_m3),
                50,
                opts,
                &pool4,
            )
            .unwrap();
        assert_models_bit_exact(&m100, &m50_50, "FlatTree VectorLeaf MultiRMSE F64");
    }

    // 8. `fit_continue` with custom `init_score` (`50 + 50 == 100` 0-ULP)
    {
        let init_s: Vec<f64> = (0..ds.n_rows).map(|r| (r as f64) * 0.01 - 1.0).collect();
        let mut cfg100 = BoostingConfig::l2()
            .with_n_estimators(100)
            .with_learning_rate(0.08)
            .with_leaf_wise(7, Some(3))
            .with_min_child_samples(4)
            .with_seed(1108)
            .with_deterministic(true)
            .with_threads(4);
        cfg100.determinism.deterministic_row_block_size = 64;
        let mut cfg50 = cfg100.clone();
        cfg50.n_estimators = 50;
        let opts = FitOptions::new().with_init_score(&init_s);
        let m100 = GbdtBooster::new(cfg100)
            .unwrap()
            .fit_quantized_with_pool(&qds, &mappers, &ds.y_reg, opts, &pool4)
            .unwrap();
        let b50 = GbdtBooster::new(cfg50).unwrap();
        let m50 = b50
            .fit_quantized_with_pool(&qds, &mappers, &ds.y_reg, opts, &pool4)
            .unwrap();
        let m50_50 = b50
            .fit_continue_targets_with_pool(
                &m50,
                &qds,
                &mappers,
                arborsum_core::FloatSlice::F32(&ds.y_reg),
                50,
                opts,
                &pool4,
            )
            .unwrap();
        assert_models_bit_exact(&m100, &m50_50, "init_score 50+50==100");
    }

    // 9. `fit_continue` with early stopping: preserves baseline at `prev_iters` and stops cleanly.
    {
        let base_cfg = BoostingConfig::l2()
            .with_n_estimators(20)
            .with_learning_rate(0.15)
            .with_leaf_wise(8, Some(4))
            .with_min_child_samples(4)
            .with_seed(1109)
            .with_deterministic(true)
            .with_threads(1);
        let m20 = GbdtBooster::new(base_cfg.clone())
            .unwrap()
            .fit_quantized_with_options(
                &qds,
                &mappers,
                &y_tr_reg,
                FitOptions::new().with_train_rows(&tr_rows),
            )
            .unwrap();
        let cont_cfg = base_cfg.with_early_stopping_rounds(5);
        let m_cont = GbdtBooster::new(cont_cfg)
            .unwrap()
            .fit_continue_with_options(
                &m20,
                &qds,
                &mappers,
                &y_tr_reg,
                40,
                FitOptions::new()
                    .with_train_rows(&tr_rows)
                    .with_eval_set(EvalSet::from_quantized_subset(&qds, &va_rows, &y_va_reg)),
            )
            .unwrap();
        assert!(m_cont.num_trees() >= 20);
        assert!(m_cont.best_iteration().unwrap() >= 19);
        assert!(m_cont.best_score().is_some());
    }

    // 10. Fail-closed mismatch tests for `fit_continue`.
    let base_l2 = GbdtBooster::new(
        BoostingConfig::l2()
            .with_n_estimators(4)
            .with_min_child_samples(4)
            .with_threads(1),
    )
    .unwrap();
    let m_l2 = base_l2.fit_quantized(&qds, &mappers, &ds.y_reg).unwrap();

    // additional_rounds == 0
    assert!(matches!(
        base_l2.fit_continue(&m_l2, &qds, &mappers, &ds.y_reg, 0),
        Err(ArborError::InvalidConfig {
            field: "additional_rounds",
            ..
        })
    ));
    // Objective mismatch (L2 model continued with L1 booster)
    let b_l1 = GbdtBooster::new(
        BoostingConfig::l1()
            .with_n_estimators(4)
            .with_min_child_samples(4)
            .with_threads(1),
    )
    .unwrap();
    assert!(matches!(
        b_l1.fit_continue(&m_l2, &qds, &mappers, &ds.y_reg, 4),
        Err(ArborError::InvalidConfig {
            field: "objective",
            ..
        })
    ));
    // Growth policy storage mismatch (FlatTree model continued with Oblivious booster)
    let b_ob = GbdtBooster::new(
        BoostingConfig::l2()
            .with_n_estimators(4)
            .with_oblivious(3)
            .with_min_child_samples(4)
            .with_threads(1),
    )
    .unwrap();
    assert!(matches!(
        b_ob.fit_continue(&m_l2, &qds, &mappers, &ds.y_reg, 4),
        Err(ArborError::InvalidConfig {
            field: "growth.policy",
            ..
        })
    ));
    // MultiOutputStrategy mismatch (SeparateTrees multiclass continued with VectorLeaf)
    let b_mc_sep = GbdtBooster::new(
        BoostingConfig::multiclass(4)
            .with_n_estimators(3)
            .with_min_child_samples(4)
            .with_threads(1),
    )
    .unwrap();
    let m_mc_sep = b_mc_sep.fit_quantized(&qds, &mappers, &ds.y_mc4).unwrap();
    let b_mc_vec = GbdtBooster::new(
        BoostingConfig::multiclass(4)
            .with_n_estimators(3)
            .with_multi_output_strategy(MultiOutputStrategy::VectorLeaf)
            .with_min_child_samples(4)
            .with_threads(1),
    )
    .unwrap();
    assert!(matches!(
        b_mc_vec.fit_continue(&m_mc_sep, &qds, &mappers, &ds.y_mc4, 3),
        Err(ArborError::InvalidConfig {
            field: "multi_output_strategy",
            ..
        })
    ));
    // BoostingType::Rf and BoostingType::Dart fail closed on fit_continue
    let b_rf = GbdtBooster::new(
        BoostingConfig::l2()
            .with_rf()
            .with_subsample(0.8)
            .with_n_estimators(4)
            .with_min_child_samples(4)
            .with_threads(1),
    )
    .unwrap();
    let m_rf = b_rf.fit_quantized(&qds, &mappers, &ds.y_reg).unwrap();
    assert!(matches!(
        b_rf.fit_continue(&m_rf, &qds, &mappers, &ds.y_reg, 4),
        Err(ArborError::InvalidConfig {
            field: "boosting",
            ..
        })
    ));
    let b_dart = GbdtBooster::new(
        BoostingConfig::l2()
            .with_dart(DartConfig::new().with_drop_rate(0.2))
            .with_n_estimators(4)
            .with_min_child_samples(4)
            .with_threads(1),
    )
    .unwrap();
    let m_dart = b_dart.fit_quantized(&qds, &mappers, &ds.y_reg).unwrap();
    assert!(matches!(
        b_dart.fit_continue(&m_dart, &qds, &mappers, &ds.y_reg, 4),
        Err(ArborError::InvalidConfig {
            field: "boosting",
            ..
        })
    ));
    // Non-zero base_scores + FitOptions::init_score fails closed
    let non_zero_init = vec![0.5_f64; ds.n_rows];
    if m_l2.ensemble().base_scores()[0] != 0.0 {
        assert!(matches!(
            base_l2.fit_continue_with_options(
                &m_l2,
                &qds,
                &mappers,
                &ds.y_reg,
                2,
                FitOptions::new().with_init_score(&non_zero_init),
            ),
            Err(ArborError::InvalidConfig {
                field: "init_score",
                ..
            })
        ));
    }
    // Mismatched feature count / mappers fails closed
    let small_x = vec![0.0_f32; 40 * 2];
    let small_view = RowMajorView::try_new(&small_x, 40, 2).unwrap();
    let (small_qds, small_mappers) = QuantizedDataset::from_row_major_f32(
        small_view,
        &[FeatureKind::Numerical; 2],
        &arborsum_core::BinningConfig::default(),
        &det,
        &pool4,
    )
    .unwrap();
    assert!(matches!(
        base_l2.fit_continue(&m_l2, &small_qds, &small_mappers, &ds.y_reg[..40], 2),
        Err(ArborError::ShapeMismatch { .. })
    ));
}

// ============================================================================
// 3. #20 GbdtModel::predict_leaf_matrix_* & predict_block_with_range_*
// ============================================================================

fn gbdt_model_leaf_matrix_and_range_predict_oracles_and_zero_alloc() {
    let ds = build_mixed_dataset(200, 0xC2B_0003);
    let view_f32 = RowMajorView::try_new(&ds.x_f32, ds.n_rows, ds.n_cols).unwrap();
    let view_f64 = RowMajorView::try_new(&ds.x_f64, ds.n_rows, ds.n_cols).unwrap();

    // Build ColMajor and CSR views for layout invariance checks.
    let mut cm_f32 = Vec::with_capacity(ds.n_rows * ds.n_cols);
    for c in 0..ds.n_cols {
        for r in 0..ds.n_rows {
            cm_f32.push(ds.x_f32[r * ds.n_cols + c]);
        }
    }
    let col_view = ColMajorView::try_new(&cm_f32, ds.n_rows, ds.n_cols).unwrap();

    let mut indptr = Vec::with_capacity(ds.n_rows + 1);
    let mut indices = Vec::new();
    let mut vals = Vec::new();
    indptr.push(0);
    for r in 0..ds.n_rows {
        for c in 0..ds.n_cols {
            let v = ds.x_f32[r * ds.n_cols + c];
            if v.is_nan() || v != 0.0 {
                indices.push(c as u32);
                vals.push(v);
            }
        }
        indptr.push(vals.len());
    }
    let csr_view = CsrView::try_new(ds.n_rows, ds.n_cols, &indptr, &indices, &vals).unwrap();

    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(4).unwrap();
    // Synchronize newly spawned worker threads past runtime TLS startup before zero-alloc checks.
    pool4.broadcast(|_, _| {});

    // Fit 4 distinct ensemble topologies:
    // (a) Classic scalar FlatTree (BinaryLogLoss)
    // (b) SeparateTrees multiclass FlatTree (MulticlassSoftmax 4)
    // (c) VectorLeaf FlatTree (MultiRMSE 3)
    // (d) Scalar ObliviousTree (Gamma)
    // (e) VectorLeaf ObliviousTree (MulticlassSoftmax 4)
    let m_flat_bin = GbdtBooster::new(
        BoostingConfig::binary()
            .with_n_estimators(10)
            .with_leaf_wise(8, Some(4))
            .with_min_child_samples(4)
            .with_deterministic(true)
            .with_threads(2),
    )
    .unwrap()
    .fit_row_major_f32_with_options(
        view_f32,
        &ds.y_bin,
        FitOptions::new().with_feature_kinds(&ds.kinds),
    )
    .unwrap();

    let m_flat_mc = GbdtBooster::new(
        BoostingConfig::multiclass(4)
            .with_n_estimators(6)
            .with_depth_wise(3, Some(8))
            .with_min_child_samples(4)
            .with_deterministic(true)
            .with_threads(2),
    )
    .unwrap()
    .fit_row_major_f32_with_options(
        view_f32,
        &ds.y_mc4,
        FitOptions::new().with_feature_kinds(&ds.kinds),
    )
    .unwrap();

    let m_vf_m3 = GbdtBooster::new(
        BoostingConfig::multi_rmse(3)
            .with_n_estimators(8)
            .with_leaf_wise(7, Some(3))
            .with_multi_output_strategy(MultiOutputStrategy::VectorLeaf)
            .with_min_child_samples(4)
            .with_deterministic(true)
            .with_threads(2),
    )
    .unwrap()
    .fit_row_major_f64_with_options(
        view_f64,
        &ds.y_multi3,
        FitOptions::new().with_feature_kinds(&ds.kinds),
    )
    .unwrap();

    let m_ob_gamma = GbdtBooster::new(
        BoostingConfig::gamma()
            .with_n_estimators(8)
            .with_oblivious(4)
            .with_min_child_samples(4)
            .with_deterministic(true)
            .with_threads(2),
    )
    .unwrap()
    .fit_row_major_f32_with_options(
        view_f32,
        &ds.y_pos,
        FitOptions::new().with_feature_kinds(&ds.kinds),
    )
    .unwrap();

    let m_ob_mc_vec = GbdtBooster::new(
        BoostingConfig::multiclass(4)
            .with_n_estimators(8)
            .with_oblivious(4)
            .with_multi_output_strategy(MultiOutputStrategy::VectorLeaf)
            .with_min_child_samples(4)
            .with_deterministic(true)
            .with_threads(2),
    )
    .unwrap()
    .fit_row_major_f32_with_options(
        view_f32,
        &ds.y_mc4,
        FitOptions::new().with_feature_kinds(&ds.kinds),
    )
    .unwrap();

    let models: [(&str, &GbdtModel); 5] = [
        ("FlatBinary", &m_flat_bin),
        ("FlatMC_Separate", &m_flat_mc),
        ("FlatMultiRMSE_Vec", &m_vf_m3),
        ("ObliviousGamma", &m_ob_gamma),
        ("ObliviousMC_Vec", &m_ob_mc_vec),
    ];

    for (label, model) in models {
        let n_trees = model.num_trees();
        let k_out = model.num_outputs();
        let tpi = model.trees_per_iteration();
        let ldim = model.leaf_vector_dim();
        assert_eq!(n_trees, model.num_iterations() * tpi);

        // 1. Leaf matrix: `seq == 1T == 4T` across RowMajorF32, RowMajorF64, ColMajorF32, CsrF32.
        let mut lm_seq = vec![0u32; ds.n_rows * n_trees];
        let mut lm_1t = vec![0u32; ds.n_rows * n_trees];
        let mut lm_4t = vec![0u32; ds.n_rows * n_trees];
        let mut lm_f64 = vec![0u32; ds.n_rows * n_trees];
        let mut lm_cm = vec![0u32; ds.n_rows * n_trees];
        let mut lm_csr = vec![0u32; ds.n_rows * n_trees];

        model
            .predict_leaf_matrix_seq_into(RowBlockView::from(view_f32), &mut lm_seq)
            .unwrap();
        model
            .predict_leaf_matrix_into(RowBlockView::from(view_f32), &mut lm_1t, &pool1)
            .unwrap();
        model
            .predict_leaf_matrix_into(RowBlockView::from(view_f32), &mut lm_4t, &pool4)
            .unwrap();
        model
            .predict_leaf_matrix_seq_into(RowBlockView::from(view_f64), &mut lm_f64)
            .unwrap();
        model
            .predict_leaf_matrix_seq_into(RowBlockView::from(col_view), &mut lm_cm)
            .unwrap();
        model
            .predict_leaf_matrix_seq_into(RowBlockView::from(csr_view), &mut lm_csr)
            .unwrap();

        assert_eq!(lm_seq, lm_1t, "{label}: leaf_matrix seq != 1T");
        assert_eq!(lm_seq, lm_4t, "{label}: leaf_matrix seq != 4T");
        assert_eq!(lm_seq, lm_f64, "{label}: leaf_matrix f32 != f64");
        assert_eq!(lm_seq, lm_cm, "{label}: leaf_matrix rm != cm");
        assert_eq!(lm_seq, lm_csr, "{label}: leaf_matrix rm != csr");

        // Independent leaf-value reconstruction oracle: sum leaf values indexed by `lm_seq`
        // + `base_scores()` MUST match `predict_raw_block`!
        let mut raw_full = vec![0.0_f64; ds.n_rows * k_out];
        model
            .predict_raw_block_seq_into(RowBlockView::from(view_f32), &mut raw_full)
            .unwrap();
        for r in 0..ds.n_rows {
            let mut acc = model.ensemble().base_scores().to_vec();
            for t in 0..n_trees {
                let lid = lm_seq[r * n_trees + t];
                match model.ensemble().tree_storage() {
                    EnsembleTrees::Flat(trees) => {
                        let tree = &trees[t];
                        if ldim == 1 {
                            let node_idx = tree.leaf_node_indices()[lid as usize] as usize;
                            acc[t % k_out] += tree.nodes()[node_idx].leaf_value();
                        } else {
                            let lv = tree.leaf_value_slice(lid).unwrap();
                            for c in 0..ldim {
                                acc[c] += lv[c];
                            }
                        }
                    }
                    EnsembleTrees::Oblivious(trees) => {
                        let tree = &trees[t];
                        if ldim == 1 {
                            acc[t % k_out] += tree.leaf_values()[lid as usize];
                        } else {
                            let lv = tree.leaf_value_slice(lid).unwrap();
                            for c in 0..ldim {
                                acc[c] += lv[c];
                            }
                        }
                    }
                }
            }
            for c in 0..k_out {
                assert!(
                    (acc[c] - raw_full[r * k_out + c]).abs() <= 1e-12,
                    "{label}: leaf_matrix value-sum oracle mismatch at row {r} out {c}: {} vs {}",
                    acc[c],
                    raw_full[r * k_out + c]
                );
            }
        }

        // 2. Tree-range prediction: `0`-ULP `seq == 4T` AND `0`-ULP match against `truncate_trees(k)`!
        let mid_trees = (model.num_iterations() / 2) * tpi;
        for &k_end in &[0usize, mid_trees, n_trees] {
            for &raw_margin in &[true, false] {
                let mut r_seq = vec![0.0_f64; ds.n_rows * k_out];
                let mut r_4t = vec![0.0_f64; ds.n_rows * k_out];
                model
                    .predict_block_with_range_seq_into(
                        RowBlockView::from(view_f32),
                        0..k_end,
                        raw_margin,
                        &mut r_seq,
                    )
                    .unwrap();
                model
                    .predict_block_with_range_into(
                        RowBlockView::from(view_f32),
                        0..k_end,
                        raw_margin,
                        &mut r_4t,
                        &pool4,
                    )
                    .unwrap();
                assert_f64_bits_eq(
                    &format!("{label} range 0..{k_end} raw={raw_margin} seq==4T"),
                    &r_seq,
                    &r_4t,
                );

                let mut trunc_ens = model.ensemble().clone();
                trunc_ens.truncate_trees(k_end).unwrap();
                let mut r_trunc = vec![0.0_f64; ds.n_rows * k_out];
                trunc_ens
                    .predict_block_seq_into(RowBlockView::from(view_f32), raw_margin, &mut r_trunc)
                    .unwrap();
                assert_f64_bits_eq(
                    &format!("{label} range 0..{k_end} raw={raw_margin} == truncate"),
                    &r_seq,
                    &r_trunc,
                );
            }
        }

        // 3. Zero heap allocations in `predict_leaf_matrix_seq_into` and
        //    `predict_block_with_range_seq_into` on dense RowMajorF32!
        let mut range_out = vec![0.0_f64; ds.n_rows * k_out];
        ALLOC_CALLS.store(0, Ordering::SeqCst);
        REALLOC_CALLS.store(0, Ordering::SeqCst);
        TRACKING.store(true, Ordering::SeqCst);
        model
            .predict_leaf_matrix_seq_into(RowBlockView::from(view_f32), &mut lm_seq)
            .unwrap();
        model
            .predict_block_with_range_seq_into(
                RowBlockView::from(view_f32),
                0..mid_trees,
                false,
                &mut range_out,
            )
            .unwrap();
        TRACKING.store(false, Ordering::SeqCst);
        assert_eq!(
            (
                ALLOC_CALLS.load(Ordering::SeqCst),
                REALLOC_CALLS.load(Ordering::SeqCst)
            ),
            (0, 0),
            "{label}: expected zero heap allocations in leaf_matrix + range seq predict"
        );
    }

    // Fail-closed validation checks on `predict_leaf_matrix_*` and `predict_block_with_range_*`.
    let mut bad_leaves = vec![0u32; ds.n_rows * m_flat_mc.num_trees() - 1];
    assert!(matches!(
        m_flat_mc.predict_leaf_matrix_seq_into(RowBlockView::from(view_f32), &mut bad_leaves),
        Err(ArborError::ShapeMismatch { .. })
    ));
    let mut out_mc = vec![0.0_f64; ds.n_rows * 4];
    // Misaligned tree range for SeparateTrees multiclass (tpi == 4, 0..3 invalid)
    assert!(
        m_flat_mc
            .predict_block_with_range_seq_into(
                RowBlockView::from(view_f32),
                0..3,
                true,
                &mut out_mc
            )
            .is_err()
    );
    // Out-of-bounds range
    assert!(
        m_flat_mc
            .predict_block_with_range_seq_into(
                RowBlockView::from(view_f32),
                0..(m_flat_mc.num_trees() + 4),
                true,
                &mut out_mc,
            )
            .is_err()
    );
    // Inverted range (`start > end`)
    let inverted_range = core::ops::Range { start: 4, end: 0 };
    assert!(
        m_flat_mc
            .predict_block_with_range_seq_into(
                RowBlockView::from(view_f32),
                inverted_range,
                true,
                &mut out_mc
            )
            .is_err()
    );
}

// ============================================================================
// 4. #19 Fail-Closed Custom Eval Guard & Zero-Alloc Stateful Sorting Substrate
// ============================================================================

/// Stateful sorting custom objective: sorts `(score_i, local_i)` per iteration using
/// `ObjectiveScratch` (ZERO heap allocations!) and weights each sample by both its sorted-score
/// rank factor and an auxiliary per-original-row array indexed via `TrainingTargets::row_indices`.
#[derive(Debug)]
struct RankWeightedSortingObjective {
    aux_scale_by_orig_row: Vec<f64>,
}

impl Objective for RankWeightedSortingObjective {
    fn name(&self) -> &'static str {
        "rank_weighted_sorting_l2"
    }

    fn prepare_scratch(&self, n_rows: usize, scratch: &mut ObjectiveScratch) {
        let _ = scratch.ensure_u32_len(n_rows);
        let _ = scratch.ensure_pair_len(n_rows);
        let _ = scratch.ensure_f64_len(n_rows);
    }

    fn validate_targets(&self, data: &TrainingTargets<'_>, n_rows: usize) -> Result<()> {
        if data.targets.len() != n_rows {
            return Err(ArborError::ShapeMismatch {
                context: "RankWeightedSortingObjective::targets",
                expected: n_rows,
                actual: data.targets.len(),
            });
        }
        if let Some(ri) = data.row_indices {
            if ri.len() != n_rows {
                return Err(ArborError::ShapeMismatch {
                    context: "RankWeightedSortingObjective::row_indices",
                    expected: n_rows,
                    actual: ri.len(),
                });
            }
            for &r in ri {
                if (r as usize) >= self.aux_scale_by_orig_row.len() {
                    return Err(ArborError::InvalidData {
                        context: "RankWeightedSortingObjective::row_indices",
                        reason: format!("orig row {r} out of bounds"),
                    });
                }
            }
        }
        Ok(())
    }

    fn init_scores(
        &self,
        data: &TrainingTargets<'_>,
        _determinism: &DeterminismConfig,
        _pool: &ThreadPool,
    ) -> Result<Vec<f64>> {
        let mut sum = 0.0_f64;
        let mut cnt = 0usize;
        for y in data.targets.iter_f64() {
            sum += y;
            cnt += 1;
        }
        Ok(vec![sum / (cnt.max(1) as f64)])
    }

    fn compute_gradients(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        output_idx: usize,
        out_gh: &mut [GradHess],
        pool: &ThreadPool,
    ) -> Result<()> {
        let mut scratch = ObjectiveScratch::new();
        self.prepare_scratch(scores.len(), &mut scratch);
        let _ = output_idx;
        self.compute_all_gradients_with_scratch(scores, data, out_gh, &mut scratch, pool)
    }

    fn compute_all_gradients_with_scratch(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        out_gh: &mut [GradHess],
        scratch: &mut ObjectiveScratch,
        _pool: &ThreadPool,
    ) -> Result<()> {
        let n = scores.len();
        let order = scratch.ensure_u32_len(n);
        for (i, slot) in order.iter_mut().enumerate() {
            *slot = i as u32;
        }
        // Zero-alloc in-place deterministic sort by `(score ASC, local_idx ASC)`.
        order.sort_unstable_by(|&a, &b| {
            scores[a as usize]
                .total_cmp(&scores[b as usize])
                .then_with(|| a.cmp(&b))
        });

        let inv_n = 1.0 / (n.max(1) as f64);
        for (rank, &local_u32) in order.iter().enumerate() {
            let i = local_u32 as usize;
            let orig_r = data.row_indices.map_or(i, |ri| ri[i] as usize);
            let rank_w = 0.5 + (rank as f64) * inv_n;
            let aux_w = self.aux_scale_by_orig_row[orig_r];
            let w = rank_w * aux_w;
            let y = data.targets.get_f64(i).unwrap();
            let diff = scores[i] - y;
            out_gh[i] = GradHess {
                grad: (w * diff) as f32,
                hess: w as f32,
            };
        }
        Ok(())
    }

    fn eval_loss_with_scratch(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        _determinism: &DeterminismConfig,
        scratch: &mut ObjectiveScratch,
        _pool: &ThreadPool,
    ) -> Result<f64> {
        let n = scores.len();
        let order = scratch.ensure_u32_len(n);
        for (i, slot) in order.iter_mut().enumerate() {
            *slot = i as u32;
        }
        order.sort_unstable_by(|&a, &b| {
            scores[a as usize]
                .total_cmp(&scores[b as usize])
                .then_with(|| a.cmp(&b))
        });
        let inv_n = 1.0 / (n.max(1) as f64);
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for (rank, &local_u32) in order.iter().enumerate() {
            let i = local_u32 as usize;
            let orig_r = data.row_indices.map_or(i, |ri| ri[i] as usize);
            let w = (0.5 + (rank as f64) * inv_n) * self.aux_scale_by_orig_row[orig_r];
            let diff = scores[i] - data.targets.get_f64(i).unwrap();
            num += w * diff * diff;
            den += w;
        }
        Ok(num / den.max(1e-12))
    }
}

/// Matching stateful sorting custom metric using `EvalScratch` (ZERO heap allocations!) and
/// `EvalTargets::row_indices` auxiliary lookups.
#[derive(Debug)]
struct RankWeightedSortingMetric {
    aux_scale_by_orig_row: Vec<f64>,
}

impl Metric for RankWeightedSortingMetric {
    fn name(&self) -> &'static str {
        "rank_weighted_sorting_mse"
    }

    fn prepare_eval_scratch(&self, n_rows: usize, scratch: &mut EvalScratch) {
        let _ = scratch.ensure_order_len(n_rows);
        let _ = scratch.ensure_f64_len(n_rows);
    }

    fn validate_targets(&self, eval: &EvalTargets<'_>, n_rows: usize) -> Result<()> {
        if eval.targets.len() != n_rows {
            return Err(ArborError::ShapeMismatch {
                context: "RankWeightedSortingMetric::targets",
                expected: n_rows,
                actual: eval.targets.len(),
            });
        }
        if let Some(ri) = eval.row_indices {
            if ri.len() != n_rows {
                return Err(ArborError::ShapeMismatch {
                    context: "RankWeightedSortingMetric::row_indices",
                    expected: n_rows,
                    actual: ri.len(),
                });
            }
            for &r in ri {
                if (r as usize) >= self.aux_scale_by_orig_row.len() {
                    return Err(ArborError::InvalidData {
                        context: "RankWeightedSortingMetric::row_indices",
                        reason: format!("orig row {r} out of bounds"),
                    });
                }
            }
        }
        Ok(())
    }

    fn evaluate(
        &self,
        raw_scores: &[f64],
        eval: &EvalTargets<'_>,
        pool: &ThreadPool,
    ) -> Result<f64> {
        let mut scratch = EvalScratch::new();
        self.prepare_eval_scratch(raw_scores.len(), &mut scratch);
        self.evaluate_with_eval_scratch(raw_scores, eval, &mut scratch, pool)
    }

    fn evaluate_with_eval_scratch(
        &self,
        raw_scores: &[f64],
        eval: &EvalTargets<'_>,
        scratch: &mut EvalScratch,
        _pool: &ThreadPool,
    ) -> Result<f64> {
        let n = raw_scores.len();
        let order = scratch.ensure_order_len(n);
        for (i, slot) in order.iter_mut().enumerate() {
            *slot = i as u32;
        }
        order.sort_unstable_by(|&a, &b| {
            raw_scores[a as usize]
                .total_cmp(&raw_scores[b as usize])
                .then_with(|| a.cmp(&b))
        });
        let inv_n = 1.0 / (n.max(1) as f64);
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for (rank, &local_u32) in order.iter().enumerate() {
            let i = local_u32 as usize;
            let orig_r = eval.row_indices.map_or(i, |ri| ri[i] as usize);
            let w = (0.5 + (rank as f64) * inv_n) * self.aux_scale_by_orig_row[orig_r];
            let diff = raw_scores[i] - eval.targets.get_f64(i).unwrap();
            num += w * diff * diff;
            den += w;
        }
        Ok(num / den.max(1e-12))
    }
}

fn custom_objective_fail_closed_eval_guard_zero_alloc_and_fit_continue() {
    let ds = build_mixed_dataset(220, 0xC2B_0004);
    let view = RowMajorView::try_new(&ds.x_f32, ds.n_rows, ds.n_cols).unwrap();
    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(4).unwrap();
    // Synchronize newly spawned worker threads past runtime TLS startup before zero-alloc checks.
    pool4.broadcast(|_, _| {});
    let det = DeterminismConfig {
        seed: 5555,
        deterministic: true,
        deterministic_row_block_size: 64,
    };
    let (qds, mappers) = QuantizedDataset::from_row_major_f32(
        view,
        &ds.kinds,
        &arborsum_core::BinningConfig::default(),
        &det,
        &pool4,
    )
    .unwrap();

    let aux_scale: Vec<f64> = (0..ds.n_rows)
        .map(|r| 0.5 + ((r * 7) % 11) as f64 * 0.15)
        .collect();
    let custom_obj = RankWeightedSortingObjective {
        aux_scale_by_orig_row: aux_scale.clone(),
    };
    let custom_metric = RankWeightedSortingMetric {
        aux_scale_by_orig_row: aux_scale,
    };

    let tr_rows: Vec<u32> = (0..150u32).rev().collect();
    let va_rows: Vec<u32> = (150..220u32).rev().collect();
    let y_tr = gather_f32(&ds.y_reg, &tr_rows);
    let y_va = gather_f32(&ds.y_reg, &va_rows);

    let cfg = BoostingConfig::l2()
        .with_n_estimators(10)
        .with_learning_rate(0.1)
        .with_leaf_wise(8, Some(4))
        .with_min_child_samples(4)
        .with_seed(5555)
        .with_deterministic(true)
        .with_threads(4);
    let booster = GbdtBooster::new(cfg.clone()).unwrap();

    // 1. Fail-closed guard (#19): `custom_objective` + `EvalSet` WITHOUT explicit `.with_metric()`
    //    MUST fail closed on BOTH `fit_quantized*` AND `fit_block*` (never silently fall back to Rmse/L2)!
    assert!(matches!(
        booster.fit_quantized_with_pool(
            &qds,
            &mappers,
            &y_tr,
            FitOptions::new()
                .with_custom_objective(&custom_obj)
                .with_train_rows(&tr_rows)
                .with_eval_set(EvalSet::from_quantized_subset(&qds, &va_rows, &y_va)),
            &pool4,
        ),
        Err(ArborError::InvalidConfig {
            field: "eval_set.metric",
            ..
        })
    ));
    assert!(matches!(
        booster.fit_block_with_pool(
            RowBlockView::from(view),
            &ds.y_reg,
            FitOptions::new()
                .with_custom_objective(&custom_obj)
                .with_feature_kinds(&ds.kinds)
                .with_eval_set(EvalSet::from_row_major_f32(view, &ds.y_reg)),
            &pool4,
        ),
        Err(ArborError::InvalidConfig {
            field: "eval_set.metric",
            ..
        })
    ));

    // Incompatible explicit metric (`num_outputs` mismatch: 1 vs 4; `target_cols` mismatch: MultiRMSE vs MultiPinball)
    let mc_metric = MulticlassLogLoss::new(4).unwrap();
    assert!(matches!(
        booster.fit_quantized_with_pool(
            &qds,
            &mappers,
            &y_tr,
            FitOptions::new()
                .with_custom_objective(&custom_obj)
                .with_train_rows(&tr_rows)
                .with_eval_set(
                    EvalSet::from_quantized_subset(&qds, &va_rows, &y_va).with_metric(&mc_metric)
                ),
            &pool4,
        ),
        Err(ArborError::InvalidConfig {
            field: "eval_set.metric",
            ..
        })
    ));
    let mp_metric = MultiPinball::new(vec![0.1, 0.5, 0.9]).unwrap();
    let m3_booster = GbdtBooster::new(
        BoostingConfig::multi_rmse(3)
            .with_n_estimators(2)
            .with_min_child_samples(4)
            .with_threads(1),
    )
    .unwrap();
    assert!(matches!(
        m3_booster.fit_quantized_f64_with_options(
            &qds,
            &mappers,
            &ds.y_multi3,
            FitOptions::new().with_eval_set(
                EvalSet::from_quantized_f64(&qds, &ds.y_multi3).with_metric(&mp_metric)
            ),
        ),
        Err(ArborError::InvalidConfig {
            field: "eval_set.metric",
            ..
        })
    ));
    // Explicit compatible built-in metric (`Rmse`) is allowed when explicitly requested.
    let ok_explicit = booster.fit_quantized_with_pool(
        &qds,
        &mappers,
        &y_tr,
        FitOptions::new()
            .with_custom_objective(&custom_obj)
            .with_train_rows(&tr_rows)
            .with_eval_set(
                EvalSet::from_quantized_subset(&qds, &va_rows, &y_va).with_metric(&Rmse),
            ),
        &pool1,
    );
    assert!(ok_explicit.is_ok());

    // 2. End-to-end stateful sorting custom Objective + custom Metric:
    //    `0`-ULP `1T == 4T` AND `50 + 50 == 100` `fit_continue` exact parity!
    let mut cfg100 = cfg.clone();
    cfg100.n_estimators = 100;
    cfg100.determinism.deterministic_row_block_size = 64;
    let mut cfg50 = cfg100.clone();
    cfg50.n_estimators = 50;

    let opts = FitOptions::new()
        .with_custom_objective(&custom_obj)
        .with_train_rows(&tr_rows)
        .with_eval_set(
            EvalSet::from_quantized_subset(&qds, &va_rows, &y_va).with_metric(&custom_metric),
        );

    let b100 = GbdtBooster::new(cfg100).unwrap();
    let b50 = GbdtBooster::new(cfg50).unwrap();

    let m100_1t = b100
        .fit_quantized_with_pool(&qds, &mappers, &y_tr, opts, &pool1)
        .unwrap();
    let m100_4t = b100
        .fit_quantized_with_pool(&qds, &mappers, &y_tr, opts, &pool4)
        .unwrap();
    assert_models_bit_exact(&m100_1t, &m100_4t, "custom stateful sorting 1T==4T");

    let m50 = b50
        .fit_quantized_with_pool(&qds, &mappers, &y_tr, opts, &pool4)
        .unwrap();
    let m50_50 = b50
        .fit_continue_targets_with_pool(
            &m50,
            &qds,
            &mappers,
            arborsum_core::FloatSlice::F32(&y_tr),
            50,
            opts,
            &pool4,
        )
        .unwrap();
    assert_models_bit_exact(&m100_4t, &m50_50, "custom stateful sorting 50+50==100");
    assert_eq!(m50_50.eval_metrics().len(), 100);
    assert_eq!(
        m50_50.eval_metrics()[0].metric_name,
        "rank_weighted_sorting_mse"
    );

    // 3. `CountingAllocator == (0, 0)` across boosting rounds in workspace hot loop with
    //    stateful sorting custom Objective (`ObjectiveScratch`) + custom Metric (`EvalScratch`)!
    let mut ws =
        GbdtWorkspace::try_new_for_objective(&cfg, &custom_obj, &qds, &mappers, &pool1).unwrap();
    let mut tree_buf = ws.allocate_tree_buffer();
    let tt = TrainingTargets::new(&ds.y_reg);
    let base = ws
        .init_scores_with_objective(&custom_obj, &tt, None, &pool1)
        .unwrap();
    let mut val_scores = vec![base[0]; ds.n_rows];
    let eval_targets = EvalTargets::new(&ds.y_reg);
    let mut eval_scratch = EvalScratch::new();
    custom_metric.prepare_eval_scratch(ds.n_rows, &mut eval_scratch);

    // Warm up round 0 outside counting window, then assert (0, 0) across rounds 1..10.
    ws.prepare_iteration_gradients_with_objective(0, &custom_obj, &tt, &pool1)
        .unwrap();
    ws.build_next_tree_with_objective_into_buffer(
        0,
        0,
        &custom_obj,
        &qds,
        &mappers,
        &tt,
        &pool1,
        &mut tree_buf,
    )
    .unwrap();
    ws.update_quantized_scores_for_last_tree(&qds, 0, &mut val_scores, &pool1)
        .unwrap();
    let _ = custom_metric
        .evaluate_with_eval_scratch(&val_scores, &eval_targets, &mut eval_scratch, &pool1)
        .unwrap();

    ALLOC_CALLS.store(0, Ordering::SeqCst);
    REALLOC_CALLS.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);
    for it in 1..10 {
        ws.prepare_iteration_gradients_with_objective(it, &custom_obj, &tt, &pool1)
            .unwrap();
        ws.build_next_tree_with_objective_into_buffer(
            it,
            0,
            &custom_obj,
            &qds,
            &mappers,
            &tt,
            &pool1,
            &mut tree_buf,
        )
        .unwrap();
        ws.update_quantized_scores_for_last_tree(&qds, 0, &mut val_scores, &pool1)
            .unwrap();
        let score = custom_metric
            .evaluate_with_eval_scratch(&val_scores, &eval_targets, &mut eval_scratch, &pool1)
            .unwrap();
        assert!(score.is_finite());
    }
    TRACKING.store(false, Ordering::SeqCst);
    assert_eq!(
        (
            ALLOC_CALLS.load(Ordering::SeqCst),
            REALLOC_CALLS.load(Ordering::SeqCst)
        ),
        (0, 0),
        "expected ZERO heap allocations across boosting rounds with stateful sorting Objective + Metric"
    );
}

// ============================================================================
// 5. GBDT `.arbor` v3 & JSON v3 Codecs + v1/v2 Backward-Compat + Interop
// ============================================================================

fn gbdt_v3_codecs_roundtrip_v1_v2_backward_compat_and_interop() {
    assert_eq!(GBDT_SECTION_VERSION, 3);
    assert_eq!(GBDT_MODEL_JSON_VERSION, 3);

    let ds = build_mixed_dataset(180, 0xC2B_0005);
    let view_f32 = RowMajorView::try_new(&ds.x_f32, ds.n_rows, ds.n_cols).unwrap();
    let view_f64 = RowMajorView::try_new(&ds.x_f64, ds.n_rows, ds.n_cols).unwrap();

    // 1. Round-trip every v0.3 objective & tree storage via `.arbor` v3 and JSON v3 (`0` ULP).
    let cases_f32: Vec<(&str, BoostingConfig, &[f32])> = vec![
        (
            "ObliviousScalarGamma",
            BoostingConfig::gamma()
                .with_n_estimators(6)
                .with_oblivious(4)
                .with_min_child_samples(4)
                .with_seed(0xCAFE_0001)
                .with_deterministic(true)
                .with_threads(2),
            &ds.y_pos,
        ),
        (
            "FlatScalarGamma",
            BoostingConfig::gamma()
                .with_n_estimators(6)
                .with_leaf_wise(8, Some(4))
                .with_min_child_samples(4)
                .with_seed(0xCAFE_0002)
                .with_deterministic(true)
                .with_threads(2),
            &ds.y_pos,
        ),
        (
            "ObliviousVecMulticlass",
            BoostingConfig::multiclass(4)
                .with_n_estimators(6)
                .with_oblivious(4)
                .with_multi_output_strategy(MultiOutputStrategy::VectorLeaf)
                .with_min_child_samples(4)
                .with_seed(0xCAFE_0003)
                .with_deterministic(true)
                .with_threads(2),
            &ds.y_mc4,
        ),
        (
            "ObliviousVecMultiQuantile",
            BoostingConfig::multi_quantile(vec![0.1, 0.5, 0.9])
                .with_n_estimators(6)
                .with_oblivious(3)
                .with_multi_output_strategy(MultiOutputStrategy::VectorLeaf)
                .with_min_child_samples(4)
                .with_seed(0xCAFE_0004)
                .with_deterministic(true)
                .with_threads(2),
            &ds.y_reg,
        ),
        (
            "ObliviousVecNormalNLL",
            BoostingConfig::normal_nll()
                .with_n_estimators(6)
                .with_oblivious(3)
                .with_multi_output_strategy(MultiOutputStrategy::VectorLeaf)
                .with_min_child_samples(5)
                .with_seed(0xCAFE_0005)
                .with_deterministic(true)
                .with_threads(2),
            &ds.y_reg,
        ),
        (
            "FlatVecMulticlass",
            BoostingConfig::multiclass(4)
                .with_n_estimators(6)
                .with_depth_wise(3, Some(8))
                .with_multi_output_strategy(MultiOutputStrategy::VectorLeaf)
                .with_min_child_samples(4)
                .with_seed(0xCAFE_0006)
                .with_deterministic(true)
                .with_threads(2),
            &ds.y_mc4,
        ),
        (
            "FlatVecMultiQuantile",
            BoostingConfig::multi_quantile(vec![0.2, 0.8])
                .with_n_estimators(6)
                .with_leaf_wise(7, Some(3))
                .with_multi_output_strategy(MultiOutputStrategy::VectorLeaf)
                .with_min_child_samples(4)
                .with_seed(0xCAFE_0007)
                .with_deterministic(true)
                .with_threads(2),
            &ds.y_reg,
        ),
        (
            "FlatVecNormalNLL",
            BoostingConfig::normal_nll()
                .with_n_estimators(6)
                .with_leaf_wise(7, Some(3))
                .with_multi_output_strategy(MultiOutputStrategy::VectorLeaf)
                .with_min_child_samples(5)
                .with_seed(0xCAFE_0008)
                .with_deterministic(true)
                .with_threads(2),
            &ds.y_reg,
        ),
    ];

    for (label, cfg, y) in cases_f32 {
        let model = GbdtBooster::new(cfg)
            .unwrap()
            .fit_row_major_f32_with_options(
                view_f32,
                y,
                FitOptions::new()
                    .with_feature_kinds(&ds.kinds)
                    .with_eval_set(EvalSet::from_row_major_f32(view_f32, y)),
            )
            .unwrap();

        let bin = model.to_arbor_bytes();
        let dec_bin = GbdtModel::from_arbor_bytes(&bin).unwrap();
        assert_models_bit_exact(&model, &dec_bin, &format!("{label} arbor v3"));

        // Pure `TreeEnsemble::from_arbor_bytes` must cleanly load the ensemble section.
        let ens_only = TreeEnsemble::from_arbor_bytes(&bin).unwrap();
        assert_eq!(&ens_only, model.ensemble());

        let js = model.to_json_string().unwrap();
        let dec_js = GbdtModel::from_json_str(&js).unwrap();
        assert_models_bit_exact(&model, &dec_js, &format!("{label} json v3"));

        let p_orig = model.predict_row_major_f32(view_f32).unwrap();
        let p_bin = dec_bin.predict_row_major_f32(view_f32).unwrap();
        let p_js = dec_js.predict_row_major_f32(view_f32).unwrap();
        assert_f64_bits_eq(&format!("{label} bin pred"), &p_orig, &p_bin);
        assert_f64_bits_eq(&format!("{label} json pred"), &p_orig, &p_js);

        // Interop checks:
        // - Vector-leaf ensembles MUST fail closed on LightGBM/XGBoost export.
        // - Scalar ObliviousTree MUST export losslessly to LightGBM (`0`-ULP) and XGBoost!
        if model.leaf_vector_dim() >= 2 {
            assert!(
                matches!(
                    model.to_lightgbm_text(),
                    Err(ArborError::InvalidData { .. })
                ),
                "{label}: expected vector-leaf LightGBM export to fail closed"
            );
            assert!(
                matches!(model.to_xgboost_json(), Err(ArborError::InvalidData { .. })),
                "{label}: expected vector-leaf XGBoost export to fail closed"
            );
        } else if model.ensemble().oblivious_trees().is_some() {
            let lgb_txt = model.to_lightgbm_text().unwrap();
            let lgb_ens = TreeEnsemble::from_lightgbm_text(&lgb_txt).unwrap();
            let p_orig_f64 = model.predict_row_major_f64(view_f64).unwrap();
            let p_lgb_f64 = lgb_ens
                .predict_block(
                    RowBlockView::from(view_f64),
                    false,
                    &ThreadPool::new(1).unwrap(),
                )
                .unwrap();
            assert_f64_bits_eq(
                &format!("{label} LightGBM oblivious 0-ULP"),
                &p_orig_f64,
                &p_lgb_f64,
            );

            let xgb_js = model.to_xgboost_json().unwrap();
            let xgb_ens = TreeEnsemble::from_xgboost_json(&xgb_js).unwrap();
            let p_xgb = xgb_ens
                .predict_block(
                    RowBlockView::from(view_f32),
                    false,
                    &ThreadPool::new(1).unwrap(),
                )
                .unwrap();
            let max_diff = p_orig
                .iter()
                .zip(p_xgb.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_diff <= 1e-4,
                "{label}: XGBoost scalar oblivious export max_diff={max_diff:e}"
            );
        }
    }

    // MultiRMSE (both Oblivious VectorLeaf & FlatTree VectorLeaf) round-trips!
    for (label, policy) in [
        (
            "ObliviousVecMultiRMSE",
            TreeGrowthPolicy::Oblivious { depth: 3 },
        ),
        (
            "FlatVecMultiRMSE",
            TreeGrowthPolicy::LeafWise {
                num_leaves: 7,
                max_depth: Some(3),
            },
        ),
    ] {
        let mut cfg = BoostingConfig::multi_rmse(3)
            .with_n_estimators(6)
            .with_multi_output_strategy(MultiOutputStrategy::VectorLeaf)
            .with_min_child_samples(4)
            .with_seed(0xCAFE_0010)
            .with_deterministic(true)
            .with_threads(2);
        cfg.growth.policy = policy;

        let model = GbdtBooster::new(cfg)
            .unwrap()
            .fit_row_major_f64_with_options(
                view_f64,
                &ds.y_multi3,
                FitOptions::new()
                    .with_feature_kinds(&ds.kinds)
                    .with_eval_set(EvalSet::from_row_major_f64(view_f64, &ds.y_multi3)),
            )
            .unwrap();
        let bin = model.to_arbor_bytes();
        let dec_bin = GbdtModel::from_arbor_bytes(&bin).unwrap();
        assert_models_bit_exact(&model, &dec_bin, &format!("{label} arbor v3"));

        let js = model.to_json_string().unwrap();
        let dec_js = GbdtModel::from_json_str(&js).unwrap();
        assert_models_bit_exact(&model, &dec_js, &format!("{label} json v3"));

        let p_orig = model.predict_row_major_f64(view_f64).unwrap();
        let p_bin = dec_bin.predict_row_major_f64(view_f64).unwrap();
        let p_js = dec_js.predict_row_major_f64(view_f64).unwrap();
        assert_f64_bits_eq(&format!("{label} bin pred"), &p_orig, &p_bin);
        assert_f64_bits_eq(&format!("{label} json pred"), &p_orig, &p_js);
        assert!(matches!(
            model.to_lightgbm_text(),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            model.to_xgboost_json(),
            Err(ArborError::InvalidData { .. })
        ));
    }

    // 2. Genuine v1 and v2 backward-compatible decode (both JSON and `.arbor` binary, `0`-ULP).
    let legacy_model = GbdtBooster::new(
        BoostingConfig::l2()
            .with_n_estimators(5)
            .with_learning_rate(0.15)
            .with_leaf_wise(6, Some(3))
            .with_min_child_samples(4)
            .with_seed(42)
            .with_deterministic(true)
            .with_threads(1),
    )
    .unwrap()
    .fit_row_major_f64(view_f64, &ds.y_reg_f64)
    .unwrap();

    // Synthesize a legacy v1 JSON payload (both outer GbdtModel v1 AND embedded TreeEnsemble v1!)
    // and a legacy v2 JSON payload, verifying exact 0-ULP decode!
    let v3_json = legacy_model.to_json_string().unwrap();
    let v2_json = v3_json
        .replacen("\"version\":3,", "\"version\":2,", 1)
        .replace(",\"multi_output_strategy\":\"separate_trees\"", "");
    let dec_v2_json = GbdtModel::from_json_str(&v2_json).unwrap();
    assert_models_bit_exact(&legacy_model, &dec_v2_json, "legacy JSON v2 decode");

    let v1_json = v2_json
        .replacen("\"version\":2,", "\"version\":1,", 1)
        .replace(",\"boosting\":{\"kind\":\"gbdt\"}", "")
        .replace(",\"grad_hess_precision\":\"f32\"", "")
        .replace(
            "\"format\":\"arborsum.tree_ensemble.v3\",\"version\":3,\"tree_type\":\"flat\",",
            "\"format\":\"arborsum.tree_ensemble.v1\",\"version\":1,",
        )
        .replace(",\"leaf_vector_dim\":1,", ",")
        .replace(",\"leaf_values\":null", "");
    let dec_v1_json = GbdtModel::from_json_str(&v1_json).unwrap();
    assert_models_bit_exact(&legacy_model, &dec_v1_json, "legacy JSON v1 decode");

    // Synthesize genuine v2 and v1 binary Section 3 payloads from the v3 `.arbor` payload.
    let v3_bin = legacy_model.to_arbor_bytes();
    let (_ens_v3, sec3_v3_opt) = decode_arbor_with_gbdt_section(&v3_bin).unwrap();
    let sec3_v3 = sec3_v3_opt.expect("Section 3 GBDT payload");
    assert_eq!(u16::from_le_bytes([sec3_v3[0], sec3_v3[1]]), 3);

    // Find the exact end of `BoostingConfig` in `sec3_v3` by matching `mappers.len() == n_cols`
    // (for this simple L2 default config:
    //  sec_version(2) + obj(1) + n_est(4) + lr/sub/csbt/csbn(32) + binning(31) +
    //  growth(30) + reg(53) + par(10) + det(17) + goss(1) + mc(1) + ic(1) + es(1)
    //  + boosting(1) + prec(1) + mos(1) = 187 bytes).
    let cfg_end = 187usize;
    assert_eq!(
        u32::from_le_bytes(sec3_v3[cfg_end..cfg_end + 4].try_into().unwrap()) as usize,
        ds.n_cols
    );

    // Genuine v2 Section 3: version=2, strip trailing `multi_output_strategy` byte at `cfg_end - 1`.
    let mut sec3_v2 = BinaryWriter::new();
    sec3_v2.write_u16(2);
    sec3_v2.write_bytes(&sec3_v3[2..cfg_end - 1]);
    sec3_v2.write_bytes(&sec3_v3[cfg_end..]);
    let v2_arbor =
        encode_arbor_with_gbdt_section(legacy_model.ensemble(), Some(sec3_v2.as_slice()));
    let dec_v2_bin = GbdtModel::from_arbor_bytes(&v2_arbor).unwrap();
    assert_models_bit_exact(&legacy_model, &dec_v2_bin, "legacy binary v2 decode");

    // Genuine v1 Section 3: version=1, strip trailing 3 bytes (`boosting` + `prec` + `mos`).
    let mut sec3_v1 = BinaryWriter::new();
    sec3_v1.write_u16(1);
    sec3_v1.write_bytes(&sec3_v3[2..cfg_end - 3]);
    sec3_v1.write_bytes(&sec3_v3[cfg_end..]);
    let v1_arbor =
        encode_arbor_with_gbdt_section(legacy_model.ensemble(), Some(sec3_v1.as_slice()));
    let dec_v1_bin = GbdtModel::from_arbor_bytes(&v1_arbor).unwrap();
    assert_models_bit_exact(&legacy_model, &dec_v1_bin, "legacy binary v1 decode");
}

/// Single #[test] entry point in this #[global_allocator] binary so libtest never
/// spawns or tears down concurrent test-runner threads while CountingAllocator is tracking.
#[test]
fn v03_substrate_continuation_and_zero_alloc_suite() {
    train_rows_and_quantized_subset_match_slice_rows_0_ulp_and_fail_closed();
    fit_continue_50_plus_50_equals_100_0_ulp_across_all_modes_and_fail_closed();
    gbdt_model_leaf_matrix_and_range_predict_oracles_and_zero_alloc();
    custom_objective_fail_closed_eval_guard_zero_alloc_and_fit_continue();
    gbdt_v3_codecs_roundtrip_v1_v2_backward_compat_and_interop();
}
