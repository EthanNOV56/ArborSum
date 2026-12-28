//! Comprehensive verification suite for:
//! - #4 (Forest): Native `f64` targets, `sample_weight`, and `GradHessPrecision::F64`
//!   (+1e13 offset invariance, 1e-9 & 1e-50 micro-scale equivariance, 1e12 / 1e40 / 1e308 weights,
//!   integer-weight == row-replicated equivalence, 0-ULP 1T == 4T determinism).
//! - #17 (Forest): Pool-free sequential prediction (`*_seq_into`) 0-ULP parity across all 7 fitted
//!   models and all 7 input layouts.
//! - #18 (All 7 items):
//!   1. `max_depth = Some(0..=64)` across CART / RF / ET / IsolationForest (rejecting `Some(65)`).
//!   2. `!bootstrap` OOB when `max_samples < n_rows`, plus `NaN` for 0-OOB rows/scores (not `Err`).
//!   3. Single-class binary folds + opt-in `soft_binary_targets`.
//!   4. `ClassificationCriterion::EntropyLn` exact `ln 2` scaling vs base-2 `Entropy`.
//!   5. Opt-in `zero_gain_balanced_tiebreak` on 2D XOR and constant-node guards.
//!   6. Subtraction-free Huygens `node_impurities()` & `tree_node_impurities(t)` across all 6
//!      supervised models at +1e13 offset and 1e-9 micro-scale.
//!   7. `fit_block_with_pool`, `fit_quantized_with_pool`, and `into_ensemble` across all 7 families.

use arborsum_core::tree::LGB_ZERO_AS_MISSING_THRESHOLD;
use arborsum_core::{
    ArborError, BinningConfig, ColMajorView, CsrView, DeterminismConfig, FeatureKind, FloatSlice,
    GradHessPrecision, QuantizedDataset, RowBlockView, RowMajorView, ThreadPool, TreeEnsemble,
};
use arborsum_forest::{
    CartClassifier, CartConfig, CartRegressor, ClassificationCriterion, ExtraTreesClassifier,
    ExtraTreesConfig, ExtraTreesRegressor, ForestFitOptions, IsolationForest,
    IsolationForestConfig, KernelWeightsWorkspace, MaxFeatures, RandomForestClassifier,
    RandomForestConfig, RandomForestRegressor, SparseKernelWeights, SplitStrategy, SubsampleSpec,
    binary_entropy_ln_split_gain, binary_entropy_split_gain, binary_weighted_entropy,
    binary_weighted_entropy_ln, multiclass_entropy_ln_split_gain, multiclass_entropy_split_gain,
    multiclass_weighted_entropy, multiclass_weighted_entropy_ln,
};

#[allow(unsafe_code)]
mod counting_alloc {
    use core::alloc::{GlobalAlloc, Layout};
    use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::alloc::System;

    pub(super) struct CountingAllocator;

    static TRACKING: AtomicBool = AtomicBool::new(false);
    static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
    static REALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);

    // SAFETY: Delegates directly to `std::alloc::System` with identical arguments after updating
    // lock-free atomic allocation counters.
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

    pub(super) fn reset_and_start() {
        ALLOC_CALLS.store(0, Ordering::SeqCst);
        REALLOC_CALLS.store(0, Ordering::SeqCst);
        TRACKING.store(true, Ordering::SeqCst);
    }

    pub(super) fn stop_and_read() -> (usize, usize) {
        TRACKING.store(false, Ordering::SeqCst);
        (
            ALLOC_CALLS.load(Ordering::SeqCst),
            REALLOC_CALLS.load(Ordering::SeqCst),
        )
    }
}

fn lcg_next(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let bits = (*state >> 11) as f64 / ((1u64 << 53) as f64);
    bits * 2.0 - 1.0
}

fn make_reg_data_f64(n_rows: usize, n_cols: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
    let mut rng = seed;
    let mut x = vec![0.0_f64; n_rows * n_cols];
    let mut y = vec![0.0_f64; n_rows];
    for r in 0..n_rows {
        for c in 0..n_cols {
            x[r * n_cols + c] = lcg_next(&mut rng);
        }
        let x0 = x[r * n_cols];
        let x1 = x[r * n_cols + 1 % n_cols];
        let x2 = x[r * n_cols + 2 % n_cols];
        let noise = 0.05 * lcg_next(&mut rng);
        y[r] = 3.25 * x0 - 1.75 * x1 + 0.9 * (x0 * x2) + noise;
    }
    (x, y)
}

fn make_clf_data_f64(
    n_rows: usize,
    n_cols: usize,
    n_classes: usize,
    seed: u64,
) -> (Vec<f64>, Vec<f64>) {
    let mut rng = seed;
    let mut x = vec![0.0_f64; n_rows * n_cols];
    let mut y = vec![0.0_f64; n_rows];
    for r in 0..n_rows {
        for c in 0..n_cols {
            x[r * n_cols + c] = lcg_next(&mut rng);
        }
        let s = 1.8 * x[r * n_cols] - 1.2 * x[r * n_cols + 1 % n_cols];
        let cls = if n_classes == 2 {
            usize::from(s > 0.0)
        } else if s < -0.5 {
            0
        } else if s < 0.25 {
            1
        } else if s < 0.9 || n_classes == 3 {
            2
        } else {
            3
        };
        y[r] = cls as f64;
    }
    (x, y)
}

fn row_major_to_col_major<T: Copy>(src: &[T], n_rows: usize, n_cols: usize) -> Vec<T> {
    let mut dst = Vec::with_capacity(src.len());
    for c in 0..n_cols {
        for r in 0..n_rows {
            dst.push(src[r * n_cols + c]);
        }
    }
    dst
}

fn row_major_to_strided_col_major<T: Copy + Default>(
    src: &[T],
    n_rows: usize,
    n_cols: usize,
    pad: usize,
) -> (Vec<T>, usize) {
    let stride = n_rows + pad;
    let mut dst = vec![T::default(); stride * n_cols];
    for c in 0..n_cols {
        for r in 0..n_rows {
            dst[c * stride + r] = src[r * n_cols + c];
        }
    }
    (dst, stride)
}

fn row_major_to_csr<T: Copy + PartialEq + Default>(
    src: &[T],
    n_rows: usize,
    n_cols: usize,
) -> (Vec<usize>, Vec<u32>, Vec<T>) {
    let zero = T::default();
    let mut indptr = Vec::with_capacity(n_rows + 1);
    let mut indices = Vec::new();
    let mut values = Vec::new();
    indptr.push(0);
    for r in 0..n_rows {
        for c in 0..n_cols {
            let v = src[r * n_cols + c];
            if v != zero {
                indices.push(c as u32);
                values.push(v);
            }
        }
        indptr.push(indices.len());
    }
    (indptr, indices, values)
}

fn assert_bits_eq(a: &[f64], b: &[f64], ctx: &str) {
    assert_eq!(a.len(), b.len(), "{ctx}: length mismatch");
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{ctx}: mismatch at {i}: left={x:?} ({:#x}) right={y:?} ({:#x})",
            x.to_bits(),
            y.to_bits()
        );
    }
}

fn verify_huygens_split_gains(
    ensemble: &arborsum_core::TreeEnsemble,
    flat_impurities: &[f64],
    num_classes: usize,
    tol: f64,
    ctx: &str,
) {
    let stride = if num_classes > 2 { num_classes } else { 1 };
    let n_logical_trees = ensemble.num_trees() / stride;
    let mut offset = 0usize;
    for t_idx in 0..n_logical_trees {
        let tree = &ensemble.flat_trees().unwrap()[t_idx * stride];
        let nodes = tree.nodes();
        let stats = tree.stats().unwrap();
        let n_nodes = nodes.len();
        let imp = &flat_impurities[offset..offset + n_nodes];
        offset += n_nodes;
        assert_eq!(stats.len(), n_nodes, "{ctx} tree {t_idx}: stats count");
        let w_root = stats[0].sum_hess;
        for (nid, &node_imp) in imp.iter().enumerate() {
            assert!(
                node_imp.is_finite() && node_imp >= -1e-12,
                "{ctx} tree {t_idx} node {nid}: invalid impurity {node_imp}"
            );
            if !nodes[nid].is_leaf() {
                let left = nodes[nid].left_child as usize;
                let right = nodes[nid].right_child_or_leaf_id as usize;
                let w_p = stats[nid].sum_hess;
                let w_l = stats[left].sum_hess;
                let w_r = stats[right].sum_hess;
                let lhs = (w_p * node_imp - w_l * imp[left] - w_r * imp[right]) / w_root;
                let rhs = stats[nid].split_gain;
                let scale = rhs.abs().max(lhs.abs()).max(1.0);
                assert!(
                    (lhs - rhs).abs() <= tol * scale,
                    "{ctx} tree {t_idx} node {nid}: Huygens mismatch lhs={lhs:.16e} rhs={rhs:.16e} diff={:.3e}",
                    (lhs - rhs).abs()
                );
            }
        }
    }
    assert_eq!(offset, flat_impurities.len(), "{ctx}: total impurity len");
}

// =========================================================================
// #4 (Forest): Native f64 targets, weights, precision, invariance & determinism
// =========================================================================

fn f64_offset_1e13_invariance_cart_and_rf_with_oob() {
    const N: usize = 4096;
    const COLS: usize = 6;
    let (x, y_raw) = make_reg_data_f64(N, COLS, 0x4401);
    // Round y_base to exact 0.25-grid values so `y_base + 1e13` introduces zero IEEE-754
    // input quantization noise (ULP at 1e13 is 2^-9 < 0.25), isolating ArborSum's exact
    // cancellation immunity across CART, RF, OOB R^2, and Huygens node impurities.
    let y_base: Vec<f64> = y_raw.iter().map(|&v| (v * 4.0).round() * 0.25).collect();
    let offset = 1.0e13_f64;
    let y_shift: Vec<f64> = y_base.iter().map(|&v| v + offset).collect();
    let view = RowMajorView::try_new(&x, N, COLS).unwrap();

    // CART
    let cart_cfg = CartConfig::default()
        .with_max_depth(6)
        .with_min_samples_leaf(8)
        .with_grad_hess_precision(GradHessPrecision::F64)
        .with_threads(2)
        .with_seed(17);
    let c_base = CartRegressor::new(cart_cfg)
        .unwrap()
        .fit_row_major_f64(view, &y_base)
        .unwrap();
    let c_shift = CartRegressor::new(cart_cfg)
        .unwrap()
        .fit_row_major_f64(view, &y_shift)
        .unwrap();

    let t_base = &c_base.ensemble().flat_trees().unwrap()[0];
    let t_shift = &c_shift.ensemble().flat_trees().unwrap()[0];
    assert_eq!(t_base.nodes().len(), t_shift.nodes().len());
    for (nb, ns) in t_base.nodes().iter().zip(t_shift.nodes().iter()) {
        assert_eq!(nb.is_leaf(), ns.is_leaf());
        if !nb.is_leaf() {
            assert_eq!(nb.feature, ns.feature);
            assert_eq!(
                nb.threshold_or_value.to_bits(),
                ns.threshold_or_value.to_bits()
            );
        }
    }
    let p_base = c_base.predict_row_major_f64(view).unwrap();
    let p_shift = c_shift.predict_row_major_f64(view).unwrap();
    for (i, (&pb, &ps)) in p_base.iter().zip(p_shift.iter()).enumerate() {
        assert!(
            (ps - (pb + offset)).abs() <= 1e-2,
            "CART +1e13 row {i}: pb={pb} ps={ps} err={}",
            (ps - (pb + offset)).abs()
        );
    }

    // Random Forest with OOB R^2
    let rf_cfg = RandomForestConfig::default()
        .with_n_trees(16)
        .with_max_depth(6)
        .with_min_samples_leaf(8)
        .with_max_features(MaxFeatures::All)
        .with_oob_score(true)
        .with_grad_hess_precision(GradHessPrecision::F64)
        .with_threads(4)
        .with_seed(99);
    let rf_base = RandomForestRegressor::new(rf_cfg)
        .unwrap()
        .fit_row_major_f64(view, &y_base)
        .unwrap();
    let rf_shift = RandomForestRegressor::new(rf_cfg)
        .unwrap()
        .fit_row_major_f64(view, &y_shift)
        .unwrap();

    for (tb, ts) in rf_base
        .ensemble()
        .flat_trees()
        .unwrap()
        .iter()
        .zip(rf_shift.ensemble().flat_trees().unwrap().iter())
    {
        assert_eq!(tb.nodes().len(), ts.nodes().len());
        for (nb, ns) in tb.nodes().iter().zip(ts.nodes().iter()) {
            assert_eq!(nb.is_leaf(), ns.is_leaf());
            if !nb.is_leaf() {
                assert_eq!(nb.feature, ns.feature);
                assert_eq!(
                    nb.threshold_or_value.to_bits(),
                    ns.threshold_or_value.to_bits()
                );
            }
        }
    }

    let r2_base = rf_base.oob_score().unwrap();
    let r2_shift = rf_shift.oob_score().unwrap();
    assert!(r2_base.is_finite() && r2_base > 0.5);
    assert!(
        (r2_shift - r2_base).abs() < 1e-9,
        "RF +1e13 OOB R^2 drift: base={r2_base:.15} shift={r2_shift:.15}"
    );
    let rf_p_base = rf_base.predict_row_major_f64(view).unwrap();
    let rf_p_shift = rf_shift.predict_row_major_f64(view).unwrap();
    for (i, (&pb, &ps)) in rf_p_base.iter().zip(rf_p_shift.iter()).enumerate() {
        assert!(
            (ps - (pb + offset)).abs() <= 1e-2,
            "RF +1e13 row {i}: err={}",
            (ps - (pb + offset)).abs()
        );
    }

    // Verify Huygens node_impurities invariance under +1e13 offset (#18.6)
    verify_huygens_split_gains(
        rf_shift.ensemble(),
        rf_shift.node_impurities(),
        1,
        1e-12,
        "RF +1e13",
    );
}

fn f64_micro_scale_1e_9_and_1e_50_equivariance() {
    let (x, y_unit) = make_reg_data_f64(512, 4, 0x5502);
    let view = RowMajorView::try_new(&x, 512, 4).unwrap();

    let cfg = CartConfig::default()
        .with_max_depth(5)
        .with_min_samples_leaf(4)
        .with_grad_hess_precision(GradHessPrecision::F64)
        .with_threads(2)
        .with_seed(11);
    let m_unit = CartRegressor::new(cfg)
        .unwrap()
        .fit_row_major_f64(view, &y_unit)
        .unwrap();
    assert!(m_unit.ensemble().flat_trees().unwrap()[0].num_leaves() > 1);
    let p_unit = m_unit.predict_row_major_f64(view).unwrap();

    for &scale in &[1.0e-9_f64, 1.0e-50_f64] {
        let y_scaled: Vec<f64> = y_unit.iter().map(|&v| v * scale).collect();
        let m_scaled = CartRegressor::new(cfg)
            .unwrap()
            .fit_row_major_f64(view, &y_scaled)
            .unwrap();
        let t_u = &m_unit.ensemble().flat_trees().unwrap()[0];
        let t_s = &m_scaled.ensemble().flat_trees().unwrap()[0];
        assert!(
            t_s.num_leaves() > 1,
            "scale {scale:e} collapsed to stump unexpectedly"
        );
        assert_eq!(t_u.nodes().len(), t_s.nodes().len());
        for (nu, ns) in t_u.nodes().iter().zip(t_s.nodes().iter()) {
            assert_eq!(nu.is_leaf(), ns.is_leaf());
            if !nu.is_leaf() {
                assert_eq!(nu.feature, ns.feature);
                assert_eq!(
                    nu.threshold_or_value.to_bits(),
                    ns.threshold_or_value.to_bits()
                );
            }
        }
        let p_scaled = m_scaled.predict_row_major_f64(view).unwrap();
        for (i, (&pu, &ps)) in p_unit.iter().zip(p_scaled.iter()).enumerate() {
            let expected = pu * scale;
            let rel = (ps - expected).abs() / expected.abs().max(scale);
            assert!(
                rel < 1e-12,
                "scale {scale:e} row {i}: expected={expected:e} got={ps:e} rel={rel:e}"
            );
        }
        verify_huygens_split_gains(
            m_scaled.ensemble(),
            m_scaled.node_impurities(),
            1,
            1e-12,
            &format!("CART scale={scale:e}"),
        );
    }
}

fn f64_extreme_weights_rejection_and_deep_tree_stability() {
    let (x, y) = make_reg_data_f64(256, 4, 0x6603);
    let view = RowMajorView::try_new(&x, 256, 4).unwrap();
    let block = RowBlockView::from(view);

    // 1. Uniform 1e12 weights match uniform 1.0 weights
    let w_one = vec![1.0_f64; 256];
    let w_1e12 = vec![1.0e12_f64; 256];
    let cfg_f64 = CartConfig::default()
        .with_max_depth(6)
        .with_min_samples_leaf(4)
        .with_grad_hess_precision(GradHessPrecision::F64)
        .with_threads(2);
    let m_one = CartRegressor::new(cfg_f64)
        .unwrap()
        .fit_block_f64(
            block,
            &y,
            ForestFitOptions::new().with_sample_weight_f64(&w_one),
        )
        .unwrap();
    let m_1e12 = CartRegressor::new(cfg_f64)
        .unwrap()
        .fit_block_f64(
            block,
            &y,
            ForestFitOptions::new().with_sample_weight_f64(&w_1e12),
        )
        .unwrap();
    let p_one = m_one.predict_row_major_f64(view).unwrap();
    let p_1e12 = m_1e12.predict_row_major_f64(view).unwrap();
    for (i, (&a, &b)) in p_one.iter().zip(p_1e12.iter()).enumerate() {
        assert!(
            (a - b).abs() < 1e-12,
            "1e12 uniform weight row {i}: {a} vs {b}"
        );
    }

    // 2. Extreme dynamic range [1e12, 1.0, ..., 1.0] deep tree (max_depth = 10)
    let mut w_extreme = vec![1.0_f64; 256];
    w_extreme[0] = 1.0e12;
    let cfg_deep = CartConfig::default()
        .with_max_depth(10)
        .with_min_samples_leaf(1)
        .with_grad_hess_precision(GradHessPrecision::F64)
        .with_threads(2);
    let m_deep = CartRegressor::new(cfg_deep)
        .unwrap()
        .fit_block_f64(
            block,
            &y,
            ForestFitOptions::new().with_sample_weight_f64(&w_extreme),
        )
        .unwrap();
    let p_deep = m_deep.predict_row_major_f64(view).unwrap();
    assert!(p_deep.iter().all(|v| v.is_finite()));
    for stat in m_deep.ensemble().flat_trees().unwrap()[0].stats().unwrap() {
        assert!(stat.sum_hess.is_finite() && stat.sum_hess >= 0.0);
        assert!(stat.split_gain.is_finite() && stat.split_gain >= 0.0);
    }
    verify_huygens_split_gains(
        m_deep.ensemble(),
        m_deep.node_impurities(),
        1,
        1e-10,
        "deep 1e12 dynamic weight",
    );

    // 3. w_i = 1e40_f64 rejected on F32 with InvalidFloat, accepted on F64
    let w_1e40 = vec![1.0e40_f64; 256];
    let cfg_f32 = CartConfig::default()
        .with_max_depth(4)
        .with_grad_hess_precision(GradHessPrecision::F32);
    let err_f32 = CartRegressor::new(cfg_f32)
        .unwrap()
        .fit_block_f64(
            block,
            &y,
            ForestFitOptions::new().with_sample_weight_f64(&w_1e40),
        )
        .unwrap_err();
    assert!(
        matches!(err_f32, ArborError::InvalidFloat { .. }),
        "expected InvalidFloat for 1e40 weight on F32, got {err_f32:?}"
    );
    let ok_f64 = CartRegressor::new(cfg_f64)
        .unwrap()
        .fit_block_f64(
            block,
            &y,
            ForestFitOptions::new().with_sample_weight_f64(&w_1e40),
        )
        .unwrap();
    assert!(
        ok_f64
            .predict_row_major_f64(view)
            .unwrap()
            .iter()
            .all(|v| v.is_finite())
    );

    // 4. [1e308, 1e308] rejected with InvalidData { context: "weights", .. } in BOTH F32 & F64
    let x2 = vec![0.0_f64, 1.0, 2.0, 3.0];
    let y2 = vec![1.0_f64, 2.0];
    let w_overflow = vec![1.0e308_f64, 1.0e308_f64];
    let b2 = RowBlockView::from(RowMajorView::try_new(&x2, 2, 2).unwrap());
    for prec in [GradHessPrecision::F32, GradHessPrecision::F64] {
        let cfg = CartConfig::default()
            .with_max_depth(2)
            .with_grad_hess_precision(prec);
        let err = CartRegressor::new(cfg)
            .unwrap()
            .fit_block_f64(
                b2,
                &y2,
                ForestFitOptions::new().with_sample_weight_f64(&w_overflow),
            )
            .unwrap_err();
        assert!(
            matches!(err, ArborError::InvalidData { context, .. } if context == "weights")
                || matches!(err, ArborError::InvalidFloat { .. }),
            "expected weight overflow rejection on {prec:?}, got {err:?}"
        );
        if prec == GradHessPrecision::F64 {
            assert!(
                matches!(err, ArborError::InvalidData { context, .. } if context == "weights"),
                "expected InvalidData(weights) on F64 for [1e308, 1e308], got {err:?}"
            );
        }
    }
}

fn f64_integer_weight_equals_row_replicated_cart_reg_bin_and_multiclass() {
    let n_base = 80usize;
    let n_cols = 4usize;
    let mut rng = 0x7704u64;
    let mut x_base = vec![0.0_f64; n_base * n_cols];
    for v in &mut x_base {
        *v = lcg_next(&mut rng);
    }
    let w_pattern = [1usize, 2, 3, 5];
    let weights_f64: Vec<f64> = (0..n_base).map(|i| w_pattern[i % 4] as f64).collect();

    // Non-dyadic targets
    let y_reg: Vec<f64> = (0..n_base).map(|i| (i as f64 + 0.37).sin() + 0.1).collect();
    let y_bin: Vec<f64> = (0..n_base)
        .map(|i| if x_base[i * n_cols] > 0.0 { 1.0 } else { 0.0 })
        .collect();
    let y_mc: Vec<f64> = (0..n_base)
        .map(|i| {
            let v = x_base[i * n_cols] + 0.5 * x_base[i * n_cols + 1];
            if v < -0.3 {
                0.0
            } else if v < 0.3 {
                1.0
            } else {
                2.0
            }
        })
        .collect();

    let mut x_rep = Vec::new();
    let mut y_reg_rep = Vec::new();
    let mut y_bin_rep = Vec::new();
    let mut y_mc_rep = Vec::new();
    for r in 0..n_base {
        let reps = w_pattern[r % 4];
        for _ in 0..reps {
            x_rep.extend_from_slice(&x_base[r * n_cols..(r + 1) * n_cols]);
            y_reg_rep.push(y_reg[r]);
            y_bin_rep.push(y_bin[r]);
            y_mc_rep.push(y_mc[r]);
        }
    }
    let n_rep = y_reg_rep.len();
    let view_base = RowMajorView::try_new(&x_base, n_base, n_cols).unwrap();
    let view_rep = RowMajorView::try_new(&x_rep, n_rep, n_cols).unwrap();
    let block_base = RowBlockView::from(view_base);
    let block_rep = RowBlockView::from(view_rep);

    let cfg = CartConfig::default()
        .with_split_strategy(SplitStrategy::Exact)
        .with_max_depth(5)
        .with_min_samples_leaf(1)
        .with_grad_hess_precision(GradHessPrecision::F64)
        .with_threads(2);

    // Regression
    let m_w = CartRegressor::new(cfg)
        .unwrap()
        .fit_block_f64(
            block_base,
            &y_reg,
            ForestFitOptions::new().with_sample_weight_f64(&weights_f64),
        )
        .unwrap();
    let m_r = CartRegressor::new(cfg)
        .unwrap()
        .fit_block_f64(block_rep, &y_reg_rep, ForestFitOptions::new())
        .unwrap();
    let pw = m_w.predict_row_major_f64(view_base).unwrap();
    let pr = m_r.predict_row_major_f64(view_base).unwrap();
    for (i, (&a, &b)) in pw.iter().zip(pr.iter()).enumerate() {
        let rel = (a - b).abs() / b.abs().max(1.0);
        assert!(
            rel <= 1e-13,
            "reg integer weight row {i}: {a} vs {b} (rel={rel:e})"
        );
    }

    // Binary & K=3 classification
    for (name, y_b, y_r) in [("binary", &y_bin, &y_bin_rep), ("k3", &y_mc, &y_mc_rep)] {
        let mw = CartClassifier::new(cfg, ClassificationCriterion::Gini)
            .unwrap()
            .fit_block_f64(
                block_base,
                y_b,
                ForestFitOptions::new().with_sample_weight_f64(&weights_f64),
            )
            .unwrap();
        let mr = CartClassifier::new(cfg, ClassificationCriterion::Gini)
            .unwrap()
            .fit_block_f64(block_rep, y_r, ForestFitOptions::new())
            .unwrap();
        let pw = mw.predict_proba_row_major_f64(view_base).unwrap();
        let pr = mr.predict_proba_row_major_f64(view_base).unwrap();
        for (i, (&a, &b)) in pw.iter().zip(pr.iter()).enumerate() {
            assert!(
                (a - b).abs() <= 1e-13,
                "clf {name} integer weight idx {i}: {a} vs {b}"
            );
        }
    }

    // Dyadic targets + power-of-two weights {1,2,4,1} over 64 rows (sum_w = 128, power of 2):
    // 0-ULP bit-exact!
    let n_dyad = 64usize;
    let w_pow2 = [1usize, 2, 4, 1];
    let w_pow2_f64: Vec<f64> = (0..n_dyad).map(|i| w_pow2[i % 4] as f64).collect();
    let y_dyadic: Vec<f64> = (0..n_dyad)
        .map(|i| ((i % 8) as f64) * 0.25 - 0.875)
        .collect();
    let x_dyad = &x_base[..n_dyad * n_cols];
    let mut x_drep = Vec::new();
    let mut y_drep = Vec::new();
    for r in 0..n_dyad {
        for _ in 0..w_pow2[r % 4] {
            x_drep.extend_from_slice(&x_dyad[r * n_cols..(r + 1) * n_cols]);
            y_drep.push(y_dyadic[r]);
        }
    }
    let view_dyad = RowMajorView::try_new(x_dyad, n_dyad, n_cols).unwrap();
    let block_dyad = RowBlockView::from(view_dyad);
    let block_drep =
        RowBlockView::from(RowMajorView::try_new(&x_drep, y_drep.len(), n_cols).unwrap());
    let mw_d = CartRegressor::new(cfg)
        .unwrap()
        .fit_block_f64(
            block_dyad,
            &y_dyadic,
            ForestFitOptions::new().with_sample_weight_f64(&w_pow2_f64),
        )
        .unwrap();
    let mr_d = CartRegressor::new(cfg)
        .unwrap()
        .fit_block_f64(block_drep, &y_drep, ForestFitOptions::new())
        .unwrap();
    assert_bits_eq(
        &mw_d.predict_row_major_f64(view_dyad).unwrap(),
        &mr_d.predict_row_major_f64(view_dyad).unwrap(),
        "dyadic 0-ULP integer-weight == row-replicated",
    );
}

fn f64_zero_ulp_1t_vs_4t_determinism_rf_and_et() {
    let (x, y_reg) = make_reg_data_f64(320, 6, 0x8805);
    let (_, y_clf) = make_clf_data_f64(320, 6, 3, 0x8805);
    let w: Vec<f64> = (0..320).map(|i| 0.5 + (i % 5) as f64 * 0.35).collect();
    let view = RowMajorView::try_new(&x, 320, 6).unwrap();
    let block = RowBlockView::from(view);

    // RF Regression
    let rf_1 = RandomForestRegressor::new(
        RandomForestConfig::default()
            .with_n_trees(16)
            .with_max_depth(6)
            .with_oob_score(true)
            .with_grad_hess_precision(GradHessPrecision::F64)
            .with_threads(1)
            .with_seed(123),
    )
    .unwrap()
    .fit_block_f64(
        block,
        &y_reg,
        ForestFitOptions::new().with_sample_weight_f64(&w),
    )
    .unwrap();
    let rf_4 = RandomForestRegressor::new(
        RandomForestConfig::default()
            .with_n_trees(16)
            .with_max_depth(6)
            .with_oob_score(true)
            .with_grad_hess_precision(GradHessPrecision::F64)
            .with_threads(4)
            .with_seed(123),
    )
    .unwrap()
    .fit_block_f64(
        block,
        &y_reg,
        ForestFitOptions::new().with_sample_weight_f64(&w),
    )
    .unwrap();
    assert_bits_eq(
        &rf_1.predict_row_major_f64(view).unwrap(),
        &rf_4.predict_row_major_f64(view).unwrap(),
        "RF reg F64 1T==4T pred",
    );
    assert_bits_eq(
        rf_1.oob_predictions().unwrap(),
        rf_4.oob_predictions().unwrap(),
        "RF reg F64 1T==4T oob",
    );
    assert_eq!(
        rf_1.oob_score().unwrap().to_bits(),
        rf_4.oob_score().unwrap().to_bits()
    );
    assert_bits_eq(
        rf_1.feature_importances(),
        rf_4.feature_importances(),
        "RF reg F64 1T==4T mdi",
    );

    // ET Classification
    let et_1 = ExtraTreesClassifier::new(
        ExtraTreesConfig::default()
            .with_n_trees(16)
            .with_max_depth(6)
            .with_bootstrap(true)
            .with_oob_score(true)
            .with_grad_hess_precision(GradHessPrecision::F64)
            .with_threads(1)
            .with_seed(321),
        ClassificationCriterion::Gini,
    )
    .unwrap()
    .fit_block_f64(
        block,
        &y_clf,
        ForestFitOptions::new().with_sample_weight_f64(&w),
    )
    .unwrap();
    let et_4 = ExtraTreesClassifier::new(
        ExtraTreesConfig::default()
            .with_n_trees(16)
            .with_max_depth(6)
            .with_bootstrap(true)
            .with_oob_score(true)
            .with_grad_hess_precision(GradHessPrecision::F64)
            .with_threads(4)
            .with_seed(321),
        ClassificationCriterion::Gini,
    )
    .unwrap()
    .fit_block_f64(
        block,
        &y_clf,
        ForestFitOptions::new().with_sample_weight_f64(&w),
    )
    .unwrap();
    assert_bits_eq(
        &et_1.predict_proba_row_major_f64(view).unwrap(),
        &et_4.predict_proba_row_major_f64(view).unwrap(),
        "ET clf F64 1T==4T proba",
    );
    assert_bits_eq(
        et_1.oob_decision_function().unwrap(),
        et_4.oob_decision_function().unwrap(),
        "ET clf F64 1T==4T oob",
    );
    assert_bits_eq(
        et_1.feature_importances(),
        et_4.feature_importances(),
        "ET clf F64 1T==4T mdi",
    );
}

// =========================================================================
// #17 (Forest): Pool-free sequential prediction across all 7 models & 7 layouts
// =========================================================================

fn seq_predict_zero_ulp_parity_all_seven_models_and_layouts() {
    let n_rows = 96usize;
    let n_cols = 4usize;
    let (x64, y_reg) = make_reg_data_f64(n_rows, n_cols, 0x1717);
    let (_, y_clf) = make_clf_data_f64(n_rows, n_cols, 3, 0x1717);
    let x32: Vec<f32> = x64.iter().map(|&v| v as f32).collect();

    let rm32 = RowMajorView::try_new(&x32, n_rows, n_cols).unwrap();
    let rm64 = RowMajorView::try_new(&x64, n_rows, n_cols).unwrap();
    let cm32_data = row_major_to_col_major(&x32, n_rows, n_cols);
    let cm64_data = row_major_to_col_major(&x64, n_rows, n_cols);
    let cm32 = ColMajorView::try_new(&cm32_data, n_rows, n_cols).unwrap();
    let cm64 = ColMajorView::try_new(&cm64_data, n_rows, n_cols).unwrap();
    let (scm32_data, s32) = row_major_to_strided_col_major(&x32, n_rows, n_cols, 5);
    let (scm64_data, s64) = row_major_to_strided_col_major(&x64, n_rows, n_cols, 7);
    let scm32 = ColMajorView::try_new_strided(&scm32_data, n_rows, n_cols, s32).unwrap();
    let scm64 = ColMajorView::try_new_strided(&scm64_data, n_rows, n_cols, s64).unwrap();
    let (ip32, idx32, val32) = row_major_to_csr(&x32, n_rows, n_cols);
    let (ip64, idx64, val64) = row_major_to_csr(&x64, n_rows, n_cols);
    let csr32 = CsrView::try_new(n_rows, n_cols, &ip32, &idx32, &val32).unwrap();
    let csr64 = CsrView::try_new(n_rows, n_cols, &ip64, &idx64, &val64).unwrap();
    let blk = RowBlockView::from(cm64);

    let pool1 = ThreadPool::new(1).unwrap();

    macro_rules! check_reg_seq {
        ($model:expr, $label:expr) => {{
            let mut p_par = vec![0.0; n_rows];
            let mut p_seq = vec![0.0; n_rows];

            $model.predict_block_into(blk, &mut p_par, &pool1).unwrap();
            $model.predict_block_seq_into(blk, &mut p_seq).unwrap();
            assert_bits_eq(&p_par, &p_seq, concat!($label, " block"));

            $model
                .predict_block_into(RowBlockView::from(rm32), &mut p_par, &pool1)
                .unwrap();
            $model
                .predict_row_major_f32_seq_into(rm32, &mut p_seq)
                .unwrap();
            assert_bits_eq(&p_par, &p_seq, concat!($label, " rm32"));

            $model
                .predict_block_into(RowBlockView::from(rm64), &mut p_par, &pool1)
                .unwrap();
            $model
                .predict_row_major_f64_seq_into(rm64, &mut p_seq)
                .unwrap();
            assert_bits_eq(&p_par, &p_seq, concat!($label, " rm64"));

            $model
                .predict_block_into(RowBlockView::from(cm32), &mut p_par, &pool1)
                .unwrap();
            $model
                .predict_col_major_f32_seq_into(cm32, &mut p_seq)
                .unwrap();
            assert_bits_eq(&p_par, &p_seq, concat!($label, " cm32"));

            $model
                .predict_block_into(RowBlockView::from(scm32), &mut p_par, &pool1)
                .unwrap();
            $model
                .predict_col_major_f32_seq_into(scm32, &mut p_seq)
                .unwrap();
            assert_bits_eq(&p_par, &p_seq, concat!($label, " scm32"));

            $model
                .predict_block_into(RowBlockView::from(cm64), &mut p_par, &pool1)
                .unwrap();
            $model
                .predict_col_major_f64_seq_into(cm64, &mut p_seq)
                .unwrap();
            assert_bits_eq(&p_par, &p_seq, concat!($label, " cm64"));

            $model
                .predict_block_into(RowBlockView::from(scm64), &mut p_par, &pool1)
                .unwrap();
            $model
                .predict_col_major_f64_seq_into(scm64, &mut p_seq)
                .unwrap();
            assert_bits_eq(&p_par, &p_seq, concat!($label, " scm64"));

            $model
                .predict_block_into(RowBlockView::from(csr32), &mut p_par, &pool1)
                .unwrap();
            $model.predict_csr_f32_seq_into(csr32, &mut p_seq).unwrap();
            assert_bits_eq(&p_par, &p_seq, concat!($label, " csr32"));

            $model
                .predict_block_into(RowBlockView::from(csr64), &mut p_par, &pool1)
                .unwrap();
            $model.predict_csr_f64_seq_into(csr64, &mut p_seq).unwrap();
            assert_bits_eq(&p_par, &p_seq, concat!($label, " csr64"));
        }};
    }

    macro_rules! check_clf_seq {
        ($model:expr, $label:expr) => {{
            let k = $model.num_classes();
            let mut p_par = vec![0.0; n_rows * k];
            let mut p_seq = vec![0.0; n_rows * k];

            $model
                .predict_proba_block_into(blk, &mut p_par, &pool1)
                .unwrap();
            $model
                .predict_proba_block_seq_into(blk, &mut p_seq)
                .unwrap();
            assert_bits_eq(&p_par, &p_seq, concat!($label, " block"));

            $model
                .predict_proba_block_into(RowBlockView::from(rm32), &mut p_par, &pool1)
                .unwrap();
            $model
                .predict_proba_row_major_f32_seq_into(rm32, &mut p_seq)
                .unwrap();
            assert_bits_eq(&p_par, &p_seq, concat!($label, " rm32"));

            $model
                .predict_proba_block_into(RowBlockView::from(rm64), &mut p_par, &pool1)
                .unwrap();
            $model
                .predict_proba_row_major_f64_seq_into(rm64, &mut p_seq)
                .unwrap();
            assert_bits_eq(&p_par, &p_seq, concat!($label, " rm64"));

            $model
                .predict_proba_block_into(RowBlockView::from(cm32), &mut p_par, &pool1)
                .unwrap();
            $model
                .predict_proba_col_major_f32_seq_into(cm32, &mut p_seq)
                .unwrap();
            assert_bits_eq(&p_par, &p_seq, concat!($label, " cm32"));

            $model
                .predict_proba_block_into(RowBlockView::from(scm32), &mut p_par, &pool1)
                .unwrap();
            $model
                .predict_proba_col_major_f32_seq_into(scm32, &mut p_seq)
                .unwrap();
            assert_bits_eq(&p_par, &p_seq, concat!($label, " scm32"));

            $model
                .predict_proba_block_into(RowBlockView::from(cm64), &mut p_par, &pool1)
                .unwrap();
            $model
                .predict_proba_col_major_f64_seq_into(cm64, &mut p_seq)
                .unwrap();
            assert_bits_eq(&p_par, &p_seq, concat!($label, " cm64"));

            $model
                .predict_proba_block_into(RowBlockView::from(scm64), &mut p_par, &pool1)
                .unwrap();
            $model
                .predict_proba_col_major_f64_seq_into(scm64, &mut p_seq)
                .unwrap();
            assert_bits_eq(&p_par, &p_seq, concat!($label, " scm64"));

            $model
                .predict_proba_block_into(RowBlockView::from(csr32), &mut p_par, &pool1)
                .unwrap();
            $model
                .predict_proba_csr_f32_seq_into(csr32, &mut p_seq)
                .unwrap();
            assert_bits_eq(&p_par, &p_seq, concat!($label, " csr32"));

            $model
                .predict_proba_block_into(RowBlockView::from(csr64), &mut p_par, &pool1)
                .unwrap();
            $model
                .predict_proba_csr_f64_seq_into(csr64, &mut p_seq)
                .unwrap();
            assert_bits_eq(&p_par, &p_seq, concat!($label, " csr64"));
        }};
    }

    let cart_r = CartRegressor::new(CartConfig::default().with_max_depth(5))
        .unwrap()
        .fit_row_major_f64(rm64, &y_reg)
        .unwrap();
    let cart_c = CartClassifier::new(
        CartConfig::default().with_max_depth(5),
        ClassificationCriterion::Gini,
    )
    .unwrap()
    .fit_row_major_f64(rm64, &y_clf)
    .unwrap();
    let rf_r = RandomForestRegressor::new(
        RandomForestConfig::default()
            .with_n_trees(8)
            .with_max_depth(5),
    )
    .unwrap()
    .fit_row_major_f64(rm64, &y_reg)
    .unwrap();
    let rf_c = RandomForestClassifier::new(
        RandomForestConfig::default()
            .with_n_trees(8)
            .with_max_depth(5),
        ClassificationCriterion::Gini,
    )
    .unwrap()
    .fit_row_major_f64(rm64, &y_clf)
    .unwrap();
    let et_r = ExtraTreesRegressor::new(
        ExtraTreesConfig::default()
            .with_n_trees(8)
            .with_max_depth(5),
    )
    .unwrap()
    .fit_row_major_f64(rm64, &y_reg)
    .unwrap();
    let et_c = ExtraTreesClassifier::new(
        ExtraTreesConfig::default()
            .with_n_trees(8)
            .with_max_depth(5),
        ClassificationCriterion::Gini,
    )
    .unwrap()
    .fit_row_major_f64(rm64, &y_clf)
    .unwrap();
    let iso = IsolationForest::new(IsolationForestConfig::default().with_n_trees(8))
        .unwrap()
        .fit_row_major_f64(rm64)
        .unwrap();

    check_reg_seq!(cart_r, "CartRegressor");
    check_reg_seq!(rf_r, "RandomForestRegressor");
    check_reg_seq!(et_r, "ExtraTreesRegressor");
    check_clf_seq!(cart_c, "CartClassifier");
    check_clf_seq!(rf_c, "RandomForestClassifier");
    check_clf_seq!(et_c, "ExtraTreesClassifier");

    let mut i_par = vec![0.0; n_rows];
    let mut i_seq = vec![0.0; n_rows];
    iso.anomaly_score_block_into(blk, &mut i_par, &pool1)
        .unwrap();
    iso.anomaly_score_block_seq_into(blk, &mut i_seq).unwrap();
    assert_bits_eq(&i_par, &i_seq, "Iso block");
    iso.anomaly_score_block_into(RowBlockView::from(rm32), &mut i_par, &pool1)
        .unwrap();
    iso.anomaly_score_row_major_f32_seq_into(rm32, &mut i_seq)
        .unwrap();
    assert_bits_eq(&i_par, &i_seq, "Iso rm32");
    iso.anomaly_score_block_into(RowBlockView::from(rm64), &mut i_par, &pool1)
        .unwrap();
    iso.anomaly_score_row_major_f64_seq_into(rm64, &mut i_seq)
        .unwrap();
    assert_bits_eq(&i_par, &i_seq, "Iso rm64");
    iso.anomaly_score_block_into(RowBlockView::from(cm32), &mut i_par, &pool1)
        .unwrap();
    iso.anomaly_score_col_major_f32_seq_into(cm32, &mut i_seq)
        .unwrap();
    assert_bits_eq(&i_par, &i_seq, "Iso cm32");
    iso.anomaly_score_block_into(RowBlockView::from(scm32), &mut i_par, &pool1)
        .unwrap();
    iso.anomaly_score_col_major_f32_seq_into(scm32, &mut i_seq)
        .unwrap();
    assert_bits_eq(&i_par, &i_seq, "Iso scm32");
    iso.anomaly_score_block_into(RowBlockView::from(cm64), &mut i_par, &pool1)
        .unwrap();
    iso.anomaly_score_col_major_f64_seq_into(cm64, &mut i_seq)
        .unwrap();
    assert_bits_eq(&i_par, &i_seq, "Iso cm64");
    iso.anomaly_score_block_into(RowBlockView::from(scm64), &mut i_par, &pool1)
        .unwrap();
    iso.anomaly_score_col_major_f64_seq_into(scm64, &mut i_seq)
        .unwrap();
    assert_bits_eq(&i_par, &i_seq, "Iso scm64");
    iso.anomaly_score_block_into(RowBlockView::from(csr32), &mut i_par, &pool1)
        .unwrap();
    iso.anomaly_score_csr_f32_seq_into(csr32, &mut i_seq)
        .unwrap();
    assert_bits_eq(&i_par, &i_seq, "Iso csr32");
    iso.anomaly_score_block_into(RowBlockView::from(csr64), &mut i_par, &pool1)
        .unwrap();
    iso.anomaly_score_csr_f64_seq_into(csr64, &mut i_seq)
        .unwrap();
    assert_bits_eq(&i_par, &i_seq, "Iso csr64");
}

// =========================================================================
// #18.1: max_depth = Some(0..=64) across all 4 families (reject Some(65))
// =========================================================================

fn parity_18_1_max_depth_zero_and_65_rejection() {
    let (x, y_reg) = make_reg_data_f64(64, 3, 0x1801);
    let (_, y_clf) = make_clf_data_f64(64, 3, 2, 0x1801);
    let view = RowMajorView::try_new(&x, 64, 3).unwrap();

    assert!(CartConfig::default().with_max_depth(65).validate().is_err());
    assert!(
        RandomForestConfig::default()
            .with_max_depth(65)
            .validate()
            .is_err()
    );
    assert!(
        ExtraTreesConfig::default()
            .with_max_depth(65)
            .validate()
            .is_err()
    );
    assert!(
        IsolationForestConfig::default()
            .with_max_depth(65)
            .validate()
            .is_err()
    );

    assert!(CartConfig::default().with_max_depth(64).validate().is_ok());
    assert!(
        RandomForestConfig::default()
            .with_max_depth(64)
            .validate()
            .is_ok()
    );
    assert!(
        ExtraTreesConfig::default()
            .with_max_depth(64)
            .validate()
            .is_ok()
    );
    assert!(
        IsolationForestConfig::default()
            .with_max_depth(64)
            .validate()
            .is_ok()
    );

    for strat in [SplitStrategy::Histogram, SplitStrategy::Exact] {
        let cr = CartRegressor::new(
            CartConfig::default()
                .with_max_depth(0)
                .with_split_strategy(strat),
        )
        .unwrap()
        .fit_row_major_f64(view, &y_reg)
        .unwrap();
        assert_eq!(cr.ensemble().flat_trees().unwrap()[0].max_depth(), 0);
        assert_eq!(cr.ensemble().flat_trees().unwrap()[0].num_leaves(), 1);
        assert!(cr.feature_importances().iter().all(|&v| v == 0.0));

        let cc = CartClassifier::new(
            CartConfig::default()
                .with_max_depth(0)
                .with_split_strategy(strat),
            ClassificationCriterion::Gini,
        )
        .unwrap()
        .fit_row_major_f64(view, &y_clf)
        .unwrap();
        assert_eq!(cc.ensemble().flat_trees().unwrap()[0].max_depth(), 0);
        assert_eq!(cc.ensemble().flat_trees().unwrap()[0].num_leaves(), 1);
        assert!(cc.feature_importances().iter().all(|&v| v == 0.0));

        let rf = RandomForestRegressor::new(
            RandomForestConfig::default()
                .with_n_trees(6)
                .with_max_depth(0)
                .with_split_strategy(strat),
        )
        .unwrap()
        .fit_row_major_f64(view, &y_reg)
        .unwrap();
        for t in rf.ensemble().flat_trees().unwrap() {
            assert_eq!(t.max_depth(), 0);
            assert_eq!(t.num_leaves(), 1);
        }
        assert!(rf.feature_importances().iter().all(|&v| v == 0.0));
    }

    let et = ExtraTreesClassifier::new(
        ExtraTreesConfig::default()
            .with_n_trees(6)
            .with_max_depth(0),
        ClassificationCriterion::Gini,
    )
    .unwrap()
    .fit_row_major_f64(view, &y_clf)
    .unwrap();
    for t in et.ensemble().flat_trees().unwrap() {
        assert_eq!(t.max_depth(), 0);
        assert_eq!(t.num_leaves(), 1);
    }

    let iso = IsolationForest::new(
        IsolationForestConfig::default()
            .with_n_trees(8)
            .with_max_depth(0)
            .with_max_samples(SubsampleSpec::Count(64)),
    )
    .unwrap()
    .fit_row_major_f64(view)
    .unwrap();
    for t in iso.ensemble().flat_trees().unwrap() {
        assert_eq!(t.max_depth(), 0);
        assert_eq!(t.num_leaves(), 1);
    }
    let scores = iso.anomaly_score_row_major_f64(view).unwrap();
    for &s in &scores {
        assert!(
            (s - 0.5).abs() < 1e-12,
            "IsolationForest depth-0 anomaly score must be 0.5, got {s}"
        );
    }
}

// =========================================================================
// #18.2: !bootstrap OOB & 0-OOB NaN semantics
// =========================================================================

fn parity_18_2_non_bootstrap_oob_and_zero_oob_nan() {
    let (x, y_reg) = make_reg_data_f64(128, 4, 0x1802);
    let (_, y_clf) = make_clf_data_f64(128, 4, 3, 0x1802);
    let view = RowMajorView::try_new(&x, 128, 4).unwrap();

    assert!(
        RandomForestConfig::default()
            .with_bootstrap(false)
            .with_oob_score(true)
            .validate()
            .is_err()
    );
    assert!(
        RandomForestConfig::default()
            .with_bootstrap(false)
            .with_oob_score(true)
            .with_max_samples(SubsampleSpec::Fraction(1.0))
            .validate()
            .is_err()
    );
    assert!(
        ExtraTreesConfig::default()
            .with_bootstrap(false)
            .with_oob_score(true)
            .validate()
            .is_err()
    );

    for strat in [SplitStrategy::Histogram, SplitStrategy::Exact] {
        let cfg1 = RandomForestConfig::default()
            .with_n_trees(20)
            .with_max_depth(5)
            .with_bootstrap(false)
            .with_max_samples(SubsampleSpec::Fraction(0.5))
            .with_oob_score(true)
            .with_split_strategy(strat)
            .with_grad_hess_precision(GradHessPrecision::F64)
            .with_threads(1)
            .with_seed(42);
        let cfg4 = cfg1.with_threads(4);

        let m1 = RandomForestRegressor::new(cfg1)
            .unwrap()
            .fit_row_major_f64(view, &y_reg)
            .unwrap();
        let m4 = RandomForestRegressor::new(cfg4)
            .unwrap()
            .fit_row_major_f64(view, &y_reg)
            .unwrap();
        assert!(m1.oob_score().unwrap().is_finite());
        assert_eq!(
            m1.oob_score().unwrap().to_bits(),
            m4.oob_score().unwrap().to_bits()
        );
        assert_bits_eq(
            m1.oob_predictions().unwrap(),
            m4.oob_predictions().unwrap(),
            "non-bootstrap OOB reg 1T==4T",
        );

        let c1 = RandomForestClassifier::new(cfg1, ClassificationCriterion::Gini)
            .unwrap()
            .fit_row_major_f64(view, &y_clf)
            .unwrap();
        let c4 = RandomForestClassifier::new(cfg4, ClassificationCriterion::Gini)
            .unwrap()
            .fit_row_major_f64(view, &y_clf)
            .unwrap();
        assert!(c1.oob_score().unwrap().is_finite());
        assert_eq!(
            c1.oob_score().unwrap().to_bits(),
            c4.oob_score().unwrap().to_bits()
        );
        assert_bits_eq(
            c1.oob_decision_function().unwrap(),
            c4.oob_decision_function().unwrap(),
            "non-bootstrap OOB clf 1T==4T",
        );
    }

    for strat in [SplitStrategy::Histogram, SplitStrategy::Exact] {
        let zero_oob_cfg = RandomForestConfig::default()
            .with_n_trees(4)
            .with_max_depth(3)
            .with_bootstrap(false)
            .with_max_samples(SubsampleSpec::Count(128))
            .with_oob_score(true)
            .with_split_strategy(strat)
            .with_seed(7);
        let mr = RandomForestRegressor::new(zero_oob_cfg)
            .unwrap()
            .fit_row_major_f64(view, &y_reg)
            .unwrap();
        assert!(mr.oob_score().unwrap().is_nan());
        assert!(mr.oob_predictions().unwrap().iter().all(|v| v.is_nan()));

        let mc = RandomForestClassifier::new(zero_oob_cfg, ClassificationCriterion::Gini)
            .unwrap()
            .fit_row_major_f64(view, &y_clf)
            .unwrap();
        assert!(mc.oob_score().unwrap().is_nan());
        assert!(
            mc.oob_decision_function()
                .unwrap()
                .iter()
                .all(|v| v.is_nan())
        );
    }

    let one_tree_cfg = RandomForestConfig::default()
        .with_n_trees(1)
        .with_max_depth(3)
        .with_bootstrap(true)
        .with_oob_score(true)
        .with_seed(19);
    let m1t = RandomForestRegressor::new(one_tree_cfg)
        .unwrap()
        .fit_row_major_f64(view, &y_reg)
        .unwrap();
    let oob_p = m1t.oob_predictions().unwrap();
    assert!(oob_p.iter().any(|v| v.is_nan()));
    assert!(oob_p.iter().any(|v| v.is_finite()));
    assert!(m1t.oob_score().unwrap().is_finite());
}

// =========================================================================
// #18.3a & #18.3b: Single-class binary folds & opt-in soft_binary_targets
// =========================================================================

fn parity_18_3_single_class_binary_and_soft_binary_targets() {
    let (x, _) = make_reg_data_f64(48, 3, 0x1803);
    let view = RowMajorView::try_new(&x, 48, 3).unwrap();
    let all_zero = vec![0.0_f64; 48];
    let all_one = vec![1.0_f64; 48];

    for strat in [SplitStrategy::Histogram, SplitStrategy::Exact] {
        for (y, expected_p1) in [(&all_zero, 0.0_f64), (&all_one, 1.0_f64)] {
            let cart = CartClassifier::new(
                CartConfig::default()
                    .with_max_depth(4)
                    .with_split_strategy(strat),
                ClassificationCriterion::Gini,
            )
            .unwrap()
            .fit_row_major_f64(view, y)
            .unwrap();
            assert_eq!(cart.num_classes(), 2);
            let probs = cart.predict_proba_row_major_f64(view).unwrap();
            for chunk in probs.as_chunks::<2>().0 {
                assert!((chunk[0] - (1.0 - expected_p1)).abs() < 1e-12);
                assert!((chunk[1] - expected_p1).abs() < 1e-12);
            }

            let rf = RandomForestClassifier::new(
                RandomForestConfig::default()
                    .with_n_trees(6)
                    .with_max_depth(4)
                    .with_oob_score(true)
                    .with_split_strategy(strat),
                ClassificationCriterion::Gini,
            )
            .unwrap()
            .fit_row_major_f64(view, y)
            .unwrap();
            assert_eq!(rf.num_classes(), 2);
            let oob_acc = rf.oob_score().unwrap();
            assert!(
                (oob_acc - 1.0).abs() < 1e-12,
                "single-class OOB acc={oob_acc}"
            );
        }
    }

    let et_zero = ExtraTreesClassifier::new(
        ExtraTreesConfig::default().with_n_trees(6),
        ClassificationCriterion::Gini,
    )
    .unwrap()
    .fit_row_major_f64(view, &all_zero)
    .unwrap();
    assert_eq!(et_zero.num_classes(), 2);

    // 18.3b: opt-in soft_binary_targets
    let x4 = vec![0.0_f64, 1.0, 2.0, 3.0];
    let y4 = vec![0.2_f64, 0.2, 0.8, 0.8];
    let v4 = RowMajorView::try_new(&x4, 4, 1).unwrap();

    assert!(
        CartClassifier::new(CartConfig::default(), ClassificationCriterion::Gini)
            .unwrap()
            .fit_row_major_f64(v4, &y4)
            .is_err()
    );

    let bin_small = BinningConfig::default().with_min_data_in_bin(1);
    for strat in [SplitStrategy::Histogram, SplitStrategy::Exact] {
        for crit in [
            ClassificationCriterion::Gini,
            ClassificationCriterion::Entropy,
            ClassificationCriterion::EntropyLn,
        ] {
            let m = CartClassifier::new(
                CartConfig::default()
                    .with_max_depth(3)
                    .with_min_samples_leaf(1)
                    .with_binning(bin_small)
                    .with_soft_binary_targets(true)
                    .with_split_strategy(strat)
                    .with_grad_hess_precision(GradHessPrecision::F64),
                crit,
            )
            .unwrap()
            .fit_row_major_f64(v4, &y4)
            .unwrap();
            assert_eq!(m.num_classes(), 2);
            let probs = m.predict_proba_row_major_f64(v4).unwrap();
            for (r, &expected_p1) in y4.iter().enumerate() {
                assert!(
                    (probs[r * 2 + 1] - expected_p1).abs() < 1e-12,
                    "soft binary {strat:?} {crit:?} row {r}: got {} expected {expected_p1}",
                    probs[r * 2 + 1]
                );
            }
            verify_huygens_split_gains(
                m.ensemble(),
                m.node_impurities(),
                2,
                1e-12,
                &format!("soft binary {strat:?} {crit:?}"),
            );
        }
    }

    for bad_y in [vec![-0.01, 0.2, 0.8, 0.8], vec![0.2, 0.2, 1.01, 0.8]] {
        let err = CartClassifier::new(
            CartConfig::default().with_soft_binary_targets(true),
            ClassificationCriterion::Gini,
        )
        .unwrap()
        .fit_row_major_f64(v4, &bad_y)
        .unwrap_err();
        assert!(
            matches!(err, ArborError::InvalidData { .. }),
            "expected InvalidData for {bad_y:?}, got {err:?}"
        );
    }
    for bad_y in [
        vec![f64::NAN, 0.2, 0.8, 0.8],
        vec![0.2, f64::INFINITY, 0.8, 0.8],
    ] {
        let err = CartClassifier::new(
            CartConfig::default().with_soft_binary_targets(true),
            ClassificationCriterion::Gini,
        )
        .unwrap()
        .fit_row_major_f64(v4, &bad_y)
        .unwrap_err();
        assert!(
            matches!(err, ArborError::InvalidFloat { .. }),
            "expected InvalidFloat for {bad_y:?}, got {err:?}"
        );
    }

    let (_, y_hard) = make_clf_data_f64(48, 3, 2, 0x1803);
    let m_hard = RandomForestClassifier::new(
        RandomForestConfig::default()
            .with_n_trees(10)
            .with_max_depth(4)
            .with_oob_score(true)
            .with_soft_binary_targets(false)
            .with_seed(55),
        ClassificationCriterion::Gini,
    )
    .unwrap()
    .fit_row_major_f64(view, &y_hard)
    .unwrap();
    let m_soft = RandomForestClassifier::new(
        RandomForestConfig::default()
            .with_n_trees(10)
            .with_max_depth(4)
            .with_oob_score(true)
            .with_soft_binary_targets(true)
            .with_seed(55),
        ClassificationCriterion::Gini,
    )
    .unwrap()
    .fit_row_major_f64(view, &y_hard)
    .unwrap();
    assert_bits_eq(
        &m_hard.predict_proba_row_major_f64(view).unwrap(),
        &m_soft.predict_proba_row_major_f64(view).unwrap(),
        "soft vs hard binary proba",
    );
    assert_eq!(
        m_hard.oob_score().unwrap().to_bits(),
        m_soft.oob_score().unwrap().to_bits()
    );
}

// =========================================================================
// #18.4: ClassificationCriterion::EntropyLn exact ln(2) scaling
// =========================================================================

fn parity_18_4_entropy_ln_exact_ln2_scaling() {
    let ln2 = std::f64::consts::LN_2;

    let h2 = binary_weighted_entropy(3.5, 10.0);
    let hln = binary_weighted_entropy_ln(3.5, 10.0);
    assert!((hln - h2 * ln2).abs() < 1e-14);

    let h2_parent = binary_weighted_entropy(4.0, 10.0);
    let hln_parent = binary_weighted_entropy_ln(4.0, 10.0);
    let g2 = binary_entropy_split_gain(h2_parent, 1.0, 4.0, 3.0, 6.0, 0.1);
    let gln = binary_entropy_ln_split_gain(hln_parent, 1.0, 4.0, 3.0, 6.0, 0.1);
    assert!((gln - g2 * ln2).abs() < 1e-14);

    let counts = [2.0, 3.0, 1.5, 3.5];
    let left = [1.5, 0.5, 1.0, 0.5];
    let right = [0.5, 2.5, 0.5, 3.0];
    let mh2 = multiclass_weighted_entropy(&counts, 10.0);
    let mhln = multiclass_weighted_entropy_ln(&counts, 10.0);
    assert!((mhln - mh2 * ln2).abs() < 1e-14);
    let mg2 = multiclass_entropy_split_gain(mh2, &left, 3.5, &right, 6.5, 0.1);
    let mgln = multiclass_entropy_ln_split_gain(mhln, &left, 3.5, &right, 6.5, 0.1);
    assert!((mgln - mg2 * ln2).abs() < 1e-14);

    let (x, y_bin) = make_clf_data_f64(160, 4, 2, 0x1804);
    let (_, y_k4) = make_clf_data_f64(160, 4, 4, 0x1804);
    let view = RowMajorView::try_new(&x, 160, 4).unwrap();

    for strat in [SplitStrategy::Histogram, SplitStrategy::Exact] {
        for (name, y, k) in [("binary", &y_bin, 2usize), ("k4", &y_k4, 4usize)] {
            let m_bits = CartClassifier::new(
                CartConfig::default()
                    .with_max_depth(5)
                    .with_min_samples_leaf(4)
                    .with_min_impurity_decrease(0.02)
                    .with_split_strategy(strat)
                    .with_grad_hess_precision(GradHessPrecision::F64),
                ClassificationCriterion::Entropy,
            )
            .unwrap()
            .fit_row_major_f64(view, y)
            .unwrap();
            let m_nats = CartClassifier::new(
                CartConfig::default()
                    .with_max_depth(5)
                    .with_min_samples_leaf(4)
                    .with_min_impurity_decrease(0.02 * ln2)
                    .with_split_strategy(strat)
                    .with_grad_hess_precision(GradHessPrecision::F64),
                ClassificationCriterion::EntropyLn,
            )
            .unwrap()
            .fit_row_major_f64(view, y)
            .unwrap();

            let t_b = &m_bits.ensemble().flat_trees().unwrap()[0];
            let t_n = &m_nats.ensemble().flat_trees().unwrap()[0];
            assert_eq!(
                t_b.nodes().len(),
                t_n.nodes().len(),
                "EntropyLn {strat:?} {name}: topology mismatch"
            );
            let imp_b = m_bits.tree_node_impurities(0).unwrap();
            let imp_n = m_nats.tree_node_impurities(0).unwrap();
            for nid in 0..t_b.nodes().len() {
                assert!((imp_n[nid] - imp_b[nid] * ln2).abs() < 1e-12);
                let sb = t_b.stats().unwrap()[nid].split_gain;
                let sn = t_n.stats().unwrap()[nid].split_gain;
                assert!((sn - sb * ln2).abs() < 1e-12);
            }
            verify_huygens_split_gains(
                m_nats.ensemble(),
                m_nats.node_impurities(),
                k,
                1e-12,
                &format!("EntropyLn {strat:?} {name}"),
            );
        }
    }
}

// =========================================================================
// #18.5: Opt-in zero_gain_balanced_tiebreak (2D XOR & constant guards)
// =========================================================================

fn parity_18_5_zero_gain_balanced_tiebreak_xor_and_constant_guards() {
    let x_xor = vec![0.0_f64, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0];
    let y_xor = vec![0.0_f64, 1.0, 1.0, 0.0];
    let view = RowMajorView::try_new(&x_xor, 4, 2).unwrap();

    let bin_small = BinningConfig::default().with_min_data_in_bin(1);
    for strat in [SplitStrategy::Histogram, SplitStrategy::Exact] {
        let reg_off = CartRegressor::new(
            CartConfig::default()
                .with_max_depth(2)
                .with_min_samples_leaf(1)
                .with_binning(bin_small)
                .with_split_strategy(strat),
        )
        .unwrap()
        .fit_row_major_f64(view, &y_xor)
        .unwrap();
        assert_eq!(reg_off.ensemble().flat_trees().unwrap()[0].num_leaves(), 1);

        let reg_on = CartRegressor::new(
            CartConfig::default()
                .with_max_depth(2)
                .with_min_samples_leaf(1)
                .with_min_impurity_decrease(0.0)
                .with_binning(bin_small)
                .with_zero_gain_balanced_tiebreak(true)
                .with_split_strategy(strat)
                .with_grad_hess_precision(GradHessPrecision::F64),
        )
        .unwrap()
        .fit_row_major_f64(view, &y_xor)
        .unwrap();
        let preds = reg_on.predict_row_major_f64(view).unwrap();
        for (i, (&p, &yt)) in preds.iter().zip(y_xor.iter()).enumerate() {
            assert!(
                (p - yt).abs() < 1e-12,
                "XOR reg {strat:?} row {i}: {p} vs {yt}"
            );
        }

        let clf_on = CartClassifier::new(
            CartConfig::default()
                .with_max_depth(2)
                .with_min_samples_leaf(1)
                .with_min_impurity_decrease(0.0)
                .with_binning(bin_small)
                .with_zero_gain_balanced_tiebreak(true)
                .with_split_strategy(strat),
            ClassificationCriterion::Gini,
        )
        .unwrap()
        .fit_row_major_f64(view, &y_xor)
        .unwrap();
        let cpreds = clf_on.predict_class_row_major_f64(view).unwrap();
        assert_eq!(cpreds, vec![0u32, 1, 1, 0]);

        let reg_guarded = CartRegressor::new(
            CartConfig::default()
                .with_max_depth(2)
                .with_min_samples_leaf(1)
                .with_min_impurity_decrease(1e-6)
                .with_binning(bin_small)
                .with_zero_gain_balanced_tiebreak(true)
                .with_split_strategy(strat),
        )
        .unwrap()
        .fit_row_major_f64(view, &y_xor)
        .unwrap();
        assert_eq!(
            reg_guarded.ensemble().flat_trees().unwrap()[0].num_leaves(),
            1
        );

        let y_const_soft = vec![0.2_f64; 4];
        let clf_const = CartClassifier::new(
            CartConfig::default()
                .with_max_depth(2)
                .with_min_samples_leaf(1)
                .with_binning(bin_small)
                .with_soft_binary_targets(true)
                .with_zero_gain_balanced_tiebreak(true)
                .with_split_strategy(strat),
            ClassificationCriterion::Gini,
        )
        .unwrap()
        .fit_row_major_f64(view, &y_const_soft)
        .unwrap();
        assert_eq!(
            clf_const.ensemble().flat_trees().unwrap()[0].num_leaves(),
            1,
            "constant soft-binary node must not split under {strat:?}"
        );

        let y_const_reg = vec![3.5_f64; 4];
        let reg_const = CartRegressor::new(
            CartConfig::default()
                .with_max_depth(2)
                .with_min_samples_leaf(1)
                .with_binning(bin_small)
                .with_zero_gain_balanced_tiebreak(true)
                .with_split_strategy(strat),
        )
        .unwrap()
        .fit_row_major_f64(view, &y_const_reg)
        .unwrap();
        assert_eq!(
            reg_const.ensemble().flat_trees().unwrap()[0].num_leaves(),
            1,
            "constant regression node must not split under {strat:?}"
        );
    }
}

// =========================================================================
// #18.6 & #18.7: node_impurities, fit_*_with_pool, into_ensemble across all 7 families
// =========================================================================

fn parity_18_6_and_18_7_impurities_with_pool_and_into_ensemble() {
    let (x, y_reg) = make_reg_data_f64(128, 4, 0x1867);
    let (_, y_clf) = make_clf_data_f64(128, 4, 3, 0x1867);
    let view = RowMajorView::try_new(&x, 128, 4).unwrap();
    let block = RowBlockView::from(view);
    let pool = ThreadPool::new(2).unwrap();
    let (qd, mappers) = QuantizedDataset::from_row_major_f64(
        view,
        &[FeatureKind::Numerical; 4],
        &BinningConfig::default(),
        &DeterminismConfig::default(),
        &pool,
    )
    .unwrap();

    // 1. CartRegressor
    let cr_a = CartRegressor::new(
        CartConfig::default()
            .with_max_depth(5)
            .with_grad_hess_precision(GradHessPrecision::F64)
            .with_threads(2),
    )
    .unwrap()
    .fit_block_f64(block, &y_reg, ForestFitOptions::new())
    .unwrap();
    let cr_b = CartRegressor::new(
        CartConfig::default()
            .with_max_depth(5)
            .with_grad_hess_precision(GradHessPrecision::F64)
            .with_threads(2),
    )
    .unwrap()
    .fit_block_f64_with_pool(block, &y_reg, ForestFitOptions::new(), &pool)
    .unwrap();
    let cr_q = CartRegressor::new(
        CartConfig::default()
            .with_max_depth(5)
            .with_grad_hess_precision(GradHessPrecision::F64)
            .with_threads(2),
    )
    .unwrap()
    .fit_quantized_f64_with_pool(&qd, &mappers, &y_reg, None, &pool)
    .unwrap();
    assert_bits_eq(
        &cr_a.predict_row_major_f64(view).unwrap(),
        &cr_b.predict_row_major_f64(view).unwrap(),
        "CartReg with_pool",
    );
    assert_bits_eq(
        &cr_a.predict_row_major_f64(view).unwrap(),
        &cr_q.predict_row_major_f64(view).unwrap(),
        "CartReg quantized_with_pool",
    );
    verify_huygens_split_gains(cr_a.ensemble(), cr_a.node_impurities(), 1, 1e-12, "CartReg");
    assert!(cr_a.tree_node_impurities(1).is_err());
    let ens_cr = cr_a.ensemble().clone();
    assert_eq!(cr_a.into_ensemble().num_trees(), ens_cr.num_trees());

    // 2. CartClassifier
    let cc_a = CartClassifier::new(
        CartConfig::default().with_max_depth(5).with_threads(2),
        ClassificationCriterion::Gini,
    )
    .unwrap()
    .fit_block_targets_with_pool(
        block,
        FloatSlice::F64(&y_clf),
        ForestFitOptions::new(),
        &pool,
    )
    .unwrap();
    let cc_q = CartClassifier::new(
        CartConfig::default().with_max_depth(5).with_threads(2),
        ClassificationCriterion::Gini,
    )
    .unwrap()
    .fit_quantized_targets_with_pool(&qd, &mappers, FloatSlice::F64(&y_clf), None, &pool)
    .unwrap();
    assert_bits_eq(
        &cc_a.predict_proba_row_major_f64(view).unwrap(),
        &cc_q.predict_proba_row_major_f64(view).unwrap(),
        "CartClf quantized_with_pool",
    );
    verify_huygens_split_gains(cc_a.ensemble(), cc_a.node_impurities(), 3, 1e-12, "CartClf");
    assert_eq!(cc_a.into_ensemble().num_trees(), 3);

    // 3. RandomForestRegressor
    let rf_cfg = RandomForestConfig::default()
        .with_n_trees(8)
        .with_max_depth(5)
        .with_grad_hess_precision(GradHessPrecision::F64)
        .with_threads(2)
        .with_seed(77);
    let rfr_a = RandomForestRegressor::new(rf_cfg)
        .unwrap()
        .fit_block_f64(block, &y_reg, ForestFitOptions::new())
        .unwrap();
    let rfr_b = RandomForestRegressor::new(rf_cfg)
        .unwrap()
        .fit_block_f64_with_pool(block, &y_reg, ForestFitOptions::new(), &pool)
        .unwrap();
    let rfr_q = RandomForestRegressor::new(rf_cfg)
        .unwrap()
        .fit_quantized_f64_with_pool(&qd, &mappers, &y_reg, None, &pool)
        .unwrap();
    assert_bits_eq(
        &rfr_a.predict_row_major_f64(view).unwrap(),
        &rfr_b.predict_row_major_f64(view).unwrap(),
        "RFReg with_pool",
    );
    assert_bits_eq(
        &rfr_a.predict_row_major_f64(view).unwrap(),
        &rfr_q.predict_row_major_f64(view).unwrap(),
        "RFReg quantized_with_pool",
    );
    verify_huygens_split_gains(rfr_a.ensemble(), rfr_a.node_impurities(), 1, 1e-12, "RFReg");
    assert!(rfr_a.tree_node_impurities(8).is_err());
    assert_eq!(rfr_a.into_ensemble().num_trees(), 8);

    // 4. RandomForestClassifier
    let rfc_a = RandomForestClassifier::new(rf_cfg, ClassificationCriterion::Gini)
        .unwrap()
        .fit_block_f64_with_pool(block, &y_clf, ForestFitOptions::new(), &pool)
        .unwrap();
    let rfc_q = RandomForestClassifier::new(rf_cfg, ClassificationCriterion::Gini)
        .unwrap()
        .fit_quantized_f64_with_pool(&qd, &mappers, &y_clf, None, &pool)
        .unwrap();
    assert_bits_eq(
        &rfc_a.predict_proba_row_major_f64(view).unwrap(),
        &rfc_q.predict_proba_row_major_f64(view).unwrap(),
        "RFClf quantized_with_pool",
    );
    verify_huygens_split_gains(rfc_a.ensemble(), rfc_a.node_impurities(), 3, 1e-12, "RFClf");
    assert_eq!(rfc_a.into_ensemble().num_trees(), 24);

    // 5. ExtraTreesRegressor
    let et_cfg = ExtraTreesConfig::default()
        .with_n_trees(8)
        .with_max_depth(5)
        .with_grad_hess_precision(GradHessPrecision::F64)
        .with_threads(2)
        .with_seed(88);
    let etr_a = ExtraTreesRegressor::new(et_cfg)
        .unwrap()
        .fit_block_f64_with_pool(block, &y_reg, ForestFitOptions::new(), &pool)
        .unwrap();
    let etr_q = ExtraTreesRegressor::new(et_cfg)
        .unwrap()
        .fit_quantized_f64_with_pool(&qd, &mappers, &y_reg, None, &pool)
        .unwrap();
    assert_bits_eq(
        &etr_a.predict_row_major_f64(view).unwrap(),
        &etr_q.predict_row_major_f64(view).unwrap(),
        "ETReg quantized_with_pool",
    );
    verify_huygens_split_gains(etr_a.ensemble(), etr_a.node_impurities(), 1, 1e-12, "ETReg");
    assert_eq!(etr_a.into_ensemble().num_trees(), 8);

    // 6. ExtraTreesClassifier
    let etc_a = ExtraTreesClassifier::new(et_cfg, ClassificationCriterion::Gini)
        .unwrap()
        .fit_block_f64_with_pool(block, &y_clf, ForestFitOptions::new(), &pool)
        .unwrap();
    let etc_q = ExtraTreesClassifier::new(et_cfg, ClassificationCriterion::Gini)
        .unwrap()
        .fit_quantized_f64_with_pool(&qd, &mappers, &y_clf, None, &pool)
        .unwrap();
    assert_bits_eq(
        &etc_a.predict_proba_row_major_f64(view).unwrap(),
        &etc_q.predict_proba_row_major_f64(view).unwrap(),
        "ETClf quantized_with_pool",
    );
    verify_huygens_split_gains(etc_a.ensemble(), etc_a.node_impurities(), 3, 1e-12, "ETClf");
    assert_eq!(etc_a.into_ensemble().num_trees(), 24);

    // 7. IsolationForest
    let iso_cfg = IsolationForestConfig::default()
        .with_n_trees(8)
        .with_threads(2)
        .with_seed(99);
    let iso_a = IsolationForest::new(iso_cfg)
        .unwrap()
        .fit_block(block)
        .unwrap();
    let iso_b = IsolationForest::new(iso_cfg)
        .unwrap()
        .fit_block_with_pool(block, &pool)
        .unwrap();
    assert_bits_eq(
        &iso_a.anomaly_score_row_major_f64(view).unwrap(),
        &iso_b.anomaly_score_row_major_f64(view).unwrap(),
        "Iso with_pool",
    );
    assert_eq!(iso_a.into_ensemble().num_trees(), 8);
}

fn audit_p0_1_f32_leaf_membership_zero_ulp_parity_and_pure_constant_leaf_impurity() {
    let n_rows = 128usize;
    let n_cols = 4usize;
    let (x, y_reg_raw) = make_reg_data_f64(n_rows, n_cols, 0xA001);
    let (_, y_bin) = make_clf_data_f64(n_rows, n_cols, 2, 0xA001);
    // Add a non-f32-exact f64 offset and uneven non-dyadic f64 weights.
    let y_reg: Vec<f64> = y_reg_raw
        .iter()
        .map(|&v| v + 0.123456789012345_f64)
        .collect();
    let weights: Vec<f64> = (0..n_rows)
        .map(|i| 0.7 + (i % 7) as f64 * 0.314159265358979)
        .collect();
    let view = RowMajorView::try_new(&x, n_rows, n_cols).unwrap();
    let block = RowBlockView::from(view);

    // 1. Regression: leaf_membership=false vs true under default GradHessPrecision::F32 -> 0 ULP!
    let cfg_reg_false = RandomForestConfig::default()
        .with_n_trees(12)
        .with_max_depth(5)
        .with_oob_score(true)
        .with_leaf_membership(false)
        .with_grad_hess_precision(GradHessPrecision::F32)
        .with_threads(2)
        .with_seed(42);
    let cfg_reg_true = cfg_reg_false.with_leaf_membership(true);
    let rf_false = RandomForestRegressor::new(cfg_reg_false)
        .unwrap()
        .fit_block_f64(
            block,
            &y_reg,
            ForestFitOptions::new().with_sample_weight_f64(&weights),
        )
        .unwrap();
    let rf_true = RandomForestRegressor::new(cfg_reg_true)
        .unwrap()
        .fit_block_f64(
            block,
            &y_reg,
            ForestFitOptions::new().with_sample_weight_f64(&weights),
        )
        .unwrap();

    assert_bits_eq(
        &rf_false.predict_row_major_f64(view).unwrap(),
        &rf_true.predict_row_major_f64(view).unwrap(),
        "F32 leaf_membership false==true reg predict",
    );
    assert_bits_eq(
        rf_false.oob_predictions().unwrap(),
        rf_true.oob_predictions().unwrap(),
        "F32 leaf_membership false==true reg oob_predictions",
    );
    assert_eq!(
        rf_false.oob_score().unwrap().to_bits(),
        rf_true.oob_score().unwrap().to_bits()
    );
    assert_bits_eq(
        rf_false.node_impurities(),
        rf_true.node_impurities(),
        "F32 leaf_membership false==true reg node_impurities",
    );
    assert_eq!(
        rf_false.ensemble().to_arbor_bytes(),
        rf_true.ensemble().to_arbor_bytes(),
        "F32 leaf_membership false==true reg .arbor bytes"
    );

    // 2. Binary classification: leaf_membership=false vs true under F32 -> 0 ULP!
    let rf_c_false = RandomForestClassifier::new(cfg_reg_false, ClassificationCriterion::Gini)
        .unwrap()
        .fit_block_f64(
            block,
            &y_bin,
            ForestFitOptions::new().with_sample_weight_f64(&weights),
        )
        .unwrap();
    let rf_c_true = RandomForestClassifier::new(cfg_reg_true, ClassificationCriterion::Gini)
        .unwrap()
        .fit_block_f64(
            block,
            &y_bin,
            ForestFitOptions::new().with_sample_weight_f64(&weights),
        )
        .unwrap();
    assert_bits_eq(
        &rf_c_false.predict_proba_row_major_f64(view).unwrap(),
        &rf_c_true.predict_proba_row_major_f64(view).unwrap(),
        "F32 leaf_membership false==true bin predict_proba",
    );
    assert_bits_eq(
        rf_c_false.oob_decision_function().unwrap(),
        rf_c_true.oob_decision_function().unwrap(),
        "F32 leaf_membership false==true bin oob",
    );
    assert_bits_eq(
        rf_c_false.node_impurities(),
        rf_c_true.node_impurities(),
        "F32 leaf_membership false==true bin node_impurities",
    );
    assert_eq!(
        rf_c_false.ensemble().to_arbor_bytes(),
        rf_c_true.ensemble().to_arbor_bytes(),
        "F32 leaf_membership false==true bin .arbor bytes"
    );

    // 3. Pure constant non-f32-exact f64 targets under F32 + leaf_membership=false:
    //    - Pure constant stump: exact 0.0 impurity.
    //    - Two-leaf step with non-f32-exact constants: leaf impurity < 1e-30 (O(f64::EPSILON^2),
    //      not O(f32::EPSILON^2) ~ 1e-14).
    let x_step: Vec<f64> = (0..32).map(|i| if i < 16 { 0.0 } else { 1.0 }).collect();
    let v_step = RowMajorView::try_new(&x_step, 32, 1).unwrap();
    let y_const = vec![1.123456789012345_f64; 32];
    let cart_const = CartRegressor::new(
        CartConfig::default()
            .with_max_depth(2)
            .with_min_samples_leaf(1)
            .with_leaf_membership(false)
            .with_grad_hess_precision(GradHessPrecision::F32),
    )
    .unwrap()
    .fit_row_major_f64(v_step, &y_const)
    .unwrap();
    assert_eq!(cart_const.tree_node_impurities(0).unwrap()[0], 0.0);

    let y_step: Vec<f64> = (0..32)
        .map(|i| {
            if i < 16 {
                1.123456789012345_f64
            } else {
                2.987654321098765_f64
            }
        })
        .collect();
    let cart_step = CartRegressor::new(
        CartConfig::default()
            .with_max_depth(2)
            .with_min_samples_leaf(1)
            .with_leaf_membership(false)
            .with_grad_hess_precision(GradHessPrecision::F32),
    )
    .unwrap()
    .fit_row_major_f64(v_step, &y_step)
    .unwrap();
    let tree = &cart_step.ensemble().flat_trees().unwrap()[0];
    let imp = cart_step.tree_node_impurities(0).unwrap();
    assert_eq!(tree.num_leaves(), 2);
    for (nid, node) in tree.nodes().iter().enumerate() {
        if node.is_leaf() {
            assert!(
                imp[nid] < 1e-30,
                "pure non-f32-exact constant leaf {nid} under F32 must have < 1e-30 impurity, got {:e}",
                imp[nid]
            );
        }
    }
}

// =========================================================================
// M1 Regression & Independent Scalar Oracle Parity:
// Multiclass Histogram RF / ET / CART with NaN missingness (`K = 2, 3, 7, 32`)
// and adversarial sample-weight scales (`1e-50`, `1e13`, subnormals).
// =========================================================================

fn make_multiclass_missing_data_f64(
    n_rows: usize,
    n_num_cols: usize,
    n_cat_cols: usize,
    n_classes: usize,
    nan_rate: f64,
    seed: u64,
) -> (Vec<f64>, Vec<f64>, Vec<FeatureKind>) {
    let n_cols = n_num_cols + n_cat_cols;
    let mut rng = seed;
    let mut x = vec![0.0_f64; n_rows * n_cols];
    let mut y = vec![0.0_f64; n_rows];
    let mut kinds = Vec::with_capacity(n_cols);
    for _ in 0..n_num_cols {
        kinds.push(FeatureKind::Numerical);
    }
    for _ in 0..n_cat_cols {
        kinds.push(FeatureKind::Categorical { cardinality: 6 });
    }

    for (r, y_slot) in y.iter_mut().enumerate() {
        let base = r * n_cols;
        let mut score = 0.0_f64;
        for c in 0..n_num_cols {
            let u = 0.5 * (lcg_next(&mut rng) + 1.0);
            if u < nan_rate {
                x[base + c] = f64::NAN;
            } else {
                let v = lcg_next(&mut rng) * 2.5;
                x[base + c] = v;
                if c == 0 {
                    score += 2.2 * v;
                } else if c == 1 {
                    score -= 1.5 * v;
                } else if c == 2 {
                    score += 0.8 * v;
                }
            }
        }
        for c in 0..n_cat_cols {
            let u = 0.5 * (lcg_next(&mut rng) + 1.0);
            if u < nan_rate {
                x[base + n_num_cols + c] = f64::NAN;
            } else {
                let cat = ((0.5 * (lcg_next(&mut rng) + 1.0) * 6.0).floor() as usize).min(5);
                x[base + n_num_cols + c] = cat as f64;
                score += ((cat as f64) - 2.5) * 0.45;
            }
        }
        // Guarantee every class 0..n_classes appears cleanly even for K=32.
        let cls = if r < n_classes {
            r
        } else {
            let norm = (score + 5.0) / 10.0;
            let bucket = (norm.clamp(0.0, 0.999_999) * (n_classes as f64)).floor() as usize;
            bucket.min(n_classes - 1)
        };
        *y_slot = cls as f64;
    }
    (x, y, kinds)
}

/// Completely independent naive scalar impurity oracle (zero shared library impurity/split helpers).
fn naive_scalar_impurity(class_w: &[f64], criterion: ClassificationCriterion) -> f64 {
    let w_total: f64 = class_w.iter().copied().sum();
    if w_total <= 0.0 {
        return 0.0;
    }
    match criterion {
        ClassificationCriterion::Gini => {
            let mut sum_sq = 0.0_f64;
            for &wc in class_w {
                let p = wc / w_total;
                sum_sq += p * p;
            }
            (1.0 - sum_sq).max(0.0)
        }
        ClassificationCriterion::Entropy => {
            let mut h = 0.0_f64;
            for &wc in class_w {
                if wc > 0.0 {
                    let p = wc / w_total;
                    h -= p * p.log2();
                }
            }
            h.max(0.0)
        }
        ClassificationCriterion::EntropyLn => {
            let mut h = 0.0_f64;
            for &wc in class_w {
                if wc > 0.0 {
                    let p = wc / w_total;
                    h -= p * p.ln();
                }
            }
            h.max(0.0)
        }
    }
}

/// Independent brute-force depth-1 numerical + categorical (exact `m <= 6` subsets) histogram
/// split oracle over a quantized dataset, never calling any library impurity or split helper.
fn independent_oracle_best_depth1_split(
    qd: &QuantizedDataset,
    y: &[f64],
    weights: &[f64],
    n_classes: usize,
    criterion: ClassificationCriterion,
    min_samples_leaf: u32,
) -> Option<(u32, bool, u16, u64, bool, f64)> {
    let n_rows = qd.n_rows();
    let n_cols = qd.column_metas().len();
    let mut parent_cw = vec![0.0_f64; n_classes];
    for r in 0..n_rows {
        parent_cw[y[r] as usize] += weights[r];
    }
    let parent_w: f64 = parent_cw.iter().copied().sum();
    let parent_imp = naive_scalar_impurity(&parent_cw, criterion);

    // (feature, is_cat, threshold_or_low_bin, cat_mask, default_left, gain)
    let mut best: Option<(u32, bool, u16, u64, bool, f64)> = None;

    for f in 0..n_cols {
        let meta = qd.column_meta(f).unwrap();
        let nb = usize::from(meta.num_bins);
        if nb < 2 {
            continue;
        }
        let mut bin_cw = vec![vec![0.0_f64; n_classes]; nb];
        let mut bin_cnt = vec![0u32; nb];
        for r in 0..n_rows {
            let b = usize::from(qd.bin_at(r, f).unwrap());
            bin_cw[b][y[r] as usize] += weights[r];
            bin_cnt[b] += 1;
        }
        let k_fin = usize::from(meta.num_non_missing_bins());
        let (miss_cw, miss_cnt) = match meta.missing_bin {
            Some(mb) => (bin_cw[usize::from(mb)].clone(), bin_cnt[usize::from(mb)]),
            None => (vec![0.0_f64; n_classes], 0u32),
        };

        let mut consider = |is_cat: bool,
                            thr: u16,
                            cat_mask: u64,
                            l_cw: &[f64],
                            l_cnt: u32,
                            r_cw: &[f64],
                            r_cnt: u32,
                            default_left: bool| {
            if l_cnt < min_samples_leaf || r_cnt < min_samples_leaf {
                return;
            }
            let w_l: f64 = l_cw.iter().copied().sum();
            let w_r: f64 = r_cw.iter().copied().sum();
            if w_l <= 0.0 || w_r <= 0.0 {
                return;
            }
            let imp_l = naive_scalar_impurity(l_cw, criterion);
            let imp_r = naive_scalar_impurity(r_cw, criterion);
            let gain = ((parent_w * parent_imp - w_l * imp_l - w_r * imp_r) / parent_w).max(0.0);
            if gain <= 1e-15 {
                return;
            }
            let better = match best {
                None => true,
                Some((_, _, _, _, _, prev_gain)) => gain > prev_gain + 1e-13,
            };
            if better {
                best = Some((f as u32, is_cat, thr, cat_mask, default_left, gain));
            }
        };

        match meta.kind {
            FeatureKind::Numerical => {
                for cut in 0..k_fin.saturating_sub(1) {
                    let mut pref_cw = vec![0.0_f64; n_classes];
                    let mut suf_cw = vec![0.0_f64; n_classes];
                    let mut pref_cnt = 0u32;
                    let mut suf_cnt = 0u32;
                    for b in 0..k_fin {
                        if b <= cut {
                            pref_cnt += bin_cnt[b];
                            for c in 0..n_classes {
                                pref_cw[c] += bin_cw[b][c];
                            }
                        } else {
                            suf_cnt += bin_cnt[b];
                            for c in 0..n_classes {
                                suf_cw[c] += bin_cw[b][c];
                            }
                        }
                    }
                    if pref_cnt == 0 || suf_cnt == 0 {
                        continue;
                    }
                    if miss_cnt > 0 {
                        let mut l_plus = pref_cw.clone();
                        for c in 0..n_classes {
                            l_plus[c] += miss_cw[c];
                        }
                        consider(
                            false,
                            cut as u16,
                            0,
                            &l_plus,
                            pref_cnt + miss_cnt,
                            &suf_cw,
                            suf_cnt,
                            true,
                        );
                        let mut r_plus = suf_cw.clone();
                        for c in 0..n_classes {
                            r_plus[c] += miss_cw[c];
                        }
                        consider(
                            false,
                            cut as u16,
                            0,
                            &pref_cw,
                            pref_cnt,
                            &r_plus,
                            suf_cnt + miss_cnt,
                            false,
                        );
                    } else {
                        consider(
                            false,
                            cut as u16,
                            0,
                            &pref_cw,
                            pref_cnt,
                            &suf_cw,
                            suf_cnt,
                            pref_cnt >= suf_cnt,
                        );
                    }
                }
            }
            FeatureKind::Categorical { .. } => {
                let active: Vec<usize> = (0..k_fin).filter(|&b| bin_cnt[b] > 0).collect();
                if active.len() < 2 || active.len() > 8 {
                    continue;
                }
                let n_subsets = 1usize << (active.len() - 1);
                for mask_idx in 1..n_subsets {
                    let mut l_cw = vec![0.0_f64; n_classes];
                    let mut r_cw = vec![0.0_f64; n_classes];
                    let mut l_cnt = 0u32;
                    let mut r_cnt = 0u32;
                    let mut cat_mask = 0u64;
                    let mut low_bin = u16::MAX;
                    for (bit, &b) in active.iter().enumerate() {
                        if (mask_idx & (1usize << bit)) != 0 {
                            l_cnt += bin_cnt[b];
                            cat_mask |= 1u64 << b;
                            low_bin = low_bin.min(b as u16);
                            for c in 0..n_classes {
                                l_cw[c] += bin_cw[b][c];
                            }
                        } else {
                            r_cnt += bin_cnt[b];
                            for c in 0..n_classes {
                                r_cw[c] += bin_cw[b][c];
                            }
                        }
                    }
                    if miss_cnt > 0 {
                        let mut l_plus = l_cw.clone();
                        for c in 0..n_classes {
                            l_plus[c] += miss_cw[c];
                        }
                        consider(
                            true,
                            low_bin,
                            cat_mask,
                            &l_plus,
                            l_cnt + miss_cnt,
                            &r_cw,
                            r_cnt,
                            true,
                        );
                        let mut r_plus = r_cw.clone();
                        for c in 0..n_classes {
                            r_plus[c] += miss_cw[c];
                        }
                        consider(
                            true,
                            low_bin,
                            cat_mask,
                            &l_cw,
                            l_cnt,
                            &r_plus,
                            r_cnt + miss_cnt,
                            false,
                        );
                    } else {
                        consider(
                            true,
                            low_bin,
                            cat_mask,
                            &l_cw,
                            l_cnt,
                            &r_cw,
                            r_cnt,
                            l_cnt >= r_cnt,
                        );
                    }
                }
            }
        }
    }
    best
}

fn multiclass_hist_missing_independent_scalar_oracle_k2_k3_k7_k32() {
    let pool = ThreadPool::new(2).unwrap();
    let bin_cfg = BinningConfig {
        max_bin: 32,
        ..BinningConfig::default()
    };
    let det_cfg = DeterminismConfig {
        seed: 0x0AAC_1E01,
        deterministic: true,
        ..DeterminismConfig::default()
    };

    for &k in &[2usize, 3, 7, 32] {
        let n_rows = if k == 32 { 384 } else { 256 };
        let (x, y, kinds) =
            make_multiclass_missing_data_f64(n_rows, 4, 2, k, 0.22, 0xA100 + k as u64);
        let weights: Vec<f64> = (0..n_rows)
            .map(|r| 0.5 + ((r * 13 + 7) % 11) as f64 * 0.25)
            .collect();
        let view = RowMajorView::try_new(&x, n_rows, 6).unwrap();
        let (qd, mappers) =
            QuantizedDataset::from_row_major_f64(view, &kinds, &bin_cfg, &det_cfg, &pool).unwrap();

        for &criterion in &[
            ClassificationCriterion::Gini,
            ClassificationCriterion::Entropy,
            ClassificationCriterion::EntropyLn,
        ] {
            let oracle = independent_oracle_best_depth1_split(&qd, &y, &weights, k, criterion, 4)
                .expect("oracle must find a valid depth-1 split");
            let (o_feat, o_is_cat, o_bin, _o_mask, o_def_left, o_gain) = oracle;

            let cfg_1t = CartConfig::default()
                .with_split_strategy(SplitStrategy::Histogram)
                .with_max_depth(1)
                .with_min_samples_leaf(4)
                .with_binning(bin_cfg)
                .with_threads(1)
                .with_seed(17);
            let cfg_4t = cfg_1t.with_threads(4);

            let m1 = CartClassifier::new(cfg_1t, criterion)
                .unwrap()
                .fit_quantized_targets_with_pool(
                    &qd,
                    &mappers,
                    FloatSlice::F64(&y),
                    Some(FloatSlice::F64(&weights)),
                    &ThreadPool::new(1).unwrap(),
                )
                .unwrap();
            let m4 = CartClassifier::new(cfg_4t, criterion)
                .unwrap()
                .fit_quantized_targets_with_pool(
                    &qd,
                    &mappers,
                    FloatSlice::F64(&y),
                    Some(FloatSlice::F64(&weights)),
                    &ThreadPool::new(4).unwrap(),
                )
                .unwrap();

            // 0-ULP 1T == 4T determinism
            let p1 = m1.predict_proba_row_major_f64(view).unwrap();
            let p4 = m4.predict_proba_row_major_f64(view).unwrap();
            assert_bits_eq(&p1, &p4, &format!("CART K={k} {criterion:?} 1T==4T"));

            let root = &m1.ensemble().flat_trees().unwrap()[0].nodes()[0];
            let root_stat = &m1.ensemble().flat_trees().unwrap()[0].stats().unwrap()[0];
            assert!(!root.is_leaf(), "K={k} {criterion:?}: root must split");
            assert!(
                (root_stat.split_gain - o_gain).abs() <= 1e-11 * o_gain.max(1.0),
                "K={k} {criterion:?}: split_gain mismatch model={:.16e} oracle={:.16e}",
                root_stat.split_gain,
                o_gain
            );
            assert_eq!(
                root.feature, o_feat,
                "K={k} {criterion:?}: feature mismatch"
            );
            assert_eq!(
                root.is_categorical(),
                o_is_cat,
                "K={k} {criterion:?}: kind mismatch"
            );
            assert_eq!(
                root.default_left(),
                o_def_left,
                "K={k} {criterion:?}: default_left mismatch"
            );
            if !o_is_cat {
                let expected_thr = mappers
                    .get(o_feat as usize)
                    .unwrap()
                    .numerical_upper_bounds()
                    .unwrap()[usize::from(o_bin)];
                assert_eq!(
                    root.threshold().to_bits(),
                    expected_thr.to_bits(),
                    "K={k} {criterion:?}: threshold mismatch"
                );
            }

            // Verify every row's predicted probabilities sum to 1.0 and are finite in [0, 1].
            for r in 0..n_rows {
                let row_p = &p1[r * k..(r + 1) * k];
                let sum_p: f64 = row_p.iter().copied().sum();
                assert!(
                    (sum_p - 1.0).abs() < 1e-12,
                    "K={k} {criterion:?} row {r}: prob sum {sum_p}"
                );
                for &pv in row_p {
                    assert!(pv.is_finite() && (0.0..=1.0).contains(&pv));
                }
            }
        }
    }
}

fn multiclass_hist_rf_and_et_missing_nan_zero_ulp_determinism_k2_k3_k7_k32() {
    for &k in &[2usize, 3, 7, 32] {
        let n_rows = if k == 32 { 384 } else { 256 };
        let (x, y, kinds) =
            make_multiclass_missing_data_f64(n_rows, 5, 2, k, 0.20, 0xB200 + k as u64);
        let view = RowMajorView::try_new(&x, n_rows, 7).unwrap();
        let block = RowBlockView::from(view);
        let fit_opts = ForestFitOptions::new().with_feature_kinds(&kinds);

        // RandomForestClassifier (Histogram + OOB)
        let rf_base = RandomForestConfig::default()
            .with_n_trees(12)
            .with_split_strategy(SplitStrategy::Histogram)
            .with_max_depth(6)
            .with_min_samples_leaf(3)
            .with_max_features(MaxFeatures::Sqrt)
            .with_oob_score(true)
            .with_seed(0xC300 + k as u64);

        for &crit in &[
            ClassificationCriterion::Gini,
            ClassificationCriterion::Entropy,
        ] {
            let m1 = RandomForestClassifier::new(rf_base.with_threads(1), crit)
                .unwrap()
                .fit_block_f64(block, &y, fit_opts)
                .unwrap();
            let m4 = RandomForestClassifier::new(rf_base.with_threads(4), crit)
                .unwrap()
                .fit_block_f64(block, &y, fit_opts)
                .unwrap();

            let p1 = m1.predict_proba_row_major_f64(view).unwrap();
            let p4 = m4.predict_proba_row_major_f64(view).unwrap();
            let mut p_seq = vec![0.0_f64; n_rows * k];
            m1.predict_proba_row_major_f64_seq_into(view, &mut p_seq)
                .unwrap();

            assert_bits_eq(&p1, &p4, &format!("RF hist NaN K={k} {crit:?} 1T==4T"));
            assert_bits_eq(&p1, &p_seq, &format!("RF hist NaN K={k} {crit:?} seq==1T"));
            assert_bits_eq(
                m1.oob_decision_function().unwrap(),
                m4.oob_decision_function().unwrap(),
                &format!("RF hist NaN K={k} {crit:?} OOB decision 1T==4T"),
            );
            assert_eq!(
                m1.oob_score().unwrap().to_bits(),
                m4.oob_score().unwrap().to_bits(),
                "RF hist NaN K={k} {crit:?} OOB score 1T==4T"
            );
            assert_bits_eq(
                m1.node_impurities(),
                m4.node_impurities(),
                &format!("RF hist NaN K={k} {crit:?} impurities 1T==4T"),
            );
            assert_eq!(
                m1.ensemble().to_arbor_bytes(),
                m4.ensemble().to_arbor_bytes(),
                "RF hist NaN K={k} {crit:?} .arbor bytes 1T==4T"
            );
            verify_huygens_split_gains(
                m1.ensemble(),
                m1.node_impurities(),
                k,
                1e-11,
                &format!("RF hist NaN K={k} {crit:?}"),
            );
        }

        // ExtraTreesClassifier (Histogram + OOB + EntropyLn)
        let et_base = ExtraTreesConfig::default()
            .with_n_trees(12)
            .with_max_depth(6)
            .with_min_samples_leaf(3)
            .with_max_features(MaxFeatures::Sqrt)
            .with_bootstrap(true)
            .with_oob_score(true)
            .with_seed(0xD400 + k as u64);

        for &crit in &[
            ClassificationCriterion::Gini,
            ClassificationCriterion::EntropyLn,
        ] {
            let e1 = ExtraTreesClassifier::new(et_base.with_threads(1), crit)
                .unwrap()
                .fit_block_f64(block, &y, fit_opts)
                .unwrap();
            let e4 = ExtraTreesClassifier::new(et_base.with_threads(4), crit)
                .unwrap()
                .fit_block_f64(block, &y, fit_opts)
                .unwrap();

            let p1 = e1.predict_proba_row_major_f64(view).unwrap();
            let p4 = e4.predict_proba_row_major_f64(view).unwrap();
            assert_bits_eq(&p1, &p4, &format!("ET hist NaN K={k} {crit:?} 1T==4T"));
            assert_bits_eq(
                e1.oob_decision_function().unwrap(),
                e4.oob_decision_function().unwrap(),
                &format!("ET hist NaN K={k} {crit:?} OOB decision 1T==4T"),
            );
            assert_eq!(
                e1.ensemble().to_arbor_bytes(),
                e4.ensemble().to_arbor_bytes(),
                "ET hist NaN K={k} {crit:?} .arbor bytes 1T==4T"
            );
            verify_huygens_split_gains(
                e1.ensemble(),
                e1.node_impurities(),
                k,
                1e-11,
                &format!("ET hist NaN K={k} {crit:?}"),
            );
        }
    }
}

fn multiclass_hist_missing_adversarial_weight_scales_1e_50_1e13_and_subnormals() {
    for &k in &[3usize, 7, 32] {
        let n_rows = if k == 32 { 320 } else { 224 };
        let (x, y, kinds) =
            make_multiclass_missing_data_f64(n_rows, 4, 2, k, 0.22, 0xE500 + k as u64);
        let view = RowMajorView::try_new(&x, n_rows, 6).unwrap();
        let block = RowBlockView::from(view);

        let base_weights: Vec<f64> = (0..n_rows)
            .map(|r| 0.5 + ((r * 7 + 3) % 9) as f64 * 0.25)
            .collect();

        let rf_cfg = RandomForestConfig::default()
            .with_n_trees(8)
            .with_split_strategy(SplitStrategy::Histogram)
            .with_max_depth(5)
            .with_min_samples_leaf(3)
            .with_max_features(MaxFeatures::Sqrt)
            .with_oob_score(true)
            .with_grad_hess_precision(GradHessPrecision::F64)
            .with_seed(0xF600 + k as u64);

        let m_unit =
            RandomForestClassifier::new(rf_cfg.with_threads(2), ClassificationCriterion::Gini)
                .unwrap()
                .fit_block_f64(
                    block,
                    &y,
                    ForestFitOptions::new()
                        .with_feature_kinds(&kinds)
                        .with_sample_weight_f64(&base_weights),
                )
                .unwrap();
        let p_unit = m_unit.predict_proba_row_major_f64(view).unwrap();

        // 1. Exact power-of-2 extreme scales (~1e-50, ~1e-40 f32-subnormal, ~1.76e13):
        //    mantissas are bit-exact in IEEE-754, so the entire forest must be 0-ULP scale-invariant.
        for &pow2_scale in &[2.0_f64.powi(-166), 2.0_f64.powi(-133), 2.0_f64.powi(44)] {
            let scaled_w: Vec<f64> = base_weights.iter().map(|&w| w * pow2_scale).collect();
            let opts = ForestFitOptions::new()
                .with_feature_kinds(&kinds)
                .with_sample_weight_f64(&scaled_w);

            let m1 =
                RandomForestClassifier::new(rf_cfg.with_threads(1), ClassificationCriterion::Gini)
                    .unwrap()
                    .fit_block_f64(block, &y, opts)
                    .unwrap();
            let m4 =
                RandomForestClassifier::new(rf_cfg.with_threads(4), ClassificationCriterion::Gini)
                    .unwrap()
                    .fit_block_f64(block, &y, opts)
                    .unwrap();

            let p1 = m1.predict_proba_row_major_f64(view).unwrap();
            let p4 = m4.predict_proba_row_major_f64(view).unwrap();
            assert_bits_eq(
                &p1,
                &p4,
                &format!("RF hist NaN K={k} pow2_scale={pow2_scale:e} 1T==4T"),
            );
            assert_bits_eq(
                &p_unit,
                &p1,
                &format!("RF hist NaN K={k} pow2_scale={pow2_scale:e} == unit"),
            );
            assert!(m1.oob_score().unwrap().is_finite());
        }

        // 2. Decimal extreme scales (`1e-50`, `1e-40`, `1e13`): verify 0-ULP 1T == 4T determinism,
        //    finite valid probabilities, Huygens split-gain identity, and depth-1 CART invariance.
        let cart_cfg = CartConfig::default()
            .with_split_strategy(SplitStrategy::Histogram)
            .with_max_depth(1)
            .with_min_samples_leaf(3)
            .with_threads(2)
            .with_seed(0xF650 + k as u64);
        let cart_unit = CartClassifier::new(cart_cfg, ClassificationCriterion::Gini)
            .unwrap()
            .fit_block_f64(
                block,
                &y,
                ForestFitOptions::new()
                    .with_feature_kinds(&kinds)
                    .with_sample_weight_f64(&base_weights),
            )
            .unwrap();
        let cart_p_unit = cart_unit.predict_proba_row_major_f64(view).unwrap();

        for &scale in &[1.0e-50_f64, 1.0e-40_f64, 1.0e13_f64] {
            let scaled_w: Vec<f64> = base_weights.iter().map(|&w| w * scale).collect();
            let opts = ForestFitOptions::new()
                .with_feature_kinds(&kinds)
                .with_sample_weight_f64(&scaled_w);

            let m1 =
                RandomForestClassifier::new(rf_cfg.with_threads(1), ClassificationCriterion::Gini)
                    .unwrap()
                    .fit_block_f64(block, &y, opts)
                    .unwrap();
            let m4 =
                RandomForestClassifier::new(rf_cfg.with_threads(4), ClassificationCriterion::Gini)
                    .unwrap()
                    .fit_block_f64(block, &y, opts)
                    .unwrap();

            let p1 = m1.predict_proba_row_major_f64(view).unwrap();
            let p4 = m4.predict_proba_row_major_f64(view).unwrap();
            assert_bits_eq(
                &p1,
                &p4,
                &format!("RF hist NaN K={k} scale={scale:e} 1T==4T"),
            );
            assert!(m1.oob_score().unwrap().is_finite());
            for r in 0..n_rows {
                let row_p = &p1[r * k..(r + 1) * k];
                let s: f64 = row_p.iter().copied().sum();
                assert!(
                    (s - 1.0).abs() < 1e-12,
                    "K={k} scale={scale:e} row {r}: sum={s}"
                );
                for &pv in row_p {
                    assert!(pv.is_finite() && (0.0..=1.0).contains(&pv));
                }
            }
            verify_huygens_split_gains(
                m1.ensemble(),
                m1.node_impurities(),
                k,
                1e-11,
                &format!("RF hist NaN K={k} scale={scale:e}"),
            );

            let cart_scaled = CartClassifier::new(cart_cfg, ClassificationCriterion::Gini)
                .unwrap()
                .fit_block_f64(block, &y, opts)
                .unwrap();
            let cart_p_scaled = cart_scaled.predict_proba_row_major_f64(view).unwrap();
            for (idx, (&pu, &ps)) in cart_p_unit.iter().zip(cart_p_scaled.iter()).enumerate() {
                assert!(
                    ps.is_finite() && (pu - ps).abs() < 1e-12,
                    "CART K={k} scale={scale:e} idx={idx}: unit={pu:.16e} scaled={ps:.16e}"
                );
            }
        }

        // 3. True f64 subnormal weights (`5.0e-315`) mixed with normal `1.0` weights:
        //    exercises subnormal + subnormal and subnormal + normal class-weight addition in
        //    `eval_mc_split_with_missing_{numerical,categorical}` with zero NaN leaks and
        //    0-ULP 1T == 4T determinism.
        let subnormal = 5.0e-315_f64;
        assert!(subnormal.is_subnormal());
        let mixed_sub_w: Vec<f64> = (0..n_rows)
            .map(|r| if r % 3 == 0 { subnormal } else { 1.0 })
            .collect();
        let opts_sub = ForestFitOptions::new()
            .with_feature_kinds(&kinds)
            .with_sample_weight_f64(&mixed_sub_w);

        let ms1 =
            RandomForestClassifier::new(rf_cfg.with_threads(1), ClassificationCriterion::Entropy)
                .unwrap()
                .fit_block_f64(block, &y, opts_sub)
                .unwrap();
        let ms4 =
            RandomForestClassifier::new(rf_cfg.with_threads(4), ClassificationCriterion::Entropy)
                .unwrap()
                .fit_block_f64(block, &y, opts_sub)
                .unwrap();
        let ps1 = ms1.predict_proba_row_major_f64(view).unwrap();
        let ps4 = ms4.predict_proba_row_major_f64(view).unwrap();
        assert_bits_eq(
            &ps1,
            &ps4,
            &format!("RF hist NaN K={k} mixed-subnormal 1T==4T"),
        );
        for r in 0..n_rows {
            let row_p = &ps1[r * k..(r + 1) * k];
            let s: f64 = row_p.iter().copied().sum();
            assert!(
                (s - 1.0).abs() < 1e-12,
                "K={k} mixed-subnormal row {r}: sum={s}"
            );
            for &pv in row_p {
                assert!(pv.is_finite() && (0.0..=1.0).contains(&pv));
            }
        }
    }
}

/// Independent naive scalar oracle traversing `ensemble.flat_trees().unwrap()` directly from first principles
/// with zero shared fast-path helpers (`AGENTS.md` §4).
fn naive_scalar_eval_ensemble_row(ens: &TreeEnsemble, row: &[f64]) -> Vec<f64> {
    let k = ens.num_outputs();
    let mut out = ens.base_scores().to_vec();
    for (t_idx, tree) in ens.flat_trees().unwrap().iter().enumerate() {
        let nodes = tree.nodes();
        let bitsets = tree.cat_bitsets();
        let mut idx = 0usize;
        let leaf_val = loop {
            let node = &nodes[idx];
            if node.is_leaf() {
                break node.leaf_value();
            }
            let val = row[node.feature as usize];
            let go_left = if node.is_categorical() {
                if val.is_nan() {
                    node.default_left()
                } else {
                    let v = if val == 0.0 { 0.0 } else { val };
                    assert_eq!(v.fract(), 0.0);
                    if v < 0.0 || v > f64::from(u32::MAX) {
                        if node.is_cat_right_bitset() {
                            true
                        } else {
                            node.default_left()
                        }
                    } else {
                        let code = v as u32;
                        let w = (code >> 6) as usize;
                        if node.is_cat_right_bitset() {
                            let in_right = w < usize::from(node.cat_bitset_words)
                                && ((bitsets[node.cat_bitset_offset as usize + w] >> (code & 63))
                                    & 1)
                                    != 0;
                            !in_right
                        } else if w >= usize::from(node.cat_bitset_words) {
                            node.default_left()
                        } else {
                            ((bitsets[node.cat_bitset_offset as usize + w] >> (code & 63)) & 1) != 0
                        }
                    }
                }
            } else {
                let is_missing = val.is_nan()
                    || (node.is_zero_as_missing() && val.abs() <= LGB_ZERO_AS_MISSING_THRESHOLD);
                if is_missing {
                    node.default_left()
                } else if node.is_strict_lt() {
                    val < node.threshold()
                } else {
                    val <= node.threshold()
                }
            };
            idx = if go_left {
                node.left_child as usize
            } else {
                node.right_child() as usize
            };
        };
        out[t_idx % k] += leaf_val;
    }
    out
}

fn make_k_class_data_f64(
    n_rows: usize,
    n_cols: usize,
    n_classes: usize,
    seed: u64,
) -> (Vec<f64>, Vec<f64>) {
    let mut rng = seed;
    let mut x = vec![0.0_f64; n_rows * n_cols];
    let mut y = vec![0.0_f64; n_rows];
    for r in 0..n_rows {
        for c in 0..n_cols {
            x[r * n_cols + c] = lcg_next(&mut rng);
        }
        let s = 1.6 * x[r * n_cols] - 1.1 * x[r * n_cols + 1 % n_cols]
            + 0.7 * x[r * n_cols + 2 % n_cols];
        // Map score linearly across `0..n_classes` and guarantee all classes appear.
        let bucket = (((s + 3.4) / 6.8) * n_classes as f64).floor() as isize;
        let cls = if r < n_classes {
            r
        } else {
            bucket.clamp(0, (n_classes - 1) as isize) as usize
        };
        y[r] = cls as f64;
    }
    (x, y)
}

fn multiclass_predict_proba_independent_naive_scalar_oracle_all_layouts_and_threads() {
    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(4).unwrap();
    let pool14 = ThreadPool::new(14).unwrap();

    for &k in &[3usize, 4, 7] {
        let n_fit = 640usize;
        let n_eval = 520usize;
        let n_num = 10usize;
        let n_cat = 2usize;
        let n_cols = n_num + n_cat;

        // 1. Pure-numerical deep (max_depth = 12) RF (Hist & Exact) and ExtraTrees classifiers.
        let (x_fit_num, y_fit_num) = make_k_class_data_f64(n_fit, n_cols, k, 0xA1B0 + k as u64);
        let (mut x_eval_num64, _) = make_k_class_data_f64(n_eval, n_cols, k, 0xA2B0 + k as u64);
        // Inject NaNs and -0.0 into evaluation matrix to exercise missing routing & sign bits.
        for (i, v) in x_eval_num64.iter_mut().enumerate() {
            if i % 37 == 0 {
                *v = f64::NAN;
            } else if i % 41 == 0 {
                *v = -0.0;
            }
        }
        let x_eval_num32: Vec<f32> = x_eval_num64.iter().map(|&v| v as f32).collect();
        let x_eval_num64_from_f32: Vec<f64> = x_eval_num32.iter().map(|&v| f64::from(v)).collect();

        let fit_view = RowMajorView::try_new(&x_fit_num, n_fit, n_cols).unwrap();
        let rf_hist = RandomForestClassifier::new(
            RandomForestConfig::default()
                .with_n_trees(24)
                .with_split_strategy(SplitStrategy::Histogram)
                .with_max_depth(12)
                .with_min_samples_leaf(2)
                .with_threads(4)
                .with_seed(0xC100 + k as u64),
            ClassificationCriterion::Gini,
        )
        .unwrap()
        .fit_row_major_f64(fit_view, &y_fit_num)
        .unwrap();

        let rf_exact = RandomForestClassifier::new(
            RandomForestConfig::default()
                .with_n_trees(12)
                .with_split_strategy(SplitStrategy::Exact)
                .with_max_depth(10)
                .with_min_samples_leaf(2)
                .with_threads(4)
                .with_seed(0xC200 + k as u64),
            ClassificationCriterion::EntropyLn,
        )
        .unwrap()
        .fit_row_major_f64(fit_view, &y_fit_num)
        .unwrap();

        let et_hist = ExtraTreesClassifier::new(
            ExtraTreesConfig::default()
                .with_n_trees(24)
                .with_max_depth(12)
                .with_min_samples_leaf(2)
                .with_threads(4)
                .with_seed(0xC300 + k as u64),
            ClassificationCriterion::Gini,
        )
        .unwrap()
        .fit_row_major_f64(fit_view, &y_fit_num)
        .unwrap();

        // Check batches across micro (1, 16, 32), medium (64, 128), and large (520) regimes.
        for &b in &[1usize, 16, 32, 64, 128, n_eval] {
            let rm32 = RowMajorView::try_new(&x_eval_num32[..b * n_cols], b, n_cols).unwrap();
            let rm64 =
                RowMajorView::try_new(&x_eval_num64_from_f32[..b * n_cols], b, n_cols).unwrap();
            let cm32_p = row_major_to_col_major(&x_eval_num32[..b * n_cols], b, n_cols);
            let cm64_p = row_major_to_col_major(&x_eval_num64_from_f32[..b * n_cols], b, n_cols);
            let cm32 = ColMajorView::try_new(&cm32_p, b, n_cols).unwrap();
            let cm64 = ColMajorView::try_new(&cm64_p, b, n_cols).unwrap();
            let (mut scm32_d, s32) =
                row_major_to_strided_col_major(&x_eval_num32[..b * n_cols], b, n_cols, 5);
            for c in 0..n_cols {
                for pad_r in b..s32 {
                    scm32_d[c * s32 + pad_r] = f32::INFINITY;
                }
            }
            let (mut scm64_d, s64) =
                row_major_to_strided_col_major(&x_eval_num64_from_f32[..b * n_cols], b, n_cols, 7);
            for c in 0..n_cols {
                for pad_r in b..s64 {
                    scm64_d[c * s64 + pad_r] = f64::NEG_INFINITY;
                }
            }
            let scm32 = ColMajorView::try_new_strided(&scm32_d, b, n_cols, s32).unwrap();
            let scm64 = ColMajorView::try_new_strided(&scm64_d, b, n_cols, s64).unwrap();
            let (ip32, idx32, val32) = row_major_to_csr(&x_eval_num32[..b * n_cols], b, n_cols);
            let csr32 = CsrView::try_new(b, n_cols, &ip32, &idx32, &val32).unwrap();
            let (ip64, idx64, val64) =
                row_major_to_csr(&x_eval_num64_from_f32[..b * n_cols], b, n_cols);
            let csr64 = CsrView::try_new(b, n_cols, &ip64, &idx64, &val64).unwrap();

            let views: [(&str, RowBlockView<'_>); 8] = [
                ("rm32", RowBlockView::from(rm32)),
                ("rm64", RowBlockView::from(rm64)),
                ("cm32", RowBlockView::from(cm32)),
                ("cm64", RowBlockView::from(cm64)),
                ("scm32", RowBlockView::from(scm32)),
                ("scm64", RowBlockView::from(scm64)),
                ("csr32", RowBlockView::from(csr32)),
                ("csr64", RowBlockView::from(csr64)),
            ];

            macro_rules! verify_clf_model {
                ($model:expr, $mname:expr) => {{
                    let mut oracle = vec![0.0_f64; b * k];
                    let mut single32 = vec![0.0_f64; k];
                    let mut single64 = vec![0.0_f64; k];
                    for r in 0..b {
                        let r64 = &x_eval_num64_from_f32[r * n_cols..(r + 1) * n_cols];
                        let r32 = &x_eval_num32[r * n_cols..(r + 1) * n_cols];
                        let exp = naive_scalar_eval_ensemble_row($model.ensemble(), r64);
                        oracle[r * k..(r + 1) * k].copy_from_slice(&exp);
                        if b <= 64 || r < 8 || r + 8 >= b {
                            $model
                                .predict_proba_row_f32_into(r32, &mut single32)
                                .unwrap();
                            $model
                                .predict_proba_row_f64_into(r64, &mut single64)
                                .unwrap();
                            assert_bits_eq(
                                &single32,
                                &exp,
                                &format!("{} K={k} B={b} row={r} single_f32", $mname),
                            );
                            assert_bits_eq(
                                &single64,
                                &exp,
                                &format!("{} K={k} B={b} row={r} single_f64", $mname),
                            );
                        }
                    }
                    let mut ens_out = vec![0.0_f64; b * k];
                    $model
                        .ensemble()
                        .predict_block_into(RowBlockView::from(rm32), false, &mut ens_out, &pool4)
                        .unwrap();
                    assert_bits_eq(
                        &ens_out,
                        &oracle,
                        &format!("{} K={k} B={b} ensemble", $mname),
                    );

                    let mut out_seq = vec![0.0_f64; b * k];
                    let mut out_1t = vec![0.0_f64; b * k];
                    let mut out_4t = vec![0.0_f64; b * k];
                    let mut out_14t = vec![0.0_f64; b * k];
                    for (vname, view) in views {
                        $model
                            .predict_proba_block_seq_into(view, &mut out_seq)
                            .unwrap();
                        $model
                            .predict_proba_block_into(view, &mut out_1t, &pool1)
                            .unwrap();
                        $model
                            .predict_proba_block_into(view, &mut out_4t, &pool4)
                            .unwrap();
                        $model
                            .predict_proba_block_into(view, &mut out_14t, &pool14)
                            .unwrap();
                        let tag = format!("{} K={k} B={b} {vname}", $mname);
                        assert_bits_eq(&out_seq, &oracle, &format!("{tag} seq"));
                        assert_bits_eq(&out_1t, &oracle, &format!("{tag} 1T"));
                        assert_bits_eq(&out_4t, &oracle, &format!("{tag} 4T"));
                        assert_bits_eq(&out_14t, &oracle, &format!("{tag} 14T"));
                    }
                }};
            }

            verify_clf_model!(rf_hist, "RF-Hist-d12");
            verify_clf_model!(rf_exact, "RF-Exact-d10");
            verify_clf_model!(et_hist, "ET-Hist-d12");
        }

        // 2. Mixed numerical + categorical + NaN missingness multiclass RF classifier.
        let (x_cat, y_cat, kinds) =
            make_multiclass_missing_data_f64(256, n_num, n_cat, k, 0.18, 0xC400 + k as u64);
        let cat_view = RowMajorView::try_new(&x_cat, 256, n_cols).unwrap();
        let rf_cat = RandomForestClassifier::new(
            RandomForestConfig::default()
                .with_n_trees(16)
                .with_max_depth(8)
                .with_min_samples_leaf(3)
                .with_threads(4)
                .with_seed(0xC500 + k as u64),
            ClassificationCriterion::Gini,
        )
        .unwrap()
        .fit_block_f64(
            RowBlockView::from(cat_view),
            &y_cat,
            ForestFitOptions::new().with_feature_kinds(&kinds),
        )
        .unwrap();

        let mut oracle_cat = vec![0.0_f64; 256 * k];
        for r in 0..256 {
            let exp = naive_scalar_eval_ensemble_row(
                rf_cat.ensemble(),
                &x_cat[r * n_cols..(r + 1) * n_cols],
            );
            oracle_cat[r * k..(r + 1) * k].copy_from_slice(&exp);
        }
        let mut p_seq = vec![0.0_f64; 256 * k];
        let mut p_1t = vec![0.0_f64; 256 * k];
        let mut p_14t = vec![0.0_f64; 256 * k];
        rf_cat
            .predict_proba_block_seq_into(RowBlockView::from(cat_view), &mut p_seq)
            .unwrap();
        rf_cat
            .predict_proba_block_into(RowBlockView::from(cat_view), &mut p_1t, &pool1)
            .unwrap();
        rf_cat
            .predict_proba_block_into(RowBlockView::from(cat_view), &mut p_14t, &pool14)
            .unwrap();
        assert_bits_eq(&p_seq, &oracle_cat, &format!("RF-Cat K={k} seq"));
        assert_bits_eq(&p_1t, &oracle_cat, &format!("RF-Cat K={k} 1T"));
        assert_bits_eq(&p_14t, &oracle_cat, &format!("RF-Cat K={k} 14T"));
    }
}

fn multiclass_predict_proba_zero_alloc_counting_allocator_gate() {
    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(4).unwrap();
    pool1.broadcast(|_, _| {});
    pool4.broadcast(|_, _| {});

    const N_ROWS: usize = 512;
    const N_COLS: usize = 12;

    for &k in &[3usize, 4, 7] {
        let (x64, y) = make_k_class_data_f64(N_ROWS, N_COLS, k, 0xD100 + k as u64);
        let x32: Vec<f32> = x64.iter().map(|&v| v as f32).collect();
        let rm32 = RowMajorView::try_new(&x32, N_ROWS, N_COLS).unwrap();
        let rm64 = RowMajorView::try_new(&x64, N_ROWS, N_COLS).unwrap();
        let (scm32_buf, s32) = row_major_to_strided_col_major(&x32, N_ROWS, N_COLS, 5);
        let scm32 = ColMajorView::try_new_strided(&scm32_buf, N_ROWS, N_COLS, s32).unwrap();
        let (scm64_buf, s64) = row_major_to_strided_col_major(&x64, N_ROWS, N_COLS, 5);
        let scm64 = ColMajorView::try_new_strided(&scm64_buf, N_ROWS, N_COLS, s64).unwrap();
        let (ip32, idx32, val32) = row_major_to_csr(&x32, N_ROWS, N_COLS);
        let csr32 = CsrView::try_new(N_ROWS, N_COLS, &ip32, &idx32, &val32).unwrap();

        let rf = RandomForestClassifier::new(
            RandomForestConfig::default()
                .with_n_trees(16)
                .with_max_depth(12)
                .with_min_samples_leaf(2)
                .with_threads(4)
                .with_seed(0xD200 + k as u64),
            ClassificationCriterion::Gini,
        )
        .unwrap()
        .fit_row_major_f64(rm64, &y)
        .unwrap();

        let et = ExtraTreesClassifier::new(
            ExtraTreesConfig::default()
                .with_n_trees(16)
                .with_max_depth(12)
                .with_min_samples_leaf(2)
                .with_threads(4)
                .with_seed(0xD300 + k as u64),
            ClassificationCriterion::Gini,
        )
        .unwrap()
        .fit_row_major_f64(rm64, &y)
        .unwrap();

        let mut out = vec![0.0_f64; N_ROWS * k];
        let mut row_out = vec![0.0_f64; k];

        counting_alloc::reset_and_start();
        for view in [
            RowBlockView::from(rm32),
            RowBlockView::from(rm64),
            RowBlockView::from(scm32),
            RowBlockView::from(scm64),
            RowBlockView::from(csr32),
        ] {
            rf.predict_proba_block_seq_into(view, &mut out).unwrap();
            rf.predict_proba_block_into(view, &mut out, &pool1).unwrap();
            rf.predict_proba_block_into(view, &mut out, &pool4).unwrap();
            et.predict_proba_block_seq_into(view, &mut out).unwrap();
            et.predict_proba_block_into(view, &mut out, &pool4).unwrap();
        }
        rf.predict_proba_row_f32_into(&x32[..N_COLS], &mut row_out)
            .unwrap();
        rf.predict_proba_row_f64_into(&x64[..N_COLS], &mut row_out)
            .unwrap();
        let _ = rf.predict_class_row_f32(&x32[..N_COLS]).unwrap();
        let _ = rf.predict_class_row_f64(&x64[..N_COLS]).unwrap();
        let (allocs, reallocs) = counting_alloc::stop_and_read();
        assert_eq!(
            allocs, 0,
            "K={k}: expected 0 heap allocations in multiclass predict_proba/predict_class, got {allocs}"
        );
        assert_eq!(
            reallocs, 0,
            "K={k}: expected 0 heap reallocations in multiclass predict_proba/predict_class, got {reallocs}"
        );
    }
}

fn assert_sparse_kw_bit_eq(a: &SparseKernelWeights, b: &SparseKernelWeights, label: &str) {
    assert_eq!(a.n_query_rows(), b.n_query_rows(), "{label}: n_query_rows");
    assert_eq!(a.n_train_rows(), b.n_train_rows(), "{label}: n_train_rows");
    assert_eq!(a.indptr(), b.indptr(), "{label}: indptr");
    assert_eq!(a.indices(), b.indices(), "{label}: indices");
    assert_eq!(a.values().len(), b.values().len(), "{label}: values len");
    for (i, (&va, &vb)) in a.values().iter().zip(b.values().iter()).enumerate() {
        assert_eq!(
            va.to_bits(),
            vb.to_bits(),
            "{label}: value[{i}] bit mismatch ({va} vs {vb})"
        );
    }
}

fn wp6b4_kernel_weights_workspace_zero_ulp_parity_all_layouts_batches_and_rollback() {
    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(4).unwrap();

    // Build dataset with 18% NaN + categorical + numerical features (`K = 3` and Regression).
    let n_train = 320usize;
    let n_num = 5usize;
    let n_cat = 2usize;
    let n_cols = n_num + n_cat;
    let (x_tr_f64, y_mc_f64, kinds) =
        make_multiclass_missing_data_f64(n_train, n_num, n_cat, 3, 0.18, 0x6B41_0001);
    let y_reg_f64: Vec<f64> = y_mc_f64
        .iter()
        .enumerate()
        .map(|(i, &c)| c * 2.5 + ((i % 7) as f64) * 0.1)
        .collect();
    let tr_view = RowMajorView::try_new(&x_tr_f64, n_train, n_cols).unwrap();
    let opts = ForestFitOptions::new().with_feature_kinds(&kinds);

    let rf_reg = RandomForestRegressor::new(
        RandomForestConfig::default()
            .with_n_trees(20)
            .with_max_depth(6)
            .with_min_samples_leaf(3)
            .with_leaf_membership(true)
            .with_threads(4)
            .with_seed(0x6B41_0002),
    )
    .unwrap()
    .fit_block_f64(RowBlockView::from(tr_view), &y_reg_f64, opts)
    .unwrap();

    let rf_mc = RandomForestClassifier::new(
        RandomForestConfig::default()
            .with_n_trees(20)
            .with_max_depth(6)
            .with_min_samples_leaf(3)
            .with_leaf_membership(true)
            .with_threads(4)
            .with_seed(0x6B41_0003),
        ClassificationCriterion::Entropy,
    )
    .unwrap()
    .fit_block_f64(RowBlockView::from(tr_view), &y_mc_f64, opts)
    .unwrap();

    // Generate 1024 query rows with 18% NaN + valid integer categoricals.
    let max_q = 1024usize;
    let (x_q_f64, _, _) =
        make_multiclass_missing_data_f64(max_q, n_num, n_cat, 3, 0.18, 0x6B41_0004);
    let x_q_f32: Vec<f32> = x_q_f64.iter().map(|&v| v as f32).collect();

    let mut ws_reg = rf_reg.allocate_kernel_weights_workspace(max_q, 4).unwrap();
    let mut ws_mc = rf_mc.allocate_kernel_weights_workspace(max_q, 4).unwrap();
    let mut out_reg_into = SparseKernelWeights::empty(n_train);
    let mut out_reg_ws = SparseKernelWeights::empty(n_train);
    let mut out_mc_into = SparseKernelWeights::empty(n_train);
    let mut out_mc_ws = SparseKernelWeights::empty(n_train);

    // 0. Verify `SparseKernelWeights::empty`, `with_capacity`, and `clear()` 0-row invariants.
    let empty_kw = SparseKernelWeights::empty(n_train);
    assert_eq!(empty_kw.n_query_rows(), 0);
    assert_eq!(empty_kw.n_train_rows(), n_train);
    assert_eq!(empty_kw.indptr(), &[0]);
    assert_eq!(empty_kw.nnz(), 0);
    let mut cap_kw = SparseKernelWeights::with_capacity(16, 128, n_train);
    assert_eq!(cap_kw, empty_kw);
    cap_kw.clear();
    assert_eq!(cap_kw, empty_kw);

    // 1. Batch sizes `1, 17, 256, 1024, 17, 1` (tests growing & shrinking zero-memset resize too!).
    for &nq in &[1usize, 17, 256, 1024, 17, 1] {
        let qv = RowMajorView::try_new(&x_q_f64[..nq * n_cols], nq, n_cols).unwrap();
        let rb = RowBlockView::from(qv);

        // Regression
        let ref_seq = rf_reg.kernel_weights_block_seq(rb).unwrap();
        let ref_pool = rf_reg.kernel_weights_block_with_pool(rb, &pool4).unwrap();
        assert_sparse_kw_bit_eq(&ref_seq, &ref_pool, &format!("reg nq={nq} seq vs pool4"));

        rf_reg
            .kernel_weights_block_into(rb, &mut out_reg_into, &pool4)
            .unwrap();
        assert_sparse_kw_bit_eq(
            &ref_seq,
            &out_reg_into,
            &format!("reg nq={nq} block_into 4T"),
        );

        rf_reg
            .kernel_weights_block_seq_into(rb, &mut out_reg_into)
            .unwrap();
        assert_sparse_kw_bit_eq(
            &ref_seq,
            &out_reg_into,
            &format!("reg nq={nq} block_seq_into"),
        );

        rf_reg
            .kernel_weights_block_with_workspace_into(rb, &mut ws_reg, &mut out_reg_ws, &pool4)
            .unwrap();
        assert_sparse_kw_bit_eq(&ref_seq, &out_reg_ws, &format!("reg nq={nq} ws_into 4T"));

        rf_reg
            .kernel_weights_block_with_workspace_into(rb, &mut ws_reg, &mut out_reg_ws, &pool1)
            .unwrap();
        assert_sparse_kw_bit_eq(&ref_seq, &out_reg_ws, &format!("reg nq={nq} ws_into 1T"));

        rf_reg
            .kernel_weights_block_seq_with_workspace_into(rb, &mut ws_reg, &mut out_reg_ws)
            .unwrap();
        assert_sparse_kw_bit_eq(&ref_seq, &out_reg_ws, &format!("reg nq={nq} ws_seq_into"));

        // Multiclass (`K = 3`, `trees_stride = 3`)
        let mc_seq = rf_mc.kernel_weights_block_seq(rb).unwrap();
        let mc_pool = rf_mc.kernel_weights_block_with_pool(rb, &pool4).unwrap();
        assert_sparse_kw_bit_eq(&mc_seq, &mc_pool, &format!("mc nq={nq} seq vs pool4"));

        rf_mc
            .kernel_weights_block_into(rb, &mut out_mc_into, &pool4)
            .unwrap();
        assert_sparse_kw_bit_eq(&mc_seq, &out_mc_into, &format!("mc nq={nq} block_into 4T"));

        rf_mc
            .kernel_weights_block_with_workspace_into(rb, &mut ws_mc, &mut out_mc_ws, &pool4)
            .unwrap();
        assert_sparse_kw_bit_eq(&mc_seq, &out_mc_ws, &format!("mc nq={nq} ws_into 4T"));
    }

    // 2. All 7 `RowBlockView` layouts (RowMajor f32/f64, packed & strided ColMajor f32/f64, Csr f32/f64)
    //    on `nq = 128`.
    let nq_lay = 128usize;
    let q64_slice = &x_q_f64[..nq_lay * n_cols];
    let q32_slice = &x_q_f32[..nq_lay * n_cols];
    let rm32 = RowMajorView::try_new(q32_slice, nq_lay, n_cols).unwrap();
    let rm64 = RowMajorView::try_new(q64_slice, nq_lay, n_cols).unwrap();
    let (pcm32_buf, ps32) = row_major_to_strided_col_major(q32_slice, nq_lay, n_cols, 0);
    let pcm32 = ColMajorView::try_new(&pcm32_buf, nq_lay, n_cols).unwrap();
    assert_eq!(ps32, nq_lay);
    let (scm32_buf, ss32) = row_major_to_strided_col_major(q32_slice, nq_lay, n_cols, 7);
    let scm32 = ColMajorView::try_new_strided(&scm32_buf, nq_lay, n_cols, ss32).unwrap();
    let (pcm64_buf, _) = row_major_to_strided_col_major(q64_slice, nq_lay, n_cols, 0);
    let pcm64 = ColMajorView::try_new(&pcm64_buf, nq_lay, n_cols).unwrap();
    let (scm64_buf, ss64) = row_major_to_strided_col_major(q64_slice, nq_lay, n_cols, 5);
    let scm64 = ColMajorView::try_new_strided(&scm64_buf, nq_lay, n_cols, ss64).unwrap();
    let (ip32, idx32, val32) = row_major_to_csr(q32_slice, nq_lay, n_cols);
    let csr32 = CsrView::try_new(nq_lay, n_cols, &ip32, &idx32, &val32).unwrap();
    let (ip64, idx64, val64) = row_major_to_csr(q64_slice, nq_lay, n_cols);
    let csr64 = CsrView::try_new(nq_lay, n_cols, &ip64, &idx64, &val64).unwrap();

    for (name, view) in [
        ("RowMajorF32", RowBlockView::from(rm32)),
        ("RowMajorF64", RowBlockView::from(rm64)),
        ("ColMajorF32 packed", RowBlockView::from(pcm32)),
        ("ColMajorF32 strided", RowBlockView::from(scm32)),
        ("ColMajorF64 packed", RowBlockView::from(pcm64)),
        ("ColMajorF64 strided", RowBlockView::from(scm64)),
        ("CsrF32", RowBlockView::from(csr32)),
        ("CsrF64", RowBlockView::from(csr64)),
    ] {
        let ref_kw = rf_mc.kernel_weights_block_seq(view).unwrap();
        rf_mc
            .kernel_weights_block_with_workspace_into(view, &mut ws_mc, &mut out_mc_ws, &pool4)
            .unwrap();
        assert_sparse_kw_bit_eq(&ref_kw, &out_mc_ws, &format!("layout {name} 4T"));
        rf_mc
            .kernel_weights_block_seq_with_workspace_into(view, &mut ws_mc, &mut out_mc_ws)
            .unwrap();
        assert_sparse_kw_bit_eq(&ref_kw, &out_mc_ws, &format!("layout {name} seq"));
    }

    // 3. Fail-closed upfront validation (`±Inf` & mismatched workspace) MUST NOT mutate `out`!
    let valid_q = RowMajorView::try_new(&x_q_f64[..16 * n_cols], 16, n_cols).unwrap();
    rf_mc
        .kernel_weights_block_with_workspace_into(
            RowBlockView::from(valid_q),
            &mut ws_mc,
            &mut out_mc_ws,
            &pool4,
        )
        .unwrap();
    let snapshot = out_mc_ws.clone();

    // 3a. +Inf input leaves `out` untouched.
    let mut inf_q = x_q_f64[..16 * n_cols].to_vec();
    inf_q[3] = f64::INFINITY;
    let inf_view = RowMajorView::try_new(&inf_q, 16, n_cols).unwrap();
    assert!(matches!(
        rf_mc.kernel_weights_block_with_workspace_into(
            RowBlockView::from(inf_view),
            &mut ws_mc,
            &mut out_mc_ws,
            &pool4,
        ),
        Err(ArborError::InvalidFloat { .. })
    ));
    assert_sparse_kw_bit_eq(&snapshot, &out_mc_ws, "+Inf must not mutate out");

    // 3b. Mismatched `n_train_rows`, `n_trees`, and undersized `max_threads` leave `out` untouched.
    let mut bad_train_ws = KernelWeightsWorkspace::try_new(n_train + 1, 20, 4).unwrap();
    assert!(matches!(
        rf_mc.kernel_weights_block_with_workspace_into(
            RowBlockView::from(valid_q),
            &mut bad_train_ws,
            &mut out_mc_ws,
            &pool4,
        ),
        Err(ArborError::ShapeMismatch { .. })
    ));
    assert_sparse_kw_bit_eq(
        &snapshot,
        &out_mc_ws,
        "bad n_train_rows must not mutate out",
    );

    let mut bad_trees_ws = KernelWeightsWorkspace::try_new(n_train, 19, 4).unwrap();
    assert!(matches!(
        rf_mc.kernel_weights_block_with_workspace_into(
            RowBlockView::from(valid_q),
            &mut bad_trees_ws,
            &mut out_mc_ws,
            &pool4,
        ),
        Err(ArborError::ShapeMismatch { .. })
    ));
    assert_sparse_kw_bit_eq(&snapshot, &out_mc_ws, "bad n_trees must not mutate out");

    let big_q = RowMajorView::try_new(&x_q_f64[..256 * n_cols], 256, n_cols).unwrap();
    let mut small_threads_ws = KernelWeightsWorkspace::try_new(n_train, 20, 2).unwrap();
    assert!(matches!(
        rf_mc.kernel_weights_block_with_workspace_into(
            RowBlockView::from(big_q),
            &mut small_threads_ws,
            &mut out_mc_ws,
            &pool4,
        ),
        Err(ArborError::ShapeMismatch { .. })
    ));
    assert_sparse_kw_bit_eq(
        &snapshot,
        &out_mc_ws,
        "small max_threads must not mutate out",
    );

    // 3c. Mid-traversal error (non-integer categorical feature) rolls back `out` to valid empty CSR.
    let mut bad_cat_q = x_q_f64[..256 * n_cols].to_vec();
    for r in 0..256 {
        for c in n_num..n_cols {
            bad_cat_q[r * n_cols + c] = 1.5;
        }
    }
    let bad_cat_view = RowMajorView::try_new(&bad_cat_q, 256, n_cols).unwrap();
    let err_res = rf_mc.kernel_weights_block_with_workspace_into(
        RowBlockView::from(bad_cat_view),
        &mut ws_mc,
        &mut out_mc_ws,
        &pool4,
    );
    if err_res.is_err() {
        assert_eq!(out_mc_ws.n_query_rows(), 0);
        assert_eq!(out_mc_ws.n_train_rows(), n_train);
        assert_eq!(out_mc_ws.indptr(), &[0]);
        assert!(out_mc_ws.indices().is_empty());
        assert!(out_mc_ws.values().is_empty());
    }
}

/// Single #[test] entry point in this #[global_allocator] binary so libtest never
/// spawns or tears down concurrent test-runner threads while CountingAllocator is tracking.
#[test]
fn forest_f64_parity_and_zero_alloc_suite() {
    f64_offset_1e13_invariance_cart_and_rf_with_oob();
    f64_micro_scale_1e_9_and_1e_50_equivariance();
    f64_extreme_weights_rejection_and_deep_tree_stability();
    f64_integer_weight_equals_row_replicated_cart_reg_bin_and_multiclass();
    f64_zero_ulp_1t_vs_4t_determinism_rf_and_et();
    seq_predict_zero_ulp_parity_all_seven_models_and_layouts();
    parity_18_1_max_depth_zero_and_65_rejection();
    parity_18_2_non_bootstrap_oob_and_zero_oob_nan();
    parity_18_3_single_class_binary_and_soft_binary_targets();
    parity_18_4_entropy_ln_exact_ln2_scaling();
    parity_18_5_zero_gain_balanced_tiebreak_xor_and_constant_guards();
    parity_18_6_and_18_7_impurities_with_pool_and_into_ensemble();
    audit_p0_1_f32_leaf_membership_zero_ulp_parity_and_pure_constant_leaf_impurity();
    multiclass_hist_missing_independent_scalar_oracle_k2_k3_k7_k32();
    multiclass_hist_rf_and_et_missing_nan_zero_ulp_determinism_k2_k3_k7_k32();
    multiclass_hist_missing_adversarial_weight_scales_1e_50_1e13_and_subnormals();
    multiclass_predict_proba_independent_naive_scalar_oracle_all_layouts_and_threads();
    multiclass_predict_proba_zero_alloc_counting_allocator_gate();
    wp6b4_kernel_weights_workspace_zero_ulp_parity_all_layouts_batches_and_rollback();
}
