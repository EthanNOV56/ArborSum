//! Independent exact scalar oracle & zero-allocation verification suite for Unified `v0.3`
//! Wave C3a:
//! 1. `ExtraTrees` `SplitStrategy::Exact` (Regression & Binary/Multiclass Classification,
//!    continuous `O(m)` min/max random cutpoints, `NaN`, categoricals, `HonestConfig`, OOB,
//!    adversarial scales `1e-50..1e13` + `-1e308..+1e308`, `0`-ULP `1T == NT`, `CountingAllocator == 0`).
//! 2. `HistogramSplitRule<Ctx>` + `IdentityRelabeler` matching built-in `Histogram` RF to `0` ULP
//!    across `F32`/`F64`, `mtry = All` (subtraction) & `mtry = Sqrt` (single-slot), EFB bundles,
//!    `NaN`, categoricals, and `HonestConfig`.
//! 3. Non-invariant `NodeRelabeler` (`const IS_NODE_INVARIANT: bool = false`) proving
//!    parent-minus-child histogram subtraction is strictly bypassed and matching an independent
//!    brute-force node-relabeled scalar oracle to `0` ULP (`1T == 4T`, `CountingAllocator == 0`).
//! 4. Generic `&Ctx: Sync` on `ExactCustomForestBuilder` & `ExactCustomForestWorkspace`
//!    (`0`-ULP `1T == 4T`, `CountingAllocator == 0`).

use core::alloc::{GlobalAlloc, Layout};
use core::convert::Infallible;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::alloc::System;

use std::collections::BTreeSet;

use arborsum_core::{
    ArborError, BinningConfig, ColMajorView, DeterminismConfig, FeatureKind, FlatTree, FloatSlice,
    GradHessPrecision, QuantizedDataset, RowBlockView, RowMajorView, ThreadPool, WeightSlice,
    Xoshiro256PlusPlus,
};
use arborsum_forest::{
    CartClassifier, CartConfig, CartRegressor, ClassificationCriterion, CustomFitError,
    ExactCustomForestBuilder, ExactCustomForestWorkspace, ExactForestWorkspace, ExactSplitRule,
    ExtraTreesClassifier, ExtraTreesConfig, ExtraTreesRegressor, FeatureHistogramView,
    ForestFitOptions, HistogramCustomForestBuilder, HistogramCustomForestWorkspace,
    HistogramNodeContext, HistogramSplitChoice, HistogramSplitKind, HistogramSplitRule,
    HonestConfig, IdentityRelabeler, MaxFeatures, NodeRelabeler, NodeSplitContext,
    NumericalSplitChoice, RandomForestClassifier, RandomForestConfig, RandomForestRegressor,
    SamplingStrategy, SortedNumericalFeature, SplitStrategy, SubsampleSpec, TreeSamplePlan,
    TreeSampleSplit, mse_split_gain,
};

struct CountingAllocator;

static TRACKING: AtomicBool = AtomicBool::new(false);
static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static REALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);

// SAFETY: Delegates directly to `std::alloc::System` with identical layout/pointer arguments
// after updating lock-free atomic counters.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: Caller upholds the `GlobalAlloc::alloc` contract.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Caller upholds the `GlobalAlloc::dealloc` contract.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: Caller upholds the `GlobalAlloc::alloc_zeroed` contract.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            REALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: Caller upholds the `GlobalAlloc::realloc` contract.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

fn assert_zero_alloc<F: FnOnce() -> R, R>(label: &str, f: F) -> R {
    ALLOC_CALLS.store(0, Ordering::SeqCst);
    REALLOC_CALLS.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);
    let out = f();
    TRACKING.store(false, Ordering::SeqCst);
    let allocs = ALLOC_CALLS.load(Ordering::SeqCst);
    let reallocs = REALLOC_CALLS.load(Ordering::SeqCst);
    assert_eq!(
        (allocs, reallocs),
        (0, 0),
        "{label}: expected 0 heap allocations, got allocs={allocs}, reallocs={reallocs}"
    );
    out
}

fn assert_f64_bit_exact(label: &str, a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len(), "{label}: length mismatch");
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{label}: bit mismatch at index {i}: {x:?} vs {y:?}"
        );
    }
}

fn assert_trees_bit_exact(label: &str, a: &[FlatTree], b: &[FlatTree]) {
    assert_eq!(a.len(), b.len(), "{label}: tree count mismatch");
    for (t, (ta, tb)) in a.iter().zip(b.iter()).enumerate() {
        let na = ta.nodes();
        let nb = tb.nodes();
        assert_eq!(na.len(), nb.len(), "{label}: tree {t} node count mismatch");
        for (i, (u, v)) in na.iter().zip(nb.iter()).enumerate() {
            assert_eq!(
                u.is_leaf(),
                v.is_leaf(),
                "{label}: tree {t} node {i} leaf flag"
            );
            assert_eq!(u.feature, v.feature, "{label}: tree {t} node {i} feature");
            assert_eq!(
                u.threshold_or_value.to_bits(),
                v.threshold_or_value.to_bits(),
                "{label}: tree {t} node {i} threshold_or_value ({} vs {})",
                u.threshold_or_value,
                v.threshold_or_value
            );
            assert_eq!(
                u.left_child, v.left_child,
                "{label}: tree {t} node {i} left_child"
            );
            assert_eq!(
                u.right_child(),
                v.right_child(),
                "{label}: tree {t} node {i} right_child"
            );
            assert_eq!(
                u.default_left(),
                v.default_left(),
                "{label}: tree {t} node {i} default_left"
            );
            assert_eq!(
                u.is_categorical(),
                v.is_categorical(),
                "{label}: tree {t} node {i} is_categorical"
            );
        }
        assert_eq!(
            ta.cat_bitsets(),
            tb.cat_bitsets(),
            "{label}: tree {t} cat_bitsets mismatch"
        );
    }
}

fn eval_split_direction(tree: &FlatTree, node_idx: usize, row: &[f64]) -> bool {
    let node = &tree.nodes()[node_idx];
    let raw = row[node.feature as usize];
    if node.is_categorical() {
        if raw.is_nan() {
            node.default_left()
        } else {
            let code = raw as usize;
            let start = node.cat_bitset_offset as usize;
            let words = usize::from(node.cat_bitset_words);
            let word_idx = code >> 6;
            if word_idx >= words {
                node.default_left()
            } else {
                let word = tree.cat_bitsets()[start + word_idx];
                ((word >> (code & 63)) & 1) != 0
            }
        }
    } else if raw.is_nan() {
        node.default_left()
    } else {
        raw <= node.threshold()
    }
}

/// Independent scalar oracle checking EVERY split and leaf of an `Exact ExtraTrees` `FlatTree`
/// directly against raw `f64` training data (`bootstrap == false`, `max_samples == None`,
/// `honesty == None`).
#[allow(clippy::too_many_arguments)]
fn verify_exact_et_tree_against_raw_oracle(
    label: &str,
    tree: &FlatTree,
    n_trees: usize,
    x: &[f64],
    n_rows: usize,
    n_cols: usize,
    y: &[f64],
    weights: Option<&[f64]>,
    min_samples_leaf: u32,
    num_classes: usize,
    class_idx: usize,
    criterion: Option<ClassificationCriterion>,
) {
    let nodes = tree.nodes();
    let stats = tree.stats().expect("forest trees include stats");
    let mut node_rows: Vec<Vec<usize>> = vec![Vec::new(); nodes.len()];
    node_rows[0] = (0..n_rows).collect();

    let w_of = |r: usize| weights.map_or(1.0_f64, |ws| ws[r]);
    let w_root: f64 = (0..n_rows).map(w_of).sum();
    let inv_w_root = 1.0 / w_root;

    for idx in 0..nodes.len() {
        let node = &nodes[idx];
        let rows = node_rows[idx].clone();
        assert_eq!(
            stats[idx].sample_count as usize,
            rows.len(),
            "{label}: node {idx} sample_count mismatch"
        );
        let wp: f64 = rows.iter().map(|&r| w_of(r)).sum();

        if node.is_leaf() {
            assert!(
                rows.len() >= min_samples_leaf as usize || idx == 0,
                "{label}: leaf {idx} violated min_samples_leaf"
            );
            let expected_unscaled = if num_classes == 1 {
                let sy: f64 = rows.iter().map(|&r| w_of(r) * y[r]).sum();
                if wp > 0.0 { sy / wp } else { 0.0 }
            } else if num_classes == 2 {
                let s1: f64 = rows.iter().map(|&r| w_of(r) * y[r]).sum();
                if wp > 0.0 { s1 / wp } else { 0.0 }
            } else {
                let sc: f64 = rows
                    .iter()
                    .filter(|&&r| (y[r] as usize) == class_idx)
                    .map(|&r| w_of(r))
                    .sum();
                if wp > 0.0 { sc / wp } else { 0.0 }
            };
            let expected_scaled = expected_unscaled / (n_trees as f64);
            let tol = 1e-11 * expected_scaled.abs().max(1.0);
            assert!(
                (node.leaf_value() - expected_scaled).abs() <= tol,
                "{label}: leaf {idx} value mismatch: got {}, expected {}",
                node.leaf_value(),
                expected_scaled
            );
        } else {
            let f = node.feature as usize;
            let mut left_rows = Vec::new();
            let mut right_rows = Vec::new();
            let mut v_min = f64::INFINITY;
            let mut v_max = f64::NEG_INFINITY;
            let mut has_nan = false;

            for &r in &rows {
                let row_slice = &x[r * n_cols..(r + 1) * n_cols];
                let v = row_slice[f];
                if v.is_nan() {
                    has_nan = true;
                } else {
                    if v < v_min {
                        v_min = v;
                    }
                    if v > v_max {
                        v_max = v;
                    }
                }
                if eval_split_direction(tree, idx, row_slice) {
                    left_rows.push(r);
                } else {
                    right_rows.push(r);
                }
            }

            assert!(
                left_rows.len() >= min_samples_leaf as usize
                    && right_rows.len() >= min_samples_leaf as usize,
                "{label}: split {idx} violated min_samples_leaf (L={}, R={})",
                left_rows.len(),
                right_rows.len()
            );

            if !node.is_categorical() {
                let t = node.threshold();
                if t.is_infinite() {
                    assert!(
                        t.is_sign_positive() && !node.default_left() && has_nan,
                        "{label}: invalid infinite threshold split at node {idx}"
                    );
                } else {
                    assert!(
                        t >= v_min && t < v_max,
                        "{label}: continuous ET threshold {t} outside [{v_min}, {v_max}) at node {idx}"
                    );
                }
            }

            // Independently recompute split gain directly from raw `rows`, `left_rows`, and
            // `right_rows` using pure first-principles mathematical impurity formulas
            // (ZERO shared `impurity.rs` helper calls).
            let wl: f64 = left_rows.iter().map(|&r| w_of(r)).sum();
            let wr: f64 = right_rows.iter().map(|&r| w_of(r)).sum();
            let expected_gain = if num_classes == 1 {
                let mean_of = |rs: &[usize], wt: f64| -> f64 {
                    if wt > 0.0 {
                        rs.iter().map(|&r| w_of(r) * y[r]).sum::<f64>() / wt
                    } else {
                        0.0
                    }
                };
                let var_weighted = |rs: &[usize], mu: f64| -> f64 {
                    rs.iter()
                        .map(|&r| {
                            let d = y[r] - mu;
                            w_of(r) * d * d
                        })
                        .sum()
                };
                let mu_p = mean_of(&rows, wp);
                let mu_l = mean_of(&left_rows, wl);
                let mu_r = mean_of(&right_rows, wr);
                let sse_p = var_weighted(&rows, mu_p);
                let sse_l = var_weighted(&left_rows, mu_l);
                let sse_r = var_weighted(&right_rows, mu_r);
                (sse_p - sse_l - sse_r) * inv_w_root
            } else {
                let weighted_impurity = |rs: &[usize], wt: f64, crit: ClassificationCriterion| {
                    if wt <= 0.0 {
                        return 0.0;
                    }
                    let mut cw = vec![0.0_f64; num_classes];
                    for &r in rs {
                        cw[y[r] as usize] += w_of(r);
                    }
                    match crit {
                        ClassificationCriterion::Gini => {
                            let mut sum_p2 = 0.0_f64;
                            for &wc in &cw {
                                let p = wc / wt;
                                sum_p2 += p * p;
                            }
                            wt * (1.0 - sum_p2)
                        }
                        ClassificationCriterion::Entropy => {
                            let mut ent = 0.0_f64;
                            for &wc in &cw {
                                if wc > 0.0 {
                                    let p = wc / wt;
                                    ent -= wc * p.log2();
                                }
                            }
                            ent
                        }
                        ClassificationCriterion::EntropyLn => {
                            let mut ent = 0.0_f64;
                            for &wc in &cw {
                                if wc > 0.0 {
                                    let p = wc / wt;
                                    ent -= wc * p.ln();
                                }
                            }
                            ent
                        }
                    }
                };
                let crit = criterion.unwrap();
                let imp_p = weighted_impurity(&rows, wp, crit);
                let imp_l = weighted_impurity(&left_rows, wl, crit);
                let imp_r = weighted_impurity(&right_rows, wr, crit);
                (imp_p - imp_l - imp_r) * inv_w_root
            };
            let gtol = 1e-10 * expected_gain.abs().max(1.0);
            assert!(
                (stats[idx].split_gain - expected_gain).abs() <= gtol,
                "{label}: split {idx} gain mismatch: got {}, expected {}",
                stats[idx].split_gain,
                expected_gain
            );

            node_rows[node.left_child as usize] = left_rows;
            node_rows[node.right_child() as usize] = right_rows;
        }
    }
}

fn run_exact_extratrees_independent_oracle_determinism_and_adversarial_scales() {
    // 1. Mixed Numerical + Categorical + NaN + Constant/All-NaN columns + Sample Weights.
    let n_rows = 240usize;
    let n_cols = 6usize;
    let mut rng = Xoshiro256PlusPlus::from_seed(3001);
    let mut x = vec![0.0_f64; n_rows * n_cols];
    let mut y_reg = vec![0.0_f64; n_rows];
    let mut y_bin = vec![0.0_f64; n_rows];
    let mut y_mc = vec![0.0_f64; n_rows];
    let mut weights = vec![0.0_f64; n_rows];

    for r in 0..n_rows {
        let x0 = if r % 19 == 0 {
            f64::NAN
        } else {
            rng.next_f64() * 10.0 - 5.0
        };
        let x1 = rng.next_f64() * 6.0 - 3.0;
        let cat = if r % 23 == 0 {
            f64::NAN
        } else {
            (r % 7) as f64
        };
        let x3_const = 42.0;
        let x4_all_nan = f64::NAN;
        let x5 = (r as f64) * 0.0137 + rng.next_f64() * 0.01;
        x[r * n_cols] = x0;
        x[r * n_cols + 1] = x1;
        x[r * n_cols + 2] = cat;
        x[r * n_cols + 3] = x3_const;
        x[r * n_cols + 4] = x4_all_nan;
        x[r * n_cols + 5] = x5;

        let x0_eff = if x0.is_nan() { 2.5 } else { x0 };
        let cat_eff = if cat.is_nan() {
            -1.5
        } else if (cat as u32).is_multiple_of(2) {
            2.0
        } else {
            -2.0
        };
        y_reg[r] = 3.0 * x0_eff.sin() + 0.8 * x1 * x1 + cat_eff + 0.5 * x5;
        y_bin[r] = if y_reg[r] > 2.5 { 1.0 } else { 0.0 };
        y_mc[r] = if y_reg[r] < -1.0 {
            0.0
        } else if y_reg[r] < 2.0 {
            1.0
        } else if y_reg[r] < 5.0 {
            2.0
        } else {
            3.0
        };
        weights[r] = 0.25 + 2.0 * rng.next_f64();
    }

    let kinds = [
        FeatureKind::Numerical,
        FeatureKind::Numerical,
        FeatureKind::Categorical { cardinality: 8 },
        FeatureKind::Numerical,
        FeatureKind::Numerical,
        FeatureKind::Numerical,
    ];
    let view = RowMajorView::try_new(&x, n_rows, n_cols).unwrap();
    let opts = ForestFitOptions::new()
        .with_feature_kinds(&kinds)
        .with_sample_weight_f64(&weights);

    // Regression: verify every tree node against independent scalar oracle + 0-ULP 1T == 4T.
    let reg_cfg_1t = ExtraTreesConfig::default()
        .with_n_trees(12)
        .with_split_strategy(SplitStrategy::Exact)
        .with_max_depth(6)
        .with_min_samples_leaf(3)
        .with_max_features(MaxFeatures::Count(4))
        .with_n_random_splits(3)
        .with_bootstrap(false)
        .with_leaf_membership(true)
        .with_threads(1)
        .with_seed(9001);
    let reg_cfg_4t = reg_cfg_1t.with_threads(4);

    let m_reg_1t = ExtraTreesRegressor::new(reg_cfg_1t)
        .unwrap()
        .fit_block_f64(RowBlockView::from(view), &y_reg, opts)
        .unwrap();
    let m_reg_4t = ExtraTreesRegressor::new(reg_cfg_4t)
        .unwrap()
        .fit_block_f64(RowBlockView::from(view), &y_reg, opts)
        .unwrap();

    assert!(m_reg_1t.bin_mappers().is_none());
    assert_trees_bit_exact(
        "exact ET reg 1T vs 4T",
        m_reg_1t.ensemble().flat_trees().unwrap(),
        m_reg_4t.ensemble().flat_trees().unwrap(),
    );
    let p_reg_1t = m_reg_1t.predict_row_major_f64(view).unwrap();
    let p_reg_4t = m_reg_4t.predict_row_major_f64(view).unwrap();
    assert_f64_bit_exact("exact ET reg preds 1T vs 4T", &p_reg_1t, &p_reg_4t);
    assert_eq!(m_reg_1t.leaf_membership(), m_reg_4t.leaf_membership());

    for (t, tree) in m_reg_1t.ensemble().flat_trees().unwrap().iter().enumerate() {
        verify_exact_et_tree_against_raw_oracle(
            &format!("exact ET reg tree {t}"),
            tree,
            12,
            &x,
            n_rows,
            n_cols,
            &y_reg,
            Some(&weights),
            3,
            1,
            0,
            None,
        );
    }

    // Binary & Multiclass (K = 4) across Gini, Entropy, EntropyLn.
    for criterion in [
        ClassificationCriterion::Gini,
        ClassificationCriterion::Entropy,
        ClassificationCriterion::EntropyLn,
    ] {
        let clf_cfg = ExtraTreesConfig::default()
            .with_n_trees(8)
            .with_split_strategy(SplitStrategy::Exact)
            .with_max_depth(5)
            .with_min_samples_leaf(3)
            .with_n_random_splits(2)
            .with_bootstrap(false)
            .with_seed(9002);

        let bin_1t = ExtraTreesClassifier::new(clf_cfg.with_threads(1), criterion)
            .unwrap()
            .fit_block_f64(RowBlockView::from(view), &y_bin, opts)
            .unwrap();
        let bin_4t = ExtraTreesClassifier::new(clf_cfg.with_threads(4), criterion)
            .unwrap()
            .fit_block_f64(RowBlockView::from(view), &y_bin, opts)
            .unwrap();
        assert_f64_bit_exact(
            "exact ET bin proba 1T vs 4T",
            &bin_1t.predict_proba_row_major_f64(view).unwrap(),
            &bin_4t.predict_proba_row_major_f64(view).unwrap(),
        );
        for (t, tree) in bin_1t.ensemble().flat_trees().unwrap().iter().enumerate() {
            verify_exact_et_tree_against_raw_oracle(
                &format!("exact ET bin {criterion:?} tree {t}"),
                tree,
                8,
                &x,
                n_rows,
                n_cols,
                &y_bin,
                Some(&weights),
                3,
                2,
                1,
                Some(criterion),
            );
        }

        let mc_1t = ExtraTreesClassifier::new(clf_cfg.with_threads(1), criterion)
            .unwrap()
            .fit_block_f64(RowBlockView::from(view), &y_mc, opts)
            .unwrap();
        let mc_4t = ExtraTreesClassifier::new(clf_cfg.with_threads(4), criterion)
            .unwrap()
            .fit_block_f64(RowBlockView::from(view), &y_mc, opts)
            .unwrap();
        assert_f64_bit_exact(
            "exact ET mc proba 1T vs 4T",
            &mc_1t.predict_proba_row_major_f64(view).unwrap(),
            &mc_4t.predict_proba_row_major_f64(view).unwrap(),
        );
        let mc_trees = mc_1t.ensemble().flat_trees().unwrap();
        assert_eq!(mc_trees.len(), 8 * 4);
        for t in 0..8 {
            for c in 0..4 {
                verify_exact_et_tree_against_raw_oracle(
                    &format!("exact ET mc {criterion:?} tree {t} cls {c}"),
                    &mc_trees[t * 4 + c],
                    8,
                    &x,
                    n_rows,
                    n_cols,
                    &y_mc,
                    Some(&weights),
                    3,
                    4,
                    c,
                    Some(criterion),
                );
            }
        }
    }

    // Honest + OOB + Bootstrap 0-ULP 1T == 4T on Exact ExtraTrees.
    let honest_cfg = ExtraTreesConfig::default()
        .with_n_trees(16)
        .with_split_strategy(SplitStrategy::Exact)
        .with_max_depth(6)
        .with_min_samples_leaf(2)
        .with_bootstrap(true)
        .with_oob_score(true)
        .with_honesty(HonestConfig::new(0.5))
        .with_leaf_membership(true)
        .with_seed(9003);
    let h1 = ExtraTreesRegressor::new(honest_cfg.with_threads(1))
        .unwrap()
        .fit_block_f64(RowBlockView::from(view), &y_reg, opts)
        .unwrap();
    let h4 = ExtraTreesRegressor::new(honest_cfg.with_threads(4))
        .unwrap()
        .fit_block_f64(RowBlockView::from(view), &y_reg, opts)
        .unwrap();
    assert_f64_bit_exact(
        "exact ET honest preds 1T vs 4T",
        &h1.predict_row_major_f64(view).unwrap(),
        &h4.predict_row_major_f64(view).unwrap(),
    );
    assert_eq!(
        h1.oob_score().unwrap().to_bits(),
        h4.oob_score().unwrap().to_bits()
    );
    assert_f64_bit_exact(
        "exact ET honest oob preds 1T vs 4T",
        h1.oob_predictions().unwrap(),
        h4.oob_predictions().unwrap(),
    );
    assert_eq!(h1.leaf_membership(), h4.leaf_membership());

    // Fail-closed: fit_quantized rejects SplitStrategy::Exact on ExtraTrees.
    let pool1 = ThreadPool::new(1).unwrap();
    let (qds, mappers) = QuantizedDataset::from_block(
        RowBlockView::from(view),
        &kinds,
        &BinningConfig::default(),
        &DeterminismConfig::default(),
        &pool1,
    )
    .unwrap();
    assert!(matches!(
        ExtraTreesRegressor::new(reg_cfg_1t)
            .unwrap()
            .fit_quantized_f64(&qds, &mappers, &y_reg, None),
        Err(ArborError::InvalidConfig {
            field: "split_strategy",
            ..
        })
    ));

    // Adversarial scales (1e-50, 1e-9, 1.0, 1e8, 1e13, and extreme feature range -1e308..+1e308).
    for &scale in &[1e-50_f64, 1e-9, 1.0, 1e8, 1e13] {
        let n = 64usize;
        let mut xs = vec![0.0_f64; n * 2];
        let mut ys = vec![0.0_f64; n];
        let mut ws = vec![0.0_f64; n];
        for i in 0..n {
            xs[2 * i] = if i % 2 == 0 {
                -1.0e308 * (0.5 + 0.4 * (i as f64) / (n as f64))
            } else {
                1.0e308 * (0.5 + 0.4 * (i as f64) / (n as f64))
            };
            xs[2 * i + 1] = (i as f64) * scale;
            ys[i] = if xs[2 * i] < 0.0 {
                -3.0 * scale
            } else {
                5.0 * scale
            };
            ws[i] = scale * (1.0 + (i % 3) as f64);
        }
        let v_s = RowMajorView::try_new(&xs, n, 2).unwrap();
        let cfg_s = ExtraTreesConfig::default()
            .with_n_trees(8)
            .with_split_strategy(SplitStrategy::Exact)
            .with_max_depth(4)
            .with_min_samples_leaf(2)
            .with_n_random_splits(2)
            .with_seed(9004);
        let m1 = ExtraTreesRegressor::new(cfg_s.with_threads(1))
            .unwrap()
            .fit_block_f64(
                RowBlockView::from(v_s),
                &ys,
                ForestFitOptions::new().with_sample_weight_f64(&ws),
            )
            .unwrap();
        let m4 = ExtraTreesRegressor::new(cfg_s.with_threads(4))
            .unwrap()
            .fit_block_f64(
                RowBlockView::from(v_s),
                &ys,
                ForestFitOptions::new().with_sample_weight_f64(&ws),
            )
            .unwrap();
        let p1 = m1.predict_row_major_f64(v_s).unwrap();
        let p4 = m4.predict_row_major_f64(v_s).unwrap();
        assert_f64_bit_exact(&format!("scale {scale:e} 1T vs 4T"), &p1, &p4);
        for &p in &p1 {
            assert!(
                p.is_finite(),
                "non-finite prediction at scale {scale:e}: {p}"
            );
        }
        for tree in m1.ensemble().flat_trees().unwrap() {
            for node in tree.nodes() {
                assert!(
                    node.threshold_or_value.is_finite(),
                    "non-finite node value at scale {scale:e}"
                );
            }
        }
    }

    // Zero-alloc gate (`CountingAllocator == 0`) for Exact ExtraTrees Regression & Classification.
    let pool4 = ThreadPool::new(4).unwrap();
    pool4.broadcast(|_, _| {});
    let mut ws_reg = ExactForestWorkspace::try_new_extra_trees_regression(
        RowBlockView::from(view),
        Some(&kinds),
        FloatSlice::from_f64(&y_reg),
        Some(FloatSlice::from_f64(&weights)),
        8,
        Some(6),
        2,
        2,
        MaxFeatures::Sqrt,
        2,
        true,
        Some(HonestConfig::new(0.5)),
        9005,
        4,
        &pool4,
    )
    .unwrap();
    let leaves_1t = assert_zero_alloc("Exact ET reg 1T", || {
        ws_reg.build_trees_zero_alloc(&pool1).unwrap()
    });
    let leaves_4t = assert_zero_alloc("Exact ET reg 4T", || {
        ws_reg.build_trees_zero_alloc(&pool4).unwrap()
    });
    assert_eq!(leaves_1t, leaves_4t);
    assert!(leaves_1t > 8);

    let mut ws_mc = ExactForestWorkspace::try_new_extra_trees_classification(
        RowBlockView::from(view),
        Some(&kinds),
        FloatSlice::from_f64(&y_mc),
        Some(FloatSlice::from_f64(&weights)),
        ClassificationCriterion::Entropy,
        8,
        Some(5),
        2,
        2,
        MaxFeatures::Sqrt,
        2,
        false,
        None,
        false,
        9006,
        4,
        &pool4,
    )
    .unwrap();
    let mc_leaves_1t = assert_zero_alloc("Exact ET mc 1T", || {
        ws_mc.build_trees_zero_alloc(&pool1).unwrap()
    });
    let mc_leaves_4t = assert_zero_alloc("Exact ET mc 4T", || {
        ws_mc.build_trees_zero_alloc(&pool4).unwrap()
    });
    assert_eq!(mc_leaves_1t, mc_leaves_4t);
    assert!(mc_leaves_1t > 8);
}

// ============================================================================
// Independent MSE HistogramSplitRule (0-ULP parity with built-in Histogram RF)
// ============================================================================

struct IndependentMseHistRule;

impl HistogramSplitRule<()> for IndependentMseHistRule {
    type Scratch = Vec<(f64, usize)>;
    type Error = Infallible;

    fn make_scratch(&self, max_bins: usize) -> Result<Self::Scratch, Self::Error> {
        Ok(Vec::with_capacity(max_bins))
    }

    fn score_histogram(
        &self,
        node: &HistogramNodeContext<'_>,
        feature: &FeatureHistogramView<'_>,
        _ctx: &(),
        cat_bitset_out: &mut [u64],
        scratch: &mut Self::Scratch,
    ) -> Result<Option<HistogramSplitChoice>, Self::Error> {
        let meta = feature.meta;
        let k_fin = usize::from(meta.num_non_missing_bins());
        let (miss_g, miss_w, miss_n) = match meta.missing_bin {
            Some(mb) if meta.has_missing => {
                let b = usize::from(mb);
                (
                    feature.bins[b].sum_grad,
                    feature.bins[b].sum_hess,
                    feature.counts[b],
                )
            }
            _ => (0.0, 0.0, 0),
        };
        let min_leaf = node.min_samples_leaf;
        let wp = node.sum_hess;
        let inv_wr = node.inv_root_weight;

        let mut best: Option<(f64, HistogramSplitKind, Option<bool>)> = None;

        match meta.kind {
            FeatureKind::Numerical => {
                let fin_g = node.sum_grad - miss_g;
                let fin_w = (node.sum_hess - miss_w).max(0.0);
                let fin_n = (node.structure_rows.len() as u32).saturating_sub(miss_n);
                let mut pref_g = 0.0_f64;
                let mut pref_w = 0.0_f64;
                let mut pref_n = 0u32;
                for b in 0..k_fin.saturating_sub(1) {
                    pref_g += feature.bins[b].sum_grad;
                    pref_w += feature.bins[b].sum_hess;
                    pref_n += feature.counts[b];
                    let suf_n = fin_n.saturating_sub(pref_n);
                    if pref_n == 0 || suf_n == 0 {
                        continue;
                    }
                    let suf_g = fin_g - pref_g;
                    let suf_w = (fin_w - pref_w).max(0.0);

                    if miss_n > 0 {
                        if pref_n + miss_n >= min_leaf && suf_n >= min_leaf {
                            let g = mse_split_gain(
                                pref_g + miss_g,
                                pref_w + miss_w,
                                suf_g,
                                suf_w,
                                wp,
                                inv_wr,
                            );
                            if g > 0.0 && best.is_none_or(|(bg, _, _)| g > bg) {
                                best = Some((
                                    g,
                                    HistogramSplitKind::Numerical {
                                        threshold_bin: b as u16,
                                    },
                                    Some(true),
                                ));
                            }
                        }
                        if pref_n >= min_leaf && suf_n + miss_n >= min_leaf {
                            let g = mse_split_gain(
                                pref_g,
                                pref_w,
                                suf_g + miss_g,
                                suf_w + miss_w,
                                wp,
                                inv_wr,
                            );
                            if g > 0.0 && best.is_none_or(|(bg, _, _)| g > bg) {
                                best = Some((
                                    g,
                                    HistogramSplitKind::Numerical {
                                        threshold_bin: b as u16,
                                    },
                                    Some(false),
                                ));
                            }
                        }
                    } else if pref_n >= min_leaf && suf_n >= min_leaf {
                        let g = mse_split_gain(pref_g, pref_w, suf_g, suf_w, wp, inv_wr);
                        if g > 0.0 && best.is_none_or(|(bg, _, _)| g > bg) {
                            best = Some((
                                g,
                                HistogramSplitKind::Numerical {
                                    threshold_bin: b as u16,
                                },
                                Some(pref_n >= suf_n),
                            ));
                        }
                    }
                }
                if miss_n > 0 && fin_n >= min_leaf && miss_n >= min_leaf {
                    let g = mse_split_gain(fin_g, fin_w, miss_g, miss_w, wp, inv_wr);
                    if g > 0.0 && best.is_none_or(|(bg, _, _)| g > bg) {
                        best = Some((
                            g,
                            HistogramSplitKind::Numerical {
                                threshold_bin: (k_fin - 1) as u16,
                            },
                            Some(false),
                        ));
                    }
                }
            }
            FeatureKind::Categorical { .. } => {
                // Fisher optimal 1D ordering over active non-missing bins.
                scratch.clear();
                let mut fin_g = 0.0_f64;
                let mut fin_w = 0.0_f64;
                let mut fin_n = 0u32;
                for b in 0..k_fin {
                    if feature.counts[b] > 0 {
                        fin_g += feature.bins[b].sum_grad;
                        fin_w += feature.bins[b].sum_hess;
                        fin_n += feature.counts[b];
                        let mean = if feature.bins[b].sum_hess > 0.0 {
                            feature.bins[b].sum_grad / feature.bins[b].sum_hess
                        } else {
                            0.0
                        };
                        scratch.push((mean, b));
                    }
                }
                scratch.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                let req_words = k_fin.div_ceil(64).max(1);
                let mut pref_g = 0.0_f64;
                let mut pref_w = 0.0_f64;
                let mut pref_n = 0u32;
                let mut best_k: Option<(usize, bool, f64)> = None;
                for i in 0..scratch.len() {
                    let b = scratch[i].1;
                    pref_g += feature.bins[b].sum_grad;
                    pref_w += feature.bins[b].sum_hess;
                    pref_n += feature.counts[b];
                    let suf_n = fin_n - pref_n;
                    let suf_g = fin_g - pref_g;
                    let suf_w = (fin_w - pref_w).max(0.0);
                    if i + 1 < scratch.len() {
                        if miss_n > 0 {
                            if pref_n + miss_n >= min_leaf && suf_n >= min_leaf {
                                let g = mse_split_gain(
                                    pref_g + miss_g,
                                    pref_w + miss_w,
                                    suf_g,
                                    suf_w,
                                    wp,
                                    inv_wr,
                                );
                                if g > 0.0 && best_k.is_none_or(|(_, _, bg)| g > bg) {
                                    best_k = Some((i + 1, true, g));
                                }
                            }
                            if pref_n >= min_leaf && suf_n + miss_n >= min_leaf {
                                let g = mse_split_gain(
                                    pref_g,
                                    pref_w,
                                    suf_g + miss_g,
                                    suf_w + miss_w,
                                    wp,
                                    inv_wr,
                                );
                                if g > 0.0 && best_k.is_none_or(|(_, _, bg)| g > bg) {
                                    best_k = Some((i + 1, false, g));
                                }
                            }
                        } else if pref_n >= min_leaf && suf_n >= min_leaf {
                            let g = mse_split_gain(pref_g, pref_w, suf_g, suf_w, wp, inv_wr);
                            if g > 0.0 && best_k.is_none_or(|(_, _, bg)| g > bg) {
                                best_k = Some((i + 1, pref_n >= suf_n, g));
                            }
                        }
                    }
                }
                if let Some((k_len, dl, g)) = best_k {
                    cat_bitset_out[..req_words].fill(0);
                    for &(_, b) in scratch.iter().take(k_len) {
                        cat_bitset_out[b >> 6] |= 1u64 << (b & 63);
                    }
                    best = Some((
                        g,
                        HistogramSplitKind::Categorical {
                            cat_words: req_words as u16,
                        },
                        Some(dl),
                    ));
                }
            }
        }

        Ok(
            best.map(|(score, kind, default_left)| HistogramSplitChoice {
                kind,
                default_left,
                score,
            }),
        )
    }
}

fn run_histogram_split_rule_mse_matches_builtin_histogram_rf_zero_ulp() {
    let n_rows = 320usize;
    let n_cols = 6usize;
    let mut rng = Xoshiro256PlusPlus::from_seed(3010);
    let mut x = vec![0.0_f32; n_rows * n_cols];
    let mut y = vec![0.0_f64; n_rows];
    let mut w = vec![0.0_f64; n_rows];

    for r in 0..n_rows {
        let x0 = if r % 17 == 0 {
            f32::NAN
        } else {
            (rng.next_f64() * 4.0 - 2.0) as f32
        };
        let x1 = (rng.next_f64() * 4.0 - 2.0) as f32;
        let x2 = (rng.next_f64() * 4.0 - 2.0) as f32;
        // Sparse one-hot-like columns that trigger EFB bundling!
        let x3 = if r % 3 == 0 { 1.0_f32 } else { 0.0 };
        let x4 = if r % 3 == 1 { 1.0_f32 } else { 0.0 };
        let x5 = if r % 3 == 2 { 1.0_f32 } else { 0.0 };
        x[r * n_cols] = x0;
        x[r * n_cols + 1] = x1;
        x[r * n_cols + 2] = x2;
        x[r * n_cols + 3] = x3;
        x[r * n_cols + 4] = x4;
        x[r * n_cols + 5] = x5;

        let x0e = if x0.is_nan() { 0.5 } else { f64::from(x0) };
        y[r] = 3.5 * x0e - 2.0 * f64::from(x1) + 1.2 * f64::from(x2) + 2.0 * f64::from(x3)
            - 1.5 * f64::from(x4);
        w[r] = 0.5 + rng.next_f64();
    }

    let view = RowMajorView::try_new(&x, n_rows, n_cols).unwrap();
    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(4).unwrap();
    pool4.broadcast(|_, _| {});
    let kinds = vec![FeatureKind::Numerical; n_cols];
    let (qds, mappers) = QuantizedDataset::from_block(
        RowBlockView::from(view),
        &kinds,
        &BinningConfig::default(),
        &DeterminismConfig::default(),
        &pool1,
    )
    .unwrap();

    for &(prec, mtry, honest) in &[
        (GradHessPrecision::F64, MaxFeatures::All, None),
        (GradHessPrecision::F32, MaxFeatures::All, None),
        (
            GradHessPrecision::F64,
            MaxFeatures::Sqrt,
            Some(HonestConfig::new(0.5)),
        ),
        (
            GradHessPrecision::F32,
            MaxFeatures::Sqrt,
            Some(HonestConfig::new(0.5)),
        ),
    ] {
        let rf_cfg = RandomForestConfig::default()
            .with_n_trees(10)
            .with_max_depth(5)
            .with_min_samples_leaf(3)
            .with_max_features(mtry)
            .with_bootstrap(true)
            .with_honesty(honest)
            .with_leaf_membership(true)
            .with_grad_hess_precision(prec)
            .with_seed(777);

        let builtin = RandomForestRegressor::new(rf_cfg)
            .unwrap()
            .fit_quantized_f64_with_pool(&qds, &mappers, &y, Some(&w), &pool4)
            .unwrap();

        let custom_builder = HistogramCustomForestBuilder::new(10)
            .with_max_depth(5)
            .with_min_samples_leaf(3)
            .with_max_features(mtry)
            .with_bootstrap(true)
            .with_honesty(honest)
            .with_leaf_membership(true)
            .with_grad_hess_precision(prec)
            .with_seed(777);

        let custom_1t = custom_builder
            .fit_quantized_with_pool(
                &qds,
                &mappers,
                &IndependentMseHistRule,
                &IdentityRelabeler,
                &(),
                Some(WeightSlice::from_f64(&w)),
                None,
                Some(&y),
                &pool1,
            )
            .unwrap();
        let custom_4t = custom_builder
            .fit_quantized_with_pool(
                &qds,
                &mappers,
                &IndependentMseHistRule,
                &IdentityRelabeler,
                &(),
                Some(WeightSlice::from_f64(&w)),
                None,
                Some(&y),
                &pool4,
            )
            .unwrap();

        let tag = format!("HistCustom(MSE) vs Builtin RF ({prec:?}, {mtry:?}, honest={honest:?})");
        assert_trees_bit_exact(
            &tag,
            builtin.ensemble().flat_trees().unwrap(),
            custom_1t.ensemble().flat_trees().unwrap(),
        );
        assert_trees_bit_exact(
            &format!("{tag} 1T vs 4T"),
            custom_1t.ensemble().flat_trees().unwrap(),
            custom_4t.ensemble().flat_trees().unwrap(),
        );
        assert_f64_bit_exact(
            &format!("{tag} preds"),
            &builtin.predict_row_major_f32(view).unwrap(),
            &custom_4t.predict_row_major_f32(view).unwrap(),
        );
        assert_eq!(builtin.leaf_membership(), custom_4t.leaf_membership());
        assert_f64_bit_exact(
            &format!("{tag} MDI"),
            builtin.feature_importances(),
            custom_4t.feature_importances(),
        );
    }

    // Verify zero-alloc under CountingAllocator for IdentityRelabeler (subtraction path).
    let mut ws = HistogramCustomForestWorkspace::try_new(
        HistogramCustomForestBuilder::new(8)
            .with_max_depth(5)
            .with_min_samples_leaf(3)
            .with_max_features(MaxFeatures::All)
            .with_grad_hess_precision(GradHessPrecision::F64)
            .with_seed(778),
        &qds,
        &mappers,
        &IndependentMseHistRule,
        &IdentityRelabeler,
        Some(WeightSlice::from_f64(&w)),
        None,
        Some(&y),
        4,
        &pool4,
    )
    .unwrap();
    assert!(ws.uses_histogram_subtraction());
    let l1 = assert_zero_alloc("HistCustom IdentityRelabeler 1T", || {
        ws.build_trees_zero_alloc(&IndependentMseHistRule, &IdentityRelabeler, &(), &pool1)
            .unwrap()
    });
    let l4 = assert_zero_alloc("HistCustom IdentityRelabeler 4T", || {
        ws.build_trees_zero_alloc(&IndependentMseHistRule, &IdentityRelabeler, &(), &pool4)
            .unwrap()
    });
    assert_eq!(l1, l4);
    assert!(l1 > 8);
}

// ============================================================================
// Non-Invariant NodeRelabeler (`IS_NODE_INVARIANT = false`) Subtraction-Bypass Oracle
// ============================================================================

struct LocalOlsCtx {
    y: Vec<f64>,
    aux: Vec<f64>,
}

/// Strictly node-dependent relabeler: computes the node-local weighted OLS slope of `y` on `aux`
/// over the current node's active rows and writes local centered residuals
/// `z_i = (y_i - y_bar_node) - beta_node * (aux_i - aux_bar_node)`.
///
/// Because `y_bar_node`, `aux_bar_node`, and `beta_node` change at EVERY child node, parent-minus-child
/// histogram subtraction would be mathematically invalid. Uses default `IS_NODE_INVARIANT = false`.
struct LocalOlsResidualRelabeler;

impl NodeRelabeler<LocalOlsCtx> for LocalOlsResidualRelabeler {
    // Explicitly rely on the fail-closed default `const IS_NODE_INVARIANT: bool = false`.
    type Scratch = ();
    type Error = Infallible;

    fn make_scratch(&self, _max_node_samples: usize) -> Result<Self::Scratch, Self::Error> {
        Ok(())
    }

    fn relabel_node(
        &self,
        node: &NodeSplitContext<'_>,
        ctx: &LocalOlsCtx,
        out_pseudo_targets: &mut [f64],
        _scratch: &mut Self::Scratch,
    ) -> Result<bool, Self::Error> {
        let mut sw = 0.0_f64;
        let mut sy = 0.0_f64;
        let mut sa = 0.0_f64;
        for (&r, &w) in node
            .structure_rows
            .iter()
            .zip(node.structure_weights.iter())
        {
            let ru = r as usize;
            sw += w;
            sy += w * ctx.y[ru];
            sa += w * ctx.aux[ru];
        }
        if sw <= 0.0 {
            return Ok(false);
        }
        let y_bar = sy / sw;
        let a_bar = sa / sw;
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for (&r, &w) in node
            .structure_rows
            .iter()
            .zip(node.structure_weights.iter())
        {
            let ru = r as usize;
            let da = ctx.aux[ru] - a_bar;
            let dy = ctx.y[ru] - y_bar;
            num += w * da * dy;
            den += w * da * da;
        }
        let beta = if den > 1e-12 { num / den } else { 0.0 };
        for (dst, &r) in out_pseudo_targets
            .iter_mut()
            .zip(node.structure_rows.iter())
        {
            let ru = r as usize;
            *dst = (ctx.y[ru] - y_bar) - beta * (ctx.aux[ru] - a_bar);
        }
        Ok(true)
    }
}

struct VarianceReductionHistRule;

impl HistogramSplitRule<LocalOlsCtx> for VarianceReductionHistRule {
    type Scratch = ();
    type Error = Infallible;

    fn make_scratch(&self, _max_bins: usize) -> Result<Self::Scratch, Self::Error> {
        Ok(())
    }

    fn score_histogram(
        &self,
        node: &HistogramNodeContext<'_>,
        feature: &FeatureHistogramView<'_>,
        _ctx: &LocalOlsCtx,
        _cat_bitset_out: &mut [u64],
        _scratch: &mut Self::Scratch,
    ) -> Result<Option<HistogramSplitChoice>, Self::Error> {
        let k_fin = usize::from(feature.meta.num_non_missing_bins());
        let min_leaf = node.min_samples_leaf;
        let mut fin_g = 0.0_f64;
        let mut fin_w = 0.0_f64;
        let mut fin_n = 0u32;
        for b in 0..k_fin {
            fin_g += feature.bins[b].sum_grad;
            fin_w += feature.bins[b].sum_hess;
            fin_n += feature.counts[b];
        }
        let mut best: Option<(f64, u16, bool)> = None;
        let mut pref_g = 0.0_f64;
        let mut pref_w = 0.0_f64;
        let mut pref_n = 0u32;
        for b in 0..k_fin.saturating_sub(1) {
            pref_g += feature.bins[b].sum_grad;
            pref_w += feature.bins[b].sum_hess;
            pref_n += feature.counts[b];
            if feature.counts[b] == 0 {
                continue;
            }
            let suf_n = fin_n - pref_n;
            if pref_n >= min_leaf && suf_n >= min_leaf {
                let suf_g = fin_g - pref_g;
                let suf_w = (fin_w - pref_w).max(0.0);
                let score = mse_split_gain(
                    pref_g,
                    pref_w,
                    suf_g,
                    suf_w,
                    node.sum_hess,
                    node.inv_root_weight,
                );
                if score > 0.0 && best.is_none_or(|(bs, _, _)| score > bs) {
                    best = Some((score, b as u16, pref_n >= suf_n));
                }
            }
        }
        Ok(best.map(|(score, tb, dl)| HistogramSplitChoice {
            kind: HistogramSplitKind::Numerical { threshold_bin: tb },
            default_left: Some(dl),
            score,
        }))
    }
}

/// Completely independent brute-force recursive oracle for node-relabeled quantized trees
/// (recomputes node-local OLS relabeling + naive bin histograms from scratch at every node).
#[derive(Clone, Debug)]
struct OracleNode {
    is_leaf: bool,
    feature: u32,
    threshold_bin: u16,
    default_left: bool,
    score: f64,
    left: Option<Box<OracleNode>>,
    right: Option<Box<OracleNode>>,
}

#[allow(clippy::too_many_arguments)]
fn build_bruteforce_relabeled_oracle(
    qds: &QuantizedDataset,
    ctx: &LocalOlsCtx,
    rows: &[u32],
    weights: &[f64],
    root_w: f64,
    depth: u32,
    max_depth: u32,
    min_leaf: usize,
) -> OracleNode {
    let sw: f64 = rows.iter().map(|&r| weights[r as usize]).sum();
    if depth >= max_depth || rows.len() < min_leaf * 2 || sw <= 0.0 {
        return OracleNode {
            is_leaf: true,
            feature: 0,
            threshold_bin: 0,
            default_left: true,
            score: 0.0,
            left: None,
            right: None,
        };
    }

    // Recompute node-local OLS residuals from scratch on `rows`.
    let sy: f64 = rows
        .iter()
        .map(|&r| weights[r as usize] * ctx.y[r as usize])
        .sum();
    let sa: f64 = rows
        .iter()
        .map(|&r| weights[r as usize] * ctx.aux[r as usize])
        .sum();
    let y_bar = sy / sw;
    let a_bar = sa / sw;
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for &r in rows {
        let ru = r as usize;
        let da = ctx.aux[ru] - a_bar;
        let dy = ctx.y[ru] - y_bar;
        num += weights[ru] * da * dy;
        den += weights[ru] * da * da;
    }
    let beta = if den > 1e-12 { num / den } else { 0.0 };
    let z: Vec<f64> = rows
        .iter()
        .map(|&r| {
            let ru = r as usize;
            (ctx.y[ru] - y_bar) - beta * (ctx.aux[ru] - a_bar)
        })
        .collect();

    let mut best: Option<(f64, u32, u16, bool)> = None;

    for f in 0..qds.n_features() {
        let meta = &qds.column_metas()[f];
        if meta.is_trivial {
            continue;
        }
        let nb = usize::from(meta.num_bins);
        let mut bg = vec![0.0_f64; nb];
        let mut bw = vec![0.0_f64; nb];
        let mut bc = vec![0u32; nb];
        for (i, &r) in rows.iter().enumerate() {
            let b = usize::from(qds.bin_at(r as usize, f).unwrap());
            let w = weights[r as usize];
            bg[b] += w * z[i];
            bw[b] += w;
            bc[b] += 1;
        }
        let fin_g: f64 = bg.iter().sum();
        let fin_w: f64 = bw.iter().sum();
        let fin_n: u32 = bc.iter().sum();
        let mut pg = 0.0_f64;
        let mut pw = 0.0_f64;
        let mut pn = 0u32;
        for b in 0..nb.saturating_sub(1) {
            pg += bg[b];
            pw += bw[b];
            pn += bc[b];
            if bc[b] == 0 {
                continue;
            }
            let sn = fin_n - pn;
            if (pn as usize) >= min_leaf && (sn as usize) >= min_leaf {
                let sg = fin_g - pg;
                let sw_r = (fin_w - pw).max(0.0);
                // Pure first-principles factored MSE split gain (zero `impurity.rs` calls).
                let sc = if pw > 0.0 && sw_r > 0.0 && sw > 0.0 {
                    let d = pg / pw - sg / sw_r;
                    (pw * sw_r) / (sw * root_w) * d * d
                } else {
                    0.0
                };
                if sc > 0.0 {
                    let dl = pn >= sn;
                    let replace = match best {
                        None => true,
                        Some((bs, bf, btb, bdl)) => {
                            if sc != bs {
                                sc > bs
                            } else if (f as u32) != bf {
                                (f as u32) < bf
                            } else if (b as u16) != btb {
                                (b as u16) < btb
                            } else {
                                dl && !bdl
                            }
                        }
                    };
                    if replace {
                        best = Some((sc, f as u32, b as u16, dl));
                    }
                }
            }
        }
    }

    let Some((score, feat, tb, dl)) = best else {
        return OracleNode {
            is_leaf: true,
            feature: 0,
            threshold_bin: 0,
            default_left: true,
            score: 0.0,
            left: None,
            right: None,
        };
    };

    let mut l_rows = Vec::new();
    let mut r_rows = Vec::new();
    for &r in rows {
        let b = qds.bin_at(r as usize, feat as usize).unwrap();
        if b <= tb {
            l_rows.push(r);
        } else {
            r_rows.push(r);
        }
    }

    OracleNode {
        is_leaf: false,
        feature: feat,
        threshold_bin: tb,
        default_left: dl,
        score,
        left: Some(Box::new(build_bruteforce_relabeled_oracle(
            qds,
            ctx,
            &l_rows,
            weights,
            root_w,
            depth + 1,
            max_depth,
            min_leaf,
        ))),
        right: Some(Box::new(build_bruteforce_relabeled_oracle(
            qds,
            ctx,
            &r_rows,
            weights,
            root_w,
            depth + 1,
            max_depth,
            min_leaf,
        ))),
    }
}

fn verify_tree_matches_oracle(
    tree: &FlatTree,
    mappers: &arborsum_core::BinMappers,
    node_idx: usize,
    oracle: &OracleNode,
) {
    let n = &tree.nodes()[node_idx];
    assert_eq!(n.is_leaf(), oracle.is_leaf, "leaf mismatch at {node_idx}");
    if !oracle.is_leaf {
        assert_eq!(n.feature, oracle.feature, "feature mismatch at {node_idx}");
        let expected_thresh = mappers[oracle.feature as usize]
            .numerical_upper_bounds()
            .unwrap()[usize::from(oracle.threshold_bin)];
        assert_eq!(
            n.threshold().to_bits(),
            expected_thresh.to_bits(),
            "threshold mismatch at {node_idx}"
        );
        assert_eq!(
            n.default_left(),
            oracle.default_left,
            "default_left mismatch at {node_idx}"
        );
        let stat = &tree.stats().unwrap()[node_idx];
        assert!(
            (stat.split_gain - oracle.score).abs() <= 1e-12 * oracle.score.abs().max(1.0),
            "split gain mismatch at {node_idx}: got {}, expected {}",
            stat.split_gain,
            oracle.score
        );
        verify_tree_matches_oracle(
            tree,
            mappers,
            n.left_child as usize,
            oracle.left.as_ref().unwrap(),
        );
        verify_tree_matches_oracle(
            tree,
            mappers,
            n.right_child() as usize,
            oracle.right.as_ref().unwrap(),
        );
    }
}

fn run_non_invariant_node_relabeler_strictly_bypasses_subtraction_and_matches_oracle_zero_ulp() {
    // Compile-time proof that `NodeRelabeler::IS_NODE_INVARIANT` defaults to `false`.
    const {
        assert!(!<LocalOlsResidualRelabeler as NodeRelabeler<LocalOlsCtx>>::IS_NODE_INVARIANT);
        assert!(<IdentityRelabeler as NodeRelabeler<LocalOlsCtx>>::IS_NODE_INVARIANT);
    }

    let n_rows = 200usize;
    let n_cols = 4usize;
    let mut rng = Xoshiro256PlusPlus::from_seed(3020);
    let mut x = vec![0.0_f64; n_rows * n_cols];
    let mut y = vec![0.0_f64; n_rows];
    let mut aux = vec![0.0_f64; n_rows];
    let mut w = vec![0.0_f64; n_rows];

    for r in 0..n_rows {
        let x0 = rng.next_f64() * 2.0 - 1.0;
        let x1 = rng.next_f64() * 2.0 - 1.0;
        let x2 = rng.next_f64() * 2.0 - 1.0;
        let x3 = rng.next_f64() * 2.0 - 1.0;
        x[r * n_cols] = x0;
        x[r * n_cols + 1] = x1;
        x[r * n_cols + 2] = x2;
        x[r * n_cols + 3] = x3;
        let a = rng.next_f64() * 2.0 - 1.0;
        // Nonlinear interaction so local OLS slope changes drastically between parent and children!
        let slope = if x0 > 0.0 { 4.0 } else { -3.0 };
        let residual_signal = if x1 > 0.2 { 2.5 } else { -1.5 } + 1.2 * x2;
        aux[r] = a;
        y[r] = slope * a + residual_signal;
        w[r] = 0.5 + 1.5 * rng.next_f64();
    }

    let ctx = LocalOlsCtx { y: y.clone(), aux };
    let view = RowMajorView::try_new(&x, n_rows, n_cols).unwrap();
    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(4).unwrap();
    pool4.broadcast(|_, _| {});
    let kinds = vec![FeatureKind::Numerical; n_cols];
    let (qds, mappers) = QuantizedDataset::from_block(
        RowBlockView::from(view),
        &kinds,
        &BinningConfig::default(),
        &DeterminismConfig::default(),
        &pool1,
    )
    .unwrap();

    // Fit 1-tree deterministic full-data tree (`mtry = All`, `bootstrap = false`) and compare
    // bit-for-bit against the brute-force independent node-relabeled scalar oracle!
    let builder_1 = HistogramCustomForestBuilder::new(1)
        .with_max_depth(4)
        .with_min_samples_leaf(6)
        .with_max_features(MaxFeatures::All)
        .with_bootstrap(false)
        .with_grad_hess_precision(GradHessPrecision::F64)
        .with_leaf_membership(true)
        .with_seed(42);

    let fitted = builder_1
        .fit_quantized_with_pool(
            &qds,
            &mappers,
            &VarianceReductionHistRule,
            &LocalOlsResidualRelabeler,
            &ctx,
            Some(WeightSlice::from_f64(&w)),
            None,
            Some(&y),
            &pool1,
        )
        .unwrap();

    let all_rows: Vec<u32> = (0..n_rows as u32).collect();
    let root_w: f64 = w.iter().sum();
    let oracle_root = build_bruteforce_relabeled_oracle(&qds, &ctx, &all_rows, &w, root_w, 0, 4, 6);
    assert!(!oracle_root.is_leaf, "tree must split non-trivially");
    let built_tree = &fitted.ensemble().flat_trees().unwrap()[0];
    verify_tree_matches_oracle(built_tree, &mappers, 0, &oracle_root);

    // Multi-tree 0-ULP 1T == 4T determinism + HonestConfig + zero-alloc workspace verification.
    let builder_multi = HistogramCustomForestBuilder::new(12)
        .with_max_depth(4)
        .with_min_samples_leaf(4)
        .with_max_features(MaxFeatures::All)
        .with_bootstrap(true)
        .with_honesty(HonestConfig::new(0.5))
        .with_grad_hess_precision(GradHessPrecision::F64)
        .with_leaf_membership(true)
        .with_seed(43);

    let m1 = builder_multi
        .fit_quantized_with_pool(
            &qds,
            &mappers,
            &VarianceReductionHistRule,
            &LocalOlsResidualRelabeler,
            &ctx,
            Some(WeightSlice::from_f64(&w)),
            None,
            Some(&y),
            &pool1,
        )
        .unwrap();
    let m4 = builder_multi
        .fit_quantized_with_pool(
            &qds,
            &mappers,
            &VarianceReductionHistRule,
            &LocalOlsResidualRelabeler,
            &ctx,
            Some(WeightSlice::from_f64(&w)),
            None,
            Some(&y),
            &pool4,
        )
        .unwrap();
    assert_trees_bit_exact(
        "non-invariant NodeRelabeler 1T vs 4T",
        m1.ensemble().flat_trees().unwrap(),
        m4.ensemble().flat_trees().unwrap(),
    );
    assert_f64_bit_exact(
        "non-invariant NodeRelabeler preds 1T vs 4T",
        &m1.predict_row_major_f64(view).unwrap(),
        &m4.predict_row_major_f64(view).unwrap(),
    );
    assert_eq!(m1.leaf_membership(), m4.leaf_membership());

    let mut ws = HistogramCustomForestWorkspace::try_new(
        builder_multi,
        &qds,
        &mappers,
        &VarianceReductionHistRule,
        &LocalOlsResidualRelabeler,
        Some(WeightSlice::from_f64(&w)),
        None,
        Some(&y),
        4,
        &pool4,
    )
    .unwrap();
    // STRICT SUBTRACTION GUARD PROOF: even with `mtry == All`, subtraction MUST be disabled!
    assert!(!ws.uses_histogram_subtraction());
    let l1 = assert_zero_alloc("non-invariant NodeRelabeler 1T", || {
        ws.build_trees_zero_alloc(
            &VarianceReductionHistRule,
            &LocalOlsResidualRelabeler,
            &ctx,
            &pool1,
        )
        .unwrap()
    });
    let l4 = assert_zero_alloc("non-invariant NodeRelabeler 4T", || {
        ws.build_trees_zero_alloc(
            &VarianceReductionHistRule,
            &LocalOlsResidualRelabeler,
            &ctx,
            &pool4,
        )
        .unwrap()
    });
    assert_eq!(l1, l4);
    assert!(l1 > 12);
}

// ============================================================================
// Generic `&Ctx: Sync` on `ExactCustomForestBuilder` & `ExactCustomForestWorkspace`
// ============================================================================

struct CtxExactRule;

struct CtxExactScratch {
    z: Vec<f64>,
    sum_z: f64,
    total_w: f64,
}

impl ExactSplitRule<LocalOlsCtx> for CtxExactRule {
    type Scratch = CtxExactScratch;
    type Error = Infallible;

    fn make_scratch(&self, max_node_samples: usize) -> Result<Self::Scratch, Self::Error> {
        Ok(CtxExactScratch {
            z: vec![0.0_f64; max_node_samples],
            sum_z: 0.0,
            total_w: 0.0,
        })
    }

    fn prepare_node_with_ctx(
        &self,
        node: &NodeSplitContext<'_>,
        ctx: &LocalOlsCtx,
        scratch: &mut Self::Scratch,
    ) -> Result<bool, Self::Error> {
        let m = node.structure_rows.len();
        if m < (node.min_samples_leaf as usize) * 2 || node.total_weight <= 0.0 {
            return Ok(false);
        }
        let mut sy = 0.0_f64;
        let mut sa = 0.0_f64;
        for (&r, &w) in node
            .structure_rows
            .iter()
            .zip(node.structure_weights.iter())
        {
            sy += w * ctx.y[r as usize];
            sa += w * ctx.aux[r as usize];
        }
        let y_bar = sy / node.total_weight;
        let a_bar = sa / node.total_weight;
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for (&r, &w) in node
            .structure_rows
            .iter()
            .zip(node.structure_weights.iter())
        {
            let da = ctx.aux[r as usize] - a_bar;
            let dy = ctx.y[r as usize] - y_bar;
            num += w * da * dy;
            den += w * da * da;
        }
        let beta = if den > 1e-12 { num / den } else { 0.0 };
        let mut sz = 0.0_f64;
        for i in 0..m {
            let ru = node.structure_rows[i] as usize;
            let zi = (ctx.y[ru] - y_bar) - beta * (ctx.aux[ru] - a_bar);
            scratch.z[i] = zi;
            sz += node.structure_weights[i] * zi;
        }
        scratch.sum_z = sz;
        scratch.total_w = node.total_weight;
        Ok(true)
    }

    fn score_feature_with_ctx(
        &self,
        node: &NodeSplitContext<'_>,
        feature: &SortedNumericalFeature<'_>,
        _ctx: &LocalOlsCtx,
        scratch: &mut Self::Scratch,
    ) -> Result<Option<NumericalSplitChoice>, Self::Error> {
        let min_leaf = node.min_samples_leaf as usize;
        let n_fin = feature.sorted_values.len();
        let inv_wr = 1.0 / node.root_weight;

        let mut best: Option<NumericalSplitChoice> = None;
        let mut pref_z = 0.0_f64;
        let mut pref_w = 0.0_f64;
        let mut cursor = 0usize;
        for &cut_u32 in feature.distinct_cut_ends {
            let k = cut_u32 as usize;
            while cursor < k {
                let lp = feature.finite_local_order[cursor] as usize;
                let w = node.structure_weights[lp];
                pref_w += w;
                pref_z += w * scratch.z[lp];
                cursor += 1;
            }
            let r_n = n_fin - k;
            if k >= min_leaf && r_n >= min_leaf {
                let suf_z = scratch.sum_z - pref_z;
                let suf_w = (scratch.total_w - pref_w).max(0.0);
                let score = mse_split_gain(pref_z, pref_w, suf_z, suf_w, scratch.total_w, inv_wr);
                if score > 0.0 && best.is_none_or(|b| score > b.score) {
                    best = Some(NumericalSplitChoice {
                        finite_left_len: cut_u32,
                        missing_left: Some(k >= r_n),
                        score,
                    });
                }
            }
        }
        Ok(best)
    }
}

fn run_exact_custom_forest_generic_ctx_determinism_and_zero_alloc() {
    let n_rows = 128usize;
    let n_cols = 4usize;
    let mut rng = Xoshiro256PlusPlus::from_seed(3030);
    let mut x = vec![0.0_f64; n_rows * n_cols];
    let mut y = vec![0.0_f64; n_rows];
    let mut aux = vec![0.0_f64; n_rows];
    for r in 0..n_rows {
        for c in 0..n_cols {
            x[r * n_cols + c] = rng.next_f64() * 2.0 - 1.0;
        }
        let a = rng.next_f64() * 2.0 - 1.0;
        aux[r] = a;
        y[r] = (if x[r * n_cols] > 0.0 { 3.0 } else { -2.0 }) * a + 1.5 * x[r * n_cols + 1];
    }
    let ctx = LocalOlsCtx { y: y.clone(), aux };
    let view = RowMajorView::try_new(&x, n_rows, n_cols).unwrap();

    let s_rows: Vec<u32> = (0..64u32).collect();
    let e_rows: Vec<u32> = (64..128u32).collect();
    let splits: Vec<TreeSampleSplit<'_>> = (0..8)
        .map(|_| TreeSampleSplit::Honest {
            structure_rows: &s_rows,
            estimation_rows: &e_rows,
        })
        .collect();

    let builder = ExactCustomForestBuilder::new(8)
        .with_max_depth(4)
        .with_min_samples_leaf(3)
        .with_max_features(MaxFeatures::Sqrt)
        .with_leaf_membership(true)
        .with_seed(55);

    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(4).unwrap();
    pool4.broadcast(|_, _| {});

    let f1 = builder
        .fit_block_with_ctx_and_pool(
            RowBlockView::from(view),
            &splits,
            &CtxExactRule,
            &ctx,
            None,
            Some(&y),
            &pool1,
        )
        .map_err(|e| match e {
            CustomFitError::Arbor(a) => a,
            CustomFitError::Rule(never) => match never {},
        })
        .unwrap();
    let f4 = builder
        .fit_block_with_ctx_and_pool(
            RowBlockView::from(view),
            &splits,
            &CtxExactRule,
            &ctx,
            None,
            Some(&y),
            &pool4,
        )
        .map_err(|e| match e {
            CustomFitError::Arbor(a) => a,
            CustomFitError::Rule(never) => match never {},
        })
        .unwrap();

    assert_trees_bit_exact(
        "ExactCustomForestBuilder<&Ctx> 1T vs 4T",
        f1.ensemble().flat_trees().unwrap(),
        f4.ensemble().flat_trees().unwrap(),
    );
    assert_f64_bit_exact(
        "ExactCustomForestBuilder<&Ctx> preds 1T vs 4T",
        &f1.predict_block(RowBlockView::from(view)).unwrap(),
        &f4.predict_block(RowBlockView::from(view)).unwrap(),
    );
    assert_eq!(f1.leaf_membership(), f4.leaf_membership());

    let mut ws = ExactCustomForestWorkspace::<CtxExactRule, LocalOlsCtx>::try_new_with_ctx(
        builder,
        RowBlockView::from(view),
        &splits,
        &CtxExactRule,
        None,
        Some(&y),
        4,
        &pool4,
    )
    .unwrap();
    let l1 = assert_zero_alloc("ExactCustomForestWorkspace<&Ctx> 1T", || {
        ws.build_trees_zero_alloc_with_ctx(&splits, &CtxExactRule, &ctx, &pool1)
            .unwrap()
    });
    let l4 = assert_zero_alloc("ExactCustomForestWorkspace<&Ctx> 4T", || {
        ws.build_trees_zero_alloc_with_ctx(&splits, &CtxExactRule, &ctx, &pool4)
            .unwrap()
    });
    assert_eq!(l1, l4);
    assert!(l1 > 8);
}

fn run_opt_forest_packed_mult_mc_kernel_bitset_and_hist_cart_oracles() {
    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(4).unwrap();
    // Synchronize newly spawned worker threads past runtime TLS startup before zero-alloc checks.
    pool4.broadcast(|_, _| {});
    let mut rng = Xoshiro256PlusPlus::from_seed(0xF05E_5701);

    // 1. Multiclass Exact RF + Exact ExtraTrees with `bootstrap = true` (`packed_mult`),
    //    `mtry = Sqrt` (multi-tree fused presort), and OOB (64-row-word tree-major dynamic OOB):
    //    strict `0`-ULP `1T == 4T` determinism and valid OOB accuracy.
    {
        let n_rows = 384usize;
        let n_cols = 12usize;
        let mut x = vec![0.0_f32; n_rows * n_cols];
        let mut y_mc = vec![0.0_f32; n_rows];
        for r in 0..n_rows {
            for c in 0..n_cols {
                x[r * n_cols + c] = ((rng.next_u64() as f64 / u64::MAX as f64) * 4.0 - 2.0) as f32;
            }
            let s = x[r * n_cols] + 0.7 * x[r * n_cols + 1] - 0.5 * x[r * n_cols + 2];
            y_mc[r] = if s < -1.0 {
                0.0
            } else if s < 0.0 {
                1.0
            } else if s < 1.0 {
                2.0
            } else {
                3.0
            };
        }
        let view = RowMajorView::try_new(&x, n_rows, n_cols).unwrap();

        let rf_cfg = RandomForestConfig::default()
            .with_split_strategy(SplitStrategy::Exact)
            .with_n_trees(16)
            .with_max_depth(8)
            .with_min_samples_leaf(3)
            .with_max_features(MaxFeatures::Sqrt)
            .with_bootstrap(true)
            .with_oob_score(true)
            .with_leaf_membership(true)
            .with_seed(9101);
        let rf1 = RandomForestClassifier::new(rf_cfg, ClassificationCriterion::Gini)
            .unwrap()
            .fit_block_with_pool(
                RowBlockView::from(view),
                &y_mc,
                ForestFitOptions::new(),
                &pool1,
            )
            .unwrap();
        let rf4 = RandomForestClassifier::new(rf_cfg, ClassificationCriterion::Gini)
            .unwrap()
            .fit_block_with_pool(
                RowBlockView::from(view),
                &y_mc,
                ForestFitOptions::new(),
                &pool4,
            )
            .unwrap();
        assert_trees_bit_exact(
            "Exact MC RF packed_mult+presort 1T vs 4T",
            rf1.ensemble().flat_trees().unwrap(),
            rf4.ensemble().flat_trees().unwrap(),
        );
        assert_eq!(
            rf1.oob_score().unwrap().to_bits(),
            rf4.oob_score().unwrap().to_bits()
        );
        assert_f64_bit_exact(
            "Exact MC RF OOB preds 1T vs 4T",
            rf1.oob_decision_function().unwrap(),
            rf4.oob_decision_function().unwrap(),
        );
        // Multiclass (`trees_stride == 4`) SparseKernelWeights `seq == 1T == 4T` parity.
        let kw_mc_seq = rf4
            .kernel_weights_block_seq(RowBlockView::from(view))
            .unwrap();
        let kw_mc_1t = rf4
            .kernel_weights_block_with_pool(RowBlockView::from(view), &pool1)
            .unwrap();
        let kw_mc_4t = rf4
            .kernel_weights_block_with_pool(RowBlockView::from(view), &pool4)
            .unwrap();
        assert_eq!(kw_mc_seq.indptr(), kw_mc_1t.indptr());
        assert_eq!(kw_mc_seq.indices(), kw_mc_1t.indices());
        assert_f64_bit_exact("MC kw seq vs 1T", kw_mc_seq.values(), kw_mc_1t.values());
        assert_eq!(kw_mc_seq.indptr(), kw_mc_4t.indptr());
        assert_eq!(kw_mc_seq.indices(), kw_mc_4t.indices());
        assert_f64_bit_exact("MC kw seq vs 4T", kw_mc_seq.values(), kw_mc_4t.values());

        let et_cfg = ExtraTreesConfig::default()
            .with_split_strategy(SplitStrategy::Exact)
            .with_n_trees(16)
            .with_max_depth(8)
            .with_min_samples_leaf(3)
            .with_max_features(MaxFeatures::Sqrt)
            .with_bootstrap(true)
            .with_oob_score(true)
            .with_seed(9102);
        let et1 = ExtraTreesClassifier::new(et_cfg, ClassificationCriterion::Gini)
            .unwrap()
            .fit_block_with_pool(
                RowBlockView::from(view),
                &y_mc,
                ForestFitOptions::new(),
                &pool1,
            )
            .unwrap();
        let et4 = ExtraTreesClassifier::new(et_cfg, ClassificationCriterion::Gini)
            .unwrap()
            .fit_block_with_pool(
                RowBlockView::from(view),
                &y_mc,
                ForestFitOptions::new(),
                &pool4,
            )
            .unwrap();
        assert_trees_bit_exact(
            "Exact MC ET bootstrap packed_mult 1T vs 4T",
            et1.ensemble().flat_trees().unwrap(),
            et4.ensemble().flat_trees().unwrap(),
        );
        assert_eq!(
            et1.oob_score().unwrap().to_bits(),
            et4.oob_score().unwrap().to_bits()
        );
    }

    // 2. High-NNZ `SparseKernelWeights` (`n_train = 4_200 > 4096` multi-word `seen_l0` +
    //    `total_nnz >= 8_192` Pass-2 dynamic parallel CSR scatter) across RowMajorF32,
    //    RowMajorF64, and ColMajorF32 vs independent row-by-row dense oracle (`0`-ULP).
    {
        let n_train = 4_200usize;
        let n_query = 128usize;
        let n_cols = 8usize;
        let mut x_tr = vec![0.0_f32; n_train * n_cols];
        let mut y_tr = vec![0.0_f32; n_train];
        for r in 0..n_train {
            for c in 0..n_cols {
                x_tr[r * n_cols + c] =
                    ((rng.next_u64() as f64 / u64::MAX as f64) * 2.0 - 1.0) as f32;
            }
            y_tr[r] = 2.0 * x_tr[r * n_cols] - x_tr[r * n_cols + 1];
        }
        let mut x_q_f32 = vec![0.0_f32; n_query * n_cols];
        let mut x_q_f64 = vec![0.0_f64; n_query * n_cols];
        let mut x_q_col = vec![0.0_f32; n_query * n_cols];
        for r in 0..n_query {
            for c in 0..n_cols {
                let v = ((rng.next_u64() as f64 / u64::MAX as f64) * 2.0 - 1.0) as f32;
                x_q_f32[r * n_cols + c] = v;
                x_q_f64[r * n_cols + c] = f64::from(v);
                x_q_col[c * n_query + r] = v;
            }
        }
        let tr_view = RowMajorView::try_new(&x_tr, n_train, n_cols).unwrap();
        let rf = RandomForestRegressor::new(
            RandomForestConfig::default()
                .with_split_strategy(SplitStrategy::Exact)
                .with_n_trees(24)
                .with_max_depth(6)
                .with_min_samples_leaf(12)
                .with_honesty(Some(HonestConfig::default()))
                .with_leaf_membership(true)
                .with_seed(9103),
        )
        .unwrap()
        .fit_block_with_pool(
            RowBlockView::from(tr_view),
            &y_tr,
            ForestFitOptions::new(),
            &pool4,
        )
        .unwrap();

        let q_rm32 = RowBlockView::from(RowMajorView::try_new(&x_q_f32, n_query, n_cols).unwrap());
        let q_rm64 = RowBlockView::from(RowMajorView::try_new(&x_q_f64, n_query, n_cols).unwrap());
        let q_cm32 = RowBlockView::from(ColMajorView::try_new(&x_q_col, n_query, n_cols).unwrap());

        let kw_seq = rf.kernel_weights_block_seq(q_rm32).unwrap();
        let kw_1t = rf.kernel_weights_block_with_pool(q_rm32, &pool1).unwrap();
        let kw_4t = rf.kernel_weights_block_with_pool(q_rm32, &pool4).unwrap();
        let kw_f64 = rf.kernel_weights_block_with_pool(q_rm64, &pool4).unwrap();
        let kw_col = rf.kernel_weights_block_with_pool(q_cm32, &pool4).unwrap();

        assert!(
            kw_4t.nnz() >= 8_192,
            "expected Pass-2 parallel CSR path (>= 8192 NNZ), got {}",
            kw_4t.nnz()
        );
        for (label, other) in [
            ("1T", &kw_1t),
            ("4T", &kw_4t),
            ("RowMajorF64", &kw_f64),
            ("ColMajorF32", &kw_col),
        ] {
            assert_eq!(kw_seq.indptr(), other.indptr(), "indptr mismatch ({label})");
            assert_eq!(
                kw_seq.indices(),
                other.indices(),
                "indices mismatch ({label})"
            );
            assert_f64_bit_exact(
                &format!("kw values ({label})"),
                kw_seq.values(),
                other.values(),
            );
        }

        // Independent dense row oracle check on sampled rows across `0..n_query`.
        let mut dense_row = vec![0.0_f64; n_train];
        for q in [0usize, 15, 16, 63, 64, n_query - 1] {
            rf.kernel_weights_row_f32_into(&x_q_f32[q * n_cols..(q + 1) * n_cols], &mut dense_row)
                .unwrap();
            let (cols, vals) = kw_4t.row(q).unwrap();
            let mut sum_w = 0.0_f64;
            let mut pos = 0usize;
            for (i, &dw) in dense_row.iter().enumerate() {
                if dw != 0.0 {
                    assert_eq!(cols[pos], i as u32);
                    assert_eq!(vals[pos].to_bits(), dw.to_bits());
                    sum_w += vals[pos];
                    pos += 1;
                }
            }
            assert_eq!(pos, cols.len());
            assert!((sum_w - 1.0).abs() <= 1e-14);
        }
    }

    // 3. Histogram CART work-proportional thread sizing: `0`-ULP `1T == 4T` across one-shot
    //    `fit_row_major_f64` and caller-pool `fit_quantized_f64_with_pool`.
    {
        let n_rows = 2_048usize;
        let n_cols = 16usize;
        let mut x = vec![0.0_f64; n_rows * n_cols];
        let mut y = vec![0.0_f64; n_rows];
        for r in 0..n_rows {
            for c in 0..n_cols {
                x[r * n_cols + c] = (rng.next_u64() as f64 / u64::MAX as f64) * 4.0 - 2.0;
            }
            y[r] = 3.0 * x[r * n_cols] - 1.5 * x[r * n_cols + 1] + 0.25 * x[r * n_cols + 2];
        }
        let view = RowMajorView::try_new(&x, n_rows, n_cols).unwrap();
        let c1 = CartRegressor::new(
            CartConfig::default()
                .with_split_strategy(SplitStrategy::Histogram)
                .with_max_depth(8)
                .with_min_samples_leaf(4)
                .with_threads(1)
                .with_seed(9104),
        )
        .unwrap();
        let c4 = CartRegressor::new(
            CartConfig::default()
                .with_split_strategy(SplitStrategy::Histogram)
                .with_max_depth(8)
                .with_min_samples_leaf(4)
                .with_threads(4)
                .with_seed(9104),
        )
        .unwrap();
        let m1 = c1.fit_row_major_f64(view, &y).unwrap();
        let m4 = c4.fit_row_major_f64(view, &y).unwrap();
        assert_trees_bit_exact(
            "Hist CART one-shot 1T vs 4T",
            m1.ensemble().flat_trees().unwrap(),
            m4.ensemble().flat_trees().unwrap(),
        );

        let det = DeterminismConfig {
            seed: 9104,
            deterministic: true,
            ..DeterminismConfig::default()
        };
        let (qds, mappers) = QuantizedDataset::from_block(
            RowBlockView::from(view),
            &vec![FeatureKind::Numerical; n_cols],
            &BinningConfig::default(),
            &det,
            &pool4,
        )
        .unwrap();
        let mq1 = c1
            .fit_quantized_f64_with_pool(&qds, &mappers, &y, None, &pool1)
            .unwrap();
        let mq4 = c4
            .fit_quantized_f64_with_pool(&qds, &mappers, &y, None, &pool4)
            .unwrap();
        assert_trees_bit_exact(
            "Hist CART quantized_with_pool 1T vs 4T",
            mq1.ensemble().flat_trees().unwrap(),
            mq4.ensemble().flat_trees().unwrap(),
        );

        let y_cls: Vec<f64> = y.iter().map(|&v| if v > 0.0 { 1.0 } else { 0.0 }).collect();
        let cc1 = CartClassifier::new(
            CartConfig::default()
                .with_split_strategy(SplitStrategy::Histogram)
                .with_max_depth(8)
                .with_min_samples_leaf(4)
                .with_threads(1)
                .with_seed(9105),
            ClassificationCriterion::Gini,
        )
        .unwrap();
        let cc4 = CartClassifier::new(
            CartConfig::default()
                .with_split_strategy(SplitStrategy::Histogram)
                .with_max_depth(8)
                .with_min_samples_leaf(4)
                .with_threads(4)
                .with_seed(9105),
            ClassificationCriterion::Gini,
        )
        .unwrap();
        let mc1 = cc1.fit_row_major_f64(view, &y_cls).unwrap();
        let mc4 = cc4.fit_row_major_f64(view, &y_cls).unwrap();
        assert_trees_bit_exact(
            "Hist CART classifier one-shot 1T vs 4T",
            mc1.ensemble().flat_trees().unwrap(),
            mc4.ensemble().flat_trees().unwrap(),
        );
    }
}

// ============================================================================
// P1 Gap #8: Multi-Channel (C = 3) + EFB-Bundled + Clustered/Stratified +
// paired_group_size Independent Brute-Force Oracle for HistogramCustomForestBuilder
// ============================================================================

/// Read-only multi-channel (`C = 3`) payload passed as `&Ctx` to `NodeRelabeler` and
/// `HistogramSplitRule`.
struct MultiChannelCtx {
    /// Per-row `C = 3` outcome channels (`len == n_rows`).
    channels: Vec<[f64; 3]>,
    /// Fixed channel prior weights (`C = 3`).
    channel_weights: [f64; 3],
}

/// Pure multi-channel node-local relabeler (`C = 3`, `IS_NODE_INVARIANT = false`):
/// at each node computes each channel's node-local weighted mean and variance, adapts channel
/// mixing weights `alpha_c(node) = w_c / (1.0 + var_c(node))`, and writes the composite
/// centered pseudo-target `z_i = sum_{c=0}^2 alpha_c(node) * (Y_{i,c} - mu_{node,c})`.
struct MultiChannelNodeRelabeler;

impl MultiChannelNodeRelabeler {
    fn compute_node_targets(
        rows: &[u32],
        weights: &[f64],
        ctx: &MultiChannelCtx,
        out: &mut [f64],
    ) -> bool {
        let mut sw = 0.0_f64;
        let mut sum_c = [0.0_f64; 3];
        for (&r, &w) in rows.iter().zip(weights.iter()) {
            sw += w;
            let yc = ctx.channels[r as usize];
            for c in 0..3 {
                sum_c[c] += w * yc[c];
            }
        }
        if sw <= 0.0 {
            return false;
        }
        let mu = [sum_c[0] / sw, sum_c[1] / sw, sum_c[2] / sw];
        let mut var_c = [0.0_f64; 3];
        for (&r, &w) in rows.iter().zip(weights.iter()) {
            let yc = ctx.channels[r as usize];
            for c in 0..3 {
                let d = yc[c] - mu[c];
                var_c[c] += w * d * d;
            }
        }
        let mut alpha = [0.0_f64; 3];
        for c in 0..3 {
            alpha[c] = ctx.channel_weights[c] / (1.0 + var_c[c] / sw);
        }
        for (dst, &r) in out.iter_mut().zip(rows.iter()) {
            let yc = ctx.channels[r as usize];
            *dst = alpha[0] * (yc[0] - mu[0])
                + alpha[1] * (yc[1] - mu[1])
                + alpha[2] * (yc[2] - mu[2]);
        }
        true
    }
}

impl NodeRelabeler<MultiChannelCtx> for MultiChannelNodeRelabeler {
    // Explicitly rely on default `IS_NODE_INVARIANT = false` (must bypass subtraction!).
    type Scratch = ();
    type Error = Infallible;

    fn make_scratch(&self, _max_node_samples: usize) -> Result<Self::Scratch, Self::Error> {
        Ok(())
    }

    fn relabel_node(
        &self,
        node: &NodeSplitContext<'_>,
        ctx: &MultiChannelCtx,
        out_pseudo_targets: &mut [f64],
        _scratch: &mut Self::Scratch,
    ) -> Result<bool, Self::Error> {
        Ok(Self::compute_node_targets(
            node.structure_rows,
            node.structure_weights,
            ctx,
            out_pseudo_targets,
        ))
    }
}

/// Pure first-principles numerical + missing-aware histogram split rule (zero `impurity.rs` calls).
struct PureNumericalMultiChannelHistRule;

#[inline]
fn pure_mse_gain(gl: f64, wl: f64, gr: f64, wr: f64, wp: f64, inv_wr: f64) -> f64 {
    if wl <= 0.0 || wr <= 0.0 || wp <= 0.0 {
        return 0.0;
    }
    let d = gl / wl - gr / wr;
    ((wl * wr) / wp) * inv_wr * d * d
}

impl HistogramSplitRule<MultiChannelCtx> for PureNumericalMultiChannelHistRule {
    type Scratch = ();
    type Error = Infallible;

    fn make_scratch(&self, _max_bins: usize) -> Result<Self::Scratch, Self::Error> {
        Ok(())
    }

    fn score_histogram(
        &self,
        node: &HistogramNodeContext<'_>,
        feature: &FeatureHistogramView<'_>,
        _ctx: &MultiChannelCtx,
        _cat_bitset_out: &mut [u64],
        _scratch: &mut Self::Scratch,
    ) -> Result<Option<HistogramSplitChoice>, Self::Error> {
        let meta = feature.meta;
        let k_fin = usize::from(meta.num_non_missing_bins());
        let min_leaf = node.min_samples_leaf;
        let wp = node.sum_hess;
        let inv_wr = node.inv_root_weight;

        let (miss_g, miss_w, miss_n) = match meta.missing_bin {
            Some(mb) if meta.has_missing => {
                let b = usize::from(mb);
                (
                    feature.bins[b].sum_grad,
                    feature.bins[b].sum_hess,
                    feature.counts[b],
                )
            }
            _ => (0.0, 0.0, 0),
        };
        let mut fin_g = 0.0_f64;
        let mut fin_w = 0.0_f64;
        let mut fin_n = 0u32;
        for b in 0..k_fin {
            fin_g += feature.bins[b].sum_grad;
            fin_w += feature.bins[b].sum_hess;
            fin_n += feature.counts[b];
        }

        let mut best: Option<(f64, u16, bool)> = None;
        let mut consider = |sc: f64, tb: u16, dl: bool| {
            if sc > 0.0 {
                let replace = match best {
                    None => true,
                    Some((bs, btb, bdl)) => {
                        if sc != bs {
                            sc > bs
                        } else if tb != btb {
                            tb < btb
                        } else {
                            dl && !bdl
                        }
                    }
                };
                if replace {
                    best = Some((sc, tb, dl));
                }
            }
        };

        let mut pref_g = 0.0_f64;
        let mut pref_w = 0.0_f64;
        let mut pref_n = 0u32;
        for b in 0..k_fin.saturating_sub(1) {
            pref_g += feature.bins[b].sum_grad;
            pref_w += feature.bins[b].sum_hess;
            pref_n += feature.counts[b];
            if feature.counts[b] == 0 {
                continue;
            }
            let suf_n = fin_n - pref_n;
            if pref_n == 0 || suf_n == 0 {
                continue;
            }
            let suf_g = fin_g - pref_g;
            let suf_w = (fin_w - pref_w).max(0.0);
            if miss_n > 0 {
                if pref_n + miss_n >= min_leaf && suf_n >= min_leaf {
                    let sc =
                        pure_mse_gain(pref_g + miss_g, pref_w + miss_w, suf_g, suf_w, wp, inv_wr);
                    consider(sc, b as u16, true);
                }
                if pref_n >= min_leaf && suf_n + miss_n >= min_leaf {
                    let sc =
                        pure_mse_gain(pref_g, pref_w, suf_g + miss_g, suf_w + miss_w, wp, inv_wr);
                    consider(sc, b as u16, false);
                }
            } else if pref_n >= min_leaf && suf_n >= min_leaf {
                let sc = pure_mse_gain(pref_g, pref_w, suf_g, suf_w, wp, inv_wr);
                consider(sc, b as u16, pref_n >= suf_n);
            }
        }
        if miss_n > 0 && fin_n >= min_leaf && miss_n >= min_leaf {
            let sc = pure_mse_gain(fin_g, fin_w, miss_g, miss_w, wp, inv_wr);
            consider(sc, (k_fin - 1) as u16, false);
        }

        Ok(best.map(|(score, tb, dl)| HistogramSplitChoice {
            kind: HistogramSplitKind::Numerical { threshold_bin: tb },
            default_left: Some(dl),
            score,
        }))
    }
}

/// Independent brute-force recursive oracle for multi-channel (`C = 3`) + EFB-bundled +
/// Honest (`I_1` / `I_2`) quantized trees (recomputes multi-channel relabeling & raw per-bin
/// histograms from scratch at every node via `qds.bin_at`).
#[derive(Clone, Debug)]
struct MultiChannelOracleNode {
    is_leaf: bool,
    feature: u32,
    threshold_bin: u16,
    default_left: bool,
    score: f64,
    leaf_value: f64,
    left: Option<Box<MultiChannelOracleNode>>,
    right: Option<Box<MultiChannelOracleNode>>,
}

#[allow(clippy::too_many_arguments)]
fn build_bruteforce_multichannel_oracle(
    qds: &QuantizedDataset,
    ctx: &MultiChannelCtx,
    leaf_targets: &[f64],
    struct_rows: &[u32],
    est_rows: &[u32],
    weights: &[f64],
    root_w: f64,
    n_trees: usize,
    depth: u32,
    max_depth: u32,
    min_leaf: usize,
) -> MultiChannelOracleNode {
    let compute_leaf_val = |erows: &[u32]| -> f64 {
        let mut sw = 0.0_f64;
        let mut sy = 0.0_f64;
        for &r in erows {
            let ru = r as usize;
            sw += weights[ru];
            sy += weights[ru] * leaf_targets[ru];
        }
        let mean = if sw > 0.0 { sy / sw } else { 0.0 };
        mean / (n_trees as f64)
    };

    let sw: f64 = struct_rows.iter().map(|&r| weights[r as usize]).sum();
    if depth >= max_depth || struct_rows.len() < min_leaf * 2 || sw <= 0.0 {
        return MultiChannelOracleNode {
            is_leaf: true,
            feature: 0,
            threshold_bin: 0,
            default_left: true,
            score: 0.0,
            leaf_value: compute_leaf_val(est_rows),
            left: None,
            right: None,
        };
    }

    let s_weights: Vec<f64> = struct_rows.iter().map(|&r| weights[r as usize]).collect();
    let mut z = vec![0.0_f64; struct_rows.len()];
    if !MultiChannelNodeRelabeler::compute_node_targets(struct_rows, &s_weights, ctx, &mut z) {
        return MultiChannelOracleNode {
            is_leaf: true,
            feature: 0,
            threshold_bin: 0,
            default_left: true,
            score: 0.0,
            leaf_value: compute_leaf_val(est_rows),
            left: None,
            right: None,
        };
    }

    let inv_wr = 1.0 / root_w;
    let mut best: Option<(f64, u32, u16, bool)> = None;

    for f in 0..qds.n_features() {
        let meta = &qds.column_metas()[f];
        if meta.is_trivial {
            continue;
        }
        let nb = usize::from(meta.num_bins);
        let k_fin = usize::from(meta.num_non_missing_bins());
        let mut bg = vec![0.0_f64; nb];
        let mut bw = vec![0.0_f64; nb];
        let mut bc = vec![0u32; nb];
        for (i, &r) in struct_rows.iter().enumerate() {
            let b = usize::from(qds.bin_at(r as usize, f).unwrap());
            let w = weights[r as usize];
            bg[b] += w * z[i];
            bw[b] += w;
            bc[b] += 1;
        }
        let (miss_g, miss_w, miss_n) = match meta.missing_bin {
            Some(mb) if meta.has_missing => {
                let m = usize::from(mb);
                (bg[m], bw[m], bc[m])
            }
            _ => (0.0, 0.0, 0),
        };
        let fin_g: f64 = bg[..k_fin].iter().sum();
        let fin_w: f64 = bw[..k_fin].iter().sum();
        let fin_n: u32 = bc[..k_fin].iter().sum();

        let mut try_cand = |sc: f64, tb: u16, dl: bool| {
            if sc > 0.0 {
                let replace = match best {
                    None => true,
                    Some((bs, bf, btb, bdl)) => {
                        if sc != bs {
                            sc > bs
                        } else if (f as u32) != bf {
                            (f as u32) < bf
                        } else if tb != btb {
                            tb < btb
                        } else {
                            dl && !bdl
                        }
                    }
                };
                if replace {
                    best = Some((sc, f as u32, tb, dl));
                }
            }
        };

        let mut pg = 0.0_f64;
        let mut pw = 0.0_f64;
        let mut pn = 0u32;
        for b in 0..k_fin.saturating_sub(1) {
            pg += bg[b];
            pw += bw[b];
            pn += bc[b];
            if bc[b] == 0 {
                continue;
            }
            let sn = fin_n - pn;
            if pn == 0 || sn == 0 {
                continue;
            }
            let sg = fin_g - pg;
            let sw_r = (fin_w - pw).max(0.0);
            if miss_n > 0 {
                if (pn + miss_n) as usize >= min_leaf && (sn as usize) >= min_leaf {
                    try_cand(
                        pure_mse_gain(pg + miss_g, pw + miss_w, sg, sw_r, sw, inv_wr),
                        b as u16,
                        true,
                    );
                }
                if (pn as usize) >= min_leaf && (sn + miss_n) as usize >= min_leaf {
                    try_cand(
                        pure_mse_gain(pg, pw, sg + miss_g, sw_r + miss_w, sw, inv_wr),
                        b as u16,
                        false,
                    );
                }
            } else if (pn as usize) >= min_leaf && (sn as usize) >= min_leaf {
                try_cand(
                    pure_mse_gain(pg, pw, sg, sw_r, sw, inv_wr),
                    b as u16,
                    pn >= sn,
                );
            }
        }
        if miss_n > 0 && (fin_n as usize) >= min_leaf && (miss_n as usize) >= min_leaf {
            try_cand(
                pure_mse_gain(fin_g, fin_w, miss_g, miss_w, sw, inv_wr),
                (k_fin - 1) as u16,
                false,
            );
        }
    }

    let Some((score, feat, tb, dl)) = best else {
        return MultiChannelOracleNode {
            is_leaf: true,
            feature: 0,
            threshold_bin: 0,
            default_left: true,
            score: 0.0,
            leaf_value: compute_leaf_val(est_rows),
            left: None,
            right: None,
        };
    };

    let meta = &qds.column_metas()[feat as usize];
    let mb = if meta.has_missing {
        meta.missing_bin
    } else {
        None
    };
    let route_left = |r: u32| -> bool {
        let b = qds.bin_at(r as usize, feat as usize).unwrap();
        if mb == Some(b) { dl } else { b <= tb }
    };

    let mut sl_rows = Vec::new();
    let mut sr_rows = Vec::new();
    for &r in struct_rows {
        if route_left(r) {
            sl_rows.push(r);
        } else {
            sr_rows.push(r);
        }
    }
    let mut el_rows = Vec::new();
    let mut er_rows = Vec::new();
    for &r in est_rows {
        if route_left(r) {
            el_rows.push(r);
        } else {
            er_rows.push(r);
        }
    }

    let left = build_bruteforce_multichannel_oracle(
        qds,
        ctx,
        leaf_targets,
        &sl_rows,
        &el_rows,
        weights,
        root_w,
        n_trees,
        depth + 1,
        max_depth,
        min_leaf,
    );
    let right = build_bruteforce_multichannel_oracle(
        qds,
        ctx,
        leaf_targets,
        &sr_rows,
        &er_rows,
        weights,
        root_w,
        n_trees,
        depth + 1,
        max_depth,
        min_leaf,
    );

    // Phase-2 honest empty-leaf pruning: collapse splits whose estimation child has 0 weight.
    let wl_est: f64 = el_rows.iter().map(|&r| weights[r as usize]).sum();
    let wr_est: f64 = er_rows.iter().map(|&r| weights[r as usize]).sum();
    let empty_l = el_rows.is_empty() || wl_est <= 0.0;
    let empty_r = er_rows.is_empty() || wr_est <= 0.0;
    if empty_l && empty_r {
        return MultiChannelOracleNode {
            is_leaf: true,
            feature: 0,
            threshold_bin: 0,
            default_left: true,
            score: 0.0,
            leaf_value: 0.0,
            left: None,
            right: None,
        };
    }
    if empty_l {
        return right;
    }
    if empty_r {
        return left;
    }

    MultiChannelOracleNode {
        is_leaf: false,
        feature: feat,
        threshold_bin: tb,
        default_left: dl,
        score,
        leaf_value: 0.0,
        left: Some(Box::new(left)),
        right: Some(Box::new(right)),
    }
}

fn verify_multichannel_tree_matches_oracle(
    label: &str,
    tree: &FlatTree,
    mappers: &arborsum_core::BinMappers,
    node_idx: usize,
    oracle: &MultiChannelOracleNode,
) {
    let n = &tree.nodes()[node_idx];
    assert_eq!(
        n.is_leaf(),
        oracle.is_leaf,
        "{label}: leaf mismatch at {node_idx}"
    );
    if oracle.is_leaf {
        let tol = 1e-11 * oracle.leaf_value.abs().max(1.0);
        assert!(
            (n.leaf_value() - oracle.leaf_value).abs() <= tol,
            "{label}: leaf value mismatch at {node_idx}: got {}, expected {}",
            n.leaf_value(),
            oracle.leaf_value
        );
    } else {
        assert_eq!(
            n.feature, oracle.feature,
            "{label}: feature mismatch at {node_idx}"
        );
        let expected_thresh = mappers[oracle.feature as usize]
            .numerical_upper_bounds()
            .unwrap()[usize::from(oracle.threshold_bin)];
        assert_eq!(
            n.threshold().to_bits(),
            expected_thresh.to_bits(),
            "{label}: threshold mismatch at {node_idx}"
        );
        assert_eq!(
            n.default_left(),
            oracle.default_left,
            "{label}: default_left mismatch at {node_idx}"
        );
        let stat = &tree.stats().unwrap()[node_idx];
        assert!(
            (stat.split_gain - oracle.score).abs() <= 1e-11 * oracle.score.abs().max(1.0),
            "{label}: split gain mismatch at {node_idx}: got {}, expected {}",
            stat.split_gain,
            oracle.score
        );
        verify_multichannel_tree_matches_oracle(
            label,
            tree,
            mappers,
            n.left_child as usize,
            oracle.left.as_ref().unwrap(),
        );
        verify_multichannel_tree_matches_oracle(
            label,
            tree,
            mappers,
            n.right_child() as usize,
            oracle.right.as_ref().unwrap(),
        );
    }
}

fn run_histogram_custom_multichannel_efb_clustered_stratified_paired_oracle() {
    let n_rows = 320usize;
    let n_cols = 8usize;
    let mut rng = Xoshiro256PlusPlus::from_seed(0xC3EF_B501);
    let mut x = vec![0.0_f64; n_rows * n_cols];
    let mut channels = vec![[0.0_f64; 3]; n_rows];
    let mut leaf_targets = vec![0.0_f64; n_rows];
    let mut w = vec![0.0_f64; n_rows];
    let mut cluster_ids = vec![0u32; n_rows];
    let mut strata = vec![0u32; n_rows];

    // 32 clusters (10 rows each) and 4 strata (80 rows each); columns 3..8 are mutually exclusive
    // sparse indicators guaranteed to be packed into EFB bundles!
    for r in 0..n_rows {
        let x0 = if r % 17 == 0 {
            f64::NAN
        } else {
            rng.next_f64() * 4.0 - 2.0
        };
        let x1 = rng.next_f64() * 4.0 - 2.0;
        let x2 = rng.next_f64() * 4.0 - 2.0;
        x[r * n_cols] = x0;
        x[r * n_cols + 1] = x1;
        x[r * n_cols + 2] = x2;
        let active_sparse = r % 5;
        for j in 0..5 {
            x[r * n_cols + 3 + j] = if j == active_sparse {
                1.0 + 0.5 * ((r / 5) % 3) as f64
            } else {
                0.0
            };
        }

        let x0e = if x0.is_nan() { 1.5 } else { x0 };
        let s_sig = if active_sparse < 2 { 2.5 } else { -1.5 };
        // C = 3 correlated + contrasting channels driving node-dependent variance-adaptive weights:
        let y0 = 2.5 * x0e + 1.5 * s_sig + 0.3 * x1;
        let y1 = -1.8 * x1 + 2.0 * (if x0e > 0.0 { 1.0 } else { -1.0 }) + 0.8 * x2;
        let y2 = 1.2 * x2 * x2 - 0.9 * s_sig + 0.5 * x0e;
        channels[r] = [y0, y1, y2];
        leaf_targets[r] = 0.5 * y0 + 0.3 * y1 + 0.2 * y2;
        w[r] = 0.4 + 1.6 * rng.next_f64();
        cluster_ids[r] = (r / 10) as u32;
        strata[r] = (r % 4) as u32;
    }

    let ctx = MultiChannelCtx {
        channels,
        channel_weights: [1.0, 0.75, 0.5],
    };
    let view = RowMajorView::try_new(&x, n_rows, n_cols).unwrap();
    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(4).unwrap();
    pool4.broadcast(|_, _| {});
    let kinds = vec![FeatureKind::Numerical; n_cols];
    let (qds, mappers) = QuantizedDataset::from_block(
        RowBlockView::from(view),
        &kinds,
        &BinningConfig::default(),
        &DeterminismConfig::default(),
        &pool1,
    )
    .unwrap();
    assert!(
        !qds.bundles().is_empty(),
        "dataset must produce genuine EFB bundles to exercise bundled HistogramCustomForestBuilder"
    );

    let strategies = [
        (
            "Clustered",
            SamplingStrategy::Clustered {
                cluster_ids: cluster_ids.clone(),
            },
        ),
        (
            "Stratified",
            SamplingStrategy::Stratified {
                strata: strata.clone(),
            },
        ),
    ];

    for (tag, strategy) in &strategies {
        let n_trees = 6u32;
        let paired_group_size = Some(2usize);
        let honesty = Some(HonestConfig::new(0.5));
        let seed = 8842u64;

        let builder = HistogramCustomForestBuilder::new(n_trees)
            .with_max_depth(4)
            .with_min_samples_leaf(4)
            .with_max_features(MaxFeatures::All)
            .with_bootstrap(false)
            .with_max_samples(Some(SubsampleSpec::Fraction(0.45)))
            .with_honesty(honesty)
            .with_paired_group_size(paired_group_size)
            .with_grad_hess_precision(GradHessPrecision::F64)
            .with_leaf_membership(true)
            .with_seed(seed);

        let fit_1t = builder
            .fit_quantized_with_pool(
                &qds,
                &mappers,
                &PureNumericalMultiChannelHistRule,
                &MultiChannelNodeRelabeler,
                &ctx,
                Some(WeightSlice::from_f64(&w)),
                Some(strategy),
                Some(&leaf_targets),
                &pool1,
            )
            .unwrap();
        let fit_4t = builder
            .fit_quantized_with_pool(
                &qds,
                &mappers,
                &PureNumericalMultiChannelHistRule,
                &MultiChannelNodeRelabeler,
                &ctx,
                Some(WeightSlice::from_f64(&w)),
                Some(strategy),
                Some(&leaf_targets),
                &pool4,
            )
            .unwrap();

        assert_trees_bit_exact(
            &format!("HistCustom C=3 EFB {tag}+paired 1T vs 4T"),
            fit_1t.ensemble().flat_trees().unwrap(),
            fit_4t.ensemble().flat_trees().unwrap(),
        );
        assert_f64_bit_exact(
            &format!("HistCustom C=3 EFB {tag}+paired preds 1T vs 4T"),
            &fit_1t.predict_row_major_f64(view).unwrap(),
            &fit_4t.predict_row_major_f64(view).unwrap(),
        );
        assert_eq!(fit_1t.leaf_membership(), fit_4t.leaf_membership());

        // Materialize the exact `TreeSamplePlan` and verify:
        // (a) `fit_quantized_with_plan_pool` matches `fit_quantized_with_pool` to 0 ULP,
        // (b) `TreeGroupProvenance` matches & every tree's I_1/I_2 lies inside its outer half-sample,
        // (c) Clustered has zero cluster overlap across I_1/I_2; Stratified preserves all 4 strata,
        // (d) EVERY tree matches our completely independent brute-force recursive C=3 oracle!
        let plan = TreeSamplePlan::generate(
            n_rows,
            n_trees,
            false,
            Some(SubsampleSpec::Fraction(0.45)),
            honesty,
            strategy,
            paired_group_size,
            seed,
        )
        .unwrap();
        let fit_plan = builder
            .fit_quantized_with_plan_pool(
                &qds,
                &mappers,
                &plan,
                &PureNumericalMultiChannelHistRule,
                &MultiChannelNodeRelabeler,
                &ctx,
                Some(WeightSlice::from_f64(&w)),
                Some(&leaf_targets),
                &pool4,
            )
            .unwrap();
        assert_trees_bit_exact(
            &format!("HistCustom C=3 EFB {tag}+paired direct vs plan"),
            fit_1t.ensemble().flat_trees().unwrap(),
            fit_plan.ensemble().flat_trees().unwrap(),
        );

        let prov = fit_1t
            .group_provenance()
            .expect("paired_group_size must populate TreeGroupProvenance");
        assert_eq!(prov, fit_plan.group_provenance().unwrap());
        assert_eq!(prov.paired_group_size(), 2);
        assert_eq!(prov.n_groups(), (n_trees as usize) / 2);

        let splits = plan.as_sample_splits();
        let trees = fit_1t.ensemble().flat_trees().unwrap();
        for (t, split) in splits.iter().enumerate() {
            let TreeSampleSplit::Honest {
                structure_rows,
                estimation_rows,
            } = split
            else {
                panic!("expected Honest split");
            };
            let outer: BTreeSet<u32> = prov
                .tree_outer_half_sample(t)
                .unwrap()
                .iter()
                .copied()
                .collect();
            for &r in *structure_rows {
                assert!(
                    outer.contains(&r),
                    "{tag} tree {t}: structure row {r} outside group outer half-sample"
                );
            }
            for &r in *estimation_rows {
                assert!(
                    outer.contains(&r),
                    "{tag} tree {t}: estimation row {r} outside group outer half-sample"
                );
            }

            match strategy {
                SamplingStrategy::Clustered { cluster_ids } => {
                    let c1: BTreeSet<u32> = structure_rows
                        .iter()
                        .map(|&r| cluster_ids[r as usize])
                        .collect();
                    let c2: BTreeSet<u32> = estimation_rows
                        .iter()
                        .map(|&r| cluster_ids[r as usize])
                        .collect();
                    assert!(
                        c1.is_disjoint(&c2),
                        "Clustered Honest tree {t} leaked clusters across I_1 and I_2"
                    );
                }
                SamplingStrategy::Stratified { strata } => {
                    let s1: BTreeSet<u32> =
                        structure_rows.iter().map(|&r| strata[r as usize]).collect();
                    let s2: BTreeSet<u32> = estimation_rows
                        .iter()
                        .map(|&r| strata[r as usize])
                        .collect();
                    assert_eq!(s1.len(), 4, "Stratified I_1 missing strata on tree {t}");
                    assert_eq!(s2.len(), 4, "Stratified I_2 missing strata on tree {t}");
                }
                SamplingStrategy::Uniform => unreachable!(),
            }

            let root_w: f64 = structure_rows.iter().map(|&r| w[r as usize]).sum();
            let oracle_root = build_bruteforce_multichannel_oracle(
                &qds,
                &ctx,
                &leaf_targets,
                structure_rows,
                estimation_rows,
                &w,
                root_w,
                n_trees as usize,
                0,
                4,
                4,
            );
            assert!(
                !oracle_root.is_leaf,
                "{tag} tree {t} should split non-trivially"
            );
            verify_multichannel_tree_matches_oracle(
                &format!("HistCustom C=3 EFB {tag} tree {t}"),
                &trees[t],
                &mappers,
                0,
                &oracle_root,
            );
        }

        // Zero-alloc gate (`CountingAllocator == 0`) & strict subtraction-bypass proof on EFB + C=3
        // + Clustered/Stratified + paired_group_size + `mtry = Sqrt`!
        let mut ws = HistogramCustomForestWorkspace::try_new(
            builder.with_max_features(MaxFeatures::Sqrt),
            &qds,
            &mappers,
            &PureNumericalMultiChannelHistRule,
            &MultiChannelNodeRelabeler,
            Some(WeightSlice::from_f64(&w)),
            Some(strategy),
            Some(&leaf_targets),
            4,
            &pool4,
        )
        .unwrap();
        assert!(!ws.uses_histogram_subtraction());
        let l1 = assert_zero_alloc(&format!("HistCustom C=3 EFB {tag}+paired 1T"), || {
            ws.build_trees_zero_alloc(
                &PureNumericalMultiChannelHistRule,
                &MultiChannelNodeRelabeler,
                &ctx,
                &pool1,
            )
            .unwrap()
        });
        let l4 = assert_zero_alloc(&format!("HistCustom C=3 EFB {tag}+paired 4T"), || {
            ws.build_trees_zero_alloc(
                &PureNumericalMultiChannelHistRule,
                &MultiChannelNodeRelabeler,
                &ctx,
                &pool4,
            )
            .unwrap()
        });
        assert_eq!(l1, l4);
        assert!(l1 > n_trees as usize);
    }
}

#[test]
fn v03_exact_et_and_custom_forest_oracle_suite() {
    run_exact_extratrees_independent_oracle_determinism_and_adversarial_scales();
    run_histogram_split_rule_mse_matches_builtin_histogram_rf_zero_ulp();
    run_non_invariant_node_relabeler_strictly_bypasses_subtraction_and_matches_oracle_zero_ulp();
    run_exact_custom_forest_generic_ctx_determinism_and_zero_alloc();
    run_opt_forest_packed_mult_mc_kernel_bitset_and_hist_cart_oracles();
    run_histogram_custom_multichannel_efb_clustered_stratified_paired_oracle();
}
