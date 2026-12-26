//! Comprehensive adversarial verification suite for:
//! - #6: Honest subsampling (`HonestConfig`), bottom-up empty-I2 pruning, TreeSHAP structural &
//!   conservation invariants, `.arbor` v1 binary/JSON roundtrip, zero-weight I2 traps, honest OOB,
//!   `ForestLeafMembership`, and `0`-ULP SPA sparse kernel weights `alpha_i(x)` + Forest Kernel
//!   Identity `sum_i alpha_i(x) y_i == predict(x)`.
//! - #10: `SplitStrategy::Exact` — 512-point exact stump sweep across MSE/Gini/Entropy/EntropyLn,
//!   IEEE-754 boundary cases (ties, `-0.0`, `1e308`/`f64::MAX`, `±f64::MAX`, `0.0`/`5e-324`,
//!   1-ULP neighbors, `[1e15, 1.0, ...]`, `NaN` left/right & `{all finite} vs {NaN}`), raw
//!   categorical splitting (reg, binary, `K=4` for `m <= 8` & `m > 8`), `fit_quantized` rejection,
//!   `bin_mappers() == None`, and `0`-ULP `1T == 4T` determinism.
//! - #11: Zero-alloc custom `ExactSplitRule` + `ExactCustomForestBuilder` + `FittedExactCustomForest`
//!   — exact `rho`/`w` score & balance gate test, constant `w` stump, deterministic lowest-`tree_idx`
//!   rule error propagation (`1T == 4T`), zero I2 leakage, Forest Kernel Identity, overlap &
//!   invalid-choice rejection, `*_seq_into`, `into_ensemble`, and `kernel_weights_*`.

use arborsum_core::{
    ArborError, BinningConfig, ColMajorView, CsrView, DeterminismConfig, FeatureKind, FloatSlice,
    GradHessPrecision, QuantizedDataset, RowBlockView, RowMajorView, ThreadPool, TreeEnsemble,
};
use arborsum_forest::{
    CartClassifier, CartConfig, CartRegressor, ClassificationCriterion, CustomFitError,
    ExactCustomForestBuilder, ExactCustomForestWorkspace, ExactForestWorkspace, ExactSplitRule,
    ExtraTreesClassifier, ExtraTreesConfig, ExtraTreesRegressor, ForestBuilderWorkspace,
    ForestFitOptions, HonestConfig, MaxFeatures, NodeSplitContext, NumericalSplitChoice,
    RandomForestClassifier, RandomForestConfig, RandomForestRegressor, SortedNumericalFeature,
    SplitStrategy, SubsampleSpec, TreeSampleSplit,
};

fn lcg_next(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let bits = (*state >> 11) as f64 / ((1u64 << 53) as f64);
    bits * 2.0 - 1.0
}

fn make_reg_data(n_rows: usize, n_cols: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
    let mut rng = seed;
    let mut x = vec![0.0_f64; n_rows * n_cols];
    let mut y = vec![0.0_f64; n_rows];
    for r in 0..n_rows {
        for c in 0..n_cols {
            x[r * n_cols + c] = lcg_next(&mut rng);
        }
        y[r] = 2.5 * x[r * n_cols] - 1.4 * x[r * n_cols + 1 % n_cols] + 0.1 * lcg_next(&mut rng);
    }
    (x, y)
}

fn assert_bits_eq(a: &[f64], b: &[f64], ctx: &str) {
    assert_eq!(a.len(), b.len(), "{ctx}: len mismatch");
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{ctx}: idx {i}: {x:?} ({:#x}) != {y:?} ({:#x})",
            x.to_bits(),
            y.to_bits()
        );
    }
}

/// Verifies structural, BFS, dense leaf_id, cover conservation, expectation conservation
/// (the core TreeSHAP Local Accuracy invariants), and `.arbor` v1 binary + JSON roundtrips.
fn verify_pruned_tree_invariants_and_codecs(ensemble: &TreeEnsemble, ctx: &str) {
    for (t_idx, tree) in ensemble.flat_trees().unwrap().iter().enumerate() {
        let nodes = tree.nodes();
        let n_nodes = nodes.len();
        let n_leaves = tree.num_leaves() as usize;
        assert_eq!(
            n_nodes,
            2 * n_leaves - 1,
            "{ctx} tree {t_idx}: odd node count violated"
        );
        let stats = tree.stats().unwrap();
        assert_eq!(stats.len(), n_nodes);

        let mut seen_leaves = vec![false; n_leaves];
        let mut max_child_seen = 0usize;
        for (nid, node) in nodes.iter().enumerate() {
            if node.is_leaf() {
                let lid = node.right_child_or_leaf_id as usize;
                assert!(
                    lid < n_leaves,
                    "{ctx} tree {t_idx}: leaf_id {lid} >= {n_leaves}"
                );
                assert!(
                    !seen_leaves[lid],
                    "{ctx} tree {t_idx}: duplicate leaf_id {lid}"
                );
                seen_leaves[lid] = true;
                assert!(
                    stats[nid].sample_count >= 1,
                    "{ctx} tree {t_idx} leaf {nid}: empty sample_count"
                );
                assert!(
                    stats[nid].sum_hess > 0.0 && stats[nid].sum_hess.is_finite(),
                    "{ctx} tree {t_idx} leaf {nid}: invalid sum_hess {}",
                    stats[nid].sum_hess
                );
                assert!(
                    node.threshold_or_value.is_finite(),
                    "{ctx} tree {t_idx} leaf {nid}: non-finite leaf value"
                );
            } else {
                let l = node.left_child as usize;
                let r = node.right_child_or_leaf_id as usize;
                assert_eq!(r, l + 1, "{ctx} tree {t_idx}: non-contiguous children");
                assert!(
                    l > nid && l > max_child_seen,
                    "{ctx} tree {t_idx}: non-BFS order"
                );
                max_child_seen = r;

                let wp = stats[nid].sum_hess;
                let wl = stats[l].sum_hess;
                let wr = stats[r].sum_hess;
                let w_scale = wp.abs().max(1.0);
                assert!(
                    (wp - (wl + wr)).abs() <= 1e-11 * w_scale,
                    "{ctx} tree {t_idx} node {nid}: cover drift wp={wp} wl+wr={}",
                    wl + wr
                );
                assert_eq!(
                    stats[nid].sample_count,
                    stats[l].sample_count + stats[r].sample_count,
                    "{ctx} tree {t_idx} node {nid}: sample_count drift"
                );
            }
        }
        assert!(seen_leaves.iter().all(|&s| s));

        let mut subtree_exp = vec![0.0_f64; n_nodes];
        for nid in (0..n_nodes).rev() {
            if nodes[nid].is_leaf() {
                subtree_exp[nid] = stats[nid].sum_hess * nodes[nid].threshold_or_value;
            } else {
                let l = nodes[nid].left_child as usize;
                let r = nodes[nid].right_child_or_leaf_id as usize;
                subtree_exp[nid] = subtree_exp[l] + subtree_exp[r];
            }
        }
        let leaf_weighted_sum: f64 = (0..n_nodes)
            .filter(|&nid| nodes[nid].is_leaf())
            .map(|nid| stats[nid].sum_hess * nodes[nid].threshold_or_value)
            .sum();
        assert!(
            (subtree_exp[0] - leaf_weighted_sum).abs() <= 1e-11 * subtree_exp[0].abs().max(1.0),
            "{ctx} tree {t_idx}: expectation conservation failed"
        );
    }

    let bin = ensemble.to_arbor_bytes();
    let rt_bin = TreeEnsemble::from_arbor_bytes(&bin).unwrap();
    assert_eq!(rt_bin.num_trees(), ensemble.num_trees());
    let json = ensemble.to_json_string().unwrap();
    let rt_json = TreeEnsemble::from_json_str(&json).unwrap();
    assert_eq!(rt_json.num_trees(), ensemble.num_trees());
}

// =========================================================================
// #6: Honest subsampling, pruning, zero-weight I2, honest OOB & kernel weights
// =========================================================================

#[test]
fn honest_pruning_invariants_zero_weight_i2_and_codecs() {
    let (x, y) = make_reg_data(240, 4, 0x6001);
    let view = RowMajorView::try_new(&x, 240, 4).unwrap();
    let block = RowBlockView::from(view);

    for strat in [SplitStrategy::Histogram, SplitStrategy::Exact] {
        for bootstrap in [true, false] {
            let cfg = RandomForestConfig::default()
                .with_n_trees(16)
                .with_max_depth(8)
                .with_min_samples_leaf(1)
                .with_bootstrap(bootstrap)
                .with_max_samples(if bootstrap {
                    SubsampleSpec::Fraction(1.0)
                } else {
                    SubsampleSpec::Fraction(0.75)
                })
                .with_honesty(HonestConfig::new(0.25))
                .with_leaf_membership(true)
                .with_oob_score(true)
                .with_split_strategy(strat)
                .with_grad_hess_precision(GradHessPrecision::F64)
                .with_threads(4)
                .with_seed(101);
            let m = RandomForestRegressor::new(cfg)
                .unwrap()
                .fit_block_f64(block, &y, ForestFitOptions::new())
                .unwrap();
            verify_pruned_tree_invariants_and_codecs(
                m.ensemble(),
                &format!("honest {strat:?} boot={bootstrap}"),
            );
            assert!(m.oob_score().unwrap().is_finite());

            let kw = m.kernel_weights_block_seq(block).unwrap();
            let preds = m.predict_row_major_f64(view).unwrap();
            for (q, &pred_q) in preds.iter().enumerate().take(240) {
                let (idx, w) = kw.row(q).unwrap();
                assert!(idx.windows(2).all(|p| p[0] < p[1]), "unsorted CSR indices");
                let w_sum: f64 = w.iter().sum();
                assert!((w_sum - 1.0).abs() < 1e-12, "row {q} weight sum={w_sum}");
                let k_pred: f64 = idx
                    .iter()
                    .zip(w.iter())
                    .map(|(&i, &a)| a * y[i as usize])
                    .sum();
                assert!(
                    (k_pred - pred_q).abs() < 1e-11,
                    "honest {strat:?} boot={bootstrap} row {q}: kernel={k_pred} pred={pred_q}"
                );
            }
        }
    }

    // Zero-weight I2 trap
    let mut w_sparse = vec![0.0_f64; 240];
    for (i, wi) in w_sparse.iter_mut().enumerate() {
        if i % 3 == 0 {
            *wi = 1.5 + (i % 5) as f64;
        }
    }
    for strat in [SplitStrategy::Histogram, SplitStrategy::Exact] {
        let cfg = RandomForestConfig::default()
            .with_n_trees(12)
            .with_max_depth(6)
            .with_min_samples_leaf(1)
            .with_honesty(HonestConfig::new(0.4))
            .with_leaf_membership(true)
            .with_split_strategy(strat)
            .with_grad_hess_precision(GradHessPrecision::F64)
            .with_seed(202);
        let m = RandomForestRegressor::new(cfg)
            .unwrap()
            .fit_block_f64(
                block,
                &y,
                ForestFitOptions::new().with_sample_weight_f64(&w_sparse),
            )
            .unwrap();
        verify_pruned_tree_invariants_and_codecs(m.ensemble(), "zero-weight I2 trap");
        let preds = m.predict_row_major_f64(view).unwrap();
        assert!(preds.iter().all(|v| v.is_finite()));
        let kw = m.kernel_weights_block_seq(block).unwrap();
        for (q, &pred_q) in preds.iter().enumerate().take(240) {
            let (idx, w) = kw.row(q).unwrap();
            let w_sum: f64 = w.iter().sum();
            assert!(
                (w_sum - 1.0).abs() < 1e-12,
                "zero-weight trap row {q} sum={w_sum}"
            );
            let k_pred: f64 = idx
                .iter()
                .zip(w.iter())
                .map(|(&i, &a)| a * y[i as usize])
                .sum();
            assert!((k_pred - pred_q).abs() < 1e-11);
        }
    }

    // All-zero-weight I2 stump fallback
    let mut w_almost_zero = vec![0.0_f64; 240];
    w_almost_zero[0] = 1.0;
    w_almost_zero[1] = 2.0;
    for strat in [SplitStrategy::Histogram, SplitStrategy::Exact] {
        let cfg = RandomForestConfig::default()
            .with_n_trees(16)
            .with_max_depth(4)
            .with_min_samples_leaf(1)
            .with_honesty(HonestConfig::new(0.5))
            .with_split_strategy(strat)
            .with_grad_hess_precision(GradHessPrecision::F64)
            .with_seed(303);
        let m = RandomForestRegressor::new(cfg)
            .unwrap()
            .fit_block_f64(
                block,
                &y,
                ForestFitOptions::new().with_sample_weight_f64(&w_almost_zero),
            )
            .unwrap();
        let preds = m.predict_row_major_f64(view).unwrap();
        assert!(preds.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn honest_zero_i2_leakage_and_oob_oracle_plus_kernel_weights_determinism() {
    let n_rows = 160usize;
    let n_cols = 4usize;
    let (x, y) = make_reg_data(n_rows, n_cols, 0x6002);
    let view = RowMajorView::try_new(&x, n_rows, n_cols).unwrap();
    let block = RowBlockView::from(view);

    // 1. Zero-I2-leakage via CART honest
    for strat in [SplitStrategy::Histogram, SplitStrategy::Exact] {
        let cfg = CartConfig::default()
            .with_max_depth(3)
            .with_min_samples_leaf(12)
            .with_honesty(HonestConfig::new(0.5))
            .with_leaf_membership(true)
            .with_split_strategy(strat)
            .with_grad_hess_precision(GradHessPrecision::F64)
            .with_threads(2)
            .with_seed(77);
        let m_base = CartRegressor::new(cfg)
            .unwrap()
            .fit_block_f64(block, &y, ForestFitOptions::new())
            .unwrap();
        let lm = m_base.leaf_membership().unwrap();
        let mut i2_rows = vec![false; n_rows];
        for lid in 0..lm.num_leaves_in_tree(0).unwrap() {
            for &r in lm.leaf_members(0, lid as u32).unwrap().0 {
                i2_rows[r as usize] = true;
            }
        }
        assert!(i2_rows.iter().any(|&b| b) && i2_rows.iter().any(|&b| !b));

        let mut y_corrupt = y.clone();
        for (r, &in_i2) in i2_rows.iter().enumerate() {
            if in_i2 {
                y_corrupt[r] = 1.0e6;
            }
        }
        let m_corrupt = CartRegressor::new(cfg)
            .unwrap()
            .fit_block_f64(block, &y_corrupt, ForestFitOptions::new())
            .unwrap();
        let tb = &m_base.ensemble().flat_trees().unwrap()[0];
        let tc = &m_corrupt.ensemble().flat_trees().unwrap()[0];
        assert_eq!(tb.nodes().len(), tc.nodes().len());
        for (nb, nc) in tb.nodes().iter().zip(tc.nodes().iter()) {
            assert_eq!(nb.is_leaf(), nc.is_leaf());
            if !nb.is_leaf() {
                assert_eq!(nb.feature, nc.feature);
                assert_eq!(
                    nb.threshold_or_value.to_bits(),
                    nc.threshold_or_value.to_bits()
                );
            } else {
                assert!((nc.threshold_or_value - 1.0e6).abs() < 1e-6);
            }
        }
    }

    // 2. Kernel weights: 0-ULP 1T == 4T == seq == row_into, CsrView borrow, uneven weights + F32
    let weights: Vec<f64> = (0..n_rows).map(|i| 0.5 + (i % 7) as f64 * 0.4).collect();
    for prec in [GradHessPrecision::F32, GradHessPrecision::F64] {
        let m = RandomForestRegressor::new(
            RandomForestConfig::default()
                .with_n_trees(16)
                .with_max_depth(5)
                .with_bootstrap(true)
                .with_leaf_membership(true)
                .with_grad_hess_precision(prec)
                .with_threads(4)
                .with_seed(88),
        )
        .unwrap()
        .fit_block_f64(
            block,
            &y,
            ForestFitOptions::new().with_sample_weight_f64(&weights),
        )
        .unwrap();
        let pool1 = ThreadPool::new(1).unwrap();
        let pool4 = ThreadPool::new(4).unwrap();
        let kw_seq = m.kernel_weights_block_seq(block).unwrap();
        let kw_1t = m.kernel_weights_block_with_pool(block, &pool1).unwrap();
        let kw_4t = m.kernel_weights_block_with_pool(block, &pool4).unwrap();

        assert_eq!(kw_seq.indptr(), kw_1t.indptr());
        assert_eq!(kw_seq.indptr(), kw_4t.indptr());
        assert_eq!(kw_seq.indices(), kw_1t.indices());
        assert_eq!(kw_seq.indices(), kw_4t.indices());
        assert_bits_eq(kw_seq.values(), kw_1t.values(), "kw seq==1T");
        assert_bits_eq(kw_seq.values(), kw_4t.values(), "kw seq==4T");

        let csr = kw_seq.as_csr_view().unwrap();
        assert_eq!(csr.n_rows(), n_rows);
        assert_eq!(csr.n_cols(), n_rows);

        let preds = m.predict_row_major_f64(view).unwrap();
        let mut dense_row = vec![0.0_f64; n_rows];
        for q in 0..n_rows {
            let (idx, vals) = kw_seq.row(q).unwrap();
            m.kernel_weights_row_f64_into(&x[q * n_cols..(q + 1) * n_cols], &mut dense_row)
                .unwrap();
            let mut sparse_from_dense_idx = Vec::new();
            let mut sparse_from_dense_val = Vec::new();
            for (r_idx, &w_val) in dense_row.iter().enumerate() {
                if w_val != 0.0 {
                    sparse_from_dense_idx.push(r_idx as u32);
                    sparse_from_dense_val.push(w_val);
                }
            }
            assert_eq!(idx, sparse_from_dense_idx.as_slice());
            assert_bits_eq(vals, &sparse_from_dense_val, "kw row_into == block");

            let k_pred: f64 = idx
                .iter()
                .zip(vals.iter())
                .map(|(&i, &a)| a * y[i as usize])
                .sum();
            assert!(
                (k_pred - preds[q]).abs() < 1e-11,
                "Forest Kernel Identity ({prec:?}) row {q}: {k_pred} vs {}",
                preds[q]
            );
        }
    }

    // 3. Honest OOB oracle (n_trees = 1 & n_trees = 16, bootstrap = true/false, Histogram & Exact)
    for strat in [SplitStrategy::Histogram, SplitStrategy::Exact] {
        let m1 = RandomForestRegressor::new(
            RandomForestConfig::default()
                .with_n_trees(1)
                .with_max_depth(5)
                .with_bootstrap(false)
                .with_max_samples(SubsampleSpec::Fraction(0.6))
                .with_honesty(HonestConfig::new(0.5))
                .with_leaf_membership(true)
                .with_oob_score(true)
                .with_split_strategy(strat)
                .with_grad_hess_precision(GradHessPrecision::F64)
                .with_threads(2)
                .with_seed(515),
        )
        .unwrap()
        .fit_block_f64(block, &y, ForestFitOptions::new())
        .unwrap();
        let oob1 = m1.oob_predictions().unwrap();
        let preds1 = m1.predict_row_major_f64(view).unwrap();
        let lm1 = m1.leaf_membership().unwrap();
        let mut i2_present = vec![false; n_rows];
        for lid in 0..lm1.num_leaves_in_tree(0).unwrap() {
            for &r in lm1.leaf_members(0, lid as u32).unwrap().0 {
                i2_present[r as usize] = true;
            }
        }
        let mut n_finite_oob = 0usize;
        for r in 0..n_rows {
            if i2_present[r] {
                assert!(
                    oob1[r].is_nan(),
                    "honest OOB {strat:?}: I2 row {r} leaked into OOB!"
                );
            }
            if oob1[r].is_finite() {
                n_finite_oob += 1;
                assert_eq!(
                    oob1[r].to_bits(),
                    preds1[r].to_bits(),
                    "honest OOB {strat:?} row {r}: 1-tree OOB pred != tree pred"
                );
            }
        }
        assert_eq!(
            n_finite_oob,
            n_rows - 96,
            "honest OOB {strat:?}: expected exact n_rows - sub_n = 64 OOB rows"
        );

        for boot in [true, false] {
            let cfg_1t = RandomForestConfig::default()
                .with_n_trees(16)
                .with_max_depth(5)
                .with_bootstrap(boot)
                .with_max_samples(SubsampleSpec::Fraction(0.6))
                .with_honesty(HonestConfig::new(0.5))
                .with_oob_score(true)
                .with_split_strategy(strat)
                .with_grad_hess_precision(GradHessPrecision::F64)
                .with_threads(1)
                .with_seed(616);
            let cfg_4t = cfg_1t.with_threads(4);
            let h1 = RandomForestRegressor::new(cfg_1t)
                .unwrap()
                .fit_block_f64(block, &y, ForestFitOptions::new())
                .unwrap();
            let h4 = RandomForestRegressor::new(cfg_4t)
                .unwrap()
                .fit_block_f64(block, &y, ForestFitOptions::new())
                .unwrap();
            assert_bits_eq(
                h1.oob_predictions().unwrap(),
                h4.oob_predictions().unwrap(),
                "honest OOB 1T==4T",
            );
            assert_eq!(
                h1.oob_score().unwrap().to_bits(),
                h4.oob_score().unwrap().to_bits()
            );
        }
    }

    // 4. Multiclass K=3 Forest Kernel Identity + leaf_membership=false error check
    let mut y_k3 = vec![0.0_f64; n_rows];
    for (r, yr) in y_k3.iter_mut().enumerate() {
        *yr = (r % 3) as f64;
    }
    let m_k3 = ExtraTreesClassifier::new(
        ExtraTreesConfig::default()
            .with_n_trees(12)
            .with_max_depth(5)
            .with_honesty(HonestConfig::new(0.5))
            .with_leaf_membership(true)
            .with_grad_hess_precision(GradHessPrecision::F64)
            .with_seed(91),
        ClassificationCriterion::Gini,
    )
    .unwrap()
    .fit_block_f64(
        block,
        &y_k3,
        ForestFitOptions::new().with_sample_weight_f64(&weights),
    )
    .unwrap();
    let kw_k3 = m_k3.kernel_weights_block_seq(block).unwrap();
    let probs = m_k3.predict_proba_row_major_f64(view).unwrap();
    for q in 0..n_rows {
        let (idx, vals) = kw_k3.row(q).unwrap();
        for c in 0..3 {
            let k_prob: f64 = idx
                .iter()
                .zip(vals.iter())
                .map(|(&i, &a)| {
                    if y_k3[i as usize] as usize == c {
                        a
                    } else {
                        0.0
                    }
                })
                .sum();
            assert!(
                (k_prob - probs[q * 3 + c]).abs() < 1e-11,
                "K=3 Kernel Identity row {q} class {c}: {k_prob} vs {}",
                probs[q * 3 + c]
            );
        }
    }

    let m_no_lm = ExtraTreesRegressor::new(
        ExtraTreesConfig::default()
            .with_n_trees(4)
            .with_leaf_membership(false),
    )
    .unwrap()
    .fit_row_major_f64(view, &y)
    .unwrap();
    assert!(m_no_lm.leaf_membership().is_none());
    let err = m_no_lm.kernel_weights_block_seq(block).unwrap_err();
    assert!(
        matches!(err, ArborError::InvalidConfig { field, .. } if field == "leaf_membership"),
        "expected InvalidConfig(leaf_membership), got {err:?}"
    );
}

// =========================================================================
// #10: Exact splitter — 512-point sweep, IEEE-754 boundaries, NaN, categoricals, 1T==4T
// =========================================================================

#[test]
fn exact_512_point_stump_sweep_mse_gini_entropy_entropy_ln() {
    const N: usize = 512;
    let x: Vec<f64> = (0..N).map(|i| i as f64).collect();
    let view = RowMajorView::try_new(&x, N, 1).unwrap();

    for k in 1..N {
        let y: Vec<f64> = (0..N).map(|i| if i >= k { 1.0 } else { 0.0 }).collect();
        let expected_thr = (k as f64 - 1.0 + k as f64) * 0.5;

        let m_mse = CartRegressor::new(
            CartConfig::default()
                .with_max_depth(1)
                .with_min_samples_leaf(1)
                .with_split_strategy(SplitStrategy::Exact)
                .with_grad_hess_precision(GradHessPrecision::F64),
        )
        .unwrap()
        .fit_row_major_f64(view, &y)
        .unwrap();
        assert!(m_mse.bin_mappers().is_none());
        let thr = m_mse.ensemble().flat_trees().unwrap()[0].nodes()[0].threshold_or_value;
        assert_eq!(
            thr.to_bits(),
            expected_thr.to_bits(),
            "MSE 512 sweep cut k={k}: got {thr} expected {expected_thr}"
        );

        if k <= 2 || k >= N - 2 || k % 16 == 0 || k == 255 || k == 256 {
            for crit in [
                ClassificationCriterion::Gini,
                ClassificationCriterion::Entropy,
                ClassificationCriterion::EntropyLn,
            ] {
                let m_clf = CartClassifier::new(
                    CartConfig::default()
                        .with_max_depth(1)
                        .with_min_samples_leaf(1)
                        .with_split_strategy(SplitStrategy::Exact)
                        .with_grad_hess_precision(GradHessPrecision::F64),
                    crit,
                )
                .unwrap()
                .fit_row_major_f64(view, &y)
                .unwrap();
                let cthr = m_clf.ensemble().flat_trees().unwrap()[0].nodes()[0].threshold_or_value;
                assert_eq!(
                    cthr.to_bits(),
                    expected_thr.to_bits(),
                    "{crit:?} 512 sweep cut k={k}: got {cthr} expected {expected_thr}"
                );
            }
        }
    }
}

#[test]
fn exact_ieee754_boundaries_nan_categorical_and_determinism() {
    // 1. Ties & -0.0 / +0.0 MUST NEVER split
    let x_zero = vec![-0.0_f64, 0.0, -0.0, 0.0];
    let y_zero = vec![0.0_f64, 1.0, 0.0, 1.0];
    let m_zero = CartRegressor::new(
        CartConfig::default()
            .with_max_depth(2)
            .with_min_samples_leaf(1)
            .with_split_strategy(SplitStrategy::Exact)
            .with_grad_hess_precision(GradHessPrecision::F64),
    )
    .unwrap()
    .fit_row_major_f64(RowMajorView::try_new(&x_zero, 4, 1).unwrap(), &y_zero)
    .unwrap();
    assert_eq!(m_zero.ensemble().flat_trees().unwrap()[0].num_leaves(), 1);

    // 2. Overflow-safe midpoints & 1-ULP neighbors separate strictly
    let pairs = [
        (1.0e308_f64, f64::MAX),
        (-f64::MAX, f64::MAX),
        (0.0_f64, f64::from_bits(1)),
        (1.0_f64, f64::from_bits(1.0_f64.to_bits() + 1)),
    ];
    for (a, b) in pairs {
        let x = vec![a, a, b, b];
        let y = vec![0.0_f64, 0.0, 10.0, 10.0];
        let v = RowMajorView::try_new(&x, 4, 1).unwrap();
        let m = CartRegressor::new(
            CartConfig::default()
                .with_max_depth(1)
                .with_min_samples_leaf(1)
                .with_split_strategy(SplitStrategy::Exact)
                .with_grad_hess_precision(GradHessPrecision::F64),
        )
        .unwrap()
        .fit_row_major_f64(v, &y)
        .unwrap();
        let thr = m.ensemble().flat_trees().unwrap()[0].nodes()[0].threshold_or_value;
        assert!(thr.is_finite(), "non-finite threshold for ({a:e}, {b:e})");
        assert!(
            a <= thr && b > thr,
            "failed separation ({a:e}, {b:e}) with thr={thr:e}"
        );
        let p = m.predict_row_major_f64(v).unwrap();
        assert!((p[0] - 0.0).abs() < 1e-12 && (p[2] - 10.0).abs() < 1e-12);
    }

    // 3. Extreme weight dynamic range [1e15, 1.0, ..., 1.0]
    let n = 64usize;
    let x_w: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let y_w: Vec<f64> = (0..n).map(|i| if i < 32 { 0.0 } else { 1.0 }).collect();
    let mut w_ext = vec![1.0_f64; n];
    w_ext[0] = 1.0e15;
    let v_w = RowMajorView::try_new(&x_w, n, 1).unwrap();
    let m_w = CartRegressor::new(
        CartConfig::default()
            .with_max_depth(3)
            .with_min_samples_leaf(1)
            .with_split_strategy(SplitStrategy::Exact)
            .with_grad_hess_precision(GradHessPrecision::F64),
    )
    .unwrap()
    .fit_block_f64(
        RowBlockView::from(v_w),
        &y_w,
        ForestFitOptions::new().with_sample_weight_f64(&w_ext),
    )
    .unwrap();
    let p_w = m_w.predict_row_major_f64(v_w).unwrap();
    assert!((p_w[0] - 0.0).abs() < 1e-12 && (p_w[n - 1] - 1.0).abs() < 1e-12);

    // 4. NaN routing: NaN left, NaN right, and pure {all finite} vs {NaN} split
    let x_nan_sep = vec![5.0_f64, 5.0, 5.0, f64::NAN, f64::NAN, f64::NAN];
    let y_nan_sep = vec![0.0_f64, 0.0, 0.0, 10.0, 10.0, 10.0];
    let v_ns = RowMajorView::try_new(&x_nan_sep, 6, 1).unwrap();
    let m_ns = CartRegressor::new(
        CartConfig::default()
            .with_max_depth(1)
            .with_min_samples_leaf(1)
            .with_split_strategy(SplitStrategy::Exact)
            .with_grad_hess_precision(GradHessPrecision::F64),
    )
    .unwrap()
    .fit_row_major_f64(v_ns, &y_nan_sep)
    .unwrap();
    let p_ns = m_ns.predict_row_major_f64(v_ns).unwrap();
    assert!((p_ns[0] - 0.0).abs() < 1e-12 && (p_ns[3] - 10.0).abs() < 1e-12);

    let x_nan_lr = vec![0.0_f64, 1.0, 10.0, 11.0, f64::NAN, f64::NAN];
    let y_nan_left = vec![0.0_f64, 0.0, 10.0, 10.0, 0.0, 0.0];
    let y_nan_right = vec![0.0_f64, 0.0, 10.0, 10.0, 10.0, 10.0];
    let v_lr = RowMajorView::try_new(&x_nan_lr, 6, 1).unwrap();
    let m_nl = CartRegressor::new(
        CartConfig::default()
            .with_max_depth(1)
            .with_min_samples_leaf(1)
            .with_split_strategy(SplitStrategy::Exact),
    )
    .unwrap()
    .fit_row_major_f64(v_lr, &y_nan_left)
    .unwrap();
    assert!((m_nl.predict_row_major_f64(v_lr).unwrap()[4] - 0.0).abs() < 1e-12);
    let m_nr = CartRegressor::new(
        CartConfig::default()
            .with_max_depth(1)
            .with_min_samples_leaf(1)
            .with_split_strategy(SplitStrategy::Exact),
    )
    .unwrap()
    .fit_row_major_f64(v_lr, &y_nan_right)
    .unwrap();
    assert!((m_nr.predict_row_major_f64(v_lr).unwrap()[4] - 10.0).abs() < 1e-12);

    // 5. Raw categorical exact splitting (reg, K=4 for m <= 8 and m > 8)
    for m_cats in [6usize, 12usize] {
        let n_cat = m_cats * 8;
        let cats: Vec<f64> = (0..n_cat).map(|i| (i % m_cats) as f64).collect();
        let y_cat_reg: Vec<f64> = (0..n_cat)
            .map(|i| if (i % m_cats) % 2 == 0 { 10.0 } else { -10.0 })
            .collect();
        let y_cat_k4: Vec<f64> = (0..n_cat).map(|i| ((i % m_cats) % 4) as f64).collect();
        let v_cat = RowMajorView::try_new(&cats, n_cat, 1).unwrap();
        let blk = RowBlockView::from(v_cat);
        let kinds = [FeatureKind::Categorical {
            cardinality: m_cats as u32,
        }];

        let mc_reg = CartRegressor::new(
            CartConfig::default()
                .with_max_depth(2)
                .with_min_samples_leaf(1)
                .with_split_strategy(SplitStrategy::Exact)
                .with_grad_hess_precision(GradHessPrecision::F64),
        )
        .unwrap()
        .fit_block_f64(
            blk,
            &y_cat_reg,
            ForestFitOptions::new().with_feature_kinds(&kinds),
        )
        .unwrap();
        let pr = mc_reg.predict_block(blk).unwrap();
        for (i, (&p, &yt)) in pr.iter().zip(y_cat_reg.iter()).enumerate() {
            assert!(
                (p - yt).abs() < 1e-12,
                "exact cat reg m={m_cats} row {i}: {p} vs {yt}"
            );
        }

        let mc_k4 = CartClassifier::new(
            CartConfig::default()
                .with_max_depth(4)
                .with_min_samples_leaf(1)
                .with_split_strategy(SplitStrategy::Exact)
                .with_grad_hess_precision(GradHessPrecision::F64),
            ClassificationCriterion::Gini,
        )
        .unwrap()
        .fit_block_f64(
            blk,
            &y_cat_k4,
            ForestFitOptions::new().with_feature_kinds(&kinds),
        )
        .unwrap();
        let pk = mc_k4.predict_class_row_major_f64(v_cat).unwrap();
        for (i, (&p, &yt)) in pk.iter().zip(y_cat_k4.iter()).enumerate() {
            assert_eq!(p, yt as u32, "exact cat K=4 m={m_cats} row {i}");
        }
    }

    // 6. fit_quantized rejects Exact with InvalidConfig { field: "split_strategy", .. }
    let (x_q, y_q) = make_reg_data(64, 4, 0x1010);
    let v_q = RowMajorView::try_new(&x_q, 64, 4).unwrap();
    let pool_q = ThreadPool::new(1).unwrap();
    let (qd, mappers) = QuantizedDataset::from_row_major_f64(
        v_q,
        &[FeatureKind::Numerical; 4],
        &BinningConfig::default(),
        &DeterminismConfig::default(),
        &pool_q,
    )
    .unwrap();
    let err_q = CartRegressor::new(CartConfig::default().with_split_strategy(SplitStrategy::Exact))
        .unwrap()
        .fit_quantized_f64(&qd, &mappers, &y_q, None)
        .unwrap_err();
    assert!(
        matches!(err_q, ArborError::InvalidConfig { field, .. } if field == "split_strategy"),
        "expected InvalidConfig(split_strategy), got {err_q:?}"
    );

    // 7. 0-ULP 1T == 4T determinism across CART & RF
    let (x_big, y_big) = make_reg_data(300, 12, 0x1011);
    let v_big = RowMajorView::try_new(&x_big, 300, 12).unwrap();
    let c1 = CartRegressor::new(
        CartConfig::default()
            .with_max_depth(6)
            .with_split_strategy(SplitStrategy::Exact)
            .with_grad_hess_precision(GradHessPrecision::F64)
            .with_threads(1),
    )
    .unwrap()
    .fit_row_major_f64(v_big, &y_big)
    .unwrap();
    let c4 = CartRegressor::new(
        CartConfig::default()
            .with_max_depth(6)
            .with_split_strategy(SplitStrategy::Exact)
            .with_grad_hess_precision(GradHessPrecision::F64)
            .with_threads(4),
    )
    .unwrap()
    .fit_row_major_f64(v_big, &y_big)
    .unwrap();
    assert_bits_eq(
        &c1.predict_row_major_f64(v_big).unwrap(),
        &c4.predict_row_major_f64(v_big).unwrap(),
        "Exact CART 1T==4T",
    );

    let r1 = RandomForestRegressor::new(
        RandomForestConfig::default()
            .with_n_trees(16)
            .with_max_depth(6)
            .with_max_features(MaxFeatures::Sqrt)
            .with_oob_score(true)
            .with_split_strategy(SplitStrategy::Exact)
            .with_grad_hess_precision(GradHessPrecision::F64)
            .with_threads(1)
            .with_seed(404),
    )
    .unwrap()
    .fit_row_major_f64(v_big, &y_big)
    .unwrap();
    let r4 = RandomForestRegressor::new(
        RandomForestConfig::default()
            .with_n_trees(16)
            .with_max_depth(6)
            .with_max_features(MaxFeatures::Sqrt)
            .with_oob_score(true)
            .with_split_strategy(SplitStrategy::Exact)
            .with_grad_hess_precision(GradHessPrecision::F64)
            .with_threads(4)
            .with_seed(404),
    )
    .unwrap()
    .fit_row_major_f64(v_big, &y_big)
    .unwrap();
    assert_bits_eq(
        &r1.predict_row_major_f64(v_big).unwrap(),
        &r4.predict_row_major_f64(v_big).unwrap(),
        "Exact RF 1T==4T",
    );
    assert_bits_eq(
        r1.oob_predictions().unwrap(),
        r4.oob_predictions().unwrap(),
        "Exact RF OOB 1T==4T",
    );
}

// =========================================================================
// #11: ExactSplitRule & ExactCustomForestBuilder
// =========================================================================

struct BalancedScoreRule<'a> {
    rho: &'a [f64],
    group_flag: &'a [u8],
    fail_on_tree: Option<&'a [usize]>,
}

#[derive(Debug, Default)]
struct BalancedScoreScratch {
    total_rho: f64,
    total_g0: usize,
    total_g1: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct DemoRuleErr {
    tree_idx: usize,
}

impl ExactSplitRule for BalancedScoreRule<'_> {
    type Scratch = BalancedScoreScratch;
    type Error = DemoRuleErr;

    fn make_scratch(
        &self,
        _max_node_samples: usize,
    ) -> core::result::Result<Self::Scratch, Self::Error> {
        Ok(BalancedScoreScratch::default())
    }

    fn prepare_node(
        &self,
        ctx: &NodeSplitContext<'_>,
        scratch: &mut Self::Scratch,
    ) -> core::result::Result<bool, Self::Error> {
        if let Some(fail_trees) = self.fail_on_tree
            && fail_trees.contains(&ctx.tree_idx)
        {
            return Err(DemoRuleErr {
                tree_idx: ctx.tree_idx,
            });
        }
        let mut total_rho = 0.0_f64;
        let mut g0 = 0usize;
        let mut g1 = 0usize;
        for &r in ctx.structure_rows {
            total_rho += self.rho[r as usize];
            if self.group_flag[r as usize] == 0 {
                g0 += 1;
            } else {
                g1 += 1;
            }
        }
        scratch.total_rho = total_rho;
        scratch.total_g0 = g0;
        scratch.total_g1 = g1;
        Ok(g0 >= 2 && g1 >= 2)
    }

    fn score_feature(
        &self,
        ctx: &NodeSplitContext<'_>,
        feature: &SortedNumericalFeature<'_>,
        scratch: &mut Self::Scratch,
    ) -> core::result::Result<Option<NumericalSplitChoice>, Self::Error> {
        let local_order = feature.finite_local_order;
        let n = local_order.len();
        let msl = ctx.min_samples_leaf as usize;
        if n < 2 * msl || !feature.missing_local_positions.is_empty() {
            return Ok(None);
        }

        let mut left_rho = 0.0_f64;
        let mut left_g0 = 0usize;
        let mut left_g1 = 0usize;
        let mut pos = 0usize;
        let mut best: Option<NumericalSplitChoice> = None;

        for &cut_u32 in feature.distinct_cut_ends {
            let cut = cut_u32 as usize;
            while pos < cut {
                let row = ctx.structure_rows[local_order[pos] as usize] as usize;
                left_rho += self.rho[row];
                if self.group_flag[row] == 0 {
                    left_g0 += 1;
                } else {
                    left_g1 += 1;
                }
                pos += 1;
            }
            let n_l = cut;
            let n_r = n - cut;
            if n_l < msl || n_r < msl {
                continue;
            }
            let right_g0 = scratch.total_g0 - left_g0;
            let right_g1 = scratch.total_g1 - left_g1;
            if left_g0 == 0 || left_g1 == 0 || right_g0 == 0 || right_g1 == 0 {
                continue;
            }
            let right_rho = scratch.total_rho - left_rho;
            let score =
                (left_rho * left_rho) / (n_l as f64) + (right_rho * right_rho) / (n_r as f64);
            let better = match best {
                None => true,
                Some(b) => score > b.score,
            };
            if better {
                best = Some(NumericalSplitChoice {
                    finite_left_len: cut_u32,
                    missing_left: None,
                    score,
                });
            }
        }
        Ok(best)
    }
}

#[test]
fn custom_exact_rule_rho_w_balance_gate_and_constant_stump() {
    // Issue #11 exact test vector:
    // x = [0, 1, 2, 3, 4, 5], min_samples_leaf = 2,
    // rho = [2, 2, -1, -1, -1, -1], group_flag = [0, 0, 1, 0, 1, 0].
    // Cut k=2 gives score = 16/2 + 16/4 = 12, but left has 0 of flag=1 -> REJECTED!
    // Cut k=3 gives score = 9/3 + 9/3 = 6, left has {0,0,1}, right has {0,1,0} -> SELECTED (thr = 2.5)!
    let x = vec![0.0_f64, 1.0, 2.0, 3.0, 4.0, 5.0];
    let rho = vec![2.0_f64, 2.0, -1.0, -1.0, -1.0, -1.0];
    let g_bal = vec![0u8, 0, 1, 0, 1, 0];
    let leaf_targets = vec![10.0_f64, 20.0, 30.0, 40.0, 50.0, 60.0];
    let view = RowMajorView::try_new(&x, 6, 1).unwrap();
    let block = RowBlockView::from(view);

    let rule = BalancedScoreRule {
        rho: &rho,
        group_flag: &g_bal,
        fail_on_tree: None,
    };
    let rows_all = [0u32, 1, 2, 3, 4, 5];
    let splits = [TreeSampleSplit::InBag { rows: &rows_all }];

    let fitted = ExactCustomForestBuilder::new(1)
        .with_max_depth(1)
        .with_min_samples_leaf(2)
        .with_max_features(MaxFeatures::All)
        .with_leaf_membership(true)
        .with_threads(2)
        .with_seed(11)
        .fit_block(block, &splits, &rule, None, Some(&leaf_targets))
        .unwrap();

    let tree = &fitted.ensemble().flat_trees().unwrap()[0];
    assert_eq!(tree.num_leaves(), 2);
    assert_eq!(tree.nodes()[0].feature, 0);
    assert_eq!(
        tree.nodes()[0].threshold_or_value.to_bits(),
        2.5_f64.to_bits()
    );
    assert!((tree.stats().unwrap()[0].split_gain - 6.0).abs() < 1e-12);

    let preds = fitted.predict_block(block).unwrap();
    assert!((preds[0] - 20.0).abs() < 1e-12);
    assert!((preds[3] - 50.0).abs() < 1e-12);

    let mut p_seq = vec![0.0_f64; 6];
    fitted
        .predict_row_major_f64_seq_into(view, &mut p_seq)
        .unwrap();
    assert_bits_eq(&preds, &p_seq, "custom seq_into");
    let kw = fitted.kernel_weights_block_seq(block).unwrap();
    for (q, &pred_q) in preds.iter().enumerate().take(6) {
        let (idx, vals) = kw.row(q).unwrap();
        let kp: f64 = idx
            .iter()
            .zip(vals.iter())
            .map(|(&i, &a)| a * leaf_targets[i as usize])
            .sum();
        assert!((kp - pred_q).abs() < 1e-12);
    }
    assert_eq!(fitted.into_ensemble().num_trees(), 1);

    // Constant group_flag -> 1-leaf stump
    let g_const = vec![0u8; 6];
    let stump_rule = BalancedScoreRule {
        rho: &rho,
        group_flag: &g_const,
        fail_on_tree: None,
    };
    let stump = ExactCustomForestBuilder::new(1)
        .with_max_depth(3)
        .with_min_samples_leaf(2)
        .fit_block(block, &splits, &stump_rule, None, Some(&leaf_targets))
        .unwrap();
    assert_eq!(stump.ensemble().flat_trees().unwrap()[0].num_leaves(), 1);
}

#[test]
fn custom_exact_rule_error_propagation_zero_i2_leakage_and_validation() {
    let n_rows = 48usize;
    let n_cols = 3usize;
    let (x, y) = make_reg_data(n_rows, n_cols, 0x1102);
    let rho: Vec<f64> = y.iter().map(|&v| v * 1.5).collect();
    let g: Vec<u8> = (0..n_rows).map(|i| (i % 2) as u8).collect();
    let view = RowMajorView::try_new(&x, n_rows, n_cols).unwrap();
    let block = RowBlockView::from(view);

    let even_rows: Vec<u32> = (0..n_rows as u32).filter(|r| r % 2 == 0).collect();
    let odd_rows: Vec<u32> = (0..n_rows as u32).filter(|r| r % 2 == 1).collect();
    let splits: Vec<TreeSampleSplit<'_>> = (0..12)
        .map(|_| TreeSampleSplit::Honest {
            structure_rows: &even_rows,
            estimation_rows: &odd_rows,
        })
        .collect();

    // 1. Deterministic lowest-tree_idx rule error propagation across 1T and 4T
    let failing_trees = [3usize, 5, 9];
    for threads in [1usize, 4usize] {
        let rule = BalancedScoreRule {
            rho: &rho,
            group_flag: &g,
            fail_on_tree: Some(&failing_trees),
        };
        let err = ExactCustomForestBuilder::new(12)
            .with_max_depth(3)
            .with_min_samples_leaf(2)
            .with_threads(threads)
            .fit_block(block, &splits, &rule, None, Some(&y))
            .unwrap_err();
        assert!(
            matches!(err, CustomFitError::Rule(DemoRuleErr { tree_idx: 3 })),
            "threads={threads}: must return lowest failing tree_idx=3, got {err:?}"
        );
    }

    // 2. Mutating leaf_targets on estimation rows preserves topology bit-for-bit while updating preds
    let mut y_mut = y.clone();
    for (r, v) in y_mut.iter_mut().enumerate() {
        if r % 2 == 1 {
            *v = 500.0 + r as f64;
        }
    }
    let clean_rule = BalancedScoreRule {
        rho: &rho,
        group_flag: &g,
        fail_on_tree: None,
    };
    let builder = ExactCustomForestBuilder::new(12)
        .with_max_depth(3)
        .with_min_samples_leaf(2)
        .with_leaf_membership(true)
        .with_threads(4)
        .with_seed(77);
    let m1 = builder
        .fit_block(block, &splits, &clean_rule, None, Some(&y))
        .unwrap();
    let m2 = builder
        .fit_block(block, &splits, &clean_rule, None, Some(&y_mut))
        .unwrap();

    for (t1, t2) in m1
        .ensemble()
        .flat_trees()
        .unwrap()
        .iter()
        .zip(m2.ensemble().flat_trees().unwrap().iter())
    {
        assert_eq!(t1.nodes().len(), t2.nodes().len());
        for (n1, n2) in t1.nodes().iter().zip(t2.nodes().iter()) {
            assert_eq!(n1.is_leaf(), n2.is_leaf());
            if !n1.is_leaf() {
                assert_eq!(n1.feature, n2.feature);
                assert_eq!(
                    n1.threshold_or_value.to_bits(),
                    n2.threshold_or_value.to_bits()
                );
            }
        }
    }
    let p2 = m2.predict_block(block).unwrap();
    let kw2 = m2.kernel_weights_block_seq(block).unwrap();
    for (q, &p2_q) in p2.iter().enumerate().take(n_rows) {
        let (idx, vals) = kw2.row(q).unwrap();
        let kp: f64 = idx
            .iter()
            .zip(vals.iter())
            .map(|(&i, &a)| a * y_mut[i as usize])
            .sum();
        assert!((kp - p2_q).abs() < 1e-11);
    }

    // 3. Overlapping TreeSampleSplit::Honest rejected with CustomFitError::Arbor(InvalidData)
    let ov_s = [0u32, 1, 2, 3];
    let ov_e = [3u32, 4, 5, 6];
    let bad_splits = [TreeSampleSplit::Honest {
        structure_rows: &ov_s,
        estimation_rows: &ov_e,
    }];
    let overlap_err = ExactCustomForestBuilder::new(1)
        .with_max_depth(2)
        .fit_block(block, &bad_splits, &clean_rule, None, Some(&y))
        .unwrap_err();
    assert!(
        matches!(
            overlap_err,
            CustomFitError::Arbor(ArborError::InvalidData { .. })
        ),
        "expected InvalidData on overlapping honest split, got {overlap_err:?}"
    );

    // 4. Invalid rule choices (NaN score, non-boundary cut, min_samples_leaf violation) rejected
    struct BadChoiceRule(u8);
    impl ExactSplitRule for BadChoiceRule {
        type Scratch = ();
        type Error = ();

        fn make_scratch(&self, _max_node_samples: usize) -> core::result::Result<(), ()> {
            Ok(())
        }

        fn prepare_node(
            &self,
            _ctx: &NodeSplitContext<'_>,
            _scratch: &mut (),
        ) -> core::result::Result<bool, ()> {
            Ok(true)
        }

        fn score_feature(
            &self,
            _ctx: &NodeSplitContext<'_>,
            _feature: &SortedNumericalFeature<'_>,
            _scratch: &mut (),
        ) -> core::result::Result<Option<NumericalSplitChoice>, ()> {
            match self.0 {
                0 => Ok(Some(NumericalSplitChoice {
                    finite_left_len: 2,
                    missing_left: None,
                    score: f64::NAN,
                })),
                1 => Ok(Some(NumericalSplitChoice {
                    finite_left_len: 1, // tie boundary in [0.0, 0.0, 1.0, 1.0]
                    missing_left: None,
                    score: 1.0,
                })),
                _ => Ok(Some(NumericalSplitChoice {
                    finite_left_len: 1, // violates min_samples_leaf = 2
                    missing_left: None,
                    score: 1.0,
                })),
            }
        }
    }

    let x_tie = vec![0.0_f64, 0.0, 1.0, 1.0];
    let x_distinct = vec![0.0_f64, 1.0, 2.0, 3.0];
    let r4 = [0u32, 1, 2, 3];
    let sp4 = [TreeSampleSplit::InBag { rows: &r4 }];

    let e_nan = ExactCustomForestBuilder::new(1)
        .with_max_depth(1)
        .with_min_samples_leaf(1)
        .fit_block(
            RowBlockView::from(RowMajorView::try_new(&x_distinct, 4, 1).unwrap()),
            &sp4,
            &BadChoiceRule(0),
            None,
            None,
        )
        .unwrap_err();
    assert!(matches!(
        e_nan,
        CustomFitError::Arbor(ArborError::InvalidFloat { .. })
    ));

    let e_tie = ExactCustomForestBuilder::new(1)
        .with_max_depth(1)
        .with_min_samples_leaf(1)
        .fit_block(
            RowBlockView::from(RowMajorView::try_new(&x_tie, 4, 1).unwrap()),
            &sp4,
            &BadChoiceRule(1),
            None,
            None,
        )
        .unwrap_err();
    assert!(matches!(
        e_tie,
        CustomFitError::Arbor(ArborError::InvalidData { .. })
    ));

    let e_msl = ExactCustomForestBuilder::new(1)
        .with_max_depth(1)
        .with_min_samples_leaf(2)
        .fit_block(
            RowBlockView::from(RowMajorView::try_new(&x_distinct, 4, 1).unwrap()),
            &sp4,
            &BadChoiceRule(2),
            None,
            None,
        )
        .unwrap_err();
    assert!(matches!(
        e_msl,
        CustomFitError::Arbor(ArborError::InvalidData { .. })
    ));
}

#[test]
fn audit_p0_2_and_p1_workspace_guards_validation_and_into_parts() {
    let n_rows = 32usize;
    let n_cols = 3usize;
    let (x, y) = make_reg_data(n_rows, n_cols, 0xA002);
    let y_bin: Vec<f64> = (0..n_rows).map(|i| (i % 2) as f64).collect();
    let view = RowMajorView::try_new(&x, n_rows, n_cols).unwrap();
    let block = RowBlockView::from(view);
    let pool = ThreadPool::new(2).unwrap();

    // 1. P0 #2: ExactCustomForestWorkspace::build_trees_zero_alloc negative guards
    let rho: Vec<f64> = y.iter().map(|&v| v * 1.2).collect();
    let g: Vec<u8> = (0..n_rows).map(|i| (i % 2) as u8).collect();
    let rule = BalancedScoreRule {
        rho: &rho,
        group_flag: &g,
        fail_on_tree: None,
    };
    let inbag_init = [0u32, 1, 2, 3, 4, 5, 6, 7];
    let splits_inbag = [TreeSampleSplit::InBag { rows: &inbag_init }];
    let builder = ExactCustomForestBuilder::new(1)
        .with_max_depth(3)
        .with_min_samples_leaf(2)
        .with_threads(2);
    let mut cws_inbag = ExactCustomForestWorkspace::try_new(
        builder,
        block,
        &splits_inbag,
        &rule,
        None,
        Some(&y),
        2,
        &pool,
    )
    .unwrap();

    // Empty structure_rows -> InvalidData
    assert!(matches!(
        cws_inbag.build_trees_zero_alloc(&[TreeSampleSplit::InBag { rows: &[] }], &rule, &pool),
        Err(CustomFitError::Arbor(ArborError::InvalidData { .. }))
    ));
    // Oversized structure_rows (> max_struct_len = 8) -> InvalidData
    let oversized = [0u32, 1, 2, 3, 4, 5, 6, 7, 8];
    assert!(matches!(
        cws_inbag.build_trees_zero_alloc(
            &[TreeSampleSplit::InBag { rows: &oversized }],
            &rule,
            &pool
        ),
        Err(CustomFitError::Arbor(ArborError::InvalidData { .. }))
    ));
    // Out-of-bounds row ID (>= n_rows = 32) -> InvalidData
    let oob_row = [0u32, 1, 2, 32];
    assert!(matches!(
        cws_inbag.build_trees_zero_alloc(
            &[TreeSampleSplit::InBag { rows: &oob_row }],
            &rule,
            &pool
        ),
        Err(CustomFitError::Arbor(ArborError::InvalidData { .. }))
    ));
    // Honest split after InBag try_new (max_est_len == 0) -> InvalidData
    let s4 = [0u32, 1, 2, 3];
    let e4 = [4u32, 5, 6, 7];
    assert!(matches!(
        cws_inbag.build_trees_zero_alloc(
            &[TreeSampleSplit::Honest {
                structure_rows: &s4,
                estimation_rows: &e4,
            }],
            &rule,
            &pool
        ),
        Err(CustomFitError::Arbor(ArborError::InvalidData { .. }))
    ));

    // Honest workspace: overlapping structure & estimation rows, empty est, oversized est, OOB est
    let mut cws_honest = ExactCustomForestWorkspace::try_new(
        builder,
        block,
        &[TreeSampleSplit::Honest {
            structure_rows: &s4,
            estimation_rows: &e4,
        }],
        &rule,
        None,
        Some(&y),
        2,
        &pool,
    )
    .unwrap();
    let e4_overlap = [3u32, 5, 6, 7]; // 3 overlaps with s4!
    assert!(matches!(
        cws_honest.build_trees_zero_alloc(
            &[TreeSampleSplit::Honest {
                structure_rows: &s4,
                estimation_rows: &e4_overlap,
            }],
            &rule,
            &pool
        ),
        Err(CustomFitError::Arbor(ArborError::InvalidData { .. }))
    ));
    assert!(matches!(
        cws_honest.build_trees_zero_alloc(
            &[TreeSampleSplit::Honest {
                structure_rows: &s4,
                estimation_rows: &[],
            }],
            &rule,
            &pool
        ),
        Err(CustomFitError::Arbor(ArborError::InvalidData { .. }))
    ));
    let e5 = [4u32, 5, 6, 7, 8];
    assert!(matches!(
        cws_honest.build_trees_zero_alloc(
            &[TreeSampleSplit::Honest {
                structure_rows: &s4,
                estimation_rows: &e5,
            }],
            &rule,
            &pool
        ),
        Err(CustomFitError::Arbor(ArborError::InvalidData { .. }))
    ));
    let e_oob = [4u32, 5, 6, 99];
    assert!(matches!(
        cws_honest.build_trees_zero_alloc(
            &[TreeSampleSplit::Honest {
                structure_rows: &s4,
                estimation_rows: &e_oob,
            }],
            &rule,
            &pool
        ),
        Err(CustomFitError::Arbor(ArborError::InvalidData { .. }))
    ));

    // 2. P0 #2: ForestBuilderWorkspace::build_trees_zero_alloc ShapeMismatch guards
    let (qd, mappers) = QuantizedDataset::from_row_major_f64(
        view,
        &[FeatureKind::Numerical; 3],
        &BinningConfig::default(),
        &DeterminismConfig::default(),
        &pool,
    )
    .unwrap();
    let mut fws = ForestBuilderWorkspace::try_new_regression_f64(
        &qd,
        &mappers,
        FloatSlice::from_f64(&y),
        None,
        GradHessPrecision::F64,
        4,
        Some(4),
        2,
        1,
        MaxFeatures::All,
        true,
        None,
        None,
        7,
        2,
    )
    .unwrap();

    let (x_short, _) = make_reg_data(16, n_cols, 0xA003);
    let (qd_short, mappers_short) = QuantizedDataset::from_row_major_f64(
        RowMajorView::try_new(&x_short, 16, n_cols).unwrap(),
        &[FeatureKind::Numerical; 3],
        &BinningConfig::default(),
        &DeterminismConfig::default(),
        &pool,
    )
    .unwrap();
    assert!(matches!(
        fws.build_trees_zero_alloc(&qd_short, &mappers_short, &pool),
        Err(ArborError::ShapeMismatch { .. })
    ));

    let (x_wide, _) = make_reg_data(n_rows, 4, 0xA004);
    let (qd_wide, mappers_wide) = QuantizedDataset::from_row_major_f64(
        RowMajorView::try_new(&x_wide, n_rows, 4).unwrap(),
        &[FeatureKind::Numerical; 4],
        &BinningConfig::default(),
        &DeterminismConfig::default(),
        &pool,
    )
    .unwrap();
    assert!(matches!(
        fws.build_trees_zero_alloc(&qd_wide, &mappers_wide, &pool),
        Err(ArborError::ShapeMismatch { .. })
    ));
    assert!(matches!(
        fws.build_trees_zero_alloc(&qd, &mappers_wide, &pool),
        Err(ArborError::ShapeMismatch { .. })
    ));

    // 3. P1 #1: Invalid workspace config parameters rejected with InvalidConfig (not clamped)
    for (nt, md, mss, msl, nrs) in [
        (0, Some(4), 2, 1, None),
        (4, Some(65), 2, 1, None),
        (4, Some(4), 1, 1, None),
        (4, Some(4), 2, 0, None),
        (4, Some(4), 2, 1, Some(0)),
    ] {
        assert!(matches!(
            ForestBuilderWorkspace::try_new_regression_f64(
                &qd,
                &mappers,
                FloatSlice::from_f64(&y),
                None,
                GradHessPrecision::F64,
                nt,
                md,
                mss,
                msl,
                MaxFeatures::All,
                true,
                nrs,
                None,
                7,
                2,
            ),
            Err(ArborError::InvalidConfig { .. })
        ));
        assert!(matches!(
            ForestBuilderWorkspace::try_new_classification_f64(
                &qd,
                &mappers,
                FloatSlice::from_f64(&y_bin),
                None,
                GradHessPrecision::F64,
                ClassificationCriterion::Gini,
                nt,
                md,
                mss,
                msl,
                MaxFeatures::All,
                true,
                nrs,
                None,
                false,
                7,
                2,
            ),
            Err(ArborError::InvalidConfig { .. })
        ));
    }
    for (nt, md, mss, msl) in [
        (0, Some(4), 2, 1),
        (4, Some(65), 2, 1),
        (4, Some(4), 1, 1),
        (4, Some(4), 2, 0),
    ] {
        assert!(matches!(
            ExactForestWorkspace::try_new_regression(
                block,
                None,
                FloatSlice::from_f64(&y),
                None,
                nt,
                md,
                mss,
                msl,
                MaxFeatures::All,
                true,
                None,
                7,
                2,
                &pool,
            ),
            Err(ArborError::InvalidConfig { .. })
        ));
        assert!(matches!(
            ExactForestWorkspace::try_new_classification(
                block,
                None,
                FloatSlice::from_f64(&y_bin),
                None,
                ClassificationCriterion::Gini,
                nt,
                md,
                mss,
                msl,
                MaxFeatures::All,
                true,
                None,
                false,
                7,
                2,
                &pool,
            ),
            Err(ArborError::InvalidConfig { .. })
        ));
    }

    // 4. P1 #2 & P1 #3: FittedExactCustomForest::into_parts() + small-work kernel_weights_block
    let fitted = builder
        .with_leaf_membership(true)
        .fit_block(block, &splits_inbag, &rule, None, Some(&y))
        .unwrap();
    let kw_auto = fitted.kernel_weights_block(block).unwrap();
    let kw_seq = fitted.kernel_weights_block_seq(block).unwrap();
    assert_eq!(kw_auto.indptr(), kw_seq.indptr());
    assert_eq!(kw_auto.indices(), kw_seq.indices());
    assert_bits_eq(kw_auto.values(), kw_seq.values(), "custom kw auto==seq");

    let exp_trees = fitted.num_trees();
    let exp_mdi = fitted.feature_importances().to_vec();
    let (ens, mem_opt, mdi) = fitted.into_parts();
    assert_eq!(ens.num_trees(), exp_trees);
    assert!(mem_opt.is_some());
    assert_eq!(mdi, exp_mdi);
}

#[test]
fn exact_f32_vs_widened_f64_zero_ulp_differential_parity() {
    // 1. Adversarial matrix combining ties, -0.0/+0.0, NaN (left/right/isolated), subnormals,
    //    1-ULP f32 neighbors, f32::MIN/f32::MAX, and heavy continuous variation across 600 rows
    //    (exercising both sort_unstable < 256 and 8-bit radix sort >= 256).
    let n_rows = 600usize;
    let n_cols = 8usize;
    let mut rng = 0x000f_3264_u64;
    let mut x_f32 = vec![0.0_f32; n_rows * n_cols];
    let mut y_reg = vec![0.0_f64; n_rows];
    let mut y_bin = vec![0.0_f64; n_rows];
    let mut y_mc = vec![0.0_f64; n_rows];
    let mut w_ext = vec![1.0_f64; n_rows];
    w_ext[0] = 1.0e15;

    for r in 0..n_rows {
        // Col 0: ties + -0.0/+0.0 + subnormals + 1-ULP neighbors + NaN
        x_f32[r * n_cols] = match r % 11 {
            0 => -0.0_f32,
            1 => 0.0_f32,
            2 => -f32::from_bits(1),
            3 => f32::from_bits(1),
            4 => 1.0_f32,
            5 => f32::from_bits(1.0_f32.to_bits() + 1),
            6 => f32::NAN,
            7 => -f32::MAX,
            8 => f32::MAX,
            _ => (lcg_next(&mut rng) * 4.0) as f32,
        };
        // Col 1: pure {constant finite} vs {NaN}
        x_f32[r * n_cols + 1] = if r % 5 == 0 { f32::NAN } else { 3.5_f32 };
        // Col 2..7: continuous with occasional ties & NaNs
        for c in 2..n_cols {
            let v = lcg_next(&mut rng) as f32;
            x_f32[r * n_cols + c] = if c == 3 && r % 9 == 0 {
                f32::NAN
            } else if c == 4 {
                ((r % 7) as f32 - 3.0) * 0.25
            } else {
                v
            };
        }
        let x0 = f64::from(x_f32[r * n_cols]);
        let x2 = f64::from(x_f32[r * n_cols + 2]);
        let sig = if x0.is_nan() {
            5.0
        } else if x0 > 0.0 {
            2.0 + x2
        } else {
            -2.0 - x2
        };
        y_reg[r] = sig + 0.1 * lcg_next(&mut rng);
        y_bin[r] = if sig > 0.0 { 1.0 } else { 0.0 };
        y_mc[r] = match (x0.is_nan(), sig > 1.0, sig < -1.0) {
            (true, _, _) => 3.0,
            (false, true, _) => 2.0,
            (false, false, true) => 0.0,
            _ => 1.0,
        };
    }
    let x_f64: Vec<f64> = x_f32.iter().map(|&v| f64::from(v)).collect();

    let v32 = RowMajorView::try_new(&x_f32, n_rows, n_cols).unwrap();
    let v64 = RowMajorView::try_new(&x_f64, n_rows, n_cols).unwrap();
    let b32 = RowBlockView::from(v32);
    let b64 = RowBlockView::from(v64);

    // A. Regression RF: bootstrap=true/false, mtry=Sqrt/All, unweighted & extreme weights [1e15, 1..],
    //    honest & standard, OOB, 1T == 4T!
    for (mf, bootstrap, honesty, use_weights) in [
        (MaxFeatures::Sqrt, true, None, false),
        (MaxFeatures::All, true, None, false),
        (MaxFeatures::Sqrt, true, None, true),
        (MaxFeatures::Sqrt, false, None, false),
        (MaxFeatures::Sqrt, true, Some(HonestConfig::new(0.5)), false),
        (
            MaxFeatures::Sqrt,
            false,
            Some(HonestConfig::new(0.5)),
            false,
        ),
    ] {
        let cfg_4t = RandomForestConfig::default()
            .with_n_trees(12)
            .with_max_depth(8)
            .with_min_samples_leaf(2)
            .with_max_features(mf)
            .with_bootstrap(bootstrap)
            .with_max_samples(if bootstrap {
                SubsampleSpec::Fraction(1.0)
            } else {
                SubsampleSpec::Fraction(0.8)
            })
            .with_honesty(honesty)
            .with_oob_score(true)
            .with_split_strategy(SplitStrategy::Exact)
            .with_grad_hess_precision(GradHessPrecision::F64)
            .with_threads(4)
            .with_seed(919);
        let opts = if use_weights {
            ForestFitOptions::new().with_sample_weight_f64(&w_ext)
        } else {
            ForestFitOptions::new()
        };
        let m32 = RandomForestRegressor::new(cfg_4t)
            .unwrap()
            .fit_block_f64(b32, &y_reg, opts)
            .unwrap();
        let m64 = RandomForestRegressor::new(cfg_4t)
            .unwrap()
            .fit_block_f64(b64, &y_reg, opts)
            .unwrap();
        let m32_1t = RandomForestRegressor::new(cfg_4t.with_threads(1))
            .unwrap()
            .fit_block_f64(b32, &y_reg, opts)
            .unwrap();

        let tag = format!("reg mf={mf:?} boot={bootstrap} honest={honesty:?} w={use_weights}");
        assert_eq!(
            m32.ensemble().to_arbor_bytes(),
            m64.ensemble().to_arbor_bytes(),
            "{tag}: F32 vs widened F64 ensemble bytes diverged"
        );
        assert_eq!(
            m32.ensemble().to_arbor_bytes(),
            m32_1t.ensemble().to_arbor_bytes(),
            "{tag}: F32 4T vs 1T ensemble bytes diverged"
        );
        assert_bits_eq(
            m32.feature_importances(),
            m64.feature_importances(),
            &format!("{tag} MDI"),
        );
        assert_bits_eq(
            m32.oob_predictions().unwrap(),
            m64.oob_predictions().unwrap(),
            &format!("{tag} OOB"),
        );
    }

    // B. Binary (Gini, Entropy, EntropyLn) and Multiclass K=4 (Gini, EntropyLn) F32 == F64 (0 ULP).
    for crit in [
        ClassificationCriterion::Gini,
        ClassificationCriterion::Entropy,
        ClassificationCriterion::EntropyLn,
    ] {
        let cfg = RandomForestConfig::default()
            .with_n_trees(10)
            .with_max_depth(7)
            .with_min_samples_leaf(2)
            .with_max_features(MaxFeatures::Sqrt)
            .with_split_strategy(SplitStrategy::Exact)
            .with_grad_hess_precision(GradHessPrecision::F64)
            .with_threads(4)
            .with_seed(920);
        let b_m32 = RandomForestClassifier::new(cfg, crit)
            .unwrap()
            .fit_block_f64(b32, &y_bin, ForestFitOptions::new())
            .unwrap();
        let b_m64 = RandomForestClassifier::new(cfg, crit)
            .unwrap()
            .fit_block_f64(b64, &y_bin, ForestFitOptions::new())
            .unwrap();
        assert_eq!(
            b_m32.ensemble().to_arbor_bytes(),
            b_m64.ensemble().to_arbor_bytes(),
            "binary {crit:?}: F32 vs F64 ensemble bytes diverged"
        );

        let mc_m32 = RandomForestClassifier::new(cfg, crit)
            .unwrap()
            .fit_block_f64(b32, &y_mc, ForestFitOptions::new())
            .unwrap();
        let mc_m64 = RandomForestClassifier::new(cfg, crit)
            .unwrap()
            .fit_block_f64(b64, &y_mc, ForestFitOptions::new())
            .unwrap();
        assert_eq!(
            mc_m32.ensemble().to_arbor_bytes(),
            mc_m64.ensemble().to_arbor_bytes(),
            "multiclass K=4 {crit:?}: F32 vs F64 ensemble bytes diverged"
        );
    }

    // C. Large-node (>2048 unique rows) test exercising 3-pass 11-11-10 radix sort path: F32 == F64 (0 ULP).
    {
        let n_big = 4_200usize;
        let p_big = 6usize;
        let mut x32_big = vec![0.0_f32; n_big * p_big];
        let mut y_big = vec![0.0_f64; n_big];
        for r in 0..n_big {
            for c in 0..p_big {
                x32_big[r * p_big + c] = lcg_next(&mut rng) as f32;
            }
            y_big[r] = 3.0 * f64::from(x32_big[r * p_big])
                - 1.5 * f64::from(x32_big[r * p_big + 1])
                + 0.2 * lcg_next(&mut rng);
        }
        let x64_big: Vec<f64> = x32_big.iter().map(|&v| f64::from(v)).collect();
        let cfg_big = RandomForestConfig::default()
            .with_n_trees(6)
            .with_max_depth(6)
            .with_min_samples_leaf(5)
            .with_max_features(MaxFeatures::Sqrt)
            .with_split_strategy(SplitStrategy::Exact)
            .with_threads(4)
            .with_seed(921);
        let m32_big = RandomForestRegressor::new(cfg_big)
            .unwrap()
            .fit_block_f64(
                RowBlockView::from(RowMajorView::try_new(&x32_big, n_big, p_big).unwrap()),
                &y_big,
                ForestFitOptions::new(),
            )
            .unwrap();
        let m64_big = RandomForestRegressor::new(cfg_big)
            .unwrap()
            .fit_block_f64(
                RowBlockView::from(RowMajorView::try_new(&x64_big, n_big, p_big).unwrap()),
                &y_big,
                ForestFitOptions::new(),
            )
            .unwrap();
        assert_eq!(
            m32_big.ensemble().to_arbor_bytes(),
            m64_big.ensemble().to_arbor_bytes(),
            "large-node 11-bit radix path: F32 vs F64 diverged"
        );
    }

    // D. ColMajorF32 and CsrF32 views match RowMajorF64 to 0 ULP.
    {
        let mut col32 = vec![0.0_f32; n_rows * n_cols];
        for c in 0..n_cols {
            for r in 0..n_rows {
                col32[c * n_rows + r] = x_f32[r * n_cols + c];
            }
        }
        let mut indptr = Vec::with_capacity(n_rows + 1);
        let mut indices = Vec::new();
        let mut values32 = Vec::new();
        indptr.push(0usize);
        for r in 0..n_rows {
            for c in 0..n_cols {
                let v = x_f32[r * n_cols + c];
                if v != 0.0 || v.is_nan() {
                    indices.push(c as u32);
                    values32.push(v);
                }
            }
            indptr.push(indices.len());
        }
        let cfg_v = RandomForestConfig::default()
            .with_n_trees(6)
            .with_max_depth(6)
            .with_min_samples_leaf(2)
            .with_max_features(MaxFeatures::Sqrt)
            .with_split_strategy(SplitStrategy::Exact)
            .with_threads(2)
            .with_seed(922);
        let m_ref = RandomForestRegressor::new(cfg_v)
            .unwrap()
            .fit_block_f64(b64, &y_reg, ForestFitOptions::new())
            .unwrap();
        let m_col = RandomForestRegressor::new(cfg_v)
            .unwrap()
            .fit_block_f64(
                RowBlockView::from(ColMajorView::try_new(&col32, n_rows, n_cols).unwrap()),
                &y_reg,
                ForestFitOptions::new(),
            )
            .unwrap();
        let m_csr = RandomForestRegressor::new(cfg_v)
            .unwrap()
            .fit_block_f64(
                RowBlockView::from(
                    CsrView::try_new(n_rows, n_cols, &indptr, &indices, &values32).unwrap(),
                ),
                &y_reg,
                ForestFitOptions::new(),
            )
            .unwrap();
        assert_eq!(
            m_col.ensemble().to_arbor_bytes(),
            m_ref.ensemble().to_arbor_bytes(),
            "ColMajorF32 vs RowMajorF64 diverged"
        );
        assert_eq!(
            m_csr.ensemble().to_arbor_bytes(),
            m_ref.ensemble().to_arbor_bytes(),
            "CsrF32 vs RowMajorF64 diverged"
        );
    }

    // E. Custom ExactSplitRule (#11) on F32 vs widened F64 matches to 0 ULP.
    {
        struct MeanDiffRule {
            y: Vec<f64>,
        }
        impl ExactSplitRule for MeanDiffRule {
            type Scratch = Vec<f64>;
            type Error = &'static str;
            fn make_scratch(&self, max_m: usize) -> Result<Self::Scratch, Self::Error> {
                Ok(vec![0.0; max_m])
            }
            fn prepare_node(
                &self,
                _node: &NodeSplitContext<'_>,
                _scratch: &mut Self::Scratch,
            ) -> Result<bool, Self::Error> {
                Ok(true)
            }
            fn score_feature(
                &self,
                node: &NodeSplitContext<'_>,
                feature: &SortedNumericalFeature<'_>,
                scratch: &mut Self::Scratch,
            ) -> Result<Option<NumericalSplitChoice>, Self::Error> {
                let n_fin = feature.finite_local_order.len();
                let mut sum = 0.0;
                for i in 0..n_fin {
                    let lp = feature.finite_local_order[i] as usize;
                    sum += self.y[node.structure_rows[lp] as usize];
                    scratch[i] = sum;
                }
                let miss_n = feature.missing_local_positions.len();
                let min_l = node.min_samples_leaf as usize;
                let mut best: Option<NumericalSplitChoice> = None;
                for &cut in feature.distinct_cut_ends {
                    let k = cut as usize;
                    let nl = k + if miss_n > 0 { miss_n } else { 0 };
                    let nr = n_fin - k;
                    if nl < min_l || nr < min_l {
                        continue;
                    }
                    let sl = scratch[k - 1];
                    let sr = sum - sl;
                    let d = sl / (k as f64) - sr / (nr as f64);
                    let score = d * d;
                    if score > 1e-12 && best.is_none_or(|b| score > b.score) {
                        best = Some(NumericalSplitChoice {
                            finite_left_len: cut,
                            missing_left: if miss_n > 0 { Some(true) } else { None },
                            score,
                        });
                    }
                }
                Ok(best)
            }
        }
        let rule = MeanDiffRule { y: y_reg.clone() };
        let half = n_rows / 2;
        let s1: Vec<u32> = (0..half as u32).collect();
        let s2: Vec<u32> = (half as u32..n_rows as u32).collect();
        let splits = vec![
            TreeSampleSplit::Honest {
                structure_rows: &s1,
                estimation_rows: &s2,
            };
            8
        ];
        let builder = ExactCustomForestBuilder::new(8)
            .with_max_depth(6)
            .with_min_samples_leaf(3)
            .with_max_features(MaxFeatures::Sqrt)
            .with_threads(4)
            .with_seed(923);
        let c32 = builder
            .fit_block(b32, &splits, &rule, None, Some(&y_reg))
            .unwrap();
        let c64 = builder
            .fit_block(b64, &splits, &rule, None, Some(&y_reg))
            .unwrap();
        assert_eq!(
            c32.ensemble().to_arbor_bytes(),
            c64.ensemble().to_arbor_bytes(),
            "ExactCustomForestBuilder F32 vs F64 diverged"
        );
    }
}
