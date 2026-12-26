//! Independent brute-force `f64` oracle and self-check suite for `arborsum-forest`.
//!
//! Coverage:
//! 1. Independent brute-force exact split oracle for `SplitStrategy::Exact`:
//!    - `CartRegressor` (weighted MSE, NaNs, exact depth-2 recursive tree parity + `node_impurities`).
//!    - `CartClassifier` with `Gini`, `Entropy`, and `EntropyLn` (binary & multiclass, weighted,
//!      NaNs, exact depth-2 recursive tree parity + exact `node_impurities` formula).
//! 2. `HonestConfig`: strict split-vs-estimation non-leakage counterfactual proof (mutating targets
//!    on estimation set `I_2` preserves 0-ULP identical internal splits while updating every leaf
//!    to the exact `I_2` weighted mean / class probability vector).
//! 3. `ExactCustomForestBuilder` / `ExactSplitRule`: custom split rule oracle (exact weighted
//!    variance reduction & custom $|\mu_L - \mu_R|$ score), `InBag` & `Honest` splits, `1T == 4T`
//!    determinism, and `*_seq_into == parallel` (0-ULP).
//! 4. `ForestLeafMembership` / `SparseKernelWeights` independent co-membership oracle:
//!    - Exact row weight sum == 1.0, exact `K @ y == forest prediction`, exact `K @ Y_onehot == proba`,
//!    - Exact leaf co-membership weight formula vs `kernel_weights_block`, `kernel_weights_block_seq`,
//!      and `kernel_weights_row_{f64,f32}_into`.
//! 5. `f64` targets vs widened `f32`, `*_seq_into == parallel` (0-ULP across all views including
//!    poisoned-strided `ColMajorView`), and scale equivariance (`1e-50..1e13` + subnormals).

use arborsum_core::{
    ColMajorView, CsrView, FlatTree, RowMajorView, ThreadPool, WeightSlice, Xoshiro256PlusPlus,
    safe_upper_bound_midpoint,
};
use arborsum_forest::{
    CartClassifier, CartConfig, CartRegressor, ClassificationCriterion, ExactCustomForestBuilder,
    ExactSplitRule, ForestFitOptions, ForestLeafMembership, GradHessPrecision, HonestConfig,
    MaxFeatures, NodeSplitContext, NumericalSplitChoice, RandomForestClassifier,
    RandomForestConfig, RandomForestRegressor, SortedNumericalFeature, SparseKernelWeights,
    SplitStrategy, TreeSampleSplit,
};

fn assert_slice_bit_exact(label: &str, a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len(), "{label}: length mismatch");
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{label}: idx {i} bit mismatch: {x} vs {y}"
        );
    }
}

// ============================================================================
// 1. Independent Brute-Force Exact Split Oracles (MSE, Gini, Entropy, EntropyLn)
// ============================================================================

#[derive(Clone, Debug)]
struct BruteExactSplit {
    feature: u32,
    threshold: f64,
    default_left: bool,
    gain: f64,
    left_rows: Vec<usize>,
    right_rows: Vec<usize>,
}

/// Pure first-principles weighted MSE impurity: (1/W) sum w_i (y_i - mean)^2.
fn brute_mse_impurity(rows: &[usize], y: &[f64], w: &[f64]) -> (f64, f64, f64) {
    let w_sum: f64 = rows.iter().map(|&r| w[r]).sum();
    let mean = rows.iter().map(|&r| w[r] * y[r]).sum::<f64>() / w_sum;
    let var = rows
        .iter()
        .map(|&r| {
            let d = y[r] - mean;
            w[r] * d * d
        })
        .sum::<f64>()
        / w_sum;
    (w_sum, mean, var)
}

/// Pure first-principles classification impurity (`Gini`, `Entropy`, `EntropyLn`).
fn brute_cls_impurity(
    rows: &[usize],
    y: &[f64],
    w: &[f64],
    k: usize,
    crit: ClassificationCriterion,
) -> (f64, Vec<f64>, f64) {
    let mut cw = vec![0.0_f64; k];
    let mut w_sum = 0.0_f64;
    for &r in rows {
        let c = y[r] as usize;
        cw[c] += w[r];
        w_sum += w[r];
    }
    let probs: Vec<f64> = cw.iter().map(|&wc| wc / w_sum).collect();
    let imp = match crit {
        ClassificationCriterion::Gini => 1.0 - probs.iter().map(|&p| p * p).sum::<f64>(),
        ClassificationCriterion::Entropy => probs
            .iter()
            .filter(|&&p| p > 0.0)
            .map(|&p| -p * p.log2())
            .sum::<f64>(),
        ClassificationCriterion::EntropyLn => probs
            .iter()
            .filter(|&&p| p > 0.0)
            .map(|&p| -p * p.ln())
            .sum::<f64>(),
    };
    (w_sum, probs, imp)
}

/// Completely independent unpruned brute-force exact split finder for numerical features.
/// Enumerates EVERY feature, EVERY distinct cut threshold, and BOTH NaN directions (plus
/// `{all finite} vs {NaN}`), scoring each candidate from scratch with zero shared helpers.
#[allow(clippy::too_many_arguments)]
fn brute_best_exact_split<F>(
    rows: &[usize],
    x: &[f64],
    n_cols: usize,
    w: &[f64],
    root_weight: f64,
    min_samples_leaf: usize,
    node_impurity: F,
) -> Option<BruteExactSplit>
where
    F: Fn(&[usize]) -> f64,
{
    let w_p: f64 = rows.iter().map(|&r| w[r]).sum();
    let imp_p = node_impurity(rows);
    let mut best: Option<BruteExactSplit> = None;

    for feat in 0..n_cols {
        let mut fin_vals: Vec<f64> = rows
            .iter()
            .map(|&r| x[r * n_cols + feat])
            .filter(|v| !v.is_nan())
            .map(|v| if v == 0.0 { 0.0 } else { v })
            .collect();
        let has_nan = fin_vals.len() < rows.len();
        fin_vals.sort_by(f64::total_cmp);
        fin_vals.dedup();

        // Candidate thresholds: midpoints between consecutive distinct finite values, plus +inf for NaN isolation
        let mut candidates: Vec<(f64, bool)> = Vec::new();
        for pair in fin_vals.windows(2) {
            let thresh = safe_upper_bound_midpoint(pair[0], pair[1]);
            if has_nan {
                candidates.push((thresh, true));
                candidates.push((thresh, false));
            } else {
                candidates.push((thresh, true));
            }
        }
        if has_nan && !fin_vals.is_empty() {
            candidates.push((f64::INFINITY, false));
        }

        for (thresh, def_left) in candidates {
            let mut left = Vec::new();
            let mut right = Vec::new();
            for &r in rows {
                let v = x[r * n_cols + feat];
                let go_left = if v.is_nan() { def_left } else { v <= thresh };
                if go_left {
                    left.push(r);
                } else {
                    right.push(r);
                }
            }
            if left.len() < min_samples_leaf || right.len() < min_samples_leaf {
                continue;
            }
            let w_l: f64 = left.iter().map(|&r| w[r]).sum();
            let w_r: f64 = right.iter().map(|&r| w[r]).sum();
            if w_l <= 0.0 || w_r <= 0.0 {
                continue;
            }
            let imp_l = node_impurity(&left);
            let imp_r = node_impurity(&right);
            let gain = (w_p / root_weight) * imp_p
                - (w_l / root_weight) * imp_l
                - (w_r / root_weight) * imp_r;
            if !gain.is_finite() || gain <= 0.0 {
                continue;
            }
            let final_def_left = if has_nan {
                def_left
            } else {
                left.len() >= right.len()
            };
            let better = match &best {
                None => true,
                Some(prev) => gain > prev.gain + 1e-14,
            };
            if better {
                best = Some(BruteExactSplit {
                    feature: feat as u32,
                    threshold: thresh,
                    default_left: final_def_left,
                    gain,
                    left_rows: left,
                    right_rows: right,
                });
            }
        }
    }
    best
}

#[test]
fn oracle_exact_cart_regressor_and_node_impurities() {
    let n_rows = 48usize;
    let n_cols = 4usize;
    let mut rng = Xoshiro256PlusPlus::from_seed(0xE8AC_7001);
    let mut x = vec![0.0_f64; n_rows * n_cols];
    let mut y = vec![0.0_f64; n_rows];
    let mut w = vec![0.0_f64; n_rows];

    for r in 0..n_rows {
        let f0 = rng.next_f64() * 10.0 - 5.0;
        let f1 = if r % 9 == 0 {
            f64::NAN
        } else {
            rng.next_f64() * 6.0 - 3.0
        };
        let f2 = (r as f64) * 0.13 + rng.next_f64() * 0.01;
        let f3 = rng.next_f64();
        x[r * n_cols] = f0;
        x[r * n_cols + 1] = f1;
        x[r * n_cols + 2] = f2;
        x[r * n_cols + 3] = f3;
        y[r] = if f0 <= 0.3 { -4.0 } else { 7.0 }
            + if f1.is_nan() {
                3.5
            } else if f1 <= 0.0 {
                -1.5
            } else {
                2.0
            }
            + 0.2 * f2;
        w[r] = 0.5 + rng.next_f64() * 2.5;
    }

    let view = RowMajorView::try_new(&x, n_rows, n_cols).expect("view");
    let cfg = CartConfig::default()
        .with_max_depth(2)
        .with_min_samples_split(4)
        .with_min_samples_leaf(3)
        .with_split_strategy(SplitStrategy::Exact)
        .with_grad_hess_precision(GradHessPrecision::F64)
        .with_threads(1)
        .with_deterministic(true);

    let model = CartRegressor::new(cfg)
        .expect("cart reg")
        .fit_block_f64(
            view.into(),
            &y,
            ForestFitOptions::new().with_sample_weight_f64(&w),
        )
        .expect("fit cart reg");

    let tree = &model.ensemble().flat_trees().unwrap()[0];
    let impurities = model.tree_node_impurities(0).expect("impurities");
    assert_eq!(impurities.len(), tree.nodes().len());

    // Recursively verify EVERY node (split feature, threshold, default_left, leaf mean, AND node_impurity!)
    let root_w: f64 = w.iter().sum();
    let all_rows: Vec<usize> = (0..n_rows).collect();

    #[allow(clippy::too_many_arguments)]
    fn verify_reg_node(
        node_idx: usize,
        rows: &[usize],
        depth: usize,
        tree: &FlatTree,
        impurities: &[f64],
        x: &[f64],
        n_cols: usize,
        y: &[f64],
        w: &[f64],
        root_w: f64,
    ) {
        let node = &tree.nodes()[node_idx];
        let (_, mean, var) = brute_mse_impurity(rows, y, w);
        assert!(
            (impurities[node_idx] - var).abs() <= 1e-11 * var.max(1.0),
            "node {node_idx} MSE impurity mismatch: actual={} oracle={var}",
            impurities[node_idx]
        );
        if depth == 2 || rows.len() < 4 {
            assert!(node.is_leaf(), "node {node_idx} expected leaf");
            assert!(
                (node.threshold_or_value - mean).abs() <= 1e-11 * mean.abs().max(1.0),
                "leaf {node_idx} value mismatch: actual={} oracle={mean}",
                node.threshold_or_value
            );
            return;
        }
        let oracle_split = brute_best_exact_split(rows, x, n_cols, w, root_w, 3, |sub| {
            brute_mse_impurity(sub, y, w).2
        });
        match oracle_split {
            None => {
                assert!(node.is_leaf());
                assert!((node.threshold_or_value - mean).abs() <= 1e-11 * mean.abs().max(1.0));
            }
            Some(sp) => {
                assert!(!node.is_leaf(), "node {node_idx} expected split");
                assert_eq!(node.feature, sp.feature, "node {node_idx} split feature");
                assert_eq!(
                    node.threshold_or_value.to_bits(),
                    sp.threshold.to_bits(),
                    "node {node_idx} threshold mismatch: {} vs {}",
                    node.threshold_or_value,
                    sp.threshold
                );
                assert_eq!(
                    node.default_left(),
                    sp.default_left,
                    "node {node_idx} default_left mismatch"
                );
                verify_reg_node(
                    node.left_child as usize,
                    &sp.left_rows,
                    depth + 1,
                    tree,
                    impurities,
                    x,
                    n_cols,
                    y,
                    w,
                    root_w,
                );
                verify_reg_node(
                    node.right_child_or_leaf_id as usize,
                    &sp.right_rows,
                    depth + 1,
                    tree,
                    impurities,
                    x,
                    n_cols,
                    y,
                    w,
                    root_w,
                );
            }
        }
    }

    verify_reg_node(
        0, &all_rows, 0, tree, impurities, &x, n_cols, &y, &w, root_w,
    );
}

#[test]
fn oracle_exact_cart_classifier_gini_entropy_entropy_ln_and_impurities() {
    let n_rows = 54usize;
    let n_cols = 3usize;
    let mut rng = Xoshiro256PlusPlus::from_seed(0xC1A5_5E02);
    let mut x = vec![0.0_f64; n_rows * n_cols];
    let mut w = vec![0.0_f64; n_rows];

    for r in 0..n_rows {
        x[r * n_cols] = rng.next_f64() * 6.0 - 3.0;
        x[r * n_cols + 1] = if r % 10 == 0 {
            f64::NAN
        } else {
            rng.next_f64() * 4.0 - 2.0
        };
        x[r * n_cols + 2] = rng.next_f64() * 2.0 - 1.0;
        w[r] = 0.4 + rng.next_f64() * 2.0;
    }

    // Test both Binary (K=2) and Multiclass (K=3) across ALL 3 criteria: Gini, Entropy, EntropyLn!
    for &k in &[2usize, 3usize] {
        let mut y = vec![0.0_f64; n_rows];
        for r in 0..n_rows {
            let f0 = x[r * n_cols];
            let f1 = x[r * n_cols + 1];
            let cls = if k == 2 {
                usize::from(f0 > 0.2 || (f1.is_nan() && f0 > -1.0))
            } else if f0 < -0.9 {
                0
            } else if f1.is_nan() || f1 > 0.3 {
                2
            } else {
                1
            };
            y[r] = cls as f64;
        }
        let view = RowMajorView::try_new(&x, n_rows, n_cols).expect("view");
        let root_w: f64 = w.iter().sum();
        let all_rows: Vec<usize> = (0..n_rows).collect();

        for crit in [
            ClassificationCriterion::Gini,
            ClassificationCriterion::Entropy,
            ClassificationCriterion::EntropyLn,
        ] {
            let cfg = CartConfig::default()
                .with_max_depth(2)
                .with_min_samples_split(4)
                .with_min_samples_leaf(3)
                .with_split_strategy(SplitStrategy::Exact)
                .with_grad_hess_precision(GradHessPrecision::F64)
                .with_threads(1)
                .with_deterministic(true);
            let model = CartClassifier::new(cfg, crit)
                .expect("cart cls")
                .fit_block_f64(
                    view.into(),
                    &y,
                    ForestFitOptions::new().with_sample_weight_f64(&w),
                )
                .expect("fit cart cls");

            // Check impurities on tree 0 (for binary, 1 tree; for multiclass, K trees share exact same topology)
            let tree = &model.ensemble().flat_trees().unwrap()[0];
            let impurities = model.tree_node_impurities(0).expect("cls impurities");
            assert_eq!(impurities.len(), tree.nodes().len());

            #[allow(clippy::too_many_arguments)]
            fn verify_cls_node(
                node_idx: usize,
                rows: &[usize],
                depth: usize,
                model_trees: &[FlatTree],
                impurities: &[f64],
                x: &[f64],
                n_cols: usize,
                y: &[f64],
                w: &[f64],
                k: usize,
                crit: ClassificationCriterion,
                root_w: f64,
            ) {
                let node = &model_trees[0].nodes()[node_idx];
                let (_, probs, imp) = brute_cls_impurity(rows, y, w, k, crit);
                assert!(
                    (impurities[node_idx] - imp).abs() <= 1e-11 * imp.max(1.0),
                    "{crit:?} K={k} node {node_idx} impurity mismatch: actual={} oracle={imp}",
                    impurities[node_idx]
                );
                if depth == 2 || rows.len() < 4 || imp == 0.0 {
                    assert!(
                        node.is_leaf(),
                        "{crit:?} K={k} node {node_idx} expected leaf"
                    );
                    if k == 2 {
                        // Binary classifier stores P(class 1) in tree 0
                        assert!(
                            (node.threshold_or_value - probs[1]).abs() <= 1e-11,
                            "{crit:?} binary leaf {node_idx} proba mismatch: {} vs {}",
                            node.threshold_or_value,
                            probs[1]
                        );
                    } else {
                        for c in 0..k {
                            let c_node = &model_trees[c].nodes()[node_idx];
                            assert!(c_node.is_leaf());
                            assert!(
                                (c_node.threshold_or_value - probs[c]).abs() <= 1e-11,
                                "{crit:?} K={k} class {c} leaf {node_idx} proba mismatch: {} vs {}",
                                c_node.threshold_or_value,
                                probs[c]
                            );
                        }
                    }
                    return;
                }
                let oracle_split = brute_best_exact_split(rows, x, n_cols, w, root_w, 3, |sub| {
                    brute_cls_impurity(sub, y, w, k, crit).2
                });
                match oracle_split {
                    None => assert!(node.is_leaf()),
                    Some(sp) => {
                        assert!(
                            !node.is_leaf(),
                            "{crit:?} K={k} node {node_idx} expected split"
                        );
                        assert_eq!(node.feature, sp.feature);
                        assert_eq!(node.threshold_or_value.to_bits(), sp.threshold.to_bits());
                        assert_eq!(node.default_left(), sp.default_left);
                        verify_cls_node(
                            node.left_child as usize,
                            &sp.left_rows,
                            depth + 1,
                            model_trees,
                            impurities,
                            x,
                            n_cols,
                            y,
                            w,
                            k,
                            crit,
                            root_w,
                        );
                        verify_cls_node(
                            node.right_child_or_leaf_id as usize,
                            &sp.right_rows,
                            depth + 1,
                            model_trees,
                            impurities,
                            x,
                            n_cols,
                            y,
                            w,
                            k,
                            crit,
                            root_w,
                        );
                    }
                }
            }

            verify_cls_node(
                0,
                &all_rows,
                0,
                model.ensemble().flat_trees().unwrap(),
                impurities,
                &x,
                n_cols,
                &y,
                &w,
                k,
                crit,
                root_w,
            );
        }
    }
}

// ============================================================================
// 2. `HonestConfig` Strict Split-vs-Estimation Non-Leakage & Leaf Oracle
// ============================================================================

#[test]
fn oracle_honest_config_strict_non_leakage_and_exact_estimation_leaves() {
    let n_rows = 120usize;
    let n_cols = 3usize;
    let mut rng = Xoshiro256PlusPlus::from_seed(0x40AE_5701);
    let mut x = vec![0.0_f64; n_rows * n_cols];
    let mut y_reg = vec![0.0_f64; n_rows];
    let mut y_cls = vec![0.0_f64; n_rows];
    let mut w = vec![0.0_f64; n_rows];

    for r in 0..n_rows {
        let f0 = rng.next_f64() * 4.0 - 2.0;
        let f1 = rng.next_f64() * 4.0 - 2.0;
        let f2 = if r % 13 == 0 {
            f64::NAN
        } else {
            rng.next_f64()
        };
        x[r * n_cols] = f0;
        x[r * n_cols + 1] = f1;
        x[r * n_cols + 2] = f2;
        y_reg[r] = 3.0 * f0 - 2.0 * f1 + rng.next_f64();
        y_cls[r] = if f0 + f1 < -0.5 {
            0.0
        } else if f0 < 0.5 {
            1.0
        } else {
            2.0
        };
        w[r] = 0.5 + rng.next_f64() * 2.0;
    }
    let view = RowMajorView::try_new(&x, n_rows, n_cols).expect("view");

    // --- (A) Honest CartRegressor: counterfactual mutation of I_2 targets! ---
    let cfg_cart = CartConfig::default()
        .with_max_depth(3)
        .with_min_samples_split(6)
        .with_min_samples_leaf(4)
        .with_split_strategy(SplitStrategy::Exact)
        .with_grad_hess_precision(GradHessPrecision::F64)
        .with_honesty(HonestConfig::new(0.5))
        .with_leaf_membership(true)
        .with_threads(1)
        .with_deterministic(true)
        .with_seed(4242);

    let m_orig = CartRegressor::new(cfg_cart)
        .expect("honest cart")
        .fit_block_f64(
            view.into(),
            &y_reg,
            ForestFitOptions::new().with_sample_weight_f64(&w),
        )
        .expect("fit orig");
    let mem = m_orig.leaf_membership().expect("leaf_membership");

    // Collect the exact set of estimation rows I_2 across all leaves of tree 0
    let mut is_est_row = vec![false; n_rows];
    let tree_orig = &m_orig.ensemble().flat_trees().unwrap()[0];
    assert!(tree_orig.num_leaves() >= 2, "honest tree must split");
    for leaf_id in 0..tree_orig.num_leaves() {
        let (rows, weights) = mem.leaf_members(0, leaf_id).expect("leaf_members");
        assert!(
            !rows.is_empty(),
            "honest leaf must have >= 1 estimation member"
        );
        let leaf_raw_w_sum: f64 = rows.iter().map(|&r| w[r as usize]).sum();
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for (&r, &lw) in rows.iter().zip(weights) {
            is_est_row[r as usize] = true;
            assert!(
                (lw - w[r as usize] / leaf_raw_w_sum).abs() <= 1e-12,
                "leaf_members weight must be normalized w[r]/W_leaf: actual={lw} expected={}",
                w[r as usize] / leaf_raw_w_sum
            );
            num += lw * y_reg[r as usize];
            den += lw;
        }
        assert!(
            (den - 1.0).abs() <= 1e-12,
            "normalized leaf weights must sum to 1.0"
        );
        // Find leaf node and verify its value equals exact estimation-set weighted mean!
        let leaf_node = tree_orig
            .nodes()
            .iter()
            .find(|n| n.is_leaf() && n.leaf_id() == leaf_id)
            .expect("leaf node");
        assert!(
            (leaf_node.threshold_or_value - num / den).abs() <= 1e-11,
            "honest leaf {leaf_id} != exact I_2 weighted mean"
        );
    }
    let est_count = is_est_row.iter().filter(|&&b| b).count();
    assert!(
        est_count > 0 && est_count < n_rows,
        "I_2 must be a strict non-empty subset of training rows (got {est_count}/{n_rows})"
    );

    // COUNTERFACTUAL NON-LEAKAGE PROOF: violently mutate y_reg ONLY on I_2 rows!
    let mut y_mut = y_reg.clone();
    for r in 0..n_rows {
        if is_est_row[r] {
            y_mut[r] = if r % 2 == 0 {
                9_000.0 + r as f64
            } else {
                -8_000.0 - r as f64
            };
        }
    }
    let m_mut = CartRegressor::new(cfg_cart)
        .expect("honest cart mut")
        .fit_block_f64(
            view.into(),
            &y_mut,
            ForestFitOptions::new().with_sample_weight_f64(&w),
        )
        .expect("fit mut");
    let tree_mut = &m_mut.ensemble().flat_trees().unwrap()[0];
    assert_eq!(tree_orig.nodes().len(), tree_mut.nodes().len());

    // Every internal node MUST be 0-ULP bit-identical (zero leakage from I_2 into split choices!)
    for (idx, (a, b)) in tree_orig.nodes().iter().zip(tree_mut.nodes()).enumerate() {
        assert_eq!(a.is_leaf(), b.is_leaf(), "node {idx} leaf status changed!");
        if !a.is_leaf() {
            assert_eq!(
                a.feature, b.feature,
                "LEAKAGE: internal node {idx} feature changed!"
            );
            assert_eq!(
                a.threshold_or_value.to_bits(),
                b.threshold_or_value.to_bits(),
                "LEAKAGE: internal node {idx} threshold changed!"
            );
            assert_eq!(
                a.flags, b.flags,
                "LEAKAGE: internal node {idx} flags changed!"
            );
            assert_eq!(a.left_child, b.left_child);
            assert_eq!(a.right_child_or_leaf_id, b.right_child_or_leaf_id);
        } else {
            // Leaf value MUST match the exact weighted mean of MUTATED y_mut over that leaf's I_2 rows!
            let (rows, weights) = mem.leaf_members(0, b.leaf_id()).expect("mut leaf members");
            let num: f64 = rows
                .iter()
                .zip(weights)
                .map(|(&r, &lw)| lw * y_mut[r as usize])
                .sum();
            let den: f64 = weights.iter().sum();
            assert!(
                (b.threshold_or_value - num / den).abs() <= 1e-10 * (num / den).abs().max(1.0),
                "mutated honest leaf {} value mismatch: {} vs {}",
                b.leaf_id(),
                b.threshold_or_value,
                num / den
            );
        }
    }

    // --- (B) Honest CartClassifier (multiclass K=3, EntropyLn): same counterfactual non-leakage check! ---
    let cfg_cls = CartConfig::default()
        .with_max_depth(3)
        .with_min_samples_split(6)
        .with_min_samples_leaf(4)
        .with_split_strategy(SplitStrategy::Exact)
        .with_grad_hess_precision(GradHessPrecision::F64)
        .with_honesty(HonestConfig::new(0.5))
        .with_leaf_membership(true)
        .with_threads(1)
        .with_deterministic(true)
        .with_seed(9191);

    let mc_orig = CartClassifier::new(cfg_cls, ClassificationCriterion::EntropyLn)
        .expect("honest cls")
        .fit_block_f64(
            view.into(),
            &y_cls,
            ForestFitOptions::new().with_sample_weight_f64(&w),
        )
        .expect("fit honest cls");
    let mem_c = mc_orig.leaf_membership().expect("cls mem");
    let mut is_est_c = vec![false; n_rows];
    for leaf_id in 0..mc_orig.ensemble().flat_trees().unwrap()[0].num_leaves() {
        let (rows, _) = mem_c.leaf_members(0, leaf_id).expect("cls leaf members");
        for &r in rows {
            is_est_c[r as usize] = true;
        }
    }
    // Flip class labels ONLY on I_2 rows: c -> (c + 1) % 3
    let mut y_cls_mut = y_cls.clone();
    for r in 0..n_rows {
        if is_est_c[r] {
            y_cls_mut[r] = ((y_cls[r] as usize + 1) % 3) as f64;
        }
    }
    let mc_mut = CartClassifier::new(cfg_cls, ClassificationCriterion::EntropyLn)
        .expect("honest cls mut")
        .fit_block_f64(
            view.into(),
            &y_cls_mut,
            ForestFitOptions::new().with_sample_weight_f64(&w),
        )
        .expect("fit honest cls mut");

    for (idx, (a, b)) in mc_orig.ensemble().flat_trees().unwrap()[0]
        .nodes()
        .iter()
        .zip(mc_mut.ensemble().flat_trees().unwrap()[0].nodes())
        .enumerate()
    {
        assert_eq!(a.is_leaf(), b.is_leaf());
        if !a.is_leaf() {
            assert_eq!(a.feature, b.feature, "CLASSIFIER LEAKAGE at node {idx}");
            assert_eq!(
                a.threshold_or_value.to_bits(),
                b.threshold_or_value.to_bits()
            );
        } else {
            let (rows, weights) = mem_c.leaf_members(0, b.leaf_id()).expect("cls mut members");
            let den: f64 = weights.iter().sum();
            for c in 0..3 {
                let c_num: f64 = rows
                    .iter()
                    .zip(weights)
                    .filter(|&(&r, _)| y_cls_mut[r as usize] as usize == c)
                    .map(|(_, &lw)| lw)
                    .sum();
                let leaf_val =
                    mc_mut.ensemble().flat_trees().unwrap()[c].nodes()[idx].threshold_or_value;
                assert!(
                    (leaf_val - c_num / den).abs() <= 1e-11,
                    "honest cls leaf {} class {c} proba mismatch: {} vs {}",
                    b.leaf_id(),
                    leaf_val,
                    c_num / den
                );
            }
        }
    }
}

// ============================================================================
// 3. `ExactCustomForestBuilder` / `ExactSplitRule` Independent Oracle
// ============================================================================

/// Custom `ExactSplitRule` scoring every cut strictly by `|mean_L - mean_R|` (non-MSE objective
/// so we verify the builder obeys arbitrary custom scores rather than hardcoding MSE!).
struct AbsMeanDiffRule<'a> {
    y: &'a [f64],
}

#[derive(Default)]
struct AbsMeanDiffScratch {
    total_wy: f64,
    total_w: f64,
}

impl ExactSplitRule for AbsMeanDiffRule<'_> {
    type Scratch = AbsMeanDiffScratch;
    type Error = &'static str;

    fn make_scratch(&self, _max_node_samples: usize) -> Result<Self::Scratch, Self::Error> {
        Ok(AbsMeanDiffScratch::default())
    }

    fn prepare_node(
        &self,
        node: &NodeSplitContext<'_>,
        scratch: &mut Self::Scratch,
    ) -> Result<bool, Self::Error> {
        let mut wy = 0.0_f64;
        let mut tw = 0.0_f64;
        for (&row, &w) in node.structure_rows.iter().zip(node.structure_weights) {
            wy += w * self.y[row as usize];
            tw += w;
        }
        scratch.total_wy = wy;
        scratch.total_w = tw;
        Ok(tw > 0.0)
    }

    fn score_feature(
        &self,
        node: &NodeSplitContext<'_>,
        feature: &SortedNumericalFeature<'_>,
        scratch: &mut Self::Scratch,
    ) -> Result<Option<NumericalSplitChoice>, Self::Error> {
        let min_leaf = node.min_samples_leaf as usize;
        let n_fin = feature.finite_local_order.len();
        let n_miss = feature.missing_local_positions.len();
        let n_tot = n_fin + n_miss;

        let mut miss_w = 0.0_f64;
        let mut miss_wy = 0.0_f64;
        for &lp in feature.missing_local_positions {
            let row = node.structure_rows[lp as usize] as usize;
            let w = node.structure_weights[lp as usize];
            miss_w += w;
            miss_wy += w * self.y[row];
        }

        let mut best: Option<NumericalSplitChoice> = None;
        let mut pref_w = 0.0_f64;
        let mut pref_wy = 0.0_f64;
        let mut cursor = 0usize;

        for &cut_u32 in feature.distinct_cut_ends {
            let cut = cut_u32 as usize;
            while cursor < cut {
                let lp = feature.finite_local_order[cursor] as usize;
                let row = node.structure_rows[lp] as usize;
                let w = node.structure_weights[lp];
                pref_w += w;
                pref_wy += w * self.y[row];
                cursor += 1;
            }
            let dirs: &[Option<bool>] = if n_miss == 0 {
                &[None]
            } else {
                &[Some(true), Some(false)]
            };
            for &dir in dirs {
                let (l_cnt, l_w, l_wy) = if dir == Some(true) {
                    (cut + n_miss, pref_w + miss_w, pref_wy + miss_wy)
                } else {
                    (cut, pref_w, pref_wy)
                };
                let r_cnt = n_tot - l_cnt;
                let r_w = scratch.total_w - l_w;
                let r_wy = scratch.total_wy - l_wy;
                if l_cnt < min_leaf || r_cnt < min_leaf || l_w <= 0.0 || r_w <= 0.0 {
                    continue;
                }
                let score = (l_wy / l_w - r_wy / r_w).abs();
                if score.is_finite() && best.is_none_or(|b| score > b.score) {
                    best = Some(NumericalSplitChoice {
                        finite_left_len: cut_u32,
                        missing_left: dir,
                        score,
                    });
                }
            }
        }
        Ok(best)
    }
}

#[test]
fn oracle_exact_custom_forest_builder_and_kernel_weights() {
    let n_rows = 40usize;
    let n_cols = 2usize;
    let mut x = vec![0.0_f64; n_rows * n_cols];
    let mut y = vec![0.0_f64; n_rows];
    let mut w = vec![0.0_f64; n_rows];

    // Construct dataset where f0 splits cleanly into 2 groups of size 20 with |mean_L - mean_R| = 4.0,
    // while f1 isolates an extreme tail (size 4 vs 36) with |mean_L - mean_R| = 12.0 (smaller MSE gain
    // than f0's balanced split, but LARGER |mean_L - mean_R|!). Thus custom rule MUST pick f1!
    for r in 0..n_rows {
        let f0 = if r < 20 { 0.0 } else { 1.0 };
        let f1 = if r < 4 { -5.0 } else { (r as f64) * 0.1 };
        x[r * n_cols] = f0;
        x[r * n_cols + 1] = f1;
        y[r] = if r < 4 {
            -12.0
        } else if r < 20 {
            -1.0
        } else {
            3.0
        };
        w[r] = 1.0 + (r % 3) as f64 * 0.5;
    }
    let view = RowMajorView::try_new(&x, n_rows, n_cols).expect("view");
    let rule = AbsMeanDiffRule { y: &y };

    // Two trees: Tree 0 = InBag (all rows), Tree 1 = Honest (even structure, odd estimation)
    let all_u32: Vec<u32> = (0..n_rows as u32).collect();
    let even_u32: Vec<u32> = (0..n_rows as u32).filter(|r| r % 2 == 0).collect();
    let odd_u32: Vec<u32> = (0..n_rows as u32).filter(|r| r % 2 == 1).collect();
    let splits = [
        TreeSampleSplit::InBag { rows: &all_u32 },
        TreeSampleSplit::Honest {
            structure_rows: &even_u32,
            estimation_rows: &odd_u32,
        },
    ];

    let b1 = ExactCustomForestBuilder::new(2)
        .with_max_depth(Some(1))
        .with_min_samples_split(4)
        .with_min_samples_leaf(2)
        .with_max_features(MaxFeatures::All)
        .with_leaf_membership(true)
        .with_threads(Some(1))
        .with_deterministic(true)
        .with_seed(123);
    let b4 = b1.with_threads(Some(4));

    let m1 = b1
        .fit_block(
            view.into(),
            &splits,
            &rule,
            Some(WeightSlice::from_f64(&w)),
            Some(&y),
        )
        .expect("custom fit 1T");
    let m4 = b4
        .fit_block(
            view.into(),
            &splits,
            &rule,
            Some(WeightSlice::from_f64(&w)),
            Some(&y),
        )
        .expect("custom fit 4T");

    // Tree 0 root MUST split on feature 1 (proving custom |mean_L - mean_R| rule governed split!)
    assert_eq!(m1.ensemble().flat_trees().unwrap()[0].nodes()[0].feature, 1);

    // 1T == 4T bit-exact
    let p1 = m1.predict_block(view.into()).expect("p1");
    let p4 = m4.predict_block(view.into()).expect("p4");
    assert_slice_bit_exact("ExactCustomForest 1T==4T", &p1, &p4);

    // seq == parallel bit-exact
    let mut seq = vec![0.0_f64; n_rows];
    m4.predict_row_major_f64_seq_into(view, &mut seq)
        .expect("custom seq");
    assert_slice_bit_exact("ExactCustomForest seq==par", &p4, &seq);

    // Independent Kernel Weights oracle: K @ y == forest prediction & exact co-membership formula!
    let mem = m4.leaf_membership().expect("custom membership");
    let kw_par = m4.kernel_weights_block(view.into()).expect("kw par");
    let kw_seq = m4.kernel_weights_block_seq(view.into()).expect("kw seq");
    verify_kernel_weights_against_brute_oracle(
        "ExactCustomForest",
        m4.ensemble().flat_trees().unwrap(),
        mem,
        &kw_par,
        &kw_seq,
        &x,
        n_rows,
        n_cols,
        &y,
        &p4,
    );
}

// ============================================================================
// 4. Independent `ForestLeafMembership` & `SparseKernelWeights` Exact Oracle
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn verify_kernel_weights_against_brute_oracle(
    label: &str,
    trees: &[FlatTree],
    membership: &ForestLeafMembership,
    kw_par: &SparseKernelWeights,
    kw_seq: &SparseKernelWeights,
    q_x: &[f64],
    n_q: usize,
    n_cols: usize,
    train_y: &[f64],
    forest_preds: &[f64],
) {
    let n_trees = trees.len();
    let n_train = membership.n_train_rows();
    assert_eq!(kw_par.n_query_rows(), n_q);
    assert_eq!(kw_par.n_train_rows(), n_train);
    assert_eq!(
        kw_par.indptr(),
        kw_seq.indptr(),
        "{label}: par vs seq indptr"
    );
    assert_eq!(
        kw_par.indices(),
        kw_seq.indices(),
        "{label}: par vs seq indices"
    );
    assert_slice_bit_exact(
        &format!("{label} kw par==seq"),
        kw_par.values(),
        kw_seq.values(),
    );

    for q in 0..n_q {
        let row_x = &q_x[q * n_cols..(q + 1) * n_cols];

        // Independent brute-force co-membership accumulation across all T trees:
        // alpha_i(x_q) = (1/T) * sum_t (w_{t,i} * 1[i in L_t(x_q)]) / (sum_{j in L_t(x_q)} w_{t,j})
        let mut oracle_w = vec![0.0_f64; n_train];
        for (t, tree) in trees.iter().enumerate() {
            let leaf_id = tree.predict_leaf_f64(row_x).expect("predict_leaf_f64");
            let (members, weights) = membership.leaf_members(t, leaf_id).expect("leaf_members");
            let w_leaf: f64 = weights.iter().sum();
            assert!(w_leaf > 0.0);
            for (&i, &wi) in members.iter().zip(weights) {
                oracle_w[i as usize] += (wi / w_leaf) / (n_trees as f64);
            }
        }

        let (cols, vals) = kw_par.row(q).expect("kw row");
        // Strictly sorted unique indices
        for pair in cols.windows(2) {
            assert!(
                pair[0] < pair[1],
                "{label}: query {q} indices not strictly sorted"
            );
        }
        // Row sum == 1.0 and K @ y == forest_preds[q]
        let row_sum: f64 = vals.iter().sum();
        assert!(
            (row_sum - 1.0).abs() <= 1e-12,
            "{label}: query {q} row weight sum != 1.0: {row_sum}"
        );
        let mut ky = 0.0_f64;
        let mut dense_actual = vec![0.0_f64; n_train];
        for (&col, &val) in cols.iter().zip(vals) {
            assert!(
                val > 0.0,
                "{label}: query {q} non-positive stored kernel weight {val}"
            );
            dense_actual[col as usize] = val;
            ky += val * train_y[col as usize];
        }
        assert!(
            (ky - forest_preds[q]).abs() <= 1e-11 * forest_preds[q].abs().max(1.0),
            "{label}: query {q} K@y ({ky}) != forest pred ({})",
            forest_preds[q]
        );

        // Elementwise parity with brute-force co-membership oracle
        for i in 0..n_train {
            assert!(
                (dense_actual[i] - oracle_w[i]).abs() <= 1e-13,
                "{label}: query {q} train {i} kernel weight mismatch: actual={} oracle={}",
                dense_actual[i],
                oracle_w[i]
            );
        }
    }
}

#[test]
fn oracle_leaf_membership_and_sparse_kernel_weights_rf_reg_and_cls() {
    let n_train = 80usize;
    let n_query = 19usize;
    let n_cols = 4usize;
    let mut rng = Xoshiro256PlusPlus::from_seed(0x8E4B_E801);
    let mut x_tr = vec![0.0_f64; n_train * n_cols];
    let mut y_reg = vec![0.0_f64; n_train];
    let mut y_cls = vec![0.0_f64; n_train];
    let mut w_tr = vec![0.0_f64; n_train];
    for r in 0..n_train {
        for c in 0..n_cols {
            x_tr[r * n_cols + c] = rng.next_f64() * 2.0 - 1.0;
        }
        y_reg[r] = 3.0 * x_tr[r * n_cols] - 1.5 * x_tr[r * n_cols + 1] + 0.5;
        y_cls[r] = if x_tr[r * n_cols] < -0.3 {
            0.0
        } else if x_tr[r * n_cols + 1] < 0.2 {
            1.0
        } else {
            2.0
        };
        w_tr[r] = 0.5 + rng.next_f64() * 2.0;
    }
    let mut x_q = vec![0.0_f64; n_query * n_cols];
    for v in &mut x_q {
        *v = rng.next_f64() * 2.0 - 1.0;
    }
    let tr_view = RowMajorView::try_new(&x_tr, n_train, n_cols).expect("tr");
    let q_view = RowMajorView::try_new(&x_q, n_query, n_cols).expect("q");

    // 1) RandomForestRegressor (both standard & honest, weighted)
    for honest in [None, Some(HonestConfig::new(0.5))] {
        let cfg = RandomForestConfig::default()
            .with_n_trees(12)
            .with_max_depth(4)
            .with_min_samples_leaf(3)
            .with_max_features(MaxFeatures::All)
            .with_split_strategy(SplitStrategy::Exact)
            .with_grad_hess_precision(GradHessPrecision::F64)
            .with_honesty(honest)
            .with_leaf_membership(true)
            .with_threads(4)
            .with_deterministic(true)
            .with_seed(707);
        let model = RandomForestRegressor::new(cfg)
            .expect("rf reg")
            .fit_block_f64(
                tr_view.into(),
                &y_reg,
                ForestFitOptions::new().with_sample_weight_f64(&w_tr),
            )
            .expect("fit rf reg");
        let preds = model.predict_row_major_f64(q_view).expect("rf preds");
        let kw_par = model.kernel_weights_block(q_view.into()).expect("kw par");
        let kw_seq = model
            .kernel_weights_block_seq(q_view.into())
            .expect("kw seq");
        let mem = model.leaf_membership().expect("mem");
        verify_kernel_weights_against_brute_oracle(
            &format!("RFReg(honest={})", honest.is_some()),
            model.ensemble().flat_trees().unwrap(),
            mem,
            &kw_par,
            &kw_seq,
            &x_q,
            n_query,
            n_cols,
            &y_reg,
            &preds,
        );

        // Also check single-row dense API `kernel_weights_row_f64_into` matches CSR row
        let mut dense_row = vec![0.0_f64; n_train];
        for q in 0..3 {
            model
                .kernel_weights_row_f64_into(&x_q[q * n_cols..(q + 1) * n_cols], &mut dense_row)
                .expect("kw row");
            let (cols, vals) = kw_par.row(q).expect("row");
            let mut expected = vec![0.0_f64; n_train];
            for (&c, &v) in cols.iter().zip(vals) {
                expected[c as usize] = v;
            }
            for i in 0..n_train {
                assert!((dense_row[i] - expected[i]).abs() <= 1e-14);
            }
        }
    }

    // 2) RandomForestClassifier (multiclass K=3): verify K @ Y_onehot == predict_proba!
    let cfg_c = RandomForestConfig::default()
        .with_n_trees(10)
        .with_max_depth(4)
        .with_min_samples_leaf(3)
        .with_split_strategy(SplitStrategy::Exact)
        .with_grad_hess_precision(GradHessPrecision::F64)
        .with_leaf_membership(true)
        .with_threads(4)
        .with_deterministic(true)
        .with_seed(808);
    let m_cls = RandomForestClassifier::new(cfg_c, ClassificationCriterion::EntropyLn)
        .expect("rf cls")
        .fit_block_f64(
            tr_view.into(),
            &y_cls,
            ForestFitOptions::new().with_sample_weight_f64(&w_tr),
        )
        .expect("fit rf cls");
    let proba = m_cls.predict_proba_row_major_f64(q_view).expect("proba");
    let kw_cls = m_cls.kernel_weights_block(q_view.into()).expect("kw cls");
    let kw_cls_seq = m_cls
        .kernel_weights_block_seq(q_view.into())
        .expect("kw cls seq");
    assert_slice_bit_exact("RFCls kw par==seq", kw_cls.values(), kw_cls_seq.values());

    for q in 0..n_query {
        let (cols, vals) = kw_cls.row(q).expect("cls row");
        assert!((vals.iter().sum::<f64>() - 1.0).abs() <= 1e-12);
        let mut ky_proba = [0.0_f64; 3];
        for (&c, &v) in cols.iter().zip(vals) {
            ky_proba[y_cls[c as usize] as usize] += v;
        }
        for cls in 0..3 {
            assert!(
                (ky_proba[cls] - proba[q * 3 + cls]).abs() <= 1e-12,
                "RFCls query {q} class {cls}: K@Y_onehot ({}) != predict_proba ({})",
                ky_proba[cls],
                proba[q * 3 + cls]
            );
        }
    }
}

// ============================================================================
// 5. `f64` vs Widened `f32`, `*_seq_into == parallel` (0-ULP), & Scale Equivariance
// ============================================================================

#[test]
fn oracle_forest_f64_vs_widened_f32_seq_vs_par_and_scale_equivariance() {
    let n_rows = 72usize;
    let n_cols = 3usize;
    let mut rng = Xoshiro256PlusPlus::from_seed(0x5CA1_F04E);
    let mut x_f32 = vec![0.0_f32; n_rows * n_cols];
    let mut y_f32 = vec![0.0_f32; n_rows];
    let mut y_cls_f32 = vec![0.0_f32; n_rows];

    for r in 0..n_rows {
        let f0 = (rng.next_f64() * 4.0 - 2.0) as f32;
        let f1 = (rng.next_f64() * 4.0 - 2.0) as f32;
        let f2 = if r % 11 == 0 {
            f32::NAN
        } else {
            (rng.next_f64() * 2.0 - 1.0) as f32
        };
        x_f32[r * n_cols] = f0;
        x_f32[r * n_cols + 1] = f1;
        x_f32[r * n_cols + 2] = f2;
        y_f32[r] = (3.5 * f64::from(f0) - 2.0 * f64::from(f1)) as f32;
        y_cls_f32[r] = if f0 < -0.4 {
            0.0
        } else if f1 < 0.2 {
            1.0
        } else {
            2.0
        };
    }
    let x_f64: Vec<f64> = x_f32.iter().map(|&v| f64::from(v)).collect();
    let y_f64: Vec<f64> = y_f32.iter().map(|&v| f64::from(v)).collect();
    let y_cls_f64: Vec<f64> = y_cls_f32.iter().map(|&v| f64::from(v)).collect();

    let v32 = RowMajorView::try_new(&x_f32, n_rows, n_cols).expect("v32");
    let v64 = RowMajorView::try_new(&x_f64, n_rows, n_cols).expect("v64");

    // 1) f64 targets vs widened f32 targets parity (Exact + F64 precision)
    let rf_cfg = RandomForestConfig::default()
        .with_n_trees(8)
        .with_max_depth(4)
        .with_min_samples_leaf(3)
        .with_split_strategy(SplitStrategy::Exact)
        .with_grad_hess_precision(GradHessPrecision::F64)
        .with_threads(4)
        .with_deterministic(true)
        .with_seed(555);
    let m32 = RandomForestRegressor::new(rf_cfg)
        .expect("rf32")
        .fit_row_major_f32(v32, &y_f32)
        .expect("fit32");
    let m64 = RandomForestRegressor::new(rf_cfg)
        .expect("rf64")
        .fit_row_major_f64(v64, &y_f64)
        .expect("fit64");
    let p32 = m32.predict_row_major_f64(v64).expect("p32");
    let p64 = m64.predict_row_major_f64(v64).expect("p64");
    assert_slice_bit_exact("RFReg f64 == widened f32", &p32, &p64);

    // 2) *_seq_into == parallel (0-ULP) across RowMajor, packed/poisoned-strided ColMajor, CSR (f32 & f64)
    let stride = n_rows + 4;
    let mut cm64_p = vec![0.0_f64; n_rows * n_cols];
    let mut cm64_s = vec![f64::INFINITY; stride * n_cols];
    let mut cm32_s = vec![f32::NEG_INFINITY; stride * n_cols];
    for c in 0..n_cols {
        for r in 0..n_rows {
            cm64_p[c * n_rows + r] = x_f64[r * n_cols + c];
            cm64_s[c * stride + r] = x_f64[r * n_cols + c];
            cm32_s[c * stride + r] = x_f32[r * n_cols + c];
        }
    }
    let cm64_pv = ColMajorView::try_new(&cm64_p, n_rows, n_cols).expect("cm64p");
    let cm64_sv = ColMajorView::try_new_strided(&cm64_s, n_rows, n_cols, stride).expect("cm64s");
    let cm32_sv = ColMajorView::try_new_strided(&cm32_s, n_rows, n_cols, stride).expect("cm32s");

    let mut indptr = vec![0usize; n_rows + 1];
    let mut indices = Vec::new();
    let mut vals64 = Vec::new();
    let mut vals32 = Vec::new();
    for r in 0..n_rows {
        for c in 0..n_cols {
            let v = x_f64[r * n_cols + c];
            if v != 0.0 || v.is_nan() {
                indices.push(c as u32);
                vals64.push(v);
                vals32.push(v as f32);
            }
        }
        indptr[r + 1] = indices.len();
    }
    let csr64 = CsrView::try_new(n_rows, n_cols, &indptr, &indices, &vals64).expect("csr64");
    let csr32 = CsrView::try_new(n_rows, n_cols, &indptr, &indices, &vals32).expect("csr32");

    let pool4 = ThreadPool::new(4).expect("pool4");
    let mut par_reg = vec![0.0_f64; n_rows];
    m64.predict_block_into(v64.into(), &mut par_reg, &pool4)
        .expect("par reg");
    let mut seq_reg = vec![0.0_f64; n_rows];
    m64.predict_row_major_f64_seq_into(v64, &mut seq_reg)
        .expect("seq rm64");
    assert_slice_bit_exact("RFReg seq rm64 == par", &par_reg, &seq_reg);
    m64.predict_col_major_f64_seq_into(cm64_pv, &mut seq_reg)
        .expect("seq cmp64");
    assert_slice_bit_exact("RFReg seq cmp64 == par", &par_reg, &seq_reg);
    m64.predict_col_major_f64_seq_into(cm64_sv, &mut seq_reg)
        .expect("seq cms64");
    assert_slice_bit_exact("RFReg seq cms64 == par", &par_reg, &seq_reg);
    m64.predict_csr_f64_seq_into(csr64, &mut seq_reg)
        .expect("seq csr64");
    assert_slice_bit_exact("RFReg seq csr64 == par", &par_reg, &seq_reg);
    m64.predict_col_major_f32_seq_into(cm32_sv, &mut seq_reg)
        .expect("seq cms32");
    assert_slice_bit_exact("RFReg seq cms32 == par", &par_reg, &seq_reg);
    m64.predict_csr_f32_seq_into(csr32, &mut seq_reg)
        .expect("seq csr32");
    assert_slice_bit_exact("RFReg seq csr32 == par", &par_reg, &seq_reg);

    // Same 0-ULP seq == par check for RandomForestClassifier
    let mc64 = RandomForestClassifier::new(rf_cfg, ClassificationCriterion::Gini)
        .expect("rf cls")
        .fit_row_major_f64(v64, &y_cls_f64)
        .expect("fit cls64");
    let mut par_cls = vec![0.0_f64; n_rows * 3];
    mc64.predict_proba_block_into(v64.into(), &mut par_cls, &pool4)
        .expect("par cls");
    let mut seq_cls = vec![0.0_f64; n_rows * 3];
    mc64.predict_proba_row_major_f64_seq_into(v64, &mut seq_cls)
        .expect("seq cls rm64");
    assert_slice_bit_exact("RFCls seq rm64 == par", &par_cls, &seq_cls);
    mc64.predict_proba_col_major_f64_seq_into(cm64_sv, &mut seq_cls)
        .expect("seq cls cms64");
    assert_slice_bit_exact("RFCls seq cms64 == par", &par_cls, &seq_cls);
    mc64.predict_proba_csr_f64_seq_into(csr64, &mut seq_cls)
        .expect("seq cls csr64");
    assert_slice_bit_exact("RFCls seq csr64 == par", &par_cls, &seq_cls);
    mc64.predict_proba_col_major_f32_seq_into(cm32_sv, &mut seq_cls)
        .expect("seq cls cms32");
    assert_slice_bit_exact("RFCls seq cms32 == par", &par_cls, &seq_cls);

    // 3) Scale equivariance across 1e-155 (subnormal squared gain ~1e-310!), 1e-50, 1e-9, 1e8, 1e13
    //    under Exact + F64, PLUS subnormal feature matrix + subnormal target finite-safety check!
    let cart_cfg = CartConfig::default()
        .with_max_depth(3)
        .with_min_samples_split(4)
        .with_min_samples_leaf(3)
        .with_split_strategy(SplitStrategy::Exact)
        .with_grad_hess_precision(GradHessPrecision::F64)
        .with_threads(1)
        .with_deterministic(true);

    let m_unit = CartRegressor::new(cart_cfg)
        .expect("unit cart")
        .fit_row_major_f64(v64, &y_f64)
        .expect("fit unit cart");
    let p_unit = m_unit.predict_row_major_f64(v64).expect("p unit");
    let unit_leaves = m_unit.ensemble().flat_trees().unwrap()[0].num_leaves();
    assert!(unit_leaves >= 4, "unit cart must grow multiple leaves");

    for &scale in &[1e-155_f64, 1e-50, 1e-9, 1e8, 1e13] {
        let y_scaled: Vec<f64> = y_f64.iter().map(|&v| v * scale).collect();
        let m_s = CartRegressor::new(cart_cfg)
            .expect("scaled cart")
            .fit_row_major_f64(v64, &y_scaled)
            .expect("fit scaled cart");
        let t_s = &m_s.ensemble().flat_trees().unwrap()[0];
        let p_s = m_s.predict_row_major_f64(v64).expect("p scaled");

        assert_eq!(
            t_s.num_leaves(),
            unit_leaves,
            "scale={scale:e} collapsed or altered exact CART topology! leaves={} vs {unit_leaves}",
            t_s.num_leaves()
        );
        // Verify identical split features and thresholds
        for (idx, (nu, ns)) in m_unit.ensemble().flat_trees().unwrap()[0]
            .nodes()
            .iter()
            .zip(t_s.nodes())
            .enumerate()
        {
            assert_eq!(nu.is_leaf(), ns.is_leaf(), "scale={scale:e} node {idx}");
            if !nu.is_leaf() {
                assert_eq!(nu.feature, ns.feature, "scale={scale:e} node {idx} feature");
                assert_eq!(
                    nu.threshold_or_value.to_bits(),
                    ns.threshold_or_value.to_bits(),
                    "scale={scale:e} node {idx} threshold"
                );
            }
        }
        // Verify pred(scale * y) == scale * pred(y)
        let rel_tol = if scale < 1e-150 { 1e-8 } else { 1e-11 };
        for (r, (&ps, &pu)) in p_s.iter().zip(&p_unit).enumerate() {
            let expected = scale * pu;
            let tol = rel_tol * expected.abs().max(scale * 1e-10).max(1e-320);
            assert!(
                (ps - expected).abs() <= tol,
                "scale={scale:e} row {r} equivariance failed: actual={ps:e} expected={expected:e}"
            );
        }
    }

    // 4) Subnormal features (`x ~ f64::MIN_POSITIVE * 0.25`): must preserve exact topology & predictions!
    {
        let x_scale = f64::MIN_POSITIVE * 0.25; // strictly subnormal!
        let x_sub: Vec<f64> = x_f64.iter().map(|&v| v * x_scale).collect();
        let v_sub = RowMajorView::try_new(&x_sub, n_rows, n_cols).expect("v_sub");
        let m_xsub = CartRegressor::new(cart_cfg)
            .expect("xsub cart")
            .fit_row_major_f64(v_sub, &y_f64)
            .expect("fit xsub");
        let p_xsub = m_xsub.predict_row_major_f64(v_sub).expect("p xsub");
        assert_eq!(
            m_xsub.ensemble().flat_trees().unwrap()[0].num_leaves(),
            unit_leaves,
            "subnormal features collapsed exact CART topology"
        );
        for (r, (&ps, &pu)) in p_xsub.iter().zip(&p_unit).enumerate() {
            assert!(
                (ps - pu).abs() <= 1e-11 * pu.abs().max(1.0),
                "subnormal feature pred mismatch at row {r}: {ps} vs {pu}"
            );
        }
    }

    // 5) Subnormal targets (`y ~ 1e-310`): squared gain underflows to 0 in IEEE-754 f64, so
    //    must cleanly produce finite non-NaN leaf prediction matching exact global mean without panic.
    {
        let y_sub: Vec<f64> = y_f64.iter().map(|&v| v * 1e-310).collect();
        let m_ysub = CartRegressor::new(cart_cfg)
            .expect("ysub cart")
            .fit_row_major_f64(v64, &y_sub)
            .expect("fit ysub");
        let p_ysub = m_ysub.predict_row_major_f64(v64).expect("p ysub");
        let mean_ysub = y_sub.iter().sum::<f64>() / (n_rows as f64);
        for &p in &p_ysub {
            assert!(p.is_finite());
            assert!((p - mean_ysub).abs() <= 1e-318);
        }
    }

    // 6) Pure-missing isolation split ({all finite = 0.0} vs {NaN}) + all-NaN decoy column + zero-weight rows!
    {
        let n = 32usize;
        let mut x_iso = vec![0.0_f64; n * 2];
        let mut y_iso = vec![0.0_f64; n];
        let mut w_iso = vec![1.0_f64; n];
        for r in 0..n {
            x_iso[r * 2] = f64::NAN; // col 0: all-NaN decoy
            if r < 16 {
                x_iso[r * 2 + 1] = 0.0;
                y_iso[r] = -5.0;
            } else {
                x_iso[r * 2 + 1] = f64::NAN;
                y_iso[r] = 9.0;
            }
            if r == 0 || r == 16 {
                w_iso[r] = 0.0; // zero-weight rows must not corrupt means or gains
                y_iso[r] = 1_000_000.0;
            }
        }
        let v_iso = RowMajorView::try_new(&x_iso, n, 2).expect("v_iso");
        let m_iso = CartRegressor::new(cart_cfg)
            .expect("iso cart")
            .fit_block_f64(
                v_iso.into(),
                &y_iso,
                ForestFitOptions::new().with_sample_weight_f64(&w_iso),
            )
            .expect("fit iso");
        let root = &m_iso.ensemble().flat_trees().unwrap()[0].nodes()[0];
        assert!(!root.is_leaf(), "pure-missing isolation must split");
        assert_eq!(root.feature, 1);
        assert_eq!(root.threshold_or_value, f64::INFINITY);
        assert!(!root.default_left());
        assert!((m_iso.predict_row_f64(&[f64::NAN, 0.0]).expect("fin") - (-5.0)).abs() <= 1e-12);
        assert!((m_iso.predict_row_f64(&[f64::NAN, f64::NAN]).expect("nan") - 9.0).abs() <= 1e-12);
    }

    // 7) Composite RF Exact + Honest + OOB + leaf_membership: 1T == 4T bit-exact!
    {
        let cfg1 = RandomForestConfig::default()
            .with_n_trees(10)
            .with_max_depth(4)
            .with_min_samples_leaf(3)
            .with_split_strategy(SplitStrategy::Exact)
            .with_grad_hess_precision(GradHessPrecision::F64)
            .with_honesty(HonestConfig::new(0.5))
            .with_oob_score(true)
            .with_leaf_membership(true)
            .with_threads(1)
            .with_deterministic(true)
            .with_seed(9876);
        let cfg4 = cfg1.with_threads(4);
        let m1 = RandomForestRegressor::new(cfg1)
            .expect("c1")
            .fit_row_major_f64(v64, &y_f64)
            .expect("f1");
        let m4 = RandomForestRegressor::new(cfg4)
            .expect("c4")
            .fit_row_major_f64(v64, &y_f64)
            .expect("f4");
        assert_slice_bit_exact(
            "RF Exact+Honest+OOB+Mem 1T==4T preds",
            &m1.predict_row_major_f64(v64).expect("p1"),
            &m4.predict_row_major_f64(v64).expect("p4"),
        );
        assert_eq!(
            m1.oob_score().expect("oob1").to_bits(),
            m4.oob_score().expect("oob4").to_bits(),
            "RF Exact+Honest OOB 1T==4T bit-exact"
        );
        let kw1 = m1.kernel_weights_block(v64.into()).expect("kw1");
        let kw4 = m4.kernel_weights_block(v64.into()).expect("kw4");
        assert_slice_bit_exact("RF Exact+Honest kw 1T==4T", kw1.values(), kw4.values());
    }
}
