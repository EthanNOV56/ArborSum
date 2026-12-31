//! End-to-end L1/L2 integration tests for Issue #26: unified small-work sequential crossovers,
//! `cart_one_shot_pool` nesting collapse, outer-Rayon K-fold cross-fitting, and `0`-ULP
//! cross-backend bitwise determinism (`1T == Native 4T == Native 16T == Rayon 4T == Rayon 16T`).
#![forbid(unsafe_code)]

use arborsum::prelude::*;
use arborsum_core::rng::Xoshiro256PlusPlus;

fn make_regression_data(n_rows: usize, n_cols: usize, seed: u64) -> (Vec<f32>, Vec<f32>) {
    let mut rng = Xoshiro256PlusPlus::from_seed(seed);
    let mut x = vec![0.0_f32; n_rows * n_cols];
    let mut y = vec![0.0_f32; n_rows];
    for r in 0..n_rows {
        let mut acc = 0.0_f64;
        for c in 0..n_cols {
            let v = ((rng.next_f64() - 0.5) * 4.0) as f32;
            x[r * n_cols + c] = if (r + c) % 29 == 0 { f32::NAN } else { v };
            if (r + c) % 29 != 0 {
                acc += ((c as f64 + 1.0) * 0.35) * f64::from(v);
            }
        }
        y[r] = (acc + 0.1 * ((r % 7) as f64 - 3.0)) as f32;
    }
    (x, y)
}

fn make_multiclass_data(
    n_rows: usize,
    n_cols: usize,
    n_classes: usize,
    seed: u64,
) -> (Vec<f32>, Vec<f32>) {
    let mut rng = Xoshiro256PlusPlus::from_seed(seed);
    let mut x = vec![0.0_f32; n_rows * n_cols];
    let mut y = vec![0.0_f32; n_rows];
    for r in 0..n_rows {
        let mut score = 0.0_f64;
        for c in 0..n_cols {
            let v = ((rng.next_f64() - 0.5) * 3.0) as f32;
            x[r * n_cols + c] = v;
            score += ((c % 3) as f64 + 0.5) * f64::from(v);
        }
        let cls = ((score.abs() * 2.0) as usize + r) % n_classes;
        y[r] = cls as f32;
    }
    (x, y)
}

fn assert_bits_eq(a: &[f64], b: &[f64], label: &str) {
    assert_eq!(a.len(), b.len(), "{label}: length mismatch");
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{label}: 0-ULP mismatch at idx {i}: {x} vs {y}"
        );
    }
}

#[test]
fn unified_small_work_crossovers_match_seq_and_parallel_zero_ulp() {
    let n_rows = 128usize;
    let n_cols = 6usize;
    let (x, y) = make_regression_data(n_rows, n_cols, 0x26_0101);
    let view = RowBlockView::from(RowMajorView::try_new(&x, n_rows, n_cols).unwrap());
    let small_view =
        RowBlockView::from(RowMajorView::try_new(&x[..8 * n_cols], 8, n_cols).unwrap());
    let pool4 = ThreadPool::new(4).unwrap();

    // 1. GBDT small batch prediction crossover.
    let gbdt_cfg = BoostingConfig::l2()
        .with_n_estimators(16)
        .with_learning_rate(0.1)
        .with_leaf_wise(8, Some(4))
        .with_min_child_samples(4)
        .with_threads(4)
        .with_deterministic(true);
    let gbdt = GbdtBooster::new(gbdt_cfg)
        .unwrap()
        .fit_block(view, &y)
        .unwrap();
    assert!(
        !gbdt
            .ensemble()
            .would_parallelize_predict(8, 0..gbdt.num_trees())
    );
    let gbdt_conv = gbdt.predict_block(small_view).unwrap();
    let mut gbdt_seq = vec![0.0_f64; 8];
    gbdt.predict_block_seq_into(small_view, false, &mut gbdt_seq)
        .unwrap();
    let mut gbdt_par = vec![0.0_f64; 8];
    gbdt.predict_block_into(small_view, &mut gbdt_par, &pool4)
        .unwrap();
    assert_bits_eq(&gbdt_conv, &gbdt_seq, "gbdt small conv vs seq");
    assert_bits_eq(&gbdt_conv, &gbdt_par, "gbdt small conv vs par");

    // 2. RandomForestRegressor + RandomForestClassifier (K=2 and K=4) + IsolationForest.
    let rf_reg = RandomForestRegressor::new(
        RandomForestConfig::default()
            .with_n_trees(16)
            .with_max_depth(5)
            .with_threads(4)
            .with_seed(11),
    )
    .unwrap()
    .fit_block(view, &y, ForestFitOptions::default())
    .unwrap();
    let rf_conv = rf_reg.predict_block(small_view).unwrap();
    let mut rf_seq = vec![0.0_f64; 8];
    rf_reg
        .predict_block_seq_into(small_view, &mut rf_seq)
        .unwrap();
    assert_bits_eq(&rf_conv, &rf_seq, "rf_reg small conv vs seq");

    for n_classes in [2usize, 4usize] {
        let (xc, yc) =
            make_multiclass_data(n_rows, n_cols, n_classes, 0x26_0202 + n_classes as u64);
        let vc = RowBlockView::from(RowMajorView::try_new(&xc, n_rows, n_cols).unwrap());
        let sc = RowBlockView::from(RowMajorView::try_new(&xc[..8 * n_cols], 8, n_cols).unwrap());
        let rf_clf = RandomForestClassifier::new(
            RandomForestConfig::default()
                .with_n_trees(12)
                .with_max_depth(4)
                .with_threads(4)
                .with_seed(19),
            ClassificationCriterion::Gini,
        )
        .unwrap()
        .fit_block(vc, &yc, ForestFitOptions::default())
        .unwrap();
        let conv = rf_clf.predict_proba_block(sc).unwrap();
        let mut seq = vec![0.0_f64; 8 * n_classes];
        rf_clf.predict_proba_block_seq_into(sc, &mut seq).unwrap();
        let mut par = vec![0.0_f64; 8 * n_classes];
        rf_clf
            .predict_proba_block_into(sc, &mut par, &pool4)
            .unwrap();
        assert_bits_eq(&conv, &seq, "rf_clf small conv vs seq");
        assert_bits_eq(&conv, &par, "rf_clf small conv vs par");
    }

    let iso = IsolationForest::new(
        IsolationForestConfig::default()
            .with_n_trees(16)
            .with_max_samples(SubsampleSpec::Count(64))
            .with_threads(4)
            .with_seed(7),
    )
    .unwrap()
    .fit_block(view)
    .unwrap();
    let iso_conv = iso.anomaly_score_block(small_view).unwrap();
    let mut iso_seq = vec![0.0_f64; 8];
    iso.anomaly_score_block_seq_into(small_view, &mut iso_seq)
        .unwrap();
    assert_bits_eq(&iso_conv, &iso_seq, "iso small conv vs seq");

    // 3. TreeSHAP (`Linear`, `PathDependent`, `interactions`) & `InterventionalTreeShapExplainer`.
    for algo in [TreeShapAlgorithm::Linear, TreeShapAlgorithm::PathDependent] {
        let exp = TreeShapExplainer::new(
            gbdt.ensemble(),
            TreeShapConfig::default()
                .with_algorithm(algo)
                .with_threads(4),
        )
        .unwrap();
        assert!(!exp.would_parallelize(1));
        assert!(!exp.would_parallelize(8));
        let conv = exp.explain_block(small_view).unwrap();
        let mut seq = vec![0.0_f64; 8 * (n_cols + 1)];
        exp.explain_block_seq_into(small_view, &mut seq).unwrap();
        let mut par = vec![0.0_f64; 8 * (n_cols + 1)];
        exp.explain_block_into(small_view, &mut par, &pool4)
            .unwrap();
        assert_bits_eq(&conv, &seq, "treeshaP small conv vs seq");
        assert_bits_eq(&conv, &par, "treeshaP small conv vs par");
    }

    let exp_lin =
        TreeShapExplainer::new(gbdt.ensemble(), TreeShapConfig::default().with_threads(4)).unwrap();
    let inter_conv = exp_lin.explain_interactions_block(small_view).unwrap();
    let mut inter_seq = vec![0.0_f64; 8 * (n_cols * n_cols + 1)];
    exp_lin
        .explain_interactions_block_seq_into(small_view, &mut inter_seq)
        .unwrap();
    assert_bits_eq(
        &inter_conv,
        &inter_seq,
        "shap interactions small conv vs seq",
    );

    let bg = RowBlockView::from(RowMajorView::try_new(&x[..32 * n_cols], 32, n_cols).unwrap());
    let inter_exp = InterventionalTreeShapExplainer::new(
        gbdt.ensemble(),
        bg,
        ParallelismConfig::new().with_threads(4),
    )
    .unwrap();
    assert!(!inter_exp.would_parallelize(1));
    let i_conv = inter_exp.explain_block(small_view).unwrap();
    let mut i_seq = vec![0.0_f64; 8 * (n_cols + 1)];
    inter_exp
        .explain_block_seq_into(small_view, &mut i_seq)
        .unwrap();
    let mut i_par = vec![0.0_f64; 8 * (n_cols + 1)];
    inter_exp
        .explain_block_into(small_view, &mut i_par, &pool4)
        .unwrap();
    assert_bits_eq(&i_conv, &i_seq, "interventional small conv vs seq");
    assert_bits_eq(&i_conv, &i_par, "interventional small conv vs par");
}

#[cfg(feature = "rayon")]
mod rayon_e2e {
    use super::*;
    use rayon::prelude::*;

    struct MeanVarSplitRule;
    impl ExactSplitRule<Vec<f64>> for MeanVarSplitRule {
        type Scratch = ();
        type Error = core::convert::Infallible;

        fn make_scratch(
            &self,
            _max_node_samples: usize,
        ) -> core::result::Result<Self::Scratch, Self::Error> {
            Ok(())
        }

        fn score_feature_with_ctx(
            &self,
            node: &NodeSplitContext<'_>,
            feature: &SortedNumericalFeature<'_>,
            targets: &Vec<f64>,
            _scratch: &mut Self::Scratch,
        ) -> core::result::Result<Option<NumericalSplitChoice>, Self::Error> {
            let min_leaf = node.min_samples_leaf as usize;
            let n_fin = feature.finite_local_order.len();
            if n_fin < 2 * min_leaf {
                return Ok(None);
            }
            let total_sum: f64 = feature
                .finite_local_order
                .iter()
                .map(|&lp| targets[node.structure_rows[lp as usize] as usize])
                .sum();
            let mut left_sum = 0.0_f64;
            let mut cur_pos = 0usize;
            let mut best: Option<NumericalSplitChoice> = None;
            for &cut_end_u32 in feature.distinct_cut_ends {
                let cut_end = cut_end_u32 as usize;
                while cur_pos < cut_end {
                    let lp = feature.finite_local_order[cur_pos] as usize;
                    left_sum += targets[node.structure_rows[lp] as usize];
                    cur_pos += 1;
                }
                let right_n = n_fin - cut_end;
                if cut_end < min_leaf || right_n < min_leaf {
                    continue;
                }
                let right_sum = total_sum - left_sum;
                let score = (left_sum * left_sum) / (cut_end as f64)
                    + (right_sum * right_sum) / (right_n as f64);
                let cand = NumericalSplitChoice {
                    finite_left_len: cut_end_u32,
                    missing_left: if feature.missing_local_positions.is_empty() {
                        None
                    } else {
                        Some(true)
                    },
                    score,
                };
                if best.as_ref().is_none_or(|b| cand.score > b.score) {
                    best = Some(cand);
                }
            }
            Ok(best)
        }
    }

    struct MeanHistSplitRule;
    impl HistogramSplitRule<()> for MeanHistSplitRule {
        type Scratch = ();
        type Error = core::convert::Infallible;

        fn make_scratch(
            &self,
            _max_bins: usize,
        ) -> core::result::Result<Self::Scratch, Self::Error> {
            Ok(())
        }

        fn score_histogram(
            &self,
            node: &HistogramNodeContext<'_>,
            hist: &FeatureHistogramView<'_>,
            _user_ctx: &(),
            _cat_bitset_out: &mut [u64],
            _scratch: &mut Self::Scratch,
        ) -> core::result::Result<Option<HistogramSplitChoice>, Self::Error> {
            let nb = hist.meta.num_non_missing_bins() as usize;
            if nb < 2 {
                return Ok(None);
            }
            let min_leaf = node.min_samples_leaf as usize;
            let total_g = node.sum_grad;
            let total_h = node.sum_hess;
            let total_c: usize = hist.counts[..nb].iter().map(|&c| c as usize).sum();
            let mut lg = 0.0_f64;
            let mut lh = 0.0_f64;
            let mut lc = 0usize;
            let mut best: Option<HistogramSplitChoice> = None;
            for b in 0..nb - 1 {
                let bin = hist.bins[b];
                lg += bin.sum_grad;
                lh += bin.sum_hess;
                lc += hist.counts[b] as usize;
                let rc = total_c.saturating_sub(lc);
                let rh = total_h - lh;
                if lc < min_leaf || rc < min_leaf || lh <= 0.0 || rh <= 0.0 {
                    continue;
                }
                let rg = total_g - lg;
                let score = (lg * lg) / lh + (rg * rg) / rh;
                if best.as_ref().is_none_or(|cur| score > cur.score) {
                    best = Some(HistogramSplitChoice {
                        kind: HistogramSplitKind::Numerical {
                            threshold_bin: b as u16,
                        },
                        default_left: if hist.meta.has_missing {
                            Some(true)
                        } else {
                            None
                        },
                        score,
                    });
                }
            }
            Ok(best)
        }
    }

    #[test]
    fn outer_rayon_par_iter_folds_gbdt_cart_rf_shap_zero_ulp_vs_1t() {
        let n_rows = 192usize;
        let n_cols = 6usize;
        let (x, y) = make_regression_data(n_rows, n_cols, 0x26_0303);
        let (xc, yc) = make_multiclass_data(n_rows, n_cols, 3, 0x26_0404);
        let view = RowBlockView::from(RowMajorView::try_new(&x, n_rows, n_cols).unwrap());
        let view_c = RowBlockView::from(RowMajorView::try_new(&xc, n_rows, n_cols).unwrap());

        // Reference 1T outputs.
        let gbdt_1t = GbdtBooster::new(
            BoostingConfig::l2()
                .with_n_estimators(12)
                .with_learning_rate(0.1)
                .with_leaf_wise(8, Some(4))
                .with_min_child_samples(4)
                .with_threads(1)
                .with_deterministic(true),
        )
        .unwrap()
        .fit_block(view, &y)
        .unwrap();
        let gbdt_ref_pred = gbdt_1t.predict_block(view).unwrap();
        let shap_ref = TreeShapExplainer::new(
            gbdt_1t.ensemble(),
            TreeShapConfig::default().with_threads(1),
        )
        .unwrap()
        .explain_block(view)
        .unwrap();

        let cart_1t = CartRegressor::new(
            CartConfig::default()
                .with_max_depth(6)
                .with_threads(1)
                .with_seed(55),
        )
        .unwrap()
        .fit_block(view, &y, ForestFitOptions::default())
        .unwrap();
        let cart_ref_pred = cart_1t.predict_block(view).unwrap();

        let rf_1t = RandomForestClassifier::new(
            RandomForestConfig::default()
                .with_n_trees(10)
                .with_max_depth(4)
                .with_threads(1)
                .with_seed(77),
            ClassificationCriterion::Gini,
        )
        .unwrap()
        .fit_block(view_c, &yc, ForestFitOptions::default())
        .unwrap();
        let rf_ref_proba = rf_1t.predict_proba_block(view_c).unwrap();

        // Run 12 outer-Rayon folds with automatic `num_threads: None` (tests nesting collapse
        // across GBDT, CART `cart_one_shot_pool`, RFClassifier, and TreeSHAP!).
        (0..12usize).into_par_iter().for_each(|_| {
            assert!(arborsum_core::in_outer_rayon_worker());

            let gbdt = GbdtBooster::new(
                BoostingConfig::l2()
                    .with_n_estimators(12)
                    .with_learning_rate(0.1)
                    .with_leaf_wise(8, Some(4))
                    .with_min_child_samples(4)
                    .with_deterministic(true),
            )
            .unwrap()
            .fit_block(view, &y)
            .unwrap();
            let pred = gbdt.predict_block(view).unwrap();
            assert_bits_eq(&pred, &gbdt_ref_pred, "outer-rayon gbdt vs 1T");

            let shap = TreeShapExplainer::from_ensemble(gbdt.ensemble())
                .unwrap()
                .explain_block(view)
                .unwrap();
            assert_bits_eq(&shap, &shap_ref, "outer-rayon shap vs 1T");

            // Exercises `cart_one_shot_pool` nesting-guard fix!
            let cart = CartRegressor::new(CartConfig::default().with_max_depth(6).with_seed(55))
                .unwrap()
                .fit_block(view, &y, ForestFitOptions::default())
                .unwrap();
            let cpred = cart.predict_block(view).unwrap();
            assert_bits_eq(&cpred, &cart_ref_pred, "outer-rayon cart vs 1T");

            let rf = RandomForestClassifier::new(
                RandomForestConfig::default()
                    .with_n_trees(10)
                    .with_max_depth(4)
                    .with_seed(77),
                ClassificationCriterion::Gini,
            )
            .unwrap()
            .fit_block(view_c, &yc, ForestFitOptions::default())
            .unwrap();
            let proba = rf.predict_proba_block(view_c).unwrap();
            assert_bits_eq(&proba, &rf_ref_proba, "outer-rayon rf_clf vs 1T");
        });
    }

    #[test]
    fn end_to_end_zero_ulp_determinism_1t_native_and_rayon() {
        let n_rows = 256usize;
        let n_cols = 8usize;
        let (x, y) = make_regression_data(n_rows, n_cols, 0x26_0505);
        let (xc, yc) = make_multiclass_data(n_rows, n_cols, 4, 0x26_0606);
        let y_f64: Vec<f64> = y.iter().map(|&v| f64::from(v)).collect();
        let view = RowBlockView::from(RowMajorView::try_new(&x, n_rows, n_cols).unwrap());
        let view_c = RowBlockView::from(RowMajorView::try_new(&xc, n_rows, n_cols).unwrap());

        let pools = [
            ("1T", ThreadPool::new(1).unwrap()),
            ("Native4T", ThreadPool::new(4).unwrap()),
            ("Native16T", ThreadPool::new(16).unwrap()),
            ("Rayon4T", ThreadPool::rayon(4).unwrap()),
            ("Rayon16T", ThreadPool::rayon(16).unwrap()),
        ];

        // 1. GBDT: LeafWise scalar L2, Oblivious scalar L2, LeafWise VectorLeaf Softmax (K=4),
        //    Oblivious VectorLeaf MultiQuantile (K=3).
        let gbdt_lw_cfg = BoostingConfig::l2()
            .with_n_estimators(14)
            .with_learning_rate(0.1)
            .with_leaf_wise(8, Some(4))
            .with_min_child_samples(4)
            .with_deterministic(true);
        let gbdt_ob_cfg = BoostingConfig::l2()
            .with_n_estimators(14)
            .with_learning_rate(0.1)
            .with_oblivious(4)
            .with_min_child_samples(4)
            .with_deterministic(true);
        let gbdt_vl_sm_cfg = BoostingConfig::multiclass(4)
            .with_n_estimators(10)
            .with_learning_rate(0.1)
            .with_leaf_wise(8, Some(4))
            .with_multi_output_strategy(MultiOutputStrategy::VectorLeaf)
            .with_min_child_samples(4)
            .with_deterministic(true);
        let gbdt_vl_mq_cfg = BoostingConfig::multi_quantile(vec![0.1, 0.5, 0.9])
            .with_n_estimators(10)
            .with_learning_rate(0.1)
            .with_oblivious(4)
            .with_multi_output_strategy(MultiOutputStrategy::VectorLeaf)
            .with_min_child_samples(4)
            .with_deterministic(true);

        let ref_lw = GbdtBooster::new(gbdt_lw_cfg.clone())
            .unwrap()
            .fit_block_with_pool(view, &y, FitOptions::default(), &pools[0].1)
            .unwrap();
        let ref_lw_pred = ref_lw
            .ensemble()
            .predict_block(view, false, &pools[0].1)
            .unwrap();

        let ref_ob = GbdtBooster::new(gbdt_ob_cfg.clone())
            .unwrap()
            .fit_block_with_pool(view, &y, FitOptions::default(), &pools[0].1)
            .unwrap();
        let ref_ob_pred = ref_ob
            .ensemble()
            .predict_block(view, false, &pools[0].1)
            .unwrap();

        let ref_sm = GbdtBooster::new(gbdt_vl_sm_cfg.clone())
            .unwrap()
            .fit_block_with_pool(view_c, &yc, FitOptions::default(), &pools[0].1)
            .unwrap();
        let ref_sm_pred = ref_sm
            .ensemble()
            .predict_block(view_c, false, &pools[0].1)
            .unwrap();

        let ref_mq = GbdtBooster::new(gbdt_vl_mq_cfg.clone())
            .unwrap()
            .fit_block_with_pool(view, &y, FitOptions::default(), &pools[0].1)
            .unwrap();
        let ref_mq_pred = ref_mq
            .ensemble()
            .predict_block(view, false, &pools[0].1)
            .unwrap();

        // 2. Forests: RandomForestRegressor, RandomForestClassifier (K=4), ExactCustomForest,
        //    HistogramCustomForest, IsolationForest.
        let rf_reg_trainer = RandomForestRegressor::new(
            RandomForestConfig::default()
                .with_n_trees(16)
                .with_max_depth(5)
                .with_seed(101),
        )
        .unwrap();
        let ref_rfr = rf_reg_trainer
            .fit_block_with_pool(view, &y, ForestFitOptions::default(), &pools[0].1)
            .unwrap();
        let mut ref_rfr_pred = vec![0.0_f64; n_rows];
        ref_rfr
            .predict_block_into(view, &mut ref_rfr_pred, &pools[0].1)
            .unwrap();

        let rf_clf_trainer = RandomForestClassifier::new(
            RandomForestConfig::default()
                .with_n_trees(16)
                .with_max_depth(5)
                .with_seed(102),
            ClassificationCriterion::Gini,
        )
        .unwrap();
        let ref_rfc = rf_clf_trainer
            .fit_block_with_pool(view_c, &yc, ForestFitOptions::default(), &pools[0].1)
            .unwrap();
        let mut ref_rfc_pred = vec![0.0_f64; n_rows * 4];
        ref_rfc
            .predict_proba_block_into(view_c, &mut ref_rfc_pred, &pools[0].1)
            .unwrap();

        let all_rows: Vec<u32> = (0..n_rows as u32).collect();
        let splits: Vec<TreeSampleSplit<'_>> = (0..8)
            .map(|_| TreeSampleSplit::InBag { rows: &all_rows })
            .collect();
        let exact_builder = ExactCustomForestBuilder::new(8)
            .with_max_depth(4)
            .with_min_samples_leaf(4)
            .with_seed(103);
        let ref_exact = exact_builder
            .fit_block_with_ctx_and_pool(
                view,
                &splits,
                &MeanVarSplitRule,
                &y_f64,
                None,
                Some(&y_f64),
                &pools[0].1,
            )
            .unwrap();
        let mut ref_exact_pred = vec![0.0_f64; n_rows];
        ref_exact
            .predict_block_into(view, &mut ref_exact_pred, &pools[0].1)
            .unwrap();

        let hist_builder = HistogramCustomForestBuilder::new(8)
            .with_max_depth(4)
            .with_min_samples_leaf(4)
            .with_seed(104);
        let ref_hist = hist_builder
            .fit_block_with_pool(
                view,
                &MeanHistSplitRule,
                &IdentityRelabeler,
                &(),
                ForestFitOptions::default(),
                Some(&y_f64),
                &pools[0].1,
            )
            .unwrap();
        let mut ref_hist_pred = vec![0.0_f64; n_rows];
        ref_hist
            .predict_block_into(view, &mut ref_hist_pred, &pools[0].1)
            .unwrap();

        let iso_trainer = IsolationForest::new(
            IsolationForestConfig::default()
                .with_n_trees(16)
                .with_max_samples(SubsampleSpec::Count(128))
                .with_seed(105),
        )
        .unwrap();
        let ref_iso = iso_trainer.fit_block_with_pool(view, &pools[0].1).unwrap();
        let mut ref_iso_pred = vec![0.0_f64; n_rows];
        ref_iso
            .anomaly_score_block_into(view, &mut ref_iso_pred, &pools[0].1)
            .unwrap();

        // 3. TreeSHAP (Linear, PathDependent, Interactions, BackgroundCover) & Interventional.
        let bg = RowBlockView::from(RowMajorView::try_new(&x[..64 * n_cols], 64, n_cols).unwrap());
        let exp_lin = TreeShapExplainer::new(
            ref_lw.ensemble(),
            TreeShapConfig::default().with_algorithm(TreeShapAlgorithm::Linear),
        )
        .unwrap();
        let exp_pd = TreeShapExplainer::new(
            ref_lw.ensemble(),
            TreeShapConfig::default().with_algorithm(TreeShapAlgorithm::PathDependent),
        )
        .unwrap();
        let exp_cov = TreeShapExplainer::from_background_cover(
            ref_lw.ensemble(),
            bg,
            TreeShapConfig::default(),
            &pools[0].1,
        )
        .unwrap();
        let exp_int = InterventionalTreeShapExplainer::new(
            ref_lw.ensemble(),
            bg,
            ParallelismConfig::new().with_threads(1),
        )
        .unwrap();

        let mut ref_shap_lin = vec![0.0_f64; n_rows * (n_cols + 1)];
        exp_lin
            .explain_block_into(view, &mut ref_shap_lin, &pools[0].1)
            .unwrap();
        let mut ref_shap_pd = vec![0.0_f64; n_rows * (n_cols + 1)];
        exp_pd
            .explain_block_into(view, &mut ref_shap_pd, &pools[0].1)
            .unwrap();
        let mut ref_shap_cov = vec![0.0_f64; n_rows * (n_cols + 1)];
        exp_cov
            .explain_block_into(view, &mut ref_shap_cov, &pools[0].1)
            .unwrap();
        let mut ref_shap_inter = vec![0.0_f64; n_rows * (n_cols * n_cols + 1)];
        exp_lin
            .explain_interactions_block_into(view, &mut ref_shap_inter, &pools[0].1)
            .unwrap();
        let mut ref_shap_interv = vec![0.0_f64; n_rows * (n_cols + 1)];
        exp_int
            .explain_block_into(view, &mut ref_shap_interv, &pools[0].1)
            .unwrap();

        for (name, pool) in &pools[1..] {
            let m_lw = GbdtBooster::new(gbdt_lw_cfg.clone())
                .unwrap()
                .fit_block_with_pool(view, &y, FitOptions::default(), pool)
                .unwrap();
            assert_bits_eq(
                &m_lw.ensemble().predict_block(view, false, pool).unwrap(),
                &ref_lw_pred,
                &format!("gbdt_lw {name}"),
            );

            let m_ob = GbdtBooster::new(gbdt_ob_cfg.clone())
                .unwrap()
                .fit_block_with_pool(view, &y, FitOptions::default(), pool)
                .unwrap();
            assert_bits_eq(
                &m_ob.ensemble().predict_block(view, false, pool).unwrap(),
                &ref_ob_pred,
                &format!("gbdt_ob {name}"),
            );

            let m_sm = GbdtBooster::new(gbdt_vl_sm_cfg.clone())
                .unwrap()
                .fit_block_with_pool(view_c, &yc, FitOptions::default(), pool)
                .unwrap();
            assert_bits_eq(
                &m_sm.ensemble().predict_block(view_c, false, pool).unwrap(),
                &ref_sm_pred,
                &format!("gbdt_vl_sm {name}"),
            );

            let m_mq = GbdtBooster::new(gbdt_vl_mq_cfg.clone())
                .unwrap()
                .fit_block_with_pool(view, &y, FitOptions::default(), pool)
                .unwrap();
            assert_bits_eq(
                &m_mq.ensemble().predict_block(view, false, pool).unwrap(),
                &ref_mq_pred,
                &format!("gbdt_vl_mq {name}"),
            );

            let rfr = rf_reg_trainer
                .fit_block_with_pool(view, &y, ForestFitOptions::default(), pool)
                .unwrap();
            let mut rfr_pred = vec![0.0_f64; n_rows];
            rfr.predict_block_into(view, &mut rfr_pred, pool).unwrap();
            assert_bits_eq(&rfr_pred, &ref_rfr_pred, &format!("rf_reg {name}"));

            let rfc = rf_clf_trainer
                .fit_block_with_pool(view_c, &yc, ForestFitOptions::default(), pool)
                .unwrap();
            let mut rfc_pred = vec![0.0_f64; n_rows * 4];
            rfc.predict_proba_block_into(view_c, &mut rfc_pred, pool)
                .unwrap();
            assert_bits_eq(&rfc_pred, &ref_rfc_pred, &format!("rf_clf {name}"));

            let exact = exact_builder
                .fit_block_with_ctx_and_pool(
                    view,
                    &splits,
                    &MeanVarSplitRule,
                    &y_f64,
                    None,
                    Some(&y_f64),
                    pool,
                )
                .unwrap();
            let mut exact_pred = vec![0.0_f64; n_rows];
            exact
                .predict_block_into(view, &mut exact_pred, pool)
                .unwrap();
            assert_bits_eq(
                &exact_pred,
                &ref_exact_pred,
                &format!("exact_custom {name}"),
            );

            let hist = hist_builder
                .fit_block_with_pool(
                    view,
                    &MeanHistSplitRule,
                    &IdentityRelabeler,
                    &(),
                    ForestFitOptions::default(),
                    Some(&y_f64),
                    pool,
                )
                .unwrap();
            let mut hist_pred = vec![0.0_f64; n_rows];
            hist.predict_block_into(view, &mut hist_pred, pool).unwrap();
            assert_bits_eq(&hist_pred, &ref_hist_pred, &format!("hist_custom {name}"));

            let iso = iso_trainer.fit_block_with_pool(view, pool).unwrap();
            let mut iso_pred = vec![0.0_f64; n_rows];
            iso.anomaly_score_block_into(view, &mut iso_pred, pool)
                .unwrap();
            assert_bits_eq(&iso_pred, &ref_iso_pred, &format!("iso {name}"));

            let mut out_lin = vec![0.0_f64; n_rows * (n_cols + 1)];
            exp_lin
                .explain_block_into(view, &mut out_lin, pool)
                .unwrap();
            assert_bits_eq(&out_lin, &ref_shap_lin, &format!("shap_lin {name}"));

            let mut out_pd = vec![0.0_f64; n_rows * (n_cols + 1)];
            exp_pd.explain_block_into(view, &mut out_pd, pool).unwrap();
            assert_bits_eq(&out_pd, &ref_shap_pd, &format!("shap_pd {name}"));

            let cov_p = TreeShapExplainer::from_background_cover(
                ref_lw.ensemble(),
                bg,
                TreeShapConfig::default(),
                pool,
            )
            .unwrap();
            let mut out_cov = vec![0.0_f64; n_rows * (n_cols + 1)];
            cov_p.explain_block_into(view, &mut out_cov, pool).unwrap();
            assert_bits_eq(&out_cov, &ref_shap_cov, &format!("shap_cov {name}"));

            let mut out_inter = vec![0.0_f64; n_rows * (n_cols * n_cols + 1)];
            exp_lin
                .explain_interactions_block_into(view, &mut out_inter, pool)
                .unwrap();
            assert_bits_eq(&out_inter, &ref_shap_inter, &format!("shap_inter {name}"));

            let mut out_interv = vec![0.0_f64; n_rows * (n_cols + 1)];
            exp_int
                .explain_block_into(view, &mut out_interv, pool)
                .unwrap();
            assert_bits_eq(
                &out_interv,
                &ref_shap_interv,
                &format!("shap_interv {name}"),
            );
        }
    }
}
