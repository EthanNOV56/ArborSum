//! Integration test (`M7-T10`) verifying strictly zero heap allocations inside
//! `ForestBuilderWorkspace` (CART, Random Forest, ExtraTrees across numerical, categorical,
//! multiclass `K = 4`, EFB bundles, and both dual-path `mtry` regimes), `IsolationBuilderWorkspace`,
//! and zero-allocation `*_into` batch inference on 1 thread and 4 threads.

use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::alloc::System;

use arborsum_core::{
    BinningConfig, DeterminismConfig, FloatSlice, GradHessPrecision, QuantizedDataset,
    RowBlockView, RowMajorView, SyntheticDataset, SyntheticSpec, ThreadPool, WorkloadKind,
    WorkloadScale, Xoshiro256PlusPlus,
};
use arborsum_forest::{
    ClassificationCriterion, ExactCustomForestBuilder, ExactCustomForestWorkspace,
    ExactForestWorkspace, ExactSplitRule, FeatureHistogramView, ForestBuilderWorkspace,
    HistogramCustomForestBuilder, HistogramNodeContext, HistogramSplitChoice, HistogramSplitKind,
    HistogramSplitRule, HonestConfig, IdentityLeafMeanEstimator, IdentityRelabeler,
    IsolationBuilderWorkspace, IsolationForest, IsolationForestConfig, KernelWeightsWorkspace,
    MaxFeatures, MultiChannelCustomForestBuilder, MultiChannelCustomForestWorkspace,
    MultiChannelFeatureHistogramView, MultiChannelHistogramNodeContext,
    MultiChannelHistogramSplitRule, MultiChannelNodeRelabeler, NodeSplitContext,
    NumericalSplitChoice, RandomForestClassifier, RandomForestConfig, RandomForestRegressor,
    SortedNumericalFeature, SparseKernelWeights, SubsampleSpec, TreeSampleSplit,
    WeightedTargetsRelabeler,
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

fn assert_zero_alloc<F: FnOnce() -> R, R>(label: &str, f: F) -> R {
    ALLOC_CALLS.store(0, Ordering::SeqCst);
    REALLOC_CALLS.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);
    let res = f();
    TRACKING.store(false, Ordering::SeqCst);
    let allocs = ALLOC_CALLS.load(Ordering::SeqCst);
    let reallocs = REALLOC_CALLS.load(Ordering::SeqCst);
    assert_eq!(
        (allocs, reallocs),
        (0, 0),
        "{label}: expected 0 heap allocations, observed alloc={allocs}, realloc={reallocs}"
    );
    res
}

// M7-T10
#[test]
fn m7_t10_zero_heap_allocations_across_forest_builders_isolation_and_batch_inference() {
    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(4).unwrap();
    // Warm up worker thread TLS state before counting allocations.
    pool4.broadcast(|_tid, _n| {});

    let det = DeterminismConfig {
        seed: 710,
        deterministic: true,
        ..DeterminismConfig::default()
    };
    let binning = BinningConfig::default();

    // 1. DenseRegression dataset (numerical).
    let reg_synth = SyntheticDataset::generate(&SyntheticSpec {
        kind: WorkloadKind::DenseRegression,
        scale: WorkloadScale::Smoke,
        n_rows: 800,
        n_cols: 16,
        seed: 7101,
    })
    .unwrap();
    let reg_view =
        RowMajorView::try_new(&reg_synth.features, reg_synth.n_rows, reg_synth.n_cols).unwrap();
    let (reg_ds, reg_mappers) = QuantizedDataset::from_row_major_f32(
        reg_view,
        &reg_synth.feature_kinds,
        &binning,
        &det,
        &pool4,
    )
    .unwrap();

    // 2. CategoricalRich dataset (numerical + categorical, binary + multiclass K=4).
    let cat_synth = SyntheticDataset::generate(&SyntheticSpec {
        kind: WorkloadKind::CategoricalRich,
        scale: WorkloadScale::Smoke,
        n_rows: 600,
        n_cols: 12,
        seed: 7102,
    })
    .unwrap();
    let cat_view =
        RowMajorView::try_new(&cat_synth.features, cat_synth.n_rows, cat_synth.n_cols).unwrap();
    let (cat_ds, cat_mappers) = QuantizedDataset::from_row_major_f32(
        cat_view,
        &cat_synth.feature_kinds,
        &binning,
        &det,
        &pool4,
    )
    .unwrap();
    let mut rng = Xoshiro256PlusPlus::from_seed(7103);
    let cat_mc_targets: Vec<f32> = (0..cat_synth.n_rows)
        .map(|i| ((i + rng.next_usize_below(4)) % 4) as f32)
        .collect();

    // 3. WideSparseEfb dataset (EFB bundled).
    let efb_synth = SyntheticDataset::generate(&SyntheticSpec {
        kind: WorkloadKind::WideSparseEfb,
        scale: WorkloadScale::Smoke,
        n_rows: 600,
        n_cols: 48,
        seed: 7104,
    })
    .unwrap();
    let efb_view =
        RowMajorView::try_new(&efb_synth.features, efb_synth.n_rows, efb_synth.n_cols).unwrap();
    let (efb_ds, efb_mappers) = QuantizedDataset::from_row_major_f32(
        efb_view,
        &efb_synth.feature_kinds,
        &binning,
        &det,
        &pool4,
    )
    .unwrap();

    // Test every dual-path / model / thread combination with strictly 0 heap allocations:
    // A. RF Regression (mtry=All subtraction path & mtry=Sqrt L1d path) on 1T and 4T.
    for (mf_label, mf) in [
        ("mtry=All", MaxFeatures::All),
        ("mtry=Sqrt", MaxFeatures::Sqrt),
    ] {
        let mut ws = ForestBuilderWorkspace::try_new_regression(
            &reg_ds,
            &reg_mappers,
            &reg_synth.targets,
            None,
            12,
            Some(8),
            2,
            2,
            mf,
            true,
            None,
            710,
            4,
        )
        .unwrap();

        let leaves_1t = assert_zero_alloc(&format!("RF reg {mf_label} 1T"), || {
            ws.build_trees_zero_alloc(&reg_ds, &reg_mappers, &pool1)
                .unwrap()
        });
        let leaves_4t = assert_zero_alloc(&format!("RF reg {mf_label} 4T"), || {
            ws.build_trees_zero_alloc(&reg_ds, &reg_mappers, &pool4)
                .unwrap()
        });
        assert!(leaves_1t > 12);
        assert_eq!(leaves_1t, leaves_4t);
    }

    // B. Standalone CART (1 tree with intra-tree parallel histogram & partitioning) on 1T & 4T.
    {
        let mut ws = ForestBuilderWorkspace::try_new_regression(
            &reg_ds,
            &reg_mappers,
            &reg_synth.targets,
            None,
            1,
            Some(8),
            2,
            2,
            MaxFeatures::All,
            false,
            None,
            710,
            4,
        )
        .unwrap();
        let l1 = assert_zero_alloc("CART reg 1T", || {
            ws.build_trees_zero_alloc(&reg_ds, &reg_mappers, &pool1)
                .unwrap()
        });
        let l4 = assert_zero_alloc("CART reg 4T", || {
            ws.build_trees_zero_alloc(&reg_ds, &reg_mappers, &pool4)
                .unwrap()
        });
        assert!(l1 > 1);
        assert_eq!(l1, l4);
    }

    // C. Categorical Binary & Multiclass (K=4) RF + ExtraTrees on 1T & 4T.
    for (label, targets, criterion, et_splits, mf) in [
        (
            "RF cat binary Gini mtry=All",
            cat_synth.targets.as_slice(),
            ClassificationCriterion::Gini,
            None,
            MaxFeatures::All,
        ),
        (
            "RF cat binary Entropy mtry=Sqrt",
            cat_synth.targets.as_slice(),
            ClassificationCriterion::Entropy,
            None,
            MaxFeatures::Sqrt,
        ),
        (
            "RF cat K=4 Gini mtry=All",
            cat_mc_targets.as_slice(),
            ClassificationCriterion::Gini,
            None,
            MaxFeatures::All,
        ),
        (
            "RF cat K=4 Entropy mtry=Sqrt",
            cat_mc_targets.as_slice(),
            ClassificationCriterion::Entropy,
            None,
            MaxFeatures::Sqrt,
        ),
        (
            "ExtraTrees cat K=4 n_splits=2 mtry=Sqrt",
            cat_mc_targets.as_slice(),
            ClassificationCriterion::Gini,
            Some(2),
            MaxFeatures::Sqrt,
        ),
    ] {
        let mut ws = ForestBuilderWorkspace::try_new_classification(
            &cat_ds,
            &cat_mappers,
            targets,
            None,
            criterion,
            10,
            Some(7),
            2,
            2,
            mf,
            et_splits.is_none(),
            et_splits,
            710,
            4,
        )
        .unwrap();
        let l1 = assert_zero_alloc(&format!("{label} 1T"), || {
            ws.build_trees_zero_alloc(&cat_ds, &cat_mappers, &pool1)
                .unwrap()
        });
        let l4 = assert_zero_alloc(&format!("{label} 4T"), || {
            ws.build_trees_zero_alloc(&cat_ds, &cat_mappers, &pool4)
                .unwrap()
        });
        assert!(l1 >= 10);
        assert_eq!(l1, l4);
    }

    // D. EFB-bundled WideSparseEfb RF on 4T (both All & Sqrt).
    for (mf_label, mf) in [
        ("EFB mtry=All", MaxFeatures::All),
        ("EFB mtry=Sqrt", MaxFeatures::Sqrt),
    ] {
        let mut ws = ForestBuilderWorkspace::try_new_regression(
            &efb_ds,
            &efb_mappers,
            &efb_synth.targets,
            None,
            10,
            Some(7),
            2,
            2,
            mf,
            true,
            None,
            710,
            4,
        )
        .unwrap();
        let leaves = assert_zero_alloc(&format!("RF {mf_label} 4T"), || {
            ws.build_trees_zero_alloc(&efb_ds, &efb_mappers, &pool4)
                .unwrap()
        });
        assert!(leaves >= 10);
    }

    // E. Continuous raw-float IsolationForest builder on 1T & 4T.
    {
        let iso_cfg = IsolationForestConfig::default()
            .with_n_trees(24)
            .with_max_samples(SubsampleSpec::Count(128))
            .with_seed(710);
        let mut iso_ws =
            IsolationBuilderWorkspace::try_new(iso_cfg, reg_synth.n_rows, reg_synth.n_cols, 4)
                .unwrap();
        let l1 = assert_zero_alloc("IsolationForest build 1T", || {
            iso_ws
                .build_trees_zero_alloc(RowBlockView::from(reg_view), &pool1)
                .unwrap()
        });
        let l4 = assert_zero_alloc("IsolationForest build 4T", || {
            iso_ws
                .build_trees_zero_alloc(RowBlockView::from(reg_view), &pool4)
                .unwrap()
        });
        assert!(l1 >= 24);
        assert_eq!(l1, l4);
    }

    // F. Zero-allocation batch inference (`predict_block_into`, `predict_proba_block_into`
    //    for K=2 & K=4, `anomaly_score_block_into`) on 4T.
    {
        let rf_reg = RandomForestRegressor::new(
            RandomForestConfig::default()
                .with_n_trees(16)
                .with_max_depth(6)
                .with_threads(4)
                .with_seed(710),
        )
        .unwrap()
        .fit_row_major_f32(reg_view, &reg_synth.targets)
        .unwrap();
        let mut out_reg = vec![0.0_f64; reg_synth.n_rows];
        assert_zero_alloc("RF reg predict_block_into 4T", || {
            rf_reg
                .predict_block_into(RowBlockView::from(reg_view), &mut out_reg, &pool4)
                .unwrap();
        });

        let rf_bin = RandomForestClassifier::new(
            RandomForestConfig::default()
                .with_n_trees(16)
                .with_max_depth(6)
                .with_threads(4)
                .with_seed(710),
            ClassificationCriterion::Gini,
        )
        .unwrap()
        .fit_quantized(&cat_ds, &cat_mappers, &cat_synth.targets, None)
        .unwrap();
        let mut out_bin = vec![0.0_f64; cat_synth.n_rows * 2];
        assert_zero_alloc("RF K=2 predict_proba_block_into 4T", || {
            rf_bin
                .predict_proba_block_into(RowBlockView::from(cat_view), &mut out_bin, &pool4)
                .unwrap();
        });

        let rf_mc = RandomForestClassifier::new(
            RandomForestConfig::default()
                .with_n_trees(16)
                .with_max_depth(6)
                .with_threads(4)
                .with_seed(710),
            ClassificationCriterion::Gini,
        )
        .unwrap()
        .fit_quantized(&cat_ds, &cat_mappers, &cat_mc_targets, None)
        .unwrap();
        let mut out_mc = vec![0.0_f64; cat_synth.n_rows * 4];
        assert_zero_alloc("RF K=4 predict_proba_block_into 4T", || {
            rf_mc
                .predict_proba_block_into(RowBlockView::from(cat_view), &mut out_mc, &pool4)
                .unwrap();
        });

        let iso = IsolationForest::new(
            IsolationForestConfig::default()
                .with_n_trees(24)
                .with_max_samples(SubsampleSpec::Count(128))
                .with_threads(4)
                .with_seed(710),
        )
        .unwrap()
        .fit_row_major_f32(reg_view)
        .unwrap();
        let mut out_iso = vec![0.0_f64; reg_synth.n_rows];
        assert_zero_alloc("IsolationForest anomaly_score_block_into 4T", || {
            iso.anomaly_score_block_into(RowBlockView::from(reg_view), &mut out_iso, &pool4)
                .unwrap();
        });
        assert_zero_alloc("RF reg predict_block_seq_into", || {
            rf_reg
                .predict_block_seq_into(RowBlockView::from(reg_view), &mut out_reg)
                .unwrap();
        });
        assert_zero_alloc("RF K=2 predict_proba_block_seq_into", || {
            rf_bin
                .predict_proba_block_seq_into(RowBlockView::from(cat_view), &mut out_bin)
                .unwrap();
        });
        assert_zero_alloc("RF K=4 predict_proba_block_seq_into", || {
            rf_mc
                .predict_proba_block_seq_into(RowBlockView::from(cat_view), &mut out_mc)
                .unwrap();
        });
        assert_zero_alloc("IsolationForest anomaly_score_block_seq_into", || {
            iso.anomaly_score_block_seq_into(RowBlockView::from(reg_view), &mut out_iso)
                .unwrap();
        });
    }

    // G. Native `f64` targets & weights (`GradHessPrecision::F64`) + Honesty in
    //    `ForestBuilderWorkspace` (`mtry=All` & `mtry=Sqrt`) on 1T & 4T.
    {
        let y_f64: Vec<f64> = reg_synth.targets.iter().map(|&y| f64::from(y)).collect();
        let w_f64: Vec<f64> = (0..reg_synth.n_rows)
            .map(|i| 1.0 + ((i % 5) as f64) * 0.25)
            .collect();
        for (label, mf, honesty) in [
            ("F64 mtry=All", MaxFeatures::All, None),
            ("F64 mtry=Sqrt", MaxFeatures::Sqrt, None),
            (
                "F64 honest bootstrap",
                MaxFeatures::Sqrt,
                Some(HonestConfig::default()),
            ),
        ] {
            let mut ws = ForestBuilderWorkspace::try_new_regression_f64(
                &reg_ds,
                &reg_mappers,
                FloatSlice::from_f64(&y_f64),
                Some(FloatSlice::from_f64(&w_f64)),
                GradHessPrecision::F64,
                10,
                Some(7),
                2,
                2,
                mf,
                true,
                None,
                honesty,
                710,
                4,
            )
            .unwrap();
            let l1 = assert_zero_alloc(&format!("RF reg {label} 1T"), || {
                ws.build_trees_zero_alloc(&reg_ds, &reg_mappers, &pool1)
                    .unwrap()
            });
            let l4 = assert_zero_alloc(&format!("RF reg {label} 4T"), || {
                ws.build_trees_zero_alloc(&reg_ds, &reg_mappers, &pool4)
                    .unwrap()
            });
            assert!(l1 >= 10);
            assert_eq!(l1, l4);
        }
    }

    // H. `ExactForestWorkspace` (#10) regression, classification, and honest on 1T & 4T.
    {
        let y_f64: Vec<f64> = reg_synth.targets.iter().map(|&y| f64::from(y)).collect();
        for (label, n_trees, mf, honesty) in [
            ("Exact CART reg", 1, MaxFeatures::All, None),
            ("Exact RF reg", 8, MaxFeatures::Sqrt, None),
            (
                "Exact RF honest reg",
                8,
                MaxFeatures::Sqrt,
                Some(HonestConfig::new(0.5)),
            ),
        ] {
            let mut ews = ExactForestWorkspace::try_new_regression(
                RowBlockView::from(reg_view),
                Some(&reg_synth.feature_kinds),
                FloatSlice::from_f64(&y_f64),
                None,
                n_trees,
                Some(6),
                2,
                2,
                mf,
                n_trees > 1,
                honesty,
                710,
                4,
                &pool4,
            )
            .unwrap();
            let l1 = assert_zero_alloc(&format!("{label} 1T"), || {
                ews.build_trees_zero_alloc(&pool1).unwrap()
            });
            let l4 = assert_zero_alloc(&format!("{label} 4T"), || {
                ews.build_trees_zero_alloc(&pool4).unwrap()
            });
            assert!(l1 >= n_trees as usize);
            assert_eq!(l1, l4);
        }

        let mut ews_mc = ExactForestWorkspace::try_new_classification(
            RowBlockView::from(cat_view),
            Some(&cat_synth.feature_kinds),
            FloatSlice::from_f32(&cat_mc_targets),
            None,
            ClassificationCriterion::EntropyLn,
            8,
            Some(6),
            2,
            2,
            MaxFeatures::Sqrt,
            true,
            None,
            false,
            710,
            4,
            &pool4,
        )
        .unwrap();
        let l1 = assert_zero_alloc("Exact RF cat K=4 EntropyLn 1T", || {
            ews_mc.build_trees_zero_alloc(&pool1).unwrap()
        });
        let l4 = assert_zero_alloc("Exact RF cat K=4 EntropyLn 4T", || {
            ews_mc.build_trees_zero_alloc(&pool4).unwrap()
        });
        assert!(l1 >= 8);
        assert_eq!(l1, l4);
    }

    // I. Custom `ExactSplitRule` (#11) zero per-node / per-threshold heap allocations on 1T & 4T.
    {
        struct VarianceGainRule {
            targets: Vec<f64>,
        }
        struct VarianceScratch {
            node_mean: f64,
            prefix_s: Vec<f64>,
        }
        impl ExactSplitRule for VarianceGainRule {
            type Scratch = VarianceScratch;
            type Error = &'static str;

            fn make_scratch(&self, max_node_samples: usize) -> Result<Self::Scratch, Self::Error> {
                Ok(VarianceScratch {
                    node_mean: 0.0,
                    prefix_s: vec![0.0; max_node_samples],
                })
            }

            fn prepare_node(
                &self,
                node: &NodeSplitContext<'_>,
                scratch: &mut Self::Scratch,
            ) -> Result<bool, Self::Error> {
                let mut sum = 0.0;
                for (&r, &w) in node
                    .structure_rows
                    .iter()
                    .zip(node.structure_weights.iter())
                {
                    sum += w * self.targets[r as usize];
                }
                scratch.node_mean = sum / node.total_weight;
                Ok(true)
            }

            fn score_feature(
                &self,
                node: &NodeSplitContext<'_>,
                feature: &SortedNumericalFeature<'_>,
                scratch: &mut Self::Scratch,
            ) -> Result<Option<NumericalSplitChoice>, Self::Error> {
                let n_fin = feature.finite_local_order.len();
                let mut total_s = 0.0;
                let mut total_w = 0.0;
                for i in 0..n_fin {
                    let lp = feature.finite_local_order[i] as usize;
                    let r = node.structure_rows[lp] as usize;
                    let w = node.structure_weights[lp];
                    total_s += w * (self.targets[r] - scratch.node_mean);
                    total_w += w;
                    scratch.prefix_s[i] = total_s;
                }
                let min_l = node.min_samples_leaf as usize;
                let mut best: Option<NumericalSplitChoice> = None;
                let missing_left = if feature.missing_local_positions.is_empty() {
                    None
                } else {
                    Some(true)
                };
                for &cut_u32 in feature.distinct_cut_ends {
                    let k = cut_u32 as usize;
                    if k < min_l || (n_fin - k) < min_l {
                        continue;
                    }
                    let sl = scratch.prefix_s[k - 1];
                    let sr = total_s - sl;
                    let wl = k as f64;
                    let wr = (n_fin - k) as f64;
                    if wl > 0.0 && wr > 0.0 && total_w > 0.0 {
                        let d = sl / wl - sr / wr;
                        let score = (wl * wr / total_w) * d * d;
                        if score > 1e-12 && best.is_none_or(|b| score > b.score) {
                            best = Some(NumericalSplitChoice {
                                finite_left_len: cut_u32,
                                missing_left,
                                score,
                            });
                        }
                    }
                }
                Ok(best)
            }
        }

        let y_f64: Vec<f64> = reg_synth.targets.iter().map(|&y| f64::from(y)).collect();
        let rule = VarianceGainRule {
            targets: y_f64.clone(),
        };
        let n = reg_synth.n_rows;
        let half = n / 2;
        let i1: Vec<u32> = (0..half as u32).collect();
        let i2: Vec<u32> = (half as u32..n as u32).collect();
        let splits = vec![
            TreeSampleSplit::Honest {
                structure_rows: &i1,
                estimation_rows: &i2,
            };
            8
        ];
        let builder = ExactCustomForestBuilder::new(8)
            .with_max_depth(6)
            .with_min_samples_leaf(2)
            .with_max_features(MaxFeatures::Sqrt)
            .with_seed(710);
        let mut cws = ExactCustomForestWorkspace::try_new(
            builder,
            RowBlockView::from(reg_view),
            &splits,
            &rule,
            None,
            Some(&y_f64),
            4,
            &pool4,
        )
        .unwrap();
        let l1 = assert_zero_alloc("ExactCustomForestWorkspace honest 1T", || {
            cws.build_trees_zero_alloc(&splits, &rule, &pool1).unwrap()
        });
        let l4 = assert_zero_alloc("ExactCustomForestWorkspace honest 4T", || {
            cws.build_trees_zero_alloc(&splits, &rule, &pool4).unwrap()
        });
        assert!(l1 >= 8);
        assert_eq!(l1, l4);
    }

    // J. Single-row dense kernel weights evaluation (`kernel_weights_row_f64_into`) -> 0 allocs.
    {
        let rf_mem = RandomForestRegressor::new(
            RandomForestConfig::default()
                .with_n_trees(12)
                .with_max_depth(5)
                .with_leaf_membership(true)
                .with_honesty(HonestConfig::default())
                .with_threads(4)
                .with_seed(710),
        )
        .unwrap()
        .fit_row_major_f32(reg_view, &reg_synth.targets)
        .unwrap();
        let query_row: Vec<f64> = reg_synth.features[..reg_synth.n_cols]
            .iter()
            .map(|&v| f64::from(v))
            .collect();
        let mut alpha = vec![0.0_f64; reg_synth.n_rows];
        assert_zero_alloc("RF honest kernel_weights_row_f64_into", || {
            rf_mem
                .kernel_weights_row_f64_into(&query_row, &mut alpha)
                .unwrap();
        });
        let sum_alpha: f64 = alpha.iter().sum();
        assert!((sum_alpha - 1.0).abs() < 1e-12);
    }

    // K. Zero-allocation `ForestBuilderWorkspace` multiclass `K = 3, 4, 7`
    //    (`mtry = All` subtraction & `mtry = Sqrt` 1-slot, `Gini` & `Entropy`) on `1T` & `4T`.
    for &k in &[3usize, 4, 7] {
        let mut mc_rng = Xoshiro256PlusPlus::from_seed(0x6B40 + k as u64);
        let mc_targets: Vec<f32> = (0..cat_synth.n_rows)
            .map(|i| ((i + mc_rng.next_usize_below(k)) % k) as f32)
            .collect();
        for &(crit_name, crit) in &[
            ("Gini", ClassificationCriterion::Gini),
            ("Entropy", ClassificationCriterion::Entropy),
        ] {
            for &(mf_name, mf) in &[
                ("mtry=All", MaxFeatures::All),
                ("mtry=Sqrt", MaxFeatures::Sqrt),
            ] {
                let mut ws = ForestBuilderWorkspace::try_new_classification(
                    &cat_ds,
                    &cat_mappers,
                    &mc_targets,
                    None,
                    crit,
                    8,
                    Some(7),
                    2,
                    2,
                    mf,
                    true,
                    None,
                    710 + k as u64,
                    4,
                )
                .unwrap();
                let l1 = assert_zero_alloc(&format!("MC K={k} {crit_name} {mf_name} 1T"), || {
                    ws.build_trees_zero_alloc(&cat_ds, &cat_mappers, &pool1)
                        .unwrap()
                });
                let l4 = assert_zero_alloc(&format!("MC K={k} {crit_name} {mf_name} 4T"), || {
                    ws.build_trees_zero_alloc(&cat_ds, &cat_mappers, &pool4)
                        .unwrap()
                });
                assert!(l1 >= 8);
                assert_eq!(l1, l4);
            }
        }
    }

    // L. Zero-allocation `KernelWeightsWorkspace` & `sparse_kernel_weights_into` across:
    //    Regression, Multiclass (`K = 4`, `trees_stride = 4`), Honest RF, `ExactCustom`,
    //    and `HistogramCustom` on `1T` (`seq`) and `4T` (`pool`) — BOTH Call #1 (when sized via
    //    `try_for_membership` + `SparseKernelWeights::with_capacity`) AND post-warmup!
    {
        let q_rows = 256usize;
        let reg_q = RowMajorView::try_new(
            &reg_synth.features[..q_rows * reg_synth.n_cols],
            q_rows,
            reg_synth.n_cols,
        )
        .unwrap();
        let cat_q = RowMajorView::try_new(
            &cat_synth.features[..q_rows * cat_synth.n_cols],
            q_rows,
            cat_synth.n_cols,
        )
        .unwrap();

        // 1. Regression RF
        let rf_reg = RandomForestRegressor::new(
            RandomForestConfig::default()
                .with_n_trees(16)
                .with_max_depth(6)
                .with_leaf_membership(true)
                .with_threads(4)
                .with_seed(711),
        )
        .unwrap()
        .fit_row_major_f32(reg_view, &reg_synth.targets)
        .unwrap();
        let max_nnz_reg = q_rows * reg_synth.n_rows;
        let mut ws_reg_call1 = KernelWeightsWorkspace::try_for_membership(
            rf_reg.leaf_membership().unwrap(),
            q_rows,
            4,
        )
        .unwrap();
        let mut out_reg_call1 =
            SparseKernelWeights::with_capacity(q_rows, max_nnz_reg, reg_synth.n_rows);
        assert_zero_alloc("RF reg kernel_weights Call #1 4T", || {
            rf_reg
                .kernel_weights_block_with_workspace_into(
                    RowBlockView::from(reg_q),
                    &mut ws_reg_call1,
                    &mut out_reg_call1,
                    &pool4,
                )
                .unwrap();
        });
        assert_eq!(out_reg_call1.n_query_rows(), q_rows);

        let mut ws_reg_seq1 = KernelWeightsWorkspace::try_for_membership(
            rf_reg.leaf_membership().unwrap(),
            q_rows,
            1,
        )
        .unwrap();
        let mut out_reg_seq1 =
            SparseKernelWeights::with_capacity(q_rows, max_nnz_reg, reg_synth.n_rows);
        assert_zero_alloc("RF reg kernel_weights Call #1 seq", || {
            rf_reg
                .kernel_weights_block_seq_with_workspace_into(
                    RowBlockView::from(reg_q),
                    &mut ws_reg_seq1,
                    &mut out_reg_seq1,
                )
                .unwrap();
        });
        assert_eq!(out_reg_seq1, out_reg_call1);

        // Warmup + post-warmup reuse with `try_new` + `SparseKernelWeights::empty`
        let mut ws_reg_warm = KernelWeightsWorkspace::try_new(reg_synth.n_rows, 16, 4).unwrap();
        let mut out_reg_warm = SparseKernelWeights::empty(reg_synth.n_rows);
        rf_reg
            .kernel_weights_block_with_workspace_into(
                RowBlockView::from(reg_q),
                &mut ws_reg_warm,
                &mut out_reg_warm,
                &pool4,
            )
            .unwrap();
        assert_zero_alloc("RF reg kernel_weights post-warmup 4T", || {
            rf_reg
                .kernel_weights_block_with_workspace_into(
                    RowBlockView::from(reg_q),
                    &mut ws_reg_warm,
                    &mut out_reg_warm,
                    &pool4,
                )
                .unwrap();
        });
        assert_zero_alloc("RF reg kernel_weights post-warmup seq", || {
            rf_reg
                .kernel_weights_block_seq_with_workspace_into(
                    RowBlockView::from(reg_q),
                    &mut ws_reg_warm,
                    &mut out_reg_warm,
                )
                .unwrap();
        });

        // 2. Multiclass RF (`K = 4`, `trees_stride = 4`)
        let rf_mc4 = RandomForestClassifier::new(
            RandomForestConfig::default()
                .with_n_trees(16)
                .with_max_depth(6)
                .with_leaf_membership(true)
                .with_threads(4)
                .with_seed(712),
            ClassificationCriterion::Gini,
        )
        .unwrap()
        .fit_quantized(&cat_ds, &cat_mappers, &cat_mc_targets, None)
        .unwrap();
        let mut ws_mc4 = rf_mc4.allocate_kernel_weights_workspace(q_rows, 4).unwrap();
        let mut out_mc4 =
            SparseKernelWeights::with_capacity(q_rows, q_rows * cat_synth.n_rows, cat_synth.n_rows);
        assert_zero_alloc("RF MC K=4 kernel_weights Call #1 4T", || {
            rf_mc4
                .kernel_weights_block_with_workspace_into(
                    RowBlockView::from(cat_q),
                    &mut ws_mc4,
                    &mut out_mc4,
                    &pool4,
                )
                .unwrap();
        });
        assert_zero_alloc("RF MC K=4 kernel_weights post-warmup seq", || {
            rf_mc4
                .kernel_weights_block_seq_with_workspace_into(
                    RowBlockView::from(cat_q),
                    &mut ws_mc4,
                    &mut out_mc4,
                )
                .unwrap();
        });

        // 3. Honest RF
        let rf_hon = RandomForestRegressor::new(
            RandomForestConfig::default()
                .with_n_trees(16)
                .with_max_depth(6)
                .with_leaf_membership(true)
                .with_honesty(HonestConfig::default())
                .with_threads(4)
                .with_seed(713),
        )
        .unwrap()
        .fit_row_major_f32(reg_view, &reg_synth.targets)
        .unwrap();
        let mut ws_hon = rf_hon.allocate_kernel_weights_workspace(q_rows, 4).unwrap();
        let mut out_hon =
            SparseKernelWeights::with_capacity(q_rows, q_rows * reg_synth.n_rows, reg_synth.n_rows);
        assert_zero_alloc("Honest RF kernel_weights Call #1 4T", || {
            rf_hon
                .kernel_weights_block_with_workspace_into(
                    RowBlockView::from(reg_q),
                    &mut ws_hon,
                    &mut out_hon,
                    &pool4,
                )
                .unwrap();
        });
        assert_zero_alloc("Honest RF kernel_weights post-warmup seq", || {
            rf_hon
                .kernel_weights_block_seq_with_workspace_into(
                    RowBlockView::from(reg_q),
                    &mut ws_hon,
                    &mut out_hon,
                )
                .unwrap();
        });

        // 4. ExactCustom forest
        struct SimpleExactRule {
            targets: Vec<f64>,
        }
        impl ExactSplitRule for SimpleExactRule {
            type Scratch = Vec<f64>;
            type Error = &'static str;

            fn make_scratch(&self, max_node_samples: usize) -> Result<Self::Scratch, Self::Error> {
                Ok(vec![0.0; max_node_samples])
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
                let mut total_s = 0.0;
                for i in 0..n_fin {
                    let lp = feature.finite_local_order[i] as usize;
                    let r = node.structure_rows[lp] as usize;
                    total_s += self.targets[r];
                    scratch[i] = total_s;
                }
                let min_l = node.min_samples_leaf as usize;
                let mut best: Option<NumericalSplitChoice> = None;
                let missing_left = if feature.missing_local_positions.is_empty() {
                    None
                } else {
                    Some(true)
                };
                for &cut_u32 in feature.distinct_cut_ends {
                    let k = cut_u32 as usize;
                    if k < min_l || n_fin - k < min_l {
                        continue;
                    }
                    let sl = scratch[k - 1];
                    let sr = total_s - sl;
                    let d = sl / (k as f64) - sr / ((n_fin - k) as f64);
                    let score = (k as f64) * ((n_fin - k) as f64) * d * d / (n_fin as f64);
                    if score > 1e-12 && best.is_none_or(|b| score > b.score) {
                        best = Some(NumericalSplitChoice {
                            finite_left_len: cut_u32,
                            missing_left,
                            score,
                        });
                    }
                }
                Ok(best)
            }
        }
        let y_f64: Vec<f64> = reg_synth.targets.iter().map(|&y| f64::from(y)).collect();
        let rows_all: Vec<u32> = (0..reg_synth.n_rows as u32).collect();
        let exact_splits = vec![TreeSampleSplit::InBag { rows: &rows_all }; 16];
        let exact_model = ExactCustomForestBuilder::new(16)
            .with_max_depth(5)
            .with_min_samples_leaf(4)
            .with_max_features(MaxFeatures::Sqrt)
            .with_leaf_membership(true)
            .with_seed(714)
            .fit_block_with_pool(
                RowBlockView::from(reg_view),
                &exact_splits,
                &SimpleExactRule {
                    targets: y_f64.clone(),
                },
                None,
                Some(&y_f64),
                &pool4,
            )
            .unwrap();
        let mut ws_exact = exact_model
            .allocate_kernel_weights_workspace(q_rows, 4)
            .unwrap();
        let mut out_exact =
            SparseKernelWeights::with_capacity(q_rows, q_rows * reg_synth.n_rows, reg_synth.n_rows);
        assert_zero_alloc("ExactCustom kernel_weights Call #1 4T", || {
            exact_model
                .kernel_weights_block_with_workspace_into(
                    RowBlockView::from(reg_q),
                    &mut ws_exact,
                    &mut out_exact,
                    &pool4,
                )
                .unwrap();
        });
        assert_zero_alloc("ExactCustom kernel_weights post-warmup seq", || {
            exact_model
                .kernel_weights_block_seq_with_workspace_into(
                    RowBlockView::from(reg_q),
                    &mut ws_exact,
                    &mut out_exact,
                )
                .unwrap();
        });

        // 5. HistogramCustom forest
        struct SimpleHistRule;
        impl HistogramSplitRule for SimpleHistRule {
            type Scratch = ();
            type Error = &'static str;

            fn make_scratch(&self, _max_feature_bins: usize) -> Result<Self::Scratch, Self::Error> {
                Ok(())
            }
            fn score_histogram(
                &self,
                node: &HistogramNodeContext<'_>,
                feature: &FeatureHistogramView<'_>,
                _ctx: &(),
                _cat_bitset_out: &mut [u64],
                _scratch: &mut Self::Scratch,
            ) -> Result<Option<HistogramSplitChoice>, Self::Error> {
                let k_fin = usize::from(feature.meta.num_non_missing_bins());
                let miss_cnt = feature
                    .meta
                    .missing_bin
                    .map_or(0u32, |mb| feature.counts[usize::from(mb)]);
                let sample_count = node.structure_rows.len() as u32;
                let fin_cnt = sample_count.saturating_sub(miss_cnt);
                let mut best: Option<HistogramSplitChoice> = None;
                let mut ls = 0.0_f64;
                let mut lw = 0.0_f64;
                let mut lc = 0u32;
                let tot_s = node.sum_grad;
                let tot_w = node.sum_hess;
                for b in 0..k_fin.saturating_sub(1) {
                    lc += feature.counts[b];
                    lw += feature.bins[b].sum_hess;
                    ls += feature.bins[b].sum_grad;
                    let rc = fin_cnt.saturating_sub(lc);
                    let r_tot = rc + miss_cnt;
                    let rw = tot_w - lw;
                    if lc < node.min_samples_leaf
                        || r_tot < node.min_samples_leaf
                        || lw <= 0.0
                        || rw <= 0.0
                    {
                        continue;
                    }
                    let rs = tot_s - ls;
                    let d = ls / lw - rs / rw;
                    let score = (lw * rw / tot_w) * d * d;
                    if score > 1e-12 && best.is_none_or(|prev| score > prev.score) {
                        best = Some(HistogramSplitChoice {
                            kind: HistogramSplitKind::Numerical {
                                threshold_bin: b as u16,
                            },
                            default_left: Some(false),
                            score,
                        });
                    }
                }
                Ok(best)
            }
        }
        let hist_model = HistogramCustomForestBuilder::new(16)
            .with_max_depth(5)
            .with_min_samples_leaf(4)
            .with_max_features(MaxFeatures::Sqrt)
            .with_leaf_membership(true)
            .with_seed(715)
            .fit_quantized_with_pool(
                &reg_ds,
                &reg_mappers,
                &SimpleHistRule,
                &IdentityRelabeler,
                &(),
                None,
                None,
                Some(&y_f64),
                &pool4,
            )
            .unwrap();
        let mut ws_hist = hist_model
            .allocate_kernel_weights_workspace(q_rows, 4)
            .unwrap();
        let mut out_hist =
            SparseKernelWeights::with_capacity(q_rows, q_rows * reg_synth.n_rows, reg_synth.n_rows);
        assert_zero_alloc("HistogramCustom kernel_weights Call #1 4T", || {
            hist_model
                .kernel_weights_block_with_workspace_into(
                    RowBlockView::from(reg_q),
                    &mut ws_hist,
                    &mut out_hist,
                    &pool4,
                )
                .unwrap();
        });
        assert_zero_alloc("HistogramCustom kernel_weights post-warmup seq", || {
            hist_model
                .kernel_weights_block_seq_with_workspace_into(
                    RowBlockView::from(reg_q),
                    &mut ws_hist,
                    &mut out_hist,
                )
                .unwrap();
        });
    }

    // 10. MultiChannelCustomForestWorkspace (`C in {3, 17, 64}`, `dim in {1, 8}`, honest &
    //     non-honest, `IS_NODE_INVARIANT = false` & `true`, plus `predict_quantized_into`) — 1T & 4T.
    {
        struct ZeroAllocMcRule {
            c: usize,
        }
        impl MultiChannelHistogramSplitRule<()> for ZeroAllocMcRule {
            type Scratch = Vec<f64>;
            type Error = core::convert::Infallible;
            fn make_scratch(
                &self,
                _max_bins: usize,
                num_channels: usize,
            ) -> Result<Vec<f64>, Self::Error> {
                Ok(vec![0.0_f64; num_channels])
            }
            fn score_histogram(
                &self,
                node: &MultiChannelHistogramNodeContext<'_>,
                feature: &MultiChannelFeatureHistogramView<'_>,
                _ctx: &(),
                _cat_bitset_out: &mut [u64],
                scratch: &mut Self::Scratch,
            ) -> Result<Option<HistogramSplitChoice>, Self::Error> {
                let c = self.c;
                let k_fin = usize::from(feature.meta.num_non_missing_bins());
                let miss_cnt = feature
                    .meta
                    .missing_bin
                    .filter(|_| feature.meta.has_missing)
                    .map_or(0u32, |mb| feature.counts[usize::from(mb)]);
                let fin_cnt = node.sample_count.saturating_sub(miss_cnt);
                scratch[..c].fill(0.0);
                let mut lc = 0u32;
                let mut best: Option<HistogramSplitChoice> = None;
                let wp = node.node_sums[c - 1];
                for b in 0..k_fin.saturating_sub(1) {
                    let cb = feature.counts[b];
                    if cb > 0 {
                        lc += cb;
                        let bs = feature.bin_sums(b);
                        for ch in 0..c {
                            scratch[ch] += bs[ch];
                        }
                    }
                    let rc = fin_cnt.saturating_sub(lc) + miss_cnt;
                    let wl = scratch[c - 1];
                    let wr = wp - wl;
                    if lc < node.min_samples_leaf
                        || rc < node.min_samples_leaf
                        || wl <= 0.0
                        || wr <= 0.0
                    {
                        continue;
                    }
                    let sl = scratch[0];
                    let sr = node.node_sums[0] - sl;
                    let d = sl / wl - sr / wr;
                    let score = ((wl * wr) / wp) * d * d;
                    if score.is_finite() && score > 1e-12 && best.is_none_or(|p| score > p.score) {
                        best = Some(HistogramSplitChoice {
                            kind: HistogramSplitKind::Numerical {
                                threshold_bin: b as u16,
                            },
                            default_left: Some(false),
                            score,
                        });
                    }
                }
                Ok(best)
            }
        }

        struct ZeroAllocMcRelabeler<'a, const INV: bool> {
            c: usize,
            y: &'a [f64],
        }
        impl<const INV: bool> MultiChannelNodeRelabeler<()> for ZeroAllocMcRelabeler<'_, INV> {
            const IS_NODE_INVARIANT: bool = INV;
            type Scratch = ();
            type Error = core::convert::Infallible;
            fn num_channels(&self, _: &()) -> usize {
                self.c
            }
            fn make_scratch(&self, _: usize, _: usize) -> Result<(), Self::Error> {
                Ok(())
            }
            fn relabel_node(
                &self,
                node: &NodeSplitContext<'_>,
                _: &(),
                out: &mut [f64],
                _: &mut (),
            ) -> Result<bool, Self::Error> {
                let c = self.c;
                for (i, (&r_u32, &w)) in node
                    .structure_rows
                    .iter()
                    .zip(node.structure_weights.iter())
                    .enumerate()
                {
                    let base = i * c;
                    let y0 = self.y[r_u32 as usize];
                    for ch in 0..c - 1 {
                        out[base + ch] = w * y0 / (ch as f64 + 1.0);
                    }
                    out[base + c - 1] = w;
                }
                Ok(true)
            }
        }

        let y_f64: Vec<f64> = reg_synth.targets.iter().map(|&v| f64::from(v)).collect();
        let mut y_dim8 = Vec::with_capacity(reg_synth.n_rows * 8);
        for &yv in &y_f64 {
            for d in 0..8 {
                y_dim8.push(yv * (d as f64 + 1.0));
            }
        }

        for &(c, dim, honest, mf) in &[
            (3usize, 1usize, false, MaxFeatures::All),
            (17usize, 8usize, true, MaxFeatures::Sqrt),
            (64usize, 8usize, false, MaxFeatures::All),
        ] {
            let rule = ZeroAllocMcRule { c };
            let rel_inv = ZeroAllocMcRelabeler::<true> { c, y: &y_f64 };
            let rel_noninv = ZeroAllocMcRelabeler::<false> { c, y: &y_f64 };
            let est = if dim == 1 {
                IdentityLeafMeanEstimator::new(Some(&y_f64))
            } else {
                IdentityLeafMeanEstimator::with_dim(&y_dim8, dim).unwrap()
            };
            let mut builder = MultiChannelCustomForestBuilder::new(8)
                .with_max_depth(5)
                .with_min_samples_leaf(4)
                .with_max_features(mf)
                .with_oob_predictions(true)
                .with_seed(720);
            if honest {
                builder = builder.with_honesty(HonestConfig::default());
            }

            let mut ws_inv = MultiChannelCustomForestWorkspace::try_new(
                builder,
                &reg_ds,
                &reg_mappers,
                &rule,
                &rel_inv,
                &est,
                &(),
                None,
                None,
                4,
            )
            .unwrap();
            assert_zero_alloc(
                &format!("MultiChannel inv C={c} dim={dim} honest={honest} 1T"),
                || {
                    let leaves = ws_inv
                        .build_trees_zero_alloc(&rule, &rel_inv, &est, &(), &pool1)
                        .unwrap();
                    assert!(leaves >= 8);
                },
            );
            assert_zero_alloc(
                &format!("MultiChannel inv C={c} dim={dim} honest={honest} 4T"),
                || {
                    let leaves = ws_inv
                        .build_trees_zero_alloc(&rule, &rel_inv, &est, &(), &pool4)
                        .unwrap();
                    assert!(leaves >= 8);
                },
            );

            let mut ws_noninv = MultiChannelCustomForestWorkspace::try_new(
                builder,
                &reg_ds,
                &reg_mappers,
                &rule,
                &rel_noninv,
                &est,
                &(),
                None,
                None,
                4,
            )
            .unwrap();
            assert!(!ws_noninv.uses_histogram_subtraction());
            assert_zero_alloc(
                &format!("MultiChannel non-inv C={c} dim={dim} honest={honest} 4T"),
                || {
                    let leaves = ws_noninv
                        .build_trees_zero_alloc(&rule, &rel_noninv, &est, &(), &pool4)
                        .unwrap();
                    assert!(leaves >= 8);
                },
            );
        }

        // Also verify `predict_quantized_seq_into` & `predict_quantized_into` (4T) allocate 0 bytes!
        let rel_wt = WeightedTargetsRelabeler::try_new(&y_dim8, reg_synth.n_rows, 8, None).unwrap();
        let est8 = IdentityLeafMeanEstimator::with_dim(&y_dim8, 8).unwrap();
        let rule9 = ZeroAllocMcRule { c: 9 };
        let fitted_mc = MultiChannelCustomForestBuilder::new(8)
            .with_max_depth(5)
            .with_min_samples_leaf(4)
            .with_seed(721)
            .fit_quantized_with_pool(
                &reg_ds,
                &reg_mappers,
                &rule9,
                &rel_wt,
                &est8,
                &(),
                None,
                None,
                &pool4,
            )
            .unwrap();
        let mut q_out = vec![0.0_f64; reg_synth.n_rows * 8];
        assert_zero_alloc("MultiChannel predict_quantized_seq_into dim=8", || {
            fitted_mc
                .predict_quantized_seq_into(&reg_ds, &mut q_out)
                .unwrap();
        });
        assert_zero_alloc("MultiChannel predict_quantized_into dim=8 4T", || {
            fitted_mc
                .predict_quantized_into(&reg_ds, &mut q_out, &pool4)
                .unwrap();
        });
    }
}
