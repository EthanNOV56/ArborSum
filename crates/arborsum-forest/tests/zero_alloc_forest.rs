//! Integration test (`M7-T10`) verifying strictly zero heap allocations inside
//! `ForestBuilderWorkspace` (CART, Random Forest, ExtraTrees across numerical, categorical,
//! multiclass `K = 4`, EFB bundles, and both dual-path `mtry` regimes), `IsolationBuilderWorkspace`,
//! and zero-allocation `*_into` batch inference on 1 thread and 4 threads.

use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::alloc::System;

use arborsum_core::{
    BinningConfig, DeterminismConfig, QuantizedDataset, RowBlockView, RowMajorView,
    SyntheticDataset, SyntheticSpec, ThreadPool, WorkloadKind, WorkloadScale, Xoshiro256PlusPlus,
};
use arborsum_forest::{
    ClassificationCriterion, ForestBuilderWorkspace, IsolationBuilderWorkspace, IsolationForest,
    IsolationForestConfig, MaxFeatures, RandomForestClassifier, RandomForestConfig,
    RandomForestRegressor, SubsampleSpec,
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
    }
}
