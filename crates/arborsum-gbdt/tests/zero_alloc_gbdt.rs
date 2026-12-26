//! Integration test (M3-T30) proving zero heap allocations across 20 GBDT boosting iterations
//! on 4 threads across LeafWise, DepthWise, ForceColWise, ForceRowWise, Auto, subsampling,
//! colsampling, deterministic = true & false, and L2 & BinaryLogLoss objectives.

use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::alloc::System;

use arborsum_core::config::{
    BinningConfig, BoostingConfig, DeterminismConfig, ObjectiveSpec, ParallelMode,
    ParallelismConfig, RegularizationConfig, TreeGrowthConfig, TreeGrowthPolicy,
};
use arborsum_core::dataset::{QuantizedDataset, RowMajorView};
use arborsum_core::parallel::ThreadPool;
use arborsum_core::synthetic::{SyntheticDataset, SyntheticSpec, WorkloadKind, WorkloadScale};
use arborsum_gbdt::{GbdtWorkspace, TrainingTargets};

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

struct Scenario {
    label: &'static str,
    objective: ObjectiveSpec,
    policy: TreeGrowthPolicy,
    mode: ParallelMode,
    subsample: f64,
    colsample_bytree: f64,
    colsample_bynode: f64,
    deterministic: bool,
}

// M3-T30
#[test]
fn twenty_boosting_iterations_allocate_zero_heap_bytes_across_all_modes() {
    const NUM_THREADS: usize = 4;
    const NUM_ITERS: usize = 20;

    let pool = ThreadPool::new(NUM_THREADS).unwrap();
    // Warm up worker thread TLS state prior to counting allocations.
    pool.broadcast(|_tid, _n| {});

    let reg_synth = SyntheticDataset::generate(&SyntheticSpec {
        kind: WorkloadKind::DenseRegression,
        scale: WorkloadScale::Smoke,
        n_rows: 1_200,
        n_cols: 16,
        seed: 42,
    })
    .unwrap();
    let bin_synth = SyntheticDataset::generate(&SyntheticSpec {
        kind: WorkloadKind::DenseBinary,
        scale: WorkloadScale::Smoke,
        n_rows: 1_200,
        n_cols: 16,
        seed: 43,
    })
    .unwrap();

    let binning = BinningConfig::default();
    let det_quant = DeterminismConfig {
        seed: 42,
        deterministic: true,
        deterministic_row_block_size: 256,
    };

    let (reg_ds, reg_mappers) = QuantizedDataset::from_row_major_f32(
        RowMajorView::try_new(&reg_synth.features, reg_synth.n_rows, reg_synth.n_cols).unwrap(),
        &reg_synth.feature_kinds,
        &binning,
        &det_quant,
        &pool,
    )
    .unwrap();
    let (bin_ds, bin_mappers) = QuantizedDataset::from_row_major_f32(
        RowMajorView::try_new(&bin_synth.features, bin_synth.n_rows, bin_synth.n_cols).unwrap(),
        &bin_synth.feature_kinds,
        &binning,
        &det_quant,
        &pool,
    )
    .unwrap();

    let scenarios = [
        Scenario {
            label: "LeafWise + ForceColWise + det=true + sub/colsample=0.8 (L2)",
            objective: ObjectiveSpec::L2,
            policy: TreeGrowthPolicy::LeafWise {
                num_leaves: 15,
                max_depth: Some(6),
            },
            mode: ParallelMode::ForceColWise,
            subsample: 0.8,
            colsample_bytree: 0.8,
            colsample_bynode: 0.8,
            deterministic: true,
        },
        Scenario {
            label: "LeafWise + ForceRowWise + det=true + sub/colsample=0.8 (L2)",
            objective: ObjectiveSpec::L2,
            policy: TreeGrowthPolicy::LeafWise {
                num_leaves: 15,
                max_depth: Some(6),
            },
            mode: ParallelMode::ForceRowWise,
            subsample: 0.8,
            colsample_bytree: 0.8,
            colsample_bynode: 0.8,
            deterministic: true,
        },
        Scenario {
            label: "DepthWise + ForceColWise + det=false + sub/colsample=0.8 (L2)",
            objective: ObjectiveSpec::L2,
            policy: TreeGrowthPolicy::DepthWise {
                max_depth: 4,
                max_leaves: Some(15),
            },
            mode: ParallelMode::ForceColWise,
            subsample: 0.8,
            colsample_bytree: 0.8,
            colsample_bynode: 0.8,
            deterministic: false,
        },
        Scenario {
            label: "DepthWise + ForceRowWise + det=false + sub/colsample=0.8 (BinaryLogLoss)",
            objective: ObjectiveSpec::BinaryLogLoss,
            policy: TreeGrowthPolicy::DepthWise {
                max_depth: 4,
                max_leaves: Some(15),
            },
            mode: ParallelMode::ForceRowWise,
            subsample: 0.8,
            colsample_bytree: 0.8,
            colsample_bynode: 0.8,
            deterministic: false,
        },
        Scenario {
            label: "LeafWise + Auto + det=true + full-sample (BinaryLogLoss)",
            objective: ObjectiveSpec::BinaryLogLoss,
            policy: TreeGrowthPolicy::LeafWise {
                num_leaves: 15,
                max_depth: None,
            },
            mode: ParallelMode::Auto,
            subsample: 1.0,
            colsample_bytree: 1.0,
            colsample_bynode: 1.0,
            deterministic: true,
        },
    ];

    for sc in &scenarios {
        let (ds, mappers, raw_targets) = match sc.objective {
            ObjectiveSpec::L2 => (&reg_ds, &reg_mappers, reg_synth.targets.as_slice()),
            ObjectiveSpec::BinaryLogLoss => (&bin_ds, &bin_mappers, bin_synth.targets.as_slice()),
            _ => unreachable!(),
        };

        let cfg = BoostingConfig {
            objective: sc.objective.clone(),
            n_estimators: NUM_ITERS as u32,
            learning_rate: 0.1,
            subsample: sc.subsample,
            colsample_bytree: sc.colsample_bytree,
            colsample_bynode: sc.colsample_bynode,
            binning,
            growth: TreeGrowthConfig {
                policy: sc.policy,
                min_child_samples: 5,
                min_child_weight: 1e-3,
                min_split_gain: 0.0,
            },
            regularization: RegularizationConfig {
                reg_lambda: 1.0,
                ..RegularizationConfig::default()
            },
            parallelism: ParallelismConfig {
                num_threads: Some(NUM_THREADS),
                mode: sc.mode,
            },
            determinism: DeterminismConfig {
                seed: 2026,
                deterministic: sc.deterministic,
                deterministic_row_block_size: 256,
            },
            ..BoostingConfig::default()
        };

        let mut workspace = GbdtWorkspace::try_new(&cfg, ds, mappers, &pool).unwrap();
        let mut tree_buf = workspace.allocate_tree_buffer();
        let targets = TrainingTargets::new(raw_targets);
        let _base_score = workspace
            .init_scores_from_targets(&targets, None, &pool)
            .unwrap();

        ALLOC_CALLS.store(0, Ordering::SeqCst);
        REALLOC_CALLS.store(0, Ordering::SeqCst);
        TRACKING.store(true, Ordering::SeqCst);

        let mut total_leaves = 0u32;
        let mut last_loss = 0.0_f64;
        for iter in 0..NUM_ITERS {
            workspace
                .build_next_tree_into_buffer(iter, 0, ds, mappers, &targets, &pool, &mut tree_buf)
                .unwrap();
            total_leaves += tree_buf.num_leaves;
            last_loss = workspace.eval_training_loss(&targets, &pool).unwrap();
        }

        TRACKING.store(false, Ordering::SeqCst);
        let alloc_calls = ALLOC_CALLS.load(Ordering::SeqCst);
        let realloc_calls = REALLOC_CALLS.load(Ordering::SeqCst);

        assert_eq!(
            alloc_calls, 0,
            "scenario '{}' made {} heap allocations across {} iterations",
            sc.label, alloc_calls, NUM_ITERS
        );
        assert_eq!(
            realloc_calls, 0,
            "scenario '{}' made {} heap reallocations across {} iterations",
            sc.label, realloc_calls, NUM_ITERS
        );
        assert!(total_leaves > NUM_ITERS as u32);
        assert!(last_loss.is_finite());

        // Verify outside tracking that the final buffered tree validates cleanly as a FlatTree.
        let flat = tree_buf.to_flat_tree(ds.n_features()).unwrap();
        assert_eq!(flat.num_leaves(), tree_buf.num_leaves);
    }

    // M4-T18: Extend zero-allocation verification to `DenseU4`, `DenseU16`, EFB-bundled
    // `WideSparseEfb`, and `RowMajorMultiValBin` (`ForceRowWise` & `Auto`) on 1T & 4T.
    verify_m4_zero_alloc_scenarios(&pool);

    // M5-T24: Extend zero-allocation verification across ALL M5 features: L1/Quantile renewal,
    // MulticlassSoftmax (K=4), LambdaRank, Fisher Categorical (DenseU8 + DenseU16), GOSS,
    // Monotone + Interaction constraints, and incremental EvalSet (BinaryAuc, NdcgAtK,
    // MulticlassLogLoss).
    verify_m5_zero_alloc_scenarios(&pool);
    verify_wave2b_zero_alloc_scenarios(&pool);
    verify_caller_thread_prediction();
}

fn verify_caller_thread_prediction() {
    use arborsum_core::ColMajorView;

    let x: Vec<_> = (0..128).map(f64::from).collect();
    let y: Vec<_> = x.clone();
    let view = RowMajorView::try_new(&x, 128, 1).unwrap();
    let col_view = ColMajorView::try_new(&x, 128, 1).unwrap();
    let model =
        arborsum_gbdt::GbdtBooster::new(BoostingConfig::l2().with_n_estimators(4).with_threads(1))
            .unwrap()
            .fit_row_major_f64(view, &y)
            .unwrap();
    let mut out = [0.0; 128];
    let mut out_col = [0.0; 128];
    ALLOC_CALLS.store(0, Ordering::SeqCst);
    REALLOC_CALLS.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);
    for _ in 0..20 {
        model
            .predict_row_major_f64_seq_into(view, false, &mut out)
            .unwrap();
        model
            .predict_col_major_f64_seq_into(col_view, false, &mut out_col)
            .unwrap();
        model
            .predict_block_seq_into(col_view.into(), true, &mut out_col)
            .unwrap();
        std::hint::black_box(&out);
        std::hint::black_box(&out_col);
    }
    TRACKING.store(false, Ordering::SeqCst);
    assert_eq!(ALLOC_CALLS.load(Ordering::SeqCst), 0);
    assert_eq!(REALLOC_CALLS.load(Ordering::SeqCst), 0);
    assert_eq!(out.as_slice(), model.predict_row_major_f64(view).unwrap());
    assert_eq!(
        out_col.as_slice(),
        model.predict_raw_row_major_f64(view).unwrap()
    );
}

fn verify_m4_zero_alloc_scenarios(pool4: &ThreadPool) {
    use arborsum_core::binning::BinMappers;
    use arborsum_core::rng::Xoshiro256PlusPlus;
    use arborsum_core::types::FeatureKind;

    const M4_ITERS: usize = 10;

    let pool1 = ThreadPool::new(1).unwrap();
    pool1.broadcast(|_tid, _n| {});
    pool4.broadcast(|_tid, _n| {});

    // 1. Mixed `DenseU4` (`num_bins = 16`, `most_freq_bin > 0`) + `DenseU16` (`num_bins = 320`
    //    and `512`) dataset with `n_rows = 4_200` (>= 4_096 so `Auto` materializes
    //    `RowMajorMultiValBin` and switches between RowWise upper leaves and ColWise small leaves!).
    let n_rows = 4_200usize;
    let n_cols = 6usize;
    let mut rng = Xoshiro256PlusPlus::from_seed(404);
    let mut features_u4_u16 = vec![0.0_f32; n_rows * n_cols];
    let mut targets_u4_u16 = vec![0.0_f32; n_rows];

    for (r, target_slot) in targets_u4_u16.iter_mut().enumerate() {
        let base = r * n_cols;
        features_u4_u16[base] = if rng.next_f64() < 0.35 {
            0.0
        } else {
            ((r % 16) as i32 - 7) as f32
        };
        features_u4_u16[base + 1] = if r % 23 == 0 {
            f32::NAN
        } else if rng.next_f64() < 0.35 {
            0.0
        } else {
            ((r % 15) as i32 - 7) as f32
        };
        features_u4_u16[base + 2] = (r % 16) as f32;
        features_u4_u16[base + 3] = if r % 29 == 0 {
            f32::NAN
        } else {
            (r % 15) as f32
        };
        features_u4_u16[base + 4] = (r % 320) as f32;
        features_u4_u16[base + 5] = if r % 31 == 0 {
            f32::NAN
        } else {
            (r % 511) as f32
        };

        let v0 = f64::from(features_u4_u16[base]);
        let v1 = if features_u4_u16[base + 1].is_nan() {
            3.0
        } else {
            f64::from(features_u4_u16[base + 1])
        };
        let v4 = f64::from(features_u4_u16[base + 4]);
        let v5 = if features_u4_u16[base + 5].is_nan() {
            100.0
        } else {
            f64::from(features_u4_u16[base + 5])
        };
        *target_slot = (0.2 * v0 - 0.15 * v1 + 0.01 * v4 - 0.008 * v5) as f32;
    }

    let u4_u16_binning = BinningConfig {
        max_bin: 512,
        min_data_in_bin: 1,
        subsample_for_bin: n_rows,
        enable_efb: false,
        max_efb_conflict_rate: 0.0,
        sparse_threshold: 0.7,
    };
    let u4_u16_det = DeterminismConfig {
        seed: 404,
        deterministic: true,
        deterministic_row_block_size: 256,
    };
    let kinds_u4_u16 = vec![FeatureKind::Numerical; n_cols];
    let (u4_u16_ds, u4_u16_mappers) = QuantizedDataset::from_row_major_f32(
        RowMajorView::try_new(&features_u4_u16, n_rows, n_cols).unwrap(),
        &kinds_u4_u16,
        &u4_u16_binning,
        &u4_u16_det,
        pool4,
    )
    .unwrap();
    assert!(u4_u16_ds.column(0).unwrap().is_dense_u4());
    assert!(u4_u16_ds.column_meta(0).unwrap().most_freq_bin > 0);
    assert!(u4_u16_ds.column(1).unwrap().is_dense_u4());
    assert!(u4_u16_ds.column(4).unwrap().is_dense_u16());
    assert!(u4_u16_ds.column_meta(4).unwrap().num_bins <= 384);
    assert!(u4_u16_ds.column(5).unwrap().is_dense_u16());
    assert!(u4_u16_ds.column_meta(5).unwrap().num_bins > 384);

    // 2. EFB-bundled `WideSparseEfb` dataset (`enable_efb = true`, `num_bundles >= 2`).
    let efb_synth = SyntheticDataset::generate(&SyntheticSpec {
        kind: WorkloadKind::WideSparseEfb,
        scale: WorkloadScale::Smoke,
        n_rows: 1_200,
        n_cols: 96,
        seed: 99,
    })
    .unwrap();
    let efb_binning = BinningConfig {
        max_bin: 64,
        min_data_in_bin: 2,
        subsample_for_bin: efb_synth.n_rows,
        enable_efb: true,
        max_efb_conflict_rate: 1e-4,
        sparse_threshold: 0.7,
    };
    let efb_det = DeterminismConfig {
        seed: 99,
        deterministic: true,
        deterministic_row_block_size: 256,
    };
    let (efb_ds, efb_mappers) = QuantizedDataset::from_row_major_f32(
        RowMajorView::try_new(&efb_synth.features, efb_synth.n_rows, efb_synth.n_cols).unwrap(),
        &efb_synth.feature_kinds,
        &efb_binning,
        &efb_det,
        pool4,
    )
    .unwrap();
    assert!(efb_ds.num_bundles() >= 2);

    struct M4Case<'a> {
        label: &'static str,
        ds: &'a QuantizedDataset,
        mappers: &'a BinMappers,
        targets: &'a [f32],
        mode: ParallelMode,
        deterministic: bool,
        use_4t: bool,
        expect_row_major: bool,
    }

    let cases = [
        M4Case {
            label: "DenseU4+DenseU16 + Auto + 4T + det=true (RowMajor<->ColWise switching)",
            ds: &u4_u16_ds,
            mappers: &u4_u16_mappers,
            targets: &targets_u4_u16,
            mode: ParallelMode::Auto,
            deterministic: true,
            use_4t: true,
            expect_row_major: true,
        },
        M4Case {
            label: "DenseU4+DenseU16 + Auto + 4T + det=false (fast RowMajor<->ColWise)",
            ds: &u4_u16_ds,
            mappers: &u4_u16_mappers,
            targets: &targets_u4_u16,
            mode: ParallelMode::Auto,
            deterministic: false,
            use_4t: true,
            expect_row_major: true,
        },
        M4Case {
            label: "DenseU4+DenseU16 + ForceColWise + 4T + det=true",
            ds: &u4_u16_ds,
            mappers: &u4_u16_mappers,
            targets: &targets_u4_u16,
            mode: ParallelMode::ForceColWise,
            deterministic: true,
            use_4t: true,
            expect_row_major: false,
        },
        M4Case {
            label: "DenseU4+DenseU16 + ForceRowWise + 1T + det=true",
            ds: &u4_u16_ds,
            mappers: &u4_u16_mappers,
            targets: &targets_u4_u16,
            mode: ParallelMode::ForceRowWise,
            deterministic: true,
            use_4t: false,
            expect_row_major: true,
        },
        M4Case {
            label: "EFB WideSparseEfb + ForceColWise + 4T + det=true",
            ds: &efb_ds,
            mappers: &efb_mappers,
            targets: &efb_synth.targets,
            mode: ParallelMode::ForceColWise,
            deterministic: true,
            use_4t: true,
            expect_row_major: false,
        },
        M4Case {
            label: "EFB WideSparseEfb + ForceColWise + 4T + det=false",
            ds: &efb_ds,
            mappers: &efb_mappers,
            targets: &efb_synth.targets,
            mode: ParallelMode::ForceColWise,
            deterministic: false,
            use_4t: true,
            expect_row_major: false,
        },
        M4Case {
            label: "EFB WideSparseEfb + ForceRowWise + 4T + det=true (RowMajor + EFB + colsample)",
            ds: &efb_ds,
            mappers: &efb_mappers,
            targets: &efb_synth.targets,
            mode: ParallelMode::ForceRowWise,
            deterministic: true,
            use_4t: true,
            expect_row_major: true,
        },
        M4Case {
            label: "EFB WideSparseEfb + ForceRowWise + 4T + det=false",
            ds: &efb_ds,
            mappers: &efb_mappers,
            targets: &efb_synth.targets,
            mode: ParallelMode::ForceRowWise,
            deterministic: false,
            use_4t: true,
            expect_row_major: true,
        },
        M4Case {
            label: "EFB WideSparseEfb + Auto + 1T + det=true",
            ds: &efb_ds,
            mappers: &efb_mappers,
            targets: &efb_synth.targets,
            mode: ParallelMode::Auto,
            deterministic: true,
            use_4t: false,
            expect_row_major: false,
        },
    ];

    for case in &cases {
        let pool = if case.use_4t { pool4 } else { &pool1 };
        let cfg = BoostingConfig {
            objective: ObjectiveSpec::L2,
            n_estimators: M4_ITERS as u32,
            learning_rate: 0.1,
            subsample: 0.8,
            colsample_bytree: 0.75,
            colsample_bynode: 0.75,
            binning: efb_binning,
            growth: TreeGrowthConfig {
                policy: TreeGrowthPolicy::LeafWise {
                    num_leaves: 15,
                    max_depth: Some(6),
                },
                min_child_samples: 5,
                min_child_weight: 1e-3,
                min_split_gain: 0.0,
            },
            regularization: RegularizationConfig {
                reg_lambda: 1.0,
                ..RegularizationConfig::default()
            },
            parallelism: ParallelismConfig {
                num_threads: Some(pool.num_threads()),
                mode: case.mode,
            },
            determinism: DeterminismConfig {
                seed: 2026,
                deterministic: case.deterministic,
                deterministic_row_block_size: 256,
            },
            ..BoostingConfig::default()
        };

        let mut workspace = GbdtWorkspace::try_new(&cfg, case.ds, case.mappers, pool).unwrap();
        assert_eq!(
            workspace.has_row_major_bin(),
            case.expect_row_major,
            "scenario '{}': unexpected has_row_major_bin()",
            case.label
        );
        let mut tree_buf = workspace.allocate_tree_buffer();
        let targets = TrainingTargets::new(case.targets);
        let _base = workspace
            .init_scores_from_targets(&targets, None, pool)
            .unwrap();

        ALLOC_CALLS.store(0, Ordering::SeqCst);
        REALLOC_CALLS.store(0, Ordering::SeqCst);
        TRACKING.store(true, Ordering::SeqCst);

        let mut total_leaves = 0u32;
        for iter in 0..M4_ITERS {
            workspace
                .build_next_tree_into_buffer(
                    iter,
                    0,
                    case.ds,
                    case.mappers,
                    &targets,
                    pool,
                    &mut tree_buf,
                )
                .unwrap();
            total_leaves += tree_buf.num_leaves;
            let _ = workspace.eval_training_loss(&targets, pool).unwrap();
        }

        TRACKING.store(false, Ordering::SeqCst);
        let alloc_calls = ALLOC_CALLS.load(Ordering::SeqCst);
        let realloc_calls = REALLOC_CALLS.load(Ordering::SeqCst);

        assert_eq!(
            alloc_calls, 0,
            "M4 scenario '{}' made {} heap allocations across {} iterations",
            case.label, alloc_calls, M4_ITERS
        );
        assert_eq!(
            realloc_calls, 0,
            "M4 scenario '{}' made {} heap reallocations across {} iterations",
            case.label, realloc_calls, M4_ITERS
        );
        assert!(total_leaves > M4_ITERS as u32);
    }
}

fn verify_m5_zero_alloc_scenarios(pool4: &ThreadPool) {
    use arborsum_core::GossConfig;
    use arborsum_core::StreamingQuantizer;
    use arborsum_core::dataset::RowBlockView;
    use arborsum_core::rng::Xoshiro256PlusPlus;
    use arborsum_core::types::FeatureKind;
    use arborsum_gbdt::{
        BinaryAuc, EarlyStoppingTracker, EvalTargets, Metric, MulticlassLogLoss, NdcgAtK,
    };

    const M5_ITERS: usize = 8;
    pool4.broadcast(|_tid, _n| {});

    // Mixed numerical + DenseU8 categorical + DenseU16 categorical dataset (n_rows = 800, n_cols = 8)
    // plus a held-out quantized validation set sharing the exact training BinMappers!
    let n_train = 800usize;
    let n_val = 240usize;
    let n_cols = 8usize;
    let kinds = [
        FeatureKind::Numerical,
        FeatureKind::Numerical,
        FeatureKind::Categorical { cardinality: 24 }, // DenseU8 categorical
        FeatureKind::Numerical,
        FeatureKind::Numerical,
        FeatureKind::Categorical { cardinality: 320 }, // DenseU16 categorical (> 256 bins!)
        FeatureKind::Numerical,
        FeatureKind::Numerical,
    ];

    let mut rng = Xoshiro256PlusPlus::from_seed(524);
    let make_data = |n: usize, rng: &mut Xoshiro256PlusPlus| {
        let mut x = vec![0.0_f32; n * n_cols];
        let mut y_reg = vec![0.0_f32; n];
        let mut y_bin = vec![0.0_f32; n];
        let mut y_mc = vec![0.0_f32; n];
        let mut y_rank = vec![0.0_f32; n];
        for r in 0..n {
            let x0 = rng.next_f64() * 4.0 - 2.0;
            let x1 = rng.next_f64() * 4.0 - 2.0;
            let c2 = if r % 19 == 0 {
                f32::NAN
            } else {
                (r % 24) as f32
            };
            let x3 = if r % 23 == 0 {
                f32::NAN
            } else {
                (rng.next_f64() * 4.0 - 2.0) as f32
            };
            let x4 = (rng.next_f64() * 4.0 - 2.0) as f32;
            let c5 = if r % 29 == 0 {
                f32::NAN
            } else {
                (r % 320) as f32
            };
            let x6 = (rng.next_f64() * 2.0 - 1.0) as f32;
            let x7 = (rng.next_f64() * 2.0 - 1.0) as f32;

            let base = r * n_cols;
            x[base] = x0 as f32;
            x[base + 1] = x1 as f32;
            x[base + 2] = c2;
            x[base + 3] = x3;
            x[base + 4] = x4;
            x[base + 5] = c5;
            x[base + 6] = x6;
            x[base + 7] = x7;

            let sig = 1.2 * x0 - 0.9 * x1
                + if (r % 24) < 12 { 0.8 } else { -0.8 }
                + if (r % 320) < 160 { 0.6 } else { -0.6 }
                + 0.4 * f64::from(x4);
            y_reg[r] = sig as f32;
            y_bin[r] = if sig > 0.0 { 1.0 } else { 0.0 };
            y_mc[r] = if sig < -1.2 {
                0.0
            } else if sig < 0.0 {
                1.0
            } else if sig < 1.2 {
                2.0
            } else {
                3.0
            };
            y_rank[r] = y_mc[r];
        }
        (x, y_reg, y_bin, y_mc, y_rank)
    };

    let (x_tr, y_tr_reg, y_tr_bin, y_tr_mc, y_tr_rank) = make_data(n_train, &mut rng);
    let (x_va, _y_va_reg, y_va_bin, y_va_mc, y_va_rank) = make_data(n_val, &mut rng);
    let groups_tr = vec![20_u32; n_train / 20];
    let groups_va = vec![20_u32; n_val / 20];

    let binning = BinningConfig {
        max_bin: 512,
        min_data_in_bin: 1,
        subsample_for_bin: n_train,
        enable_efb: false,
        max_efb_conflict_rate: 0.0,
        sparse_threshold: 0.7,
    };
    let det = DeterminismConfig {
        seed: 524,
        deterministic: true,
        deterministic_row_block_size: 128,
    };

    let tr_view = RowMajorView::try_new(&x_tr, n_train, n_cols).unwrap();
    let va_view = RowMajorView::try_new(&x_va, n_val, n_cols).unwrap();
    let (tr_ds, mappers) =
        QuantizedDataset::from_row_major_f32(tr_view, &kinds, &binning, &det, pool4).unwrap();
    assert!(tr_ds.column(2).unwrap().is_dense_u8());
    assert!(tr_ds.column(5).unwrap().is_dense_u16());

    let mut sq =
        StreamingQuantizer::try_from_mappers(mappers.clone(), n_val, binning.sparse_threshold)
            .unwrap();
    sq.push_pass2(RowBlockView::from(va_view), pool4).unwrap();
    let (va_ds, _) = sq.finish().unwrap();

    let run_zero_alloc_case =
        |label: &str,
         cfg: BoostingConfig,
         targets: TrainingTargets<'_>,
         eval_metric: Option<(&dyn Metric, EvalTargets<'_>)>| {
            let mut ws = GbdtWorkspace::try_new(&cfg, &tr_ds, &mappers, pool4).unwrap();
            let mut tree_buf = ws.allocate_tree_buffer();
            let base_scores = ws
                .init_scores_vec_from_targets(&targets, None, pool4)
                .unwrap();
            let k = ws.num_outputs();

            let mut val_scores = vec![0.0_f64; n_val * k];
            for row_chunk in val_scores.chunks_exact_mut(k) {
                row_chunk.copy_from_slice(&base_scores);
            }
            let mut val_order_scratch = vec![0_u32; n_val];
            let mut tracker = eval_metric
                .as_ref()
                .map(|(m, _)| EarlyStoppingTracker::new(100, m.higher_is_better()).unwrap());

            ALLOC_CALLS.store(0, Ordering::SeqCst);
            REALLOC_CALLS.store(0, Ordering::SeqCst);
            TRACKING.store(true, Ordering::SeqCst);

            let mut total_leaves = 0_u32;
            let mut total_cat_words = 0_usize;
            for iter in 0..M5_ITERS {
                ws.prepare_iteration_gradients(iter, &targets, pool4)
                    .unwrap();
                for out_idx in 0..k {
                    ws.build_next_tree_into_buffer(
                        iter,
                        out_idx,
                        &tr_ds,
                        &mappers,
                        &targets,
                        pool4,
                        &mut tree_buf,
                    )
                    .unwrap();
                    total_leaves += tree_buf.num_leaves;
                    total_cat_words += tree_buf.cat_bitsets.len();
                    if eval_metric.is_some() {
                        ws.update_quantized_scores_for_last_tree(
                            &va_ds,
                            out_idx,
                            &mut val_scores,
                            pool4,
                        )
                        .unwrap();
                    }
                }
                let loss = ws.eval_training_loss(&targets, pool4).unwrap();
                assert!(loss.is_finite());

                if let (Some((metric, eval_targets)), Some(tr)) = (&eval_metric, tracker.as_mut()) {
                    let v_score = metric
                        .evaluate_with_scratch(
                            &val_scores,
                            eval_targets,
                            &mut val_order_scratch,
                            pool4,
                        )
                        .unwrap();
                    let _ = tr.record(iter, v_score).unwrap();
                }
            }

            TRACKING.store(false, Ordering::SeqCst);
            let allocs = ALLOC_CALLS.load(Ordering::SeqCst);
            let reallocs = REALLOC_CALLS.load(Ordering::SeqCst);
            assert_eq!(
                allocs, 0,
                "M5 scenario '{label}' performed {allocs} heap allocations inside iteration loop"
            );
            assert_eq!(
                reallocs, 0,
                "M5 scenario '{label}' performed {reallocs} heap reallocations inside iteration loop"
            );
            assert!(total_leaves > (M5_ITERS * k) as u32);
            assert!(
                total_cat_words > 0,
                "M5 scenario '{label}' must actually exercise Fisher categorical bitset encoding inside zero-alloc loop"
            );
            let flat = tree_buf.to_flat_tree(n_cols).unwrap();
            assert_eq!(flat.num_leaves(), tree_buf.num_leaves);
        };

    let make_m5_cfg = |objective: ObjectiveSpec, mode: ParallelMode| BoostingConfig {
        objective,
        n_estimators: M5_ITERS as u32,
        learning_rate: 0.1,
        subsample: 1.0,
        colsample_bytree: 1.0,
        colsample_bynode: 1.0,
        binning,
        growth: TreeGrowthConfig {
            policy: TreeGrowthPolicy::LeafWise {
                num_leaves: 12,
                max_depth: Some(5),
            },
            min_child_samples: 5,
            min_child_weight: 1e-4,
            min_split_gain: 0.0,
        },
        regularization: RegularizationConfig {
            reg_alpha: 0.1,
            reg_lambda: 1.0,
            max_delta_step: Some(2.0),
            path_smooth: 1.0,
            cat_l2: 2.0,
            cat_smooth: 5.0,
            max_cat_to_onehot: 4,
            min_data_per_group: 4,
            max_cat_threshold: 32,
        },
        parallelism: ParallelismConfig {
            num_threads: Some(4),
            mode,
        },
        determinism: det,
        ..BoostingConfig::default()
    };

    // (a)+(d)+(e)+(f): L1 leaf renewal + Fisher Categorical (DenseU8 + DenseU16) + GOSS + Monotone + Interaction
    {
        let mut cfg = make_m5_cfg(ObjectiveSpec::L1, ParallelMode::ForceColWise);
        cfg.goss = Some(GossConfig {
            top_rate: 0.2,
            other_rate: 0.1,
        });
        cfg.monotone_constraints = Some(vec![1, -1, 0, 1, 0, 0, -1, 0]);
        cfg.interaction_constraints = Some(vec![vec![0, 1, 2], vec![3, 4, 5], vec![6, 7]]);
        run_zero_alloc_case(
            "L1 renewal + Fisher Cat (U8+U16) + GOSS + Monotone + Interaction (ColWise)",
            cfg,
            TrainingTargets::new(&y_tr_reg),
            None,
        );
    }

    // (a)+(d): Quantile(0.3) leaf renewal + Fisher Categorical (ForceRowWise!)
    {
        let cfg = make_m5_cfg(
            ObjectiveSpec::Quantile { alpha: 0.3 },
            ParallelMode::ForceRowWise,
        );
        run_zero_alloc_case(
            "Quantile(0.3) renewal + Fisher Cat (U8+U16) (RowWise)",
            cfg,
            TrainingTargets::new(&y_tr_reg),
            None,
        );
    }

    // (b)+(d)+(e)+(g): MulticlassSoftmax(K=4) + GOSS + Fisher Cat + Incremental MulticlassLogLoss EvalSet
    {
        let mut cfg = make_m5_cfg(
            ObjectiveSpec::MulticlassSoftmax { num_classes: 4 },
            ParallelMode::ForceColWise,
        );
        cfg.goss = Some(GossConfig {
            top_rate: 0.25,
            other_rate: 0.15,
        });
        let mc_metric = MulticlassLogLoss::new(4).unwrap();
        run_zero_alloc_case(
            "MulticlassSoftmax(K=4) + GOSS + Fisher Cat + MulticlassLogLoss EvalSet",
            cfg,
            TrainingTargets::new(&y_tr_mc),
            Some((&mc_metric, EvalTargets::new(&y_va_mc))),
        );
    }

    // (c)+(d)+(g): LambdaRank + LambdaRankScratch + Fisher Cat + Incremental NdcgAtK EvalSet
    {
        let cfg = make_m5_cfg(
            ObjectiveSpec::LambdaRank { ndcg_truncation: 5 },
            ParallelMode::ForceColWise,
        );
        let ndcg = NdcgAtK::new(Some(5)).unwrap();
        run_zero_alloc_case(
            "LambdaRank (LambdaRankScratch) + Fisher Cat + NdcgAtK EvalSet",
            cfg,
            TrainingTargets::new(&y_tr_rank).with_groups(&groups_tr),
            Some((&ndcg, EvalTargets::new(&y_va_rank).with_groups(&groups_va))),
        );
    }

    // (d)+(g): BinaryLogLoss + Fisher Cat + Incremental BinaryAuc EvalSet
    {
        let cfg = make_m5_cfg(ObjectiveSpec::BinaryLogLoss, ParallelMode::ForceColWise);
        run_zero_alloc_case(
            "BinaryLogLoss + Fisher Cat + BinaryAuc EvalSet",
            cfg,
            TrainingTargets::new(&y_tr_bin),
            Some((&BinaryAuc, EvalTargets::new(&y_va_bin))),
        );
    }
}

fn verify_wave2b_zero_alloc_scenarios(pool4: &ThreadPool) {
    use arborsum_core::config::{BoostingType, DartConfig, GradHessPrecision};
    use arborsum_core::dataset::RowBlockView;
    use arborsum_core::rng::Xoshiro256PlusPlus;
    use arborsum_core::types::{FeatureKind, GradHess, GradHessF64};
    use arborsum_core::{GossConfig, StreamingQuantizer};
    use arborsum_gbdt::{
        EarlyStoppingTracker, EvalTargets, Mape, Metric, MulticlassOvaLogLoss, NdcgAtK, Objective,
    };

    const W2B_ITERS: usize = 8;
    pool4.broadcast(|_tid, _n| {});

    let n_train = 640usize;
    let n_val = 200usize;
    let n_cols = 8usize;
    let kinds = [
        FeatureKind::Numerical,
        FeatureKind::Numerical,
        FeatureKind::Categorical { cardinality: 16 },
        FeatureKind::Numerical,
        FeatureKind::Numerical,
        FeatureKind::Numerical,
        FeatureKind::Numerical,
        FeatureKind::Numerical,
    ];

    let mut rng = Xoshiro256PlusPlus::from_seed(202_602);
    let mut make_data = |n: usize| {
        let mut x = vec![0.0_f64; n * n_cols];
        let mut y_reg = vec![0.0_f64; n];
        let mut y_mc = vec![0.0_f64; n];
        let mut y_rank = vec![0.0_f64; n];
        let mut w = vec![0.0_f64; n];
        for r in 0..n {
            let x0 = rng.next_f64() * 4.0 - 2.0;
            let x1 = rng.next_f64() * 4.0 - 2.0;
            let c2 = (r % 16) as f64;
            let base = r * n_cols;
            x[base] = x0;
            x[base + 1] = x1;
            x[base + 2] = c2;
            for c in 3..n_cols {
                x[base + c] = rng.next_f64() * 2.0 - 1.0;
            }
            let sig = 1.5 * x0 - 0.8 * x1 + if (r % 16) < 8 { 0.7 } else { -0.7 };
            y_reg[r] = sig;
            y_mc[r] = if sig < -1.0 {
                0.0
            } else if sig < 0.0 {
                1.0
            } else if sig < 1.0 {
                2.0
            } else {
                3.0
            };
            y_rank[r] = y_mc[r];
            w[r] = 1.0 + ((r % 3) as f64) * 0.5;
        }
        (x, y_reg, y_mc, y_rank, w)
    };

    let (x_tr, y_tr_reg, y_tr_mc, y_tr_rank, w_tr) = make_data(n_train);
    let (x_va, y_va_reg, y_va_mc, y_va_rank, w_va) = make_data(n_val);
    let groups_tr = vec![20_u32; n_train / 20];
    let groups_va = vec![20_u32; n_val / 20];

    let binning = BinningConfig {
        max_bin: 64,
        min_data_in_bin: 2,
        subsample_for_bin: n_train,
        enable_efb: false,
        max_efb_conflict_rate: 0.0,
        sparse_threshold: 0.7,
    };
    let det = DeterminismConfig {
        seed: 202_602,
        deterministic: true,
        deterministic_row_block_size: 128,
    };

    let tr_view = RowMajorView::try_new(&x_tr, n_train, n_cols).unwrap();
    let va_view = RowMajorView::try_new(&x_va, n_val, n_cols).unwrap();
    let (tr_ds, mappers) =
        QuantizedDataset::from_block(RowBlockView::from(tr_view), &kinds, &binning, &det, pool4)
            .unwrap();
    let mut sq =
        StreamingQuantizer::try_from_mappers(mappers.clone(), n_val, binning.sparse_threshold)
            .unwrap();
    sq.push_pass2(RowBlockView::from(va_view), pool4).unwrap();
    let (va_ds, _) = sq.finish().unwrap();

    let run_case = |label: &str,
                    cfg: BoostingConfig,
                    targets: TrainingTargets<'_>,
                    eval_metric: Option<(&dyn Metric, EvalTargets<'_>)>| {
        let mut ws = GbdtWorkspace::try_new(&cfg, &tr_ds, &mappers, pool4).unwrap();
        if cfg.grad_hess_precision == GradHessPrecision::F64 {
            assert!(
                ws.ordered_grads_f32_is_empty(),
                "scenario '{label}' double-allocated f32 ordered_grads under GradHessPrecision::F64"
            );
        } else {
            assert!(
                ws.ordered_grads_f64_is_empty(),
                "scenario '{label}' double-allocated f64 ordered_grads under GradHessPrecision::F32"
            );
        }

        let mut tree_buf = ws.allocate_tree_buffer();
        let base_scores = ws
            .init_scores_vec_from_targets(&targets, None, pool4)
            .unwrap();
        let k = ws.num_outputs();

        let mut val_scores = vec![0.0_f64; n_val * k];
        for row_chunk in val_scores.chunks_exact_mut(k) {
            row_chunk.copy_from_slice(&base_scores);
        }
        let mut val_order_scratch = vec![0_u32; n_val];
        let mut tracker = eval_metric.as_ref().map(|(m, _)| {
            EarlyStoppingTracker::with_rtol(100, m.higher_is_better(), 1e-6).unwrap()
        });

        ALLOC_CALLS.store(0, Ordering::SeqCst);
        REALLOC_CALLS.store(0, Ordering::SeqCst);
        TRACKING.store(true, Ordering::SeqCst);

        let mut total_leaves = 0_u32;
        for iter in 0..W2B_ITERS {
            ws.prepare_iteration_gradients_for_dataset(iter, &tr_ds, &targets, pool4)
                .unwrap();
            for out_idx in 0..k {
                ws.build_next_tree_into_buffer(
                    iter,
                    out_idx,
                    &tr_ds,
                    &mappers,
                    &targets,
                    pool4,
                    &mut tree_buf,
                )
                .unwrap();
                total_leaves += tree_buf.num_leaves;
                if eval_metric.is_some() {
                    ws.update_quantized_scores_for_last_tree(
                        &va_ds,
                        out_idx,
                        &mut val_scores,
                        pool4,
                    )
                    .unwrap();
                }
            }
            let loss = ws.eval_training_loss(&targets, pool4).unwrap();
            assert!(loss.is_finite());

            if let (Some((metric, eval_targets)), Some(tr)) = (&eval_metric, tracker.as_mut()) {
                let v_score = metric
                    .evaluate_with_scratch(&val_scores, eval_targets, &mut val_order_scratch, pool4)
                    .unwrap();
                let _ = tr.record(iter, v_score).unwrap();
            }
        }

        TRACKING.store(false, Ordering::SeqCst);
        let allocs = ALLOC_CALLS.load(Ordering::SeqCst);
        let reallocs = REALLOC_CALLS.load(Ordering::SeqCst);
        assert_eq!(
            allocs, 0,
            "Wave 2B scenario '{label}' performed {allocs} heap allocations inside iteration loop"
        );
        assert_eq!(
            reallocs, 0,
            "Wave 2B scenario '{label}' performed {reallocs} heap reallocations inside iteration loop"
        );
        assert!(total_leaves > (W2B_ITERS * k) as u32);
    };

    let base_cfg = |objective: ObjectiveSpec, mode: ParallelMode| BoostingConfig {
        objective,
        n_estimators: W2B_ITERS as u32,
        learning_rate: 0.1,
        subsample: 1.0,
        colsample_bytree: 1.0,
        colsample_bynode: 1.0,
        binning,
        growth: TreeGrowthConfig {
            policy: TreeGrowthPolicy::LeafWise {
                num_leaves: 10,
                max_depth: Some(4),
            },
            min_child_samples: 4,
            min_child_weight: 1e-4,
            min_split_gain: 0.0,
        },
        regularization: RegularizationConfig {
            reg_alpha: 0.05,
            reg_lambda: 1.0,
            ..RegularizationConfig::default()
        },
        parallelism: ParallelismConfig {
            num_threads: Some(4),
            mode,
        },
        determinism: det,
        ..BoostingConfig::default()
    };

    // 1. GradHessPrecision::F64 + ForceRowWise + GOSS + L2 + f64 targets/weights
    {
        let mut cfg = base_cfg(ObjectiveSpec::L2, ParallelMode::ForceRowWise)
            .with_grad_hess_precision(GradHessPrecision::F64);
        cfg.goss = Some(GossConfig::new(0.25, 0.15));
        run_case(
            "F64 + L2 + ForceRowWise + GOSS + f64 targets/weights",
            cfg,
            TrainingTargets::new_f64(&y_tr_reg).with_weights_f64(&w_tr),
            Some((
                &arborsum_gbdt::Rmse,
                EvalTargets::new_f64(&y_va_reg).with_weights_f64(&w_va),
            )),
        );
    }

    // 2. GradHessPrecision::F64 + MulticlassSoftmax(K=4)
    {
        let cfg = base_cfg(
            ObjectiveSpec::MulticlassSoftmax { num_classes: 4 },
            ParallelMode::ForceColWise,
        )
        .with_grad_hess_precision(GradHessPrecision::F64);
        let mc_metric = arborsum_gbdt::MulticlassLogLoss::new(4).unwrap();
        run_case(
            "F64 + MulticlassSoftmax(K=4)",
            cfg,
            TrainingTargets::new_f64(&y_tr_mc).with_weights_f64(&w_tr),
            Some((
                &mc_metric,
                EvalTargets::new_f64(&y_va_mc).with_weights_f64(&w_va),
            )),
        );
    }

    // 3. GradHessPrecision::F64 + LambdaRank
    {
        let cfg = base_cfg(
            ObjectiveSpec::LambdaRank { ndcg_truncation: 5 },
            ParallelMode::ForceColWise,
        )
        .with_grad_hess_precision(GradHessPrecision::F64);
        let ndcg = NdcgAtK::new(Some(5)).unwrap();
        run_case(
            "F64 + LambdaRank",
            cfg,
            TrainingTargets::new_f64(&y_tr_rank).with_groups(&groups_tr),
            Some((
                &ndcg,
                EvalTargets::new_f64(&y_va_rank).with_groups(&groups_va),
            )),
        );
    }

    // 4. GradHessPrecision::F64 + L1/Quantile renewal
    {
        let cfg = base_cfg(
            ObjectiveSpec::Quantile { alpha: 0.35 },
            ParallelMode::ForceColWise,
        )
        .with_grad_hess_precision(GradHessPrecision::F64);
        run_case(
            "F64 + Quantile(0.35) leaf renewal",
            cfg,
            TrainingTargets::new_f64(&y_tr_reg).with_weights_f64(&w_tr),
            None,
        );
    }

    // 5. Issue #8: Mape + leaf renewal + F64 + Mape metric
    {
        let cfg = base_cfg(ObjectiveSpec::Mape, ParallelMode::ForceColWise)
            .with_grad_hess_precision(GradHessPrecision::F64);
        run_case(
            "F64 + Mape + leaf renewal + Mape EvalSet",
            cfg,
            TrainingTargets::new_f64(&y_tr_reg).with_weights_f64(&w_tr),
            Some((
                &Mape,
                EvalTargets::new_f64(&y_va_reg).with_weights_f64(&w_va),
            )),
        );
    }

    // 6. Issue #8: MulticlassOva(K=4) + F64 + MulticlassOvaLogLoss
    {
        let cfg = base_cfg(
            ObjectiveSpec::MulticlassOva { num_classes: 4 },
            ParallelMode::ForceColWise,
        )
        .with_grad_hess_precision(GradHessPrecision::F64);
        let ova_metric = MulticlassOvaLogLoss::new(4).unwrap();
        run_case(
            "F64 + MulticlassOva(K=4) + MulticlassOvaLogLoss EvalSet",
            cfg,
            TrainingTargets::new_f64(&y_tr_mc).with_weights_f64(&w_tr),
            Some((
                &ova_metric,
                EvalTargets::new_f64(&y_va_mc).with_weights_f64(&w_va),
            )),
        );
    }

    // 7. Issue #8: XeNdcg + LambdaRankScratch + F64 + NdcgAtK
    {
        let cfg = base_cfg(
            ObjectiveSpec::XeNdcg {
                ndcg_truncation: Some(5),
            },
            ParallelMode::ForceColWise,
        )
        .with_grad_hess_precision(GradHessPrecision::F64);
        let ndcg = NdcgAtK::new(Some(5)).unwrap();
        run_case(
            "F64 + XeNdcg + LambdaRankScratch + NdcgAtK EvalSet",
            cfg,
            TrainingTargets::new_f64(&y_tr_rank).with_groups(&groups_tr),
            Some((
                &ndcg,
                EvalTargets::new_f64(&y_va_rank).with_groups(&groups_va),
            )),
        );
    }

    // 8. Issue #8: BoostingType::Rf + F64
    {
        let cfg = base_cfg(ObjectiveSpec::L2, ParallelMode::ForceColWise)
            .with_boosting(BoostingType::Rf)
            .with_subsample(0.8)
            .with_colsample_bytree(0.75)
            .with_grad_hess_precision(GradHessPrecision::F64);
        run_case(
            "F64 + BoostingType::Rf",
            cfg,
            TrainingTargets::new_f64(&y_tr_reg),
            None,
        );
    }

    // 9. Issue #8: BoostingType::Dart (active dropout, scalar + K=4 multiclass)
    {
        let dart = DartConfig::new().with_drop_rate(0.35).with_skip_drop(0.0);
        let cfg = base_cfg(ObjectiveSpec::L2, ParallelMode::ForceColWise)
            .with_dart(dart)
            .with_grad_hess_precision(GradHessPrecision::F64);
        run_case(
            "F64 + BoostingType::Dart (active dropout, scalar)",
            cfg,
            TrainingTargets::new_f64(&y_tr_reg),
            None,
        );
    }
    {
        let dart = DartConfig::new()
            .with_drop_rate(0.4)
            .with_skip_drop(0.0)
            .with_xgboost_dart_mode(true);
        let cfg = base_cfg(
            ObjectiveSpec::MulticlassOva { num_classes: 4 },
            ParallelMode::ForceColWise,
        )
        .with_dart(dart)
        .with_grad_hess_precision(GradHessPrecision::F64);
        run_case(
            "F64 + BoostingType::Dart (active dropout, K=4 MulticlassOva)",
            cfg,
            TrainingTargets::new_f64(&y_tr_mc),
            None,
        );
    }

    // 10. Custom Objective implementing `compute_gradients_f64` executes with (0, 0) allocs!
    {
        #[derive(Debug)]
        struct CustomF64L2;

        impl Objective for CustomF64L2 {
            fn name(&self) -> &'static str {
                "custom_f64_l2"
            }

            fn validate_targets(
                &self,
                data: &TrainingTargets<'_>,
                n_rows: usize,
            ) -> arborsum_core::Result<()> {
                arborsum_core::validate_l2_targets_slice(data.targets, n_rows)
            }

            fn init_scores(
                &self,
                data: &TrainingTargets<'_>,
                det: &DeterminismConfig,
                pool: &ThreadPool,
            ) -> arborsum_core::Result<Vec<f64>> {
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
            ) -> arborsum_core::Result<()> {
                for (i, dst) in out_gh.iter_mut().enumerate() {
                    let g = scores[i] - data.targets.at_f64(i);
                    *dst = GradHess::new(g as f32, 1.0);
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
            ) -> arborsum_core::Result<()> {
                for (i, dst) in out_gh.iter_mut().enumerate() {
                    *dst = GradHessF64::new(scores[i] - data.targets.at_f64(i), 1.0);
                }
                Ok(())
            }

            fn eval_loss(
                &self,
                scores: &[f64],
                data: &TrainingTargets<'_>,
                det: &DeterminismConfig,
                pool: &ThreadPool,
            ) -> arborsum_core::Result<f64> {
                arborsum_core::eval_l2_mse_slice(scores, data.targets, data.weights, det, pool)
            }
        }

        let cfg = base_cfg(ObjectiveSpec::L2, ParallelMode::ForceColWise)
            .with_grad_hess_precision(GradHessPrecision::F64);
        let custom_obj = CustomF64L2;
        let targets = TrainingTargets::new_f64(&y_tr_reg);
        let mut ws =
            GbdtWorkspace::try_new_for_objective(&cfg, &custom_obj, &tr_ds, &mappers, pool4)
                .unwrap();
        assert!(ws.ordered_grads_f32_is_empty());
        let mut tree_buf = ws.allocate_tree_buffer();
        let _ = ws
            .init_scores_with_objective(&custom_obj, &targets, None, pool4)
            .unwrap();

        ALLOC_CALLS.store(0, Ordering::SeqCst);
        REALLOC_CALLS.store(0, Ordering::SeqCst);
        TRACKING.store(true, Ordering::SeqCst);
        for iter in 0..W2B_ITERS {
            ws.build_next_tree_with_objective_into_buffer(
                iter,
                0,
                &custom_obj,
                &tr_ds,
                &mappers,
                &targets,
                pool4,
                &mut tree_buf,
            )
            .unwrap();
            let loss = ws
                .eval_training_loss_with_objective(&custom_obj, &targets, pool4)
                .unwrap();
            assert!(loss.is_finite());
        }
        TRACKING.store(false, Ordering::SeqCst);
        assert_eq!(ALLOC_CALLS.load(Ordering::SeqCst), 0);
        assert_eq!(REALLOC_CALLS.load(Ordering::SeqCst), 0);
    }
}
