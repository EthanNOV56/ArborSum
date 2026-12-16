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
            objective: sc.objective,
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
