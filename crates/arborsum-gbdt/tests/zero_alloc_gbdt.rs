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
}
