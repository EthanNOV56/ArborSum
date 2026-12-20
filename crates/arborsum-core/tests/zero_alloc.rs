//! Integration test verifying zero heap allocations across 100 simulated boosting iterations.

use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::alloc::System;

use arborsum_core::arena::{AlignedVec, ArenaSpec, TrainingScratchArena};
use arborsum_core::dataset::{ColMajorView, CsrView, RowBlockView, RowMajorView};
use arborsum_core::parallel::ThreadPool;
use arborsum_core::tree::{FlatTree, PostTransform, TreeEnsemble, TreeNode};
use arborsum_core::types::{GradHess, HistBin};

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

#[derive(Debug)]
struct ThreadWorkState {
    local_hist: AlignedVec<HistBin, 64>,
    acc: u64,
}

// Test #51
#[test]
fn hundred_iterations_of_pool_and_arena_allocate_zero_bytes() {
    const NUM_THREADS: usize = 4;
    const NUM_ROWS: usize = 256;
    const NUM_FEATURES: usize = 8;
    const BINS_PER_FEATURE: usize = 16;
    const TOTAL_BINS: usize = NUM_FEATURES * BINS_PER_FEATURE;

    let pool = ThreadPool::new(NUM_THREADS).unwrap();
    let spec = ArenaSpec {
        num_rows: NUM_ROWS,
        hist_slots: 4,
        bins_per_slot: TOTAL_BINS,
        num_threads: NUM_THREADS,
    };
    let mut arena = TrainingScratchArena::try_new_with_scratch(spec, |_| ThreadWorkState {
        local_hist: AlignedVec::try_zeroed(TOTAL_BINS).unwrap(),
        acc: 0,
    })
    .unwrap();

    // Pre-allocate read-only training inputs outside the measured loop.
    let mut bins = AlignedVec::<u8, 64>::try_zeroed(NUM_ROWS * NUM_FEATURES).unwrap();
    for (idx, b) in bins.iter_mut().enumerate() {
        *b = ((idx * 13 + 7) % BINS_PER_FEATURE) as u8;
    }
    let mut source_grads = AlignedVec::<GradHess, 64>::try_zeroed(NUM_ROWS).unwrap();
    for (r, gh) in source_grads.iter_mut().enumerate() {
        *gh = GradHess::new((r as f32) * 0.125 - 16.0, 1.0 + (r % 5) as f32 * 0.25);
    }

    // One warmup epoch to ensure worker thread TLS state is initialized prior to counting.
    pool.broadcast(|_tid, _n| {});

    ALLOC_CALLS.store(0, Ordering::SeqCst);
    REALLOC_CALLS.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);

    let mut total_checksum = 0.0f64;
    let range_hits = AtomicUsize::new(0);
    let dyn_hits = AtomicUsize::new(0);
    let broadcast_hits = AtomicUsize::new(0);

    for iter in 0..100usize {
        arena.reset_for_tree();
        arena.histograms.zero_all();

        // Exercise static range, dynamic, and broadcast pool schedules.
        pool.for_each_range(NUM_ROWS, 16, |range| {
            range_hits.fetch_add(range.len(), Ordering::Relaxed);
        });
        pool.for_each_dynamic(NUM_ROWS, 16, |_tid, range| {
            dyn_hits.fetch_add(range.len(), Ordering::Relaxed);
        });
        pool.broadcast(|_tid, _n| {
            broadcast_hits.fetch_add(1, Ordering::Relaxed);
        });

        // Clear per-thread local histograms in parallel with zero allocations.
        arena
            .thread_scratch
            .for_each_thread(&pool, |_tid, state| {
                state.local_hist.zero_fill();
                state.acc = 0;
            })
            .unwrap();

        // Gather ordered gradients and accumulate histograms across threads.
        let ordered_len = arena
            .ordered_grads
            .gather_from_indices(&source_grads, arena.indices.active())
            .unwrap()
            .len();
        let ordered_slice = &arena.ordered_grads.as_slice()[..ordered_len];
        let bins_slice = bins.as_slice();

        arena
            .thread_scratch
            .for_each_dynamic(&pool, ordered_len, 16, |_tid, state, row_range| {
                for r in row_range {
                    let gh = ordered_slice[r];
                    state.acc = state.acc.wrapping_add((r as u64).wrapping_add(1));
                    for f in 0..NUM_FEATURES {
                        let bin = bins_slice[r * NUM_FEATURES + f] as usize;
                        state.local_hist[f * BINS_PER_FEATURE + bin].accumulate(gh);
                    }
                }
            })
            .unwrap();

        // Merge thread-local histograms into root slot 0 and seed child slot 1.
        {
            let (root, child) = arena.histograms.get_two_slots_mut(0, 1).unwrap();
            for state in arena.thread_scratch.iter() {
                for i in 0..TOTAL_BINS {
                    root[i].add_assign(state.local_hist[i]);
                }
            }
            for i in 0..TOTAL_BINS {
                child[i] = HistBin {
                    sum_grad: root[i].sum_grad * 0.25,
                    sum_hess: root[i].sum_hess * 0.25,
                };
            }
        }

        // Exercise out-of-place 3-slot subtraction and single-slot zeroing.
        {
            let (parent, sibling, dst) = arena
                .histograms
                .get_three_slots_for_subtract(0, 1, 2)
                .unwrap();
            for i in 0..TOTAL_BINS {
                dst[i] = HistBin::subtract(parent[i], sibling[i]);
            }
        }
        arena.histograms.zero_slot(3).unwrap();

        // Exercise in-place 2-slot subtraction on slots 0 and 1.
        {
            let (parent, sibling) = arena.histograms.get_two_slots_mut(0, 1).unwrap();
            for i in 0..TOTAL_BINS {
                parent[i] = HistBin::subtract(parent[i], sibling[i]);
            }
        }

        // Exercise DoubleIndexBuf partitioning, subrange copy, and ping-pong swap.
        {
            let (active, scratch) = arena.indices.active_and_scratch_mut();
            let shift = iter % NUM_ROWS;
            for (i, dst) in scratch.iter_mut().enumerate() {
                *dst = active[(i + shift) % NUM_ROWS];
            }
        }
        arena.indices.copy_scratch_range_to_active(0..32).unwrap();
        arena.indices.swap();

        let slot2 = arena.histograms.get_slot(2).unwrap();
        total_checksum += slot2[iter % TOTAL_BINS].sum_grad + slot2[iter % TOTAL_BINS].sum_hess;
    }

    TRACKING.store(false, Ordering::SeqCst);
    let alloc_calls = ALLOC_CALLS.load(Ordering::SeqCst);
    let realloc_calls = REALLOC_CALLS.load(Ordering::SeqCst);

    assert_eq!(
        alloc_calls, 0,
        "expected 0 heap allocations across 100 iterations, observed {alloc_calls}"
    );
    assert_eq!(
        realloc_calls, 0,
        "expected 0 heap reallocations across 100 iterations, observed {realloc_calls}"
    );
    assert_eq!(range_hits.load(Ordering::Relaxed), 100 * NUM_ROWS);
    assert_eq!(dyn_hits.load(Ordering::Relaxed), 100 * NUM_ROWS);
    assert_eq!(broadcast_hits.load(Ordering::Relaxed), 100 * NUM_THREADS);
    assert!(total_checksum.is_finite());

    // Run #12 & #17 zero-alloc verification in the same single-test binary so libtest never
    // spawns concurrent test threads while the process-global CountingAllocator is tracking.
    assert_issue12_and_issue17_seq_leaf_and_ensemble_predict_zero_alloc();
}

fn build_demo_tree(n_features: usize, f0: u32, f1: u32, f2: u32, offset: f64) -> FlatTree {
    FlatTree::try_new(
        n_features,
        &[
            TreeNode::numerical_split(f0, 0.25 + offset, 1, 2, true, 0),
            TreeNode::numerical_split(f1, -0.5 + offset, 3, 4, false, 1),
            TreeNode::numerical_split(f2, 0.75 - offset, 5, 6, true, 1),
            TreeNode::leaf(-1.25 + offset, 0, 2),
            TreeNode::leaf(0.35 - offset, 1, 2),
            TreeNode::leaf(0.85 + offset, 2, 2),
            TreeNode::leaf(2.15 - offset, 3, 2),
        ],
        None,
        Vec::new(),
    )
    .unwrap()
}

fn assert_issue12_and_issue17_seq_leaf_and_ensemble_predict_zero_alloc() {
    const N_ROWS: usize = 96;
    const N_STRIDE: usize = N_ROWS + 7;
    const N_COLS_NARROW: usize = 8;
    const N_COLS_WIDE: usize = 40;

    // Build narrow (L1d-transposed <= 32 cols) and wide (> 32 cols) trees & ensembles.
    let narrow_trees: Vec<FlatTree> = (0..6)
        .map(|i| {
            build_demo_tree(
                N_COLS_NARROW,
                (i % N_COLS_NARROW) as u32,
                ((i + 3) % N_COLS_NARROW) as u32,
                ((i + 5) % N_COLS_NARROW) as u32,
                (i as f64) * 0.05,
            )
        })
        .collect();
    let tree = narrow_trees[0].clone();
    let ens_narrow_soft = TreeEnsemble::try_new(
        N_COLS_NARROW,
        vec![0.1, -0.2, 0.3],
        PostTransform::Softmax,
        narrow_trees,
    )
    .unwrap();

    let wide_trees: Vec<FlatTree> = (0..4)
        .map(|i| {
            build_demo_tree(
                N_COLS_WIDE,
                (i * 9) as u32,
                (i * 9 + 4) as u32,
                (i * 9 + 7) as u32,
                (i as f64) * 0.03,
            )
        })
        .collect();
    let ens_wide_id = TreeEnsemble::try_new(
        N_COLS_WIDE,
        vec![-0.15],
        PostTransform::Identity,
        wide_trees,
    )
    .unwrap();

    // Prepare narrow RowMajor, compact ColMajor, strided ColMajor (with ±inf padding), and CSR.
    let mut rm_narrow_f64 = vec![0.0_f64; N_ROWS * N_COLS_NARROW];
    let mut cm_compact_f64 = vec![0.0_f64; N_ROWS * N_COLS_NARROW];
    let mut cm_strided_f64 = vec![f64::INFINITY; N_STRIDE * N_COLS_NARROW];
    let mut cm_strided_f32 = vec![f32::NEG_INFINITY; N_STRIDE * N_COLS_NARROW];
    let mut csr_indptr = Vec::with_capacity(N_ROWS + 1);
    let mut csr_indices = Vec::new();
    let mut csr_values_f64 = Vec::new();
    csr_indptr.push(0usize);

    for r in 0..N_ROWS {
        for c in 0..N_COLS_NARROW {
            let v = if (r + c) % 5 == 0 {
                0.0
            } else {
                (((r * 17 + c * 31) % 41) as f64 - 20.0) * 0.1
            };
            rm_narrow_f64[r * N_COLS_NARROW + c] = v;
            cm_compact_f64[c * N_ROWS + r] = v;
            cm_strided_f64[c * N_STRIDE + r] = v;
            cm_strided_f32[c * N_STRIDE + r] = v as f32;
            if v != 0.0 {
                csr_indices.push(c as u32);
                csr_values_f64.push(v);
            }
        }
        csr_indptr.push(csr_indices.len());
    }

    // Prepare wide strided ColMajor (> COL_MAJOR_TILE_MAX_COLS).
    let mut cm_wide_strided_f64 = vec![f64::NEG_INFINITY; N_STRIDE * N_COLS_WIDE];
    for c in 0..N_COLS_WIDE {
        for r in 0..N_ROWS {
            cm_wide_strided_f64[c * N_STRIDE + r] = (((r * 13 + c * 7) % 29) as f64 - 14.0) * 0.125;
        }
    }

    let rm_narrow_view = RowMajorView::try_new(&rm_narrow_f64, N_ROWS, N_COLS_NARROW).unwrap();
    let cm_compact_view = ColMajorView::try_new(&cm_compact_f64, N_ROWS, N_COLS_NARROW).unwrap();
    let cm_strided_view =
        ColMajorView::try_new_strided(&cm_strided_f64, N_ROWS, N_COLS_NARROW, N_STRIDE).unwrap();
    let cm_strided_view_f32 =
        ColMajorView::try_new_strided(&cm_strided_f32, N_ROWS, N_COLS_NARROW, N_STRIDE).unwrap();
    let csr_view_f64 = CsrView::try_new(
        N_ROWS,
        N_COLS_NARROW,
        &csr_indptr,
        &csr_indices,
        &csr_values_f64,
    )
    .unwrap();
    let cm_wide_strided_view =
        ColMajorView::try_new_strided(&cm_wide_strided_f64, N_ROWS, N_COLS_WIDE, N_STRIDE).unwrap();

    // Pre-allocate all output buffers outside the zero-allocation window.
    let mut leaf_compact = vec![u32::MAX; N_ROWS];
    let mut leaf_strided = vec![u32::MAX; N_ROWS];
    let mut leaf_strided_f32 = vec![u32::MAX; N_ROWS];
    let mut leaf_visited_compact = vec![u32::MAX; N_ROWS];
    let mut leaf_visited_strided = vec![u32::MAX; N_ROWS];

    let mut pred_cm_compact = vec![0.0_f64; N_ROWS * 3];
    let mut pred_cm_strided = vec![0.0_f64; N_ROWS * 3];
    let mut pred_csr = vec![0.0_f64; N_ROWS * 3];
    let mut pred_block_cm = vec![0.0_f64; N_ROWS * 3];
    let mut pred_block_csr = vec![0.0_f64; N_ROWS * 3];
    let mut pred_block_rm = vec![0.0_f64; N_ROWS * 3];
    let mut pred_wide = vec![0.0_f64; N_ROWS];

    ALLOC_CALLS.store(0, Ordering::SeqCst);
    REALLOC_CALLS.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);

    // Issue #12: FlatTree::{predict_leaf_block_seq_into, visit_leaf_block_seq}
    tree.predict_leaf_block_seq_into(RowBlockView::from(cm_compact_view), &mut leaf_compact)
        .unwrap();
    tree.predict_leaf_block_seq_into(RowBlockView::from(cm_strided_view), &mut leaf_strided)
        .unwrap();
    tree.predict_leaf_block_seq_into(
        RowBlockView::from(cm_strided_view_f32),
        &mut leaf_strided_f32,
    )
    .unwrap();
    tree.visit_leaf_block_seq(RowBlockView::from(cm_compact_view), |r, lid| {
        leaf_visited_compact[r] = lid;
    })
    .unwrap();
    tree.visit_leaf_block_seq(RowBlockView::from(cm_strided_view), |r, lid| {
        leaf_visited_strided[r] = lid;
    })
    .unwrap();

    // Issue #17: TreeEnsemble::predict_{col_major_f64,csr_f64,block}_seq_into
    ens_narrow_soft
        .predict_col_major_f64_seq_into(cm_compact_view, false, &mut pred_cm_compact)
        .unwrap();
    ens_narrow_soft
        .predict_col_major_f64_seq_into(cm_strided_view, false, &mut pred_cm_strided)
        .unwrap();
    ens_narrow_soft
        .predict_csr_f64_seq_into(csr_view_f64, false, &mut pred_csr)
        .unwrap();
    ens_narrow_soft
        .predict_block_seq_into(
            RowBlockView::from(cm_strided_view),
            false,
            &mut pred_block_cm,
        )
        .unwrap();
    ens_narrow_soft
        .predict_block_seq_into(RowBlockView::from(csr_view_f64), false, &mut pred_block_csr)
        .unwrap();
    ens_narrow_soft
        .predict_block_seq_into(
            RowBlockView::from(rm_narrow_view),
            false,
            &mut pred_block_rm,
        )
        .unwrap();
    ens_wide_id
        .predict_col_major_f64_seq_into(cm_wide_strided_view, false, &mut pred_wide)
        .unwrap();

    TRACKING.store(false, Ordering::SeqCst);
    let alloc_calls = ALLOC_CALLS.load(Ordering::SeqCst);
    let realloc_calls = REALLOC_CALLS.load(Ordering::SeqCst);

    assert_eq!(
        alloc_calls, 0,
        "expected 0 heap allocations in #12/#17 seq predict, observed {alloc_calls}"
    );
    assert_eq!(
        realloc_calls, 0,
        "expected 0 heap reallocations in #12/#17 seq predict, observed {realloc_calls}"
    );

    assert_eq!(leaf_compact, leaf_strided);
    assert_eq!(leaf_compact, leaf_visited_compact);
    assert_eq!(leaf_compact, leaf_visited_strided);
    assert!(leaf_strided_f32.iter().all(|&l| l < tree.num_leaves()));

    for other in [
        &pred_cm_strided,
        &pred_csr,
        &pred_block_cm,
        &pred_block_csr,
        &pred_block_rm,
    ] {
        for (i, (&a, &b)) in pred_cm_compact.iter().zip(other.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "prediction bit mismatch at {i}");
        }
    }
    assert!(pred_wide.iter().all(|v| v.is_finite()));
}
