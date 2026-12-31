//! Integration test verifying zero heap allocations across 100 simulated boosting iterations.

use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::alloc::System;

use arborsum_core::arena::{AlignedVec, ArenaSpec, TrainingScratchArena};
use arborsum_core::config::ParallelismConfig;
use arborsum_core::dataset::{
    BundledColumn, ColMajorView, CsrView, FeatureColumn, FeatureColumnMeta,
    INACTIVE_BUNDLE_BIN_SLOT, RowBlockView, RowMajorView,
};
use arborsum_core::kernels::{
    FixedGlSimdRule, KernelBackend, LinearSimdNode, MathBackend, ObliviousLinearSimdView,
    ShapFeatureCond, accum_vector_bundle_raw_contiguous, accum_vector_bundle_raw_indexed,
    accumulate_oblivious_cell_unconstrained_gains, build_vector_column_histogram_contiguous,
    build_vector_column_histogram_indexed, eval_linear_hot_interactions_simd,
    eval_linear_hot_tree_simd, eval_oblivious_linear_vec_simd, exp_clamped_scaled_f64_into,
    exp_f64, exp_f64_into, exp_f64_into_with_backend, exp_shifted_f64_into,
    finalize_interactions_matrix_simd, gather_vector_grads_indexed, is_avx2_fma_available,
    is_avx512_available, ln_1p_f64, ln_1p_f64_into, ln_1p_f64_into_with_backend, ln_f64,
    ln_f64_into, ln_f64_into_with_backend, merge_vector_histograms_in_place,
    pack_vector_grads_interleaved, pd_accumulate_unwound_leaf_scalar,
    pd_accumulate_unwound_leaf_vec, pd_fused_leaf_weights, pd_poly_extend_cold, pd_poly_extend_hot,
    pd_poly_unwind_single, reconstruct_vector_most_freq_bin,
    scan_vector_unconstrained_numerical_split, shap_inter_propagate_ancestors,
    shap_quad_add_in_place, shap_quad_dot_checked, shap_quad_hadamard_into, shap_quad_scale_into,
    shap_quad_scale_mul_into, shap_vec_contract_quad_add, shap_vec_outer_init,
    sigmoid_pair_f64_into, subtract_vector_histograms, subtract_vector_histograms_in_place,
    sum_vector_grads_contiguous, sum_vector_grads_indexed,
};
use arborsum_core::parallel::{CpuTopology, ThreadPool};
use arborsum_core::tree::{
    FlatTree, ObliviousSplit, ObliviousTree, PostTransform, TreeEnsemble, TreeNode,
};
use arborsum_core::types::{FeatureKind, GradHess, GradHessF64, HistBin};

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

    // Run all additional zero-alloc gates in the same single-test binary so libtest never
    // spawns concurrent test threads while the process-global CountingAllocator is tracking.
    assert_issue12_and_issue17_seq_leaf_and_ensemble_predict_zero_alloc();
    assert_kernels_math_zero_alloc();
    assert_kernels_vector_hist_zero_alloc();
    assert_kernels_shap_simd_zero_alloc();
    assert_tree_ensemble_avx512_predict_zero_alloc();
    assert_cached_pool_and_topology_zero_alloc();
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

fn run_zero_alloc_gate<F: FnOnce()>(label: &str, f: F) {
    ALLOC_CALLS.store(0, Ordering::SeqCst);
    REALLOC_CALLS.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);
    f();
    TRACKING.store(false, Ordering::SeqCst);
    let allocs = ALLOC_CALLS.load(Ordering::SeqCst);
    let reallocs = REALLOC_CALLS.load(Ordering::SeqCst);
    assert_eq!(
        (allocs, reallocs),
        (0, 0),
        "{label}: expected (0, 0) heap allocations/reallocations, observed ({allocs}, {reallocs})"
    );
}

fn available_kernel_backends() -> Vec<KernelBackend> {
    let mut bks = vec![KernelBackend::Scalar, KernelBackend::Auto];
    if KernelBackend::Avx2.resolve().is_ok() {
        bks.push(KernelBackend::Avx2);
    }
    if KernelBackend::Avx512.resolve().is_ok() {
        bks.push(KernelBackend::Avx512);
    }
    bks
}

fn assert_kernels_math_zero_alloc() {
    let mut backends = vec![MathBackend::Scalar, MathBackend::Auto];
    if is_avx2_fma_available() {
        backends.push(MathBackend::Avx2Fma);
    }
    if is_avx512_available() {
        backends.push(MathBackend::Avx512);
    }

    // Length 263 exercises full L1d tile (256) + unaligned AVX-512/AVX2 tail (7).
    const N: usize = 263;
    let src_exp: Vec<f64> = (0..N)
        .map(|i| match i % 11 {
            0 => -745.5,
            1 => 700.0,
            2 => f64::from_bits(1),
            3 => -0.0,
            _ => ((i as f64) - 130.0) * 0.25,
        })
        .collect();
    let src_ln: Vec<f64> = (0..N)
        .map(|i| {
            if i == 13 {
                f64::from_bits(1) // positive subnormal cold path
            } else {
                0.01 + (i as f64) * 0.37
            }
        })
        .collect();
    let src_ln1p: Vec<f64> = (0..N)
        .map(|i| {
            if i == 17 {
                -0.0
            } else {
                -0.5 + (i as f64) * 0.015
            }
        })
        .collect();

    let mut dst = vec![0.0_f64; N];
    let mut out_p = vec![0.0_f64; N];
    let mut out_q = vec![0.0_f64; N];
    let mut scalar_sum = 0.0_f64;

    run_zero_alloc_gate("kernels::math::*", || {
        scalar_sum += exp_f64(0.5) + ln_f64(2.5) + ln_1p_f64(1e-6);
        exp_f64_into(&src_exp, &mut dst).unwrap();
        ln_f64_into(&src_ln, &mut dst).unwrap();
        ln_1p_f64_into(&src_ln1p, &mut dst).unwrap();

        for &bk in &backends {
            exp_f64_into_with_backend(&src_exp, &mut dst, bk).unwrap();
            ln_f64_into_with_backend(&src_ln, &mut dst, bk).unwrap();
            ln_1p_f64_into_with_backend(&src_ln1p, &mut dst, bk).unwrap();
            exp_clamped_scaled_f64_into(&src_exp, -50.0, 50.0, -0.5, &mut dst, bk).unwrap();
            exp_shifted_f64_into(&src_exp, 3.25, &mut dst, bk).unwrap();
            sigmoid_pair_f64_into(&src_exp, &mut out_p, &mut out_q, bk).unwrap();
        }
    });

    assert!(scalar_sum.is_finite());
    assert!(out_p.iter().all(|v| (0.0..=1.0).contains(v)));
    assert!(out_q.iter().all(|v| (0.0..=1.0).contains(v)));
}

fn assert_kernels_vector_hist_zero_alloc() {
    let backends = available_kernel_backends();
    const N: usize = 67;
    const K: usize = 7;
    const K_WIDE: usize = 35;
    const NB: usize = 17;

    let cm_f32: Vec<GradHess> = (0..N * K)
        .map(|i| GradHess::new(((i % 19) as f32) - 9.0, 1.0 + ((i % 5) as f32) * 0.2))
        .collect();
    let cm_f64: Vec<GradHessF64> = (0..N * K)
        .map(|i| GradHessF64::new(((i % 19) as f64) - 9.0, 1.0 + ((i % 5) as f64) * 0.2))
        .collect();
    let mut row_f32 = vec![GradHess::default(); N * K];
    let mut row_f64 = vec![GradHessF64::default(); N * K];
    let mut ord_f32 = vec![GradHess::default(); N * K];
    let mut ord_f64 = vec![GradHessF64::default(); N * K];
    let indices: Vec<u32> = (0..N as u32).filter(|r| r % 3 != 1).collect();
    let mut sums = vec![HistBin::zero(); K];

    let mut u8_bins = AlignedVec::<u8, 64>::try_zeroed(N).unwrap();
    for (r, b) in u8_bins.iter_mut().enumerate() {
        *b = ((r * 7 + 1) % NB) as u8;
    }
    let col_u8 = FeatureColumn::try_new_dense_u8(u8_bins, NB as u16).unwrap();
    let meta_u8 = FeatureColumnMeta {
        kind: FeatureKind::Numerical,
        num_bins: NB as u16,
        default_bin: 0,
        most_freq_bin: 0,
        missing_bin: None,
        has_missing: false,
        is_trivial: false,
        sparse_rate: 0.0,
    };

    let mut sp_rows = AlignedVec::<u32, 64>::try_with_capacity(16).unwrap();
    let mut sp_vals = AlignedVec::<u16, 64>::try_with_capacity(16).unwrap();
    for r in (0..N).step_by(5) {
        sp_rows.try_push(r as u32).unwrap();
        let mut b = ((r * 3 + 2) % NB) as u16;
        if b == 1 {
            b = 2;
        }
        sp_vals.try_push(b).unwrap();
    }
    let col_sp16 =
        FeatureColumn::try_new_sparse_u16(N, NB as u16, sp_rows.clone(), sp_vals.clone(), 1)
            .unwrap();
    let meta_sp16 = FeatureColumnMeta {
        kind: FeatureKind::Numerical,
        num_bins: NB as u16,
        default_bin: 1,
        most_freq_bin: 1,
        missing_bin: None,
        has_missing: false,
        is_trivial: false,
        sparse_rate: 0.8,
    };

    let bcol_sp16 = BundledColumn::SparseU16 {
        num_rows: N,
        row_indices: sp_rows,
        bins: sp_vals,
    };
    let mut lut = vec![INACTIVE_BUNDLE_BIN_SLOT; NB];
    for (bb, slot) in lut.iter_mut().enumerate().skip(1) {
        *slot = (bb % 12) as u32;
    }

    let mut hist_a = vec![HistBin::zero(); NB * K];
    let mut cnt_a = vec![0u32; NB];
    let mut hist_b = vec![HistBin::zero(); NB * K];
    let mut cnt_b = vec![0u32; NB];
    let mut hist_out = vec![HistBin::zero(); NB * K];
    let mut cnt_out = vec![0u32; NB];
    let mut b_hist = vec![HistBin::zero(); 12 * K];
    let mut b_cnt = vec![0u32; 12];

    // Wide K=35 buffers (> 32 stack threshold) to prove streaming path is also 0-alloc
    let hist_wide: Vec<HistBin> = (0..NB * K_WIDE)
        .map(|i| HistBin {
            sum_grad: ((i % 13) as f64) - 6.0,
            sum_hess: 1.5,
        })
        .collect();
    let cnt_wide = vec![4u32; NB];
    let ps_wide = vec![
        HistBin {
            sum_grad: 0.0,
            sum_hess: (NB as f64) * 1.5,
        };
        K_WIDE
    ];
    let pg_wide = vec![0.0_f64; K_WIDE];
    let lvl_cnt = vec![1u32; NB - 1];
    let mut ob_gains = vec![0.0_f64; NB - 1];
    let mut ob_any = vec![0u8; NB - 1];
    let mut pg_k = vec![0.0_f64; K];

    run_zero_alloc_gate("kernels::vector_hist::*", || {
        for &bk in &backends {
            pack_vector_grads_interleaved(&cm_f32, N, K, &mut row_f32, bk).unwrap();
            pack_vector_grads_interleaved(&cm_f64, N, K, &mut row_f64, bk).unwrap();
            gather_vector_grads_indexed(&row_f32, &indices, K, &mut ord_f32, bk).unwrap();
            gather_vector_grads_indexed(&row_f64, &indices, K, &mut ord_f64, bk).unwrap();
            sum_vector_grads_contiguous(&row_f32, N, K, 32, &mut sums, bk).unwrap();
            sum_vector_grads_contiguous(&row_f64, N, K, 32, &mut sums, bk).unwrap();
            sum_vector_grads_indexed(&row_f32, &indices, K, 32, &mut sums, bk).unwrap();
            sum_vector_grads_indexed(&row_f64, &indices, K, 32, &mut sums, bk).unwrap();

            build_vector_column_histogram_contiguous(
                &col_u8,
                &meta_u8,
                0..N,
                &row_f32,
                K,
                &sums,
                true,
                &mut hist_a,
                &mut cnt_a,
                bk,
            )
            .unwrap();
            build_vector_column_histogram_indexed(
                &col_sp16,
                &meta_sp16,
                &indices,
                true,
                &ord_f64,
                K,
                &sums,
                true,
                &mut hist_b,
                &mut cnt_b,
                bk,
            )
            .unwrap();
            let _ = reconstruct_vector_most_freq_bin(
                &mut hist_b,
                &mut cnt_b,
                NB,
                1,
                K,
                &sums,
                indices.len() as u32,
                bk,
            )
            .unwrap();

            accum_vector_bundle_raw_contiguous(
                &bcol_sp16,
                0..N,
                &row_f32,
                K,
                &lut,
                12,
                &mut b_hist,
                &mut b_cnt,
                bk,
            )
            .unwrap();
            accum_vector_bundle_raw_indexed(
                &bcol_sp16,
                &indices,
                true,
                &ord_f64,
                K,
                &lut,
                12,
                &mut b_hist,
                &mut b_cnt,
                bk,
            )
            .unwrap();

            merge_vector_histograms_in_place(&mut hist_a, &mut cnt_a, &hist_b, &cnt_b, NB, K, bk)
                .unwrap();
            let _ = subtract_vector_histograms(
                &hist_a,
                &cnt_a,
                &hist_b,
                &cnt_b,
                NB,
                K,
                &mut hist_out,
                &mut cnt_out,
                bk,
            )
            .unwrap();
            let _ = subtract_vector_histograms_in_place(
                &mut hist_a,
                &mut cnt_a,
                &hist_b,
                &cnt_b,
                NB,
                K,
                bk,
            )
            .unwrap();

            for ch in 0..K {
                pg_k[ch] = (sums[ch].sum_grad * sums[ch].sum_grad) / (sums[ch].sum_hess + 1.0);
            }
            let _ = scan_vector_unconstrained_numerical_split(
                &hist_a,
                &cnt_a,
                NB,
                NB,
                false,
                K,
                &sums,
                &pg_k,
                cnt_a.iter().sum(),
                0.0,
                2,
                0.0,
                1.0,
                bk,
            )
            .unwrap();
            let _ = scan_vector_unconstrained_numerical_split(
                &hist_wide,
                &cnt_wide,
                NB,
                NB,
                false,
                K_WIDE,
                &ps_wide,
                &pg_wide,
                cnt_wide.iter().sum(),
                0.0,
                2,
                0.0,
                1.0,
                bk,
            )
            .unwrap();

            ob_gains.fill(0.0);
            ob_any.fill(0);
            accumulate_oblivious_cell_unconstrained_gains(
                &hist_a,
                &cnt_a,
                &lvl_cnt,
                NB,
                K,
                cnt_a.iter().sum(),
                &sums,
                &pg_k,
                2,
                0.0,
                1.0,
                &mut ob_gains,
                &mut ob_any,
                bk,
            )
            .unwrap();
        }
    });
}

fn make_rule<const NQ: usize>() -> FixedGlSimdRule<NQ> {
    let mut u = [0.0; NQ];
    let mut one_minus_u = [0.0; NQ];
    let mut neg_inv_one_minus_u = [0.0; NQ];
    let mut w = [0.0; NQ];
    for q in 0..NQ {
        let uq = (q as f64 + 0.5) / (NQ as f64);
        u[q] = uq;
        one_minus_u[q] = 1.0 - uq;
        neg_inv_one_minus_u[q] = -1.0 / (1.0 - uq);
        w[q] = 1.0 / (NQ as f64);
    }
    FixedGlSimdRule {
        u,
        one_minus_u,
        neg_inv_one_minus_u,
        w,
    }
}

fn make_linear_nodes<const NQ: usize>(rule: &FixedGlSimdRule<NQ>) -> Vec<LinearSimdNode<NQ>> {
    let make_node = |feat: u32,
                     lf: u16,
                     thresh: f64,
                     rl: f64,
                     rr: f64,
                     c0: u32,
                     c1: u32,
                     lv0: f64,
                     lv1: f64| {
        let mut hot_p_mult = [[0.0; NQ]; 2];
        let mut hot_delta = [[0.0; NQ]; 2];
        for (dir, r) in [rl, rr].into_iter().enumerate() {
            for q in 0..NQ {
                hot_p_mult[dir][q] = rule.u[q] + r * rule.one_minus_u[q];
                hot_delta[dir][q] = (1.0 - r) * rule.w[q];
            }
        }
        LinearSimdNode {
            threshold: thresh,
            r_child: [rl, rr],
            leaf_val: [lv0, lv1],
            hot_p_mult,
            hot_delta,
            child: [c0, c1],
            feature: feat,
            local_feat: lf,
            flags: 0,
            rep_offset: u32::MAX,
        }
    };
    vec![
        make_node(0, 0, 0.5, 0.4, 0.6, 1, 2, 0.0, 0.0),
        make_node(1, 1, -0.2, 0.5, 0.5, u32::MAX, u32::MAX, -1.0, 0.5),
        make_node(2, 2, 0.3, 0.3, 0.7, u32::MAX, u32::MAX, 0.75, 2.0),
    ]
}

fn assert_kernels_shap_simd_zero_alloc() {
    let backends = available_kernel_backends();
    let rule4 = make_rule::<4>();
    let rule8 = make_rule::<8>();
    let nodes4 = make_linear_nodes(&rule4);
    let nodes8 = make_linear_nodes(&rule8);
    let rep_cold: [f64; 0] = [];
    let x_local = [0.25, -0.5, 0.8];
    let local_to_global = [0u32, 1, 2];
    let subtree_mask = [0b111u64, 0b010, 0b100];

    let mut phi_out = [0.0_f64; 4];
    let mut hot_dir_cache = [0u8; 3];
    let mut feat_o_cache = [0u64; 3];
    let mut p_cache4 = [0.0_f64; 3 * 4];
    let mut p_cache8 = [0.0_f64; 3 * 8];
    let mut main_k = [0.0_f64; 4];
    let mut out_k = [0.0_f64; 16];

    // Quadrature & vector-leaf buffers
    const NQ: usize = 9;
    const K_DIM: usize = 7;
    let a = [0.5_f64; NQ];
    let b = [1.25_f64; NQ];
    let mut dst_q = [0.0_f64; NQ];
    let v_leaf = [0.1_f64, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7];
    let mut b_qk = [0.0_f64; NQ * K_DIM];
    let mut phi_k = [0.0_f64; K_DIM];

    // Oblivious linear vec (depth = 4 => nq = 2, leaves = 16, internal = 15)
    const DEPTH: usize = 4;
    const N_LEAVES: usize = 1 << DEPTH;
    const N_INT: usize = N_LEAVES - 1;
    const NQ_OB: usize = 2;
    let level_local_feat = [0u32, 1, 2, 3];
    let leaf_values = vec![0.25_f64; N_LEAVES * K_DIM];
    let r_left = vec![0.45_f64; N_INT];
    let r_right = vec![0.55_f64; N_INT];
    let node_flags = vec![0u8; N_INT];
    let rep_offset = vec![u32::MAX; N_INT];
    let hot_quad = vec![0.5_f64; N_INT * 4 * NQ_OB];
    let ob_view = ObliviousLinearSimdView {
        depth: DEPTH,
        level_local_feat: &level_local_feat,
        leaf_values: &leaf_values,
        r_left: &r_left,
        r_right: &r_right,
        node_flags: &node_flags,
        rep_offset: &rep_offset,
        hot_quad: &hot_quad,
        rep_cold_quad: &[],
    };
    let mut ob_b_scratch = vec![0.0_f64; (DEPTH + 2) * NQ_OB * K_DIM];
    let mut ob_phi_local = vec![0.0_f64; 4 * K_DIM];
    let mut level_go_left = [false; 16];
    level_go_left[0] = true;
    level_go_left[2] = true;

    // PathDependent buffers (m = 10 >= 8 to hit AVX2/AVX-512 kernels!)
    const M: usize = 10;
    let c_in = [0.25_f64; M + 1];
    let mut c_out = [0.0_f64; M + 2];
    let mut q_out = [0.0_f64; M];
    let w_next = [0.1_f64; M + 1];
    let mut w_eff = [0.0_f64; M];
    let path_feat: [u32; M] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
    let path_z = [0.4_f64; M];
    let mut pd_phi_scalar = [0.0_f64; M];
    let mut pd_phi_vec = [0.0_f64; M * K_DIM];

    // Ancestor interaction propagation + finalize buffers
    let anc_gf = [0usize, 1, 2, 3, 0];
    let anc_delta = [0.2_f64; 5 * NQ];
    let d_b = [0.3_f64; NQ];
    let active_feats = [0u32, 1, 2];

    run_zero_alloc_gate("kernels::shap_simd::*", || {
        for &bk in &backends {
            phi_out.fill(0.0);
            eval_linear_hot_tree_simd::<4>(
                &nodes4,
                &rep_cold,
                0,
                &rule4,
                &x_local,
                false,
                &mut phi_out,
                bk,
            );
            eval_linear_hot_tree_simd::<8>(
                &nodes8,
                &rep_cold,
                0,
                &rule8,
                &x_local,
                false,
                &mut phi_out,
                bk,
            );

            shap_quad_hadamard_into(&mut dst_q, &a, &b, bk);
            shap_quad_scale_mul_into(&mut dst_q, &a, 0.75, &b, bk);
            shap_quad_scale_into(&mut dst_q, 1.5, &a, bk);
            shap_quad_add_in_place(&mut dst_q, &b, bk);
            let _ = shap_quad_dot_checked(&a, &b, bk).unwrap();

            ob_phi_local.fill(0.0);
            eval_oblivious_linear_vec_simd(
                &ob_view,
                K_DIM,
                &level_go_left,
                ShapFeatureCond::None,
                &mut ob_b_scratch,
                &mut ob_phi_local,
                bk,
            )
            .unwrap();
            shap_vec_outer_init(&a, &v_leaf, NQ, K_DIM, &mut b_qk, bk);
            phi_k.fill(0.0);
            shap_vec_contract_quad_add(&b, &b_qk, NQ, K_DIM, &mut phi_k, bk).unwrap();

            pd_poly_extend_hot(&c_in, M, 0.45, &mut c_out, bk);
            pd_poly_extend_cold(&c_in, M, 0.45, &mut c_out, bk);
            pd_poly_unwind_single(&c_in, M, 0.45, &mut q_out, bk);
            let _ = pd_fused_leaf_weights(&w_next, &c_in, M, 0.3, 0.7, true, &mut w_eff, bk);
            pd_phi_scalar.fill(0.0);
            pd_accumulate_unwound_leaf_scalar(
                M,
                0x3FF,
                0.5,
                1.25,
                &path_feat,
                &path_z,
                &w_eff,
                &c_in,
                &mut pd_phi_scalar,
                bk,
            );
            pd_phi_vec.fill(0.0);
            pd_accumulate_unwound_leaf_vec(
                M,
                0x3FF,
                0.5,
                &path_feat,
                &path_z,
                &w_eff,
                &c_in,
                &v_leaf,
                K_DIM,
                &mut pd_phi_vec,
                bk,
            );

            main_k.fill(0.0);
            out_k.fill(0.0);
            eval_linear_hot_interactions_simd::<4>(
                &nodes4,
                &subtree_mask,
                &rep_cold,
                0,
                &local_to_global,
                &rule4,
                &x_local,
                4,
                &mut hot_dir_cache,
                &mut feat_o_cache,
                &mut p_cache4,
                &mut main_k,
                &mut out_k,
                bk,
            );
            eval_linear_hot_interactions_simd::<8>(
                &nodes8,
                &subtree_mask,
                &rep_cold,
                0,
                &local_to_global,
                &rule8,
                &x_local,
                4,
                &mut hot_dir_cache,
                &mut feat_o_cache,
                &mut p_cache8,
                &mut main_k,
                &mut out_k,
                bk,
            );
            assert!(shap_inter_propagate_ancestors(
                &anc_gf, &anc_delta, 5, &d_b, NQ, 2, 4, &mut out_k, bk,
            ));
            finalize_interactions_matrix_simd(&active_feats, 4, &main_k, &mut out_k, bk);
        }
    });
}

fn assert_tree_ensemble_avx512_predict_zero_alloc() {
    const N_COLS: usize = 16;
    const N_MICRO: usize = 32;
    const N_BATCH: usize = 192;
    const K_VEC: usize = 7;

    // 1) Scalar FlatTree ensemble (deep enough to trigger Hybrid Top-6 + AVX-512 micro-batch/bulk)
    let flat_trees: Vec<FlatTree> = (0..8)
        .map(|i| {
            build_demo_tree(
                N_COLS,
                (i % N_COLS) as u32,
                ((i + 5) % N_COLS) as u32,
                ((i + 11) % N_COLS) as u32,
                (i as f64) * 0.04,
            )
        })
        .collect();
    let ens_flat_sig =
        TreeEnsemble::try_new(N_COLS, vec![0.1], PostTransform::Sigmoid, flat_trees).unwrap();

    // 2) VectorLeaf FlatTree ensemble (K = 7)
    let vl_leaf_vals: Vec<f64> = (0..4 * K_VEC).map(|i| ((i as f64) - 14.0) * 0.05).collect();
    let vl_trees: Vec<FlatTree> = (0..4)
        .map(|i| {
            FlatTree::try_new_vector(
                N_COLS,
                &[
                    TreeNode::numerical_split((i % N_COLS) as u32, 0.1, 1, 2, true, 0),
                    TreeNode::numerical_split(((i + 3) % N_COLS) as u32, -0.2, 3, 4, false, 1),
                    TreeNode::numerical_split(((i + 7) % N_COLS) as u32, 0.4, 5, 6, true, 1),
                    TreeNode::leaf(0.0, 0, 2),
                    TreeNode::leaf(0.0, 1, 2),
                    TreeNode::leaf(0.0, 2, 2),
                    TreeNode::leaf(0.0, 3, 2),
                ],
                K_VEC as u32,
                Some(&vl_leaf_vals),
                None,
                Vec::new(),
            )
            .unwrap()
        })
        .collect();
    let ens_flat_vl = TreeEnsemble::try_new_with_leaf_dim(
        N_COLS,
        vec![0.0; K_VEC],
        PostTransform::Softmax,
        K_VEC as u32,
        vl_trees,
    )
    .unwrap();

    // 3) ObliviousTree depth-6 scalar AND VectorLeaf (K = 7) ensembles
    let ob_splits: Vec<ObliviousSplit> = (0..6)
        .map(|d| ObliviousSplit::numerical((d * 2) as u32, (d as f64) * 0.1 - 0.25, d % 2 == 0))
        .collect();
    let ob_scalar_leaves: Vec<f64> = (0..64).map(|i| ((i as f64) - 32.0) * 0.02).collect();
    let ob_scalar_trees: Vec<ObliviousTree> = (0..6)
        .map(|_| {
            ObliviousTree::try_new(
                N_COLS,
                &ob_splits,
                &ob_scalar_leaves,
                1,
                Vec::new(),
                None,
                None,
            )
            .unwrap()
        })
        .collect();
    let ens_ob_scalar =
        TreeEnsemble::from_oblivious(N_COLS, vec![0.05], PostTransform::Exp, 1, ob_scalar_trees)
            .unwrap();

    let ob_vl_leaves: Vec<f64> = (0..64 * K_VEC)
        .map(|i| ((i as f64) - 200.0) * 0.01)
        .collect();
    let ob_vl_trees: Vec<ObliviousTree> = (0..4)
        .map(|_| {
            ObliviousTree::try_new(
                N_COLS,
                &ob_splits,
                &ob_vl_leaves,
                K_VEC as u32,
                Vec::new(),
                None,
                None,
            )
            .unwrap()
        })
        .collect();
    let ens_ob_vl = TreeEnsemble::from_oblivious(
        N_COLS,
        vec![0.0; K_VEC],
        PostTransform::Softmax,
        K_VEC as u32,
        ob_vl_trees,
    )
    .unwrap();

    // Pre-allocate RowMajor/ColMajor (f32 & f64) and CSR inputs
    let mut rm_f32 = vec![0.0_f32; N_BATCH * N_COLS];
    let mut rm_f64 = vec![0.0_f64; N_BATCH * N_COLS];
    let mut cm_f32 = vec![0.0_f32; N_BATCH * N_COLS];
    let mut cm_f64 = vec![0.0_f64; N_BATCH * N_COLS];
    let mut csr_indptr = Vec::with_capacity(N_BATCH + 1);
    let mut csr_indices = Vec::new();
    let mut csr_vals_f32 = Vec::new();
    csr_indptr.push(0usize);
    for r in 0..N_BATCH {
        for c in 0..N_COLS {
            let v = (((r * 19 + c * 11) % 37) as f64 - 18.0) * 0.08;
            rm_f32[r * N_COLS + c] = v as f32;
            rm_f64[r * N_COLS + c] = v;
            cm_f32[c * N_BATCH + r] = v as f32;
            cm_f64[c * N_BATCH + r] = v;
            if (r + c) % 3 != 0 {
                csr_indices.push(c as u32);
                csr_vals_f32.push(v as f32);
            }
        }
        csr_indptr.push(csr_indices.len());
    }

    let rm_micro_f32 = RowMajorView::try_new(&rm_f32[..N_MICRO * N_COLS], N_MICRO, N_COLS).unwrap();
    let rm_batch_f32 = RowMajorView::try_new(&rm_f32, N_BATCH, N_COLS).unwrap();
    let rm_batch_f64 = RowMajorView::try_new(&rm_f64, N_BATCH, N_COLS).unwrap();
    let cm_batch_f32 = ColMajorView::try_new(&cm_f32, N_BATCH, N_COLS).unwrap();
    let cm_batch_f64 = ColMajorView::try_new(&cm_f64, N_BATCH, N_COLS).unwrap();
    let csr_batch_f32 =
        CsrView::try_new(N_BATCH, N_COLS, &csr_indptr, &csr_indices, &csr_vals_f32).unwrap();

    let mut out_micro = vec![0.0_f64; N_MICRO];
    let mut out_batch = vec![0.0_f64; N_BATCH];
    let mut out_vl = vec![0.0_f64; N_BATCH * K_VEC];
    let mut leaf_flat = vec![0u32; N_BATCH * ens_flat_sig.num_trees()];
    let mut leaf_ob = vec![0u32; N_BATCH * ens_ob_scalar.num_trees()];

    // Warm up any one-time lazy TLS initialization (if any) outside the zero-alloc gate.
    ens_flat_sig
        .predict_row_major_f32_seq_into(rm_micro_f32, false, &mut out_micro)
        .unwrap();

    run_zero_alloc_gate(
        if is_avx512_available() {
            "TreeEnsemble AVX-512 predict paths"
        } else {
            "TreeEnsemble SIMD predict paths"
        },
        || {
            // Flat scalar (micro-batch + bulk + RM/CM/CSR + leaf matrix)
            ens_flat_sig
                .predict_row_major_f32_seq_into(rm_micro_f32, false, &mut out_micro)
                .unwrap();
            ens_flat_sig
                .predict_row_major_f32_seq_into(rm_batch_f32, true, &mut out_batch)
                .unwrap();
            ens_flat_sig
                .predict_row_major_f64_seq_into(rm_batch_f64, false, &mut out_batch)
                .unwrap();
            ens_flat_sig
                .predict_col_major_f32_seq_into(cm_batch_f32, false, &mut out_batch)
                .unwrap();
            ens_flat_sig
                .predict_col_major_f64_seq_into(cm_batch_f64, false, &mut out_batch)
                .unwrap();
            ens_flat_sig
                .predict_csr_f32_seq_into(csr_batch_f32, false, &mut out_batch)
                .unwrap();
            ens_flat_sig
                .predict_leaf_matrix_seq_into(RowBlockView::from(rm_batch_f32), &mut leaf_flat)
                .unwrap();

            // Flat VectorLeaf K=7
            ens_flat_vl
                .predict_row_major_f32_seq_into(rm_batch_f32, false, &mut out_vl)
                .unwrap();
            ens_flat_vl
                .predict_col_major_f32_seq_into(cm_batch_f32, true, &mut out_vl)
                .unwrap();

            // Oblivious depth-6 scalar (RM f32 transposed AVX-512 path, RM f64, CM f32/f64, leaf matrix)
            ens_ob_scalar
                .predict_row_major_f32_seq_into(rm_batch_f32, false, &mut out_batch)
                .unwrap();
            ens_ob_scalar
                .predict_row_major_f64_seq_into(rm_batch_f64, true, &mut out_batch)
                .unwrap();
            ens_ob_scalar
                .predict_col_major_f32_seq_into(cm_batch_f32, false, &mut out_batch)
                .unwrap();
            ens_ob_scalar
                .predict_col_major_f64_seq_into(cm_batch_f64, false, &mut out_batch)
                .unwrap();
            ens_ob_scalar
                .predict_leaf_matrix_seq_into(RowBlockView::from(rm_batch_f32), &mut leaf_ob)
                .unwrap();

            // Oblivious depth-6 VectorLeaf K=7
            ens_ob_vl
                .predict_row_major_f32_seq_into(rm_batch_f32, false, &mut out_vl)
                .unwrap();
            ens_ob_vl
                .predict_col_major_f64_seq_into(cm_batch_f64, true, &mut out_vl)
                .unwrap();
        },
    );

    assert!(out_batch.iter().all(|v| v.is_finite()));
    assert!(out_vl.iter().all(|v| v.is_finite()));
}

fn assert_cached_pool_and_topology_zero_alloc() {
    use arborsum_core::arena::PerThreadScratch;

    let cfg = ParallelismConfig::default();

    // Warm up OnceLock topology/env caches, cached pools, and worker TLS once outside the gate.
    let _ = CpuTopology::get().resolve_num_threads(&cfg).unwrap();
    let warm_4 = ThreadPool::cached(4).unwrap();
    warm_4.broadcast(|_, _| {});
    drop(warm_4);

    let warm_cfg = ThreadPool::from_config_cached(&cfg).unwrap();
    warm_cfg.broadcast(|_, _| {});
    let cfg_threads = warm_cfg.num_threads();
    drop(warm_cfg);

    let mut scratch = PerThreadScratch::<u64>::try_new_default(4.max(cfg_threads)).unwrap();
    let hits = AtomicUsize::new(0);

    run_zero_alloc_gate("cached_pool_and_topology_lookup_and_dispatch", || {
        for _ in 0..100usize {
            let n = CpuTopology::get().resolve_num_threads(&cfg).unwrap();
            assert_eq!(n, cfg_threads);
            let n_eff = ThreadPool::resolve_effective_threads(&cfg).unwrap();
            assert_eq!(n_eff, cfg_threads);

            let p4 = ThreadPool::cached(4).unwrap();
            let p4_clone = p4.clone();
            p4_clone.for_each_range(64, 8, |r| {
                hits.fetch_add(r.len(), Ordering::Relaxed);
            });
            p4.for_each_dynamic(64, 8, |_tid, r| {
                hits.fetch_add(r.len(), Ordering::Relaxed);
            });
            p4.broadcast(|_tid, _| {
                hits.fetch_add(1, Ordering::Relaxed);
            });
            scratch
                .for_each_thread(&p4, |_tid, slot| {
                    *slot = slot.wrapping_add(1);
                })
                .unwrap();
            drop(p4_clone);
            drop(p4);

            let pc = ThreadPool::from_config_cached(&cfg).unwrap();
            pc.for_each_range(64, 8, |r| {
                hits.fetch_add(r.len(), Ordering::Relaxed);
            });
            drop(pc);
        }
    });

    assert_eq!(hits.load(Ordering::Relaxed), 100 * (64 + 64 + 4 + 64));
    assert_eq!(scratch.iter().take(4).sum::<u64>(), 400);
    ThreadPool::clear_cache();
}
