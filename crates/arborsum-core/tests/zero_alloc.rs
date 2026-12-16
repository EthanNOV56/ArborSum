//! Integration test verifying zero heap allocations across 100 simulated boosting iterations.

use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::alloc::System;

use arborsum_core::arena::{AlignedVec, ArenaSpec, TrainingScratchArena};
use arborsum_core::parallel::ThreadPool;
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
}
