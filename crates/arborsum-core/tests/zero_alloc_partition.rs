//! Integration test verifying zero heap allocations across 200+ multi-level `DataPartition`
//! splits covering `DenseU8`, `SparseU8`, `SparseU16`, `Trivial`, numerical & categorical
//! decisions, and both `deterministic = true` and `deterministic = false` parallel execution.

use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::alloc::System;

use arborsum_core::arena::{AlignedVec, DoubleIndexBuf};
use arborsum_core::config::DeterminismConfig;
use arborsum_core::parallel::ThreadPool;
use arborsum_core::partition::{
    DataPartition, NodeRange, PartitionBackend, PartitionColumn, SplitDecision, SplitKind,
};
use arborsum_core::rng::Xoshiro256PlusPlus;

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

// T17: Zero heap allocations across 100 full multi-level trees (> 700 splits) on 4 threads.
#[test]
fn hundred_multi_level_partition_trees_allocate_zero_bytes() {
    const NUM_THREADS: usize = 4;
    // Large enough (> 16_384) to trigger parallel execution in BOTH `deterministic = true`
    // and `deterministic = false` modes, including non-root subrange `parallel_copy_back`.
    const NUM_ROWS: usize = 20_480;

    let pool = ThreadPool::new(NUM_THREADS).unwrap();
    let mut partitioner = DataPartition::try_new(NUM_ROWS, NUM_THREADS).unwrap();
    let mut indices = DoubleIndexBuf::try_new(NUM_ROWS).unwrap();

    // Pre-allocate read-only test columns outside the measured section.
    let mut rng = Xoshiro256PlusPlus::from_seed(0xA2B0_5017);
    let mut dense_num = AlignedVec::<u8, 64>::try_zeroed(NUM_ROWS).unwrap();
    let mut dense_cat = AlignedVec::<u8, 64>::try_zeroed(NUM_ROWS).unwrap();
    for i in 0..NUM_ROWS {
        dense_num[i] = (rng.next_u64() % 256) as u8;
        dense_cat[i] = (rng.next_u64() % 128) as u8;
    }

    let mut sp8_rows = AlignedVec::<u32, 64>::new();
    let mut sp8_bins = AlignedVec::<u8, 64>::new();
    let mut sp16_rows = AlignedVec::<u32, 64>::new();
    let mut sp16_bins = AlignedVec::<u16, 64>::new();
    for r in 0..NUM_ROWS {
        if rng.next_u64().is_multiple_of(25) {
            sp8_rows.try_push(r as u32).unwrap();
            sp8_bins
                .try_push((1 + (rng.next_u64() % 63)) as u8)
                .unwrap();
        }
        if rng.next_u64().is_multiple_of(20) {
            sp16_rows.try_push(r as u32).unwrap();
            sp16_bins
                .try_push((1 + (rng.next_u64() % 1023)) as u16)
                .unwrap();
        }
    }

    let col_dense_num = PartitionColumn::DenseU8 {
        bins: dense_num.as_slice(),
        num_bins: 256,
    };
    let col_dense_cat = PartitionColumn::DenseU8 {
        bins: dense_cat.as_slice(),
        num_bins: 128,
    };
    let col_sparse_u8 = PartitionColumn::SparseU8 {
        num_rows: NUM_ROWS,
        num_bins: 64,
        row_indices: sp8_rows.as_slice(),
        bins: sp8_bins.as_slice(),
        most_freq_bin: 0,
    };
    let col_sparse_u16 = PartitionColumn::SparseU16 {
        num_rows: NUM_ROWS,
        num_bins: 1024,
        row_indices: sp16_rows.as_slice(),
        bins: sp16_bins.as_slice(),
        most_freq_bin: 0,
    };
    let col_trivial = PartitionColumn::Trivial { num_rows: NUM_ROWS };

    let cat_bs = [0xAAAA_5555_0F0F_F0F0u64, 0x3333_CCCC_1234_5678];
    let cat16_bs = [0x5555_5555_5555_5555u64; 16];

    let det_cfg = DeterminismConfig {
        seed: 42,
        deterministic: true,
        deterministic_row_block_size: 512,
    };
    let fast_cfg = DeterminismConfig {
        seed: 42,
        deterministic: false,
        deterministic_row_block_size: 2048,
    };

    // Warm up worker thread TLS before activating allocation tracking.
    pool.broadcast(|_tid, _n| {});

    ALLOC_CALLS.store(0, Ordering::SeqCst);
    REALLOC_CALLS.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);

    let mut total_splits = 0usize;
    let mut checksum = 0u64;

    for tree in 0..100usize {
        indices.reset_identity();
        let cfg = if tree.is_multiple_of(2) {
            &det_cfg
        } else {
            &fast_cfg
        };
        partitioner.set_backend(if tree.is_multiple_of(5) {
            PartitionBackend::Scalar
        } else {
            PartitionBackend::Auto
        });

        let root = partitioner.root_range();

        // Depth 0: DenseU8 numerical root split (full-buffer `indices.swap()` path).
        let dec0 = SplitDecision {
            kind: SplitKind::Numerical {
                threshold: 160 + (tree % 40) as u16,
            },
            missing_bin: Some(255),
            default_left: tree.is_multiple_of(2),
        };
        let (l1, r1) = partitioner
            .split(&mut indices, root, col_dense_num, dec0, cfg, &pool)
            .unwrap();
        total_splits += 1;

        // Depth 1 (left): DenseU8 categorical split (non-root subrange, > 16K on skewed threshold!).
        let dec1_l = SplitDecision {
            kind: SplitKind::CategoricalBitset {
                left_bitset: &cat_bs,
            },
            missing_bin: Some(127),
            default_left: tree.is_multiple_of(3),
        };
        let (ll, lr) = partitioner
            .split(&mut indices, l1, col_dense_cat, dec1_l, cfg, &pool)
            .unwrap();
        total_splits += 1;

        // Depth 1 (right): SparseU8 numerical split.
        let dec1_r = SplitDecision {
            kind: SplitKind::Numerical {
                threshold: (tree % 30) as u16,
            },
            missing_bin: Some(63),
            default_left: true,
        };
        let (rl, rr) = partitioner
            .split(&mut indices, r1, col_sparse_u8, dec1_r, cfg, &pool)
            .unwrap();
        total_splits += 1;

        // Depth 2: 4 splits spanning SparseU16 numerical, SparseU16 categorical, DenseU8, Trivial.
        let (lll, llr) = partitioner
            .split(
                &mut indices,
                ll,
                col_sparse_u16,
                SplitDecision {
                    kind: SplitKind::Numerical {
                        threshold: 250 + (tree % 100) as u16,
                    },
                    missing_bin: Some(1023),
                    default_left: false,
                },
                cfg,
                &pool,
            )
            .unwrap();
        let (lrl, lrr) = partitioner
            .split(
                &mut indices,
                lr,
                col_sparse_u16,
                SplitDecision {
                    kind: SplitKind::CategoricalBitset {
                        left_bitset: &cat16_bs,
                    },
                    missing_bin: Some(1023),
                    default_left: true,
                },
                cfg,
                &pool,
            )
            .unwrap();
        let (rll, rlr) = partitioner
            .split(
                &mut indices,
                rl,
                col_dense_num,
                SplitDecision {
                    kind: SplitKind::Numerical { threshold: 64 },
                    missing_bin: None,
                    default_left: false,
                },
                cfg,
                &pool,
            )
            .unwrap();
        let (rrl, rrr) = partitioner
            .split(
                &mut indices,
                rr,
                col_trivial,
                SplitDecision {
                    kind: SplitKind::Numerical { threshold: 0 },
                    missing_bin: None,
                    default_left: false,
                },
                cfg,
                &pool,
            )
            .unwrap();
        total_splits += 4;

        let leaf_ranges: [NodeRange; 8] = [lll, llr, lrl, lrr, rll, rlr, rrl, rrr];
        let mut sum_len = 0usize;
        for nr in leaf_ranges {
            sum_len += nr.len;
        }
        assert_eq!(sum_len, NUM_ROWS);
        checksum = checksum.wrapping_add(u64::from(indices.active()[0]));
        checksum = checksum.wrapping_add(u64::from(indices.active()[NUM_ROWS - 1]));
    }

    TRACKING.store(false, Ordering::SeqCst);
    let alloc_calls = ALLOC_CALLS.load(Ordering::SeqCst);
    let realloc_calls = REALLOC_CALLS.load(Ordering::SeqCst);

    assert_eq!(total_splits, 700);
    assert_eq!(
        alloc_calls, 0,
        "expected 0 heap allocations across {total_splits} DataPartition splits, observed {alloc_calls}"
    );
    assert_eq!(
        realloc_calls, 0,
        "expected 0 heap reallocations across {total_splits} DataPartition splits, observed {realloc_calls}"
    );
    assert!(checksum > 0);
}
