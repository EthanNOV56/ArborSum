//! Integration test verifying zero heap allocations across multi-level `DataPartition`
//! splits covering `DenseU4`, `DenseU8`, `DenseU16`, `SparseU8`, `SparseU16`,
//! `BundledDenseU8`, `BundledSparseU8`, `BundledDenseU16`, `BundledSparseU16`, `Trivial`,
//! numerical & categorical decisions, and both `deterministic = true` and
//! `deterministic = false` across `1T` and `4T` execution.

use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::alloc::System;

use arborsum_core::arena::{AlignedVec, DoubleIndexBuf};
use arborsum_core::config::DeterminismConfig;
use arborsum_core::parallel::ThreadPool;
use arborsum_core::partition::{
    BundledSubFeatureWindow, DataPartition, NodeRange, PartitionBackend, PartitionColumn,
    SplitDecision, SplitKind,
};
use arborsum_core::rng::Xoshiro256PlusPlus;

struct CountingAllocator;

static TRACKING: AtomicBool = AtomicBool::new(false);
static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);
static REALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);

// SAFETY: Every method delegates directly to `std::alloc::System` with identical arguments
// after updating lock-free atomic counters.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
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
            ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        // SAFETY: Caller upholds the `GlobalAlloc::alloc_zeroed` contract for `layout`.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            REALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
        }
        // SAFETY: Caller upholds the `GlobalAlloc::realloc` contract for `(ptr, layout, new_size)`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

// T17 + M4-T06: Zero heap allocations across all 10 `PartitionColumn` variants
// (`DenseU4`, `DenseU8`, `DenseU16`, `SparseU8`, `SparseU16`, `BundledDenseU8`,
// `BundledSparseU8`, `BundledDenseU16`, `BundledSparseU16`, `Trivial`) across 1T and 4T
// in both deterministic and fast parallel modes.
#[test]
fn hundred_multi_level_partition_trees_allocate_zero_bytes() {
    const NUM_THREADS: usize = 4;
    // Large enough (> 65_536) to trigger parallel execution in BOTH `deterministic = true`
    // and `deterministic = false` modes, including non-root subrange `parallel_copy_back`.
    const NUM_ROWS: usize = 70_001;

    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(NUM_THREADS).unwrap();
    let mut partitioner = DataPartition::try_new(NUM_ROWS, NUM_THREADS).unwrap();
    let mut indices = DoubleIndexBuf::try_new(NUM_ROWS).unwrap();

    // Pre-allocate read-only test columns outside the measured section.
    let mut rng = Xoshiro256PlusPlus::from_seed(0xA2B0_5017);
    let mut dense_u4 = AlignedVec::<u8, 64>::try_zeroed(NUM_ROWS.div_ceil(2)).unwrap();
    let mut dense_num = AlignedVec::<u8, 64>::try_zeroed(NUM_ROWS).unwrap();
    let mut dense_cat = AlignedVec::<u8, 64>::try_zeroed(NUM_ROWS).unwrap();
    let mut dense_u16 = AlignedVec::<u16, 64>::try_zeroed(NUM_ROWS).unwrap();
    let mut bdu8 = AlignedVec::<u8, 64>::try_zeroed(NUM_ROWS).unwrap();
    let mut bdu16 = AlignedVec::<u16, 64>::try_zeroed(NUM_ROWS).unwrap();
    for i in 0..NUM_ROWS {
        let b4 = (rng.next_u64() % 16) as u8;
        if (i & 1) == 0 {
            dense_u4[i >> 1] |= b4;
        } else {
            dense_u4[i >> 1] |= b4 << 4;
        }
        dense_num[i] = (rng.next_u64() % 256) as u8;
        dense_cat[i] = (rng.next_u64() % 128) as u8;
        dense_u16[i] = (rng.next_u64() % 1024) as u16;
        bdu8[i] = (rng.next_u64() % 100) as u8;
        bdu16[i] = (rng.next_u64() % 1500) as u16;
    }

    let mut sp8_rows = AlignedVec::<u32, 64>::new();
    let mut sp8_bins = AlignedVec::<u8, 64>::new();
    let mut sp16_rows = AlignedVec::<u32, 64>::new();
    let mut sp16_bins = AlignedVec::<u16, 64>::new();
    let mut bsu8_rows = AlignedVec::<u32, 64>::new();
    let mut bsu8_bins = AlignedVec::<u8, 64>::new();
    let mut bsu16_rows = AlignedVec::<u32, 64>::new();
    let mut bsu16_bins = AlignedVec::<u16, 64>::new();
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
        if rng.next_u64().is_multiple_of(12) {
            bsu8_rows.try_push(r as u32).unwrap();
            bsu8_bins
                .try_push((1 + (rng.next_u64() % 99)) as u8)
                .unwrap();
        }
        if rng.next_u64().is_multiple_of(12) {
            bsu16_rows.try_push(r as u32).unwrap();
            bsu16_bins
                .try_push((1 + (rng.next_u64() % 1499)) as u16)
                .unwrap();
        }
    }

    let win_u8 = BundledSubFeatureWindow {
        total_bundle_bins: 100,
        bin_offset: 20,
        num_bins: 32,
        most_freq_bin: 5,
    };
    let win_u16 = BundledSubFeatureWindow {
        total_bundle_bins: 1500,
        bin_offset: 400,
        num_bins: 300,
        most_freq_bin: 12,
    };

    let col_dense_u4 = PartitionColumn::DenseU4 {
        num_rows: NUM_ROWS,
        packed_bins: dense_u4.as_slice(),
        num_bins: 16,
    };
    let col_dense_num = PartitionColumn::DenseU8 {
        bins: dense_num.as_slice(),
        num_bins: 256,
    };
    let col_dense_cat = PartitionColumn::DenseU8 {
        bins: dense_cat.as_slice(),
        num_bins: 128,
    };
    let col_dense_u16 = PartitionColumn::DenseU16 {
        bins: dense_u16.as_slice(),
        num_bins: 1024,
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
    let col_bdu8 = PartitionColumn::BundledDenseU8 {
        bins: bdu8.as_slice(),
        window: win_u8,
    };
    let col_bsu8 = PartitionColumn::BundledSparseU8 {
        num_rows: NUM_ROWS,
        row_indices: bsu8_rows.as_slice(),
        bins: bsu8_bins.as_slice(),
        window: win_u8,
    };
    let col_bdu16 = PartitionColumn::BundledDenseU16 {
        bins: bdu16.as_slice(),
        window: win_u16,
    };
    let col_bsu16 = PartitionColumn::BundledSparseU16 {
        num_rows: NUM_ROWS,
        row_indices: bsu16_rows.as_slice(),
        bins: bsu16_bins.as_slice(),
        window: win_u16,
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
    pool1.broadcast(|_tid, _n| {});
    pool4.broadcast(|_tid, _n| {});

    ALLOC_CALLS.store(0, Ordering::SeqCst);
    ALLOC_BYTES.store(0, Ordering::SeqCst);
    REALLOC_CALLS.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);

    let mut total_splits = 0usize;
    let mut checksum = 0u64;

    for tree in 0..32usize {
        indices.reset_identity();
        let cfg = if tree.is_multiple_of(2) {
            &det_cfg
        } else {
            &fast_cfg
        };
        let pool = if tree.is_multiple_of(4) {
            &pool1
        } else {
            &pool4
        };
        partitioner.set_backend(if tree.is_multiple_of(5) {
            PartitionBackend::Scalar
        } else {
            PartitionBackend::Auto
        });

        let root = partitioner.root_range();

        // Depth 0: alternate root across DenseU4, DenseU8, DenseU16, BundledDenseU8, BundledDenseU16,
        // BundledSparseU8, BundledSparseU16 so every new M4 variant executes full parallel root splits!
        let (l1, r1) = match tree % 7 {
            0 => partitioner
                .split(
                    &mut indices,
                    root,
                    col_dense_u4,
                    SplitDecision {
                        kind: SplitKind::Numerical {
                            threshold: 6 + (tree % 4) as u16,
                        },
                        missing_bin: Some(15),
                        default_left: tree.is_multiple_of(2),
                    },
                    cfg,
                    pool,
                )
                .unwrap(),
            1 => partitioner
                .split(
                    &mut indices,
                    root,
                    col_dense_u16,
                    SplitDecision {
                        kind: SplitKind::Numerical {
                            threshold: 450 + (tree % 100) as u16,
                        },
                        missing_bin: Some(1023),
                        default_left: true,
                    },
                    cfg,
                    pool,
                )
                .unwrap(),
            2 => partitioner
                .split(
                    &mut indices,
                    root,
                    col_bdu8,
                    SplitDecision {
                        kind: SplitKind::Numerical { threshold: 12 },
                        missing_bin: Some(31),
                        default_left: false,
                    },
                    cfg,
                    pool,
                )
                .unwrap(),
            3 => partitioner
                .split(
                    &mut indices,
                    root,
                    col_bsu8,
                    SplitDecision {
                        kind: SplitKind::Numerical { threshold: 10 },
                        missing_bin: Some(31),
                        default_left: true,
                    },
                    cfg,
                    pool,
                )
                .unwrap(),
            4 => partitioner
                .split(
                    &mut indices,
                    root,
                    col_bdu16,
                    SplitDecision {
                        kind: SplitKind::Numerical { threshold: 120 },
                        missing_bin: Some(299),
                        default_left: false,
                    },
                    cfg,
                    pool,
                )
                .unwrap(),
            5 => partitioner
                .split(
                    &mut indices,
                    root,
                    col_bsu16,
                    SplitDecision {
                        kind: SplitKind::CategoricalBitset {
                            left_bitset: &cat16_bs,
                        },
                        missing_bin: Some(299),
                        default_left: true,
                    },
                    cfg,
                    pool,
                )
                .unwrap(),
            _ => partitioner
                .split(
                    &mut indices,
                    root,
                    col_dense_num,
                    SplitDecision {
                        kind: SplitKind::Numerical {
                            threshold: 160 + (tree % 40) as u16,
                        },
                        missing_bin: Some(255),
                        default_left: tree.is_multiple_of(2),
                    },
                    cfg,
                    pool,
                )
                .unwrap(),
        };
        total_splits += 1;

        // Depth 1 (left): DenseU8 categorical split.
        let dec1_l = SplitDecision {
            kind: SplitKind::CategoricalBitset {
                left_bitset: &cat_bs,
            },
            missing_bin: Some(127),
            default_left: tree.is_multiple_of(3),
        };
        let (ll, lr) = partitioner
            .split(&mut indices, l1, col_dense_cat, dec1_l, cfg, pool)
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
            .split(&mut indices, r1, col_sparse_u8, dec1_r, cfg, pool)
            .unwrap();
        total_splits += 1;

        // Depth 2: 4 splits spanning SparseU16, DenseU4 categorical, DenseU16 categorical, Trivial.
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
                pool,
            )
            .unwrap();
        let (lrl, lrr) = partitioner
            .split(
                &mut indices,
                lr,
                col_dense_u4,
                SplitDecision {
                    kind: SplitKind::CategoricalBitset {
                        left_bitset: &[0x5A5Au64],
                    },
                    missing_bin: Some(15),
                    default_left: true,
                },
                cfg,
                pool,
            )
            .unwrap();
        let (rll, rlr) = partitioner
            .split(
                &mut indices,
                rl,
                col_dense_u16,
                SplitDecision {
                    kind: SplitKind::CategoricalBitset {
                        left_bitset: &cat16_bs,
                    },
                    missing_bin: Some(1023),
                    default_left: false,
                },
                cfg,
                pool,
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
                pool,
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
    let alloc_bytes = ALLOC_BYTES.load(Ordering::SeqCst);
    let realloc_calls = REALLOC_CALLS.load(Ordering::SeqCst);

    assert_eq!(total_splits, 32 * 7);
    assert_eq!(
        alloc_calls, 0,
        "expected 0 heap allocations across {total_splits} DataPartition splits, observed {alloc_calls}"
    );
    assert_eq!(
        alloc_bytes, 0,
        "expected 0 allocated bytes across {total_splits} DataPartition splits, observed {alloc_bytes}"
    );
    assert_eq!(
        realloc_calls, 0,
        "expected 0 heap reallocations across {total_splits} DataPartition splits, observed {realloc_calls}"
    );
    assert!(checksum > 0);
}
