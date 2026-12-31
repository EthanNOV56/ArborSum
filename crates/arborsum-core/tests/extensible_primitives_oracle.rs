//! Tier-A independent oracle, adversarial numerical scale, cross-ISA `0`-ULP parity, and
//! `CountingAllocator == 0` zero-allocation verification suite for Phase 3A L0 primitives
//! (general `C`-channel `f64` histograms, quantized column views & row decoding, standalone
//! index-slice partitioning, and SIMD indexed sufficient-statistic accumulators).
//!
//! Every reference oracle in this file is implemented independently from naive scalar definitions
//! with zero shared LUTs, zero shared pruning/cancellation shortcuts, and zero shared bounds.

use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::alloc::System;

use arborsum_core::arena::AlignedVec;
use arborsum_core::dataset::{
    BundledColumn, EfbSpec, FeatureBundle, FeatureColumn, FeatureColumnMeta, QuantizedDataset,
    build_efb_bundles,
};
use arborsum_core::error::ArborError;
use arborsum_core::kernels::{
    ChannelSample, KernelBackend, SubtractionStatus, SufficientStatsF64,
    accum_channel_bundle_raw_contiguous, accum_channel_bundle_raw_indexed,
    accumulate_indexed_sums_f64, accumulate_leaf_stats_by_id_f64, accumulate_split_stats_f64,
    build_channel_bundle_histograms_contiguous, build_channel_bundle_histograms_indexed,
    build_channel_bundle_subfeature_histogram_indexed, build_channel_column_histogram_contiguous,
    build_channel_column_histogram_indexed, gather_channel_values_indexed, is_avx512_available,
    merge_channel_histograms_in_place, pack_channel_values_interleaved,
    reconstruct_channel_most_freq_bin, subtract_channel_histograms,
    subtract_channel_histograms_in_place, sum_channel_values_contiguous,
    sum_channel_values_indexed,
};
use arborsum_core::parallel::ThreadPool;
use arborsum_core::partition::{
    PartitionBackend, PartitionColumn, SplitDecision, SplitKind, count_split_indices,
    is_avx2_available, is_partition_avx512_available, partition_indices_into,
};
use arborsum_core::rng::Xoshiro256PlusPlus;
use arborsum_core::types::FeatureKind;

struct CountingAllocator;

static TRACKING: AtomicBool = AtomicBool::new(false);
static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static REALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);

// SAFETY: Delegates directly to `std::alloc::System` with identical arguments after updating
// lock-free atomic counters.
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

fn assert_zero_alloc<F: FnOnce()>(label: &str, f: F) {
    ALLOC_CALLS.store(0, Ordering::SeqCst);
    REALLOC_CALLS.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);
    f();
    TRACKING.store(false, Ordering::SeqCst);
    let allocs = ALLOC_CALLS.load(Ordering::SeqCst);
    let reallocs = REALLOC_CALLS.load(Ordering::SeqCst);
    assert_eq!(
        allocs, 0,
        "{label}: expected 0 heap allocs, observed {allocs}"
    );
    assert_eq!(
        reallocs, 0,
        "{label}: expected 0 heap reallocs, observed {reallocs}"
    );
}

fn kernel_backends() -> Vec<KernelBackend> {
    let mut v = vec![KernelBackend::Scalar];
    if is_avx2_available() {
        v.push(KernelBackend::Avx2);
    }
    if is_avx512_available() {
        v.push(KernelBackend::Avx512);
    }
    v
}

fn partition_backends() -> Vec<PartitionBackend> {
    let mut v = vec![PartitionBackend::Scalar];
    if is_avx2_available() {
        v.push(PartitionBackend::Avx2);
    }
    if is_partition_avx512_available() {
        v.push(PartitionBackend::Avx512);
    }
    v
}

fn make_meta(num_bins: u16, most_freq_bin: u16, has_missing: bool) -> FeatureColumnMeta {
    FeatureColumnMeta {
        kind: FeatureKind::Numerical,
        num_bins,
        default_bin: 0,
        most_freq_bin,
        missing_bin: has_missing.then_some(num_bins.saturating_sub(1)),
        has_missing,
        is_trivial: num_bins <= 1,
        sparse_rate: 0.0,
    }
}

fn build_dense_u4(bins: &[u16], num_bins: u16) -> FeatureColumn {
    let n = bins.len();
    let mut packed = AlignedVec::<u8, 64>::try_zeroed(n.div_ceil(2)).unwrap();
    for (r, &b) in bins.iter().enumerate() {
        if (r & 1) == 0 {
            packed.as_mut_slice()[r >> 1] |= (b as u8) & 0x0F;
        } else {
            packed.as_mut_slice()[r >> 1] |= ((b as u8) & 0x0F) << 4;
        }
    }
    FeatureColumn::try_new_dense_u4(n, packed, num_bins).unwrap()
}

fn build_dense_u8(bins: &[u16], num_bins: u16) -> FeatureColumn {
    let mut raw = AlignedVec::<u8, 64>::try_zeroed(bins.len()).unwrap();
    for (r, &b) in bins.iter().enumerate() {
        raw.as_mut_slice()[r] = b as u8;
    }
    FeatureColumn::try_new_dense_u8(raw, num_bins).unwrap()
}

fn build_dense_u16(bins: &[u16], num_bins: u16) -> FeatureColumn {
    let mut raw = AlignedVec::<u16, 64>::try_zeroed(bins.len()).unwrap();
    raw.as_mut_slice().copy_from_slice(bins);
    FeatureColumn::try_new_dense_u16(raw, num_bins).unwrap()
}

fn build_sparse_u8(bins: &[u16], num_bins: u16, mfb: u8) -> FeatureColumn {
    let mut rows = AlignedVec::<u32, 64>::new();
    let mut vals = AlignedVec::<u8, 64>::new();
    for (r, &b) in bins.iter().enumerate() {
        if b != u16::from(mfb) {
            rows.try_push(r as u32).unwrap();
            vals.try_push(b as u8).unwrap();
        }
    }
    FeatureColumn::try_new_sparse_u8(bins.len(), num_bins, rows, vals, mfb).unwrap()
}

fn build_sparse_u16(bins: &[u16], num_bins: u16, mfb: u16) -> FeatureColumn {
    let mut rows = AlignedVec::<u32, 64>::new();
    let mut vals = AlignedVec::<u16, 64>::new();
    for (r, &b) in bins.iter().enumerate() {
        if b != mfb {
            rows.try_push(r as u32).unwrap();
            vals.try_push(b).unwrap();
        }
    }
    FeatureColumn::try_new_sparse_u16(bins.len(), num_bins, rows, vals, mfb).unwrap()
}

/// Builds a 10-variant dataset fixture containing:
/// - 6 unbundled columns: `Trivial`, `DenseU4`, `DenseU8`, `DenseU16`, `SparseU8`, `SparseU16`
/// - 4 EFB bundles covering `BundledDenseU8`, `BundledDenseU16`, `BundledSparseU8`, `BundledSparseU16`
///
/// Returns `(dataset, ground_truth_bins_by_feature[f][row])`.
fn build_all_10_variants_dataset(
    n_rows: usize,
    rng: &mut Xoshiro256PlusPlus,
) -> (QuantizedDataset, Vec<Vec<u16>>) {
    let mut cols: Vec<FeatureColumn> = Vec::new();
    let mut metas: Vec<FeatureColumnMeta> = Vec::new();
    let mut truth: Vec<Vec<u16>> = Vec::new();

    // 0: Trivial (nb=1)
    cols.push(FeatureColumn::try_new_trivial(n_rows).unwrap());
    metas.push(make_meta(1, 0, false));
    truth.push(vec![0u16; n_rows]);

    // 1: DenseU4 (nb=13, has_missing=true -> missing_bin=12)
    let b_u4: Vec<u16> = (0..n_rows).map(|_| (rng.next_u64() % 13) as u16).collect();
    cols.push(build_dense_u4(&b_u4, 13));
    metas.push(make_meta(13, 0, true));
    truth.push(b_u4);

    // 2: DenseU8 (nb=64, has_missing=true -> missing_bin=63)
    let b_u8: Vec<u16> = (0..n_rows).map(|_| (rng.next_u64() % 64) as u16).collect();
    cols.push(build_dense_u8(&b_u8, 64));
    metas.push(make_meta(64, 0, true));
    truth.push(b_u8);

    // 3: DenseU16 (nb=311, has_missing=true -> missing_bin=310)
    let b_u16: Vec<u16> = (0..n_rows).map(|_| (rng.next_u64() % 311) as u16).collect();
    cols.push(build_dense_u16(&b_u16, 311));
    metas.push(make_meta(311, 0, true));
    truth.push(b_u16);

    // 4: SparseU8 (nb=37, mfb=5, ~12% active)
    let mut b_sp8 = vec![5u16; n_rows];
    for (r, slot) in b_sp8.iter_mut().enumerate() {
        if r % 9 == 1 {
            let mut b = (rng.next_u64() % 37) as u16;
            if b == 5 {
                b = 6;
            }
            *slot = b;
        }
    }
    cols.push(build_sparse_u8(&b_sp8, 37, 5));
    metas.push(make_meta(37, 5, true));
    truth.push(b_sp8);

    // 5: SparseU16 (nb=320, mfb=199, ~10% active)
    let mut b_sp16 = vec![199u16; n_rows];
    for (r, slot) in b_sp16.iter_mut().enumerate() {
        if r % 11 == 3 {
            let mut b = (rng.next_u64() % 320) as u16;
            if b == 199 {
                b = 200;
            }
            *slot = b;
        }
    }
    cols.push(build_sparse_u16(&b_sp16, 320, 199));
    metas.push(make_meta(320, 199, true));
    truth.push(b_sp16);

    // Helper to build a 3-sub-feature lossless EFB bundle of a specific storage variant.
    let pool = ThreadPool::new(1).unwrap();
    let mut bundles: Vec<FeatureBundle> = Vec::new();

    let mut add_bundle_group = |nbs: [u16; 3],
                                mfbs: [u16; 3],
                                active_period: usize,
                                sparse_threshold: f64,
                                expect_variant: &str| {
        let base_f = cols.len();
        let mut sub_truths = [
            vec![mfbs[0]; n_rows],
            vec![mfbs[1]; n_rows],
            vec![mfbs[2]; n_rows],
        ];
        for r in 0..n_rows {
            let slot = r % active_period;
            if let Some(sub_t) = sub_truths.get_mut(slot) {
                let mut b = (rng.next_u64() % u64::from(nbs[slot])) as u16;
                if b == mfbs[slot] {
                    b = (b + 1) % nbs[slot];
                }
                sub_t[r] = b;
            }
        }
        let mut padded_cols: Vec<FeatureColumn> = (0..base_f)
            .map(|_| FeatureColumn::try_new_trivial(n_rows).unwrap())
            .collect();
        let mut padded_metas: Vec<FeatureColumnMeta> =
            (0..base_f).map(|_| make_meta(1, 0, false)).collect();
        for i in 0..3 {
            let col = if nbs[i] <= 256 {
                build_sparse_u8(&sub_truths[i], nbs[i], mfbs[i] as u8)
            } else {
                build_sparse_u16(&sub_truths[i], nbs[i], mfbs[i])
            };
            let meta = FeatureColumnMeta {
                sparse_rate: 1.0 - (1.0 / active_period as f64),
                ..make_meta(nbs[i], mfbs[i], false)
            };
            padded_cols.push(col);
            padded_metas.push(meta);
            cols.push(FeatureColumn::try_new_trivial(n_rows).unwrap());
            metas.push(meta);
            truth.push(sub_truths[i].clone());
        }
        let spec = EfbSpec {
            max_conflict_rate: 0.0,
            sparse_threshold,
            max_bundle_bins: u16::MAX,
        };
        let bset = build_efb_bundles(n_rows, &padded_cols, &padded_metas, spec, &pool).unwrap();
        assert_eq!(
            bset.bundles.len(),
            1,
            "expected exactly 1 bundle for {expect_variant}"
        );
        let bundle = bset.bundles.into_iter().next().unwrap();
        match (expect_variant, bundle.column()) {
            ("DenseU8", BundledColumn::DenseU8 { .. })
            | ("DenseU16", BundledColumn::DenseU16 { .. })
            | ("SparseU8", BundledColumn::SparseU8 { .. })
            | ("SparseU16", BundledColumn::SparseU16 { .. }) => {}
            (exp, got) => panic!("expected bundle variant {exp}, got {got:?}"),
        }
        bundles.push(bundle);
    };

    // Bundle 0 (features 6,7,8): BundledDenseU8 (total_bins = 1 + 11 + 14 + 14 = 40 <= 256, 75% active)
    add_bundle_group([12, 15, 15], [0, 7, 14], 4, 0.90, "DenseU8");
    // Bundle 1 (features 9,10,11): BundledDenseU16 (total_bins = 1 + 100 + 100 + 100 = 301 > 256, 75% active)
    add_bundle_group([101, 101, 101], [0, 50, 100], 4, 0.90, "DenseU16");
    // Bundle 2 (features 12,13,14): BundledSparseU8 (total_bins = 40 <= 256, ~12% active)
    add_bundle_group([12, 15, 15], [0, 7, 14], 25, 0.70, "SparseU8");
    // Bundle 3 (features 15,16,17): BundledSparseU16 (total_bins = 301 > 256, ~12% active)
    add_bundle_group([101, 101, 101], [0, 50, 100], 25, 0.70, "SparseU16");

    let ds = QuantizedDataset::try_new_with_bundles(n_rows, cols, metas, bundles).unwrap();
    (ds, truth)
}

// ============================================================================
// A1: pack_channel_values_interleaved & gather_channel_values_indexed
// ============================================================================

fn run_oracle_a1_pack_and_gather() {
    let mut rng = Xoshiro256PlusPlus::from_seed(0xA1_0001);
    let backends = kernel_backends();
    let cs = [1usize, 2, 3, 4, 5, 7, 8, 13, 16, 17, 64, 129];
    let ns = [0usize, 1, 3, 4, 7, 8, 15, 16, 33, 257];

    for &c in &cs {
        for &n in &ns {
            let cm_f32: Vec<f32> = (0..n * c)
                .map(|_| ((rng.next_f64() - 0.5) * 100.0) as f32)
                .collect();
            let cm_f64: Vec<f64> = (0..n * c).map(|_| (rng.next_f64() - 0.5) * 100.0).collect();

            // Independent naive double-loop oracle.
            let mut exp_rm32 = vec![0.0_f32; n * c];
            let mut exp_rm64 = vec![0.0_f64; n * c];
            for r in 0..n {
                for ch in 0..c {
                    exp_rm32[r * c + ch] = cm_f32[ch * n + r];
                    exp_rm64[r * c + ch] = cm_f64[ch * n + r];
                }
            }

            let idx: Vec<u32> = if n == 0 {
                Vec::new()
            } else {
                (0..n.min(37))
                    .map(|_| (rng.next_u64() as usize % n) as u32)
                    .collect()
            };
            let mut exp_g32 = vec![0.0_f32; idx.len() * c];
            let mut exp_g64 = vec![0.0_f64; idx.len() * c];
            for (pos, &r) in idx.iter().enumerate() {
                for ch in 0..c {
                    exp_g32[pos * c + ch] = exp_rm32[(r as usize) * c + ch];
                    exp_g64[pos * c + ch] = exp_rm64[(r as usize) * c + ch];
                }
            }

            for &bk in &backends {
                let mut got_rm32 = vec![0.0_f32; n * c];
                let mut got_rm64 = vec![0.0_f64; n * c];
                pack_channel_values_interleaved(&cm_f32, n, c, &mut got_rm32, bk).unwrap();
                pack_channel_values_interleaved(&cm_f64, n, c, &mut got_rm64, bk).unwrap();
                for i in 0..n * c {
                    assert_eq!(got_rm32[i].to_bits(), exp_rm32[i].to_bits());
                    assert_eq!(got_rm64[i].to_bits(), exp_rm64[i].to_bits());
                }

                let mut got_g32 = vec![0.0_f32; idx.len() * c];
                let mut got_g64 = vec![0.0_f64; idx.len() * c];
                gather_channel_values_indexed(&exp_rm32, &idx, c, &mut got_g32, bk).unwrap();
                gather_channel_values_indexed(&exp_rm64, &idx, c, &mut got_g64, bk).unwrap();
                for i in 0..idx.len() * c {
                    assert_eq!(got_g32[i].to_bits(), exp_g32[i].to_bits());
                    assert_eq!(got_g64[i].to_bits(), exp_g64[i].to_bits());
                }
            }
        }
    }

    // Error contracts: OOB index, c=0, shape mismatch.
    let row_ch = vec![1.0_f64; 12]; // 4 rows x 3 channels
    let mut out = vec![0.0_f64; 6];
    assert!(matches!(
        gather_channel_values_indexed(&row_ch, &[0, 4], 3, &mut out, KernelBackend::Auto),
        Err(ArborError::InvalidData { .. })
    ));
    assert!(matches!(
        pack_channel_values_interleaved(&row_ch, 4, 0, &mut out, KernelBackend::Auto),
        Err(ArborError::InvalidConfig { .. })
    ));
    assert!(matches!(
        pack_channel_values_interleaved(&row_ch, 4, 3, &mut out, KernelBackend::Auto),
        Err(ArborError::ShapeMismatch { .. })
    ));
}

// ============================================================================
// A2: sum_channel_values_contiguous & sum_channel_values_indexed
// ============================================================================

fn oracle_sum_blocked_naive<S: ChannelSample>(
    ordered: &[S],
    len: usize,
    c: usize,
    bs: usize,
) -> Vec<f64> {
    let mut out = vec![0.0_f64; c];
    let mut start = 0usize;
    while start < len {
        let end = (start + bs).min(len);
        let mut blk = vec![0.0_f64; c];
        for pos in start..end {
            for ch in 0..c {
                blk[ch] += ordered[pos * c + ch].to_f64();
            }
        }
        for ch in 0..c {
            out[ch] += blk[ch];
        }
        start = end;
    }
    out
}

fn run_oracle_a2_sum_channel_values() {
    let mut rng = Xoshiro256PlusPlus::from_seed(0xA2_0002);
    let backends = kernel_backends();
    let cs = [1usize, 2, 3, 4, 5, 7, 8, 13, 16, 17, 64, 129];
    let block_sizes = [1usize, 17, 64, 128, 256, usize::MAX];
    let scales = [1e-50_f64, 1e-9, 1.0, 1e8, 1e13];

    for &c in &cs {
        let len = 143usize;
        let vals_f32: Vec<f32> = (0..len * c)
            .map(|_| ((rng.next_f64() - 0.5) * 20.0) as f32)
            .collect();
        let vals_f64: Vec<f64> = (0..len * c)
            .map(|i| {
                let s = scales[i % scales.len()];
                (rng.next_f64() - 0.5) * 2.0 * s
            })
            .collect();
        let idx: Vec<u32> = (0..91)
            .map(|_| (rng.next_u64() as usize % len) as u32)
            .collect();
        let gathered_f64: Vec<f64> = idx
            .iter()
            .flat_map(|&r| &vals_f64[(r as usize) * c..(r as usize + 1) * c])
            .copied()
            .collect();

        for &bs in &block_sizes {
            let exp_c32 = oracle_sum_blocked_naive(&vals_f32, len, c, bs);
            let exp_c64 = oracle_sum_blocked_naive(&vals_f64, len, c, bs);
            let exp_i64 = oracle_sum_blocked_naive(&gathered_f64, idx.len(), c, bs);

            for &bk in &backends {
                let mut got32 = vec![0.0_f64; c];
                let mut got64 = vec![0.0_f64; c];
                let mut got_i64 = vec![0.0_f64; c];
                sum_channel_values_contiguous(&vals_f32, len, c, bs, &mut got32, bk).unwrap();
                sum_channel_values_contiguous(&vals_f64, len, c, bs, &mut got64, bk).unwrap();
                sum_channel_values_indexed(&vals_f64, &idx, c, bs, &mut got_i64, bk).unwrap();
                for ch in 0..c {
                    assert_eq!(got32[ch].to_bits(), exp_c32[ch].to_bits());
                    assert_eq!(got64[ch].to_bits(), exp_c64[ch].to_bits());
                    assert_eq!(got_i64[ch].to_bits(), exp_i64[ch].to_bits());
                }
            }
        }
    }

    // Adversarial: subnormals, +-0.0, and 2^40 alternating cancellation across backends.
    let adv_c = 13usize;
    let adv_rows = [
        1e12_f64,
        -1e12,
        1e-4,
        f64::from_bits(1),
        -0.0,
        0.0,
        1e-310,
        -1e-310,
        1e13,
        -1e13,
        1e-50,
    ];
    let mut adv_buf = Vec::with_capacity(adv_rows.len() * adv_c);
    for &v in &adv_rows {
        for ch in 0..adv_c {
            adv_buf.push(if ch % 2 == 0 { v } else { -v });
        }
    }
    let exp_adv = oracle_sum_blocked_naive(&adv_buf, adv_rows.len(), adv_c, usize::MAX);
    for &bk in &backends {
        let mut got = vec![0.0_f64; adv_c];
        sum_channel_values_contiguous(&adv_buf, adv_rows.len(), adv_c, usize::MAX, &mut got, bk)
            .unwrap();
        for ch in 0..adv_c {
            assert_eq!(got[ch].to_bits(), exp_adv[ch].to_bits());
        }
    }

    assert!(matches!(
        sum_channel_values_contiguous(
            &adv_buf,
            adv_rows.len(),
            adv_c,
            0,
            &mut vec![0.0; adv_c],
            KernelBackend::Auto
        ),
        Err(ArborError::InvalidConfig {
            field: "block_size",
            ..
        })
    ));
}

// ============================================================================
// A3: build_channel_column_histogram_{contiguous, indexed}
// ============================================================================

fn oracle_col_hist_naive<S: ChannelSample>(
    bins_for_positions: &[u16],
    ordered: &[S],
    nb: usize,
    c: usize,
) -> (Vec<f64>, Vec<u32>) {
    let mut sums = vec![0.0_f64; nb * c];
    let mut counts = vec![0u32; nb];
    for (pos, &b_u16) in bins_for_positions.iter().enumerate() {
        let b = usize::from(b_u16);
        counts[b] += 1;
        for ch in 0..c {
            sums[b * c + ch] += ordered[pos * c + ch].to_f64();
        }
    }
    (sums, counts)
}

fn run_oracle_a3_channel_column_histograms() {
    let mut rng = Xoshiro256PlusPlus::from_seed(0xA3_0003);
    let backends = kernel_backends();
    let n_rows = 380usize;

    // All 6 FeatureColumn variants with diverse num_bins in {1, 2, 15, 64, 256, 513}.
    let cases: Vec<(&str, FeatureColumn, FeatureColumnMeta, Vec<u16>)> = vec![
        {
            let bins = vec![0u16; n_rows];
            (
                "Trivial(1)",
                FeatureColumn::try_new_trivial(n_rows).unwrap(),
                make_meta(1, 0, false),
                bins,
            )
        },
        {
            let bins: Vec<u16> = (0..n_rows).map(|_| (rng.next_u64() % 2) as u16).collect();
            (
                "DenseU4(2)",
                build_dense_u4(&bins, 2),
                make_meta(2, 0, false),
                bins,
            )
        },
        {
            let bins: Vec<u16> = (0..n_rows).map(|_| (rng.next_u64() % 15) as u16).collect();
            (
                "DenseU4(15)",
                build_dense_u4(&bins, 15),
                make_meta(15, 0, false),
                bins,
            )
        },
        {
            let bins: Vec<u16> = (0..n_rows).map(|_| (rng.next_u64() % 64) as u16).collect();
            (
                "DenseU8(64)",
                build_dense_u8(&bins, 64),
                make_meta(64, 0, false),
                bins,
            )
        },
        {
            let bins: Vec<u16> = (0..n_rows).map(|_| (rng.next_u64() % 256) as u16).collect();
            (
                "DenseU8(256)",
                build_dense_u8(&bins, 256),
                make_meta(256, 0, false),
                bins,
            )
        },
        {
            let bins: Vec<u16> = (0..n_rows).map(|_| (rng.next_u64() % 513) as u16).collect();
            (
                "DenseU16(513)",
                build_dense_u16(&bins, 513),
                make_meta(513, 0, false),
                bins,
            )
        },
        {
            let mfb = 7u8;
            let mut bins = vec![u16::from(mfb); n_rows];
            for (r, slot) in bins.iter_mut().enumerate() {
                if r % 6 == 0 {
                    let mut b = (rng.next_u64() % 64) as u16;
                    if b == u16::from(mfb) {
                        b = 8;
                    }
                    *slot = b;
                }
            }
            (
                "SparseU8(64)",
                build_sparse_u8(&bins, 64, mfb),
                make_meta(64, u16::from(mfb), false),
                bins,
            )
        },
        {
            let mfb = 300u16;
            let mut bins = vec![mfb; n_rows];
            for (r, slot) in bins.iter_mut().enumerate() {
                if r % 7 == 1 {
                    let mut b = (rng.next_u64() % 513) as u16;
                    if b == mfb {
                        b = 301;
                    }
                    *slot = b;
                }
            }
            (
                "SparseU16(513)",
                build_sparse_u16(&bins, 513, mfb),
                make_meta(513, mfb, false),
                bins,
            )
        },
    ];

    // Sorted with duplicate bootstrap rows + unsorted permutation with duplicates.
    let mut sorted_dup: Vec<u32> = (0..260)
        .map(|_| (rng.next_u64() as usize % n_rows) as u32)
        .collect();
    sorted_dup.sort_unstable();
    let unsorted_dup: Vec<u32> = (0..211)
        .map(|_| (rng.next_u64() as usize % n_rows) as u32)
        .collect();

    // Exercise both direct in-place and 16 KiB L1d stack-tiled paths (e.g., nb=256, C=64, 129).
    let cs = [1usize, 2, 3, 5, 7, 13, 17, 64, 129];

    for &c in &cs {
        let ord_f32: Vec<f32> = (0..n_rows * c)
            .map(|_| ((rng.next_f64() - 0.5) * 10.0) as f32)
            .collect();
        let ord_f64: Vec<f64> = (0..n_rows * c)
            .map(|_| (rng.next_f64() - 0.5) * 10.0)
            .collect();

        let mut ns_contig_f32 = vec![0.0_f64; c];
        let mut ns_contig_f64 = vec![0.0_f64; c];
        sum_channel_values_contiguous(
            &ord_f32,
            n_rows,
            c,
            usize::MAX,
            &mut ns_contig_f32,
            KernelBackend::Scalar,
        )
        .unwrap();
        sum_channel_values_contiguous(
            &ord_f64,
            n_rows,
            c,
            usize::MAX,
            &mut ns_contig_f64,
            KernelBackend::Scalar,
        )
        .unwrap();

        let mut ns_sdup_f64 = vec![0.0_f64; c];
        sum_channel_values_contiguous(
            &ord_f64[..sorted_dup.len() * c],
            sorted_dup.len(),
            c,
            usize::MAX,
            &mut ns_sdup_f64,
            KernelBackend::Scalar,
        )
        .unwrap();
        let mut ns_udup_f32 = vec![0.0_f64; c];
        sum_channel_values_contiguous(
            &ord_f32[..unsorted_dup.len() * c],
            unsorted_dup.len(),
            c,
            usize::MAX,
            &mut ns_udup_f32,
            KernelBackend::Scalar,
        )
        .unwrap();

        for (name, col, meta, true_bins) in &cases {
            let nb = usize::from(meta.num_bins);
            let is_sparse_or_trivial = col.is_sparse() || col.is_trivial();

            // Contiguous f32 & f64
            let (oracle_s32, oracle_c32) = oracle_col_hist_naive(true_bins, &ord_f32, nb, c);
            let (oracle_s64, oracle_c64) = oracle_col_hist_naive(true_bins, &ord_f64, nb, c);

            let mut scalar_s32 = vec![0.0_f64; nb * c];
            let mut scalar_c32 = vec![0u32; nb];
            let mut scalar_s64 = vec![0.0_f64; nb * c];
            let mut scalar_c64 = vec![0u32; nb];
            build_channel_column_histogram_contiguous(
                col,
                meta,
                0..n_rows,
                &ord_f32,
                c,
                &ns_contig_f32,
                true,
                &mut scalar_s32,
                &mut scalar_c32,
                KernelBackend::Scalar,
            )
            .unwrap();
            build_channel_column_histogram_contiguous(
                col,
                meta,
                0..n_rows,
                &ord_f64,
                c,
                &ns_contig_f64,
                true,
                &mut scalar_s64,
                &mut scalar_c64,
                KernelBackend::Scalar,
            )
            .unwrap();
            assert_eq!(scalar_c32, oracle_c32, "{name} contig f32 C={c}");
            assert_eq!(scalar_c64, oracle_c64, "{name} contig f64 C={c}");
            if !is_sparse_or_trivial {
                for i in 0..nb * c {
                    assert_eq!(
                        scalar_s32[i].to_bits(),
                        oracle_s32[i].to_bits(),
                        "{name} dense f32 C={c}"
                    );
                    assert_eq!(
                        scalar_s64[i].to_bits(),
                        oracle_s64[i].to_bits(),
                        "{name} dense f64 C={c}"
                    );
                }
            } else {
                for i in 0..nb * c {
                    let denom = oracle_s64[i].abs().max(1.0);
                    assert!(
                        (scalar_s64[i] - oracle_s64[i]).abs() <= 1e-11 * denom,
                        "{name} sparse f64 C={c}"
                    );
                }
            }

            // Indexed sorted (with duplicates) & unsorted (with duplicates)
            let sdup_bins: Vec<u16> = sorted_dup.iter().map(|&r| true_bins[r as usize]).collect();
            let (oracle_sd, oracle_sdc) =
                oracle_col_hist_naive(&sdup_bins, &ord_f64[..sorted_dup.len() * c], nb, c);
            let mut scalar_sd = vec![0.0_f64; nb * c];
            let mut scalar_sdc = vec![0u32; nb];
            build_channel_column_histogram_indexed(
                col,
                meta,
                &sorted_dup,
                true,
                &ord_f64[..sorted_dup.len() * c],
                c,
                &ns_sdup_f64,
                true,
                &mut scalar_sd,
                &mut scalar_sdc,
                KernelBackend::Scalar,
            )
            .unwrap();
            assert_eq!(scalar_sdc, oracle_sdc, "{name} sorted_dup C={c}");
            if !is_sparse_or_trivial {
                for i in 0..nb * c {
                    assert_eq!(scalar_sd[i].to_bits(), oracle_sd[i].to_bits());
                }
            } else {
                for i in 0..nb * c {
                    assert!(
                        (scalar_sd[i] - oracle_sd[i]).abs() <= 1e-11 * oracle_sd[i].abs().max(1.0)
                    );
                }
            }

            let udup_bins: Vec<u16> = unsorted_dup
                .iter()
                .map(|&r| true_bins[r as usize])
                .collect();
            let (oracle_ud, oracle_udc) =
                oracle_col_hist_naive(&udup_bins, &ord_f32[..unsorted_dup.len() * c], nb, c);
            let mut scalar_ud = vec![0.0_f64; nb * c];
            let mut scalar_udc = vec![0u32; nb];
            build_channel_column_histogram_indexed(
                col,
                meta,
                &unsorted_dup,
                false,
                &ord_f32[..unsorted_dup.len() * c],
                c,
                &ns_udup_f32,
                true,
                &mut scalar_ud,
                &mut scalar_udc,
                KernelBackend::Scalar,
            )
            .unwrap();
            assert_eq!(scalar_udc, oracle_udc, "{name} unsorted_dup C={c}");
            if !is_sparse_or_trivial {
                for i in 0..nb * c {
                    assert_eq!(scalar_ud[i].to_bits(), oracle_ud[i].to_bits());
                }
            } else {
                for i in 0..nb * c {
                    assert!(
                        (scalar_ud[i] - oracle_ud[i]).abs() <= 1e-11 * oracle_ud[i].abs().max(1.0)
                    );
                }
            }

            // Cross-ISA 0-ULP parity across Scalar == Avx2 == Avx512.
            for &bk in &backends[1..] {
                let mut gs32 = vec![0.0_f64; nb * c];
                let mut gc32 = vec![0u32; nb];
                build_channel_column_histogram_contiguous(
                    col,
                    meta,
                    0..n_rows,
                    &ord_f32,
                    c,
                    &ns_contig_f32,
                    true,
                    &mut gs32,
                    &mut gc32,
                    bk,
                )
                .unwrap();
                assert_eq!(gc32, scalar_c32);
                for i in 0..nb * c {
                    assert_eq!(
                        gs32[i].to_bits(),
                        scalar_s32[i].to_bits(),
                        "{name} f32 C={c} {bk:?}"
                    );
                }

                let mut gs64 = vec![0.0_f64; nb * c];
                let mut gc64 = vec![0u32; nb];
                build_channel_column_histogram_contiguous(
                    col,
                    meta,
                    0..n_rows,
                    &ord_f64,
                    c,
                    &ns_contig_f64,
                    true,
                    &mut gs64,
                    &mut gc64,
                    bk,
                )
                .unwrap();
                assert_eq!(gc64, scalar_c64);
                for i in 0..nb * c {
                    assert_eq!(
                        gs64[i].to_bits(),
                        scalar_s64[i].to_bits(),
                        "{name} f64 C={c} {bk:?}"
                    );
                }

                let mut gsd = vec![0.0_f64; nb * c];
                let mut gsdc = vec![0u32; nb];
                build_channel_column_histogram_indexed(
                    col,
                    meta,
                    &sorted_dup,
                    true,
                    &ord_f64[..sorted_dup.len() * c],
                    c,
                    &ns_sdup_f64,
                    true,
                    &mut gsd,
                    &mut gsdc,
                    bk,
                )
                .unwrap();
                assert_eq!(gsdc, scalar_sdc);
                for i in 0..nb * c {
                    assert_eq!(
                        gsd[i].to_bits(),
                        scalar_sd[i].to_bits(),
                        "{name} sdup C={c} {bk:?}"
                    );
                }

                let mut gud = vec![0.0_f64; nb * c];
                let mut gudc = vec![0u32; nb];
                build_channel_column_histogram_indexed(
                    col,
                    meta,
                    &unsorted_dup,
                    false,
                    &ord_f32[..unsorted_dup.len() * c],
                    c,
                    &ns_udup_f32,
                    true,
                    &mut gud,
                    &mut gudc,
                    bk,
                )
                .unwrap();
                assert_eq!(gudc, scalar_udc);
                for i in 0..nb * c {
                    assert_eq!(
                        gud[i].to_bits(),
                        scalar_ud[i].to_bits(),
                        "{name} udup C={c} {bk:?}"
                    );
                }
            }
        }
    }

    // Sparse MFB single-channel cancellation trigger -> exact MFB-only recompute recovers 1e-12!
    let nb_can = 16usize;
    let mfb_can = 3u8;
    let mut bins_can = vec![u16::from(mfb_can); 40];
    bins_can[0] = 1;
    bins_can[1] = 2;
    let col_can = build_sparse_u8(&bins_can, nb_can as u16, mfb_can);
    let meta_can = make_meta(nb_can as u16, u16::from(mfb_can), false);
    let c_can = 5usize;
    let mut ord_can = vec![1.0_f64; 40 * c_can];
    // On channel 4 (last channel): bin 1 has +1e8, bin 2 has -1e8 + 1e-4? No:
    // Put +1e8 on bin 1, +1e-12 on mfb rows, so node_sum = 1e8 + 38e-12 = 1e8 (total absorption!).
    for r in 0..40 {
        ord_can[r * c_can + 4] = if r == 0 {
            1e8
        } else if r == 1 {
            0.0
        } else {
            1e-12
        };
    }
    let mut ns_can = vec![0.0_f64; c_can];
    sum_channel_values_contiguous(
        &ord_can,
        40,
        c_can,
        usize::MAX,
        &mut ns_can,
        KernelBackend::Scalar,
    )
    .unwrap();
    let (oracle_can_s, oracle_can_c) = oracle_col_hist_naive(&bins_can, &ord_can, nb_can, c_can);
    for &bk in &backends {
        let mut s = vec![0.0_f64; nb_can * c_can];
        let mut cnt = vec![0u32; nb_can];
        build_channel_column_histogram_contiguous(
            &col_can,
            &meta_can,
            0..40,
            &ord_can,
            c_can,
            &ns_can,
            true,
            &mut s,
            &mut cnt,
            bk,
        )
        .unwrap();
        assert_eq!(cnt, oracle_can_c);
        // Must recover exact 38e-12 on channel 4 of mfb (0-ULP vs naive row scan!).
        assert_eq!(
            s[usize::from(mfb_can) * c_can + 4].to_bits(),
            oracle_can_s[usize::from(mfb_can) * c_can + 4].to_bits(),
            "MFB cancellation fallback must recover absorbed 38e-12 exactly ({bk:?})"
        );
    }
}

// ============================================================================
// A4: build_channel_bundle_histograms_{contiguous, indexed} & subfeature_indexed
// ============================================================================

fn run_oracle_a4_channel_bundle_histograms() {
    let mut rng = Xoshiro256PlusPlus::from_seed(0xA4_0004);
    let backends = kernel_backends();
    let n_rows = 240usize;
    let (ds, truth) = build_all_10_variants_dataset(n_rows, &mut rng);
    let layout = ds.build_leaf_hist_layout().unwrap();

    let mut idx_sorted: Vec<u32> = (0..137)
        .map(|_| (rng.next_u64() as usize % n_rows) as u32)
        .collect();
    idx_sorted.sort_unstable();
    let idx_unsorted: Vec<u32> = (0..113)
        .map(|_| (rng.next_u64() as usize % n_rows) as u32)
        .collect();

    let cs = [1usize, 3, 5, 8, 17, 64];
    for &c in &cs {
        let ord_f64: Vec<f64> = (0..n_rows * c)
            .map(|_| (rng.next_f64() - 0.5) * 15.0)
            .collect();
        let ord_f32: Vec<f32> = ord_f64.iter().map(|&v| v as f32).collect();

        let mut ns_full = vec![0.0_f64; c];
        sum_channel_values_contiguous(
            &ord_f64,
            n_rows,
            c,
            usize::MAX,
            &mut ns_full,
            KernelBackend::Scalar,
        )
        .unwrap();
        let mut ns_sd = vec![0.0_f64; c];
        sum_channel_values_contiguous(
            &ord_f64[..idx_sorted.len() * c],
            idx_sorted.len(),
            c,
            usize::MAX,
            &mut ns_sd,
            KernelBackend::Scalar,
        )
        .unwrap();
        let mut ns_ud = vec![0.0_f64; c];
        sum_channel_values_contiguous(
            &ord_f32[..idx_unsorted.len() * c],
            idx_unsorted.len(),
            c,
            usize::MAX,
            &mut ns_ud,
            KernelBackend::Scalar,
        )
        .unwrap();

        for (b_idx, bundle) in ds.bundles().iter().enumerate() {
            let (group_start, group_len, lut) = bundle.build_group_rel_slot_lut(&layout).unwrap();

            // Test both active_sub_flags = None and partial Some(&[true, false, true]).
            for active_flags in [None, Some([true, false, true].as_slice())] {
                let mut ref_gs = vec![999.0_f64; group_len * c];
                let mut ref_gc = vec![777u32; group_len];
                build_channel_bundle_histograms_contiguous(
                    bundle,
                    0..n_rows,
                    &ord_f64,
                    c,
                    &ns_full,
                    lut.as_slice(),
                    active_flags,
                    &mut ref_gs,
                    &mut ref_gc,
                    KernelBackend::Scalar,
                )
                .unwrap();

                // Verify against independent naive per-sub-feature unbundled oracle, and verify
                // inactive sub-feature slots were NOT touched (sentinel 999.0 / 777 preserved).
                for (sub_i, sub) in bundle.sub_features().iter().enumerate() {
                    let fm = layout.feature_meta(sub.feature as usize).unwrap();
                    let rel_off = fm.slot_offset - group_start;
                    let nb = usize::from(sub.num_bins);
                    if active_flags.is_some_and(|fl| !fl[sub_i]) {
                        for b in 0..nb {
                            assert_eq!(ref_gc[rel_off + b], 777);
                            for ch in 0..c {
                                assert_eq!(ref_gs[(rel_off + b) * c + ch], 999.0);
                            }
                        }
                        continue;
                    }
                    let (exp_s, exp_c) =
                        oracle_col_hist_naive(&truth[sub.feature as usize], &ord_f64, nb, c);
                    assert_eq!(
                        &ref_gc[rel_off..rel_off + nb],
                        exp_c.as_slice(),
                        "bundle {b_idx} sub {sub_i} C={c}"
                    );
                    for b in 0..nb {
                        for ch in 0..c {
                            let got = ref_gs[(rel_off + b) * c + ch];
                            let exp = exp_s[b * c + ch];
                            assert!((got - exp).abs() <= 1e-10 * exp.abs().max(1.0));
                        }
                    }
                }

                // Cross-ISA 0-ULP parity on contiguous + indexed (sorted & unsorted).
                let mut ref_igs = vec![0.0_f64; group_len * c];
                let mut ref_igc = vec![0u32; group_len];
                build_channel_bundle_histograms_indexed(
                    bundle,
                    &idx_sorted,
                    true,
                    &ord_f64[..idx_sorted.len() * c],
                    c,
                    &ns_sd,
                    lut.as_slice(),
                    active_flags,
                    &mut ref_igs,
                    &mut ref_igc,
                    KernelBackend::Scalar,
                )
                .unwrap();

                for &bk in &backends[1..] {
                    let mut gs = vec![999.0_f64; group_len * c];
                    let mut gc = vec![777u32; group_len];
                    build_channel_bundle_histograms_contiguous(
                        bundle,
                        0..n_rows,
                        &ord_f64,
                        c,
                        &ns_full,
                        lut.as_slice(),
                        active_flags,
                        &mut gs,
                        &mut gc,
                        bk,
                    )
                    .unwrap();
                    assert_eq!(gc, ref_gc);
                    for i in 0..group_len * c {
                        assert_eq!(gs[i].to_bits(), ref_gs[i].to_bits());
                    }

                    let mut igs = vec![0.0_f64; group_len * c];
                    let mut igc = vec![0u32; group_len];
                    build_channel_bundle_histograms_indexed(
                        bundle,
                        &idx_sorted,
                        true,
                        &ord_f64[..idx_sorted.len() * c],
                        c,
                        &ns_sd,
                        lut.as_slice(),
                        active_flags,
                        &mut igs,
                        &mut igc,
                        bk,
                    )
                    .unwrap();
                    assert_eq!(igc, ref_igc);
                    for i in 0..group_len * c {
                        assert_eq!(igs[i].to_bits(), ref_igs[i].to_bits());
                    }
                }
            }

            // Single-sub-feature indexed builder (f32, unsorted with duplicates) across all backends.
            for (sub_i, sub) in bundle.sub_features().iter().enumerate() {
                let nb = usize::from(sub.num_bins);
                let sub_bins: Vec<u16> = idx_unsorted
                    .iter()
                    .map(|&r| truth[sub.feature as usize][r as usize])
                    .collect();
                let (exp_s, exp_c) =
                    oracle_col_hist_naive(&sub_bins, &ord_f32[..idx_unsorted.len() * c], nb, c);

                let mut ref_s = vec![0.0_f64; nb * c];
                let mut ref_c = vec![0u32; nb];
                build_channel_bundle_subfeature_histogram_indexed(
                    bundle,
                    sub_i,
                    &idx_unsorted,
                    false,
                    &ord_f32[..idx_unsorted.len() * c],
                    c,
                    &ns_ud,
                    &mut ref_s,
                    &mut ref_c,
                    KernelBackend::Scalar,
                )
                .unwrap();
                assert_eq!(ref_c, exp_c);
                for i in 0..nb * c {
                    assert!((ref_s[i] - exp_s[i]).abs() <= 1e-10 * exp_s[i].abs().max(1.0));
                }

                for &bk in &backends[1..] {
                    let mut gs = vec![0.0_f64; nb * c];
                    let mut gc = vec![0u32; nb];
                    build_channel_bundle_subfeature_histogram_indexed(
                        bundle,
                        sub_i,
                        &idx_unsorted,
                        false,
                        &ord_f32[..idx_unsorted.len() * c],
                        c,
                        &ns_ud,
                        &mut gs,
                        &mut gc,
                        bk,
                    )
                    .unwrap();
                    assert_eq!(gc, ref_c);
                    for i in 0..nb * c {
                        assert_eq!(gs[i].to_bits(), ref_s[i].to_bits());
                    }
                }
            }

            // Raw accum_channel_bundle_raw_{contiguous, indexed} parity.
            let mut raw_ref_s = vec![0.0_f64; group_len * c];
            let mut raw_ref_c = vec![0u32; group_len];
            accum_channel_bundle_raw_contiguous(
                bundle.column(),
                0..n_rows,
                &ord_f32,
                c,
                lut.as_slice(),
                group_len,
                &mut raw_ref_s,
                &mut raw_ref_c,
                KernelBackend::Scalar,
            )
            .unwrap();
            let mut raw_iref_s = vec![0.0_f64; group_len * c];
            let mut raw_iref_c = vec![0u32; group_len];
            accum_channel_bundle_raw_indexed(
                bundle.column(),
                &idx_sorted,
                true,
                &ord_f64[..idx_sorted.len() * c],
                c,
                lut.as_slice(),
                group_len,
                &mut raw_iref_s,
                &mut raw_iref_c,
                KernelBackend::Scalar,
            )
            .unwrap();
            for &bk in &backends[1..] {
                let mut rs = vec![0.0_f64; group_len * c];
                let mut rc = vec![0u32; group_len];
                accum_channel_bundle_raw_contiguous(
                    bundle.column(),
                    0..n_rows,
                    &ord_f32,
                    c,
                    lut.as_slice(),
                    group_len,
                    &mut rs,
                    &mut rc,
                    bk,
                )
                .unwrap();
                assert_eq!(rc, raw_ref_c);
                for i in 0..group_len * c {
                    assert_eq!(rs[i].to_bits(), raw_ref_s[i].to_bits());
                }
                accum_channel_bundle_raw_indexed(
                    bundle.column(),
                    &idx_sorted,
                    true,
                    &ord_f64[..idx_sorted.len() * c],
                    c,
                    lut.as_slice(),
                    group_len,
                    &mut rs,
                    &mut rc,
                    bk,
                )
                .unwrap();
                assert_eq!(rc, raw_iref_c);
                for i in 0..group_len * c {
                    assert_eq!(rs[i].to_bits(), raw_iref_s[i].to_bits());
                }
            }
        }
    }

    // Targeted MFB-only recompute on bundle 0 when channel 4 cancels on sub-feature 0.
    let bundle0 = &ds.bundles()[0];
    let (g_start, g_len, lut0) = bundle0.build_group_rel_slot_lut(&layout).unwrap();
    let sub0 = bundle0.sub_features()[0];
    let c_can = 5usize;
    let mut ord_can = vec![1.0_f64; n_rows * c_can];
    for r in 0..n_rows {
        let is_sub0_non_mfb = truth[sub0.feature as usize][r] != sub0.most_freq_bin;
        ord_can[r * c_can + 4] = if is_sub0_non_mfb { 1e8 } else { 1e-12 };
    }
    let mut ns_can = vec![0.0_f64; c_can];
    sum_channel_values_contiguous(
        &ord_can,
        n_rows,
        c_can,
        usize::MAX,
        &mut ns_can,
        KernelBackend::Scalar,
    )
    .unwrap();
    let (exp_sub0_s, exp_sub0_c) = oracle_col_hist_naive(
        &truth[sub0.feature as usize],
        &ord_can,
        usize::from(sub0.num_bins),
        c_can,
    );
    let fm0 = layout.feature_meta(sub0.feature as usize).unwrap();
    let rel0 = fm0.slot_offset - g_start;
    let mfb0 = usize::from(sub0.most_freq_bin);
    for &bk in &backends {
        let mut gs = vec![0.0_f64; g_len * c_can];
        let mut gc = vec![0u32; g_len];
        build_channel_bundle_histograms_contiguous(
            bundle0,
            0..n_rows,
            &ord_can,
            c_can,
            &ns_can,
            lut0.as_slice(),
            None,
            &mut gs,
            &mut gc,
            bk,
        )
        .unwrap();
        assert_eq!(gc[rel0 + mfb0], exp_sub0_c[mfb0]);
        assert_eq!(
            gs[(rel0 + mfb0) * c_can + 4].to_bits(),
            exp_sub0_s[mfb0 * c_can + 4].to_bits(),
            "bundle targeted MFB-only recompute must recover exact absorbed 1e-12 ({bk:?})"
        );
    }
}

// ============================================================================
// A5: reconstruct_channel_most_freq_bin, subtract & merge cancellation matrix
// ============================================================================

fn run_oracle_a5_mfb_subtract_merge_cancellation() {
    let backends = kernel_backends();
    let cs = [1usize, 3, 5, 8, 17, 64];

    for &c in &cs {
        let nb = 11usize;
        // 1) Last-channel > 2^20 cancellation on last bin.
        let mut p_s = vec![2.0_f64; nb * c];
        let mut b_s = vec![0.5_f64; nb * c];
        let p_c = vec![10u32; nb];
        let b_c = vec![4u32; nb];
        p_s[(nb - 1) * c + (c - 1)] = 1e8 + 1e-9;
        b_s[(nb - 1) * c + (c - 1)] = 1e8;

        for &bk in &backends {
            let mut os = vec![0.0_f64; nb * c];
            let mut oc = vec![0u32; nb];
            assert_eq!(
                subtract_channel_histograms(&p_s, &p_c, &b_s, &b_c, nb, c, &mut os, &mut oc, bk)
                    .unwrap(),
                SubtractionStatus::NeedsRecompute,
                "single-channel cancellation C={c} {bk:?}"
            );
            let mut ip_s = p_s.clone();
            let mut ip_c = p_c.clone();
            assert_eq!(
                subtract_channel_histograms_in_place(&mut ip_s, &mut ip_c, &b_s, &b_c, nb, c, bk)
                    .unwrap(),
                SubtractionStatus::NeedsRecompute,
                "in-place cancellation C={c} {bk:?}"
            );
        }

        // 2) Total absorption: 1e8 - 1e8 == 0.0 with dc > 0 -> NeedsRecompute.
        let mut p_abs = vec![2.0_f64; nb * c];
        let mut b_abs = vec![0.5_f64; nb * c];
        p_abs[c - 1] = 1e8;
        b_abs[c - 1] = 1e8;
        for &bk in &backends {
            let mut os = vec![0.0_f64; nb * c];
            let mut oc = vec![0u32; nb];
            assert_eq!(
                subtract_channel_histograms(
                    &p_abs, &p_c, &b_abs, &b_c, nb, c, &mut os, &mut oc, bk
                )
                .unwrap(),
                SubtractionStatus::NeedsRecompute
            );
        }

        // 3) Exact zero: 0.0 - 0.0 == 0.0 with dc > 0 -> Exact (zero false positives!).
        let p_z = vec![0.0_f64; nb * c];
        let b_z = vec![-0.0_f64; nb * c];
        for &bk in &backends {
            let mut os = vec![0.0_f64; nb * c];
            let mut oc = vec![0u32; nb];
            assert_eq!(
                subtract_channel_histograms(&p_z, &p_c, &b_z, &b_c, nb, c, &mut os, &mut oc, bk)
                    .unwrap(),
                SubtractionStatus::Exact
            );
        }

        // 4) Subnormals (5e-324), near-f64::MAX (1e308), and NaN / +-inf.
        let subn = f64::from_bits(1); // ~5e-324
        let p_sub = vec![3.0 * subn; nb * c];
        let b_sub = vec![subn; nb * c];
        let p_big = vec![1e305_f64; nb * c];
        let b_big = vec![2e304_f64; nb * c];
        let mut p_nan = vec![1.0_f64; nb * c];
        p_nan[c - 1] = f64::NAN;
        let mut p_inf = vec![1.0_f64; nb * c];
        p_inf[c - 1] = f64::INFINITY;
        let p_ovf = vec![f64::MAX; nb * c];
        let b_ovf = vec![-f64::MAX; nb * c];

        for &bk in &backends {
            let mut os = vec![0.0_f64; nb * c];
            let mut oc = vec![0u32; nb];
            assert_eq!(
                subtract_channel_histograms(
                    &p_sub, &p_c, &b_sub, &b_c, nb, c, &mut os, &mut oc, bk
                )
                .unwrap(),
                SubtractionStatus::Exact
            );
            assert_eq!(
                subtract_channel_histograms(
                    &p_big, &p_c, &b_big, &b_c, nb, c, &mut os, &mut oc, bk
                )
                .unwrap(),
                SubtractionStatus::Exact
            );
            assert_eq!(
                subtract_channel_histograms(&p_nan, &p_c, &b_s, &b_c, nb, c, &mut os, &mut oc, bk)
                    .unwrap(),
                SubtractionStatus::NeedsRecompute
            );
            assert_eq!(
                subtract_channel_histograms(&p_inf, &p_c, &b_s, &b_c, nb, c, &mut os, &mut oc, bk)
                    .unwrap(),
                SubtractionStatus::NeedsRecompute
            );
            assert_eq!(
                subtract_channel_histograms(
                    &p_ovf, &p_c, &b_ovf, &b_c, nb, c, &mut os, &mut oc, bk
                )
                .unwrap(),
                SubtractionStatus::NeedsRecompute
            );
        }

        // 5) reconstruct_channel_most_freq_bin: clean, cancelled last channel, other_cnt == 0,
        //    mfb_cnt == 0, count underflow.
        let mfb = 4usize;
        let mut base_s = vec![0.0_f64; nb * c];
        let mut base_c = vec![0u32; nb];
        let mut node_s = vec![0.0_f64; c];
        let mut total_cnt = 0u32;
        for b in 0..nb {
            if b != mfb {
                base_c[b] = 3;
                total_cnt += 3;
                for ch in 0..c {
                    let v = (b + 1) as f64 * (ch + 1) as f64;
                    base_s[b * c + ch] = v;
                    node_s[ch] += v;
                }
            }
        }
        // Add MFB contribution cleanly.
        total_cnt += 5;
        for (ch, slot) in node_s.iter_mut().enumerate().take(c) {
            *slot += 7.5 * (ch + 1) as f64;
        }
        let mut ref_rs = base_s.clone();
        let mut ref_rc = base_c.clone();
        let st_ref = reconstruct_channel_most_freq_bin(
            &mut ref_rs,
            &mut ref_rc,
            nb,
            mfb,
            c,
            &node_s,
            total_cnt,
            KernelBackend::Scalar,
        )
        .unwrap();
        assert_eq!(st_ref, SubtractionStatus::Exact);
        assert_eq!(ref_rc[mfb], 5);

        for &bk in &backends[1..] {
            let mut rs = base_s.clone();
            let mut rc = base_c.clone();
            let st = reconstruct_channel_most_freq_bin(
                &mut rs, &mut rc, nb, mfb, c, &node_s, total_cnt, bk,
            )
            .unwrap();
            assert_eq!(st, SubtractionStatus::Exact);
            assert_eq!(rc, ref_rc);
            for i in 0..nb * c {
                assert_eq!(rs[i].to_bits(), ref_rs[i].to_bits());
            }

            // Inject cancellation on last channel in reconstruct_channel_most_freq_bin.
            let mut bad_rs = base_s.clone();
            let mut bad_rc = base_c.clone();
            let mut bad_ns = node_s.clone();
            bad_rs[c - 1] = 1e8;
            bad_ns[c - 1] = 1e8 + 1e-9;
            for b in 1..nb {
                if b != mfb {
                    bad_rs[b * c + (c - 1)] = 0.0;
                }
            }
            assert_eq!(
                reconstruct_channel_most_freq_bin(
                    &mut bad_rs,
                    &mut bad_rc,
                    nb,
                    mfb,
                    c,
                    &bad_ns,
                    total_cnt,
                    bk
                )
                .unwrap(),
                SubtractionStatus::NeedsRecompute
            );
        }

        // Merge overflow rejection.
        let mut ov_c = vec![u32::MAX; nb];
        let mut ov_s = vec![0.0_f64; nb * c];
        assert!(matches!(
            merge_channel_histograms_in_place(
                &mut ov_s,
                &mut ov_c,
                &base_s,
                &vec![1u32; nb],
                nb,
                c,
                KernelBackend::Auto
            ),
            Err(ArborError::InvalidData { .. })
        ));
    }
}

// ============================================================================
// A6: FeatureColumn::{as_dense_u8, as_dense_u16, decode_rows_into} &
//     QuantizedDataset::decode_feature_rows_into across all 10 variants
// ============================================================================

fn run_oracle_a6_column_views_and_decode() {
    let mut rng = Xoshiro256PlusPlus::from_seed(0xA6_0006);
    let n_rows = 520usize;
    let (ds, truth) = build_all_10_variants_dataset(n_rows, &mut rng);

    // Check as_dense_u8 / as_dense_u16 on all 6 unbundled columns.
    assert!(ds.column(0).unwrap().as_dense_u8().is_none());
    assert!(ds.column(0).unwrap().as_dense_u16().is_none());
    assert!(ds.column(1).unwrap().as_dense_u8().is_none()); // DenseU4
    assert!(ds.column(1).unwrap().as_dense_u16().is_none());
    assert_eq!(ds.column(2).unwrap().as_dense_u8().unwrap().len(), n_rows);
    assert!(ds.column(2).unwrap().as_dense_u16().is_none());
    for (r, &b) in ds
        .column(2)
        .unwrap()
        .as_dense_u8()
        .unwrap()
        .iter()
        .enumerate()
    {
        assert_eq!(u16::from(b), truth[2][r]);
    }
    assert!(ds.column(3).unwrap().as_dense_u8().is_none());
    assert_eq!(
        ds.column(3).unwrap().as_dense_u16().unwrap(),
        truth[3].as_slice()
    );
    assert!(ds.column(4).unwrap().as_dense_u8().is_none()); // SparseU8
    assert!(ds.column(5).unwrap().as_dense_u16().is_none()); // SparseU16

    // Query patterns covering:
    // - empty rows
    // - sorted full range (moderate-sparse two-pointer merge)
    // - sorted dense duplicate bootstrap slice (galloping & merge with duplicates)
    // - sorted empty sparse window (rows entirely between sparse hits)
    // - unsorted random permutation with duplicates
    let full_sorted: Vec<u32> = (0..n_rows as u32).collect();
    let mut dup_sorted: Vec<u32> = (0..320)
        .map(|_| (rng.next_u64() as usize % n_rows) as u32)
        .collect();
    dup_sorted.sort_unstable();
    let small_window: Vec<u32> = vec![4, 5, 5, 6, 7, 8];
    let unsorted_perm: Vec<u32> = (0..217)
        .map(|_| (rng.next_u64() as usize % n_rows) as u32)
        .collect();

    let queries: [&[u32]; 5] = [
        &[],
        &full_sorted,
        &dup_sorted,
        &small_window,
        &unsorted_perm,
    ];

    for (f, truth_f) in truth.iter().enumerate().take(ds.n_features()) {
        for &q in &queries {
            let mut out = vec![0xBEEFu16; q.len()];
            ds.decode_feature_rows_into(f, q, &mut out).unwrap();
            for (pos, &r) in q.iter().enumerate() {
                assert_eq!(
                    out[pos], truth_f[r as usize],
                    "decode_feature_rows_into mismatch feature={f} pos={pos} row={r}"
                );
            }
            if f < 6 {
                let mut col_out = vec![0xBEEFu16; q.len()];
                ds.column(f)
                    .unwrap()
                    .decode_rows_into(q, &mut col_out)
                    .unwrap();
                assert_eq!(col_out, out);
            }
        }
    }

    // Fail-closed error checks: OOB feature, length mismatch, OOB row index with ZERO partial mutation!
    let mut sentinel = vec![0xCAFEu16; 5];
    assert!(matches!(
        ds.decode_feature_rows_into(ds.n_features(), &[0, 1, 2, 3, 4], &mut sentinel),
        Err(ArborError::InvalidData { .. })
    ));
    assert_eq!(sentinel, vec![0xCAFEu16; 5]);

    assert!(matches!(
        ds.decode_feature_rows_into(2, &[0, 1, 2], &mut sentinel),
        Err(ArborError::ShapeMismatch { .. })
    ));
    assert_eq!(sentinel, vec![0xCAFEu16; 5]);

    // OOB row at last position across both unbundled & bundled variants -> sentinel untouched!
    let bad_rows = [0u32, 1, 2, 3, n_rows as u32];
    for f in [0usize, 1, 2, 3, 4, 5, 6, 9, 12, 15] {
        let mut s = vec![0xCAFEu16; bad_rows.len()];
        assert!(matches!(
            ds.decode_feature_rows_into(f, &bad_rows, &mut s),
            Err(ArborError::InvalidData { .. })
        ));
        assert_eq!(
            s,
            vec![0xCAFEu16; bad_rows.len()],
            "feature {f} partially mutated out_bins on OOB error!"
        );
    }
}

// ============================================================================
// A7: partition::{count_split_indices, partition_indices_into} across all 10 variants
// ============================================================================

fn oracle_eval_bin(bin: u16, dec: SplitDecision<'_>) -> bool {
    if dec.missing_bin == Some(bin) {
        return dec.default_left;
    }
    match dec.kind {
        SplitKind::Numerical { threshold } => bin <= threshold,
        SplitKind::CategoricalBitset { left_bitset } => {
            let w = (bin >> 6) as usize;
            let b = u32::from(bin & 63);
            left_bitset
                .get(w)
                .is_some_and(|&word| ((word >> b) & 1) != 0)
        }
    }
}

fn run_oracle_a7_standalone_partition() {
    let mut rng = Xoshiro256PlusPlus::from_seed(0xA7_0007);
    let backends = partition_backends();
    let n_rows = 2100usize;
    let (ds, truth) = build_all_10_variants_dataset(n_rows, &mut rng);

    let lengths = [
        0usize, 1, 7, 8, 15, 16, 31, 32, 63, 64, 511, 512, 513, 1025, 2049,
    ];
    let cat_words = [
        0xAAAA_5555_0F0F_F0F0_u64,
        0x1234_5678_9ABC_DEF0_u64,
        0x0F0F_0F0F_0F0F_0F0F_u64,
        0xFFFF_0000_FFFF_0000_u64,
        0x5555_AAAA_5555_AAAA_u64,
    ];

    // Representative feature index for each of the 10 variants:
    // 0: Trivial, 1: DenseU4, 2: DenseU8, 3: DenseU16, 4: SparseU8, 5: SparseU16,
    // 6: BundledDenseU8, 9: BundledDenseU16, 12: BundledSparseU8, 15: BundledSparseU16
    let variant_features = [0usize, 1, 2, 3, 4, 5, 6, 9, 12, 15];

    for &f in &variant_features {
        let col = ds.partition_column(f).unwrap();
        let meta = ds.column_meta(f).unwrap();
        let nb = meta.num_bins;
        let decisions = [
            SplitDecision {
                kind: SplitKind::Numerical { threshold: nb / 2 },
                missing_bin: meta.missing_bin,
                default_left: true,
            },
            SplitDecision {
                kind: SplitKind::Numerical { threshold: nb / 3 },
                missing_bin: meta.missing_bin,
                default_left: false,
            },
            SplitDecision {
                kind: SplitKind::CategoricalBitset {
                    left_bitset: &cat_words,
                },
                missing_bin: meta.missing_bin,
                default_left: true,
            },
            SplitDecision {
                kind: SplitKind::CategoricalBitset {
                    left_bitset: &cat_words,
                },
                missing_bin: meta.missing_bin,
                default_left: false,
            },
        ];

        for &len in &lengths {
            let mut rows_sorted: Vec<u32> = (0..len)
                .map(|_| (rng.next_u64() as usize % n_rows) as u32)
                .collect();
            let rows_unsorted = rows_sorted.clone();
            rows_sorted.sort_unstable();

            for rows in [rows_sorted.as_slice(), rows_unsorted.as_slice()] {
                for &dec in &decisions {
                    // Independent naive scalar filter oracle (`eval_bin == true => LEFT`).
                    let mut exp_left = Vec::new();
                    let mut exp_right = Vec::new();
                    for &r in rows {
                        if oracle_eval_bin(truth[f][r as usize], dec) {
                            exp_left.push(r);
                        } else {
                            exp_right.push(r);
                        }
                    }

                    for &bk in &backends {
                        let (nl, nr) = count_split_indices(rows, col, dec, bk).unwrap();
                        assert_eq!(nl, exp_left.len(), "count left f={f} len={len} {bk:?}");
                        assert_eq!(nr, exp_right.len(), "count right f={f} len={len} {bk:?}");

                        // Mode 1: 1-pass oversized buffers (`len == rows.len()`).
                        let mut out_l = vec![u32::MAX; rows.len()];
                        let mut out_r = vec![u32::MAX; rows.len()];
                        let (pl, pr) =
                            partition_indices_into(rows, col, dec, &mut out_l, &mut out_r, bk)
                                .unwrap();
                        assert_eq!((pl, pr), (exp_left.len(), exp_right.len()));
                        assert_eq!(&out_l[..pl], exp_left.as_slice());
                        assert_eq!(&out_r[..pr], exp_right.as_slice());

                        // Mode 2: 2-pass exact-sized `scratch.split_at_mut(nl)`.
                        let mut scratch = vec![u32::MAX; rows.len()];
                        let (exact_l, exact_r) = scratch.split_at_mut(nl);
                        let (pl2, pr2) =
                            partition_indices_into(rows, col, dec, exact_l, exact_r, bk).unwrap();
                        assert_eq!((pl2, pr2), (nl, nr));
                        assert_eq!(exact_l, exp_left.as_slice());
                        assert_eq!(exact_r, exp_right.as_slice());
                    }
                }
            }
        }
    }

    // Error contracts: too-short out_left / out_right -> ShapeMismatch; OOB rid -> InvalidData.
    let col = ds.partition_column(2).unwrap();
    let dec = SplitDecision {
        kind: SplitKind::Numerical { threshold: 32 },
        missing_bin: None,
        default_left: true,
    };
    let rows: Vec<u32> = (0..100).collect();
    let (nl, nr) = count_split_indices(&rows, col, dec, PartitionBackend::Auto).unwrap();
    assert!(nl > 0 && nr > 0);
    assert!(matches!(
        partition_indices_into(
            &rows,
            col,
            dec,
            &mut vec![0; nl - 1],
            &mut vec![0; nr],
            PartitionBackend::Auto
        ),
        Err(ArborError::ShapeMismatch { .. })
    ));
    assert!(matches!(
        partition_indices_into(
            &rows,
            col,
            dec,
            &mut vec![0; nl],
            &mut vec![0; nr - 1],
            PartitionBackend::Auto
        ),
        Err(ArborError::ShapeMismatch { .. })
    ));
    assert!(matches!(
        count_split_indices(&[0, 1, n_rows as u32], col, dec, PartitionBackend::Auto),
        Err(ArborError::InvalidData { .. })
    ));
}

// ============================================================================
// A8: accumulate_indexed_sums_f64, accumulate_split_stats_f64,
//     accumulate_leaf_stats_by_id_f64 (0-ULP + adversarial scales + zero cancel)
// ============================================================================

/// Independent compensated Kahan-Babushka-Neumaier sum for high-precision accuracy checks.
fn oracle_neumaier_sum(xs: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    let mut c = 0.0_f64;
    for &x in xs {
        let t = sum + x;
        if sum.abs() >= x.abs() {
            c += (sum - t) + x;
        } else {
            c += (x - t) + sum;
        }
        sum = t;
    }
    sum + c
}

fn run_oracle_a8_sufficient_stats_and_adversarial_scales() {
    let mut rng = Xoshiro256PlusPlus::from_seed(0xA8_0008);
    let backends = kernel_backends();
    let lengths = [
        0usize, 1, 3, 4, 7, 8, 9, 15, 16, 17, 255, 256, 257, 511, 512, 513, 1027,
    ];
    let scales = [1e-50_f64, 1e-9, 1.0, 1e8, 1e13];

    let max_n = 1100usize;
    let (ds, truth) = build_all_10_variants_dataset(max_n, &mut rng);

    for &scale in &scales {
        let values: Vec<f64> = (0..max_n)
            .map(|_| (rng.next_f64() - 0.5) * 2.0 * scale)
            .collect();
        let weights: Vec<f64> = (0..max_n).map(|_| rng.next_f64() * 2.5 + 0.05).collect();

        for &len in &lengths {
            let rows: Vec<u32> = (0..len)
                .map(|_| (rng.next_u64() as usize % max_n) as u32)
                .collect();

            // 1) accumulate_indexed_sums_f64 (unweighted & weighted)
            let ref_u =
                accumulate_indexed_sums_f64(&rows, &values, None, KernelBackend::Scalar).unwrap();
            let ref_w =
                accumulate_indexed_sums_f64(&rows, &values, Some(&weights), KernelBackend::Scalar)
                    .unwrap();

            // Verify accuracy against independent compensated oracle.
            let raw_y: Vec<f64> = rows.iter().map(|&r| values[r as usize]).collect();
            let raw_w: Vec<f64> = rows.iter().map(|&r| weights[r as usize]).collect();
            let raw_wy: Vec<f64> = rows
                .iter()
                .map(|&r| weights[r as usize] * values[r as usize])
                .collect();
            let comp_y = oracle_neumaier_sum(&raw_y);
            let comp_w = oracle_neumaier_sum(&raw_w);
            let comp_wy = oracle_neumaier_sum(&raw_wy);
            let abs_y: f64 = raw_y.iter().map(|v| v.abs()).sum();
            let abs_wy: f64 = raw_wy.iter().map(|v| v.abs()).sum();
            assert!((ref_u.sum_wy - comp_y).abs() <= 1e-12 * abs_y.max(scale * 1e-12));
            assert!((ref_w.sum_w - comp_w).abs() <= 1e-12 * comp_w.max(1.0));
            assert!((ref_w.sum_wy - comp_wy).abs() <= 1e-12 * abs_wy.max(scale * 1e-12));

            for &bk in &backends[1..] {
                let gu = accumulate_indexed_sums_f64(&rows, &values, None, bk).unwrap();
                let gw = accumulate_indexed_sums_f64(&rows, &values, Some(&weights), bk).unwrap();
                assert_eq!(gu.count, ref_u.count);
                assert_eq!(gu.sum_w.to_bits(), ref_u.sum_w.to_bits());
                assert_eq!(gu.sum_wy.to_bits(), ref_u.sum_wy.to_bits());
                assert_eq!(gw.count, ref_w.count);
                assert_eq!(gw.sum_w.to_bits(), ref_w.sum_w.to_bits());
                assert_eq!(gw.sum_wy.to_bits(), ref_w.sum_wy.to_bits());
            }

            // 2) accumulate_split_stats_f64 across DenseU8 + SparseU8 + BundledDenseU8 + Trivial.
            for &f in &[0usize, 2, 4, 6] {
                let col = ds.partition_column(f).unwrap();
                let nb = ds.column_meta(f).unwrap().num_bins;
                let dec = SplitDecision {
                    kind: SplitKind::Numerical { threshold: nb / 2 },
                    missing_bin: ds.column_meta(f).unwrap().missing_bin,
                    default_left: true,
                };
                let ref_su = accumulate_split_stats_f64(
                    &rows,
                    &values,
                    None,
                    col,
                    dec,
                    KernelBackend::Scalar,
                )
                .unwrap();
                let ref_sw = accumulate_split_stats_f64(
                    &rows,
                    &values,
                    Some(&weights),
                    col,
                    dec,
                    KernelBackend::Scalar,
                )
                .unwrap();

                // Independent naive filter accuracy check.
                let mut l_cnt = 0u32;
                let mut r_cnt = 0u32;
                let mut l_wy = Vec::new();
                let mut r_wy = Vec::new();
                for &r in &rows {
                    let wi = weights[r as usize];
                    let yi = values[r as usize];
                    if oracle_eval_bin(truth[f][r as usize], dec) {
                        l_cnt += 1;
                        l_wy.push(wi * yi);
                    } else {
                        r_cnt += 1;
                        r_wy.push(wi * yi);
                    }
                }
                assert_eq!(ref_su.left_count, l_cnt);
                assert_eq!(ref_su.right_count, r_cnt);
                assert_eq!(ref_sw.left_count, l_cnt);
                assert_eq!(ref_sw.right_count, r_cnt);
                let l_comp = oracle_neumaier_sum(&l_wy);
                let r_comp = oracle_neumaier_sum(&r_wy);
                let l_abs: f64 = l_wy.iter().map(|v| v.abs()).sum();
                let r_abs: f64 = r_wy.iter().map(|v| v.abs()).sum();
                assert!((ref_sw.left_sum_wy - l_comp).abs() <= 1e-12 * l_abs.max(scale * 1e-12));
                assert!((ref_sw.right_sum_wy - r_comp).abs() <= 1e-12 * r_abs.max(scale * 1e-12));

                for &bk in &backends[1..] {
                    let gsu =
                        accumulate_split_stats_f64(&rows, &values, None, col, dec, bk).unwrap();
                    let gsw =
                        accumulate_split_stats_f64(&rows, &values, Some(&weights), col, dec, bk)
                            .unwrap();
                    assert_eq!(gsu.left_count, ref_su.left_count);
                    assert_eq!(gsu.right_count, ref_su.right_count);
                    assert_eq!(gsu.left_sum_w.to_bits(), ref_su.left_sum_w.to_bits());
                    assert_eq!(gsu.left_sum_wy.to_bits(), ref_su.left_sum_wy.to_bits());
                    assert_eq!(gsu.right_sum_w.to_bits(), ref_su.right_sum_w.to_bits());
                    assert_eq!(gsu.right_sum_wy.to_bits(), ref_su.right_sum_wy.to_bits());
                    assert_eq!(gsw.left_count, ref_sw.left_count);
                    assert_eq!(gsw.right_count, ref_sw.right_count);
                    assert_eq!(gsw.left_sum_w.to_bits(), ref_sw.left_sum_w.to_bits());
                    assert_eq!(gsw.left_sum_wy.to_bits(), ref_sw.left_sum_wy.to_bits());
                    assert_eq!(gsw.right_sum_w.to_bits(), ref_sw.right_sum_w.to_bits());
                    assert_eq!(gsw.right_sum_wy.to_bits(), ref_sw.right_sum_wy.to_bits());
                }
            }
        }
    }

    // 3) 2^40 split disparity (left rows at 1e12, right rows at 1e-5 -> ZERO parent-minus-child cancellation!).
    {
        let n_disp = 600usize;
        let bins_disp: Vec<u8> = (0..n_disp)
            .map(|i| if i % 2 == 0 { 0 } else { 1 })
            .collect();
        let vals_disp: Vec<f64> = (0..n_disp)
            .map(|i| if i % 2 == 0 { 1e12 } else { 1e-5 })
            .collect();
        let rows_disp: Vec<u32> = (0..n_disp as u32).collect();
        let col_disp = PartitionColumn::DenseU8 {
            bins: &bins_disp,
            num_bins: 2,
        };
        let dec_disp = SplitDecision {
            kind: SplitKind::Numerical { threshold: 0 },
            missing_bin: None,
            default_left: true,
        };
        for &bk in &backends {
            let st =
                accumulate_split_stats_f64(&rows_disp, &vals_disp, None, col_disp, dec_disp, bk)
                    .unwrap();
            assert_eq!(st.left_count, 300);
            assert_eq!(st.right_count, 300);
            assert!((st.left_sum_wy - 300e12).abs() <= 1e-2);
            // Parent-minus-child would have 1e12 * 1e-16 = 1e-4 error (100% wrong for 300e-5 = 3e-3)!
            // Direct accumulation must achieve ~1e-18 absolute error!
            assert!(
                (st.right_sum_wy - 300e-5).abs() <= 1e-15,
                "direct split accumulation must suffer ZERO cancellation, got {} ({bk:?})",
                st.right_sum_wy
            );
        }
    }

    // 4) accumulate_leaf_stats_by_id_f64: all-same-leaf, uniform, skewed across num_leaves in {1, 2, 17, 128}.
    for &num_leaves in &[1usize, 2, 17, 128] {
        let m = 533usize;
        let vals: Vec<f64> = (0..m).map(|_| (rng.next_f64() - 0.5) * 50.0).collect();
        let wts: Vec<f64> = (0..m).map(|_| rng.next_f64() * 4.0 + 0.01).collect();
        let patterns: [Vec<u32>; 3] = [
            vec![0u32; m],
            (0..m).map(|i| (i % num_leaves) as u32).collect(),
            (0..m)
                .map(|i| {
                    if i % 5 == 0 {
                        (num_leaves - 1) as u32
                    } else {
                        0
                    }
                })
                .collect(),
        ];
        for lids in &patterns {
            let mut exp_c = vec![0u32; num_leaves];
            let mut exp_wu = vec![0.0_f64; num_leaves];
            let mut exp_wyu = vec![0.0_f64; num_leaves];
            let mut exp_ww = vec![0.0_f64; num_leaves];
            let mut exp_wyw = vec![0.0_f64; num_leaves];
            for i in 0..m {
                let l = lids[i] as usize;
                exp_c[l] += 1;
                exp_wyu[l] += vals[i];
                exp_ww[l] += wts[i];
                exp_wyw[l] += wts[i] * vals[i];
            }
            for l in 0..num_leaves {
                exp_wu[l] = f64::from(exp_c[l]);
                if exp_wyu[l] == 0.0 {
                    exp_wyu[l] = 0.0;
                }
                if exp_ww[l] == 0.0 {
                    exp_ww[l] = 0.0;
                }
                if exp_wyw[l] == 0.0 {
                    exp_wyw[l] = 0.0;
                }
            }

            for &bk in &backends {
                let mut gc = vec![999u32; num_leaves];
                let mut gw = vec![999.0_f64; num_leaves];
                let mut gwy = vec![999.0_f64; num_leaves];
                accumulate_leaf_stats_by_id_f64(
                    lids, &vals, None, num_leaves, &mut gc, &mut gw, &mut gwy, bk,
                )
                .unwrap();
                assert_eq!(gc, exp_c);
                for l in 0..num_leaves {
                    assert_eq!(gw[l].to_bits(), exp_wu[l].to_bits());
                    assert_eq!(gwy[l].to_bits(), exp_wyu[l].to_bits());
                }

                accumulate_leaf_stats_by_id_f64(
                    lids,
                    &vals,
                    Some(&wts),
                    num_leaves,
                    &mut gc,
                    &mut gw,
                    &mut gwy,
                    bk,
                )
                .unwrap();
                assert_eq!(gc, exp_c);
                for l in 0..num_leaves {
                    assert_eq!(gw[l].to_bits(), exp_ww[l].to_bits());
                    assert_eq!(gwy[l].to_bits(), exp_wyw[l].to_bits());
                }
            }
        }
    }

    // 5) Adversarial edge cases:
    //    - -0.0 inputs canonicalized to +0.0
    //    - unreferenced NaN outside `rows` ALLOWED
    //    - referenced NaN / +-inf / negative weight REJECTED at earliest `pos`
    //    - 1e308 + 1e308 overflow REJECTED
    //    - fail-closed leaf_stats leaves output untouched on error
    let neg_zero = vec![-0.0_f64; 17];
    let rows17: Vec<u32> = (0..17).collect();
    for &bk in &backends {
        let st = accumulate_indexed_sums_f64(&rows17, &neg_zero, Some(&[0.0_f64; 17]), bk).unwrap();
        assert_eq!(st.sum_w.to_bits(), 0.0_f64.to_bits());
        assert_eq!(st.sum_wy.to_bits(), 0.0_f64.to_bits());
    }

    let vals_unref_nan = [1.0_f64, 2.0, f64::NAN, 4.0];
    let st_unref =
        accumulate_indexed_sums_f64(&[0, 1, 3], &vals_unref_nan, None, KernelBackend::Auto)
            .unwrap();
    assert_eq!(
        st_unref,
        SufficientStatsF64 {
            count: 3,
            sum_w: 3.0,
            sum_wy: 7.0
        }
    );

    assert!(matches!(
        accumulate_indexed_sums_f64(&[0, 2, 3], &vals_unref_nan, None, KernelBackend::Auto),
        Err(ArborError::InvalidFloat { index: 1, value, .. }) if value.is_nan()
    ));
    assert!(matches!(
        accumulate_indexed_sums_f64(&[0, 1], &[1.0, 2.0], Some(&[1.0, -0.5]), KernelBackend::Auto),
        Err(ArborError::InvalidFloat { index: 1, value, .. }) if value == -0.5
    ));
    assert!(matches!(
        accumulate_indexed_sums_f64(&[0, 1], &[1e308, 1e308], None, KernelBackend::Auto),
        Err(ArborError::InvalidData { .. })
    ));

    let mut sent_c = vec![77u32; 4];
    let mut sent_w = vec![77.0_f64; 4];
    let mut sent_wy = vec![77.0_f64; 4];
    assert!(matches!(
        accumulate_leaf_stats_by_id_f64(
            &[0, 1, 4],
            &[1.0, 2.0, 3.0],
            None,
            4,
            &mut sent_c,
            &mut sent_w,
            &mut sent_wy,
            KernelBackend::Auto
        ),
        Err(ArborError::InvalidData { .. })
    ));
    assert_eq!(sent_c, vec![77u32; 4]);
    assert_eq!(sent_w, vec![77.0_f64; 4]);
    assert_eq!(sent_wy, vec![77.0_f64; 4]);
}

// ============================================================================
// CountingAllocator == 0 Zero-Allocation Gate Across All Phase 3A L0 APIs
// ============================================================================

fn run_zero_alloc_counting_allocator_gate() {
    let mut rng = Xoshiro256PlusPlus::from_seed(0x0000_2E20);
    let n_rows = 300usize;
    let (ds, _truth) = build_all_10_variants_dataset(n_rows, &mut rng);
    let layout = ds.build_leaf_hist_layout().unwrap();
    let bundle0 = &ds.bundles()[0];
    let (_g_start, g_len, lut0) = bundle0.build_group_rel_slot_lut(&layout).unwrap();

    let c = 17usize;
    let cm_f64: Vec<f64> = (0..n_rows * c).map(|i| (i as f64) * 0.01).collect();
    let mut rm_f64 = vec![0.0_f64; n_rows * c];
    let mut ord_f64 = vec![0.0_f64; n_rows * c];
    let rows: Vec<u32> = (0..n_rows as u32).collect();
    let mut node_sums = vec![0.0_f64; c];
    let mut out_sums = vec![0.0_f64; 256 * c];
    let mut out_counts = vec![0u32; 256];
    let mut out_sums2 = vec![0.0_f64; 256 * c];
    let mut out_counts2 = vec![0u32; 256];
    let mut g_sums = vec![0.0_f64; g_len * c];
    let mut g_counts = vec![0u32; g_len];
    let mut decoded = vec![0u16; n_rows];
    let mut part_l = vec![0u32; n_rows];
    let mut part_r = vec![0u32; n_rows];
    let vals: Vec<f64> = (0..n_rows).map(|i| (i as f64) * 0.25).collect();
    let wts: Vec<f64> = (0..n_rows).map(|i| 1.0 + (i % 5) as f64).collect();
    let leaf_ids: Vec<u32> = (0..n_rows).map(|i| (i % 19) as u32).collect();
    let mut lc = vec![0u32; 19];
    let mut lw = vec![0.0_f64; 19];
    let mut lwy = vec![0.0_f64; 19];

    let col2 = ds.column(2).unwrap();
    let meta2 = ds.column_meta(2).unwrap();
    let pcol2 = ds.partition_column(2).unwrap();
    let pcol6 = ds.partition_column(6).unwrap();
    let dec = SplitDecision {
        kind: SplitKind::Numerical { threshold: 5 },
        missing_bin: None,
        default_left: true,
    };

    // Warm up runtime CPU feature detection (`is_x86_feature_detected!`) before tracking.
    let _ = KernelBackend::Auto.resolve();
    let _ = is_avx2_available();
    let _ = is_partition_avx512_available();

    assert_zero_alloc("pack_channel_values_interleaved", || {
        pack_channel_values_interleaved(&cm_f64, n_rows, c, &mut rm_f64, KernelBackend::Auto)
            .unwrap();
    });
    assert_zero_alloc("gather_channel_values_indexed", || {
        gather_channel_values_indexed(&rm_f64, &rows, c, &mut ord_f64, KernelBackend::Auto)
            .unwrap();
    });
    assert_zero_alloc("sum_channel_values_contiguous", || {
        sum_channel_values_contiguous(&ord_f64, n_rows, c, 64, &mut node_sums, KernelBackend::Auto)
            .unwrap();
    });
    assert_zero_alloc("sum_channel_values_indexed", || {
        sum_channel_values_indexed(&rm_f64, &rows, c, 64, &mut node_sums, KernelBackend::Auto)
            .unwrap();
    });
    assert_zero_alloc(
        "build_channel_column_histogram_contiguous (DenseU8 + tiled)",
        || {
            build_channel_column_histogram_contiguous(
                col2,
                meta2,
                0..n_rows,
                &ord_f64,
                c,
                &node_sums,
                true,
                &mut out_sums,
                &mut out_counts,
                KernelBackend::Auto,
            )
            .unwrap();
        },
    );
    assert_zero_alloc("build_channel_column_histogram_indexed", || {
        build_channel_column_histogram_indexed(
            col2,
            meta2,
            &rows,
            true,
            &ord_f64,
            c,
            &node_sums,
            true,
            &mut out_sums2,
            &mut out_counts2,
            KernelBackend::Auto,
        )
        .unwrap();
    });
    assert_zero_alloc("merge & subtract channel histograms", || {
        merge_channel_histograms_in_place(
            &mut out_sums,
            &mut out_counts,
            &out_sums2,
            &out_counts2,
            64,
            c,
            KernelBackend::Auto,
        )
        .unwrap();
        let st = subtract_channel_histograms_in_place(
            &mut out_sums,
            &mut out_counts,
            &out_sums2,
            &out_counts2,
            64,
            c,
            KernelBackend::Auto,
        )
        .unwrap();
        assert_eq!(st, SubtractionStatus::Exact);
    });
    assert_zero_alloc("build_channel_bundle_histograms_contiguous", || {
        build_channel_bundle_histograms_contiguous(
            bundle0,
            0..n_rows,
            &ord_f64,
            c,
            &node_sums,
            lut0.as_slice(),
            None,
            &mut g_sums,
            &mut g_counts,
            KernelBackend::Auto,
        )
        .unwrap();
    });
    assert_zero_alloc("build_channel_bundle_subfeature_histogram_indexed", || {
        build_channel_bundle_subfeature_histogram_indexed(
            bundle0,
            0,
            &rows,
            true,
            &ord_f64,
            c,
            &node_sums,
            &mut out_sums,
            &mut out_counts,
            KernelBackend::Auto,
        )
        .unwrap();
    });
    assert_zero_alloc("decode_feature_rows_into (all 10 variants)", || {
        for f in [0usize, 1, 2, 3, 4, 5, 6, 9, 12, 15] {
            ds.decode_feature_rows_into(f, &rows, &mut decoded).unwrap();
        }
    });
    assert_zero_alloc("count_split_indices & partition_indices_into", || {
        let _ = count_split_indices(&rows, pcol2, dec, PartitionBackend::Auto).unwrap();
        let _ = partition_indices_into(
            &rows,
            pcol2,
            dec,
            &mut part_l,
            &mut part_r,
            PartitionBackend::Auto,
        )
        .unwrap();
        let _ = count_split_indices(&rows, pcol6, dec, PartitionBackend::Auto).unwrap();
        let _ = partition_indices_into(
            &rows,
            pcol6,
            dec,
            &mut part_l,
            &mut part_r,
            PartitionBackend::Auto,
        )
        .unwrap();
    });
    assert_zero_alloc(
        "accumulate_indexed_sums_f64 / split_stats / leaf_stats",
        || {
            let _ =
                accumulate_indexed_sums_f64(&rows, &vals, Some(&wts), KernelBackend::Auto).unwrap();
            let _ = accumulate_split_stats_f64(
                &rows,
                &vals,
                Some(&wts),
                pcol2,
                dec,
                KernelBackend::Auto,
            )
            .unwrap();
            accumulate_leaf_stats_by_id_f64(
                &leaf_ids,
                &vals,
                Some(&wts),
                19,
                &mut lc,
                &mut lw,
                &mut lwy,
                KernelBackend::Auto,
            )
            .unwrap();
        },
    );
}

#[test]
fn extensible_primitives_tier_a_oracle_and_zero_alloc() {
    run_oracle_a1_pack_and_gather();
    run_oracle_a2_sum_channel_values();
    run_oracle_a3_channel_column_histograms();
    run_oracle_a4_channel_bundle_histograms();
    run_oracle_a5_mfb_subtract_merge_cancellation();
    run_oracle_a6_column_views_and_decode();
    run_oracle_a7_standalone_partition();
    run_oracle_a8_sufficient_stats_and_adversarial_scales();
    run_zero_alloc_counting_allocator_gate();
}
