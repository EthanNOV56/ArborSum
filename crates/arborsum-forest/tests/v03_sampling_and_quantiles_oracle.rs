//! Independent oracle & property verification suite for Unified `v0.3` Wave C3b:
//! 1. `SparseKernelWeights::weighted_quantiles_{seq_,}into` vs exact rational / dense weighted
//!    order-statistic oracle (duplicate `y`, zero-weight entries, extreme weights `1e-50..1e13`
//!    and `1e-300..1e300`, floating-point row sums `1.0 ± 2e-16`, sorted & arbitrary `alphas`,
//!    fail-closed validation, `0`-ULP `seq == 1T == 4T == 14T`, `CountingAllocator == 0`).
//! 2. `SamplingStrategy::{Uniform, Clustered, Stratified}` + `paired_group_size` +
//!    `TreeGroupProvenance` property & invariant tests:
//!    - Zero cluster overlap across Honest $I_1$ / $I_2$ splits (atomic cluster sampling),
//!    - Exact stratified proportions across subsamples and Honest $I_1$ / $I_2$,
//!    - `paired_group_size` outer half-sample containment & provenance integrity,
//!    - Fail-closed validation on degenerate/mismatched clusters, strata, and group sizes,
//!    - `0`-ULP `1T == NT` determinism across Histogram & Exact RF/ET and Custom Forests.

use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::alloc::System;
use std::collections::{BTreeMap, BTreeSet};

use arborsum_core::{ArborError, RowBlockView, RowMajorView, ThreadPool, Xoshiro256PlusPlus};
use arborsum_forest::{
    ExtraTreesConfig, ExtraTreesRegressor, ForestFitOptions, HonestConfig, RandomForestConfig,
    RandomForestRegressor, SamplingStrategy, SparseKernelWeights, SplitStrategy, SubsampleSpec,
    TreeSamplePlan, TreeSampleSplit, WeightedQuantileWorkspace,
};

struct CountingAllocator;

static TRACKING: AtomicBool = AtomicBool::new(false);
static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static REALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);

// SAFETY: Delegates directly to `std::alloc::System` after updating lock-free atomic counters.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: Caller upholds the `GlobalAlloc::alloc` contract.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Caller upholds the `GlobalAlloc::dealloc` contract.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: Caller upholds the `GlobalAlloc::alloc_zeroed` contract.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            REALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: Caller upholds the `GlobalAlloc::realloc` contract.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

fn assert_zero_alloc<F: FnOnce() -> R, R>(label: &str, f: F) -> R {
    ALLOC_CALLS.store(0, Ordering::SeqCst);
    REALLOC_CALLS.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);
    let out = f();
    TRACKING.store(false, Ordering::SeqCst);
    let allocs = ALLOC_CALLS.load(Ordering::SeqCst);
    let reallocs = REALLOC_CALLS.load(Ordering::SeqCst);
    assert_eq!(
        (allocs, reallocs),
        (0, 0),
        "{label}: expected 0 heap allocations, got allocs={allocs}, reallocs={reallocs}"
    );
    out
}

fn assert_f64_bit_exact(label: &str, a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len(), "{label}: length mismatch");
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{label}: bit mismatch at index {i}: {x:?} vs {y:?}"
        );
    }
}

/// Independent exact rational weighted order-statistic oracle over integer numerators/denominators:
/// evaluates $Q(\alpha) = \min \{ v_k : \sum_{r=0}^k W_r \cdot D_\alpha \ge N_\alpha \cdot W_{\text{tot}} \}$
/// using exact `u128` cross-multiplication with ZERO floating-point rounding!
fn exact_rational_weighted_quantile(
    y: &[f64],
    int_weights: &[u128],
    alpha_num: u128,
    alpha_den: u128,
) -> f64 {
    let mut map: BTreeMap<u64, (f64, u128)> = BTreeMap::new();
    let mut total_w = 0u128;
    for (&yi, &wi) in y.iter().zip(int_weights.iter()) {
        if wi == 0 {
            continue;
        }
        let yc = if yi == 0.0 { 0.0 } else { yi };
        // Encode ordered total_cmp key for BTreeMap sorting.
        let bits = yc.to_bits();
        let key = if (bits >> 63) == 0 {
            bits ^ (1u64 << 63)
        } else {
            !bits
        };
        map.entry(key).and_modify(|e| e.1 += wi).or_insert((yc, wi));
        total_w += wi;
    }
    assert!(total_w > 0);
    let mut cum = 0u128;
    let mut last_val = 0.0_f64;
    for (_, (val, w)) in map {
        cum += w;
        last_val = val;
        if cum * alpha_den >= alpha_num * total_w {
            return val;
        }
    }
    last_val
}

/// Independent dense `f64` weighted quantile oracle (handles arbitrary scales including `1e-300..1e300`).
fn dense_f64_weighted_quantile_row(cols: &[u32], vals: &[f64], y: &[f64], alpha: f64) -> f64 {
    let mut max_w = 0.0_f64;
    for &w in vals {
        if w > max_w {
            max_w = w;
        }
    }
    let scale = if max_w > 1e150 || max_w < 1e-150 {
        1.0 / max_w
    } else {
        1.0
    };
    let mut items: Vec<(f64, f64)> = cols
        .iter()
        .zip(vals.iter())
        .filter(|&(_, &w)| w > 0.0)
        .map(|(&c, &w)| {
            let yi = y[c as usize];
            (if yi == 0.0 { 0.0 } else { yi }, w * scale)
        })
        .collect();
    items.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut collapsed: Vec<(f64, f64)> = Vec::new();
    for (v, w) in items {
        if let Some(last) = collapsed.last_mut()
            && last.0 == v
        {
            last.1 += w;
        } else {
            collapsed.push((v, w));
        }
    }
    let w_tot: f64 = collapsed.iter().map(|&(_, w)| w).sum();
    let target = alpha * w_tot;
    let mut cum = 0.0_f64;
    for &(v, w) in &collapsed {
        cum += w;
        if cum >= target {
            return v;
        }
    }
    collapsed.last().unwrap().0
}

fn run_weighted_quantiles_exact_rational_oracle_adversarial_and_zero_alloc() {
    // 1. Exact rational oracle with duplicate `y`, zero-weight entries, and unsorted/sorted alphas.
    let y = vec![10.0, 2.0, -0.0, 2.0, 5.0, 10.0, -3.5, 5.0];
    let int_rows: Vec<Vec<u128>> = vec![
        vec![0, 3, 2, 1, 0, 4, 0, 0], // duplicates at y=2 (3+1=4), y=10 (4), y=0 (2); sum=10
        vec![1, 0, 0, 1, 1, 0, 1, 0], // equal weights 1/4 each across {-3.5, 2, 5, 10}
        vec![0, 0, 0, 0, 0, 0, 5, 0], // single positive entry
        vec![1, 2, 3, 4, 5, 6, 7, 8], // all positive with duplicates; sum=36
    ];

    let mut indptr = vec![0usize];
    let mut indices = Vec::new();
    let mut values = Vec::new();
    for row in &int_rows {
        let sum: u128 = row.iter().sum();
        for (c, &w_int) in row.iter().enumerate() {
            // Deliberately retain explicit 0.0 entries in CSR to verify zero-weight handling!
            if w_int > 0 || c % 3 == 0 {
                indices.push(c as u32);
                values.push((w_int as f64) / (sum as f64));
            }
        }
        indptr.push(indices.len());
    }
    let kw =
        SparseKernelWeights::try_new(int_rows.len(), y.len(), indptr, indices, values).unwrap();

    // Exact dyadic rationals (`k / 16`) so `alpha` has 0 representation error in f64!
    let sorted_num_den: &[(u128, u128)] = &[(1, 16), (4, 16), (7, 16), (8, 16), (12, 16), (15, 16)];
    let sorted_alphas: Vec<f64> = sorted_num_den
        .iter()
        .map(|&(n, d)| (n as f64) / (d as f64))
        .collect();
    let unsorted_perm = [4usize, 0, 5, 2, 1, 3];
    let unsorted_alphas: Vec<f64> = unsorted_perm.iter().map(|&i| sorted_alphas[i]).collect();

    let mut out_sorted = vec![0.0_f64; int_rows.len() * sorted_alphas.len()];
    let mut out_unsorted = vec![0.0_f64; int_rows.len() * unsorted_alphas.len()];
    kw.weighted_quantiles_seq_into(&y, &sorted_alphas, &mut out_sorted)
        .unwrap();
    kw.weighted_quantiles_seq_into(&y, &unsorted_alphas, &mut out_unsorted)
        .unwrap();

    for (q, int_w) in int_rows.iter().enumerate() {
        for (ai, &(num, den)) in sorted_num_den.iter().enumerate() {
            let expected = exact_rational_weighted_quantile(&y, int_w, num, den);
            assert_eq!(
                out_sorted[q * sorted_alphas.len() + ai].to_bits(),
                expected.to_bits(),
                "rational oracle mismatch at row {q}, alpha={num}/{den}"
            );
        }
        for (pos, &orig_ai) in unsorted_perm.iter().enumerate() {
            assert_eq!(
                out_unsorted[q * unsorted_alphas.len() + pos].to_bits(),
                out_sorted[q * sorted_alphas.len() + orig_ai].to_bits(),
                "unsorted vs sorted alpha mismatch at row {q}, pos {pos}"
            );
        }
    }

    // 2. Floating-point row sums `1.0 - 2e-16`, `1.0`, `1.0 + 2e-16` right at boundary `alpha = 0.5`.
    {
        let y_b = vec![10.0, 20.0];
        let eps = 2.0e-16_f64;
        let kw_b = SparseKernelWeights::try_new(
            3,
            2,
            vec![0, 2, 4, 6],
            vec![0, 1, 0, 1, 0, 1],
            vec![0.5, 0.5 - eps, 0.5, 0.5, 0.5, 0.5 + eps],
        )
        .unwrap();
        let mut out_b = vec![0.0_f64; 3];
        kw_b.weighted_quantiles_seq_into(&y_b, &[0.5], &mut out_b)
            .unwrap();
        // Row 0: sum = 1 - 2e-16 -> 0.5 >= 0.5 * (1 - 2e-16) => 10.0
        assert_eq!(out_b[0], 10.0);
        // Row 1: sum = 1.0 -> 0.5 >= 0.5 => 10.0
        assert_eq!(out_b[1], 10.0);
        // Row 2: sum = 1 + 2e-16 -> 0.5 < 0.5 * (1 + 2e-16) => 20.0
        assert_eq!(out_b[2], 20.0);
    }

    // 3. Extreme weight scales (`1e-50`, `1e-9`, `1.0`, `1e8`, `1e13`, mixed `[1e-50, 1e13]`,
    //    and `1e-300..1e300` scaling guard).
    {
        let y_e = vec![-100.0, -10.0, 0.0, 10.0, 100.0];
        let scales = [1e-300_f64, 1e-50, 1e-9, 1.0, 1e8, 1e13, 1e300];
        let mut e_indptr = vec![0usize];
        let mut e_idx = Vec::new();
        let mut e_val = Vec::new();
        for &s in &scales {
            for c in 0..5u32 {
                e_idx.push(c);
                e_val.push(s * f64::from(c + 1));
            }
            e_indptr.push(e_idx.len());
        }
        // Mixed extreme row `[1e-50, 1e13, 1e-50, 1e13, 0.0]`.
        e_idx.extend_from_slice(&[0, 1, 2, 3, 4]);
        e_val.extend_from_slice(&[1e-50, 1e13, 1e-50, 1e13, 0.0]);
        e_indptr.push(e_idx.len());

        let kw_e =
            SparseKernelWeights::try_new(scales.len() + 1, 5, e_indptr, e_idx, e_val).unwrap();
        let alphas_e = [0.05, 0.25, 0.5, 0.75, 0.95];
        let mut out_e = vec![0.0_f64; kw_e.n_query_rows() * alphas_e.len()];
        kw_e.weighted_quantiles_seq_into(&y_e, &alphas_e, &mut out_e)
            .unwrap();

        for q in 0..kw_e.n_query_rows() {
            let (rc, rv) = kw_e.row(q).unwrap();
            for (ai, &a) in alphas_e.iter().enumerate() {
                let expected = dense_f64_weighted_quantile_row(rc, rv, &y_e, a);
                assert_eq!(
                    out_e[q * alphas_e.len() + ai].to_bits(),
                    expected.to_bits(),
                    "extreme weight mismatch at row {q}, alpha={a}"
                );
            }
        }
    }

    // 4. Fail-closed validation checks.
    assert!(matches!(
        kw.weighted_quantiles_seq_into(&y, &[], &mut []),
        Err(ArborError::InvalidConfig {
            field: "alphas",
            ..
        })
    ));
    for bad_a in [0.0, 1.0, -0.1, 1.1, f64::NAN, f64::INFINITY] {
        let mut o = vec![0.0_f64; kw.n_query_rows()];
        assert!(matches!(
            kw.weighted_quantiles_seq_into(&y, &[bad_a], &mut o),
            Err(ArborError::InvalidConfig {
                field: "alphas",
                ..
            })
        ));
    }
    let mut bad_y = y.clone();
    bad_y[2] = f64::NAN;
    let mut o_bad = vec![0.0_f64; kw.n_query_rows()];
    assert!(matches!(
        kw.weighted_quantiles_seq_into(&bad_y, &[0.5], &mut o_bad),
        Err(ArborError::InvalidFloat { .. })
    ));
    assert!(matches!(
        kw.weighted_quantiles_seq_into(&y[..3], &[0.5], &mut o_bad),
        Err(ArborError::ShapeMismatch { .. })
    ));
    assert!(matches!(
        kw.weighted_quantiles_seq_into(&y, &[0.5], &mut o_bad[..1]),
        Err(ArborError::ShapeMismatch { .. })
    ));
    let kw_zero_row =
        SparseKernelWeights::try_new(1, 2, vec![0, 2], vec![0, 1], vec![0.0, 0.0]).unwrap();
    assert!(matches!(
        kw_zero_row.weighted_quantiles_seq_into(&[1.0, 2.0], &[0.5], &mut [0.0]),
        Err(ArborError::InvalidData { .. })
    ));

    // 5. Real forest `SparseKernelWeights`: `0`-ULP `seq == 1T == 4T == 14T` + `CountingAllocator == 0`!
    let n_train = 400usize;
    let n_query = 256usize;
    let n_cols = 4usize;
    let mut rng = Xoshiro256PlusPlus::from_seed(3100);
    let mut x_tr = vec![0.0_f64; n_train * n_cols];
    let mut y_tr = vec![0.0_f64; n_train];
    let mut x_q = vec![0.0_f64; n_query * n_cols];
    for r in 0..n_train {
        for c in 0..n_cols {
            x_tr[r * n_cols + c] = rng.next_f64() * 2.0 - 1.0;
        }
        let (eps, _) = rng.next_normal_pair();
        y_tr[r] = 4.0 * x_tr[r * n_cols] - 2.0 * x_tr[r * n_cols + 1] + 0.5 * eps;
    }
    for v in &mut x_q {
        *v = rng.next_f64() * 2.0 - 1.0;
    }

    let v_tr = RowMajorView::try_new(&x_tr, n_train, n_cols).unwrap();
    let v_q = RowMajorView::try_new(&x_q, n_query, n_cols).unwrap();
    let rf = RandomForestRegressor::new(
        RandomForestConfig::default()
            .with_n_trees(24)
            .with_max_depth(5)
            .with_min_samples_leaf(4)
            .with_honesty(HonestConfig::new(0.5))
            .with_leaf_membership(true)
            .with_threads(4)
            .with_seed(3101),
    )
    .unwrap()
    .fit_row_major_f64(v_tr, &y_tr)
    .unwrap();

    let kw_forest = rf.kernel_weights_block(RowBlockView::from(v_q)).unwrap();
    assert!(kw_forest.nnz() >= 4_096, "ensure parallel branch triggers");

    let alphas_q = [0.9, 0.1, 0.5, 0.25, 0.75];
    let mut out_seq = vec![0.0_f64; n_query * alphas_q.len()];
    let mut out_1t = vec![0.0_f64; n_query * alphas_q.len()];
    let mut out_4t = vec![0.0_f64; n_query * alphas_q.len()];
    let mut out_14t = vec![0.0_f64; n_query * alphas_q.len()];

    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(4).unwrap();
    let pool14 = ThreadPool::new(14).unwrap();
    // Warm up thread pools so OS worker thread startup TLS allocations finish before tracking.
    pool4.broadcast(|_, _| {});
    pool14.broadcast(|_, _| {});

    assert_zero_alloc("weighted_quantiles_seq_into", || {
        kw_forest
            .weighted_quantiles_seq_into(&y_tr, &alphas_q, &mut out_seq)
            .unwrap();
    });
    assert_zero_alloc("weighted_quantiles_into 1T", || {
        kw_forest
            .weighted_quantiles_into(&y_tr, &alphas_q, &mut out_1t, &pool1)
            .unwrap();
    });
    assert_zero_alloc("weighted_quantiles_into 4T", || {
        kw_forest
            .weighted_quantiles_into(&y_tr, &alphas_q, &mut out_4t, &pool4)
            .unwrap();
    });
    assert_zero_alloc("weighted_quantiles_into 14T", || {
        kw_forest
            .weighted_quantiles_into(&y_tr, &alphas_q, &mut out_14t, &pool14)
            .unwrap();
    });

    assert_f64_bit_exact("weighted_quantiles seq vs 1T", &out_seq, &out_1t);
    assert_f64_bit_exact("weighted_quantiles seq vs 4T", &out_seq, &out_4t);
    assert_f64_bit_exact("weighted_quantiles seq vs 14T", &out_seq, &out_14t);

    // Cross-check every query row against independent dense oracle.
    for q in 0..n_query {
        let (rc, rv) = kw_forest.row(q).unwrap();
        for (ai, &a) in alphas_q.iter().enumerate() {
            let expected = dense_f64_weighted_quantile_row(rc, rv, &y_tr, a);
            assert_eq!(
                out_seq[q * alphas_q.len() + ai].to_bits(),
                expected.to_bits(),
                "forest weighted quantile mismatch at q={q}, alpha={a}"
            );
        }
    }

    // Also test `WeightedQuantileWorkspace` on a wide CSR row (`> 1024` nnz) with `CountingAllocator == 0`!
    let wide_n = 1_500usize;
    let wide_q = 8usize;
    let wide_y: Vec<f64> = (0..wide_n).map(|i| ((i * 37) % 101) as f64).collect();
    let mut w_indptr = vec![0usize];
    let mut w_idx = Vec::with_capacity(wide_q * wide_n);
    let mut w_val = Vec::with_capacity(wide_q * wide_n);
    for q in 0..wide_q {
        for c in 0..wide_n {
            w_idx.push(c as u32);
            w_val.push(((c + q + 1) as f64) / (wide_n as f64));
        }
        w_indptr.push(w_idx.len());
    }
    let kw_wide = SparseKernelWeights::try_new(wide_q, wide_n, w_indptr, w_idx, w_val).unwrap();
    let mut ws = WeightedQuantileWorkspace::try_new(kw_wide.max_row_nnz(), 4).unwrap();
    let mut w_out_seq = vec![0.0_f64; wide_q * 3];
    let mut w_out_4t = vec![0.0_f64; wide_q * 3];
    assert_zero_alloc("WeightedQuantileWorkspace seq wide", || {
        kw_wide
            .weighted_quantiles_seq_into_with_workspace(
                &wide_y,
                &[0.1, 0.5, 0.9],
                &mut w_out_seq,
                &mut ws,
            )
            .unwrap();
    });
    assert_zero_alloc("WeightedQuantileWorkspace 4T wide", || {
        kw_wide
            .weighted_quantiles_into_with_workspace(
                &wide_y,
                &[0.1, 0.5, 0.9],
                &mut w_out_4t,
                &mut ws,
                &pool4,
            )
            .unwrap();
    });
    assert_f64_bit_exact("wide workspace seq vs 4T", &w_out_seq, &w_out_4t);
}

fn run_clustered_stratified_and_paired_half_sample_invariants_and_determinism() {
    // 1. Clustered + Honest + Paired Half-Sample:
    //    Unbalanced cluster sizes (sizes 2..7 across 24 arbitrary non-contiguous cluster IDs).
    let mut cluster_ids = Vec::new();
    let mut cluster_sizes = BTreeMap::new();
    for c in 0u32..24 {
        let cid = 100 + c * 7;
        let sz = 2 + (c as usize % 6);
        cluster_sizes.insert(cid, sz);
        for _ in 0..sz {
            cluster_ids.push(cid);
        }
    }
    let n_rows = cluster_ids.len();
    let strategy_clustered = SamplingStrategy::Clustered {
        cluster_ids: cluster_ids.clone(),
    };

    for &(bootstrap, paired) in &[
        (false, None),
        (true, None),
        (false, Some(2)),
        (true, Some(4)),
    ] {
        let plan = TreeSamplePlan::generate(
            n_rows,
            16,
            bootstrap,
            None,
            Some(HonestConfig::new(0.5)),
            &strategy_clustered,
            paired,
            4242,
        )
        .unwrap();

        let splits = plan.as_sample_splits();
        assert_eq!(splits.len(), 16);

        if let Some(g) = paired {
            let prov = plan
                .group_provenance()
                .expect("paired_group_size must produce TreeGroupProvenance");
            assert_eq!(prov.n_trees(), 16);
            assert_eq!(prov.paired_group_size(), g);
            assert_eq!(prov.n_groups(), 16 / g);
            for t in 0..16 {
                assert_eq!(prov.tree_group_id(t).unwrap(), (t / g) as u32);
            }
            for gid in 0..(16 / g) {
                assert_eq!(prov.group_trees(gid).unwrap(), (gid * g)..((gid + 1) * g));
                let hs = prov.group_half_sample(gid).unwrap();
                // Outer half-sample must be strictly ascending & cluster-atomic!
                assert!(hs.windows(2).all(|w| w[0] < w[1]));
                let mut hs_counts: BTreeMap<u32, usize> = BTreeMap::new();
                for &r in hs {
                    *hs_counts.entry(cluster_ids[r as usize]).or_default() += 1;
                }
                assert_eq!(
                    hs_counts.len(),
                    12,
                    "outer half-sample must have floor(24/2)=12 clusters"
                );
                for (&cid, &cnt) in &hs_counts {
                    assert_eq!(
                        cnt, cluster_sizes[&cid],
                        "outer half-sample broke cluster atomicity"
                    );
                }
            }
        } else {
            assert!(plan.group_provenance().is_none());
        }

        for (t, split) in splits.iter().enumerate() {
            let TreeSampleSplit::Honest {
                structure_rows,
                estimation_rows,
            } = *split
            else {
                panic!("expected Honest split");
            };
            assert!(!structure_rows.is_empty() && !estimation_rows.is_empty());

            // ZERO CLUSTER LEAKAGE across Honest I_1 / I_2!
            let mut c1_counts: BTreeMap<u32, usize> = BTreeMap::new();
            let mut c2_counts: BTreeMap<u32, usize> = BTreeMap::new();
            for &r in structure_rows {
                *c1_counts.entry(cluster_ids[r as usize]).or_default() += 1;
            }
            for &r in estimation_rows {
                *c2_counts.entry(cluster_ids[r as usize]).or_default() += 1;
            }
            for cid in c1_counts.keys() {
                assert!(
                    !c2_counts.contains_key(cid),
                    "CLUSTER LEAKAGE in tree {t}: cluster {cid} appeared in both I_1 and I_2!"
                );
            }
            // Cluster atomicity: every included cluster's row count is an exact multiple of cluster size!
            for (&cid, &cnt) in &c1_counts {
                assert_eq!(
                    cnt % cluster_sizes[&cid],
                    0,
                    "cluster {cid} partially included in I_1 of tree {t}"
                );
            }
            for (&cid, &cnt) in &c2_counts {
                assert_eq!(
                    cnt % cluster_sizes[&cid],
                    0,
                    "cluster {cid} partially included in I_2 of tree {t}"
                );
            }
            // Paired outer half-sample containment: I_1 U I_2 subset of H_g!
            if let Some(prov) = plan.group_provenance() {
                let hs: BTreeSet<u32> = prov
                    .tree_outer_half_sample(t)
                    .unwrap()
                    .iter()
                    .copied()
                    .collect();
                for &r in structure_rows.iter().chain(estimation_rows.iter()) {
                    assert!(
                        hs.contains(&r),
                        "tree {t} row {r} escaped its paired outer half-sample!"
                    );
                }
            }
        }
    }

    // 2. Stratified sampling: exact proportions across unbalanced strata (10% / 30% / 60%)
    //    both standalone and combined with HonestConfig + paired_group_size.
    let mut strata = Vec::with_capacity(200);
    strata.extend(std::iter::repeat_n(10u32, 20)); // 10%
    strata.extend(std::iter::repeat_n(20u32, 60)); // 30%
    strata.extend(std::iter::repeat_n(30u32, 120)); // 60%
    let strategy_stratified = SamplingStrategy::Stratified {
        strata: strata.clone(),
    };

    let plan_strat = TreeSamplePlan::generate(
        200,
        12,
        false,
        Some(SubsampleSpec::Fraction(0.5)),
        Some(HonestConfig::new(0.5)),
        &strategy_stratified,
        Some(3),
        5151,
    )
    .unwrap();
    let prov_strat = plan_strat.group_provenance().unwrap();
    assert_eq!(prov_strat.n_groups(), 4);

    for (t, split) in plan_strat.as_sample_splits().iter().enumerate() {
        let TreeSampleSplit::Honest {
            structure_rows,
            estimation_rows,
        } = *split
        else {
            panic!("expected Honest split");
        };
        let hs: BTreeSet<u32> = prov_strat
            .tree_outer_half_sample(t)
            .unwrap()
            .iter()
            .copied()
            .collect();
        assert_eq!(hs.len(), 100);
        assert_eq!(structure_rows.len(), 50);
        assert_eq!(estimation_rows.len(), 50);

        let count_strata = |rows: &[u32]| -> (usize, usize, usize) {
            let mut c0 = 0;
            let mut c1 = 0;
            let mut c2 = 0;
            for &r in rows {
                assert!(
                    hs.contains(&r),
                    "stratified row {r} escaped outer half-sample"
                );
                match strata[r as usize] {
                    10 => c0 += 1,
                    20 => c1 += 1,
                    30 => c2 += 1,
                    _ => unreachable!(),
                }
            }
            (c0, c1, c2)
        };
        // Exact 10% / 30% / 60% proportions in BOTH I_1 (5, 15, 30) and I_2 (5, 15, 30)!
        assert_eq!(count_strata(structure_rows), (5, 15, 30));
        assert_eq!(count_strata(estimation_rows), (5, 15, 30));
    }

    // 3. End-to-end RF & ExtraTrees (`Histogram` & `Exact`): provenance, leaf membership
    //    containment inside outer half-samples, OOB without bootstrap under paired_group_size,
    //    and `0`-ULP `1T == 4T` determinism!
    let n_cols = 4usize;
    let mut rng = Xoshiro256PlusPlus::from_seed(5252);
    let mut x = vec![0.0_f64; n_rows * n_cols];
    let mut y = vec![0.0_f64; n_rows];
    for r in 0..n_rows {
        for c in 0..n_cols {
            x[r * n_cols + c] = rng.next_f64() * 2.0 - 1.0;
        }
        y[r] = 2.0 * x[r * n_cols] - 1.5 * x[r * n_cols + 1] + 0.1 * (cluster_ids[r] as f64);
    }
    let view = RowMajorView::try_new(&x, n_rows, n_cols).unwrap();
    let opts_clustered = ForestFitOptions::new().with_sampling_strategy(&strategy_clustered);

    for &strat in &[SplitStrategy::Histogram, SplitStrategy::Exact] {
        let rf_cfg = RandomForestConfig::default()
            .with_n_trees(12)
            .with_split_strategy(strat)
            .with_max_depth(4)
            .with_min_samples_leaf(2)
            .with_bootstrap(false)
            .with_oob_score(true)
            .with_honesty(HonestConfig::new(0.5))
            .with_paired_group_size(3)
            .with_leaf_membership(true)
            .with_seed(6001);

        let m1 = RandomForestRegressor::new(rf_cfg.with_threads(1))
            .unwrap()
            .fit_block_f64(RowBlockView::from(view), &y, opts_clustered)
            .unwrap();
        let m4 = RandomForestRegressor::new(rf_cfg.with_threads(4))
            .unwrap()
            .fit_block_f64(RowBlockView::from(view), &y, opts_clustered)
            .unwrap();

        assert_f64_bit_exact(
            &format!("RF {strat:?} clustered+paired preds 1T vs 4T"),
            &m1.predict_row_major_f64(view).unwrap(),
            &m4.predict_row_major_f64(view).unwrap(),
        );
        assert_eq!(m1.leaf_membership(), m4.leaf_membership());
        assert_eq!(m1.group_provenance(), m4.group_provenance());
        assert!(m1.oob_score().unwrap().is_finite());
        assert_eq!(
            m1.oob_score().unwrap().to_bits(),
            m4.oob_score().unwrap().to_bits()
        );

        // Verify EVERY training row in `ForestLeafMembership` for tree `t` belongs to
        // `group_provenance.tree_outer_half_sample(t)`!
        let mem = m1.leaf_membership().unwrap();
        let prov = m1.group_provenance().unwrap();
        assert_eq!(prov.n_groups(), 4);
        for t in 0..12 {
            let hs: BTreeSet<u32> = prov
                .tree_outer_half_sample(t)
                .unwrap()
                .iter()
                .copied()
                .collect();
            let n_leaves = mem.num_leaves_in_tree(t).unwrap();
            for lid in 0..n_leaves as u32 {
                let (rows, _) = mem.leaf_members(t, lid).unwrap();
                for &r in rows {
                    assert!(
                        hs.contains(&r),
                        "RF {strat:?} tree {t} leaf {lid} row {r} escaped outer half-sample!"
                    );
                }
            }
        }

        // Same end-to-end check on ExtraTrees (`Histogram` & `Exact`).
        let et_cfg = ExtraTreesConfig::default()
            .with_n_trees(8)
            .with_split_strategy(strat)
            .with_max_depth(4)
            .with_min_samples_leaf(2)
            .with_bootstrap(false)
            .with_oob_score(true)
            .with_honesty(HonestConfig::new(0.5))
            .with_paired_group_size(2)
            .with_leaf_membership(true)
            .with_seed(6002);
        let et1 = ExtraTreesRegressor::new(et_cfg.with_threads(1))
            .unwrap()
            .fit_block_f64(RowBlockView::from(view), &y, opts_clustered)
            .unwrap();
        let et4 = ExtraTreesRegressor::new(et_cfg.with_threads(4))
            .unwrap()
            .fit_block_f64(RowBlockView::from(view), &y, opts_clustered)
            .unwrap();
        assert_f64_bit_exact(
            &format!("ET {strat:?} clustered+paired preds 1T vs 4T"),
            &et1.predict_row_major_f64(view).unwrap(),
            &et4.predict_row_major_f64(view).unwrap(),
        );
        assert_eq!(et1.group_provenance(), et4.group_provenance());
    }

    // 4. Fail-closed validation checks for `paired_group_size` & degenerate `SamplingStrategy`.
    assert!(matches!(
        RandomForestConfig::default()
            .with_n_trees(10)
            .with_paired_group_size(1)
            .validate(),
        Err(ArborError::InvalidConfig {
            field: "paired_group_size",
            ..
        })
    ));
    assert!(matches!(
        RandomForestConfig::default()
            .with_n_trees(10)
            .with_paired_group_size(3)
            .validate(),
        Err(ArborError::InvalidConfig {
            field: "paired_group_size",
            ..
        })
    ));
    // Shape mismatch on cluster_ids / strata.
    assert!(matches!(
        TreeSamplePlan::generate(
            10,
            4,
            false,
            None,
            None,
            &SamplingStrategy::Clustered {
                cluster_ids: vec![0, 1, 2],
            },
            None,
            1,
        ),
        Err(ArborError::ShapeMismatch { .. })
    ));
    assert!(matches!(
        TreeSamplePlan::generate(
            10,
            4,
            false,
            None,
            None,
            &SamplingStrategy::Stratified {
                strata: vec![0, 1, 2],
            },
            None,
            1,
        ),
        Err(ArborError::ShapeMismatch { .. })
    ));
    // Degenerate single cluster / single stratum rejected fail-closed.
    assert!(matches!(
        TreeSamplePlan::generate(
            10,
            4,
            false,
            None,
            None,
            &SamplingStrategy::Clustered {
                cluster_ids: vec![7; 10],
            },
            None,
            1,
        ),
        Err(ArborError::InvalidData { .. })
    ));
    assert!(matches!(
        TreeSamplePlan::generate(
            10,
            4,
            false,
            None,
            None,
            &SamplingStrategy::Stratified {
                strata: vec![3; 10],
            },
            None,
            1,
        ),
        Err(ArborError::InvalidData { .. })
    ));
    // Too few clusters for paired + honest (only 2 clusters -> half-sample has 1 cluster -> cannot split I_1/I_2).
    assert!(matches!(
        TreeSamplePlan::generate(
            10,
            4,
            false,
            None,
            Some(HonestConfig::new(0.5)),
            &SamplingStrategy::Clustered {
                cluster_ids: vec![0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
            },
            Some(2),
            1,
        ),
        Err(ArborError::InvalidData { .. })
    ));
    // Singleton stratum rejected when paired/honest requires >= 2 rows per stratum.
    assert!(matches!(
        TreeSamplePlan::generate(
            10,
            4,
            false,
            None,
            Some(HonestConfig::new(0.5)),
            &SamplingStrategy::Stratified {
                strata: vec![0, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            },
            None,
            1,
        ),
        Err(ArborError::InvalidData { .. })
    ));
}

#[test]
fn v03_sampling_and_quantiles_oracle_suite() {
    run_weighted_quantiles_exact_rational_oracle_adversarial_and_zero_alloc();
    run_clustered_stratified_and_paired_half_sample_invariants_and_determinism();
}
