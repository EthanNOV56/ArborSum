//! Independent brute-force scalar oracle, `0`-ULP `1T == NT` determinism suite, and zero-allocation
//! torture tests for Exact CART & 1-tree Exact Random Forest parallel split evaluation (`#22` & `E5`).
//!
//! Coverage:
//! 1. **Direct P0 `#22` Reproduction (`p < T` and `T > 64`):**
//!    - `p = 8` with `T in [1, 2, 4, 6, 8, 9, 14, 16, 72]` and `p in 1..=4` with `T = 8`, plus
//!      mixed constant / all-`NaN` columns shrinking `n_non_trivial_features < p < T`.
//!    - `T = 72 > 64` on `p = 76` (`CartClassifier`, `K = 4`, `EntropyLn`) and `p = 72`
//!      (`CartRegressor`) where optimal root and descendant splits reside on features `>= 64` and
//!      `< 64`, exercising worker slots `64..72` and level-to-level work-proportional active-thread
//!      tapering (`72 -> ... -> 2 -> 1`) without stale ancestor split corruption.
//!    - Covers multi-depth `CartRegressor`, `CartClassifier` (`Gini`, `Entropy`, `EntropyLn`,
//!      binary & multiclass `K = 4`), and 1-tree Exact `RandomForestRegressor` /
//!      `RandomForestClassifier` (`bootstrap = true`, `oob_score = true`, `HonestConfig`,
//!      `MaxFeatures::All` & `MaxFeatures::Sqrt`).
//! 2. **Independent Brute-Force Scalar Recursive CART Oracle (`AGENTS.md` §4):**
//!    - Pure first-principles `f64` recursive CART oracle with zero shared pruning, tie-group,
//!      radix-sort, or division-free fast-filter helpers; verified across `RowMajorF32`,
//!      `RowMajorF64`, strided `ColMajorF64`, and `CsrF64` at `T in [1, 2, 4, 9, 14, 16, 72]`.
//! 3. **Mandatory Adversarial Numerical Vectors (`AGENTS.md` §4):**
//!    - Target & sample-weight scales `1e-50`, `1e-9`, `1.0`, `1e8`, `1e13`, positive IEEE-754
//!      subnormals (`~5e-162`), `±0.0` canonicalization, `2^40`-scale cancellation vectors,
//!      heavy `NaN` missingness + pure missing-isolation cuts, mixed numerical + categorical
//!      columns, and `±inf` fail-closed rejection across `1T` and `14T`.
//! 4. **Zero-Allocation `CountingAllocator == 0` & Cross-Pool Reuse Torture:**
//!    - Repeated `ExactForestWorkspace::build_trees_zero_alloc` calls cycling across
//!      `72T -> 14T -> 9T -> 4T -> 1T -> 16T -> 72T -> 1T` on the same workspace with strictly
//!      `0` heap allocations (`alloc == 0, realloc == 0`) and zero stale-slot leakage.

use core::alloc::{GlobalAlloc, Layout};
use core::cmp::Ordering as CmpOrdering;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::alloc::System;
use std::sync::RwLock;

use arborsum_core::{
    ArborError, ColMajorView, CsrView, FeatureKind, FloatSlice, RowBlockView, RowMajorView,
    ThreadPool, TreeEnsemble, Xoshiro256PlusPlus, canonicalize_f64, safe_upper_bound_midpoint,
};
use arborsum_forest::{
    CartClassifier, CartConfig, CartRegressor, ClassificationCriterion, ExactForestWorkspace,
    ForestFitOptions, HonestConfig, MaxFeatures, RandomForestClassifier, RandomForestConfig,
    RandomForestRegressor, SplitStrategy,
};

struct CountingAllocator;

static TRACKING: AtomicBool = AtomicBool::new(false);
static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static REALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);

/// Serializes the `CountingAllocator` zero-alloc test against sibling parallel `#[test]` threads
/// so background test threads cannot perturb global allocation counters while `TRACKING` is active.
static ALLOC_TEST_GATE: RwLock<()> = RwLock::new(());

// SAFETY: Every method forwards identical arguments directly to `std::alloc::System` after
// updating lock-free atomic counters.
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

fn assert_zero_alloc<F: FnOnce() -> R, R>(label: &str, f: F) -> R {
    ALLOC_CALLS.store(0, Ordering::SeqCst);
    REALLOC_CALLS.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);
    let res = f();
    TRACKING.store(false, Ordering::SeqCst);
    let allocs = ALLOC_CALLS.load(Ordering::SeqCst);
    let reallocs = REALLOC_CALLS.load(Ordering::SeqCst);
    assert_eq!(
        (allocs, reallocs),
        (0, 0),
        "{label}: expected 0 heap allocations, observed alloc={allocs}, realloc={reallocs}"
    );
    res
}

fn assert_f64_slice_zero_ulp(label: &str, expected: &[f64], actual: &[f64]) {
    assert_eq!(
        expected.len(),
        actual.len(),
        "{label}: length mismatch ({} vs {})",
        expected.len(),
        actual.len()
    );
    for (i, (&e, &a)) in expected.iter().zip(actual.iter()).enumerate() {
        if e.is_nan() && a.is_nan() {
            continue;
        }
        assert_eq!(
            e.to_bits(),
            a.to_bits(),
            "{label}: 0-ULP mismatch at index {i}: expected {e:e} ({:#018x}), got {a:e} ({:#018x})",
            e.to_bits(),
            a.to_bits()
        );
    }
}

fn assert_ensemble_zero_ulp(label: &str, expected: &TreeEnsemble, actual: &TreeEnsemble) {
    assert_eq!(
        expected.n_features(),
        actual.n_features(),
        "{label}: n_features"
    );
    assert_eq!(
        expected.num_trees(),
        actual.num_trees(),
        "{label}: num_trees"
    );
    assert_f64_slice_zero_ulp(
        &format!("{label}::base_scores"),
        expected.base_scores(),
        actual.base_scores(),
    );
    for (t, (et, at)) in expected
        .trees()
        .iter()
        .zip(actual.trees().iter())
        .enumerate()
    {
        assert_eq!(
            et.num_nodes(),
            at.num_nodes(),
            "{label} tree {t}: num_nodes ({} vs {})",
            et.num_nodes(),
            at.num_nodes()
        );
        assert_eq!(
            et.num_leaves(),
            at.num_leaves(),
            "{label} tree {t}: num_leaves ({} vs {})",
            et.num_leaves(),
            at.num_leaves()
        );
        assert_eq!(
            et.max_depth(),
            at.max_depth(),
            "{label} tree {t}: max_depth ({} vs {})",
            et.max_depth(),
            at.max_depth()
        );
        assert_eq!(
            et.cat_bitsets(),
            at.cat_bitsets(),
            "{label} tree {t}: cat_bitsets"
        );
        for (nid, (en, an)) in et.nodes().iter().zip(at.nodes().iter()).enumerate() {
            assert_eq!(en.is_leaf(), an.is_leaf(), "{label} t={t} n={nid}: is_leaf");
            assert_eq!(en.feature, an.feature, "{label} t={t} n={nid}: feature");
            assert_eq!(
                en.threshold_or_value.to_bits(),
                an.threshold_or_value.to_bits(),
                "{label} t={t} n={nid}: threshold_or_value ({} vs {})",
                en.threshold_or_value,
                an.threshold_or_value
            );
            assert_eq!(
                en.left_child, an.left_child,
                "{label} t={t} n={nid}: left_child"
            );
            assert_eq!(
                en.right_child_or_leaf_id, an.right_child_or_leaf_id,
                "{label} t={t} n={nid}: right_child_or_leaf_id"
            );
            assert_eq!(en.flags, an.flags, "{label} t={t} n={nid}: flags");
            assert_eq!(en.reserved, an.reserved, "{label} t={t} n={nid}: reserved");
            assert_eq!(
                en.cat_bitset_offset, an.cat_bitset_offset,
                "{label} t={t} n={nid}: cat_bitset_offset"
            );
            assert_eq!(
                en.cat_bitset_words, an.cat_bitset_words,
                "{label} t={t} n={nid}: cat_bitset_words"
            );
            assert_eq!(en.depth, an.depth, "{label} t={t} n={nid}: depth");
        }
        let es = et.stats().expect("expected stats");
        let as_ = at.stats().expect("actual stats");
        assert_eq!(es.len(), as_.len(), "{label} t={t}: stats len");
        for (nid, (est, ast)) in es.iter().zip(as_.iter()).enumerate() {
            assert_eq!(
                est.sum_hess.to_bits(),
                ast.sum_hess.to_bits(),
                "{label} t={t} n={nid}: sum_hess"
            );
            assert_eq!(
                est.base_value.to_bits(),
                ast.base_value.to_bits(),
                "{label} t={t} n={nid}: base_value"
            );
            assert_eq!(
                est.split_gain.to_bits(),
                ast.split_gain.to_bits(),
                "{label} t={t} n={nid}: split_gain"
            );
            assert_eq!(
                est.sample_count, ast.sample_count,
                "{label} t={t} n={nid}: sample_count"
            );
            assert_eq!(est.parent, ast.parent, "{label} t={t} n={nid}: parent");
        }
    }
}

// ============================================================================
// Independent First-Principles Recursive Brute-Force Scalar CART Oracle
// ============================================================================

#[derive(Clone, Debug)]
enum BruteNode {
    Leaf {
        pred: Vec<f64>,
        sample_count: u32,
    },
    Split {
        feature: u32,
        threshold: f64,
        default_left: bool,
        sample_count: u32,
        left: Box<BruteNode>,
        right: Box<BruteNode>,
    },
}

impl BruteNode {
    fn predict_row(&self, row: &[f64]) -> &[f64] {
        match self {
            Self::Leaf { pred, .. } => pred.as_slice(),
            Self::Split {
                feature,
                threshold,
                default_left,
                left,
                right,
                ..
            } => {
                let v = row[*feature as usize];
                let go_left = if v.is_nan() {
                    *default_left
                } else {
                    v <= *threshold
                };
                if go_left {
                    left.predict_row(row)
                } else {
                    right.predict_row(row)
                }
            }
        }
    }

    fn num_leaves(&self) -> usize {
        match self {
            Self::Leaf { .. } => 1,
            Self::Split { left, right, .. } => left.num_leaves() + right.num_leaves(),
        }
    }
}

#[derive(Clone, Copy)]
enum BruteTask {
    Regression,
    Classification {
        criterion: ClassificationCriterion,
        num_classes: usize,
    },
}

fn brute_impurity(rows: &[usize], y: &[f64], w: &[f64], task: BruteTask) -> (f64, f64) {
    let w_sum: f64 = rows.iter().map(|&r| w[r]).sum();
    if w_sum <= 0.0 {
        return (0.0, 0.0);
    }
    match task {
        BruteTask::Regression => {
            let mean = rows.iter().map(|&r| w[r] * y[r]).sum::<f64>() / w_sum;
            let var = rows
                .iter()
                .map(|&r| {
                    let d = y[r] - mean;
                    w[r] * d * d
                })
                .sum::<f64>()
                / w_sum;
            (w_sum, var)
        }
        BruteTask::Classification {
            criterion,
            num_classes,
        } => {
            let mut cw = vec![0.0_f64; num_classes];
            for &r in rows {
                cw[y[r] as usize] += w[r];
            }
            let imp = match criterion {
                ClassificationCriterion::Gini => {
                    1.0 - cw
                        .iter()
                        .map(|&wc| {
                            let p = wc / w_sum;
                            p * p
                        })
                        .sum::<f64>()
                }
                ClassificationCriterion::Entropy => cw
                    .iter()
                    .filter(|&&wc| wc > 0.0)
                    .map(|&wc| {
                        let p = wc / w_sum;
                        -p * p.log2()
                    })
                    .sum::<f64>(),
                ClassificationCriterion::EntropyLn => cw
                    .iter()
                    .filter(|&&wc| wc > 0.0)
                    .map(|&wc| {
                        let p = wc / w_sum;
                        -p * p.ln()
                    })
                    .sum::<f64>(),
            };
            (w_sum, imp)
        }
    }
}

fn brute_leaf_pred(rows: &[usize], y: &[f64], w: &[f64], task: BruteTask) -> Vec<f64> {
    let w_sum: f64 = rows.iter().map(|&r| w[r]).sum();
    match task {
        BruteTask::Regression => {
            let mean = rows.iter().map(|&r| w[r] * y[r]).sum::<f64>() / w_sum;
            vec![canonicalize_f64(mean)]
        }
        BruteTask::Classification { num_classes, .. } => {
            let mut cw = vec![0.0_f64; num_classes];
            for &r in rows {
                cw[y[r] as usize] += w[r];
            }
            cw.into_iter()
                .map(|wc| canonicalize_f64((wc / w_sum).clamp(0.0, 1.0)))
                .collect()
        }
    }
}

struct BruteCandidate {
    feature: u32,
    threshold: f64,
    default_left: bool,
    gain: f64,
    left_rows: Vec<usize>,
    right_rows: Vec<usize>,
}

#[allow(clippy::too_many_arguments)]
fn brute_build_cart(
    rows: &[usize],
    x: &[f64],
    n_cols: usize,
    y: &[f64],
    w: &[f64],
    root_w: f64,
    depth: u32,
    max_depth: u32,
    min_samples_split: usize,
    min_samples_leaf: usize,
    gain_floor: f64,
    task: BruteTask,
) -> BruteNode {
    let sample_count = rows.len() as u32;
    let (w_p, imp_p) = brute_impurity(rows, y, w, task);
    let pure = match task {
        BruteTask::Regression => false,
        BruteTask::Classification { num_classes, .. } => {
            let mut active_c = 0usize;
            for c in 0..num_classes {
                if rows.iter().any(|&r| (y[r] as usize) == c && w[r] > 0.0) {
                    active_c += 1;
                }
            }
            active_c < 2
        }
    };

    if depth >= max_depth
        || rows.len() < min_samples_split
        || rows.len() < min_samples_leaf * 2
        || w_p <= 0.0
        || pure
    {
        return BruteNode::Leaf {
            pred: brute_leaf_pred(rows, y, w, task),
            sample_count,
        };
    }

    let mut best: Option<BruteCandidate> = None;

    for feat in 0..n_cols {
        let mut fin_vals: Vec<f64> = rows
            .iter()
            .map(|&r| canonicalize_f64(x[r * n_cols + feat]))
            .filter(|v| !v.is_nan())
            .collect();
        let has_nan = fin_vals.len() < rows.len();
        fin_vals.sort_by(f64::total_cmp);
        fin_vals.dedup();

        let mut candidates: Vec<(f64, Option<bool>)> = Vec::new();
        for pair in fin_vals.windows(2) {
            let thr = safe_upper_bound_midpoint(pair[0], pair[1]);
            if has_nan {
                candidates.push((thr, Some(false)));
                candidates.push((thr, Some(true)));
            } else {
                candidates.push((thr, None));
            }
        }
        if has_nan && !fin_vals.is_empty() {
            candidates.push((f64::INFINITY, Some(false)));
        }

        for (thr, miss_dir) in candidates {
            let mut left = Vec::new();
            let mut right = Vec::new();
            for &r in rows {
                let v = canonicalize_f64(x[r * n_cols + feat]);
                let go_left = if v.is_nan() {
                    miss_dir.unwrap_or(true)
                } else {
                    v <= thr
                };
                if go_left {
                    left.push(r);
                } else {
                    right.push(r);
                }
            }
            if left.len() < min_samples_leaf || right.len() < min_samples_leaf {
                continue;
            }
            let (w_l, imp_l) = brute_impurity(&left, y, w, task);
            let (w_r, imp_r) = brute_impurity(&right, y, w, task);
            if w_l <= 0.0 || w_r <= 0.0 {
                continue;
            }
            let gain = (w_p / root_w) * imp_p - (w_l / root_w) * imp_l - (w_r / root_w) * imp_r;
            if !gain.is_finite() || gain <= gain_floor {
                continue;
            }
            let def_left = miss_dir.unwrap_or(left.len() >= right.len());
            let f_u32 = feat as u32;
            let replace = match &best {
                None => true,
                Some(b) => {
                    if (gain - b.gain).abs() > 1e-13 {
                        gain > b.gain
                    } else if f_u32 != b.feature {
                        f_u32 < b.feature
                    } else {
                        match thr.total_cmp(&b.threshold) {
                            CmpOrdering::Less => true,
                            CmpOrdering::Greater => false,
                            CmpOrdering::Equal => def_left && !b.default_left,
                        }
                    }
                }
            };
            if replace {
                best = Some(BruteCandidate {
                    feature: f_u32,
                    threshold: thr,
                    default_left: def_left,
                    gain,
                    left_rows: left,
                    right_rows: right,
                });
            }
        }
    }

    let Some(BruteCandidate {
        feature,
        threshold,
        default_left,
        left_rows,
        right_rows,
        ..
    }) = best
    else {
        return BruteNode::Leaf {
            pred: brute_leaf_pred(rows, y, w, task),
            sample_count,
        };
    };

    let left = Box::new(brute_build_cart(
        &left_rows,
        x,
        n_cols,
        y,
        w,
        root_w,
        depth + 1,
        max_depth,
        min_samples_split,
        min_samples_leaf,
        gain_floor,
        task,
    ));
    let right = Box::new(brute_build_cart(
        &right_rows,
        x,
        n_cols,
        y,
        w,
        root_w,
        depth + 1,
        max_depth,
        min_samples_split,
        min_samples_leaf,
        gain_floor,
        task,
    ));

    BruteNode::Split {
        feature,
        threshold,
        default_left,
        sample_count,
        left,
        right,
    }
}

fn assert_flat_tree_matches_brute(
    label: &str,
    ensemble: &TreeEnsemble,
    brute: &BruteNode,
    x_query: &[f64],
    n_cols: usize,
) {
    let root_tree = &ensemble.trees()[0];
    assert_eq!(
        root_tree.num_leaves(),
        brute.num_leaves() as u32,
        "{label}: leaf count mismatch vs brute-force oracle"
    );

    // Compare internal split structure recursively from BFS root 0.
    fn check_node(
        label: &str,
        nodes: &[arborsum_core::TreeNode],
        stats: &[arborsum_core::TreeNodeStat],
        idx: usize,
        brute: &BruteNode,
    ) {
        let tn = &nodes[idx];
        let st = &stats[idx];
        match brute {
            BruteNode::Leaf { sample_count, .. } => {
                assert!(
                    tn.is_leaf(),
                    "{label} node {idx}: expected leaf, got split on feat {}",
                    tn.feature
                );
                assert_eq!(
                    st.sample_count, *sample_count,
                    "{label} leaf {idx}: sample_count"
                );
            }
            BruteNode::Split {
                feature,
                threshold,
                default_left,
                sample_count,
                left,
                right,
            } => {
                assert!(
                    !tn.is_leaf(),
                    "{label} node {idx}: expected split on feat {feature}, got leaf"
                );
                assert_eq!(tn.feature, *feature, "{label} node {idx}: feature");
                assert_eq!(
                    tn.threshold().to_bits(),
                    threshold.to_bits(),
                    "{label} node {idx}: threshold 0-ULP mismatch ({} vs {})",
                    tn.threshold(),
                    threshold
                );
                assert_eq!(
                    tn.default_left(),
                    *default_left,
                    "{label} node {idx}: default_left"
                );
                assert_eq!(
                    st.sample_count, *sample_count,
                    "{label} node {idx}: sample_count"
                );
                check_node(label, nodes, stats, tn.left_child as usize, left);
                check_node(label, nodes, stats, tn.right_child() as usize, right);
            }
        }
    }

    check_node(
        label,
        root_tree.nodes(),
        root_tree.stats().expect("stats present"),
        0,
        brute,
    );

    let n_q = x_query.len() / n_cols;
    for r in 0..n_q {
        let row = &x_query[r * n_cols..(r + 1) * n_cols];
        let expected_pred = brute.predict_row(row);
        if expected_pred.len() == 1 {
            let got = ensemble.predict_row_f64(row).unwrap();
            assert!(
                (got - expected_pred[0]).abs() <= 1e-12,
                "{label} row {r}: pred {got} vs oracle {}",
                expected_pred[0]
            );
        }
    }
}

// ============================================================================
// 1. P0 Bug #22 Reproduction: `p < T` (e.g. p=8, T=9/14/16; p=1..4, T=8)
// ============================================================================

#[test]
fn issue_22_p_lt_threads_multi_depth_cart_and_1tree_rf_zero_ulp() {
    let _guard = ALLOC_TEST_GATE.read().unwrap_or_else(|e| e.into_inner());

    // 4,096 rows x 8 cols guarantees active_t = 8 at root for Regression and Classification,
    // tapering 8 -> 5 -> 3 -> 2 -> 1 down the tree levels while T = 9, 14, 16, 72 > p = 8.
    let n_rows = 4_096usize;
    let n_cols = 8usize;
    let mut rng = Xoshiro256PlusPlus::from_seed(0x22_0008);
    let mut x_f64 = vec![0.0_f64; n_rows * n_cols];
    let mut x_f32 = vec![0.0_f32; n_rows * n_cols];
    let mut y_reg = vec![0.0_f64; n_rows];
    let mut y_bin = vec![0.0_f32; n_rows];
    let mut y_mc4 = vec![0.0_f32; n_rows];

    for r in 0..n_rows {
        let mut s = 0.0_f64;
        for c in 0..n_cols {
            let v = (rng.next_f64() * 2.0 - 1.0) * ((c + 1) as f64);
            let vf32 = v as f32;
            x_f32[r * n_cols + c] = vf32;
            x_f64[r * n_cols + c] = f64::from(vf32);
            s += ((c + 1) as f64) * f64::from(vf32) * (if c % 2 == 0 { 1.0 } else { -0.75 });
        }
        let nonlin = (x_f64[r * n_cols] * x_f64[r * n_cols + 1]).sin() * 2.5
            + (x_f64[r * n_cols + 2] - x_f64[r * n_cols + 5]).abs();
        y_reg[r] = s + nonlin + 0.05 * (rng.next_f64() - 0.5);
        y_bin[r] = if y_reg[r] >= 0.5 { 1.0 } else { 0.0 };
        let cls = ((r * 3 + (y_reg[r].abs() * 7.0) as usize) % 4) as f32;
        y_mc4[r] = cls;
    }

    let view_f32 = RowMajorView::try_new(&x_f32, n_rows, n_cols).unwrap();
    let view_f64 = RowMajorView::try_new(&x_f64, n_rows, n_cols).unwrap();
    let check_f32 = RowMajorView::try_new(&x_f32[..256 * n_cols], 256, n_cols).unwrap();

    let thread_counts = [1usize, 2, 4, 6, 8, 9, 14, 16, 72];
    let pools: Vec<ThreadPool> = thread_counts
        .iter()
        .map(|&t| ThreadPool::new(t).unwrap())
        .collect();

    // A. CartRegressor (both f32 and f64 storage, max_depth = 6).
    for is_f32 in [true, false] {
        let base_cfg = CartConfig::default()
            .with_split_strategy(SplitStrategy::Exact)
            .with_max_depth(6)
            .with_min_samples_leaf(4)
            .with_deterministic(true)
            .with_seed(42);
        let cart = CartRegressor::new(base_cfg).unwrap();
        let view = if is_f32 {
            RowBlockView::RowMajorF32(view_f32)
        } else {
            RowBlockView::RowMajorF64(view_f64)
        };
        let ref_model = cart
            .fit_block_f64_with_pool(view, &y_reg, ForestFitOptions::default(), &pools[0])
            .unwrap();
        let ref_tree = &ref_model.ensemble().trees()[0];
        assert_eq!(
            ref_tree.max_depth(),
            6,
            "CartRegressor (is_f32={is_f32}) must reach depth 6, not truncate to depth 1"
        );
        assert!(
            ref_tree.num_leaves() >= 32,
            "CartRegressor (is_f32={is_f32}) expected >= 32 leaves, got {}",
            ref_tree.num_leaves()
        );
        let ref_preds = ref_model.predict_row_major_f32(check_f32).unwrap();

        for (pool, &t) in pools.iter().zip(thread_counts.iter()).skip(1) {
            let m = cart
                .fit_block_f64_with_pool(view, &y_reg, ForestFitOptions::default(), pool)
                .unwrap();
            let lbl = format!("CartRegressor(p=8,is_f32={is_f32},T={t})");
            assert_ensemble_zero_ulp(&lbl, ref_model.ensemble(), m.ensemble());
            assert_f64_slice_zero_ulp(
                &format!("{lbl}::impurities"),
                ref_model.node_impurities(),
                m.node_impurities(),
            );
            assert_f64_slice_zero_ulp(
                &format!("{lbl}::mdi"),
                ref_model.feature_importances(),
                m.feature_importances(),
            );
            let preds = m.predict_row_major_f32(check_f32).unwrap();
            assert_f64_slice_zero_ulp(&format!("{lbl}::preds"), &ref_preds, &preds);
        }
    }

    // B. CartClassifier (Binary & Multiclass K=4 across Gini, Entropy, EntropyLn).
    for (crit_name, crit) in [
        ("Gini", ClassificationCriterion::Gini),
        ("Entropy", ClassificationCriterion::Entropy),
        ("EntropyLn", ClassificationCriterion::EntropyLn),
    ] {
        for (k_label, targets) in [("bin", y_bin.as_slice()), ("mc4", y_mc4.as_slice())] {
            let cfg = CartConfig::default()
                .with_split_strategy(SplitStrategy::Exact)
                .with_max_depth(6)
                .with_min_samples_leaf(4)
                .with_deterministic(true)
                .with_seed(99);
            let clf = CartClassifier::new(cfg, crit).unwrap();
            let ref_m = clf
                .fit_block_with_pool(
                    RowBlockView::RowMajorF32(view_f32),
                    targets,
                    ForestFitOptions::default(),
                    &pools[0],
                )
                .unwrap();
            let ref_t0 = &ref_m.ensemble().trees()[0];
            assert!(
                ref_t0.max_depth() >= 5 && ref_t0.num_leaves() >= 20,
                "CartClassifier({crit_name},{k_label}) truncated: depth={}, leaves={}",
                ref_t0.max_depth(),
                ref_t0.num_leaves()
            );
            let ref_proba = ref_m.predict_proba_row_major_f32(check_f32).unwrap();

            for (pool, &t) in pools.iter().zip(thread_counts.iter()).skip(1) {
                let m = clf
                    .fit_block_with_pool(
                        RowBlockView::RowMajorF32(view_f32),
                        targets,
                        ForestFitOptions::default(),
                        pool,
                    )
                    .unwrap();
                let lbl = format!("CartClassifier(p=8,{crit_name},{k_label},T={t})");
                assert_ensemble_zero_ulp(&lbl, ref_m.ensemble(), m.ensemble());
                assert_f64_slice_zero_ulp(
                    &format!("{lbl}::impurities"),
                    ref_m.node_impurities(),
                    m.node_impurities(),
                );
                assert_f64_slice_zero_ulp(
                    &format!("{lbl}::mdi"),
                    ref_m.feature_importances(),
                    m.feature_importances(),
                );
                let proba = m.predict_proba_row_major_f32(check_f32).unwrap();
                assert_f64_slice_zero_ulp(&format!("{lbl}::proba"), &ref_proba, &proba);
            }
        }
    }

    // C. 1-tree Exact RandomForestRegressor (bootstrap + OOB + packed_mult, and HonestConfig)
    //    & 1-tree Exact RandomForestClassifier (MaxFeatures::All and MaxFeatures::Sqrt).
    for honest in [None, Some(HonestConfig::new(0.5))] {
        let rf_cfg = RandomForestConfig::default()
            .with_n_trees(1)
            .with_split_strategy(SplitStrategy::Exact)
            .with_max_features(MaxFeatures::All)
            .with_max_depth(6)
            .with_min_samples_leaf(4)
            .with_bootstrap(true)
            .with_oob_score(true)
            .with_honesty(honest)
            .with_leaf_membership(true)
            .with_deterministic(true)
            .with_seed(1234);
        let rf = RandomForestRegressor::new(rf_cfg).unwrap();
        let ref_m = rf
            .fit_block_f64_with_pool(
                RowBlockView::RowMajorF32(view_f32),
                &y_reg,
                ForestFitOptions::default(),
                &pools[0],
            )
            .unwrap();
        assert!(ref_m.ensemble().trees()[0].num_leaves() >= 12);
        let ref_p = ref_m.predict_row_major_f32(check_f32).unwrap();
        let ref_oob = ref_m.oob_predictions().unwrap();

        for (pool, &t) in pools.iter().zip(thread_counts.iter()).skip(1) {
            let m = rf
                .fit_block_f64_with_pool(
                    RowBlockView::RowMajorF32(view_f32),
                    &y_reg,
                    ForestFitOptions::default(),
                    pool,
                )
                .unwrap();
            let lbl = format!("RF1TreeReg(p=8,honest={:?},T={t})", honest.is_some());
            assert_ensemble_zero_ulp(&lbl, ref_m.ensemble(), m.ensemble());
            assert_eq!(
                ref_m.oob_score().unwrap().to_bits(),
                m.oob_score().unwrap().to_bits(),
                "{lbl}: oob_score"
            );
            assert_f64_slice_zero_ulp(
                &format!("{lbl}::oob_preds"),
                ref_oob,
                m.oob_predictions().unwrap(),
            );
            let preds = m.predict_row_major_f32(check_f32).unwrap();
            assert_f64_slice_zero_ulp(&format!("{lbl}::preds"), &ref_p, &preds);
        }
    }

    for mf in [MaxFeatures::All, MaxFeatures::Sqrt] {
        let rf_clf_cfg = RandomForestConfig::default()
            .with_n_trees(1)
            .with_split_strategy(SplitStrategy::Exact)
            .with_max_features(mf)
            .with_max_depth(6)
            .with_min_samples_leaf(4)
            .with_bootstrap(true)
            .with_oob_score(true)
            .with_deterministic(true)
            .with_seed(777);
        let rf_clf =
            RandomForestClassifier::new(rf_clf_cfg, ClassificationCriterion::Gini).unwrap();
        let ref_m = rf_clf
            .fit_block_with_pool(
                RowBlockView::RowMajorF32(view_f32),
                &y_mc4,
                ForestFitOptions::default(),
                &pools[0],
            )
            .unwrap();
        assert!(ref_m.ensemble().trees()[0].num_leaves() >= 16);
        for (pool, &t) in pools.iter().zip(thread_counts.iter()).skip(1) {
            let m = rf_clf
                .fit_block_with_pool(
                    RowBlockView::RowMajorF32(view_f32),
                    &y_mc4,
                    ForestFitOptions::default(),
                    pool,
                )
                .unwrap();
            let lbl = format!("RF1TreeClf(p=8,mf={mf:?},T={t})");
            assert_ensemble_zero_ulp(&lbl, ref_m.ensemble(), m.ensemble());
            assert_eq!(
                ref_m.oob_score().unwrap().to_bits(),
                m.oob_score().unwrap().to_bits()
            );
        }
    }

    // D. Very small feature counts `p in 1..=4` with `T = 8`.
    let pool1 = &pools[0];
    let pool8 = &pools[4];
    assert_eq!(pool8.num_threads(), 8);
    for p_small in 1..=4 {
        let mut xs = vec![0.0_f64; n_rows * p_small];
        for r in 0..n_rows {
            for c in 0..p_small {
                xs[r * p_small + c] = x_f64[r * n_cols + c];
            }
        }
        let v_small = RowMajorView::try_new(&xs, n_rows, p_small).unwrap();
        let cart = CartRegressor::new(
            CartConfig::default()
                .with_split_strategy(SplitStrategy::Exact)
                .with_max_depth(5)
                .with_min_samples_leaf(4)
                .with_deterministic(true)
                .with_seed(17),
        )
        .unwrap();
        let m1 = cart
            .fit_block_f64_with_pool(
                RowBlockView::RowMajorF64(v_small),
                &y_reg,
                ForestFitOptions::default(),
                pool1,
            )
            .unwrap();
        let m8 = cart
            .fit_block_f64_with_pool(
                RowBlockView::RowMajorF64(v_small),
                &y_reg,
                ForestFitOptions::default(),
                pool8,
            )
            .unwrap();
        assert!(m1.ensemble().trees()[0].max_depth() >= 4);
        assert_ensemble_zero_ulp(
            &format!("CartReg(p={p_small},T=8)"),
            m1.ensemble(),
            m8.ensemble(),
        );
    }
}

// ============================================================================
// 2. P0 Bug #22 Reproduction: `T = 72 > 64` (Workers 64..72 Active & Tapering)
// ============================================================================

#[test]
fn issue_22_gt_64_threads_t72_no_worker_truncation_or_stale_leak() {
    let _guard = ALLOC_TEST_GATE.read().unwrap_or_else(|e| e.into_inner());

    let pool1 = ThreadPool::new(1).unwrap();
    let pool14 = ThreadPool::new(14).unwrap();
    let pool64 = ThreadPool::new(64).unwrap();
    let pool72 = ThreadPool::new(72).unwrap();

    // Part A: Multiclass K=4 EntropyLn with n_rows = 800, p = 76.
    // `score_mult = 26` => per_feat_work > 22,000 => total_work / 16,384 > 100 => `active_t = 72`
    // at root! Plant strongest splits directly in features 70, 73, 66 (>= 64) AND 5, 19 (< 64).
    {
        let n_rows = 800usize;
        let n_cols = 76usize;
        let mut rng = Xoshiro256PlusPlus::from_seed(0x72_0076);
        let mut x = vec![0.0_f32; n_rows * n_cols];
        let mut y = vec![0.0_f32; n_rows];
        for r in 0..n_rows {
            for c in 0..n_cols {
                x[r * n_cols + c] = (rng.next_f64() * 2.0 - 1.0) as f32;
            }
            let b0 = usize::from(x[r * n_cols + 73] > 0.0);
            let b1 = usize::from(x[r * n_cols + 68] > 0.0);
            let b2 = usize::from(x[r * n_cols + 11] > 0.0);
            // Planted clean hierarchical target over features 73 (>= 64), 68 (>= 64), and 11 (< 64).
            let flip = if r % 17 == 0 { b2 } else { 0 };
            y[r] = (((b0 * 2 + b1) ^ flip) % 4) as f32;
        }
        let view = RowMajorView::try_new(&x, n_rows, n_cols).unwrap();
        let clf = CartClassifier::new(
            CartConfig::default()
                .with_split_strategy(SplitStrategy::Exact)
                .with_max_depth(5)
                .with_min_samples_leaf(3)
                .with_deterministic(true)
                .with_seed(72),
            ClassificationCriterion::EntropyLn,
        )
        .unwrap();

        let m1 = clf
            .fit_block_with_pool(
                RowBlockView::RowMajorF32(view),
                &y,
                ForestFitOptions::default(),
                &pool1,
            )
            .unwrap();
        let root_feat = m1.ensemble().trees()[0].nodes()[0].feature;
        assert!(
            root_feat >= 64,
            "expected planted root split on feature >= 64, got {root_feat}"
        );
        assert!(
            m1.ensemble().trees()[0].max_depth() >= 4
                && m1.ensemble().trees()[0].num_leaves() >= 10,
            "expected deep tree, got depth={} leaves={}",
            m1.ensemble().trees()[0].max_depth(),
            m1.ensemble().trees()[0].num_leaves()
        );

        for (lbl, pool) in [("14T", &pool14), ("64T", &pool64), ("72T", &pool72)] {
            let m = clf
                .fit_block_with_pool(
                    RowBlockView::RowMajorF32(view),
                    &y,
                    ForestFitOptions::default(),
                    pool,
                )
                .unwrap();
            assert_ensemble_zero_ulp(&format!("Clf76Cols::{lbl}"), m1.ensemble(), m.ensemble());
            assert_f64_slice_zero_ulp(
                &format!("Clf76Cols::{lbl}::mdi"),
                m1.feature_importances(),
                m.feature_importances(),
            );
        }
    }

    // Part B: CartRegressor with n_rows = 4,096, p = 72 (`active_t = 72` at root, tapering down).
    {
        let n_rows = 4_096usize;
        let n_cols = 72usize;
        let mut rng = Xoshiro256PlusPlus::from_seed(0x72_4096);
        let mut x = vec![0.0_f32; n_rows * n_cols];
        let mut y = vec![0.0_f64; n_rows];
        for r in 0..n_rows {
            for c in 0..n_cols {
                x[r * n_cols + c] = (rng.next_f64() * 4.0 - 2.0) as f32;
            }
            let f70 = f64::from(x[r * n_cols + 70]);
            let f66 = f64::from(x[r * n_cols + 66]);
            let f04 = f64::from(x[r * n_cols + 4]);
            y[r] = 8.0 * f70 + 4.0 * f66.abs() - 3.0 * f04 + 0.1 * (rng.next_f64() - 0.5);
        }
        let view = RowMajorView::try_new(&x, n_rows, n_cols).unwrap();
        let reg = CartRegressor::new(
            CartConfig::default()
                .with_split_strategy(SplitStrategy::Exact)
                .with_max_depth(5)
                .with_min_samples_leaf(8)
                .with_deterministic(true)
                .with_seed(720),
        )
        .unwrap();

        let m1 = reg
            .fit_block_f64_with_pool(
                RowBlockView::RowMajorF32(view),
                &y,
                ForestFitOptions::default(),
                &pool1,
            )
            .unwrap();
        assert_eq!(m1.ensemble().trees()[0].nodes()[0].feature, 70);
        assert_eq!(m1.ensemble().trees()[0].max_depth(), 5);

        for (lbl, pool) in [("14T", &pool14), ("64T", &pool64), ("72T", &pool72)] {
            let m = reg
                .fit_block_f64_with_pool(
                    RowBlockView::RowMajorF32(view),
                    &y,
                    ForestFitOptions::default(),
                    pool,
                )
                .unwrap();
            assert_ensemble_zero_ulp(&format!("Reg72Cols::{lbl}"), m1.ensemble(), m.ensemble());
            assert_f64_slice_zero_ulp(
                &format!("Reg72Cols::{lbl}::mdi"),
                m1.feature_importances(),
                m.feature_importances(),
            );
        }
    }
}

// ============================================================================
// 3. Independent Brute-Force Scalar Recursive CART Oracle Parity (1T..72T)
// ============================================================================

#[test]
fn independent_brute_force_cart_oracle_matches_across_views_and_thread_counts() {
    let _guard = ALLOC_TEST_GATE.read().unwrap_or_else(|e| e.into_inner());

    // Use 320 rows (> MIN_PARALLEL_CART_NODE_SAMPLES = 256) x 10 cols with NaNs, ties, and weights
    // so multi-threaded parallel CART (`EntropyLn` K=4 => active_t = 10 on T >= 10) is exercised
    // directly against the unpruned brute-force recursive scalar oracle!
    let n_rows = 320usize;
    let n_cols = 10usize;
    let mut rng = Xoshiro256PlusPlus::from_seed(0x02AC_1E77);
    let mut x_f64 = vec![0.0_f64; n_rows * n_cols];
    let mut x_f32 = vec![0.0_f32; n_rows * n_cols];
    let mut weights = vec![1.0_f64; n_rows];
    let mut y_reg = vec![0.0_f64; n_rows];
    let mut y_mc = vec![0.0_f64; n_rows];

    for r in 0..n_rows {
        weights[r] = 0.25 + 2.5 * rng.next_f64();
        for c in 0..n_cols {
            let v_f32: f32 = if (r * 13 + c * 7) % 19 == 0 {
                f32::NAN
            } else if (r + c) % 11 == 0 {
                // Inject deliberate ties (quantized grid).
                ((r % 5) as f32) * 0.5 - 1.0
            } else {
                // Distinct grid values to prevent accidental cross-feature floating-point gain ties.
                ((rng.next_f64() * 2.0 - 1.0) * (1.0 + 0.13 * (c as f64))) as f32
            };
            x_f32[r * n_cols + c] = v_f32;
            x_f64[r * n_cols + c] = f64::from(v_f32);
        }
        let f0 = if x_f64[r * n_cols].is_nan() {
            1.25
        } else {
            x_f64[r * n_cols]
        };
        let f3 = if x_f64[r * n_cols + 3].is_nan() {
            -0.8
        } else {
            x_f64[r * n_cols + 3]
        };
        let f8 = if x_f64[r * n_cols + 8].is_nan() {
            0.4
        } else {
            x_f64[r * n_cols + 8]
        };
        y_reg[r] = 3.1 * f0 - 2.2 * f3 + 1.7 * f8 * f8 + 0.03 * (r as f64 % 7.0);
        y_mc[r] = (((if f0 > 0.0 { 2 } else { 0 }) + usize::from(f3 > 0.1) + (r % 3 == 0) as usize)
            % 4) as f64;
    }

    // Build strided ColMajorF64 (stride = n_rows + 5 with NaN padding) and CsrF64 views.
    let stride = n_rows + 5;
    let mut col_strided = vec![f64::NAN; stride * n_cols];
    for c in 0..n_cols {
        for r in 0..n_rows {
            col_strided[c * stride + r] = x_f64[r * n_cols + c];
        }
    }
    let mut indptr = Vec::with_capacity(n_rows + 1);
    let mut indices = Vec::new();
    let mut csr_vals = Vec::new();
    indptr.push(0usize);
    for r in 0..n_rows {
        for c in 0..n_cols {
            let v = x_f64[r * n_cols + c];
            if v.is_nan() || v != 0.0 {
                indices.push(c as u32);
                csr_vals.push(v);
            }
        }
        indptr.push(csr_vals.len());
    }

    let rm_f32 = RowMajorView::try_new(&x_f32, n_rows, n_cols).unwrap();
    let rm_f64 = RowMajorView::try_new(&x_f64, n_rows, n_cols).unwrap();
    let cm_f64 = ColMajorView::try_new_strided(&col_strided, n_rows, n_cols, stride).unwrap();
    let csr_f64 = CsrView::try_new(n_rows, n_cols, &indptr, &indices, &csr_vals).unwrap();

    let all_rows: Vec<usize> = (0..n_rows).collect();
    let root_w: f64 = weights.iter().sum();
    let (_, root_var) = brute_impurity(&all_rows, &y_reg, &weights, BruteTask::Regression);
    let reg_gain_floor = 64.0 * f64::EPSILON * root_var;

    let brute_reg = brute_build_cart(
        &all_rows,
        &x_f64,
        n_cols,
        &y_reg,
        &weights,
        root_w,
        0,
        3,
        2,
        6,
        reg_gain_floor,
        BruteTask::Regression,
    );

    let pools: Vec<ThreadPool> = [1usize, 2, 4, 9, 14, 16, 72]
        .into_iter()
        .map(|t| ThreadPool::new(t).unwrap())
        .collect();

    let views = [
        ("RowMajorF32", RowBlockView::RowMajorF32(rm_f32)),
        ("RowMajorF64", RowBlockView::RowMajorF64(rm_f64)),
        ("ColMajorF64Strided", RowBlockView::ColMajorF64(cm_f64)),
        ("CsrF64", RowBlockView::CsrF64(csr_f64)),
    ];

    let reg_model_cfg = CartConfig::default()
        .with_split_strategy(SplitStrategy::Exact)
        .with_max_depth(3)
        .with_min_samples_leaf(6)
        .with_deterministic(true)
        .with_seed(55);
    let cart_reg = CartRegressor::new(reg_model_cfg).unwrap();

    let mut baseline_reg_ens: Option<TreeEnsemble> = None;
    for (vname, view) in views {
        for pool in &pools {
            let opts = ForestFitOptions::default().with_sample_weight_f64(&weights);
            let fitted = cart_reg
                .fit_block_f64_with_pool(view, &y_reg, opts, pool)
                .unwrap();
            let lbl = format!("BruteOracle::Reg::{vname}::T={}", pool.num_threads());
            assert_flat_tree_matches_brute(&lbl, fitted.ensemble(), &brute_reg, &x_f64, n_cols);
            if let Some(ref base) = baseline_reg_ens {
                assert_ensemble_zero_ulp(&lbl, base, fitted.ensemble());
            } else {
                baseline_reg_ens = Some(fitted.ensemble().clone());
            }
        }
    }

    // Classification: Gini, Entropy, EntropyLn (K = 4).
    for (cname, crit) in [
        ("Gini", ClassificationCriterion::Gini),
        ("Entropy", ClassificationCriterion::Entropy),
        ("EntropyLn", ClassificationCriterion::EntropyLn),
    ] {
        let brute_cls = brute_build_cart(
            &all_rows,
            &x_f64,
            n_cols,
            &y_mc,
            &weights,
            root_w,
            0,
            3,
            2,
            6,
            1e-15,
            BruteTask::Classification {
                criterion: crit,
                num_classes: 4,
            },
        );
        let cart_clf = CartClassifier::new(reg_model_cfg, crit).unwrap();
        let mut base_clf: Option<TreeEnsemble> = None;
        for (vname, view) in views {
            for pool in &pools {
                let opts = ForestFitOptions::default().with_sample_weight_f64(&weights);
                let fitted = cart_clf
                    .fit_block_f64_with_pool(view, &y_mc, opts, pool)
                    .unwrap();
                let lbl = format!(
                    "BruteOracle::Clf({cname})::{vname}::T={}",
                    pool.num_threads()
                );
                assert_flat_tree_matches_brute(&lbl, fitted.ensemble(), &brute_cls, &x_f64, n_cols);
                let mut row_probs = [0.0_f64; 4];
                for r in 0..n_rows {
                    let row = &x_f64[r * n_cols..(r + 1) * n_cols];
                    fitted
                        .predict_proba_row_f64_into(row, &mut row_probs)
                        .unwrap();
                    let oracle_probs = brute_cls.predict_row(row);
                    for c in 0..4 {
                        assert!(
                            (row_probs[c] - oracle_probs[c]).abs() <= 1e-12,
                            "{lbl} row {r} class {c}: proba {} vs oracle {}",
                            row_probs[c],
                            oracle_probs[c]
                        );
                    }
                }
                let mut seq_probs = vec![0.0_f64; n_rows * 4];
                let mut par_probs = vec![0.0_f64; n_rows * 4];
                fitted
                    .predict_proba_block_seq_into(view, &mut seq_probs)
                    .unwrap();
                fitted
                    .predict_proba_block_into(view, &mut par_probs, pool)
                    .unwrap();
                assert_f64_slice_zero_ulp(&format!("{lbl}::seq_vs_par"), &seq_probs, &par_probs);
                if let Some(ref base) = base_clf {
                    assert_ensemble_zero_ulp(&lbl, base, fitted.ensemble());
                } else {
                    base_clf = Some(fitted.ensemble().clone());
                }
            }
        }
    }
}

// ============================================================================
// 4. Adversarial Numerical Vectors (`1e-50..1e13`, Subnormals, `±0.0`, `2^40`,
//    Constant / All-NaN Columns, Categorical + Numerical, `±inf` Rejection)
// ============================================================================

#[test]
fn adversarial_numerical_vectors_and_constant_nan_columns_1t_eq_nt() {
    let _guard = ALLOC_TEST_GATE.read().unwrap_or_else(|e| e.into_inner());

    let pool1 = ThreadPool::new(1).unwrap();
    let pool9 = ThreadPool::new(9).unwrap();
    let pool14 = ThreadPool::new(14).unwrap();
    let pool72 = ThreadPool::new(72).unwrap();
    let nt_pools = [&pool9, &pool14, &pool72];

    // A. Target & weight scale equivariance + 0-ULP 1T == NT across `1e-50..1e13` and subnormals.
    let n_rows = 512usize;
    let n_cols = 12usize;
    let mut rng = Xoshiro256PlusPlus::from_seed(0xAD7E_25A2);
    let mut x = vec![0.0_f64; n_rows * n_cols];
    let mut base_y = vec![0.0_f64; n_rows];
    let mut base_w = vec![1.0_f64; n_rows];
    let mut kinds = vec![FeatureKind::Numerical; n_cols];
    // Column 10: raw categorical (cardinality 12).
    kinds[10] = FeatureKind::Categorical { cardinality: 12 };

    for r in 0..n_rows {
        base_w[r] = 0.5 + rng.next_f64();
        // Columns 0, 3, 6: constant columns; Column 1: all-NaN; Column 2: +/-0.0 only (constant 0!).
        // This shrinks `n_non_trivial_features` from 12 down to 7 (< 9, 14, 72)!
        x[r * n_cols] = 42.0;
        x[r * n_cols + 1] = f64::NAN;
        x[r * n_cols + 2] = if r % 2 == 0 { -0.0 } else { 0.0 };
        x[r * n_cols + 3] = -7.5;
        // Column 4: single finite value + NaN (pure missing-isolation candidate).
        x[r * n_cols + 4] = if r % 5 == 0 { f64::NAN } else { 3.25 };
        // Column 5: subnormal feature values (`f64::from_bits(1..64)`).
        x[r * n_cols + 5] = if r % 2 == 0 {
            f64::from_bits((r as u64 % 31) + 1)
        } else {
            -f64::from_bits((r as u64 % 31) + 1)
        };
        x[r * n_cols + 6] = 0.0;
        // Columns 7, 8, 9: active numerical with 15% NaNs and 2^40-scale dynamic range.
        for c in 7..=9 {
            x[r * n_cols + c] = if (r + c * 3) % 13 == 0 {
                f64::NAN
            } else {
                (rng.next_f64() * 2.0 - 1.0) * (1.0 + (c as f64))
            };
        }
        // Column 10: categorical in 0..12 with NaNs.
        x[r * n_cols + 10] = if r % 17 == 0 {
            f64::NAN
        } else {
            ((r * 5 + 3) % 12) as f64
        };
        // Column 11: 2^40 cancellation probe values.
        x[r * n_cols + 11] = match r % 4 {
            0 => 1.099_511_627_776e12,
            1 => 1.0,
            2 => -1.0,
            _ => -1.099_511_627_776e12,
        };

        let v7 = if x[r * n_cols + 7].is_nan() {
            0.75
        } else {
            x[r * n_cols + 7]
        };
        let cat_bonus = if ((r * 5 + 3) % 12) < 6 { 1.5 } else { -1.5 };
        let sub_bonus = if x[r * n_cols + 5] > 0.0 { 0.8 } else { -0.8 };
        base_y[r] = 2.0 * v7 + cat_bonus + sub_bonus + 0.1 * (rng.next_f64() - 0.5);
    }

    let view = RowMajorView::try_new(&x, n_rows, n_cols).unwrap();

    for &y_scale in &[1e-162_f64, 1e-50, 1e-9, 1.0, 1e8, 1e13] {
        let y_scaled: Vec<f64> = base_y.iter().map(|&v| v * y_scale).collect();
        for &w_scale in &[1e-50_f64, 1.0, 1e13] {
            if y_scale == 1e-162 && w_scale != 1.0 {
                continue;
            }
            let w_scaled: Vec<f64> = base_w.iter().map(|&w| w * w_scale).collect();
            let cart = CartRegressor::new(
                CartConfig::default()
                    .with_split_strategy(SplitStrategy::Exact)
                    .with_max_depth(5)
                    .with_min_samples_leaf(4)
                    .with_deterministic(true)
                    .with_seed(2026),
            )
            .unwrap();
            let opts1 = ForestFitOptions::default()
                .with_feature_kinds(&kinds)
                .with_sample_weight_f64(&w_scaled);
            let m1 = cart
                .fit_block_f64_with_pool(RowBlockView::RowMajorF64(view), &y_scaled, opts1, &pool1)
                .unwrap();

            // Constant & all-NaN columns (0, 1, 2, 3, 6) must NEVER be split on!
            for node in m1.ensemble().trees()[0].nodes() {
                if !node.is_leaf() {
                    assert!(
                        !matches!(node.feature, 0 | 1 | 2 | 3 | 6),
                        "split selected constant/NaN/+-0.0 column {}",
                        node.feature
                    );
                }
            }

            for pool in nt_pools {
                let opts_nt = ForestFitOptions::default()
                    .with_feature_kinds(&kinds)
                    .with_sample_weight_f64(&w_scaled);
                let mnt = cart
                    .fit_block_f64_with_pool(
                        RowBlockView::RowMajorF64(view),
                        &y_scaled,
                        opts_nt,
                        pool,
                    )
                    .unwrap();
                let lbl = format!(
                    "Adversarial(y_scale={y_scale:e},w_scale={w_scale:e},T={})",
                    pool.num_threads()
                );
                assert_ensemble_zero_ulp(&lbl, m1.ensemble(), mnt.ensemble());
                assert_f64_slice_zero_ulp(
                    &format!("{lbl}::mdi"),
                    m1.feature_importances(),
                    mnt.feature_importances(),
                );
            }
        }
    }

    // B. Fail-closed rejection of `±inf` features at earliest `(row, col)` on both 1T and 14T.
    for bad_val in [f64::INFINITY, f64::NEG_INFINITY] {
        let mut x_bad = x.clone();
        x_bad[17 * n_cols + 8] = bad_val;
        let bad_view = RowMajorView::try_new(&x_bad, n_rows, n_cols).unwrap();
        let cart = CartRegressor::new(
            CartConfig::default()
                .with_split_strategy(SplitStrategy::Exact)
                .with_max_depth(4),
        )
        .unwrap();
        for pool in [&pool1, &pool14] {
            let err = cart
                .fit_block_f64_with_pool(
                    RowBlockView::RowMajorF64(bad_view),
                    &base_y,
                    ForestFitOptions::default().with_feature_kinds(&kinds),
                    pool,
                )
                .unwrap_err();
            assert!(
                matches!(err, ArborError::InvalidFloat { index, .. } if index == 17 * n_cols + 8),
                "expected InvalidFloat at earliest cell, got {err:?}"
            );
        }
    }
}

// ============================================================================
// 5. CountingAllocator == 0 & Cross-Pool Reuse Torture on ExactForestWorkspace
// ============================================================================

#[test]
fn exact_forest_workspace_zero_alloc_across_72t_to_1t_pool_switches() {
    let _exclusive = ALLOC_TEST_GATE.write().unwrap_or_else(|e| e.into_inner());

    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(4).unwrap();
    let pool9 = ThreadPool::new(9).unwrap();
    let pool14 = ThreadPool::new(14).unwrap();
    let pool16 = ThreadPool::new(16).unwrap();
    let pool72 = ThreadPool::new(72).unwrap();
    let pool73 = ThreadPool::new(73).unwrap();

    // Warm up TLS active-pool stacks on every worker thread before tracking allocations.
    for p in [&pool1, &pool4, &pool9, &pool14, &pool16, &pool72] {
        p.broadcast(|_, _| {});
    }

    // 1. 1-tree Exact CART Classification workspace (n_rows = 800, p = 76, K = 4, EntropyLn, max_threads = 72)
    //    exercising `active_t = 72` down to `1` across repeated cross-pool calls!
    let n_rows = 800usize;
    let n_cols = 76usize;
    let mut rng = Xoshiro256PlusPlus::from_seed(0x5E20_A110);
    let mut x = vec![0.0_f32; n_rows * n_cols];
    let mut y_cls = vec![0.0_f64; n_rows];
    let mut y_reg = vec![0.0_f64; n_rows];
    for r in 0..n_rows {
        for c in 0..n_cols {
            x[r * n_cols + c] = (rng.next_f64() * 2.0 - 1.0) as f32;
        }
        let b0 = usize::from(x[r * n_cols + 74] > 0.0);
        let b1 = usize::from(x[r * n_cols + 65] > 0.0);
        y_cls[r] = ((b0 * 2 + b1 + usize::from(r % 19 == 0)) % 4) as f64;
        y_reg[r] = 5.0 * f64::from(x[r * n_cols + 74]) - 3.0 * f64::from(x[r * n_cols + 7])
            + 2.0 * f64::from(x[r * n_cols + 65]).abs();
    }
    let view = RowMajorView::try_new(&x, n_rows, n_cols).unwrap();

    let mut ws_clf = ExactForestWorkspace::try_new_classification(
        RowBlockView::RowMajorF32(view),
        None,
        FloatSlice::from_f64(&y_cls),
        None,
        ClassificationCriterion::EntropyLn,
        1,
        Some(5),
        2,
        3,
        MaxFeatures::All,
        false,
        None,
        false,
        72,
        72,
        &pool72,
    )
    .unwrap();

    // Exceeding `max_threads` (73 > 72) must fail closed with ShapeMismatch.
    assert!(matches!(
        ws_clf.build_trees_zero_alloc(&pool73),
        Err(ArborError::ShapeMismatch { .. })
    ));

    let expected_leaves = assert_zero_alloc("ws_clf 1T baseline", || {
        ws_clf.build_trees_zero_alloc(&pool1).unwrap()
    });
    assert!(
        expected_leaves >= 10,
        "expected >= 10 leaves, got {expected_leaves}"
    );

    // Cycle `72T -> 14T -> 9T -> 4T -> 1T -> 16T -> 72T -> 1T` to prove zero stale-slot
    // leakage when transitioning from a wider pool to a narrower pool on the same workspace.
    for (step, pool) in [
        ("72T_first", &pool72),
        ("14T_after_72T", &pool14),
        ("9T_after_14T", &pool9),
        ("4T_after_9T", &pool4),
        ("1T_after_4T", &pool1),
        ("16T_after_1T", &pool16),
        ("72T_second", &pool72),
        ("1T_final", &pool1),
    ] {
        let leaves = assert_zero_alloc(&format!("ws_clf::{step}"), || {
            ws_clf.build_trees_zero_alloc(pool).unwrap()
        });
        assert_eq!(
            leaves, expected_leaves,
            "ws_clf::{step}: leaf count diverged ({leaves} vs {expected_leaves})"
        );
    }

    // 2. 1-tree Exact Regression workspace (p = 8 < T = 9, 14, 16, 72, n_rows = 4,096).
    let n_reg_rows = 4_096usize;
    let p8 = 8usize;
    let mut x8 = vec![0.0_f32; n_reg_rows * p8];
    let mut y8 = vec![0.0_f64; n_reg_rows];
    for r in 0..n_reg_rows {
        for c in 0..p8 {
            x8[r * p8 + c] = (rng.next_f64() * 4.0 - 2.0) as f32;
        }
        y8[r] = 3.0 * f64::from(x8[r * p8 + 6]) - 2.0 * f64::from(x8[r * p8 + 1]).abs()
            + f64::from(x8[r * p8 + 7] * x8[r * p8 + 2]);
    }
    let view8 = RowMajorView::try_new(&x8, n_reg_rows, p8).unwrap();
    let mut ws_reg1 = ExactForestWorkspace::try_new_regression(
        RowBlockView::RowMajorF32(view8),
        None,
        FloatSlice::from_f64(&y8),
        None,
        1,
        Some(6),
        2,
        4,
        MaxFeatures::All,
        false,
        None,
        22,
        72,
        &pool72,
    )
    .unwrap();

    let reg1_leaves = assert_zero_alloc("ws_reg1::1T", || {
        ws_reg1.build_trees_zero_alloc(&pool1).unwrap()
    });
    assert!(reg1_leaves >= 24);
    for (step, pool) in [
        ("72T", &pool72),
        ("16T", &pool16),
        ("14T", &pool14),
        ("9T", &pool9),
        ("4T", &pool4),
        ("1T", &pool1),
    ] {
        let got = assert_zero_alloc(&format!("ws_reg1::{step}"), || {
            ws_reg1.build_trees_zero_alloc(pool).unwrap()
        });
        assert_eq!(got, reg1_leaves, "ws_reg1::{step}: leaf count mismatch");
    }

    // 3. Multi-tree Exact RF workspace (`n_trees = 6 < T = 9, 14, 16, 72`, `max_threads = 72`).
    let mut ws_rf6 = ExactForestWorkspace::try_new_regression(
        RowBlockView::RowMajorF32(view),
        None,
        FloatSlice::from_f64(&y_reg),
        None,
        6,
        Some(5),
        2,
        4,
        MaxFeatures::Sqrt,
        true,
        Some(HonestConfig::new(0.5)),
        909,
        72,
        &pool72,
    )
    .unwrap();
    let rf6_leaves = assert_zero_alloc("ws_rf6::1T", || {
        ws_rf6.build_trees_zero_alloc(&pool1).unwrap()
    });
    assert!(rf6_leaves >= 30);
    for (step, pool) in [
        ("72T", &pool72),
        ("14T", &pool14),
        ("4T", &pool4),
        ("1T", &pool1),
    ] {
        let got = assert_zero_alloc(&format!("ws_rf6::{step}"), || {
            ws_rf6.build_trees_zero_alloc(pool).unwrap()
        });
        assert_eq!(got, rf6_leaves, "ws_rf6::{step}: leaf count mismatch");
    }
}
