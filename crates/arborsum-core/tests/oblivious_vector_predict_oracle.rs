//! Independent safe scalar-oracle differential tests for:
//! - Branchless `ObliviousTree` inference (scalar `K == 1` & vector-leaf `K >= 2`, `D in 0..=12`,
//!   all 5 split flags, Galois-narrowed AVX2 `f32` `RowMajor` & direct `ColMajor`, empty cells);
//! - Vector-leaf `FlatTree` inference (`K in {2, 4, 7}`, depths `0..=10`, categorical & numerical);
//! - Issue `#20` `TreeEnsemble::predict_leaf_matrix_{seq_,}into` (`Flat` & `Oblivious`, matching
//!   `to_flat_tree()` leaf routing);
//! - Issue `#20` `TreeEnsemble::predict_block_with_range_{seq_,}into` (`0`-ULP vs
//!   `truncate_trees(k)` + `predict_block_*`, empty ranges, sub-ranges, alignment checks);
//! - `0`-ULP `single == seq == 1T == 4T == 14T` across all 6 `RowBlockView` layouts (including
//!   strided `ColMajor` with `±inf` sentinel padding) and `CountingAllocator == 0`.

#![deny(unsafe_code)]

use core::ops::Range;

use arborsum_core::dataset::{ColMajorView, CsrView, RowBlockView, RowMajorView};
use arborsum_core::error::ArborError;
use arborsum_core::parallel::ThreadPool;
use arborsum_core::rng::Xoshiro256PlusPlus;
use arborsum_core::tree::{
    EnsembleTrees, FlatTree, LGB_ZERO_AS_MISSING_THRESHOLD, ObliviousLeafStat, ObliviousSplit,
    ObliviousTree, PostTransform, TreeEnsemble, TreeNode,
};

#[cfg(not(miri))]
#[allow(unsafe_code)]
mod counting_alloc {
    use core::alloc::{GlobalAlloc, Layout};
    use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::alloc::System;
    use std::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard};

    pub(super) struct CountingAllocator;

    static TRACKING: AtomicBool = AtomicBool::new(false);
    static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
    static REALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
    static ALLOC_LOCK: RwLock<()> = RwLock::new(());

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

    pub(super) fn shared_guard() -> RwLockReadGuard<'static, ()> {
        ALLOC_LOCK.read().unwrap_or_else(|e| e.into_inner())
    }

    pub(super) fn exclusive_guard() -> RwLockWriteGuard<'static, ()> {
        ALLOC_LOCK.write().unwrap_or_else(|e| e.into_inner())
    }

    pub(super) fn reset_and_start() {
        ALLOC_CALLS.store(0, Ordering::SeqCst);
        REALLOC_CALLS.store(0, Ordering::SeqCst);
        TRACKING.store(true, Ordering::SeqCst);
    }

    pub(super) fn stop_and_read() -> (usize, usize) {
        TRACKING.store(false, Ordering::SeqCst);
        (
            ALLOC_CALLS.load(Ordering::SeqCst),
            REALLOC_CALLS.load(Ordering::SeqCst),
        )
    }
}

#[cfg(not(miri))]
fn shared_test_guard() -> impl Drop {
    counting_alloc::shared_guard()
}

#[cfg(miri)]
struct NoopGuard;
#[cfg(miri)]
impl Drop for NoopGuard {
    fn drop(&mut self) {}
}
#[cfg(miri)]
fn shared_test_guard() -> NoopGuard {
    NoopGuard
}

/// Independent safe scalar oracle computing the MSB-first leaf ID of an [`ObliviousTree`].
fn oracle_eval_oblivious_leaf(tree: &ObliviousTree, row: &[f64]) -> u32 {
    let bitsets = tree.cat_bitsets();
    let mut idx = 0u32;
    for split in tree.splits() {
        let val = row[split.feature as usize];
        let go_left = if split.is_categorical() {
            if val.is_nan() {
                split.default_left()
            } else {
                let v = if val == 0.0 { 0.0 } else { val };
                assert_eq!(v.fract(), 0.0, "oracle expects integer category");
                if split.is_cat_right_bitset() {
                    if v < 0.0 || v > f64::from(u32::MAX) {
                        true
                    } else {
                        let code = v as u32;
                        let w = (code >> 6) as usize;
                        let in_right = w < usize::from(split.cat_bitset_words)
                            && ((bitsets[split.cat_bitset_offset as usize + w] >> (code & 63)) & 1)
                                != 0;
                        !in_right
                    }
                } else if v < 0.0 || v > f64::from(u32::MAX) {
                    split.default_left()
                } else {
                    let code = v as u32;
                    let w = (code >> 6) as usize;
                    if w >= usize::from(split.cat_bitset_words) {
                        split.default_left()
                    } else {
                        ((bitsets[split.cat_bitset_offset as usize + w] >> (code & 63)) & 1) != 0
                    }
                }
            }
        } else {
            let is_missing = val.is_nan()
                || (split.is_zero_as_missing() && val.abs() <= LGB_ZERO_AS_MISSING_THRESHOLD);
            if is_missing {
                split.default_left()
            } else if split.is_strict_lt() {
                val < split.threshold
            } else {
                val <= split.threshold
            }
        };
        idx = (idx << 1) | u32::from(!go_left);
    }
    idx
}

/// Independent safe scalar oracle computing the dense leaf ID of a [`FlatTree`].
fn oracle_eval_flat_leaf(tree: &FlatTree, row: &[f64]) -> u32 {
    let nodes = tree.nodes();
    let bitsets = tree.cat_bitsets();
    let mut idx = 0usize;
    loop {
        let node = &nodes[idx];
        if node.is_leaf() {
            return node.leaf_id();
        }
        let val = row[node.feature as usize];
        let go_left = if node.is_categorical() {
            if val.is_nan() {
                node.default_left()
            } else {
                let v = if val == 0.0 { 0.0 } else { val };
                assert_eq!(v.fract(), 0.0, "oracle expects integer category");
                if node.is_cat_right_bitset() {
                    if v < 0.0 || v > f64::from(u32::MAX) {
                        true
                    } else {
                        let code = v as u32;
                        let w = (code >> 6) as usize;
                        let in_right = w < usize::from(node.cat_bitset_words)
                            && ((bitsets[node.cat_bitset_offset as usize + w] >> (code & 63)) & 1)
                                != 0;
                        !in_right
                    }
                } else if v < 0.0 || v > f64::from(u32::MAX) {
                    node.default_left()
                } else {
                    let code = v as u32;
                    let w = (code >> 6) as usize;
                    if w >= usize::from(node.cat_bitset_words) {
                        node.default_left()
                    } else {
                        ((bitsets[node.cat_bitset_offset as usize + w] >> (code & 63)) & 1) != 0
                    }
                }
            }
        } else {
            let is_missing = val.is_nan()
                || (node.is_zero_as_missing() && val.abs() <= LGB_ZERO_AS_MISSING_THRESHOLD);
            if is_missing {
                node.default_left()
            } else if node.is_strict_lt() {
                val < node.threshold()
            } else {
                val <= node.threshold()
            }
        };
        idx = if go_left {
            node.left_child as usize
        } else {
            node.right_child() as usize
        };
    }
}

/// Independent safe scalar oracle evaluating any [`TreeEnsemble`] (`Flat` or `Oblivious`, scalar
/// or vector-leaf) over `tree_range` on a single `f64` row.
fn oracle_eval_ensemble_row_range(
    ens: &TreeEnsemble,
    row: &[f64],
    tree_range: Range<usize>,
    raw_margin: bool,
) -> Vec<f64> {
    let k = ens.num_outputs();
    let is_vector = ens.leaf_vector_dim() > 1;
    let mut out = ens.base_scores().to_vec();
    match ens.tree_storage() {
        EnsembleTrees::Flat(trees) => {
            for (local_idx, tree) in trees[tree_range].iter().enumerate() {
                let lid = oracle_eval_flat_leaf(tree, row);
                if is_vector {
                    let vals = tree.leaf_value_slice(lid).unwrap();
                    for c in 0..k {
                        out[c] += vals[c];
                    }
                } else {
                    out[local_idx % k] += tree.leaf_value_slice(lid).unwrap()[0];
                }
            }
        }
        EnsembleTrees::Oblivious(trees) => {
            for (local_idx, tree) in trees[tree_range].iter().enumerate() {
                let lid = oracle_eval_oblivious_leaf(tree, row);
                if is_vector {
                    let vals = tree.leaf_value_slice(lid).unwrap();
                    for c in 0..k {
                        out[c] += vals[c];
                    }
                } else {
                    out[local_idx % k] += tree.leaf_value_slice(lid).unwrap()[0];
                }
            }
        }
    }
    if !raw_margin {
        match ens.post_transform() {
            PostTransform::Identity => {}
            PostTransform::Sigmoid => {
                for v in &mut out {
                    let x = *v;
                    *v = if x >= 0.0 {
                        1.0 / (1.0 + (-x).exp())
                    } else {
                        let e = x.exp();
                        e / (1.0 + e)
                    };
                }
            }
            PostTransform::Exp => {
                for v in &mut out {
                    *v = v.clamp(-500.0, 500.0).exp();
                }
            }
            PostTransform::Softmax => {
                let m = out.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let mut sum = 0.0_f64;
                for v in &mut out {
                    *v = (*v - m).exp();
                    sum += *v;
                }
                if sum > 0.0 && sum.is_finite() {
                    for v in &mut out {
                        *v /= sum;
                    }
                }
            }
        }
    }
    out
}

fn assert_bits_eq(actual: &[f64], expected: &[f64], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(
            a.to_bits(),
            e.to_bits(),
            "{label}: 0-ULP mismatch at idx={i} (actual={a:?} [0x{:016x}], expected={e:?} [0x{:016x}])",
            a.to_bits(),
            e.to_bits()
        );
    }
}

fn assert_pred_eq(actual: &[f64], expected: &[f64], uses_exp_transform: bool, label: &str) {
    #[cfg(miri)]
    if uses_exp_transform {
        assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
        for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
            let tol = 1e-12 * e.abs().max(1.0);
            assert!(
                (a - e).abs() <= tol,
                "{label}: Miri transcendental mismatch at idx={i} (actual={a:?}, expected={e:?})"
            );
        }
        return;
    }
    if uses_exp_transform {
        assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
        for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
            let ulp_diff = a.to_bits().abs_diff(e.to_bits());
            assert!(
                ulp_diff <= 4,
                "{label}: transcendental ULP mismatch ({ulp_diff} > 4) at idx={i} (actual={a:?} [0x{:016x}], expected={e:?} [0x{:016x}])",
                a.to_bits(),
                e.to_bits()
            );
        }
        return;
    }
    assert_bits_eq(actual, expected, label);
}

fn to_col_major<T: Copy>(rm: &[T], n_rows: usize, n_cols: usize, stride: usize, pad: T) -> Vec<T> {
    let mut cm = vec![pad; n_cols * stride];
    for r in 0..n_rows {
        for c in 0..n_cols {
            cm[c * stride + r] = rm[r * n_cols + c];
        }
    }
    cm
}

fn to_csr_f32(rm: &[f32], n_rows: usize, n_cols: usize) -> (Vec<usize>, Vec<u32>, Vec<f32>) {
    let mut indptr = Vec::with_capacity(n_rows + 1);
    let mut indices = Vec::new();
    let mut values = Vec::new();
    indptr.push(0);
    for r in 0..n_rows {
        for c in 0..n_cols {
            let v = rm[r * n_cols + c];
            if v != 0.0 || v.is_nan() {
                indices.push(c as u32);
                values.push(v);
            }
        }
        indptr.push(indices.len());
    }
    (indptr, indices, values)
}

fn to_csr_f64(rm: &[f64], n_rows: usize, n_cols: usize) -> (Vec<usize>, Vec<u32>, Vec<f64>) {
    let mut indptr = Vec::with_capacity(n_rows + 1);
    let mut indices = Vec::new();
    let mut values = Vec::new();
    indptr.push(0);
    for r in 0..n_rows {
        for c in 0..n_cols {
            let v = rm[r * n_cols + c];
            if v != 0.0 || v.is_nan() {
                indices.push(c as u32);
                values.push(v);
            }
        }
        indptr.push(indices.len());
    }
    (indptr, indices, values)
}

#[allow(clippy::too_many_arguments)]
fn build_oblivious_numerical_tree(
    rng: &mut Xoshiro256PlusPlus,
    n_features: usize,
    depth: usize,
    leaf_dim: u32,
    thresholds: &[f64],
    leaf_scale: f64,
    allow_strict_lt: bool,
    allow_default_right: bool,
    with_empty_cells: bool,
) -> ObliviousTree {
    let mut splits = Vec::with_capacity(depth);
    for lvl in 0..depth {
        let feat = ((rng.next_u64() as usize) % n_features) as u32;
        let thresh = thresholds[(rng.next_u64() as usize) % thresholds.len()];
        let default_left = if allow_default_right {
            (rng.next_u64() & 1) == 0
        } else {
            true
        };
        let strict_lt = allow_strict_lt && ((lvl + (rng.next_u64() as usize)) & 1) == 1;
        splits.push(ObliviousSplit::numerical_with_flags(
            feat,
            thresh,
            default_left,
            strict_lt,
            false,
        ));
    }
    let num_leaves = 1usize << depth;
    let mut leaves = Vec::with_capacity(num_leaves * (leaf_dim as usize));
    for i in 0..num_leaves * (leaf_dim as usize) {
        let v = if i % 19 == 0 {
            -0.0_f64
        } else {
            (rng.next_f64() - 0.5) * 2.0 * leaf_scale
        };
        leaves.push(v);
    }
    let stats = if with_empty_cells {
        let mut s = Vec::with_capacity(num_leaves);
        for l in 0..num_leaves {
            if l == 0 || (l & 1) == 0 {
                s.push(ObliviousLeafStat {
                    sum_hess: 1.5 + (l as f64) * 0.25,
                    sample_count: 3,
                });
            } else {
                s.push(ObliviousLeafStat {
                    sum_hess: 0.0,
                    sample_count: 0,
                });
            }
        }
        Some(s)
    } else {
        None
    };
    ObliviousTree::try_new(
        n_features,
        &splits,
        &leaves,
        leaf_dim,
        Vec::new(),
        stats,
        None,
    )
    .unwrap()
}

fn build_vector_flat_tree(
    rng: &mut Xoshiro256PlusPlus,
    n_features: usize,
    depth: usize,
    leaf_dim: u32,
    thresholds: &[f64],
    leaf_scale: f64,
    skewed: bool,
) -> FlatTree {
    if depth == 0 {
        let vals: Vec<f64> = (0..leaf_dim)
            .map(|_| (rng.next_f64() - 0.5) * 2.0 * leaf_scale)
            .collect();
        return FlatTree::try_vector_stump(n_features, &vals, None).unwrap();
    }
    struct Temp {
        is_leaf: bool,
        feat: u32,
        thresh: f64,
        def_left: bool,
        strict_lt: bool,
        left: usize,
        right: usize,
        depth: usize,
    }
    let mut nodes = vec![Temp {
        is_leaf: true,
        feat: 0,
        thresh: 0.0,
        def_left: true,
        strict_lt: false,
        left: 0,
        right: 0,
        depth: 0,
    }];
    let mut cursor = 0usize;
    while cursor < nodes.len() {
        let d = nodes[cursor].depth;
        if d < depth {
            let expand = if skewed {
                cursor == 0 || d == 0 || (cursor % 3 != 1 && nodes.len() < 160)
            } else {
                d < 6 || (cursor.is_multiple_of(4) && nodes.len() < 240)
            };
            if expand {
                let left = nodes.len();
                let right = left + 1;
                nodes[cursor].is_leaf = false;
                nodes[cursor].feat = ((rng.next_u64() as usize) % n_features) as u32;
                nodes[cursor].thresh = thresholds[(rng.next_u64() as usize) % thresholds.len()];
                nodes[cursor].def_left = (rng.next_u64() & 1) == 0;
                nodes[cursor].strict_lt = (rng.next_u64() & 1) == 1;
                nodes[cursor].left = left;
                nodes[cursor].right = right;
                for _ in 0..2 {
                    nodes.push(Temp {
                        is_leaf: true,
                        feat: 0,
                        thresh: 0.0,
                        def_left: true,
                        strict_lt: false,
                        left: 0,
                        right: 0,
                        depth: d + 1,
                    });
                }
            }
        }
        cursor += 1;
    }
    while nodes.iter().map(|n| n.depth).max().unwrap_or(0) < depth {
        let deepest = nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| n.is_leaf)
            .max_by_key(|(_, n)| n.depth)
            .map(|(i, _)| i)
            .unwrap();
        let d = nodes[deepest].depth;
        let left = nodes.len();
        let right = left + 1;
        nodes[deepest].is_leaf = false;
        nodes[deepest].feat = ((rng.next_u64() as usize) % n_features) as u32;
        nodes[deepest].thresh = thresholds[(rng.next_u64() as usize) % thresholds.len()];
        nodes[deepest].def_left = (rng.next_u64() & 1) == 0;
        nodes[deepest].strict_lt = (rng.next_u64() & 1) == 1;
        nodes[deepest].left = left;
        nodes[deepest].right = right;
        for _ in 0..2 {
            nodes.push(Temp {
                is_leaf: true,
                feat: 0,
                thresh: 0.0,
                def_left: true,
                strict_lt: false,
                left: 0,
                right: 0,
                depth: d + 1,
            });
        }
    }

    let mut leaf_id = 0u32;
    let flat: Vec<TreeNode> = nodes
        .iter()
        .map(|n| {
            let du8 = n.depth.min(usize::from(u8::MAX)) as u8;
            if n.is_leaf {
                let id = leaf_id;
                leaf_id += 1;
                TreeNode::leaf(0.0, id, du8)
            } else {
                TreeNode::numerical_split_with_flags(
                    n.feat,
                    n.thresh,
                    n.left as u32,
                    n.right as u32,
                    n.def_left,
                    n.strict_lt,
                    false,
                    du8,
                )
            }
        })
        .collect();
    let num_leaves = leaf_id as usize;
    let mut slab = Vec::with_capacity(num_leaves * (leaf_dim as usize));
    for i in 0..num_leaves * (leaf_dim as usize) {
        slab.push(if i % 17 == 0 {
            -0.0_f64
        } else {
            (rng.next_f64() - 0.5) * 2.0 * leaf_scale
        });
    }
    FlatTree::try_new_vector(n_features, &flat, leaf_dim, Some(&slab), None, Vec::new()).unwrap()
}

/// Verifies `ObliviousTree` across depths `D in {0, 1, 4, 6, 8, 12}`, dims `K in {1, 2, 4, 7}`,
/// scalar + classic multi-output + vector-leaf modes, all 4 `PostTransform`s, all 6 `RowBlockView`
/// layouts (including strided `ColMajor` with `±inf` padding), `0`-ULP `single == seq == 1T ==
/// 4T == 14T == oracle`, AND `0`-ULP parity against `to_flat_tree()` conversion!
#[test]
fn oblivious_all_depths_dims_layouts_and_threads_zero_ulp_oracle() {
    let _guard = shared_test_guard();
    let mut rng = Xoshiro256PlusPlus::from_seed(0x0B11_F105_0000_0001_u64);
    const N_COLS: usize = 12;
    let thresholds = vec![
        -3.25,
        -1.0,
        -1.0e-7,
        -0.0,
        0.0,
        1.0e-7,
        0.5,
        1.75,
        3.25,
        f64::INFINITY,
    ];
    let depths: &[usize] = if cfg!(miri) {
        &[0, 1, 4, 6, 8]
    } else {
        &[0, 1, 4, 6, 8, 12]
    };

    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(if cfg!(miri) { 2 } else { 4 }).unwrap();
    let pool14 = ThreadPool::new(if cfg!(miri) { 3 } else { 14 }).unwrap();

    let batch_sizes: &[usize] = if cfg!(miri) {
        &[1, 7, 16, 17, 35]
    } else {
        &[1, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 131, 517]
    };
    let max_b = *batch_sizes.iter().max().unwrap();
    let mut x32_full = vec![0.0_f32; max_b * N_COLS];
    for r in 0..max_b {
        for c in 0..N_COLS {
            let u = rng.next_u64();
            x32_full[r * N_COLS + c] = if (u & 15) == 0 {
                f32::NAN
            } else if (u & 31) == 1 {
                -0.0_f32
            } else if (u & 31) == 2 {
                0.0_f32
            } else {
                ((rng.next_f64() - 0.5) * 8.0) as f32
            };
        }
    }
    let x64_full: Vec<f64> = x32_full.iter().map(|&v| f64::from(v)).collect();

    // Build ensembles:
    // 1. Scalar K=1 Identity & Sigmoid & Exp (mixed depths 0,1,4,6,8,12)
    // 2. Classic multi-output K=4, leaf_vector_dim=1 Softmax
    // 3. Vector-leaf K=2 Identity, K=4 Softmax, K=7 Softmax (raw & prob)
    let build_ob_ens = |rng: &mut Xoshiro256PlusPlus,
                        num_outputs: usize,
                        leaf_dim: u32,
                        post: PostTransform,
                        allow_dr: bool| {
        let mut trees = Vec::new();
        for (i, &d) in depths.iter().enumerate() {
            trees.push(build_oblivious_numerical_tree(
                rng,
                N_COLS,
                d,
                leaf_dim,
                &thresholds,
                0.2,
                true,
                allow_dr && (i & 1) == 1,
                d >= 4,
            ));
        }
        let tpi = num_outputs / (leaf_dim as usize);
        while !trees.len().is_multiple_of(tpi) {
            trees.push(build_oblivious_numerical_tree(
                rng,
                N_COLS,
                6,
                leaf_dim,
                &thresholds,
                0.2,
                true,
                allow_dr,
                false,
            ));
        }
        let base_scores: Vec<f64> = (0..num_outputs)
            .map(|c| -0.25 + 0.15 * (c as f64))
            .collect();
        TreeEnsemble::from_oblivious(N_COLS, base_scores, post, leaf_dim, trees).unwrap()
    };

    let mut cases: Vec<(TreeEnsemble, bool, &str)> = vec![
        (
            build_ob_ens(&mut rng, 1, 1, PostTransform::Identity, false),
            false,
            "Ob K=1 d=1 Identity all-def-left",
        ),
        (
            build_ob_ens(&mut rng, 1, 1, PostTransform::Sigmoid, true),
            false,
            "Ob K=1 d=1 Sigmoid mixed-def",
        ),
        (
            build_ob_ens(&mut rng, 4, 1, PostTransform::Softmax, true),
            false,
            "Ob K=4 d=1 classic Softmax",
        ),
        (
            build_ob_ens(&mut rng, 2, 2, PostTransform::Identity, true),
            false,
            "Ob K=2 d=2 vector-leaf Identity",
        ),
        (
            build_ob_ens(&mut rng, 4, 4, PostTransform::Softmax, true),
            false,
            "Ob K=4 d=4 vector-leaf Softmax",
        ),
    ];
    if !cfg!(miri) {
        cases.push((
            build_ob_ens(&mut rng, 1, 1, PostTransform::Exp, true),
            false,
            "Ob K=1 d=1 Exp",
        ));
        cases.push((
            build_ob_ens(&mut rng, 7, 7, PostTransform::Softmax, true),
            false,
            "Ob K=7 d=7 vector-leaf Softmax",
        ));
        cases.push((
            build_ob_ens(&mut rng, 7, 7, PostTransform::Softmax, false),
            true,
            "Ob K=7 d=7 vector-leaf RawMargin",
        ));
    }

    for (ens, raw_margin, label) in &cases {
        let k = ens.num_outputs();
        let uses_exp = !*raw_margin && ens.post_transform() != PostTransform::Identity;

        // Also build materialized `to_flat_tree()` mirror ensemble (skip D=12 under Miri).
        let flat_mirror = if !cfg!(miri) || ens.max_depth() <= 6 {
            let flat_trees: Vec<FlatTree> = ens
                .oblivious_trees()
                .unwrap()
                .iter()
                .map(|t| t.to_flat_tree().unwrap())
                .collect();
            Some(
                TreeEnsemble::try_new_with_leaf_dim(
                    N_COLS,
                    ens.base_scores().to_vec(),
                    ens.post_transform(),
                    ens.leaf_vector_dim(),
                    flat_trees,
                )
                .unwrap(),
            )
        } else {
            None
        };

        for &b in batch_sizes {
            let x32 = &x32_full[..b * N_COLS];
            let x64 = &x64_full[..b * N_COLS];

            let mut oracle = vec![0.0_f64; b * k];
            let mut single_buf = vec![0.0_f64; k];
            for r in 0..b {
                let row32 = &x32[r * N_COLS..(r + 1) * N_COLS];
                let row64 = &x64[r * N_COLS..(r + 1) * N_COLS];
                let exp_row =
                    oracle_eval_ensemble_row_range(ens, row64, 0..ens.num_trees(), *raw_margin);
                oracle[r * k..(r + 1) * k].copy_from_slice(&exp_row);
                if *raw_margin {
                    ens.predict_row_raw_f32_into(row32, &mut single_buf)
                        .unwrap();
                } else {
                    ens.predict_row_f32_into(row32, &mut single_buf).unwrap();
                }
                assert_pred_eq(
                    &single_buf,
                    &exp_row,
                    uses_exp,
                    &format!("{label} B={b} single f32"),
                );
                if *raw_margin {
                    ens.predict_row_raw_f64_into(row64, &mut single_buf)
                        .unwrap();
                } else {
                    ens.predict_row_f64_into(row64, &mut single_buf).unwrap();
                }
                assert_pred_eq(
                    &single_buf,
                    &exp_row,
                    uses_exp,
                    &format!("{label} B={b} single f64"),
                );
                if k == 1 {
                    let s32 = if *raw_margin {
                        ens.predict_row_raw_f32(row32).unwrap()
                    } else {
                        ens.predict_row_f32(row32).unwrap()
                    };
                    assert_pred_eq(
                        &[s32],
                        &exp_row,
                        uses_exp,
                        &format!("{label} B={b} scalar f32"),
                    );
                }
            }

            let rm32 = RowMajorView::try_new(x32, b, N_COLS).unwrap();
            let rm64 = RowMajorView::try_new(x64, b, N_COLS).unwrap();
            let cm32_packed_buf = to_col_major(x32, b, N_COLS, b, 0.0_f32);
            let cm32_packed = ColMajorView::try_new(&cm32_packed_buf, b, N_COLS).unwrap();
            let cm32_strided_buf = to_col_major(x32, b, N_COLS, b + 5, f32::INFINITY);
            let cm32_strided =
                ColMajorView::try_new_strided(&cm32_strided_buf, b, N_COLS, b + 5).unwrap();
            let cm64_packed_buf = to_col_major(x64, b, N_COLS, b, 0.0_f64);
            let cm64_packed = ColMajorView::try_new(&cm64_packed_buf, b, N_COLS).unwrap();
            let cm64_strided_buf = to_col_major(x64, b, N_COLS, b + 5, f64::NEG_INFINITY);
            let cm64_strided =
                ColMajorView::try_new_strided(&cm64_strided_buf, b, N_COLS, b + 5).unwrap();
            let (ind32, idx32, val32) = to_csr_f32(x32, b, N_COLS);
            let csr32 = CsrView::try_new(b, N_COLS, &ind32, &idx32, &val32).unwrap();
            let (ind64, idx64, val64) = to_csr_f64(x64, b, N_COLS);
            let csr64 = CsrView::try_new(b, N_COLS, &ind64, &idx64, &val64).unwrap();

            let mut out_seq = vec![0.0_f64; b * k];
            let mut out_1t = vec![0.0_f64; b * k];
            let mut out_4t = vec![0.0_f64; b * k];
            let mut out_14t = vec![0.0_f64; b * k];

            for (vname, view) in [
                ("RowMajorF32", RowBlockView::from(rm32)),
                ("RowMajorF64", RowBlockView::from(rm64)),
                ("ColMajorF32-packed", RowBlockView::from(cm32_packed)),
                ("ColMajorF32-strided", RowBlockView::from(cm32_strided)),
                ("ColMajorF64-packed", RowBlockView::from(cm64_packed)),
                ("ColMajorF64-strided", RowBlockView::from(cm64_strided)),
                ("CsrF32", RowBlockView::from(csr32)),
                ("CsrF64", RowBlockView::from(csr64)),
            ] {
                ens.predict_block_seq_into(view, *raw_margin, &mut out_seq)
                    .unwrap();
                ens.predict_block_into(view, *raw_margin, &mut out_1t, &pool1)
                    .unwrap();
                ens.predict_block_into(view, *raw_margin, &mut out_4t, &pool4)
                    .unwrap();
                ens.predict_block_into(view, *raw_margin, &mut out_14t, &pool14)
                    .unwrap();

                let tag = format!("{label} B={b} {vname}");
                assert_pred_eq(&out_seq, &oracle, uses_exp, &format!("{tag} seq"));
                assert_pred_eq(&out_1t, &oracle, uses_exp, &format!("{tag} 1T"));
                assert_pred_eq(&out_4t, &oracle, uses_exp, &format!("{tag} 4T"));
                assert_pred_eq(&out_14t, &oracle, uses_exp, &format!("{tag} 14T"));
            }

            if let Some(ref flat_ens) = flat_mirror {
                let mut flat_out = vec![0.0_f64; b * k];
                flat_ens
                    .predict_block_seq_into(RowBlockView::from(rm32), *raw_margin, &mut flat_out)
                    .unwrap();
                assert_pred_eq(
                    &out_seq,
                    &flat_out,
                    uses_exp,
                    &format!("{label} B={b} oblivious == to_flat_tree"),
                );
            }
        }
    }
}

/// Tests all 5 `ObliviousSplit` flags (`DEFAULT_LEFT`, `CATEGORICAL`, `STRICT_LT`,
/// `ZERO_AS_MISSING`, `CAT_RIGHT_BITSET`), adversarial `f32`/`f64` Galois narrowing boundaries
/// (`1e-50..1e13`, subnormals, `-0.0`, `+inf` thresholds, all-`NaN` columns), empty symmetric cells,
/// and deterministic earliest-row `±inf` & fractional-categorical error reporting!
#[test]
fn oblivious_adversarial_flags_narrowing_and_errors_oracle() {
    let _guard = shared_test_guard();
    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(if cfg!(miri) { 2 } else { 4 }).unwrap();

    // 1. Adversarial Galois f64->f32 threshold narrowing on ObliviousTree across scales 1e-50..1e13.
    let anchors: &[f32] = &[
        -f32::MAX,
        -1.0e8_f32,
        -1.0_f32,
        -f32::MIN_POSITIVE,
        -f32::from_bits(1),
        -0.0_f32,
        0.0_f32,
        f32::from_bits(1),
        f32::MIN_POSITIVE,
        1.0_f32,
        1.0e8_f32,
        f32::MAX,
    ];
    let mut thresholds = vec![
        -f64::MAX,
        -1.0e50_f64,
        -1.0e13_f64,
        -1.0e-50_f64,
        -0.0_f64,
        0.0_f64,
        1.0e-50_f64,
        1.0e-9_f64,
        1.0e13_f64,
        1.0e50_f64,
        f64::INFINITY,
    ];
    for &a in anchors {
        let af = f64::from(a);
        thresholds.push(af);
        if af.is_finite() {
            thresholds.push(af.next_down());
            thresholds.push(af.next_up());
            if a.is_finite() && a != f32::MAX {
                let up = f64::from(a.next_up());
                let mid = af + (up - af) * 0.25;
                if mid.is_finite() {
                    thresholds.push(mid);
                }
            }
        }
    }
    let mut val_pool: Vec<f32> = Vec::new();
    for &a in anchors {
        val_pool.push(a);
        if a != f32::MIN {
            val_pool.push(a.next_down());
        }
        if a != f32::MAX {
            val_pool.push(a.next_up());
        }
    }
    val_pool.push(f32::NAN);

    const N_COLS: usize = 8;
    let n_rows: usize = if cfg!(miri) { 41 } else { 275 };
    let mut rng = Xoshiro256PlusPlus::from_seed(0xAD7E_5A21_0B11_0002_u64);
    let mut x32 = vec![0.0_f32; n_rows * N_COLS];
    for r in 0..n_rows {
        for c in 0..N_COLS {
            x32[r * N_COLS + c] = if c == 6 {
                f32::NAN
            } else if c == 7 {
                -0.0_f32
            } else {
                val_pool[(r * 7 + c * 11 + (rng.next_u64() as usize)) % val_pool.len()]
            };
        }
    }
    let x64: Vec<f64> = x32.iter().map(|&v| f64::from(v)).collect();

    let scales: &[f64] = if cfg!(miri) {
        &[1.0]
    } else {
        &[1.0e-50, 1.0e-9, 1.0, 1.0e8, 1.0e13]
    };
    let rm32 = RowMajorView::try_new(&x32, n_rows, N_COLS).unwrap();
    let cm32_buf = to_col_major(&x32, n_rows, N_COLS, n_rows + 3, f32::INFINITY);
    let cm32 = ColMajorView::try_new_strided(&cm32_buf, n_rows, N_COLS, n_rows + 3).unwrap();

    for &scale in scales {
        let trees = vec![
            build_oblivious_numerical_tree(
                &mut rng,
                N_COLS,
                6,
                1,
                &thresholds,
                scale,
                true,
                true,
                true,
            ),
            build_oblivious_numerical_tree(
                &mut rng,
                N_COLS,
                8,
                1,
                &thresholds,
                scale,
                true,
                false,
                true,
            ),
        ];
        let ens = TreeEnsemble::from_oblivious(
            N_COLS,
            vec![0.125 * scale],
            PostTransform::Identity,
            1,
            trees,
        )
        .unwrap();
        let mut oracle = vec![0.0_f64; n_rows];
        for r in 0..n_rows {
            oracle[r] = oracle_eval_ensemble_row_range(
                &ens,
                &x64[r * N_COLS..(r + 1) * N_COLS],
                0..ens.num_trees(),
                true,
            )[0];
        }
        let mut o_rm_seq = vec![0.0_f64; n_rows];
        let mut o_rm_nt = vec![0.0_f64; n_rows];
        let mut o_cm_seq = vec![0.0_f64; n_rows];
        let mut o_cm_nt = vec![0.0_f64; n_rows];
        ens.predict_block_seq_into(RowBlockView::from(rm32), true, &mut o_rm_seq)
            .unwrap();
        ens.predict_block_into(RowBlockView::from(rm32), true, &mut o_rm_nt, &pool4)
            .unwrap();
        ens.predict_block_seq_into(RowBlockView::from(cm32), true, &mut o_cm_seq)
            .unwrap();
        ens.predict_block_into(RowBlockView::from(cm32), true, &mut o_cm_nt, &pool4)
            .unwrap();
        assert_bits_eq(&o_rm_seq, &oracle, "ob adversarial rm32 seq");
        assert_bits_eq(&o_rm_nt, &oracle, "ob adversarial rm32 4T");
        assert_bits_eq(&o_cm_seq, &oracle, "ob adversarial cm32 seq");
        assert_bits_eq(&o_cm_nt, &oracle, "ob adversarial cm32 4T");
    }

    // 2. All 5 split flags together in one ObliviousTree (K=3 vector-leaf) + mixed fast-numerical tree:
    // Level 0: STRICT_LT + default_right on feat 0
    // Level 1: ZERO_AS_MISSING + default_left on feat 1
    // Level 2: CATEGORICAL (left-going, 2 words covering codes 0..127) + default_right on feat 2
    // Level 3: CAT_RIGHT_BITSET (right-going, 1 word) + default_left on feat 3
    let bitsets = vec![
        (1u64 << 1) | (1u64 << 5), // word 0 of level 2 (left-going)
        1u64 << 6,                 // word 1 of level 2 -> code 70 goes left
        (1u64 << 2) | (1u64 << 4), // word 0 of level 3 (right-going)
    ];
    let splits = vec![
        ObliviousSplit::numerical_with_flags(0, 1.0, false, true, false),
        ObliviousSplit::numerical_with_flags(1, -0.5, true, false, true),
        ObliviousSplit::categorical(2, 0, 2, false),
        ObliviousSplit::categorical_right_bitset(3, 2, 1, true),
    ];
    let n_leaves = 1usize << splits.len();
    let k = 3usize;
    let leaves: Vec<f64> = (0..n_leaves * k)
        .map(|i| -1.5 + 0.13 * (i as f64))
        .collect();
    let leaf_stats: Vec<ObliviousLeafStat> = (0..n_leaves)
        .map(|l| {
            if l % 3 == 0 {
                ObliviousLeafStat {
                    sum_hess: 0.0,
                    sample_count: 0,
                }
            } else {
                ObliviousLeafStat {
                    sum_hess: (l as f64) + 1.0,
                    sample_count: 2,
                }
            }
        })
        .collect();
    let ob_flags = ObliviousTree::try_new(
        4,
        &splits,
        &leaves,
        k as u32,
        bitsets,
        Some(leaf_stats),
        None,
    )
    .unwrap();
    // Scalar single-output predict_row must fail closed on K=3 vector-leaf oblivious tree.
    assert!(matches!(
        ob_flags.predict_row_f64(&[0.0, 0.0, 1.0, 2.0]),
        Err(ArborError::ShapeMismatch {
            expected: 1,
            actual: 3,
            ..
        })
    ));

    let ob_fast = build_oblivious_numerical_tree(
        &mut rng,
        4,
        4,
        k as u32,
        &[-1.0, 0.0, 1.0],
        0.5,
        true,
        true,
        false,
    );
    let ens_mixed = TreeEnsemble::from_oblivious(
        4,
        vec![0.1, -0.2, 0.3],
        PostTransform::Identity,
        k as u32,
        vec![ob_fast, ob_flags.clone()],
    )
    .unwrap();

    let z_thr = LGB_ZERO_AS_MISSING_THRESHOLD;
    let rows_f64: Vec<[f64; 4]> = vec![
        [1.0_f64.next_down(), 0.0, 1.0, 2.0], // strict_lt left, zero_as_missing left, cat left, cat_right right
        [1.0, -0.0, 70.0, 4.0], // strict_lt right, -0.0 missing left, cat word1 left, cat_right right
        [f64::NAN, z_thr, 2.0, 99.0], // NaN def_right, z_thr missing left, cat right, cat_right OOB->left
        [0.5, z_thr.next_up(), -1.0, -3.0], // strict_lt left, non-missing > -0.5 right, neg cat def_right, neg cat_right->left
        [2.0, -z_thr.next_up(), 200.0, f64::NAN], // strict_lt right, -z_thr.next_up > -0.5 right, OOB cat def_right, NaN def_left
        [-1.0, -1.0, f64::NAN, 0.0],              // all normal + NaN cat def_right
    ];
    let n_flag_rows = rows_f64.len();
    let flat_f64: Vec<f64> = rows_f64.iter().flatten().copied().collect();
    let mut oracle = vec![0.0_f64; n_flag_rows * k];
    for r in 0..n_flag_rows {
        let exp = oracle_eval_ensemble_row_range(&ens_mixed, &rows_f64[r], 0..2, true);
        oracle[r * k..(r + 1) * k].copy_from_slice(&exp);
        let mut single = vec![0.0_f64; k];
        ens_mixed
            .predict_row_raw_f64_into(&rows_f64[r], &mut single)
            .unwrap();
        assert_bits_eq(&single, &exp, "ob flags single f64");
    }
    let rm_flags = RowMajorView::try_new(&flat_f64, n_flag_rows, 4).unwrap();
    let cm_flags_buf = to_col_major(&flat_f64, n_flag_rows, 4, n_flag_rows + 2, f64::INFINITY);
    let cm_flags =
        ColMajorView::try_new_strided(&cm_flags_buf, n_flag_rows, 4, n_flag_rows + 2).unwrap();
    let (ind, idx, val) = to_csr_f64(&flat_f64, n_flag_rows, 4);
    let csr_flags = CsrView::try_new(n_flag_rows, 4, &ind, &idx, &val).unwrap();
    for view in [
        RowBlockView::from(rm_flags),
        RowBlockView::from(cm_flags),
        RowBlockView::from(csr_flags),
    ] {
        let mut o_seq = vec![0.0_f64; n_flag_rows * k];
        let mut o_1t = vec![0.0_f64; n_flag_rows * k];
        let mut o_4t = vec![0.0_f64; n_flag_rows * k];
        ens_mixed
            .predict_block_seq_into(view, true, &mut o_seq)
            .unwrap();
        ens_mixed
            .predict_block_into(view, true, &mut o_1t, &pool1)
            .unwrap();
        ens_mixed
            .predict_block_into(view, true, &mut o_4t, &pool4)
            .unwrap();
        assert_bits_eq(&o_seq, &oracle, "ob flags seq");
        assert_bits_eq(&o_1t, &oracle, "ob flags 1T");
        assert_bits_eq(&o_4t, &oracle, "ob flags 4T");
    }

    // Verify `to_flat_tree()` matches `ob_flags` on every row.
    let flat_from_ob = ob_flags.to_flat_tree().unwrap();
    let mut ob_v = vec![0.0_f64; k];
    let mut fl_v = vec![0.0_f64; k];
    for row in &rows_f64 {
        ob_flags.predict_row_f64_into(row, &mut ob_v).unwrap();
        flat_from_ob.predict_row_f64_into(row, &mut fl_v).unwrap();
        assert_bits_eq(&ob_v, &fl_v, "ob_flags vs to_flat_tree");
        assert_eq!(
            ob_flags.predict_leaf_f64(row).unwrap(),
            flat_from_ob.predict_leaf_f64(row).unwrap()
        );
    }

    // 3. Deterministic earliest-row fractional categorical rejection across seq / 1T / 4T.
    let mut bad_cat = flat_f64.clone();
    bad_cat[2 * 4 + 2] = 1.5; // row 2, feat 2
    bad_cat[5 * 4 + 3] = 2.25; // row 5, feat 3
    let bad_view = RowBlockView::from(RowMajorView::try_new(&bad_cat, n_flag_rows, 4).unwrap());
    let mut out_err = vec![0.0_f64; n_flag_rows * k];
    for res in [
        ens_mixed.predict_block_seq_into(bad_view, true, &mut out_err),
        ens_mixed.predict_block_into(bad_view, true, &mut out_err, &pool1),
        ens_mixed.predict_block_into(bad_view, true, &mut out_err, &pool4),
    ] {
        match res {
            Err(ArborError::InvalidData { reason, .. }) => {
                assert!(
                    reason.contains("row 2") && reason.contains("feature 2"),
                    "expected earliest row 2 feature 2 error, got: {reason}"
                );
            }
            other => panic!("expected InvalidData for fractional category, got {other:?}"),
        }
    }

    // 4. Deterministic earliest `(row, col)` `±inf` rejection across seq / 1T / 4T.
    let mut bad_inf = flat_f64.clone();
    bad_inf[4 + 3] = f64::NEG_INFINITY;
    bad_inf[4 * 4] = f64::INFINITY;
    let inf_view = RowBlockView::from(RowMajorView::try_new(&bad_inf, n_flag_rows, 4).unwrap());
    for res in [
        ens_mixed.predict_block_seq_into(inf_view, true, &mut out_err),
        ens_mixed.predict_block_into(inf_view, true, &mut out_err, &pool1),
        ens_mixed.predict_block_into(inf_view, true, &mut out_err, &pool4),
    ] {
        assert!(matches!(
            res,
            Err(ArborError::InvalidFloat { index: 7, .. })
        ));
    }
}

/// Verifies vector-leaf `FlatTree` (`K in {2, 4, 7}`) across depths `0..=10`, categorical +
/// numerical trees, all 6 `RowBlockView` layouts (including strided & wide `ColMajor`), and
/// `0`-ULP `single == seq == 1T == 4T == 14T == oracle`.
#[test]
fn vector_leaf_flat_tree_all_dims_depths_layouts_and_threads_zero_ulp_oracle() {
    let _guard = shared_test_guard();
    let mut rng = Xoshiro256PlusPlus::from_seed(0xF1A7_7EC7_0000_0003_u64);
    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(if cfg!(miri) { 2 } else { 4 }).unwrap();
    let pool14 = ThreadPool::new(if cfg!(miri) { 3 } else { 14 }).unwrap();

    const N_COLS: usize = 10;
    let thresholds = vec![-2.5, -0.75, -0.0, 0.0, 0.5, 1.5, 2.5, f64::INFINITY];
    let ks: &[u32] = if cfg!(miri) { &[2, 4] } else { &[2, 4, 7] };
    let depths: &[usize] = if cfg!(miri) {
        &[0, 1, 4, 6, 8]
    } else {
        &[0, 1, 3, 6, 6, 7, 8, 10]
    };
    let batch_sizes: &[usize] = if cfg!(miri) {
        &[1, 7, 16, 35]
    } else {
        &[1, 7, 16, 32, 64, 65, 131, 520]
    };
    let max_b = *batch_sizes.iter().max().unwrap();
    let mut x32_full = vec![0.0_f32; max_b * N_COLS];
    for v in &mut x32_full {
        let u = rng.next_u64();
        *v = if (u & 15) == 0 {
            f32::NAN
        } else if (u & 31) == 1 {
            -0.0_f32
        } else {
            ((rng.next_f64() - 0.5) * 6.0) as f32
        };
    }
    let x64_full: Vec<f64> = x32_full.iter().map(|&v| f64::from(v)).collect();

    for &k in ks {
        let k_usize = k as usize;
        let trees: Vec<FlatTree> = depths
            .iter()
            .enumerate()
            .map(|(i, &d)| {
                build_vector_flat_tree(&mut rng, N_COLS, d, k, &thresholds, 0.25, (i & 1) == 1)
            })
            .collect();

        // Scalar single-output `FlatTree::predict_row_{f32,f64}` must reject vector-leaf trees.
        assert!(matches!(
            trees[0].predict_row_f32(&x32_full[..N_COLS]),
            Err(ArborError::ShapeMismatch { expected: 1, actual, .. }) if actual == k_usize
        ));
        assert!(matches!(
            trees[0].predict_row_f64(&x64_full[..N_COLS]),
            Err(ArborError::ShapeMismatch { expected: 1, actual, .. }) if actual == k_usize
        ));
        let mut single_tree_out = vec![0.0_f64; k_usize];
        trees[1]
            .predict_row_f64_into(&x64_full[..N_COLS], &mut single_tree_out)
            .unwrap();
        let expected_lid = oracle_eval_flat_leaf(&trees[1], &x64_full[..N_COLS]);
        assert_bits_eq(
            &single_tree_out,
            trees[1].leaf_value_slice(expected_lid).unwrap(),
            "FlatTree::predict_row_f64_into",
        );

        let post = if k >= 3 {
            PostTransform::Softmax
        } else {
            PostTransform::Identity
        };
        let base_scores: Vec<f64> = (0..k_usize).map(|c| -0.2 + 0.1 * (c as f64)).collect();
        let ens = TreeEnsemble::try_new_with_leaf_dim(N_COLS, base_scores, post, k, trees).unwrap();
        let uses_exp = post != PostTransform::Identity;

        for &b in batch_sizes {
            let x32 = &x32_full[..b * N_COLS];
            let x64 = &x64_full[..b * N_COLS];
            let mut oracle = vec![0.0_f64; b * k_usize];
            let mut single_buf = vec![0.0_f64; k_usize];
            for r in 0..b {
                let row32 = &x32[r * N_COLS..(r + 1) * N_COLS];
                let row64 = &x64[r * N_COLS..(r + 1) * N_COLS];
                let exp = oracle_eval_ensemble_row_range(&ens, row64, 0..ens.num_trees(), false);
                oracle[r * k_usize..(r + 1) * k_usize].copy_from_slice(&exp);
                ens.predict_row_f32_into(row32, &mut single_buf).unwrap();
                assert_pred_eq(&single_buf, &exp, uses_exp, "vec-flat single f32");
                ens.predict_row_f64_into(row64, &mut single_buf).unwrap();
                assert_pred_eq(&single_buf, &exp, uses_exp, "vec-flat single f64");
            }

            let rm32 = RowMajorView::try_new(x32, b, N_COLS).unwrap();
            let rm64 = RowMajorView::try_new(x64, b, N_COLS).unwrap();
            let cm32_buf = to_col_major(x32, b, N_COLS, b + 5, f32::INFINITY);
            let cm32 = ColMajorView::try_new_strided(&cm32_buf, b, N_COLS, b + 5).unwrap();
            let cm64_buf = to_col_major(x64, b, N_COLS, b + 5, f64::NEG_INFINITY);
            let cm64 = ColMajorView::try_new_strided(&cm64_buf, b, N_COLS, b + 5).unwrap();
            let (ind32, idx32, val32) = to_csr_f32(x32, b, N_COLS);
            let csr32 = CsrView::try_new(b, N_COLS, &ind32, &idx32, &val32).unwrap();
            let (ind64, idx64, val64) = to_csr_f64(x64, b, N_COLS);
            let csr64 = CsrView::try_new(b, N_COLS, &ind64, &idx64, &val64).unwrap();

            let mut out_seq = vec![0.0_f64; b * k_usize];
            let mut out_1t = vec![0.0_f64; b * k_usize];
            let mut out_4t = vec![0.0_f64; b * k_usize];
            let mut out_14t = vec![0.0_f64; b * k_usize];

            for (vname, view) in [
                ("RowMajorF32", RowBlockView::from(rm32)),
                ("RowMajorF64", RowBlockView::from(rm64)),
                ("ColMajorF32-strided", RowBlockView::from(cm32)),
                ("ColMajorF64-strided", RowBlockView::from(cm64)),
                ("CsrF32", RowBlockView::from(csr32)),
                ("CsrF64", RowBlockView::from(csr64)),
            ] {
                ens.predict_block_seq_into(view, false, &mut out_seq)
                    .unwrap();
                ens.predict_block_into(view, false, &mut out_1t, &pool1)
                    .unwrap();
                ens.predict_block_into(view, false, &mut out_4t, &pool4)
                    .unwrap();
                ens.predict_block_into(view, false, &mut out_14t, &pool14)
                    .unwrap();
                let tag = format!("vec-flat K={k} B={b} {vname}");
                assert_pred_eq(&out_seq, &oracle, uses_exp, &format!("{tag} seq"));
                assert_pred_eq(&out_1t, &oracle, uses_exp, &format!("{tag} 1T"));
                assert_pred_eq(&out_4t, &oracle, uses_exp, &format!("{tag} 4T"));
                assert_pred_eq(&out_14t, &oracle, uses_exp, &format!("{tag} 14T"));
            }
        }
    }

    // Categorical + ZERO_AS_MISSING vector-leaf FlatTree (K=2).
    let cat_nodes = vec![
        TreeNode::categorical_split(0, 0, 1, 1, 2, true, 0),
        TreeNode::leaf(0.0, 0, 1),
        TreeNode::numerical_split_with_flags(1, 0.0, 3, 4, false, false, true, 1),
        TreeNode::leaf(0.0, 1, 2),
        TreeNode::leaf(0.0, 2, 2),
    ];
    let cat_tree = FlatTree::try_new_vector(
        2,
        &cat_nodes,
        2,
        Some(&[1.0, -1.0, 2.5, -2.5, 3.25, -3.25]),
        None,
        vec![1u64 << 0],
    )
    .unwrap();
    let ens_cat = TreeEnsemble::try_new_with_leaf_dim(
        2,
        vec![0.5, -0.5],
        PostTransform::Identity,
        2,
        vec![cat_tree],
    )
    .unwrap();
    let cat_x = vec![0.0_f64, 1.0, 1.0, 0.0, 1.0, -2.0, f64::NAN, 5.0];
    let rm_cat = RowMajorView::try_new(&cat_x, 4, 2).unwrap();
    let mut out_cat = vec![0.0_f64; 8];
    ens_cat
        .predict_block_into(RowBlockView::from(rm_cat), true, &mut out_cat, &pool4)
        .unwrap();
    let mut exp_cat = vec![0.0_f64; 8];
    for r in 0..4 {
        let e = oracle_eval_ensemble_row_range(&ens_cat, &cat_x[r * 2..r * 2 + 2], 0..1, true);
        exp_cat[r * 2..r * 2 + 2].copy_from_slice(&e);
    }
    assert_bits_eq(&out_cat, &exp_cat, "vec-flat categorical K=2");
}

/// Verifies Issue `#20` `TreeEnsemble::predict_leaf_matrix_{seq_,}into` and
/// `TreeEnsemble::predict_block_with_range_{seq_,}into` across `Flat` (scalar & vector-leaf)
/// and `Oblivious` (scalar & vector-leaf), matching `to_flat_tree()` and `truncate_trees(k)`
/// to `0` ULP!
#[test]
fn issue20_predict_leaf_matrix_and_range_zero_ulp_oracle() {
    let _guard = shared_test_guard();
    let mut rng = Xoshiro256PlusPlus::from_seed(0x0020_1EAF_2A96_0004_u64);
    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(if cfg!(miri) { 2 } else { 4 }).unwrap();
    let pool14 = ThreadPool::new(if cfg!(miri) { 3 } else { 14 }).unwrap();

    const N_COLS: usize = 8;
    let n_rows: usize = if cfg!(miri) { 37 } else { 263 };
    let thresholds = vec![-2.0, -0.5, 0.0, 0.5, 2.0, f64::INFINITY];
    let mut x32 = vec![0.0_f32; n_rows * N_COLS];
    for v in &mut x32 {
        let u = rng.next_u64();
        *v = if (u & 15) == 0 {
            f32::NAN
        } else if (u & 31) == 1 {
            -0.0_f32
        } else {
            ((rng.next_f64() - 0.5) * 6.0) as f32
        };
    }
    let x64: Vec<f64> = x32.iter().map(|&v| f64::from(v)).collect();

    let rm32 = RowMajorView::try_new(&x32, n_rows, N_COLS).unwrap();
    let rm64 = RowMajorView::try_new(&x64, n_rows, N_COLS).unwrap();
    let cm32_buf = to_col_major(&x32, n_rows, N_COLS, n_rows + 5, f32::INFINITY);
    let cm32 = ColMajorView::try_new_strided(&cm32_buf, n_rows, N_COLS, n_rows + 5).unwrap();
    let cm64_buf = to_col_major(&x64, n_rows, N_COLS, n_rows + 5, f64::NEG_INFINITY);
    let cm64 = ColMajorView::try_new_strided(&cm64_buf, n_rows, N_COLS, n_rows + 5).unwrap();
    let (ind32, idx32, val32) = to_csr_f32(&x32, n_rows, N_COLS);
    let csr32 = CsrView::try_new(n_rows, N_COLS, &ind32, &idx32, &val32).unwrap();
    let (ind64, idx64, val64) = to_csr_f64(&x64, n_rows, N_COLS);
    let csr64 = CsrView::try_new(n_rows, N_COLS, &ind64, &idx64, &val64).unwrap();

    // 1. Oblivious K=4 classic (tpi=4, 12 trees) + Oblivious K=4 vector-leaf (tpi=1, 6 trees)
    //    + their `to_flat_tree()` mirrors!
    let ob_classic_trees: Vec<ObliviousTree> = (0..12)
        .map(|i| {
            let d = [0, 1, 4, 6][i % 4];
            build_oblivious_numerical_tree(
                &mut rng,
                N_COLS,
                d,
                1,
                &thresholds,
                0.2,
                true,
                true,
                false,
            )
        })
        .collect();
    let flat_classic_trees: Vec<FlatTree> = ob_classic_trees
        .iter()
        .map(|t| t.to_flat_tree().unwrap())
        .collect();
    let ob_classic = TreeEnsemble::from_oblivious(
        N_COLS,
        vec![0.1, -0.2, 0.3, -0.4],
        PostTransform::Softmax,
        1,
        ob_classic_trees,
    )
    .unwrap();
    let flat_classic = TreeEnsemble::try_new_with_leaf_dim(
        N_COLS,
        vec![0.1, -0.2, 0.3, -0.4],
        PostTransform::Softmax,
        1,
        flat_classic_trees,
    )
    .unwrap();

    let ob_vec_trees: Vec<ObliviousTree> = (0..6)
        .map(|i| {
            let d = [0, 1, 4, 6, 8, 6][i];
            build_oblivious_numerical_tree(
                &mut rng,
                N_COLS,
                d,
                4,
                &thresholds,
                0.2,
                true,
                true,
                true,
            )
        })
        .collect();
    let flat_vec_trees: Vec<FlatTree> = ob_vec_trees
        .iter()
        .map(|t| t.to_flat_tree().unwrap())
        .collect();
    let ob_vec = TreeEnsemble::from_oblivious(
        N_COLS,
        vec![0.2, -0.1, 0.05, 0.3],
        PostTransform::Softmax,
        4,
        ob_vec_trees,
    )
    .unwrap();
    let flat_vec = TreeEnsemble::try_new_with_leaf_dim(
        N_COLS,
        vec![0.2, -0.1, 0.05, 0.3],
        PostTransform::Softmax,
        4,
        flat_vec_trees,
    )
    .unwrap();

    // Check `predict_leaf_matrix_{seq_,}into`: Oblivious == to_flat_tree() == oracle across all 6 layouts & 1T/4T/14T!
    for (name, ob_ens, fl_ens) in [
        ("classic K=4", &ob_classic, &flat_classic),
        ("vector K=4", &ob_vec, &flat_vec),
    ] {
        let nt = ob_ens.num_trees();
        let mut oracle_leaves = vec![0u32; n_rows * nt];
        for r in 0..n_rows {
            let row = &x64[r * N_COLS..(r + 1) * N_COLS];
            for (t, tree) in ob_ens.oblivious_trees().unwrap().iter().enumerate() {
                oracle_leaves[r * nt + t] = oracle_eval_oblivious_leaf(tree, row);
            }
        }
        let mut ob_seq = vec![0u32; n_rows * nt];
        let mut ob_1t = vec![0u32; n_rows * nt];
        let mut ob_4t = vec![0u32; n_rows * nt];
        let mut ob_14t = vec![0u32; n_rows * nt];
        let mut fl_seq = vec![0u32; n_rows * nt];
        let mut fl_4t = vec![0u32; n_rows * nt];

        for (vname, view) in [
            ("rm32", RowBlockView::from(rm32)),
            ("rm64", RowBlockView::from(rm64)),
            ("cm32", RowBlockView::from(cm32)),
            ("cm64", RowBlockView::from(cm64)),
            ("csr32", RowBlockView::from(csr32)),
            ("csr64", RowBlockView::from(csr64)),
        ] {
            ob_ens
                .predict_leaf_matrix_seq_into(view, &mut ob_seq)
                .unwrap();
            ob_ens
                .predict_leaf_matrix_into(view, &mut ob_1t, &pool1)
                .unwrap();
            ob_ens
                .predict_leaf_matrix_into(view, &mut ob_4t, &pool4)
                .unwrap();
            ob_ens
                .predict_leaf_matrix_into(view, &mut ob_14t, &pool14)
                .unwrap();
            fl_ens
                .predict_leaf_matrix_seq_into(view, &mut fl_seq)
                .unwrap();
            fl_ens
                .predict_leaf_matrix_into(view, &mut fl_4t, &pool4)
                .unwrap();

            assert_eq!(ob_seq, oracle_leaves, "{name} {vname} ob seq vs oracle");
            assert_eq!(ob_1t, oracle_leaves, "{name} {vname} ob 1T vs oracle");
            assert_eq!(ob_4t, oracle_leaves, "{name} {vname} ob 4T vs oracle");
            assert_eq!(ob_14t, oracle_leaves, "{name} {vname} ob 14T vs oracle");
            assert_eq!(
                fl_seq, oracle_leaves,
                "{name} {vname} flat seq vs oblivious"
            );
            assert_eq!(fl_4t, oracle_leaves, "{name} {vname} flat 4T vs oblivious");
        }
    }

    // Check `predict_block_with_range_{seq_,}into` == `truncate_trees(k)` to 0 ULP, plus sub-ranges & empty ranges!
    for (name, ens) in [
        ("ob_classic", &ob_classic),
        ("flat_classic", &flat_classic),
        ("ob_vec", &ob_vec),
        ("flat_vec", &flat_vec),
    ] {
        let k = ens.num_outputs();
        let tpi = ens.trees_per_iteration();
        let nt = ens.num_trees();
        let mut keep = 0usize;
        while keep <= nt {
            let mut truncated = ens.clone();
            truncated.truncate_trees(keep).unwrap();

            for raw_margin in [true, false] {
                let uses_exp = !raw_margin && ens.post_transform() != PostTransform::Identity;
                for view in [
                    RowBlockView::from(rm32),
                    RowBlockView::from(cm32),
                    RowBlockView::from(csr64),
                ] {
                    let mut exp_trunc = vec![0.0_f64; n_rows * k];
                    let mut got_seq = vec![0.0_f64; n_rows * k];
                    let mut got_1t = vec![0.0_f64; n_rows * k];
                    let mut got_4t = vec![0.0_f64; n_rows * k];

                    truncated
                        .predict_block_seq_into(view, raw_margin, &mut exp_trunc)
                        .unwrap();
                    ens.predict_block_with_range_seq_into(view, 0..keep, raw_margin, &mut got_seq)
                        .unwrap();
                    ens.predict_block_with_range_into(
                        view,
                        0..keep,
                        raw_margin,
                        &mut got_1t,
                        &pool1,
                    )
                    .unwrap();
                    ens.predict_block_with_range_into(
                        view,
                        0..keep,
                        raw_margin,
                        &mut got_4t,
                        &pool4,
                    )
                    .unwrap();

                    assert_pred_eq(
                        &got_seq,
                        &exp_trunc,
                        uses_exp,
                        &format!("{name} 0..{keep} raw={raw_margin} seq vs truncate"),
                    );
                    assert_pred_eq(
                        &got_1t,
                        &exp_trunc,
                        uses_exp,
                        &format!("{name} 0..{keep} raw={raw_margin} 1T vs truncate"),
                    );
                    assert_pred_eq(
                        &got_4t,
                        &exp_trunc,
                        uses_exp,
                        &format!("{name} 0..{keep} raw={raw_margin} 4T vs truncate"),
                    );
                }
            }
            keep += tpi;
        }

        // Sub-range `tpi..(nt - tpi)` and non-zero empty range `tpi..tpi` vs independent oracle.
        for range in [tpi..(nt - tpi), tpi..tpi] {
            let mut oracle = vec![0.0_f64; n_rows * k];
            for r in 0..n_rows {
                let row = &x64[r * N_COLS..(r + 1) * N_COLS];
                let e = oracle_eval_ensemble_row_range(ens, row, range.clone(), true);
                oracle[r * k..(r + 1) * k].copy_from_slice(&e);
            }
            let mut got_seq = vec![0.0_f64; n_rows * k];
            let mut got_4t = vec![0.0_f64; n_rows * k];
            ens.predict_block_with_range_seq_into(
                RowBlockView::from(rm32),
                range.clone(),
                true,
                &mut got_seq,
            )
            .unwrap();
            ens.predict_block_with_range_into(
                RowBlockView::from(rm32),
                range.clone(),
                true,
                &mut got_4t,
                &pool4,
            )
            .unwrap();
            assert_bits_eq(&got_seq, &oracle, &format!("{name} range {range:?} seq"));
            assert_bits_eq(&got_4t, &oracle, &format!("{name} range {range:?} 4T"));
        }
    }

    // Fail-closed error contracts on `predict_block_with_range_*` and `predict_leaf_matrix_*`.
    let view = RowBlockView::from(rm32);
    let mut out_k4 = vec![0.0_f64; n_rows * 4];
    // Reversed range
    let reversed = Range { start: 8, end: 4 };
    assert!(matches!(
        ob_classic.predict_block_with_range_seq_into(view, reversed, true, &mut out_k4),
        Err(ArborError::InvalidConfig {
            field: "tree_range",
            ..
        })
    ));
    // Out-of-bounds end
    assert!(matches!(
        ob_classic.predict_block_with_range_seq_into(view, 0..16, true, &mut out_k4),
        Err(ArborError::InvalidConfig {
            field: "tree_range",
            ..
        })
    ));
    // Misaligned start / end wrt trees_per_iteration == 4
    assert!(matches!(
        ob_classic.predict_block_with_range_seq_into(view, 1..4, true, &mut out_k4),
        Err(ArborError::InvalidConfig {
            field: "tree_range",
            ..
        })
    ));
    assert!(matches!(
        ob_classic.predict_block_with_range_seq_into(view, 0..6, true, &mut out_k4),
        Err(ArborError::InvalidConfig {
            field: "tree_range",
            ..
        })
    ));
    // `±inf` must still be rejected even when tree_range is empty (`0..0`).
    let mut bad_x = x32.clone();
    bad_x[3 * N_COLS + 2] = f32::INFINITY;
    let bad_view = RowBlockView::from(RowMajorView::try_new(&bad_x, n_rows, N_COLS).unwrap());
    assert!(matches!(
        ob_classic.predict_block_with_range_seq_into(bad_view, 0..0, false, &mut out_k4),
        Err(ArborError::InvalidFloat { index, .. }) if index == 3 * N_COLS + 2
    ));
    // Leaf matrix shape mismatch and `±inf` rejection.
    let mut bad_leaves = vec![0u32; n_rows * ob_classic.num_trees() - 1];
    assert!(matches!(
        ob_classic.predict_leaf_matrix_seq_into(view, &mut bad_leaves),
        Err(ArborError::ShapeMismatch { .. }) | Err(ArborError::InvalidData { .. })
    ));
    let mut ok_leaves = vec![0u32; n_rows * ob_classic.num_trees()];
    assert!(matches!(
        ob_classic.predict_leaf_matrix_into(bad_view, &mut ok_leaves, &pool4),
        Err(ArborError::InvalidFloat { index, .. }) if index == 3 * N_COLS + 2
    ));
    // Empty ensemble (0 trees) leaf matrix & range predict succeed cleanly with 0-len output.
    let empty_ob =
        TreeEnsemble::try_empty_oblivious(N_COLS, vec![0.75], PostTransform::Sigmoid, 1).unwrap();
    let mut empty_leaves: Vec<u32> = Vec::new();
    empty_ob
        .predict_leaf_matrix_seq_into(view, &mut empty_leaves)
        .unwrap();
    let mut empty_out = vec![0.0_f64; n_rows];
    empty_ob
        .predict_block_with_range_seq_into(view, 0..0, false, &mut empty_out)
        .unwrap();
    let exp_s = 1.0 / (1.0 + (-0.75_f64).exp());
    assert_pred_eq(
        &empty_out,
        &vec![exp_s; n_rows],
        true,
        "empty ob range 0..0",
    );
}

/// Strictly verifies `CountingAllocator == 0` heap allocations / reallocations across all
/// `ObliviousTree`, vector-leaf `FlatTree`, `predict_leaf_matrix_*`, and
/// `predict_block_with_range_*` sequential & parallel hot paths!
#[cfg(not(miri))]
#[test]
fn oblivious_vector_and_issue20_zero_alloc_gate() {
    let _guard = counting_alloc::exclusive_guard();
    let mut rng = Xoshiro256PlusPlus::from_seed(0x0000_0000_A110_C005_u64);
    const N_COLS: usize = 16;
    const N_ROWS: usize = 520;
    let thresholds = vec![-2.0, -0.5, 0.0, 0.5, 2.0];

    let mut x32 = vec![0.0_f32; N_ROWS * N_COLS];
    for v in &mut x32 {
        *v = ((rng.next_f64() - 0.5) * 6.0) as f32;
    }
    let x64: Vec<f64> = x32.iter().map(|&v| f64::from(v)).collect();
    let rm32 = RowMajorView::try_new(&x32, N_ROWS, N_COLS).unwrap();
    let rm64 = RowMajorView::try_new(&x64, N_ROWS, N_COLS).unwrap();
    let cm32_buf = to_col_major(&x32, N_ROWS, N_COLS, N_ROWS + 4, f32::INFINITY);
    let cm32 = ColMajorView::try_new_strided(&cm32_buf, N_ROWS, N_COLS, N_ROWS + 4).unwrap();
    let cm64_buf = to_col_major(&x64, N_ROWS, N_COLS, N_ROWS + 4, f64::NEG_INFINITY);
    let cm64 = ColMajorView::try_new_strided(&cm64_buf, N_ROWS, N_COLS, N_ROWS + 4).unwrap();
    let (ind32, idx32, val32) = to_csr_f32(&x32, N_ROWS, N_COLS);
    let csr32 = CsrView::try_new(N_ROWS, N_COLS, &ind32, &idx32, &val32).unwrap();

    let ob_k1 = TreeEnsemble::from_oblivious(
        N_COLS,
        vec![0.0],
        PostTransform::Identity,
        1,
        (0..12)
            .map(|i| {
                build_oblivious_numerical_tree(
                    &mut rng,
                    N_COLS,
                    [6, 8, 12][i % 3],
                    1,
                    &thresholds,
                    0.2,
                    true,
                    true,
                    false,
                )
            })
            .collect(),
    )
    .unwrap();
    let ob_k7 = TreeEnsemble::from_oblivious(
        N_COLS,
        vec![0.0; 7],
        PostTransform::Softmax,
        7,
        (0..10)
            .map(|i| {
                build_oblivious_numerical_tree(
                    &mut rng,
                    N_COLS,
                    [6, 8][i % 2],
                    7,
                    &thresholds,
                    0.2,
                    true,
                    true,
                    true,
                )
            })
            .collect(),
    )
    .unwrap();
    let fl_k4 = TreeEnsemble::try_new_with_leaf_dim(
        N_COLS,
        vec![0.0; 4],
        PostTransform::Softmax,
        4,
        (0..10)
            .map(|i| {
                build_vector_flat_tree(
                    &mut rng,
                    N_COLS,
                    [4, 6, 8][i % 3],
                    4,
                    &thresholds,
                    0.2,
                    false,
                )
            })
            .collect(),
    )
    .unwrap();

    let pool4 = ThreadPool::new(4).unwrap();
    // Synchronize newly spawned worker threads past runtime TLS startup before zero-alloc checks.
    pool4.broadcast(|_, _| {});
    let mut out1 = vec![0.0_f64; N_ROWS];
    let mut out4 = vec![0.0_f64; N_ROWS * 4];
    let mut out7 = vec![0.0_f64; N_ROWS * 7];
    let mut leaves_ob = vec![0u32; N_ROWS * ob_k1.num_trees()];
    let mut leaves_fl = vec![0u32; N_ROWS * fl_k4.num_trees()];

    // Warm up ThreadPool & compiled plans once before zero-alloc measurement.
    ob_k1
        .predict_block_into(RowBlockView::from(rm32), false, &mut out1, &pool4)
        .unwrap();
    ob_k7
        .predict_block_into(RowBlockView::from(rm32), false, &mut out7, &pool4)
        .unwrap();
    fl_k4
        .predict_block_into(RowBlockView::from(rm32), false, &mut out4, &pool4)
        .unwrap();

    counting_alloc::reset_and_start();
    for view in [
        RowBlockView::from(rm32),
        RowBlockView::from(rm64),
        RowBlockView::from(cm32),
        RowBlockView::from(cm64),
        RowBlockView::from(csr32),
    ] {
        ob_k1
            .predict_block_seq_into(view, false, &mut out1)
            .unwrap();
        ob_k1
            .predict_block_into(view, false, &mut out1, &pool4)
            .unwrap();
        ob_k7
            .predict_block_seq_into(view, false, &mut out7)
            .unwrap();
        ob_k7
            .predict_block_into(view, false, &mut out7, &pool4)
            .unwrap();
        fl_k4
            .predict_block_seq_into(view, false, &mut out4)
            .unwrap();
        fl_k4
            .predict_block_into(view, false, &mut out4, &pool4)
            .unwrap();
        ob_k1
            .predict_block_with_range_seq_into(view, 2..8, false, &mut out1)
            .unwrap();
        ob_k1
            .predict_block_with_range_into(view, 0..0, false, &mut out1, &pool4)
            .unwrap();
        ob_k1
            .predict_leaf_matrix_seq_into(view, &mut leaves_ob)
            .unwrap();
        ob_k1
            .predict_leaf_matrix_into(view, &mut leaves_ob, &pool4)
            .unwrap();
        fl_k4
            .predict_leaf_matrix_seq_into(view, &mut leaves_fl)
            .unwrap();
        fl_k4
            .predict_leaf_matrix_into(view, &mut leaves_fl, &pool4)
            .unwrap();
    }
    let (allocs, reallocs) = counting_alloc::stop_and_read();
    assert_eq!(
        (allocs, reallocs),
        (0, 0),
        "expected 0 heap allocations and 0 reallocations across all Oblivious / Vector-Leaf / #20 hot paths, got allocs={allocs}, reallocs={reallocs}"
    );
}

#[test]
fn predict_leaf_matrix_batched_transpose_all_layouts_and_counts_zero_ulp_oracle() {
    let _guard = shared_test_guard();
    let mut rng = Xoshiro256PlusPlus::from_seed(0x0024_1EA7_F001);
    const N_COLS: usize = 12;
    #[cfg(miri)]
    const N_ROWS: usize = 35;
    #[cfg(not(miri))]
    const N_ROWS: usize = 147;
    let thresholds = [-1.5, -0.25, 0.0, 0.25, 1.5, f64::INFINITY];

    let mut x32 = vec![0.0_f32; N_ROWS * N_COLS];
    for (i, slot) in x32.iter_mut().enumerate() {
        *slot = if i % 43 == 0 {
            f32::NAN
        } else {
            ((rng.next_f64() - 0.5) * 4.0) as f32
        };
    }
    let x64: Vec<f64> = x32.iter().map(|&v| f64::from(v)).collect();
    let stride = N_ROWS + 11;
    let cm32 = to_col_major(&x32, N_ROWS, N_COLS, stride, f32::INFINITY);
    let cm64 = to_col_major(&x64, N_ROWS, N_COLS, stride, f64::NEG_INFINITY);
    let (indptr32, indices32, vals32) = to_csr_f32(&x32, N_ROWS, N_COLS);
    let (indptr64, indices64, vals64) = to_csr_f64(&x64, N_ROWS, N_COLS);

    let rm32_v = RowMajorView::try_new(&x32, N_ROWS, N_COLS).unwrap();
    let rm64_v = RowMajorView::try_new(&x64, N_ROWS, N_COLS).unwrap();
    let cm32_v = ColMajorView::try_new_strided(&cm32, N_ROWS, N_COLS, stride).unwrap();
    let cm64_v = ColMajorView::try_new_strided(&cm64, N_ROWS, N_COLS, stride).unwrap();
    let csr32_v = CsrView::try_new(N_ROWS, N_COLS, &indptr32, &indices32, &vals32).unwrap();
    let csr64_v = CsrView::try_new(N_ROWS, N_COLS, &indptr64, &indices64, &vals64).unwrap();

    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(4).unwrap();

    // Exercise exact 8-tree transpose, partial `< 8` tail, and multi-32-tree block boundary.
    #[cfg(miri)]
    let tree_counts: &[usize] = &[7, 9];
    #[cfg(not(miri))]
    let tree_counts: &[usize] = &[1, 7, 8, 9, 30, 35];
    for &n_trees in tree_counts {
        // 1. Oblivious ensemble (both uniform depth=6 and mixed depths 0..=9).
        for uniform in [true, false] {
            let ob_trees: Vec<ObliviousTree> = (0..n_trees)
                .map(|t| {
                    let d = if uniform { 6 } else { t % 10 };
                    build_oblivious_numerical_tree(
                        &mut rng,
                        N_COLS,
                        d,
                        1,
                        &thresholds,
                        0.5,
                        true,
                        true,
                        false,
                    )
                })
                .collect();
            let ob_ens = TreeEnsemble::from_oblivious(
                N_COLS,
                vec![0.0],
                PostTransform::Identity,
                1,
                ob_trees.clone(),
            )
            .unwrap();

            let mut expected = vec![0u32; N_ROWS * n_trees];
            for r in 0..N_ROWS {
                let row = &x64[r * N_COLS..(r + 1) * N_COLS];
                for (t, tree) in ob_trees.iter().enumerate() {
                    expected[r * n_trees + t] = oracle_eval_oblivious_leaf(tree, row);
                }
            }

            let mut out_seq = vec![0u32; N_ROWS * n_trees];
            let mut out_1t = vec![0u32; N_ROWS * n_trees];
            let mut out_4t = vec![0u32; N_ROWS * n_trees];
            for (v_name, view) in [
                ("rm32", RowBlockView::from(rm32_v)),
                ("rm64", RowBlockView::from(rm64_v)),
                ("cm32", RowBlockView::from(cm32_v)),
                ("cm64", RowBlockView::from(cm64_v)),
                ("csr32", RowBlockView::from(csr32_v)),
                ("csr64", RowBlockView::from(csr64_v)),
            ] {
                ob_ens
                    .predict_leaf_matrix_seq_into(view, &mut out_seq)
                    .unwrap();
                ob_ens
                    .predict_leaf_matrix_into(view, &mut out_1t, &pool1)
                    .unwrap();
                ob_ens
                    .predict_leaf_matrix_into(view, &mut out_4t, &pool4)
                    .unwrap();
                assert_eq!(
                    out_seq, expected,
                    "ob T={n_trees} uniform={uniform} {v_name} seq"
                );
                assert_eq!(
                    out_1t, expected,
                    "ob T={n_trees} uniform={uniform} {v_name} 1T"
                );
                assert_eq!(
                    out_4t, expected,
                    "ob T={n_trees} uniform={uniform} {v_name} 4T"
                );
            }
        }

        // 2. FlatTree ensemble mixing stumps (`d=0`), AVX2 (`d in 1..=6`), and deep (`d=8`).
        let flat_trees: Vec<FlatTree> = (0..n_trees)
            .map(|t| {
                let d = match t % 5 {
                    0 => 0,
                    1 => 3,
                    2 => 5,
                    3 => 6,
                    _ => 8,
                };
                build_oblivious_numerical_tree(
                    &mut rng,
                    N_COLS,
                    d,
                    1,
                    &thresholds,
                    0.5,
                    true,
                    true,
                    false,
                )
                .to_flat_tree()
                .unwrap()
            })
            .collect();
        let flat_ens = TreeEnsemble::try_new(
            N_COLS,
            vec![0.0],
            PostTransform::Identity,
            flat_trees.clone(),
        )
        .unwrap();
        let mut expected = vec![0u32; N_ROWS * n_trees];
        for r in 0..N_ROWS {
            let row = &x64[r * N_COLS..(r + 1) * N_COLS];
            for (t, tree) in flat_trees.iter().enumerate() {
                expected[r * n_trees + t] = oracle_eval_flat_leaf(tree, row);
            }
        }
        let mut out_seq = vec![0u32; N_ROWS * n_trees];
        let mut out_4t = vec![0u32; N_ROWS * n_trees];
        for (v_name, view) in [
            ("rm32", RowBlockView::from(rm32_v)),
            ("rm64", RowBlockView::from(rm64_v)),
            ("cm32", RowBlockView::from(cm32_v)),
            ("csr32", RowBlockView::from(csr32_v)),
        ] {
            flat_ens
                .predict_leaf_matrix_seq_into(view, &mut out_seq)
                .unwrap();
            flat_ens
                .predict_leaf_matrix_into(view, &mut out_4t, &pool4)
                .unwrap();
            assert_eq!(out_seq, expected, "flat T={n_trees} {v_name} seq");
            assert_eq!(out_4t, expected, "flat T={n_trees} {v_name} 4T");
        }
    }
}

/// WP-6B-2 differential oracle verifying `Oblivious` `CompiledPredictPlan`, 64-row L1d-fused
/// `Softmax` (`K in {1, 3, 4, 7, 20, 35}`, extreme logits, `raw_margin in {true, false}`, all
/// 6 `RowBlockView`s, `Oblivious == to_flat_tree()`), mutator invalidation, and 100-call
/// post-warmup `CountingAllocator == (0, 0)` across `B in {8, 16, 32, 64, 520}`.
#[test]
fn wp6b2_oblivious_fused_softmax_plan_invalidation_and_zero_alloc_oracle() {
    let _guard = shared_test_guard();
    let mut rng = Xoshiro256PlusPlus::from_seed(0x006B_20B1_CAFE);
    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(4).unwrap();
    // Synchronize newly spawned worker threads past runtime TLS startup before zero-alloc checks.
    pool4.broadcast(|_, _| {});

    let batch_sizes: &[usize] = if cfg!(miri) {
        &[1, 7, 8, 17, 33]
    } else {
        &[
            1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 128, 517, 2051,
        ]
    };
    let col_counts: &[usize] = if cfg!(miri) {
        &[1, 7]
    } else {
        &[1, 7, 32, 64, 65]
    };
    let k_vals: &[usize] = if cfg!(miri) {
        &[1, 3, 7]
    } else {
        &[1, 3, 4, 7, 20, 35]
    };
    let max_b = *batch_sizes.last().unwrap();

    for &k in k_vals {
        let post = if k == 1 {
            PostTransform::Identity
        } else {
            PostTransform::Softmax
        };
        let p_list: &[usize] = if k == 7 {
            col_counts
        } else if cfg!(miri) {
            &[7]
        } else {
            &[7, 65]
        };
        for &n_cols in p_list {
            let mut x32 = vec![0.0_f32; max_b * n_cols];
            for (i, slot) in x32.iter_mut().enumerate() {
                *slot = match i % 22 {
                    0..=3 => f32::NAN,
                    4 => -0.0_f32,
                    5 => 0.0_f32,
                    6 => f32::from_bits(1),
                    _ => ((rng.next_f64() - 0.5) * 4.0) as f32,
                };
            }
            let x64: Vec<f64> = x32.iter().map(|&v| f64::from(v)).collect();

            // Build oblivious trees with adversarial extreme logits (-1000, +1000, all-equal, 1e-50..1e13).
            let n_trees = if n_cols <= 64 { 12 } else { 6 };
            let mut ob_trees = Vec::with_capacity(n_trees);
            for t in 0..n_trees {
                let d = if t == 0 {
                    0
                } else if t % 3 == 0 {
                    4
                } else {
                    6
                };
                let splits: Vec<ObliviousSplit> = (0..d)
                    .map(|lvl| {
                        let thr = match (t + lvl) % 7 {
                            0 => f64::INFINITY,
                            1 => -0.0,
                            _ => (lvl as f64 - 2.5) * 0.4,
                        };
                        ObliviousSplit::numerical_with_flags(
                            ((t * 3 + lvl) % n_cols) as u32,
                            thr,
                            (t + lvl).is_multiple_of(2),
                            (t + lvl) % 3 == 0,
                            false,
                        )
                    })
                    .collect();
                let n_leaves = 1usize << d;
                let leaves: Vec<f64> = (0..n_leaves * k)
                    .map(|i| match (t, i % 17) {
                        (1, _) => 42.0, // all-equal logits
                        (_, 0) => 1000.0 / (n_trees as f64),
                        (_, 1) => -1000.0 / (n_trees as f64),
                        (_, 2) => 1e-50,
                        (_, 3) => 1e-9,
                        _ => ((i % 29) as f64 - 14.0) * 0.08,
                    })
                    .collect();
                ob_trees.push(
                    ObliviousTree::try_new(
                        n_cols,
                        &splits,
                        &leaves,
                        k as u32,
                        Vec::new(),
                        None,
                        None,
                    )
                    .unwrap(),
                );
            }
            let ob_ens = TreeEnsemble::from_oblivious(
                n_cols,
                vec![0.05; k],
                post,
                k as u32,
                ob_trees.clone(),
            )
            .unwrap();
            let flat_equiv_trees: Vec<FlatTree> =
                ob_trees.iter().map(|t| t.to_flat_tree().unwrap()).collect();
            let flat_ens = TreeEnsemble::try_new_with_leaf_dim(
                n_cols,
                vec![0.05; k],
                post,
                k as u32,
                flat_equiv_trees,
            )
            .unwrap();

            for &raw_margin in &[true, false] {
                let mut single_oracle = vec![0.0_f64; max_b * k];
                for r in 0..max_b {
                    let row = &x32[r * n_cols..(r + 1) * n_cols];
                    if raw_margin {
                        ob_ens
                            .predict_row_raw_f32_into(row, &mut single_oracle[r * k..(r + 1) * k])
                            .unwrap();
                    } else {
                        ob_ens
                            .predict_row_f32_into(row, &mut single_oracle[r * k..(r + 1) * k])
                            .unwrap();
                    }
                    // Verify `Oblivious == to_flat_tree()` to 0 ULP!
                    let mut flat_row = vec![0.0_f64; k];
                    if raw_margin {
                        flat_ens
                            .predict_row_raw_f32_into(row, &mut flat_row)
                            .unwrap();
                    } else {
                        flat_ens.predict_row_f32_into(row, &mut flat_row).unwrap();
                    }
                    assert_bits_eq(
                        &single_oracle[r * k..(r + 1) * k],
                        &flat_row,
                        &format!(
                            "Oblivious == to_flat_tree K={k} P={n_cols} raw={raw_margin} r={r}"
                        ),
                    );
                    if !raw_margin && post == PostTransform::Softmax {
                        let sum: f64 = single_oracle[r * k..(r + 1) * k].iter().sum();
                        assert!((sum - 1.0).abs() <= 1e-12, "softmax sum={sum}");
                    }
                }

                let sweep_b: &[usize] = if k == 7 && n_cols == 7 {
                    batch_sizes
                } else if cfg!(miri) {
                    &[1, 8, 33]
                } else {
                    &[1, 7, 8, 16, 32, 64, 65, 517]
                };
                for &b in sweep_b {
                    let rm32 = RowMajorView::try_new(&x32[..b * n_cols], b, n_cols).unwrap();
                    let rm64 = RowMajorView::try_new(&x64[..b * n_cols], b, n_cols).unwrap();
                    let stride = b + 3;
                    let cm32_buf =
                        to_col_major(&x32[..b * n_cols], b, n_cols, stride, f32::INFINITY);
                    let cm64_buf =
                        to_col_major(&x64[..b * n_cols], b, n_cols, stride, f64::NEG_INFINITY);
                    let cm32 = ColMajorView::try_new_strided(&cm32_buf, b, n_cols, stride).unwrap();
                    let cm64 = ColMajorView::try_new_strided(&cm64_buf, b, n_cols, stride).unwrap();
                    let (ind32, idx32, val32) = to_csr_f32(&x32[..b * n_cols], b, n_cols);
                    let (ind64, idx64, val64) = to_csr_f64(&x64[..b * n_cols], b, n_cols);
                    let csr32 = CsrView::try_new(b, n_cols, &ind32, &idx32, &val32).unwrap();
                    let csr64 = CsrView::try_new(b, n_cols, &ind64, &idx64, &val64).unwrap();
                    let expected = &single_oracle[..b * k];

                    for (lname, view) in [
                        ("rm32", RowBlockView::from(rm32)),
                        ("rm64", RowBlockView::from(rm64)),
                        ("cm32", RowBlockView::from(cm32)),
                        ("cm64", RowBlockView::from(cm64)),
                        ("csr32", RowBlockView::from(csr32)),
                        ("csr64", RowBlockView::from(csr64)),
                    ] {
                        let mut p_seq = vec![f64::NAN; b * k];
                        let mut p_1t = vec![f64::NAN; b * k];
                        let mut p_4t = vec![f64::NAN; b * k];
                        ob_ens
                            .predict_block_seq_into(view, raw_margin, &mut p_seq)
                            .unwrap();
                        ob_ens
                            .predict_block_into(view, raw_margin, &mut p_1t, &pool1)
                            .unwrap();
                        ob_ens
                            .predict_block_into(view, raw_margin, &mut p_4t, &pool4)
                            .unwrap();
                        let tag = format!("ob K={k} P={n_cols} B={b} {lname} raw={raw_margin}");
                        // Unified `exp_shifted_f64_into_resolved` + exact IEEE `/= sum` guarantees
                        // strict `0`-ULP (`to_bits()`) parity across single == seq == 1T == 4T!
                        assert_bits_eq(&p_seq, expected, &format!("{tag} seq"));
                        assert_bits_eq(&p_1t, expected, &format!("{tag} 1T"));
                        assert_bits_eq(&p_4t, expected, &format!("{tag} 4T"));
                    }
                }
            }
        }
    }

    // Oblivious mutator invalidation + `PartialEq` cold == warm.
    {
        let n_cols = 8usize;
        let thresholds = [-1.0, 0.0, 1.0];
        let mut ens_cold =
            TreeEnsemble::try_empty_oblivious(n_cols, vec![0.0; 7], PostTransform::Softmax, 7)
                .unwrap();
        let t0 = build_oblivious_numerical_tree(
            &mut rng,
            n_cols,
            6,
            7,
            &thresholds,
            0.2,
            true,
            true,
            true,
        );
        let t1 = build_oblivious_numerical_tree(
            &mut rng,
            n_cols,
            6,
            7,
            &thresholds,
            0.2,
            true,
            true,
            true,
        );
        ens_cold.push_oblivious_tree(t0.clone()).unwrap();
        ens_cold.push_oblivious_tree(t1.clone()).unwrap();
        let mut ens_warm = ens_cold.clone();
        let x32: Vec<f32> = (0..64 * n_cols)
            .map(|i| ((i * 19) % 37) as f32 * 0.1 - 1.8)
            .collect();
        let rv = RowMajorView::try_new(&x32, 64, n_cols).unwrap();
        let mut out = vec![0.0_f64; 64 * 7];
        ens_warm
            .predict_row_major_f32_seq_into(rv, false, &mut out)
            .unwrap();
        assert_eq!(ens_cold, ens_warm);

        ens_warm.push_oblivious_tree(t0).unwrap();
        ens_warm.scale_tree(1, 0.5).unwrap();
        ens_warm.scale_all_trees(1.25).unwrap();
        ens_warm.truncate_trees(2).unwrap();
        ens_warm
            .predict_row_major_f32_seq_into(rv, false, &mut out)
            .unwrap();
        let mut exp_row = vec![0.0_f64; 7];
        for r in 0..64 {
            ens_warm
                .predict_row_f32_into(&x32[r * n_cols..(r + 1) * n_cols], &mut exp_row)
                .unwrap();
            assert_bits_eq(
                &out[r * 7..(r + 1) * 7],
                &exp_row,
                &format!("ob mutator invalidation row {r}"),
            );
        }
    }

    // 100 post-warmup calls zero-alloc gate across Oblivious K=1, K=7 fused Softmax, K=35 fused Softmax.
    #[cfg(not(miri))]
    {
        drop(_guard);
        let _ex = counting_alloc::exclusive_guard();
        const P: usize = 16;
        const MAX_B: usize = 520;
        let thresholds = [-1.5, -0.5, 0.0, 0.5, 1.5];
        let x32: Vec<f32> = (0..MAX_B * P)
            .map(|i| ((i * 23) % 41) as f32 * 0.1 - 2.0)
            .collect();
        let cm32_buf = to_col_major(&x32, MAX_B, P, MAX_B, f32::INFINITY);

        let ob_k1 = TreeEnsemble::from_oblivious(
            P,
            vec![0.0],
            PostTransform::Identity,
            1,
            (0..16)
                .map(|_| {
                    build_oblivious_numerical_tree(
                        &mut rng,
                        P,
                        6,
                        1,
                        &thresholds,
                        0.2,
                        true,
                        true,
                        false,
                    )
                })
                .collect(),
        )
        .unwrap();
        let ob_k7 = TreeEnsemble::from_oblivious(
            P,
            vec![0.0; 7],
            PostTransform::Softmax,
            7,
            (0..16)
                .map(|_| {
                    build_oblivious_numerical_tree(
                        &mut rng,
                        P,
                        6,
                        7,
                        &thresholds,
                        0.2,
                        true,
                        true,
                        true,
                    )
                })
                .collect(),
        )
        .unwrap();
        let ob_k35 = TreeEnsemble::from_oblivious(
            P,
            vec![0.0; 35],
            PostTransform::Softmax,
            35,
            (0..8)
                .map(|_| {
                    build_oblivious_numerical_tree(
                        &mut rng,
                        P,
                        4,
                        35,
                        &thresholds,
                        0.2,
                        true,
                        true,
                        true,
                    )
                })
                .collect(),
        )
        .unwrap();

        let mut out1 = vec![0.0_f64; MAX_B];
        let mut out7 = vec![0.0_f64; MAX_B * 7];
        let mut out35 = vec![0.0_f64; MAX_B * 35];
        let mut leaves = vec![0u32; MAX_B * ob_k1.num_trees()];

        let full_rm = RowBlockView::from(RowMajorView::try_new(&x32, MAX_B, P).unwrap());
        ob_k1
            .predict_block_into(full_rm, false, &mut out1, &pool4)
            .unwrap();
        ob_k7
            .predict_block_into(full_rm, false, &mut out7, &pool4)
            .unwrap();
        ob_k35
            .predict_block_into(full_rm, false, &mut out35, &pool4)
            .unwrap();

        counting_alloc::reset_and_start();
        for iter in 0..100usize {
            let b = [8usize, 16, 32, 64, 520][iter % 5];
            let rm = RowBlockView::from(RowMajorView::try_new(&x32[..b * P], b, P).unwrap());
            let cm =
                RowBlockView::from(ColMajorView::try_new_strided(&cm32_buf, b, P, MAX_B).unwrap());
            ob_k1
                .predict_block_seq_into(rm, false, &mut out1[..b])
                .unwrap();
            ob_k7
                .predict_block_seq_into(rm, false, &mut out7[..b * 7])
                .unwrap();
            ob_k7
                .predict_block_seq_into(cm, false, &mut out7[..b * 7])
                .unwrap();
            ob_k35
                .predict_block_seq_into(rm, false, &mut out35[..b * 35])
                .unwrap();
            ob_k7
                .predict_block_with_range_seq_into(rm, 2..12, false, &mut out7[..b * 7])
                .unwrap();
            ob_k1
                .predict_leaf_matrix_seq_into(rm, &mut leaves[..b * ob_k1.num_trees()])
                .unwrap();
        }
        let (allocs, reallocs) = counting_alloc::stop_and_read();
        assert_eq!(
            (allocs, reallocs),
            (0, 0),
            "expected (0, 0) allocs across 100 post-warmup WP-6B-2 Oblivious calls, got ({allocs}, {reallocs})"
        );
    }
}
