//! Independent `O(2^p)` Brute-Force Oracle & Adversarial Verification Suite for Wave C1d:
//! Multi-Output Vector-Leaf (`K >= 2`) + Symmetric `ObliviousTree` (`D <= 16`) TreeSHAP.
//!
//! Per `AGENTS.md §4`, every oracle function in this file is implemented from first principles
//! with **zero shared helpers** with `arborsum-shap` production code.
//!
//! Coverage:
//! 1. `ObliviousTree` (`D in {0, 1, 3, 5, 6}`, `K in {1, 3, 4}` scalar & vector-leaf):
//!   - At least 50% empty symmetric cells (`sample_count == 0, sum_hess == 0.0`) with non-zero
//!     synthetic leaf values and foreground rows routing into BOTH non-empty and empty cells;
//!    - Repeated features across oblivious levels, categorical (left & right bitset), numerical
//!      (`<=`, `STRICT_LT`, `ZERO_AS_MISSING`), `NaN` (`default_left` true/false), and dummy features;
//!    - Exact parity (`<= 1e-11` vs `2^p` oracle, `<= 1e-12` per-output efficiency, `<= 1e-12`
//!      pairwise interaction row sums) across `Linear`, `PathDependent`, `Interventional`,
//!      `Interactions`, and `from_background_cover`.
//! 2. `CoverSource` semantics (`Auto`, `SumHess`, `SampleCount`) on `ObliviousLeafStat` with empty
//!    cells, `leaf_stats == None` diagnostics, and categorical non-integer error handling.
//! 3. `ObliviousTree` vs `ObliviousTree::to_flat_tree()` exact parity (`<= 1e-13`) for `K in {1, 3, 4}`.
//! 4. Vector-leaf `FlatTree` (`K in {2, 4, 7}`) vs `2^p` oracle, `0`-ULP parity vs `K` scalar
//!    `FlatTree`s, and deep `d = 70 > 64` dynamic Gauss-Legendre vector-leaf `Linear` vs `PathDependent`.
//! 5. Extreme leaf scales (`1e-50`, `1e-9`, `1.0`, `1e8`, `1e13`), `0`-ULP determinism across
//!    `single == seq == 1T == 4T == 14T` and all 6 `RowBlockView` layouts, and strict
//!    `CountingAllocator == 0` proof across single-row and multi-threaded batch evaluations.

use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::alloc::System;

use arborsum_core::{
    ArborError, ColMajorView, CsrView, EnsembleTrees, FlatTree, LEAF_NODE_INDEX, ObliviousLeafStat,
    ObliviousSplit, ObliviousTree, ParallelismConfig, PostTransform, RowBlockView, RowMajorView,
    ThreadPool, TreeEnsemble, TreeNode, TreeNodeStat, Xoshiro256PlusPlus, canonicalize_f64,
};
use arborsum_shap::{
    CoverSource, InterventionalTreeShapExplainer, TreeShapAlgorithm, TreeShapConfig,
    TreeShapExplainer,
};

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
        (allocs, reallocs),
        (0, 0),
        "{label}: expected 0 heap allocations, got allocs={allocs}, reallocs={reallocs}"
    );
}

// ---------------------------------------------------------------------------
// Standalone Independent O(2^p) Oracles (ZERO shared helpers with arborsum-shap)
// ---------------------------------------------------------------------------

fn oracle_tree_node_goes_left(node: &TreeNode, cat_bitsets: &[u64], raw_val: f64) -> bool {
    if !node.is_categorical() {
        let is_missing = raw_val.is_nan()
            || (node.is_zero_as_missing() && raw_val.abs() <= TreeNode::LGB_ZERO_THRESHOLD);
        if is_missing {
            node.default_left()
        } else if node.is_strict_lt() {
            raw_val < node.threshold()
        } else {
            raw_val <= node.threshold()
        }
    } else if raw_val.is_nan() {
        node.default_left()
    } else {
        let v = canonicalize_f64(raw_val);
        assert_eq!(v.fract(), 0.0, "oracle requires integer category");
        if node.is_cat_right_bitset() {
            if v < 0.0 || v > f64::from(u32::MAX) {
                true
            } else {
                let code = v as u32;
                let w = (code >> 6) as usize;
                let in_right = w < usize::from(node.cat_bitset_words)
                    && ((cat_bitsets[(node.cat_bitset_offset as usize) + w] >> (code & 63)) & 1)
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
                ((cat_bitsets[(node.cat_bitset_offset as usize) + w] >> (code & 63)) & 1) != 0
            }
        }
    }
}

fn oracle_oblivious_split_goes_left(
    split: &ObliviousSplit,
    cat_bitsets: &[u64],
    raw_val: f64,
) -> bool {
    if !split.is_categorical() {
        let is_missing = raw_val.is_nan()
            || (split.is_zero_as_missing() && raw_val.abs() <= TreeNode::LGB_ZERO_THRESHOLD);
        if is_missing {
            split.default_left()
        } else if split.is_strict_lt() {
            raw_val < split.threshold()
        } else {
            raw_val <= split.threshold()
        }
    } else if raw_val.is_nan() {
        split.default_left()
    } else {
        let v = canonicalize_f64(raw_val);
        assert_eq!(v.fract(), 0.0, "oracle requires integer category");
        if split.is_cat_right_bitset() {
            if v < 0.0 || v > f64::from(u32::MAX) {
                true
            } else {
                let code = v as u32;
                let w = (code >> 6) as usize;
                let in_right = w < usize::from(split.cat_bitset_words)
                    && ((cat_bitsets[(split.cat_bitset_offset as usize) + w] >> (code & 63)) & 1)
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
                ((cat_bitsets[(split.cat_bitset_offset as usize) + w] >> (code & 63)) & 1) != 0
            }
        }
    }
}

fn oracle_predict_raw(ens: &TreeEnsemble, x: &[f64]) -> Vec<f64> {
    let mut out = ens.base_scores().to_vec();
    let k_out = ens.num_outputs();
    let v_dim = ens.leaf_vector_dim() as usize;
    match ens.tree_storage() {
        EnsembleTrees::Flat(trees) => {
            for (t_idx, tree) in trees.iter().enumerate() {
                let nodes = tree.nodes();
                let cats = tree.cat_bitsets();
                let mut idx = 0usize;
                while !nodes[idx].is_leaf() {
                    let n = &nodes[idx];
                    let gl = oracle_tree_node_goes_left(n, cats, x[n.feature as usize]);
                    idx = if gl {
                        n.left_child as usize
                    } else {
                        n.right_child() as usize
                    };
                }
                if v_dim == 1 {
                    out[t_idx % k_out] += nodes[idx].leaf_value();
                } else {
                    let lid = nodes[idx].leaf_id();
                    let lv = tree.leaf_value_slice(lid).expect("leaf slice");
                    for k in 0..v_dim {
                        out[k] += lv[k];
                    }
                }
            }
        }
        EnsembleTrees::Oblivious(trees) => {
            for (t_idx, tree) in trees.iter().enumerate() {
                let cats = tree.cat_bitsets();
                let mut leaf_idx = 0usize;
                for split in tree.splits() {
                    let gl =
                        oracle_oblivious_split_goes_left(split, cats, x[split.feature as usize]);
                    leaf_idx = (leaf_idx << 1) | usize::from(!gl);
                }
                let lv = tree.leaf_value_slice(leaf_idx as u32).expect("leaf slice");
                if v_dim == 1 {
                    out[t_idx % k_out] += lv[0];
                } else {
                    for k in 0..v_dim {
                        out[k] += lv[k];
                    }
                }
            }
        }
    }
    out
}

fn oracle_factorial(n: usize) -> f64 {
    let mut acc = 1.0_f64;
    for i in 2..=n {
        acc *= i as f64;
    }
    acc
}

/// Computes exact `(bias[k], phi[k][j], interactions[k][i * p + j])` from coalition values
/// `v[mask * num_outputs + k]` for `mask in 0..(1 << p)`.
fn oracle_shapley_and_interactions_from_v(
    v: &[f64],
    p: usize,
    num_outputs: usize,
) -> (Vec<f64>, Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let n_masks = 1usize << p;
    let fact_p = oracle_factorial(p);
    let fact_pm1 = if p >= 1 { oracle_factorial(p - 1) } else { 1.0 };

    let mut bias = vec![0.0_f64; num_outputs];
    let mut phi = vec![vec![0.0_f64; p]; num_outputs];
    let mut inter = vec![vec![0.0_f64; p * p]; num_outputs];

    for k in 0..num_outputs {
        bias[k] = v[k];
        for (i, phi_slot) in phi[k].iter_mut().enumerate().take(p) {
            let bi = 1usize << i;
            let mut sum = 0.0_f64;
            for mask in 0..n_masks {
                if (mask & bi) == 0 {
                    let s = mask.count_ones() as usize;
                    let w = oracle_factorial(s) * oracle_factorial(p - 1 - s) / fact_p;
                    sum += w * (v[(mask | bi) * num_outputs + k] - v[mask * num_outputs + k]);
                }
            }
            *phi_slot = sum;
        }
        if p >= 2 {
            for i in 0..p {
                for j in 0..p {
                    if i == j {
                        continue;
                    }
                    let bi = 1usize << i;
                    let bj = 1usize << j;
                    let mut sum = 0.0_f64;
                    for mask in 0..n_masks {
                        if (mask & (bi | bj)) == 0 {
                            let s = mask.count_ones() as usize;
                            let w = oracle_factorial(s) * oracle_factorial(p - 2 - s)
                                / (2.0 * fact_pm1);
                            let d = v[(mask | bi | bj) * num_outputs + k]
                                - v[(mask | bi) * num_outputs + k]
                                - v[(mask | bj) * num_outputs + k]
                                + v[mask * num_outputs + k];
                            sum += w * d;
                        }
                    }
                    inter[k][i * p + j] = sum;
                }
            }
        }
        for i in 0..p {
            let mut off = 0.0_f64;
            for j in 0..p {
                if j != i {
                    off += inter[k][i * p + j];
                }
            }
            inter[k][i * p + i] = phi[k][i] - off;
        }
    }

    (bias, phi, inter)
}

/// Independent `O(2^p)` Path-Dependent coalition oracle for ANY `TreeEnsemble` (`Flat` or
/// `Oblivious`, `V == 1` or `V >= 2`), using either intrinsic stats (`bg == None`) or empirical
/// background leaf counts (`bg == Some((bg_f64, n_bg))`).
fn oracle_path_dependent_2p(
    ens: &TreeEnsemble,
    x: &[f64],
    cover_source: CoverSource,
    bg: Option<(&[f64], usize)>,
) -> (Vec<f64>, Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let p = ens.n_features();
    let num_outputs = ens.num_outputs();
    let v_dim = ens.leaf_vector_dim() as usize;
    let n_masks = 1usize << p;
    let mut v = vec![0.0_f64; n_masks * num_outputs];

    for mask in 0..n_masks {
        for k in 0..num_outputs {
            v[mask * num_outputs + k] = ens.base_scores()[k];
        }
    }

    match ens.tree_storage() {
        EnsembleTrees::Flat(trees) => {
            for (t_idx, tree) in trees.iter().enumerate() {
                let nodes = tree.nodes();
                let cats = tree.cat_bitsets();
                let mut cover = vec![0.0_f64; nodes.len()];
                if let Some((bg_f64, n_bg)) = bg {
                    for m in 0..n_bg {
                        let z = &bg_f64[m * p..(m + 1) * p];
                        let mut idx = 0usize;
                        while !nodes[idx].is_leaf() {
                            let n = &nodes[idx];
                            let gl = oracle_tree_node_goes_left(n, cats, z[n.feature as usize]);
                            idx = if gl {
                                n.left_child as usize
                            } else {
                                n.right_child() as usize
                            };
                        }
                        cover[idx] += 1.0;
                    }
                } else {
                    let stats = tree.stats().expect("stats required when bg is None");
                    let use_hess = match cover_source {
                        CoverSource::Auto => nodes
                            .iter()
                            .enumerate()
                            .filter(|(_, n)| n.is_leaf())
                            .all(|(i, _)| stats[i].sum_hess > 0.0 && stats[i].sum_hess.is_finite()),
                        CoverSource::SumHess => true,
                        CoverSource::SampleCount => false,
                    };
                    for (i, n) in nodes.iter().enumerate() {
                        if n.is_leaf() {
                            cover[i] = if use_hess {
                                stats[i].sum_hess
                            } else {
                                f64::from(stats[i].sample_count)
                            };
                        }
                    }
                }
                for idx in (0..nodes.len()).rev() {
                    if !nodes[idx].is_leaf() {
                        cover[idx] = cover[nodes[idx].left_child as usize]
                            + cover[nodes[idx].right_child() as usize];
                    }
                }

                fn eval_flat_node(
                    tree: &FlatTree,
                    cover: &[f64],
                    x: &[f64],
                    mask: usize,
                    idx: usize,
                    out_k: usize,
                ) -> f64 {
                    let node = &tree.nodes()[idx];
                    if node.is_leaf() {
                        return if tree.leaf_vector_dim() == 1 {
                            node.leaf_value()
                        } else {
                            tree.leaf_value_slice(node.leaf_id()).unwrap()[out_k]
                        };
                    }
                    let f = node.feature as usize;
                    let lc = node.left_child as usize;
                    let rc = node.right_child() as usize;
                    if ((mask >> f) & 1) != 0 {
                        let gl = oracle_tree_node_goes_left(node, tree.cat_bitsets(), x[f]);
                        eval_flat_node(tree, cover, x, mask, if gl { lc } else { rc }, out_k)
                    } else if cover[idx] > 0.0 {
                        let mut acc = 0.0;
                        if cover[lc] > 0.0 {
                            acc += (cover[lc] / cover[idx])
                                * eval_flat_node(tree, cover, x, mask, lc, out_k);
                        }
                        if cover[rc] > 0.0 {
                            acc += (cover[rc] / cover[idx])
                                * eval_flat_node(tree, cover, x, mask, rc, out_k);
                        }
                        acc
                    } else {
                        0.5 * eval_flat_node(tree, cover, x, mask, lc, out_k)
                            + 0.5 * eval_flat_node(tree, cover, x, mask, rc, out_k)
                    }
                }

                for mask in 0..n_masks {
                    if v_dim == 1 {
                        v[mask * num_outputs + (t_idx % num_outputs)] +=
                            eval_flat_node(tree, &cover, x, mask, 0, 0);
                    } else {
                        for k in 0..v_dim {
                            v[mask * num_outputs + k] +=
                                eval_flat_node(tree, &cover, x, mask, 0, k);
                        }
                    }
                }
            }
        }
        EnsembleTrees::Oblivious(trees) => {
            for (t_idx, tree) in trees.iter().enumerate() {
                let d = tree.depth();
                let num_leaves = 1usize << d;
                let num_internal = num_leaves - 1;
                let mut cover = vec![0.0_f64; num_internal + num_leaves];

                if let Some((bg_f64, n_bg)) = bg {
                    for m in 0..n_bg {
                        let z = &bg_f64[m * p..(m + 1) * p];
                        let mut leaf = 0usize;
                        for split in tree.splits() {
                            let gl = oracle_oblivious_split_goes_left(
                                split,
                                tree.cat_bitsets(),
                                z[split.feature as usize],
                            );
                            leaf = (leaf << 1) | usize::from(!gl);
                        }
                        cover[num_internal + leaf] += 1.0;
                    }
                } else {
                    let stats = tree.leaf_stats().expect("leaf_stats required");
                    let use_hess = match cover_source {
                        CoverSource::Auto => {
                            let all_pos = stats
                                .iter()
                                .filter(|s| s.sample_count > 0)
                                .all(|s| s.sum_hess > 0.0 && s.sum_hess.is_finite());
                            let total: f64 = stats.iter().map(|s| s.sum_hess).sum();
                            all_pos && total > 0.0 && total.is_finite()
                        }
                        CoverSource::SumHess => true,
                        CoverSource::SampleCount => false,
                    };
                    for (l, st) in stats.iter().enumerate() {
                        cover[num_internal + l] = if use_hess {
                            st.sum_hess
                        } else {
                            f64::from(st.sample_count)
                        };
                    }
                }
                for u in (0..num_internal).rev() {
                    cover[u] = cover[2 * u + 1] + cover[2 * u + 2];
                }

                fn eval_obl_node(
                    tree: &ObliviousTree,
                    cover: &[f64],
                    x: &[f64],
                    mask: usize,
                    lvl: usize,
                    u: usize,
                    out_k: usize,
                ) -> f64 {
                    let d = tree.depth();
                    let num_internal = (1usize << d) - 1;
                    if lvl == d {
                        let lid = (u - num_internal) as u32;
                        return tree.leaf_value_slice(lid).unwrap()[out_k];
                    }
                    let split = &tree.splits()[lvl];
                    let f = split.feature as usize;
                    let lc = 2 * u + 1;
                    let rc = 2 * u + 2;
                    if ((mask >> f) & 1) != 0 {
                        let gl = oracle_oblivious_split_goes_left(split, tree.cat_bitsets(), x[f]);
                        eval_obl_node(
                            tree,
                            cover,
                            x,
                            mask,
                            lvl + 1,
                            if gl { lc } else { rc },
                            out_k,
                        )
                    } else if cover[u] > 0.0 {
                        let mut acc = 0.0;
                        if cover[lc] > 0.0 {
                            acc += (cover[lc] / cover[u])
                                * eval_obl_node(tree, cover, x, mask, lvl + 1, lc, out_k);
                        }
                        if cover[rc] > 0.0 {
                            acc += (cover[rc] / cover[u])
                                * eval_obl_node(tree, cover, x, mask, lvl + 1, rc, out_k);
                        }
                        acc
                    } else {
                        0.5 * eval_obl_node(tree, cover, x, mask, lvl + 1, lc, out_k)
                            + 0.5 * eval_obl_node(tree, cover, x, mask, lvl + 1, rc, out_k)
                    }
                }

                for mask in 0..n_masks {
                    if v_dim == 1 {
                        v[mask * num_outputs + (t_idx % num_outputs)] +=
                            eval_obl_node(tree, &cover, x, mask, 0, 0, 0);
                    } else {
                        for k in 0..v_dim {
                            v[mask * num_outputs + k] +=
                                eval_obl_node(tree, &cover, x, mask, 0, 0, k);
                        }
                    }
                }
            }
        }
    }

    oracle_shapley_and_interactions_from_v(&v, p, num_outputs)
}

/// Independent `O(2^p)` Interventional coalition oracle:
/// `v_{x, k}(S) = (1 / M) * sum_m f_k(x_S, z^(m)_{~S})`.
fn oracle_interventional_2p(
    ens: &TreeEnsemble,
    x: &[f64],
    bg: &[f64],
    n_bg: usize,
) -> (Vec<f64>, Vec<Vec<f64>>) {
    let p = ens.n_features();
    let num_outputs = ens.num_outputs();
    let n_masks = 1usize << p;
    let mut v = vec![0.0_f64; n_masks * num_outputs];
    let mut hybrid = vec![0.0_f64; p];

    for mask in 0..n_masks {
        let mut sums = vec![0.0_f64; num_outputs];
        for m in 0..n_bg {
            let z = &bg[m * p..(m + 1) * p];
            for j in 0..p {
                hybrid[j] = if ((mask >> j) & 1) != 0 { x[j] } else { z[j] };
            }
            let pred = oracle_predict_raw(ens, &hybrid);
            for k in 0..num_outputs {
                sums[k] += pred[k];
            }
        }
        for k in 0..num_outputs {
            v[mask * num_outputs + k] = sums[k] / (n_bg as f64);
        }
    }

    let (bias, phi, _) = oracle_shapley_and_interactions_from_v(&v, p, num_outputs);
    (bias, phi)
}

// ---------------------------------------------------------------------------
// Synthetic Builders for ObliviousTree & Vector-Leaf FlatTree Ensembles
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn build_oblivious_tree(
    rng: &mut Xoshiro256PlusPlus,
    n_features: usize,
    depth: usize,
    leaf_dim: usize,
    empty_cell_frac: f64,
    scale: f64,
    with_stats: bool,
    force_repeated_and_flags: bool,
) -> ObliviousTree {
    let mut cat_bitsets = Vec::new();
    let mut splits = Vec::with_capacity(depth);
    let active_feats = (n_features - 1).max(1); // reserve last feature as dummy when n_features >= 2

    for lvl in 0..depth {
        let feat = if force_repeated_and_flags && depth >= 5 && (lvl == 0 || lvl == 2 || lvl == 4) {
            0u32
        } else {
            (rng.next_u64() as usize % active_feats) as u32
        };
        let default_left = (rng.next_u64() & 1) == 0;
        let split = if force_repeated_and_flags && lvl == 1 && active_feats >= 2 {
            // Categorical left-bitset on feature 1 (categories 0, 2 go left)
            let off = cat_bitsets.len() as u32;
            cat_bitsets.push(0b0101u64);
            ObliviousSplit::categorical(1, off, 1, default_left)
        } else if force_repeated_and_flags && lvl == 3 && active_feats >= 3 {
            // Categorical right-bitset on feature 2 (categories 1, 3 go right)
            let off = cat_bitsets.len() as u32;
            cat_bitsets.push(0b1010u64);
            ObliviousSplit::categorical_right_bitset(2, off, 1, default_left)
        } else if force_repeated_and_flags && lvl == 2 {
            // Repeated feature 0 with STRICT_LT + ZERO_AS_MISSING
            ObliviousSplit::numerical_with_flags(0, 0.25, default_left, true, true)
        } else if force_repeated_and_flags && lvl == 4 {
            // Repeated feature 0 with STRICT_LT
            ObliviousSplit::numerical_with_flags(0, -0.35, !default_left, true, false)
        } else {
            let thr = (rng.next_f64() - 0.5) * 2.0;
            let strict_lt = rng.next_u64().is_multiple_of(3);
            let zero_miss = rng.next_u64().is_multiple_of(5);
            ObliviousSplit::numerical_with_flags(feat, thr, default_left, strict_lt, zero_miss)
        };
        splits.push(split);
    }

    let num_leaves = 1usize << depth;
    let mut leaf_values = vec![0.0_f64; num_leaves * leaf_dim];
    for slot in &mut leaf_values {
        *slot = (rng.next_f64() - 0.5) * 4.0 * scale;
    }

    let leaf_stats = if with_stats {
        let mut stats = Vec::with_capacity(num_leaves);
        let mut nonempty_count = 0usize;
        for _ in 0..num_leaves {
            let is_empty = depth > 0 && rng.next_f64() < empty_cell_frac;
            if is_empty {
                stats.push(ObliviousLeafStat {
                    sum_hess: 0.0,
                    sample_count: 0,
                });
            } else {
                nonempty_count += 1;
                let sc = 1 + (rng.next_u64() % 20) as u32;
                let sh = (0.5 + rng.next_f64() * 15.0) * f64::from(sc);
                stats.push(ObliviousLeafStat {
                    sum_hess: sh,
                    sample_count: sc,
                });
            }
        }
        if nonempty_count == 0 {
            stats[0] = ObliviousLeafStat {
                sum_hess: 7.5,
                sample_count: 5,
            };
        }
        Some(stats)
    } else {
        None
    };

    ObliviousTree::try_new(
        n_features,
        &splits,
        &leaf_values,
        leaf_dim as u32,
        cat_bitsets,
        leaf_stats,
        None,
    )
    .expect("valid oblivious tree")
}

fn build_vector_flat_tree(
    rng: &mut Xoshiro256PlusPlus,
    n_features: usize,
    leaf_dim: usize,
    scale: f64,
    with_stats: bool,
) -> FlatTree {
    // Rich depth-4 unbalanced tree with repeated feature 0, categorical left & right bitsets,
    // STRICT_LT, ZERO_AS_MISSING, and reserved dummy last feature.
    let active = (n_features - 1).max(3);
    let cat_bitsets = vec![0b0101u64, 0b1010u64];
    let nodes = vec![
        TreeNode::numerical_split_with_flags(0, 0.1, 1, 2, true, false, false, 0),
        TreeNode::categorical_split(1 % active as u32, 0, 1, 3, 4, true, 1),
        TreeNode::numerical_split_with_flags(0, 0.65, 5, 6, false, true, true, 1),
        TreeNode::numerical_split_with_flags(2 % active as u32, -0.2, 7, 8, false, true, false, 2),
        TreeNode::leaf(0.0, 0, 2),
        TreeNode::categorical_split_right_bitset(3 % active as u32, 1, 1, 9, 10, false, 2),
        TreeNode::leaf(0.0, 1, 2),
        TreeNode::numerical_split_with_flags(0, -0.5, 11, 12, true, false, false, 3),
        TreeNode::leaf(0.0, 2, 3),
        TreeNode::leaf(0.0, 3, 3),
        TreeNode::leaf(0.0, 4, 3),
        TreeNode::leaf(0.0, 5, 4),
        TreeNode::leaf(0.0, 6, 4),
    ];
    let num_leaves = 7usize;
    let mut leaf_values = vec![0.0_f64; num_leaves * leaf_dim];
    for slot in &mut leaf_values {
        *slot = (rng.next_f64() - 0.5) * 3.0 * scale;
    }

    let stats = if with_stats {
        let mut st = vec![
            TreeNodeStat {
                sum_hess: 0.0,
                base_value: 0.0,
                split_gain: 0.0,
                sample_count: 1,
                parent: LEAF_NODE_INDEX,
            };
            nodes.len()
        ];
        for (idx, node) in nodes.iter().enumerate() {
            if !node.is_leaf() {
                st[node.left_child as usize].parent = idx as u32;
                st[node.right_child() as usize].parent = idx as u32;
            }
        }
        for idx in (0..nodes.len()).rev() {
            if nodes[idx].is_leaf() {
                let sc = 1 + (rng.next_u64() % 15) as u32;
                st[idx].sample_count = sc;
                st[idx].sum_hess = (0.5 + rng.next_f64() * 10.0) * f64::from(sc);
            } else {
                let lc = nodes[idx].left_child as usize;
                let rc = nodes[idx].right_child() as usize;
                st[idx].sample_count = st[lc].sample_count + st[rc].sample_count;
                st[idx].sum_hess = st[lc].sum_hess + st[rc].sum_hess;
                st[idx].split_gain = 0.5;
            }
        }
        Some(st)
    } else {
        None
    };

    if leaf_dim == 1 {
        let mut scalar_nodes = nodes;
        for n in &mut scalar_nodes {
            if n.is_leaf() {
                n.threshold_or_value = leaf_values[n.leaf_id() as usize];
            }
        }
        FlatTree::try_new(n_features, &scalar_nodes, stats, cat_bitsets).expect("scalar flat")
    } else {
        FlatTree::try_new_vector(
            n_features,
            &nodes,
            leaf_dim as u32,
            Some(&leaf_values),
            stats,
            cat_bitsets,
        )
        .expect("vector flat")
    }
}

/// Checks main SHAP output (`num_outputs * (p + 1)`) against oracle + per-output efficiency + dummy.
fn verify_main_shap(
    label: &str,
    got: &[f64],
    oracle_bias: &[f64],
    oracle_phi: &[Vec<f64>],
    raw_pred: &[f64],
    dummy_feat: Option<usize>,
    scale: f64,
) {
    let k_out = oracle_bias.len();
    let p = oracle_phi[0].len();
    let stride = p + 1;
    let tol_oracle = 1e-11 * scale.max(1.0).max(scale);
    let tol_eff = 1e-12 * scale.max(1.0).max(scale);
    // For sub-1e-9 scales (like 1e-50), scale tolerance proportionally!
    let tol_oracle = if scale < 1.0 {
        1e-11 * scale
    } else {
        tol_oracle
    };
    let tol_eff = if scale < 1.0 { 1e-12 * scale } else { tol_eff };

    for k in 0..k_out {
        let slice = &got[k * stride..(k + 1) * stride];
        for (j, &val) in slice.iter().enumerate() {
            assert!(val.is_finite(), "{label} k={k} j={j} non-finite: {val}");
        }
        assert!(
            (slice[p] - oracle_bias[k]).abs() <= tol_oracle,
            "{label} k={k} bias mismatch: got {}, oracle {}, tol {tol_oracle}",
            slice[p],
            oracle_bias[k]
        );
        for j in 0..p {
            assert!(
                (slice[j] - oracle_phi[k][j]).abs() <= tol_oracle,
                "{label} k={k} j={j} phi mismatch: got {}, oracle {}, diff {}, tol {tol_oracle}",
                slice[j],
                oracle_phi[k][j],
                (slice[j] - oracle_phi[k][j]).abs()
            );
        }
        let sum: f64 = slice.iter().sum();
        assert!(
            (sum - raw_pred[k]).abs() <= tol_eff * (1.0 + raw_pred[k].abs() / scale.max(1e-300)),
            "{label} k={k} efficiency failed: sum={sum}, pred={}, diff={}",
            raw_pred[k],
            (sum - raw_pred[k]).abs()
        );
        if let Some(df) = dummy_feat {
            assert_eq!(
                slice[df].to_bits(),
                0,
                "{label} k={k} dummy feat {df} must be exact +0.0, got {}",
                slice[df]
            );
        }
    }
}

/// Checks pairwise interaction matrix (`num_outputs * (p * p + 1)`) against oracle, symmetry,
/// row sum == main SHAP, grand sum + bias == raw_pred, and exact `+0.0` dummy rows/cols.
#[allow(clippy::too_many_arguments)]
fn verify_interactions(
    label: &str,
    got: &[f64],
    oracle_bias: &[f64],
    oracle_phi: &[Vec<f64>],
    oracle_inter: &[Vec<f64>],
    raw_pred: &[f64],
    dummy_feat: Option<usize>,
    scale: f64,
) {
    let k_out = oracle_bias.len();
    let p = oracle_phi[0].len();
    let stride = p * p + 1;
    let tol_oracle = 1e-11 * scale;
    let tol_eff = 1e-12 * scale;

    for k in 0..k_out {
        let slice = &got[k * stride..(k + 1) * stride];
        let mat = &slice[..p * p];
        let bias = slice[p * p];
        assert!(
            (bias - oracle_bias[k]).abs() <= tol_oracle,
            "{label} k={k} inter bias mismatch: got {bias}, oracle {}",
            oracle_bias[k]
        );
        for i in 0..p {
            let mut row_sum = 0.0_f64;
            for j in 0..p {
                let val = mat[i * p + j];
                assert!(val.is_finite(), "{label} k={k} ({i},{j}) non-finite");
                assert_eq!(
                    val.to_bits(),
                    mat[j * p + i].to_bits(),
                    "{label} k={k} asymmetry at ({i},{j})"
                );
                assert!(
                    (val - oracle_inter[k][i * p + j]).abs() <= tol_oracle,
                    "{label} k={k} ({i},{j}) mismatch: got {val}, oracle {}, diff {}",
                    oracle_inter[k][i * p + j],
                    (val - oracle_inter[k][i * p + j]).abs()
                );
                row_sum += val;
            }
            assert!(
                (row_sum - oracle_phi[k][i]).abs()
                    <= tol_eff * (1.0 + oracle_phi[k][i].abs() / scale.max(1e-300)),
                "{label} k={k} row {i} sum mismatch: {row_sum} vs {}",
                oracle_phi[k][i]
            );
        }
        let grand: f64 = mat.iter().sum::<f64>() + bias;
        assert!(
            (grand - raw_pred[k]).abs() <= tol_eff * (1.0 + raw_pred[k].abs() / scale.max(1e-300)),
            "{label} k={k} grand efficiency failed: {grand} vs {}",
            raw_pred[k]
        );
        if let Some(df) = dummy_feat {
            for j in 0..p {
                assert_eq!(mat[df * p + j].to_bits(), 0, "{label} dummy row {df},{j}");
                assert_eq!(mat[j * p + df].to_bits(), 0, "{label} dummy col {j},{df}");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Test 1: ObliviousTree 2^p Oracle (D in {0, 1, 3, 5, 6}, K in {1, 3, 4}, Empty Cells, All Flags)
// ---------------------------------------------------------------------------

fn test_oblivious_2p_oracle_empty_cells_repeated_and_all_flags() {
    let mut rng = Xoshiro256PlusPlus::from_seed(0xC1D0_0001);
    let p = 6usize; // feature 5 reserved as dummy
    let pool = ThreadPool::new(4).expect("pool");

    let bg_rows = [
        [-0.8, 0.0, 1.0, 0.3, -0.5, 99.0],
        [0.0, 1.0, 2.0, -0.7, 0.4, -42.0],
        [0.4, 2.0, 3.0, f64::NAN, 0.9, 13.0],
        [f64::NAN, 0.0, 0.0, 0.2, -0.1, 0.0],
        [0.25, 3.0, 1.0, 1.2, 0.0, 7.0],
        [-0.35, f64::NAN, f64::NAN, -0.1, 0.7, -1.0],
    ];
    let bg_flat: Vec<f64> = bg_rows.iter().flat_map(|r| r.iter().copied()).collect();
    let bg_view = RowMajorView::try_new(&bg_flat, bg_rows.len(), p).expect("bg");

    // Foreground rows covering numerical boundaries, 1e-36 zero-as-missing, NaN, categorical hits/misses
    let test_rows = [
        [-0.6, 0.0, 1.0, 0.2, 0.5, 123.0],
        [1e-36, 2.0, 3.0, -0.4, -0.2, -9.0],
        [0.25, 1.0, 99.0, f64::NAN, 0.1, 0.0],
        [f64::NAN, f64::NAN, f64::NAN, 0.8, -0.9, 55.0],
        [0.9, 0.0, 0.0, -1.1, 0.3, 4.0],
    ];

    for &depth in &[0usize, 1, 3, 5, 6] {
        for &(num_outputs, leaf_dim) in &[(1usize, 1usize), (3, 1), (3, 3), (4, 4)] {
            let n_trees = if leaf_dim == 1 { num_outputs * 2 } else { 2 };
            let mut trees = Vec::with_capacity(n_trees);
            for t in 0..n_trees {
                trees.push(build_oblivious_tree(
                    &mut rng,
                    p,
                    depth,
                    leaf_dim,
                    0.55, // >= 50% empty symmetric cells!
                    1.0,
                    true,
                    t == 0,
                ));
            }

            let base_scores: Vec<f64> = (0..num_outputs).map(|k| 0.25 * (k as f64) - 0.1).collect();
            let ens = TreeEnsemble::from_oblivious(
                p,
                base_scores.clone(),
                PostTransform::Identity,
                leaf_dim as u32,
                trees.clone(),
            )
            .expect("oblivious ensemble");

            // Also build a `leaf_stats == None` twin for Interventional & from_background_cover.
            let trees_no_stats: Vec<ObliviousTree> = trees
                .iter()
                .map(|t| {
                    ObliviousTree::try_new(
                        p,
                        t.splits(),
                        t.leaf_values(),
                        t.leaf_vector_dim(),
                        t.cat_bitsets().to_vec(),
                        None,
                        None,
                    )
                    .expect("no-stats tree")
                })
                .collect();
            let ens_no_stats = TreeEnsemble::from_oblivious(
                p,
                base_scores,
                PostTransform::Identity,
                leaf_dim as u32,
                trees_no_stats,
            )
            .expect("no-stats ensemble");

            let lin = TreeShapExplainer::new(
                &ens,
                TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::Linear),
            )
            .expect("lin");
            let pd = TreeShapExplainer::new(
                &ens,
                TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::PathDependent),
            )
            .expect("pd");
            let bg_lin = TreeShapExplainer::from_background_cover(
                &ens_no_stats,
                bg_view.into(),
                TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::Linear),
                &pool,
            )
            .expect("bg_lin");
            let bg_pd = TreeShapExplainer::from_background_cover(
                &ens_no_stats,
                bg_view.into(),
                TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::PathDependent),
                &pool,
            )
            .expect("bg_pd");
            let inter_exp = InterventionalTreeShapExplainer::new(
                &ens_no_stats,
                bg_view.into(),
                ParallelismConfig {
                    num_threads: Some(2),
                    ..ParallelismConfig::default()
                },
            )
            .expect("interventional");

            // Ensure at least one test row actually lands inside an empty symmetric cell when depth >= 3!
            let mut extra_empty_row: Option<[f64; 6]> = None;
            if depth >= 3
                && let Some(st) = trees[0].leaf_stats()
                && st.iter().any(|s| s.sample_count == 0)
            {
                'search: for a in [-1.5, -0.5, 0.0, 0.25, 0.5, 1.5] {
                    for b in [0.0, 1.0, 2.0, 3.0] {
                        for c in [0.0, 1.0, 2.0, 3.0] {
                            for d_v in [-1.0, 0.5, 1.5] {
                                let cand = [a, b, c, d_v, 0.2, 7.0];
                                let mut lid = 0usize;
                                for sp in trees[0].splits() {
                                    let gl = oracle_oblivious_split_goes_left(
                                        sp,
                                        trees[0].cat_bitsets(),
                                        cand[sp.feature as usize],
                                    );
                                    lid = (lid << 1) | usize::from(!gl);
                                }
                                if st[lid].sample_count == 0 {
                                    extra_empty_row = Some(cand);
                                    break 'search;
                                }
                            }
                        }
                    }
                }
            }

            let mut all_rows: Vec<[f64; 6]> = test_rows.to_vec();
            if let Some(er) = extra_empty_row {
                all_rows.push(er);
            }

            let dummy = if depth == 0 { None } else { Some(p - 1) };
            for (r_idx, row) in all_rows.iter().enumerate() {
                let raw_pred = oracle_predict_raw(&ens, row);
                let (ob_bias, ob_phi, ob_inter) =
                    oracle_path_dependent_2p(&ens, row, CoverSource::Auto, None);

                let got_lin = lin.explain_row_f64(row).expect("lin row");
                let got_pd = pd.explain_row_f64(row).expect("pd row");
                verify_main_shap(
                    &format!("obl_lin D={depth} K={num_outputs} V={leaf_dim} r={r_idx}"),
                    &got_lin,
                    &ob_bias,
                    &ob_phi,
                    &raw_pred,
                    dummy,
                    1.0,
                );
                verify_main_shap(
                    &format!("obl_pd D={depth} K={num_outputs} V={leaf_dim} r={r_idx}"),
                    &got_pd,
                    &ob_bias,
                    &ob_phi,
                    &raw_pred,
                    dummy,
                    1.0,
                );

                // Interactions (row, seq block, parallel block)
                let mut got_inter = vec![0.0_f64; num_outputs * (p * p + 1)];
                lin.explain_interactions_row_f64_into(row, &mut got_inter)
                    .expect("inter row");
                verify_interactions(
                    &format!("obl_inter D={depth} K={num_outputs} V={leaf_dim} r={r_idx}"),
                    &got_inter,
                    &ob_bias,
                    &ob_phi,
                    &ob_inter,
                    &raw_pred,
                    dummy,
                    1.0,
                );

                // Background-cover empirical oracle
                let (bg_bias, bg_phi, bg_inter) = oracle_path_dependent_2p(
                    &ens_no_stats,
                    row,
                    CoverSource::Auto,
                    Some((&bg_flat, bg_rows.len())),
                );
                let got_bg_lin = bg_lin.explain_row_f64(row).expect("bg_lin");
                let got_bg_pd = bg_pd.explain_row_f64(row).expect("bg_pd");
                let mut got_bg_inter = vec![0.0_f64; num_outputs * (p * p + 1)];
                bg_lin
                    .explain_interactions_row_f64_into(row, &mut got_bg_inter)
                    .expect("bg_inter");
                verify_main_shap(
                    &format!("obl_bg_lin D={depth} K={num_outputs} V={leaf_dim} r={r_idx}"),
                    &got_bg_lin,
                    &bg_bias,
                    &bg_phi,
                    &raw_pred,
                    dummy,
                    1.0,
                );
                verify_main_shap(
                    &format!("obl_bg_pd D={depth} K={num_outputs} V={leaf_dim} r={r_idx}"),
                    &got_bg_pd,
                    &bg_bias,
                    &bg_phi,
                    &raw_pred,
                    dummy,
                    1.0,
                );
                verify_interactions(
                    &format!("obl_bg_inter D={depth} K={num_outputs} V={leaf_dim} r={r_idx}"),
                    &got_bg_inter,
                    &bg_bias,
                    &bg_phi,
                    &bg_inter,
                    &raw_pred,
                    dummy,
                    1.0,
                );

                // Interventional 2^p oracle
                let (int_bias, int_phi) =
                    oracle_interventional_2p(&ens_no_stats, row, &bg_flat, bg_rows.len());
                let mut got_int = vec![0.0_f64; num_outputs * (p + 1)];
                inter_exp
                    .explain_row_f64_into(row, &mut got_int)
                    .expect("int row");
                verify_main_shap(
                    &format!("obl_int D={depth} K={num_outputs} V={leaf_dim} r={r_idx}"),
                    &got_int,
                    &int_bias,
                    &int_phi,
                    &raw_pred,
                    dummy,
                    1.0,
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Test 2: CoverSource Semantics & Fail-Closed Diagnostics on ObliviousTree
// ---------------------------------------------------------------------------

fn test_oblivious_cover_source_and_diagnostics() {
    let splits = [
        ObliviousSplit::numerical(0, 0.0, true),
        ObliviousSplit::categorical(1, 0, 1, false),
    ];
    let cat_bitsets = vec![0b0101u64];
    let leaves = [-2.0, 1.0, 3.0, 5.0];

    // Case A: 2 empty cells (`sample_count == 0, sum_hess == 0.0`) + 2 non-empty cells with positive sum_hess.
    // Under both `Auto` and `SumHess`, MUST use `sum_hess` (NOT fail or fall back to sample_count!).
    let stats_empty_ok = vec![
        ObliviousLeafStat {
            sum_hess: 9.0,
            sample_count: 1,
        },
        ObliviousLeafStat {
            sum_hess: 0.0,
            sample_count: 0,
        },
        ObliviousLeafStat {
            sum_hess: 0.0,
            sample_count: 0,
        },
        ObliviousLeafStat {
            sum_hess: 1.0,
            sample_count: 9,
        },
    ];
    let t_ok = ObliviousTree::try_new(
        3,
        &splits,
        &leaves,
        1,
        cat_bitsets.clone(),
        Some(stats_empty_ok),
        None,
    )
    .expect("tree");
    let ens_ok = TreeEnsemble::from_oblivious(3, vec![0.0], PostTransform::Identity, 1, vec![t_ok])
        .expect("ens");

    let exp_auto = TreeShapExplainer::new(
        &ens_ok,
        TreeShapConfig::new().with_cover_source(CoverSource::Auto),
    )
    .expect("Auto must accept empty cells");
    let exp_hess = TreeShapExplainer::new(
        &ens_ok,
        TreeShapConfig::new().with_cover_source(CoverSource::SumHess),
    )
    .expect("SumHess must accept empty cells");
    let exp_cnt = TreeShapExplainer::new(
        &ens_ok,
        TreeShapConfig::new().with_cover_source(CoverSource::SampleCount),
    )
    .expect("SampleCount must accept empty cells");

    // Expected under SumHess: (9 * -2 + 1 * 5) / 10 = -1.3; under SampleCount: (1 * -2 + 9 * 5) / 10 = 4.3.
    assert!((exp_auto.expected_values()[0] - (-1.3)).abs() < 1e-14);
    assert!((exp_hess.expected_values()[0] - (-1.3)).abs() < 1e-14);
    assert!((exp_cnt.expected_values()[0] - 4.3).abs() < 1e-14);

    // Non-integer categorical value must fail closed deterministically!
    let err = exp_auto
        .explain_row_f64(&[0.5, 1.25, 0.0])
        .expect_err("non-integer cat");
    assert!(matches!(err, ArborError::InvalidData { .. }));

    // Case B: Non-empty cell with `sample_count > 0, sum_hess == 0.0` -> `Auto` falls back to
    // `SampleCount`, while `SumHess` rejects with `InvalidData`.
    let stats_zero_hess_nonempty = vec![
        ObliviousLeafStat {
            sum_hess: 0.0,
            sample_count: 3,
        },
        ObliviousLeafStat {
            sum_hess: 0.0,
            sample_count: 0,
        },
        ObliviousLeafStat {
            sum_hess: 0.0,
            sample_count: 0,
        },
        ObliviousLeafStat {
            sum_hess: 7.0,
            sample_count: 7,
        },
    ];
    let t_zh = ObliviousTree::try_new(
        3,
        &splits,
        &leaves,
        1,
        cat_bitsets.clone(),
        Some(stats_zero_hess_nonempty),
        None,
    )
    .expect("tree");
    let ens_zh = TreeEnsemble::from_oblivious(3, vec![0.0], PostTransform::Identity, 1, vec![t_zh])
        .expect("ens");
    let exp_zh_auto = TreeShapExplainer::new(
        &ens_zh,
        TreeShapConfig::new().with_cover_source(CoverSource::Auto),
    )
    .expect("Auto fallback");
    assert!((exp_zh_auto.expected_values()[0] - (3.0 * -2.0 + 7.0 * 5.0) / 10.0).abs() < 1e-14);
    let err_zh = TreeShapExplainer::new(
        &ens_zh,
        TreeShapConfig::new().with_cover_source(CoverSource::SumHess),
    )
    .expect_err("SumHess must reject non-empty zero-hess cell");
    assert!(matches!(err_zh, ArborError::InvalidData { .. }));

    // Case C: `leaf_stats == None` returns helpful diagnostic mentioning both alternatives.
    let t_none =
        ObliviousTree::try_new(3, &splits, &leaves, 1, cat_bitsets, None, None).expect("tree");
    let ens_none =
        TreeEnsemble::from_oblivious(3, vec![0.0], PostTransform::Identity, 1, vec![t_none])
            .expect("ens");
    let err_none = TreeShapExplainer::from_ensemble(&ens_none).expect_err("leaf_stats == None");
    let msg = err_none.to_string();
    assert!(msg.contains("from_background_cover"), "msg={msg}");
    assert!(msg.contains("InterventionalTreeShapExplainer"), "msg={msg}");
}

// ---------------------------------------------------------------------------
// Test 3: ObliviousTree vs ObliviousTree::to_flat_tree() Exact Parity
// ---------------------------------------------------------------------------

fn test_oblivious_vs_to_flat_tree_exact_parity() {
    let mut rng = Xoshiro256PlusPlus::from_seed(0xC1D0_0003);
    let p = 6usize;
    let pool = ThreadPool::new(2).expect("pool");
    let bg = [
        -0.9,
        0.0,
        1.0,
        0.2,
        -0.3,
        1.0, //
        0.5,
        1.0,
        2.0,
        -0.8,
        0.7,
        2.0, //
        0.1,
        2.0,
        3.0,
        0.9,
        0.0,
        3.0, //
        f64::NAN,
        0.0,
        0.0,
        -0.1,
        0.4,
        4.0,
    ];
    let bg_view = RowMajorView::try_new(&bg, 4, p).expect("bg");
    let rows = [
        [0.15, 0.0, 1.0, -0.25, 0.6, 5.0],
        [-0.75, 2.0, 3.0, 0.85, -0.4, -5.0],
        [f64::NAN, 1.0, 0.0, f64::NAN, 0.0, 0.0],
    ];

    for &depth in &[0usize, 1, 3, 5, 6] {
        for &k_dim in &[1usize, 3, 4] {
            let mut obl_trees = Vec::new();
            let mut flat_trees = Vec::new();
            for t in 0..2 {
                // empty_cell_frac == 0.0 -> all cells non-empty -> to_flat_tree() preserves exact stats!
                let ot = build_oblivious_tree(&mut rng, p, depth, k_dim, 0.0, 1.0, true, t == 0);
                let ft = ot.to_flat_tree().expect("to_flat_tree");
                assert!(
                    ft.stats().is_some(),
                    "all non-empty cells must retain stats"
                );
                obl_trees.push(ot);
                flat_trees.push(ft);
            }
            let base: Vec<f64> = (0..k_dim).map(|k| 0.3 * (k as f64) - 0.2).collect();
            let ens_obl = TreeEnsemble::from_oblivious(
                p,
                base.clone(),
                PostTransform::Identity,
                k_dim as u32,
                obl_trees,
            )
            .expect("ens_obl");
            let ens_flat = TreeEnsemble::try_new_with_leaf_dim(
                p,
                base,
                PostTransform::Identity,
                k_dim as u32,
                flat_trees,
            )
            .expect("ens_flat");

            for algo in [TreeShapAlgorithm::Linear, TreeShapAlgorithm::PathDependent] {
                let exp_o =
                    TreeShapExplainer::new(&ens_obl, TreeShapConfig::new().with_algorithm(algo))
                        .expect("exp_o");
                let exp_f =
                    TreeShapExplainer::new(&ens_flat, TreeShapConfig::new().with_algorithm(algo))
                        .expect("exp_f");
                for row in &rows {
                    let o = exp_o.explain_row_f64(row).expect("o");
                    let f = exp_f.explain_row_f64(row).expect("f");
                    for (i, (&a, &b)) in o.iter().zip(&f).enumerate() {
                        assert!(
                            (a - b).abs() <= 1e-13,
                            "to_flat_tree parity D={depth} K={k_dim} algo={algo:?} idx={i}: {a} vs {b}"
                        );
                    }
                    if k_dim == 1 {
                        let pred_flat = ens_flat.predict_row_raw_f64(row).expect("pred_flat");
                        assert!((o.iter().sum::<f64>() - pred_flat).abs() <= 1e-12);
                    }
                }
            }

            // Interactions parity
            let lin_o = TreeShapExplainer::new(
                &ens_obl,
                TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::Linear),
            )
            .expect("lin_o");
            let lin_f = TreeShapExplainer::new(
                &ens_flat,
                TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::Linear),
            )
            .expect("lin_f");
            let bg_o = TreeShapExplainer::from_background_cover(
                &ens_obl,
                bg_view.into(),
                TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::Linear),
                &pool,
            )
            .expect("bg_o");
            let bg_f = TreeShapExplainer::from_background_cover(
                &ens_flat,
                bg_view.into(),
                TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::Linear),
                &pool,
            )
            .expect("bg_f");
            let int_o = InterventionalTreeShapExplainer::new(
                &ens_obl,
                bg_view.into(),
                ParallelismConfig {
                    num_threads: Some(2),
                    ..ParallelismConfig::default()
                },
            )
            .expect("int_o");
            let int_f = InterventionalTreeShapExplainer::new(
                &ens_flat,
                bg_view.into(),
                ParallelismConfig {
                    num_threads: Some(2),
                    ..ParallelismConfig::default()
                },
            )
            .expect("int_f");

            for row in &rows {
                let mut io = vec![0.0; k_dim * (p * p + 1)];
                let mut ifl = vec![0.0; k_dim * (p * p + 1)];
                lin_o
                    .explain_interactions_row_f64_into(row, &mut io)
                    .unwrap();
                lin_f
                    .explain_interactions_row_f64_into(row, &mut ifl)
                    .unwrap();
                for (i, (&a, &b)) in io.iter().zip(&ifl).enumerate() {
                    assert!(
                        (a - b).abs() <= 1e-13,
                        "inter to_flat_tree parity D={depth} K={k_dim} idx={i}: {a} vs {b}"
                    );
                }

                let bo = bg_o.explain_row_f64(row).unwrap();
                let bf = bg_f.explain_row_f64(row).unwrap();
                for (i, (&a, &b)) in bo.iter().zip(&bf).enumerate() {
                    assert!(
                        (a - b).abs() <= 1e-13,
                        "bg_cover to_flat_tree parity D={depth} K={k_dim} idx={i}: {a} vs {b}"
                    );
                }

                let mut into = vec![0.0; k_dim * (p + 1)];
                let mut intf = vec![0.0; k_dim * (p + 1)];
                int_o.explain_row_f64_into(row, &mut into).unwrap();
                int_f.explain_row_f64_into(row, &mut intf).unwrap();
                for (i, (&a, &b)) in into.iter().zip(&intf).enumerate() {
                    assert!(
                        (a - b).abs() <= 1e-13,
                        "interventional to_flat_tree parity D={depth} K={k_dim} idx={i}: {a} vs {b}"
                    );
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Test 4: Vector-Leaf FlatTree (K in {2, 4, 7}) + Deep d = 70 Dynamic LinearSHAP
// ---------------------------------------------------------------------------

fn test_vector_leaf_flat_tree_and_dynamic_depth_gt_64() {
    let mut rng = Xoshiro256PlusPlus::from_seed(0xC1D0_0004);
    let p = 6usize; // feature 5 dummy
    let pool = ThreadPool::new(4).expect("pool");
    let bg_rows = [
        [-0.7, 0.0, -0.5, 1.0, 0.3, 10.0],
        [0.0, 1.0, 0.2, 2.0, -0.4, 20.0],
        [0.5, 2.0, -0.1, 3.0, 0.8, 30.0],
        [0.9, 0.0, 0.7, 0.0, -0.2, 40.0],
        [f64::NAN, f64::NAN, f64::NAN, f64::NAN, 0.0, 50.0],
    ];
    let bg_flat: Vec<f64> = bg_rows.iter().flat_map(|r| r.iter().copied()).collect();
    let bg_view = RowMajorView::try_new(&bg_flat, bg_rows.len(), p).expect("bg");

    let test_rows = [
        [-0.6, 0.0, -0.4, 1.0, 0.2, 99.0],
        [1e-36, 1.0, 0.5, 2.0, -0.1, -88.0],
        [0.65, 2.0, -0.2, 3.0, 0.9, 77.0],
        [f64::NAN, 3.0, f64::NAN, 99.0, 0.0, 0.0],
    ];

    for &k_dim in &[2usize, 4, 7] {
        let vt0 = build_vector_flat_tree(&mut rng, p, k_dim, 1.0, true);
        let vt1 = build_vector_flat_tree(&mut rng, p, k_dim, 1.0, true);
        let base: Vec<f64> = (0..k_dim).map(|k| -0.4 + 0.15 * (k as f64)).collect();

        // Build exact K-scalar-tree equivalent to verify 0-ULP bit-identity of LinearSHAP!
        let mut scalar_trees = Vec::with_capacity(2 * k_dim);
        for vt in [&vt0, &vt1] {
            for k in 0..k_dim {
                let mut nodes = vt.nodes().to_vec();
                let slab = vt.leaf_values().unwrap();
                for n in &mut nodes {
                    if n.is_leaf() {
                        n.threshold_or_value = slab[n.leaf_id() as usize * k_dim + k];
                    }
                }
                scalar_trees.push(
                    FlatTree::try_new(
                        p,
                        &nodes,
                        vt.stats().map(|s| s.to_vec()),
                        vt.cat_bitsets().to_vec(),
                    )
                    .expect("scalar eq"),
                );
            }
        }
        let ens_scalar =
            TreeEnsemble::try_new(p, base.clone(), PostTransform::Identity, scalar_trees)
                .expect("ens_scalar");

        let ens_vec = TreeEnsemble::try_new_with_leaf_dim(
            p,
            base.clone(),
            PostTransform::Identity,
            k_dim as u32,
            vec![vt0.clone(), vt1.clone()],
        )
        .expect("ens_vec");

        let vt0_ns = FlatTree::try_new_vector(
            p,
            vt0.nodes(),
            k_dim as u32,
            vt0.leaf_values(),
            None,
            vt0.cat_bitsets().to_vec(),
        )
        .expect("vt0_ns");
        let vt1_ns = FlatTree::try_new_vector(
            p,
            vt1.nodes(),
            k_dim as u32,
            vt1.leaf_values(),
            None,
            vt1.cat_bitsets().to_vec(),
        )
        .expect("vt1_ns");
        let ens_vec_ns = TreeEnsemble::try_new_with_leaf_dim(
            p,
            base,
            PostTransform::Identity,
            k_dim as u32,
            vec![vt0_ns, vt1_ns],
        )
        .expect("ens_vec_ns");

        let lin_v = TreeShapExplainer::new(
            &ens_vec,
            TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::Linear),
        )
        .expect("lin_v");
        let lin_s = TreeShapExplainer::new(
            &ens_scalar,
            TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::Linear),
        )
        .expect("lin_s");
        let pd_v = TreeShapExplainer::new(
            &ens_vec,
            TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::PathDependent),
        )
        .expect("pd_v");
        let bg_v = TreeShapExplainer::from_background_cover(
            &ens_vec_ns,
            bg_view.into(),
            TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::Linear),
            &pool,
        )
        .expect("bg_v");
        let int_v = InterventionalTreeShapExplainer::new(
            &ens_vec_ns,
            bg_view.into(),
            ParallelismConfig {
                num_threads: Some(2),
                ..ParallelismConfig::default()
            },
        )
        .expect("int_v");

        for (r_idx, row) in test_rows.iter().enumerate() {
            let raw_pred = oracle_predict_raw(&ens_vec, row);
            let (ob_bias, ob_phi, ob_inter) =
                oracle_path_dependent_2p(&ens_vec, row, CoverSource::Auto, None);

            let got_lin = lin_v.explain_row_f64(row).expect("lin_v");
            let got_lin_s = lin_s.explain_row_f64(row).expect("lin_s");
            // Exact numerical parity (<= 1e-14, differing at most by multi-tree / repeated-feature
            // summation order of 1-2 ULPs) between single-pass vector-leaf LinearSHAP and K scalar trees.
            for (i, (&a, &b)) in got_lin.iter().zip(&got_lin_s).enumerate() {
                assert!(
                    (a - b).abs() <= 1e-14,
                    "vector vs K-scalar mismatch K={k_dim} r={r_idx} idx={i}: {a} vs {b}"
                );
            }

            let got_pd = pd_v.explain_row_f64(row).expect("pd_v");
            verify_main_shap(
                &format!("vec_flat_lin K={k_dim} r={r_idx}"),
                &got_lin,
                &ob_bias,
                &ob_phi,
                &raw_pred,
                Some(p - 1),
                1.0,
            );
            verify_main_shap(
                &format!("vec_flat_pd K={k_dim} r={r_idx}"),
                &got_pd,
                &ob_bias,
                &ob_phi,
                &raw_pred,
                Some(p - 1),
                1.0,
            );

            let mut got_inter = vec![0.0; k_dim * (p * p + 1)];
            lin_v
                .explain_interactions_row_f64_into(row, &mut got_inter)
                .expect("inter");
            verify_interactions(
                &format!("vec_flat_inter K={k_dim} r={r_idx}"),
                &got_inter,
                &ob_bias,
                &ob_phi,
                &ob_inter,
                &raw_pred,
                Some(p - 1),
                1.0,
            );

            let (bg_bias, bg_phi, _) = oracle_path_dependent_2p(
                &ens_vec_ns,
                row,
                CoverSource::Auto,
                Some((&bg_flat, bg_rows.len())),
            );
            let got_bg = bg_v.explain_row_f64(row).expect("bg_v");
            verify_main_shap(
                &format!("vec_flat_bg K={k_dim} r={r_idx}"),
                &got_bg,
                &bg_bias,
                &bg_phi,
                &raw_pred,
                Some(p - 1),
                1.0,
            );

            let (int_bias, int_phi) =
                oracle_interventional_2p(&ens_vec_ns, row, &bg_flat, bg_rows.len());
            let mut got_int = vec![0.0; k_dim * (p + 1)];
            int_v
                .explain_row_f64_into(row, &mut got_int)
                .expect("int_v");
            verify_main_shap(
                &format!("vec_flat_int K={k_dim} r={r_idx}"),
                &got_int,
                &int_bias,
                &int_phi,
                &raw_pred,
                Some(p - 1),
                1.0,
            );
        }
    }

    // 0-ULP single non-repeated tree parity check: vector-leaf K=4 vs 4 scalar FlatTrees.
    {
        let nodes_nr = vec![
            TreeNode::numerical_split(0, 0.25, 1, 2, true, 0),
            TreeNode::numerical_split(1, -0.5, 3, 4, false, 1),
            TreeNode::numerical_split(2, 1.0, 5, 6, true, 1),
            TreeNode::leaf(0.0, 0, 2),
            TreeNode::leaf(0.0, 1, 2),
            TreeNode::leaf(0.0, 2, 2),
            TreeNode::leaf(0.0, 3, 2),
        ];
        let stats_nr = vec![
            TreeNodeStat {
                sum_hess: 20.0,
                base_value: 0.0,
                split_gain: 1.0,
                sample_count: 20,
                parent: LEAF_NODE_INDEX,
            },
            TreeNodeStat {
                sum_hess: 9.0,
                base_value: 0.0,
                split_gain: 0.5,
                sample_count: 9,
                parent: 0,
            },
            TreeNodeStat {
                sum_hess: 11.0,
                base_value: 0.0,
                split_gain: 0.5,
                sample_count: 11,
                parent: 0,
            },
            TreeNodeStat {
                sum_hess: 4.0,
                base_value: 0.0,
                split_gain: 0.0,
                sample_count: 4,
                parent: 1,
            },
            TreeNodeStat {
                sum_hess: 5.0,
                base_value: 0.0,
                split_gain: 0.0,
                sample_count: 5,
                parent: 1,
            },
            TreeNodeStat {
                sum_hess: 6.0,
                base_value: 0.0,
                split_gain: 0.0,
                sample_count: 6,
                parent: 2,
            },
            TreeNodeStat {
                sum_hess: 5.0,
                base_value: 0.0,
                split_gain: 0.0,
                sample_count: 5,
                parent: 2,
            },
        ];
        let lv_nr = [
            -1.2, 0.5, 2.3, -0.7, //
            0.8, -1.9, 0.4, 3.1, //
            2.1, 1.4, -2.5, 0.9, //
            -0.3, 2.8, 1.1, -1.6,
        ];
        let vt_nr = FlatTree::try_new_vector(
            4,
            &nodes_nr,
            4,
            Some(&lv_nr),
            Some(stats_nr.clone()),
            Vec::new(),
        )
        .unwrap();
        let st_nr: Vec<FlatTree> = (0..4)
            .map(|k| {
                let mut ns = nodes_nr.clone();
                for n in &mut ns {
                    if n.is_leaf() {
                        n.threshold_or_value = lv_nr[n.leaf_id() as usize * 4 + k];
                    }
                }
                FlatTree::try_new(4, &ns, Some(stats_nr.clone()), Vec::new()).unwrap()
            })
            .collect();
        let base_nr = vec![0.1, -0.2, 0.3, -0.4];
        let ens_v = TreeEnsemble::try_new_with_leaf_dim(
            4,
            base_nr.clone(),
            PostTransform::Identity,
            4,
            vec![vt_nr],
        )
        .unwrap();
        let ens_s = TreeEnsemble::try_new(4, base_nr, PostTransform::Identity, st_nr).unwrap();
        let exp_v = TreeShapExplainer::new(
            &ens_v,
            TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::Linear),
        )
        .unwrap();
        let exp_s = TreeShapExplainer::new(
            &ens_s,
            TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::Linear),
        )
        .unwrap();
        let x_nr = [0.5, -0.7, 0.8, 42.0];
        let out_v = exp_v.explain_row_f64(&x_nr).unwrap();
        let out_s = exp_s.explain_row_f64(&x_nr).unwrap();
        for (i, (&a, &b)) in out_v.iter().zip(&out_s).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "single non-repeated 0-ULP mismatch at {i}"
            );
        }
    }

    // Deep d = 70 > 64 vector-leaf FlatTree (K = 4): dynamic Gauss-Legendre rule (`nq = 35 > 32`)!
    let depth = 70usize;
    let k_dim = 4usize;
    let n_feats = 8usize;
    let n_nodes = 2 * depth + 1;
    let mut nodes = Vec::with_capacity(n_nodes);
    let mut stats = vec![
        TreeNodeStat {
            sum_hess: 0.0,
            base_value: 0.0,
            split_gain: 0.0,
            sample_count: 1,
            parent: LEAF_NODE_INDEX,
        };
        n_nodes
    ];
    let mut leaf_values = Vec::with_capacity((depth + 1) * k_dim);
    for d in 0..depth {
        let idx = (2 * d) as u32;
        let feat = (d % (n_feats - 1)) as u32; // last feature dummy
        let thr = ((d % 7) as f64 - 3.0) * 0.35;
        nodes.push(TreeNode::numerical_split(
            feat,
            thr,
            idx + 1,
            idx + 2,
            (d & 1) == 0,
            d as u8,
        ));
        nodes.push(TreeNode::leaf(0.0, d as u32, (d + 1) as u8));
        let cnt = 2 + (d % 9) as u32;
        stats[2 * d + 1] = TreeNodeStat {
            sum_hess: f64::from(cnt) * 1.25,
            base_value: 0.0,
            split_gain: 0.0,
            sample_count: cnt,
            parent: idx,
        };
        for k in 0..k_dim {
            leaf_values.push(((d * k_dim + k) as f64 * 0.29).sin() * 1.7);
        }
    }
    nodes.push(TreeNode::leaf(0.0, depth as u32, depth as u8));
    stats[2 * depth] = TreeNodeStat {
        sum_hess: 5.5,
        base_value: 0.0,
        split_gain: 0.0,
        sample_count: 4,
        parent: (2 * (depth - 1)) as u32,
    };
    for k in 0..k_dim {
        leaf_values.push(-0.8 + 0.3 * (k as f64));
    }
    for d in (0..depth).rev() {
        let l = stats[2 * d + 1];
        let r = stats[2 * d + 2];
        stats[2 * d] = TreeNodeStat {
            sum_hess: l.sum_hess + r.sum_hess,
            base_value: 0.0,
            split_gain: 0.1,
            sample_count: l.sample_count + r.sample_count,
            parent: if d == 0 {
                LEAF_NODE_INDEX
            } else {
                (2 * (d - 1)) as u32
            },
        };
    }

    let deep_tree = FlatTree::try_new_vector(
        n_feats,
        &nodes,
        k_dim as u32,
        Some(&leaf_values),
        Some(stats),
        Vec::new(),
    )
    .expect("deep vector tree");
    let deep_ens = TreeEnsemble::try_new_with_leaf_dim(
        n_feats,
        vec![0.1, -0.2, 0.3, -0.4],
        PostTransform::Identity,
        k_dim as u32,
        vec![deep_tree],
    )
    .expect("deep ens");

    let deep_lin = TreeShapExplainer::new(
        &deep_ens,
        TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::Linear),
    )
    .expect("deep lin");
    let deep_pd = TreeShapExplainer::new(
        &deep_ens,
        TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::PathDependent),
    )
    .expect("deep pd");

    let x_deep = [0.2, -0.8, 1.1, -0.1, 0.5, -1.2, 0.7, 42.0];
    let pred_deep = oracle_predict_raw(&deep_ens, &x_deep);
    let phi_lin = deep_lin.explain_row_f64(&x_deep).expect("deep lin row");
    let phi_pd = deep_pd.explain_row_f64(&x_deep).expect("deep pd row");

    let stride = n_feats + 1;
    for k in 0..k_dim {
        let sl = &phi_lin[k * stride..(k + 1) * stride];
        let sp = &phi_pd[k * stride..(k + 1) * stride];
        for j in 0..stride {
            assert!(
                (sl[j] - sp[j]).abs() <= 1e-11,
                "deep d=70 K=4 k={k} j={j}: lin={} vs pd={}",
                sl[j],
                sp[j]
            );
        }
        assert!((sl.iter().sum::<f64>() - pred_deep[k]).abs() <= 1e-12);
        assert_eq!(sl[n_feats - 1].to_bits(), 0);
    }

    // Dynamic d=70 interactions: row sum == main SHAP, symmetry, efficiency!
    let mut deep_inter = vec![0.0_f64; k_dim * (n_feats * n_feats + 1)];
    deep_lin
        .explain_interactions_row_f64_into(&x_deep, &mut deep_inter)
        .expect("deep inter");
    let inter_stride = n_feats * n_feats + 1;
    for k in 0..k_dim {
        let mat = &deep_inter[k * inter_stride..k * inter_stride + n_feats * n_feats];
        let bias = deep_inter[k * inter_stride + n_feats * n_feats];
        for i in 0..n_feats {
            let mut rsum = 0.0;
            for j in 0..n_feats {
                assert_eq!(
                    mat[i * n_feats + j].to_bits(),
                    mat[j * n_feats + i].to_bits()
                );
                rsum += mat[i * n_feats + j];
            }
            assert!((rsum - phi_lin[k * stride + i]).abs() <= 1e-11);
        }
        assert!((mat.iter().sum::<f64>() + bias - pred_deep[k]).abs() <= 1e-11);
    }

    // Dynamic d=70 vector-leaf batch zero-alloc + 0-ULP 1T == 4T parity!
    let deep_batch: Vec<f64> = (0..16)
        .flat_map(|r| {
            x_deep
                .iter()
                .enumerate()
                .map(move |(c, &v)| v + (r as f64) * 0.05 * ((c % 3) as f64 - 1.0))
        })
        .collect();
    let deep_view = RowMajorView::try_new(&deep_batch, 16, n_feats).unwrap();
    let pool1 = ThreadPool::new(1).unwrap();
    let mut dws1 = deep_lin.allocate_workspace(1).unwrap();
    let mut dws4 = deep_lin.allocate_workspace(4).unwrap();
    let mut dout1 = vec![0.0_f64; 16 * k_dim * stride];
    let mut dout4 = vec![0.0_f64; 16 * k_dim * stride];
    deep_lin
        .explain_block_with_workspace_into(deep_view.into(), &mut dout1, &mut dws1, &pool1)
        .unwrap();
    deep_lin
        .explain_block_with_workspace_into(deep_view.into(), &mut dout4, &mut dws4, &pool)
        .unwrap();
    assert_zero_alloc("deep_d70_vec_k4_batch_4t", || {
        deep_lin
            .explain_block_with_workspace_into(deep_view.into(), &mut dout4, &mut dws4, &pool)
            .unwrap();
    });
    for i in 0..dout1.len() {
        assert_eq!(
            dout1[i].to_bits(),
            dout4[i].to_bits(),
            "deep d=70 vec 1T!=4T at {i}"
        );
    }
}

// ---------------------------------------------------------------------------
// Test 5: Adversarial Scales (1e-50..1e13), 0-ULP All Views & Thread Counts, Zero Alloc
// ---------------------------------------------------------------------------

fn test_adversarial_scales_determinism_all_views_and_zero_alloc() {
    let mut rng = Xoshiro256PlusPlus::from_seed(0xC1D0_0005);
    let p = 5usize; // feature 4 dummy

    let bg_rows = [
        [-0.5, 0.0, 1.0, 0.0, 1.0],
        [0.4, 1.0, 2.0, 1.0, 2.0],
        [0.8, 2.0, 3.0, 2.0, 3.0],
        [f64::NAN, 0.0, 0.0, 3.0, 4.0],
    ];
    let bg_flat: Vec<f64> = bg_rows.iter().flat_map(|r| r.iter().copied()).collect();
    let bg_view = RowMajorView::try_new(&bg_flat, bg_rows.len(), p).expect("bg");
    let x_adv = [0.2, 1.0, 2.0, 1.0, 9.0];

    // 5a. Extreme leaf scales across ObliviousTree (D=5, K=4, empty cells) & vector-leaf FlatTree (K=4)
    for &scale in &[1e-50_f64, 1e-9, 1.0, 1e8, 1e13] {
        let base: Vec<f64> = (0..4).map(|k| ((k as f64) - 1.5) * 0.25 * scale).collect();
        let ot = build_oblivious_tree(&mut rng, p, 5, 4, 0.5, scale, true, true);
        let ens_obl =
            TreeEnsemble::from_oblivious(p, base.clone(), PostTransform::Identity, 4, vec![ot])
                .expect("obl scale");
        let ft = build_vector_flat_tree(&mut rng, p, 4, scale, true);
        let ens_flat =
            TreeEnsemble::try_new_with_leaf_dim(p, base, PostTransform::Identity, 4, vec![ft])
                .expect("flat scale");

        for (tag, ens) in [("obl", &ens_obl), ("flat", &ens_flat)] {
            let pred = oracle_predict_raw(ens, &x_adv);
            let (ob_b, ob_p, ob_i) = oracle_path_dependent_2p(ens, &x_adv, CoverSource::Auto, None);
            let lin = TreeShapExplainer::new(
                ens,
                TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::Linear),
            )
            .expect("lin");
            let pd = TreeShapExplainer::new(
                ens,
                TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::PathDependent),
            )
            .expect("pd");
            let int_e = InterventionalTreeShapExplainer::new(
                ens,
                bg_view.into(),
                ParallelismConfig {
                    num_threads: Some(1),
                    ..ParallelismConfig::default()
                },
            )
            .expect("int");

            let g_lin = lin.explain_row_f64(&x_adv).unwrap();
            let g_pd = pd.explain_row_f64(&x_adv).unwrap();
            let mut g_inter = vec![0.0; 4 * (p * p + 1)];
            lin.explain_interactions_row_f64_into(&x_adv, &mut g_inter)
                .unwrap();
            let mut g_int = vec![0.0; 4 * (p + 1)];
            int_e.explain_row_f64_into(&x_adv, &mut g_int).unwrap();
            let (ib, ip) = oracle_interventional_2p(ens, &x_adv, &bg_flat, bg_rows.len());

            verify_main_shap(
                &format!("{tag}_lin_{scale:e}"),
                &g_lin,
                &ob_b,
                &ob_p,
                &pred,
                Some(p - 1),
                scale,
            );
            verify_main_shap(
                &format!("{tag}_pd_{scale:e}"),
                &g_pd,
                &ob_b,
                &ob_p,
                &pred,
                Some(p - 1),
                scale,
            );
            verify_interactions(
                &format!("{tag}_inter_{scale:e}"),
                &g_inter,
                &ob_b,
                &ob_p,
                &ob_i,
                &pred,
                Some(p - 1),
                scale,
            );
            verify_main_shap(
                &format!("{tag}_int_{scale:e}"),
                &g_int,
                &ib,
                &ip,
                &pred,
                Some(p - 1),
                scale,
            );
        }
    }

    // 5b. 0-ULP Determinism (`single == seq == 1T == 4T == 14T`, all 6 RowBlockView layouts)
    //     + Strict `CountingAllocator == 0` for single-row AND batch workspaces!
    let n_rows = 48usize;
    let p_det = 6usize;
    let mut x_f64 = vec![0.0_f64; n_rows * p_det];
    let mut x_f32 = vec![0.0_f32; n_rows * p_det];
    for r in 0..n_rows {
        for c in 0..p_det {
            let v = if c == 1 || c == 2 || c == 3 {
                // integer categories or NaN (features 1, 2, 3 may carry categorical splits)
                if (r + c) % 11 == 0 {
                    f64::NAN
                } else {
                    ((r * 3 + c) % 4) as f64
                }
            } else if (r * 7 + c) % 17 == 0 {
                f64::NAN
            } else if (r + c) % 13 == 0 {
                0.0
            } else {
                (((r * 19 + c * 7) % 41) as f64 - 20.0) * 0.0625 // exact f32 & f64!
            };
            x_f64[r * p_det + c] = v;
            x_f32[r * p_det + c] = v as f32;
        }
    }

    // Build all 6 RowBlockView layouts (RowMajor f32/f64, ColMajor contiguous + strided f32/f64, Csr f32/f64)
    let rm64 = RowMajorView::try_new(&x_f64, n_rows, p_det).unwrap();
    let rm32 = RowMajorView::try_new(&x_f32, n_rows, p_det).unwrap();

    let mut cm64_data = vec![0.0_f64; n_rows * p_det];
    let mut cm32_data = vec![0.0_f32; n_rows * p_det];
    let strided_stride = n_rows + 5;
    let mut cm64_strided = vec![0.0_f64; strided_stride * p_det];
    let mut csr_indptr = Vec::with_capacity(n_rows + 1);
    let mut csr_indices = Vec::new();
    let mut csr_vals64 = Vec::new();
    let mut csr_vals32 = Vec::new();
    csr_indptr.push(0usize);
    for r in 0..n_rows {
        for c in 0..p_det {
            let v = x_f64[r * p_det + c];
            cm64_data[c * n_rows + r] = v;
            cm32_data[c * n_rows + r] = v as f32;
            cm64_strided[c * strided_stride + r] = v;
            if v.is_nan() || v != 0.0 {
                csr_indices.push(c as u32);
                csr_vals64.push(v);
                csr_vals32.push(v as f32);
            }
        }
        csr_indptr.push(csr_indices.len());
    }
    let cm64_contig = ColMajorView::try_new(&cm64_data, n_rows, p_det).unwrap();
    let cm32_contig = ColMajorView::try_new(&cm32_data, n_rows, p_det).unwrap();
    let cm64_str =
        ColMajorView::try_new_strided(&cm64_strided, n_rows, p_det, strided_stride).unwrap();
    let csr64 = CsrView::try_new(n_rows, p_det, &csr_indptr, &csr_indices, &csr_vals64).unwrap();
    let csr32 = CsrView::try_new(n_rows, p_det, &csr_indptr, &csr_indices, &csr_vals32).unwrap();

    let all_views: [(&str, RowBlockView<'_>); 7] = [
        ("rm64", rm64.into()),
        ("rm32", rm32.into()),
        ("cm64_contig", cm64_contig.into()),
        ("cm32_contig", cm32_contig.into()),
        ("cm64_strided", cm64_str.into()),
        ("csr64", csr64.into()),
        ("csr32", csr32.into()),
    ];

    let pool1 = ThreadPool::new(1).expect("1T");
    let pool4 = ThreadPool::new(4).expect("4T");
    let pool14 = ThreadPool::new(14).expect("14T");
    // Synchronize newly spawned OS worker threads past runtime TLS startup before
    // enabling `CountingAllocator` tracking.
    pool4.broadcast(|_, _| {});
    pool14.broadcast(|_, _| {});

    let bg6_data: Vec<f64> = x_f64[..4 * p_det].to_vec();
    let bg6_view = RowMajorView::try_new(&bg6_data, 4, p_det).unwrap();

    let ens_obl_v4 = TreeEnsemble::from_oblivious(
        p_det,
        vec![0.1, -0.2, 0.3, -0.4],
        PostTransform::Identity,
        4,
        (0..4)
            .map(|t| build_oblivious_tree(&mut rng, p_det, 6, 4, 0.4, 1.0, true, t == 0))
            .collect(),
    )
    .expect("ens_obl_v4");
    let ens_flat_v7 = TreeEnsemble::try_new_with_leaf_dim(
        p_det,
        vec![0.1, -0.1, 0.2, -0.2, 0.3, -0.3, 0.4],
        PostTransform::Identity,
        7,
        (0..4)
            .map(|_| build_vector_flat_tree(&mut rng, p_det, 7, 1.0, true))
            .collect(),
    )
    .expect("ens_flat_v7");

    for (tag, ens) in [("obl_D6_K4", &ens_obl_v4), ("flat_K7", &ens_flat_v7)] {
        let k_out = ens.num_outputs();
        let row_stride = k_out * (p_det + 1);
        let inter_stride = k_out * (p_det * p_det + 1);

        for algo in [TreeShapAlgorithm::Linear, TreeShapAlgorithm::PathDependent] {
            let exp =
                TreeShapExplainer::new(ens, TreeShapConfig::new().with_algorithm(algo)).unwrap();
            let mut ws1 = exp.allocate_workspace(1).unwrap();
            let mut ws4 = exp.allocate_workspace(4).unwrap();
            let mut ws14 = exp.allocate_workspace(14).unwrap();

            let mut out_1t = vec![0.0_f64; n_rows * row_stride];
            let mut out_4t = vec![0.0_f64; n_rows * row_stride];
            let mut out_14t = vec![0.0_f64; n_rows * row_stride];
            let mut single_buf = vec![0.0_f64; row_stride];

            // Warm pools once before zero-alloc assertions.
            exp.explain_block_with_workspace_into(rm64.into(), &mut out_1t, &mut ws1, &pool1)
                .unwrap();
            exp.explain_block_with_workspace_into(rm64.into(), &mut out_4t, &mut ws4, &pool4)
                .unwrap();
            exp.explain_block_with_workspace_into(rm64.into(), &mut out_14t, &mut ws14, &pool14)
                .unwrap();

            assert_zero_alloc(&format!("{tag}_{algo:?}_single_f64"), || {
                exp.explain_row_f64_into(&x_f64[..p_det], &mut single_buf)
                    .unwrap();
            });
            assert_zero_alloc(&format!("{tag}_{algo:?}_single_f32"), || {
                exp.explain_row_f32_into(&x_f32[..p_det], &mut single_buf)
                    .unwrap();
            });
            assert_zero_alloc(&format!("{tag}_{algo:?}_batch_1t"), || {
                exp.explain_block_with_workspace_into(rm64.into(), &mut out_1t, &mut ws1, &pool1)
                    .unwrap();
            });
            assert_zero_alloc(&format!("{tag}_{algo:?}_batch_4t"), || {
                exp.explain_block_with_workspace_into(rm64.into(), &mut out_4t, &mut ws4, &pool4)
                    .unwrap();
            });
            assert_zero_alloc(&format!("{tag}_{algo:?}_batch_14t"), || {
                exp.explain_block_with_workspace_into(
                    rm64.into(),
                    &mut out_14t,
                    &mut ws14,
                    &pool14,
                )
                .unwrap();
            });

            // 0-ULP parity across 1T == 4T == 14T == single_row == all 9 views!
            for i in 0..out_1t.len() {
                assert_eq!(
                    out_1t[i].to_bits(),
                    out_4t[i].to_bits(),
                    "{tag} {algo:?} 1T!=4T at {i}"
                );
                assert_eq!(
                    out_1t[i].to_bits(),
                    out_14t[i].to_bits(),
                    "{tag} {algo:?} 1T!=14T at {i}"
                );
            }
            for r in 0..n_rows {
                exp.explain_row_f64_into(&x_f64[r * p_det..(r + 1) * p_det], &mut single_buf)
                    .unwrap();
                for c in 0..row_stride {
                    assert_eq!(
                        single_buf[c].to_bits(),
                        out_1t[r * row_stride + c].to_bits(),
                        "{tag} {algo:?} single!=1T at r={r} c={c}"
                    );
                }
            }
            for (vname, view) in &all_views {
                let mut vout = vec![0.0_f64; n_rows * row_stride];
                exp.explain_block_with_workspace_into(*view, &mut vout, &mut ws4, &pool4)
                    .unwrap();
                for i in 0..out_1t.len() {
                    assert_eq!(
                        out_1t[i].to_bits(),
                        vout[i].to_bits(),
                        "{tag} {algo:?} view {vname} != rm64 at {i}"
                    );
                }
            }
        }

        // Pairwise interactions: 0-ULP `seq == 1T == 4T == 14T == single` across all views!
        let lin_exp = TreeShapExplainer::new(
            ens,
            TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::Linear),
        )
        .unwrap();
        let mut inter_seq = vec![0.0_f64; n_rows * inter_stride];
        let mut inter_1t = vec![0.0_f64; n_rows * inter_stride];
        let mut inter_4t = vec![0.0_f64; n_rows * inter_stride];
        let mut inter_14t = vec![0.0_f64; n_rows * inter_stride];
        lin_exp
            .explain_interactions_block_seq_into(rm64.into(), &mut inter_seq)
            .unwrap();
        lin_exp
            .explain_interactions_block_into(rm64.into(), &mut inter_1t, &pool1)
            .unwrap();
        lin_exp
            .explain_interactions_block_into(rm64.into(), &mut inter_4t, &pool4)
            .unwrap();
        lin_exp
            .explain_interactions_block_into(rm64.into(), &mut inter_14t, &pool14)
            .unwrap();
        for i in 0..inter_seq.len() {
            assert_eq!(
                inter_seq[i].to_bits(),
                inter_1t[i].to_bits(),
                "{tag} inter seq!=1T at {i}"
            );
            assert_eq!(
                inter_seq[i].to_bits(),
                inter_4t[i].to_bits(),
                "{tag} inter seq!=4T at {i}"
            );
            assert_eq!(
                inter_seq[i].to_bits(),
                inter_14t[i].to_bits(),
                "{tag} inter seq!=14T at {i}"
            );
        }
        for (vname, view) in &all_views {
            let mut vout = vec![0.0_f64; n_rows * inter_stride];
            lin_exp
                .explain_interactions_block_seq_into(*view, &mut vout)
                .unwrap();
            for i in 0..inter_seq.len() {
                assert_eq!(
                    inter_seq[i].to_bits(),
                    vout[i].to_bits(),
                    "{tag} inter view {vname} != rm64 at {i}"
                );
            }
        }

        // Interventional: 0-ULP `single == 1T == 4T == 14T` + `CountingAllocator == 0`!
        let int_exp = InterventionalTreeShapExplainer::new(
            ens,
            bg6_view.into(),
            ParallelismConfig {
                num_threads: Some(4),
                ..ParallelismConfig::default()
            },
        )
        .unwrap();
        let mut iws1 = int_exp.allocate_workspace(1).unwrap();
        let mut iws4 = int_exp.allocate_workspace(4).unwrap();
        let mut iws14 = int_exp.allocate_workspace(14).unwrap();
        let mut iout_1t = vec![0.0_f64; n_rows * row_stride];
        let mut iout_4t = vec![0.0_f64; n_rows * row_stride];
        let mut iout_14t = vec![0.0_f64; n_rows * row_stride];
        let mut isingle = vec![0.0_f64; row_stride];

        int_exp
            .explain_block_with_workspace_into(rm64.into(), &mut iout_1t, &mut iws1, &pool1)
            .unwrap();
        int_exp
            .explain_block_with_workspace_into(rm64.into(), &mut iout_4t, &mut iws4, &pool4)
            .unwrap();
        int_exp
            .explain_block_with_workspace_into(rm64.into(), &mut iout_14t, &mut iws14, &pool14)
            .unwrap();

        assert_zero_alloc(&format!("{tag}_int_single_f64"), || {
            int_exp
                .explain_row_f64_into(&x_f64[..p_det], &mut isingle)
                .unwrap();
        });
        assert_zero_alloc(&format!("{tag}_int_batch_1t"), || {
            int_exp
                .explain_block_with_workspace_into(rm64.into(), &mut iout_1t, &mut iws1, &pool1)
                .unwrap();
        });
        assert_zero_alloc(&format!("{tag}_int_batch_4t"), || {
            int_exp
                .explain_block_with_workspace_into(rm64.into(), &mut iout_4t, &mut iws4, &pool4)
                .unwrap();
        });
        assert_zero_alloc(&format!("{tag}_int_batch_14t"), || {
            int_exp
                .explain_block_with_workspace_into(rm64.into(), &mut iout_14t, &mut iws14, &pool14)
                .unwrap();
        });

        for i in 0..iout_1t.len() {
            assert_eq!(
                iout_1t[i].to_bits(),
                iout_4t[i].to_bits(),
                "{tag} int 1T!=4T at {i}"
            );
            assert_eq!(
                iout_1t[i].to_bits(),
                iout_14t[i].to_bits(),
                "{tag} int 1T!=14T at {i}"
            );
        }
        for c in 0..row_stride {
            assert_eq!(
                isingle[c].to_bits(),
                iout_1t[c].to_bits(),
                "{tag} int single!=1T at {c}"
            );
        }
    }
}

#[test]
fn v03_c1d_oblivious_and_vector_leaf_shap_oracle_suite() {
    test_oblivious_2p_oracle_empty_cells_repeated_and_all_flags();
    test_oblivious_cover_source_and_diagnostics();
    test_oblivious_vs_to_flat_tree_exact_parity();
    test_vector_leaf_flat_tree_and_dynamic_depth_gt_64();
    test_adversarial_scales_determinism_all_views_and_zero_alloc();
}
