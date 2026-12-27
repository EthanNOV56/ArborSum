//! Authoritative Milestone M7 Wave 1B Verification Suite (`M7-T11`..`M7-T19`):
//! - `M7-T11`: Layout overflow/zero validation, `TreeShapConfig` validation, `CoverSource` error
//!   semantics, `stats == None` diagnostics, `±inf` earliest-cell rejection, categorical error
//!   determinism & workspace recovery, and undersized workspace rejection.
//! - `M7-T12`: Exact `O(2^p)` brute-force Shapley coalition oracles (`p in {3, 5, 7, 8}`) for
//!   Path-Dependent, Gauss-Legendre Linear, Interventional, and Pairwise Interactions (`< 1e-12`).
//! - `M7-T13`: Efficiency / Local Accuracy Axiom (`< 1e-11`) across stumps, depth-32 unbalanced
//!   trees, multiclass `K = 5`, LightGBM ASCII-rounded weights, Interventional, and empirical
//!   background cover.
//! - `M7-T14`: Dummy / Null-Feature Axiom (exact `+0.0`, `to_bits() == 0`) across all algorithms
//!   and interaction matrices.
//! - `M7-T15`: Symmetry Axiom (`< 1e-12`) across all 3 algorithms.
//! - `M7-T16`: Additivity / Linearity Axiom (`< 1e-12`) across all algorithms and interactions.
//! - `M7-T17`: 5x repeated-feature hot-path & extreme `z_k = 1e-15` / `1:1e9` torture test.
//! - `M7-T18`: Cross-algorithm depth sweep (`D in 1..=32`, plus `64` and `68` dynamic GL),
//!   extended routing flags (`STRICT_LT`, `ZERO_AS_MISSING`, `CAT_RIGHT_BITSET`), imported
//!   LightGBM `.txt` & XGBoost `.json`.
//! - `M7-T19`: `CountingAllocator` zero-heap-allocation proof (`0` allocs / `0` reallocs across
//!   1,000 rows on 4 threads for `Linear`, `PathDependent`, `Interventional`, plus single-row
//!   `*_into`) and `0`-ULP `single == 1T == 2T == 4T == 8T` across `RowMajor`, `ColMajor`, `Csr`.

use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::alloc::System;

use arborsum_core::{
    ArborError, ColMajorView, CsrView, FlatTree, LEAF_NODE_INDEX, MAX_POOL_THREADS,
    ParallelismConfig, PostTransform, RowBlockView, RowMajorView, ThreadPool, TreeEnsemble,
    TreeNode, TreeNodeStat, Xoshiro256PlusPlus, canonicalize_f64,
};
use arborsum_shap::{
    CoverSource, InterventionalTreeShapExplainer, ShapInteractionLayout, ShapOutputLayout,
    TreeShapAlgorithm, TreeShapConfig, TreeShapExplainer,
};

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

// ---------------------------------------------------------------------------
// Authoritative O(2^p) Brute-Force Shapley & Pairwise Interaction Oracles
// ---------------------------------------------------------------------------

fn oracle_node_goes_left(node: &TreeNode, cat_bitsets: &[u64], raw_val: f64) -> bool {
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
        assert_eq!(v.fract(), 0.0, "oracle expects integer category");
        if node.is_cat_right_bitset() {
            if v < 0.0 || v > f64::from(u32::MAX) {
                true
            } else {
                let code = v as u32;
                let w = (code >> 6) as usize;
                let in_right = w < usize::from(node.cat_bitset_words)
                    && ((cat_bitsets[node.cat_bitset_offset as usize + w] >> (code & 63)) & 1) != 0;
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
                ((cat_bitsets[node.cat_bitset_offset as usize + w] >> (code & 63)) & 1) != 0
            }
        }
    }
}

fn oracle_tree_conserved_ratios(
    tree: &FlatTree,
    cover_source: CoverSource,
) -> (Vec<f64>, Vec<f64>) {
    let nodes = tree.nodes();
    let stats = tree.stats().expect("stats required for path oracle");
    let n = nodes.len();
    let use_hess = match cover_source {
        CoverSource::Auto => nodes
            .iter()
            .enumerate()
            .filter(|(_, nd)| nd.is_leaf())
            .all(|(i, _)| stats[i].sum_hess > 0.0),
        CoverSource::SumHess => true,
        CoverSource::SampleCount => false,
    };
    let mut cover = vec![0.0_f64; n];
    let mut r_left = vec![0.0_f64; n];
    let mut r_right = vec![0.0_f64; n];
    for idx in (0..n).rev() {
        if nodes[idx].is_leaf() {
            cover[idx] = if use_hess {
                stats[idx].sum_hess
            } else {
                f64::from(stats[idx].sample_count)
            };
        } else {
            let lc = nodes[idx].left_child as usize;
            let rc = nodes[idx].right_child() as usize;
            cover[idx] = cover[lc] + cover[rc];
            r_left[idx] = cover[lc] / cover[idx];
            r_right[idx] = cover[rc] / cover[idx];
        }
    }
    (r_left, r_right)
}

fn oracle_eval_tree_coalition(
    tree: &FlatTree,
    r_left: &[f64],
    r_right: &[f64],
    x: &[f64],
    s_mask: usize,
    idx: usize,
) -> f64 {
    let node = &tree.nodes()[idx];
    if node.is_leaf() {
        return node.leaf_value();
    }
    let feat = node.feature as usize;
    if ((s_mask >> feat) & 1) != 0 {
        let go_left = oracle_node_goes_left(node, tree.cat_bitsets(), x[feat]);
        let child = if go_left {
            node.left_child as usize
        } else {
            node.right_child() as usize
        };
        oracle_eval_tree_coalition(tree, r_left, r_right, x, s_mask, child)
    } else {
        r_left[idx]
            * oracle_eval_tree_coalition(tree, r_left, r_right, x, s_mask, node.left_child as usize)
            + r_right[idx]
                * oracle_eval_tree_coalition(
                    tree,
                    r_left,
                    r_right,
                    x,
                    s_mask,
                    node.right_child() as usize,
                )
    }
}

fn factorial_f64(n: usize) -> f64 {
    let mut acc = 1.0_f64;
    for k in 2..=n {
        acc *= k as f64;
    }
    acc
}

/// Exact `O(2^p)` Path-Dependent coalition oracle returning `(phi[k][0..p], expected[k])`
/// for every output `k in 0..num_outputs`.
fn brute_force_path_dependent_ensemble(
    ens: &TreeEnsemble,
    x: &[f64],
    cover_source: CoverSource,
) -> (Vec<Vec<f64>>, Vec<f64>) {
    let p = ens.n_features();
    let k_out = ens.num_outputs();
    let n_masks = 1usize << p;
    let ratios: Vec<(Vec<f64>, Vec<f64>)> = ens
        .flat_trees()
        .unwrap()
        .iter()
        .map(|t| oracle_tree_conserved_ratios(t, cover_source))
        .collect();

    let mut v = vec![vec![0.0_f64; n_masks]; k_out];
    for s_mask in 0..n_masks {
        for (k, vk) in v.iter_mut().enumerate() {
            vk[s_mask] = ens.base_scores()[k];
        }
        for (t_idx, tree) in ens.flat_trees().unwrap().iter().enumerate() {
            let (rl, rr) = &ratios[t_idx];
            v[t_idx % k_out][s_mask] += oracle_eval_tree_coalition(tree, rl, rr, x, s_mask, 0);
        }
    }

    let p_fact = factorial_f64(p);
    let mut phi = vec![vec![0.0_f64; p]; k_out];
    let mut expected = vec![0.0_f64; k_out];

    for k in 0..k_out {
        expected[k] = v[k][0];
        for (j, slot) in phi[k].iter_mut().enumerate() {
            let bit = 1usize << j;
            let mut sum = 0.0_f64;
            for mask in 0..n_masks {
                if (mask & bit) == 0 {
                    let s = mask.count_ones() as usize;
                    let w = factorial_f64(s) * factorial_f64(p - s - 1) / p_fact;
                    sum += w * (v[k][mask | bit] - v[k][mask]);
                }
            }
            *slot = sum;
        }
    }
    (phi, expected)
}

/// Exact `O(2^p)` Path-Dependent Pairwise Interaction oracle (`Phi_{i, j, k}` + `expected[k]`).
fn brute_force_interactions_ensemble(
    ens: &TreeEnsemble,
    x: &[f64],
    cover_source: CoverSource,
) -> (Vec<Vec<f64>>, Vec<f64>) {
    let p = ens.n_features();
    let k_out = ens.num_outputs();
    let n_masks = 1usize << p;
    let ratios: Vec<(Vec<f64>, Vec<f64>)> = ens
        .flat_trees()
        .unwrap()
        .iter()
        .map(|t| oracle_tree_conserved_ratios(t, cover_source))
        .collect();

    let mut v = vec![vec![0.0_f64; n_masks]; k_out];
    for s_mask in 0..n_masks {
        for (k, vk) in v.iter_mut().enumerate() {
            vk[s_mask] = ens.base_scores()[k];
        }
        for (t_idx, tree) in ens.flat_trees().unwrap().iter().enumerate() {
            let (rl, rr) = &ratios[t_idx];
            v[t_idx % k_out][s_mask] += oracle_eval_tree_coalition(tree, rl, rr, x, s_mask, 0);
        }
    }

    let (main_phi, expected) = brute_force_path_dependent_ensemble(ens, x, cover_source);
    let p_m1_fact = factorial_f64(p - 1);
    let mut mats = vec![vec![0.0_f64; p * p]; k_out];

    for k in 0..k_out {
        for i in 0..p {
            let bit_i = 1usize << i;
            for j in 0..p {
                if i == j {
                    continue;
                }
                let bit_j = 1usize << j;
                let mut sum = 0.0_f64;
                for mask in 0..n_masks {
                    if (mask & (bit_i | bit_j)) == 0 {
                        let s = mask.count_ones() as usize;
                        let w = factorial_f64(s) * factorial_f64(p - s - 2) / (2.0 * p_m1_fact);
                        let nabla =
                            v[k][mask | bit_i | bit_j] - v[k][mask | bit_i] - v[k][mask | bit_j]
                                + v[k][mask];
                        sum += w * nabla;
                    }
                }
                mats[k][i * p + j] = sum;
            }
        }
        for i in 0..p {
            let mut off = 0.0_f64;
            for j in 0..p {
                if i != j {
                    off += mats[k][i * p + j];
                }
            }
            mats[k][i * p + i] = main_phi[k][i] - off;
        }
    }
    (mats, expected)
}

/// Exact `O(2^p)` Interventional coalition oracle `v_x^int(S) = (1/M) sum_m f_raw(x_S, z^m_{~S})`.
fn brute_force_interventional_ensemble(
    ens: &TreeEnsemble,
    x: &[f64],
    bg_rm: &[f64],
    n_bg: usize,
) -> (Vec<Vec<f64>>, Vec<f64>) {
    let p = ens.n_features();
    let k_out = ens.num_outputs();
    let n_masks = 1usize << p;
    let mut v = vec![vec![0.0_f64; n_masks]; k_out];
    let mut hybrid = vec![0.0_f64; p];
    let mut raw_buf = vec![0.0_f64; k_out];

    for s_mask in 0..n_masks {
        for m in 0..n_bg {
            let z = &bg_rm[m * p..(m + 1) * p];
            for j in 0..p {
                hybrid[j] = if ((s_mask >> j) & 1) != 0 { x[j] } else { z[j] };
            }
            ens.predict_row_raw_f64_into(&hybrid, &mut raw_buf)
                .expect("raw pred");
            for k in 0..k_out {
                v[k][s_mask] += raw_buf[k];
            }
        }
        for vk in &mut v {
            vk[s_mask] /= n_bg as f64;
        }
    }

    let p_fact = factorial_f64(p);
    let mut phi = vec![vec![0.0_f64; p]; k_out];
    let mut expected = vec![0.0_f64; k_out];
    for k in 0..k_out {
        expected[k] = v[k][0];
        for (j, slot) in phi[k].iter_mut().enumerate() {
            let bit = 1usize << j;
            let mut sum = 0.0_f64;
            for mask in 0..n_masks {
                if (mask & bit) == 0 {
                    let s = mask.count_ones() as usize;
                    let w = factorial_f64(s) * factorial_f64(p - s - 1) / p_fact;
                    sum += w * (v[k][mask | bit] - v[k][mask]);
                }
            }
            *slot = sum;
        }
    }
    (phi, expected)
}

// ---------------------------------------------------------------------------
// Deterministic Tree Generators for Testing
// ---------------------------------------------------------------------------

/// Generates a rich deterministic random binary tree with repeated features, optional categorical
/// splits (both left-bitset and XGBoost right-bitset), optional extended numerical flags, and
/// exact bottom-up `TreeNodeStat` metadata.
fn build_random_tree(
    rng: &mut Xoshiro256PlusPlus,
    n_features: usize,
    active_features: &[u32],
    cat_features: &[u32],
    max_depth: usize,
    allow_extended_flags: bool,
    with_stats: bool,
) -> FlatTree {
    struct DraftNode {
        is_leaf: bool,
        feature: u32,
        threshold_or_value: f64,
        default_left: bool,
        is_cat: bool,
        cat_right: bool,
        strict_lt: bool,
        zero_as_missing: bool,
        cat_word: u64,
        left_child: usize,
        right_child: usize,
        depth: usize,
        sum_hess: f64,
        sample_count: u32,
    }

    let mut drafts: Vec<DraftNode> = Vec::new();
    // Create root placeholder
    drafts.push(DraftNode {
        is_leaf: true,
        feature: 0,
        threshold_or_value: 0.0,
        default_left: true,
        is_cat: false,
        cat_right: false,
        strict_lt: false,
        zero_as_missing: false,
        cat_word: 0,
        left_child: 0,
        right_child: 0,
        depth: 0,
        sum_hess: 1.0,
        sample_count: 1,
    });

    // BFS expansion so indices are strictly topological (`idx < lc < rc`).
    let mut cursor = 0usize;
    while cursor < drafts.len() {
        let depth = drafts[cursor].depth;
        let should_split = depth < max_depth
            && !active_features.is_empty()
            && (depth < 2 || (rng.next_u64() % 100) < 72);
        if should_split {
            let feat = active_features[(rng.next_u64() as usize) % active_features.len()];
            let is_cat = cat_features.contains(&feat);
            let default_left = (rng.next_u64() & 1) == 0;
            let lc = drafts.len();
            let rc = lc + 1;

            let (thresh, cat_word, cat_right, strict_lt, zero_as_missing) = if is_cat {
                // Non-empty proper subset of categories 0..4
                let mask = 1u64 + (rng.next_u64() % 14);
                let cat_right = allow_extended_flags && (rng.next_u64() & 1) == 0;
                (0.0, mask, cat_right, false, false)
            } else {
                let t = (rng.next_f64() * 4.0) - 2.0;
                let strict_lt = allow_extended_flags && rng.next_u64().is_multiple_of(3);
                let zero_as_missing = allow_extended_flags && rng.next_u64().is_multiple_of(4);
                (t, 0, false, strict_lt, zero_as_missing)
            };

            drafts[cursor] = DraftNode {
                is_leaf: false,
                feature: feat,
                threshold_or_value: thresh,
                default_left,
                is_cat,
                cat_right,
                strict_lt,
                zero_as_missing,
                cat_word,
                left_child: lc,
                right_child: rc,
                depth,
                sum_hess: 0.0,
                sample_count: 0,
            };
            for _ in 0..2 {
                drafts.push(DraftNode {
                    is_leaf: true,
                    feature: 0,
                    threshold_or_value: (rng.next_f64() * 6.0) - 3.0,
                    default_left: false,
                    is_cat: false,
                    cat_right: false,
                    strict_lt: false,
                    zero_as_missing: false,
                    cat_word: 0,
                    left_child: 0,
                    right_child: 0,
                    depth: depth + 1,
                    sum_hess: 0.25 + rng.next_f64() * 25.0,
                    sample_count: 1 + (rng.next_u64() % 50) as u32,
                });
            }
        } else {
            drafts[cursor].threshold_or_value = (rng.next_f64() * 6.0) - 3.0;
            drafts[cursor].sum_hess = 0.25 + rng.next_f64() * 25.0;
            drafts[cursor].sample_count = 1 + (rng.next_u64() % 50) as u32;
        }
        cursor += 1;
    }

    let n_nodes = drafts.len();
    let mut parents = vec![LEAF_NODE_INDEX; n_nodes];
    for (idx, d) in drafts.iter().enumerate() {
        if !d.is_leaf {
            parents[d.left_child] = idx as u32;
            parents[d.right_child] = idx as u32;
        }
    }
    for idx in (0..n_nodes).rev() {
        if !drafts[idx].is_leaf {
            let lc = drafts[idx].left_child;
            let rc = drafts[idx].right_child;
            drafts[idx].sum_hess = drafts[lc].sum_hess + drafts[rc].sum_hess;
            drafts[idx].sample_count = drafts[lc].sample_count + drafts[rc].sample_count;
        }
    }

    let mut nodes = Vec::with_capacity(n_nodes);
    let mut stats = Vec::with_capacity(n_nodes);
    let mut cat_bitsets = Vec::new();
    let mut next_leaf_id = 0u32;

    for (idx, d) in drafts.iter().enumerate() {
        let depth_u8 = d.depth.min(255) as u8;
        if d.is_leaf {
            nodes.push(TreeNode::leaf(d.threshold_or_value, next_leaf_id, depth_u8));
            next_leaf_id += 1;
            stats.push(TreeNodeStat {
                sum_hess: d.sum_hess,
                base_value: d.threshold_or_value,
                split_gain: 0.0,
                sample_count: d.sample_count,
                parent: parents[idx],
            });
        } else {
            if d.is_cat {
                let off = cat_bitsets.len() as u32;
                cat_bitsets.push(d.cat_word);
                if d.cat_right {
                    nodes.push(TreeNode::categorical_split_right_bitset(
                        d.feature,
                        off,
                        1,
                        d.left_child as u32,
                        d.right_child as u32,
                        d.default_left,
                        depth_u8,
                    ));
                } else {
                    nodes.push(TreeNode::categorical_split(
                        d.feature,
                        off,
                        1,
                        d.left_child as u32,
                        d.right_child as u32,
                        d.default_left,
                        depth_u8,
                    ));
                }
            } else if d.strict_lt || d.zero_as_missing {
                nodes.push(TreeNode::numerical_split_with_flags(
                    d.feature,
                    d.threshold_or_value,
                    d.left_child as u32,
                    d.right_child as u32,
                    d.default_left,
                    d.strict_lt,
                    d.zero_as_missing,
                    depth_u8,
                ));
            } else {
                nodes.push(TreeNode::numerical_split(
                    d.feature,
                    d.threshold_or_value,
                    d.left_child as u32,
                    d.right_child as u32,
                    d.default_left,
                    depth_u8,
                ));
            }
            stats.push(TreeNodeStat {
                sum_hess: d.sum_hess,
                base_value: 0.0,
                split_gain: 0.5,
                sample_count: d.sample_count,
                parent: parents[idx],
            });
        }
    }

    FlatTree::try_new(
        n_features,
        &nodes,
        if with_stats { Some(stats) } else { None },
        cat_bitsets,
    )
    .expect("valid random tree")
}

/// Builds an unbalanced caterpillar tree of exact depth `depth` cycling through `features`.
fn build_deep_caterpillar_tree(
    n_features: usize,
    features: &[u32],
    depth: usize,
    seed: u64,
) -> FlatTree {
    let mut rng = Xoshiro256PlusPlus::from_seed(seed);
    let n_nodes = 2 * depth + 1;
    let mut nodes = Vec::with_capacity(n_nodes);
    let mut stats = Vec::with_capacity(n_nodes);

    for d in 0..depth {
        let idx = (2 * d) as u32;
        let lc = idx + 1;
        let rc = idx + 2;
        let feat = features[d % features.len()];
        let thresh = (rng.next_f64() * 3.0) - 1.5;
        nodes.push(TreeNode::numerical_split(
            feat,
            thresh,
            lc,
            rc,
            d % 2 == 0,
            d.min(255) as u8,
        ));
        let parent = if d == 0 { LEAF_NODE_INDEX } else { idx - 2 };
        stats.push(TreeNodeStat {
            sum_hess: 1.0,
            base_value: 0.0,
            split_gain: 0.25,
            sample_count: 1,
            parent,
        });
        let leaf_val = (rng.next_f64() * 4.0) - 2.0;
        let leaf_hess = 0.5 + rng.next_f64() * 10.0;
        let leaf_cnt = 1 + (rng.next_u64() % 20) as u32;
        nodes.push(TreeNode::leaf(leaf_val, d as u32, (d + 1).min(255) as u8));
        stats.push(TreeNodeStat {
            sum_hess: leaf_hess,
            base_value: leaf_val,
            split_gain: 0.0,
            sample_count: leaf_cnt,
            parent: idx,
        });
    }
    let final_val = (rng.next_f64() * 4.0) - 2.0;
    nodes.push(TreeNode::leaf(
        final_val,
        depth as u32,
        depth.min(255) as u8,
    ));
    stats.push(TreeNodeStat {
        sum_hess: 1.0 + rng.next_f64() * 5.0,
        base_value: final_val,
        split_gain: 0.0,
        sample_count: 3,
        parent: (2 * (depth - 1)) as u32,
    });

    // Propagate covers bottom-up for valid TreeNodeStat consistency.
    for idx in (0..n_nodes).rev() {
        if !nodes[idx].is_leaf() {
            let lc = nodes[idx].left_child as usize;
            let rc = nodes[idx].right_child() as usize;
            stats[idx].sum_hess = stats[lc].sum_hess + stats[rc].sum_hess;
            stats[idx].sample_count = stats[lc].sample_count + stats[rc].sample_count;
        }
    }

    FlatTree::try_new(n_features, &nodes, Some(stats), Vec::new()).expect("caterpillar")
}

// ---------------------------------------------------------------------------
// M7-T11: Layouts, Config, CoverSource, stats==None, ±inf, Categorical Errors
// ---------------------------------------------------------------------------

fn m7_t11_validation_and_error_contracts() {
    // 1. ShapOutputLayout & ShapInteractionLayout zero/overflow checks.
    assert!(matches!(
        ShapOutputLayout {
            n_rows: 0,
            n_features: 4
        }
        .checked_buffer_len(),
        Err(ArborError::InvalidConfig {
            field: "n_rows",
            ..
        })
    ));
    assert!(matches!(
        ShapOutputLayout {
            n_rows: 4,
            n_features: 0
        }
        .checked_buffer_len(),
        Err(ArborError::InvalidConfig {
            field: "n_features",
            ..
        })
    ));
    assert!(matches!(
        ShapOutputLayout {
            n_rows: 4,
            n_features: 4
        }
        .checked_multi_output_buffer_len(0),
        Err(ArborError::InvalidConfig {
            field: "num_outputs",
            ..
        })
    ));
    assert!(matches!(
        ShapOutputLayout {
            n_rows: 1,
            n_features: usize::MAX
        }
        .checked_buffer_len(),
        Err(ArborError::InvalidConfig {
            field: "n_features",
            ..
        })
    ));
    assert!(matches!(
        ShapInteractionLayout {
            n_rows: 1,
            n_features: usize::MAX,
            num_outputs: 1
        }
        .checked_buffer_len(),
        Err(ArborError::InvalidConfig {
            field: "n_features",
            ..
        })
    ));
    assert!(matches!(
        ShapInteractionLayout {
            n_rows: 2,
            n_features: 3,
            num_outputs: 0
        }
        .checked_buffer_len(),
        Err(ArborError::InvalidConfig {
            field: "num_outputs",
            ..
        })
    ));

    // 2. TreeShapConfig invalid thread counts.
    assert!(matches!(
        TreeShapConfig::default().with_threads(0).validate(),
        Err(ArborError::InvalidConfig {
            field: "num_threads",
            ..
        })
    ));
    assert!(matches!(
        TreeShapConfig::default()
            .with_threads(MAX_POOL_THREADS + 1)
            .validate(),
        Err(ArborError::InvalidConfig {
            field: "num_threads",
            ..
        })
    ));

    // 3. Zero-hessian leaf rejected under CoverSource::SumHess, auto-fallback under Auto.
    let zero_hess_nodes = vec![
        TreeNode::numerical_split(0, 0.0, 1, 2, true, 0),
        TreeNode::leaf(1.0, 0, 1),
        TreeNode::leaf(4.0, 1, 1),
    ];
    let zero_hess_stats = vec![
        TreeNodeStat {
            sum_hess: 5.0,
            base_value: 2.0,
            split_gain: 1.0,
            sample_count: 10,
            parent: LEAF_NODE_INDEX,
        },
        TreeNodeStat {
            sum_hess: 0.0, // LambdaRank zero-hessian leaf!
            base_value: 1.0,
            split_gain: 0.0,
            sample_count: 4,
            parent: 0,
        },
        TreeNodeStat {
            sum_hess: 5.0,
            base_value: 4.0,
            split_gain: 0.0,
            sample_count: 6,
            parent: 0,
        },
    ];
    let zh_tree = FlatTree::try_new(2, &zero_hess_nodes, Some(zero_hess_stats), Vec::new())
        .expect("zero hess tree");
    let zh_ens = TreeEnsemble::try_new(2, vec![0.0], PostTransform::Identity, vec![zh_tree])
        .expect("zh ens");
    assert!(matches!(
        TreeShapExplainer::new(
            &zh_ens,
            TreeShapConfig::default().with_cover_source(CoverSource::SumHess)
        ),
        Err(ArborError::InvalidData { .. })
    ));
    let auto_exp = TreeShapExplainer::new(
        &zh_ens,
        TreeShapConfig::default().with_cover_source(CoverSource::Auto),
    )
    .expect("Auto falls back to sample_count");
    let cnt_exp = TreeShapExplainer::new(
        &zh_ens,
        TreeShapConfig::default().with_cover_source(CoverSource::SampleCount),
    )
    .expect("SampleCount succeeds");
    // Expected = 0.4 * 1.0 + 0.6 * 4.0 = 2.8
    assert!((auto_exp.expected_values()[0] - 2.8).abs() < 1e-14);
    assert_eq!(
        auto_exp.expected_values()[0].to_bits(),
        cnt_exp.expected_values()[0].to_bits()
    );

    // 4. `stats == None` returns explicit diagnostic referencing both remedies.
    let no_stat_tree =
        FlatTree::try_new(2, &zero_hess_nodes, None, Vec::new()).expect("stats=None");
    let no_stat_ens =
        TreeEnsemble::try_new(2, vec![0.0], PostTransform::Identity, vec![no_stat_tree])
            .expect("ens");
    let err = TreeShapExplainer::from_ensemble(&no_stat_ens).expect_err("must reject stats=None");
    let msg = err.to_string();
    assert!(msg.contains("from_background_cover"), "err={msg}");
    assert!(msg.contains("InterventionalTreeShapExplainer"), "err={msg}");

    // 5. Upfront `±inf` rejection (earliest cell across 1T == 4T) + categorical error recovery.
    let cat_nodes = vec![
        TreeNode::categorical_split(0, 0, 1, 1, 2, true, 0),
        TreeNode::leaf(-2.0, 0, 1),
        TreeNode::leaf(3.0, 1, 1),
    ];
    let cat_stats = vec![
        TreeNodeStat {
            sum_hess: 10.0,
            base_value: 0.0,
            split_gain: 1.0,
            sample_count: 10,
            parent: LEAF_NODE_INDEX,
        },
        TreeNodeStat {
            sum_hess: 4.0,
            base_value: -2.0,
            split_gain: 0.0,
            sample_count: 4,
            parent: 0,
        },
        TreeNodeStat {
            sum_hess: 6.0,
            base_value: 3.0,
            split_gain: 0.0,
            sample_count: 6,
            parent: 0,
        },
    ];
    let cat_tree =
        FlatTree::try_new(2, &cat_nodes, Some(cat_stats), vec![0b0101u64]).expect("cat tree");
    let cat_ens = TreeEnsemble::try_new(2, vec![0.0], PostTransform::Identity, vec![cat_tree])
        .expect("cat ens");
    let cat_exp = TreeShapExplainer::from_ensemble(&cat_ens).expect("cat exp");
    let pool1 = ThreadPool::new(1).expect("p1");
    let pool4 = ThreadPool::new(4).expect("p4");
    let mut ws4 = cat_exp.allocate_workspace(4).expect("ws4");

    // Non-integer categorical error in batch: deterministic across 1T == 4T, workspace reusable!
    let mut bad_cat = vec![0.0_f64; 64 * 2];
    bad_cat[40 * 2] = 2.5;
    bad_cat[15 * 2] = 1.25;
    let bad_view = RowMajorView::try_new(&bad_cat, 64, 2).expect("bad view");
    let mut out = vec![0.0_f64; 64 * 3];
    let err1 = cat_exp
        .explain_block_with_workspace_into(bad_view.into(), &mut out, &mut ws4, &pool1)
        .expect_err("non-int cat 1T");
    let err4 = cat_exp
        .explain_block_with_workspace_into(bad_view.into(), &mut out, &mut ws4, &pool4)
        .expect_err("non-int cat 4T");
    assert_eq!(err1, err4);
    assert!(err1.to_string().contains("row 15"), "err={err1}");

    // Workspace MUST remain uncorrupted and succeed on valid data after catching an error!
    let good_cat = vec![0.0_f64, 1.0, 1.0, 2.0, 2.0, 3.0, f64::NAN, 4.0];
    let good_view = RowMajorView::try_new(&good_cat, 4, 2).expect("good view");
    let mut good_out = vec![0.0_f64; 4 * 3];
    cat_exp
        .explain_block_with_workspace_into(good_view.into(), &mut good_out, &mut ws4, &pool4)
        .expect("workspace must recover cleanly after error");

    // ±inf rejected upfront at earliest cell.
    let mut inf_data = vec![0.0_f64; 64 * 2];
    inf_data[50 * 2 + 1] = f64::INFINITY;
    inf_data[10 * 2 + 1] = f64::NEG_INFINITY;
    let inf_view = RowMajorView::try_new(&inf_data, 64, 2).expect("inf");
    let inf_err = cat_exp
        .explain_block_with_workspace_into(inf_view.into(), &mut out, &mut ws4, &pool4)
        .expect_err("must reject inf");
    assert!(matches!(
        inf_err,
        ArborError::InvalidFloat { index: 21, .. }
    ));

    // Undersized / mismatched workspace rejected without reallocating.
    let mut ws1 = cat_exp.allocate_workspace(1).expect("ws1");
    assert!(matches!(
        cat_exp.explain_block_with_workspace_into(
            good_view.into(),
            &mut good_out,
            &mut ws1,
            &pool4
        ),
        Err(ArborError::ShapeMismatch {
            expected: 4,
            actual: 1,
            ..
        })
    ));
    let lin_exp = TreeShapExplainer::new(
        &cat_ens,
        TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::Linear),
    )
    .expect("lin");
    let mut ws4_lin = lin_exp.allocate_workspace(4).expect("ws4 lin");
    let pd_exp = TreeShapExplainer::new(
        &cat_ens,
        TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::PathDependent),
    )
    .expect("pd");
    assert!(matches!(
        pd_exp.explain_block_with_workspace_into(
            good_view.into(),
            &mut good_out,
            &mut ws4_lin,
            &pool4
        ),
        Err(ArborError::InvalidData { .. })
    ));
    // Auto on depth <= 1 selects PathDependent while respecting explicit Linear override.
    assert!(matches!(
        lin_exp.explain_block_with_workspace_into(
            good_view.into(),
            &mut good_out,
            &mut ws4,
            &pool4
        ),
        Err(ArborError::InvalidData { .. })
    ));
    pd_exp
        .explain_block_with_workspace_into(good_view.into(), &mut good_out, &mut ws4, &pool4)
        .expect("Auto on depth <= 1 allocates PathDependent workspace");
}

// ---------------------------------------------------------------------------
// M7-T12: Exact O(2^p) Brute-Force Coalition Oracles (p in {3, 5, 7, 8})
// ---------------------------------------------------------------------------

fn m7_t12_exact_brute_force_coalition_oracles() {
    let mut rng = Xoshiro256PlusPlus::from_seed(712);

    for &p in &[3usize, 5, 7, 8] {
        let num_outputs = if p == 5 { 3 } else { 1 };
        let n_trees = num_outputs * 3;
        let active: Vec<u32> = (0..(p - 1) as u32).collect(); // leave last feature as dummy too
        let cat_feats: Vec<u32> = if p >= 5 { vec![1] } else { vec![] };

        let mut trees = Vec::with_capacity(n_trees);
        for _ in 0..n_trees {
            trees.push(build_random_tree(
                &mut rng, p, &active, &cat_feats, 5, true, true,
            ));
        }
        let base_scores: Vec<f64> = (0..num_outputs).map(|k| 0.35 - 0.2 * (k as f64)).collect();
        let post = if num_outputs >= 3 {
            PostTransform::Softmax
        } else {
            PostTransform::Identity
        };
        let ens = TreeEnsemble::try_new(p, base_scores, post, trees).expect("ens");

        // Build background Z (M = 6 rows) with integer categories on cat_feats and occasional NaNs.
        let n_bg = 6usize;
        let mut bg = vec![0.0_f64; n_bg * p];
        for r in 0..n_bg {
            for c in 0..p {
                if cat_feats.contains(&(c as u32)) {
                    bg[r * p + c] = if r == 5 {
                        f64::NAN
                    } else {
                        ((r + c) % 5) as f64
                    };
                } else {
                    bg[r * p + c] = if r == 4 && c == 0 {
                        f64::NAN
                    } else {
                        (rng.next_f64() * 4.0) - 2.0
                    };
                }
            }
        }
        let bg_view = RowMajorView::try_new(&bg, n_bg, p).expect("bg");

        let pd_exp = TreeShapExplainer::new(
            &ens,
            TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::PathDependent),
        )
        .expect("pd");
        let lin_exp = TreeShapExplainer::new(
            &ens,
            TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::Linear),
        )
        .expect("lin");
        let int_exp = InterventionalTreeShapExplainer::new(
            &ens,
            bg_view.into(),
            ParallelismConfig {
                num_threads: Some(2),
                ..ParallelismConfig::default()
            },
        )
        .expect("int");

        // Test 3 foreground rows per p (including NaN and integer categorical values).
        for row_idx in 0..3usize {
            let mut x = vec![0.0_f64; p];
            for (c, xc) in x.iter_mut().enumerate() {
                if cat_feats.contains(&(c as u32)) {
                    *xc = if row_idx == 2 {
                        f64::NAN
                    } else {
                        ((row_idx * 2 + c) % 6) as f64
                    };
                } else {
                    *xc = if row_idx == 1 && c == 0 {
                        f64::NAN
                    } else {
                        (rng.next_f64() * 4.0) - 2.0
                    };
                }
            }

            let (oracle_path, oracle_path_ev) =
                brute_force_path_dependent_ensemble(&ens, &x, CoverSource::Auto);
            let (oracle_int, oracle_int_ev) =
                brute_force_interventional_ensemble(&ens, &x, &bg, n_bg);

            let out_pd = pd_exp.explain_row_f64(&x).expect("pd row");
            let out_lin = lin_exp.explain_row_f64(&x).expect("lin row");
            let mut out_int = vec![0.0_f64; num_outputs * (p + 1)];
            int_exp
                .explain_row_f64_into(&x, &mut out_int)
                .expect("int row");

            for k in 0..num_outputs {
                let base = k * (p + 1);
                assert!(
                    (out_pd[base + p] - oracle_path_ev[k]).abs() < 1e-12,
                    "p={p}, k={k} path expected mismatch"
                );
                assert!(
                    (out_lin[base + p] - oracle_path_ev[k]).abs() < 1e-12,
                    "p={p}, k={k} linear expected mismatch"
                );
                assert!(
                    (out_int[base + p] - oracle_int_ev[k]).abs() < 1e-12,
                    "p={p}, k={k} int expected mismatch"
                );
                for j in 0..p {
                    let diff_pd = (out_pd[base + j] - oracle_path[k][j]).abs();
                    let diff_lin = (out_lin[base + j] - oracle_path[k][j]).abs();
                    let diff_int = (out_int[base + j] - oracle_int[k][j]).abs();
                    assert!(
                        diff_pd < 1e-12,
                        "M7-T12 p={p} row={row_idx} k={k} j={j}: PD diff={diff_pd}"
                    );
                    assert!(
                        diff_lin < 1e-12,
                        "M7-T12 p={p} row={row_idx} k={k} j={j}: Linear diff={diff_lin}"
                    );
                    assert!(
                        diff_int < 1e-12,
                        "M7-T12 p={p} row={row_idx} k={k} j={j}: Interventional diff={diff_int}"
                    );
                }
            }

            // Pairwise interaction brute-force oracle verification for p <= 6.
            if p <= 6 {
                let (oracle_inter, oracle_inter_ev) =
                    brute_force_interactions_ensemble(&ens, &x, CoverSource::Auto);
                let mut out_inter = vec![0.0_f64; num_outputs * (p * p + 1)];
                lin_exp
                    .explain_interactions_row_f64_into(&x, &mut out_inter)
                    .expect("interactions");
                for k in 0..num_outputs {
                    let base = k * (p * p + 1);
                    assert!((out_inter[base + p * p] - oracle_inter_ev[k]).abs() < 1e-12);
                    for i in 0..p {
                        let mut row_sum = 0.0_f64;
                        for j in 0..p {
                            let val = out_inter[base + i * p + j];
                            let sym = out_inter[base + j * p + i];
                            assert_eq!(
                                val.to_bits(),
                                sym.to_bits(),
                                "interaction matrix must be symmetric"
                            );
                            let diff = (val - oracle_inter[k][i * p + j]).abs();
                            assert!(
                                diff < 1e-12,
                                "M7-T12 interaction p={p} k={k} ({i},{j}): diff={diff}"
                            );
                            row_sum += val;
                        }
                        assert!(
                            (row_sum - out_lin[k * (p + 1) + i]).abs() < 1e-12,
                            "interaction row sum must match main attribution"
                        );
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// M7-T13: Efficiency / Local Accuracy Axiom (< 1e-11)
// ---------------------------------------------------------------------------

fn m7_t13_efficiency_axiom() {
    let mut rng = Xoshiro256PlusPlus::from_seed(713);
    let pool = ThreadPool::new(2).expect("pool");

    // 1. Deep unbalanced tree (D = 32)
    let deep_tree = build_deep_caterpillar_tree(6, &[0, 1, 2, 3, 4], 32, 7130);
    let deep_ens = TreeEnsemble::try_new(6, vec![-0.42], PostTransform::Identity, vec![deep_tree])
        .expect("deep ens");
    let mut x_deep = vec![0.0_f64; 16 * 6];
    for v in &mut x_deep {
        *v = (rng.next_f64() * 4.0) - 2.0;
    }
    let view_deep = RowMajorView::try_new(&x_deep, 16, 6).expect("view");
    let raw_deep = deep_ens
        .predict_block(view_deep.into(), true, &pool)
        .expect("raw");
    for alg in [TreeShapAlgorithm::Linear, TreeShapAlgorithm::PathDependent] {
        let exp = TreeShapExplainer::new(&deep_ens, TreeShapConfig::new().with_algorithm(alg))
            .expect("exp");
        let shap = exp.explain_block(view_deep.into()).expect("shap");
        for r in 0..16 {
            let sum: f64 = shap[r * 7..(r + 1) * 7].iter().sum();
            assert!(
                (sum - raw_deep[r]).abs() < 1e-11,
                "D=32 {alg:?} row {r}: sum={sum}, raw={}",
                raw_deep[r]
            );
        }
    }

    // 2. Multiclass (K = 5, PostTransform::Softmax) -> Efficiency against raw margins!
    let k_out = 5usize;
    let p_mc = 7usize;
    let active_mc: Vec<u32> = vec![0, 1, 2, 3, 4, 5];
    let mut mc_trees = Vec::with_capacity(k_out * 4);
    for _ in 0..(k_out * 4) {
        mc_trees.push(build_random_tree(
            &mut rng,
            p_mc,
            &active_mc,
            &[2],
            5,
            false,
            true,
        ));
    }
    let mc_ens = TreeEnsemble::try_new(
        p_mc,
        vec![-0.3, 0.1, 0.25, -0.15, 0.4],
        PostTransform::Softmax,
        mc_trees,
    )
    .expect("mc ens");
    let mut x_mc = vec![0.0_f64; 12 * p_mc];
    for r in 0..12 {
        for c in 0..p_mc {
            x_mc[r * p_mc + c] = if c == 2 {
                (r % 4) as f64
            } else {
                (rng.next_f64() * 3.0) - 1.5
            };
        }
    }
    let mc_view = RowMajorView::try_new(&x_mc, 12, p_mc).expect("mc view");
    let raw_mc = mc_ens
        .predict_block(mc_view.into(), true, &pool)
        .expect("mc raw");
    for alg in [TreeShapAlgorithm::Linear, TreeShapAlgorithm::PathDependent] {
        let exp = TreeShapExplainer::new(&mc_ens, TreeShapConfig::new().with_algorithm(alg))
            .expect("mc exp");
        let shap = exp.explain_block(mc_view.into()).expect("mc shap");
        for r in 0..12 {
            for k in 0..k_out {
                let base = (r * k_out + k) * (p_mc + 1);
                let sum: f64 = shap[base..base + p_mc + 1].iter().sum();
                let raw = raw_mc[r * k_out + k];
                assert!(
                    (sum - raw).abs() < 1e-11,
                    "MC K=5 {alg:?} row={r} k={k}: sum={sum}, raw={raw}"
                );
            }
        }
    }
    let mc_int = InterventionalTreeShapExplainer::new(
        &mc_ens,
        mc_view.slice_rows(0..6).expect("slice").into(),
        ParallelismConfig {
            num_threads: Some(2),
            ..ParallelismConfig::default()
        },
    )
    .expect("mc int");
    let shap_int = mc_int.explain_block(mc_view.into()).expect("mc int shap");
    for r in 0..12 {
        for k in 0..k_out {
            let base = (r * k_out + k) * (p_mc + 1);
            let sum: f64 = shap_int[base..base + p_mc + 1].iter().sum();
            let raw = raw_mc[r * k_out + k];
            assert!(
                (sum - raw).abs() < 1e-11,
                "MC K=5 Interventional row={r} k={k}: sum={sum}, raw={raw}"
            );
        }
    }

    // 3. LightGBM .txt with ASCII-rounded internal_weight (`M7-Trap-SHAP-04`):
    //    Notice internal_weight=100.0 while leaf_weight = 33.334 + 33.334 + 33.334 = 100.002!
    let lgb_rounded_txt = "\
tree
version=v4
num_class=1
num_tree_per_iteration=1
label_index=0
max_feature_idx=2
objective=regression
feature_names=f0 f1 f2
feature_infos=none none none

Tree=0
num_leaves=3
num_cat=0
split_feature=0 1
split_gain=12.5 8.2
threshold=0.5 -0.25
decision_type=2 2
left_child=-1 1
right_child=1 -2
leaf_value=-1.5 2.25 4.75
leaf_weight=33.334 33.334 33.334
leaf_count=33 33 34
internal_value=1.0 3.5
internal_weight=100.0 66.66
internal_count=100 67
shrinkage=1

end of trees
";
    // Note: in LightGBM text, node 0 left=-1 (leaf 0), right=1 (internal 1); node 1 left=-2 (leaf 1), right=-3 (leaf 2).
    let lgb_rounded_txt = lgb_rounded_txt.replace(
        "left_child=-1 1\nright_child=1 -2",
        "left_child=-1 -2\nright_child=1 -3",
    );
    let lgb_ens = TreeEnsemble::from_lightgbm_text(&lgb_rounded_txt).expect("parse lgb");
    let lgb_lin = TreeShapExplainer::from_ensemble(&lgb_ens).expect("lgb lin");
    let lgb_pd = TreeShapExplainer::new(
        &lgb_ens,
        TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::PathDependent),
    )
    .expect("lgb pd");
    for row in [
        [0.0_f64, 0.0, 9.0],
        [1.0, -1.0, 9.0],
        [1.0, 1.0, 9.0],
        [f64::NAN, f64::NAN, 9.0],
    ] {
        let raw = lgb_ens.predict_row_raw_f64(&row).expect("raw");
        let p_lin = lgb_lin.explain_row_f64(&row).expect("lin");
        let p_pd = lgb_pd.explain_row_f64(&row).expect("pd");
        assert!(
            (p_lin.iter().sum::<f64>() - raw).abs() < 1e-12,
            "LightGBM rounded-weight Linear Efficiency failed"
        );
        assert!(
            (p_pd.iter().sum::<f64>() - raw).abs() < 1e-12,
            "LightGBM rounded-weight PD Efficiency failed"
        );
        for (&a, &b) in p_lin.iter().zip(&p_pd) {
            assert!((a - b).abs() < 1e-12);
        }
    }

    // 4. Empirical background cover when foreground `x` visits a 0-background-cover branch
    //    AND with a repeated feature whose `z_prev == 0.0`!
    let rep_zero_nodes = vec![
        TreeNode::numerical_split(0, 0.5, 1, 2, true, 0),
        TreeNode::leaf(-1.5, 0, 1),
        TreeNode::numerical_split(0, 1.5, 3, 4, true, 1), // repeated f0 inside 0-cover branch!
        TreeNode::leaf(2.25, 1, 2),
        TreeNode::leaf(4.75, 2, 2),
    ];
    let rep_zero_tree =
        FlatTree::try_new(3, &rep_zero_nodes, None, Vec::new()).expect("rep zero tree");
    let rep_zero_ens =
        TreeEnsemble::try_new(3, vec![0.25], PostTransform::Identity, vec![rep_zero_tree])
            .expect("rep zero ens");
    let bg_small = [
        -2.0_f64, -2.0, -2.0, // all background rows go strictly to leaf 0 (-1.5)
        -1.0, -1.0, -1.0,
    ];
    let bg_small_view = RowMajorView::try_new(&bg_small, 2, 3).expect("bg");
    for ens in [&lgb_ens, &rep_zero_ens] {
        let emp_lin = TreeShapExplainer::from_background_cover(
            ens,
            bg_small_view.into(),
            TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::Linear),
            &pool,
        )
        .expect("emp lin");
        let emp_pd = TreeShapExplainer::from_background_cover(
            ens,
            bg_small_view.into(),
            TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::PathDependent),
            &pool,
        )
        .expect("emp pd");
        for oob_row in [[1.0_f64, 5.0, 100.0], [5.0_f64, 5.0, 100.0]] {
            let raw_oob = ens.predict_row_raw_f64(&oob_row).expect("raw oob");
            let e_lin = emp_lin.explain_row_f64(&oob_row).expect("e_lin");
            let e_pd = emp_pd.explain_row_f64(&oob_row).expect("e_pd");
            assert!((e_lin.iter().sum::<f64>() - raw_oob).abs() < 1e-12);
            assert!((e_pd.iter().sum::<f64>() - raw_oob).abs() < 1e-12);
            for (&a, &b) in e_lin.iter().zip(&e_pd) {
                assert!(a.is_finite() && b.is_finite());
                assert!(
                    (a - b).abs() < 1e-12,
                    "zero-cover branch Linear vs PD: {a} vs {b}"
                );
            }
        }
    }

    // 5. Deep tree (D = 36 > INT_STACK_MAX_DEPTH) on InterventionalTreeShapExplainer (heap fallback).
    let deep36_tree = build_deep_caterpillar_tree(4, &[0, 1, 2], 36, 7136);
    let deep36_ens =
        TreeEnsemble::try_new(4, vec![0.1], PostTransform::Identity, vec![deep36_tree])
            .expect("deep36 ens");
    let bg36 = [-1.0_f64, 0.2, 0.8, 0.0, 1.2, -0.5, -0.9, 1.0];
    let bg36_view = RowMajorView::try_new(&bg36, 2, 4).expect("bg36");
    let int36 = InterventionalTreeShapExplainer::new(
        &deep36_ens,
        bg36_view.into(),
        ParallelismConfig {
            num_threads: Some(2),
            ..ParallelismConfig::default()
        },
    )
    .expect("int36");
    assert_eq!(int36.n_features(), 4);
    assert_eq!(int36.num_outputs(), 1);
    assert_eq!(int36.background_rows(), 2);
    let x36 = [0.4_f64, -0.3, 0.7, 99.0];
    let mut out36 = [0.0_f64; 5];
    int36
        .explain_row_f64_into(&x36, &mut out36)
        .expect("int36 row");
    let raw36 = deep36_ens.predict_row_raw_f64(&x36).expect("raw36");
    assert!((out36.iter().sum::<f64>() - raw36).abs() < 1e-11);
    assert_eq!(out36[3].to_bits(), 0);
}

// ---------------------------------------------------------------------------
// M7-T14: Dummy / Null-Feature Axiom (exact +0.0, to_bits() == 0)
// ---------------------------------------------------------------------------

fn m7_t14_dummy_feature_axiom() {
    let mut rng = Xoshiro256PlusPlus::from_seed(714);
    let p = 6usize;
    let active = [0u32, 2, 4]; // features 1, 3, 5 are dummy features!
    let dummy_feats = [1usize, 3, 5];
    let trees: Vec<FlatTree> = (0..6)
        .map(|_| build_random_tree(&mut rng, p, &active, &[], 4, true, true))
        .collect();
    let ens = TreeEnsemble::try_new(p, vec![0.1, -0.2], PostTransform::Identity, trees)
        .expect("dummy ens");

    let bg = [
        -1.0,
        100.0,
        0.5,
        -50.0,
        0.2,
        999.0, //
        1.5,
        -200.0,
        -0.8,
        30.0,
        -0.4,
        f64::NAN, //
        0.0,
        0.0,
        1.2,
        7.0,
        1.5,
        -12.0,
    ];
    let bg_view = RowMajorView::try_new(&bg, 3, p).expect("bg");

    let lin = TreeShapExplainer::from_ensemble(&ens).expect("lin");
    let pd = TreeShapExplainer::new(
        &ens,
        TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::PathDependent),
    )
    .expect("pd");
    let int_exp = InterventionalTreeShapExplainer::new(
        &ens,
        bg_view.into(),
        ParallelismConfig {
            num_threads: Some(2),
            ..ParallelismConfig::default()
        },
    )
    .expect("int");

    let x = [0.75, 1e6, -0.5, f64::NAN, 1.25, -9999.0];
    let out_lin = lin.explain_row_f64(&x).expect("lin");
    let out_pd = pd.explain_row_f64(&x).expect("pd");
    let mut out_int = vec![0.0_f64; 2 * (p + 1)];
    int_exp.explain_row_f64_into(&x, &mut out_int).expect("int");
    let mut out_inter = vec![0.0_f64; 2 * (p * p + 1)];
    lin.explain_interactions_row_f64_into(&x, &mut out_inter)
        .expect("inter");

    for k in 0..2 {
        let base = k * (p + 1);
        let ibase = k * (p * p + 1);
        for &d in &dummy_feats {
            assert_eq!(
                out_lin[base + d].to_bits(),
                0,
                "Linear dummy feat {d} != +0.0"
            );
            assert_eq!(out_pd[base + d].to_bits(), 0, "PD dummy feat {d} != +0.0");
            assert_eq!(out_int[base + d].to_bits(), 0, "Int dummy feat {d} != +0.0");
            for other in 0..p {
                assert_eq!(
                    out_inter[ibase + d * p + other].to_bits(),
                    0,
                    "Interaction row dummy ({d}, {other}) != +0.0"
                );
                assert_eq!(
                    out_inter[ibase + other * p + d].to_bits(),
                    0,
                    "Interaction col dummy ({other}, {d}) != +0.0"
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// M7-T15: Symmetry Axiom (< 1e-12)
// ---------------------------------------------------------------------------

fn m7_t15_symmetry_axiom() {
    // Symmetric pair of trees implementing symmetric g(x0, x1) AND logical (x0 > 0) & (x1 > 0):
    // Tree A splits f0 <= 0 then f1 <= 0; Tree B splits f1 <= 0 then f0 <= 0 with symmetric covers.
    let make_sym_tree = |first_f: u32, second_f: u32, v00: f64, v01: f64, v10: f64, v11: f64| {
        let nodes = vec![
            TreeNode::numerical_split(first_f, 0.0, 1, 2, true, 0),
            TreeNode::numerical_split(second_f, 0.0, 3, 4, true, 1),
            TreeNode::numerical_split(second_f, 0.0, 5, 6, true, 1),
            TreeNode::leaf(v00, 0, 2),
            TreeNode::leaf(v01, 1, 2),
            TreeNode::leaf(v10, 2, 2),
            TreeNode::leaf(v11, 3, 2),
        ];
        // Symmetric leaf covers: c(0,0)=4, c(0,1)=c(1,0)=3, c(1,1)=6
        let stats = vec![
            TreeNodeStat {
                sum_hess: 16.0,
                base_value: 0.0,
                split_gain: 1.0,
                sample_count: 16,
                parent: LEAF_NODE_INDEX,
            },
            TreeNodeStat {
                sum_hess: 7.0,
                base_value: 0.0,
                split_gain: 1.0,
                sample_count: 7,
                parent: 0,
            },
            TreeNodeStat {
                sum_hess: 9.0,
                base_value: 0.0,
                split_gain: 1.0,
                sample_count: 9,
                parent: 0,
            },
            TreeNodeStat {
                sum_hess: 4.0,
                base_value: v00,
                split_gain: 0.0,
                sample_count: 4,
                parent: 1,
            },
            TreeNodeStat {
                sum_hess: 3.0,
                base_value: v01,
                split_gain: 0.0,
                sample_count: 3,
                parent: 1,
            },
            TreeNodeStat {
                sum_hess: 3.0,
                base_value: v10,
                split_gain: 0.0,
                sample_count: 3,
                parent: 2,
            },
            TreeNodeStat {
                sum_hess: 6.0,
                base_value: v11,
                split_gain: 0.0,
                sample_count: 6,
                parent: 2,
            },
        ];
        FlatTree::try_new(3, &nodes, Some(stats), Vec::new()).expect("sym tree")
    };

    // Case 1: Symmetric g(x0 + x1) (v01 == v10)
    let ens_sum = TreeEnsemble::try_new(
        3,
        vec![0.0],
        PostTransform::Identity,
        vec![
            make_sym_tree(0, 1, -2.0, 1.5, 1.5, 6.0),
            make_sym_tree(1, 0, -2.0, 1.5, 1.5, 6.0),
        ],
    )
    .expect("sym sum");

    // Case 2: Symmetric logical AND (x0 > 0) & (x1 > 0)
    let ens_and = TreeEnsemble::try_new(
        3,
        vec![0.0],
        PostTransform::Identity,
        vec![
            make_sym_tree(0, 1, 0.0, 0.0, 0.0, 5.0),
            make_sym_tree(1, 0, 0.0, 0.0, 0.0, 5.0),
        ],
    )
    .expect("sym and");

    // Symmetric background distribution closed under swapping columns 0 and 1.
    let sym_bg = [
        -1.0_f64, -1.0, 0.0, //
        -1.0, 1.0, 0.0, //
        1.0, -1.0, 0.0, //
        1.0, 1.0, 0.0,
    ];
    let bg_view = RowMajorView::try_new(&sym_bg, 4, 3).expect("bg");

    for ens in [&ens_sum, &ens_and] {
        let lin = TreeShapExplainer::from_ensemble(ens).expect("lin");
        let pd = TreeShapExplainer::new(
            ens,
            TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::PathDependent),
        )
        .expect("pd");
        let int_exp = InterventionalTreeShapExplainer::new(
            ens,
            bg_view.into(),
            ParallelismConfig {
                num_threads: Some(2),
                ..ParallelismConfig::default()
            },
        )
        .expect("int");

        for &val in &[-2.5_f64, 0.0, 2.5, f64::NAN] {
            let x = [val, val, 42.0];
            let p_lin = lin.explain_row_f64(&x).expect("lin");
            let p_pd = pd.explain_row_f64(&x).expect("pd");
            let mut p_int = [0.0_f64; 4];
            int_exp.explain_row_f64_into(&x, &mut p_int).expect("int");
            assert!(
                (p_lin[0] - p_lin[1]).abs() < 1e-12,
                "Linear symmetry violated for val={val}: {} vs {}",
                p_lin[0],
                p_lin[1]
            );
            assert!(
                (p_pd[0] - p_pd[1]).abs() < 1e-12,
                "PD symmetry violated for val={val}: {} vs {}",
                p_pd[0],
                p_pd[1]
            );
            assert!(
                (p_int[0] - p_int[1]).abs() < 1e-12,
                "Int symmetry violated for val={val}: {} vs {}",
                p_int[0],
                p_int[1]
            );
        }
    }
}

// ---------------------------------------------------------------------------
// M7-T16: Additivity / Linearity Axiom (< 1e-12)
// ---------------------------------------------------------------------------

fn scale_tree(tree: &FlatTree, alpha: f64) -> FlatTree {
    let nodes: Vec<TreeNode> = tree
        .nodes()
        .iter()
        .map(|&n| {
            if n.is_leaf() {
                TreeNode::leaf(n.leaf_value() * alpha, n.leaf_id(), n.depth)
            } else {
                n
            }
        })
        .collect();
    let stats = tree.stats().map(|s| {
        s.iter()
            .map(|&st| TreeNodeStat {
                base_value: st.base_value * alpha,
                ..st
            })
            .collect()
    });
    FlatTree::try_new(
        tree.n_features(),
        &nodes,
        stats,
        tree.cat_bitsets().to_vec(),
    )
    .expect("scaled tree")
}

fn m7_t16_additivity_linearity_axiom() {
    let mut rng = Xoshiro256PlusPlus::from_seed(716);
    let p = 5usize;
    let t1 = build_random_tree(&mut rng, p, &[0, 1, 2, 3], &[2], 4, true, true);
    let t2 = build_random_tree(&mut rng, p, &[0, 1, 3, 4], &[], 5, true, true);
    let alpha = 2.75_f64;
    let beta = -1.35_f64;
    let b1 = 0.6_f64;
    let b2 = -0.4_f64;

    let e1 =
        TreeEnsemble::try_new(p, vec![b1], PostTransform::Identity, vec![t1.clone()]).expect("e1");
    let e2 =
        TreeEnsemble::try_new(p, vec![b2], PostTransform::Identity, vec![t2.clone()]).expect("e2");
    let e_comb = TreeEnsemble::try_new(
        p,
        vec![alpha * b1 + beta * b2],
        PostTransform::Identity,
        vec![scale_tree(&t1, alpha), scale_tree(&t2, beta)],
    )
    .expect("e_comb");

    let bg = [
        -1.0, 0.5, 0.0, 1.0, -0.5, //
        0.5, -0.5, 1.0, -1.0, 0.5, //
        1.5, 1.5, 2.0, 0.2, 1.2,
    ];
    let bg_view = RowMajorView::try_new(&bg, 3, p).expect("bg");
    let x = [0.3, -0.7, 1.0, 0.8, -0.2];

    for alg in [TreeShapAlgorithm::Linear, TreeShapAlgorithm::PathDependent] {
        let cfg = TreeShapConfig::new().with_algorithm(alg);
        let p1 = TreeShapExplainer::new(&e1, cfg)
            .expect("exp1")
            .explain_row_f64(&x)
            .expect("p1");
        let p2 = TreeShapExplainer::new(&e2, cfg)
            .expect("exp2")
            .explain_row_f64(&x)
            .expect("p2");
        let pc = TreeShapExplainer::new(&e_comb, cfg)
            .expect("expc")
            .explain_row_f64(&x)
            .expect("pc");
        for i in 0..(p + 1) {
            let expected = alpha * p1[i] + beta * p2[i];
            assert!(
                (pc[i] - expected).abs() < 1e-12,
                "Additivity {alg:?} idx {i}: got {}, expected {expected}",
                pc[i]
            );
        }
    }

    // Interventional additivity
    let par = ParallelismConfig {
        num_threads: Some(2),
        ..ParallelismConfig::default()
    };
    let mut i1 = vec![0.0_f64; p + 1];
    let mut i2 = vec![0.0_f64; p + 1];
    let mut ic = vec![0.0_f64; p + 1];
    InterventionalTreeShapExplainer::new(&e1, bg_view.into(), par)
        .expect("ie1")
        .explain_row_f64_into(&x, &mut i1)
        .expect("i1");
    InterventionalTreeShapExplainer::new(&e2, bg_view.into(), par)
        .expect("ie2")
        .explain_row_f64_into(&x, &mut i2)
        .expect("i2");
    InterventionalTreeShapExplainer::new(&e_comb, bg_view.into(), par)
        .expect("iec")
        .explain_row_f64_into(&x, &mut ic)
        .expect("ic");
    for idx in 0..(p + 1) {
        let expected = alpha * i1[idx] + beta * i2[idx];
        assert!(
            (ic[idx] - expected).abs() < 1e-12,
            "Interventional additivity idx {idx}: got {}, expected {expected}",
            ic[idx]
        );
    }

    // Interaction additivity
    let mut m1 = vec![0.0_f64; p * p + 1];
    let mut m2 = vec![0.0_f64; p * p + 1];
    let mut mc = vec![0.0_f64; p * p + 1];
    TreeShapExplainer::from_ensemble(&e1)
        .expect("e1")
        .explain_interactions_row_f64_into(&x, &mut m1)
        .expect("m1");
    TreeShapExplainer::from_ensemble(&e2)
        .expect("e2")
        .explain_interactions_row_f64_into(&x, &mut m2)
        .expect("m2");
    TreeShapExplainer::from_ensemble(&e_comb)
        .expect("ec")
        .explain_interactions_row_f64_into(&x, &mut mc)
        .expect("mc");
    for idx in 0..(p * p + 1) {
        let expected = alpha * m1[idx] + beta * m2[idx];
        assert!(
            (mc[idx] - expected).abs() < 1e-12,
            "Interaction additivity idx {idx}: got {}, expected {expected}",
            mc[idx]
        );
    }
}

// ---------------------------------------------------------------------------
// M7-T17: 5x Repeated-Feature Hot-Path & Extreme z_k = 1e-15 Torture Test
// ---------------------------------------------------------------------------

fn m7_t17_repeated_feature_extreme_z_torture() {
    // Interleaved 7-level path where feature 0 splits 5 times (levels 0, 2, 3, 5, 6)
    // alongside features 1 and 2, with extreme cover ratios `1 : 1e9` and `z_k = 1e-15`!
    let nodes = vec![
        TreeNode::numerical_split(0, 1.0, 1, 2, true, 0),
        TreeNode::numerical_split(1, 0.0, 3, 4, true, 1),
        TreeNode::leaf(10.0, 0, 1),
        TreeNode::numerical_split(0, 0.5, 5, 6, true, 2),
        TreeNode::leaf(-4.0, 1, 2),
        TreeNode::numerical_split(0, 0.25, 7, 8, true, 3),
        TreeNode::leaf(22.0, 2, 3),
        TreeNode::numerical_split(2, 0.0, 9, 10, false, 4),
        TreeNode::leaf(-8.0, 3, 4),
        TreeNode::numerical_split(0, 0.125, 11, 12, true, 5),
        TreeNode::leaf(35.0, 4, 5),
        TreeNode::numerical_split(0, 0.0625, 13, 14, true, 6),
        TreeNode::leaf(-12.0, 5, 6),
        TreeNode::leaf(77.0, 6, 7),
        TreeNode::leaf(-33.0, 7, 7),
    ];
    let leaf_covers: [(usize, f64); 8] = [
        (2, 1e15), // forces z_0 at root -> ~1e-15
        (4, 1e9),  // forces 1 : 1e9 ratio at depth 1
        (6, 1e6),
        (8, 1e4),
        (10, 1e2),
        (12, 10.0),
        (13, 1.0),
        (14, 1.0),
    ];
    let n_nodes = nodes.len();
    let mut parents = vec![LEAF_NODE_INDEX; n_nodes];
    for (idx, nd) in nodes.iter().enumerate() {
        if !nd.is_leaf() {
            parents[nd.left_child as usize] = idx as u32;
            parents[nd.right_child() as usize] = idx as u32;
        }
    }
    let mut sum_hess = vec![0.0_f64; n_nodes];
    for &(idx, c) in &leaf_covers {
        sum_hess[idx] = c;
    }
    for idx in (0..n_nodes).rev() {
        if !nodes[idx].is_leaf() {
            sum_hess[idx] = sum_hess[nodes[idx].left_child as usize]
                + sum_hess[nodes[idx].right_child() as usize];
        }
    }
    let stats: Vec<TreeNodeStat> = (0..n_nodes)
        .map(|idx| TreeNodeStat {
            sum_hess: sum_hess[idx],
            base_value: if nodes[idx].is_leaf() {
                nodes[idx].leaf_value()
            } else {
                0.0
            },
            split_gain: if nodes[idx].is_leaf() { 0.0 } else { 1.0 },
            sample_count: 1,
            parent: parents[idx],
        })
        .collect();

    let tree = FlatTree::try_new(4, &nodes, Some(stats), Vec::new()).expect("torture tree");
    let ens = TreeEnsemble::try_new(4, vec![0.5], PostTransform::Identity, vec![tree])
        .expect("torture ens");

    let pd = TreeShapExplainer::new(
        &ens,
        TreeShapConfig::new()
            .with_algorithm(TreeShapAlgorithm::PathDependent)
            .with_cover_source(CoverSource::SumHess),
    )
    .expect("pd");
    let lin = TreeShapExplainer::new(
        &ens,
        TreeShapConfig::new()
            .with_algorithm(TreeShapAlgorithm::Linear)
            .with_cover_source(CoverSource::SumHess),
    )
    .expect("lin");

    for x in [
        [0.01, -1.0, -1.0, 99.0],
        [0.10, -1.0, -1.0, 99.0],
        [0.20, -1.0, 1.0, 99.0],
        [0.40, 1.0, -1.0, 99.0],
        [0.80, -1.0, -1.0, 99.0],
        [2.00, 1.0, 1.0, 99.0],
    ] {
        let raw = ens.predict_row_raw_f64(&x).expect("raw");
        let (oracle, oracle_ev) =
            brute_force_path_dependent_ensemble(&ens, &x, CoverSource::SumHess);
        let p_pd = pd.explain_row_f64(&x).expect("pd");
        let p_lin = lin.explain_row_f64(&x).expect("lin");

        assert!((p_pd[4] - oracle_ev[0]).abs() < 1e-11);
        assert!((p_lin[4] - oracle_ev[0]).abs() < 1e-11);
        assert!((p_pd.iter().sum::<f64>() - raw).abs() < 1e-11);
        assert!((p_lin.iter().sum::<f64>() - raw).abs() < 1e-11);

        for j in 0..4 {
            assert!(p_pd[j].is_finite() && p_lin[j].is_finite());
            assert!(
                (p_pd[j] - oracle[0][j]).abs() < 1e-11,
                "Torture PD x={x:?} j={j}: got {}, oracle {}",
                p_pd[j],
                oracle[0][j]
            );
            assert!(
                (p_lin[j] - oracle[0][j]).abs() < 1e-11,
                "Torture Linear x={x:?} j={j}: got {}, oracle {}",
                p_lin[j],
                oracle[0][j]
            );
            assert!(
                (p_pd[j] - p_lin[j]).abs() < 1e-11,
                "Torture PD vs Linear x={x:?} j={j}: {} vs {}",
                p_pd[j],
                p_lin[j]
            );
        }
        assert_eq!(p_pd[3].to_bits(), 0);
        assert_eq!(p_lin[3].to_bits(), 0);
    }
}

// ---------------------------------------------------------------------------
// M7-T18: Depth Sweep (D in 1..=32, 64, 68) & Extended Routing + Codecs
// ---------------------------------------------------------------------------

fn m7_t18_depth_sweep_and_extended_routing_codecs() {
    let pool = ThreadPool::new(2).expect("pool");

    // 1. Cross-algorithm depth sweep D in {1, 2, 4, 8, 12, 16, 24, 32, 64, 68}.
    let x_probe = [0.25_f64, -0.75, 0.9, -1.1, 0.0, 1.4, -0.2, 0.6];
    for &depth in &[1usize, 2, 4, 8, 12, 16, 24, 32, 64, 68] {
        let tree =
            build_deep_caterpillar_tree(8, &[0, 1, 2, 3, 4, 5, 6, 7], depth, 7180 + depth as u64);
        let ens = TreeEnsemble::try_new(8, vec![0.125], PostTransform::Identity, vec![tree])
            .expect("depth ens");
        let pd = TreeShapExplainer::new(
            &ens,
            TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::PathDependent),
        )
        .expect("pd");
        let lin = TreeShapExplainer::new(
            &ens,
            TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::Linear),
        )
        .expect("lin");

        let p_pd = pd.explain_row_f64(&x_probe).expect("pd");
        let p_lin = lin.explain_row_f64(&x_probe).expect("lin");
        let raw = ens.predict_row_raw_f64(&x_probe).expect("raw");

        assert!(
            (p_pd.iter().sum::<f64>() - raw).abs() < 1e-11,
            "depth={depth} PD Efficiency failed"
        );
        assert!(
            (p_lin.iter().sum::<f64>() - raw).abs() < 1e-11,
            "depth={depth} Linear Efficiency failed"
        );
        let max_diff = p_pd
            .iter()
            .zip(&p_lin)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_diff < 1e-10,
            "depth={depth}: max_abs_diff(PD, Linear) = {max_diff} >= 1e-10"
        );
    }

    // 2. Imported LightGBM .txt with FLAG_ZERO_AS_MISSING (`decision_type=6`).
    let lgb_zero_txt = "\
tree
version=v4
num_class=1
num_tree_per_iteration=1
label_index=0
max_feature_idx=2
objective=regression
feature_names=f0 f1 f2
feature_infos=none none none

Tree=0
num_leaves=3
num_cat=0
split_feature=0 1
split_gain=10.0 5.0
threshold=-5.0 2.0
decision_type=6 2
left_child=-1 -2
right_child=1 -3
leaf_value=-10.0 3.0 15.0
leaf_weight=20.0 30.0 50.0
leaf_count=20 30 50
internal_value=1.0 9.0
internal_weight=100.0 80.0
internal_count=100 80
shrinkage=1

end of trees
";
    let lgb_zero = TreeEnsemble::from_lightgbm_text(lgb_zero_txt).expect("lgb zero");
    assert!(lgb_zero.has_extended_routing());
    let lgb_lin = TreeShapExplainer::from_ensemble(&lgb_zero).expect("lgb lin");
    let lgb_pd = TreeShapExplainer::new(
        &lgb_zero,
        TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::PathDependent),
    )
    .expect("lgb pd");
    for row in [
        [0.0_f64, 1.0, 0.0],  // 0.0 treated as missing -> default_left -> -10.0!
        [-0.0, 1.0, 0.0],     // -0.0 treated as missing -> -10.0!
        [1e-36, 1.0, 0.0],    // |x| <= 1e-35f -> -10.0!
        [f64::NAN, 1.0, 0.0], // NaN -> -10.0!
        [-5.0, 1.0, 0.0],     // <= -5.0 -> -10.0!
        [1.0, 2.0, 0.0],      // right at f0, <= 2.0 at f1 -> 3.0!
        [1.0, 2.5, 0.0],      // right at f0, > 2.0 at f1 -> 15.0!
    ] {
        let raw = lgb_zero.predict_row_raw_f64(&row).expect("raw");
        let a = lgb_lin.explain_row_f64(&row).expect("lin");
        let b = lgb_pd.explain_row_f64(&row).expect("pd");
        assert!(
            (a.iter().sum::<f64>() - raw).abs() < 1e-12,
            "LGB ZERO_AS_MISSING Efficiency row={row:?}"
        );
        for (&x, &y) in a.iter().zip(&b) {
            assert!((x - y).abs() < 1e-12);
        }
    }

    // 3. Exported/Imported XGBoost .json (stats == None, FLAG_STRICT_LT + FLAG_CAT_RIGHT_BITSET).
    let mut rng = Xoshiro256PlusPlus::from_seed(7189);
    let native_trees = vec![
        build_random_tree(&mut rng, 4, &[0, 1, 2], &[2], 3, false, true),
        build_random_tree(&mut rng, 4, &[0, 1, 2], &[2], 3, false, true),
    ];
    let native_ens =
        TreeEnsemble::try_new(4, vec![0.25], PostTransform::Identity, native_trees).expect("ens");
    let xgb_json = native_ens.to_xgboost_json().expect("to_xgboost_json");
    let xgb_ens = TreeEnsemble::from_xgboost_json(&xgb_json).expect("from_xgboost_json");
    assert!(xgb_ens.has_extended_routing());
    assert!(
        xgb_ens
            .flat_trees()
            .unwrap()
            .iter()
            .all(|t| t.stats().is_none())
    );
    assert!(TreeShapExplainer::from_ensemble(&xgb_ens).is_err());

    // Build background covering numerical + categorical codes (0..4) + OOB (99) + NaN.
    let bg_xgb = [
        -1.5_f64,
        -1.0,
        0.0,
        0.0, //
        -0.2,
        0.5,
        1.0,
        0.0, //
        0.4,
        -0.3,
        2.0,
        0.0, //
        1.2,
        1.5,
        3.0,
        0.0, //
        0.0,
        0.0,
        99.0,
        0.0, // OOB non-NaN category -> routes LEFT under CAT_RIGHT_BITSET!
        f64::NAN,
        0.2,
        f64::NAN,
        0.0,
    ];
    let bg_view = RowMajorView::try_new(&bg_xgb, 6, 4).expect("bg xgb");

    let xgb_lin = TreeShapExplainer::from_background_cover(
        &xgb_ens,
        bg_view.into(),
        TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::Linear),
        &pool,
    )
    .expect("xgb bg cover lin");
    let xgb_pd = TreeShapExplainer::from_background_cover(
        &xgb_ens,
        bg_view.into(),
        TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::PathDependent),
        &pool,
    )
    .expect("xgb bg cover pd");
    let xgb_int = InterventionalTreeShapExplainer::new(
        &xgb_ens,
        bg_view.into(),
        ParallelismConfig {
            num_threads: Some(2),
            ..ParallelismConfig::default()
        },
    )
    .expect("xgb int");

    // Extract an exact split threshold from xgb_ens to test `<` vs `<=` boundary precision!
    let boundary_thresh = xgb_ens.flat_trees().unwrap()[0]
        .nodes()
        .iter()
        .find(|n| !n.is_leaf() && !n.is_categorical())
        .map(|n| n.threshold())
        .unwrap_or(0.0);

    for row in [
        [boundary_thresh, boundary_thresh, 0.0, 5.0],
        [boundary_thresh, boundary_thresh, 99.0, 5.0],
        [boundary_thresh, boundary_thresh, -2.0, 5.0],
        [f64::NAN, 0.1, f64::NAN, 5.0],
    ] {
        let raw = xgb_ens.predict_row_raw_f64(&row).expect("xgb raw");
        let a = xgb_lin.explain_row_f64(&row).expect("xgb lin");
        let b = xgb_pd.explain_row_f64(&row).expect("xgb pd");
        let mut c = [0.0_f64; 5];
        xgb_int.explain_row_f64_into(&row, &mut c).expect("xgb int");

        assert!(
            (a.iter().sum::<f64>() - raw).abs() < 1e-11,
            "XGB bg-cover Linear Efficiency"
        );
        assert!(
            (b.iter().sum::<f64>() - raw).abs() < 1e-11,
            "XGB bg-cover PD Efficiency"
        );
        assert!(
            (c.iter().sum::<f64>() - raw).abs() < 1e-11,
            "XGB Interventional Efficiency"
        );
        for (&x, &y) in a.iter().zip(&b) {
            assert!((x - y).abs() < 1e-11);
        }
        assert_eq!(a[3].to_bits(), 0);
        assert_eq!(b[3].to_bits(), 0);
        assert_eq!(c[3].to_bits(), 0);
    }
}

// ---------------------------------------------------------------------------
// M7-T19: Zero Per-Row Heap Allocations & 0-ULP 1T == NT Determinism
// ---------------------------------------------------------------------------

fn m7_t19_zero_alloc_and_zero_ulp_determinism() {
    let mut rng = Xoshiro256PlusPlus::from_seed(719);
    let n_rows = 1_000usize;
    let p = 10usize;
    let num_outputs = 2usize;
    let active: Vec<u32> = (0..9).collect();
    let trees: Vec<FlatTree> = (0..12)
        .map(|_| build_random_tree(&mut rng, p, &active, &[3], 6, true, true))
        .collect();
    let ens =
        TreeEnsemble::try_new(p, vec![0.2, -0.3], PostTransform::Identity, trees).expect("ens");

    // Prepare 1,000 rows in RowMajor f64, RowMajor f32, ColMajor f64, ColMajor f32, Csr f64, Csr f32.
    let mut rm_f64 = vec![0.0_f64; n_rows * p];
    let mut rm_f32 = vec![0.0_f32; n_rows * p];
    for r in 0..n_rows {
        for c in 0..p {
            let val = if c == 3 {
                (r % 4) as f32
            } else if (r + c) % 5 == 0 {
                0.0_f32
            } else {
                ((rng.next_f64() * 4.0) - 2.0) as f32
            };
            rm_f32[r * p + c] = val;
            rm_f64[r * p + c] = f64::from(val);
        }
    }
    let mut cm_f64 = vec![0.0_f64; n_rows * p];
    let mut cm_f32 = vec![0.0_f32; n_rows * p];
    for r in 0..n_rows {
        for c in 0..p {
            cm_f64[c * n_rows + r] = rm_f64[r * p + c];
            cm_f32[c * n_rows + r] = rm_f32[r * p + c];
        }
    }
    let mut indptr = Vec::with_capacity(n_rows + 1);
    let mut indices = Vec::new();
    let mut csr_vals_f64 = Vec::new();
    let mut csr_vals_f32 = Vec::new();
    indptr.push(0usize);
    for r in 0..n_rows {
        for c in 0..p {
            let v = rm_f32[r * p + c];
            if v != 0.0 {
                indices.push(c as u32);
                csr_vals_f32.push(v);
                csr_vals_f64.push(f64::from(v));
            }
        }
        indptr.push(indices.len());
    }

    let rm_f64_view = RowMajorView::try_new(&rm_f64, n_rows, p).expect("rm64");
    let rm_f32_view = RowMajorView::try_new(&rm_f32, n_rows, p).expect("rm32");
    let cm_f64_view = ColMajorView::try_new(&cm_f64, n_rows, p).expect("cm64");
    let cm_f32_view = ColMajorView::try_new(&cm_f32, n_rows, p).expect("cm32");
    let csr_f64_view =
        CsrView::try_new(n_rows, p, &indptr, &indices, &csr_vals_f64).expect("csr64");
    let csr_f32_view =
        CsrView::try_new(n_rows, p, &indptr, &indices, &csr_vals_f32).expect("csr32");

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
    let bg_view = rm_f64_view.slice_rows(0..8).expect("bg slice");
    let int_exp = InterventionalTreeShapExplainer::new(
        &ens,
        bg_view.into(),
        ParallelismConfig {
            num_threads: Some(4),
            ..ParallelismConfig::default()
        },
    )
    .expect("int");

    let pool4 = ThreadPool::new(4).expect("p4");

    // Warm up 4-thread pool TLS before enabling global allocation tracking
    // (defer constructing pool1/pool2/pool8 until after the zero-alloc gate so no
    // unrelated OS worker threads are booting during global CountingAllocator tracking).
    pool4.broadcast(|_, _| {});

    let out_len = ShapOutputLayout {
        n_rows,
        n_features: p,
    }
    .checked_multi_output_buffer_len(num_outputs)
    .expect("out len");

    let mut out_lin = vec![0.0_f64; out_len];
    let mut out_pd = vec![0.0_f64; out_len];
    let mut out_int = vec![0.0_f64; out_len];
    let mut single_buf = vec![0.0_f64; num_outputs * (p + 1)];

    let mut ws_lin = lin.allocate_workspace(8).expect("ws lin");
    assert_eq!(ws_lin.max_threads(), 8);
    assert_eq!(lin.n_features(), p);
    assert_eq!(lin.num_outputs(), num_outputs);
    assert_eq!(lin.config().algorithm, TreeShapAlgorithm::Linear);
    let mut ws_pd = pd.allocate_workspace(8).expect("ws pd");
    let mut ws_int = int_exp.allocate_workspace(8).expect("ws int");

    // --- ZERO-ALLOCATION GATE (CountingAllocator across 1,000 rows on 4 threads) ---
    ALLOC_CALLS.store(0, Ordering::SeqCst);
    REALLOC_CALLS.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);

    lin.explain_block_with_workspace_into(rm_f64_view.into(), &mut out_lin, &mut ws_lin, &pool4)
        .expect("lin rm64");
    lin.explain_block_with_workspace_into(cm_f32_view.into(), &mut out_lin, &mut ws_lin, &pool4)
        .expect("lin cm32");
    lin.explain_block_with_workspace_into(csr_f64_view.into(), &mut out_lin, &mut ws_lin, &pool4)
        .expect("lin csr64");
    pd.explain_block_with_workspace_into(rm_f64_view.into(), &mut out_pd, &mut ws_pd, &pool4)
        .expect("pd rm64");
    int_exp
        .explain_block_with_workspace_into(rm_f64_view.into(), &mut out_int, &mut ws_int, &pool4)
        .expect("int rm64");

    // Also verify single-row `*_into` performs zero heap allocations!
    lin.explain_row_f64_into(&rm_f64[..p], &mut single_buf)
        .expect("single lin");
    lin.explain_row_f32_into(&rm_f32[..p], &mut single_buf)
        .expect("single lin f32");
    pd.explain_row_f64_into(&rm_f64[..p], &mut single_buf)
        .expect("single pd");
    int_exp
        .explain_row_f64_into(&rm_f64[..p], &mut single_buf)
        .expect("single int");

    TRACKING.store(false, Ordering::SeqCst);
    let allocs = ALLOC_CALLS.load(Ordering::SeqCst);
    let reallocs = REALLOC_CALLS.load(Ordering::SeqCst);
    assert_eq!(
        (allocs, reallocs),
        (0, 0),
        "M7-T19 ZERO-ALLOC VIOLATION: allocs={allocs}, reallocs={reallocs}"
    );

    // --- 0-ULP DETERMINISM GATE: single_row == 1T == 2T == 4T == 8T across all 6 view layouts ---
    let pool1 = ThreadPool::new(1).expect("p1");
    let pool2 = ThreadPool::new(2).expect("p2");
    let pool8 = ThreadPool::new(8).expect("p8");
    let all_views: [(&str, RowBlockView<'_>); 6] = [
        ("RowMajorF64", rm_f64_view.into()),
        ("RowMajorF32", rm_f32_view.into()),
        ("ColMajorF64", cm_f64_view.into()),
        ("ColMajorF32", cm_f32_view.into()),
        ("CsrF64", csr_f64_view.into()),
        ("CsrF32", csr_f32_view.into()),
    ];

    let mut cmp_buf = vec![0.0_f64; out_len];

    // Linear 0-ULP check
    lin.explain_block_with_workspace_into(rm_f64_view.into(), &mut out_lin, &mut ws_lin, &pool1)
        .expect("lin 1T");
    for (vname, view) in all_views {
        for (pname, pool) in [("1T", &pool1), ("2T", &pool2), ("8T", &pool8)] {
            lin.explain_block_with_workspace_into(view, &mut cmp_buf, &mut ws_lin, pool)
                .expect("lin cmp");
            for (i, (&a, &b)) in out_lin.iter().zip(&cmp_buf).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "Linear {vname} {pname} mismatch at {i}"
                );
            }
        }
    }
    for r in [0usize, 17, 500, 999] {
        lin.explain_row_f64_into(&rm_f64[r * p..(r + 1) * p], &mut single_buf)
            .expect("single lin");
        let row_stride = num_outputs * (p + 1);
        for (i, (&a, &b)) in single_buf
            .iter()
            .zip(&out_lin[r * row_stride..(r + 1) * row_stride])
            .enumerate()
        {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "Linear single vs batch row {r}[{i}]"
            );
        }
    }

    // PathDependent 0-ULP check
    pd.explain_block_with_workspace_into(rm_f64_view.into(), &mut out_pd, &mut ws_pd, &pool1)
        .expect("pd 1T");
    for (vname, view) in all_views {
        for (pname, pool) in [("2T", &pool2), ("8T", &pool8)] {
            pd.explain_block_with_workspace_into(view, &mut cmp_buf, &mut ws_pd, pool)
                .expect("pd cmp");
            for (i, (&a, &b)) in out_pd.iter().zip(&cmp_buf).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "PD {vname} {pname} mismatch at {i}"
                );
            }
        }
    }
    for r in [0usize, 33, 999] {
        pd.explain_row_f32_into(&rm_f32[r * p..(r + 1) * p], &mut single_buf)
            .expect("single pd f32");
        let row_stride = num_outputs * (p + 1);
        for (i, (&a, &b)) in single_buf
            .iter()
            .zip(&out_pd[r * row_stride..(r + 1) * row_stride])
            .enumerate()
        {
            assert_eq!(a.to_bits(), b.to_bits(), "PD single vs batch row {r}[{i}]");
        }
    }

    // Interventional 0-ULP check (use 128-row slice for quick 6-layout x multi-thread sweep)
    let sub_n = 128usize;
    let sub_len = sub_n * num_outputs * (p + 1);
    let mut sub_ref = vec![0.0_f64; sub_len];
    let mut sub_cmp = vec![0.0_f64; sub_len];
    let sub_views: [(&str, RowBlockView<'_>); 6] = [
        (
            "RowMajorF64",
            rm_f64_view.slice_rows(0..sub_n).expect("s").into(),
        ),
        (
            "RowMajorF32",
            rm_f32_view.slice_rows(0..sub_n).expect("s").into(),
        ),
        (
            "ColMajorF64",
            cm_f64_view.slice_rows(0..sub_n).expect("s").into(),
        ),
        (
            "ColMajorF32",
            cm_f32_view.slice_rows(0..sub_n).expect("s").into(),
        ),
        (
            "CsrF64",
            csr_f64_view.slice_rows(0..sub_n).expect("s").into(),
        ),
        (
            "CsrF32",
            csr_f32_view.slice_rows(0..sub_n).expect("s").into(),
        ),
    ];
    int_exp
        .explain_block_with_workspace_into(sub_views[0].1, &mut sub_ref, &mut ws_int, &pool1)
        .expect("int 1T");
    for (vname, view) in sub_views {
        for (pname, pool) in [("2T", &pool2), ("8T", &pool8)] {
            int_exp
                .explain_block_with_workspace_into(view, &mut sub_cmp, &mut ws_int, pool)
                .expect("int cmp");
            for (i, (&a, &b)) in sub_ref.iter().zip(&sub_cmp).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "Int {vname} {pname} mismatch at {i}"
                );
            }
        }
    }
    int_exp
        .explain_row_f32_into(&rm_f32[..p], &mut single_buf)
        .expect("single int f32");
    for (i, (&a, &b)) in single_buf
        .iter()
        .zip(&sub_ref[..single_buf.len()])
        .enumerate()
    {
        assert_eq!(a.to_bits(), b.to_bits(), "Int single vs batch row 0[{i}]");
    }

    // Interactions 0-ULP 1T == 4T check across RowMajor, ColMajor, and Csr!
    let inter_n = 32usize;
    let inter_len = ShapInteractionLayout {
        n_rows: inter_n,
        n_features: p,
        num_outputs,
    }
    .checked_buffer_len()
    .expect("inter len");
    let mut inter_1t = vec![0.0_f64; inter_len];
    let mut inter_4t = vec![0.0_f64; inter_len];
    let inter_rm = rm_f64_view.slice_rows(0..inter_n).expect("irm");
    let inter_cm = cm_f32_view.slice_rows(0..inter_n).expect("icm");
    let inter_csr = csr_f64_view.slice_rows(0..inter_n).expect("icsr");
    lin.explain_interactions_block_into(inter_rm.into(), &mut inter_1t, &pool1)
        .expect("inter 1T");
    for view in [inter_rm.into(), inter_cm.into(), inter_csr.into()] {
        lin.explain_interactions_block_into(view, &mut inter_4t, &pool4)
            .expect("inter 4T");
        for (i, (&a, &b)) in inter_1t.iter().zip(&inter_4t).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "Interaction 1T vs 4T mismatch at {i}"
            );
        }
    }
    let inter_alloc = lin
        .explain_interactions_block(inter_rm.into())
        .expect("inter block");
    assert_eq!(inter_alloc.len(), inter_1t.len());
    for (i, (&a, &b)) in inter_1t.iter().zip(&inter_alloc).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "Interaction alloc mismatch at {i}"
        );
    }

    // Exercise non-zero-offset strided ColMajorView and sliced CsrView across all explainers,
    // plus parallel `from_background_cover` (n_rows * n_trees = 12,000 >= 4096) 1T == 4T parity,
    // plus convenience wrappers (`explain_row_f32`, `explain_row_major_f32`, `explain_block_into`).
    let slice_range = 17..85usize;
    let sliced_rm = rm_f32_view.slice_rows(slice_range.clone()).expect("srm");
    let sliced_cm = cm_f32_view.slice_rows(slice_range.clone()).expect("scm");
    let sliced_csr = csr_f32_view.slice_rows(slice_range.clone()).expect("scsr");
    assert!(sliced_cm.contiguous_data().is_none()); // proves strided ColMajor path!

    let rm_conv = lin.explain_row_major_f32(sliced_rm).expect("rm_conv");
    let mut cm_out = vec![0.0_f64; rm_conv.len()];
    let mut csr_out = vec![0.0_f64; rm_conv.len()];
    lin.explain_block_into(sliced_cm.into(), &mut cm_out, &pool4)
        .expect("strided cm");
    lin.explain_block_into(sliced_csr.into(), &mut csr_out, &pool4)
        .expect("sliced csr");
    for i in 0..rm_conv.len() {
        assert_eq!(rm_conv[i].to_bits(), cm_out[i].to_bits());
        assert_eq!(rm_conv[i].to_bits(), csr_out[i].to_bits());
    }
    let single_f32 = lin
        .explain_row_f32(&rm_f32[17 * p..18 * p])
        .expect("row f32");
    for (i, (&a, &b)) in single_f32
        .iter()
        .zip(&rm_conv[..single_f32.len()])
        .enumerate()
    {
        assert_eq!(a.to_bits(), b.to_bits(), "row f32 mismatch at {i}");
    }

    // Parallel `from_background_cover` 1T == 4T and across RowMajor / ColMajor / Csr.
    let bg_cov_1t = TreeShapExplainer::from_background_cover(
        &ens,
        rm_f64_view.into(),
        TreeShapConfig::default(),
        &pool1,
    )
    .expect("bg_cov 1T");
    let bg_cov_4t = TreeShapExplainer::from_background_cover(
        &ens,
        cm_f32_view.into(),
        TreeShapConfig::default(),
        &pool4,
    )
    .expect("bg_cov 4T");
    let bg_cov_csr = TreeShapExplainer::from_background_cover(
        &ens,
        csr_f64_view.into(),
        TreeShapConfig::default(),
        &pool4,
    )
    .expect("bg_cov csr");
    for k in 0..num_outputs {
        assert_eq!(
            bg_cov_1t.expected_values()[k].to_bits(),
            bg_cov_4t.expected_values()[k].to_bits()
        );
        assert_eq!(
            bg_cov_1t.expected_values()[k].to_bits(),
            bg_cov_csr.expected_values()[k].to_bits()
        );
    }

    // Interventional background materialization parity across RowMajor, strided ColMajor, sliced Csr.
    let par2 = ParallelismConfig {
        num_threads: Some(2),
        ..ParallelismConfig::default()
    };
    let int_rm = InterventionalTreeShapExplainer::new(&ens, sliced_rm.into(), par2).expect("irm");
    let int_cm = InterventionalTreeShapExplainer::new(&ens, sliced_cm.into(), par2).expect("icm");
    let int_csr =
        InterventionalTreeShapExplainer::new(&ens, sliced_csr.into(), par2).expect("icsr");
    for k in 0..num_outputs {
        assert_eq!(
            int_rm.expected_values()[k].to_bits(),
            int_cm.expected_values()[k].to_bits()
        );
        assert_eq!(
            int_rm.expected_values()[k].to_bits(),
            int_csr.expected_values()[k].to_bits()
        );
    }
    let mut int_b_out = vec![0.0_f64; rm_conv.len()];
    int_rm
        .explain_block_into(sliced_cm.into(), &mut int_b_out, &pool4)
        .expect("int block into");
    let int_b_alloc = int_csr.explain_block(sliced_csr.into()).expect("int block");
    for (i, (&a, &b)) in int_b_out.iter().zip(&int_b_alloc).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "Int materialized bg parity at {i}"
        );
    }
}

/// Spec-6B-5 fused `validate_block_no_inf` adversarial matrix:
/// - All 6 `RowBlockView` variants (`RowMajorF32/F64`, contiguous & strided `ColMajorF32/F64`,
///   normal & sliced `CsrF32/F64`)
/// - `±Inf` in dummy unused columns and on empty ensembles (`num_trees() == 0`)
/// - Multiple `±Inf` cells (`1T == 2T == 8T` lexicographically earliest `(row, col)` parity)
/// - `1T` `±Inf` leaves caller output buffer completely untouched
/// - Mixed row-5 fractional categorical error + row-50 `±Inf`: `InvalidFloat` at row 50 wins
///   deterministically across `1T == 2T == 8T` and `ShapWorkspace` recovers cleanly with `0`-ULP
///   accuracy on the next valid call.
fn wp6b5_fused_inf_validation_and_mixed_error_precedence_matrix() {
    let pool1 = ThreadPool::new(1).expect("p1");
    let pool2 = ThreadPool::new(2).expect("p2");
    let pool8 = ThreadPool::new(8).expect("p8");
    let pools = [&pool1, &pool2, &pool8];

    // 1. Empty ensemble (`num_trees() == 0`) must still reject `±Inf` across all explainers.
    {
        let p = 6usize;
        let n_rows = 32usize;
        let empty = TreeEnsemble::try_new(p, vec![1.5], PostTransform::Identity, Vec::new())
            .expect("empty");
        let bg_data = vec![0.0_f64; 4 * p];
        let bg_view = RowMajorView::try_new(&bg_data, 4, p).expect("bg");
        let lin = TreeShapExplainer::new(
            &empty,
            TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::Linear),
        )
        .expect("empty lin");
        let pd = TreeShapExplainer::new(
            &empty,
            TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::PathDependent),
        )
        .expect("empty pd");
        let int_exp = InterventionalTreeShapExplainer::new(
            &empty,
            bg_view.into(),
            ParallelismConfig {
                num_threads: Some(1),
                ..ParallelismConfig::default()
            },
        )
        .expect("empty int");

        let mut x = vec![1.0_f64; n_rows * p];
        x[19 * p + 4] = f64::NEG_INFINITY;
        x[7 * p + 5] = f64::INFINITY;
        let view = RowMajorView::try_new(&x, n_rows, p).expect("view");
        let sentinel = 12345.6789_f64;
        let mut out_main = vec![sentinel; n_rows * (p + 1)];
        let mut out_inter = vec![sentinel; n_rows * (p * p + 1)];

        let mut ws_lin = lin.allocate_workspace(8).expect("ws lin");
        let mut ws_pd = pd.allocate_workspace(8).expect("ws pd");
        let mut ws_int = int_exp.allocate_workspace(8).expect("ws int");
        let mut ws_inter = lin.allocate_interaction_workspace(8).expect("ws inter");

        for &pool in &pools {
            let err_l = lin
                .explain_block_with_workspace_into(view.into(), &mut out_main, &mut ws_lin, pool)
                .unwrap_err();
            assert!(
                matches!(
                    err_l,
                    ArborError::InvalidFloat { index, value, .. }
                        if index == 7 * p + 5 && value == f64::INFINITY
                ),
                "empty lin err={err_l:?}"
            );
            let err_p = pd
                .explain_block_with_workspace_into(view.into(), &mut out_main, &mut ws_pd, pool)
                .unwrap_err();
            assert!(matches!(
                err_p,
                ArborError::InvalidFloat { index, .. } if index == 7 * p + 5
            ));
            let err_i = int_exp
                .explain_block_with_workspace_into(view.into(), &mut out_main, &mut ws_int, pool)
                .unwrap_err();
            assert!(matches!(
                err_i,
                ArborError::InvalidFloat { index, .. } if index == 7 * p + 5
            ));
            let err_ix = lin
                .explain_interactions_block_with_workspace_into(
                    view.into(),
                    &mut out_inter,
                    &mut ws_inter,
                    pool,
                )
                .unwrap_err();
            assert!(matches!(
                err_ix,
                ArborError::InvalidFloat { index, .. } if index == 7 * p + 5
            ));
        }
        // On 1T (all empty-ensemble calls run active_threads==1), `out` must stay untouched!
        assert!(out_main.iter().all(|&v| v.to_bits() == sentinel.to_bits()));
        assert!(out_inter.iter().all(|&v| v.to_bits() == sentinel.to_bits()));
    }

    // 2. Non-empty ensemble with a categorical split on feature 0, numerical split on feature 1,
    //    and DUMMY unused features 2..7 (`p = 8`).
    let p = 8usize;
    let mut rng = Xoshiro256PlusPlus::from_seed(0x6B50_1234);
    let trees: Vec<FlatTree> = (0..16)
        .map(|_| build_random_tree(&mut rng, p, &[0, 1], &[0], 4, true, true))
        .collect();
    let ens = TreeEnsemble::try_new(p, vec![0.25], PostTransform::Identity, trees).expect("ens");
    let mut bg_rm = vec![0.0_f64; 16 * p];
    for r in 0..16 {
        bg_rm[r * p] = (r % 4) as f64;
        bg_rm[r * p + 1] = (r as f64 - 8.0) * 0.25;
        for c in 2..p {
            bg_rm[r * p + c] = (c as f64) * 0.1;
        }
    }
    let bg_view = RowMajorView::try_new(&bg_rm, 16, p).expect("bg");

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
    let int_exp = InterventionalTreeShapExplainer::new(
        &ens,
        bg_view.into(),
        ParallelismConfig {
            num_threads: Some(2),
            ..ParallelismConfig::default()
        },
    )
    .expect("int");

    let mut ws_lin = lin.allocate_workspace(8).expect("ws lin");
    let mut ws_pd = pd.allocate_workspace(8).expect("ws pd");
    let mut ws_int = int_exp.allocate_workspace(8).expect("ws int");
    let mut ws_inter = lin.allocate_interaction_workspace(8).expect("ws inter");

    let n_rows = 80usize;
    let mut valid_f64 = vec![0.0_f64; n_rows * p];
    for r in 0..n_rows {
        valid_f64[r * p] = (r % 4) as f64;
        valid_f64[r * p + 1] = ((r as f64) - 40.0) * 0.05;
        for c in 2..p {
            valid_f64[r * p + c] = ((r + c) % 7) as f64 * 0.25;
        }
    }
    let valid_view = RowMajorView::try_new(&valid_f64, n_rows, p).expect("valid view");
    let mut ref_lin = vec![0.0_f64; n_rows * (p + 1)];
    let mut ref_pd = vec![0.0_f64; n_rows * (p + 1)];
    let mut ref_int = vec![0.0_f64; n_rows * (p + 1)];
    let mut ref_inter = vec![0.0_f64; n_rows * (p * p + 1)];
    lin.explain_block_into(valid_view.into(), &mut ref_lin, &pool1)
        .expect("ref lin");
    pd.explain_block_into(valid_view.into(), &mut ref_pd, &pool1)
        .expect("ref pd");
    int_exp
        .explain_block_into(valid_view.into(), &mut ref_int, &pool1)
        .expect("ref int");
    lin.explain_interactions_block_into(valid_view.into(), &mut ref_inter, &pool1)
        .expect("ref inter");

    // Helper to build all 6 RowBlockView layouts (plus strided ColMajor & sliced Csr) from an f64 matrix
    // and assert every explainer rejects with `InvalidFloat { index == expected_idx, value == expected_val }`
    // across 1T, 2T, and 8T.
    let assert_all_views_and_modes_err =
        |mat_f64: &[f64],
         expected_idx: usize,
         expected_val: f64,
         ws_lin: &mut arborsum_shap::ShapWorkspace,
         ws_pd: &mut arborsum_shap::ShapWorkspace,
         ws_int: &mut arborsum_shap::ShapWorkspace,
         ws_inter: &mut arborsum_shap::ShapWorkspace| {
            let mat_f32: Vec<f32> = mat_f64.iter().map(|&v| v as f32).collect();
            let rm64 = RowMajorView::try_new(mat_f64, n_rows, p).expect("rm64");
            let rm32 = RowMajorView::try_new(&mat_f32, n_rows, p).expect("rm32");

            // Contiguous ColMajor
            let mut cm64_buf = vec![0.0_f64; n_rows * p];
            let mut cm32_buf = vec![0.0_f32; n_rows * p];
            for r in 0..n_rows {
                for c in 0..p {
                    cm64_buf[c * n_rows + r] = mat_f64[r * p + c];
                    cm32_buf[c * n_rows + r] = mat_f32[r * p + c];
                }
            }
            let cm64_contig = ColMajorView::try_new(&cm64_buf, n_rows, p).expect("cm64c");
            let cm32_contig = ColMajorView::try_new(&cm32_buf, n_rows, p).expect("cm32c");

            // Strided ColMajor with poisoned padding (must NEVER be read!)
            let stride = n_rows + 5;
            let mut cm64_strided_buf = vec![f64::INFINITY; stride * p];
            let mut cm32_strided_buf = vec![f32::NEG_INFINITY; stride * p];
            for r in 0..n_rows {
                for c in 0..p {
                    cm64_strided_buf[c * stride + r] = mat_f64[r * p + c];
                    cm32_strided_buf[c * stride + r] = mat_f32[r * p + c];
                }
            }
            let cm64_strided =
                ColMajorView::try_new_strided(&cm64_strided_buf, n_rows, p, stride).expect("cm64s");
            let cm32_strided =
                ColMajorView::try_new_strided(&cm32_strided_buf, n_rows, p, stride).expect("cm32s");

            // Normal & sliced CSR (prepend 2 poisoned rows and slice them off!)
            let mut indptr = vec![0usize; n_rows + 3];
            let mut idx_vec = Vec::new();
            let mut val64 = Vec::new();
            let mut val32 = Vec::new();
            for _ in 0..2 {
                idx_vec.push(0u32);
                val64.push(f64::NEG_INFINITY);
                val32.push(f32::NEG_INFINITY);
            }
            indptr[1] = 1;
            indptr[2] = 2;
            for r in 0..n_rows {
                for c in 0..p {
                    let v = mat_f64[r * p + c];
                    if v != 0.0 || v.is_nan() {
                        idx_vec.push(c as u32);
                        val64.push(v);
                        val32.push(v as f32);
                    }
                }
                indptr[r + 3] = idx_vec.len();
            }
            let csr64_full =
                CsrView::try_new(n_rows + 2, p, &indptr, &idx_vec, &val64).expect("csr64");
            let csr32_full =
                CsrView::try_new(n_rows + 2, p, &indptr, &idx_vec, &val32).expect("csr32");
            let csr64_sliced = csr64_full.slice_rows(2..n_rows + 2).expect("csr64s");
            let csr32_sliced = csr32_full.slice_rows(2..n_rows + 2).expect("csr32s");

            let views: [RowBlockView<'_>; 8] = [
                rm64.into(),
                rm32.into(),
                cm64_contig.into(),
                cm32_contig.into(),
                cm64_strided.into(),
                cm32_strided.into(),
                csr64_sliced.into(),
                csr32_sliced.into(),
            ];

            let sentinel = -9876.54321_f64;
            let mut out_main = vec![sentinel; n_rows * (p + 1)];
            let mut out_inter = vec![sentinel; n_rows * (p * p + 1)];

            for (v_idx, &view) in views.iter().enumerate() {
                // Sequential interaction paths (`seq` & `seq_with_workspace`) must reject and leave out untouched!
                out_inter.fill(sentinel);
                let e_seq = lin
                    .explain_interactions_block_seq_into(view, &mut out_inter)
                    .unwrap_err();
                assert!(
                    matches!(
                        e_seq,
                        ArborError::InvalidFloat { index, value, .. }
                            if index == expected_idx && value == expected_val
                    ),
                    "view={v_idx} seq err={e_seq:?}"
                );
                assert!(out_inter.iter().all(|&v| v.to_bits() == sentinel.to_bits()));

                let e_seq_ws = lin
                    .explain_interactions_block_seq_with_workspace_into(
                        view,
                        &mut out_inter,
                        ws_inter,
                    )
                    .unwrap_err();
                assert!(
                    matches!(
                        e_seq_ws,
                        ArborError::InvalidFloat { index, value, .. }
                            if index == expected_idx && value == expected_val
                    ),
                    "view={v_idx} seq_ws err={e_seq_ws:?}"
                );
                assert!(out_inter.iter().all(|&v| v.to_bits() == sentinel.to_bits()));

                for (p_idx, &pool) in pools.iter().enumerate() {
                    out_main.fill(sentinel);
                    let e_l = lin
                        .explain_block_with_workspace_into(view, &mut out_main, ws_lin, pool)
                        .unwrap_err();
                    assert!(
                        matches!(
                            e_l,
                            ArborError::InvalidFloat { index, value, .. }
                                if index == expected_idx && value == expected_val
                        ),
                        "view={v_idx} pool={p_idx} lin err={e_l:?}"
                    );
                    if p_idx == 0 {
                        assert!(
                            out_main.iter().all(|&v| v.to_bits() == sentinel.to_bits()),
                            "1T lin must leave out untouched on ±Inf"
                        );
                    }

                    out_main.fill(sentinel);
                    let e_p = pd
                        .explain_block_with_workspace_into(view, &mut out_main, ws_pd, pool)
                        .unwrap_err();
                    assert!(
                        matches!(
                            e_p,
                            ArborError::InvalidFloat { index, value, .. }
                                if index == expected_idx && value == expected_val
                        ),
                        "view={v_idx} pool={p_idx} pd err={e_p:?}"
                    );
                    if p_idx == 0 {
                        assert!(
                            out_main.iter().all(|&v| v.to_bits() == sentinel.to_bits()),
                            "1T pd must leave out untouched on ±Inf"
                        );
                    }

                    out_main.fill(sentinel);
                    let e_i = int_exp
                        .explain_block_with_workspace_into(view, &mut out_main, ws_int, pool)
                        .unwrap_err();
                    assert!(
                        matches!(
                            e_i,
                            ArborError::InvalidFloat { index, value, .. }
                                if index == expected_idx && value == expected_val
                        ),
                        "view={v_idx} pool={p_idx} int err={e_i:?}"
                    );
                    if p_idx == 0 {
                        assert!(
                            out_main.iter().all(|&v| v.to_bits() == sentinel.to_bits()),
                            "1T int must leave out untouched on ±Inf"
                        );
                    }

                    out_inter.fill(sentinel);
                    let e_ix = lin
                        .explain_interactions_block_with_workspace_into(
                            view,
                            &mut out_inter,
                            ws_inter,
                            pool,
                        )
                        .unwrap_err();
                    assert!(
                        matches!(
                            e_ix,
                            ArborError::InvalidFloat { index, value, .. }
                                if index == expected_idx && value == expected_val
                        ),
                        "view={v_idx} pool={p_idx} inter_ws err={e_ix:?}"
                    );
                    if p_idx == 0 {
                        assert!(
                            out_inter.iter().all(|&v| v.to_bits() == sentinel.to_bits()),
                            "1T inter_ws must leave out untouched on ±Inf"
                        );
                    }

                    let e_ix_plain = lin
                        .explain_interactions_block_into(view, &mut out_inter, pool)
                        .unwrap_err();
                    assert!(
                        matches!(
                            e_ix_plain,
                            ArborError::InvalidFloat { index, value, .. }
                                if index == expected_idx && value == expected_val
                        ),
                        "view={v_idx} pool={p_idx} inter_plain err={e_ix_plain:?}"
                    );
                }
            }
        };

    // Case A: Multiple ±Inf cells in DUMMY unused columns (`col 6` and `col 4` at row 12,
    // `col 7` and `col 3` at row 41) -> earliest `(row=12, col=4)` must win across all views & threads!
    {
        let mut mat = valid_f64.clone();
        mat[41 * p + 7] = f64::INFINITY;
        mat[41 * p + 3] = f64::NEG_INFINITY;
        mat[12 * p + 6] = f64::INFINITY;
        mat[12 * p + 4] = f64::NEG_INFINITY;
        assert_all_views_and_modes_err(
            &mat,
            12 * p + 4,
            f64::NEG_INFINITY,
            &mut ws_lin,
            &mut ws_pd,
            &mut ws_int,
            &mut ws_inter,
        );
    }

    // Case B: Mixed row-5 fractional categorical error (`x[5, 0] = 1.5`) + row-50 `±Inf` in dummy
    // column (`x[50, 6] = +Inf`): `InvalidFloat` at `(50, 6)` MUST win deterministically across
    // 1T == 2T == 8T AND all 8 view layouts!
    {
        let mut mat = valid_f64.clone();
        mat[5 * p] = 1.5; // invalid fractional categorical at row 5
        mat[50 * p + 6] = f64::INFINITY; // ±Inf at later row 50 (dummy column!)
        assert_all_views_and_modes_err(
            &mat,
            50 * p + 6,
            f64::INFINITY,
            &mut ws_lin,
            &mut ws_pd,
            &mut ws_int,
            &mut ws_inter,
        );
    }

    // Case C: Workspace recovery check — immediately reuse ALL 4 workspaces on valid data and
    // verify exact 0-ULP bit identity against `ref_*`!
    {
        let mut out_l = vec![0.0_f64; ref_lin.len()];
        let mut out_p = vec![0.0_f64; ref_pd.len()];
        let mut out_i = vec![0.0_f64; ref_int.len()];
        let mut out_ix = vec![0.0_f64; ref_inter.len()];

        lin.explain_block_with_workspace_into(valid_view.into(), &mut out_l, &mut ws_lin, &pool8)
            .expect("recover lin");
        pd.explain_block_with_workspace_into(valid_view.into(), &mut out_p, &mut ws_pd, &pool8)
            .expect("recover pd");
        int_exp
            .explain_block_with_workspace_into(valid_view.into(), &mut out_i, &mut ws_int, &pool8)
            .expect("recover int");
        lin.explain_interactions_block_with_workspace_into(
            valid_view.into(),
            &mut out_ix,
            &mut ws_inter,
            &pool8,
        )
        .expect("recover inter");

        for i in 0..ref_lin.len() {
            assert_eq!(out_l[i].to_bits(), ref_lin[i].to_bits(), "lin recover[{i}]");
            assert_eq!(out_p[i].to_bits(), ref_pd[i].to_bits(), "pd recover[{i}]");
            assert_eq!(out_i[i].to_bits(), ref_int[i].to_bits(), "int recover[{i}]");
        }
        for i in 0..ref_inter.len() {
            assert_eq!(
                out_ix[i].to_bits(),
                ref_inter[i].to_bits(),
                "inter recover[{i}]"
            );
        }
    }
}

/// Single test entry point in this `#[global_allocator]` binary so no concurrent libtest worker
/// thread allocates while `M7-T19` measures exact zero-allocation invariants.
#[test]
fn m7_t11_through_t19_shap_axioms_oracles_and_zero_alloc() {
    m7_t11_validation_and_error_contracts();
    m7_t12_exact_brute_force_coalition_oracles();
    m7_t13_efficiency_axiom();
    m7_t14_dummy_feature_axiom();
    m7_t15_symmetry_axiom();
    m7_t16_additivity_linearity_axiom();
    m7_t17_repeated_feature_extreme_z_torture();
    m7_t18_depth_sweep_and_extended_routing_codecs();
    m7_t19_zero_alloc_and_zero_ulp_determinism();
    wp6b5_fused_inf_validation_and_mixed_error_precedence_matrix();
}
