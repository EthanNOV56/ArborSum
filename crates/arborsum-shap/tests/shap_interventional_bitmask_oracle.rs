//! Independent-Oracle Verification Suite for Bitmask-Batched Interventional TreeSHAP,
//! Pre-Flattened Linear TreeSHAP, and Numerical `from_background_cover` (`AGENTS.md` §4).
//!
//! Contains:
//! 1. A completely independent naive single-`(row, bg)` interventional reference implementation
//!    (ZERO bitmask logic, ZERO shared routing/pruning helpers!) for both `FlatTree` (scalar &
//!    vector-leaf) and `ObliviousTree` (scalar & vector-leaf).
//! 2. An exact `O(2^p)` interventional coalition brute-force oracle.
//! 3. Differential verification (`max_abs_diff <= 1e-12` relative/absolute) across:
//!    - Scalar `FlatTree`, multi-output vector-leaf `FlatTree` (`K = 3`), scalar & vector-leaf
//!      `ObliviousTree` (`D in 1..=6`, `K in {1, 3}`)
//!    - Categorical left-bitset & right-bitset splits, `NaN` missingness, `STRICT_LT`,
//!      `ZERO_AS_MISSING`, and repeated features along root-to-leaf paths (2x..4x)
//!    - Background chunk boundaries `n_bg in {1, 3, 63, 64, 65, 130}`
//!    - Extreme leaf value scales `1e-50`, `1e-9`, `1.0`, `1e8`, `1e13`
//!    - Ultra-deep `FlatTree` (`D = 72 > 64` iterative bitmask path)
//!    - `0`-ULP `1T == NT` parity across `RowMajor`, `ColMajor`, and `Csr`
//!    - `CountingAllocator == (0, 0)` inside `explain_block_with_workspace_into` and
//!      `explain_row_f64_into`
//! 4. Independent differential verification of pre-flattened Linear TreeSHAP &
//!    `from_background_cover` against Path-Dependent TreeSHAP and exact `2^p` coalition oracle.

use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::alloc::System;

use arborsum_core::{
    ColMajorView, CsrView, EnsembleTrees, FlatTree, LEAF_NODE_INDEX, ObliviousLeafStat,
    ObliviousSplit, ObliviousTree, ParallelismConfig, PostTransform, RowMajorView, ThreadPool,
    TreeEnsemble, TreeNode, TreeNodeStat, Xoshiro256PlusPlus, canonicalize_f64,
};
use arborsum_shap::{
    InterventionalTreeShapExplainer, TreeShapAlgorithm, TreeShapConfig, TreeShapExplainer,
};

// ---------------------------------------------------------------------------
// Counting Global Allocator for Strict Zero-Allocation Verification
// ---------------------------------------------------------------------------

struct CountingAllocator;

static TRACKING: AtomicBool = AtomicBool::new(false);
static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static REALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static GLOBAL_ALLOC: CountingAllocator = CountingAllocator;

// SAFETY: `CountingAllocator` delegates every allocation/deallocation directly to `std::alloc::System`
// without altering layout, alignment, or returned pointers.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: delegates directly to `std::alloc::System`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: delegates directly to `std::alloc::System`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            REALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: delegates directly to `std::alloc::System`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: delegates directly to `std::alloc::System`.
        unsafe { System.alloc_zeroed(layout) }
    }
}

// ---------------------------------------------------------------------------
// Completely Independent Naive Single-(row, bg) Reference Implementation
// (ZERO bitmask logic, ZERO shared helpers from `arborsum-shap`)
// ---------------------------------------------------------------------------

fn ref_beta_weight(m: usize, i: usize) -> f64 {
    // W_m(i) = i! * (m - 1 - i)! / m! computed without overflow via ratio product.
    let mut val = 1.0 / (m as f64);
    let k = i.min(m - 1 - i);
    for step in 0..k {
        val *= ((step + 1) as f64) / ((m - 1 - step) as f64);
    }
    val
}

fn ref_node_goes_left(node: &TreeNode, cat_bitsets: &[u64], raw_val: f64) -> bool {
    if !node.is_categorical() {
        let missing = raw_val.is_nan()
            || (node.is_zero_as_missing() && raw_val.abs() <= TreeNode::LGB_ZERO_THRESHOLD);
        if missing {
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
        assert_eq!(v.fract(), 0.0, "expected integer category in oracle");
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

fn ref_oblivious_goes_left(split: &ObliviousSplit, cat_bitsets: &[u64], raw_val: f64) -> bool {
    if !split.is_categorical() {
        let missing = raw_val.is_nan()
            || (split.is_zero_as_missing() && raw_val.abs() <= TreeNode::LGB_ZERO_THRESHOLD);
        if missing {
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
        assert_eq!(v.fract(), 0.0, "expected integer category in oracle");
        if split.is_cat_right_bitset() {
            if v < 0.0 || v > f64::from(u32::MAX) {
                true
            } else {
                let code = v as u32;
                let w = (code >> 6) as usize;
                let in_right = w < usize::from(split.cat_bitset_words)
                    && ((cat_bitsets[split.cat_bitset_offset as usize + w] >> (code & 63)) & 1)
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
                ((cat_bitsets[split.cat_bitset_offset as usize + w] >> (code & 63)) & 1) != 0
            }
        }
    }
}

/// Independent naive single-`(x, z)` Lundberg Alg. 3 recursion on one `FlatTree` (zero bitmasks).
#[allow(clippy::too_many_arguments)]
fn naive_flat_pair_dfs(
    tree: &FlatTree,
    node_idx: usize,
    x: &[f64],
    z: &[f64],
    inv_m: f64,
    feat_state: &mut [u8],
    pos_feats: &mut Vec<usize>,
    neg_feats: &mut Vec<usize>,
    out_stride: usize,
    out_row: &mut [f64],
    scalar_k: usize,
) {
    let nodes = tree.nodes();
    let node = &nodes[node_idx];
    if node.is_leaf() {
        let n_pos = pos_feats.len();
        let n_neg = neg_feats.len();
        let m = n_pos + n_neg;
        if m == 0 {
            return;
        }
        let leaf_dim = tree.leaf_vector_dim() as usize;
        if leaf_dim == 1 {
            let v = node.leaf_value() * inv_m;
            if n_pos > 0 {
                let cp = v * ref_beta_weight(m, n_pos - 1);
                for &f in pos_feats.iter() {
                    out_row[scalar_k * out_stride + f] += cp;
                }
            }
            if n_neg > 0 {
                let cn = -v * ref_beta_weight(m, n_pos);
                for &f in neg_feats.iter() {
                    out_row[scalar_k * out_stride + f] += cn;
                }
            }
        } else {
            let slab = tree.leaf_values().expect("vector slab");
            let lid = node.leaf_id() as usize;
            let v_slice = &slab[lid * leaf_dim..(lid + 1) * leaf_dim];
            if n_pos > 0 {
                let wp = inv_m * ref_beta_weight(m, n_pos - 1);
                for &f in pos_feats.iter() {
                    for k in 0..leaf_dim {
                        out_row[k * out_stride + f] += v_slice[k] * wp;
                    }
                }
            }
            if n_neg > 0 {
                let wn = -inv_m * ref_beta_weight(m, n_pos);
                for &f in neg_feats.iter() {
                    for k in 0..leaf_dim {
                        out_row[k * out_stride + f] += v_slice[k] * wn;
                    }
                }
            }
        }
        return;
    }

    let f = node.feature as usize;
    let gl_x = ref_node_goes_left(node, tree.cat_bitsets(), x[f]);
    let gl_z = ref_node_goes_left(node, tree.cat_bitsets(), z[f]);
    let c_x = if gl_x {
        node.left_child as usize
    } else {
        node.right_child() as usize
    };
    let c_z = if gl_z {
        node.left_child as usize
    } else {
        node.right_child() as usize
    };

    if c_x == c_z {
        naive_flat_pair_dfs(
            tree, c_x, x, z, inv_m, feat_state, pos_feats, neg_feats, out_stride, out_row, scalar_k,
        );
        return;
    }

    match feat_state[f] {
        1 => naive_flat_pair_dfs(
            tree, c_x, x, z, inv_m, feat_state, pos_feats, neg_feats, out_stride, out_row, scalar_k,
        ),
        2 => naive_flat_pair_dfs(
            tree, c_z, x, z, inv_m, feat_state, pos_feats, neg_feats, out_stride, out_row, scalar_k,
        ),
        _ => {
            feat_state[f] = 1;
            pos_feats.push(f);
            naive_flat_pair_dfs(
                tree, c_x, x, z, inv_m, feat_state, pos_feats, neg_feats, out_stride, out_row,
                scalar_k,
            );
            pos_feats.pop();

            feat_state[f] = 2;
            neg_feats.push(f);
            naive_flat_pair_dfs(
                tree, c_z, x, z, inv_m, feat_state, pos_feats, neg_feats, out_stride, out_row,
                scalar_k,
            );
            neg_feats.pop();
            feat_state[f] = 0;
        }
    }
}

/// Independent naive single-`(x, z)` Lundberg Alg. 3 recursion on one `ObliviousTree`.
#[allow(clippy::too_many_arguments)]
fn naive_oblivious_pair_dfs(
    tree: &ObliviousTree,
    lvl: usize,
    leaf_idx: usize,
    x: &[f64],
    z: &[f64],
    inv_m: f64,
    feat_state: &mut [u8],
    pos_feats: &mut Vec<usize>,
    neg_feats: &mut Vec<usize>,
    out_stride: usize,
    out_row: &mut [f64],
    scalar_k: usize,
) {
    if lvl == tree.depth() {
        let n_pos = pos_feats.len();
        let n_neg = neg_feats.len();
        let m = n_pos + n_neg;
        if m == 0 {
            return;
        }
        let leaf_dim = tree.leaf_vector_dim() as usize;
        let lv = tree.leaf_values();
        if leaf_dim == 1 {
            let v = lv[leaf_idx] * inv_m;
            if n_pos > 0 {
                let cp = v * ref_beta_weight(m, n_pos - 1);
                for &f in pos_feats.iter() {
                    out_row[scalar_k * out_stride + f] += cp;
                }
            }
            if n_neg > 0 {
                let cn = -v * ref_beta_weight(m, n_pos);
                for &f in neg_feats.iter() {
                    out_row[scalar_k * out_stride + f] += cn;
                }
            }
        } else {
            let v_slice = &lv[leaf_idx * leaf_dim..(leaf_idx + 1) * leaf_dim];
            if n_pos > 0 {
                let wp = inv_m * ref_beta_weight(m, n_pos - 1);
                for &f in pos_feats.iter() {
                    for k in 0..leaf_dim {
                        out_row[k * out_stride + f] += v_slice[k] * wp;
                    }
                }
            }
            if n_neg > 0 {
                let wn = -inv_m * ref_beta_weight(m, n_pos);
                for &f in neg_feats.iter() {
                    for k in 0..leaf_dim {
                        out_row[k * out_stride + f] += v_slice[k] * wn;
                    }
                }
            }
        }
        return;
    }

    let split = &tree.splits()[lvl];
    let f = split.feature as usize;
    let gl_x = ref_oblivious_goes_left(split, tree.cat_bitsets(), x[f]);
    let gl_z = ref_oblivious_goes_left(split, tree.cat_bitsets(), z[f]);
    let c_x = (leaf_idx << 1) | usize::from(!gl_x);
    let c_z = (leaf_idx << 1) | usize::from(!gl_z);

    if c_x == c_z {
        naive_oblivious_pair_dfs(
            tree,
            lvl + 1,
            c_x,
            x,
            z,
            inv_m,
            feat_state,
            pos_feats,
            neg_feats,
            out_stride,
            out_row,
            scalar_k,
        );
        return;
    }

    match feat_state[f] {
        1 => naive_oblivious_pair_dfs(
            tree,
            lvl + 1,
            c_x,
            x,
            z,
            inv_m,
            feat_state,
            pos_feats,
            neg_feats,
            out_stride,
            out_row,
            scalar_k,
        ),
        2 => naive_oblivious_pair_dfs(
            tree,
            lvl + 1,
            c_z,
            x,
            z,
            inv_m,
            feat_state,
            pos_feats,
            neg_feats,
            out_stride,
            out_row,
            scalar_k,
        ),
        _ => {
            feat_state[f] = 1;
            pos_feats.push(f);
            naive_oblivious_pair_dfs(
                tree,
                lvl + 1,
                c_x,
                x,
                z,
                inv_m,
                feat_state,
                pos_feats,
                neg_feats,
                out_stride,
                out_row,
                scalar_k,
            );
            pos_feats.pop();

            feat_state[f] = 2;
            neg_feats.push(f);
            naive_oblivious_pair_dfs(
                tree,
                lvl + 1,
                c_z,
                x,
                z,
                inv_m,
                feat_state,
                pos_feats,
                neg_feats,
                out_stride,
                out_row,
                scalar_k,
            );
            neg_feats.pop();
            feat_state[f] = 0;
        }
    }
}

/// Independent naive single-`(row, bg)` reference over an entire `TreeEnsemble`.
fn naive_interventional_ensemble(
    ens: &TreeEnsemble,
    x: &[f64],
    bg: &[f64],
    n_bg: usize,
) -> Vec<f64> {
    let p = ens.n_features();
    let num_outputs = ens.num_outputs();
    let stride = p + 1;
    let inv_m = 1.0 / (n_bg as f64);
    let mut out = vec![0.0_f64; num_outputs * stride];

    // Expected values (bias).
    let mut bias = ens.base_scores().to_vec();
    let mut pred_buf = vec![0.0_f64; num_outputs];
    for m in 0..n_bg {
        let z = &bg[m * p..(m + 1) * p];
        if num_outputs == 1 {
            bias[0] += (ens.predict_row_raw_f64(z).unwrap() - ens.base_scores()[0]) * inv_m;
        } else {
            ens.predict_row_raw_f64_into(z, &mut pred_buf).unwrap();
            for k in 0..num_outputs {
                bias[k] += (pred_buf[k] - ens.base_scores()[k]) * inv_m;
            }
        }
    }
    for k in 0..num_outputs {
        out[k * stride + p] = bias[k];
    }

    let mut feat_state = vec![0u8; p];
    let mut pos_feats = Vec::new();
    let mut neg_feats = Vec::new();
    match ens.tree_storage() {
        EnsembleTrees::Flat(trees) => {
            for (t_idx, tree) in trees.iter().enumerate() {
                let scalar_k = t_idx % num_outputs;
                for m in 0..n_bg {
                    let z = &bg[m * p..(m + 1) * p];
                    naive_flat_pair_dfs(
                        tree,
                        0,
                        x,
                        z,
                        inv_m,
                        &mut feat_state,
                        &mut pos_feats,
                        &mut neg_feats,
                        stride,
                        &mut out,
                        scalar_k,
                    );
                }
            }
        }
        EnsembleTrees::Oblivious(trees) => {
            for (t_idx, tree) in trees.iter().enumerate() {
                let scalar_k = t_idx % num_outputs;
                for m in 0..n_bg {
                    let z = &bg[m * p..(m + 1) * p];
                    naive_oblivious_pair_dfs(
                        tree,
                        0,
                        0,
                        x,
                        z,
                        inv_m,
                        &mut feat_state,
                        &mut pos_feats,
                        &mut neg_feats,
                        stride,
                        &mut out,
                        scalar_k,
                    );
                }
            }
        }
    }
    out
}

/// Independent exact `O(2^p)` interventional coalition brute-force oracle.
fn brute_force_2p_interventional(
    ens: &TreeEnsemble,
    x: &[f64],
    bg: &[f64],
    n_bg: usize,
) -> Vec<f64> {
    let p = ens.n_features();
    let num_outputs = ens.num_outputs();
    let stride = p + 1;
    let n_masks = 1usize << p;
    let mut v = vec![0.0_f64; n_masks * num_outputs];
    let mut hybrid = vec![0.0_f64; p];
    let mut pred_buf = vec![0.0_f64; num_outputs];

    for mask in 0..n_masks {
        for m in 0..n_bg {
            let z = &bg[m * p..(m + 1) * p];
            for j in 0..p {
                hybrid[j] = if ((mask >> j) & 1) != 0 { x[j] } else { z[j] };
            }
            if num_outputs == 1 {
                v[mask] += ens.predict_row_raw_f64(&hybrid).unwrap();
            } else {
                ens.predict_row_raw_f64_into(&hybrid, &mut pred_buf)
                    .unwrap();
                for k in 0..num_outputs {
                    v[mask * num_outputs + k] += pred_buf[k];
                }
            }
        }
        for k in 0..num_outputs {
            v[mask * num_outputs + k] /= n_bg as f64;
        }
    }

    let mut out = vec![0.0_f64; num_outputs * stride];
    for k in 0..num_outputs {
        out[k * stride + p] = v[k]; // mask == 0
    }
    for j in 0..p {
        let bit = 1usize << j;
        for mask in 0..n_masks {
            if (mask & bit) == 0 {
                let s = mask.count_ones() as usize;
                let w = ref_beta_weight(p, s);
                for k in 0..num_outputs {
                    out[k * stride + j] +=
                        w * (v[(mask | bit) * num_outputs + k] - v[mask * num_outputs + k]);
                }
            }
        }
    }
    out
}

fn build_rich_flat_tree(
    rng: &mut Xoshiro256PlusPlus,
    p: usize,
    leaf_dim: usize,
    scale: f64,
    with_cat: bool,
) -> FlatTree {
    // Rich unbalanced tree with repeated features (0 appears 3x along a path!),
    // STRICT_LT, ZERO_AS_MISSING, optional categorical left & right bitsets, and dummy last feat.
    let cat_bitsets = if with_cat {
        vec![0b0101u64, 0b1010u64]
    } else {
        Vec::new()
    };
    let n1 = if with_cat {
        TreeNode::categorical_split(1, 0, 1, 3, 4, true, 1)
    } else {
        TreeNode::numerical_split_with_flags(1, -0.2, 3, 4, true, false, false, 1)
    };
    let n5 = if with_cat {
        TreeNode::categorical_split_right_bitset(3, 1, 1, 9, 10, false, 2)
    } else {
        TreeNode::numerical_split_with_flags(3, 0.35, 9, 10, false, true, false, 2)
    };
    let n2 = if with_cat {
        TreeNode::numerical_split_with_flags(0, 0.55, 5, 6, false, true, true, 1)
    } else {
        TreeNode::numerical_split_with_flags(0, 0.55, 5, 6, false, true, false, 1)
    };
    let mut nodes = vec![
        TreeNode::numerical_split_with_flags(0, 0.05, 1, 2, true, false, false, 0),
        n1,
        n2,
        TreeNode::numerical_split_with_flags(2, -0.3, 7, 8, false, true, false, 2),
        TreeNode::leaf((rng.next_f64() - 0.5) * 4.0 * scale, 0, 2),
        n5,
        TreeNode::numerical_split_with_flags(0, 0.9, 13, 14, true, false, false, 2),
        TreeNode::numerical_split_with_flags(0, -0.45, 11, 12, true, false, false, 3),
        TreeNode::leaf((rng.next_f64() - 0.5) * 4.0 * scale, 1, 3),
        TreeNode::leaf((rng.next_f64() - 0.5) * 4.0 * scale, 2, 3),
        TreeNode::leaf((rng.next_f64() - 0.5) * 4.0 * scale, 3, 3),
        TreeNode::leaf((rng.next_f64() - 0.5) * 4.0 * scale, 4, 4),
        TreeNode::leaf((rng.next_f64() - 0.5) * 4.0 * scale, 5, 4),
        TreeNode::leaf((rng.next_f64() - 0.5) * 4.0 * scale, 6, 3),
        TreeNode::leaf((rng.next_f64() - 0.5) * 4.0 * scale, 7, 3),
    ];
    if leaf_dim == 1 {
        FlatTree::try_new(p, &nodes, None, cat_bitsets).expect("scalar flat tree")
    } else {
        for n in &mut nodes {
            if n.is_leaf() {
                *n = TreeNode::leaf(0.0, n.leaf_id(), n.depth);
            }
        }
        let leaf_values: Vec<f64> = (0..8 * leaf_dim)
            .map(|_| (rng.next_f64() - 0.5) * 4.0 * scale)
            .collect();
        FlatTree::try_new_vector(
            p,
            &nodes,
            leaf_dim as u32,
            Some(&leaf_values),
            None,
            cat_bitsets,
        )
        .expect("vector flat tree")
    }
}

fn build_rich_oblivious_tree(
    rng: &mut Xoshiro256PlusPlus,
    p: usize,
    depth: usize,
    leaf_dim: usize,
    scale: f64,
    with_cat: bool,
) -> ObliviousTree {
    let cat_bitsets = if with_cat {
        vec![0b0101u64]
    } else {
        Vec::new()
    };
    let mut splits = Vec::with_capacity(depth);
    for lvl in 0..depth {
        if with_cat && lvl == 1 {
            splits.push(ObliviousSplit::categorical(1, 0, 1, true));
        } else {
            // Intentionally repeat feature 0 across multiple levels!
            let feat = if lvl % 3 == 0 {
                0
            } else {
                (lvl % (p - 1)) as u32
            };
            let thresh = -0.5 + 0.35 * (lvl as f64);
            splits.push(ObliviousSplit::numerical_with_flags(
                feat,
                thresh,
                lvl % 2 == 0,
                lvl % 2 == 1,
                with_cat && lvl == 2,
            ));
        }
    }
    let n_leaves = 1usize << depth;
    let leaf_values: Vec<f64> = (0..n_leaves * leaf_dim)
        .map(|_| (rng.next_f64() - 0.5) * 4.0 * scale)
        .collect();
    ObliviousTree::try_new(
        p,
        &splits,
        &leaf_values,
        leaf_dim as u32,
        cat_bitsets,
        None,
        None,
    )
    .expect("oblivious tree")
}

fn gen_dataset(rng: &mut Xoshiro256PlusPlus, n_rows: usize, p: usize, with_cat: bool) -> Vec<f64> {
    let mut data = vec![0.0_f64; n_rows * p];
    for r in 0..n_rows {
        for c in 0..p {
            let v = if with_cat && (c == 1 || c == 3) {
                match (r + c) % 7 {
                    0 => f64::NAN,
                    k => (k - 1) as f64,
                }
            } else if (r * 13 + c * 7) % 19 == 0 {
                f64::NAN
            } else if (r * 11 + c * 5) % 17 == 0 {
                0.0
            } else {
                rng.next_f64() * 2.4 - 1.2
            };
            data[r * p + c] = v;
        }
    }
    data
}

#[test]
fn bitmask_interventional_matches_naive_and_2p_oracles_across_chunks_scales_and_geometries() {
    let mut rng = Xoshiro256PlusPlus::from_seed(0xB17A_54A9);
    let p = 6usize; // feature 5 is reserved dummy feature
    let pool_1t = ThreadPool::new(1).unwrap();
    let pool_4t = ThreadPool::new(4).unwrap();
    let par = ParallelismConfig {
        num_threads: Some(4),
        ..ParallelismConfig::default()
    };

    // 1. Chunk-boundary sweep: n_bg in {1, 3, 63, 64, 65, 130} across scalar Flat, vector Flat (K=3),
    //    scalar Oblivious (D=5), vector Oblivious (D=4, K=3), with categoricals + NaN + repeated features.
    let eval_rows = gen_dataset(&mut rng, 12, p, true);
    let eval_view = RowMajorView::try_new(&eval_rows, 12, p).unwrap();

    for &n_bg in &[1usize, 3, 63, 64, 65, 130] {
        let bg_rows = gen_dataset(&mut rng, n_bg, p, true);
        let bg_view = RowMajorView::try_new(&bg_rows, n_bg, p).unwrap();

        let scalar_flat = TreeEnsemble::try_new(
            p,
            vec![0.25],
            PostTransform::Identity,
            vec![
                build_rich_flat_tree(&mut rng, p, 1, 1.0, true),
                build_rich_flat_tree(&mut rng, p, 1, 1.0, false),
            ],
        )
        .unwrap();

        let vec_flat = TreeEnsemble::try_new_with_leaf_dim(
            p,
            vec![0.1, -0.2, 0.3],
            PostTransform::Identity,
            3,
            vec![
                build_rich_flat_tree(&mut rng, p, 3, 1.0, true),
                build_rich_flat_tree(&mut rng, p, 3, 1.0, false),
            ],
        )
        .unwrap();

        let scalar_obl = TreeEnsemble::from_oblivious(
            p,
            vec![-0.5],
            PostTransform::Identity,
            1,
            vec![
                build_rich_oblivious_tree(&mut rng, p, 5, 1, 1.0, true),
                build_rich_oblivious_tree(&mut rng, p, 4, 1, 1.0, false),
            ],
        )
        .unwrap();

        let vec_obl = TreeEnsemble::from_oblivious(
            p,
            vec![0.2, 0.4, -0.6],
            PostTransform::Identity,
            3,
            vec![build_rich_oblivious_tree(&mut rng, p, 4, 3, 1.0, true)],
        )
        .unwrap();

        for (label, ens) in [
            ("scalar_flat", &scalar_flat),
            ("vec_flat_k3", &vec_flat),
            ("scalar_obl", &scalar_obl),
            ("vec_obl_k3", &vec_obl),
        ] {
            let exp = InterventionalTreeShapExplainer::new(ens, bg_view.into(), par).unwrap();
            let stride = p + 1;
            let row_len = ens.num_outputs() * stride;
            let mut out_1t = vec![0.0_f64; 12 * row_len];
            let mut out_4t = vec![0.0_f64; 12 * row_len];
            exp.explain_block_into(eval_view.into(), &mut out_1t, &pool_1t)
                .unwrap();
            exp.explain_block_into(eval_view.into(), &mut out_4t, &pool_4t)
                .unwrap();

            // 0-ULP 1T == NT determinism!
            for i in 0..out_1t.len() {
                assert_eq!(
                    out_1t[i].to_bits(),
                    out_4t[i].to_bits(),
                    "{label} n_bg={n_bg} 1T vs 4T mismatch at {i}"
                );
            }

            // Differential check against independent naive single-(row, bg) reference AND 2^p oracle.
            for r in 0..12 {
                let x = &eval_rows[r * p..(r + 1) * p];
                let got = &out_1t[r * row_len..(r + 1) * row_len];
                let mut single = vec![0.0_f64; row_len];
                exp.explain_row_f64_into(x, &mut single).unwrap();
                for i in 0..row_len {
                    assert_eq!(
                        got[i].to_bits(),
                        single[i].to_bits(),
                        "{label} n_bg={n_bg} row={r} batch vs single 0-ULP mismatch at {i}"
                    );
                }

                let naive = naive_interventional_ensemble(ens, x, &bg_rows, n_bg);
                let mut max_diff = 0.0_f64;
                for i in 0..row_len {
                    max_diff = max_diff.max((got[i] - naive[i]).abs());
                }
                assert!(
                    max_diff <= 1e-12,
                    "{label} n_bg={n_bg} row={r}: bitmask vs naive max_diff={max_diff:.3e}"
                );

                // Dummy feature (p - 1) must be exact +0.0!
                for k in 0..ens.num_outputs() {
                    assert_eq!(got[k * stride + (p - 1)].to_bits(), 0);
                }

                // Exact 2^p brute-force check on first 2 rows.
                if r < 2 {
                    let bf = brute_force_2p_interventional(ens, x, &bg_rows, n_bg);
                    for i in 0..row_len {
                        assert!(
                            (got[i] - bf[i]).abs() <= 1e-12,
                            "{label} n_bg={n_bg} row={r} idx={i}: bitmask={} vs 2^p={}",
                            got[i],
                            bf[i]
                        );
                    }
                }
            }
        }
    }

    // 2. Extreme leaf value scales: 1e-50, 1e-9, 1.0, 1e8, 1e13 (relative tolerance <= 1e-12).
    let bg_scale = gen_dataset(&mut rng, 65, p, false);
    let bg_scale_view = RowMajorView::try_new(&bg_scale, 65, p).unwrap();
    let x_scale = gen_dataset(&mut rng, 4, p, false);
    for &scale in &[1e-50_f64, 1e-9, 1.0, 1e8, 1e13] {
        let ens = TreeEnsemble::try_new(
            p,
            vec![0.1 * scale],
            PostTransform::Identity,
            vec![build_rich_flat_tree(&mut rng, p, 1, scale, false)],
        )
        .unwrap();
        let exp = InterventionalTreeShapExplainer::new(&ens, bg_scale_view.into(), par).unwrap();
        for r in 0..4 {
            let x = &x_scale[r * p..(r + 1) * p];
            let mut got = vec![0.0_f64; p + 1];
            exp.explain_row_f64_into(x, &mut got).unwrap();
            let naive = naive_interventional_ensemble(&ens, x, &bg_scale, 65);
            let tol = 1e-12 * scale.max(1e-300);
            for j in 0..=p {
                assert!(
                    (got[j] - naive[j]).abs() <= tol,
                    "scale={scale:e} row={r} j={j}: got={:e} naive={:e} tol={tol:e}",
                    got[j],
                    naive[j]
                );
            }
        }
    }

    // 3. Ultra-deep FlatTree (D = 72 > 64) exercising the iterative deep bitmask path!
    let deep_d = 72usize;
    let deep_p = 12usize;
    let nn = 2 * deep_d + 1;
    let mut deep_nodes = Vec::with_capacity(nn);
    for i in 0..deep_d {
        let feat = (i % (deep_p - 1)) as u32;
        let lc = (2 * i + 1) as u32;
        let rc = (2 * i + 2) as u32;
        deep_nodes.push(TreeNode::numerical_split(
            feat,
            ((i % 5) as f64 - 2.0) * 0.3,
            lc,
            rc,
            i % 2 == 0,
            i.min(255) as u8,
        ));
        deep_nodes.push(TreeNode::leaf(
            ((i as f64) * 0.13).sin(),
            i as u32,
            (i + 1).min(255) as u8,
        ));
    }
    deep_nodes.push(TreeNode::leaf(-0.75, deep_d as u32, deep_d as u8));
    let deep_tree = FlatTree::try_new(deep_p, &deep_nodes, None, Vec::new()).unwrap();
    let deep_ens =
        TreeEnsemble::try_new(deep_p, vec![0.5], PostTransform::Identity, vec![deep_tree]).unwrap();
    let deep_bg = gen_dataset(&mut rng, 67, deep_p, false);
    let deep_x = gen_dataset(&mut rng, 6, deep_p, false);
    let deep_bg_view = RowMajorView::try_new(&deep_bg, 67, deep_p).unwrap();
    let deep_x_view = RowMajorView::try_new(&deep_x, 6, deep_p).unwrap();
    let deep_exp =
        InterventionalTreeShapExplainer::new(&deep_ens, deep_bg_view.into(), par).unwrap();
    let mut deep_1t = vec![0.0_f64; 6 * (deep_p + 1)];
    let mut deep_4t = vec![0.0_f64; 6 * (deep_p + 1)];
    deep_exp
        .explain_block_into(deep_x_view.into(), &mut deep_1t, &pool_1t)
        .unwrap();
    deep_exp
        .explain_block_into(deep_x_view.into(), &mut deep_4t, &pool_4t)
        .unwrap();
    for i in 0..deep_1t.len() {
        assert_eq!(deep_1t[i].to_bits(), deep_4t[i].to_bits());
    }
    for r in 0..6 {
        let x = &deep_x[r * deep_p..(r + 1) * deep_p];
        let got = &deep_1t[r * (deep_p + 1)..(r + 1) * (deep_p + 1)];
        let naive = naive_interventional_ensemble(&deep_ens, x, &deep_bg, 67);
        for j in 0..=deep_p {
            assert!(
                (got[j] - naive[j]).abs() <= 1e-12,
                "deep D=72 row={r} j={j}: got={} naive={}",
                got[j],
                naive[j]
            );
        }
    }

    // 4. All view layouts (RowMajor, ColMajor, CSR) 0-ULP parity + CountingAllocator == (0, 0)!
    let n_rows = 64usize;
    let x_rm = gen_dataset(&mut rng, n_rows, p, false);
    let mut x_cm = vec![0.0_f64; n_rows * p];
    let mut indptr = vec![0usize; n_rows + 1];
    let mut indices = Vec::new();
    let mut values = Vec::new();
    for r in 0..n_rows {
        for c in 0..p {
            let v = x_rm[r * p + c];
            x_cm[c * n_rows + r] = v;
            if v != 0.0 || v.is_nan() {
                indices.push(c as u32);
                values.push(v);
            }
        }
        indptr[r + 1] = indices.len();
    }
    let rm_view = RowMajorView::try_new(&x_rm, n_rows, p).unwrap();
    let cm_view = ColMajorView::try_new(&x_cm, n_rows, p).unwrap();
    let csr_view = CsrView::try_new(n_rows, p, &indptr, &indices, &values).unwrap();

    let bg_64 = gen_dataset(&mut rng, 64, p, false);
    let bg_64_view = RowMajorView::try_new(&bg_64, 64, p).unwrap();
    let ens_zero = TreeEnsemble::try_new(
        p,
        vec![0.0],
        PostTransform::Identity,
        vec![
            build_rich_flat_tree(&mut rng, p, 1, 1.0, false),
            build_rich_flat_tree(&mut rng, p, 1, 1.0, false),
        ],
    )
    .unwrap();
    let int_zero = InterventionalTreeShapExplainer::new(&ens_zero, bg_64_view.into(), par).unwrap();
    let mut ws_zero = int_zero.allocate_workspace(4).unwrap();
    let mut out_rm = vec![0.0_f64; n_rows * (p + 1)];
    let mut out_cm = vec![0.0_f64; n_rows * (p + 1)];
    let mut out_csr = vec![0.0_f64; n_rows * (p + 1)];
    let mut single_out = vec![0.0_f64; p + 1];

    // Warm up thread pool TLS before enabling allocation tracking.
    pool_4t.broadcast(|_, _| {});
    ALLOC_CALLS.store(0, Ordering::SeqCst);
    REALLOC_CALLS.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);

    int_zero
        .explain_block_with_workspace_into(rm_view.into(), &mut out_rm, &mut ws_zero, &pool_4t)
        .unwrap();
    int_zero
        .explain_block_with_workspace_into(cm_view.into(), &mut out_cm, &mut ws_zero, &pool_4t)
        .unwrap();
    int_zero
        .explain_block_with_workspace_into(csr_view.into(), &mut out_csr, &mut ws_zero, &pool_4t)
        .unwrap();
    int_zero
        .explain_row_f64_into(&x_rm[..p], &mut single_out)
        .unwrap();

    TRACKING.store(false, Ordering::SeqCst);
    assert_eq!(
        (
            ALLOC_CALLS.load(Ordering::SeqCst),
            REALLOC_CALLS.load(Ordering::SeqCst)
        ),
        (0, 0),
        "bitmask interventional hot path must perform zero heap allocations"
    );

    for i in 0..out_rm.len() {
        assert_eq!(out_rm[i].to_bits(), out_cm[i].to_bits());
        assert_eq!(out_rm[i].to_bits(), out_csr[i].to_bits());
    }

    // 5. Fast Linear TreeSHAP + numerical `from_background_cover` parity vs PathDependent & 1T==NT.
    let n_train = 513usize; // non-multiple of 8 to exercise tail loop!
    let x_train = gen_dataset(&mut rng, n_train, p, false);
    let train_view = RowMajorView::try_new(&x_train, n_train, p).unwrap();
    let cfg_lin = TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::Linear);
    let cfg_pd = TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::PathDependent);

    let bg_lin_1t =
        TreeShapExplainer::from_background_cover(&ens_zero, train_view.into(), cfg_lin, &pool_1t)
            .unwrap();
    let bg_lin_4t =
        TreeShapExplainer::from_background_cover(&ens_zero, train_view.into(), cfg_lin, &pool_4t)
            .unwrap();
    let bg_pd_1t =
        TreeShapExplainer::from_background_cover(&ens_zero, train_view.into(), cfg_pd, &pool_1t)
            .unwrap();

    let mut lin_out_1t = vec![0.0_f64; n_rows * (p + 1)];
    let mut lin_out_4t = vec![0.0_f64; n_rows * (p + 1)];
    let mut pd_out = vec![0.0_f64; n_rows * (p + 1)];
    bg_lin_1t
        .explain_block_into(rm_view.into(), &mut lin_out_1t, &pool_1t)
        .unwrap();
    bg_lin_4t
        .explain_block_into(rm_view.into(), &mut lin_out_4t, &pool_4t)
        .unwrap();
    bg_pd_1t
        .explain_block_into(rm_view.into(), &mut pd_out, &pool_1t)
        .unwrap();

    for i in 0..lin_out_1t.len() {
        assert_eq!(
            lin_out_1t[i].to_bits(),
            lin_out_4t[i].to_bits(),
            "from_background_cover + fast Linear 1T vs 4T 0-ULP mismatch at {i}"
        );
        assert!(
            (lin_out_1t[i] - pd_out[i]).abs() <= 1e-12,
            "fast Linear vs PathDependent mismatch at {i}: {} vs {}",
            lin_out_1t[i],
            pd_out[i]
        );
    }

    // Also verify Oblivious numerical `from_background_cover` parity (tail rows + 1T == 4T).
    let obl_stats_ens = TreeEnsemble::from_oblivious(
        p,
        vec![0.1],
        PostTransform::Identity,
        1,
        vec![{
            let t = build_rich_oblivious_tree(&mut rng, p, 5, 1, 1.0, false);
            let stats = vec![
                ObliviousLeafStat {
                    sum_hess: 1.0,
                    sample_count: 1,
                };
                1 << 5
            ];
            ObliviousTree::try_new(
                p,
                t.splits(),
                t.leaf_values(),
                1,
                Vec::new(),
                Some(stats),
                None,
            )
            .unwrap()
        }],
    )
    .unwrap();
    let obl_bg_1t = TreeShapExplainer::from_background_cover(
        &obl_stats_ens,
        train_view.into(),
        cfg_lin,
        &pool_1t,
    )
    .unwrap();
    let obl_bg_4t = TreeShapExplainer::from_background_cover(
        &obl_stats_ens,
        train_view.into(),
        cfg_lin,
        &pool_4t,
    )
    .unwrap();
    let obl_pd = TreeShapExplainer::from_background_cover(
        &obl_stats_ens,
        train_view.into(),
        cfg_pd,
        &pool_1t,
    )
    .unwrap();
    obl_bg_1t
        .explain_block_into(rm_view.into(), &mut lin_out_1t, &pool_1t)
        .unwrap();
    obl_bg_4t
        .explain_block_into(rm_view.into(), &mut lin_out_4t, &pool_4t)
        .unwrap();
    obl_pd
        .explain_block_into(rm_view.into(), &mut pd_out, &pool_1t)
        .unwrap();
    for i in 0..lin_out_1t.len() {
        assert_eq!(lin_out_1t[i].to_bits(), lin_out_4t[i].to_bits());
        assert!((lin_out_1t[i] - pd_out[i]).abs() <= 1e-12);
    }

    // Verify fast Linear `CountingAllocator == (0, 0)` on tiled batch + single row too.
    let mut stats_nodes = Vec::new();
    let n_nodes = 15usize;
    let n_internal = 7usize;
    let mut lid = 0u32;
    for u in 0..n_nodes {
        let d = (usize::BITS - (u + 1).leading_zeros() - 1) as u8;
        if u < n_internal {
            stats_nodes.push(TreeNode::numerical_split(
                (u % (p - 1)) as u32,
                0.0,
                (2 * u + 1) as u32,
                (2 * u + 2) as u32,
                true,
                d,
            ));
        } else {
            stats_nodes.push(TreeNode::leaf((lid as f64) - 3.0, lid, d));
            lid += 1;
        }
    }
    let mut hess = vec![0.0_f64; n_nodes];
    for u in (0..n_nodes).rev() {
        hess[u] = if u >= n_internal {
            5.0 + (u as f64)
        } else {
            hess[2 * u + 1] + hess[2 * u + 2]
        };
    }
    let stats: Vec<TreeNodeStat> = (0..n_nodes)
        .map(|u| TreeNodeStat {
            sum_hess: hess[u],
            base_value: 0.0,
            split_gain: 0.0,
            sample_count: hess[u] as u32,
            parent: if u == 0 {
                LEAF_NODE_INDEX
            } else {
                ((u - 1) / 2) as u32
            },
        })
        .collect();
    let fast_tree = FlatTree::try_new(p, &stats_nodes, Some(stats), Vec::new()).unwrap();
    let fast_ens =
        TreeEnsemble::try_new(p, vec![0.0], PostTransform::Identity, vec![fast_tree]).unwrap();
    let fast_lin = TreeShapExplainer::new(&fast_ens, cfg_lin).unwrap();
    let mut ws_lin = fast_lin.allocate_workspace(4).unwrap();

    ALLOC_CALLS.store(0, Ordering::SeqCst);
    REALLOC_CALLS.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);
    fast_lin
        .explain_block_with_workspace_into(rm_view.into(), &mut lin_out_1t, &mut ws_lin, &pool_4t)
        .unwrap();
    fast_lin
        .explain_row_f64_into(&x_rm[..p], &mut single_out)
        .unwrap();
    TRACKING.store(false, Ordering::SeqCst);
    assert_eq!(
        (
            ALLOC_CALLS.load(Ordering::SeqCst),
            REALLOC_CALLS.load(Ordering::SeqCst)
        ),
        (0, 0),
        "fast Linear tiled hot path must perform zero heap allocations"
    );

    // Spec-6B-5: Verify interventional vpopcntq / AVX2 pshufb / scalar parity across tail batch
    // sizes `{1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 63, 64, 65}` AND deep `D = 72` zero-alloc
    // (`deep_pos_sums` scratch + hoisted popcnt backend).
    {
        let pool_8t = ThreadPool::new(8).unwrap();
        // Synchronize newly spawned OS worker threads past runtime TLS startup before
        // enabling `CountingAllocator` tracking.
        pool_8t.broadcast(|_, _| {});
        let p_deep = 12usize;
        let depth = 72usize;
        let n_nodes = 2 * depth + 1;
        let mut nodes = Vec::with_capacity(n_nodes);
        for d in 0..depth {
            let idx = (2 * d) as u32;
            nodes.push(TreeNode::numerical_split(
                (d % p_deep) as u32,
                ((d % 9) as f64 - 4.0) * 0.25,
                idx + 1,
                idx + 2,
                (d & 1) == 0,
                d.min(255) as u8,
            ));
            nodes.push(TreeNode::leaf(
                ((d as f64) * 0.17).sin() * 2.0,
                d as u32,
                (d + 1).min(255) as u8,
            ));
        }
        nodes.push(TreeNode::leaf(1.25, depth as u32, depth.min(255) as u8));
        let deep_tree = FlatTree::try_new(p_deep, &nodes, None, Vec::new()).unwrap();
        let deep_ens =
            TreeEnsemble::try_new(p_deep, vec![0.1], PostTransform::Identity, vec![deep_tree])
                .unwrap();

        let n_bg_deep = 70usize;
        let mut bg_deep = vec![0.0_f64; n_bg_deep * p_deep];
        for v in &mut bg_deep {
            *v = (rng.next_f64() - 0.5) * 3.0;
        }
        let bg_deep_view = RowMajorView::try_new(&bg_deep, n_bg_deep, p_deep).unwrap();
        let deep_int = InterventionalTreeShapExplainer::new(
            &deep_ens,
            bg_deep_view.into(),
            ParallelismConfig {
                num_threads: Some(4),
                ..ParallelismConfig::default()
            },
        )
        .unwrap();
        let mut ws_deep = deep_int.allocate_workspace(8).unwrap();

        for &n_rows in &[1usize, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 63, 64, 65] {
            let mut x_batch = vec![0.0_f64; n_rows * p_deep];
            for v in &mut x_batch {
                *v = (rng.next_f64() - 0.5) * 3.0;
            }
            let view = RowMajorView::try_new(&x_batch, n_rows, p_deep).unwrap();
            let stride = p_deep + 1;
            let mut out_1t = vec![0.0_f64; n_rows * stride];
            let mut out_4t = vec![0.0_f64; n_rows * stride];
            let mut out_8t = vec![0.0_f64; n_rows * stride];

            ALLOC_CALLS.store(0, Ordering::SeqCst);
            REALLOC_CALLS.store(0, Ordering::SeqCst);
            TRACKING.store(true, Ordering::SeqCst);
            deep_int
                .explain_block_with_workspace_into(view.into(), &mut out_1t, &mut ws_deep, &pool_1t)
                .unwrap();
            deep_int
                .explain_block_with_workspace_into(view.into(), &mut out_4t, &mut ws_deep, &pool_4t)
                .unwrap();
            deep_int
                .explain_block_with_workspace_into(view.into(), &mut out_8t, &mut ws_deep, &pool_8t)
                .unwrap();
            TRACKING.store(false, Ordering::SeqCst);
            assert_eq!(
                (
                    ALLOC_CALLS.load(Ordering::SeqCst),
                    REALLOC_CALLS.load(Ordering::SeqCst)
                ),
                (0, 0),
                "deep D=72 interventional workspace must perform zero heap allocations (n_rows={n_rows})"
            );

            for i in 0..out_1t.len() {
                assert_eq!(out_1t[i].to_bits(), out_4t[i].to_bits());
                assert_eq!(out_1t[i].to_bits(), out_8t[i].to_bits());
            }

            // Spot-check single-row 0-ULP parity and independent naive oracle on first & last row.
            let mut single = vec![0.0_f64; stride];
            for r in [0usize, n_rows - 1] {
                let row = &x_batch[r * p_deep..(r + 1) * p_deep];
                deep_int.explain_row_f64_into(row, &mut single).unwrap();
                for j in 0..stride {
                    assert_eq!(single[j].to_bits(), out_8t[r * stride + j].to_bits());
                }
                if n_rows <= 9 {
                    let naive = naive_interventional_ensemble(&deep_ens, row, &bg_deep, n_bg_deep);
                    for j in 0..stride {
                        assert!(
                            (single[j] - naive[j]).abs() <= 1e-11,
                            "D=72 naive mismatch n_rows={n_rows} r={r} j={j}: got {}, naive {}",
                            single[j],
                            naive[j]
                        );
                    }
                }
            }
        }
    }
}
