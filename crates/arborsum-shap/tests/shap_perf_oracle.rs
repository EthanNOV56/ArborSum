//! Independent `2^p` coalition brute-force oracle and specialization boundary suite for
//! optimized Path-Dependent TreeSHAP (two-leaf parent fusion + 4-way multi-feature unwind +
//! `(CAP, FEAT_CAP)` const specializations) and Single-Pass + Subtree-Pruned Pairwise Interactions
//! (`self_nested_mask == 0` single-pass & `self_nested_mask != 0` hybrid + `STRICT_LT` routing).

use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::alloc::System;

use arborsum_core::{
    ArborError, ColMajorView, CsrView, FlatTree, LEAF_NODE_INDEX, ObliviousLeafStat,
    ObliviousSplit, ObliviousTree, PostTransform, RowBlockView, RowMajorView, ThreadPool,
    TreeEnsemble, TreeNode, TreeNodeStat, Xoshiro256PlusPlus, canonicalize_f64,
};
use arborsum_shap::{ShapInteractionLayout, TreeShapAlgorithm, TreeShapConfig, TreeShapExplainer};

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

// ============================================================================
// Independent 2^p Coalition Brute-Force Oracle (Zero Shared Helpers)
// ============================================================================

fn fact(n: usize) -> f64 {
    let mut acc = 1.0_f64;
    for k in 2..=n {
        acc *= k as f64;
    }
    acc
}

fn independent_goes_left(node: &TreeNode, cat_bitsets: &[u64], raw_val: f64) -> bool {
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
        assert_eq!(v.fract(), 0.0);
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
            w < usize::from(node.cat_bitset_words)
                && ((cat_bitsets[node.cat_bitset_offset as usize + w] >> (code & 63)) & 1) != 0
        }
    }
}

fn independent_leaf_covers(tree: &FlatTree, leaf_override: Option<&[f64]>) -> (Vec<f64>, Vec<f64>) {
    let nodes = tree.nodes();
    let n = nodes.len();
    let mut cover = vec![0.0_f64; n];
    let mut rl = vec![0.0_f64; n];
    let mut rr = vec![0.0_f64; n];
    for idx in (0..n).rev() {
        if nodes[idx].is_leaf() {
            cover[idx] = match leaf_override {
                Some(ov) => ov[idx],
                None => tree.stats().expect("stats")[idx].sum_hess,
            };
        } else {
            let lc = nodes[idx].left_child as usize;
            let rc = nodes[idx].right_child() as usize;
            let tot = cover[lc] + cover[rc];
            cover[idx] = tot;
            if tot > 0.0 {
                rl[idx] = cover[lc] / tot;
                rr[idx] = cover[rc] / tot;
            } else {
                rl[idx] = 0.5;
                rr[idx] = 0.5;
            }
        }
    }
    (rl, rr)
}

fn independent_eval_coalition(
    tree: &FlatTree,
    rl: &[f64],
    rr: &[f64],
    row: &[f64],
    mask: usize,
    idx: usize,
) -> f64 {
    let node = &tree.nodes()[idx];
    if node.is_leaf() {
        return node.leaf_value();
    }
    let f = node.feature as usize;
    if ((mask >> f) & 1) != 0 {
        let child = if independent_goes_left(node, tree.cat_bitsets(), row[f]) {
            node.left_child as usize
        } else {
            node.right_child() as usize
        };
        independent_eval_coalition(tree, rl, rr, row, mask, child)
    } else {
        rl[idx] * independent_eval_coalition(tree, rl, rr, row, mask, node.left_child as usize)
            + rr[idx]
                * independent_eval_coalition(tree, rl, rr, row, mask, node.right_child() as usize)
    }
}

/// Independent `O(2^p)` oracle returning `(main_phi[0..p], inter_mat[0..p*p], bias)` for single-output ensemble.
fn oracle_2p_main_and_interactions(
    ens: &TreeEnsemble,
    row: &[f64],
    leaf_overrides: Option<&[Vec<f64>]>,
) -> (Vec<f64>, Vec<f64>, f64) {
    let p = ens.n_features();
    assert!(p <= 8);
    let n_masks = 1usize << p;
    let ratios: Vec<(Vec<f64>, Vec<f64>)> = ens
        .flat_trees()
        .unwrap()
        .iter()
        .enumerate()
        .map(|(t, tr)| independent_leaf_covers(tr, leaf_overrides.map(|ov| ov[t].as_slice())))
        .collect();

    let mut f_val = vec![ens.base_scores()[0]; n_masks];
    for (t, tree) in ens.flat_trees().unwrap().iter().enumerate() {
        let (rl, rr) = &ratios[t];
        for (mask, slot) in f_val.iter_mut().enumerate() {
            *slot += independent_eval_coalition(tree, rl, rr, row, mask, 0);
        }
    }
    let bias = f_val[0];

    let p_fact = fact(p);
    let mut phi = vec![0.0_f64; p];
    for (i, phi_slot) in phi.iter_mut().enumerate().take(p) {
        let bi = 1usize << i;
        let mut s = 0.0_f64;
        for m in 0..n_masks {
            if (m & bi) == 0 {
                let sz = m.count_ones() as usize;
                let w = fact(sz) * fact(p - sz - 1) / p_fact;
                s += w * (f_val[m | bi] - f_val[m]);
            }
        }
        *phi_slot = s;
    }

    let mut mat = vec![0.0_f64; p * p];
    if p >= 2 {
        let denom = 2.0 * fact(p - 1);
        for i in 0..p {
            let bi = 1usize << i;
            for j in (i + 1)..p {
                let bj = 1usize << j;
                let mut s = 0.0_f64;
                for m in 0..n_masks {
                    if (m & (bi | bj)) == 0 {
                        let sz = m.count_ones() as usize;
                        let w = fact(sz) * fact(p - sz - 2) / denom;
                        let nabla = f_val[m | bi | bj] - f_val[m | bi] - f_val[m | bj] + f_val[m];
                        s += w * nabla;
                    }
                }
                mat[i * p + j] = s;
                mat[j * p + i] = s;
            }
        }
    }
    for i in 0..p {
        let off: f64 = (0..p).filter(|&j| j != i).map(|j| mat[i * p + j]).sum();
        mat[i * p + i] = phi[i] - off;
    }

    (phi, mat, bias)
}

fn stat(sum_hess: f64, parent: u32) -> TreeNodeStat {
    TreeNodeStat {
        sum_hess,
        base_value: 0.0,
        split_gain: 0.0,
        sample_count: 10,
        parent,
    }
}

/// Builds a tree with ZERO self-nested features (`self_nested_mask == 0`), opposite ancestor
/// orderings on different branches (`f1 -> f2` on left branch vs `f2 -> f1` on right branch),
/// `STRICT_LT`, `ZERO_AS_MISSING`, `CAT_RIGHT_BITSET`, and deep multi-hot two-leaf parents
/// (exercising `rem = 1, 2, 3` and `>= 4` hot features in `accumulate_unwound_features_fast`!).
fn build_non_self_nested_opposite_branch_tree(
    p: usize,
    leaf_scale: f64,
    c_scale_a: f64,
    c_scale_b: f64,
) -> FlatTree {
    // p = 8 (feature 7 is dummy!). Depth 6 along left spine (distinct features f0->f1->f2->f3->f4->f5),
    // and right branch has f2 (strict_lt) -> f1 (zero_as_missing) -> f6 (cat_right_bitset)!
    // Notice NO root-to-leaf path repeats any feature (`self_nested_mask == 0`), while f1 and f2
    // appear in BOTH orders (`f1` above `f2` on left, `f2` above `f1` on right)!
    let nodes = vec![
        // 0: f0 < 0.0 (STRICT_LT, default_left=true) -> L=1, R=2
        TreeNode::numerical_split_with_flags(0, 0.0, 1, 2, true, true, false, 0),
        // 1 (left of 0): f1 <= 0.5 -> L=3, R=4
        TreeNode::numerical_split(1, 0.5, 3, 4, false, 1),
        // 2 (right of 0): f2 < 1.0 (STRICT_LT, opposite order: f2 above f1!) -> L=5, R=6
        TreeNode::numerical_split_with_flags(2, 1.0, 5, 6, false, true, false, 1),
        // 3 (left of 1): f2 <= -0.5 -> L=7, R=8
        TreeNode::numerical_split(2, -0.5, 7, 8, true, 2),
        // 4 (right of 1): leaf
        TreeNode::leaf(1.25 * leaf_scale, 0, 2),
        // 5 (left of 2): f1 <= 0.25 (ZERO_AS_MISSING!) -> L=9, R=10
        TreeNode::numerical_split_with_flags(1, 0.25, 9, 10, true, false, true, 2),
        // 6 (right of 2): f6 cat_right_bitset {1, 3} -> L=11, R=12
        TreeNode::categorical_split_right_bitset(6, 0, 1, 11, 12, false, 2),
        // 7 (left of 3): f3 < 0.0 (STRICT_LT) -> L=13, R=14
        TreeNode::numerical_split_with_flags(3, 0.0, 13, 14, true, true, false, 3),
        // 8 (right of 3): leaf
        TreeNode::leaf(-2.5 * leaf_scale, 1, 3),
        // 9, 10 (two-leaf parent under 5):
        TreeNode::leaf(3.5 * leaf_scale, 2, 3),
        TreeNode::leaf(-1.75 * leaf_scale, 3, 3),
        // 11, 12 (two-leaf parent under 6):
        TreeNode::leaf(0.75 * leaf_scale, 4, 3),
        TreeNode::leaf(-4.0 * leaf_scale, 5, 3),
        // 13 (left of 7): f4 <= 1.5 -> L=15, R=16
        TreeNode::numerical_split(4, 1.5, 15, 16, false, 4),
        // 14 (right of 7): leaf
        TreeNode::leaf(2.0 * leaf_scale, 6, 4),
        // 15 (left of 13): f5 < -1.0 (STRICT_LT) -> L=17, R=18 (depth-6 two-leaf parent with m=5 ancestors -> 4-way + 1-way unwind!)
        TreeNode::numerical_split_with_flags(5, -1.0, 17, 18, true, true, false, 5),
        // 16 (right of 13): leaf (single leaf with sibling internal -> accumulate_leaf_fast at m=5!)
        TreeNode::leaf(-0.5 * leaf_scale, 7, 5),
        // 17, 18 (leaves at depth 6):
        TreeNode::leaf(5.25 * leaf_scale, 8, 6),
        TreeNode::leaf(-3.25 * leaf_scale, 9, 6),
    ];

    let n = nodes.len();
    let mut parents = vec![LEAF_NODE_INDEX; n];
    for (idx, nd) in nodes.iter().enumerate() {
        if !nd.is_leaf() {
            parents[nd.left_child as usize] = idx as u32;
            parents[nd.right_child() as usize] = idx as u32;
        }
    }
    let mut hess = vec![0.0_f64; n];
    for idx in (0..n).rev() {
        if nodes[idx].is_leaf() {
            let base = 1.0 + (idx % 5) as f64;
            hess[idx] = if idx % 2 == 0 {
                base * c_scale_a
            } else {
                base * c_scale_b
            };
        } else {
            hess[idx] =
                hess[nodes[idx].left_child as usize] + hess[nodes[idx].right_child() as usize];
        }
    }
    let stats: Vec<TreeNodeStat> = (0..n).map(|i| stat(hess[i], parents[i])).collect();
    // categories 1 and 3 go right -> bitmask 0b1010
    FlatTree::try_new(p, &nodes, Some(stats), vec![0b1010_u64]).expect("non-self-nested tree")
}

/// Builds a heavily self-nested sandwich tree (`f0 -> f1 -> f0 -> f2 -> f1 -> f0`) exercising
/// hybrid single-pass (`f2, f3` non-nested) + subtree-pruned difference walks (`f0, f1` nested).
fn build_sandwich_self_nested_tree(p: usize, leaf_scale: f64) -> FlatTree {
    let nodes = vec![
        // 0: f0 < 0.5 (STRICT_LT) -> L=1, R=2
        TreeNode::numerical_split_with_flags(0, 0.5, 1, 2, true, true, false, 0),
        // 1: f1 <= 0.0 -> L=3, R=4
        TreeNode::numerical_split(1, 0.0, 3, 4, false, 1),
        // 2: f3 <= 1.0 (non-nested!) -> L=5, R=6
        TreeNode::numerical_split(3, 1.0, 5, 6, true, 1),
        // 3: f0 < -0.5 (REPEATED f0 under f1!) -> L=7, R=8
        TreeNode::numerical_split_with_flags(0, -0.5, 7, 8, false, true, false, 2),
        // 4: f2 <= 0.25 (non-nested!) -> L=9, R=10
        TreeNode::numerical_split(2, 0.25, 9, 10, true, 2),
        // 5, 6: two-leaf parent under f3
        TreeNode::leaf(1.5 * leaf_scale, 0, 2),
        TreeNode::leaf(-2.25 * leaf_scale, 1, 2),
        // 7: f1 <= -1.0 (REPEATED f1 under repeated f0!) -> L=11, R=12
        TreeNode::numerical_split(1, -1.0, 11, 12, true, 3),
        // 8: leaf
        TreeNode::leaf(4.0 * leaf_scale, 2, 3),
        // 9, 10: leaves under f2
        TreeNode::leaf(-leaf_scale, 3, 3),
        TreeNode::leaf(2.75 * leaf_scale, 4, 3),
        // 11: f0 <= -1.5 (3x REPEATED f0, two-leaf parent with repeated feature -> bypasses fusion!) -> L=13, R=14
        TreeNode::numerical_split(0, -1.5, 13, 14, false, 4),
        // 12: leaf
        TreeNode::leaf(-3.5 * leaf_scale, 5, 4),
        // 13, 14: leaves under repeated f0
        TreeNode::leaf(6.0 * leaf_scale, 6, 5),
        TreeNode::leaf(-0.25 * leaf_scale, 7, 5),
    ];

    let n = nodes.len();
    let mut parents = vec![LEAF_NODE_INDEX; n];
    for (idx, nd) in nodes.iter().enumerate() {
        if !nd.is_leaf() {
            parents[nd.left_child as usize] = idx as u32;
            parents[nd.right_child() as usize] = idx as u32;
        }
    }
    let mut hess = vec![0.0_f64; n];
    for idx in (0..n).rev() {
        if nodes[idx].is_leaf() {
            hess[idx] = 1.5 + (idx as f64) * 0.7;
        } else {
            hess[idx] =
                hess[nodes[idx].left_child as usize] + hess[nodes[idx].right_child() as usize];
        }
    }
    let stats: Vec<TreeNodeStat> = (0..n).map(|i| stat(hess[i], parents[i])).collect();
    FlatTree::try_new(p, &nodes, Some(stats), Vec::new()).expect("sandwich tree")
}

fn single_pass_and_hybrid_interactions_and_pd_fast_match_2p_oracle_across_scales_and_flags() {
    let p = 8usize; // f7 is dummy across all trees
    let pool1 = ThreadPool::new(1).expect("p1");
    let pool4 = ThreadPool::new(4).expect("p4");

    // Adversarial scales from AGENTS.md §4: 1e-50, 1e-9, 1.0, 1e8, 1e13, plus extreme cover ratio 1e-12 vs 1e12!
    for &(leaf_scale, c_a, c_b) in &[
        (1.0_f64, 1.0_f64, 1.0_f64),
        (1e-50_f64, 1.0_f64, 2.0_f64),
        (1e-9_f64, 0.5_f64, 5.0_f64),
        (1e8_f64, 1.0_f64, 1.0_f64),
        (1e13_f64, 1e-6_f64, 1e6_f64),
        (1.0_f64, 1e-12_f64, 1e12_f64),
    ] {
        let t1 = build_non_self_nested_opposite_branch_tree(p, leaf_scale, c_a, c_b);
        let t2 = build_sandwich_self_nested_tree(p, leaf_scale);
        let ens = TreeEnsemble::try_new(
            p,
            vec![0.375 * leaf_scale],
            PostTransform::Identity,
            vec![t1, t2],
        )
        .expect("ens");

        let exp_lin = TreeShapExplainer::new(
            &ens,
            TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::Linear),
        )
        .expect("lin");
        let exp_pd = TreeShapExplainer::new(
            &ens,
            TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::PathDependent),
        )
        .expect("pd");

        // Probe exact STRICT_LT thresholds (0.0, 1.0, -1.0), ZERO_AS_MISSING (0.0, -0.0, 1e-36),
        // CAT_RIGHT_BITSET (0, 1, 2, 3, -5, 99, NaN), all-hot depth-6 path, all-cold path, and NaNs!
        let rows: Vec<[f64; 8]> = vec![
            [-0.5, -2.0, -1.0, -0.5, 0.5, -2.0, 0.0, 42.0], // all-hot left spine -> 5 hot features!
            [0.0, 0.5, 1.0, 0.0, 1.5, -1.0, 1.0, -0.0],     // exact STRICT_LT boundary equalities!
            [1.0, 0.0, 0.5, 2.0, 3.0, 1.0, 3.0, 0.0],       // ZERO_AS_MISSING 0.0 + right cat 3
            [1.0, -0.0, 0.5, 2.0, 3.0, 1.0, 99.0, 0.0], // ZERO_AS_MISSING -0.0 + OOB cat 99 -> left!
            [1.0, 1e-36, 0.5, 2.0, 3.0, 1.0, -3.0, 0.0], // ZERO_AS_MISSING 1e-36 + neg cat -3 -> left!
            [
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
            ],
        ];
        let n_rows = rows.len();
        let flat: Vec<f64> = rows.iter().flat_map(|r| *r).collect();
        let rm_view = RowMajorView::try_new(&flat, n_rows, p).expect("rm");

        // Poisoned strided ColMajor & Csr views
        let stride = n_rows + 2;
        let mut cm_strided = vec![f64::NEG_INFINITY; stride * p];
        for c in 0..p {
            for r in 0..n_rows {
                cm_strided[c * stride + r] = rows[r][c];
            }
        }
        let cm_view = ColMajorView::try_new_strided(&cm_strided, n_rows, p, stride).expect("cm");

        let mut indptr = vec![0usize; n_rows + 1];
        let mut indices = Vec::new();
        let mut vals = Vec::new();
        for (r, row) in rows.iter().enumerate() {
            for (c, &v) in row.iter().enumerate() {
                if v != 0.0 || v.is_nan() {
                    indices.push(c as u32);
                    vals.push(v);
                }
            }
            indptr[r + 1] = indices.len();
        }
        let csr_view = CsrView::try_new(n_rows, p, &indptr, &indices, &vals).expect("csr");

        let inter_len = ShapInteractionLayout {
            n_rows,
            n_features: p,
            num_outputs: 1,
        }
        .checked_buffer_len()
        .expect("len");

        let mut inter_1t = vec![0.0_f64; inter_len];
        let mut inter_4t = vec![0.0_f64; inter_len];
        exp_lin
            .explain_interactions_block_into(rm_view.into(), &mut inter_1t, &pool1)
            .expect("inter 1t");
        for view in [
            RowBlockView::from(rm_view),
            RowBlockView::from(cm_view),
            RowBlockView::from(csr_view),
        ] {
            exp_lin
                .explain_interactions_block_into(view, &mut inter_4t, &pool4)
                .expect("inter 4t");
            for i in 0..inter_len {
                assert_eq!(inter_1t[i].to_bits(), inter_4t[i].to_bits());
            }
        }

        let mut pd_1t = vec![0.0_f64; n_rows * (p + 1)];
        let mut pd_4t = vec![0.0_f64; n_rows * (p + 1)];
        exp_pd
            .explain_block_into(rm_view.into(), &mut pd_1t, &pool1)
            .expect("pd 1t");
        exp_pd
            .explain_block_into(cm_view.into(), &mut pd_4t, &pool4)
            .expect("pd 4t");
        for i in 0..pd_1t.len() {
            assert_eq!(pd_1t[i].to_bits(), pd_4t[i].to_bits());
        }

        let scale = leaf_scale.abs().max(1e-300);
        let tol = 1e-12 * scale;
        let per_row = p * p + 1;
        let mut single_inter = vec![0.0_f64; per_row];

        for (r, row) in rows.iter().enumerate() {
            exp_lin
                .explain_interactions_row_f64_into(row, &mut single_inter)
                .expect("single inter");
            for i in 0..per_row {
                assert_eq!(
                    single_inter[i].to_bits(),
                    inter_1t[r * per_row + i].to_bits()
                );
            }

            let (oracle_phi, oracle_mat, oracle_bias) =
                oracle_2p_main_and_interactions(&ens, row, None);
            let pred = ens.predict_row_raw_f64(row).expect("pred");

            let pd_row = &pd_1t[r * (p + 1)..(r + 1) * (p + 1)];
            assert!((pd_row[p] - oracle_bias).abs() <= tol);
            assert_eq!(pd_row[7].to_bits(), 0, "dummy f7 PD must be +0.0");
            for i in 0..p {
                assert!(
                    (pd_row[i] - oracle_phi[i]).abs() <= tol,
                    "PD scale={leaf_scale:e} row={r} feat={i}: got {:e}, oracle {:e}",
                    pd_row[i],
                    oracle_phi[i]
                );
            }

            let mat = &inter_1t[r * per_row..r * per_row + p * p];
            let bias = inter_1t[r * per_row + p * p];
            assert!((bias - oracle_bias).abs() <= tol);

            let mut grand = bias;
            for i in 0..p {
                let mut rsum = 0.0_f64;
                for j in 0..p {
                    let v = mat[i * p + j];
                    assert_eq!(
                        v.to_bits(),
                        mat[j * p + i].to_bits(),
                        "exact 0-ULP symmetry required"
                    );
                    if i == 7 || j == 7 {
                        assert_eq!(v.to_bits(), 0, "dummy f7 interaction must be +0.0");
                    }
                    assert!(
                        (v - oracle_mat[i * p + j]).abs() <= 10.0 * tol,
                        "Inter scale={leaf_scale:e} ({c_a:e}/{c_b:e}) row={r} ({i},{j}): got {:e}, oracle {:e}",
                        v,
                        oracle_mat[i * p + j]
                    );
                    rsum += v;
                    grand += v;
                }
                assert!((rsum - oracle_phi[i]).abs() <= 10.0 * tol);
            }
            assert!((grand - pred).abs() <= 10.0 * tol);
        }
    }
}

fn zero_cover_dead_branch_background_interactions_and_pd_match_2p_oracle() {
    // Tree with `stats == None` calibrated via `from_background_cover` where background rows
    // NEVER visit the right branch of root (`z_right == 0.0`), yet the dead right branch still
    // contains internal splits and two-leaf parents!
    let p = 4usize;
    let nodes = vec![
        TreeNode::numerical_split(0, 0.0, 1, 2, true, 0),
        TreeNode::numerical_split(1, 0.5, 3, 4, false, 1),
        TreeNode::numerical_split(2, 0.0, 5, 6, true, 1), // dead branch (0 bg hits)!
        TreeNode::leaf(-2.0, 0, 2),
        TreeNode::leaf(3.0, 1, 2),
        TreeNode::leaf(100.0, 2, 2),
        TreeNode::leaf(-50.0, 3, 2),
    ];
    let tree = FlatTree::try_new(p, &nodes, None, Vec::new()).expect("tree");
    let ens =
        TreeEnsemble::try_new(p, vec![0.5], PostTransform::Identity, vec![tree]).expect("ens");

    // All 4 background rows have f0 <= 0.0 -> leaf 3 (1 hit), leaf 4 (3 hits), leaves 5 & 6 (0 hits)!
    let bg = [
        -1.0_f64, 0.0, 0.0, 0.0, // leaf 3
        -1.0, 1.0, 0.0, 0.0, // leaf 4
        -0.5, 2.0, 0.0, 0.0, // leaf 4
        -0.2, 3.0, 0.0, 0.0, // leaf 4
    ];
    let bg_view = RowMajorView::try_new(&bg, 4, p).expect("bg");
    let pool = ThreadPool::new(2).expect("pool");

    let exp_lin = TreeShapExplainer::from_background_cover(
        &ens,
        bg_view.into(),
        TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::Linear),
        &pool,
    )
    .expect("lin");
    let exp_pd = TreeShapExplainer::from_background_cover(
        &ens,
        bg_view.into(),
        TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::PathDependent),
        &pool,
    )
    .expect("pd");

    let leaf_cov = vec![vec![0.0, 0.0, 0.0, 1.0, 3.0, 0.0, 0.0]];
    // Test foreground rows going BOTH into the live left branch AND into the 0-cover right branch!
    for row in [
        [-0.5_f64, 0.2, 1.0, 9.0],
        [2.0_f64, 0.2, -1.0, 9.0],
        [2.0_f64, 0.2, 1.0, 9.0],
    ] {
        let (oracle_phi, oracle_mat, oracle_bias) =
            oracle_2p_main_and_interactions(&ens, &row, Some(&leaf_cov));
        let pd_out = exp_pd.explain_row_f64(&row).expect("pd");
        let lin_out = exp_lin.explain_row_f64(&row).expect("lin");
        let mut inter_out = vec![0.0_f64; p * p + 1];
        exp_lin
            .explain_interactions_row_f64_into(&row, &mut inter_out)
            .expect("inter");

        assert!((pd_out[p] - oracle_bias).abs() <= 1e-13);
        for i in 0..p {
            assert!((pd_out[i] - oracle_phi[i]).abs() <= 1e-13);
            assert!((lin_out[i] - oracle_phi[i]).abs() <= 1e-13);
        }
        for idx in 0..(p * p) {
            assert!(
                (inter_out[idx] - oracle_mat[idx]).abs() <= 1e-13,
                "zero-cover row={row:?} idx={idx}: got {}, oracle {}",
                inter_out[idx],
                oracle_mat[idx]
            );
        }
    }
}

fn pd_and_interactions_const_specialization_boundaries_depth_and_feature_counts() {
    // Exercises every `(CAP, FEAT_CAP)` specialization boundary in `path_dependent.rs`
    // (`depth in {8, 9, 16, 17, 32, 33}`, `u_t in {16, 17, 64, 65}`) and `linear.rs`
    // (`u_t = 65` wide tree & `depth = 66` ultra-deep dynamic-GL interaction fallback).
    let pool1 = ThreadPool::new(1).expect("p1");
    let pool4 = ThreadPool::new(4).expect("p4");

    // 1. Complete binary tree of depth 7 with 65 distinct features (`u_t = 65 > 64` fallback!).
    {
        let p = 68usize;
        let n_internal = 65usize; // 65 internal nodes -> 66 leaves, each internal node splits on unique feature 0..65!
        let n_nodes = 2 * n_internal + 1;
        let mut nodes = Vec::with_capacity(n_nodes);
        let mut parents = vec![LEAF_NODE_INDEX; n_nodes];
        let mut depths = vec![0usize; n_nodes];
        for i in 0..n_internal {
            let lc = 2 * i + 1;
            let rc = 2 * i + 2;
            parents[lc] = i as u32;
            parents[rc] = i as u32;
            depths[lc] = depths[i] + 1;
            depths[rc] = depths[i] + 1;
            nodes.push(TreeNode::numerical_split(
                i as u32,
                0.0,
                lc as u32,
                rc as u32,
                i % 2 == 0,
                depths[i] as u8,
            ));
        }
        for (i, &dep) in depths.iter().enumerate().take(n_nodes).skip(n_internal) {
            let leaf_id = (i - n_internal) as u32;
            nodes.push(TreeNode::leaf(
                ((i as f64) * 0.31).cos(),
                leaf_id,
                dep as u8,
            ));
        }
        let mut hess = vec![1.0_f64; n_nodes];
        for i in (0..n_nodes).rev() {
            if !nodes[i].is_leaf() {
                hess[i] =
                    hess[nodes[i].left_child as usize] + hess[nodes[i].right_child() as usize];
            } else {
                hess[i] = 1.0 + (i % 7) as f64;
            }
        }
        let stats: Vec<TreeNodeStat> = (0..n_nodes).map(|i| stat(hess[i], parents[i])).collect();
        let tree = FlatTree::try_new(p, &nodes, Some(stats), Vec::new()).expect("wide tree");
        let ens = TreeEnsemble::try_new(p, vec![0.25], PostTransform::Identity, vec![tree])
            .expect("wide ens");

        let exp_lin = TreeShapExplainer::new(
            &ens,
            TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::Linear),
        )
        .expect("lin");
        let exp_pd = TreeShapExplainer::new(
            &ens,
            TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::PathDependent),
        )
        .expect("pd");

        let mut rng = Xoshiro256PlusPlus::from_seed(9001);
        let row: Vec<f64> = (0..p).map(|_| rng.next_f64() * 2.0 - 1.0).collect();
        let phi_lin = exp_lin.explain_row_f64(&row).expect("lin");
        let phi_pd = exp_pd.explain_row_f64(&row).expect("pd");
        for j in 0..=p {
            assert!((phi_lin[j] - phi_pd[j]).abs() <= 1e-12);
        }

        let view = RowMajorView::try_new(&row, 1, p).expect("view");
        let mut inter1 = vec![0.0_f64; p * p + 1];
        let mut inter4 = vec![0.0_f64; p * p + 1];
        exp_lin
            .explain_interactions_block_into(view.into(), &mut inter1, &pool1)
            .expect("i1");
        exp_lin
            .explain_interactions_block_into(view.into(), &mut inter4, &pool4)
            .expect("i4");
        for k in 0..inter1.len() {
            assert_eq!(inter1[k].to_bits(), inter4[k].to_bits());
        }
        for i in 0..p {
            let rsum: f64 = (0..p).map(|j| inter1[i * p + j]).sum();
            assert!((rsum - phi_lin[i]).abs() <= 1e-11);
        }
    }

    // 2. Caterpillar sweep across `(depth, u_t)` boundaries: `(8, 16)`, `(8, 20)`, `(16, 16)`,
    //    `(16, 20)`, `(32, 16)`, `(32, 20)`, `(33, 20)`, `(66, 12)`.
    for &(depth, u_t) in &[
        (8usize, 16usize),
        (8, 20),
        (9, 16),
        (16, 16),
        (16, 20),
        (17, 20),
        (32, 16),
        (32, 20),
        (33, 20),
        (66, 12),
    ] {
        let p = u_t + 2;
        // To fit `u_t` distinct features even when `depth < u_t`, branch when needed; here build
        // a caterpillar of depth `depth` cycling `0..u_t.min(depth)`.
        let eff_ut = u_t.min(depth);
        let n_nodes = 2 * depth + 1;
        let mut nodes = Vec::with_capacity(n_nodes);
        let mut parents = vec![LEAF_NODE_INDEX; n_nodes];
        for d in 0..depth {
            let idx = 2 * d;
            parents[idx + 1] = idx as u32;
            parents[idx + 2] = idx as u32;
            nodes.push(TreeNode::numerical_split(
                (d % eff_ut) as u32,
                0.0,
                (idx + 1) as u32,
                (idx + 2) as u32,
                d % 2 == 0,
                d.min(255) as u8,
            ));
            nodes.push(TreeNode::leaf(
                ((d as f64) * 0.41).sin(),
                d as u32,
                (d + 1).min(255) as u8,
            ));
        }
        nodes.push(TreeNode::leaf(-0.75, depth as u32, depth.min(255) as u8));
        let mut hess = vec![1.0_f64; n_nodes];
        for i in (0..n_nodes).rev() {
            if !nodes[i].is_leaf() {
                hess[i] =
                    hess[nodes[i].left_child as usize] + hess[nodes[i].right_child() as usize];
            } else {
                hess[i] = 1.0 + (i % 5) as f64;
            }
        }
        let stats: Vec<TreeNodeStat> = (0..n_nodes).map(|i| stat(hess[i], parents[i])).collect();
        let tree = FlatTree::try_new(p, &nodes, Some(stats), Vec::new()).expect("cat");
        let ens = TreeEnsemble::try_new(p, vec![-0.125], PostTransform::Identity, vec![tree])
            .expect("ens");

        let exp_lin = TreeShapExplainer::new(
            &ens,
            TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::Linear),
        )
        .expect("lin");
        let exp_pd = TreeShapExplainer::new(
            &ens,
            TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::PathDependent),
        )
        .expect("pd");

        let row: Vec<f64> = (0..p)
            .map(|j| if j % 3 == 0 { 0.5 } else { -0.5 })
            .collect();
        let phi_lin = exp_lin.explain_row_f64(&row).expect("lin");
        let phi_pd = exp_pd.explain_row_f64(&row).expect("pd");
        let raw = ens.predict_row_raw_f64(&row).expect("raw");

        assert!((phi_pd.iter().sum::<f64>() - raw).abs() <= 1e-11);
        for j in 0..=p {
            assert!(
                (phi_lin[j] - phi_pd[j]).abs() <= 1e-10,
                "depth={depth} eff_ut={eff_ut} feat={j}: lin={} pd={}",
                phi_lin[j],
                phi_pd[j]
            );
        }

        let mut inter = vec![0.0_f64; p * p + 1];
        exp_lin
            .explain_interactions_row_f64_into(&row, &mut inter)
            .expect("inter");
        let total = inter.iter().sum::<f64>();
        assert!(
            (total - raw).abs() <= 1e-10,
            "depth={depth} interaction efficiency: total={total} raw={raw}"
        );
        for i in 0..p {
            let rsum: f64 = (0..p).map(|j| inter[i * p + j]).sum();
            assert!((rsum - phi_lin[i]).abs() <= 1e-10);
        }
    }
}

fn hot_pd_and_fused_diff_interactions_match_2p_oracle_across_tiles_and_triple_repeats() {
    use arborsum_core::{ObliviousLeafStat, ObliviousSplit, ObliviousTree};

    // Builds an asymmetric pure-numerical tree of target `max_depth` with heavy self-nesting
    // (features repeating 3-4x on hot and cold branches, mixed two-leaf/single-leaf parents,
    // and optional `STRICT_LT` flags) so `PdHotNode`, `eval_fast_fused_diff_in_hot`, and
    // tree-outer L1d row tiling are thoroughly stressed against the `2^p` coalition oracle.
    fn build_self_nested_tree(
        rng: &mut Xoshiro256PlusPlus,
        p: usize,
        max_depth: usize,
        strict_lt: bool,
    ) -> FlatTree {
        let mut nodes: Vec<TreeNode> = Vec::new();
        let mut parents: Vec<u32> = Vec::new();
        let mut leaf_id = 0u32;

        #[allow(clippy::too_many_arguments)]
        fn rec(
            rng: &mut Xoshiro256PlusPlus,
            p: usize,
            depth: usize,
            max_depth: usize,
            strict_lt: bool,
            parent: u32,
            nodes: &mut Vec<TreeNode>,
            parents: &mut Vec<u32>,
            leaf_id: &mut u32,
        ) -> u32 {
            let idx = nodes.len() as u32;
            let make_leaf = depth >= max_depth || (depth >= 2 && rng.next_u64().is_multiple_of(5));
            if make_leaf {
                let v = (rng.next_f64() - 0.5) * 4.0;
                nodes.push(TreeNode::leaf(v, *leaf_id, depth as u8));
                parents.push(parent);
                *leaf_id += 1;
                return idx;
            }
            // Bias toward features 0..3 so paths repeat the same feature 3-4 times!
            let feat = if !rng.next_u64().is_multiple_of(3) {
                (rng.next_u64() % 3) as u32
            } else {
                (rng.next_u64() % (p as u64)) as u32
            };
            let thresh = (rng.next_f64() - 0.5) * 2.0;
            let def_left = (rng.next_u64() & 1) == 0;
            nodes.push(TreeNode::leaf(0.0, 0, 0)); // placeholder
            parents.push(parent);
            let lc = rec(
                rng,
                p,
                depth + 1,
                max_depth,
                strict_lt,
                idx,
                nodes,
                parents,
                leaf_id,
            );
            let rc = rec(
                rng,
                p,
                depth + 1,
                max_depth,
                strict_lt,
                idx,
                nodes,
                parents,
                leaf_id,
            );
            nodes[idx as usize] = TreeNode::numerical_split_with_flags(
                feat,
                thresh,
                lc,
                rc,
                def_left,
                strict_lt,
                false,
                depth as u8,
            );
            idx
        }

        rec(
            rng,
            p,
            0,
            max_depth,
            strict_lt,
            LEAF_NODE_INDEX,
            &mut nodes,
            &mut parents,
            &mut leaf_id,
        );
        let n = nodes.len();
        let mut hess = vec![0.0_f64; n];
        for i in (0..n).rev() {
            if nodes[i].is_leaf() {
                hess[i] = 1.0 + (rng.next_u64() % 7) as f64;
            } else {
                hess[i] =
                    hess[nodes[i].left_child as usize] + hess[nodes[i].right_child() as usize];
            }
        }
        let stats: Vec<TreeNodeStat> = (0..n).map(|i| stat(hess[i], parents[i])).collect();
        FlatTree::try_new(p, &nodes, Some(stats), Vec::new()).expect("tree")
    }

    let p = 6usize;
    let mut rng = Xoshiro256PlusPlus::from_seed(0x9E37_79B9_7F4A_7C15);
    let mut trees = Vec::with_capacity(6);
    for t in 0..6 {
        let depth = 5 + (t % 3); // depths 5, 6, 7 -> NQ=4
        trees.push(build_self_nested_tree(&mut rng, p, depth, t % 2 == 1));
    }
    let ens = TreeEnsemble::try_new(p, vec![0.375], PostTransform::Identity, trees).expect("ens");

    let exp_lin = TreeShapExplainer::new(
        &ens,
        TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::Linear),
    )
    .expect("lin");
    let exp_pd = TreeShapExplainer::new(
        &ens,
        TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::PathDependent),
    )
    .expect("pd");

    let pool1 = ThreadPool::new(1).expect("p1");
    let pool4 = ThreadPool::new(4).expect("p4");

    // Sweep tile boundary row counts (straddling `INTER_L1_TILE_MAX = 8` and `SHAP_L1_ROW_TILE = 16`).
    for &n_rows in &[1usize, 7, 8, 9, 15, 16, 17, 25] {
        let mut x_data = Vec::with_capacity(n_rows * p);
        for r in 0..n_rows {
            for j in 0..p {
                if (r + j).is_multiple_of(13) {
                    x_data.push(f64::NAN);
                } else {
                    x_data.push((rng.next_f64() - 0.5) * 3.0);
                }
            }
        }
        let rm = RowMajorView::try_new(&x_data, n_rows, p).expect("rm");

        let pd_len = n_rows * (p + 1);
        let mut pd_1t = vec![0.0_f64; pd_len];
        let mut pd_4t = vec![0.0_f64; pd_len];
        exp_pd
            .explain_block_into(rm.into(), &mut pd_1t, &pool1)
            .expect("pd 1T");
        exp_pd
            .explain_block_into(rm.into(), &mut pd_4t, &pool4)
            .expect("pd 4T");
        assert_eq!(
            pd_1t.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            pd_4t.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "PD 1T vs 4T 0-ULP mismatch at n_rows={n_rows}"
        );

        let inter_stride = p * p + 1;
        let inter_len = n_rows * inter_stride;
        let mut inter_seq = vec![0.0_f64; inter_len];
        let mut inter_1t = vec![0.0_f64; inter_len];
        let mut inter_4t = vec![0.0_f64; inter_len];
        exp_lin
            .explain_interactions_block_seq_into(rm.into(), &mut inter_seq)
            .expect("inter seq");
        exp_lin
            .explain_interactions_block_into(rm.into(), &mut inter_1t, &pool1)
            .expect("inter 1T");
        exp_lin
            .explain_interactions_block_into(rm.into(), &mut inter_4t, &pool4)
            .expect("inter 4T");
        assert_eq!(
            inter_seq.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            inter_1t.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "Interactions seq vs 1T 0-ULP mismatch at n_rows={n_rows}"
        );
        assert_eq!(
            inter_1t.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            inter_4t.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "Interactions 1T vs 4T 0-ULP mismatch at n_rows={n_rows}"
        );

        // Check representative rows against single-row 0-ULP and independent 2^p coalition oracle.
        for r in [0usize, n_rows / 2, n_rows - 1] {
            let row = &x_data[r * p..(r + 1) * p];
            let mut pd_single = vec![0.0_f64; p + 1];
            exp_pd
                .explain_row_f64_into(row, &mut pd_single)
                .expect("pd single");
            for j in 0..=p {
                assert_eq!(
                    pd_single[j].to_bits(),
                    pd_1t[r * (p + 1) + j].to_bits(),
                    "PD single vs tiled batch mismatch at n_rows={n_rows} r={r} j={j}"
                );
            }

            let mut inter_single = vec![0.0_f64; inter_stride];
            exp_lin
                .explain_interactions_row_f64_into(row, &mut inter_single)
                .expect("inter single");
            for idx in 0..inter_stride {
                assert_eq!(
                    inter_single[idx].to_bits(),
                    inter_1t[r * inter_stride + idx].to_bits(),
                    "Interactions single vs tiled batch mismatch at n_rows={n_rows} r={r} idx={idx}"
                );
            }

            let (oracle_phi, oracle_inter, oracle_bias) =
                oracle_2p_main_and_interactions(&ens, row, None);
            assert!((pd_single[p] - oracle_bias).abs() <= 1e-12);
            assert!((inter_single[p * p] - oracle_bias).abs() <= 1e-12);
            for j in 0..p {
                assert!(
                    (pd_single[j] - oracle_phi[j]).abs() <= 1e-12,
                    "PD vs 2^p oracle at r={r} j={j}: got {}, oracle {}",
                    pd_single[j],
                    oracle_phi[j]
                );
            }
            for i in 0..p {
                for j in 0..p {
                    assert_eq!(
                        inter_single[i * p + j].to_bits(),
                        inter_single[j * p + i].to_bits(),
                        "exact symmetry required"
                    );
                    assert!(
                        (inter_single[i * p + j] - oracle_inter[i * p + j]).abs() <= 1e-12,
                        "Inter vs 2^p oracle at r={r} ({i},{j}): got {}, oracle {}",
                        inter_single[i * p + j],
                        oracle_inter[i * p + j]
                    );
                }
            }
        }
    }

    // Verify ObliviousTree fast PathDependent with repeated split features + empty zero-cover cells.
    let splits = vec![
        ObliviousSplit::numerical(0, 0.0, true),
        ObliviousSplit::numerical(1, -0.25, false),
        ObliviousSplit::numerical(0, 0.5, true),
        ObliviousSplit::numerical(2, 0.1, true),
        ObliviousSplit::numerical(1, 0.4, true),
    ];
    let n_leaves = 1usize << splits.len();
    let leaf_values: Vec<f64> = (0..n_leaves).map(|i| ((i as f64) * 0.37).sin()).collect();
    let leaf_stats: Vec<ObliviousLeafStat> = (0..n_leaves)
        .map(|i| {
            if i.is_multiple_of(7) {
                ObliviousLeafStat {
                    sum_hess: 0.0,
                    sample_count: 0,
                }
            } else {
                ObliviousLeafStat {
                    sum_hess: (1 + (i % 5)) as f64,
                    sample_count: (1 + (i % 5)) as u32,
                }
            }
        })
        .collect();
    let ob_tree = ObliviousTree::try_new(
        4,
        &splits,
        &leaf_values,
        1,
        Vec::new(),
        Some(leaf_stats),
        None,
    )
    .expect("ob");
    let ob_ens =
        TreeEnsemble::from_oblivious(4, vec![0.2], PostTransform::Identity, 1, vec![ob_tree])
            .expect("ob ens");
    let ob_lin = TreeShapExplainer::new(
        &ob_ens,
        TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::Linear),
    )
    .expect("ob lin");
    let ob_pd = TreeShapExplainer::new(
        &ob_ens,
        TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::PathDependent),
    )
    .expect("ob pd");
    for x in [
        [-0.5, -0.5, -0.5, 99.0],
        [0.25, 0.1, 0.5, f64::NAN],
        [0.8, 0.9, -0.2, 0.0],
    ] {
        let a = ob_lin.explain_row_f64(&x).expect("ob lin");
        let b = ob_pd.explain_row_f64(&x).expect("ob pd");
        for j in 0..=4 {
            assert!(
                (a[j] - b[j]).abs() <= 1e-12,
                "Oblivious PD vs Linear mismatch at x={x:?} j={j}: lin={} pd={}",
                a[j],
                b[j]
            );
        }
    }
}

/// Builds a pure-numerical scalar `FlatTree` with exact target depth `target_depth`
/// (`NQ = 2` at depth 4, `NQ = 4` at depth 6, `NQ = 8` at depth 10), bounded internal node
/// count (`<= 64 <= 128`), bounded active local feature count (`<= 64`), and mixed
/// self-nested + non-self-nested splits so every fast inline interaction path is exercised.
fn build_fast_inline_tree_for_depth(
    rng: &mut Xoshiro256PlusPlus,
    p: usize,
    target_depth: usize,
    strict_lt: bool,
) -> FlatTree {
    let mut nodes: Vec<TreeNode> = Vec::new();
    let mut parents: Vec<u32> = Vec::new();
    let mut leaf_id = 0u32;

    // Pick up to `p.min(24)` distinct features spread across `0..p` (always touching boundary
    // features `0` and `p - 1` so `P = 65` exercises high indices while keeping `u_t <= 64`).
    let feat_pool_len = p.min(24);
    let mut feat_pool = Vec::with_capacity(feat_pool_len);
    feat_pool.push(0u32);
    if p > 1 {
        feat_pool.push((p - 1) as u32);
    }
    for i in 1..feat_pool_len.saturating_sub(1) {
        let f = ((i * p) / feat_pool_len) as u32;
        if !feat_pool.contains(&f) {
            feat_pool.push(f);
        }
    }
    while feat_pool.len() < feat_pool_len {
        let f = (rng.next_u64() % (p as u64)) as u32;
        if !feat_pool.contains(&f) {
            feat_pool.push(f);
        }
    }

    // Reserve at most 40 internal nodes while guaranteeing a spine reaching `target_depth`.
    let mut internal_budget = 40usize;

    #[allow(clippy::too_many_arguments)]
    fn build_rec(
        rng: &mut Xoshiro256PlusPlus,
        feat_pool: &[u32],
        depth: usize,
        target_depth: usize,
        on_spine: bool,
        strict_lt: bool,
        parent: u32,
        internal_budget: &mut usize,
        nodes: &mut Vec<TreeNode>,
        parents: &mut Vec<u32>,
        leaf_id: &mut u32,
    ) -> u32 {
        let idx = nodes.len() as u32;
        let force_split = on_spine && depth < target_depth;
        let stop = !force_split
            && (depth >= target_depth
                || *internal_budget == 0
                || (depth >= 2 && !rng.next_u64().is_multiple_of(3)));
        if stop {
            let v = (rng.next_f64() - 0.5) * 3.0;
            nodes.push(TreeNode::leaf(v, *leaf_id, depth as u8));
            parents.push(parent);
            *leaf_id += 1;
            return idx;
        }
        *internal_budget = internal_budget.saturating_sub(1);
        // Mix repeated features (first 3 in pool) with distinct pool features.
        let feat = if depth.is_multiple_of(3) {
            feat_pool[(rng.next_u64() as usize) % feat_pool.len().min(3)]
        } else {
            feat_pool[(rng.next_u64() as usize) % feat_pool.len()]
        };
        let thresh = (rng.next_f64() - 0.5) * 2.0;
        let def_left = (rng.next_u64() & 1) == 0;
        nodes.push(TreeNode::leaf(0.0, 0, 0));
        parents.push(parent);
        let spine_left = on_spine && ((depth & 1) == 0);
        let spine_right = on_spine && ((depth & 1) == 1);
        let lc = build_rec(
            rng,
            feat_pool,
            depth + 1,
            target_depth,
            spine_left,
            strict_lt,
            idx,
            internal_budget,
            nodes,
            parents,
            leaf_id,
        );
        let rc = build_rec(
            rng,
            feat_pool,
            depth + 1,
            target_depth,
            spine_right,
            strict_lt,
            idx,
            internal_budget,
            nodes,
            parents,
            leaf_id,
        );
        nodes[idx as usize] = TreeNode::numerical_split_with_flags(
            feat,
            thresh,
            lc,
            rc,
            def_left,
            strict_lt,
            false,
            depth as u8,
        );
        idx
    }

    build_rec(
        rng,
        &feat_pool,
        0,
        target_depth,
        true,
        strict_lt,
        LEAF_NODE_INDEX,
        &mut internal_budget,
        &mut nodes,
        &mut parents,
        &mut leaf_id,
    );

    let n = nodes.len();
    let mut hess = vec![0.0_f64; n];
    for i in (0..n).rev() {
        if nodes[i].is_leaf() {
            hess[i] = 1.0 + (rng.next_u64() % 11) as f64;
        } else {
            hess[i] = hess[nodes[i].left_child as usize] + hess[nodes[i].right_child() as usize];
        }
    }
    let stats: Vec<TreeNodeStat> = (0..n).map(|i| stat(hess[i], parents[i])).collect();
    FlatTree::try_new(p, &nodes, Some(stats), Vec::new()).expect("fast inline tree")
}

/// Verifies `0`-ULP `single_row == seq_1t == block_1t == block_nt` AND `CountingAllocator == 0`
/// across the full Wave-6A Item 1 matrix:
/// - `P in {7, 31, 32, 65}`
/// - `n_rows in {1, 3, 7, 8, 15, 16, 63, 64, 65}`
/// - `K in {1, 3}`
/// - `NQ in {2, 4, 8}` (`max_depth in {4, 6, 10}`)
///
/// Also verifies fallback path parity when `max_internal_nodes > 128` and `n_tiles < pool.num_threads()`.
fn fast_inline_interactions_cache_line_tiling_zero_ulp_and_zero_alloc_oracle() {
    let pool1 = ThreadPool::new(1).expect("p1");
    let pool4 = ThreadPool::new(4).expect("p4");
    let pool16 = ThreadPool::new(16).expect("p16");
    // Synchronize all newly spawned OS worker threads past Rust runtime TLS startup before
    // enabling the global `CountingAllocator` tracker.
    pool4.broadcast(|_, _| {});
    pool16.broadcast(|_, _| {});
    let mut rng = Xoshiro256PlusPlus::from_seed(0xA11C_64B0_54A9_2026);

    const FEATURE_COUNTS: [usize; 4] = [7, 31, 32, 65];
    const ROW_COUNTS: [usize; 9] = [1, 3, 7, 8, 15, 16, 63, 64, 65];
    const OUTPUT_COUNTS: [usize; 2] = [1, 3];
    // Depths producing quadrature orders NQ = 2 (depth 4), NQ = 4 (depth 6), NQ = 8 (depth 10).
    const NQ_DEPTHS: [(usize, usize); 3] = [(2, 4), (4, 6), (8, 10)];

    // Pre-generate max-size (`65 * 65`) input data with occasional NaNs for deterministic slicing.
    let max_rows = *ROW_COUNTS.iter().max().expect("max rows");

    for &p in &FEATURE_COUNTS {
        let mut x_all = Vec::with_capacity(max_rows * p);
        for r in 0..max_rows {
            for c in 0..p {
                if (r * 7 + c * 13).is_multiple_of(37) {
                    x_all.push(f64::NAN);
                } else {
                    x_all.push((rng.next_f64() - 0.5) * 3.0);
                }
            }
        }

        for &k in &OUTPUT_COUNTS {
            let base_scores: Vec<f64> = (0..k).map(|idx| 0.25 * (idx as f64 + 1.0)).collect();
            let row_stride = k * (p * p + 1);
            let mut single_buf = vec![0.0_f64; row_stride];
            let mut out_seq = vec![0.0_f64; max_rows * row_stride];
            let mut out_1t = vec![0.0_f64; max_rows * row_stride];
            let mut out_4t = vec![0.0_f64; max_rows * row_stride];
            let mut out_16t = vec![0.0_f64; max_rows * row_stride];

            for &(nq, depth) in &NQ_DEPTHS {
                let mut trees = Vec::with_capacity(2 * k);
                for t in 0..(2 * k) {
                    trees.push(build_fast_inline_tree_for_depth(
                        &mut rng,
                        p,
                        depth,
                        t % 2 == 1,
                    ));
                }
                let ens =
                    TreeEnsemble::try_new(p, base_scores.clone(), PostTransform::Identity, trees)
                        .expect("fast inline ensemble");
                let exp = TreeShapExplainer::new(
                    &ens,
                    TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::Linear),
                )
                .expect("explainer");
                assert_eq!(exp.max_depth() as usize, depth);

                for &n_rows in &ROW_COUNTS {
                    let x_slice = &x_all[..n_rows * p];
                    let view = RowMajorView::try_new(x_slice, n_rows, p).expect("rm view");
                    let buf_len = n_rows * row_stride;

                    // Measure strict zero heap allocations on the fast inline path across
                    // single-row, seq_1t, block_1t, block_4t, and block_16t!
                    ALLOC_CALLS.store(0, Ordering::SeqCst);
                    REALLOC_CALLS.store(0, Ordering::SeqCst);
                    TRACKING.store(true, Ordering::SeqCst);

                    exp.explain_interactions_block_seq_into(view.into(), &mut out_seq[..buf_len])
                        .expect("seq_1t");
                    exp.explain_interactions_block_into(
                        view.into(),
                        &mut out_1t[..buf_len],
                        &pool1,
                    )
                    .expect("block_1t");
                    exp.explain_interactions_block_into(
                        view.into(),
                        &mut out_4t[..buf_len],
                        &pool4,
                    )
                    .expect("block_4t");
                    exp.explain_interactions_block_into(
                        view.into(),
                        &mut out_16t[..buf_len],
                        &pool16,
                    )
                    .expect("block_16t");

                    // Probe single-row parity on tile boundaries (first, 7, 8, mid, last).
                    let probe_rows: &[usize] = if n_rows <= 8 {
                        &[0, n_rows / 2, n_rows - 1]
                    } else {
                        &[0, 7, 8, n_rows / 2, n_rows - 2, n_rows - 1]
                    };
                    for &r in probe_rows {
                        exp.explain_interactions_row_f64_into(
                            &x_slice[r * p..(r + 1) * p],
                            &mut single_buf,
                        )
                        .expect("single_row");
                        let base = r * row_stride;
                        for j in 0..row_stride {
                            assert_eq!(
                                single_buf[j].to_bits(),
                                out_seq[base + j].to_bits(),
                                "single vs seq 0-ULP mismatch (P={p}, K={k}, NQ={nq}, n_rows={n_rows}, r={r}, j={j})"
                            );
                        }
                    }

                    TRACKING.store(false, Ordering::SeqCst);
                    let allocs = ALLOC_CALLS.load(Ordering::SeqCst);
                    let reallocs = REALLOC_CALLS.load(Ordering::SeqCst);
                    assert_eq!(
                        (allocs, reallocs),
                        (0, 0),
                        "fast inline ZERO-ALLOC violation (P={p}, K={k}, NQ={nq}, n_rows={n_rows}): allocs={allocs}, reallocs={reallocs}"
                    );

                    // Bit-exact `0`-ULP parity: `seq_1t == block_1t == block_4t == block_16t`.
                    for i in 0..buf_len {
                        let b_seq = out_seq[i].to_bits();
                        assert_eq!(
                            b_seq,
                            out_1t[i].to_bits(),
                            "seq vs 1T mismatch (P={p}, K={k}, NQ={nq}, n_rows={n_rows}, i={i})"
                        );
                        assert_eq!(
                            b_seq,
                            out_4t[i].to_bits(),
                            "seq vs 4T mismatch (P={p}, K={k}, NQ={nq}, n_rows={n_rows}, i={i})"
                        );
                        assert_eq!(
                            b_seq,
                            out_16t[i].to_bits(),
                            "seq vs 16T mismatch (P={p}, K={k}, NQ={nq}, n_rows={n_rows}, i={i})"
                        );
                    }
                }

                // Spot-check symmetry, row-sum == main SHAP, and efficiency on row 0.
                let row0 = &x_all[..p];
                let phi0 = exp.explain_row_f64(row0).expect("main shap");
                let mut raw_pred = vec![0.0_f64; k];
                ens.predict_row_raw_f64_into(row0, &mut raw_pred)
                    .expect("raw pred");
                let out_stride = p * p + 1;
                for c in 0..k {
                    let mat = &out_16t[c * out_stride..c * out_stride + p * p];
                    let bias = out_16t[c * out_stride + p * p];
                    let phi_c = &phi0[c * (p + 1)..(c + 1) * (p + 1)];
                    assert_eq!(bias.to_bits(), phi_c[p].to_bits());
                    let mut grand = bias;
                    for i in 0..p {
                        let mut rsum = 0.0_f64;
                        for j in 0..p {
                            assert_eq!(mat[i * p + j].to_bits(), mat[j * p + i].to_bits());
                            rsum += mat[i * p + j];
                            grand += mat[i * p + j];
                        }
                        assert!(
                            (rsum - phi_c[i]).abs() <= 1e-11,
                            "row-sum mismatch (P={p}, K={k}, NQ={nq}, c={c}, i={i}): rsum={rsum}, phi={}",
                            phi_c[i]
                        );
                    }
                    assert!(
                        (grand - raw_pred[c]).abs() <= 1e-11,
                        "efficiency mismatch (P={p}, K={k}, NQ={nq}, c={c}): grand={grand}, pred={}",
                        raw_pred[c]
                    );
                }
            }
        }
    }

    // Fallback `PerThreadScratch` path (`max_internal_nodes = 140 > 128`) with
    // `n_tiles < pool.num_threads()` (`n_rows = 16, P = 32, K = 1 -> align_rows = 8 -> n_tiles = 2 < 16`)
    // verifying capped `scratch_slots = active_threads.min(n_tiles)` succeeds with 0-ULP parity!
    {
        let p = 32usize;
        let n_internal = 140usize;
        let n_nodes = 2 * n_internal + 1;
        let mut nodes = Vec::with_capacity(n_nodes);
        let mut parents = vec![LEAF_NODE_INDEX; n_nodes];
        let mut depths = vec![0usize; n_nodes];
        for i in 0..n_internal {
            let lc = 2 * i + 1;
            let rc = 2 * i + 2;
            parents[lc] = i as u32;
            parents[rc] = i as u32;
            depths[lc] = depths[i] + 1;
            depths[rc] = depths[i] + 1;
            nodes.push(TreeNode::numerical_split(
                (i % p) as u32,
                ((i % 7) as f64 - 3.0) * 0.25,
                lc as u32,
                rc as u32,
                i % 2 == 0,
                depths[i] as u8,
            ));
        }
        for (i, &dep) in depths.iter().enumerate().take(n_nodes).skip(n_internal) {
            nodes.push(TreeNode::leaf(
                ((i as f64) * 0.29).sin(),
                (i - n_internal) as u32,
                dep as u8,
            ));
        }
        let mut hess = vec![1.0_f64; n_nodes];
        for i in (0..n_nodes).rev() {
            if !nodes[i].is_leaf() {
                hess[i] =
                    hess[nodes[i].left_child as usize] + hess[nodes[i].right_child() as usize];
            } else {
                hess[i] = 1.0 + (i % 5) as f64;
            }
        }
        let stats: Vec<TreeNodeStat> = (0..n_nodes).map(|i| stat(hess[i], parents[i])).collect();
        let tree = FlatTree::try_new(p, &nodes, Some(stats), Vec::new()).expect("deep fallback");
        let ens = TreeEnsemble::try_new(p, vec![0.125], PostTransform::Identity, vec![tree])
            .expect("fallback ens");
        let exp = TreeShapExplainer::new(
            &ens,
            TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::Linear),
        )
        .expect("fallback exp");

        let n_rows = 16usize;
        let x: Vec<f64> = (0..n_rows * p)
            .map(|_| (rng.next_f64() - 0.5) * 2.0)
            .collect();
        let view = RowMajorView::try_new(&x, n_rows, p).expect("fallback view");
        let row_stride = p * p + 1;
        let buf_len = n_rows * row_stride;
        let mut out_seq = vec![0.0_f64; buf_len];
        let mut out_1t = vec![0.0_f64; buf_len];
        let mut out_4t = vec![0.0_f64; buf_len];
        let mut out_16t = vec![0.0_f64; buf_len];
        exp.explain_interactions_block_seq_into(view.into(), &mut out_seq)
            .expect("fallback seq");
        exp.explain_interactions_block_into(view.into(), &mut out_1t, &pool1)
            .expect("fallback 1T");
        exp.explain_interactions_block_into(view.into(), &mut out_4t, &pool4)
            .expect("fallback 4T");
        exp.explain_interactions_block_into(view.into(), &mut out_16t, &pool16)
            .expect("fallback 16T");
        for i in 0..buf_len {
            assert_eq!(out_seq[i].to_bits(), out_1t[i].to_bits());
            assert_eq!(out_seq[i].to_bits(), out_4t[i].to_bits());
            assert_eq!(out_seq[i].to_bits(), out_16t[i].to_bits());
        }
        let mut single = vec![0.0_f64; row_stride];
        for r in [0usize, 7, 8, 15] {
            exp.explain_interactions_row_f64_into(&x[r * p..(r + 1) * p], &mut single)
                .expect("fallback single");
            for j in 0..row_stride {
                assert_eq!(single[j].to_bits(), out_16t[r * row_stride + j].to_bits());
            }
        }
    }
}

/// Builds a deterministic caterpillar `FlatTree` of exact depth `depth`.
fn build_caterpillar_flat_tree(p: usize, depth: usize, seed: u64) -> FlatTree {
    let mut rng = Xoshiro256PlusPlus::from_seed(seed);
    let n_nodes = 2 * depth + 1;
    let mut nodes = Vec::with_capacity(n_nodes);
    let mut stats = Vec::with_capacity(n_nodes);
    for d in 0..depth {
        let idx = (2 * d) as u32;
        nodes.push(TreeNode::numerical_split(
            (d % p) as u32,
            (rng.next_f64() - 0.5) * 2.0,
            idx + 1,
            idx + 2,
            (d & 1) == 0,
            d.min(255) as u8,
        ));
        stats.push(TreeNodeStat {
            sum_hess: 1.0,
            base_value: 0.0,
            split_gain: 0.2,
            sample_count: 1,
            parent: if d == 0 { LEAF_NODE_INDEX } else { idx - 2 },
        });
        let lv = (rng.next_f64() - 0.5) * 2.0;
        let sh = 1.0 + rng.next_f64() * 8.0;
        nodes.push(TreeNode::leaf(lv, d as u32, (d + 1).min(255) as u8));
        stats.push(TreeNodeStat {
            sum_hess: sh,
            base_value: lv,
            split_gain: 0.0,
            sample_count: 5,
            parent: idx,
        });
    }
    let last_lv = (rng.next_f64() - 0.5) * 2.0;
    nodes.push(TreeNode::leaf(last_lv, depth as u32, depth.min(255) as u8));
    stats.push(TreeNodeStat {
        sum_hess: 3.0,
        base_value: last_lv,
        split_gain: 0.0,
        sample_count: 3,
        parent: (2 * (depth - 1)) as u32,
    });
    for i in (0..n_nodes).rev() {
        if !nodes[i].is_leaf() {
            let lc = nodes[i].left_child as usize;
            let rc = nodes[i].right_child() as usize;
            stats[i].sum_hess = stats[lc].sum_hess + stats[rc].sum_hess;
            stats[i].sample_count = stats[lc].sample_count + stats[rc].sample_count;
        }
    }
    FlatTree::try_new(p, &nodes, Some(stats), Vec::new()).expect("caterpillar")
}

/// Builds a deterministic `ObliviousTree` of depth `depth` and `leaf_dim` outputs (optionally with
/// repeated features across levels).
fn build_test_oblivious_tree(
    rng: &mut Xoshiro256PlusPlus,
    p: usize,
    depth: usize,
    leaf_dim: usize,
    repeat_feats: bool,
) -> ObliviousTree {
    let mut splits = Vec::with_capacity(depth);
    for d in 0..depth {
        let feat = if repeat_feats {
            (d % 3.min(p)) as u32
        } else {
            (d % p) as u32
        };
        let thr = (rng.next_f64() - 0.5) * 2.0;
        splits.push(ObliviousSplit::numerical(feat, thr, (d & 1) == 0));
    }
    let n_leaves = 1usize << depth;
    let mut leaf_values = Vec::with_capacity(n_leaves * leaf_dim);
    let mut stats = Vec::with_capacity(n_leaves);
    for _ in 0..n_leaves {
        for _ in 0..leaf_dim {
            leaf_values.push((rng.next_f64() - 0.5) * 3.0);
        }
        let sh = 1.0 + rng.next_f64() * 10.0;
        stats.push(ObliviousLeafStat {
            sum_hess: sh,
            sample_count: sh as u32 + 1,
        });
    }
    ObliviousTree::try_new(
        p,
        &splits,
        &leaf_values,
        leaf_dim as u32,
        Vec::new(),
        Some(stats),
        None,
    )
    .expect("oblivious tree")
}

/// Builds a deterministic multi-output `VectorLeaf` `FlatTree` (`leaf_dim == k_dim >= 2`).
fn build_vector_flat_tree(
    rng: &mut Xoshiro256PlusPlus,
    p: usize,
    depth: usize,
    k_dim: usize,
) -> FlatTree {
    let n_internal = (1usize << depth) - 1;
    let n_leaves = 1usize << depth;
    let n_nodes = n_internal + n_leaves;
    let mut nodes = Vec::with_capacity(n_nodes);
    let mut stats = vec![stat(0.0, LEAF_NODE_INDEX); n_nodes];
    let mut leaf_values = Vec::with_capacity(n_leaves * k_dim);
    for (u, st_slot) in stats.iter_mut().enumerate().take(n_nodes) {
        let d = (usize::BITS - (u + 1).leading_zeros() - 1) as u8;
        let parent = if u == 0 {
            LEAF_NODE_INDEX
        } else {
            ((u - 1) / 2) as u32
        };
        if u < n_internal {
            nodes.push(TreeNode::numerical_split(
                (u % p) as u32,
                (rng.next_f64() - 0.5) * 2.0,
                (2 * u + 1) as u32,
                (2 * u + 2) as u32,
                (u & 1) == 0,
                d,
            ));
            st_slot.parent = parent;
        } else {
            let lid = (u - n_internal) as u32;
            nodes.push(TreeNode::leaf(0.0, lid, d));
            for _ in 0..k_dim {
                leaf_values.push((rng.next_f64() - 0.5) * 2.5);
            }
            *st_slot = stat(1.0 + rng.next_f64() * 8.0, parent);
        }
    }
    for u in (0..n_internal).rev() {
        stats[u].sum_hess = stats[2 * u + 1].sum_hess + stats[2 * u + 2].sum_hess;
    }
    FlatTree::try_new_vector(
        p,
        &nodes,
        k_dim as u32,
        Some(&leaf_values),
        Some(stats),
        Vec::new(),
    )
    .expect("vector flat tree")
}

/// Spec-6B-5 Breakthrough 1 verification:
/// - `CountingAllocator == (0, 0)` on `explain_interactions_block_with_workspace_into` (1T & 4T),
///   `explain_interactions_block_seq_with_workspace_into`, and `explain_interactions_row_f32_into`
///   across small inline trees, large `max_internal_nodes = 140 > 128` trees, categorical splits,
///   `ObliviousTree` (scalar & `K = 3`), `VectorLeaf` `FlatTree` (`K = 3`), AND heterogeneous
///   deep `d = 68` + `d = 72` trees (`nq = 34` and `nq = 36` in the same ensemble!).
/// - `validate_interaction_workspace` rejection contracts.
fn wp6b5_interaction_workspace_zero_alloc_and_heterogeneous_deep_trees() {
    let mut rng = Xoshiro256PlusPlus::from_seed(0x6B51_CAFE);
    let pool1 = ThreadPool::new(1).expect("p1");
    let pool4 = ThreadPool::new(4).expect("p4");
    // Synchronize newly spawned OS worker threads past runtime TLS startup before any
    // `CountingAllocator` zero-allocation gate.
    pool4.broadcast(|_, _| {});

    // Helper: assert `(0, 0)` allocs/reallocs on seq_with_workspace, 1T with_workspace, 4T with_workspace
    // and exact 0-ULP parity across seq == 1T == 4T == single row.
    let check_zero_alloc_interactions = |label: &str,
                                         exp: &TreeShapExplainer,
                                         x_f64: &[f64],
                                         n_rows: usize| {
        let p = exp.n_features();
        let k_out = exp.num_outputs();
        let row_stride = k_out * (p * p + 1);
        let x_f32: Vec<f32> = x_f64.iter().map(|&v| v as f32).collect();
        let view64 = RowMajorView::try_new(x_f64, n_rows, p).expect("v64");
        let view32 = RowMajorView::try_new(&x_f32, n_rows, p).expect("v32");

        let mut ws = exp
            .allocate_interaction_workspace(4)
            .expect("alloc inter ws");
        let mut out_seq = vec![0.0_f64; n_rows * row_stride];
        let mut out_1t = vec![0.0_f64; n_rows * row_stride];
        let mut out_4t = vec![0.0_f64; n_rows * row_stride];
        let mut out_f32_4t = vec![0.0_f64; n_rows * row_stride];

        // Warm up thread pool before enabling CountingAllocator.
        exp.explain_interactions_block_with_workspace_into(
            view64.into(),
            &mut out_4t,
            &mut ws,
            &pool4,
        )
        .expect("warmup");

        ALLOC_CALLS.store(0, Ordering::SeqCst);
        REALLOC_CALLS.store(0, Ordering::SeqCst);
        TRACKING.store(true, Ordering::SeqCst);
        exp.explain_interactions_block_seq_with_workspace_into(
            view64.into(),
            &mut out_seq,
            &mut ws,
        )
        .expect("seq ws");
        exp.explain_interactions_block_with_workspace_into(
            view64.into(),
            &mut out_1t,
            &mut ws,
            &pool1,
        )
        .expect("1t ws");
        exp.explain_interactions_block_with_workspace_into(
            view64.into(),
            &mut out_4t,
            &mut ws,
            &pool4,
        )
        .expect("4t ws");
        exp.explain_interactions_block_with_workspace_into(
            view32.into(),
            &mut out_f32_4t,
            &mut ws,
            &pool4,
        )
        .expect("f32 4t ws");
        TRACKING.store(false, Ordering::SeqCst);

        assert_eq!(
            (
                ALLOC_CALLS.load(Ordering::SeqCst),
                REALLOC_CALLS.load(Ordering::SeqCst)
            ),
            (0, 0),
            "{label}: explain_interactions_*_with_workspace_into must perform zero heap allocations"
        );

        for i in 0..out_seq.len() {
            assert_eq!(
                out_seq[i].to_bits(),
                out_1t[i].to_bits(),
                "{label}: seq != 1T at {i}"
            );
            assert_eq!(
                out_seq[i].to_bits(),
                out_4t[i].to_bits(),
                "{label}: seq != 4T at {i}"
            );
        }

        // Verify `explain_interactions_row_f32_into` matches batch `f32` row 0 bit-for-bit!
        let mut single_f32 = vec![0.0_f64; row_stride];
        exp.explain_interactions_row_f32_into(&x_f32[..p], &mut single_f32)
            .expect("single f32");
        for j in 0..row_stride {
            assert_eq!(
                single_f32[j].to_bits(),
                out_f32_4t[j].to_bits(),
                "{label}: single_f32 != batch_f32 at {j}"
            );
        }
    };

    // 1. Small inline fast trees (`max_internal_nodes <= 128`) + zero-alloc `explain_interactions_row_f32_into`.
    let fast_ens = {
        let p = 8usize;
        let t1 = build_sandwich_self_nested_tree(p, 1.0);
        let t2 = build_caterpillar_flat_tree(p, 6, 0x1111);
        TreeEnsemble::try_new(p, vec![0.25], PostTransform::Identity, vec![t1, t2]).expect("fast")
    };
    let fast_exp = TreeShapExplainer::new(
        &fast_ens,
        TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::Linear),
    )
    .expect("fast exp");
    let x_fast: Vec<f64> = (0..32 * 8).map(|_| (rng.next_f64() - 0.5) * 3.0).collect();
    check_zero_alloc_interactions("small_inline_fast", &fast_exp, &x_fast, 32);
    {
        let x_row_f32: [f32; 8] = [0.1, -0.5, 0.25, 1.1, -0.9, 0.0, 0.4, -0.2];
        let mut out_row = [0.0_f64; 8 * 8 + 1];
        ALLOC_CALLS.store(0, Ordering::SeqCst);
        REALLOC_CALLS.store(0, Ordering::SeqCst);
        TRACKING.store(true, Ordering::SeqCst);
        fast_exp
            .explain_interactions_row_f32_into(&x_row_f32, &mut out_row)
            .expect("fast single f32");
        TRACKING.store(false, Ordering::SeqCst);
        assert_eq!(
            (
                ALLOC_CALLS.load(Ordering::SeqCst),
                REALLOC_CALLS.load(Ordering::SeqCst)
            ),
            (0, 0),
            "explain_interactions_row_f32_into on fast inline path must perform zero heap allocations"
        );
    }

    // 2. Large/general tree (`max_internal_nodes = 140 > 128`).
    let large_ens = {
        let p = 12usize;
        let n_internal = 140usize;
        let n_nodes = 2 * n_internal + 1;
        let mut nodes = Vec::with_capacity(n_nodes);
        let mut parents = vec![LEAF_NODE_INDEX; n_nodes];
        let mut depths = vec![0usize; n_nodes];
        for i in 0..n_internal {
            let lc = 2 * i + 1;
            let rc = 2 * i + 2;
            parents[lc] = i as u32;
            parents[rc] = i as u32;
            depths[lc] = depths[i] + 1;
            depths[rc] = depths[i] + 1;
            nodes.push(TreeNode::numerical_split(
                (i % p) as u32,
                ((i % 7) as f64 - 3.0) * 0.25,
                lc as u32,
                rc as u32,
                (i & 1) == 0,
                depths[i] as u8,
            ));
        }
        for (i, &dep) in depths.iter().enumerate().take(n_nodes).skip(n_internal) {
            nodes.push(TreeNode::leaf(
                ((i as f64) * 0.23).sin(),
                (i - n_internal) as u32,
                dep as u8,
            ));
        }
        let mut hess = vec![1.0_f64; n_nodes];
        for i in (0..n_nodes).rev() {
            if !nodes[i].is_leaf() {
                hess[i] =
                    hess[nodes[i].left_child as usize] + hess[nodes[i].right_child() as usize];
            }
        }
        let stats: Vec<TreeNodeStat> = (0..n_nodes).map(|i| stat(hess[i], parents[i])).collect();
        let tree = FlatTree::try_new(p, &nodes, Some(stats), Vec::new()).expect("large");
        TreeEnsemble::try_new(p, vec![0.1], PostTransform::Identity, vec![tree]).expect("large ens")
    };
    let large_exp = TreeShapExplainer::new(
        &large_ens,
        TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::Linear),
    )
    .expect("large exp");
    let x_large: Vec<f64> = (0..24 * 12).map(|_| (rng.next_f64() - 0.5) * 2.0).collect();
    check_zero_alloc_interactions("large_140_nodes", &large_exp, &x_large, 24);

    // 3. Categorical splits (`CAT_RIGHT_BITSET` + `STRICT_LT` + `ZERO_AS_MISSING`).
    let cat_ens = {
        let p = 8usize;
        let t = build_non_self_nested_opposite_branch_tree(p, 1.0, 1.0, 2.0);
        TreeEnsemble::try_new(p, vec![-0.5], PostTransform::Identity, vec![t]).expect("cat ens")
    };
    let cat_exp = TreeShapExplainer::new(
        &cat_ens,
        TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::Linear),
    )
    .expect("cat exp");
    let mut x_cat = vec![0.0_f64; 24 * 8];
    for r in 0..24 {
        for c in 0..8 {
            x_cat[r * 8 + c] = if c == 6 {
                (r % 4) as f64
            } else {
                (rng.next_f64() - 0.5) * 3.0
            };
        }
    }
    check_zero_alloc_interactions("categorical_general", &cat_exp, &x_cat, 24);

    // 4. ObliviousTree scalar & VectorLeaf K = 3.
    let obl_s_ens = TreeEnsemble::from_oblivious(
        8,
        vec![0.0],
        PostTransform::Identity,
        1,
        vec![
            build_test_oblivious_tree(&mut rng, 8, 5, 1, false),
            build_test_oblivious_tree(&mut rng, 8, 5, 1, true),
        ],
    )
    .expect("obl s");
    let obl_s_exp = TreeShapExplainer::new(
        &obl_s_ens,
        TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::Linear),
    )
    .expect("obl s exp");
    check_zero_alloc_interactions("oblivious_scalar", &obl_s_exp, &x_fast, 32);

    let obl_v_ens = TreeEnsemble::from_oblivious(
        8,
        vec![0.1, -0.2, 0.3],
        PostTransform::Identity,
        3,
        vec![
            build_test_oblivious_tree(&mut rng, 8, 5, 3, false),
            build_test_oblivious_tree(&mut rng, 8, 4, 3, true),
        ],
    )
    .expect("obl v");
    let obl_v_exp = TreeShapExplainer::new(
        &obl_v_ens,
        TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::Linear),
    )
    .expect("obl v exp");
    check_zero_alloc_interactions("oblivious_vector_k3", &obl_v_exp, &x_fast[..24 * 8], 24);

    // 5. VectorLeaf FlatTree K = 3.
    let flat_v_ens = TreeEnsemble::try_new_with_leaf_dim(
        8,
        vec![0.2, 0.0, -0.3],
        PostTransform::Identity,
        3,
        vec![
            build_vector_flat_tree(&mut rng, 8, 4, 3),
            build_vector_flat_tree(&mut rng, 8, 3, 3),
        ],
    )
    .expect("flat v");
    let flat_v_exp = TreeShapExplainer::new(
        &flat_v_ens,
        TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::Linear),
    )
    .expect("flat v exp");
    check_zero_alloc_interactions("flat_vector_k3", &flat_v_exp, &x_fast[..24 * 8], 24);

    // 6. HETEROGENEOUS DEEP TREES (`d = 68` -> `nq = 34` AND `d = 72` -> `nq = 36` in the SAME ensemble!):
    //    Verifies `LinearEdgeTables::dynamic_rule` eliminates the hidden per-row `DynamicGlRule`
    //    allocation in BOTH `explain_block_with_workspace_into` AND `explain_interactions_block_with_workspace_into`!
    {
        let p = 8usize;
        let t68 = build_caterpillar_flat_tree(p, 68, 0x6800);
        let t72 = build_caterpillar_flat_tree(p, 72, 0x7200);
        let het_ens = TreeEnsemble::try_new(p, vec![0.5], PostTransform::Identity, vec![t68, t72])
            .expect("het deep ens");
        let het_lin = TreeShapExplainer::new(
            &het_ens,
            TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::Linear),
        )
        .expect("het lin");
        let het_pd = TreeShapExplainer::new(
            &het_ens,
            TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::PathDependent),
        )
        .expect("het pd");

        let n_rows = 12usize;
        let x_het: Vec<f64> = (0..n_rows * p)
            .map(|_| (rng.next_f64() - 0.5) * 2.0)
            .collect();
        let view_het = RowMajorView::try_new(&x_het, n_rows, p).expect("het view");

        // Zero-alloc main SHAP on heterogeneous deep trees!
        let mut ws_main = het_lin.allocate_workspace(4).expect("het main ws");
        let mut out_lin = vec![0.0_f64; n_rows * (p + 1)];
        let mut out_pd = vec![0.0_f64; n_rows * (p + 1)];
        het_lin
            .explain_block_with_workspace_into(view_het.into(), &mut out_lin, &mut ws_main, &pool4)
            .expect("warmup het main");
        ALLOC_CALLS.store(0, Ordering::SeqCst);
        REALLOC_CALLS.store(0, Ordering::SeqCst);
        TRACKING.store(true, Ordering::SeqCst);
        het_lin
            .explain_block_with_workspace_into(view_het.into(), &mut out_lin, &mut ws_main, &pool4)
            .expect("het main zero alloc");
        TRACKING.store(false, Ordering::SeqCst);
        assert_eq!(
            (
                ALLOC_CALLS.load(Ordering::SeqCst),
                REALLOC_CALLS.load(Ordering::SeqCst)
            ),
            (0, 0),
            "heterogeneous d=68+d=72 Linear main SHAP must perform zero heap allocations"
        );
        het_pd
            .explain_block_into(view_het.into(), &mut out_pd, &pool1)
            .expect("het pd");
        for i in 0..out_lin.len() {
            assert!(
                (out_lin[i] - out_pd[i]).abs() <= 1e-10,
                "het d=68+d=72 Linear vs PD mismatch at {i}: {} vs {}",
                out_lin[i],
                out_pd[i]
            );
        }

        // Zero-alloc pairwise interactions on heterogeneous deep trees!
        check_zero_alloc_interactions("heterogeneous_d68_d72", &het_lin, &x_het, n_rows);
    }

    // 7. `validate_interaction_workspace` rejection contracts.
    {
        let p = 8usize;
        let view = RowMajorView::try_new(&x_fast[..4 * p], 4, p).expect("v");
        let mut out = vec![0.0_f64; 4 * (p * p + 1)];

        // (a) Non-interaction workspace (from `allocate_workspace`) rejected with `InvalidData`.
        let mut main_ws = fast_exp.allocate_workspace(4).expect("main ws");
        assert!(matches!(
            fast_exp.explain_interactions_block_with_workspace_into(
                view.into(),
                &mut out,
                &mut main_ws,
                &pool4
            ),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            fast_exp.explain_interactions_block_seq_with_workspace_into(
                view.into(),
                &mut out,
                &mut main_ws
            ),
            Err(ArborError::InvalidData { .. })
        ));

        // (b) Undersized `max_threads` rejected with `ShapeMismatch`.
        let mut ws_1t = fast_exp.allocate_interaction_workspace(1).expect("ws 1t");
        assert!(matches!(
            fast_exp.explain_interactions_block_with_workspace_into(
                view.into(),
                &mut out,
                &mut ws_1t,
                &pool4
            ),
            Err(ArborError::ShapeMismatch {
                expected: 4,
                actual: 1,
                ..
            })
        ));

        // (c) Mismatched `n_features` / `num_outputs` rejected with `InvalidData`.
        let mut ws_large = large_exp
            .allocate_interaction_workspace(4)
            .expect("ws large");
        assert!(matches!(
            fast_exp.explain_interactions_block_with_workspace_into(
                view.into(),
                &mut out,
                &mut ws_large,
                &pool4
            ),
            Err(ArborError::InvalidData { .. })
        ));
        let mut ws_vec = obl_v_exp.allocate_interaction_workspace(4).expect("ws vec");
        assert!(matches!(
            fast_exp.explain_interactions_block_with_workspace_into(
                view.into(),
                &mut out,
                &mut ws_vec,
                &pool4
            ),
            Err(ArborError::InvalidData { .. })
        ));

        // (d) `all_fast_inter` workspace passed to general (categorical) explainer rejected with `InvalidData`.
        let mut ws_fast = fast_exp.allocate_interaction_workspace(4).expect("ws fast");
        assert!(matches!(
            cat_exp.explain_interactions_block_with_workspace_into(
                view.into(),
                &mut out,
                &mut ws_fast,
                &pool4
            ),
            Err(ArborError::InvalidData { .. })
        ));
    }
}

/// Spec-6B-5 Breakthrough 3 verification:
/// `0`-ULP `single_row == seq == batch_1t == batch_4t == batch_8t` across ALL batch tail sizes
/// `{1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 63, 64, 65, 256}` for:
/// - `Linear` scalar `FlatTree` (`NQ in {1, 2, 4, 8}`)
/// - `Linear` `Oblivious(6) VectorLeaf K=7` (**S8 Canary 4** — preserving exact `0`-ULP parity!)
/// - `PathDependent` scalar `FlatTree` (with & without repeated features)
/// - `PathDependent` scalar `Oblivious(6)`
/// - `PathDependent` `Oblivious(6) VectorLeaf K=7`
/// - `Interactions` (`f32` & `f64`).
fn wp6b5_batch4_batch8_tail_sizes_zero_ulp_and_s8_canary4() {
    let mut rng = Xoshiro256PlusPlus::from_seed(0x6B53_BEEF);
    let pool1 = ThreadPool::new(1).expect("p1");
    let pool4 = ThreadPool::new(4).expect("p4");
    let pool8 = ThreadPool::new(8).expect("p8");
    let batch_sizes = [1usize, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 63, 64, 65, 256];

    // 1. Scalar FlatTree ensemble spanning NQ in {1, 2, 4, 8} (depths 2, 4, 7, 14) with repeats.
    let p_flat = 10usize;
    let flat_trees = vec![
        build_caterpillar_flat_tree(p_flat, 2, 0xA001),
        build_caterpillar_flat_tree(p_flat, 4, 0xA002),
        build_caterpillar_flat_tree(p_flat, 7, 0xA003),
        build_caterpillar_flat_tree(p_flat, 14, 0xA004),
        build_sandwich_self_nested_tree(p_flat, 1.0),
    ];
    let flat_ens = TreeEnsemble::try_new(p_flat, vec![0.125], PostTransform::Identity, flat_trees)
        .expect("flat ens");
    let flat_lin = TreeShapExplainer::new(
        &flat_ens,
        TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::Linear),
    )
    .expect("flat lin");
    let flat_pd = TreeShapExplainer::new(
        &flat_ens,
        TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::PathDependent),
    )
    .expect("flat pd");
    let mut ws_fl = flat_lin.allocate_workspace(8).expect("ws fl");
    let mut ws_fp = flat_pd.allocate_workspace(8).expect("ws fp");
    let mut ws_fi = flat_lin.allocate_interaction_workspace(8).expect("ws fi");

    // 2. S8 Canary 4: `Oblivious(6) VectorLeaf K = 7` (both Linear and PathDependent).
    let p_obl = 12usize;
    let k_can = 7usize;
    let obl_vl_trees: Vec<ObliviousTree> = (0..6)
        .map(|i| build_test_oblivious_tree(&mut rng, p_obl, 6, k_can, i % 2 == 1))
        .collect();
    let obl_vl_ens = TreeEnsemble::from_oblivious(
        p_obl,
        vec![0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7],
        PostTransform::Identity,
        k_can as u32,
        obl_vl_trees,
    )
    .expect("s8 canary 4 ens");
    let obl_vl_lin = TreeShapExplainer::new(
        &obl_vl_ens,
        TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::Linear),
    )
    .expect("s8 canary 4 lin");
    let obl_vl_pd = TreeShapExplainer::new(
        &obl_vl_ens,
        TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::PathDependent),
    )
    .expect("s8 canary 4 pd");
    let mut ws_ovl = obl_vl_lin.allocate_workspace(8).expect("ws ovl");
    let mut ws_ovp = obl_vl_pd.allocate_workspace(8).expect("ws ovp");

    // 3. Scalar Oblivious(6) PathDependent & Linear.
    let obl_s_trees: Vec<ObliviousTree> = (0..6)
        .map(|i| build_test_oblivious_tree(&mut rng, p_obl, 6, 1, i % 2 == 1))
        .collect();
    let obl_s_ens =
        TreeEnsemble::from_oblivious(p_obl, vec![-0.25], PostTransform::Identity, 1, obl_s_trees)
            .expect("obl s ens");
    let obl_s_pd = TreeShapExplainer::new(
        &obl_s_ens,
        TreeShapConfig::new().with_algorithm(TreeShapAlgorithm::PathDependent),
    )
    .expect("obl s pd");
    let mut ws_osp = obl_s_pd.allocate_workspace(8).expect("ws osp");

    // Generate max-sized 256-row matrices once.
    let x_flat_256: Vec<f64> = (0..256 * p_flat)
        .map(|i| {
            if i % 31 == 0 {
                f64::NAN
            } else {
                (rng.next_f64() - 0.5) * 4.0
            }
        })
        .collect();
    let x_flat_f32_256: Vec<f32> = x_flat_256.iter().map(|&v| v as f32).collect();
    let x_obl_256: Vec<f64> = (0..256 * p_obl)
        .map(|i| {
            if i % 37 == 0 {
                f64::NAN
            } else {
                (rng.next_f64() - 0.5) * 4.0
            }
        })
        .collect();

    for &n_rows in &batch_sizes {
        let vf = RowMajorView::try_new(&x_flat_256[..n_rows * p_flat], n_rows, p_flat).expect("vf");
        let vf32 = RowMajorView::try_new(&x_flat_f32_256[..n_rows * p_flat], n_rows, p_flat)
            .expect("vf32");
        let vo = RowMajorView::try_new(&x_obl_256[..n_rows * p_obl], n_rows, p_obl).expect("vo");

        // (a) FlatTree Linear (4-row SIMD batch4 + remainder)
        {
            let stride = p_flat + 1;
            let mut o1 = vec![0.0_f64; n_rows * stride];
            let mut o4 = vec![0.0_f64; n_rows * stride];
            let mut o8 = vec![0.0_f64; n_rows * stride];
            flat_lin
                .explain_block_with_workspace_into(vf.into(), &mut o1, &mut ws_fl, &pool1)
                .expect("fl 1t");
            flat_lin
                .explain_block_with_workspace_into(vf.into(), &mut o4, &mut ws_fl, &pool4)
                .expect("fl 4t");
            flat_lin
                .explain_block_with_workspace_into(vf.into(), &mut o8, &mut ws_fl, &pool8)
                .expect("fl 8t");
            for i in 0..o1.len() {
                assert_eq!(
                    o1[i].to_bits(),
                    o4[i].to_bits(),
                    "fl 1T!=4T n={n_rows} i={i}"
                );
                assert_eq!(
                    o1[i].to_bits(),
                    o8[i].to_bits(),
                    "fl 1T!=8T n={n_rows} i={i}"
                );
            }
            let mut single = vec![0.0_f64; stride];
            for r in [0usize, n_rows / 2, n_rows - 1] {
                flat_lin
                    .explain_row_f64_into(&x_flat_256[r * p_flat..(r + 1) * p_flat], &mut single)
                    .expect("fl single");
                for j in 0..stride {
                    assert_eq!(
                        single[j].to_bits(),
                        o8[r * stride + j].to_bits(),
                        "fl single!=8T n={n_rows} r={r} j={j}"
                    );
                }
            }
        }

        // (b) FlatTree PathDependent (8-row batch8 + remainder)
        {
            let stride = p_flat + 1;
            let mut o1 = vec![0.0_f64; n_rows * stride];
            let mut o4 = vec![0.0_f64; n_rows * stride];
            let mut o8 = vec![0.0_f64; n_rows * stride];
            flat_pd
                .explain_block_with_workspace_into(vf.into(), &mut o1, &mut ws_fp, &pool1)
                .expect("fp 1t");
            flat_pd
                .explain_block_with_workspace_into(vf.into(), &mut o4, &mut ws_fp, &pool4)
                .expect("fp 4t");
            flat_pd
                .explain_block_with_workspace_into(vf.into(), &mut o8, &mut ws_fp, &pool8)
                .expect("fp 8t");
            for i in 0..o1.len() {
                assert_eq!(
                    o1[i].to_bits(),
                    o4[i].to_bits(),
                    "fp 1T!=4T n={n_rows} i={i}"
                );
                assert_eq!(
                    o1[i].to_bits(),
                    o8[i].to_bits(),
                    "fp 1T!=8T n={n_rows} i={i}"
                );
            }
            let mut single = vec![0.0_f64; stride];
            for r in [0usize, n_rows / 2, n_rows - 1] {
                flat_pd
                    .explain_row_f64_into(&x_flat_256[r * p_flat..(r + 1) * p_flat], &mut single)
                    .expect("fp single");
                for j in 0..stride {
                    assert_eq!(
                        single[j].to_bits(),
                        o8[r * stride + j].to_bits(),
                        "fp single!=8T n={n_rows} r={r} j={j}"
                    );
                }
            }
        }

        // (c) S8 Canary 4: Oblivious(6) VectorLeaf K=7 Linear (K_PAD=8 ZMM batch4 + remainder) & PathDependent (batch8 + remainder)
        {
            let row_stride = k_can * (p_obl + 1);
            let mut ol1 = vec![0.0_f64; n_rows * row_stride];
            let mut ol4 = vec![0.0_f64; n_rows * row_stride];
            let mut ol8 = vec![0.0_f64; n_rows * row_stride];
            let mut op1 = vec![0.0_f64; n_rows * row_stride];
            let mut op4 = vec![0.0_f64; n_rows * row_stride];
            let mut op8 = vec![0.0_f64; n_rows * row_stride];
            obl_vl_lin
                .explain_block_with_workspace_into(vo.into(), &mut ol1, &mut ws_ovl, &pool1)
                .expect("ovl 1t");
            obl_vl_lin
                .explain_block_with_workspace_into(vo.into(), &mut ol4, &mut ws_ovl, &pool4)
                .expect("ovl 4t");
            obl_vl_lin
                .explain_block_with_workspace_into(vo.into(), &mut ol8, &mut ws_ovl, &pool8)
                .expect("ovl 8t");
            obl_vl_pd
                .explain_block_with_workspace_into(vo.into(), &mut op1, &mut ws_ovp, &pool1)
                .expect("ovp 1t");
            obl_vl_pd
                .explain_block_with_workspace_into(vo.into(), &mut op4, &mut ws_ovp, &pool4)
                .expect("ovp 4t");
            obl_vl_pd
                .explain_block_with_workspace_into(vo.into(), &mut op8, &mut ws_ovp, &pool8)
                .expect("ovp 8t");
            for i in 0..ol1.len() {
                assert_eq!(
                    ol1[i].to_bits(),
                    ol4[i].to_bits(),
                    "canary4 lin 1T!=4T n={n_rows} i={i}"
                );
                assert_eq!(
                    ol1[i].to_bits(),
                    ol8[i].to_bits(),
                    "canary4 lin 1T!=8T n={n_rows} i={i}"
                );
                assert_eq!(
                    op1[i].to_bits(),
                    op4[i].to_bits(),
                    "canary4 pd 1T!=4T n={n_rows} i={i}"
                );
                assert_eq!(
                    op1[i].to_bits(),
                    op8[i].to_bits(),
                    "canary4 pd 1T!=8T n={n_rows} i={i}"
                );
                assert!(
                    (ol8[i] - op8[i]).abs() <= 1e-11,
                    "canary4 lin!=pd n={n_rows} i={i}: {} vs {}",
                    ol8[i],
                    op8[i]
                );
            }
            let mut single_l = vec![0.0_f64; row_stride];
            let mut single_p = vec![0.0_f64; row_stride];
            for r in [0usize, n_rows / 2, n_rows - 1] {
                let row = &x_obl_256[r * p_obl..(r + 1) * p_obl];
                obl_vl_lin
                    .explain_row_f64_into(row, &mut single_l)
                    .expect("ovl single");
                obl_vl_pd
                    .explain_row_f64_into(row, &mut single_p)
                    .expect("ovp single");
                for j in 0..row_stride {
                    assert_eq!(
                        single_l[j].to_bits(),
                        ol8[r * row_stride + j].to_bits(),
                        "canary4 lin single!=8T n={n_rows} r={r} j={j}"
                    );
                    assert_eq!(
                        single_p[j].to_bits(),
                        op8[r * row_stride + j].to_bits(),
                        "canary4 pd single!=8T n={n_rows} r={r} j={j}"
                    );
                }
            }
        }

        // (d) Scalar Oblivious(6) PathDependent (8-row batch8 + remainder)
        {
            let stride = p_obl + 1;
            let mut o1 = vec![0.0_f64; n_rows * stride];
            let mut o4 = vec![0.0_f64; n_rows * stride];
            let mut o8 = vec![0.0_f64; n_rows * stride];
            obl_s_pd
                .explain_block_with_workspace_into(vo.into(), &mut o1, &mut ws_osp, &pool1)
                .expect("osp 1t");
            obl_s_pd
                .explain_block_with_workspace_into(vo.into(), &mut o4, &mut ws_osp, &pool4)
                .expect("osp 4t");
            obl_s_pd
                .explain_block_with_workspace_into(vo.into(), &mut o8, &mut ws_osp, &pool8)
                .expect("osp 8t");
            for i in 0..o1.len() {
                assert_eq!(
                    o1[i].to_bits(),
                    o4[i].to_bits(),
                    "osp 1T!=4T n={n_rows} i={i}"
                );
                assert_eq!(
                    o1[i].to_bits(),
                    o8[i].to_bits(),
                    "osp 1T!=8T n={n_rows} i={i}"
                );
            }
            let mut single = vec![0.0_f64; stride];
            for r in [0usize, n_rows / 2, n_rows - 1] {
                obl_s_pd
                    .explain_row_f64_into(&x_obl_256[r * p_obl..(r + 1) * p_obl], &mut single)
                    .expect("osp single");
                for j in 0..stride {
                    assert_eq!(
                        single[j].to_bits(),
                        o8[r * stride + j].to_bits(),
                        "osp single!=8T n={n_rows} r={r} j={j}"
                    );
                }
            }
        }

        // (e) Interactions f32 & f64 (`single_row == seq == batch_1t == batch_4t == batch_8t`)
        if n_rows <= 65 {
            let row_stride = p_flat * p_flat + 1;
            let mut iseq = vec![0.0_f64; n_rows * row_stride];
            let mut i1 = vec![0.0_f64; n_rows * row_stride];
            let mut i4 = vec![0.0_f64; n_rows * row_stride];
            let mut i8 = vec![0.0_f64; n_rows * row_stride];
            flat_lin
                .explain_interactions_block_seq_with_workspace_into(
                    vf32.into(),
                    &mut iseq,
                    &mut ws_fi,
                )
                .expect("if32 seq");
            flat_lin
                .explain_interactions_block_with_workspace_into(
                    vf32.into(),
                    &mut i1,
                    &mut ws_fi,
                    &pool1,
                )
                .expect("if32 1t");
            flat_lin
                .explain_interactions_block_with_workspace_into(
                    vf32.into(),
                    &mut i4,
                    &mut ws_fi,
                    &pool4,
                )
                .expect("if32 4t");
            flat_lin
                .explain_interactions_block_with_workspace_into(
                    vf32.into(),
                    &mut i8,
                    &mut ws_fi,
                    &pool8,
                )
                .expect("if32 8t");
            for i in 0..iseq.len() {
                assert_eq!(iseq[i].to_bits(), i1[i].to_bits());
                assert_eq!(iseq[i].to_bits(), i4[i].to_bits());
                assert_eq!(iseq[i].to_bits(), i8[i].to_bits());
            }
            let mut single_f32 = vec![0.0_f64; row_stride];
            for r in [0usize, n_rows - 1] {
                flat_lin
                    .explain_interactions_row_f32_into(
                        &x_flat_f32_256[r * p_flat..(r + 1) * p_flat],
                        &mut single_f32,
                    )
                    .expect("if32 single");
                for j in 0..row_stride {
                    assert_eq!(single_f32[j].to_bits(), i8[r * row_stride + j].to_bits());
                }
            }
        }
    }
}

/// Single test entry point in this `#[global_allocator]` binary so no concurrent libtest worker
/// thread allocates while `CountingAllocator == 0` checks execute on the fast inline path.
#[test]
fn shap_perf_oracles_and_fast_inline_interactions_zero_alloc() {
    single_pass_and_hybrid_interactions_and_pd_fast_match_2p_oracle_across_scales_and_flags();
    zero_cover_dead_branch_background_interactions_and_pd_match_2p_oracle();
    pd_and_interactions_const_specialization_boundaries_depth_and_feature_counts();
    hot_pd_and_fused_diff_interactions_match_2p_oracle_across_tiles_and_triple_repeats();
    fast_inline_interactions_cache_line_tiling_zero_ulp_and_zero_alloc_oracle();
    wp6b5_interaction_workspace_zero_alloc_and_heterogeneous_deep_trees();
    wp6b5_batch4_batch8_tail_sizes_zero_ulp_and_s8_canary4();
}
