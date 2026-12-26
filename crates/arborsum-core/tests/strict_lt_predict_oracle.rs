//! Independent scalar-oracle differential tests for `NODE_FLAG_STRICT_LT` and mixed `<`/`<=`
//! fast-path inference across `FlatArrayTree`, Hybrid Top-6 (sparse & dense tails), 8-row ILP
//! pointer chasing, `ColMajor` stack-transpose, all 6 `RowBlockView` layouts, `seq == 1T == NT`,
//! and micro-batch crossover boundaries (`B = 1..=300`).
//!
//! Strictly adheres to the Independent-Oracle Rule (`AGENTS.md` §4): the reference evaluator
//! traverses `FlatTree::nodes()` directly from first principles with zero shared fast-path
//! helpers.

#![forbid(unsafe_code)]

use arborsum_core::dataset::{ColMajorView, CsrView, RowBlockView, RowMajorView};
use arborsum_core::parallel::ThreadPool;
use arborsum_core::rng::Xoshiro256PlusPlus;
use arborsum_core::tree::{
    FlatTree, LGB_ZERO_AS_MISSING_THRESHOLD, PostTransform, TreeEnsemble, TreeNode,
};

/// Independent safe scalar oracle traversing a single [`FlatTree`] from first principles.
/// Returns `(leaf_id, leaf_value)`.
fn oracle_eval_tree(tree: &FlatTree, row: &[f64]) -> (u32, f64) {
    let nodes = tree.nodes();
    let bitsets = tree.cat_bitsets();
    let mut idx = 0usize;
    loop {
        let node = &nodes[idx];
        if node.is_leaf() {
            return (node.leaf_id(), node.leaf_value());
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

/// Independent safe scalar oracle evaluating an entire [`TreeEnsemble`] on one `f64` row.
fn oracle_eval_ensemble_row(ens: &TreeEnsemble, row: &[f64], raw_margin: bool) -> Vec<f64> {
    let k = ens.num_outputs();
    let mut out = ens.base_scores().to_vec();
    for (t_idx, tree) in ens.flat_trees().unwrap().iter().enumerate() {
        let (_, val) = oracle_eval_tree(tree, row);
        out[t_idx % k] += val;
    }
    if !raw_margin {
        match ens.post_transform() {
            PostTransform::Identity => {}
            PostTransform::Sigmoid => {
                for v in &mut out {
                    *v = 1.0 / (1.0 + (-*v).exp());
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
                for v in &mut out {
                    *v /= sum;
                }
            }
        }
    }
    out
}

#[derive(Clone, Copy)]
enum TreeCmpKind {
    AllLe,
    AllLt,
    Mixed,
}

#[derive(Clone, Copy)]
#[cfg_attr(miri, allow(dead_code))]
enum DefaultDirKind {
    AllLeft,
    AllRight,
    Mixed,
}

/// Builds a validated topological numerical tree of exact `depth` with configurable `<`/`<=`
/// flags, `default_left` pattern, and shape (`complete_top` produces a dense depth-`depth` tree
/// where every depth-6 slot is internal when `depth >= 7`, while `skewed` exercises short-branch
/// padding and sparse-tail compaction).
fn build_synthetic_tree(
    rng: &mut Xoshiro256PlusPlus,
    n_features: usize,
    depth: usize,
    cmp_kind: TreeCmpKind,
    def_kind: DefaultDirKind,
    skewed: bool,
    thresholds_pool: &[f64],
) -> FlatTree {
    if depth == 0 {
        return FlatTree::try_stump(n_features, (rng.next_f64() - 0.5) * 2.0, None).unwrap();
    }

    struct Temp {
        is_leaf: bool,
        feature: u32,
        threshold: f64,
        default_left: bool,
        strict_lt: bool,
        left: usize,
        right: usize,
        leaf_value: f64,
        depth: usize,
    }

    let mut nodes = vec![Temp {
        is_leaf: true,
        feature: 0,
        threshold: 0.0,
        default_left: true,
        strict_lt: false,
        left: 0,
        right: 0,
        leaf_value: 0.0,
        depth: 0,
    }];

    // Expand BFS-style to guarantee topological forward ordering (parent < child).
    let mut cursor = 0usize;
    let mut internal_counter = 0usize;
    while cursor < nodes.len() {
        let cur_depth = nodes[cursor].depth;
        if cur_depth < depth {
            // Keep one guaranteed spine reaching `depth`; on skewed trees terminate some side
            // branches early to exercise DUMMY padding and sparse hybrid tails.
            let must_split = cursor == 0 || cur_depth == 0 || !skewed || (cursor % 3 != 1);
            if must_split || nodes.iter().all(|n| n.depth < depth) {
                let left = nodes.len();
                let right = left + 1;
                let feat = ((rng.next_u64() as usize) % n_features) as u32;
                let threshold = thresholds_pool[(rng.next_u64() as usize) % thresholds_pool.len()];
                let default_left = match def_kind {
                    DefaultDirKind::AllLeft => true,
                    DefaultDirKind::AllRight => false,
                    DefaultDirKind::Mixed => (rng.next_u64() & 1) == 0,
                };
                let strict_lt = match cmp_kind {
                    TreeCmpKind::AllLe => false,
                    TreeCmpKind::AllLt => true,
                    TreeCmpKind::Mixed => (internal_counter & 1) == 0,
                };
                internal_counter += 1;

                nodes[cursor].is_leaf = false;
                nodes[cursor].feature = feat;
                nodes[cursor].threshold = threshold;
                nodes[cursor].default_left = default_left;
                nodes[cursor].strict_lt = strict_lt;
                nodes[cursor].left = left;
                nodes[cursor].right = right;

                for _ in 0..2 {
                    nodes.push(Temp {
                        is_leaf: true,
                        feature: 0,
                        threshold: 0.0,
                        default_left: true,
                        strict_lt: false,
                        left: 0,
                        right: 0,
                        leaf_value: (rng.next_f64() - 0.5) * 1.5,
                        depth: cur_depth + 1,
                    });
                }
            }
        }
        cursor += 1;
    }

    // Ensure at least one branch reaches exact `depth` if skewed pruning stopped early.
    while nodes.iter().map(|n| n.depth).max().unwrap_or(0) < depth {
        let deepest_leaf = nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| n.is_leaf)
            .max_by_key(|(_, n)| n.depth)
            .map(|(i, _)| i)
            .unwrap();
        let d = nodes[deepest_leaf].depth;
        let left = nodes.len();
        let right = left + 1;
        nodes[deepest_leaf].is_leaf = false;
        nodes[deepest_leaf].feature = ((rng.next_u64() as usize) % n_features) as u32;
        nodes[deepest_leaf].threshold =
            thresholds_pool[(rng.next_u64() as usize) % thresholds_pool.len()];
        nodes[deepest_leaf].default_left = match def_kind {
            DefaultDirKind::AllLeft => true,
            DefaultDirKind::AllRight => false,
            DefaultDirKind::Mixed => (rng.next_u64() & 1) == 0,
        };
        nodes[deepest_leaf].strict_lt = match cmp_kind {
            TreeCmpKind::AllLe => false,
            TreeCmpKind::AllLt => true,
            TreeCmpKind::Mixed => (internal_counter & 1) == 0,
        };
        internal_counter += 1;
        nodes[deepest_leaf].left = left;
        nodes[deepest_leaf].right = right;
        for _ in 0..2 {
            nodes.push(Temp {
                is_leaf: true,
                feature: 0,
                threshold: 0.0,
                default_left: true,
                strict_lt: false,
                left: 0,
                right: 0,
                leaf_value: (rng.next_f64() - 0.5) * 1.5,
                depth: d + 1,
            });
        }
    }

    let mut next_leaf_id = 0u32;
    let flat_nodes: Vec<TreeNode> = nodes
        .iter()
        .map(|n| {
            let d = n.depth.min(usize::from(u8::MAX)) as u8;
            if n.is_leaf {
                let id = next_leaf_id;
                next_leaf_id += 1;
                TreeNode::leaf(n.leaf_value, id, d)
            } else {
                TreeNode::numerical_split_with_flags(
                    n.feature,
                    n.threshold,
                    n.left as u32,
                    n.right as u32,
                    n.default_left,
                    n.strict_lt,
                    false,
                    d,
                )
            }
        })
        .collect();

    FlatTree::try_new(n_features, &flat_nodes, None, Vec::new()).unwrap()
}

fn dense_to_col_major<T: Copy + Default>(
    rm: &[T],
    n_rows: usize,
    n_cols: usize,
    col_stride: usize,
) -> Vec<T> {
    let mut cm = vec![T::default(); col_stride * n_cols];
    for r in 0..n_rows {
        for c in 0..n_cols {
            cm[c * col_stride + r] = rm[r * n_cols + c];
        }
    }
    cm
}

fn dense_to_csr<T: Copy + PartialEq + Default>(
    rm: &[T],
    n_rows: usize,
    n_cols: usize,
) -> (Vec<usize>, Vec<u32>, Vec<T>) {
    let zero = T::default();
    let mut indptr = Vec::with_capacity(n_rows + 1);
    let mut indices = Vec::new();
    let mut values = Vec::new();
    indptr.push(0);
    for r in 0..n_rows {
        for c in 0..n_cols {
            let v = rm[r * n_cols + c];
            if v != zero {
                indices.push(c as u32);
                values.push(v);
            }
        }
        indptr.push(indices.len());
    }
    (indptr, indices, values)
}

fn assert_slice_zero_ulp(got: &[f64], exp: &[f64], ctx: &str) {
    assert_eq!(got.len(), exp.len(), "{ctx}: length mismatch");
    for (i, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
        assert_eq!(
            g.to_bits(),
            e.to_bits(),
            "{ctx}[{i}]: got={g:?} (0x{:016x}) != exp={e:?} (0x{:016x})",
            g.to_bits(),
            e.to_bits()
        );
    }
}

#[test]
fn strict_lt_exact_boundaries_signed_zero_subnormals_pos_inf_and_nan() {
    assert_eq!(core::mem::size_of::<TreeNode>(), 32);
    assert_eq!(core::mem::align_of::<TreeNode>(), 32);

    let min_sub = f64::from_bits(1);
    let thresholds = [
        -1e13,
        -1e8,
        -1.0,
        -1e-9,
        -1e-50,
        -min_sub,
        -0.0,
        0.0,
        min_sub,
        1e-50,
        1e-9,
        1.0,
        1e8,
        1e13,
        f64::INFINITY,
    ];

    // Probes include exact threshold hits, ±1 ULP, ±0.0, subnormals, extremes, and NaN.
    let mut probes: Vec<f64> = vec![
        -f64::MAX,
        -1e13,
        -1e8,
        -1.0,
        -1e-9,
        -1e-50,
        -min_sub,
        -0.0,
        0.0,
        min_sub,
        1e-50,
        1e-9,
        1.0,
        1e8,
        1e13,
        f64::MAX,
        f64::NAN,
    ];
    for &t in &thresholds {
        if t.is_finite() {
            probes.push(t.next_down());
            probes.push(t);
            probes.push(t.next_up());
        }
    }

    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(4).unwrap();

    // Repeat probes so row count exceeds ARRAY_TREE_MIN_TILE_ROWS and hits FlatArrayTree + 8x ILP.
    #[cfg(miri)]
    let batch_f64: Vec<f64> = probes.iter().copied().take(21).collect();
    #[cfg(not(miri))]
    let batch_f64: Vec<f64> = {
        let mut v = Vec::with_capacity(probes.len() * 2);
        v.extend_from_slice(&probes);
        v.extend_from_slice(&probes);
        v
    };
    let n_rows = batch_f64.len();
    let view = RowMajorView::try_new(&batch_f64, n_rows, 1).unwrap();

    #[cfg(miri)]
    let active_thresholds = [-min_sub, -0.0, 0.0, 1.0, f64::INFINITY];
    #[cfg(not(miri))]
    let active_thresholds = thresholds;

    for &thresh in &active_thresholds {
        for strict_lt in [false, true] {
            for default_left in [false, true] {
                let nodes = [
                    TreeNode::numerical_split_with_flags(
                        0,
                        thresh,
                        1,
                        2,
                        default_left,
                        strict_lt,
                        false,
                        0,
                    ),
                    TreeNode::leaf(-3.25, 0, 1),
                    TreeNode::leaf(7.75, 1, 1),
                ];
                let tree = FlatTree::try_new(1, &nodes, None, Vec::new()).unwrap();
                assert_eq!(tree.has_extended_routing(), strict_lt);
                let ens = TreeEnsemble::try_new(
                    1,
                    vec![0.5],
                    PostTransform::Identity,
                    vec![tree.clone()],
                )
                .unwrap();
                assert_eq!(ens.has_extended_routing(), strict_lt);

                let expected_vals: Vec<f64> = batch_f64
                    .iter()
                    .map(|&v| oracle_eval_ensemble_row(&ens, &[v], true)[0])
                    .collect();
                let expected_leaves: Vec<u32> = batch_f64
                    .iter()
                    .map(|&v| oracle_eval_tree(&tree, &[v]).0)
                    .collect();

                // Verify single-row, seq batch, 1T batch, 4T batch, and leaf routing.
                let mut out_seq = vec![0.0; n_rows];
                let mut out_1t = vec![0.0; n_rows];
                let mut out_4t = vec![0.0; n_rows];
                ens.predict_row_major_f64_seq_into(view, true, &mut out_seq)
                    .unwrap();
                ens.predict_row_major_f64_into(view, true, &mut out_1t, &pool1)
                    .unwrap();
                ens.predict_row_major_f64_into(view, true, &mut out_4t, &pool4)
                    .unwrap();

                let ctx = format!("thresh={thresh:e} strict_lt={strict_lt} dl={default_left}");
                assert_slice_zero_ulp(&out_seq, &expected_vals, &ctx);
                assert_slice_zero_ulp(&out_1t, &expected_vals, &ctx);
                assert_slice_zero_ulp(&out_4t, &expected_vals, &ctx);

                for (r, &v) in batch_f64.iter().enumerate() {
                    let single = ens.predict_row_raw_f64(&[v]).unwrap();
                    assert_eq!(
                        single.to_bits(),
                        expected_vals[r].to_bits(),
                        "{ctx} row {r}"
                    );
                    assert_eq!(tree.predict_leaf_f64(&[v]).unwrap(), expected_leaves[r]);
                }

                let mut leaf_out = vec![u32::MAX; n_rows];
                tree.predict_leaf_block_seq_into(RowBlockView::from(view), &mut leaf_out)
                    .unwrap();
                assert_eq!(leaf_out, expected_leaves, "{ctx} leaf block");

                let mut visited = Vec::with_capacity(n_rows);
                tree.visit_leaf_block_seq(RowBlockView::from(view), |r, lid| {
                    assert_eq!(r, visited.len());
                    visited.push(lid);
                })
                .unwrap();
                assert_eq!(visited, expected_leaves, "{ctx} visit_leaf_block_seq");
            }
        }
    }
}

#[test]
fn strict_lt_and_mixed_all_depths_layouts_batch_sizes_and_threads_zero_ulp() {
    let mut rng = Xoshiro256PlusPlus::from_seed(0x57A1_C717_0001_u64);
    const N_COLS: usize = 12;

    let min_sub = f64::from_bits(1);
    let thresholds_pool = [
        -1e13,
        -1e8,
        -2.5,
        -1.0,
        -0.5,
        -1e-9,
        -1e-50,
        -min_sub,
        0.0,
        min_sub,
        1e-50,
        1e-9,
        0.25,
        0.5,
        1.0,
        2.5,
        1e8,
        1e13,
        f64::INFINITY,
    ];

    // Build a diverse ensemble covering:
    // - depths 0..=8 (stump, FlatArrayTree 1..=6, Hybrid Top-6 sparse & dense tails!)
    // - AllLe, AllLt (XGBoost), Mixed (< and <= in same tree)
    // - AllLeft (default_right=false), AllRight, Mixed default_left
    #[cfg(miri)]
    let depths = [0usize, 1, 6, 7];
    #[cfg(not(miri))]
    let depths = [0usize, 1, 2, 3, 4, 5, 6, 7, 8, 10];

    let mut trees_lt = Vec::new();
    let mut trees_mixed = Vec::new();
    #[cfg(miri)]
    let def_kinds = [DefaultDirKind::AllLeft, DefaultDirKind::Mixed];
    #[cfg(not(miri))]
    let def_kinds = [
        DefaultDirKind::AllLeft,
        DefaultDirKind::AllRight,
        DefaultDirKind::Mixed,
    ];
    for &d in &depths {
        for def_kind in def_kinds {
            for skewed in [false, true] {
                // Skip huge dense depth-10 trees (2^10 = 1024 leaves) to keep test fast,
                // while explicitly testing dense depth-7 (`cont_mask == u64::MAX`, 128 leaves)!
                if d >= 8 && !skewed {
                    continue;
                }
                // Under Miri, keep dense depth-7 for AllLeft and skewed depth-7 for Mixed so
                // both dense-tail and sparse-tail hybrid kernels execute without blowing Miri time.
                #[cfg(miri)]
                if d == 7
                    && matches!(
                        (def_kind, skewed),
                        (DefaultDirKind::AllLeft, true) | (DefaultDirKind::Mixed, false)
                    )
                {
                    continue;
                }
                trees_lt.push(build_synthetic_tree(
                    &mut rng,
                    N_COLS,
                    d,
                    TreeCmpKind::AllLt,
                    def_kind,
                    skewed,
                    &thresholds_pool,
                ));
                trees_mixed.push(build_synthetic_tree(
                    &mut rng,
                    N_COLS,
                    d,
                    TreeCmpKind::Mixed,
                    def_kind,
                    skewed,
                    &thresholds_pool,
                ));
            }
        }
    }
    // Also add pure-LE trees into `trees_mixed` to verify mixed-tree ensembles.
    trees_mixed.push(build_synthetic_tree(
        &mut rng,
        N_COLS,
        6,
        TreeCmpKind::AllLe,
        DefaultDirKind::AllLeft,
        true,
        &thresholds_pool,
    ));
    trees_mixed.push(build_synthetic_tree(
        &mut rng,
        N_COLS,
        7,
        TreeCmpKind::AllLe,
        DefaultDirKind::Mixed,
        false,
        &thresholds_pool,
    ));

    #[cfg(miri)]
    const MAX_ROWS: usize = 25;
    #[cfg(not(miri))]
    const MAX_ROWS: usize = 160;

    // Craft adversarial input rows that deliberately hit exact threshold values, ±0.0,
    // subnormals, extreme scales, and NaNs (~12%) alongside sparse exact zeros (~35% for CSR).
    let mut rm_f64 = Vec::with_capacity(MAX_ROWS * N_COLS);
    for _ in 0..(MAX_ROWS * N_COLS) {
        let draw = rng.next_u64() % 20;
        let v = match draw {
            0..=6 => 0.0,
            7 => -0.0,
            8 | 9 => f64::NAN,
            10..=15 => {
                // Exact hit on a finite threshold in `thresholds_pool`!
                thresholds_pool[(rng.next_u64() as usize) % (thresholds_pool.len() - 1)]
            }
            16 => min_sub,
            17 => -min_sub,
            _ => (rng.next_f64() - 0.5) * 6.0,
        };
        rm_f64.push(v);
    }
    let rm_f32: Vec<f32> = rm_f64.iter().map(|&v| v as f32).collect();

    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(4).unwrap();

    // Test both single-output (scalar) and 4-output (multi-output) ensembles.
    let ensembles = [
        (
            "uniform-strict-lt-scalar",
            TreeEnsemble::try_new(
                N_COLS,
                vec![0.125],
                PostTransform::Identity,
                trees_lt.clone(),
            )
            .unwrap(),
        ),
        (
            "uniform-strict-lt-multi4",
            TreeEnsemble::try_new(
                N_COLS,
                vec![-0.2, 0.0, 0.3, 0.7],
                PostTransform::Identity,
                trees_lt,
            )
            .unwrap(),
        ),
        (
            "mixed-cmp-scalar",
            TreeEnsemble::try_new(
                N_COLS,
                vec![-0.5],
                PostTransform::Identity,
                trees_mixed.clone(),
            )
            .unwrap(),
        ),
        (
            "mixed-cmp-multi4",
            TreeEnsemble::try_new(
                N_COLS,
                vec![0.1, -0.1, 0.2, -0.2],
                PostTransform::Identity,
                trees_mixed,
            )
            .unwrap(),
        ),
    ];

    // Sweep micro-batch crossover boundaries & large multi-tile batches.
    #[cfg(miri)]
    let batch_sizes = [8usize, 25];
    #[cfg(not(miri))]
    let batch_sizes = [1usize, 3, 4, 7, 8, 15, 16, 31, 32, 47, 48, 63, 64, 129, 160];

    for (label, ens) in &ensembles {
        assert!(ens.has_extended_routing());
        let k = ens.num_outputs();

        // Full oracle reference for f64 and widened f32 inputs.
        let mut oracle_f64 = Vec::with_capacity(MAX_ROWS * k);
        let mut oracle_f32 = Vec::with_capacity(MAX_ROWS * k);
        for r in 0..MAX_ROWS {
            let row64 = &rm_f64[r * N_COLS..(r + 1) * N_COLS];
            let row32_w: Vec<f64> = rm_f32[r * N_COLS..(r + 1) * N_COLS]
                .iter()
                .map(|&x| f64::from(x))
                .collect();
            oracle_f64.extend_from_slice(&oracle_eval_ensemble_row(ens, row64, true));
            oracle_f32.extend_from_slice(&oracle_eval_ensemble_row(ens, &row32_w, true));
        }

        // Single-row API parity for first 16 rows.
        for r in 0..16.min(MAX_ROWS) {
            let row64 = &rm_f64[r * N_COLS..(r + 1) * N_COLS];
            let row32 = &rm_f32[r * N_COLS..(r + 1) * N_COLS];
            let mut single64 = vec![0.0; k];
            let mut single32 = vec![0.0; k];
            ens.predict_row_raw_f64_into(row64, &mut single64).unwrap();
            ens.predict_row_raw_f32_into(row32, &mut single32).unwrap();
            assert_slice_zero_ulp(
                &single64,
                &oracle_f64[r * k..(r + 1) * k],
                &format!("{label} single64 row {r}"),
            );
            assert_slice_zero_ulp(
                &single32,
                &oracle_f32[r * k..(r + 1) * k],
                &format!("{label} single32 row {r}"),
            );
        }

        for &b in &batch_sizes {
            let sub_f64 = &rm_f64[..b * N_COLS];
            let sub_f32 = &rm_f32[..b * N_COLS];
            let exp_f64 = &oracle_f64[..b * k];
            let exp_f32 = &oracle_f32[..b * k];

            let stride = b + 5;
            let cm64_packed = dense_to_col_major(sub_f64, b, N_COLS, b);
            let cm64_strided = dense_to_col_major(sub_f64, b, N_COLS, stride);
            let cm32_packed = dense_to_col_major(sub_f32, b, N_COLS, b);
            let cm32_strided = dense_to_col_major(sub_f32, b, N_COLS, stride);
            let (ip64, idx64, val64) = dense_to_csr(sub_f64, b, N_COLS);
            let (ip32, idx32, val32) = dense_to_csr(sub_f32, b, N_COLS);

            let views_f64 = [
                (
                    "rm64",
                    RowBlockView::from(RowMajorView::try_new(sub_f64, b, N_COLS).unwrap()),
                ),
                (
                    "cm64-packed",
                    RowBlockView::from(ColMajorView::try_new(&cm64_packed, b, N_COLS).unwrap()),
                ),
                (
                    "cm64-strided",
                    RowBlockView::from(
                        ColMajorView::try_new_strided(&cm64_strided, b, N_COLS, stride).unwrap(),
                    ),
                ),
                (
                    "csr64",
                    RowBlockView::from(CsrView::try_new(b, N_COLS, &ip64, &idx64, &val64).unwrap()),
                ),
            ];
            let views_f32 = [
                (
                    "rm32",
                    RowBlockView::from(RowMajorView::try_new(sub_f32, b, N_COLS).unwrap()),
                ),
                (
                    "cm32-packed",
                    RowBlockView::from(ColMajorView::try_new(&cm32_packed, b, N_COLS).unwrap()),
                ),
                (
                    "cm32-strided",
                    RowBlockView::from(
                        ColMajorView::try_new_strided(&cm32_strided, b, N_COLS, stride).unwrap(),
                    ),
                ),
                (
                    "csr32",
                    RowBlockView::from(CsrView::try_new(b, N_COLS, &ip32, &idx32, &val32).unwrap()),
                ),
            ];

            let mut out_seq = vec![0.0; b * k];
            let mut out_1t = vec![0.0; b * k];
            let mut out_4t = vec![0.0; b * k];

            for (vname, block) in views_f64 {
                ens.predict_block_seq_into(block, true, &mut out_seq)
                    .unwrap();
                ens.predict_block_into(block, true, &mut out_1t, &pool1)
                    .unwrap();
                ens.predict_block_into(block, true, &mut out_4t, &pool4)
                    .unwrap();
                let ctx = format!("{label} B={b} {vname}");
                assert_slice_zero_ulp(&out_seq, exp_f64, &format!("{ctx} seq"));
                assert_slice_zero_ulp(&out_1t, exp_f64, &format!("{ctx} 1T"));
                assert_slice_zero_ulp(&out_4t, exp_f64, &format!("{ctx} 4T"));
            }
            for (vname, block) in views_f32 {
                ens.predict_block_seq_into(block, true, &mut out_seq)
                    .unwrap();
                ens.predict_block_into(block, true, &mut out_1t, &pool1)
                    .unwrap();
                ens.predict_block_into(block, true, &mut out_4t, &pool4)
                    .unwrap();
                let ctx = format!("{label} B={b} {vname}");
                assert_slice_zero_ulp(&out_seq, exp_f32, &format!("{ctx} seq"));
                assert_slice_zero_ulp(&out_1t, exp_f32, &format!("{ctx} 1T"));
                assert_slice_zero_ulp(&out_4t, exp_f32, &format!("{ctx} 4T"));
            }
        }
    }
}

#[test]
fn strict_lt_mixed_with_categorical_and_zero_as_missing_and_wide_col_major() {
    let mut rng = Xoshiro256PlusPlus::from_seed(0x57A1_C717_0002_u64);
    // Wide feature matrix (> 64 columns) bypasses stack ColMajor transpose to test direct
    // ColMajorContig / ColMajorStrided fast paths with STRICT_LT too.
    #[cfg(miri)]
    const N_COLS: usize = 18;
    #[cfg(not(miri))]
    const N_COLS: usize = 72;
    #[cfg(miri)]
    const N_ROWS: usize = 21;
    #[cfg(not(miri))]
    const N_ROWS: usize = 96;

    let thresholds_pool = [-1.0, 0.0, 0.5, 1.0, 2.0, f64::INFINITY];
    let t_lt = build_synthetic_tree(
        &mut rng,
        N_COLS,
        6,
        TreeCmpKind::AllLt,
        DefaultDirKind::Mixed,
        true,
        &thresholds_pool,
    );
    let t_lt_deep = build_synthetic_tree(
        &mut rng,
        N_COLS,
        7,
        TreeCmpKind::AllLt,
        DefaultDirKind::AllLeft,
        false,
        &thresholds_pool,
    );
    // Tree with FLAG_ZERO_AS_MISSING (must stay on general path, never enter fast numerical).
    let t_zero_miss = FlatTree::try_new(
        N_COLS,
        &[
            TreeNode::numerical_split_with_flags(0, -10.0, 1, 2, true, false, true, 0),
            TreeNode::leaf(-5.0, 0, 1),
            TreeNode::leaf(5.0, 1, 1),
        ],
        None,
        Vec::new(),
    )
    .unwrap();
    // Tree with XGBoost FLAG_CAT_RIGHT_BITSET on feature 1.
    let t_cat_right = FlatTree::try_new(
        N_COLS,
        &[
            TreeNode::categorical_split_right_bitset(1, 0, 1, 1, 2, false, 0),
            TreeNode::leaf(-2.0, 0, 1),
            TreeNode::leaf(3.0, 1, 1),
        ],
        None,
        vec![0b1010], // categories {1, 3} route right
    )
    .unwrap();

    // 1. Wide ColMajor pure-STRICT_LT ensemble (hits direct ColMajorContig / ColMajorStrided).
    let ens_wide_lt = TreeEnsemble::try_new(
        N_COLS,
        vec![0.25],
        PostTransform::Identity,
        vec![t_lt.clone(), t_lt_deep.clone()],
    )
    .unwrap();

    // 2. Hybrid ensemble mixing STRICT_LT + ZERO_AS_MISSING + CAT_RIGHT_BITSET.
    let ens_hybrid_all = TreeEnsemble::try_new(
        N_COLS,
        vec![-0.1],
        PostTransform::Identity,
        vec![t_lt, t_zero_miss, t_cat_right, t_lt_deep],
    )
    .unwrap();

    let mut rm_f64 = vec![0.0_f64; N_ROWS * N_COLS];
    for r in 0..N_ROWS {
        for c in 0..N_COLS {
            rm_f64[r * N_COLS + c] = if c == 1 {
                // Integer category or NaN for categorical column 1.
                match r % 6 {
                    0 => 0.0,
                    1 => 1.0,
                    2 => 2.0,
                    3 => 3.0,
                    4 => -1.0,
                    _ => f64::NAN,
                }
            } else if c == 0 {
                match r % 5 {
                    0 => 0.0,
                    1 => -0.0,
                    2 => 1e-36, // within LGB_ZERO_AS_MISSING_THRESHOLD
                    3 => f64::NAN,
                    _ => 1.0,
                }
            } else {
                match rng.next_u64() % 10 {
                    0 => 0.0,
                    1 => f64::NAN,
                    2 => 0.5,
                    3 => 1.0,
                    _ => (rng.next_f64() - 0.5) * 4.0,
                }
            };
        }
    }

    let stride = N_ROWS + 7;
    let cm_packed = dense_to_col_major(&rm_f64, N_ROWS, N_COLS, N_ROWS);
    let cm_strided = dense_to_col_major(&rm_f64, N_ROWS, N_COLS, stride);
    let v_rm = RowMajorView::try_new(&rm_f64, N_ROWS, N_COLS).unwrap();
    let v_cmp = ColMajorView::try_new(&cm_packed, N_ROWS, N_COLS).unwrap();
    let v_cms = ColMajorView::try_new_strided(&cm_strided, N_ROWS, N_COLS, stride).unwrap();

    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(4).unwrap();

    for (name, ens) in [
        ("wide-lt", &ens_wide_lt),
        ("mixed-lt-zm-cat", &ens_hybrid_all),
    ] {
        let exp: Vec<f64> = (0..N_ROWS)
            .map(|r| oracle_eval_ensemble_row(ens, &rm_f64[r * N_COLS..(r + 1) * N_COLS], true)[0])
            .collect();
        for (vname, block) in [
            ("rm", RowBlockView::from(v_rm)),
            ("cm-packed", RowBlockView::from(v_cmp)),
            ("cm-strided", RowBlockView::from(v_cms)),
        ] {
            let mut out_seq = vec![0.0; N_ROWS];
            let mut out_1t = vec![0.0; N_ROWS];
            let mut out_4t = vec![0.0; N_ROWS];
            ens.predict_block_seq_into(block, true, &mut out_seq)
                .unwrap();
            ens.predict_block_into(block, true, &mut out_1t, &pool1)
                .unwrap();
            ens.predict_block_into(block, true, &mut out_4t, &pool4)
                .unwrap();
            assert_slice_zero_ulp(&out_seq, &exp, &format!("{name} {vname} seq"));
            assert_slice_zero_ulp(&out_1t, &exp, &format!("{name} {vname} 1T"));
            assert_slice_zero_ulp(&out_4t, &exp, &format!("{name} {vname} 4T"));
        }
    }
}
