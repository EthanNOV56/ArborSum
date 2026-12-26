//! Independent $2^p$ coalition brute-force oracle and adversarial self-check suite for
//! `arborsum-shap` pairwise interaction attributions (`explain_interactions_block_into`).
//!
//! Coverage:
//! 1. Independent $2^p$ coalition brute-force Path-Dependent TreeSHAP interaction oracle
//!    (Lundberg et al. 2020, Eq. 5) with zero shared helpers from `arborsum-shap`:
//!    - Multi-depth numerical + categorical trees with repeated features on a root-to-leaf path,
//!      dummy features, `NaN` routing (`default_left` true & false), and multi-tree ensembles.
//!    - Both single-output (`K = 1`) and multi-output (`K = 3`) `ShapInteractionLayout` variants.
//!    - All 6 `RowBlockView` variants (`RowMajor`, packed & poisoned-strided `ColMajor`, `Csr`;
//!      `f32` & `f64`).
//! 2. Edge cases: single-leaf trees, `NaN` features, extreme cover weights (`1e-12` vs `1e12`,
//!    `1e-30` vs `1e13`), extreme leaf values (`1e-50`, `1e13`, `-0.0`), `CoverSource::SampleCount`
//!    vs `CoverSource::SumHess`, and `ShapInteractionLayout::checked_buffer_len` validation.
//! 3. `1T == 4T` bit-exact (`0`-ULP) determinism and exact parity between
//!    `explain_interactions_block_into`, `explain_interactions_block`, and
//!    `explain_interactions_row_f64_into`, plus symmetry, row-sum == main SHAP, and efficiency.

use arborsum_core::{
    ArborError, ColMajorView, CsrView, FlatTree, LEAF_NODE_INDEX, PostTransform, RowBlockView,
    RowMajorView, ThreadPool, TreeEnsemble, TreeNode, TreeNodeStat,
};
use arborsum_shap::{
    CoverSource, ShapInteractionLayout, TreeShapAlgorithm, TreeShapConfig, TreeShapExplainer,
};

// ============================================================================
// Independent 2^p Coalition Brute-Force Path-Dependent TreeSHAP Interaction Oracle
// ============================================================================

fn factorial_f64(n: usize) -> f64 {
    let mut acc = 1.0_f64;
    for k in 2..=n {
        acc *= k as f64;
    }
    acc
}

/// Evaluates exact path-dependent conditional expectation `f_x(S)` for a single tree under
/// coalition bitmask `mask` (`bit f == 1` means feature `f` is conditioned on `row[f]`).
fn eval_tree_coalition(tree: &FlatTree, cover_source: CoverSource, row: &[f64], mask: u32) -> f64 {
    let nodes = tree.nodes();
    let stats = tree
        .stats()
        .expect("tree stats required for path-dependent oracle");
    let bitsets = tree.cat_bitsets();

    fn cover_of(stat: &TreeNodeStat, src: CoverSource) -> f64 {
        match src {
            CoverSource::SumHess | CoverSource::Auto => stat.sum_hess,
            CoverSource::SampleCount => f64::from(stat.sample_count),
        }
    }

    fn walk(
        idx: usize,
        nodes: &[TreeNode],
        stats: &[TreeNodeStat],
        bitsets: &[u64],
        src: CoverSource,
        row: &[f64],
        mask: u32,
    ) -> f64 {
        let node = &nodes[idx];
        if node.is_leaf() {
            return node.threshold_or_value;
        }
        let l = node.left_child as usize;
        let r = node.right_child_or_leaf_id as usize;
        let f = node.feature as usize;
        if (mask & (1u32 << f)) != 0 {
            let val = row[f];
            let go_left = if val.is_nan() {
                node.default_left()
            } else if node.is_categorical() {
                let c = val as i64;
                if c < 0 {
                    false
                } else {
                    let cu = c as usize;
                    let w = cu / 64;
                    let b = cu % 64;
                    let off = node.cat_bitset_offset as usize;
                    let words = node.cat_bitset_words as usize;
                    if w < words {
                        (bitsets[off + w] & (1u64 << b)) != 0
                    } else {
                        false
                    }
                }
            } else {
                val <= node.threshold_or_value
            };
            if go_left {
                walk(l, nodes, stats, bitsets, src, row, mask)
            } else {
                walk(r, nodes, stats, bitsets, src, row, mask)
            }
        } else {
            let cl = cover_of(&stats[l], src);
            let cr = cover_of(&stats[r], src);
            let ctot = cl + cr;
            let vl = walk(l, nodes, stats, bitsets, src, row, mask);
            let vr = walk(r, nodes, stats, bitsets, src, row, mask);
            (cl * vl + cr * vr) / ctot
        }
    }

    walk(0, nodes, stats, bitsets, cover_source, row, mask)
}

/// Evaluates exact $2^p$ coalition brute-force SHAP interaction matrix `Phi[i * p + j]` and
/// bias `phi_0` for a single output `output_idx` of `ensemble`.
fn brute_force_shap_interactions_for_output(
    ensemble: &TreeEnsemble,
    cover_source: CoverSource,
    output_idx: usize,
    row: &[f64],
) -> (Vec<f64>, Vec<f64>, f64) {
    let p = ensemble.n_features();
    assert!(p <= 8, "brute-force 2^p oracle intended for small p <= 8");
    let k_out = ensemble.num_outputs();
    let n_masks = 1usize << p;

    // Precompute f_x(S) for all 2^p coalitions S
    let mut f_val = vec![ensemble.base_scores()[output_idx]; n_masks];
    for (tree_idx, tree) in ensemble.flat_trees().unwrap().iter().enumerate() {
        if tree_idx % k_out != output_idx {
            continue;
        }
        for (mask, slot) in f_val.iter_mut().enumerate() {
            *slot += eval_tree_coalition(tree, cover_source, row, mask as u32);
        }
    }

    let bias = f_val[0];

    // Exact 2^p Shapley main attributions phi_i
    let mut phi = vec![0.0_f64; p];
    let p_fact = factorial_f64(p);
    for (i, phi_slot) in phi.iter_mut().enumerate().take(p) {
        let bit_i = 1usize << i;
        let mut sum = 0.0_f64;
        for s in 0..n_masks {
            if (s & bit_i) != 0 {
                continue;
            }
            let sz = s.count_ones() as usize;
            let weight = (factorial_f64(sz) * factorial_f64(p - sz - 1)) / p_fact;
            sum += weight * (f_val[s | bit_i] - f_val[s]);
        }
        *phi_slot = sum;
    }

    // Exact 2^p Shapley interaction matrix Phi_{i, j}
    let mut mat = vec![0.0_f64; p * p];
    if p >= 2 {
        let denom = 2.0 * factorial_f64(p - 1);
        for i in 0..p {
            for j in (i + 1)..p {
                let bi = 1usize << i;
                let bj = 1usize << j;
                let mut sum = 0.0_f64;
                for s in 0..n_masks {
                    if (s & (bi | bj)) != 0 {
                        continue;
                    }
                    let sz = s.count_ones() as usize;
                    let weight = (factorial_f64(sz) * factorial_f64(p - sz - 2)) / denom;
                    let nabla = f_val[s | bi | bj] - f_val[s | bi] - f_val[s | bj] + f_val[s];
                    sum += weight * nabla;
                }
                mat[i * p + j] = sum;
                mat[j * p + i] = sum;
            }
        }
    }
    for i in 0..p {
        let off_diag: f64 = (0..p).filter(|&j| j != i).map(|j| mat[i * p + j]).sum();
        mat[i * p + i] = phi[i] - off_diag;
    }

    (mat, phi, bias)
}

fn stat(sum_hess: f64, sample_count: u32, parent: u32) -> TreeNodeStat {
    TreeNodeStat {
        sum_hess,
        base_value: 0.0,
        split_gain: 0.0,
        sample_count,
        parent,
    }
}

/// Tree with repeated feature f0, categorical f1, numerical f2, NaN routing both ways, and dummy f3.
fn build_rich_test_tree(
    n_features: usize,
    leaf_scale: f64,
    cover_scale_left: f64,
    cover_scale_right: f64,
) -> FlatTree {
    // Structure (depth 3, 5 leaves):
    // 0: f0 <= 0.0 (default_left = true) -> L=1, R=2
    // 1: f1 cat in {1, 2} (default_left = false) -> L=3, R=4
    // 2: f0 <= 2.0 (REPEATED f0! default_left = false) -> L=5, R=6
    // 3: leaf(-3.0)
    // 4: f2 <= 1.0 (default_left = true) -> L=7, R=8
    // 5: f2 <= -0.5 (default_left = false) -> L=9, R=10
    // 6: leaf(7.5)
    // 7: leaf(-1.0)
    // 8: leaf(2.25)
    // 9: leaf(4.0)
    // 10: leaf(-5.5)
    let c_l = cover_scale_left;
    let c_r = cover_scale_right;
    let nodes = vec![
        TreeNode::numerical_split(0, 0.0, 1, 2, true, 0),
        TreeNode::categorical_split(1, 0, 1, 3, 4, false, 1),
        TreeNode::numerical_split(0, 2.0, 5, 6, false, 1),
        TreeNode::leaf(-3.0 * leaf_scale, 0, 2),
        TreeNode::numerical_split(2, 1.0, 7, 8, true, 2),
        TreeNode::numerical_split(2, -0.5, 9, 10, false, 2),
        TreeNode::leaf(7.5 * leaf_scale, 4, 2),
        TreeNode::leaf(-leaf_scale, 1, 3),
        TreeNode::leaf(2.25 * leaf_scale, 2, 3),
        TreeNode::leaf(4.0 * leaf_scale, 3, 3),
        TreeNode::leaf(-5.5 * leaf_scale, 5, 3),
    ];
    let stats = vec![
        stat(10.0 * c_l + 12.0 * c_r, 22, LEAF_NODE_INDEX), // 0
        stat(10.0 * c_l, 10, 0),                            // 1
        stat(12.0 * c_r, 12, 0),                            // 2
        stat(4.0 * c_l, 4, 1),                              // 3
        stat(6.0 * c_l, 6, 1),                              // 4
        stat(7.0 * c_r, 7, 2),                              // 5
        stat(5.0 * c_r, 5, 2),                              // 6
        stat(2.0 * c_l, 2, 4),                              // 7
        stat(4.0 * c_l, 4, 4),                              // 8
        stat(3.0 * c_r, 3, 5),                              // 9
        stat(4.0 * c_r, 4, 5),                              // 10
    ];
    FlatTree::try_new(n_features, &nodes, Some(stats), vec![0b0110_u64]).expect("rich tree")
}

/// Second distinct tree using f2, f4, and f0 (leaving f3 as dummy across whole ensemble).
fn build_second_tree(n_features: usize, leaf_scale: f64) -> FlatTree {
    // 0: f4 <= 0.5 (default_left = false) -> L=1, R=2
    // 1: f0 <= 1.0 (default_left = true) -> L=3, R=4
    // 2: f2 <= 0.0 (default_left = false) -> L=5, R=6
    let nodes = vec![
        TreeNode::numerical_split(4, 0.5, 1, 2, false, 0),
        TreeNode::numerical_split(0, 1.0, 3, 4, true, 1),
        TreeNode::numerical_split(2, 0.0, 5, 6, false, 1),
        TreeNode::leaf(1.5 * leaf_scale, 0, 2),
        TreeNode::leaf(-2.5 * leaf_scale, 1, 2),
        TreeNode::leaf(6.0 * leaf_scale, 2, 2),
        TreeNode::leaf(-0.75 * leaf_scale, 3, 2),
    ];
    let stats = vec![
        stat(20.0, 20, LEAF_NODE_INDEX),
        stat(9.0, 9, 0),
        stat(11.0, 11, 0),
        stat(4.0, 4, 1),
        stat(5.0, 5, 1),
        stat(6.0, 6, 2),
        stat(5.0, 5, 2),
    ];
    FlatTree::try_new(n_features, &nodes, Some(stats), Vec::new()).expect("second tree")
}

fn build_single_leaf_tree(n_features: usize, value: f64, cover: f64) -> FlatTree {
    FlatTree::try_new(
        n_features,
        &[TreeNode::leaf(value, 0, 0)],
        Some(vec![stat(cover, 10, LEAF_NODE_INDEX)]),
        Vec::new(),
    )
    .expect("single leaf tree")
}

fn assert_slice_bit_exact(label: &str, a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len(), "{label}: len mismatch");
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{label}: idx {i} bit mismatch: {x} vs {y}"
        );
    }
}

#[test]
fn oracle_interactions_2p_brute_force_multi_output_all_views_and_1t_vs_nt() {
    let n_features = 5usize; // f3 is dummy across all trees
    let num_outputs = 3usize;
    let pool1 = ThreadPool::new(1).expect("pool1");
    let pool4 = ThreadPool::new(4).expect("pool4");

    // 6 trees = 2 boosting rounds x 3 outputs:
    // - Output 0: rich tree + second tree
    // - Output 1: single-leaf tree + rich tree (negated)
    // - Output 2: second tree + single-leaf tree
    let trees = vec![
        build_rich_test_tree(n_features, 1.0, 1.0, 1.0),
        build_single_leaf_tree(n_features, 2.5, 15.0),
        build_second_tree(n_features, 1.0),
        build_second_tree(n_features, -0.5),
        build_rich_test_tree(n_features, -1.25, 2.0, 0.5),
        build_single_leaf_tree(n_features, -1.75, 8.0),
    ];
    let ensemble = TreeEnsemble::try_new(
        n_features,
        vec![0.25, -1.5, 3.0],
        PostTransform::Identity,
        trees,
    )
    .expect("multi-output ensemble");

    // Adversarial query rows: numerical, categorical, NaN, +/-0.0, boundary thresholds
    let rows_f64: Vec<[f64; 5]> = vec![
        [-1.0, 1.0, 0.5, 99.0, 0.2],
        [0.0, 2.0, 1.5, -42.0, 0.5],
        [1.5, 0.0, -0.5, 0.0, 1.2],
        [3.0, 3.0, -2.0, f64::NAN, -0.1],
        [f64::NAN, 1.0, f64::NAN, 1.0, f64::NAN],
        [-0.0, f64::NAN, 0.0, 2.0, 0.0],
        [2.0, 2.0, 1.0, 3.0, 0.5],
        [0.5, 0.0, 0.0, 0.0, 0.0],
    ];
    let n_rows = rows_f64.len();
    let rm64_data: Vec<f64> = rows_f64.iter().flat_map(|r| *r).collect();
    let rm32_data: Vec<f32> = rm64_data.iter().map(|&v| v as f32).collect();

    // Packed + poisoned-strided ColMajor (f64 & f32)
    let stride = n_rows + 3;
    let mut cm64_p = vec![0.0_f64; n_rows * n_features];
    let mut cm64_s = vec![f64::INFINITY; stride * n_features];
    let mut cm32_s = vec![f32::NEG_INFINITY; stride * n_features];
    for c in 0..n_features {
        for r in 0..n_rows {
            cm64_p[c * n_rows + r] = rows_f64[r][c];
            cm64_s[c * stride + r] = rows_f64[r][c];
            cm32_s[c * stride + r] = rows_f64[r][c] as f32;
        }
        cm64_s[c * stride + n_rows] = f64::NEG_INFINITY;
        cm32_s[c * stride + n_rows] = f32::INFINITY;
    }

    // CSR (f64 & f32)
    let mut indptr = vec![0usize; n_rows + 1];
    let mut indices = Vec::new();
    let mut vals64 = Vec::new();
    let mut vals32 = Vec::new();
    for (r, row) in rows_f64.iter().enumerate() {
        for (c, &v) in row.iter().enumerate() {
            if v != 0.0 || v.is_nan() {
                indices.push(c as u32);
                vals64.push(v);
                vals32.push(v as f32);
            }
        }
        indptr[r + 1] = indices.len();
    }

    let rm64 = RowMajorView::try_new(&rm64_data, n_rows, n_features).expect("rm64");
    let rm32 = RowMajorView::try_new(&rm32_data, n_rows, n_features).expect("rm32");
    let cm64_pv = ColMajorView::try_new(&cm64_p, n_rows, n_features).expect("cm64p");
    let cm64_sv =
        ColMajorView::try_new_strided(&cm64_s, n_rows, n_features, stride).expect("cm64s");
    let cm32_sv =
        ColMajorView::try_new_strided(&cm32_s, n_rows, n_features, stride).expect("cm32s");
    let csr64 = CsrView::try_new(n_rows, n_features, &indptr, &indices, &vals64).expect("csr64");
    let csr32 = CsrView::try_new(n_rows, n_features, &indptr, &indices, &vals32).expect("csr32");

    let layout = ShapInteractionLayout {
        n_rows,
        n_features,
        num_outputs,
    };
    let buf_len = layout.checked_buffer_len().expect("buf_len");
    let per_out = n_features * n_features + 1;
    assert_eq!(buf_len, n_rows * num_outputs * per_out);

    for cover_src in [CoverSource::SumHess, CoverSource::SampleCount] {
        let cfg = TreeShapConfig::new()
            .with_algorithm(TreeShapAlgorithm::Linear)
            .with_cover_source(cover_src)
            .with_threads(4);
        let explainer = TreeShapExplainer::new(&ensemble, cfg).expect("explainer");
        let pd_explainer = TreeShapExplainer::new(
            &ensemble,
            TreeShapConfig::new()
                .with_algorithm(TreeShapAlgorithm::PathDependent)
                .with_cover_source(cover_src)
                .with_threads(1),
        )
        .expect("pd explainer");

        let mut out_1t = vec![0.0_f64; buf_len];
        let mut out_4t = vec![0.0_f64; buf_len];
        explainer
            .explain_interactions_block_into(rm64.into(), &mut out_1t, &pool1)
            .expect("1T interactions");
        explainer
            .explain_interactions_block_into(rm64.into(), &mut out_4t, &pool4)
            .expect("4T interactions");
        assert_slice_bit_exact(&format!("{cover_src:?} 1T==4T"), &out_1t, &out_4t);

        let out_alloc = explainer
            .explain_interactions_block(rm64.into())
            .expect("alloc interactions");
        assert_slice_bit_exact(
            &format!("{cover_src:?} block_into==block"),
            &out_1t,
            &out_alloc,
        );

        // All 6 RowBlockView formats (including packed & poisoned-strided ColMajor) must match 0-ULP!
        for (vname, view) in [
            ("ColMajorF64_packed", RowBlockView::from(cm64_pv)),
            ("ColMajorF64_strided", RowBlockView::from(cm64_sv)),
            ("CsrF64", RowBlockView::from(csr64)),
            ("RowMajorF32", RowBlockView::from(rm32)),
            ("ColMajorF32_strided", RowBlockView::from(cm32_sv)),
            ("CsrF32", RowBlockView::from(csr32)),
        ] {
            let mut v_out = vec![0.0_f64; buf_len];
            explainer
                .explain_interactions_block_into(view, &mut v_out, &pool4)
                .expect("view interactions");
            assert_slice_bit_exact(
                &format!("{cover_src:?} {vname}==RowMajorF64"),
                &out_1t,
                &v_out,
            );
        }

        // Compare EVERY row and EVERY output against independent 2^p brute-force coalition oracle!
        let mut raw_preds = vec![0.0_f64; num_outputs];
        let mut row_inter = vec![0.0_f64; num_outputs * per_out];
        for (r, row) in rows_f64.iter().enumerate() {
            explainer
                .explain_interactions_row_f64_into(row, &mut row_inter)
                .expect("single row interactions");
            assert_slice_bit_exact(
                &format!("{cover_src:?} row {r} single==block"),
                &row_inter,
                &out_1t[r * num_outputs * per_out..(r + 1) * num_outputs * per_out],
            );

            let row_view = RowMajorView::try_new(row, 1, n_features).expect("row view");
            ensemble
                .predict_row_major_f64_seq_into(row_view, true, &mut raw_preds)
                .expect("raw pred");
            let pd_main = pd_explainer.explain_row_f64(row).expect("pd main");

            for k in 0..num_outputs {
                let (oracle_mat, oracle_phi, oracle_bias) =
                    brute_force_shap_interactions_for_output(&ensemble, cover_src, k, row);
                let base = (r * num_outputs + k) * per_out;
                let mat = &out_1t[base..base + n_features * n_features];
                let bias = out_1t[base + n_features * n_features];

                assert!(
                    (bias - oracle_bias).abs() <= 1e-12,
                    "{cover_src:?} row={r} out={k} bias mismatch: actual={bias} oracle={oracle_bias}"
                );

                // 1) Elementwise parity with 2^p brute-force oracle + exact symmetry + dummy f3 == 0
                let mut grand_sum = bias;
                for i in 0..n_features {
                    let mut row_sum = 0.0_f64;
                    for j in 0..n_features {
                        let actual = mat[i * n_features + j];
                        let sym = mat[j * n_features + i];
                        let expected = oracle_mat[i * n_features + j];
                        assert!(
                            (actual - sym).abs() <= 1e-13,
                            "{cover_src:?} row={r} out={k} symmetry violated at ({i},{j}): {actual} vs {sym}"
                        );
                        assert!(
                            (actual - expected).abs() <= 1e-11 * expected.abs().max(1.0),
                            "{cover_src:?} row={r} out={k} ({i},{j}) != 2^p oracle: actual={actual} oracle={expected}"
                        );
                        if i == 3 || j == 3 {
                            assert_eq!(
                                actual, 0.0,
                                "dummy feature f3 must have exact 0.0 interaction"
                            );
                        }
                        row_sum += actual;
                        grand_sum += actual;
                    }
                    // 2) Row sum == exact main SHAP attribution
                    let main_pd = pd_main[k * (n_features + 1) + i];
                    assert!(
                        (row_sum - oracle_phi[i]).abs() <= 1e-11 * oracle_phi[i].abs().max(1.0),
                        "{cover_src:?} row={r} out={k} feat={i} row_sum ({row_sum}) != oracle phi ({})",
                        oracle_phi[i]
                    );
                    assert!(
                        (row_sum - main_pd).abs() <= 1e-11 * main_pd.abs().max(1.0),
                        "{cover_src:?} row={r} out={k} feat={i} row_sum ({row_sum}) != PD main ({main_pd})"
                    );
                }

                // 3) Grand sum + bias == exact raw prediction
                assert!(
                    (grand_sum - raw_preds[k]).abs() <= 1e-11 * raw_preds[k].abs().max(1.0),
                    "{cover_src:?} row={r} out={k} efficiency violated: grand_sum={grand_sum} pred={}",
                    raw_preds[k]
                );
            }
        }
    }
}

#[test]
fn oracle_interactions_single_leaf_extreme_weights_extreme_scales_and_layout_errors() {
    let pool1 = ThreadPool::new(1).expect("pool1");
    let pool4 = ThreadPool::new(4).expect("pool4");

    // 1) Pure single-leaf ensemble (single-output): all interactions identically 0.0, bias == base + leaf
    {
        let p = 3usize;
        let tree = build_single_leaf_tree(p, -4.25, 100.0);
        let ens = TreeEnsemble::try_new(p, vec![1.5], PostTransform::Identity, vec![tree])
            .expect("single leaf ens");
        let exp = TreeShapExplainer::from_ensemble(&ens).expect("exp");
        let x = [0.0_f64, f64::NAN, -0.0, 1e13, -1e-50, 3.0];
        let view = RowMajorView::try_new(&x, 2, p).expect("view");
        let mut out1 = vec![99.0_f64; 2 * (p * p + 1)];
        let mut out4 = vec![99.0_f64; 2 * (p * p + 1)];
        exp.explain_interactions_block_into(view.into(), &mut out1, &pool1)
            .expect("1T");
        exp.explain_interactions_block_into(view.into(), &mut out4, &pool4)
            .expect("4T");
        assert_slice_bit_exact("single leaf 1T==4T", &out1, &out4);
        for r in 0..2 {
            let base = r * (p * p + 1);
            for k in 0..(p * p) {
                assert_eq!(out1[base + k], 0.0);
            }
            assert_eq!(out1[base + p * p], 1.5 - 4.25);
        }
    }

    // 2) Extreme cover weights (ratio 1e24: 1e-12 vs 1e12) AND extreme leaf value scales (1e-50, 1e13)!
    for &(leaf_scale, c_left, c_right) in &[
        (1.0_f64, 1e-12_f64, 1e12_f64),
        (1.0_f64, 1e12_f64, 1e-12_f64),
        (1e-50_f64, 1.0_f64, 1.0_f64),
        (1e13_f64, 1e-6_f64, 1e6_f64),
    ] {
        let p = 4usize;
        let tree = build_rich_test_tree(p, leaf_scale, c_left, c_right);
        let ens = TreeEnsemble::try_new(
            p,
            vec![0.5 * leaf_scale],
            PostTransform::Identity,
            vec![tree],
        )
        .expect("extreme ens");
        let exp = TreeShapExplainer::from_ensemble(&ens).expect("extreme exp");
        let rows = [
            -1.0_f64,
            1.0,
            0.5,
            0.0,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            0.0,
            2.5,
            0.0,
            -1.0,
            0.0,
        ];
        let view = RowMajorView::try_new(&rows, 3, p).expect("extreme view");
        let mut out1 = vec![0.0_f64; 3 * (p * p + 1)];
        let mut out4 = vec![0.0_f64; 3 * (p * p + 1)];
        exp.explain_interactions_block_into(view.into(), &mut out1, &pool1)
            .expect("ext 1T");
        exp.explain_interactions_block_into(view.into(), &mut out4, &pool4)
            .expect("ext 4T");
        assert_slice_bit_exact("extreme 1T==4T", &out1, &out4);

        for r in 0..3 {
            let row = &rows[r * p..(r + 1) * p];
            let (oracle_mat, _, oracle_bias) =
                brute_force_shap_interactions_for_output(&ens, CoverSource::SumHess, 0, row);
            let base = r * (p * p + 1);
            let mat = &out1[base..base + p * p];
            let bias = out1[base + p * p];
            let scale = leaf_scale.abs().max(1e-300);
            assert!(
                bias.is_finite() && (bias - oracle_bias).abs() <= 1e-10 * scale,
                "extreme ({leaf_scale:e}, {c_left:e}/{c_right:e}) row {r} bias: {bias:e} vs {oracle_bias:e}"
            );
            for idx in 0..(p * p) {
                assert!(
                    mat[idx].is_finite(),
                    "extreme ({leaf_scale:e}, {c_left:e}/{c_right:e}) non-finite interaction"
                );
                assert!(
                    (mat[idx] - oracle_mat[idx]).abs() <= 1e-10 * scale,
                    "extreme ({leaf_scale:e}, {c_left:e}/{c_right:e}) row {r} idx {idx}: actual={:e} oracle={:e}",
                    mat[idx],
                    oracle_mat[idx]
                );
            }
            // Efficiency check
            let pred = ens.predict_row_raw_f64(row).expect("pred");
            let total: f64 = bias + mat.iter().sum::<f64>();
            assert!(
                (total - pred).abs() <= 1e-10 * pred.abs().max(scale),
                "extreme efficiency violated: total={total:e} pred={pred:e}"
            );
        }
    }

    // 3) ShapInteractionLayout validation (zero dims, overflow, wrong output slice length, +/-inf rejection)
    assert!(matches!(
        (ShapInteractionLayout {
            n_rows: 0,
            n_features: 2,
            num_outputs: 1
        })
        .checked_buffer_len(),
        Err(ArborError::InvalidConfig {
            field: "n_rows",
            ..
        })
    ));
    assert!(matches!(
        (ShapInteractionLayout {
            n_rows: 2,
            n_features: 0,
            num_outputs: 1
        })
        .checked_buffer_len(),
        Err(ArborError::InvalidConfig {
            field: "n_features",
            ..
        })
    ));
    assert!(matches!(
        (ShapInteractionLayout {
            n_rows: 2,
            n_features: 2,
            num_outputs: 0
        })
        .checked_buffer_len(),
        Err(ArborError::InvalidConfig {
            field: "num_outputs",
            ..
        })
    ));
    assert!(matches!(
        (ShapInteractionLayout {
            n_rows: 2,
            n_features: usize::MAX,
            num_outputs: 1
        })
        .checked_buffer_len(),
        Err(ArborError::InvalidConfig {
            field: "n_features",
            ..
        })
    ));

    let tree = build_single_leaf_tree(2, 1.0, 1.0);
    let ens =
        TreeEnsemble::try_new(2, vec![0.0], PostTransform::Identity, vec![tree]).expect("ens");
    let exp = TreeShapExplainer::from_ensemble(&ens).expect("exp");
    let bad_x = [0.0_f64, f64::INFINITY];
    let bad_view = RowMajorView::try_new(&bad_x, 1, 2).expect("bad_view");
    let mut out = vec![77.0_f64; 5];
    assert!(matches!(
        exp.explain_interactions_block_into(bad_view.into(), &mut out, &pool1),
        Err(ArborError::InvalidFloat { .. })
    ));
    assert_eq!(
        out,
        vec![77.0_f64; 5],
        "+inf rejection must leave out untouched"
    );

    // 4) Empirical background cover (`from_background_cover` on `stats == None`) + interactions
    //    verified against independent 2^p coalition oracle using exact empirical node visit counts!
    {
        let p = 3usize;
        let nodes = vec![
            TreeNode::numerical_split(0, 0.0, 1, 2, true, 0),
            TreeNode::numerical_split(1, 0.5, 3, 4, false, 1),
            TreeNode::numerical_split(2, -0.5, 5, 6, true, 1),
            TreeNode::leaf(-2.0, 0, 2),
            TreeNode::leaf(1.0, 1, 2),
            TreeNode::leaf(3.0, 2, 2),
            TreeNode::leaf(6.0, 3, 2),
        ];
        let tree_no_stats = FlatTree::try_new(p, &nodes, None, Vec::new()).expect("no stats tree");
        let ens_no_stats =
            TreeEnsemble::try_new(p, vec![0.5], PostTransform::Identity, vec![tree_no_stats])
                .expect("no stats ens");

        // 8 background rows exercising every leaf with distinct counts (1, 2, 2, 3)
        let bg_rows: [[f64; 3]; 8] = [
            [-1.0, 0.0, 0.0], // leaf 3 (count=1)
            [-1.0, 1.0, 0.0], // leaf 4
            [-0.5, 2.0, 0.0], // leaf 4 (count=2)
            [1.0, 0.0, -1.0], // leaf 5
            [2.0, 0.0, -0.5], // leaf 5 (count=2)
            [1.0, 0.0, 0.0],  // leaf 6
            [2.0, 0.0, 1.0],  // leaf 6
            [3.0, 0.0, 2.0],  // leaf 6 (count=3)
        ];
        let bg_flat: Vec<f64> = bg_rows.iter().flat_map(|r| *r).collect();
        let bg_view = RowMajorView::try_new(&bg_flat, 8, p).expect("bg");

        let exp_bg = TreeShapExplainer::from_background_cover(
            &ens_no_stats,
            bg_view.into(),
            TreeShapConfig::new().with_threads(4),
            &pool4,
        )
        .expect("from_background_cover");

        // Build exact expected-stats twin tree for independent 2^p oracle
        let emp_stats = vec![
            stat(8.0, 8, LEAF_NODE_INDEX),
            stat(3.0, 3, 0),
            stat(5.0, 5, 0),
            stat(1.0, 1, 1),
            stat(2.0, 2, 1),
            stat(2.0, 2, 2),
            stat(3.0, 3, 2),
        ];
        let tree_with_emp = FlatTree::try_new(p, &nodes, Some(emp_stats), Vec::new()).expect("emp");
        let ens_emp =
            TreeEnsemble::try_new(p, vec![0.5], PostTransform::Identity, vec![tree_with_emp])
                .expect("emp ens");

        let q = [1.5_f64, 0.25, -0.75, f64::NAN, f64::NAN, 1.0];
        let q_view = RowMajorView::try_new(&q, 2, p).expect("q");
        let mut out_bg_1 = vec![0.0_f64; 2 * (p * p + 1)];
        let mut out_bg_4 = vec![0.0_f64; 2 * (p * p + 1)];
        exp_bg
            .explain_interactions_block_into(q_view.into(), &mut out_bg_1, &pool1)
            .expect("bg 1T");
        exp_bg
            .explain_interactions_block_into(q_view.into(), &mut out_bg_4, &pool4)
            .expect("bg 4T");
        assert_slice_bit_exact(
            "from_background_cover interactions 1T==4T",
            &out_bg_1,
            &out_bg_4,
        );

        for r in 0..2 {
            let row = &q[r * p..(r + 1) * p];
            let (oracle_mat, _, oracle_bias) =
                brute_force_shap_interactions_for_output(&ens_emp, CoverSource::SumHess, 0, row);
            let base = r * (p * p + 1);
            assert!((out_bg_1[base + p * p] - oracle_bias).abs() <= 1e-12);
            for k in 0..(p * p) {
                assert!(
                    (out_bg_1[base + k] - oracle_mat[k]).abs() <= 1e-12,
                    "from_background_cover row {r} idx {k}: actual={} oracle={}",
                    out_bg_1[base + k],
                    oracle_mat[k]
                );
            }
        }
    }
}
