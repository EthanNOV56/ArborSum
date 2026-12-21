//! Independent safe scalar-oracle differential tests for large-batch, guided-dynamic parallel,
//! 1-indexed `FlatArrayTree`, and 2D L1d-tiled AVX2 `FlatArrayTreeF32` inference.
//!
//! Strictly adheres to the Independent-Oracle Rule (`AGENTS.md` §4): the reference evaluator
//! traverses `FlatTree::nodes()` directly from first principles in safe Rust with zero shared
//! fast-path helpers, verifying `0`-ULP bit identity (`single == seq == 1T == 4T == 14T`) across:
//! - `LE`, `STRICT_LT`, and `MIXED` splits; uniform `default_left`, uniform `default_right`, and
//!   mixed missing directions;
//! - Depths `0..=12` (stumps, balanced & skewed short-branch `FlatArrayTree`/`FlatArrayTreeF32`
//!   depths `1..=6`, sparse & dense Hybrid Top-6 depths `7..=12`, and mixed-depth ensembles);
//! - Multi-output `K = 1` and `K = 4` across `Identity`, `Sigmoid`, `Exp`, and `Softmax`;
//! - All 6 `RowBlockView` variants (`RowMajor`, `ColMajor`, `Csr`; `f32` & `f64`) plus strided
//!   `ColMajor` with `±inf` sentinel padding;
//! - Non-tile-aligned batch sizes (`B = 1, 63, 64, 65, 95, 96, 97, 1000, 10003`);
//! - Adversarial numerical vectors (`f64` thresholds bracketing `f32` representable boundaries,
//!   `±f32::MAX`, `±f32::MIN_POSITIVE`, `±f32::from_bits(1)`, `-0.0`, `+0.0`, `±1e-50`, `±1e13`,
//!   `+inf` splits, `NaN` columns, and earliest-row `±inf` / categorical fractional rejection).

#![forbid(unsafe_code)]

use arborsum_core::dataset::{ColMajorView, CsrView, RowBlockView, RowMajorView};
use arborsum_core::error::ArborError;
use arborsum_core::parallel::ThreadPool;
use arborsum_core::rng::Xoshiro256PlusPlus;
use arborsum_core::tree::{
    FlatTree, LGB_ZERO_AS_MISSING_THRESHOLD, PostTransform, TreeEnsemble, TreeNode,
};

/// Independent safe scalar oracle traversing a single [`FlatTree`] from first principles.
fn oracle_eval_tree(tree: &FlatTree, row: &[f64]) -> f64 {
    let nodes = tree.nodes();
    let bitsets = tree.cat_bitsets();
    let mut idx = 0usize;
    loop {
        let node = &nodes[idx];
        if node.is_leaf() {
            return node.leaf_value();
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
    for (t_idx, tree) in ens.trees().iter().enumerate() {
        out[t_idx % k] += oracle_eval_tree(tree, row);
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

#[derive(Clone, Copy)]
enum CmpMode {
    Le,
    Lt,
    Mixed,
}

#[derive(Clone, Copy)]
enum DefaultDir {
    AllLeft,
    AllRight,
    Mixed,
}

/// Builds a validated topological numerical [`FlatTree`] of exact depth `depth` with configurable
/// comparison flags, missing-value directions, leaf scale, and balanced/skewed shape.
#[allow(clippy::too_many_arguments)]
fn build_numerical_tree(
    rng: &mut Xoshiro256PlusPlus,
    n_features: usize,
    depth: usize,
    cmp: CmpMode,
    def: DefaultDir,
    skewed: bool,
    thresholds: &[f64],
    leaf_scale: f64,
) -> FlatTree {
    if depth == 0 {
        let leaf = (rng.next_f64() - 0.5) * 2.0 * leaf_scale;
        return FlatTree::try_stump(n_features, leaf, None).unwrap();
    }

    struct TempNode {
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

    let mut nodes = vec![TempNode {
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

    let mut cursor = 0usize;
    let mut split_counter = 0usize;
    while cursor < nodes.len() {
        let d = nodes[cursor].depth;
        if d < depth {
            let expand = if skewed {
                cursor == 0 || d == 0 || (cursor % 3 != 1 && nodes.len() < 192)
            } else {
                d < 7 || (cursor.is_multiple_of(4) && nodes.len() < 320)
            };
            if expand {
                let left = nodes.len();
                let right = left + 1;
                let feat = ((rng.next_u64() as usize) % n_features) as u32;
                let threshold = thresholds[(rng.next_u64() as usize) % thresholds.len()];
                let default_left = match def {
                    DefaultDir::AllLeft => true,
                    DefaultDir::AllRight => false,
                    DefaultDir::Mixed => (rng.next_u64() & 1) == 0,
                };
                let strict_lt = match cmp {
                    CmpMode::Le => false,
                    CmpMode::Lt => true,
                    CmpMode::Mixed => (split_counter & 1) == 0,
                };
                split_counter += 1;
                nodes[cursor].is_leaf = false;
                nodes[cursor].feature = feat;
                nodes[cursor].threshold = threshold;
                nodes[cursor].default_left = default_left;
                nodes[cursor].strict_lt = strict_lt;
                nodes[cursor].left = left;
                nodes[cursor].right = right;
                for _ in 0..2 {
                    nodes.push(TempNode {
                        is_leaf: true,
                        feature: 0,
                        threshold: 0.0,
                        default_left: true,
                        strict_lt: false,
                        left: 0,
                        right: 0,
                        leaf_value: (rng.next_f64() - 0.5) * 2.0 * leaf_scale,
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
        let feat = ((rng.next_u64() as usize) % n_features) as u32;
        let threshold = thresholds[(rng.next_u64() as usize) % thresholds.len()];
        let default_left = match def {
            DefaultDir::AllLeft => true,
            DefaultDir::AllRight => false,
            DefaultDir::Mixed => (rng.next_u64() & 1) == 0,
        };
        let strict_lt = match cmp {
            CmpMode::Le => false,
            CmpMode::Lt => true,
            CmpMode::Mixed => (split_counter & 1) == 0,
        };
        split_counter += 1;
        nodes[deepest].is_leaf = false;
        nodes[deepest].feature = feat;
        nodes[deepest].threshold = threshold;
        nodes[deepest].default_left = default_left;
        nodes[deepest].strict_lt = strict_lt;
        nodes[deepest].left = left;
        nodes[deepest].right = right;
        for _ in 0..2 {
            nodes.push(TempNode {
                is_leaf: true,
                feature: 0,
                threshold: 0.0,
                default_left: true,
                strict_lt: false,
                left: 0,
                right: 0,
                leaf_value: (rng.next_f64() - 0.5) * 2.0 * leaf_scale,
                depth: d + 1,
            });
        }
    }

    let mut leaf_id = 0u32;
    let flat: Vec<TreeNode> = nodes
        .iter()
        .map(|n| {
            let depth_u8 = n.depth.min(usize::from(u8::MAX)) as u8;
            if n.is_leaf {
                let id = leaf_id;
                leaf_id += 1;
                TreeNode::leaf(n.leaf_value, id, depth_u8)
            } else {
                TreeNode::numerical_split_with_flags(
                    n.feature,
                    n.threshold,
                    n.left as u32,
                    n.right as u32,
                    n.default_left,
                    n.strict_lt,
                    false,
                    depth_u8,
                )
            }
        })
        .collect();
    FlatTree::try_new(n_features, &flat, None, Vec::new()).unwrap()
}

fn assert_bits_eq(actual: &[f64], expected: &[f64], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(
            a.to_bits(),
            e.to_bits(),
            "{label}: 0-ULP bit mismatch at idx={i} (actual={a:?} [0x{:016x}], expected={e:?} [0x{:016x}])",
            a.to_bits(),
            e.to_bits()
        );
    }
}

/// Checks strict `0`-ULP bit equality everywhere on native targets and for all non-transcendental
/// paths under Miri; under Miri, transcendental `exp()` calls (`Sigmoid`, `Exp`, `Softmax`) have
/// intentional Miri interpreter ±ULP nondeterminism, so Miri checks tight relative parity there.
fn assert_pred_eq(actual: &[f64], expected: &[f64], uses_exp_transform: bool, label: &str) {
    #[cfg(miri)]
    if uses_exp_transform {
        assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
        for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
            let tol = 1e-12 * e.abs().max(1.0);
            assert!(
                (a - e).abs() <= tol,
                "{label}: Miri transcendental mismatch at idx={i} (actual={a:?}, expected={e:?}, diff={:e})",
                (a - e).abs()
            );
        }
        return;
    }
    let _ = uses_exp_transform;
    assert_bits_eq(actual, expected, label);
}

fn to_col_major<T: Copy + Default>(
    rm: &[T],
    n_rows: usize,
    n_cols: usize,
    stride: usize,
    pad: T,
) -> Vec<T> {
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

/// Exhaustively verifies `f64` split threshold -> `f32` AVX2 `FlatArrayTreeF32` narrowing across
/// EVERY tricky IEEE-754 boundary (`±f32::MAX`, `±f32::MIN_POSITIVE`, `±f32::from_bits(1)`,
/// `-0.0`, `+0.0`, `±1e-50`, `±1e13`, `±f64::MAX`, `+inf`, midpoints between consecutive `f32`
/// values, `NaN`, and `LE`/`LT`/`MIXED` × `default_left`/`default_right`/`mixed`) at `0` ULP.
#[test]
fn large_batch_f32_threshold_narrowing_adversarial_zero_ulp_oracle() {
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
            // Midpoints between adjacent `f32`s that round down or up when cast to `f32`.
            if a.is_finite() && a != f32::MAX {
                let up = f64::from(a.next_up());
                let mid = af + (up - af) * 0.25;
                let mid_hi = af + (up - af) * 0.75;
                if mid.is_finite() {
                    thresholds.push(mid);
                }
                if mid_hi.is_finite() {
                    thresholds.push(mid_hi);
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
    let n_rows: usize = if cfg!(miri) { 67 } else { 1003 };
    let mut rng = Xoshiro256PlusPlus::from_seed(0xA5A5_F32B_0001_u64);

    let mut x_f32 = vec![0.0_f32; n_rows * N_COLS];
    for (r, row) in x_f32.as_chunks_mut::<N_COLS>().0.iter_mut().enumerate() {
        for (c, cell) in row.iter_mut().enumerate() {
            *cell = if c == 6 {
                f32::NAN // all-NaN column
            } else if c == 7 {
                -0.0_f32 // constant -0.0 column
            } else {
                val_pool[(r * 7 + c * 13 + (rng.next_u64() as usize)) % val_pool.len()]
            };
        }
    }
    let x_f64: Vec<f64> = x_f32.iter().map(|&v| f64::from(v)).collect();

    let scales: &[f64] = if cfg!(miri) {
        &[1.0]
    } else {
        &[1.0e-50, 1.0e-9, 1.0, 1.0e8, 1.0e13]
    };

    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(if cfg!(miri) { 2 } else { 4 }).unwrap();

    for &leaf_scale in scales {
        for cmp in [CmpMode::Le, CmpMode::Lt, CmpMode::Mixed] {
            for def in [DefaultDir::AllLeft, DefaultDir::AllRight, DefaultDir::Mixed] {
                let mut trees = Vec::new();
                // Mix depths 0..=8 (stumps, FlatArrayTreeF32 1..=6 balanced & skewed, and hybrid 7..8)
                // to exercise 2D tree-batch transitions and every depth specialization.
                let depths: &[usize] = if cfg!(miri) {
                    &[0, 1, 3, 6, 7]
                } else {
                    &[0, 1, 2, 3, 4, 5, 6, 6, 6, 7, 8, 6, 4, 0, 5, 6, 6, 6]
                };
                for (i, &d) in depths.iter().enumerate() {
                    trees.push(build_numerical_tree(
                        &mut rng,
                        N_COLS,
                        d,
                        cmp,
                        def,
                        (i & 1) == 1,
                        &thresholds,
                        leaf_scale,
                    ));
                }
                let ens = TreeEnsemble::try_new(
                    N_COLS,
                    vec![0.125 * leaf_scale],
                    PostTransform::Identity,
                    trees,
                )
                .unwrap();

                let mut oracle = vec![0.0_f64; n_rows];
                for r in 0..n_rows {
                    let row = &x_f64[r * N_COLS..(r + 1) * N_COLS];
                    oracle[r] = oracle_eval_ensemble_row(&ens, row, true)[0];
                }

                let rv32 = RowMajorView::try_new(&x_f32, n_rows, N_COLS).unwrap();
                let mut seq = vec![0.0_f64; n_rows];
                let mut t1 = vec![0.0_f64; n_rows];
                let mut t4 = vec![0.0_f64; n_rows];
                ens.predict_row_major_f32_seq_into(rv32, true, &mut seq)
                    .unwrap();
                ens.predict_row_major_f32_into(rv32, true, &mut t1, &pool1)
                    .unwrap();
                ens.predict_row_major_f32_into(rv32, true, &mut t4, &pool4)
                    .unwrap();

                assert_bits_eq(&seq, &oracle, "adversarial f32 seq vs oracle");
                assert_bits_eq(&t1, &oracle, "adversarial f32 1T vs oracle");
                assert_bits_eq(&t4, &oracle, "adversarial f32 NT vs oracle");
            }
        }
    }
}

/// Verifies `0`-ULP parity (`single == seq == 1T == 4T == 14T`) across all 6 `RowBlockView`
/// variants + strided `ColMajor` (`±inf` in padding), multi-output `K = 1, 4`, all post-transforms,
/// depths `0..=12`, and non-tile-aligned batch sizes including `B = 1, 63, 64, 65, 95, 96, 97,
/// 1000, 10003`.
#[test]
fn large_batch_all_layouts_sizes_depths_multi_output_and_threads_zero_ulp() {
    let mut rng = Xoshiro256PlusPlus::from_seed(0x000C_AFEB_EEF1_0003_u64);
    const N_COLS: usize = 12;
    let thresholds: Vec<f64> = vec![
        -3.5,
        -1.0,
        -1.0e-7,
        -0.0,
        0.0,
        1.0e-7,
        0.5,
        1.25,
        3.5,
        f64::INFINITY,
    ];

    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(if cfg!(miri) { 2 } else { 4 }).unwrap();
    let pool14 = ThreadPool::new(if cfg!(miri) { 3 } else { 14 }).unwrap();

    // Build K=1 and K=4 ensembles spanning depths 0..=12 with LE, LT, MIXED, and mixed default_left.
    let depths: &[usize] = if cfg!(miri) {
        &[0, 1, 2, 4, 6, 7, 9, 12]
    } else {
        &[
            0, 1, 2, 3, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6, 6, 7, 8, 9, 10, 11, 12, 6, 5, 4,
        ]
    };
    let cmps = [CmpMode::Le, CmpMode::Lt, CmpMode::Mixed];
    let defs = [DefaultDir::AllLeft, DefaultDir::AllRight, DefaultDir::Mixed];

    let build_ens = |rng: &mut Xoshiro256PlusPlus, k: usize, post: PostTransform| {
        let mut trees = Vec::new();
        for (i, &d) in depths.iter().enumerate() {
            trees.push(build_numerical_tree(
                rng,
                N_COLS,
                d,
                cmps[i % cmps.len()],
                defs[(i / 3) % defs.len()],
                (i & 1) == 1,
                &thresholds,
                0.25,
            ));
        }
        while !trees.len().is_multiple_of(k) {
            trees.push(build_numerical_tree(
                rng,
                N_COLS,
                6,
                CmpMode::Mixed,
                DefaultDir::Mixed,
                false,
                &thresholds,
                0.25,
            ));
        }
        let base_scores: Vec<f64> = (0..k).map(|c| -0.3 + 0.2 * (c as f64)).collect();
        TreeEnsemble::try_new(N_COLS, base_scores, post, trees).unwrap()
    };

    let configs: Vec<(TreeEnsemble, bool, &str)> = if cfg!(miri) {
        vec![
            (
                build_ens(&mut rng, 1, PostTransform::Identity),
                false,
                "K=1 Identity",
            ),
            (
                build_ens(&mut rng, 1, PostTransform::Sigmoid),
                false,
                "K=1 Sigmoid",
            ),
            (
                build_ens(&mut rng, 4, PostTransform::Softmax),
                false,
                "K=4 Softmax",
            ),
            (
                build_ens(&mut rng, 4, PostTransform::Softmax),
                true,
                "K=4 RawMargin",
            ),
        ]
    } else {
        vec![
            (
                build_ens(&mut rng, 1, PostTransform::Identity),
                false,
                "K=1 Identity",
            ),
            (
                build_ens(&mut rng, 1, PostTransform::Sigmoid),
                false,
                "K=1 Sigmoid",
            ),
            (build_ens(&mut rng, 1, PostTransform::Exp), false, "K=1 Exp"),
            (
                build_ens(&mut rng, 4, PostTransform::Softmax),
                false,
                "K=4 Softmax",
            ),
            (
                build_ens(&mut rng, 4, PostTransform::Softmax),
                true,
                "K=4 RawMargin",
            ),
        ]
    };

    // Non-tile-aligned batch sizes exercising pointer-only, 1x/4x/8x/16x AVX2 tails, 2D sub-tiles,
    // guided dynamic chunks, and large-batch scaling.
    let batch_sizes: &[usize] = if cfg!(miri) {
        &[1, 17, 35, 65]
    } else {
        &[1, 63, 64, 65, 95, 96, 97, 1000, 10003]
    };

    let max_b = *batch_sizes.iter().max().unwrap();
    let mut x_f32_full = vec![0.0_f32; max_b * N_COLS];
    for r in 0..max_b {
        for c in 0..N_COLS {
            let u = rng.next_u64();
            x_f32_full[r * N_COLS + c] = if (u & 31) == 0 {
                f32::NAN
            } else if (u & 63) == 1 {
                -0.0_f32
            } else if (u & 63) == 2 {
                0.0_f32
            } else {
                ((rng.next_f64() - 0.5) * 8.0) as f32
            };
        }
    }
    let x_f64_full: Vec<f64> = x_f32_full.iter().map(|&v| f64::from(v)).collect();

    for (ens, raw_margin, cfg_label) in &configs {
        let k = ens.num_outputs();
        let uses_exp = !*raw_margin && ens.post_transform() != PostTransform::Identity;
        for &b in batch_sizes {
            let x32 = &x_f32_full[..b * N_COLS];
            let x64 = &x_f64_full[..b * N_COLS];

            // Independent oracle + single-row API parity check (spot-check all rows for B <= 1000,
            // plus full oracle for all rows!).
            let mut oracle = vec![0.0_f64; b * k];
            let mut single_out = vec![0.0_f64; k];
            for r in 0..b {
                let row64 = &x64[r * N_COLS..(r + 1) * N_COLS];
                let expected = oracle_eval_ensemble_row(ens, row64, *raw_margin);
                oracle[r * k..(r + 1) * k].copy_from_slice(&expected);
                if b <= 1000 || r < 32 || r + 32 >= b {
                    let row32 = &x32[r * N_COLS..(r + 1) * N_COLS];
                    if *raw_margin {
                        ens.predict_row_raw_f32_into(row32, &mut single_out)
                            .unwrap();
                    } else {
                        ens.predict_row_f32_into(row32, &mut single_out).unwrap();
                    }
                    assert_pred_eq(
                        &single_out,
                        &expected,
                        uses_exp,
                        &format!("{cfg_label} B={b} single"),
                    );
                }
            }

            // Build all 6 RowBlockView layouts + strided ColMajor with ±inf padding.
            let rm32 = RowMajorView::try_new(x32, b, N_COLS).unwrap();
            let rm64 = RowMajorView::try_new(x64, b, N_COLS).unwrap();

            let cm32_contig_buf = to_col_major(x32, b, N_COLS, b, 0.0_f32);
            let cm32_contig = ColMajorView::try_new(&cm32_contig_buf, b, N_COLS).unwrap();
            let cm64_contig_buf = to_col_major(x64, b, N_COLS, b, 0.0_f64);
            let cm64_contig = ColMajorView::try_new(&cm64_contig_buf, b, N_COLS).unwrap();

            let stride = b + 7;
            let cm32_strided_buf = to_col_major(x32, b, N_COLS, stride, f32::INFINITY);
            let cm32_strided =
                ColMajorView::try_new_strided(&cm32_strided_buf, b, N_COLS, stride).unwrap();
            let cm64_strided_buf = to_col_major(x64, b, N_COLS, stride, f64::NEG_INFINITY);
            let cm64_strided =
                ColMajorView::try_new_strided(&cm64_strided_buf, b, N_COLS, stride).unwrap();

            let (ind32, idx32, val32) = to_csr_f32(x32, b, N_COLS);
            let csr32 = CsrView::try_new(b, N_COLS, &ind32, &idx32, &val32).unwrap();
            let (ind64, idx64, val64) = to_csr_f64(x64, b, N_COLS);
            let csr64 = CsrView::try_new(b, N_COLS, &ind64, &idx64, &val64).unwrap();

            let views: Vec<(&str, RowBlockView<'_>)> = if b > 1000 && k > 1 {
                // Keep large B=10003 multi-output test fast while still checking all dense/strided
                // layouts on B=10003 for K=1 and all layouts on B <= 1000.
                vec![
                    ("RowMajorF32", RowBlockView::from(rm32)),
                    ("RowMajorF64", RowBlockView::from(rm64)),
                    ("ColMajorF32-strided", RowBlockView::from(cm32_strided)),
                ]
            } else {
                vec![
                    ("RowMajorF32", RowBlockView::from(rm32)),
                    ("RowMajorF64", RowBlockView::from(rm64)),
                    ("ColMajorF32", RowBlockView::from(cm32_contig)),
                    ("ColMajorF64", RowBlockView::from(cm64_contig)),
                    ("ColMajorF32-strided", RowBlockView::from(cm32_strided)),
                    ("ColMajorF64-strided", RowBlockView::from(cm64_strided)),
                    ("CsrF32", RowBlockView::from(csr32)),
                    ("CsrF64", RowBlockView::from(csr64)),
                ]
            };

            let mut out_seq = vec![0.0_f64; b * k];
            let mut out_1t = vec![0.0_f64; b * k];
            let mut out_4t = vec![0.0_f64; b * k];
            let mut out_14t = vec![0.0_f64; b * k];

            for (v_name, view) in views {
                ens.predict_block_seq_into(view, *raw_margin, &mut out_seq)
                    .unwrap();
                ens.predict_block_into(view, *raw_margin, &mut out_1t, &pool1)
                    .unwrap();
                ens.predict_block_into(view, *raw_margin, &mut out_4t, &pool4)
                    .unwrap();
                ens.predict_block_into(view, *raw_margin, &mut out_14t, &pool14)
                    .unwrap();

                assert_pred_eq(
                    &out_seq,
                    &oracle,
                    uses_exp,
                    &format!("{cfg_label} B={b} {v_name} seq"),
                );
                assert_pred_eq(
                    &out_1t,
                    &oracle,
                    uses_exp,
                    &format!("{cfg_label} B={b} {v_name} 1T"),
                );
                assert_pred_eq(
                    &out_4t,
                    &oracle,
                    uses_exp,
                    &format!("{cfg_label} B={b} {v_name} 4T"),
                );
                assert_pred_eq(
                    &out_14t,
                    &oracle,
                    uses_exp,
                    &format!("{cfg_label} B={b} {v_name} 14T"),
                );
            }
        }
    }
}

/// Verifies deterministic earliest-row error reporting (`±inf` and fractional categorical values)
/// under guided dynamic parallel chunking across `seq`, `1T`, `4T`, and `14T`.
#[test]
fn large_batch_guided_dynamic_earliest_error_determinism() {
    const N_COLS: usize = 6;
    let n_rows: usize = if cfg!(miri) { 97 } else { 5003 };
    let mut x = vec![1.0_f32; n_rows * N_COLS];

    // Place fractional categorical errors at two distinct rows across different guided chunks.
    let early_row = n_rows / 3 + 5;
    let late_row = (2 * n_rows) / 3 + 11;
    x[early_row * N_COLS + 2] = 2.5_f32;
    x[late_row * N_COLS + 2] = 7.25_f32;

    let cat_tree = FlatTree::try_new(
        N_COLS,
        &[
            TreeNode::categorical_split(2, 0, 1, 1, 2, true, 0),
            TreeNode::leaf(0.5, 0, 1),
            TreeNode::leaf(-0.5, 1, 1),
        ],
        None,
        vec![0b1010_u64],
    )
    .unwrap();
    let num_tree = FlatTree::try_new(
        N_COLS,
        &[
            TreeNode::numerical_split(0, 0.5, 1, 2, true, 0),
            TreeNode::leaf(0.1, 0, 1),
            TreeNode::leaf(0.2, 1, 1),
        ],
        None,
        Vec::new(),
    )
    .unwrap();
    let ens = TreeEnsemble::try_new(
        N_COLS,
        vec![0.0],
        PostTransform::Identity,
        vec![num_tree, cat_tree],
    )
    .unwrap();

    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(if cfg!(miri) { 2 } else { 4 }).unwrap();
    let pool14 = ThreadPool::new(if cfg!(miri) { 3 } else { 14 }).unwrap();
    let view = RowBlockView::from(RowMajorView::try_new(&x, n_rows, N_COLS).unwrap());

    let mut out = vec![0.0_f64; n_rows];
    let err_seq = ens
        .predict_block_seq_into(view, false, &mut out)
        .unwrap_err();
    let err_1t = ens
        .predict_block_into(view, false, &mut out, &pool1)
        .unwrap_err();
    let err_4t = ens
        .predict_block_into(view, false, &mut out, &pool4)
        .unwrap_err();
    let err_14t = ens
        .predict_block_into(view, false, &mut out, &pool14)
        .unwrap_err();

    let expected_sub = format!("at row {early_row}");
    for err in [&err_seq, &err_1t, &err_4t, &err_14t] {
        match err {
            ArborError::InvalidData { reason, .. } => {
                assert!(
                    reason.contains(&expected_sub),
                    "expected earliest row {early_row}, got: {reason}"
                );
            }
            other => panic!("expected InvalidData, got {other:?}"),
        }
    }

    // Also verify `±inf` earliest `(row, col)` across guided dynamic threads.
    let mut x_inf = vec![0.0_f32; n_rows * N_COLS];
    let inf_early_row = n_rows / 4 + 3;
    let inf_early_col = 4usize;
    let inf_late_row = (3 * n_rows) / 4 + 1;
    x_inf[inf_early_row * N_COLS + inf_early_col] = f32::NEG_INFINITY;
    x_inf[inf_late_row * N_COLS + 1] = f32::INFINITY;
    let expected_idx = inf_early_row * N_COLS + inf_early_col;
    let inf_view = RowBlockView::from(RowMajorView::try_new(&x_inf, n_rows, N_COLS).unwrap());

    for err in [
        ens.predict_block_seq_into(inf_view, false, &mut out)
            .unwrap_err(),
        ens.predict_block_into(inf_view, false, &mut out, &pool1)
            .unwrap_err(),
        ens.predict_block_into(inf_view, false, &mut out, &pool4)
            .unwrap_err(),
        ens.predict_block_into(inf_view, false, &mut out, &pool14)
            .unwrap_err(),
    ] {
        match err {
            ArborError::InvalidFloat { index, value, .. } => {
                assert_eq!(index, expected_idx);
                assert!(value.is_infinite() && value.is_sign_negative());
            }
            other => panic!("expected InvalidFloat, got {other:?}"),
        }
    }
}
