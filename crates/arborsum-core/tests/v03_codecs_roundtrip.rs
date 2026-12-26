//! Unified `v0.3` Wave C1c integration tests:
//! - `0`-ULP bit-exact `.arbor` v3 binary and RFC-8259 JSON v3 round-trips for scalar &
//!   vector-leaf `FlatTree` and `ObliviousTree` ensembles (including `-0.0`, subnormals,
//!   `1e-50..1e13`, `+inf` thresholds, categorical bitsets, empty oblivious cells, `leaf_stats`,
//!   `level_split_gains`, and Section 3 GBDT framing).
//! - Frozen `v1` `.arbor` binary and `v1`/`v2` JSON backward-compatible `0`-ULP decode.
//! - Lossless LightGBM `.txt` and XGBoost `.json` export of scalar `ObliviousTree` ensembles
//!   verified against an independent MSB-first evaluator, plus fail-closed rejection of
//!   vector-leaf (`leaf_vector_dim > 1`) interop export.
//! - Adversarial corruption, truncation, CRC-32, schema, and anti-OOM bomb rejection tests.

use arborsum_core::binning::canonicalize_f64;
use arborsum_core::error::{ArborError, Result};
use arborsum_core::io::{
    ARBOR_FORMAT_VERSION, ARBOR_MAGIC, BinaryWriter, MAX_JSON_DEPTH, SECTION_FLAG_GBDT_META,
    SECTION_FLAG_OBLIVIOUS, SECTION_FLAG_VECTOR_LEAF, TREE_ENSEMBLE_JSON_FORMAT,
    TREE_ENSEMBLE_JSON_VERSION, crc32_ieee, decode_arbor_with_gbdt_section,
    encode_arbor_with_gbdt_section, parse_json,
};
use arborsum_core::kernels::sigmoid_f64;
use arborsum_core::tree::{
    EnsembleTrees, FlatTree, LEAF_NODE_INDEX, MAX_OBLIVIOUS_DEPTH, ObliviousLeafStat,
    ObliviousSplit, ObliviousTree, PostTransform, TreeEnsemble, TreeNode, TreeNodeStat,
    exp_link_f64,
};

// ============================================================================
// Independent Bit-Exact Assertions & Reference Evaluators
// ============================================================================

fn assert_ensembles_bit_exact(a: &TreeEnsemble, b: &TreeEnsemble) {
    assert_eq!(a.n_features(), b.n_features());
    assert_eq!(a.num_outputs(), b.num_outputs());
    assert_eq!(a.leaf_vector_dim(), b.leaf_vector_dim());
    assert_eq!(a.trees_per_iteration(), b.trees_per_iteration());
    assert_eq!(a.post_transform(), b.post_transform());
    assert_eq!(a.num_trees(), b.num_trees());
    assert_eq!(a.is_oblivious(), b.is_oblivious());

    for (i, (&sa, &sb)) in a.base_scores().iter().zip(b.base_scores()).enumerate() {
        assert_eq!(
            sa.to_bits(),
            sb.to_bits(),
            "base_scores[{i}] bit mismatch: {sa:?} vs {sb:?}"
        );
    }

    match (a.tree_storage(), b.tree_storage()) {
        (EnsembleTrees::Flat(fa), EnsembleTrees::Flat(fb)) => {
            assert_eq!(fa.len(), fb.len());
            for (t_idx, (ta, tb)) in fa.iter().zip(fb.iter()).enumerate() {
                assert_eq!(ta.num_nodes(), tb.num_nodes(), "flat tree {t_idx} nodes");
                assert_eq!(
                    ta.leaf_vector_dim(),
                    tb.leaf_vector_dim(),
                    "flat tree {t_idx} dim"
                );
                assert_eq!(
                    ta.cat_bitsets(),
                    tb.cat_bitsets(),
                    "flat tree {t_idx} bitsets"
                );
                for (n_idx, (na, nb)) in ta.nodes().iter().zip(tb.nodes()).enumerate() {
                    assert_eq!(
                        na.threshold_or_value.to_bits(),
                        nb.threshold_or_value.to_bits(),
                        "flat tree {t_idx} node {n_idx} threshold_or_value"
                    );
                    assert_eq!(na.left_child, nb.left_child);
                    assert_eq!(na.right_child_or_leaf_id, nb.right_child_or_leaf_id);
                    assert_eq!(na.feature, nb.feature);
                    assert_eq!(na.cat_bitset_offset, nb.cat_bitset_offset);
                    assert_eq!(na.cat_bitset_words, nb.cat_bitset_words);
                    assert_eq!(na.flags, nb.flags);
                    assert_eq!(na.depth, nb.depth);
                    assert_eq!(na.reserved, nb.reserved);
                }
                match (ta.leaf_values(), tb.leaf_values()) {
                    (None, None) => {}
                    (Some(va), Some(vb)) => {
                        assert_eq!(va.len(), vb.len());
                        for (i, (&xa, &xb)) in va.iter().zip(vb.iter()).enumerate() {
                            assert_eq!(
                                xa.to_bits(),
                                xb.to_bits(),
                                "flat tree {t_idx} leaf_values[{i}] bit mismatch: {xa:?} vs {xb:?}"
                            );
                        }
                    }
                    (x, y) => panic!(
                        "flat tree {t_idx} leaf_values presence mismatch: {} vs {}",
                        x.is_some(),
                        y.is_some()
                    ),
                }
                match (ta.stats(), tb.stats()) {
                    (None, None) => {}
                    (Some(sa), Some(sb)) => {
                        assert_eq!(sa.len(), sb.len());
                        for (s_idx, (xa, xb)) in sa.iter().zip(sb).enumerate() {
                            assert_eq!(xa.sum_hess.to_bits(), xb.sum_hess.to_bits());
                            assert_eq!(xa.base_value.to_bits(), xb.base_value.to_bits());
                            assert_eq!(xa.split_gain.to_bits(), xb.split_gain.to_bits());
                            assert_eq!(xa.sample_count, xb.sample_count);
                            assert_eq!(xa.parent, xb.parent);
                            let _ = s_idx;
                        }
                    }
                    (x, y) => panic!(
                        "flat tree {t_idx} stats presence mismatch: {} vs {}",
                        x.is_some(),
                        y.is_some()
                    ),
                }
            }
        }
        (EnsembleTrees::Oblivious(oa), EnsembleTrees::Oblivious(ob)) => {
            assert_eq!(oa.len(), ob.len());
            for (t_idx, (ta, tb)) in oa.iter().zip(ob.iter()).enumerate() {
                assert_eq!(ta.depth(), tb.depth(), "oblivious tree {t_idx} depth");
                assert_eq!(
                    ta.leaf_vector_dim(),
                    tb.leaf_vector_dim(),
                    "oblivious tree {t_idx} dim"
                );
                assert_eq!(
                    ta.cat_bitsets(),
                    tb.cat_bitsets(),
                    "oblivious tree {t_idx} bitsets"
                );
                for (s_idx, (sa, sb)) in ta.splits().iter().zip(tb.splits()).enumerate() {
                    assert_eq!(
                        sa.threshold.to_bits(),
                        sb.threshold.to_bits(),
                        "oblivious tree {t_idx} split {s_idx} threshold"
                    );
                    assert_eq!(sa.feature, sb.feature);
                    assert_eq!(sa.cat_bitset_offset, sb.cat_bitset_offset);
                    assert_eq!(sa.cat_bitset_words, sb.cat_bitset_words);
                    assert_eq!(sa.flags, sb.flags);
                    assert_eq!(sa.reserved, sb.reserved);
                }
                assert_eq!(ta.leaf_values().len(), tb.leaf_values().len());
                for (i, (&xa, &xb)) in ta
                    .leaf_values()
                    .iter()
                    .zip(tb.leaf_values().iter())
                    .enumerate()
                {
                    assert_eq!(
                        xa.to_bits(),
                        xb.to_bits(),
                        "oblivious tree {t_idx} leaf_values[{i}] bit mismatch: {xa:?} vs {xb:?}"
                    );
                }
                match (ta.leaf_stats(), tb.leaf_stats()) {
                    (None, None) => {}
                    (Some(sa), Some(sb)) => {
                        assert_eq!(sa.len(), sb.len());
                        for (i, (xa, xb)) in sa.iter().zip(sb.iter()).enumerate() {
                            assert_eq!(
                                xa.sum_hess.to_bits(),
                                xb.sum_hess.to_bits(),
                                "oblivious tree {t_idx} leaf_stats[{i}].sum_hess"
                            );
                            assert_eq!(xa.sample_count, xb.sample_count);
                        }
                    }
                    (x, y) => panic!(
                        "oblivious tree {t_idx} leaf_stats presence mismatch: {} vs {}",
                        x.is_some(),
                        y.is_some()
                    ),
                }
                match (ta.level_split_gains(), tb.level_split_gains()) {
                    (None, None) => {}
                    (Some(ga), Some(gb)) => {
                        assert_eq!(ga.len(), gb.len());
                        for (i, (&xa, &xb)) in ga.iter().zip(gb.iter()).enumerate() {
                            assert_eq!(
                                xa.to_bits(),
                                xb.to_bits(),
                                "oblivious tree {t_idx} level_split_gains[{i}]"
                            );
                        }
                    }
                    (x, y) => panic!(
                        "oblivious tree {t_idx} level_split_gains presence mismatch: {} vs {}",
                        x.is_some(),
                        y.is_some()
                    ),
                }
            }
        }
        _ => panic!("storage variant mismatch"),
    }
}

struct SplitSpec {
    is_cat: bool,
    is_cat_right: bool,
    is_strict_lt: bool,
    is_zero_as_missing: bool,
    default_left: bool,
    threshold: f64,
    cat_offset: u32,
    cat_words: u16,
}

fn eval_split_goes_left(spec: SplitSpec, bitsets: &[u64], val: f64) -> bool {
    if spec.is_cat {
        if val.is_nan() {
            spec.default_left
        } else {
            let v = canonicalize_f64(val);
            assert_eq!(v.fract(), 0.0, "non-integer categorical value {val}");
            if spec.is_cat_right {
                if v < 0.0 || v > f64::from(u32::MAX) {
                    true
                } else {
                    let code = v as u32;
                    let w = (code >> 6) as usize;
                    let in_right = w < usize::from(spec.cat_words)
                        && ((bitsets[(spec.cat_offset as usize) + w] >> (code & 63)) & 1) != 0;
                    !in_right
                }
            } else if v < 0.0 || v > f64::from(u32::MAX) {
                spec.default_left
            } else {
                let code = v as u32;
                let w = (code >> 6) as usize;
                if w >= usize::from(spec.cat_words) {
                    spec.default_left
                } else {
                    ((bitsets[(spec.cat_offset as usize) + w] >> (code & 63)) & 1) != 0
                }
            }
        }
    } else {
        let is_missing =
            val.is_nan() || (spec.is_zero_as_missing && val.abs() <= TreeNode::LGB_ZERO_THRESHOLD);
        if is_missing {
            spec.default_left
        } else if spec.is_strict_lt {
            val < spec.threshold
        } else {
            val <= spec.threshold
        }
    }
}

/// Independent reference evaluator supporting both `FlatTree` and `ObliviousTree` (scalar and
/// vector-leaf).
fn eval_ensemble_independent(
    ens: &TreeEnsemble,
    row: &[f64],
    raw_margin: bool,
) -> Result<Vec<f64>> {
    let mut out = ens.base_scores().to_vec();
    let num_outputs = ens.num_outputs();
    let k = ens.leaf_vector_dim() as usize;
    match ens.tree_storage() {
        EnsembleTrees::Flat(trees) => {
            for (t_idx, tree) in trees.iter().enumerate() {
                let nodes = tree.nodes();
                let bitsets = tree.cat_bitsets();
                let mut idx = 0usize;
                loop {
                    let node = nodes[idx];
                    if node.is_leaf() {
                        if k == 1 {
                            out[t_idx % num_outputs] += node.leaf_value();
                        } else {
                            let vals = tree.leaf_value_slice(node.leaf_id()).unwrap();
                            for o in 0..k {
                                out[o] += vals[o];
                            }
                        }
                        break;
                    }
                    let go_left = eval_split_goes_left(
                        SplitSpec {
                            is_cat: node.is_categorical(),
                            is_cat_right: node.is_cat_right_bitset(),
                            is_strict_lt: node.is_strict_lt(),
                            is_zero_as_missing: node.is_zero_as_missing(),
                            default_left: node.default_left(),
                            threshold: node.threshold(),
                            cat_offset: node.cat_bitset_offset,
                            cat_words: node.cat_bitset_words,
                        },
                        bitsets,
                        row[node.feature as usize],
                    );
                    idx = if go_left {
                        node.left_child as usize
                    } else {
                        node.right_child() as usize
                    };
                }
            }
        }
        EnsembleTrees::Oblivious(trees) => {
            for (t_idx, tree) in trees.iter().enumerate() {
                let bitsets = tree.cat_bitsets();
                let mut leaf_id = 0usize;
                for split in tree.splits() {
                    let go_left = eval_split_goes_left(
                        SplitSpec {
                            is_cat: split.is_categorical(),
                            is_cat_right: split.is_cat_right_bitset(),
                            is_strict_lt: split.is_strict_lt(),
                            is_zero_as_missing: split.is_zero_as_missing(),
                            default_left: split.default_left(),
                            threshold: split.threshold(),
                            cat_offset: split.cat_bitset_offset,
                            cat_words: split.cat_bitset_words,
                        },
                        bitsets,
                        row[split.feature as usize],
                    );
                    leaf_id = (leaf_id << 1) | usize::from(!go_left);
                }
                let vals = tree.leaf_value_slice(leaf_id as u32).unwrap();
                if k == 1 {
                    out[t_idx % num_outputs] += vals[0];
                } else {
                    for o in 0..k {
                        out[o] += vals[o];
                    }
                }
            }
        }
    }

    if !raw_margin {
        match ens.post_transform() {
            PostTransform::Identity => {}
            PostTransform::Sigmoid => {
                for v in &mut out {
                    *v = sigmoid_f64(*v);
                }
            }
            PostTransform::Exp => {
                for v in &mut out {
                    *v = exp_link_f64(*v);
                }
            }
            PostTransform::Softmax => {
                let max_v = out.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let mut sum = 0.0_f64;
                for v in &mut out {
                    let e = (*v - max_v).exp();
                    *v = e;
                    sum += e;
                }
                for v in &mut out {
                    *v /= sum;
                }
            }
        }
    }
    Ok(out)
}

fn adversarial_leaf_palette() -> [f64; 14] {
    [
        -0.0,
        0.0,
        f64::from_bits(1),
        -f64::from_bits(1),
        f64::MIN_POSITIVE,
        1e-50,
        -1e-50,
        1e-9,
        1.0,
        -1.0,
        1e8,
        1e13,
        -1e13,
        f64::MAX.next_down(),
    ]
}

fn seal_crc(mut body: Vec<u8>) -> Vec<u8> {
    let crc = crc32_ieee(&body);
    body.extend_from_slice(&crc.to_le_bytes());
    body
}

// ============================================================================
// 1. Binary v3 & JSON v3 0-ULP Round-Trips (Flat & Oblivious, Scalar & Vector)
// ============================================================================

#[test]
fn v03_binary_and_json_roundtrip_scalar_and_vector_flat_trees() {
    assert_eq!(ARBOR_FORMAT_VERSION, 3);
    assert_eq!(TREE_ENSEMBLE_JSON_FORMAT, "arborsum.tree_ensemble.v3");
    assert_eq!(TREE_ENSEMBLE_JSON_VERSION, 3);

    let palette = adversarial_leaf_palette();

    // --- Scalar FlatTree (K = 1) with +inf, categorical, extended flags, adversarial leaves ---
    let t_scalar_0 = FlatTree::try_new(
        4,
        &[
            TreeNode::numerical_split(0, f64::INFINITY, 1, 2, true, 0),
            TreeNode::categorical_split(2, 0, 2, 3, 4, false, 1),
            TreeNode::leaf(palette[0], 0, 1),  // -0.0
            TreeNode::leaf(palette[2], 1, 2),  // min subnormal
            TreeNode::leaf(palette[11], 2, 2), // 1e13
        ],
        Some(vec![
            TreeNodeStat {
                sum_hess: 100.5,
                base_value: -0.0,
                split_gain: 1e-50,
                sample_count: 100,
                parent: LEAF_NODE_INDEX,
            },
            TreeNodeStat {
                sum_hess: 60.25,
                base_value: f64::from_bits(1),
                split_gain: 1e8,
                sample_count: 60,
                parent: 0,
            },
            TreeNodeStat {
                sum_hess: 40.25,
                base_value: 0.0,
                split_gain: 0.0,
                sample_count: 40,
                parent: 0,
            },
            TreeNodeStat {
                sum_hess: 20.0,
                base_value: -1e-50,
                split_gain: 0.0,
                sample_count: 20,
                parent: 1,
            },
            TreeNodeStat {
                sum_hess: 40.25,
                base_value: 1e13,
                split_gain: 0.0,
                sample_count: 40,
                parent: 1,
            },
        ]),
        vec![u64::MAX, 0x0123_4567_89AB_CDEF],
    )
    .unwrap();
    let t_scalar_1 = FlatTree::try_stump(4, palette[5], None).unwrap(); // 1e-50
    let scalar_ens = TreeEnsemble::try_new(
        4,
        vec![-0.0],
        PostTransform::Identity,
        vec![t_scalar_0, t_scalar_1],
    )
    .unwrap();

    // Binary v3 round-trip + GBDT Section 3 framing
    let bin = scalar_ens.to_arbor_bytes();
    let dec_bin = TreeEnsemble::from_arbor_bytes(&bin).unwrap();
    assert_ensembles_bit_exact(&scalar_ens, &dec_bin);

    let framed = encode_arbor_with_gbdt_section(&scalar_ens, Some(b"gbdt-v3-flat-scalar"));
    let (dec_f, sec3) = decode_arbor_with_gbdt_section(&framed).unwrap();
    assert_ensembles_bit_exact(&scalar_ens, &dec_f);
    assert_eq!(sec3, Some(&b"gbdt-v3-flat-scalar"[..]));

    // JSON v3 round-trip
    let json = scalar_ens.to_json_string().unwrap();
    assert!(json.contains("\"format\":\"arborsum.tree_ensemble.v3\""));
    assert!(json.contains("\"version\":3"));
    assert!(json.contains("\"tree_type\":\"flat\""));
    assert!(json.contains("\"leaf_vector_dim\":1"));
    let dec_json = TreeEnsemble::from_json_str(&json).unwrap();
    assert_ensembles_bit_exact(&scalar_ens, &dec_json);

    // --- Vector-leaf FlatTree (K = 2 Identity and K = 7 Softmax) ---
    for (k, pt) in [
        (2usize, PostTransform::Identity),
        (7, PostTransform::Softmax),
    ] {
        let nodes = vec![
            TreeNode::numerical_split_with_flags(0, -1.25, 1, 2, true, false, false, 0),
            TreeNode::categorical_split_right_bitset(3, 0, 1, 3, 4, true, 1),
            TreeNode::leaf(0.0, 0, 1),
            TreeNode::leaf(0.0, 1, 2),
            TreeNode::leaf(0.0, 2, 2),
        ];
        let mut slab0 = Vec::with_capacity(3 * k);
        for i in 0..(3 * k) {
            slab0.push(palette[i % palette.len()]);
        }
        let stats0 = vec![
            TreeNodeStat {
                sum_hess: 50.0,
                base_value: 0.0,
                split_gain: 5.5,
                sample_count: 50,
                parent: LEAF_NODE_INDEX,
            },
            TreeNodeStat {
                sum_hess: 30.0,
                base_value: 0.0,
                split_gain: 1.25,
                sample_count: 30,
                parent: 0,
            },
            TreeNodeStat {
                sum_hess: 20.0,
                base_value: 0.0,
                split_gain: 0.0,
                sample_count: 20,
                parent: 0,
            },
            TreeNodeStat {
                sum_hess: 12.0,
                base_value: 0.0,
                split_gain: 0.0,
                sample_count: 12,
                parent: 1,
            },
            TreeNodeStat {
                sum_hess: 18.0,
                base_value: 0.0,
                split_gain: 0.0,
                sample_count: 18,
                parent: 1,
            },
        ];
        let t0 = FlatTree::try_new_vector(
            4,
            &nodes,
            k as u32,
            Some(&slab0),
            Some(stats0),
            vec![0xDEAD_BEEF_0000_0005],
        )
        .unwrap();
        let stump_vals: Vec<f64> = (0..k).map(|i| palette[(i + 3) % palette.len()]).collect();
        let t1 = FlatTree::try_vector_stump(4, &stump_vals, None).unwrap();

        let bases: Vec<f64> = (0..k).map(|i| palette[(i + 5) % palette.len()]).collect();
        let ens = TreeEnsemble::try_new_with_leaf_dim(4, bases.clone(), pt, k as u32, vec![t0, t1])
            .unwrap();

        let bin = ens.to_arbor_bytes();
        let flags = u16::from_le_bytes([bin[6], bin[7]]);
        assert_eq!(flags, SECTION_FLAG_VECTOR_LEAF);
        let dec_bin = TreeEnsemble::from_arbor_bytes(&bin).unwrap();
        assert_ensembles_bit_exact(&ens, &dec_bin);

        let framed = encode_arbor_with_gbdt_section(&ens, Some(b"gbdt-vec-flat"));
        let (dec_f, sec3) = decode_arbor_with_gbdt_section(&framed).unwrap();
        assert_ensembles_bit_exact(&ens, &dec_f);
        assert_eq!(sec3, Some(&b"gbdt-vec-flat"[..]));

        let json = ens.to_json_string().unwrap();
        assert!(json.contains(&format!("\"leaf_vector_dim\":{k}")));
        let dec_json = TreeEnsemble::from_json_str(&json).unwrap();
        assert_ensembles_bit_exact(&ens, &dec_json);

        // Empty vector-leaf flat ensemble round-trips with exact leaf_vector_dim.
        let empty = TreeEnsemble::try_empty_with_leaf_dim(4, bases, pt, k as u32).unwrap();
        assert_ensembles_bit_exact(
            &empty,
            &TreeEnsemble::from_arbor_bytes(&empty.to_arbor_bytes()).unwrap(),
        );
        assert_ensembles_bit_exact(
            &empty,
            &TreeEnsemble::from_json_str(&empty.to_json_string().unwrap()).unwrap(),
        );
    }
}

fn build_oblivious_tree(
    n_features: usize,
    depth: usize,
    k: usize,
    with_cat: bool,
    with_stats: bool,
    with_empty_cells: bool,
    with_gains: bool,
) -> ObliviousTree {
    let palette = adversarial_leaf_palette();
    let mut splits = Vec::with_capacity(depth);
    let mut bitsets = Vec::new();

    for lvl in 0..depth {
        if with_cat && lvl % 3 == 1 {
            let offset = bitsets.len() as u32;
            bitsets.push(0x0000_0000_0000_0055_u64 ^ (1u64 << (lvl + 2)));
            if lvl == 4 {
                bitsets.push(0x8000_0000_0000_0001_u64);
                splits.push(ObliviousSplit::categorical(
                    (lvl % n_features) as u32,
                    offset,
                    2,
                    lvl % 2 == 0,
                ));
            } else {
                splits.push(ObliviousSplit::categorical(
                    (lvl % n_features) as u32,
                    offset,
                    1,
                    lvl % 2 == 0,
                ));
            }
        } else if lvl == depth.saturating_sub(1) && depth >= 4 {
            splits.push(ObliviousSplit::numerical(
                (lvl % n_features) as u32,
                f64::INFINITY,
                true,
            ));
        } else {
            let thresh = (lvl as f64) * 0.5 - 1.25;
            splits.push(ObliviousSplit::numerical(
                (lvl % n_features) as u32,
                thresh,
                lvl % 2 == 0,
            ));
        }
    }

    let num_leaves = 1usize << depth;
    let mut leaf_values = Vec::with_capacity(num_leaves * k);
    for i in 0..(num_leaves * k) {
        leaf_values.push(palette[(i + depth) % palette.len()]);
    }

    let leaf_stats = if with_stats {
        let mut stats = Vec::with_capacity(num_leaves);
        for leaf in 0..num_leaves {
            if with_empty_cells && leaf % 3 == 0 && leaf + 1 < num_leaves {
                // Legitimate empty symmetric cell: sample_count == 0, sum_hess == 0.0.
                stats.push(ObliviousLeafStat {
                    sum_hess: 0.0,
                    sample_count: 0,
                });
            } else {
                stats.push(ObliviousLeafStat {
                    sum_hess: (leaf as f64) * 0.75 + 1.25,
                    sample_count: (leaf as u32) + 1,
                });
            }
        }
        Some(stats)
    } else {
        None
    };

    let level_split_gains = if with_gains {
        Some(
            (0..depth)
                .map(|lvl| if lvl == 0 { 0.0 } else { 1.5 * (lvl as f64) })
                .collect(),
        )
    } else {
        None
    };

    ObliviousTree::try_new(
        n_features,
        &splits,
        &leaf_values,
        k as u32,
        bitsets,
        leaf_stats,
        level_split_gains,
    )
    .unwrap()
}

#[test]
fn v03_binary_and_json_roundtrip_scalar_and_vector_oblivious_trees() {
    let palette = adversarial_leaf_palette();

    // --- Scalar ObliviousTree: D = 0, 4, 8 with categorical + numerical + empty cells + stats + gains ---
    let ot_d0 = ObliviousTree::try_stump(
        6,
        &[-0.0],
        Some(ObliviousLeafStat {
            sum_hess: 42.5,
            sample_count: 42,
        }),
    )
    .unwrap();
    let ot_d4 = build_oblivious_tree(6, 4, 1, true, true, true, true);
    let ot_d8 = build_oblivious_tree(6, 8, 1, true, true, true, false);
    let ot_plain = build_oblivious_tree(6, 3, 1, false, false, false, true);

    let scalar_obliv_ens = TreeEnsemble::from_oblivious(
        6,
        vec![f64::from_bits(1)],
        PostTransform::Sigmoid,
        1,
        vec![ot_d0, ot_d4, ot_d8, ot_plain],
    )
    .unwrap();

    let bin = scalar_obliv_ens.to_arbor_bytes();
    let flags = u16::from_le_bytes([bin[6], bin[7]]);
    assert_eq!(flags, SECTION_FLAG_OBLIVIOUS);
    let dec_bin = TreeEnsemble::from_arbor_bytes(&bin).unwrap();
    assert_ensembles_bit_exact(&scalar_obliv_ens, &dec_bin);

    let framed = encode_arbor_with_gbdt_section(&scalar_obliv_ens, Some(b"gbdt-obliv-scalar"));
    let (dec_f, sec3) = decode_arbor_with_gbdt_section(&framed).unwrap();
    assert_ensembles_bit_exact(&scalar_obliv_ens, &dec_f);
    assert_eq!(sec3, Some(&b"gbdt-obliv-scalar"[..]));

    let json = scalar_obliv_ens.to_json_string().unwrap();
    assert!(json.contains("\"tree_type\":\"oblivious\""));
    assert!(json.contains("\"leaf_vector_dim\":1"));
    assert!(json.contains("\"threshold_pos_inf\":true"));
    let dec_json = TreeEnsemble::from_json_str(&json).unwrap();
    assert_ensembles_bit_exact(&scalar_obliv_ens, &dec_json);

    // --- Vector-leaf ObliviousTree: K = 4 (Identity) and K = 7 (Softmax) ---
    for (k, pt) in [
        (4usize, PostTransform::Identity),
        (7, PostTransform::Softmax),
    ] {
        let t0 = ObliviousTree::try_stump(6, &palette[..k], None).unwrap();
        let t1 = build_oblivious_tree(6, 3, k, true, true, true, true);
        let t2 = build_oblivious_tree(6, 5, k, true, true, false, false);
        let bases: Vec<f64> = (0..k).map(|i| palette[(i + 2) % palette.len()]).collect();
        let ens =
            TreeEnsemble::from_oblivious(6, bases.clone(), pt, k as u32, vec![t0, t1, t2]).unwrap();

        let bin = ens.to_arbor_bytes();
        let flags = u16::from_le_bytes([bin[6], bin[7]]);
        assert_eq!(flags, SECTION_FLAG_OBLIVIOUS | SECTION_FLAG_VECTOR_LEAF);
        let dec_bin = TreeEnsemble::from_arbor_bytes(&bin).unwrap();
        assert_ensembles_bit_exact(&ens, &dec_bin);

        let framed = encode_arbor_with_gbdt_section(&ens, Some(b"gbdt-obliv-vec"));
        let flags_f = u16::from_le_bytes([framed[6], framed[7]]);
        assert_eq!(
            flags_f,
            SECTION_FLAG_GBDT_META | SECTION_FLAG_OBLIVIOUS | SECTION_FLAG_VECTOR_LEAF
        );
        let (dec_f, sec3) = decode_arbor_with_gbdt_section(&framed).unwrap();
        assert_ensembles_bit_exact(&ens, &dec_f);
        assert_eq!(sec3, Some(&b"gbdt-obliv-vec"[..]));

        let json = ens.to_json_string().unwrap();
        assert!(json.contains("\"tree_type\":\"oblivious\""));
        assert!(json.contains(&format!("\"leaf_vector_dim\":{k}")));
        let dec_json = TreeEnsemble::from_json_str(&json).unwrap();
        assert_ensembles_bit_exact(&ens, &dec_json);

        // Empty vector-leaf oblivious ensemble preserves storage kind & leaf_vector_dim.
        let empty = TreeEnsemble::try_empty_oblivious(6, bases, pt, k as u32).unwrap();
        assert_ensembles_bit_exact(
            &empty,
            &TreeEnsemble::from_arbor_bytes(&empty.to_arbor_bytes()).unwrap(),
        );
        assert_ensembles_bit_exact(
            &empty,
            &TreeEnsemble::from_json_str(&empty.to_json_string().unwrap()).unwrap(),
        );
    }
}

// ============================================================================
// 2. Frozen v1 Binary & v1/v2 JSON Backward-Compatible 0-ULP Decode
// ============================================================================

/// Encodes an exact historical `.arbor` v1 wire-format stream (version = 1, no `leaf_vector_dim`
/// prefix in Section 2) to verify 0-ULP backward-compatible decoding.
fn encode_legacy_arbor_v1(ensemble: &TreeEnsemble, gbdt_section_body: Option<&[u8]>) -> Vec<u8> {
    let trees = ensemble.flat_trees().unwrap();
    let mut sec2 = BinaryWriter::new();
    for &b in ensemble.base_scores() {
        sec2.write_f64(b);
    }
    for tree in trees {
        let nodes = tree.nodes();
        let stats = tree.stats();
        let bitsets = tree.cat_bitsets();
        sec2.write_u32(nodes.len() as u32);
        sec2.write_u8(if stats.is_some() { 0x01 } else { 0x00 });
        sec2.write_bytes(&[0u8; 3]);
        sec2.write_u32(bitsets.len() as u32);
        for node in nodes {
            sec2.write_f64(node.threshold_or_value);
            sec2.write_u32(node.left_child);
            sec2.write_u32(node.right_child_or_leaf_id);
            sec2.write_u32(node.feature);
            sec2.write_u32(node.cat_bitset_offset);
            sec2.write_u16(node.cat_bitset_words);
            sec2.write_u8(node.flags);
            sec2.write_u8(node.depth);
            sec2.write_u32(node.reserved);
        }
        if let Some(st) = stats {
            for s in st {
                sec2.write_f64(s.sum_hess);
                sec2.write_f64(s.base_value);
                sec2.write_f64(s.split_gain);
                sec2.write_u32(s.sample_count);
                sec2.write_u32(s.parent);
            }
        }
        for &w in bitsets {
            sec2.write_u64(w);
        }
    }

    let mut w = BinaryWriter::new();
    w.write_bytes(&ARBOR_MAGIC);
    w.write_u16(1); // v1
    w.write_u16(if gbdt_section_body.is_some() {
        SECTION_FLAG_GBDT_META
    } else {
        0
    });
    w.write_u32(ensemble.n_features() as u32);
    w.write_u32(ensemble.num_outputs() as u32);
    let pt_tag = match ensemble.post_transform() {
        PostTransform::Identity => 0u8,
        PostTransform::Sigmoid => 1,
        PostTransform::Exp => 2,
        PostTransform::Softmax => 3,
    };
    w.write_u8(pt_tag);
    w.write_bytes(&[0u8; 3]);
    w.write_u32(trees.len() as u32);
    w.write_u64(sec2.len() as u64);
    w.write_bytes(sec2.as_slice());
    if let Some(sec3) = gbdt_section_body {
        w.write_bytes(b"GBDT");
        w.write_u64(sec3.len() as u64);
        w.write_bytes(sec3);
    }
    seal_crc(w.into_vec())
}

#[test]
fn v03_backward_compat_decode_frozen_v1_binary_and_v1_v2_json() {
    let min_sub = f64::from_bits(1);
    let t0 = FlatTree::try_new(
        3,
        &[
            TreeNode::numerical_split(0, f64::INFINITY, 1, 2, true, 0),
            TreeNode::categorical_split(1, 0, 1, 3, 4, false, 1),
            TreeNode::leaf(-0.0, 0, 1),
            TreeNode::leaf(min_sub, 1, 2),
            TreeNode::leaf(-1e-50, 2, 2),
        ],
        Some(vec![
            TreeNodeStat {
                sum_hess: 10.0,
                base_value: 0.25,
                split_gain: 2.0,
                sample_count: 10,
                parent: LEAF_NODE_INDEX,
            },
            TreeNodeStat {
                sum_hess: 6.0,
                base_value: 0.5,
                split_gain: 1.0,
                sample_count: 6,
                parent: 0,
            },
            TreeNodeStat {
                sum_hess: 4.0,
                base_value: -0.0,
                split_gain: 0.0,
                sample_count: 4,
                parent: 0,
            },
            TreeNodeStat {
                sum_hess: 2.0,
                base_value: min_sub,
                split_gain: 0.0,
                sample_count: 2,
                parent: 1,
            },
            TreeNodeStat {
                sum_hess: 4.0,
                base_value: -1e-50,
                split_gain: 0.0,
                sample_count: 4,
                parent: 1,
            },
        ]),
        vec![0x0123_4567_89AB_CDEF],
    )
    .unwrap();
    let expected = TreeEnsemble::try_new(3, vec![-0.0], PostTransform::Sigmoid, vec![t0]).unwrap();

    // 1. Decode legacy v1 binary (pure & with Section 3 GBDT payload).
    let v1_bytes = encode_legacy_arbor_v1(&expected, None);
    let decoded_v1 = TreeEnsemble::from_arbor_bytes(&v1_bytes).unwrap();
    assert_ensembles_bit_exact(&expected, &decoded_v1);

    let v1_gbdt = encode_legacy_arbor_v1(&expected, Some(b"legacy-gbdt-v1"));
    let (decoded_v1_gbdt, sec3) = decode_arbor_with_gbdt_section(&v1_gbdt).unwrap();
    assert_ensembles_bit_exact(&expected, &decoded_v1_gbdt);
    assert_eq!(sec3, Some(&b"legacy-gbdt-v1"[..]));

    // 2. Legacy v1 binary with v3-only section flags (OBLIVIOUS / VECTOR_LEAF) MUST fail closed.
    for bad_flag in [SECTION_FLAG_OBLIVIOUS, SECTION_FLAG_VECTOR_LEAF] {
        let mut body = v1_bytes[..v1_bytes.len() - 4].to_vec();
        let le = bad_flag.to_le_bytes();
        body[6] = le[0];
        body[7] = le[1];
        assert!(matches!(
            TreeEnsemble::from_arbor_bytes(&seal_crc(body)),
            Err(ArborError::InvalidData { .. })
        ));
    }

    // 3. Decode frozen v1 JSON literal (exact v0.1/v0.2 wire schema: no `tree_type` or `leaf_vector_dim`).
    let frozen_v1_json = r#"{"format":"arborsum.tree_ensemble.v1","version":1,"n_features":3,"num_outputs":1,"post_transform":"sigmoid","base_scores":[-0.0],"trees":[{"nodes":[{"threshold":null,"threshold_pos_inf":true,"left_child":1,"right_child_or_leaf_id":2,"feature":0,"cat_bitset_offset":0,"cat_bitset_words":0,"flags":2,"depth":0,"reserved":0},{"threshold":0,"left_child":3,"right_child_or_leaf_id":4,"feature":1,"cat_bitset_offset":0,"cat_bitset_words":1,"flags":4,"depth":1,"reserved":0},{"threshold":-0.0,"left_child":4294967295,"right_child_or_leaf_id":0,"feature":0,"cat_bitset_offset":0,"cat_bitset_words":0,"flags":1,"depth":1,"reserved":0},{"threshold":5e-324,"left_child":4294967295,"right_child_or_leaf_id":1,"feature":0,"cat_bitset_offset":0,"cat_bitset_words":0,"flags":1,"depth":2,"reserved":0},{"threshold":-1e-50,"left_child":4294967295,"right_child_or_leaf_id":2,"feature":0,"cat_bitset_offset":0,"cat_bitset_words":0,"flags":1,"depth":2,"reserved":0}],"stats":[{"sum_hess":10,"base_value":0.25,"split_gain":2,"sample_count":10,"parent":4294967295},{"sum_hess":6,"base_value":0.5,"split_gain":1,"sample_count":6,"parent":0},{"sum_hess":4,"base_value":-0.0,"split_gain":0,"sample_count":4,"parent":0},{"sum_hess":2,"base_value":5e-324,"split_gain":0,"sample_count":2,"parent":1},{"sum_hess":4,"base_value":-1e-50,"split_gain":0,"sample_count":4,"parent":1}],"cat_bitsets":["0123456789abcdef"]}]}"#;
    let dec_v1_json = TreeEnsemble::from_json_str(frozen_v1_json).unwrap();
    assert_ensembles_bit_exact(&expected, &dec_v1_json);

    // 4. Decode frozen v2 JSON literal.
    let frozen_v2_json = frozen_v1_json
        .replace("arborsum.tree_ensemble.v1", "arborsum.tree_ensemble.v2")
        .replace("\"version\":1", "\"version\":2");
    let dec_v2_json = TreeEnsemble::from_json_str(&frozen_v2_json).unwrap();
    assert_ensembles_bit_exact(&expected, &dec_v2_json);

    // 5. Mismatched format/version pairs and v1/v2 with oblivious/vector-leaf fields fail closed.
    let bad_mismatch = frozen_v1_json.replace("\"version\":1", "\"version\":3");
    assert!(matches!(
        TreeEnsemble::from_json_str(&bad_mismatch),
        Err(ArborError::InvalidData { .. })
    ));
    let bad_v1_obliv = frozen_v1_json.replace(
        "\"version\":1,",
        "\"version\":1,\"tree_type\":\"oblivious\",",
    );
    assert!(matches!(
        TreeEnsemble::from_json_str(&bad_v1_obliv),
        Err(ArborError::InvalidData { .. })
    ));
    let bad_v1_vec =
        frozen_v1_json.replace("\"version\":1,", "\"version\":1,\"leaf_vector_dim\":2,");
    assert!(matches!(
        TreeEnsemble::from_json_str(&bad_v1_vec),
        Err(ArborError::InvalidData { .. })
    ));
}

// ============================================================================
// 3. LightGBM .txt & XGBoost .json Interop (Oblivious Export + Vector Fail-Closed)
// ============================================================================

#[test]
fn v03_lightgbm_and_xgboost_export_scalar_oblivious_trees_roundtrip() {
    // Build a scalar ObliviousTree ensemble combining depth-0 stump, depth-4 mixed numerical +
    // categorical with empty cells, and depth-6 pure numerical tree.
    let t0 = ObliviousTree::try_stump(4, &[0.375], None).unwrap();
    let t1 = ObliviousTree::try_new(
        4,
        &[
            ObliviousSplit::numerical(0, 0.5, true),
            ObliviousSplit::categorical(2, 0, 1, false),
            ObliviousSplit::numerical(1, -1.25, false),
            ObliviousSplit::categorical(3, 1, 1, true),
        ],
        &[
            -0.5, 0.25, 1.0, -0.75, 0.125, -0.25, 0.875, 1.5, -1.25, 0.0, 0.5, -0.125, 2.0, -2.5,
            0.75, -0.375,
        ],
        1,
        vec![0b0101_0011, 0b1010_0100],
        Some(
            (0..16)
                .map(|i| ObliviousLeafStat {
                    sum_hess: if i % 4 == 0 { 0.0 } else { (i as f64) + 1.0 },
                    sample_count: if i % 4 == 0 { 0 } else { (i as u32) + 1 },
                })
                .collect(),
        ),
        Some(vec![10.0, 5.0, 2.5, 1.25]),
    )
    .unwrap();
    let t2 = ObliviousTree::try_new(
        4,
        &[
            ObliviousSplit::numerical(0, -0.5, false),
            ObliviousSplit::numerical(1, 0.25, true),
            ObliviousSplit::numerical(0, 1.5, true),
            ObliviousSplit::numerical(1, -2.0, false),
            ObliviousSplit::numerical(0, 0.0, true),
            ObliviousSplit::numerical(1, 2.5, false),
        ],
        &(0..64)
            .map(|i| ((i as f64) - 32.0) * 0.0625)
            .collect::<Vec<_>>(),
        1,
        Vec::new(),
        None,
        None,
    )
    .unwrap();

    // Test Identity, Sigmoid, and Exp single-output scalar oblivious ensembles.
    for (pt, base) in [
        (PostTransform::Identity, 0.25),
        (PostTransform::Sigmoid, -0.5),
        (PostTransform::Exp, 0.125),
    ] {
        let ens = TreeEnsemble::from_oblivious(
            4,
            vec![base],
            pt,
            1,
            vec![t0.clone(), t1.clone(), t2.clone()],
        )
        .unwrap();

        let lgb_txt = ens.to_lightgbm_text().unwrap();
        let lgb_re = TreeEnsemble::from_lightgbm_text(&lgb_txt).unwrap();
        assert_eq!(lgb_re.num_trees(), 3);
        assert_eq!(lgb_re.post_transform(), pt);

        let xgb_json = ens.to_xgboost_json().unwrap();
        let xgb_re = TreeEnsemble::from_xgboost_json(&xgb_json).unwrap();
        assert_eq!(xgb_re.num_trees(), 3);
        assert_eq!(xgb_re.post_transform(), pt);

        let probe_rows: &[[f64; 4]] = &[
            [-2.5, -2.5, 0.0, 2.0],
            [-0.5, 0.25, 1.0, 5.0],
            [0.0, -1.25, 4.0, 7.0],
            [0.5, 2.5, 6.0, 0.0],
            [1.5, 3.0, 2.0, 99.0],
            [f64::NAN, 0.0, f64::NAN, 2.0],
            [0.25, f64::NAN, 0.0, f64::NAN],
        ];
        for row in probe_rows {
            let orig_raw = eval_ensemble_independent(&ens, row, true).unwrap()[0];
            let lgb_raw = eval_ensemble_independent(&lgb_re, row, true).unwrap()[0];
            let xgb_raw = eval_ensemble_independent(&xgb_re, row, true).unwrap()[0];

            // LightGBM text export preserves f64 thresholds/leaves (within 1 ULP for base_score baking).
            assert!(
                (orig_raw - lgb_raw).abs() <= 1e-13,
                "LGB oblivious raw mismatch ({pt:?}, row={row:?}): orig={orig_raw}, lgb={lgb_raw}"
            );
            // XGBoost uses f32 leaves and ProbToMargin(MarginToProb(base_score)) in f32.
            assert!(
                (orig_raw - xgb_raw).abs() <= 1e-5,
                "XGB oblivious raw mismatch ({pt:?}, row={row:?}): orig={orig_raw}, xgb={xgb_raw}"
            );

            let orig_pred = eval_ensemble_independent(&ens, row, false).unwrap()[0];
            let lgb_pred = eval_ensemble_independent(&lgb_re, row, false).unwrap()[0];
            let xgb_pred = eval_ensemble_independent(&xgb_re, row, false).unwrap()[0];
            assert!((orig_pred - lgb_pred).abs() <= 1e-12);
            assert!((orig_pred - xgb_pred).abs() <= 1e-5);
        }
    }

    // Scalar multiclass K=3 Softmax ObliviousTree ensemble (leaf_vector_dim == 1, 3 trees/iter).
    let mc_ens = TreeEnsemble::from_oblivious(
        4,
        vec![0.125, -0.25, 0.5],
        PostTransform::Softmax,
        1,
        vec![t0, t1, t2],
    )
    .unwrap();
    let mc_lgb = TreeEnsemble::from_lightgbm_text(&mc_ens.to_lightgbm_text().unwrap()).unwrap();
    let mc_xgb = TreeEnsemble::from_xgboost_json(&mc_ens.to_xgboost_json().unwrap()).unwrap();
    let probe = [0.25, -0.5, 2.0, 5.0];
    let p_orig = eval_ensemble_independent(&mc_ens, &probe, false).unwrap();
    let p_lgb = eval_ensemble_independent(&mc_lgb, &probe, false).unwrap();
    let p_xgb = eval_ensemble_independent(&mc_xgb, &probe, false).unwrap();
    for k in 0..3 {
        assert!((p_orig[k] - p_lgb[k]).abs() <= 1e-13);
        assert!((p_orig[k] - p_xgb[k]).abs() <= 1e-5);
    }

    // Empty scalar oblivious ensemble exports cleanly to both LightGBM and XGBoost.
    let empty_obliv =
        TreeEnsemble::try_empty_oblivious(4, vec![0.5], PostTransform::Identity, 1).unwrap();
    let empty_lgb =
        TreeEnsemble::from_lightgbm_text(&empty_obliv.to_lightgbm_text().unwrap()).unwrap();
    let empty_xgb =
        TreeEnsemble::from_xgboost_json(&empty_obliv.to_xgboost_json().unwrap()).unwrap();
    assert_eq!(
        eval_ensemble_independent(&empty_lgb, &[0.0; 4], true).unwrap()[0],
        0.5
    );
    assert_eq!(
        eval_ensemble_independent(&empty_xgb, &[0.0; 4], true).unwrap()[0],
        0.5
    );
}

#[test]
fn v03_lightgbm_and_xgboost_export_fail_closed_on_vector_leaf_ensembles() {
    // 1. Vector-leaf FlatTree (K = 2, K = 7) + empty vector-leaf FlatTree.
    let flat_k2 = TreeEnsemble::try_new_with_leaf_dim(
        3,
        vec![0.0, 0.0],
        PostTransform::Identity,
        2,
        vec![FlatTree::try_vector_stump(3, &[0.5, -0.5], None).unwrap()],
    )
    .unwrap();
    let flat_k7 = TreeEnsemble::try_new_with_leaf_dim(
        3,
        vec![0.0; 7],
        PostTransform::Softmax,
        7,
        vec![FlatTree::try_vector_stump(3, &[0.1; 7], None).unwrap()],
    )
    .unwrap();
    let flat_empty_k3 =
        TreeEnsemble::try_empty_with_leaf_dim(3, vec![0.0; 3], PostTransform::Softmax, 3).unwrap();

    // 2. Vector-leaf ObliviousTree (K = 4, K = 7) + empty vector-leaf ObliviousTree.
    let obliv_k4 = TreeEnsemble::from_oblivious(
        3,
        vec![0.0; 4],
        PostTransform::Identity,
        4,
        vec![build_oblivious_tree(3, 2, 4, false, false, false, false)],
    )
    .unwrap();
    let obliv_k7 = TreeEnsemble::from_oblivious(
        3,
        vec![0.0; 7],
        PostTransform::Softmax,
        7,
        vec![build_oblivious_tree(3, 2, 7, false, true, true, true)],
    )
    .unwrap();
    let obliv_empty_k4 =
        TreeEnsemble::try_empty_oblivious(3, vec![0.0; 4], PostTransform::Softmax, 4).unwrap();

    for ens in [
        &flat_k2,
        &flat_k7,
        &flat_empty_k3,
        &obliv_k4,
        &obliv_k7,
        &obliv_empty_k4,
    ] {
        let lgb_err = ens.to_lightgbm_text().unwrap_err();
        assert!(
            matches!(lgb_err, ArborError::InvalidData { .. }),
            "expected InvalidData on LGB vector-leaf export, got {lgb_err:?}"
        );
        let xgb_err = ens.to_xgboost_json().unwrap_err();
        assert!(
            matches!(xgb_err, ArborError::InvalidData { .. }),
            "expected InvalidData on XGB vector-leaf export, got {xgb_err:?}"
        );
    }
}

// ============================================================================
// 4. Adversarial Corruption, Truncation & Anti-OOM Rejection Tests
// ============================================================================

#[test]
fn v03_binary_truncation_bitflip_and_oom_bomb_rejection() {
    let flat_vec = TreeEnsemble::try_new_with_leaf_dim(
        3,
        vec![0.1, -0.2, 0.3],
        PostTransform::Softmax,
        3,
        vec![FlatTree::try_vector_stump(3, &[1.0, 2.0, 3.0], None).unwrap()],
    )
    .unwrap();
    let obliv_vec = TreeEnsemble::from_oblivious(
        4,
        vec![0.0; 4],
        PostTransform::Softmax,
        4,
        vec![build_oblivious_tree(4, 3, 4, true, true, true, true)],
    )
    .unwrap();

    // Exhaustive truncation + bit-flip checks on both flat-vector and oblivious-vector streams.
    for ens in [&flat_vec, &obliv_vec] {
        let bytes = ens.to_arbor_bytes();

        #[cfg(miri)]
        let offsets: Vec<usize> = (0..=44)
            .chain([
                bytes.len() / 2,
                bytes.len() - 5,
                bytes.len() - 4,
                bytes.len() - 1,
            ])
            .filter(|&i| i < bytes.len())
            .collect();
        #[cfg(not(miri))]
        let offsets: Vec<usize> = (0..bytes.len()).collect();

        for len in &offsets {
            assert!(
                matches!(
                    TreeEnsemble::from_arbor_bytes(&bytes[..*len]),
                    Err(ArborError::InvalidData { .. })
                ),
                "truncation at {len} bytes should fail"
            );
        }
        for pos in &offsets {
            let mut corrupted = bytes.clone();
            corrupted[*pos] ^= 0x01;
            assert!(
                matches!(
                    TreeEnsemble::from_arbor_bytes(&corrupted),
                    Err(ArborError::InvalidData { .. })
                ),
                "bit-flip at {pos} should fail"
            );
        }
    }

    // Helper to build valid-CRC v3 frames with arbitrary header & Section 2 payload.
    let make_v3 = |version: u16,
                   flags: u16,
                   n_feat: u32,
                   n_out: u32,
                   n_trees: u32,
                   payload_len: u64,
                   payload: &[u8]| {
        let mut w = BinaryWriter::new();
        w.write_bytes(&ARBOR_MAGIC);
        w.write_u16(version);
        w.write_u16(flags);
        w.write_u32(n_feat);
        w.write_u32(n_out);
        w.write_u8(0); // Identity
        w.write_bytes(&[0, 0, 0]);
        w.write_u32(n_trees);
        w.write_u64(payload_len);
        w.write_bytes(payload);
        seal_crc(w.into_vec())
    };

    // 1. Unsupported versions (0, 2, 4, u16::MAX).
    for bad_ver in [0u16, 2, 4, u16::MAX] {
        let mut p = BinaryWriter::new();
        p.write_u32(1);
        p.write_f64(0.0);
        let stream = make_v3(bad_ver, 0, 2, 1, 0, p.len() as u64, p.as_slice());
        assert!(matches!(
            TreeEnsemble::from_arbor_bytes(&stream),
            Err(ArborError::InvalidData { .. })
        ));
    }

    // 2. Unknown section flags (0x0008, 0x8000).
    for bad_flags in [0x0008u16, 0x8000] {
        let mut p = BinaryWriter::new();
        p.write_u32(1);
        p.write_f64(0.0);
        let stream = make_v3(3, bad_flags, 2, 1, 0, p.len() as u64, p.as_slice());
        assert!(matches!(
            TreeEnsemble::from_arbor_bytes(&stream),
            Err(ArborError::InvalidData { .. })
        ));
    }

    // 3. Huge / invalid `leaf_vector_dim` bombs (0, u32::MAX, flag mismatch).
    // 3a. leaf_vector_dim == 0
    {
        let mut p = BinaryWriter::new();
        p.write_u32(0);
        p.write_f64(0.0);
        let s = make_v3(3, 0, 2, 1, 0, p.len() as u64, p.as_slice());
        assert!(matches!(
            TreeEnsemble::from_arbor_bytes(&s),
            Err(ArborError::InvalidData { .. })
        ));
    }
    // 3b. leaf_vector_dim == u32::MAX with VECTOR_LEAF flag
    {
        let mut p = BinaryWriter::new();
        p.write_u32(u32::MAX);
        p.write_f64(0.0);
        let s = make_v3(
            3,
            SECTION_FLAG_VECTOR_LEAF,
            2,
            1,
            0,
            p.len() as u64,
            p.as_slice(),
        );
        assert!(matches!(
            TreeEnsemble::from_arbor_bytes(&s),
            Err(ArborError::InvalidData { .. })
        ));
    }
    // 3c. SECTION_FLAG_VECTOR_LEAF set with leaf_vector_dim == 1
    {
        let mut p = BinaryWriter::new();
        p.write_u32(1);
        p.write_f64(0.0);
        let s = make_v3(
            3,
            SECTION_FLAG_VECTOR_LEAF,
            2,
            1,
            0,
            p.len() as u64,
            p.as_slice(),
        );
        assert!(matches!(
            TreeEnsemble::from_arbor_bytes(&s),
            Err(ArborError::InvalidData { .. })
        ));
    }
    // 3d. SECTION_FLAG_VECTOR_LEAF unset with leaf_vector_dim == 2
    {
        let mut p = BinaryWriter::new();
        p.write_u32(2);
        p.write_f64(0.0);
        p.write_f64(0.0);
        let s = make_v3(3, 0, 2, 2, 0, p.len() as u64, p.as_slice());
        assert!(matches!(
            TreeEnsemble::from_arbor_bytes(&s),
            Err(ArborError::InvalidData { .. })
        ));
    }

    // 4. Huge depth (> MAX_OBLIVIOUS_DEPTH) in ObliviousTree header (17, 64, 255).
    for bad_depth in [(MAX_OBLIVIOUS_DEPTH + 1) as u8, 64, 255] {
        let mut p = BinaryWriter::new();
        p.write_u32(1); // leaf_vector_dim
        p.write_f64(0.0); // base_score
        p.write_u8(bad_depth); // depth > 16
        p.write_u8(0); // flags
        p.write_bytes(&[0, 0]); // reserved
        p.write_u32(0); // cat_words
        p.write_f64(0.0); // satisfies min_oblivious_tree_bytes (8 + 8)
        let s = make_v3(
            3,
            SECTION_FLAG_OBLIVIOUS,
            2,
            1,
            1,
            p.len() as u64,
            p.as_slice(),
        );
        assert!(matches!(
            TreeEnsemble::from_arbor_bytes(&s),
            Err(ArborError::InvalidData { .. })
        ));
    }

    // 5. Max valid depth (16 => 65,536 leaves = 524 KB) declared on tiny 28-byte payload: must reject pre-alloc.
    {
        let mut p = BinaryWriter::new();
        p.write_u32(1);
        p.write_f64(0.0);
        p.write_u8(MAX_OBLIVIOUS_DEPTH as u8);
        p.write_u8(0);
        p.write_bytes(&[0, 0]);
        p.write_u32(0);
        p.write_f64(0.0);
        let s = make_v3(
            3,
            SECTION_FLAG_OBLIVIOUS,
            2,
            1,
            1,
            p.len() as u64,
            p.as_slice(),
        );
        assert!(matches!(
            TreeEnsemble::from_arbor_bytes(&s),
            Err(ArborError::InvalidData { .. })
        ));
    }

    // 6. ObliviousTree OOM bombs: num_trees = u32::MAX, cat_words = u32::MAX.
    {
        let mut p = BinaryWriter::new();
        p.write_u32(1);
        p.write_f64(0.0);
        let s = make_v3(
            3,
            SECTION_FLAG_OBLIVIOUS,
            2,
            1,
            u32::MAX,
            p.len() as u64,
            p.as_slice(),
        );
        assert!(matches!(
            TreeEnsemble::from_arbor_bytes(&s),
            Err(ArborError::InvalidData { .. })
        ));
    }
    {
        let mut p = BinaryWriter::new();
        p.write_u32(1);
        p.write_f64(0.0);
        p.write_u8(0); // depth 0
        p.write_u8(0);
        p.write_bytes(&[0, 0]);
        p.write_u32(u32::MAX); // cat_words bomb
        p.write_f64(0.0);
        let s = make_v3(
            3,
            SECTION_FLAG_OBLIVIOUS,
            2,
            1,
            1,
            p.len() as u64,
            p.as_slice(),
        );
        assert!(matches!(
            TreeEnsemble::from_arbor_bytes(&s),
            Err(ArborError::InvalidData { .. })
        ));
    }

    // 7. Unknown ObliviousTree flags (0x04), non-zero reserved_tree, non-finite leaf value.
    for (bad_flags, bad_res, bad_leaf) in [
        (0x04u8, [0u8, 0], 0.0_f64),
        (0x00, [1, 0], 0.0),
        (0x00, [0, 0], f64::NAN),
        (0x00, [0, 0], f64::INFINITY),
    ] {
        let mut p = BinaryWriter::new();
        p.write_u32(1);
        p.write_f64(0.0);
        p.write_u8(0);
        p.write_u8(bad_flags);
        p.write_bytes(&bad_res);
        p.write_u32(0);
        p.write_f64(bad_leaf);
        let s = make_v3(
            3,
            SECTION_FLAG_OBLIVIOUS,
            2,
            1,
            1,
            p.len() as u64,
            p.as_slice(),
        );
        assert!(TreeEnsemble::from_arbor_bytes(&s).is_err());
    }

    // 8. Invalid ObliviousLeafStat: all-zero sample_count, or sample_count == 0 with sum_hess > 0.
    for (sh0, c0) in [(0.0_f64, 0u32), (1.5, 0)] {
        let mut p = BinaryWriter::new();
        p.write_u32(1);
        p.write_f64(0.0);
        p.write_u8(0); // depth 0 => 1 leaf
        p.write_u8(0x01); // HAS_LEAF_STATS
        p.write_bytes(&[0, 0]);
        p.write_u32(0);
        p.write_f64(0.5); // leaf_value
        p.write_f64(sh0); // sum_hess
        p.write_u32(c0); // sample_count
        let s = make_v3(
            3,
            SECTION_FLAG_OBLIVIOUS,
            2,
            1,
            1,
            p.len() as u64,
            p.as_slice(),
        );
        assert!(matches!(
            TreeEnsemble::from_arbor_bytes(&s),
            Err(ArborError::InvalidData { .. })
        ));
    }
}

#[test]
fn v03_json_adversarial_schema_depth_and_invalid_utf8_rejection() {
    // 1. Invalid UTF-8 bytes fail closed before JSON parsing; lone UTF-16 surrogates & raw
    //    control bytes inside JSON strings are also rejected.
    let bad_utf8 = vec![0x7B_u8, 0x22, 0xFF, 0xFE, 0x22, 0x7D];
    assert!(std::str::from_utf8(&bad_utf8).is_err());
    for bad_str in [
        "{\"format\":\"\\uD800\"}",
        "{\"format\":\"bad\x00nul\"}",
        "{\"format\":\"bad\x1Fctrl\"}",
    ] {
        assert!(matches!(
            TreeEnsemble::from_json_str(bad_str),
            Err(ArborError::InvalidData { .. })
        ));
    }

    // 2. Nesting depth > MAX_JSON_DEPTH rejected.
    let deep = format!(
        "{}{}",
        "[".repeat(MAX_JSON_DEPTH + 1),
        "]".repeat(MAX_JSON_DEPTH + 1)
    );
    assert!(matches!(
        parse_json(&deep),
        Err(ArborError::InvalidData { .. })
    ));

    // 3. Non-finite JSON tokens (`NaN`, `Infinity`, `-Infinity`) rejected.
    for tok in ["NaN", "Infinity", "-Infinity"] {
        let s = format!(
            r#"{{"format":"arborsum.tree_ensemble.v3","version":3,"tree_type":"oblivious","n_features":2,"num_outputs":1,"leaf_vector_dim":1,"post_transform":"identity","base_scores":[{tok}],"trees":[]}}"#
        );
        assert!(matches!(
            TreeEnsemble::from_json_str(&s),
            Err(ArborError::InvalidData { .. })
        ));
    }

    // 4. Oblivious JSON with depth = 17 (> MAX_OBLIVIOUS_DEPTH) rejected before shift/alloc.
    let seventeen_splits = vec![
        r#"{"threshold":0,"feature":0,"cat_bitset_offset":0,"cat_bitset_words":0,"flags":0}"#;
        MAX_OBLIVIOUS_DEPTH + 1
    ]
    .join(",");
    let deep_obliv_json = format!(
        r#"{{"format":"arborsum.tree_ensemble.v3","version":3,"tree_type":"oblivious","n_features":2,"num_outputs":1,"leaf_vector_dim":1,"post_transform":"identity","base_scores":[0],"trees":[{{"splits":[{seventeen_splits}],"leaf_values":[0],"cat_bitsets":[],"leaf_stats":null,"level_split_gains":null}}]}}"#
    );
    assert!(matches!(
        TreeEnsemble::from_json_str(&deep_obliv_json),
        Err(ArborError::InvalidData { .. })
    ));

    // 5. Missing required v3 fields, unknown tree_type, invalid leaf_vector_dim, non-null flat
    //    leaf_values when K == 1, missing leaf_values when K == 2, non-zero ObliviousSplit reserved,
    //    threshold_pos_inf with non-null threshold.
    let bad_schemas = [
        // missing tree_type
        r#"{"format":"arborsum.tree_ensemble.v3","version":3,"n_features":2,"num_outputs":1,"leaf_vector_dim":1,"post_transform":"identity","base_scores":[0],"trees":[]}"#,
        // missing leaf_vector_dim
        r#"{"format":"arborsum.tree_ensemble.v3","version":3,"tree_type":"flat","n_features":2,"num_outputs":1,"post_transform":"identity","base_scores":[0],"trees":[]}"#,
        // unknown tree_type
        r#"{"format":"arborsum.tree_ensemble.v3","version":3,"tree_type":"symmetric","n_features":2,"num_outputs":1,"leaf_vector_dim":1,"post_transform":"identity","base_scores":[0],"trees":[]}"#,
        // leaf_vector_dim = 0
        r#"{"format":"arborsum.tree_ensemble.v3","version":3,"tree_type":"oblivious","n_features":2,"num_outputs":1,"leaf_vector_dim":0,"post_transform":"identity","base_scores":[0],"trees":[]}"#,
        // leaf_vector_dim != num_outputs
        r#"{"format":"arborsum.tree_ensemble.v3","version":3,"tree_type":"oblivious","n_features":2,"num_outputs":3,"leaf_vector_dim":2,"post_transform":"softmax","base_scores":[0,0,0],"trees":[]}"#,
        // scalar flat tree with non-null leaf_values
        r#"{"format":"arborsum.tree_ensemble.v3","version":3,"tree_type":"flat","n_features":2,"num_outputs":1,"leaf_vector_dim":1,"post_transform":"identity","base_scores":[0],"trees":[{"nodes":[{"threshold":1.0,"left_child":4294967295,"right_child_or_leaf_id":0,"feature":0,"cat_bitset_offset":0,"cat_bitset_words":0,"flags":1,"depth":0,"reserved":0}],"leaf_values":[1.0],"stats":null,"cat_bitsets":[]}]}"#,
        // vector flat tree with null leaf_values
        r#"{"format":"arborsum.tree_ensemble.v3","version":3,"tree_type":"flat","n_features":2,"num_outputs":2,"leaf_vector_dim":2,"post_transform":"identity","base_scores":[0,0],"trees":[{"nodes":[{"threshold":0,"left_child":4294967295,"right_child_or_leaf_id":0,"feature":0,"cat_bitset_offset":0,"cat_bitset_words":0,"flags":1,"depth":0,"reserved":0}],"leaf_values":null,"stats":null,"cat_bitsets":[]}]}"#,
        // oblivious split with non-zero reserved byte
        r#"{"format":"arborsum.tree_ensemble.v3","version":3,"tree_type":"oblivious","n_features":2,"num_outputs":1,"leaf_vector_dim":1,"post_transform":"identity","base_scores":[0],"trees":[{"splits":[{"threshold":0.5,"feature":0,"cat_bitset_offset":0,"cat_bitset_words":0,"flags":0,"reserved":[0,0,0,0,0,0,0,0,0,0,0,0,1]}],"leaf_values":[0,1],"cat_bitsets":[],"leaf_stats":null,"level_split_gains":null}]}"#,
        // oblivious split with threshold_pos_inf=true and non-null threshold
        r#"{"format":"arborsum.tree_ensemble.v3","version":3,"tree_type":"oblivious","n_features":2,"num_outputs":1,"leaf_vector_dim":1,"post_transform":"identity","base_scores":[0],"trees":[{"splits":[{"threshold":1.0,"threshold_pos_inf":true,"feature":0,"cat_bitset_offset":0,"cat_bitset_words":0,"flags":0}],"leaf_values":[0,1],"cat_bitsets":[],"leaf_stats":null,"level_split_gains":null}]}"#,
        // oblivious tree with mismatched leaf_values length
        r#"{"format":"arborsum.tree_ensemble.v3","version":3,"tree_type":"oblivious","n_features":2,"num_outputs":1,"leaf_vector_dim":1,"post_transform":"identity","base_scores":[0],"trees":[{"splits":[{"threshold":0.5,"feature":0,"cat_bitset_offset":0,"cat_bitset_words":0,"flags":0}],"leaf_values":[0],"cat_bitsets":[],"leaf_stats":null,"level_split_gains":null}]}"#,
        // oblivious tree with mismatched level_split_gains length
        r#"{"format":"arborsum.tree_ensemble.v3","version":3,"tree_type":"oblivious","n_features":2,"num_outputs":1,"leaf_vector_dim":1,"post_transform":"identity","base_scores":[0],"trees":[{"splits":[{"threshold":0.5,"feature":0,"cat_bitset_offset":0,"cat_bitset_words":0,"flags":0}],"leaf_values":[0,1],"cat_bitsets":[],"leaf_stats":null,"level_split_gains":[1.0,2.0]}]}"#,
    ];

    for (i, bad) in bad_schemas.iter().enumerate() {
        assert!(
            TreeEnsemble::from_json_str(bad).is_err(),
            "bad JSON schema case {i} should fail"
        );
    }
}
