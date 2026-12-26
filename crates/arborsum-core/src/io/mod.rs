//! Zero-dependency native serialization and exact LightGBM/XGBoost model interoperability.
//!
//! All modules in `arborsum_core::io` are 100% safe Rust (`#![deny(unsafe_code)]`, zero
//! `unsafe` blocks) with zero external dependencies:
//!
//! - [`binary`]: Compact versioned little-endian `.arbor` v3 binary format (with `0`-ULP
//!   backward-compatible `v1` decode), IEEE CRC-32 integrity trailers, anti-OOM pre-allocation
//!   checks, and Section 3 GBDT framing hooks.
//! - [`json`]: Strict pure-Rust RFC-8259 JSON parser/writer (`MAX_JSON_DEPTH = 64`) and native
//!   `"arborsum.tree_ensemble.v3"` `0`-ULP codec (with `v1`/`v2` backward-compatible decode).
//! - [`lightgbm`]: Exact bidirectional LightGBM `v4.7.0.99` text model (`.txt`) codec.
//! - [`xgboost`]: Exact bidirectional XGBoost `v3.5.0` JSON model (`.json`) codec.

#![deny(unsafe_code)]

pub mod binary;
pub mod json;
pub mod lightgbm;
pub mod xgboost;

pub use binary::{
    ARBOR_FORMAT_VERSION, ARBOR_HEADER_SIZE, ARBOR_MAGIC, ARBOR_TRAILER_SIZE, BinaryReader,
    BinaryWriter, GBDT_SECTION_MAGIC, SECTION_FLAG_GBDT_META, SECTION_FLAG_OBLIVIOUS,
    SECTION_FLAG_VECTOR_LEAF, crc32_ieee, decode_arbor_with_gbdt_section,
    encode_arbor_with_gbdt_section,
};
pub use json::{
    JsonNumber, JsonValue, MAX_JSON_DEPTH, TREE_ENSEMBLE_JSON_FORMAT, TREE_ENSEMBLE_JSON_VERSION,
    parse_json, tree_ensemble_from_json_value, write_json, write_json_f32, write_json_f64,
    write_json_str, write_json_to, write_tree_ensemble_json,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binning::canonicalize_f64;
    use crate::error::{ArborError, Result};
    use crate::kernels::sigmoid_f64;
    use crate::rng::Xoshiro256PlusPlus;
    use crate::tree::{
        FlatTree, LEAF_NODE_INDEX, PostTransform, TreeEnsemble, TreeNode, TreeNodeStat,
        exp_link_f64,
    };

    /// Self-contained reference evaluator over [`TreeEnsemble`] supporting both standard and
    /// extended routing flags (`FLAG_STRICT_LT`, `FLAG_ZERO_AS_MISSING`, `FLAG_CAT_RIGHT_BITSET`)
    /// so Wave 1A verifies all LightGBM/XGBoost interop invariants independently of `tree/predict.rs`.
    pub(crate) fn eval_reference_raw(
        ensemble: &TreeEnsemble,
        row: &[f64],
        raw_margin: bool,
    ) -> Result<Vec<f64>> {
        if row.len() != ensemble.n_features() {
            return Err(ArborError::ShapeMismatch {
                context: "io::eval_reference_raw",
                expected: ensemble.n_features(),
                actual: row.len(),
            });
        }
        for (col, &v) in row.iter().enumerate() {
            if v.is_infinite() {
                return Err(ArborError::InvalidFloat {
                    context: "io::eval_reference_raw",
                    index: col,
                    value: v,
                });
            }
        }
        let mut out = ensemble.base_scores().to_vec();
        let num_outputs = ensemble.num_outputs();
        for (tree_idx, tree) in ensemble.flat_trees().unwrap().iter().enumerate() {
            let leaf = eval_tree_leaf_ref(tree, row)?;
            out[tree_idx % num_outputs] += leaf.leaf_value();
        }
        if !raw_margin {
            match ensemble.post_transform() {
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
                    let mut max_v = f64::NEG_INFINITY;
                    for &v in &out {
                        if v > max_v {
                            max_v = v;
                        }
                    }
                    let mut sum = 0.0_f64;
                    for v in &mut out {
                        let e = (*v - max_v).exp();
                        *v = e;
                        sum += e;
                    }
                    if sum > 0.0 && sum.is_finite() {
                        for v in &mut out {
                            *v /= sum;
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    pub(crate) fn eval_reference_leaf_ids(
        ensemble: &TreeEnsemble,
        row: &[f64],
    ) -> Result<Vec<u32>> {
        let mut ids = Vec::with_capacity(ensemble.num_trees());
        for tree in ensemble.flat_trees().unwrap() {
            ids.push(eval_tree_leaf_ref(tree, row)?.leaf_id());
        }
        Ok(ids)
    }

    fn step_numerical_val_ext(node: &TreeNode, val: f64) -> usize {
        let is_missing = val.is_nan()
            || (node.is_zero_as_missing() && val.abs() <= TreeNode::LGB_ZERO_THRESHOLD);
        let go_left = if is_missing {
            node.default_left()
        } else if node.is_strict_lt() {
            val < node.threshold_or_value
        } else {
            val <= node.threshold_or_value
        };
        if go_left {
            node.left_child as usize
        } else {
            node.right_child_or_leaf_id as usize
        }
    }

    fn step_categorical_val_ext(
        node: &TreeNode,
        cat_bitsets: &[u64],
        raw_val: f64,
    ) -> Option<usize> {
        let go_left = if raw_val.is_nan() {
            node.default_left()
        } else {
            let v = canonicalize_f64(raw_val);
            if v.fract() != 0.0 {
                return None;
            }
            if node.is_cat_right_bitset() {
                if v < 0.0 || v > f64::from(u32::MAX) {
                    true
                } else {
                    let code = v as u32;
                    let word_idx = (code >> 6) as usize;
                    let in_right = word_idx < usize::from(node.cat_bitset_words)
                        && ((cat_bitsets[(node.cat_bitset_offset as usize) + word_idx]
                            >> (code & 63))
                            & 1)
                            != 0;
                    !in_right
                }
            } else if v < 0.0 || v > f64::from(u32::MAX) {
                node.default_left()
            } else {
                let code = v as u32;
                let word_idx = (code >> 6) as usize;
                if word_idx >= usize::from(node.cat_bitset_words) {
                    node.default_left()
                } else {
                    ((cat_bitsets[(node.cat_bitset_offset as usize) + word_idx] >> (code & 63)) & 1)
                        != 0
                }
            }
        };
        Some(if go_left {
            node.left_child as usize
        } else {
            node.right_child_or_leaf_id as usize
        })
    }

    fn eval_tree_leaf_ref(tree: &FlatTree, row: &[f64]) -> Result<TreeNode> {
        let nodes = tree.nodes();
        let bitsets = tree.cat_bitsets();
        let mut idx = 0usize;
        loop {
            let node = nodes[idx];
            if node.is_leaf() {
                return Ok(node);
            }
            let val = row[node.feature as usize];
            idx = if node.is_categorical() {
                step_categorical_val_ext(&node, bitsets, val).ok_or_else(|| {
                    ArborError::InvalidData {
                        context: "io::eval_reference_raw",
                        reason: format!(
                            "non-integer categorical feature {} value {val}",
                            node.feature
                        ),
                    }
                })?
            } else {
                step_numerical_val_ext(&node, val)
            };
        }
    }

    fn assert_ensembles_bit_exact(a: &TreeEnsemble, b: &TreeEnsemble) {
        assert_eq!(a.n_features(), b.n_features());
        assert_eq!(a.num_outputs(), b.num_outputs());
        assert_eq!(a.post_transform(), b.post_transform());
        assert_eq!(a.num_trees(), b.num_trees());
        for (i, (&sa, &sb)) in a.base_scores().iter().zip(b.base_scores()).enumerate() {
            assert_eq!(
                sa.to_bits(),
                sb.to_bits(),
                "base_scores[{i}] bit mismatch: {sa:?} vs {sb:?}"
            );
        }
        for (t_idx, (ta, tb)) in a
            .flat_trees()
            .unwrap()
            .iter()
            .zip(b.flat_trees().unwrap())
            .enumerate()
        {
            assert_eq!(ta.num_nodes(), tb.num_nodes(), "tree {t_idx} node count");
            assert_eq!(
                ta.cat_bitsets(),
                tb.cat_bitsets(),
                "tree {t_idx} cat_bitsets"
            );
            for (n_idx, (na, nb)) in ta.nodes().iter().zip(tb.nodes()).enumerate() {
                assert_eq!(
                    na.threshold_or_value.to_bits(),
                    nb.threshold_or_value.to_bits(),
                    "tree {t_idx} node {n_idx} threshold_or_value bit mismatch"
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
            match (ta.stats(), tb.stats()) {
                (None, None) => {}
                (Some(sa), Some(sb)) => {
                    assert_eq!(sa.len(), sb.len());
                    for (s_idx, (xa, xb)) in sa.iter().zip(sb).enumerate() {
                        assert_eq!(
                            xa.sum_hess.to_bits(),
                            xb.sum_hess.to_bits(),
                            "tree {t_idx} stat {s_idx} sum_hess"
                        );
                        assert_eq!(
                            xa.base_value.to_bits(),
                            xb.base_value.to_bits(),
                            "tree {t_idx} stat {s_idx} base_value"
                        );
                        assert_eq!(
                            xa.split_gain.to_bits(),
                            xb.split_gain.to_bits(),
                            "tree {t_idx} stat {s_idx} split_gain"
                        );
                        assert_eq!(xa.sample_count, xb.sample_count);
                        assert_eq!(xa.parent, xb.parent);
                    }
                }
                (x, y) => panic!(
                    "tree {t_idx} stats presence mismatch: {:?} vs {:?}",
                    x.is_some(),
                    y.is_some()
                ),
            }
        }
    }

    fn rich_test_trees(n_features: usize) -> Vec<FlatTree> {
        let min_sub = f64::from_bits(1);
        // Tree 0: numerical with +inf threshold, subnormals, -0.0 leaf, stats = Some.
        let t0_nodes = vec![
            TreeNode::numerical_split(0, f64::INFINITY, 1, 2, true, 0),
            TreeNode::numerical_split_with_flags(1, -min_sub, 3, 4, false, true, true, 1),
            TreeNode::leaf(-0.0, 0, 1),
            TreeNode::leaf(min_sub, 1, 2),
            TreeNode::leaf(f64::MAX, 2, 2),
        ];
        let t0_stats = vec![
            TreeNodeStat {
                sum_hess: 120.5,
                base_value: -0.0,
                split_gain: 14.25,
                sample_count: 100,
                parent: LEAF_NODE_INDEX,
            },
            TreeNodeStat {
                sum_hess: 70.25,
                base_value: min_sub,
                split_gain: 3.125,
                sample_count: 60,
                parent: 0,
            },
            TreeNodeStat {
                sum_hess: 50.25,
                base_value: 0.0,
                split_gain: 0.0,
                sample_count: 40,
                parent: 0,
            },
            TreeNodeStat {
                sum_hess: 30.0,
                base_value: min_sub,
                split_gain: 0.0,
                sample_count: 25,
                parent: 1,
            },
            TreeNodeStat {
                sum_hess: 40.25,
                base_value: -f64::MAX,
                split_gain: 0.0,
                sample_count: 35,
                parent: 1,
            },
        ];
        let t0 = FlatTree::try_new(n_features, &t0_nodes, Some(t0_stats), Vec::new()).unwrap();

        // Tree 1: mixed categorical left-bitset (u64::MAX) + XGB right-bitset, stats = None.
        let t1_nodes = vec![
            TreeNode::categorical_split(2, 0, 2, 1, 2, false, 0),
            TreeNode::categorical_split_right_bitset(3, 2, 1, 3, 4, true, 1),
            TreeNode::leaf(-1.25, 0, 1),
            TreeNode::leaf(0.75, 1, 2),
            TreeNode::leaf(2.5, 2, 2),
        ];
        let t1 = FlatTree::try_new(
            n_features,
            &t1_nodes,
            None,
            vec![u64::MAX, 0x0123_4567_89AB_CDEF, 0x8000_0000_0000_0005],
        )
        .unwrap();

        // Tree 2: single-leaf stump.
        let t2 = FlatTree::try_stump(n_features, -3.5, None).unwrap();

        vec![t0, t1, t2]
    }

    // =========================================================================
    // M6-T01: .arbor v1 binary 0-ULP round-trip + CRC32 + Section 3 framing
    // =========================================================================
    #[test]
    fn m6_t01_arbor_v1_binary_round_trip_all_transforms_and_section3() {
        // Verify IEEE 802.3 CRC-32 standard check value.
        assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32_ieee(b""), 0x0000_0000);

        let trees = rich_test_trees(4);
        let configs = [
            (PostTransform::Identity, vec![-0.0], trees.clone()),
            (PostTransform::Sigmoid, vec![0.125], trees.clone()),
            (PostTransform::Exp, vec![-1.5], trees.clone()),
            (
                PostTransform::Softmax,
                vec![-0.0, 0.25, -0.5, f64::from_bits(1), 1.75],
                vec![
                    trees[0].clone(),
                    trees[1].clone(),
                    trees[2].clone(),
                    trees[0].clone(),
                    trees[1].clone(),
                ],
            ),
        ];

        for (pt, bases, ts) in configs {
            let ens = TreeEnsemble::try_new(4, bases, pt, ts).unwrap();
            let bytes = ens.to_arbor_bytes();
            let decoded = TreeEnsemble::from_arbor_bytes(&bytes).unwrap();
            assert_eq!(decoded, ens);
            assert_ensembles_bit_exact(&ens, &decoded);

            // Verify Section 3 GBDT framing hook + TreeEnsemble::from_arbor_bytes skip behavior.
            let fake_gbdt_payload = b"gbdt-meta-section-v1-test-payload";
            let framed = encode_arbor_with_gbdt_section(&ens, Some(fake_gbdt_payload));
            let (dec2, sec3) = decode_arbor_with_gbdt_section(&framed).unwrap();
            assert_ensembles_bit_exact(&ens, &dec2);
            assert_eq!(sec3, Some(&fake_gbdt_payload[..]));
            let dec_skip = TreeEnsemble::from_arbor_bytes(&framed).unwrap();
            assert_ensembles_bit_exact(&ens, &dec_skip);
        }

        // Empty ensemble round-trip.
        let empty = TreeEnsemble::try_empty(3, vec![0.5], PostTransform::Identity).unwrap();
        let dec_empty = TreeEnsemble::from_arbor_bytes(&empty.to_arbor_bytes()).unwrap();
        assert_ensembles_bit_exact(&empty, &dec_empty);

        // Filesystem save_arbor / load_arbor round-trip (skipped under Miri isolation).
        #[cfg(not(miri))]
        {
            let ens = TreeEnsemble::try_new(4, vec![0.25], PostTransform::Sigmoid, trees).unwrap();
            let tmp_path =
                std::env::temp_dir().join(format!("arborsum_m6_t01_{}.arbor", std::process::id()));
            ens.save_arbor(&tmp_path).unwrap();
            let loaded = TreeEnsemble::load_arbor(&tmp_path).unwrap();
            let _ = std::fs::remove_file(&tmp_path);
            assert_ensembles_bit_exact(&ens, &loaded);
        }
    }

    // =========================================================================
    // M6-T02: .arbor v1 adversarial fuzz, corruption & OOM-bomb rejection
    // =========================================================================
    #[test]
    fn m6_t02_arbor_v1_corruption_truncation_and_oom_bomb_rejection() {
        let trees = rich_test_trees(4);
        let ens = TreeEnsemble::try_new(4, vec![0.5], PostTransform::Identity, trees).unwrap();
        let bytes = ens.to_arbor_bytes();

        // 1. Truncate at every byte offset 0..len (compact sampling under Miri).
        #[cfg(miri)]
        let trunc_offsets: Vec<usize> = (0..=40)
            .chain([
                bytes.len() / 2,
                bytes.len() - 5,
                bytes.len() - 4,
                bytes.len() - 1,
            ])
            .filter(|&i| i < bytes.len())
            .collect();
        #[cfg(not(miri))]
        let trunc_offsets: Vec<usize> = (0..bytes.len()).collect();

        for len in trunc_offsets {
            assert!(
                matches!(
                    TreeEnsemble::from_arbor_bytes(&bytes[..len]),
                    Err(ArborError::InvalidData { .. })
                ),
                "truncation to {len} bytes should fail"
            );
        }

        // 2. Single-byte bit-flip across header, payload, and CRC trailer.
        #[cfg(miri)]
        let flip_offsets: Vec<usize> = (0..36)
            .chain([bytes.len() / 2, bytes.len() - 4, bytes.len() - 1])
            .filter(|&i| i < bytes.len())
            .collect();
        #[cfg(not(miri))]
        let flip_offsets: Vec<usize> = (0..bytes.len()).collect();

        for pos in flip_offsets {
            let mut corrupted = bytes.clone();
            corrupted[pos] ^= 0x01;
            assert!(
                matches!(
                    TreeEnsemble::from_arbor_bytes(&corrupted),
                    Err(ArborError::InvalidData { .. })
                ),
                "bit-flip at offset {pos} should fail"
            );
        }

        // 3. Trailing byte (both invalid CRC and recomputed valid CRC).
        let mut extra_bad_crc = bytes.clone();
        extra_bad_crc.push(0x00);
        assert!(matches!(
            TreeEnsemble::from_arbor_bytes(&extra_bad_crc),
            Err(ArborError::InvalidData { .. })
        ));

        let mut extra_valid_crc = bytes[..bytes.len() - 4].to_vec();
        extra_valid_crc.push(0x00);
        let new_crc = crc32_ieee(&extra_valid_crc);
        extra_valid_crc.extend_from_slice(&new_crc.to_le_bytes());
        assert!(matches!(
            TreeEnsemble::from_arbor_bytes(&extra_valid_crc),
            Err(ArborError::InvalidData { .. })
        ));

        // Helper to re-seal valid CRC32 on crafted adversarial headers.
        let seal = |mut body: Vec<u8>| -> Vec<u8> {
            let crc = crc32_ieee(&body);
            body.extend_from_slice(&crc.to_le_bytes());
            body
        };

        // 4. Invalid magic reports magic error even before CRC.
        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        let err = TreeEnsemble::from_arbor_bytes(&bad_magic).unwrap_err();
        assert!(err.to_string().contains("magic"), "got: {err}");

        // 5. Unsupported version, unknown section_flags, non-zero reserved_hdr (with valid CRC).
        for (offset, val) in [(4usize, 2u8), (6, 0x08), (7, 0x80), (17, 1), (16, 9)] {
            let mut body = bytes[..bytes.len() - 4].to_vec();
            body[offset] = val;
            assert!(matches!(
                TreeEnsemble::from_arbor_bytes(&seal(body)),
                Err(ArborError::InvalidData { .. })
            ));
        }

        // 6. Anti-OOM bomb headers WITH VALID CRC-32: must reject with zero multi-MB alloc.
        let make_hdr = |n_feat: u32, n_out: u32, n_trees: u32, payload_len: u64, payload: &[u8]| {
            let mut w = BinaryWriter::new();
            w.write_bytes(&ARBOR_MAGIC);
            w.write_u16(ARBOR_FORMAT_VERSION);
            w.write_u16(0);
            w.write_u32(n_feat);
            w.write_u32(n_out);
            w.write_u8(0);
            w.write_bytes(&[0, 0, 0]);
            w.write_u32(n_trees);
            w.write_u64(payload_len);
            w.write_bytes(payload);
            seal(w.into_vec())
        };

        // 6a. num_trees = u32::MAX on tiny 48-byte stream.
        let mut tiny_sec2 = BinaryWriter::new();
        tiny_sec2.write_u32(1); // leaf_vector_dim
        tiny_sec2.write_f64(0.0); // base_score
        let bomb_trees = make_hdr(4, 1, u32::MAX, tiny_sec2.len() as u64, tiny_sec2.as_slice());
        assert!(matches!(
            TreeEnsemble::from_arbor_bytes(&bomb_trees),
            Err(ArborError::InvalidData { .. })
        ));

        // 6b. num_outputs = u32::MAX on tiny 40-byte stream.
        let bomb_outputs = make_hdr(4, u32::MAX, 0, 4, &1u32.to_le_bytes());
        assert!(matches!(
            TreeEnsemble::from_arbor_bytes(&bomb_outputs),
            Err(ArborError::InvalidData { .. })
        ));

        // 6c. ensemble_payload_len = u64::MAX.
        let bomb_len = make_hdr(4, 1, 0, u64::MAX, tiny_sec2.as_slice());
        assert!(matches!(
            TreeEnsemble::from_arbor_bytes(&bomb_len),
            Err(ArborError::InvalidData { .. })
        ));

        // 6d. Single tree declaring num_nodes = u32::MAX (odd!) on tiny buffer.
        let mut tree_hdr_bomb = BinaryWriter::new();
        tree_hdr_bomb.write_u32(1); // leaf_vector_dim
        tree_hdr_bomb.write_f64(0.0); // base_score
        tree_hdr_bomb.write_u32(u32::MAX); // num_nodes
        tree_hdr_bomb.write_u8(0);
        tree_hdr_bomb.write_bytes(&[0, 0, 0]);
        tree_hdr_bomb.write_u32(0); // cat_words
        tree_hdr_bomb.write_bytes(&[0u8; 32]); // satisfies minimum flat tree bytes
        let bomb_nodes = make_hdr(
            4,
            1,
            1,
            tree_hdr_bomb.len() as u64,
            tree_hdr_bomb.as_slice(),
        );
        assert!(matches!(
            TreeEnsemble::from_arbor_bytes(&bomb_nodes),
            Err(ArborError::InvalidData { .. })
        ));

        // 6e. Single tree declaring cat_bitset_words_len = u32::MAX on tiny buffer.
        let mut cat_bomb = BinaryWriter::new();
        cat_bomb.write_u32(1); // leaf_vector_dim
        cat_bomb.write_f64(0.0);
        cat_bomb.write_u32(1); // num_nodes
        cat_bomb.write_u8(0);
        cat_bomb.write_bytes(&[0, 0, 0]);
        cat_bomb.write_u32(u32::MAX); // cat_words
        cat_bomb.write_bytes(&[0u8; 32]);
        let bomb_cats = make_hdr(4, 1, 1, cat_bomb.len() as u64, cat_bomb.as_slice());
        assert!(matches!(
            TreeEnsemble::from_arbor_bytes(&bomb_cats),
            Err(ArborError::InvalidData { .. })
        ));

        // 7. Corrupted Section 3 GBDT magic or length (with valid CRC32).
        let mut framed_body = encode_arbor_with_gbdt_section(&ens, Some(b"abc"));
        framed_body.truncate(framed_body.len() - 4);
        let sec3_start = framed_body.len() - 15;
        framed_body[sec3_start] = b'X';
        assert!(matches!(
            TreeEnsemble::from_arbor_bytes(&seal(framed_body)),
            Err(ArborError::InvalidData { .. })
        ));
    }

    // =========================================================================
    // M6-T03: Strict Pure-Rust RFC-8259 JSON parser & writer compliance
    // =========================================================================
    #[test]
    fn m6_t03_rfc8259_json_parser_and_writer_compliance() {
        // Escapes, UTF-8, and UTF-16 surrogate pairs.
        let parsed = parse_json(
            r#"{"s":"hello \"world\" \\ \/ \b\f\n\r\t \u0041 \uD83D\uDE00 日本語","n":[-42,0,3.141592653589793,-0.0],"b":[true,false,null]}"#,
        )
        .unwrap();
        assert_eq!(
            parsed.get("s").and_then(JsonValue::as_str),
            Some("hello \"world\" \\ / \u{0008}\u{000C}\n\r\t A 😀 日本語")
        );
        let serialized = write_json(&parsed).unwrap();
        let reparsed = parse_json(&serialized).unwrap();
        assert_eq!(reparsed, parsed);

        // Verify -0.0 bit preservation through write_json -> parse_json.
        let neg_zero = JsonValue::Number(JsonNumber::Float(-0.0));
        let neg_zero_json = write_json(&neg_zero).unwrap();
        assert_eq!(neg_zero_json, "-0.0");
        let neg_zero_back = parse_json(&neg_zero_json).unwrap();
        assert_eq!(
            neg_zero_back.as_f64().unwrap().to_bits(),
            (-0.0_f64).to_bits()
        );

        // Exact 0-ULP round-trip on special & random finite IEEE-754 f64 values.
        let special_f64s = [
            0.0,
            -0.0,
            f64::from_bits(1),
            -f64::from_bits(1),
            f64::MIN_POSITIVE,
            -f64::MIN_POSITIVE,
            1.0_f64.next_up(),
            1.0_f64.next_down(),
            f64::MAX,
            -f64::MAX,
            f64::MAX.next_down(),
        ];
        for v in special_f64s {
            let mut s = String::new();
            write_json_f64(&mut s, v, "test").unwrap();
            let back = parse_json(&s).unwrap().as_f64().unwrap();
            assert_eq!(
                back.to_bits(),
                v.to_bits(),
                "f64 round-trip mismatch for {v:?} -> '{s}'"
            );
        }
        let mut rng = Xoshiro256PlusPlus::from_seed(0x004D_3654_3033_u64);
        #[cfg(miri)]
        const N_RAND: usize = 64;
        #[cfg(not(miri))]
        const N_RAND: usize = 2_000;
        for _ in 0..N_RAND {
            let v = f64::from_bits(rng.next_u64());
            if !v.is_finite() {
                continue;
            }
            let mut s = String::new();
            write_json_f64(&mut s, v, "test").unwrap();
            let back = parse_json(&s).unwrap().as_f64().unwrap();
            assert_eq!(back.to_bits(), v.to_bits());
        }

        // Depth boundary: 64 allowed, 65 rejected.
        let ok_64 = format!(
            "{}{}",
            "[".repeat(MAX_JSON_DEPTH),
            "]".repeat(MAX_JSON_DEPTH)
        );
        assert!(parse_json(&ok_64).is_ok());
        let bad_65 = format!(
            "{}{}",
            "[".repeat(MAX_JSON_DEPTH + 1),
            "]".repeat(MAX_JSON_DEPTH + 1)
        );
        assert!(matches!(
            parse_json(&bad_65),
            Err(ArborError::InvalidData { .. })
        ));

        // Exhaustive RFC-8259 syntax & surrogate rejections.
        let invalid_inputs = [
            "",
            "   ",
            "NaN",
            "Infinity",
            "-Infinity",
            "inf",
            "+1",
            "+0.5",
            "01",
            "-01",
            "00",
            "1.",
            ".5",
            "-.5",
            "-",
            "1e",
            "1e+",
            "1E-",
            "1e400",
            "-1e400",
            "[1, 2,]",
            "{\"a\": 1,}",
            "{1: 2}",
            "123 456",
            "{} true",
            "\"unterminated",
            "\"raw\nnewline\"",
            "\"raw\ttab\"",
            "\"raw\x00nul\"",
            "\"\\x41\"",
            "\"\\uD800\"",
            "\"\\uD800abc\"",
            "\"\\uD800\\u0041\"",
            "\"\\uDC00\"",
            "\"\\u123G\"",
            "\"\\u123\"",
            "nul",
            "tru",
            "fals",
        ];
        for bad in invalid_inputs {
            assert!(
                matches!(parse_json(bad), Err(ArborError::InvalidData { .. })),
                "expected RFC-8259 rejection for: {bad:?}"
            );
        }

        // Writer rejects NaN and ±inf.
        for bad_f in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(matches!(
                write_json(&JsonValue::Number(JsonNumber::Float(bad_f))),
                Err(ArborError::InvalidFloat { .. })
            ));
        }
    }

    // =========================================================================
    // M6-T04: TreeEnsemble native JSON 0-ULP round-trip
    // =========================================================================
    #[test]
    fn m6_t04_tree_ensemble_native_json_zero_ulp_round_trip() {
        let trees = rich_test_trees(4);
        let ens = TreeEnsemble::try_new(
            4,
            vec![-0.0, f64::from_bits(1), f64::MAX.next_down()],
            PostTransform::Softmax,
            vec![trees[0].clone(), trees[1].clone(), trees[2].clone()],
        )
        .unwrap();

        let json = ens.to_json_string().unwrap();
        assert!(json.contains("\"threshold_pos_inf\":true"));
        assert!(json.contains("\"ffffffffffffffff\""));
        assert!(json.contains("\"0123456789abcdef\""));

        let decoded = TreeEnsemble::from_json_str(&json).unwrap();
        assert_eq!(decoded, ens);
        assert_ensembles_bit_exact(&ens, &decoded);

        // Reject invalid native JSON schema variants.
        let bad_format = json.replace(TREE_ENSEMBLE_JSON_FORMAT, "other.format.v3");
        assert!(matches!(
            TreeEnsemble::from_json_str(&bad_format),
            Err(ArborError::InvalidData { .. })
        ));
        let bad_ver = json.replace("\"version\":3", "\"version\":2");
        assert!(matches!(
            TreeEnsemble::from_json_str(&bad_ver),
            Err(ArborError::InvalidData { .. })
        ));
        let bad_hex = json.replace("\"ffffffffffffffff\"", "\"+000000000000001\"");
        assert!(matches!(
            TreeEnsemble::from_json_str(&bad_hex),
            Err(ArborError::InvalidData { .. })
        ));
        let bad_pos_inf = json.replace(
            "\"threshold\":null,\"threshold_pos_inf\":true",
            "\"threshold\":1.0,\"threshold_pos_inf\":true",
        );
        assert!(matches!(
            TreeEnsemble::from_json_str(&bad_pos_inf),
            Err(ArborError::InvalidData { .. })
        ));
    }

    // =========================================================================
    // M6-T05: LightGBM .txt decision_type trap matrix (M6-Trap-LGB-01)
    // =========================================================================
    #[test]
    fn m6_t05_lightgbm_decision_type_missing_types_truth_table() {
        fn make_single_split_lgb(thresh: f64, dt: u8) -> String {
            format!(
                "tree\n\
                 version=v4\n\
                 num_class=1\n\
                 num_tree_per_iteration=1\n\
                 label_index=0\n\
                 max_feature_idx=0\n\
                 objective=regression\n\
                 feature_names=f0\n\
                 feature_infos=none\n\n\
                 Tree=0\n\
                 num_leaves=2\n\
                 num_cat=0\n\
                 split_feature=0\n\
                 split_gain=1.0\n\
                 threshold={thresh}\n\
                 decision_type={dt}\n\
                 left_child=-1\n\
                 right_child=-2\n\
                 leaf_value=10.0 20.0\n\
                 leaf_weight=1 1\n\
                 leaf_count=1 1\n\
                 internal_value=15.0\n\
                 internal_weight=2\n\
                 internal_count=2\n\
                 is_linear=0\n\
                 shrinkage=1\n\n\
                 end of trees\n"
            )
        }

        let k_zero = TreeNode::LGB_ZERO_THRESHOLD;
        let test_inputs = [
            f64::NAN,
            0.0,
            -0.0,
            1e-36,
            -1e-36,
            k_zero,
            -k_zero,
            k_zero.next_up(),
            -(k_zero.next_up()),
            -2.0,
            -1.5,
            1.5,
            2.0,
        ];

        for thresh in [-1.5_f64, 1.5_f64] {
            for missing_type in [0u8, 1u8, 2u8] {
                for raw_dft_left in [false, true] {
                    let dt = (if raw_dft_left { 2u8 } else { 0u8 }) | (missing_type << 2);
                    let txt = make_single_split_lgb(thresh, dt);
                    let ens = TreeEnsemble::from_lightgbm_text(&txt).unwrap();

                    // Re-export and re-import to verify export preserves exact semantics too.
                    let re_txt = ens.to_lightgbm_text().unwrap();
                    let re_ens = TreeEnsemble::from_lightgbm_text(&re_txt).unwrap();

                    for &x in &test_inputs {
                        // Exact C++ LightGBM NumericalDecision oracle (`include/LightGBM/tree.h:276-292`).
                        let expected_left = match missing_type {
                            0 => {
                                // MissingType::None: NaN coerced to 0.0, ignoring default_left!
                                let v = if x.is_nan() { 0.0 } else { x };
                                v <= thresh
                            }
                            1 => {
                                // MissingType::Zero: NaN or |x| <= 1e-35_f32 -> default_left.
                                if x.is_nan() || x.abs() <= k_zero {
                                    raw_dft_left
                                } else {
                                    x <= thresh
                                }
                            }
                            2 => {
                                // MissingType::NaN: NaN -> default_left.
                                if x.is_nan() {
                                    raw_dft_left
                                } else {
                                    x <= thresh
                                }
                            }
                            _ => unreachable!(),
                        };
                        let expected_val: f64 = if expected_left { 10.0 } else { 20.0 };
                        let got = eval_reference_raw(&ens, &[x], true).unwrap()[0];
                        let got_re = eval_reference_raw(&re_ens, &[x], true).unwrap()[0];
                        assert_eq!(
                            got.to_bits(),
                            expected_val.to_bits(),
                            "LGB import mismatch: thresh={thresh}, mt={missing_type}, dft={raw_dft_left}, x={x:?}"
                        );
                        assert_eq!(
                            got_re.to_bits(),
                            expected_val.to_bits(),
                            "LGB round-trip mismatch: thresh={thresh}, mt={missing_type}, dft={raw_dft_left}, x={x:?}"
                        );
                    }
                }
            }
        }
    }

    // =========================================================================
    // M6-T06: LightGBM categorical u32 bitsets, stumps, average_output, K=4, tree_sizes
    // =========================================================================
    #[test]
    fn m6_t06_lightgbm_categorical_stump_average_output_multiclass_and_tree_sizes() {
        // Multi-word u32 categorical bitset (bits 0, 31, 32, 63, 64, 70 across 3 u32 words),
        // kDefaultLeftMask set (dt = 3 = cat | default_left) to prove NaN/OOB STILL route right,
        // shrinkage=0.1 (must NOT re-multiply leaf_value!), negative split_gain (drops stats cleanly),
        // CRLF + UTF-8 BOM + pandas_categorical trailer.
        let w0: u32 = (1u32 << 0) | (1u32 << 31);
        let w1: u32 = (1u32 << 0) | (1u32 << 31); // cats 32, 63
        let w2: u32 = (1u32 << 0) | (1u32 << 6); // cats 64, 70
        let lgb_cat_txt = format!(
            "\u{FEFF}tree\r\n\
             version=v4\r\n\
             num_class=1\r\n\
             num_tree_per_iteration=1\r\n\
             label_index=0\r\n\
             max_feature_idx=1\r\n\
             objective=regression\r\n\
             average_output\r\n\
             feature_names=c0 f1\r\n\
             feature_infos=none none\r\n\r\n\
             Tree=0\r\n\
             num_leaves=2\r\n\
             num_cat=1\r\n\
             split_feature=0\r\n\
             split_gain=-1e-7\r\n\
             threshold=0\r\n\
             decision_type=3\r\n\
             left_child=-1\r\n\
             right_child=-2\r\n\
             leaf_value=30.0 -9.0\r\n\
             leaf_weight=1 1\r\n\
             leaf_count=0 1\r\n\
             internal_value=0\r\n\
             internal_weight=2\r\n\
             internal_count=2\r\n\
             cat_boundaries=0 3\r\n\
             cat_threshold={w0} {w1} {w2}\r\n\
             is_linear=0\r\n\
             shrinkage=0.1\r\n\r\n\
             Tree=1\r\n\
             num_leaves=1\r\n\
             num_cat=0\r\n\
             split_feature=\r\n\
             split_gain=\r\n\
             threshold=\r\n\
             decision_type=\r\n\
             left_child=\r\n\
             right_child=\r\n\
             leaf_value=6.0\r\n\
             leaf_weight=10\r\n\
             leaf_count=10\r\n\
             internal_value=\r\n\
             internal_weight=\r\n\
             internal_count=\r\n\
             is_linear=0\r\n\
             shrinkage=0.1\r\n\r\n\
             Tree=2\r\n\
             num_leaves=1\r\n\
             num_cat=0\r\n\
             leaf_value=3.0\r\n\
             is_linear=0\r\n\
             shrinkage=0.1\r\n\r\n\
             end of trees\r\n\
             pandas_categorical:[[\"a\",\"b\"]]\r\n"
        );

        let ens = TreeEnsemble::from_lightgbm_text(&lgb_cat_txt).unwrap();
        let ens_trees = ens.flat_trees().unwrap();
        assert_eq!(ens.num_trees(), 3);
        assert!(ens_trees[0].stats().is_none()); // negative split_gain & 0 leaf_count dropped cleanly
        assert_eq!(ens_trees[1].num_nodes(), 1);
        assert_eq!(ens_trees[2].num_nodes(), 1);

        // average_output across 3 iterations:
        // Left cats (0,31,32,63,64,70) => (30 + 6 + 3) / 3 = 13.0
        // Right cats (1,65,999,-1,NaN) => (-9 + 6 + 3) / 3 = 0.0
        for c in [0.0, 31.0, 32.0, 63.0, 64.0, 70.0] {
            let p = eval_reference_raw(&ens, &[c, 0.0], true).unwrap()[0];
            assert_eq!(p, 13.0, "cat {c} should route left");
        }
        for c in [1.0, 30.0, 33.0, 65.0, 71.0, 999.0, -1.0, f64::NAN] {
            let p = eval_reference_raw(&ens, &[c, 0.0], true).unwrap()[0];
            assert_eq!(
                p, 0.0,
                "cat {c:?} should route right (ignoring kDefaultLeftMask)"
            );
        }

        // Multiclass K=4 with non-zero base_scores & categorical default_left=true child swap!
        let cat_dft_left = FlatTree::try_new(
            2,
            &[
                TreeNode::categorical_split(0, 0, 1, 1, 2, true, 0),
                TreeNode::leaf(1.0, 0, 1),
                TreeNode::leaf(-2.0, 1, 1),
            ],
            None,
            vec![0b0101], // cats 0, 2, OOB, NaN -> left (1.0); others in 0..64 -> right (-2.0)
        )
        .unwrap();
        let cat_xgb_dft_left = FlatTree::try_new(
            2,
            &[
                TreeNode::categorical_split_right_bitset(0, 0, 1, 1, 2, true, 0),
                TreeNode::leaf(0.5, 0, 1),
                TreeNode::leaf(2.5, 1, 1),
            ],
            None,
            vec![0b1010], // cats 1, 3 -> right (2.5); others + NaN -> left (0.5)
        )
        .unwrap();
        let num_tree = FlatTree::try_new(
            2,
            &[
                TreeNode::numerical_split(1, 0.5, 1, 2, false, 0),
                TreeNode::leaf(-0.25, 0, 1),
                TreeNode::leaf(0.75, 1, 1),
            ],
            None,
            Vec::new(),
        )
        .unwrap();
        let stump = FlatTree::try_stump(2, 0.125, None).unwrap();

        let mc_ens = TreeEnsemble::try_new(
            2,
            vec![0.1, -0.2, 0.3, -0.4],
            PostTransform::Softmax,
            vec![cat_dft_left, cat_xgb_dft_left, num_tree, stump],
        )
        .unwrap();

        let exported = mc_ens.to_lightgbm_text().unwrap();

        // Verify byte-exact `tree_sizes` offsets land on exact `Tree={i}\n` boundaries!
        let sizes_line = exported
            .lines()
            .find(|l| l.starts_with("tree_sizes="))
            .unwrap();
        let sizes: Vec<usize> = sizes_line["tree_sizes=".len()..]
            .split_ascii_whitespace()
            .map(|s| s.parse::<usize>().unwrap())
            .collect();
        assert_eq!(sizes.len(), 4);
        let trees_start = exported.find("Tree=0\n").unwrap();
        let mut cursor = trees_start;
        for (i, &sz) in sizes.iter().enumerate() {
            assert!(
                exported[cursor..].starts_with(&format!("Tree={i}\n")),
                "tree_sizes offset mismatch at Tree={i}"
            );
            cursor += sz;
        }
        assert!(exported[cursor..].starts_with("end of trees\n"));

        // Re-import and verify 0-ULP raw + Softmax parity across edge inputs.
        let reimported = TreeEnsemble::from_lightgbm_text(&exported).unwrap();
        for row in [
            [0.0, 0.0],
            [1.0, 0.5],
            [2.0, 1.0],
            [3.0, f64::NAN],
            [70.0, -1.0],
            [-5.0, 0.25],
            [f64::NAN, f64::NAN],
        ] {
            let m_orig = eval_reference_raw(&mc_ens, &row, true).unwrap();
            let m_re = eval_reference_raw(&reimported, &row, true).unwrap();
            let p_orig = eval_reference_raw(&mc_ens, &row, false).unwrap();
            let p_re = eval_reference_raw(&reimported, &row, false).unwrap();
            for k in 0..4 {
                assert_eq!(
                    m_orig[k].to_bits(),
                    m_re[k].to_bits(),
                    "multiclass K=4 raw margin mismatch at row={row:?}, class={k}: {} vs {}",
                    m_orig[k],
                    m_re[k]
                );
                #[cfg(not(miri))]
                assert_eq!(p_orig[k].to_bits(), p_re[k].to_bits());
                #[cfg(miri)]
                assert!((p_orig[k] - p_re[k]).abs() <= 1e-14);
            }
        }

        // Empty ensemble export synthesizes num_outputs 1-leaf bias stumps.
        let empty_sig = TreeEnsemble::try_empty(2, vec![0.75], PostTransform::Sigmoid).unwrap();
        let empty_txt = empty_sig.to_lightgbm_text().unwrap();
        let empty_re = TreeEnsemble::from_lightgbm_text(&empty_txt).unwrap();
        assert_eq!(
            eval_reference_raw(&empty_sig, &[0.0, 0.0], true).unwrap()[0].to_bits(),
            eval_reference_raw(&empty_re, &[0.0, 0.0], true).unwrap()[0].to_bits()
        );
        let sig_orig = eval_reference_raw(&empty_sig, &[0.0, 0.0], false).unwrap()[0];
        let sig_re = eval_reference_raw(&empty_re, &[0.0, 0.0], false).unwrap()[0];
        #[cfg(not(miri))]
        assert_eq!(sig_orig.to_bits(), sig_re.to_bits());
        #[cfg(miri)]
        assert!((sig_orig - sig_re).abs() <= 1e-14);

        // Asymmetric XGB categorical (FLAG_CAT_RIGHT_BITSET with default_left=false) rejected on LGB export.
        let asym_tree = FlatTree::try_new(
            2,
            &[
                TreeNode::categorical_split_right_bitset(0, 0, 1, 1, 2, false, 0),
                TreeNode::leaf(0.0, 0, 1),
                TreeNode::leaf(1.0, 1, 1),
            ],
            None,
            vec![0b1],
        )
        .unwrap();
        let asym_ens =
            TreeEnsemble::try_new(2, vec![0.0], PostTransform::Identity, vec![asym_tree]).unwrap();
        assert!(matches!(
            asym_ens.to_lightgbm_text(),
            Err(ArborError::InvalidData { .. })
        ));
    }

    // =========================================================================
    // M6-T07: LightGBM .txt unsupported feature rejection (M6-Trap-LGB-06)
    // =========================================================================
    #[test]
    fn m6_t07_lightgbm_rejects_unsupported_objectives_linear_and_corrupt_topology() {
        let base = |header: &str, obj: &str, tree_body: &str, trailer: &str| {
            format!(
                "{header}\n\
                 version=v4\n\
                 num_class=1\n\
                 num_tree_per_iteration=1\n\
                 label_index=0\n\
                 max_feature_idx=1\n\
                 objective={obj}\n\
                 feature_names=f0 f1\n\
                 feature_infos=none none\n\n\
                 Tree=0\n\
                 {tree_body}\n\
                 end of trees\n\
                 {trailer}\n"
            )
        };
        let valid_stump = "num_leaves=1\nnum_cat=0\nleaf_value=0.5\nis_linear=0\nshrinkage=1\n";

        let bad_cases = [
            base("gblinear", "regression", valid_stump, ""),
            base("tree", "regression sqrt", valid_stump, ""),
            base("tree", "binary sigmoid:0.5", valid_stump, ""),
            base("tree", "binary sigmoid:2.0", valid_stump, ""),
            base("tree", "cross_entropy_lambda", valid_stump, ""),
            base("tree", "multiclassova num_class:3", valid_stump, ""),
            base("tree", "unknown_obj", valid_stump, ""),
            base(
                "tree",
                "regression",
                "num_leaves=1\nnum_cat=0\nleaf_value=0.5\nis_linear=1\n",
                "",
            ),
            base(
                "tree",
                "regression",
                valid_stump,
                "parameters:\n[linear_tree: 1]\nend of parameters",
            ),
            base(
                "tree",
                "regression",
                valid_stump,
                "parameters:\n[reg_sqrt: 1]\nend of parameters",
            ),
            // Cyclic internal child (0 -> 0).
            base(
                "tree",
                "regression",
                "num_leaves=2\nnum_cat=0\nsplit_feature=0\nthreshold=0.0\ndecision_type=8\nleft_child=0\nright_child=-1\nleaf_value=0 1\n",
                "",
            ),
            // Dangling out-of-range leaf child (-99).
            base(
                "tree",
                "regression",
                "num_leaves=2\nnum_cat=0\nsplit_feature=0\nthreshold=0.0\ndecision_type=8\nleft_child=-1\nright_child=-99\nleaf_value=0 1\n",
                "",
            ),
            // Shared leaf child (-1, -1).
            base(
                "tree",
                "regression",
                "num_leaves=2\nnum_cat=0\nsplit_feature=0\nthreshold=0.0\ndecision_type=8\nleft_child=-1\nright_child=-1\nleaf_value=0 1\n",
                "",
            ),
            // Invalid missing_type = 3 (dt = 12).
            base(
                "tree",
                "regression",
                "num_leaves=2\nnum_cat=0\nsplit_feature=0\nthreshold=0.0\ndecision_type=12\nleft_child=-1\nright_child=-2\nleaf_value=0 1\n",
                "",
            ),
        ];

        for (i, bad) in bad_cases.iter().enumerate() {
            assert!(
                matches!(
                    TreeEnsemble::from_lightgbm_text(bad),
                    Err(ArborError::InvalidData { .. })
                ),
                "LGB bad case {i} should fail"
            );
        }
    }

    // =========================================================================
    // M6-T08: XGBoost union leaf_value, DART weight_drop, num_deleted BFS, parallel trees
    // =========================================================================
    #[test]
    fn m6_t08_xgboost_union_leaf_dart_weight_drop_pruned_deleted_and_parallel_trees() {
        // Tree has 5 allocated slots with num_deleted = 2 (slots 1 and 2 pruned/dead!),
        // root 0 points to live leaves 3 and 4; base_weights holds unshrunk values (10x larger)
        // that MUST be ignored in favor of split_conditions; default_left uses legacy booleans!
        let xgb_dart = r#"{
            "version": [3, 5, 0],
            "learner": {
                "attributes": {},
                "feature_names": [],
                "feature_types": ["float", "float"],
                "learner_model_param": {
                    "base_score": "[0.5]",
                    "boost_from_average": "1",
                    "num_class": "0",
                    "num_feature": "2",
                    "num_target": "1"
                },
                "objective": { "name": "reg:squarederror" },
                "gradient_booster": {
                    "name": "dart",
                    "model": {
                        "gbtree_model_param": { "num_parallel_tree": "1", "num_trees": "2" },
                        "iteration_indptr": [0, 1, 2],
                        "tree_info": [0, 0],
                        "weight_drop": [0.5, 2.0],
                        "trees": [
                            {
                                "id": 0,
                                "tree_param": { "num_deleted": "2", "num_feature": "2", "num_nodes": "5", "size_leaf_vector": "1" },
                                "left_children":    [3, -1, -1, -1, -1],
                                "right_children":   [4, -1, -1, -1, -1],
                                "parents":          [2147483647, -1, -1, 0, 0],
                                "split_indices":    [0, 0, 0, 0, 0],
                                "split_conditions": [1.5, 999.0, 999.0, 2.0, -4.0],
                                "default_left":     [true, false, false, false, false],
                                "base_weights":     [0.0, 999.0, 999.0, 20.0, -40.0],
                                "sum_hessian":      [10.0, 0.0, 0.0, 4.0, 6.0],
                                "loss_changes":     [1.0, 0.0, 0.0, 0.0, 0.0]
                            },
                            {
                                "id": 1,
                                "tree_param": { "num_deleted": "0", "num_feature": "2", "num_nodes": "1", "size_leaf_vector": "1" },
                                "left_children":    [-1],
                                "right_children":   [-1],
                                "parents":          [2147483647],
                                "split_indices":    [0],
                                "split_conditions": [0.25],
                                "default_left":     [0],
                                "base_weights":     [2.5],
                                "sum_hessian":      [10.0],
                                "loss_changes":     [0.0]
                            }
                        ]
                    }
                }
            }
        }"#;

        let ens = TreeEnsemble::from_xgboost_json(xgb_dart).unwrap();
        let ens_trees = ens.flat_trees().unwrap();
        assert_eq!(ens.num_trees(), 2);
        assert_eq!(ens_trees[0].num_nodes(), 3); // 5 - 2 deleted compacted cleanly!
        assert!(ens_trees[0].stats().is_none()); // never fabricates sample_count
        assert_eq!(ens_trees[1].num_nodes(), 1);

        // x0 = 1.0 (< 1.5 -> left): base 0.5 + 2.0*0.5 + 0.25*2.0 = 2.0
        assert_eq!(eval_reference_raw(&ens, &[1.0, 0.0], true).unwrap()[0], 2.0);
        // x0 = 1.5 (!(1.5 < 1.5) -> right): base 0.5 + (-4.0)*0.5 + 0.25*2.0 = -1.0
        assert_eq!(
            eval_reference_raw(&ens, &[1.5, 0.0], true).unwrap()[0],
            -1.0
        );
        // x0 = NaN (default_left = true -> left): 2.0
        assert_eq!(
            eval_reference_raw(&ens, &[f64::NAN, 0.0], true).unwrap()[0],
            2.0
        );

        // Verify num_parallel_tree = 2 with K = 3 permutes group-major [0,0,1,1,2,2] to round-robin.
        let stump = |id: usize, v: f32| {
            format!(
                "{{\"id\":{id},\"tree_param\":{{\"num_deleted\":\"0\",\"num_feature\":\"1\",\"num_nodes\":\"1\",\"size_leaf_vector\":\"1\"}},\"left_children\":[-1],\"right_children\":[-1],\"parents\":[2147483647],\"split_indices\":[0],\"split_conditions\":[{v}],\"default_left\":[0],\"base_weights\":[{v}],\"sum_hessian\":[1.0],\"loss_changes\":[0.0]}}"
            )
        };
        let par_json = format!(
            "{{\"version\":[3,5,0],\"learner\":{{\"attributes\":{{}},\"learner_model_param\":{{\"base_score\":\"[0,0,0]\",\"num_class\":\"3\",\"num_feature\":\"1\",\"num_target\":\"1\"}},\"objective\":{{\"name\":\"multi:softprob\"}},\"gradient_booster\":{{\"name\":\"gbtree\",\"model\":{{\"gbtree_model_param\":{{\"num_parallel_tree\":\"2\",\"num_trees\":\"6\"}},\"iteration_indptr\":[0,6],\"tree_info\":[0,0,1,1,2,2],\"trees\":[{},{},{},{},{},{}]}}}}}}}}",
            stump(0, 1.0),
            stump(1, 2.0),
            stump(2, 10.0),
            stump(3, 20.0),
            stump(4, 100.0),
            stump(5, 200.0),
        );
        let par_ens = TreeEnsemble::from_xgboost_json(&par_json).unwrap();
        let margins = eval_reference_raw(&par_ens, &[0.0], true).unwrap();
        assert_eq!(margins, vec![3.0, 30.0, 300.0]);
    }

    // =========================================================================
    // M6-T09: XGBoost base_score ParamArray + ProbToMargin / MarginToProb
    // =========================================================================
    #[test]
    fn m6_t09_xgboost_base_score_param_array_and_link_inversion() {
        let make_xgb = |obj: &str, num_class: &str, base_score: &str| {
            format!(
                "{{\"version\":[3,5,0],\"learner\":{{\"attributes\":{{}},\"learner_model_param\":{{\"base_score\":\"{base_score}\",\"num_class\":\"{num_class}\",\"num_feature\":\"2\",\"num_target\":\"1\"}},\"objective\":{{\"name\":\"{obj}\"}},\"gradient_booster\":{{\"name\":\"gbtree\",\"model\":{{\"gbtree_model_param\":{{\"num_parallel_tree\":\"1\",\"num_trees\":\"0\"}},\"iteration_indptr\":[0],\"tree_info\":[],\"trees\":[]}}}}}}}}"
            )
        };

        // Logistic: 0.5 -> 0.0 exact; 0.2 -> -ln(4.0_f32).
        let log_half =
            TreeEnsemble::from_xgboost_json(&make_xgb("binary:logistic", "0", "[5E-1]")).unwrap();
        assert_eq!(log_half.post_transform(), PostTransform::Sigmoid);
        assert_eq!(log_half.base_scores()[0], 0.0);

        let log_02 =
            TreeEnsemble::from_xgboost_json(&make_xgb("binary:logistic", "0", "(0.2)")).unwrap();
        let exp_m = f64::from(-((1.0_f32 / 0.2_f32 - 1.0_f32).ln()));
        #[cfg(not(miri))]
        assert_eq!(log_02.base_scores()[0].to_bits(), exp_m.to_bits());
        #[cfg(miri)]
        assert!((log_02.base_scores()[0] - exp_m).abs() <= 1e-5);
        // MarginToProb -> ProbToMargin round-trip.
        let re_log = TreeEnsemble::from_xgboost_json(&log_02.to_xgboost_json().unwrap()).unwrap();
        assert!((re_log.base_scores()[0] - log_02.base_scores()[0]).abs() <= 1e-5);

        // Log-link: poisson/tweedie/gamma/cox: 1 -> 0.0 exact, 2 -> ln(2_f32).
        for obj in ["count:poisson", "reg:tweedie", "reg:gamma", "survival:cox"] {
            let e1 = TreeEnsemble::from_xgboost_json(&make_xgb(obj, "0", "[1]")).unwrap();
            assert_eq!(e1.post_transform(), PostTransform::Exp);
            assert_eq!(e1.base_scores()[0], 0.0);
            let e2 = TreeEnsemble::from_xgboost_json(&make_xgb(obj, "0", "[2]")).unwrap();
            let ln2 = f64::from(2.0_f32.ln());
            #[cfg(not(miri))]
            assert_eq!(e2.base_scores()[0].to_bits(), ln2.to_bits());
            #[cfg(miri)]
            assert!((e2.base_scores()[0] - ln2).abs() <= 1e-5);
        }
        let exp_ens = TreeEnsemble::try_empty(2, vec![1.5], PostTransform::Exp).unwrap();
        let exp_re = TreeEnsemble::from_xgboost_json(&exp_ens.to_xgboost_json().unwrap()).unwrap();
        assert!((exp_re.base_scores()[0] - 1.5).abs() <= 1e-5);

        // Identity objectives (regression, logitraw, rank).
        for obj in [
            "reg:squarederror",
            "reg:absoluteerror",
            "reg:pseudohubererror",
            "reg:quantileerror",
            "binary:logitraw",
            "rank:ndcg",
            "rank:pairwise",
            "rank:map",
        ] {
            let e = TreeEnsemble::from_xgboost_json(&make_xgb(obj, "0", "0.75")).unwrap();
            assert_eq!(e.post_transform(), PostTransform::Identity);
            assert_eq!(e.base_scores()[0], 0.75);
        }

        // multi:softprob uses identity raw margins (NOT log-prob!) & scalar broadcast.
        let mc_scalar =
            TreeEnsemble::from_xgboost_json(&make_xgb("multi:softprob", "3", "[0.5]")).unwrap();
        assert_eq!(mc_scalar.post_transform(), PostTransform::Softmax);
        assert_eq!(mc_scalar.base_scores(), &[0.5, 0.5, 0.5]);

        let mc_vec =
            TreeEnsemble::from_xgboost_json(&make_xgb("multi:softprob", "3", "[0.25,-0.5,1.25]"))
                .unwrap();
        assert_eq!(mc_vec.base_scores(), &[0.25, -0.5, 1.25]);
        let mc_re = TreeEnsemble::from_xgboost_json(&mc_vec.to_xgboost_json().unwrap()).unwrap();
        assert_eq!(mc_re.base_scores(), &[0.25, -0.5, 1.25]);

        // Export rejects logistic/exp base_scores overflowing/underflowing f32 open domain.
        let bad_sig = TreeEnsemble::try_empty(2, vec![100.0], PostTransform::Sigmoid).unwrap();
        assert!(matches!(
            bad_sig.to_xgboost_json(),
            Err(ArborError::InvalidData { .. })
        ));
        let bad_exp = TreeEnsemble::try_empty(2, vec![100.0], PostTransform::Exp).unwrap();
        assert!(matches!(
            bad_exp.to_xgboost_json(),
            Err(ArborError::InvalidData { .. })
        ));
    }

    // =========================================================================
    // M6-T10: XGBoost strict < vs <= boundary & f32::next_up() export (M6-Trap-XGB-04)
    // =========================================================================
    #[test]
    fn m6_t10_xgboost_strict_lt_and_f32_next_up_boundary_equivalence() {
        // Test ArborSum `<= tau` exported to XGBoost `< cond_f32` and re-imported across all tricky taus.
        let taus = [
            0.0_f64,
            -0.0_f64,
            1.5_f64,
            -1.5_f64,
            f64::from_bits(1),
            -f64::from_bits(1),
            1.0 + 1e-10,
            -1.0 - 1e-10,
            -f64::from(f32::MAX),
            -f64::MAX,
            f64::from(f32::MAX.next_down()),
        ];

        for tau in taus {
            for dft_left in [false, true] {
                let tree = FlatTree::try_new(
                    1,
                    &[
                        TreeNode::numerical_split(0, tau, 1, 2, dft_left, 0),
                        TreeNode::leaf(-1.0, 0, 1),
                        TreeNode::leaf(1.0, 1, 1),
                    ],
                    None,
                    Vec::new(),
                )
                .unwrap();
                let ens = TreeEnsemble::try_new(1, vec![0.0], PostTransform::Identity, vec![tree])
                    .unwrap();
                let xgb_json = ens.to_xgboost_json().unwrap();
                let parsed_ast = parse_json(&xgb_json).unwrap();
                // Verify v3.5.0 header & root parents[0] = i32::MAX.
                assert_eq!(
                    parsed_ast.get("version").unwrap().as_array().unwrap().len(),
                    3
                );
                let parents0 = parsed_ast
                    .get("learner")
                    .unwrap()
                    .get("gradient_booster")
                    .unwrap()
                    .get("model")
                    .unwrap()
                    .get("trees")
                    .unwrap()
                    .as_array()
                    .unwrap()[0]
                    .get("parents")
                    .unwrap()
                    .as_array()
                    .unwrap()[0]
                    .as_i64()
                    .unwrap();
                assert_eq!(parents0, i64::from(i32::MAX));

                let re = TreeEnsemble::from_xgboost_json(&xgb_json).unwrap();
                let re_trees = re.flat_trees().unwrap();
                assert!(re.has_extended_routing());
                assert!(re_trees[0].nodes()[0].is_strict_lt());

                let cond_f32 = re_trees[0].nodes()[0].threshold() as f32;
                let probe_f32s = [
                    -f32::MAX,
                    (-f32::MAX).next_up(),
                    -1.5_f32,
                    -f32::from_bits(1),
                    -0.0_f32,
                    0.0_f32,
                    f32::from_bits(1),
                    1.5_f32,
                    cond_f32.next_down(),
                    cond_f32,
                    cond_f32.next_up(),
                    f32::MAX.next_down(),
                    f32::MAX,
                    f32::NAN,
                ];
                for x32 in probe_f32s {
                    if x32.is_infinite() {
                        continue;
                    }
                    let x64 = f64::from(x32);
                    let id_orig = eval_reference_leaf_ids(&ens, &[x64]).unwrap();
                    let id_re = eval_reference_leaf_ids(&re, &[x64]).unwrap();
                    assert_eq!(
                        id_orig, id_re,
                        "boundary routing mismatch for tau={tau:?}, dft={dft_left}, cond_f32={cond_f32:?}, x32={x32:?}"
                    );
                }
            }
        }

        // Strict `<` with f64 input strictly in (cond_f32.next_down(), cond_f32) routes LEFT.
        let strict_tree = FlatTree::try_new(
            1,
            &[
                TreeNode::numerical_split_with_flags(0, 1.5, 1, 2, false, true, false, 0),
                TreeNode::leaf(-2.0, 0, 1),
                TreeNode::leaf(2.0, 1, 1),
            ],
            None,
            Vec::new(),
        )
        .unwrap();
        let strict_ens =
            TreeEnsemble::try_new(1, vec![0.0], PostTransform::Identity, vec![strict_tree])
                .unwrap();
        assert_eq!(
            eval_reference_raw(&strict_ens, &[1.5_f64.next_down()], true).unwrap()[0],
            -2.0
        );
        assert_eq!(
            eval_reference_raw(&strict_ens, &[1.5], true).unwrap()[0],
            2.0
        );
        // Round-trip strict_lt preserves exact threshold (0 ULP drift!).
        let re_strict =
            TreeEnsemble::from_xgboost_json(&strict_ens.to_xgboost_json().unwrap()).unwrap();
        assert_eq!(
            re_strict.flat_trees().unwrap()[0].nodes()[0].threshold(),
            1.5
        );

        // Reject finite tau >= f64::from(f32::MAX) on `<=` export.
        for bad_tau in [f64::from(f32::MAX), f64::MAX] {
            let t = FlatTree::try_new(
                1,
                &[
                    TreeNode::numerical_split(0, bad_tau, 1, 2, false, 0),
                    TreeNode::leaf(0.0, 0, 1),
                    TreeNode::leaf(1.0, 1, 1),
                ],
                None,
                Vec::new(),
            )
            .unwrap();
            let e = TreeEnsemble::try_new(1, vec![0.0], PostTransform::Identity, vec![t]).unwrap();
            assert!(matches!(
                e.to_xgboost_json(),
                Err(ArborError::InvalidData { .. })
            ));
        }

        // Pure `{all finite} vs {NaN}` isolation (`+inf` threshold) exports losslessly via
        // child-swap + `split_condition = -f32::MAX` across every finite `f32` and `NaN`.
        for dft_left in [false, true] {
            let t = FlatTree::try_new(
                1,
                &[
                    TreeNode::numerical_split(0, f64::INFINITY, 1, 2, dft_left, 0),
                    TreeNode::leaf(-3.5, 0, 1),
                    TreeNode::leaf(7.25, 1, 1),
                ],
                None,
                Vec::new(),
            )
            .unwrap();
            let orig =
                TreeEnsemble::try_new(1, vec![0.0], PostTransform::Identity, vec![t]).unwrap();
            let xgb_json = orig.to_xgboost_json().unwrap();
            let roundtrip = TreeEnsemble::from_xgboost_json(&xgb_json).unwrap();
            for probe in [
                -f32::MAX,
                (-f32::MAX).next_up(),
                -1.0_f32,
                -0.0_f32,
                0.0_f32,
                1.0_f32,
                f32::MAX.next_down(),
                f32::MAX,
                f32::NAN,
            ] {
                let x = f64::from(probe);
                assert_eq!(
                    eval_reference_raw(&orig, &[x], true).unwrap()[0].to_bits(),
                    eval_reference_raw(&roundtrip, &[x], true).unwrap()[0].to_bits(),
                    "pure missing-isolation mismatch for dft_left={dft_left}, probe={probe:?}"
                );
            }
        }

        // Reject `+inf` with FLAG_ZERO_AS_MISSING and default_left=false (0.0 vs non-zero conflict).
        let zm_inf_conflict = FlatTree::try_new(
            1,
            &[
                TreeNode::numerical_split_with_flags(0, f64::INFINITY, 1, 2, false, false, true, 0),
                TreeNode::leaf(0.0, 0, 1),
                TreeNode::leaf(1.0, 1, 1),
            ],
            None,
            Vec::new(),
        )
        .unwrap();
        let zm_inf_ens =
            TreeEnsemble::try_new(1, vec![0.0], PostTransform::Identity, vec![zm_inf_conflict])
                .unwrap();
        assert!(matches!(
            zm_inf_ens.to_xgboost_json(),
            Err(ArborError::InvalidData { .. })
        ));

        // Reject FLAG_ZERO_AS_MISSING when zero-band conflicts with `< cond_f32`.
        let zm_conflict = FlatTree::try_new(
            1,
            &[
                TreeNode::numerical_split_with_flags(0, 1.0, 1, 2, false, false, true, 0),
                TreeNode::leaf(0.0, 0, 1),
                TreeNode::leaf(1.0, 1, 1),
            ],
            None,
            Vec::new(),
        )
        .unwrap();
        let zm_ens =
            TreeEnsemble::try_new(1, vec![0.0], PostTransform::Identity, vec![zm_conflict])
                .unwrap();
        assert!(matches!(
            zm_ens.to_xgboost_json(),
            Err(ArborError::InvalidData { .. })
        ));
    }

    // =========================================================================
    // M6-T11: XGBoost inverted categorical right-bitset & NaN != OOB (M6-Trap-XGB-02)
    // =========================================================================
    #[test]
    fn m6_t11_xgboost_categorical_right_bitset_asymmetry_and_child_swap_export() {
        for dft_left in [0u8, 1u8] {
            let xgb_cat = format!(
                "{{\"version\":[3,5,0],\"learner\":{{\"attributes\":{{}},\"feature_names\":[],\"feature_types\":[\"c\"],\"learner_model_param\":{{\"base_score\":\"[0]\",\"num_class\":\"0\",\"num_feature\":\"1\",\"num_target\":\"1\"}},\"objective\":{{\"name\":\"reg:squarederror\"}},\"gradient_booster\":{{\"name\":\"gbtree\",\"model\":{{\"gbtree_model_param\":{{\"num_parallel_tree\":\"1\",\"num_trees\":\"1\"}},\"iteration_indptr\":[0,1],\"tree_info\":[0],\"trees\":[{{\"id\":0,\"tree_param\":{{\"num_deleted\":\"0\",\"num_feature\":\"1\",\"num_nodes\":\"3\",\"size_leaf_vector\":\"1\"}},\"left_children\":[1,-1,-1],\"right_children\":[2,-1,-1],\"parents\":[2147483647,0,0],\"split_indices\":[0,0,0],\"split_conditions\":[0,-10,20],\"default_left\":[{dft_left},0,0],\"base_weights\":[0,-10,20],\"sum_hessian\":[1,1,1],\"loss_changes\":[1,0,0],\"split_type\":[1,0,0],\"categories_nodes\":[0],\"categories_segments\":[0],\"categories_sizes\":[3],\"categories\":[1,3,70]}}]}}}}}}}}"
            );

            let ens = TreeEnsemble::from_xgboost_json(&xgb_cat).unwrap();
            assert!(ens.has_categorical_splits());
            assert!(ens.has_extended_routing());

            // Export back to XGBoost JSON and re-import.
            let re = TreeEnsemble::from_xgboost_json(&ens.to_xgboost_json().unwrap()).unwrap();

            // Categories {1, 3, 70} -> right (+20.0).
            for c in [1.0, 3.0, 70.0] {
                assert_eq!(eval_reference_raw(&ens, &[c], true).unwrap()[0], 20.0);
                assert_eq!(eval_reference_raw(&re, &[c], true).unwrap()[0], 20.0);
            }
            // Non-NaN categories NOT in {1, 3, 70} (including negative & OOB!) -> left (-10.0),
            // even when default_left == 0!
            for c in [0.0, 2.0, 4.0, 69.0, 71.0, 9999.0, -1.0, -42.0] {
                assert_eq!(eval_reference_raw(&ens, &[c], true).unwrap()[0], -10.0);
                assert_eq!(eval_reference_raw(&re, &[c], true).unwrap()[0], -10.0);
            }
            // NaN routes via default_left!
            let expected_nan = if dft_left == 1 { -10.0 } else { 20.0 };
            assert_eq!(
                eval_reference_raw(&ens, &[f64::NAN], true).unwrap()[0],
                expected_nan
            );
            assert_eq!(
                eval_reference_raw(&re, &[f64::NAN], true).unwrap()[0],
                expected_nan
            );

            // Fractional value rejected cleanly.
            assert!(matches!(
                eval_reference_raw(&ens, &[1.5], true),
                Err(ArborError::InvalidData { .. })
            ));
        }

        // Lossless ArborSum native left-bitset -> XGB JSON -> ArborSum round-trip
        // for BOTH default_left = false (child-swap) and default_left = true (complement)!
        for dft_left in [false, true] {
            let native_cat = FlatTree::try_new(
                1,
                &[
                    TreeNode::categorical_split(0, 0, 2, 1, 2, dft_left, 0),
                    TreeNode::leaf(-3.5, 0, 1),
                    TreeNode::leaf(4.25, 1, 1),
                ],
                None,
                vec![0b1010_0101, 1u64 << 6], // cats 0, 2, 5, 7, 70
            )
            .unwrap();
            let ens =
                TreeEnsemble::try_new(1, vec![0.0], PostTransform::Identity, vec![native_cat])
                    .unwrap();
            let re = TreeEnsemble::from_xgboost_json(&ens.to_xgboost_json().unwrap()).unwrap();

            for c in (-2..=135).map(f64::from).chain([9999.0, f64::NAN]) {
                let orig = eval_reference_raw(&ens, &[c], true).unwrap()[0];
                let got = eval_reference_raw(&re, &[c], true).unwrap()[0];
                assert_eq!(
                    orig.to_bits(),
                    got.to_bits(),
                    "native->XGB->native categorical mismatch for dft_left={dft_left}, c={c:?}"
                );
            }
        }

        // Degenerate empty right-category set rejected on XGBoost export.
        let empty_cat = FlatTree::try_new(
            1,
            &[
                TreeNode::categorical_split(0, 0, 1, 1, 2, false, 0),
                TreeNode::leaf(0.0, 0, 1),
                TreeNode::leaf(1.0, 1, 1),
            ],
            None,
            vec![0u64],
        )
        .unwrap();
        let empty_cat_ens =
            TreeEnsemble::try_new(1, vec![0.0], PostTransform::Identity, vec![empty_cat]).unwrap();
        assert!(matches!(
            empty_cat_ens.to_xgboost_json(),
            Err(ArborError::InvalidData { .. })
        ));
    }

    // =========================================================================
    // M6-T12: XGBoost unsupported feature & malformed schema rejection (M6-Trap-XGB-05)
    // =========================================================================
    #[test]
    fn m6_t12_xgboost_rejects_unsupported_boosters_objectives_cats_and_invalid_schemas() {
        let base_gblinear = r#"{"version":[3,5,0],"learner":{"attributes":{},"learner_model_param":{"base_score":"[0.5]","num_class":"0","num_feature":"2","num_target":"1"},"objective":{"name":"reg:squarederror"},"gradient_booster":{"name":"gblinear","model":{"weights":[0.1,0.2,0.3]}}}}"#;
        assert!(matches!(
            TreeEnsemble::from_xgboost_json(base_gblinear),
            Err(ArborError::InvalidData { .. })
        ));

        let multi_target = r#"{"version":[3,5,0],"learner":{"attributes":{},"learner_model_param":{"base_score":"[0.5,0.5]","num_class":"0","num_feature":"2","num_target":"2"},"objective":{"name":"reg:squarederror"},"gradient_booster":{"name":"gbtree","model":{"gbtree_model_param":{"num_parallel_tree":"1","num_trees":"0"},"tree_info":[],"trees":[]}}}}"#;
        assert!(matches!(
            TreeEnsemble::from_xgboost_json(multi_target),
            Err(ArborError::InvalidData { .. })
        ));

        let vec_leaf = r#"{"version":[3,5,0],"learner":{"attributes":{},"learner_model_param":{"base_score":"[0.5]","num_class":"0","num_feature":"1","num_target":"1"},"objective":{"name":"reg:squarederror"},"gradient_booster":{"name":"gbtree","model":{"gbtree_model_param":{"num_parallel_tree":"1","num_trees":"1"},"tree_info":[0],"trees":[{"id":0,"tree_param":{"num_deleted":"0","num_feature":"1","num_nodes":"1","size_leaf_vector":"2"},"left_children":[-1],"right_children":[-1],"parents":[2147483647],"split_indices":[0],"split_conditions":[0],"default_left":[0],"base_weights":[0],"sum_hessian":[1],"loss_changes":[0]}]}}}}"#;
        assert!(matches!(
            TreeEnsemble::from_xgboost_json(vec_leaf),
            Err(ArborError::InvalidData { .. })
        ));

        // Unsupported objectives (multi:softmax hard labels, reg:squaredlogerror, binary:hinge, survival:aft).
        for bad_obj in [
            "multi:softmax",
            "reg:squaredlogerror",
            "binary:hinge",
            "survival:aft",
            "unknown:obj",
        ] {
            let s = format!(
                "{{\"version\":[3,5,0],\"learner\":{{\"attributes\":{{}},\"learner_model_param\":{{\"base_score\":\"[0.5]\",\"num_class\":\"3\",\"num_feature\":\"1\",\"num_target\":\"1\"}},\"objective\":{{\"name\":\"{bad_obj}\"}},\"gradient_booster\":{{\"name\":\"gbtree\",\"model\":{{\"gbtree_model_param\":{{\"num_parallel_tree\":\"1\",\"num_trees\":\"0\"}},\"tree_info\":[],\"trees\":[]}}}}}}}}"
            );
            assert!(
                matches!(
                    TreeEnsemble::from_xgboost_json(&s),
                    Err(ArborError::InvalidData { .. })
                ),
                "expected rejection for objective {bad_obj}"
            );
        }

        // Non-empty DataFrame CatContainer rejected; empty CatContainer accepted.
        let non_empty_cats = r#"{"version":[3,5,0],"learner":{"attributes":{},"learner_model_param":{"base_score":"[0]","num_class":"0","num_feature":"1","num_target":"1"},"objective":{"name":"reg:squarederror"},"gradient_booster":{"name":"gbtree","model":{"cats":{"enc":[{"offsets":[0,1,2],"values":[65,66]}],"feature_segments":[0,2],"sorted_idx":[0,1]},"gbtree_model_param":{"num_parallel_tree":"1","num_trees":"0"},"tree_info":[],"trees":[]}}}}"#;
        assert!(matches!(
            TreeEnsemble::from_xgboost_json(non_empty_cats),
            Err(ArborError::InvalidData { .. })
        ));
        let empty_cats = r#"{"version":[3,5,0],"learner":{"attributes":{},"learner_model_param":{"base_score":"[0]","num_class":"0","num_feature":"1","num_target":"1"},"objective":{"name":"reg:squarederror"},"gradient_booster":{"name":"gbtree","model":{"cats":{"enc":[],"feature_segments":[0],"sorted_idx":[]},"gbtree_model_param":{"num_parallel_tree":"1","num_trees":"0"},"tree_info":[],"trees":[]}}}}"#;
        assert!(TreeEnsemble::from_xgboost_json(empty_cats).is_ok());

        // Out-of-domain logistic & log-link base_scores rejected.
        for (obj, bs) in [
            ("binary:logistic", "[0]"),
            ("binary:logistic", "[1]"),
            ("binary:logistic", "[-0.1]"),
            ("count:poisson", "[0]"),
            ("count:poisson", "[-1]"),
        ] {
            let s = format!(
                "{{\"version\":[3,5,0],\"learner\":{{\"attributes\":{{}},\"learner_model_param\":{{\"base_score\":\"{bs}\",\"num_class\":\"0\",\"num_feature\":\"1\",\"num_target\":\"1\"}},\"objective\":{{\"name\":\"{obj}\"}},\"gradient_booster\":{{\"name\":\"gbtree\",\"model\":{{\"gbtree_model_param\":{{\"num_parallel_tree\":\"1\",\"num_trees\":\"0\"}},\"tree_info\":[],\"trees\":[]}}}}}}}}"
            );
            assert!(matches!(
                TreeEnsemble::from_xgboost_json(&s),
                Err(ArborError::InvalidData { .. })
            ));
        }

        // Inconsistent children (lc == -1, rc == 1) and mismatched num_deleted rejected.
        let bad_children = r#"{"version":[3,5,0],"learner":{"attributes":{},"learner_model_param":{"base_score":"[0]","num_class":"0","num_feature":"1","num_target":"1"},"objective":{"name":"reg:squarederror"},"gradient_booster":{"name":"gbtree","model":{"gbtree_model_param":{"num_parallel_tree":"1","num_trees":"1"},"tree_info":[0],"trees":[{"id":0,"tree_param":{"num_deleted":"0","num_feature":"1","num_nodes":"3","size_leaf_vector":"1"},"left_children":[-1,-1,-1],"right_children":[1,-1,-1],"parents":[2147483647,0,0],"split_indices":[0,0,0],"split_conditions":[0,0,0],"default_left":[0,0,0],"base_weights":[0,0,0],"sum_hessian":[1,1,1],"loss_changes":[0,0,0]}]}}}}"#;
        assert!(matches!(
            TreeEnsemble::from_xgboost_json(bad_children),
            Err(ArborError::InvalidData { .. })
        ));
    }
}
