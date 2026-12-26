//! Exact bidirectional XGBoost `v3.5.0` JSON model (`.json`) codec for [`TreeEnsemble`].
//!
//! Neutralizes all audited XGBoost C++ format traps:
//! - Union leaf-value decoding (`split_conditions[i] * weight_drop[t]` for leaf predictions,
//!   never reading unshrunk `base_weights[i]`).
//! - `base_score` `ParamArray<float>` parsing and `f32`-faithful `ProbToMargin` / `MarginToProb`
//!   link inversion (`binary:logistic`, `count:poisson`/`reg:tweedie`/`reg:gamma`, identity for
//!   `reg:squarederror`/`multi:softprob`/`rank:*`).
//! - Strict `<` numerical routing via [`TreeNode::FLAG_STRICT_LT`] on import and provably exact
//!   `f32::next_up()` boundary conversion from `<=` on export across all finite `f32` inputs.
//! - Inverted right-going categorical bitsets ([`TreeNode::FLAG_CAT_RIGHT_BITSET`]) preserving
//!   `NaN -> default_left` vs non-`NaN` unseen/negative `-> left` asymmetry, plus lossless
//!   child-swap transforms on export.
//! - Dual-typed `default_left` (`0`/`1` and `false`/`true`), root `parents[0] = i32::MAX`,
//!   `num_deleted > 0` BFS compaction, `num_parallel_tree > 1` round-robin permutation, and
//!   explicit rejection of `gblinear`, `size_leaf_vector > 1`, `num_target > 1`, `multi:softmax`,
//!   and non-empty DataFrame `cats`.

#![deny(unsafe_code)]

use core::fmt::Write as _;

use crate::binning::canonicalize_f64;
use crate::error::{ArborError, Result};
use crate::io::json::{JsonNumber, JsonValue, parse_json, write_json_f32, write_json_str};
use crate::kernels::sigmoid_f64;
use crate::tree::{
    EnsembleTrees, FlatTree, LEAF_NODE_INDEX, PostTransform, TreeEnsemble, TreeNode,
};

const CTX_IMPORT: &str = "TreeEnsemble::from_xgboost_json";
const CTX_EXPORT: &str = "TreeEnsemble::to_xgboost_json";

#[derive(Clone, Copy, PartialEq, Eq)]
enum BaseScoreLink {
    Identity,
    Logistic,
    Log,
}

fn req_obj<'a>(parent: &'a JsonValue, key: &str) -> Result<&'a JsonValue> {
    let val = parent.get(key).ok_or_else(|| ArborError::InvalidData {
        context: CTX_IMPORT,
        reason: format!("missing required XGBoost JSON field '{key}'"),
    })?;
    if val.as_object().is_none() {
        return Err(ArborError::InvalidData {
            context: CTX_IMPORT,
            reason: format!("XGBoost JSON field '{key}' must be an object"),
        });
    }
    Ok(val)
}

fn req_arr<'a>(parent: &'a JsonValue, key: &str) -> Result<&'a [JsonValue]> {
    parent
        .get(key)
        .and_then(JsonValue::as_array)
        .ok_or_else(|| ArborError::InvalidData {
            context: CTX_IMPORT,
            reason: format!("missing or non-array XGBoost JSON field '{key}'"),
        })
}

fn req_str<'a>(parent: &'a JsonValue, key: &str) -> Result<&'a str> {
    parent
        .get(key)
        .and_then(JsonValue::as_str)
        .ok_or_else(|| ArborError::InvalidData {
            context: CTX_IMPORT,
            reason: format!("missing or non-string XGBoost JSON field '{key}'"),
        })
}

fn parse_str_usize(parent: &JsonValue, key: &str) -> Result<usize> {
    let s = req_str(parent, key)?;
    s.trim()
        .parse::<usize>()
        .map_err(|_| ArborError::InvalidData {
            context: CTX_IMPORT,
            reason: format!("invalid unsigned integer '{s}' in XGBoost field '{key}'"),
        })
}

fn parse_opt_str_usize(parent: &JsonValue, key: &str) -> Result<Option<usize>> {
    let Some(val) = parent.get(key) else {
        return Ok(None);
    };
    let s = val.as_str().ok_or_else(|| ArborError::InvalidData {
        context: CTX_IMPORT,
        reason: format!("XGBoost field '{key}' must be a string"),
    })?;
    let parsed = s
        .trim()
        .parse::<usize>()
        .map_err(|_| ArborError::InvalidData {
            context: CTX_IMPORT,
            reason: format!("invalid unsigned integer '{s}' in XGBoost field '{key}'"),
        })?;
    Ok(Some(parsed))
}

fn parse_xgboost_objective(name: &str) -> Result<(PostTransform, BaseScoreLink)> {
    match name {
        "reg:squarederror"
        | "reg:absoluteerror"
        | "reg:pseudohubererror"
        | "reg:quantileerror"
        | "binary:logitraw"
        | "rank:ndcg"
        | "rank:pairwise"
        | "rank:map" => Ok((PostTransform::Identity, BaseScoreLink::Identity)),
        "binary:logistic" | "reg:logistic" => Ok((PostTransform::Sigmoid, BaseScoreLink::Logistic)),
        "count:poisson" | "reg:tweedie" | "reg:gamma" | "survival:cox" => {
            Ok((PostTransform::Exp, BaseScoreLink::Log))
        }
        "multi:softprob" => Ok((PostTransform::Softmax, BaseScoreLink::Identity)),
        other => Err(ArborError::InvalidData {
            context: CTX_IMPORT,
            reason: format!("unsupported XGBoost objective '{other}'"),
        }),
    }
}

fn to_finite_f32(v: f64, field: &str) -> Result<f32> {
    let f = v as f32;
    if !f.is_finite() {
        return Err(ArborError::InvalidData {
            context: CTX_IMPORT,
            reason: format!("XGBoost field '{field}' value {v} is not representable as finite f32"),
        });
    }
    Ok(f)
}

fn parse_base_score_param_array(
    raw: &str,
    num_outputs: usize,
    link: BaseScoreLink,
) -> Result<Vec<f64>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(ArborError::InvalidData {
            context: CTX_IMPORT,
            reason: "XGBoost base_score string is empty".to_string(),
        });
    }
    // Support ParamArray parenthesis syntax `(0.5)` matching XGBoost `param_array.cc`.
    let normalized = if trimmed.starts_with('(') && trimmed.ends_with(')') {
        format!("[{}]", &trimmed[1..trimmed.len() - 1])
    } else {
        trimmed.to_string()
    };

    let parsed = parse_json(&normalized).map_err(|_| ArborError::InvalidData {
        context: CTX_IMPORT,
        reason: format!("invalid XGBoost base_score ParamArray '{raw}'"),
    })?;

    let mut raw_probs: Vec<f32> = match parsed {
        JsonValue::Number(n) => vec![to_finite_f32(n.as_f64(), "base_score")?],
        JsonValue::Array(items) => {
            if items.is_empty() {
                return Err(ArborError::InvalidData {
                    context: CTX_IMPORT,
                    reason: "XGBoost base_score array must be non-empty".to_string(),
                });
            }
            let mut out = Vec::with_capacity(items.len());
            for item in &items {
                let v = item.as_f64().ok_or_else(|| ArborError::InvalidData {
                    context: CTX_IMPORT,
                    reason: "XGBoost base_score array entries must be numbers".to_string(),
                })?;
                out.push(to_finite_f32(v, "base_score")?);
            }
            out
        }
        _ => {
            return Err(ArborError::InvalidData {
                context: CTX_IMPORT,
                reason: format!("XGBoost base_score must be a number or array, got '{raw}'"),
            });
        }
    };

    if raw_probs.len() == 1 && num_outputs > 1 {
        raw_probs = vec![raw_probs[0]; num_outputs];
    }
    if raw_probs.len() != num_outputs {
        return Err(ArborError::ShapeMismatch {
            context: "XGBoost::base_score",
            expected: num_outputs,
            actual: raw_probs.len(),
        });
    }

    let mut margins = Vec::with_capacity(num_outputs);
    for (idx, p) in raw_probs.into_iter().enumerate() {
        let margin = match link {
            BaseScoreLink::Identity => canonicalize_f64(f64::from(p)),
            BaseScoreLink::Logistic => {
                if !(p > 0.0 && p < 1.0) {
                    return Err(ArborError::InvalidData {
                        context: CTX_IMPORT,
                        reason: format!(
                            "XGBoost logistic base_score[{idx}]={p} must lie strictly in (0, 1)"
                        ),
                    });
                }
                let m = -((1.0_f32 / p - 1.0_f32).ln());
                if !m.is_finite() {
                    return Err(ArborError::InvalidData {
                        context: CTX_IMPORT,
                        reason: format!(
                            "XGBoost logistic ProbToMargin({p}) produced non-finite margin"
                        ),
                    });
                }
                canonicalize_f64(f64::from(m))
            }
            BaseScoreLink::Log => {
                if !p.is_finite() || p <= 0.0 {
                    return Err(ArborError::InvalidData {
                        context: CTX_IMPORT,
                        reason: format!("XGBoost log-link base_score[{idx}]={p} must be > 0"),
                    });
                }
                let m = p.ln();
                if !m.is_finite() {
                    return Err(ArborError::InvalidData {
                        context: CTX_IMPORT,
                        reason: format!(
                            "XGBoost log-link ProbToMargin({p}) produced non-finite margin"
                        ),
                    });
                }
                canonicalize_f64(f64::from(m))
            }
        };
        margins.push(margin);
    }
    Ok(margins)
}

fn validate_empty_cats_container(model_obj: &JsonValue) -> Result<()> {
    let Some(cats_val) = model_obj.get("cats") else {
        return Ok(());
    };
    if cats_val.is_null() {
        return Ok(());
    }
    if cats_val.as_object().is_none() {
        return Err(ArborError::InvalidData {
            context: CTX_IMPORT,
            reason: "XGBoost model.cats must be an object".to_string(),
        });
    }
    if let Some(seg_val) = cats_val.get("feature_segments") {
        let segs = seg_val.as_array().ok_or_else(|| ArborError::InvalidData {
            context: CTX_IMPORT,
            reason: "XGBoost cats.feature_segments must be an array".to_string(),
        })?;
        for entry in segs {
            let v = entry.as_i64().ok_or_else(|| ArborError::InvalidData {
                context: CTX_IMPORT,
                reason: "XGBoost cats.feature_segments entries must be integers".to_string(),
            })?;
            if v > 0 {
                return Err(ArborError::InvalidData {
                    context: CTX_IMPORT,
                    reason: format!(
                        "XGBoost DataFrame dictionary CatContainer (n_total_cats={v} > 0) is unsupported"
                    ),
                });
            }
        }
    }
    if let Some(sorted_val) = cats_val.get("sorted_idx") {
        let sorted = sorted_val
            .as_array()
            .ok_or_else(|| ArborError::InvalidData {
                context: CTX_IMPORT,
                reason: "XGBoost cats.sorted_idx must be an array".to_string(),
            })?;
        if !sorted.is_empty() {
            return Err(ArborError::InvalidData {
                context: CTX_IMPORT,
                reason: "XGBoost non-empty DataFrame CatContainer (sorted_idx) is unsupported"
                    .to_string(),
            });
        }
    }
    if let Some(enc_val) = cats_val.get("enc") {
        let enc = enc_val.as_array().ok_or_else(|| ArborError::InvalidData {
            context: CTX_IMPORT,
            reason: "XGBoost cats.enc must be an array".to_string(),
        })?;
        for col in enc {
            let has_values = col
                .get("values")
                .and_then(JsonValue::as_array)
                .is_some_and(|a| !a.is_empty());
            let has_utf8 = col
                .get("utf8_bytes")
                .and_then(JsonValue::as_array)
                .is_some_and(|a| !a.is_empty());
            let has_offsets = col
                .get("offsets")
                .and_then(JsonValue::as_array)
                .is_some_and(|a| a.iter().any(|x| x.as_i64().unwrap_or(0) > 0));
            if has_values || has_utf8 || has_offsets {
                return Err(ArborError::InvalidData {
                    context: CTX_IMPORT,
                    reason: "XGBoost non-empty DataFrame CatContainer (enc) is unsupported"
                        .to_string(),
                });
            }
        }
    }
    Ok(())
}

fn parse_i32_array(arr: &[JsonValue], expected_len: usize, field: &str) -> Result<Vec<i32>> {
    if arr.len() != expected_len {
        return Err(ArborError::ShapeMismatch {
            context: CTX_IMPORT,
            expected: expected_len,
            actual: arr.len(),
        });
    }
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let v = item
            .as_number()
            .and_then(JsonNumber::as_i32)
            .ok_or_else(|| ArborError::InvalidData {
                context: CTX_IMPORT,
                reason: format!("XGBoost {field}[{idx}] must be an i32 integer"),
            })?;
        out.push(v);
    }
    Ok(out)
}

fn parse_f32_array(arr: &[JsonValue], expected_len: usize, field: &str) -> Result<Vec<f32>> {
    if arr.len() != expected_len {
        return Err(ArborError::ShapeMismatch {
            context: CTX_IMPORT,
            expected: expected_len,
            actual: arr.len(),
        });
    }
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let v = item.as_f64().ok_or_else(|| ArborError::InvalidData {
            context: CTX_IMPORT,
            reason: format!("XGBoost {field}[{idx}] must be a number"),
        })?;
        out.push(to_finite_f32(v, field)?);
    }
    Ok(out)
}

fn parse_default_left_array(arr: &[JsonValue], expected_len: usize) -> Result<Vec<bool>> {
    if arr.len() != expected_len {
        return Err(ArborError::ShapeMismatch {
            context: CTX_IMPORT,
            expected: expected_len,
            actual: arr.len(),
        });
    }
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let b = match item {
            JsonValue::Bool(b) => *b,
            JsonValue::Number(JsonNumber::Int(0)) => false,
            JsonValue::Number(JsonNumber::Int(1)) => true,
            _ => {
                return Err(ArborError::InvalidData {
                    context: CTX_IMPORT,
                    reason: format!("XGBoost default_left[{idx}] must be 0, 1, false, or true"),
                });
            }
        };
        out.push(b);
    }
    Ok(out)
}

fn build_flat_tree_from_xgb(
    tree_obj: &JsonValue,
    tree_idx: usize,
    n_features: usize,
    weight_drop: f32,
) -> Result<FlatTree> {
    if tree_obj.as_object().is_none() {
        return Err(ArborError::InvalidData {
            context: CTX_IMPORT,
            reason: format!("XGBoost trees[{tree_idx}] must be an object"),
        });
    }

    let tree_param = req_obj(tree_obj, "tree_param")?;
    let num_nodes = parse_str_usize(tree_param, "num_nodes")?;
    let num_deleted = parse_opt_str_usize(tree_param, "num_deleted")?.unwrap_or(0);
    let size_leaf_vector = parse_opt_str_usize(tree_param, "size_leaf_vector")?.unwrap_or(1);
    if size_leaf_vector > 1 {
        return Err(ArborError::InvalidData {
            context: CTX_IMPORT,
            reason: format!(
                "XGBoost trees[{tree_idx}] vector-leaf MultiTargetTree (size_leaf_vector={size_leaf_vector}) is unsupported"
            ),
        });
    }
    if let Some(tf) = parse_opt_str_usize(tree_param, "num_feature")?
        && tf != n_features
    {
        return Err(ArborError::ShapeMismatch {
            context: "XGBoost::tree_param.num_feature",
            expected: n_features,
            actual: tf,
        });
    }
    if num_nodes == 0 || num_deleted >= num_nodes {
        return Err(ArborError::InvalidData {
            context: CTX_IMPORT,
            reason: format!(
                "XGBoost trees[{tree_idx}] invalid node counts: num_nodes={num_nodes}, num_deleted={num_deleted}"
            ),
        });
    }

    let left_children = parse_i32_array(
        req_arr(tree_obj, "left_children")?,
        num_nodes,
        "left_children",
    )?;
    let right_children = parse_i32_array(
        req_arr(tree_obj, "right_children")?,
        num_nodes,
        "right_children",
    )?;
    let _parents = parse_i32_array(req_arr(tree_obj, "parents")?, num_nodes, "parents")?;
    let split_indices = parse_i32_array(
        req_arr(tree_obj, "split_indices")?,
        num_nodes,
        "split_indices",
    )?;
    let split_conditions = parse_f32_array(
        req_arr(tree_obj, "split_conditions")?,
        num_nodes,
        "split_conditions",
    )?;
    let default_left = parse_default_left_array(req_arr(tree_obj, "default_left")?, num_nodes)?;
    let _base_weights = parse_f32_array(
        req_arr(tree_obj, "base_weights")?,
        num_nodes,
        "base_weights",
    )?;
    let _sum_hessian =
        parse_f32_array(req_arr(tree_obj, "sum_hessian")?, num_nodes, "sum_hessian")?;
    let _loss_changes = parse_f32_array(
        req_arr(tree_obj, "loss_changes")?,
        num_nodes,
        "loss_changes",
    )?;

    // Optional categorical split tables (`split_type` present in XGBoost >= 1.6).
    let (split_types, cat_slice_by_node, categories) = if let Some(st_val) =
        tree_obj.get("split_type")
    {
        let st_arr = st_val.as_array().ok_or_else(|| ArborError::InvalidData {
            context: CTX_IMPORT,
            reason: format!("XGBoost trees[{tree_idx}].split_type must be an array"),
        })?;
        if st_arr.len() != num_nodes {
            return Err(ArborError::ShapeMismatch {
                context: "XGBoost::split_type",
                expected: num_nodes,
                actual: st_arr.len(),
            });
        }
        let mut st = Vec::with_capacity(num_nodes);
        for (idx, item) in st_arr.iter().enumerate() {
            let tag = item
                .as_number()
                .and_then(JsonNumber::as_u8)
                .ok_or_else(|| ArborError::InvalidData {
                    context: CTX_IMPORT,
                    reason: format!("XGBoost trees[{tree_idx}].split_type[{idx}] must be 0 or 1"),
                })?;
            if tag > 1 {
                return Err(ArborError::InvalidData {
                    context: CTX_IMPORT,
                    reason: format!(
                        "XGBoost trees[{tree_idx}].split_type[{idx}] has unsupported tag {tag}"
                    ),
                });
            }
            st.push(tag);
        }

        let cat_nodes_arr = req_arr(tree_obj, "categories_nodes")?;
        let cat_segs_arr = req_arr(tree_obj, "categories_segments")?;
        let cat_sizes_arr = req_arr(tree_obj, "categories_sizes")?;
        let cats_arr = req_arr(tree_obj, "categories")?;

        if cat_nodes_arr.len() != cat_segs_arr.len() || cat_nodes_arr.len() != cat_sizes_arr.len() {
            return Err(ArborError::InvalidData {
                context: CTX_IMPORT,
                reason: format!(
                    "XGBoost trees[{tree_idx}] categorical table length mismatch: nodes={}, segments={}, sizes={}",
                    cat_nodes_arr.len(),
                    cat_segs_arr.len(),
                    cat_sizes_arr.len()
                ),
            });
        }

        let mut cats_u32 = Vec::with_capacity(cats_arr.len());
        for (idx, item) in cats_arr.iter().enumerate() {
            let c_i32 = item
                .as_number()
                .and_then(JsonNumber::as_i32)
                .ok_or_else(|| ArborError::InvalidData {
                    context: CTX_IMPORT,
                    reason: format!("XGBoost trees[{tree_idx}].categories[{idx}] must be i32"),
                })?;
            if c_i32 < 0 {
                return Err(ArborError::InvalidData {
                    context: CTX_IMPORT,
                    reason: format!(
                        "XGBoost trees[{tree_idx}].categories[{idx}] must be >= 0, got {c_i32}"
                    ),
                });
            }
            cats_u32.push(c_i32 as u32);
        }

        let mut by_node: Vec<Option<(usize, usize)>> = vec![None; num_nodes];
        for k in 0..cat_nodes_arr.len() {
            let nid = cat_nodes_arr[k]
                .as_number()
                .and_then(JsonNumber::as_usize)
                .ok_or_else(|| ArborError::InvalidData {
                    context: CTX_IMPORT,
                    reason: format!("XGBoost trees[{tree_idx}].categories_nodes[{k}] invalid"),
                })?;
            if nid >= num_nodes {
                return Err(ArborError::InvalidData {
                    context: CTX_IMPORT,
                    reason: format!(
                        "XGBoost trees[{tree_idx}].categories_nodes[{k}]={nid} out of bounds for num_nodes={num_nodes}"
                    ),
                });
            }
            if by_node[nid].is_some() {
                return Err(ArborError::InvalidData {
                    context: CTX_IMPORT,
                    reason: format!(
                        "XGBoost trees[{tree_idx}] duplicate categories_nodes entry for node {nid}"
                    ),
                });
            }
            let seg = cat_segs_arr[k]
                .as_number()
                .and_then(JsonNumber::as_usize)
                .ok_or_else(|| ArborError::InvalidData {
                    context: CTX_IMPORT,
                    reason: format!("XGBoost trees[{tree_idx}].categories_segments[{k}] invalid"),
                })?;
            let size = cat_sizes_arr[k]
                .as_number()
                .and_then(JsonNumber::as_usize)
                .ok_or_else(|| ArborError::InvalidData {
                    context: CTX_IMPORT,
                    reason: format!("XGBoost trees[{tree_idx}].categories_sizes[{k}] invalid"),
                })?;
            let end = seg
                .checked_add(size)
                .ok_or_else(|| ArborError::InvalidData {
                    context: CTX_IMPORT,
                    reason: format!("XGBoost trees[{tree_idx}] category segment overflow at {k}"),
                })?;
            if end > cats_u32.len() {
                return Err(ArborError::InvalidData {
                    context: CTX_IMPORT,
                    reason: format!(
                        "XGBoost trees[{tree_idx}] category slice {seg}..{end} exceeds categories.len() ({})",
                        cats_u32.len()
                    ),
                });
            }
            by_node[nid] = Some((seg, size));
        }
        (Some(st), by_node, cats_u32)
    } else {
        (None, Vec::new(), Vec::new())
    };

    // Root-0 BFS topological compaction skipping pruned (`num_deleted`) slots.
    let expected_live = num_nodes - num_deleted;
    let mut visited = vec![false; num_nodes];
    let mut order: Vec<usize> = Vec::with_capacity(expected_live);
    let mut depths: Vec<u32> = Vec::with_capacity(expected_live);
    let mut flat_left: Vec<u32> = Vec::with_capacity(expected_live);
    let mut flat_right: Vec<u32> = Vec::with_capacity(expected_live);

    visited[0] = true;
    order.push(0);
    depths.push(0);
    flat_left.push(LEAF_NODE_INDEX);
    flat_right.push(LEAF_NODE_INDEX);

    let mut head = 0usize;
    while head < order.len() {
        let u = order[head];
        let lc = left_children[u];
        let rc = right_children[u];
        if lc == -1 && rc == -1 {
            // Terminal leaf.
        } else if lc >= 0 && rc >= 0 {
            let lc_u = lc as usize;
            let rc_u = rc as usize;
            if lc_u >= num_nodes || rc_u >= num_nodes || lc_u == rc_u {
                return Err(ArborError::InvalidData {
                    context: CTX_IMPORT,
                    reason: format!(
                        "XGBoost trees[{tree_idx}] node {u} invalid children ({lc}, {rc}) for num_nodes={num_nodes}"
                    ),
                });
            }
            if visited[lc_u] || visited[rc_u] {
                return Err(ArborError::InvalidData {
                    context: CTX_IMPORT,
                    reason: format!(
                        "XGBoost trees[{tree_idx}] cycle or shared child at node {u} ({lc}, {rc})"
                    ),
                });
            }
            let child_depth =
                depths[head]
                    .checked_add(1)
                    .ok_or_else(|| ArborError::InvalidData {
                        context: CTX_IMPORT,
                        reason: format!("XGBoost trees[{tree_idx}] depth overflow"),
                    })?;

            visited[lc_u] = true;
            let lc_flat = u32::try_from(order.len()).map_err(|_| ArborError::InvalidData {
                context: CTX_IMPORT,
                reason: format!("XGBoost trees[{tree_idx}] node count exceeds u32::MAX"),
            })?;
            flat_left[head] = lc_flat;
            order.push(lc_u);
            depths.push(child_depth);
            flat_left.push(LEAF_NODE_INDEX);
            flat_right.push(LEAF_NODE_INDEX);

            visited[rc_u] = true;
            let rc_flat = u32::try_from(order.len()).map_err(|_| ArborError::InvalidData {
                context: CTX_IMPORT,
                reason: format!("XGBoost trees[{tree_idx}] node count exceeds u32::MAX"),
            })?;
            flat_right[head] = rc_flat;
            order.push(rc_u);
            depths.push(child_depth);
            flat_left.push(LEAF_NODE_INDEX);
            flat_right.push(LEAF_NODE_INDEX);
        } else {
            return Err(ArborError::InvalidData {
                context: CTX_IMPORT,
                reason: format!(
                    "XGBoost trees[{tree_idx}] node {u} has inconsistent children ({lc}, {rc})"
                ),
            });
        }
        head += 1;
    }

    if order.len() != expected_live || order.len().is_multiple_of(2) {
        return Err(ArborError::InvalidData {
            context: CTX_IMPORT,
            reason: format!(
                "XGBoost trees[{tree_idx}] live node count mismatch: BFS reached {}, expected num_nodes - num_deleted = {expected_live}",
                order.len()
            ),
        });
    }

    let mut nodes = Vec::with_capacity(order.len());
    let mut cat_bitsets: Vec<u64> = Vec::new();
    let mut next_leaf_id = 0u32;

    for (flat_idx, &u) in order.iter().enumerate() {
        let depth_u8 = depths[flat_idx].min(u32::from(u8::MAX)) as u8;
        if left_children[u] == -1 {
            // M6-Trap-XGB-01: shrunk leaf value lives in `split_conditions[u]`, NOT `base_weights[u]`.
            let leaf_val =
                canonicalize_f64(f64::from(split_conditions[u]) * f64::from(weight_drop));
            if !leaf_val.is_finite() {
                return Err(ArborError::InvalidFloat {
                    context: "XGBoost::leaf_value",
                    index: u,
                    value: leaf_val,
                });
            }
            nodes.push(TreeNode::leaf(leaf_val, next_leaf_id, depth_u8));
            next_leaf_id += 1;
        } else {
            let feat_i32 = split_indices[u];
            if feat_i32 < 0 || (feat_i32 as usize) >= n_features {
                return Err(ArborError::InvalidData {
                    context: CTX_IMPORT,
                    reason: format!(
                        "XGBoost trees[{tree_idx}] node {u} split_indices={feat_i32} out of bounds for n_features={n_features}"
                    ),
                });
            }
            let feat = feat_i32 as u32;
            let dft_left = default_left[u];
            let lc = flat_left[flat_idx];
            let rc = flat_right[flat_idx];
            let is_cat = split_types.as_ref().is_some_and(|st| st[u] == 1);

            if is_cat {
                let (seg, size) = cat_slice_by_node[u].ok_or_else(|| ArborError::InvalidData {
                    context: CTX_IMPORT,
                    reason: format!(
                        "XGBoost trees[{tree_idx}] categorical node {u} missing from categories_nodes"
                    ),
                })?;
                if size == 0 {
                    return Err(ArborError::InvalidData {
                        context: CTX_IMPORT,
                        reason: format!(
                            "XGBoost trees[{tree_idx}] categorical node {u} has empty category list"
                        ),
                    });
                }
                let node_cats = &categories[seg..seg + size];
                let mut max_cat = 0u32;
                for &c in node_cats {
                    if c > max_cat {
                        max_cat = c;
                    }
                }
                let n_words = ((max_cat as usize) >> 6) + 1;
                let words_u16 = u16::try_from(n_words).map_err(|_| ArborError::InvalidData {
                    context: CTX_IMPORT,
                    reason: format!(
                        "XGBoost trees[{tree_idx}] categorical node {u} max_cat={max_cat} exceeds bitset word capacity"
                    ),
                })?;
                let offset =
                    u32::try_from(cat_bitsets.len()).map_err(|_| ArborError::InvalidData {
                        context: CTX_IMPORT,
                        reason: format!("XGBoost trees[{tree_idx}] cat_bitsets offset overflow"),
                    })?;
                let start = cat_bitsets.len();
                cat_bitsets.resize(start + n_words, 0u64);
                for &c in node_cats {
                    cat_bitsets[start + ((c >> 6) as usize)] |= 1u64 << (c & 63);
                }
                // M6-Trap-XGB-02: XGBoost `categories` stores the RIGHT-going set with
                // `NaN -> default_left` and non-NaN out-of-set integers -> left.
                nodes.push(TreeNode::categorical_split_right_bitset(
                    feat, offset, words_u16, lc, rc, dft_left, depth_u8,
                ));
            } else {
                // M6-Trap-XGB-04: XGBoost evaluates strict `fval < split_conditions[u]` in f32.
                let cond_f64 = canonicalize_f64(f64::from(split_conditions[u]));
                nodes.push(TreeNode::numerical_split_with_flags(
                    feat, cond_f64, lc, rc, dft_left, true, false, depth_u8,
                ));
            }
        }
    }

    // Strict honesty: XGBoost does not store integer `sample_count`, so emit `stats = None`
    // rather than fabricating placeholder counts.
    FlatTree::try_new(n_features, &nodes, None, cat_bitsets)
}

fn convert_threshold_to_xgb_f32(
    node: &TreeNode,
    tree_idx: usize,
    node_idx: usize,
) -> Result<(f32, bool)> {
    let tau = node.threshold();
    let max_f32_as_f64 = f64::from(f32::MAX);

    // Pure `{all finite} vs {NaN}` isolation split (`threshold == +inf`):
    // In IEEE-754 `f32`, NO finite value satisfies `x < -f32::MAX` (`-f32::MAX` is the
    // minimum finite `f32`), so swapping `(left, right)`, inverting `default_left`, and
    // emitting `split_condition = -f32::MAX` preserves routing bit-for-bit across all
    // `4,278,190,078` finite `f32` values and `NaN` without emitting non-JSON `Infinity`.
    if tau.is_infinite() && tau.is_sign_positive() {
        if node.is_zero_as_missing() && !node.default_left() {
            return Err(ArborError::InvalidData {
                context: CTX_EXPORT,
                reason: format!(
                    "tree {tree_idx} node {node_idx} uses FLAG_ZERO_AS_MISSING with threshold +inf and default_left=false, which is unsupported by XGBoost JSON"
                ),
            });
        }
        return Ok((-f32::MAX, true));
    }

    let cond_f32 = if node.is_strict_lt() {
        if tau > max_f32_as_f64 {
            return Err(ArborError::InvalidData {
                context: CTX_EXPORT,
                reason: format!(
                    "tree {tree_idx} node {node_idx} strict '<' threshold {tau} exceeds f32::MAX"
                ),
            });
        }
        if tau <= -max_f32_as_f64 {
            -f32::MAX
        } else {
            let t32 = tau as f32;
            if f64::from(t32) < tau {
                t32.next_up()
            } else {
                t32
            }
        }
    } else {
        // M6-Trap-XGB-04: convert `val <= tau` (f64) to exact `val < cond_f32` across all finite f32.
        if tau >= max_f32_as_f64 {
            return Err(ArborError::InvalidData {
                context: CTX_EXPORT,
                reason: format!(
                    "tree {tree_idx} node {node_idx} '<=' threshold {tau} >= f32::MAX cannot be represented as finite strict '<' in XGBoost JSON"
                ),
            });
        }
        if tau < -max_f32_as_f64 {
            -f32::MAX
        } else {
            let t32 = tau as f32;
            if f64::from(t32) <= tau {
                t32.next_up()
            } else {
                t32
            }
        }
    };

    if !cond_f32.is_finite() {
        return Err(ArborError::InvalidData {
            context: CTX_EXPORT,
            reason: format!(
                "tree {tree_idx} node {node_idx} converted XGBoost threshold is non-finite"
            ),
        });
    }

    // XGBoost has no zero-as-missing mode; allow export only if the entire |x| <= 1e-35_f32
    // band naturally routes identically to `default_left` under `x < cond_f32`.
    if node.is_zero_as_missing() {
        let k_zero = 1e-35_f32;
        let zero_band_matches = if node.default_left() {
            cond_f32 > k_zero
        } else {
            cond_f32 <= -k_zero
        };
        if !zero_band_matches {
            return Err(ArborError::InvalidData {
                context: CTX_EXPORT,
                reason: format!(
                    "tree {tree_idx} node {node_idx} uses FLAG_ZERO_AS_MISSING around threshold {tau}, which is unsupported by XGBoost JSON"
                ),
            });
        }
    }

    Ok((if cond_f32 == 0.0 { 0.0_f32 } else { cond_f32 }, false))
}

fn extract_bitset_categories(words: &[u64], complement: bool) -> Vec<i32> {
    let mut cats = Vec::new();
    for (w_idx, &w) in words.iter().enumerate() {
        let mut bits = if complement { !w } else { w };
        while bits != 0 {
            let tz = bits.trailing_zeros();
            let cat = (w_idx as u32) * 64 + tz;
            cats.push(cat as i32);
            bits &= bits - 1;
        }
    }
    cats
}

fn write_i32_json_array(out: &mut String, vals: &[i32]) {
    out.push('[');
    for (idx, &v) in vals.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let _ = write!(out, "{v}");
    }
    out.push(']');
}

fn write_u8_json_array(out: &mut String, vals: &[u8]) {
    out.push('[');
    for (idx, &v) in vals.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let _ = write!(out, "{v}");
    }
    out.push(']');
}

fn write_usize_json_array(out: &mut String, vals: &[usize]) {
    out.push('[');
    for (idx, &v) in vals.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let _ = write!(out, "{v}");
    }
    out.push(']');
}

fn write_f32_json_array(out: &mut String, vals: &[f32]) -> Result<()> {
    out.push('[');
    for (idx, &v) in vals.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let start = out.len();
        write_json_f32(out, v, CTX_EXPORT)?;
        // XGBoost v3.5.0's strict `JsonReader` distinguishes `JsonInteger` from `JsonNumber`
        // and rejects integer-formatted tokens inside float arrays (`base_weights`,
        // `loss_changes`, `split_conditions`, `sum_hessian`) with
        // `Invalid cast, from Integer to Number`. Always emit a fractional/exponent marker.
        if !out[start..].contains(['.', 'e', 'E']) {
            out.push_str(".0");
        }
    }
    out.push(']');
    Ok(())
}

fn write_xgb_tree_json(out: &mut String, tree_idx: usize, tree: &FlatTree) -> Result<()> {
    let nodes = tree.nodes();
    let stats = tree.stats();
    let bitsets = tree.cat_bitsets();
    let n_nodes = nodes.len();

    let mut left_children = vec![-1i32; n_nodes];
    let mut right_children = vec![-1i32; n_nodes];
    let mut parents = vec![i32::MAX; n_nodes];
    let mut split_indices = vec![0i32; n_nodes];
    let mut split_conditions = vec![0.0_f32; n_nodes];
    let mut default_left = vec![0u8; n_nodes];
    let mut base_weights = vec![0.0_f32; n_nodes];
    let mut sum_hessian = vec![0.0_f32; n_nodes];
    let mut loss_changes = vec![0.0_f32; n_nodes];
    let mut split_type = vec![0u8; n_nodes];
    let mut categories_nodes: Vec<i32> = Vec::new();
    let mut categories_segments: Vec<usize> = Vec::new();
    let mut categories_sizes: Vec<usize> = Vec::new();
    let mut categories: Vec<i32> = Vec::new();

    for (idx, node) in nodes.iter().enumerate() {
        if node.is_leaf() {
            let lv = node.leaf_value() as f32;
            if !lv.is_finite() {
                return Err(ArborError::InvalidFloat {
                    context: CTX_EXPORT,
                    index: idx,
                    value: node.leaf_value(),
                });
            }
            let lv_clean = if lv == 0.0 { 0.0_f32 } else { lv };
            split_conditions[idx] = lv_clean;
            if let Some(st) = stats {
                let bw = st[idx].base_value as f32;
                let sh = st[idx].sum_hess as f32;
                base_weights[idx] = if bw.is_finite() { bw } else { lv_clean };
                sum_hessian[idx] = if sh.is_finite() { sh } else { 0.0 };
            } else {
                base_weights[idx] = lv_clean;
            }
        } else {
            let lc = node.left_child as usize;
            let rc = node.right_child() as usize;
            parents[lc] = idx as i32;
            parents[rc] = idx as i32;
            split_indices[idx] = node.feature as i32;

            if let Some(st) = stats {
                let bw = st[idx].base_value as f32;
                let sh = st[idx].sum_hess as f32;
                let lg = st[idx].split_gain as f32;
                base_weights[idx] = if bw.is_finite() { bw } else { 0.0 };
                sum_hessian[idx] = if sh.is_finite() { sh } else { 0.0 };
                loss_changes[idx] = if lg.is_finite() { lg } else { 0.0 };
            }

            if node.is_categorical() {
                split_type[idx] = 1;
                let off = node.cat_bitset_offset as usize;
                let len = usize::from(node.cat_bitset_words);
                let words = &bitsets[off..off + len];

                // M6-Trap-XGB-02 export transform:
                // - right_bitset                    => (lc, rc, dft_left, R)
                // - !right_bitset && !default_left  => swap (rc, lc, dft_left=1, L)
                // - !right_bitset && default_left   => keep (lc, rc, dft_left=1, !L)
                let (xgb_lc, xgb_rc, xgb_dft_left, right_cats) = if node.is_cat_right_bitset() {
                    (
                        lc as i32,
                        rc as i32,
                        u8::from(node.default_left()),
                        extract_bitset_categories(words, false),
                    )
                } else if !node.default_left() {
                    (
                        rc as i32,
                        lc as i32,
                        1u8,
                        extract_bitset_categories(words, false),
                    )
                } else {
                    (
                        lc as i32,
                        rc as i32,
                        1u8,
                        extract_bitset_categories(words, true),
                    )
                };

                if right_cats.is_empty() {
                    return Err(ArborError::InvalidData {
                        context: CTX_EXPORT,
                        reason: format!(
                            "tree {tree_idx} categorical node {idx} has degenerate empty right-category set unsupported by XGBoost JSON"
                        ),
                    });
                }

                let seg = categories.len();
                let sz = right_cats.len();
                categories.extend_from_slice(&right_cats);
                categories_nodes.push(idx as i32);
                categories_segments.push(seg);
                categories_sizes.push(sz);

                left_children[idx] = xgb_lc;
                right_children[idx] = xgb_rc;
                default_left[idx] = xgb_dft_left;
                split_conditions[idx] = 0.0_f32;
            } else {
                let (cond_f32, swap_children) = convert_threshold_to_xgb_f32(node, tree_idx, idx)?;
                if swap_children {
                    left_children[idx] = rc as i32;
                    right_children[idx] = lc as i32;
                    default_left[idx] = u8::from(!node.default_left());
                } else {
                    left_children[idx] = lc as i32;
                    right_children[idx] = rc as i32;
                    default_left[idx] = u8::from(node.default_left());
                }
                split_conditions[idx] = cond_f32;
            }
        }
    }

    out.push_str("{\"base_weights\":");
    write_f32_json_array(out, &base_weights)?;
    out.push_str(",\"categories\":");
    write_i32_json_array(out, &categories);
    out.push_str(",\"categories_nodes\":");
    write_i32_json_array(out, &categories_nodes);
    out.push_str(",\"categories_segments\":");
    write_usize_json_array(out, &categories_segments);
    out.push_str(",\"categories_sizes\":");
    write_usize_json_array(out, &categories_sizes);
    out.push_str(",\"default_left\":");
    write_u8_json_array(out, &default_left);
    let _ = write!(out, ",\"id\":{tree_idx},\"left_children\":");
    write_i32_json_array(out, &left_children);
    out.push_str(",\"loss_changes\":");
    write_f32_json_array(out, &loss_changes)?;
    out.push_str(",\"parents\":");
    write_i32_json_array(out, &parents);
    out.push_str(",\"right_children\":");
    write_i32_json_array(out, &right_children);
    out.push_str(",\"split_conditions\":");
    write_f32_json_array(out, &split_conditions)?;
    out.push_str(",\"split_indices\":");
    write_i32_json_array(out, &split_indices);
    out.push_str(",\"split_type\":");
    write_u8_json_array(out, &split_type);
    out.push_str(",\"sum_hessian\":");
    write_f32_json_array(out, &sum_hessian)?;
    let _ = write!(
        out,
        ",\"tree_param\":{{\"num_deleted\":\"0\",\"num_feature\":\"{}\",\"num_nodes\":\"{n_nodes}\",\"size_leaf_vector\":\"1\"}}}}",
        tree.n_features()
    );
    Ok(())
}

impl TreeEnsemble {
    /// Parses and validates a [`TreeEnsemble`] from an XGBoost `v3.5.0` (and `v1.6+`) JSON model.
    ///
    /// Faithfully handles `split_conditions` leaf values, DART `weight_drop`, `ParamArray`
    /// `base_score` `ProbToMargin` link inversion, strict `<` numerical routing, right-going
    /// categorical bitsets, pruned `num_deleted > 0` BFS compaction, dual-typed `default_left`,
    /// and `num_parallel_tree > 1` permutation, while explicitly rejecting unsupported boosters
    /// (`gblinear`), multi-target/vector-leaf trees, `multi:softmax`, and DataFrame `cats`.
    pub fn from_xgboost_json(json: &str) -> Result<Self> {
        let root = parse_json(json)?;
        if root.as_object().is_none() {
            return Err(ArborError::InvalidData {
                context: CTX_IMPORT,
                reason: "XGBoost JSON root must be an object".to_string(),
            });
        }

        let learner = req_obj(&root, "learner")?;
        let obj_val = req_obj(learner, "objective")?;
        let objective_name = req_str(obj_val, "name")?;
        let (post_transform, base_link) = parse_xgboost_objective(objective_name)?;

        let lmp = req_obj(learner, "learner_model_param")?;
        let n_features = parse_str_usize(lmp, "num_feature")?;
        if n_features == 0 || u32::try_from(n_features).is_err() {
            return Err(ArborError::InvalidData {
                context: CTX_IMPORT,
                reason: format!("XGBoost num_feature must be in 1..=u32::MAX, got {n_features}"),
            });
        }
        let num_class = parse_opt_str_usize(lmp, "num_class")?.unwrap_or(0);
        let num_target = parse_opt_str_usize(lmp, "num_target")?.unwrap_or(1);
        if num_target != 1 {
            return Err(ArborError::InvalidData {
                context: CTX_IMPORT,
                reason: format!(
                    "XGBoost multi-target models (num_target={num_target}) are unsupported"
                ),
            });
        }

        let num_outputs = if post_transform == PostTransform::Softmax {
            if num_class < 3 {
                return Err(ArborError::InvalidData {
                    context: CTX_IMPORT,
                    reason: format!(
                        "XGBoost multi:softprob requires num_class >= 3, got {num_class}"
                    ),
                });
            }
            num_class
        } else {
            if num_class > 1 {
                return Err(ArborError::InvalidData {
                    context: CTX_IMPORT,
                    reason: format!(
                        "XGBoost objective '{objective_name}' incompatible with num_class={num_class}"
                    ),
                });
            }
            1
        };

        let base_score_str = req_str(lmp, "base_score")?;
        let base_scores = parse_base_score_param_array(base_score_str, num_outputs, base_link)?;

        let gb = req_obj(learner, "gradient_booster")?;
        let booster_name = req_str(gb, "name")?;
        let model_obj = match booster_name {
            "gbtree" => req_obj(gb, "model")?,
            "dart" => {
                if let Some(inner_gbtree) = gb.get("gbtree") {
                    req_obj(inner_gbtree, "model")?
                } else {
                    req_obj(gb, "model")?
                }
            }
            other => {
                return Err(ArborError::InvalidData {
                    context: CTX_IMPORT,
                    reason: format!(
                        "unsupported XGBoost gradient_booster '{other}' (only 'gbtree' and 'dart' are supported)"
                    ),
                });
            }
        };

        validate_empty_cats_container(model_obj)?;

        let gmp = req_obj(model_obj, "gbtree_model_param")?;
        let num_trees = parse_str_usize(gmp, "num_trees")?;
        let num_parallel_tree = parse_opt_str_usize(gmp, "num_parallel_tree")?.unwrap_or(1);
        if num_parallel_tree == 0 {
            return Err(ArborError::InvalidData {
                context: CTX_IMPORT,
                reason: "XGBoost num_parallel_tree must be >= 1, got 0".to_string(),
            });
        }

        // Optional DART `weight_drop` array (may live on `model_obj` in v3.x or `gb` in v1.x/v2.x).
        let weight_drop_val = model_obj
            .get("weight_drop")
            .or_else(|| gb.get("weight_drop"));
        let weight_drop: Vec<f32> = if let Some(wd) = weight_drop_val.filter(|v| !v.is_null()) {
            let arr = wd.as_array().ok_or_else(|| ArborError::InvalidData {
                context: CTX_IMPORT,
                reason: "XGBoost weight_drop must be an array".to_string(),
            })?;
            if arr.is_empty() {
                Vec::new()
            } else {
                parse_f32_array(arr, num_trees, "weight_drop")?
            }
        } else {
            Vec::new()
        };

        let trees_json = req_arr(model_obj, "trees")?;
        if trees_json.len() != num_trees {
            return Err(ArborError::ShapeMismatch {
                context: "XGBoost::trees",
                expected: num_trees,
                actual: trees_json.len(),
            });
        }
        let tree_info_json = req_arr(model_obj, "tree_info")?;
        if tree_info_json.len() != num_trees {
            return Err(ArborError::ShapeMismatch {
                context: "XGBoost::tree_info",
                expected: num_trees,
                actual: tree_info_json.len(),
            });
        }

        let mut tree_info = Vec::with_capacity(num_trees);
        for (idx, item) in tree_info_json.iter().enumerate() {
            let group = item
                .as_number()
                .and_then(JsonNumber::as_usize)
                .ok_or_else(|| ArborError::InvalidData {
                    context: CTX_IMPORT,
                    reason: format!("XGBoost tree_info[{idx}] must be a non-negative integer"),
                })?;
            if group >= num_outputs {
                return Err(ArborError::InvalidData {
                    context: CTX_IMPORT,
                    reason: format!(
                        "XGBoost tree_info[{idx}]={group} out of bounds for num_outputs={num_outputs}"
                    ),
                });
            }
            tree_info.push(group);
        }

        // Order trees into round-robin `t % num_outputs` order, handling `num_parallel_tree > 1`.
        let ordered_indices: Vec<usize> = if num_trees == 0 {
            Vec::new()
        } else if num_parallel_tree == 1 {
            if !num_trees.is_multiple_of(num_outputs) {
                return Err(ArborError::InvalidData {
                    context: CTX_IMPORT,
                    reason: format!(
                        "XGBoost num_trees ({num_trees}) is not a multiple of num_outputs ({num_outputs})"
                    ),
                });
            }
            for (t, &g) in tree_info.iter().enumerate() {
                if g != t % num_outputs {
                    return Err(ArborError::InvalidData {
                        context: CTX_IMPORT,
                        reason: format!(
                            "XGBoost tree_info[{t}]={g} violates round-robin output group {}",
                            t % num_outputs
                        ),
                    });
                }
            }
            (0..num_trees).collect()
        } else {
            let indptr: Vec<usize> = if let Some(ip_val) = model_obj.get("iteration_indptr") {
                let ip_arr = ip_val.as_array().ok_or_else(|| ArborError::InvalidData {
                    context: CTX_IMPORT,
                    reason: "XGBoost iteration_indptr must be an array".to_string(),
                })?;
                let mut out = Vec::with_capacity(ip_arr.len());
                for (i, item) in ip_arr.iter().enumerate() {
                    let v = item
                        .as_number()
                        .and_then(JsonNumber::as_usize)
                        .ok_or_else(|| ArborError::InvalidData {
                            context: CTX_IMPORT,
                            reason: format!("XGBoost iteration_indptr[{i}] invalid"),
                        })?;
                    out.push(v);
                }
                if out.first() != Some(&0)
                    || out.last() != Some(&num_trees)
                    || out.windows(2).any(|w| w[0] > w[1])
                {
                    return Err(ArborError::InvalidData {
                        context: CTX_IMPORT,
                        reason: "XGBoost iteration_indptr is malformed".to_string(),
                    });
                }
                out
            } else {
                let per_iter = num_parallel_tree.checked_mul(num_outputs).ok_or_else(|| {
                    ArborError::InvalidData {
                        context: CTX_IMPORT,
                        reason: "XGBoost num_parallel_tree * num_outputs overflow".to_string(),
                    }
                })?;
                if !num_trees.is_multiple_of(per_iter) {
                    return Err(ArborError::InvalidData {
                        context: CTX_IMPORT,
                        reason: format!(
                            "XGBoost num_trees ({num_trees}) is not a multiple of num_parallel_tree * num_outputs ({per_iter})"
                        ),
                    });
                }
                (0..=num_trees).step_by(per_iter).collect()
            };

            let mut perm = Vec::with_capacity(num_trees);
            for w in indptr.windows(2) {
                let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); num_outputs];
                for t in w[0]..w[1] {
                    buckets[tree_info[t]].push(t);
                }
                let b_len = buckets[0].len();
                if buckets.iter().any(|b| b.len() != b_len) {
                    return Err(ArborError::InvalidData {
                        context: CTX_IMPORT,
                        reason: format!(
                            "XGBoost iteration slice {}..{} has unbalanced output groups",
                            w[0], w[1]
                        ),
                    });
                }
                for p in 0..b_len {
                    for bucket in &buckets {
                        perm.push(bucket[p]);
                    }
                }
            }
            perm
        };

        let mut trees = Vec::with_capacity(ordered_indices.len());
        for orig_idx in ordered_indices {
            let wd = weight_drop.get(orig_idx).copied().unwrap_or(1.0_f32);
            trees.push(build_flat_tree_from_xgb(
                &trees_json[orig_idx],
                orig_idx,
                n_features,
                wd,
            )?);
        }

        TreeEnsemble::try_new(n_features, base_scores, post_transform, trees)
    }

    /// Exports this [`TreeEnsemble`] to XGBoost `v3.5.0` JSON model format (`.json`).
    ///
    /// Applies inverse `MarginToProb` to [`TreeEnsemble::base_scores`], converts `<=` numerical
    /// thresholds to provably exact `f32::next_up()` strict `<` thresholds, applies lossless
    /// child-swap categorical conversions, materializes scalar (`leaf_vector_dim == 1`)
    /// [`crate::tree::ObliviousTree`] ensembles losslessly via
    /// [`crate::tree::ObliviousTree::to_flat_tree`], and writes standard `v3.5.0` schema fields
    /// (`version`, `parents[0] = 2147483647`, `iteration_indptr`, `tree_info`, `feature_types`).
    ///
    /// Fails closed with [`ArborError::InvalidData`] for vector-leaf ensembles
    /// (`leaf_vector_dim > 1`).
    pub fn to_xgboost_json(&self) -> Result<String> {
        if self.leaf_vector_dim() != 1 {
            return Err(ArborError::InvalidData {
                context: CTX_EXPORT,
                reason: format!(
                    "vector-leaf ensemble (leaf_vector_dim={}) is not supported for XGBoost JSON export",
                    self.leaf_vector_dim()
                ),
            });
        }
        let num_outputs = self.num_outputs();
        let (num_class_str, obj_json) = match (num_outputs, self.post_transform()) {
            (1, PostTransform::Identity) => (
                "0".to_string(),
                "{\"name\":\"reg:squarederror\",\"reg_loss_param\":{\"scale_pos_weight\":\"1\"}}"
                    .to_string(),
            ),
            (1, PostTransform::Sigmoid) => (
                "0".to_string(),
                "{\"name\":\"binary:logistic\",\"reg_loss_param\":{\"scale_pos_weight\":\"1\"}}"
                    .to_string(),
            ),
            (1, PostTransform::Exp) => (
                "0".to_string(),
                "{\"name\":\"count:poisson\",\"poisson_regression_param\":{\"max_delta_step\":\"0.7\"}}"
                    .to_string(),
            ),
            (k, PostTransform::Softmax) if k >= 3 => (
                k.to_string(),
                format!(
                    "{{\"name\":\"multi:softprob\",\"softmax_multiclass_param\":{{\"num_class\":\"{k}\"}}}}"
                ),
            ),
            (k, pt) => {
                return Err(ArborError::InvalidData {
                    context: CTX_EXPORT,
                    reason: format!(
                        "unsupported (num_outputs={k}, post_transform={pt:?}) combination for XGBoost JSON export"
                    ),
                });
            }
        };

        if !self.num_trees().is_multiple_of(num_outputs) {
            return Err(ArborError::InvalidData {
                context: CTX_EXPORT,
                reason: format!(
                    "num_trees ({}) must be a multiple of num_outputs ({num_outputs}) for XGBoost export",
                    self.num_trees()
                ),
            });
        }

        // M6-Trap-XGB-03: inverse MarginToProb into ParamArray<float> string `"[v0,...]"`.
        let mut base_score_param = String::from("[");
        for (idx, &margin) in self.base_scores().iter().enumerate() {
            if idx > 0 {
                base_score_param.push(',');
            }
            let prob_f32 = match self.post_transform() {
                PostTransform::Identity | PostTransform::Softmax => {
                    let f = margin as f32;
                    if !f.is_finite() {
                        return Err(ArborError::InvalidData {
                            context: CTX_EXPORT,
                            reason: format!(
                                "base_scores[{idx}]={margin} overflows finite f32 for XGBoost export"
                            ),
                        });
                    }
                    f
                }
                PostTransform::Sigmoid => {
                    let p = sigmoid_f64(margin) as f32;
                    if !(p > 0.0 && p < 1.0) {
                        return Err(ArborError::InvalidData {
                            context: CTX_EXPORT,
                            reason: format!(
                                "sigmoid(base_scores[{idx}]={margin})={p} falls outside open (0, 1) f32 logistic domain"
                            ),
                        });
                    }
                    p
                }
                PostTransform::Exp => {
                    let p = margin.exp() as f32;
                    if !p.is_finite() || p <= 0.0 {
                        return Err(ArborError::InvalidData {
                            context: CTX_EXPORT,
                            reason: format!(
                                "exp(base_scores[{idx}]={margin})={p} falls outside positive finite f32 log-link domain"
                            ),
                        });
                    }
                    p
                }
            };
            let clean = if prob_f32 == 0.0 { 0.0_f32 } else { prob_f32 };
            write_json_f32(&mut base_score_param, clean, CTX_EXPORT)?;
        }
        base_score_param.push(']');

        // Identify categorical features for `learner.feature_types`.
        let n_features = self.n_features();
        let mut is_cat_feature = vec![false; n_features];
        match self.tree_storage() {
            EnsembleTrees::Flat(trees) => {
                for tree in trees {
                    if tree.has_categorical_splits() {
                        for node in tree.nodes() {
                            if !node.is_leaf() && node.is_categorical() {
                                is_cat_feature[node.feature as usize] = true;
                            }
                        }
                    }
                }
            }
            EnsembleTrees::Oblivious(trees) => {
                for tree in trees {
                    if tree.has_categorical_splits() {
                        for split in tree.splits() {
                            if split.is_categorical() {
                                is_cat_feature[split.feature as usize] = true;
                            }
                        }
                    }
                }
            }
        }

        let num_trees = self.num_trees();
        let num_iters = num_trees / num_outputs;
        let mut iteration_indptr = Vec::with_capacity(num_iters + 1);
        for iter in 0..=num_iters {
            iteration_indptr.push(iter * num_outputs);
        }
        let mut tree_info = Vec::with_capacity(num_trees);
        for t in 0..num_trees {
            tree_info.push((t % num_outputs) as i32);
        }

        let mut out = String::new();
        out.push_str("{\"learner\":{\"attributes\":{},\"feature_names\":[],\"feature_types\":[");
        for (f, &is_cat) in is_cat_feature.iter().enumerate() {
            if f > 0 {
                out.push(',');
            }
            out.push_str(if is_cat { "\"c\"" } else { "\"float\"" });
        }
        let _ = write!(
            out,
            "],\"gradient_booster\":{{\"model\":{{\"gbtree_model_param\":{{\"num_parallel_tree\":\"1\",\"num_trees\":\"{num_trees}\"}},\"iteration_indptr\":"
        );
        write_usize_json_array(&mut out, &iteration_indptr);
        out.push_str(",\"tree_info\":");
        write_i32_json_array(&mut out, &tree_info);
        out.push_str(",\"trees\":[");
        match self.tree_storage() {
            EnsembleTrees::Flat(trees) => {
                for (t_idx, tree) in trees.iter().enumerate() {
                    if t_idx > 0 {
                        out.push(',');
                    }
                    write_xgb_tree_json(&mut out, t_idx, tree)?;
                }
            }
            EnsembleTrees::Oblivious(trees) => {
                for (t_idx, otree) in trees.iter().enumerate() {
                    if t_idx > 0 {
                        out.push(',');
                    }
                    let flat = otree.to_flat_tree()?;
                    write_xgb_tree_json(&mut out, t_idx, &flat)?;
                }
            }
        }
        out.push_str("]},\"name\":\"gbtree\"},\"learner_model_param\":{\"base_score\":");
        write_json_str(&mut out, &base_score_param);
        let _ = write!(
            out,
            ",\"boost_from_average\":\"1\",\"num_class\":\"{num_class_str}\",\"num_feature\":\"{n_features}\",\"num_target\":\"1\"}},\"objective\":{obj_json}}},\"version\":[3,5,0]}}"
        );
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::write_f32_json_array;
    use crate::tree::{FlatTree, PostTransform, TreeEnsemble, TreeNode, TreeNodeStat};

    #[test]
    fn xgb_export_emits_float_tokens_for_integer_valued_f32s() {
        let mut s = String::new();
        write_f32_json_array(&mut s, &[0.0_f32, 1.0, -5.0, 320.0, 1.25, 1e-6]).unwrap();
        assert_eq!(s, "[0.0,1.0,-5.0,320.0,1.25,1e-6]");

        // Full tree export with exact integer leaf values, thresholds, gains, and hessians
        let tree = FlatTree::try_new(
            2,
            &[
                TreeNode::numerical_split_with_flags(0, 2.0, 1, 2, false, true, false, 0),
                TreeNode::leaf(0.0, 0, 1),
                TreeNode::leaf(1.0, 1, 1),
            ],
            Some(vec![
                TreeNodeStat {
                    sum_hess: 320.0,
                    base_value: 0.0,
                    split_gain: 4.0,
                    sample_count: 320,
                    parent: u32::MAX,
                },
                TreeNodeStat {
                    sum_hess: 160.0,
                    base_value: 0.0,
                    split_gain: 0.0,
                    sample_count: 160,
                    parent: 0,
                },
                TreeNodeStat {
                    sum_hess: 160.0,
                    base_value: 1.0,
                    split_gain: 0.0,
                    sample_count: 160,
                    parent: 0,
                },
            ]),
            Vec::new(),
        )
        .unwrap();
        let ens = TreeEnsemble::try_new(2, vec![0.0], PostTransform::Identity, vec![tree]).unwrap();
        let exported = ens.to_xgboost_json().unwrap();
        assert!(exported.contains("\"base_weights\":[0.0,0.0,1.0]"));
        assert!(exported.contains("\"loss_changes\":[4.0,0.0,0.0]"));
        assert!(exported.contains("\"split_conditions\":[2.0,0.0,1.0]"));
        assert!(exported.contains("\"sum_hessian\":[320.0,160.0,160.0]"));
        let reloaded = TreeEnsemble::from_xgboost_json(&exported).unwrap();
        assert_eq!(reloaded.num_trees(), 1);
    }
}
