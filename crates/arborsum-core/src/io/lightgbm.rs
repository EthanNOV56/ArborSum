//! Exact bidirectional LightGBM `v4.7.0.99` text model (`.txt`) codec for [`TreeEnsemble`].
//!
//! Neutralizes all audited LightGBM C++ format traps:
//! - `decision_type` `MissingType::{None, Zero, NaN}` semantics (`None` coerces `NaN -> 0.0 <=
//!   threshold` ignoring `kDefaultLeftMask`; `Zero` treats `|val| <= 1e-35_f32 as f64` as missing).
//! - Categorical `uint32_t` LSB-first `cat_threshold` bitsets (`cat_boundaries` indexing) with
//!   unconditional right-routing for `NaN`/negative/OOB inputs, plus child-swap export transforms.
//! - Negative child leaf encoding `~leaf_id = -leaf_id - 1`, `num_leaves == 1` empty-array stumps,
//!   and BFS topological compaction guaranteeing `parent < child`.
//! - Already-shrunk `leaf_value` (never double-applying `shrinkage`), `average_output` `1/N`
//!   scaling, and `base_scores` baking on export.
//! - Byte-exact `tree_sizes` header offsets and mandatory header keys (`tree`, `version`,
//!   `num_class`, `num_tree_per_iteration`, `label_index`, `max_feature_idx`, `feature_names`,
//!   `feature_infos`, `tree_sizes`, `end of trees`).
//! - Explicit rejection of unsupported post-transforms and linear trees (`is_linear=1`,
//!   `[linear_tree: 1]`, `regression sqrt`, `binary`/`multiclassova` `sigmoid:s` for `s != 1`,
//!   `cross_entropy_lambda`, `gblinear`).

#![deny(unsafe_code)]

use core::fmt::Write as _;

use crate::binning::canonicalize_f64;
use crate::error::{ArborError, Result};
use crate::tree::{
    EnsembleTrees, FlatTree, LEAF_NODE_INDEX, PostTransform, TreeEnsemble, TreeNode, TreeNodeStat,
};

const CTX_IMPORT: &str = "TreeEnsemble::from_lightgbm_text";
const CTX_EXPORT: &str = "TreeEnsemble::to_lightgbm_text";

/// Bit 0 (`0x01`) of LightGBM `decision_type`: categorical split.
const LGB_DECISION_CATEGORICAL: u8 = 0x01;
/// Bit 1 (`0x02`) of LightGBM `decision_type`: default left for missing.
const LGB_DECISION_DEFAULT_LEFT: u8 = 0x02;
/// Known bits mask for LightGBM `decision_type` (`bits 0..=3`).
const LGB_DECISION_KNOWN_MASK: u8 = 0x0F;

#[derive(Default)]
struct RawLgbTree {
    num_leaves: Option<usize>,
    num_cat: usize,
    is_linear: bool,
    has_linear_payload: bool,
    shrinkage: Option<f64>,
    split_feature: Vec<i64>,
    has_split_feature: bool,
    split_gain: Vec<f64>,
    has_split_gain: bool,
    threshold: Vec<f64>,
    has_threshold: bool,
    decision_type: Vec<i64>,
    has_decision_type: bool,
    left_child: Vec<i64>,
    has_left_child: bool,
    right_child: Vec<i64>,
    has_right_child: bool,
    leaf_value: Vec<f64>,
    has_leaf_value: bool,
    leaf_weight: Vec<f64>,
    has_leaf_weight: bool,
    leaf_count: Vec<i64>,
    has_leaf_count: bool,
    internal_value: Vec<f64>,
    has_internal_value: bool,
    internal_weight: Vec<f64>,
    has_internal_weight: bool,
    internal_count: Vec<i64>,
    has_internal_count: bool,
    cat_boundaries: Vec<usize>,
    has_cat_boundaries: bool,
    cat_threshold: Vec<u32>,
    has_cat_threshold: bool,
}

#[derive(Clone, Copy)]
enum LgbNodeRef {
    Internal(usize),
    Leaf(usize),
}

fn parse_i64_list(val: &str, field: &str) -> Result<Vec<i64>> {
    let trimmed = val.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for tok in trimmed.split_ascii_whitespace() {
        let v = tok.parse::<i64>().map_err(|_| ArborError::InvalidData {
            context: CTX_IMPORT,
            reason: format!("invalid integer '{tok}' in LightGBM field '{field}'"),
        })?;
        out.push(v);
    }
    Ok(out)
}

fn parse_usize_list(val: &str, field: &str) -> Result<Vec<usize>> {
    let trimmed = val.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for tok in trimmed.split_ascii_whitespace() {
        let v = tok.parse::<usize>().map_err(|_| ArborError::InvalidData {
            context: CTX_IMPORT,
            reason: format!("invalid unsigned integer '{tok}' in LightGBM field '{field}'"),
        })?;
        out.push(v);
    }
    Ok(out)
}

fn parse_u32_list(val: &str, field: &str) -> Result<Vec<u32>> {
    let trimmed = val.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for tok in trimmed.split_ascii_whitespace() {
        let v = tok.parse::<u32>().map_err(|_| ArborError::InvalidData {
            context: CTX_IMPORT,
            reason: format!("invalid u32 '{tok}' in LightGBM field '{field}'"),
        })?;
        out.push(v);
    }
    Ok(out)
}

fn parse_f64_list(val: &str, field: &str) -> Result<Vec<f64>> {
    let trimmed = val.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for tok in trimmed.split_ascii_whitespace() {
        let v = tok.parse::<f64>().map_err(|_| ArborError::InvalidData {
            context: CTX_IMPORT,
            reason: format!("invalid float '{tok}' in LightGBM field '{field}'"),
        })?;
        out.push(v);
    }
    Ok(out)
}

fn parse_lightgbm_objective(obj: Option<&str>, num_outputs: usize) -> Result<PostTransform> {
    let Some(raw) = obj.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(PostTransform::Identity);
    };
    let tokens: Vec<&str> = raw.split_ascii_whitespace().collect();
    let Some(&primary) = tokens.first() else {
        return Ok(PostTransform::Identity);
    };
    let modifiers = &tokens[1..];

    match primary {
        "regression"
        | "regression_l2"
        | "l2"
        | "mean_squared_error"
        | "mse"
        | "l2_root"
        | "root_mean_squared_error"
        | "rmse" => {
            for &m in modifiers {
                if m == "sqrt"
                    || m.strip_prefix("sqrt:")
                        .is_some_and(|v| v != "0" && v != "false")
                {
                    return Err(ArborError::InvalidData {
                        context: CTX_IMPORT,
                        reason: format!(
                            "unsupported LightGBM regression sqrt post-transform in objective '{raw}'"
                        ),
                    });
                }
            }
            Ok(PostTransform::Identity)
        }
        "regression_l1"
        | "l1"
        | "mean_absolute_error"
        | "mae"
        | "huber"
        | "fair"
        | "mape"
        | "mean_absolute_percentage_error"
        | "quantile"
        | "lambdarank"
        | "rank_xendcg"
        | "xendcg"
        | "xe_ndcg"
        | "xe_ndcg_mart"
        | "custom"
        | "none" => Ok(PostTransform::Identity),
        "binary" => {
            for &m in modifiers {
                if let Some(s_str) = m.strip_prefix("sigmoid:") {
                    let s = s_str.parse::<f64>().map_err(|_| ArborError::InvalidData {
                        context: CTX_IMPORT,
                        reason: format!("invalid binary sigmoid scale '{s_str}'"),
                    })?;
                    if !s.is_finite() || (s - 1.0).abs() > 1e-15 {
                        return Err(ArborError::InvalidData {
                            context: CTX_IMPORT,
                            reason: format!(
                                "unsupported LightGBM binary sigmoid scale {s} (only 1.0 is supported)"
                            ),
                        });
                    }
                }
            }
            if num_outputs != 1 {
                return Err(ArborError::InvalidData {
                    context: CTX_IMPORT,
                    reason: format!(
                        "LightGBM binary objective requires num_outputs == 1, got {num_outputs}"
                    ),
                });
            }
            Ok(PostTransform::Sigmoid)
        }
        "cross_entropy" | "xentropy" => {
            if num_outputs != 1 {
                return Err(ArborError::InvalidData {
                    context: CTX_IMPORT,
                    reason: format!(
                        "LightGBM {primary} objective requires num_outputs == 1, got {num_outputs}"
                    ),
                });
            }
            Ok(PostTransform::Sigmoid)
        }
        "poisson" | "gamma" | "tweedie" => {
            if num_outputs != 1 {
                return Err(ArborError::InvalidData {
                    context: CTX_IMPORT,
                    reason: format!(
                        "LightGBM {primary} objective requires num_outputs == 1, got {num_outputs}"
                    ),
                });
            }
            Ok(PostTransform::Exp)
        }
        "multiclassova" | "multiclass_ova" | "ova" | "ovr" => {
            for &m in modifiers {
                if let Some(k_str) = m.strip_prefix("num_class:") {
                    let k = k_str
                        .parse::<usize>()
                        .map_err(|_| ArborError::InvalidData {
                            context: CTX_IMPORT,
                            reason: format!("invalid multiclassova num_class modifier '{k_str}'"),
                        })?;
                    if k != num_outputs {
                        return Err(ArborError::InvalidData {
                            context: CTX_IMPORT,
                            reason: format!(
                                "objective num_class ({k}) disagrees with header num_outputs ({num_outputs})"
                            ),
                        });
                    }
                } else if let Some(s_str) = m.strip_prefix("sigmoid:") {
                    let s = s_str.parse::<f64>().map_err(|_| ArborError::InvalidData {
                        context: CTX_IMPORT,
                        reason: format!("invalid multiclassova sigmoid scale '{s_str}'"),
                    })?;
                    if !s.is_finite() || (s - 1.0).abs() > 1e-15 {
                        return Err(ArborError::InvalidData {
                            context: CTX_IMPORT,
                            reason: format!(
                                "unsupported LightGBM multiclassova sigmoid scale {s} (only 1.0 is supported)"
                            ),
                        });
                    }
                }
            }
            if num_outputs < 3 {
                return Err(ArborError::InvalidData {
                    context: CTX_IMPORT,
                    reason: format!(
                        "LightGBM {primary} objective requires num_class >= 3, got {num_outputs}"
                    ),
                });
            }
            Ok(PostTransform::Sigmoid)
        }
        "multiclass" | "softmax" => {
            for &m in modifiers {
                if let Some(k_str) = m.strip_prefix("num_class:") {
                    let k = k_str
                        .parse::<usize>()
                        .map_err(|_| ArborError::InvalidData {
                            context: CTX_IMPORT,
                            reason: format!("invalid multiclass num_class modifier '{k_str}'"),
                        })?;
                    if k != num_outputs {
                        return Err(ArborError::InvalidData {
                            context: CTX_IMPORT,
                            reason: format!(
                                "objective num_class ({k}) disagrees with header num_outputs ({num_outputs})"
                            ),
                        });
                    }
                }
            }
            if num_outputs < 3 {
                return Err(ArborError::InvalidData {
                    context: CTX_IMPORT,
                    reason: format!(
                        "LightGBM multiclass objective requires num_class >= 3, got {num_outputs}"
                    ),
                });
            }
            Ok(PostTransform::Softmax)
        }
        other => Err(ArborError::InvalidData {
            context: CTX_IMPORT,
            reason: format!("unsupported LightGBM objective '{other}'"),
        }),
    }
}

fn decode_lgb_child(c: i64, num_internal: usize, num_leaves: usize) -> Result<LgbNodeRef> {
    if c >= 0 {
        let idx = usize::try_from(c).map_err(|_| ArborError::InvalidData {
            context: CTX_IMPORT,
            reason: format!("LightGBM internal child index {c} out of range"),
        })?;
        if idx >= num_internal {
            return Err(ArborError::InvalidData {
                context: CTX_IMPORT,
                reason: format!(
                    "LightGBM internal child index {idx} out of bounds for {num_internal} internal nodes"
                ),
            });
        }
        Ok(LgbNodeRef::Internal(idx))
    } else {
        // LightGBM encodes leaf `l` as `~l = -l - 1`, so `l = -1 - c`.
        // Reject values below `-(num_leaves as i64)` first to prevent `i64::MIN` overflow.
        let min_valid = -(i64::try_from(num_leaves).unwrap_or(i64::MAX));
        if c < min_valid {
            return Err(ArborError::InvalidData {
                context: CTX_IMPORT,
                reason: format!(
                    "LightGBM leaf child index {c} out of bounds for num_leaves={num_leaves}"
                ),
            });
        }
        let leaf_idx = (-1_i64 - c) as usize;
        if leaf_idx >= num_leaves {
            return Err(ArborError::InvalidData {
                context: CTX_IMPORT,
                reason: format!(
                    "LightGBM leaf child index {c} (leaf {leaf_idx}) out of bounds for num_leaves={num_leaves}"
                ),
            });
        }
        Ok(LgbNodeRef::Leaf(leaf_idx))
    }
}

fn build_flat_tree_from_lgb(
    raw: &RawLgbTree,
    tree_idx: usize,
    n_features: usize,
    leaf_scale: f64,
) -> Result<FlatTree> {
    if raw.is_linear || raw.has_linear_payload {
        return Err(ArborError::InvalidData {
            context: CTX_IMPORT,
            reason: format!("Tree={tree_idx} uses unsupported linear leaf models (is_linear=1)"),
        });
    }

    let num_leaves = raw.num_leaves.ok_or_else(|| ArborError::InvalidData {
        context: CTX_IMPORT,
        reason: format!("Tree={tree_idx} missing required 'num_leaves' field"),
    })?;
    if num_leaves == 0 {
        return Err(ArborError::InvalidData {
            context: CTX_IMPORT,
            reason: format!("Tree={tree_idx} has num_leaves=0"),
        });
    }
    if !raw.has_leaf_value || raw.leaf_value.len() != num_leaves {
        return Err(ArborError::InvalidData {
            context: CTX_IMPORT,
            reason: format!(
                "Tree={tree_idx} leaf_value length mismatch: expected {num_leaves}, got {}",
                raw.leaf_value.len()
            ),
        });
    }

    // Stump fast path (`num_leaves == 1`): LightGBM leaves internal arrays empty.
    if num_leaves == 1 {
        if raw.num_cat != 0
            || !raw.split_feature.is_empty()
            || !raw.threshold.is_empty()
            || !raw.decision_type.is_empty()
            || !raw.left_child.is_empty()
            || !raw.right_child.is_empty()
        {
            return Err(ArborError::InvalidData {
                context: CTX_IMPORT,
                reason: format!(
                    "Tree={tree_idx} stump (num_leaves=1) must have empty internal split arrays and num_cat=0"
                ),
            });
        }
        let val = canonicalize_f64(raw.leaf_value[0] * leaf_scale);
        if !val.is_finite() {
            return Err(ArborError::InvalidFloat {
                context: "LightGBM::leaf_value",
                index: 0,
                value: val,
            });
        }
        let stat = if raw.has_leaf_weight
            && raw.has_leaf_count
            && raw.leaf_weight.len() == 1
            && raw.leaf_count.len() == 1
        {
            let w = raw.leaf_weight[0];
            let cnt = raw.leaf_count[0];
            if w.is_finite() && w >= 0.0 && cnt >= 1 && u32::try_from(cnt).is_ok() {
                Some(TreeNodeStat {
                    sum_hess: canonicalize_f64(w),
                    base_value: val,
                    split_gain: 0.0,
                    sample_count: cnt as u32,
                    parent: LEAF_NODE_INDEX,
                })
            } else {
                None
            }
        } else {
            None
        };
        return FlatTree::try_stump(n_features, val, stat);
    }

    let num_internal = num_leaves - 1;
    let total_nodes = num_internal + num_leaves;

    if !raw.has_split_feature || raw.split_feature.len() != num_internal {
        return Err(ArborError::InvalidData {
            context: CTX_IMPORT,
            reason: format!(
                "Tree={tree_idx} split_feature length mismatch: expected {num_internal}, got {}",
                raw.split_feature.len()
            ),
        });
    }
    if !raw.has_threshold || raw.threshold.len() != num_internal {
        return Err(ArborError::InvalidData {
            context: CTX_IMPORT,
            reason: format!(
                "Tree={tree_idx} threshold length mismatch: expected {num_internal}, got {}",
                raw.threshold.len()
            ),
        });
    }
    if !raw.has_left_child || raw.left_child.len() != num_internal {
        return Err(ArborError::InvalidData {
            context: CTX_IMPORT,
            reason: format!(
                "Tree={tree_idx} left_child length mismatch: expected {num_internal}, got {}",
                raw.left_child.len()
            ),
        });
    }
    if !raw.has_right_child || raw.right_child.len() != num_internal {
        return Err(ArborError::InvalidData {
            context: CTX_IMPORT,
            reason: format!(
                "Tree={tree_idx} right_child length mismatch: expected {num_internal}, got {}",
                raw.right_child.len()
            ),
        });
    }
    let decision_type_slice: Vec<i64>;
    let decision_types: &[i64] = if raw.has_decision_type {
        if raw.decision_type.len() != num_internal {
            return Err(ArborError::InvalidData {
                context: CTX_IMPORT,
                reason: format!(
                    "Tree={tree_idx} decision_type length mismatch: expected {num_internal}, got {}",
                    raw.decision_type.len()
                ),
            });
        }
        &raw.decision_type
    } else {
        decision_type_slice = vec![0i64; num_internal];
        &decision_type_slice
    };

    if raw.num_cat > 0 {
        if !raw.has_cat_boundaries || raw.cat_boundaries.len() != raw.num_cat + 1 {
            return Err(ArborError::InvalidData {
                context: CTX_IMPORT,
                reason: format!(
                    "Tree={tree_idx} cat_boundaries length mismatch: expected {}, got {}",
                    raw.num_cat + 1,
                    raw.cat_boundaries.len()
                ),
            });
        }
        if !raw.has_cat_threshold {
            return Err(ArborError::InvalidData {
                context: CTX_IMPORT,
                reason: format!(
                    "Tree={tree_idx} missing cat_threshold for num_cat={}",
                    raw.num_cat
                ),
            });
        }
        if raw.cat_boundaries[0] != 0
            || raw.cat_boundaries[raw.num_cat] != raw.cat_threshold.len()
            || raw.cat_boundaries.windows(2).any(|w| w[0] > w[1])
        {
            return Err(ArborError::InvalidData {
                context: CTX_IMPORT,
                reason: format!("Tree={tree_idx} has malformed cat_boundaries"),
            });
        }
    }

    // BFS topological ordering starting from LightGBM root internal node `0`.
    let mut visited_internal = vec![false; num_internal];
    let mut visited_leaf = vec![false; num_leaves];
    let mut order: Vec<LgbNodeRef> = Vec::with_capacity(total_nodes);
    let mut depths: Vec<u32> = Vec::with_capacity(total_nodes);
    let mut parents: Vec<u32> = Vec::with_capacity(total_nodes);
    let mut flat_left: Vec<u32> = vec![LEAF_NODE_INDEX; total_nodes];
    let mut flat_right: Vec<u32> = vec![LEAF_NODE_INDEX; total_nodes];

    visited_internal[0] = true;
    order.push(LgbNodeRef::Internal(0));
    depths.push(0);
    parents.push(LEAF_NODE_INDEX);

    let mut head = 0usize;
    while head < order.len() {
        let cur = order[head];
        if let LgbNodeRef::Internal(u) = cur {
            let child_depth =
                depths[head]
                    .checked_add(1)
                    .ok_or_else(|| ArborError::InvalidData {
                        context: CTX_IMPORT,
                        reason: format!("Tree={tree_idx} depth overflow"),
                    })?;

            let lc_ref = decode_lgb_child(raw.left_child[u], num_internal, num_leaves)?;
            let rc_ref = decode_lgb_child(raw.right_child[u], num_internal, num_leaves)?;

            for (child_ref, slot) in [
                (lc_ref, &mut flat_left[head]),
                (rc_ref, &mut flat_right[head]),
            ] {
                match child_ref {
                    LgbNodeRef::Internal(ci) => {
                        if visited_internal[ci] {
                            return Err(ArborError::InvalidData {
                                context: CTX_IMPORT,
                                reason: format!(
                                    "Tree={tree_idx} cycle or shared internal node {ci}"
                                ),
                            });
                        }
                        visited_internal[ci] = true;
                    }
                    LgbNodeRef::Leaf(cl) => {
                        if visited_leaf[cl] {
                            return Err(ArborError::InvalidData {
                                context: CTX_IMPORT,
                                reason: format!("Tree={tree_idx} shared leaf node {cl}"),
                            });
                        }
                        visited_leaf[cl] = true;
                    }
                }
                let child_flat_idx =
                    u32::try_from(order.len()).map_err(|_| ArborError::InvalidData {
                        context: CTX_IMPORT,
                        reason: format!("Tree={tree_idx} node count exceeds u32::MAX"),
                    })?;
                *slot = child_flat_idx;
                order.push(child_ref);
                depths.push(child_depth);
                parents.push(head as u32);
            }
        }
        head += 1;
    }

    if order.len() != total_nodes {
        return Err(ArborError::InvalidData {
            context: CTX_IMPORT,
            reason: format!(
                "Tree={tree_idx} has unreachable nodes: visited {} of {total_nodes}",
                order.len()
            ),
        });
    }

    let mut nodes = Vec::with_capacity(total_nodes);
    let mut cat_bitsets: Vec<u64> = Vec::new();

    for (flat_idx, &node_ref) in order.iter().enumerate() {
        let depth_u8 = depths[flat_idx].min(u32::from(u8::MAX)) as u8;
        match node_ref {
            LgbNodeRef::Leaf(leaf_idx) => {
                let val = canonicalize_f64(raw.leaf_value[leaf_idx] * leaf_scale);
                if !val.is_finite() {
                    return Err(ArborError::InvalidFloat {
                        context: "LightGBM::leaf_value",
                        index: leaf_idx,
                        value: val,
                    });
                }
                nodes.push(TreeNode::leaf(val, leaf_idx as u32, depth_u8));
            }
            LgbNodeRef::Internal(u) => {
                let feat_i64 = raw.split_feature[u];
                let feat_usize =
                    usize::try_from(feat_i64).map_err(|_| ArborError::InvalidData {
                        context: CTX_IMPORT,
                        reason: format!(
                            "Tree={tree_idx} node {u} negative split_feature {feat_i64}"
                        ),
                    })?;
                if feat_usize >= n_features {
                    return Err(ArborError::InvalidData {
                        context: CTX_IMPORT,
                        reason: format!(
                            "Tree={tree_idx} node {u} split_feature {feat_usize} out of bounds for n_features={n_features}"
                        ),
                    });
                }
                let feat = feat_usize as u32;
                let dt_raw = decision_types[u];
                let dt = u8::try_from(dt_raw).map_err(|_| ArborError::InvalidData {
                    context: CTX_IMPORT,
                    reason: format!("Tree={tree_idx} node {u} invalid decision_type {dt_raw}"),
                })?;
                if (dt & !LGB_DECISION_KNOWN_MASK) != 0 {
                    return Err(ArborError::InvalidData {
                        context: CTX_IMPORT,
                        reason: format!(
                            "Tree={tree_idx} node {u} has unknown decision_type bits 0x{dt:02x}"
                        ),
                    });
                }
                let is_cat = (dt & LGB_DECISION_CATEGORICAL) != 0;
                let raw_default_left = (dt & LGB_DECISION_DEFAULT_LEFT) != 0;
                let missing_type = (dt >> 2) & 0x03;
                if missing_type == 3 {
                    return Err(ArborError::InvalidData {
                        context: CTX_IMPORT,
                        reason: format!("Tree={tree_idx} node {u} has invalid missing_type=3"),
                    });
                }

                let lc = flat_left[flat_idx];
                let rc = flat_right[flat_idx];

                if is_cat {
                    let t = raw.threshold[u];
                    if !t.is_finite() || t.fract() != 0.0 || t < 0.0 || (t as usize) >= raw.num_cat
                    {
                        return Err(ArborError::InvalidData {
                            context: CTX_IMPORT,
                            reason: format!(
                                "Tree={tree_idx} categorical node {u} invalid cat_idx threshold {t} (num_cat={})",
                                raw.num_cat
                            ),
                        });
                    }
                    let cat_idx = t as usize;
                    let lo = raw.cat_boundaries[cat_idx];
                    let hi = raw.cat_boundaries[cat_idx + 1];
                    if hi <= lo {
                        return Err(ArborError::InvalidData {
                            context: CTX_IMPORT,
                            reason: format!(
                                "Tree={tree_idx} categorical node {u} has empty cat_threshold slice {lo}..{hi}"
                            ),
                        });
                    }
                    let u32_words = &raw.cat_threshold[lo..hi];
                    let n_u64 = u32_words.len().div_ceil(2);
                    let words_u16 = u16::try_from(n_u64).map_err(|_| ArborError::InvalidData {
                        context: CTX_IMPORT,
                        reason: format!(
                            "Tree={tree_idx} categorical node {u} bitset words ({n_u64}) exceeds u16::MAX"
                        ),
                    })?;
                    let offset =
                        u32::try_from(cat_bitsets.len()).map_err(|_| ArborError::InvalidData {
                            context: CTX_IMPORT,
                            reason: format!("Tree={tree_idx} cat_bitsets offset exceeds u32::MAX"),
                        })?;
                    for pair in u32_words.chunks(2) {
                        let w0 = u64::from(pair[0]);
                        let w1 = pair.get(1).copied().map_or(0u64, u64::from);
                        cat_bitsets.push(w0 | (w1 << 32));
                    }
                    // M6-Trap-LGB-02: LightGBM CategoricalDecision unconditionally routes
                    // NaN / negative / OOB categories right (ignoring kDefaultLeftMask).
                    nodes.push(TreeNode::categorical_split(
                        feat, offset, words_u16, lc, rc, false, depth_u8,
                    ));
                } else {
                    let thresh = canonicalize_f64(raw.threshold[u]);
                    if thresh.is_nan() || thresh == f64::NEG_INFINITY {
                        return Err(ArborError::InvalidFloat {
                            context: "LightGBM::threshold",
                            index: u,
                            value: thresh,
                        });
                    }
                    // M6-Trap-LGB-01:
                    // - missing_type == 0 (None): LightGBM coerces NaN -> 0.0 and evaluates
                    //   `0.0 <= threshold`, ignoring kDefaultLeftMask!
                    // - missing_type == 1 (Zero): `|val| <= 1e-35_f32 as f64 || val.is_nan()`
                    //   routes via `default_left`.
                    // - missing_type == 2 (NaN): `val.is_nan()` routes via `default_left`.
                    let (default_left, zero_as_missing) = match missing_type {
                        0 => (0.0 <= thresh, false),
                        1 => (raw_default_left, true),
                        2 => (raw_default_left, false),
                        other => {
                            return Err(ArborError::InvalidData {
                                context: CTX_IMPORT,
                                reason: format!(
                                    "Tree={tree_idx} node {u} has invalid missing_type={other}"
                                ),
                            });
                        }
                    };
                    nodes.push(TreeNode::numerical_split_with_flags(
                        feat,
                        thresh,
                        lc,
                        rc,
                        default_left,
                        false,
                        zero_as_missing,
                        depth_u8,
                    ));
                }
            }
        }
    }

    // Reconstruct optional TreeNodeStat only when all 6 cold stat arrays are present and
    // satisfy strict FlatTree::stats invariants (never rejecting a valid LightGBM model over
    // occasional zero leaf counts or slightly negative regularized split gains).
    let stats = if raw.has_internal_weight
        && raw.has_internal_value
        && raw.has_split_gain
        && raw.has_internal_count
        && raw.has_leaf_weight
        && raw.has_leaf_count
        && raw.internal_weight.len() == num_internal
        && raw.internal_value.len() == num_internal
        && raw.split_gain.len() == num_internal
        && raw.internal_count.len() == num_internal
        && raw.leaf_weight.len() == num_leaves
        && raw.leaf_count.len() == num_leaves
    {
        let shrink = raw.shrinkage.unwrap_or(1.0);
        let mut candidate = Vec::with_capacity(total_nodes);
        let mut all_valid = shrink.is_finite();
        if all_valid {
            for (flat_idx, &node_ref) in order.iter().enumerate() {
                let (sum_hess, base_value, split_gain, cnt) = match node_ref {
                    LgbNodeRef::Internal(u) => (
                        raw.internal_weight[u],
                        raw.internal_value[u] * shrink * leaf_scale,
                        raw.split_gain[u],
                        raw.internal_count[u],
                    ),
                    LgbNodeRef::Leaf(l) => (
                        raw.leaf_weight[l],
                        raw.leaf_value[l] * leaf_scale,
                        0.0,
                        raw.leaf_count[l],
                    ),
                };
                if !(sum_hess.is_finite()
                    && sum_hess >= 0.0
                    && base_value.is_finite()
                    && split_gain.is_finite()
                    && split_gain >= 0.0
                    && cnt >= 1)
                {
                    all_valid = false;
                    break;
                }
                let Ok(sample_count) = u32::try_from(cnt) else {
                    all_valid = false;
                    break;
                };
                candidate.push(TreeNodeStat {
                    sum_hess: canonicalize_f64(sum_hess),
                    base_value: canonicalize_f64(base_value),
                    split_gain: canonicalize_f64(split_gain),
                    sample_count,
                    parent: parents[flat_idx],
                });
            }
        }
        if all_valid { Some(candidate) } else { None }
    } else {
        None
    };

    FlatTree::try_new(n_features, &nodes, stats, cat_bitsets)
}

fn write_lgb_f64(out: &mut String, val: f64) -> Result<()> {
    if val == f64::INFINITY {
        out.push_str("inf");
        return Ok(());
    }
    if !val.is_finite() {
        return Err(ArborError::InvalidFloat {
            context: CTX_EXPORT,
            index: 0,
            value: val,
        });
    }
    let v = canonicalize_f64(val);
    if v == 0.0 {
        out.push('0');
    } else {
        let abs = v.abs();
        if !(1e-4..1e16).contains(&abs) {
            let _ = write!(out, "{v:e}");
        } else {
            let _ = write!(out, "{v}");
        }
    }
    Ok(())
}

fn write_lgb_f64_slice(out: &mut String, vals: &[f64]) -> Result<()> {
    for (idx, &v) in vals.iter().enumerate() {
        if idx > 0 {
            out.push(' ');
        }
        write_lgb_f64(out, v)?;
    }
    Ok(())
}

fn write_lgb_i32_slice(out: &mut String, vals: &[i32]) {
    for (idx, &v) in vals.iter().enumerate() {
        if idx > 0 {
            out.push(' ');
        }
        let _ = write!(out, "{v}");
    }
}

fn write_lgb_u32_slice(out: &mut String, vals: &[u32]) {
    for (idx, &v) in vals.iter().enumerate() {
        if idx > 0 {
            out.push(' ');
        }
        let _ = write!(out, "{v}");
    }
}

fn write_lgb_u8_slice(out: &mut String, vals: &[u8]) {
    for (idx, &v) in vals.iter().enumerate() {
        if idx > 0 {
            out.push(' ');
        }
        let _ = write!(out, "{v}");
    }
}

fn unpack_u64_to_u32_trimmed(words: &[u64], complement: bool) -> Vec<u32> {
    let mut out = Vec::with_capacity(words.len() * 2);
    for &w in words {
        let eff = if complement { !w } else { w };
        out.push(eff as u32);
        out.push((eff >> 32) as u32);
    }
    while out.len() > 1 && out.last() == Some(&0) {
        out.pop();
    }
    if out.is_empty() {
        out.push(0);
    }
    out
}

fn format_lgb_stump_block(
    tree_idx: usize,
    leaf_val: f64,
    stat: Option<&TreeNodeStat>,
) -> Result<String> {
    let v = canonicalize_f64(leaf_val);
    if !v.is_finite() {
        return Err(ArborError::InvalidFloat {
            context: CTX_EXPORT,
            index: tree_idx,
            value: v,
        });
    }
    let mut s = String::new();
    let _ = writeln!(s, "Tree={tree_idx}");
    s.push_str("num_leaves=1\n");
    s.push_str("num_cat=0\n");
    s.push_str("split_feature=\n");
    s.push_str("split_gain=\n");
    s.push_str("threshold=\n");
    s.push_str("decision_type=\n");
    s.push_str("left_child=\n");
    s.push_str("right_child=\n");
    s.push_str("leaf_value=");
    write_lgb_f64(&mut s, v)?;
    s.push('\n');
    s.push_str("leaf_weight=");
    write_lgb_f64(&mut s, stat.map_or(0.0, |st| st.sum_hess))?;
    s.push('\n');
    let _ = writeln!(s, "leaf_count={}", stat.map_or(0, |st| st.sample_count));
    s.push_str("internal_value=\n");
    s.push_str("internal_weight=\n");
    s.push_str("internal_count=\n");
    s.push_str("is_linear=0\n");
    s.push_str("shrinkage=1\n\n");
    Ok(s)
}

fn format_lgb_tree_block(tree_idx: usize, tree: &FlatTree, leaf_bias: f64) -> Result<String> {
    let nodes = tree.nodes();
    let stats = tree.stats();
    if nodes.len() == 1 {
        let leaf_val = nodes[0].leaf_value() + leaf_bias;
        return format_lgb_stump_block(tree_idx, leaf_val, stats.map(|s| &s[0]));
    }

    let num_leaves = tree.num_leaves() as usize;
    let num_internal = num_leaves - 1;
    let mut flat_to_lgb = vec![0i32; nodes.len()];
    let mut internal_flat_indices = Vec::with_capacity(num_internal);
    let mut leaf_value = vec![0.0_f64; num_leaves];
    let mut leaf_weight = vec![0.0_f64; num_leaves];
    let mut leaf_count = vec![0u32; num_leaves];

    for (flat_idx, node) in nodes.iter().enumerate() {
        if node.is_leaf() {
            let lid = node.leaf_id() as usize;
            let val = canonicalize_f64(node.leaf_value() + leaf_bias);
            if !val.is_finite() {
                return Err(ArborError::InvalidFloat {
                    context: CTX_EXPORT,
                    index: flat_idx,
                    value: val,
                });
            }
            leaf_value[lid] = val;
            if let Some(s) = stats {
                leaf_weight[lid] = s[flat_idx].sum_hess;
                leaf_count[lid] = s[flat_idx].sample_count;
            }
            flat_to_lgb[flat_idx] = -(lid as i32) - 1;
        } else {
            let lgb_internal_id = internal_flat_indices.len() as i32;
            internal_flat_indices.push(flat_idx);
            flat_to_lgb[flat_idx] = lgb_internal_id;
        }
    }

    let mut split_feature = Vec::with_capacity(num_internal);
    let mut split_gain = Vec::with_capacity(num_internal);
    let mut threshold = Vec::with_capacity(num_internal);
    let mut decision_type = Vec::with_capacity(num_internal);
    let mut left_child = Vec::with_capacity(num_internal);
    let mut right_child = Vec::with_capacity(num_internal);
    let mut internal_value = Vec::with_capacity(num_internal);
    let mut internal_weight = Vec::with_capacity(num_internal);
    let mut internal_count = Vec::with_capacity(num_internal);
    let mut cat_boundaries: Vec<u32> = vec![0];
    let mut cat_threshold: Vec<u32> = Vec::new();
    let mut num_cat = 0usize;

    let bitsets = tree.cat_bitsets();

    for &flat_idx in &internal_flat_indices {
        let node = &nodes[flat_idx];
        split_feature.push(node.feature);
        if let Some(s) = stats {
            let st = &s[flat_idx];
            split_gain.push(st.split_gain);
            internal_value.push(st.base_value);
            internal_weight.push(st.sum_hess);
            internal_count.push(st.sample_count);
        } else {
            split_gain.push(0.0);
            internal_value.push(0.0);
            internal_weight.push(0.0);
            internal_count.push(0);
        }

        let raw_lc = flat_to_lgb[node.left_child as usize];
        let raw_rc = flat_to_lgb[node.right_child() as usize];

        if node.is_categorical() {
            let off = node.cat_bitset_offset as usize;
            let len = usize::from(node.cat_bitset_words);
            let words = &bitsets[off..off + len];

            // M6-Trap-LGB-02 categorical transform matrix:
            // - !right_bitset && !default_left => direct (lc, rc, L)
            // - !right_bitset && default_left  => swap (rc, lc, !L)
            // - right_bitset && default_left   => swap (rc, lc, R)
            // - right_bitset && !default_left  => unrepresentable (NaN -> right, OOB -> left)
            let (lgb_lc, lgb_rc, u32_words) = match (
                node.is_cat_right_bitset(),
                node.default_left(),
            ) {
                (false, false) => (raw_lc, raw_rc, unpack_u64_to_u32_trimmed(words, false)),
                (false, true) => (raw_rc, raw_lc, unpack_u64_to_u32_trimmed(words, true)),
                (true, true) => (raw_rc, raw_lc, unpack_u64_to_u32_trimmed(words, false)),
                (true, false) => {
                    return Err(ArborError::InvalidData {
                        context: CTX_EXPORT,
                        reason: format!(
                            "Tree={tree_idx} node {flat_idx} has asymmetric XGBoost categorical routing \
                             (FLAG_CAT_RIGHT_BITSET with default_left=false) unrepresentable in LightGBM .txt"
                        ),
                    });
                }
            };

            let cat_idx = num_cat;
            num_cat += 1;
            cat_threshold.extend_from_slice(&u32_words);
            let end_boundary =
                u32::try_from(cat_threshold.len()).map_err(|_| ArborError::InvalidData {
                    context: CTX_EXPORT,
                    reason: format!("Tree={tree_idx} cat_threshold length exceeds u32::MAX"),
                })?;
            cat_boundaries.push(end_boundary);

            threshold.push(cat_idx as f64);
            decision_type.push(LGB_DECISION_CATEGORICAL);
            left_child.push(lgb_lc);
            right_child.push(lgb_rc);
        } else {
            let tau = node.threshold();
            let lgb_tau = if node.is_strict_lt() {
                let converted = if tau == f64::INFINITY {
                    f64::MAX
                } else {
                    tau.next_down()
                };
                if !converted.is_finite() {
                    return Err(ArborError::InvalidData {
                        context: CTX_EXPORT,
                        reason: format!(
                            "Tree={tree_idx} node {flat_idx} strict '<' threshold {tau} cannot be represented as finite '<=' in LightGBM"
                        ),
                    });
                }
                converted
            } else {
                tau
            };

            let missing_type: u8 = if node.is_zero_as_missing() { 1 } else { 2 };
            let dt = (if node.default_left() {
                LGB_DECISION_DEFAULT_LEFT
            } else {
                0
            }) | (missing_type << 2);

            threshold.push(lgb_tau);
            decision_type.push(dt);
            left_child.push(raw_lc);
            right_child.push(raw_rc);
        }
    }

    let mut s = String::new();
    let _ = writeln!(s, "Tree={tree_idx}");
    let _ = writeln!(s, "num_leaves={num_leaves}");
    let _ = writeln!(s, "num_cat={num_cat}");
    s.push_str("split_feature=");
    write_lgb_u32_slice(&mut s, &split_feature);
    s.push('\n');
    s.push_str("split_gain=");
    write_lgb_f64_slice(&mut s, &split_gain)?;
    s.push('\n');
    s.push_str("threshold=");
    write_lgb_f64_slice(&mut s, &threshold)?;
    s.push('\n');
    s.push_str("decision_type=");
    write_lgb_u8_slice(&mut s, &decision_type);
    s.push('\n');
    s.push_str("left_child=");
    write_lgb_i32_slice(&mut s, &left_child);
    s.push('\n');
    s.push_str("right_child=");
    write_lgb_i32_slice(&mut s, &right_child);
    s.push('\n');
    s.push_str("leaf_value=");
    write_lgb_f64_slice(&mut s, &leaf_value)?;
    s.push('\n');
    s.push_str("leaf_weight=");
    write_lgb_f64_slice(&mut s, &leaf_weight)?;
    s.push('\n');
    s.push_str("leaf_count=");
    write_lgb_u32_slice(&mut s, &leaf_count);
    s.push('\n');
    s.push_str("internal_value=");
    write_lgb_f64_slice(&mut s, &internal_value)?;
    s.push('\n');
    s.push_str("internal_weight=");
    write_lgb_f64_slice(&mut s, &internal_weight)?;
    s.push('\n');
    s.push_str("internal_count=");
    write_lgb_u32_slice(&mut s, &internal_count);
    s.push('\n');
    if num_cat > 0 {
        s.push_str("cat_boundaries=");
        write_lgb_u32_slice(&mut s, &cat_boundaries);
        s.push('\n');
        s.push_str("cat_threshold=");
        write_lgb_u32_slice(&mut s, &cat_threshold);
        s.push('\n');
    }
    s.push_str("is_linear=0\n");
    s.push_str("shrinkage=1\n\n");
    Ok(s)
}

impl TreeEnsemble {
    /// Parses and validates a [`TreeEnsemble`] from a LightGBM `v4` text model (`.txt`).
    ///
    /// Preserves exact C++ `NumericalDecision` (`MissingType::{None, Zero, NaN}`),
    /// `CategoricalDecision` (`uint32_t` LSB bitset, unconditional right-routing on
    /// `NaN`/negative/OOB), already-shrunk `leaf_value`, `average_output`, and `num_leaves == 1`
    /// stumps, while explicitly rejecting unsupported objectives and linear leaf models.
    pub fn from_lightgbm_text(text: &str) -> Result<Self> {
        let stripped = text.strip_prefix('\u{FEFF}').unwrap_or(text);
        let mut lines = stripped
            .lines()
            .map(|l| l.trim_end_matches('\r'))
            .peekable();

        // First non-empty line MUST be "tree".
        let first_non_empty = loop {
            match lines.next() {
                Some(line) if line.trim().is_empty() => continue,
                Some(line) => break line.trim(),
                None => {
                    return Err(ArborError::InvalidData {
                        context: CTX_IMPORT,
                        reason: "empty LightGBM model text".to_string(),
                    });
                }
            }
        };
        if first_non_empty != "tree" {
            return Err(ArborError::InvalidData {
                context: CTX_IMPORT,
                reason: format!(
                    "unsupported LightGBM model header '{first_non_empty}' (expected 'tree')"
                ),
            });
        }

        // Parse header keys up to first `Tree=` or `end of trees`.
        let mut num_class: Option<usize> = None;
        let mut num_tree_per_iteration: Option<usize> = None;
        let mut max_feature_idx: Option<i64> = None;
        let mut objective: Option<String> = None;
        let mut average_output = false;

        let mut pending_line: Option<&str> = None;
        for line in lines.by_ref() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if trimmed.starts_with("Tree=") || trimmed == "end of trees" {
                pending_line = Some(trimmed);
                break;
            }
            if trimmed == "average_output" {
                average_output = true;
                continue;
            }
            if let Some((key, val)) = trimmed.split_once('=') {
                match key.trim() {
                    "num_class" => {
                        let v =
                            val.trim()
                                .parse::<usize>()
                                .map_err(|_| ArborError::InvalidData {
                                    context: CTX_IMPORT,
                                    reason: format!("invalid num_class '{val}'"),
                                })?;
                        num_class = Some(v);
                    }
                    "num_tree_per_iteration" => {
                        let v =
                            val.trim()
                                .parse::<usize>()
                                .map_err(|_| ArborError::InvalidData {
                                    context: CTX_IMPORT,
                                    reason: format!("invalid num_tree_per_iteration '{val}'"),
                                })?;
                        num_tree_per_iteration = Some(v);
                    }
                    "max_feature_idx" => {
                        let v = val
                            .trim()
                            .parse::<i64>()
                            .map_err(|_| ArborError::InvalidData {
                                context: CTX_IMPORT,
                                reason: format!("invalid max_feature_idx '{val}'"),
                            })?;
                        max_feature_idx = Some(v);
                    }
                    "objective" => {
                        objective = Some(val.trim().to_string());
                    }
                    "average_output" => match val.trim() {
                        "1" | "true" => average_output = true,
                        "0" | "false" => average_output = false,
                        other => {
                            return Err(ArborError::InvalidData {
                                context: CTX_IMPORT,
                                reason: format!("invalid average_output flag '{other}'"),
                            });
                        }
                    },
                    "is_linear" if matches!(val.trim(), "1" | "true") => {
                        return Err(ArborError::InvalidData {
                            context: CTX_IMPORT,
                            reason: "LightGBM linear trees (is_linear=1) are unsupported"
                                .to_string(),
                        });
                    }
                    _ => {}
                }
            }
        }

        let max_feat = max_feature_idx.ok_or_else(|| ArborError::InvalidData {
            context: CTX_IMPORT,
            reason: "missing required LightGBM header field 'max_feature_idx'".to_string(),
        })?;
        if max_feat < 0 {
            return Err(ArborError::InvalidData {
                context: CTX_IMPORT,
                reason: format!("max_feature_idx must be >= 0, got {max_feat}"),
            });
        }
        let n_features_u64 =
            (max_feat as u64)
                .checked_add(1)
                .ok_or_else(|| ArborError::InvalidData {
                    context: CTX_IMPORT,
                    reason: format!("max_feature_idx ({max_feat}) + 1 overflows"),
                })?;
        let n_features = usize::try_from(n_features_u64).map_err(|_| ArborError::InvalidData {
            context: CTX_IMPORT,
            reason: format!("n_features ({n_features_u64}) overflows usize"),
        })?;
        if u32::try_from(n_features).is_err() {
            return Err(ArborError::InvalidData {
                context: CTX_IMPORT,
                reason: format!("n_features ({n_features}) exceeds u32::MAX"),
            });
        }

        let nc = num_class.ok_or_else(|| ArborError::InvalidData {
            context: CTX_IMPORT,
            reason: "missing required LightGBM header field 'num_class'".to_string(),
        })?;
        if nc == 0 {
            return Err(ArborError::InvalidData {
                context: CTX_IMPORT,
                reason: "num_class must be >= 1, got 0".to_string(),
            });
        }
        let ntpi = num_tree_per_iteration.unwrap_or(nc);
        if ntpi == 0 {
            return Err(ArborError::InvalidData {
                context: CTX_IMPORT,
                reason: "num_tree_per_iteration must be >= 1, got 0".to_string(),
            });
        }
        if (nc == 1 && ntpi != 1) || (nc == 2 && ntpi != 1) || (nc >= 3 && ntpi != nc) {
            return Err(ArborError::InvalidData {
                context: CTX_IMPORT,
                reason: format!(
                    "incompatible LightGBM num_class ({nc}) and num_tree_per_iteration ({ntpi})"
                ),
            });
        }
        let num_outputs = ntpi;
        let post_transform = parse_lightgbm_objective(objective.as_deref(), num_outputs)?;

        // Parse sequential `Tree=0`, `Tree=1`, ... blocks until `end of trees` or EOF.
        let mut raw_trees: Vec<RawLgbTree> = Vec::new();
        let mut current_tree: Option<RawLgbTree> = None;
        let mut in_trailer = false;
        let mut in_parameters = false;

        let all_rest = pending_line.into_iter().chain(lines);
        for line in all_rest {
            let trimmed = line.trim();
            if in_trailer {
                if trimmed == "parameters:" {
                    in_parameters = true;
                } else if trimmed == "end of parameters"
                    || trimmed == "feature_importances:"
                    || trimmed.starts_with("pandas_categorical:")
                    || trimmed == "parser:"
                {
                    in_parameters = false;
                } else if in_parameters {
                    if trimmed == "[linear_tree: 1]" || trimmed == "[linear_tree: true]" {
                        return Err(ArborError::InvalidData {
                            context: CTX_IMPORT,
                            reason: "LightGBM [linear_tree: 1] models are unsupported".to_string(),
                        });
                    }
                    if trimmed == "[reg_sqrt: 1]" || trimmed == "[reg_sqrt: true]" {
                        return Err(ArborError::InvalidData {
                            context: CTX_IMPORT,
                            reason: "LightGBM [reg_sqrt: 1] post-transform is unsupported"
                                .to_string(),
                        });
                    }
                }
                continue;
            }

            if trimmed.is_empty() {
                continue;
            }
            if trimmed == "end of trees" {
                if let Some(t) = current_tree.take() {
                    raw_trees.push(t);
                }
                in_trailer = true;
                continue;
            }
            if trimmed == "feature_importances:"
                || trimmed == "parameters:"
                || trimmed.starts_with("pandas_categorical:")
            {
                if let Some(t) = current_tree.take() {
                    raw_trees.push(t);
                }
                in_trailer = true;
                in_parameters = trimmed == "parameters:";
                continue;
            }
            if let Some(idx_str) = trimmed.strip_prefix("Tree=") {
                if let Some(t) = current_tree.take() {
                    raw_trees.push(t);
                }
                let parsed_idx =
                    idx_str
                        .trim()
                        .parse::<usize>()
                        .map_err(|_| ArborError::InvalidData {
                            context: CTX_IMPORT,
                            reason: format!("invalid Tree index '{idx_str}'"),
                        })?;
                if parsed_idx != raw_trees.len() {
                    return Err(ArborError::InvalidData {
                        context: CTX_IMPORT,
                        reason: format!(
                            "non-sequential LightGBM Tree index: expected {}, got {parsed_idx}",
                            raw_trees.len()
                        ),
                    });
                }
                current_tree = Some(RawLgbTree::default());
                continue;
            }

            let Some(tree) = current_tree.as_mut() else {
                return Err(ArborError::InvalidData {
                    context: CTX_IMPORT,
                    reason: format!("unexpected line before Tree= block: '{trimmed}'"),
                });
            };
            let Some((key, val)) = trimmed.split_once('=') else {
                return Err(ArborError::InvalidData {
                    context: CTX_IMPORT,
                    reason: format!(
                        "malformed LightGBM tree line (expected key=value): '{trimmed}'"
                    ),
                });
            };
            match key.trim() {
                "num_leaves" => {
                    let v = val
                        .trim()
                        .parse::<usize>()
                        .map_err(|_| ArborError::InvalidData {
                            context: CTX_IMPORT,
                            reason: format!("invalid num_leaves '{val}'"),
                        })?;
                    tree.num_leaves = Some(v);
                }
                "num_cat" => {
                    tree.num_cat =
                        val.trim()
                            .parse::<usize>()
                            .map_err(|_| ArborError::InvalidData {
                                context: CTX_IMPORT,
                                reason: format!("invalid num_cat '{val}'"),
                            })?;
                }
                "is_linear" => match val.trim() {
                    "0" | "false" => tree.is_linear = false,
                    "1" | "true" => tree.is_linear = true,
                    other => {
                        return Err(ArborError::InvalidData {
                            context: CTX_IMPORT,
                            reason: format!("invalid is_linear value '{other}'"),
                        });
                    }
                },
                "leaf_const" | "leaf_coeff" | "leaf_features" => {
                    if !val.trim().is_empty() {
                        tree.has_linear_payload = true;
                    }
                }
                "shrinkage" => {
                    let v = val
                        .trim()
                        .parse::<f64>()
                        .map_err(|_| ArborError::InvalidData {
                            context: CTX_IMPORT,
                            reason: format!("invalid shrinkage '{val}'"),
                        })?;
                    tree.shrinkage = Some(v);
                }
                "split_feature" => {
                    tree.split_feature = parse_i64_list(val, "split_feature")?;
                    tree.has_split_feature = true;
                }
                "split_gain" => {
                    tree.split_gain = parse_f64_list(val, "split_gain")?;
                    tree.has_split_gain = true;
                }
                "threshold" => {
                    tree.threshold = parse_f64_list(val, "threshold")?;
                    tree.has_threshold = true;
                }
                "decision_type" => {
                    tree.decision_type = parse_i64_list(val, "decision_type")?;
                    tree.has_decision_type = true;
                }
                "left_child" => {
                    tree.left_child = parse_i64_list(val, "left_child")?;
                    tree.has_left_child = true;
                }
                "right_child" => {
                    tree.right_child = parse_i64_list(val, "right_child")?;
                    tree.has_right_child = true;
                }
                "leaf_value" => {
                    tree.leaf_value = parse_f64_list(val, "leaf_value")?;
                    tree.has_leaf_value = true;
                }
                "leaf_weight" => {
                    tree.leaf_weight = parse_f64_list(val, "leaf_weight")?;
                    tree.has_leaf_weight = true;
                }
                "leaf_count" => {
                    tree.leaf_count = parse_i64_list(val, "leaf_count")?;
                    tree.has_leaf_count = true;
                }
                "internal_value" => {
                    tree.internal_value = parse_f64_list(val, "internal_value")?;
                    tree.has_internal_value = true;
                }
                "internal_weight" => {
                    tree.internal_weight = parse_f64_list(val, "internal_weight")?;
                    tree.has_internal_weight = true;
                }
                "internal_count" => {
                    tree.internal_count = parse_i64_list(val, "internal_count")?;
                    tree.has_internal_count = true;
                }
                "cat_boundaries" => {
                    tree.cat_boundaries = parse_usize_list(val, "cat_boundaries")?;
                    tree.has_cat_boundaries = true;
                }
                "cat_threshold" => {
                    tree.cat_threshold = parse_u32_list(val, "cat_threshold")?;
                    tree.has_cat_threshold = true;
                }
                _ => {}
            }
        }
        if let Some(t) = current_tree.take() {
            raw_trees.push(t);
        }

        if !raw_trees.len().is_multiple_of(num_outputs) {
            return Err(ArborError::InvalidData {
                context: CTX_IMPORT,
                reason: format!(
                    "LightGBM tree count ({}) is not a multiple of num_outputs ({num_outputs})",
                    raw_trees.len()
                ),
            });
        }

        let leaf_scale = if average_output {
            let num_iterations = raw_trees.len() / num_outputs;
            if num_iterations == 0 {
                return Err(ArborError::InvalidData {
                    context: CTX_IMPORT,
                    reason: "LightGBM average_output model requires at least 1 boosting iteration"
                        .to_string(),
                });
            }
            1.0 / (num_iterations as f64)
        } else {
            1.0
        };

        let mut trees = Vec::with_capacity(raw_trees.len());
        for (tree_idx, raw) in raw_trees.iter().enumerate() {
            trees.push(build_flat_tree_from_lgb(
                raw, tree_idx, n_features, leaf_scale,
            )?);
        }

        TreeEnsemble::try_new(n_features, vec![0.0; num_outputs], post_transform, trees)
    }

    /// Exports this [`TreeEnsemble`] to LightGBM `v4` text model format (`.txt`).
    ///
    /// Bakes [`TreeEnsemble::base_scores`] into iteration 0 leaves (or synthesizes `num_outputs`
    /// 1-leaf bias stumps when empty), formats exact byte-accurate `tree_sizes`, emits all
    /// mandatory LightGBM C++ header keys, materializes scalar (`leaf_vector_dim == 1`)
    /// [`crate::tree::ObliviousTree`] ensembles losslessly via [`crate::tree::ObliviousTree::to_flat_tree`],
    /// and transforms categorical/strict-`<` splits cleanly.
    ///
    /// Fails closed with [`ArborError::InvalidData`] for vector-leaf ensembles
    /// (`leaf_vector_dim > 1`), since LightGBM `.txt` does not support multi-output vector leaves.
    pub fn to_lightgbm_text(&self) -> Result<String> {
        if self.leaf_vector_dim() != 1 {
            return Err(ArborError::InvalidData {
                context: CTX_EXPORT,
                reason: format!(
                    "vector-leaf ensemble (leaf_vector_dim={}) is not supported for LightGBM text export",
                    self.leaf_vector_dim()
                ),
            });
        }
        let num_outputs = self.num_outputs();
        let (num_class, objective) = match (num_outputs, self.post_transform()) {
            (1, PostTransform::Identity) => (1usize, "regression".to_string()),
            (1, PostTransform::Sigmoid) => (1usize, "binary sigmoid:1".to_string()),
            (1, PostTransform::Exp) => (1usize, "poisson".to_string()),
            (k, PostTransform::Sigmoid) if k >= 3 => {
                (k, format!("multiclassova num_class:{k} sigmoid:1"))
            }
            (k, PostTransform::Softmax) if k >= 3 => (k, format!("multiclass num_class:{k}")),
            (k, pt) => {
                return Err(ArborError::InvalidData {
                    context: CTX_EXPORT,
                    reason: format!(
                        "unsupported (num_outputs={k}, post_transform={pt:?}) combination for LightGBM text export"
                    ),
                });
            }
        };

        if !self.num_trees().is_multiple_of(num_outputs) {
            return Err(ArborError::InvalidData {
                context: CTX_EXPORT,
                reason: format!(
                    "num_trees ({}) must be a multiple of num_outputs ({num_outputs}) for LightGBM export",
                    self.num_trees()
                ),
            });
        }

        let mut tree_blocks: Vec<String> = Vec::new();
        if self.num_trees() == 0 {
            for (k, &base) in self.base_scores().iter().enumerate() {
                tree_blocks.push(format_lgb_stump_block(k, base, None)?);
            }
        } else {
            tree_blocks.reserve(self.num_trees());
            match self.tree_storage() {
                EnsembleTrees::Flat(trees) => {
                    for (t_idx, tree) in trees.iter().enumerate() {
                        let bias = if t_idx < num_outputs {
                            self.base_scores()[t_idx]
                        } else {
                            0.0
                        };
                        tree_blocks.push(format_lgb_tree_block(t_idx, tree, bias)?);
                    }
                }
                EnsembleTrees::Oblivious(trees) => {
                    for (t_idx, otree) in trees.iter().enumerate() {
                        let bias = if t_idx < num_outputs {
                            self.base_scores()[t_idx]
                        } else {
                            0.0
                        };
                        let flat = otree.to_flat_tree()?;
                        tree_blocks.push(format_lgb_tree_block(t_idx, &flat, bias)?);
                    }
                }
            }
        }

        let n_features = self.n_features();
        let mut out = String::new();
        out.push_str("tree\n");
        out.push_str("version=v4\n");
        let _ = writeln!(out, "num_class={num_class}");
        let _ = writeln!(out, "num_tree_per_iteration={num_outputs}");
        out.push_str("label_index=0\n");
        let _ = writeln!(out, "max_feature_idx={}", n_features - 1);
        let _ = writeln!(out, "objective={objective}");

        out.push_str("feature_names=");
        for f in 0..n_features {
            if f > 0 {
                out.push(' ');
            }
            let _ = write!(out, "Column_{f}");
        }
        out.push('\n');

        out.push_str("feature_infos=");
        for f in 0..n_features {
            if f > 0 {
                out.push(' ');
            }
            out.push_str("none");
        }
        out.push('\n');

        out.push_str("tree_sizes=");
        for (idx, block) in tree_blocks.iter().enumerate() {
            if idx > 0 {
                out.push(' ');
            }
            let _ = write!(out, "{}", block.len());
        }
        out.push_str("\n\n");

        for block in &tree_blocks {
            out.push_str(block);
        }
        out.push_str("end of trees\n");
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::RowMajorView;

    fn sample_ova_ensemble(num_classes: usize) -> TreeEnsemble {
        let mut trees = Vec::with_capacity(num_classes * 2);
        for iter in 0..2 {
            for k in 0..num_classes {
                let sign = if (iter + k) % 2 == 0 { 1.0 } else { -1.0 };
                let nodes = [
                    TreeNode::numerical_split(
                        (k % 3) as u32,
                        0.25 * (k as f64) - 0.5,
                        1,
                        2,
                        k % 2 == 0,
                        0,
                    ),
                    TreeNode::leaf(sign * (0.2 + 0.1 * k as f64), 0, 1),
                    TreeNode::leaf(-sign * (0.15 + 0.05 * iter as f64), 1, 1),
                ];
                trees.push(FlatTree::try_new(3, &nodes, None, Vec::new()).unwrap());
            }
        }
        let base_scores: Vec<f64> = (0..num_classes).map(|k| -0.4 + 0.25 * (k as f64)).collect();
        TreeEnsemble::try_new(3, base_scores, PostTransform::Sigmoid, trees).unwrap()
    }

    #[test]
    fn multiclassova_lightgbm_text_roundtrip_and_prediction_parity() {
        for k in [3usize, 4usize] {
            let ens = sample_ova_ensemble(k);
            let txt = ens.to_lightgbm_text().unwrap();
            assert!(
                txt.contains(&format!("num_class={k}\n")),
                "missing num_class={k} in:\n{txt}"
            );
            assert!(
                txt.contains(&format!("num_tree_per_iteration={k}\n")),
                "missing num_tree_per_iteration={k}"
            );
            assert!(
                txt.contains(&format!(
                    "objective=multiclassova num_class:{k} sigmoid:1\n"
                )),
                "missing multiclassova objective in:\n{txt}"
            );

            let decoded = TreeEnsemble::from_lightgbm_text(&txt).unwrap();
            assert_eq!(decoded.n_features(), ens.n_features());
            assert_eq!(decoded.num_outputs(), k);
            assert_eq!(decoded.post_transform(), PostTransform::Sigmoid);
            assert_eq!(decoded.num_trees(), ens.num_trees());

            let rows = [
                -1.0_f64,
                0.0,
                1.0,
                0.25,
                -0.25,
                f64::NAN,
                f64::NAN,
                0.5,
                -0.5,
                2.0,
                -2.0,
                0.0,
            ];
            let view = RowMajorView::try_new(&rows, 4, 3).unwrap();
            for raw_margin in [true, false] {
                let mut orig_out = vec![0.0_f64; 4 * k];
                let mut dec_out = vec![0.0_f64; 4 * k];
                ens.predict_row_major_f64_seq_into(view, raw_margin, &mut orig_out)
                    .unwrap();
                decoded
                    .predict_row_major_f64_seq_into(view, raw_margin, &mut dec_out)
                    .unwrap();
                for (i, (&g, &e)) in dec_out.iter().zip(&orig_out).enumerate() {
                    let diff = (g - e).abs();
                    assert!(
                        diff <= 1e-13,
                        "multiclassova k={k} raw={raw_margin} idx={i}: got={g}, exp={e}, diff={diff:e}"
                    );
                }
            }
        }

        // Empty (0-tree) multi-output Sigmoid ensemble synthesizes k bias stumps and round-trips.
        let empty_ova =
            TreeEnsemble::try_empty(2, vec![-0.5, 0.0, 0.75], PostTransform::Sigmoid).unwrap();
        let empty_txt = empty_ova.to_lightgbm_text().unwrap();
        assert!(empty_txt.contains("objective=multiclassova num_class:3 sigmoid:1\n"));
        let dec_empty = TreeEnsemble::from_lightgbm_text(&empty_txt).unwrap();
        assert_eq!(dec_empty.num_outputs(), 3);
        assert_eq!(dec_empty.post_transform(), PostTransform::Sigmoid);
        let mut orig_row = [0.0_f64; 3];
        let mut dec_row = [0.0_f64; 3];
        empty_ova
            .predict_row_f64_into(&[0.0, 0.0], &mut orig_row)
            .unwrap();
        dec_empty
            .predict_row_f64_into(&[0.0, 0.0], &mut dec_row)
            .unwrap();
        for (g, e) in dec_row.iter().zip(&orig_row) {
            assert!((g - e).abs() <= 1e-13);
        }
    }

    #[test]
    fn multiclassova_lightgbm_aliases_and_rejection_guards() {
        let make_model = |num_class: usize, ntpi: usize, obj: &str| {
            let mut s = format!(
                "tree\n\
                 version=v4\n\
                 num_class={num_class}\n\
                 num_tree_per_iteration={ntpi}\n\
                 label_index=0\n\
                 max_feature_idx=1\n\
                 objective={obj}\n\
                 feature_names=f0 f1\n\
                 feature_infos=none none\n\n"
            );
            for t in 0..ntpi {
                let _ = writeln!(
                    s,
                    "Tree={t}\nnum_leaves=1\nnum_cat=0\nleaf_value=0.{t}\nis_linear=0\nshrinkage=1\n"
                );
            }
            s.push_str("end of trees\n");
            s
        };

        // Valid aliases & modifiers.
        for obj in [
            "multiclassova",
            "multiclassova num_class:3",
            "multiclassova num_class:3 sigmoid:1",
            "multiclassova num_class:3 sigmoid:1.0",
            "multiclass_ova num_class:3 sigmoid:1",
            "ova num_class:3",
            "ovr sigmoid:1",
        ] {
            let ens = TreeEnsemble::from_lightgbm_text(&make_model(3, 3, obj)).unwrap();
            assert_eq!(ens.num_outputs(), 3);
            assert_eq!(ens.post_transform(), PostTransform::Sigmoid);
        }

        // Invalid num_class / sigmoid modifiers / arity < 3.
        for (nc, ntpi, obj) in [
            (1, 1, "multiclassova"),
            (2, 1, "multiclassova"),
            (3, 3, "multiclassova num_class:4 sigmoid:1"),
            (3, 3, "multiclassova num_class:abc"),
            (3, 3, "multiclassova num_class:3 sigmoid:0.5"),
            (3, 3, "multiclassova num_class:3 sigmoid:2.0"),
            (3, 3, "multiclassova num_class:3 sigmoid:nan"),
            (3, 3, "ovr sigmoid:0"),
        ] {
            assert!(
                TreeEnsemble::from_lightgbm_text(&make_model(nc, ntpi, obj)).is_err(),
                "expected error for nc={nc}, ntpi={ntpi}, obj='{obj}'"
            );
        }
    }
}
