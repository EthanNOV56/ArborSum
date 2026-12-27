//! Cache-aligned flat decision-tree intermediate representation and ensemble container.
//!
//! Hot traversal state lives in 32-byte aligned [`TreeNode`] entries (two nodes per 64-byte
//! cache line) stored inside a 64-byte aligned [`AlignedVec`], while cold training and
//! interpretability metadata (`sum_hess`, `base_value`, `split_gain`, `sample_count`, `parent`)
//! is kept in an optional parallel [`TreeNodeStat`] slice.

#![deny(unsafe_code)]

use crate::arena::AlignedVec;
use crate::binning::canonicalize_f64;
use crate::dataset::validate_finite_slice_f64;
use crate::error::{ArborError, Result};

/// Maximum supported oblivious (symmetric) decision-tree depth (`2^16 = 65,536` leaves).
pub const MAX_OBLIVIOUS_DEPTH: usize = 16;

/// Sentinel stored in [`TreeNode::left_child`] identifying a leaf node, and in
/// [`TreeNodeStat::parent`] identifying root node `0`.
pub const LEAF_NODE_INDEX: u32 = u32::MAX;

/// Bitflag in [`TreeNode::flags`]: node is a terminal leaf.
pub const NODE_FLAG_IS_LEAF: u8 = 0x01;

/// Bitflag in [`TreeNode::flags`]: missing (`NaN` / unseen category) routes to `left_child`.
pub const NODE_FLAG_DEFAULT_LEFT: u8 = 0x02;

/// Bitflag in [`TreeNode::flags`]: split uses [`FlatTree::cat_bitsets`] instead of
/// `fval <= threshold`.
pub const NODE_FLAG_CATEGORICAL: u8 = 0x04;

/// Bitflag in [`TreeNode::flags`]: numerical split uses strict `fval < threshold` (XGBoost)
/// instead of `fval <= threshold` (`0x08`). Valid ONLY on numerical internal nodes.
pub const NODE_FLAG_STRICT_LT: u8 = 0x08;

/// Bitflag in [`TreeNode::flags`]: numerical split treats `|fval| <= 1e-35_f32 as f64` (as well
/// as `NaN`) as missing (`0x10`, LightGBM `MissingType::Zero`). Valid ONLY on numerical internal
/// nodes.
pub const NODE_FLAG_ZERO_AS_MISSING: u8 = 0x10;

/// Bitflag in [`TreeNode::flags`]: categorical split bitset encodes the **right-going** category
/// set (`0x20`, XGBoost `kCategorical`), where `NaN` routes via `default_left` and every
/// non-`NaN` integer outside the right-going bitset (including `< 0` and `>= 64 * words`)
/// routes to `left_child`. Valid ONLY when `NODE_FLAG_CATEGORICAL` is also set.
pub const NODE_FLAG_CAT_RIGHT_BITSET: u8 = 0x20;

/// Exact LightGBM `kZeroThreshold` (`1e-35f` widened to `f64`).
pub const LGB_ZERO_AS_MISSING_THRESHOLD: f64 = 1e-35_f32 as f64;

/// Bitmask of all extended routing flags requiring extended inference semantics (`0x38`).
const NODE_FLAGS_EXTENDED_MASK: u8 =
    NODE_FLAG_STRICT_LT | NODE_FLAG_ZERO_AS_MISSING | NODE_FLAG_CAT_RIGHT_BITSET;

/// Bitmask of all valid [`TreeNode::flags`] bits (`0x3F`).
const NODE_FLAGS_KNOWN_MASK: u8 =
    NODE_FLAG_IS_LEAF | NODE_FLAG_DEFAULT_LEFT | NODE_FLAG_CATEGORICAL | NODE_FLAGS_EXTENDED_MASK;

/// Hot cache-aligned flat decision-tree node (`32` bytes; exact 2 nodes per 64-byte cache line).
///
/// Cold training and interpretability metadata (`sum_hess`, `base_value`, `split_gain`,
/// `sample_count`, `parent`) lives in the parallel [`FlatTree::stats`] slice so hot inference
/// touches only 32 bytes per traversed tree level.
#[repr(C, align(32))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TreeNode {
    /// Numerical split threshold (`fval <= threshold_or_value` -> left) for numerical internal
    /// nodes, `0.0` for categorical internal nodes, or final shrunk leaf value for leaf nodes.
    pub threshold_or_value: f64,
    /// Left child index in [`FlatTree::nodes`], or [`LEAF_NODE_INDEX`] (`u32::MAX`) for leaves.
    pub left_child: u32,
    /// Right child index in [`FlatTree::nodes`] for internal nodes, or dense `0..num_leaves`
    /// leaf identifier for leaf nodes.
    pub right_child_or_leaf_id: u32,
    /// Zero-based feature index (`0..n_features`) for internal nodes (`0` for leaves).
    pub feature: u32,
    /// Start index into [`FlatTree::cat_bitsets`] (`u64` words) for categorical splits (`0` otherwise).
    pub cat_bitset_offset: u32,
    /// Word length in [`FlatTree::cat_bitsets`] for categorical splits (`0` otherwise).
    pub cat_bitset_words: u16,
    /// Packed `NODE_FLAG_*` bits.
    pub flags: u8,
    /// Node depth from root (`0` at root, saturating at `u8::MAX`).
    pub depth: u8,
    /// Reserved zero-initialized field for codec and forest extensions (`0`).
    pub reserved: u32,
}

const _: () = {
    assert!(core::mem::size_of::<TreeNode>() == 32);
    assert!(core::mem::align_of::<TreeNode>() == 32);
    assert!(core::mem::offset_of!(TreeNode, threshold_or_value) == 0);
    assert!(core::mem::offset_of!(TreeNode, left_child) == 8);
    assert!(core::mem::offset_of!(TreeNode, right_child_or_leaf_id) == 12);
    assert!(core::mem::offset_of!(TreeNode, feature) == 16);
    assert!(core::mem::offset_of!(TreeNode, cat_bitset_offset) == 20);
    assert!(core::mem::offset_of!(TreeNode, cat_bitset_words) == 24);
    assert!(core::mem::offset_of!(TreeNode, flags) == 26);
    assert!(core::mem::offset_of!(TreeNode, depth) == 27);
    assert!(core::mem::offset_of!(TreeNode, reserved) == 28);
};

impl TreeNode {
    /// Bitflag in [`TreeNode::flags`]: numerical split uses strict `fval < threshold` (`0x08`).
    pub const FLAG_STRICT_LT: u8 = NODE_FLAG_STRICT_LT;

    /// Bitflag in [`TreeNode::flags`]: numerical split treats `|fval| <= 1e-35_f32 as f64`
    /// as missing (`0x10`, LightGBM `MissingType::Zero`).
    pub const FLAG_ZERO_AS_MISSING: u8 = NODE_FLAG_ZERO_AS_MISSING;

    /// Bitflag in [`TreeNode::flags`]: categorical split bitset encodes the right-going category
    /// set (`0x20`, XGBoost `kCategorical`).
    pub const FLAG_CAT_RIGHT_BITSET: u8 = NODE_FLAG_CAT_RIGHT_BITSET;

    /// Exact LightGBM `kZeroThreshold` (`1e-35f` widened to `f64`).
    pub const LGB_ZERO_THRESHOLD: f64 = LGB_ZERO_AS_MISSING_THRESHOLD;

    /// Constructs a terminal leaf node with finite prediction `value`, dense `leaf_id` in
    /// `0..num_leaves`, and topological `depth` (saturating at `u8::MAX`).
    #[inline]
    pub const fn leaf(value: f64, leaf_id: u32, depth: u8) -> Self {
        Self {
            threshold_or_value: value,
            left_child: LEAF_NODE_INDEX,
            right_child_or_leaf_id: leaf_id,
            feature: 0,
            cat_bitset_offset: 0,
            cat_bitset_words: 0,
            flags: NODE_FLAG_IS_LEAF,
            depth,
            reserved: 0,
        }
    }

    /// Constructs a numerical internal split node (`fval <= threshold` routes left; `NaN` routes
    /// left iff `default_left`).
    #[inline]
    pub const fn numerical_split(
        feature: u32,
        threshold: f64,
        left_child: u32,
        right_child: u32,
        default_left: bool,
        depth: u8,
    ) -> Self {
        let flags = if default_left {
            NODE_FLAG_DEFAULT_LEFT
        } else {
            0
        };
        Self {
            threshold_or_value: threshold,
            left_child,
            right_child_or_leaf_id: right_child,
            feature,
            cat_bitset_offset: 0,
            cat_bitset_words: 0,
            flags,
            depth,
            reserved: 0,
        }
    }

    /// Constructs a numerical internal split node with explicit extended routing flags.
    ///
    /// - `strict_lt`: uses `fval < threshold` (XGBoost) instead of `fval <= threshold`.
    /// - `zero_as_missing`: treats `|fval| <= 1e-35_f32 as f64` (as well as `NaN`) as missing
    ///   (LightGBM `MissingType::Zero`).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub const fn numerical_split_with_flags(
        feature: u32,
        threshold: f64,
        left_child: u32,
        right_child: u32,
        default_left: bool,
        strict_lt: bool,
        zero_as_missing: bool,
        depth: u8,
    ) -> Self {
        let mut flags = 0u8;
        if default_left {
            flags |= NODE_FLAG_DEFAULT_LEFT;
        }
        if strict_lt {
            flags |= NODE_FLAG_STRICT_LT;
        }
        if zero_as_missing {
            flags |= NODE_FLAG_ZERO_AS_MISSING;
        }
        Self {
            threshold_or_value: threshold,
            left_child,
            right_child_or_leaf_id: right_child,
            feature,
            cat_bitset_offset: 0,
            cat_bitset_words: 0,
            flags,
            depth,
            reserved: 0,
        }
    }

    /// Constructs a categorical internal split node referencing
    /// `cat_bitsets[cat_bitset_offset .. cat_bitset_offset + cat_bitset_words]`.
    #[inline]
    pub const fn categorical_split(
        feature: u32,
        cat_bitset_offset: u32,
        cat_bitset_words: u16,
        left_child: u32,
        right_child: u32,
        default_left: bool,
        depth: u8,
    ) -> Self {
        let flags = NODE_FLAG_CATEGORICAL
            | if default_left {
                NODE_FLAG_DEFAULT_LEFT
            } else {
                0
            };
        Self {
            threshold_or_value: 0.0,
            left_child,
            right_child_or_leaf_id: right_child,
            feature,
            cat_bitset_offset,
            cat_bitset_words,
            flags,
            depth,
            reserved: 0,
        }
    }

    /// Constructs a categorical internal split node using right-going bitset semantics
    /// (`FLAG_CAT_RIGHT_BITSET`, XGBoost `kCategorical`), where categories present in the
    /// bitset route to `right_child`, every non-`NaN` integer outside the bitset routes to
    /// `left_child`, and `NaN` routes via `default_left`.
    #[inline]
    pub const fn categorical_split_right_bitset(
        feature: u32,
        cat_bitset_offset: u32,
        cat_bitset_words: u16,
        left_child: u32,
        right_child: u32,
        default_left: bool,
        depth: u8,
    ) -> Self {
        let flags = NODE_FLAG_CATEGORICAL
            | NODE_FLAG_CAT_RIGHT_BITSET
            | if default_left {
                NODE_FLAG_DEFAULT_LEFT
            } else {
                0
            };
        Self {
            threshold_or_value: 0.0,
            left_child,
            right_child_or_leaf_id: right_child,
            feature,
            cat_bitset_offset,
            cat_bitset_words,
            flags,
            depth,
            reserved: 0,
        }
    }

    /// Returns `true` if this node is a terminal leaf.
    #[inline]
    pub const fn is_leaf(&self) -> bool {
        (self.flags & NODE_FLAG_IS_LEAF) != 0
    }

    /// Returns `true` if missing (`NaN` / unseen category) values route to `left_child`.
    #[inline]
    pub const fn default_left(&self) -> bool {
        (self.flags & NODE_FLAG_DEFAULT_LEFT) != 0
    }

    /// Returns `true` if this internal node evaluates a categorical bitset split.
    #[inline]
    pub const fn is_categorical(&self) -> bool {
        (self.flags & NODE_FLAG_CATEGORICAL) != 0
    }

    /// Returns `true` if this numerical internal node uses strict `fval < threshold` comparison.
    #[inline]
    pub const fn is_strict_lt(&self) -> bool {
        (self.flags & NODE_FLAG_STRICT_LT) != 0
    }

    /// Returns `true` if this numerical internal node treats `|fval| <= 1e-35_f32 as f64`
    /// (in addition to `NaN`) as missing.
    #[inline]
    pub const fn is_zero_as_missing(&self) -> bool {
        (self.flags & NODE_FLAG_ZERO_AS_MISSING) != 0
    }

    /// Returns `true` if this categorical internal node encodes the right-going category set.
    #[inline]
    pub const fn is_cat_right_bitset(&self) -> bool {
        (self.flags & NODE_FLAG_CAT_RIGHT_BITSET) != 0
    }

    /// Returns `true` if this node sets any extended routing flag
    /// ([`Self::FLAG_STRICT_LT`], [`Self::FLAG_ZERO_AS_MISSING`], or
    /// [`Self::FLAG_CAT_RIGHT_BITSET`]).
    #[inline]
    pub const fn has_extended_routing(&self) -> bool {
        (self.flags & NODE_FLAGS_EXTENDED_MASK) != 0
    }

    /// Returns the leaf prediction value (valid when [`Self::is_leaf`] is `true`).
    #[inline]
    pub const fn leaf_value(&self) -> f64 {
        self.threshold_or_value
    }

    /// Returns the numerical split threshold (valid for numerical internal nodes).
    #[inline]
    pub const fn threshold(&self) -> f64 {
        self.threshold_or_value
    }

    /// Returns the dense leaf identifier in `0..num_leaves` (valid when [`Self::is_leaf`] is `true`).
    #[inline]
    pub const fn leaf_id(&self) -> u32 {
        self.right_child_or_leaf_id
    }

    /// Returns the right child node index (valid when [`Self::is_leaf`] is `false`).
    #[inline]
    pub const fn right_child(&self) -> u32 {
        self.right_child_or_leaf_id
    }
}

/// Cold per-node training, serialization, and Exact/Linear TreeSHAP metadata.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TreeNodeStat {
    /// Hessian sum (GBDT cover) or weighted sample count reaching this node (`>= 0.0`).
    pub sum_hess: f64,
    /// Unsplit node prediction weight (shrunk by `learning_rate`; equals `leaf_value` on leaves).
    pub base_value: f64,
    /// Pre-threshold split loss reduction `-2 * delta_obj` (`0.0` for leaves).
    pub split_gain: f64,
    /// Exact training sample count reaching this node (`>= 1`).
    pub sample_count: u32,
    /// Parent node index in [`FlatTree::nodes`] ([`LEAF_NODE_INDEX`] for root node `0`).
    pub parent: u32,
}

/// Prediction space link transformation applied by [`TreeEnsemble`] after summing raw tree margins.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PostTransform {
    /// Raw margin output (regression, ranking).
    #[default]
    Identity,
    /// Logistic sigmoid `1 / (1 + exp(-margin))` (`BinaryLogLoss` with `num_outputs == 1`, or
    /// `MulticlassOva` with `num_outputs >= 3`).
    Sigmoid,
    /// Overflow-safe exponential inverse link `exp(clamp(margin, -500.0, 500.0))`
    /// (`Poisson`, `Tweedie`, `num_outputs == 1`).
    Exp,
    /// Row-wise normalized softmax across `num_outputs >= 3` (`MulticlassSoftmax`).
    Softmax,
}

/// Summary extracted during [`validate_flat_tree_parts`].
struct ValidatedTreeMeta {
    num_leaves: u32,
    max_depth: u32,
    has_categorical: bool,
    has_extended_routing: bool,
    has_strict_lt: bool,
    has_le_numerical: bool,
    has_zero_as_missing: bool,
    leaf_node_indices: Vec<u32>,
}

/// Validates all structural, topological, numerical, categorical, and metadata invariants of a
/// flat decision tree before constructing [`FlatTree`].
fn validate_flat_tree_parts(
    n_features: usize,
    nodes: &[TreeNode],
    stats: Option<&[TreeNodeStat]>,
    cat_bitsets: &[u64],
) -> Result<ValidatedTreeMeta> {
    const CTX: &str = "FlatTree::try_new";

    if n_features == 0 {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: "n_features must be >= 1, got 0".to_string(),
        });
    }
    if u32::try_from(n_features).is_err() {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("n_features ({n_features}) exceeds u32::MAX"),
        });
    }
    if nodes.is_empty() {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: "nodes must be non-empty".to_string(),
        });
    }
    if u32::try_from(nodes.len()).is_err() {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("nodes.len() ({}) exceeds u32::MAX", nodes.len()),
        });
    }
    if nodes.len().is_multiple_of(2) {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!(
                "full binary tree node count must be odd (2 * num_leaves - 1), got {}",
                nodes.len()
            ),
        });
    }
    if let Some(s) = stats
        && s.len() != nodes.len()
    {
        return Err(ArborError::ShapeMismatch {
            context: "FlatTree::stats",
            expected: nodes.len(),
            actual: s.len(),
        });
    }

    let n_nodes = nodes.len();
    let expected_num_leaves = n_nodes.div_ceil(2);
    let mut parent_of = vec![LEAF_NODE_INDEX; n_nodes];
    let mut true_depth = vec![0u32; n_nodes];
    let mut leaf_node_indices = vec![LEAF_NODE_INDEX; expected_num_leaves];

    let mut leaf_count = 0usize;
    let mut max_depth = 0u32;
    let mut has_categorical = false;
    let mut has_extended_routing = false;
    let mut has_strict_lt = false;
    let mut has_le_numerical = false;
    let mut has_zero_as_missing = false;

    for (idx, node) in nodes.iter().enumerate() {
        if idx > 0 && parent_of[idx] == LEAF_NODE_INDEX {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("node {idx} is unreachable from root 0 (in-degree 0)"),
            });
        }

        if (node.flags & !NODE_FLAGS_KNOWN_MASK) != 0 {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("node {idx} has unknown flag bits: 0x{:02x}", node.flags),
            });
        }
        if node.reserved != 0 {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("node {idx} reserved field must be 0, got {}", node.reserved),
            });
        }

        let depth = true_depth[idx];
        let expected_u8_depth = depth.min(u32::from(u8::MAX)) as u8;
        if node.depth != expected_u8_depth {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "node {idx} depth mismatch: expected {expected_u8_depth}, got {}",
                    node.depth
                ),
            });
        }
        if depth > max_depth {
            max_depth = depth;
        }

        if node.is_leaf() {
            if node.flags != NODE_FLAG_IS_LEAF {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "leaf node {idx} must not set split flags (flags=0x{:02x})",
                        node.flags
                    ),
                });
            }
            if node.left_child != LEAF_NODE_INDEX {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "leaf node {idx} must have left_child == LEAF_NODE_INDEX, got {}",
                        node.left_child
                    ),
                });
            }
            if node.feature != 0 || node.cat_bitset_offset != 0 || node.cat_bitset_words != 0 {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!("leaf node {idx} must have zero feature and cat_bitset fields"),
                });
            }
            if !node.threshold_or_value.is_finite() {
                return Err(ArborError::InvalidFloat {
                    context: "FlatTree::leaf_value",
                    index: idx,
                    value: node.threshold_or_value,
                });
            }
            let leaf_id = node.right_child_or_leaf_id as usize;
            if leaf_id >= expected_num_leaves {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "leaf node {idx} has out-of-range leaf_id {leaf_id} for num_leaves={expected_num_leaves}"
                    ),
                });
            }
            if leaf_node_indices[leaf_id] != LEAF_NODE_INDEX {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!("duplicate leaf_id {leaf_id} at node {idx}"),
                });
            }
            leaf_node_indices[leaf_id] = idx as u32;
            leaf_count += 1;
        } else {
            let feat = node.feature as usize;
            if feat >= n_features {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "internal node {idx} feature index {feat} out of bounds for n_features={n_features}"
                    ),
                });
            }

            let idx_u32 = idx as u32;
            let lc = node.left_child;
            let rc = node.right_child_or_leaf_id;
            if lc == LEAF_NODE_INDEX || lc <= idx_u32 || (lc as usize) >= n_nodes {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "internal node {idx} has invalid left_child {lc} (must satisfy {idx} < child < {n_nodes})"
                    ),
                });
            }
            if rc == LEAF_NODE_INDEX || rc <= idx_u32 || (rc as usize) >= n_nodes {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "internal node {idx} has invalid right_child {rc} (must satisfy {idx} < child < {n_nodes})"
                    ),
                });
            }
            if lc == rc {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "internal node {idx} left_child and right_child must be distinct (both {lc})"
                    ),
                });
            }

            let lc_usize = lc as usize;
            let rc_usize = rc as usize;
            if parent_of[lc_usize] != LEAF_NODE_INDEX {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "node {lc_usize} has multiple parents ({} and {idx})",
                        parent_of[lc_usize]
                    ),
                });
            }
            if parent_of[rc_usize] != LEAF_NODE_INDEX {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "node {rc_usize} has multiple parents ({} and {idx})",
                        parent_of[rc_usize]
                    ),
                });
            }
            let child_depth = depth
                .checked_add(1)
                .ok_or_else(|| ArborError::InvalidData {
                    context: CTX,
                    reason: format!("tree depth overflow at internal node {idx}"),
                })?;
            parent_of[lc_usize] = idx_u32;
            parent_of[rc_usize] = idx_u32;
            true_depth[lc_usize] = child_depth;
            true_depth[rc_usize] = child_depth;

            if node.is_categorical() {
                has_categorical = true;
                if (node.flags & (NODE_FLAG_STRICT_LT | NODE_FLAG_ZERO_AS_MISSING)) != 0 {
                    return Err(ArborError::InvalidData {
                        context: CTX,
                        reason: format!(
                            "categorical node {idx} must not set numerical-only flags (flags=0x{:02x})",
                            node.flags
                        ),
                    });
                }
                if node.threshold_or_value.is_nan() || node.threshold_or_value != 0.0 {
                    return Err(ArborError::InvalidData {
                        context: CTX,
                        reason: format!(
                            "categorical node {idx} must have threshold_or_value == 0.0, got {}",
                            node.threshold_or_value
                        ),
                    });
                }
                if node.cat_bitset_words == 0 {
                    return Err(ArborError::InvalidData {
                        context: CTX,
                        reason: format!(
                            "categorical node {idx} must have cat_bitset_words >= 1, got 0"
                        ),
                    });
                }
                let offset = usize::try_from(node.cat_bitset_offset).map_err(|_| {
                    ArborError::InvalidData {
                        context: CTX,
                        reason: format!("categorical node {idx} cat_bitset_offset overflows usize"),
                    }
                })?;
                let words = usize::from(node.cat_bitset_words);
                let end = offset
                    .checked_add(words)
                    .ok_or_else(|| ArborError::InvalidData {
                        context: CTX,
                        reason: format!(
                            "categorical node {idx} cat_bitset range ({offset} + {words}) overflows usize"
                        ),
                    })?;
                if end > cat_bitsets.len() {
                    return Err(ArborError::InvalidData {
                        context: CTX,
                        reason: format!(
                            "categorical node {idx} cat_bitset range {offset}..{end} exceeds cat_bitsets.len() ({})",
                            cat_bitsets.len()
                        ),
                    });
                }
            } else {
                if (node.flags & NODE_FLAG_CAT_RIGHT_BITSET) != 0 {
                    return Err(ArborError::InvalidData {
                        context: CTX,
                        reason: format!(
                            "numerical node {idx} must not set categorical-only flag FLAG_CAT_RIGHT_BITSET (flags=0x{:02x})",
                            node.flags
                        ),
                    });
                }
                if node.threshold_or_value.is_nan() || node.threshold_or_value == f64::NEG_INFINITY
                {
                    return Err(ArborError::InvalidFloat {
                        context: "FlatTree::threshold",
                        index: idx,
                        value: node.threshold_or_value,
                    });
                }
                if node.cat_bitset_offset != 0 || node.cat_bitset_words != 0 {
                    return Err(ArborError::InvalidData {
                        context: CTX,
                        reason: format!(
                            "numerical node {idx} must have zero cat_bitset_offset and cat_bitset_words"
                        ),
                    });
                }
                if node.is_strict_lt() {
                    has_strict_lt = true;
                } else {
                    has_le_numerical = true;
                }
                if node.is_zero_as_missing() {
                    has_zero_as_missing = true;
                }
            }
            has_extended_routing |= node.has_extended_routing();
        }
    }

    if leaf_count != expected_num_leaves {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!(
                "tree leaf count mismatch: expected {expected_num_leaves} for {n_nodes} nodes, got {leaf_count}"
            ),
        });
    }

    if let Some(s) = stats {
        for (idx, stat) in s.iter().enumerate() {
            if !stat.sum_hess.is_finite() {
                return Err(ArborError::InvalidFloat {
                    context: "FlatTree::stats.sum_hess",
                    index: idx,
                    value: stat.sum_hess,
                });
            }
            if stat.sum_hess < 0.0 {
                return Err(ArborError::InvalidData {
                    context: "FlatTree::stats",
                    reason: format!("node {idx} sum_hess must be >= 0.0, got {}", stat.sum_hess),
                });
            }
            if !stat.base_value.is_finite() {
                return Err(ArborError::InvalidFloat {
                    context: "FlatTree::stats.base_value",
                    index: idx,
                    value: stat.base_value,
                });
            }
            if !stat.split_gain.is_finite() {
                return Err(ArborError::InvalidFloat {
                    context: "FlatTree::stats.split_gain",
                    index: idx,
                    value: stat.split_gain,
                });
            }
            if stat.split_gain < 0.0 {
                return Err(ArborError::InvalidData {
                    context: "FlatTree::stats",
                    reason: format!(
                        "node {idx} split_gain must be >= 0.0, got {}",
                        stat.split_gain
                    ),
                });
            }
            if nodes[idx].is_leaf() && stat.split_gain != 0.0 {
                return Err(ArborError::InvalidData {
                    context: "FlatTree::stats",
                    reason: format!(
                        "leaf node {idx} split_gain must be 0.0, got {}",
                        stat.split_gain
                    ),
                });
            }
            if stat.sample_count == 0 {
                return Err(ArborError::InvalidData {
                    context: "FlatTree::stats",
                    reason: format!("node {idx} sample_count must be >= 1, got 0"),
                });
            }
            if stat.parent != parent_of[idx] {
                return Err(ArborError::InvalidData {
                    context: "FlatTree::stats",
                    reason: format!(
                        "node {idx} parent mismatch: expected {}, got {}",
                        parent_of[idx], stat.parent
                    ),
                });
            }
        }
    }

    Ok(ValidatedTreeMeta {
        num_leaves: expected_num_leaves as u32,
        max_depth,
        has_categorical,
        has_extended_routing,
        has_strict_lt,
        has_le_numerical,
        has_zero_as_missing,
        leaf_node_indices,
    })
}

/// Validates vector-leaf slab invariants and checked byte-size bounds for [`FlatTree`].
fn validate_flat_leaf_vector_slab(
    num_leaves: u32,
    leaf_vector_dim: u32,
    leaf_values: Option<&[f64]>,
) -> Result<()> {
    const CTX: &str = "FlatTree::leaf_values";
    if leaf_vector_dim == 0 {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: "leaf_vector_dim must be >= 1, got 0".to_string(),
        });
    }
    if leaf_vector_dim == 1 {
        if leaf_values.is_some() {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: "leaf_values must be None when leaf_vector_dim == 1".to_string(),
            });
        }
        return Ok(());
    }

    let k = usize::try_from(leaf_vector_dim).map_err(|_| ArborError::InvalidData {
        context: CTX,
        reason: format!("leaf_vector_dim ({leaf_vector_dim}) overflows usize"),
    })?;
    let nl = usize::try_from(num_leaves).map_err(|_| ArborError::InvalidData {
        context: CTX,
        reason: format!("num_leaves ({num_leaves}) overflows usize"),
    })?;
    let expected_len = nl.checked_mul(k).ok_or_else(|| ArborError::InvalidData {
        context: CTX,
        reason: format!("num_leaves ({nl}) * leaf_vector_dim ({k}) overflows usize"),
    })?;
    let expected_bytes = expected_len
        .checked_mul(core::mem::size_of::<f64>())
        .ok_or_else(|| ArborError::InvalidData {
            context: CTX,
            reason: format!("vector-leaf slab byte size ({expected_len} * 8) overflows usize"),
        })?;
    if expected_bytes > isize::MAX as usize {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!(
                "vector-leaf slab byte size ({expected_bytes}) exceeds maximum allocation size"
            ),
        });
    }

    let vals = leaf_values.ok_or_else(|| ArborError::InvalidData {
        context: CTX,
        reason: format!(
            "leaf_values must be Some of length {expected_len} when leaf_vector_dim == {leaf_vector_dim}"
        ),
    })?;
    if vals.len() != expected_len {
        return Err(ArborError::ShapeMismatch {
            context: CTX,
            expected: expected_len,
            actual: vals.len(),
        });
    }
    validate_finite_slice_f64(CTX, vals)?;
    Ok(())
}

/// Validated, cache-aligned flat decision tree stored in topological forward order.
///
/// Every internal node at index `idx` strictly satisfies `idx < left_child < nodes.len()` and
/// `idx < right_child < nodes.len()`, making cycles mathematically impossible and guaranteeing
/// forward-only cache traversal terminating in `< nodes.len()` steps.
///
/// For scalar trees (`leaf_vector_dim == 1`), `leaf_values` is `None` and every leaf value lives
/// inline in [`TreeNode::threshold_or_value`]. For vector-leaf trees (`leaf_vector_dim >= 2`),
/// `leaf_values` holds a 64-byte aligned contiguous `num_leaves * leaf_vector_dim` `f64` slab.
#[derive(Clone, Debug, PartialEq)]
pub struct FlatTree {
    n_features: usize,
    num_leaves: u32,
    max_depth: u32,
    leaf_vector_dim: u32,
    has_categorical: bool,
    has_extended_routing: bool,
    has_strict_lt: bool,
    has_le_numerical: bool,
    has_zero_as_missing: bool,
    nodes: AlignedVec<TreeNode, 64>,
    leaf_node_indices: Vec<u32>,
    leaf_values: Option<AlignedVec<f64, 64>>,
    stats: Option<Vec<TreeNodeStat>>,
    cat_bitsets: Vec<u64>,
}

impl FlatTree {
    /// Constructs a validated scalar (`leaf_vector_dim == 1`) [`FlatTree`] from a slice of
    /// [`TreeNode`]s, copying them into a 64-byte aligned [`AlignedVec`].
    pub fn try_new(
        n_features: usize,
        nodes: &[TreeNode],
        stats: Option<Vec<TreeNodeStat>>,
        cat_bitsets: Vec<u64>,
    ) -> Result<Self> {
        Self::try_new_vector(n_features, nodes, 1, None, stats, cat_bitsets)
    }

    /// Constructs a validated [`FlatTree`] with explicit `leaf_vector_dim` (`>= 1`) and optional
    /// contiguous `num_leaves * leaf_vector_dim` vector-leaf slab (`None` iff
    /// `leaf_vector_dim == 1`, `Some` iff `leaf_vector_dim >= 2`).
    pub fn try_new_vector(
        n_features: usize,
        nodes: &[TreeNode],
        leaf_vector_dim: u32,
        leaf_values: Option<&[f64]>,
        stats: Option<Vec<TreeNodeStat>>,
        cat_bitsets: Vec<u64>,
    ) -> Result<Self> {
        let meta = validate_flat_tree_parts(n_features, nodes, stats.as_deref(), &cat_bitsets)?;
        validate_flat_leaf_vector_slab(meta.num_leaves, leaf_vector_dim, leaf_values)?;
        let mut aligned = AlignedVec::<TreeNode, 64>::try_with_capacity(nodes.len())?;
        for &node in nodes {
            aligned.try_push(node)?;
        }
        let aligned_leaf_values = match leaf_values {
            None => None,
            Some(vals) => {
                let mut slab = AlignedVec::<f64, 64>::try_with_capacity(vals.len())?;
                for &v in vals {
                    slab.try_push(v)?;
                }
                Some(slab)
            }
        };
        Ok(Self {
            n_features,
            num_leaves: meta.num_leaves,
            max_depth: meta.max_depth,
            leaf_vector_dim,
            has_categorical: meta.has_categorical,
            has_extended_routing: meta.has_extended_routing,
            has_strict_lt: meta.has_strict_lt,
            has_le_numerical: meta.has_le_numerical,
            has_zero_as_missing: meta.has_zero_as_missing,
            nodes: aligned,
            leaf_node_indices: meta.leaf_node_indices,
            leaf_values: aligned_leaf_values,
            stats,
            cat_bitsets,
        })
    }

    /// Constructs a validated scalar (`leaf_vector_dim == 1`) [`FlatTree`] by taking ownership of
    /// a pre-populated 64-byte aligned [`AlignedVec`] without copying nodes.
    pub fn try_from_aligned(
        n_features: usize,
        nodes: AlignedVec<TreeNode, 64>,
        stats: Option<Vec<TreeNodeStat>>,
        cat_bitsets: Vec<u64>,
    ) -> Result<Self> {
        Self::try_from_aligned_vector(n_features, nodes, 1, None, stats, cat_bitsets)
    }

    /// Constructs a validated [`FlatTree`] by taking ownership of pre-populated 64-byte aligned
    /// node and optional vector-leaf slabs without copying.
    pub fn try_from_aligned_vector(
        n_features: usize,
        nodes: AlignedVec<TreeNode, 64>,
        leaf_vector_dim: u32,
        leaf_values: Option<AlignedVec<f64, 64>>,
        stats: Option<Vec<TreeNodeStat>>,
        cat_bitsets: Vec<u64>,
    ) -> Result<Self> {
        let meta =
            validate_flat_tree_parts(n_features, nodes.as_slice(), stats.as_deref(), &cat_bitsets)?;
        validate_flat_leaf_vector_slab(
            meta.num_leaves,
            leaf_vector_dim,
            leaf_values.as_ref().map(AlignedVec::as_slice),
        )?;
        Ok(Self {
            n_features,
            num_leaves: meta.num_leaves,
            max_depth: meta.max_depth,
            leaf_vector_dim,
            has_categorical: meta.has_categorical,
            has_extended_routing: meta.has_extended_routing,
            has_strict_lt: meta.has_strict_lt,
            has_le_numerical: meta.has_le_numerical,
            has_zero_as_missing: meta.has_zero_as_missing,
            nodes,
            leaf_node_indices: meta.leaf_node_indices,
            leaf_values,
            stats,
            cat_bitsets,
        })
    }

    /// Constructs a validated single-leaf scalar constant stump tree predicting `leaf_value`.
    pub fn try_stump(
        n_features: usize,
        leaf_value: f64,
        stat: Option<TreeNodeStat>,
    ) -> Result<Self> {
        let root = TreeNode::leaf(leaf_value, 0, 0);
        let stats = stat.map(|s| vec![s]);
        Self::try_new(n_features, &[root], stats, Vec::new())
    }

    /// Constructs a validated single-leaf constant stump tree predicting `leaf_values`
    /// (`len >= 1`; stores inline when `len == 1` and in the vector-leaf slab when `len >= 2`).
    pub fn try_vector_stump(
        n_features: usize,
        leaf_values: &[f64],
        stat: Option<TreeNodeStat>,
    ) -> Result<Self> {
        const CTX: &str = "FlatTree::try_vector_stump";
        if leaf_values.is_empty() {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: "leaf_values must contain at least 1 output".to_string(),
            });
        }
        let dim = u32::try_from(leaf_values.len()).map_err(|_| ArborError::InvalidData {
            context: CTX,
            reason: format!("leaf_values.len() ({}) exceeds u32::MAX", leaf_values.len()),
        })?;
        if dim == 1 {
            return Self::try_stump(n_features, leaf_values[0], stat);
        }
        let root = TreeNode::leaf(0.0, 0, 0);
        let stats = stat.map(|s| vec![s]);
        Self::try_new_vector(
            n_features,
            &[root],
            dim,
            Some(leaf_values),
            stats,
            Vec::new(),
        )
    }

    /// Number of input features expected by this tree (`>= 1`).
    #[inline]
    pub const fn n_features(&self) -> usize {
        self.n_features
    }

    /// Exact number of terminal leaves (`>= 1`, with `num_nodes() == 2 * num_leaves - 1`).
    #[inline]
    pub const fn num_leaves(&self) -> u32 {
        self.num_leaves
    }

    /// Maximum topological depth from root `0` (`0` for a 1-leaf stump).
    #[inline]
    pub const fn max_depth(&self) -> u32 {
        self.max_depth
    }

    /// Per-leaf output vector dimensionality (`1` for scalar trees, `K >= 2` for vector-leaf trees).
    #[inline]
    pub const fn leaf_vector_dim(&self) -> u32 {
        self.leaf_vector_dim
    }

    /// Optional contiguous `num_leaves * leaf_vector_dim` vector-leaf slab (`None` when
    /// `leaf_vector_dim == 1`, `Some` when `leaf_vector_dim >= 2`).
    #[inline]
    pub fn leaf_values(&self) -> Option<&[f64]> {
        self.leaf_values.as_ref().map(AlignedVec::as_slice)
    }

    /// Optional 64-byte aligned vector-leaf slab (`None` when `leaf_vector_dim == 1`).
    #[inline]
    pub fn leaf_values_aligned(&self) -> Option<&AlignedVec<f64, 64>> {
        self.leaf_values.as_ref()
    }

    /// Returns the output slice of length `leaf_vector_dim()` for dense leaf identifier
    /// `leaf_id` (`0..num_leaves()`), or `None` if `leaf_id >= num_leaves()`.
    #[inline]
    pub fn leaf_value_slice(&self, leaf_id: u32) -> Option<&[f64]> {
        let lid = leaf_id as usize;
        if lid >= self.num_leaves as usize {
            return None;
        }
        if let Some(slab) = &self.leaf_values {
            let k = self.leaf_vector_dim as usize;
            let start = lid * k;
            Some(&slab.as_slice()[start..start + k])
        } else {
            let node_idx = self.leaf_node_indices[lid] as usize;
            Some(core::slice::from_ref(
                &self.nodes.as_slice()[node_idx].threshold_or_value,
            ))
        }
    }

    /// Total number of nodes (internal + leaves, always odd and `>= 1`).
    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.nodes.len()
    }

    /// Contiguous slice of 32-byte aligned tree nodes backed by a 64-byte aligned buffer.
    #[inline]
    pub fn nodes(&self) -> &[TreeNode] {
        self.nodes.as_slice()
    }

    /// Underlying 64-byte aligned node storage.
    #[inline]
    pub fn nodes_aligned(&self) -> &AlignedVec<TreeNode, 64> {
        &self.nodes
    }

    /// Borrowed lookup table mapping each dense leaf identifier `leaf_id` in `0..num_leaves()`
    /// to its flat node index in [`Self::nodes`].
    #[inline]
    pub fn leaf_node_indices(&self) -> &[u32] {
        &self.leaf_node_indices
    }

    /// Optional cold per-node statistics aligned 1:1 with [`Self::nodes`].
    #[inline]
    pub fn stats(&self) -> Option<&[TreeNodeStat]> {
        self.stats.as_deref()
    }

    /// Packed categorical split bitset words referenced by categorical internal nodes.
    #[inline]
    pub fn cat_bitsets(&self) -> &[u64] {
        &self.cat_bitsets
    }

    /// Returns `true` if at least one internal node in this tree uses a categorical bitset split.
    #[inline]
    pub const fn has_categorical_splits(&self) -> bool {
        self.has_categorical
    }

    /// Returns `true` if at least one internal node in this tree sets an extended routing flag
    /// ([`TreeNode::FLAG_STRICT_LT`], [`TreeNode::FLAG_ZERO_AS_MISSING`], or
    /// [`TreeNode::FLAG_CAT_RIGHT_BITSET`]).
    #[inline]
    pub const fn has_extended_routing(&self) -> bool {
        self.has_extended_routing
    }

    /// Returns `true` if at least one numerical internal node sets [`TreeNode::FLAG_STRICT_LT`].
    #[inline]
    pub(crate) const fn has_strict_lt_splits(&self) -> bool {
        self.has_strict_lt
    }

    /// Returns `true` if at least one numerical internal node uses `<=` (without `FLAG_STRICT_LT`).
    #[inline]
    pub(crate) const fn has_le_numerical_splits(&self) -> bool {
        self.has_le_numerical
    }

    /// Returns `true` if at least one numerical internal node sets
    /// [`TreeNode::FLAG_ZERO_AS_MISSING`].
    #[inline]
    pub(crate) const fn has_zero_as_missing_splits(&self) -> bool {
        self.has_zero_as_missing
    }

    /// Returns `true` iff every internal node in this tree is a pure numerical split (`<=` or `<`)
    /// without categorical bitsets or `FLAG_ZERO_AS_MISSING`, eligible for the fast branchless
    /// `FlatArrayTree` / Hybrid Top-6 / 8-row ILP inference kernels.
    #[inline]
    pub(crate) const fn is_fast_numerical(&self) -> bool {
        !self.has_categorical && !self.has_zero_as_missing
    }

    /// Preflights finiteness of scaling every leaf value and every [`TreeNodeStat::base_value`]
    /// by `factor` without mutating the tree.
    fn check_scale_leaves(&self, factor: f64, context: &'static str) -> Result<()> {
        if !factor.is_finite() {
            return Err(ArborError::InvalidFloat {
                context,
                index: 0,
                value: factor,
            });
        }
        for (idx, node) in self.nodes.as_slice().iter().enumerate() {
            if node.is_leaf() {
                let scaled = canonicalize_f64(node.threshold_or_value * factor);
                if !scaled.is_finite() {
                    return Err(ArborError::InvalidFloat {
                        context,
                        index: idx,
                        value: scaled,
                    });
                }
            }
        }
        if let Some(slab) = &self.leaf_values {
            for (idx, &val) in slab.as_slice().iter().enumerate() {
                let scaled = canonicalize_f64(val * factor);
                if !scaled.is_finite() {
                    return Err(ArborError::InvalidFloat {
                        context,
                        index: idx,
                        value: scaled,
                    });
                }
            }
        }
        if let Some(stats) = &self.stats {
            for (idx, stat) in stats.iter().enumerate() {
                let scaled = canonicalize_f64(stat.base_value * factor);
                if !scaled.is_finite() {
                    return Err(ArborError::InvalidFloat {
                        context,
                        index: idx,
                        value: scaled,
                    });
                }
            }
        }
        Ok(())
    }

    /// Applies pre-validated leaf and `TreeNodeStat::base_value` scaling in place.
    fn apply_scale_leaves_unchecked(&mut self, factor: f64) {
        for node in self.nodes.as_mut_slice() {
            if node.is_leaf() {
                node.threshold_or_value = canonicalize_f64(node.threshold_or_value * factor);
            }
        }
        if let Some(slab) = &mut self.leaf_values {
            for val in slab.as_mut_slice() {
                *val = canonicalize_f64(*val * factor);
            }
        }
        if let Some(stats) = &mut self.stats {
            for stat in stats.iter_mut() {
                stat.base_value = canonicalize_f64(stat.base_value * factor);
            }
        }
    }

    /// Scales every leaf prediction value and every [`TreeNodeStat::base_value`] in place by
    /// `factor` (canonicalizing `-0.0` to `+0.0`).
    ///
    /// Performs an atomic finiteness preflight across `factor`, all leaves, any vector-leaf slab,
    /// and all stats before mutating any node: if `factor` is non-finite or any scaled value
    /// overflows to `±inf`, returns [`ArborError::InvalidFloat`] leaving the tree completely
    /// unmodified.
    pub fn scale_leaves(&mut self, factor: f64) -> Result<()> {
        self.check_scale_leaves(factor, "FlatTree::scale_leaves")?;
        self.apply_scale_leaves_unchecked(factor);
        Ok(())
    }
}

/// Bitmask of valid [`ObliviousSplit::flags`] bits (`NODE_FLAGS_KNOWN_MASK` without
/// `NODE_FLAG_IS_LEAF`).
const OBLIVIOUS_SPLIT_FLAGS_MASK: u8 = NODE_FLAGS_KNOWN_MASK & !NODE_FLAG_IS_LEAF;

/// Cache-aligned single-level split descriptor for an [`ObliviousTree`] (`32` bytes, zero
/// implicit padding, exact 2 splits per 64-byte cache line).
///
/// Reuses the exact `NODE_FLAG_*` routing bitflags of [`TreeNode`] (excluding
/// [`NODE_FLAG_IS_LEAF`]).
#[repr(C, align(32))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ObliviousSplit {
    /// Numerical split threshold (`fval <= threshold` -> left unless [`NODE_FLAG_STRICT_LT`]),
    /// or `0.0` for categorical splits.
    pub threshold: f64,
    /// Zero-based feature index (`0..n_features`).
    pub feature: u32,
    /// Start index into [`ObliviousTree::cat_bitsets`] (`u64` words) for categorical splits (`0`
    /// otherwise).
    pub cat_bitset_offset: u32,
    /// Word length in [`ObliviousTree::cat_bitsets`] for categorical splits (`0` otherwise).
    pub cat_bitset_words: u16,
    /// Packed `NODE_FLAG_*` routing flags (never sets [`NODE_FLAG_IS_LEAF`]).
    pub flags: u8,
    /// Reserved zero-initialized bytes ensuring a padding-free 32-byte layout.
    pub reserved: [u8; 13],
}

const _: () = {
    assert!(core::mem::size_of::<ObliviousSplit>() == 32);
    assert!(core::mem::align_of::<ObliviousSplit>() == 32);
    assert!(core::mem::offset_of!(ObliviousSplit, threshold) == 0);
    assert!(core::mem::offset_of!(ObliviousSplit, feature) == 8);
    assert!(core::mem::offset_of!(ObliviousSplit, cat_bitset_offset) == 12);
    assert!(core::mem::offset_of!(ObliviousSplit, cat_bitset_words) == 16);
    assert!(core::mem::offset_of!(ObliviousSplit, flags) == 18);
    assert!(core::mem::offset_of!(ObliviousSplit, reserved) == 19);
};

impl ObliviousSplit {
    /// Constructs a numerical level split (`fval <= threshold` routes left; `NaN` routes left
    /// iff `default_left`).
    #[inline]
    pub const fn numerical(feature: u32, threshold: f64, default_left: bool) -> Self {
        let flags = if default_left {
            NODE_FLAG_DEFAULT_LEFT
        } else {
            0
        };
        Self {
            threshold,
            feature,
            cat_bitset_offset: 0,
            cat_bitset_words: 0,
            flags,
            reserved: [0u8; 13],
        }
    }

    /// Constructs a numerical level split with explicit extended routing flags.
    #[inline]
    pub const fn numerical_with_flags(
        feature: u32,
        threshold: f64,
        default_left: bool,
        strict_lt: bool,
        zero_as_missing: bool,
    ) -> Self {
        let mut flags = 0u8;
        if default_left {
            flags |= NODE_FLAG_DEFAULT_LEFT;
        }
        if strict_lt {
            flags |= NODE_FLAG_STRICT_LT;
        }
        if zero_as_missing {
            flags |= NODE_FLAG_ZERO_AS_MISSING;
        }
        Self {
            threshold,
            feature,
            cat_bitset_offset: 0,
            cat_bitset_words: 0,
            flags,
            reserved: [0u8; 13],
        }
    }

    /// Constructs a categorical level split referencing
    /// `cat_bitsets[cat_bitset_offset .. cat_bitset_offset + cat_bitset_words]`.
    #[inline]
    pub const fn categorical(
        feature: u32,
        cat_bitset_offset: u32,
        cat_bitset_words: u16,
        default_left: bool,
    ) -> Self {
        let flags = NODE_FLAG_CATEGORICAL
            | if default_left {
                NODE_FLAG_DEFAULT_LEFT
            } else {
                0
            };
        Self {
            threshold: 0.0,
            feature,
            cat_bitset_offset,
            cat_bitset_words,
            flags,
            reserved: [0u8; 13],
        }
    }

    /// Constructs a categorical level split using right-going bitset semantics
    /// ([`NODE_FLAG_CAT_RIGHT_BITSET`]).
    #[inline]
    pub const fn categorical_right_bitset(
        feature: u32,
        cat_bitset_offset: u32,
        cat_bitset_words: u16,
        default_left: bool,
    ) -> Self {
        let flags = NODE_FLAG_CATEGORICAL
            | NODE_FLAG_CAT_RIGHT_BITSET
            | if default_left {
                NODE_FLAG_DEFAULT_LEFT
            } else {
                0
            };
        Self {
            threshold: 0.0,
            feature,
            cat_bitset_offset,
            cat_bitset_words,
            flags,
            reserved: [0u8; 13],
        }
    }

    /// Returns `true` if missing (`NaN` / unseen category) values route left (`bit = 0`).
    #[inline]
    pub const fn default_left(&self) -> bool {
        (self.flags & NODE_FLAG_DEFAULT_LEFT) != 0
    }

    /// Returns `true` if this level split evaluates a categorical bitset.
    #[inline]
    pub const fn is_categorical(&self) -> bool {
        (self.flags & NODE_FLAG_CATEGORICAL) != 0
    }

    /// Returns `true` if this numerical split uses strict `fval < threshold` comparison.
    #[inline]
    pub const fn is_strict_lt(&self) -> bool {
        (self.flags & NODE_FLAG_STRICT_LT) != 0
    }

    /// Returns `true` if this numerical split treats `|fval| <= 1e-35_f32 as f64` as missing.
    #[inline]
    pub const fn is_zero_as_missing(&self) -> bool {
        (self.flags & NODE_FLAG_ZERO_AS_MISSING) != 0
    }

    /// Returns `true` if this categorical split encodes the right-going category set.
    #[inline]
    pub const fn is_cat_right_bitset(&self) -> bool {
        (self.flags & NODE_FLAG_CAT_RIGHT_BITSET) != 0
    }

    /// Returns `true` if this split sets any extended routing flag.
    #[inline]
    pub const fn has_extended_routing(&self) -> bool {
        (self.flags & NODE_FLAGS_EXTENDED_MASK) != 0
    }

    /// Returns the numerical split threshold (valid for numerical splits).
    #[inline]
    pub const fn threshold(&self) -> f64 {
        self.threshold
    }

    /// Returns the zero-based feature index.
    #[inline]
    pub const fn feature(&self) -> u32 {
        self.feature
    }
}

/// Cold per-leaf cover statistics for an [`ObliviousTree`] (length `1 << depth`).
///
/// Unlike greedy [`FlatTree`] (`sample_count >= 1`), symmetric split intersections legitimately
/// produce empty leaf cells with `sample_count == 0` and `sum_hess == 0.0`. Across all `2^D`
/// leaves of an [`ObliviousTree`], `sum(sample_count) >= 1` is enforced.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ObliviousLeafStat {
    /// Hessian sum (GBDT cover) or weighted sample count reaching this leaf cell (`>= 0.0`;
    /// strictly `0.0` whenever `sample_count == 0`).
    pub sum_hess: f64,
    /// Exact training sample count reaching this leaf cell (`>= 0`).
    pub sample_count: u32,
}

/// Summary extracted during [`validate_oblivious_tree_parts`].
struct ValidatedObliviousMeta {
    has_categorical: bool,
    has_extended_routing: bool,
    has_strict_lt: bool,
    has_le_numerical: bool,
    has_zero_as_missing: bool,
}

/// Validates all structural, numerical, categorical, vector-leaf, anti-OOM, and leaf-stat
/// invariants of an [`ObliviousTree`].
fn validate_oblivious_tree_parts(
    n_features: usize,
    splits: &[ObliviousSplit],
    leaf_values: &[f64],
    leaf_vector_dim: u32,
    cat_bitsets: &[u64],
    leaf_stats: Option<&[ObliviousLeafStat]>,
    level_split_gains: Option<&[f64]>,
) -> Result<ValidatedObliviousMeta> {
    const CTX: &str = "ObliviousTree::try_new";

    if n_features == 0 {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: "n_features must be >= 1, got 0".to_string(),
        });
    }
    if u32::try_from(n_features).is_err() {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("n_features ({n_features}) exceeds u32::MAX"),
        });
    }
    let depth = splits.len();
    if depth > MAX_OBLIVIOUS_DEPTH {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!(
                "oblivious tree depth ({depth}) exceeds MAX_OBLIVIOUS_DEPTH ({MAX_OBLIVIOUS_DEPTH})"
            ),
        });
    }
    if leaf_vector_dim == 0 {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: "leaf_vector_dim must be >= 1, got 0".to_string(),
        });
    }

    let num_leaves = 1usize << depth;
    let k = usize::try_from(leaf_vector_dim).map_err(|_| ArborError::InvalidData {
        context: CTX,
        reason: format!("leaf_vector_dim ({leaf_vector_dim}) overflows usize"),
    })?;
    let expected_vals = num_leaves
        .checked_mul(k)
        .ok_or_else(|| ArborError::InvalidData {
            context: CTX,
            reason: format!("num_leaves ({num_leaves}) * leaf_vector_dim ({k}) overflows usize"),
        })?;
    let expected_bytes = expected_vals
        .checked_mul(core::mem::size_of::<f64>())
        .ok_or_else(|| ArborError::InvalidData {
            context: CTX,
            reason: format!(
                "oblivious leaf_values byte size ({expected_vals} * 8) overflows usize"
            ),
        })?;
    if expected_bytes > isize::MAX as usize {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!(
                "oblivious leaf_values byte size ({expected_bytes}) exceeds maximum allocation size"
            ),
        });
    }
    if leaf_values.len() != expected_vals {
        return Err(ArborError::ShapeMismatch {
            context: "ObliviousTree::leaf_values",
            expected: expected_vals,
            actual: leaf_values.len(),
        });
    }
    validate_finite_slice_f64("ObliviousTree::leaf_values", leaf_values)?;

    let mut has_categorical = false;
    let mut has_extended_routing = false;
    let mut has_strict_lt = false;
    let mut has_le_numerical = false;
    let mut has_zero_as_missing = false;

    for (lvl, split) in splits.iter().enumerate() {
        if (split.flags & NODE_FLAG_IS_LEAF) != 0 {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "oblivious split level {lvl} must not set NODE_FLAG_IS_LEAF (flags=0x{:02x})",
                    split.flags
                ),
            });
        }
        if (split.flags & !OBLIVIOUS_SPLIT_FLAGS_MASK) != 0 {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "oblivious split level {lvl} has unknown flag bits: 0x{:02x}",
                    split.flags
                ),
            });
        }
        if split.reserved != [0u8; 13] {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("oblivious split level {lvl} reserved bytes must be all zeros"),
            });
        }
        let feat = split.feature as usize;
        if feat >= n_features {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "oblivious split level {lvl} feature index {feat} out of bounds for n_features={n_features}"
                ),
            });
        }

        if split.is_categorical() {
            has_categorical = true;
            if (split.flags & (NODE_FLAG_STRICT_LT | NODE_FLAG_ZERO_AS_MISSING)) != 0 {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "categorical oblivious split level {lvl} must not set numerical-only flags (flags=0x{:02x})",
                        split.flags
                    ),
                });
            }
            if split.threshold.is_nan() || split.threshold != 0.0 {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "categorical oblivious split level {lvl} must have threshold == 0.0, got {}",
                        split.threshold
                    ),
                });
            }
            if split.cat_bitset_words == 0 {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "categorical oblivious split level {lvl} must have cat_bitset_words >= 1, got 0"
                    ),
                });
            }
            let offset =
                usize::try_from(split.cat_bitset_offset).map_err(|_| ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "categorical oblivious split level {lvl} cat_bitset_offset overflows usize"
                    ),
                })?;
            let words = usize::from(split.cat_bitset_words);
            let end = offset
                .checked_add(words)
                .ok_or_else(|| ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "categorical oblivious split level {lvl} cat_bitset range ({offset} + {words}) overflows usize"
                    ),
                })?;
            if end > cat_bitsets.len() {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "categorical oblivious split level {lvl} cat_bitset range {offset}..{end} exceeds cat_bitsets.len() ({})",
                        cat_bitsets.len()
                    ),
                });
            }
        } else {
            if (split.flags & NODE_FLAG_CAT_RIGHT_BITSET) != 0 {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "numerical oblivious split level {lvl} must not set categorical-only flag FLAG_CAT_RIGHT_BITSET (flags=0x{:02x})",
                        split.flags
                    ),
                });
            }
            if split.threshold.is_nan() || split.threshold == f64::NEG_INFINITY {
                return Err(ArborError::InvalidFloat {
                    context: "ObliviousTree::threshold",
                    index: lvl,
                    value: split.threshold,
                });
            }
            if split.cat_bitset_offset != 0 || split.cat_bitset_words != 0 {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "numerical oblivious split level {lvl} must have zero cat_bitset_offset and cat_bitset_words"
                    ),
                });
            }
            if split.is_strict_lt() {
                has_strict_lt = true;
            } else {
                has_le_numerical = true;
            }
            if split.is_zero_as_missing() {
                has_zero_as_missing = true;
            }
        }
        has_extended_routing |= split.has_extended_routing();
    }

    if let Some(stats) = leaf_stats {
        if stats.len() != num_leaves {
            return Err(ArborError::ShapeMismatch {
                context: "ObliviousTree::leaf_stats",
                expected: num_leaves,
                actual: stats.len(),
            });
        }
        let mut total_samples: u64 = 0;
        for (leaf_idx, stat) in stats.iter().enumerate() {
            if !stat.sum_hess.is_finite() {
                return Err(ArborError::InvalidFloat {
                    context: "ObliviousTree::leaf_stats.sum_hess",
                    index: leaf_idx,
                    value: stat.sum_hess,
                });
            }
            if stat.sum_hess < 0.0 {
                return Err(ArborError::InvalidData {
                    context: "ObliviousTree::leaf_stats",
                    reason: format!(
                        "leaf {leaf_idx} sum_hess must be >= 0.0, got {}",
                        stat.sum_hess
                    ),
                });
            }
            if stat.sample_count == 0 && stat.sum_hess != 0.0 {
                return Err(ArborError::InvalidData {
                    context: "ObliviousTree::leaf_stats",
                    reason: format!(
                        "empty leaf {leaf_idx} (sample_count == 0) must have sum_hess == 0.0, got {}",
                        stat.sum_hess
                    ),
                });
            }
            total_samples = total_samples.saturating_add(u64::from(stat.sample_count));
        }
        if total_samples == 0 {
            return Err(ArborError::InvalidData {
                context: "ObliviousTree::leaf_stats",
                reason: "sum of sample_count across all oblivious leaves must be >= 1, got 0"
                    .to_string(),
            });
        }
    }

    if let Some(gains) = level_split_gains {
        if gains.len() != depth {
            return Err(ArborError::ShapeMismatch {
                context: "ObliviousTree::level_split_gains",
                expected: depth,
                actual: gains.len(),
            });
        }
        for (lvl, &gain) in gains.iter().enumerate() {
            if !gain.is_finite() {
                return Err(ArborError::InvalidFloat {
                    context: "ObliviousTree::level_split_gains",
                    index: lvl,
                    value: gain,
                });
            }
            if gain < 0.0 {
                return Err(ArborError::InvalidData {
                    context: "ObliviousTree::level_split_gains",
                    reason: format!("level {lvl} split gain must be >= 0.0, got {gain}"),
                });
            }
        }
    }

    Ok(ValidatedObliviousMeta {
        has_categorical,
        has_extended_routing,
        has_strict_lt,
        has_le_numerical,
        has_zero_as_missing,
    })
}

/// First-class compact symmetric (oblivious) decision tree (`0 <= depth <= MAX_OBLIVIOUS_DEPTH`).
///
/// Every level `lvl in 0..depth` applies a single shared [`ObliviousSplit`] across all nodes at
/// that level. Leaf table `leaf_values` has length `(1 << depth) * leaf_vector_dim` and is
/// indexed **MSB-first**: starting from `idx = 0`, each level updates
/// `idx = (idx << 1) | usize::from(!goes_left)` so `idx >> (depth - lvl)` is the exact ancestor
/// cell index at level `lvl`.
#[derive(Clone, Debug, PartialEq)]
pub struct ObliviousTree {
    n_features: usize,
    leaf_vector_dim: u32,
    has_categorical: bool,
    has_extended_routing: bool,
    has_strict_lt: bool,
    has_le_numerical: bool,
    has_zero_as_missing: bool,
    splits: AlignedVec<ObliviousSplit, 64>,
    leaf_values: AlignedVec<f64, 64>,
    cat_bitsets: Vec<u64>,
    leaf_stats: Option<Vec<ObliviousLeafStat>>,
    level_split_gains: Option<Vec<f64>>,
}

impl ObliviousTree {
    /// Constructs a validated [`ObliviousTree`], copying `splits` and `leaf_values` into
    /// 64-byte aligned [`AlignedVec`] buffers.
    pub fn try_new(
        n_features: usize,
        splits: &[ObliviousSplit],
        leaf_values: &[f64],
        leaf_vector_dim: u32,
        cat_bitsets: Vec<u64>,
        leaf_stats: Option<Vec<ObliviousLeafStat>>,
        level_split_gains: Option<Vec<f64>>,
    ) -> Result<Self> {
        let meta = validate_oblivious_tree_parts(
            n_features,
            splits,
            leaf_values,
            leaf_vector_dim,
            &cat_bitsets,
            leaf_stats.as_deref(),
            level_split_gains.as_deref(),
        )?;
        let mut aligned_splits = AlignedVec::<ObliviousSplit, 64>::try_with_capacity(splits.len())?;
        for &s in splits {
            aligned_splits.try_push(s)?;
        }
        let mut aligned_leaves = AlignedVec::<f64, 64>::try_with_capacity(leaf_values.len())?;
        for &v in leaf_values {
            aligned_leaves.try_push(v)?;
        }
        Ok(Self {
            n_features,
            leaf_vector_dim,
            has_categorical: meta.has_categorical,
            has_extended_routing: meta.has_extended_routing,
            has_strict_lt: meta.has_strict_lt,
            has_le_numerical: meta.has_le_numerical,
            has_zero_as_missing: meta.has_zero_as_missing,
            splits: aligned_splits,
            leaf_values: aligned_leaves,
            cat_bitsets,
            leaf_stats,
            level_split_gains,
        })
    }

    /// Constructs a validated [`ObliviousTree`] by taking ownership of pre-populated 64-byte
    /// aligned split and leaf-value buffers without copying.
    pub fn try_from_aligned(
        n_features: usize,
        splits: AlignedVec<ObliviousSplit, 64>,
        leaf_values: AlignedVec<f64, 64>,
        leaf_vector_dim: u32,
        cat_bitsets: Vec<u64>,
        leaf_stats: Option<Vec<ObliviousLeafStat>>,
        level_split_gains: Option<Vec<f64>>,
    ) -> Result<Self> {
        let meta = validate_oblivious_tree_parts(
            n_features,
            splits.as_slice(),
            leaf_values.as_slice(),
            leaf_vector_dim,
            &cat_bitsets,
            leaf_stats.as_deref(),
            level_split_gains.as_deref(),
        )?;
        Ok(Self {
            n_features,
            leaf_vector_dim,
            has_categorical: meta.has_categorical,
            has_extended_routing: meta.has_extended_routing,
            has_strict_lt: meta.has_strict_lt,
            has_le_numerical: meta.has_le_numerical,
            has_zero_as_missing: meta.has_zero_as_missing,
            splits,
            leaf_values,
            cat_bitsets,
            leaf_stats,
            level_split_gains,
        })
    }

    /// Constructs a validated depth-0 constant stump [`ObliviousTree`] predicting `leaf_values`.
    pub fn try_stump(
        n_features: usize,
        leaf_values: &[f64],
        leaf_stat: Option<ObliviousLeafStat>,
    ) -> Result<Self> {
        const CTX: &str = "ObliviousTree::try_stump";
        if leaf_values.is_empty() {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: "leaf_values must contain at least 1 output".to_string(),
            });
        }
        let dim = u32::try_from(leaf_values.len()).map_err(|_| ArborError::InvalidData {
            context: CTX,
            reason: format!("leaf_values.len() ({}) exceeds u32::MAX", leaf_values.len()),
        })?;
        let stats = leaf_stat.map(|s| vec![s]);
        Self::try_new(n_features, &[], leaf_values, dim, Vec::new(), stats, None)
    }

    /// Number of input features expected by this tree (`>= 1`).
    #[inline]
    pub const fn n_features(&self) -> usize {
        self.n_features
    }

    /// Tree depth (`0..=MAX_OBLIVIOUS_DEPTH`).
    #[inline]
    pub fn depth(&self) -> usize {
        self.splits.len()
    }

    /// Maximum depth as `u32` (identical to [`Self::depth`]).
    #[inline]
    pub fn max_depth(&self) -> u32 {
        self.splits.len() as u32
    }

    /// Number of terminal leaves (`1 << depth()`).
    #[inline]
    pub fn num_leaves(&self) -> u32 {
        1u32 << self.splits.len()
    }

    /// Equivalent implicit complete binary tree node count (`(1 << (depth() + 1)) - 1`).
    #[inline]
    pub fn num_nodes(&self) -> usize {
        (1usize << (self.splits.len() + 1)) - 1
    }

    /// Per-leaf output vector dimensionality (`>= 1`).
    #[inline]
    pub const fn leaf_vector_dim(&self) -> u32 {
        self.leaf_vector_dim
    }

    /// Slice of shared per-level splits (length `== depth()`).
    #[inline]
    pub fn splits(&self) -> &[ObliviousSplit] {
        self.splits.as_slice()
    }

    /// Underlying 64-byte aligned split storage.
    #[inline]
    pub fn splits_aligned(&self) -> &AlignedVec<ObliviousSplit, 64> {
        &self.splits
    }

    /// Contiguous MSB-first leaf value table of length `(1 << depth()) * leaf_vector_dim()`.
    #[inline]
    pub fn leaf_values(&self) -> &[f64] {
        self.leaf_values.as_slice()
    }

    /// Underlying 64-byte aligned leaf value storage.
    #[inline]
    pub fn leaf_values_aligned(&self) -> &AlignedVec<f64, 64> {
        &self.leaf_values
    }

    /// Returns the output slice of length `leaf_vector_dim()` for MSB-first leaf index `leaf_id`
    /// (`0..num_leaves()`), or `None` if `leaf_id >= num_leaves()`.
    #[inline]
    pub fn leaf_value_slice(&self, leaf_id: u32) -> Option<&[f64]> {
        let lid = leaf_id as usize;
        if lid >= (1usize << self.splits.len()) {
            return None;
        }
        let k = self.leaf_vector_dim as usize;
        let start = lid * k;
        Some(&self.leaf_values.as_slice()[start..start + k])
    }

    /// Packed categorical split bitset words referenced by categorical level splits.
    #[inline]
    pub fn cat_bitsets(&self) -> &[u64] {
        &self.cat_bitsets
    }

    /// Optional per-leaf cover statistics of length `1 << depth()`.
    #[inline]
    pub fn leaf_stats(&self) -> Option<&[ObliviousLeafStat]> {
        self.leaf_stats.as_deref()
    }

    /// Optional per-level split gains of length `depth()`.
    #[inline]
    pub fn level_split_gains(&self) -> Option<&[f64]> {
        self.level_split_gains.as_deref()
    }

    /// Returns `true` if at least one level uses a categorical bitset split.
    #[inline]
    pub const fn has_categorical_splits(&self) -> bool {
        self.has_categorical
    }

    /// Returns `true` if at least one level sets an extended routing flag.
    #[inline]
    pub const fn has_extended_routing(&self) -> bool {
        self.has_extended_routing
    }

    /// Returns `true` if at least one numerical level sets [`NODE_FLAG_STRICT_LT`].
    #[allow(dead_code)]
    #[inline]
    pub(crate) const fn has_strict_lt_splits(&self) -> bool {
        self.has_strict_lt
    }

    /// Returns `true` if at least one numerical level uses `<=` (without `NODE_FLAG_STRICT_LT`).
    #[allow(dead_code)]
    #[inline]
    pub(crate) const fn has_le_numerical_splits(&self) -> bool {
        self.has_le_numerical
    }

    /// Returns `true` if at least one numerical level sets [`NODE_FLAG_ZERO_AS_MISSING`].
    #[inline]
    pub(crate) const fn has_zero_as_missing_splits(&self) -> bool {
        self.has_zero_as_missing
    }

    /// Returns `true` iff every level split is pure numerical (`<=` or `<`) without categorical
    /// bitsets or `NODE_FLAG_ZERO_AS_MISSING`.
    #[allow(dead_code)]
    #[inline]
    pub(crate) const fn is_fast_numerical(&self) -> bool {
        !self.has_categorical && !self.has_zero_as_missing
    }

    /// Preflights finiteness of scaling every leaf value by `factor` without mutating the tree.
    fn check_scale_leaves(&self, factor: f64, context: &'static str) -> Result<()> {
        if !factor.is_finite() {
            return Err(ArborError::InvalidFloat {
                context,
                index: 0,
                value: factor,
            });
        }
        for (idx, &val) in self.leaf_values.as_slice().iter().enumerate() {
            let scaled = canonicalize_f64(val * factor);
            if !scaled.is_finite() {
                return Err(ArborError::InvalidFloat {
                    context,
                    index: idx,
                    value: scaled,
                });
            }
        }
        Ok(())
    }

    /// Applies pre-validated leaf scaling in place.
    fn apply_scale_leaves_unchecked(&mut self, factor: f64) {
        for val in self.leaf_values.as_mut_slice() {
            *val = canonicalize_f64(*val * factor);
        }
    }

    /// Scales every leaf value in place by `factor` (canonicalizing `-0.0` to `+0.0`).
    ///
    /// Performs an atomic finiteness preflight across `factor` and all leaves before mutating:
    /// on [`ArborError::InvalidFloat`], the tree is left completely unmodified.
    pub fn scale_leaves(&mut self, factor: f64) -> Result<()> {
        self.check_scale_leaves(factor, "ObliviousTree::scale_leaves")?;
        self.apply_scale_leaves_unchecked(factor);
        Ok(())
    }

    /// Losslessly materializes this compact [`ObliviousTree`] into an explicit complete-binary
    /// [`FlatTree`] preserving exact MSB-first traversal parity for both scalar (`K == 1`) and
    /// vector-leaf (`K >= 2`) trees.
    ///
    /// When `leaf_stats` is present and every leaf has `sample_count >= 1` (no empty symmetric
    /// cells) without integer or float overflow during bottom-up aggregation, exact per-node
    /// [`TreeNodeStat`]s are populated. Whenever any symmetric cell is empty (`sample_count == 0`),
    /// `stats` is omitted (`None`) rather than fabricating artificial sample counts.
    pub fn to_flat_tree(&self) -> Result<FlatTree> {
        let depth = self.depth();
        let num_leaves = 1usize << depth;
        let num_internal = num_leaves - 1;
        let total_nodes = num_internal + num_leaves;

        let mut nodes = AlignedVec::<TreeNode, 64>::try_with_capacity(total_nodes)?;
        for lvl in 0..depth {
            let split = self.splits[lvl];
            let level_nodes = 1usize << lvl;
            let level_start = level_nodes - 1;
            let depth_u8 = lvl as u8;
            for c in 0..level_nodes {
                let u = level_start + c;
                let lc = (2 * u + 1) as u32;
                let rc = (2 * u + 2) as u32;
                nodes.try_push(TreeNode {
                    threshold_or_value: split.threshold,
                    left_child: lc,
                    right_child_or_leaf_id: rc,
                    feature: split.feature,
                    cat_bitset_offset: split.cat_bitset_offset,
                    cat_bitset_words: split.cat_bitset_words,
                    flags: split.flags,
                    depth: depth_u8,
                    reserved: 0,
                })?;
            }
        }

        let leaf_depth_u8 = depth as u8;
        let k = self.leaf_vector_dim;
        if k == 1 {
            for leaf_id in 0..num_leaves {
                nodes.try_push(TreeNode::leaf(
                    self.leaf_values[leaf_id],
                    leaf_id as u32,
                    leaf_depth_u8,
                ))?;
            }
        } else {
            for leaf_id in 0..num_leaves {
                nodes.try_push(TreeNode::leaf(0.0, leaf_id as u32, leaf_depth_u8))?;
            }
        }

        let flat_stats = self.materialize_flat_stats(num_internal, num_leaves);
        let flat_leaf_values = if k == 1 {
            None
        } else {
            let mut slab = AlignedVec::<f64, 64>::try_with_capacity(self.leaf_values.len())?;
            for &v in self.leaf_values.as_slice() {
                slab.try_push(v)?;
            }
            Some(slab)
        };

        FlatTree::try_from_aligned_vector(
            self.n_features,
            nodes,
            k,
            flat_leaf_values,
            flat_stats,
            self.cat_bitsets.clone(),
        )
    }

    /// Aggregates per-leaf [`ObliviousLeafStat`] bottom-up into [`TreeNodeStat`] iff every leaf
    /// is non-empty (`sample_count >= 1`) and all aggregated counts and Hessian sums stay valid.
    fn materialize_flat_stats(
        &self,
        num_internal: usize,
        num_leaves: usize,
    ) -> Option<Vec<TreeNodeStat>> {
        let leaf_stats = self.leaf_stats.as_deref()?;
        if leaf_stats.iter().any(|s| s.sample_count == 0) {
            return None;
        }
        let total_nodes = num_internal + num_leaves;
        let mut stats = vec![
            TreeNodeStat {
                sum_hess: 0.0,
                base_value: 0.0,
                split_gain: 0.0,
                sample_count: 1,
                parent: LEAF_NODE_INDEX,
            };
            total_nodes
        ];
        let is_scalar = self.leaf_vector_dim == 1;
        for (leaf_id, st) in leaf_stats.iter().enumerate() {
            let u = num_internal + leaf_id;
            let parent = if u == 0 {
                LEAF_NODE_INDEX
            } else {
                ((u - 1) / 2) as u32
            };
            stats[u] = TreeNodeStat {
                sum_hess: st.sum_hess,
                base_value: if is_scalar {
                    self.leaf_values[leaf_id]
                } else {
                    0.0
                },
                split_gain: 0.0,
                sample_count: st.sample_count,
                parent,
            };
        }
        for u in (0..num_internal).rev() {
            let lc = 2 * u + 1;
            let rc = 2 * u + 2;
            let sample_count = stats[lc].sample_count.checked_add(stats[rc].sample_count)?;
            let sum_hess = stats[lc].sum_hess + stats[rc].sum_hess;
            if !sum_hess.is_finite() {
                return None;
            }
            let base_value = if is_scalar {
                if sum_hess > 0.0 {
                    let w = (stats[lc].sum_hess * stats[lc].base_value
                        + stats[rc].sum_hess * stats[rc].base_value)
                        / sum_hess;
                    if !w.is_finite() {
                        return None;
                    }
                    w
                } else {
                    let total_c = f64::from(sample_count);
                    let w = (f64::from(stats[lc].sample_count) * stats[lc].base_value
                        + f64::from(stats[rc].sample_count) * stats[rc].base_value)
                        / total_c;
                    if !w.is_finite() {
                        return None;
                    }
                    w
                }
            } else {
                0.0
            };
            let parent = if u == 0 {
                LEAF_NODE_INDEX
            } else {
                ((u - 1) / 2) as u32
            };
            stats[u] = TreeNodeStat {
                sum_hess,
                base_value,
                split_gain: 0.0,
                sample_count,
                parent,
            };
        }
        Some(stats)
    }
}

/// Homogeneous backing storage for [`TreeEnsemble`].
#[derive(Clone, Debug, PartialEq)]
enum EnsembleStorage {
    Flat(Vec<FlatTree>),
    Oblivious(Vec<ObliviousTree>),
}

/// Borrowed typed view over a [`TreeEnsemble`]'s homogeneous tree storage.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EnsembleTrees<'a> {
    /// Ensemble stores greedy/general [`FlatTree`]s.
    Flat(&'a [FlatTree]),
    /// Ensemble stores symmetric [`ObliviousTree`]s.
    Oblivious(&'a [ObliviousTree]),
}

impl EnsembleTrees<'_> {
    /// Returns the number of trees in this ensemble view.
    #[inline]
    pub const fn len(&self) -> usize {
        match self {
            Self::Flat(t) => t.len(),
            Self::Oblivious(t) => t.len(),
        }
    }

    /// Returns `true` if this ensemble view contains zero trees.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns `true` if this ensemble stores [`ObliviousTree`]s.
    #[inline]
    pub const fn is_oblivious(&self) -> bool {
        matches!(self, Self::Oblivious(_))
    }
}

/// Validates [`TreeEnsemble`] header fields and returns `(num_outputs, trees_per_iteration)`.
fn validate_ensemble_header(
    context: &'static str,
    n_features: usize,
    base_scores: &[f64],
    post_transform: PostTransform,
    leaf_vector_dim: u32,
) -> Result<(usize, usize)> {
    if n_features == 0 {
        return Err(ArborError::InvalidData {
            context,
            reason: "n_features must be >= 1, got 0".to_string(),
        });
    }
    if u32::try_from(n_features).is_err() {
        return Err(ArborError::InvalidData {
            context,
            reason: format!("n_features ({n_features}) exceeds u32::MAX"),
        });
    }
    if base_scores.is_empty() {
        return Err(ArborError::InvalidConfig {
            field: "base_scores",
            reason: "must contain at least 1 output base score".to_string(),
        });
    }
    validate_finite_slice_f64("TreeEnsemble::base_scores", base_scores)?;

    let num_outputs = base_scores.len();
    match post_transform {
        PostTransform::Identity => {}
        PostTransform::Sigmoid => {
            if num_outputs != 1 && num_outputs < 3 {
                return Err(ArborError::InvalidConfig {
                    field: "post_transform",
                    reason: format!(
                        "PostTransform::Sigmoid requires num_outputs == 1 or num_outputs >= 3, got {num_outputs}"
                    ),
                });
            }
        }
        PostTransform::Exp => {
            if num_outputs != 1 {
                return Err(ArborError::InvalidConfig {
                    field: "post_transform",
                    reason: format!(
                        "PostTransform::Exp requires num_outputs == 1, got {num_outputs}"
                    ),
                });
            }
        }
        PostTransform::Softmax => {
            if num_outputs < 3 {
                return Err(ArborError::InvalidConfig {
                    field: "post_transform",
                    reason: format!(
                        "PostTransform::Softmax requires num_outputs >= 3, got {num_outputs}"
                    ),
                });
            }
        }
    }

    let dim = leaf_vector_dim as usize;
    if leaf_vector_dim == 0 || (dim != 1 && dim != num_outputs) {
        return Err(ArborError::InvalidConfig {
            field: "leaf_vector_dim",
            reason: format!(
                "leaf_vector_dim must be 1 or num_outputs ({num_outputs}), got {leaf_vector_dim}"
            ),
        });
    }
    let trees_per_iteration = num_outputs / dim;
    Ok((num_outputs, trees_per_iteration))
}

/// Ordered homogeneous ensemble of validated [`FlatTree`]s or [`ObliviousTree`]s with base
/// margins, uniform `leaf_vector_dim` (`1` or `num_outputs`), and prediction link transform.
///
/// Every boosting iteration contributes `trees_per_iteration() == num_outputs() / leaf_vector_dim()`
/// trees:
/// - Scalar single-output (`num_outputs == 1, leaf_vector_dim == 1`): `1` tree/iteration.
/// - Classic multi-output (`num_outputs == K, leaf_vector_dim == 1`): `K` trees/iteration
///   (tree `t` contributes to output `t % K`).
/// - Vector-leaf multi-output (`num_outputs == K, leaf_vector_dim == K`): `1` tree/iteration
///   (each tree contributes to all `K` outputs simultaneously).
pub struct TreeEnsemble {
    n_features: usize,
    num_outputs: usize,
    leaf_vector_dim: u32,
    trees_per_iteration: usize,
    base_scores: Vec<f64>,
    post_transform: PostTransform,
    storage: EnsembleStorage,
    has_categorical: bool,
    has_extended_routing: bool,
    has_zero_as_missing: bool,
    compiled_plan: std::sync::OnceLock<Option<std::sync::Arc<super::predict::CompiledPredictPlan>>>,
}

impl Clone for TreeEnsemble {
    fn clone(&self) -> Self {
        let compiled_plan = match self.compiled_plan.get() {
            Some(opt) => std::sync::OnceLock::from(opt.clone()),
            None => std::sync::OnceLock::new(),
        };
        Self {
            n_features: self.n_features,
            num_outputs: self.num_outputs,
            leaf_vector_dim: self.leaf_vector_dim,
            trees_per_iteration: self.trees_per_iteration,
            base_scores: self.base_scores.clone(),
            post_transform: self.post_transform,
            storage: self.storage.clone(),
            has_categorical: self.has_categorical,
            has_extended_routing: self.has_extended_routing,
            has_zero_as_missing: self.has_zero_as_missing,
            compiled_plan,
        }
    }
}

impl PartialEq for TreeEnsemble {
    fn eq(&self, other: &Self) -> bool {
        self.n_features == other.n_features
            && self.num_outputs == other.num_outputs
            && self.leaf_vector_dim == other.leaf_vector_dim
            && self.trees_per_iteration == other.trees_per_iteration
            && self.base_scores == other.base_scores
            && self.post_transform == other.post_transform
            && self.storage == other.storage
            && self.has_categorical == other.has_categorical
            && self.has_extended_routing == other.has_extended_routing
            && self.has_zero_as_missing == other.has_zero_as_missing
    }
}

impl core::fmt::Debug for TreeEnsemble {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("TreeEnsemble")
            .field("n_features", &self.n_features)
            .field("num_outputs", &self.num_outputs)
            .field("leaf_vector_dim", &self.leaf_vector_dim)
            .field("trees_per_iteration", &self.trees_per_iteration)
            .field("base_scores", &self.base_scores)
            .field("post_transform", &self.post_transform)
            .field("storage", &self.storage)
            .field("has_categorical", &self.has_categorical)
            .field("has_extended_routing", &self.has_extended_routing)
            .field("has_zero_as_missing", &self.has_zero_as_missing)
            .field(
                "compiled_plan_cached",
                &self.compiled_plan.get().and_then(Option::as_ref).is_some(),
            )
            .finish()
    }
}

impl TreeEnsemble {
    /// Constructs a validated [`FlatTree`]-backed [`TreeEnsemble`].
    ///
    /// Infers `leaf_vector_dim` from `trees[0]` when non-empty (defaulting to `1` when empty) and
    /// enforces uniform `n_features()` and `leaf_vector_dim()` across every tree.
    pub fn try_new(
        n_features: usize,
        base_scores: Vec<f64>,
        post_transform: PostTransform,
        trees: Vec<FlatTree>,
    ) -> Result<Self> {
        let leaf_vector_dim = trees.first().map_or(1, FlatTree::leaf_vector_dim);
        Self::try_new_with_leaf_dim(
            n_features,
            base_scores,
            post_transform,
            leaf_vector_dim,
            trees,
        )
    }

    /// Constructs a validated [`FlatTree`]-backed [`TreeEnsemble`] with explicit uniform
    /// `leaf_vector_dim` (`1` or `base_scores.len()`).
    pub fn try_new_with_leaf_dim(
        n_features: usize,
        base_scores: Vec<f64>,
        post_transform: PostTransform,
        leaf_vector_dim: u32,
        trees: Vec<FlatTree>,
    ) -> Result<Self> {
        const CTX: &str = "TreeEnsemble::try_new";
        let (num_outputs, trees_per_iteration) = validate_ensemble_header(
            CTX,
            n_features,
            &base_scores,
            post_transform,
            leaf_vector_dim,
        )?;

        let mut has_categorical = false;
        let mut has_extended_routing = false;
        let mut has_zero_as_missing = false;
        for tree in &trees {
            if tree.n_features() != n_features {
                return Err(ArborError::ShapeMismatch {
                    context: "TreeEnsemble::trees",
                    expected: n_features,
                    actual: tree.n_features(),
                });
            }
            if tree.leaf_vector_dim() != leaf_vector_dim {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "tree leaf_vector_dim ({}) mismatches ensemble leaf_vector_dim ({leaf_vector_dim})",
                        tree.leaf_vector_dim()
                    ),
                });
            }
            has_categorical |= tree.has_categorical_splits();
            has_extended_routing |= tree.has_extended_routing();
            has_zero_as_missing |= tree.has_zero_as_missing_splits();
        }

        let compiled_plan = super::predict::maybe_prebuild_flat_plan_cell(
            &trees,
            n_features,
            !has_categorical && !has_zero_as_missing,
        );

        Ok(Self {
            n_features,
            num_outputs,
            leaf_vector_dim,
            trees_per_iteration,
            base_scores,
            post_transform,
            storage: EnsembleStorage::Flat(trees),
            has_categorical,
            has_extended_routing,
            has_zero_as_missing,
            compiled_plan,
        })
    }

    /// Constructs a validated [`ObliviousTree`]-backed [`TreeEnsemble`] with explicit uniform
    /// `leaf_vector_dim` (`1` or `base_scores.len()`).
    pub fn from_oblivious(
        n_features: usize,
        base_scores: Vec<f64>,
        post_transform: PostTransform,
        leaf_vector_dim: u32,
        trees: Vec<ObliviousTree>,
    ) -> Result<Self> {
        const CTX: &str = "TreeEnsemble::from_oblivious";
        let (num_outputs, trees_per_iteration) = validate_ensemble_header(
            CTX,
            n_features,
            &base_scores,
            post_transform,
            leaf_vector_dim,
        )?;

        let mut has_categorical = false;
        let mut has_extended_routing = false;
        let mut has_zero_as_missing = false;
        for tree in &trees {
            if tree.n_features() != n_features {
                return Err(ArborError::ShapeMismatch {
                    context: "TreeEnsemble::oblivious_trees",
                    expected: n_features,
                    actual: tree.n_features(),
                });
            }
            if tree.leaf_vector_dim() != leaf_vector_dim {
                return Err(ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "oblivious tree leaf_vector_dim ({}) mismatches ensemble leaf_vector_dim ({leaf_vector_dim})",
                        tree.leaf_vector_dim()
                    ),
                });
            }
            has_categorical |= tree.has_categorical_splits();
            has_extended_routing |= tree.has_extended_routing();
            has_zero_as_missing |= tree.has_zero_as_missing_splits();
        }

        let compiled_plan = super::predict::maybe_prebuild_oblivious_plan_cell(
            &trees,
            !has_categorical && !has_zero_as_missing,
        );

        Ok(Self {
            n_features,
            num_outputs,
            leaf_vector_dim,
            trees_per_iteration,
            base_scores,
            post_transform,
            storage: EnsembleStorage::Oblivious(trees),
            has_categorical,
            has_extended_routing,
            has_zero_as_missing,
            compiled_plan,
        })
    }

    /// Constructs an empty validated scalar [`FlatTree`] [`TreeEnsemble`] ready for incremental
    /// [`Self::push_tree`].
    pub fn try_empty(
        n_features: usize,
        base_scores: Vec<f64>,
        post_transform: PostTransform,
    ) -> Result<Self> {
        Self::try_new_with_leaf_dim(n_features, base_scores, post_transform, 1, Vec::new())
    }

    /// Constructs an empty validated [`FlatTree`] [`TreeEnsemble`] with explicit uniform
    /// `leaf_vector_dim` (`1` or `base_scores.len()`).
    pub fn try_empty_with_leaf_dim(
        n_features: usize,
        base_scores: Vec<f64>,
        post_transform: PostTransform,
        leaf_vector_dim: u32,
    ) -> Result<Self> {
        Self::try_new_with_leaf_dim(
            n_features,
            base_scores,
            post_transform,
            leaf_vector_dim,
            Vec::new(),
        )
    }

    /// Constructs an empty validated [`ObliviousTree`] [`TreeEnsemble`] with explicit uniform
    /// `leaf_vector_dim` (`1` or `base_scores.len()`).
    pub fn try_empty_oblivious(
        n_features: usize,
        base_scores: Vec<f64>,
        post_transform: PostTransform,
        leaf_vector_dim: u32,
    ) -> Result<Self> {
        Self::from_oblivious(
            n_features,
            base_scores,
            post_transform,
            leaf_vector_dim,
            Vec::new(),
        )
    }

    /// Appends a validated [`FlatTree`] to a flat-backed ensemble.
    ///
    /// Rejects oblivious ensembles, `n_features` mismatch, or `leaf_vector_dim` mismatch.
    pub fn push_tree(&mut self, tree: FlatTree) -> Result<()> {
        const CTX: &str = "TreeEnsemble::push_tree";
        if tree.n_features() != self.n_features {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: self.n_features,
                actual: tree.n_features(),
            });
        }
        if tree.leaf_vector_dim() != self.leaf_vector_dim {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "tree leaf_vector_dim ({}) mismatches ensemble leaf_vector_dim ({})",
                    tree.leaf_vector_dim(),
                    self.leaf_vector_dim
                ),
            });
        }
        let EnsembleStorage::Flat(trees) = &mut self.storage else {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: "cannot push FlatTree into an ObliviousTree ensemble".to_string(),
            });
        };
        self.has_categorical |= tree.has_categorical_splits();
        self.has_extended_routing |= tree.has_extended_routing();
        self.has_zero_as_missing |= tree.has_zero_as_missing_splits();
        trees.push(tree);
        self.compiled_plan.take();
        Ok(())
    }

    /// Appends a validated [`ObliviousTree`] to an oblivious-backed ensemble.
    ///
    /// Rejects flat ensembles, `n_features` mismatch, or `leaf_vector_dim` mismatch.
    pub fn push_oblivious_tree(&mut self, tree: ObliviousTree) -> Result<()> {
        const CTX: &str = "TreeEnsemble::push_oblivious_tree";
        if tree.n_features() != self.n_features {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: self.n_features,
                actual: tree.n_features(),
            });
        }
        if tree.leaf_vector_dim() != self.leaf_vector_dim {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "oblivious tree leaf_vector_dim ({}) mismatches ensemble leaf_vector_dim ({})",
                    tree.leaf_vector_dim(),
                    self.leaf_vector_dim
                ),
            });
        }
        let EnsembleStorage::Oblivious(trees) = &mut self.storage else {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: "cannot push ObliviousTree into a FlatTree ensemble".to_string(),
            });
        };
        self.has_categorical |= tree.has_categorical_splits();
        self.has_extended_routing |= tree.has_extended_routing();
        self.has_zero_as_missing |= tree.has_zero_as_missing_splits();
        trees.push(tree);
        self.compiled_plan.take();
        Ok(())
    }

    /// Reserves capacity for at least `additional` more trees without changing logical length.
    pub fn reserve_trees(&mut self, additional: usize) {
        match &mut self.storage {
            EnsembleStorage::Flat(trees) => trees.reserve(additional),
            EnsembleStorage::Oblivious(trees) => trees.reserve(additional),
        }
    }

    /// Truncates the ensemble in-place to the first `keep_trees` trees (`keep_trees <= num_trees()`),
    /// requiring `keep_trees % trees_per_iteration() == 0` so multi-output iterations are never
    /// split.
    pub fn truncate_trees(&mut self, keep_trees: usize) -> Result<()> {
        let current = self.num_trees();
        if keep_trees > current {
            return Err(ArborError::InvalidConfig {
                field: "keep_trees",
                reason: format!("keep_trees ({keep_trees}) exceeds num_trees ({current})"),
            });
        }
        if !keep_trees.is_multiple_of(self.trees_per_iteration) {
            return Err(ArborError::InvalidConfig {
                field: "keep_trees",
                reason: format!(
                    "keep_trees ({keep_trees}) must be a multiple of trees_per_iteration ({})",
                    self.trees_per_iteration
                ),
            });
        }
        match &mut self.storage {
            EnsembleStorage::Flat(trees) => {
                trees.truncate(keep_trees);
                self.has_categorical = trees.iter().any(FlatTree::has_categorical_splits);
                self.has_extended_routing = trees.iter().any(FlatTree::has_extended_routing);
                self.has_zero_as_missing = trees.iter().any(FlatTree::has_zero_as_missing_splits);
            }
            EnsembleStorage::Oblivious(trees) => {
                trees.truncate(keep_trees);
                self.has_categorical = trees.iter().any(ObliviousTree::has_categorical_splits);
                self.has_extended_routing = trees.iter().any(ObliviousTree::has_extended_routing);
                self.has_zero_as_missing =
                    trees.iter().any(ObliviousTree::has_zero_as_missing_splits);
            }
        }
        self.compiled_plan.take();
        Ok(())
    }

    /// Scales all leaves (and any [`TreeNodeStat::base_value`]s) of the tree at `tree_idx` in
    /// place by `factor`.
    ///
    /// Rejects out-of-bounds `tree_idx` with [`ArborError::InvalidData`] and non-finite or
    /// overflowing scaling with [`ArborError::InvalidFloat`] without mutating the ensemble.
    pub fn scale_tree(&mut self, tree_idx: usize, factor: f64) -> Result<()> {
        const CTX: &str = "TreeEnsemble::scale_tree";
        let num_trees = self.num_trees();
        match &mut self.storage {
            EnsembleStorage::Flat(trees) => {
                let tree = trees
                    .get_mut(tree_idx)
                    .ok_or_else(|| ArborError::InvalidData {
                        context: CTX,
                        reason: format!(
                            "tree_idx ({tree_idx}) out of bounds for num_trees ({num_trees})"
                        ),
                    })?;
                tree.check_scale_leaves(factor, CTX)?;
                tree.apply_scale_leaves_unchecked(factor);
            }
            EnsembleStorage::Oblivious(trees) => {
                let tree = trees
                    .get_mut(tree_idx)
                    .ok_or_else(|| ArborError::InvalidData {
                        context: CTX,
                        reason: format!(
                            "tree_idx ({tree_idx}) out of bounds for num_trees ({num_trees})"
                        ),
                    })?;
                tree.check_scale_leaves(factor, CTX)?;
                tree.apply_scale_leaves_unchecked(factor);
            }
        }
        self.compiled_plan.take();
        Ok(())
    }

    /// Scales all leaves (and any [`TreeNodeStat::base_value`]s) across every tree in the
    /// ensemble in place by `factor`.
    ///
    /// Atomically preflights `factor` and every tree before mutating any tree, leaving the entire
    /// ensemble unmodified on [`ArborError::InvalidFloat`].
    pub fn scale_all_trees(&mut self, factor: f64) -> Result<()> {
        const CTX: &str = "TreeEnsemble::scale_all_trees";
        if !factor.is_finite() {
            return Err(ArborError::InvalidFloat {
                context: CTX,
                index: 0,
                value: factor,
            });
        }
        match &mut self.storage {
            EnsembleStorage::Flat(trees) => {
                for tree in trees.iter() {
                    tree.check_scale_leaves(factor, CTX)?;
                }
                for tree in trees.iter_mut() {
                    tree.apply_scale_leaves_unchecked(factor);
                }
            }
            EnsembleStorage::Oblivious(trees) => {
                for tree in trees.iter() {
                    tree.check_scale_leaves(factor, CTX)?;
                }
                for tree in trees.iter_mut() {
                    tree.apply_scale_leaves_unchecked(factor);
                }
            }
        }
        self.compiled_plan.take();
        Ok(())
    }

    /// Returns the immutable lazy-cached prediction plan cell for this ensemble.
    #[inline]
    pub(super) fn compiled_plan_cell(
        &self,
    ) -> &std::sync::OnceLock<Option<std::sync::Arc<super::predict::CompiledPredictPlan>>> {
        &self.compiled_plan
    }

    /// Expected input feature count (`>= 1`).
    #[inline]
    pub const fn n_features(&self) -> usize {
        self.n_features
    }

    /// Number of outputs per sample (`>= 1`).
    #[inline]
    pub const fn num_outputs(&self) -> usize {
        self.num_outputs
    }

    /// Uniform per-leaf output dimensionality (`1` or `num_outputs()`).
    #[inline]
    pub const fn leaf_vector_dim(&self) -> u32 {
        self.leaf_vector_dim
    }

    /// Number of trees per boosting iteration (`num_outputs() / leaf_vector_dim()`).
    #[inline]
    pub const fn trees_per_iteration(&self) -> usize {
        self.trees_per_iteration
    }

    /// Number of trees currently in this ensemble.
    #[inline]
    pub fn num_trees(&self) -> usize {
        match &self.storage {
            EnsembleStorage::Flat(trees) => trees.len(),
            EnsembleStorage::Oblivious(trees) => trees.len(),
        }
    }

    /// Returns `true` if this ensemble stores symmetric [`ObliviousTree`]s.
    #[inline]
    pub const fn is_oblivious(&self) -> bool {
        matches!(self.storage, EnsembleStorage::Oblivious(_))
    }

    /// Per-output initial margin offsets (length `== num_outputs()`).
    #[inline]
    pub fn base_scores(&self) -> &[f64] {
        &self.base_scores
    }

    /// Prediction link transformation applied when `raw_margin == false`.
    #[inline]
    pub const fn post_transform(&self) -> PostTransform {
        self.post_transform
    }

    /// Returns the ordered slice of [`FlatTree`]s when this ensemble is flat-backed, or `None`
    /// for an [`ObliviousTree`] ensemble.
    #[inline]
    pub fn flat_trees(&self) -> Option<&[FlatTree]> {
        match &self.storage {
            EnsembleStorage::Flat(trees) => Some(trees),
            EnsembleStorage::Oblivious(_) => None,
        }
    }

    /// Returns the ordered slice of [`ObliviousTree`]s when this ensemble is oblivious-backed, or
    /// `None` for a [`FlatTree`] ensemble.
    #[inline]
    pub fn oblivious_trees(&self) -> Option<&[ObliviousTree]> {
        match &self.storage {
            EnsembleStorage::Oblivious(trees) => Some(trees),
            EnsembleStorage::Flat(_) => None,
        }
    }

    /// Returns a typed borrowed view over the ensemble's homogeneous tree storage.
    #[inline]
    pub fn tree_storage(&self) -> EnsembleTrees<'_> {
        match &self.storage {
            EnsembleStorage::Flat(trees) => EnsembleTrees::Flat(trees),
            EnsembleStorage::Oblivious(trees) => EnsembleTrees::Oblivious(trees),
        }
    }

    /// Internal guard for paths that currently support only scalar (`leaf_vector_dim == 1`)
    /// [`FlatTree`] ensembles, failing closed with [`ArborError::InvalidData`] otherwise.
    #[inline]
    pub(crate) fn require_flat_scalar_trees(&self, context: &'static str) -> Result<&[FlatTree]> {
        if self.leaf_vector_dim != 1 {
            return Err(ArborError::InvalidData {
                context,
                reason: format!(
                    "vector-leaf ensemble (leaf_vector_dim={}) is not yet supported in {context}",
                    self.leaf_vector_dim
                ),
            });
        }
        self.flat_trees().ok_or_else(|| ArborError::InvalidData {
            context,
            reason: format!("oblivious tree ensemble is not yet supported in {context}"),
        })
    }

    /// Returns `true` if any tree in this ensemble contains a categorical split.
    #[inline]
    pub const fn has_categorical_splits(&self) -> bool {
        self.has_categorical
    }

    /// Returns `true` if any tree in this ensemble uses an extended routing flag.
    #[inline]
    pub const fn has_extended_routing(&self) -> bool {
        self.has_extended_routing
    }

    /// Returns `true` iff every tree in this ensemble is pure numerical (`<=` and/or `<`) without
    /// categorical splits or `FLAG_ZERO_AS_MISSING`, eligible for the fast branchless inference
    /// kernels.
    #[inline]
    pub(crate) const fn is_fast_numerical(&self) -> bool {
        !self.has_categorical && !self.has_zero_as_missing
    }

    /// Maximum depth across all trees in the ensemble (`0` if empty).
    #[inline]
    pub fn max_depth(&self) -> u32 {
        match &self.storage {
            EnsembleStorage::Flat(trees) => {
                trees.iter().map(FlatTree::max_depth).max().unwrap_or(0)
            }
            EnsembleStorage::Oblivious(trees) => trees
                .iter()
                .map(ObliviousTree::max_depth)
                .max()
                .unwrap_or(0),
        }
    }

    /// Total node count summed across all trees in the ensemble.
    #[inline]
    pub fn total_nodes(&self) -> usize {
        match &self.storage {
            EnsembleStorage::Flat(trees) => trees.iter().map(FlatTree::num_nodes).sum(),
            EnsembleStorage::Oblivious(trees) => trees.iter().map(ObliviousTree::num_nodes).sum(),
        }
    }

    /// Total leaf count summed across all trees in the ensemble.
    #[inline]
    pub fn total_leaves(&self) -> usize {
        match &self.storage {
            EnsembleStorage::Flat(trees) => trees.iter().map(|t| t.num_leaves() as usize).sum(),
            EnsembleStorage::Oblivious(trees) => {
                trees.iter().map(|t| t.num_leaves() as usize).sum()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    fn sample_three_leaf_nodes() -> Vec<TreeNode> {
        //        0 (f0 <= 1.5)
        //       / \
        //      1   2 (leaf 0, val = -0.25)
        //     / \
        //    3   4  (leaf 1, val = 0.5; leaf 2, val = 1.25)
        vec![
            TreeNode::numerical_split(0, 1.5, 1, 2, true, 0),
            TreeNode::numerical_split(1, -0.5, 3, 4, false, 1),
            TreeNode::leaf(-0.25, 0, 1),
            TreeNode::leaf(0.5, 1, 2),
            TreeNode::leaf(1.25, 2, 2),
        ]
    }

    fn sample_three_leaf_stats() -> Vec<TreeNodeStat> {
        vec![
            TreeNodeStat {
                sum_hess: 100.0,
                base_value: 0.1,
                split_gain: 12.5,
                sample_count: 100,
                parent: LEAF_NODE_INDEX,
            },
            TreeNodeStat {
                sum_hess: 60.0,
                base_value: 0.8,
                split_gain: 4.2,
                sample_count: 60,
                parent: 0,
            },
            TreeNodeStat {
                sum_hess: 40.0,
                base_value: -0.25,
                split_gain: 0.0,
                sample_count: 40,
                parent: 0,
            },
            TreeNodeStat {
                sum_hess: 25.0,
                base_value: 0.5,
                split_gain: 0.0,
                sample_count: 25,
                parent: 1,
            },
            TreeNodeStat {
                sum_hess: 35.0,
                base_value: 1.25,
                split_gain: 0.0,
                sample_count: 35,
                parent: 1,
            },
        ]
    }

    #[test]
    fn m3_t14_tree_node_layout_alignment_and_send_sync() {
        assert_eq!(core::mem::size_of::<TreeNode>(), 32);
        assert_eq!(core::mem::align_of::<TreeNode>(), 32);
        assert_send_sync::<TreeNode>();
        assert_send_sync::<TreeNodeStat>();
        assert_send_sync::<PostTransform>();
        assert_send_sync::<FlatTree>();
        assert_send_sync::<TreeEnsemble>();

        let stump = FlatTree::try_stump(4, 0.75, None).unwrap();
        assert!(stump.nodes().as_ptr().addr().is_multiple_of(64));
        assert_eq!(stump.num_nodes(), 1);
        assert_eq!(stump.num_leaves(), 1);
        assert_eq!(stump.max_depth(), 0);
        assert!(!stump.has_categorical_splits());

        let tree = FlatTree::try_new(
            4,
            &sample_three_leaf_nodes(),
            Some(sample_three_leaf_stats()),
            Vec::new(),
        )
        .unwrap();
        assert!(tree.nodes().as_ptr().addr().is_multiple_of(64));
        assert!(tree.nodes_aligned().as_ptr().addr().is_multiple_of(64));
        assert_eq!(tree.n_features(), 4);
        assert_eq!(tree.num_nodes(), 5);
        assert_eq!(tree.num_leaves(), 3);
        assert_eq!(tree.max_depth(), 2);
        assert_eq!(tree.stats().unwrap().len(), 5);
        assert!(tree.cat_bitsets().is_empty());

        // Also verify try_from_aligned retains 64B alignment without copying.
        let mut aligned = AlignedVec::<TreeNode, 64>::try_with_capacity(5).unwrap();
        for &n in &sample_three_leaf_nodes() {
            aligned.try_push(n).unwrap();
        }
        let orig_ptr = aligned.as_ptr().addr();
        let from_aligned = FlatTree::try_from_aligned(4, aligned, None, Vec::new()).unwrap();
        assert_eq!(from_aligned.nodes().as_ptr().addr(), orig_ptr);
        assert!(from_aligned.nodes().as_ptr().addr().is_multiple_of(64));
    }

    #[test]
    fn m3_t14_flat_tree_rejects_structural_and_domain_violations() {
        // Zero features & empty nodes & even node count.
        assert!(matches!(
            FlatTree::try_new(0, &[TreeNode::leaf(0.0, 0, 0)], None, Vec::new()),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            FlatTree::try_new(2, &[], None, Vec::new()),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            FlatTree::try_new(
                2,
                &[TreeNode::leaf(0.0, 0, 0), TreeNode::leaf(1.0, 1, 0)],
                None,
                Vec::new()
            ),
            Err(ArborError::InvalidData { .. })
        ));

        // Self-loop / cycle (left_child == idx).
        let mut self_loop = sample_three_leaf_nodes();
        self_loop[1].left_child = 1;
        assert!(matches!(
            FlatTree::try_new(2, &self_loop, None, Vec::new()),
            Err(ArborError::InvalidData { .. })
        ));

        // Backward edge (child < idx).
        let mut backward = sample_three_leaf_nodes();
        backward[1].right_child_or_leaf_id = 0;
        assert!(matches!(
            FlatTree::try_new(2, &backward, None, Vec::new()),
            Err(ArborError::InvalidData { .. })
        ));

        // Out-of-bounds child index.
        let mut oob_child = sample_three_leaf_nodes();
        oob_child[1].right_child_or_leaf_id = 5;
        assert!(matches!(
            FlatTree::try_new(2, &oob_child, None, Vec::new()),
            Err(ArborError::InvalidData { .. })
        ));

        // Duplicate children (left_child == right_child).
        let mut same_children = sample_three_leaf_nodes();
        same_children[1].right_child_or_leaf_id = 3;
        assert!(matches!(
            FlatTree::try_new(2, &same_children, None, Vec::new()),
            Err(ArborError::InvalidData { .. })
        ));

        // Diamond / shared child (in-degree 2) & unreachable sibling.
        let diamond = vec![
            TreeNode::numerical_split(0, 0.0, 1, 2, true, 0),
            TreeNode::numerical_split(0, -1.0, 3, 4, true, 1),
            TreeNode::numerical_split(0, 1.0, 4, 5, true, 1),
            TreeNode::leaf(0.0, 0, 2),
            TreeNode::leaf(1.0, 1, 2),
            TreeNode::leaf(2.0, 2, 2),
            TreeNode::leaf(3.0, 3, 2),
        ];
        assert!(matches!(
            FlatTree::try_new(2, &diamond, None, Vec::new()),
            Err(ArborError::InvalidData { .. })
        ));

        // Unreachable trailing nodes (root is a leaf, nodes 1..3 disconnected).
        let disconnected = vec![
            TreeNode::leaf(0.0, 0, 0),
            TreeNode::leaf(1.0, 1, 0),
            TreeNode::leaf(2.0, 2, 0),
        ];
        assert!(matches!(
            FlatTree::try_new(2, &disconnected, None, Vec::new()),
            Err(ArborError::InvalidData { .. })
        ));

        // Duplicate leaf_id & out-of-range leaf_id.
        let mut dup_leaf = sample_three_leaf_nodes();
        dup_leaf[4].right_child_or_leaf_id = 1;
        assert!(matches!(
            FlatTree::try_new(2, &dup_leaf, None, Vec::new()),
            Err(ArborError::InvalidData { .. })
        ));

        let mut oob_leaf_id = sample_three_leaf_nodes();
        oob_leaf_id[4].right_child_or_leaf_id = 3;
        assert!(matches!(
            FlatTree::try_new(2, &oob_leaf_id, None, Vec::new()),
            Err(ArborError::InvalidData { .. })
        ));

        // Non-finite leaf values (NaN, +inf, -inf).
        for bad_leaf in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut nodes = sample_three_leaf_nodes();
            nodes[2].threshold_or_value = bad_leaf;
            assert!(matches!(
                FlatTree::try_new(2, &nodes, None, Vec::new()),
                Err(ArborError::InvalidFloat { index: 2, .. })
            ));
        }

        // Feature out of bounds.
        let mut oob_feat = sample_three_leaf_nodes();
        oob_feat[1].feature = 2;
        assert!(matches!(
            FlatTree::try_new(2, &oob_feat, None, Vec::new()),
            Err(ArborError::InvalidData { .. })
        ));

        // NaN and -inf thresholds rejected; +inf threshold accepted.
        for bad_thresh in [f64::NAN, f64::NEG_INFINITY] {
            let mut nodes = sample_three_leaf_nodes();
            nodes[0].threshold_or_value = bad_thresh;
            assert!(matches!(
                FlatTree::try_new(2, &nodes, None, Vec::new()),
                Err(ArborError::InvalidFloat { index: 0, .. })
            ));
        }
        let mut pos_inf_thresh = sample_three_leaf_nodes();
        pos_inf_thresh[0].threshold_or_value = f64::INFINITY;
        assert!(FlatTree::try_new(2, &pos_inf_thresh, None, Vec::new()).is_ok());

        // Unknown flags, reserved != 0, mismatched depth, leaf with wrong left_child / split flag.
        let mut bad_flag = sample_three_leaf_nodes();
        bad_flag[0].flags |= 0x80;
        assert!(matches!(
            FlatTree::try_new(2, &bad_flag, None, Vec::new()),
            Err(ArborError::InvalidData { .. })
        ));

        let mut bad_reserved = sample_three_leaf_nodes();
        bad_reserved[2].reserved = 1;
        assert!(matches!(
            FlatTree::try_new(2, &bad_reserved, None, Vec::new()),
            Err(ArborError::InvalidData { .. })
        ));

        let mut bad_depth = sample_three_leaf_nodes();
        bad_depth[3].depth = 1;
        assert!(matches!(
            FlatTree::try_new(2, &bad_depth, None, Vec::new()),
            Err(ArborError::InvalidData { .. })
        ));

        let mut bad_leaf_child = sample_three_leaf_nodes();
        bad_leaf_child[2].left_child = 0;
        assert!(matches!(
            FlatTree::try_new(2, &bad_leaf_child, None, Vec::new()),
            Err(ArborError::InvalidData { .. })
        ));

        let mut bad_leaf_flag = sample_three_leaf_nodes();
        bad_leaf_flag[2].flags |= NODE_FLAG_DEFAULT_LEFT;
        assert!(matches!(
            FlatTree::try_new(2, &bad_leaf_flag, None, Vec::new()),
            Err(ArborError::InvalidData { .. })
        ));

        // Numerical node with non-zero cat_bitset metadata rejected.
        let mut bad_num_cat = sample_three_leaf_nodes();
        bad_num_cat[0].cat_bitset_words = 1;
        assert!(matches!(
            FlatTree::try_new(2, &bad_num_cat, None, vec![0x1]),
            Err(ArborError::InvalidData { .. })
        ));

        // Categorical bitset validation (0 words, OOB range, offset overflow, non-zero threshold).
        let cat_ok = vec![
            TreeNode::categorical_split(0, 0, 2, 1, 2, true, 0),
            TreeNode::leaf(-1.0, 0, 1),
            TreeNode::leaf(1.0, 1, 1),
        ];
        let valid_cat = FlatTree::try_new(2, &cat_ok, None, vec![0b1010, 0b01]).unwrap();
        assert!(valid_cat.has_categorical_splits());

        let mut cat_zero_words = cat_ok.clone();
        cat_zero_words[0].cat_bitset_words = 0;
        assert!(matches!(
            FlatTree::try_new(2, &cat_zero_words, None, vec![0b1010, 0b01]),
            Err(ArborError::InvalidData { .. })
        ));

        assert!(matches!(
            FlatTree::try_new(2, &cat_ok, None, vec![0b1010]),
            Err(ArborError::InvalidData { .. })
        ));

        let mut cat_overflow = cat_ok.clone();
        cat_overflow[0].cat_bitset_offset = u32::MAX;
        assert!(matches!(
            FlatTree::try_new(2, &cat_overflow, None, vec![0b1010, 0b01]),
            Err(ArborError::InvalidData { .. })
        ));

        let mut cat_bad_thresh = cat_ok;
        cat_bad_thresh[0].threshold_or_value = 1.0;
        assert!(matches!(
            FlatTree::try_new(2, &cat_bad_thresh, None, vec![0b1010, 0b01]),
            Err(ArborError::InvalidData { .. })
        ));

        // Stats validation (length mismatch, negative/NaN fields, zero samples, bad parent, leaf gain).
        let nodes = sample_three_leaf_nodes();
        let mut short_stats = sample_three_leaf_stats();
        short_stats.pop();
        assert!(matches!(
            FlatTree::try_new(2, &nodes, Some(short_stats), Vec::new()),
            Err(ArborError::ShapeMismatch {
                expected: 5,
                actual: 4,
                ..
            })
        ));

        let mut neg_hess = sample_three_leaf_stats();
        neg_hess[1].sum_hess = -0.1;
        assert!(matches!(
            FlatTree::try_new(2, &nodes, Some(neg_hess), Vec::new()),
            Err(ArborError::InvalidData { .. })
        ));

        let mut nan_base = sample_three_leaf_stats();
        nan_base[0].base_value = f64::NAN;
        assert!(matches!(
            FlatTree::try_new(2, &nodes, Some(nan_base), Vec::new()),
            Err(ArborError::InvalidFloat { index: 0, .. })
        ));

        let mut leaf_gain = sample_three_leaf_stats();
        leaf_gain[2].split_gain = 0.5;
        assert!(matches!(
            FlatTree::try_new(2, &nodes, Some(leaf_gain), Vec::new()),
            Err(ArborError::InvalidData { .. })
        ));

        let mut zero_cnt = sample_three_leaf_stats();
        zero_cnt[3].sample_count = 0;
        assert!(matches!(
            FlatTree::try_new(2, &nodes, Some(zero_cnt), Vec::new()),
            Err(ArborError::InvalidData { .. })
        ));

        let mut bad_parent = sample_three_leaf_stats();
        bad_parent[4].parent = 0;
        assert!(matches!(
            FlatTree::try_new(2, &nodes, Some(bad_parent), Vec::new()),
            Err(ArborError::InvalidData { .. })
        ));
    }

    #[test]
    fn flat_tree_deep_chain_saturates_u8_depth_and_preserves_u32_max_depth() {
        const TARGET_DEPTH: u32 = 258;
        let mut nodes = Vec::with_capacity((2 * TARGET_DEPTH + 1) as usize);
        for d in 0..TARGET_DEPTH {
            let idx = 2 * d;
            let u8_d = d.min(u32::from(u8::MAX)) as u8;
            let leaf_u8_d = (d + 1).min(u32::from(u8::MAX)) as u8;
            nodes.push(TreeNode::numerical_split(
                0,
                f64::from(d),
                idx + 1,
                idx + 2,
                true,
                u8_d,
            ));
            nodes.push(TreeNode::leaf(f64::from(d), d, leaf_u8_d));
        }
        nodes.push(TreeNode::leaf(
            f64::from(TARGET_DEPTH),
            TARGET_DEPTH,
            u8::MAX,
        ));

        let tree = FlatTree::try_new(1, &nodes, None, Vec::new()).unwrap();
        assert_eq!(tree.max_depth(), TARGET_DEPTH);
        assert_eq!(tree.num_leaves(), TARGET_DEPTH + 1);
        assert_eq!(tree.nodes().last().unwrap().depth, u8::MAX);
    }

    #[test]
    fn tree_ensemble_validation_and_incremental_push() {
        let t1 = FlatTree::try_new(3, &sample_three_leaf_nodes(), None, Vec::new()).unwrap();
        let t_wrong = FlatTree::try_stump(2, 0.0, None).unwrap();

        // Zero features, empty base_scores, non-finite base_scores.
        assert!(matches!(
            TreeEnsemble::try_new(0, vec![0.0], PostTransform::Identity, Vec::new()),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            TreeEnsemble::try_new(3, Vec::new(), PostTransform::Identity, Vec::new()),
            Err(ArborError::InvalidConfig {
                field: "base_scores",
                ..
            })
        ));
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(matches!(
                TreeEnsemble::try_new(3, vec![0.0, bad], PostTransform::Identity, Vec::new()),
                Err(ArborError::InvalidFloat { index: 1, .. })
            ));
        }

        // PostTransform compatibility.
        assert!(matches!(
            TreeEnsemble::try_new(3, vec![0.0, 0.0], PostTransform::Sigmoid, Vec::new()),
            Err(ArborError::InvalidConfig {
                field: "post_transform",
                ..
            })
        ));
        assert!(matches!(
            TreeEnsemble::try_new(3, vec![0.0, 0.0], PostTransform::Softmax, Vec::new()),
            Err(ArborError::InvalidConfig {
                field: "post_transform",
                ..
            })
        ));
        assert!(
            TreeEnsemble::try_new(3, vec![0.0, 0.0, 0.0], PostTransform::Softmax, Vec::new())
                .is_ok()
        );

        // Tree feature mismatch in try_new and push_tree.
        assert!(matches!(
            TreeEnsemble::try_new(3, vec![0.0], PostTransform::Identity, vec![t_wrong.clone()]),
            Err(ArborError::ShapeMismatch {
                expected: 3,
                actual: 2,
                ..
            })
        ));

        let mut ens = TreeEnsemble::try_empty(3, vec![0.5], PostTransform::Sigmoid).unwrap();
        ens.reserve_trees(4);
        assert_eq!(ens.num_trees(), 0);
        assert_eq!(ens.max_depth(), 0);
        assert_eq!(ens.total_nodes(), 0);
        assert_eq!(ens.total_leaves(), 0);
        assert!(!ens.has_categorical_splits());

        assert!(matches!(
            ens.push_tree(t_wrong),
            Err(ArborError::ShapeMismatch {
                expected: 3,
                actual: 2,
                ..
            })
        ));
        ens.push_tree(t1).unwrap();
        assert_eq!(ens.num_trees(), 1);
        assert_eq!(ens.max_depth(), 2);
        assert_eq!(ens.total_nodes(), 5);
        assert_eq!(ens.total_leaves(), 3);
    }

    // M5-T01
    #[test]
    fn m5_t01_post_transform_exp_and_truncate_trees() {
        // PostTransform::Exp requires num_outputs == 1.
        assert!(TreeEnsemble::try_empty(3, vec![0.25], PostTransform::Exp).is_ok());
        for bad_bases in [vec![0.0, 0.0], vec![0.0, 0.0, 0.0]] {
            assert!(matches!(
                TreeEnsemble::try_empty(3, bad_bases, PostTransform::Exp),
                Err(ArborError::InvalidConfig {
                    field: "post_transform",
                    ..
                })
            ));
        }

        // Scalar ensemble truncation recomputes has_categorical accurately.
        let num_tree = FlatTree::try_new(3, &sample_three_leaf_nodes(), None, Vec::new()).unwrap();
        let cat_tree = FlatTree::try_new(
            3,
            &[
                TreeNode::categorical_split(0, 0, 1, 1, 2, false, 0),
                TreeNode::leaf(-0.5, 0, 1),
                TreeNode::leaf(0.5, 1, 1),
            ],
            None,
            vec![0b101],
        )
        .unwrap();

        let mut ens = TreeEnsemble::try_new(
            3,
            vec![0.0],
            PostTransform::Exp,
            vec![num_tree.clone(), num_tree.clone(), cat_tree.clone()],
        )
        .unwrap();
        assert!(ens.has_categorical_splits());
        assert_eq!(ens.num_trees(), 3);

        // Out-of-bounds keep_trees rejected without mutating ensemble.
        assert!(matches!(
            ens.truncate_trees(4),
            Err(ArborError::InvalidConfig {
                field: "keep_trees",
                ..
            })
        ));
        assert_eq!(ens.num_trees(), 3);
        assert!(ens.has_categorical_splits());

        // Dropping trailing categorical tree clears has_categorical.
        ens.truncate_trees(2).unwrap();
        assert_eq!(ens.num_trees(), 2);
        assert!(!ens.has_categorical_splits());

        ens.truncate_trees(0).unwrap();
        assert_eq!(ens.num_trees(), 0);
        assert!(!ens.has_categorical_splits());

        // Retained early categorical tree keeps has_categorical = true.
        let mut ens_early_cat = TreeEnsemble::try_new(
            3,
            vec![0.0],
            PostTransform::Identity,
            vec![cat_tree.clone(), num_tree.clone(), num_tree.clone()],
        )
        .unwrap();
        ens_early_cat.truncate_trees(2).unwrap();
        assert_eq!(ens_early_cat.num_trees(), 2);
        assert!(ens_early_cat.has_categorical_splits());

        // Multi-output (K = 3) ensemble rejects non-multiples of num_outputs.
        let mut multi = TreeEnsemble::try_new(
            3,
            vec![0.0, 0.0, 0.0],
            PostTransform::Softmax,
            vec![
                num_tree.clone(),
                num_tree.clone(),
                num_tree.clone(),
                num_tree.clone(),
                cat_tree,
                num_tree,
            ],
        )
        .unwrap();
        assert!(multi.has_categorical_splits());
        for bad_keep in [1usize, 2, 4, 5, 7, 9] {
            assert!(matches!(
                multi.truncate_trees(bad_keep),
                Err(ArborError::InvalidConfig {
                    field: "keep_trees",
                    ..
                })
            ));
        }
        assert_eq!(multi.num_trees(), 6);
        multi.truncate_trees(3).unwrap();
        assert_eq!(multi.num_trees(), 3);
        assert!(!multi.has_categorical_splits());
        multi.truncate_trees(0).unwrap();
        assert_eq!(multi.num_trees(), 0);
    }

    #[test]
    fn m6_extended_routing_flags_validation_and_accessors() {
        // Layout stays strictly 32-byte aligned & sized.
        assert_eq!(core::mem::size_of::<TreeNode>(), 32);
        assert_eq!(core::mem::align_of::<TreeNode>(), 32);
        assert_eq!(NODE_FLAG_STRICT_LT, 0x08);
        assert_eq!(NODE_FLAG_ZERO_AS_MISSING, 0x10);
        assert_eq!(NODE_FLAG_CAT_RIGHT_BITSET, 0x20);
        assert_eq!(TreeNode::FLAG_STRICT_LT, NODE_FLAG_STRICT_LT);
        assert_eq!(TreeNode::FLAG_ZERO_AS_MISSING, NODE_FLAG_ZERO_AS_MISSING);
        assert_eq!(TreeNode::FLAG_CAT_RIGHT_BITSET, NODE_FLAG_CAT_RIGHT_BITSET);
        assert_eq!(
            TreeNode::LGB_ZERO_THRESHOLD.to_bits(),
            (1e-35_f32 as f64).to_bits()
        );

        // Native tree has has_extended_routing() == false.
        let native = FlatTree::try_new(2, &sample_three_leaf_nodes(), None, Vec::new()).unwrap();
        assert!(!native.has_extended_routing());

        // Valid numerical extended flags (strict_lt, zero_as_missing, and both together).
        for (strict_lt, zero_as_missing) in [(true, false), (false, true), (true, true)] {
            let root = TreeNode::numerical_split_with_flags(
                0,
                1.25,
                1,
                2,
                true,
                strict_lt,
                zero_as_missing,
                0,
            );
            assert_eq!(root.is_strict_lt(), strict_lt);
            assert_eq!(root.is_zero_as_missing(), zero_as_missing);
            assert!(!root.is_cat_right_bitset());
            assert!(root.has_extended_routing());
            let tree = FlatTree::try_new(
                2,
                &[root, TreeNode::leaf(-1.0, 0, 1), TreeNode::leaf(1.0, 1, 1)],
                None,
                Vec::new(),
            )
            .unwrap();
            assert!(tree.has_extended_routing());
            assert!(!tree.has_categorical_splits());
        }

        // Valid categorical right-bitset node.
        let cat_right = TreeNode::categorical_split_right_bitset(1, 0, 1, 1, 2, true, 0);
        assert!(cat_right.is_categorical());
        assert!(cat_right.is_cat_right_bitset());
        assert!(!cat_right.is_strict_lt());
        assert!(!cat_right.is_zero_as_missing());
        assert!(cat_right.has_extended_routing());
        let cat_tree = FlatTree::try_new(
            2,
            &[
                cat_right,
                TreeNode::leaf(-0.5, 0, 1),
                TreeNode::leaf(0.5, 1, 1),
            ],
            None,
            vec![0b101],
        )
        .unwrap();
        assert!(cat_tree.has_categorical_splits());
        assert!(cat_tree.has_extended_routing());

        // Ensemble tracks has_extended_routing across try_new, push_tree, and truncate_trees.
        let mut ens =
            TreeEnsemble::try_new(2, vec![0.0], PostTransform::Identity, vec![native.clone()])
                .unwrap();
        assert!(!ens.has_extended_routing());
        ens.push_tree(cat_tree.clone()).unwrap();
        assert!(ens.has_extended_routing());
        ens.truncate_trees(1).unwrap();
        assert!(!ens.has_extended_routing());

        // Reject unknown upper bits (0x40, 0x80).
        for bad_bit in [0x40u8, 0x80u8, 0xC0u8] {
            let mut nodes = sample_three_leaf_nodes();
            nodes[0].flags |= bad_bit;
            assert!(matches!(
                FlatTree::try_new(2, &nodes, None, Vec::new()),
                Err(ArborError::InvalidData { .. })
            ));
        }

        // Reject categorical-only flag on numerical node.
        let mut num_with_cat_right = sample_three_leaf_nodes();
        num_with_cat_right[0].flags |= NODE_FLAG_CAT_RIGHT_BITSET;
        assert!(matches!(
            FlatTree::try_new(2, &num_with_cat_right, None, Vec::new()),
            Err(ArborError::InvalidData { .. })
        ));

        // Reject numerical-only flags on categorical nodes.
        for bad_num_flag in [
            NODE_FLAG_STRICT_LT,
            NODE_FLAG_ZERO_AS_MISSING,
            NODE_FLAG_STRICT_LT | NODE_FLAG_ZERO_AS_MISSING,
        ] {
            let mut cat_bad = vec![
                TreeNode::categorical_split(0, 0, 1, 1, 2, false, 0),
                TreeNode::leaf(0.0, 0, 1),
                TreeNode::leaf(1.0, 1, 1),
            ];
            cat_bad[0].flags |= bad_num_flag;
            assert!(matches!(
                FlatTree::try_new(2, &cat_bad, None, vec![0b1]),
                Err(ArborError::InvalidData { .. })
            ));
        }

        // Reject every extended flag on leaf nodes.
        for bad_leaf_flag in [
            NODE_FLAG_STRICT_LT,
            NODE_FLAG_ZERO_AS_MISSING,
            NODE_FLAG_CAT_RIGHT_BITSET,
            0x40,
            0x80,
        ] {
            let mut leaf_bad = sample_three_leaf_nodes();
            leaf_bad[2].flags |= bad_leaf_flag;
            assert!(matches!(
                FlatTree::try_new(2, &leaf_bad, None, Vec::new()),
                Err(ArborError::InvalidData { .. })
            ));
        }
    }

    #[test]
    fn leaf_node_indices_maps_every_dense_leaf_id_to_flat_node_index() {
        let stump = FlatTree::try_stump(2, 1.5, None).unwrap();
        assert_eq!(stump.leaf_node_indices(), &[0]);

        // Non-monotonic dense leaf IDs relative to topological node order:
        // node 2 -> leaf_id 2, node 3 -> leaf_id 0, node 4 -> leaf_id 1.
        let nodes = vec![
            TreeNode::numerical_split(0, 1.5, 1, 2, true, 0),
            TreeNode::numerical_split(1, -0.5, 3, 4, false, 1),
            TreeNode::leaf(-0.25, 2, 1),
            TreeNode::leaf(0.5, 0, 2),
            TreeNode::leaf(1.25, 1, 2),
        ];
        let tree = FlatTree::try_new(2, &nodes, None, Vec::new()).unwrap();
        assert_eq!(tree.leaf_node_indices(), &[3, 4, 2]);
        for (lid, &node_idx) in tree.leaf_node_indices().iter().enumerate() {
            let node = &tree.nodes()[node_idx as usize];
            assert!(node.is_leaf());
            assert_eq!(node.leaf_id() as usize, lid);
        }
    }

    #[test]
    fn post_transform_sigmoid_accepts_scalar_and_multiclass_ova_arity() {
        assert!(TreeEnsemble::try_empty(3, vec![0.0], PostTransform::Sigmoid).is_ok());
        assert!(TreeEnsemble::try_empty(3, vec![0.0, 0.1, -0.2], PostTransform::Sigmoid).is_ok());
        assert!(
            TreeEnsemble::try_empty(3, vec![0.0, 0.1, -0.2, 0.3, -0.4], PostTransform::Sigmoid)
                .is_ok()
        );
        // Binary two-output Sigmoid remains explicitly rejected.
        assert!(matches!(
            TreeEnsemble::try_empty(3, vec![0.0, 0.0], PostTransform::Sigmoid),
            Err(ArborError::InvalidConfig {
                field: "post_transform",
                ..
            })
        ));
    }

    #[test]
    fn scale_leaves_and_ensemble_scaling_are_atomic_and_canonical() {
        let mut tree = FlatTree::try_new(
            4,
            &sample_three_leaf_nodes(),
            Some(sample_three_leaf_stats()),
            Vec::new(),
        )
        .unwrap();
        let orig = tree.clone();

        // Non-finite factors rejected without mutation.
        for bad_factor in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(matches!(
                tree.scale_leaves(bad_factor),
                Err(ArborError::InvalidFloat { index: 0, .. })
            ));
            assert_eq!(tree, orig);
        }

        // Valid scaling updates leaf values and all TreeNodeStat::base_value entries, while
        // preserving split thresholds, sum_hess, split_gain, sample_count, parent, and leaf map.
        tree.scale_leaves(0.25).unwrap();
        assert_eq!(tree.nodes()[0].threshold(), 1.5);
        assert_eq!(tree.nodes()[1].threshold(), -0.5);
        assert_eq!(tree.nodes()[2].leaf_value(), -0.25 * 0.25);
        assert_eq!(tree.nodes()[3].leaf_value(), 0.5 * 0.25);
        assert_eq!(tree.nodes()[4].leaf_value(), 1.25 * 0.25);
        let stats = tree.stats().unwrap();
        let orig_stats = orig.stats().unwrap();
        for (st, ost) in stats.iter().zip(orig_stats) {
            assert_eq!(st.base_value, ost.base_value * 0.25);
            assert_eq!(st.sum_hess, ost.sum_hess);
            assert_eq!(st.split_gain, ost.split_gain);
            assert_eq!(st.sample_count, ost.sample_count);
            assert_eq!(st.parent, ost.parent);
        }
        assert_eq!(tree.leaf_node_indices(), orig.leaf_node_indices());

        // Scaling by -0.0 canonicalizes every leaf and base_value to +0.0 (no negative zero).
        let mut zeroed = orig.clone();
        zeroed.scale_leaves(-0.0).unwrap();
        for node in zeroed.nodes() {
            if node.is_leaf() {
                assert_eq!(node.leaf_value().to_bits(), 0.0_f64.to_bits());
            }
        }
        for st in zeroed.stats().unwrap() {
            assert_eq!(st.base_value.to_bits(), 0.0_f64.to_bits());
        }

        // Overflow on a later leaf fails preflight and leaves earlier leaves + stats untouched.
        let mut huge_leaf_nodes = sample_three_leaf_nodes();
        huge_leaf_nodes[4].threshold_or_value = 1e308;
        let mut huge_leaf_stats = sample_three_leaf_stats();
        huge_leaf_stats[4].base_value = 1e308;
        let mut huge_leaf_tree =
            FlatTree::try_new(4, &huge_leaf_nodes, Some(huge_leaf_stats), Vec::new()).unwrap();
        let huge_leaf_orig = huge_leaf_tree.clone();
        assert!(matches!(
            huge_leaf_tree.scale_leaves(10.0),
            Err(ArborError::InvalidFloat { index: 4, value, .. }) if value == f64::INFINITY
        ));
        assert_eq!(huge_leaf_tree, huge_leaf_orig);

        // Overflow on an internal TreeNodeStat::base_value (while leaves stay finite) fails
        // preflight and leaves every leaf and stat completely untouched.
        let mut huge_stat_stats = sample_three_leaf_stats();
        huge_stat_stats[1].base_value = -1e308;
        let mut huge_stat_tree = FlatTree::try_new(
            4,
            &sample_three_leaf_nodes(),
            Some(huge_stat_stats),
            Vec::new(),
        )
        .unwrap();
        let huge_stat_orig = huge_stat_tree.clone();
        assert!(matches!(
            huge_stat_tree.scale_leaves(10.0),
            Err(ArborError::InvalidFloat { index: 1, value, .. }) if value == f64::NEG_INFINITY
        ));
        assert_eq!(huge_stat_tree, huge_stat_orig);

        // TreeEnsemble::scale_tree & scale_all_trees (including cross-tree atomic rollback).
        let mut ens = TreeEnsemble::try_new(
            4,
            vec![0.1],
            PostTransform::Identity,
            vec![orig.clone(), huge_leaf_orig.clone()],
        )
        .unwrap();
        let ens_orig = ens.clone();

        // Out-of-bounds tree_idx rejected.
        assert!(matches!(
            ens.scale_tree(2, 0.5),
            Err(ArborError::InvalidData { .. })
        ));
        assert_eq!(ens, ens_orig);

        // Cross-tree overflow in scale_all_trees leaves tree 0 AND tree 1 completely untouched.
        assert!(matches!(
            ens.scale_all_trees(10.0),
            Err(ArborError::InvalidFloat { index: 4, value, .. }) if value == f64::INFINITY
        ));
        assert_eq!(ens, ens_orig);

        // scale_tree modifies only the targeted tree.
        ens.scale_tree(0, 0.5).unwrap();
        assert_eq!(ens.flat_trees().unwrap()[0].nodes()[2].leaf_value(), -0.125);
        assert_eq!(ens.flat_trees().unwrap()[1], huge_leaf_orig);

        // scale_all_trees scales every tree cleanly.
        ens.scale_all_trees(0.5).unwrap();
        assert_eq!(
            ens.flat_trees().unwrap()[0].nodes()[2].leaf_value(),
            -0.0625
        );
        assert_eq!(
            ens.flat_trees().unwrap()[1].nodes()[4].leaf_value(),
            0.5e308
        );

        // Empty ensemble: finite factor succeeds, non-finite factor rejected.
        let mut empty = TreeEnsemble::try_empty(4, vec![0.0], PostTransform::Identity).unwrap();
        empty.scale_all_trees(0.5).unwrap();
        assert!(matches!(
            empty.scale_all_trees(f64::NAN),
            Err(ArborError::InvalidFloat { index: 0, .. })
        ));
    }

    /// Independent scalar reference evaluator for an [`ObliviousSplit`] / [`TreeNode`] 5-flag rule.
    fn oracle_eval_split_goes_left(
        fval: f64,
        threshold: f64,
        flags: u8,
        cat_bitset_offset: u32,
        cat_bitset_words: u16,
        cat_bitsets: &[u64],
    ) -> bool {
        let default_left = (flags & NODE_FLAG_DEFAULT_LEFT) != 0;
        let is_cat = (flags & NODE_FLAG_CATEGORICAL) != 0;
        if is_cat {
            if fval.is_nan() {
                return default_left;
            }
            let v = canonicalize_f64(fval);
            let is_right_bitset = (flags & NODE_FLAG_CAT_RIGHT_BITSET) != 0;
            if v < 0.0 || v.fract() != 0.0 {
                return if is_right_bitset { true } else { default_left };
            }
            let code = v as u64;
            let word_idx = (code >> 6) as usize;
            let bit_idx = (code & 63) as u32;
            let in_bitset = if word_idx < usize::from(cat_bitset_words) {
                let word = cat_bitsets[cat_bitset_offset as usize + word_idx];
                ((word >> bit_idx) & 1) != 0
            } else {
                false
            };
            if is_right_bitset {
                !in_bitset
            } else {
                in_bitset
            }
        } else {
            let zero_as_missing = (flags & NODE_FLAG_ZERO_AS_MISSING) != 0;
            if fval.is_nan() || (zero_as_missing && fval.abs() <= LGB_ZERO_AS_MISSING_THRESHOLD) {
                return default_left;
            }
            if (flags & NODE_FLAG_STRICT_LT) != 0 {
                fval < threshold
            } else {
                fval <= threshold
            }
        }
    }

    fn oracle_eval_oblivious<'a>(tree: &'a ObliviousTree, row: &[f64]) -> (u32, &'a [f64]) {
        let mut idx = 0usize;
        for split in tree.splits() {
            let goes_left = oracle_eval_split_goes_left(
                row[split.feature as usize],
                split.threshold,
                split.flags,
                split.cat_bitset_offset,
                split.cat_bitset_words,
                tree.cat_bitsets(),
            );
            idx = (idx << 1) | usize::from(!goes_left);
        }
        let lid = idx as u32;
        (lid, tree.leaf_value_slice(lid).unwrap())
    }

    fn oracle_eval_flat<'a>(tree: &'a FlatTree, row: &[f64]) -> (u32, &'a [f64]) {
        let nodes = tree.nodes();
        let mut cur = 0usize;
        while !nodes[cur].is_leaf() {
            let n = &nodes[cur];
            let goes_left = oracle_eval_split_goes_left(
                row[n.feature as usize],
                n.threshold_or_value,
                n.flags,
                n.cat_bitset_offset,
                n.cat_bitset_words,
                tree.cat_bitsets(),
            );
            cur = if goes_left {
                n.left_child as usize
            } else {
                n.right_child_or_leaf_id as usize
            };
        }
        let lid = nodes[cur].leaf_id();
        (lid, tree.leaf_value_slice(lid).unwrap())
    }

    #[test]
    fn v03_flat_tree_vector_leaf_slab_invariants_and_anti_oom() {
        assert_eq!(core::mem::size_of::<TreeNode>(), 32);
        assert_eq!(core::mem::align_of::<TreeNode>(), 32);

        // Scalar tree has leaf_vector_dim == 1, leaf_values == None, and 1-element leaf_value_slice.
        let scalar = FlatTree::try_new(4, &sample_three_leaf_nodes(), None, Vec::new()).unwrap();
        assert_eq!(scalar.leaf_vector_dim(), 1);
        assert!(scalar.leaf_values().is_none());
        assert_eq!(scalar.leaf_value_slice(0), Some(&[-0.25][..]));
        assert_eq!(scalar.leaf_value_slice(1), Some(&[0.5][..]));
        assert_eq!(scalar.leaf_value_slice(2), Some(&[1.25][..]));
        assert_eq!(scalar.leaf_value_slice(3), None);

        // Vector-leaf FlatTree (3 leaves x K=4 outputs = 12 f64s, 64B aligned).
        let vals: Vec<f64> = (0..12).map(|i| (i as f64) * 0.25 - 1.5).collect();
        let mut vtree = FlatTree::try_new_vector(
            4,
            &sample_three_leaf_nodes(),
            4,
            Some(&vals),
            Some(sample_three_leaf_stats()),
            Vec::new(),
        )
        .unwrap();
        assert_eq!(vtree.leaf_vector_dim(), 4);
        assert!(
            vtree
                .leaf_values_aligned()
                .unwrap()
                .as_ptr()
                .addr()
                .is_multiple_of(64)
        );
        assert_eq!(vtree.leaf_values(), Some(vals.as_slice()));
        assert_eq!(vtree.leaf_value_slice(0), Some(&vals[0..4]));
        assert_eq!(vtree.leaf_value_slice(1), Some(&vals[4..8]));
        assert_eq!(vtree.leaf_value_slice(2), Some(&vals[8..12]));
        assert_eq!(vtree.leaf_value_slice(3), None);

        // try_vector_stump handles K=1 and K>=2, rejects empty.
        assert!(matches!(
            FlatTree::try_vector_stump(2, &[], None),
            Err(ArborError::InvalidData { .. })
        ));
        let s1 = FlatTree::try_vector_stump(2, &[3.5], None).unwrap();
        assert_eq!(s1.leaf_vector_dim(), 1);
        assert!(s1.leaf_values().is_none());
        assert_eq!(s1.leaf_value_slice(0), Some(&[3.5][..]));
        let s3 = FlatTree::try_vector_stump(2, &[1.0, -2.0, 3.0], None).unwrap();
        assert_eq!(s3.leaf_vector_dim(), 3);
        assert_eq!(s3.leaf_value_slice(0), Some(&[1.0, -2.0, 3.0][..]));

        // Atomic scale_leaves updates vector-leaf slab and rolls back on overflow.
        let vtree_orig = vtree.clone();
        vtree.scale_leaves(2.0).unwrap();
        for (i, &got) in vtree.leaf_values().unwrap().iter().enumerate() {
            assert_eq!(got, vals[i] * 2.0);
        }
        vtree.scale_leaves(-0.0).unwrap();
        for &got in vtree.leaf_values().unwrap() {
            assert_eq!(got.to_bits(), 0.0_f64.to_bits());
        }
        let mut huge_vals = vals.clone();
        huge_vals[11] = 1e308;
        let mut vtree_huge = FlatTree::try_new_vector(
            4,
            &sample_three_leaf_nodes(),
            4,
            Some(&huge_vals),
            None,
            Vec::new(),
        )
        .unwrap();
        let vtree_huge_orig = vtree_huge.clone();
        assert!(matches!(
            vtree_huge.scale_leaves(10.0),
            Err(ArborError::InvalidFloat { index: 11, .. })
        ));
        assert_eq!(vtree_huge, vtree_huge_orig);
        drop(vtree_orig);

        // Domain & anti-OOM rejections.
        assert!(matches!(
            FlatTree::try_new_vector(4, &sample_three_leaf_nodes(), 0, None, None, Vec::new()),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            FlatTree::try_new_vector(
                4,
                &sample_three_leaf_nodes(),
                1,
                Some(&[0.0, 1.0, 2.0]),
                None,
                Vec::new()
            ),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            FlatTree::try_new_vector(4, &sample_three_leaf_nodes(), 2, None, None, Vec::new()),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            FlatTree::try_new_vector(
                4,
                &sample_three_leaf_nodes(),
                2,
                Some(&[0.0; 5]),
                None,
                Vec::new()
            ),
            Err(ArborError::ShapeMismatch {
                expected: 6,
                actual: 5,
                ..
            })
        ));
        let mut nan_vals = vals.clone();
        nan_vals[7] = f64::NAN;
        assert!(matches!(
            FlatTree::try_new_vector(
                4,
                &sample_three_leaf_nodes(),
                4,
                Some(&nan_vals),
                None,
                Vec::new()
            ),
            Err(ArborError::InvalidFloat { index: 7, .. })
        ));
        // Anti-OOM: checked_mul / length mismatch rejected without allocating.
        assert!(matches!(
            FlatTree::try_new_vector(
                4,
                &sample_three_leaf_nodes(),
                u32::MAX,
                Some(&[]),
                None,
                Vec::new()
            ),
            Err(ArborError::ShapeMismatch { .. } | ArborError::InvalidData { .. })
        ));
    }

    #[test]
    fn v03_oblivious_split_layout_and_tree_validation() {
        assert_eq!(core::mem::size_of::<ObliviousSplit>(), 32);
        assert_eq!(core::mem::align_of::<ObliviousSplit>(), 32);
        assert_send_sync::<ObliviousSplit>();
        assert_send_sync::<ObliviousLeafStat>();
        assert_send_sync::<ObliviousTree>();
        assert_send_sync::<EnsembleTrees<'static>>();

        // Depth 0 stump (scalar & vector).
        let s0 = ObliviousTree::try_stump(
            3,
            &[1.25, -0.75],
            Some(ObliviousLeafStat {
                sum_hess: 10.0,
                sample_count: 10,
            }),
        )
        .unwrap();
        assert_eq!(s0.depth(), 0);
        assert_eq!(s0.num_leaves(), 1);
        assert_eq!(s0.num_nodes(), 1);
        assert_eq!(s0.leaf_vector_dim(), 2);
        assert_eq!(s0.leaf_value_slice(0), Some(&[1.25, -0.75][..]));
        assert_eq!(s0.leaf_value_slice(1), None);

        // Empty symmetric cells permitted (`sample_count == 0 => sum_hess == 0.0`), total >= 1.
        let splits = vec![
            ObliviousSplit::numerical(0, 1.0, true),
            ObliviousSplit::numerical(1, -0.5, false),
        ];
        let leaf_values = vec![1.0, 2.0, 3.0, 4.0];
        let stats_with_empty = vec![
            ObliviousLeafStat {
                sum_hess: 0.0,
                sample_count: 0,
            },
            ObliviousLeafStat {
                sum_hess: 5.5,
                sample_count: 5,
            },
            ObliviousLeafStat {
                sum_hess: 0.0,
                sample_count: 0,
            },
            ObliviousLeafStat {
                sum_hess: 0.0,
                sample_count: 2,
            },
        ];
        let tree = ObliviousTree::try_new(
            4,
            &splits,
            &leaf_values,
            1,
            Vec::new(),
            Some(stats_with_empty),
            Some(vec![1.5, 0.25]),
        )
        .unwrap();
        assert_eq!(tree.depth(), 2);
        assert_eq!(tree.num_leaves(), 4);
        assert_eq!(tree.num_nodes(), 7);
        assert!(tree.splits_aligned().as_ptr().addr().is_multiple_of(64));
        assert!(
            tree.leaf_values_aligned()
                .as_ptr()
                .addr()
                .is_multiple_of(64)
        );

        // Reject empty cell with non-zero sum_hess.
        let bad_empty_hess = vec![
            ObliviousLeafStat {
                sum_hess: 0.1,
                sample_count: 0,
            },
            ObliviousLeafStat {
                sum_hess: 1.0,
                sample_count: 1,
            },
            ObliviousLeafStat {
                sum_hess: 0.0,
                sample_count: 0,
            },
            ObliviousLeafStat {
                sum_hess: 0.0,
                sample_count: 0,
            },
        ];
        assert!(matches!(
            ObliviousTree::try_new(
                4,
                &splits,
                &leaf_values,
                1,
                Vec::new(),
                Some(bad_empty_hess),
                None
            ),
            Err(ArborError::InvalidData { .. })
        ));

        // Reject all-empty stats (`sum(sample_count) == 0`).
        let all_empty = vec![
            ObliviousLeafStat {
                sum_hess: 0.0,
                sample_count: 0,
            };
            4
        ];
        assert!(matches!(
            ObliviousTree::try_new(
                4,
                &splits,
                &leaf_values,
                1,
                Vec::new(),
                Some(all_empty),
                None
            ),
            Err(ArborError::InvalidData { .. })
        ));

        // Reject depth > MAX_OBLIVIOUS_DEPTH (17 splits).
        let too_deep = vec![ObliviousSplit::numerical(0, 0.0, true); MAX_OBLIVIOUS_DEPTH + 1];
        assert!(matches!(
            ObliviousTree::try_new(2, &too_deep, &[], 1, Vec::new(), None, None),
            Err(ArborError::InvalidData { .. })
        ));

        // Anti-OOM at depth = 16 with huge leaf_vector_dim.
        let depth16 = vec![ObliviousSplit::numerical(0, 0.0, true); MAX_OBLIVIOUS_DEPTH];
        assert!(matches!(
            ObliviousTree::try_new(2, &depth16, &[], u32::MAX, Vec::new(), None, None),
            Err(ArborError::ShapeMismatch { .. } | ArborError::InvalidData { .. })
        ));

        // Reject IS_LEAF flag, unknown flags, non-zero reserved, bad flag combos, bad threshold.
        let mut is_leaf_split = ObliviousSplit::numerical(0, 0.0, true);
        is_leaf_split.flags |= NODE_FLAG_IS_LEAF;
        assert!(matches!(
            ObliviousTree::try_new(2, &[is_leaf_split], &[0.0, 1.0], 1, Vec::new(), None, None),
            Err(ArborError::InvalidData { .. })
        ));

        let mut bad_res = ObliviousSplit::numerical(0, 0.0, true);
        bad_res.reserved[12] = 1;
        assert!(matches!(
            ObliviousTree::try_new(2, &[bad_res], &[0.0, 1.0], 1, Vec::new(), None, None),
            Err(ArborError::InvalidData { .. })
        ));

        let mut bad_cat_flag = ObliviousSplit::categorical(0, 0, 1, true);
        bad_cat_flag.flags |= NODE_FLAG_STRICT_LT;
        assert!(matches!(
            ObliviousTree::try_new(2, &[bad_cat_flag], &[0.0, 1.0], 1, vec![0b1], None, None),
            Err(ArborError::InvalidData { .. })
        ));

        let mut bad_num_flag = ObliviousSplit::numerical(0, 0.0, true);
        bad_num_flag.flags |= NODE_FLAG_CAT_RIGHT_BITSET;
        assert!(matches!(
            ObliviousTree::try_new(2, &[bad_num_flag], &[0.0, 1.0], 1, Vec::new(), None, None),
            Err(ArborError::InvalidData { .. })
        ));

        let bad_thr = ObliviousSplit::numerical(0, f64::NAN, true);
        assert!(matches!(
            ObliviousTree::try_new(2, &[bad_thr], &[0.0, 1.0], 1, Vec::new(), None, None),
            Err(ArborError::InvalidFloat { index: 0, .. })
        ));
    }

    #[test]
    fn v03_oblivious_to_flat_tree_bit_exact_oracle() {
        // Depth 5 mixing <=, STRICT_LT, ZERO_AS_MISSING, categorical left-bitset (multi-word > 64),
        // categorical right-bitset, AND repeated feature 0!
        let cat_bitsets = vec![
            (1u64 << 0) | (1u64 << 3) | (1u64 << 63), // words 0..2: left-bitset cats {0,3,63,65}
            1u64 << 1,                                // cat 65
            (1u64 << 2) | (1u64 << 5),                // word 2: right-bitset cats {2,5}
        ];
        let splits = vec![
            ObliviousSplit::numerical(0, 1.5, true), // lvl 0: f0 <= 1.5, NaN->L
            ObliviousSplit::numerical_with_flags(1, 0.0, false, true, true), // lvl 1: f1 < 0.0, |f1|<=1e-35 -> missing(R)
            ObliviousSplit::categorical(2, 0, 2, false), // lvl 2: f2 in {0,3,63,65} -> L
            ObliviousSplit::categorical_right_bitset(3, 2, 1, true), // lvl 3: f3 in {2,5} -> R, NaN->L
            ObliviousSplit::numerical_with_flags(0, -2.0, false, true, false), // lvl 4: repeated f0 < -2.0, NaN->R
        ];
        let depth = splits.len();
        let num_leaves = 1usize << depth;

        let probe_rows: Vec<[f64; 4]> = vec![
            [-3.0, -1.0, 0.0, 0.0],
            [-2.0, 0.0, 3.0, 2.0],
            [-2.0_f64.next_down(), 1e-36, 63.0, 5.0],
            [1.5, -1e-36, 65.0, 7.0],
            [1.5_f64.next_up(), -0.0, 64.0, -1.0],
            [f64::NAN, f64::NAN, f64::NAN, f64::NAN],
            [0.0, 0.25, 999.0, f64::NAN],
            [10.0, -5.0, -3.0, 2.0],
        ];

        for k in [1u32, 3u32, 7u32] {
            let leaf_values: Vec<f64> = (0..num_leaves * (k as usize))
                .map(|i| ((i as f64) * 0.37 - 11.25) * if i % 2 == 0 { 1.0 } else { -1.0 })
                .collect();

            // 1. All non-empty stats -> to_flat_tree preserves exact bottom-up stats!
            let full_stats: Vec<ObliviousLeafStat> = (0..num_leaves)
                .map(|l| ObliviousLeafStat {
                    sum_hess: (l as f64) * 1.5 + 1.0,
                    sample_count: (l as u32) + 1,
                })
                .collect();
            let ob_full = ObliviousTree::try_new(
                4,
                &splits,
                &leaf_values,
                k,
                cat_bitsets.clone(),
                Some(full_stats.clone()),
                Some(vec![5.0, 4.0, 3.0, 2.0, 1.0]),
            )
            .unwrap();
            let flat_full = ob_full.to_flat_tree().unwrap();
            assert_eq!(flat_full.leaf_vector_dim(), k);
            assert_eq!(flat_full.num_leaves(), num_leaves as u32);
            assert_eq!(flat_full.max_depth(), depth as u32);
            let fstats = flat_full
                .stats()
                .expect("non-empty oblivious stats preserved");
            let total_samples: u32 = full_stats.iter().map(|s| s.sample_count).sum();
            assert_eq!(fstats[0].sample_count, total_samples);

            // 2. Empty symmetric cells -> to_flat_tree cleanly omits stats (no fabrication).
            let mut sparse_stats = full_stats.clone();
            for l in (0..num_leaves).step_by(2) {
                sparse_stats[l] = ObliviousLeafStat {
                    sum_hess: 0.0,
                    sample_count: 0,
                };
            }
            let ob_empty = ObliviousTree::try_new(
                4,
                &splits,
                &leaf_values,
                k,
                cat_bitsets.clone(),
                Some(sparse_stats),
                None,
            )
            .unwrap();
            let flat_empty = ob_empty.to_flat_tree().unwrap();
            assert!(flat_empty.stats().is_none());

            // 3. Bit-exact traversal & leaf-vector parity across all probe rows!
            let scalar_ens = if k == 1 {
                Some(
                    TreeEnsemble::try_new(
                        4,
                        vec![0.0],
                        PostTransform::Identity,
                        vec![flat_empty.clone()],
                    )
                    .unwrap(),
                )
            } else {
                None
            };
            for row in &probe_rows {
                let (ob_lid, ob_vals) = oracle_eval_oblivious(&ob_empty, row);
                let (fl_lid, fl_vals) = oracle_eval_flat(&flat_empty, row);
                let (fl_full_lid, fl_full_vals) = oracle_eval_flat(&flat_full, row);
                assert_eq!(ob_lid, fl_lid);
                assert_eq!(ob_lid, fl_full_lid);
                assert_eq!(ob_vals.len(), k as usize);
                for o in 0..(k as usize) {
                    assert_eq!(ob_vals[o].to_bits(), fl_vals[o].to_bits());
                    assert_eq!(ob_vals[o].to_bits(), fl_full_vals[o].to_bits());
                }
                if let Some(ens) = &scalar_ens {
                    let pred = ens.predict_row_raw_f64(row).unwrap();
                    assert_eq!(pred.to_bits(), ob_vals[0].to_bits());
                }
            }
        }
    }

    #[test]
    fn v03_homogeneous_tree_ensemble_oblivious_and_vector_leaf_contracts() {
        let splits = vec![ObliviousSplit::numerical(0, 0.5, true)];
        let ob_scalar =
            ObliviousTree::try_new(3, &splits, &[-1.0, 2.0], 1, Vec::new(), None, None).unwrap();
        let ob_vec4 = ObliviousTree::try_new(
            3,
            &splits,
            &[1.0, 2.0, 3.0, 4.0, -1.0, -2.0, -3.0, -4.0],
            4,
            Vec::new(),
            None,
            None,
        )
        .unwrap();

        // Vector-leaf Oblivious ensemble: num_outputs=4, leaf_vector_dim=4 => trees_per_iteration=1!
        let mut ens_ob = TreeEnsemble::from_oblivious(
            3,
            vec![0.0; 4],
            PostTransform::Softmax,
            4,
            vec![ob_vec4.clone(), ob_vec4.clone(), ob_vec4.clone()],
        )
        .unwrap();
        assert!(ens_ob.is_oblivious());
        assert!(ens_ob.flat_trees().is_none());
        assert_eq!(ens_ob.oblivious_trees().unwrap().len(), 3);
        assert!(matches!(
            ens_ob.tree_storage(),
            EnsembleTrees::Oblivious(ts) if ts.len() == 3
        ));
        assert_eq!(ens_ob.leaf_vector_dim(), 4);
        assert_eq!(ens_ob.trees_per_iteration(), 1);
        assert_eq!(ens_ob.num_trees(), 3);
        assert_eq!(ens_ob.max_depth(), 1);
        assert_eq!(ens_ob.total_leaves(), 6);
        assert_eq!(ens_ob.total_nodes(), 9);

        // Truncate by arbitrary iteration count works because trees_per_iteration == 1.
        ens_ob.truncate_trees(2).unwrap();
        assert_eq!(ens_ob.num_trees(), 2);

        // Atomic scaling works on Oblivious ensemble.
        ens_ob.scale_tree(0, 0.5).unwrap();
        assert_eq!(
            ens_ob.oblivious_trees().unwrap()[0].leaf_value_slice(0),
            Some(&[0.5, 1.0, 1.5, 2.0][..])
        );
        ens_ob.scale_all_trees(2.0).unwrap();
        assert_eq!(
            ens_ob.oblivious_trees().unwrap()[0].leaf_value_slice(0),
            Some(&[1.0, 2.0, 3.0, 4.0][..])
        );

        // Cross-type push & leaf_vector_dim mismatch fail closed.
        let flat_stump = FlatTree::try_stump(3, 0.0, None).unwrap();
        assert!(matches!(
            ens_ob.push_tree(flat_stump),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            ens_ob.push_oblivious_tree(ob_scalar.clone()),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            TreeEnsemble::from_oblivious(3, vec![0.0; 3], PostTransform::Softmax, 2, Vec::new()),
            Err(ArborError::InvalidConfig {
                field: "leaf_vector_dim",
                ..
            })
        ));

        // C1b/C1c native prediction & JSON v3 round-trip succeed on Oblivious vector-leaf
        // ensembles, while LightGBM/XGBoost exporters fail closed on vector-leaf (`K > 1`).
        let mut pred_buf = [0.0_f64; 4];
        assert!(
            ens_ob
                .predict_row_raw_f64_into(&[0.0, 0.0, 0.0], &mut pred_buf)
                .is_ok()
        );
        assert!(ens_ob.to_json_string().is_ok());
        assert!(matches!(
            ens_ob.to_lightgbm_text(),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            ens_ob.to_xgboost_json(),
            Err(ArborError::InvalidData { .. })
        ));
    }
}
