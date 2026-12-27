//! Algorithm 3: Exact Bitmask-Batched Interventional TreeSHAP (Lundberg et al., Nature MI 2020
//! Alg. 3).
//!
//! Computes exact interventional Shapley values for the coalition game
//! `v_x^int(S) = (1 / M) * sum_{m=0}^{M-1} f(x_S, z^(m)_{~S})` over an empirical reference
//! background dataset `Z`, requiring zero `TreeNodeStat` metadata on `TreeEnsemble` (so imported
//! XGBoost `.json` trees with `stats == None` are explained natively with `< 1e-12` parity vs the
//! exact `2^p` coalition oracle).
//!
//! # Single-Pass Leaf-Path `u64` Bitmask Batching
//! Rather than traversing each tree `M` times (once per `(x, z^(m))` pair), this implementation
//! processes up to `64` background rows simultaneously in a **single** top-down DFS pass per
//! `(row, tree, bg_chunk_64)`:
//! - At explainer construction, each internal split node precomputes one `u64` mask per 64-row
//!   background chunk recording which background rows route left (`bit b == 1`).
//! - Along each root-to-leaf path with `k <= D` distinct features, the DFS tracks:
//!   - `x_ok[s]: bool` (whether `x[f_s]` satisfies all splits on `f_s` along the path),
//!   - `z_ok[s]: u64` (bitmask of background rows whose `z_b[f_s]` satisfies all splits on `f_s`),
//!   - `alive_mask: u64` (background rows able to reach the current node under some coalition `S`),
//!     pruning any subtree immediately once `alive_mask == 0`.
//! - At each reachable leaf, every path feature with `x_ok[s] == false` is unconditionally in the
//!   negative set (`n_neg` is constant across all `b in alive_mask`), while features with
//!   `x_ok[s] == true` contribute positive-set bitmasks `pos_mask = alive_mask & !z_ok[s]`.
//!   A bit-sliced population-count histogram classifies all 64 background rows by exact `n_pos(b)`
//!   in `O(r)` bitwise ops (`popcnt` = `u64::count_ones()`), eliminating per-background-row loops.

#[cfg(test)]
use arborsum_core::kernels::shap_simd::resolve_shap_popcnt_backend;
use arborsum_core::kernels::shap_simd::{
    ShapPopcntBackend, interventional_leaf_bitmask_weights_simd,
};
use arborsum_core::{
    ArborError, FlatTree, MAX_OBLIVIOUS_DEPTH, ObliviousSplit, ObliviousTree, Result, TreeNode,
};

use crate::routing::{
    BetaWeightTable, RowHandle, build_local_feature_map, build_oblivious_local_feature_map,
    eval_node_goes_left_finite, eval_numerical_node_goes_left_finite,
    eval_oblivious_levels_goes_left, eval_oblivious_split_goes_left_finite,
};

/// Maximum tree depth eligible for zero-allocation stack single-row interventional scratch.
pub(crate) const INT_STACK_MAX_DEPTH: usize = 64;

/// Maximum per-tree distinct feature count eligible for stack single-row scalar interventional
/// scratch.
pub(crate) const INT_STACK_MAX_FEATS: usize = 128;

/// Maximum per-tree distinct feature count eligible for stack single-row vector-leaf
/// interventional scratch.
pub(crate) const INT_VEC_STACK_MAX_FEATS: usize = 32;

/// Maximum vector-leaf output dimension eligible for stack single-row vector-leaf interventional
/// scratch (`32 * 16 = 512` `f64`s = `4 KiB`).
pub(crate) const INT_VEC_STACK_MAX_DIM: usize = 16;

const INT_FLAG_DEFAULT_LEFT: u8 = 1 << 0;
const INT_FLAG_STRICT_LT: u8 = 1 << 1;

/// Compact internal-node descriptor for bitmask-batched `FlatTree` interventional TreeSHAP.
///
/// Direct leaf children are folded into the parent (`left_child == u32::MAX` or
/// `right_child == u32::MAX`), avoiding separate leaf-node fetches on the `>= 50%` of internal
/// nodes adjacent to leaves.
#[derive(Clone, Copy, Debug)]
struct IntFlatNode {
    threshold: f64,
    left_leaf_val: f64,
    right_leaf_val: f64,
    left_child: u32,
    right_child: u32,
    local_feat: u32,
    left_leaf_id: u32,
    right_leaf_id: u32,
    orig_node_idx: u32,
    flags: u8,
}

impl IntFlatNode {
    #[inline(always)]
    fn eval_pure_numerical(&self, raw_val: f64) -> bool {
        let cmp = if (self.flags & INT_FLAG_STRICT_LT) != 0 {
            raw_val < self.threshold
        } else {
            raw_val <= self.threshold
        };
        cmp | (((self.flags & INT_FLAG_DEFAULT_LEFT) != 0) & raw_val.is_nan())
    }
}

/// Geometry and precomputed 64-row background bitmasks for a single compiled interventional tree.
#[derive(Clone, Debug)]
enum IntTreeKind {
    /// Greedy flat decision tree (`pure_numerical == true` means `cat_bitsets` is empty and no
    /// split has `ZERO_AS_MISSING`, unlocking infallible branchless foreground routing).
    Flat {
        nodes: Vec<IntFlatNode>,
        pure_numerical: bool,
        raw_nodes: Vec<TreeNode>,
        leaf_values: Vec<f64>,
        /// Contiguous `[chunk * nodes.len() + internal_id]` masks: bit `b` is `1` iff background
        /// row `chunk * 64 + b` routes left at `internal_id`.
        bg_left_masks: Vec<u64>,
    },
    /// Symmetric (oblivious) decision tree (`depth in 0..=16`).
    Oblivious {
        depth: usize,
        splits: Vec<ObliviousSplit>,
        level_local_feat: Vec<u32>,
        leaf_values: Vec<f64>,
        /// Contiguous `[chunk * depth + lvl]` masks: bit `b` is `1` iff background row
        /// `chunk * 64 + b` routes left at level `lvl`.
        bg_level_left: Vec<u64>,
    },
}

/// Compiled tree representation specialized for bitmask-batched Interventional TreeSHAP.
#[derive(Clone, Debug)]
pub(crate) struct IntCompiledTree {
    kind: IntTreeKind,
    leaf_dim: usize,
    cat_bitsets: Vec<u64>,
    local_to_global: Vec<u32>,
    max_depth: usize,
}

impl IntCompiledTree {
    #[inline]
    pub(crate) const fn max_depth(&self) -> usize {
        self.max_depth
    }

    #[inline]
    pub(crate) fn num_local_features(&self) -> usize {
        self.local_to_global.len()
    }

    /// Logical traversal node count used for complexity-normalized parallel work estimation.
    #[inline]
    pub(crate) fn num_internal_nodes(&self) -> usize {
        match &self.kind {
            IntTreeKind::Flat { nodes, .. } => nodes.len(),
            IntTreeKind::Oblivious { depth, .. } => (1usize << depth).saturating_sub(1),
        }
    }

    /// Compiles a [`FlatTree`] and precomputes 64-row background left-routing bitmasks over
    /// contiguous row-major `background_f64` (`len == n_bg * n_features`).
    pub(crate) fn from_flat(
        tree: &FlatTree,
        background_f64: &[f64],
        n_bg: usize,
        n_features: usize,
        context: &'static str,
    ) -> Result<Self> {
        let raw = tree.nodes();
        let cat_bitsets = tree.cat_bitsets();
        let leaf_dim = tree.leaf_vector_dim() as usize;
        let max_depth = tree.max_depth() as usize;
        let (local_feat, local_to_global) = build_local_feature_map(raw);

        if max_depth == 0 || local_to_global.is_empty() || raw.is_empty() || raw[0].is_leaf() {
            return Ok(Self {
                kind: IntTreeKind::Flat {
                    nodes: Vec::new(),
                    pure_numerical: true,
                    raw_nodes: Vec::new(),
                    leaf_values: Vec::new(),
                    bg_left_masks: Vec::new(),
                },
                leaf_dim,
                cat_bitsets: Vec::new(),
                local_to_global,
                max_depth: 0,
            });
        }

        let mut internal_id = vec![u32::MAX; raw.len()];
        let mut internal_orig = Vec::new();
        let mut pure_numerical = cat_bitsets.is_empty();
        for (idx, node) in raw.iter().enumerate() {
            if !node.is_leaf() {
                internal_id[idx] = internal_orig.len() as u32;
                internal_orig.push(idx);
                if node.is_categorical() || node.is_zero_as_missing() {
                    pure_numerical = false;
                }
            }
        }
        let num_internal = internal_orig.len();

        let mut nodes = Vec::with_capacity(num_internal);
        for &orig_idx in &internal_orig {
            let n = &raw[orig_idx];
            let lc = n.left_child as usize;
            let rc = n.right_child() as usize;
            let lc_node = &raw[lc];
            let rc_node = &raw[rc];
            let (left_child, left_leaf_val, left_leaf_id) = if lc_node.is_leaf() {
                (u32::MAX, lc_node.leaf_value(), lc_node.leaf_id())
            } else {
                (internal_id[lc], 0.0, 0)
            };
            let (right_child, right_leaf_val, right_leaf_id) = if rc_node.is_leaf() {
                (u32::MAX, rc_node.leaf_value(), rc_node.leaf_id())
            } else {
                (internal_id[rc], 0.0, 0)
            };
            let mut flags = 0u8;
            if n.default_left() {
                flags |= INT_FLAG_DEFAULT_LEFT;
            }
            if n.is_strict_lt() {
                flags |= INT_FLAG_STRICT_LT;
            }
            nodes.push(IntFlatNode {
                threshold: n.threshold(),
                left_leaf_val,
                right_leaf_val,
                left_child,
                right_child,
                local_feat: local_feat[orig_idx],
                left_leaf_id,
                right_leaf_id,
                orig_node_idx: orig_idx as u32,
                flags,
            });
        }

        let n_chunks = n_bg.div_ceil(64);
        let mut bg_left_masks = vec![0u64; n_chunks * num_internal];
        if pure_numerical {
            for chunk in 0..n_chunks {
                let row_start = chunk * 64;
                let row_len = (n_bg - row_start).min(64);
                let chunk_masks =
                    &mut bg_left_masks[chunk * num_internal..(chunk + 1) * num_internal];
                for (id, &orig_idx) in internal_orig.iter().enumerate() {
                    let node = &raw[orig_idx];
                    let feat = node.feature as usize;
                    let mut mask = 0u64;
                    for b in 0..row_len {
                        let z_val = background_f64[(row_start + b) * n_features + feat];
                        if eval_numerical_node_goes_left_finite(node, z_val) {
                            mask |= 1u64 << b;
                        }
                    }
                    chunk_masks[id] = mask;
                }
            }
        } else {
            // Iterate in ascending background-row order so categorical validation errors report
            // the lexicographically earliest invalid background row deterministically.
            for m in 0..n_bg {
                let chunk = m >> 6;
                let bit = 1u64 << (m & 63);
                let z_row = &background_f64[m * n_features..(m + 1) * n_features];
                let chunk_masks =
                    &mut bg_left_masks[chunk * num_internal..(chunk + 1) * num_internal];
                for (id, &orig_idx) in internal_orig.iter().enumerate() {
                    let node = &raw[orig_idx];
                    let go_left =
                        eval_node_goes_left_finite(node, cat_bitsets, z_row[node.feature as usize])
                            .map_err(|e| match e {
                                ArborError::InvalidData { reason, .. } => ArborError::InvalidData {
                                    context,
                                    reason: format!("at row {m}: {reason}"),
                                },
                                other => other,
                            })?;
                    if go_left {
                        chunk_masks[id] |= bit;
                    }
                }
            }
        }

        let leaf_values = if leaf_dim == 1 {
            Vec::new()
        } else {
            tree.leaf_values().map_or_else(Vec::new, |s| s.to_vec())
        };
        let raw_nodes = if pure_numerical {
            Vec::new()
        } else {
            raw.to_vec()
        };

        Ok(Self {
            kind: IntTreeKind::Flat {
                nodes,
                pure_numerical,
                raw_nodes,
                leaf_values,
                bg_left_masks,
            },
            leaf_dim,
            cat_bitsets: if pure_numerical {
                Vec::new()
            } else {
                cat_bitsets.to_vec()
            },
            local_to_global,
            max_depth,
        })
    }

    /// Compiles an [`ObliviousTree`] and precomputes 64-row background level-routing bitmasks over
    /// contiguous row-major `background_f64` (`len == n_bg * n_features`).
    pub(crate) fn from_oblivious(
        tree: &ObliviousTree,
        background_f64: &[f64],
        n_bg: usize,
        n_features: usize,
        context: &'static str,
    ) -> Result<Self> {
        let depth = tree.depth();
        let splits = tree.splits();
        let cat_bitsets = tree.cat_bitsets();
        let leaf_dim = tree.leaf_vector_dim() as usize;
        let (level_local_feat, local_to_global) = build_oblivious_local_feature_map(splits);

        if depth == 0 || local_to_global.is_empty() {
            return Ok(Self {
                kind: IntTreeKind::Oblivious {
                    depth: 0,
                    splits: Vec::new(),
                    level_local_feat: Vec::new(),
                    leaf_values: Vec::new(),
                    bg_level_left: Vec::new(),
                },
                leaf_dim,
                cat_bitsets: Vec::new(),
                local_to_global,
                max_depth: 0,
            });
        }

        let n_chunks = n_bg.div_ceil(64);
        let mut bg_level_left = vec![0u64; n_chunks * depth];
        for m in 0..n_bg {
            let chunk = m >> 6;
            let bit = 1u64 << (m & 63);
            let z_row = &background_f64[m * n_features..(m + 1) * n_features];
            let chunk_masks = &mut bg_level_left[chunk * depth..(chunk + 1) * depth];
            for (lvl, split) in splits.iter().enumerate() {
                let go_left = eval_oblivious_split_goes_left_finite(
                    split,
                    cat_bitsets,
                    z_row[split.feature as usize],
                )
                .map_err(|e| match e {
                    ArborError::InvalidData { reason, .. } => ArborError::InvalidData {
                        context,
                        reason: format!("at row {m}: {reason}"),
                    },
                    other => other,
                })?;
                if go_left {
                    chunk_masks[lvl] |= bit;
                }
            }
        }

        Ok(Self {
            kind: IntTreeKind::Oblivious {
                depth,
                splits: splits.to_vec(),
                level_local_feat,
                leaf_values: tree.leaf_values().to_vec(),
                bg_level_left,
            },
            leaf_dim,
            cat_bitsets: cat_bitsets.to_vec(),
            local_to_global,
            max_depth: depth,
        })
    }
}

/// Iterative DFS stack frame for rare ultra-deep (`max_depth > 64`) bitmask-batched FlatTree
/// interventional evaluation.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DeepIntFrame {
    node_id: u32,
    alive_mask: u64,
    bg_left: u64,
    old_z_ok: u64,
    slot: u16,
    lf: u32,
    is_new_feat: bool,
    old_x_ok: bool,
    go_left_x: bool,
    stage: u8,
}

impl DeepIntFrame {
    const EMPTY: Self = Self {
        node_id: 0,
        alive_mask: 0,
        bg_left: 0,
        old_z_ok: 0,
        slot: 0,
        lf: 0,
        is_new_feat: false,
        old_x_ok: false,
        go_left_x: false,
        stage: 0,
    };
}

/// Borrowed slice workspace for zero-allocation bitmask-batched Interventional TreeSHAP
/// (stack- or heap-backed).
pub(crate) struct IntScratchRef<'a> {
    pub feat_slot: &'a mut [u16],
    pub x_local: &'a mut [f64],
    pub phi_local: &'a mut [f64],
    pub deep_path_lf: &'a mut [u32],
    pub deep_x_ok: &'a mut [bool],
    pub deep_z_ok: &'a mut [u64],
    pub deep_pos_lf: &'a mut [u32],
    pub deep_pos_masks: &'a mut [u64],
    pub deep_cnt: &'a mut [u64],
    pub deep_nz_cnt: &'a mut [u64],
    pub deep_nz_wpos: &'a mut [f64],
    pub deep_pos_sums: &'a mut [f64],
    pub deep_stack: &'a mut [DeepIntFrame],
}

/// Pre-allocated per-thread scratch workspace for zero-allocation batch Interventional TreeSHAP.
#[derive(Clone, Debug)]
pub(crate) struct InterventionalScratch {
    max_depth: usize,
    max_tree_features: usize,
    max_leaf_dim: usize,
    feat_slot: Vec<u16>,
    x_local: Vec<f64>,
    phi_local: Vec<f64>,
    deep_path_lf: Vec<u32>,
    deep_x_ok: Vec<bool>,
    deep_z_ok: Vec<u64>,
    deep_pos_lf: Vec<u32>,
    deep_pos_masks: Vec<u64>,
    deep_cnt: Vec<u64>,
    deep_nz_cnt: Vec<u64>,
    deep_nz_wpos: Vec<f64>,
    deep_pos_sums: Vec<f64>,
    deep_stack: Vec<DeepIntFrame>,
}

impl InterventionalScratch {
    /// Allocates reusable buffers sized for `max_depth`, `max_tree_features`, and `max_leaf_dim`.
    pub(crate) fn new(max_depth: usize, max_tree_features: usize, max_leaf_dim: usize) -> Self {
        let feat_cap = max_tree_features.max(1);
        let leaf_dim = max_leaf_dim.max(1);
        let (
            deep_path_lf,
            deep_x_ok,
            deep_z_ok,
            deep_pos_lf,
            deep_pos_masks,
            deep_cnt,
            deep_nz_cnt,
            deep_nz_wpos,
            deep_pos_sums,
            deep_stack,
        ) = if max_depth > INT_STACK_MAX_DEPTH {
            (
                vec![0u32; max_depth],
                vec![false; max_depth],
                vec![0u64; max_depth],
                vec![0u32; max_depth],
                vec![0u64; max_depth],
                vec![0u64; max_depth + 1],
                vec![0u64; max_depth],
                vec![0.0_f64; max_depth],
                vec![0.0_f64; max_depth],
                vec![DeepIntFrame::EMPTY; max_depth + 1],
            )
        } else {
            (
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            )
        };
        Self {
            max_depth,
            max_tree_features,
            max_leaf_dim: leaf_dim,
            feat_slot: vec![u16::MAX; feat_cap],
            x_local: vec![0.0_f64; feat_cap],
            phi_local: vec![0.0_f64; feat_cap * leaf_dim],
            deep_path_lf,
            deep_x_ok,
            deep_z_ok,
            deep_pos_lf,
            deep_pos_masks,
            deep_cnt,
            deep_nz_cnt,
            deep_nz_wpos,
            deep_pos_sums,
            deep_stack,
        }
    }

    #[inline]
    pub(crate) const fn max_depth(&self) -> usize {
        self.max_depth
    }

    #[inline]
    pub(crate) const fn max_tree_features(&self) -> usize {
        self.max_tree_features
    }

    #[inline]
    pub(crate) const fn max_leaf_dim(&self) -> usize {
        self.max_leaf_dim
    }

    #[inline]
    pub(crate) fn as_ref_mut(&mut self) -> IntScratchRef<'_> {
        IntScratchRef {
            feat_slot: &mut self.feat_slot,
            x_local: &mut self.x_local,
            phi_local: &mut self.phi_local,
            deep_path_lf: &mut self.deep_path_lf,
            deep_x_ok: &mut self.deep_x_ok,
            deep_z_ok: &mut self.deep_z_ok,
            deep_pos_lf: &mut self.deep_pos_lf,
            deep_pos_masks: &mut self.deep_pos_masks,
            deep_cnt: &mut self.deep_cnt,
            deep_nz_cnt: &mut self.deep_nz_cnt,
            deep_nz_wpos: &mut self.deep_nz_wpos,
            deep_pos_sums: &mut self.deep_pos_sums,
            deep_stack: &mut self.deep_stack,
        }
    }
}

/// Adds `weight * leaf_val` (scalar) or `weight * v_slice[0..leaf_dim]` (vector) into `phi_local`
/// for local feature `lf`.
#[inline(always)]
fn add_leaf_contrib<const VECTOR: bool>(
    phi_local: &mut [f64],
    lf: usize,
    weight: f64,
    scalar_val: f64,
    v_slice: &[f64],
    leaf_dim: usize,
) {
    if VECTOR {
        let base = lf * leaf_dim;
        let dst = &mut phi_local[base..base + leaf_dim];
        for k in 0..leaf_dim {
            dst[k] += v_slice[k] * weight;
        }
    } else {
        phi_local[lf] += scalar_val * weight;
    }
}

/// Bit-sliced `popcnt` histogram fallback for `r >= 3` positive-candidate features, delegating to
/// the isolated L0 SIMD kernel (`avx512vpopcntdq` / AVX2 `pshufb` / `Scalar`) with `O(1)`
/// contiguous diagonal Beta-Binomial slices and `0`-ULP parity.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn accumulate_leaf_bitmask_general<const VECTOR: bool, const CAP: usize, const CNT_CAP: usize>(
    alive_mask: u64,
    neg_slots_mask: u64,
    n_neg: usize,
    r: usize,
    path_lf: &[u32],
    pos_lf: &[u32; CAP],
    pos_masks: &[u64; CAP],
    scalar_val: f64,
    v_slice: &[f64],
    leaf_dim: usize,
    inv_m: f64,
    beta_weights: &BetaWeightTable,
    popcnt_backend: ShapPopcntBackend,
    phi_local: &mut [f64],
) {
    let pos_beta = &beta_weights.diag_row(n_neg)[..r];
    let neg_beta: &[f64] = if n_neg > 0 {
        &beta_weights.diag_row(n_neg - 1)[..=r]
    } else {
        &[]
    };
    let mut cnt = [0u64; CNT_CAP];
    let mut nz_cnt = [0u64; CAP];
    let mut nz_wpos = [0.0_f64; CAP];
    let mut pos_sums = [0.0_f64; CAP];

    let neg_sum = interventional_leaf_bitmask_weights_simd(
        alive_mask,
        r,
        &pos_masks[..r],
        neg_beta,
        pos_beta,
        &mut cnt[..=r],
        &mut nz_cnt[..r],
        &mut nz_wpos[..r],
        &mut pos_sums[..r],
        popcnt_backend,
    );

    if n_neg > 0 && neg_sum != 0.0 {
        let w_neg = -neg_sum * inv_m;
        let mut iter = neg_slots_mask;
        while iter != 0 {
            let s = iter.trailing_zeros() as usize;
            iter &= iter - 1;
            add_leaf_contrib::<VECTOR>(
                phi_local,
                path_lf[s] as usize,
                w_neg,
                scalar_val,
                v_slice,
                leaf_dim,
            );
        }
    }

    for i in 0..r {
        let pos_sum = pos_sums[i];
        if pos_sum != 0.0 {
            let w_pos = pos_sum * inv_m;
            add_leaf_contrib::<VECTOR>(
                phi_local,
                pos_lf[i] as usize,
                w_pos,
                scalar_val,
                v_slice,
                leaf_dim,
            );
        }
    }
}

/// Accumulates exact interventional Shapley contributions at a reachable leaf (`alive_mask != 0`)
/// for up to 64 active background rows simultaneously using a bit-sliced `popcnt` histogram.
///
/// Works for any `1 <= path_len <= CAP` (`CAP in {8, 16, 64}`, `CNT_CAP == CAP + 1`).
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn accumulate_leaf_bitmask<const VECTOR: bool, const CAP: usize, const CNT_CAP: usize>(
    alive_mask: u64,
    x_ok_mask: u64,
    path_len: usize,
    path_lf: &[u32],
    z_ok: &[u64],
    scalar_val: f64,
    v_slice: &[f64],
    leaf_dim: usize,
    inv_m: f64,
    beta_weights: &BetaWeightTable,
    popcnt_backend: ShapPopcntBackend,
    phi_local: &mut [f64],
) {
    debug_assert!(alive_mask != 0 && path_len >= 1 && path_len <= CAP && CNT_CAP == CAP + 1);
    let path_all_mask = u64::MAX >> (64 - path_len);
    let neg_slots_mask = (!x_ok_mask) & path_all_mask;
    let n_neg = neg_slots_mask.count_ones() as usize;

    let mut pos_lf = [0u32; CAP];
    let mut pos_masks = [0u64; CAP];
    let mut r = 0usize;
    let mut pm_iter = x_ok_mask;
    while pm_iter != 0 {
        let s = pm_iter.trailing_zeros() as usize;
        pm_iter &= pm_iter - 1;
        let pm = alive_mask & !z_ok[s];
        if pm != 0 {
            pos_lf[r] = path_lf[s];
            pos_masks[r] = pm;
            r += 1;
        }
    }

    if n_neg == 0 && r == 0 {
        return;
    }

    // Fast path 1: r == 0 (all active bg rows have n_pos == 0, n_neg >= 1).
    if r == 0 {
        let k = alive_mask.count_ones() as f64;
        let w_neg = -(k * beta_weights.row(n_neg)[0]) * inv_m;
        let mut iter = neg_slots_mask;
        while iter != 0 {
            let s = iter.trailing_zeros() as usize;
            iter &= iter - 1;
            add_leaf_contrib::<VECTOR>(
                phi_local,
                path_lf[s] as usize,
                w_neg,
                scalar_val,
                v_slice,
                leaf_dim,
            );
        }
        return;
    }

    // Fast path 2: r == 1 (only one positive-candidate feature).
    if r == 1 {
        let p0 = pos_masks[0];
        let c1 = p0.count_ones() as f64;
        let w_pos0 = (c1 * beta_weights.row(1 + n_neg)[0]) * inv_m;
        add_leaf_contrib::<VECTOR>(
            phi_local,
            pos_lf[0] as usize,
            w_pos0,
            scalar_val,
            v_slice,
            leaf_dim,
        );
        if n_neg > 0 {
            let c0 = (alive_mask & !p0).count_ones() as f64;
            let w_neg =
                -(c0 * beta_weights.row(n_neg)[0] + c1 * beta_weights.row(1 + n_neg)[1]) * inv_m;
            let mut iter = neg_slots_mask;
            while iter != 0 {
                let s = iter.trailing_zeros() as usize;
                iter &= iter - 1;
                add_leaf_contrib::<VECTOR>(
                    phi_local,
                    path_lf[s] as usize,
                    w_neg,
                    scalar_val,
                    v_slice,
                    leaf_dim,
                );
            }
        }
        return;
    }

    // Fast path 3: r == 2 (two positive-candidate features, zero histogram array work).
    if r == 2 {
        let p0 = pos_masks[0];
        let p1 = pos_masks[1];
        let n2 = (p0 & p1).count_ones() as f64;
        let n1_0 = (p0 & !p1).count_ones() as f64;
        let n1_1 = (p1 & !p0).count_ones() as f64;
        let wp1 = beta_weights.row(1 + n_neg)[0];
        let wp2 = beta_weights.row(2 + n_neg)[1];
        let w_pos0 = (n1_0 * wp1 + n2 * wp2) * inv_m;
        let w_pos1 = (n1_1 * wp1 + n2 * wp2) * inv_m;
        add_leaf_contrib::<VECTOR>(
            phi_local,
            pos_lf[0] as usize,
            w_pos0,
            scalar_val,
            v_slice,
            leaf_dim,
        );
        add_leaf_contrib::<VECTOR>(
            phi_local,
            pos_lf[1] as usize,
            w_pos1,
            scalar_val,
            v_slice,
            leaf_dim,
        );
        if n_neg > 0 {
            let n0 = (alive_mask & !(p0 | p1)).count_ones() as f64;
            let n1 = n1_0 + n1_1;
            let w_neg = -(n0 * beta_weights.row(n_neg)[0]
                + n1 * beta_weights.row(1 + n_neg)[1]
                + n2 * beta_weights.row(2 + n_neg)[2])
                * inv_m;
            let mut iter = neg_slots_mask;
            while iter != 0 {
                let s = iter.trailing_zeros() as usize;
                iter &= iter - 1;
                add_leaf_contrib::<VECTOR>(
                    phi_local,
                    path_lf[s] as usize,
                    w_neg,
                    scalar_val,
                    v_slice,
                    leaf_dim,
                );
            }
        }
        return;
    }

    accumulate_leaf_bitmask_general::<VECTOR, CAP, CNT_CAP>(
        alive_mask,
        neg_slots_mask,
        n_neg,
        r,
        path_lf,
        &pos_lf,
        &pos_masks,
        scalar_val,
        v_slice,
        leaf_dim,
        inv_m,
        beta_weights,
        popcnt_backend,
        phi_local,
    );
}

/// Shared read-only context passed by single pointer across recursive `FlatTree` DFS frames.
struct FlatIntCtx<'a> {
    nodes: &'a [IntFlatNode],
    raw_nodes: &'a [TreeNode],
    cat_bitsets: &'a [u64],
    leaf_values: &'a [f64],
    bg_left_chunk: &'a [u64],
    x_local: &'a [f64],
    beta_weights: &'a BetaWeightTable,
    inv_m: f64,
    leaf_dim: usize,
    popcnt_backend: ShapPopcntBackend,
}

/// Mutable path state passed by single pointer across recursive `FlatTree` DFS frames.
struct FlatIntState<'a, const CAP: usize> {
    feat_slot: &'a mut [u16],
    path_lf: [u32; CAP],
    z_ok: [u64; CAP],
    phi_local: &'a mut [f64],
    err_slot: Option<ArborError>,
}

/// Recursive single-pass `u64` bitmask DFS over a `FlatTree` (`max_depth <= CAP <= 64`).
///
/// `PURE_NUM == true` eliminates all `Result`/categorical/zero-as-missing checks from the hot path.
fn dfs_flat_bitmask<
    const VECTOR: bool,
    const PURE_NUM: bool,
    const CAP: usize,
    const CNT_CAP: usize,
>(
    ctx: &FlatIntCtx<'_>,
    state: &mut FlatIntState<'_, CAP>,
    node_id: usize,
    alive_mask: u64,
    x_ok_mask: u64,
    path_len: usize,
) -> bool {
    let node = &ctx.nodes[node_id];
    let lf = node.local_feat as usize;
    let x_val = ctx.x_local[lf];
    let go_left_x = if PURE_NUM {
        node.eval_pure_numerical(x_val)
    } else {
        match eval_node_goes_left_finite(
            &ctx.raw_nodes[node.orig_node_idx as usize],
            ctx.cat_bitsets,
            x_val,
        ) {
            Ok(gl) => gl,
            Err(e) => {
                state.err_slot = Some(e);
                return false;
            }
        }
    };

    let bg_left = ctx.bg_left_chunk[node_id];
    let bg_right = !bg_left;
    let existing = state.feat_slot[lf];

    if existing == u16::MAX {
        // New distinct feature on this root-to-leaf path.
        let s = path_len;
        let bit = 1u64 << s;
        state.feat_slot[lf] = s as u16;
        state.path_lf[s] = lf as u32;
        let next_path_len = path_len + 1;

        // Left child.
        let left_alive = if go_left_x {
            alive_mask
        } else {
            alive_mask & bg_left
        };
        if left_alive != 0 {
            state.z_ok[s] = bg_left;
            let left_x_ok = if go_left_x {
                x_ok_mask | bit
            } else {
                x_ok_mask
            };
            if node.left_child == u32::MAX {
                let v_slice = if VECTOR {
                    let lid = node.left_leaf_id as usize;
                    &ctx.leaf_values[lid * ctx.leaf_dim..(lid + 1) * ctx.leaf_dim]
                } else {
                    &[]
                };
                accumulate_leaf_bitmask::<VECTOR, CAP, CNT_CAP>(
                    left_alive,
                    left_x_ok,
                    next_path_len,
                    &state.path_lf,
                    &state.z_ok,
                    node.left_leaf_val,
                    v_slice,
                    ctx.leaf_dim,
                    ctx.inv_m,
                    ctx.beta_weights,
                    ctx.popcnt_backend,
                    state.phi_local,
                );
            } else if !dfs_flat_bitmask::<VECTOR, PURE_NUM, CAP, CNT_CAP>(
                ctx,
                state,
                node.left_child as usize,
                left_alive,
                left_x_ok,
                next_path_len,
            ) {
                state.feat_slot[lf] = u16::MAX;
                return false;
            }
        }

        // Right child.
        let right_alive = if !go_left_x {
            alive_mask
        } else {
            alive_mask & bg_right
        };
        if right_alive != 0 {
            state.z_ok[s] = bg_right;
            let right_x_ok = if !go_left_x {
                x_ok_mask | bit
            } else {
                x_ok_mask
            };
            if node.right_child == u32::MAX {
                let v_slice = if VECTOR {
                    let lid = node.right_leaf_id as usize;
                    &ctx.leaf_values[lid * ctx.leaf_dim..(lid + 1) * ctx.leaf_dim]
                } else {
                    &[]
                };
                accumulate_leaf_bitmask::<VECTOR, CAP, CNT_CAP>(
                    right_alive,
                    right_x_ok,
                    next_path_len,
                    &state.path_lf,
                    &state.z_ok,
                    node.right_leaf_val,
                    v_slice,
                    ctx.leaf_dim,
                    ctx.inv_m,
                    ctx.beta_weights,
                    ctx.popcnt_backend,
                    state.phi_local,
                );
            } else if !dfs_flat_bitmask::<VECTOR, PURE_NUM, CAP, CNT_CAP>(
                ctx,
                state,
                node.right_child as usize,
                right_alive,
                right_x_ok,
                next_path_len,
            ) {
                state.feat_slot[lf] = u16::MAX;
                return false;
            }
        }

        state.feat_slot[lf] = u16::MAX;
        true
    } else {
        // Feature already appeared earlier on this path at slot `s`.
        let s = existing as usize;
        let bit = 1u64 << s;
        let old_x_ok = (x_ok_mask & bit) != 0;
        let old_z_ok = state.z_ok[s];

        // Left child.
        let new_x_ok_l = old_x_ok && go_left_x;
        let new_z_ok_l = old_z_ok & bg_left;
        let left_alive = if new_x_ok_l {
            alive_mask
        } else {
            alive_mask & new_z_ok_l
        };
        if left_alive != 0 {
            state.z_ok[s] = new_z_ok_l;
            let left_x_ok = if new_x_ok_l {
                x_ok_mask
            } else {
                x_ok_mask & !bit
            };
            if node.left_child == u32::MAX {
                let v_slice = if VECTOR {
                    let lid = node.left_leaf_id as usize;
                    &ctx.leaf_values[lid * ctx.leaf_dim..(lid + 1) * ctx.leaf_dim]
                } else {
                    &[]
                };
                accumulate_leaf_bitmask::<VECTOR, CAP, CNT_CAP>(
                    left_alive,
                    left_x_ok,
                    path_len,
                    &state.path_lf,
                    &state.z_ok,
                    node.left_leaf_val,
                    v_slice,
                    ctx.leaf_dim,
                    ctx.inv_m,
                    ctx.beta_weights,
                    ctx.popcnt_backend,
                    state.phi_local,
                );
            } else if !dfs_flat_bitmask::<VECTOR, PURE_NUM, CAP, CNT_CAP>(
                ctx,
                state,
                node.left_child as usize,
                left_alive,
                left_x_ok,
                path_len,
            ) {
                state.z_ok[s] = old_z_ok;
                return false;
            }
        }

        // Right child.
        let new_x_ok_r = old_x_ok && !go_left_x;
        let new_z_ok_r = old_z_ok & bg_right;
        let right_alive = if new_x_ok_r {
            alive_mask
        } else {
            alive_mask & new_z_ok_r
        };
        if right_alive != 0 {
            state.z_ok[s] = new_z_ok_r;
            let right_x_ok = if new_x_ok_r {
                x_ok_mask
            } else {
                x_ok_mask & !bit
            };
            if node.right_child == u32::MAX {
                let v_slice = if VECTOR {
                    let lid = node.right_leaf_id as usize;
                    &ctx.leaf_values[lid * ctx.leaf_dim..(lid + 1) * ctx.leaf_dim]
                } else {
                    &[]
                };
                accumulate_leaf_bitmask::<VECTOR, CAP, CNT_CAP>(
                    right_alive,
                    right_x_ok,
                    path_len,
                    &state.path_lf,
                    &state.z_ok,
                    node.right_leaf_val,
                    v_slice,
                    ctx.leaf_dim,
                    ctx.inv_m,
                    ctx.beta_weights,
                    ctx.popcnt_backend,
                    state.phi_local,
                );
            } else if !dfs_flat_bitmask::<VECTOR, PURE_NUM, CAP, CNT_CAP>(
                ctx,
                state,
                node.right_child as usize,
                right_alive,
                right_x_ok,
                path_len,
            ) {
                state.z_ok[s] = old_z_ok;
                return false;
            }
        }

        state.z_ok[s] = old_z_ok;
        true
    }
}

/// Runs the stack-specialized `FlatTree` bitmask DFS across all 64-row background chunks.
#[allow(clippy::too_many_arguments)]
fn run_flat_chunks_cap<const VECTOR: bool, const CAP: usize, const CNT_CAP: usize>(
    nodes: &[IntFlatNode],
    pure_numerical: bool,
    raw_nodes: &[TreeNode],
    cat_bitsets: &[u64],
    leaf_values: &[f64],
    bg_left_masks: &[u64],
    n_bg: usize,
    leaf_dim: usize,
    inv_m: f64,
    beta_weights: &BetaWeightTable,
    popcnt_backend: ShapPopcntBackend,
    u_t: usize,
    phi_len: usize,
    scratch: &mut IntScratchRef<'_>,
) -> Result<()> {
    let num_internal = nodes.len();
    let n_chunks = n_bg.div_ceil(64);
    let mut state = FlatIntState::<CAP> {
        feat_slot: scratch.feat_slot,
        path_lf: [0u32; CAP],
        z_ok: [0u64; CAP],
        phi_local: &mut scratch.phi_local[..phi_len],
        err_slot: None,
    };
    for chunk in 0..n_chunks {
        let rem = n_bg - chunk * 64;
        let init_mask = if rem >= 64 {
            u64::MAX
        } else {
            (1u64 << rem) - 1
        };
        let bg_left_chunk = &bg_left_masks[chunk * num_internal..(chunk + 1) * num_internal];
        let ctx = FlatIntCtx {
            nodes,
            raw_nodes,
            cat_bitsets,
            leaf_values,
            bg_left_chunk,
            x_local: &scratch.x_local[..u_t],
            beta_weights,
            inv_m,
            leaf_dim,
            popcnt_backend,
        };
        let ok = if pure_numerical {
            dfs_flat_bitmask::<VECTOR, true, CAP, CNT_CAP>(&ctx, &mut state, 0, init_mask, 0, 0)
        } else {
            dfs_flat_bitmask::<VECTOR, false, CAP, CNT_CAP>(&ctx, &mut state, 0, init_mask, 0, 0)
        };
        if !ok {
            return Err(state.err_slot.take().unwrap_or(ArborError::InvalidData {
                context: "eval_tree_interventional",
                reason: "internal error: missing failure payload".to_string(),
            }));
        }
    }
    Ok(())
}

/// Arbitrary-depth (`max_depth > 64`) leaf accumulation using pre-allocated scratch slices
/// and the isolated L0 SIMD bitmask popcnt kernel.
#[allow(clippy::too_many_arguments)]
fn accumulate_leaf_bitmask_deep<const VECTOR: bool>(
    alive_mask: u64,
    path_len: usize,
    scalar_val: f64,
    v_slice: &[f64],
    leaf_dim: usize,
    inv_m: f64,
    beta_weights: &BetaWeightTable,
    popcnt_backend: ShapPopcntBackend,
    scratch: &mut IntScratchRef<'_>,
) {
    let mut n_neg = 0usize;
    let mut r = 0usize;
    for s in 0..path_len {
        if scratch.deep_x_ok[s] {
            let pm = alive_mask & !scratch.deep_z_ok[s];
            if pm != 0 {
                scratch.deep_pos_lf[r] = scratch.deep_path_lf[s];
                scratch.deep_pos_masks[r] = pm;
                r += 1;
            }
        } else {
            n_neg += 1;
        }
    }

    if n_neg == 0 && r == 0 {
        return;
    }

    let pos_beta: &[f64] = if r > 0 {
        &beta_weights.diag_row(n_neg)[..r]
    } else {
        &[]
    };
    let neg_beta: &[f64] = if n_neg > 0 {
        &beta_weights.diag_row(n_neg - 1)[..=r]
    } else {
        &[]
    };

    let neg_sum = interventional_leaf_bitmask_weights_simd(
        alive_mask,
        r,
        &scratch.deep_pos_masks[..r],
        neg_beta,
        pos_beta,
        &mut scratch.deep_cnt[..=r],
        &mut scratch.deep_nz_cnt[..r],
        &mut scratch.deep_nz_wpos[..r],
        &mut scratch.deep_pos_sums[..r],
        popcnt_backend,
    );

    if n_neg > 0 && neg_sum != 0.0 {
        let w_neg = -neg_sum * inv_m;
        for s in 0..path_len {
            if !scratch.deep_x_ok[s] {
                add_leaf_contrib::<VECTOR>(
                    scratch.phi_local,
                    scratch.deep_path_lf[s] as usize,
                    w_neg,
                    scalar_val,
                    v_slice,
                    leaf_dim,
                );
            }
        }
    }

    for i in 0..r {
        let pos_sum = scratch.deep_pos_sums[i];
        if pos_sum != 0.0 {
            let w_pos = pos_sum * inv_m;
            add_leaf_contrib::<VECTOR>(
                scratch.phi_local,
                scratch.deep_pos_lf[i] as usize,
                w_pos,
                scalar_val,
                v_slice,
                leaf_dim,
            );
        }
    }
}

/// Iterative single-pass `u64` bitmask DFS for rare ultra-deep (`max_depth > 64`) `FlatTree`s.
#[allow(clippy::too_many_arguments)]
fn eval_flat_bitmask_deep<const VECTOR: bool>(
    nodes: &[IntFlatNode],
    pure_numerical: bool,
    raw_nodes: &[TreeNode],
    cat_bitsets: &[u64],
    leaf_values: &[f64],
    bg_left_chunk: &[u64],
    init_mask: u64,
    leaf_dim: usize,
    inv_m: f64,
    beta_weights: &BetaWeightTable,
    popcnt_backend: ShapPopcntBackend,
    scratch: &mut IntScratchRef<'_>,
) -> Result<()> {
    let mut stack_len = 1usize;
    let mut path_len = 0usize;
    scratch.deep_stack[0] = DeepIntFrame {
        node_id: 0,
        alive_mask: init_mask,
        bg_left: 0,
        old_z_ok: 0,
        slot: 0,
        lf: 0,
        is_new_feat: false,
        old_x_ok: false,
        go_left_x: false,
        stage: 0,
    };

    while stack_len > 0 {
        let top_idx = stack_len - 1;
        let frame = scratch.deep_stack[top_idx];
        let node_id = frame.node_id as usize;
        let node = &nodes[node_id];

        match frame.stage {
            0 => {
                let lf = node.local_feat as usize;
                let x_val = scratch.x_local[lf];
                let go_left_x = if pure_numerical {
                    node.eval_pure_numerical(x_val)
                } else {
                    match eval_node_goes_left_finite(
                        &raw_nodes[node.orig_node_idx as usize],
                        cat_bitsets,
                        x_val,
                    ) {
                        Ok(gl) => gl,
                        Err(e) => {
                            for s in 0..path_len {
                                scratch.feat_slot[scratch.deep_path_lf[s] as usize] = u16::MAX;
                            }
                            return Err(e);
                        }
                    }
                };
                let bg_left = bg_left_chunk[node_id];
                let existing = scratch.feat_slot[lf];
                let (slot, is_new_feat, old_x_ok, old_z_ok) = if existing == u16::MAX {
                    let s = path_len;
                    scratch.feat_slot[lf] = s as u16;
                    scratch.deep_path_lf[s] = lf as u32;
                    path_len += 1;
                    (s, true, true, u64::MAX)
                } else {
                    let s = existing as usize;
                    (s, false, scratch.deep_x_ok[s], scratch.deep_z_ok[s])
                };

                scratch.deep_stack[top_idx].bg_left = bg_left;
                scratch.deep_stack[top_idx].old_z_ok = old_z_ok;
                scratch.deep_stack[top_idx].slot = slot as u16;
                scratch.deep_stack[top_idx].lf = lf as u32;
                scratch.deep_stack[top_idx].is_new_feat = is_new_feat;
                scratch.deep_stack[top_idx].old_x_ok = old_x_ok;
                scratch.deep_stack[top_idx].go_left_x = go_left_x;
                scratch.deep_stack[top_idx].stage = 1;

                let new_x_ok_l = old_x_ok && go_left_x;
                let new_z_ok_l = old_z_ok & bg_left;
                let left_alive = if new_x_ok_l {
                    frame.alive_mask
                } else {
                    frame.alive_mask & new_z_ok_l
                };
                if left_alive != 0 {
                    scratch.deep_x_ok[slot] = new_x_ok_l;
                    scratch.deep_z_ok[slot] = new_z_ok_l;
                    if node.left_child == u32::MAX {
                        let v_slice = if VECTOR {
                            let lid = node.left_leaf_id as usize;
                            &leaf_values[lid * leaf_dim..(lid + 1) * leaf_dim]
                        } else {
                            &[]
                        };
                        accumulate_leaf_bitmask_deep::<VECTOR>(
                            left_alive,
                            path_len,
                            node.left_leaf_val,
                            v_slice,
                            leaf_dim,
                            inv_m,
                            beta_weights,
                            popcnt_backend,
                            scratch,
                        );
                    } else {
                        scratch.deep_stack[stack_len] = DeepIntFrame {
                            node_id: node.left_child,
                            alive_mask: left_alive,
                            ..DeepIntFrame::EMPTY
                        };
                        stack_len += 1;
                    }
                }
            }
            1 => {
                scratch.deep_stack[top_idx].stage = 2;
                let slot = frame.slot as usize;
                let bg_right = !frame.bg_left;
                let new_x_ok_r = frame.old_x_ok && !frame.go_left_x;
                let new_z_ok_r = frame.old_z_ok & bg_right;
                let right_alive = if new_x_ok_r {
                    frame.alive_mask
                } else {
                    frame.alive_mask & new_z_ok_r
                };
                if right_alive != 0 {
                    scratch.deep_x_ok[slot] = new_x_ok_r;
                    scratch.deep_z_ok[slot] = new_z_ok_r;
                    if node.right_child == u32::MAX {
                        let v_slice = if VECTOR {
                            let lid = node.right_leaf_id as usize;
                            &leaf_values[lid * leaf_dim..(lid + 1) * leaf_dim]
                        } else {
                            &[]
                        };
                        accumulate_leaf_bitmask_deep::<VECTOR>(
                            right_alive,
                            path_len,
                            node.right_leaf_val,
                            v_slice,
                            leaf_dim,
                            inv_m,
                            beta_weights,
                            popcnt_backend,
                            scratch,
                        );
                    } else {
                        scratch.deep_stack[stack_len] = DeepIntFrame {
                            node_id: node.right_child,
                            alive_mask: right_alive,
                            ..DeepIntFrame::EMPTY
                        };
                        stack_len += 1;
                    }
                }
            }
            _ => {
                let slot = frame.slot as usize;
                if frame.is_new_feat {
                    scratch.feat_slot[frame.lf as usize] = u16::MAX;
                    path_len -= 1;
                } else {
                    scratch.deep_x_ok[slot] = frame.old_x_ok;
                    scratch.deep_z_ok[slot] = frame.old_z_ok;
                }
                stack_len -= 1;
            }
        }
    }

    Ok(())
}

/// Shared read-only context for single-pass bitmask `ObliviousTree` DFS (`depth <= 16`).
struct OblIntCtx<'a> {
    depth: usize,
    level_local_feat: &'a [u32],
    leaf_values: &'a [f64],
    dir_x: [bool; MAX_OBLIVIOUS_DEPTH],
    bg_level_chunk: &'a [u64],
    beta_weights: &'a BetaWeightTable,
    inv_m: f64,
    leaf_dim: usize,
    popcnt_backend: ShapPopcntBackend,
}

/// Mutable path state for single-pass bitmask `ObliviousTree` DFS (`depth <= 16`).
struct OblIntState<'a> {
    feat_slot: [u8; MAX_OBLIVIOUS_DEPTH],
    path_lf: [u32; MAX_OBLIVIOUS_DEPTH],
    z_ok: [u64; MAX_OBLIVIOUS_DEPTH],
    phi_local: &'a mut [f64],
}

/// Recursive single-pass `u64` bitmask DFS over an implicit [`ObliviousTree`] (`depth <= 16`).
fn dfs_oblivious_bitmask<const VECTOR: bool>(
    ctx: &OblIntCtx<'_>,
    state: &mut OblIntState<'_>,
    lvl: usize,
    leaf_idx: usize,
    alive_mask: u64,
    x_ok_mask: u64,
    path_len: usize,
) {
    if lvl == ctx.depth {
        let (scalar_val, v_slice) = if VECTOR {
            let base = leaf_idx * ctx.leaf_dim;
            (0.0, &ctx.leaf_values[base..base + ctx.leaf_dim])
        } else {
            (ctx.leaf_values[leaf_idx], &[][..])
        };
        accumulate_leaf_bitmask::<VECTOR, MAX_OBLIVIOUS_DEPTH, { MAX_OBLIVIOUS_DEPTH + 1 }>(
            alive_mask,
            x_ok_mask,
            path_len,
            &state.path_lf,
            &state.z_ok,
            scalar_val,
            v_slice,
            ctx.leaf_dim,
            ctx.inv_m,
            ctx.beta_weights,
            ctx.popcnt_backend,
            state.phi_local,
        );
        return;
    }

    let lf = ctx.level_local_feat[lvl] as usize;
    let go_left_x = ctx.dir_x[lvl];
    let bg_left = ctx.bg_level_chunk[lvl];
    let bg_right = !bg_left;
    let next_lvl = lvl + 1;
    let left_leaf = leaf_idx << 1;
    let right_leaf = left_leaf | 1;
    let existing = state.feat_slot[lf];

    if existing == u8::MAX {
        let s = path_len;
        let bit = 1u64 << s;
        state.feat_slot[lf] = s as u8;
        state.path_lf[s] = lf as u32;
        let next_path_len = path_len + 1;

        let left_alive = if go_left_x {
            alive_mask
        } else {
            alive_mask & bg_left
        };
        if left_alive != 0 {
            state.z_ok[s] = bg_left;
            let left_x_ok = if go_left_x {
                x_ok_mask | bit
            } else {
                x_ok_mask
            };
            dfs_oblivious_bitmask::<VECTOR>(
                ctx,
                state,
                next_lvl,
                left_leaf,
                left_alive,
                left_x_ok,
                next_path_len,
            );
        }

        let right_alive = if !go_left_x {
            alive_mask
        } else {
            alive_mask & bg_right
        };
        if right_alive != 0 {
            state.z_ok[s] = bg_right;
            let right_x_ok = if !go_left_x {
                x_ok_mask | bit
            } else {
                x_ok_mask
            };
            dfs_oblivious_bitmask::<VECTOR>(
                ctx,
                state,
                next_lvl,
                right_leaf,
                right_alive,
                right_x_ok,
                next_path_len,
            );
        }

        state.feat_slot[lf] = u8::MAX;
    } else {
        let s = existing as usize;
        let bit = 1u64 << s;
        let old_x_ok = (x_ok_mask & bit) != 0;
        let old_z_ok = state.z_ok[s];

        let new_x_ok_l = old_x_ok && go_left_x;
        let new_z_ok_l = old_z_ok & bg_left;
        let left_alive = if new_x_ok_l {
            alive_mask
        } else {
            alive_mask & new_z_ok_l
        };
        if left_alive != 0 {
            state.z_ok[s] = new_z_ok_l;
            let left_x_ok = if new_x_ok_l {
                x_ok_mask
            } else {
                x_ok_mask & !bit
            };
            dfs_oblivious_bitmask::<VECTOR>(
                ctx, state, next_lvl, left_leaf, left_alive, left_x_ok, path_len,
            );
        }

        let new_x_ok_r = old_x_ok && !go_left_x;
        let new_z_ok_r = old_z_ok & bg_right;
        let right_alive = if new_x_ok_r {
            alive_mask
        } else {
            alive_mask & new_z_ok_r
        };
        if right_alive != 0 {
            state.z_ok[s] = new_z_ok_r;
            let right_x_ok = if new_x_ok_r {
                x_ok_mask
            } else {
                x_ok_mask & !bit
            };
            dfs_oblivious_bitmask::<VECTOR>(
                ctx,
                state,
                next_lvl,
                right_leaf,
                right_alive,
                right_x_ok,
                path_len,
            );
        }

        state.z_ok[s] = old_z_ok;
    }
}

/// Evaluates exact bitmask-batched Interventional TreeSHAP (`VECTOR == false` for scalar `V == 1`,
/// `VECTOR == true` for multi-output `V == K >= 2`) for `tree` across all `n_bg` background rows
/// in 64-row chunks with exact tail masking.
#[allow(clippy::too_many_arguments)]
fn eval_tree_interventional_impl<const VECTOR: bool, R: RowHandle>(
    tree: &IntCompiledTree,
    row: R,
    n_bg: usize,
    beta_weights: &BetaWeightTable,
    popcnt_backend: ShapPopcntBackend,
    scratch: &mut IntScratchRef<'_>,
    out_stride: usize,
    out_buf: &mut [f64],
) -> Result<()> {
    let u_t = tree.local_to_global.len();
    if tree.max_depth == 0 || u_t == 0 {
        return Ok(());
    }
    let leaf_dim = tree.leaf_dim;
    let inv_m = 1.0 / (n_bg as f64);
    let n_chunks = n_bg.div_ceil(64);

    match &tree.kind {
        IntTreeKind::Flat {
            nodes,
            pure_numerical,
            raw_nodes,
            leaf_values,
            bg_left_masks,
        } => {
            let num_internal = nodes.len();
            if num_internal == 0 {
                return Ok(());
            }

            // Gather foreground values once for the tree's `U_t` active features so `ColMajor` /
            // `Csr` views perform at most one lookup per active feature across all bg chunks.
            for (lf, &gf) in tree.local_to_global.iter().enumerate() {
                scratch.x_local[lf] = row.feature_f64(gf as usize);
            }
            let phi_len = if VECTOR { u_t * leaf_dim } else { u_t };
            scratch.phi_local[..phi_len].fill(0.0);

            if tree.max_depth <= 8 {
                run_flat_chunks_cap::<VECTOR, 8, 9>(
                    nodes,
                    *pure_numerical,
                    raw_nodes,
                    &tree.cat_bitsets,
                    leaf_values,
                    bg_left_masks,
                    n_bg,
                    leaf_dim,
                    inv_m,
                    beta_weights,
                    popcnt_backend,
                    u_t,
                    phi_len,
                    scratch,
                )?;
            } else if tree.max_depth <= 16 {
                run_flat_chunks_cap::<VECTOR, 16, 17>(
                    nodes,
                    *pure_numerical,
                    raw_nodes,
                    &tree.cat_bitsets,
                    leaf_values,
                    bg_left_masks,
                    n_bg,
                    leaf_dim,
                    inv_m,
                    beta_weights,
                    popcnt_backend,
                    u_t,
                    phi_len,
                    scratch,
                )?;
            } else if tree.max_depth <= INT_STACK_MAX_DEPTH {
                run_flat_chunks_cap::<VECTOR, INT_STACK_MAX_DEPTH, { INT_STACK_MAX_DEPTH + 1 }>(
                    nodes,
                    *pure_numerical,
                    raw_nodes,
                    &tree.cat_bitsets,
                    leaf_values,
                    bg_left_masks,
                    n_bg,
                    leaf_dim,
                    inv_m,
                    beta_weights,
                    popcnt_backend,
                    u_t,
                    phi_len,
                    scratch,
                )?;
            } else {
                for chunk in 0..n_chunks {
                    let rem = n_bg - chunk * 64;
                    let init_mask = if rem >= 64 {
                        u64::MAX
                    } else {
                        (1u64 << rem) - 1
                    };
                    let bg_left_chunk =
                        &bg_left_masks[chunk * num_internal..(chunk + 1) * num_internal];
                    eval_flat_bitmask_deep::<VECTOR>(
                        nodes,
                        *pure_numerical,
                        raw_nodes,
                        &tree.cat_bitsets,
                        leaf_values,
                        bg_left_chunk,
                        init_mask,
                        leaf_dim,
                        inv_m,
                        beta_weights,
                        popcnt_backend,
                        scratch,
                    )?;
                }
            }

            if VECTOR {
                for (lf, &gf_u32) in tree.local_to_global.iter().enumerate() {
                    let gf = gf_u32 as usize;
                    let base = lf * leaf_dim;
                    for k in 0..leaf_dim {
                        out_buf[k * out_stride + gf] += scratch.phi_local[base + k];
                    }
                }
            } else {
                for (lf, &gf_u32) in tree.local_to_global.iter().enumerate() {
                    out_buf[gf_u32 as usize] += scratch.phi_local[lf];
                }
            }
            Ok(())
        }
        IntTreeKind::Oblivious {
            depth,
            splits,
            level_local_feat,
            leaf_values,
            bg_level_left,
        } => {
            let depth = *depth;
            if depth == 0 {
                return Ok(());
            }
            let mut dir_x = [false; MAX_OBLIVIOUS_DEPTH];
            eval_oblivious_levels_goes_left(splits, &tree.cat_bitsets, row, &mut dir_x)?;

            let mut scalar_phi_local = [0.0_f64; MAX_OBLIVIOUS_DEPTH];
            let phi_local: &mut [f64] = if VECTOR {
                let buf = &mut scratch.phi_local[..u_t * leaf_dim];
                buf.fill(0.0);
                buf
            } else {
                &mut scalar_phi_local[..u_t]
            };

            let mut state = OblIntState {
                feat_slot: [u8::MAX; MAX_OBLIVIOUS_DEPTH],
                path_lf: [0u32; MAX_OBLIVIOUS_DEPTH],
                z_ok: [0u64; MAX_OBLIVIOUS_DEPTH],
                phi_local,
            };
            for chunk in 0..n_chunks {
                let rem = n_bg - chunk * 64;
                let init_mask = if rem >= 64 {
                    u64::MAX
                } else {
                    (1u64 << rem) - 1
                };
                let bg_level_chunk = &bg_level_left[chunk * depth..(chunk + 1) * depth];
                let ctx = OblIntCtx {
                    depth,
                    level_local_feat,
                    leaf_values,
                    dir_x,
                    bg_level_chunk,
                    beta_weights,
                    inv_m,
                    leaf_dim,
                    popcnt_backend,
                };
                dfs_oblivious_bitmask::<VECTOR>(&ctx, &mut state, 0, 0, init_mask, 0, 0);
            }

            if VECTOR {
                for (lf, &gf_u32) in tree.local_to_global.iter().enumerate() {
                    let gf = gf_u32 as usize;
                    let base = lf * leaf_dim;
                    for k in 0..leaf_dim {
                        out_buf[k * out_stride + gf] += state.phi_local[base + k];
                    }
                }
            } else {
                for (lf, &gf_u32) in tree.local_to_global.iter().enumerate() {
                    out_buf[gf_u32 as usize] += state.phi_local[lf];
                }
            }
            Ok(())
        }
    }
}

/// Evaluates exact scalar (`V == 1`) Interventional TreeSHAP for `tree` (`Flat` or `Oblivious`)
/// on validated foreground row `row` across all `n_bg` background rows in 64-row bitmask chunks,
/// accumulating attributions into `phi[0..n_features]`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn eval_tree_interventional_with_backend<R: RowHandle>(
    tree: &IntCompiledTree,
    row: R,
    n_bg: usize,
    beta_weights: &BetaWeightTable,
    popcnt_backend: ShapPopcntBackend,
    scratch: &mut IntScratchRef<'_>,
    phi: &mut [f64],
) -> Result<()> {
    debug_assert_eq!(tree.leaf_dim, 1);
    eval_tree_interventional_impl::<false, R>(
        tree,
        row,
        n_bg,
        beta_weights,
        popcnt_backend,
        scratch,
        0,
        phi,
    )
}

/// Evaluates exact scalar (`V == 1`) Interventional TreeSHAP resolving popcount backend once.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn eval_tree_interventional<R: RowHandle>(
    tree: &IntCompiledTree,
    row: R,
    n_bg: usize,
    beta_weights: &BetaWeightTable,
    scratch: &mut IntScratchRef<'_>,
    phi: &mut [f64],
) -> Result<()> {
    let popcnt_backend = resolve_shap_popcnt_backend(ShapPopcntBackend::Auto);
    eval_tree_interventional_with_backend(
        tree,
        row,
        n_bg,
        beta_weights,
        popcnt_backend,
        scratch,
        phi,
    )
}

/// Evaluates exact single-pass multi-output (`V == K >= 2`) Interventional TreeSHAP for `tree`
/// (`Flat` or `Oblivious`) on validated foreground row `row` across all `n_bg` background rows
/// in 64-row bitmask chunks, accumulating attributions into `out_row[k * out_stride + feat]`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn eval_tree_interventional_vec_with_backend<R: RowHandle>(
    tree: &IntCompiledTree,
    row: R,
    n_bg: usize,
    beta_weights: &BetaWeightTable,
    popcnt_backend: ShapPopcntBackend,
    scratch: &mut IntScratchRef<'_>,
    out_stride: usize,
    out_row: &mut [f64],
) -> Result<()> {
    debug_assert!(tree.leaf_dim >= 2);
    eval_tree_interventional_impl::<true, R>(
        tree,
        row,
        n_bg,
        beta_weights,
        popcnt_backend,
        scratch,
        out_stride,
        out_row,
    )
}

#[cfg(test)]
mod tests {
    use arborsum_core::{FlatTree, PostTransform, TreeEnsemble, TreeNode};

    use super::*;

    fn brute_force_interventional(
        ens: &TreeEnsemble,
        x: &[f64],
        bg: &[f64],
        n_bg: usize,
    ) -> Vec<f64> {
        let p = x.len();
        let n_masks = 1usize << p;
        let mut v = vec![0.0_f64; n_masks];
        let mut hybrid = vec![0.0_f64; p];

        for (mask, slot) in v.iter_mut().enumerate() {
            let mut sum = 0.0_f64;
            for m in 0..n_bg {
                let z = &bg[m * p..(m + 1) * p];
                for j in 0..p {
                    hybrid[j] = if ((mask >> j) & 1) != 0 { x[j] } else { z[j] };
                }
                sum += ens.predict_row_raw_f64(&hybrid).expect("raw pred");
            }
            *slot = sum / (n_bg as f64);
        }

        let beta = BetaWeightTable::new(p);
        let w = beta.row(p);
        let mut phi = vec![0.0_f64; p];
        for (j, slot) in phi.iter_mut().enumerate() {
            let bit = 1usize << j;
            let mut acc = 0.0_f64;
            for mask in 0..n_masks {
                if (mask & bit) == 0 {
                    let s = mask.count_ones() as usize;
                    acc += w[s] * (v[mask | bit] - v[mask]);
                }
            }
            *slot = acc;
        }
        phi
    }

    #[test]
    fn interventional_matches_brute_force_with_repeated_features_and_stats_none() {
        // Tree with `stats == None` and repeated feature 0 along root-to-leaf path.
        let nodes = vec![
            TreeNode::numerical_split(0, 0.5, 1, 2, true, 0),
            TreeNode::numerical_split(1, 0.0, 3, 4, false, 1),
            TreeNode::numerical_split(0, 1.5, 5, 6, true, 1),
            TreeNode::leaf(-2.0, 0, 2),
            TreeNode::leaf(1.5, 1, 2),
            TreeNode::leaf(3.0, 2, 2),
            TreeNode::leaf(7.25, 3, 2),
        ];
        let tree = FlatTree::try_new(4, &nodes, None, Vec::new()).expect("valid stats=None tree");
        let bg = [
            0.0, -1.0, 0.5, 9.0, // row 0
            1.0, 2.0, -0.5, 8.0, // row 1
            2.0, 0.5, 1.0, 7.0, // row 2
            0.2, 0.1, 0.0, 6.0, // row 3
        ];
        let compiled = IntCompiledTree::from_flat(&tree, &bg, 4, 4, "test").expect("compile");
        let ens =
            TreeEnsemble::try_new(4, vec![0.25], PostTransform::Identity, vec![tree]).expect("ens");
        let x = [1.8, -0.5, 0.3, -4.0];

        let beta = BetaWeightTable::new(compiled.max_depth());
        let mut scratch =
            InterventionalScratch::new(compiled.max_depth(), compiled.num_local_features(), 1);
        let mut phi = vec![0.0_f64; 4];
        let mut sref = scratch.as_ref_mut();
        eval_tree_interventional(&compiled, x.as_slice(), 4, &beta, &mut sref, &mut phi)
            .expect("interventional");

        let oracle = brute_force_interventional(&ens, &x, &bg, 4);
        for j in 0..4 {
            assert!(
                (phi[j] - oracle[j]).abs() < 1e-13,
                "feat {j}: got {}, oracle {}",
                phi[j],
                oracle[j]
            );
        }
        // Dummy features 2 and 3 must be exact +0.0.
        assert_eq!(phi[2].to_bits(), 0);
        assert_eq!(phi[3].to_bits(), 0);
    }
}
